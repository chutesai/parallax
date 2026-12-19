"""Native source roots pinned by the signed RunObject and every policy copy."""
from collections import OrderedDict
import copy
from functools import lru_cache
from threading import RLock

from mesh.control import schema as S
from mesh.runtime.fleet_native_artifacts import RECORD, ROOT_BYTES, check_identity, export_identity
from mesh.runtime.fleet_formats.tensors import unpack
from mesh.runtime.fleet_native_objects import checked, read_member, walk
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


RECORD_INVENTORY = 'native-export-inventory-v1'
TEMPLATE_PARTICIPANT_ID = '0' * 64
TEMPLATE_INCARNATION = 1
_TEMPLATE_EXPORT_KINDS = frozenset(('spark-main-v1', 'mlx-main-v1'))
_ROOT_CACHE_LOCK = RLock()
_ROOT_IDENTITIES: OrderedDict[bytes, tuple] = OrderedDict()
_ROOT_IDENTITIES_MAX = 1024
_ROOT_DECODED: OrderedDict[bytes, tuple[tuple, dict]] = OrderedDict()
_ROOT_DECODED_MAX = 4


def _clone_root_value(value: dict) -> dict:
    cloned = dict(value)
    cloned['binding'] = dict(value['binding'])
    cloned['descriptor'] = copy.deepcopy(value['descriptor'])
    if 'payloads' in value:
        cloned['payloads'] = dict(value['payloads'])
    if 'payload_index' in value:
        cloned['payload_index'] = dict(value['payload_index'])
    return cloned


def inventory(raw,run):
    max_nodes = S.native_max_nodes(run)
    byte_cap = S.BULK_BYTES if max_nodes > S.DEFAULT_NATIVE_MAX_NODES else S.CONTROL_BYTES
    require(type(raw) is bytes and len(raw) <= byte_cap,D.REFUSED_LIMIT)
    row = cbor.decode(raw)
    from mesh.control import open_admission as _OA_reg
    zero_ok = _OA_reg.allow_zero_learners(run)
    require(type(row) is dict and set(row) in ({'v','binding','exports'}, {'v','binding','exports','class_templates'}) and
        type(row['v']) is int and row['v'] == 1 and row['binding'] == S.binding_of(run) and
        type(row['exports']) is list and
        ((0 <= len(row['exports']) <= max_nodes and 'class_templates' in row) if zero_ok else (0 < len(row['exports']) <= max_nodes)),
        D.REFUSED_BINDING)
    previous = None
    for entry in row['exports']:
        require(type(entry) is dict and set(entry) == {'participant_id','incarnation','capacity_class','cid'} and
            ids.is_hex64(entry['participant_id']) and entry['participant_id'] != TEMPLATE_PARTICIPANT_ID and
            type(entry['incarnation']) is int and entry['incarnation'] > 0 and
            entry['capacity_class'] in S.PRODUCTION_CLASSES and ids.is_cid(entry['cid']),D.REFUSED_BINDING)
        key = entry['participant_id'],entry['incarnation']
        require(previous is None or previous < key,D.REFUSED_BINDING)
        previous = key
    if 'class_templates' in row:
        templates = row['class_templates']
        require(type(templates) is list and 0 < len(templates) <= len(S.PRODUCTION_CLASSES), D.REFUSED_BINDING)
        prev_cls = None
        for entry in templates:
            require(
                type(entry) is dict and set(entry) == {'capacity_class', 'cid'}
                and entry['capacity_class'] in S.PRODUCTION_CLASSES
                and ids.is_cid(entry['cid']),
                D.REFUSED_BINDING,
            )
            require(prev_cls is None or prev_cls < entry['capacity_class'], D.REFUSED_BINDING)
            prev_cls = entry['capacity_class']
    return row


@lru_cache(maxsize=1024)
def _small_identity(raw):
    return export_identity(unpack(raw))


def roots(run,fetch, *, decode_for=None, identities_only=False):
    """Remeasure every root; immutable content-addressed parses are cached by CID."""
    cid = run.get('native_exports_cid')
    require(ids.is_cid(cid),D.RETRY_UNAVAILABLE,'signed native export inventory unavailable')
    raw = checked(fetch,cid)
    registry = inventory(raw,run)
    for entry in registry['exports']:
        entry_cid = entry['cid']
        raw = checked(fetch,entry_cid)
        require(len(raw) <= ROOT_BYTES,D.REFUSED_LIMIT)
        subject = entry['participant_id'], entry['incarnation']
        need_value = not identities_only and (decode_for is None or subject == decode_for)
        if not need_value:
            value = None
            with _ROOT_CACHE_LOCK:
                identity = _ROOT_IDENTITIES.get(entry_cid)
                if identity is not None:
                    _ROOT_IDENTITIES.move_to_end(entry_cid)
            if identity is None:
                identity = export_identity(unpack(raw))
                with _ROOT_CACHE_LOCK:
                    _ROOT_IDENTITIES[entry_cid] = identity
                    _ROOT_IDENTITIES.move_to_end(entry_cid)
                    while len(_ROOT_IDENTITIES) > _ROOT_IDENTITIES_MAX:
                        _ROOT_IDENTITIES.popitem(last=False)
        else:
            with _ROOT_CACHE_LOCK:
                cached = _ROOT_DECODED.get(entry_cid)
                if cached is not None:
                    _ROOT_DECODED.move_to_end(entry_cid)
            if cached is not None:
                identity, template = cached
                value = _clone_root_value(template)
            else:
                decoded = unpack(raw)
                identity = export_identity(decoded)
                with _ROOT_CACHE_LOCK:
                    _ROOT_IDENTITIES[entry_cid] = identity
                    _ROOT_IDENTITIES.move_to_end(entry_cid)
                    while len(_ROOT_IDENTITIES) > _ROOT_IDENTITIES_MAX:
                        _ROOT_IDENTITIES.popitem(last=False)
                    _ROOT_DECODED[entry_cid] = (identity, decoded)
                    _ROOT_DECODED.move_to_end(entry_cid)
                    while len(_ROOT_DECODED) > _ROOT_DECODED_MAX:
                        _ROOT_DECODED.popitem(last=False)
                value = _clone_root_value(decoded)
        check_identity(identity, run, *subject, entry['capacity_class'])
        require(identity[0] in (2,3),D.REFUSED_POLICY,'production native export requires bounded membership index')
        yield entry,value,raw


def class_template_roots(run, fetch, *, capacity_class=None, identities_only=False):
    """Yield verified class-scoped non-owner template export roots sealed in native_exports_cid."""
    cid = run.get('native_exports_cid')
    require(ids.is_cid(cid), D.RETRY_UNAVAILABLE, 'signed native export inventory unavailable')
    raw = checked(fetch, cid)
    registry = inventory(raw, run)
    for entry in registry.get('class_templates') or ():
        if capacity_class is not None and entry['capacity_class'] != capacity_class:
            continue
        entry_cid = entry['cid']
        t_raw = checked(fetch, entry_cid)
        require(len(t_raw) <= ROOT_BYTES, D.REFUSED_LIMIT)
        decoded = unpack(t_raw)
        identity = export_identity(decoded)
        check_identity(identity, run, TEMPLATE_PARTICIPANT_ID, TEMPLATE_INCARNATION, entry['capacity_class'])
        require(identity[0] in (2, 3), D.REFUSED_POLICY, 'production native template requires bounded membership index')
        desc = decoded.get('descriptor')
        require(
            type(desc) is dict and desc.get('kind') in _TEMPLATE_EXPORT_KINDS,
            D.REFUSED_POLICY,
            'class template export must be a non-owner spark-main-v1 or mlx-main-v1 export',
        )
        yield entry, (None if identities_only else _clone_root_value(decoded)), t_raw


def dependencies(run,fetch):
    if 'native_exports_cid' not in run:return []
    out = [(entry['cid'],RECORD) for entry,_,_ in roots(run,fetch,identities_only=True)]
    out.extend((entry['cid'], RECORD) for entry, _, _ in class_template_roots(run, fetch, identities_only=True))
    return out


def _build_export_member_index(run, fetch):
    from mesh.runtime.fleet_native_objects import bucket, index
    seed_origin = run.get('native_faa_seed', {}).get('export_cid')
    trunk_origin = run.get('native_trunk_model', {}).get('export_cid')
    root_cids = []
    index_set = set()
    bucket_set = set()
    members = {}
    found_origin = found_trunk = False
    for entry, value, _ in list(roots(run, fetch)) + list(class_template_roots(run, fetch)):
        rcid = entry['cid']
        root_cids.append(rcid)
        found_origin |= rcid == seed_origin
        found_trunk |= rcid == trunk_origin
        idx_cid = value['object_index_cid']
        index_set.add(idx_cid)
        row = index(fetch, idx_cid)
        for b in row['buckets']:
            bucket_set.add(b['cid'])
            for r in bucket(fetch, b):
                prev = members.get(r['cid'])
                if prev is not None:
                    require(prev == r['size'], D.REFUSED_DIGEST)
                members[r['cid']] = r['size']
    return {
        'root_cids': tuple(root_cids),
        'root_set': frozenset(root_cids),
        'index_set': frozenset(index_set),
        'bucket_set': frozenset(bucket_set),
        'members': members,
        'found_origin': found_origin,
        'found_trunk': found_trunk,
    }


def read_native_blob(run,deps,fetch,cid, *, cache=None, cache_lock=None, declared_pairs=None, cache_key=None, verified_fetch=False):
    """Original accepted head + exact immutable CID path, never disk possession."""
    if 'native_exports_cid' not in run:return None
    declared = declared_pairs if declared_pairs is not None else {(e['cid'],e['record']) for e in deps}
    require((run['native_exports_cid'],RECORD_INVENTORY) in declared,D.REFUSED_RECEIPT)
    seed_origin = run.get('native_faa_seed', {}).get('export_cid')
    trunk_origin = run.get('native_trunk_model', {}).get('export_cid')
    if cache is not None:
        key = cache_key if cache_key is not None else (run['native_exports_cid'], S.RUN_OBJECTS.encode(run))
        entry = cache.get(key)
        if entry is None:
            if cache_lock is not None:
                with cache_lock:
                    entry = cache.get(key)
                    if entry is None:
                        entry = _build_export_member_index(run, fetch)
                        cache[key] = entry
            else:
                entry = _build_export_member_index(run, fetch)
                cache[key] = entry
        for rcid in entry['root_cids']:
            require((rcid, RECORD) in declared, D.REFUSED_RECEIPT)
        found_origin = entry['found_origin']
        found_trunk = entry['found_trunk']
        if cid in entry['root_set'] or cid in entry['index_set'] or cid in entry['bucket_set']:
            return fetch(cid) if verified_fetch else checked(fetch, cid)
        expected_size = entry['members'].get(cid)
        if expected_size is not None:
            raw = fetch(cid) if verified_fetch else checked(fetch, cid)
            require(type(raw) is bytes and len(raw) == expected_size, D.REFUSED_DIGEST)
            return raw
    else:
        found_origin = found_trunk = False
        for entry,value,raw in list(roots(run,fetch)) + list(class_template_roots(run,fetch)):
            require((entry['cid'],RECORD) in declared,D.REFUSED_RECEIPT)
            found_origin |= entry['cid'] == seed_origin
            found_trunk |= entry['cid'] == trunk_origin
            if cid == entry['cid']:return raw
            result = read_member(fetch,value['object_index_cid'],cid)
            if result is not None:return result
    if seed_origin is not None:
        require(found_origin, D.REFUSED_RECEIPT)
        from mesh.runtime.native_faa_pages import seed_member
        result = seed_member(run, cid, fetch)
        if result is not None:return result
    if trunk_origin is not None:
        require(found_trunk, D.REFUSED_RECEIPT)
        from mesh.runtime.native_trunk_model import member
        result = member(run, cid, fetch)
        if result is not None or run['native_trunk_model']['v'] not in (3, 4, 5):
            return result
        from mesh.runtime.native_trunk_retention import member as receiver_member
        return receiver_member(run, deps, fetch, cid)
    return None


def stage(run,fetch,put, *, readback=None, receiver_inventory=None):
    """Upstream publisher's actual bytes; no authorizer or device factory."""
    objects = {}
    seed = run.get('native_faa_seed')
    trunk = run.get('native_trunk_model')
    staged_seed = staged_trunk = False
    verified_sizes = {}
    for entry,value,raw in list(roots(run,fetch)) + list(class_template_roots(run,fetch)):
        objects[entry['cid']] = raw
        for cid,blob in walk(fetch,value['object_index_cid'],verified_sizes=verified_sizes):
            put(cid,blob)
        put(entry['cid'],raw)
        def store(data):
            cid = ids.cid(data)
            put(cid, data)
            return cid
        if trunk is not None and entry['cid'] == trunk['export_cid']:
            from mesh.runtime.native_trunk_model import stage as stage_trunk
            layout = checked(fetch, trunk['layout_cid'])
            stage_trunk(run, raw, fetch, store, layout=layout, boundary=lambda:None)
            if trunk['v'] in (3, 4, 5):
                from mesh.runtime.native_trunk_receiver import stage as stage_receiver
                require(callable(readback) and type(receiver_inventory) is bytes
                        and len(receiver_inventory) <= S.CONTROL_BYTES, D.REFUSED_RECEIPT)
                measured = stage_receiver(run, raw, layout, fetch=fetch, put=store,
                                          readback=readback, boundary=lambda:None)
                require(measured == receiver_inventory, D.REFUSED_DIGEST)
            staged_trunk = True
        if seed is not None and entry['cid'] == seed['export_cid']:
            from mesh.runtime.native_faa_seed import stage as stage_seed
            stage_seed(run, raw, fetch, store, boundary=lambda:None)
            staged_seed = True
    require((seed is None or staged_seed) and (trunk is None or staged_trunk), D.REFUSED_RECEIPT)
    return objects
