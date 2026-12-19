"""Original placed F seed, its paired durability signatures and scoped page roots."""
from mesh.control import schema as S, txn as T
from mesh.control.native_trunk_model import validate
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trunk_replication import copies
from mesh.runtime.native_trunk_seed import parent_rows, seed_q, targets, vector
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def local_rows(run, seed, rows):
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and (seed['term'], seed['version']) == (1, 0)
            and ids.cid(seed['genesis']) == seed['genesis_cid'] and S.binding_of(seed) == S.binding_of(run)
            and seed['export_cid'] == policy['export_cid'] and ids.is_hex64(seed['origin_pid'])
            and seed['q'] == seed_q(seed['run_object_cid'], seed['frag']), D.REFUSED_BINDING)
    original = E.RECEIPT_SET.decode(seed['copies'])
    keys = targets(seed['frag'])
    require(all(k in rows for k in (*keys,'op/'+seed['q'])), D.REFUSED_RECEIPT)
    parent = S.TRUNK_PARENT_V2.decode(rows[keys[-1]])
    expected = parent_rows(seed, original, parent['policy_cid'])
    require(all(rows[k] == value for k,value in zip(keys,expected)), D.REFUSED_DIGEST)
    op = S.OPERATION_RECEIPT.decode(rows['op/'+seed['q']])
    receipts = original['receipt_bytes']
    phash = T.payload_hash(dict(**S.binding_of(run), participant_id=seed['origin_pid'], incarnation=seed['origin_inc'],
                                source=seed['export_cid'], frag=seed['frag'], receipts=receipts))
    require(S.binding_of(op) == S.binding_of(run) and op['q'] == seed['q'] and op['result'] == 'OK'
            and op['payload_hash'] == phash and set(keys) <= set(op['affected_keys'])
            and op['decision_digest'] == T.payload_hash({k:op[k] for k in ('q','payload_hash','result','affected_keys')}),
            D.REFUSED_RECEIPT)
    effect = dict(run_object_cid=ids.cid(S.RUN_OBJECTS.encode(run)), **{k:seed[k] for k in
        ('term','version','frag','export_cid','model_cid','state_pages_cid','state_cid','rank_digests')})
    return parent, effect, original


def validate_original(run, seed, rows, relay, fetch):
    parent, effect, original = local_rows(run, seed, rows)
    require(copies(run, effect, original['receipt_bytes'], relay) == original, D.REFUSED_RECEIPT)
    from mesh.runtime.fleet_native_registry import inventory
    registry = inventory(checked(fetch, run['native_exports_cid']), run)
    require(any((r['cid'],r['participant_id'],r['incarnation']) ==
            (seed['export_cid'],seed['origin_pid'],seed['origin_inc']) for r in registry['exports']), D.REFUSED_AUTH)
    from mesh.runtime.native_trunk_model import _index
    _, index = _index(run, fetch)
    require(seed['frag'] < len(index['fragments']) and index['fragments'][seed['frag']] == seed['model_cid'],
            D.REFUSED_DIGEST)
    genesis_raw = seed['genesis']
    genesis = S.GENESIS_INSTALL.decode(genesis_raw)
    require(S.binding_of(genesis) == S.binding_of(run) and genesis['state'] == 'COMPLETE'
            and genesis['next_chunk'] == genesis['chunk_count'] and genesis['run_object_cid'] == seed['run_object_cid']
            and genesis['term'] == seed['source_generation'] and seed['source_revision'] > 0
            and genesis['route_generation'] == run['route_generation'], D.REFUSED_PREDECESSOR)
    deps = vector(effect, genesis_raw)
    require(ids.cid(deps) == seed['dependencies'], D.REFUSED_DIGEST)
    return parent, effect, deps


def dependencies(combined, run, fetch, add):
    """Export only the measured source and bounded roots; large page trees stay on the serving disks."""
    from types import SimpleNamespace
    by_key = {(row['domain'], row['partition'], row['k']):row['row'] for row in combined}
    def relay(peer):
        raw = by_key.get(('ownership','0',S.rest('relay-copy',peer)))
        return E.relay_copy(None if raw is None else SimpleNamespace(value=raw), peer, S.binding_of(run), fetch)
    by_partition = {}
    for row in combined:
        if row['domain'] == 'placement':
            by_partition.setdefault(row['partition'], {})[row['k']] = row['row']
    for part, rows in by_partition.items():
        for key, raw in rows.items():
            if not key.startswith('trunk-parent/'):
                continue
            parent = S.TRUNK_PARENT_V2.decode(raw)
            if 'state_pages_cid' not in parent:
                continue
            frag = parent['frag']
            origin = rows.get(targets(frag)[0])
            require(origin is not None and part == '0' and key == targets(frag)[-1], D.REFUSED_RECEIPT)
            seed = S.NATIVE_TRUNK_SEED.decode(origin)
            require(seed['frag'] == frag, D.REFUSED_BINDING)
            _, _, deps = validate_original(run, seed, rows, relay, fetch)
            index_cid = run['native_trunk_model']['index_cid']
            add(index_cid, 'native-trunk-model-index', checked(fetch, index_cid))
            add(ids.cid(origin), 'native-trunk-seed', origin)
            add(ids.cid(raw), 'trunk-parent', raw)
            add(ids.cid(deps), 'source-dependency-vector', deps)
            for entry in cbor.decode(deps):
                original = seed['genesis'] if entry['cid'] == seed['genesis_cid'] else checked(fetch, entry['cid'])
                add(entry['cid'], entry['record'], original)
        require(all(targets(S.NATIVE_TRUNK_SEED.decode(raw)['frag'])[-1] in rows
                for key,raw in rows.items() if key.startswith('native-trunk-seed/')), D.REFUSED_RECEIPT)


def member(run, deps, fetch, cid):
    """An accepted receiver root grants access only to its own groups and data pages."""
    from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
    from mesh.control.native_trunk_model import RECEIVER_PAGES
    run_cid = ids.cid(S.RUN_OBJECTS.encode(run))
    for entry in deps:
        if entry['record'] != 'native-trunk-receiver':
            continue
        row = cbor.decode(checked(fetch, entry['cid']))
        require(row.get('kind') == RECEIVER_PAGES and row.get('run_object_cid') == run_cid
                and (row.get('term'),row.get('version')) == (1,0) and type(row.get('byte_length')) is int
                and 0 < row['byte_length'] <= run['state_paging']['max_state_bytes'], D.REFUSED_BINDING)
        remaining = (row['byte_length'] + PAGE_BYTES-1)//PAGE_BYTES
        require(type(row.get('groups')) is list and len(row['groups']) == (remaining+GROUP_PAGES-1)//GROUP_PAGES,
                D.REFUSED_LIMIT)
        for group in row['groups']:
            raw = checked(fetch, group)
            pages = cbor.decode(raw)
            require(type(pages) is dict and pages.get('kind') == 'native-trunk-receiver-group'
                    and type(pages.get('pages')) is list and len(pages['pages']) == min(remaining, GROUP_PAGES)
                    and all(ids.is_cid(key) for key in pages['pages']), D.REFUSED_BINDING)
            if group == cid:
                return raw
            if cid in pages['pages']:
                return checked(fetch, cid)
            remaining -= len(pages['pages'])
    return None


def committed_effect(cut, source, body):
    """Read the actual released cold F parent and both signed copies on a rank restart."""
    run = cut._run
    require(type(body) is dict and set(body) == {'v', 'source', 'frag'} and type(body['v']) is int
            and body['v'] == 5 and body['source'] == source == validate(run)['export_cid']
            and type(body['frag']) is int and body['frag'] >= 0, D.REFUSED_BINDING)
    return _released_effect(cut, body['frag'], publisher=(cut.participant_id, cut.incarnation))


def learner_source(cut, source, body):
    """Read the signed cold F layout or committed physical parent as a numerical learner."""
    from mesh.control.native_learner_roster import learner_exports
    from mesh.runtime.fleet_native_registry import inventory
    run = cut._run
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and 'native_learner_roster' in run, D.REFUSED_POLICY)
    subject = cut.participant_id, cut.incarnation
    exports = inventory(checked(cut.blob, run['native_exports_cid']), run)['exports']
    matched = [entry for entry in learner_exports(run, exports)
               if (entry['participant_id'], entry['incarnation']) == subject]
    require(len(matched) == 1, D.REFUSED_ROLE)
    require(matched[0]['cid'] == source, D.REFUSED_AUTH)
    require(type(body) is dict and type(body.get('v')) is int and body['v'] == 6
            and body.get('source') == source and ids.is_cid(source)
            and body.get('source_head_cid') == cut.head_cid, D.REFUSED_BINDING)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    fields = {'v', 'source', 'source_head_cid'}
    if set(body) == fields | {'frag'}:
        require(type(body['frag']) is int and body['frag'] >= 0, D.REFUSED_BINDING)
        released = _released_effect(cut, body['frag'], publisher=None)
        effect = released['effect']
        return dict(source=source, source_head_cid=released['source_head_cid'],
                    frag=effect['frag'], model_cid=effect['model_cid'])
    require(set(body) == fields | {'cid', 'offset'}, D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_trunk import layout_slice
    # The layout is a public dependency of the signed run. The learner's
    # independently verified export remains its identity on the outer RPC.
    return layout_slice(cut, policy['export_cid'], dict(v=4, source=policy['export_cid'],
                        cid=body['cid'], offset=body['offset']))


def _released_effect(cut, frag, *, publisher):
    from mesh.runtime.cpu_trunk_seed import replica
    from mesh.runtime.native_trunk_replication import measure_fragment
    run = cut._run
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    keys = targets(frag)
    seed = cut.record('placement', keys[0], S.NATIVE_TRUNK_SEED).value
    require(seed['run_object_cid'] == cut._head['run_object_cid'] and seed['frag'] == frag, D.REFUSED_BINDING)
    if publisher is not None:
        require((seed['origin_pid'], seed['origin_inc']) == publisher, D.REFUSED_AUTH)
    needed = (*keys, 'op/'+seed['q'])
    rows = {key:cut._rows['placement','0',key] for key in needed if ('placement','0',key) in cut._rows}
    parent, expected, _ = validate_original(run, seed, rows, lambda peer:replica(cut, peer), cut.blob)
    def boundary():
        cut.budget.check()
        cut._participant_fences()
        cut._check_current()
    boundary()
    measured = measure_fragment(run, frag, parent['state_pages_cid'], cut.blob, boundary=boundary)
    require(expected == measured, D.REFUSED_DIGEST)
    boundary()
    return dict(source_head_cid=cut.head_cid, effect=measured)


def snapshots(cut):
    from mesh.runtime.fleet_native_initial import prepare_observed_state
    from mesh.runtime.native_trunk_receiver import initial_states
    from mesh.runtime.cpu_trunk_seed import replica
    run, policy = cut._run, validate(cut._run)
    source = checked(cut.blob, policy['export_cid'])
    layout = checked(cut.blob, policy['layout_cid'])
    rows = {key:raw for (domain,part,key),raw in cut._rows.items() if (domain,part) == ('placement','0')}
    def boundary():
        cut.budget.check()
        cut._check_current()
    empty, prepared = cbor.encode([]), []
    for frag, state, lineage in initial_states(run, source, layout, cut.blob, boundary=boundary):
        seed = cut.record('placement', targets(frag)[0], S.NATIVE_TRUNK_SEED).value
        require(seed['run_object_cid'] == cut._head['run_object_cid'] and seed['frag'] == frag, D.REFUSED_BINDING)
        validate_original(run, seed, rows, lambda peer:replica(cut, peer), cut.blob)
        received = prepare_observed_state(state,state,empty,lineage,ids.cid(empty))
        require(list(received.rank_digests) == seed['rank_digests'] and ids.cid(received.raw) == seed['state_cid'],
                D.REFUSED_DIGEST)
        prepared.append((frag,'0',received))
    boundary()
    return tuple(prepared)


RECORDS = {'native-trunk-seed', 'native-trunk-receiver', 'native-trunk-model', 'native-trunk-genesis',
           'native-trunk-model-index'}


def validate_document(label, value, run, source_rows):
    from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
    from mesh.control.native_trunk_model import RECEIVER_PAGES
    from mesh.runtime.native_trunk_model import MAX_FRAGMENTS
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and type(source_rows) is list and type(value) is dict, D.REFUSED_POLICY)
    binding = S.binding_of(run)
    raw = cbor.encode(value)
    digest = ids.cid(raw)
    seeds = [S.NATIVE_TRUNK_SEED.decode(row['row']) for row in source_rows
             if row['domain'] == 'placement' and row['partition'] == '0' and row['k'].startswith('native-trunk-seed/')]
    require(seeds and S.binding_of(value) == binding, D.REFUSED_BINDING)
    if label == 'native-trunk-seed':
        require(S.NATIVE_TRUNK_SEED.validate(value) in seeds, D.REFUSED_RECEIPT)
        return
    if label == 'native-trunk-genesis':
        S.GENESIS_INSTALL.validate(value)
        require(any(raw == seed['genesis'] for seed in seeds), D.REFUSED_RECEIPT)
        return
    if label == 'native-trunk-model-index':
        require(digest == policy['index_cid'] and value['kind'] == 'native-trunk-model-index'
                and type(value['fragments']) is list and 0 < len(value['fragments']) <= MAX_FRAGMENTS
                and all(ids.is_cid(cid) for cid in value['fragments']), D.REFUSED_DIGEST)
        return
    require(type(value.get('frag')) is int and value.get('v') == 1 and type(value['v']) is int, D.REFUSED_BINDING)
    matches = [s for s in seeds if s['frag'] == value['frag']]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    seed = matches[0]
    size = value.get('byte_length')
    require(type(size) is int and 0 < size <= run['state_paging']['max_state_bytes'], D.REFUSED_LIMIT)
    pages = (size + PAGE_BYTES-1)//PAGE_BYTES
    if label == 'native-trunk-model':
        require(digest == seed['model_cid'] and value.get('kind') == 'native-trunk-model'
                and value.get('export_cid') == policy['export_cid'] and value.get('layout_cid') == policy['layout_cid']
                and type(value.get('pages')) is list and len(value['pages']) == pages
                and all(ids.is_cid(cid) for cid in value['pages']), D.REFUSED_DIGEST)
        return
    require(label == 'native-trunk-receiver' and digest == seed['state_pages_cid'] and value.get('kind') == RECEIVER_PAGES
            and value.get('run_object_cid') == ids.cid(S.RUN_OBJECTS.encode(run))
            and all(value.get(k) == seed[k] for k in ('model_cid','term','version','state_cid','rank_digests'))
            and value.get('state_digest') == seed['state_cid'][len(ids.CID_PREFIX):]
            and type(value.get('groups')) is list and len(value['groups']) == (pages+GROUP_PAGES-1)//GROUP_PAGES
            and all(ids.is_cid(cid) for cid in value['groups']), D.REFUSED_DIGEST)


def validate_dependencies(combined, deps, fetch, *, run):
    required = set()
    def verify(cid, label, raw):
        require(checked(fetch, cid) == raw, D.REFUSED_DIGEST)
        if label in RECORDS:
            validate_document(label, cbor.decode(raw), run, combined)
        required.add((cid,label))
    dependencies(combined,run,fetch,verify)
    declared = {(row['cid'],row['record']) for row in deps}
    require(required <= declared and all(pair in required for pair in declared if pair[1] in RECORDS),
            D.REFUSED_RECEIPT)
