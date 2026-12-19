"""Authenticated bounded publication of complete canonical numerical bytes."""
from threading import Lock
from weakref import WeakKeyDictionary

from mesh.control import schema as S, txn as T
from mesh.control.native_checkpoint_policy import validate
from mesh.data.native_checkpoint import NativeCanonicalCheckpoint, identity
from mesh.data.native_verification import NativeVerification, NativeVerificationWork
from mesh.runtime.fleet_native_checkpoint import CheckpointPublication, PART_BYTES, MAX_MANIFEST
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from mesh.runtime.fleet_formats import tensors as V


_PARSES, _PARSE_LOCK = WeakKeyDictionary(), Lock()


def ingress(ctx, body):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    disk = _service(ctx).disk
    with _PARSE_LOCK:
        cache = _PARSES.setdefault(disk, V.TypedDecodeCache())
    with V.unpacking_scope(shared=cache):
        return _ingress(ctx, body)


FIELDS = {'work', 'result', 'manifest_cid', 'manifest_parts'}
KINDS = frozenset(('native-checkpoint-manifest', 'native-checkpoint-part', 'native-checkpoint-parts',
    'native-checkpoint-publish'))


def descriptor(body):
    require(ids.is_cid(body['manifest_cid']) and type(body['manifest_parts']) is list and
        0 < len(body['manifest_parts']) <= MAX_MANIFEST//PART_BYTES and
        all(type(row) is dict and set(row) == {'cid', 'size'} and ids.is_cid(row['cid']) and
            type(row['size']) is int and 0 < row['size'] <= PART_BYTES for row in body['manifest_parts']) and
        all(row['size'] == PART_BYTES for row in body['manifest_parts'][:-1]), D.REFUSED_BINDING)


def manifest(body, read, *, boundary):
    pieces = []
    for row in body['manifest_parts']:
        boundary()
        raw = read(row['cid'])
        require(type(raw) is bytes and len(raw) == row['size'] and ids.cid(raw) == row['cid'], D.REFUSED_DIGEST)
        pieces.append(raw)
    raw = b''.join(pieces)
    require(ids.cid(raw) == body['manifest_cid'], D.REFUSED_DIGEST)
    return raw


def _ingress(ctx, body):
    from mesh.runtime.native_replay_jobs import _sources, _close
    from mesh.data.service import DataService
    kind = body.get('kind') if type(body) is dict else None
    extra = ({'index', 'raw'} if kind == 'native-checkpoint-manifest' else
        {'cid', 'raw'} if kind == 'native-checkpoint-part' else {'parts'} if kind == 'native-checkpoint-parts' else set())
    require(kind in KINDS and set(body) == {'kind', *FIELDS, *extra}, D.REFUSED_BINDING)
    descriptor(body)
    work = NativeVerificationWork.decode(body['work'])
    original = NativeVerification._request(work.request)
    job = envelope.open_envelope(original['job'])['_body']
    service, runtime, budget, cuts, _, assessed = _sources(ctx, original, job)
    validate(runtime.ro)
    require((ctx.participant_id, ctx.incarnation) == (job['participant_id'], job['incarnation']), D.REFUSED_ROLE)
    from mesh.control.native_checkpoint_source import enabled, from_parts
    locator = from_parts(body['manifest_cid'], body['manifest_parts']) if enabled(runtime.ro) else None
    key, q, payload = identity(work, body['result'], body['manifest_cid'], runtime.ro, manifest_locator=locator)
    ref = dict(domain='grants', key='op/'+q, payload_hash=T.payload_hash(payload))
    read = lambda cid:service.disk.dyn_read_blob(runtime.binding, cid)
    if kind != 'native-checkpoint-publish':
        if kind == 'native-checkpoint-manifest':
            require(type(body['index']) is int and 0 <= body['index'] < len(body['manifest_parts']), D.REFUSED_BINDING)
            spec = body['manifest_parts'][body['index']]
            require(type(body['raw']) is bytes and len(body['raw']) == spec['size'] and
                ids.cid(body['raw']) == spec['cid'], D.REFUSED_DIGEST)
            items = [(spec['cid'], body['raw'])]
        else:
            parts = body['parts'] if kind == 'native-checkpoint-parts' else [dict(cid=body['cid'], raw=body['raw'])]
            require(type(parts) is list and 0 < len(parts) <= 128 and
                all(type(part) is dict and set(part) == {'cid', 'raw'} and ids.is_cid(part['cid']) and
                    type(part['raw']) is bytes and 0 < len(part['raw']) <= PART_BYTES for part in parts) and
                len({part['cid'] for part in parts}) == len(parts) and len(cbor.encode(body)) <= S.BULK_BYTES,
                D.REFUSED_BINDING)
            source = CheckpointPublication(manifest(body, read, boundary=budget.check), runtime.ro,
                read, boundary=budget.check)
            sizes = {}
            for row in source.value['objects'].values():
                for i, cid in enumerate(row['parts']):
                    size = min(PART_BYTES, row['size']-i*PART_BYTES)
                    require(cid not in sizes or sizes[cid] == size, D.REFUSED_BINDING)
                    sizes[cid] = size
            items = []
            for part in parts:
                require(part['cid'] in sizes and len(part['raw']) == sizes[part['cid']] and
                    ids.cid(part['raw']) == part['cid'], D.REFUSED_DIGEST)
                items.append((part['cid'], part['raw']))
        rows = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
        service.authorize(service._base(rows, service.p), rows, ctx.participant_id, ctx.incarnation)
        service._package(rows, ctx.package_digest)
        service.disk.dyn_stage_preparations(runtime.binding, [('native-canonical-checkpoint', raw) for _, raw in items],
            participant=ctx.participant_id, quota=min(service.staging_quota,
                runtime.ro['native_replay_inputs']['checkpoint_quota_bytes']), refs=[ref])
        if kind in ('native-checkpoint-part', 'native-checkpoint-parts'):
            # Pure preparation on already staged, CID-checked original bytes.
            # Final G still reads/re-hashes the ENTIRE closure and repeats all
            # schemas, observations, source/lease/fence/receipt and CAS checks.
            # No trusted numerical result or authority is cached here.
            incoming = {cid for cid,_ in items}
            from mesh.wire.status import DynError
            for cid, row in source.value['objects'].items():
                budget.check()
                if row['parts'][-1] not in incoming:continue
                try:
                    original = source.read(cid)
                except DynError as exc:
                    if exc.status != D.REFUSED_PREDECESSOR:raise
                    continue  # Other original parts have not arrived yet.
                samples = source.value.get('samples')
                if samples is not None and cid == samples['cid']:
                    from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
                    from mesh.runtime.fleet_native_faa_samples import read as read_sample
                    view = CheckpointReadback(runtime.ro, source.read, boundary=budget.check)
                    read_sample(view, cid, batch_id=samples['batch_id'], actual_tokens=samples['actual_tokens'],
                                boundary=budget.check)
                else:
                    V.unpack(original)
        _close(budget, cuts, assessed)
        return cbor.encode(dict(cids=[cid for cid, _ in items]) if kind == 'native-checkpoint-parts' else
            dict(cid=items[0][0]))
    data = getattr(getattr(runtime, 'composition', None), 'data_service', None)
    require(type(data) is DataService, D.RETRY_UNAVAILABLE)
    raw = manifest(body, read, boundary=budget.check)
    def fetch(cid):
        budget.check()
        return raw if cid == body['manifest_cid'] else read(cid)
    # Original durable staging/reclamation lock covers the original G CAS.
    # Receipt references retain all bytes after an ambiguous result/restart.
    with budget.locked(data._lock), budget.locked(service.disk._dyn_prepare_lock):
        require(data.authority is not None and not data._stop.is_set(), D.RETRY_NOT_LEADER)
        outcome = NativeCanonicalCheckpoint(data.authority).publish(work, body['result'],
            body['manifest_cid'], fetch, deadline=budget.deadline, manifest_locator=locator)
        require(outcome.ok, outcome.status, outcome.detail)
        publication = CheckpointPublication(raw, runtime.ro, read, boundary=budget.check)
        parts = {row['cid'] for row in body['manifest_parts']}
        parts.update(cid for row in publication.value['objects'].values() for cid in row['parts'])
        service.disk.dyn_reference_preparations(runtime.binding, parts, ref, committed=True,
            participant=ctx.participant_id)
    _close(budget, cuts, assessed)
    return cbor.encode(dict(v=1, receipt=outcome.receipt, revision=outcome.revision))
