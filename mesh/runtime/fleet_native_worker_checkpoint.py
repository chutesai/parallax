"""Read a replay recipient's accepted predecessor from its original physical publication."""
from mesh.control import schema as S, txn as T
from mesh.control.native_checkpoint_source import PART_BYTES
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def reader(fleet, original, worker, cut):
    """The caller already received the signed job and validated its predecessor."""
    def fetch(cid):
        raw = cut._fetch(cid)
        if raw is None:
            raw, = physical_parts(fleet, original, worker, cut, [cid])
        return raw

    def read(cid):
        cut._check_current()
        raw = cut.cache.get(cid, fetch, cut.budget, limit=PART_BYTES)
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        cut._check_current()
        return raw
    return read


def physical_parts(fleet, original, worker, cut, cids):
    source = getattr(fleet.reads.blob_get, 'replay_checkpoint_parts', None)
    require(callable(source), D.RETRY_UNAVAILABLE)
    cut._check_current()
    peer, parts = source(original, head=cut.head_cid, cids=cids,
        deadline=cut.budget.deadline, cancel=cut.budget.cancel)
    worker.current_relays([peer], exact=True)
    require(type(parts) is list and len(parts) == len(cids) and
        all(type(raw) is bytes and len(raw) <= PART_BYTES and ids.cid(raw) == cid
            for cid, raw in zip(cids, parts)), D.REFUSED_DIGEST)
    cut._check_current()
    return parts


def group(fleet, original, worker, cut, cids, sizes):
    # A concurrent reader may evict an entry at any point. Let the cache
    # resolve each name under its own lock and batch only actual disk misses.
    class MissingControlPart(Exception):
        pass

    def control(cid):
        raw = cut._fetch(cid)
        if raw is None:
            raise MissingControlPart
        return raw

    parts, missing = {}, []
    for cid in cids:
        cut._check_current()
        try:
            raw = cut.cache.get(cid, control, cut.budget, limit=PART_BYTES)
        except MissingControlPart:
            missing.append(cid)
            continue
        require(len(raw) == sizes[cid] and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        parts[cid] = raw
    if missing:
        physical = physical_parts(fleet, original, worker, cut, missing)
        for cid, raw in zip(missing, physical, strict=True):
            require(len(raw) == sizes[cid], D.REFUSED_DIGEST)
            parts[cid] = raw
    cut._check_current()
    return parts


def relay(ctx, body):
    from mesh.control.native_checkpoint_policy import SOURCE_POLICY, validate
    from mesh.control.native_predecessor import accepted
    from mesh.data.native_verification import NativeVerificationWork, receipt, request_bytes
    from mesh.runtime.fleet_native_checkpoint_source import _part_sizes, read_scope
    from mesh.runtime.native_replay_jobs import _sources, _close

    require(type(body) is dict and set(body) == {'kind', 'original', 'head', 'cids'} and
        body['kind'] == 'native-checkpoint-parts' and ids.is_cid(body['head']) and
        type(body['cids']) is list and 0 < len(body['cids']) <= 32 and
        all(ids.is_cid(cid) for cid in body['cids']) and len(set(body['cids'])) == len(body['cids']),
        D.REFUSED_BINDING)
    original = body['original']
    require(type(original) is dict and set(original) == {'job', 'join_certificate', 'worker_join_certificate'}
        and all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in original.values()), D.REFUSED_BINDING)
    job = envelope.open_envelope(original['job'])['_body']
    _, runtime, budget, cuts, _, assessed = _sources(ctx, original, job)
    require((ctx.participant_id, ctx.incarnation) == (job['worker_pid'], job['worker_inc']), D.REFUSED_ROLE)
    sender, _ = cuts
    require(sender.head_cid == body['head'], D.HEAD_BELOW_FLOOR)
    require(validate(sender._run) == SOURCE_POLICY, D.REFUSED_POLICY)
    identity = (job['participant_id'], job['incarnation'], job['sequence'])
    inbox = runtime.services_partition.key(S.rest('native-replay-job', *identity))
    grants = S.Partition(sender._run['run_id'], 'grants')
    key = S.rest('native-verification-assignment', *identity)
    q = T.q_key('native-verification-issue', *identity)
    keys = (inbox, grants.key(key), grants.key('op/' + q))
    rows, _ = runtime.store.get_many(keys)
    inbox_row, assignment, authorization = (rows[k] for k in keys)
    require(inbox_row is not None and inbox_row.value == cbor.encode(original), D.REFUSED_RECEIPT)
    request = request_bytes(sender._run, original)
    decision = receipt(authorization, q, dict(request=request), sender._run, key)
    require(decision.ok and assignment is not None and
        assignment.create_revision == authorization.mod_revision, D.REFUSED_RECEIPT)
    value = cbor.decode(assignment.value)
    require(type(value) is dict and set(value) == {'request', 'assignment'} and
        value['request'] == request, D.REFUSED_BINDING)
    NativeVerificationWork(request, value['assignment'], authorization.value).validate(sender._run)
    prior = accepted(sender, job)
    require(prior is not None, D.REFUSED_PREDECESSOR)

    def read(cid):
        budget.check()
        raw = runtime._publication_blob(cid)
        require(raw is not None, D.RETRY_UNAVAILABLE)
        require(type(raw) is bytes and len(raw) <= PART_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    cids = body['cids']
    with read_scope():
        sizes = _part_sizes(prior['value']['manifest_locator'], cids, sender._run, read, budget.check)
        values = []
        for cid in cids:
            raw = read(cid)
            require(len(raw) == sizes[cid], D.REFUSED_DIGEST)
            values.append(raw)
    encoded = cbor.encode(values)
    require(len(encoded) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    _close(budget, cuts, assessed)
    require(runtime.clock() < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
    return encoded
