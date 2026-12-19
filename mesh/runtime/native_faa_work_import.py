"""Elected services T58 import of original native work and two physical packet receipts."""
from mesh.control import members as M, native_training_source as N, schema as S, txn as T
from mesh.control.native_predecessor import names as checkpoint_keys
from mesh.runtime import cpu_faa_packets as packets, native_faa_work as W
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def identity(body, run):
    require(type(body) is dict and set(body) == {'kind', 'work', 'metadata', 'index', 'dependencies', 'receipts'}
            and body['kind'] == 'native-faa-work-import', D.REFUSED_BINDING)
    from mesh.runtime.native_faa_packet_pages import verify
    work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(body['work'])['body'])
    work, _, descriptor = verify(run, body['work'], body['metadata'], body['index'], body['dependencies'],
                                 pub=work['producer_pubkey'])
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    copies = RECEIPT_SET.decode(body['receipts'])
    require(packets.receipt_set(run, body['work'], body['metadata'], copies['receipt_bytes']) == body['receipts'],
            D.REFUSED_RECEIPT)
    wid = work['work_id'].hex()
    return work, descriptor, copies, T.q_key('native-faa-work-import', wid), T.payload_hash(body)


def _pin_sources(runtime, tx, cut, revision, history):
    """Compare each original source row at the same MVCC revision as the elected CAS."""
    from mesh.runtime.native_training_reads import read_rows
    pid, inc = cut.participant_id, cut.incarnation
    keys = set()
    for item in history:
        seq = item['source']['sequence']
        for domain in ('ownership', 'services'):
            key = N.key_for(pid, inc, seq)
            keys.update(((domain, key), (domain, 'source/'+key)))
        for key in checkpoint_keys(pid, inc, seq):
            keys.add(('grants', key))
        keys.update((('grants', S.rest('native-training', pid, inc, seq)),
                     ('grants', 'op/' + T.q_key('native-training', pid, inc, seq))))
    for name in ('indexer', 'router'):
        keys.add(('services', 'faa/'+name))
    homes = {domain: S.Partition(runtime.ro['run_id'], domain) for domain, _ in keys}
    physical = read_rows(runtime.store, [homes[d].key(k) for d, k in keys], revision=revision, budget=cut.budget)
    guards = {d: T.Txn(p) for d,p in homes.items()}
    for domain, key in keys:
        p = homes[domain]
        row = physical[p.key(key)]
        require(row is not None and row.value == cut._rows.get((domain, '0', key)) and row.lease == 0
                and 0 < row.mod_revision <= cut._source(domain, '0')['revision'], D.REFUSED_PREDECESSOR)
        guards[domain].mod(key, row.mod_revision)
    for guard in guards.values():
        tx.compares.extend(guard.compares)


def physical_measurement(cut, work, history, *, fetch):
    """Rebuild both kernel packets from their independently certified G sample extents."""
    from mesh.runtime.fleet_faa_read import verify_copies
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.native_faa_pages import assemble
    def state(row):
        accepted_version(cut, row, row.value['name'])
        raw = assemble(row.value, cut._run, fetch, boundary=cut._check_current)
        verify_copies(cut, row.value, raw)
        return raw
    def read_many(cids):
        return [fetch(cid) for cid in cids]
    return W._derive(cut, work['capture_seq'], history, readers=lambda _: read_many,
                     read_states=lambda rows: {name: state(row) for name, row in rows.items()})[work['name']]


def request(ctx, body):
    from mesh.control.services.native_execution import for_runtime
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.native_replay_jobs import _pin, _qualify

    service = _service(ctx)
    runtime = ctx.context.relay_runtime
    run, p = runtime.ro, S.Partition(runtime.ro['run_id'], 'services')
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    budget.check()
    lead = runtime.leaders.get(('services', 'source-proj'))
    require(lead is not None, D.RETRY_NOT_LEADER)
    T.require_service(lead.guard, p, 'source-proj')
    work, descriptor, copies, q, phash = identity(body, run)
    pid, inc = ctx.participant_id, ctx.incarnation
    require((work['participant_id'], work['incarnation'], work['producer_pubkey']) ==
            (pid, inc, ctx.signer_key), D.REFUSED_AUTH)
    require(runtime.store is service.store and service.owner_policy is not None
            and service.owner_policy.raw == S.RUN_OBJECTS.encode(run), D.REFUSED_POLICY)
    executor = for_runtime(runtime, service.owner_policy)
    cut = executor.reads._cut(binding=S.binding_of(run),
        participant_id=pid, incarnation=inc, deadline=budget.deadline, cancel=budget.cancel)
    require(all(row['cluster_id'] == runtime.store.cluster_id for row in
                cbor.decode(cut.blob(run['cluster_map_cid']))['routes']), D.RETRY_UNAVAILABLE)
    # An issued grant can be nested inside an archived request-index record.
    # Retain the exact measured preimages that T24 will resolve by content ID.
    terminal_records = set()
    history = W.window(cut, work['capture_seq'], retain_terminal=terminal_records.add)
    current = history[-1]
    member, criteria, assessment = _qualify(cut, cbor.decode(current['checkpoint']['request'])['join_certificate'])
    require(member['package_digest'] == ctx.package_digest and current['origin']['job'] == descriptor['job'],
            D.REFUSED_AUTH)
    def fetch(cid):
        budget.check()
        raw = runtime._publication_blob(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw
    measured = physical_measurement(cut, work, history, fetch=fetch)
    require(all(measured[k] == body[k] for k in ('dependencies', 'index'))
            and envelope.verify('productive-work-evidence', body['work'], ctx.signer_key).body_bytes == measured['work']
            and envelope.verify('faa-packet', body['metadata'], ctx.signer_key).body_bytes == measured['metadata'],
            D.REFUSED_DIGEST)
    wid = work['work_id'].hex()
    wk = 'productive-work/'+wid
    rk, ck = S.rest('receipt','faa-packet',wid,0), 'native-faa-work-cert/'+wid
    scope = 'source-copy'
    replay = S.rest('replay','index',scope)
    cursor = M.PROJECTION_CURSOR.encode(dict(v=1, term=1, source_partition='0', source_lineage=run['lineage_id'],
        source_generation=work['source_generation'], floor_generation=work['source_generation'],
        source_revision=work['source_revision'], source_digest=current['source']['source_digest'],
        dependencies=work['dependencies'], heartbeat_seq=0, fresh_until=0, lease_generation=0))
    from mesh.runtime.native_faa_packet_pages import certificate_bytes
    cert = certificate_bytes(run, work, body)
    effects = {wk: measured['work'], 'source/'+wk:cursor, rk:body['receipts'], ck:cert}
    copies_keys = [S.rest('relay-copy', peer) for peer in copies['replica_ids']]
    keys = ['lineage','policy','genesis','route', *service.auth_keys(pid, inc), *effects, replay, *copies_keys]
    def closing():
        budget.check()
        require(not runtime._stop.is_set(), D.RETRY_NOT_LEADER)
        require(runtime.clock() < work['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        require(assessment.data_throughput(pid, inc) > 0, D.REFUSED_CAPACITY)
        cut._participant_fences()
        cut._check_current()
    def build(reads):
        closing()
        tx = T.Txn(p).lineage(dict(v=1, **cut.binding)).leader(lead.guard, service='source-proj')
        T.effect_policy(tx, reads, run, service.owner_policy, fetch)
        require(reads.get('policy').value == cut.policy().raw, D.REFUSED_POLICY)
        genesis, route = reads.decoded('genesis', S.GENESIS_INSTALL), reads.decoded('route', S.ROUTE_RECORD)
        require(genesis is not None and route is not None and genesis['state'] == 'COMPLETE'
                and S.binding_of(genesis) == cut.binding and route['run_object_cid'] ==
                genesis['run_object_cid'] == cut._head['run_object_cid'] and
                route['route_generation'] == run['route_generation'], D.REFUSED_POLICY)
        tx.row('genesis', reads.get('genesis')).enabled(reads.get('route'))
        from mesh.control.native_member_projection import pin
        term = service.authorize(tx, reads, pid, inc)
        pin(runtime.store, tx, reads, cut, term, now_ms=runtime.clock())
        service._package(reads, ctx.package_digest)
        executor._head(tx, cut, reads.revision)
        _pin(runtime.store, tx, reads.revision, [cut], [(criteria, assessment)])
        _pin_sources(runtime, tx, cut, reads.revision, history)
        for key in packets.verify_receipts(reads, body['receipts'], body['work'], body['metadata'],
                                           binding=cut.binding, fetch=fetch):
            tx.row(key, reads.get(key))
        for key, raw in effects.items():
            require(reads.get(key) is None, D.REFUSED_DUPLICATE)
            tx.absent(key).put(key, raw)
        tx.charge_replay(scope, reads.get(replay), live_window=run['limits']['replay_window_keys'],
                         source_lineage=run['lineage_id'])
        tx.receipt(q, phash, 'OK', dict(v=1, **cut.binding))
        from mesh.runtime.native_training_reads import pin_checked_versions
        pin_checked_versions(runtime.store, tx, revision=reads.revision, budget=budget)
        closing()
        return tx

    # Recheck the current destination authorization before quota-attributed
    # staging. The elected transaction repeats it at its own physical revision.
    auth_rows = T.read(runtime.store, p, ['policy', *service.auth_keys(pid, inc)])
    auth = T.Txn(p)
    T.effect_policy(auth, auth_rows, run, service.owner_policy, fetch)
    service.authorize(auth, auth_rows, pid, inc)
    service._package(auth_rows, ctx.package_digest)
    require(runtime.store.txn(auth.compares, []).succeeded, D.REFUSED_AUTH)

    # Packet bytes are durable, quota-attributed data. The control snapshot only
    # carries small certificates, the cursor and the two physical receipts.
    ref = dict(domain='services', key='op/'+q, payload_hash=phash)
    with budget.locked(service.disk._dyn_prepare_lock):
        closing()
        service.disk.dyn_stage_preparations(run, [('faa-packet', measured['packet'])], participant=pid,
                                             quota=service.staging_quota, refs=[ref], before_pin=closing, budget=budget)
        for raw in (measured['work'], body['work'], body['metadata'], measured['mask'], measured['inputs'],
                    body['index'], body['dependencies'], body['receipts'], cert, cut.policy().raw, *terminal_records):
            budget.check()
            runtime.sink.put(ids.cid(raw), raw)
            require(fetch(ids.cid(raw)) == raw, D.REFUSED_DIGEST)
        outcome = T.commit(runtime.store, p, q=q, phash=phash, read_suffixes=keys, build=build)
    if outcome.ok:
        closing()
        rows = T.read(runtime.store, p, list(effects))
        require(all(rows.get(k) is not None and rows.get(k).value == raw
                    and rows.get(k).mod_revision == outcome.revision for k, raw in effects.items()),
                D.REFUSED_RECEIPT)
    return outcome
