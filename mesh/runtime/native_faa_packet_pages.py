"""Exact on-disk extents of an original signed native FAA packet."""
from mesh.control import schema as S
from mesh.control.native_faa_paging import accepted_work, work_certificate_schema, checkpoint_samples, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def descriptor(run, *, name, job, work_id, cid, size, pages, source_pages=None):
    policy = validate(run)
    require(checkpoint_samples(run) and name in ('indexer', 'router') and ids.is_cid(job)
            and type(work_id) is bytes and len(work_id) == 32 and ids.is_cid(cid), D.REFUSED_BINDING)
    require(type(size) is int and 0 < size <= min(policy['max_state_bytes'], run['native_replay_inputs']['checkpoint_quota_bytes'])
            and type(pages) is list and len(pages) == (size - 1) // policy['page_bytes'] + 1
            and all(ids.is_cid(page) for page in pages), D.REFUSED_LIMIT)
    row = dict(v=1, **S.binding_of(run), name=name, job=job, work_id=work_id, cid=cid, size=size, pages=pages)
    if accepted_work(run):
        require(type(source_pages) is list and len(source_pages) == len(pages)
                and all(ids.is_cid(page) for page in source_pages), D.REFUSED_BINDING)
        row.update(v=2, source_pages=source_pages)
    else:
        require(source_pages is None, D.REFUSED_POLICY)
    raw = cbor.encode(row)
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    return raw


def from_packet(run, name, job, work_id, packet):
    page_size = validate(run)['page_bytes']
    pages = []
    source_pages = [] if accepted_work(run) else None
    for i in range(0, len(packet), page_size):
        page = packet[i:i+page_size]
        pages.append(ids.cid(page))
        if source_pages is not None:
            source_pages.append(ids.cid(cbor.encode(page)))
    return descriptor(run, name=name, job=job, work_id=work_id, cid=ids.cid(packet), size=len(packet),
                      pages=pages, source_pages=source_pages)


def check_packet(run, index, raw, *, boundary):
    """Check the logical packet and each original physical extent under the caller's budget."""
    size = validate(run)['page_bytes']
    boundary()
    require(type(raw) is bytes and len(raw) == index['size'] and ids.cid(raw) == index['cid'] and
            len(index['pages']) == (len(raw) + size - 1) // size, D.REFUSED_DIGEST)
    for i, cid in enumerate(index['pages']):
        boundary()
        page = raw[i*size:(i+1)*size]
        require(ids.cid(page) == cid, D.REFUSED_DIGEST)
        if accepted_work(run):
            require(ids.cid(cbor.encode(page)) == index['source_pages'][i], D.REFUSED_DIGEST)
    boundary()


def verify(run, signed_work, signed_meta, index, dependencies, *, pub):
    from mesh.wire import envelope
    raw = envelope.verify('productive-work-evidence', signed_work, pub).body_bytes
    work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(raw)
    meta = S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet', signed_meta, pub).body_bytes)
    require(S.binding_of(meta) == S.binding_of(work) == S.binding_of(run)
            and work['producer_pubkey'] == pub and meta['work_cid'] == ids.cid(raw)
            and meta['work_digest'] == ids.sha256(raw)
            and meta['packet_cid'] == work['payload_cid'] and meta['packet_digest'] == work['payload_digest']
            and all(meta[k] == work[k] for k in ('name', 'participant_id', 'incarnation', 'seq', 'base_version',
                                                 'rng_context'))
            and meta['actual_tokens'] == work['productive_unmasked_tokens'] > 0
            and work['work_class'] == 'training', D.REFUSED_DIGEST)
    require(type(index) is bytes and len(index) <= S.CONTROL_BYTES and type(dependencies) is bytes
            and len(dependencies) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    row = cbor.decode(index)
    require(type(row) is dict and set(row) == {'v', *S.binding_of(run), 'name', 'job', 'work_id',
                                               'cid', 'size', 'pages'} | ({'source_pages'} if accepted_work(run) else set()),
            D.REFUSED_BINDING)
    require(index == descriptor(run, name=work['name'], job=row['job'], work_id=work['work_id'],
                                cid=work['payload_cid'], size=row['size'], pages=row['pages'],
                                source_pages=row.get('source_pages')), D.REFUSED_DIGEST)
    deps = cbor.decode(dependencies)
    require(S.dependency_vector_bytes(deps) == dependencies and
            ids.cid(dependencies) == work['dependencies'] == work['dependency_vector_cid']
            and dict(cid=ids.cid(index), record='native-faa-packet-pages') in deps, D.REFUSED_RECEIPT)
    return work, meta, row


def certificate_bytes(run, work, body):
    fields = dict(v=1, **S.binding_of(run), work_id=work['work_id'], work=body['work'], metadata=body['metadata'])
    if accepted_work(run):
        index = cbor.decode(body['index'])
        dependencies = cbor.decode(body['dependencies'])
        # Native and Python successor checks attribute these CIDs directly
        # to the same immutable services row. Recompute this exact list when
        # accepting the certificate, including every declared bounded page.
        source_cids = sorted(set(index['source_pages']) | {d['cid'] for d in dependencies})
        fields.update(v=2, index=body['index'], dependencies=body['dependencies'], source_cids=source_cids)
    return work_certificate_schema(run).encode(fields)


def copy(ctx, body, *, seal):
    """Stage checked extents or attest a full fsynced packet on this exact replica."""
    from mesh.runtime import cpu_faa_packets as packets
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.native_faa_work import window
    from mesh.runtime.native_replay_jobs import _qualify
    from mesh.wire import envelope
    service, runtime = _service(ctx), ctx.context.relay_runtime
    fields = {'kind', 'work', 'metadata', 'index', 'dependencies'}
    require(type(body) is dict and set(body) == (fields if seal else fields | {'offset', 'page'})
            and body['kind'] == ('native-faa-packet-seal' if seal else 'native-faa-packet-page'), D.REFUSED_BINDING)
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    budget.check()
    from mesh.control.services.native_execution import for_runtime
    service = ctx.context.publication_service
    require(service.owner_policy is not None and runtime.store is service.store and
            service.owner_policy.raw == S.RUN_OBJECTS.encode(runtime.ro), D.REFUSED_POLICY)
    reads = for_runtime(runtime, service.owner_policy).reads
    cut = reads._cut(binding=S.binding_of(runtime.ro), participant_id=ctx.participant_id,
        incarnation=ctx.incarnation, deadline=budget.deadline, cancel=budget.cancel)
    member = cut.current_participant(ctx.participant_id).value
    pub = member['node_pubkey']
    require(ctx.signer_key == pub and member['package_digest'] == ctx.package_digest and
            member['incarnation'] == ctx.incarnation and member['status'] == 'live', D.REFUSED_AUTH)
    work, meta, index = verify(cut._run, body['work'], body['metadata'], body['index'], body['dependencies'], pub=pub)
    require((work['participant_id'], work['incarnation']) == (ctx.participant_id, ctx.incarnation), D.WRONG_INCARNATION)
    terminals = set()
    history = window(cut, work['capture_seq'], retain_terminal=terminals.add if seal else None)
    original = history[-1]
    signed = cbor.decode(original['checkpoint']['request'])
    _, _, qualification = _qualify(cut, signed['join_certificate'])
    base = cut.record('services', 'faa/' + work['name'], S.FAA_RECORD_V2)
    require(all(base.cid == item['job']['faa_bases'][work['name']] for item in history)
            and base.value['version'] == work['base_version']
            and all(base.value[k] == meta[k] for k in ('term','version','round','cohort_digest','proposal_cid','proposal_digest'))
            and original['assignment']['job_cid'] == index['job'], D.REFUSED_PREDECESSOR)
    mask = b''.join(item['assignment']['mask'] for item in history)
    inputs = cbor.encode(dict(v=1, origins=[item['origin'] for item in history]))
    require(work['input_tokens'] == len(mask) and work['productive_unmasked_tokens'] == sum(mask)
            and work['measurement_cid'] == ids.cid(mask) and work['seq'] == original['observed']['after']['steps']
            and work['original_deadline_unix_ms'] == min(item['origin']['expires'] for item in history)
            and work['policy_cid'] == ids.cid(cut.policy().raw) and work['assignment_cid'] ==
            ids.cid(inputs), D.REFUSED_DIGEST)
    peer = ids.peer_id(envelope.pubkey_of_seed(runtime.node.seed))
    # Re-read the exact physical replica, package and subject lease. Read-only
    # compares at both boundaries catch changes on the relay during fsync.
    def current():
        budget.check()
        require(not runtime._stop.is_set(), D.RETRY_NOT_LEADER)
        require(runtime.clock() < work['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        keys = ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation), S.rest('relay-copy', peer)]
        rows = service._read(service.p, keys)
        tx = service._base(rows, service.p)
        service.authorize(tx, rows, ctx.participant_id, ctx.incarnation)
        service._package(rows, ctx.package_digest)
        replica = service._replica(rows, peer, tx, budget=budget)
        candidates = cut._relay_candidates()['entries']
        require(any(entry['peer_id'] == peer and entry['failure_domain'] == replica['failure_domain']
                    for entry in candidates), D.NOT_IN_RELAY_SET)
        runtime.verify_relay_read(peer, head_cid=cut.head_cid, deadline=budget.deadline, cancel=budget.cancel)
        require(service.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        require(qualification.data_throughput(ctx.participant_id, ctx.incarnation) > 0, D.REFUSED_CAPACITY)
        cut._participant_fences()
        cut._check_current()
        return replica

    replica = current()
    def closing():
        require(current() == replica, D.REFUSED_PREDECESSOR)

    cert = certificate_bytes(cut._run, work, body)
    ref = dict(domain='services', kind='native-faa-work', key='native-faa-work-cert/'+work['work_id'].hex(),
               certificate_cid=ids.cid(cert))
    disk = service.disk
    page_bytes = validate(cut._run)['page_bytes']
    def stage(items):
        return disk.dyn_stage_preparations(cut.binding, items, participant=ctx.participant_id,
                                            quota=service.staging_quota, refs=[ref], before_pin=budget.check)
    if not seal:
        offset, page = body['offset'], body['page']
        require(type(offset) is int and 0 <= offset < len(index['pages']) and type(page) is bytes and
                len(page) == min(page_bytes, index['size'] - offset * page_bytes) and
                ids.cid(page) == index['pages'][offset], D.REFUSED_DIGEST)
        cid, = stage([('native-faa-packet-page', page)])
        require(cid == index['pages'][offset] and disk.dyn_read_blob(cut.binding, cid, budget=budget) == page,
                D.REFUSED_DIGEST)
        closing()
        return cbor.encode(dict(cid=cid))
    with budget.locked(disk._dyn_prepare_lock):
        pages = []
        for i, cid in enumerate(index['pages']):
            budget.check()
            raw = disk.dyn_read_blob(cut.binding, cid, budget=budget)
            require(len(raw) == min(page_bytes, index['size'] - i * page_bytes) and ids.cid(raw) == cid,
                    D.REFUSED_DIGEST)
            if accepted_work(cut._run):
                require(ids.cid(cbor.encode(raw)) == index['source_pages'][i], D.REFUSED_DIGEST)
            pages.append(raw)
        packet = b''.join(pages)
        require(ids.cid(packet) == work['payload_cid'], D.REFUSED_DIGEST)
        # A packet replica can later win the FAA election independently of
        # the services importer. Preserve every original T24 preimage on the
        # same quota-attributed disk that issues the fsync receipt.
        stage([('faa-packet', packet), ('productive-work-evidence', body['work']),
               ('native-faa-work-body', S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)),
               ('productive-mask', mask), ('native-faa-update-inputs', inputs), ('policy-copy', cut.policy().raw),
               *(('native-faa-terminal', raw) for raw in sorted(terminals)),
               ('faa-packet-metadata', body['metadata']), ('native-faa-packet-pages', body['index']),
               ('dependency-vector', body['dependencies'])])
        return packets.receipt(disk, cut.binding, body['work'], body['metadata'], seed=runtime.node.seed,
                               failure_domain=replica['failure_domain'], before_sign=closing)
