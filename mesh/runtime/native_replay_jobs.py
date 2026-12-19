"""Authenticated bounded native INPUT delivery on existing publication RPCs.

Both distinct subjects retain the original native qualifier. The services
partition's original receipt CAS reserves one recipient slot; signed results
are OBSERVATIONS only. This is deliberately separate from G numerical WORK,
selection, result classification, productive T58 and E/F/FAA authorization.
"""
from mesh.control import schema as S, txn as T
from mesh.control import native_replay_job as J
from mesh.control.native_worker_policy import worker
from mesh.identity.owner_capability import CapabilitySubject, verify_data_capability
from mesh.runtime.committed_reads import CommittedReads, CommittedReadCut, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


KINDS = frozenset(('native-replay-submit', 'native-replay-fetch', 'native-replay-result',
    'native-replay-observed'))


def inbox(ctx, body):
    """An exact read discovers the sender's signed descriptor, never its data."""
    require(type(body) is dict and body.get('kind') == 'native-replay-inbox', D.REFUSED_BINDING)
    if 'v' in body:
        # E0 compares top-level participant_id/incarnation with RpcAuth.
        # V2 explicitly names a different original learner under `original`;
        # the authenticated caller remains the worker on the unchanged RPC.
        require(type(body['v']) is int and body['v'] == 2 and set(body) == {'kind', 'v', 'original'} and
            type(body['original']) is dict and set(body['original']) ==
                {'participant_id', 'incarnation', 'sequence'}, D.REFUSED_BINDING)
        original = body['original']
    else:
        require(set(body) == {'kind', 'participant_id', 'incarnation', 'sequence'}, D.REFUSED_BINDING)
        original = body
    require(ids.is_hex64(original['participant_id']) and all(type(original[k]) is int and
        original[k] > 0 for k in ('incarnation', 'sequence')), D.REFUSED_BINDING)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None and original['sequence'] <= runtime.ro['replay_window_keys'], D.REFUSED_LIMIT)
    worker(runtime.ro, ctx.participant_id, ctx.incarnation)
    key = S.rest('native-replay-job', original['participant_id'], original['incarnation'], original['sequence'])
    row, _ = runtime.store.get(runtime.services_partition.key(key))
    require(row is not None, D.RETRY_UNAVAILABLE, 'original signed native job is not submitted')
    signed = cbor.decode(row.value)
    require(type(signed) is dict and set(signed) == {'job', 'join_certificate', 'worker_join_certificate'},
        D.REFUSED_RECEIPT)
    value = envelope.open_envelope(signed['job'])['_body']
    _, _, budget, cuts, _, assessed = _sources(ctx, signed, value)
    require((value['participant_id'], value['incarnation'], value['sequence']) ==
        (original['participant_id'], original['incarnation'], original['sequence']) and
        (value['worker_pid'], value['worker_inc']) == (ctx.participant_id, ctx.incarnation), D.REFUSED_ROLE)
    _close(budget, cuts, assessed)
    return row.value


def _qualify(cut, certificate):
    from mesh.control.native_capability_policy import subject_row
    member = cut.current_participant(cut.participant_id).value
    table = S.validate_capability_limits(cut.blob(cut._run['capability_limits']), cut._run)
    name = member['capacity_class']
    row = subject_row(table, name, cut.participant_id, cut.incarnation)
    subject = CapabilitySubject(cut.participant_id, cut.incarnation, member['node_pubkey'], name,
        'cuda' if name == 'spark-gb10-128' else 'mlx-metal', cut._run['model']['shape_cid'],
        member['package_digest'], row['hardware_cid'], row['benchmark_cid'])
    assessment, _ = verify_data_capability(cut, trust=cut.keeper.trust, subject=subject,
        join_certificate=certificate)
    return member, row, assessment


def _sources(ctx, body, value):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.fleet_native_registry import inventory
    require(len(cbor.encode({k:body[k] for k in
        ('job', 'join_certificate', 'worker_join_certificate')})) <= J.MAX_CONTEXT_BYTES, D.REFUSED_LIMIT)
    service = _service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    reads = getattr(ctx.context, 'committed_reads', None)
    require(runtime is not None and type(reads) is CommittedReads and
        runtime.store is service.store and service.owner_policy is not None and
        service.owner_policy.raw == S.RUN_OBJECTS.encode(runtime.ro), D.RETRY_UNAVAILABLE)
    # The general relay read keeper exposes HeadTrust for document reads.
    # Native qualification requires the EXACT real TrustStore on its keeper,
    # as original G already does. Reuse that native composition; never relax
    # capability_cut or substitute a caller's trust object on an existing cut.
    from mesh.control.services.native_execution import for_runtime
    reads = for_runtime(runtime, service.owner_policy).reads
    budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
    budget.check()
    run = runtime.ro
    J.job(value, run)
    first = reads._cut(binding=S.binding_of(run), participant_id=value['participant_id'],
        incarnation=value['incarnation'], deadline=budget.deadline, cancel=budget.cancel)
    second = CommittedReadCut(first.keeper, binding=first.binding, participant_id=value['worker_pid'],
        incarnation=value['worker_inc'], budget=budget, cache=first.cache, fetch=first._fetch)
    require(first.head_cid == second.head_cid and
        all(S.RUN_OBJECTS.encode(c._run) == S.RUN_OBJECTS.encode(run) for c in (first, second)) and
        first._head['run_object_cid'] == value['run_object_cid'], D.HEAD_BELOW_FLOOR)
    require(first.policy().raw == second.policy().raw and
        first.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    mapping = cbor.decode(first.blob(run['cluster_map_cid']))
    require(all(r['cluster_id'] == runtime.store.cluster_id for r in mapping['routes']),
        D.RETRY_UNAVAILABLE, 'native job reservation requires its original same-cluster source CAS')
    members, assessed = [], []
    for cut, cert in ((first, body['join_certificate']), (second, body['worker_join_certificate'])):
        member, row, qualification = _qualify(cut, cert)
        require(member['status'] == 'live' and member['capacity_class'] == value['capacity_class'] and
            member['package_digest'] == value['package_digest'], D.REFUSED_PACKAGE)
        members.append(member)
        assessed.append((row, qualification))
    require(all(assessed[0][0].get(k) == assessed[1][0].get(k) for k in
        ('execution_recipe_id', 'microbatch_tokens', 'accumulation')), D.REFUSED_POLICY)
    recipient = worker(run, value['worker_pid'], value['worker_inc'])
    require((recipient['capacity_class'], recipient['package_digest']) ==
        (value['capacity_class'], value['package_digest']), D.REFUSED_POLICY)
    exports = inventory(first.blob(run['native_exports_cid']), run)['exports']
    require(any((e['participant_id'], e['incarnation'], e['capacity_class'], e['cid']) ==
        (value['participant_id'], value['incarnation'], value['capacity_class'], value['source'])
        for e in exports), D.REFUSED_RECEIPT)
    require(ctx.participant_id in (value['participant_id'], value['worker_pid']), D.REFUSED_AUTH)
    member = members[0 if ctx.participant_id == value['participant_id'] else 1]
    require((member['incarnation'], member['node_pubkey'], member['package_digest']) ==
        (ctx.incarnation, ctx.signer_key, ctx.package_digest), D.REFUSED_SIGNATURE)
    signed = envelope.verify(J.JOB, body['job'], members[0]['node_pubkey'])
    require(signed.body == value, D.REFUSED_BINDING)
    require(runtime.clock() < value['expiry_unix_ms'] <= runtime.clock() +
        run['limits']['active_workflow_budget_ms'], D.REFUSED_DEADLINE)
    return service, runtime, budget, (first, second), members, assessed


def _close(budget, cuts, assessed):
    for cut, (_, assessment) in zip(cuts, assessed):
        require(assessment.data_throughput(cut.participant_id, cut.incarnation) > 0, D.REFUSED_CAPACITY)
        cut._participant_fences()
        cut._check_current()
    budget.check()


def _pin(store, tx, revision, cuts, assessed):
    """Every native qualifier input and fence participates in the SAME CAS."""
    from mesh.control.services.native_execution import NativeGrantExecution
    # Read the exact union at the ORIGINAL revision. Repeating a remote range
    # for each overlapping qualifier row consumes the original RPC allocation
    # without adding a predicate. The original per-subject checks and complete
    # MOD/value/lease/absence conjunction below remain unchanged.
    keys = []
    for cut, (_, assessment) in zip(cuts, assessed):
        for domain, partition, key, _ in assessment.sources.records:
            keys.append(S.Partition(cut.binding['run_id'], domain, partition).key(key))
        for proof in assessment.sources.fence_absences:
            p = S.Partition(cut.binding['run_id'], proof.domain, proof.partition)
            keys.append(p.key(S.rest('fence', cut.participant_id, cut.incarnation)))
    from mesh.runtime.native_training_reads import read_rows
    rows = read_rows(store, keys, revision=revision, budget=cuts[0].budget)
    for cut, (_, assessment) in zip(cuts, assessed):
        for domain, partition, key, expected in assessment.sources.records:
            p = S.Partition(cut.binding['run_id'], domain, partition)
            actual = rows[p.key(key)]
            require(actual is not None and actual.value == expected.raw, D.REFUSED_PREDECESSOR,
                    f'original qualification row differs at {p.label}/{key}')
            NativeGrantExecution._pin(tx, {key: actual}, p)
            if domain == 'members' and key == 'sess/' + cut.participant_id:
                require(actual.lease > 0, D.REFUSED_AUTH)
                tx.compares.extend(T.Txn(p).lease(key, actual.lease).compares)
        for proof in assessment.sources.fence_absences:
            p = S.Partition(cut.binding['run_id'], proof.domain, proof.partition)
            key = S.rest('fence', cut.participant_id, cut.incarnation)
            actual = rows[p.key(key)]
            require(actual is None, D.REFUSED_AUTH)
            NativeGrantExecution._pin(tx, {key: None}, p)


def ingress(ctx, body):
    """Control-only descriptor/observation; large manifest bytes use bulk Put."""
    fields = {'kind', 'job', 'join_certificate', 'worker_join_certificate'}
    require(type(body) is dict and body.get('kind') in KINDS and
        set(body) == fields | ({'observation'} if body['kind'] == 'native-replay-result' else set()) and
        all(type(body[k]) is bytes and 0 < len(body[k]) <= S.CONTROL_BYTES
            for k in ('job', 'join_certificate', 'worker_join_certificate')), D.REFUSED_BINDING)
    value = envelope.open_envelope(body['job'])['_body']
    service, runtime, budget, cuts, members, assessed = _sources(ctx, body, value)
    pid, inc, seq = value['participant_id'], value['incarnation'], value['sequence']
    job_key = S.rest('native-replay-job', pid, inc, seq)
    slot_key = S.rest('native-replay-slot', value['worker_pid'], value['worker_inc'])
    result_key = S.rest('native-replay-observation', pid, inc, seq)
    p = runtime.services_partition
    expected_sender = body['kind'] in ('native-replay-submit', 'native-replay-observed')
    require((ctx.participant_id, ctx.incarnation) ==
        ((pid, inc) if expected_sender else (value['worker_pid'], value['worker_inc'])), D.REFUSED_ROLE)
    key_raw = cbor.encode(dict(job=body['job'], join_certificate=body['join_certificate'],
        worker_join_certificate=body['worker_join_certificate']))
    if body['kind'] in ('native-replay-fetch', 'native-replay-observed'):
        rows = T.read(runtime.store, p, [job_key, result_key])
        require(rows.get(job_key) is not None and rows.get(job_key).value == key_raw, D.REFUSED_RECEIPT)
        result = rows.get(result_key)
        _close(budget, cuts, assessed)
        return cbor.encode(dict(job=body['job'], observation=b'' if result is None else result.value))
    if body['kind'] == 'native-replay-result':
        require(type(body['observation']) is bytes and 0 < len(body['observation']) <= 4096, D.REFUSED_LIMIT)
        observed = envelope.verify(J.OBSERVATION, body['observation'], members[1]['node_pubkey']).body
        J.observation(observed, body['job'])
    # Original T.commit owns lost replies, forks and receipt reconciliation.
    # Neither a new RPC deadline nor a retried request can replace the signed
    # job's original expiry/manifest/subject, or release another job's slot.
    q = T.q_key('native-replay-submit' if expected_sender else 'native-replay-result', pid, inc, seq)
    phash = T.payload_hash(body)
    def build(rows):
        tx = T.Txn(p).lineage(dict(v=1, **S.binding_of(runtime.ro))).policy(rows.get('policy'), supported_versions=(2,))
        policy = rows.decoded('policy', S.POLICY_COPIES)
        require(policy is not None and policy['run_status'] == 'TRAINING' and
            cuts[0].policy().raw == rows.get('policy').value, D.REFUSED_POLICY)
        require(getattr(runtime, 'composition', None) is not None, D.RETRY_UNAVAILABLE)
        from mesh.control.services.native_execution import for_runtime
        for_runtime(runtime, service.owner_policy)._head(tx, cuts[0], rows.revision)
        # Original publication auth is also retained, including both current
        # participant leases and role/package copies at their physical home.
        auth_keys = ['lineage', 'policy', *service.auth_keys(pid, inc),
            *service.auth_keys(value['worker_pid'], value['worker_inc'])]
        auth = T.Reads(service.p, rows.revision, {service.p.key(k):runtime.store.get(
            service.p.key(k), revision=rows.revision)[0] for k in set(auth_keys)})
        authorized = service._base(auth, service.p)
        service.authorize(authorized, auth, pid, inc)
        service.authorize(authorized, auth, value['worker_pid'], value['worker_inc'])
        service._package(auth, value['package_digest'])
        require(not authorized.success, D.REFUSED_STATE)
        tx.compares.extend(authorized.compares)
        _pin(runtime.store, tx, rows.revision, cuts, assessed)
        original, slot, result = (rows.get(k) for k in (job_key, slot_key, result_key))
        for key in (job_key, slot_key, result_key):tx.row(key, rows.get(key))
        if expected_sender:
            from mesh.control.native_departure_policy import new_work
            new_work(runtime.ro, policy, cuts[0].blob,
                ((pid, inc), (value['worker_pid'], value['worker_inc'])))
            require(original is None and slot is None and result is None, D.RETRY_UNAVAILABLE,
                'retain the original recipient slot until its result is reconciled')
            # Preparation is content addressed; membership in a signed job is
            # not numerical authority and never makes staged tensors accepted.
            raw = b''.join(service.disk.dyn_read_blob(runtime.binding, chunk['cid']) for chunk in value['chunks'])
            inputs = J.manifest(raw, value)
            require(inputs['run'] == S.RUN_OBJECTS.encode(runtime.ro), D.WRONG_RUN)
            if 'opening_head' in inputs:
                from mesh.runtime import fleet_native_opening_numerical as opening
                first = opening.head(cuts[0], pid, inc)
                require(inputs['opening_head'] == first.raw, D.REFUSED_PREDECESSOR)
                opening.pin_head(runtime.store, tx, rows.revision, first)
            tx.put(job_key, key_raw).put(slot_key, cbor.encode(dict(job_cid=ids.cid(body['job']))))
        else:
            require(original is not None and original.value == key_raw and slot is not None and
                cbor.decode(slot.value) == dict(job_cid=ids.cid(body['job'])) and result is None,
                D.REFUSED_PREDECESSOR)
            tx.put(result_key, body['observation']).delete(slot_key)
        tx.receipt(q, phash, 'OK', S.binding_of(runtime.ro))
        _close(budget, cuts, assessed)
        require(runtime.clock() < value['expiry_unix_ms'], D.REFUSED_DEADLINE)
        return tx
    result = T.commit(runtime.store, p, q=q, phash=phash,
        read_suffixes=['lineage', 'policy', job_key, slot_key, result_key], build=build, attempts=1)
    _close(budget, cuts, assessed)
    require(result.ok, result.status, result.detail)
    return cbor.encode(dict(revision=result.revision, receipt=result.receipt))


def fragment(ctx, body, *, writing):
    """Original signed job bounds both bulk directions; no arbitrary blob read."""
    if type(body) is dict and 'v' in body and not writing:
        from mesh.runtime.native_fold_source import request
        return request(ctx, body, bulk=True)
    require(type(body) is dict and set(body) == {'kind', 'job', 'join_certificate',
        'worker_join_certificate', 'index'} | ({'raw'} if writing else set()) and
        body['kind'] == ('native-replay-fragment' if writing else 'native-replay-manifest') and
        type(body['index']) is int and type(body['job']) is bytes, D.REFUSED_BINDING)
    value = envelope.open_envelope(body['job'])['_body']
    service, runtime, budget, cuts, _, assessed = _sources(ctx, body, value)
    index = body['index']
    require(0 <= index < len(value['chunks']), D.REFUSED_BINDING)
    spec = value['chunks'][index]
    key = S.rest('native-replay-job', value['participant_id'], value['incarnation'], value['sequence'])
    key_raw = cbor.encode({k:body[k] for k in ('job', 'join_certificate', 'worker_join_certificate')})
    if writing:
        require((ctx.participant_id, ctx.incarnation) ==
            (value['participant_id'], value['incarnation']), D.REFUSED_ROLE)
        raw = body['raw']
        require(type(raw) is bytes and len(raw) == spec['size'] and ids.cid(raw) == spec['cid'],
            D.REFUSED_DIGEST)
        auth = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
        service.authorize(service._base(auth, service.p), auth, ctx.participant_id, ctx.incarnation)
        service._package(auth, ctx.package_digest)
        row = worker(runtime.ro, value['worker_pid'], value['worker_inc'])
        service.disk.dyn_stage_preparations(runtime.binding, [('native-replay-manifest', raw)],
            participant=ctx.participant_id, quota=min(row['max_scratch_bytes'], service.staging_quota),
            refs=[dict(domain='services', key=key, kind='native-replay-manifest', row_cid=ids.cid(key_raw))])
    else:
        require((ctx.participant_id, ctx.incarnation) == (value['worker_pid'], value['worker_inc']), D.REFUSED_ROLE)
        record, _ = runtime.store.get(runtime.services_partition.key(key))
        require(record is not None and record.value == key_raw, D.REFUSED_RECEIPT)
        raw = service.disk.dyn_read_blob(runtime.binding, spec['cid'])
        require(type(raw) is bytes and len(raw) == spec['size'] and ids.cid(raw) == spec['cid'], D.REFUSED_DIGEST)
    _close(budget, cuts, assessed)
    return raw if not writing else cbor.encode(dict(cid=spec['cid']))
