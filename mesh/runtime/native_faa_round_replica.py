"""Validate an unsettled native FAA successor against its original proof before physical replication."""
from mesh.control import schema as S, txn as T
from mesh.runtime import native_faa_round_proof as proof
from mesh.runtime.native_faa_assignment import topology
from mesh.runtime.native_faa_round_staging import STAGED, key, decision, proof_keys, retained
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def verify_preparation(source, signed, *, budget, copy=None):
    """Independently reproduce a prepared successor on the receiving relay before it may stage or ACK it."""
    from mesh.control.native_faa_paging import accepted_work, productive_version
    from mesh.control.services.native_execution import for_runtime
    from mesh.runtime import native_faa_pages as pages
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
    from mesh.runtime.committed_reads import CommittedReads
    from mesh.runtime.native_faa_round_bundle import proposal_schema
    from mesh.runtime.native_faa_round_replay import replay as reproduce
    from mesh.runtime.native_training_reads import pin_checked_versions
    runtime, home = source.r, source.p
    require(accepted_work(runtime.ro), D.REFUSED_POLICY)
    metadata = S.FAA_STATE_METADATA.validate(envelope.open_envelope(signed)['_body'])
    name = metadata['name']
    version = productive_version(runtime.ro, metadata['version'])
    require((metadata['term'], metadata['round']) == (version+1, version), D.REFUSED_PREDECESSOR)
    initial = topology(source, budget)
    from mesh.control.services.native_initial_verifier import faa_selection
    verifier, assignment, _ = faa_selection(initial, name, sequence=version)
    elected = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    members = [(elected[r+'_pid'], elected[r+'_inc']) for r in ('owner','verifier')]
    auth = [k for pid, inc in members for k in PublicationService.auth_keys(pid, inc)]
    stage_q = T.q_key('native-faa-round-stage', name, version)
    leader = S.svc_key('faa-'+name, home)
    keys = (*proof_keys(name, version), key(name, version), 'op/'+stage_q, 'policy', 'lineage', 'route', 'faa-pending/'+name, *auth)
    reads = T.read(runtime.store, home, [leader, *keys])
    row = reads.get(leader)
    require(row is not None and row.lease > 0, D.RETRY_NOT_LEADER)
    election = T.ElectionGuard(leader, row.mod_revision, row.value, row.lease)
    tx = T.Txn(home).lineage(dict(v=1, **S.binding_of(runtime.ro))).leader(election, service='faa-'+name)
    T.effect_policy(tx, reads, runtime.ro, initial.policy, initial.fetch)
    tx.enabled(reads.get('route'))
    parent, _, close_parent, _ = source.original(name, budget)
    original = reads.get(key(name, version))
    receipt_row = reads.get('op/'+stage_q)
    require(original is not None and receipt_row is not None and all(r.lease == 0 and r.version == 1 and
            r.create_revision == r.mod_revision == original.create_revision for r in (original,receipt_row)),
            D.REFUSED_PREDECESSOR)
    value = STAGED.decode(original.value)
    record = S.FAA_RECORD_V2.decode(value['record'])
    outcome = S.FAA_OUTCOME_V2.decode(value['outcome'])
    proposal = proposal_schema(runtime.ro, version).decode(value['proposal'])
    expected = {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}
    require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'TRAINING' and
            S.binding_of(value) == S.binding_of(record) == S.binding_of(proposal) == S.binding_of(outcome) ==
            S.binding_of(runtime.ro) and (name,version) == (value['name'],proposal['version']) and
            value['metadata'] == signed and expected == metadata and record['base'] == parent['version'] == version - 1
            and ids.cid(S.FAA_RECORD_V2.encode(parent)) == proposal['parent_cid'] == record['source_cid'] and
            record['state_cid'] == proposal['state_cid'] and ids.cid(value['proposal']) == record['proposal_cid'] and
            ids.cid(value['dependencies']) == record['dependencies'] and
            ids.cid(value['aggregation']) == proposal['aggregation_cid'], D.REFUSED_DIGEST)
    runtime.trust.verify_native_faa_metadata(signed, elected_signer_kid=ids.kid(runtime.plan.control_service_pubkey),
        expected=expected, run_object_env=initial.policy.signed, run_object_cid=initial.run_cid)
    proof_row = reads.get(proof.rows(name, version).proof)
    require(proof_row is not None and value['proof_digest'] == ids.sha256(proof_row.value), D.REFUSED_RECEIPT)
    q, digest = decision(name, proof_row.value, version)
    operation = S.OPERATION_RECEIPT.decode(receipt_row.value)
    require(S.binding_of(operation) == S.binding_of(runtime.ro) and
            (operation['q'],operation['payload_hash'],operation['result']) == (q,digest,'OK') and
            key(name, version) in operation['affected_keys'] and operation['decision_digest'] ==
            T.payload_hash({k:operation[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    for k in keys:
        tx.row(k, reads.get(k))
    for pid, inc in members:
        PublicationService.authorize(tx, reads, pid, inc)
    tx.compares.extend(close_parent())
    execution = for_runtime(runtime, initial.policy)
    reader = CommittedReads(execution.reads.keeper, fetch=runtime.current_sources.blob)
    cut = reader._cut(binding=S.binding_of(runtime.ro), participant_id=verifier['participant_id'],
                      incarnation=verifier['incarnation'], deadline=budget.deadline, cancel=budget.cancel)
    execution._head(tx, cut, reads.revision)
    pin_checked_versions(runtime.store, tx, revision=reads.revision, budget=budget)
    def current():
        budget.check()
        cut._check_current()
        require(runtime.clock() < value['expiry_unix_ms'], D.REFUSED_DEADLINE)
        tx.check_budget()
        require(runtime.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        budget.check()
        return tuple(tx.compares)
    current()
    measured = reproduce(cut, name)
    guard, _ = retained(reads, initial, name, measured)
    require(measured.queue == reads.get('faa-pending/'+name).value and measured.expiry_ms == value['expiry_unix_ms']
            and guard.inputs.prepared.raw == measured.state and ids.cid(measured.state) == record['state_cid'],
            D.REFUSED_PREDECESSOR)
    if 'anchors' in proposal:
        from mesh.runtime.native_faa_anchor_manifest import build as anchors
        require(anchors(runtime.ro, name, measured.state, budget.check) == proposal['anchors'], D.REFUSED_DIGEST)
    parts = {record['dependencies']:value['dependencies']}
    def remember(raw):
        budget.check()
        cid = ids.cid(raw)
        parts[cid] = raw
        return cid
    entry = pages.stage(measured.state, run=runtime.ro, name=name, version=version, put=remember, boundary=budget.check)
    require(entry in cbor.decode(value['dependencies']), D.REFUSED_DIGEST)
    verified = runtime.trust.verify_paged_faa_state(signed, elected_signer_kid=ids.kid(runtime.plan.control_service_pubkey),
        expected=expected, run_object_env=initial.policy.signed, run_object_cid=initial.run_cid,
        read_blob=parts.get, deadline=budget.deadline, cancel=budget.cancel)
    current()
    if copy is None:
        return verified
    return copy(verified, parts, entry, current, members[0])


def copy_request(ctx, request):
    """An authenticated owner asks this particular physical peer to persist its own replay."""
    from mesh.runtime import native_faa_pages as pages
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.backbone.dyn_service import HandlerResult
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.native_faa_reader import CommittedNativeMetadata
    require(set(request) == {'kind','name','metadata','replicas'} and request['name'] in S.FAA_NAMES and
            type(request['replicas']) is list and len(request['replicas']) == len(set(request['replicas'])) == 2
            and all(type(peer) is bytes for peer in request['replicas']) and type(request['metadata']) is bytes
            and len(request['metadata']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    service = _service(ctx)
    runtime = ctx.context.relay_runtime
    peer = ids.peer_id(runtime.node.node_pubkey)
    require(peer in request['replicas'], D.NOT_IN_RELAY_SET)
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    replica_key = S.rest('relay-copy', peer)
    caller = ctx.participant_id, ctx.incarnation
    def authorized():
        budget.check()
        require(not runtime._stop.is_set(), D.RETRY_UNAVAILABLE)
        reads = service._read(service.p, ['lineage','policy', replica_key, *service.auth_keys(*caller)])
        tx = service._base(reads, service.p)
        service.authorize(tx, reads, *caller)
        service._package(reads, ctx.package_digest)
        replica = service._replica(reads, peer, tx)
        require(runtime.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        budget.check()
        return replica
    def persist(verified, parts, index, current, owner):
        require(caller == owner, D.REFUSED_ROLE)
        require(request['name'] == verified.body['name'], D.REFUSED_BINDING)
        replica = authorized()
        metadata = verified.body
        uploads = [(metadata['dependencies'],'dependencies'), (index['cid'],pages.INDEX)]
        uploads.extend((cid,pages.PAGE) for cid in cbor.decode(parts[index['cid']])['page_cids'])
        def closing():
            current()
            require(authorized() == replica, D.REFUSED_PREDECESSOR)
        closing()
        for cid, role in uploads:
            pages.stage_part(service, metadata, role, parts[cid], participant=ctx.participant_id, boundary=budget.check)
        closing()
        signed = pages.replica_receipt(service, request['metadata'], service_pubkey=verified.signer_pubkey,
            seed=runtime.node.seed, failure_domain=replica['failure_domain'], participant=ctx.participant_id,
            boundary=budget.check)
        closing()
        return HandlerResult(D.OK, signed)
    with runtime.store.request_deadline(ctx.deadline), runtime.store.request_cancellation(ctx.cancel):
        authorized()
        source = CommittedNativeMetadata(runtime, service.owner_policy)
        return verify_preparation(source, request['metadata'], budget=budget, copy=persist)
