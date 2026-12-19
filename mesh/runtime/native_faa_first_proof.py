"""The elected service receives the assigned verifier's independently measured cold FAA proof."""
from mesh.control import schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.runtime import native_faa_assignment as A
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


def source_keys(store, p, run_cid, name):
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationService, RECEIPT_SET
    key = A.keys(name)
    origin_key, copy_key = 'native-faa-origin/'+name, f'receipt/faa/{name}/0'
    hint = T.read(store, p, [origin_key, copy_key, key.assignment])
    origin = hint.decoded(origin_key, A.ORIGIN)
    assigned = hint.decoded(key.assignment, S.ASSIGNMENT_EVIDENCE)
    copies = hint.decoded(copy_key, RECEIPT_SET)
    require(origin is not None and assigned is not None and copies is not None, D.REFUSED_RECEIPT)
    q = T.q_key('native-faa-seed-import', name, ids.sha256(origin['metadata']))
    roles = [k for role in ('owner','verifier') for k in PublicationService.auth_keys(
        assigned[role+'_pid'], assigned[role+'_inc'])]
    return list(dict.fromkeys(('genesis', 'policy', 'route', 'lineage', *key.keys(), origin_key, copy_key,
        'op/'+q, 'op/'+T.q_key('native-faa-assignment', name, run_cid.hex()), *roles,
        *(S.rest('relay-copy', peer) for peer in copies['replica_ids']))))


def decision(name, run_cid, signed):
    return (T.q_key('native-faa-first-proof', name, run_cid.hex()),
            T.payload_hash(dict(name=name, signed=signed)))


def proof_guard(initial, reads, name, control_key, signed, budget):
    keys = A.keys(name)
    assignment = reads.decoded(keys.assignment, S.ASSIGNMENT_EVIDENCE)
    context = reads.decoded(keys.assignment_source, S.ASSIGNMENT_CUT)
    require(assignment is not None and context is not None, D.REFUSED_RECEIPT)
    members, primary = A.role_members(initial, reads, assignment, context)
    pubkey = members['verifier']['node_pubkey']
    measured, originals = A.inputs(reads, initial, name, control_key, pubkey, budget.check)
    guard = T.CandidateGuard(measured, keys, signed, tuple((k, reads.get(k)) for k in (*originals, *primary)),
                             initial.policy, initial.fetch)
    return guard, members


def publish(issuer, service, ctx, signed, budget):
    from mesh.runtime.native_faa_origin import prepare
    source, name = issuer.source, issuer.name
    r, p = source.r, source.p
    require(type(signed) is bytes and 0 < len(signed) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    signer = ctx.signer_key
    require(ids.participant_id(signer) == ctx.participant_id, D.REFUSED_SIGNATURE)
    initial = A.topology(source, budget)
    verifier, _, _ = A.faa_selection(initial, name)
    require((verifier['participant_id'], verifier['incarnation']) == (ctx.participant_id, ctx.incarnation),
            D.REFUSED_ROLE)
    q, phash = decision(name, initial.run_cid, signed)
    scope = 'native-faa-first-proof.'+name
    replay = 'replay/index/'+scope
    keys = source_keys(r.store, p, initial.run_cid, name)
    def build(reads):
        candidate, _, tx, owner = prepare(source, name, budget, issuer=issuer.guard)
        guard, members = proof_guard(initial, reads, name, r.plan.control_service_pubkey, signed, budget)
        require(signer == members['verifier']['node_pubkey'], D.REFUSED_SIGNATURE)
        require(candidate['parent'] == guard.inputs.parent_bytes, D.REFUSED_PREDECESSOR)
        verify_candidate_signature(candidate_preimage(guard.inputs), signed, inputs=guard.inputs)
        service.authorize(tx, reads, ctx.participant_id, ctx.incarnation)
        service.authorize(tx, reads, owner['participant_id'], owner['incarnation'])
        require(ctx.package_digest == members['verifier']['package_digest'], D.REFUSED_PACKAGE)
        for member in members.values():
            service._package(reads, member['package_digest'])
        key, measured = guard.rows, guard.inputs
        for suffix in (*guard.source_keys, key.parent, key.assignment, key.assignment_source):
            tx.row(suffix, reads.get(suffix))
        for suffix, raw in ((key.proof,signed), (key.cut,guard.cut_bytes()), (key.evidence,measured.evidence_bytes),
                (key.consumed_vector,measured.consumed_vector_bytes), (key.filtered_set,measured.filtered_set_bytes)):
            tx.absent(suffix).put(suffix, raw)
        digest_key = 'native-faa-proof-digest/'+name
        from mesh.wire import cbor
        tx.absent(digest_key).put(digest_key, cbor.encode(ids.sha256(signed)))
        tx.charge_replay(scope, reads.get(replay), live_window=r.ro['replay_window_keys'],
                         source_lineage=r.ro['lineage_id'])
        tx.receipt(q, phash, 'OK', S.binding_of(r.ro))
        budget.check()
        return tx
    with r.store.request_deadline(budget.deadline), r.store.request_cancellation(budget.cancel):
        budget.check()
        return T.commit(r.store, p, q=q, phash=phash, read_suffixes=[*keys, replay], build=build, attempts=1)
