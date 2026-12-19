"""Issue successor metadata from an original independent proof and a fresh elected N calculation."""
from mesh.control import schema as S, txn as T
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.runtime.native_faa_assignment import role_members, topology
from mesh.runtime.native_faa_round_assignment import issued, next_version
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


STAGED = S._contract('native-faa-round-preparation', (*S.context_fields(), S.FAA_NAME,
    *(S.F(k, S.BSTR, max_len=S.CONTROL_BYTES) for k in
      ('record','outcome','proposal','aggregation','dependencies','metadata')), S.F('proof_digest', S.DIGEST),
    S.POS_UINT('expiry_unix_ms')))


def key(name, version=1):
    require(name in S.FAA_NAMES and type(version) is int and 0 < version < (1 << 64) - 1, D.REFUSED_BINDING)
    return f'native-faa-preparation/{name}/{version}'


def decision(name, signed, version=1):
    return T.q_key('native-faa-round-stage', name, version), T.payload_hash(dict(name=name, proof_digest=ids.sha256(signed)))


def proof_keys(name, version=1):
    from mesh.runtime import native_faa_round_proof as proof
    keys = proof.rows(name, version)
    return (keys.parent, keys.assignment, keys.assignment_source, 'op/'+T.q_key('native-faa-round-assignment', name, version),
            'op/'+T.q_key(proof.KIND, name, version), *proof.effects(name, version))


def retained(reads, initial, name, measured):
    """Keep all original W6 rows at their creation revision and use its separately retained digest."""
    from mesh.runtime import native_faa_round_proof as proof
    from mesh.runtime.native_faa_round_replay import candidate
    version = next_version(initial.run, name, measured.parent)
    keyset = proof.rows(name, version)
    parent = reads.get(keyset.parent)
    require(parent is not None and parent.value == measured.parent, D.REFUSED_PREDECESSOR)
    assignment, context = issued(reads, initial, name, parent.value)
    roles, primary = role_members(initial, reads, S.ASSIGNMENT_EVIDENCE.decode(assignment),
                                 S.ASSIGNMENT_CUT.decode(context))
    pub = roles['verifier']['node_pubkey']
    inputs = candidate(initial, reads, measured, name=name, verifier_key=pub)
    original = reads.get(keyset.proof)
    q = T.q_key(proof.KIND, name, version)
    operation = reads.get('op/'+q)
    require(original is not None and operation is not None and
            all(r is not None and r.lease == 0 and r.version == 1 and r.mod_revision == r.create_revision ==
                operation.create_revision for r in (operation, *(reads.get(k) for k in proof.effects(name, version)))),
            D.REFUSED_RECEIPT)
    signed = original.value
    proof.receipt(initial.run, name, signed, S.OPERATION_RECEIPT.decode(operation.value))
    verify_candidate_signature(candidate_preimage(inputs), signed, inputs=inputs)
    integrity = (*proof_keys(name, version)[3:5], *primary, proof.effects(name, version)[-1])
    guard = T.CandidateGuard(inputs, keyset, signed, tuple((k, reads.get(k)) for k in integrity),
                             initial.policy, initial.fetch)
    expected = (signed, guard.cut_bytes(), inputs.evidence_bytes, inputs.consumed_vector_bytes,
                inputs.filtered_set_bytes, cbor.encode(ids.sha256(signed)))
    require(tuple(reads.get(k).value for k in proof.effects(name, version)) == expected, D.REFUSED_DIGEST)
    return guard, roles


def stage(issuer, expected, budget):
    from mesh.runtime import native_faa_round_proof as proof
    from mesh.runtime.native_faa_round_inputs import _read
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
    from mesh.control.services.native_initial_verifier import faa_selection
    from mesh.runtime.native_training_reads import pin_local_versions
    name, source = issuer.name, issuer.source
    runtime, home = source.r, source.p
    initial = topology(source, budget)
    version = proof.signed_version(initial.run, name, expected)
    verifier, assignment, _ = faa_selection(initial, name, sequence=version)
    chosen = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    members = [(chosen[r+'_pid'], chosen[r+'_inc']) for r in ('owner','verifier')]
    auth = [k for pid, inc in members for k in PublicationService.auth_keys(pid, inc)]
    scope = 'native-faa-round-stage.'+name
    replay = 'replay/index/'+scope
    q, digest = decision(name, expected, version)
    original = proof_keys(name, version)
    def build(reads):
        def seal(tx, measured, bundle):
            guard, _ = retained(reads, initial, name, measured)
            require(guard.signed_proof == expected, D.PAYLOAD_FORK)
            for suffix in original:
                tx.row(suffix, reads.get(suffix))
            for pid, inc in members:
                PublicationService.authorize(tx, reads, pid, inc)
            record = S.FAA_RECORD_V2.decode(bundle['record'])
            metadata = {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}
            require(runtime.control_seed is not None, D.REFUSED_AUTH)
            signed = envelope.sign('faa-state', metadata, runtime.control_seed)
            runtime.trust.verify_paged_faa_state(signed, elected_signer_kid=ids.kid(runtime.plan.control_service_pubkey),
                expected=metadata, run_object_env=initial.policy.signed, run_object_cid=initial.run_cid,
                read_blob=issuer.writer.canonical_source.read, deadline=budget.deadline, cancel=budget.cancel)
            row = STAGED.encode(dict(v=1, **S.binding_of(initial.run), name=name, **bundle,
                metadata=signed, proof_digest=ids.sha256(expected), expiry_unix_ms=measured.expiry_ms))
            tx.absent(key(name, version)).put(key(name, version), row)
            tx.charge_replay(scope, reads.get(replay), live_window=runtime.ro['replay_window_keys'],
                             source_lineage=runtime.ro['lineage_id'])
            # Bind the exact signed output to the original effect as an immutable sibling.
            tx.receipt(q, digest, 'OK', runtime.ro)
            pin_local_versions(tx, reads)
            budget.check()
            require(runtime.clock() < measured.expiry_ms, D.REFUSED_DEADLINE)
            return tx
        return _read(issuer, subject=(verifier['participant_id'],verifier['incarnation']), budget=budget,
                     calculate=True, preparing=True, seal=seal)
    return T.commit(runtime.store, home, q=q, phash=digest, read_suffixes=['policy', *original, *auth, replay],
                    build=build, attempts=1, deadline=budget.deadline)



def accepted(run, value, original):
    """Authenticate the accepted preparation row and the matching elected stage receipt."""
    from mesh.control.native_faa_paging import accepted_work
    from mesh.runtime.native_faa_round_bundle import proposal_schema
    require(accepted_work(run), D.REFUSED_POLICY)
    value = STAGED.validate(value)
    record = S.FAA_RECORD_V2.decode(value['record'])
    outcome = S.FAA_OUTCOME_V2.decode(value['outcome'])
    version = record['version']
    proposal = proposal_schema(run, version).decode(value['proposal'])
    aggregate = S.FAA_AGGREGATION_SET.decode(value['aggregation'])
    name = value['name']
    require(S.binding_of(run) == S.binding_of(value) == S.binding_of(record) == S.binding_of(proposal)
            == S.binding_of(outcome) == S.binding_of(aggregate) and name == record['name'] == outcome['name']
            == proposal['name'] == aggregate['object_id'] and
            (record['term'], proposal['version'], record['base'], record['round']) ==
            (version+1, version, version-1, version) and
            (aggregate['term'], aggregate['round_id'], aggregate['source_generation']) == (version+1, version, version+1) and
            record['state_cid'] == proposal['state_cid'] and record['source_cid'] == proposal['parent_cid'] and
            record['accepted_set_cid'] == proposal['accepted_set_cid'] and ids.cid(value['aggregation']) ==
            proposal['aggregation_cid'] and record['proposal_cid'] == ids.cid(value['proposal']) and
            record['dependencies'] == ids.cid(value['dependencies']), D.REFUSED_DIGEST)
    require(len(proposal['requests']) == record['accepted_count'] <= run['limits']['faa_contributor_batch']
            and all(record[k] == outcome[k] for k in ('term','round','version','accepted_count','accepted_set_digest',
                'cohort_digest','accepted_set_cid','source_cid','proposal_cid','proposal_digest','dependencies','settlement'))
            and S.FAA_STATE_METADATA.validate(envelope.open_envelope(value['metadata'])['_body']) ==
                {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}, D.REFUSED_DIGEST)
    S.dependency_vector_bytes(cbor.decode(value['dependencies']))
    q = T.q_key('native-faa-round-stage', name, version)
    digest = T.payload_hash(dict(name=name, proof_digest=value['proof_digest']))
    original = S.OPERATION_RECEIPT.validate(original)
    require(S.binding_of(original) == S.binding_of(run) and
            (original['q'],original['payload_hash'],original['result']) == (q,digest,'OK') and
            key(name, version) in original['affected_keys'] and original['decision_digest'] ==
            T.payload_hash({k:original[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    return record
