"""Receive the productive verifier's original signature under the elected numerical source guards."""
from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import productive_version
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_assignment import role_members, topology
from mesh.runtime.native_faa_round_assignment import keys
from mesh.runtime.native_faa_round_inputs import _read
from mesh.runtime.native_faa_round_replay import candidate
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


KIND = 'native-faa-round-proof'


def rows(name, version=1):
    assignment, context = keys(name, version)
    suffix = f'/{name}/{version}'
    return T.CandidateRows('faa/'+name, assignment, context, 'native-faa-evidence'+suffix,
        'native-faa-consumed'+suffix, 'native-faa-filtered'+suffix, 'native-faa-cut'+suffix, 'native-faa-proof'+suffix)


def signed_version(run, name, signed):
    """Route by the original preimage. The elected seal or its receipt authenticates it."""
    body = S.CANDIDATE_PREIMAGE.decode(envelope.open_envelope(signed, max_size=S.CONTROL_BYTES)['body'])
    require(S.binding_of(body) == S.binding_of(run) and (body['kind'], body['object_id']) == ('faa', name),
            D.REFUSED_BINDING)
    return productive_version(run, body['term'] - 1)


def decision(name, signed, version=1):
    return T.q_key(KIND, name, version), T.payload_hash(dict(name=name, signed=signed))


def effects(name, version=1):
    key = rows(name, version)
    return (key.proof, key.cut, key.evidence, key.consumed_vector, key.filtered_set,
            f'native-faa-proof-digest/{name}/{version}')


def receipt(run, name, signed, value):
    version = signed_version(run, name, signed)
    q, digest = decision(name, signed, version)
    original = S.OPERATION_RECEIPT.validate(value)
    require(S.binding_of(original) == S.binding_of(run) and
            (original['q'], original['payload_hash'], original['result']) == (q, digest, 'OK') and
            set(effects(name, version)) <= set(original['affected_keys']) and original['decision_digest'] ==
            T.payload_hash({k:original[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    return original


def publish(issuer, service, ctx, signed, budget):
    name, source = issuer.name, issuer.source
    runtime, home = source.r, source.p
    require(type(signed) is bytes and 0 < len(signed) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    initial = topology(source, budget)
    version = signed_version(initial.run, name, signed)
    verifier, assignment, context = faa_selection(initial, name, sequence=version)
    subject = ctx.participant_id, ctx.incarnation
    require(subject == (verifier['participant_id'], verifier['incarnation']) and
            ids.participant_id(ctx.signer_key) == ctx.participant_id, D.REFUSED_ROLE)
    key = rows(name, version)
    q, digest = decision(name, signed, version)
    election_q = T.q_key('native-faa-round-assignment', name, version)
    original = 'op/'+election_q
    scope = KIND+'.'+name
    replay = 'replay/index/'+scope
    elected = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    members = [(elected[k+'_pid'], elected[k+'_inc']) for k in ('owner','verifier')]
    auth = [k for pid, inc in members for k in service.auth_keys(pid, inc)]

    def build(reads):
        def seal(tx, measured):
            inputs = candidate(initial, reads, measured, name=name, verifier_key=ctx.signer_key)
            require(inputs.sequence == version, D.REFUSED_PREDECESSOR)
            require(reads.get(key.parent) is not None and reads.get(key.parent).value == measured.parent,
                    D.REFUSED_PREDECESSOR)
            verified, _ = role_members(initial, reads, elected, S.ASSIGNMENT_CUT.decode(context))
            require(verified['verifier']['node_pubkey'] == ctx.signer_key and
                    verified['verifier']['package_digest'] == ctx.package_digest, D.REFUSED_AUTH)
            for member in verified.values():
                service._package(reads, member['package_digest'])
                service.authorize(tx, reads, member['participant_id'], member['incarnation'])
            for k in ('policy', key.parent, key.assignment, key.assignment_source, original):
                tx.row(k, reads.get(k))
            verify_candidate_signature(candidate_preimage(inputs), signed, inputs=inputs)
            guard = T.CandidateGuard(inputs, key, signed, ((original, reads.get(original)),), initial.policy, initial.fetch)
            values = (signed, guard.cut_bytes(), measured.evidence, inputs.consumed_vector_bytes,
                      inputs.filtered_set_bytes, cbor.encode(ids.sha256(signed)))
            for k, raw in zip(effects(name, version), values, strict=True):
                tx.absent(k).put(k, raw)
            tx.charge_replay(scope, reads.get(replay), live_window=runtime.ro['replay_window_keys'],
                             source_lineage=runtime.ro['lineage_id'])
            tx.receipt(q, digest, 'OK', runtime.ro)
            from mesh.runtime.native_training_reads import pin_local_versions
            pin_local_versions(tx, reads)
            budget.check()
            require(runtime.clock() < measured.expiry_ms, D.REFUSED_DEADLINE)
            return tx
        return _read(issuer, subject=subject, budget=budget, calculate=True, seal=seal)

    source_keys = ['policy', key.parent, key.assignment, key.assignment_source, original, replay, *auth]
    outcome = T.commit(runtime.store, home, q=q, phash=digest, read_suffixes=source_keys, build=build,
                       attempts=1, deadline=budget.deadline)
    if outcome.ok:
        receipt(runtime.ro, name, signed, outcome.receipt)
    return outcome
