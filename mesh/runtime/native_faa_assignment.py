"""Independent cold FAA assignments in the elected services/0 seed import."""
from mesh.control import members as M, schema as S, txn as T
from mesh.control.native_faa_seed import validate
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


ORIGIN = S._contract('native-faa-origin', (*S.context_fields(), S.FAA_NAME,
    S.F('metadata', S.BSTR, max_len=S.CONTROL_BYTES)))


def keys(name):
    require(name in ('indexer', 'router'), D.REFUSED_BINDING)
    return T.CandidateRows('faa-seed/'+name, 'native-faa-assignment/'+name,
        'native-faa-assignment-source/'+name, 'native-faa-evidence/'+name,
        'native-faa-consumed/'+name, 'native-faa-filtered/'+name, 'native-faa-cut/'+name,
        'native-faa-proof/'+name)


def topology(source, budget):
    r = source.r
    def fetch(cid):
        budget.check()
        return r._publication_blob(cid)
    return NativeInitialization(r.ro, owner_policy=source.policy, fetch=fetch)


def import_rows(initial, name, signed):
    _, assignment, context = faa_selection(initial, name)
    key = keys(name)
    origin = ORIGIN.encode(dict(v=1, **S.binding_of(initial.run), name=name, metadata=signed))
    return {key.assignment:assignment, key.assignment_source:context, 'native-faa-origin/'+name:origin}


def authenticate(reads, initial, name, control_key):
    """Recover the assignment and original import operation, including both signed copies."""
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    from mesh.runtime.indexer_faa_authority import _verify_copy_commitments
    key = keys(name)
    origin = reads.decoded('native-faa-origin/'+name, ORIGIN)
    require(origin is not None and origin['name'] == name and S.binding_of(origin) == S.binding_of(initial.run),
            D.REFUSED_RECEIPT)
    signed = origin['metadata']
    metadata = S.FAA_STATE_METADATA.decode(envelope.verify('faa-state', signed, control_key).body_bytes)
    seed = validate(initial.run)
    parent = reads.get(key.parent)
    require(parent is not None, D.REFUSED_RECEIPT)
    source = S.FAA_INITIAL_PARENT.decode(parent.value)
    S.validate_faa_parent(source, binding=initial.run, name=name, version=0, term=1)
    from mesh.runtime.native_faa_origin import proposal
    # The elected import pins the genesis source revision. Accepted heads retain
    # the installed genesis body and the parent with that original revision.
    original = proposal(initial.run, name, run_cid=initial.run_cid,
        genesis=reads.decoded('genesis', S.GENESIS_INSTALL), revision=source['source_revision'])
    require(original['parent'] == parent.value and
            metadata == {f.name:original['record'][f.name] for f in S.FAA_STATE_METADATA.fields}
            and metadata['state_cid'] == seed['states'][name], D.REFUSED_DIGEST)
    copy_key = f'receipt/faa/{name}/0'
    copies = reads.get(copy_key)
    require(copies is not None, D.REFUSED_RECEIPT)
    _verify_copy_commitments(reads, name=name, version=0, record=original['record'],
                             binding=S.binding_of(initial.run), read_blob=initial.fetch)
    retained = import_rows(initial, name, signed)
    for suffix, raw in retained.items():
        require(reads.get(suffix) is not None and reads.get(suffix).value == raw, D.REFUSED_RECEIPT)
    assignment = S.ASSIGNMENT_EVIDENCE.decode(retained[key.assignment])
    q = T.q_key('native-faa-seed-import', name, ids.sha256(signed))
    receipt = reads.decoded('op/'+q, S.OPERATION_RECEIPT)
    phash = T.payload_hash(dict(**S.binding_of(initial.run), participant_id=assignment['owner_pid'],
        incarnation=assignment['owner_inc'], metadata=signed, receipt_set=copies.value))
    cohort = (key.parent, copy_key)
    require(receipt is not None and S.binding_of(receipt) == S.binding_of(initial.run) and
            (receipt['q'], receipt['payload_hash'], receipt['result']) == (q, phash, 'OK')
            and set(cohort) <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    if type(reads) is T.Reads:
        require(all(row.version == 1 and row.lease == 0 and row.create_revision == row.mod_revision ==
                    parent.create_revision for row in (reads.get(k) for k in (*cohort, 'op/'+q))),
                D.REFUSED_PREDECESSOR)
    decision, digest = assignment_decision(initial, name, parent.value, copies.value, retained)
    assigned = reads.decoded('op/'+decision, S.OPERATION_RECEIPT)
    require(assigned is not None and S.binding_of(assigned) == S.binding_of(initial.run)
            and (assigned['q'], assigned['result'], assigned['payload_hash']) == (decision, 'OK', digest)
            and set(retained) <= set(assigned['affected_keys']) and assigned['decision_digest'] ==
            T.payload_hash({k:assigned[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    if type(reads) is T.Reads:
        rev = reads.get('op/'+decision).create_revision
        require(rev > parent.create_revision and all(row.lease == 0 and row.version == 1
                and row.create_revision == row.mod_revision == rev
                for row in (reads.get(k) for k in (*retained, 'op/'+decision))), D.REFUSED_PREDECESSOR)
    return original, retained, ('op/'+q, 'op/'+decision, copy_key, 'native-faa-origin/'+name,
        *(S.rest('relay-copy', peer) for peer in RECEIPT_SET.decode(copies.value)['replica_ids']))


def role_members(initial, reads, assignment, context):
    """Resolve each assigned hardware owner from its current projected primary record."""
    from mesh.control.native_capability_policy import subject_row
    from mesh.runtime.fleet_native_objects import checked
    caps = S.validate_capability_limits(checked(initial.fetch, initial.run['capability_limits']), initial.run)
    policy = reads.decoded('policy', S.POLICY_COPIES)
    require(policy is not None, D.REFUSED_POLICY)
    admitted = {item['digest'] for item in policy['packages']} - set(policy['packages_revoked'])
    members, originals = {}, []
    for role in ('owner', 'verifier'):
        pid, inc = assignment[role+'_pid'], assignment[role+'_inc']
        key = 'pterm/'+pid
        pt = reads.decoded(key, M.PARTICIPANT_TERM)
        require(pt is not None and (pt['participant_id'], pt['incarnation'], pt['status'],
                pt['role'], pt['effect_scope']) == (pid, inc, 'live', 'trainer', 'participant'), D.REFUSED_AUTH)
        member = M.PARTICIPANT_RECORD.decode(checked(initial.fetch, ids.CID_PREFIX+pt['source_digest']))
        cls = context[role+'_class']
        require((member['participant_id'], member['incarnation'], member['term'], member['status'],
                 member['capacity_class'], member['owner_eligibility']) ==
                (pid, inc, pt['participant_term'], 'live', cls, True)
                and ids.participant_id(member['node_pubkey']) == pid and not member.get('pending_revoke_id'),
                D.REFUSED_AUTH)
        require(member['package_digest'] in admitted, D.REFUSED_PACKAGE)
        limits = subject_row(caps, cls, pid, inc)
        require(limits['owner_eligible'] and limits['block_cap_1x'] >= 1, D.REFUSED_CAPACITY)
        members[role] = member
        originals.append(key)
    return members, tuple(originals)


def inputs(reads, initial, name, control_key, verifier_key, boundary):
    """Independently reconstruct all cold kernel weights and optimizer bytes from the signed export."""
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_objects import checked
    from mesh.runtime.fleet_proofs import CandidateInputs, FaaSnapshot
    from mesh.runtime.native_faa_seed import initial_bytes
    from mesh.runtime.native_first_proof import IssuedAssignment, OriginalCheckpoint
    candidate, retained, originals = authenticate(reads, initial, name, control_key)
    key = keys(name)
    seed = validate(initial.run)
    root = unpack(checked(initial.fetch, seed['export_cid']))
    assignment = S.ASSIGNMENT_EVIDENCE.decode(retained[key.assignment])
    require((root['participant_id'], root['incarnation']) == (assignment['owner_pid'], assignment['owner_inc'])
            and assignment['verifier_pid'] == ids.participant_id(verifier_key), D.REFUSED_ROLE)
    raw = initial_bytes(initial.run, root, initial.fetch, name=name, config=seed['configs'][name], boundary=boundary)
    record = candidate['record']
    require(ids.cid(raw) == record['state_cid'] and ids.sha256(raw) == record['state_digest'], D.REFUSED_DIGEST)
    empty = cbor.encode([])
    measured = FaaSnapshot(name, raw)
    proof = CandidateInputs(initial.policy.raw, 'faa', name, 1, 0, initial.run['standby_policy']['standby_generation'],
        candidate['parent'], empty, empty, empty, retained[key.assignment], retained[key.assignment_source],
        measured, verifier_key, IssuedAssignment(retained[key.assignment], retained[key.assignment_source]),
        OriginalCheckpoint(candidate['parent'], record['state_cid'], record['state_digest'], (record['state_digest'],)))
    boundary()
    return proof, originals

def assignment_decision(initial, name, parent, copies, retained):
    return (T.q_key('native-faa-assignment', name, initial.run_cid.hex()), T.payload_hash(dict(
        parent=ids.cid(parent), copies=ids.cid(copies), rows=retained)))


def assign(issuer, budget):
    """One election-fenced assignment after the original two-copy import, including across upgrades."""
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationService, RECEIPT_SET
    from mesh.runtime.indexer_faa_authority import _verify_copy_commitments
    from mesh.runtime.native_faa_origin import prepare
    source, name = issuer.source, issuer.name
    r, p, key = source.r, source.p, keys(name)
    candidate, _, guard, owner = prepare(source, name, budget, issuer=issuer.guard)
    signed = candidate['metadata']
    initial = topology(source, budget)
    retained = import_rows(initial, name, signed)
    assigned = S.ASSIGNMENT_EVIDENCE.decode(retained[key.assignment])
    copy_key = f'receipt/faa/{name}/0'
    imported_q = T.q_key('native-faa-seed-import', name, ids.sha256(signed))
    original = T.read(r.store, p, [key.parent, copy_key, 'op/'+imported_q])
    parent, copies = original.get(key.parent), original.get(copy_key)
    require(parent is not None and copies is not None and parent.value == candidate['parent'], D.REFUSED_RECEIPT)
    receipt = original.decoded('op/'+imported_q, S.OPERATION_RECEIPT)
    phash = T.payload_hash(dict(**S.binding_of(r.ro), participant_id=owner['participant_id'],
        incarnation=owner['incarnation'], metadata=signed, receipt_set=copies.value))
    require(receipt is not None and S.binding_of(receipt) == S.binding_of(r.ro)
            and (receipt['q'], receipt['result'], receipt['payload_hash']) == (imported_q, 'OK', phash)
            and {key.parent, copy_key} <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')})
            and all(row.lease == 0 and row.version == 1 and row.create_revision == row.mod_revision ==
                    parent.create_revision for row in (parent, copies, original.get('op/'+imported_q))),
            D.REFUSED_RECEIPT)
    q, digest = assignment_decision(initial, name, parent.value, copies.value, retained)
    scope = 'native-faa-assignment.'+name
    replay = 'replay/index/'+scope
    role_keys = [k for role in ('owner','verifier') for k in PublicationService.auth_keys(
        assigned[role+'_pid'], assigned[role+'_inc'])]
    copy_keys = [S.rest('relay-copy', peer) for peer in RECEIPT_SET.decode(copies.value)['replica_ids']]
    def build(reads):
        budget.check()
        role_members(initial, reads, assigned, S.ASSIGNMENT_CUT.decode(retained[key.assignment_source]))
        for suffix in (key.parent, copy_key, 'op/'+imported_q):
            require(original.get(suffix) == reads.get(suffix), D.REFUSED_PREDECESSOR)
            guard.row(suffix, reads.get(suffix))
        for role in ('owner','verifier'):
            PublicationService.authorize(guard, reads, assigned[role+'_pid'], assigned[role+'_inc'])
        _verify_copy_commitments(reads, name=name, version=0, record=candidate['record'],
                                 binding=S.binding_of(r.ro), read_blob=initial.fetch)
        for suffix in copy_keys:
            guard.row(suffix, reads.get(suffix))
        for suffix, raw in retained.items():
            guard.absent(suffix).put(suffix, raw)
        guard.charge_replay(scope, reads.get(replay), live_window=r.ro['replay_window_keys'],
                            source_lineage=r.ro['lineage_id'])
        guard.receipt(q, digest, 'OK', S.binding_of(r.ro))
        budget.check()
        return guard
    return T.commit(r.store, p, q=q, phash=digest, read_suffixes=['policy', key.parent, copy_key, 'op/'+imported_q,
        *role_keys, *copy_keys, *retained, replay], build=build, attempts=1)
