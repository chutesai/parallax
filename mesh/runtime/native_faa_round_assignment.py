"""Elect the independent verifier of the first productive FAA successor."""
from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_assignment import role_members, topology
from mesh.runtime.native_training_reads import pin_checked_versions
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def keys(name, version=1):
    require(name in S.FAA_NAMES and type(version) is int and 0 < version < (1 << 64) - 1, D.REFUSED_BINDING)
    return f'native-faa-assignment/{name}/{version}', f'native-faa-assignment-source/{name}/{version}'


def issued(reads, initial, name, parent):
    """Reopen both immutable rows with the original sequenced election receipt."""
    version = next_version(initial.run, name, parent)
    assignment_key, cut_key = keys(name, version)
    _, assignment, cut = faa_selection(initial, name, sequence=version)
    q, digest = decision(initial, name, parent, assignment, cut)
    receipt = reads.decoded('op/'+q, S.OPERATION_RECEIPT)
    require(receipt is not None and S.binding_of(receipt) == S.binding_of(initial.run)
            and (receipt['q'], receipt['payload_hash'], receipt['result']) == (q, digest, 'OK')
            and {assignment_key, cut_key} <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    rows = reads.get(assignment_key), reads.get(cut_key)
    require(all(row is not None for row in rows) and tuple(row.value for row in rows) == (assignment, cut),
            D.REFUSED_RECEIPT)
    if isinstance(reads, T.Reads):
        original = reads.get('op/'+q)
        require(all(row.lease == 0 and row.version == 1 and row.create_revision == row.mod_revision ==
                    original.create_revision for row in (*rows, original)), D.REFUSED_PREDECESSOR)
    return assignment, cut


def next_version(run, name, parent):
    from mesh.control.native_faa_paging import productive_version
    record = S.FAA_RECORD_V2.decode(parent)
    version = productive_version(run, record['version'] + 1)
    require(S.binding_of(record) == S.binding_of(run) and record['name'] == name and
            record['term'] == version and record['round'] == version - 1 and
            record['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
    if version == 1:
        require(record['state_cid'] == run['native_faa_seed']['states'][name], D.REFUSED_PREDECESSOR)
    else:
        require(record['base'] == version - 2 and record['accepted_count'] > 0, D.REFUSED_PREDECESSOR)
    return version


def decision(initial, name, parent, assignment, cut):
    return T.q_key('native-faa-round-assignment', name, next_version(initial.run, name, parent)), T.payload_hash(dict(
        run_cid=initial.run_cid, parent_cid=ids.cid(parent), assignment=assignment, source=cut))


def assign(issuer, parent, budget):
    name, source = issuer.name, issuer.source
    runtime, home = source.r, source.p
    budget.check()
    initial = topology(source, budget)
    version = next_version(initial.run, name, parent.value)
    _, assignment, cut = faa_selection(initial, name, sequence=version)
    selected = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    context = S.ASSIGNMENT_CUT.decode(cut)
    record, _, current_parent, _ = source.original(name, budget)
    require(S.FAA_RECORD_V2.encode(record) == parent.value, D.REFUSED_PREDECESSOR)
    writer = issuer.authority(budget, committed=True)
    assignment_key, cut_key = keys(name, version)
    q, digest = decision(initial, name, parent.value, assignment, cut)
    scope = 'native-faa-round-assignment.'+name
    replay = 'replay/index/'+scope
    subjects = [(selected[role+'_pid'], selected[role+'_inc']) for role in ('owner','verifier')]
    read_keys = ['policy', writer.fk, issuer.guard.suffix, assignment_key, cut_key, replay,
                 *(k for pid, inc in subjects for k in PublicationService.auth_keys(pid, inc))]

    def build(reads):
        budget.check()
        tx = writer._base_tx(reads)
        require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'TRAINING' and
                reads.get(writer.fk) == parent, D.REFUSED_PREDECESSOR)
        tx.compares.extend(current_parent())
        role_members(initial, reads, selected, context)
        for pid, inc in subjects:
            PublicationService.authorize(tx, reads, pid, inc)
        tx.absent(assignment_key).put(assignment_key, assignment)
        tx.absent(cut_key).put(cut_key, cut)
        tx.charge_replay(scope, reads.get(replay), live_window=runtime.ro['replay_window_keys'],
                         source_lineage=runtime.ro['lineage_id'])
        tx.receipt(q, digest, 'OK', runtime.ro)
        pin_checked_versions(runtime.store, tx, revision=reads.revision, budget=budget)
        budget.check()
        return tx

    outcome = T.commit(runtime.store, home, q=q, phash=digest, read_suffixes=read_keys,
                       build=build, attempts=1, deadline=budget.deadline)
    if outcome.ok:
        reads = T.read(runtime.store, home, [assignment_key, cut_key, 'op/'+q])
        issued(reads, initial, name, parent.value)
    budget.check()
    return outcome
