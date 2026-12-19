"""Probe the installed G selection and accounting source without issuing work."""
import time

from mesh.control import schema as S, txn as T
from mesh.control.native_numerical_policy import certification
from mesh.data.native_verification import ACCOUNTING, NativeVerification
from mesh.data.service import DataService
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def check(runtime, publication, origin, recipient, budget, *, work=None, source_pins=()):
    data = getattr(runtime.composition, 'data_service', None)
    require(type(data) is DataService, D.RETRY_UNAVAILABLE)
    run = origin._run
    with budget.locked(data._lock):
        a = data.authority
        require(a is not None and not data._stop.is_set(), D.RETRY_NOT_LEADER)
        verification = NativeVerification(a)
        execution = verification.execution
        require(a.store is runtime.store is publication.store and verification.run == run and
                execution.owner_policy.signed == publication.owner_policy.signed, D.REFUSED_BINDING)
        secret = execution.selection_secret
        secret = secret() if callable(secret) else secret
        require(type(secret) is bytes and len(secret) == 32 and
                ids.sha256(secret) == run['verification_policy']['selection_key_digest'], D.REFUSED_POLICY)
        require(callable(execution.corpus_source) and callable(execution.replay_blob), D.RETRY_UNAVAILABLE)
        cert = certification(run, origin.blob(run['recompute_policy']['certification_cid']))
        member = origin.current_participant(origin.participant_id).value
        peer = recipient.current_participant(recipient.participant_id).value
        require(origin.participant_id != recipient.participant_id and
                member['capacity_class'] == peer['capacity_class'] == cert['capacity_class'] and
                member['package_digest'] == peer['package_digest'] and any(
                    (r['participant_id'], r['incarnation'], r['package_digest']) ==
                    (recipient.participant_id, recipient.incarnation, peer['package_digest'])
                    for r in cert['workers']), D.REFUSED_ROLE)
        subject = origin.participant_id, origin.incarnation
        worker = recipient.participant_id, recipient.incarnation
        keys = ['lineage', 'policy', a.leader.suffix, ACCOUNTING, *a._auth_keys(*subject),
                *a._auth_keys(*worker), *execution.keys(*subject)]
        slot_keys = []
        if work is not None:
            slot_keys.append(S.rest('native-verification-slot', *worker))
            if work:
                seq = work['sequence']
                slot_keys.extend((S.rest('native-verification-subject', *subject),
                    S.rest('native-verification-assignment', *subject, seq),
                    'op/' + T.q_key('native-verification-issue', *subject, seq),
                    S.rest('native-verification-result', *subject, seq)))
            keys.extend(slot_keys)
        reads = T.read(a.store, a.p, keys)
        tx = a._base(reads)
        tx.compares.extend(source_pins)
        require(S.LEADER_RECORD.decode(a.leader.value)['principal_peer_id'] == runtime.node.peer_id,
                D.RETRY_NOT_LEADER)
        require(reads.get('policy').value == origin.policy().raw and
                origin.policy().value['run_status'] == 'TRAINING', D.REFUSED_POLICY)
        a._auth(tx, reads, *subject)
        a._auth(tx, reads, *worker)
        counts = reads.get(ACCOUNTING)
        require(counts is not None and counts.lease == 0, D.REFUSED_PREDECESSOR)
        S.VERIFICATION_ACCOUNTING.decode(counts.value)
        tx.row(ACCOUNTING, counts)
        for key in slot_keys:
            raw = recipient._rows.get(('grants', '0', key))
            row = reads.get(key)
            require((raw is None and row is None) or (row is not None and row.lease == 0 and
                    row.value == raw and row.mod_revision <= recipient._source('grants','0')['revision']),
                    D.HEAD_STALE, 'G verifier slot changed since its accepted head')
            tx.row(key, row)
        execution.resolve(tx, reads, run, *subject, now_ms=a.clock(), deadline=budget.deadline)
        execution.before_commit(tx)
        require(tx._native_grant_source.cut.head_cid == origin.head_cid == recipient.head_cid,
                D.HEAD_BELOW_FLOOR)
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        tx.check_budget()
        require(not tx.success, D.REFUSED_STATE)
        require(a.store.txn(tx.compares, []).succeeded, D.HEAD_STALE)
        if work:
            require(time.time_ns()//1_000_000 < work['expiry_unix_ms'], D.REFUSED_DEADLINE)
        budget.check()


def receiver(fleet, peer, budget, opening_head):
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.runtime.fleet_native_fold_query import fetch
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.native_scheduled_worker import RECIPIENT, assigned, receiving
    recipient = read_grant_cut(fleet, budget, qualify=True)
    require(recipient.head_cid == opening_head, D.HEAD_BELOW_FLOOR)
    recipient.current_relays([peer], exact=True)
    initial = NativeInitialization.from_cut(fleet, recipient)
    origin, work = receiving(recipient, initial)
    _, _, elected, _, _ = assigned(origin, initial)
    require((elected['participant_id'], elected['incarnation']) ==
            (recipient.participant_id, recipient.incarnation), D.REFUSED_ROLE)
    answer = fetch(fleet.owner.transport, RECIPIENT, peer=peer, budget=budget, parse=lambda value:value)
    expected = dict(source_head_cid=origin.head_cid, participant_id=origin.participant_id,
                    incarnation=origin.incarnation, work=work)
    require(cbor.encode(answer) == cbor.encode(expected), D.HEAD_BELOW_FLOOR)
    for cut in (origin, recipient):
        cut._participant_fences()
        cut._check_current()
    fleet.learner._check()
    budget.check()


def mounted(fleet, *, deadline, cancel, opening_head):
    from mesh.control.native_learner_roster import trains
    from mesh.runtime.native_grant_route import request as route
    from mesh.runtime.native_scheduled_worker import request as scheduled
    run = fleet.learner.run_object
    if not ('native_numerical_work' in run and 'native_learner_roster' in run and 'native_fold_round' in run):
        return False
    require(ids.is_cid(opening_head), D.REFUSED_BINDING)
    learner = trains(run, fleet.learner.pid, fleet.learner.inc)
    if not learner:
        from mesh.control.native_worker_policy import validate
        if run.get('native_departure', {}).get('v') != 2 or not any(
                (row['participant_id'], row['incarnation']) == (fleet.learner.pid, fleet.learner.inc)
                for row in validate(run)['workers']):
            return False
    try:
        peer = route(fleet, {}, deadline=deadline, cancel=cancel)
        if learner:
            scheduled(fleet, peer, deadline=deadline, cancel=cancel, opening_head=opening_head)
        else:
            receiver(fleet, peer['peer_id'], ReadBudget(deadline, cancel), opening_head)
    except DynError as exc:
        if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_STALE):
            ReadBudget(deadline, cancel).check()
            return False
        raise
    return True
