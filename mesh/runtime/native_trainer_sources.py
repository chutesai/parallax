"""Read the installed native verifier and async owner source before issuing a learner grant."""
from mesh.control import schema as S
from mesh.control.native_numerical_policy import certification
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def identity(cut, worker, parent, current):
    """The rank supervisor independently derives the expected source identities."""
    from mesh.runtime.fleet_native_recompute_worker import FACTORIES
    run = cut._run
    certificate = run['recompute_policy']['certification_cid']
    certified = certification(run, cut.blob(certificate))
    name = worker['capacity_class']
    require(certified['factory'] == FACTORIES.get(name) and any(
                (row['participant_id'], row['incarnation'], row['capacity_class'], row['package_digest']) ==
                (worker['participant_id'], worker['incarnation'], name, worker['package_digest'])
                for row in certified['workers']), D.REFUSED_ROLE)
    return dict(head=cut.head_cid, owner_head=ids.cid(current), parent=ids.cid(parent),
                worker=worker['participant_id'], incarnation=worker['incarnation'],
                package=worker['package_digest'], certificate=certificate, factory=certified['factory'])


def election(runtime):
    """Read the E guard before resolving remote sources and keep it for the final CAS."""
    leader = getattr(runtime, 'leaders', {}).get(('ownership', 'publication'))
    guard = getattr(leader, 'guard', None)
    require(guard is not None and S.LEADER_RECORD.decode(guard.value)['principal_peer_id'] == runtime.node.peer_id,
            D.RETRY_NOT_LEADER)
    return guard


def probe(runtime, service, origin, worker, parent, pins, guard, budget):
    """Construct the actual T5 consumer and verify the current physical E base under its election."""
    from mesh.runtime.fleet_native_verified_base import keys, read
    from mesh.runtime.native_trained_set import NativeTrainedSet
    from mesh.runtime.native_training_reads import pin_checked_versions
    block = parent.value['block']
    source = NativeTrainedSet(runtime, service, origin, block=block)
    require((origin.participant_id, origin.incarnation) in source.source.screen.subjects
            and source.consumer.asynchronous.source is source.source, D.REFUSED_ROLE)
    head = origin.head(block)
    subjects = (origin, worker)
    members = [cut.current_participant(cut.participant_id).value for cut in subjects]
    auth_keys = [key for cut in subjects for key in service.auth_keys(cut.participant_id, cut.incarnation)]
    names = tuple(dict.fromkeys((*keys(service, head.value), *auth_keys)))
    reads = service._read(service.p, names)
    tx = service._base(reads, service.p)
    for cut, member in zip(subjects, members, strict=True):
        service.authorize(tx, reads, cut.participant_id, cut.incarnation)
        service._package(reads, member['package_digest'])
    verified = read(service, tx, reads, head.raw, publisher_pubkey=members[0]['node_pubkey'])
    require(verified.head == head.raw and reads.get('policy').value == origin.policy().raw, D.REFUSED_PREDECESSOR)
    tx.leader(guard, service='publication')
    tx.compares.extend(pins)
    pin_checked_versions(service.store, tx, revision=reads.revision, budget=budget)
    tx.check_budget()
    require(not tx.success and service.store.txn(tx.compares, []).succeeded, D.HEAD_STALE)
    require(worker.head_cid == origin.head_cid, D.HEAD_BELOW_FLOOR)
    result = identity(origin, members[1], parent.raw, head.raw)
    source.check()
    budget.check()
    return result


def mounted(fleet, *, deadline, cancel, opening_head):
    from mesh.control.native_learner_roster import trains
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
    from mesh.runtime.fleet_native_fold_query import fetch
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.native_scheduled_worker import TRAINER, VERIFIER, assigned, receiving

    budget = ReadBudget(deadline, cancel)
    requester = read_grant_cut(fleet, budget, qualify=True)
    require(requester.head_cid == opening_head and fleet.journal.same_boot, D.HEAD_BELOW_FLOOR)
    initial = NativeInitialization.from_cut(fleet, requester)
    learner = trains(requester._run, requester.participant_id, requester.incarnation)
    origin = requester if learner else receiving(requester, initial)[0]
    history, parent, elected, _, _ = assigned(origin, initial)
    if learner:
        worker = CommittedReadCut(origin.keeper, binding=origin.binding, participant_id=elected['participant_id'],
            incarnation=elected['incarnation'], budget=budget, cache=origin.cache, fetch=origin._fetch)
    else:
        worker = requester
    require(worker.head_cid == origin.head_cid == opening_head and
            (worker.participant_id, worker.incarnation) == (elected['participant_id'], elected['incarnation']),
            D.REFUSED_ROLE)
    member = worker.current_participant(worker.participant_id).value
    expected = identity(origin, member, parent.raw, history[S.rest('head', parent.value['block'])])
    def verify(reply):
        require(cbor.encode(reply) == cbor.encode(expected), D.REFUSED_DIGEST)
        return expected

    for relay in requester.relay_set()['entries']:
        budget.check()
        try:
            fetch(fleet.owner.transport, TRAINER if learner else VERIFIER,
                  peer=relay['peer_id'], budget=budget, parse=verify)
        except DynError as exc:
            budget.check()
            if exc.status not in (D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE):
                raise
        else:
            for subject in (origin, worker):
                subject._participant_fences()
                subject._check_current()
            fleet.learner._check()
            budget.check()
            return True
    return False
