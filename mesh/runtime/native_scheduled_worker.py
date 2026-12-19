"""Resolve the elected verifier's original public Join before native job signing."""
from mesh.control import schema as S, txn as T
from mesh.control.native_learner_roster import admit
from mesh.control.services import native_trained_verifier as trained
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeScheduledWorker'
QUERY = dict(v=1, kind='native-scheduled-worker')
GRANTS = dict(v=2, kind='native-scheduled-worker')
RECIPIENT = dict(v=3, kind='native-scheduled-worker')
TRAINER = dict(v=4, kind='native-scheduled-worker')
VERIFIER = dict(v=5, kind='native-scheduled-worker')


def receiving(cut, initial):
    """Resolve the verifier's learner from its original G slot or signed election."""
    from mesh.control.native_learner_roster import identities
    from mesh.runtime.fleet_native_verifier_inbox import assigned as inbox
    receiver = cut.participant_id, cut.incarnation
    work = inbox(cut, *receiver, include_work=True)
    learners = identities(cut._run)
    if work:
        subject = work['participant_id'], work['incarnation']
        require(subject in learners, D.REFUSED_ROLE)
    else:
        subject = None
        for block, owner in sorted(initial.owners.items()):
            candidate = owner['participant_id'], owner['incarnation']
            if candidate in learners:
                cut.budget.check()
                worker, _, _ = selection(initial, block, sequence=2)
                if (worker['participant_id'], worker['incarnation']) == receiver:
                    subject = candidate
                    break
        require(subject is not None, D.RETRY_UNAVAILABLE, 'no scheduled learner for this verifier')
    origin = CommittedReadCut(cut.keeper, binding=cut.binding, participant_id=subject[0],
        incarnation=subject[1], budget=cut.budget, cache=cut.cache, fetch=cut._fetch)
    require(origin.head_cid == cut.head_cid, D.HEAD_BELOW_FLOOR)
    return origin, work


def assigned(cut, initial):
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.runtime.fleet_native_opening_numerical import enabled
    from mesh.runtime.native_fold_observation_store import keys as observation_keys
    require(enabled(cut._run) and 'native_learner_roster' in cut._run and
            'native_fold_round' in cut._run and initial.policy.raw == S.RUN_OBJECTS.encode(cut._run),
            D.REFUSED_POLICY)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    admit(cut._run, cut.participant_id, cut.incarnation)
    subject = cut.participant_id, cut.incarnation
    blocks = [b for b, row in initial.owners.items() if
              (row['participant_id'], row['incarnation']) == subject]
    require(len(blocks) == 1, D.REFUSED_ROLE)
    block, = blocks
    own = cut.ownership(block)
    require((own.value['holder_pid'], own.value['holder_inc']) == subject and
            (own.value['state'], own.value['term']) == ('ACTIVE', 1), D.REFUSED_TERM)
    # head() replays W6 and both physical receipts for E1 and, after
    # publication, E2. The election receipt always names E1. This only
    # locates a recipient; every new job still requires its own G issue.
    current = cut.head(block)
    require(current.value['term'] == 1 and current.value['fold_seq'] in (1, 2), D.REFUSED_PREDECESSOR)
    parent_key = S.rest('head', block)
    parent = current
    if current.value['fold_seq'] == 2:
        parent_key = observation_keys(initial.run_cid, block)[2]
        parent = cut.record('ownership', parent_key, HEAD, partition=current.proof.partition)
        require((parent.value['block'], parent.value['term'], parent.value['fold_seq']) == (block, 1, 1)
                and ids.sha256(parent.raw) == current.value['previous_head_digest'], D.REFUSED_PREDECESSOR)
    verifier, assignment, source = selection(initial, block, sequence=2)
    trained.receipt(CutRecords(cut, block), initial, block, parent.raw, assignment, source)
    history = {S.rest('head', block): current.raw, S.rest('own', block): own.raw, parent_key: parent.raw}
    return history, parent, verifier, assignment, source


def ingress(ctx, body):
    from mesh.control.client import Cmp
    from mesh.control.services.native_execution import for_runtime
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.native_initial_fold import components
    from mesh.runtime.native_replay_jobs import _qualify
    require(type(body) is dict and type(body.get('v')) is int, D.REFUSED_BINDING)
    at_head = body['v'] == 6
    if at_head:
        require(set(body) == {'v', 'kind', 'head'} and body['kind'] == GRANTS['kind']
                and ids.is_cid(body['head']), D.REFUSED_BINDING)
    else:
        require(body in (QUERY, GRANTS, RECIPIENT, TRAINER, VERIFIER), D.REFUSED_BINDING)
    service = _service(ctx)
    runtime = ctx.context.relay_runtime
    guard = None
    if body in (TRAINER, VERIFIER):
        from mesh.runtime.native_trainer_sources import election
        guard = election(runtime)
    execution = for_runtime(runtime, service.owner_policy)
    budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
    with runtime.store.request_deadline(budget.deadline), runtime.store.request_cancellation(budget.cancel):
        cut = execution.reads._cut(binding=S.binding_of(runtime.ro), participant_id=ctx.participant_id,
            incarnation=ctx.incarnation, deadline=budget.deadline, cancel=budget.cancel)
        if at_head:
            require(body['head'] == cut.head_cid, D.HEAD_BELOW_FLOOR)
        requester = cut
        initial = components(service, dict(block=0))[1].initialization
        work = None
        if body in (RECIPIENT, VERIFIER):
            cut, work = receiving(requester, initial)
        history, parent, worker, assignment, source = assigned(cut, initial)
        block = parent.value['block']
        paths = trained.keys(initial.run_cid, block)
        physical = T.read(runtime.store, service.p, [*paths, *history])
        trained.receipt(physical, initial, block, parent.raw, assignment, source)
        require(all(physical.get(k) is not None and physical.get(k).value == raw
                    for k, raw in history.items()) and all(
            physical.get(k).mod_revision <= cut._source('ownership', service.p.partition)['revision']
            for k in (*paths, *history)), D.REFUSED_PREDECESSOR)
        if body in (RECIPIENT, VERIFIER):
            require((worker['participant_id'], worker['incarnation']) ==
                    (requester.participant_id, requester.incarnation), D.REFUSED_ROLE)
            remote = requester
        else:
            remote = CommittedReadCut(cut.keeper, binding=cut.binding, participant_id=worker['participant_id'],
                incarnation=worker['incarnation'], budget=budget, cache=cut.cache, fetch=cut._fetch)
        require(cut.head_cid == remote.head_cid, D.HEAD_BELOW_FLOOR)
        certs = []
        pins = [Cmp(r.key, 'MOD', 'EQUAL', r.mod_revision) for r in physical.rows.values() if r is not None]
        for subject in (cut, remote):
            cert, _, joins = execution._join(subject, physical.revision)
            require(all(r.lease == 0 and r.mod_revision <= cut._source('members','0')['revision']
                        for r in joins.values()), D.HEAD_BELOW_FLOOR)
            pins.extend(Cmp(r.key, 'MOD', 'EQUAL', r.mod_revision) for r in joins.values())
            member, _, _ = _qualify(subject, cert)
            if subject is requester:
                require((member['node_pubkey'], member['package_digest']) == (ctx.signer_key, ctx.package_digest),
                        D.REFUSED_AUTH)
            certs.append(cert)
        if at_head or body in (GRANTS, RECIPIENT):
            from mesh.runtime.native_verification_grants import check
            check(runtime, service, cut, remote, budget, work=work, source_pins=pins)
        if body in (TRAINER, VERIFIER):
            from mesh.runtime.native_trainer_sources import probe
            sources = probe(runtime, service, cut, remote, parent, pins, guard, budget)
            for subject in (cut, remote):
                subject._participant_fences()
                subject._check_current()
            budget.check()
            return cbor.encode(sources)
        for subject in (cut, remote):
            subject._participant_fences()
            subject._check_current()
        budget.check()
        if body == RECIPIENT:
            return cbor.encode(dict(source_head_cid=cut.head_cid, work=work,
                                    participant_id=cut.participant_id, incarnation=cut.incarnation))
        return cbor.encode(dict(participant_id=remote.participant_id, incarnation=remote.incarnation,
                                join_certificate=certs[1]))


def worker_identity(result):
    from mesh.runtime.fleet_native_worker_source import _body
    _body(result, {'participant_id', 'incarnation', 'join_certificate'})
    return result


def request(fleet, body, *, deadline, cancel, opening_head=None):
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.runtime.fleet_native_fold_query import fetch
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_worker_source import request as qualify
    require(type(body) is dict and set(body) == {'peer_id'} and type(body['peer_id']) is bytes,
            D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    origin = read_grant_cut(fleet, budget, qualify=True)
    require(opening_head is None or opening_head == origin.head_cid, D.HEAD_BELOW_FLOOR)
    initial = NativeInitialization.from_cut(fleet, origin)
    _, _, elected, _, _ = assigned(origin, initial)
    peer = body['peer_id']
    origin.current_relays([peer], exact=True)
    query = QUERY if opening_head is None else dict(GRANTS, v=6, head=opening_head)
    result = fetch(fleet.owner.transport, query, peer=peer, budget=budget, parse=worker_identity)
    require((result['participant_id'], result['incarnation']) ==
            (elected['participant_id'], elected['incarnation']), D.REFUSED_ROLE)
    checked = qualify(fleet, result, deadline=deadline, cancel=cancel)
    require(checked['source_head_cid'] == origin.head_cid, D.HEAD_BELOW_FLOOR)
    origin._participant_fences()
    origin._check_current()
    budget.check()
    return result


def resolve(producer, fleet, peer):
    from mesh.runtime.fleet_provider import RankFleetProvider
    require(type(fleet) is RankFleetProvider and producer.client is fleet.client, D.REFUSED_AUTH)
    result = worker_identity(fleet.client.request(OPERATION, dict(peer_id=peer),
                             deadline=producer.operation.deadline))
    return producer.select_worker(**result)
