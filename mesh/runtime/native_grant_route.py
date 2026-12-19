"""Read the live G election before selecting the physical native checkpoint store."""
from mesh.control import schema as S, txn as T
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


QUERY = dict(v=1, kind='native-grant-route')


def _route(value):
    require(type(value) is dict and set(value) == {'peer_id'} and type(value['peer_id']) is bytes,
            D.REFUSED_BINDING)
    return value


def ingress(ctx, body):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    service = _service(ctx)
    require(type(body) is dict and type(body.get('v')) is int and body == QUERY, D.REFUSED_BINDING)
    require('native_numerical_work' in service.ro, D.REFUSED_POLICY)
    store = service.store
    require(service.owner_policy is not None and format(store.cluster_id, 'x') == service.owner_policy.cluster_id,
            D.REFUSED_BINDING)
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    with store.request_deadline(budget.deadline), store.request_cancellation(budget.cancel):
        budget.check()
        auth = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
        tx = service._base(auth, service.p)
        service.authorize(tx, auth, ctx.participant_id, ctx.incarnation)
        service._package(auth, ctx.package_digest)
        grants = S.Partition(service.ro['run_id'], 'grants')
        key = S.svc_key('data', grants)
        view = T.read(store, grants, ['lineage', 'policy', key, 'election-floor/data'])
        require(view.get('lineage') is not None and view.get('lineage').value == auth.get('lineage').value and
                view.get('policy') is not None and view.get('policy').value == auth.get('policy').value and
                auth.decoded('policy', S.POLICY_COPIES)['run_status'] == 'TRAINING', D.REFUSED_POLICY)
        row, floor = view.get(key), view.get('election-floor/data')
        require(row is not None and floor is not None, D.RETRY_NOT_LEADER)
        election = S.LEADER_RECORD.decode(row.value)
        generation = S.ELECTION_FLOOR.decode(floor.value)
        require(row.lease > 0 and row.mod_revision == floor.mod_revision and
                (election['v'], election['service'], election['partition'], election['lease_id']) ==
                (1, 'data', grants.partition, str(row.lease)) and
                generation == dict(v=1, service='data', generation=election['election_generation'],
                                   term=election['term'], state='OPEN'), D.REFUSED_RECEIPT)
        # A routing hint expires like every other read. G still checks its
        # original election in each effect, and every physical Put names a peer.
        guards = T.Txn(grants).row(key, row).lease(key, row.lease).row('election-floor/data', floor)
        guards.row('policy', view.get('policy')).row('lineage', view.get('lineage'))
        tx.compares.extend(guards.compares)
        tx.check_budget()
        require(store.txn(tx.compares, []).succeeded, D.RETRY_NOT_LEADER)
        budget.check()
        return cbor.encode(dict(peer_id=election['principal_peer_id']))


def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_fold_query import fetch
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    require(type(body) is dict and not body, D.REFUSED_BINDING)
    require('native_numerical_work' in fleet.learner.run_object, D.REFUSED_POLICY)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    peers = [entry['peer_id'] for entry in cut._relay_candidates()['entries']]
    for peer in peers:
        try:
            reply = fetch(fleet.owner.transport, QUERY, peer=peer, budget=budget, parse=_route)
        except DynError as exc:
            budget.check()
            if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                continue
            raise
        require(reply['peer_id'] in peers, D.NOT_IN_RELAY_SET)
        cut.current_relays([reply['peer_id']], exact=True)
        cut._participant_fences()
        cut._check_current()
        fleet.learner._check()
        budget.check()
        return reply
    raise DynError(D.RETRY_UNAVAILABLE, 'no current relay returned the native G route')
