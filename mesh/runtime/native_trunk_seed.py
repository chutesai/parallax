"""The elected placement service installs the original native step-zero F homes."""
from mesh.control import schema as S, txn as T
from mesh.runtime.backbone.dyn_handlers import publication as E, trunk as F
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.fleet_native_registry import inventory
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_ready_publication import authorize, keys as owner_keys
from mesh.runtime.native_trunk_replication import copies, measure
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def targets(frag):
    return ('native-trunk-seed/'+str(frag), 'home/'+str(frag), 'trunk-head/'+str(frag), 'trunk-parent/'+str(frag))


def seed_q(run_cid, frag):
    return T.q_key('native-trunk-seed', run_cid.hex(), frag)


def parent_rows(seed, replicas, policy_cid):
    raw = S.NATIVE_TRUNK_SEED.encode(seed)
    frag = seed['frag']
    parent = S.TRUNK_PARENT_V2.encode(dict(v=2, **S.binding_of(seed), frag=frag, term=1, version=0,
        model_cid=seed['model_cid'], model_digest=seed['model_cid'][len(ids.CID_PREFIX):],
        outcome_cid=ids.cid(raw), outcome_digest=ids.sha256(raw), state_cid=seed['state_cid'],
        state_digest=replicas['state_digest'], rank_digests=seed['rank_digests'], policy_cid=policy_cid,
        state_pages_cid=seed['state_pages_cid'], dependencies=seed['dependencies'],
        source_generation=seed['source_generation'], source_revision=seed['source_revision']))
    home = F.HOME.encode(dict(v=1, frag=frag, epoch=1, replicas=replicas['replica_ids'],
        failure_domains=replicas['failure_domains'], primary=replicas['replica_ids'][0], degraded=False, single_copy=False))
    head = F.HEAD.encode(dict(v=1, term=1, frag=frag, version=0,
        model_digest=seed['model_cid'][len(ids.CID_PREFIX):], outcome_digest=ids.sha256(raw)))
    return raw, home, head, parent


def vector(effect, genesis_raw):
    return S.dependency_vector_bytes(cbor.sorted_iarray([
        dict(cid=effect['model_cid'], record='native-trunk-model'),
        dict(cid=effect['state_pages_cid'], record='native-trunk-receiver'),
        dict(cid=ids.cid(genesis_raw), record='native-trunk-genesis')], ('cid',)))


class NativeTrunkSeed:
    def __init__(self, runtime, election, policy):
        self.r, self.election, self.policy = runtime, election, policy
        self.p = S.Partition(runtime.ro['run_id'], 'placement')
        T.require_service(election, self.p, 'placement')

    def reconcile(self):
        # The authenticated original requests placement after both disk ACKs.
        return ()

    def install(self, service, ctx, body):
        r, run = self.r, self.r.ro
        budget = ReadBudget(ctx.deadline, ctx.cancel)
        budget.check()
        policy = run.get('native_trunk_model', {})
        require(policy.get('v') in (3, 4, 5) and policy.get('export_cid') == body['source']
                and type(body['frag']) is int and body['frag'] >= 0, D.REFUSED_BINDING)
        frag, pid, inc = body['frag'], ctx.participant_id, ctx.incarnation
        require(service.ro == run and service.owner_policy.signed == self.policy.signed == r.plan.run_object_env
                and service.p.domain == 'ownership', D.REFUSED_BINDING)
        homes = {(e['domain'], e['partition']):e['cluster_id'] for e in r.plan.cluster_map['routes']}
        require(homes.get((self.p.domain,self.p.partition)) == homes.get((service.p.domain,service.p.partition))
                == service.store.cluster_id == r.store.cluster_id, D.REFUSED_BINDING)
        original = inventory(checked(r._cpu_source_blob, run['native_exports_cid']), run)
        matches = [e for e in original['exports'] if e['cid'] == body['source']]
        require(len(matches) == 1 and (matches[0]['participant_id'], matches[0]['incarnation']) == (pid, inc),
                D.REFUSED_AUTH)
        receipts = body['receipts']
        require(type(receipts) is list and len(receipts) == 2, D.REFUSED_RECEIPT)
        peers = [E.DURABILITY.validate(envelope.open_envelope(raw)['_body'])['replica'] for raw in receipts]
        def owner():
            for attempt in range(5):
                budget.check()
                reads = service._read(service.p, ['lineage', 'policy', *service.auth_keys(pid,inc),
                    *owner_keys(pid), *(S.rest('relay-copy', peer) for peer in peers)])
                tx = service._base(reads, service.p)
                member = authorize(service, reads, tx, pid, inc)
                require((member['node_pubkey'], member['capacity_class'], member['package_digest']) ==
                        (ctx.signer_key, matches[0]['capacity_class'], ctx.package_digest), D.REFUSED_AUTH)
                if service.store.txn(tx.compares, []).succeeded:
                    return reads, tx
                if attempt < 4:
                    import time as _time
                    _time.sleep(0.01)
            require(False, D.REFUSED_AUTH)
        owner()
        effect = measure(run, r.native_trunk_copy_inventory, frag, r.sink.required_get, boundary=budget.check)
        run_cid = ids.cid(self.policy.signed)
        q = seed_q(run_cid, frag)
        phash = T.payload_hash(dict(**S.binding_of(run), participant_id=pid, incarnation=inc,
                                    source=body['source'], frag=frag, receipts=receipts))
        rows = targets(frag)
        scope = 'native-trunk-seed'
        replay = 'replay/index/'+scope
        def build(reads):
            budget.check()
            r._assert_relay()
            require(S.LEADER_RECORD.decode(self.election.value)['principal_peer_id'] == r.node.peer_id,
                    D.RETRY_NOT_LEADER)
            tx = T.Txn(self.p).lineage(dict(v=1, **S.binding_of(run))).leader(self.election, service='placement')
            T.effect_policy(tx, reads, run, self.policy, r._publication_blob)
            state, route = reads.decoded('genesis', S.GENESIS_INSTALL), reads.decoded('route', S.ROUTE_RECORD)
            require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] in ('OPENING','GENESIS')
                    and state is not None and route is not None and state['state'] == 'COMPLETE'
                    and state['next_chunk'] == state['chunk_count'] and state['term'] > 0
                    and state['route_generation'] == route['route_generation'] == run['route_generation']
                    and state['run_object_cid'] == route['run_object_cid'] == run_cid, D.REFUSED_POLICY)
            tx.enabled(reads.get('route')).row('genesis', reads.get('genesis'))
            observed, authority = owner()
            replicas = copies(run, effect, receipts, lambda peer:service._replica(observed, peer, authority))
            tx.compares.extend(authority.compares)
            genesis_raw = reads.get('genesis').value
            deps = vector(effect, genesis_raw)
            seed = dict(v=2, **S.binding_of(run), **{k:effect[k] for k in ('frag','term','version','export_cid',
                'model_cid','state_pages_cid','state_cid','rank_digests')}, run_object_cid=run_cid,
                origin_pid=pid, origin_inc=inc, copies=E.RECEIPT_SET.encode(replicas), q=q,
                genesis_cid=ids.cid(genesis_raw), genesis=genesis_raw, source_generation=state['term'],
                source_revision=reads.get('genesis').mod_revision, dependencies=ids.cid(deps))
            values = parent_rows(seed, replicas, ids.cid(reads.get('policy').value))
            for key, value in zip(rows, values):
                require(reads.get(key) is None, D.REFUSED_PREDECESSOR)
                tx.absent(key).put(key, value)
            for raw in (values[0], genesis_raw, deps):
                r.sink.put(ids.cid(raw), raw)
                require(r.sink.required_get(ids.cid(raw)) == raw, D.REFUSED_DIGEST)
            tx.charge_replay(scope, reads.get(replay), live_window=run['replay_window_keys'],
                             source_lineage=run['lineage_id'])
            tx.receipt(q, phash, 'OK', S.binding_of(run))
            tx.compares = list(dict.fromkeys(tx.compares))
            budget.check()
            return tx
        return T.commit(r.store, self.p, q=q, phash=phash, read_suffixes=['lineage','policy','genesis','route',
            replay,*rows], build=build, attempts=1)


def ingress(ctx, body):
    from mesh.runtime.backbone.dyn_service import HandlerResult
    require(set(body) == {'kind','source','frag','receipts'}, D.REFUSED_BINDING)
    service = E._service(ctx)
    runtime = ctx.context.relay_runtime
    election = runtime.composition.placement_service
    actor = None if election is None else election.authority
    from mesh.control.services.placement import Placement
    if type(actor) is Placement:
        require(actor.store is runtime.store and actor.ro == runtime.ro, D.REFUSED_BINDING)
        actor = NativeTrunkSeed(runtime, actor.leader, service.owner_policy)
    require(type(actor) is NativeTrunkSeed and actor.r is runtime, D.RETRY_NOT_LEADER)
    with runtime.store.request_deadline(ctx.deadline), runtime.store.request_cancellation(ctx.cancel):
        out = actor.install(service, ctx, body)
    return HandlerResult(out.status, cbor.encode(dict(revision=out.revision)) if out.ok else b'')
