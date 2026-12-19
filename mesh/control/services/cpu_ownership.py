"""Explicit certified CPU ownership, separate from hardware qualification.

This consumes a separately signed RunObject policy. A benchmark or numerical
completion does not authorize ownership. Every use pins the current original
member, projection cursor, AuthKey lease, fence absence and policy in the same
effect transaction. There is no implicit CPU fallback for hardware eligibility.
"""
from mesh.control import members as M, schema as S
from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_ROLE, detail='certified CPU ownership source differs'):
    if not ok:
        raise DynError(status, detail)


class CpuOwnership:
    def __init__(self, run_object, *, owner_policy, read_blob):
        S.RUN_OBJECT_V2.validate(run_object)
        require(type(owner_policy) is OwnerPolicy and owner_policy.raw == S.RUN_OBJECTS.encode(run_object),
                D.REFUSED_POLICY)
        require('cpu_ownership' in run_object, D.REFUSED_POLICY)
        self.raw, self.policy, self.read_blob = owner_policy.raw, owner_policy, read_blob

    @staticmethod
    def keys(pid, inc):
        return [S.rest('pterm', pid), S.rest('auth', pid, inc), S.rest('fence', pid, inc),
                S.rest('src', 'member', pid), S.rest('source', 'member', pid)]

    def authorize(self, tx, reads, run_object, pid, inc, *, now_ms):
        require(S.RUN_OBJECTS.encode(run_object) == self.raw, D.REFUSED_POLICY)
        policy = self.policy.check(run_object, reads.get('policy'), self.read_blob)
        require(policy.get('cpu_ownership') == run_object['cpu_ownership'], D.REFUSED_POLICY)
        subject = next((s for s in run_object['cpu_execution']['subjects'] if s['participant_id'] == pid), None)
        require(subject is not None and inc == 1, D.WRONG_INCARNATION)
        pk, ak, fk, sk, ck = self.keys(pid, inc)
        pt = reads.decoded(pk, M.PARTICIPANT_TERM)
        auth = reads.decoded(ak, M.AUTH_KEY)
        source = reads.decoded(sk, M.SOURCE_MEMBER)
        cursor = reads.decoded(ck, M.PROJECTION_CURSOR)
        require(pt is not None and auth is not None and source is not None and cursor is not None
            and reads.get(fk) is None and reads.get(ak).lease > 0, D.REFUSED_AUTH,
            'CPU owner requires original current member/auth/source/cursor and live unfenced lease')
        require((pt['participant_id'], pt['incarnation'], pt['status'], pt['role'], pt['effect_scope']) ==
                (pid, inc, 'live', 'trainer', 'participant')
            and (auth['participant_id'], auth['incarnation'], auth['participant_term'], int(auth['lease_id'])) ==
                (pid, inc, pt['participant_term'], reads.get(ak).lease), D.REFUSED_AUTH,
            'CPU owner participant term and leased auth identity differ')
        require((source['participant_id'], source['incarnation'], source['status'], source['role'], source['effect_scope']) ==
                (pid, inc, 'live', 'trainer', 'participant')
            and cursor['source_lineage'] == run_object['lineage_id'] and cursor['source_partition'] == '0'
            and source['source_generation'] == pt['source_generation'] == cursor['source_generation'] >= cursor['floor_generation']
            and source['source_revision'] == pt['source_revision'] == cursor['source_revision']
            and source['source_digest'] == pt['source_digest'] == cursor['source_digest']
            and source['participant_term'] == pt['participant_term'] and source['fresh_until'] > now_ms,
                D.REFUSED_AUTH, 'CPU owner member source/cursor/floor/participant identity or original freshness differs')
        raw = self.read_blob(ids.CID_PREFIX+source['source_digest'])
        require(type(raw) is bytes and ids.sha256(raw) == source['source_digest'], D.REFUSED_DIGEST)
        member = M.PARTICIPANT_RECORD.decode(raw)
        measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
            subject['measurement'], subject['node_pubkey']).body_bytes)
        require((member['participant_id'], member['incarnation'], member['term'], member['status'], member['node_pubkey'],
                 member['capacity_class'], member['package_digest'], member['owner_eligibility']) ==
                (pid, inc, pt['participant_term'], 'live', subject['node_pubkey'], measurement['capacity_class'],
                 measurement['package_digest'], False), D.REFUSED_BINDING)
        require(measurement['not_before_unix_ms'] <= now_ms < measurement['expiry_unix_ms'], D.REFUSED_DEADLINE)
        require(measurement['package_digest'] not in policy['packages_revoked']
            and any(p['digest'] == measurement['package_digest'] and p['valid_from_token'] == 0
                for p in policy['packages']), D.REFUSED_PACKAGE)
        for key in (pk, ak, sk, ck):
            tx.row(key, reads.get(key))
        tx.lease(ak, reads.get(ak).lease).absent(fk)
        return pt


class CpuInitialOwnership:
    """Planner's first owner assignment before its first real E publication.

    This assigns no head, READY or TRAINING permission. The original opening
    barrier stays closed while the selected owner stages its initialized full
    state, obtains ordinary two-copy receipts and publishes through E. The
    separately persisted source/receipt survives an ambiguous assignment reply.
    """
    def __init__(self, store, partition, guard, run_object, *, ownership, clock, runtime=None):
        from mesh.control import txn as T
        T.require_service(guard, partition, 'planner')
        require(partition.domain == 'ownership' and partition.partition == '0'
            and type(ownership) is CpuOwnership and ownership.raw == S.RUN_OBJECTS.encode(run_object), D.REFUSED_POLICY)
        self.store, self.p, self.leader = store, partition, guard
        self.raw, self.ownership, self.clock = ownership.raw, ownership, clock
        self.binding = dict(v=1, **S.binding_of(run_object))
        self._pending = None
        self.handoff = None
        if runtime is not None:
            from .cpu_handoff_planner import CpuHandoffPlanner
            self.handoff = CpuHandoffPlanner(runtime,guard,ownership)

    def reconcile(self):
        outcomes = [self.begin()]
        if self.handoff is not None:
            row,_ = self.store.get(self.p.key('safe-point/0'))
            if row is not None:outcomes.append(self.handoff.start(row.value))
        return outcomes

    def begin(self):
        from mesh.control import txn as T
        from mesh.control.services.planner import OWN
        run = S.RUN_OBJECTS.decode(self.raw)
        pid, inc = run['cpu_ownership']['initial_holder'], 1
        source_key, own_key = 'cpu-owner-bootstrap', 'own/0'
        q = T.q_key('cpu-owner-bootstrap', ids.cid(self.raw).hex())
        index = S.rest('replay', 'index', 'cpu-owner-bootstrap')
        keys = ['genesis', 'lineage', 'policy', 'route', source_key, own_key, 'head/0', index,
                *self.ownership.keys(pid, inc)]
        initial = T.read(self.store, self.p, keys)
        existing = initial.decoded(source_key, S.CPU_OWNER_BOOTSTRAP)
        if existing is not None:
            source = existing
        else:
            if self._pending is None:
                self.ownership.authorize(T.Txn(self.p), initial, run, pid, inc, now_ms=self.clock())
                self._pending = dict(v=2, **S.binding_of(run), run_object_cid=ids.cid(self.ownership.policy.signed),
                    block=0, holder_pid=pid, holder_inc=inc, own_term=1, assigned_unix_ms=self.clock(), q=q)
            source = self._pending
        require(S.binding_of(source) == S.binding_of(run) and source['q'] == q
            and source['run_object_cid'] == ids.cid(self.ownership.policy.signed)
            and (source['block'], source['holder_pid'], source['holder_inc'], source['own_term']) ==
                (0, pid, inc, 1), D.REFUSED_BINDING)
        S.CPU_OWNER_BOOTSTRAP.validate(source)
        semantic = {k:v for k,v in source.items() if k not in ('v', 'q')}

        def build(reads):
            genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
            route = reads.decoded('route', S.ROUTE_RECORD)
            require(genesis is not None and genesis['state'] == 'COMPLETE' and route is not None
                and S.binding_of(genesis) == S.binding_of(run)
                and genesis['run_object_cid'] == route['run_object_cid'] == source['run_object_cid']
                and genesis['route_generation'] == route['route_generation'] == run['route_generation']
                and route['ranges'] == [0]
                and reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'OPENING', D.REFUSED_POLICY)
            tx = T.Txn(self.p).lineage(self.binding).policy(reads.get('policy'), supported_versions=(2,))
            tx.leader(self.leader, service='planner').enabled(reads.get('route')).row('genesis', reads.get('genesis'))
            self.ownership.authorize(tx, reads, run, pid, inc, now_ms=self.clock())
            require(reads.get(source_key) is None and reads.get(own_key) is None and reads.get('head/0') is None,
                    D.REFUSED_PREDECESSOR)
            tx.absent(source_key).absent(own_key).absent('head/0')
            tx.put(source_key, S.CPU_OWNER_BOOTSTRAP.encode(source))
            tx.put(own_key, OWN.encode(dict(v=1, block=0, holder_pid=pid, holder_inc=inc, term=1,
                state='ACTIVE', replicas=[])))
            tx.charge_replay('cpu-owner-bootstrap', reads.get(index),
                live_window=run['limits']['replay_window_keys'], source_lineage=run['lineage_id'])
            tx.receipt(q, T.payload_hash(semantic), 'OK', self.binding)
            return tx

        result = T.commit(self.store, self.p, q=q, phash=T.payload_hash(semantic), read_suffixes=keys, build=build)
        if result.ok:
            self._pending = None
        return result
