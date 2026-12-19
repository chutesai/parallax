"""Original CPU opening origin, written by the existing supervisor election.

The planner bootstrap and first E publication supply the immutable assignment.
This writer copies its original clock, compares every original source row and
live CPU authorization in the services transaction, and never installs a head.
"""
from mesh.control import schema as S, txn as T
from mesh.control.services.cpu_ownership import CpuOwnership, require
from mesh.control.services.planner import OWN
from mesh.runtime.backbone.dyn_handlers.publication import HEAD
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class CpuOpeningSources:
    def __init__(self, store, run_object, *, ownership, clock):
        require(type(ownership) is CpuOwnership and ownership.raw == S.RUN_OBJECTS.encode(run_object),
                D.REFUSED_POLICY)
        self.store, self.run, self.ownership, self.clock = store, run_object, ownership, clock
        self.p = S.Partition(run_object['run_id'], 'services')
        self.own = S.Partition(run_object['run_id'], 'ownership')

    def ensure(self, guard):
        T.require_service(guard, self.p, 'supervisor')
        run = self.run
        pid = run['cpu_ownership']['initial_holder']
        source_q = T.q_key('opening-source', ids.cid(self.ownership.policy.signed).hex())
        existing = T.read(self.store, self.p, ['opening-source', 'op/'+source_q])
        saved = existing.decoded('opening-source', S.OPENING_SOURCE)
        if saved is not None:
            receipt = existing.decoded('op/'+source_q, S.OPERATION_RECEIPT)
            require(S.binding_of(saved) == S.binding_of(run) and saved['q'] == source_q
                and saved['run_object_cid'] == ids.cid(self.ownership.policy.signed)
                and saved['sealed_blocks'] == list(range(run['geometry']['B']))
                and receipt is not None and S.binding_of(receipt) == S.binding_of(run)
                and receipt['q'] == source_q and receipt['result'] == 'OK'
                and receipt['payload_hash'] == T.payload_hash({k:v for k,v in saved.items() if k not in ('v','q')})
                and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                    for k in ('q','payload_hash','result','affected_keys')})
                and 'opening-source' in receipt['affected_keys'], D.REFUSED_RECEIPT)
        origin_q = T.q_key('cpu-owner-bootstrap', ids.cid(self.ownership.raw).hex())
        assignment_q = T.q_key('genesis-assignment', 0, 1)
        keys = ['policy', 'cpu-owner-bootstrap', 'op/'+origin_q, 'assignment/0/1',
                'op/'+assignment_q, 'own/0', 'head/0', *self.ownership.keys(pid, 1)]
        original = T.read(self.store, self.own, keys)
        origin = original.decoded('cpu-owner-bootstrap', S.CPU_OWNER_BOOTSTRAP)
        assignment = original.decoded('assignment/0/1', S.OPENING_ASSIGNMENT)
        require(origin is not None and assignment is not None, D.RETRY_UNAVAILABLE,
                'original CPU assignment and full E head not committed')
        source = dict(v=2, **S.binding_of(run), run_object_cid=ids.cid(self.ownership.policy.signed),
            opened_unix_ms=origin['assigned_unix_ms'], sealed_blocks=list(range(run['geometry']['B'])))
        source['q'] = T.q_key('opening-source', source['run_object_cid'].hex())
        receipt = original.decoded('op/'+origin_q, S.OPERATION_RECEIPT)
        require(receipt is not None and S.binding_of(origin) == S.binding_of(receipt) == S.binding_of(run)
            and origin['q'] == receipt['q'] == origin_q and receipt['result'] == 'OK'
            and origin['run_object_cid'] == source['run_object_cid']
            and (origin['block'], origin['holder_pid'], origin['holder_inc'], origin['own_term']) == (0, pid, 1, 1)
            and receipt['payload_hash'] == T.payload_hash({k:v for k,v in origin.items() if k not in ('v','q')})
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                for k in ('q','payload_hash','result','affected_keys')})
            and {'cpu-owner-bootstrap','own/0'} <= set(receipt['affected_keys']), D.REFUSED_RECEIPT)
        assignment_receipt = original.decoded('op/'+assignment_q, S.OPERATION_RECEIPT)
        require(assignment_receipt is not None, D.REFUSED_RECEIPT)
        S.validate_opening_assignment(source, assignment, run_object=run,
            run_object_env=self.ownership.policy.signed, receipt=assignment_receipt)
        require(assignment_receipt['decision_digest'] == T.payload_hash({k:assignment_receipt[k]
            for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
        if saved is not None:
            require(saved == source, D.REFUSED_RECEIPT, 'opening source changed its original assignment clock')
            return T._receipt_outcome(existing.get('op/'+source_q),
                existing.decoded('op/'+source_q, S.OPERATION_RECEIPT)['payload_hash'], existing.revision)
        own, head = original.decoded('own/0', OWN), original.decoded('head/0', HEAD)
        require(own is not None and head is not None
            and (own['holder_pid'], own['holder_inc'], own['term'], own['state']) == (pid, 1, 1, 'ACTIVE')
            and (head['block'], head['term'], head['fold_seq']) == (0, 1, 1)
            and assignment['head_digest'] == ids.sha256(original.get('head/0').value), D.REFUSED_RECEIPT)
        q = source['q']
        semantic = {k:v for k,v in source.items() if k not in ('v','q')}
        replay = S.rest('replay','index','opening-source')

        def build(reads):
            require(reads.get('opening-source') is None, D.REFUSED_PREDECESSOR)
            tx = T.Txn(self.p).lineage(dict(v=1, **S.binding_of(run)))
            tx.policy(reads.get('policy'), supported_versions=(2,)).leader(guard, service='supervisor')
            # These compares retain the ORIGINAL source revision, not a later
            # read or an unsigned projection of the source's content.
            authority = T.Txn(self.own)
            self.ownership.authorize(authority, original, run, pid, 1, now_ms=self.clock())
            for key in keys:
                authority.row(key, original.get(key))
            tx.compares.extend(authority.compares)
            tx.absent('opening-source').put('opening-source', S.OPENING_SOURCE.encode(source))
            tx.charge_replay('opening-source', reads.get(replay), live_window=run['replay_window_keys'],
                            source_lineage=run['lineage_id'])
            tx.receipt(q, T.payload_hash(semantic), 'OK', dict(v=1, **S.binding_of(run)))
            return tx

        return T.commit(self.store, self.p, q=q, phash=T.payload_hash(semantic),
            read_suffixes=['lineage','policy','opening-source',replay], build=build, attempts=1)

    def guards(self):
        """Pin immutable origins in every lifecycle effect that consumes them."""
        q = T.q_key('opening-source', ids.cid(self.ownership.policy.signed).hex())
        tx = T.Txn(self.p)
        rows = T.read(self.store, self.p, ['opening-source', 'op/'+q])
        for key in ('opening-source', 'op/'+q):
            require(rows.get(key) is not None, D.REFUSED_RECEIPT)
            tx.row(key, rows.get(key))
        origin = T.Txn(self.own)
        keys = ['cpu-owner-bootstrap', 'op/'+T.q_key('cpu-owner-bootstrap', ids.cid(self.ownership.raw).hex()),
                'assignment/0/1','op/'+T.q_key('genesis-assignment',0,1)]
        rows = T.read(self.store, self.own, keys)
        for key in keys:
            require(rows.get(key) is not None, D.REFUSED_RECEIPT)
            origin.row(key,rows.get(key))
        return tuple([*tx.compares, *origin.compares])
