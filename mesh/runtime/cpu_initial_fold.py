"""Exact CPU epoch-1 initialization through the ordinary set consumer.

The signed CPU ownership policy selects this closed initialization phase. It
accepts no contribution packets and cannot produce a trained fold. The full
numerical initializer and its twelve-component state are independently rebuilt
from the original recipe; E compares the result with the actual staged model.
OwnerSetConsumer still screens/persists the original empty set in E's CAS.
"""
import time

from mesh.control import schema as S, txn as T
from mesh.control.services.cpu_ownership import CpuOwnership
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_STATE):
    if not ok:
        raise DynError(status, 'CPU initialization requires its original empty epoch-1 source')


class CpuInitialFold:
    def __init__(self, run_object, *, ownership, fetch):
        require(type(ownership) is CpuOwnership and ownership.raw == S.RUN_OBJECTS.encode(run_object), D.REFUSED_POLICY)
        self.raw, self.ownership, self.fetch = ownership.raw, ownership, fetch
        self.q = T.q_key('cpu-owner-bootstrap', ids.cid(self.raw).hex())

    def keys(self, raw=None):
        if raw is not None:
            self.no_packet(raw)
        run = S.RUN_OBJECTS.decode(self.raw)
        return ('cpu-owner-bootstrap', 'op/'+self.q, 'own/0', 'head/0', 'genesis', 'route',
            'root/aggregation/0', *self.ownership.keys(run['cpu_ownership']['initial_holder'], 1))

    def check(self, reads):
        from mesh.control.services.planner import OWN
        run = S.RUN_OBJECTS.decode(self.raw)
        source = reads.decoded('cpu-owner-bootstrap', S.CPU_OWNER_BOOTSTRAP)
        receipt = reads.decoded('op/'+self.q, S.OPERATION_RECEIPT)
        own = reads.decoded('own/0', OWN)
        genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
        route = reads.decoded('route', S.ROUTE_RECORD)
        pid = run['cpu_ownership']['initial_holder']
        require(source is not None and receipt is not None and own is not None
            and genesis is not None and route is not None)
        require(S.binding_of(source) == S.binding_of(receipt) == S.binding_of(genesis) == S.binding_of(run)
            and source['run_object_cid'] == genesis['run_object_cid'] == route['run_object_cid'] == ids.cid(self.ownership.policy.signed)
            and source['q'] == receipt['q'] == self.q and receipt['result'] == 'OK'
            and (source['holder_pid'], source['holder_inc'], source['own_term']) == (pid, 1, 1)
            and (own['block'], own['holder_pid'], own['holder_inc'], own['term'], own['state'], own['replicas']) ==
                (0, pid, 1, 1, 'ACTIVE', [])
            and genesis['state'] == 'COMPLETE' and route['enabled'] and route['ranges'] == [0]
            and genesis['route_generation'] == route['route_generation'] == run['route_generation']
            and reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'OPENING'
            and reads.get('head/0') is None and reads.get('root/aggregation/0') is None)
        require(receipt['payload_hash'] == T.payload_hash({k:v for k,v in source.items() if k not in ('v','q')})
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')})
            and {'cpu-owner-bootstrap','own/0'} <= set(receipt['affected_keys']), D.REFUSED_RECEIPT)
        self.ownership.authorize(T.Txn(reads.partition), reads, run, pid, 1, now_ms=time.time_ns()//1_000_000)
        return run

    def seen(self, reads):
        # Absence of BOTH the original head and the aggregation root is pinned
        # by the ordinary consumer, not inferred from a missing local history.
        self.check(reads)
        return frozenset()

    @staticmethod
    def no_packet(*args, **kwargs):
        # The initialization protocol has an empty packet domain. This is a
        # refusal of a packet in that phase, never fabricated work/admission.
        raise DynError(D.REFUSED_STATE, 'contribution packets are forbidden during CPU initialization')

    def snapshot(self, *args, **kwargs):
        return self.no_packet(*args, **kwargs)

    def backend(self, reads):
        from mesh.participant.backends.cpu import CpuEmbedding
        run = self.check(reads)
        raw = self.fetch(run['model']['recipe_cid'])
        require(type(raw) is bytes and ids.cid(raw) == run['model']['recipe_cid'], D.REFUSED_DIGEST)
        return CpuEmbedding(run, recipe_raw=raw)

    def reference(self, reads):
        return tuple(self.backend(reads).model.weight.detach().reshape(-1).tolist())

    @staticmethod
    def packet_hints(head):
        require((head['block'], head['term'], head['fold_seq']) == (0,1,1))
        return ()

    def read_keys(self, head):
        self.packet_hints(head)
        return self.keys()

    def packets(self, head, reads):
        self.packet_hints(head)
        self.check(reads)
        return ()

    def fold(self, accepted, prior, reads):
        from mesh.participant.backends.cpu_owner import CpuOwnerState
        from mesh.runtime.fleet_state_pages import prepare
        require(not accepted and prior is None)
        backend = self.backend(reads)
        state = CpuOwnerState(backend).capture_block()
        require(backend.steps == backend.input_tokens == backend.actual_tokens == 0 and not backend.optimizer.state)
        return prepare(state.to_bytes(), run_object=backend.run, block=0, term=1, fold_seq=1)[0]

    def contribution_ids(self, plan, reads):
        self.check(reads)
        require(not plan.result.accepted and not plan.result.decisions and not plan.result.seen_additions
            and plan.result.actual_tokens == plan.result.quorum_weight == 0)
        return []


def consumers(run_object, *, ownership, disk, binding):
    from mesh.runtime.fleet_async import FleetAsync
    from mesh.runtime.fleet_owner import OwnerDiskBlobs, OwnerSetConsumer
    from mesh.runtime.fleet_screen import FleetScreen
    fetch = lambda cid: disk.dyn_read_blob(binding, cid)
    initial = CpuInitialFold(run_object, ownership=ownership, fetch=fetch)
    screen = FleetScreen(run_object, owner_policy=ownership.policy, fetch_blob=fetch,
        authenticate=initial.no_packet, decode=initial.no_packet, payload_norm=initial.no_packet,
        reference=initial.reference, source=initial)
    asynchronous = None
    if 'async_policy' in run_object:
        asynchronous = FleetAsync(run_object, owner_policy=ownership.policy, fetch_blob=fetch, source=initial)
    return OwnerSetConsumer(screen, blobs=OwnerDiskBlobs(disk,binding), asynchronous=asynchronous), initial
