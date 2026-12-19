"""Exact original native initialization through the existing E set consumer.

This is a closed empty input domain, not a trained fold. E still screens and
records that empty set in its CAS. The output is the complete independently
signed checkpoint, with every original tensor, optimizer and intake byte.
"""
import time

from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_ownership import NativeInitialization, ORIGIN
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


class NativeInitialFold:
    def __init__(self, service, block, initialization):
        require(type(initialization) is NativeInitialization, D.REFUSED_POLICY)
        self.service, self.block, self.initialization = service, block, initialization

    def parent_keys(self):
        initial, block = self.initialization, self.block
        return (ORIGIN, 'op/' + initial.origin_q, initial.source_key(block),
            'op/' + initial.source_q(block), S.rest('native-initial-parent', block), f'head/{block}')

    def candidate_parent(self, tx, reads, state):
        # Both live publication and historical re-verification must select
        # their own parent from the original planner decision at this revision.
        keys = self.parent_keys()
        require(all(reads.partition.key(k) in reads.rows for k in keys), D.REFUSED_RECEIPT)
        self.initialization.check_source(reads, self.block)
        parent, head = keys[-2:]
        require(reads.get(head) is None and
            reads.decoded(parent, S.NATIVE_INITIAL_PARENT)['state_digest'] == state.state_digest,
            D.REFUSED_PREDECESSOR)
        for key in keys:
            tx.row(key, reads.get(key))
        return parent

    def no_packet(self, *args, **kwargs):
        raise DynError(D.REFUSED_STATE, 'contribution packets are forbidden during native initialization')

    def check(self, reads):
        initial, service = self.initialization, self.service
        source = initial.check_source(reads, self.block)
        require(reads.get(f'head/{self.block}') is None
            and reads.get(S.rest('root','aggregation',self.block)) is None
            and reads.decoded('policy',S.POLICY_COPIES)['run_status'] in ('OPENING','GENESIS'),
            D.REFUSED_PREDECESSOR)
        initial.authorize(service,T.Txn(reads.partition),reads,self.block)
        require(time.time_ns()//1_000_000 < source['assigned_unix_ms']+initial.run['timing']['T_ready'],
                D.REFUSED_DEADLINE)
        return source

    def keys(self, raw=None):
        if raw is not None:self.no_packet(raw)
        return self.initialization.keys(self.block)

    def seen(self, reads):
        self.check(reads)
        return frozenset()

    def snapshot(self, *args, **kwargs):
        return self.no_packet(*args, **kwargs)

    def reference(self, reads):
        self.check(reads)
        # There are no contribution vectors in this separately signed phase.
        # The full checkpoint comparison below supplies the numerical source;
        # no huge Python float copy of the owner's FP32 banks is constructed.
        return ()

    def packet_hints(self, head):
        require((head['block'],head['term'],head['fold_seq']) == (self.block,1,1), D.REFUSED_STATE)
        return ()

    def read_keys(self, head):
        self.packet_hints(head)
        return self.keys()

    def packets(self, head, reads):
        self.packet_hints(head)
        self.check(reads)
        return ()

    def fold(self, accepted, prior, reads, *, preverified=None):
        from mesh.runtime.fleet_native_initial import reference
        from mesh.runtime import fleet_state_pages as P
        require(not accepted and prior is None,D.REFUSED_STATE)
        source = self.check(reads)
        require(source['source_cid'] == self.initialization.owners[self.block]['cid'],D.REFUSED_RECEIPT)
        if (preverified is not None
                and preverified.get('block') == self.block
                and preverified.get('root_cid') == self.initialization.owners[self.block]['cid']):
            _, _, original_digest = self.initialization.checkpoint_identity(self.block)
            require(preverified['owner_state'] == original_digest, D.REFUSED_DIGEST)
            return preverified['expected_model']
        root,row = self.initialization.checkpoint(self.block)
        state = reference(self.initialization.run,root,self.initialization.fetch,self.block)
        require(state.state_digest == row['state_digest'],D.REFUSED_DIGEST)
        return P.prepare(state.to_bytes(),run_object=self.initialization.run,
            block=self.block,term=1,fold_seq=1)[0]

    def contribution_ids(self, plan, reads):
        self.check(reads)
        require(not plan.result.accepted and not plan.result.decisions and not plan.result.seen_additions
            and plan.result.actual_tokens == plan.result.quorum_weight == 0,D.REFUSED_STATE)
        return []

    def assignment(self, tx, reads, head):
        """Complete the original planner assignment in this SAME first E CAS."""
        from mesh.runtime.backbone.dyn_handlers import publication as E
        source = self.check(reads)
        block = self.block
        if self.initialization.has_initial_parent:
            self.initialization.authorize(self.service, tx, reads, block)
        key, q = S.rest('assignment',block,1),T.q_key('genesis-assignment',block,1)
        value = dict(v=2,**S.binding_of(self.initialization.run),run_object_cid=source['run_object_cid'],
            block=block,holder_pid=source['holder_pid'],holder_inc=source['holder_inc'],own_term=1,
            head_digest=ids.sha256(E.HEAD.encode(head)),assigned_unix_ms=source['assigned_unix_ms'],q=q)
        group=block//16
        group_key=S.rest('native-initial-group',group)
        previous=reads.decoded(group_key,S.NATIVE_INITIAL_GROUP)
        heads=[] if previous is None else previous['heads']
        if previous is not None:
            require(S.binding_of(previous)==S.binding_of(self.initialization.run)
                and previous['run_object_cid']==source['run_object_cid'] and previous['group']==group
                and previous['inventory_cid']==self.initialization.run['native_exports_cid'],D.REFUSED_RECEIPT)
        require(block not in {h['block'] for h in heads},D.REFUSED_PREDECESSOR)
        heads=sorted([*heads,dict(block=block,head_digest=value['head_digest'])],key=lambda h:h['block'])
        grouped=dict(v=1,**S.binding_of(self.initialization.run),run_object_cid=source['run_object_cid'],
            inventory_cid=self.initialization.run['native_exports_cid'],group=group,term=len(heads),last_block=block,
            heads=heads)
        for suffix in (ORIGIN,'op/'+self.initialization.origin_q,self.initialization.source_key(block),
                       'op/'+self.initialization.source_q(block)):
            tx.row(suffix,reads.get(suffix))
        tx.absent(key).put(key,S.OPENING_ASSIGNMENT.encode(value))
        tx.put(f'own/{block}',reads.get(f'own/{block}').value)
        # One immutable prefix grows per group; each bit is written in the
        # SAME original E effect as its actual first head and assignment.
        # Eight complete groups bound the later opening-edge comparisons.
        tx.row(group_key,reads.get(group_key)).put(group_key,S.NATIVE_INITIAL_GROUP.encode(grouped))
        tx.receipt(q,T.payload_hash({k:v for k,v in value.items() if k not in ('v','q')}),
                   'OK',dict(v=1,**S.binding_of(self.initialization.run)))


def components(service, head):
    from mesh.runtime.fleet_async import FleetAsync
    from mesh.runtime.fleet_owner import OwnerDiskBlobs, OwnerSetConsumer
    from mesh.runtime.fleet_screen import FleetScreen
    cache = getattr(service,'_native_initial_components',None)
    if cache is None:
        initial = NativeInitialization(service.ro,owner_policy=service.owner_policy,fetch=service._cpu_source_blob)
        cache = service._native_initial_components = (initial,{})
    initial, blocks = cache
    block = head['block']
    if block not in blocks:
        fold = NativeInitialFold(service,block,initial)
        screen = FleetScreen(service.ro,owner_policy=service.owner_policy,fetch_blob=service._cpu_source_blob,
            authenticate=fold.no_packet,decode=fold.no_packet,payload_norm=fold.no_packet,
            reference=fold.reference,source=fold)
        asynchronous = None if 'async_policy' not in service.ro else FleetAsync(service.ro,
            owner_policy=service.owner_policy,fetch_blob=service._cpu_source_blob,source=fold)
        blocks[block] = (OwnerSetConsumer(screen,blobs=OwnerDiskBlobs(service.disk,service.binding),
                                       asynchronous=asynchronous),fold)
    return blocks[block]


def selected(run, head):
    return 'native_initialization' in run and head['term'] == head['fold_seq'] == 1


def has_candidate_parent(run, head):
    return selected(run, head) and run['native_initialization']['v'] in (2, 3)
