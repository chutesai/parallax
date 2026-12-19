"""Offline root intent, executed by the original elected T45 supervisor.

The intent authorizes one exact CPU donor/order after its trained E2. It is
neither a delivery hint nor a second supervisor election. The original order,
receipt and signed T46 remain the only runtime control authority.
"""
from pathlib import Path
import time

from mesh.control import controls, schema as S, txn as T
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


INTENT = S.Schema('cpu-drain-intent', (
    S.F('v', S.UINT), *S.context_fields(), S.F('run_object_cid', S.CID),
    S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'),
    S.POS_UINT('participant_term'), S.POS_UINT('order_seq'), S.F('order_id', S.HEX32),
    S.F('action', S.TSTR, choices=('drain',)), S.F('reason', S.TSTR),
    S.F('effective_token', S.UINT), S.F('expiry_unix_ms', S.UNIX_MS),
    S.F('required_fold_seq', S.UINT, choices=(2,)),
))
FILENAME = 'cpu-drain-intent.cbor'


def authorize(run_env, *, root_seed, expiry_unix_ms):
    """Operator-side authoring. No live store, elected guard or seeded row."""
    run = S.RUN_OBJECTS.decode(envelope.open_envelope(run_env)['body'])
    L.work_policy(run)
    pid = run['cpu_ownership']['initial_holder']
    body = dict(v=1, **S.binding_of(run), run_object_cid=ids.cid(run_env),
        participant_id=pid, incarnation=1, participant_term=1, order_seq=1,
        order_id=ids.sha256(run_env+b'cpu-drain-order-v1')[:16].hex(),
        action='drain', reason='complete trained CPU exact handoff and departure',
        effective_token=0, expiry_unix_ms=expiry_unix_ms, required_fold_seq=2)
    return envelope.sign('cpu-drain-intent', INTENT.encode(body), root_seed)


def verify(signed, *, run, run_env, root_pubkey):
    body = INTENT.decode(envelope.verify('cpu-drain-intent', signed, root_pubkey).body_bytes)
    L.work_policy(run)
    require(S.binding_of(body) == S.binding_of(run) and body['run_object_cid'] == ids.cid(run_env)
        and body['participant_id'] == run['cpu_ownership']['initial_holder']
        and (body['incarnation'], body['participant_term'], body['order_seq'], body['effective_token']) == (1,1,1,0),
        D.REFUSED_BINDING, 'root drain intent differs from the original CPU run/donor')
    return body


class CpuDrainOrderGuard:
    """Authenticated accepted E2 and original current source rows in T45 CAS."""
    def __init__(self, runtime, signed, *, deadline):
        from types import SimpleNamespace
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.committed_reads import CommittedReads,ReadBudget
        from mesh.runtime.cpu_trunk_seed import same_cluster
        local=getattr(runtime.store,'_local',None)
        inherited=getattr(local,'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        cancelled=getattr(local,'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:runtime._stop.is_set()
            or cancelled is not None and cancelled.is_set())
        self.r, self.signed = runtime, signed
        self.intent = verify(signed, run=runtime.ro, run_env=runtime.plan.run_object_env,
            root_pubkey=(runtime.config.run_dir/'root.pub').read_bytes())
        # Source preparation spends the SAME root command as T45 submit.
        # Its signature grants no extra time while waiting for this head.
        deadline=min(deadline,time.monotonic()+max(0,self.intent['expiry_unix_ms']-runtime.clock())/1000)
        budget=ReadBudget(deadline,cancel)
        budget.check()
        with runtime.store.request_deadline(deadline):same_cluster(runtime)
        self.deadline = deadline
        self.rows = []
        with runtime.store.request_deadline(deadline):
            with budget.locked(runtime._head_lock):
                accepted = runtime.current_head()
                require(accepted is not None, D.HEAD_STALE)
            # The live ownership row can already be E2 while this accepted
            # snapshot still names E1. T43 must be able to publish the new cut
            # during verification of the original signed documents.
            cut = CommittedReads(RelayReadKeeper(runtime), fetch=runtime.sink.required_get)._cut(
                binding=runtime.binding, participant_id=self.intent['participant_id'], incarnation=1,
                deadline=deadline, cancel=cancel, expected_head=accepted.head_cid)
            own, head = cut.ownership(0), cut.head(0)
            require(own.value['state'] == 'ACTIVE' and
                (own.value['holder_pid'],own.value['holder_inc']) == (self.intent['participant_id'],1)
                and head.value['fold_seq'] == self.intent['required_fold_seq'],
                D.REFUSED_PREDECESSOR, 'root drain intent waits for the real trained E2')
            # E's signed frames and exact received state are independently
            # verified; a fold counter or an event label cannot trigger T45.
            from mesh.runtime.cpu_handoff import state_from_head
            state_from_head(runtime.ro, head.raw, cut.blob)
            self.head_cid = cut.head_cid
            source = cut._source('ownership',cut._home(0))
            for key, raw in (('own/0',own.raw),('head/0',head.raw)):
                p = S.Partition(runtime.ro['run_id'],'ownership',cut._home(0))
                row,_ = runtime.store.get(p.key(key))
                require(row is not None and row.value == raw and row.mod_revision <= source['revision'],
                    D.HEAD_BELOW_FLOOR)
                self.rows.append((p,key,row))
            pointer,_ = runtime.store.get(runtime.services_partition.key('heads/current'))
            require(pointer is not None and S.HEADS_CURRENT.decode(pointer.value)['body_cid'] ==
                ids.cid(S.CONTROL_HEAD.encode(cut._head)),D.HEAD_BELOW_FLOOR)
            self.rows.append((runtime.services_partition,'heads/current',pointer))
            # Independent reads during reconstruction may have delivered a
            # successor. Only the same live original cut can feed T45's CAS.
            with budget.locked(runtime._head_lock):
                cut._participant_fences()
                cut._check_current()
                budget.check()

    def conjoin(self,tx,reads):
        r = self.r
        require(time.monotonic() < self.deadline and r.clock() < self.intent['expiry_unix_ms'],D.REFUSED_DEADLINE)
        require(verify(self.signed,run=r.ro,run_env=r.plan.run_object_env,
            root_pubkey=(r.config.run_dir/'root.pub').read_bytes()) == self.intent,D.PAYLOAD_FORK)
        for p,key,row in self.rows:
            tx.compares.extend(T.Txn(p).row(key,row).compares)
        # Original membership, session lease, fence and policy are checked
        # again inside this very T45, in addition to its services pterm check.
        from mesh.control import members as M
        p = r.members_partition
        pid = self.intent['participant_id']
        keys = ['part/'+pid,'sess/'+pid,'pterm/'+pid,'fence/'+pid+'/1','policy']
        current = T.read(r.store,p,keys)
        part,sess,pt = (current.decoded(keys[0],M.PARTICIPANT_RECORD),
            current.decoded(keys[1],M.SESSION_RECORD),current.decoded(keys[2],M.PARTICIPANT_TERM))
        policy = current.decoded('policy',S.POLICY_COPIES)
        require(part is not None and sess is not None and pt is not None and policy is not None
            and (part['incarnation'],part['term'],part['status']) == (1,self.intent['participant_term'],'live')
            and (pt['incarnation'],pt['participant_term'],pt['status']) == (1,part['term'],'live')
            and (sess['participant_id'],sess['incarnation'],int(sess['lease_id'])) == (pid,1,current.get(keys[1]).lease)
            and current.get(keys[1]).lease > 0 and sess['fresh_until'] > r.clock()
            and current.get(keys[3]) is None and policy['run_object_cid'] == ids.cid(r.plan.run_object_env)
            and policy['run_status'] == 'TRAINING',D.REFUSED_AUTH)
        origin = T.Txn(p)
        for key in keys:origin.row(key,current.get(key))
        origin.lease(keys[1],current.get(keys[1]).lease)
        tx.compares.extend(origin.compares)

    def submit(self,guard):
        from types import SimpleNamespace
        from mesh.runtime.committed_reads import ReadBudget
        b,r = self.intent,self.r
        deadline=min(self.deadline,time.monotonic()+max(0,b['expiry_unix_ms']-r.clock())/1000)
        local=getattr(r.store,'_local',None)
        inherited=getattr(local,'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        cancelled=getattr(local,'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:r._stop.is_set()
            or cancelled is not None and cancelled.is_set())
        budget=ReadBudget(deadline,cancel)
        # Construction checked the full accepted E2 source. Original T45
        # still reads and validates before CAS; its IO must retain that SAME
        # allocation and the authenticated root command's expiry. Preserve
        # the owning receipt/UNKNOWN outcome if dispatch becomes ambiguous.
        with r.store.request_deadline(deadline),r.store.request_cancellation(cancel):
            budget.check()
            return controls.write_order(r.store,r.ro['run_id'],r.binding,guard,
                b['participant_id'],b['incarnation'],b['participant_term'],b['action'],b['reason'],
                b['expiry_unix_ms'],b['effective_token'],order_seq=b['order_seq'],order_id=b['order_id'],
                now_ms=r.clock(),run_object=r.ro,source_guard=self)


class CpuDrainOperator:
    """Optional immutable operator command, under the existing supervisor tick."""
    def __init__(self,runtime):
        self.r = runtime
        path = runtime.config.run_dir/FILENAME
        self.signed = path.read_bytes() if path.is_file() else None
        self.intent = None if self.signed is None else verify(self.signed,run=runtime.ro,
            run_env=runtime.plan.run_object_env,root_pubkey=(runtime.config.run_dir/'root.pub').read_bytes())

    def pending(self, *, require_accepted=False):
        if self.intent is None:return False
        b,r = self.intent,self.r
        q,ph = controls.order_ids(r.binding,b['participant_id'],b['incarnation'],b['participant_term'],
            b['action'],b['reason'],b['expiry_unix_ms'],b['effective_token'],b['order_seq'],b['order_id'])
        out = controls.query_receipt(r.store,r.ro['run_id'],q,ph)
        if out.ok:return False
        require(out.status == D.UNKNOWN_COMMIT,out.status,out.detail)
        if r.clock() >= b['expiry_unix_ms']:return False
        row,_ = r.store.get(S.Partition(r.ro['run_id'],'ownership').key('head/0'))
        if row is None:return False
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        if HEAD_RECORD.decode(row.value)['fold_seq'] != b['required_fold_seq']:
            return False
        # Only compete for a drain-only election once this relay has a cut
        # covering the actual quorum row. The elected guard reopens the full
        # physical source and compares its original rows in T45.
        if require_accepted:
            return row.mod_revision <= r.accepted_source_revisions(r.accepted).get('ownership', 0)
        return True

    def execute(self,guard):
        if not self.pending():return
        end = time.monotonic()+self.r.ro['limits']['rpc_query_deadline_ms']/1000
        source = CpuDrainOrderGuard(self.r,self.signed,deadline=end)
        out = source.submit(guard)
        require(out.ok,out.status,out.detail)
