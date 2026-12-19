"""Exact CPU self-retirement and an independent, still-live target observer.

All effects use original members transactions. A handoff, a successful rank
exit or a donor-signed request is insufficient authority to reap a rank.
"""
import time

from mesh.control import controls, members as M, schema as S, txn as T
from mesh.runtime import cpu_handoff as H, fleet_cpu_state as C
from mesh.runtime.fleet_drain import DrainObservation,verify_departure,verify_handoff_completion
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError, DynStatus as D


RETIRE = S.Schema('cpu-retirement-request', (
    S.F('v',S.UINT),*S.context_fields(),S.F('participant_id',S.HEX64),S.POS_UINT('incarnation'),
    S.F('order',S.BSTR,max_len=S.CONTROL_BYTES),S.F('attempt_id',S.HEX32),
    S.F('state_digest',S.DIGEST),S.F('source_head_cid',S.CID),
    S.F('original_deadline_unix_ms',S.UNIX_MS)),version=2)
PROOF = S.Schema('cpu-departure-proof', (
    S.F('v',S.UINT),*S.context_fields(),S.F('participant_id',S.HEX64),S.POS_UINT('incarnation'),
    S.F('observer_pid',S.HEX64),S.POS_UINT('observer_inc'),S.F('request',S.BSTR,max_len=S.CONTROL_BYTES),
    S.F('revoke_id',S.HEX32),S.F('source_head_cid',S.CID),S.F('observed_unix_ms',S.UNIX_MS),
    S.F('original_deadline_unix_ms',S.UNIX_MS)),version=2)


def request_key(request):
    return 'cpu-retire-request/'+request['participant_id']+'/'+controls.ORDER.decode(request['order'])['order_id']


def proof_key(request):return request_key(request).replace('cpu-retire-request/','cpu-departure-proof/',1)


def verify_request(signed,run):
    b=RETIRE.decode(envelope.open_envelope(signed)['body'])
    H.require(S.binding_of(b) == S.binding_of(run) and b['participant_id'] == run['cpu_ownership']['initial_holder']
        and b['incarnation'] == 1,D.REFUSED_BINDING)
    RETIRE.decode(envelope.verify('cpu-retirement-request',signed,H.subject(run,b['participant_id'])['node_pubkey']).body_bytes)
    order=controls.ORDER.decode(b['order'])
    H.require((order['participant_id'],order['incarnation'],order['action']) == (b['participant_id'],1,'drain')
        and S.binding_of(order) == S.binding_of(run)
        and b['original_deadline_unix_ms'] <= order['expiry_unix_ms'],D.REFUSED_AUTH)
    return b


@ids.component_digest_scope()
def completion(cut,raw):
    """Independently check complete original I, READY and both receipt sets."""
    run=cut._run
    order=controls.ORDER.decode(raw)
    pid=order['participant_id']
    H.require(pid == run['cpu_ownership']['initial_holder'] and order['incarnation'] == 1
        and order['action'] == 'drain' and S.binding_of(order) == cut.binding,D.REFUSED_BINDING)
    orders=cbor.decode(cut.blob(cut.policy().value['orders_cid']))
    H.require([controls.ORDER.encode(o) for o in orders if o['participant_id'] == pid] == [raw],D.PAYLOAD_FORK)
    H.require(time.time_ns()//1_000_000 < order['expiry_unix_ms'],D.REFUSED_DEADLINE)
    own=cut.ownership(0).value
    home=cut._home(0)
    x=cut.record('ownership','xfer/0',S.ownership_schema('xfer',run),partition=home).value
    H.require(x['kind'] == 'handoff' and x['status'] == 'DONE' and not x['attempt_active']
        and (x['from_pid'],x['from_inc'],x['source_term']) == (pid,1,order['participant_term'])
        and x['cut_fold_seq'] == 2 and own['state'] == 'ACTIVE'
        and (own['holder_pid'],own['holder_inc'],own['term']) == (x['to_pid'],x['to_inc'],x['expected_own_term']+1),
        D.REFUSED_ATTEMPT,'departure requires the original trained E2 handoff')
    verify_handoff_completion(cut,0,x,home,participant_id=pid,binding=cut.binding,geometry=C.geometry(run),run=run)
    observation=DrainObservation(S.LINEAGE_BINDING.encode(dict(v=1,**cut.binding)),pid,1,raw,cut.head_cid,
        (),((0,'DONE',own['term'],x['attempt_id']),),(0,))
    return observation,x


def settled(cut,pid):
    """No local counter can stand in for original G settlement."""
    from mesh.data.grants import RANGE
    progress=cut.record('grants','cpu-progress/'+pid+'/1',S.CPU_WORK_PROGRESS).value
    H.require(progress['capture_seq'] == S.cpu_qualification_steps(cut._run),D.REFUSED_STATE)
    from mesh.data.grants import INDEX
    for key in ('grant-index/'+pid,'grant-index/'+pid+'/1'):
        index=cut.record('grants',key,INDEX).value
        H.require(index['active_count'] == index['young_count'] == 0,D.RETRY_UNAVAILABLE)
    for (domain,partition,key),raw in cut._rows.items():
        if domain == 'grants' and key.startswith('range/'):
            grant=RANGE.decode(raw)
            H.require((grant['participant_id'],grant['incarnation']) != (pid,1),D.RETRY_UNAVAILABLE,
                'original G Abandon/Complete settlement is still pending')
    cut._check_current()


def live_member(tx,reads,pid,inc,*,now):
    pk,tk,sk,fk='part/'+pid,'pterm/'+pid,'sess/'+pid,S.rest('fence',pid,inc)
    part,pt,sess=reads.decoded(pk,M.PARTICIPANT_RECORD),reads.decoded(tk,M.PARTICIPANT_TERM),reads.decoded(sk,M.SESSION_RECORD)
    H.require(part is not None and pt is not None and sess is not None
        and (part['incarnation'],part['status']) == (inc,'live')
        and (pt['incarnation'],pt['status'],pt['participant_term']) == (inc,'live',part['term'])
        and (sess['participant_id'],sess['incarnation'],int(sess['lease_id'])) == (pid,inc,reads.get(sk).lease)
        and reads.get(sk).lease > 0 and sess['fresh_until'] > now and reads.get(fk) is None,D.REFUSED_AUTH)
    for key in (pk,tk,sk,fk):tx.row(key,reads.get(key))
    tx.lease(sk,reads.get(sk).lease)
    policy=reads.decoded('policy',S.POLICY_COPIES)
    H.require(policy is not None and part['package_digest'] not in policy['packages_revoked']
        and any(p['digest'] == part['package_digest'] and p['valid_from_token'] == 0 for p in policy['packages']),D.REFUSED_PACKAGE)


def current_order(r,tx,raw):
    order=controls.ORDER.decode(raw)
    key='order/'+order['participant_id']
    row,_=r.store.get(r.services_partition.key(key))
    H.require(row is not None and row.value == raw,D.PAYLOAD_FORK,'original T45 order changed')
    tx.compares.extend(T.Txn(r.services_partition).row(key,row).compares)


def member_keys(pid,inc):return ['part/'+pid,'pterm/'+pid,'sess/'+pid,S.rest('fence',pid,inc)]


def pin(cut,r,tx,keys):
    """Compare original source MOD/bytes and current head in the SAME effect."""
    # Every caller consumed the original completed I. Its signed point is
    # part of that source too: unchanged own/xfer/head/receipts cannot bless
    # a substituted point, or a same-byte rewrite after the accepted cut.
    home=cut._home(0)
    point=('ownership',home,'safe-point/0')
    H.require(type(cut._rows.get(point)) is bytes,D.REFUSED_RECEIPT)
    keys=tuple(dict.fromkeys([*keys,point]))
    revisions={(s['domain'],s['partition']):s['revision'] for s in cut._sources}
    home_source=S.Partition(r.ro['run_id'],'ownership',home)
    inputs=('cpu-handoff-input/0','source/cpu-handoff-input/0')
    pointer_key=r.services_partition.key('heads/current')
    paths=[S.Partition(r.ro['run_id'],d,p).key(key) for d,p,key in keys]
    paths.extend(home_source.key(key) for key in inputs)
    paths.append(pointer_key)
    # Original comparisons remain on the closing effect. Observe all their
    # actual values, MODs and leases at one linearizable etcd revision.
    paths=list(dict.fromkeys(paths))
    rows,_=r.store.get_many(paths)
    H.require(rows.keys()==set(paths),D.RETRY_UNAVAILABLE,'incomplete departure source read')
    for d,p,key in keys:
        source=S.Partition(r.ro['run_id'],d,p)
        original=cut._rows.get((d,p,key))
        row=rows[source.key(key)]
        H.require((row is None and original is None) or (row is not None and row.value == original
            and row.mod_revision <= revisions[d,p]),D.HEAD_BELOW_FLOOR)
        origin=T.Txn(source).row(key,row)
        if key.startswith('auth/') and row is not None:origin.lease(key,row.lease)
        tx.compares.extend(origin.compares)
    pointer=rows[pointer_key]
    H.require(pointer is not None and S.HEADS_CURRENT.decode(pointer.value)['body_cid'] ==
        ids.cid(S.CONTROL_HEAD.encode(cut._head)),D.HEAD_BELOW_FLOOR)
    tx.compares.extend(T.Txn(r.services_partition).row('heads/current',pointer).compares)
    # Completion consumed the original T58 input too. Pin its exact source
    # and cursor through this effect, including a same-byte/MOD rewrite.
    for key in inputs:
        original=cut._rows.get(('ownership',home,key))
        row=rows[home_source.key(key)]
        H.require(type(original) is bytes and row is not None and row.value == original
            and row.mod_revision <= revisions['ownership',home],D.HEAD_BELOW_FLOOR)
        tx.compares.extend(T.Txn(home_source).row(key,row).compares)
    cut._participant_fences();cut._check_current()


def relay_cut(r,pid,deadline,*,cancel=None,expected_head=None):
    from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
    from mesh.runtime.committed_reads import CommittedReads
    from mesh.runtime.cpu_trunk_seed import same_cluster
    same_cluster(r)
    return CommittedReads(RelayReadKeeper(r),fetch=r.sink.required_get)._cut(binding=r.binding,
        participant_id=pid,incarnation=1,deadline=deadline,cancel=cancel,expected_head=expected_head)


def _retirement_budget(r,deadline,expiry):
    """Keep both incoming IO and the original signed retirement lifetime."""
    return _capacity_budget(r,deadline,expiry=expiry)


class CpuRetirementGuard:
    def __init__(self,r,signed,*,deadline):
        self.r,self.signed,self.deadline=r,signed,deadline
        self.request=verify_request(signed,r.ro)
        self.source_task = None

    def read_source(self, budget):
        """Read the donor's complete handoff and settled grants without making an effect."""
        r, b = self.r, self.request
        with (r.store.request_deadline(budget.deadline), r.store.request_cancellation(budget.cancel),
              cbor.decoding_scope(), ids.component_digest_scope()):
            with budget.locked(r._head_lock):
                accepted = r.current_head()
                H.require(accepted is not None, D.HEAD_STALE)
            cut = relay_cut(r, b['participant_id'], budget.deadline, cancel=budget.cancel,
                expected_head=accepted.head_cid)
            _, transfer = completion(cut, b['order'])
            H.require(transfer['attempt_id'] == b['attempt_id'] and transfer['state_digest'] == b['state_digest'],
                D.PAYLOAD_FORK)
            settled(cut, b['participant_id'])
            cut._check_current()
            budget.check()
            return cut, transfer

    def keys(self):return [request_key(self.request),*[key for subject in self.r.ro['cpu_execution']['subjects']
        for key in member_keys(subject['participant_id'],1)]]

    def conjoin(self,tx,reads,policy):
        r,b=self.r,self.request
        H.require(time.monotonic() < self.deadline and r.clock() < b['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
        H.require(policy['v'] == 2 and policy['run_status'] == 'TRAINING'
            and policy['run_object_cid'] == ids.cid(r.plan.run_object_env),D.REFUSED_POLICY)
        budget=_retirement_budget(r,self.deadline,b['original_deadline_unix_ms'])
        with r.store.request_deadline(budget.deadline):
            prepared, self.source_task = self.source_task, None
            if prepared is None:
                cut, x = self.read_source(budget)
            else:
                try:
                    cut, x = prepared.result(timeout=max(0, budget.deadline-time.monotonic()))
                    cut._check_current()
                except TimeoutError as exc:
                    if prepared.done():
                        prepared.result()
                    raise DynError(D.REFUSED_DEADLINE, 'retirement source read expired') from exc
                except DynError as exc:
                    if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                        raise
                    # The releases may have reached a successor. Repeat the
                    # original source verification at that floor in this allocation.
                    cut, x = self.read_source(budget)
            H.require(policy == cut.policy().value,D.REFUSED_POLICY)
            # The immutable handoff and grants above name one head. Only that
            # still-current cut can contribute comparisons to the retirement CAS.
            with budget.locked(r._head_lock):
                cut._check_current()
                current_order(r,tx,b['order'])
                live_member(tx,reads,b['participant_id'],1,now=r.clock())
                live_member(tx,reads,x['to_pid'],x['to_inc'],now=r.clock())
                key=request_key(b)
                H.require(reads.get(key) is None,D.PAYLOAD_FORK)
                # Release the ORIGINAL global reservations through the imported
                # original terminal slots before losing the donor session.
                for role,pid in (('donor',x['from_pid']),('target',x['to_pid'])):
                    k=S.rest('capacity-reservation',pid,role+'-'+x['attempt_id'])
                    row,_=r.store.get(r.members_partition.key(k))
                    H.require(row is not None and M.CAPACITY_RESERVATION.decode(row.value)['state'] == 'RELEASED',
                        D.RETRY_UNAVAILABLE,'original global handoff reservation remains live')
                    tx.compares.extend(T.Txn(r.members_partition).row(k,row).compares)
                pin(cut,r,tx,[('ownership',cut._home(0),k) for k in
                    ('own/0','xfer/0','head/0','ready/0/'+x['attempt_id'],
                     'receipt/manifest/0/'+x['attempt_id'],'receipt/ready/0/'+x['attempt_id'])]
                    + [('grants','0',k) for k in ('cpu-progress/'+b['participant_id']+'/1',
                        'grant-index/'+b['participant_id'],'grant-index/'+b['participant_id']+'/1')]
                    + [('ownership',cut._home(0),k) for pid in (x['from_pid'],x['to_pid'])
                        for k in ('auth/'+pid+'/1','fence/'+pid+'/1','src/member/'+pid,'source/member/'+pid)])
                # The complete grants source digest plus head pointer pins the
                # absence of outstanding original ranges, including new issues.
                grant_policy,_=r.store.get(S.Partition(r.ro['run_id'],'grants').key('policy'))
                tx.compares.extend(T.Txn(S.Partition(r.ro['run_id'],'grants')).row('policy',grant_policy).compares)
                cut._participant_fences();cut._check_current();budget.check()
                H.require(r.clock() < b['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
                tx.absent(key).put(key,self.signed)


def retire_ingress(ctx,request):
    H.require(type(request) is dict and set(request) == {'v','kind','request'} and request['v'] == 2
        and request['kind'] == 'cpu-drain-retire',D.REFUSED_BINDING)
    from mesh.runtime.backbone.dyn_handlers import publication as E
    service=E._service(ctx)
    r=getattr(ctx.context,'relay_runtime',None)
    H.require(r is not None and r.members_service is not None,D.RETRY_NOT_LEADER)
    guard=CpuRetirementGuard(r,request['request'],deadline=ctx.deadline)
    b=guard.request
    H.require((ctx.participant_id,ctx.incarnation,ctx.signer_key) ==
        (b['participant_id'],1,H.subject(r.ro,b['participant_id'])['node_pubkey']),D.REFUSED_AUTH)
    order=controls.ORDER.decode(b['order'])
    budget=_retirement_budget(r,ctx.deadline,b['original_deadline_unix_ms'])
    with (ids.component_digest_scope(), r.store.request_deadline(budget.deadline),
          r.store.request_cancellation(budget.cancel)):
        budget.check()
        from contextlib import ExitStack
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from types import SimpleNamespace
        from mesh.runtime.committed_reads import ReadBudget
        with ExitStack() as stack:
            if not r._head_lock._is_owned():
                # The two original capacity mutations remain in order. Read
                # the independent retirement source while those effects settle.
                # Only the guarded members transaction may consume that read.
                worker = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='retirement-source'))
                stop = Event()
                stack.callback(stop.set)
                cancel = SimpleNamespace(is_set=lambda: stop.is_set() or budget.cancel.is_set())
                def read_during_release():
                    # DynPublication.Ack already runs in the fair urgent queue.
                    # Its thread-local turn must follow this signed source read.
                    with r._head_lock.priority():
                        return guard.read_source(ReadBudget(budget.deadline, cancel))
                guard.source_task = worker.submit(read_during_release)
            release=release_capacity(r,r.members_service.members,b['order'],deadline=budget.deadline)
            if not release.ok:return release
            return r.members_service.members.retire(b['participant_id'],1,order['order_seq'],
                self_request=dict(participant_id=b['participant_id'],incarnation=1,signed_request=request['request']),
                cpu_guard=guard)


def verify_physical_handoff(cut, transfer, physical):
    H.require(physical['state_digest'] == transfer['state_digest'], D.REFUSED_DIGEST)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(
        cut._rows['ownership', '0', 'safe-point/0'])['body'])
    H.require(physical['rank_digests'] == point['rank_digests'], D.REFUSED_DIGEST)


def verify_proof(signed,cut,*,physical=None):
    """Donor revalidates the real target's certificate against a live cut."""
    b=PROOF.decode(envelope.open_envelope(signed)['body'])
    run=cut._run
    H.require(S.binding_of(b) == cut.binding and (b['observer_pid'],b['observer_inc']) ==
        (cut.participant_id,cut.incarnation) and b['observer_pid'] != b['participant_id'],D.REFUSED_AUTH)
    PROOF.decode(envelope.verify('cpu-departure-proof',signed,H.subject(run,b['observer_pid'])['node_pubkey']).body_bytes)
    request=verify_request(b['request'],run)
    H.require((b['participant_id'],b['incarnation']) == (request['participant_id'],request['incarnation'])
        and b['observed_unix_ms'] < b['original_deadline_unix_ms'] == request['original_deadline_unix_ms']
        and time.time_ns()//1_000_000 < b['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    observation,x=completion(cut,request['order'])
    if physical is not None:
        # The installed adopter closes its physical measurement on this
        # same cut, including the complete original retirement transaction.
        verify_physical_handoff(cut, x, physical)
        H.require(not retirement_pending(cut, request, signed_request=b['request']), D.RETRY_UNAVAILABLE)
    H.require((x['to_pid'],x['to_inc'],x['attempt_id'],x['state_digest']) ==
        (b['observer_pid'],b['observer_inc'],request['attempt_id'],request['state_digest']),D.REFUSED_ATTEMPT)
    H.require(verify_departure(cut,observation) == b['revoke_id'],D.REFUSED_AUTH)
    payload=dict(participant_id=request['participant_id'],incarnation=1,signed_request=b['request'])
    revoke=cut.record('members','revoke/'+b['revoke_id'],M.SUPERSESSION_RECORD).value
    H.require(revoke['request_hash'] == M.digest(payload),D.PAYLOAD_FORK)
    receipt=cut.record('members','op/'+T.q_key('fence',b['revoke_id']),S.OPERATION_RECEIPT).value
    H.require(receipt['q'] == T.q_key('fence',b['revoke_id']) and receipt['payload_hash'] == M.digest(payload)
        and receipt['result'] == 'OK' and S.binding_of(receipt) == cut.binding
        and request_key(request) in receipt['affected_keys']
        and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
            ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
    cut._source('members','0')
    H.require(cut._rows.get(('members','0',request_key(request))) == b['request'],D.PAYLOAD_FORK)
    cut._participant_fences();cut._check_current()
    # The receipt, terminal projections and final live fences spend the
    # same signed retirement lifetime as the first certificate check.
    H.require(time.time_ns()//1_000_000 < b['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    return b


def retirement_pending(cut,request,*,signed_request):
    """T03 is visible before its four projections and original T06 finish.

    This is a scheduling result only. COMPLETE must still pass the full
    verify_departure consumer before the target signs any proof. A different
    revocation or original request is a refusal, never a reason to wait.
    """
    pid,inc=request['participant_id'],request['incarnation']
    fence=cut.record('members',S.rest('fence',pid,inc),M.FENCE_RECORD).value
    revoke=cut.record('members','revoke/'+fence['revoke_id'],M.SUPERSESSION_RECORD).value
    payload=dict(participant_id=pid,incarnation=inc,signed_request=signed_request)
    H.require((fence['participant_id'],fence['incarnation'],fence['reason']) == (pid,inc,'retire')
        and (revoke['revoke_id'],revoke['participant_id'],revoke['old_inc']) == (fence['revoke_id'],pid,inc)
        and revoke['request_hash'] == M.digest(payload),D.PAYLOAD_FORK)
    H.require(revoke['stage'] in ('RETIRING','COMPLETE') and 'new_inc' not in revoke,D.REFUSED_STATE)
    cut._participant_fences();cut._check_current()
    return revoke['stage'] == 'RETIRING'


def proof_ingress(ctx,request):
    H.require(type(request) is dict and set(request) == {'v','kind','proof'} and request['v'] == 2
        and request['kind'] == 'cpu-drain-proof',D.REFUSED_BINDING)
    r=getattr(ctx.context,'relay_runtime',None)
    H.require(r is not None and r.members_service is not None,D.RETRY_NOT_LEADER)
    signed=request['proof']
    body=PROOF.decode(envelope.open_envelope(signed)['body'])
    H.require((body['observer_pid'],body['observer_inc']) == (ctx.participant_id,ctx.incarnation),D.REFUSED_AUTH)
    original=verify_request(body['request'],r.ro)
    key=proof_key(original)
    budget=_retirement_budget(r,ctx.deadline,original['original_deadline_unix_ms'])
    def build(tx,reads,policy):
        H.require(time.monotonic() < ctx.deadline,D.REFUSED_DEADLINE)
        with r.store.request_deadline(budget.deadline):
            with budget.locked(r._head_lock):
                accepted = r.current_head()
                H.require(accepted is not None, D.HEAD_STALE)
            cut = relay_cut(r, ctx.participant_id, budget.deadline, cancel=budget.cancel,
                expected_head=accepted.head_cid)
            H.require(policy == cut.policy().value,D.REFUSED_POLICY)
            # Handoff, receipts and fence evidence belong to this immutable
            # cut. A publisher can advance during verification. Reacquire
            # the exact current cut before pinning the members effect.
            verify_proof(signed,cut)
            with budget.locked(r._head_lock):
                cut._check_current()
                current_order(r,tx,original['order'])
                live_member(tx,reads,ctx.participant_id,ctx.incarnation,now=r.clock())
                pin(cut,r,tx,[('members','0',request_key(original)),
                    ('members','0','revoke/'+body['revoke_id']),
                    *[(s['domain'],s['partition'],S.rest('fence',body['participant_id'],body['incarnation']))
                        for s in cut._sources if s['domain'] != 'relays']])
                cut._participant_fences();cut._check_current();budget.check()
                H.require(r.clock() < original['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
                tx.absent(key).put(key,signed)
    with r.store.request_deadline(budget.deadline),r.store.request_cancellation(budget.cancel):
        budget.check()
        return r.members_service.members.effect(T.q_key('cpu-departure-proof',body['participant_id'],
            controls.ORDER.decode(original['order'])['order_id']),dict(signed=signed),
            [key,*member_keys(ctx.participant_id,ctx.incarnation)],build,pid=ctx.participant_id)


def project_terminals(r,guard):
    """Original T58 imports of I's terminal slots into global members."""
    from mesh.control.heads import CommittedCopies
    if 'cpu_ownership' not in r.ro:return
    target=next(s['participant_id'] for s in r.ro['cpu_execution']['subjects']
        if s['participant_id'] != r.ro['cpu_ownership']['initial_holder'])
    deadline=time.monotonic()+r.ro['limits']['rpc_query_deadline_ms']/1000
    budget=_capacity_budget(r,deadline)
    with r.store.request_deadline(budget.deadline),r.store.request_cancellation(budget.cancel):
        with budget.locked(r._head_lock):
            accepted = r.current_head()
            H.require(accepted is not None, D.HEAD_STALE)
        cut = relay_cut(r, target, budget.deadline, cancel=budget.cancel,
            expected_head=accepted.head_cid)
        xraw=cut._rows.get(('ownership','0','xfer/0'))
        if xraw is None:return
        x=S.ownership_schema('xfer',r.ro).decode(xraw)
        if x['kind'] != 'handoff' or x['status'] != 'DONE' or x['attempt_active']:return
        orders=cbor.decode(cut.blob(cut.policy().value['orders_cid']))
        exact=[controls.ORDER.encode(o) for o in orders if o['participant_id'] == x['from_pid'] and o['action'] == 'drain']
        if not exact:return
        # DONE, READY and both receipt sets are checked against this cut.
        # T43 may publish while those bytes are reconstructed.
        _,x=completion(cut,exact[0])
        with budget.locked(r._head_lock):
            cut._participant_fences()
            cut._check_current()
            src=cut._source('ownership','0')
            source=dict(domain='ownership',partition='0',lineage_id=r.ro['lineage_id'],generation=1,
                revision=src['revision'],decision_digest=src['digest'],dependencies=cut._bundle['dependency_vector_cid'])
            for role,pid in (('donor',x['from_pid']),('target',x['to_pid'])):
                key='terminal-slot/'+role+'-'+x['attempt_id']
                raw=cut.record('ownership',key,M.TERMINAL_SLOT).raw
                terminal=M.TERMINAL_SLOT.decode(raw)
                H.require((terminal['participant_id'],terminal['incarnation'],terminal['workflow_id'],
                    terminal['attempt_id'],terminal['state']) == (pid,1,x['attempt_id'],x['attempt_id'],'RELEASED')
                    and terminal['decision_digest'] == M.digest({k:v for k,v in terminal.items() if k != 'decision_digest'}),D.REFUSED_RECEIPT)
                current,_=r.store.get(r.members_partition.key(key))
                if current is not None:
                    H.require(current.value == raw,D.PAYLOAD_FORK);continue
                def verify(payload):
                    cut._check_current()
                    return payload['key'] == key and payload['value'] == raw and payload['source'] == source
                copies=CommittedCopies(r.store,r.members_partition,r.binding,r.ro,leader=guard,verify_source=verify,
                    read_blob=cut.blob,supported_run_versions=(2,))
                def validate(reads,tx,value,origin):
                    H.require(value == raw and origin == source,D.REFUSED_BINDING)
                    pin(cut,r,tx,[('ownership','0',key),('ownership','0','xfer/0'),('ownership','0','own/0')])
                result=copies._import(key,raw,source,[],validate,immutable=True)
                H.require(result.ok,result.status,result.detail)


def _capacity_budget(r,deadline,*,expiry=None):
    """Keep incoming IO and both original CPU lifetimes through final CAS."""
    from types import SimpleNamespace
    from mesh.runtime.committed_reads import ReadBudget
    started,now=time.monotonic(),r.clock()
    for subject in r.ro['cpu_execution']['subjects']:
        measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
            subject['measurement'],subject['node_pubkey']).body_bytes)
        H.require(S.binding_of(measurement) == S.binding_of(r.ro)
            and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
                (subject['participant_id'],1,r.ro['execution_profile']),D.REFUSED_BINDING)
        H.require(measurement['not_before_unix_ms'] <= now < measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
        expiry=measurement['expiry_unix_ms'] if expiry is None else min(expiry,measurement['expiry_unix_ms'])
    H.require(expiry is not None,D.REFUSED_AUTH)
    # Narrow only IO: the original completed-I, order, policy, member,
    # receipt, source and fence consumers still execute. The OUTER scope
    # owns this bound after their builders return, through store dispatch.
    deadline=min(deadline,started+max(0,expiry-now)/1000)
    local=getattr(r.store,'_local',None)
    inherited=getattr(local,'deadline',None)
    if inherited is not None:deadline=min(deadline,inherited)
    cancelled=getattr(local,'cancelled',None)
    cancel=SimpleNamespace(is_set=lambda:r._stop.is_set()
        or cancelled is not None and cancelled.is_set())
    return ReadBudget(deadline,cancel)


class CpuCapacityReleaseGuard:
    def __init__(self,r,raw,*,deadline,expected_head=None,terminal_key=None):
        self.r,self.order,self.deadline=r,raw,deadline
        self.expected_head=expected_head
        self.terminal_key=terminal_key
    def keys(self):
        keys = [key for subject in self.r.ro['cpu_execution']['subjects']
                for key in member_keys(subject['participant_id'],1)]
        if self.terminal_key is not None:
            keys.append('source/'+self.terminal_key)
        return keys
    def conjoin(self,tx,reads,policy):
        r=self.r
        H.require(time.monotonic() < self.deadline,D.REFUSED_DEADLINE)
        budget=_capacity_budget(r,self.deadline)
        with r.store.request_deadline(budget.deadline):
            with budget.locked(r._head_lock):
                accepted=r.current_head()
                H.require(accepted is not None,D.HEAD_STALE)
                H.require(self.expected_head is None or accepted.head_cid == self.expected_head,D.HEAD_BELOW_FLOOR)
            cut=relay_cut(r,controls.ORDER.decode(self.order)['participant_id'],budget.deadline,
                cancel=budget.cancel,expected_head=accepted.head_cid)
            H.require(policy == cut.policy().value,D.REFUSED_POLICY)
            _,x=completion(cut,self.order)
            with budget.locked(r._head_lock):
                cut._check_current()
                current_order(r,tx,self.order)
                if self.terminal_key is not None:
                    key = self.terminal_key
                    terminal, cursor = reads.get(key), reads.get('source/'+key)
                    H.require(terminal is not None and cursor is not None
                        and terminal.mod_revision == cursor.mod_revision
                        and terminal.value == cut.record('ownership',key,M.TERMINAL_SLOT).raw,
                        D.REFUSED_RECEIPT, 'terminal release lacks its original T58 import')
                    source = M.PROJECTION_CURSOR.decode(cursor.value)
                    H.require(source['source_lineage'] == cut.binding['lineage_id']
                        and source['source_partition'] == cut._home(0)
                        and source['source_generation'] == source['floor_generation'] == 1
                        and 0 < source['source_revision'] <= cut._source('ownership',cut._home(0))['revision'],
                        D.REFUSED_RECEIPT)
                    tx.row(key,terminal).row('source/'+key,cursor)
                for pid in (x['from_pid'],x['to_pid']):live_member(tx,reads,pid,1,now=r.clock())
                pin(cut,r,tx,[('ownership','0',k) for k in ('xfer/0','own/0',
                    'terminal-slot/donor-'+x['attempt_id'],'terminal-slot/target-'+x['attempt_id'])])


def terminal_release_matches(reservation, terminal):
    """Match the global T11.R release to the exact destination acknowledgement."""
    return (reservation['state'] == 'RELEASED'
        and reservation.get('terminal_ack_digest') == terminal['decision_digest']
        and all(reservation[k] == terminal[k] for k in
                ('participant_id','incarnation','reservation_id','workflow_id')))


def release_imported_capacity(r, members):
    """Run the elected members T-11.R writer after both T-58 imports."""
    end = time.monotonic() + r.ro['limits']['rpc_query_deadline_ms']/1000
    partition = r.members_partition
    with r.store.request_deadline(end):
        # Watches only schedule the existing quorum writer. A fresh election
        # also scans existing slots and resumes a partially completed release.
        slots = {row.key for row in r._hint_rows(partition, 'terminal-slot/')}
        if not slots:
            return
        reserved = r._hint_rows(partition, 'capacity-reservation/')
        for row in reserved:
            value = M.CAPACITY_RESERVATION.decode(row.value)
            if value['state'] != 'RESERVED':
                continue
            attempt = value['workflow_id']
            if all(partition.key('terminal-slot/'+role+'-'+attempt) in slots for role in ('donor','target')):
                donor = r.ro['cpu_ownership']['initial_holder']
                order, _ = r.store.get(r.services_partition.key('order/'+donor))
                H.require(order is not None, D.RETRY_UNAVAILABLE)
                with r._head_lock.priority(), cbor.decoding_scope():
                    outcome = release_capacity(r, members, order.value, deadline=end)
                H.require(outcome.ok, outcome.status, outcome.detail)
                return


def release_capacity(r,members,raw,*,deadline):
    budget=_capacity_budget(r,deadline)
    with (ids.component_digest_scope(), r.store.request_deadline(budget.deadline),
          r.store.request_cancellation(budget.cancel)):
        with budget.locked(r._head_lock):
            accepted=r.current_head()
            H.require(accepted is not None,D.HEAD_STALE)
        cut=relay_cut(r,controls.ORDER.decode(raw)['participant_id'],budget.deadline,
            cancel=budget.cancel,expected_head=accepted.head_cid)
        _,x=completion(cut,raw)
        # Both reservation effects must pin the same cut used to select them.
        for role,pid in (('donor',x['from_pid']),('target',x['to_pid'])):
            rid=role+'-'+x['attempt_id']
            original=cut.record('ownership','terminal-slot/'+rid,M.TERMINAL_SLOT).value
            tk='terminal-slot/'+rid
            imported,_=r.store.get(r.members_partition.key(tk))
            H.require(imported is not None and imported.value == M.TERMINAL_SLOT.encode(original),D.RETRY_UNAVAILABLE,
                'original T58 terminal-slot import not yet committed')
            rk=S.rest('capacity-reservation',pid,rid)
            old,_=r.store.get(r.members_partition.key(rk))
            H.require(old is not None,D.REFUSED_CAPACITY)
            value=M.CAPACITY_RESERVATION.decode(old.value)
            if value['state'] == 'RELEASED':continue
            value=dict(value,state='RELEASED',term=value['term']+1,terminal_ack_digest=original['decision_digest'])
            guard=CpuCapacityReleaseGuard(r,raw,deadline=budget.deadline,expected_head=cut.head_cid,terminal_key=tk)
            out=members.capacity(value,release=True,verify=lambda v,p:v == value and p['cpu_ownership'] == r.ro['cpu_ownership'],
                cpu_guard=guard)
            if not out.ok:return out
        cut._check_current()
    return T.Outcome(D.OK)
