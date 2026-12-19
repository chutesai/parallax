"""Real rank producer of original node-signed, replayed CPU FAA packet copies.

Every mutation retains its signed request/recipient/deadline in the ordinary
owner transport journal. A source import is observed through the accepted cut;
no local file or successful upload claims N admission or canonical installation.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import logging
import time
import logging
import threading
from contextlib import contextmanager,nullcontext,closing
from contextvars import ContextVar

from mesh.control import schema as S
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_lifecycle as L,cpu_faa_work as W,cpu_faa_packets as F
from mesh.runtime.cpu_faa_import import work_key,cert_key,receipt_key,cursor_matches
from mesh.runtime.fleet_cpu_bootstrap import InitialPublication
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D

_training_abort=ContextVar('cpu_training_abort',default=None)


@contextmanager
def training_abort_scope(check):
    """Stop sibling read retries; retain every mutation's original journal."""
    token=_training_abort.set(check)
    try:yield
    finally:_training_abort.reset(token)


def check_training_abort():
    check = _training_abort.get()
    if check is not None:
        check()


def supervisor_source(fleet,op,body,*,deadline,cancel):
    require(type(body) is dict,D.REFUSED_BINDING)
    many=op=='CpuFaaWorkContext' and set(body)=={'names'}
    paired=set(body)=={'name','opening'}
    if paired:require(body['opening'] is True,D.REFUSED_BINDING)
    require((many and type(body['names']) is list and body['names']==list(W.KERNELS))
        or (not many and set(body)==({'name','opening'} if paired else {'name'})
            and body['name'] in W.KERNELS),D.REFUSED_BINDING)
    run=fleet.learner.run_object
    L.work_policy(run)
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    require(cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_STATE)
    # A new packet initializer obtains BOTH its complete original TRAINING
    # snapshot and pure work selector from this exact current source/budget.
    # This proof is never retained as permission for later targets or sends.
    opening=(fleet._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut)
        if paired else None)
    pid,inc=fleet.learner.pid,fleet.learner.inc
    try:batch=cut.record('services',key_for(pid,inc),S.CPU_WORK_BATCH)
    except DynError as exc:
        if exc.status != D.REFUSED_STATE:raise
        cut._participant_fences();cut._check_current()
        result=dict(available=False,source_head_cid=cut.head_cid)
        if paired:result['opening']=opening
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
        fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
        return result
    from mesh.control import members as M
    cursor=cut.record('services','source/'+key_for(pid,inc),M.PROJECTION_CURSOR)
    cursor_matches(cursor.value,batch.value,run)
    require((batch.value['participant_id'],batch.value['incarnation']) == (pid,inc),D.REFUSED_BINDING)
    names=body['names'] if many else [body['name']]
    identities={name:W.work_identity(run,name,pid,batch.value['work_cids']) for name in names}
    member=cut.current_participant(pid).value
    session=cut.session(pid,inc).value
    require((member['incarnation'],member['status'],member['node_pubkey']) ==
        (inc,'live',fleet.learner.identity.node_pubkey)
        and int(session['lease_id']) > 0 and time.time_ns()//1_000_000 < session['fresh_until'],D.REFUSED_AUTH)
    result=dict(available=True,source_head_cid=cut.head_cid)
    if op == 'CpuFaaWorkContext':
        relays=cut.relay_set()
        contexts={name:dict(available=True,work_id=identities[name],source_head_cid=cut.head_cid,relays=relays)
            for name in names}
        if many:result.update(work_ids=identities,relays=relays)
        else:result=contexts[body['name']]
    else:
        require(op == 'CpuFaaWorkImported',D.REFUSED_BINDING)
        wid=identities[body['name']]
        result['work_id']=wid
        key='productive-work/'+wid.hex()
        try:row=cut.record('services',key,S.PRODUCTIVE_WORK_EVIDENCE_V2)
        except DynError as exc:
            if exc.status != D.REFUSED_STATE:raise
            result['available']=False
        else:
            work=row.value
            cert=cut.record('services',cert_key(work),S.CPU_FAA_WORK_CERT)
            _,original,_=F.verify_certificate(cert.raw,run=run)
            require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(original) == row.raw
                and work['assignment_cid'] == ids.cid(batch.raw),D.REFUSED_RECEIPT)
            from mesh.runtime.cpu_faa_closure import work_source
            work_source(row.raw,run=run,rows=cbor.decode(cut.blob(cut._bundle['snapshot_cid'])))
            from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
            receipts=cut.record('services',receipt_key(work),RECEIPT_SET)
            require(F.receipt_set(run,cert.value['work'],cert.value['metadata'],receipts.value['receipt_bytes']) == receipts.raw,
                D.REFUSED_RECEIPT)
            require(time.time_ns()//1_000_000 < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
            result.update(available=True,work=row.raw,certificate=cert.raw,receipts=receipts.raw)
    if paired:result['opening']=opening
    cut._participant_fences();cut._check_current()
    require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    if not result['available']:
        # This immutable cut cannot acquire its missing work. Ask the ONE
        # original poller for new input; the next query repeats every check.
        fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
    return result


def training_observation(fleet,run):
    """A new protocol query is bounded by the unchanged signed CPU lifetime."""
    from mesh.runtime.fleet_cpu_window import preparation_lifetime
    observed=training_read(fleet,run,'OpeningObserve',{})
    require(observed['run_status'] == 'TRAINING' and observed['proof'],D.REFUSED_STATE)
    return observed


def training_source(fleet,run,op,body,*,until_unix_ms=None):
    """Full original opening and pure selector under one fresh cut/budget."""
    bound={} if until_unix_ms is None else dict(until_unix_ms=until_unix_ms)
    result=training_read(fleet,run,op,dict(body,opening=True),**bound)
    require(type(result) is dict and ids.is_cid(result.get('source_head_cid')),D.REFUSED_BINDING)
    phase=result.get('opening')
    require(type(phase) is dict and phase.get('run_status')=='TRAINING' and phase.get('proof')
        and phase.get('source_head_cid')==result['source_head_cid'],D.REFUSED_STATE)
    return {key:value for key,value in result.items() if key!='opening'}


def before_third_step(fleet,run):
    """Align the last real optimizer boundaries from fresh original G2 cuts.

    Waiting creates no work, progress, signature or operation deadline. A
    stopped subject cannot supply its missing committed G2. Every new query
    repeats the complete opening/source/member/lease/fence checks.
    """
    while True:
        result=training_source(fleet,run,'CpuCohortStep',dict(v=1,before_step=3))
        require(set(result)=={'available','before_step','source_head_cid'}
            and type(result['available']) is bool and result['before_step']==3,D.REFUSED_BINDING)
        if result['available']:return
        time.sleep(.05)


def checked_preflight_head(fleet,run,raw):
    """Authenticate the head naming a completed physical preflight."""
    head=S.CONTROL_HEAD.decode(envelope.verify('control-head',raw,fleet.client.control_key).body_bytes)
    require(S.binding_of(head)==S.binding_of(run),D.WRONG_RUN)
    return head


def training_contexts(fleet,run):
    """One pure selector read for the two kernels, never mutation authority.

    Both identities derive from the SAME fully checked batch/current cut.
    Every initializer, node signer and transport still obtains its original
    independent live phase/source/native checks before creating any window.
    """
    while True:
        training_observation(fleet,run)
        result=training_read(fleet,run,'CpuFaaWorkContext',dict(names=list(W.KERNELS)))
        if result['available']:
            require(set(result)=={'available','source_head_cid','work_ids','relays'}
                and result['available'] is True and ids.is_cid(result['source_head_cid'])
                and set(result['work_ids'])==set(W.KERNELS)
                and all(type(wid) is bytes and len(wid)==32 for wid in result['work_ids'].values()),D.REFUSED_BINDING)
            # Keep RelaySet at its original wire depth/size. Per-kernel
            # selector views are local immutable-data projections only.
            return {name:dict(available=True,work_id=wid,source_head_cid=result['source_head_cid'],relays=result['relays'])
                for name,wid in result['work_ids'].items()}
        _await_context_head(fleet,run,result['source_head_cid'])


def packet_context(fleet,run,name):
    """One fresh full phase/source read at this kernel's capture boundary."""
    while True:
        result=training_read(fleet,run,'CpuFaaWorkContext',dict(name=name,opening=True))
        require(type(result) is dict and ids.is_cid(result.get('source_head_cid'))
            and type(result.get('available')) is bool,D.REFUSED_BINDING)
        phase=result.get('opening')
        require(type(phase) is dict and phase.get('run_status')=='TRAINING' and phase.get('proof')
            and phase.get('source_head_cid')==result['source_head_cid'],D.REFUSED_STATE)
        if result['available']:
            require(set(result)=={'available','source_head_cid','work_id','relays','opening'}
                and type(result['work_id']) is bytes and len(result['work_id'])==32,D.REFUSED_BINDING)
            return dict({key:value for key,value in result.items() if key!='opening'},
                source_head=phase['source_head'])
        require(set(result)=={'available','source_head_cid','opening'},D.REFUSED_BINDING)
        _await_context_head(fleet,run,result['source_head_cid'])


def _await_context_head(fleet,run,baseline,*,until_unix_ms=None):
    """Schedule a new absence query only after its immutable source changes.

    An absent batch cannot appear in the same accepted snapshot. No positive
    phase/lease/native result is reused here; the next query repeats ALL full
    validations. OwnerHead still checks its actual current adopted floor.
    """
    while True:
        bound={} if until_unix_ms is None else dict(until_unix_ms=until_unix_ms)
        observed=training_read(fleet,run,'OwnerHead',dict(after=baseline),**bound)
        require(type(observed) is dict and set(observed)=={'head'},D.REFUSED_BINDING)
        head=S.CONTROL_HEAD.decode(envelope.verify('control-head',observed['head'],
            fleet.client.control_key).body_bytes)
        require(S.binding_of(head)==S.binding_of(run),D.WRONG_RUN)
        if ids.cid(observed['head'])!=baseline:return observed['head']
        time.sleep(.05)


def training_read(fleet,run,op,body,*,until_unix_ms=None):
    """Fresh source reads within the unchanged original signed CPU lifetime.

    No prepared mutation enters this loop or receives another budget.
    """
    from mesh.runtime.fleet_cpu_window import preparation_lifetime
    from mesh.runtime.join_provider import READ_TRANSIENTS
    end=preparation_lifetime(fleet,run)
    if until_unix_ms is not None:
        require(type(until_unix_ms) is int and until_unix_ms>0,D.REFUSED_BINDING)
        end=min(end,until_unix_ms)
    while True:
        check_training_abort()
        remaining=(end-time.time_ns()//1_000_000)/1000
        require(remaining > 0,D.REFUSED_DEADLINE)
        deadline=time.monotonic()+min(remaining,run['limits']['rpc_query_deadline_ms']/1000)
        try:return fleet.client.request(op,body,deadline=deadline)
        except DynError as exc:
            if fleet.client.endpoint.cancel.is_set() or exc.status not in (*READ_TRANSIENTS,D.REFUSED_DEADLINE):raise
            require(time.time_ns()//1_000_000 < end,D.REFUSED_DEADLINE)
            time.sleep(.05)


def training_target(fleet,run,peer):
    """Finish source IO at a fresh signed head, before a NEW send budget."""
    from mesh.runtime.fleet_cpu_window import await_training_head
    await_training_head(fleet,run)
    return current_training_target(fleet,run,peer)


def current_training_target(fleet,run,peer):
    """Full paired current native/source proof, after the frame's pacing wait."""
    result=training_read(fleet,run,'OwnerRelays',dict(peer_id=peer,opening=True))
    require(set(result) == {'relay','source_head_cid','opening'}
        and result['relay']['peer_id'] == peer and ids.is_cid(result['source_head_cid']),D.NOT_IN_RELAY_SET)
    require(result['opening']['run_status'] == 'TRAINING' and result['opening']['proof'],D.REFUSED_STATE)
    return {key:value for key,value in result.items() if key != 'opening'}


class FaaPacketPublication(InitialPublication):
    def __init__(self,fleet,owner,path,name,*,receipted=False):
        self.fleet,self.owner,self.run,self.name=fleet,owner,owner.backend.run,name
        self.receipted=receipted
        self.path=Path(path)
        L.work_policy(self.run)
        require(name in W.KERNELS,D.REFUSED_BINDING)
        self.journal=OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial (id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            old=self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value=None if old is None else cbor.decode(old[0])
            if self.value is not None:
                require(self.value['run'] == S.RUN_OBJECTS.encode(self.run) and self.value['name'] == name,D.PAYLOAD_FORK)
        except BaseException:self.journal.close();raise

    def initialize(self,observation):
        if self.value is not None:return
        if observation is None:observation=packet_context(self.fleet,self.run,self.name)
        else:training_observation(self.fleet,self.run)
        capture_head=observation.get('source_head',b'')
        if capture_head:
            reference=S.CONTROL_HEAD.decode(envelope.verify('control-head',capture_head,
                self.fleet.client.control_key).body_bytes)
            require(S.binding_of(reference)==S.binding_of(self.run),D.WRONG_RUN)
            require(ids.cid(capture_head)==observation['source_head_cid'],D.REFUSED_DIGEST)
        require(self.owner.backend.steps == 3 and len(self.owner.backend.faa_capture.rows) == 3,D.REFUSED_STATE)
        peers=[r['peer_id'] for r in observation['relays']['entries']]
        require(2 <= len(peers) <= 7 and len(set(peers)) == len(peers),D.REFUSED_RECEIPT)
        pid=self.fleet.client.context['participant_id']
        node_id=sorted(s['participant_id'] for s in self.run['cpu_execution']['subjects']).index(pid)
        with self.owner.backend._lock:
            body=dict(name=self.name,packet=self.owner.backend.faa_capture.packet(self.name,node_id=node_id,
                packet_id=observation['work_id'].hex()),capture_digest=ids.sha256(self.owner.backend.faa_capture.snapshot()))
        self.value=dict(run=S.RUN_OBJECTS.encode(self.run),name=self.name,peers=peers,body=body,bundle={},
            capture_head=capture_head,
            signed_deadline=cbor.f64be(time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000),
            index=0,receipts=[],pending=b'',deadline=b'',reply=b'')
        if self.receipted:self.value['copy_layout']='physical-receipted-packet-fanout-v1'
        self.save()

    def _action(self):
        v=self.value
        if not v['bundle']:
            from mesh.runtime.fleet_cpu_faa import original_read
            v['bundle']=original_read(self.fleet,'CpuFaaWorkPrepare',v['body'],
                deadline=cbor.from_f64be(v['signed_deadline']))
            cert=F.certificate(v['bundle']['work'],v['bundle']['metadata'])
            _,work,_=F.verify_certificate(cert,run=self.run)
            require(v['bundle']['packet'] == v['body']['packet'] and work['name'] == self.name,D.REFUSED_DIGEST)
            self.save()
        return self._packet_action(v['index'])

    def _packet_action(self,i):
        v=self.value
        n=len(v['peers'])
        bundle=v['bundle']
        common=dict(work=bundle['work'],metadata=bundle['metadata'])
        if v.get('copy_layout')=='physical-receipted-packet-fanout-v1':
            if i<n:return 'upload',dict(v=3,kind='cpu-faa-work-copy',payload=bundle['packet'],**common),v['peers'][i]
            if i<2*n:return 'import',dict(kind='cpu-faa-work-import',receipts=v['receipts'],**common),v['peers'][i-n]
            return None
        if i < n:return 'upload',dict(kind='cpu-faa-work',payload=bundle['packet'],**common),v['peers'][i]
        if i < n+2:return 'ack',dict(kind='cpu-faa-packet',**common),v['peers'][i-n]
        if i < 2*n+2:
            return 'import',dict(kind='cpu-faa-work-import',receipts=v['receipts'],**common),v['peers'][i-n-2]
        return None

    def _publish_group(self,start,stop,executor,phases=None):
        actions=[self._packet_action(index) for index in range(start,stop)]
        kind,body,_=actions[0]
        require(all(action[:2] == (kind,body) for action in actions),D.PAYLOAD_FORK)
        path=self.path.with_name(self.path.stem+'-group-'+str(stop)+'.sqlite')
        group=_FaaPacketGroup(self.fleet,self.owner,path,self.name,
            kind,body,[action[2] for action in actions])
        try:return group.publish(executor,phases=phases,
            baseline_head=self.value.get('capture_head') if start==0 else None)
        finally:group.close()

    def publish(self,observation,*,executor=None,phases=None):
        self.initialize(observation)
        v=self.value
        if v['pending'] or v['deadline'] or v['reply']:
            # A pre-fanout journal may contain a possibly sent action. Keep
            # its exact original sequential recovery, including its budget.
            return InitialPublication.publish(self,observation)
        self._action()  # Prepare/verify the ONE original signed packet.
        if executor is None:
            with ThreadPoolExecutor(max_workers=4,thread_name_prefix='faa-packet-copy') as pool:
                return self.publish(observation,executor=pool,phases=phases)
        if phases is not None:
            # Finish both original signed packet preparations before native
            # preflight traffic can occupy adoption or the observation queue.
            # No certificate, deadline or target proof is supplied by this
            # barrier; all six initial and fresh physical proofs follow it.
            phases.prepared(self.name)
        n=len(v['peers'])
        receipted=v.get('copy_layout')=='physical-receipted-packet-fanout-v1'
        stages=(('upload',n),('import',2*n)) if receipted else zip(('upload','ack','import'),(n,n+2,2*n+2))
        for kind,stop in stages:
            if v['index'] >= stop:
                if phases is not None:
                    # This phase already completed under its old identity.
                    # It never enters NEW target preparation or a new budget.
                    phases.ready(self.name,kind,pending=True)
                    phases.begin(self.name,kind)
                    phases.delivered(self.name,kind)
                continue
            receipts=self._publish_group(v['index'],stop,executor,phases)
            # Copies precede BOTH original ACKs; both ACKs precede ANY
            # import. The parent advances only after every durable child has
            # consumed and retired its real successful reply.
            if receipted and kind=='upload':
                require(len(receipts)==n>=2,D.REFUSED_RECEIPT)
                v['receipts'].extend(receipts[:2])
            else:v['receipts'].extend(receipts)
            v['index']=stop
            self.save()

    def prepare_action(self):
        # A physical group sends ONE original signed frame to its replicas.
        # Pace that new frame once, before all target proofs and any signed
        # deadline. Separate per-peer waits flood the observation queue and
        # can cost multiple head intervals before a single frame is ready.
        from mesh.runtime.fleet_cpu_window import await_training_head
        await_training_head(self.fleet,self.run)

    def preparation_target(self,peer):
        return training_target(self.fleet,self.run,peer)

    def observe_phase(self):
        return training_observation(self.fleet,self.run)

    def consume_reply(self,kind,body,reply):
        # The original mutation's result is retained by InitialPublication
        # before any new read. A failed query never causes a new mutation.
        self.observe_phase()


class _FaaPacketPhases:
    """Finish independent source IO before either NEW frame receives a budget."""
    def __init__(self,fleet,run,*,batch_targets=False,serial_windows=False,candidate_floor=None):
        self.fleet,self.condition=fleet,threading.Condition()
        self.batch_targets=batch_targets
        self.candidate_floor=candidate_floor
        self.serial_windows=serial_windows
        self._window_busy,self._window_kinds=False,set()
        self.target_rounds,self.target_counts={},{}
        self.run=run
        self.members,self.arrivals,self.deliveries={},{},{}
        self._first_failure=None
        self.pending,self.begun,self.proofs={},{},{}
        self.proof_counts={}
        self.pacing,self.pacing_counts={},{}
        self.preparations=set()
        self._context_lock,self._contexts=threading.Lock(),None
        self.expiry=min(S.CPU_EXECUTION_MEASUREMENT.decode(envelope.open_envelope(
            subject['measurement'])['body'])['expiry_unix_ms'] for subject in run['cpu_execution']['subjects'])

    def check_failure(self, detail='sibling FAA phase refused'):
        # Futures are joined in kernel order. The waiting sibling can report
        # first, so retain the originating operation and traceback as its cause.
        cause = self._first_failure
        if cause is not None:
            status = cause.status if isinstance(cause, DynError) else D.RETRY_UNAVAILABLE
            raise DynError(status, detail) from cause

    def _wait(self,predicate):
        while True:
            self.check_failure()
            require(not self.fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
            require(time.time_ns()//1_000_000<self.expiry,D.REFUSED_DEADLINE)
            if predicate():return
            self.condition.wait(.05)

    def work_context(self,name):
        # This value is pure work-selector data scoped to this joined node
        # operation, not cached phase/lease/native authorization. Existing
        # journals do not enter this path or receive a new identity/deadline.
        with self._context_lock:
            with self.condition:
                self.check_failure()
            if self._contexts is None:self._contexts=training_contexts(self.fleet,self.run)
            return self._contexts[name]

    def targets(self,name,kind,request):
        """Join only NEW siblings' source IO; retain both physical proof sets."""
        with self.condition:
            require(self.batch_targets and name in self.members,D.REFUSED_BINDING)
            generation=self.target_counts.get((kind,name),0)
            rounds=self.target_rounds.setdefault(kind,[])
            if len(rounds)==generation:rounds.append(dict(requests={},result=None))
            require(generation<len(rounds),D.PAYLOAD_FORK)
            slot=rounds[generation]
            require(name not in slot['requests'],D.PAYLOAD_FORK)
            slot['requests'][name]=request
            leader=len(slot['requests'])==2
            self.condition.notify_all()
        if leader:
            try:
                requests=slot['requests']
                require(set(requests)==set(W.KERNELS)
                    and len({r.get('exact',False) for r in requests.values()})==1
                    and len({r.get('preparation',False) for r in requests.values()})==1,D.REFUSED_BINDING)
                body=dict(peer_groups={n:r['peer_ids'] for n,r in requests.items()},opening=True)
                exact=request.get('exact',False)
                if exact:body['exact']=True
                if request.get('preparation'):body['preparation']=True
                final_ranges = request.get('final_range_ids')
                expected = {'peer_groups','source_head_cid','opening'}
                require(all(r.get('final_range_ids') == final_ranges for r in requests.values()), D.REFUSED_BINDING)
                if final_ranges is not None:
                    require(exact, D.REFUSED_BINDING)
                    body['final_range_ids'] = list(final_ranges)
                    expected.add('work_available')
                with training_abort_scope(lambda:self.check_failure('sibling target preparation refused')):
                    while True:
                        result=training_read(self.fleet,self.run,'OwnerRelays',body)
                        require(set(result)==expected
                            and set(result['peer_groups'])==set(requests)
                            and ids.is_cid(result['source_head_cid']),D.REFUSED_BINDING)
                        if final_ranges is not None:
                            require(type(result['work_available']) is bool, D.REFUSED_BINDING)
                        require(result['opening']['run_status']=='TRAINING' and result['opening']['proof']
                            and result['opening']['source_head_cid']==result['source_head_cid'],D.REFUSED_STATE)
                        if not exact:break
                        # Preserve BOTH original post-delivery floor reads.
                        # If either sees a successor, BOTH complete native/
                        # source preparations repeat before any window exists.
                        heads=[training_read(self.fleet,self.run,'OwnerHead',{}) for _ in requests]
                        for observed in heads:
                            require(set(observed)=={'head'},D.REFUSED_BINDING)
                            checked_preflight_head(self.fleet,self.run,observed['head'])
                        if all(ids.cid(observed['head'])==result['source_head_cid'] for observed in heads):break
                with self.condition:
                    slot['result']=result
                    self.condition.notify_all()
            except BaseException as exc:
                self.abort(exc)
                raise
        with self.condition:
            self._wait(lambda:slot['result'] is not None)
            result=slot['result']
            self.target_counts[kind,name]=generation+1
            return dict(relays=result['peer_groups'][name],source_head_cid=result['source_head_cid'],
                opening=result['opening'], **({'work_available': result['work_available']} if 'work_available' in result else {}))

    def register(self,name,legacy):
        with self.condition:
            require(name in W.KERNELS and name not in self.members,D.REFUSED_BINDING)
            self.members[name]=legacy
            self.condition.notify_all()
            self._wait(lambda:len(self.members)==2)
            return not any(self.members.values())

    def ready(self,name,kind,*,pending=False):
        with self.condition:
            require(name in self.members and kind in ('upload','ack','import')
                and type(pending) is bool,D.REFUSED_BINDING)
            flags=self.pending.setdefault(kind,{})
            require(name not in flags,D.PAYLOAD_FORK)
            flags[name]=pending
        return self._arrive(name,kind,self.arrivals)

    def prepared(self,name):
        with self.condition:
            require(name in self.members and len(self.members)==2
                and name not in self.preparations,D.REFUSED_BINDING)
            self.preparations.add(name)
            self.condition.notify_all()
            self._wait(lambda:len(self.preparations)==2)

    def begin(self,name,kind):
        with self.condition:
            require(name in self.arrivals.get(kind,()) and len(self.arrivals[kind])==2,D.REFUSED_BINDING)
            # Existing signed identities go first, without changing their
            # deadlines. They must resolve before a NEW sibling can sign.
            order=sorted(self.arrivals[kind],key=lambda n:(not self.pending[kind][n],n))
            earlier=order[:order.index(name)]
            # Resolve every earlier original pending frame first. Two NEW
            # siblings may finish independent full source/physical proofs
            # together, before either receives its signed five-second window.
            self._wait(lambda:all(n in self.deliveries.get(kind,())
                for n in earlier if self.pending[kind][n]))
            begun=self.begun.setdefault(kind,set())
            require(name not in begun,D.PAYLOAD_FORK)
            begun.add(name)
            return bool(earlier)

    def proof_ready(self,name,kind,head):
        """Join recent completed proofs at one head before funding either frame.

        A sibling's IO can outlast the first completed proof's useful age or
        deliver a successor. Both NEW siblings then repeat all their source
        and physical proofs. Existing pending frames never enter this gate.
        """
        return self._joined_head(name,kind,head,self.proofs,self.proof_counts)

    def pacing_ready(self,name,kind,head):
        """Align NEW siblings before their independent physical proofs.

        A sibling that missed an issue window must not leave the other
        rebuilding native proofs at a different head. These signed hints
        authorize nothing: both original full source cuts, all physical
        proofs and the original proof_ready closing barrier still follow.
        """
        return self._joined_head(name,kind,head,self.pacing,self.pacing_counts)

    def _joined_head(self,name,kind,head,arrivals,counts):
        with self.condition:
            require(name in self.begun.get(kind,()) and not self.pending[kind][name],D.REFUSED_BINDING)
            generation=counts.get((kind,name),0)
            rounds=arrivals.setdefault(kind,[])
            if len(rounds)==generation:rounds.append(dict(heads={},received={},ready=None))
            require(generation<len(rounds),D.PAYLOAD_FORK)
            slot=rounds[generation]
            require(name not in slot['heads'],D.PAYLOAD_FORK)
            slot['heads'][name]=head
            slot['received'][name]=time.monotonic()
            self.condition.notify_all()
            names={n for n,pending in self.pending[kind].items() if not pending}
            self._wait(lambda:names<=slot['heads'].keys())
            if slot['ready'] is None:
                # Verify every original signature/binding even when the
                # hints disagree. This result creates no mutation permission.
                heads=[checked_preflight_head(self.fleet,self.run,slot['heads'][n]) for n in sorted(names)]
                # Measure the wait since each full proof COMPLETED. The
                # head's original issue age is independently subject to all
                # original native/source freshness checks, before and at send.
                oldest=time.monotonic()-min(slot['received'][n] for n in names)
                slot['ready']=(0<=oldest<=self.run['limits']['rpc_submit_deadline_ms']/2000
                    and len({slot['heads'][n] for n in names})==1
                    # A newly completed proof can still cite an old issue.
                    # Pace this NEW frame from a recent actual signed head
                    # before funding its immutable window. Pending frames
                    # never enter this gate or receive another deadline.
                    and all(0<=time.time_ns()//1_000_000-head['time_unix_ms']<=
                        self.run['limits']['rpc_submit_deadline_ms'] for head in heads))
                if self.serial_windows:
                    now_ms = time.time_ns() // 1_000_000
                    # An agreed pacing head already past the existing funding
                    # limit can never fund either kernel. Await its real
                    # successor before spending six physical target reads.
                    agreed = len(set(slot['heads'].values())) == 1
                    if (arrivals is self.pacing and agreed and
                            now_ms - heads[0]['time_unix_ms'] > self.run['limits']['rpc_submit_deadline_ms'] // 2):
                        slot['ready'] = False
                        slot['wait_after'] = ids.cid(head)
                    logging.getLogger(__name__).warning(
                        'FAA candidate %s %s round=%d ready=%s heads=%s ages_ms=%s wait_ms=%d',
                        kind, 'pacing' if arrivals is self.pacing else 'proof', generation,
                        slot['ready'], [h['seq'] for h in heads],
                        [now_ms-h['time_unix_ms'] for h in heads], round(1000*oldest))
            counts[kind,name]=generation+1
            wait_after = slot.get('wait_after')
            ready = slot['ready']
        if wait_after is not None:
            _await_context_head(self.fleet, self.run, wait_after, until_unix_ms=self.expiry)
        return ready

    def delivered(self,name,kind):
        with self.condition:
            require(name in self.begun.get(kind,()),D.REFUSED_BINDING)
        self._arrive(name,kind,self.deliveries)

    def _arrive(self,name,kind,arrivals):
        with self.condition:
            require(name in self.members and kind in ('upload','ack','import'),D.REFUSED_BINDING)
            arrived=arrivals.setdefault(kind,set())
            require(name not in arrived,D.PAYLOAD_FORK)
            arrived.add(name)
            waited=len(arrived)<2
            self.condition.notify_all()
            self._wait(lambda:len(arrived)==2)
            return waited

    def abort(self,exc):
        with self.condition:
            if self._first_failure is None:self._first_failure=exc
            self.condition.notify_all()

    @contextmanager
    def window_turn(self,group,executor,joined_head):
        """Fund independent canonical kernels after the preceding send resolves.

        Each actual recipient holds one adoption lock across its full candidate
        verification. Overlapping signed windows charge the second kernel for
        the first kernel's complete verifier. Wait BEFORE allocating a new
        window; after a turn wait repeat all fresh physical/source proofs.
        """
        require(self.serial_windows and not group.value['deadline'],D.UNKNOWN_COMMIT)
        kind=group.value['action']['kind']
        with self.condition:
            # The original joined-phase wait checks endpoint cancellation,
            # sibling refusal and the SAME signed measurement lifetime.
            self._wait(lambda:not self._window_busy)
            self._window_busy=True
        try:
            def fundable(raw, stage):
                head = checked_preflight_head(self.fleet,self.run,raw)
                age = time.time_ns()//1_000_000 - head['time_unix_ms']
                eligible = 0 <= age <= self.run['limits']['rpc_submit_deadline_ms']//2
                logging.getLogger(__name__).warning(
                    'FAA candidate %s %s %s head=%s age_ms=%d fundable=%s',
                    group.name, kind, stage, head['seq'], age, eligible)
                return eligible

            group._candidate_work = None
            raw = joined_head
            if kind in self._window_kinds:
                group._pacing_phase = None
                raw = group.prepare_action()
                ready = fundable(raw, 'turn-pacing')
                if ready:
                    raw = self.refresh_targets(group, executor)
                    ready = fundable(raw, 'turn-proof')
            else:
                ready = fundable(raw, 'joined-proof')
            def current_candidate():
                if self.candidate_floor is None or kind != 'upload' or kind not in self._window_kinds:
                    return True
                work = getattr(group, '_candidate_work', None)
                if work is not None and work[0] == raw and self.candidate_floor.final_ranges() == work[1]:
                    return work[2] and fundable(raw, 'work-floor')
                return self.candidate_floor(raw) and fundable(raw, 'work-floor')

            while not ready or not current_candidate():
                ready = False
                raw = _await_context_head(self.fleet, self.run, ids.cid(raw), until_unix_ms=self.expiry)
                if not fundable(raw, 'successor'):
                    continue
                # Both original reads begin AFTER this authenticated transition.
                # Only their exact agreement and a new closing floor read can
                # release a frame. An old or mismatched proof grants no window.
                successor = raw
                group._pacing_phase = None
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix='faa-turn-proof') as worker:
                    proof = worker.submit(self.refresh_targets, group, executor)
                    try:
                        paced = group.prepare_action(baseline_head=successor)
                    except BaseException as exc:
                        self.abort(exc)
                        raise
                    verified = proof.result()
                if paced == verified and fundable(verified, 'turn-proof'):
                    closing = training_read(self.fleet, self.run, 'OwnerHead', {}, until_unix_ms=self.expiry)
                    require(set(closing) == {'head'}, D.REFUSED_BINDING)
                    ready = closing['head'] == verified and fundable(verified, 'closing-floor')
                    if ready:
                        raw = verified
            self._window_kinds.add(kind)
            yield
        except BaseException as exc:
            # Publish the refusal BEFORE releasing the turn. A sibling
            # cannot fund a new frame after this unresolved outcome.
            self.abort(exc)
            raise
        finally:
            with self.condition:
                self._window_busy=False
                self.condition.notify_all()

    def refresh_targets(self,group,executor):
        """Repeat BOTH original physical/source proof sets after a turn wait.

        Only the old peer selectors are reused. Both fresh signed sets and
        both closing head observations come from the original joined reader;
        the completed sibling's frame/journal is never prepared or changed.
        """
        kind=group.value['action']['kind']
        requests=self.target_rounds[kind][-1]['requests']
        require(set(requests)==set(W.KERNELS),D.REFUSED_BINDING)
        group._candidate_work = None
        select = getattr(self.candidate_floor, 'final_ranges', None)
        ranges = select() if kind == 'upload' and kind in self._window_kinds and select is not None else None
        def current(name,request):
            selector = dict(peer_ids=request['peer_ids'],opening=True,exact=True)
            if ranges is not None:
                selector['final_range_ids'] = ranges
            result=self.targets(name,kind,selector)
            return result,time.monotonic()
        while True:
            with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-window-targets') as workers:
                jobs={name:workers.submit(current,name,request) for name,request in requests.items()}
                completed={name:job.result() for name,job in jobs.items()}
            if time.monotonic()-min(at for _,at in completed.values())<=self.run['limits']['rpc_submit_deadline_ms']/2000:
                break
        results={name:result for name,(result,_) in completed.items()}
        heads=[result['opening']['source_head'] for result in results.values()]
        for raw in heads:checked_preflight_head(self.fleet,self.run,raw)
        require(len(set(heads))==1,D.HEAD_BELOW_FLOOR)
        result=results[group.name]
        peers=group.value['action']['peers']
        expected = {'relays','source_head_cid','opening'}
        if ranges is not None:
            expected.add('work_available')
        require(set(result)==expected
            and [entry['peer_id'] for entry in result['relays']]==peers,D.NOT_IN_RELAY_SET)
        if ranges is not None:
            group._candidate_work = (heads[0], ranges, result['work_available'])
        group._target_inputs={entry['peer_id']:dict(relay=entry,source_head_cid=result['source_head_cid'])
            for entry in result['relays']}
        try:group._join([executor.submit(group.preparation_target,peer) for peer in peers])
        finally:group._target_inputs=None
        return heads[0]


class _FaaPacketGroup(FaaPacketPublication):
    """One retained original frame, with independently durable peer replies."""
    def prepare_action(self,*,baseline_head=None):
        # Fresh joined groups have already performed BOTH original pacing
        # validations alongside their initial physical/source proofs. Consume
        # that result once for signed-head pacing; every later observation
        # obtains its own full source, followed by fresh exact proofs/send.
        from mesh.runtime.fleet_cpu_window import await_training_head
        initial=getattr(self,'_pacing_phase',None)
        self._pacing_phase=None
        def observe():
            nonlocal initial
            if initial is not None:
                phase,initial=initial,None
                return phase
            return self.observe_phase()
        return await_training_head(self.fleet,self.run,observe_phase=observe,
            baseline_head=baseline_head,current_ready=True)

    def preparation_target(self,peer):
        # Original prepare_action paces this physical group's new frame once.
        inputs = getattr(self,'_target_inputs',None)
        if inputs is not None:
            require(peer in inputs,D.NOT_IN_RELAY_SET)
            return inputs[peer]
        return current_training_target(self.fleet,self.run,peer)

    def prepare_targets(self,executor,peers,*,exact=False,phases=None):
        # One current cut owns every independent native recipient proof and
        # the complete TRAINING snapshot. Rebuilding that same full closure
        # for each replica serializes unrelated source IO before the frame.
        # These inputs exist only for this joined preflight; every OwnerSend
        # still repeats its original complete live authorization per peer.
        request=dict(peer_ids=peers,opening=True)
        if exact:request['exact']=True
        elif phases is not None and phases.batch_targets:request['preparation']=True
        # The final fresh proofs must come from the actual physical peers.
        # Each exact proof runs ALL ordinary target validations as well as
        # binding its own serving signer. Readiness and target validation
        # therefore consume ONE current cut, not two successive full reads
        # which can straddle a native head transition after pacing.
        while True:
            result=(phases.targets(self.name,self.value['action']['kind'],request) if phases is not None else
                training_read(self.fleet,self.run,'OwnerRelays',request))
            require(set(result) == {'relays','source_head_cid','opening'}
                and ids.is_cid(result['source_head_cid']) and type(result['relays']) is list
                and [entry['peer_id'] for entry in result['relays']] == peers,D.NOT_IN_RELAY_SET)
            require(result['opening']['run_status'] == 'TRAINING' and result['opening']['proof'],D.REFUSED_STATE)
            if not exact or phases is not None:break
            observed=training_read(self.fleet,self.run,'OwnerHead',{})
            require(set(observed)=={'head'},D.REFUSED_BINDING)
            head=S.CONTROL_HEAD.decode(envelope.verify('control-head',observed['head'],
                self.fleet.client.control_key).body_bytes)
            require(S.binding_of(head)==S.binding_of(self.run),D.WRONG_RUN)
            # The exact proof's closing checks precede its MAC delivery.
            # A floor that moved during delivery requires ALL physical and
            # paired phase/source proofs again before any first send budget.
            # Existing signed actions never enter this preparation loop.
            if ids.cid(observed['head'])==result['source_head_cid']:break
        if request.get('preparation'):
            # BOTH original pacing snapshots already ran after the full
            # initial physical proofs in this one source read. This value
            # is consumed ONCE as a signed-head scheduling hint, never send
            # permission. Exact/source proofs and all live sends still run.
            self._pacing_phase=result['opening']
        self._target_inputs={entry['peer_id']:dict(relay=entry,source_head_cid=result['source_head_cid'])
            for entry in result['relays']}
        try:self._join([executor.submit(self.preparation_target,peer) for peer in peers])
        finally:self._target_inputs=None
        return result['opening']['source_head']

    def __init__(self,fleet,owner,path,name,kind,body,peers):
        super().__init__(fleet,owner,path,name)
        try:
            action=dict(kind=kind,body=body,peers=peers)
            require(kind in ('upload','ack','import') and 1 <= len(peers) <= 7
                and len(set(peers)) == len(peers),D.REFUSED_BINDING)
            if self.value is None:
                self.value=dict(run=S.RUN_OBJECTS.encode(self.run),name=name,action=action,
                    pending=b'',deadline=b'',replies=[b'' for _ in peers],
                    consumed=[False for _ in peers],retired=False)
                self.save()
            require(self.value['action'] == action,D.PAYLOAD_FORK)
        except BaseException:self.close();raise

    @staticmethod
    def _join(jobs):
        errors=[]
        for job in jobs:
            try:job.result()
            except BaseException as exc:errors.append(exc)
        if errors:raise errors[0]

    def consume_reply(self,kind,body,reply,peer):
        """Recheck each retained original result before one local group commit."""
        from mesh.wire.status import SUCCESS
        require(type(reply) is dict and D(reply['status']) in SUCCESS
            and type(reply['body']) is bytes,D.REFUSED_RECEIPT)
        if self._returns_receipt(kind,body):
            from mesh.runtime.backbone.dyn_handlers.publication import DURABILITY
            receipt=DURABILITY.decode(envelope.verify('durability-receipt',reply['body'],
                ids.pubkey_from_peer_id(peer)).body_bytes)
            require(receipt['replica']==peer,D.REFUSED_RECEIPT)
            if kind=='upload' and body.get('kind')=='cpu-faa-candidate-copy':
                metadata=S.FAA_STATE_METADATA.decode(envelope.verify('faa-state',body['metadata'],
                    self.fleet.client.control_key).body_bytes)
                effect={key:metadata[key] for key in ('name','version','state_cid','accepted_set_digest')}
                require(S.binding_of(receipt)==S.binding_of(self.run) and receipt['object_kind']=='faa'
                    and receipt['object_id']==metadata['name'] and receipt.get('version')==metadata['version']
                    and 'attempt_id' not in receipt and 'q' not in receipt and receipt['fsync']
                    and (receipt['bytes_cid'],receipt['readback_digest'],receipt['effect'])==
                        (metadata['state_cid'],metadata['state_digest'],effect),D.REFUSED_RECEIPT)
            elif kind=='upload':
                _,work,_=F.verify_certificate(F.certificate(body['work'],body['metadata']),run=self.run)
                require(S.binding_of(receipt)==S.binding_of(self.run) and receipt['object_kind']=='faa-packet'
                    and receipt['object_id']==work['work_id'].hex() and receipt.get('version')==0
                    and 'attempt_id' not in receipt and 'q' not in receipt and receipt['fsync']
                    and (receipt['bytes_cid'],receipt['readback_digest'],receipt['effect'])==
                        (work['payload_cid'],work['payload_digest'],F.packet_effect(work,body['metadata'])),
                    D.REFUSED_RECEIPT)
            return receipt

    def verify_candidate_delivery(self):
        """Verify the durable physical replies before waking the G4 receiver."""
        v = self.value
        action = v['action']
        body, peers = action['body'], action['peers']
        require(action['kind'] == 'upload' and body.get('kind') == 'cpu-faa-candidate-copy'
            and body.get('v') == 4 and len(peers) == len(v['replies']) >= 2
            and len(set(peers)) == len(peers), D.REFUSED_BINDING)
        receipts = []
        for peer, raw in zip(peers, v['replies'], strict=True):
            require(type(raw) is bytes and raw, D.REFUSED_RECEIPT)
            receipts.append(self.consume_reply('upload', body, cbor.decode(raw), peer))
        require(receipts[0]['failure_domain'] != receipts[1]['failure_domain'], D.REFUSED_RECEIPT)
        return [cbor.decode(raw)['body'] for raw in v['replies']]

    @staticmethod
    def _returns_receipt(kind,body):
        return kind=='ack' or (kind=='upload' and body.get('v')==4
            and body.get('kind')=='cpu-faa-candidate-copy') or (kind=='upload' and body.get('v')==3
            and body.get('kind')=='cpu-faa-work-copy')

    def consume_group(self,kind,body,peers):
        """One full live phase proof guards ONE atomic local consumption.

        Every physical result is already durable. Validate ALL of them first;
        an invalid sibling or refused full source leaves every remaining flag
        untouched. No transport, signature, original window or phase barrier
        is changed by grouping this journal decision.
        """
        v=self.value
        require(len(v['replies'])==len(v['consumed'])==len(peers)>0 and len(set(peers))==len(peers)
            and all(type(flag) is bool for flag in v['consumed'])
            and all(type(raw) is bytes and raw for raw in v['replies']),D.REFUSED_RECEIPT)
        for peer,raw in zip(peers,v['replies']):
            self.consume_reply(kind,body,cbor.decode(raw),peer)
        if all(v['consumed']):return
        self.observe_phase()  # The SAME complete original TRAINING/source proof.
        previous=v['consumed']
        v['consumed']=[True for _ in peers]
        try:self.save()  # One SQLite statement, with no partially consumed group.
        except BaseException:
            v['consumed']=previous
            raise

    def publish(self,executor,*,phases=None,baseline_head=None,candidate_delivery=None):
        v=self.value
        action=v['action']
        kind,body,peers=action['kind'],action['body'],action['peers']
        if not v['deadline']:
            if phases is None:self.prepare_action()
            # ALL source IO precedes this ONE new signature/deadline. These
            # proofs grant no send/cache authority: OwnerSend still repeats
            # its original complete live target/permission checks per peer.
            # Coordinated kernels first complete ALL six independent native
            # proofs, each with its full live TRAINING snapshot. Physical
            # readiness follows the sibling barrier and turn wait, before
            # the fresh full proofs below, where that head is actually used.
            joined={} if phases is None or not phases.batch_targets else dict(phases=phases)
            preflight_head=self.prepare_targets(executor,peers,exact=phases is None,**joined)
            # The first upload can observe a genuine successor during the
            # original capture/signing/preflight work. Preserve that signed
            # starting head as pacing input only; all initial and post-barrier
            # source/native proofs still run, followed by live send checks.
            if not baseline_head:baseline_head=preflight_head
        # Completed/resumed identities also arrive, but never repeat their
        # preflight or replace an existing signature/deadline. This barrier
        # grants no source/target permission; OwnerSend repeats those checks.
        waited=False
        if phases is not None:
            waited_ready=phases.ready(self.name,kind,pending=bool(v['deadline']))
            # Initial preflights precede the barrier. Retained pending frames
            # resolve first; NEW siblings then repeat every exact physical
            # proof before either opens a window. Pending bytes never reprice.
            waited=phases.begin(self.name,kind) or waited_ready
        if (waited or phases is not None) and not v['deadline']:
            if phases is not None:
                with phases.condition:
                    # A retained sibling's original window may have occupied
                    # the turn. Keep its original fresh pacing observation.
                    if any(phases.pending[kind].values()):self._pacing_phase=None
            # Original pacing follows the shared barrier and retained-frame turn.
            # Then obtain each physical recipient's own current signed proof
            # and ALL original target/source/phase checks in ONE fresh cut,
            # even when this parent did not block at the barrier.
            # Current-floor, age, lease and fence checks still run in these
            # fresh observations and again in the actual send. Existing
            # signed frames never enter this branch or get another deadline.
            # Retain only the signed head observed by this NEW group's full
            # initial preflight. A successor delivered during the joined
            # barrier is still a real transition. Phase/source permission is
            # obtained afresh below, followed by EVERY exact physical proof.
            while True:
                paced=self.prepare_action(baseline_head=baseline_head)
                if phases is not None and not phases.pacing_ready(self.name,kind,paced):
                    time.sleep(.05)
                    continue
                joined={} if phases is None or not phases.batch_targets else dict(phases=phases)
                head=self.prepare_targets(executor,peers,exact=True,**joined)
                if phases is None or phases.proof_ready(self.name,kind,head):break
                time.sleep(.05)
        turn=(phases.window_turn(self,executor,head) if phases is not None
            and phases.serial_windows and not v['deadline'] else nullcontext())
        with turn:self._publish_window(executor)
        # Reply consumption and the NEXT phase both read current sources.
        # Neither may occupy head adoption while a sibling is still sending
        # under its original signed deadline. All replies above are already
        # durable; this barrier supplies no receipt or mutation authority.
        if candidate_delivery is not None:
            self.verify_candidate_delivery()
            candidate_delivery()
        if phases is not None:phases.delivered(self.name,kind)
        self.consume_group(kind,body,peers)
        if not v['retired']:
            self.fleet.retire(v['pending'])
            v['retired']=True
            self.save()
        return [cbor.decode(raw)['body'] for raw in v['replies']] if self._returns_receipt(kind,body) else []

    def _publish_window(self,executor):
        from mesh.runtime.join_provider import READ_TRANSIENTS
        from mesh.participant.session import RETRYABLE
        from mesh.wire.status import SUCCESS
        v=self.value
        action=v['action']
        kind,body,peers=action['kind'],action['body'],action['peers']
        # Both closed-v3 candidate upload and receipt handlers repeat the
        # same full source verifier before any copy/receipt effect. A current
        # row race refuses that attempt. Retry only its unresolved peers with
        # the SAME signed frame and original absolute window; every source,
        # numerical, signature, lease and fence check runs again from scratch.
        source_retry=((D.REFUSED_PREDECESSOR,) if kind in ('upload','ack') and (
            body.get('kind')=='cpu-faa-candidate' and body.get('v')==3 or
            body.get('kind')=='cpu-faa-candidate-copy' and body.get('v')==4) else ())
        if not v['deadline']:
            v['deadline']=cbor.f64be(time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
            self.save()
        deadline=cbor.from_f64be(v['deadline'])
        # A fresh MAC send at the original budget's last instant can expire
        # inside its full learner/target checks and close unrelated rank RPCs.
        # Stop transport attempts early, retaining the SAME original frame,
        # deadline and UNKNOWN. This allocation never renews on restart.
        send_end=deadline-self.run['limits']['rpc_submit_deadline_ms']/1000*.2
        if not v['pending']:
            while True:
                require(time.monotonic() < deadline,D.UNKNOWN_COMMIT)
                try:
                    v['pending']=(self.fleet.prepare_upload(body,deadline=deadline) if kind == 'upload' else
                        self.fleet.prepare(*self.mutation_route(kind),body,deadline=deadline))
                    self.save()
                    break
                except DynError as exc:
                    if exc.status not in READ_TRANSIENTS or time.monotonic() >= deadline:raise
                    time.sleep(min(.02,max(0,deadline-time.monotonic())))
        def retain(index,reply):
            peer=peers[index]
            require(D(reply['status']) in SUCCESS,D(reply['status']))
            if self._returns_receipt(kind,body):self.consume_reply(kind,body,reply,peer)
            with self.journal.lock:
                v['replies'][index]=cbor.encode(reply)
                self.save()
        def deliver(index):
            peer=peers[index]
            if v['replies'][index]:return
            while True:
                require(time.monotonic() < send_end,D.UNKNOWN_COMMIT)
                try:
                    reply=self.fleet.send(v['pending'],peer_id=peer)
                    require(D(reply['status']) in SUCCESS,D(reply['status']))
                    break
                except DynError as exc:
                    if exc.status not in (*RETRYABLE,D.UNKNOWN_COMMIT,D.HEAD_BELOW_FLOOR,D.HEAD_STALE,*source_retry) or time.monotonic() >= deadline:raise
                    time.sleep(min(.02,max(0,deadline-time.monotonic())))
            retain(index,reply)
        def deliver_many():
            retryable=(*RETRYABLE,D.RETRY_UNAVAILABLE,D.UNKNOWN_COMMIT,D.HEAD_BELOW_FLOOR,D.HEAD_STALE,*source_retry)
            reported=set()
            while unresolved:=[i for i in range(len(peers)) if not v['replies'][i]]:
                require(time.monotonic()<send_end,D.UNKNOWN_COMMIT)
                try:
                    replies=self.fleet.send_many(v['pending'],peer_ids=[peers[i] for i in unresolved])
                except DynError as exc:
                    diagnostic=None,exc.status,str(exc)[:240]
                    if diagnostic not in reported:
                        reported.add(diagnostic)
                        logging.getLogger(__name__).warning('FAA original %s %s target proof status=%s detail=%s',
                            self.name,kind,exc.status.name,diagnostic[2])
                    if exc.status not in retryable or time.monotonic()>=deadline:raise
                else:
                    require(type(replies) is list and len(replies)==len(unresolved),D.REFUSED_RECEIPT)
                    terminal=[]
                    for index,reply in zip(unresolved,replies):
                        status=D(reply['status'])
                        if status in SUCCESS:retain(index,reply)
                        else:
                            detail=str(reply.get('detail',''))[:240]
                            diagnostic=index,status,detail
                            if diagnostic not in reported:
                                reported.add(diagnostic)
                                logging.getLogger(__name__).warning('FAA original %s %s peer=%s status=%s detail=%s',
                                    self.name,kind,peers[index].hex(),status.name,detail)
                            if status not in retryable:terminal.append(status)
                    if terminal:raise DynError(terminal[0])
                if any(not reply for reply in v['replies']):
                    time.sleep(min(.02,max(0,deadline-time.monotonic())))
        # One lost/unknown result cannot discard successful siblings. Join
        # every task before returning; restart sends only unresolved peers,
        # using this exact same pending frame and original deadline.
        if len(peers)>1:deliver_many()
        else:self._join([executor.submit(deliver,index) for index in range(len(peers))])


def _await_work_imported(fleet,run,name,work_deadline):
    """Wait for the original work without changing its signed lifetime."""
    while True:
        observed=training_source(fleet,run,'CpuFaaWorkImported',dict(name=name),until_unix_ms=work_deadline)
        if observed['available']:return observed
        require(time.time_ns()//1_000_000 < work_deadline,D.REFUSED_DEADLINE)
        _await_context_head(fleet,run,observed['source_head_cid'],until_unix_ms=work_deadline)


def prepare_packets(fleet,owner,*,state_dir,receipted=True):
    """Called at a real model safe point after the three actual G Completes."""
    # Any retained parent keeps its complete original per-kernel recovery.
    # A fresh pair may share immutable source preparation in one NEW read;
    # no pending frame or deadline ever enters that joined path.
    fresh=not any((Path(state_dir)/('cpu-faa-packet-'+name+'.sqlite')).exists() for name in W.KERNELS)
    phases=_FaaPacketPhases(fleet,owner.backend.run,batch_targets=fresh)
    signing=threading.Lock()
    def prepare(name,executor,*,coordinate=True):
        workflow=None
        try:
            workflow=FaaPacketPublication(fleet,owner,Path(state_dir)/('cpu-faa-packet-'+name+'.sqlite'),name,
                receipted=receipted)
            held=workflow.value
            coordinated=(phases.register(name,bool(held and (held['pending'] or held['deadline'] or held['reply'])))
                if coordinate else False)
            # The initializer itself obtains a fresh full paired phase and
            # selector. No earlier/cached phase observation crosses capture.
            # Both signers use the same supervisor control queue. Acquire
            # its rank scheduling lane BEFORE initialize funds a new signed
            # budget. Retained workflows keep their original deadline; each
            # signer still replays/authenticates the complete current source.
            with signing:
                workflow.initialize(None)
                workflow._action()
            workflow.publish(None,executor=executor,phases=phases if coordinated else None)
            original=workflow.value['bundle']
            _,work,_=F.verify_certificate(F.certificate(original['work'],original['metadata']),run=owner.backend.run)
            observed=_await_work_imported(fleet,owner.backend.run,name,work['original_deadline_unix_ms'])
            cert,received,_=F.verify_certificate(observed['certificate'],run=owner.backend.run)
            require(cert['work'] == original['work'] and cert['metadata'] == original['metadata']
                and observed['work'] == S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work),D.REFUSED_DIGEST)
            return dict(original=original,imported=observed)
        except BaseException as exc:
            phases.abort(exc)
            raise
        finally:
            if workflow is not None:workflow.close()
    if not fresh:
        saved={}
        for name in W.KERNELS:
            path=Path(state_dir)/('cpu-faa-packet-'+name+'.sqlite')
            if path.exists():
                with closing(FaaPacketPublication(fleet,owner,path,name)) as workflow:
                    if workflow.value is not None:
                        require(workflow.value.get('copy_layout') in (
                            None,'physical-receipted-packet-fanout-v1'),D.PAYLOAD_FORK)
                        saved[name]=workflow.value
        modes={value.get('copy_layout')=='physical-receipted-packet-fanout-v1' for value in saved.values()}
        if len(modes)==1:receipted=next(iter(modes))
        def retained(name):
            value=saved.get(name)
            if value is None:return False
            if value['pending'] or value['deadline'] or value['reply']:return True
            for path in Path(state_dir).glob('cpu-faa-packet-'+name+'-group-*.sqlite'):
                with closing(OwnerRpcJournal(path)) as journal:
                    require(journal.same_boot,D.UNKNOWN_COMMIT)
                    if journal.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cpu_initial'").fetchone() is None:
                        continue
                    row=journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
                    if row is None:continue
                    child=cbor.decode(row[0])
                    require(child['run']==S.RUN_OBJECTS.encode(owner.backend.run) and child['name']==name,D.PAYLOAD_FORK)
                    if not child['retired'] and (child['deadline'] or child['pending'] or any(child['replies'])):
                        return True
            return False
        held={name:retained(name) for name in W.KERNELS}
        if len(modes)>1 or any(held.values()):
            # Different persisted protocols cannot share a phase barrier.
            # Resolve every original held frame BEFORE funding a new sibling;
            # each workflow retains its own bytes, protocol and allocation.
            return {name:prepare(name,None,coordinate=False) for name in sorted(W.KERNELS,
                key=lambda name:(not held[name],name not in saved,name))}
    # The two kernels use independent original packet/work identities. Four
    # physical workers are shared across them; phase parents do no sends.
    with ThreadPoolExecutor(max_workers=4,thread_name_prefix='faa-packet-copy') as copies:
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-packet-kernel') as kernels:
            jobs={name:kernels.submit(prepare,name,copies) for name in ('indexer','router')}
            result,errors={},[]
            for name,job in jobs.items():
                try:result[name]=job.result()
                except BaseException as exc:errors.append(exc)
            if errors:raise errors[0]
            return result
