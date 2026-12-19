"""Actual rank FAA Submit/Query, two full candidate copies and exact install."""
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import time

from mesh.control import schema as S,txn as T
from mesh.runtime import cpu_lifecycle as L,cpu_faa_packets as F
from mesh.runtime.fleet_cpu_faa import FaaSeedPublication,cpu_subject_measurement,supervisor_faa
from mesh.runtime.fleet_cpu_faa_packet import prepare_packets,training_observation,training_read,training_target,training_source,_await_context_head
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


_ROUND_NAMES=('indexer','router')


class CpuFaaPipeline:
    operations=frozenset(('CpuCohortStep','CpuFaaRoundContext','CpuFaaTrainedSnapshot','CpuFaaTrainedInstalled'))
    def __init__(self,fleet):
        L.work_policy(fleet.learner.run_object)
        require(callable(getattr(fleet.reads,'cut',None)) and callable(fleet.owner.transport.prepare)
            and ('DynFAA','Submit') in fleet.owner.transport.METHODS
            and ('DynFAA','Query') in fleet.owner.transport.METHODS,D.RETRY_UNAVAILABLE)
        self.fleet=fleet
    def request(self,op,body,*,deadline,cancel):
        require(op in self.operations,D.REFUSED_BINDING)
        if op=='CpuCohortStep':
            return supervisor_cohort_step(self.fleet,body,deadline=deadline,cancel=cancel)
        if op == 'CpuFaaTrainedSnapshot':
            # Reserve the rank reply before the accepted-cut lock and exact Get.
            # The physical install report has a separate signed journal boundary.
            start = time.monotonic()
            read_end = start + max(0, deadline - start) * .8
            try:
                return supervisor_faa(self.fleet, op, body, deadline=read_end, cancel=cancel)
            except DynError as exc:
                if exc.status != D.REFUSED_DEADLINE or not read_end <= time.monotonic() < deadline:
                    raise
                # The signed CPU lifetime can expire while the refusal is returning.
                _, measurement = cpu_subject_measurement(self.fleet)
                now = time.time_ns() // 1_000_000
                if not measurement['not_before_unix_ms'] <= now < measurement['expiry_unix_ms']:
                    raise
                raise DynError(D.RETRY_UNAVAILABLE, 'canonical FAA snapshot unavailable') from None
        if op != 'CpuFaaRoundContext':
            return supervisor_faa(self.fleet,op,body,deadline=deadline,cancel=cancel)
        require(type(body) is dict,D.REFUSED_BINDING)
        paired=set(body)=={'names','opening'}
        canonical_hint = set(body) == {'canonical_names'} and body['canonical_names'] == list(_ROUND_NAMES)
        require(canonical_hint or (paired and body['names']==list(_ROUND_NAMES)) or (not paired and set(body) in (
            {'name'},{'name','admission'},{'name','opening'},{'name','admission','opening'})
            and body['name'] in _ROUND_NAMES),D.REFUSED_BINDING)
        if 'admission' in body:require(body['admission'] is True,D.REFUSED_BINDING)
        if 'opening' in body:require(body['opening'] is True,D.REFUSED_BINDING)
        run=self.fleet.learner.run_object
        cut=self.fleet.reads.cut(deadline=deadline,cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run)
            and cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_STATE)
        if canonical_hint:
            from mesh.runtime.fleet_cpu_capture import _live_cut
            _live_cut(cut)
            require(S.cpu_qualification_steps(run) == 4, D.REFUSED_POLICY)
            ready = True
            for name in _ROUND_NAMES:
                row = cut.record('services', 'faa/' + name, S.FAA_RECORD_V2).value
                require(row['name'] == name and (row['term'], row['version'], row['round'], row['settlement'])
                    in ((1, 0, 0, 'canonical'), (2, 1, 1, 'canonical')), D.REFUSED_PREDECESSOR)
                ready = ready and row['version'] == 1
            cut._participant_fences()
            cut._check_current()
            return dict(ready=ready, source_head_cid=cut.head_cid)
        opening={}
        if paired:
            from mesh.runtime.cpu_trunk_seed import prepare_opening_seeds
            with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-round-context') as workers:
                jobs={name:workers.submit(_round_context,cut,run,name) for name in _ROUND_NAMES}
                # Each kernel still proves its own relay set. Rebuild its
                # independent numerical seed while those reads are in flight.
                with prepare_opening_seeds(cut, len(jobs), workers=workers):
                    for _ in jobs:
                        opening['opening']=self.fleet._opening_snapshot(
                            deadline=cut.budget.deadline,cancel=cancel,cut=cut)
                    contexts={name:job.result() for name,job in jobs.items()}
            cut._participant_fences();cut._check_current()
            if not all(row['available'] for row in contexts.values()):
                self.fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
            # Each original context may contain a full RelaySet. Carry its
            # canonical bytes so the joined MAC frame keeps the same depth cap.
            return dict(contexts={name:cbor.encode(result) for name,result in contexts.items()},
                source_head_cid=cut.head_cid,**opening)
        if body.get('opening'):
            opening['opening']=self.fleet._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut)
        name=body['name']
        if body.get('admission'):
            current=cut.record('services','faa/'+name,S.FAA_RECORD_V2).value
            require((current['term'],current['version'],current['settlement'])==(1,0,'canonical'),D.REFUSED_PREDECESSOR)
            from mesh.runtime.cpu_faa_admission_order import admission_turn,cohort_prepared,queried_admission_turn
            # Preparation can observe the preceding original N effect before
            # its next head. This is scheduling only: N and canonicalization
            # still repeat all original accepted-source/live/CAS checks.
            founding=run.get('bootstrap_contributors_cid') is not None
            available=(cohort_prepared(cut,name) and queried_admission_turn(cut,name,
                self.fleet.owner.transport,cancel=cancel) if founding else admission_turn(cut,name))
            cut._participant_fences();cut._check_current()
            if not available:
                self.fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
            return dict(available=available,source_head_cid=cut.head_cid,**opening)
        result=_round_context(cut,run,name)
        if not result['available']:
            self.fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
        return dict(result,**opening)


def _round_context(cut,run,name):
    current=cut.record('services','faa/'+name,S.FAA_RECORD_V2).value
    require(current['version'] in (0,1),D.REFUSED_PREDECESSOR)
    available=True
    if current['version'] == 0:
        for subject in run['cpu_execution']['subjects']:
            key=S.rest('faa-admit',name,subject['participant_id'],1,1)
            try:row=cut.record('services',key,S.FAA_ADMISSION_V2)
            except DynError as exc:
                if exc.status != D.REFUSED_STATE:raise
                available=False;continue
            a=row.value
            require((a['name'],a['contributor_pid'],a['contributor_inc'],a['seq'],a['base_version']) ==
                (name,subject['participant_id'],1,1,0),D.REFUSED_BINDING)
    result=dict(available=available,version=current['version'],source_head_cid=cut.head_cid)
    if available and current['version'] == 0:result['relays']=cut.relay_set()
    cut._participant_fences();cut._check_current()
    return result


def supervisor_cohort_step(fleet,body,*,deadline,cancel):
    """Pace an optimizer from the original cohort grant records."""
    require(type(body) is dict and set(body)=={'v','before_step','opening'}
        and type(body['v']) is int and body['v']==1 and type(body['before_step']) is int
        and body['before_step'] in (3,4) and body['opening'] is True,D.REFUSED_BINDING)
    run=fleet.learner.run_object
    step = body['before_step']
    if step == 4:
        require(S.cpu_qualification_steps(run) == 4 and
            fleet.learner.pid == run['cpu_ownership']['initial_holder'], D.REFUSED_AUTH)
    L.work_policy(run)
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run)==S.RUN_OBJECTS.encode(run)
        and cut.policy().value['run_status']=='TRAINING',D.REFUSED_STATE)
    phase=fleet._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut)
    available=True
    for subject in run['cpu_execution']['subjects']:
        pid=subject['participant_id']
        member=cut.current_participant(pid).value
        session=cut.session(pid,1).value
        require((member['incarnation'],member['status'],member['node_pubkey'])==
            (1,'live',subject['node_pubkey']) and int(session['lease_id'])>0
            and time.time_ns()//1_000_000<session['fresh_until'],D.REFUSED_AUTH)
        key=S.rest('cpu-progress',pid,1)
        if ('grants','0',key) not in cut._rows:
            available=False
            continue
        progress=cut.record('grants',key,S.CPU_WORK_PROGRESS).value
        require(S.binding_of(progress)==S.binding_of(run)
            and (progress['participant_id'],progress['incarnation'])==(pid,1),D.REFUSED_BINDING)
        local = pid == fleet.learner.pid
        if local:
            require(progress['capture_seq'] <= step - 1, D.REFUSED_PREDECESSOR)
        needed = 4 if step == 4 and not local else step - 1
        if progress['capture_seq'] < needed:
            available = False
        elif step == 4 and not local:
            # This is a read of the peer's actual signed numerical result and
            # original completion at the holder's accepted cut. The holder
            # still needs its own granted batch, optimizer and completion.
            from mesh.data.cpu_work import observed_work_completion
            result, _ = observed_work_completion(cut, progress['range_id'], participant_id=pid, incarnation=1)
            require(result.value['capture_seq'] == 4 and result.value['after_digest'] == progress['state_digest'],
                D.REFUSED_RECEIPT)
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    if not available:
        # A missing completion cannot appear in this immutable source. Queue
        # the existing bounded native refresh; the next observation still
        # needs its complete original current G/member/lease/fence proof.
        fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
    return dict(available=available,before_step=step,source_head_cid=cut.head_cid,opening=phase)


class FaaAdmissionPublication(FaaSeedPublication):
    def prepare_action(self):
        while True:
            if self.value['index']!=0:
                training_observation(self.fleet,self.run)
                return
            require(not self.value['pending'] and not self.value['deadline'] and not self.value['reply'],D.PAYLOAD_FORK)
            observed=training_source(self.fleet,self.run,'CpuFaaRoundContext',dict(name=self.name,admission=True))
            require(set(observed)=={'available','source_head_cid'} and type(observed['available']) is bool
                and ids.is_cid(observed['source_head_cid']),D.REFUSED_BINDING)
            if observed['available']:return
            _await_context_head(self.fleet,self.run,observed['source_head_cid'])
    def observe_phase(self):training_observation(self.fleet,self.run)
    def initialize(self,observation):
        if self.value is not None:return
        cert,work,metadata=F.verify_certificate(observation['certificate'],run=self.run)
        require(work['name'] == self.name and work['participant_id'] == self.fleet.client.context['participant_id'],D.REFUSED_BINDING)
        request=S.FAA_SUBMIT.validate(dict(metadata,v=1))
        self.value=dict(run=S.RUN_OBJECTS.encode(self.run),name=self.name,request=request,
            index=0,pending=b'',deadline=b'',reply=b'',receipts=[])
        self.save()
    def mutation_route(self,kind):return ('DynFAA','Submit' if kind == 'admit' else 'Query')
    def _action(self):
        v=self.value
        if v['index'] == 0:return 'admit',v['request'],None
        if v['index'] == 1:
            request=v['request']
            return 'query',dict(v=1,**S.binding_of(self.run),name=self.name,
                q=T.q_key('faa-admit',self.name,request['participant_id'],request['incarnation'],request['seq'])),None
        return None
    def consume_reply(self,kind,body,reply):
        self.observe_phase()
        if kind == 'query':
            result=cbor.decode(reply['body'])
            receipt=S.OPERATION_RECEIPT.validate(result['receipt'])
            require(receipt['q'] == body['q'] and receipt['payload_hash'] == T.payload_hash(self.value['request'])
                and receipt['result'] == 'OK' and S.binding_of(receipt) == S.binding_of(self.run),D.REFUSED_RECEIPT)


class FaaRoundPublication(FaaSeedPublication):
    def __init__(self,fleet,owner,path,name,*,receipted=False):
        self.path=Path(path)
        self.receipted=receipted
        super().__init__(fleet,owner,path,name)

    def prepare_action(self):training_observation(self.fleet,self.run)
    def observe_phase(self):training_observation(self.fleet,self.run)
    def preparation_target(self,peer):
        return training_target(self.fleet,self.run,peer)
    def initialize(self,observation):
        if self.value is not None:return
        self.observe_phase()
        require(observation['available'] and observation['version'] == 0,D.REFUSED_PREDECESSOR)
        peers=[r['peer_id'] for r in observation['relays']['entries']]
        require(2 <= len(peers) <= 7 and len(set(peers)) == len(peers),D.REFUSED_RECEIPT)
        self.value=dict(run=S.RUN_OBJECTS.encode(self.run),name=self.name,peers=peers,index=0,
            candidate_v=3,copy_layout=('physical-receipted-fanout-v1' if self.receipted else
                'physical-fanout-v1'),bundle={},pending=b'',deadline=b'',reply=b'',receipts=[])
        self.save()
    def _action(self):
        return self._round_action(self.value['index'])

    def _round_action(self,index):
        v=self.value
        i,n=index,len(v['peers'])
        version=v.get('candidate_v',2)
        require(type(version) is int and version in (2,3),D.REFUSED_BINDING)
        if i == 0:return 'round',dict(v=version,
            kind='cpu-faa-candidate' if version==3 else 'cpu-faa-round',name=self.name),None
        bundle=v['bundle']
        if v.get('copy_layout')=='physical-receipted-fanout-v1':
            require(version==3,D.REFUSED_BINDING)
            if i<=n:return 'upload',dict(v=4,kind='cpu-faa-candidate-copy',
                source_revision=bundle['source_revision'],metadata=bundle['metadata'],
                payload=bundle['raw']),v['peers'][i-1]
            if i==n+1:return 'import',dict(v=2,kind='cpu-faa-round-import',name=self.name,
                metadata=bundle['metadata'],receipts=v['receipts']),None
            return None
        context=(dict(v=3,kind='cpu-faa-candidate',source_revision=bundle['source_revision'])
            if version==3 else dict(kind='faa-state'))
        if i <= n:return 'upload',dict(context,metadata=bundle['metadata'],payload=bundle['raw']),v['peers'][i-1]
        if i <= n+2:return 'ack',dict(context,metadata=bundle['metadata']),v['peers'][i-n-1]
        if i == n+3:return 'import',dict(v=2,kind='cpu-faa-round-import',name=self.name,
            metadata=bundle['metadata'],receipts=v['receipts']),None
        return None
    def publish(self,observation,*,executor=None,phases=None,signing=None,copies_only=False,candidate_delivery=None):
        from contextlib import nullcontext
        from mesh.runtime.fleet_cpu_bootstrap import InitialPublication
        from mesh.runtime.fleet_cpu_faa_packet import _FaaPacketGroup
        # A retained sequential v2 OR v3 workflow owns its exact original
        # per-recipient requests and budgets. Only NEW journals opt in.
        if self.value is not None and self.value.get('copy_layout') not in (
                'physical-fanout-v1','physical-receipted-fanout-v1'):
            require(not copies_only,D.REFUSED_PREDECESSOR)
            return InitialPublication.publish(self,observation)
        if executor is None:
            with ThreadPoolExecutor(max_workers=3,thread_name_prefix='faa-candidate-copy') as copies:
                return self.publish(observation,executor=copies,phases=phases,signing=signing,copies_only=copies_only,
                    candidate_delivery=candidate_delivery)
        # Queries share the bounded supervisor queue. Own its scheduling lane
        # BEFORE creating either original deadline, as packet signing does.
        with signing if signing is not None else nullcontext():
            self.initialize(observation)
            if (self.value.get('early_import') is True
                    and self.value.get('copy_layout') == 'physical-receipted-fanout-v1'
                    and self.value['index'] == len(self.value['peers']) + 2):
                # An early import can settle before G4. Reopen the original
                # retired child and authenticate every recipient again.
                require(self.value.get('candidate_v') == 3 and not any(self.value[k]
                    for k in ('pending', 'reply', 'deadline')), D.REFUSED_PREDECESSOR)
                self.confirm_candidate_delivery()
                if candidate_delivery is not None:
                    candidate_delivery()
                return
            if copies_only:
                require(self.value['copy_layout'] == 'physical-receipted-fanout-v1'
                    and self._action() is not None, D.REFUSED_PREDECESSOR)
            if copies_only and self._action()[0] == 'import':
                # On replay the parent already contains two receipts. Reopen
                # their original retired child and verify every physical reply.
                self.confirm_candidate_delivery()
                if (self.value.get('early_import') is True and
                        any(self.value[k] for k in ('pending', 'reply', 'deadline'))):
                    # A previous G3 caller already funded this exact import.
                    # Finish its original frame and budget before resuming G4.
                    self._publish_action(self._action())
                if candidate_delivery is not None:
                    candidate_delivery()
            if self.value['index']==0:self._publish_action(self._action())
        if phases is not None:phases.prepared(self.name)
        while (action:=self._action()) is not None:
            kind,body,peer=action
            if copies_only and kind == 'import':
                # No final import frame or deadline may precede the receiver's
                # durable G4 capture. Recovery resumes the two original receipts.
                v = self.value
                require(len(v['receipts']) == 2, D.REFUSED_RECEIPT)
                require(not (v['pending'] or v['deadline'] or v['reply']), D.REFUSED_PREDECESSOR)
                return
            if kind not in ('upload','ack'):
                if phases is not None:
                    require(kind=='import',D.REFUSED_BINDING)
                    phases.ready(self.name,kind,pending=bool(self.value['pending'] or
                        self.value['deadline'] or self.value['reply']))
                    phases.begin(self.name,kind)
                self._publish_action(action)
                if phases is not None:phases.delivered(self.name,kind)
                continue
            v=self.value
            require(not v['pending'] and not v['deadline'] and not v['reply'],D.PAYLOAD_FORK)
            n=len(v['peers'])
            stop=n+1 if kind=='upload' else n+3
            actions=[self._round_action(index) for index in range(v['index'],stop)]
            require(all(row[:2]==(kind,body) for row in actions),D.PAYLOAD_FORK)
            group=_FaaPacketGroup(self.fleet,self.owner,
                self.path.with_name(self.path.stem+'-group-'+kind+'.sqlite'),self.name,
                kind,body,[row[2] for row in actions])
            try:receipts=group.publish(executor,phases=phases,candidate_delivery=candidate_delivery)
            finally:group.close()
            # Every child reply is already durable, independently verified,
            # consumed under the full current phase and retired. The parent
            # advances atomically; restart recovers the SAME child frames.
            if v['copy_layout']=='physical-receipted-fanout-v1':
                require(kind=='upload' and len(receipts)==len(actions)>=2,D.REFUSED_RECEIPT)
                # Every physical reply has independently passed its original
                # signature, exact effect, fsync and readback checks. Keep
                # the same two selected recipients for the original r=2 CAS.
                v['receipts'].extend(receipts[:2])
            else:v['receipts'].extend(receipts)
            v['index']=stop
            self.save()

    def confirm_candidate_delivery(self):
        from contextlib import closing
        from mesh.runtime.fleet_cpu_faa_packet import _FaaPacketGroup

        path = self.path.with_name(self.path.stem+'-group-upload.sqlite')
        require(path.is_file(), D.REFUSED_RECEIPT)
        kind, body, _ = self._round_action(1)
        with closing(_FaaPacketGroup(self.fleet, self.owner, path, self.name,
                                     kind, body, self.value['peers'])) as group:
            require(group.value['retired'] and all(group.value['consumed']), D.REFUSED_RECEIPT)
            receipts = group.verify_candidate_delivery()
            require(receipts[:2] == self.value['receipts'], D.REFUSED_RECEIPT)

    def consume_reply(self,kind,body,reply):
        self.observe_phase()
        if kind != 'round':return
        bundle=cbor.decode(reply['body'])
        version=self.value.get('candidate_v',2)
        fields={'raw','parent','record','metadata'}|({'source_revision'} if version==3 else set())
        require(type(bundle) is dict and set(bundle)==fields,D.REFUSED_BINDING)
        if version==3:require(type(bundle['source_revision']) is int and bundle['source_revision']>0,D.REFUSED_BINDING)
        metadata=S.FAA_STATE_METADATA.decode(envelope.verify('faa-state',bundle['metadata'],self.fleet.client.control_key).body_bytes)
        require(metadata['name'] == self.name and metadata['version'] == 1 and metadata['term'] == 2
            and S.binding_of(metadata) == S.binding_of(self.run)
            and ids.cid(bundle['raw']) == metadata['state_cid'] and ids.sha256(bundle['raw']) == metadata['state_digest'],D.REFUSED_DIGEST)
        from mesh.runtime.fleet_proofs import FaaSnapshot
        FaaSnapshot(self.name,bundle['raw'])
        require(not self.value['bundle'] or self.value['bundle'] == bundle,D.PAYLOAD_FORK)
        self.value['bundle']=bundle;self.save()


def admit_packets(fleet,owner,packets,*,state_dir):
    """Join the two independent N workflows before preparing either round.

    Packet copying/import observation has already joined both kernels. Each
    N workflow owns its original request, deadline and durable receipt query;
    an error must still join/close its sibling before returning. No round can
    consume a partial result or replace a retained operation after a failure.
    """
    def admit(name):
        workflow=FaaAdmissionPublication(fleet,owner,Path(state_dir)/('cpu-faa-submit-'+name+'.sqlite'),name)
        try:workflow.publish(packets[name]['imported'])
        finally:workflow.close()
    with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-admission') as workers:
        jobs=[workers.submit(admit,name) for name in ('indexer','router')]
        errors=[]
        for job in jobs:
            try:job.result()
            except BaseException as exc:errors.append(exc)
        if errors:raise errors[0]


def prepare_captured_packets(fleet,owner,range_ids,*,state_dir):
    """Both original capture and packet imports precede every N frame."""
    from mesh.runtime.fleet_cpu_capture import capture_before_faa
    # Capture staging/verification and FAA signing share the supervisor's
    # bounded control queue. Finish capture before another producer can
    # occupy that queue inside its already funded original MAC budget.
    capture_before_faa(fleet,owner,range_ids)
    return prepare_packets(fleet,owner,state_dir=state_dir)


def _round_contexts(fleet, run):
    selection=training_source(fleet,run,'CpuFaaRoundContext',dict(names=list(_ROUND_NAMES)))
    require(set(selection)=={'source_head_cid','contexts'} and type(selection['contexts']) is dict
        and set(selection['contexts'])==set(_ROUND_NAMES)
        and all(type(raw) is bytes for raw in selection['contexts'].values()),D.REFUSED_BINDING)
    contexts={name:cbor.decode(raw) for name,raw in selection['contexts'].items()}
    require(all(type(row) is dict and type(row.get('available')) is bool
        and row.get('source_head_cid')==selection['source_head_cid']
        for row in contexts.values()),D.REFUSED_BINDING)
    return contexts, selection['source_head_cid']


def await_receiver_fourth_step(fleet, owner):
    run = owner.backend.run
    require(owner.backend.steps == 3 and S.cpu_qualification_steps(run) == 4, D.REFUSED_STATE)
    while True:
        observed = training_source(fleet, run, 'CpuCohortStep', dict(v=1, before_step=4))
        require(set(observed) == {'available', 'before_step', 'source_head_cid'}
            and type(observed['available']) is bool and observed['before_step'] == 4, D.REFUSED_BINDING)
        if observed['available']:
            return
        _await_context_head(fleet, run, observed['source_head_cid'])


def await_canonical_rounds(fleet, owner):
    """Observe both committed G3 rounds before advancing the owner fold."""
    run = owner.backend.run
    require(S.cpu_qualification_steps(run) == 4 and owner.backend.steps in (3, 4), D.REFUSED_STATE)
    while True:
        # A waiting holder never sends candidate copies. If its accepted
        # snapshot still names FAA0, selecting six current physical targets
        # competes with the receiver's two actual preparations on that head.
        # Both full original round observations precede the owner fold.
        hint = training_read(fleet, run, 'CpuFaaRoundContext', dict(canonical_names=list(_ROUND_NAMES)))
        require(type(hint) is dict and set(hint) == {'ready', 'source_head_cid'}
            and type(hint['ready']) is bool and ids.is_cid(hint['source_head_cid']), D.REFUSED_BINDING)
        head = hint['source_head_cid']
        if hint['ready']:
            rounds, head = _round_contexts(fleet, run)
            if all(row['available'] and row['version'] == 1 for row in rounds.values()):
                return
        _await_context_head(fleet, run, head)


def _require_receiver_g3(fleet, owner):
    run = owner.backend.run
    require(S.cpu_qualification_steps(run) == 4 and owner.backend.steps == 3
        and fleet.client.context['participant_id'] != run['cpu_ownership']['initial_holder'], D.REFUSED_STATE)


class _ReceiverCandidateFloor:
    """Bind the receiver's signed fourth work result to a candidate's exact cut."""
    def __init__(self, fleet, run, work_ranges):
        self.fleet, self.run, self.work_ranges = fleet, run, work_ranges

    def final_ranges(self):
        ranges = tuple(self.work_ranges())
        require(len(ranges) in (3, 4), D.REFUSED_BINDING)
        return ranges if len(ranges) == 4 else None

    def __call__(self, raw):
        ranges = self.final_ranges()
        if ranges is None:
            return True
        source = training_source(self.fleet, self.run, 'CpuTrainedCaptureContext',
                                 dict(range_ids=list(ranges)))
        require(type(source.get('available')) is bool, D.REFUSED_BINDING)
        return source['available'] and source['source_head_cid'] == ids.cid(raw) and self.final_ranges() == ranges


def receiver_fourth_step(fleet, owner, *, state_dir, reserve, train, third_step_at=None,
                         work_ranges=None, settle_completions=None):
    """Use spare G3 time for receipt-backed imports, then join before G4 capture."""
    from threading import Event

    _require_receiver_g3(fleet, owner)
    delivered, wake = Event(), Event()

    def copied():
        delivered.set()
        wake.set()

    require((work_ranges is None) == (settle_completions is None), D.REFUSED_BINDING)
    options = {} if work_ranges is None else dict(
        candidate_floor=_ReceiverCandidateFloor(fleet, owner.backend.run, work_ranges))
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='faa-receiver-copies') as worker:
        copies = worker.submit(canonicalize_rounds, fleet, owner, state_dir=state_dir,
                               copies_only=True, candidate_delivery=copied, **options)
        # Recovery resolves its original pending frames in durable order.
        # A completed worker also wakes the rank to propagate any refusal.
        copies.add_done_callback(lambda completed: wake.set())
        # Issuing the original corpus grant is independent of copying the
        # immutable G3 candidates. Reservation alone earns no progress.
        batch = reserve()
        wake.wait()
        imports = None
        if delivered.is_set() and third_step_at is not None:
            # Use spare time on G3 for the sibling's real copies. Leave the
            # original Permission query and both actors' fourth work reports
            # time to complete. A late first copy still requires every check.
            run = owner.backend.run
            margin = run['limits']['rpc_query_deadline_ms'] + 2 * run['limits']['rpc_submit_deadline_ms']
            start_by = third_step_at + (run['timing']['T_rank'] - margin) / 1000
            wait((copies,), timeout=max(0, start_by - time.monotonic()))
            if copies.done():
                copies.result()
                if time.monotonic() < start_by:
                    # T25 consumes the original G3 candidate and receipts.
                    # Its submission may cross the numerical boundary. Only
                    # the wait spends this remaining G3 time. Keep the full
                    # Permission and both G4 report budgets in the margin.
                    def finish_imports():
                        if canonicalize_rounds(fleet, owner, state_dir=state_dir, early_imports=True):
                            await_canonical_rounds(fleet, owner)

                    imports = worker.submit(finish_imports)
                    wait((imports,), timeout=max(0, start_by - time.monotonic()))
                    if imports.done():
                        imports.result()
        if copies.done():
            copies.result()
        require(delivered.is_set(), D.REFUSED_RECEIPT)
        train(batch)
        if settle_completions is not None and not copies.done():
            settle_completions()
        copies.result()
        if imports is not None:
            imports.result()


def canonicalize_rounds(fleet,owner,*,state_dir,copies_only=False,candidate_delivery=None,early_imports=False,
                        candidate_floor=None):
    """Join the two independent rounds without repricing retained operations."""
    from contextlib import ExitStack,closing
    from mesh.runtime.fleet_cpu_faa_packet import _FaaPacketPhases,training_abort_scope
    run=owner.backend.run
    require(candidate_delivery is None or copies_only and callable(candidate_delivery), D.REFUSED_BINDING)
    if copies_only:
        _require_receiver_g3(fleet, owner)
    if early_imports:
        require(not copies_only and S.cpu_qualification_steps(run) == 4
            and fleet.client.context['participant_id'] != run['cpu_ownership']['initial_holder'], D.REFUSED_STATE)
    def observe(workflow,initial=None):
        if workflow.value is not None:return None
        if initial is not None:
            if initial['available']:return initial
            _await_context_head(fleet,run,initial['source_head_cid'])
        while True:
            result=training_source(fleet,run,'CpuFaaRoundContext',dict(name=workflow.name))
            if result['available']:return result
            _await_context_head(fleet,run,result['source_head_cid'])
    def held(workflow):
        value=workflow.value
        if value is None:return False
        if value['pending'] or value['deadline'] or value['reply']:return True
        if value.get('copy_layout') not in ('physical-fanout-v1','physical-receipted-fanout-v1'):return False
        action=workflow._action()
        if action is None or action[0] not in ('upload','ack'):return False
        kind,body,_=action
        path=workflow.path.with_name(workflow.path.stem+'-group-'+kind+'.sqlite')
        if not path.exists():return False
        from mesh.runtime.fleet_cpu_faa_packet import _FaaPacketGroup
        n=len(value['peers'])
        stop=n+1 if kind=='upload' else n+3
        peers=[workflow._round_action(i)[2] for i in range(value['index'],stop)]
        group=_FaaPacketGroup(fleet,owner,path,workflow.name,kind,body,peers)
        try:return not group.value['retired'] and bool(group.value['deadline'] or
            group.value['pending'] or any(group.value['replies']))
        finally:group.close()
    with ExitStack() as stack:
        workflows={name:stack.enter_context(closing(FaaRoundPublication(fleet,owner,
            Path(state_dir)/('cpu-faa-round-'+name+'.sqlite'),name,receipted=True))) for name in _ROUND_NAMES}
        if any(workflow.value is not None for workflow in workflows.values()):
            # The receiver reopens its two retired G3 copy groups. Only
            # these two entirely unfunded imports can
            # share a turn. Authenticate both original child journals before
            # either parent may allocate a frame. All other recovery stays
            # ordered, including any pending, ambiguous or partial sibling.
            if (not copies_only and S.cpu_qualification_steps(run) == 4
                    and (owner.backend.steps == 4 or early_imports and owner.backend.steps == 3)
                    and fleet.client.context['participant_id'] != run['cpu_ownership']['initial_holder']
                    and all(w.value and w.value.get('copy_layout') == 'physical-receipted-fanout-v1'
                            and w.value.get('candidate_v') == 3 and w.value['index'] == len(w.value['peers'])+1
                            and not any(w.value[key] for key in ('pending', 'deadline', 'reply'))
                            for w in workflows.values())):
                first, second = workflows.values()
                for workflow in (first, second):
                    workflow.confirm_candidate_delivery()
                if early_imports:
                    # This bit routes restart only. Both original children,
                    # live source, frame and receipt checks still run.
                    for workflow in (first, second):
                        workflow.value['early_import'] = True
                        workflow.save()
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix='g4-round-import') as worker:
                    sibling = worker.submit(first.publish, None)
                    second.publish(None)
                    sibling.result()
                return True if early_imports else None
            if early_imports:
                return False
            # An older sequential journal or ANY existing child may already
            # own a signed frame. Resolve its original path before preparing
            # another sibling; no new coordination can renew those budgets.
            order=sorted(workflows.values(),key=lambda workflow:(not held(workflow),workflow.value is None,workflow.name))
            for workflow in order:
                workflow.publish(observe(workflow), copies_only=copies_only, candidate_delivery=candidate_delivery)
            return
        if early_imports:
            return False
        # Both complete proof sets precede the first frame. A recipient must
        # not charge the second original window for the first kernel's full
        # verifier. Wait before funding that sibling, then repeat every fresh
        # physical/source proof in the existing turn gate. Pending/restarted
        # frames above retain their original bytes, order and deadlines.
        phases=_FaaPacketPhases(fleet,run,batch_targets=True,serial_windows=True,candidate_floor=candidate_floor)
        contexts,_ = _round_contexts(fleet,run)
        def publish(name,copies):
            try:
                with training_abort_scope(lambda:phases.check_failure('sibling round refused')):
                    require(phases.register(name,False),D.REFUSED_BINDING)
                    workflows[name].publish(observe(workflows[name],contexts[name]),executor=copies,phases=phases,copies_only=copies_only,
                        candidate_delivery=candidate_delivery)
            except BaseException as exc:
                phases.abort(exc)
                raise
        # Query preparations only sign their original selectors; they do not
        # execute the serialized numerical packet signer. Each real query
        # owns its independent original deadline and current-source checks.
        with ThreadPoolExecutor(max_workers=4,thread_name_prefix='faa-round-copy') as copies:
            with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-round') as parents:
                jobs=[parents.submit(publish,name,copies) for name in workflows]
                errors=[]
                for job in jobs:
                    try:job.result()
                    except BaseException as exc:
                        phases.abort(exc)
                        errors.append(exc)
                if errors:raise errors[0]


def await_trained_snapshot(fleet,run,name):
    """Wait on a signed head hint; repeat full source checks after waking."""
    while True:
        observed=training_source(fleet,run,'CpuFaaTrainedSnapshot',dict(name=name))
        if observed['available']:return observed
        # The immutable accepted FAA0 cut cannot acquire FAA1 by polling
        # its full readiness proof again. This hint grants no permission;
        # each wake obtains BOTH original full proofs above, and the install
        # still checks its actual canonical version and exact physical bytes.
        _await_context_head(fleet,run,observed['source_head_cid'])


def complete_faa(fleet,owner,range_ids,*,state_dir,prepare_owner_pages=False):
    """Call after original G completes, before continuing the model lifecycle."""
    run=owner.backend.run
    L.work_policy(run)
    holder=fleet.client.context['participant_id']==run['cpu_ownership']['initial_holder']

    def finish(packets):
        admit_packets(fleet,owner,packets,state_dir=state_dir)
        if holder:
            canonicalize_rounds(fleet,owner,state_dir=state_dir)
        return install_canonical_rounds(fleet,owner)

    if not (prepare_owner_pages and holder and run['cpu_execution']['v']==2):
        return finish(prepare_captured_packets(fleet,owner,range_ids,state_dir=state_dir))

    from mesh.runtime.fleet_cpu_capture import capture_before_faa
    from mesh.runtime.fleet_cpu_trained import prepare_trained_pages
    # The completed original E1 capture protects both consumers. Each page
    # still needs the positive original T2 candidate and its signed native
    # transfer. The contribution stays behind the original FAA installs.
    capture_before_faa(fleet,owner,range_ids)
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='e2-page-copy') as worker:
        pages=worker.submit(prepare_trained_pages,fleet,owner,range_ids,state_dir=state_dir)
        try:
            return finish(prepare_packets(fleet,owner,state_dir=state_dir))
        finally:
            pages.result()



@contextmanager
def later_round_installs(fleet, owner, range_ids, *, state_dir):
    """Join real FAA installs, allowing the locked E2 replay during replica I/O."""
    from mesh.runtime.fleet_cpu_capture import capture_before_faa
    from mesh.runtime.fleet_cpu_trained import prepare_trained_pages

    run = owner.backend.run
    require(owner.backend.steps == len(range_ids) == S.cpu_qualification_steps(run) == 4, D.REFUSED_STATE)
    if fleet.client.context['participant_id'] != run['cpu_ownership']['initial_holder']:
        capture_before_faa(fleet, owner, range_ids)
        # Only this receiver can submit the original imports after capture.
        # The holder must observe both before it can publish E2.
        canonicalize_rounds(fleet, owner, state_dir=state_dir)
        yield install_canonical_rounds(fleet, owner), None
        return
    canonical = Future()
    captured = Event()

    def before_upload():
        canonical.result()
        # The preliminary worker now owns only immutable pages. The final
        # replay may take the physical lock once the FAA installs finish.
        captured.set()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2-page-copy') as worker:
        work = Future()
        if (Path(state_dir) / 'cpu-trained.sqlite').exists():
            # Reopen an original pending allocation in its established order.
            capture_before_faa(fleet, owner, range_ids)
            work.set_result(None)

        def after_capture(deadline):
            try:
                work.result(timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                if work.done():
                    work.result()
                raise DynError(D.REFUSED_DEADLINE, 'G4 capture exceeded page readiness')

        # Only the four original TRAINING observations can precede capture.
        # The worker joins it inside its own readiness deadline before even
        # reading the ownership screen. Upload still joins the canonical cut.
        pages = worker.submit(prepare_trained_pages, fleet, owner, range_ids,
            state_dir=state_dir, before_upload=before_upload, before_fold_inputs=after_capture)
        pages.add_done_callback(lambda _: captured.set())
        try:
            if not work.done():
                capture_before_faa(fleet, owner, range_ids)
                work.set_result(None)
            await_canonical_rounds(fleet, owner)
        except BaseException as exc:
            if not work.done():
                work.set_exception(exc)
            canonical.set_exception(exc)
            raise
        canonical.set_result(None)
        try:
            installed = install_canonical_rounds(fleet, owner)
            captured.wait()
            if pages.done():
                pages.result()

            def join_pages(deadline):
                try:
                    return pages.result(timeout=max(0, deadline - time.monotonic()))
                except TimeoutError:
                    if pages.done():
                        pages.result()
                    raise DynError(D.REFUSED_DEADLINE, 'E2 page copies exceeded final readiness')

            yield installed, join_pages
        finally:
            pages.result()


def finish_later_round(fleet, owner, range_ids, *, state_dir):
    with later_round_installs(fleet, owner, range_ids, state_dir=state_dir) as (installed, _):
        return installed


def _install_paired_rounds(fleet, owner):
    # A single owner holds the numerical mutex through both physical reports.
    # Each independent native report can run while that same owner restores
    # the sibling. Waiting for a sibling never resets either query's clock.
    def snapshot(name):
        observed = await_trained_snapshot(fleet, owner.backend.run, name)
        return observed, time.monotonic()

    result = {}
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='faa-round-install') as workers:
        jobs = {workers.submit(snapshot, name): name for name in _ROUND_NAMES}
        ready, _ = wait(jobs, return_when=FIRST_COMPLETED)
        first = next(iter(ready))
        second = next(job for job in jobs if job is not first)

        def install(job, **options):
            observed, started = job.result()
            name = jobs[job]
            result[name] = install_trained_snapshot(fleet, owner, name, observed,
                observed_at=started, **options)

        def install_ready_sibling(report):
            done, _ = wait((report, second), return_when=FIRST_COMPLETED)
            if second in done:
                install(second)

        install(first, report_workers=workers, while_reporting=install_ready_sibling)
        if jobs[second] not in result:
            install(second)
    return result


def install_canonical_rounds(fleet,owner):
    """Resolve both original canonical reads and physical reports."""
    run=owner.backend.run
    if S.cpu_qualification_steps(run) == 4:
        return _install_paired_rounds(fleet, owner)
    def install(name):
        observed=await_trained_snapshot(fleet,run,name)
        return install_trained_snapshot(fleet,owner,name,observed)
    # The two canonical records and full transfers are independent. Each
    # still owns its original phase/read/report budgets, and the physical
    # backend mutex serializes actual installs and exact readback reports.
    # Join both workflows even after a refusal; no sibling outlives this call.
    with ThreadPoolExecutor(max_workers=2,thread_name_prefix='faa-exact-install') as workers:
        jobs={name:workers.submit(install,name) for name in ('indexer','router')}
        result,errors={},[]
        for name,job in jobs.items():
            try:result[name]=job.result()
            except BaseException as exc:errors.append(exc)
        if errors:raise errors[0]
        return result


def install_trained_snapshot(fleet,owner,name,observed,*,observed_at=None,report_workers=None,while_reporting=None):
    """Install the original canonical snapshot and report exact readback."""
    from mesh.runtime.cpu_trained_source import _TargetBudget as InstallBudget
    from mesh.runtime.fleet_cpu_faa import original_read
    run=owner.backend.run
    started = time.monotonic()
    if observed_at is not None:
        started = min(started, observed_at)
    end=started+min(run['limits']['rpc_query_deadline_ms'],
        run['limits']['rpc_submit_deadline_ms'])/1000
    expiry=observed.get('source_expiry_unix_ms')
    now=time.time_ns()//1_000_000
    require(type(expiry) is int and now < expiry,D.REFUSED_DEADLINE)
    end=min(end,time.monotonic()+(expiry-now)/1000)
    budget=InstallBudget(end,fleet.client.endpoint.cancel,expiry)
    record=S.FAA_RECORD_V2.decode(observed['record'])
    def before_commit():
        budget.check()
        # Reconstruction can outlive the receiver's original authorization.
        # Repeat the existing full current exact Get before changing resident
        # bytes, using this SAME physical deadline and authenticated channel.
        # A successor may retain this canonical version; its head CID need
        # not equal the earlier observation, but every numerical byte must.
        current=original_read(fleet,'CpuFaaTrainedSnapshot',dict(name=name),deadline=end)
        require(current.get('available') is True
            and current.get('record') == observed['record']
            and current.get('raw') == observed['raw']
            and current.get('source_expiry_unix_ms') == expiry,D.HEAD_BELOW_FLOOR,
            'current canonical FAA differs from the reconstructed candidate')
        budget.check()
    with budget.locked(owner.backend._lock):
        model=owner.backend.faa_capture.model
        readback=model.install_received(name,observed['raw'],expected_digest=record['state_digest'],expected_version=1,
            before_commit=before_commit)
        require(readback == model.readback(name) == observed['raw'],D.REFUSED_DIGEST)
        budget.check()
        def report():
            budget.check()
            result = original_read(fleet,'CpuFaaTrainedInstalled',dict(name=name,raw=readback),deadline=end)
            budget.check()
            return result
        if report_workers is None:
            return report()
        # Keep the numerical mutex until the original MAC report has settled,
        # even if the sibling's transfer, restore or signature is refused.
        evidence = report_workers.submit(report)
        try:
            while_reporting(evidence)
        finally:
            wait((evidence,))
        return evidence.result()
