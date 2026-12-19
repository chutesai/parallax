"""Journaled native rank producer of original full CPU FAA seed copies.

Preparation/import is not a canonical version observation or exact install.
The original N T-25, shared exact Get and independent install remain mandatory.
"""
from pathlib import Path
import time

from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.fleet_cpu_bootstrap import InitialPublication
from mesh.runtime.fleet_cpu_window import opening_phase
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


def original_read(fleet,op,body,*,deadline):
    from mesh.runtime.join_provider import _retry_read
    return _retry_read(lambda:fleet.client.request(op,body,deadline=deadline),
        max(0,deadline-time.monotonic()),deadline=deadline,cancel=fleet.client.endpoint.cancel)


def report_install(fleet,run,op,body,*,deadline=None):
    """Repeat a definitely refused readback report within its original budget.

    The physical install/readback is already complete. Each attempt repeats
    the full current exact Get and source/receipt checks with the SAME bytes.
    UNKNOWN, authority loss and explicit deadline refusals remain terminal;
    no model operation, pending FAA mutation or evidence deadline is renewed.
    """
    require(op in ('CpuFaaInstalled','CpuFaaTrainedInstalled'),D.REFUSED_BINDING)
    end=time.monotonic()+min(run['limits']['rpc_query_deadline_ms'],
        run['limits']['rpc_submit_deadline_ms'])/1000
    if deadline is not None:end=min(end,deadline)
    return original_read(fleet,op,body,deadline=end)


def current_relays(fleet, run):
    """Fresh read queries in the ORIGINAL signed CPU preparation lifetime.

    A query's native deadline/refusal is final for that query. Subsequent
    queries validate the actual phase and acquire a new current cut and signed
    requests, without changing any prepared mutation's identity or deadline.
    """
    from mesh.runtime.fleet_cpu_window import relay_source
    return relay_source(fleet, run, {})


def supervisor_seed_authority(fleet,body,*,deadline,cancel):
    """Read the existing pure seed-query API before any new mutation exists.

    cpu-faa-seed Ack only reads/validates the original source and signs its
    immutable recipe result. It creates no receipt, reservation or FAA effect.
    A missing authorization returns no preparation input. Pending uploads must
    never enter this query or receive a replacement identity/deadline.
    """
    run=fleet.learner.run_object
    L.check(run)
    require(set(body) in ({'name'},{'name','peer_id'}) and body['name'] in ('indexer','router'),D.REFUSED_BINDING)
    start=time.monotonic()
    end=start+min(max(0,deadline-start),run['limits']['rpc_query_deadline_ms']/1000)*.8
    outer,_=getattr(fleet.learner._wire,'request_context',(None,None))
    if outer is not None:end=min(end,outer)
    transport=fleet.owner.transport
    try:
        cut=fleet.reads.cut(deadline=end,cancel=cancel)
        if 'peer_id' in body:cut.current_relay(body['peer_id'])
        cut._participant_fences();cut._check_current()
        raw=S.CPU_FAA_SEED_REQUEST.encode(dict(v=2,kind='cpu-faa-seed',name=body['name']))
        auth=transport.signer.sign('Ack',raw)
        with transport.wire.scope(deadline=end,cancel=cancel,peer_id=body.get('peer_id')):
            reply=transport.wire.call('DynPublication','Ack',auth,raw)
        if reply.status==D.REFUSED_AUTH:
            cut._participant_fences();cut._check_current()
            return dict(available=False)
        require(reply.status==D.OK,reply.status)
        result=cbor.decode(reply.body)
        require(set(result)=={'raw','parent','record','metadata'},D.REFUSED_BINDING)
        metadata=S.FAA_STATE_METADATA.decode(envelope.verify('faa-state',result['metadata'],
            lambda kid:fleet.reads.keeper.trust.control_service_key(run['lineage_id'],kid)).body_bytes)
        require(metadata['name']==body['name'] and metadata['version']==0
            and S.binding_of(metadata)==S.binding_of(run)
            and ids.cid(result['raw'])==metadata['state_cid']
            and ids.sha256(result['raw'])==metadata['state_digest'],D.REFUSED_DIGEST)
        cut._participant_fences();cut._check_current()
        return dict(available=True,bundle=result)
    except DynError as exc:
        if exc.status in (D.REFUSED_DEADLINE,D.UNKNOWN_COMMIT) and time.monotonic()<deadline:
            # An unknown outcome of this pure query is unavailable input;
            # no mutation, durable handle or ambiguous effect exists here.
            raise DynError(D.RETRY_UNAVAILABLE,'original CPU FAA preparation query unavailable') from None
        raise


def cpu_subject_measurement(fleet):
    learner = fleet.learner
    subject = next((row for row in learner.run_object['cpu_execution']['subjects']
                    if row['participant_id'] == learner.pid), None)
    require(subject is not None, D.REFUSED_AUTH)
    signed = envelope.verify('cpu-execution-measurement', subject['measurement'], subject['node_pubkey'])
    return subject, S.CPU_EXECUTION_MEASUREMENT.decode(signed.body_bytes)


def supervisor_faa(fleet,op,body,*,deadline,cancel):
    """Independent accepted identity, shared exact Get, and physical receipts."""
    from mesh.runtime.fleet_faa_read import read_exact, verify_copies
    run = fleet.learner.run_object
    L.check(run)
    trained=op in ('CpuFaaTrainedSnapshot','CpuFaaTrainedInstalled')
    installed=op in ('CpuFaaInstalled','CpuFaaTrainedInstalled')
    if trained:L.work_policy(run)
    paired=trained and not installed and body.get('opening') is True
    require(set(body) == ({'name','raw'} if installed else {'name','opening'} if paired else {'name'}),D.REFUSED_BINDING)
    name = body['name']
    require(name in ('indexer','router'),D.REFUSED_BINDING)
    budget = ReadBudget(deadline,cancel)
    budget.check()
    cut_end = deadline
    if trained and installed:
        # Building the accepted cut can itself wait for native adoption.
        # Keep time for this report's authenticated reply before starting
        # that first read. The returned cut retains the same shorter end.
        start = time.monotonic()
        cut_end = start + max(0, deadline - start) * .8
    try:
        cut = fleet.reads.cut(deadline=cut_end, cancel=cancel)
    except DynError as exc:
        if trained and installed and exc.status == D.REFUSED_DEADLINE and cut_end <= time.monotonic() < deadline:
            budget.check()
            _, measurement = cpu_subject_measurement(fleet)
            now = time.time_ns() // 1_000_000
            if measurement['not_before_unix_ms'] <= now < measurement['expiry_unix_ms']:
                raise DynError(D.RETRY_UNAVAILABLE, 'canonical FAA install cut unavailable') from None
        raise
    if trained:
        from mesh.runtime.fleet_cpu_capture import _live_cut
        from mesh.runtime.cpu_trained_source import _TargetBudget
        _live_cut(cut)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
        subject,measurement=cpu_subject_measurement(fleet)
        member=cut.current_participant(fleet.learner.pid).value
        require(S.binding_of(measurement) == cut.binding
            and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
                (fleet.learner.pid,fleet.learner.inc,run['execution_profile'])
            and (member['node_pubkey'],member['capacity_class'],member['package_digest']) ==
                (subject['node_pubkey'],measurement['capacity_class'],measurement['package_digest']),D.REFUSED_BINDING)
        # A canonical FAA version is immutable history. It cannot extend the
        # receiver's original signed CPU lifetime, including a retained report.
        source_expiry=measurement['expiry_unix_ms']
        now=time.time_ns()//1_000_000
        require(measurement['not_before_unix_ms'] <= now < source_expiry,D.REFUSED_DEADLINE)
        deadline=min(deadline,cut.budget.deadline,time.monotonic()+(source_expiry-now)/1000)
        budget=_TargetBudget(deadline,cancel,source_expiry)
        cut.budget=_TargetBudget(deadline,cut.budget.cancel,source_expiry)
    # The original full phase proof and exact transfer share ONE current
    # cut and original query allocation. Neither a previous phase nor an
    # unchanged-head wake supplies permission for this new read.
    opening=fleet._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut) if paired else None
    if paired:
        require(opening['run_status']=='TRAINING' and opening['proof']
            and opening['source_head_cid']==cut.head_cid,D.REFUSED_STATE)
    def paired_response(value):
        if paired:value.update(opening=opening,source_head_cid=cut.head_cid)
        if trained and value.get('available') is True:
            value['source_expiry_unix_ms']=source_expiry
        return value
    try:row = cut.record('services','faa/'+name,S.FAA_RECORD_V2)
    except DynError as exc:
        if exc.status != D.REFUSED_STATE:raise
        cut._check_current();budget.check()
        return paired_response(dict(available=False))
    record = row.value
    version,term=(1,2) if trained else (0,1)
    if trained and record['version'] == 0:
        cut._check_current();budget.check()
        return paired_response(dict(available=False))
    require((record['version'],record['term'],record['settlement']) == (version,term,'canonical'),D.REFUSED_PREDECESSOR)
    # A trained snapshot already reserves its reply before reading the accepted
    # cut. The install report bounds only its pre-signature Get here.
    get_end = deadline
    if trained and installed:
        start = time.monotonic()
        get_end = start + max(0, deadline - start) * .8
    try:
        header, raw = read_exact(fleet, cut, record, deadline=get_end, cancel=cancel)
    except DynError as exc:
        if exc.status == D.REFUSED_DEADLINE and get_end <= time.monotonic() < deadline:
            budget.check()
            raise DynError(D.RETRY_UNAVAILABLE, 'canonical FAA Get unavailable') from None
        raise
    if not trained:
        require(raw == L.faa_seed(run,name,cut.blob),D.REFUSED_DIGEST,
            'full received FAA seed differs from independent original recipe')
    else:
        proposal=S.CPU_FAA_ROUND_PROPOSAL.decode(cut.blob(record['proposal_cid']))
        require((proposal['name'],proposal['version'],proposal['parent_cid'],proposal['state_cid'],proposal['accepted_set_cid']) ==
            (name,1,record['source_cid'],record['state_cid'],record['accepted_set_cid']),D.REFUSED_BINDING)
        aggregate=cut.record('services','aggregation/'+name+'/1',S.FAA_AGGREGATION_SET)
        require(ids.cid(aggregate.raw) == proposal['aggregation_cid']
            and any(e['weight'] > 0 for e in aggregate.value['entries']),D.REFUSED_RECEIPT)
    FaaSnapshot(name,raw)
    verify_copies(cut, record, raw)
    outcome = cut.record('services',f'faa-outcome/{name}/{version}',S.FAA_OUTCOME_V2).value
    require(all(outcome[k] == record[k] for k in ('name','version','round','cohort_digest',
        'proposal_cid','proposal_digest','source_cid','dependencies','accepted_set_cid',
        'accepted_set_digest','accepted_count','settlement'))
        and outcome['accepted_count'] == (len(run['cpu_execution']['subjects']) if trained else 0)
        and outcome['excluded_count'] == 0,D.REFUSED_RECEIPT)
    cut._participant_fences();cut._check_current();budget.check()
    if installed:
        require(body['raw'] == raw,D.REFUSED_DIGEST,'complete local FAA readback differs')
        if trained:
            from mesh.runtime.cpu_faa_install_evidence import retain
            retain(fleet,cut,name,row.raw,header['metadata'],raw,deadline=deadline,cancel=cancel)
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        from mesh.runtime.cpu_faa_install_evidence import ensure_install_table
        db = fleet.journal.db
        table = 'trainer_cpu_faa_trained_install' if trained else 'trainer_cpu_faa_install'
        expected_row = (row.raw, ids.sha256(raw))
        lookup = 'SELECT record,state_digest FROM '+table+' WHERE name=?'
        with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
                db, min(deadline, cut.budget.deadline), cut.budget.cancel) as execute:
            cut._participant_fences();cut._check_current();budget.check()
            ensure_install_table(execute, table, 'name TEXT PRIMARY KEY,record BLOB NOT NULL,state_digest BLOB NOT NULL')
            prior = execute(lookup, (name,)).fetchone()
            if prior is None:
                # Two open connections can both observe an absent row. Only
                # the bytes that actually won the insert can confirm this report.
                execute('INSERT OR IGNORE INTO '+table+' VALUES (?,?,?)', (name, *expected_row))
                prior = execute(lookup, (name,)).fetchone()
            require(prior == expected_row, D.PAYLOAD_FORK)
        result=dict(record_digest=ids.sha256(row.raw),state_digest=ids.sha256(raw),source_head_cid=cut.head_cid)
        # Retention preserves an exact past observation. The write and result
        # construction still spend this query's original current source and
        # allocation; retained history cannot authorize a stale success.
        from mesh.runtime.committed_reads import ReadBudget as ReportBudget
        cut._participant_fences();cut._check_current();ReportBudget(deadline,cancel).check()
        return result
    return paired_response(dict(available=True,raw=raw,record=row.raw,source_head_cid=cut.head_cid))


class FaaSeedPublication(InitialPublication):
    def prepare_action(self):
        super().prepare_action()
        peer = self._action()[2]
        if peer is not None:
            # Wait for original signed input BEFORE checking the receiving
            # authorization horizon. No mutation identity or budget exists.
            self.preparation_head(peer)

    def preparation_head(self,peer):
        from mesh.runtime.fleet_cpu_window import await_preparation_head
        require(type(peer) is bytes,D.NOT_IN_RELAY_SET)
        return await_preparation_head(self.fleet,self.run,require_transition=True)

    def preparation_target(self,peer):
        # Source authorization can advance adoption. Keep the final full
        # paired proof AFTER it, without another head-pacing wait that could
        # exhaust the just-checked original E/N lease horizons.
        from mesh.runtime.fleet_cpu_window import current_physical_target
        return current_physical_target(self.fleet,self.run,peer,all_current=True)

    def preparation_input(self,kind,body,peer):
        # Trained admission/round subclasses have different original sources;
        # a version-zero seed query cannot supply their authorization input.
        if type(self) is not FaaSeedPublication:return
        require(not self.value['pending'] and not self.value['deadline'],D.UNKNOWN_COMMIT)
        from mesh.runtime.join_provider import READ_TRANSIENTS
        while True:
            opening_phase(self.fleet,self.run)
            request=dict(name=self.name,**({} if peer is None else dict(peer_id=peer)))
            try:
                deadline=time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000
                result=self.fleet.client.request('CpuFaaSeedAuthority',request,deadline=deadline)
            except DynError as exc:
                if self.fleet.client.endpoint.cancel.is_set() or exc.status not in (*READ_TRANSIENTS,D.REFUSED_PREDECESSOR):raise
            else:
                if result['available']:
                    require(not self.value['bundle'] or result['bundle']==self.value['bundle'],D.PAYLOAD_FORK,
                        'fresh original seed authorization names different immutable bytes')
                    return
            time.sleep(.05)

    def __init__(self,fleet,owner,path,name):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.fleet,self.owner,self.run,self.name = fleet,owner,owner.backend.run,name
        L.check(self.run)
        self.journal = OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial (id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            old = self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value = None if old is None else cbor.decode(old[0])
            if self.value is not None:require(self.value['run'] == S.RUN_OBJECTS.encode(self.run)
                and self.value['name'] == name,D.PAYLOAD_FORK)
        except BaseException:self.journal.close();raise

    def initialize(self,observation):
        if self.value is not None:return
        from mesh.runtime.fleet_cpu_window import await_genesis
        await_genesis(self.fleet,self.run)
        peers = [e['peer_id'] for e in observation['relays']['entries']]
        require(len(set(peers)) == len(peers) and 2 <= len(peers) <= 7,D.REFUSED_RECEIPT)
        self.value = dict(run=S.RUN_OBJECTS.encode(self.run),name=self.name,peers=peers,
            index=0,bundle={},receipts=[],pending=b'',deadline=b'',reply=b'')
        self.save()

    def _action(self):
        v = self.value
        i,n = v['index'],len(v['peers'])
        if i == 0:return 'seed',dict(v=2,kind='cpu-faa-seed',name=self.name),None
        bundle = v['bundle']
        if i <= n:return 'upload',dict(kind='faa-state',metadata=bundle['metadata'],payload=bundle['raw']),v['peers'][i-1]
        if i <= n+2:return 'ack',dict(kind='faa-state',metadata=bundle['metadata']),v['peers'][i-n-1]
        if i == n+3:return 'import',dict(v=2,kind='cpu-faa-import',name=self.name,
            metadata=bundle['metadata'],receipts=v['receipts']),None
        return None

    def consume_reply(self,kind,body,reply):
        self.observe_phase()
        if kind != 'seed':return
        bundle = cbor.decode(reply['body'])
        metadata = S.FAA_STATE_METADATA.decode(envelope.open_envelope(bundle['metadata'])['body'])
        require(metadata['name'] == self.name and metadata['version'] == 0
            and S.binding_of(metadata) == S.binding_of(self.run)
            and ids.cid(bundle['raw']) == metadata['state_cid']
            and ids.sha256(bundle['raw']) == metadata['state_digest'],D.REFUSED_DIGEST)
        FaaSnapshot(self.name,bundle['raw'])
        require(not self.value['bundle'] or self.value['bundle'] == bundle,D.PAYLOAD_FORK)
        self.value['bundle'] = bundle
        self.save()

    def observe_phase(self):
        # A real phase source precedes/ends each completed seed action. This
        # is necessary state validation as well as the original watchdog's
        # evidence that this live rank is doing opening protocol work.
        opening_phase(self.fleet,self.run)


def prepare_cpu_faa_seeds(fleet,owner,*,state_dir):
    run = owner.backend.run
    L.check(run)
    if fleet.client.context['participant_id'] != run['cpu_ownership']['initial_holder']:return {}
    result = {}
    for name in ('indexer','router'):
        opening_phase(fleet,run)
        workflow = FaaSeedPublication(fleet,owner,Path(state_dir)/f'cpu-faa-{name}.sqlite',name)
        try:
            # A durable workflow already has its original recipients. Resolve
            # its retained handles directly; never enter a new preparation
            # wait before an existing pending mutation.
            observation = current_relays(fleet, run) if workflow.value is None else None
            workflow.publish(observation)
            value = workflow.value
            result[name] = dict(state_digest=ids.sha256(value['bundle']['raw']).hex(),
                metadata_digest=ids.sha256(value['bundle']['metadata']).hex(),
                receipt_digests=[ids.sha256(raw).hex() for raw in value['receipts']])
        finally:workflow.close()
    return result


def install_cpu_faa_seeds(fleet,owner):
    """Physical exact install/readback under the original CPU model lock."""
    from mesh.runtime import indexer_faa,router_faa
    run = owner.backend.run
    L.check(run)
    result = {}
    for name in ('indexer','router'):
        end = time.monotonic()+run['timing']['T_ready']/1000
        while True:
            require(time.monotonic() < end,D.REFUSED_DEADLINE)
            opening_phase(fleet,run)
            try:observed = fleet.client.request('CpuFaaSnapshot',dict(name=name))
            except DynError as exc:
                if exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_STALE,D.HEAD_BELOW_FLOOR):raise
                time.sleep(.1);continue
            if observed['available']:break
            time.sleep(.2)
        kernel = indexer_faa if name == 'indexer' else router_faa
        with owner.backend._lock:
            require(owner.backend.steps == 0,D.REFUSED_STATE)
            state = kernel.decode_state(observed['raw'])
            require(kernel.encode_state(state) == observed['raw'],D.REFUSED_DIGEST)
            if not hasattr(owner.backend,'faa_states'):owner.backend.faa_states = {}
            owner.backend.faa_states[name] = state
            if run['cpu_lifecycle'] != L.POLICY:
                readback = kernel.encode_state(owner.backend.faa_states[name])
                result[name] = report_install(fleet,run,'CpuFaaInstalled',dict(name=name,raw=readback))
    if run['cpu_lifecycle'] == L.POLICY:
        from mesh.runtime.cpu_faa_capture import CpuFaaCapture
        with owner.backend._lock:
            require(not hasattr(owner.backend,'faa_capture'),D.REFUSED_STATE)
            owner.backend.faa_capture=CpuFaaCapture(owner.backend,owner.backend.faa_states)
        for name in ('indexer','router'):
            with owner.backend._lock:
                # The report measures the complete installed state AND the
                # actual parameters that subsequent backward passes will use.
                readback=owner.backend.faa_capture.model.readback(name)
                result[name]=report_install(fleet,run,'CpuFaaInstalled',dict(name=name,raw=readback))
    return result
