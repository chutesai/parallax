"""First trained CPU publication and full exact-state install in actual ranks.

The source preview only prepares numerical bytes. It cannot authorize a fold,
READY, training or departure. The real E consumer repeats T2/T5/full numerical
verification in the publication CAS, under the ORIGINAL signed deadline.
"""
import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from contextlib import ExitStack,closing,contextmanager,nullcontext
from fractions import Fraction
from itertools import islice
from pathlib import Path

from mesh.control import schema as S
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.cpu_trained_fold import with_intake
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_replica_publication import ReplicatedPublication
from mesh.runtime.fleet_cpu_window import await_source_successor as _await_e2_successor
from mesh.runtime.fleet_cpu_capture import verify_capture, stage_capture, captured_trained
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


class CpuOwnerPipeline:
    """Concrete supervisor mount; availability is separate from authorization."""
    operations = frozenset(('CpuFoldCandidate','CpuTrainedObserve','CpuTrainedSnapshot','CpuTrainedInstalled'))
    def __init__(self,fleet):
        run = fleet.learner.run_object
        C.seal(run)
        require('cpu_ownership' in run and run['cpu_execution']['v'] == 2
            and any(s['participant_id'] == fleet.learner.pid for s in run['cpu_execution']['subjects']),D.REFUSED_POLICY)
        require(callable(getattr(fleet.reads,'cut',None)) and callable(fleet.owner.prepare_frame),D.RETRY_UNAVAILABLE)
        self.fleet = fleet

    def request(self,op,body,*,deadline,cancel):
        require(op in self.operations,D.REFUSED_BINDING)
        return supervisor_trained(self.fleet,op,body,deadline=deadline,cancel=cancel)


def source_for(fleet,cut):
    from mesh.control.services.cpu_ownership import CpuOwnership
    from mesh.runtime.cpu_trained_screen import CpuTrainedScreenSource
    run = cut._run
    anchors = fleet.learner.session.anchors
    policy = E.OwnerPolicy.authenticate(cut.blob(cut._head['run_object_cid']),
        cbor.decode(cut.blob(run['route_map_cid'])),root_pubkey=anchors.root_pubkey,
        cluster_genesis_env=anchors.cluster_genesis_env,control_service_cert_env=anchors.control_service_cert_env,
        now_ms=time.time_ns()//1_000_000,capability_limits=cut.blob(run['capability_limits']),
        cluster_map=cbor.decode(cut.blob(run['cluster_map_cid'])),
        cluster_geneses=cut.blob(run['cluster_geneses_cid']) if 'cluster_geneses_cid' in run else None)
    ownership = CpuOwnership(run,owner_policy=policy,read_blob=cut.blob)
    return CpuTrainedScreenSource(run,ownership=ownership,fetch=cut.blob)


def _fold_pages(fleet,*,deadline,cancel):
    # Keep every original lazy-property/closed check inside the caller's
    # allocation, including the constructor's existing journal lock.
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        return fleet.state_pages


def _check_trained_steps(state, run):
    # Only the optimizer boundary is needed after full slot validation.
    slots, _ = C.validate(state, run)
    require(all(slot['optimizer_steps']['steps'] == S.cpu_qualification_steps(run) for slot in slots.values()), D.REFUSED_STATE)


@contextmanager
def _refresh_replica_floor(fleet, cut):
    try:
        yield
    except DynError as exc:
        if exc.status == D.HEAD_BELOW_FLOOR:
            # The failed cut always refuses. If still locally current, fetch
            # the native head for the next independently authenticated read.
            cut._check_current()
            fleet._refresh_target_head(deadline=cut.budget.deadline, cancel=cut.budget.cancel)
            cut.budget.check()
        raise


def supervisor_trained(fleet,op,body,*,deadline,cancel):
    from mesh.control.services.genesis_producers import GenesisProducers
    run = fleet.learner.run_object
    C.seal(run)
    require('cpu_ownership' in run,D.REFUSED_POLICY)
    keys = {'model','range_ids'} if op == 'CpuFoldCandidate' else {'model'} if op == 'CpuTrainedInstalled' else set()
    require(type(body) is dict,D.REFUSED_BINDING)
    fold_inputs = op == 'CpuTrainedObserve' and body.get('fold_inputs') is True
    if fold_inputs:
        require(run.get('cpu_lifecycle',{}).get('v') == 2,D.REFUSED_POLICY)
        keys = {'fold_inputs'}
    install_preflight = op == 'CpuTrainedSnapshot' and body.get('install_preflight') is True
    if install_preflight:
        require(run.get('cpu_lifecycle',{}).get('v') == 2 and S.cpu_qualification_steps(run) == 4,
            D.REFUSED_POLICY)
        keys = {'install_preflight'}
    require(set(body) == keys,D.REFUSED_BINDING)
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    # ACTIVE E2 preparation has the same original CPU lifetime as a later
    # handoff target. Live membership and historical G work cannot extend it.
    from mesh.runtime.fleet_cpu_capture import _live_cut
    from mesh.runtime.cpu_trained_source import _TargetBudget
    _live_cut(cut)
    subject = next((s for s in run['cpu_execution']['subjects'] if s['participant_id'] == fleet.learner.pid),None)
    require(subject is not None,D.REFUSED_AUTH)
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'],subject['node_pubkey']).body_bytes)
    member = cut.current_participant(fleet.learner.pid).value
    require(S.binding_of(measurement) == cut.binding
        and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
            (fleet.learner.pid,fleet.learner.inc,run['execution_profile'])
        and (member['node_pubkey'],member['capacity_class'],member['package_digest']) ==
            (subject['node_pubkey'],measurement['capacity_class'],measurement['package_digest']),D.REFUSED_BINDING)
    source_expiry = measurement['expiry_unix_ms']
    now = time.time_ns()//1_000_000
    require(measurement['not_before_unix_ms'] <= now < source_expiry,D.REFUSED_DEADLINE)
    deadline = min(deadline,cut.budget.deadline,time.monotonic()+(source_expiry-now)/1000)
    cut.budget = _TargetBudget(deadline,cut.budget.cancel,source_expiry)
    own = cut.ownership(0).value
    head = cut.head(0)
    current_state = None
    if (own['holder_pid'],own['holder_inc'],own['term'],own['state']) != (
            run['cpu_ownership']['initial_holder'],1,1,'ACTIVE'):
        # T13 can overtake the peer's E2 install. It pins the SAME committed
        # E bytes, but is not an opening/ACTIVE authorization. Only the exact
        # current target may read/report them through the full I/E verifier.
        require(op != 'CpuFoldCandidate',D.REFUSED_TERM)
        require((head.value['term'],head.value['fold_seq']) == (1,2),D.REFUSED_PREDECESSOR)
        from mesh.runtime.cpu_trained_source import current_target_state
        current_state,_,deadline,source_expiry = current_target_state(fleet.reads,cut,deadline=deadline)
    if op == 'CpuTrainedObserve':
        require(head.value['term'] == 1 and head.value['fold_seq'] in (1,2),D.REFUSED_PREDECESSOR)
        extra = {}
        if fold_inputs:
            from mesh.control.services.cpu_screen import KEY
            require(current_state is None and own['holder_pid'] == fleet.learner.pid
                and head.value['fold_seq'] == 1,D.REFUSED_TERM)
            # T58 commits the owner screen and its cursor in the same
            # destination transaction. A service-partition copy cannot supply
            # either of these inputs for the owner.
            present = [('ownership','0',key) in cut._rows for key in (KEY,'source/'+KEY)]
            require(present[0] == present[1],D.REFUSED_RECEIPT)
            if present[0]:
                source_for(fleet,cut).from_cut(cut)
            else:
                fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
            extra['fold_inputs_ready'] = present[0]
        relays = cut.relay_set() if own['holder_pid'] == fleet.learner.pid and head.value['fold_seq'] == 1 else {}
        cut._check_current()
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
        return dict(own=cbor.encode(own),head=head.raw,relays=relays,source_head_cid=cut.head_cid,
            source_expiry_unix_ms=source_expiry,**extra)
    if op == 'CpuFoldCandidate':
        require(own['holder_pid'] == fleet.learner.pid and head.value['fold_seq'] == 1,D.REFUSED_TERM)
        # All actual ranks must reach their original G boundary before E can
        # advance the common base. No local progress marker supplies this.
        for subject in run['cpu_execution']['subjects']:
            require(('grants','0',f'cpu-progress/{subject["participant_id"]}/1') in cut._rows,D.RETRY_UNAVAILABLE,
                'all original CPU participants must complete their G boundaries')
            progress = cut.record('grants',f'cpu-progress/{subject["participant_id"]}/1',S.CPU_WORK_PROGRESS).value
            require(progress['capture_seq'] == S.cpu_qualification_steps(run),D.RETRY_UNAVAILABLE)
        raw = _fold_pages(fleet,deadline=deadline,cancel=cancel).assemble(
            body['model'],block=0,deadline=deadline,cancel=cancel)
        descriptor = P.descriptor_schema(run).decode(body['model'])
        captured = load_block(raw,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],
            state_type=BlockInstallState)
        report = verify_capture(cut,captured,body['range_ids'])
        snapshot = source_for(fleet,cut).from_cut(cut)
        from mesh.control.services.reputation import REPUTATION_RECORD, _reputation_factor
        from mesh.runtime.aggregation.robust import terminal_merge_weight
        admission = snapshot.admission
        reputation = Fraction(0,1)
        if run['weight_mode'] != 'reputation':reputation = _reputation_factor(run['weight_mode'],None,None)
        elif snapshot.reputation is not None:
            row = REPUTATION_RECORD.decode(snapshot.reputation)
            require(row['policy_cid'] == ids.cid(cbor.encode(run['aggregation_policy'])),D.REFUSED_POLICY)
            reputation = _reputation_factor('reputation',row['score_num'],row['score_den'])
        if snapshot.ejected:reputation = Fraction(0,1)
        weight = terminal_merge_weight(report['productive_unmasked_tokens'],Fraction(1,1),
            Fraction(int(admission.eligible(time.time_ns()//1_000_000, run_object=run)),1),reputation)
        # A zero-weight preview must not cause a trained backend to install an
        # older optimizer boundary. No contribution is signed before eligibility.
        if weight == 0:
            cut._participant_fences();cut._check_current()
            return dict(weight=0,model=b'',capture=report,source_head_cid=cut.head_cid)
        output = with_intake(captured,run,[dict(stream_id=fleet.learner.pid,seq=1)])
        model,pages = P.prepare(output.to_bytes(),run_object=run,block=0,term=1,fold_seq=2)
        with cut.budget.locked(fleet._lock):
            scope = dict(owner='fold', model=model) if P.policy(run)['v'] >= 2 else {}
            _fold_pages(fleet,deadline=deadline,cancel=cancel).stage_pages(
                pages, deadline=deadline, cancel=cancel, **scope)
        cut._participant_fences();cut._check_current()
        return dict(weight=weight,model=model,capture=report,source_head_cid=cut.head_cid)
    require((head.value['term'],head.value['fold_seq']) == (1,2),D.REFUSED_PREDECESSOR)
    def bounded_pages():
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline,cancel)
        # Preserve EACH original lazy property/closed check. Its constructor
        # uses this same journal, so both original waits spend this request.
        with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
            return fleet.state_pages
    if op == 'CpuTrainedSnapshot':
        def prepare_snapshot(reader):
            state, head_bytes = ((current_state, head.raw) if current_state is not None
                else CpuOwnerState.committed_source(reader, run))
            _check_trained_steps(state, run)
            reader.budget.check()
            model, pages = P.prepare(state.to_bytes(), run_object=run, block=0, term=1, fold_seq=2)
            reader.budget.check()
            return head_bytes, model, pages

        if install_preflight:
            # Reopen the committed E2 bytes and discover displaced replicas
            # concurrently, before staging any page or returning permission
            # for the resident swap. The report still reads every replica
            # again after its independent physical readback.
            from mesh.runtime.accepted_cut_export import prepare_with_replica_reads
            with _refresh_replica_floor(fleet, cut):
                prepared, _ = prepare_with_replica_reads(cut, prepare_snapshot, worker_name='e2-model')
            head_bytes, model, pages = prepared
        else:
            head_bytes, model, pages = prepare_snapshot(cut)
        # Page validation reads immutable bytes. Protect the live supervisor
        # from the first journal read through the original durable transaction.
        store = fleet.state_pages_for(deadline=deadline, cancel=cancel)
        custody = dict(owner='install', model=model) if P.policy(run)['v'] >= 2 else {}
        store.stage_pages(pages, deadline=deadline, cancel=cancel, **custody, write_scope=fleet.live_journal(cut.budget))
        with fleet.live_journal(cut.budget):
            cut._check_current()
            return dict(model=model,head=head_bytes,source_head_cid=cut.head_cid,
                source_expiry_unix_ms=source_expiry)
    require(op == 'CpuTrainedInstalled',D.RECORD_REJECTED)
    # Seven exact native refusals on the same old floor can otherwise
    # reconstruct two complete 25-page models on every attempt. A previous
    # refusal is only a scheduling hint. A new cut ignores it. On this
    # same cut, ask the actual refusing peer before spending the page IO.
    hint = fleet._last_e2_replica_refusal
    if hint is not None and hint[0] == cut.head_cid:
        with _refresh_replica_floor(fleet, cut):
            cut.current_relays([hint[1]], exact=True)

    raw = fleet.assemble_state_pages(body['model'], block=0, budget=cut.budget)
    descriptor = P.descriptor_schema(run).decode(body['model'])
    state = load_block(raw,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],
        state_type=BlockInstallState)
    _check_trained_steps(state, run)
    if current_state is None:
        GenesisProducers(fleet.reads).validate_installed_state(cut,state)
    else:
        require(state.to_bytes() == current_state.to_bytes(),D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current()
    require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    report = dict(head_digest=ids.sha256(head.raw),state_digest=state.state_digest,source_head_cid=cut.head_cid)
    from mesh.runtime.fleet_state_transfer import _bounded_statements
    db = fleet.journal.db
    with fleet.live_journal(cut.budget), cut.budget.locked(fleet.journal.lock), _bounded_statements(
            db, cut.budget.deadline, cut.budget.cancel) as execute:
        cut._participant_fences();cut._check_current()
        lookup = 'SELECT state_digest FROM trainer_cpu_trained_install WHERE head_digest=?'
        key = (report['head_digest'],)
        exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_trained_install'").fetchone()
        old = execute(lookup, key).fetchone() if exists else None
        if old is not None:
            require(old[0] == report['state_digest'],D.PAYLOAD_FORK)
        else:
            # The row may appear on another connection before this writer wins.
            execute('BEGIN IMMEDIATE')
            try:
                cut._participant_fences();cut._check_current()
                execute('CREATE TABLE IF NOT EXISTS trainer_cpu_trained_install '
                    '(head_digest BLOB PRIMARY KEY,state_digest BLOB NOT NULL,report BLOB NOT NULL)')
                execute('INSERT OR IGNORE INTO trainer_cpu_trained_install VALUES (?,?,?)',
                    (report['head_digest'],report['state_digest'],cbor.encode(report)))
                winner = execute(lookup, key).fetchone()
                require(winner is not None and winner[0] == report['state_digest'],D.PAYLOAD_FORK)
                cut._participant_fences();cut._check_current()
                execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
        cut._participant_fences();cut._check_current()
    from mesh.runtime.cpu_install_evidence import retain
    with _refresh_replica_floor(fleet, cut):
        from mesh.participant.relay_reads import ExactRelayFloorMismatch
        try:
            retain(fleet,cut,state,deadline=deadline,cancel=cancel)
        except ExactRelayFloorMismatch as exc:
            if S.cpu_qualification_steps(run) == 4:
                fleet._last_e2_replica_refusal = (cut.head_cid, exc.peer_id)
            raise
    # The full post-comparison native export above remains mandatory even
    # when the scheduling probe succeeded. Concurrent hints grant no rights.
    if hint is not None and fleet._last_e2_replica_refusal == hint:
        fleet._last_e2_replica_refusal = None
    with fleet.live_journal(cut.budget):
        store = bounded_pages()
        store.forget(body['model'], owner='install', budget=cut.budget)
        if P.policy(run)['v'] >= 2 and fleet.learner.pid == run['cpu_ownership']['initial_holder']:
            store.finish_e2_publication(cut.budget)
    # Page cleanup follows the durable report/evidence. Those historical
    # bytes cannot turn an ended caller or superseded source into success.
    from mesh.runtime.committed_reads import ReadBudget as CompletionBudget
    CompletionBudget(min(deadline,cut.budget.deadline),cancel).check()
    cut._participant_fences();cut._check_current()
    return report


def _fresh_contribution_checkpoint(fleet, run, *, before_closing_read=None):
    from mesh.runtime.accepted_cut_export import checkpoint
    from mesh.runtime.fleet_cpu_faa_packet import _await_context_head, checked_preflight_head, training_read

    # Avoid physical reads for a head already outside the original issue
    # window. The independent closing read still authenticates the exact
    # source and its age after all replicas reply.
    max_age = run['limits']['rpc_submit_deadline_ms'] // 2

    def current_head(after=None):
        if after is None:
            observed = training_read(fleet, run, 'OwnerHead', {})
            require(type(observed) is dict and set(observed) == {'head'}, D.REFUSED_BINDING)
            raw = observed['head']
        else:
            # The waiting RPC returns its current signed floor after the
            # closing learner check. Spend its remaining issue window now.
            raw = _await_context_head(fleet, run, after)
        head = checked_preflight_head(fleet, run, raw)
        age = time.time_ns() // 1_000_000 - head['time_unix_ms']
        return ids.cid(raw), 0 <= age <= max_age

    head_cid, fresh = current_head()
    while True:
        if fresh:
            source = checkpoint(fleet)
        elif S.cpu_qualification_steps(run) == 4:
            from mesh.runtime.accepted_cut_export import checkpoint_after
            head_cid, source = checkpoint_after(fleet, head_cid)
            if source is None:
                continue
        else:
            head_cid, fresh = current_head(after=head_cid)
            continue
        if before_closing_read is not None:
            before_closing_read()
        head_cid, fresh = current_head()
        if fresh and head_cid == source['head_cid']:
            return source


def _fold_page_cids(run, descriptor):
    desc = P.describe(descriptor, run_object=run, block=0, term=1, fold_seq=2)
    require(desc is not None, D.REFUSED_BINDING)
    return tuple(dict.fromkeys(desc['page_cids']))


def _read_fold_pages(fleet, cids, deadline, paired):
    from mesh.runtime.fleet_state_transfer import paired_page_reader

    def read_one(cid):
        return fleet.client.request('StatePageRead', dict(cid=cid), deadline=deadline)['raw']

    reader = nullcontext(read_one)
    if paired:
        budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
        reader = paired_page_reader(fleet, dict(page_cids=list(cids)), budget)
    pages = {}
    with reader as fetch:
        for cid in cids:
            raw = fetch(cid)
            require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
            pages[cid] = raw
    return pages


class _SettledContributionPages:
    """The original donor has retired every page receipt for this model and work cohort."""
    def __init__(self, workflow):
        self.fleet = workflow.fleet
        self.inputs = (workflow.input_model, workflow.model, tuple(workflow.ranges))

    @contextmanager
    def open(self, fleet, run, inputs, ready_deadline):
        from mesh.runtime.fleet_cpu_faa_packet import training_abort_scope

        require(fleet is self.fleet and inputs == self.inputs, D.PAYLOAD_FORK)
        closed = Future()
        stopped = Event()

        def read():
            with training_abort_scope(lambda: require(not stopped.is_set(), D.RETRY_UNAVAILABLE)):
                return _fresh_contribution_checkpoint(fleet, run, before_closing_read=closed.result)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2-preparation') as worker:
            proof = worker.submit(read)
            try:
                yield closed, proof
            finally:
                stopped.set()
                if not closed.done():
                    closed.set_exception(DynError(D.RETRY_UNAVAILABLE, 'final fold preparation stopped'))


class TrainedPublication(ReplicatedPublication):
    """Original action journal and physical two-copy protocol, after real G.

    Input/output state pages are copied BEFORE the contribution is signed.
    Every subsequent packet/frame/ACK/import/publish action retains that ONE
    original five-second signed budget; no retry can move either deadline.
    """
    scalar_layout = 'cpu-trained-pages-v1'
    replicated_pages_layout = 'cpu-trained-replicated-pages-v2'
    layout = 'cpu-trained-replicas-v3'

    def prepare_action(self):
        if 'cpu_lifecycle' not in self.run:return super().prepare_action()
        from mesh.runtime.fleet_cpu_faa_packet import training_observation
        training_observation(self.fleet,self.run)

    def preparation_target(self,peer):
        if 'cpu_lifecycle' not in self.run:return super().preparation_target(peer)
        from mesh.runtime.fleet_cpu_faa_packet import training_target
        return training_target(self.fleet,self.run,peer)

    def prepare_action_inputs(self, kind, body, peer):
        if peer is None or 'cpu_lifecycle' not in self.run:
            return super().prepare_action_inputs(kind, body, peer)
        if isinstance(peer, tuple):
            baseline = None
            if self._page_entry is not None:
                index, targets, baseline = self._page_entry
                require((index, targets) == (self.value['index'], peer), D.PAYLOAD_FORK)
            if (kind == 'upload' and body['kind'] == 'block-state-pages'
                    and self._prepared_page_targets is not None):
                index, targets, proof = self._prepared_page_targets
                require((index, targets) == (self.value['index'], peer), D.PAYLOAD_FORK)
                self._prepared_page_targets = None
                cid, measured, entry_head = proof
                if self._current_page_targets(cid, measured):
                    return
                if (time.monotonic() - measured) * 1000 <= self.run['limits']['rpc_submit_deadline_ms'] // 2:
                    # An aged or superseded target must be measured again.
                    # Keep only this preparation's original signed pacing
                    # baseline. A transition already observed during the
                    # first copy is still a transition for this same batch.
                    baseline = entry_head
            self._verify_replica_targets(peer, baseline_head=baseline)
            return
        # The training pacer opens with the complete phase observation. Its
        # final recipient query verifies TRAINING again at the actual target
        # cut, including when a successor arrives during the first read.
        self.preparation_target(peer)

    def _verify_replica_targets(self, peers, *, baseline_head=None, observe_phase=None):
        from mesh.runtime.fleet_cpu_faa_packet import training_source
        from mesh.runtime.fleet_cpu_window import await_training_head
        await_training_head(self.fleet, self.run, baseline_head=baseline_head, observe_phase=observe_phase)
        source = training_source(self.fleet, self.run, 'OwnerRelays', dict(peer_ids=list(peers), exact=True))
        require(set(source) == {'relays', 'source_head_cid'} and isinstance(source['relays'], list)
            and [entry['peer_id'] for entry in source['relays']] == list(peers), D.NOT_IN_RELAY_SET)
        return source['source_head_cid'], time.monotonic()

    def _current_page_targets(self, cid, measured):
        from mesh.runtime.fleet_cpu_faa_packet import checked_preflight_head, training_read
        from mesh.runtime.fleet_cpu_window import preparation_lifetime
        observed = training_read(self.fleet, self.run, 'OwnerHead', {})
        require(type(observed) is dict and set(observed) == {'head'}, D.REFUSED_BINDING)
        head = checked_preflight_head(self.fleet, self.run, observed['head'])
        now = time.time_ns() // 1_000_000
        require(now < preparation_lifetime(self.fleet, self.run), D.REFUSED_DEADLINE)
        max_age = self.run['limits']['rpc_submit_deadline_ms'] // 2
        return (cid == ids.cid(observed['head']) and 0 <= now - head['time_unix_ms'] <= max_age
            and (time.monotonic() - measured) * 1000 <= max_age)

    def __init__(self,fleet,owner,path,*,input_model,model,range_ids,ready_deadline=None,
                 capture_input_reads=None):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self._opening_contribution = None
        self.fleet,self.owner,self.run = fleet,owner,owner.backend.run
        self.page_layout = (self.layout if 'cpu_lifecycle' in self.run
            and self.run.get('cpu_execution', {}).get('v') == 2 else self.scalar_layout)
        self.journal = OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial (id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            old = self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value = None if old is None else cbor.decode(old[0])
            self.model,self.input_model,self.ranges = model,input_model,range_ids
            if self.value is not None:
                compatible = ((self.layout, self.replicated_pages_layout, self.scalar_layout)
                    if self.page_layout == self.layout else (self.scalar_layout,))
                require(self.value['layout'] in compatible
                    and self.value['run'] == S.RUN_OBJECTS.encode(self.run)
                    and self.value['model'] == model and self.value['input_model'] == input_model
                    and self.value['range_ids'] == range_ids,D.PAYLOAD_FORK)
            input_cids = _fold_page_cids(self.run, input_model)
            cids = dict.fromkeys((*input_cids, *_fold_page_cids(self.run, model)))
            self.pages = {} if capture_input_reads is None else dict(capture_input_reads.result())
            if capture_input_reads is not None:
                require(tuple(self.pages) == input_cids, D.REFUSED_BINDING)
                require(all(ids.cid(raw) == cid for cid, raw in self.pages.items()), D.REFUSED_DIGEST)
            remaining = [cid for cid in cids if cid not in self.pages]
            self.pages.update(_read_fold_pages(fleet, remaining, ready_deadline,
                              ready_deadline is not None and self.page_layout == self.layout))
            self.upload_page_count = len(self.pages)
            self.pages_per_batch = 8*S.BULK_BYTES//(P.policy(self.run)['page_bytes']+4096)
            self._prepared_page_targets = None
            self._page_entry = None
        except BaseException:
            self.journal.close();raise

    def initialize(self,observation):
        if self.value is not None:return
        own = cbor.decode(observation['own'])
        head = E.HEAD.decode(observation['head'])
        require((own['holder_pid'],own['holder_inc'],own['term'],own['state']) ==
            (self.fleet.client.context['participant_id'],1,1,'ACTIVE') and head['fold_seq'] == 1,D.REFUSED_TERM)
        peers = [row['peer_id'] for row in observation['relays']['entries']]
        require(2 <= len(peers) <= 7 and len(peers) == len(set(peers)),D.REFUSED_RECEIPT)
        self.value = dict(layout=self.page_layout,run=S.RUN_OBJECTS.encode(self.run),model=self.model,input_model=self.input_model,
            range_ids=self.ranges,relays=observation['relays'],peers=peers,q='',head=b'',frame=b'',packet=b'',
            signed_deadline=b'',index=0,receipts=[],pending=b'',deadline=b'',reply=b'')
        self.save()

    def _prepare_page_upload(self, pages, deadline):
        from mesh.runtime.fleet_state_transfer import stage_local_pages
        if P.policy(self.run)['v'] < 2:
            return super()._prepare_page_upload(pages, deadline)
        # Shared chunks can belong to both descriptors. Inventory each once
        # and preserve the original Put order, including a mixed final group.
        inputs = set(P.descriptor_schema(self.run).decode(self.input_model)['page_cids'])
        groups = {}
        cids = []
        for raw in pages:
            cid = ids.cid(raw)
            cids.append(cid)
            model = self.input_model if cid in inputs else self.model
            groups.setdefault(model, {})[cid] = raw
        for model, chunks in groups.items():
            stage_local_pages(self.fleet, self.run, model, chunks, deadline, owner='fold')
        return self.fleet.prepare_upload_pages(cids, deadline=deadline)

    def _recipients(self, peers, offset, *, pages=False):
        layout = self.value['layout']
        if layout == self.layout or (pages and layout == self.replicated_pages_layout):
            # Three physical workers per group. Scalar journals may already
            # hold a prepared handle for an individual recipient at any offset.
            require(offset % 3 == 0, D.PAYLOAD_FORK)
            return tuple(peers[offset:offset+3])
        return peers[offset]

    def publish_pages(self, observation, *, opening_page_heads=()):
        """Retain only the original authenticated physical page uploads."""
        self.initialize(observation)
        from mesh.runtime.fleet_cpu_faa_packet import training_abort_scope, training_observation
        entries = {}
        if opening_page_heads and self.value['layout'] == self.layout and self.value['index'] == 0:
            peers = self.value['peers']
            index = 0
            for head in opening_page_heads:
                if index >= self._page_positions():
                    break
                targets = self._recipients(peers, index % len(peers), pages=True)
                entries[index, targets] = index, targets, head
                index += len(targets)
        while (action := self._action(pages_only=True)) is not None:
            v = self.value
            if v['layout'] != self.layout or any(v[key] for key in ('deadline', 'pending', 'reply', 'signed_deadline')):
                self._publish_action(action)
                continue
            next_index = v['index'] + len(action[2])
            current = v['index'], action[2]
            if next_index >= self._page_positions():
                self._page_entry = entries.pop(current, None)
                try:
                    self._publish_action(action)
                finally:
                    self._page_entry = None
                continue
            targets = self._recipients(v['peers'], next_index % len(v['peers']), pages=True)
            # Each later batch begins its own phase observation while the
            # current pair is still outstanding. Its original recipient proof,
            # signing window and physical delivery remain at its own turn.
            if S.cpu_qualification_steps(self.run) == 4:
                upcoming = next_index + len(targets)
                for _ in range(2):
                    if upcoming >= self._page_positions():
                        break
                    recipients = self._recipients(v['peers'], upcoming % len(v['peers']), pages=True)
                    if (upcoming, recipients) not in entries:
                        phase = training_observation(self.fleet, self.run)
                        require(type(phase.get('source_head')) is bytes
                            and ids.cid(phase['source_head']) == phase.get('source_head_cid'), D.REFUSED_DIGEST)
                        entries[upcoming, recipients] = (upcoming, recipients, phase['source_head'])
                    upcoming += len(recipients)
            next_entry = entries.pop((next_index, targets), None)
            stop = Event()

            def verify_next():
                entry_head = next_entry[2] if next_entry is not None else None

                def observe():
                    nonlocal entry_head
                    phase = training_observation(self.fleet, self.run)
                    if entry_head is None:
                        entry_head = phase.get('source_head')
                    return phase

                with training_abort_scope(lambda: require(not stop.is_set(), D.RETRY_UNAVAILABLE)):
                    cid, measured = self._verify_replica_targets(targets, baseline_head=entry_head, observe_phase=observe)
                    return cid, measured, entry_head

            # Only read inputs concurrently. Each page batch still prepares,
            # sends, checks every receipt and retires its own original handle.
            with ThreadPoolExecutor(max_workers=1) as worker:
                proof = worker.submit(verify_next)
                try:
                    self._page_entry = entries.pop(current, None)
                    self._publish_action(action)
                    self._page_entry = None
                    require(v['index'] == next_index, D.PAYLOAD_FORK)
                    self._prepared_page_targets = next_index, targets, proof.result()
                    self._publish_action(self._action(pages_only=True))
                finally:
                    stop.set()
                    self._page_entry = None
                    self._prepared_page_targets = None

    def publish_observed(self):
        """Verify the final fold observation and the original E1 provenance."""
        deadline = time.monotonic() + self.run['limits']['rpc_submit_deadline_ms']/1000

        def observe():
            return _read_trained(self.fleet, 'CpuTrainedObserve', deadline=deadline)

        if not self._awaiting_contribution():
            return self.publish(observe())

        # All physical page uploads have settled. Both reads still need
        # independent rank-MAC replies before the first contribution is funded.
        from mesh.runtime.fleet_cpu_faa_packet import training_abort_scope
        self.pages.clear()
        # The export opened after all page receipts settled. Only the final
        # locked candidate, every local page and this live fold observation
        # release its same-head and freshness check before funding.
        if self._opening_contribution is not None:
            closed, proof = self._opening_contribution
            observed = observe()
            closed.set_result(None)
            self._fund_contribution(proof.result())
            return self.publish(observed)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2-observation') as worker:
            observation = worker.submit(observe)

            def check_observation():
                if observation.done():
                    observation.result()

            with training_abort_scope(check_observation):
                source = self._contribution_checkpoint(before_closing_read=observation.result)
            observed = observation.result()
        self._fund_contribution(source)
        self.publish(observed)

    def _awaiting_contribution(self):
        v = self.value
        return (S.cpu_qualification_steps(self.run) == 4 and v is not None
            and v['layout'] == self.layout and v['index'] == self._page_positions()
            and not any(v[key] for key in ('signed_deadline', 'deadline', 'pending', 'reply', 'packet')))

    def _fund_contribution(self, source):
        self.value['source_export_cid'] = source['export_cid']
        self.value['signed_deadline'] = cbor.f64be(time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
        self.save()

    def _contribution_checkpoint(self, *, before_closing_read=None):
        from mesh.runtime.accepted_cut_export import checkpoint

        if self.value['layout'] != self.layout or self.run.get('cpu_lifecycle', {}).get('v') != 2:
            return checkpoint(self.fleet)
        return _fresh_contribution_checkpoint(self.fleet, self.run, before_closing_read=before_closing_read)

    def _page_positions(self):
        batch_size = self.pages_per_batch
        return ((self.upload_page_count + batch_size - 1) // batch_size) * len(self.value['peers'])

    def _action(self, *, pages_only=False):
        v = self.value
        pages_per_batch = self.pages_per_batch
        n = self._page_positions()
        i = v['index']
        if i < n:
            batch, offset = divmod(i, len(v['peers']))
            start = batch * pages_per_batch
            pages = list(islice(self.pages.values(), start, start + pages_per_batch))
            return 'upload', dict(kind='block-state-pages', pages=pages), self._recipients(v['peers'], offset, pages=True)
        # All page uploads have retired. Their original count still locates
        # the signed actions, including when reopening a legacy scalar journal.
        self.pages.clear()
        if pages_only:
            return None
        if not v['signed_deadline']:
            # Exact native provenance is a read-only preparation. Complete it
            # before the ONE original five-second signed packet/E2 budget,
            # just like immutable state-page uploads above. It grants no work
            # permission and cannot replace any subsequent live verifier.
            self._fund_contribution(self._contribution_checkpoint())
        deadline = cbor.from_f64be(v['signed_deadline'])
        if not v['packet']:
            v['packet'] = self.fleet.prepare_cpu_contribution(self.owner,self.ranges,deadline=deadline,
                source_export_cid=v.get('source_export_cid'))
            self.save()
        if not v['frame']:
            from mesh.runtime.fleet_cpu_frame import frame_for_rank
            built = frame_for_rank(self.fleet,dict(block=0,model=self.model,
                contribution_ids=[dict(stream_id=self.fleet.client.context['participant_id'],seq=1)],
                consumed_vector=[dict(stream_id=self.fleet.client.context['participant_id'],seq=1)],boundary=S.cpu_qualification_steps(self.run),chunk=0),
                deadline=deadline,strict_deadline=True)
            v.update(q=built['q'],head=built['head'],frame=built['frame']);self.save()
        if not v['deadline']:
            v['deadline'] = v['signed_deadline'];self.save()
        if i < n+len(v['peers']):
            body = dict(kind='cpu-contribution', signed=v['packet']['signed'], payload=v['packet']['payload'])
            return 'upload', body, self._recipients(v['peers'], i-n)
        m = n+2*len(v['peers'])
        if i < m:
            return 'upload', dict(kind='evl-frame', frame=v['frame']), self._recipients(v['peers'], i-n-len(v['peers']))
        if i < m+2:
            return 'ack', dict(kind='fold', q=v['q'], heads=[v['head']]), self._recipients(v['peers'][:2], i-m)
        if i == m+2:return 'import',dict(kind='fold-import',q=v['q'],heads=[self._head()],receipts=v['receipts']),None
        if i == m+3:return 'publish',dict(q=v['q'],heads=[self._head()],boundary=S.cpu_qualification_steps(self.run),chunk=0),None
        return None


def _read_trained(fleet,op,*,deadline,body=None,fit_native_retry=False):
    """Reacquire a pure source inside this ONE original read allocation."""
    from mesh.runtime.join_provider import _retry_read
    require(op in ('CpuTrainedObserve','CpuTrainedSnapshot'),D.REFUSED_BINDING)
    if body is None:body={}
    cancel = fleet.client.endpoint.cancel

    def read():
        started = time.monotonic()
        try:
            return fleet.client.request(op, body, deadline=deadline)
        except DynError as exc:
            if fit_native_retry and exc.status == D.RETRY_UNAVAILABLE:
                now = time.monotonic()
                remaining = deadline - now
                if 0 < remaining <= now - started:
                    # Another delivery of the measured duration cannot fit.
                    # Finish this allocation before the READY loop starts its
                    # next pure query. Cancellation still wakes it immediately.
                    cancel.wait(remaining)
            raise

    return _retry_read(read, max(0,deadline-time.monotonic()),deadline=deadline,cancel=cancel)


def _report_installed(fleet,model,*,deadline,source_expiry=None,on_retry=None):
    """Report the SAME already measured physical state in ONE allocation.

    An accepted-head race can refuse the original native source/export even
    after its local install row exists. Reacquire every current check with
    the same descriptor; never repeat the physical install, renew time, or
    retry UNKNOWN, a deadline refusal or loss of authority.
    """
    from mesh.runtime.join_provider import _retry_read
    body=dict(model=model)
    def check_expiry():
        if source_expiry is not None:
            require(type(source_expiry) is int and time.time_ns()//1_000_000 < source_expiry,D.REFUSED_DEADLINE)

    attempted = False
    def report():
        nonlocal attempted
        check_expiry()
        if attempted and on_retry is not None:
            on_retry()
            check_expiry()
        attempted = True
        result = fleet.client.request('CpuTrainedInstalled',body,deadline=deadline)
        check_expiry()
        return result

    return _retry_read(report,max(0,deadline-time.monotonic()),deadline=deadline,cancel=fleet.client.endpoint.cancel)


@contextmanager
def _prepared_holder(fleet,owner,range_ids,state_dir,capture_deadline,*,ready_deadline=None,before_publication=None,
                     first_page_upload=False):
    """Reconstruct the actual candidate from the locked rank and current G."""
    run = owner.backend.run
    budget = run['limits']['rpc_submit_deadline_ms']/1000
    captured,input_model = stage_capture(fleet,owner,deadline=capture_deadline,purpose='fold')
    if ready_deadline is None:
        ready_deadline = time.monotonic()+run['timing']['T_ready']/1000
    # Derive the expected model independently from the original rank bytes
    # and both intake ledgers, before asking for current eligibility.
    expected = with_intake(captured,run,[dict(stream_id=fleet.client.context['participant_id'],seq=1)])
    model,pages = P.prepare(expected.to_bytes(),run_object=run,block=0,term=1,fold_seq=2)
    physical_digest = captured.state_digest
    del captured, expected
    settled = None
    opening = nullcontext(None)
    if before_publication is not None:
        # Hold the actual numerical lock across preparation and the final
        # live query. Source eligibility may change during replica sends.
        settled = before_publication(ready_deadline)
        if isinstance(settled, _SettledContributionPages):
            opening = settled.open(fleet, run, (input_model, model, tuple(range_ids)), ready_deadline)
        ReadBudget(ready_deadline, fleet.client.endpoint.cancel).check()
    with opening as proof, ExitStack() as preparing:
        input_reads = None
        if S.cpu_qualification_steps(run) == 4 and (first_page_upload or isinstance(settled, _SettledContributionPages)):
            # stage_capture owns these verified input bytes before either
            # candidate call. Output-only pages still require its real reply.
            # The first upload shares the rank with the ongoing FAA installs.
            pool = preparing.enter_context(ThreadPoolExecutor(1, thread_name_prefix='e2-capture-pages'))
            input_reads = pool.submit(_read_fold_pages, fleet, _fold_page_cids(run, input_model),
                                      ready_deadline, not first_page_upload)
        while True:
            require(time.monotonic() < ready_deadline,D.REFUSED_DEADLINE)
            try:
                candidate = fleet.client.request('CpuFoldCandidate',dict(model=input_model,range_ids=range_ids),
                    deadline=min(ready_deadline,time.monotonic()+budget))
                break
            except DynError as exc:
                if exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE):raise
                if fleet.client.endpoint.cancel.is_set():raise
                time.sleep(min(.02,max(0,ready_deadline-time.monotonic())))
        require(candidate['capture']['state_digest'] == physical_digest, D.REFUSED_DIGEST)
        require(candidate['weight'] > 0, D.RETRY_UNAVAILABLE, 'original post-probation work history required before signing')
        require(model == candidate['model'], D.REFUSED_DIGEST)
        with closing(TrainedPublication(fleet,owner,Path(state_dir)/'cpu-trained.sqlite',input_model=input_model,
                model=model,range_ids=range_ids,ready_deadline=ready_deadline,capture_input_reads=input_reads)) as workflow:
            require(all(workflow.pages.get(cid) == raw for cid, raw in pages.items()), D.REFUSED_DIGEST)
            # Only the verified upload pages are needed across replica I/O.
            del pages
            ReadBudget(ready_deadline, fleet.client.endpoint.cancel).check()
            workflow._opening_contribution = proof
            yield workflow,candidate['capture']


def _read_during_ready(fleet, op, wait, query_seconds, *, body=None):
    """Reacquire a pure E read inside its original readiness and source bounds."""
    from mesh.runtime.join_provider import READ_TRANSIENTS

    while True:
        wait.check()
        deadline = min(wait.deadline, time.monotonic() + query_seconds)
        try:
            result = _read_trained(fleet, op, body=body, deadline=deadline, fit_native_retry=True)
        except DynError as exc:
            if exc.status not in READ_TRANSIENTS:
                raise
            continue
        wait.check()
        return result


def _ready_budget(fleet, run, end):
    from mesh.runtime.cpu_trained_source import _TargetBudget
    from mesh.runtime.fleet_cpu_window import preparation_lifetime

    expiry = preparation_lifetime(fleet, run)
    end = min(end, time.monotonic() + (expiry - time.time_ns() // 1_000_000) / 1000)
    return _TargetBudget(end, fleet.client.endpoint.cancel, expiry)


def _await_fold_inputs(fleet,run,*,end):
    """Wait for the original ownership screen before allocating physical work."""
    wait = _ready_budget(fleet, run, end)
    query = run['limits']['rpc_query_deadline_ms']/1000
    while True:
        source = _read_during_ready(fleet, 'CpuTrainedObserve', wait, query, body={'fold_inputs': True})
        require(type(source.get('fold_inputs_ready')) is bool,D.REFUSED_BINDING)
        if source['fold_inputs_ready']:
            return
        _await_e2_successor(fleet,run,source,end=wait.deadline)


def prepare_trained_pages(fleet,owner,range_ids,*,state_dir,before_upload=None,before_fold_inputs=None):
    """Copy the immutable E2 candidate pages while the independent FAA round runs."""
    require(type(owner) is CpuOwnerState,D.REFUSED_BINDING)
    run=owner.backend.run
    require(run.get('cpu_lifecycle',{}).get('v')==2 and run['cpu_execution']['v']==2
        and fleet.client.context['participant_id']==run['cpu_ownership']['initial_holder'],D.REFUSED_AUTH)
    ready_deadline=time.monotonic()+run['timing']['T_ready']/1000
    # Start each new page group's TRAINING observation before waiting for
    # the ownership screen. Its signed successor may deliver that very screen.
    # Neither observation authorizes capture, recipient selection or upload.
    opening_page_heads = []
    if S.cpu_qualification_steps(run) == 4 and not (Path(state_dir)/'cpu-trained.sqlite').exists():
        from mesh.runtime.fleet_cpu_faa_packet import training_observation
        wait = _ready_budget(fleet, run, ready_deadline)
        # Open both pairs in the bounded upload pipeline. The second pair
        # also observes a transition that delivers the G4 ownership screen.
        for _ in range(4):
            wait.check()
            phase = training_observation(fleet, run)
            require(type(phase.get('source_head')) is bytes
                and ids.cid(phase['source_head']) == phase.get('source_head_cid'), D.REFUSED_DIGEST)
            opening_page_heads.append(phase['source_head'])
        wait.check()
    if before_fold_inputs is not None:
        before_fold_inputs(ready_deadline)
    _await_fold_inputs(fleet,run,end=ready_deadline)
    budget=run['limits']['rpc_submit_deadline_ms']/1000
    capture_deadline=min(ready_deadline,time.monotonic()+budget)
    # stage_capture locks both physical reads. The preliminary candidate
    # and page reads below use that immutable capture, so the FAA packet
    # can take its own model lock while those RPCs finish. The signer
    # repeats the complete locked preparation in complete_trained.
    with _prepared_holder(fleet,owner,range_ids,state_dir,capture_deadline,
            ready_deadline=ready_deadline,first_page_upload=bool(opening_page_heads)) as (workflow,_):
        if before_upload is not None:
            # Only local reconstruction used the saved G4 capture. The
            # original canonical source must authorize this rank to proceed
            # before it selects recipients or touches any retained upload.
            before_upload()
        if workflow.value and (workflow.value['deadline'] or workflow.value['signed_deadline']):
            # A resumed frame or contribution already owns an allocation.
            observation = _read_trained(fleet, 'CpuTrainedObserve', deadline=time.monotonic()+budget)
        else:
            # Candidate preparation can span a head change. Before any new
            # upload is funded, reacquire the recipient cut within the same
            # readiness interval that covered the original fold screen.
            wait = _ready_budget(fleet, run, ready_deadline)
            query = min(budget, run['limits']['rpc_query_deadline_ms']/1000)
            observation = _read_during_ready(fleet, 'CpuTrainedObserve', wait, query)
        workflow.publish_pages(observation, opening_page_heads=opening_page_heads if workflow.value is None else ())
        if before_upload is not None and workflow._awaiting_contribution():
            return _SettledContributionPages(workflow)


def complete_trained(fleet,owner,range_ids,*,state_dir,before_publication=None):
    from mesh.runtime.committed_reads import ReadBudget
    require(type(owner) is CpuOwnerState,D.REFUSED_BINDING)
    run = owner.backend.run
    holder = fleet.client.context['participant_id'] == run['cpu_ownership']['initial_holder']
    budget = run['limits']['rpc_submit_deadline_ms']/1000
    contribution_cid = b''
    if holder:
        capture_deadline = time.monotonic()+budget
        # Contention spends the same allocation as the original physical
        # capture. Starting it after this outer lock would bypass the bounded
        # lock in stage_capture and ignore a stopped rank indefinitely.
        with ReadBudget(capture_deadline,fleet.client.endpoint.cancel).locked(owner.backend._lock):
            with _prepared_holder(fleet,owner,range_ids,state_dir,capture_deadline,
                    before_publication=before_publication) as (workflow,capture_report):
                workflow.publish_observed()
                contribution_cid=ids.cid(workflow.value['packet']['signed'])
    else:
        if run.get('cpu_lifecycle',{}).get('v') == 2:
            capture_report = captured_trained(fleet,owner,range_ids,deadline=time.monotonic()+budget)
        else:
            capture_report = fleet.capture_cpu_work(owner,range_ids,deadline=time.monotonic()+budget)
    end = time.monotonic()+run['timing']['T_ready']/1000
    lifecycle = run.get('cpu_lifecycle', {}).get('v') == 2
    wait = _ready_budget(fleet, run, end) if lifecycle else ReadBudget(end, fleet.client.endpoint.cancel)
    query = min(budget, run['limits']['rpc_query_deadline_ms']/1000)

    def ready_read(op):
        if lifecycle:
            return _read_during_ready(fleet, op, wait, query)
        return _read_trained(fleet, op, deadline=min(end, time.monotonic()+budget))

    while True:
        wait.check()
        observed = ready_read('CpuTrainedObserve')
        if E.HEAD.decode(observed['head'])['fold_seq'] == 2:break
        _await_e2_successor(fleet,run,observed,end=wait.deadline)
    if lifecycle:
        # A handoff may have pinned E2 under a shorter target attempt.
        # Its authenticated observation also bounds every snapshot query.
        from mesh.runtime.cpu_trained_source import _TargetBudget
        expiry = min(wait.expiry_unix_ms, observed['source_expiry_unix_ms'])
        end = min(wait.deadline, time.monotonic() + (expiry-time.time_ns()//1_000_000)/1000)
        wait = _TargetBudget(end, wait.cancel, expiry)
    snapshot = ready_read('CpuTrainedSnapshot')
    if 'source_expiry_unix_ms' in snapshot:
        # The MAC-authenticated target source may have an earlier signed
        # safe-point/attempt end. Keep it through the actual physical wait,
        # both readbacks and the unchanged installed-report request.
        expiry = snapshot['source_expiry_unix_ms']
        now = time.time_ns()//1_000_000
        require(type(expiry) is int and now < expiry,D.REFUSED_DEADLINE)
        end = min(end,time.monotonic()+(expiry-now)/1000)
    # Immutable page arithmetic belongs to this physical installation only.
    # The original source/signature/fence, time and full readback checks run.
    with cbor.decoding_scope():
        installed = _install_trained(fleet,owner,snapshot,end=end,budget=budget)
    return dict(capture=capture_report,installed=installed,contribution_cid=contribution_cid)


def _install_trained(fleet,owner,snapshot,*,end,budget):
    run = owner.backend.run
    descriptor = P.descriptor_schema(run).decode(snapshot['model'])
    from mesh.runtime.fleet_state_transfer import paired_page_reader
    with paired_page_reader(fleet, descriptor, ReadBudget(end, fleet.client.endpoint.cancel),
            per_read_seconds=budget) as fetch:
        raw, _ = P.read(descriptor, fetch, run_object=run, deadline=end,
            cancel=fleet.client.endpoint.cancel, collect=True, retain_pages=False)
    state = load_block(raw,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],state_type=BlockInstallState)
    del raw
    from mesh.runtime.committed_reads import ReadBudget as InstallBudget
    install_budget = InstallBudget(end,fleet.client.endpoint.cancel)
    source_expiry = snapshot.get('source_expiry_unix_ms')
    def before_commit():
        nonlocal end,source_expiry
        install_budget.check()
        if source_expiry is not None:
            require(type(source_expiry) is int and time.time_ns()//1_000_000 < source_expiry,D.REFUSED_DEADLINE)
        # Restoration validates bytes, but cannot preserve a receiver lease
        # or current E/I authority. Repeat the original authenticated source
        # before the resident swap; an unrelated signed head may advance.
        preflight = (run.get('cpu_lifecycle', {}).get('v') == 2 and S.cpu_qualification_steps(run) == 4)
        current = _read_trained(fleet,'CpuTrainedSnapshot',body={'install_preflight': True} if preflight else {},
            deadline=min(end,time.monotonic()+budget))
        require(all(current.get(key) == snapshot[key] for key in ('head','model')),D.HEAD_BELOW_FLOOR,
            'current E2 source differs from the restored candidate')
        expiry = current.get('source_expiry_unix_ms')
        if expiry is not None:
            now = time.time_ns()//1_000_000
            require(type(expiry) is int and now < expiry,D.REFUSED_DEADLINE)
            source_expiry = expiry if source_expiry is None else min(source_expiry,expiry)
            end = min(end,time.monotonic()+(expiry-now)/1000)
        install_budget.check()
        require(time.monotonic() < end and (source_expiry is None
            or time.time_ns()//1_000_000 < source_expiry),D.REFUSED_DEADLINE)
    with install_budget.locked(owner.backend._lock):
        owner.install_block(state,expected_digest=descriptor['state_digest'],head_bytes=snapshot['head'],
            before_commit=before_commit)
        first = owner.capture_block();second = owner.capture_block()
        require(first == second == state,D.REFUSED_DIGEST)
        del second, state
        model,pages = P.prepare(first.to_bytes(),run_object=run,block=0,term=1,fold_seq=2)
        del first
        from mesh.runtime.fleet_state_transfer import restore_capture_pages, stage_local_pages
        stage_local_pages(fleet, run, model, pages, end, owner='install')
        del pages
        report_end = min(end, time.monotonic()+budget)
        installed = _report_installed(fleet,model,deadline=report_end,source_expiry=source_expiry,
            on_retry=lambda:restore_capture_pages(fleet, owner, model, 'install', report_end))
        return installed
