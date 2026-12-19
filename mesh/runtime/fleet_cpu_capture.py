"""Compare a physical CPU capture with original, committed numerical G work.

This is the trained capture boundary, not a fold/READY/installation permit.
The existing E set consumer, T2/T5 sources and publication CAS still own those
effects. In particular this report never makes TrainerMounts ready by itself.
"""
import time
from concurrent.futures import ThreadPoolExecutor

from mesh.control import schema as S
from mesh.data.cpu_work import CpuWorkEvidence
from mesh.participant.backends.cpu import CpuEmbedding
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _capture_model_lock(fleet,owner,deadline):
    from mesh.runtime.committed_reads import ReadBudget
    return ReadBudget(deadline,fleet.client.endpoint.cancel).locked(owner.backend._lock)


def _status_model_locked(method):
    from functools import wraps
    @wraps(method)
    def locked(fleet,owner,range_ids,*,deadline):
        require(type(owner) is CpuOwnerState,D.REFUSED_BINDING)
        # The original pure status allocation also owns its model-lock wait.
        deadline=min(deadline,time.monotonic()+owner.backend.run['limits']['rpc_query_deadline_ms']/1000)
        with _capture_model_lock(fleet,owner,deadline):
            return method(fleet,owner,range_ids,deadline=deadline)
    return locked


def _live_cut(cut):
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    run = cut._run
    require('cpu_ownership' in run, D.REFUSED_POLICY)
    C.seal(run)
    member = cut.current_participant(cut.participant_id).value
    session = cut.session(cut.participant_id,cut.incarnation).value
    require((member['incarnation'],member['status']) == (cut.incarnation,'live')
        and not member.get('pending_revoke_id') and int(session['lease_id']) > 0
        and time.time_ns()//1_000_000 < session['fresh_until'], D.REFUSED_AUTH)
    policy = cut.policy().value
    require(policy['run_status'] != 'CLOSED' and member['package_digest'] not in policy['packages_revoked']
        and any(p['digest'] == member['package_digest'] and p['valid_from_token'] == 0
            for p in policy['packages']), D.REFUSED_PACKAGE)
    cut._participant_fences()
    cut._check_current()
    return run


def supervisor_capture_context(fleet,body,*,deadline,cancel,cut=None):
    """Schedule capture from its original G source, without waiting for FAA.

    This returns no capture, publication or admission permission. The actual
    capture repeats its complete original physical/G/source verification.
    """
    from mesh.runtime.committed_reads import ReadBudget
    require(type(body) is dict and set(body)=={'range_ids','opening'}
        and body['opening'] is True,D.REFUSED_BINDING)
    ranges=body['range_ids']
    _,recipe=C.seal(fleet.learner.run_object)
    require(type(ranges) is list and (len(ranges) == recipe['steps'] or recipe['steps'] == 4 and len(ranges) == 3)
        and all(ids.is_hex32(rid) for rid in ranges) and len(set(ranges))==len(ranges),D.REFUSED_BINDING)
    if cut is None:
        cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    run=_live_cut(cut)
    require(S.RUN_OBJECTS.encode(run)==S.RUN_OBJECTS.encode(fleet.learner.run_object)
        and cut.policy().value['run_status']=='TRAINING',D.REFUSED_STATE)
    available=all(('grants','0','cpu-work/'+rid) in cut._rows for rid in ranges)
    if available:
        work=[CpuWorkEvidence.from_cut(cut,rid) for rid in ranges]
        require([item.capture_seq for item in work]==list(range(1,len(work)+1)),D.REFUSED_PREDECESSOR)
        require(all(left.after_digest==right.before_digest for left,right in zip(work,work[1:])),D.REFUSED_DIGEST)
        progress=cut.record('grants',S.rest('cpu-progress',cut.participant_id,cut.incarnation),S.CPU_WORK_PROGRESS).value
        require(S.binding_of(progress)==cut.binding and
            (progress['participant_id'],progress['incarnation'],progress['capture_seq'],progress['range_id'],
             progress['state_digest'],progress['input_tokens'],progress['productive_unmasked_tokens'])==
            (cut.participant_id,cut.incarnation,len(work),ranges[-1],work[-1].after_digest,
             sum(item.completed_input_tokens for item in work),sum(item.productive_unmasked_tokens for item in work)),
            D.REFUSED_RECEIPT)
    # Verifying the G receipts can overlap supervisor or learner shutdown.
    # Close the paired opening on the same cut after that work finishes.
    phase=fleet._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut)
    cut._participant_fences();cut._check_current()
    ReadBudget(deadline,cancel).check()
    if not available:fleet.learner.session.poller.request_head_refresh_once(cut.head_cid)
    return dict(available=available,source_head_cid=cut.head_cid,opening=phase)


def verify_capture(cut, state, range_ids):
    report, _ = verify_capture_with_head(cut, state, range_ids)
    return report


def verify_capture_with_head(cut, state, range_ids):
    """Authenticate every G result/receipt at the SAME accepted source cut.

    CPU's certified work digest covers every numerical/optimizer/RNG byte and
    numerical counter; only nondeterministic elapsed time is normalized by its
    original grammar. The complete transferred capture preserves that time.
    Intake, router and publication lineage must still equal the committed base.
    No local counter, self digest or caller supplied evidence object suffices.
    """
    run = _live_cut(cut)
    _, recipe = C.seal(run)
    require(type(range_ids) is list and 1 <= len(range_ids) <= recipe['steps']
        and all(ids.is_hex32(rid) for rid in range_ids)
        and len(set(range_ids)) == len(range_ids), D.REFUSED_BINDING)
    base, head = CpuOwnerState.committed_source(cut, run)
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    base_head = HEAD.decode(head)
    own = cut.ownership(0).value
    require((base_head['term'],base_head['fold_seq']) == (1,1)
        and (own['holder_pid'],own['holder_inc'],own['term'],own['state']) ==
            (run['cpu_ownership']['initial_holder'],1,1,'ACTIVE'), D.REFUSED_PREDECESSOR)
    base_values, _ = C.validate(base, run)
    # This producer's first trained capture starts at the real initial state.
    # Subsequent trained folds need their independently admitted intake source.
    require(all(v['optimizer_steps']['steps'] == 0 for v in base_values.values()),
        D.REFUSED_PREDECESSOR)
    C.validate(state, run)
    for name in ('consumed_sequences', 'evidence_watermarks'):
        require(state.component(name) == base.component(name), D.REFUSED_REPLAY)
    recipe_raw = cut.blob(run['model']['recipe_cid'])
    from mesh.runtime.fleet_cpu_contribution import restored_candidate
    baseline=restored_candidate(run,recipe_raw,base,head)
    captured=restored_candidate(run,recipe_raw,state,head)
    evidence = [CpuWorkEvidence.from_cut(cut, rid) for rid in range_ids]
    require([e.capture_seq for e in evidence] == list(range(1, len(evidence)+1))
        and captured.steps == len(evidence), D.REFUSED_PREDECESSOR)
    before = baseline.work_digest()
    for item in evidence:
        require(item.before_digest == before, D.REFUSED_DIGEST)
        before = item.after_digest
    numerical_digest = captured.work_digest()
    require(before == numerical_digest
        and captured.input_tokens == sum(e.completed_input_tokens for e in evidence)
        and captured.actual_tokens == sum(e.productive_unmasked_tokens for e in evidence), D.REFUSED_DIGEST)
    progress = cut.record('grants', S.rest('cpu-progress',cut.participant_id,cut.incarnation),
        S.CPU_WORK_PROGRESS).value
    require(S.binding_of(progress) == cut.binding and
        (progress['participant_id'],progress['incarnation'],progress['capture_seq'],progress['range_id'],
         progress['state_digest'],progress['input_tokens'],progress['productive_unmasked_tokens']) ==
        (cut.participant_id,cut.incarnation,captured.steps,range_ids[-1],numerical_digest,
         captured.input_tokens,captured.actual_tokens), D.REFUSED_PREDECESSOR)
    cut._participant_fences()
    cut._check_current()
    report = dict(state_digest=state.state_digest,numerical_digest=numerical_digest,
        base_head_digest=ids.sha256(head),source_head_cid=cut.head_cid,capture_seq=captured.steps,
        input_tokens=captured.input_tokens,productive_unmasked_tokens=captured.actual_tokens,
        work_cids=[ids.cid(e.result_raw) for e in evidence],
        completion_cids=[ids.cid(e.receipt_raw) for e in evidence])
    return report, head


def supervisor_capture(fleet, body, *, deadline, cancel):
    """Rank MAC endpoint; recheck live authority even for a durable reply."""
    require(type(body) is dict and set(body) == {'model','range_ids'}, D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT,
        'CPU capture retains its original monotonic budget across supervisor restart, not host reboot')
    run = fleet.learner.run_object
    require('cpu_ownership' in run, D.REFUSED_POLICY)
    descriptor = P.descriptor_schema(run).decode(body['model'])
    require((descriptor['block'],descriptor['term'],descriptor['fold_seq']) == (0,1,2),
        D.REFUSED_PREDECESSOR)
    budget = ReadBudget(deadline,cancel)
    raw = fleet.assemble_state_pages(body['model'], block=0, budget=budget)
    state = load_block(raw,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],
        state_type=BlockInstallState)
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
    report = verify_capture(cut,state,body['range_ids'])
    def check_capture():
        budget.check()
        cut._participant_fences()
        cut._check_current()

    original = cbor.encode(dict(body,deadline=cbor.f64be(deadline)))
    db = fleet.journal.db
    sequence = (report['capture_seq'],)
    lookup = 'SELECT request,report FROM trainer_cpu_capture WHERE capture_seq=?'
    with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
            db, cut.budget.deadline, cut.budget.cancel) as execute:
        # Replaying an existing capture only needs the reader. Even a cached
        # CREATE IF NOT EXISTS can wait for another connection's writer.
        if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_capture'").fetchone() is None:
            execute('CREATE TABLE IF NOT EXISTS trainer_cpu_capture '
                '(capture_seq INTEGER PRIMARY KEY, request BLOB NOT NULL, report BLOB NOT NULL)')
        saved = execute(lookup, sequence).fetchone()
        check_capture()
        if saved is None:
            # Another connection can reserve the writer, or finish this capture
            # while we wait. Bind the first record to the original current cut.
            execute('BEGIN IMMEDIATE')
            try:
                check_capture()
                saved = execute(lookup, sequence).fetchone()
                if saved is None:
                    execute('INSERT INTO trainer_cpu_capture VALUES (?,?,?)',
                        (report['capture_seq'],original,cbor.encode(report)))
                    if P.policy(run)['v'] >= 2:
                        fleet.state_pages.release_in_transaction(execute, body['model'], 'capture')
                check_capture()
                execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
        if saved is not None:
            if P.policy(run)['v'] >= 2:
                # The rank staged these pages before discovering the completed
                # capture. Release only its original descriptor and ranges,
                # including when the replacement deadline must be refused.
                retained = cbor.decode(saved[0])
                if retained['model'] == body['model'] and retained['range_ids'] == body['range_ids']:
                    fleet.state_pages.forget(body['model'], owner='capture', budget=cut.budget)
            require(saved[0] == original, D.PAYLOAD_FORK, 'CPU capture retry changed bytes or original deadline')
            report = cbor.decode(saved[1])
    # A durable report remains exact history if SQLite IO outlives this cut.
    check_capture()
    return report


def supervisor_capture_status(fleet, body, *, deadline, cancel):
    """Read a completed E1 preparation, never authorize an E2 capture/effect.

    Both ranks prepare before FAA admission. Its existing all-subject cohort
    barrier therefore orders both physical captures before the holder's E2.
    This status read retains the original request, report and deadline, while
    rechecking current live authority and every original G result/receipt.
    """
    require(type(body) is dict and set(body) == {'range_ids'}
        and type(body['range_ids']) is list and bool(body['range_ids']), D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    _,recipe = C.seal(fleet.learner.run_object)
    require(len(body['range_ids']) <= recipe['steps']
        and all(ids.is_hex32(rid) for rid in body['range_ids'])
        and len(set(body['range_ids'])) == len(body['range_ids']), D.REFUSED_BINDING)
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        require(not fleet._closed, D.REFUSED_STATE)
        db = fleet.journal.db
        with _bounded_statements(db, deadline, cancel) as execute:
            exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_capture'").fetchone()
            require(exists is not None, D.RETRY_UNAVAILABLE, 'original E1 capture required before FAA admission')
            saved = execute('SELECT request,report FROM trainer_cpu_capture WHERE capture_seq=?',
                (len(body['range_ids']),)).fetchone()
        require(saved is not None, D.RETRY_UNAVAILABLE, 'original E1 capture required before FAA admission')
        original,report = (cbor.decode(raw) for raw in saved)
        require(original['range_ids'] == body['range_ids'], D.PAYLOAD_FORK)
    # The capture row is insert-only. Its detached bytes need no SQLite or
    # fleet lock while the signed source and original work receipts are read.
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    run = _live_cut(cut)
    require(S.RUN_OBJECTS.encode(run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    descriptor = P.describe(original['model'],run_object=run,block=0,term=1,fold_seq=2)
    require(descriptor is not None and descriptor['state_digest'] == report['state_digest'], D.REFUSED_DIGEST)
    evidence = [CpuWorkEvidence.from_cut(cut,rid) for rid in body['range_ids']]
    require([e.capture_seq for e in evidence] == list(range(1,len(evidence)+1))
        and report['capture_seq'] == len(evidence)
        and report['work_cids'] == [ids.cid(e.result_raw) for e in evidence]
        and report['completion_cids'] == [ids.cid(e.receipt_raw) for e in evidence]
        and report['numerical_digest'] == evidence[-1].after_digest, D.REFUSED_RECEIPT)
    with fleet.live_journal(budget):
        cut._participant_fences();cut._check_current()
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        return report


def stage_capture(fleet, owner, *, deadline, overlap_pages=False, purpose=None, expected_model=None):
    """Freeze two equal physical reads under the model lock and stage their bytes."""
    require(type(owner) is CpuOwnerState, D.REFUSED_BINDING)
    with cbor.decoding_scope():
        with _capture_model_lock(fleet,owner,deadline):
            first = owner.capture_block()
            require(first == owner.capture_block(), D.REFUSED_DIGEST, 'CPU capture moved at the safe point')
        # Pre-copy only uses frozen component bytes during inventory and IO.
        # Capture and contribution signers own their outer numerical locks
        # through the complete supervisor request and closing physical checks.
        model,pages = P.prepare(first.to_bytes(),run_object=owner.backend.run,block=0,term=1,fold_seq=2)
        if expected_model is not None:
            require(model == expected_model, D.PAYLOAD_FORK, 'CPU contribution retry changed captured state')
        custody = dict(owner=purpose) if purpose and P.policy(owner.backend.run)['v'] >= 2 else {}
        missing=list(pages)
        if P.policy(owner.backend.run)['v'] >= 2:
            # As at OpeningReady, inventory authenticates EVERY retained
            # page's actual CID/schema/binding. A repeated physical capture
            # need not retransmit those same immutable bytes through separate
            # MAC requests inside its original signed contribution budget.
            result=fleet.client.request('StatePageInventory',dict(model=model, **custody),deadline=deadline)
            require(type(result) is dict and set(result)=={'missing'} and type(result['missing']) is list
                and all(ids.is_cid(cid) for cid in result['missing'])
                and len(result['missing'])==len(set(result['missing']))
                and set(result['missing'])<=set(pages),D.REFUSED_BINDING)
            missing=result['missing']
        if custody:
            custody['model'] = model
        def stage(cid):
            reply = fleet.client.request('StatePageStage',dict(raw=pages[cid], **custody),deadline=deadline)
            require(reply == dict(cid=cid), D.REFUSED_DIGEST)

        if overlap_pages and len(missing) > 1:
            # Only the cold pre-capture path has these two rank slots free.
            # Each request retains its own MAC, correlation and CID readback.
            # Join each pair before submitting more work after a refusal.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='cpu-stage-page') as worker:
                pairs = iter(missing)
                for first_cid in pairs:
                    second_cid = next(pairs, None)
                    pending = worker.submit(stage, second_cid) if second_cid is not None else None
                    stage(first_cid)
                    if pending is not None:
                        pending.result()
        else:
            for cid in missing:
                stage(cid)
        ReadBudget(deadline, fleet.client.endpoint.cancel).check()
        return first, model


def _capture_request(fleet, op, body, deadline, *, on_retry=None):
    """Reopen only a superseded cut with the exact original physical request."""
    while True:
        require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
        require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
        try:
            return fleet.client.request(op, body, deadline=deadline)
        except DynError as exc:
            if exc.status not in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE):raise
            require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
            remaining=deadline-time.monotonic()
            if remaining<=0:raise
            time.sleep(min(.01,remaining))
            if time.monotonic()>=deadline:raise
            if on_retry is not None:on_retry()


def capture_trained(fleet, owner, range_ids, *, deadline):
    """Validate preparation; E still owns the accepted set and publication."""
    require(type(owner) is CpuOwnerState,D.REFUSED_BINDING)
    with _capture_model_lock(fleet,owner,deadline):
        first, model = stage_capture(fleet,owner,deadline=deadline,purpose='capture')
        from mesh.runtime.fleet_state_transfer import restore_capture_pages
        report = _capture_request(fleet, 'CpuTrainedCapture', dict(model=model, range_ids=range_ids), deadline,
            on_retry=lambda:restore_capture_pages(fleet, owner, model, 'capture', deadline))
        require(report['state_digest'] == first.state_digest
            and report['numerical_digest'] == owner.backend.work_digest(), D.REFUSED_DIGEST)
        ReadBudget(deadline, fleet.client.endpoint.cancel).check()
        return report


def capture_before_faa(fleet, owner, range_ids):
    """Obtain the committed G3 input before funding the original capture.

    Complete's successful reply can precede publication/native adoption of
    its G rows. Capture consumes those original G results, not FAA's later
    T58 batch. Wait for the actual G cut while that independent projection
    proceeds; every full capture check retains its original deadline.
    """
    from mesh.runtime.fleet_cpu_faa_packet import training_source,_await_context_head
    from mesh.runtime.fleet_cpu_window import preparation_lifetime
    run = owner.backend.run
    pages_staged = False
    while True:
        context=training_source(fleet,run,'CpuTrainedCaptureContext',dict(range_ids=range_ids))
        if context['available']:break
        if not pages_staged and P.policy(run)['v'] >= 2:
            # The rank already completed G3. While its signed source travels,
            # transfer only its local immutable pages. The authorized capture
            # below takes both physical snapshots again and checks every page.
            expiry = preparation_lifetime(fleet,run)
            remaining_ms = expiry - time.time_ns() // 1_000_000
            require(remaining_ms > 0, D.REFUSED_DEADLINE)
            deadline = time.monotonic() + min(remaining_ms, run['limits']['rpc_submit_deadline_ms']) / 1000
            stage_capture(fleet, owner, deadline=deadline, overlap_pages=True, purpose='capture')
            pages_staged = True
        _await_context_head(fleet,run,context['source_head_cid'])
    return fleet.capture_cpu_work(owner, range_ids,
        deadline=time.monotonic()+run['limits']['rpc_submit_deadline_ms']/1000)


@_status_model_locked
def captured_trained(fleet, owner, range_ids, *, deadline):
    """Compare today's physical bytes with the original verified preparation.

    The returned report supplies diagnostics only. Installation still requires
    its own full current E2 source and exact independent physical readback.
    """
    require(type(owner) is CpuOwnerState, D.REFUSED_BINDING)
    deadline=min(deadline,time.monotonic()+owner.backend.run['limits']['rpc_query_deadline_ms']/1000)
    with owner.backend._lock:
        first,second = owner.capture_block(),owner.capture_block()
        require(first == second, D.REFUSED_DIGEST)
        # The retained report is a pure read, not another E1 capture. A
        # genuine head advance can reject its current source check. Repeat
        # only explicit head refusals, with the SAME body/allocation. Here
        # RETRY_UNAVAILABLE also means the ORIGINAL capture is absent; it
        # must remain a definite refusal, never wait out the MAC allocation.
        body=dict(range_ids=range_ids)
        report = _capture_request(fleet, 'CpuTrainedCaptureStatus', body, deadline)
        require(report['state_digest'] == first.state_digest
            and report['numerical_digest'] == owner.backend.work_digest(), D.REFUSED_DIGEST)
        ReadBudget(deadline, fleet.client.endpoint.cancel).check()
        return report
