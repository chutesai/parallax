"""Persistent supervisor half of CPU drain, using original signed RPCs.

The donor may only exit after the live target has observed committed loss of
authority. The supervisor independently checks that target's signed proof and
the current complete cut before classifying the actual rank reap as clean.
"""
import time
import threading

from mesh.control import controls, members as M, schema as S
from mesh.runtime import cpu_departure as P, cpu_handoff as H
from mesh.runtime.committed_reads import CommittedReadCut,ReadBudget
from mesh.runtime.fleet_drain import verify_departure
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


def sign_retirement(cut,body,seed,*,deadline,cancel):
    """Sign the original retirement bytes after physical/source preparation."""
    from mesh.runtime.committed_reads import ReadBudget as SigningBudget
    encoded=P.RETIRE.encode(body)
    expiry=controls.ORDER.decode(body['order'])['expiry_unix_ms']
    budget=SigningBudget(min(deadline,cut.budget.deadline),cancel)
    cut._participant_fences();cut._check_current()
    budget.check()
    H.require(time.time_ns()//1_000_000 < body['original_deadline_unix_ms'] <= expiry,D.REFUSED_DEADLINE)
    return envelope.sign('cpu-retirement-request',encoded,seed)


class CpuDrainLifecycle:
    def __init__(self,fleet):
        from mesh.runtime.cpu_lifecycle import work_policy
        work_policy(fleet.learner.run_object)
        H.require(fleet.cpu_drain_sources is not None and fleet.journal.same_boot,D.RETRY_UNAVAILABLE)
        self.fleet,self.run=fleet,fleet.learner.run_object
        self.pid=fleet.learner.pid
        self.target=next(s['participant_id'] for s in self.run['cpu_execution']['subjects']
            if s['participant_id'] != self.run['cpu_ownership']['initial_holder'])
        self.node_managed=False
        self.heartbeat_lock=threading.RLock()
        self.heartbeat_idle=False
        self.verified=None
        fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_cpu_departure '
            '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
        old=fleet.journal.db.execute('SELECT raw FROM trainer_cpu_departure WHERE id=1').fetchone()
        self.value=None if old is None else cbor.decode(old[0])
        if self.value is not None:
            H.require(self.value['run'] == S.RUN_OBJECTS.encode(self.run),D.PAYLOAD_FORK)

    def save(self):
        self.fleet.journal.db.execute('INSERT OR REPLACE INTO trainer_cpu_departure VALUES (1,?)',
            (cbor.encode(self.value),))

    def _observation_cut(self,*,deadline,cancel=None):
        """A read-only delegated target cut, backed by its REAL signed proof.

        This does not sign/read RPCs as the target or grant donor permission.
        The keeper still owns all signatures, floors, CRL and source-cover
        checks. The independent live target itself authored the certificate;
        the donor then repeats verify_departure against its own current head.
        """
        keeper=self.fleet.reads.keeper
        supervisor_cancel=self.fleet.reads.cancel
        class Cancel:
            def is_set(self):
                return bool((cancel and cancel.is_set())
                    or (supervisor_cancel and supervisor_cancel.is_set()))
        # This post-retirement path deliberately cannot request an own cut.
        # BOTH head acquisition and later closure misses spend the ORIGINAL
        # caller's allocation. adopt_current restores its own nested context;
        # keep the outer budget until all signed/source verification returns.
        with keeper.read_budget(deadline=deadline,cancel=Cancel()) as budget:
            keeper.adopt_current(deadline=budget.deadline,cancel=budget.cancel)
            with budget.locked(keeper._lock):
                accepted=keeper.current()
                H.require(accepted is not None,D.HEAD_STALE)
            # The retired donor may need remote bytes for the target proof.
            # Read the immutable inputs without pinning head adoption or
            # adding this older snapshot to a successor's closure inventory.
            bundle_raw = keeper.load_blob(accepted.head['head_bundle_cid'])
            H.require(bundle_raw is not None, D.RETRY_UNAVAILABLE, 'departure head bundle unavailable')
            bundle = S.HEAD_BUNDLE.decode(bundle_raw)
            snapshot = keeper.load_blob(bundle['snapshot_cid'])
            H.require(snapshot is not None, D.RETRY_UNAVAILABLE, 'departure snapshot unavailable')
            rows = cbor.decode(snapshot)
            request=P.verify_request(self.value['request'],self.run)
            key=P.proof_key(request)
            matches=[r['row'] for r in rows if (r['domain'],r['partition'],r['k']) ==
                ('members','0',key)]
            with budget.locked(keeper._lock):
                current=keeper.current()
                H.require(current is not None,D.HEAD_STALE)
                H.require(current.head_cid == accepted.head_cid,D.HEAD_BELOW_FLOOR)
                H.require(len(matches) == 1,D.RETRY_UNAVAILABLE,'independent target departure proof not committed')
            signed=matches[0]
            proof=P.PROOF.decode(envelope.verify('cpu-departure-proof',signed,
                H.subject(self.run,self.target)['node_pubkey']).body_bytes)
            H.require((proof['observer_pid'],proof['observer_inc'],proof['request']) ==
                (self.target,1,self.value['request']),D.REFUSED_AUTH)
            # Revalidate the exact observed floor through the target's cut.
            # Its closure, handoff and receipt reads can span donor adoption.
            cut=CommittedReadCut(keeper,binding=S.binding_of(self.run),participant_id=self.target,incarnation=1,
                expected_head=accepted.head_cid,budget=budget,cache=self.fleet.reads.cache,
                fetch=keeper.load_blob)
            checked=P.verify_proof(signed,cut)
            H.require(cut._rows.get(('members','0',P.proof_key(request))) == signed,D.PAYLOAD_FORK)
            cut._check_current()
            return signed,checked,cut

    def _send(self,kind,signed,*,deadline,cancel):
        """Exactly one persisted preparation/budget, including unknown sends."""
        from mesh.runtime.fleet_provider import _AttemptCancel
        v,f=self.value,self.fleet
        if kind == 'cpu-drain-retire':
            original=P.verify_request(signed,self.run)
        else:
            H.require(kind == 'cpu-drain-proof',D.REFUSED_BINDING)
            proof=P.PROOF.decode(envelope.verify('cpu-departure-proof',signed,
                H.subject(self.run,self.target)['node_pubkey']).body_bytes)
            original=P.verify_request(proof['request'],self.run)
            H.require(S.binding_of(proof)==S.binding_of(self.run)
                and (proof['participant_id'],proof['incarnation'],proof['observer_pid'],proof['observer_inc'])==
                    (original['participant_id'],original['incarnation'],self.target,1)
                and proof['original_deadline_unix_ms']==original['original_deadline_unix_ms'],D.REFUSED_BINDING)
        # An authentic request/proof can end before this caller or workflow.
        # Cap NEW preparation and this attempt's IO only; any pending frame
        # retains its original bytes/deadline and unresolved commit identity.
        expiry=original['original_deadline_unix_ms']
        now=time.time_ns()//1_000_000
        H.require(now<expiry,D.REFUSED_DEADLINE)
        deadline=min(deadline,cbor.from_f64be(v['end']),time.monotonic()+(expiry-now)/1000)
        H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
        if not v['pending']:
            end=min(deadline,cbor.from_f64be(v['end']),
                time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
            body=dict(v=2,kind=kind,**({'request':signed} if kind == 'cpu-drain-retire' else {'proof':signed}))
            # The transport persists the signed frame before the workflow
            # records its handle. A restart in that interval must recover
            # the exact frame, including its original sequence and deadline.
            raw = cbor.encode(body)
            retained = [frame for frame in f.journal.pending(budget=ReadBudget(end, cancel))
                if (frame.service, frame.method, frame.raw) == ('DynPublication', 'Ack', raw)]
            H.require(len(retained) <= 1, D.UNKNOWN_COMMIT, 'ambiguous original departure frames')
            if retained:
                pending = retained[0]
                f._check_pending(pending)
            else:
                pending = f.owner.transport.prepare('DynPublication','Ack',body,deadline=end,cancel=cancel)
            handle=f._handle(pending)
            # The signed frame is already durable. A lost link write must
            # leave it discoverable by its original identity on this process
            # as well as after restart, without waiting beyond this caller.
            with ReadBudget(deadline,cancel).locked(f.journal.lock), _bounded_statements(
                    f.journal.db, deadline, cancel) as execute:
                linked = dict(v, pending=handle)
                updated = execute('UPDATE trainer_cpu_departure SET raw=? WHERE id=1 AND raw=?',
                                  (cbor.encode(linked), cbor.encode(v)))
                H.require(updated.rowcount == 1,D.PAYLOAD_FORK)
                f._pending[handle] = pending
                v['pending'] = handle
        pending=f._pending.get(v['pending'])
        H.require(pending is not None and f.journal.contains_for_send(pending,
            ReadBudget(min(deadline, pending.deadline), cancel)), D.UNKNOWN_COMMIT)
        # This MAC attempt can end before the original retained mutation.
        # Cap only its IO, leaving the signed bytes and durable deadline exact
        # so cancellation/UNKNOWN cannot renew or retire the operation.
        result=f.owner.transport.send(pending,cancel=_AttemptCancel(deadline,cancel))
        H.require(result.ok,result.status,'original CPU departure RPC refused')
        # The original Ack can succeed before this caller loses its writer.
        # Publish confirmation in memory only once the same frame is durable.
        with ReadBudget(deadline, cancel).locked(f.journal.lock), _bounded_statements(
                f.journal.db, deadline, cancel) as execute:
            execute('INSERT OR REPLACE INTO trainer_cpu_departure VALUES (1,?)',
                (cbor.encode(dict(v, sent=True)),))
            v['sent'] = True
        # Only an original successful RPC or the independently verified
        # original T03 effect below resolves a retained mutation.
        self._forget(deadline=deadline, cancel=cancel)

    def _forget(self,*,verified=None,deadline=None,cancel=None):
        v, fleet = self.value, self.fleet
        handle = v['pending']
        if not handle:
            return
        if verified is None:verified=self.verified
        H.require(v['sent'] or verified is not None, D.UNKNOWN_COMMIT)
        pending = fleet._pending.get(handle)
        journal = fleet.journal
        end = cbor.from_f64be(v['end'])
        budget = ReadBudget(end if deadline is None else min(end, deadline), cancel)
        with budget.locked(journal.lock), _bounded_statements(journal.db, budget.deadline, cancel) as execute:
            if pending is None:
                # Older writers could delete the frame before clearing its
                # link. Only the independently verified effect resolves it.
                H.require(verified is not None
                    and all(fleet._handle(frame) != handle for frame in journal.pending(budget=budget)), D.UNKNOWN_COMMIT)
            cleared = cbor.encode(dict(v, pending=b''))
            execute('BEGIN IMMEDIATE')
            try:
                if pending is not None:
                    removed = execute('DELETE FROM owner_rpc WHERE identity=? AND frame=?',
                        (OwnerRpcJournal.identity(pending), OwnerRpcJournal.frame(pending)))
                    H.require(removed.rowcount == 1, D.UNKNOWN_COMMIT)
                execute('INSERT OR REPLACE INTO trainer_cpu_departure VALUES (1,?)', (cleared,))
                execute('COMMIT')
            except BaseException:
                if journal.db.in_transaction:
                    journal.db.execute('ROLLBACK')
                raise
            v['pending'] = b''
            fleet._pending.pop(handle, None)
            if pending is not None:
                fleet.owner.transport._prepared.pop(OwnerRpcJournal.identity(pending), None)

    def _retain_signed_input(self, retained, cut, expiry, *, deadline, cancel):
        """Keep the first signed departure input and its physical workflow together."""
        db = self.fleet.journal.db
        remaining = (expiry - time.time_ns()//1_000_000)/1000
        end = min(deadline, cut.budget.deadline, cbor.from_f64be(retained['end']),
                  time.monotonic()+remaining)
        original = cbor.encode(self.value)
        raw = cbor.encode(retained)
        with _bounded_statements(db, end, cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                cut._participant_fences()
                cut._check_current()
                updated = execute('UPDATE trainer_cpu_departure SET raw=? WHERE id=1 AND raw=?',
                                  (raw, original))
                H.require(updated.rowcount == 1, D.PAYLOAD_FORK)
                cut._participant_fences()
                cut._check_current()
                H.require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
                execute('COMMIT')
            except BaseException:
                if db.in_transaction:
                    db.execute('ROLLBACK')
                raise
            # A lost reply after COMMIT must leave the live process using
            # exactly the same request and proof it would recover on restart.
            self.value.update(retained)

    def _record_completion(self,signed,verified,cut,*,deadline,cancel):
        # A failed completion write must leave the PID owner's authorization
        # unpublished. A previously settled RPC may already be absent on retry.
        H.require(verified['request']==self.value['request']
            and self.value['proof'] in (b'',signed),D.PAYLOAD_FORK)
        expiry = verified['original_deadline_unix_ms']
        remaining = (expiry - time.time_ns()//1_000_000)/1000
        end = min(deadline, cbor.from_f64be(self.value['end']), time.monotonic()+remaining)
        budget=ReadBudget(end,cancel)
        def check():
            budget.check()
            cut._check_current()
            H.require(time.time_ns()//1_000_000 < expiry,D.REFUSED_DEADLINE)
        check()
        self._forget(verified=verified,deadline=end,cancel=cancel)
        completed=dict(self.value,proof=signed,complete=True)
        raw=cbor.encode(completed)
        db=self.fleet.journal.db
        check()
        with _bounded_statements(db, end, cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                check()
                execute('INSERT OR REPLACE INTO trainer_cpu_departure VALUES (1,?)',(raw,))
                check()
                execute('COMMIT')
            except BaseException:
                if db.in_transaction:db.execute('ROLLBACK')
                raise
        check()
        self.value=completed
        self.verified=verified
        return dict(complete=True,revoke_id=verified['revoke_id'])

    def _poll_donor(self,*,deadline,cancel):
        v=self.value
        # Narrow post-revocation read path. No donor training,
        # signing, lease renewal or fictitious own cut is allowed.
        try:
            signed,verified,cut=self._observation_cut(deadline=deadline,cancel=cancel)
        except DynError as exc:
            if exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE):raise
        else:
            return self._record_completion(signed,verified,cut,deadline=deadline,cancel=cancel)
        if not v['sent']:
            try:self._send('cpu-drain-retire',v['request'],deadline=deadline,cancel=cancel)
            except DynError as exc:
                if exc.status not in (D.REFUSED_AUTH,D.INCARNATION_STALE,D.UNKNOWN_COMMIT,
                    D.RETRY_UNAVAILABLE,D.RETRY_NOT_LEADER):raise
        return dict(complete=False,revoke_id='')

    def _wait_on_cut(self, cut, budget, expiry):
        cut._participant_fences()
        cut._check_current()
        budget.check()
        return dict(complete=False, revoke_id='', source_head_cid=cut.head_cid,
                    source_expiry_unix_ms=expiry, workflow_end=self.value['end'])

    def request(self,body,*,deadline,cancel):
        wait_for_source = type(body) is dict and 'wait_for_source' in body
        if wait_for_source:
            H.require(body['wait_for_source'] is True, D.REFUSED_BINDING)
            body = {key: value for key, value in body.items() if key != 'wait_for_source'}
        H.require(type(body) is dict and set(body) == {'state_digest','rank_digests','steps','pending'}
            and body['steps'] == S.cpu_qualification_steps(self.run) and body['pending'] == 0,D.REFUSED_STATE)
        H.require(self.node_managed and self.fleet.journal.same_boot,D.RETRY_UNAVAILABLE)
        # A fresh MAC query cannot renew the durable workflow while waiting
        # for its locks. Re-read the minimum under those locks too: another
        # original caller can only narrow the retained end in the meantime.
        if self.value is not None:deadline=min(deadline,cbor.from_f64be(self.value['end']))
        budget=ReadBudget(deadline,cancel)
        # The live drain observation and retirement verifier independently
        # reconstruct the handoff. Reuse exact immutable component hashes
        # only within this call, including when it returns a wait for T58.
        with (budget.locked(self.fleet._lock), budget.locked(self.fleet.journal.lock),
              ids.component_digest_scope()):
            H.require(not self.fleet._closing and not self.fleet._closed,D.REFUSED_STATE)
            if self.value is None:
                initial=dict(run=S.RUN_OBJECTS.encode(self.run),physical=cbor.encode(body),request=b'',proof=b'',
                    end=cbor.f64be(time.monotonic()+self.run['limits']['active_workflow_budget_ms']/1000),
                    pending=b'',sent=False,complete=False)
                # Another writer can occupy SQLite after both process locks
                # are acquired. Keep the first committed input and its end
                # across cancellation, including a lost post-commit read.
                with _bounded_statements(self.fleet.journal.db, deadline, cancel) as execute:
                    execute('INSERT OR IGNORE INTO trainer_cpu_departure VALUES (1,?)',(cbor.encode(initial),))
                    row=execute('SELECT raw FROM trainer_cpu_departure WHERE id=1').fetchone()
                    H.require(row is not None,D.UNKNOWN_COMMIT)
                    durable=cbor.decode(row[0])
                    H.require(durable['run'] == initial['run'],D.PAYLOAD_FORK)
                    self.value=durable
            v=self.value
            H.require(v['physical'] == cbor.encode(body),D.PAYLOAD_FORK)
            deadline=min(deadline,cbor.from_f64be(v['end']))
            budget=ReadBudget(deadline,cancel)
            budget.check()
            try:
                if self.pid != self.target and v['request']:
                    return self._poll_donor(deadline=deadline,cancel=cancel)
                self.fleet.learner._check()
                cut=self.fleet.reads.cut(deadline=deadline,cancel=cancel)
                orders=cbor.decode(cut.blob(cut.policy().value['orders_cid']))
                raw=[controls.ORDER.encode(o) for o in orders if o['participant_id'] == self.run['cpu_ownership']['initial_holder']
                    and o['action'] == 'drain']
                H.require(len(raw) == 1,D.RETRY_UNAVAILABLE)
                if self.pid == self.target and v['sent'] and not v['pending'] and v['proof']:
                    original = P.verify_request(v['request'], self.run)
                    H.require(original['order'] == raw[0], D.PAYLOAD_FORK)
                    published = cut._rows.get(('members', '0', P.proof_key(original)))
                    if published == v['proof']:
                        # The signed proof verifier reads the complete original
                        # handoff and every destination fence on this cut.
                        verified = P.verify_proof(published, cut, physical=body)
                        return self._record_completion(published, verified, cut, deadline=deadline, cancel=cancel)
                observation,x=P.completion(cut,raw[0])
                P.verify_physical_handoff(cut, x, body)
                if self.pid != self.target:
                    current=self.fleet.cpu_drain_sources.observe(deadline=deadline,cancel=cancel)
                    H.require(current is not None and current.complete and current.states == observation.states,D.REFUSED_STATE)
                    P.settled(cut,self.pid)
                    missing_slot = False
                    for role in ('donor','target'):
                        key='terminal-slot/'+role+'-'+x['attempt_id']
                        original = cut._rows.get(('ownership','0',key))
                        received = cut._rows.get(('members','0',key))
                        H.require(original is not None and received in (None, original), D.RETRY_UNAVAILABLE,
                                  'terminal slot differs from its original')
                        terminal = M.TERMINAL_SLOT.decode(original)
                        rk = S.rest('capacity-reservation',terminal['participant_id'],terminal['reservation_id'])
                        reservation = cut._rows.get(('members','0',rk))
                        cap = None if reservation is None else M.CAPACITY_RESERVATION.decode(reservation)
                        if cap is not None and cap['state'] == 'RELEASED':
                            H.require(P.terminal_release_matches(cap,terminal),D.REFUSED_RECEIPT)
                        if (received is None or ('members','0','source/'+key) not in cut._rows
                                or cap is None or cap['state'] != 'RELEASED'):
                            missing_slot = True
                    if missing_slot:
                        H.require(wait_for_source and not any(v[k] for k in ('request','proof','pending','sent')),
                                  D.RETRY_UNAVAILABLE, 'wait for original terminal imports and capacity releases before preparing T03')
                        return self._wait_on_cut(cut, budget, controls.ORDER.decode(raw[0])['expiry_unix_ms'])
                    if not v['request']:
                        # Do not retire across an original in-flight heartbeat
                        # or renewal. This is the PID owner's actual submit
                        # lock; no new heartbeat starts once request is saved.
                        with ReadBudget(deadline,cancel).locked(self.heartbeat_lock):
                            H.require(self.heartbeat_idle,D.RETRY_UNAVAILABLE)
                            expiry=min(controls.ORDER.decode(raw[0])['expiry_unix_ms'],
                                time.time_ns()//1_000_000+int((cbor.from_f64be(v['end'])-time.monotonic())*1000))
                            request=dict(v=2,**cut.binding,participant_id=self.pid,incarnation=1,order=raw[0],
                                attempt_id=x['attempt_id'],state_digest=x['state_digest'],source_head_cid=cut.head_cid,
                                original_deadline_unix_ms=expiry)
                            signed=sign_retirement(cut,request,self.fleet.learner.identity.seed,
                                deadline=deadline,cancel=cancel)
                            end=min(cbor.from_f64be(v['end']),
                                time.monotonic()+(expiry-time.time_ns()//1_000_000)/1000)
                            retained=dict(v,request=signed,end=cbor.f64be(end))
                            self._retain_signed_input(retained,cut,expiry,deadline=deadline,cancel=cancel)
                    self._send('cpu-drain-retire',v['request'],deadline=deadline,cancel=cancel)
                else:
                    # This is the actual live adopter's independent source
                    # read, performed before it signs ANY departure proof.
                    key='cpu-retire-request/'+self.run['cpu_ownership']['initial_holder']+'/'+controls.ORDER.decode(raw[0])['order_id']
                    request=cut._rows.get(('members','0',key))
                    r = None if request is None else P.verify_request(request,self.run)
                    if r is None or P.retirement_pending(cut,r,signed_request=request):
                        result = dict(complete=False, revoke_id='')
                        if wait_for_source and not any(v[k] for k in ('proof', 'pending', 'sent')):
                            # Only another accepted head can carry T03/T06.
                            # Keep a retained mutation on its original retry path.
                            expiry = (controls.ORDER.decode(raw[0])['expiry_unix_ms'] if r is None
                                      else r['original_deadline_unix_ms'])
                            return self._wait_on_cut(cut, budget, expiry)
                        return result
                    revoke=verify_departure(cut,observation)
                    H.require(v['request'] in (b'',request),D.PAYLOAD_FORK)
                    if not v['proof']:
                        proof=dict(v=2,**cut.binding,participant_id=r['participant_id'],incarnation=1,
                            observer_pid=self.pid,observer_inc=1,request=request,revoke_id=revoke,
                            source_head_cid=cut.head_cid,observed_unix_ms=time.time_ns()//1_000_000,
                            original_deadline_unix_ms=r['original_deadline_unix_ms'])
                        from mesh.runtime.cpu_departure_signing import sign_proof
                        signed=sign_proof(cut,proof,self.fleet.learner.identity.seed,
                            deadline=deadline,cancel=cancel)
                        self._retain_signed_input(dict(v,request=request,proof=signed),cut,
                            r['original_deadline_unix_ms'],deadline=deadline,cancel=cancel)
                    H.require(v['request'] == request,D.PAYLOAD_FORK)
                    if not v['sent']:self._send('cpu-drain-proof',v['proof'],deadline=deadline,cancel=cancel)
                    published = cut._rows.get(('members','0',P.proof_key(r)))
                    if published == v['proof']:
                        verified=P.verify_proof(v['proof'],cut)
                        return self._record_completion(v['proof'],verified,cut,deadline=deadline,cancel=cancel)
                    if published is None and wait_for_source and v['sent'] and not v['pending']:
                        # The original proof RPC has settled. The accepted
                        # snapshot cannot acquire its row until a successor.
                        return self._wait_on_cut(cut, budget, r['original_deadline_unix_ms'])
            except DynError as exc:
                budget.check()
                if exc.status not in (D.RETRY_UNAVAILABLE,D.RETRY_NOT_LEADER,D.HEAD_BELOW_FLOOR,D.HEAD_STALE,
                    D.UNKNOWN_COMMIT):raise
            return dict(complete=False,revoke_id='')

    def authorized_reap(self):
        # The live target verifies the DONOR's retirement. That observation
        # cannot authorize the target's own rank/session shutdown; it must
        # remain available for the independent departure/control consumers.
        return (self.node_managed and self.pid == self.run['cpu_ownership']['initial_holder']
            and self.verified is not None and self.verified.get('participant_id') == self.pid
            and self.value is not None and self.value['complete'])

    def awaiting_departure(self):
        # The donor is already quiescent after exact I/READY. Do not issue NEW
        # heartbeat/renewal work while resolving its immutable T03 request.
        return self.pid != self.target and self.value is not None and bool(self.value['request'])


def _capture_departure(fleet, owner, stream):
    """Measure both resident states within the physical preparation budget."""
    from mesh.runtime.committed_reads import ReadBudget
    physical_budget=ReadBudget(time.monotonic()+owner.backend.run['limits']['rpc_submit_deadline_ms']/1000,
        fleet.client.endpoint.cancel)
    # Bound the physical preparation before taking its numerical lock.
    # Lifecycle requests retain their separate original deadlines.
    # Both independent tensor captures share only bounded immutable byte
    # arithmetic within this physical preparation. No lifecycle/source or
    # signed RPC result is retained by this scope.
    with physical_budget.locked(owner.backend._lock),cbor.decoding_scope():
        first,second=owner.capture_block(),owner.capture_block()
        H.require(first == second and stream.diagnostics()['pending'] == 0,D.REFUSED_STATE)
        body=dict(state_digest=first.state_digest,rank_digests=list(first.rank_digests()),
            steps=owner.backend.steps,pending=stream.diagnostics()['pending'])
        physical_budget.check()
    # Only the measured digests cross the retirement RPC boundary.
    return body


def finish(fleet, owner, stream, *, state_dir, record_handoff=None):
    """Join the native handoff checkpoint and physical captures before retirement."""
    if record_handoff is None:
        body = _capture_departure(fleet, owner, stream)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1, thread_name_prefix="departure-capture") as worker:
            capture = worker.submit(_capture_departure, fleet, owner, stream)
            record_handoff()
            body = capture.result()
    while True:
        H.require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
        try:
            result=fleet.client.request('CpuDrainFinish',dict(body, wait_for_source=True))
            if result['complete']:return result
            if 'source_head_cid' in result:
                from mesh.runtime.fleet_cpu_window import await_source_successor
                await_source_successor(fleet, owner.backend.run, result,
                    end=cbor.from_f64be(result['workflow_end']))
                continue
        except DynError as exc:
            if exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_STALE,D.HEAD_BELOW_FLOOR,D.UNKNOWN_COMMIT):raise
        time.sleep(.05)


def hold_adopter(fleet):
    """Keep the adopter's original generation alive for external observation.

    Called after genuine finish and its native checkpoint. Supply fresh
    read-only native exports while the actual target remains live: the prior
    request-bound proofs expire even when their head has not changed. Each
    export repeats the original source/lease/fence and query deadline checks.
    No read grants retirement authority or numerical progress. The existing
    supervisor watchdog and signed lifetime still apply.
    """
    run=fleet.run
    H.require(run['v']==2 and run['execution_profile'] in ('cpu','sim')
        and run.get('cpu_lifecycle',{}).get('v')==2,D.REFUSED_POLICY)
    from mesh.runtime.cpu_lifecycle import work_policy
    work_policy(run)
    pid=fleet.client.context['participant_id']
    donor=run['cpu_ownership']['initial_holder']
    if pid==donor:return
    targets=[s['participant_id'] for s in run['cpu_execution']['subjects']
        if s['participant_id']!=donor]
    H.require(targets==[pid] and fleet.client.context['incarnation']==1,D.REFUSED_AUTH)
    from mesh.runtime.accepted_cut_export import checkpoint
    cancel=fleet.client.endpoint.cancel
    interval=run['limits']['rpc_query_deadline_ms']/2000
    while not cancel.wait(interval):
        try:checkpoint(fleet)
        except DynError as exc:
            # A real endpoint EOF can interrupt the current read. Only that
            # cancellation releases the terminal generation normally; every
            # signature, policy, fence or other refusal still propagates.
            if cancel.is_set() and exc.status == D.RETRY_UNAVAILABLE:return
            raise


def settle_cpu_tail(inputs,stream):
    """Dispatch cleanup only for actual retained G obligations.

    Completed ranges have already left the durable client's pending/range
    sets. A new Fence/Abandon after verified retirement cannot use the deleted
    authorization, and grants no additional settlement. Unresolved Issue,
    Complete or an already attempted Abandon still takes the original path;
    every refusal and ambiguous request remains intact.
    """
    state=stream.client.state
    pending=(state['ranges'] or state['pending'] or state['pending_issue'] is not None
        or state.get('pending_issue_reply') is not None or state.get('pending_issue_unknown',False)
        or state.get('pending_complete_unknown',[]) or state['completed'] or state['started']
        or stream._outstanding is not None
        or (state['fence_id'] is not None and not stream._abandoned))
    if not pending:return
    fence=inputs.fence_source()
    if fence is not None:stream.cancel(fence)


class RankDrainProvider:
    """Generation-MAC delivery of the real supervisor's exact held blocks."""
    def __init__(self,fleet,controls):self.fleet,self.controls=fleet,controls
    def drain_source(self,*,deadline=None):
        from mesh.runtime.join_provider import _retry_read
        budget=self.fleet.run['limits']['rpc_query_deadline_ms']/1000
        end=time.monotonic()+budget
        deadline=end if deadline is None else min(end,deadline)
        # Both halves are current reads. A real accepted-head advance can
        # reject either half or their pairing. Reacquire BOTH under this
        # same original allocation; no drain identity, mutation, authority
        # or retirement deadline receives another budget.
        return _retry_read(lambda:self._source(deadline=deadline),budget,
            deadline=deadline,cancel=self.fleet.client.endpoint.cancel)
    def _source(self,*,deadline):
        self.controls.apply_pulled(self.fleet.client.request('CpuDrainControls',{},deadline=deadline)['view'])
        # A signed order can arrive while the rank stays at the same safe point.
        self.controls.poll()
        observed=self.fleet.client.request('CpuDrainObserve',{},deadline=deadline)
        hint=self.controls.pulled_order()
        H.require((not observed['order'] and hint is None) or
            (hint is not None and hint == (self.fleet.run['run_id'],observed['order'])),D.HEAD_BELOW_FLOOR,
            'held blocks and original pulled order must share the current delivery')
        return tuple(observed['held_blocks'])


def bind_controls(fleet,owner,*,state_dir):
    from types import SimpleNamespace
    from mesh.runtime.committed_reads import ReadBudget as BindingBudget
    from mesh.runtime.runtime_controls import RuntimeControls,PulledControlsSource
    from mesh.runtime.runtime_controls_trainer import TrainerControls
    # Physical setup shares the signed CPU preparation cap with its model
    # wait. A cancelled rank cannot be stranded before the handoff caller.
    budget=BindingBudget(time.monotonic()+owner.backend.run['limits']['rpc_submit_deadline_ms']/1000,
        fleet.client.endpoint.cancel)
    budget.check()
    controls=RuntimeControls(None,rank=0,pulled=PulledControlsSource(),
        participant_id=fleet.client.context['participant_id'],incarnation=1,participant_term=1)
    source=RankDrainProvider(fleet,controls)
    trainer=TrainerControls(controls,save_schedule=None,args=SimpleNamespace(output_dir=str(state_dir)),
        rank=0,world_size=1,broadcast=False,drain_provider=source)
    with budget.locked(owner.backend._lock):owner.backend._trainer_controls=trainer
    return trainer
