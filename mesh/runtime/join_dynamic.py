"""Production S2 learner adapter over B/L1 Join and G's trainer client.

lookup_range and clock_source are authenticated relay reads, not etcd clients.
They are required: no roster, local step, grant-reply echo or SSH fallback.
"""
from pathlib import Path

import threading
import time

from mesh.control import schema as S
from mesh.data.clock import ClockReader, StepBoundaryClock
from mesh.data.tiles import CorpusManifest
from mesh.runtime.join_rpc import PooledJoinRpc, PoolGrantTransport
from mesh.runtime.join_control_admission import ready_for_install
from mesh.runtime.join_control_gating import ControlJoinGate
from mesh.runtime.join_control_pack import CommittedJoinPlan, require, blob
from mesh.runtime.join_control_hydration import hydrate_committed, hydrate_learner_cut
from mesh.wire import cbor, envelope
from mesh.wire.status import DynError, DynStatus as D


class ObservationWaitExpired(DynError):
    """The read deadline elapsed while waiting for the learner or head lock."""


class JoinedLearner:
    def __init__(self, session, identity, *, state_dir, lookup_range, clock_source):
        accepted = session.keeper.current()
        require(accepted is not None, D.HEAD_STALE)
        self.session, self.identity = session, identity
        self.run_object = S.RUN_OBJECTS.decode(cbor.encode(accepted.run_object))
        ro = self.run_object
        reply = session.join.reply
        self.pid, self.inc = reply['participant_id'], reply['incarnation']
        require(identity.participant_id == self.pid, D.WRONG_INCARNATION)
        require(reply['composer_count'] == ro['rank_count'], D.RECORD_REJECTED)
        self.composer_ids = tuple(range(reply['composer_base'], reply['composer_base']+reply['composer_count']))
        self.run_object_cid = accepted.head['run_object_cid']
        self.gate = ControlJoinGate(ro, self.pid, self.inc, keeper=session.keeper,
                                   supported_run_versions=(ro['v'],))
        self._view_env = self._view_peer = None
        self.closed = self.stopped = False
        self._lock = threading.RLock()
        self._verified_key = self._verified_body = None
        self.fence_notification_status = None
        require(callable(lookup_range) and callable(clock_source), D.RETRY_UNAVAILABLE,
                'authenticated range and committed clock sources required')
        self.clock = ClockReader(lambda: self._read_clock(clock_source))
        if 'canon_corpus' in ro:
            from mesh.data.canon_authority_state import CanonManifestStore
            raw = blob(session.keeper.fetch, ro['canon_corpus']['manifest_cid'])
            control_pub = session.keeper.trust.control_service_key(
                ro['lineage_id'],
                cbor.decode(raw)['signer_key_id'],
            )
            corpus = CanonManifestStore(raw, control_pub, ro, require_initial_pin=True)
            self.manifest, self.manifest_env = corpus, raw
        else:
            require('corpus_manifest_cid' in ro, D.REFUSED_PREDECESSOR, 'run has no signed corpus')
            raw = blob(session.keeper.fetch, ro['corpus_manifest_cid'])
            corpus = CorpusManifest(raw, lambda kid: session.keeper.trust.control_service_key(ro['lineage_id'], kid))
            require(all(corpus.body[k] == ro[k] for k in S.binding_of(ro)), D.WRONG_RUN)
            self.manifest, self.manifest_env = corpus, raw
        self._lookup_range, self._clock_source = lookup_range, clock_source
        self._state_path = Path(state_dir)/f'grants-{self.inc}.cbor'
        self._wire = PooledJoinRpc(session.pool,
            timeout_s=ro['limits']['rpc_submit_deadline_ms']/1000)
        from mesh.control import learner_tier as _LT
        self._learner_proof_provider = (
            session.sink.current_learner_proof
            if (
                _LT.is_enabled(ro)
                and not getattr(session.join, 'reply_envelope', b'')
                and hasattr(session, 'sink')
                and callable(getattr(session.sink, 'current_learner_proof', None))
            )
            else None
        )
        self._grant_transport = PoolGrantTransport(
            self._wire,
            session.poller.signer,
            learner_proof_provider=self._learner_proof_provider,
        )
        # L2 owns its rank-side client/checkpoint. The local CPU driver creates a
        # client only on first use; provider attachment never creates a second one.
        self._data = None
        self._rank_client_bound = False

    def _local_client(self):
        from mesh.data.trainer import TrainerDataClient
        require(not self._rank_client_bound, D.REFUSED_STATE, 'rank owns the data client')
        if self._data is None:
            self._data = TrainerDataClient(self.pid, self.inc, self.run_object,
                self.manifest, self._grant_transport, lookup_range=self._lookup_range,
                state_path=self._state_path, learner_proof_provider=self._learner_proof_provider)
        return self._data

    def _pull_view(self):
        """Private request snapshot; never read the poller's separately stored pair."""
        from mesh.participant.rpc import pull_view_body
        data = pull_view_body(self.pid)
        signer = self.session.poller.signer
        auth = signer.sign('PullView', data)
        sequence = envelope.open_envelope(auth)['_body']['sequence']
        try:
            peer, reply = self.session.pool.call(
                lambda c, t, cn: c.pull_view(auth, data, timeout_s=t, cancel=cn),
                budget_s=3*self.session.poller.attempt_s,
                attempt_s=self.session.poller.attempt_s,
                retry_head_mismatch=True, verify_reply=self.session.poller.verify_current_reply)
        finally:
            signer.forget_reply('PullView', sequence)
        require(reply.ok, reply.status, 'PullView refused')
        return reply.body, peer

    def _verified(self, raw, peer):
        accepted = self.session.keeper.current()  # freshness still checked every step
        require(accepted is not None, D.HEAD_STALE)
        key = raw, peer, accepted.head_cid
        if key != self._verified_key:
            body = self.session.poller.verify(raw, peer)
            # A floor that changed during verification cannot authorize this view.
            current = self.session.keeper.current()
            require(current is not None and body['head_cid'] == current.head_cid, D.HEAD_BELOW_FLOOR)
            self._verified_key, self._verified_body = key, body
        return self._verified_body

    def refresh(self):
        with self._lock:
            require(not self.closed, D.REFUSED_STATE, 'joiner closed')
            try:
                self.session.poller.refresh()
                # Usually reuse the poller's delivery, avoiding a second PullView.
                raw, peer = self.session.poller.snapshot()
                try:
                    require(raw is not None and peer is not None, D.RETRY_UNAVAILABLE)
                    body = self._verified(raw, peer)
                except DynError as exc:
                    if exc.status == D.INCARNATION_STALE:
                        raise
                    # An older delivered head receives ONE private signed
                    # (envelope, relay) retry, still fully verified.
                    raw, peer = self._pull_view()
                    body = self._verified(raw, peer)
                require(body['run_object_cid'] == self.run_object_cid, D.REFUSED_POLICY,
                        'run amendment requires rebinding learner configuration')
                self._view_env, self._view_peer = raw, peer
                return self._observe_gate(body)
            except DynError as exc:
                self.gate.view = None
                if exc.status == D.INCARNATION_STALE:
                    self.gate.revoked = True
                    self._view_env = self._view_peer = None
                    self._notify_fence()
                    return False
                raise

    def observe_initial(self,*,deadline,cancel=None):
        """Verify the original poller's delivery without another refresh.

        Boot already owns the authenticated head/view producer. A mount may
        wait for its real current input, but cannot start that producer's
        independent contact/PullView budget inside a shorter read query.
        """
        from mesh.participant.session import verify_trainer_view
        from mesh.runtime.committed_reads import ReadBudget
        budget=ReadBudget(deadline,cancel)
        keeper=self.session.keeper
        with budget.locked(self._lock),budget.locked(keeper._lock):
            try:
                require(not self.closed and not self.stopped and not self.gate.revoked,D.REFUSED_STATE)
                raw,peer=self.session.poller.snapshot()
                require(raw is not None and peer is not None,D.RETRY_UNAVAILABLE,
                    'original initial view delivery unavailable')
                accepted=keeper.current()
                require(accepted is not None,D.HEAD_STALE)
                # This is the SAME complete pinned receiver used by poller
                # verification, including relay membership/signature, shape,
                # context/CIDs, embedded snapshot rows and control proofs.
                # Only the poller may adopt a different head for this input.
                body=verify_trainer_view(raw,relay_peer_id=peer,accepted=accepted,fetch=keeper.fetch,
                    participant_id=self.pid,incarnation=self.inc)
                require(body['run_object_cid']==self.run_object_cid,D.REFUSED_POLICY,
                    'run amendment requires rebinding learner configuration')
                result=self._observe_gate(body)
                current=keeper.current()
                require(current is not None and current.head_cid==accepted.head_cid,D.HEAD_BELOW_FLOOR)
                budget.check()
                self.session.pool.set_relay_set(accepted.relay_set)
                self._view_env,self._view_peer=raw,peer
                self._verified_key,self._verified_body=(raw,peer,accepted.head_cid),body
                return result
            except BaseException as exc:
                self.gate.view=None
                if isinstance(exc,DynError):
                    if exc.status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.RETRY_UNAVAILABLE,D.RETRY_NOT_LEADER):
                        self.session.poller.request_refresh()
                    elif exc.status==D.INCARNATION_STALE:
                        self.gate.revoked=True
                        self._notify_fence()
                raise

    def _check(self):
        deadline,cancel = self._wire.request_context
        if deadline is not None:
            return self._check_scoped(deadline,cancel)
        with self._lock:
            require(not self.closed and not self.stopped and not self.gate.revoked
                    and self._view_env is not None, D.REFUSED_STATE)
            try:
                # A changed delivered envelope or accepted floor invalidates the cache.
                raw,peer = self.session.poller.snapshot()
                if raw != self._view_env or peer != self._view_peer:
                    require(self.refresh(), D.INCARNATION_STALE)
                else:
                    try:
                        body = self._verified(self._view_env, self._view_peer)
                    except DynError as exc:
                        if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                            raise
                        require(self.refresh(), D.INCARNATION_STALE)
                        body = self.gate.view
                    self._observe_gate(body)
            except BaseException as exc:
                self.gate.view = None
                if isinstance(exc, DynError) and exc.status == D.INCARNATION_STALE:
                    self.gate.revoked = True
                    self._notify_fence()
                raise

    def _observation_locks(self,deadline,cancel):
        """Join an in-flight adoption without locking out its learner.

        A closing check must not discard a complete source read just because
        adoption briefly owns its lock. Wait within this ORIGINAL query's
        remaining allocation, leaving response time and holding neither lock
        between attempts. Acquiring these locks supplies no accepted input.
        """
        from mesh.runtime.committed_reads import ReadBudget
        budget=ReadBudget(deadline,cancel)
        started = time.monotonic()
        end = started + max(0, deadline - started) * .8
        keeper=self.session.keeper
        budget.check()
        while True:
            if self._lock.acquire(blocking=False):
                if keeper._lock.acquire(blocking=False):return
                self._lock.release()
            require(time.monotonic()<end,D.RETRY_UNAVAILABLE,'observation adoption busy')
            time.sleep(min(.01,max(0,end-time.monotonic())))
            try:
                budget.check()
            except DynError as exc:
                if exc.status == D.REFUSED_DEADLINE:
                    raise ObservationWaitExpired(exc.status, 'observation lock wait expired') from exc
                raise

    def _check_scoped(self,deadline,cancel):
        """Validate a current signed view within this original request.

        The background poller owns native adoption. When delivery trails that
        adoption, obtain the original PullView under a fraction of this MAC
        budget. It must match the already accepted head; this read cannot
        adopt a different head, start an independent refresh or extend a
        prepared mutation's deadline.
        """
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline,cancel)
        budget.check()
        keeper = self.session.keeper
        self._observation_locks(deadline,cancel)
        learner_locked = True
        locked = True
        try:
            require(not self.closed and not self.stopped and not self.gate.revoked
                and self._view_env is not None,D.REFUSED_STATE)
            raw,peer = self.session.poller.snapshot()
            current = keeper.current()
            require(current is not None,D.HEAD_STALE)
            if raw is None or peer is None or envelope.open_envelope(raw)['_body'].get('head_cid') != current.head_cid:
                # An earlier explicit refresh may have obtained its private
                # signed pair after the poller's delivery. That original view
                # still requires the exact CURRENT head and full verification.
                # A CPU head hint obtains a full view whenever native adoption
                # and the poller's signed view differ. Once that delivery
                # catches up, queued same-head hints must not force another
                # full PullView for every use of the private current input.
                # Periodic live polling and all verification below remain.
                if self.run_object.get('cpu_execution',{}).get('v') == 2:
                    self.session.poller.request_head_refresh_once(current.head_cid)
                else:self.session.poller.request_refresh()
                raw,peer = self._view_env,self._view_peer
            if envelope.open_envelope(raw)['_body'].get('head_cid') != current.head_cid:
                # Missing signed input is pure network IO. Do not hold either
                # observation lock while obtaining it: sibling physical
                # sends still need their own full current authorization.
                # PullView names the participant, not this entry head. A
                # response may match a successor the original poller accepted
                # during IO. Reacquisition still requires the exact receiver
                # that validated the returned bytes, never an old cut.
                self.gate.view = None
                keeper._lock.release()
                locked = False
                self._lock.release()
                learner_locked = False
                raw,peer,body = self._pull_current_view(current,deadline=deadline,cancel=cancel)
                budget.check()
                self._observation_locks(deadline,cancel)
                learner_locked = True
                locked = True
                require(not self.closed and not self.stopped and not self.gate.revoked
                    and self._view_env is not None,D.REFUSED_STATE)
                closing = keeper.current()
                require(closing is not None and body['head_cid'] == closing.head_cid,D.HEAD_BELOW_FLOOR)
                self._verified_key,self._verified_body = (raw,peer,closing.head_cid),body
            else:
                body = self._verified(raw,peer)
            require(body['run_object_cid'] == self.run_object_cid,D.REFUSED_POLICY,
                'run amendment requires rebinding learner configuration')
            self._view_env,self._view_peer = raw,peer
            result = self._observe_gate(body)
            budget.check()
            return result
        except BaseException as exc:
            if learner_locked:self.gate.view = None
            if isinstance(exc,DynError):
                if exc.status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.RETRY_UNAVAILABLE,D.RETRY_NOT_LEADER):
                    # Keep the refused original cut refused. A CPU hint joins
                    # native discovery; a changed/missing head or the original
                    # periodic poll still requires its complete signed view.
                    # Re-pulling an unchanged view cannot repair this old cut.
                    # Missing-view IO releases both observation locks above.
                    # Its refused successor still needs the original poller,
                    # even if a same-head pacing hint was already consumed.
                    if self.run_object.get('cpu_execution',{}).get('v') == 2:
                        self.session.poller.request_head_refresh()
                    else:self.session.poller.request_refresh()
                elif exc.status == D.INCARNATION_STALE:
                    self.gate.revoked = True
                    self._notify_fence()
            raise
        finally:
            if locked:keeper._lock.release()
            if learner_locked:self._lock.release()

    def _pull_current_view(self,accepted,*,deadline,cancel):
        """Supply the missing signed input, never permission from a wakeup.

        The entry receiver supplies no head selector: the signed request
        names only the participant. Verify the response under the current
        accepted receiver, including a successor independently adopted by the
        original poller during IO. No head is adopted here. The caller must
        reacquire its locks and recheck that exact response receiver before
        installing the result. Below-floor or unaccepted replies still refuse.
        """
        from mesh.participant.rpc import pull_view_body
        from mesh.participant.session import verify_trainer_view
        from mesh.runtime.committed_reads import ReadBudget
        start=time.monotonic()
        end=start+min(max(0,deadline-start),
            self.run_object['limits']['rpc_query_deadline_ms']/1000)*.4
        budget=ReadBudget(end,cancel)
        budget.check()
        data=pull_view_body(self.pid)
        signer=self.session.poller.signer
        auth=signer.sign('PullView',data)
        sequence=envelope.open_envelope(auth)['_body']['sequence']
        checked=None
        def verify(peer,reply):
            nonlocal checked
            budget.check()
            keeper=self.session.keeper
            with budget.locked(keeper._lock):
                current=keeper.current()
                require(current is not None,D.HEAD_BELOW_FLOOR)
                body=verify_trainer_view(reply.body,relay_peer_id=peer,accepted=current,
                    fetch=keeper.fetch,participant_id=self.pid,incarnation=self.inc)
                budget.check()
                checked=peer,reply.body,body
        try:
            remaining=end-time.monotonic()
            peer,reply=self.session.pool.call(
                lambda c,t,cn:c.pull_view(auth,data,timeout_s=min(t,end-time.monotonic()),cancel=cn),
                budget_s=remaining,attempt_s=min(remaining,self.session.poller.attempt_s),
                cancel=cancel,tick=False,retry_head_mismatch=True,verify_reply=verify)
            require(reply.ok,reply.status,'current PullView refused')
            if checked is None or checked[:2]!=(peer,reply.body):verify(peer,reply)
            budget.check()
            return reply.body,peer,checked[2]
        except DynError as exc:
            if (exc.status==D.REFUSED_DEADLINE and end<=time.monotonic()<deadline
                    and not (cancel is not None and cancel.is_set())):
                # Only this pure query's exhausted allocation is unavailable.
                # Return NO input inside the still-live original caller. An
                # expired caller, cancellation or earlier source refusal keeps
                # its original status; prepared mutations are never renewed.
                raise DynError(D.RETRY_UNAVAILABLE,'original current-view query unavailable') from None
            raise
        finally:
            signer.forget_reply('PullView',sequence)

    def _observe_gate(self, body):
        initial=()
        cpu_initial = self.run_object.get('cpu_ownership', {}).get('initial_holder') == self.pid
        native_initial = 'native_initialization' in self.run_object
        if cpu_initial or native_initial:
            new_blocks = [r['block'] for r in body['own_rows'] if r['state'] == 'ACTIVE' and r['term'] == 1
                          and r['block'] not in (self.gate._active_blocks or ())]
            if new_blocks:
                from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
                deadline, cancel = self._wire.request_context
                end = time.monotonic() + self.run_object['limits']['rpc_query_deadline_ms'] / 1000
                cut = CommittedReadCut(self.session.keeper, binding=S.binding_of(self.run_object),
                    participant_id=self.pid, incarnation=self.inc,
                    budget=ReadBudget(end if deadline is None else min(end, deadline), cancel),
                    expected_head=body['head_cid'])
                if native_initial:
                    from mesh.runtime.native_initial_assignment import NativeInitialAssignment
                    require(len(new_blocks) == 1, D.REFUSED_CAPACITY)
                    initial = (NativeInitialAssignment.from_cut(cut, self.session.anchors, new_blocks[0]),)
                else:
                    from mesh.runtime.cpu_initial_assignment import CpuInitialAssignment
                    initial = (CpuInitialAssignment.from_cut(cut),)
        # TrainerViews embed subject OPEN xfers only. A terminal or retargeted
        # attempt is absent there, so obtain POSITIVE abandonment evidence from
        # the same verified head's CID-bound snapshot, never from omission.
        pending = self.gate._target_attempts
        if not pending:
            return self.gate.observe(body,initial_assignments=initial)
        from mesh.participant.session import snapshot_elems
        from mesh.discovery.records import XFER
        accepted = self.session.keeper.current()
        require(accepted is not None and accepted.head_cid == body['head_cid'], D.HEAD_BELOW_FLOOR)
        rows = []
        for elem in snapshot_elems(self.session.keeper.fetch, accepted.head['xfer_snapshot_cid']):
            if elem['domain'] == 'ownership' and elem['partition'] == '0':
                row = S.ownership_schema('xfer',accepted.run_object).decode(elem['row'])
                require(elem['k'] == 'xfer/'+str(row['block']), D.RECORD_REJECTED)
                if row['block'] in pending:
                    rows.append(row)
        return self.gate.observe(body, target_rows=rows,initial_assignments=initial)

    def _read_clock(self, source):
        self._check()
        sample = source()
        require(sample.get('v') == 1 and sample.get('shard') == 0
                and sample.get('aggregate_seq') == sample.get('clock_seq'), D.REFUSED_BINDING)
        return sample

    def token_clock(self):
        """H's token_clock callable; only G's committed served counter."""
        return self.clock.sample()['served']

    def _notify_fence(self):
        # Latch only; stop()/L2's stopped stream performs Abandon afterwards.
        if self.gate.fence is not None:
            return
        from mesh.control import members as M
        from mesh.participant.session import snapshot_elems
        accepted = self.session.keeper.current()
        if accepted is None:
            return
        for row in snapshot_elems(self.session.keeper.fetch, accepted.head['fence_snapshot_cid']):
            if (row['domain'], row['partition'], row['k']) != ('members', '0', f'fence/{self.pid}/{self.inc}'):
                continue
            fence = M.FENCE_RECORD.decode(row['row'])
            self.gate.fence = fence
            return

    def stop(self):
        """Call AFTER the driver/all ranks have stopped; then notify G of Abandon."""
        self.stopped = True
        if self.gate.fence is None:
            self._notify_fence()
        if self._data is not None and self.gate.fence is not None:
            rid = self.gate.fence['revoke_id']
            if self._data.state['fence_id'] is None:
                try:
                    self.fence_notification_status = self._data.on_fence(rid).status
                except DynError as exc:
                    self.fence_notification_status = exc.status

    def issue(self):
        self._check()
        self.gate.require_training()
        return self._local_client().issue()

    def parts(self, grant):
        for work in self._local_client().parts(grant):
            self._check()
            # C-RC2-26: already issued work belongs to the current step. The
            # trainer owns its step/withdrawal boundary; admission gates Issue.
            yield work

    def record_completed(self, range_id, part, tokens):
        self._check()
        return self._local_client().record_completed(range_id, part, tokens)

    def flush(self):
        self._check()
        return self._local_client().flush()

    def diagnostics(self):
        data = self._data.diagnostics() if self._data is not None else {}
        return dict(data, rank_client_bound=self._rank_client_bound, training_allowed=self.gate.training_allowed,
                    incarnation_revoked=self.gate.revoked,
                    fence_notification_status=self.fence_notification_status)

    def boundary_clock(self, thresholds, *, rank, broadcast, state_path, unsupported_thresholds=()):
        return StepBoundaryClock(self.clock.sample, thresholds, rank=rank, broadcast=broadcast,
            state_path=state_path, unsupported_thresholds=unsupported_thresholds)

    def hydrate_learner(self, install_rank, *, abort_install=None, deadline=None, cancel=None, confirm_install=None):
        """All E/F learner lanes install before any G part can be yielded.

        install_rank verifies and installs model bytes using the supplied signed
        run/head and CID reader, then returns (rank_digest, installed_head_cid).
        D owns rank dispatch; the callback waits for that rank's acknowledgement.
        """
        self.gate.learner_hydrated = False
        accepted, view = self._install_snapshot()
        source = dict(run_object=S.RUN_OBJECTS.decode(cbor.encode(self.run_object)),
            run_object_cid=self.run_object_cid,
            run_object_env=blob(self.session.keeper.fetch, self.run_object_cid),
            head_cid=accepted.head_cid, head_env=accepted.head_env,
            view=view, fetch=self.session.keeper.fetch)
        proof = hydrate_learner_cut(source, install_rank,
                                   timeout_s=self.run_object['timing']['T_coll']/1000,
                                   abort_install=abort_install, deadline=deadline, cancel=cancel)
        self._check()
        current = self.session.keeper.current()
        require(current is not None, D.HEAD_STALE)
        # B3.3.1 periodic republication is normal during a long E/F install.
        # L1 authenticated the source and verifies the current floor; compare
        # lineage and monotone source positions, never latest head CID equality.
        require(all(current.head[k] == accepted.head[k] for k in
                    ('run_genesis_id', 'run_id', 'lineage_id', 'lineage_generation'))
                and current.head['seq'] >= accepted.head['seq']
                and self.gate.view['participant_term']['term'] >= source['view']['participant_term']['term']
                and self.gate.view['policy']['term'] >= source['view']['policy']['term'],
                D.REFUSED_PREDECESSOR)
        require(not self.gate.revoked and self.gate.fence is None, D.INCARNATION_STALE)
        if confirm_install is not None:
            confirm_install(proof)
        self.gate.learner_hydrated = True
        return proof

    def prepare_install(self, block, *, source_pubkey, read_head=None):
        own, xfer = self._current_install_rows(block)
        require(self.session.keeper.clock() < xfer['deadline_unix_ms'], D.REFUSED_DEADLINE)
        head = None
        if 'manifest_cid' not in xfer:
            require(callable(read_head), D.RETRY_UNAVAILABLE, 'authenticated reconstruction head read required')
            head = read_head(block)
        return CommittedJoinPlan.prepare(self.run_object, own, xfer, participant_id=self.pid,
            incarnation=self.inc, fetch=self.session.keeper.fetch, source_pubkey=source_pubkey, head=head,
            keeper=self.session.keeper, supported_run_versions=(self.run_object['v'],))

    def hydrate(self, plan, install_rank, *, abort_install=None):
        self._check()
        require(plan.xfer in self.gate.view['xfer_rows'], D.REFUSED_PREDECESSOR)
        proof = hydrate_committed(plan, install_rank, abort_install=abort_install)
        # Compare immutable assignment rows below, not head publication identity.
        self._check()  # changed attempts or fences invalidate the proof
        require(plan.matches(*self._current_install_rows(plan.xfer['block'])), D.REFUSED_PREDECESSOR)
        self.gate.installed_cut(plan, proof)
        return proof

    def _install_snapshot(self):
        # B3.3.1: one concurrent publication is normal. Revalidate once and
        # capture a matching immutable head/view pair before E/F installation.
        for _ in range(2):
            self._check()
            accepted = self.session.keeper.current()
            if accepted is not None and accepted.head_cid == self.gate.view['head_cid']:
                return accepted, cbor.decode(cbor.encode(self.gate.view))
        require(False, D.HEAD_BELOW_FLOOR, 'install snapshot advanced twice')

    def _current_install_rows(self, block):
        from mesh.participant.session import snapshot_elems
        accepted, view = self._install_snapshot()
        elems = snapshot_elems(self.session.keeper.fetch, accepted.head['own_snapshot_cid'])
        own = next((cbor.decode(e['row']) for e in elems
                    if (e['domain'], e['partition'], e['k']) == ('ownership', '0', f'own/{block}')), None)
        xfer = next((x for x in view['xfer_rows'] if x['block'] == block
                     and (x['to_pid'], x['to_inc']) == (self.pid, self.inc)), None)
        require(own is not None and xfer is not None, D.REFUSED_PREDECESSOR)
        return own, xfer

    def ready(self, plan, proof):
        """Recheck committed rows; never re-fetch model bytes to send READY."""
        self._check()
        own, xfer = self._current_install_rows(plan.xfer['block'])
        require(plan.matches(own, xfer), D.REFUSED_PREDECESSOR)
        require(self.session.keeper.clock() < xfer['deadline_unix_ms'], D.REFUSED_DEADLINE)
        raw = ready_for_install(plan, proof, seed=self.identity.seed)
        signer = self.session.poller.signer
        auth = signer.sign('Ready', raw)
        sequence = envelope.open_envelope(auth)['_body']['sequence']
        try:
            result = self._wire.call('DynSession', 'Ready', auth, raw)
            require(result.ok, result.status, 'READY refused')
        finally:
            signer.forget_reply('Ready', sequence)
        return raw

    def close(self):
        self.closed = True
        self.gate.view = None
        self._wire.close()


def attach_joined_learner(session, identity, *, state_dir, lookup_range, clock_source):
    return JoinedLearner(session, identity, state_dir=state_dir,
                         lookup_range=lookup_range, clock_source=clock_source)


def boot_joiner(ctx, **boot_options):
    """Reuse L1's one-bootstrap, signed-run-object Join; D owns sidecar/ranks."""
    from mesh.participant.boot import DynParticipantBoot
    boot = DynParticipantBoot(**boot_options)
    return boot.boot(ctx), boot.session
