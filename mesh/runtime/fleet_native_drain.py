"""Native owner drain observations over the original durable drain reader.

An operator order parks productive work while the real I workflow runs. It
does not authorize retirement, a clean exit, or a substitute departure proof.
All 128 ownership rows remain required, including the other 125 CPU shares.
"""
from pathlib import Path
import threading
import time

from mesh.control import schema as S
from mesh.control.controls import ORDER
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_drain import DrainReplayJournal, FleetDrainProvider
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


FIELDS = frozenset(('order', 'held_blocks', 'states', 'completed_blocks', 'head_cid', 'complete'))


class NativeDrainSources:
    def __init__(self, fleet, path):
        self.fleet, self.run = fleet, fleet.learner.run_object
        g = geometry(self.run)
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require(callable(getattr(fleet.reads, 'cut', None)), D.RETRY_UNAVAILABLE)
        self._lock, self._closed, self._budget = threading.RLock(), False, None
        self.journal = DrainReplayJournal(Path(path))
        try:
            self.provider = FleetDrainProvider(self, self, geometry=g, binding=S.binding_of(self.run),
                run_object=self.run, participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
                clock_ms=self.clock_ms, journal=self.journal)
        except BaseException:
            self.journal.close()
            raise

    def _check(self):
        require(self._budget is not None and not self._closed and not self.fleet._closed, D.REFUSED_STATE)
        require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        self._budget.check()

    def cut(self, *, deadline=None):
        # FleetDrainProvider's unchanged checks receive an actual participant
        # cut carrying this caller's cancellation and original allocation.
        self._check()
        end = self._budget.deadline if deadline is None else min(deadline, self._budget.deadline)
        return self.fleet.reads.cut(deadline=end, cancel=self._budget.cancel)

    def clock_ms(self):
        self._check()
        return time.time_ns() // 1_000_000

    def pulled_order(self):
        self._check()
        learner = self.fleet.learner
        learner._check()
        with self._budget.locked(learner._lock):
            view = learner.gate.view
            require(view is not None, D.HEAD_STALE)
            orders = cbor.decode(cbor.encode(view['orders']))
        exact = [o for o in orders if (o['participant_id'], o['incarnation']) ==
            (learner.pid, learner.inc) and o['action'] in ('drain', 'stop')]
        require(len(exact) <= 1, D.REFUSED_BINDING)
        return None if not exact else (self.run['run_id'], ORDER.encode(exact[0]))

    def observe(self, *, deadline, cancel):
        budget = ReadBudget(deadline, cancel)
        with budget.locked(self._lock), budget.locked(self.provider._lock), budget.locked(self.journal.lock):
            require(self._budget is None, D.REFUSED_STATE)
            self._budget = budget
            try:
                self._check()
                value = self.provider.observe(deadline=deadline)
                self.fleet.learner._check()
                self._check()
                return value
            finally:
                self._budget = None

    def request(self, body, *, deadline, cancel):
        require(body == {}, D.REFUSED_BINDING)
        observed = self.observe(deadline=deadline, cancel=cancel)
        if observed is None:
            return dict(order=b'', held_blocks=[], states=[], completed_blocks=[], head_cid=b'', complete=False)
        return dict(order=observed.order_bytes, held_blocks=list(observed.held_blocks),
            states=[dict(block=b, state=state, own_term=term,
                **({} if attempt is None else dict(attempt_id=attempt)))
                for b, state, term, attempt in observed.states],
            completed_blocks=list(observed.completed_blocks), head_cid=observed.head_cid,
            complete=observed.complete)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.journal.close()


class NativeOwnerService:
    """Installed safe-point caller for genuine drain delivery and I work.

    Completed transfers still wait for the independently mounted departure
    protocol. This service cannot turn an empty held-block list into an exit.
    """
    def __init__(self, fleet, bootstrap, state_path):
        from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
        from mesh.runtime.fleet_native_transfer import NativeHandoffService
        require(type(bootstrap) is NativeBootstrap and bootstrap.fleet is fleet, D.REFUSED_BINDING)
        self.fleet, self.bootstrap = fleet, bootstrap
        self.handoffs = NativeHandoffService(fleet, bootstrap, state_path)
        from mesh.runtime.fleet_native_sender import NativeReplaySender
        from mesh.runtime.fleet_native_opening_numerical import enabled as first_install
        self.sender = (NativeReplaySender(fleet) if first_install(fleet.run) and
                       'native_learner_roster' in fleet.run and 'native_fold_round' in fleet.run else None)
        self.retiring = False
        self.departure_complete = False
        self.departures = None
        self.installs = None
        try:
            from mesh.runtime.fleet_native_committed_install import NativeCommittedInstaller
            self.installs = NativeCommittedInstaller(fleet, bootstrap, state_path)
            if 'native_departure' in fleet.run:
                from mesh.runtime.fleet_native_departure_publish import NativeDeparturePublisher
                self.departures = NativeDeparturePublisher(fleet, Path(state_path).with_suffix('.native-proofs.sqlite'))
        except BaseException:
            try:
                self.handoffs.close()
            finally:
                if self.installs is not None:self.installs.close()
            raise

    def training(self, execution, *, skip_owner_service: bool = False):
        """Called after NativeRankHost's full ordinary TrainerMounts check."""
        if not skip_owner_service and self(execution):
            return True
        if 'native_learner_roster' in self.fleet.run and self.fleet.run.get('native_departure', {}).get('v') == 2:
            from mesh.runtime.fleet_native_verifier_inbox import poll as poll_verification
            if poll_verification(self.fleet, execution):
                return True
        from mesh.control.native_faa_paging import accepted_work
        if accepted_work(self.fleet.run):
            from mesh.runtime.fleet_native_faa_round_verifier import poll as poll_faa_proof
            from mesh.runtime.fleet_native_faa_round_copies import poll as poll_faa_copies
            if poll_faa_proof(self.fleet) or poll_faa_copies(self.fleet):
                return True
        if 'native_fold_round' in self.fleet.run and self.fleet.run.get('native_initialization', {}).get('v') == 3:
            from mesh.runtime.fleet_native_trained_verifier_work import poll
            from mesh.runtime.fleet_native_fold_work import poll as poll_packet
            from mesh.runtime.fleet_native_owner_publication import poll as poll_owner
            if (poll(self.fleet) or poll_packet(self.fleet, execution)
                    or poll_owner(self.fleet, execution, self.bootstrap.state_path)):
                return True
        for workflow in self.handoffs.workflows.values():
            if (workflow.value['phase'] == 'done' and workflow.value['install_source'] and
                    self.installs.reconcile_handoff(execution, workflow)):
                return True
        skip_genesis_installs = bool(
            getattr(self.bootstrap, 'local_resumed', False)
            or getattr(self.bootstrap, 'legacy_training_rejoin', False)
            or getattr(self.bootstrap, 'reserved_learner', False)
            or getattr(self.bootstrap, 'non_owner_learner', False)
        )
        if not skip_genesis_installs and self.installs(execution, mounts_checked=skip_owner_service):
            return True
        if self.sender is not None:
            if self.sender.poll(execution._numerical) or self.sender.poll_faa(execution._numerical):
                return True
        if not skip_genesis_installs and self.fleet.run.get('native_faa_seed', {}).get('v') == 2:
            from mesh.runtime.fleet_native_faa_successor import poll as install_faa
            return install_faa(self.bootstrap, execution)
        return False

    def __call__(self, execution):
        require(execution.inputs is self.bootstrap.inputs, D.REFUSED_BINDING)
        if self.continue_departure(execution):
            return True
        if self.departures is not None and self.departures.poll():
            return True
        value = None
        for attempt in range(10):
            try:
                value = self.fleet.client.request('NativeDrainObserve', {})
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                    raise
                if self.fleet.client.endpoint.cancel.wait(0.2):
                    raise DynError(D.REVOKED) from None
        require(type(value) is dict and set(value) == FIELDS and type(value['order']) is bytes and
            type(value['complete']) is bool and all(type(value[k]) is list for k in
                ('held_blocks', 'states', 'completed_blocks')), D.REFUSED_BINDING)
        if value['order']:
            order = ORDER.decode(value['order'])
            require((order['participant_id'], order['incarnation']) ==
                (self.bootstrap.inputs.participant_id, self.bootstrap.inputs.incarnation) and
                order['action'] in ('drain', 'stop') and ids.is_cid(value['head_cid']) and
                time.time_ns() // 1_000_000 < order['expiry_unix_ms'], D.REFUSED_AUTH)
        else:
            require(value == dict(order=b'', held_blocks=[], states=[], completed_blocks=[],
                head_cid=b'', complete=False), D.REFUSED_BINDING)
        if self.handoffs(execution):
            return True
        # An older signed run can complete its original drain without selecting
        # the PID retirement protocol. Its hold below must stay live and
        # cancellable. Only a run selecting departure can enter retirement.
        if value['order'] and value['complete'] and 'native_departure' in self.fleet.run:
            # All local transfer journals must have completed their original
            # physical stop/copy/Activate sequence before the PID owner can
            # retire. The supervisor repeats the full I and G source checks.
            require(self.fleet.run.get('native_departure', {}).get('v') == 2,
                D.RETRY_UNAVAILABLE, 'native PID retirement policy is unavailable')
            matching = [w for w in self.handoffs.workflows.values()
                if w.value['block'] in value['completed_blocks']]
            require(len(matching) == 1 and matching[0].value['phase'] == 'done', D.RETRY_UNAVAILABLE)
            self.retiring = True
            return self.continue_departure(execution)
        if value['order']:
            require(not self.fleet.client.endpoint.cancel.wait(.05), D.REVOKED)
            return True
        return False

    def continue_departure(self, execution):
        require(execution.inputs is self.bootstrap.inputs, D.REFUSED_BINDING)
        if not self.retiring:
            return False
        # After T03 the donor cannot use its own live cut, train, renew or
        # issue a new Fence/Abandon. Only this retained proof protocol runs.
        result = self.fleet.client.request('NativeDrainFinish', {})
        require(type(result) is dict and set(result) == {'complete', 'revoke_id'} and
            type(result['complete']) is bool and
            ((result['complete'] and ids.is_hex32(result['revoke_id'])) or
                (not result['complete'] and result['revoke_id'] == '')), D.REFUSED_BINDING)
        self.departure_complete = result['complete']
        if not self.departure_complete:
            require(not self.fleet.client.endpoint.cancel.wait(.05), D.REVOKED)
        return True

    def close(self):
        try:
            self.handoffs.close()
        finally:
            try:
                if self.departures is not None:
                    self.departures.close()
            finally:
                if self.installs is not None:self.installs.close()
