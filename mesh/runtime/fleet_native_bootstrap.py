"""Native step-zero restore permission, separate from training permission.

The signed initializer and original GENESIS assignment authorize physical
restore only. Actual G work remains behind permission(), full TrainerMounts,
and the original committed opening proof. No CPU bootstrap-contributor trust,
probation credit or hardware qualification is created here.
"""
from pathlib import Path
import time

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import BlockAssignment
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


OPERATIONS = frozenset(('NativeBootstrap', 'NativeBootstrapInstalled'))


def supervisor_bootstrap(fleet, op, body, *, deadline, cancel):
    from mesh.wire.status import DynError
    budget = ReadBudget(deadline, cancel)
    for attempt in range(20):
        budget.check()
        try:
            return _supervisor_bootstrap_once(fleet, op, body, deadline=deadline, cancel=cancel)
        except DynError as exc:
            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or attempt >= 19:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                raise
            wait_s = min(0.1, max(0.01, remaining - 0.02))
            time.sleep(wait_s)
            budget.check()


def _supervisor_bootstrap_once(fleet, op, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
    from mesh.runtime.fleet_native_window import reader_for, qualified_owner
    paired = op == 'NativeBootstrap' and type(body) is dict and body.get('opening') is True
    if paired:
        # OpeningObserve reserves the final fifth of its IPC allocation for
        # returning the result. Both reads share that original allocation.
        start = time.monotonic()
        deadline = start + (deadline - start) * .8
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(op in OPERATIONS and type(body) is dict, D.REFUSED_BINDING)
    fields = {'source'}
    if paired:
        fields.add('opening')
    if op == 'NativeBootstrapInstalled':
        fields.update(('block', 'model', 'steps'))
    require(set(body) == fields, D.REFUSED_BINDING)
    run = fleet.learner.run_object
    require(not paired or 'native_initialization' in run, D.REFUSED_POLICY)
    geometry(run)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    root, _, source = SupervisorNativeArtifacts(fleet)._source(cut)
    require(body['source'] == root, D.REFUSED_BINDING)
    desc = source['descriptor']
    from mesh.runtime.fleet_native_payloads import table
    require(desc.get('kind') in ('spark-main-v2','mlx-main-v2') and
            ids.is_cid(desc.get('owner_state')) and desc['owner_state'] in table(source,cut.blob),
            D.RETRY_UNAVAILABLE,'native bootstrap requires its independently signed original owner checkpoint')
    require(qualified_owner(reader_for(fleet, cut)) is True, D.REFUSED_CAPACITY,
            'physical native owner initialization needs original qualified owner eligibility')
    if 'native_initialization' in run:
        from mesh.runtime.fleet_native_initial_publish import initial_source
        source, assignment, head = initial_source(fleet,cut)
        block, origin = source['block'],source['assigned_unix_ms']
        status = cut.policy().value['run_status']
        require(status in ('OPENING','GENESIS','TRAINING'),D.REFUSED_STATE)
    else:
        # ParticipantReads may shorten the enclosing RPC to its own query
        # allocation. The compound read must use that exact cut and budget.
        snapshot = fleet.opening.snapshot(deadline=cut.budget.deadline, cut=cut, cancel=cut.budget.cancel)
        require(snapshot['run_status'] in ('GENESIS', 'TRAINING'), D.REFUSED_STATE)
        status = snapshot['run_status']
        assignment = BlockAssignment.from_bytes(snapshot['assignment'])
        blocks = assignment.blocks_for(fleet.learner.pid, fleet.learner.inc)
        require(len(blocks) == 1, D.REFUSED_CAPACITY, 'native bootstrap requires one real owner share')
        block = blocks[0]
        own, head = cut.ownership(block).value, cut.head(block)
        require(own['state'] == 'ACTIVE' and own['term'] == head.value['term'] == head.value['fold_seq'] == 1,
                D.REFUSED_PREDECESSOR, 'bootstrap cannot replay over a trained or transferred owner head')
        origin = fleet.opening.sources.ready_origin(cut, block)
    now_ms = time.time_ns() // 1_000_000
    if S.legacy_trunk_home_enabled(run) and fleet.learner.inc > 1 and status == 'TRAINING':
        end = now_ms + run['timing']['T_ready']
    else:
        end = origin + run['timing']['T_ready']
        require(origin <= now_ms < end, D.REFUSED_DEADLINE)
    if op == 'NativeBootstrapInstalled':
        require(head is not None,D.REFUSED_PREDECESSOR)
        require(type(body['steps']) is int and body['steps'] == 0 and body['block'] == block,
                D.REFUSED_STATE)
        from mesh.runtime.fleet_native_state import SupervisorNativeState
        # This SAME reader checks every numerical/optimizer/intake/lineage
        # byte against the original accepted E payload and repeats fences.
        state = SupervisorNativeState(fleet)
        report = state.request('NativeStateInstalled',
            dict(block=block, model=body['model']), deadline=deadline, cancel=cancel)
        require(report['head_digest'] == ids.sha256(head.raw), D.HEAD_BELOW_FLOOR)
        try:
            cut._check_current()
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            # Routine heartbeats advance head_cid while NativeStateInstalled
            # verifies multi-hundred-MiB state pages; re-verify the exact
            # bootstrap source, head, status, and T_ready on the current head.
            cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
            root2, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
            require(root2 == root, D.REFUSED_BINDING)
            if 'native_initialization' in run:
                from mesh.runtime.fleet_native_initial_publish import initial_source
                source2, _, head2 = initial_source(fleet, cut)
                require(source2['block'] == block and head2 is not None and head2.raw == head.raw,
                        D.REFUSED_PREDECESSOR)
                require(cut.policy().value['run_status'] in ('OPENING', 'GENESIS', 'TRAINING'),
                        D.REFUSED_STATE)
            else:
                head2 = cut.head(block)
                require(head2.raw == head.raw, D.REFUSED_PREDECESSOR)
            require(origin <= time.time_ns() // 1_000_000 < end, D.REFUSED_DEADLINE)
        state.retain_install(cut, block, report, initial=True)
        result = report
    else:
        result = dict(v=1, run=S.RUN_OBJECTS.encode(run), source=root, assignment=assignment.to_bytes(),
            block=block, head=b'' if head is None else head.raw, run_status=status,
            original_deadline_unix_ms=end, source_head_cid=cut.head_cid)
        if paired:
            observed = fleet._opening_snapshot(deadline=cut.budget.deadline, cancel=cancel, cut=cut)
            require(S.RUN_OBJECTS.encode(observed['run_object']) == result['run'], D.WRONG_RUN)
            require(observed['run_status'] == status, D.HEAD_BELOW_FLOOR)
            if status in ('GENESIS', 'TRAINING'):
                released = BlockAssignment.from_bytes(observed['assignment'])
                require(released.binding == assignment.binding and released.geometry == assignment.geometry
                        and released.own_bytes == assignment.own_bytes
                        and released.composer_layout == assignment.composer_layout, D.REFUSED_BINDING)
            require(time.time_ns() // 1_000_000 < end, D.REFUSED_DEADLINE)
            result.update(v=2, opening=observed)
    cut._participant_fences()
    cut._check_current()
    fleet.learner._check()
    budget.check()
    return result


class NativeBootstrap:
    """Trusted installed source composer; permission is scoped to restore.

    This object is never deserialized from a packet or returned as a capability.
    On exit its callback again requires normal training permission. A failed
    physical attach is discarded before releasing its bootstrap scope.
    """
    def __init__(self, fleet, inputs, source, state_path, *, local_resumed=False, reserved_learner=False, open_admission_record=None):
        self.fleet, self.inputs, self.source = fleet, inputs, source
        self.state_path = Path(state_path)
        self.local_resumed = bool(local_resumed)
        self.reserved_learner = bool(reserved_learner)
        self.open_admission_record = open_admission_record
        self.non_owner_learner = bool(reserved_learner or open_admission_record is not None)
        self.snapshot = None
        self._active = False
        self._identity = None
        self._end = None
        self._owner_operation = None
        self._head = None

    @property
    def legacy_training_rejoin(self) -> bool:
        """True when a legacy_home participant rejoins at incarnation > 1.

        Covers both local-checkpoint resume (``local_resumed=True``) and cold
        rejoin before the first local checkpoint has been written
        (``local_resumed=False``), where genesis opening already completed at
        incarnation 1 and the run is already in ``TRAINING``.
        """
        return bool(
            S.trunk_authority_of(self.inputs.run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME
            and int(self.inputs.incarnation) > 1
        )

    def request(self, op, body):
        from mesh.wire.stability_switches import transient_refusal_retry_enabled
        require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
        require(self._end is None or time.monotonic() < self._end, D.REFUSED_DEADLINE)
        widened = transient_refusal_retry_enabled()
        retried_ops = (
            'OwnerRelays', 'NativeBootstrap', 'OpeningObserve', 'NativeStateSnapshot',
            'StatePageRead', 'NativeSource', 'NativeSourceRead', 'NativeBootstrapInstalled',
        ) + (('NativeReport',) if widened else ())
        if op not in retried_ops:
            return self.fleet.client.request(op, body, deadline=self._end)
        _BOOT_TRANSIENT = (
            (
                D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE,
                D.RELAY_BUSY, D.RATE_LIMITED, D.REFUSED_PREDECESSOR,
            )
            if widened
            else (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE)
        )
        for attempt in range(20):
            require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
            require(self._end is None or time.monotonic() < self._end, D.REFUSED_DEADLINE)
            try:
                return self.fleet.client.request(op, body, deadline=self._end)
            except DynError as exc:
                if op == 'NativeBootstrap' and exc.status == D.REFUSED_AUTH and attempt < 19:
                    try:
                        obs = self.fleet.client.request('OpeningObserve', {}, deadline=self._end)
                    except DynError:
                        obs = None
                    if type(obs) is dict and obs.get('run_status') == 'TRAINING':
                        try:
                            self.fleet.client.request('NativeReport', dict(
                                steps=0, tokens=0, elapsed_ns=0, healthy=True, phase='training_ready',
                            ), deadline=self._end)
                        except DynError:
                            pass
                        if self._end is not None and time.monotonic() + 0.5 >= self._end:
                            raise
                        if self.fleet.client.endpoint.cancel.wait(0.5):
                            raise DynError(D.REVOKED, 'bootstrap request cancelled') from None
                        continue
                retry_bridge = (
                    widened
                    and exc.status == D.REFUSED_LIMIT
                    and (getattr(exc, 'origin', 'local') == 'bridge_limit' or 'rank bridge' in str(exc))
                )
                if (exc.status not in _BOOT_TRANSIENT and not retry_bridge) or attempt >= 19:
                    raise
                if self._end is not None and time.monotonic() + 0.05 >= self._end:
                    raise
                if self.fleet.client.endpoint.cancel.wait(0.05):
                    raise DynError(D.REVOKED, 'bootstrap request cancelled') from None

    def check(self):
        require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
        paired = 'native_initialization' in self.inputs.run_object
        request = dict(source=self.source)
        if paired:
            request['opening'] = True
        value = self.request('NativeBootstrap', request)
        fields = {'v', 'run', 'source', 'assignment', 'block', 'head', 'run_status',
                  'original_deadline_unix_ms', 'source_head_cid'}
        if paired:
            fields.add('opening')
        require(type(value) is dict and set(value) == fields and
            type(value['v']) is int and value['v'] == (2 if paired else 1) and value['source'] == self.source and
            value['run'] == S.RUN_OBJECTS.encode(self.inputs.run_object) and
            ids.is_cid(value['source_head_cid']) and type(value['block']) is int and type(value['head']) is bytes and
            value['run_status'] in (('OPENING','GENESIS','TRAINING')
                if 'native_initialization' in self.inputs.run_object else ('GENESIS','TRAINING')),
            D.REFUSED_BINDING)
        if paired:
            observed = value['opening']
            require(type(observed) is dict and observed.get('run_status') == value['run_status']
                    and observed.get('participant_id') == self.inputs.participant_id
                    and observed.get('incarnation') == self.inputs.incarnation
                    and observed.get('run_object') == self.inputs.run_object, D.REFUSED_BINDING)
        assignment = BlockAssignment.from_bytes(value['assignment'])
        require(assignment.binding == S.binding_of(self.inputs.run_object) and
            assignment.geometry == geometry(self.inputs.run_object) and
            assignment.blocks_for(self.inputs.participant_id, self.inputs.incarnation) == (value['block'],),
            D.REFUSED_BINDING)
        require(type(value['original_deadline_unix_ms']) is int and
                time.time_ns() // 1_000_000 < value['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        if value['head']:
            from mesh.runtime.backbone.dyn_handlers import publication as E
            head=E.HEAD.decode(value['head'])
            require((head['block'],head['term'],head['fold_seq'])==(value['block'],1,1),D.REFUSED_PREDECESSOR)
            require(self._head is None or self._head == value['head'],D.PAYLOAD_FORK,
                    'native bootstrap cannot move its accepted initial head')
        else:
            require('native_initialization' in self.inputs.run_object and self._head is None,
                    D.HEAD_BELOW_FLOOR)
        identity = (self.source, value['block'], value['original_deadline_unix_ms'],
                    assignment.own_bytes, assignment.composer_layout)
        require(self._identity is None or identity == self._identity, D.PAYLOAD_FORK,
                'native bootstrap requires the original owner rows, composers and assignment deadline')
        if self._end is None:
            self._end = time.monotonic() + max(0, (value['original_deadline_unix_ms'] -
                                                  time.time_ns() // 1_000_000) / 1000)
        self._identity, self.snapshot, self._head = identity, value, value['head'] or None
        return value

    def permission(self):
        if self._owner_operation is not None:
            self._owner_operation.check()
            require(self.inputs.fence_source() is None, D.REFUSED_AUTH)
            return self.inputs.clock_source()
        if not self._active:
            from mesh.runtime.fleet_provider import permission
            return permission(self.inputs)
        if self.local_resumed or self.legacy_training_rejoin or self.non_owner_learner:
            require(
                self.snapshot is not None
                and self.snapshot.get('run_status') == 'TRAINING'
                and S.trunk_authority_of(self.inputs.run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME,
                D.REFUSED_STATE,
            )
            require(self.inputs.fence_source() is None, D.REFUSED_AUTH)
            return self.inputs.clock_source()
        self.check()
        require(self.inputs.fence_source() is None, D.REFUSED_AUTH)
        return self.inputs.clock_source()

    def attach(self, factory):
        require(not self._active, D.REFUSED_STATE)
        if self.non_owner_learner:
            run = self.inputs.run_object
            require(
                S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME,
                D.REFUSED_POLICY,
                'non-owner learner attach requires legacy_home trunk authority',
            )
            from mesh.control import open_admission as OA
            is_reserved = S.is_native_reserved(run, self.inputs.participant_id, self.inputs.incarnation)
            is_open = (
                OA.is_enabled(run)
                and type(self.open_admission_record) is dict
                and self.open_admission_record.get('participant_id') == self.inputs.participant_id
                and self.open_admission_record.get('binding') == S.binding_of(run)
                and self.open_admission_record['incarnation_min'] <= int(self.inputs.incarnation) <= self.open_admission_record['incarnation_max']
            )
            require(
                is_reserved or is_open,
                D.REFUSED_CAPACITY,
                'participant is neither a signed reserved nor validator-admitted participant',
            )
            obs_deadline = time.monotonic() + max(
                60.0, run['timing'].get('T_open_max', 600_000) / 1000.0
            )
            obs = None
            while True:
                require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
                require(time.monotonic() < obs_deadline, D.REFUSED_DEADLINE)
                try:
                    cand = self.fleet.client.request('OpeningObserve', {})
                except DynError as exc:
                    if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                        raise
                    self.fleet.client.endpoint.cancel.wait(0.5)
                    continue
                if type(cand) is dict and cand.get('run_status') == 'TRAINING' and type(cand.get('assignment')) is bytes:
                    obs = cand
                    break
                if type(cand) is dict and cand.get('run_status') in ('OPENING', 'GENESIS'):
                    self.fleet.client.endpoint.cancel.wait(0.5)
                    continue
                raise DynError(D.REFUSED_STATE, f"unexpected run_status={cand.get('run_status') if type(cand) is dict else None}")
            require(
                obs.get('run_object') == run
                and (obs.get('participant_id'), obs.get('incarnation'))
                == (self.inputs.participant_id, self.inputs.incarnation),
                D.REFUSED_BINDING,
                'reserved learner OpeningObserve identity differs from signed run',
            )
            assignment = BlockAssignment.from_bytes(obs['assignment'])
            require(
                assignment.binding == S.binding_of(run)
                and assignment.geometry == geometry(run)
                and assignment.blocks_for(self.inputs.participant_id, self.inputs.incarnation) == ()
                and (self.inputs.participant_id, 1) not in assignment.composer_map,
                D.REFUSED_BINDING,
                'reserved learner must hold zero founding owner blocks',
            )
            self.snapshot = dict(
                v=1,
                run=S.RUN_OBJECTS.encode(run),
                source=self.source,
                assignment=obs['assignment'],
                block=-1,
                head=b'',
                run_status='TRAINING',
                reserved=True,
            )
            if self._end is None:
                self._end = time.monotonic() + max(
                    60.0, run['timing'].get('T_ready', 600_000) / 1000.0
                )
            self._active = True
            backend = None
            try:
                backend = factory()
                from mesh.node_supervisor.benchmark import Progress
                health, progress = backend.health(), backend.progress()
                steps = health['optimizer_steps']
                if self.local_resumed:
                    require(
                        type(progress) is Progress and type(steps) is int and steps > 0 and progress.tokens > 0,
                        D.REFUSED_PREDECESSOR,
                        'reserved learner local checkpoint resume requires positive restored steps and tokens',
                    )
                else:
                    require(
                        type(progress) is Progress and type(steps) is int and steps == 0 and progress.tokens == 0,
                        D.REFUSED_PREDECESSOR,
                        'reserved learner fresh attach requires the step-zero boundary',
                    )
                healthy = not (health.get('tainted') or health.get('fault'))
                self.request('NativeReport', dict(steps=steps, tokens=progress.tokens,
                                                   elapsed_ns=progress.elapsed_ns,
                                                   healthy=healthy, phase=health['phase']))
                require(healthy, D.REFUSED_STATE, 'reserved learner backend fault')
                from mesh.runtime import fleet_native_hydration
                if fleet_native_hydration.legacy_home_selected(run):
                    fleet_native_hydration.hydrate_legacy_home(
                        self, backend, None, local_resumed=self.local_resumed, reserved=True,
                    )
                print(
                    f'NativeBootstrap.attach complete reserved=True local_resumed={self.local_resumed} '
                    f'steps={steps}; entering NativeRankHost',
                    flush=True,
                )
                return backend
            except BaseException:
                if backend is not None:
                    backend.discard()
                raise
            finally:
                self._active = False
        if self.local_resumed or self.legacy_training_rejoin:
            require(
                S.trunk_authority_of(self.inputs.run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME,
                D.REFUSED_POLICY,
                'local checkpoint resume requires legacy_home trunk authority',
            )
            obs_deadline = time.monotonic() + max(
                10.0, self.inputs.run_object['timing'].get('T_ready', 600_000) / 1000.0
            )
            while True:
                require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
                require(time.monotonic() < obs_deadline, D.REFUSED_DEADLINE)
                try:
                    obs = self.fleet.client.request('OpeningObserve', {})
                    break
                except DynError as exc:
                    if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                        raise
                    self.fleet.client.endpoint.cancel.wait(0.5)
            require(
                type(obs) is dict
                and obs.get('run_status') == 'TRAINING'
                and obs.get('run_object') == self.inputs.run_object
                and (obs.get('participant_id'), obs.get('incarnation'))
                == (self.inputs.participant_id, self.inputs.incarnation)
                and type(obs.get('assignment')) is bytes,
                D.REFUSED_STATE,
                'local checkpoint resume requires committed TRAINING assignment',
            )
            assignment = BlockAssignment.from_bytes(obs['assignment'])
            blocks = assignment.blocks_for(self.inputs.participant_id, self.inputs.incarnation)
            if not blocks and self.inputs.incarnation > 1:
                blocks = assignment.blocks_for(self.inputs.participant_id, 1)
            require(len(blocks) == 1, D.REFUSED_CAPACITY,
                    f'expected 1 owner block for resume of {self.inputs.participant_id[:12]} inc={self.inputs.incarnation}, got {blocks}')
            self.snapshot = dict(
                v=1,
                run=S.RUN_OBJECTS.encode(self.inputs.run_object),
                source=self.source,
                assignment=obs['assignment'],
                block=blocks[0],
                head=b'',
                run_status='TRAINING',
            )
            if self._end is None:
                self._end = time.monotonic() + max(
                    60.0, self.inputs.run_object['timing'].get('T_ready', 600_000) / 1000.0
                )
            self._active = True
            backend = None
            try:
                backend = factory()
                from mesh.node_supervisor.benchmark import Progress
                health, progress = backend.health(), backend.progress()
                steps = health['optimizer_steps']
                if self.local_resumed:
                    require(
                        type(progress) is Progress and type(steps) is int and steps > 0 and progress.tokens > 0,
                        D.REFUSED_PREDECESSOR,
                        'local checkpoint resume requires positive restored optimizer steps and tokens',
                    )
                else:
                    require(
                        type(progress) is Progress and type(steps) is int and steps == 0 and progress.tokens == 0,
                        D.REFUSED_PREDECESSOR,
                        'cold legacy_home TRAINING rejoin requires genesis zero optimizer steps and tokens',
                    )
                healthy = not (health.get('tainted') or health.get('fault'))
                self.request('NativeReport', dict(steps=steps, tokens=progress.tokens,
                                                   elapsed_ns=progress.elapsed_ns,
                                                   healthy=healthy, phase=health['phase']))
                require(healthy, D.REFUSED_STATE, 'native resume backend fault')
                from mesh.runtime import fleet_native_hydration
                if fleet_native_hydration.legacy_home_selected(self.inputs.run_object):
                    fleet_native_hydration.hydrate_legacy_home(
                        self, backend, None, local_resumed=self.local_resumed
                    )
                return backend
            except BaseException:
                if backend is not None:
                    backend.discard()
                raise
            finally:
                self._active = False
        if 'native_initialization' in self.inputs.run_object:
            wait_deadline = time.monotonic() + max(
                1.0, self.inputs.run_object['timing'].get('T_open_max', 600_000) / 1000.0
            )
            while True:
                try:
                    self.check()
                    break
                except DynError as exc:
                    if exc.status == D.REFUSED_AUTH and callable(getattr(self.fleet.client, 'request', None)):
                        signaled = False
                        try:
                            obs = self.fleet.client.request('OpeningObserve', {})
                            if type(obs) is dict and obs.get('run_status') == 'TRAINING':
                                self.fleet.client.request('NativeReport', dict(
                                    steps=0, tokens=0, elapsed_ns=0,
                                    healthy=True, phase='training_ready',
                                ))
                                signaled = True
                        except DynError as obs_exc:
                            from mesh.control import open_admission as _OA_boot
                            if _OA_boot.is_enabled(self.inputs.run_object):
                                if obs_exc.status in (
                                    D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE,
                                    D.RETRY_NOT_LEADER, D.RELAY_BUSY, D.RATE_LIMITED,
                                ):
                                    try:
                                        self.fleet.client.request('NativeReport', dict(
                                            steps=0, tokens=0, elapsed_ns=0,
                                            healthy=True, phase='training_ready',
                                        ))
                                    except DynError:
                                        pass
                                    signaled = True
                            else:
                                signaled = obs_exc.status in (
                                    D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE,
                                )
                        if signaled:
                            require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
                            require(
                                time.monotonic() < wait_deadline,
                                D.REFUSED_DEADLINE,
                                'timed out waiting for training entitlement after TRAINING release',
                            )
                            self.fleet.client.endpoint.cancel.wait(0.5)
                            continue
                        raise
                    if exc.status not in (
                        D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.RELAY_BUSY, D.RATE_LIMITED,
                        D.REFUSED_RECEIPT, D.REFUSED_TERM,
                        D.REFUSED_STATE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.REFUSED_PREDECESSOR,
                    ):
                        raise
                    require(not self.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
                    require(
                        time.monotonic() < wait_deadline,
                        D.REFUSED_DEADLINE,
                        'timed out waiting for initial native owner assignments',
                    )
                    if callable(getattr(self.fleet.client, 'request', None)):
                        try:
                            obs = self.fleet.client.request('OpeningObserve', {})
                            if obs.get('run_status') not in ('OPENING', 'GENESIS', 'TRAINING'):
                                raise DynError(D.REFUSED_STATE, f"run_status={obs.get('run_status')}")
                        except DynError as obs_exc:
                            if obs_exc.status not in (
                                D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.RELAY_BUSY, D.RATE_LIMITED,
                                D.HEAD_BELOW_FLOOR, D.HEAD_STALE,
                            ):
                                raise
                    self.fleet.client.endpoint.cancel.wait(0.5)
        else:
            self.check()
        self._active = True
        backend = None
        try:
            backend = factory()
            from mesh.node_supervisor.benchmark import Progress
            health, progress = backend.health(), backend.progress()
            steps = health['optimizer_steps']
            require(type(progress) is Progress and type(steps) is int and steps == 0 and progress.tokens == 0,
                    D.REFUSED_PREDECESSOR, 'native bootstrap requires the real step-zero boundary')
            healthy = not (health.get('tainted') or health.get('fault'))
            # R1 can observe the real initial baseline while the original E/FAA
            # receipts are outstanding. A zero report cannot advance its clock.
            self.request('NativeReport', dict(steps=steps, tokens=progress.tokens, elapsed_ns=progress.elapsed_ns,
                                               healthy=healthy, phase=health['phase']))
            require(healthy, D.REFUSED_STATE, 'native bootstrap backend fault')
            self.install(backend)
            print(f'NativeBootstrap.attach block={self.snapshot["block"]} install done', flush=True)
            trunk = self.inputs.run_object.get('native_trunk_model', {})
            if trunk.get('v') in (2, 3, 4, 5) and self.source == trunk['export_cid']:
                from mesh.runtime.fleet_native_trunk import verify_resident
                fragments = verify_resident(self, backend)
                if trunk['v'] in (3, 4, 5):
                    from mesh.runtime.fleet_native_trunk_publish import publish
                    publish(self, fragments)
                print(f'NativeBootstrap.attach block={self.snapshot["block"]} trunk verify/publish done', flush=True)
            if 'native_faa_seed' in self.inputs.run_object:
                from mesh.runtime.fleet_native_faa_publish import publish
                publish(self, backend)
                if self.inputs.run_object.get('native_initialization', {}).get('v') == 3:
                    from mesh.runtime.fleet_native_faa_verifier import serve
                    serve(self, backend)
                print(f'NativeBootstrap.attach block={self.snapshot["block"]} faa publish done', flush=True)
            from mesh.runtime.fleet_native_opening import NativeStep0Ready
            NativeStep0Ready(self, backend).run_ready()
            print(f'NativeBootstrap.attach block={self.snapshot["block"]} NativeStep0Ready done', flush=True)
            if trunk.get('v') in (3, 4, 5) and 'native_learner_roster' in self.inputs.run_object:
                from mesh.control.native_learner_roster import trains
                from mesh.runtime.fleet_native_trunk import verify_learner_replica
                if trains(self.inputs.run_object, self.inputs.participant_id, self.inputs.incarnation):
                    fragments = verify_learner_replica(self, backend)
            if 'native_faa_seed' in self.inputs.run_object:
                from mesh.runtime.fleet_native_faa_install import install
                records = install(self, backend)
            from mesh.runtime import fleet_native_opening_numerical as opening
            run = self.inputs.run_object
            if opening.enabled(run):
                from mesh.control.native_learner_roster import trains
                from mesh.participant.backends.spark import SparkAttachment
                capacity_class = 'spark-gb10-128' if type(backend) is SparkAttachment else 'm5max-128'
                if ((capacity_class == run['recompute_policy']['canonical_class']
                     or run.get('native_learner_roster', {}).get('v') == 2)
                        and trains(run, self.inputs.participant_id, self.inputs.incarnation)):
                    from mesh.runtime import fleet_native_hydration
                    if fleet_native_hydration.selected(run):
                        fleet_native_hydration.hydrate(self, backend, fragments, records)
                    else:
                        opening.verify_checkpoint(self, backend)
            from mesh.runtime import fleet_native_hydration
            if fleet_native_hydration.legacy_home_selected(run):
                fleet_native_hydration.hydrate_legacy_home(self, backend, records, local_resumed=False)
            from mesh.runtime.host_memory_reclaim import reclaim_host_memory
            reclaim_host_memory(reason='pre_training_entry')
            self.check()
            print(f'NativeBootstrap.attach complete block={self.snapshot["block"]}; entering NativeRankHost', flush=True)
            return backend
        except BaseException:
            if backend is not None:backend.discard()
            raise
        finally:
            self._active = False

    def install(self, backend):
        from mesh.runtime.fleet_native_pages import read_verified_state, stage_fold_pages
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        current = self.check()
        initial = 'native_initialization' in self.inputs.run_object
        if self.inputs.run_object.get('native_initialization', {}).get('v') == 3 and current['run_status'] in ('OPENING', 'GENESIS'):
            from mesh.runtime.fleet_native_first_proof import serve
            serve(self)
            current = self.check()
        if not current['head'] or (initial and
                self.state_path.with_suffix('.native-initial.sqlite').exists()):
            from mesh.runtime.fleet_native_initial_publish import NativeInitialPublication
            NativeInitialPublication(self,backend).run_initial()
            current = self.check()
            require(bool(current['head']),D.RETRY_UNAVAILABLE)
        if initial:
            require(self.fleet.pending() == [],D.UNKNOWN_COMMIT,
                    'native bootstrap cannot bypass an unresolved original owner RPC')
        snapshot = None
        for attempt in range(10):
            try:
                snapshot = self.request('NativeStateSnapshot', dict(block=current['block']))
                require(snapshot['head'] == current['head'], D.HEAD_BELOW_FLOOR)
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or attempt >= 9:
                    raise
                current = self.check()
        print(f"NativeBootstrap.install block={current['block']} NativeStateSnapshot done", flush=True)
        head = HEAD_RECORD.decode(current['head'])
        doc = P.describe(snapshot['model'], run_object=self.inputs.run_object,
            block=current['block'], term=head['term'], fold_seq=head['fold_seq'])
        require(doc is not None and doc['v'] == 5, D.REFUSED_POLICY)
        from concurrent.futures import ThreadPoolExecutor
        from mesh.node_supervisor.rank_bridge import RankClient
        def _read_page(cid):
            return self.request('StatePageRead', dict(cid=cid))['raw']
        if isinstance(self.fleet.client, RankClient) or type(self.fleet.client).__name__ == 'RankClient':
            with ThreadPoolExecutor(max_workers=3, thread_name_prefix='install-read') as _read_pool:
                def _read_batch(cids):
                    out = {}
                    for off in range(0, len(cids), 16):
                        chunk = cids[off:off + 16]
                        for cid, raw in zip(chunk, _read_pool.map(_read_page, chunk)):
                            out[cid] = raw
                    return out
                _read_page.read_batch = _read_batch
                state = read_verified_state(doc, _read_page,
                    run_object=self.inputs.run_object, deadline=self._end,
                    cancel=self.fleet.client.endpoint.cancel)
        else:
            state = read_verified_state(doc, _read_page,
                run_object=self.inputs.run_object, deadline=self._end,
                cancel=self.fleet.client.endpoint.cancel)
        print(f"NativeBootstrap.install block={current['block']} StatePageRead done", flush=True)
        require(state.block == current['block'] and state.state_digest == snapshot['state_digest']
                and list(state.rank_digests()) == snapshot['rank_digests'], D.REFUSED_DIGEST)
        actual = backend.install_block(state, head_bytes=snapshot['head'], expected_digest=state.state_digest)
        print(f"NativeBootstrap.install block={current['block']} install_block done", flush=True)
        require((actual.block, actual.components) == (state.block, state.components)
                and backend.health()['optimizer_steps'] == 0 and
                backend.progress().tokens == 0, D.REFUSED_DIGEST)
        del state
        self.check()
        from mesh.runtime.fleet_native_pages import stage_state_pages
        model = stage_state_pages(
            self.fleet, actual, block=actual.block, term=doc['term'], fold_seq=doc['fold_seq'],
            budget=ReadBudget(self._end, self.fleet.client.endpoint.cancel),
        )
        require(model == snapshot['model'], D.REFUSED_DIGEST)
        actual_block, actual_digest = actual.block, actual.state_digest
        del actual
        import gc as _gc
        _gc.collect()
        print(f"NativeBootstrap.install block={current['block']} stage_fold_pages done", flush=True)
        result = self.request('NativeBootstrapInstalled',
            dict(source=self.source, block=actual_block, model=model, steps=0))
        print(f"NativeBootstrap.install block={current['block']} NativeBootstrapInstalled done", flush=True)
        require(result['state_digest'] == actual_digest and
                result['head_digest'] == ids.sha256(snapshot['head']), D.REFUSED_DIGEST)
        return result
