"""Installed native rank lifecycle over the real participant safe-point host.

No device import, model initialization, policy default or credential lives in
this module. A production state producer must provide the independently bound
backend and LR window. Missing producers refuse before any device attachment.
"""
import logging
import os
import socket
import time
from dataclasses import dataclass

from mesh.runtime.join_control_pack import require
from mesh.wire.stability_switches import (
    format_stability_switches,
    transient_refusal_retry_enabled,
    unfenced_auth_retry_s,
)
from mesh.wire.status import DynError, DynStatus as D, RefusalReason

_log = logging.getLogger(__name__)

OVERHEAD_SWITCH_NAMES = (
    'MESH_DEFER_LOSS_SYNC',
    'MESH_FAA_TARGET_CACHE',
    'MESH_COMMITTED_OBSERVE_DEDUP',
    'MESH_CAPABILITY_LIMITS_CACHE',
    'MESH_CKPT_HASH_WORKERS',
    'MESH_CKPT_IO_WORKERS',
    'MESH_CKPT_MAX_QUEUE_ITEMS',
    'MESH_DATA_PREFETCH',
    'MESH_GRANT_PREFETCH',
    'MESH_TRUNK_ASYNC_FOLD',
    'MESH_PERMISSION_BATCH',
    'MESH_POST_GUARD_DEDUP',
)
_BOOL_FALSE_VALUES = frozenset(('0', 'false', 'no', 'off'))
_BOOL_TRUE_VALUES = frozenset(('1', 'true', 'yes', 'on'))


def effective_overhead_switches(environ=None) -> dict[str, str]:
    """Compute effective runtime values for every overhead kill switch."""
    env = os.environ if environ is None else environ

    def _bool_default_on(name: str) -> str:
        return '0' if str(env.get(name, '1')).strip().lower() in _BOOL_FALSE_VALUES else '1'

    def _bool_default_off(name: str) -> str:
        return '1' if str(env.get(name, '0')).strip().lower() in _BOOL_TRUE_VALUES else '0'

    raw_hash = env.get('MESH_CKPT_HASH_WORKERS')
    if raw_hash is not None and str(raw_hash).strip():
        try:
            hash_workers: str = str(max(1, int(str(raw_hash).strip())))
        except ValueError:
            hash_workers = f'invalid({str(raw_hash).strip()})'
    else:
        hash_workers = str(min(6, max(2, os.cpu_count() or 2)))

    raw_io = env.get('MESH_CKPT_IO_WORKERS')
    io_int: int | None = 4
    if raw_io is not None and str(raw_io).strip():
        try:
            io_int = max(1, int(str(raw_io).strip()))
            io_workers = str(io_int)
        except ValueError:
            io_int = None
            io_workers = f'invalid({str(raw_io).strip()})'
    else:
        io_workers = '4'

    raw_q = env.get('MESH_CKPT_MAX_QUEUE_ITEMS')
    if raw_q is not None and str(raw_q).strip():
        try:
            max_queue_items = str(max(2, int(str(raw_q).strip())))
        except ValueError:
            max_queue_items = f'invalid({str(raw_q).strip()})'
    elif raw_io is not None and str(raw_io).strip() and io_int is not None and io_int <= 1:
        max_queue_items = '2'
    else:
        max_queue_items = '64'

    return {
        'MESH_DEFER_LOSS_SYNC': _bool_default_on('MESH_DEFER_LOSS_SYNC'),
        'MESH_FAA_TARGET_CACHE': _bool_default_on('MESH_FAA_TARGET_CACHE'),
        'MESH_COMMITTED_OBSERVE_DEDUP': _bool_default_on('MESH_COMMITTED_OBSERVE_DEDUP'),
        'MESH_CAPABILITY_LIMITS_CACHE': _bool_default_on('MESH_CAPABILITY_LIMITS_CACHE'),
        'MESH_CKPT_HASH_WORKERS': hash_workers,
        'MESH_CKPT_IO_WORKERS': io_workers,
        'MESH_CKPT_MAX_QUEUE_ITEMS': max_queue_items,
        'MESH_DATA_PREFETCH': _bool_default_on('MESH_DATA_PREFETCH'),
        'MESH_GRANT_PREFETCH': _bool_default_on('MESH_GRANT_PREFETCH'),
        'MESH_TRUNK_ASYNC_FOLD': _bool_default_off('MESH_TRUNK_ASYNC_FOLD'),
        'MESH_PERMISSION_BATCH': _bool_default_on('MESH_PERMISSION_BATCH'),
        'MESH_POST_GUARD_DEDUP': _bool_default_on('MESH_POST_GUARD_DEDUP'),
    }


def format_overhead_switches(environ=None, *, host: str | None = None) -> str:
    """Format one single-line startup log entry listing effective switch values."""
    env = os.environ if environ is None else environ
    resolved_host = (host if host is not None else str(env.get('NODE_NAME', '')).strip()) or socket.gethostname()
    resolved_host = '_'.join(resolved_host.split()) or socket.gethostname()
    eff = effective_overhead_switches(env)
    pairs = ' '.join(f'{k}={eff[k]}' for k in OVERHEAD_SWITCH_NAMES)
    return f'OVERHEAD_SWITCHES host={resolved_host} {pairs}'


@dataclass(frozen=True)
class NativeMount:
    """Trusted in-process composition, never a wire record or readiness flag.

    `attach` constructs the actual SparkAttachment/MLXParticipant from accepted
    model, optimizer, stream, document, schedule and owner sources. `window`
    is the existing authenticated AccumulationWindow. NativeExecution validates
    both against its live class policy, run, subject and installed counters.
    `service` handles owner/install/drain work through that SAME execution.
    It must not mutate the backend outside the participant safe-point lock.
    """
    attach: object
    window: object
    service: object
    close: object
    lt: object = None
    asynchronous: object = None
    bootstrap: object = None
    owner_service: object = None
    numerical: object = None
    val_gate: object = None
    trunk_adapter: object = None
    expert_adapter: object = None
    checkpoint_hook: object = None

    def __post_init__(self):
        require(all(callable(v) for v in (self.attach, self.service, self.close)),
                D.RETRY_UNAVAILABLE, 'native state/control producers unavailable')
        if self.owner_service is not None:
            from mesh.runtime.fleet_native_transfer import NativeHandoffService
            from mesh.runtime.fleet_native_drain import NativeOwnerService
            require(type(self.owner_service) in (NativeHandoffService, NativeOwnerService) and
                    self.owner_service.bootstrap is self.bootstrap, D.REFUSED_BINDING)
        if self.numerical is not None:
            from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
            require(type(self.numerical) is NativeNumericalJournal, D.REFUSED_BINDING)
        if self.trunk_adapter is not None:
            from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter
            require(isinstance(self.trunk_adapter, LegacyTrunkAdapter) or callable(self.trunk_adapter),
                    D.REFUSED_BINDING)
        if self.expert_adapter is not None:
            from mesh.runtime.legacy_expert_binding import LegacyExpertAdapter
            require(isinstance(self.expert_adapter, LegacyExpertAdapter) or callable(self.expert_adapter),
                    D.REFUSED_BINDING)
        if self.checkpoint_hook is not None:
            require(callable(self.checkpoint_hook), D.REFUSED_BINDING)


_BASE_HOST_TURN_TRANSIENT = (
    D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
)
_HOST_TURN_ALWAYS_TRANSIENT = (
    D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
    D.RELAY_BUSY, D.RATE_LIMITED,
)
_HOST_TURN_REMOTE_ONLY_TRANSIENT = (
    D.REFUSED_DEADLINE, D.REFUSED_PREDECESSOR,
)
_DEFAULT_HOST_TURN_TRANSIENT_BUDGET_S = 3600.0


def _host_turn_transient_budget_s() -> float:
    raw = os.environ.get('MESH_HOST_TURN_TRANSIENT_BUDGET_S', '').strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return _DEFAULT_HOST_TURN_TRANSIENT_BUDGET_S


def _is_unfenced_auth_lease_lapse(exc: DynError) -> bool:
    """True ONLY for a remote relay refusal carrying RefusalReason.AUTH_LEASE_ABSENT_UNFENCED."""
    if not transient_refusal_retry_enabled():
        return False
    if unfenced_auth_retry_s() <= 0.0:
        return False
    return (
        exc.status == D.REFUSED_AUTH
        and getattr(exc, 'origin', 'local') == 'remote'
        and getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
        == RefusalReason.AUTH_LEASE_ABSENT_UNFENCED
    )


def _is_host_turn_transient(exc: DynError) -> bool:
    """Classify transient host-turn refusals by status, origin, and wire reason; never message text."""
    if not transient_refusal_retry_enabled():
        return exc.status in _BASE_HOST_TURN_TRANSIENT
    origin = getattr(exc, 'origin', 'local')
    if exc.status in _HOST_TURN_ALWAYS_TRANSIENT:
        return True
    if exc.status in _HOST_TURN_REMOTE_ONLY_TRANSIENT:
        return origin == 'remote'
    if exc.status == D.REFUSED_LIMIT:
        return origin == 'bridge_limit'
    return False


class NativeRankHost:
    """One execution and lock for training, fold, capture and exact install.

    EOF is an error. Only the independently observed committed fence can
    settle a stream; a local timeout, signal or close never fabricates one.
    """
    def __init__(self, fleet, inputs, mount):
        require(type(mount) is NativeMount, D.REFUSED_BINDING)
        self.fleet, self.inputs, self.mount = fleet, inputs, mount
        self.execution = None
        self._closed = False
        self._transient_started_mono = None
        self._transient_count = 0
        self._transient_budget_s = None
        backend = None
        try:
            from mesh.control.native_learner_roster import trains
            self._trains = trains(inputs.run_object, inputs.participant_id, inputs.incarnation)
            backend = None
            trunk_adapter = None
            expert_adapter = None
            checkpoint_hook = None
            if mount.bootstrap is None:
                fleet.require_mounts()
                backend = mount.attach()
            else:
                from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
                require(type(mount.bootstrap) is NativeBootstrap and mount.bootstrap.fleet is fleet and
                        mount.bootstrap.inputs is inputs, D.REFUSED_BINDING)
                backend = mount.bootstrap.attach(mount.attach)
            if mount.trunk_adapter is not None:
                from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter
                trunk_adapter = (
                    mount.trunk_adapter(backend)
                    if callable(mount.trunk_adapter)
                    else mount.trunk_adapter
                )
                require(isinstance(trunk_adapter, LegacyTrunkAdapter), D.REFUSED_BINDING)
                if int(inputs.incarnation) > 1 and hasattr(trunk_adapter, 'catchup_from_live_fleet'):
                    resumed_steps = int(backend.health().get('optimizer_steps', 0)) if hasattr(backend, 'health') else 0
                    trunk_adapter.catchup_from_live_fleet(step=resumed_steps, timeout_s=30.0)
            if mount.expert_adapter is not None:
                from mesh.runtime.legacy_expert_binding import LegacyExpertAdapter
                expert_adapter = (
                    mount.expert_adapter(backend)
                    if callable(mount.expert_adapter)
                    else mount.expert_adapter
                )
                require(isinstance(expert_adapter, LegacyExpertAdapter), D.REFUSED_BINDING)
            if mount.checkpoint_hook is not None:
                checkpoint_hook = mount.checkpoint_hook(backend, trunk_adapter)
                require(checkpoint_hook is None or callable(checkpoint_hook), D.REFUSED_BINDING)
            if trunk_adapter is not None or expert_adapter is not None:
                from mesh.runtime.host_memory_reclaim import reclaim_host_memory
                reclaim_host_memory(reason='post_legacy_attach')
            self.execution = fleet.execution(
                backend, mount.window, inputs=inputs,
                lt=mount.lt, asynchronous=mount.asynchronous, numerical=mount.numerical,
                **({'trunk_adapter': trunk_adapter} if trunk_adapter is not None else {}),
                **({'expert_adapter': expert_adapter} if expert_adapter is not None else {}),
                **({'checkpoint_hook': checkpoint_hook} if checkpoint_hook is not None else {}),
            )
            self.training_source = None
            from mesh.runtime.fleet_native_drain import NativeOwnerService
            if (self._trains and type(mount.owner_service) is NativeOwnerService
                    and mount.owner_service.sender is not None and mount.numerical is not None
                    and mount.numerical.pulls is not None):
                from mesh.runtime.fleet_native_productive_dispatch import NativeProductiveTraining
                self.training_source = NativeProductiveTraining(mount.owner_service.sender, mount.numerical)
                self.execution.bind_productive(self.training_source)
        except BaseException:
            try:
                if self.execution is not None:
                    self.execution.close()
                else:
                    if expert_adapter is not None:
                        try:
                            expert_adapter.stop()
                        except Exception:
                            pass
                    if trunk_adapter is not None:
                        try:
                            trunk_adapter.stop()
                        except Exception:
                            pass
                    if backend is not None:
                        backend.discard()
            finally:
                mount.close()
                self._closed = True
            raise

    def _reset_transient_budget(self):
        self._transient_started_mono = None
        self._transient_count = 0

    def _handle_transient_turn_error(self, exc: DynError, *, stage: str, client) -> bool:
        is_unfenced_auth = stage in ('service', 'dispatch') and _is_unfenced_auth_lease_lapse(exc)
        if not _is_host_turn_transient(exc) and not is_unfenced_auth:
            return False
        now = time.monotonic()
        started = getattr(self, '_transient_started_mono', None)
        if started is None:
            started = now
            self._transient_started_mono = started
        count = getattr(self, '_transient_count', 0) + 1
        self._transient_count = count
        elapsed = max(0.0, now - started)
        budget_s = getattr(self, '_transient_budget_s', None)
        if budget_s is None:
            budget_s = _host_turn_transient_budget_s()
        if is_unfenced_auth:
            budget_s = min(budget_s, unfenced_auth_retry_s())
        origin = getattr(exc, 'origin', 'local')
        reason = getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
        _log.warning(
            '%s stage=%s status=%s reason=%s origin=%s count=%d elapsed_s=%.2f budget_s=%.1f err=%s',
            'NATIVE_HOST_UNFENCED_AUTH_RETRY' if is_unfenced_auth else 'NATIVE_HOST_TURN_TRANSIENT_RETRY',
            stage, exc.status.name, reason.name, origin, count, elapsed, budget_s, exc,
        )
        if elapsed >= budget_s:
            _log.error(
                'NATIVE_HOST_TURN_TRANSIENT_EXHAUSTED stage=%s status=%s reason=%s origin=%s count=%d elapsed_s=%.2f budget_s=%.1f err=%s',
                stage, exc.status.name, reason.name, origin, count, elapsed, budget_s, exc,
            )
            return False
        wait_s = min(0.2, max(0.0, budget_s - elapsed))
        if wait_s > 0:
            client.endpoint.cancel.wait(wait_s)
        return True

    def turn(self):
        require(not self._closed, D.REVOKED)
        client = self.fleet.client
        require(not client.endpoint.cancel.is_set(), D.REVOKED,
                'authenticated rank channel closed')
        _exec_backend = getattr(self.execution, '_backend', None)
        _phase_timer = getattr(getattr(_exec_backend, 'backend', None), '_phase_timer', None)
        t_turn = _phase_timer.start() if _phase_timer is not None else 0
        from mesh.runtime.fleet_native_drain import NativeOwnerService
        owner = self.mount.owner_service
        if type(owner) is NativeOwnerService and owner.continue_departure(self.execution):
            if _phase_timer is not None:
                _phase_timer.stop('host_turn_rpc', t_turn)
            self._reset_transient_budget()
            return not owner.departure_complete
        try:
            fence = self.inputs.fence_source()
        except DynError as exc:
            if _phase_timer is not None:
                _phase_timer.stop('host_turn_rpc', t_turn)
            if self._handle_transient_turn_error(exc, stage='fence', client=client):
                return True
            raise
        if fence is not None:
            if _phase_timer is not None:
                _phase_timer.stop('host_turn_rpc', t_turn)
            self._reset_transient_budget()
            self.execution.cancel(fence=fence)
            self.execution.settle_stop(fence=fence)
            return False
        # A committed HANDOFF/SEALED attempt has its own narrower permission
        # while training is held. This concrete service can use only the
        # execution's source-checked owner safe point. Ordinary work retains
        # the full TrainerMounts and training-permission checks below.
        try:
            if self.mount.owner_service is not None and self.mount.owner_service(self.execution):
                if _phase_timer is not None:
                    _phase_timer.stop('host_turn_rpc', t_turn)
                self._reset_transient_budget()
                return not (type(owner) is NativeOwnerService and owner.departure_complete)
            self.fleet.require_mounts()
            # The source chooses work under its own committed owner/order cuts.
            # Its only mutation surface is NativeExecution, which repeats all
            # permission/LR/current-source checks at each safe point.
            if (
                owner is not None
                and getattr(self.mount.service, '__self__', None) is owner
                and getattr(self.mount.service, '__func__', None) is NativeOwnerService.training
            ):
                work = self.mount.service(self.execution, skip_owner_service=True)
            else:
                work = self.mount.service(self.execution)
        except DynError as exc:
            if _phase_timer is not None:
                _phase_timer.stop('host_turn_rpc', t_turn)
            if self._handle_transient_turn_error(exc, stage='service', client=client):
                return True
            raise
        if _phase_timer is not None:
            _phase_timer.stop('host_turn_rpc', t_turn)
        require(type(work) is bool, D.REFUSED_BINDING,
                'native control source must report whether it consumed this turn')
        if not work:
            if not self._trains:
                self._reset_transient_budget()
                client.endpoint.cancel.wait(.05)
                return True
            try:
                if self.training_source is None:
                    result = self.execution.dispatch('training')
                else:
                    t_poll = _phase_timer.start() if _phase_timer is not None else 0
                    try:
                        polled = self.training_source.poll(self.execution)
                    finally:
                        if _phase_timer is not None:
                            _phase_timer.stop('host_turn_rpc', t_poll)
                    if polled:
                        self._reset_transient_budget()
                        return True
                    result = self.execution.dispatch('training', training=self.training_source.dispatch())
            except DynError as exc:
                if not self.execution.window.failed and self._handle_transient_turn_error(
                    exc, stage='dispatch', client=client
                ):
                    return True
                raise
            self._reset_transient_budget()
            if result.status in ('idle', 'waiting'):
                client.endpoint.cancel.wait(.05)
            elif getattr(self.mount, 'val_gate', None) is not None:
                try:
                    self.mount.val_gate.maybe_eval(self.execution)
                except Exception as exc:
                    _log.warning('CANON_VAL_EVAL_FAULT host_guard error=%s (skipping eval)', exc)
        else:
            self._reset_transient_budget()
        return True

    def run(self):
        try:
            while self.turn():
                pass
            return 0
        finally:
            self.close()

    def close(self):
        if not self._closed:
            # Neither cleanup operation earns a clean leave or a handoff.
            # Retain cleanup retryability if either resource refuses teardown.
            try:
                if self.execution is not None:
                    self.execution.close()
            finally:
                self.mount.close()
            self._closed = True


def run_rank(environ, *, backend, shape, state_path, batch_rows, optimized_recipe=False,
             ordered_reductions=False, trunk_authority=None,
             accum_rows=1, microbatch_rows=None):
    """Installed commands share the real RankClient/RankDataProvider lifecycle."""
    from mesh.node_supervisor.rank_bridge import RankClient, SOCKET_ENV, BOOTSTRAP_ENV
    from mesh.node_supervisor.ranks import validate_native_rank
    from mesh.participant.backends.mlx import _RankDataInputs, _RankMemberTable
    from mesh.runtime.fleet_provider import RankFleetProvider
    from mesh.runtime.join_provider import RankDataProvider
    from mesh.control import schema as S

    require(type(optimized_recipe) is bool, D.REFUSED_POLICY, 'boolean optimized_recipe required')
    require(type(ordered_reductions) is bool, D.REFUSED_POLICY, 'boolean ordered_reductions required')
    require(trunk_authority is None or trunk_authority in S.TRUNK_AUTHORITIES,
            D.REFUSED_POLICY, 'unsupported trunk_authority')
    require(type(accum_rows) is int and accum_rows >= 1, D.REFUSED_POLICY, 'positive accum_rows required')
    require(microbatch_rows is None or (type(microbatch_rows) is int and microbatch_rows >= 1),
            D.REFUSED_POLICY, 'positive microbatch_rows required')
    validate_native_rank(environ, backend=backend)
    require(SOCKET_ENV in environ and BOOTSTRAP_ENV in environ, D.REFUSED_AUTH,
            'authenticated rank descriptors unavailable')
    print(format_overhead_switches(environ), flush=True)
    stability_line = format_stability_switches(environ)
    print(stability_line, flush=True)
    _log.info('%s', stability_line)
    client = RankClient.from_environment(environ)
    handoff = None
    try:
        fleet = RankFleetProvider(client)
        # Describe is a pure authenticated input read, allowed before the
        # opening training barrier. Model attachment remains behind the full
        # NativeRankHost mount check and the backend's own permission checks.
        inputs = RankDataProvider(client.request, inputs_type=_RankDataInputs,
            member_table_type=_RankMemberTable, control_key=client.control_key,
            corpus_source=True, deadline_request=client.request,
            cancel=client.endpoint.cancel)()
        require((inputs.participant_id, inputs.incarnation) ==
                (client.context['participant_id'], client.context['incarnation']), D.WRONG_INCARNATION)
        require(S.binding_of(inputs.run_object) == S.binding_of(client.context), D.WRONG_RUN)
        policy_opt = S.optimized_recipe_enabled(inputs.run_object)
        require(optimized_recipe == policy_opt, D.REFUSED_POLICY,
                'launch optimized_recipe disagrees with authenticated run policy')
        policy_ord = S.ordered_reductions_enabled(inputs.run_object)
        require(ordered_reductions == policy_ord, D.REFUSED_POLICY,
                'launch ordered_reductions disagrees with authenticated run policy')
        policy_trunk = S.trunk_authority_of(inputs.run_object)
        require(trunk_authority == policy_trunk, D.REFUSED_POLICY,
                'launch trunk_authority disagrees with authenticated run policy')
        from mesh.participant import ENV_HANDOFF_FD, RankChannel, read_rank_env
        if ENV_HANDOFF_FD in environ:
            handoff = RankChannel(int(environ[ENV_HANDOFF_FD]), read_rank_env(environ)).start()
        fleet.bind_native_run(inputs.run_object)
        startup_deadline = time.monotonic() + 60.0
        last_retry_msg = None
        while True:
            stage = 'require_native_sources'
            try:
                fleet.require_native_sources()
                effective_rows = batch_rows
                if effective_rows is None:
                    stage = 'rows(NativeClass)'
                    from mesh.runtime.fleet_native_batch import rows
                    effective_rows = rows(client, inputs.run_object, backend=backend)
                stage = 'native_bindings'
                mount = fleet.native_bindings(
                    backend=backend, shape=shape, inputs=inputs,
                    state_path=state_path, batch_rows=effective_rows,
                    optimized_recipe=policy_opt,
                    **({'ordered_reductions': True} if policy_ord else {}),
                    **({'trunk_authority': policy_trunk} if policy_trunk is not None else {}),
                    **({'accum_rows': int(accum_rows)} if accum_rows > 1 else {}),
                    **({'microbatch_rows': int(microbatch_rows)} if microbatch_rows is not None else {}),
                    **({'learner_proof_provider': handoff.learner_proof} if handoff is not None else {}),
                )
                break
            except DynError as exc:
                if exc.status == D.REFUSED_AUTH and time.monotonic() < startup_deadline:
                    signaled = False
                    try:
                        obs = client.request('OpeningObserve', {})
                        if type(obs) is dict and obs.get('run_status') == 'TRAINING':
                            client.request('NativeReport', dict(
                                steps=0, tokens=0, elapsed_ns=0,
                                healthy=True, phase='training_ready',
                            ))
                            signaled = True
                    except DynError as obs_exc:
                        from mesh.control import open_admission as _OA_host
                        if _OA_host.is_enabled(inputs.run_object):
                            if obs_exc.status in (
                                D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE,
                                D.RETRY_NOT_LEADER, D.RELAY_BUSY, D.RATE_LIMITED,
                            ):
                                try:
                                    client.request('NativeReport', dict(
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
                        msg = f'native startup awaiting training_entitled at {stage}: [{exc.status.name}] {exc}'
                        if msg != last_retry_msg:
                            import sys as _sys
                            print(msg, file=_sys.stderr, flush=True)
                            last_retry_msg = msg
                        if client.endpoint.cancel.wait(0.5):
                            raise DynError(D.REVOKED, f'rank cancelled during native startup wait ({msg})') from exc
                        continue
                if exc.status not in (
                    D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_BELOW_FLOOR, D.HEAD_STALE,
                ) or time.monotonic() >= startup_deadline:
                    raise
                msg = f'native startup retry at {stage}: [{exc.status.name}] {exc}'
                if msg != last_retry_msg:
                    import sys as _sys
                    print(msg, file=_sys.stderr, flush=True)
                    last_retry_msg = msg
                if client.endpoint.cancel.wait(0.5):
                    raise DynError(D.REVOKED, f'rank cancelled during native startup wait ({msg})') from exc
        return NativeRankHost(fleet, inputs, mount).run()
    finally:
        try:
            client.close()
        finally:
            if handoff is not None:
                handoff.stop()


def _native_geometry_bounds(run):
    """Derive (layers, experts, B, slots, is_legacy) from the authenticated RunObject."""
    from mesh.control import schema as S
    require(isinstance(run, dict), D.WRONG_RUN)
    if 'geometry' not in run:
        require(set(run) == {'run_genesis_id', 'run_id', 'lineage_id'}, D.REFUSED_POLICY)
        return 22, 96, 128, 2112, True
    g = run['geometry']
    require(isinstance(g, dict) and set(g) == {'layers', 'experts', 'B', 'slots'} and
            all(type(g[k]) is int and g[k] > 0 for k in ('layers', 'experts', 'B', 'slots')) and
            g['slots'] == g['layers'] * g['experts'] and g['B'] <= g['slots'], D.REFUSED_POLICY)
    layout = run.get('native_owner_layout')
    legacy = layout == S.NATIVE_OWNER_LAYOUT_LEGACY
    if legacy:
        require((g['layers'], g['experts'], g['B'], g['slots']) == (22, 96, 128, 2112), D.REFUSED_POLICY)
    elif layout is not None:
        require(layout == S.NATIVE_OWNER_LAYOUT_V2, D.REFUSED_POLICY)
    return g['layers'], g['experts'], g['B'], g['slots'], legacy


def assigned_owner_blocks(assignment, *, run, participant_id, incarnation):
    """Resolve active owned blocks for a participant from the authenticated RunObject geometry."""
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.control import schema as S
    require(type(assignment) is BlockAssignment and assignment.binding == S.binding_of(run),
            D.WRONG_RUN)
    layers, experts, block_count, slot_count, legacy = _native_geometry_bounds(run)
    geometry = assignment.geometry
    require(geometry.record_version == 2 and geometry.rank_count == 1 and
            len(geometry.slots) == slot_count and len(geometry.blocks) == block_count and
            {(l, e) for _, l, e in geometry.slots} ==
            {(l, e) for l in range(layers) for e in range(experts)}, D.REFUSED_POLICY)
    require(all(b == (l * experts + e) % block_count for b, l, e in geometry.slots), D.REFUSED_POLICY)
    n_composers = len(assignment.composer_map)
    if legacy:
        require(n_composers == 128 and len({p for p, _ in assignment.composer_map}) == 128 and
                {cs[0] for cs in assignment.composer_map.values()} == set(range(128)), D.REFUSED_POLICY)
        require(all(len(assignment.blocks_for(*subject)) == 1 for subject in assignment.composer_map),
                D.REFUSED_CAPACITY, 'each native composer requires its own active block')
    else:
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        dyn_epochs = dynamic_ownership_epochs_enabled(run)
        if not dyn_epochs:
            require(n_composers >= 1 and len({p for p, _ in assignment.composer_map}) == n_composers and
                    {cs[0] for cs in assignment.composer_map.values()} == set(range(n_composers)), D.REFUSED_POLICY)
        else:
            require(n_composers >= 0 and len({p for p, _ in assignment.composer_map}) == n_composers, D.REFUSED_POLICY)
        active_blocks = [b for subject in assignment.composer_map for b in assignment.blocks_for(*subject)]
        frozen_blocks = {
            b for b in range(block_count)
            if assignment.own(b)['state'] == 'FROZEN'
            and assignment.own(b).get('reason') == 'no-capacity'
            and assignment.own(b)['holder_pid'] == ''
            and assignment.own(b)['holder_inc'] == 0
        }
        expected_active = set(active_blocks) if dyn_epochs else set(S.active_owner_blocks(run))
        min_active = 0 if dyn_epochs else 1
        require(len(active_blocks) >= min_active and len(active_blocks) == len(set(active_blocks))
                and set(active_blocks) == expected_active
                and set(active_blocks) | frozen_blocks == set(range(block_count))
                and set(active_blocks).isdisjoint(frozen_blocks),
                D.REFUSED_CAPACITY, 'active and frozen owner blocks must partition every signed block once')
    lookup_inc = incarnation
    if (
        (participant_id, lookup_inc) not in assignment.composer_map
        and S.legacy_trunk_home_enabled(run)
        and incarnation > 1
        and (participant_id, 1) in assignment.composer_map
    ):
        lookup_inc = 1
    if (participant_id, lookup_inc) not in assignment.composer_map:
        if not legacy and dynamic_ownership_epochs_enabled(run):
            return ()
        require(False, D.REFUSED_CAPACITY,
                'participant is absent from the admitted native composer roster')
    blocks = tuple(sorted(assignment.blocks_for(participant_id, lookup_inc)))
    if legacy:
        require(len(blocks) == 1, D.REFUSED_CAPACITY, 'real machine must hold one of 128 owner shares')
    return blocks


def assigned_owner_block(assignment, *, run, participant_id, incarnation):
    """Resolve one founding block from the complete native execution roster."""
    blocks = assigned_owner_blocks(assignment, run=run, participant_id=participant_id, incarnation=incarnation)
    require(len(blocks) == 1, D.REFUSED_CAPACITY,
            'assigned_owner_block requires exactly one active owner block')
    return blocks[0]


def assigned_owner_slots(assignment, *, run, participant_id, incarnation):
    blocks = set(assigned_owner_blocks(assignment, run=run, participant_id=participant_id, incarnation=incarnation))
    return {(l, e) for b, l, e in assignment.geometry.slots if b in blocks}


def require_owner_share(assignment, *, inputs, coordinator):
    """Check the actual resident masters and optimizer export against the assigned slots."""
    blocks = assigned_owner_blocks(assignment, run=inputs.run_object, participant_id=inputs.participant_id,
                                   incarnation=inputs.incarnation)
    block_set = set(blocks)
    expected = {(l, e) for b, l, e in assignment.geometry.slots if b in block_set}
    actual = {(r.layer_ordinal, e) for r in coordinator.runtimes for e in r.owner_expert_ids}
    slot_count = len(assignment.geometry.slots)
    block_count = len(assignment.geometry.blocks)
    min_slots = len(blocks) * (slot_count // block_count)
    max_slots = len(blocks) * ((slot_count + block_count - 1) // block_count)
    require(actual == expected and min_slots <= len(actual) <= max_slots, D.REFUSED_CAPACITY,
            'resident owner masters differ from the accepted owner share')
    for runtime in coordinator.runtimes:
        lids = {runtime.state.lid_of[e] for e in runtime.owner_expert_ids}
        for projection in runtime.projection_names:
            bank = getattr(runtime.state, 'masters_dn' if projection == 'down' else 'masters_' + projection)
            require(set(bank) == lids, D.REFUSED_CAPACITY,
                    'resident master bank contains a missing or extra owner row')
    # Verify the ten per-slot components through the existing real optimizer
    # export. The two external intake vectors remain the capture/committed
    # source producer's responsibility, not an inference from a master bank.
    from mesh.runtime.dyn_ownership.state import export_slot
    from mesh.runtime.fleet_formats.adapters import SLOT_COMPONENTS
    for index, runtime in enumerate(coordinator.runtimes):
        for expert in runtime.owner_expert_ids:
            row = export_slot(coordinator, index, expert)
            require(set(row) == SLOT_COMPONENTS and
                    set(row['fp32_masters']) == set(runtime.projection_names), D.REFUSED_CAPACITY)
    return tuple(sorted(expected))
