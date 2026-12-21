"""Lazy MLX participant host. Credentials and network authority stay upstream.

The existing participant's authenticated duplex supplies providers and an
accepted CanonicalExport. CPU/sim interface tests never import MLX or probe a
device. The command deliberately refuses an unmounted provider chain.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Callable, Mapping
import argparse
import os
import sys
import threading
import time
from copy import deepcopy

from mesh.data.fleet_stream import CorpusIdentity
from mesh.data.tiles import CorpusMemberTable
from mesh.node_supervisor.benchmark import Progress
from mesh.node_supervisor.status_codes import ConfigError
from mesh.runtime.fleet_formats import convert_token_batch
from mesh.runtime.fleet_formats.tensors import require
from mesh.runtime.fleet_provider import permission
from mesh.wire import ids

from .mlx_model import CanonicalExport
from . import mlx_state
from .mlx_native.batches import DocumentMetadata
from .mlx_native.frozen import SHAPE

# The one capacity class this backend serves (the class of its capability report below).
MAC_CAPACITY_CLASS = 'm5max-128'


_EXTERNAL_WARM = {'outer_momentum', 'fold_cadence', 'restart_book',
                  'evidence_watermarks', 'consumed_sequences', 'publication_lineage'}


def read_native_report() -> dict:
    """Device-import-free macOS UMA hardware report for m5max-128."""
    import re
    import subprocess

    total = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=5).strip())
    vm_out = subprocess.check_output(['vm_stat'], text=True, timeout=5)
    page_match = re.search(r'page size of (\d+) bytes', vm_out)
    page_size = int(page_match.group(1)) if page_match else 16384
    pages = {}
    for line in vm_out.splitlines():
        if ':' not in line:
            continue
        key, rest = line.split(':', 1)
        digits = rest.strip().rstrip('.')
        if digits.isdigit():
            pages[key.strip()] = int(digits)
    avail_pages = (
        pages.get('Pages free', 0)
        + pages.get('Pages inactive', 0)
        + pages.get('Pages speculative', 0)
        + pages.get('Pages purgeable', 0)
    )
    available = min(total, avail_pages * page_size)
    return {
        'source': 'darwin-sysctl-vmstat',
        'capacity_class': 'm5max-128',
        'backend': 'mlx-metal',
        'accelerator_count': 1,
        'physical_memory_bytes': total,
        'replica_bytes': 0,
        'learner_bytes': 0,
        'owner_bytes': 0,
        'os_bytes': max(0, total - available),
        'workspace_bytes': 0,
        'staging_bytes': 0,
        'reserve_bytes': 0,
    }


def hardware_argv(class_id='m5max-128', shape=SHAPE, rank=1, role='learner', *,
                  optimized_recipe=False, ordered_reductions=False, trunk_authority=None,
                  accum_rows=1, microbatch_rows=None):
    """Rank is the node rank COUNT. No rank keys/tokens, paths or device probes."""
    if type(optimized_recipe) is not bool or type(ordered_reductions) is not bool:
        raise ConfigError('boolean optimized_recipe/ordered_reductions required')
    if ordered_reductions and not optimized_recipe:
        raise ConfigError('ordered_reductions requires optimized_recipe=True')
    if trunk_authority is not None and trunk_authority != 'legacy_home':
        raise ConfigError('unsupported trunk_authority')
    if type(accum_rows) is not int or accum_rows < 1:
        raise ConfigError('positive accum_rows required')
    if microbatch_rows is not None and (type(microbatch_rows) is not int or microbatch_rows < 1):
        raise ConfigError('positive microbatch_rows required')
    from mesh.control import schema as S
    valid_shapes = tuple(S.OPTIMIZED_PRODUCTION_SHAPES) if optimized_recipe else (SHAPE,)
    if class_id != 'm5max-128' or shape not in valid_shapes or type(rank) is not int or rank != 1 or role != 'learner':
        raise ConfigError('MLX requires m5max-128/approved shape/one learner rank')
    argv = [sys.executable, '-m', 'mesh.participant.backends.mlx',
            '--class-id', class_id, '--shape', shape, '--rank', str(rank)]
    if optimized_recipe:
        argv.append('--optimized-recipe')
    if ordered_reductions:
        argv.append('--ordered-reductions')
    if trunk_authority is not None:
        argv.extend(['--trunk-authority', trunk_authority])
    if accum_rows > 1:
        argv.extend(['--accum-rows', str(accum_rows)])
    if microbatch_rows is not None:
        argv.extend(['--microbatch-rows', str(microbatch_rows)])
    return argv


@dataclass(frozen=True)
class StepResult:
    status: str
    steps: int
    actual_tokens: int
    total_tokens: int
    batch_id: int | None = None
    parts: tuple = ()
    loss: float | None = None
    optimizer_committed: bool = False


class _Cancelled(Exception):
    pass


class MLXParticipant:
    """Grant-driven resident rank with explicit commit/stop linearization.

    documents(batch)->(DocumentMetadata, independently accepted digest).
    rates(counters, committed_clock)->all named main rates. No guessed document
    boundaries, local data, seeded initialization or fresh optimizer fallback.
    on_health must be nonblocking; the supervisor owns the external watchdog
    and can terminate the exact rank process if Metal never returns a boundary.
    """
    def __init__(self, *, inputs, provider, export, documents, rates, bookkeeping, watchdog_ns,
                 require_mounts, execution_profile='native', session_factory=None,
                 on_progress=None, on_health=None, clock=time.monotonic_ns, accepted_class=None,
                 bootstrap=None):
        require(execution_profile in ('cpu', 'sim', 'native'), 'explicit execution profile required')
        require(type(export) is CanonicalExport, 'accepted canonical export required')
        export.validate()
        require(callable(require_mounts), 'mandatory provider mount check required')
        if bootstrap is None:
            require_mounts()  # BEFORE model construction or any accelerator import.
        else:
            from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
            require(type(bootstrap) is NativeBootstrap and bootstrap.inputs is inputs and
                    bootstrap._active and bootstrap._owner_operation is None and
                    execution_profile == 'native', 'invalid native restore scope')
            bootstrap.permission()  # Restore only; ordinary training checks stay upstream.
        self._bootstrap = bootstrap
        require(all(callable(v) for v in (provider.pull, provider.note_trained, provider.stop,
                                         documents, rates, bookkeeping, inputs.permission_source, inputs.fence_source,
                                         inputs.clock_source)), 'grant/control callbacks missing')
        require(type(watchdog_ns) is int and watchdog_ns > 0, 'explicit watchdog budget required')
        require(session_factory is None or execution_profile in ('cpu', 'sim'), 'native test factory refused')
        ro = inputs.run_object
        from mesh.control import schema as S
        policy_opt = S.optimized_recipe_enabled(ro)
        policy_ord = S.ordered_reductions_enabled(ro)
        valid_shapes = tuple(S.OPTIMIZED_PRODUCTION_SHAPES) if policy_opt else (SHAPE,)
        require(ro['model']['shape_id'] in valid_shapes and ro['rank_count'] == 1, 'frozen model/rank policy differs')
        require(export.shape_id == ro['model']['shape_id'], 'export shape differs from authenticated run policy')
        require(bool(export.optimized_recipe) == policy_opt,
                'export optimized_recipe differs from authenticated run policy')
        require(bool(export.ordered_reductions) == policy_ord,
                'export ordered_reductions differs from authenticated run policy')
        self.optimized_recipe = policy_opt
        self.ordered_reductions = policy_ord
        self._sr_run_seed = None
        if policy_opt:
            from mesh.backends.sr_seed import sr_run_seed_from_genesis
            self._sr_run_seed = sr_run_seed_from_genesis(ro['run_genesis_id'])
        self.identity = CorpusIdentity(ro['model']['tokenizer_id'], 201216, ro['model']['sequence_length'])
        self.identity.validate()
        if execution_profile == 'native':
            require(self.identity == CorpusIdentity.production() and ro.get('execution_profile') == 'production',
                    'native run/corpus binding differs')
            require(accepted_class == 'm5max-128', 'accepted Join class must select native MLX')
            require(provider.identity == self.identity, 'native streamed corpus identity differs')
        else:
            require(ro.get('execution_profile') == execution_profile and callable(session_factory),
                    'CPU/sim requires an explicit device-free session')
        require(all((v.run_genesis_id, v.run_id, v.lineage_id) ==
                    (ro['run_genesis_id'], ro['run_id'], ro['lineage_id']) for v in export.identities.values()),
                'initializer run differs from authenticated participant')
        self.inputs, self.provider, self.export = inputs, provider, export
        self.documents, self.rates, self.execution_profile = documents, rates, execution_profile
        self.bookkeeping = bookkeeping
        self._bookkeeping = {n: deepcopy(export.warm[n]) for n in _EXTERNAL_WARM}
        self._factory = session_factory or (
            (lambda accepted: accepted.construct(sr_run_seed=self._sr_run_seed))
            if self.optimized_recipe
            else (lambda accepted: accepted.construct())
        )
        self._session = None
        self._native_limits = None
        self._lock, self._stop_lock = threading.RLock(), threading.RLock()
        self._watchdog_lock = threading.RLock()
        self._cancel, self._drain = threading.Event(), threading.Event()
        self._stop_request, self._stopped, self._active, self._fault = None, False, False, None
        self._account_batch = None
        self._clock, self._started = clock, clock()
        self._last_boundary = self._last_progress = self._started
        self._phase, self._callback_errors = 'detached', 0
        self._watchdog_ns = watchdog_ns
        self._on_progress, self._on_health = on_progress, on_health
        self._counters = dict(export.counters)

    def _notify(self):
        for callback, value in ((self._on_progress, self.progress()), (self._on_health, self.health())):
            if callback is not None:
                try:
                    callback(value)
                except Exception:
                    # A telemetry failure cannot retry an already committed update.
                    self._callback_errors += 1

    def _boundary(self, phase):
        with self._watchdog_lock:
            self._phase, self._last_boundary = phase, self._clock()
        self._notify()
        if self._cancel.is_set():
            raise _Cancelled()
        if self._native_limits is not None:
            relieve = getattr(self._native_limits, 'relieve', None)
            if relieve is not None:
                relieve()
            self._native_limits.check()
        return permission(self.inputs) if self._bootstrap is None else self._bootstrap.permission()

    @contextmanager
    def _commit_guard(self, *, budget=None):
        with (self._stop_lock if budget is None else budget.locked(self._stop_lock)):
            self._boundary('precommit')
            yield

    def _ensure_session(self):
        if self._session is None:
            self._boundary('attach')
            self.export.validate()
            self._ensure_native_limits()
            candidate = self._factory(self.export)
            require(candidate.authority == self.export.authority and candidate.recipe == self.export.recipe and
                    candidate.counters == self.export.counters, 'resident initializer/recipe/warm counters differ')
            require(candidate.warm == self.export.warm, 'resident warm state differs from accepted export')
            require(getattr(getattr(candidate, 'window', None), 'count', 1) == self.export.accumulation,
                    'resident accumulation differs from accepted export')
            # All-masked grants may have settled before the first device attach.
            candidate.counters = dict(self._counters)
            candidate.warm.update(deepcopy(self._bookkeeping))
            from mesh.runtime.fleet_native_schedule import NativeSchedule
            if type(self.rates) is NativeSchedule:
                self.rates.bind_mlx_recipe(self.export.recipe)
                candidate.schedule = self.rates
            self._boundary('attached')
            with self._commit_guard():
                if self.execution_profile == 'native':
                    candidate.activate_rng()
                self._session = candidate
        return self._session

    def _ensure_native_limits(self):
        if self.execution_profile == 'native':
            if self._native_limits is None:
                from mesh.control import schema as S
                from .mlx_limits import ADMISSION_BYTES, GIB, NativeMemoryGuard
                shape_id = self.inputs.run_object['model']['shape_id']
                sealed_class = None
                if not S.is_production_launch_eligible(shape_id):
                    min_avail = 8 * GIB
                elif self.optimized_recipe:
                    min_avail = 32 * GIB
                    # Coordinator's ruling of 2026-12-18: the measured need of this class at the
                    # production shape is about 98 GiB, so a run seals the floor per class
                    # (open_admission.class_min_available_gib). Not sealed: 32 GiB, as before.
                    from mesh.control.open_admission import class_min_available_gib
                    sealed_gib = class_min_available_gib(self.inputs.run_object, MAC_CAPACITY_CLASS)
                    if sealed_gib is not None:
                        min_avail, sealed_class = sealed_gib * GIB, MAC_CAPACITY_CLASS
                else:
                    min_avail = ADMISSION_BYTES
                self._native_limits = (NativeMemoryGuard(min_available_bytes=min_avail) if sealed_class is None else
                                       NativeMemoryGuard(min_available_bytes=min_avail, sealed_for_class=sealed_class))
            # Repeat immediately before constructing a restore candidate too;
            # export validation may have followed an earlier boundary check.
            self._native_limits.check()

    def _request_stop(self, fence_id, reason):
        require(ids.is_hex32(fence_id), 'committed stop fence identity required')
        with self._stop_lock:
            require(self._stop_request is None or self._stop_request[0] == fence_id, 'stop fence changed')
            if self._stop_request is None or reason == 'cancel':
                self._stop_request = fence_id, reason
            (self._cancel if reason == 'cancel' else self._drain).set()

    def discard(self):
        """Release an unmounted session; no grant settlement or leave credit."""
        with self._lock:
            require(not self._active, 'cannot discard an active native step')
            self._session = self._factory = None
            self._fault, self._stopped = 'discarded-attachment', True

    def request_cancel(self, fence_id):
        self._request_stop(fence_id, 'cancel')

    def request_drain(self, fence_id):
        self._request_stop(fence_id, 'drain')

    def _settle_stop(self):
        if not self._stopped:
            self._phase = 'stopping'
            self.provider.stop(self._stop_request[0], reason=self._stop_request[1])
            self._stopped = True
            self._phase = 'cancelled' if self._cancel.is_set() else 'drained'
            self._notify()

    def step(self):
        with self._lock:
            require(not self._active, 'reentrant native step refused')
            require(self._bootstrap is None or (not self._bootstrap._active and
                self._bootstrap._owner_operation is None), 'owner restore/transfer cannot authorize training')
            if self._cancel.is_set() or self._drain.is_set():
                self._settle_stop()
                return self._result(self._phase)
            require(self._fault is None, 'native fault latched; reconcile grant/checkpoint before restart')
            self.export.validate()
            with self._watchdog_lock:
                self._active = True
            try:
                committed_clock = self._boundary('pull')
                if self._drain.is_set():
                    self._settle_stop()
                    return self._result(self._phase)
                batch = self.provider.pull()
                if batch is None:
                    self._boundary('idle')
                    if self._drain.is_set():
                        self._settle_stop()
                    return self._result(self._phase)
                converted = convert_token_batch(batch, expected_identity=self.identity)
                metadata, expected_digest = self.documents(batch)
                require(type(metadata) is DocumentMetadata, 'authenticated document metadata required')
                docs = metadata.bind(batch, expected_digest=expected_digest, identity=self.identity)
                self._boundary('batch')
                if converted.actual_tokens:
                    numerical = getattr(self.provider, 'numerical_journal', None)
                    if numerical is not None and numerical.archive is not None:
                        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
                        from mesh.runtime.fleet_native_schedule import NativeSchedule
                        from mesh.runtime.fleet_native_replay_clock import NativeReplayClockSource
                        require(type(numerical) is NativeNumericalJournal and numerical.backend is self and
                            type(self.rates) is NativeSchedule and
                            type(self.rates._replay) is NativeReplayClockSource and
                            self.rates._replay.numerical is numerical,
                            'numerical clock requires this participant original journal and live schedule')
                        # Pull has now durably prepared the original operation.
                        # Certify its actual schedule operand once; all kernel
                        # boundaries retain their original permission checks.
                        committed_clock = self.rates._replay()
                    session = self._ensure_session()
                    values = self.export.rates(self.rates(dict(self._counters), committed_clock))
                    before = dict(self._counters)
                    self._account_batch = batch
                    _t0 = time.monotonic()
                    try:
                        result = session.step(docs, identity=self.identity, rates=values,
                            boundary=self._boundary, commit_guard=self._commit_guard,
                            **({'backward_journal': numerical} if getattr(numerical, 'faa_backward', False) else {}))
                    except BaseException:
                        if session.counters == before:
                            self._account_batch = None
                        else:
                            self._counters = dict(session.counters)
                        raise
                    _step_s = max(1e-6, time.monotonic() - _t0)
                    committed = result.get('optimizer_committed', self.export.accumulation == 1)
                    require(type(committed) is bool and (self.export.accumulation == 1 or
                            'optimizer_committed' in result), 'native optimizer commit observation missing')
                    expected = dict(steps=before['steps'] + int(committed),
                        productive_tokens=before['productive_tokens'] + batch.actual_tokens,
                        input_tokens=before['input_tokens'] + batch.input_tokens)
                    require(session.counters == expected and result['actual_tokens'] == batch.actual_tokens,
                            'native committed counts differ from grant mask')
                    self._counters = dict(session.counters)
                    if committed:
                        import json as _json
                        _step_lr = next(iter(values.values()), None) if isinstance(values, dict) else None
                        _w_toks = int(batch.actual_tokens) * int(self.export.accumulation)
                        _step_rec = {
                            'step': int(self._counters['steps']),
                            'tokens': int(self._counters['productive_tokens']),
                            'window_tokens': _w_toks,
                            'loss': round(float(result['loss']), 6),
                            'step_s': round(_step_s, 4),
                            'tok_s': round(_w_toks / _step_s, 1) if _w_toks > 0 else 0.0,
                            'batch_id': int(batch.batch_id),
                        }
                        if _step_lr is not None:
                            _step_rec['lr'] = float(_step_lr)
                        _inp = getattr(self.provider, '_input_batch', None)
                        if isinstance(_inp, tuple) and len(_inp) == 2 and _inp[1]:
                            _step_rec['data_pos'] = dict(_inp[1][0])
                        print(
                            f'NATIVE_TRAIN_STEP {_json.dumps(_step_rec, sort_keys=True)}',
                            flush=True,
                        )
                    with self._watchdog_lock:
                        self._last_progress = self._clock()
                else:
                    result = dict(loss=None)
                    committed = False
                    # Zero-target batches settle sealed parts but perform no optimizer update.
                    with self._commit_guard():
                        self._counters['input_tokens'] += batch.input_tokens
                        if self._session is not None:
                            self._session.counters = dict(self._counters)
                # A stop arriving AFTER commit cannot discard this accounting.
                # If Complete is ambiguous, FleetStream retains its exact identity.
                self._phase = 'account'
                self._account_batch = batch
                # Preflight all fallible external bookkeeping BEFORE a Complete
                # can retire this grant. A failed read/validation leaves it open.
                self._refresh_bookkeeping()
                self.provider.note_trained(batch)
                # Complete can change the provider journal/consumed vector.
                # Keep the recovery batch until the independent POST-Complete read succeeds.
                self._refresh_bookkeeping()
                self._account_batch = None
                self._phase, self._last_boundary = 'idle', self._clock()
                self._notify()
                answer = self._result('trained' if batch.actual_tokens else 'masked', batch, result['loss'], committed)
                if self._cancel.is_set() or self._drain.is_set():
                    self._settle_stop()
                return answer
            except _Cancelled:
                self._settle_stop()
                return self._result('cancelled')
            except Exception as exc:
                if self._phase != 'stopping':
                    self._fault, self._phase = type(exc).__name__, 'fault'
                self._notify()
                raise
            finally:
                with self._watchdog_lock:
                    self._active = False
                self._notify()

    def _result(self, status, batch=None, loss=None, committed=False):
        return StepResult(status, self._counters['steps'], batch.actual_tokens if batch else 0,
            self._counters['productive_tokens'], batch.batch_id if batch else None,
            batch.parts if batch else (), loss, committed)

    def _refresh_bookkeeping(self):
        values, expected_digest = self.bookkeeping(self.provider, dict(self._counters))
        require(type(values) is dict and set(values) == _EXTERNAL_WARM and
                type(expected_digest) is bytes and len(expected_digest) == 32 and
                ids.sha256(mlx_state.pack(values)) == expected_digest, 'accepted live bookkeeping differs')
        require(type(values['evidence_watermarks']) is bytes and
                values['evidence_watermarks'] == values['consumed_sequences'], 'live intake/consumed differs')
        require(type(values['restart_book']) is dict and 'rng' in values['restart_book'] and
                type(values['publication_lineage']) is bytes and bool(values['publication_lineage']),
                'live RNG/lineage missing')
        if self._session is not None and callable(getattr(self._session, 'read_rng', None)):
            require(values['restart_book']['rng'] == self._session.read_rng(),
                    'bookkeeping RNG differs from independent native readback')
        self._bookkeeping = deepcopy(values)
        if self._session is not None:
            self._session.warm.update(deepcopy(values))

    def capture_state(self, sink):
        with self._lock:
            require(not self._active and self._fault is None, 'capture requires a healthy safe point')
            self._refresh_physical_bookkeeping()
            return mlx_state.stream_checkpoint(self._ensure_session(), sink)

    def _refresh_physical_bookkeeping(self):
        from mesh.runtime.fleet_native_bookkeeping import MLXPhysicalBookkeeping
        if type(self.bookkeeping) is MLXPhysicalBookkeeping:
            self._refresh_bookkeeping()

    def mount_owner_state(self, *, run, original):
        from .mlx_native.owner_state import MLXBlockOwner
        with self._lock:
            require(not self._active and self._fault is None and
                run == self.inputs.run_object, 'owner mount requires its actual healthy native session')
            self._boundary('owner_attach')
            session = self._ensure_session()
            require(getattr(session, 'owner', None) is None, 'native owner already mounted')
            session.owner = MLXBlockOwner(session, run=run, original=original)

    def _block(self, method, *args, **kwargs):
        with self._lock:
            require(not self._active and self._fault is None and not self._stopped,
                    'owner operation requires a healthy safe point')
            self._boundary('owner_operation')
            session = self._ensure_session()
            from .mlx_native.owner_state import MLXBlockOwner
            require(type(getattr(session, 'owner', None)) is MLXBlockOwner and
                    session.owner.session is session and session.window.microsteps == 0,
                    'complete native owner mount and optimizer boundary required')
            if method in ('install_block', 'stop_after_handoff'):
                require('commit_guard' not in kwargs, 'owner commit guard is supplied by the real host')
                kwargs['commit_guard'] = self._commit_guard
            try:
                result = getattr(session.owner, method)(*args, **kwargs)
                if method in ('install_block', 'stop_after_handoff'):
                    self._refresh_physical_bookkeeping()
                return result
            except BaseException:
                if method == 'install_block':self._fault = 'native-owner-install'
                raise

    def capture_initial_block(self, block):
        return self._block('capture_initial_block', block)

    def capture_block(self, block, *, head_bytes):
        return self._block('capture_block', block, head_bytes=head_bytes)

    def install_block(self, state, **kwargs):
        return self._block('install_block', state, **kwargs)

    def stop_after_handoff(self, block, **kwargs):
        return self._block('stop_after_handoff', block, **kwargs)

    checkpoint = capture_state

    def recovery_checkpoint(self, sink):
        """Preserve a committed update after an accounting fault, without retry.

        The grant provider may have completed before raising. Never call pull,
        step or note_trained here. Refresh independently bound external warm
        state, capture actual resident bytes and keep the fault latched. The
        supervisor must durably retain this checkpoint and reconcile the data
        journal before restart. This recovery archive cannot authorize READY.
        """
        with self._lock:
            require(not self._active and self._fault is not None and self._account_batch is not None,
                    'recovery capture requires a committed accounting fault')
            self._refresh_bookkeeping()
            receipt = mlx_state.stream_checkpoint(self._ensure_session(), sink)
            return mlx_state.RecoveryCheckpointReceipt(receipt, self._account_batch.batch_id, self._fault,
                DocumentMetadata.batch_digest_for(self._account_batch), dict(self._counters),
                ids.sha256(mlx_state.pack(self._bookkeeping)))

    def install_state(self, records, *, export, expected_root, owner_original=None, checkpoint_initializer=None):
        require(type(export) is CanonicalExport, 'independent accepted replacement export required')
        export.validate()
        with self._lock:
            require(not self._active and not self._stopped and self._fault is None,
                    'install requires a healthy live safe point')
            self._boundary('install')
            require(export.accumulation == self.export.accumulation and
                    export.recipe_id == self.export.recipe_id and
                    {k: (v.run_genesis_id, v.run_id, v.lineage_id) for k, v in export.identities.items()} ==
                    {k: (v.run_genesis_id, v.run_id, v.lineage_id) for k, v in self.export.identities.items()},
                    'replacement recipe/run lineage changed')
            owner = getattr(self._session, 'owner', None)
            if owner is not None:
                from .mlx_native.owner_state import MLXBlockOwner
                from mesh.runtime.promotion_adoption import BlockInstallState
                require(type(owner_original) is BlockInstallState and
                        owner_original.geometry == owner.geometry and owner_original.block == owner.block,
                        'full native owner restore requires its independent accepted original state')
            else:
                require(owner_original is None, 'owner restore cannot allocate an unconfigured share')
            if checkpoint_initializer is not None:
                from mesh.runtime.fleet_native_mlx_restore import MLXCheckpointInitializer
                require(type(checkpoint_initializer) is MLXCheckpointInitializer and owner is not None and
                    checkpoint_initializer.run == self.inputs.run_object and
                    checkpoint_initializer.original.descriptor() == self.export.descriptor() and
                    checkpoint_initializer.export().descriptor() == export.descriptor() and
                    checkpoint_initializer.view.index(checkpoint_initializer.reference)['observation']['digest'] ==
                    expected_root, 'replacement checkpoint initializer differs from accepted export/source')
            self._ensure_native_limits()
            candidate = (self._factory(export) if checkpoint_initializer is None else
                checkpoint_initializer.candidate(original_owner=owner_original))
            from mesh.runtime.fleet_native_schedule import NativeSchedule
            schedule = self.rates if type(self.rates) is NativeSchedule else None
            if schedule is not None:
                schedule.bind_mlx_recipe(export.recipe)
                candidate.schedule = schedule.clone()
            if owner is not None and checkpoint_initializer is None:
                candidate.owner = MLXBlockOwner(candidate, run=self.inputs.run_object, original=owner_original)
            receipt = mlx_state.restore_checkpoint(candidate, records, expected_root=expected_root)
            if schedule is not None:
                candidate.schedule.inherit_replay(schedule)
            from mesh.runtime.fleet_native_bookkeeping import MLXPhysicalBookkeeping
            warm_install = (self.bookkeeping.prepare_install(candidate,export)
                if type(self.bookkeeping) is MLXPhysicalBookkeeping else None)
            with self._commit_guard():
                if warm_install is not None:
                    warm_install.check()
                if self.execution_profile == 'native':
                    candidate.activate_rng()
                self.export, self._session, self._counters = export, candidate, dict(candidate.counters)
                if warm_install is not None:
                    warm_install.apply()
                if schedule is not None:
                    self.rates = candidate.schedule
                self._bookkeeping = {n: deepcopy(candidate.warm[n]) for n in _EXTERNAL_WARM}
            self._phase = 'idle'
            return receipt

    def capture_trunk_tensors(self, *, include_router_beta=True, canonical_names=True):
        """Trunk tensors out: capture dense non-expert trunk tensors at a healthy optimizer boundary."""
        with self._lock:
            require(not self._active and self._fault is None and not self._stopped,
                    'trunk capture requires a healthy safe point')
            self._boundary('trunk_capture')
            session = self._ensure_session()
            require(getattr(getattr(session, 'window', None), 'microsteps', 0) == 0,
                    'trunk capture requires a committed optimizer boundary')
            return session.capture_trunk_tensors(
                include_router_beta=include_router_beta,
                canonical_names=canonical_names,
            )

    def install_trunk_result(self, updates, *, expected_digest=None):
        """Sealed result in: preflight, verify optional digest, and atomically commit trunk updates."""
        with self._lock:
            require(not self._active and self._fault is None and not self._stopped,
                    'trunk install requires a healthy safe point')
            self._boundary('trunk_install')
            session = self._ensure_session()
            require(getattr(getattr(session, 'window', None), 'microsteps', 0) == 0,
                    'trunk install requires a committed optimizer boundary')
            if expected_digest is not None:
                ordered = tuple((k, updates[k]) for k in sorted(updates))
                require(ids.sha256(mlx_state.pack(ordered)) == expected_digest,
                        'sealed trunk result digest differs')
            try:
                touched = session.install_trunk_tensors(updates, commit_guard=self._commit_guard)
                self._refresh_physical_bookkeeping()
                return touched
            except BaseException:
                self._fault = 'native-trunk-install'
                raise

    def reset_trunk_optimizer_slices(self, views):
        """Optimizer hooks: reset dense trunk optimizer moments for installed fragment views."""
        with self._lock:
            require(not self._active and self._fault is None and not self._stopped,
                    'trunk optimizer reset requires a healthy safe point')
            self._boundary('trunk_opt_reset')
            session = self._ensure_session()
            require(getattr(getattr(session, 'window', None), 'microsteps', 0) == 0,
                    'trunk optimizer reset requires a committed optimizer boundary')
            return session.reset_trunk_optimizer_slices(views)

    def trunk_adapter(self, *, include_router_beta=True):
        """Return a Spark-compatible trunk contribution interface bound to this participant."""
        from .mlx_trunk import MLXTrunkContributionInterface
        return MLXTrunkContributionInterface(self, include_router_beta=include_router_beta)

    def capture_numerical(self, layer, expert):
        with self._lock:
            require(not self._active and self._fault is None, 'numerical capture requires a safe point')
            return self._ensure_session().capture_expert(layer, expert)

    def capture_contribution(self, layer, expert, *, metadata, codec_name, error_feedback=None):
        with self._lock:
            session = self._ensure_session()
            require(getattr(getattr(session, 'window', None), 'microsteps', 0) == 0,
                    'contribution requires a committed optimizer boundary')
            captured = self.capture_numerical(layer, expert)
            cfg = self.export.shape_config
            return mlx_state.numerical_capture(captured,
                expected_identity=self.export.identities[layer, expert],
                expected_checksum=self.export.checksums[layer, expert], metadata=metadata,
                codec_name=codec_name, rank=int(cfg['adapter_rank']),
                width=int(cfg['moe_latent_dim']), hidden=int(cfg['moe_intermediate_size']),
                error_feedback=error_feedback)

    def capture_owner_contribution(self, layer, expert, *, metadata, codec_name, error_feedback=None):
        """Capture the real resident row in the fleet's canonical owner axes."""
        from .mlx_native.owner import model_layer, numerical_capture
        from mesh.control import schema as S
        require(S.is_native_owner_layout(self.inputs.run_object),
                'explicit native owner layout required')
        cfg = self.export.shape_config
        pattern = cfg['hybrid_override_pattern']
        position = model_layer(layer, pattern=pattern)
        with self._lock:
            require(not self._active and self._fault is None, 'owner capture requires a healthy safe point')
            self._boundary('owner_capture')
            session = self._ensure_session()
            require(getattr(getattr(session, 'window', None), 'microsteps', 0) == 0,
                    'owner contribution requires a committed optimizer boundary')
            captured = session.capture_expert(position, expert)
            return numerical_capture(captured, expected_identity=self.export.identities[position, expert],
                expected_checksum=self.export.checksums[position, expert], metadata=metadata,
                codec_name=codec_name, rank=int(cfg['adapter_rank']),
                width=int(cfg['moe_latent_dim']), hidden=int(cfg['moe_intermediate_size']),
                error_feedback=error_feedback, pattern=pattern)

    def fold(self, *, cohorts=None, owner_composer=None, key=None, evidence=None,
             source_step=None, activation_step=None, update_id=None,
             min_participants=None, required_participants=None, block_evidence=None, source_budget=None):
        """Stage native main owner numerics at the original participant boundary.

        The prospective state is not an E publication or an install receipt.
        The real owner service must keep its original accepted set and commit
        identity, then install only the independently accepted complete state.
        """
        if block_evidence is not None:
            require(all(v is None for v in (cohorts,owner_composer,key,evidence)),
                'whole owner FHE cannot be combined with a partial cohort')
            return self._fold_block(block_evidence=block_evidence,source_step=source_step,
                activation_step=activation_step,update_id=update_id,min_participants=min_participants,
                required_participants=required_participants, source_budget=source_budget)
        require(source_budget is None, 'original source budget is only supported for whole owner folds')
        with self._lock:
            require(self._bootstrap is None or (not self._bootstrap._active and
                self._bootstrap._owner_operation is None), 'owner restore/transfer cannot authorize fold')
            require(not self._active and self._fault is None and not self._stopped,
                    'owner fold requires a healthy live safe point')
            self._boundary('owner_fold')
            session = self._ensure_session()
            from .mlx_native.owner_state import MLXBlockOwner
            from mesh.control import schema as S
            require(type(getattr(session, 'owner', None)) is MLXBlockOwner and
                session.owner.session is session and session.window.microsteps == 0 and
                S.RUN_OBJECTS.encode(session.owner.run) == S.RUN_OBJECTS.encode(self.inputs.run_object),
                'complete original native owner and optimizer boundary required')
            if key is not None or evidence is not None:
                from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
                from mesh.runtime.owner_assignment import BlockAssignment
                require(cohorts is None and owner_composer is None and
                    type(self._bootstrap) is NativeBootstrap and self._bootstrap.inputs is self.inputs and
                    self._bootstrap.snapshot is not None, 'original authenticated native assignment required for FHE fold')
                assignment = BlockAssignment.from_bytes(self._bootstrap.snapshot['assignment'])
                subject = self.inputs.participant_id, self.inputs.incarnation
                require(assignment.binding == S.binding_of(self.inputs.run_object) and
                    assignment.blocks_for(*subject) == (session.owner.block,) and
                    subject in assignment.composer_map and len(assignment.composer_map[subject]) == 1,
                    'FHE fold owner differs from its original authenticated assignment')
                require(type(source_step) is int and type(activation_step) is int and
                    0 <= source_step <= activation_step and type(update_id) is str and 0 < len(update_id) <= 256,
                    'original main fold round identity required')
                check_round = None
                if session.owner.execution['fold'].get('v') in (3, 4):
                    from mesh.runtime.fleet_native_round import RankOwnerRound
                    check_round = RankOwnerRound(self._bootstrap, session.owner, assignment)
                    check_round.check()
                result = session.owner.prepare_evidence_fold(key=key, evidence=evidence,
                    source_step=source_step, activation_step=activation_step, update_id=update_id,
                    assignment=assignment,
                    owner_composer=assignment.composer_map[subject][0], min_participants=min_participants,
                    required_participants=required_participants, boundary=self._boundary)
                if check_round is not None:check_round.check()
            else:
                require(all(v is None for v in (source_step, activation_step, update_id,
                    min_participants, required_participants)), 'local numerical rows cannot replace an original FHE round')
                result = session.owner.prepare_fold(cohorts, owner_composer=owner_composer, boundary=self._boundary)
            with self._commit_guard():
                return result

    def _fold_block(self, *, source_budget=None, **cohort):
        from mesh.control import schema as S
        from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
        from mesh.runtime.fleet_native_round import RankOwnerRound
        from mesh.runtime.fleet_native_block_fold import prepare_mlx
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.runtime.committed_reads import ReadBudget
        from .mlx_native.owner_state import MLXBlockOwner
        require(source_budget is None or type(source_budget) is ReadBudget,
            'original whole owner source budget required')
        with self._lock if source_budget is None else source_budget.locked(self._lock):
            require(type(self._bootstrap) is NativeBootstrap and self._bootstrap.inputs is self.inputs and
                self._bootstrap.snapshot is not None and not self._bootstrap._active and
                self._bootstrap._owner_operation is None and not self._active and self._fault is None and
                not self._stopped,'complete original healthy native owner safe point required')
            self._boundary('owner_fold_block')
            session = self._ensure_session()
            require(type(getattr(session,'owner',None)) is MLXBlockOwner and
                session.owner.session is session and session.window.microsteps == 0 and
                S.RUN_OBJECTS.encode(session.owner.run) == S.RUN_OBJECTS.encode(self.inputs.run_object),
                'original native owner and optimizer boundary required')
            assignment = BlockAssignment.from_bytes(self._bootstrap.snapshot['assignment'])
            original = RankOwnerRound(self._bootstrap,session.owner,assignment,source_budget=source_budget)
            def boundary():
                self._boundary('owner_fold_block')
                original.check()
            boundary()
            result = prepare_mlx(session.owner,original.state,assignment,**cohort,boundary=boundary,deadline=original.end)
            boundary()
            with self._commit_guard():
                return result

    def progress(self):
        return Progress(self._counters['productive_tokens'], max(1, self._clock() - self._started))

    def health(self):
        return dict(phase=self._phase, attached=self._session is not None, active=self._active,
            last_boundary_ns=self._last_boundary, last_progress_ns=self._last_progress,
            steps=self._counters['steps'], productive_tokens=self._counters['productive_tokens'],
            fault=self._fault, stopped=self._stopped, callback_errors=self._callback_errors,
            optimizer_steps=self._counters['steps'], accumulation=self.export.accumulation,
            microsteps_in_window=getattr(getattr(self._session, 'window', None), 'microsteps', 0))

    def check_watchdog(self, fence_id):
        """External supervisor polling must continue if a native kernel stalls."""
        with self._watchdog_lock:
            now = self._clock()
            stalled = self._active and (now - self._last_boundary > self._watchdog_ns or
                                       now - self._last_progress > self._watchdog_ns)
        if stalled:
            self.request_cancel(fence_id)
        return not stalled

    def capability_report(self):
        from .mlx_native.package import capability
        return capability(execution_profile=self.execution_profile)


def attach(**bindings):
    return MLXParticipant(**bindings)


@dataclass(frozen=True)
class _RankDataInputs:
    """RankDataProvider's data contract, independent of trainer startup."""
    participant_id: str
    incarnation: int
    run_object: Mapping[str, object]
    manifest: object
    transport: object
    lookup_range: Callable[[str], dict]
    clock_source: Callable[[], dict]
    fence_source: Callable[[], str | None] | None = None
    unsupported_thresholds: tuple[int, ...] = ()
    permission_source: Callable[[], object] | None = None
    member_table: object | None = None
    corpus_source: Callable[[bytes, int], bytes] | None = None
    sign_canon_http: Callable[[str, str], dict[str, str]] | None = None
    control_pubkey: bytes | None = None
    composer_ids: tuple[int, ...] = ()


class _RankMemberTable(CorpusMemberTable):
    """Use the shared signed validator and retain its trusted stream resolver."""
    def __init__(self, signed, resolver):
        super().__init__(signed, resolver)
        self.resolver = resolver  # stream_for_inputs re-verifies the exact seal.


def run_rank(environ, *, state_path, batch_rows=None, shape=SHAPE,
             optimized_recipe=False, ordered_reductions=False, trunk_authority=None,
             accum_rows=1, microbatch_rows=None):
    """Consume only the existing inherited authenticated duplex descriptors.

    backendmount owns RankFleetProvider.native_bindings(backend,shape), dispatch,
    health callbacks and descriptor lifecycle. Missing mounts fail before MLX.
    """
    from mesh.runtime.fleet_native_host import run_rank as installed_rank
    return installed_rank(environ, backend='mlx-metal', shape=shape,
                          state_path=state_path, batch_rows=batch_rows,
                          optimized_recipe=optimized_recipe,
                          ordered_reductions=ordered_reductions,
                          trunk_authority=trunk_authority,
                          accum_rows=accum_rows,
                          microbatch_rows=microbatch_rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-id', default='m5max-128')
    parser.add_argument('--shape', default=SHAPE)
    parser.add_argument('--rank', type=int, default=1)
    parser.add_argument('--state-path', default='dyn/mlx-grants.json')
    parser.add_argument('--optimized-recipe', action='store_true')
    parser.add_argument('--ordered-reductions', action='store_true')
    parser.add_argument('--trunk-authority', default=None)
    parser.add_argument('--accum-rows', type=int, default=1)
    parser.add_argument('--microbatch-rows', type=int, default=None)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    hardware_argv(args.class_id, args.shape, args.rank,
                  optimized_recipe=args.optimized_recipe,
                  ordered_reductions=args.ordered_reductions,
                  trunk_authority=args.trunk_authority,
                  accum_rows=args.accum_rows,
                  microbatch_rows=args.microbatch_rows)
    if args.plan_only:
        import json
        from .mlx_native.package import capability
        report = capability(execution_profile='native')
        report['package_digest'] = report['package_digest'].hex()
        report.update(shape_id=args.shape, optimized_recipe=bool(args.optimized_recipe),
            ordered_reductions=bool(args.ordered_reductions),
            status='INCOMPLETE', missing=['backendmount', 'gate-proven-M1',
            'authenticated-export/documents/schedule', 'macpkg-build', 'granted-native-execution'])
        print(json.dumps(report, sort_keys=True))
        return 2
    try:
        run_rank(os.environ, state_path=args.state_path, shape=args.shape,
                 optimized_recipe=args.optimized_recipe,
                 ordered_reductions=args.ordered_reductions,
                 trunk_authority=args.trunk_authority,
                 accum_rows=args.accum_rows,
                 microbatch_rows=args.microbatch_rows)
    except Exception as exc:
        # Do not print provider payloads, key material, argv or environment.
        import traceback
        traceback.print_exc(file=sys.stderr)
        detail = getattr(exc, 'status', None)
        suffix = f' [{detail.name}] {exc}' if detail is not None else ''
        print('INCOMPLETE MLX participant: ' + type(exc).__name__ + suffix, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
