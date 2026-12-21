"""Training safe points over injected, authoritative fleet learner state.

The attachment supplies the current main model, loss and optimizer callbacks.
This library never creates independent seeded weights or chooses an optimizer.
Checkpoint bytes use the existing exact-state profile and are local artifacts,
not a new fleet wire record or an authentication mechanism.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import math as _math
import os as _os
from threading import Event, Lock
import time

from mesh.runtime.fleet_formats import convert_token_batch
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.spark_checkpoint import BackendContext, context_as_dict
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D

from .tensors import capture_tensor, materialize_tree, snapshot_tree
from .recipes import SPARK_DEFAULT_RECIPE, context_record, require_binding, validate as validate_recipe


@dataclass(frozen=True)
class CheckpointAuthority:
    """Expected values from the attachment, never derived from incoming bytes."""

    digest: bytes
    context: BackendContext
    model_specs: dict

    def __post_init__(self):
        F.require(type(self.digest) is bytes and len(self.digest) == 32, 'checkpoint digest required')
        F.require(type(self.context) is BackendContext and bool(self.model_specs), 'checkpoint receiver required')
        F.require(all(type(k) is str and type(v) is F.TensorSpec and v.name == k
                      for k, v in self.model_specs.items()), 'named model receiver specs required')
        object.__setattr__(self, 'model_specs', dict(self.model_specs))


@dataclass(frozen=True)
class LearnerBindings:
    """Trusted local mount, supplied by spark/participant under the main recipe.

    loss_sum(inputs, targets, bool_mask, step) returns a scalar *sum* over
    productive targets. optimizer_step(step, actual_tokens) applies the frozen
    clipping/schedule/optimizer/router maintenance, and zero_grad clears all
    participating parameters. No alternate optimizer is created by this seam.

    state_objects includes model and optimizer, plus every auxiliary learner
    coordinator/bridge/RNG object required by the mounted recipe. Each provides
    state_dict/load_state_dict; exact readback is mandatory. Supervisor grant,
    EF and transport journals retain their existing independent durability.
    refresh_execution rebuilds and verifies native execution caches from the
    installed logical bases/scales; it must raise on failed native readback.
    refresh_synced(runtime_index, expert_id), when mounted, performs the same
    verification for the runtime changed by one authenticated expert install.
    Restore and whole-state installation always use refresh_execution.
    """

    model: object
    state_objects: dict
    restore_order: tuple
    zero_grad: object
    loss_sum: object
    optimizer_step: object
    numerics: object
    refresh_execution: object
    device: str = 'cpu'
    prepare_batch: object = None
    accumulation: int = 1
    after_backward: object = None
    accumulation_tensors: object = None
    discard_callback: object = None
    microbatch_rows: int = 0
    finish_microbatch: object = None
    refresh_synced: object = None
    execution_recipe_id: str | None = None
    microbatch_scope: object = None
    optimized_recipe: bool = False
    ordered_reductions: bool = False
    eval_loss_sum: object = None

    def discard(self):
        """Consume failed caller bindings. They cannot be retried or exported.

        Native mounts must supply a callback to drop their external aliases.
        No full-replica host clone is made for a speculative rollback.
        """
        callback = self.discard_callback
        object.__setattr__(self, '_discarded', True)
        for name in ('model', 'numerics', 'zero_grad', 'loss_sum', 'optimizer_step',
                     'refresh_execution', 'prepare_batch', 'after_backward', 'accumulation_tensors',
                     'discard_callback', 'finish_microbatch', 'refresh_synced', 'microbatch_scope',
                     'eval_loss_sum'):
            object.__setattr__(self, name, None)
        object.__setattr__(self, 'state_objects', {})
        object.__setattr__(self, 'restore_order', ())
        if callback is not None:
            callback()

    def require_valid(self):
        F.require(not getattr(self, '_discarded', False), 'failed caller bindings were discarded', D.REFUSED_STATE)

    def __post_init__(self):
        F.require(set(self.restore_order) == set(self.state_objects) and
                  len(self.restore_order) == len(self.state_objects) and
                  {'model', 'optimizer'} <= set(self.state_objects), 'complete explicit restore order required')
        F.require(self.state_objects['model'] is self.model, 'model checkpoint binding differs')
        F.require(all(callable(h) for h in (self.zero_grad, self.loss_sum, self.optimizer_step, self.refresh_execution)),
                  'current recipe callbacks required')
        F.require(all(callable(getattr(o, n, None)) for o in self.state_objects.values()
                      for n in ('state_dict', 'load_state_dict')), 'state objects must support exact checkpoint hooks')
        F.require(self.device == 'cpu' or self.device in ('cuda', 'cuda:0'), 'one CPU/test or CUDA device required')
        F.require(type(self.accumulation) is int and self.accumulation > 0, 'authenticated accumulation count required')
        F.require(self.after_backward is None or callable(self.after_backward), 'invalid backward finalizer')
        F.require(self.discard_callback is None or callable(self.discard_callback), 'invalid discard callback')
        F.require(self.microbatch_scope is None or callable(self.microbatch_scope), 'invalid microbatch scope')
        F.require(self.refresh_synced is None or callable(self.refresh_synced), 'invalid synced refresh callback')
        objects = dict(self.state_objects)
        if self.accumulation > 1:
            from .accumulation import GradientWindow
            F.require('gradient_window' not in objects, 'reserved gradient window object')
            objects['gradient_window'] = GradientWindow(self.model, self.accumulation, self.accumulation_tensors)
            object.__setattr__(self, 'restore_order', self.restore_order + ('gradient_window',))
        object.__setattr__(self, 'state_objects', objects)


@dataclass(frozen=True)
class StepResult:
    status: str
    batch_id: int | None
    actual_tokens: int
    optimizer_applied: bool


def capture_initial_checkpoint(bindings, *, context, model_specs):
    """Offline export of an *already initialized* authoritative learner.

    The caller authenticates the resulting digest through its existing shared
    checkpoint path. Exporting arbitrary local state does not authorize it.
    No RNG seed, weights, optimizer or identity is synthesized here.
    """
    F.require(type(bindings) is LearnerBindings and type(context) is BackendContext, 'typed source required')
    bindings.require_valid()
    require_binding(bindings, context)
    bindings.numerics.verify_initialization()
    model = bindings.model.state_dict()
    F.require(set(model) == set(model_specs), 'source tensor inventory differs')
    for name, tensor in model.items():
        capture_tensor(tensor, source_spec=model_specs[name], expected_spec=model_specs[name])
    import torch

    rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
    if bindings.device.startswith('cuda'):
        rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(bindings.device))
    return F.pack(dict(context=context_as_dict(context),
        state={name: snapshot_tree(obj.state_dict()) for name, obj in bindings.state_objects.items()},
        rng=rng, steps=0, tokens=0, elapsed_ns=0))


class SparkBackend:
    """One-rank backend, constructed only by verified checkpoint installation."""

    def __init__(self, *args, **kwargs):
        raise TypeError('use SparkBackend.from_checkpoint with independent authority')

    @classmethod
    def from_checkpoint(cls, bindings, raw, *, authority, stream, identity, permission,
                        progress_callback=None, health_callback=None):
        from mesh.data.fleet_stream import CorpusIdentity

        F.require(type(bindings) is LearnerBindings and type(authority) is CheckpointAuthority,
                  'typed bindings and checkpoint authority required')
        bindings.require_valid()
        require_binding(bindings, authority.context)
        if bindings.device.startswith('cuda'):
            F.require(callable(bindings.discard_callback), 'native restore needs an external alias discard hook')
        F.require(type(identity) is CorpusIdentity, 'configured corpus identity required')
        identity.validate()
        if authority.context.execution_profile != 'sim':
            from mesh.control import schema as _S
            import torch as _torch
            cpu_non_prod = (
                bindings.device == 'cpu'
                and authority.context.execution_profile == 'cuda'
                and (authority.context.shape_id == 'fine3_p2_e8_k2_d128_cpu' or not _torch.cuda.is_available())
                and not _S.is_production_launch_eligible(authority.context.shape_id)
            )
            if not cpu_non_prod:
                F.require(bindings.device.startswith('cuda') == (authority.context.execution_profile == 'cuda'),
                          'device/execution profile differs')
        if authority.context.execution_profile == 'cuda':
            F.require(identity == CorpusIdentity.production(), 'production requires frozen sequence')
        F.require(callable(permission) and all(callable(getattr(stream, name, None))
                  for name in ('pull', 'note_trained', 'stop', 'retry_completions')), 'grant stream hooks required')
        self = object.__new__(cls)
        self.bindings, self.stream, self.identity = bindings, stream, identity
        self.context, self.specs, self.permission = authority.context, dict(authority.model_specs), permission
        self.progress_callback, self.health_callback = progress_callback, health_callback
        self._lock, self._cancel, self._drain = Lock(), Event(), Event()
        self._control_lock = Lock()
        self._fence = None
        self._stop_result = None
        self._stop_done = False
        self._status, self._phase, self._callback_error = 'initializing', 'restore', None
        self._tainted = False
        self._applied_unaccounted = False
        self._tokens = self._steps = self._elapsed_ns = 0
        self._started_ns = time.monotonic_ns()
        self._last_commit_ns = self._started_ns
        from mesh.runtime.step_phase_timer import StepPhaseTimer
        self._phase_timer = StepPhaseTimer(cuda=bindings.device.startswith('cuda'))
        self._defer_step_log = False
        self._pending_step_rec = None
        self._window_loss_sum = 0.0
        self._window_loss_tokens = 0
        self._restore_started = False
        try:
            with self._safe_point():
                self._restore(raw, authority)
                bindings.numerics.verify_initialization()
                bindings.refresh_execution()
        except BaseException:
            if self._restore_started:
                bindings.discard()
            raise
        self._status = 'ready'
        self._emit('ready')
        return self

    @contextmanager
    def _safe_point(self):
        F.require(self._lock.acquire(blocking=False), 'learner is not at a safe point', D.REFUSED_STATE)
        try:
            yield
        except BaseException:
            if not (self._stop_done and not self._tainted and self._status in ('cancelled', 'drained')):
                self._status = 'faulted'
            raise
        finally:
            self._lock.release()

    def _emit(self, phase):
        self._phase = phase
        if self.progress_callback is None and self.health_callback is None:
            return
        event = dict(status=self._status, phase=phase, steps=self._steps, productive_tokens=self._tokens,
                     elapsed_ns=self.progress().elapsed_ns, tainted=self._tainted)
        for hook in (self.progress_callback, self.health_callback):
            if hook is not None:
                try:
                    hook(dict(event))
                except Exception as exc:
                    # A telemetry failure cannot interrupt optimizer/accounting.
                    self._callback_error = type(exc).__name__

    def progress(self):
        from mesh.node_supervisor.benchmark import Progress

        return Progress(self._tokens, self._elapsed_ns + time.monotonic_ns() - self._started_ns)

    def health(self):
        return dict(status=self._status, phase=self._phase, tainted=self._tainted,
                    callback_error=self._callback_error, optimizer_steps=self._steps,
                    accumulation=self.bindings.accumulation,
                    microsteps_in_window=self.window.microsteps if self.window else 0, stop_pending=(self._cancel.is_set() or
                    self._drain.is_set()) and not self._stop_done)

    def capability_report(self):
        """Descriptive backend support, never authenticated class qualification."""
        cuda = self.context.execution_profile == 'cuda'
        return dict(capacity_class=self.context.capacity_class, backend='cuda' if cuda else self.context.execution_profile,
                    architecture='nvidia-gb10' if cuda else 'test',
                    shape_id=self.context.shape_id, rank_count=1, accelerator_count=int(cuda),
                    execution_profile=self.context.execution_profile, qualification='UNSEALED',
                    execution_recipe_id=self.context.execution_recipe_id,
                    owner_eligible=False, measured_owner_result=None, full_replica_measured=False,
                    productive_tokens=self.progress().tokens, elapsed_ns=self.progress().elapsed_ns,
                    canonical_base_format='pair8-logical-ternary', native_execution_format='compact-fp4-sm121a' if cuda else None,
                    factor_layout=('expert,rank,input', 'expert,output,rank'))

    def _request_stop(self, fence_id, event):
        F.require(ids.is_hex32(fence_id), 'authenticated own fence required')
        with self._control_lock:
            F.require(self._fence in (None, fence_id), 'cannot replace stop identity')
            self._fence = fence_id
            event.set()

    def cancel(self, fence_id):
        """Thread-safe request; the training thread stops at the next safe point."""
        self._request_stop(fence_id, self._cancel)

    def drain(self, fence_id):
        """Finish an in-flight step, account it once, then stop before another pull."""
        self._request_stop(fence_id, self._drain)

    def _completions_durable(self):
        # FleetStream retires fully reported parts into the client's pending
        # journal; only an acknowledged Complete removes that pending body.
        # Inspect both before stop clears partial progress. Equivalent rank
        # streams must expose these views too; missing evidence fails closed.
        progress = getattr(self.stream, '_progress', None)
        state = getattr(getattr(self.stream, 'client', None), 'state', None)
        return (isinstance(progress, dict) and isinstance(state, dict) and 'pending' in state
                and not state['pending']
                and not any(p['trained'] and not p['reported'] for p in progress.values()))

    def _stop(self):
        if not self._stop_done:
            # Abandon can reissue a partially trained or unacknowledged part.
            # Keep that update out of durable learner state, including across
            # ambiguous stop retries after the stream has cleared its progress.
            self._tainted = (self._tainted or self._applied_unaccounted
                             or not self._completions_durable())
            if self.window is None or not self.window.microsteps:
                self.bindings.zero_grad()
            self._status = 'cancelled' if self._cancel.is_set() else 'drained'
            self._emit('stop')
            self._stop_result = self.stream.stop(self._fence, reason=self._status)
            self._stop_done = True
        return StepResult(self._status, None, 0, False)

    def poll_stop(self):
        """Retry the same Abandon/fence identity after ambiguous stop results."""
        with self._safe_point():
            F.require(self._cancel.is_set() or self._drain.is_set(), 'no stop requested')
            return self._stop()

    def flush_step_log(self):
        rec = self._pending_step_rec
        if rec is None:
            return
        self._pending_step_rec = None
        import json as _json
        step_s, phase_s = self._phase_timer.finish_step()
        t_log = time.perf_counter_ns()
        rec['step_s'] = step_s
        w_toks = int(rec.get('window_tokens', 0))
        rec['tok_s'] = round(w_toks / step_s, 1) if (w_toks > 0 and step_s > 0.0) else 0.0
        rec['phase_s'] = phase_s
        print(
            f'NATIVE_TRAIN_STEP {_json.dumps(rec, sort_keys=True)}',
            flush=True,
        )
        self._phase_timer.add_ns('logging', time.perf_counter_ns() - t_log)

    def step(self):
        import torch
        from mesh.data.fleet_stream import _ISSUE_TRANSIENT

        timer = self._phase_timer
        timer.begin_step()
        with self._safe_point():
            F.require(self._status in ('ready', 'training', 'drained', 'cancelled'), 'backend faulted', D.REFUSED_STATE)
            if self._cancel.is_set() or self._drain.is_set():
                return self._stop()
            t_perm = timer.start()
            self.permission()  # authenticated clock/hold/fence check
            timer.stop('permission_check', t_perm)
            self._status = 'training'
            self._emit('before_pull')
            if self._cancel.is_set() or self._drain.is_set():
                return self._stop()
            t_fetch = timer.start()
            try:
                batch = self.stream.pull()
            except DynError as exc:
                timer.stop('data_fetch', t_fetch)
                if exc.status not in _ISSUE_TRANSIENT:
                    raise
                # No batch or optimizer mutation occurred. FleetStream keeps
                # the original pending Issue identity/deadline for the retry.
                self._status = 'ready'
                self._emit('waiting')
                if self._cancel.is_set() or self._drain.is_set():
                    return self._stop()
                return StepResult('waiting', None, 0, False)
            if self._cancel.is_set():
                timer.stop('data_fetch', t_fetch)
                return self._stop()
            if batch is None:
                timer.stop('data_fetch', t_fetch)
                if self._drain.is_set():
                    return self._stop()
                self._status = 'ready'
                self._emit('waiting')
                return StepResult('waiting', None, 0, False)
            tokens = convert_token_batch(batch, expected_identity=self.identity)
            if self.bindings.prepare_batch is not None:
                self.bindings.prepare_batch(batch)
            inputs = materialize_tree(tokens.inputs, device=self.bindings.device)
            targets = materialize_tree(tokens.targets, device=self.bindings.device)
            mask = materialize_tree(tokens.mask, device=self.bindings.device)
            timer.stop('data_fetch', t_fetch)
            t_perm = timer.start()
            self.permission()
            timer.stop('permission_check', t_perm)
            if (
                not self._cancel.is_set()
                and not self._drain.is_set()
                and getattr(self.stream, 'input_journal', None) is None
                and getattr(self.stream, 'numerical_journal', None) is None
                and hasattr(self.stream, 'prefetch_next')
            ):
                t_pf = timer.start()
                self.stream.prefetch_next()
                timer.stop('data_fetch', t_pf)
            if self.window is None or not self.window.microsteps:
                t_zg = timer.start(cuda=True)
                self.bindings.zero_grad()
                timer.stop('optimizer', t_zg, cuda=True)
            applied = False
            if tokens.actual_tokens:
                self._emit('before_forward')
                if self._cancel.is_set():
                    return self._stop()
                if self.window is not None:
                    self._applied_unaccounted = True
                rows = self.bindings.microbatch_rows or inputs.shape[0]
                F.require(type(rows) is int and rows > 0, 'positive microbatch rows required')
                from mesh.runtime.fleet_native_faa_samples import recording
                from .faa_samples import capture
                sink = getattr(self.stream, 'replay_backward', None) or getattr(self.stream, 'numerical_journal', None)
                sub_count = (inputs.shape[0] + rows - 1) // rows
                defer_loss_sync = (
                    sub_count > 1
                    and _os.environ.get('MESH_DEFER_LOSS_SYNC', '1').strip().lower() not in ('0', 'false', 'no', 'off')
                )
                base_mb = self.window.sub_microsteps if self.window is not None else 0
                _mb_loss_acc = None
                _mb_all_finite = None
                with recording(sink, self, batch, capture, cancel=self._cancel):
                    for sub_idx, start in enumerate(range(0, inputs.shape[0], rows)):
                        end = min(start+rows, inputs.shape[0])
                        if start:
                            t_perm = timer.start()
                            self.permission()
                            timer.stop('permission_check', t_perm)
                        scope = (
                            self.bindings.microbatch_scope(self._steps, base_mb + sub_idx)
                            if self.bindings.microbatch_scope is not None
                            else nullcontext()
                        )
                        with scope:
                            t_fwd = timer.start(cuda=True)
                            loss_sum = self.bindings.loss_sum(inputs[start:end], targets[start:end], mask[start:end], self._steps)
                            F.require(isinstance(loss_sum, torch.Tensor) and loss_sum.ndim == 0,
                                      'finite scalar productive loss sum required')
                            if not defer_loss_sync:
                                _loss_val = float(loss_sum.detach().item())
                                F.require(_math.isfinite(_loss_val), 'finite scalar productive loss sum required')
                                self._window_loss_sum += _loss_val
                            else:
                                _loss_det = loss_sum.detach()
                                _loss_f64 = _loss_det.to(dtype=torch.float64)
                                _loss_ok = torch.isfinite(_loss_det)
                                _mb_loss_acc = _loss_f64 if _mb_loss_acc is None else (_mb_loss_acc + _loss_f64)
                                _mb_all_finite = _loss_ok if _mb_all_finite is None else (_mb_all_finite & _loss_ok)
                            timer.stop('forward', t_fwd, cuda=True)
                            self._emit('before_backward')
                            if self._cancel.is_set():
                                return self._stop()
                            t_bwd = timer.start(cuda=True)
                            (loss_sum / tokens.actual_tokens / self.bindings.accumulation).backward()
                            if self.bindings.finish_microbatch is not None:
                                self.bindings.finish_microbatch()
                            del loss_sum
                            timer.stop('backward', t_bwd, cuda=True)
                    if _mb_loss_acc is not None:
                        t_fin = timer.start(cuda=True)
                        _loss_val = float(
                            torch.where(
                                _mb_all_finite,
                                _mb_loss_acc,
                                _mb_loss_acc.new_tensor(float('nan')),
                            ).item()
                        )
                        F.require(_math.isfinite(_loss_val), 'finite scalar productive loss sum required')
                        self._window_loss_sum += _loss_val
                        timer.stop('forward', t_fin, cuda=True)
                self._window_loss_tokens += int(tokens.actual_tokens)
                if self.bindings.after_backward is not None:
                    t_ab = timer.start(cuda=True)
                    self.bindings.after_backward()
                    timer.stop('backward', t_ab, cuda=True)
                if self.bindings.device.startswith('cuda'):
                    t_reclaim = timer.start()
                    try:
                        from mesh.runtime.host_memory_reclaim import (
                            host_meminfo_summary as _host_meminfo_summary,
                            reclaim_host_memory as _reclaim_host_memory,
                        )
                        _avail = int(_host_meminfo_summary().get('mem_available_bytes', 0))
                        if 0 < _avail < (16 << 30):
                            if _avail < (12 << 30):
                                _reclaim_host_memory(
                                    reason='post_backward_low_avail',
                                    torch_mod=torch,
                                )
                            else:
                                torch.cuda.empty_cache()
                    except Exception:
                        pass
                    finally:
                        timer.stop('mem_reclaim', t_reclaim)
                if self.window is not None:
                    self.window.microsteps += 1
                    self.window.sub_microsteps += sub_count
                    self.window.total_microsteps += 1
                    self.window.tokens += tokens.actual_tokens
                self._emit('before_optimizer')
                if self._cancel.is_set():
                    return self._stop()
                t_perm = timer.start()
                self.permission()  # final authorization point before mutation
                timer.stop('permission_check', t_perm)
                if self.window is None or self.window.microsteps == self.bindings.accumulation:
                    try:
                        window_tokens = self.window.tokens if self.window else tokens.actual_tokens
                        numerical = getattr(self.stream, 'numerical_journal', None)
                        replay = getattr(self.stream, 'replay_backward', None)
                        if replay is not None:
                            from mesh.runtime.fleet_native_faa_backward import ReplayBackward
                            from mesh.runtime.fleet_native_recompute import ReplayStream
                            F.require(type(self.stream) is ReplayStream and type(replay) is ReplayBackward
                                      and numerical is None, 'isolated backward requires its original replay stream')
                            replay.capture(self, step=self._steps, tokens=window_tokens, batch_id=batch.batch_id)
                        if getattr(numerical, 'faa_backward', False):
                            from mesh.runtime.fleet_native_faa_backward import observe
                            observe(numerical, self, step=self._steps, tokens=window_tokens, batch_id=batch.batch_id)
                            t_perm = timer.start()
                            self.permission()
                            timer.stop('permission_check', t_perm)
                            if self._cancel.is_set():
                                return self._stop()
                        t_opt = timer.start(cuda=True)
                        self.bindings.optimizer_step(self._steps, window_tokens)
                        timer.stop('optimizer', t_opt, cuda=True)
                    except BaseException:
                        # A multi-optimizer callback may have partially applied.
                        self._tainted = True
                        raise
                    self._applied_unaccounted = True
                    applied = True
                    self._steps += 1
                    _now_ns = time.monotonic_ns()
                    self._last_commit_ns = _now_ns
                    _w_toks = int(self._window_loss_tokens)
                    _mean_loss = (self._window_loss_sum / _w_toks) if _w_toks > 0 else float('nan')
                    self._window_loss_sum = 0.0
                    self._window_loss_tokens = 0
                    _origins = []
                    _ib = getattr(self.stream, '_input_batch', None)
                    if _ib is not None and len(_ib) == 2 and _ib[0] is batch:
                        _origins = list(_ib[1])
                    _step_lr = getattr(self.bindings.optimizer_step, 'last_lr', None)
                    _sched_lr = getattr(self.bindings.optimizer_step, 'last_schedule_lr', None)
                    _rewarm_scale = getattr(self.bindings.optimizer_step, 'last_rewarm_scale', None)
                    _clock_served = getattr(self.bindings.optimizer_step, 'last_clock_served', None)
                    _step_rec = {
                        'step': int(self._steps),
                        'tokens': int(self._tokens + tokens.actual_tokens),
                        'window_tokens': _w_toks,
                        'loss': round(_mean_loss, 6),
                        'batch_id': int(tokens.batch_id),
                    }
                    if int(inputs.shape[0]) > 1:
                        _step_rec['rows'] = int(inputs.shape[0])
                    if _step_lr is not None:
                        _step_rec['lr'] = float(_step_lr)
                    if _sched_lr is not None:
                        _step_rec['schedule_lr'] = float(_sched_lr)
                    if _rewarm_scale is not None:
                        _step_rec['trunk_rewarm_scale'] = float(_rewarm_scale)
                    if _clock_served is not None:
                        _step_rec['served_tokens'] = int(_clock_served)
                    if _origins:
                        _step_rec['data_pos'] = _origins[0]
                    _src_stream = getattr(self.stream, 'stream', self.stream)
                    _step_rec['source_retries'] = int(getattr(_src_stream, 'source_retry_total', 0))
                    self._pending_step_rec = _step_rec
                    if self.window is not None:
                        self.window.microsteps = self.window.sub_microsteps = self.window.tokens = 0
                    self._emit('after_optimizer')
                    if self._cancel.is_set():
                        # We cannot undo a completed update. Abandon, prohibit
                        # capture/checkpoint and require authoritative reinstallation.
                        self.flush_step_log()
                        self._tainted = True
                        self._stop()
                        return StepResult('cancelled', tokens.batch_id, tokens.actual_tokens, True)
            # All-masked rows still settle their sealed parts, without an Adam
            # decay/moment update, a zero-token optimizer step or fake progress.
            t_perm = timer.start()
            self.permission()
            timer.stop('permission_check', t_perm)
            if self._cancel.is_set():
                if applied:
                    self.flush_step_log()
                self._tainted = self._tainted or applied or self._applied_unaccounted
                self._stop()
                return StepResult('cancelled', tokens.batch_id, tokens.actual_tokens if applied else 0, applied)
            t_note = timer.start()
            self.stream.note_trained(batch)
            timer.stop('data_fetch', t_note)
            self._applied_unaccounted = False
            self._tokens += tokens.actual_tokens
            self._status = 'ready'
            self._emit('accounted')
            if applied and not self._defer_step_log:
                self.flush_step_log()
            if self._cancel.is_set() or self._drain.is_set():
                if applied:
                    self.flush_step_log()
                self._stop()
            return StepResult(self._status, tokens.batch_id, tokens.actual_tokens, applied)

    def eval_validation(
        self,
        val_bin_path,
        *,
        seq_len: int = 4096,
        max_windows: int = 32,
        window_offset: int = 0,
    ) -> dict:
        """Forward-only hold-out validation gate on the live model (P1-5)."""
        import math
        import numpy as np
        import torch
        from pathlib import Path
        from mesh.data.canon_schedule import PRODUCTION_EOS

        with self._safe_point():
            arr = np.memmap(Path(val_bin_path), dtype='<u4', mode='r')
            wlen = int(seq_len) + 1
            total_w = int(arr.size) // wlen
            F.require(total_w > 0, 'empty validation artifact', D.REFUSED_DIGEST)
            arr2d = arr[: total_w * wlen].reshape(total_w, wlen)
            start = int(window_offset) % total_w
            count = min(int(max_windows), total_w)
            losses: list[float] = []
            t0 = time.monotonic()
            model = self.bindings.model
            was_training = bool(getattr(model, 'training', True))
            if hasattr(model, 'eval'):
                model.eval()
            try:
                with torch.no_grad():
                    for i in range(count):
                        w = np.asarray(arr2d[(start + i) % total_w], dtype=np.uint32)
                        w_in = w[:-1]
                        w_tg = w[1:]
                        valid_np = (w_in != PRODUCTION_EOS)
                        valid_toks = max(1, int(valid_np.sum()))
                        eos_pos = np.flatnonzero(w_in == PRODUCTION_EOS)
                        doc_starts = [0]
                        for ep in eos_pos:
                            nxt = int(ep) + 1
                            if nxt < int(seq_len):
                                doc_starts.append(nxt)
                        inp = torch.as_tensor(w_in.astype(np.int64), dtype=torch.long, device=self.bindings.device).unsqueeze(0)
                        tgt = torch.as_tensor(w_tg.astype(np.int64), dtype=torch.long, device=self.bindings.device).unsqueeze(0)
                        msk = torch.as_tensor(valid_np, dtype=torch.bool, device=self.bindings.device).unsqueeze(0)
                        if self.bindings.eval_loss_sum is not None:
                            loss_sum = self.bindings.eval_loss_sum(inp, tgt, msk, (tuple(doc_starts),), self._steps)
                        else:
                            loss_sum = self.bindings.loss_sum(inp, tgt, msk, self._steps)
                        F.require(isinstance(loss_sum, torch.Tensor) and bool(torch.isfinite(loss_sum)),
                                  'non-finite hold-out validation loss', D.REFUSED_STATE)
                        losses.append(float(loss_sum.item()) / float(valid_toks))
            finally:
                if was_training and hasattr(model, 'train'):
                    model.train()
                if str(self.bindings.device).startswith('cuda') and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elapsed = max(1e-6, time.monotonic() - t0)
            arr_l = np.asarray(losses, dtype=np.float64)
            mean_loss = float(arr_l.mean())
            std_loss = float(arr_l.std(ddof=1)) if arr_l.size > 1 else 0.0
            ci95 = 1.96 * std_loss / math.sqrt(max(1, int(arr_l.size)))
            return {
                'step': int(self._steps),
                'n_windows': int(arr_l.size),
                'total_windows_in_set': int(total_w),
                'mean_loss': round(mean_loss, 6),
                'std_loss': round(std_loss, 6),
                'ci95_half_width': round(ci95, 6),
                'elapsed_s': round(elapsed, 3),
                'eval_tok_s': round((int(arr_l.size) * int(seq_len)) / elapsed, 1),
            }

    def retry_completions(self):
        from mesh.data.fleet_stream import _RETRYABLE

        with self._safe_point():
            F.require(not self._cancel.is_set(), 'cancelled backend cannot complete work')
            try:
                return self.stream.retry_completions()
            except DynError as exc:
                if exc.status not in _RETRYABLE:
                    raise
                # Retry the existing journal body; no learner mutation.
                return []

    @property
    def window(self):
        return self.bindings.state_objects.get('gradient_window')

    def require_optimizer_boundary(self):
        F.require(self.window is None or self.window.microsteps == 0,
                  'operation requires a committed optimizer boundary', D.REFUSED_STATE)

    def _usable(self, *, allow_cancelled=False):
        stopped_cancel = allow_cancelled and self._stop_done
        F.require(not self._tainted and (not self._cancel.is_set() or stopped_cancel)
                  and (self._status in ('ready', 'drained') or
                       (stopped_cancel and self._status == 'cancelled')),
                  'capture requires an untainted learner safe point', D.REFUSED_STATE)

    def capture(self, **kwargs):
        with self._safe_point():
            self.require_optimizer_boundary()
            self._usable(allow_cancelled=True)
            return self.bindings.numerics.capture(**kwargs)

    def capture_state(self, **kwargs):
        with self._safe_point():
            self.require_optimizer_boundary()
            self._usable(allow_cancelled=True)
            F.require(self._stop_done and self._status == 'drained',
                      'owner capture requires a completed drain', D.REFUSED_STATE)
            return self.bindings.numerics.capture_state(**kwargs)

    def capture_logical(self, **kwargs):
        with self._safe_point():
            self.require_optimizer_boundary()
            self._usable(allow_cancelled=True)
            return self.bindings.numerics.capture_logical(**kwargs)

    def install_synced(self, prepared, **kwargs):
        with self._safe_point():
            self.require_optimizer_boundary()
            self._usable()
            self._install_permission()
            if self._cancel.is_set() or self._drain.is_set():
                self._stop()
                F.require(False, 'install interrupted by stop', D.REFUSED_STATE)
            self._usable()  # cancellation may arrive while permission is read
            try:
                checksum = self.bindings.numerics.install_synced(prepared, **kwargs)
                if self.bindings.refresh_synced is None:
                    self.bindings.refresh_execution()
                else:
                    self.bindings.refresh_synced(kwargs['runtime_index'], kwargs['expert_id'])
            except BaseException:
                self._tainted = True
                raise
            return checksum

    def _install_permission(self):
        try:
            self.permission()
        except BaseException:
            if self._cancel.is_set() or self._drain.is_set():
                self._stop()
            raise

    def install_state(self, state, **kwargs):
        with self._safe_point():
            self.require_optimizer_boundary()
            self._usable()
            self._install_permission()
            if self._cancel.is_set() or self._drain.is_set():
                self._stop()
                F.require(False, 'install interrupted by stop', D.REFUSED_STATE)
            try:
                digest = self.bindings.numerics.install_state(state, **kwargs)
                self.bindings.refresh_execution()
            except BaseException:
                self._tainted = True
                raise
            return digest

    def _model_state(self):
        current = self.bindings.model.state_dict()
        F.require(set(current) == set(self.specs), 'model tensor inventory differs')
        return {name: capture_tensor(tensor, source_spec=self.specs[name], expected_spec=self.specs[name])
                for name, tensor in current.items()}

    def _model_state_layout_only(self):
        current = self.bindings.model.state_dict()
        F.require(set(current) == set(self.specs), 'model tensor inventory differs')
        for name, value in current.items():
            spec = self.specs[name]
            F.require((str(value.dtype).removeprefix('torch.'), tuple(value.shape)) ==
                      (spec.dtype, spec.shape) and value.is_contiguous(), 'resident model layout differs')

    def checkpoint_to(self, directory, *, put_chunk=None, write_manifest=True, chunk_linker=None):
        """Bounded-copy exact checkpoint for full replicas; returns an unsigned root."""
        from .checkpoint import save
        from pathlib import Path
        with self._safe_point():
            self._usable(allow_cancelled=True)
            self._model_state_layout_only()
            bundle = save(self.bindings, context=self.context, directory=directory,
                          steps=self._steps, tokens=self._tokens, elapsed_ns=self.progress().elapsed_ns,
                          put_chunk=put_chunk, write_manifest=write_manifest,
                          **({} if chunk_linker is None else dict(chunk_linker=chunk_linker)))
            if write_manifest and hasattr(self.stream, 'save_cursor'):
                self.stream.save_cursor(Path(directory) / 'canon_cursor.json')
            return bundle

    def capture_checkpoint_snapshot(self, *, max_bytes=None):
        """Capture a copy-only bounded CPU snapshot under the safe point, or None if > budget."""
        from .checkpoint import capture_bounded_snapshot
        with self._safe_point():
            self._usable(allow_cancelled=True)
            self._model_state_layout_only()
            return capture_bounded_snapshot(
                self.bindings,
                context=self.context,
                steps=self._steps,
                tokens=self._tokens,
                elapsed_ns=self.progress().elapsed_ns,
                max_bytes=max_bytes,
            )

    def checkpoint(self):
        """Return immutable canonical bytes at a safe point; caller persists them."""
        with self._safe_point():
            self._usable(allow_cancelled=True)
            state = {name: snapshot_tree(obj.state_dict()) for name, obj in self.bindings.state_objects.items()}
            F.require(state['model'] == self._model_state(), 'model checkpoint raw bytes differ')
            import torch

            rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
            if self.bindings.device.startswith('cuda'):
                rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(self.bindings.device))
            return F.pack(dict(context=context_as_dict(self.context), state=state, rng=rng,
                               steps=self._steps, tokens=self._tokens, elapsed_ns=self.progress().elapsed_ns))

    def _restore(self, raw, authority):
        from .checkpoint import CheckpointBundle, restore, preflight_rng
        if type(raw) is CheckpointBundle:
            restore(self, raw, authority)
            self._started_ns = time.monotonic_ns()
            return
        F.require(type(raw) is bytes and ids.sha256(raw) == authority.digest,
                  'checkpoint differs from authoritative digest', D.REFUSED_DIGEST)
        row = F.unpack(raw)
        F.require(type(row) is dict and set(row) == {'context', 'state', 'rng', 'steps', 'tokens', 'elapsed_ns'},
                  'checkpoint inventory differs')
        F.require(context_record(row['context']) == asdict(self.context), 'checkpoint lineage/shape/recipe differs', D.WRONG_RUN)
        F.require(type(row['state']) is dict and set(row['state']) == set(self.bindings.state_objects),
                  'checkpoint learner state inventory differs')
        F.require(all(type(row[n]) is int and row[n] >= 0 for n in ('steps', 'tokens', 'elapsed_ns')),
                  'checkpoint counters differ')
        F.require(set(row['state']['model']) == set(self.specs), 'checkpoint model inventory differs')
        for name, tensor in row['state']['model'].items():
            spec = self.specs[name]
            F.require(type(tensor) is F.TensorBytes and (tensor.dtype, tensor.shape) == (spec.dtype, spec.shape),
                      'checkpoint model dtype/shape differs')
        expected_rng = {'cpu', 'cuda'} if self.bindings.device.startswith('cuda') else {'cpu'}
        F.require(type(row['rng']) is dict and set(row['rng']) == expected_rng, 'checkpoint RNG inventory differs')
        preflight_rng(row['rng'], self.bindings.device)
        # Validate resident model layout before *any* state mutation.
        self._model_state()
        self._restore_started = True
        for name in self.bindings.restore_order:
            obj = self.bindings.state_objects[name]
            obj.load_state_dict(materialize_tree(row['state'][name]))
            F.require(F.pack(snapshot_tree(obj.state_dict())) == F.pack(row['state'][name]),
                      'checkpoint state readback differs: ' + name, D.REFUSED_DIGEST)
        # Later loaders can alias parameters/banks restored by earlier ones.
        # Recheck the entire final state after every loader has finished.
        for name, obj in self.bindings.state_objects.items():
            F.require(F.pack(snapshot_tree(obj.state_dict())) == F.pack(row['state'][name]),
                      'final checkpoint readback differs: ' + name, D.REFUSED_DIGEST)
        import torch

        torch.set_rng_state(materialize_tree(row['rng']['cpu']))
        F.require(snapshot_tree(torch.get_rng_state()) == row['rng']['cpu'], 'CPU RNG readback differs', D.REFUSED_DIGEST)
        if 'cuda' in row['rng']:
            torch.cuda.set_rng_state(materialize_tree(row['rng']['cuda']), self.bindings.device)
            F.require(snapshot_tree(torch.cuda.get_rng_state(self.bindings.device)) == row['rng']['cuda'],
                      'CUDA RNG readback differs', D.REFUSED_DIGEST)
        self._steps, self._tokens, self._elapsed_ns = row['steps'], row['tokens'], row['elapsed_ns']
        self._started_ns = time.monotonic_ns()
