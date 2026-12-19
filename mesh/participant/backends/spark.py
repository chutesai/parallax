"""Lazy Spark participant attachment; protocol and authority stay with main."""
from contextlib import contextmanager
from dataclasses import dataclass
import sys

from mesh.node_supervisor.status_codes import ConfigError


def hardware_argv(class_id, shape, role='learner', *, rank=1, optimized_recipe=False,
                  ordered_reductions=False, trunk_authority=None,
                  accum_rows=1, microbatch_rows=None):
    """Publish a packaged command without importing a framework or probing CUDA."""
    if type(optimized_recipe) is not bool:
        raise ConfigError('boolean optimized_recipe required')
    if type(ordered_reductions) is not bool:
        raise ConfigError('boolean ordered_reductions required')
    if ordered_reductions and not optimized_recipe:
        raise ConfigError('ordered_reductions requires optimized_recipe=True')
    if trunk_authority is not None and trunk_authority != 'legacy_home':
        raise ConfigError('unsupported trunk_authority')
    if type(accum_rows) is not int or accum_rows < 1:
        raise ConfigError('positive integer accum_rows required')
    if microbatch_rows is not None and (type(microbatch_rows) is not int or microbatch_rows < 1):
        raise ConfigError('positive integer microbatch_rows required')
    valid_shapes = (
        (
            'fine3_f7168_k10',
            'fine3_p20_e80_k4_f7168',
            'fine3_p16_e80_k4_f7680',
            'fine3_p14_e96_k4_f7168',
            'fine3_p12_e64_k6_f14080',
            'fine3_p12_e80_k8_f11008_nosh',
            'fine3_p20_e96_k10_f7168',
            'fine3_p16_e112_k10_f7168',
            'fine3_p2_e8_k2_f1024',
            'fine3_p2_e8_k2_d128_cpu',
        )
        if optimized_recipe
        else ('fine3_f7168_k10',)
    )
    if (class_id != 'spark-gb10-128' or shape not in valid_shapes
            or role != 'learner' or type(rank) is not int or rank != 1):
        raise ConfigError('unsupported Spark class/shape/role/rank')
    argv = [sys.executable, '-m', 'mesh.participant.backends.spark_native',
            '--class-id', class_id, '--shape', shape, '--role', role]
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


def read_native_report() -> dict:
    """Device-import-free UMA hardware report for spark-gb10-128 (Linux /proc/meminfo or POSIX sysconf)."""
    import os
    from pathlib import Path
    meminfo = Path('/proc/meminfo')
    if meminfo.is_file():
        values = {}
        for line in meminfo.read_text(encoding='utf-8').splitlines():
            if ':' not in line:
                continue
            key, rest = line.split(':', 1)
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
        total = values['MemTotal']
        available = min(total, values['MemAvailable'])
        source = 'linux-proc-meminfo'
    else:
        total = int(os.sysconf('SC_PHYS_PAGES')) * int(os.sysconf('SC_PAGE_SIZE'))
        available = total // 2
        source = 'posix-sysconf'
    return {
        'source': source,
        'capacity_class': 'spark-gb10-128',
        'backend': 'cuda',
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


@dataclass(frozen=True)
class FoldHooks:
    """Trusted owner mount, never supplied by a network record.

    authorize(cohort) checks the accepted owner cut/work/signatures/receipts.
    readback(result) verifies the actual main state and raises on mismatch.
    Neither this hook nor a numerical result confers publication authority.
    """
    bridge: object
    authorize: object
    readback: object


def _require_restore_scope(bootstrap, context):
    if bootstrap is None:return
    from mesh.runtime.fleet_formats.tensors import require
    from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
    from mesh.control import schema as S
    require(type(bootstrap) is NativeBootstrap and bootstrap._active and
        bootstrap._owner_operation is None and all(getattr(context, k) == v
        for k, v in S.binding_of(bootstrap.inputs.run_object).items()),
        'native restore scope differs from the actual Spark context')


class SparkAttachment:
    def __init__(self, backend, *, fold_hooks=None, owner_state=None, bootstrap=None):
        from mesh.runtime.fleet_formats.tensors import require
        if fold_hooks is not None:
            require(type(fold_hooks) is FoldHooks and
                    fold_hooks.bridge is backend.bindings.numerics.bridge and
                    callable(fold_hooks.authorize) and callable(fold_hooks.readback),
                    'fold hooks must bind the resident main bridge')
        if owner_state is not None:
            from mesh.runtime.fleet_native_owner import SparkBlockOwner
            require(type(owner_state) is SparkBlockOwner and
                    owner_state.coordinator is backend.bindings.numerics.bridge.coordinator and
                    owner_state.bridge is backend.bindings.numerics.bridge,
                    'full owner state must bind the resident main coordinator')
        _require_restore_scope(bootstrap, backend.context)
        self.backend, self.fold_hooks, self.owner_state = backend, fold_hooks, owner_state
        self.bootstrap = bootstrap

    def capture_block(self, block, *, head_bytes):
        return self._block('capture_block', block, head_bytes=head_bytes)

    def capture_block_digests(self, block, *, head_bytes):
        return self._block('capture_block_digests', block, head_bytes=head_bytes)

    def capture_initial_block(self, block):
        return self._block('capture_initial_block', block)

    def capture_initial_block_digests(self, block):
        return self._block('capture_initial_block_digests', block)

    def mount_owner_state(self, state):
        from mesh.runtime.fleet_native_owner import SparkBlockOwner
        from mesh.runtime.fleet_formats.tensors import require
        b = self.backend
        with b._safe_point():
            b._usable()
            b.require_optimizer_boundary()
            require(self.owner_state is None and type(state) is SparkBlockOwner and
                    state.coordinator is b.bindings.numerics.bridge.coordinator and
                    state.bridge is b.bindings.numerics.bridge,
                    'full owner state must bind the restored resident main coordinator')
            self.owner_state = state

    def install_block(self, state, **kwargs):
        return self._block('install_block', state, **kwargs)

    def stop_after_handoff(self, block, **kwargs):
        return self._block('stop_after_handoff', block, **kwargs)

    def _block(self, method, *args, **kwargs):
        with self.owner_safe_point() as invoke:
            return invoke(method, *args, **kwargs)

    @contextmanager
    def owner_safe_point(self):
        """Hold the real backend lock across a host's complete owner operation.

        The supplied dispatcher repeats every ordinary block predicate. It
        may only be used by this thread while the original lock is held;
        calling the public block methods would acquire that lock twice.
        """
        import threading
        from mesh.runtime.fleet_formats.tensors import require
        from mesh.wire.status import DynStatus as D
        b = self.backend
        with b._safe_point():
            thread, active = threading.get_ident(), True
            def invoke(method, *args, **kwargs):
                require(active and threading.get_ident() == thread,
                        'owner dispatcher requires its original held safe point', D.REFUSED_STATE)
                require(method in ('capture_block', 'capture_block_digests', 'capture_initial_block',
                                   'capture_initial_block_digests', 'install_block', 'stop_after_handoff'),
                        'unsupported owner safe-point operation', D.REFUSED_BINDING)
                b._usable()
                b.require_optimizer_boundary()
                require(self.owner_state is not None, 'complete native owner state unavailable', D.RETRY_UNAVAILABLE)
                b.permission()
                require(not b._cancel.is_set() and not b._drain.is_set(), 'owner operation stopped', D.REFUSED_STATE)
                try:
                    result = getattr(self.owner_state, method)(*args, **kwargs)
                    if method == 'install_block':
                        b.bindings.refresh_execution()
                    return result
                except BaseException:
                    if method == 'install_block':
                        b._tainted = True
                    raise
            try:
                yield invoke
            finally:
                active = False

    def batch(self, batch):
        """Pure CORPUS-S1 conversion; only step can acknowledge trained work."""
        from mesh.runtime.fleet_formats import convert_token_batch
        return convert_token_batch(batch, expected_identity=self.backend.identity)

    def step(self):
        self._training_scope()
        return self.backend.step()

    def _training_scope(self):
        from mesh.runtime.fleet_formats.tensors import require
        require(self.bootstrap is None or (not self.bootstrap._active and
            self.bootstrap._owner_operation is None), 'owner restore/transfer cannot authorize training or fold')

    def capture(self, **kwargs):
        return self.backend.capture(**kwargs)

    def capture_state(self, **kwargs):
        return self.backend.capture_state(**kwargs)

    def capture_logical(self, **kwargs):
        return self.backend.capture_logical(**kwargs)

    def install_state(self, state, **kwargs):
        return self.backend.install_state(state, **kwargs)

    def install_synced(self, prepared, **kwargs):
        return self.backend.install_synced(prepared, **kwargs)

    def fold(self, **cohort):
        """Call main's asynchronous fold at the learner safe point, with no fallback."""
        self._training_scope()
        from mesh.runtime.fleet_formats.tensors import require
        from mesh.wire.status import DynStatus as D
        b, hooks = self.backend, self.fold_hooks
        with b._safe_point():
            b._usable()
            b.require_optimizer_boundary()
            if self.bootstrap is not None:
                return self._prepare_native_fold(cohort)
            require(hooks is not None, 'authenticated owner fold mount unavailable', D.RETRY_UNAVAILABLE)
            b.permission()
            hooks.authorize(cohort)
            # A control callback may have requested stop while checking authority.
            require(not b._cancel.is_set() and not b._drain.is_set(), 'fold interrupted by stop', D.REFUSED_STATE)
            try:
                result = hooks.bridge.commit_evidence_cohort(**cohort)
                hooks.readback(result)
                b.bindings.refresh_execution()
                return result
            except BaseException:
                b._tainted = True
                raise

    def _prepare_native_fold(self, cohort):
        """Prepare on independent main objects; only accepted E/I may install.

        This production source branch intentionally cannot use the legacy
        in-place FoldHooks path. It returns prospective complete state and the
        original MEXP artifact, preserving every live master and warm ledger.
        """
        import torch
        from mesh.runtime.join_control_pack import require
        from mesh.runtime.fleet_native_round import RankOwnerRound
        from mesh.runtime.fleet_native_spark_fold import prepare
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.runtime.fleet_native_window import validate_class
        from mesh.wire.status import DynStatus as D
        b, owner = self.backend, self.owner_state
        require(owner is not None and self.fold_hooks is None and self.bootstrap.snapshot is not None,
            D.RETRY_UNAVAILABLE, 'complete original native Spark owner required')
        require(owner.fold_policy is not None and
            owner.fold_policy['execution_recipe_id'] == b.context.execution_recipe_id, D.REFUSED_POLICY,
            'independently accepted Spark owner round recipe required')
        assignment = BlockAssignment.from_bytes(self.bootstrap.snapshot['assignment'])
        source_budget = cohort.pop('source_budget', None)
        round_ = RankOwnerRound(self.bootstrap, owner, assignment, source_budget=source_budget)
        def boundary():
            b.permission()
            require(self.owner_state is owner and not b._cancel.is_set() and not b._drain.is_set(),
                D.REFUSED_STATE, 'native prospective fold interrupted')
            round_.check()
        boundary()
        row = self.bootstrap.fleet.client.request('NativeClass', {}, deadline=round_.end)
        validate_class(row, client=self.bootstrap.fleet.client, run=self.bootstrap.inputs.run_object)
        require(row['execution_recipe_id'] == b.context.execution_recipe_id, D.REFUSED_POLICY)
        device = owner.coordinator.runtimes[0].state.device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] \
            if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            if 'block_evidence' in cohort:
                from mesh.control import schema as S
                require(S.RUN_OBJECTS.encode(owner.run) == S.RUN_OBJECTS.encode(self.bootstrap.inputs.run_object),
                    D.REFUSED_POLICY,'whole owner fold differs from its original signed run')
                from mesh.runtime.fleet_native_block_fold import prepare_spark
                result = prepare_spark(owner, round_.state, assignment, **cohort, boundary=boundary, deadline=round_.end)
            else:
                result = prepare(owner, round_.state, assignment, **cohort, boundary=boundary, deadline=round_.end)
        boundary()
        return result

    def checkpoint(self):
        return self.backend.checkpoint()

    def checkpoint_to(self, directory):
        return self.backend.checkpoint_to(directory)

    def drain(self, fence_id):
        return self.backend.drain(fence_id)

    def cancel(self, fence_id):
        return self.backend.cancel(fence_id)

    def poll_stop(self):
        return self.backend.poll_stop()

    def progress(self):
        return self.backend.progress()

    def health(self):
        return self.backend.health()

    def retry_completions(self):
        return self.backend.retry_completions()

    def discard(self):
        """Consume a failed attachment, without fabricating a stop receipt."""
        with self.backend._safe_point():
            self.backend._tainted = True
            self.backend.bindings.discard()


def attach(*, bindings, checkpoint, authority, stream, identity, permission,
           fold_hooks=None, owner_state=None, progress_callback=None, health_callback=None, bootstrap=None):
    """Install independently authorized committed state before the first step.

    backendmount supplies main model/optimizer/schedule objects, authenticated
    per-expert identities, the existing FleetStream and supervisor duplex.
    CPU/sim are explicit component profiles; CUDA requires the full native graph.
    No checkpoint authority is derived from the incoming checkpoint here.
    """
    from .spark_native.backend import SparkBackend, LearnerBindings
    from mesh.runtime.fleet_formats.tensors import require
    # The participant copy predates the reviewed Flex/head and det-off recipe.
    # Keep its CPU component ABI loadable, but production must use the current
    # installed backend, including its execution-recipe checkpoint binding.
    from mesh.backends.spark_gb10.backend import (
        SparkBackend as CurrentBackend, LearnerBindings as CurrentBindings,
        CheckpointAuthority as CurrentAuthority)
    current = type(bindings) is CurrentBindings
    require(current or type(bindings) is LearnerBindings, 'unsupported Spark bindings')
    if current:
        require(type(authority) is CurrentAuthority, 'current Spark authority required')
        SparkBackend = CurrentBackend
    require(bool(getattr(bindings, 'optimized_recipe', False)) == bool(getattr(authority.context, 'optimized_recipe', False)),
            'bindings optimized_recipe differs from authority context')
    require(bool(getattr(bindings, 'ordered_reductions', False)) == bool(getattr(authority.context, 'ordered_reductions', False)),
            'bindings ordered_reductions differs from authority context')
    if fold_hooks is not None:
        require(type(fold_hooks) is FoldHooks and
                fold_hooks.bridge is bindings.numerics.bridge and
                callable(fold_hooks.authorize) and callable(fold_hooks.readback),
                'fold hooks must bind the resident main bridge')
    if owner_state is not None:
        from mesh.runtime.fleet_native_owner import SparkBlockOwner
        require(type(owner_state) is SparkBlockOwner and
                owner_state.coordinator is bindings.numerics.bridge.coordinator and
                owner_state.bridge is bindings.numerics.bridge,
                'full owner state must bind the resident main coordinator')
    if authority.context.execution_profile == 'cuda':
        require(current, 'production requires the current Spark execution recipe')
        from mesh.backends.spark_gb10.tuned import Fine3Model, validate_config
        from mesh.backends.spark_gb10.recipes import require_binding
        require(type(bindings.model) is Fine3Model, 'CUDA attachment requires packaged full graph')
        opt = bool(getattr(authority.context, 'optimized_recipe', False))
        if opt:
            from .spark_native.optimized_recipe import match_approved_shape
            require(match_approved_shape(bindings.model.config) == authority.context.shape_id,
                    'attached model shape differs from authority shape_id')
        else:
            validate_config(bindings.model.config)
        require_binding(bindings, authority.context)
    _require_restore_scope(bootstrap, authority.context)
    backend = SparkBackend.from_checkpoint(bindings, checkpoint, authority=authority,
        stream=stream, identity=identity, permission=permission,
        progress_callback=progress_callback, health_callback=health_callback)
    return SparkAttachment(backend, fold_hooks=fold_hooks, owner_state=owner_state, bootstrap=bootstrap)
