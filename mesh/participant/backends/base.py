"""Packaged commands and LT execution adapters; no implicit authority."""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from mesh.node_supervisor.seams import BackendLaunch, validate_target_policy
from mesh.node_supervisor.status_codes import ConfigError


@dataclass(frozen=True)
class LTTraining:
    """Original authenticated productive packet/cut/budget, never input-token telemetry."""
    raw: bytes
    reads: object
    now_ms: int
    deadline: float


@dataclass(frozen=True)
class LTTrainingDispatch:
    """Local productive-source adapter and its original operation budget.

    prepare(*,before_tokens,deadline)->bytes identifies the original work;
    observe(identity,result,*,before_tokens,after_tokens,deadline)->LTTraining
    captures/signs the actual result AFTER numerical execution. Neither port
    may infer productive work from G's input-token completion counters.
    """
    source: object
    deadline: float


class _NativeLocks:
    """LT holds both the participant execution lock and the resident backend lock.

    Every positive caller first takes NativeExecution's operation lock. Capture
    callbacks read the already locked backend; Spark's lock is not reentrant.
    """
    def __init__(self, execution, native):
        self.execution, self.native = execution, native

    def acquire(self, *, blocking=False):
        if not self.execution.acquire(blocking=blocking):
            return False
        try:
            if self.native.acquire(blocking=blocking):
                return True
        except BaseException:
            self.execution.release()
            raise
        self.execution.release()
        return False

    def release(self):
        self.native.release()
        self.execution.release()


class NativeLT:
    """Concrete LT caller for the two packaged CPU/byte backend interfaces.

    Trusted local source/codec ports are mandatory and never read from a work
    packet. There is no native numeric qualification on this cut. Neither a
    screened result nor an LT receipt grants publication/install authority.
    """
    def __init__(self, backend, *, lock, policy, journal, grants, capture_training,
                 participant_id, incarnation, screen, accepted_cut, authenticate_work,
                 qualify_execution, current_identity, authenticate_original, worker=None):
        from mesh.participant.backends.spark import SparkAttachment
        from mesh.participant.backends.mlx import MLXParticipant
        from mesh.runtime.fleet_lt import LTBackend, LTSession, require
        from mesh.runtime.fleet_verify import VerificationPolicy, VerificationJournal
        from mesh.runtime.fleet_screen import FleetScreen
        from mesh.runtime.verify.worker import IsolatedCpuWorker
        from mesh.wire.status import DynStatus as D
        require(type(backend) in (SparkAttachment, MLXParticipant)
                and type(policy) is VerificationPolicy and type(journal) is VerificationJournal,
                D.REFUSED_BINDING)
        require(type(worker) is IsolatedCpuWorker, D.RETRY_UNAVAILABLE,
                'qualified packaged isolated recompute factory unavailable')
        require(policy.run['execution_profile'] in ('cpu', 'sim'), D.RETRY_UNAVAILABLE,
                'native isolated codec/kernel qualification needs seal')
        require(type(screen) is FleetScreen and _run_bytes(screen.ro) == policy.run_bytes
                and callable(capture_training) and all(callable(getattr(accepted_cut, k, None))
                    for k in ('authenticate_result', 'recheck')), D.RETRY_UNAVAILABLE)
        require(all(callable(x) for x in (authenticate_work, qualify_execution, current_identity,
                authenticate_original, getattr(grants, 'issue_verification', None),
                getattr(grants, 'complete_verification', None))), D.RETRY_UNAVAILABLE)
        spark = type(backend) is SparkAttachment
        native = backend.backend if spark else backend
        binding = policy.run
        from mesh.control import schema as S
        if spark:
            require(native.context.execution_profile in ('cpu', 'sim') and all(
                getattr(native.context, k) == v for k, v in S.binding_of(binding).items()), D.WRONG_RUN)
        else:
            require(native.execution_profile in ('cpu', 'sim') and all(all(getattr(identity, k) == v
                for k, v in S.binding_of(binding).items()) for identity in native.export.identities.values()), D.WRONG_RUN)
        self._closed = threading.Event()
        # Serialize all positive calls; cancellation deliberately bypasses it.
        self.operations = threading.RLock()
        self.screen, self.accepted_cut = screen, accepted_cut
        adapter = LTBackend('spark' if spark else 'mlx',
            'spark-gb10-128' if spark else 'm5max-128', worker,
            _NativeLocks(lock, native._lock), capture_training, lambda: backend.progress().tokens,
            participant_id, incarnation)
        self.session = LTSession(policy, adapter, grants, journal=journal,
            authenticate_work=authenticate_work, qualify_execution=qualify_execution,
            current_identity=current_identity, authenticate_original=authenticate_original)
        self.training_key = _training_key(policy, participant_id, incarnation)

    @contextmanager
    def operation(self):
        from mesh.runtime.join_control_pack import require
        from mesh.wire.status import DynStatus as D
        with self.operations:
            require(not self._closed.is_set(), D.REVOKED)
            yield
            require(not self._closed.is_set(), D.REVOKED)

    def verify(self, task):
        with self.operation():
            return self.session.execute(task, screen=self.screen, accepted_cut=self.accepted_cut)

    def record_training(self, observation, *, asynchronous, before_tokens, after_tokens):
        from mesh.runtime.join_control_pack import require
        from mesh.wire.status import DynStatus as D
        require(type(observation) is LTTraining, D.MISSING_FIELD)
        with self.operation():
            return self.session.record_training(observation.raw, asynchronous=asynchronous,
                reads=observation.reads, now_ms=observation.now_ms, before_tokens=before_tokens,
                after_tokens=after_tokens, deadline=observation.deadline)

    def begin_training(self, identity, *, before_tokens, deadline):
        from mesh.runtime.fleet_verify import _deadline
        from mesh.runtime.join_control_pack import require
        from mesh.wire import cbor
        from mesh.wire.status import DynStatus as D
        _deadline(deadline)
        require(type(identity) is bytes and 0 < len(identity) <= self.session.policy.run['limits']['max_request_bytes'],
                D.REFUSED_LIMIT)
        row = dict(identity=identity, before=before_tokens, deadline=cbor.f64be(float(deadline)), stage='STARTED')
        with self.operation(), self.session.journal.locked(deadline=deadline), self.session._write_lock():
            ledger = self.session._load()
            self.session._healthy(ledger)
            b = self.session.backend
            require(not self.session._denied(ledger, b.participant_id, b.incarnation)
                    and self.session.dispatch.current(b.participant_id, b.incarnation) is True, D.REVOKED)
            require(ledger['total'] == before_tokens, D.REFUSED_PREDECESSOR,
                    'restored nonzero progress requires authoritative LT reconciliation')
            prior = self.session.journal.get(self.training_key)
            operation_key = self._training_operation_key(identity)
            original = self.session.journal.get(operation_key)
            if original is not None:
                require(original['identity'] == identity, D.PAYLOAD_FORK)
                require(original['stage'] != 'RECORDED', D.REFUSED_REPLAY,
                        'productive operation already executed; never repeat a step')
                require(original['stage'] == 'WAITING' and original == prior, D.UNKNOWN_COMMIT,
                        'retain original numerical operation; reconcile before retry')
                require(original['before'] == before_tokens and original['deadline'] == row['deadline'],
                        D.PAYLOAD_FORK, 'waiting work must retain its identity, counters and original deadline')
            if prior is not None:
                require(self.session.journal.get(self._training_operation_key(prior['identity'])) == prior,
                        D.UNKNOWN_COMMIT, 'incomplete original-operation history; reconcile before dispatch')
                require(prior['stage'] == 'RECORDED' or (prior['stage'] == 'WAITING' and original == prior), D.UNKNOWN_COMMIT,
                        'retain original numerical operation; authoritative reconciliation required')
                require(prior['after'] == before_tokens, D.REFUSED_PREDECESSOR)
            # Retain EVERY original identity, not just the latest safe point.
            # Both rows share the bounded fsynced journal. A partial write is
            # ambiguous and blocks before any numerical call; never delete it.
            self.session.journal.put(self.training_key, row)
            self.session.journal.put(operation_key, row)
        return row

    def _training_operation_key(self, identity):
        from mesh.wire import cbor, ids
        return cbor.encode(dict(kind='LT-native-operation-v1', ledger=self.training_key,
                                identity_digest=ids.sha256(identity)))

    def finish_training(self, original, *, after_tokens, deadline, retryable=False):
        from mesh.runtime.join_control_pack import require
        from mesh.wire.status import DynStatus as D
        with self.operation(), self.session.journal.locked(deadline=deadline), self.session._write_lock():
            require(self.session.journal.get(self.training_key) == original, D.PAYLOAD_FORK)
            key = self._training_operation_key(original['identity'])
            require(self.session.journal.get(key) == original, D.PAYLOAD_FORK)
            require(type(retryable) is bool and (not retryable or after_tokens == original['before']), D.REFUSED_STATE)
            completed = dict(original, stage='WAITING' if retryable else 'RECORDED', after=after_tokens)
            self.session.journal.put(key, completed)
            self.session.journal.put(self.training_key, completed)

    def install_preflight(self, task, result, acceptance, **kwargs):
        with self.operation():
            return self.session.install_preflight(task, result, acceptance,
                screen=self.screen, accepted_cut=self.accepted_cut, **kwargs)

    def eject(self, raw, *, deadline, members, authenticate_ejection, immutable_store, decisions):
        from mesh.runtime.fleet_verify import EjectionBridge
        from mesh.control import schema as S
        from mesh.runtime.join_control_pack import require
        from mesh.wire.status import DynStatus as D
        require(S.binding_of(members.binding) == S.binding_of(self.session.policy.run), D.WRONG_RUN)
        # EjectionBridge verifies evidence/readback and every T03/G destination
        # acknowledgement. A local stop is never a completed-denial receipt.
        bridge = EjectionBridge(members, authenticate_ejection=authenticate_ejection,
            immutable_store=immutable_store, decisions=decisions,
            stop_work=self.session.ejection_stop(deadline=deadline))
        return bridge.apply(raw, deadline=deadline)

    def cancel_subject(self, pid, inc, *, deadline):
        return self.session.cancel_subject(pid, inc, deadline=deadline)

    def close(self):
        self._closed.set()
        # EOF/upgrade retires this worker generation, not the participant's
        # membership. Only authenticated revocation writes subject tombstones.
        # RESULT/COMPLETED rows remain replayable by a replacement generation;
        # RUNNING without readback/output remains UNKNOWN under LT's journal.
        self.session.backend.worker.stop()


def _run_bytes(value):
    from mesh.control import schema as S
    return S.RUN_OBJECTS.encode(value)


def _training_key(policy, participant_id, incarnation):
    from mesh.control import schema as S
    from mesh.wire import cbor
    return cbor.encode(dict(kind='LT-native-training-v1', binding=S.binding_of(policy.run),
                            participant_id=participant_id, incarnation=incarnation))


_SPARK_OPTIMIZED_SHAPES = (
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


def hardware_argv(class_id, shape, role='learner', *, rank=1, optimized_recipe=False,
                  ordered_reductions=False, trunk_authority=None,
                  accum_rows=1, microbatch_rows=None):
    """Planning API: no imports of torch/MLX or device probes; no credentials."""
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
        _SPARK_OPTIMIZED_SHAPES
        if optimized_recipe
        else ('fine3_f7168_k10',)
    )
    if (class_id not in ('spark-gb10-128', 'm5max-128') or shape not in valid_shapes
            or role != 'learner' or type(rank) is not int or rank != 1):
        raise ConfigError('unsupported participant hardware command')
    # Keep the launcher independent of host imports: the MLX host currently
    # reaches mesh.data.__init__, which eagerly imports the torch data loader.
    # These literal packaged module commands are checked against both owners'
    # hardware_argv APIs. They contain no device/profile fallback or authority.
    if class_id == 'spark-gb10-128':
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


def benchmark_capture(policy, class_id, *, binding, progress, residency, microbatch_tokens):
    """Backend callback protocol, authenticated accumulation and actual counters.

    Backends supply bound Progress/ResidencyCapture from real execution. This
    adapter measures nothing and invents neither tokens nor residency. LR owns
    applying the same accumulation to its optimizer schedule.
    """
    from mesh.node_supervisor.benchmark import Progress, ResidencyCapture
    from mesh.node_supervisor.seams import BenchmarkCapture
    from mesh.runtime.capability import accum_for
    from mesh.runtime.join_control_pack import require
    from mesh.wire import ids
    from mesh.wire.status import DynStatus as D
    accumulation = accum_for(policy, class_id)
    require(policy.version == 2 and binding.capacity_class == class_id, D.REFUSED_POLICY)
    binding.validate()
    require(all(getattr(binding, key) == value for key, value in policy.reader.cut.binding.items()),
            D.WRONG_RUN)
    subject = policy.reader.subject
    require((binding.participant_id, binding.incarnation, binding.node_pubkey, binding.backend,
             binding.shape_cid, binding.package_cid, binding.execution_profile) ==
            (subject.participant_id, subject.incarnation, subject.node_pubkey, subject.backend,
             subject.shape_cid, ids.CID_PREFIX + subject.package_digest, policy.execution_profile), D.REFUSED_BINDING)
    require(type(microbatch_tokens) is int
            and microbatch_tokens == policy.classes[class_id].microbatch_tokens, D.REFUSED_POLICY)
    require(callable(progress) and callable(residency), D.RETRY_UNAVAILABLE)
    previous = None
    def sample_progress():
        nonlocal previous
        require(accum_for(policy, class_id) == accumulation, D.REFUSED_POLICY)
        value = progress()
        require(type(value) is Progress and value.binding == binding
                and type(value.tokens) is int and type(value.elapsed_ns) is int
                and value.tokens >= 0 and value.elapsed_ns >= 0, D.REFUSED_BINDING)
        require(previous is None or value.tokens >= previous.tokens
                and value.elapsed_ns >= previous.elapsed_ns, D.REFUSED_PREDECESSOR)
        previous = value
        return value
    def sample_residency():
        require(accum_for(policy, class_id) == accumulation, D.REFUSED_POLICY)
        value = residency()
        require(type(value) is ResidencyCapture and value.binding == binding, D.REFUSED_BINDING)
        return value
    return BenchmarkCapture(binding, sample_progress, sample_residency,
                            microbatch_tokens, accumulation)


def select_backend(policy, result):
    validate_target_policy(policy)
    session = getattr(result, '_participant_session', None)
    accepted = session.keeper.current() if session is not None else None
    if accepted is None:
        raise ConfigError('authenticated boot result required')
    ro = accepted.run_object
    if ro['v'] != policy.version or ro['rank_count'] != policy.rank_count:
        raise ConfigError('backend policy differs from authenticated run')
    if ro.get('execution_profile') in ('cpu', 'sim'):
        return BackendLaunch((sys.executable, '-m', 'scripts.experiment_local_parallax_c_sweep',
                              '--fleet-cpu', '--output-dir', str(result._participant_state_dir)),
                             dict(result.rank_env, PARALLAX_BACKEND='cpu', CUDA_VISIBLE_DEVICES=''))
    if ro.get('execution_profile') != 'production':
        raise ConfigError('unsupported authenticated execution profile')
    cert = getattr(getattr(session, 'join', None), 'certificate', {})
    if (policy.capacity_class not in ro['allowed_capacity_classes']
            or cert.get('capacity_class') != policy.capacity_class
            or any(cert.get(k) != ro[k] or getattr(result, k, None) != ro[k]
                   for k in ('run_genesis_id', 'run_id', 'lineage_id'))
            or any(cert.get(k) != getattr(result, k, None) or k not in cert
                   for k in ('participant_id', 'incarnation'))):
        raise ConfigError('backend differs from authenticated Join subject')
    opt_flag = ro['model'].get('optimized_recipe', False)
    if type(opt_flag) is not bool:
        raise ConfigError('boolean model.optimized_recipe required')
    ord_flag = ro['model'].get('ordered_reductions', False)
    if type(ord_flag) is not bool:
        raise ConfigError('boolean model.ordered_reductions required')
    trunk_auth = ro.get('trunk_authority')
    if trunk_auth is not None and trunk_auth != 'legacy_home':
        raise ConfigError('unsupported trunk_authority in authenticated run policy')
    import os as _os
    if _os.environ.get('MESH_SYNTHETIC_BACKEND', '0').strip().lower() in ('1', 'true', 'yes', 'on'):
        argv = (
            sys.executable, '-m', 'mesh.participant.backends.synthetic',
            '--class-id', policy.capacity_class,
            '--shape', ro['model']['shape_id'],
            '--role', 'learner',
            *(('--trunk-authority', trunk_auth) if trunk_auth is not None else ()),
        )
        return BackendLaunch(argv, dict(result.rank_env))
    read_report = None
    if policy.capacity_class == 'spark-gb10-128' and policy.backend == 'cuda':
        from mesh.participant.backends.spark import read_native_report
        read_report = read_native_report
    elif policy.capacity_class == 'm5max-128' and policy.backend == 'mlx-metal':
        from mesh.participant.backends.mlx import read_native_report
        read_report = read_native_report
    lth_cfg = ro.get('legacy_trunk_home') if isinstance(ro.get('legacy_trunk_home'), dict) else {}
    accum_rows = int(lth_cfg.get('accum_rows', 1))
    mb_rows = lth_cfg.get('microbatch_rows')
    if mb_rows is not None:
        mb_rows = int(mb_rows)
    return BackendLaunch(tuple(hardware_argv(policy.capacity_class, ro['model']['shape_id'], 'learner',
                                            rank=policy.rank_count, optimized_recipe=opt_flag,
                                            ordered_reductions=ord_flag,
                                            trunk_authority=trunk_auth,
                                            accum_rows=accum_rows,
                                            microbatch_rows=mb_rows)),
                         dict(result.rank_env),
                         read_native_report=read_report)
