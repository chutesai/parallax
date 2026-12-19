"""Bound native or recorded benchmark callbacks; no device imports or probes.

Local capture bytes are NOT an issuer attestation. The independent allocated
NATIVE_BENCHMARK_RESULT signature, current source and measured seal are separate.
Run binding uses immutable run IDs, avoiding a map -> benchmark -> RunObject
CID cycle. The signed RunObject commits the resulting evidence CIDs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import Lock
from typing import Callable

from mesh.runtime.capability import Residency, _decode, _require, target_identity
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class EvidenceBinding:
    run_genesis_id: str
    run_id: str
    lineage_id: str
    shape_cid: bytes
    package_cid: bytes
    participant_id: str
    incarnation: int
    node_pubkey: bytes
    capacity_class: str
    backend: str
    architecture: str
    execution_profile: str

    def validate(self):
        target_identity(self.capacity_class, self.backend, self.architecture)
        _require(all(ids.is_hex32(getattr(self, name)) for name in
                     ('run_genesis_id', 'run_id', 'lineage_id')), message='run binding')
        _require(all(type(value) is bytes and ids.is_cid(value) for value in
                     (self.shape_cid, self.package_cid)), message='shape/package CID')
        _require(type(self.node_pubkey) is bytes and len(self.node_pubkey) == 32
                 and self.participant_id == ids.participant_id(self.node_pubkey), message='node binding')
        _require(type(self.incarnation) is int and 0 < self.incarnation <= cbor.UINT64_MAX,
                 message='incarnation')
        _require(self.execution_profile in ('cpu', 'sim', 'production'), D.REFUSED_POLICY,
                 'unsupported execution profile')


@dataclass(frozen=True)
class Progress:
    """Cumulative productive tokens and monotonic ns; never advertised capacity.

    Lifecycle callbacks require the exact constructor binding. Unbound values
    remain usable only by the offline recorded_benchmark adapter.
    """
    tokens: int
    elapsed_ns: int
    binding: EvidenceBinding | None = None


@dataclass(frozen=True)
class ResidencyCapture:
    """Backend-supplied provenance; the producer never invents these flags."""

    residency: Residency
    full_replica: bool
    residency_basis: str
    binding: EvidenceBinding | None = None


@dataclass(frozen=True)
class RecordedEvidence:
    binding: EvidenceBinding
    hardware_cid: bytes
    benchmark_cid: bytes
    residency: Residency
    tokens: int
    elapsed_ns: int
    microbatch_tokens: int
    accumulation: int
    measured_owner_eligible: bool | None
    owner_blocks: int
    owner_result: str

    @property
    def tokens_per_s(self):
        return self.tokens * 1_000_000_000 // self.elapsed_ns

    @property
    def qualification(self):
        return {'unknown': 'INCOMPLETE', 'unsupported': 'UNSUPPORTED'}.get(self.owner_result, 'UNSEALED')

    @property
    def owner_eligible(self):
        return False


_BINDING_FIELDS = frozenset(EvidenceBinding.__dataclass_fields__)
_HW_FIELDS = _BINDING_FIELDS | {'v', 'source', 'rank_count', 'accelerator_count',
    'full_replica', 'residency_basis', 'residency'}
_BENCH_FIELDS_V2 = _BINDING_FIELDS | {'v', 'source', 'hardware_cid', 'tokens',
    'elapsed_ns', 'microbatch_tokens', 'accumulation', 'owner_result', 'owner_blocks'}
_OWNER_RESULTS = {'fit': True, 'does-not-fit': False, 'unsupported': None, 'unknown': None}


def parse_recorded_evidence(hardware: bytes, benchmark: bytes, *,
                            expected: EvidenceBinding | None = None) -> RecordedEvidence:
    """Bounded exact local format; unknown/false owner results stay distinct."""
    return _parse_evidence(hardware, benchmark, expected=expected, native=False)


def parse_native_evidence(hardware: bytes, benchmark: bytes, *,
                          expected: EvidenceBinding | None = None) -> RecordedEvidence:
    """Native capture bytes are measurements, never an issuer attestation."""
    return _parse_evidence(hardware, benchmark, expected=expected, native=True)


def validate_hardware_record(raw: bytes, *, run_object: dict | None = None) -> dict:
    """Validate a standalone HardwareReport CBOR record for closure/dependency verification."""
    hw = _decode(raw, 8192)
    _require(set(hw) == _HW_FIELDS, message='hardware report fields')
    _require(type(hw['v']) is int and hw['v'] == 2, message='hardware report version')
    binding = EvidenceBinding(**{key: hw[key] for key in _BINDING_FIELDS})
    binding.validate()
    native = binding.execution_profile == 'production'
    expected_source = 'native-' + binding.backend if native else 'recorded-' + binding.execution_profile
    _require(hw['source'] == expected_source, D.REFUSED_POLICY, 'spoofed evidence source')
    _require(type(hw['rank_count']) is int and hw['rank_count'] == 1
             and type(hw['accelerator_count']) is int and hw['accelerator_count'] == 1,
             D.REFUSED_POLICY, 'one rank/accelerator per target')
    _require(hw['full_replica'] is True and hw['residency_basis'] == 'disjoint-high-water',
             D.REFUSED_CAPACITY, 'full residency provenance required')
    _require(type(hw['residency']) is dict
             and set(hw['residency']) == set(Residency.__dataclass_fields__),
             message='single UMA accounting fields required')
    Residency(**hw['residency']).validate()
    if run_object is not None:
        _require((binding.run_genesis_id, binding.run_id, binding.lineage_id,
                  binding.shape_cid, binding.execution_profile) ==
                 (run_object['run_genesis_id'], run_object['run_id'], run_object['lineage_id'],
                  run_object['model']['shape_cid'], run_object['execution_profile']),
                 D.REFUSED_BINDING, 'hardware report run/shape/profile differs')
    return hw


def validate_benchmark_record(raw: bytes, *, run_object: dict | None = None) -> dict:
    """Validate a standalone BenchmarkReceipt CBOR record for closure/dependency verification."""
    bench = _decode(raw, 4096)
    _require(set(bench) == _BENCH_FIELDS_V2, message='benchmark receipt fields')
    _require(type(bench['v']) is int and bench['v'] == 2, message='benchmark receipt version')
    binding = EvidenceBinding(**{key: bench[key] for key in _BINDING_FIELDS})
    binding.validate()
    native = binding.execution_profile == 'production'
    expected_source = 'native-' + binding.backend if native else 'recorded-' + binding.execution_profile
    _require(bench['source'] == expected_source, D.REFUSED_POLICY, 'spoofed evidence source')
    _require(type(bench['hardware_cid']) is bytes and ids.is_cid(bench['hardware_cid']),
             D.REFUSED_DIGEST, 'hardware CID required')
    for name in ('tokens', 'elapsed_ns', 'microbatch_tokens', 'accumulation'):
        _require(type(bench[name]) is int and 0 < bench[name] <= cbor.UINT64_MAX,
                 message='actual progress/schedule measurement required')
    result = bench['owner_result']
    _require(type(result) is str and result in _OWNER_RESULTS, message='owner result')
    _require(type(bench['owner_blocks']) is int and 0 <= bench['owner_blocks'] <= cbor.UINT64_MAX,
             message='measured owner block count')
    _require(result != 'fit' or bench['owner_blocks'] > 0, D.REFUSED_CAPACITY, 'owner blocks unmeasured')
    _require(bench['microbatch_tokens'] * bench['accumulation'] <= cbor.UINT64_MAX,
             message='accumulated tokens overflow')
    tokens_per_s = bench['tokens'] * 1_000_000_000 // bench['elapsed_ns']
    _require(0 < tokens_per_s <= cbor.UINT64_MAX, D.REFUSED_CAPACITY,
             'unknown/unusable measured throughput')
    if run_object is not None:
        _require((binding.run_genesis_id, binding.run_id, binding.lineage_id,
                  binding.shape_cid, binding.execution_profile) ==
                 (run_object['run_genesis_id'], run_object['run_id'], run_object['lineage_id'],
                  run_object['model']['shape_cid'], run_object['execution_profile']),
                 D.REFUSED_BINDING, 'benchmark receipt run/shape/profile differs')
    return bench


def _parse_evidence(hardware, benchmark, *, expected, native):
    hw, bench = _decode(hardware, 8192), _decode(benchmark, 4096)
    _require(set(hw) == _HW_FIELDS and set(bench) == _BENCH_FIELDS_V2)
    for row in (hw, bench):
        _require(type(row['v']) is int and row['v'] == 2)
    binding = EvidenceBinding(**{key: hw[key] for key in _BINDING_FIELDS})
    binding.validate()
    _require(expected is None or binding == expected, D.REFUSED_BINDING, 'evidence subject differs')
    _require(all(hw[key] == bench[key] for key in _BINDING_FIELDS),
             D.REFUSED_BINDING, 'benchmark/hardware binding differs')
    _require((binding.execution_profile == 'production') == native, D.REFUSED_POLICY,
             'native/recorded execution profile differs')
    source = 'native-' + binding.backend if native else 'recorded-' + binding.execution_profile
    _require(hw['source'] == bench['source'] == source, D.REFUSED_POLICY, 'spoofed evidence source')
    _require(type(hw['rank_count']) is int and hw['rank_count'] == 1
             and type(hw['accelerator_count']) is int and hw['accelerator_count'] == 1,
             D.REFUSED_POLICY, 'one rank/accelerator per target')
    _require(hw['full_replica'] is True and hw['residency_basis'] == 'disjoint-high-water',
             D.REFUSED_CAPACITY, 'full residency provenance required')
    _require(type(hw['residency']) is dict
             and set(hw['residency']) == set(Residency.__dataclass_fields__),
             message='single UMA accounting fields required')
    residency = Residency(**hw['residency'])
    residency.validate()
    _require(type(bench['hardware_cid']) is bytes and bench['hardware_cid'] == ids.cid(hardware),
             D.REFUSED_DIGEST, 'hardware CID differs')
    for name in ('tokens', 'elapsed_ns', 'microbatch_tokens', 'accumulation'):
        _require(type(bench[name]) is int and 0 < bench[name] <= cbor.UINT64_MAX,
                 message='actual progress/schedule measurement required')
    result = bench['owner_result']
    _require(type(result) is str and result in _OWNER_RESULTS, message='owner result')
    _require(result != 'fit' or residency.owner_bytes > 0, D.REFUSED_CAPACITY, 'owner additions unmeasured')
    _require(type(bench['owner_blocks']) is int and 0 <= bench['owner_blocks'] <= cbor.UINT64_MAX,
             message='measured owner block count')
    _require(result != 'fit' or bench['owner_blocks'] > 0, D.REFUSED_CAPACITY, 'owner blocks unmeasured')
    _require(bench['microbatch_tokens'] * bench['accumulation'] <= cbor.UINT64_MAX,
             message='accumulated tokens overflow')
    evidence = RecordedEvidence(binding, ids.cid(hardware), ids.cid(benchmark), residency,
        bench['tokens'], bench['elapsed_ns'], bench['microbatch_tokens'], bench['accumulation'],
        _OWNER_RESULTS[result], bench['owner_blocks'], result)
    _require(0 < evidence.tokens_per_s <= cbor.UINT64_MAX, D.REFUSED_CAPACITY,
             'unknown/unusable measured throughput')
    return evidence


def recorded_benchmark(binding: EvidenceBinding, *, hardware_report: ResidencyCapture,
                       before: Progress, after: Progress, microbatch_tokens: int,
                       accumulation: int, owner_result: str, owner_blocks: int) -> tuple[bytes, bytes]:
    """Produce bytes from actual progress counters and a captured high-water report.

    Counters are cumulative actual tokens and monotonic nanoseconds from the
    same backend run. Advertised/granted tokens are not an input to this API.
    """
    _require(binding.execution_profile in ('cpu', 'sim'), D.REFUSED_POLICY,
             'recorded capture requires CPU/sim')
    return _benchmark(binding, hardware_report=hardware_report, before=before, after=after,
        microbatch_tokens=microbatch_tokens, accumulation=accumulation,
        owner_result=owner_result, owner_blocks=owner_blocks, native=False)


def _benchmark(binding, *, hardware_report, before, after, microbatch_tokens,
               accumulation, owner_result, owner_blocks, native):
    binding.validate()
    _require(type(hardware_report) is ResidencyCapture and type(hardware_report.residency) is Residency,
             message='captured residency and provenance required')
    for progress in (before, after):
        _require(type(progress) is Progress and all(type(v) is int and 0 <= v <= cbor.UINT64_MAX
                 for v in (progress.tokens, progress.elapsed_ns)), message='actual progress counters')
        _require(progress.binding is None or progress.binding == binding,
                 D.REFUSED_BINDING, 'progress from another capture')
    _require(hardware_report.binding is None or hardware_report.binding == binding,
             D.REFUSED_BINDING, 'residency from another capture')
    _require(after.tokens > before.tokens and after.elapsed_ns > before.elapsed_ns,
             D.REFUSED_CAPACITY, 'benchmark made no actual progress')
    common = dict(v=2, source=('native-' + binding.backend if native else
                             'recorded-' + binding.execution_profile), **asdict(binding))
    hardware = cbor.encode(dict(common, rank_count=1, accelerator_count=1,
        full_replica=hardware_report.full_replica, residency_basis=hardware_report.residency_basis,
        residency=asdict(hardware_report.residency)), max_size=8192)
    benchmark = cbor.encode(dict(common, hardware_cid=ids.cid(hardware),
        tokens=after.tokens-before.tokens, elapsed_ns=after.elapsed_ns-before.elapsed_ns,
        microbatch_tokens=microbatch_tokens, accumulation=accumulation, owner_result=owner_result,
        owner_blocks=owner_blocks), max_size=4096)
    _parse_evidence(hardware, benchmark, expected=binding, native=native)
    return hardware, benchmark


def native_result_body(hardware, benchmark, *, issuer_certificate_cid,
                       not_before_unix_ms, expiry_unix_ms):
    """Prepare the allocated unsigned body for an independent offline issuer.

    The issuer must audit actual capture provenance before signing. This pure
    conversion grants no trust, numerical seal, eligibility or placement.
    """
    from mesh.control import schema as S
    e = parse_native_evidence(hardware, benchmark)
    _require(e.measured_owner_eligible is not None, D.REFUSED_CAPACITY,
             'unknown/unsupported native result is incomplete')
    b = e.binding
    return S.NATIVE_BENCHMARK_RESULT.encode(dict(v=2,
        **{k: getattr(b, k) for k in ('run_genesis_id', 'run_id', 'lineage_id',
            'participant_id', 'incarnation', 'node_pubkey', 'capacity_class', 'backend',
            'shape_cid', 'execution_profile')}, architecture='arm64', rank_count=1,
        accelerator_count=1, package_digest=b.package_cid[len(ids.CID_PREFIX):],
        hardware_cid=e.hardware_cid, benchmark_cid=e.benchmark_cid,
        issuer_certificate_cid=issuer_certificate_cid, result='qualified',
        owner_eligible=e.measured_owner_eligible, measured_tokens=e.tokens, elapsed_ns=e.elapsed_ns,
        physical_memory_bytes=e.residency.physical_memory_bytes,
        memory_components={n: getattr(e.residency, n+'_bytes') for n in
            ('replica', 'learner', 'owner', 'os', 'workspace', 'staging', 'reserve')},
        not_before_unix_ms=not_before_unix_ms, expiry_unix_ms=expiry_unix_ms))


class BenchmarkProducer:
    """Lazy lifecycle for node/backend callbacks; construction does no I/O.

    Native execution remains owned by H01/H04. Production callbacks require an
    independently measured native clock and exact binding. One producer measures
    one run; a synthetic callback cannot qualify hardware by constructing bytes.
    """

    def __init__(self, binding: EvidenceBinding, *, progress: Callable[[], Progress],
                 residency: Callable[[], ResidencyCapture], native_clock=None, max_skew_ms=None):
        binding.validate()
        _require(callable(progress) and callable(residency), message='measurement callbacks required')
        self.binding, self.progress, self.residency = binding, progress, residency
        self.native_clock, self.max_skew_ms = native_clock, max_skew_ms
        if binding.execution_profile == 'production':
            _require(callable(native_clock) and type(max_skew_ms) is int and max_skew_ms > 0,
                     D.REFUSED_POLICY, 'native clock callback and sealed skew required')
        self.before = None
        self._state = 'CREATED'
        self._lock = Lock()

    @property
    def state(self):
        with self._lock:
            return self._state

    @property
    def finished(self):
        return self.state == 'FINISHED'

    def _clock(self):
        if self.binding.execution_profile == 'production':
            from mesh.node_supervisor.self_check import (
                MEASURED_CLOCK_SOURCES, ClockStatus, clock_within_bound,
            )
            status = self.native_clock()
            _require(type(status) is ClockStatus and status.error is None
                     and status.source in MEASURED_CLOCK_SOURCES
                     and clock_within_bound(status, self.max_skew_ms), D.REFUSED_DEADLINE,
                     f'measured synchronized native clock required ({getattr(status, "source", "?")}: {getattr(status, "error", None) or "unsynchronized"})')

    def _failed(self, state):
        # Also covers failure of the final transition; never strand FINALIZING
        # or resample callbacks after a partly completed capture.
        with self._lock:
            if self._state == state:
                self._state = 'FAILED'

    def _transition(self, expected, successor):
        with self._lock:
            _require(self._state == expected, D.REFUSED_STATE, 'benchmark lifecycle: ' + self._state)
            self._state = successor

    def _progress(self):
        value = self.progress()
        _require(type(value) is Progress and value.binding == self.binding,
                 D.REFUSED_BINDING, 'bound Progress callback required')
        _require(all(type(v) is int and 0 <= v <= cbor.UINT64_MAX
                     for v in (value.tokens, value.elapsed_ns)), message='actual progress counters')
        return value

    def start(self):
        self._transition('CREATED', 'STARTING')
        try:
            self._clock()
            self.before = self._progress()
            self._transition('STARTING', 'RUNNING')
        except BaseException:
            self._failed('STARTING')
            raise

    def finish(self, *, microbatch_tokens, accumulation, owner_result, owner_blocks):
        """One capture attempt; any callback/encoding/parse failure is terminal.

        Retry with a new producer/run capture, never resample this measurement.
        Unknown/unsupported is a successful diagnostic with None owner result;
        missing counters/residency raises and never yields fabricated bytes.
        """
        self._transition('RUNNING', 'FINALIZING')
        try:
            self._clock()
            after = self._progress()
            report = self.residency()
            _require(type(report) is ResidencyCapture and report.binding == self.binding,
                     D.REFUSED_BINDING, 'bound ResidencyCapture callback required')
            result = _benchmark(self.binding, hardware_report=report, before=self.before,
                after=after, microbatch_tokens=microbatch_tokens, accumulation=accumulation,
                owner_result=owner_result, owner_blocks=owner_blocks,
                native=self.binding.execution_profile == 'production')
            self._clock()
            self._transition('FINALIZING', 'FINISHED')
        except BaseException:
            self._failed('FINALIZING')
            raise
        return result
