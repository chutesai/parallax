"""R6 issuer-side full-replica classes; never a JoinVerifier dependency.

Legacy v1 FIXTURE-ONLY contract: tests/dyn/r6/contract_draft.md R6-ISSUE/R6-POLICY.
No shape, class thresholds, schedules or policy ceilings live in this module.
Callers supply a validated sealed table and independently authenticated evidence;
a CBOR blob or CID is not an attestation of full training residency.
Frozen v2 targets use exact architecture identity, single UMA accounting and
live accepted policy reads. sealed_target_policy refuses missing qualification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from types import MappingProxyType
from typing import Mapping

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class CapabilityClass:
    class_id: str
    min_vram_bytes: int
    min_tokens_per_s: int
    microbatch_tokens: int
    accumulation: int
    block_cap_1x: int
    block_cap_2x: int


@dataclass(frozen=True)
class ClassLimits:
    benchmark_cid: bytes
    hardware_cid: bytes
    measured_tokens_per_s: int
    min_vram_bytes: int
    min_tokens_per_s: int
    microbatch_tokens: int
    accumulation: int
    block_cap_1x: int
    block_cap_2x: int
    grant_token_cap: int


@dataclass(frozen=True)
class ClassPolicy:
    """Captured diagnostics; use rechecking helpers for consumption.

    In particular, ``classes`` is not an owner, grant or placement permission.
    """
    capability_limits: bytes
    shape_cid: bytes
    classes: Mapping[str, ClassLimits]
    version: int = 1
    execution_profile: str = 'legacy-fixture'
    # A v2 read is checked against its live accepted cut on every use. This is
    # not a serializable trust flag or a node qualification credential.
    reader: object = field(default=None, repr=False, compare=False)


_BENCH_FIELDS = frozenset({
    'v', 'profile', 'shape_cid', 'tokens', 'elapsed_ms', 'replica_bytes',
    'learner_bytes', 'owner_bytes_per_block', 'workspace_bytes', 'reserve_bytes',
    'host_required_bytes', 'host_available_bytes',
})
_MEMORY = re.compile(r'([0-9]+) (MiB|GiB)')


def _require(condition, status=D.RECORD_REJECTED, message='issuer evidence schema'):
    if not condition:
        raise DynError(status, message)


def gpu_class_id(class_id: str) -> str:
    """C-RC2-41(5): resolve the S1 alias; cpu/sim require their own non-GPU rows."""
    _require(type(class_id) is str and bool(class_id) and class_id not in ('cpu', 'sim'),
             D.REFUSED_POLICY, 'not a GPU class')
    return 'fine3-pro6000' if class_id == 'pro6000' else class_id


def _decode(raw: bytes, limit: int) -> dict:
    _require(type(raw) is bytes)
    _require(len(raw) <= limit, D.SIZE_LIMIT)
    try:
        value = cbor.decode(raw, max_size=limit)
    except cbor.CanonicalError as exc:
        raise DynError(D.RECORD_REJECTED, str(exc)) from exc
    _require(type(value) is dict)
    return value


def benchmark_values(benchmark: bytes, *, shape_cid: bytes) -> dict:
    """R6-ISSUE issuer adapter only; independent from Join's opaque bstr check."""
    b = _decode(benchmark, 4096)  # B3.5.1 opaque benchmark wire cap, not a class limit.
    _require(set(b) == _BENCH_FIELDS)
    _require(type(b['v']) is int and b['v'] == 1)
    _require(ids.is_cid(shape_cid) and b['profile'] in ('r6-fixture-v1', 'r6-measured-v1')
             and b['shape_cid'] == shape_cid, D.REFUSED_POLICY, 'benchmark profile/shape not qualified')
    for key in _BENCH_FIELDS - {'profile', 'shape_cid'}:
        _require(type(b[key]) is int and 0 <= b[key] <= cbor.UINT64_MAX)
    _require(b['tokens'] > 0 and b['elapsed_ms'] > 0)
    # D/issuer must attest that replica_bytes covers the entire shape's actual
    # training representation; a serving estimate is not a runtime lower bound.
    _require(all(b[k] > 0 for k in ('replica_bytes', 'learner_bytes', 'owner_bytes_per_block',
                                  'workspace_bytes', 'reserve_bytes', 'host_required_bytes')),
             D.REFUSED_CAPACITY, 'incomplete training residency budget')
    return b


def required_gpu_bytes(benchmark: bytes, *, blocks: int, shape_cid: bytes) -> int:
    """Explicit full replica + learner + owner + workspace + reserve accounting."""
    _require(type(blocks) is int and blocks > 0)
    b = benchmark_values(benchmark, shape_cid=shape_cid)
    return sum(b[k] for k in ('replica_bytes', 'learner_bytes', 'workspace_bytes', 'reserve_bytes')) + blocks * b['owner_bytes_per_block']


def gpu_memory_bytes(hw_report: bytes) -> int:
    """D's actual GpuInfo field names, one device; never aggregate VRAM."""
    hw = _decode(hw_report, 8192)  # B3.5.1 opaque hardware wire cap.
    _require(set(hw) == {'v', 'gpus'} and type(hw['v']) is int and hw['v'] == 1)
    _require(type(hw['gpus']) is list and len(hw['gpus']) == 1)
    gpu = hw['gpus'][0]
    _require(type(gpu) is dict and set(gpu) == {'index', 'name', 'memory'})
    _require(all(type(gpu[k]) is str and gpu[k] for k in gpu))
    match = _MEMORY.fullmatch(gpu['memory'])
    _require(match is not None)
    _require(len(match[1]) <= 20)  # uint64 digit bound before int().
    memory = int(match[1]) * (2**20 if match[2] == 'MiB' else 2**30)
    _require(0 < memory <= cbor.UINT64_MAX)
    return memory


def class_for(hw_report: bytes, benchmark: bytes, *,
              classes: Mapping[str, ClassLimits], shape_cid: bytes) -> CapabilityClass:
    """Class or one DynError; issuer/policy side ONLY (draft R6-ISSUE).

    Thresholds pre-filter candidates; full training residency at the sealed 2x
    block cap is binding. Names never confer capability or owner eligibility.
    [DECISION] Rank by VRAM floor, then rate floor, then class id so map iteration
    order cannot affect classification, including when floors tie.
    """
    # Alias resolution belongs to class references, never to table rows. This
    # also prevents relabeling GPU measurements as a cpu/sim qualification.
    _require(not set(classes).intersection(TARGET_ARCHITECTURES),
             D.REFUSED_POLICY, 'target architecture requires the v2 evidence path')
    _require(all(gpu_class_id(name) == name for name in classes),
             D.REFUSED_POLICY, 'GPU table requires canonical class ids')
    memory = gpu_memory_bytes(hw_report)
    b = benchmark_values(benchmark, shape_cid=shape_cid)
    _require(b['host_available_bytes'] >= b['host_required_bytes'],
             D.REFUSED_CAPACITY, 'host learner/owner residency does not fit')
    rate = b['tokens'] * 1000 // b['elapsed_ms']
    ordered = sorted(classes.items(), key=lambda item: (item[1].min_vram_bytes, item[1].min_tokens_per_s, item[0]), reverse=True)
    for name, candidate in ordered:
        if (memory >= candidate.min_vram_bytes and rate >= candidate.min_tokens_per_s
                and required_gpu_bytes(benchmark, blocks=candidate.block_cap_2x, shape_cid=shape_cid) <= memory):
            return CapabilityClass(name, **{field: getattr(candidate, field)
                                          for field in CapabilityClass.__dataclass_fields__ if field != 'class_id'})
    raise DynError(D.REFUSED_CAPACITY, 'no full-replica training class fits')


def _known(policy: ClassPolicy, class_id: str) -> ClassLimits:
    _require(type(policy) is ClassPolicy and type(policy.version) is int,
             D.REFUSED_POLICY, 'class policy/version')
    if policy.version == 2:
        from mesh.control.services.classes import TargetPolicyReader
        _require(type(policy.reader) is TargetPolicyReader,
                 D.REFUSED_POLICY, 'authenticated target policy reader required')
        current = policy.reader.policy()
        _require((current.capability_limits, current.shape_cid, current.execution_profile, current.classes)
                 == (policy.capability_limits, policy.shape_cid, policy.execution_profile, policy.classes),
                 D.REFUSED_POLICY, 'target policy changed')
        _require(type(class_id) is str and class_id in TARGET_ARCHITECTURES,
                 D.REFUSED_POLICY, 'target class id')
        return current.classes[class_id]
    _require(policy.version == 1, D.REFUSED_POLICY, 'unsupported class policy version')
    _require(type(class_id) is str and class_id not in TARGET_ARCHITECTURES,
             D.REFUSED_POLICY, 'target classes require v2 policy')
    class_id = gpu_class_id(class_id)
    _require(class_id in policy.classes,
             D.REFUSED_POLICY, 'class absent from policy')
    _require(type(policy.classes[class_id]) is ClassLimits,
             D.REFUSED_POLICY, 'legacy class limit required')
    return policy.classes[class_id]


def accum_for(policy: ClassPolicy, class_id: str) -> int:
    """Sealed per-class accumulation; Review LR mounts after position 25."""
    return _known(policy, class_id).accumulation


def block_cap_for(policy: ClassPolicy, class_id: str, load: int) -> int:
    """Sealed cap; planner must ALSO compare policy CID and capacity rows."""
    _require(type(load) is int and load in (1, 2), D.REFUSED_POLICY, 'unsupported class load')
    c = _known(policy, class_id)
    return c.block_cap_1x if load == 1 else c.block_cap_2x


# Exact identity, never a memory/rate ordering. CPU/sim describe execution only.
# R-SPARKNUM: execution identifiers are immutable numerical recipes, not hardware classes.
SPARK_DENSE_RECIPE = 'spark-gb10-dense-head1024-v1'
SPARK_FLEX_RECIPE = 'spark-gb10-flex-head4096-v2'
SPARK_DEFAULT_RECIPE = SPARK_FLEX_RECIPE
SPARK_EXECUTION_RECIPES = (SPARK_DENSE_RECIPE, SPARK_FLEX_RECIPE)


TARGET_ARCHITECTURES = MappingProxyType({
    'spark-gb10-128': ('cuda', 'nvidia-gb10'),
    'm5max-128': ('mlx-metal', 'apple-m5-max'),
})
RESIDENCY_FIELDS = ('replica_bytes', 'learner_bytes', 'owner_bytes', 'os_bytes',
                    'workspace_bytes', 'staging_bytes', 'reserve_bytes')


@dataclass(frozen=True)
class Residency:
    physical_memory_bytes: int
    replica_bytes: int
    learner_bytes: int
    owner_bytes: int
    os_bytes: int
    workspace_bytes: int
    staging_bytes: int
    reserve_bytes: int

    @property
    def required_bytes(self) -> int:
        return sum(getattr(self, name) for name in RESIDENCY_FIELDS)

    def validate(self):
        for name in ('physical_memory_bytes', *RESIDENCY_FIELDS):
            value = getattr(self, name)
            _require(type(value) is int and 0 <= value <= cbor.UINT64_MAX,
                     message='missing/invalid residency measurement')
        _require(all(getattr(self, name) > 0 for name in
                     ('physical_memory_bytes', *[n for n in RESIDENCY_FIELDS if n != 'owner_bytes'])),
                 D.REFUSED_CAPACITY, 'incomplete full-replica UMA measurement')
        _require(self.required_bytes <= self.physical_memory_bytes,
                 D.REFUSED_CAPACITY, 'single physical UMA budget exceeded')


@dataclass(frozen=True)
class TargetClassLimits(ClassLimits):
    backend: str
    architecture: str
    residency: Residency
    measured_owner_eligible: bool | None
    # Recorded evidence never grants ownership, even when it reports fit.
    owner_eligible: bool = False
    qualification: str = 'UNSEALED'
    owner_result: str = 'unknown'
    execution_recipe_id: str | None = None


def target_identity(capacity_class: str, backend: str, architecture: str):
    _require(type(capacity_class) is str and capacity_class in TARGET_ARCHITECTURES
             and (backend, architecture) == TARGET_ARCHITECTURES[capacity_class],
             D.REFUSED_POLICY, 'target architecture/backend differs')
    return capacity_class


def sealed_target_policy(shape_cid: bytes, *, reader=None) -> ClassPolicy:
    """HW-CLASS-LIMITS boundary. Missing numeric/issuer seals never yield a policy.

    The optional reader is the real accepted-cut adapter, not a verifier
    callback. Recorded signatures are inspected but cannot supply the native
    hardware evidence or H01/H04 numerical seal required for production.
    """
    _require(ids.is_cid(shape_cid), D.RECORD_REJECTED, 'shape CID')
    if reader is not None:
        from mesh.control.services.classes import TargetPolicyReader
        _require(type(reader) is TargetPolicyReader, D.REFUSED_POLICY, 'target reader')
        # Inspect all current rows before refusing the still-absent numeric seal.
        rows = [reader.assess(name) for name in TARGET_ARCHITECTURES]
        policy = reader.policy()
        _require(policy.shape_cid == shape_cid, D.REFUSED_POLICY, 'target shape differs')
        _require(set(policy.classes) == set(TARGET_ARCHITECTURES)
                 and all(row.qualification == 'UNSEALED' for row in rows),
                 D.REFUSED_CAPACITY, 'incomplete target assessment')
    raise DynError(D.REFUSED_CAPACITY, 'UNSEALED: needs issuer qualification and H01 numeric seal')
