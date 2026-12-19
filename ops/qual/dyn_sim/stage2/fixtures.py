"""FIXTURE protocol stand-ins for R1..R6, named per package (R7 round 1).

Each class implements only the AT-32 surface its package's STAGE23 row
exposes, deterministically and in-process, so the scenario runners and
evidence schema can be built now. A fixture result is NEVER a claimed
pass (OWNERSHIP_MAP section 6): every runner that consumes one records
``source="FIXTURE"`` and the drill rows carry it as a gap. As each real
package merges, the runner swaps the fixture for the real API named in
the docstring of the fixture it replaces.

Numbers taken from STAGE23 section 1.1 proposals are runner parameters,
marked ``[RULING-PENDING <id>]``; they are never widened to pass.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol

from mesh.wire.status import DynStatus as D
from .budgets2 import sealed_run_object

__all__ = [
    "FixtureLivenessAggregator", "FixtureRolloutController",
    "FixtureStandbyFolder", "FixtureAdmission", "FixtureOperatorRegistry",
    "FixtureClasses",
]

ACCEPT, REPLAY, NOT_OWNER, RELAY_DOWN = D.OK, D.REFUSED_REPLAY, D.REFUSED_PREDECESSOR, D.RETRY_UNAVAILABLE


class LivenessSource(Protocol):
    """R7 scenario adapter surface, not a proposed R1 wire/API contract."""
    session_ttl_s: float
    double_owner_intervals: int

    def heartbeat(self, relay: str, participant: str, incarnation: int, sequence: int, now: float) -> D: ...
    def transfer_liveness(self, participant: str, incarnation: int, *, expected_owner: str | None, new_owner: str) -> bool: ...
    def kill_relay(self, relay: str) -> None: ...
    def expired_at(self, participant: str, incarnation: int) -> float | None: ...
    def alive(self, participant: str, incarnation: int, now: float) -> bool: ...


class FixtureLivenessAggregator:
    """R1 stand-in. Real API: ``CTL/liveness.py`` ``LivenessAggregator``,
    ``transfer_liveness``, ``batched_freshness`` (T-10 CAS transfer, one
    lease per relay SS-2, per-incarnation ``fresh_until``).

    FIXTURE semantics = AT-32a lines: one owner relay per (participant,
    incarnation); a shared per-incarnation sequence — a heartbeat whose
    sequence is <= the last accepted is REPLAY wherever it arrives; only
    the current owner may extend freshness; a dead relay extends nothing
    (fail closed) until a CAS transfer; zero double-owner intervals by
    construction of the CAS.
    """

    def __init__(self, *, session_ttl_s: float | None = None):
        # AT-32a: session_ttl 180 s (C3). Runner parameter, not a new seal.
        self.session_ttl_s = (sealed_run_object()["timing"]["session_ttl"] / 1000
                              if session_ttl_s is None else float(session_ttl_s))
        self._owner: dict[tuple[str, int], str] = {}
        self._last_seq: dict[tuple[str, int], int] = {}
        self._fresh_until: dict[tuple[str, int], float] = {}
        self._dead_relays: set[str] = set()
        self.double_owner_intervals = 0
        self.replay_accepted = 0
        self.accepted = 0

    def transfer_liveness(self, participant: str, incarnation: int, *,
                          expected_owner: str | None, new_owner: str) -> bool:
        """CAS owner swap (T-10). Mismatched expectation refuses."""
        key = (participant, incarnation)
        if self._owner.get(key) != expected_owner:
            return False
        self._owner[key] = new_owner
        return True

    def kill_relay(self, relay: str) -> None:
        self._dead_relays.add(relay)

    def heartbeat(self, relay: str, participant: str, incarnation: int,
                  sequence: int, now: float) -> str:
        key = (participant, incarnation)
        if relay in self._dead_relays:
            return RELAY_DOWN
        if sequence <= self._last_seq.get(key, 0):
            return REPLAY
        owner = self._owner.get(key)
        if owner is not None and owner != relay:
            return NOT_OWNER
        self._owner[key] = relay
        self._last_seq[key] = sequence
        self._fresh_until[key] = now + self.session_ttl_s
        self.accepted += 1
        return ACCEPT

    def expired_at(self, participant: str, incarnation: int) -> float | None:
        """When the auth keys expire if no further heartbeat lands."""
        return self._fresh_until.get((participant, incarnation))

    def alive(self, participant: str, incarnation: int, now: float) -> bool:
        until = self.expired_at(participant, incarnation)
        return until is not None and now < until


@dataclass
class FixtureRolloutController:
    """R2 stand-in. Real API: ``CS/rollout.py`` ``RolloutController``,
    ``UpgradeAgent``, ``RolloutOrder`` (canary -> waves -> owners, SS-5
    N/N+1 serving check against run-object ``package_digests``+``valid_from``).

    [RULING-PENDING R-2] canary size / health window / max in-flight /
    owner floor are parameters here, never seals.
    """

    version_n: str = "N"
    version_n1: str = "N+1"
    valid_from_window: int = 0
    canary_fraction: float = 0.02      # [RULING-PENDING R-2]
    max_inflight_fraction: float = 0.25  # [RULING-PENDING R-2]
    stale_version_commits: int = 0
    stale_commits_refused: int = 0
    fleet_version: str = field(default="N", init=False)
    frozen_blocks: int = field(default=0, init=False)

    def commit(self, version: str, window: int) -> bool:
        """A commit from N at/after ``valid_from`` is stale and refused."""
        if version not in (self.version_n, self.version_n1) or (
                window >= self.valid_from_window and version != self.fleet_version):
            self.stale_commits_refused += 1
            return False
        return True

    def advance_wave(self) -> str:
        self.fleet_version = self.version_n1
        return self.fleet_version

    def abort(self) -> str:
        """Abort returns the fleet to N; no block is left FROZEN."""
        self.fleet_version = self.version_n
        self.frozen_blocks = 0
        return self.fleet_version


class FixtureStandbyFolder:
    """R3 stand-in. Real API: ``DO/standby.py`` ``StandbyFolder``,
    ``CS/replicas.py`` ``ReplicaPlanner`` / ``promote_standby``.

    [RULING-PENDING R-4] near-exact = bit-equal masters + <=1 fold moment
    lag; promote-time bound is a runner parameter.
    """

    def __init__(self, *, promote_bound_s: float = 30.0):
        self.promote_bound_s = float(promote_bound_s)  # [RULING-PENDING R-4]
        self._applied: set[str] = set()
        self._digest = hashlib.sha256(b"genesis").digest()
        self.evidence_double_applied = 0
        self.active = False

    def shadow_fold(self, evidence_id: str, payload: bytes) -> bool:
        """Fold once per evidence id; a second apply is refused."""
        if evidence_id in self._applied:
            return False  # refused; evidence_double_applied counts only actual doubles (none)
        self._applied.add(evidence_id)
        self._digest = hashlib.sha256(self._digest + payload).digest()
        return True

    @property
    def digest(self) -> bytes:
        return self._digest

    def promote(self, elapsed_s: float) -> bool:
        if elapsed_s > self.promote_bound_s:
            return False
        self.active = True
        return True


@dataclass
class _Bucket:
    capacity: float
    tokens: float = 0.0

    def take(self) -> bool:
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False

    def refill(self, amount: float) -> None:
        self.tokens = min(self.capacity, self.tokens + amount)


class FixtureAdmission:
    """R4 stand-in. Real API: ``ID/admission_policy.py`` ``AdmissionPolicy``,
    ``DH/ratelimit.py`` ``RateLimiter``, ``CS/admission_queue.py``
    ``AdmissionQueue`` / ``proven_record``.

    [RULING-PENDING R-5] flood size, bucket values, probation K, ASN source.
    Breach rate-limits; it never refuses a join outright (section 2.8), so
    a flood join returns QUEUED/RATE_LIMITED, never a hard refusal.
    queue_bounded is true by construction: join clamps this fixture counter
    to queue_bound. When R4 lands, sample the real AdmissionQueue depth and
    waiting/service telemetry independently; do not retain the clamped metric.
    """

    def __init__(self, *, per_key: float = 4.0, per_prefix: float = 64.0,
                 per_asn: float = 256.0, queue_bound: int = 1024,
                 probation_windows: int = 3):
        self.queue_bound = int(queue_bound)            # [RULING-PENDING R-5]
        self.probation_windows = int(probation_windows)  # [RULING-PENDING R-5] K
        self._caps = {"key": float(per_key), "prefix": float(per_prefix), "asn": float(per_asn)}
        self._buckets: dict[tuple[str, str], _Bucket] = {}
        self.queue_depth = 0
        self.queue_depth_max = 0
        self._joined_window: dict[str, int] = {}
        self.young_outstanding_ranges_max = 0
        self.ranges: dict[str, int] = {}
        self.young_tokens = 0
        self.fleet_tokens = 1000  # FIXTURE workload, not a sealed production cap
        self.alerts = 0

    def _bucket(self, kind: str, ident: str) -> _Bucket:
        key = (kind, ident)
        if key not in self._buckets:
            self._buckets[key] = _Bucket(self._caps[kind], self._caps[kind])
        return self._buckets[key]

    def join(self, *, pubkey: str, prefix: str, asn: str, window: int) -> str:
        buckets = [self._bucket("key", pubkey), self._bucket("prefix", prefix),
                   self._bucket("asn", asn)]
        if all(bucket.tokens >= 1.0 for bucket in buckets):
            for bucket in buckets:
                bucket.take()
            self._joined_window.setdefault(pubkey, window)
            return "ADMITTED"
        # Rate-limit, never refuse outright; the queue stays bounded.
        self.alerts += 1
        self.queue_depth = min(self.queue_bound, self.queue_depth + 1)
        self.queue_depth_max = max(self.queue_depth_max, self.queue_depth)
        return "RATE_LIMITED"

    def reserve_young_range(self, pubkey: str, tokens: int) -> bool:
        # FIXTURE exercise of N-25/N-27; real enforcement remains G's API.
        if self.ranges.get(pubkey, 0) >= 1 or self.young_tokens + tokens > self.fleet_tokens * 0.10:
            return False
        self.ranges[pubkey] = self.ranges.get(pubkey, 0) + 1
        self.young_tokens += tokens
        self.young_outstanding_ranges_max = max(self.ranges.values())
        return True

    def refill(self, amount: float = 1.0) -> None:
        for bucket in self._buckets.values():
            bucket.refill(amount)

    def weight(self, pubkey: str, window: int) -> float:
        """Probation: weight 0 for K windows after admission."""
        joined = self._joined_window.get(pubkey)
        if joined is None or window - joined < self.probation_windows:
            return 0.0
        return 1.0


class FixtureOperatorRegistry:
    """R5 stand-in. Real API: ``CS/operators.py`` ``OperatorRegistry`` /
    ``issue_operator_cert``, ``CS/relay_health.py`` ``RelayHealthEjector``
    (T-48 admit: AutoNAT + two witness probes; T-49 fence on crash).

    [RULING-PENDING R-6] AT-32e adoption / min operator count 2.
    [RULING-PENDING R-7] which relay-leave paths Stage 2 may enable.
    """

    def __init__(self):
        self._operators: set[str] = set()
        self._relays: dict[str, dict] = {}

    def issue_operator_cert(self, operator: str) -> None:
        self._operators.add(operator)

    @property
    def single_operator_mode(self) -> bool:
        return len(self._operators) < 2

    def admit_relay(self, relay: str, *, operator: str, nat: bool,
                    witness_probes: int) -> bool:
        if operator not in self._operators or nat or witness_probes < 2:
            return False
        self._relays[relay] = {"operator": operator, "fenced": False}
        return True

    def crash_relay(self, relay: str) -> bool:
        """Crash -> T-49 fence. Returns True when the relay is fenced."""
        row = self._relays.get(relay)
        if row is None:
            return False
        row["fenced"] = True
        return True

    def serving(self, relay: str) -> bool:
        row = self._relays.get(relay)
        return bool(row) and not row["fenced"]


class FixtureClasses:
    """R6 stand-in. Real API: ``mesh/runtime/capability.py``
    ``CapabilityClass`` / ``class_for`` / ``accum_for``.

    [RULING-PENDING R-8] AT-32f adoption; each Stage 2 class must hold the
    full replica (AT-1 bar). GPU part is a plan, not a local run.
    """

    # (min VRAM GiB, class name, relative throughput) — fixture table only.
    _TABLE = ((80, "pro6000-class", 2.0), (32, "5090-class", 1.0))

    def class_for(self, *, vram_gib: float, full_replica_gib: float) -> str | None:
        if vram_gib < full_replica_gib:
            return None  # below the AT-1 full-replica bar: not a Stage 2 class
        for minimum, name, _rate in self._TABLE:
            if vram_gib >= minimum:
                return name
        return None

    def accum_for(self, class_name: str, *, target_tokens: float,
                  tokens_per_step: float) -> int:
        """Accumulation steps that equalize tokens/step across classes."""
        if tokens_per_step <= 0:
            raise ValueError("tokens_per_step must be positive")
        return max(1, round(target_tokens / tokens_per_step))
