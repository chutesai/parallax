"""Trunk syncer admission, weighting, round clock and cohort (track S1a;
`ops/a0/SYNCER_ALGORITHM_20260904.md` v6 sections 4.1 and 5).

Torch-free. `admit()` is section 5's ORDERED predicate built on the
canonical `canonical_root.admit_offer` (roster `Member`, fixed `Bounds`,
the `Admission` result type): the envelope is mapped to an `OfferBinding`
and the fragment head plays the root (`base_digest` == head digest is the
exact-root rule of the M0 contract, one fragment at a time). The checks
this module adds around it are the ones the canonical predicate does not
know: exact version, one envelope per (node, fragment, version), the
step/token bounds per throughput class, and the per-class packet
statistics.

Refusal vocabulary (telemetry counts `trunk_refused:<reason>`):
  wrong_epoch stale_term not_member stale_incarnation zero_weight
  stale_version unknown_version wrong_root duplicate_slot steps_bound
  no_throughput_class tokens_bound missing_class nonfinite rms_bound
  abs_bound duplicate payload_mismatch (used by the syncer's intake when a
  packet's bytes do not hash to the cid the envelope names).

Round clock (section 5, review round 3): a round (p, v+1) opens when v is
published; it closes EARLY only when owners >= K AND |A_rda| >= min_cohort
(zero fresh packets dropped) AND the grace has elapsed since that condition
was first met AND every LIVE roster member has either sent for this version
or has had at least one scheduled boundary since the round opened (from its
last reported step_s and its last boundary for the fragment); HARD at the
period regardless. grace = clamp(gamma * max(0, slack), 0, tau * step_ema)
with slack = tau * step_ema - (quorum_ema + sync_ema); every timing is an
EMA. step_ema follows the reported step_s of the boxes (p50); the envelope
cadence is only a fallback when nobody reports. A single fast owner cannot
force a NOOP: with |A_rda| < min_cohort the round waits for the period, and
an early close is by construction an UPDATE.
"""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from mesh.runtime.canonical_root import (
    Admission,
    Bounds,
    Member,
    OfferBinding,
    admit_offer,
    blake,
    canonical_json,
)
from mesh.runtime.trunk_syncer.wire import CLS_RDA, Envelope

REASON_ADMITTED = "admitted"
REASON_STALE_VERSION = "stale_version"
REASON_UNKNOWN_VERSION = "unknown_version"
REASON_DUPLICATE_SLOT = "duplicate_slot"
REASON_STEPS_BOUND = "steps_bound"
REASON_NO_THROUGHPUT_CLASS = "no_throughput_class"
REASON_TOKENS_BOUND = "tokens_bound"
REASON_MISSING_CLASS = "missing_class"
REASON_PAYLOAD_MISMATCH = "payload_mismatch"
REASON_IDENTITY_MISMATCH = "identity_mismatch"   # packet header does not name this envelope's (fragment, node, version, geometry)
REASON_MALFORMED = "malformed"       # packet bytes are not a CSRC frame
REASON_LATE = "late"                 # received after the round's hard deadline: dropped, ABSENT from the record
REASON_STOPPED = "stopped"           # circuit breaker tripped on the fragment
REASON_SEALED = "sealed"             # the fragment published its FINAL record
REASON_LEASE_LOST = "lease_lost"     # the syncer holds no live lease: nothing is admitted or published
REASON_NOT_HOME = "not_home"         # the fragment is not one of this syncer's homes

# Refusals that say the SENDER is not a live member (wrong process, dead
# incarnation, wrong run): nothing it reports is evidence about the fleet.
IDENTITY_REASONS = frozenset({"wrong_epoch", "stale_term", "not_member", "stale_incarnation", "zero_weight"})

REFUSAL_REASONS = (
    "wrong_epoch", "stale_term", "not_member", "stale_incarnation", "zero_weight",
    REASON_STALE_VERSION, REASON_UNKNOWN_VERSION, "wrong_root", REASON_DUPLICATE_SLOT,
    REASON_STEPS_BOUND, REASON_NO_THROUGHPUT_CLASS, REASON_TOKENS_BOUND, REASON_MISSING_CLASS,
    "nonfinite", "rms_bound", "abs_bound", "duplicate",
    REASON_PAYLOAD_MISMATCH, REASON_IDENTITY_MISMATCH, REASON_MALFORMED, REASON_LATE, REASON_STOPPED,
    REASON_SEALED, REASON_LEASE_LOST, REASON_NOT_HOME,
)

# Lane statistics `admit` consumes per class (computed by the syncer's
# intake from the decoded packets): the canonical trio admit_offer requires
# plus the sent norm and numel for the radial statistic n_i (section 4.1).
LANE_STAT_KEYS = ("finite", "rms", "max_abs", "norm", "numel")

# Stats that pass every bound: the identity pre-check pays no decode.
_PASS_STATS: Mapping[str, float] = {"finite": True, "rms": 0.0, "max_abs": 0.0}

CLOSE_EARLY = "early"
CLOSE_PERIOD = "period"


@dataclass(frozen=True)
class ThroughputClass:
    """Offline-declared ceiling of a node class: tokens per step it can
    honestly claim. `tokens <= steps * max_tokens_per_step` at admission."""
    max_tokens_per_step: int
    nominal_tokens_per_step: int | None = None
    active_for_mass: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_tokens_per_step", int(self.max_tokens_per_step))
        if self.max_tokens_per_step < 1:
            raise ValueError("max_tokens_per_step must be >= 1")
        if self.nominal_tokens_per_step is not None:
            nominal = int(self.nominal_tokens_per_step)
            if not 1 <= nominal <= self.max_tokens_per_step:
                raise ValueError("nominal_tokens_per_step must be within the admission ceiling")
            object.__setattr__(self, "nominal_tokens_per_step", nominal)


class SeenLedger:
    """What admission must not accept twice: offer ids (ever, or bounded window
    when ``max_offers > 0``) and (node, incarnation, fragment, version) slots
    (one envelope per slot; ``duplicate_slot`` applies to the SAME incarnation only)."""

    def __init__(self, *, max_offers: int = 0) -> None:
        from collections import deque
        self.offers: set[str] = set()
        self.slots: set[tuple[int, int, int, int]] = set()
        self.max_offers: int = max(0, int(max_offers))
        self._offers_by_fv: dict[tuple[int, int], list[str]] = {}
        self._offer_fifo: deque[tuple[int, int, str]] = deque()
        self._open_version: dict[int, int] = {}

    def has_offer(self, offer_id: str) -> bool:
        return str(offer_id) in self.offers

    def has_slot(self, node_id: int, incarnation: int, fragment_id: int, version: int, generation: int = 0) -> bool:
        base = (int(node_id), int(incarnation), int(fragment_id), int(version))
        return (base + (int(generation),) if generation else base) in self.slots

    def add(self, env: Envelope) -> None:
        oid = str(env.offer_id)
        if oid not in self.offers:
            self.offers.add(oid)
            fv = (int(env.fragment_id), int(env.version))
            self._offers_by_fv.setdefault(fv, []).append(oid)
            if self.max_offers > 0:
                self._offer_fifo.append((fv[0], fv[1], oid))
                self._enforce_offer_cap()
        self.slots.add(env.slot)

    def _enforce_offer_cap(self) -> None:
        if self.max_offers <= 0 or len(self.offers) <= self.max_offers:
            return
        # Evict oldest offer IDs first, never evicting an offer from an open version.
        deferred: list[tuple[int, int, str]] = []
        while len(self.offers) > self.max_offers and self._offer_fifo:
            fid, ver, oid = self._offer_fifo.popleft()
            if oid not in self.offers:
                continue
            open_v = self._open_version.get(fid)
            if open_v is not None and ver >= open_v:
                deferred.append((fid, ver, oid))
                continue
            self.offers.discard(oid)
        if deferred:
            self._offer_fifo.extendleft(reversed(deferred))

    def forget_slots_below(self, fragment_id: int, version: int, *, keep_offer_versions: int = 2) -> None:
        """Slots of closed rounds are never admissible again (exact version);
        drop them so the ledger stays bounded. Also prune old offer ids beyond
        ``keep_offer_versions`` when ``max_offers > 0`` or when
        ``MESH_SCALE_TRUNK_BOUNDED_SEEN`` is enabled."""
        import os as _os
        fid = int(fragment_id)
        ver = int(version)
        self._open_version[fid] = ver
        self.slots = {s for s in self.slots if not (s[2] == fid and s[3] < ver)}
        env_raw = _os.environ.get("MESH_SCALE_TRUNK_BOUNDED_SEEN", "").strip().lower()
        env_bounded = env_raw in {"1", "true", "yes", "on"}
        if self.max_offers > 0 or env_bounded:
            cutoff = max(0, ver - max(0, int(keep_offer_versions)))
            for key in [k for k in self._offers_by_fv if k[0] == fid and k[1] < cutoff]:
                for oid in self._offers_by_fv.pop(key, ()):
                    self.offers.discard(oid)
            if self.max_offers > 0:
                self._enforce_offer_cap()

    def forget_slots_at(self, fragment_id: int, version: int) -> None:
        """An ABANDONED round (lease lost): its members re-offer for the same
        version with new offer ids once the home is back; their slots must be
        free again (offer ids stay seen: an exact resend is still a duplicate)."""
        self.slots = {s for s in self.slots if not (s[2] == int(fragment_id) and s[3] == int(version))}

    def __contains__(self, key) -> bool:
        if isinstance(key, tuple):
            return self.has_slot(*key)
        return self.has_offer(key)


class _RosterView:
    """`roster` with one member's incarnation raised to the envelope's: a
    NEWER incarnation of a member is the current one (its predecessor is
    dead), so the canonical predicate sees it as current; an OLDER one still
    fails `stale_incarnation`. The caller bumps its roster on admission."""

    def __init__(self, roster: Mapping[int, Member], node_id: int, member: Member) -> None:
        self._roster = roster
        self._node = int(node_id)
        self._member = member

    def get(self, node_id, default=None):
        if int(node_id) == self._node:
            return self._member
        return self._roster.get(node_id, default)


def current_member(roster: Mapping[int, Member], env: Envelope) -> Member | None:
    """The roster entry to judge `env` against: the member as listed, or
    with its incarnation raised when the envelope's is newer."""
    member = roster.get(int(env.node_id))
    if member is None or int(env.incarnation) <= int(member.incarnation):
        return member
    return Member(incarnation=int(env.incarnation), weight=float(member.weight), owner=bool(member.owner))


@dataclass(frozen=True)
class _Head:
    """The fragment head standing in for `GlobalRoot` in admit_offer: the
    canonical predicate reads only run_epoch, roster_epoch and hash."""
    run_epoch: int
    roster_epoch: int
    hash: str


def binding_of(env: Envelope) -> OfferBinding:
    """The canonical OfferBinding of an envelope: base = the fragment digest
    it was diffed against; payload identity = the lanes' content ids."""
    lanes = [[lane.cls, lane.fresh_cid, lane.debt_cid] for lane in env.lanes]
    return OfferBinding(
        run_epoch=int(env.run_epoch), term=int(env.term), fragment_id=int(env.fragment_id),
        base_root_hash=str(env.base_digest), roster_epoch=0,
        node_id=int(env.node_id), incarnation=int(env.incarnation), offer_id=str(env.offer_id),
        capture_step=int(env.c_steps),
        payload_digest=blake(canonical_json(lanes)),
        payload_bytes=int(sum(lane.fresh_bytes + lane.debt_bytes for lane in env.lanes)),
    )


def admit(
    env: Envelope,
    *,
    run_epoch: int,
    head_version: int,
    head_digest: str,
    roster: Mapping[int, Member],
    term: int,
    seen: SeenLedger,
    bounds: Bounds,
    lane_stats: Mapping[str, Mapping[str, float]],
    throughput: Mapping[int, ThroughputClass],
    H: int,
    tau: int,
    slack_steps: int,
    required_classes: Sequence[str] = (),
    router_previous_digest: str | None = None,
) -> Admission:
    """Section 5, in order:
    run_epoch == current | term == current | member(node) & incarnation current
    | version == head (EXACT) | base_digest == head digest | one envelope per
    (node, p, version) | steps >= 1, tokens >= 1, steps <= H + tau + slack_steps,
    tokens <= steps * max_tokens_per_step(class of node) | every class the
    fragment has is present (an empty packet with norm 0 is legal) | per
    class: stats finite and non-negative, rms(deq(fresh)) <= max_offer_rms,
    max_abs bound | offer_id unseen.

    The admitted weight is the member's ROLE weight (owner 1.0, learner
    MESH_CSRDA_LEARNER_WEIGHT); `contributor_weight` folds in tokens/steps.
    """
    router = tuple(required_classes) == ("router_avg",)
    if router and env.version == head_version - 1 and router_previous_digest is not None:
        head_version, head_digest = env.version, router_previous_digest
    binding = binding_of(env)
    head = _Head(run_epoch=int(run_epoch), roster_epoch=0, hash=str(head_digest))
    # A newer incarnation of the member is the current one (the relay keys
    # uniqueness by (node, incarnation, fragment, version) too).
    member = current_member(roster, env)
    if member is not None and int(member.incarnation) != int(roster[int(env.node_id)].incarnation):
        roster = _RosterView(roster, env.node_id, member)
    # 1-3 (and wrong_root, deferred behind the version check): the canonical
    # predicate on identity alone; statistics stubbed as passing, offer ids
    # not consulted yet (section 5 puts `offer_id unseen` last).
    pre = admit_offer(
        binding, current_root=head, term=int(term), roster=roster,
        seen_offer_ids=frozenset(), bounds=bounds, payload_stats=_PASS_STATS,
    )
    if not pre.ok and pre.reason != "wrong_root":
        return pre
    # 4: exact version. Reported before the digest: a box behind or ahead of
    # head learns WHICH (behind => late/re-credit; ahead => hydrate).
    if int(env.version) < int(head_version):
        return Admission(False, REASON_STALE_VERSION)
    if int(env.version) > int(head_version):
        return Admission(False, REASON_UNKNOWN_VERSION)
    # 5: base digest == head digest (the canonical wrong_root).
    if not pre.ok:
        return pre
    # 6: one envelope per (node, incarnation, p, version).
    if not router and seen.has_slot(env.node_id, env.incarnation, env.fragment_id, env.version, env.fragment_generation):
        return Admission(False, REASON_DUPLICATE_SLOT)
    # 7: step and token bounds.
    steps = int(env.c_steps)
    if steps < 1 or steps > int(H) + int(tau) + int(slack_steps):
        return Admission(False, REASON_STEPS_BOUND)
    tclass = throughput.get(int(env.node_id))
    if tclass is None:
        return Admission(False, REASON_NO_THROUGHPUT_CLASS)
    tokens = int(env.c_tokens)
    if tokens < 1 or tokens > steps * int(tclass.max_tokens_per_step):
        return Admission(False, REASON_TOKENS_BOUND)
    # 7b: both classes present when the fragment has both views.
    if any(env.lane(cls) is None for cls in required_classes):
        return Admission(False, REASON_MISSING_CLASS)
    # 8: per class, the canonical statistics predicate (nonfinite | rms_bound
    # | abs_bound); statistics are mandatory for every lane the envelope
    # carries.
    for lane in env.lanes:
        stats = lane_stats.get(lane.cls)
        if stats is None:
            return Admission(False, "nonfinite")
        adm = admit_offer(
            binding, current_root=head, term=int(term), roster=roster,
            seen_offer_ids=frozenset(), bounds=bounds, payload_stats=stats,
        )
        if not adm.ok:
            return adm
    # 9: offer id unseen.
    if seen.has_offer(env.offer_id):
        return Admission(False, "duplicate")
    return Admission(True, REASON_ADMITTED, float(pre.weight))


def contributor_weight(c_tokens: int, c_steps: int, role_weight: float, *, quality_exp: float = 1.0) -> float:
    """Section 4.1: w_i = tok_i * (tok_i / steps_i)^q * role_w_i (steps >= 1
    is enforced at admission; q = 1 is DD's weight)."""
    tok = float(int(c_tokens))
    steps = float(int(c_steps))
    if steps < 1.0:
        raise ValueError("c_steps must be >= 1")
    return tok * (tok / steps) ** float(quality_exp) * float(role_weight)


def lane_is_nonzero(stats: Mapping[str, float] | None) -> bool:
    """Whether a lane's fresh packet carries a direction (section 4.2 drops
    zero packets before phi; |A| is counted after dropping)."""
    if not stats:
        return False
    norm = stats.get("norm")
    if norm is None:
        norm = stats.get("rms", 0.0)
    try:
        return float(norm) > 0.0
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------
# Cohort
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cohort:
    """The admitted set of one round, in canonical order (sorted node_id).
    `packets[(offer_id, cls)] = (fresh_bytes, debt_bytes)` (debt b"" when
    off); `weights[offer_id] = w_i` (section 4.1)."""
    fragment_id: int
    version: int
    envelopes: tuple[Envelope, ...]
    packets: Mapping[tuple[str, str], tuple[bytes, bytes]]
    weights: Mapping[str, float]
    owners: int

    def __post_init__(self) -> None:
        envs = tuple(self.envelopes)
        nodes = [e.node_id for e in envs]
        if nodes != sorted(nodes) or len(set(nodes)) != len(nodes):
            raise ValueError("cohort envelopes must be sorted by node_id and unique")
        for env in envs:
            if int(env.fragment_id) != int(self.fragment_id) or (int(env.version) != int(self.version)
                    and not (env.classes == ("router_avg",) and env.version == self.version - 1)):
                raise ValueError("cohort envelope for another (fragment, version)")
            if env.offer_id not in self.weights:
                raise ValueError(f"cohort weight missing for offer {env.offer_id!r}")
            for lane in env.lanes:
                if (env.offer_id, lane.cls) not in self.packets:
                    raise ValueError(f"cohort packets missing for ({env.offer_id!r}, {lane.cls!r})")
        object.__setattr__(self, "envelopes", envs)
        object.__setattr__(self, "owners", int(self.owners))

    @property
    def n(self) -> int:
        return len(self.envelopes)

    def members(self, cls: str) -> tuple[Envelope, ...]:
        """Envelopes carrying a packet of class `cls` (canonical order)."""
        return tuple(e for e in self.envelopes if e.lane(cls) is not None)

    def total_weight(self, cls: str | None = None) -> float:
        envs = self.envelopes if cls is None else self.members(cls)
        return float(sum(float(self.weights[e.offer_id]) for e in envs))


# --------------------------------------------------------------------------
# Round clock
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CloseDecision:
    reason: str         # early | period
    owners: int
    cohort: int         # |A_rda| at close
    grace_s: float      # grace that applied (early) or would have (period)
    waited_s: float     # time since the round opened
    period_s: float
    live: int = 0       # live roster members considered
    late: int = 0       # live members that never sent for this version
    pending: int = 0    # live members still before their first boundary (period close only)

    @property
    def late_fraction(self) -> float:
        return float(self.late) / float(self.live) if self.live > 0 else 0.0


def _ema(old: float, sample: float, alpha: float) -> float:
    return (1.0 - alpha) * old + alpha * sample


@dataclass
class RoundClock:
    """Per-fragment round clock (module docstring). Feed it: `open` at
    publish, `note_report` per envelope from a live member (reported step_s,
    or 0 for the cadence fallback), `note_sent` per envelope for the open
    version, `note_admitted` per admitted envelope, `poll(now, live=...)`
    until it returns a CloseDecision, `close` with the merge/publish service
    time."""
    H: int
    tau: float
    quorum_owners: int
    min_cohort: int
    grace_gamma: float
    close_budget: float | str = "period"     # "period" (H x step_ema) or seconds
    close_margin_s: float = 0.0              # added to the period budget (install + encode + upload latency)
    # Install-anchored boxes reach their boundary H steps AFTER they install the
    # version this round publishes against, i.e. ~ opened_at + H * step_s + latency
    # (NOT H steps after their last envelope): a member is due at that time, and
    # the hard close waits for the slowest live member (capped at slow_cap x the
    # fleet p50 pace; slower boxes rely on accumulation alignment).
    anchored_due: bool = False
    slow_cap: float = 2.0
    step_s_init: float = 8.0
    ema_alpha: float = 0.2
    live_horizon_periods: float = 2.0         # a step_s report older than this many periods is stale
    clock: Callable[[], float] = time.monotonic
    # EMAs (seconds)
    step_ema: float = field(init=False)
    quorum_ema: float = field(init=False, default=0.0)
    sync_ema: float = field(init=False, default=0.0)
    # round state
    version: int | None = field(init=False, default=None)
    opened_at: float = field(init=False, default=0.0)
    period_s: float = field(init=False, default=0.0)
    hard_s: float = field(init=False, default=0.0)                  # monotone hard close of the open round
    owners: int = field(init=False, default=0)
    cohort: int = field(init=False, default=0)
    cohort_met_at: float | None = field(init=False, default=None)
    sent: set = field(init=False, default_factory=set)              # nodes that sent for the open version
    closed: int = field(init=False, default=0)
    last_close: CloseDecision | None = field(init=False, default=None)
    last_send: dict = field(init=False, default_factory=dict)       # node -> time of its last envelope (any version)
    _reported: dict = field(init=False, default_factory=dict)       # node -> (step_s, t) as reported
    _cadence: dict = field(init=False, default_factory=dict)        # node -> (step_s estimate, t) from arrivals
    _node_last: dict = field(init=False, default_factory=dict)      # node -> last arrival time
    # WP F (PHASE_TRANSITION.md 2.6/2.7): node -> the clock time until
    # which it is EXCUSED (transitioning). An excused member is not late,
    # not pending, not a hard-close reference and contributes no step
    # samples; its next envelope ends the excuse.
    _excused: dict = field(init=False, default_factory=dict)
    transition_samples_skipped: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.H = int(self.H)
        self.tau = float(self.tau)
        self.quorum_owners = int(self.quorum_owners)
        self.min_cohort = int(self.min_cohort)
        self.grace_gamma = float(self.grace_gamma)
        self.live_horizon_periods = float(self.live_horizon_periods)
        if self.H < 1 or self.tau < 0 or self.quorum_owners < 0 or self.min_cohort < 0:
            raise ValueError("bad clock parameters")
        if self.grace_gamma < 0.0:
            raise ValueError("grace_gamma must be non-negative")
        if not 0.0 < float(self.ema_alpha) <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if not self.live_horizon_periods > 0.0:
            raise ValueError("live_horizon_periods must be positive")
        if isinstance(self.close_budget, str):
            if self.close_budget != "period":
                self.close_budget = float(self.close_budget)
        else:
            self.close_budget = float(self.close_budget)
        if not isinstance(self.close_budget, str) and self.close_budget <= 0.0:
            raise ValueError("close_budget must be positive")
        self.close_margin_s = float(self.close_margin_s)
        if not (self.close_margin_s >= 0.0 and math.isfinite(self.close_margin_s)):
            raise ValueError("close_margin_s must be a finite non-negative number of seconds")
        self.anchored_due = bool(self.anchored_due)
        self.slow_cap = float(self.slow_cap)
        if not (self.slow_cap >= 1.0 and math.isfinite(self.slow_cap)):
            raise ValueError("slow_cap must be >= 1")
        self.step_ema = float(self.step_s_init)
        if not (self.step_ema > 0.0 and math.isfinite(self.step_ema)):
            raise ValueError("step_s_init must be positive")

    # -- timing ------------------------------------------------------------

    def _now(self, now: float | None) -> float:
        return float(self.clock() if now is None else now)

    @property
    def is_open(self) -> bool:
        return self.version is not None

    def period(self) -> float:
        """T_close: H steps at the fleet p50 step time plus the margin
        (install-anchored windows arrive one install + encode + upload after
        H steps), or the fixed budget."""
        if self.close_budget == "period":
            return float(self.H) * float(self.step_ema) + float(self.close_margin_s)
        return float(self.close_budget)

    def grace_max(self) -> float:
        return float(self.tau) * float(self.step_ema)

    def slack(self) -> float:
        return float(self.tau) * float(self.step_ema) - (float(self.quorum_ema) + float(self.sync_ema))

    def grace(self) -> float:
        """clamp(gamma * max(0, slack), 0, tau * step_ema)."""
        raw = float(self.grace_gamma) * max(0.0, self.slack())
        return min(max(0.0, raw), self.grace_max())

    def observe_step_time(self, seconds: float) -> None:
        """Direct feed of a fleet p50 step-time sample (harness / trainer)."""
        seconds = float(seconds)
        if seconds > 0.0 and math.isfinite(seconds):
            self.step_ema = _ema(self.step_ema, seconds, float(self.ema_alpha))

    def reinit_step(self, seconds: float) -> None:
        """Re-initialise the period estimate from a qualified new-phase
        estimate (2.7): no EMA blending with the old phase's samples."""
        seconds = float(seconds)
        if seconds > 0.0 and math.isfinite(seconds):
            self.step_ema = seconds
            self._reported.clear()
            self._cadence.clear()

    # -- transitions (WP F) ---------------------------------------------------

    def note_transition(self, node_id: int, *, until: float | None, now: float | None = None) -> None:
        """Excuse ``node_id`` until clock time ``until`` (None = end the
        excuse now). Its stale step samples are dropped so the p50 never
        blends a rebuilding box; the remaining members' due times and the
        hard close no longer wait for it."""
        node_id = int(node_id)
        if until is None:
            self._excused.pop(node_id, None)
            return
        self._excused[node_id] = float(until)
        self._reported.pop(node_id, None)
        self._cadence.pop(node_id, None)

    def excused(self, node_id: int, now: float | None = None) -> bool:
        until = self._excused.get(int(node_id))
        if until is None:
            return False
        now = self._now(now)
        if now >= until:
            # Past its deadline: no longer excused (the failure outcome is
            # the consumers' business; here it is simply a late member).
            return False
        return True

    def excused_members(self, now: float | None = None) -> list[int]:
        now = self._now(now)
        return sorted(n for n, until in self._excused.items() if now < until)

    def horizon_s(self) -> float:
        """The liveness / silence horizon: `live_horizon_periods` round periods."""
        return self.live_horizon_periods * float(self.period())

    def _fresh(self, table: Mapping, now: float) -> list[float]:
        horizon = self.horizon_s()
        return [float(v) for v, t in table.values() if now - float(t) <= horizon]

    def reported_p50(self, now: float | None = None) -> float | None:
        """p50 of the step_s the boxes reported within the horizon (None when
        nobody reports)."""
        vals = self._fresh(self._reported, self._now(now))
        return float(statistics.median(vals)) if vals else None

    def note_report(self, node_id: int, step_s: float, now: float | None = None) -> None:
        """One envelope from a live member. `step_s` > 0 is the box's own
        reported wall time per step and drives step_ema (p50 across
        reporting nodes, EMA-smoothed). `step_s` == 0 (unreported) falls
        back to the cadence estimator: consecutive envelopes of one node for
        this fragment are H steps apart, so dt / H is a sample; a skipped
        boundary doubles dt and is discarded (outside [0.25, 3] x step_ema).
        Cadence samples are used only while nobody reports."""
        now = self._now(now)
        node_id = int(node_id)
        step_s = float(step_s)
        last = self._node_last.get(node_id)
        self._node_last[node_id] = now
        if node_id in self._excused:
            # An envelope from an excused member ends its transition; the
            # sample it carries (a transition step, or the first warm-up
            # step of the new phase) is skipped (2.7).
            self._excused.pop(node_id, None)
            self.transition_samples_skipped += 1
            return
        if step_s > 0.0 and math.isfinite(step_s):
            # A report is evidence, not authority: clamp to [1/4, 4] x the fleet
            # estimate so one absurd value cannot stretch every due time and the
            # hard close (Review: 1e308 would make the slowest-member cap infinite).
            step_s = min(max(step_s, 0.25 * float(self.step_ema)), 4.0 * float(self.step_ema))
            self._reported[node_id] = (step_s, now)
        elif last is not None:
            sample = (now - last) / float(self.H)
            if 0.25 * self.step_ema <= sample <= 3.0 * self.step_ema:
                self._cadence[node_id] = (sample, now)
        vals = self._fresh(self._reported, now) or self._fresh(self._cadence, now)
        if vals:
            self.step_ema = _ema(self.step_ema, float(statistics.median(vals)), float(self.ema_alpha))

    def note_arrival(self, node_id: int, now: float | None = None) -> None:
        """Cadence-only feed (no reported step_s)."""
        self.note_report(node_id, 0.0, now)

    def note_sent(self, node_id: int, now: float | None = None) -> None:
        """The member sent an envelope for the OPEN version (admitted or
        not): it is not late, and this is its latest boundary for the
        fragment."""
        now = self._now(now)
        node_id = int(node_id)
        self.last_send[node_id] = now
        if self.is_open:
            self.sent.add(node_id)

    def member_due(self, node_id: int, step_s: float, now: float | None = None) -> bool:
        """Has this member had a scheduled boundary for the fragment since
        the round opened? Boundaries recur every H steps from its last
        envelope for the fragment; with no history, one full period after
        the round opened."""
        now = self._now(now)
        step_s = float(step_s) if float(step_s) > 0.0 else float(self.step_ema)
        period = float(self.H) * step_s
        if self.anchored_due:
            return now >= self.opened_at + period + float(self.close_margin_s)
        t_last = self.last_send.get(int(node_id))
        if t_last is None or t_last > self.opened_at:
            due = self.opened_at + period
        else:
            k = math.floor((self.opened_at - t_last) / period) + 1
            due = t_last + max(1, k) * period
        return now >= due

    def pending_members(self, live: Mapping[int, float], now: float | None = None) -> list[int]:
        """Live members that have not sent for this version AND have not yet
        had a scheduled boundary since it opened."""
        now = self._now(now)
        return [int(n) for n, s in live.items()
                if int(n) not in self.sent and not self.excused(n, now) and not self.member_due(n, s, now)]

    def late_members(self, live: Mapping[int, float], now: float | None = None) -> list[int]:
        now = self._now(now)
        return [int(n) for n in live if int(n) not in self.sent and not self.excused(n, now)]

    def hard_close_duration(self, live: Mapping[int, float], *, now: float, period_s: float) -> float:
        """Pure hard-close formula for a newly published round (P1 I4)."""
        period_s = float(period_s)
        if not self.anchored_due or self.close_budget != "period" or not live:
            return period_s
        vals = [float(s) for n, s in live.items()
                if float(s) > 0.0 and math.isfinite(float(s)) and not self.excused(n, now)]
        if not vals:
            return period_s
        slowest = min(max(vals), float(self.slow_cap) * float(self.step_ema))
        return max(period_s, float(self.H) * slowest + float(self.close_margin_s))

    def hard_close_s(self, live: Mapping[int, float] | None = None) -> float:
        """Seconds after open of the hard close: the frozen period, or with
        anchored due times the slowest live member's due (its reported
        step_s, capped at slow_cap x step_ema) + margin, whichever is later.
        Excused (transitioning) members never extend it (2.7: no single
        stalled host may extend everyone's deadlines)."""
        if not self.anchored_due or self.close_budget != "period" or not live:
            return max(float(self.period_s), float(self.hard_s))      # a fixed seconds budget is the operator's hard cap
        now = self._now(None)
        vals = [float(s) for n, s in live.items()
                if float(s) > 0.0 and math.isfinite(float(s)) and not self.excused(n, now)]
        if not vals:
            return max(float(self.period_s), float(self.hard_s))
        slowest = min(max(vals), float(self.slow_cap) * float(self.step_ema))
        hard = max(float(self.period_s), float(self.H) * slowest + float(self.close_margin_s))
        # Never regress within a round: a slow member aging out of `live` must
        # not pull the deadline back before the due time it was already granted.
        self.hard_s = max(float(self.hard_s), hard)
        return float(self.hard_s)

    def note_sync_time(self, seconds: float) -> None:
        seconds = float(seconds)
        if seconds >= 0.0 and math.isfinite(seconds):
            self.sync_ema = _ema(self.sync_ema, seconds, float(self.ema_alpha))

    # -- round -------------------------------------------------------------

    def open(self, version: int, now: float | None = None, *, period_s: float | None = None) -> None:
        """Round (p, version + 1) opens when `version` is published; no
        envelope is needed. The period is frozen at open time."""
        if self.is_open:
            raise RuntimeError(f"round for version {self.version} is still open")
        now = self._now(now)
        self.version = int(version)
        self.opened_at = now
        self.period_s = self.period() if period_s is None else float(period_s)
        self.hard_s = self.period_s
        self.owners = 0
        self.cohort = 0
        self.cohort_met_at = None
        self.sent = set()

    def note_admitted(self, *, owner: bool, in_cohort: bool, now: float | None = None) -> None:
        """One admitted envelope: `owner` counts toward K, `in_cohort` (a
        nonzero rda packet) toward |A_rda|. The moment both thresholds are
        met starts the grace."""
        if not self.is_open:
            raise RuntimeError("no open round")
        now = self._now(now)
        if owner:
            self.owners += 1
        if in_cohort:
            self.cohort += 1
        if self.cohort_met_at is None and self.quorum_met():
            self.cohort_met_at = now

    def deadline_passed(self, now: float | None = None) -> bool:
        """Past the hard close: an envelope received now is late (absent)."""
        return self.is_open and self._now(now) >= self.opened_at + self.period_s

    def abandon(self) -> None:
        """Drop the open round without a close decision (lease lost, FINAL):
        no EMA learns from it."""
        self.version = None
        self.cohort_met_at = None
        self.sent = set()

    def note_evicted(self, *, owner: bool, in_cohort: bool) -> None:
        """An admitted envelope left the round (its incarnation was
        superseded): undo its counts; the grace restarts if the cohort
        condition no longer holds."""
        if owner:
            self.owners = max(0, self.owners - 1)
        if in_cohort:
            self.cohort = max(0, self.cohort - 1)
        if not self.quorum_met():
            self.cohort_met_at = None

    def quorum_met(self) -> bool:
        return self.owners >= self.quorum_owners and self.cohort >= self.min_cohort

    def poll(self, now: float | None = None, live: Mapping[int, float] | None = None) -> CloseDecision | None:
        """The close decision if the round should close now, else None.
        `live` maps every live roster member to its reported step_s (0 =
        unknown); with it, an early close also waits for every live member
        to have sent or to have had a boundary since the round opened."""
        if not self.is_open:
            return None
        now = self._now(now)
        live = {} if live is None else live
        waited = now - self.opened_at
        grace = self.grace()
        late = len(self.late_members(live))
        if self.cohort_met_at is not None and now >= self.cohort_met_at + grace:
            pending = self.pending_members(live, now)
            if not pending:
                # every live member sent or is due: an EARLY close even at the
                # deadline (the soak's steady-state contract counts these)
                return CloseDecision(CLOSE_EARLY, self.owners, self.cohort, grace, waited, self.period_s,
                                     live=len(live), late=late, pending=0)
        hard = self.hard_close_s(live)
        if now >= self.opened_at + hard:
            return CloseDecision(CLOSE_PERIOD, self.owners, self.cohort, grace, waited, hard,
                                 live=len(live), late=late, pending=len(self.pending_members(live, now)))
        return None

    def close(self, decision: CloseDecision, now: float | None = None, *, sync_s: float | None = None) -> None:
        """Close the round: the quorum EMA takes the time to the cohort
        condition (the full wait when it was never met: a round that keeps
        failing quorum earns no grace), the sync EMA the service time."""
        if not self.is_open:
            raise RuntimeError("no open round")
        now = self._now(now)
        quorum_s = (self.cohort_met_at if self.cohort_met_at is not None else now) - self.opened_at
        self.quorum_ema = _ema(self.quorum_ema, max(0.0, quorum_s), float(self.ema_alpha))
        if sync_s is not None:
            self.note_sync_time(sync_s)
        self.closed += 1
        self.last_close = decision
        self.version = None
        self.cohort_met_at = None

    def snapshot(self) -> dict:
        return {
            "open": self.is_open, "version": self.version, "owners": self.owners, "cohort": self.cohort,
            "sent": len(self.sent),
            "cohort_met": self.cohort_met_at is not None, "period_s": self.period_s,
            "step_ema": self.step_ema, "step_s_p50": self.reported_p50(),
            "quorum_ema": self.quorum_ema, "sync_ema": self.sync_ema,
            "grace_s": self.grace(), "closed": self.closed,
            "last_close": None if self.last_close is None else self.last_close.reason,
            "excused": self.excused_members(), "transition_samples_skipped": self.transition_samples_skipped,
        }


def cohort_size(stats_by_offer: Mapping[str, Mapping[str, Mapping[str, float]]], cls: str = CLS_RDA) -> int:
    """|A_cls| over a mapping offer_id -> lane_stats (nonzero packets only)."""
    return sum(1 for stats in stats_by_offer.values() if lane_is_nonzero(stats.get(cls)))


def sorted_envelopes(envs: Sequence[Envelope]) -> tuple[Envelope, ...]:
    """Canonical cohort order: sorted node_id."""
    return tuple(sorted(envs, key=lambda e: (e.node_id, e.incarnation, e.offer_id)))
