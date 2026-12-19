"""1k-node scalable expert sync primitives (W8: limits rows 8.6, 8.7, 12.5).

Provides:
- ``ExpertDownloadBudget``: hard per-learner download byte cap (token bucket).
- ``RoutedExpertTracker``: sliding-window tracker of experts routed by a learner's batches.
- ``StalenessReport`` / ``compute_staleness_report``: formal staleness-bound verification.
- ``select_sync_plan_keys``: routed-priority + bounded-staleness EVL plan filter.
- ``encode_sync_metadata`` / ``decode_sync_metadata``: backwards-compatible gRPC metadata
  for passing staleness window and routed priority keys without breaking ``backbone.proto``.
- ``hash_sample_cohort_member`` & ``select_evidence_contributors``: O(1) dynamic-ID
  contributor sampling + owner-side O(k) deterministic evidence subsampler.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import math
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mesh.runtime.legacy_expert_profile import (
    DEFAULT_EXPERT_LANE_POLICY,
    SealedExpertLanePolicy,
    extract_expert_lane_policy,
)

META_MAX_STALENESS = "x-evl-max-staleness"
META_MAX_STALENESS_S = "x-evl-max-staleness-s"
META_PRIORITY_KEYS = "x-evl-priority-keys"
META_PRIORITY_BITMAP = "x-evl-priority-bitmap"
_MAX_METADATA_PRIORITY_KEYS = 2048
_MAX_METADATA_FALLBACK_BYTES = 4096
_WIRE_KEY_RE = re.compile(r"^moe(\d{1,6})\.expert(\d{1,6})$")


def _resolve_policy(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None,
) -> SealedExpertLanePolicy:
    if policy is None:
        return DEFAULT_EXPERT_LANE_POLICY
    if isinstance(policy, SealedExpertLanePolicy):
        return policy
    return extract_expert_lane_policy(policy)


def routed_sync_enabled(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> bool:
    """Return whether routed/demand-driven expert pulls are enabled by the sealed policy."""
    return bool(_resolve_policy(policy).routed_sync)


def configured_routed_top_fraction(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> float:
    """Fraction of experts per layer treated as hot/priority routed experts (default 0.25)."""
    return float(_resolve_policy(policy).routed_top_fraction)


def configured_max_staleness_versions(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> int:
    """Configured staleness bound W (versions). 0 = legacy immediate sync of all keys."""
    return int(_resolve_policy(policy).max_staleness_versions)


def configured_max_staleness_seconds(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> float:
    """Configured time-based staleness bound T (seconds). 0 = disabled."""
    return float(_resolve_policy(policy).max_staleness_seconds)


def configured_download_bytes_per_hour(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> int:
    """Hard per-learner download cap in bytes/hour. 0 = uncapped (legacy)."""
    return int(_resolve_policy(policy).download_bytes_per_hour)


def prefer_consolidated_delta_enabled(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> bool:
    """Return whether single consolidated delta patches are preferred over multi-step chains."""
    return bool(_resolve_policy(policy).prefer_consolidated_delta)


def stale_lag_alpha(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> float:
    """Exponent alpha for owner-side staleness weighting ``w(k) = (1 + k)^(-alpha)``."""
    return float(_resolve_policy(policy).stale_lag_alpha)


def stale_lag_effective_count(
    assignment_count: int,
    lag: int,
    *,
    alpha: float | None = None,
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
    weighting: str = "sqrt_assignment",
) -> int:
    """Return effective assignment count for a lag-``k`` evidence row under staleness decay.

    For ``sqrt_assignment`` weighting (``w_i = sqrt(c_i)``), scaling ``c_i`` by
    ``(1 + k)^(-2 * alpha)`` yields exact merge weight multiplier ``(1 + k)^(-alpha)``;
    for linear weighting it scales by ``(1 + k)^(-alpha)``. Positive counts clamp to >= 1.
    """
    cnt = int(assignment_count)
    k = max(0, int(lag))
    a = stale_lag_alpha(policy) if alpha is None else max(0.0, float(alpha))
    if cnt <= 0 or k <= 0 or a <= 0.0:
        return cnt
    exp = 2.0 * a if str(weighting) == "sqrt_assignment" else a
    scaled = int(round(cnt / ((1.0 + float(k)) ** exp)))
    return max(1, scaled)


def configured_evidence_sample_k(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> int:
    """Configured evidence contributor sample size k (0 = sampling disabled)."""
    return int(_resolve_policy(policy).sample_k)


def resolve_sampling_fleet_size(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
    *,
    fallback_world_size: int = 1,
) -> int:
    """Single source of truth for cohort sampling fleet size N across learners, owners, and relays.

    Uses the sealed ``sample_fleet_size`` from the RunObject policy when explicitly
    configured; else, where trusted owner hosts are sealed, the sealed owner slot count
    (the same number on a learner, an owner slot and a relay); else ``fallback_world_size``.
    Never reads process environment variables.
    """
    pol = _resolve_policy(policy)
    if pol.sample_fleet_size is not None and int(pol.sample_fleet_size) > 0:
        return int(pol.sample_fleet_size)
    # Trusted owner hosts sealed and no fleet size sealed: the sealed owner slot count, for every
    # caller.  The slot that folds a row VERIFIES the row's cohort with that number
    # (mesh/runtime/expert_owner_host.py, ``_offer``), and so does a relay (its roster for the run is
    # the owner slots).  A learner's own ``world_size`` is not a fleet size: under the learner tier it
    # is the learner's leased composer id plus one (16,385 and up), with which a learner admitted
    # itself to a cohort about once in a thousand versions and captured nothing, while its slot
    # would have taken every row.
    if str(getattr(pol, "owner_hosting", "") or "") == "trusted_hosts":
        slots = int(getattr(pol, "owner_host_slots", 0) or 0)
        if slots > 0:
            return slots
    return max(1, int(fallback_world_size))


def configured_evidence_sample_fleet_size(
    fallback_world_size: int = 1,
    *,
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> int:
    """Compatibility wrapper over ``resolve_sampling_fleet_size``."""
    return resolve_sampling_fleet_size(policy, fallback_world_size=fallback_world_size)


def compute_pinned_keys_for_learner(
    coordinator: Any,
    *,
    composer_id: int,
    world_size: int,
    sample_k: int | None = None,
    fleet_size: int | None = None,
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
    lookahead_versions: int = 1,
    owner_of: Callable[[int, int], int] | None = None,
) -> set[str]:
    """Compute the set of expert wire keys that MUST stay at lag 0 for this learner.

    Always pins:
      1. Every expert locally owned by this composer (``owned_lids`` or ``owner_of == composer_id``).
      2. When contributor sampling is active (``sample_k > 0``), every expert for which
         ``composer_id`` is in the deterministic evidence cohort at ``local_v`` or any
         upcoming version ``local_v + 1 .. local_v + lookahead_versions``.

    Keeping owned + cohort keys pinned guarantees owners never lag on their own experts
    and learners selected to contribute evidence pull the current version BEFORE capture.
    """
    cid = int(composer_id)
    world = max(1, int(world_size))
    k = configured_evidence_sample_k(policy) if sample_k is None else max(0, int(sample_k))
    n_fleet = (
        resolve_sampling_fleet_size(policy, fallback_world_size=world)
        if fleet_size is None
        else max(1, int(fleet_size))
    )
    la = max(0, int(lookahead_versions))
    if owner_of is None:
        from mesh.runtime.active_assignment import physical_owner as _physical_owner_of

        def _owner_fn(l_idx: int, e_idx: int) -> int:
            return int(_physical_owner_of(e_idx, world, layer_index=l_idx))
    else:
        _owner_fn = owner_of

    pinned: set[str] = set()
    runtimes = getattr(coordinator, "runtimes", None) or ()
    for r_idx, rt in enumerate(runtimes):
        n_exp = int(getattr(rt, "n_experts", 0) or 0)
        base_vers = getattr(rt, "base_versions", None)
        owned_lids = getattr(getattr(rt, "state", None), "owned_lids", None) or ()
        owned_set = {int(x) for x in owned_lids}
        for eid in range(n_exp):
            wk = f"moe{r_idx}.expert{eid}"
            owner_id = _owner_fn(r_idx, eid)
            if eid in owned_set or owner_id == cid:
                pinned.add(wk)
                continue
            if k > 0:
                lv = int(base_vers[eid]) if (base_vers is not None and eid < len(base_vers)) else 0
                for dv in range(la + 1):
                    if hash_sample_cohort_member(
                        layer_ordinal=r_idx,
                        expert_id=eid,
                        base_version=lv + dv,
                        composer_id=cid,
                        owner_id=owner_id,
                        sample_k=k,
                        fleet_size=n_fleet,
                    ):
                        pinned.add(wk)
                        break
    return pinned


class ExpertDownloadBudget:
    """Thread-safe token-bucket rate cap bounding a learner's EVL download bytes/hour.

    Kill switch: ``max_bytes_per_hour <= 0`` disables capping (returns requested bytes).
    """

    def __init__(
        self,
        *,
        max_bytes_per_hour: int = 0,
        burst_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_bytes_per_hour = max(0, int(max_bytes_per_hour))
        self.burst_seconds = max(1.0, float(burst_seconds))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._rate_bps = self.max_bytes_per_hour / 3600.0
        self._capacity = self._rate_bps * self.burst_seconds
        self._tokens = self._capacity
        self._last_t = float(self._clock())
        self.total_downloaded_bytes = 0
        self.throttled_events = 0

    @property
    def enabled(self) -> bool:
        return self.max_bytes_per_hour > 0

    def _refill_locked(self, now: float) -> None:
        dt = max(0.0, float(now) - self._last_t)
        if dt > 0.0:
            self._tokens = min(self._capacity, self._tokens + dt * self._rate_bps)
            self._last_t = float(now)

    def available_bytes(self) -> int:
        if not self.enabled:
            return 1 << 62
        with self._lock:
            self._refill_locked(float(self._clock()))
            return max(0, int(math.floor(self._tokens)))

    def cap_page_bytes(self, requested: int) -> int:
        req = max(0, int(requested))
        if not self.enabled:
            return req
        with self._lock:
            self._refill_locked(float(self._clock()))
            avail = max(0, int(math.floor(self._tokens)))
            if avail <= 0:
                self.throttled_events += 1
                return 0
            return min(req, avail)

    @property
    def debt_bytes(self) -> int:
        if not self.enabled:
            return 0
        with self._lock:
            self._refill_locked(float(self._clock()))
            return max(0, int(math.ceil(-self._tokens))) if self._tokens < 0.0 else 0

    def record_downloaded(self, nbytes: int) -> None:
        n = max(0, int(nbytes))
        if n <= 0:
            return
        with self._lock:
            self.total_downloaded_bytes += n
            if self.enabled:
                self._refill_locked(float(self._clock()))
                # Carry debt across large frames (e.g. 5.87 MB keyframes) so the
                # long-run download rate is strictly bounded by max_bytes_per_hour.
                self._tokens -= float(n)


class RoutedExpertTracker:
    """Track per-expert token routing counts over a sliding window and select the hot subset.

    At launch shape (20 layers x 96 experts, top-10, 65,536 tokens/step), almost every
    expert receives >= 1 token per step, so binary presence marks all 1,920 experts as
    routed and defers nothing. Tracking actual per-expert token counts and selecting the
    top ``top_fraction`` hottest experts per layer (plus any pinned owned/sampled keys)
    concentrates eager lag-0 delivery on the experts carrying the highest routing mass
    while allowing colder experts to batch updates up to the staleness window ``W``.
    """

    def __init__(
        self,
        *,
        window_steps: int = 4,
        top_fraction: float | None = None,
        policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
    ) -> None:
        self.window_steps = max(1, int(window_steps))
        self.top_fraction = (
            configured_routed_top_fraction(policy)
            if top_fraction is None
            else min(1.0, max(0.01, float(top_fraction)))
        )
        self._lock = threading.Lock()
        self._step_counts: dict[int, dict[str, int]] = {}
        self._layer_sizes: dict[int, int] = {}
        self._current_step = 0
        self._prev_counts: dict[int, list[int]] = {}
        self._pinned_keys: set[str] = set()

    def set_pinned_keys(self, wire_keys: Iterable[str]) -> None:
        """Pin keys (e.g., owned or evidence-sampled experts) so they always stay lag-0."""
        with self._lock:
            self._pinned_keys = {str(k) for k in wire_keys if str(k)}

    def _prune_old_steps_locked(self) -> None:
        floor = self._current_step - self.window_steps + 1
        if len(self._step_counts) > self.window_steps + 2:
            self._step_counts = {
                s: cnts for s, cnts in self._step_counts.items() if s >= floor
            }

    def record_wire_keys(
        self,
        wire_keys: Iterable[str],
        *,
        step: int,
        weights: Mapping[str, int] | None = None,
    ) -> None:
        s = int(step)
        with self._lock:
            if s > self._current_step:
                self._current_step = s
            bucket = self._step_counts.setdefault(s, {})
            for wk in wire_keys:
                key = str(wk)
                inc = int(weights.get(key, 1)) if weights is not None else 1
                if inc > 0:
                    bucket[key] = bucket.get(key, 0) + inc
            self._prune_old_steps_locked()

    def record_routed(
        self,
        layer_ordinal: int,
        expert_ids: Iterable[int],
        *,
        step: int,
        counts: Mapping[int, int] | None = None,
        n_experts: int | None = None,
    ) -> None:
        l_idx = int(layer_ordinal)
        s = int(step)
        with self._lock:
            if s > self._current_step:
                self._current_step = s
            if n_experts is not None and int(n_experts) > 0:
                self._layer_sizes[l_idx] = max(self._layer_sizes.get(l_idx, 0), int(n_experts))
            bucket = self._step_counts.setdefault(s, {})
            for eid in expert_ids:
                e_i = int(eid)
                inc = int(counts.get(e_i, 1)) if counts is not None else 1
                if inc > 0:
                    wk = f"moe{l_idx}.expert{e_i}"
                    bucket[wk] = bucket.get(wk, 0) + inc
            self._prune_old_steps_locked()

    def record_from_coordinator(self, coordinator: Any, *, step: int) -> set[str]:
        """Extract per-expert token counts from ``coordinator.runtimes`` with 1 vectorized copy/layer."""
        s = int(step)
        newly_routed: set[str] = set()
        runtimes = getattr(coordinator, "runtimes", None) or ()
        # Read counts outside lock via ONE vectorized host transfer per layer (no 1,920 .item() syncs).
        layer_vals: list[tuple[int, int, list[int]]] = []
        for r_idx, rt in enumerate(runtimes):
            counts = getattr(rt, "total_assignment_counts", None)
            if counts is None:
                counts = getattr(rt, "assignment_counts", None)
            if counts is None:
                counts = getattr(getattr(rt, "state", None), "total_assignment_counts", None)
            if counts is None:
                counts = getattr(getattr(rt, "state", None), "assignment_counts", None)
            if counts is None:
                continue
            if hasattr(counts, "detach"):
                vals = [int(x) for x in counts.detach().cpu().tolist()]
            else:
                vals = [int(x) for x in counts]
            n_experts = int(getattr(rt, "n_experts", len(vals)))
            n_use = min(n_experts, len(vals))
            layer_vals.append((r_idx, n_experts, vals[:n_use]))

        with self._lock:
            if s > self._current_step:
                self._current_step = s
            bucket = self._step_counts.setdefault(s, {})
            for r_idx, n_experts, vals in layer_vals:
                self._layer_sizes[r_idx] = max(self._layer_sizes.get(r_idx, 0), n_experts)
                prev = self._prev_counts.get(r_idx)
                for eid, val in enumerate(vals):
                    p = prev[eid] if (prev is not None and eid < len(prev)) else 0
                    delta = (val - p) if val >= p else val
                    if delta > 0:
                        wk = f"moe{r_idx}.expert{eid}"
                        bucket[wk] = bucket.get(wk, 0) + int(delta)
                        newly_routed.add(wk)
                self._prev_counts[r_idx] = list(vals)
            self._prune_old_steps_locked()
        return newly_routed

    def _window_totals_locked(self, ref: int) -> dict[str, int]:
        floor = ref - self.window_steps + 1
        totals: dict[str, int] = {}
        for s, bucket in self._step_counts.items():
            if s < floor or s > ref:
                continue
            for wk, cnt in bucket.items():
                if cnt > 0:
                    totals[wk] = totals.get(wk, 0) + cnt
        return totals

    def _select_hot_locked(self, totals: Mapping[str, int]) -> set[str]:
        by_layer: dict[int, list[tuple[int, int, str]]] = {}
        other: list[tuple[int, str]] = []
        for wk, cnt in totals.items():
            if cnt <= 0:
                continue
            m = _WIRE_KEY_RE.match(wk)
            if m is not None:
                l_idx, e_idx = int(m.group(1)), int(m.group(2))
                by_layer.setdefault(l_idx, []).append((int(cnt), e_idx, wk))
            else:
                other.append((int(cnt), wk))

        selected: set[str] = set(self._pinned_keys)
        for l_idx, entries in by_layer.items():
            n_layer = max(self._layer_sizes.get(l_idx, 0), len(entries))
            if self.top_fraction >= 1.0:
                keep_n = len(entries)
            else:
                keep_n = max(1, int(math.ceil(n_layer * self.top_fraction)))
            entries.sort(key=lambda item: (-item[0], item[1]))
            for _cnt, _eid, wk in entries[:keep_n]:
                selected.add(wk)
        if other:
            keep_o = (
                len(other)
                if self.top_fraction >= 1.0
                else max(1, int(math.ceil(len(other) * self.top_fraction)))
            )
            other.sort(key=lambda item: (-item[0], item[1]))
            for _cnt, wk in other[:keep_o]:
                selected.add(wk)
        return selected

    def active_wire_keys(self, *, step: int | None = None) -> set[str]:
        with self._lock:
            ref = self._current_step if step is None else int(step)
            totals = self._window_totals_locked(ref)
            return self._select_hot_locked(totals)

    def routing_stats(self, *, step: int | None = None) -> dict[str, float | int]:
        """Return touched vs hot routed expert counts and token-mass coverage."""
        with self._lock:
            ref = self._current_step if step is None else int(step)
            totals = self._window_totals_locked(ref)
            hot = self._select_hot_locked(totals)
            total_slots = sum(self._layer_sizes.values()) or len(totals)
            total_tok = sum(totals.values())
            hot_tok = sum(totals.get(k, 0) for k in hot)
            return {
                "touched_keys": len(totals),
                "hot_keys": len(hot),
                "total_slots": total_slots,
                "touched_fraction": (len(totals) / float(total_slots)) if total_slots > 0 else 0.0,
                "hot_fraction": (len(hot) / float(total_slots)) if total_slots > 0 else 0.0,
                "total_window_tokens": total_tok,
                "hot_window_tokens": hot_tok,
                "hot_token_mass_fraction": (hot_tok / float(total_tok)) if total_tok > 0 else 0.0,
            }


def measure_launch_shape_routing_coverage(
    *,
    num_layers: int = 20,
    experts_per_layer: int = 96,
    top_k: int = 10,
    tokens_per_step: int = 65536,
    steps_per_hour: int = 87,
    zipf_alpha: float = 0.0,
    top_fraction: float = 0.25,
) -> dict[str, float | int]:
    """Compute exact launch-shape routing touch fraction & hot-subset token mass per hour.

    For ``zipf_alpha == 0.0`` (load-balanced uniform routing): computes exact analytical
    probability ``1 - (1 - top_k/E)^(tokens_per_step * steps)`` that an expert is touched.
    For ``zipf_alpha > 0.0`` (skewed / domain-localized routing): computes per-rank touch
    probabilities and exact token mass captured by the top ``top_fraction`` experts.
    """
    e = max(1, int(experts_per_layer))
    k = min(e, max(1, int(top_k)))
    l = max(1, int(num_layers))
    total_experts = l * e
    if zipf_alpha <= 0.0:
        probs = [1.0 / float(e)] * e
    else:
        raw = [1.0 / ((r + 1) ** float(zipf_alpha)) for r in range(e)]
        s = sum(raw)
        probs = [p / s for p in raw]

    # Per-token inclusion probability approx min(1, top_k * p_i)
    step_touch = 0.0
    hour_touch = 0.0
    hour_tokens = int(tokens_per_step) * int(steps_per_hour)
    for p in probs:
        q = min(1.0, k * p)
        if q >= 1.0:
            step_touch += 1.0
            hour_touch += 1.0
        else:
            step_touch += 1.0 - math.exp(tokens_per_step * math.log1p(-q))
            hour_touch += 1.0 - math.exp(hour_tokens * math.log1p(-q))

    hot_per_layer = max(1, min(e, int(math.ceil(e * float(top_fraction)))))
    hot_mass = sum(probs[:hot_per_layer])
    return {
        "total_experts": total_experts,
        "expected_touched_per_step": l * step_touch,
        "expected_touched_per_hour": l * hour_touch,
        "touched_fraction_per_step": step_touch / float(e),
        "touched_fraction_per_hour": hour_touch / float(e),
        "hot_experts": l * hot_per_layer,
        "hot_fraction": hot_per_layer / float(e),
        "hot_token_mass_fraction": hot_mass,
    }


@dataclass(frozen=True)
class StalenessReport:
    total_keys: int
    max_staleness: int
    routed_max_staleness: int
    mean_staleness: float
    stale_keys: tuple[tuple[str, int], ...]

    def within_bound(self, max_staleness_versions: int, *, routed_bound: int = 1) -> bool:
        return (
            self.max_staleness <= int(max_staleness_versions)
            and self.routed_max_staleness <= int(routed_bound)
        )


def compute_staleness_report(
    fleet_versions: Mapping[str, int],
    learner_versions: Mapping[str, int],
    *,
    routed_keys: Iterable[str] | None = None,
) -> StalenessReport:
    """Measure exact version lag ``max(0, fleet_v - learner_v)`` per expert."""
    routed_set = frozenset(str(k) for k in routed_keys) if routed_keys is not None else frozenset()
    max_lag = 0
    routed_max = 0
    lag_sum = 0
    stale: list[tuple[str, int]] = []
    for wk, fv in fleet_versions.items():
        lv = int(learner_versions.get(wk, -1))
        lag = max(0, int(fv) - lv) if lv >= 0 else int(fv)
        lag_sum += lag
        if lag > max_lag:
            max_lag = lag
        if wk in routed_set and lag > routed_max:
            routed_max = lag
        if lag > 0:
            stale.append((str(wk), lag))
    stale.sort(key=lambda item: (-item[1], item[0]))
    total = len(fleet_versions)
    return StalenessReport(
        total_keys=total,
        max_staleness=max_lag,
        routed_max_staleness=routed_max,
        mean_staleness=(lag_sum / total) if total > 0 else 0.0,
        stale_keys=tuple(stale[:32]),
    )


def select_sync_plan_keys(
    slot_versions: Mapping[str, int],
    have_map: Mapping[str, tuple[int, str]],
    *,
    want_all: bool,
    priority_keys: Iterable[str] | None = None,
    max_staleness_versions: int = 0,
    slot_updated_at: Mapping[str, float] | None = None,
    version_timestamps: Mapping[str, Mapping[int, float]] | None = None,
    now: float | None = None,
    max_staleness_seconds: float = 0.0,
    composer_id: int | None = None,
    sample_k: int = 0,
    fleet_size: int = 0,
    owner_of: Callable[[int, int], int] | None = None,
) -> tuple[list[str], int]:
    """Order and filter candidate keys for ``ExpertVersionLog.plan``.

    Returns ``(keys, deferred_count)``.
    - When ``max_staleness_versions <= 0`` and ``priority_keys is None``:
      matches legacy ordering exactly.
    - When ``max_staleness_versions > 0``:
      * Keys in ``priority_keys`` (routed + pinned experts) are included whenever
        ``slot_v > held_v`` (or missing).
      * When ``composer_id`` and contributor sampling (``sample_k > 0``, ``fleet_size > 1``)
        are provided, any key whose current relay version ``slot_v`` selects ``composer_id``
        into the evidence cohort (or whose owner is ``composer_id``) is automatically
        promoted to priority (lag-0) so the learner receives ``slot_v`` BEFORE computing
        evidence, even if the expert was cold and deferred on earlier folds.
      * Non-priority keys with a valid held version ``held_v >= 0`` are deferred
        while ``0 < slot_v - held_v < max_staleness_versions`` AND (if
        ``max_staleness_seconds > 0``) the staleness age is below
        ``max_staleness_seconds``; once either the version bound ``W`` OR the
        time bound ``T`` is reached, they are served immediately.
    """
    prio = set(str(k) for k in priority_keys) if priority_keys else set()
    w = max(0, int(max_staleness_versions))
    max_age_s = max(0.0, float(max_staleness_seconds))
    ref_now = time.time() if now is None else float(now)
    cid_opt = int(composer_id) if composer_id is not None else None
    sk = max(0, int(sample_k))
    n_fleet = max(0, int(fleet_size))
    check_cohort = cid_opt is not None and sk > 0 and n_fleet > 1
    if want_all:
        candidates = list(slot_versions.keys())
    else:
        candidates = [k for k in have_map if k in slot_versions]

    selected: list[str] = []
    deferred = 0
    for k in candidates:
        sv = int(slot_versions[k])
        held = have_map.get(k)
        is_prio = k in prio
        if not is_prio and (check_cohort or (cid_opt is not None and owner_of is not None)):
            if held is None or int(held[0]) < sv:
                m = _WIRE_KEY_RE.match(k)
                if m is not None:
                    l_idx, e_idx = int(m.group(1)), int(m.group(2))
                    owner_id = (
                        int(owner_of(l_idx, e_idx))
                        if owner_of is not None
                        else -1
                    )
                    if owner_id == cid_opt:
                        is_prio = True
                        prio.add(k)
                    elif check_cohort and hash_sample_cohort_member(
                        layer_ordinal=l_idx,
                        expert_id=e_idx,
                        base_version=sv,
                        composer_id=cid_opt,
                        owner_id=owner_id,
                        sample_k=sk,
                        fleet_size=n_fleet,
                    ):
                        is_prio = True
                        prio.add(k)
        if w > 0 and not is_prio and held is not None and held[0] >= 0:
            held_v = int(held[0])
            gap = sv - held_v
            # Epoch-aligned staleness flush: defer non-priority keys while within the
            # same W-version epoch (sv // w == held_v // w) and below max_staleness_seconds.
            # Crossing a W-aligned boundary (4, 8, 12, ...) flushes all cold learners onto
            # the SAME consolidated (k*W -> (k+1)*W) delta so relay cache hit rate -> ~100%.
            if 0 < gap < w and (sv // w) == (held_v // w):
                time_expired = False
                if max_age_s > 0.0:
                    # Measure real elapsed time since the OLDEST version the learner missed
                    # (held_v + 1), NOT the newest fold timestamp — otherwise subsequent folds
                    # reset the clock and allow up to (W - 1) * T real staleness (Review F4).
                    oldest_missed_ts = 0.0
                    if version_timestamps is not None:
                        vmap = version_timestamps.get(k)
                        if vmap:
                            first_missed = held_v + 1
                            ts_direct = float(vmap.get(first_missed, 0.0) or 0.0)
                            if ts_direct > 0.0:
                                oldest_missed_ts = ts_direct
                            else:
                                newer_ts = [
                                    float(ts)
                                    for ver, ts in vmap.items()
                                    if int(ver) > held_v and float(ts or 0.0) > 0.0
                                ]
                                if newer_ts:
                                    oldest_missed_ts = min(newer_ts)
                    if slot_updated_at is not None:
                        upd = float(slot_updated_at.get(k, 0.0) or 0.0)
                        if upd > 0.0:
                            oldest_missed_ts = (
                                min(oldest_missed_ts, upd) if oldest_missed_ts > 0.0 else upd
                            )
                    if oldest_missed_ts > 0.0 and (ref_now - oldest_missed_ts) >= max_age_s:
                        time_expired = True
                if not time_expired:
                    deferred += 1
                    continue
        selected.append(k)

    selected.sort(
        key=lambda k: (
            0 if k in prio else 1,
            -max(0, int(slot_versions[k]) - have_map.get(k, (-1, ""))[0]),
            k,
        )
    )
    return selected, deferred


def encode_priority_bitmap(priority_keys: Iterable[str]) -> tuple[str | None, list[str]]:
    """Pack ``moe{L}.expert{E}`` keys into a compact base64url bitmap (1,920 keys -> 329 B).

    Returns ``(bitmap_value_or_none, non_standard_keys)``.
    """
    coords: list[tuple[int, int]] = []
    other: list[str] = []
    max_l = -1
    max_e = -1
    for raw in priority_keys:
        k = str(raw).strip()
        if not k:
            continue
        m = _WIRE_KEY_RE.match(k)
        if m is None:
            other.append(k)
            continue
        l_idx, e_idx = int(m.group(1)), int(m.group(2))
        if l_idx > 4095 or e_idx > 65535:
            other.append(k)
            continue
        coords.append((l_idx, e_idx))
        if l_idx > max_l:
            max_l = l_idx
        if e_idx > max_e:
            max_e = e_idx
    if not coords:
        return None, sorted(set(other))
    n_layers = max_l + 1
    n_experts = max_e + 1
    total_bits = n_layers * n_experts
    if total_bits > 262144:
        return None, sorted({f"moe{l}.expert{e}" for l, e in coords} | set(other))
    buf = bytearray((total_bits + 7) // 8)
    for l_idx, e_idx in coords:
        bit = l_idx * n_experts + e_idx
        buf[bit >> 3] |= 1 << (bit & 7)
    b64 = base64.urlsafe_b64encode(bytes(buf)).decode("ascii").rstrip("=")
    return f"v1:{n_layers}x{n_experts}:{b64}", sorted(set(other))


def decode_priority_bitmap(value: str) -> set[str] | None:
    """Decode a ``v1:{L}x{E}:{base64url}`` priority bitmap back into wire keys."""
    if not value or not value.startswith("v1:"):
        return None
    parts = value.split(":", 2)
    if len(parts) != 3:
        return None
    dims = parts[1].split("x", 1)
    if len(dims) != 2:
        return None
    try:
        n_layers = int(dims[0])
        n_experts = int(dims[1])
    except ValueError:
        return None
    if n_layers <= 0 or n_experts <= 0 or n_layers > 4096 or n_experts > 65536:
        return None
    total_bits = n_layers * n_experts
    if total_bits > 262144:
        return None
    b64 = parts[2]
    pad = "=" * (-len(b64) % 4)
    try:
        raw = base64.urlsafe_b64decode(b64 + pad)
    except Exception:  # noqa: BLE001
        return None
    expected_bytes = (total_bits + 7) // 8
    if len(raw) != expected_bytes:
        return None
    out: set[str] = set()
    for byte_idx, byte_val in enumerate(raw):
        if byte_val == 0:
            continue
        base_bit = byte_idx << 3
        for bit_off in range(8):
            if byte_val & (1 << bit_off):
                bit = base_bit + bit_off
                if bit < total_bits:
                    l_idx, e_idx = divmod(bit, n_experts)
                    out.add(f"moe{l_idx}.expert{e_idx}")
    return out


def encode_sync_metadata(
    *,
    max_staleness_versions: int = 0,
    max_staleness_seconds: float = 0.0,
    priority_keys: Iterable[str] | None = None,
) -> list[tuple[str, str]]:
    """Encode optional EVL sync policy into compact gRPC metadata (< 1 KiB at 1,920 keys)."""
    md: list[tuple[str, str]] = []
    w = max(0, int(max_staleness_versions))
    if w > 0:
        md.append((META_MAX_STALENESS, str(w)))
    ts = max(0.0, float(max_staleness_seconds))
    if ts > 0.0:
        md.append((META_MAX_STALENESS_S, f"{ts:.3f}"))
    if priority_keys:
        bitmap, extra = encode_priority_bitmap(priority_keys)
        if bitmap:
            md.append((META_PRIORITY_BITMAP, bitmap))
        if extra:
            joined = ",".join(extra)
            if len(joined) <= _MAX_METADATA_FALLBACK_BYTES:
                md.append((META_PRIORITY_KEYS, joined))
    return md


def decode_sync_metadata(
    invocation_metadata: Sequence[tuple[str, str]] | None,
) -> tuple[int, set[str] | None]:
    """Decode optional EVL sync policy from incoming gRPC invocation metadata."""
    max_stale, _max_stale_s, prio = decode_sync_metadata_full(invocation_metadata)
    return max_stale, prio


def decode_sync_metadata_full(
    invocation_metadata: Sequence[tuple[str, str]] | None,
) -> tuple[int, float, set[str] | None]:
    """Decode ``(max_staleness_versions, max_staleness_seconds, priority_keys)`` from gRPC metadata."""
    if not invocation_metadata:
        return 0, 0.0, None
    max_stale = 0
    max_stale_s = 0.0
    prio: set[str] | None = None
    for k, v in invocation_metadata:
        lk = str(k).lower()
        if lk == META_MAX_STALENESS:
            try:
                max_stale = max(0, int(v))
            except (TypeError, ValueError):
                max_stale = 0
        elif lk == META_MAX_STALENESS_S:
            try:
                max_stale_s = max(0.0, float(v))
            except (TypeError, ValueError):
                max_stale_s = 0.0
        elif lk == META_PRIORITY_BITMAP and v:
            decoded = decode_priority_bitmap(str(v))
            if decoded is not None:
                prio = decoded if prio is None else (prio | decoded)
        elif lk == META_PRIORITY_KEYS and v:
            parts = [p.strip() for p in str(v).split(",") if p.strip()]
            if parts and len(parts) <= _MAX_METADATA_PRIORITY_KEYS:
                s_parts = set(parts)
                prio = s_parts if prio is None else (prio | s_parts)
    return max_stale, max_stale_s, prio


# ---------------------------------------------------------------------------
# Contributor evidence sampling & owner-side O(k) subsampling (W8 row 8.7)
# ---------------------------------------------------------------------------

def owner_max_contributors(
    policy: SealedExpertLanePolicy | Mapping[str, Any] | None = None,
) -> int:
    """Owner-side hard cap on non-owner peer contributors per expert fold.

    Read strictly from the sealed RunObject policy (default 0 = uncapped).
    """
    return int(_resolve_policy(policy).owner_max_contributors)


def _contributor_rank(layer_ordinal: int, expert_id: int, base_version: int, composer_id: int) -> int:
    seed = f"{int(layer_ordinal)}:{int(expert_id)}:{int(base_version)}:{int(composer_id)}".encode()
    return int.from_bytes(hashlib.blake2b(seed, digest_size=8).digest(), "big")


def hash_sample_cohort_member(
    *,
    layer_ordinal: int,
    expert_id: int,
    base_version: int,
    composer_id: int,
    owner_id: int,
    sample_k: int,
    fleet_size: int,
) -> bool:
    """O(1) deterministic dynamic-ID evidence sampling (works for arbitrary 31-bit composer IDs).

    - Owner ALWAYS participates (structural under ``owner_full_control_variate``).
    - Non-owner participates iff ``rank(layer, expert, base_version, composer_id) / 2^64 < k / (N - 1)``.
    - Unbiased, uniform across all dynamic IDs with zero pre-sealed roster enumeration,
      and rotates uniformly on every ``base_version`` advance.
    """
    if int(composer_id) == int(owner_id):
        return True
    k = int(sample_k)
    n = max(1, int(fleet_size))
    if k <= 0 or k >= n - 1:
        return True
    rank = _contributor_rank(layer_ordinal, expert_id, base_version, composer_id)
    threshold = int((k / float(max(1, n - 1))) * (1 << 64))
    return rank < threshold


def select_evidence_contributors(
    contributor_ids: Iterable[int],
    *,
    owner_id: int,
    layer_ordinal: int,
    expert_id: int,
    base_version: int,
    max_peers: int,
    min_clients_floor: int = 4,
) -> list[int]:
    """Deterministic owner-side contributor subsampler (order-invariant, O(k) fold bound).

    Always retains ``owner_id`` if present, plus at most
    ``max(max_peers, min_clients_floor - 1)`` peer contributors ranked by
    ``blake2b(layer:expert:base_version:composer_id)``. Keeping at least
    ``min_clients_floor`` total contributors guarantees 3x-median norm clipping
    remains active.
    """
    unique_ids = sorted({int(c) for c in contributor_ids})
    k = int(max_peers)
    if k <= 0:
        return unique_ids
    owner = int(owner_id)
    has_owner = owner in unique_ids
    peers = [c for c in unique_ids if c != owner]
    effective_k = max(k, max(0, int(min_clients_floor) - (1 if has_owner else 0)))
    if len(peers) <= effective_k:
        return unique_ids
    peers.sort(key=lambda c: (_contributor_rank(layer_ordinal, expert_id, base_version, c), c))
    chosen = peers[:effective_k]
    if has_owner:
        chosen.append(owner)
    chosen.sort()
    return chosen


def sampling_variance_summary(
    *,
    fleet_size: int,
    sample_k: int,
    adapter_rank: int = 32,
) -> dict[str, float]:
    """Analytical statistical effect of sampling ``k`` of ``N`` non-owner contributors.

    Sampling without replacement yields an unbiased mean estimator with finite-population
    variance factor ``(1 - k/N) / k`` relative to a single node's variance ``sigma^2``,
    and median standard error ``~1.253 * sigma / sqrt(k)``.
    """
    n = max(1, int(fleet_size))
    k = min(n, max(1, int(sample_k)))
    fpc = max(0.0, 1.0 - (k / float(n)))
    var_ratio_vs_single = fpc / float(k) if k < n else 0.0
    std_ratio_vs_single = math.sqrt(var_ratio_vs_single)
    median_se_factor = 1.2533141373155001 / math.sqrt(float(k))
    return {
        "fleet_size": float(n),
        "sample_k": float(k),
        "unbiased": 1.0,
        "variance_ratio_vs_single_node": var_ratio_vs_single,
        "std_ratio_vs_single_node": std_ratio_vs_single,
        "median_se_over_sigma": median_se_factor,
        "combined_adapter_rank": float((k + 1) * int(adapter_rank)),
    }
