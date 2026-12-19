"""Relay cadence scaling by the MEASURED iteration period (PHASE_TRANSITION.md
2.8; WP F).

The trunk window stays H = 24 optimizer steps across the context ladder. The
relay's SECONDS constants (csrda commit deadline, LIVE_COMMIT_GRACE_S, the
never-born envelope, fold-readiness freshness limits, EVL / state clocks)
were sealed against a ~240 s boundary period (24 x ~10 s). At 131k the
period is ~600 s and every one of them is short again: the runaway-box
tombstone class returns (memory: runaway-box-tombstones-future-rounds,
csrda-catchup-gate-held-offers). Instead of re-sealing seconds per phase,
the relay scales them by

    factor = clamp(p50(step_s over fresh, non-transitioning boxes) / ref_step_s, 1, cap)

where ``ref_step_s`` is the sealed reference (``MESH_BACKBONE_CADENCE_REF_STEP_S``,
default 10 s: 240 s / H 24) and the p50 comes from the per-box heartbeats
(``step_s`` field, mesh/runtime/backbone/client.py). Hysteresis: the applied
factor moves only when the measured one differs by more than
``MESH_BACKBONE_CADENCE_HYSTERESIS`` (default 0.15, relative) AND has done so
for ``MESH_BACKBONE_CADENCE_SETTLE_S`` (default 120 s), so one slow boundary
cannot stretch the fleet's clocks and a mixed-phase overlap does not flap.
The factor never drops below 1.0 (the sealed values are the floor: they were
tuned to exceed the 4k period) and never exceeds ``MESH_BACKBONE_CADENCE_MAX``
(default 8.0).

Transition steps (2.7) are skipped: a box whose heartbeat carries a
``transitioning`` record contributes no samples while excused, and its first
``MESH_BACKBONE_CADENCE_REINIT_S`` after the transition ends are taken as its
new-phase estimate directly (no EMA blending with the old phase). During
overlap the p50 is taken over boxes, so half a fleet at 4x does not become a
4x envelope until it is the median; the per-node phase durations stay
separate (``node_periods``) for the admission clock's per-member due times.

Torch-free, lock-protected, clock-injectable.
"""
from __future__ import annotations

import math
import os
import statistics
import threading
import time
from typing import Any, Callable, Mapping

from mesh.runtime.transition_liveness import TransitionLedger, TransitionRecord

__all__ = ["CadenceEstimator", "cadence_env"]


def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name, "")
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    if math.isnan(value) or math.isinf(value) or value < minimum or value > maximum:
        return float(default)
    return value


def cadence_env(env: Mapping[str, str] | None = None) -> dict[str, float]:
    """The estimator's parameters from the environment (validated)."""
    saved = None
    if env is not None:
        saved = dict(os.environ)
        os.environ.update({k: str(v) for k, v in env.items()})
    try:
        return {
            "ref_step_s": _env_float("MESH_BACKBONE_CADENCE_REF_STEP_S", 10.0, minimum=0.1, maximum=3600.0),
            "hysteresis": _env_float("MESH_BACKBONE_CADENCE_HYSTERESIS", 0.15, minimum=0.0, maximum=1.0),
            "settle_s": _env_float("MESH_BACKBONE_CADENCE_SETTLE_S", 120.0, minimum=0.0, maximum=3600.0),
            "max_factor": _env_float("MESH_BACKBONE_CADENCE_MAX", 8.0, minimum=1.0, maximum=64.0),
            "fresh_s": _env_float("MESH_BACKBONE_CADENCE_FRESH_S", 600.0, minimum=1.0, maximum=7200.0),
            "reinit_s": _env_float("MESH_BACKBONE_CADENCE_REINIT_S", 300.0, minimum=0.0, maximum=3600.0),
            "enabled": _env_float("MESH_BACKBONE_CADENCE_SCALE", 1.0, minimum=0.0, maximum=1.0),
        }
    finally:
        if saved is not None:
            os.environ.clear()
            os.environ.update(saved)


class CadenceEstimator:
    def __init__(
        self,
        *,
        ref_step_s: float = 10.0,
        hysteresis: float = 0.15,
        settle_s: float = 120.0,
        max_factor: float = 8.0,
        fresh_s: float = 600.0,
        reinit_s: float = 300.0,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        if not ref_step_s > 0.0:
            raise ValueError("ref_step_s must be positive")
        if not 0.0 <= hysteresis <= 1.0:
            raise ValueError("hysteresis must be in [0, 1]")
        if not max_factor >= 1.0:
            raise ValueError("max_factor must be >= 1")
        self.ref_step_s = float(ref_step_s)
        self.hysteresis = float(hysteresis)
        self.settle_s = float(settle_s)
        self.max_factor = float(max_factor)
        self.fresh_s = float(fresh_s)
        self.reinit_s = float(reinit_s)
        self.enabled = bool(enabled)
        self.clock = clock
        self.wall = wall
        self._lock = threading.Lock()
        self._reports: dict[int, tuple[float, float]] = {}    # node -> (step_s, at)
        self._applied = 1.0
        self._candidate: float | None = None
        self._candidate_since: float | None = None
        self.transitions = TransitionLedger()
        self.samples_skipped = 0
        self.factor_changes = 0

    @classmethod
    def from_env(cls, **overrides: Any) -> "CadenceEstimator":
        params = cadence_env()
        enabled = params.pop("enabled") >= 0.5
        params.update(overrides)
        return cls(enabled=enabled, **params)

    # -- feed ---------------------------------------------------------------
    def note_heartbeat(self, node: int, *, step_s: float | None, transitioning: Mapping[str, Any] | TransitionRecord | None,
                       now: float | None = None) -> None:
        """One box heartbeat: its measured step period (None/<=0 = unreported)
        and its transition record (None = not transitioning)."""
        now = self.clock() if now is None else float(now)
        wall_now = self.wall()
        node = int(node)
        record = None
        if transitioning is not None:
            try:
                record = transitioning if isinstance(transitioning, TransitionRecord) else TransitionRecord.from_payload(transitioning)
            except (KeyError, TypeError, ValueError):
                record = None
        with self._lock:
            self.transitions.note(node, record, now=wall_now)
            if record is not None and record.excused(wall_now):
                # Transition steps are skipped (2.7): the box's period is
                # meaningless while it rebuilds, and its stale sample must
                # not linger either.
                self._reports.pop(node, None)
                self.samples_skipped += 1
                return
            if step_s is None or not (float(step_s) > 0.0) or math.isinf(float(step_s)):
                return
            self._reports[node] = (float(step_s), now)
            self._recompute(now)

    def note_transition_end(self, node: int, now: float | None = None) -> None:
        with self._lock:
            self.transitions.clear(int(node), now=self.wall())

    # -- estimate ----------------------------------------------------------------
    def node_periods(self, now: float | None = None) -> dict[int, float]:
        """Fresh per-node step periods (transitioning nodes excluded): the
        admission clock's per-member due times during overlap (3.13)."""
        now = self.clock() if now is None else float(now)
        wall_now = self.wall()
        with self._lock:
            return {n: s for n, (s, at) in self._reports.items()
                    if now - at <= self.fresh_s and not self.transitions.excused(n, wall_now)}

    def fleet_p50(self, now: float | None = None) -> float | None:
        vals = list(self.node_periods(now).values())
        return float(statistics.median(vals)) if vals else None

    def _recompute(self, now: float) -> None:
        """Caller holds the lock. Hysteresis on the APPLIED factor: a new
        candidate must differ by > hysteresis and persist for settle_s."""
        wall_now = self.wall()
        vals = [s for n, (s, at) in self._reports.items()
                if now - at <= self.fresh_s and not self.transitions.excused(n, wall_now)]
        if not vals:
            return
        measured = float(statistics.median(vals)) / self.ref_step_s
        measured = min(max(1.0, measured), self.max_factor)
        if abs(measured - self._applied) <= self.hysteresis * max(1.0, self._applied):
            self._candidate = None
            self._candidate_since = None
            return
        if self._candidate is None or abs(measured - self._candidate) > self.hysteresis * max(1.0, self._candidate):
            self._candidate = measured
            self._candidate_since = now
            if self.settle_s > 0.0:
                return
        if self._candidate_since is not None and now - self._candidate_since >= self.settle_s:
            self._applied = float(self._candidate)
            self._candidate = None
            self._candidate_since = None
            self.factor_changes += 1

    def factor(self, now: float | None = None) -> float:
        """The applied scale factor (>= 1.0; 1.0 when disabled or unfed)."""
        if not self.enabled:
            return 1.0
        with self._lock:
            return float(self._applied)

    def scaled(self, seconds: float, now: float | None = None) -> float:
        """``seconds`` x the applied factor (the sealed value is the floor)."""
        return float(seconds) * self.factor(now)

    def poke(self, now: float | None = None) -> float:
        """Advance a pending candidate's settle clock without a new sample
        (a quiet fleet must still be able to settle)."""
        now = self.clock() if now is None else float(now)
        with self._lock:
            self._recompute(now)
            return float(self._applied) if self.enabled else 1.0

    # -- liveness views -------------------------------------------------------------
    def excused(self, node: int) -> bool:
        with self._lock:
            return self.transitions.excused(int(node), self.wall())

    def excused_nodes(self) -> set[int]:
        with self._lock:
            return self.transitions.excused_nodes(self.wall())

    def expired_transitions(self) -> dict[int, TransitionRecord]:
        with self._lock:
            return self.transitions.expired(self.wall())

    def snapshot(self) -> dict[str, Any]:
        now = self.clock()
        with self._lock:
            wall_now = self.wall()
            fresh = {n: s for n, (s, at) in self._reports.items() if now - at <= self.fresh_s}
            live = [s for n, s in fresh.items() if not self.transitions.excused(n, wall_now)]
            return {
                "enabled": self.enabled, "ref_step_s": self.ref_step_s, "factor": float(self._applied) if self.enabled else 1.0,
                "candidate": self._candidate, "candidate_age_s": (now - self._candidate_since) if self._candidate_since else None,
                "fleet_p50_step_s": float(statistics.median(live)) if live else None,
                "reporting": len(fresh), "excused": sorted(self.transitions.excused_nodes(wall_now)),
                "expired": sorted(self.transitions.expired(wall_now)), "samples_skipped": self.samples_skipped,
                "factor_changes": self.factor_changes, "transitions": self.transitions.snapshot(wall_now),
            }
