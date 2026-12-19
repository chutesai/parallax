"""Low-overhead per-phase wall-clock timer for native training steps.

Tracks nanosecond wall durations for each phase of a training step and
emits a ``phase_s`` dict whose entries sum to ``step_s``.

CUDA synchronization is OFF by default so timing adds no device stalls
(<0.1% overhead). Set ``MESH_STEP_PHASE_CUDA_SYNC=1`` to bracket CUDA
phases with ``torch.cuda.synchronize()`` for exact GPU attribution.
"""
from __future__ import annotations

import os
import time
from typing import Any

PHASE_NAMES: tuple[str, ...] = (
    "host_turn_rpc",
    "exec_pre_guards",
    "permission_check",
    "data_fetch",
    "forward",
    "backward",
    "mem_reclaim",
    "optimizer",
    "exec_post_guards",
    "trunk_offer_build",
    "trunk_poll_install",
    "fold",
    "journal_verify",
    "journal_fsync",
    "expert_sync",
    "exec_publish",
    "checkpoint",
    "logging",
    "other",
)

_MEASURED_PHASES: tuple[str, ...] = PHASE_NAMES[:-1]
_SYNC_ENV = "MESH_STEP_PHASE_CUDA_SYNC"
_TRUTHY = frozenset(("1", "true", "yes", "on"))


def cuda_sync_enabled() -> bool:
    """Return True when exact CUDA phase attribution is explicitly requested."""
    val = os.environ.get(_SYNC_ENV)
    return bool(val) and val.strip().lower() in _TRUTHY


class StepPhaseTimer:
    """Accumulates per-phase nanosecond wall times for one training step."""

    __slots__ = ("_cuda", "_sync_fn", "_acc_ns", "_window_start_ns", "_sync_active")

    def __init__(self, *, cuda: bool = False) -> None:
        self._cuda = bool(cuda)
        self._sync_fn: Any = None
        self._acc_ns: dict[str, int] = {name: 0 for name in _MEASURED_PHASES}
        self._window_start_ns: int | None = None
        self._sync_active: bool = False

    def _maybe_sync(self, cuda_phase: bool) -> None:
        if not (cuda_phase and self._cuda and self._sync_active):
            return
        fn = self._sync_fn
        if fn is None:
            import torch

            if torch.cuda.is_available():
                fn = torch.cuda.synchronize
            else:
                self._cuda = False
                return
            self._sync_fn = fn
        fn()

    def begin_step(self) -> None:
        """Start the step wall clock if not already running; refresh CUDA sync flag."""
        self._sync_active = self._cuda and cuda_sync_enabled()
        if self._window_start_ns is None:
            self._window_start_ns = time.perf_counter_ns()

    def start(self, *, cuda: bool = False) -> int:
        """Mark the start of a phase and return a nanosecond timestamp."""
        self._maybe_sync(cuda)
        return time.perf_counter_ns()

    def stop(self, phase: str, t0_ns: int, *, cuda: bool = False) -> int:
        """Stop a phase, accumulate its elapsed ns, and return elapsed ns."""
        dt = self.elapsed_ns(t0_ns, cuda=cuda)
        if dt > 0:
            self._acc_ns[phase] += dt
        return dt

    def elapsed_ns(self, t0_ns: int, *, cuda: bool = False) -> int:
        """Return elapsed ns since ``t0_ns``, syncing CUDA only if requested."""
        self._maybe_sync(cuda)
        dt = time.perf_counter_ns() - t0_ns
        return dt if dt > 0 else 0

    def add_ns(self, phase: str, dt_ns: int) -> None:
        """Add an already-measured nanosecond duration to ``phase``."""
        if dt_ns > 0:
            self._acc_ns[phase] += int(dt_ns)

    def reset_accumulators(self) -> None:
        """Clear accumulated phase durations without moving the step window."""
        for name in _MEASURED_PHASES:
            self._acc_ns[name] = 0

    def finish_step(self) -> tuple[float, dict[str, float]]:
        """Close the current step window and return ``(step_s, phase_s)``.

        Advances the window start continuously to ``now_ns`` so any inter-step
        work before the next step is accounted in the next step's ``other``.
        Guarantees every entry in ``phase_s`` is >= 0.0 and
        ``round(sum(phase_s.values()), 6) == step_s``.
        """
        now_ns = time.perf_counter_ns()
        start_ns = self._window_start_ns
        if start_ns is None:
            start_ns = now_ns
        total_ns = max(1_000, now_ns - start_ns)
        self._window_start_ns = now_ns

        phase_s: dict[str, float] = {}
        measured_sum = 0.0
        for name in _MEASURED_PHASES:
            val = round(self._acc_ns[name] * 1e-9, 6)
            phase_s[name] = val
            measured_sum += val
            self._acc_ns[name] = 0

        measured_sum = round(measured_sum, 6)
        raw_step_s = round(total_ns * 1e-9, 6)
        if raw_step_s < measured_sum:
            step_s = measured_sum
            phase_s["other"] = 0.0
        else:
            step_s = raw_step_s
            phase_s["other"] = round(step_s - measured_sum, 6)
        return step_s, phase_s
