"""Keep background CUDA work out of a graph capture.

`torch.cuda.graph` defaults to `capture_error_mode="global"`, under which a
CUDA action on ANY thread during capture invalidates the capture. The async
expert-state pipeline runs `MESH_STATE_PREPARE_WORKERS` threads issuing decode
and packing kernels continuously, so a mid-run re-capture (SWAX window change,
or `msa_phase_policy=evict_and_recapture`) races them and dies with:

    torch.AcceleratorError: CUDA error: operation failed due to a previous
    error during capture   [cudaErrorStreamCaptureInvalidated]

Measured 2026-08-02: this killed box-B at step ~460 and box-C at ~step 400, and
each death restarts that box from step 0, which is what desynchronises the
fleet and silently kills cross-box sync. It was previously misdiagnosed as a
hardware fault needing a reboot -- consistent with the evidence only because a
reboot re-rolls the race and captures cleanly at startup before the prepare
workers exist.

The fix is to make the two mutually exclusive rather than to relax CUDA's
safety check. `capture_error_mode="thread_local"` would silence the error, but
it silences it for threads we have NOT audited too, trading a loud crash for
possible silent corruption. Captures are rare and brief, so simply not doing
background CUDA during one costs almost nothing.

Shape: a shared/exclusive gate. Many `background()` holders, or one
`capture()`, never both. Capture waits for in-flight background work to drain,
then holds new entrants off until it finishes. If the drain times out the
capture is REFUSED (`CaptureGateDrainTimeout`) rather than performed invalid:
capturing over live background CUDA is exactly the failure this gate exists
to prevent, so the caller must fall back to eager execution for that step and
retry the capture later.
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
import time


class CaptureGateDrainTimeout(RuntimeError):
    """Background CUDA did not drain in time; the capture was refused.

    Raised with the gate fully released, so callers can run the step eagerly
    and retry the capture on a later step. Proceeding with the capture anyway
    (the pre-2026-08-08 behaviour) recreated the cudaErrorStreamCaptureInvalidated
    crash this gate was built to fix.
    """


class CaptureGate:
    """Shared/exclusive gate between graph capture and background CUDA."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._capturing = False
        self._background = 0
        # Re-entrancy is REQUIRED, not a convenience: a batched entry point
        # may call the per-item one. Without it, a capture that flips
        # `_capturing` between the outer and inner acquire deadlocks -- the
        # inner waits for the capture, the capture waits for the outer to
        # drain, forever.
        self._local = threading.local()
        self.metrics: dict[str, float] = {
            "capture_gate_captures": 0.0,
            "capture_gate_refusals": 0.0,
            "capture_gate_drain_ms": 0.0,
            "capture_gate_drain_timeouts": 0.0,
            "capture_gate_background_blocked": 0.0,
            "capture_gate_background_block_ms": 0.0,
        }

    @property
    def capturing(self) -> bool:
        with self._cond:
            return self._capturing

    @contextlib.contextmanager
    def capture(self, *, drain_timeout_s: float | None = None):
        """Exclusive. Drains background CUDA, then blocks it for the duration.

        Raises `CaptureGateDrainTimeout` -- with the gate fully released -- if
        in-flight background work does not drain within `drain_timeout_s`.
        Capturing anyway would BE the invalidation this gate exists to
        prevent; the caller runs the step eagerly and retries the capture on
        a later step instead.
        """
        if drain_timeout_s is None:
            drain_timeout_s = float(
                os.environ.get("MESH_CAPTURE_GATE_DRAIN_S", "30")
            )
        drain_timeout_s = float(drain_timeout_s)
        if not math.isfinite(drain_timeout_s) or drain_timeout_s <= 0.0:
            # inf overflows Condition.wait and would abandon `_capturing=True`
            # forever, wedging every background worker; refuse it up front.
            raise ValueError(
                "capture drain timeout must be finite and positive, got "
                f"{drain_timeout_s!r}"
            )
        started = time.perf_counter()
        with self._cond:
            # Another capture in flight: wait it out rather than interleave.
            while self._capturing:
                self._cond.wait(timeout=drain_timeout_s)
            self._capturing = True
            # From here `_capturing=True` must NEVER leak past an exception:
            # a leaked flag blocks every background worker forever.
            try:
                # Hold off NEW background work first, then drain what is in
                # flight, so a steady stream of arrivals cannot starve the
                # capture.
                drained = self._cond.wait_for(
                    lambda: self._background == 0,
                    timeout=drain_timeout_s,
                )
                self.metrics["capture_gate_drain_ms"] += (
                    time.perf_counter() - started
                ) * 1000.0
                if not drained:
                    # Refused attempts are NOT captures: count them apart so
                    # dashboards can alert on refusals without the success
                    # counter masking them.
                    self.metrics["capture_gate_drain_timeouts"] += 1.0
                    self.metrics["capture_gate_refusals"] += 1.0
                    raise CaptureGateDrainTimeout(
                        "background CUDA did not drain in "
                        f"{drain_timeout_s:.0f}s ({self._background} in "
                        "flight); refusing the capture -- run this step "
                        "eagerly and retry the capture later"
                    )
                self.metrics["capture_gate_captures"] += 1.0
            except BaseException:
                self._capturing = False
                self._cond.notify_all()
                raise
        try:
            yield
        finally:
            with self._cond:
                self._capturing = False
                self._cond.notify_all()

    @contextlib.contextmanager
    def background(self):
        """Shared, re-entrant per thread. Blocks while a capture is running."""
        depth = getattr(self._local, "depth", 0)
        if depth:
            # Already counted for this thread; a nested acquire must not wait.
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth -= 1
            return
        started = time.perf_counter()
        blocked = False
        with self._cond:
            while self._capturing:
                blocked = True
                self._cond.wait()
            self._background += 1
            if blocked:
                self.metrics["capture_gate_background_blocked"] += 1.0
                self.metrics["capture_gate_background_block_ms"] += (
                    time.perf_counter() - started
                ) * 1000.0
        self._local.depth = 1
        try:
            yield
        finally:
            self._local.depth = 0
            with self._cond:
                self._background -= 1
                if self._background == 0:
                    self._cond.notify_all()


# One gate per process: the capturing thread and the prepare workers live in
# the same process and share one CUDA context.
CAPTURE_GATE = CaptureGate()


def background_if_cuda(device):
    """`CAPTURE_GATE.background()` when `device` is a CUDA device, else no-op.

    For worker closures whose snapshots may live on either device: a
    CUDA-resident round issues kernels and event waits and must stand aside
    for a capture, while a CPU-resident round issues no CUDA and must NOT
    hold the gate -- the PX outer lane's gloo WAN rendezvous holds its worker
    thread for minutes, and a minutes-long background hold guarantees a
    capture drain timeout. Accepts a `torch.device` (or anything with a
    `.type` attribute) without importing torch here.

    Contract: one snapshot's device speaks for the whole round's tensors --
    valid because production fleets are device-homogeneous per process.
    """
    if getattr(device, "type", None) == "cuda":
        return CAPTURE_GATE.background()
    return contextlib.nullcontext()
