"""Owner-master landing lane: the host side of the owner's per-step
full-rank optimizer, off the training thread.

Why (owner-box MFU, 2026-09-05): an owner box (MESH_PX_NODE_WEIGHT=1)
holds the fp32 masters of the experts it owns in PINNED HOST memory
(MESH_OFFLOAD_OWNER_MASTER_DEVICE=cpu) and its Muon momentum next to
them (MESH_FEDERATED_RELORA_OWNER_MUON_STATE_DEVICE=master). Every
training step, `FederatedReLoRAAdamW._step_owner_full_muon` then ran,
per MoE layer and projection, ON THE TRAINING THREAD:

  host gather of the int8 momentum rows -> pageable H2D (host-synchronous)
  -> dequant + Newton-Schulz on the GPU -> bf16 update D2H into a fresh
  pageable tensor (host-synchronous) -> event sync -> fp32 masters
  `_foreach_mul_`/`_foreach_add_` on the CPU -> MESH_MASTER_AUDIT read
  pass -> int8 momentum D2H (host-synchronous) -> `index_copy_` on the CPU.

At the 7b8 geometry (32 MoE layers, 1-2 owned experts per layer per rank)
the data is small (~360 MB fp32 masters per rank) but the sequence is
~10 host<->device synchronizations per (layer, projection) plus CPU
memory passes, serialized on the training thread: 0.8-1.0 s per step on
every rank of the box (py-spy, n0 rank 0-7, 2026-09-05), which the
AccumAligner converts into ~half the learners' micro-batches per step
(owner MFU 0.29-0.42 vs learner 0.64-0.71). GPU canary (round two, 8x5090):
owner_ms 7642 -> 229, step 15.4 s -> 7.9 s, MFU 0.28 -> 0.55.

What this lane does: the training thread keeps ONLY stream-ordered GPU
work and asynchronous copies between the GPU and pinned host buffers and
hands the host landing (the master update, audit, sparse momentum
scatter) to ONE worker thread. The worker runs the same CPU tensor ops as
the synchronous path, in the same order, on the same bytes -- the folded
result is bit-identical (tests/test_federated_relora_owner_lane.py).

CUDA-graph safety (canary smoke-control-51f6, 2026-09-05): the trainer
captures its micro-forward with `capture_error_mode="global"`, under which
a CUDA action on ANY thread -- a `cudaEventSynchronize` included --
invalidates the capture (`cudaErrorStreamCaptureInvalidated`). The first
cut of this lane waited on a CUDA event from the worker and killed every
rank at the step-2 capture. Hence:

  * THE WORKER NEVER TOUCHES CUDA. A job is submitted with a host-side
    `threading.Event`; the TRAINING thread synchronizes its own CUDA event
    (outside any capture, at the end of `FederatedReLoRAAdamW.step`) and
    only then `release()`s the job. Everything the worker reads is pinned
    host memory the DMA engine finished writing before the release.
  * Every landing runs under `CAPTURE_GATE.background()` (the process-wide
    shared/exclusive gate captures take exclusively): a capture drains an
    in-flight landing first and holds new ones off until it finishes.
  * `drain()` / `wait_runtime()` refuse (raise) instead of deadlocking when
    an unreleased job sits ahead of the awaited one in the FIFO, or while
    a capture holds the gate.

Failure contract (Review round two, #3): a landing failure is FATAL AND
FENCED. The worker records the error, POISONS the lane and stops; the
failed job is never marked complete, nothing behind it runs, and every
later `submit` / `wait_runtime` / `drain` on the training thread raises
`OwnerMasterLaneFailed` -- the optimizer checks before it mutates any
state for the next layer and fences the device (`torch.cuda.synchronize`)
before re-raising, so a torn master is never silently trained on and no
DMA is left in flight against the staging buffers. A bounded drain that
times out (`close`, integration fences) poisons the lane the same way.

Coherence contract (what "no dropped / double-applied evidence" means
here): masters and owner optimizer state are consumed by the FOLD
(`stage_owner_full_target` / `_apply_owner_delta` / `_requantize_item` /
`_canonical_carry_row`), by checkpoints (`state_dict`), by the checkpoint
expert export (moe_offload exporters), by owner adoption commits/rebinds,
by the coordinator's anchor snapshot and -- explicitly -- before every
CUDA-graph capture (`pre_capture_fence`). Every one of those drains the
lane first (`FederatedReLoRAAdamW.drain_owner_lane` or the
`state.owner_master_fence` hook), so a reader never sees a master with a
step still in flight. The NEXT step's owner step for a layer waits for
that layer's previous job (`wait_runtime`), released a full step earlier.
Jobs land in FIFO order.

Selected by MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1 at optimizer
construction (mesh/model/federated_relora.py); this module reads no env
so tests drive it directly.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

__all__ = [
    "OwnerMasterLane",
    "OwnerMasterLaneClosed",
    "OwnerMasterLaneFailed",
    "OwnerMasterLaneMisuse",
    "OwnerMasterLaneTimeout",
]


class OwnerMasterLaneClosed(RuntimeError):
    """submit() after close()."""


class OwnerMasterLaneMisuse(RuntimeError):
    """A wait that would deadlock: an unreleased job ahead in the FIFO, or a
    capture in flight."""


class OwnerMasterLaneTimeout(RuntimeError):
    """A bounded drain did not land everything in time (lane poisoned)."""


class OwnerMasterLaneFailed(RuntimeError):
    """The lane is poisoned: a landing failed or a bounded wait timed out.
    Raised on the training thread by every later submit / wait / drain."""


@dataclass
class _Job:
    runtime_key: int
    land: Callable[[], None]
    ready: threading.Event | None  # host signal: GPU-side copies landed
    submitted_at: float = field(default_factory=time.perf_counter)
    released: bool = False


class OwnerMasterLane:
    """One persistent worker; FIFO of per-layer landing jobs.

    Training-thread API:
      submit(runtime_key, land, ready=None) -- queue a landing; returns at
                                once. With ``ready`` (a threading.Event)
                                the job waits for `release()`.
      release(job) / release_all() -- host-side go signal (call AFTER the
                                training thread synchronized its CUDA
                                event; the worker never does).
      raise_if_failed()         -- raise if the lane is poisoned
      wait_runtime(runtime_key) -- block until that layer's jobs landed
      drain(timeout_s=None)     -- block until every job landed
      poison(reason)            -- mark the lane failed (external fault)
      close(timeout_s)
    """

    def __init__(self, *, name: str = "relora-owner-lane", capture_gate=None) -> None:
        if capture_gate is None:
            from mesh.runtime.capture_gate import CAPTURE_GATE

            capture_gate = CAPTURE_GATE
        self._capture_gate = capture_gate
        self._cv = threading.Condition(threading.Lock())
        self._queue: deque[_Job] = deque()
        self._inflight: _Job | None = None
        self._unreleased: deque[_Job] = deque()
        self._pending_by_runtime: dict[int, int] = {}
        self._pending_total = 0
        self._closed = False
        self._poisoned = False
        self._errors: list[BaseException] = []
        self._failure_surfaced = False
        self.metrics: dict[str, float] = {
            "owner_lane_submits": 0.0,
            "owner_lane_landed": 0.0,
            "owner_lane_land_ms": 0.0,  # worker wall per job (cumulative)
            "owner_lane_release_wait_ms": 0.0,  # worker blocked on release()
            "owner_lane_gate_wait_ms": 0.0,  # worker blocked behind a capture
            "owner_lane_wait_ms": 0.0,  # training thread blocked (wait/drain)
            "owner_lane_waits": 0.0,  # wait_runtime/drain calls that blocked
            "owner_lane_drains": 0.0,
            "owner_lane_errors": 0.0,
            "owner_lane_poisoned": 0.0,
            "owner_lane_queue_max": 0.0,
            "owner_lane_close_timeouts": 0.0,
        }
        # Most recent figures for the optimizer's per-step metrics row.
        self.last_land_ms = 0.0
        self.last_release_wait_ms = 0.0
        self.last_wait_ms = 0.0
        self._thread = _mesh_threads.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ---- worker -----------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closed and not self._poisoned:
                    self._cv.wait()
                if not self._queue or self._poisoned:
                    return
                job = self._queue.popleft()
                self._inflight = job
            if not self._execute(job):
                # Fatal: the failed job stays pending, nothing behind it
                # runs, the training thread raises at its next touch.
                return

    def _execute(self, job: _Job) -> bool:
        t0 = time.perf_counter()
        release_ms = 0.0
        gate_ms = 0.0
        try:
            if job.ready is not None:
                # Host-only wait: the training thread sets this after ITS
                # CUDA event synchronized. No CUDA API on this thread, ever.
                while not job.ready.wait(0.25):
                    with self._cv:
                        if self._poisoned:
                            return False
                release_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            with self._capture_gate.background():
                gate_ms = (time.perf_counter() - t1) * 1000.0
                job.land()
        except BaseException as err:  # noqa: BLE001 - surfaced on the trainer
            # b129 OOM RCA: the lane keeps its errors until the trainer
            # surfaces them; their frames must not keep the landing's master
            # tensors (job.land's locals) alive. Tracebacks stay printable.
            from mesh.runtime.async_expert_state import detach_exception_frames

            detach_exception_frames(err)
            job = None
            with self._cv:
                self._errors.append(err)
                self.metrics["owner_lane_errors"] += 1.0
                self._poison_locked()
            return False
        finally:
            land_ms = (time.perf_counter() - t0) * 1000.0
            with self._cv:
                self.last_land_ms = land_ms
                self.last_release_wait_ms = release_ms
                self.metrics["owner_lane_land_ms"] += land_ms
                self.metrics["owner_lane_release_wait_ms"] += release_ms
                self.metrics["owner_lane_gate_wait_ms"] += gate_ms
        with self._cv:
            self.metrics["owner_lane_landed"] += 1.0
            left = self._pending_by_runtime.get(job.runtime_key, 1) - 1
            if left <= 0:
                self._pending_by_runtime.pop(job.runtime_key, None)
            else:
                self._pending_by_runtime[job.runtime_key] = left
            self._pending_total -= 1
            self._inflight = None
            self._cv.notify_all()
        return True

    # ---- training thread --------------------------------------------------
    @property
    def pending(self) -> int:
        with self._cv:
            return int(self._pending_total)

    @property
    def unreleased(self) -> int:
        with self._cv:
            return len(self._unreleased)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def poisoned(self) -> bool:
        with self._cv:
            return self._poisoned

    def _poison_locked(self) -> None:
        if not self._poisoned:
            self._poisoned = True
            self.metrics["owner_lane_poisoned"] += 1.0
        self._cv.notify_all()

    def poison(self, reason: str, *, surfaced: bool = False) -> None:
        """Mark the lane failed from outside (a CUDA fence that raised or
        timed out on the training thread). ``surfaced`` = the caller is
        raising this failure itself right now. Idempotent."""
        with self._cv:
            self._errors.append(OwnerMasterLaneFailed(reason))
            if surfaced:
                self._failure_surfaced = True
            self._poison_locked()

    def _raise_if_failed_locked(self) -> None:
        if not self._poisoned:
            return
        first = self._errors[0] if self._errors else None
        detail = repr(first) if first is not None else "poisoned"
        error = OwnerMasterLaneFailed(
            f"owner master lane failed ({self._pending_total} landing(s) "
            f"never completed): {detail}"
        )
        if len(self._errors) > 1 and hasattr(error, "add_note"):
            error.add_note(
                f"{len(self._errors) - 1} further failure(s): "
                + "; ".join(repr(e) for e in self._errors[1:])
            )
        self._failure_surfaced = True
        raise error from first

    def raise_if_failed(self) -> None:
        with self._cv:
            self._raise_if_failed_locked()

    def submit(
        self,
        *,
        runtime_key: int,
        land: Callable[[], None],
        ready: threading.Event | None = None,
    ) -> _Job:
        """Queue one landing. With ``ready`` the worker waits for
        `release(job)` (host signal) before landing. Raises
        OwnerMasterLaneFailed on a poisoned lane. Returns the job token."""
        with self._cv:
            if self._closed:
                raise OwnerMasterLaneClosed("owner master lane is closed")
            self._raise_if_failed_locked()
            job = _Job(runtime_key=int(runtime_key), land=land, ready=ready)
            if ready is None:
                job.released = True
            else:
                self._unreleased.append(job)
            self._queue.append(job)
            self._pending_by_runtime[int(runtime_key)] = (
                self._pending_by_runtime.get(int(runtime_key), 0) + 1
            )
            self._pending_total += 1
            self.metrics["owner_lane_submits"] += 1.0
            self.metrics["owner_lane_queue_max"] = max(
                self.metrics["owner_lane_queue_max"], float(self._pending_total)
            )
            self._cv.notify()
        return job

    def release(self, job: _Job) -> None:
        """Host go-signal for one job (its GPU-side copies are complete)."""
        with self._cv:
            if job.released:
                return
            job.released = True
            try:
                self._unreleased.remove(job)
            except ValueError:
                pass
        if job.ready is not None:
            job.ready.set()

    def release_all(self) -> int:
        """Release every unreleased job in submission order; returns how many."""
        with self._cv:
            jobs = list(self._unreleased)
            self._unreleased.clear()
            for job in jobs:
                job.released = True
        for job in jobs:
            if job.ready is not None:
                job.ready.set()
        return len(jobs)

    def _fifo_locked(self) -> list[_Job]:
        return ([self._inflight] if self._inflight is not None else []) + list(
            self._queue
        )

    def _refuse_deadlock_locked(self, *, runtime_key: int | None) -> None:
        """FIFO rule (Review round two, #5): the awaited job cannot land while
        ANY unreleased job sits at or ahead of it in execution order."""
        fifo = self._fifo_locked()
        if runtime_key is None:
            horizon = len(fifo)
        else:
            horizon = 0
            for index, job in enumerate(fifo):
                if job.runtime_key == int(runtime_key):
                    horizon = index + 1
        stuck = [job for job in fifo[:horizon] if not job.released]
        if stuck:
            raise OwnerMasterLaneMisuse(
                f"owner master lane wait would deadlock behind {len(stuck)} "
                "unreleased job(s) ahead in the FIFO: release (after the "
                "training thread's CUDA event sync) first"
            )
        if getattr(self._capture_gate, "capturing", False):
            raise OwnerMasterLaneMisuse(
                "owner master lane wait inside a CUDA graph capture: the "
                "landing is gated behind the capture and would deadlock"
            )

    def wait_runtime(self, runtime_key: int) -> float:
        """Block until every queued job for ``runtime_key`` landed; returns
        the milliseconds blocked. Raises OwnerMasterLaneFailed on a
        poisoned lane (immediately, also while waiting)."""
        t0 = time.perf_counter()
        with self._cv:
            self._raise_if_failed_locked()
            if self._pending_by_runtime.get(int(runtime_key), 0) > 0:
                self._refuse_deadlock_locked(runtime_key=int(runtime_key))
            blocked = self._pending_by_runtime.get(int(runtime_key), 0) > 0
            while (
                self._pending_by_runtime.get(int(runtime_key), 0) > 0
                and not self._poisoned
            ):
                self._cv.wait()
            self._raise_if_failed_locked()
        waited = (time.perf_counter() - t0) * 1000.0
        self.last_wait_ms = waited
        with self._cv:
            self.metrics["owner_lane_wait_ms"] += waited
            if blocked:
                self.metrics["owner_lane_waits"] += 1.0
        return waited

    def drain(self, *, timeout_s: float | None = None) -> float:
        """Block until every queued job landed; returns the milliseconds
        blocked. Cheap no-op when nothing is pending. Raises
        OwnerMasterLaneFailed on a poisoned lane. With ``timeout_s`` a
        wait that runs out POISONS the lane and raises
        OwnerMasterLaneTimeout (nothing may read the masters after that
        without seeing the failure)."""
        t0 = time.perf_counter()
        with self._cv:
            self._raise_if_failed_locked()
            if self._pending_total > 0:
                self._refuse_deadlock_locked(runtime_key=None)
            blocked = self._pending_total > 0
            if timeout_s is None:
                while self._pending_total > 0 and not self._poisoned:
                    self._cv.wait()
            else:
                deadline = t0 + float(timeout_s)
                while self._pending_total > 0 and not self._poisoned:
                    left = deadline - time.perf_counter()
                    if left <= 0.0:
                        self._errors.append(
                            OwnerMasterLaneTimeout(
                                f"{self._pending_total} owner-lane landing(s) "
                                f"still pending after {float(timeout_s):.1f}s"
                            )
                        )
                        self._poison_locked()
                        self._failure_surfaced = True
                        raise OwnerMasterLaneTimeout(
                            f"{self._pending_total} owner-lane landing(s) still "
                            f"pending after {float(timeout_s):.1f}s; lane poisoned"
                        )
                    self._cv.wait(timeout=left)
            self._raise_if_failed_locked()
        waited = (time.perf_counter() - t0) * 1000.0
        with self._cv:
            self.metrics["owner_lane_drains"] += 1.0
            self.metrics["owner_lane_wait_ms"] += waited
            if blocked:
                self.metrics["owner_lane_waits"] += 1.0
        return waited

    def close(self, timeout_s: float = 60.0) -> None:
        """Land everything still queued, bounded by ``timeout_s`` (a wedged
        landing poisons the lane and is abandoned rather than hanging
        teardown), then stop the worker. Idempotent. A landing failure
        that was NOT yet surfaced on the training thread propagates after
        the worker is stopped; one already raised earlier is only logged."""
        if self._closed and not self._thread.is_alive():
            return
        t0 = time.perf_counter()
        with self._cv:
            surfaced_before = self._failure_surfaced
        failure: BaseException | None = None
        try:
            self.release_all()
            try:
                self.drain(timeout_s=timeout_s)
            except OwnerMasterLaneTimeout as err:
                print(f"[owner-lane] close: {err}; abandoning the worker", flush=True)
            except OwnerMasterLaneFailed as err:
                if surfaced_before:
                    print(f"[owner-lane] close: {err}", flush=True)
                else:
                    failure = err
        finally:
            with self._cv:
                if self._pending_total > 0 and not self._closed:
                    # Abandoning pending work (timed out now, or already
                    # poisoned with landings outstanding).
                    self.metrics["owner_lane_close_timeouts"] += 1.0
                self._closed = True
                self._cv.notify_all()
            self._thread.join(timeout=max(0.0, timeout_s - (time.perf_counter() - t0)))
        if failure is not None:
            raise failure
