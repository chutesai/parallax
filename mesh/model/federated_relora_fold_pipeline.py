"""Bounded background fold pipeline: the owner fold's TAIL off the training thread.

Where the owner fold's training-thread time goes (P2 rescue, gen 51fb20260913b118,
rank-0 jsonl of owner n0 over 3,000 steps, 2026-09-14):

  relora_async_poll_fold_ms   mean 32 ms/step, p50 6, p90 12, p99 1174, max 1696 ms;
                              58 of 3,000 steps above 500 ms, in clusters of 2-4 steps
                              every ~130 steps (the fold cadence). Learner: 3 ms mean.
  relora_owner_lane_wait_ms   0 (the owner-master Muon step already lands on the
                              OwnerMasterLane worker; landing ~400 ms/step, never waited on)
  relora_async_poll_capture   680 ms/step on EVERY box (owner and learner alike): the
                              evidence capture, 11% of the 6.3 s step -- outside this module.

So the owner-specific training-thread cost is the fold poll: cheap on average, 1-1.7 s
stalls on fold steps. The fold (`FederatedReLoRAAsyncBridge.commit_evidence_cohort`) is
admission (inbox rows, checksums, lineage; Python) -> factor-row decode + aggregation
(device) -> master apply + anchor settle (CPU masters, transactional) -> TAIL: requantize
the master to ternary codes + alphas, encode the state patch (codec + checksum). Only the
tail is pure and separable; the apply/settle must stay transactional on the training
thread and the artifact issuance/lineage bookkeeping stays there too (commit).

Contract (mirrors mesh/model/federated_relora_owner_lane.py):

  * ONE worker thread, FIFO. The training thread submits a job = (key, base_version,
    compute) and gets a ticket; `compute` runs CPU-only tensor ops on SNAPSHOTS taken by
    the training thread (the worker never reads live masters and never touches CUDA, so
    CUDA-graph captures are unaffected; an optional gate context is still honoured).
  * IMMUTABLE VERSIONS: a job carries the base version it folds from. At commit the caller
    re-checks the live base (`live_base_of(key)`); a moved base makes the result STALE and
    it is discarded with a logged reason (the fold's reservation is released by the
    caller). A result is never applied twice: `take()` hands each ticket out once.
  * BOUNDED STALENESS: `max_age_steps` (default 2 fold cadences). A job whose result is
    not committed within that many steps of its submission is discarded as stale.
  * FAILURE = SYNCHRONOUS FALLBACK, LOUDLY: a worker exception poisons the pipeline; the
    failed job and every job behind it are reported as errors, `enabled` turns False and
    the caller (controller) folds synchronously from then on, logging the reason once.
  * `drain(timeout_s)` blocks until every submitted job finished computing (checkpoints,
    terminal exports); `close()` drains best-effort and stops the worker.

Selected by MESH_FEDERATED_RELORA_FOLD_PIPELINE=1 at controller construction
(mesh/model/federated_relora_controller.py); this module reads no env so tests drive it.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = [
    "FoldPipeline",
    "FoldPipelineClosed",
    "FoldPipelineFailed",
    "FoldTicket",
    "FoldOutcome",
]


class FoldPipelineClosed(RuntimeError):
    """submit() after close()."""


class FoldPipelineFailed(RuntimeError):
    """The pipeline is poisoned (a worker job raised); every later submit raises."""


@dataclass(eq=False)
class FoldTicket:
    key: Any
    base_version: int
    submitted_step: int
    sequence: int
    submitted_at: float = field(default_factory=time.perf_counter)
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None
    finished_at: float | None = None
    started_at: float | None = None      # compute start on the worker (the wall bound counts from here)
    started_step: int | None = None      # first take() step that saw it started (the step-age bound counts from here)
    worker_ms: float = 0.0

    @property
    def ready(self) -> bool:
        return self.done.is_set()


@dataclass(frozen=True)
class FoldOutcome:
    """What `take()` hands the caller for one ticket."""

    ticket: FoldTicket
    status: str  # "ok" | "stale" | "error"
    reason: str = ""

    @property
    def result(self):
        return self.ticket.result


class FoldPipeline:
    """One persistent worker; FIFO of fold-tail jobs keyed by expert key.

    Training-thread API:
      submit(key, base_version, compute, *, step) -> FoldTicket   (raises when poisoned/closed)
      pending(key) -> bool                                        (a job for key is submitted and not taken)
      take(*, step, live_base_of, wait=False, timeout_s=None) -> list[FoldOutcome]
            FIFO; stops at the first unfinished ticket unless ``wait``; each ticket is handed
            out exactly once with status ok / stale (base moved or age > max_age_steps) / error.
      drain(timeout_s) / close(timeout_s) / poison(reason) / metrics()
    """

    def __init__(
        self,
        *,
        max_age_steps: int,
        max_wall_s: float = 60.0,
        gate: Callable[[], Any] | None = None,
        log: Callable[[str], None] = print,
        name: str = "relora-fold-pipeline",
    ) -> None:
        if int(max_age_steps) < 1:
            raise ValueError("max_age_steps must be >= 1")
        self.max_age_steps = int(max_age_steps)
        self.max_wall_s = max(0.001, float(max_wall_s))
        self._gate = gate
        self._log = log
        self._name = name
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: deque[FoldTicket] = deque()          # submitted, not yet computed
        self._inflight: deque[FoldTicket] = deque()       # submitted, not yet taken (FIFO)
        self._pending_keys: dict[Any, FoldTicket] = {}
        self._sequence = 0
        self._closed = False
        self._failed: str | None = None
        self._stats = {
            "fold_pipeline_submitted": 0.0,
            "fold_pipeline_ok": 0.0,
            "fold_pipeline_stale": 0.0,
            "fold_pipeline_error": 0.0,
            "fold_pipeline_worker_ms": 0.0,
            "fold_pipeline_wait_ms": 0.0,
            "fold_pipeline_depth_max": 0.0,
        }
        self._worker = _mesh_threads.Thread(target=self._run, name=name, daemon=True)
        self._worker.start()

    # ---------------------------------------------------------------- state
    @property
    def enabled(self) -> bool:
        return self._failed is None and not self._closed

    @property
    def failure(self) -> str | None:
        return self._failed

    def pending(self, key: Any) -> bool:
        with self._lock:
            return key in self._pending_keys

    def pending_count(self) -> int:
        with self._lock:
            return len(self._inflight)

    def forget(self, key: Any) -> bool:
        """Drop the ticket submitted for ``key`` (its fold was rolled back or
        discarded by the caller): it leaves the FIFO and the key becomes
        submittable again; a computation already running finishes on the
        worker and its result is dropped. True when a ticket was dropped."""
        with self._lock:
            ticket = self._pending_keys.pop(key, None)
            if ticket is None:
                return False
            try:
                self._inflight.remove(ticket)
            except ValueError:
                pass
            try:
                self._queue.remove(ticket)
            except ValueError:
                pass
            self._stats["fold_pipeline_forgotten"] = self._stats.get("fold_pipeline_forgotten", 0.0) + 1.0
            return True

    def metrics(self) -> dict[str, float]:
        with self._lock:
            out = dict(self._stats)
            out["fold_pipeline_pending"] = float(len(self._inflight))
            out["fold_pipeline_enabled"] = 1.0 if self.enabled else 0.0
            return out

    # ------------------------------------------------------------- submit
    def submit(self, key: Any, base_version: int, compute: Callable[[], Any], *, step: int) -> FoldTicket:
        with self._lock:
            if self._closed:
                raise FoldPipelineClosed(f"{self._name}: submit after close")
            if self._failed is not None:
                raise FoldPipelineFailed(f"{self._name}: poisoned: {self._failed}")
            if key in self._pending_keys:
                raise ValueError(f"{self._name}: a fold tail for {key!r} is already pending")
            self._sequence += 1
            ticket = FoldTicket(key=key, base_version=int(base_version), submitted_step=int(step), sequence=self._sequence)
            ticket._compute = compute  # type: ignore[attr-defined]
            self._queue.append(ticket)
            self._inflight.append(ticket)
            self._pending_keys[key] = ticket
            self._stats["fold_pipeline_submitted"] += 1.0
            self._stats["fold_pipeline_depth_max"] = max(self._stats["fold_pipeline_depth_max"], float(len(self._inflight)))
            self._cv.notify_all()
            return ticket

    # -------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closed:
                    self._cv.wait()
                if self._closed and not self._queue:
                    return
                ticket = self._queue.popleft()
                # r33 round 5: dequeue and start are ONE critical section -- take() can never see a
                # popped ticket as "unstarted" and retire it under the worker
                ticket.started_at = time.perf_counter()
            self._run_one(ticket)

    def _run_one(self, ticket: FoldTicket) -> None:
        """Run one dequeued ticket on the worker (started_at already published under the lock)."""
        if ticket.started_at is None:
            with self._lock:
                ticket.started_at = time.perf_counter()
        if self._failed is not None:
            # poisoned: nothing behind the failed job runs (FIFO contract)
            ticket.error = FoldPipelineFailed(self._failed)
            ticket.finished_at = time.perf_counter()
            ticket.done.set()
            return
        compute = getattr(ticket, "_compute", None)
        if compute is None:
            # retired by take() (stale) before the worker reached it: nothing to run, never an error
            with self._lock:
                self._stats["fold_pipeline_retired_before_start"] = self._stats.get("fold_pipeline_retired_before_start", 0.0) + 1.0
            ticket.finished_at = time.perf_counter()
            ticket.done.set()
            return
        t0 = ticket.started_at
        if True:
            try:
                gate = self._gate() if self._gate is not None else None
                if gate is not None:
                    with gate:
                        ticket.result = compute()
                else:
                    ticket.result = compute()
            except BaseException as error:  # noqa: BLE001 - reported, never raised on the worker
                # b129 OOM RCA: the ticket outlives this frame; only the
                # error's type/text are read, so no frame locals (the fold
                # closure and its tensors) may survive through it.
                from mesh.runtime.async_expert_state import scrub_exception

                scrub_exception(error)
                ticket.error = error
                with self._lock:
                    if self._failed is None:
                        self._failed = f"{type(error).__name__}: {str(error)[:200]}"
                try:
                    self._log(f"[{self._name}] fold tail for {ticket.key!r} FAILED: {error!r}; pipeline poisoned, folds fall back to the synchronous path")
                except Exception:  # noqa: BLE001
                    pass
            finally:
                compute = None   # the fold closure dies with the ticket's _compute
                ticket.worker_ms = (time.perf_counter() - t0) * 1000.0
                ticket.finished_at = time.perf_counter()
                with self._lock:
                    self._stats["fold_pipeline_worker_ms"] += ticket.worker_ms
                    ticket._compute = None  # type: ignore[attr-defined]
                ticket.done.set()

    # ---------------------------------------------------------------- take
    def take(
        self,
        *,
        step: int,
        live_base_of: Callable[[Any], int],
        wait: bool = False,
        timeout_s: float | None = None,
        limit: int | None = None,
    ) -> list[FoldOutcome]:
        """Hand out finished tickets in FIFO order (each exactly once).

        Stops at the first unfinished ticket unless ``wait`` (then blocks up to
        ``timeout_s`` per ticket; a timeout leaves the ticket pending and stops).
        ``limit`` caps the number handed out (the controller consumes one at a
        time so a commit exception never strands the tickets behind it).
        """
        out: list[FoldOutcome] = []
        deadline = None if timeout_s is None else time.perf_counter() + float(timeout_s)
        while True:
            with self._lock:
                if not self._inflight:
                    return out
                ticket = self._inflight[0]
                unstarted_stale = False
                if not ticket.ready and ticket.started_at is None:
                    # r33 round 3/4 (judged under the worker lock: no start/removal race): an
                    # UNSTARTED ticket past its age (steps AND wall) is stale (queue starvation),
                    # not a stuck worker: drop it as stale, hand it out, never poison the
                    # pipeline. The wall floor keeps a just-submitted ticket from expiring when
                    # the step counter jumps faster than the worker can pick it up.
                    if (int(step) - ticket.submitted_step > self.max_age_steps
                            and time.perf_counter() - ticket.submitted_at >= 1.0):
                        unstarted_stale = True
                        try:
                            self._queue.remove(ticket)
                        except ValueError:
                            pass
                        self._inflight.popleft()
                        self._pending_keys.pop(ticket.key, None)
                        self._stats["fold_pipeline_stale"] += 1.0
                        ticket._compute = None  # type: ignore[attr-defined]
                elif not ticket.ready and ticket.started_step is None:
                    ticket.started_step = int(step)   # the step-age bound counts from the start, not the submission
            if unstarted_stale:
                ticket.finished_at = time.perf_counter()
                ticket.done.set()
                out.append(FoldOutcome(ticket=ticket, status="stale", reason=f"unstarted after {int(step) - ticket.submitted_step} steps"))
                if limit is not None and len(out) >= int(limit):
                    return out
                continue
            timeout_reason = None
            if not ticket.ready and ticket.started_at is not None:
                compute_s = time.perf_counter() - ticket.started_at
                if compute_s >= self.max_wall_s:
                    timeout_reason = f"unfinished fold tail exceeded its deadline (compute {compute_s:.0f} s)"
                elif (int(step) - int(ticket.started_step if ticket.started_step is not None else step) > self.max_age_steps
                      and compute_s >= 1.0):
                    # r33 round 4: steps AND wall both counted from the START of the compute --
                    # queue residence (a healthy ticket waiting behind another job) never expires it
                    timeout_reason = f"unfinished fold tail exceeded its deadline ({int(step) - int(ticket.started_step)} steps since start)"
            timed_out = timeout_reason is not None
            if timed_out:
                # The pure worker may finish later, but cannot commit. Stop
                # feeding this worker; healthy keys use synchronous tails.
                self.poison(timeout_reason)
                with self._lock:
                    try:
                        self._queue.remove(ticket)
                    except ValueError:
                        pass
            if not ticket.ready and not timed_out:
                if not wait:
                    return out
                remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
                t0 = time.perf_counter()
                finished = ticket.done.wait(remaining)
                waited = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._stats["fold_pipeline_wait_ms"] += waited
                if not finished:
                    return out
            with self._lock:
                if not self._inflight or self._inflight[0] is not ticket:
                    continue  # taken by a concurrent caller; re-evaluate the head
                self._inflight.popleft()
                self._pending_keys.pop(ticket.key, None)
            if timed_out:
                status, reason = "timeout", str(timeout_reason)
                self._bump("fold_pipeline_stale")
            elif ticket.error is not None:
                status, reason = "error", f"{type(ticket.error).__name__}: {str(ticket.error)[:200]}"
                self._bump("fold_pipeline_error")
            else:
                age = int(step) - int(ticket.submitted_step)
                try:
                    live = int(live_base_of(ticket.key))
                except Exception as error:  # noqa: BLE001 - unknown key at commit = stale
                    live, reason_live = -1, f"live base unavailable ({error!r})"
                else:
                    reason_live = ""
                if live != int(ticket.base_version):
                    status, reason = "stale", (reason_live or f"base moved v{ticket.base_version} -> v{live}")
                    self._bump("fold_pipeline_stale")
                elif age > self.max_age_steps:
                    status, reason = "stale", f"result age {age} steps > bound {self.max_age_steps}"
                    self._bump("fold_pipeline_stale")
                else:
                    status, reason = "ok", ""
                    self._bump("fold_pipeline_ok")
            out.append(FoldOutcome(ticket=ticket, status=status, reason=reason))
            if limit is not None and len(out) >= int(limit):
                return out

    def _bump(self, name: str) -> None:
        with self._lock:
            self._stats[name] += 1.0

    # --------------------------------------------------------- drain/close
    def drain(self, timeout_s: float | None = None) -> bool:
        """Block until every submitted job has been computed (not taken). False on timeout."""
        deadline = None if timeout_s is None else time.perf_counter() + float(timeout_s)
        while True:
            with self._lock:
                tickets = list(self._inflight)
            unfinished = [t for t in tickets if not t.ready]
            if not unfinished:
                return True
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            if not unfinished[0].done.wait(remaining):
                return False

    def poison(self, reason: str) -> None:
        with self._lock:
            if self._failed is None:
                self._failed = str(reason)

    def close(self, timeout_s: float = 5.0) -> None:
        self.drain(timeout_s)
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._worker.join(timeout=timeout_s)
