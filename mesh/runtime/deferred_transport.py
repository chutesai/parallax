"""Bounded-lag transport primitives for communication-off-the-step-path sync."""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import os
import threading
import time

from mesh.runtime import perf_trace as _perf_trace
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Generic, TypeVar


ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class DeferredResult(Generic[ResultT]):
    """A completed transport result with the semantic version it was built for."""

    task_id: int
    channel: str
    key: str
    source_step: int
    source_epoch: int
    ready_step: int
    payload_bytes: int
    worker_ms: float
    value: ResultT
    metadata: Mapping[str, object]


@dataclass
class _PendingTask(Generic[ResultT]):
    task_id: int
    key: str
    source_step: int
    source_epoch: int
    deadline_step: int
    payload_bytes: int
    submitted_at: float
    future: Future[tuple[ResultT, float]]
    metadata: dict[str, object] = field(default_factory=dict)
    deadline_reported: bool = False
    ticket: object | None = None   # r33 round 21: the hand-off ticket (cancellation gates worker entry)


def _trace(kind: str, trace_id: int, what: str) -> None:
    """r33 round 19: trace I/O never decides an operation's outcome."""
    if not kind:
        return
    try:
        _perf_trace.event(kind, trace_id, what)
    except Exception:  # noqa: BLE001
        pass


class _HandoffTicket:
    """r33 round 19: an explicit submission gate. Work enqueued by an executor whose thread
    start then failed must never run: the worker takes the ticket first; the submitter cancels
    it on a failed hand-off unless the worker already took it (then the hand-off counts)."""

    __slots__ = ("lock", "state", "future")

    def __init__(self) -> None:
        import threading
        from concurrent.futures import Future
        self.lock = threading.Lock()
        self.state = "armed"
        self.future = Future()   # r33 round 20: preallocated completion channel the WORKER resolves


class _CancelledHandoff(RuntimeError):
    pass


def _timed_call(
    fn: Callable[[], ResultT],
    trace_kind: str = "",
    trace_id: int = 0,
    ticket: "_HandoffTicket | None" = None,
) -> tuple[ResultT, float]:
    if ticket is not None:
        with ticket.lock:
            if ticket.state == "cancelled":
                raise _CancelledHandoff("transport hand-off was cancelled before execution")
            ticket.state = "running"
    started = time.perf_counter()
    _trace(trace_kind, trace_id, "start")
    try:
        value = fn()
    except BaseException as error:
        _trace(trace_kind, trace_id, "failed")
        if ticket is not None:
            try:
                ticket.future.set_exception(error)
            except Exception:  # noqa: BLE001
                pass
        raise
    _trace(trace_kind, trace_id, "finish")
    out = (value, (time.perf_counter() - started) * 1000.0)
    if ticket is not None:
        try:
            ticket.future.set_result(out)   # independent of the executor's own Future
        except Exception:  # noqa: BLE001
            pass
    return out


class DeferredTransport(Generic[ResultT]):
    """Run transport work in the background and poll without waiting.

    The class deliberately exposes no blocking ``wait`` operation. Callers may
    submit immutable snapshots and apply a completed result at a legal model
    boundary. A task that misses its deadline remains pending and is reported;
    it never stalls a training step.
    """

    def __init__(
        self,
        channel: str,
        *,
        max_pending: int = 1,
        max_workers: int = 1,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        if not channel:
            raise ValueError("deferred transport channel must be non-empty")
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.channel = channel
        self.max_pending = int(max_pending)
        self._executor = executor or _mesh_threads.ThreadPoolExecutor(
            max_workers=min(int(max_workers), self.max_pending),
            thread_name_prefix=f"mesh-{channel}",
        )
        self._owns_executor = executor is None
        self._pending: dict[str, _PendingTask[ResultT]] = {}
        self._displaced: list[tuple[str, BaseException]] = []
        self._next_task_id = 1
        self._lock = threading.Lock()
        self._closed = False
        self._counters: dict[str, float] = {
            "submitted": 0.0,
            "completed": 0.0,
            "failed": 0.0,
            "queue_rejected": 0.0,
            "duplicate_rejected": 0.0,
            "deadline_misses": 0.0,
            "stale_rejected": 0.0,
            "payload_bytes": 0.0,
            "worker_ms": 0.0,
            "ready_lag_steps": 0.0,
            "max_ready_lag_steps": 0.0,
            "poll_block_ms": 0.0,
        }

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def pending_keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._pending))

    def has_pending_epoch(self, epoch: int) -> bool:
        with self._lock:
            return any(task.source_epoch == int(epoch) for task in self._pending.values())

    def all_pending_done(self) -> bool:
        with self._lock:
            return all(task.future.done() for task in self._pending.values())

    def submit(
        self,
        *,
        key: str,
        source_step: int,
        source_epoch: int,
        deadline_step: int,
        payload_bytes: int,
        fn: Callable[[], ResultT],
        metadata: Mapping[str, object] | None = None,
        reserved: bool = False,
    ) -> bool:
        """Submit an immutable snapshot, returning false instead of waiting."""

        if not key:
            raise ValueError("deferred transport task key must be non-empty")
        if deadline_step < source_step:
            raise ValueError("deadline_step cannot precede source_step")
        if payload_bytes < 0:
            raise ValueError("payload_bytes must be non-negative")
        with self._lock:
            if self._closed:
                raise RuntimeError(f"deferred transport {self.channel!r} is closed")
            if key in self._pending:
                self._counters["duplicate_rejected"] += 1.0
                return False
            if len(self._pending) >= self.max_pending:
                # Pure prepare work may yield one slot to an owner snapshot.
                # Report displacement through the normal failed-job cleanup;
                # a running future's eventual result is never collected.
                victim = next((k for k, t in reversed(self._pending.items())
                               if not t.metadata.get("reserved")), None)
                if not reserved or victim is None:
                    self._counters["queue_rejected"] += 1.0
                    return False
                task = self._pending.pop(victim)
                self._cancel_task(task)
                self._displaced.append((victim, TimeoutError("owner prepare reservation")))
            task_id = self._next_task_id
            self._next_task_id += 1
            _kind = "pub_job" if "publish" in self.channel else "prep_job"
            try:
                _perf_trace.event(
                    _kind, task_id, "enqueue",
                    ch=self.channel, b=int(payload_bytes), s=int(source_step),
                )
            except Exception:  # noqa: BLE001
                pass
            ticket = _HandoffTicket()   # allocated BEFORE execution becomes possible
            # r33 round 21: the pending task (metadata copy included) is allocated BEFORE the
            # hand-off too: nothing that can fail (allocation) sits between execution becoming
            # possible and the task being tracked
            pending_task = _PendingTask(
                task_id=task_id,
                key=key,
                source_step=int(source_step),
                source_epoch=int(source_epoch),
                deadline_step=int(deadline_step),
                payload_bytes=int(payload_bytes),
                submitted_at=time.perf_counter(),
                future=ticket.future,
                metadata={**dict(metadata or {}), "reserved": reserved},
                ticket=ticket,
            )
            try:
                self._executor.submit(_timed_call, fn, _kind, task_id, ticket)
            except BaseException:
                # r33 round 19/20: the executor may have enqueued the work before failing (thread
                # start): cancel the ticket so an orphan never executes; if a worker already took
                # it, the hand-off happened -- the worker resolves the ticket's future itself
                with ticket.lock:
                    if ticket.state == "running":
                        taken = True
                    else:
                        ticket.state = "cancelled"
                        taken = False
                if not taken:
                    raise
                try:
                    self._counters["handoff_taken_after_submit_failure"] = self._counters.get("handoff_taken_after_submit_failure", 0.0) + 1.0
                except Exception:  # noqa: BLE001
                    pass
            self._pending[key] = pending_task
            try:   # r33 round 18: telemetry after the pending install never reverses ownership
                self._counters["submitted"] += 1.0
                self._counters["payload_bytes"] += float(payload_bytes)
            except Exception:  # noqa: BLE001
                pass
            return True

    @staticmethod
    def _cancel_task(task) -> None:
        """r33 round 21: cancellation gates the WORKER'S ENTRY atomically (a queued work item
        whose ticket is cancelled never runs fn), then cancels the completion channel."""
        ticket = getattr(task, "ticket", None)
        if ticket is not None:
            try:
                with ticket.lock:
                    if ticket.state != "running":
                        ticket.state = "cancelled"
            except Exception:  # noqa: BLE001
                pass
        try:
            task.future.cancel()
        except Exception:  # noqa: BLE001
            pass

    def poll(
        self,
        *,
        completed_step: int,
        valid_epoch: Callable[[int, Mapping[str, object]], bool] | None = None,
        source_step_before: int | None = None,
    ) -> tuple[list[DeferredResult[ResultT]], list[tuple[str, BaseException]]]:
        """Return only already-completed tasks; this method never waits.

        ``source_step_before`` keeps newer tasks pending even if already
        done, so callers can enforce a step boundary independent of worker
        scheduling. It does not change deadline/watchdog handling.
        """

        started = time.perf_counter()
        ready: list[DeferredResult[ResultT]] = []
        failed: list[tuple[str, BaseException]] = []
        _min_wall_s = float(
            os.environ.get("MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S", "300")
            or 300.0
        )
        with self._lock:
            # r33 round 31: the pending snapshot (a queue-sized allocation) is taken BEFORE the
            # displacement reports leave their persistent list: a failing snapshot leaves them
            # owned for the next poll
            tasks = list(self._pending.items())
            force_failed: list = []
            for _key, task in tasks:
                if completed_step > task.deadline_step and not task.deadline_reported:
                    task.deadline_reported = True
                    self._counters["deadline_misses"] += 1.0
                # FORCE-FAIL WATCHDOG (af06 f6 wedge, 2026-08-27): a worker
                # stuck in an unbounded wait (no failure, no completion —
                # beyond every legal RPC/fetch budget) held its fragment
                # pipeline pending for ~50 min while its rounds were
                # never-born fleet-wide; nothing upstream could see it.
                # Past deadline + one full deadline-window again, surface
                # the task as FAILED: the key frees, the caller's failure
                # path tears the pipeline down and re-arms, and the zombie
                # worker's eventual result is rejected by the re-arm
                # generation. The thread itself rides its own timeouts out.
                # Only tasks with a REAL deadline participate: lanes that
                # submit deadline_step<=source_step (the state-repair spb
                # lane uses 0 = "no deadline") must never be force-failed —
                # the first deploy murdered every repair task 32 steps
                # after boot (af10 [state-prepare-failure] storm,
                # 2026-08-27) and the retry churn fed the OOM pressure.
                if task.deadline_step <= task.source_step:
                    continue
                # A DONE future is never wedged -- it completed and is
                # simply waiting to be collected below. Force-failing it
                # would discard a real result (test_prereduce_worker
                # regression: a completed idle-scan parked across a step
                # jump was converted into a TimeoutError and its value
                # lost). The watchdog exists for workers stuck IN FLIGHT.
                if task.future.done():
                    continue
                _overdue = task.deadline_step + max(
                    32, task.deadline_step - task.source_step
                )
                # Overdue must hold in WALL TIME too, not steps alone. The
                # af06 wedge this watchdog exists for was ~50 wall-minutes
                # of silence; step arithmetic is only a proxy for that.
                # Under a step JUMP (checkpoint resume, harness time
                # travel) a milliseconds-old healthy worker can look
                # thousands of steps overdue -- force-failing it discards
                # a real result while the zombie's side effects (e.g. a
                # prereduce cohort claim) wedge the lane until TTL. A
                # genuinely wedged worker crosses both thresholds.
                _wall_s = time.perf_counter() - task.submitted_at
                if completed_step > _overdue and _wall_s >= _min_wall_s:
                    force_failed.append((_key, task))
            # r33 round 31: every allocation the watchdog needs (the failure reports and the
            # batch-sized key set) happens BEFORE the victims leave the pending map; a failing
            # allocation leaves them pending for the next poll instead of losing their reports
            _ff_reports = [
                (
                    _key,
                    TimeoutError(
                        f"deferred task {_key} force-failed: no completion by "
                        f"step {completed_step} (deadline "
                        f"{task.deadline_step}, submitted {task.source_step})"
                    ),
                )
                for _key, task in force_failed
            ]
            _ff_keys = {fk for fk, _ in force_failed}
            # r33 round 32: the displacement reports leave their persistent list only after every
            # batch allocation above succeeded
            failed.extend(self._displaced)
            self._displaced.clear()
            for _key, task in force_failed:
                self._pending.pop(_key, None)
                try:
                    self._counters["force_failed"] = (
                        self._counters.get("force_failed", 0.0) + 1.0
                    )
                except Exception:  # noqa: BLE001
                    pass
                self._cancel_task(task)

        failed.extend(_ff_reports)
        for key, task in tasks:
            if key in _ff_keys:
                continue
            if source_step_before is not None and task.source_step >= source_step_before:
                continue
            if not task.future.done():
                continue
            try:
                value, worker_ms = task.future.result(timeout=0)
            except BaseException as exc:  # surfaced to the training harness
                _report = (key, exc)
                with self._lock:
                    # r33 round 34: the snapshot was taken before the lock was released; a task
                    # cancelled and resubmitted since then is a different generation -- the old
                    # one produces no outcome and never removes its replacement
                    if self._pending.get(key) is not task:
                        self._count_stale_generation()
                        continue
                    self._pending.pop(key, None)
                    try:
                        self._counters["failed"] += 1.0
                    except Exception:  # noqa: BLE001
                        pass
                failed.append(_report)
                continue

            # r33 round 22: the result object is built BEFORE the task leaves the pending map (an
            # allocation failure leaves the task pending -- its future is done -- so the next poll
            # collects it; results already collected in this poll are never lost)
            with self._lock:
                if self._pending.get(key) is not task:   # r33 round 34: superseded generation
                    self._count_stale_generation()
                    continue
                if valid_epoch is not None and not valid_epoch(
                    task.source_epoch,
                    task.metadata,
                ):
                    self._pending.pop(key, None)
                    try:
                        self._counters["stale_rejected"] += 1.0
                    except Exception:  # noqa: BLE001
                        pass
                    continue
            try:
                lag = max(0, int(completed_step) - task.source_step)
                _result = DeferredResult(
                    task_id=task.task_id,
                    channel=self.channel,
                    key=task.key,
                    source_step=task.source_step,
                    source_epoch=task.source_epoch,
                    ready_step=int(completed_step),
                    payload_bytes=task.payload_bytes,
                    worker_ms=float(worker_ms),
                    value=value,
                    metadata=task.metadata,
                )
            except Exception:  # noqa: BLE001 - allocation: the task stays pending, collected next poll
                try:
                    self._counters["result_allocation_failures"] = self._counters.get("result_allocation_failures", 0.0) + 1.0
                except Exception:  # noqa: BLE001
                    pass
                continue
            with self._lock:
                if self._pending.get(key) is not task:   # r33 round 34: superseded generation
                    self._count_stale_generation()
                    continue
                self._pending.pop(key, None)
                try:
                    self._counters["completed"] += 1.0
                    self._counters["worker_ms"] += float(worker_ms)
                    self._counters["ready_lag_steps"] += float(lag)
                    self._counters["max_ready_lag_steps"] = max(
                        self._counters["max_ready_lag_steps"],
                        float(lag),
                    )
                except Exception:  # noqa: BLE001
                    pass
            ready.append(_result)

        try:   # r33 round 18: the ending clock never loses drained outcomes
            poll_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self._counters["poll_block_ms"] += poll_ms
        except Exception:  # noqa: BLE001
            pass
        return ready, failed

    def _count_stale_generation(self) -> None:
        """r33 round 34: a snapshot entry whose key now tracks a newer submission. Caller holds _lock."""
        try:
            self._counters["stale_generation_skipped"] = self._counters.get("stale_generation_skipped", 0.0) + 1.0
        except Exception:  # noqa: BLE001
            pass

    def cancel(self, keys=None) -> int:
        """Cancel pending tasks (all, or the given keys), freeing their
        queue slots so the SAME key can be resubmitted immediately.

        A QUEUED future is cancelled outright; a RUNNING one cannot be
        interrupted mid-RPC, but its tracking entry is dropped so its
        eventual result is discarded unobserved and its key is free — the
        zombie thread occupies one pool worker until its own timeouts
        fire, which is exactly what the worker-pool headroom exists to
        absorb (integration r3 #3: the barrier-timeout path previously
        only dropped TRACKING, leaving the future queued/running and the
        fragment key wedged behind duplicate rejection).
        """
        cancelled = 0
        with self._lock:
            targets = (
                list(self._pending)
                if keys is None
                else [key for key in keys if key in self._pending]
            )
            for key in targets:
                task = self._pending.pop(key)
                self._cancel_task(task)
                cancelled += 1
            self._counters["cancelled"] = (
                self._counters.get("cancelled", 0.0) + float(cancelled)
            )
        return cancelled

    def metrics(self, *, reset_interval: bool = False) -> dict[str, float]:
        """Return cumulative counters and live queue depth."""

        with self._lock:
            values = dict(self._counters)
            values["pending"] = float(len(self._pending))
            values["running"] = float(
                sum(
                    1
                    for task in self._pending.values()
                    if task.future.running()
                )
            )
            values["queued"] = values["pending"] - values["running"]
            completed = max(1.0, values["completed"])
            values["mean_worker_ms"] = values["worker_ms"] / completed
            values["mean_ready_lag_steps"] = values["ready_lag_steps"] / completed
            if reset_interval:
                for name in self._counters:
                    self._counters[name] = 0.0
            return values

    def close(self, *, drain: bool = False) -> None:
        """Stop accepting work; normal training shutdown uses ``drain=False``."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.values())
            if not drain:
                for task in pending:
                    self._cancel_task(task)
                self._pending.clear()
        if self._owns_executor:
            self._executor.shutdown(wait=drain, cancel_futures=not drain)


class DeferredTransportSet:
    """Named transport channels with a common metrics namespace."""

    def __init__(self) -> None:
        self._channels: dict[str, DeferredTransport[object]] = {}

    def add(self, channel: DeferredTransport[object]) -> None:
        if channel.channel in self._channels:
            raise ValueError(f"duplicate deferred transport channel {channel.channel!r}")
        self._channels[channel.channel] = channel

    def __getitem__(self, channel: str) -> DeferredTransport[object]:
        return self._channels[channel]

    def metrics(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for channel_name, channel in self._channels.items():
            for metric_name, value in channel.metrics().items():
                result[f"async_{channel_name}_{metric_name}"] = value
        return result

    def close(self, *, drain: bool = False) -> None:
        for channel in self._channels.values():
            channel.close(drain=drain)
