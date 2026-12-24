"""One thread for the deadlines of control store requests and watch streams.

The control store client closes a request's socket at its deadline, and a watch stream's socket when no frame
arrived for the store's timeout. In the base each of those is a ``threading.Timer``: a NEW THREAD for every
request that has a deadline and for every frame of every watch stream, started and cancelled a moment later.
Measured in a relay of the 1,024 rung (an unpublished measurement): the watch threads of a relay are found inside
``Thread.start`` in 1.3 of every sample, and 0.13 to 0.18 of a processor core per relay is used by threads
that live under a tenth of a second.

``DeadlineWatch.timer(delay_s, fn)`` returns an object with the three things the client uses of a timer
(``daemon``, ``start()``, ``cancel()``). All of them share one thread, started on first use, which sleeps
until the earliest deadline (at most a second at a time) and calls the functions that are due. A function is
called at most once, and not at all when ``cancel()`` came before its deadline; a cancel that arrives while
the deadline is being served does not stop the call, as with a timer. The functions here only shut a socket
down; they are called one after the other.
Selected by the sealed ``relay_tier_policy.relay_capacity.store_deadline_watch`` (mesh/control/relay_capacity.py);
without it the client builds ``threading.Timer`` objects as before.
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)

SLEEP_MAX_S = 1.0


class _Entry:
    __slots__ = ("_watch", "_delay", "_fn", "_id", "daemon")

    def __init__(self, watch: "DeadlineWatch", delay_s: float, fn):
        self._watch, self._delay, self._fn = watch, max(0.0, float(delay_s)), fn
        self._id = None
        self.daemon = True

    def start(self) -> None:
        if self._id is None:
            self._id = self._watch._add(time.monotonic() + self._delay, self._fn)

    def cancel(self) -> None:
        if self._id is not None:
            self._watch._drop(self._id)


class DeadlineWatch:
    def __init__(
        self,
        name: str = "store-deadline-watch",
        *,
        stall_threshold_s: float = 0.25,
        monitor_poll_s: float = 0.05,
    ):
        self._name = name
        self._stall_threshold_s = max(0.01, float(stall_threshold_s))
        self._monitor_poll_s = max(0.005, float(monitor_poll_s))
        self._cv = threading.Condition()
        self._entries: dict[int, tuple[float, object]] = {}
        self._seq = 0
        self._next_wake = 0.0
        self._worker_gen = 0
        self._active_cb_started: float | None = None
        self._thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None
        self.armed = 0          # counters, read by tests and by the relay's log line
        self.fired = 0
        self.stall_recoveries = 0

    def timer(self, delay_s: float, fn) -> _Entry:
        return _Entry(self, delay_s, fn)

    def _ensure_threads_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._worker_gen += 1
            gen = self._worker_gen
            self._active_cb_started = None
            self._thread = threading.Thread(
                target=self._run, args=(gen,), name=f"{self._name}-{gen}", daemon=True
            )
            self._thread.start()
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._monitor_thread = threading.Thread(
                target=self._monitor, name=f"{self._name}-liveness", daemon=True
            )
            self._monitor_thread.start()

    def _add(self, when: float, fn) -> int:
        with self._cv:
            self._seq += 1
            key = self._seq
            self._entries[key] = (when, fn)
            self.armed += 1
            self._ensure_threads_locked()
            if when < self._next_wake or self._next_wake == 0.0:
                self._cv.notify_all()
            return key

    def _drop(self, key: int) -> None:
        with self._cv:
            self._entries.pop(key, None)

    def pending(self) -> int:
        with self._cv:
            return len(self._entries)

    def _monitor(self) -> None:
        """Liveness monitor: if the active watch worker stalls inside a callback past
        ``_stall_threshold_s``, detach it and spawn a replacement watch thread so other
        deadlines still fire promptly."""
        while True:
            time.sleep(self._monitor_poll_s)
            with self._cv:
                now = time.monotonic()
                stalled = (
                    self._active_cb_started is not None
                    and (now - self._active_cb_started) >= self._stall_threshold_s
                )
                dead_with_work = (
                    bool(self._entries)
                    and (self._thread is None or not self._thread.is_alive())
                )
                if stalled or dead_with_work:
                    old_gen = self._worker_gen
                    self._worker_gen += 1
                    new_gen = self._worker_gen
                    elapsed = (now - self._active_cb_started) if self._active_cb_started is not None else 0.0
                    self._active_cb_started = None
                    self._next_wake = 0.0
                    if stalled:
                        self.stall_recoveries += 1
                        log.error(
                            "DeadlineWatch %s worker gen=%d stalled for %.3fs (> %.3fs); "
                            "spawning replacement worker gen=%d (recoveries=%d)",
                            self._name, old_gen, elapsed, self._stall_threshold_s, new_gen, self.stall_recoveries,
                        )
                    self._thread = threading.Thread(
                        target=self._run, args=(new_gen,), name=f"{self._name}-{new_gen}", daemon=True
                    )
                    self._thread.start()
                    self._cv.notify_all()

    def _run(self, gen: int) -> None:
        while True:
            with self._cv:
                if self._worker_gen != gen:
                    return
                now = time.monotonic()
                due_key = None
                due_when = 0.0
                for key, (when, _fn) in self._entries.items():
                    if when <= now and (due_key is None or when < due_when):
                        due_key = key
                        due_when = when
                if due_key is None:
                    earliest = min((when for when, _fn in self._entries.values()), default=now + SLEEP_MAX_S)
                    self._next_wake = min(earliest, now + SLEEP_MAX_S)
                    self._cv.wait(max(0.0005, self._next_wake - now))
                    continue
                _, fn = self._entries.pop(due_key)
                self.fired += 1
                self._next_wake = 0.0
                self._active_cb_started = now
            try:
                fn()
            except Exception:        # noqa: BLE001  (a deadline function must not end the watch)
                log.exception("deadline function failed")
            finally:
                with self._cv:
                    if self._worker_gen == gen:
                        self._active_cb_started = None
