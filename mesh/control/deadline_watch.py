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
    def __init__(self, name: str = "store-deadline-watch"):
        self._name = name
        self._cv = threading.Condition()
        self._entries: dict[int, tuple[float, object]] = {}
        self._seq = 0
        self._next_wake = 0.0
        self._thread: threading.Thread | None = None
        self.armed = 0          # counters, read by tests and by the relay's log line
        self.fired = 0

    def timer(self, delay_s: float, fn) -> _Entry:
        return _Entry(self, delay_s, fn)

    def _add(self, when: float, fn) -> int:
        with self._cv:
            self._seq += 1
            key = self._seq
            self._entries[key] = (when, fn)
            self.armed += 1
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()
            elif when < self._next_wake:
                self._cv.notify()
            return key

    def _drop(self, key: int) -> None:
        with self._cv:
            self._entries.pop(key, None)

    def pending(self) -> int:
        with self._cv:
            return len(self._entries)

    def _run(self) -> None:
        while True:
            with self._cv:
                now = time.monotonic()
                due = [key for key, (when, _fn) in self._entries.items() if when <= now]
                if not due:
                    earliest = min((when for when, _fn in self._entries.values()), default=now + SLEEP_MAX_S)
                    self._next_wake = min(earliest, now + SLEEP_MAX_S)
                    self._cv.wait(max(0.0005, self._next_wake - now))
                    continue
                fns = [self._entries.pop(key)[1] for key in due]
                self.fired += len(fns)
                self._next_wake = 0.0
            for fn in fns:
                try:
                    fn()
                except Exception:        # noqa: BLE001  (a deadline function must not end the watch)
                    log.exception("deadline function failed")
