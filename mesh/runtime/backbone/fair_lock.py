"""FIFO reentrant lock with targeted wakeups and timeout cancellation."""
from collections import deque
from contextlib import contextmanager
import logging
import sys
import threading
import time

log = logging.getLogger(__name__)
HELD_LONG_S = 0.5       # a named lock logs a hold or a wait of this long (measurement only)
WATCH_EVERY_S = 0.5     # at most one line per kind in this time


def _stack(depth=9):
    out, frame = [], sys._getframe(2)
    while frame is not None and len(out) < depth:
        code = frame.f_code
        out.append(f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(out)


class FairRLock:
    def __init__(self):
        self._guard = threading.Lock()
        self._waiters = deque()
        self._owner = None
        self._depth = 0
        self._priority = threading.local()
        self._priority_run = 0
        # Measurement only. A lock that is given a ``watch_name`` logs, at most once per WATCH_EVERY_S each,
        # a hold of HELD_LONG_S or more (FAIR_LOCK_HELD_LONG, with the place that released it) and a wait of
        # that long (FAIR_LOCK_WAITED_LONG, with the place that waited and the line behind it). None: nothing.
        self.watch_name = None
        self._held_since = 0.0
        self._watch_logged = [0.0, 0.0]

    @contextmanager
    def priority(self):
        """Schedule bounded urgent work, with at most four queued wins.

        This changes only queue order. Reentrancy, exclusion, cancellation
        and all protected authorization checks remain the same. A waiting
        background operation receives the fifth turn even under steady load.
        """
        previous = getattr(self._priority, 'depth', 0)
        self._priority.depth = previous+1
        try:
            yield
        finally:
            self._priority.depth = previous

    def acquire(self, blocking=True, timeout=-1):
        if not blocking and timeout != -1:
            raise ValueError("can't specify a timeout for a non-blocking call")
        if timeout < 0 and timeout != -1:
            raise ValueError("timeout value must be positive")
        return self._acquire(blocking, timeout, budget=None)

    def acquire_budget(self, budget):
        """Keep one FIFO ticket until this caller acquires, expires or cancels."""
        budget.check()
        return self._acquire(True, -1, budget)

    def _acquire(self, blocking, timeout, budget):
        ident = threading.get_ident()
        with self._guard:
            if self._owner == ident:
                self._depth += 1
                return True
            if self._owner is None and not self._waiters:
                self._owner, self._depth = ident, 1
                self._held_since = time.monotonic()
                return True
            if not blocking:
                return False
            _wait0 = time.monotonic()
            _ahead = len(self._waiters)
            ready = threading.Event()
            ticket = (ident, ready, bool(getattr(self._priority, 'depth', 0)))
            self._waiters.append(ticket)
        try:
            if budget is None:
                ready.wait(None if timeout == -1 else timeout)
            else:
                while True:
                    budget.check()
                    remaining = budget.deadline - time.monotonic()
                    if ready.wait(max(0, min(.01, remaining))):
                        break
        except BaseException:
            with self._guard:
                if self._owner == ident:
                    self._handoff()
                else:
                    self._waiters.remove(ticket)
            raise
        with self._guard:
            if self._owner == ident:
                if self.watch_name is not None:
                    now = time.monotonic()
                    if now - _wait0 >= HELD_LONG_S and now - self._watch_logged[1] >= WATCH_EVERY_S:
                        self._watch_logged[1] = now
                        log.info("FAIR_LOCK_WAITED_LONG lock=%s waited_s=%.2f ahead_when_queued=%d waiting_now=%d "
                                 "priority=%s at=%s", self.watch_name, now - _wait0, _ahead, len(self._waiters),
                                 ticket[2], _stack())
                return True
            self._waiters.remove(ticket)
            return False

    def _handoff(self):
        if self._waiters:
            urgent = self._priority_run < 4
            index = next((i for i,t in enumerate(self._waiters) if t[2] == urgent), 0)
            ident, ready, priority = self._waiters[index]
            del self._waiters[index]
            self._priority_run = self._priority_run+1 if priority else 0
            self._owner, self._depth = ident, 1
            self._held_since = time.monotonic()
            ready.set()
        else:
            self._owner, self._depth = None, 0
            self._priority_run = 0

    def release(self):
        with self._guard:
            if self._owner != threading.get_ident():
                raise RuntimeError("cannot release un-acquired lock")
            self._depth -= 1
            if not self._depth:
                if self.watch_name is not None:
                    now = time.monotonic()
                    if now - self._held_since >= HELD_LONG_S and now - self._watch_logged[0] >= WATCH_EVERY_S:
                        self._watch_logged[0] = now
                        log.info("FAIR_LOCK_HELD_LONG lock=%s held_s=%.2f waiting=%d released_at=%s", self.watch_name,
                                 now - self._held_since, len(self._waiters), _stack())
                self._handoff()

    def _is_owned(self):
        return self._owner == threading.get_ident()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()
