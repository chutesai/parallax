"""Process-global quiesce clock (v6 checkpoint post-mortem, v7 gate).

The failure it exists for: a ~25-minute fleet freeze at the step-500 save
barrier (laggard catch-up + eval) elapsed against every csrda wall-clock
budget — settle staleness (ttl/4), replay wall — while zero training steps
ran. Every box latched `csrda_replay_wall_exceeded`, the drain then failed
on the latched lane, and the checkpoint wrote zero shards. The clocks were
measuring FROZEN time as lag.

Mechanism: the trainer ENTERS the clock when stepping stops (save
barrier / eval hold) and EXITS when stepping resumes. Consumers subtract
the frozen overlap from their monotonic intervals — no wall-time games,
just (start, end) monotonic pairs. Time spent doing REAL settle/drain work
is not frozen time: the drain exits the hold accounting only for what it
does not itself control.

Process-global singleton: the trainer, the csrda client and the gdn2c
mirror live in one process per rank; every consumer sees the same freeze
intervals.
"""

from __future__ import annotations

import threading
import time
from collections import deque

_MAX_INTERVALS = 256


class QuiesceClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._intervals: deque = deque(maxlen=_MAX_INTERVALS)
        self._open_since: float | None = None
        self.entries = 0

    def enter(self) -> None:
        """Stepping stopped (save barrier / eval hold). Idempotent."""
        with self._lock:
            if self._open_since is None:
                self._open_since = time.monotonic()
                self.entries += 1

    def exit(self) -> None:
        """Stepping resumed. Idempotent."""
        with self._lock:
            if self._open_since is not None:
                self._intervals.append(
                    (self._open_since, time.monotonic())
                )
                self._open_since = None

    def in_quiesce(self) -> bool:
        with self._lock:
            return self._open_since is not None

    def open_hold_age(self) -> float:
        """Seconds the CURRENT hold has been open; 0.0 when none is.

        Lets consumers DISTRUST a pathologically old open hold (a leaked
        enter with no matching exit would otherwise freeze their clocks
        and suppress escalation forever — v11 post-mortem audit)."""
        with self._lock:
            if self._open_since is None:
                return 0.0
            return time.monotonic() - self._open_since

    def excluded_since(self, t0: float, now: float | None = None) -> float:
        """Seconds of [t0, now] spent inside quiesce holds.

        Subtract this from `now - t0` to get the TRAINING-time age of an
        event — the age every csrda staleness/wall budget is sized
        against. Intervals older than the (bounded) history under-count,
        which only makes budgets MORE conservative, never laxer... in the
        excluded direction: an evicted old interval means less exclusion,
        i.e. the clock degrades toward the pre-fix behavior, loudly via
        the budgets, never toward hiding real lag.
        """
        if now is None:
            now = time.monotonic()
        total = 0.0
        with self._lock:
            for start, end in self._intervals:
                lo = max(start, t0)
                hi = min(end, now)
                if hi > lo:
                    total += hi - lo
            if self._open_since is not None:
                lo = max(self._open_since, t0)
                if now > lo:
                    total += now - lo
        return total


#: The one per-process instance every consumer imports.
GLOBAL_QUIESCE_CLOCK = QuiesceClock()
