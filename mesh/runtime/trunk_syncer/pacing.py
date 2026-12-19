"""Pure pacing primitives: complete-iteration accounting and fleet capacity policy.

No distributed collective belongs in these helpers. Controllers are advisory:
versioned synchronization must remain correct when a member cannot keep pace.
All timestamps are local monotonic seconds, never clocks compared across hosts.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import statistics
import time
from typing import Callable, Iterator, Mapping, Sequence


@dataclass(frozen=True)
class IterationSample:
    elapsed_s: float
    exceptional_s: float
    exceptions: Mapping[str, float]

    @property
    def eligible(self) -> bool:
        # Do not subtract a checkpoint and then infer normal capacity from its
        # disturbed caches/queues. Preserve total time but exclude this sample.
        return not self.exceptions and math.isfinite(self.elapsed_s) and self.elapsed_s > 0


class CompleteIterationClock:
    """Measure successive identical step-loop boundaries, including bookkeeping.

    Call boundary() *once*, at the same location at every iteration's beginning.
    Its sample is the one authoritative value for timing telemetry and pacing.
    Wrap exceptional operations with exception(reason); nested spans are counted
    once in exceptional_s, while per-reason totals can overlap. Mark startup or
    compile with mark_exception when an exact span is unavailable.
    """
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._start: float | None = None
        self._exceptions: dict[str, float] = {}
        self._exceptional_s = 0.0
        self._depth = 0

    def mark_exception(self, reason: str) -> None:
        if not reason:
            raise ValueError("exception reason must be nonempty")
        self._exceptions.setdefault(reason, 0.0)

    @contextmanager
    def exception(self, reason: str) -> Iterator[None]:
        self.mark_exception(reason)
        began = self._clock()
        outermost = self._depth == 0
        self._depth += 1
        try:
            yield
        finally:
            elapsed = max(0.0, self._clock() - began)
            self._depth -= 1
            self._exceptions[reason] = self._exceptions.get(reason, 0.0) + elapsed
            if outermost:
                self._exceptional_s += elapsed

    def boundary(self) -> IterationSample | None:
        if self._depth:
            raise RuntimeError("iteration boundary inside exceptional span")
        now = self._clock()
        if not math.isfinite(now):
            raise ValueError("non-finite monotonic clock")
        if self._start is not None and now < self._start:
            raise ValueError("monotonic clock moved backwards")
        sample = None if self._start is None else IterationSample(
            now - self._start, self._exceptional_s, dict(self._exceptions))
        self._start = now
        self._exceptions.clear()
        self._exceptional_s = 0.0
        return sample


@dataclass(frozen=True)
class LogicalProgress:
    """Join-time offset: a joiner's optimizer step zero is not fleet step zero."""
    local_at_join: float
    cohort_at_join: float

    def at(self, local_step: float) -> float:
        return self.cohort_at_join + float(local_step) - self.local_at_join


@dataclass(frozen=True)
class CapacityReport:
    fixed_s: float
    micro_s: float
    reference_accum: int
    age_s: float = 0.0  # receiver-local age, not sender wall clock
    samples: int = 0
    eligible: bool = True
    joining: bool = False
    held: bool = False

    def normalized_s(self) -> float:
        return self.fixed_s + self.reference_accum * self.micro_s


def cohort_capacity_target(
    reports: Sequence[CapacityReport], *, reference_accum: int,
    max_age_s: float = 120.0, min_samples: int = 4,
    min_members: int = 3, quantile: float = 0.5,
) -> float | None:
    """Healthy-cohort median cost at one common reference accumulation.

    Input mappings must first be deduplicated by membership identity by the
    caller. Joiners, held/stale hosts and invalid estimates never set policy.
    Median tolerates minority pathological hosts, but cannot excuse majority
    deterioration. Target smoothing/rate limits belong at the publisher.
    """
    if reference_accum < 1 or min_members < 1 or max_age_s <= 0 or min_samples < 1:
        raise ValueError("invalid capacity cohort policy")
    if not 0 <= quantile <= 1:
        raise ValueError("capacity quantile must be in [0, 1]")
    candidates = []
    for report in reports:
        if (not report.eligible or report.joining or report.held
                or report.samples < min_samples or report.reference_accum != reference_accum):
            continue
        if not all(math.isfinite(v) for v in (report.fixed_s, report.micro_s, report.age_s)):
            continue
        if report.fixed_s < 0 or report.micro_s <= 0 or not 0 <= report.age_s <= max_age_s:
            continue
        candidates.append(report.normalized_s())
    if len(candidates) < min_members:
        return None
    candidates.sort()
    position = (len(candidates)-1)*quantile
    low, high = math.floor(position), math.ceil(position)
    return candidates[low] + (position-low)*(candidates[high]-candidates[low])


def validate_pacing_wire(values: Sequence[float]) -> tuple[float, ...]:
    """Compact v1 report: fixed, marginal, reference count, samples,
    eligible, logical step, sequence. Empty means a legacy sender."""
    row = tuple(float(v) for v in values)
    if not row:
        return row
    if len(row) != 7 or not all(math.isfinite(v) and v >= 0 for v in row):
        raise ValueError("invalid pacing report")
    if row[1] <= 0 or row[2] < 1 or row[4] not in (0.0, 1.0):
        raise ValueError("invalid pacing capacity")
    if any(row[i] != int(row[i]) for i in (2, 3, 6)):
        raise ValueError("pacing counts must be integers")
    return row
