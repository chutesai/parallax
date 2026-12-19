"""Deadline privileges depend on useful service, never just a heartbeat.

This policy does not change admission, weights, required owner quorum, or
access to published state. New members start in probation:
two timely committed contributions earn deadline privileges; three missed
UPDATEs remove them. State is per fragment, committed in record metadata and
checkpointed across home restart. A new trainer incarnation or fragment hydrate
revokes its privileges. Probation never shortens the nominal admission window;
it controls only additional waiting, so late starters can earn eligibility.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Participation:
    eligible: bool = False
    successes: int = 0
    misses: int = 0
    last_version: int = -1
    incarnation: int = 0
    generation: int = 0

    def observe(self, version: int, *, timely: bool, misses_to_suspend: int,
                successes_to_resume: int) -> bool:
        """Observe one committed UPDATE once; return whether eligibility changed."""
        if version <= self.last_version:
            return False
        self.last_version = int(version)
        before = self.eligible
        if timely:
            self.misses = 0
            self.successes += 1
            if self.successes >= successes_to_resume:
                self.eligible = True
        else:
            self.successes = 0
            self.misses += 1
            if self.misses >= misses_to_suspend:
                self.eligible = False
        return before != self.eligible

    def revoke(self) -> None:
        """A new process incarnation must demonstrate current service again."""
        self.eligible = False
        self.successes = 0
        self.misses = 0
