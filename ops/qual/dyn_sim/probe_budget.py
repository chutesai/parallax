"""One probe allowance per simulated trainer.

Package Y's ``ProbeBudget`` is the client-side reservation against a relay's
probe cap. L1's ``RelayPool`` builds one ``ProbeBudget`` per participant.
Failed probes retain the reservation (``settle(..., retain=True)``), so a
fleet-wide object lets one trainer's failures suppress every other trainer.

[DECISION] Review round 4: one ``ProbeBudget`` per ``Trainer``, and the same
object across that trainer's selector rebuilds. A published shared address
is not a fleet singleton and is not consulted. Y's ``RelaySelector`` still
requires a ``ProbeBudget`` instance and is not edited. The sealed aggregate
byte row (B5.4.2) judges bytes actually sent. The per-node bulk cap
(B5.4.1) stays inside each selector.
"""
from __future__ import annotations

import time

from mesh.discovery.selection import ProbeBudget


def _clock() -> int:
    return time.time_ns() // 1_000_000


def trainer_budget() -> ProbeBudget:
    """A fresh allowance for one simulated trainer."""
    return ProbeBudget(_clock)
