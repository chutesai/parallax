"""Sealed ``relay_tier_policy.grant_shard_balance``: a grant commit queue admits only what it can serve.

Without the key no object of this module exists and the queue is the base's.

A shard leader's commit queue gives every request at most 4.2 s (``GrantGroupCommitter._effective_deadline``)
and, in the scale profile, room for 512 waiting requests. A leader that commits more slowly than requests
arrive (a relay that leads the shard of a dead relay beside its own) therefore accepts requests it cannot
serve in time: each waits its whole 4.2 s and is then refused REFUSED_DEADLINE, which the learner's retry
rule treats as overload and does not ask again within its step (unpublished engineering notes section 1.5: 99 to
1,148 such refusals on the heir of a dead relay's shard).

The rule here: the queue remembers how long one request has taken it lately (a moving average over its
own commits) and refuses a new request at once, with RETRY_UNAVAILABLE (definite: it was never queued;
callers ask again or ask another relay), when the requests already waiting plus this one would take more
than ``FRACTION`` of the time this request has. Work that is accepted is work the queue expects to commit
with time to spare. No request waits longer and no limit of the queue is raised.
"""
from __future__ import annotations

from collections.abc import Mapping

FRACTION = 0.6          # of the request's remaining time that the expected wait may use
WEIGHT = 0.2            # of the newest commit in the moving average


def sealed(run_object) -> bool:
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    return isinstance(pol, Mapping) and isinstance(pol.get("grant_shard_balance"), Mapping)


def for_run(run_object):
    """A ``QueueAdmission`` when the key is sealed, else None (the queue then admits as before)."""
    return QueueAdmission() if sealed(run_object) else None


def attach(run_object, committer):
    """Give ``committer`` its admission rule when the key is sealed; returns the committer."""
    rule = for_run(run_object)
    if rule is not None:
        committer.admission = rule
    return committer


class QueueAdmission:
    def __init__(self):
        self.per_request_s = None       # moving average: seconds of the committer per request
        self.refused = 0

    def note_served(self, requests: int, seconds: float) -> None:
        if requests <= 0 or seconds < 0:
            return
        each = float(seconds) / int(requests)
        self.per_request_s = each if self.per_request_s is None else (1 - WEIGHT) * self.per_request_s + WEIGHT * each

    def admits(self, waiting: int, time_left_s: float) -> bool:
        each = self.per_request_s
        if each is None:
            return True                 # nothing measured yet
        if (int(waiting) + 1) * each <= FRACTION * float(time_left_s):
            return True
        self.refused += 1
        return False
