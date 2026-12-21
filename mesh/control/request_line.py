"""Sealed ``relay_tier_policy.request_line``: a relay's requests spend less time in line at its store.

Without the key nothing here runs.

Measured at 1,024 learners (unpublished engineering notes section 6, an unpublished measurement): every request of a relay
that touches its store takes ``BackboneStore._lock``, a first-come-first-served lock. The learners of one
step offer the same trunk fragment at the same time; its home relay then has more than 200 handler threads
in that line (238 seen; 315 in line at one moment), and the intake of ONE offer went to the back of the
line six times (two head reads, the lease, two duplicate lookups, the append): 3.6 to 4.2 s per turn, 10
to 18 s per offer. The synthetic learner's loop waits for the offer, so its next grant slides, and a grant
cycle of 47 s passes the 60 s of the ladder's window. The mirrors' reads of the head stand in the same line.

* ``trunk_reads_outside_the_line`` (true): the three single-row reads of that path (the fragment's head,
  the lease, an envelope lookup: ``BackboneStore.trunk_head``, ``trunk_lease_load``, ``trunk_env_lookup``)
  use the store's pooled read-only connections, the mechanism the mailbox fence loaders already use
  (``_ro_fetchone``: the database is in write-ahead mode, so a reader does not wait for the writer and sees
  every committed row). A read made by a thread that holds the store's lock (inside its own transaction)
  stays on the writer's connection, and so does a read when the pool has no connection or fails. The
  intake of an accepted offer then takes one turn in the line (the append, which checks duplicates again
  inside its transaction) instead of six.
* With the key sealed a request handler that ends in the control store client's ``StoreUnavailable`` (the
  request's own deadline passed before it could be sent, or the store did not answer in time) logs one
  warning line. The answer to the caller is the same RETRY_UNAVAILABLE as without the key; without it the
  line is an error with a traceback, which the ladder counts as an unexplained error (a rung with no kill
  at all failed its check f on exactly this line: ``n1``). Any other exception of a handler is logged as
  before. The turn of an elected service of the relay is one warning line in TWO places only, each told by
  a mark set where the exception is raised: the lease revoke of a retiring lead that ends in
  ``StoreUnavailable`` or ``AmbiguousCommit`` (rung ``f38176ce1_p02_s202``: it met a broken connection to
  the control store), and a read that could not be sent before its own deadline (``StoreUnavailable``).
  The service loop tries again exactly as it does without the key. Any other ``AmbiguousCommit`` or
  ``StoreUnavailable`` in a turn (a head, a grant or a projection row whose outcome is unknown) stays the
  error with its traceback, which the ladder's check f counts.
* a warning line of this key is for a refusal while the store serves others. When the failures of a relay
  component go on for more than ``SUSTAINED_S`` (10 s) with no answer of the store in between, every
  further line is the error with its traceback again until the store answers (``StoreTrouble``): a
  control store that is down is never hidden behind warning lines.
"""
from __future__ import annotations

import time
from collections.abc import Mapping

from mesh.wire.status import DynError, DynStatus as D

KEY = "request_line"


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, "trunk_reads_outside_the_line": true}``, nothing else."""
    if (not isinstance(value, Mapping) or set(value) != {"v", "trunk_reads_outside_the_line"}
            or type(value["v"]) is not int or value["v"] != 1
            or value["trunk_reads_outside_the_line"] is not True):
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.{KEY} must be {{v: 1, trunk_reads_outside_the_line: true}}")
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object, or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


#: A run of control-store failures that lasts longer than this is an outage, not a refusal under load: its
#: lines are errors with their traceback again, as without the key.
SUSTAINED_S = 10.0


def _monotonic() -> float:
    return time.monotonic()


class StoreTrouble:
    """When the present run of control-store failures of one relay component began.

    The warning line of the sealed request line was made for a request that is refused under load while
    the store goes on serving others. It also swallowed the lines of a store that does not answer at all:
    a whole outage logged no error. ``sustained`` is told of every failure that would be a warning line
    and says whether the run it belongs to has lasted over ``SUSTAINED_S``; the caller then logs the
    error. A run ends when the store client answers a request after the run began (the client's
    ``last_reply_monotonic``); for a store object that does not say, when no failure was seen for
    ``SUSTAINED_S``."""

    def __init__(self) -> None:
        self.since: float | None = None
        self.last: float | None = None

    def sustained(self, store=None) -> bool:
        now = _monotonic()
        last_reply = getattr(store, "last_reply_monotonic", None)
        if type(last_reply) not in (int, float):
            last_reply = None
        if (self.since is None
                or (last_reply is not None and last_reply > self.since)
                or (last_reply is None and self.last is not None and now - self.last > SUSTAINED_S)):
            self.since = now
        self.last = now
        return now - self.since > SUSTAINED_S
