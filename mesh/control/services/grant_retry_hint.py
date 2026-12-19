"""The relay's "ask again in N ms" hint on a refused grant Issue.

A relay refuses ``DynGrant.Issue`` with ``HEAD_BELOW_FLOOR`` or ``HEAD_STALE`` while it adopts a
head another relay committed, with ``RETRY_NOT_LEADER`` while the grant shard has no leader it
can reach, and with ``RETRY_UNAVAILABLE`` "contention after 8 attempts" when it lost the race for
the shard's guarded rows eight times. None of these means the relay is overloaded and all of
them usually clear within a second or two, so the reply says when to ask again
(``StatusReply.retry_after_ms``, field 2, the field every refusal already has). The learner's
rule (``mesh.participant.grant_retry``) obeys a hint in ``[HINT_MIN_MS, HINT_MAX_MS]`` once per
run of refusals, inside the step window and under its request caps.

Selected only by a sealed run parameter: the run object carries a ``relay_tier_policy`` block.
Without it every function here returns what it was given, so the reply bytes do not change.
No environment variable is read.

The values are constants per cause, chosen from what the relay knows at the refusal:

* behind the committed head: the relay has already woken its head observer and, under the same
  sealed block, waited up to two seconds inside the request for the adoption
  (``NativeGrantExecution._cut_for``); adoption normally completes within the next poll.
  ``HEAD_HINT_MS`` = 500.
* not the leader: a forwarding route or a leader lease changed; another relay may answer at
  once and a new leader needs its lease first. ``NOT_LEADER_HINT_MS`` = 1,000.
* contention: the store is healthy and the shard leader is busy with other learners' grants;
  the learner's jitter (up to a quarter more) spreads the second try. ``CONTENTION_HINT_MS`` = 750.

Any other ``RETRY_UNAVAILABLE`` (a saturated grant queue, an unreachable store) and every
overload status keep the reply they had: those are not invitations to ask again soon.
"""
from __future__ import annotations

from typing import Any, Mapping

from mesh.wire.status import DynStatus as D

HINT_MIN_MS = 250
HINT_MAX_MS = 2000
HEAD_HINT_MS = 500
NOT_LEADER_HINT_MS = 1000
CONTENTION_HINT_MS = 750
CONTENTION_DETAIL = 'contention after'

BY_STATUS: dict[D, int] = {
    D.HEAD_BELOW_FLOOR: HEAD_HINT_MS,
    D.HEAD_STALE: HEAD_HINT_MS,
    D.RETRY_NOT_LEADER: NOT_LEADER_HINT_MS,
}


def enabled(run_object: Mapping[str, Any] | None) -> bool:
    """True when the run object seals a relay tier policy block."""
    return isinstance(run_object, Mapping) and isinstance(run_object.get('relay_tier_policy'), Mapping)


def issue_hint_ms(run_object: Mapping[str, Any] | None, status: Any, detail: Any = '', current_ms: int = 0) -> int:
    """``retry_after_ms`` for the reply to an Issue that ended with ``status``.

    ``current_ms`` is what the reply would carry otherwise (the handler's own value, or the hint
    a shard leader put on a forwarded reply) and is returned unchanged when the sealed block is
    absent or the refusal is not one of the causes above. A hint already inside the bounds is
    kept; one above them is cut to ``HINT_MAX_MS``.
    """
    if not enabled(run_object):
        return current_ms
    base = BY_STATUS.get(status)
    if base is None and status == D.RETRY_UNAVAILABLE and isinstance(detail, str) and CONTENTION_DETAIL in detail:
        base = CONTENTION_HINT_MS
    if base is None:
        return current_ms
    given = current_ms if type(current_ms) is int else 0
    if given >= HINT_MIN_MS:
        return min(given, HINT_MAX_MS)
    return base
