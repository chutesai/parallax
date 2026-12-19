"""Learner-side policy for asking the data authority for a grant: when to ask again after a
refusal, how long to wait, how often at most, and when to ask ahead of need.

Pure logic: no I/O, no clock of its own, no environment variables. The real learner's grant
loop (``mesh.data.canon_stream``) and the simulator's learner
(``mesh.participant.backends.synthetic.learner``) both take their retry delays from here, so a
proof with simulated learners exercises the rule the real learner follows.

Selected only by a sealed run parameter: the policy is on when the run object carries an
explicit ``canon_corpus.grant_runtime`` block (the sealed grant runtime the scale profile
selects). Without that block ``enabled`` is false and both callers keep their earlier behaviour.

Bounds (all per learner, whatever the fleet size). The normal rate is one request per grant,
about 1.5 per learner per minute at one grant per 40 s.

* The wait grows with every consecutive refusal and does NOT start over in the next step window:
  after the n-th refusal the next request waits a uniformly random time in ``[hi / 2, hi]`` with
  ``hi`` = 2, 4, 8, 16 s, and from the fifth on a time in ``[STEADY_LO_S, CEIL_S]`` = 20 to 30 s.
  Requests therefore go out at about 0, 1.5, 4.5, 10.5, 22.5 s (at most 5 in the first 25 s,
  which covers a 16 s leader change with the grant arriving a few seconds after the new
  leader), then at most 3 per minute for as long as the refusals last.
* At most ``MAX_ATTEMPTS_PER_WINDOW`` (3) requests in one step window and at most
  ``MAX_ATTEMPTS_PER_MINUTE`` (7) in any 60 s: the hard caps.
* Overload is not failover. RELAY_BUSY, RATE_LIMITED, PENDING and REFUSED_DEADLINE are never
  asked again inside the step window, whatever hint they carry: the next request is no sooner
  than the hint (at most ``CEIL_S``) and the next step. Only RETRY_NOT_LEADER, RETRY_UNAVAILABLE,
  UNKNOWN_COMMIT, HEAD_STALE and HEAD_BELOW_FLOOR are asked again inside the window.
* "Ask again in N ms". A relay that refuses with RETRY_NOT_LEADER, RETRY_UNAVAILABLE, HEAD_STALE
  or HEAD_BELOW_FLOOR because it is catching up with a newer head, is not the shard leader, or
  lost a store race may say when to ask again: a hint of ``HINT_MIN_MS`` (250) or more. The
  hint is clamped to ``HINT_MAX_MS`` (2,000) and the learner waits a uniformly random time in
  ``[hint, 1.25 * hint]`` (so 0.25 to 2.5 s) and asks again inside the same step window. Only
  the first refusal of a run of refusals (``HINT_FAST_RETRIES`` = 1) is answered that fast and
  it does not use up the growing wait; from the second on the growing wait above applies, never
  shorter than the hint. With three requests a window that is: ask, ask again at the hint, ask
  once more 1 to 2 s later, which covers a relay that is up to about 2.5 s behind. Every
  request still counts against both caps. A hint below 250 ms on
  those statuses is the relay's generic busy marker (100 ms), not an invitation: it is treated
  as overload, as before. A zero, negative or unreadable hint is no hint.

Fleet bound for 1,024 learners that ALL hold no grant and are ALL refused: at most
1,024 * 7 / 60 = 120 requests per second averaged over the worst first minute (the normal rate
is about 26 per second), and at most 1,024 * 3 / 60 = 51 per second from then on.

Asking ahead: one step. A learner that holds nothing asks for its next grant at the step before
the one where it will start work on it (``ask_ahead``); it never asks right after completing a
grant and never holds more than one, so a grant waits about one step before work starts and a
refused request has a whole step of retries before it costs anything.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

from mesh.wire.status import DynStatus as D

BASE_S = 1.0            # hi after the n-th refusal is BASE_S * 2**n: 2, 4, 8, 16 s
GROWTH_STEPS = 4        # ... for the first four refusals
STEADY_LO_S = 20.0      # from the fifth refusal on: uniform in [STEADY_LO_S, CEIL_S]
CEIL_S = 30.0
MAX_ATTEMPTS_PER_WINDOW = 3
MAX_ATTEMPTS_PER_MINUTE = 7

# Refusals after which the same request may be asked again INSIDE the step window: the relay or
# the shard leader could not answer (a leader change, a relay that has not yet adopted the head
# another relay committed), or the outcome is unknown and the same request_seq resolves it
# idempotently. Another relay may answer the first three.
IN_WINDOW: frozenset[D] = frozenset({
    D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.UNKNOWN_COMMIT, D.HEAD_STALE, D.HEAD_BELOW_FLOOR,
})
# Refusals that mean the servers are loaded (a full queue, a rate limit, a deadline that ended
# before the commit): asked again under the same growing wait, but never inside the window.
OVERLOAD: frozenset[D] = frozenset({
    D.RELAY_BUSY, D.RATE_LIMITED, D.PENDING, D.REFUSED_DEADLINE,
})
ISSUE_RETRYABLE: frozenset[D] = IN_WINDOW | OVERLOAD
# Not here on purpose: REFUSED_LEAD (the learner already holds what it may hold), REFUSED_AUTH
# (needs a fresh session proof or heartbeat first), REFUSED_REPLAY and every other refusal.
ROTATE_RELAY_ON: frozenset[D] = frozenset({
    D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.UNKNOWN_COMMIT,
})


def enabled(run_object: Mapping[str, Any] | None) -> bool:
    """True when the run object seals an explicit grant runtime block."""
    if not isinstance(run_object, Mapping):
        return False
    corpus = run_object.get("canon_corpus")
    return isinstance(corpus, Mapping) and isinstance(corpus.get("grant_runtime"), Mapping)


def is_retryable(status: Any) -> bool:
    return status in ISSUE_RETRYABLE


def should_rotate(status: Any) -> bool:
    return status in ROTATE_RELAY_ON


# The relay's "ask again in N ms" hint: which refusals may carry one, and its bounds.
HINTED: frozenset[D] = frozenset({
    D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_STALE, D.HEAD_BELOW_FLOOR,
})
HINT_MIN_MS = 250       # below this a hint is the relay's busy marker, not "ask again"
HINT_MAX_MS = 2000      # a larger hint is clamped to this: a relay cannot park a learner
HINT_JITTER = 0.25      # the wait is uniform in [hint, (1 + HINT_JITTER) * hint]
HINT_FAST_RETRIES = 1   # refusals of one run of refusals that are answered at the hint


def _hint_ms(hint_ms: Any) -> int:
    """The hint as a non-negative integer; 0 for none, a negative one or anything unreadable."""
    if isinstance(hint_ms, bool) or not isinstance(hint_ms, (int, float)):
        return 0
    if hint_ms != hint_ms or hint_ms <= 0:      # NaN, zero, negative
        return 0
    return int(min(float(hint_ms), float(0xffffffff)))


def ask_again_hint_s(status: Any, hint_ms: Any = 0) -> float | None:
    """Seconds the relay asked the learner to wait before asking again, clamped to
    ``HINT_MAX_MS``; None when the refusal carries no such hint."""
    ms = _hint_ms(hint_ms)
    if status not in HINTED or ms < HINT_MIN_MS:
        return None
    return min(ms, HINT_MAX_MS) / 1000.0


def retry_in_window(status: Any, hint_ms: Any = 0) -> bool:
    if status not in IN_WINDOW:
        return False
    return _hint_ms(hint_ms) == 0 or ask_again_hint_s(status, hint_ms) is not None


def delay_bounds(failures: int) -> tuple[float, float]:
    """Lower and upper end of the wait after ``failures`` consecutive refusals (>= 1)."""
    n = max(1, int(failures))
    if n > GROWTH_STEPS:
        return STEADY_LO_S, CEIL_S
    hi = BASE_S * (2.0 ** n)
    return hi / 2.0, hi


def complete_retry_delay(rng, attempt: int) -> float:
    """Wait before asking again to complete a grant part after its ``attempt``-th transient refusal.

    The Issue backoff, random inside its bounds (1 to 2 s, 2 to 4 s, 4 to 8 s): a Complete refused with
    REFUSED_DEADLINE or UNKNOWN_COMMIT met a shard leader whose commit queue is over its deadline, and a
    request that comes back within a second keeps it there.
    """
    lo, hi = delay_bounds(max(1, int(attempt)))
    return rng.uniform(lo, hi)


# How many steps before the work on a grant starts a learner holding nothing asks for it. 0: never
# ahead. It was 1 until rung 83f5a0197_h1_n1024 (1,024 learners, 12 relays, steps of 14 s under load):
# a grant asked one step ahead waited longer than its lifetime allows, and 827 completions were refused
# with REFUSED_DEADLINE and 703 with REFUSED_STATE (21 and 0 before asking ahead existed). A refused
# request is asked again inside the window either way, which is what removes the 40 s penalty.
ASK_AHEAD_STEPS = 0


def ask_ahead(steps_to_work: int, held: int) -> bool:
    """Ask for the next grant ``ASK_AHEAD_STEPS`` steps before work on it starts (0: never ahead),
    and only when holding nothing."""
    return int(held) == 0 and ASK_AHEAD_STEPS > 0 and 0 < int(steps_to_work) <= ASK_AHEAD_STEPS


class IssueRetry:
    """Per-learner state of the rule above. The caller supplies the clock and the random source.

    ``may_attempt(now)`` says whether a request may be sent now (due time, window cap, minute
    cap); ``note_attempt(now)`` records one; ``note_refusal(now, status, hint_ms)`` returns the
    wait before the next one (``None`` when the refusal is not one to ask again about soon);
    ``note_success()`` clears the run of refusals; ``new_window()`` starts the next step window.
    """

    def __init__(self, rng, *, per_window: int = MAX_ATTEMPTS_PER_WINDOW,
                 per_minute: int = MAX_ATTEMPTS_PER_MINUTE) -> None:
        self._rng = rng
        self.per_window = max(1, int(per_window))
        self.per_minute = max(1, int(per_minute))
        self.failures = 0
        self.hinted = 0          # refusals of this run of refusals answered at the relay's hint
        self.window_attempts = 0
        self.due = 0.0
        self._recent: deque[float] = deque()
        # counters for a proof
        self.attempts_total = 0
        self.retries_in_window = 0
        self.window_attempts_max = 0
        self.minute_attempts_max = 0
        self.cap_hits = 0
        self.hint_waits = 0

    def new_window(self) -> None:
        self.window_attempts = 0

    def _trim(self, now: float) -> None:
        while self._recent and now - self._recent[0] >= 60.0:
            self._recent.popleft()

    def budget_wait(self, now: float) -> float:
        """Seconds until the minute cap allows another request (0 when it does now)."""
        self._trim(now)
        if len(self._recent) < self.per_minute:
            return 0.0
        return max(0.0, 60.0 - (now - self._recent[0]))

    def may_attempt(self, now: float) -> bool:
        if now < self.due:
            return False
        if self.window_attempts >= self.per_window or self.budget_wait(now) > 0.0:
            self.cap_hits += 1
            return False
        return True

    def note_attempt(self, now: float) -> None:
        self._trim(now)
        self._recent.append(now)
        self.attempts_total += 1
        if self.window_attempts >= 1:
            self.retries_in_window += 1
        self.window_attempts += 1
        self.window_attempts_max = max(self.window_attempts_max, self.window_attempts)
        self.minute_attempts_max = max(self.minute_attempts_max, len(self._recent))

    def next_delay(self) -> float:
        lo, hi = delay_bounds(self.failures)
        return lo + (hi - lo) * float(self._rng.random())

    def note_refusal(self, now: float, status: Any, hint_ms: int = 0, *, window_left_s: float = 0.0) -> float | None:
        """Record a refusal and return the wait before the next request. ``window_left_s`` is the
        time to the caller's next step (0 when it has no steps). None, and nothing recorded, for a
        refusal this rule does not cover."""
        if not is_retryable(status):
            return None
        ask_s = ask_again_hint_s(status, hint_ms)
        if ask_s is not None and self.hinted < HINT_FAST_RETRIES:
            # The relay said when: wait that long, a little longer at random, and ask again in
            # this window. The growing wait is kept for what follows.
            self.hinted += 1
            self.hint_waits += 1
            wait = ask_s * (1.0 + HINT_JITTER * float(self._rng.random()))
        else:
            self.failures += 1
            wait = self.next_delay()
            if ask_s is not None:
                wait = max(wait, ask_s)
            elif not retry_in_window(status, hint_ms):
                hint_s = min(CEIL_S, _hint_ms(hint_ms) / 1000.0)
                wait = max(wait, hint_s, max(0.0, float(window_left_s)))
        wait = max(wait, self.budget_wait(now))
        self.due = now + wait
        return wait

    def note_success(self) -> None:
        self.failures = 0
        self.hinted = 0
        self.due = 0.0

    def counters(self) -> dict[str, int]:
        return {
            "grant_issue_attempts": self.attempts_total,
            "grant_issue_retries_in_window": self.retries_in_window,
            "grant_issue_window_attempts_max": self.window_attempts_max,
            "grant_issue_minute_attempts_max": self.minute_attempts_max,
            "grant_issue_cap_hits": self.cap_hits,
            **({"grant_issue_hint_waits": self.hint_waits} if self.hint_waits else {}),
        }
