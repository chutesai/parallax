"""Sealed fragment-coverage schedule (TRUNK_COVERAGE.md).

The unit of scheduling is the fragment ROUND (fragment ``p`` at base version
``v``), never a learner's local step counter. Rounds are grouped in
ROTATIONS: a rotation of fragment ``p`` starts at some version ``s`` with a
strata count ``M`` and covers the ``M`` rounds ``s .. s + M - 1``. A learner
is *scheduled* for round ``(p, v)`` of that rotation when::

    (coverage_class(salt, p, node_id, M) + v) % M == 0

where ``salt`` is the record digest of version ``s``. So inside a rotation
every learner is scheduled exactly once, the learners of one round are a
``1/M`` hash class of the fleet (about ``N / M`` offers on every fragment at
the same time), and neither the join time, the step counter nor the step time
of a learner enters the schedule.

The home publishes the plan in every committed record: ``cov.m`` and
``cov.rot`` are the strata count and the rotation start of the round that
opens at that record's version (version 0, which has no record, is ``M = 1``;
an unstamped record means ``M = 1`` starting there). The salt is not known
before the rotation starts, and the home schedules only learners it had
admitted before that moment, so an identity cannot be made to fit a chosen
class of a rotation it can still take part in.

``next_rotation_strata`` sizes the next rotation from the learners that took
part in the one that just ended. Everything here is pure (no clock, no I/O).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

STAT_M = "cov.m"
STAT_ROT = "cov.rot"
NOT_SCHEDULED = "not_scheduled"
MAX_STRATA = 4096
TARGET_FILL = 0.75      # a round is sized for 3/4 of the cap, so a hash class rarely overflows it


def _h64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def coverage_class(salt: str, fragment_id: int, node_id: int, strata: int) -> int:
    """The learner's class in ``[0, strata)`` for one fragment in one rotation."""
    m = max(1, int(strata))
    if m == 1:
        return 0
    return _h64(f"trunk-coverage:{salt}:{int(fragment_id)}:{int(node_id)}") % m


def scheduled(salt: str, fragment_id: int, version: int, node_id: int, strata: int) -> bool:
    """True when ``node_id`` may offer to round ``(fragment_id, version)``."""
    m = max(1, int(strata))
    if m == 1:
        return True
    return (coverage_class(salt, fragment_id, node_id, m) + int(version)) % m == 0


def _target(cap_k: int) -> float:
    return max(1.0, TARGET_FILL * int(cap_k))


def strata_for_fleet(n_learners: int, cap_k: int) -> int:
    """Strata count that puts about ``TARGET_FILL x cap_k`` of ``n_learners``
    in a round. A hash class of that mean size has a standard deviation of
    about its square root, so at a cap of 64 a class of 48 +- 7 overflows the
    cap only about once in a hundred."""
    k = int(cap_k)
    if k <= 0:
        return 1
    return max(1, min(MAX_STRATA, math.ceil(max(0, int(n_learners)) / _target(k))))


LATE_SHARE_BACK_OFF = 0.20   # above this share of late participants the next rotation asks each learner for less
LATE_SHARE_RELAX = 0.05      # below it the count may come down again
MIN_CLASS = 8                # lateness never thins a round below about this many learners


def genesis_strata(floor: int) -> int:
    """Strata count of the rotation that starts at version 0. There is no
    record to carry a plan for it, so it is the sealed ``coverage_min_strata``
    (one stratum when that is not sealed), which both sides read from the run."""
    return max(1, min(MAX_STRATA, int(floor)))


def next_rotation_strata(prev: int, participants: int, cap_k: int, *, roster_n: int = 0, late: int = 0,
                         floor: int = 0, first_plan: bool = False, replan: bool = False) -> int:
    """Strata count of the rotation that follows one of ``prev`` strata.

    ``participants`` is the number of distinct learners whose scheduled offer
    reached the home during the rotation that just ended (every learner has
    exactly one turn in it), in time or after its round had closed, plus the
    learners admitted while it ran. ``late`` is how many of them were late.

    Two things size the next rotation:

    * the head count: a round should carry ``TARGET_FILL x cap_k`` of the
      participants, so at least ``strata_for_fleet(participants)`` strata;
    * the learners' own capacity: a learner asked for ``fragments / M``
      offers per round that delivers a good part of them after the round has
      closed is asked for too many. More strata means fewer offers per
      learner per round, all of them in time, and a LARGER merged cohort than
      the same learners manage when they are late. So with more than
      ``LATE_SHARE_BACK_OFF`` late the count grows by that share, up to twice
      the head count's own answer, and it comes back down (by a quarter per
      rotation) only when almost nobody is.

    Bounds: never below three quarters of the previous count (one silent
    rotation cannot call the whole fleet in); the head count never asks for
    more strata than the admitted roster could fill; and lateness never thins
    a round below about ``MIN_CLASS`` learners of that roster.

    ``floor`` is the sealed ``coverage_min_strata``: a learner is never asked
    for more than ``fragments / floor`` offers per round, which bounds its
    upload whatever the fleet size. It gives way only where it would leave
    fewer than ``MIN_CLASS`` roster members to a round.

    ``first_plan`` (the rotation that started at version 0 is ending): the
    genesis rounds are no head count, because learners are still arriving and
    a fleet that starts all at once can choke its relays before a single
    round fills, so the admitted roster is counted too. Sizing too high costs
    thin rounds for one rotation; sizing too low keeps everybody offering to
    everything and never recovers.

    ``replan`` (a round got almost nobody and the rotation is being cut
    short): the three-quarters rule is waived, the head count decides."""
    k = int(cap_k)
    if k <= 0:
        return 1
    prev = max(1, int(prev))
    took_part = max(0, int(participants))
    by_head_count = strata_for_fleet(max(took_part, int(roster_n)) if first_plan else took_part, k)
    if int(roster_n) > 0:
        by_head_count = min(by_head_count, strata_for_fleet(int(roster_n), k))
    late_share = (max(0, int(late)) / took_part) if took_part else 0.0
    if late_share > LATE_SHARE_BACK_OFF:
        # Lateness that does not go away when learners are asked for less is not about how much
        # they are asked for: the back-off may at most halve a round (twice the head count).
        late_cap = max(2 * by_head_count, int(floor), 1)
        out = max(by_head_count, min(prev + math.ceil(prev * late_share), late_cap))
    elif replan:
        out = by_head_count
    elif late_share < LATE_SHARE_RELAX:
        out = max(by_head_count, math.floor(prev * 0.75))
    else:
        out = max(by_head_count, prev)
    out = max(1, out)
    if int(floor) > 1:
        out = max(out, int(floor))
    if int(roster_n) > 0:
        out = min(out, max(1, strata_for_fleet(int(roster_n), k), int(roster_n) // MIN_CLASS))
    return max(1, min(MAX_STRATA, out))


def plan_from_stats(stats: Any, version: int) -> tuple[int, int]:
    """``(strata, rotation start)`` of the round that opens at ``version``,
    as stamped by the record that created that version. An unstamped or
    malformed stamp means one stratum starting at ``version``."""
    version = int(version)
    try:
        strata = int(float(stats.get(STAT_M)))
        start = int(float(stats.get(STAT_ROT)))
    except (AttributeError, TypeError, ValueError):
        return 1, version
    if not (1 <= strata <= MAX_STRATA) or not (0 <= start <= version < start + strata):
        return 1, version
    return strata, start


def rotation_continues(strata: int, start: int, version: int) -> bool:
    """True when the round at ``version`` still belongs to the rotation."""
    return int(start) <= int(version) < int(start) + max(1, int(strata))


def identity_phase(seed: int | str, node_id: int, modulus: int) -> int:
    """A per-learner starting offset in ``[0, modulus)`` from its identity."""
    m = max(1, int(modulus))
    return _h64(f"trunk-coverage-phase:{seed}:{int(node_id)}") % m
