"""One slow relay must not keep out a learner whose outside time is silent.

The reviewer's scene (three relay time signers, one holds its answer 5.1 s) is refused by the rule of a
run that does not seal `outage.start_relay_majority`; that rule is unchanged (pinned below). The majority
rule of the coordinator's ruling drops a sample whose own uncertainty is past the bound, so that scene
passes under it. What was missing: a relay that holds its answer back for just UNDER the bound stayed a
valid sample, and the reference took the LARGEST uncertainty among the valid samples: the learner was
still kept out by one relay. The uncertainty now covers the range of offsets the honest samples allow.
"""
from __future__ import annotations

import itertools
import random

from mesh.node_supervisor.self_check import (
    clock_within_bound, relay_clock_status, relay_majority_clock_status, relay_majority_needed,
)

T = 1_700_000_000_000
SKEW = 5000


def _sample(offset_ms: int, half_trip_ms: int, signer: bytes):
    """A learner whose clock is `offset_ms` ahead asks at local T and hears back after two half trips."""
    return (T, T + 2 * half_trip_ms, T + half_trip_ms - offset_ms, signer)


def test_the_reviewer_s_scene_is_refused_without_the_key_and_passes_under_the_majority_rule():
    rows = [_sample(0, 5, b"honest-1"), _sample(0, 5, b"honest-2"), _sample(0, 2550, b"slow")]
    plain = relay_clock_status(rows, signers_required=3)
    assert plain.uncertainty_ms == 2550.0 and clock_within_bound(plain, SKEW) is False     # unchanged without the key
    st = relay_majority_clock_status(rows, sampled=3, max_skew_ms=SKEW)
    assert st.signed == 2 and clock_within_bound(st, SKEW) is True


def test_a_relay_that_answers_just_inside_the_bound_does_not_keep_the_learner_out():
    # the learner is 20 ms ahead; two relays answer in 10 ms, the third after 4.98 s (uncertainty 2,490 ms)
    rows = [_sample(20, 5, b"honest-1"), _sample(20, 5, b"honest-2"), _sample(20, 2490, b"slow")]
    st = relay_majority_clock_status(rows, sampled=3, max_skew_ms=SKEW)
    assert st.error is None and st.signed == 3
    assert clock_within_bound(st, SKEW) is True, st
    assert 15.0 <= st.offset_ms - st.uncertainty_ms and st.offset_ms + st.uncertainty_ms <= 25.0
    # five sampled, two slow: the same
    rows5 = rows + [_sample(20, 7, b"honest-3"), _sample(20, 2400, b"slow-2")]
    st5 = relay_majority_clock_status(rows5, sampled=5, max_skew_ms=SKEW)
    assert st5.signed == 5 and clock_within_bound(st5, SKEW) is True


def test_a_lying_relay_still_moves_nothing_and_a_learner_that_is_off_is_still_refused():
    # one relay lies by 4 s with a tight answer: the reference stays with the two honest ones
    rows = [_sample(20, 5, b"honest-1"), _sample(20, 5, b"honest-2"), _sample(4000, 5, b"liar")]
    st = relay_majority_clock_status(rows, sampled=3, max_skew_ms=SKEW)
    assert clock_within_bound(st, SKEW) is True and 15.0 <= st.offset_ms <= 25.0
    # a learner that IS 3 s off is refused whatever one relay says in its favour
    for third in (_sample(0, 5, b"liar"), _sample(3000, 2490, b"slow"), _sample(-4000, 5, b"liar")):
        off = relay_majority_clock_status([_sample(3000, 5, b"honest-1"), _sample(3000, 5, b"honest-2"), third],
                                          sampled=3, max_skew_ms=SKEW)
        assert clock_within_bound(off, SKEW) is False, (third, off)
    # two of three answering, one of them lying: the two contradict each other; the old value stands
    two = relay_majority_clock_status([_sample(20, 5, b"honest-1"), _sample(4000, 5, b"liar")], sampled=3, max_skew_ms=SKEW)
    assert two.offset_ms == 4000.0 and two.uncertainty_ms == 5.0 and clock_within_bound(two, SKEW) is False


def _old(rows, sampled):
    """The reference before this change: the median offset with the largest uncertainty."""
    best = {}
    for sent, received, signed, signer in rows:
        one = ((sent + received) / 2.0 - signed, max(1.0, (received - sent) / 2.0))
        if one[1] <= SKEW / 2.0 and (signer not in best or one[1] < best[signer][1]):
            best[signer] = one
    usable = sorted(best.values())
    n = len(usable)
    if n < relay_majority_needed(sampled):
        return None
    if n % 2:
        off = usable[n // 2][0]
    else:
        low, high = usable[n // 2 - 1][0], usable[n // 2][0]
        off = low if abs(low) > abs(high) else high
    return abs(off) + max(u for _o, u in usable) <= SKEW / 2.0


def test_property_no_learner_the_old_reference_admitted_is_refused_and_the_truth_is_always_inside():
    rng = random.Random(20261218)
    admitted_more = 0
    for _ in range(4000):
        sampled = rng.choice((1, 2, 3, 4, 5))
        needed = relay_majority_needed(sampled)
        bad = rng.randint(0, sampled - needed)                 # lying or silent: fewer than half
        silent = rng.randint(0, bad)
        true_offset = rng.choice((0, 20, -300, 1500, -2400, 2600, -4000))
        rows = []
        for i in range(sampled - silent):
            lying = i < bad - silent
            # an honest relay answers inside the bound (one that does not is one of the `bad`)
            half = rng.choice((1, 5, 40, 900, 2490, 2600) if lying else (1, 5, 40, 900, 2490))
            rows.append(_sample(rng.randint(-6000, 6000) if lying else true_offset, half, b"r%d" % i))
        st = relay_majority_clock_status(rows, sampled=sampled, max_skew_ms=SKEW)
        old = _old(rows, sampled)
        if old is None:
            assert st.error is not None
            continue
        new = clock_within_bound(st, SKEW)
        assert new or not old, (rows, st)                       # never stricter than before
        admitted_more += int(new and not old)
        if new:
            # sound: an admitted learner's true offset is inside what the reference says, and in the bound
            assert st.offset_ms - st.uncertainty_ms - 1.0 <= true_offset <= st.offset_ms + st.uncertainty_ms + 1.0, (rows, st)
            assert abs(true_offset) <= SKEW / 2.0
    assert admitted_more > 50
