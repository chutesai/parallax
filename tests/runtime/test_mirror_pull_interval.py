"""Sealed ``relay_tier_policy.relay_capacity.mirror_pull_min_ms``: a mirror pulls a fragment's records from its
home at most once per sealed interval while learners ask about that fragment all the time.

Two REAL relays (``serve()``, real stores, real gRPC between them and from the callers: the fixture of
tests/runtime/test_trunk_syncer_s3.py), a real syncer client publishing at the home and a real learner client
polling the relay that is NOT the fragment's home.

Measured at 1,024 learners (an unpublished measurement): fetch calls are nine tenths of a relay's bulk request
threads, the largest group of its processor time, and every relay pulls every foreign fragment from its home
once a second because learners ask all the time. The first test counts those pulls: it FAILS on the tree
before the change (one pull a second).
"""
from __future__ import annotations

import time

import pytest

from tests.runtime.test_trunk_syncer_s3 import (  # noqa: F401  (real relays)
    RUN, Relays, _clean_env, _publish_chain, _wait, pair,
)

SEALED = {"v": 1, "mirror_pull_min_ms": 3000}


def _seal(servicer):
    """Give the relay a run object that seals the block BEFORE it builds its trunk home, so that the relay's
    own wiring applies it (mesh/runtime/backbone/server.py: trunk_home). On the tree before the change the
    block means nothing to the relay."""
    assert servicer._trunk_home is None, "the trunk home must not exist yet"
    servicer.dyn_run_object = {"relay_tier_policy": {"v": 1, "relay_count": 3, "classed_admission": True,
                                                     "relay_capacity": dict(SEALED)}}


def _poll_for(learner, fragment, since, seconds):
    end = time.monotonic() + seconds
    n = 0
    while time.monotonic() < end:
        learner.poll_records(fragment, since)
        n += 1
        time.sleep(0.05)
    return n


def test_a_mirror_pulls_a_fragment_from_its_home_once_per_sealed_interval(pair):  # noqa: F811
    """FAILS on the tree before the change: about one pull a second (5 or 6 in 5.5 s)."""
    _seal(pair.servicers["b"])
    fa = pair.fragment_homed_at("a")
    home_b = pair.servicers["b"].trunk_home()
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    learner_a, learner_b = pair.learner("a", node_id=0), pair.learner("b", node_id=1)
    _publish_chain(syncer_a, learner_a, fa, (1, 2))
    _wait(lambda: (pair.servicers["b"].store.trunk_head(RUN, fa) or {}).get("version") == 2)
    learner_b.poll_records(fa, 2)                       # the first poll pulls
    before = home_b.metrics.get("mirror_pulls", 0)
    polls = _poll_for(learner_b, fa, 2, 5.5)
    pulls = home_b.metrics.get("mirror_pulls", 0) - before
    assert polls >= 40, polls
    assert pulls <= 2, f"{pulls} pulls of one fragment from its home in 5.5 s of {polls} learner polls"
    assert home_b.mirror_pull_min_s == 3.0


def test_without_the_key_the_interval_is_the_bases(pair):  # noqa: F811
    fa = pair.fragment_homed_at("a")
    home_b = pair.servicers["b"].trunk_home()
    assert home_b.mirror_pull_min_s == 1.0
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    learner_a, learner_b = pair.learner("a", node_id=0), pair.learner("b", node_id=1)
    _publish_chain(syncer_a, learner_a, fa, (1,))
    _wait(lambda: (pair.servicers["b"].store.trunk_head(RUN, fa) or {}).get("version") == 1)
    learner_b.poll_records(fa, 1)
    before = home_b.metrics.get("mirror_pulls", 0)
    _poll_for(learner_b, fa, 1, 3.6)
    assert home_b.metrics.get("mirror_pulls", 0) - before >= 3


def test_a_new_version_reaches_a_learner_through_the_mirror_without_waiting_for_the_interval(pair):  # noqa: F811
    """The home pushes a published record to its mirrors; the pull is what repairs a push that was lost.
    With the key sealed a learner polling the mirror still has the new version within a second."""
    _seal(pair.servicers["b"])
    fa = pair.fragment_homed_at("a")
    home_b = pair.servicers["b"].trunk_home()
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    learner_a, learner_b = pair.learner("a", node_id=0), pair.learner("b", node_id=1)
    chain, last = _publish_chain(syncer_a, learner_a, fa, (1,))
    _wait(lambda: (pair.servicers["b"].store.trunk_head(RUN, fa) or {}).get("version") == 1)
    learner_b.poll_records(fa, 1)                       # a pull just happened: the next is 3 s away
    t0 = time.monotonic()
    more, _last = _publish_chain(syncer_a, learner_a, fa, (2,), prev=last)
    got = None
    while time.monotonic() - t0 < 2.5:
        got = learner_b.poll_records(fa, 1)
        if got:
            break
        time.sleep(0.05)
    took = time.monotonic() - t0
    assert got and got[0][0].version == 2, got
    assert took < 2.5 and home_b.mirror_pull_min_s == 3.0, took
    # the stale-chain guard and the head are unchanged: the head read through the mirror is the home's
    assert learner_b.head(fa) == (2, more[2][0].digest)


def test_the_block_validates_the_interval():
    from mesh.control import relay_capacity as RC
    from mesh.wire.status import DynError
    assert RC.mirror_pull_min_s({}) is None
    assert RC.mirror_pull_min_s({"relay_tier_policy": {"relay_capacity": {"v": 1, "native_encoder": True}}}) is None
    assert RC.mirror_pull_min_s({"relay_tier_policy": {"relay_capacity": dict(SEALED)}}) == 3.0
    for bad in (999, 10001, 3000.0, "3000", True, None):
        with pytest.raises(DynError):
            RC.validate({"v": 1, "mirror_pull_min_ms": bad})
