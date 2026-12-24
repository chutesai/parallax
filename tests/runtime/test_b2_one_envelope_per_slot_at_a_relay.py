"""How far a learner's repeated offers get through a REAL relay (the reach of the round-cap flood of
tests/sim/test_b2_hostile_learner_self_framing.py, whose hostile learner hands its offers to the
home's transport directly).

A relay takes ONE envelope per (fragment, version, node, incarnation): a second offer of the same learner
for the same round is refused at the relay and never reaches the home. Each relay judges by its own
store, so a learner can still try one offer per relay.
"""
from __future__ import annotations

import pytest

from mesh.runtime.backbone.trunk_transport import TrunkSendRefused
from tests.runtime.test_trunk_syncer_s3 import _offer, pair, solo  # noqa: F401  (fixtures)


def test_a_second_offer_for_the_same_round_is_refused_at_the_relay(solo):  # noqa: F811
    learner, syncer = solo.learner("a", node_id=3), solo.syncer("a", holder_id=7)
    term = syncer.lease([0])
    _offer(learner, 0, 0, term=term, offer_id="first")
    for k in range(4):
        with pytest.raises(TrunkSendRefused, match="duplicate_version"):
            _offer(learner, 0, 0, term=term, offer_id=f"again-{k}")
    assert [e.offer_id for _s, e, _p in syncer.pull_envelopes([0], 0)] == ["first"]     # the home sees one


def test_one_offer_per_relay_is_what_a_learner_can_try(pair):  # noqa: F811
    """Two relays: the same learner sends a different offer for the same round to each. What the home's
    transport then pulls is recorded here as found (it is the most the round cap can meet through relays)."""
    fid = pair.fragment_homed_at("a")
    syncer = pair.syncer("a", holder_id=7)
    term = syncer.lease([fid])
    sent = []
    for name in ("a", "b"):
        try:
            _offer(pair.learner(name, node_id=3), fid, 0, term=term, offer_id=f"via-{name}")
            sent.append(name)
        except TrunkSendRefused as exc:
            sent.append(f"{name}:refused:{exc}")
    pulled = [e.offer_id for _s, e, _p in syncer.pull_envelopes([fid], 0)]
    assert len(pulled) <= 2 and "via-a" in pulled, (sent, pulled)
    print("FOUND sent", sent, "pulled by the home", pulled)
