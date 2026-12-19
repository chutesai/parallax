"""A withheld header naming a member this home never heard from changes nothing.

Second review, finding F9. Under sealed ``skip_stale_pull`` the relay returns an envelope whose
version is below the committed head WITHOUT its packets. The home cannot check such a header (the
author's signature covers the packet bytes), so the first fix stopped it from changing incarnation,
generation, step time and pacing. It still did two things for a roster member the home had NEVER
authenticated an offer from: it added the member to the set of members heard on this home, and it
gave the member a last-heard time. A relay (trusted to be available, not to say who wrote something)
could so make an absent roster member count as live: the round then waits for it before an early
close, and the false live count goes into the record the home signs.

The rule now: a withheld header refreshes the last-heard time only of a member whose offer this
home has already authenticated; it never adds anyone.

Real components: the real ``TrunkSyncer`` over a real relay intake (``TrunkHome`` on its durable
store, three relays) with ``skip_stale_pull`` on. The attacker has a relay's position and nothing
else: it writes one old-version envelope row naming roster member 3, who has sent nothing.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mesh.runtime.trunk_syncer.wire import ACCEPTED

from tests.runtime.test_trunk_durable_takeover import _make_offer
from tests.runtime.test_trunk_skip_stale_pull import RUN, _fleet, _round

ABSENT = 3          # in the roster, never sent anything to this home


def _second_round(tmp_path: Path, monkeypatch, *, forged_header: bool):
    """Round 0 with members 1 and 2, then round 1 with members 1 and 2, ticked every quarter second
    until it closes. Returns (syncer, seconds until the close, the record)."""
    home, syncer, tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=True)
    assert tr.live_pull is True
    d0 = syncer.state(fid).digest
    _round(home, syncer, now, fid, views, 0, (1, 2))
    if forged_header:
        env, pkts = _make_offer(fragment_id=fid, version=0, node_id=ABSENT, incarnation=1, base_digest=d0,
                                views=views, term=syncer.term, seed=4242)
        env = replace(env, offer_id="old-version-row-naming-3")
        assert home.submit_envelope(RUN, env, pkts)["accepted"] is True, "the relay row exists"
    digest = syncer.state(fid).digest
    for node in (1, 2):
        env, pkts = _make_offer(fragment_id=fid, version=1, node_id=node, incarnation=1, base_digest=digest,
                                views=views, term=syncer.term, seed=710 + node)
        assert home.submit_envelope(RUN, env, pkts)["accepted"] is True
    opened = now[0]
    for _ in range(400):
        records = syncer.tick(now=now[0])
        if records:
            return syncer, round(now[0] - opened, 2), records[0]
        now[0] += 0.25
    raise AssertionError("round 1 never closed")


def test_a_forged_header_for_a_member_never_heard_does_not_change_when_or_how_the_round_closes(tmp_path, monkeypatch):
    clean, clean_wait, clean_rec = _second_round(tmp_path / "clean", monkeypatch, forged_header=False)
    assert ABSENT not in clean._heard and ABSENT not in clean._live
    assert clean_rec.stats["close_early"] == 1.0

    syncer, wait, rec = _second_round(tmp_path / "forged", monkeypatch, forged_header=True)
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1, "the forged row went through the withheld branch"
    # the round closes exactly as it does without the forged row
    assert wait == clean_wait, f"the round closed after {wait} s instead of {clean_wait} s: it waited for a member a relay invented"
    # and nothing about the absent member was recorded
    assert ABSENT not in syncer._heard, "an unauthenticated header added a member to the set heard on this home"
    assert ABSENT not in syncer._live, "an unauthenticated header gave an absent member a last-heard time"
    assert rec.stats["close_early"] == clean_rec.stats["close_early"]
    assert rec.stats["deadline_live_total"] == clean_rec.stats["deadline_live_total"] == 2.0, \
        "the signed record counts a member as live on a relay's word"
    assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} == {1, 2}
    assert rec.digest == clean_rec.digest
    assert syncer.metrics.get("trunk_stale_payload_header_unheard", 0) >= 1


def test_a_member_this_home_has_authenticated_before_is_still_kept_alive_by_its_late_offer(tmp_path, monkeypatch):
    """The reason the branch touches liveness at all, kept: member 3 sent a real offer in round 0
    (authenticated, merged). Its offer for round 1 arrives after that round closed, so the relay
    withholds its packets; the header still refreshes its last-heard time, and the step time stays
    the one of its last authenticated offer."""
    home, syncer, _tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=True)
    rec0, _ = _round(home, syncer, now, fid, views, 0, (1, 2, 3))
    assert {int(c.node_id) for c in rec0.contributors if c.disposition == ACCEPTED} == {1, 2, 3}
    assert ABSENT in syncer._heard
    step_before, heard_before = syncer._live[ABSENT]
    d1 = syncer.state(fid).digest
    _round(home, syncer, now, fid, views, 1, (1, 2))
    _round(home, syncer, now, fid, views, 2, (1, 2), late_from=(ABSENT, d1))
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1
    step_after, heard_after = syncer._live[ABSENT]
    assert heard_after > heard_before, "the late offer of a known member no longer refreshes its last-heard time"
    assert step_after == step_before
    assert int(syncer.roster[ABSENT].incarnation) == 1
