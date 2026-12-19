"""A payload-withheld envelope (sealed ``skip_stale_pull``) changes no identity state.

Under ``skip_stale_pull`` the relay returns an envelope whose version is below
the committed head WITHOUT its packets. The home cannot check anything about
such an envelope: the learner's signature covers the packet bytes, and the
branch never runs the offer authentication, the run epoch, the term, or the
incarnation check that ``intake`` runs. Whatever the header says is therefore
only a claim of whoever wrote the relay's row.

The attacker here has the position the trust model gives a relay (trusted for
availability, NOT for authorship): it writes, through the real relay home, an
old-version envelope that names an honest learner with a forged incarnation
or a forged fragment generation. The honest learner's next offers must still
be admitted, and nothing the forged header claims may be recorded.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mesh.runtime.trunk_syncer.wire import ACCEPTED

from tests.runtime.test_trunk_durable_takeover import _make_offer
from tests.runtime.test_trunk_skip_stale_pull import RUN, _fleet, _round

VICTIM = 1


def _open(tmp_path: Path, monkeypatch):
    home, syncer, tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=True)
    assert tr.live_pull is True
    d0 = syncer.state(fid).digest
    rec1, _ = _round(home, syncer, now, fid, views, 0, (1, 2))
    assert {int(c.node_id) for c in rec1.contributors if c.disposition == ACCEPTED} == {1, 2}
    return home, syncer, now, fid, views, d0


def _attacker_writes_stale_header(home, syncer, fid, views, d0, **forged):
    """The attacker's only act: one envelope for the closed version 0 naming the victim."""
    env, pkts = _make_offer(fragment_id=fid, version=0, node_id=VICTIM, incarnation=1, base_digest=d0,
                            views=views, term=syncer.term, seed=4242)
    env = replace(env, offer_id="forged-" + "-".join(f"{k}{v}" for k, v in sorted(forged.items())), **forged)
    assert home.submit_envelope(RUN, env, pkts)["accepted"] is True, "the relay row exists (attacker has relay position)"


def _victim_still_merges(home, syncer, now, fid, views):
    before = dict(syncer.metrics)
    rec, _ = _round(home, syncer, now, fid, views, 1, (1, 2))
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1, "the forged envelope went through the withheld branch"
    accepted = {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED}
    refused = [(int(c.node_id), c.disposition) for c in rec.contributors if c.disposition != ACCEPTED]
    assert VICTIM in accepted, f"honest learner locked out by an unauthenticated header: accepted={accepted} refused={refused}"
    assert syncer.metrics.get("trunk_refused:stale_incarnation", 0) == before.get("trunk_refused:stale_incarnation", 0)
    assert syncer.metrics.get("trunk_refused:stale_generation", 0) == before.get("trunk_refused:stale_generation", 0)


def test_forged_incarnation_in_a_withheld_envelope_does_not_lock_out_the_learner(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views, d0 = _open(tmp_path, monkeypatch)
    _attacker_writes_stale_header(home, syncer, fid, views, d0, incarnation=1 << 40)
    _victim_still_merges(home, syncer, now, fid, views)
    assert int(syncer.roster[VICTIM].incarnation) == 1
    assert syncer.metrics.get("trunk_incarnation_bump", 0) == 0


def test_forged_generation_in_a_withheld_envelope_does_not_lock_out_the_learner(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views, d0 = _open(tmp_path, monkeypatch)
    _attacker_writes_stale_header(home, syncer, fid, views, d0, fragment_generation=1 << 60)
    _victim_still_merges(home, syncer, now, fid, views)
    assert syncer._generations[fid].get(f"{VICTIM}:1", 0) == 0
    assert syncer.metrics.get("trunk_fragment_generation_bump", 0) == 0


def test_forged_step_time_in_a_withheld_envelope_is_not_recorded(tmp_path: Path, monkeypatch):
    """Node 3 is a member that has sent nothing yet: a header written in its name claims a day-long step."""
    home, syncer, now, fid, views, d0 = _open(tmp_path, monkeypatch)
    env, pkts = _make_offer(fragment_id=fid, version=0, node_id=3, incarnation=1, base_digest=d0,
                            views=views, term=syncer.term, seed=778)
    env = replace(env, step_s=86_400.0, offer_id="forged-step")
    assert home.submit_envelope(RUN, env, pkts)["accepted"] is True
    _round(home, syncer, now, fid, views, 1, (1, 2))
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1
    assert syncer._live.get(3, (0.0, 0.0))[0] != 86_400.0, "an unauthenticated step time reached the liveness table"
    assert 3 not in syncer._clocks[fid]._reported, "an unauthenticated step time reached the fragment clock"
    assert 3 not in syncer._pacing_reports


def test_a_withheld_envelope_of_another_run_epoch_or_a_non_member_marks_nobody_live(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views, d0 = _open(tmp_path, monkeypatch)
    # node 3 is a roster member that has never sent anything
    assert 3 not in syncer._live
    env, pkts = _make_offer(fragment_id=fid, version=0, node_id=3, incarnation=1, base_digest=d0,
                            views=views, term=syncer.term, seed=777)
    env = replace(env, run_epoch=7, offer_id="forged-epoch")
    assert home.submit_envelope(RUN, env, pkts)["accepted"] is True
    _round(home, syncer, now, fid, views, 1, (1, 2))
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1
    assert 3 not in syncer._live and 3 not in syncer._heard


def test_a_late_header_of_a_member_never_heard_marks_nobody_alive(tmp_path: Path, monkeypatch):
    """This test used to pin that node 3, which had never sent anything this home authenticated, became
    live and heard through one withheld header. That is the behaviour the second review's finding F9
    describes (the header is the relay's word: a relay could make an absent roster member count as
    live), so the expectation is reversed. A member this home HAS authenticated is still kept alive by
    its late offers: tests/runtime/test_f9_withheld_header_of_an_unheard_member.py."""
    home, syncer, now, fid, views, d0 = _open(tmp_path, monkeypatch)
    _round(home, syncer, now, fid, views, 1, (1, 2), late_from=(3, d0))
    assert syncer.metrics["trunk_stale_payload_skipped"] >= 1
    assert 3 not in syncer._live and 3 not in syncer._heard
    assert int(syncer.roster[3].incarnation) == 1
