"""A home that adopts a fragment in the middle of a rotation runs the adopted
round on the plan the previous home stamped.

Under the coverage schedule only the scheduled class of learners sends an
offer for a round, once. A surviving home that takes a dead home's fragment
over holds none of the fragment's records, so it could not rebuild that plan:
it opened the adopted round WITHOUT the schedule, on its own roster-ordered
stratum of ``max_cohort_per_round`` learners, most of whom were not sending.
The round then had too few admitted offers to close on the clock (measured:
3 and 4 of 8 dead fragments committed on a survivor within the 45 s window;
8 of 8 before the schedule). The adopting home now reads the stamp of the
adopted version, and the digest of the rotation's first version, from the
relay with the rest of the replay.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import coverage as COV
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerLoopConfig,
    TrunkSyncer,
    adopt_fragment_from_transport,
    pub_digest,
)
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_trunk_scale_ingest_poll_homes import _Clock, _make_offer, _make_view, _PagedHub

N, CAP, CLOCK_S = 40, 8, 10.0


def _fleet():
    clk = _Clock(1000.0)
    hub = _PagedHub(page_size=64)
    v0 = _make_view(0, 64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, v0)
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, N + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True)
          for i in range(1, N + 1)}
    bounds = Bounds(bounds_id="test-adopted-schedule", min_quorum_owners=1)
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0,
                       min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=2, H=4, tau=1, min_cohort=2, quorum_owners=1, small_fleet_cohort=False, dynamic_roster=True,
        live_roster_rounds=True, fold_at_intake=True, paged_ingest=True, absolute_every=1, close_budget="10",
        step_s_init=1.0, weight_quality_exp=0.0, max_cohort_per_round=CAP, fixed_round_clock_s=CLOCK_S,
        streaming_intake_decode=True, coverage_spread=True,
    )

    def home(states, holder):
        s = TrunkSyncer(transport=hub, states=states, roster=dict(roster), throughput=dict(tp), bounds=bounds,
                        run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={p: _make_view(p, 64) for p in states},
                        clock=clk, holder=holder)
        s.start(clk())
        for nid in roster:
            s._live[nid] = (1.0, clk())
        return s

    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=d0, views=v0)
    v1 = _make_view(1, 64)
    pub1 = torch.zeros(64, dtype=torch.bfloat16)
    st1 = FragmentSyncState.genesis(1, pub1.clone(), classes=(CLS_RDA,), digest=pub_digest(pub1, v1), views=v1)
    return SimpleNamespace(clk=clk, hub=hub, v0=v0, d0=d0, home0=home({0: st0}, "h0"), home1=home({1: st1}, "h1"))


def _alive(f, home):
    """Every learner has been heard from recently (this test is not about silent members)."""
    for nid in range(1, N + 1):
        home._live[nid] = (1.0, f.clk())


def _send(f, home, nodes, version, digest):
    _alive(f, home)
    for n in nodes:
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=version, base_digest=digest, view=f.v0[CLS_RDA],
                                term=int(home.term))
        f.hub.submit(env, pkts)


def _scheduled(salt, version, strata):
    return sorted(n for n in range(1, N + 1) if n == 1 or COV.scheduled(salt, 0, version, n, strata))


def test_adopted_round_runs_on_the_stamped_plan_and_closes_on_the_clock():
    f = _fleet()
    home0, home1 = f.home0, f.home1
    # genesis round: one stratum, everybody offers; its record sizes the rotation
    _send(f, home0, range(1, N + 1), 0, f.d0)
    rec1 = home0.tick(f.clk.advance(CLOCK_S + 1.0))[0]
    assert rec1.kind == KIND_UPDATE and rec1.version == 1
    strata, start = COV.plan_from_stats(rec1.stats, 1)
    assert strata >= 3 and start == 1, (strata, start)
    salt = str(rec1.digest)
    # round 1 of the rotation on the original home
    _send(f, home0, _scheduled(salt, 1, strata), 1, str(rec1.digest))
    rec2 = home0.tick(f.clk.advance(CLOCK_S + 1.0))[0]
    assert rec2.kind == KIND_UPDATE and COV.plan_from_stats(rec2.stats, 2) == (strata, start)

    # round 2: half of its class has sent when the home dies
    due = _scheduled(salt, 2, strata)
    assert 3 <= len(due) <= CAP, due
    early, late = due[: len(due) // 2], due[len(due) // 2:]
    _send(f, home0, early, 2, str(rec2.digest))
    home0.tick(f.clk.advance(1.0))

    _alive(f, home1)
    adopted = adopt_fragment_from_transport(home1, 0, views=f.v0, now=f.clk(), accept_prior_terms=True)
    assert adopted.version == 2 and adopted.digest == str(rec2.digest)
    home1.tick(f.clk.advance(0.5))                      # opens the adopted round and takes the replayed offers
    rnd = home1._rounds[0]
    assert (rnd.cov_m, rnd.cov_rot, rnd.cov_salt) == (strata, start, salt), (
        "the adopted round is not on the plan the learners follow", rnd.cov_m, rnd.cov_rot)

    # the rest of the class sends to the new home; a learner outside the class tries too
    outsider = next(n for n in range(2, N + 1) if n not in due)
    _send(f, home1, late + [outsider], 2, str(rec2.digest))
    f.clk.advance(CLOCK_S + 1.0)
    _alive(f, home1)
    recs = [r for r in home1.tick(f.clk()) if r.fragment_id == 0]
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == 3, "the adopted round did not close on the clock"
    rec3 = recs[0]
    accepted = {int(c.node_id) for c in rec3.contributors if c.disposition == ACCEPTED}
    assert accepted == set(due), (sorted(accepted), due)             # offers from before and after the takeover
    refused = {int(c.node_id): c.disposition for c in rec3.contributors if c.disposition != ACCEPTED}
    assert refused == {outsider: "rejected:not_scheduled"}
    assert rec3.stats["cov.m_round"] == float(strata) and rec3.stats["cov.rot_round"] == float(start)
    # and the rotation goes on: the next round is stamped as its continuation
    assert COV.plan_from_stats(rec3.stats, 3) == (strata, start)


def test_the_plan_of_an_adopted_version_is_read_from_the_records():
    from mesh.runtime.trunk_syncer.syncer import adopted_coverage_plan

    def rec(version, strata=None, start=None):
        stats = {} if strata is None else {"cov.m": float(strata), "cov.rot": float(start)}
        return SimpleNamespace(version=version, digest=f"d{version}", prev_digest=f"d{version - 1}", stats=stats)

    held = [rec(9, 6, 7), rec(10, 6, 7)]
    fetched = []

    def fetch(version):
        fetched.append(version)
        return {7: rec(7, 6, 7), 1: rec(1, 8, 0)}.get(version)

    assert adopted_coverage_plan(10, "d10", held, fetch_record=fetch) == (6, 7, "d7") and fetched == [7]
    assert adopted_coverage_plan(7, "d7", [rec(7, 6, 7)], fetch_record=fetch) == (6, 7, "d7")       # starts a rotation
    assert adopted_coverage_plan(3, "d3", [rec(3, 8, 0)], fetch_record=fetch) == (8, 0, "d0")       # genesis rotation
    assert adopted_coverage_plan(5, "d5", [rec(5)], fetch_record=fetch) == (1, 5, "d5")             # unstamped
    assert adopted_coverage_plan(12, "d12", [rec(12, 6, 11)], fetch_record=lambda v: None) is None  # first record unreadable
    assert adopted_coverage_plan(12, "d12", [], fetch_record=lambda v: None) is None


def test_a_fresh_home_that_learns_its_roster_after_adopting_still_admits_the_scheduled_class():
    """The hand-back after a home kill: the replacement process adopts its fragments seconds after
    it starts, before it has heard of any learner. Its own first-seen times would put every learner
    'after the rotation opened': it scheduled nobody, admitted nothing and the fragment stood still
    until the hard close (measured: the eight fragments of the killed home stopped at the version
    the replacement adopted, with 113 offers held as not scheduled and none admitted)."""
    f = _fleet()
    home0, home1 = f.home0, f.home1
    _send(f, home0, range(1, N + 1), 0, f.d0)
    rec1 = home0.tick(f.clk.advance(CLOCK_S + 1.0))[0]
    strata, start = COV.plan_from_stats(rec1.stats, 1)
    salt = str(rec1.digest)
    _send(f, home0, _scheduled(salt, 1, strata), 1, str(rec1.digest))
    rec2 = home0.tick(f.clk.advance(CLOCK_S + 1.0))[0]
    due = _scheduled(salt, 2, strata)
    assert 3 <= len(due) <= CAP

    # the adopting home knows nobody but its owner when it opens the adopted round
    home1._cov_added_at.clear()
    known_later = {n: m for n, m in home1.roster.items() if n != 1}
    for n in known_later:
        home1.roster.pop(n)
        home1._live.pop(n, None)
    adopt_fragment_from_transport(home1, 0, views=f.v0, now=f.clk(), accept_prior_terms=True)
    home1.tick(f.clk.advance(0.5))
    rnd = home1._rounds[0]
    assert (rnd.cov_m, rnd.cov_rot, rnd.cov_salt) == (strata, start, salt)
    # ... and learns of the learners afterwards, as its roster reader catches up
    f.clk.advance(1.0)
    home1.update_roster(known_later)
    outsider = next(n for n in range(2, N + 1) if n not in due)
    _send(f, home1, due + [outsider], 2, str(rec2.digest))
    f.clk.advance(CLOCK_S + 1.0)
    _alive(f, home1)
    recs = [r for r in home1.tick(f.clk()) if r.fragment_id == 0]
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE, "the adopted fragment stood still: nobody was scheduled"
    accepted = {int(c.node_id) for c in recs[0].contributors if c.disposition == ACCEPTED}
    assert accepted == set(due), (sorted(accepted), due)
    assert {int(c.node_id) for c in recs[0].contributors if c.disposition == "rejected:not_scheduled"} == {outsider}
    # the rotation this home opens ITSELF is under the admitted-before rule again
    version = int(recs[0].version)
    while COV.plan_from_stats(home1.records(0)[-1].stats, version)[1] != version:
        nxt_strata, nxt_start = COV.plan_from_stats(home1.records(0)[-1].stats, version)
        nxt_salt = salt if nxt_start == start else str(next(r.digest for r in home1.records(0) if int(r.version) == nxt_start))
        _send(f, home1, _scheduled(nxt_salt, version, nxt_strata), version, str(home1.state(0).digest))
        f.clk.advance(CLOCK_S + 1.0)
        _alive(f, home1)
        got = [r for r in home1.tick(f.clk()) if r.fragment_id == 0]
        assert len(got) == 1
        version = int(got[0].version)
    home1.tick(f.clk.advance(0.5))
    import math
    assert math.isfinite(home1._rounds[0].cov_started) and home1._rounds[0].cov_rot == version
