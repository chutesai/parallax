"""A guarded round's record carries what the guards' weight rule read from the home's OWN state, and the
independent checker verifies it instead of searching for it (label an internal lane).

Two inputs of every guarded weight are in no offer and no earlier record: the identity's position on the
new-identity ramp (the home's count of its earlier accepted rounds, once per round over all the fragments
that home serves, forgotten past a cap) and the reputation ledger's factor (it depends on refusals at
arrival that no record lists, and on wall time: a quarantine ends after the sealed number of seconds). The
checker used to search for values inside the bounds of the record chain that reproduce the recorded
weights. That search is an inverse problem: it reported an HONEST home as divergent
(`guard_weight_unexplained`) when several identities with refusals in the chain sat at different
reputation factors while the cap on all new identities and the per-identity cap were both binding.

Now each accepted row of a guarded round records the position (when the identity is new) and the two
reputation factors (when not 1), a refused row that was still in the cohort of the closing fold says so,
and the checker (a) refuses a recorded value the record chain does not allow and (b) runs the sealed rule
forward from the recorded values and requires the recorded weights bit for bit. A recorded value is a
claim, checked against the rules like any other.

Scene of the first test: three learners from round 1 (established after ten rounds), nine more from round
12. Three of the nine are refused in two rounds and behave afterwards (their strikes decay: factor 1, with
refusals in the chain); one is refused in three rounds (throttled, factor 0.5 at arrival and again at the
merge); one in four (quarantined; the sealed quarantine of one second ends and it is on probation: 0.25
and 0.25). In round 16 the nine new identities are at four ramp positions, the cap on all new identities
binds, and the three established ones sit at the per-identity cap.
"""
from __future__ import annotations

import importlib.util
import time
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
OLD = (1001, 1002, 1003)
NEW = tuple(range(1004, 1013))
BRIEFLY_BAD = (1004, 1005, 1006)        # refused in rounds 12 and 13
THROTTLED = 1011                        # refused in rounds 13, 14, 15
ON_PROBATION = 1012                     # refused in rounds 12 to 15, quarantined, then on probation
JOIN, LAST = 12, 17
BAD_GAIN = 400.0                        # an rda norm far above ten times the running bound: refused


def _bad(nid: int, r: int) -> bool:
    return ((nid in BRIEFLY_BAD and r in (12, 13)) or (nid == THROTTLED and r in (13, 14, 15))
            or (nid == ON_PROBATION and r in (12, 13, 14, 15)))


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    sc = SC.Scene(tmp_path_factory.mktemp("scene"), OLD + NEW, owner=1001, run_id="check-recorded-positions",
                  guard_overrides={"quarantine_duration_s": 1})
    for r in range(1, LAST + 1):
        for fid in sc.fids:
            for nid in OLD + (NEW if r >= JOIN else ()):
                sc.offer(fid, nid, r, BAD_GAIN if _bad(nid, r) else 1.0)
        for fid in sc.fids:
            sc.until(fid, r)
        if r == 15:
            assert sc.guard.reputation.status(str(ON_PROBATION)).action == "quarantine"
            time.sleep(1.2)                           # the sealed quarantine (1 s of wall time) ends
            assert sc.guard.reputation.status(str(ON_PROBATION)).action == "probation"
    return sc


def _row(rec, nid):
    return next(c for c in rec.contributors if int(c.node_id) == nid)


def test_the_scene_is_the_hard_one(scene):
    rec = scene.records[0][16 - 1]
    assert rec.kind == "UPDATE"
    w = {int(c.node_id): float(c.weight) for c in rec.contributors if c.accepted}
    assert set(w) == set(OLD + NEW)
    assert len({w[n] for n in OLD}) == 1 and all(w[n] < w[OLD[0]] for n in NEW)       # the established three at one cap
    assert len({round(w[n], 6) for n in NEW}) >= 4                                   # mixed positions and factors
    total = sum(w.values())
    # the cap on all new identities (a fifth of the cohort weight) bound first, then the per-identity cap (a
    # quarter) brought each established identity down: three quarters established, one quarter new
    assert abs(w[OLD[0]] / total - 0.25) < 1e-9 and abs(sum(w[n] for n in NEW) / total - 0.25) < 1e-9


def test_the_record_carries_the_positions_and_factors(scene):
    rec = scene.records[0][16 - 1]
    assert float(rec.stats["rda.merge.guard.pins"]) == 1.0 and float(rec.stats["avg.merge.guard.pins"]) == 1.0
    for cls in ("avg", "rda"):
        for nid in OLD:                               # established: nothing to record
            assert not any(k.startswith(("guard_ramp", "guard_rep", "guard_intake")) for k in _row(rec, nid).per_class[cls])
        for nid in NEW:
            assert float(_row(rec, nid).per_class[cls]["guard_ramp_rounds"]) < 10.0
        thr, prob = _row(rec, THROTTLED).per_class[cls], _row(rec, ON_PROBATION).per_class[cls]
        assert (thr["guard_rep_scale"], thr["guard_intake_scale"]) == (0.5, 0.5)
        assert (prob["guard_rep_scale"], prob["guard_intake_scale"]) == (0.25, 0.25)
        for nid in BRIEFLY_BAD:
            assert "guard_rep_scale" not in _row(rec, nid).per_class[cls]
    # a refused offer that was in the cohort of the closing fold says so (round 12: refused for its norm in
    # the rda class, the round closed again without it, so it is NOT in the closing fold's cohort)
    refused = _row(scene.records[0][12 - 1], ON_PROBATION)
    assert str(refused.disposition).startswith("rejected:guard_") and "guard_cohort" not in refused.per_class["rda"]


@BOTH
def test_the_honest_home_is_exact_and_nothing_is_searched(scene, which):
    rep, state = scene.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.detail[:160]) for d in rep.divergences][:6]
    assert scene.state_differences(state) == []
    notes = rep.to_dict()["guard_notes"]
    assert notes.get("rounds_judged_from_recorded_ramp_positions", 0) > 0
    assert "weights_explained_with_a_reputation_factor" not in notes           # the search's note


@BOTH
def test_a_recorded_position_the_chain_does_not_allow_is_refused(scene, which):
    """The record is altered after the fact (as a home that lies about a position would write it): a new
    identity is said to be further up the ramp than its accepted rounds anywhere in the chain allow."""
    recs0 = list(scene.records[0])
    rec = recs0[13 - 1]
    rows = []
    for c in rec.contributors:
        if int(c.node_id) == 1007 and c.accepted:
            pc = {cls: dict(st, guard_ramp_rounds=9.0) for cls, st in c.per_class.items()}
            c = dc_replace(c, per_class=pc)
        rows.append(c)
    recs0[13 - 1] = dc_replace(rec, contributors=tuple(rows))
    rep, _state = scene.check(which, records={0: recs0, 1: scene.records[1]})
    kinds = {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
    assert ("guard_ramp_position_not_allowed", 0, 13) in kinds, kinds
    assert ("guard_weight_unexplained", 0, 13) in kinds, kinds                 # and the weights do not follow from it


def _short(tmp_path, cheat, rounds=3):
    sc = SC.Scene(tmp_path, tuple(range(1001, 1009)), owner=1001, run_id="check-recorded-positions-cheat", cheat=cheat)
    for r in range(1, rounds + 1):
        for fid in sc.fids:
            for nid in sc.nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


VICTIM, FRIEND = 1006, 1007


@BOTH
def test_a_home_that_treats_a_new_identity_as_established_is_caught(tmp_path, which):
    def cheat(guard):
        real = guard.young_ramp.accepted_rounds
        guard.young_ramp.accepted_rounds = lambda ident: 10 if str(ident) == str(FRIEND) else real(ident)

    sc = _short(tmp_path, cheat)
    w = {int(c.node_id): float(c.weight) for c in sc.records[0][0].contributors if c.accepted}
    assert w[FRIEND] > 2.0 * w[VICTIM], "the scene: the home gives its friend the weight of an established identity"
    rep, _state = sc.check(which)
    assert not rep.exact
    assert "guard_ramp_position_not_allowed" in {d.kind for d in rep.divergences if int(d.node_id or 0) == FRIEND}


@BOTH
def test_a_home_that_throttles_a_learner_with_no_refusals_is_caught(tmp_path, which):
    def cheat(guard):
        real = guard.reputation.status

        def status(ident, **kw):
            st = real(ident, **kw)
            return dc_replace(st, action="throttle", weight_scale=0.5) if str(ident) == str(VICTIM) else st

        guard.reputation.status = status

    sc = _short(tmp_path, cheat)
    w = {int(c.node_id): float(c.weight) for c in sc.records[0][0].contributors if c.accepted}
    assert w[VICTIM] < 0.5 * w[FRIEND]
    rep, _state = sc.check(which)
    assert not rep.exact
    assert "guard_reputation_factor_not_allowed" in {d.kind for d in rep.divergences if int(d.node_id or 0) == VICTIM}


@BOTH
def test_a_home_that_records_another_position_than_it_used_is_caught(tmp_path, which):
    """The home uses 10 accepted rounds for its friend and RECORDS the allowed position: the sealed rule
    run forward from what is recorded does not give the recorded weights."""
    def cheat(guard):
        real_n = guard.young_ramp.accepted_rounds
        guard.young_ramp.accepted_rounds = lambda ident: 10 if str(ident) == str(FRIEND) else real_n(ident)
        real_plan = guard.prepare_class_merge

        def plan(cohort, cls, cfg, **kw):
            out = real_plan(cohort, cls, cfg, **kw)
            for oid in list(out.ramp_rounds):
                if f"-n{FRIEND}-" in str(oid):
                    out.ramp_rounds[oid] = int(real_n(str(FRIEND)))
            return out

        guard.prepare_class_merge = plan

    sc = _short(tmp_path, cheat)
    row = next(c for c in sc.records[0][0].contributors if int(c.node_id) == FRIEND)
    assert float(row.per_class["rda"]["guard_ramp_rounds"]) == 0.0
    rep, _state = sc.check(which)
    assert not rep.exact
    assert ("guard_weight_unexplained", 0, 1) in {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
