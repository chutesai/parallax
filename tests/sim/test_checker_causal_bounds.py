"""What a dishonest home could record unseen inside the checker's bounds (review F2.1), now caught.

The independent checker judged a guarded round forward from what the home recorded of its own state
(each new identity's position on the ramp, the reputation factors), and bounded those values by the
record chain. The bounds were not causal and trusted rows nobody can check:

  (a) the upper bound on a ramp position counted the identity's accepted versions on every fragment over
      the WHOLE run, the future included; nothing tied a fragment's positions to its own earlier ones;
  (b) every recorded `rejected:guard_*` row of an identity, anywhere in the run, future included,
      verified or not, counted towards the number that allows a reduced weight (3) or a quarantine (4);
  (c) a record without the pins fell back to the search silently.

Each test runs a REAL home (the trunk syncer with the real guards) whose guard state is made to lie, or
alters and re-signs the records as such a home would write them, and both independent checkers.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

from mesh.runtime.backbone import trunk_home as th  # noqa: E402
from mesh.runtime.trunk_syncer.wire import Contributor  # noqa: E402

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
NODES = tuple(range(1001, 1009))
VICTIM, FRIEND = 1006, 1007


def _run(tmp_path, cheat, rounds, *, lead_rounds_on_fragment_1: int = 0):
    """`lead_rounds_on_fragment_1`: fragment 1 alone closes that many rounds first, so the fragments are
    out of step, as the fragments of a real home are."""
    sc = SC.Scene(tmp_path, NODES, owner=1001, run_id="fx-sec5-causal", cheat=cheat)
    done = {0: 0, 1: 0}
    for _ in range(lead_rounds_on_fragment_1):
        done[1] += 1
        for nid in sc.nodes:
            sc.offer(1, nid, done[1])
        sc.until(1, done[1])
    for _ in range(rounds):
        for fid in sc.fids:
            done[fid] += 1
            for nid in sc.nodes:
                sc.offer(fid, nid, done[fid])
        for fid in sc.fids:
            sc.until(fid, done[fid])
    return sc


def _kinds(rep, node: int | None = None):
    return {(d.kind, d.fragment_id, d.version) for d in rep.divergences if node is None or int(d.node_id or 0) == node}


def _resign(sc, rec) -> None:
    """What a home's transport signs at publish: the record as the home wrote it, both signatures."""
    sc.proofs[f"{int(rec.fragment_id)}:{int(rec.version)}"] = json.loads(sc.signer.record_proof_metadata(th.check_record(rec))[0][1])


def _add_refusals(sc, fid: int, version: int, node: int, reason: str, n: int, tag: str):
    """The home writes `n` refusal rows of `node` into a record of its own and signs it. For a reason the
    checker asks the offer's bytes for, the rows name offers the relays hold (copies of a real one)."""
    recs = list(sc.records[fid])
    rec = recs[version - 1]
    real = next(c for c in rec.contributors if int(c.node_id) == node)
    rows = list(rec.contributors)
    for k in range(n):
        oid = f"{real.offer_id}-{tag}{k}"
        sc.retained[oid] = dict(sc.retained[real.offer_id])
        rows.append(Contributor(node_id=node, incarnation=int(real.incarnation), offer_id=oid, c_tokens=int(real.c_tokens),
                                c_steps=int(real.c_steps), weight=0.0, per_class={}, disposition=f"rejected:{reason}"))
    rec = dc_replace(rec, contributors=tuple(sorted(rows, key=lambda c: c.sort_key)))
    recs[version - 1] = rec
    sc.records[fid] = recs
    _resign(sc, rec)


# ---------------------------------------------------------------------------------------------------
# (a) ramp positions
# ---------------------------------------------------------------------------------------------------

@BOTH
def test_a_position_claimed_from_rounds_that_had_not_happened_is_caught(tmp_path, which):
    """The home treats its friend as established from the first round. Over a run of twelve rounds the
    friend IS accepted in more than ten versions, later: the old upper bound counted those."""
    def cheat(guard):
        real = guard.young_ramp.accepted_rounds
        guard.young_ramp.accepted_rounds = lambda ident: 10 if str(ident) == str(FRIEND) else real(ident)

    sc = _run(tmp_path, cheat, rounds=12)
    w = {int(c.node_id): float(c.weight) for c in sc.records[0][0].contributors if c.accepted}
    assert w[FRIEND] > 2.0 * w[VICTIM], "the scene: in round 1 the friend has the weight of an established identity"
    rep, _state = sc.check(which)
    assert not rep.exact
    assert ("guard_ramp_position_not_allowed", 0, 1) in _kinds(rep, FRIEND)


@BOTH
def test_a_position_below_an_earlier_one_of_the_same_fragment_is_caught(tmp_path, which):
    """Fragment 1 is six rounds ahead (fragment 0 closes one empty round meanwhile), so on fragment 0 every
    identity is six positions up the ramp in its first round there (version 2). From version 3 of fragment
    0 the home holds one contributor at the LOWEST position the old bound allowed (its accepted rounds on
    that fragment alone): a third of its weight."""
    ctx = {}

    def cheat(guard):
        real_n = guard.young_ramp.accepted_rounds
        real_plan = guard.prepare_class_merge

        def plan(cohort, cls, cfg, **kw):
            ctx["fragment"], ctx["version"] = int(getattr(kw.get("view"), "fragment_id", -1)), int(kw.get("version", 0))
            try:
                return real_plan(cohort, cls, cfg, **kw)
            finally:
                ctx.clear()

        def n_of(ident):
            if str(ident) == str(VICTIM) and ctx.get("fragment") == 0 and int(ctx.get("version", 0)) >= 3:
                return int(ctx["version"]) - 2
            return real_n(ident)

        guard.prepare_class_merge = plan
        guard.young_ramp.accepted_rounds = n_of

    sc = _run(tmp_path, cheat, rounds=3, lead_rounds_on_fragment_1=6)
    pos = {v: {int(c.node_id): next(iter(c.per_class.values())).get("guard_ramp_rounds") for c in sc.records[0][v - 1].contributors if c.accepted}
           for v in (2, 3)}
    assert pos[2][VICTIM] == 6.0 and pos[3][VICTIM] == 1.0 and pos[3][FRIEND] == 7.0, pos
    rep, _state = sc.check(which)
    assert not rep.exact
    assert ("guard_ramp_position_not_allowed", 0, 3) in _kinds(rep, VICTIM)
    assert not _kinds(rep, FRIEND)


@BOTH
def test_the_honest_home_with_fragments_out_of_step_is_exact(tmp_path, which):
    sc = _run(tmp_path, None, rounds=6, lead_rounds_on_fragment_1=6)
    rep, state = sc.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.detail[:160]) for d in rep.divergences][:6]
    assert sc.state_differences(state) == []
    assert rep.to_dict()["unverified_refusals"]["refusals_accepted_unverified"] == 0


@BOTH
def test_the_pins_of_one_offer_must_agree_between_its_classes(tmp_path, which):
    sc = _run(tmp_path, None, rounds=2)
    recs = list(sc.records[0])
    rec = recs[1]
    classes = sorted({cls for c in rec.contributors if c.accepted for cls in c.per_class})
    if len(classes) < 2:
        pytest.skip("the scene's fragment has one class")
    rows = []
    for c in rec.contributors:
        if int(c.node_id) == VICTIM and c.accepted:
            pc = {cls: dict(st) for cls, st in c.per_class.items()}
            pc[classes[0]]["guard_ramp_rounds"] = 0.0          # one class says another position
            c = dc_replace(c, per_class=pc)
        rows.append(c)
    recs[1] = dc_replace(rec, contributors=tuple(rows))
    sc.records[0] = recs
    _resign(sc, recs[1])
    rep, _state = sc.check(which)
    assert "guard_pins_differ_between_classes" in {k for k, _f, _v in _kinds(rep, VICTIM)}


# ---------------------------------------------------------------------------------------------------
# (b) refusals nobody can verify
# ---------------------------------------------------------------------------------------------------

UNVERIFIABLE = ["guard_loss_probe", "guard_sparsity", "guard_layer4_cheater", "malformed"]


@BOTH
@pytest.mark.parametrize("reason", UNVERIFIABLE)
def test_three_fabricated_refusals_do_not_unlock_a_reduced_weight(tmp_path, which, reason):
    """The reviewer's attack: the home halves an honest contributor's weight in every round, and writes
    three refusals of it that no checker can verify into the LAST record of another fragment."""
    def cheat(guard):
        real = guard.reputation.status

        def status(ident, **kw):
            st = real(ident, **kw)
            return dc_replace(st, action="throttle", weight_scale=0.5) if str(ident) == str(VICTIM) else st

        guard.reputation.status = status

    sc = _run(tmp_path, cheat, rounds=4)
    w = {int(c.node_id): float(c.weight) for c in sc.records[0][0].contributors if c.accepted}
    assert w[VICTIM] < 0.5 * w[FRIEND]
    _add_refusals(sc, 1, len(sc.records[1]), VICTIM, reason, 3, "fab")
    rep, _state = sc.check(which)
    assert not rep.exact
    kinds = _kinds(rep, VICTIM)
    assert ("guard_reputation_factor_not_allowed", 0, 1) in kinds, kinds
    assert ("guard_unverified_refusals_over_the_limit", -1, 0) in kinds, kinds
    row = rep.to_dict()["unverified_refusals"]["contributors"][str(VICTIM)]
    assert row["counted_by_the_home_rule"] == 3 and row["kinds"] == {reason: 3} and 0.0 < row["rate"] < 1.0


@BOTH
def test_four_fabricated_refusals_do_not_unlock_a_quarantine(tmp_path, which):
    """Four such rows in two rounds, and the home refuses the contributor as quarantined from round 2 on."""
    seen = {"n": 0}

    def cheat(guard):
        real = guard.reputation.status

        def status(ident, **kw):
            st = real(ident, **kw)
            if str(ident) != str(VICTIM):
                return st
            seen["n"] += 1
            if seen["n"] <= 4:                       # its first round on both fragments goes through
                return st
            return dc_replace(st, action="quarantine", weight_scale=0.0, quarantined=True)

        guard.reputation.status = status

    sc = _run(tmp_path, cheat, rounds=4)
    refused = [(f, int(r.version)) for f in sc.fids for r in sc.records[f] for c in r.contributors
               if int(c.node_id) == VICTIM and str(c.disposition).startswith("rejected:guard_quarantined")]
    assert len(refused) >= 4, "the scene: the home refuses the contributor as quarantined"
    last = len(sc.records[1])
    _add_refusals(sc, 1, last, VICTIM, "guard_loss_probe", 2, "fab")
    _add_refusals(sc, 1, last - 1, VICTIM, "guard_loss_probe", 2, "fab")
    rep, _state = sc.check(which)
    assert not rep.exact
    assert {k for k, _f, _v in _kinds(rep, VICTIM)} >= {"guard_unexpected_reject", "guard_unverified_refusals_over_the_limit"}


@BOTH
def test_a_fabricated_refusal_of_a_recomputed_kind_is_reported_where_it_is_recomputed(tmp_path, which):
    """Rows of a kind the checker recomputes (a norm above the physical bound) for an offer inside it."""
    sc = _run(tmp_path, None, rounds=3)
    _add_refusals(sc, 1, 3, VICTIM, "guard_physical_norm", 3, "fab")
    rep, _state = sc.check(which)
    assert ("guard_unexpected_reject", 1, 3) in _kinds(rep, VICTIM)


# ---------------------------------------------------------------------------------------------------
# (c) the pins are required
# ---------------------------------------------------------------------------------------------------

@BOTH
def test_a_record_without_the_pins_is_reported(tmp_path, which):
    """The home leaves the pins out of one round's record (the statistics and the rows): the checker used
    to search for positions that explain the weights, inside the wide bounds, and say nothing."""
    sc = _run(tmp_path, None, rounds=3)
    recs = list(sc.records[0])
    rec = recs[1]
    stats = {k: v for k, v in dict(rec.stats).items() if not k.endswith(".merge.guard.pins")}
    rows = tuple(dc_replace(c, per_class={cls: {k: v for k, v in st.items() if k not in ("guard_ramp_rounds", "guard_rep_scale", "guard_intake_scale")}
                                          for cls, st in c.per_class.items()}) for c in rec.contributors)
    recs[1] = dc_replace(rec, stats=stats, contributors=rows)
    sc.records[0] = recs
    _resign(sc, recs[1])
    rep, _state = sc.check(which)
    assert not rep.exact
    assert ("guard_pins_missing", 0, 2) in _kinds(rep)


# ---------------------------------------------------------------------------------------------------
# a retry refusal whose cause is in the records must have it
# ---------------------------------------------------------------------------------------------------

_spec_c = importlib.util.spec_from_file_location("det2_compromised", Path(__file__).with_name("test_checker_compromised_home.py"))
CH = importlib.util.module_from_spec(_spec_c)
_spec_c.loader.exec_module(CH)


@BOTH
def test_a_refusal_relabelled_as_a_missing_grant_record_is_caught(tmp_path, which):
    """Grant scope sealed, the data authority's records given to the checker. The home refuses an offer
    that cites a consumed grant (a refusal its rule counts) and RECORDS it as "the grant's record is
    absent" (a retry refusal its rule does not count, and one the checker used to take from the record
    whatever the records of the data authority said)."""
    reciter = 1003
    data = CH._run(tmp_path, norm_gain=CH._gain, grants=True, recite=lambda r, n: n == reciter and r == 3)
    recs = list(data["records"])
    hit = 0
    for i, rec in enumerate(recs):
        rows = []
        for c in rec.contributors:
            if int(c.node_id) == reciter and str(c.disposition).startswith("rejected:guard_grant_reused"):
                c = dc_replace(c, disposition="rejected:guard_retry_grant_record_absent")
                hit += 1
            rows.append(c)
        recs[i] = dc_replace(rec, contributors=tuple(rows))
    assert hit == 1
    rep = CH._check({**data, "records": recs}, which)
    assert not rep.exact
    assert "guard_grant_mismatch" in {d.kind for d in rep.divergences if int(d.node_id or 0) == reciter}
