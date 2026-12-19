"""The second review's scenes for the guard checker (its section 2(a)), on records WITHOUT the recorded
guard ledger: four honest homes that were reported, and what a dishonest home could still do unseen.

Each scene is the reviewer's own (the same rows, the same history), with the assertion turned to what must
hold. What these records cannot decide at all (the order of rounds of DIFFERENT fragments, the wall clock)
is closed only by the recorded ledger: `test_recorded_guard_ledger.py`. The two scenes that stay
open here say so in their names.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from mesh.control.update_guards import UpdateGuardsPolicy, public_v2_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.participant.backends.synthetic import independent_oracle as MODEL
from mesh.participant.backends.synthetic.independent_oracle import (
    GuardStandingLedger, IndependentGuardPolicy, IndependentPolicy,
    _decode_csrc_to_sparse_coords, _f64_norm, _guard_intake_refusal_holds, _guard_recompute_round,
    _guard_weights_forward, build_trunk_offer,
)
from mesh.participant.backends.synthetic.layout import KeySlice, SyntheticFragmentLayout
from scripts import trunk_independent_oracle as KIT


def _lay(fid: int = 0):
    return SyntheticFragmentLayout(fid, 512, (KeySlice("blocks.0.w", 0, 512, (512,), "rda"),))


def _packet(layout, nid: int, seed: int):
    built = build_trunk_offer(
        seed=seed, participant_id=f"p{nid}", node_id=nid, incarnation=1, step=24,
        layout=layout, run_epoch=1, term=1, version=0, base_digest="0" * 64,
        steps_in_window=24, tokens_in_window=24 * 4096, density=0.5,
        debt_density_ratio=0.0, step_s=1.0,
    )
    lp = built.envelope.lanes[0]
    return built.packets[(lp.cls, "fresh")], b"", float(lp.g_norm), float(lp.e_norm)


def _rows(lay, nids, pkts, rounds_map, w0=100.0, refused=None):
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    alt = {f"o{n}": w0 for n in nids if not (refused and n in refused)}
    w_fwd = _guard_weights_forward(alt, rounds_map, gp)
    rows = []
    for nid in nids:
        oid = f"o{nid}"
        pkt_r = pkts[nid]["rda"]
        _idx, f_vals, _d = _decode_csrc_to_sparse_coords(pkt_r[0], lay, "rda")
        n_used = _f64_norm((f_vals * np.float32(pkt_r[2])).astype(np.float64))
        if refused and nid in refused:
            rows.append({"node_id": nid, "offer_id": oid, "density": 0.5, "packets": pkts[nid], "accepted": False,
                         "rec_reason": refused[nid], "rec_weight": 0.0, "rec_per_class": {}, "grant_refusal": "",
                         "grant_order": 0, "w0": w0, "weight": w0})
            continue
        pc = {"g_norm": pkt_r[2], "e_norm": pkt_r[3], "n_used": n_used, "guard_weight": w_fwd[oid]}
        if rounds_map[oid] < gp.young_ramp_rounds:
            pc["guard_ramp_rounds"] = float(rounds_map[oid])
        rows.append({"node_id": nid, "offer_id": oid, "density": 0.5, "packets": pkts[nid], "accepted": True,
                     "rec_reason": "", "rec_weight": w_fwd[oid], "rec_per_class": {"rda": pc}, "grant_refusal": "",
                     "grant_order": 0, "w0": w0, "weight": w0})
    return gp, rows


def _judge(gp, lay, rows, *, fragment_id, version, accepted_index, ramp_history, ledger=None, term=None):
    divs = []
    judged = _guard_recompute_round(
        gp=gp, policy=IndependentPolicy(outer_arithmetic=1), layout=lay, fragment_id=fragment_id, version=version,
        rows=rows, baselines={}, accepted_index=accepted_index,
        rejection_counts=(ledger if ledger is not None else GuardStandingLedger(gp)), dup_history={}, notes={},
        fail=divs.append, recorded_stats={"rda.merge.guard.pins": 1.0}, ramp_history=ramp_history, term=term)
    return divs, judged


# ---------------------------------------------------------------------------------------------------
# the four honest homes that were reported
# ---------------------------------------------------------------------------------------------------

def test_fp1_a_home_that_took_the_fragment_over_may_hold_a_lower_ramp_count():
    """Home A (term 1) served fragments 0 and 1 and accepted identity 1 in four rounds; home B (term 2)
    adopts fragment 0, replays its two records and holds 2. Its honest record (0, 3) at position 2 was
    reported for falling below the position 3 home A had recorded at (0, 2)."""
    pol = UpdateGuardsPolicy.from_run_object({"update_guards": public_v2_policy()})
    home_a, home_b = TrunkUpdateGuard(pol), TrunkUpdateGuard(pol)
    for rid in (1, 2, 3, 2):
        home_a.young_ramp.record_accepted("1", round_id=rid)
    for rid in (1, 2):
        home_b.young_ramp.record_accepted("1", round_id=rid)
    assert home_a.young_ramp.accepted_rounds("1") == 3 and home_b.young_ramp.accepted_rounds("1") == 2
    lay = _lay()
    pkts = {nid: {"rda": _packet(lay, nid, 400 + nid)} for nid in range(1, 5)}
    gp, rows = _rows(lay, range(1, 5), pkts, {"o1": 2, "o2": 0, "o3": 0, "o4": 0})
    hist = {1: [(0, 1, 0, 1), (1, 2, 1, 1), (1, 3, 2, 1), (0, 2, 3, 1), (0, 3, 2, 2)]}
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=3, accepted_index={1: {0: {1, 2, 3}, 1: {2, 3}}},
                     ramp_history=hist, term=2)
    assert divs == [], [(d.kind, d.expected, d.actual) for d in divs]
    # the SAME home term may not go back: that is still a home holding an identity down the ramp
    hist_same = {1: [(0, 1, 0, 1), (1, 2, 1, 1), (1, 3, 2, 1), (0, 2, 3, 1), (0, 3, 2, 1)]}
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=3, accepted_index={1: {0: {1, 2, 3}, 1: {2, 3}}},
                     ramp_history=hist_same, term=1)
    assert [d.kind for d in divs] == ["guard_ramp_position_not_allowed"]


def test_fp2_an_accepted_router_round_raises_the_count_and_records_no_position():
    """The home commits router fragment (99, 1) accepting identity 1, then the regular (0, 1) at position
    1. The router record carries no pins: its round is in the history at a position nobody recorded."""
    lay = _lay()
    pkts = {nid: {"rda": _packet(lay, nid, 500 + nid)} for nid in range(1, 5)}
    gp, rows = _rows(lay, range(1, 5), pkts, {"o1": 1, "o2": 0, "o3": 0, "o4": 0})
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=1, accepted_index={1: {99: {1}, 0: {1}}},
                     ramp_history={1: [(99, 1, -1, 1), (0, 1, 1, 1)]}, term=1)
    assert divs == [], [(d.kind, d.expected, d.actual) for d in divs]
    # without the router round the position is not allowed (nothing raised the count)
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=1, accepted_index={1: {0: {1}}},
                     ramp_history={1: [(0, 1, 1, 1)]}, term=1)
    assert [d.kind for d in divs] == ["guard_ramp_position_not_allowed"]


@pytest.mark.parametrize("which", ["simulator", "kit"])
def test_fp2_both_checkers_enter_rounds_without_pins_in_the_history(which):
    src = inspect.getsource(MODEL.verify_fleet_independent if which == "simulator" else KIT.verify_fleet_independent)
    assert "pos_h = -1" in src and 'guard_ramp_hist.setdefault(nid, []).append((fid, v, pos_h, int(getattr(rec, "term", 0) or 0)))' in src
    assert "offer_version=ack_version.get(str(c.offer_id))" in src
    assert "max_unverified_uncounted_refusals" in inspect.signature(
        MODEL.verify_fleet_independent if which == "simulator" else KIT.verify_fleet_independent).parameters


def test_fp3_refusals_at_arrival_count_under_the_version_their_offers_were_built_on():
    """In one record (0, 4): three refusals at arrival of offers built on versions 1, 2, 3 and one refusal
    inside the merge. The home holds four strikes in four rounds and quarantines; the checker counted one
    round."""
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    home = TrunkUpdateGuard(UpdateGuardsPolicy.from_run_object({"update_guards": public_v2_policy()}))
    ledger = GuardStandingLedger(gp)
    known = GuardStandingLedger(gp)
    for base_v in (1, 2, 3):
        home.reputation.record_rejection("9", round_id=base_v, reason="guard_g_norm")
        ledger.note_row(0, 4, 9, "rejected:guard_g_norm")                       # the offer's version not known
        known.note_row(0, 4, 9, "rejected:guard_g_norm", offer_version=base_v)  # known from the acknowledgement
    home.reputation.record_rejection("9", round_id=4, reason="guard_norm_outlier")
    ledger.note_row(0, 4, 9, "rejected:guard_norm_outlier")
    known.note_row(0, 4, 9, "rejected:guard_norm_outlier")
    assert home.reputation.status("9").quarantined is True
    assert ledger.can_quarantine(9, 0, 5) is True and known.can_quarantine(9, 0, 5) is True
    assert known.support(9, 0, 5) == (4, 4)
    # three offers built on ONE version are one strike on the home, and one here when the version is known
    one = GuardStandingLedger(gp)
    home2 = TrunkUpdateGuard(UpdateGuardsPolicy.from_run_object({"update_guards": public_v2_policy()}))
    for _ in range(3):
        home2.reputation.record_rejection("9", round_id=7, reason="guard_g_norm")
        one.note_row(0, 8, 9, "rejected:guard_g_norm", offer_version=7)
    assert home2.reputation.status("9").action == "normal" and one.support(9, 0, 9) == (1, 1)


def test_fp4_one_hostile_learner_with_oversized_offers_does_not_fail_an_honest_home_under_grant_scope():
    """Grant scope sealed (production): three offers of one learner with a norm above the sealed ceiling.
    The refusals are the learner's own doing and are in its offers: verified, so the honest home is inside
    the limit and its ledger's consequence for that learner is allowed."""
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    ledger = GuardStandingLedger(gp, verified_grant_reasons=True)
    assert ledger.is_verified_kind("guard_g_norm", 0) is True
    assert ledger.is_verified_kind("guard_e_norm_ratio", 0) is True
    assert ledger.is_verified_kind("guard_physical_norm", 0) is False   # its steps are the data authority's
    for v in (1, 2, 3):
        ledger.note_row(0, v, 8, "rejected:guard_g_norm:9e+03>1e+03")
    assert ledger.can_throttle(8, 0, 4) is True
    summary, over = ledger.judge_unverified(None, None)
    assert over == [] and summary["refusals_accepted_unverified"] == 0
    # and the checker recomputes such a row from the offer: a fabricated one does not hold
    lay = _lay()
    fresh, debt, g0, e0 = _packet(lay, 8, 77)
    assert g0 <= gp.max_g_norm
    assert _guard_intake_refusal_holds(gp, lay, "guard_g_norm", {"rda": (fresh, debt, g0, e0)}, 24) is False
    assert _guard_intake_refusal_holds(gp, lay, "guard_g_norm", {"rda": (fresh, debt, gp.max_g_norm * 2.0, e0)}, 24) is True
    assert _guard_intake_refusal_holds(gp, lay, "guard_e_norm_ratio", {"rda": (fresh, debt, g0, e0)}, 24) is False
    assert _guard_intake_refusal_holds(
        gp, lay, "guard_e_norm_ratio", {"rda": (fresh, debt, g0, g0 * gp.max_e_norm_ratio * 2.0)}, 24) is True


def test_fp4_a_refusal_at_arrival_is_verified_when_the_home_s_own_checks_refuse_the_bytes_the_relays_hold():
    """The reviewer's note under FP4: the same holds for every refusal at arrival nobody recomputed. A
    hostile learner whose offers are refused three times for such a reason made an honest home fail the
    limit. Now the checker runs the home's own arrival checks on the offer as the relays hold it: a refusal
    they reproduce is the sender's own doing, verified; one they do not reproduce stays unverified (and is
    never a divergence: the home also refuses for these reasons on grounds that are in no record)."""
    sealed = public_v2_policy()
    lay = _lay()
    fresh, debt, g0, e0 = _packet(lay, 8, 91)
    honest = {"c_tokens": 24 * 4096, "lanes": {"rda": {"fresh": fresh, "debt": debt, "g_norm": g0, "e_norm": e0}}}
    for kind in sorted(MODEL._GUARD_INTAKE_REPRODUCIBLE):
        assert MODEL.guard_intake_refusal_reproduced(sealed, kind, honest) is False, kind
    cut = dict(honest, lanes={"rda": dict(honest["lanes"]["rda"], fresh=fresh[: len(fresh) // 2])})
    assert MODEL.guard_intake_refusal_reproduced(sealed, "guard_csrc_decode", cut) is True
    assert MODEL.guard_intake_refusal_reproduced(sealed, "guard_sparsity", cut) is False        # another reason: not this one
    capped = public_v2_policy(max_tokens_per_round_cap=4096)
    assert MODEL.guard_intake_refusal_reproduced(capped, "guard_tokens_exceeded", honest) is True
    assert MODEL.guard_intake_refusal_reproduced(sealed, "guard_tokens_exceeded", honest) is False
    assert MODEL.guard_intake_refusal_reproduced(sealed, "guard_stale", cut) is False            # not in the offer: never verified
    gp = IndependentGuardPolicy.from_sealed(sealed)
    hostile, framed = GuardStandingLedger(gp, verified_grant_reasons=True), GuardStandingLedger(gp, verified_grant_reasons=True)
    for v in (1, 2, 3):
        hostile.note_row(0, v, 8, "rejected:guard_csrc_decode:bad frame", reproduced=True)
        framed.note_row(0, v, 8, "rejected:guard_csrc_decode:bad frame", reproduced=False)
    assert hostile.judge_unverified(None, None)[1] == [] and hostile.can_throttle(8, 0, 4)
    assert hostile.judge_unverified(None, None)[0]["refusals_at_arrival_reproduced_from_the_offer_bytes"] == 3
    assert [o[0] for o in framed.judge_unverified(None, None)[1]] == [8] and not framed.can_throttle(8, 0, 4)
    for mod in (MODEL.verify_fleet_independent, KIT.verify_fleet_independent):
        assert "guard_intake_refusal_reproduced(update_guards, kind_c" in inspect.getsource(mod)


def test_control_two_regular_fragments_in_the_same_second():
    lay = _lay(1)
    pkts = {nid: {"rda": _packet(lay, nid, 600 + nid)} for nid in range(1, 5)}
    gp, rows = _rows(lay, range(1, 5), pkts, {"o1": 1, "o2": 0, "o3": 0, "o4": 0})
    divs, _ = _judge(gp, lay, rows, fragment_id=1, version=1, accepted_index={1: {0: {1}, 1: {1}}},
                     ramp_history={1: [(0, 1, 0, 1), (1, 1, 1, 1)]}, term=1)
    assert divs == []


# ---------------------------------------------------------------------------------------------------
# what a dishonest home could still do unseen
# ---------------------------------------------------------------------------------------------------

def test_attack1_refusing_every_offer_of_an_identity_as_grant_unavailable_is_over_the_default_limit():
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    ledger = GuardStandingLedger(gp, verified_grant_reasons=True)
    for v in range(1, 51):
        ledger.note_row(0, v, 2, "rejected:guard_retry_grant_unavailable")
    summary, over = ledger.judge_unverified(None, None)
    assert [o[0] for o in over] == [2]
    assert summary["contributors"]["2"]["not_counted"] == 50
    assert summary["contributors"]["2"]["not_counted_kinds"] == {"guard_retry_grant_unavailable": 50}
    # the other retry reasons nobody can verify are under the same limit
    for kind in ("guard_retry_grant_too_old", "guard_retry_grant_age_unknown", "guard_retry_grant_one_window_per_offer"):
        led = GuardStandingLedger(gp, verified_grant_reasons=True)
        for v in range(1, 51):
            led.note_row(0, v, 2, f"rejected:{kind}")
        assert [o[0] for o in led.judge_unverified(None, None)[1]] == [2], kind
    # a store that was away for a few rounds (every identity refused alike) is inside it
    brief = GuardStandingLedger(gp, verified_grant_reasons=True)
    for nid in (1, 2, 3):
        for v in range(1, 41):
            brief.note_row(0, v, nid, "rejected:guard_retry_grant_unavailable" if v in (10, 11, 12, 13, 14, 15, 16, 17) else "accepted")
    assert brief.judge_unverified(None, None)[1] == []
    # a caller can switch the limit off (a negative number) or set its own
    assert ledger.judge_unverified(None, None, -1)[1] == []
    assert [o[0] for o in ledger.judge_unverified(None, None, 49)[1]] == [2]


def test_attack2_a_position_cannot_be_claimed_from_later_rounds_of_the_same_fragment():
    """Identity 1 is accepted on fragment 0 in versions 1..10 at positions 0..9. Its position at (0, 1)
    cannot be 10: those rounds are after it."""
    lay = _lay()
    pkts = {nid: {"rda": _packet(lay, nid, 300 + nid)} for nid in range(1, 7)}
    gp, rows = _rows(lay, range(1, 7), pkts, {"o1": 10, "o2": 10, "o3": 10, "o4": 10, "o5": 10, "o6": 0})
    hist = {**{nid: [(0, v, v - 1, 1) for v in range(1, 11)] for nid in range(1, 6)}, 6: []}
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=1,
                     accepted_index={nid: {0: set(range(1, 11))} for nid in range(1, 6)}, ramp_history=hist, term=1)
    assert {d.kind for d in divs} == {"guard_ramp_position_not_allowed"} and len(divs) == 5


def test_attack2_stays_open_on_records_without_the_ledger_when_the_rounds_are_another_fragments():
    """The reviewer's scene: the ten rounds are fragment 1's. Nothing in these records places a round of
    fragment 1 before or after (0, 1) (an honest home whose fragment 1 ran ten rounds ahead writes exactly
    these records), so this judgement cannot refuse it. The recorded guard ledger closes it:
    `test_recorded_guard_ledger.py`."""
    lay = _lay()
    pkts = {nid: {"rda": _packet(lay, nid, 300 + nid)} for nid in range(1, 7)}
    gp, rows = _rows(lay, range(1, 7), pkts, {"o1": 10, "o2": 10, "o3": 10, "o4": 10, "o5": 10, "o6": 0})
    hist = {**{nid: [(1, v, v - 1, 1) for v in range(1, 11)] for nid in range(1, 6)}, 6: []}
    divs, judged = _judge(gp, lay, rows, fragment_id=0, version=1,
                          accepted_index={nid: {1: set(range(1, 11))} for nid in range(1, 6)}, ramp_history=hist, term=1)
    assert divs == []
    by_nid = {r["node_id"]: r["weight"] for r in judged["accepted"]}
    assert abs(by_nid[1] / by_nid[6] - 10.0) < 1e-9


def test_attack3_two_bad_rounds_on_two_fragments_are_two_strikes_as_on_the_home():
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    ledger = GuardStandingLedger(gp)
    home = TrunkUpdateGuard(UpdateGuardsPolicy.from_run_object({"update_guards": public_v2_policy()}))
    for v in (1, 2):
        for fid in (0, 1):
            home.reputation.record_rejection("7", round_id=v, reason="guard_norm_outlier")
            ledger.note_row(fid, v, 7, "rejected:guard_norm_outlier")
    st = home.reputation.status("7")
    assert st.action == "normal" and st.weight_scale == 1.0 and not st.quarantined
    assert ledger.support(7, 2, 1) == (2, 2)
    assert not ledger.can_throttle(7, 2, 1) and not ledger.can_quarantine(7, 2, 1)
    assert ledger.allowed_factors(7, 2, 1) == (1.0,)
    # a quarantine refusal of that identity is reported
    lay = _lay()
    pkts = {nid: {"rda": _packet(lay, nid, 700 + nid)} for nid in (5, 6, 7, 8)}
    _gp, rows = _rows(lay, (5, 6, 7, 8), pkts, {"o5": 10, "o6": 10, "o8": 10}, refused={7: "guard_quarantined_quarantine"})
    divs, _ = _judge(gp, lay, rows, fragment_id=0, version=3, accepted_index={}, ramp_history={}, ledger=ledger, term=1)
    assert "guard_unexpected_reject" in {d.kind for d in divs}


def test_attack4_on_records_without_the_ledger_a_spared_identity_can_gain_sixteen_times():
    """The reputation factor acts at arrival and again in the merge (a quarter each on probation: a
    sixteenth). On these records both are bounded, not derived: a factor of 1 is always inside the bound.
    Stated here so the number is not understated again; the recorded ledger derives the one factor."""
    gp = IndependentGuardPolicy.from_sealed(public_v2_policy())
    ledger = GuardStandingLedger(gp)
    for v in (1, 2, 3, 4):
        ledger.note_row(0, v, 7, "rejected:guard_norm_outlier")
    assert ledger.allowed_factors(7, 0, 5) == (1.0, 0.5, 0.25)
    assert (1.0 * 1.0) / (0.25 * 0.25) == 16.0
