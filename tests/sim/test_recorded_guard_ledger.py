"""The guard ledger as a function of the record chain (sealed `update_guards.recorded_ledger`): the home
records the ledger time of every round and the frontier of records its merge read, and both independent
checkers run the home's own rule over the chain and DERIVE every ramp position, reputation factor and
quarantine refusal. Nothing is bounded and nothing of the home's state is taken from a record.

Second review, section 2(a). Each scene runs a REAL home (the trunk syncer with the real guards) on two
fragments; a dishonest one has its guard state made to lie, or its records altered and signed again.
"""
from __future__ import annotations

import importlib.util
import json
import random
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy, public_v2_policy, validate_policy  # noqa: E402
from mesh.guards import recorded_ledger as RL  # noqa: E402
from mesh.guards.engine import TrunkUpdateGuard  # noqa: E402
from mesh.participant.backends.synthetic.independent_oracle import (  # noqa: E402
    IndependentGuardPolicy, build_recorded_ledger_index,
)
from mesh.runtime.backbone import trunk_home as th  # noqa: E402
from mesh.runtime.trunk_syncer import syncer as SY  # noqa: E402

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
OLD = (1001, 1002, 1003)
NEW = tuple(range(1004, 1013))
BRIEFLY_BAD = (1004, 1005, 1006)        # refused in rounds 12 and 13
THROTTLED = 1011                        # refused in rounds 13, 14, 15
ON_PROBATION = 1012                     # refused in rounds 12 to 15: quarantined, on probation, back
JOIN, LAST = 12, 26
BAD_GAIN = 400.0
T0_MS = 1_700_000_000_000
SEALED = {"quarantine_duration_s": 60, "recorded_ledger": True}


def _bad(nid: int, r: int) -> bool:
    return ((nid in BRIEFLY_BAD and r in (12, 13)) or (nid == THROTTLED and r in (13, 14, 15))
            or (nid == ON_PROBATION and r in (12, 13, 14, 15)))


def _scene(tmp_path, nodes, *, cheat=None, overrides=None, run_id="fx-sec5r2-ledger"):
    sc = SC.Scene(tmp_path, nodes, owner=1001, run_id=run_id, cheat=cheat,
                  guard_overrides=(SEALED if overrides is None else overrides))
    if sc.guard.recorded is not None:
        # the ledger's clock is the scene's clock: the sealed quarantine of 60 s passes in a few rounds
        sc.guard.recorded._clock_ms = lambda: T0_MS + int(sc.clk() * 1000)
    return sc


def _rounds(sc, n, gain=lambda fid, nid, r: 1.0, start=1, nodes=None):
    for r in range(start, start + n):
        for fid in sc.fids:
            for nid in (nodes(r) if nodes else sc.nodes):
                sc.offer(fid, nid, r, gain(fid, nid, r))
        for fid in sc.fids:
            sc.until(fid, r)


def _kinds(rep, node: int | None = None):
    return {(d.kind, d.fragment_id, d.version) for d in rep.divergences if node is None or int(d.node_id or 0) == node}


def _resign(sc, rec) -> None:
    sc.proofs[f"{int(rec.fragment_id)}:{int(rec.version)}"] = json.loads(sc.signer.record_proof_metadata(th.check_record(rec))[0][1])


def _row(rec, nid):
    return next(c for c in rec.contributors if int(c.node_id) == nid)


def _pins(rec, nid):
    pc = next(iter(_row(rec, nid).per_class.values()))
    return {k: v for k, v in pc.items() if k in ("guard_ramp_rounds", "guard_rep_scale", "guard_intake_scale")}


# ---------------------------------------------------------------------------------------------------
# the honest home: exact, every value derived
# ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    sc = _scene(tmp_path_factory.mktemp("scene"), OLD + NEW)
    _rounds(sc, LAST, gain=lambda fid, nid, r: BAD_GAIN if _bad(nid, r) else 1.0,
            nodes=lambda r: OLD + (NEW if r >= JOIN else ()))
    return sc


def test_every_record_carries_the_ledger_time_and_the_frontier_its_merge_read(scene):
    last_t = 0
    for fid in scene.fids:
        for rec in scene.records[fid]:
            t, upto = RL.record_stamp(rec)
            assert t is not None and int(upto.get(fid, 0)) == int(rec.version) - 1
    for rec in sorted((r for f in scene.fids for r in scene.records[f]), key=lambda r: float(r.stats[RL.STAT_T])):
        assert float(rec.stats[RL.STAT_T]) > last_t                       # one home: strictly increasing
        last_t = float(rec.stats[RL.STAT_T])
    # the scene: quarantined inside a merge, then a reduced weight, then back; the factor acts ONCE
    seen = [str(_row(r, ON_PROBATION).disposition) for r in scene.records[0]if any(int(c.node_id) == ON_PROBATION for c in r.contributors)]
    assert any(s.startswith("rejected:guard_quarantined") for s in seen)
    factors = {_pins(r, ON_PROBATION).get("guard_rep_scale") for r in scene.records[0][16:] if _row(r, ON_PROBATION).accepted}
    assert {0.25, 0.5} <= factors and None in factors
    assert all("guard_intake_scale" not in pc for f in scene.fids for r in scene.records[f] for c in r.contributors for pc in c.per_class.values())


@BOTH
def test_the_honest_home_is_exact_and_everything_is_derived(scene, which):
    rep, state = scene.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.node_id, d.expected[:120], d.actual[:60]) for d in rep.divergences][:6]
    assert scene.state_differences(state) == []
    notes = rep.to_dict()["guard_notes"]
    assert notes["ramp_positions_derived"] > 500 and notes["reputation_factors_derived"] > 10
    assert notes["quarantine_refusals_derived"] >= 3
    assert not any(k.startswith(("ramp_positions_bounded", "reputation_factors_taken", "refusals_taken_from_the_record:guard_quarantined"))
                   for k in notes), notes
    unv = rep.to_dict()["unverified_refusals"]
    assert unv["recorded_ledger"] is True and unv["refusals_accepted_unverified"] == 0


def test_the_home_s_reads_are_the_checker_s_reads_on_the_recorded_trace(scene):
    """The second reader of the rule (the checkers' index over the records) against the first (the home's
    ledger, as it ingested them): the same value for every identity in every round of the run."""
    gp = IndependentGuardPolicy.from_sealed(scene.sealed_guards)
    fails = []
    index = build_recorded_ledger_index(gp, scene.sealed_guards, scene.records, [0, 1], scene.proofs, fails.append)
    assert fails == []
    n = 0
    for fid in scene.fids:
        for rec in scene.records[fid]:
            for c in rec.contributors:
                got = index.read(fid, int(rec.version), int(c.node_id))
                home = scene.guard.ledger_read(fid, int(rec.version), str(c.node_id))
                assert got == home, (fid, rec.version, c.node_id, got, home)
                if c.accepted:
                    pins = _pins(rec, int(c.node_id))
                    assert int(pins.get("guard_ramp_rounds", 10)) == got.ramp_rounds
                    assert float(pins.get("guard_rep_scale", 1.0)) == got.weight_scale
                n += 1
    assert n > 300


def test_without_the_key_no_record_carries_anything_of_it(tmp_path):
    sc = _scene(tmp_path, tuple(range(1001, 1009)), overrides={})
    assert sc.guard.recorded is None and "recorded_ledger" not in sc.sealed_guards
    assert "recorded_ledger" not in public_v1_policy() and "recorded_ledger" not in public_v2_policy()
    _rounds(sc, 2)
    assert not any(k.startswith("guard.") and not k.startswith("guard.enabled") for f in sc.fids for r in sc.records[f]
                   for k in r.stats if k.startswith(("guard.t_ms", "guard.upto", "guard.ref")))
    assert sc.guard.export_state().keys() == TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(public_v1_policy())).export_state().keys()
    assert validate_policy(dict(public_v2_policy(), recorded_ledger=True))["recorded_ledger"] is True
    with pytest.raises(Exception):
        validate_policy(dict(public_v2_policy(), recorded_ledger=1))


# ---------------------------------------------------------------------------------------------------
# dishonest homes
# ---------------------------------------------------------------------------------------------------

NODES = tuple(range(1001, 1009))
VICTIM, FRIEND = 1006, 1007


def _lying_reads(change):
    """A home whose ledger reads lie: `change(fragment, version, identity, honest read)` -> the read."""
    def cheat(guard):
        real = guard.ledger_read
        guard.ledger_read = lambda f, v, ident: change(int(f), int(v), int(ident), real(f, v, ident))
    return cheat


@BOTH
@pytest.mark.parametrize("sealed", [True, False])
def test_attack2_a_position_claimed_early_on_one_fragment_from_rounds_of_another(tmp_path, which, sealed):
    """The reviewer's scene with a real home: on fragment 0 the home treats its friend as established from
    round 1; on fragment 1 it records the friend's honest positions 0, 1, 2, ... Over twelve rounds the
    friend IS accepted at ten lower positions, on the other fragment and later. Records without the ledger
    cannot place those rounds after (0, 1) and the claim passes; with the ledger sealed every round says
    which records it read, and the position is derived."""
    if sealed:
        cheat = _lying_reads(lambda f, v, ident, st: dc_replace(st, ramp_rounds=10) if (ident == FRIEND and f == 0) else st)
        sc = _scene(tmp_path, NODES, cheat=cheat)
    else:
        ctx = {}

        def cheat(guard):
            real_n, real_plan = guard.young_ramp.accepted_rounds, guard.prepare_class_merge

            def plan(cohort, cls, cfg, **kw):
                ctx["fragment"] = int(cohort.fragment_id)
                try:
                    return real_plan(cohort, cls, cfg, **kw)
                finally:
                    ctx.clear()

            guard.prepare_class_merge = plan
            guard.young_ramp.accepted_rounds = lambda ident: 10 if (str(ident) == str(FRIEND) and ctx.get("fragment") == 0) else real_n(ident)

        sc = _scene(tmp_path, NODES, cheat=cheat, overrides={})
    # every round fragment 1 closes first, then fragment 0: the friend's positions on fragment 1 are 0, 1, 2, ...
    for r in range(1, 13):
        for fid in (1, 0):
            n_before = len(sc.records[fid])
            for nid in sc.nodes:
                sc.offer(fid, nid, r)
            sc.until(fid, n_before + 1)
    first = next(r for r in sc.records[0] if r.kind == "UPDATE")
    v1 = int(first.version)
    w = {int(c.node_id): float(c.weight) for c in first.contributors if c.accepted}
    assert w[FRIEND] > 2.0 * w[VICTIM], "the scene: in its first round on fragment 0 the friend has an established identity's weight"
    assert "guard_ramp_rounds" not in _pins(first, FRIEND)
    on_1 = [_pins(r, FRIEND).get("guard_ramp_rounds", 10.0) for r in sc.records[1] if r.kind == "UPDATE"]
    assert on_1[:10] == [float(k) for k in range(10)], on_1
    rep, _state = sc.check(which)
    if sealed:
        assert ("guard_ramp_position_not_derived", 0, v1) in _kinds(rep, FRIEND), _kinds(rep)
        assert not _kinds(rep, VICTIM)
    else:
        # stated, not hidden: these records cannot decide it (an honest home whose fragment 1 ran ahead
        # writes the same). Closed only by the sealed key.
        assert not {k for k in _kinds(rep, FRIEND) if k[0].startswith("guard_ramp")}


@BOTH
def test_attack4_sparing_an_identity_its_ledger_holds_back_is_caught(tmp_path, which):
    """An identity refused for its norm in three rounds is at half weight by the ledger. The home gives
    its friend the full weight. (Before: a factor of 1 was always inside the bound.)"""
    cheat = _lying_reads(lambda f, v, ident, st: dc_replace(st, weight_scale=1.0, quarantined=False, action="normal") if ident == FRIEND else st)
    sc = _scene(tmp_path, NODES, cheat=cheat)
    _rounds(sc, 8, gain=lambda fid, nid, r: BAD_GAIN if (nid == FRIEND and r in (3, 4, 5)) else 1.0)
    rep, _state = sc.check(which)
    kinds = {k for k, _f, _v in _kinds(rep, FRIEND)}
    assert "guard_reputation_factor_not_derived" in kinds, _kinds(rep)
    assert not _kinds(rep, VICTIM)


@BOTH
def test_a_weight_reduced_without_cause_is_caught_whatever_else_the_records_say(tmp_path, which):
    """The home halves an honest contributor's weight in every round. Refusal rows it adds afterwards to a
    LATER record do not help: no round that came before read that record."""
    cheat = _lying_reads(lambda f, v, ident, st: dc_replace(st, weight_scale=0.5, action="throttle") if ident == VICTIM else st)
    sc = _scene(tmp_path, NODES, cheat=cheat)
    _rounds(sc, 4)
    rep, _state = sc.check(which)
    assert ("guard_reputation_factor_not_derived", 0, 1) in _kinds(rep, VICTIM), _kinds(rep)
    assert ("guard_reputation_factor_not_derived", 1, 4) in _kinds(rep, VICTIM)


@BOTH
def test_a_quarantine_without_cause_is_caught(tmp_path, which):
    cheat = _lying_reads(lambda f, v, ident, st: dc_replace(st, weight_scale=0.0, quarantined=True, action="quarantine")
                         if (ident == VICTIM and v >= 3) else st)
    sc = _scene(tmp_path, NODES, cheat=cheat)
    _rounds(sc, 5)
    assert any(str(_row(r, VICTIM).disposition).startswith("rejected:guard_quarantined") for r in sc.records[0][2:])
    rep, _state = sc.check(which)
    assert ("guard_unexpected_reject", 0, 3) in _kinds(rep, VICTIM), _kinds(rep)


@BOTH
def test_a_quarantine_the_ledger_holds_and_the_home_does_not_apply_is_caught(tmp_path, which):
    """The friend is refused for its norm in rounds 2 to 5: out by the ledger from then on. The home keeps
    merging its offers at full weight."""
    cheat = _lying_reads(lambda f, v, ident, st: dc_replace(st, weight_scale=1.0, quarantined=False, action="normal") if ident == FRIEND else st)
    sc = _scene(tmp_path, NODES, cheat=cheat)
    _rounds(sc, 7, gain=lambda fid, nid, r: BAD_GAIN if (nid == FRIEND and r in (2, 3, 4, 5)) else 1.0)
    assert _row(sc.records[0][5], FRIEND).accepted
    rep, _state = sc.check(which)
    assert "guard_expected_reject" in {k for k, _f, _v in _kinds(rep, FRIEND)}, _kinds(rep)


@BOTH
def test_a_frontier_that_leaves_out_the_home_s_own_records_is_caught(tmp_path, which):
    """The friend is refused on fragment 1 only. On fragment 0 the home says its ledger held nothing of
    fragment 1 (and reads accordingly): the friend keeps its full weight there, and the weights follow from
    what the record says it read. But the same home had stamped those records of fragment 1 before."""
    def cheat(guard):
        real_stats, real_read = guard.round_stamp_stats, guard.ledger_read

        def stats(f, v):
            out = real_stats(f, v)
            if int(f) == 0:
                out = {k: x for k, x in out.items() if k != f"{RL.STAT_UPTO}1"}
            return out

        def read(f, v, ident):
            st = real_read(f, v, ident)
            if int(f) == 0 and int(ident) == FRIEND:
                return dc_replace(st, weight_scale=1.0, quarantined=False, action="normal")
            return st

        guard.round_stamp_stats, guard.ledger_read = stats, read

    sc = _scene(tmp_path, NODES, cheat=cheat)
    _rounds(sc, 8, gain=lambda fid, nid, r: BAD_GAIN if (nid == FRIEND and fid == 1 and r in (2, 3, 4)) else 1.0)
    rep, _state = sc.check(which)
    assert "guard_ledger_frontier_not_allowed" in {k for k, _f, _v in _kinds(rep)}, _kinds(rep)


@BOTH
def test_a_record_altered_after_the_fact_time_frontier_or_a_factor_at_arrival(tmp_path, which):
    sc = _scene(tmp_path, NODES)
    _rounds(sc, 4)
    honest = {f: list(sc.records[f]) for f in sc.fids}
    proofs = dict(sc.proofs)

    def with_stats(fid, version, change):
        sc.records = {f: list(honest[f]) for f in sc.fids}
        sc.proofs = dict(proofs)
        rec = sc.records[fid][version - 1]
        rec = dc_replace(rec, stats=change(dict(rec.stats)))
        sc.records[fid][version - 1] = rec
        _resign(sc, rec)
        rep, _state = sc.check(which)
        return {k for k, f, v in _kinds(rep) if (f, v) == (fid, version)}

    assert "guard_ledger_fields_missing" in with_stats(0, 3, lambda s: {k: v for k, v in s.items() if k != RL.STAT_T})
    back = float(honest[0][1].stats[RL.STAT_T])
    assert "guard_ledger_time_not_increasing" in with_stats(0, 3, lambda s: dict(s, **{RL.STAT_T: back}))
    assert "guard_ledger_frontier_not_allowed" in with_stats(0, 3, lambda s: dict(s, **{f"{RL.STAT_UPTO}0": 1.0}))
    assert "guard_ledger_frontier_not_allowed" in with_stats(0, 3, lambda s: dict(s, **{f"{RL.STAT_UPTO}1": 99.0}))
    # a reference machine strike named in a record of a run that seals no reference machine
    sc.records = {f: list(honest[f]) for f in sc.fids}
    sc.proofs = dict(proofs)
    rec = sc.records[1][1]
    rec = dc_replace(rec, stats=dict(rec.stats, **{f"{RL.STAT_REF}{VICTIM}": 4.0}))
    sc.records[1][1] = rec
    _resign(sc, rec)
    rep, _state = sc.check(which)
    assert "guard_reference_strike_without_a_reference_machine" in {d.kind for d in rep.divergences}
    # a factor at arrival: there is none under the key
    sc.records = {f: list(honest[f]) for f in sc.fids}
    sc.proofs = dict(proofs)
    rec = sc.records[0][2]
    rows = tuple(dc_replace(c, per_class={cls: dict(pc, guard_intake_scale=0.5) for cls, pc in c.per_class.items()})
                 if int(c.node_id) == VICTIM else c for c in rec.contributors)
    rec = dc_replace(rec, contributors=rows)
    sc.records[0][2] = rec
    _resign(sc, rec)
    rep, _state = sc.check(which)
    assert ("guard_reputation_factor_not_derived", 0, 3) in _kinds(rep, VICTIM)


# ---------------------------------------------------------------------------------------------------
# the rule itself, and a takeover
# ---------------------------------------------------------------------------------------------------

def _rec(g, u, t, rows, *, kind="UPDATE", upto=None, term=1, stats=None, final=False):
    st = {RL.STAT_T: float(t), **{f"{RL.STAT_UPTO}{k}": float(v) for k, v in (upto or {}).items()}, **(stats or {})}
    return SimpleNamespace(
        fragment_id=g, version=u, kind=kind, reason=("final" if final else ""), final=final, term=term, stats=st,
        contributors=[SimpleNamespace(node_id=n, disposition=d, offer_id=f"o{g}-{u}-{n}-{i}", per_class={})
                      for i, (n, d) in enumerate(rows)])


def _policy(**kw):
    return UpdateGuardsPolicy.from_sealed(public_v2_policy(recorded_ledger=True, **kw))


def test_fp2_fp3_fp4_one_record_is_one_event_per_identity_and_a_router_round_is_a_round():
    """FP2: an accepted router round (no pins, another fragment) raises the count for home and checker
    alike. FP3: refusals at arrival and inside the merge in ONE record are one strike, for both, whatever
    versions their offers were built on. FP4: three oversized offers of one hostile learner are three
    strikes of ITS OWN, a reduced weight for it, and nothing for anybody else."""
    pol = _policy()
    router = _rec(99, 1, 1000, [(1, "accepted"), (2, "accepted")])
    regular = _rec(0, 1, 2000, [(1, "accepted")], upto={99: 1})
    index = RL.RecordedLedgerIndex(pol, {99: [router], 0: [regular]})
    assert index.read(0, 1, 1).ramp_rounds == 1          # the router round, which records no position
    later = _rec(0, 2, 3000, [(1, "accepted")], upto={99: 1, 0: 1})
    index = RL.RecordedLedgerIndex(pol, {99: [router], 0: [regular, later]})
    # node 1: (99, 1) and (0, 1) carry one version number, one credit (as before the key); node 2: the router round alone
    assert index.read(0, 2, 1).ramp_rounds == 1 and index.read(0, 2, 2).ramp_rounds == 1
    home = RL.RecordedGuardLedger(pol, clock_ms=lambda: 2500)
    for g, r in ((99, router), (0, regular)):
        home.ingest_record(g, r)
    home.begin_round(0, 2)
    assert home.read(0, 2, "1") == index.read(0, 2, 1) and home.read(0, 2, "2") == index.read(0, 2, 2)

    one = _rec(0, 4, 5000, [(9, "rejected:guard_g_norm:9>1"), (9, "rejected:guard_g_norm:8>1"), (9, "rejected:guard_g_norm:7>1"),
                           (9, "rejected:guard_norm_outlier")])
    events, _refs = RL.record_events(one)
    assert events == {"9": {"r"}}
    recs = [_rec(0, v, 1000 * v, [(8, "rejected:guard_g_norm:9e+03>1e+03"), (7, "accepted")], upto={0: v - 1}) for v in (1, 2, 3)]
    recs.append(_rec(0, 4, 4000, [(8, "accepted"), (7, "accepted")], upto={0: 3}))
    index = RL.RecordedLedgerIndex(pol, {0: recs})
    assert index.read(0, 4, 8).weight_scale == 0.5 and index.read(0, 4, 8).action == "throttle"
    assert index.read(0, 4, 7) == RL.LedgerRead(3, 1.0, False, "normal")
    assert index.frontier_faults() == []
    # refusals the rule does not count are no event: a retry, a quarantine refusal, a NOOP's own reason
    quiet = _rec(0, 1, 1000, [(5, "rejected:guard_retry_grant_unavailable"), (5, "rejected:guard_quarantined_quarantine"),
                              (6, "rejected:cohort"), (6, "rejected:stale_version")], kind="NOOP")
    assert RL.record_events(quiet) == ({}, {})
    assert RL.record_events(_rec(0, 9, 1, [(5, "rejected:guard_norm_outlier")], kind="NOOP", final=True)) == ({}, {})


def test_expiry_is_by_the_recorded_time_and_never_by_a_clock():
    pol = _policy()                                      # window 3600 s, quarantine 900 s
    recs = [_rec(0, v, 1000 * v, [(5, "rejected:guard_norm_outlier")], upto={0: v - 1}) for v in (1, 2, 3, 4)]

    def at(t):
        return RL.RecordedLedgerIndex(pol, {0: recs + [_rec(0, 5, t, [(5, "accepted")], upto={0: 4})]}).read(0, 5, 5)

    assert at(5_000).quarantined and at(4_000 + 900_000 - 1).quarantined
    assert at(4_000 + 900_000).action == "probation" and at(4_000 + 900_000).weight_scale == 0.25
    assert at(4_000 + 3_600_001 + 900_000) == RL.LedgerRead(0, 1.0, False, "normal")     # every strike expired
    assert at(5_000) == at(5_000)


def test_a_reference_machine_strike_is_named_in_the_next_record_and_counted_from_it():
    pol = _policy()
    guard = TrunkUpdateGuard(pol)
    guard.recorded._clock_ms = lambda: 10_000
    for _ in range(4):
        guard._reference_rejection("7", round_id=3, reason="guard_loss_probe_regression", dedup_round=False)
    guard.begin_round(0, 1)
    stats = guard.round_stamp_stats(0, 1)
    assert stats[f"{RL.STAT_REF}7"] == 4.0 and guard.ledger_read(0, 1, "7").action == "normal"
    rec = _rec(0, 1, stats[RL.STAT_T], [(6, "accepted")], stats={f"{RL.STAT_REF}7": 4.0})
    guard.observe_replayed_record(0, rec)
    assert guard.recorded.pending_reference == {}
    guard.begin_round(0, 2)
    assert guard.ledger_read(0, 2, "7").quarantined
    nxt = _rec(0, 2, guard.round_stamp_stats(0, 2)[RL.STAT_T], [], upto={0: 1})
    index = RL.RecordedLedgerIndex(pol, {0: [rec, nxt]})
    assert index.read(0, 2, 7) == guard.ledger_read(0, 2, "7") and index.reference == {"7": 4}


def test_random_traces_two_homes_and_a_takeover_home_and_checker_agree():
    """Two homes, three fragments, random accepts and refusals, rounds closing in any order, a checkpoint
    and a takeover of fragment 0 by home B in the middle: for every record, the read of the home that
    wrote it equals the checker's read from the records alone."""
    rng = random.Random(7)
    pol = _policy(quarantine_duration_s=20, reputation_window_s=120)
    clock = [1_000_000]
    homes = {"A": RL.RecordedGuardLedger(pol, clock_ms=lambda: clock[0]), "B": RL.RecordedGuardLedger(pol, clock_ms=lambda: clock[0])}
    owner = {0: "A", 1: "A", 2: "B"}
    recs: dict[int, list] = {0: [], 1: [], 2: []}
    holder: dict[tuple[int, int], str] = {}
    term = {0: 1, 1: 1, 2: 1}
    home_reads = {}
    ckpt = None
    for step in range(400):
        clock[0] += rng.choice((0, 1, 500, 3000, 9000))
        g = rng.choice((0, 1, 2))
        h = homes[owner[g]]
        u = len(recs[g]) + 1
        t, upto = h.begin_round(g, u)
        rows = []
        for n in range(1, 7):
            x = rng.random()
            if x < 0.55:
                rows.append((n, "accepted"))
            elif x < 0.75 and n in (5, 6):
                rows.append((n, "rejected:guard_norm_outlier"))
            elif x < 0.8:
                rows.append((n, "rejected:guard_retry_grant_unavailable"))
        kind = "UPDATE" if rng.random() < 0.9 else "NOOP"
        if kind == "NOOP":
            rows = [(n, d if d != "accepted" else "rejected:cohort") for n, d in rows]
        rec = _rec(g, u, t, rows, kind=kind, upto=upto, term=term[g])
        for n in range(1, 7):
            home_reads[(g, u, n)] = h.read(g, u, str(n))
        recs[g].append(rec)
        holder[(g, u)] = owner[g]
        h.ingest_record(g, rec)
        if step == 150:
            ckpt = (len(recs[0]), homes["A"].to_state_dict())           # A's checkpoint of fragment 0
        if step == 230:
            # home A dies. B adopts fragment 0 from the checkpoint: the checkpoint's ledger, the records
            # replayed since, and the records of fragment 1 that A's last record of fragment 0 says it held
            v_c, state = ckpt
            b = homes["B"]
            b.load_state_dict(json.loads(json.dumps(state)), merge=True)
            for r in recs[0][v_c:]:
                b.ingest_record(0, r)
            _t_last, want = RL.record_stamp(recs[0][-1])
            for r in recs[1][b.frontier().get(1, 0): int(want.get(1, 0))]:
                b.ingest_record(1, r)
            assert b.frontier()[1] == int(want.get(1, 0)) and b.gaps == 0
            owner[0], term[0] = "B", 2
            owner[1], term[1] = "B", 2
            for r in recs[1][b.frontier().get(1, 0):]:
                b.ingest_record(1, r)
    index = RL.RecordedLedgerIndex(pol, recs)
    assert index.frontier_faults(holder) == []
    differ = [(k, home_reads[k], index.read(k[0], k[1], k[2])) for k in sorted(home_reads) if home_reads[k] != index.read(k[0], k[1], k[2])]
    assert differ == [], differ[:3]
    assert len({v for v in home_reads.values()}) > 8                    # the traces reach many states


def test_fp1_and_the_home_defect_a_successor_holds_what_its_predecessor_held(tmp_path):
    """Home A serves fragments 0 and 1 and accepts identity 1 on (0,1), (1,2), (1,3), (0,2). Home B adopts
    fragment 0 by replaying its records (no checkpoint). Without the key B's ramp counts the two rounds of
    fragment 0 alone: the identity restarts lower (the defect, and the false positive the checker then
    reported). With the key B reads, from the relays, the records of fragment 1 that the last record of
    fragment 0 says A held: B's ledger is A's, and the position B records is the one the checker derives."""
    plain = UpdateGuardsPolicy.from_sealed(public_v2_policy())
    a_old, b_old = TrunkUpdateGuard(plain), TrunkUpdateGuard(plain)
    pol = _policy()
    a_new, b_new = TrunkUpdateGuard(pol), TrunkUpdateGuard(pol)
    clock = [5_000]
    a_new.recorded._clock_ms = b_new.recorded._clock_ms = lambda: clock[0]
    chain: dict[int, list] = {0: [], 1: []}
    for g, u in ((0, 1), (1, 1), (1, 2), (1, 3), (0, 2)):
        clock[0] += 1000
        a_new.begin_round(g, u)
        st = a_new.round_stamp_stats(g, u)
        rows = [(1, "accepted")] if (g, u) != (1, 1) else [(2, "accepted")]
        rec = _rec(g, u, st[RL.STAT_T], rows, upto={int(k[len(RL.STAT_UPTO):]): int(v) for k, v in st.items() if k.startswith(RL.STAT_UPTO)})
        chain[g].append(rec)
        for guard in (a_old, a_new):
            guard.observe_replayed_record(g, rec)
    assert a_old.young_ramp.accepted_rounds("1") == 3
    for rec in chain[0]:
        b_old.observe_replayed_record(0, rec)
    assert b_old.young_ramp.accepted_rounds("1") == 2            # the defect without the key: one fragment's records only

    polled = []

    def poll_recs(g, since, include_blobs=False):
        polled.append((g, since))
        return [(r, None) for r in chain[g] if int(r.version) > int(since)]

    state = SimpleNamespace(meta={}, _replayed_records=list(chain[0]))
    fetched = SY._predecessor_ledger_records(SimpleNamespace(update_guards=b_new), 0, state, poll_recs)
    assert [(g, int(r.version)) for g, r in fetched] == [(1, 1), (1, 2), (1, 3)] and polled == [(1, 0), (1, 3)]
    # what the last record's frontier names must be readable, or the adoption fails and is tried again
    with pytest.raises(SY.ReplayError):
        SY._predecessor_ledger_records(SimpleNamespace(update_guards=b_new), 0, state, lambda g, since, include_blobs=False: [])

    def broken(g, since, include_blobs=False):
        raise OSError("relay away")

    with pytest.raises(SY.ReplayError):
        SY._predecessor_ledger_records(SimpleNamespace(update_guards=b_new), 0, state, broken)
    assert SY._predecessor_ledger_records(SimpleNamespace(update_guards=b_old), 0, state, poll_recs) == []   # nothing without the key
    for rec in chain[0]:
        b_new.observe_replayed_record(0, rec)
    for g, rec in fetched:
        b_new.observe_ledger_record(g, rec)
    clock[0] += 1000
    b_new.begin_round(0, 3)
    a_new.begin_round(0, 3)
    assert b_new.ledger_read(0, 3, "1") == a_new.ledger_read(0, 3, "1") and b_new.ledger_read(0, 3, "1").ramp_rounds == 3
    st = b_new.round_stamp_stats(0, 3)
    rec3 = _rec(0, 3, st[RL.STAT_T], [(1, "accepted")], term=2,
                upto={int(k[len(RL.STAT_UPTO):]): int(v) for k, v in st.items() if k.startswith(RL.STAT_UPTO)})
    index = RL.RecordedLedgerIndex(pol, {0: chain[0] + [rec3], 1: chain[1]})
    holder = {(g, int(r.version)): "A" for g in chain for r in chain[g]}
    holder[(0, 3)] = "B"
    assert index.frontier_faults(holder) == [] and index.read(0, 3, 1).ramp_rounds == 3
    # a successor that could not read them holds less, SAYS so in its frontier, and is derived as such
    b_less = TrunkUpdateGuard(pol)
    b_less.recorded._clock_ms = lambda: clock[0]
    for rec in chain[0]:
        b_less.observe_replayed_record(0, rec)
    b_less.begin_round(0, 3)
    st = b_less.round_stamp_stats(0, 3)
    rec3b = _rec(0, 3, st[RL.STAT_T], [(1, "accepted")], term=2,
                 upto={int(k[len(RL.STAT_UPTO):]): int(v) for k, v in st.items() if k.startswith(RL.STAT_UPTO)})
    index = RL.RecordedLedgerIndex(pol, {0: chain[0] + [rec3b], 1: chain[1]})
    assert index.frontier_faults(holder) == [] and index.read(0, 3, 1).ramp_rounds == 2 == b_less.ledger_read(0, 3, "1").ramp_rounds
    # the SAME home may not read less than its own previous record of the fragment did
    assert {k for _g, _u, k, _e, _a in index.frontier_faults({**holder, (0, 3): "A"})} == {"guard_ledger_frontier_not_allowed"}


def test_a_checkpoint_carries_the_ledger_to_the_home_that_adopts_from_it():
    pol = _policy()
    a, b = TrunkUpdateGuard(pol), TrunkUpdateGuard(pol)
    a.recorded._clock_ms = b.recorded._clock_ms = lambda: 9_000
    for v in (1, 2, 3, 4):
        a.observe_replayed_record(1, _rec(1, v, 1000 * v, [(5, "rejected:guard_norm_outlier"), (6, "accepted")], upto={1: v - 1}))
    exported = json.loads(json.dumps(a.export_state(fragment_id=0)))       # the checkpoint of ANOTHER fragment
    assert exported["recorded_ledger"]["upto"] == {"1": 4}
    b.import_state(exported, merge=True)
    a.begin_round(0, 1)
    b.begin_round(0, 1)
    assert b.ledger_frontier() == {1: 4}
    assert b.ledger_read(0, 1, "5") == a.ledger_read(0, 1, "5") and b.ledger_read(0, 1, "5").quarantined
    assert b.ledger_read(0, 1, "6").ramp_rounds == 4


def test_a_home_that_starts_on_replayed_fragments_reads_what_their_last_records_had_read(tmp_path, monkeypatch):
    """A home that starts again (the same holder, the same term: nothing in a record shows the restart)
    replays each fragment it serves. With the key it also reads, as at an adoption, the records of other
    fragments that each fragment's last record had read; without the key it asks for nothing."""
    asked = []
    other = _rec(7, 1, 500, [(1001, "accepted")])

    def fake_fetch(syncer, p, st, poll_recs):
        asked.append((int(p), [int(r.version) for r in st._replayed_records], callable(poll_recs) or poll_recs is None))
        return [(7, other)] if p == 0 else []

    real_genesis = SC.FragmentSyncState.genesis

    def genesis_with_replayed(fid, *a, **kw):
        st = real_genesis(fid, *a, **kw)
        st._replayed_records = [_rec(fid, 1, 900 + fid, [(1002, "accepted")])]
        return st

    monkeypatch.setattr(SY, "_predecessor_ledger_records", fake_fetch)
    monkeypatch.setattr(SC.FragmentSyncState, "genesis", staticmethod(genesis_with_replayed))
    sc = _scene(tmp_path, NODES)
    assert [a[0] for a in asked] == [0, 1] and all(a[1] == [1] and a[2] for a in asked)
    assert sc.guard.ledger_frontier() == {0: 1, 1: 1, 7: 1}
    asked.clear()
    plain = _scene(tmp_path / "plain", NODES, overrides={})
    assert asked == [] and plain.guard.recorded is None
