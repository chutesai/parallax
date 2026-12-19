"""Round 2 of the remainder budget (review of the fourth round's fixes, section 2c and the cleanup list).

1. The home's aggregate bounds are SEALED run parameters (`legacy_trunk_home.max_aggregate_rms_ppb`,
   `max_aggregate_abs_ppb`, `max_cumulative_rms_ppb`, `cumulative_window`). With them sealed both checkers
   DERIVE how much of a carried remainder an additive version releases and report a record that says
   anything else; before, the shift was the record's word, and a home could write 17 ("nothing released")
   on every version unseen.
2. A version that releases carried remainder leaves a reserve free under the cumulative bound, so a
   remainder that drains for many rounds no longer fills the window and halts the next honest step.
3. The shift is found with at most five builds after the first (it was up to seventeen).
4. A remainder shift that is no whole number is refused by the home's replay as by the checkers.
5. The stand-alone checker reports an additive record whose published blob is not an additive update.

Real here: `publish` and the home (`TrunkSyncer`, through tests/sim/checker_scene.py), both checkers.
The scene's home is given the sealed bounds the way `ops/a1/run_syncer_home.py` gives them to its engine
(that function is tested below by itself; no home PROCESS runs here).
"""
from __future__ import annotations

import importlib.util
import json
import math
from collections import deque
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.participant.backends.synthetic import independent_oracle as SIM
from mesh.runtime.canonical_root import Bounds
from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.trunk_syncer import pub_additive as A, publish as P, syncer as S
from mesh.runtime.trunk_syncer.learner import FragmentLayout
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
from scripts import trunk_independent_oracle as KIT

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

M = 4096
MODE = "add:205:1"
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])


def _views():
    params = {"blocks.0.w": torch.zeros(M, dtype=torch.bfloat16)}
    layout = FragmentLayout.from_views(0, [TensorFragmentView("blocks.0.w")], params, sensitive_names=[])
    return class_views(layout)


def _cfg(**kw):
    base = dict(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, publication_residual=True,
                outer_arithmetic=1, max_aggregate_rms=0.05, max_aggregate_abs=0.5, max_cumulative_rms=1.0)
    base.update(kw)
    return SyncerConfig(**base)


def _step_of(d: torch.Tensor):
    return type("S", (), {"D_exact": d, "M": torch.zeros(M), "D": d, "merge": None})()


def _rms(t: torch.Tensor) -> float:
    from mesh.runtime.trunk_syncer.merge import f64_dot
    return math.sqrt(f64_dot(t, t) / float(M))


def _reserve(cfg) -> float:
    """The test's own statement of the reserve: one full step, never more than half the cumulative bound."""
    return min(cfg.max_aggregate_rms, cfg.max_cumulative_rms / 2.0) if math.isfinite(cfg.max_cumulative_rms) else 0.0


def _linear_reference(pub, d, residual, cfg, history):
    """The shift a search through 1, 2, 3, ... gives: the smallest admissible, else 17. The test's own
    arithmetic for what is admissible (nothing of publish.py but the blob builder)."""
    old = pub.reshape(-1)
    rule = A.parse_mode(MODE)
    keep = max(0, int(cfg.cumulative_window) - 1)
    before = float(sum(list(history)[-keep:] if keep else []))

    def admissible(part):
        _blob, bits, _info = A.build(old.view(torch.int16).numpy(), part.numpy(), rule)
        disp = torch.from_numpy(bits).view(torch.bfloat16).float() - old.float()
        rms = _rms(disp)
        return (rms <= cfg.max_aggregate_rms and float(disp.abs().max()) <= cfg.max_aggregate_abs
                and before + rms <= cfg.max_cumulative_rms - _reserve(cfg))

    if not bool(residual.any()) or admissible(d + residual):
        return 0
    for j in range(1, 17):
        if admissible(d + residual * np.float32(2.0 ** -j)):
            return j
    return 17


# ---------------------------------------------------------------------------------------------------
# the search
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("remainder", [0.03, 0.06, 0.11, 0.2, 0.6, 3.0, 40.0, 3000.0, 1e7])
def test_the_search_finds_the_smallest_admissible_shift_with_at_most_five_builds_after_the_first(monkeypatch, remainder):
    views, cfg = _views(), _cfg()
    g = torch.Generator().manual_seed(11)
    pub = (torch.randn(M, generator=g) * 0.05).to(torch.bfloat16)
    residual = torch.full((M,), float(remainder), dtype=torch.float32) * (1.0 + 0.1 * torch.rand(M, generator=g))
    d = torch.randn(M, generator=g) * 1e-4
    want = _linear_reference(pub, d, residual, cfg, ())
    builds = []
    real_build = A.build
    monkeypatch.setattr(A, "build", lambda *a, **k: (builds.append(1), real_build(*a, **k))[1])
    out = P.publish(pub, {"rda": _step_of(d)}, cfg, views=views, version=1, residual=residual, exact_delta=MODE)
    assert out.is_update
    got = int(out.stats.get("xadd_remainder_shift", 0))
    assert got == want, (remainder, got, want)
    assert len(builds) <= 6, f"{len(builds)} builds for one version (the first, then at most five)"
    if remainder >= 0.6:
        assert got >= 1


def test_the_rule_where_d_alone_is_out_of_bounds_is_d_alone_and_the_round_halts_as_before():
    """Admissibility does not always grow with the shift. D = +0.3 and R = -0.6 on every value: D + R/2 is
    zero (inside every bound) while D + R/4 ... and D alone are outside. A search through 1, 2, 3, ... would
    publish shift 1; the rule tries 16 first, finds it outside, takes D alone, and the round halts because the
    step is out of bounds by itself (stated in publish.py: the step is never scaled). One definite outcome."""
    views, cfg = _views(), _cfg()
    pub = torch.zeros(M, dtype=torch.bfloat16)
    d = torch.full((M,), 0.3)
    residual = torch.full((M,), -0.6)
    assert _linear_reference(pub, d, residual, cfg, ()) == 1
    out = P.publish(pub, {"rda": _step_of(d)}, cfg, views=views, version=1, residual=residual, exact_delta=MODE)
    assert not out.is_update and out.verdict == "noop:halt:aggregate_rms_bound"


def test_the_reserve():
    assert P.remainder_release_reserve(0.05, 0.12) == 0.05
    assert P.remainder_release_reserve(0.05, 0.06) == 0.03          # never more than half the cumulative bound
    assert P.remainder_release_reserve(float("inf"), 0.12) == 0.06
    assert P.remainder_release_reserve(0.05, float("inf")) == 0.0   # no cumulative bound: nothing to reserve


# ---------------------------------------------------------------------------------------------------
# the cumulative window
# ---------------------------------------------------------------------------------------------------

def test_an_honest_step_after_ten_rounds_of_a_draining_remainder_still_publishes():
    """The reviewer's scene (`test_s1_f1_3_draining_determinism_and_cumulative_bound_attack`, second half),
    with ten rounds instead of three: per-version bound 0.05, cumulative bound 0.12 over a window of 5, a
    remainder of 0.6 on every value. Every round published right at what the bounds allowed, the window
    filled, and the next honest step (205 values of 0.2: root mean square 0.045, inside the per-version
    bound) halted with `cumulative_rms_bound`; a halt changes nothing, so the round after it halted too."""
    views = _views()
    cfg = _cfg(max_cumulative_rms=0.12, cumulative_window=5)
    pub = torch.zeros(M, dtype=torch.bfloat16)
    residual = torch.full((M,), 0.6, dtype=torch.float32)
    tiny = torch.full((M,), 1e-4)
    history: list[float] = []
    start = float(residual.double().norm())
    for v in range(1, 11):
        out = P.publish(pub, {"rda": _step_of(tiny)}, cfg, views=views, version=v, residual=residual,
                        rms_history=tuple(history), exact_delta=MODE)
        assert out.is_update, (v, out.verdict)
        pub, residual = out.pub_new, out.residual_new.reshape(-1)
        history.append(float(out.stats["rms"]))
        assert sum(history[-4:]) <= 0.12 - 0.05 + 1e-12, (v, history)       # the reserve stays free
    assert float(residual.double().norm()) < start, "the remainder drains meanwhile"
    honest = torch.zeros(M)
    honest[:205] = 0.20
    out = P.publish(pub, {"rda": _step_of(honest)}, cfg, views=views, version=11, residual=residual,
                    rms_history=tuple(history), exact_delta=MODE)
    assert out.is_update, f"the honest step after ten rounds of release halted: {out.verdict}"
    assert out.stats["rms"] <= 0.05 and out.stats["cumulative_rms"] <= 0.12
    # nothing is dropped by holding the remainder back
    moved = out.pub_new.float().reshape(-1) - pub.float().reshape(-1)
    assert torch.equal(out.residual_new.reshape(-1), (honest + residual) - moved)


# ---------------------------------------------------------------------------------------------------
# a shift that is no whole number
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [1.5, 0.25, 18.0, -1.0])
def test_a_remainder_shift_that_is_no_whole_number_is_refused_by_the_replay_as_by_the_checkers(bad):
    stats = {"pub.xadd": 1.0, "pub.xadd_per_block": 205.0, "pub.xadd_form": 1.0, "pub.xadd_remainder_shift": bad}
    with pytest.raises(ValueError, match="whole number"):
        SIM.remainder_shift_of_record(stats)
    rec = type("Rec", (), {"stats": stats, "contributors": ()})()
    with pytest.raises(ValueError, match="whole number"):
        S._exact_mode_of_record(rec)
    assert "whole number" in S.record_mode_refusal("add:205:1", rec)
    good = type("Rec", (), {"stats": dict(stats, **{"pub.xadd_remainder_shift": 3.0}), "contributors": ()})()
    assert S._exact_mode_of_record(good) == "add:205:1+r3" and S.record_mode_refusal("add:205:1", good) == ""


# ---------------------------------------------------------------------------------------------------
# the sealed keys
# ---------------------------------------------------------------------------------------------------

PPB = {"max_aggregate_rms_ppb": 50_000_000, "max_aggregate_abs_ppb": 500_000_000,
       "max_cumulative_rms_ppb": 120_000_000, "cumulative_window": 5}


def test_the_four_keys_are_sealed_together_as_integers():
    assert TA.sealed_aggregate_bounds({}) is None and TA.sealed_aggregate_bounds({"legacy_trunk_home": {}}) is None
    want = {"max_aggregate_rms": 0.05, "max_aggregate_abs": 0.5, "max_cumulative_rms": 0.12, "cumulative_window": 5}
    assert TA.sealed_aggregate_bounds(dict(PPB)) == want
    assert TA.sealed_aggregate_bounds({"legacy_trunk_home": dict(PPB)}) == want
    assert SIM.sealed_aggregate_bounds_of(dict(PPB)) == (0.05, 0.5, 0.12, 5)        # the checkers' own reading
    assert SIM.sealed_aggregate_bounds_of({}) is None
    for key in PPB:
        part = {k: v for k, v in PPB.items() if k != key}
        with pytest.raises(ValueError):
            TA.sealed_aggregate_bounds(part)
        with pytest.raises(ValueError):
            SIM.sealed_aggregate_bounds_of(part)
        for bad in (0, -1, 0.05, "5", True):
            with pytest.raises(ValueError):
                TA.sealed_aggregate_bounds(dict(PPB, **{key: bad}))
    for name in PPB:
        assert name in TA._ALL_CONFIG_KEYS
    assert SIM.IndependentPolicy.from_sealed_policy(dict(PPB, outer_arithmetic=1)).aggregate_bounds == (0.05, 0.5, 0.12, 5)
    assert KIT.IndependentPolicy.from_sealed_policy(dict(PPB, outer_arithmetic=1)).aggregate_bounds == (0.05, 0.5, 0.12, 5)
    assert SIM.IndependentPolicy.from_sealed_policy({"outer_arithmetic": 1}).aggregate_bounds is None


def test_the_home_takes_the_sealed_bounds_and_refuses_a_runtime_change_of_them():
    from ops.a1 import run_syncer_home as H

    file_bounds = Bounds(bounds_id="from-a-file", max_offer_rms=7.0, max_aggregate_rms=9.0, cumulative_window=24)
    cfg = _cfg()
    # nothing sealed: nothing changes
    assert H.apply_sealed_aggregate_bounds(file_bounds, cfg, {"legacy_trunk_home": {}}) == (file_bounds, cfg, None)
    assert H.apply_sealed_aggregate_bounds(file_bounds, cfg, None) == (file_bounds, cfg, None)
    bounds, cfg2, sealed = H.apply_sealed_aggregate_bounds(file_bounds, cfg, {"legacy_trunk_home": dict(PPB)})
    assert (bounds.max_aggregate_rms, bounds.max_aggregate_abs, bounds.max_cumulative_rms, bounds.cumulative_window) == (0.05, 0.5, 0.12, 5)
    assert bounds.max_offer_rms == 7.0 and bounds.bounds_id == "from-a-file"          # the file's other fields stand
    assert (cfg2.max_aggregate_rms, cfg2.max_cumulative_rms, cfg2.cumulative_window) == (0.05, 0.12, 5)
    with pytest.raises(H.HomeError, match="refusing to start"):
        H.apply_sealed_aggregate_bounds(file_bounds, cfg, {"legacy_trunk_home": {"cumulative_window": 5}})
    # a runtime change
    H.refuse_change_of_sealed_bounds(None, {"bounds": {"max_aggregate_rms": 99.0}})   # nothing sealed: as before
    H.refuse_change_of_sealed_bounds(sealed, {"learner_weight": 2.0})                 # not about the bounds
    H.refuse_change_of_sealed_bounds(sealed, {"bounds": bounds})                      # the same values
    for change in ({"bounds": dc_replace(bounds, max_aggregate_rms=99.0)}, {"bounds": {"bounds_id": "x", "max_aggregate_rms": 99.0}},
                   {"bounds": dc_replace(bounds, cumulative_window=2)}):
        with pytest.raises(H.HomeError, match="REFUSED_SEALED_BOUNDS"):
            H.refuse_change_of_sealed_bounds(sealed, change)


# ---------------------------------------------------------------------------------------------------
# a real home under sealed bounds, and both checkers
# ---------------------------------------------------------------------------------------------------

NODES = tuple(range(1001, 1007))
SEALED_ADD = {"v": 1, "per_block": 8, "value_bits": 1}


def _home_run(tmp_path, ppb: dict | None, *, rounds: int = 10, runtime_bounds=None, lie_shift: int | None = None):
    sc = SC.Scene(tmp_path, NODES, owner=1001, run_id="fx-sec5-r2-bounds")
    sc.lth["publication_additive"] = dict(SEALED_ADD)
    sc.home.engine.exact_publication = "add:8:1"
    if ppb is not None:
        sc.lth.update(ppb)
        sealed = {"max_aggregate_rms": ppb["max_aggregate_rms_ppb"] / 1e9, "max_aggregate_abs": ppb["max_aggregate_abs_ppb"] / 1e9,
                  "max_cumulative_rms": ppb["max_cumulative_rms_ppb"] / 1e9, "cumulative_window": ppb["cumulative_window"]}
        assert getattr(TA, "sealed_aggregate_bounds", lambda _l: sealed)(sc.lth) == sealed
        # what ops/a1/run_syncer_home.py does with the verified run object: the engine judges by the sealed
        # bounds, and the window of earlier versions holds as many as the sealed window
        sc.home.engine.sealed_aggregate_bounds = sealed
        for st in sc.states.values():
            st.rms_window = deque(st.rms_window, maxlen=int(sealed["cumulative_window"]))
    if runtime_bounds is not None:                       # a bounds object a file or a runtime change put there
        for p in list(sc.home._frag_bounds):
            sc.home._frag_bounds[p] = runtime_bounds
    if lie_shift is not None:
        # a REAL home made to lie: every version is built with this shift, whatever its rule says
        honest_publish = sc.home.engine.publish_fn

        def lying(*a, **k):
            if str(k.get("exact_delta", "")).startswith("add:") and "+r" not in str(k["exact_delta"]):
                k = dict(k, exact_delta=f"{k['exact_delta']}+r{lie_shift}")
            return honest_publish(*a, **k)

        sc.home.engine._publish = lying
    for r in range(1, rounds + 1):
        for fid in sc.fids:
            for nid in sc.nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


def _ppb_for(free, *, rms_mult: float, cum_mult: float, window: int) -> dict:
    first = max(float(free.records[f][0].stats["pub.rms"]) for f in free.fids)
    return {"max_aggregate_rms_ppb": int(first * rms_mult * 1e9), "max_aggregate_abs_ppb": 10 ** 9,
            "max_cumulative_rms_ppb": int(first * rms_mult * cum_mult * 1e9), "cumulative_window": window}


def _shifts(sc):
    return [int(r.stats.get("pub.xadd_remainder_shift", 0)) for f in sc.fids for r in sc.records[f]]


@pytest.fixture(scope="module")
def free_run(tmp_path_factory):
    return _home_run(tmp_path_factory.mktemp("free"), None)


@BOTH
@pytest.mark.parametrize("rms_mult,cum_mult,window", [(1.3, 100.0, 24), (1.3, 3.0, 4)])
def test_both_checkers_derive_every_shift_of_an_honest_home_from_the_sealed_bounds(tmp_path, free_run, which, rms_mult, cum_mult, window):
    ppb = _ppb_for(free_run, rms_mult=rms_mult, cum_mult=cum_mult, window=window)
    sc = _home_run(tmp_path, ppb)
    assert all(r.kind == "UPDATE" for f in sc.fids for r in sc.records[f]), "the home halted under its sealed bounds"
    shifts = _shifts(sc)
    assert any(shifts) and 0 in shifts, shifts
    bound = ppb["max_aggregate_rms_ppb"] / 1e9
    assert all(float(r.stats["pub.rms"]) <= bound for f in sc.fids for r in sc.records[f])
    rep, state = sc.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual[:200]) for d in rep.divergences][:4]
    assert sc.state_differences(state) == []


@BOTH
def test_a_home_that_releases_nothing_is_reported_when_the_bounds_are_sealed_and_only_then(tmp_path, free_run, which):
    """The reviewer's point (section 2c, last paragraph): a home that writes shift 17 on every version switches
    the error feedback off, and nothing saw it."""
    ppb = _ppb_for(free_run, rms_mult=1.3, cum_mult=100.0, window=24)
    liar = _home_run(tmp_path / "sealed", ppb, lie_shift=17, rounds=4)
    for f in liar.fids:      # the first version carries no remainder yet; every later one says "nothing released"
        assert [int(r.stats.get("pub.xadd_remainder_shift", 0)) for r in liar.records[f]][1:] == [17, 17, 17]
    rep, _state = liar.check(which)
    assert not rep.exact
    said = [d.actual for d in rep.divergences if "pub.xadd_remainder_shift" in d.actual]
    assert said and "the record says 17, the sealed aggregate bounds give 0" in said[0], [(d.kind, d.actual[:200]) for d in rep.divergences][:3]
    # the same home on a run that sealed no bounds: the shift is the record's word, as before this change
    unsealed = _home_run(tmp_path / "unsealed", None, lie_shift=17, rounds=4)
    rep, _state = unsealed.check(which)
    assert rep.exact, [(d.kind, d.actual[:200]) for d in rep.divergences][:3]


def test_a_bounds_object_put_in_at_run_time_does_not_loosen_the_sealed_bounds(tmp_path, free_run):
    ppb = _ppb_for(free_run, rms_mult=1.3, cum_mult=100.0, window=24)
    honest = _home_run(tmp_path / "honest", ppb)
    loose = _home_run(tmp_path / "loose", ppb, runtime_bounds=Bounds(bounds_id="loosened-at-run-time"))
    assert _shifts(loose) == _shifts(honest) and any(_shifts(loose))
    assert [r.digest for f in loose.fids for r in loose.records[f]] == [r.digest for f in honest.fids for r in honest.records[f]]


# ---------------------------------------------------------------------------------------------------
# the stand-alone checker and a blob that is no additive update
# ---------------------------------------------------------------------------------------------------

def test_an_additive_record_whose_published_blob_is_not_an_additive_update_is_reported(tmp_path):
    sc = _home_run(tmp_path, None, rounds=3)
    blobs = {(int(r.fragment_id), int(r.version)): b for r, b in sc.hub.records if b}
    assert A.is_additive(blobs[(0, 2)])
    rep = sc.check("kit", published_blobs=blobs)[0]
    assert rep.exact
    # the home names, for version 2, a blob that is no additive update, and signs that record
    other = b"MTZZ" + bytes(blobs[(0, 2)][4:])
    blobs[(0, 2)] = other
    recs = list(sc.records[0])
    recs[1] = dc_replace(recs[1], blob_cid=KIT._cid_of(other))
    sc.records[0] = recs
    sc.proofs["0:2"] = json.loads(sc.signer.record_proof_metadata(th.check_record(recs[1]))[0][1])
    rep = sc.check("kit", published_blobs=blobs)[0]
    assert not rep.exact and "additive_blob_mismatch" in {d.kind for d in rep.divergences}, [(d.kind, d.actual[:120]) for d in rep.divergences]
