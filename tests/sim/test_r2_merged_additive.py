"""The remainder budget (sealed aggregate bounds, a remainder shift per version) together with the bounded
remainder of the bandwidth lane (sealed `outlier_x8`, `remainder_cap_x8` with `remainder_keep_x256`,
`hot_x8` with `hot_per_block` in `legacy_trunk_home.publication_additive`).

How the two act on one version (publish.py; both checkers' additive branch of `step_regular`):

  1. V = D + R_prev is the full intended change. The SHIFT j decides what the version is built from:
     D + R_prev / 2^j (j = 17: D alone). The outlier rule and the hot blocks are part of the build, so every
     candidate of the search and the chosen version are built with them.
  2. The remainder after the version is R' = V - (what moved): the FULL V, whatever the shift.
  3. The CAP then scales R' so that |R| <= max(keep * |R_prev|, cap * |D|), with the norms of the step and of
     the remainder carried in. It changes nothing of what the version publishes, so it takes no part in the
     search for the shift.

So a version can both hold remainder back (shift) and drop a part of what it holds (cap): the cap's bound
holds for every version, and the bounds on what a version displaces hold for every version. The cap does NOT
make the shift unnecessary: it bounds the remainder's norm by a multiple of the step's, and sealed aggregate
bounds tighter than (1 + cap) steps, or the bound on one value, are still tripped by a released remainder.

Real here: the home (`TrunkSyncer` through tests/sim/checker_scene.py, configured by the home runner's own
appliers), both independent checkers, a successor's replay. No home PROCESS runs here.
"""
from __future__ import annotations

import importlib.util
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.participant.backends.synthetic import independent_oracle as SIM
from mesh.runtime.trunk_syncer import pub_additive as A, syncer as S
from ops.a1 import genesis_manifest as gm
from ops.a1 import run_syncer_home as H
from scripts import trunk_independent_oracle as KIT

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

NODES = tuple(range(1001, 1007))
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
# outliers and the cap; and with hot blocks too
RULES = {
    "outlier_cap": {"v": 1, "per_block": 8, "value_bits": 1, "outlier_x8": 12, "remainder_cap_x8": 24, "remainder_keep_x256": 240},
    "outlier_cap_hot": {"v": 1, "per_block": 8, "value_bits": 1, "outlier_x8": 12, "remainder_cap_x8": 24,
                        "remainder_keep_x256": 240, "hot_x8": 9, "hot_per_block": 24},
}
ROUNDS = 12


def _home_run(tmp_path, sealed_add: dict, ppb: dict | None, *, rounds: int = ROUNDS, lie_shift: int | None = None):
    sc = SC.Scene(tmp_path, NODES, owner=1001, run_id="fx-sec5-r2-merged")
    sc.lth["publication_additive"] = dict(sealed_add)
    run_object = {"legacy_trunk_home": sc.lth}
    mode = H.apply_sealed_publication_additive(sc.home, run_object)        # what the home runner does at start
    assert mode == A.validate_sealed(sealed_add).mode == sc.home.engine.exact_publication
    if ppb is not None:
        sc.lth.update(ppb)
        sealed = TA.sealed_aggregate_bounds(sc.lth)
        assert sealed is not None
        sc.home.engine.sealed_aggregate_bounds = sealed
        for st in sc.states.values():
            st.rms_window = deque(st.rms_window, maxlen=int(sealed["cumulative_window"]))
    if lie_shift is not None:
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


def _ppb_for(free, *, rms_mult: float) -> dict:
    """Finite bounds a little over what the first version (no remainder yet) displaced in the run without
    bounds: a version that releases a carried remainder on top of its step trips them."""
    first = max(float(free.records[f][0].stats["pub.rms"]) for f in free.fids)
    return {"max_aggregate_rms_ppb": int(first * rms_mult * 1e9), "max_aggregate_abs_ppb": 10 ** 9,
            "max_cumulative_rms_ppb": int(first * rms_mult * 100.0 * 1e9), "cumulative_window": 24}


def _stat(sc, name: str) -> list[float]:
    return [float(r.stats.get(f"pub.{name}", 0.0)) for f in sc.fids for r in sc.records[f]]


def _replay(sc, fid: int):
    """A successor home's replay of the fragment from its genesis over the records the home committed."""
    manifest = gm.load_manifest(sc.genesis_dir)
    views = gm.class_views_of(manifest, fid)
    genesis = S.FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=gm.layout_of(manifest, fid).classes,
                                          digest=gm.manifest_digests(manifest)[fid], views=views)
    return S.replay_streaming_from_state(genesis, list(sc.records[fid]), sc.hub, fragment_id=fid, run_epoch=0, start_cursor=0,
                                         cfg=sc.home.cfg, bounds=sc.home.bounds, views=views,
                                         sealed_publication=S.sealed_publication_of(sc.home))


@pytest.fixture(scope="module", params=sorted(RULES))
def runs(request, tmp_path_factory):
    """(the rule's name, the home run with the rule and finite sealed bounds)."""
    sealed_add = RULES[request.param]
    free = _home_run(tmp_path_factory.mktemp("free"), sealed_add, None, rounds=3)
    ppb = _ppb_for(free, rms_mult=1.15)
    return request.param, ppb, _home_run(tmp_path_factory.mktemp("bounded"), sealed_add, ppb)


def test_the_run_has_versions_with_a_shift_a_binding_cap_and_outliers_at_once(runs):
    name, ppb, sc = runs
    recs = [r for f in sc.fids for r in sc.records[f]]
    assert all(r.kind == "UPDATE" for r in recs), "the home halted under its sealed bounds"
    rule = A.validate_sealed(RULES[name])
    for r in recs:                                  # every record names the whole sealed rule
        assert A.mode_of_record_stats(r.stats) == rule.mode
        assert float(r.stats["pub.rms"]) <= ppb["max_aggregate_rms_ppb"] / 1e9
    shifts, scales = _stat(sc, "xadd_remainder_shift"), [float(r.stats["pub.xadd_cap_scale"]) for r in recs]
    assert any(shifts) and 0.0 in shifts, shifts
    assert min(scales) < 1.0, scales
    both = [(s, c) for s, c in zip(shifts, scales) if s and c < 1.0]
    assert both, f"no version both held remainder back and had its remainder scaled: {list(zip(shifts, scales))}"
    assert sum(_stat(sc, "xadd_outliers")) > 0
    if "hot_x8" in RULES[name]:
        assert sum(_stat(sc, "xadd_hot_blocks")) > 0
    # THE BOUND of the cap holds for every version, also one that held remainder back
    cap, keep = rule.remainder_cap_x8 / 8.0, rule.remainder_keep_x256 / 256.0
    for f in sc.fids:
        prev = 0.0
        for r in sc.records[f]:
            now = float(r.stats["pub.residual_norm"])
            assert now <= (1.0 + 2.0 ** -20) * max(keep * prev, cap * float(r.stats["pub.xadd_step_norm"])), (f, r.version)
            prev = now


@BOTH
def test_both_checkers_rebuild_every_version_and_the_remainder_bit_for_bit(runs, which):
    _name, _ppb, sc = runs
    rep, state = sc.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual[:300]) for d in rep.divergences][:4]
    assert sc.state_differences(state) == []        # momentum, the publication remainder (its bytes), the digest
    for fid, st in sc.states.items():
        assert np.asarray(state[fid]["residual"], dtype=np.float32).tobytes() == \
            st.publication_residual.detach().cpu().numpy().astype(np.float32).tobytes()
        assert bool(st.publication_residual.any())


def test_a_successors_replay_rebuilds_the_state_and_the_remainder(runs):
    _name, _ppb, sc = runs
    for fid in sc.fids:
        st = _replay(sc, fid)
        assert st.version == sc.states[fid].version and st.digest == sc.states[fid].digest
        assert torch.equal(st.pub.reshape(-1).view(torch.int16), sc.states[fid].pub.reshape(-1).view(torch.int16))
        assert st.publication_residual.detach().numpy().astype(np.float32).tobytes() == \
            sc.states[fid].publication_residual.detach().numpy().astype(np.float32).tobytes()


@BOTH
def test_a_home_that_releases_nothing_is_reported_with_the_cap_sealed_too(tmp_path, runs, which):
    """With a cap a home that writes shift 17 on every version would not only hold the remainder back: the cap
    would then drop it. The checkers derive the shift from the sealed bounds whatever else the rule seals."""
    name, ppb, _sc = runs
    liar = _home_run(tmp_path, RULES[name], ppb, lie_shift=17, rounds=4)
    rep, _state = liar.check(which)
    assert not rep.exact
    said = [d.actual for d in rep.divergences if "pub.xadd_remainder_shift" in d.actual]
    assert said and "the record says 17, the sealed aggregate bounds give" in said[0], [(d.kind, d.actual[:200]) for d in rep.divergences][:3]


def test_the_checkers_own_arithmetic_takes_the_remainder_from_the_full_change_and_caps_that():
    """The stand-alone arithmetic by itself: with a shift the new carry is the FULL change minus what moved,
    scaled by the cap; the published state is that of the released part."""
    g = np.random.default_rng(5)
    n = 2 * 4096
    pub = (g.standard_normal(n) * 0.05).astype(np.float32)
    pub, raw = KIT._f32_round_bf16_f32(pub)
    d = (g.standard_normal(n) * 1e-3).astype(np.float32)
    carry = (g.standard_normal(n) * 2e-2).astype(np.float32)
    full = (d + carry).astype(np.float32)
    part = SIM.additive_values_to_publish(d, carry, 3)
    rule = (8, 1, 12, 8, 128)
    new_p, raw_p, res_plain = KIT._independent_additive_publication(pub, raw, part, rule, step=d, carry=carry)
    new_f, raw_f, res_full = KIT._independent_additive_publication(pub, raw, part, rule, step=d, carry=carry, remainder_of=full)
    assert raw_p == raw_f and np.array_equal(new_p, new_f)
    uncapped = (full - (new_f - pub)).astype(np.float32)
    norm = lambda x: float(np.sqrt(np.sum(np.square(x.astype(np.float64)))))   # noqa: E731
    target = max(norm(carry) * 128 / 256.0, norm(d) * 8 / 8.0)
    assert norm(uncapped) > target and norm(res_full) <= target * (1.0 + 2.0 ** -20)
    # the same direction as the full remainder (one scale), and not the released part's remainder
    scale = res_full[np.flatnonzero(uncapped)[0]] / uncapped[np.flatnonzero(uncapped)[0]]
    assert np.array_equal(res_full, uncapped * np.float32(scale))
    assert not np.array_equal(res_full, res_plain)
    # the home's own cap on the same remainder gives the same bytes
    capped, _stats = A.cap_remainder(uncapped, norm(carry), norm(d), A.PublicationAdditive(8, 1, 12, 8, 128))
    assert capped.tobytes() == res_full.tobytes()
    # without the argument nothing changed
    assert np.array_equal(KIT._independent_additive_publication(pub, raw, full, rule, step=d, carry=carry)[2],
                          KIT._independent_additive_publication(pub, raw, full, rule, step=d, carry=carry, remainder_of=full)[2])


# ---------------------------------------------------------------------------------------------------
# the router fragment's additive rule (sealed router_additive) is the run object's to say too
# ---------------------------------------------------------------------------------------------------

def test_the_router_rule_a_record_names_is_compared_with_the_sealed_one():
    """The merge brought a second additive mode, for the router fragment, whose rule both the replay and the
    stand-alone checker read from the record. The checkers now compare it with the sealed map. Function level
    only: no router home runs in this file."""
    sealed = {"v": 1, "per_block": 16, "value_bits": 1, "outlier_x8": 32, "remainder_cap_x8": 24, "remainder_keep_x256": 128}
    rule = A.validate_sealed(sealed)
    honest = {f"pub.router_avg.{k}": v for k, v in rule.stats().items()}
    honest.update({"pub.router_avg.xadd_carried": 9.0, "pub.router_avg.xadd_cap_scale": 0.5, "pub.router_avg.xadd_cap_target": 1.0,
                   "pub.router_avg.xadd_cap_dropped_norm": 0.1, "pub.router_avg.xadd_step_norm": 2.0, "pub.router_avg.xadd_outliers": 1.0,
                   "pub.router_avg.xadd_side": 1.0, "pub.router_avg.xadd_eligible": 30.0, "pub.router_avg.xadd_energy_share": 0.4})
    div = SIM.router_publication_mode_divergence
    assert KIT.router_publication_mode_divergence is div
    assert div({"router_additive": sealed}, honest) == ""
    assert div({}, {"pub.rms": 1.0}) == "" and div(None, None) == ""
    assert "did not seal" in div({}, honest)
    assert "does not name it" in div({"router_additive": sealed}, {"pub.rms": 1.0})
    assert div({"router_additive": dict(sealed, per_block=1)}, honest)                       # other parameters
    assert div({"router_additive": {"v": 1, "per_block": 16, "value_bits": 1}}, honest)      # parameters the run did not seal
    no_cap = {k: v for k, v in honest.items() if not k.endswith(("xadd_cap_x8", "xadd_keep_x256", "xadd_outlier_x8"))}
    assert div({"router_additive": sealed}, no_cap)                                          # the sealed cap left out
    # the regular fragments' rule is another key: one does not stand in for the other
    assert "did not seal" in div({"publication_additive": sealed}, honest)


def test_a_successors_replay_refuses_a_router_rule_its_run_did_not_seal():
    """The replay side of the same finding: `record_mode_refusal` let every router record through, so a
    successor rebuilt (and adopted the remainder of) whatever additive rule a router record named."""
    rule = A.validate_sealed({"v": 1, "per_block": 16, "value_bits": 1, "outlier_x8": 32, "remainder_cap_x8": 24, "remainder_keep_x256": 128})
    contributor = type("C", (), {"per_class": {"router_avg": object()}})()
    plain = type("Rec", (), {"stats": {"pub.rms": 1.0}, "contributors": (contributor,)})()
    additive = type("Rec", (), {"stats": {f"pub.router_avg.{k}": v for k, v in rule.stats().items()}, "contributors": (contributor,)})()
    assert S._exact_mode_of_record(additive) == f"off+ra={rule.mode}"
    refusal = S.record_mode_refusal
    assert refusal(None, additive) == "" and refusal(None, plain) == ""            # no sealed setting held: nothing judged
    for regular in ("", "auto", "add:205:1"):
        assert refusal(regular, plain) == ""
        assert "this run sealed 'none'" in refusal(regular, additive)              # the run sealed no router rule
        assert refusal(f"{regular}+ra={rule.mode}", additive) == ""
        assert "names the router additive rule 'none'" in refusal(f"{regular}+ra={rule.mode}", plain)
        assert refusal(f"{regular}+ra=add:1:1", additive)                          # other parameters
    # a record that names the rule but carries no contributor of the router class is judged as a router record too
    bare = type("Rec", (), {"stats": dict(additive.stats), "contributors": ()})()
    assert "this run sealed 'none'" in refusal("add:205:1", bare)
    # what a home gives its replays: the engine's settings, and the same from the run object before the home exists
    engine = type("E", (), {"exact_publication": "add:205:1", "router_additive": rule.mode})()
    assert S.sealed_publication_of(type("H", (), {"engine": engine})()) == f"add:205:1+ra={rule.mode}"
    engine.router_additive = ""
    assert S.sealed_publication_of(type("H", (), {"engine": engine})()) == "add:205:1"
    loop = type("Loop", (), {"exact_publication": False, "publication_direct": False})()
    lth = {"publication_additive": {"v": 1, "per_block": 205, "value_bits": 1}, "router_additive": rule.to_sealed()}
    assert H.sealed_publication_mode({"legacy_trunk_home": lth}, loop) == f"add:205:1+ra={rule.mode}"
    assert H.sealed_publication_mode({"legacy_trunk_home": {"router_additive": rule.to_sealed()}}, loop) == f"+ra={rule.mode}"
    # and the regular fragments' judgement does not read the router part
    regular_rec = type("Rec", (), {"stats": {"pub.xadd": 1.0, "pub.xadd_per_block": 205.0, "pub.xadd_form": 1.0}, "contributors": ()})()
    assert refusal(f"add:205:1+ra={rule.mode}", regular_rec) == ""
    assert refusal(f"+ra={rule.mode}", regular_rec)
