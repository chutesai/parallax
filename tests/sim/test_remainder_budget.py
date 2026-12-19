"""Additive publication: a carried remainder that trips an aggregate bound no longer halts a fragment for ever
(review F1.3).

A version's intended change is V = D + R: the round's outer step plus the remainder carried from earlier
versions. The aggregate bounds judge what the version displaces. A remainder large enough to trip one
halted the round; a halt leaves the remainder as it is; the next round, whatever its step, halted again.

Now such a version releases a part of the remainder: D + R / 2^j for the smallest j (1..16) inside every
bound, else D alone. The step itself is never scaled (a step out of bounds halts as before), no version
displaces more than the bounds allow, and what is not released stays in the remainder and drains. The
record names the shift (`pub.xadd_remainder_shift`); a replay and both checkers rebuild the version from it.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.trunk_syncer import pub_additive as A, publish as P
from mesh.runtime.trunk_syncer.learner import FragmentLayout
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

M = 4096
MODE = "add:205:1"


def _views():
    params = {"blocks.0.w": torch.zeros(M, dtype=torch.bfloat16)}
    layout = FragmentLayout.from_views(0, [TensorFragmentView("blocks.0.w")], params, sensitive_names=[])
    return class_views(layout)


def _cfg(**kw):
    return SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, publication_residual=True,
                        outer_arithmetic=1, max_aggregate_rms=0.05, max_aggregate_abs=0.5, max_cumulative_rms=1.0, **kw)


def _step(value: float):
    d = torch.full((M,), value, dtype=torch.float32)
    return type("S", (), {"D_exact": d, "M": torch.zeros(M), "D": d, "merge": None})()


def test_an_oversized_remainder_is_released_in_parts_and_drains():
    """The reviewer's scene: a remainder of 0.6 on every value, a step of 0.0001, bounds 0.05 (root mean
    square) and 0.5 (largest value). It halted in every round; the remainder never changed."""
    views, cfg = _views(), _cfg()
    pub = torch.zeros(M, dtype=torch.bfloat16)
    residual = torch.full((M,), 0.6, dtype=torch.float32)
    start = float(residual.double().norm())
    history: list[float] = []
    shifts, norms = [], []
    for v in range(1, 401):
        out = P.publish(pub, {"rda": _step(1e-4)}, cfg, views=views, version=v, residual=residual, exact_delta=MODE,
                        rms_history=tuple(history))
        assert out.is_update, f"version {v}: {out.verdict}"
        assert out.stats["rms"] <= 0.05 and out.stats["max_abs"] <= 0.5 and out.stats["cumulative_rms"] <= 1.0
        # nothing is dropped: the published state plus the remainder is the state before plus the full intended change
        moved = out.pub_new.float().reshape(-1) - pub.float().reshape(-1)
        assert torch.equal(out.residual_new.reshape(-1), (torch.full((M,), 1e-4) + residual) - moved)
        shifts.append(int(out.stats.get("xadd_remainder_shift", 0)))
        pub, residual = out.pub_new, out.residual_new.reshape(-1)
        history.append(float(out.stats["rms"]))
        norms.append(float(residual.double().norm()))
    assert shifts[0] >= 1, "the first version releases only a part of the remainder"
    assert shifts[-1] == 0, "once drained, a version releases everything again"
    assert norms[-1] < 0.05 * start, (start, norms[-1])
    assert max(norms) <= start * (1.0 + 1e-6), "the remainder never grows while it drains"


def test_a_step_that_is_out_of_bounds_by_itself_halts_as_before():
    views, cfg = _views(), _cfg()
    pub = torch.zeros(M, dtype=torch.bfloat16)
    for residual in (None, torch.zeros(M), torch.full((M,), 0.6)):
        kw = {} if residual is None else {"residual": residual}
        out = P.publish(pub, {"rda": _step(1.0)}, cfg, views=views, version=1, exact_delta=MODE, **kw)
        assert not out.is_update and out.verdict == "noop:halt:aggregate_rms_bound"


def test_inside_the_bounds_nothing_changes():
    views, cfg = _views(), _cfg()
    g = torch.Generator().manual_seed(5)
    pub = (torch.randn(M, generator=g) * 0.05).to(torch.bfloat16)
    residual = torch.randn(M, generator=g) * 1e-3
    d = torch.randn(M, generator=g) * 1e-3
    step = type("S", (), {"D_exact": d, "M": torch.zeros(M), "D": d, "merge": None})()
    out = P.publish(pub, {"rda": step}, cfg, views=views, version=1, residual=residual, exact_delta=MODE)
    assert out.is_update and "xadd_remainder_shift" not in out.stats
    blob, bits, _info = A.build(pub.view(torch.int16).numpy(), (d + residual).numpy(), A.parse_mode(MODE))
    assert out.blob == blob and torch.equal(out.pub_new.view(torch.int16), torch.from_numpy(bits))


def test_a_replay_rebuilds_the_version_from_the_shift_the_record_names_whatever_its_own_bounds():
    views, cfg = _views(), _cfg()
    pub = torch.zeros(M, dtype=torch.bfloat16)
    residual = torch.full((M,), 0.6, dtype=torch.float32)
    live = P.publish(pub, {"rda": _step(1e-4)}, cfg, views=views, version=1, residual=residual, exact_delta=MODE)
    shift = int(live.stats["xadd_remainder_shift"])
    unbounded = dc_replace(cfg, max_aggregate_rms=float("inf"), max_aggregate_abs=float("inf"), max_cumulative_rms=float("inf"))
    replay = P.publish(pub, {"rda": _step(1e-4)}, unbounded, views=views, version=1, residual=residual, exact_delta=f"{MODE}+r{shift}")
    assert replay.blob == live.blob and replay.digest == live.digest and torch.equal(replay.residual_new, live.residual_new)
    assert int(replay.stats["xadd_remainder_shift"]) == shift
    # and a record without a shift is replayed with everything released, also by a home whose bounds would trip
    full = P.publish(pub, {"rda": _step(1e-4)}, unbounded, views=views, version=1, residual=residual, exact_delta=MODE)
    assert "xadd_remainder_shift" not in full.stats
    again = P.publish(pub, {"rda": _step(1e-4)}, unbounded, views=views, version=1, residual=residual, exact_delta=MODE + "+r0")
    assert again.blob == full.blob
    assert P.split_remainder_shift("add:205:1+r3") == ("add:205:1", 3) and P.split_remainder_shift("add:205:1") == ("add:205:1", None)
    with pytest.raises(ValueError):
        P.split_remainder_shift("add:205:1+r99")


# ---------------------------------------------------------------------------------------------------
# a real home whose remainder trips its bound, and both checkers
# ---------------------------------------------------------------------------------------------------

NODES = tuple(range(1001, 1007))
SEALED = {"v": 1, "per_block": 8, "value_bits": 1}


def _home_run(tmp_path, bound: dict | None, rounds: int = 8):
    sc = SC.Scene(tmp_path, NODES, owner=1001, run_id="fx-sec5-budget")
    sc.lth["publication_additive"] = dict(SEALED)
    sc.home.engine.exact_publication = "add:8:1"
    if bound is not None:
        for p in list(sc.home._frag_bounds):
            sc.home._frag_bounds[p] = dc_replace(sc.home._frag_bounds[p], max_aggregate_rms=float(bound[p]))
    for r in range(1, rounds + 1):
        for fid in sc.fids:
            for nid in sc.nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


@pytest.mark.parametrize("which", ["simulator", "kit"])
def test_a_real_home_under_its_bound_keeps_publishing_and_both_checkers_rebuild_every_version(tmp_path, which):
    free = _home_run(tmp_path / "free", None)
    bound = {}
    for f in free.fids:
        rms = [float(r.stats["pub.rms"]) for r in free.records[f]]
        assert all(r.kind == "UPDATE" for r in free.records[f]) and rms[2] > rms[0] * 1.2, "the scene: the remainder raises what a version displaces"
        bound[f] = math.sqrt(rms[0] * rms[2])          # between the first round's displacement and the third's
    sc = _home_run(tmp_path / "bounded", bound)
    kinds = [(f, r.version, r.kind, r.reason) for f in sc.fids for r in sc.records[f]]
    assert all(k[2] == "UPDATE" for k in kinds), f"the home halted under a bound its own steps are inside: {kinds}"
    shifts = [int(r.stats.get("pub.xadd_remainder_shift", 0)) for f in sc.fids for r in sc.records[f]]
    assert any(shifts), "the scene: at least one version released only a part of the remainder"
    assert all(float(r.stats["pub.rms"]) <= bound[f] for f in sc.fids for r in sc.records[f])
    rep, state = sc.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual[:160]) for d in rep.divergences][:4]
    assert sc.state_differences(state) == []           # the remainder too, bit for bit
