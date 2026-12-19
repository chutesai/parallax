"""The sealed fixed-order arithmetic of an expert owner's fold (MESH_EVL_OWNER_HOST_FOLD_ARITH=1).

An owner's fold took two numbers with one tensor library call each: a contributor's norm for the norm clip
and the mean of |master| of a scale update. Their order of additions is the library build's (4 or 8 running
sums, by library version) and, for the mean of 32,768 elements or more, the fold's thread count; the
independent check had to be told both by an operator. Under the sealed key both numbers are fixed-order
double precision sums rounded to single precision once, and the check restates that rule and needs neither.

The kit's real owner classes fold as tests/runtime/test_expert_owner_host_check_differential.py::run_case
drives them (19 folds, 1 to 64 contributors, clipped contributors, scale updates at versions 8 and 16).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

import tests.runtime.test_expert_owner_host_check_differential as D
from mesh.runtime import expert_owner_host_merge as M
from mesh.runtime import expert_owner_host_requant as R
from mesh.runtime.legacy_expert_profile import validate_expert_lane_config
from mesh.runtime.trunk_syncer.merge import f64_norm, f64_sum
from mesh.wire.status import DynError


@pytest.fixture(autouse=True)
def _restore_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


def _fixed_case(monkeypatch, seed: int, threads: int, shape=None) -> dict:
    """run_case with the owner folding through the lean path under the sealed fixed-order arithmetic."""
    real_install = M.install
    monkeypatch.setattr(M, "install", lambda coord, **kw: real_install(coord, lean=True, arithmetic=1))
    # run_case measures how many running sums this host's library keeps, for the check that restates the
    # library. Under the sealed arithmetic nothing reads them: they are not measured here (on a build the
    # restatement does not cover, the measurement itself fails).
    monkeypatch.setattr(D, "library_norm_lanes", lambda: 4)
    monkeypatch.setattr(D, "library_mean_lanes", lambda: 4)
    return D.run_case(monkeypatch, seed, "stream", shape=shape, threads=threads)


def _exact(out: dict, spec) -> bool:
    res = out["fold_by_fold"](spec)
    return not (res["folds_with_other_masters"] or res["folds_with_other_parameters"] or res["folds_with_other_scales"])


def _no_build_knowledge(spec):
    """The check's specification without anything measured on the folding build."""
    return dataclasses.replace(spec, fold_arithmetic=1, clip_norm_lanes=0, scale_mean_lanes=0, scale_mean_threads=1)


@pytest.mark.parametrize("seed", [1, 2])
def test_the_check_follows_a_fixed_order_fold_without_lanes_or_threads(monkeypatch, seed):
    out = _fixed_case(monkeypatch, seed, threads=1)
    assert out["clipped_by_the_kit"] > 0, "the case must clip a contributor"
    assert _exact(out, _no_build_knowledge(out["spec"])), "the check with the sealed rule must follow every fold"
    rep = out["check_again"](_no_build_knowledge(out["spec"]))
    assert rep.exact and not rep.divergences


def test_the_fold_is_the_same_bytes_at_1_2_and_4_threads_at_a_size_where_the_library_mean_is_not(monkeypatch):
    """512 x 512: the library's mean of 262,144 elements adds one share per thread. Under the sealed rule
    the 19 state checksums and the scales are the same at every thread count."""
    seen = {}
    for threads in (1, 2, 4):
        with pytest.MonkeyPatch.context() as mp:
            out = _fixed_case(mp, 101, threads=threads, shape=D.LARGE)
        seen[threads] = ([str(c) for c in out["kit_checksums"]], [[float(a).hex() for a in s] for s in out["kit_scales"]])
        assert _exact(out, _no_build_knowledge(out["spec"]))
    assert seen[1] == seen[2] == seen[4]


def test_a_library_fold_is_not_followed_by_the_fixed_order_rule_and_the_reverse(monkeypatch):
    """The key selects the arithmetic on both sides: a fold made with the library's reductions is not
    reproduced by the check under the sealed rule, and a fixed-order fold is not reproduced by the check
    that restates the library (so a mismatch between owner and check cannot pass unnoticed)."""
    with pytest.MonkeyPatch.context() as mp:
        fixed = _fixed_case(mp, 1, threads=1)
    assert not _exact(fixed, fixed["spec"]), "the check that restates the library (4 running sums) must not pass a fixed-order fold"
    try:
        with pytest.MonkeyPatch.context() as mp:
            lib = D.run_case(mp, 1, "stream")
    except pytest.fail.Exception as exc:
        pytest.skip(f"this host's library order is not restated by the check on this base ({str(exc)[:90]}): the library "
                    "half of the comparison cannot be made here")
    assert _exact(lib, lib["spec"])
    assert not _exact(lib, _no_build_knowledge(lib["spec"]))


def test_the_two_numbers_are_the_fixed_order_sums():
    t = torch.from_numpy(np.frombuffer(np.random.default_rng(5).bytes(4 * 70_001), dtype="<i4").astype(np.float32) / 2.0**31)
    assert float(M._row_norm(t, 1)[0]) == float(np.float32(f64_norm(t)))
    assert M._row_norm(t, 1).dtype == torch.float32
    masters = [t[:65536].reshape(256, 256).clone()]
    prior = torch.zeros(65536, dtype=torch.int8)
    kw = dict(scale_policy="dynamic", scale_ema=0.9, scale_update_every=8, fold_number=8, permit_scale_update=True,
              ternary_24=True, previous_codes=prior, hysteresis=0.0625, policy=None)
    import mesh.model.federated_relora as kit

    if kit._ternary_24_pattern() != "pair8":
        pytest.skip("the lean requantization covers the pair8 pattern only")
    out = R.lean_requantize_masters(masters, [0.125], kit_function=kit.requantize_masters, arithmetic=1, **kw)
    want = float(max(np.float32(1e-5), np.float32(f64_sum(masters[0].abs()) / 65536.0)))
    alphas = out[1] if isinstance(out, tuple) else out["alphas"]
    assert float(alphas[0]) == want


def test_an_uncovered_configuration_is_refused_under_the_sealed_arithmetic():
    import mesh.model.federated_relora as kit

    masters = [torch.zeros(4, 8)]
    with pytest.raises(RuntimeError, match="fixed-order fold arithmetic"):
        R.lean_requantize_masters(masters, [0.125], kit_function=kit.requantize_masters, arithmetic=1, scale_policy="dynamic",
                                  scale_ema=0.9, scale_update_every=8, fold_number=8, permit_scale_update=True,
                                  ternary_24=False)


def test_the_key_needs_the_lean_fold_and_only_1_is_valid():
    class _C:
        _merge_dense_clients_chunked = staticmethod(lambda *a, **k: None)

    with pytest.raises(ValueError, match="FOLD_LEAN"):
        M.install(_C(), lean=False, arithmetic=1)
    with pytest.raises(ValueError):
        M.install(_C(), lean=True, arithmetic=2)
    base = {"v": 1, "profile": "p", "env": {"MESH_EVL_OWNER_HOST_FOLD_LEAN": "1", "MESH_EVL_OWNER_HOST_FOLD_ARITH": "1"}}
    try:
        validate_expert_lane_config(dict(base))
    except DynError as exc:                       # other required fields of the profile: not this key's refusal
        assert "FOLD_ARITH" not in str(exc)
    for env in ({"MESH_EVL_OWNER_HOST_FOLD_ARITH": "1"}, {"MESH_EVL_OWNER_HOST_FOLD_LEAN": "1", "MESH_EVL_OWNER_HOST_FOLD_ARITH": "2"}):
        with pytest.raises(DynError):
            validate_expert_lane_config({**base, "env": env})
