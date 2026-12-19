"""Failing-first tests for Deliverable 3: bit-exact multi-view CPU fold and
native-dtype batched gather without global torch.set_num_threads mutation."""
from __future__ import annotations

import time
from unittest import mock

import torch

from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, assign_balanced_tensor_views
from mesh.runtime.trunk_syncer import learner as L


def _make_learner(n_views: int = 8, rows: int = 512, cols: int = 512, *, install_foreach: bool = True):
    torch.manual_seed(42)
    params = {
        f"layer.{i}.weight": torch.randn(rows, cols, dtype=torch.bfloat16)
        for i in range(n_views)
    }
    fragments = assign_balanced_tensor_views(
        {k: tuple(v.shape) for k, v in params.items()},
        n_fragments=1,
    )
    cfg = L.LearnerConfig(
        H=2,
        tau=1,
        fold_on_install=True,
        anchor_windows=True,
        install_foreach=install_foreach,
        fold_threads=0,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )

    class _DummyTransport:
        def start(self): pass
        def stop(self): pass
        def poll_records(self, *a, **k): return []

    learner = L.TrunkLearner(
        fragments=fragments,
        params=params,
        node_id=1,
        incarnation=1,
        is_owner=True,
        cfg=cfg,
        transport=_DummyTransport(),
        device="cpu",
    )
    return learner, params


def test_fold_uses_native_dtype_gather_and_bounded_view_pool_without_set_num_threads():
    # Verify TrunkLearner exposes native-dtype gather + bounded CPU view fold helper
    assert hasattr(L.TrunkLearner, "_gather_current_native"), (
        "TrunkLearner must gather live views in native dtype to halve GPU->CPU bytes"
    )
    assert hasattr(L, "_get_fold_pool"), (
        "learner must provide a bounded ThreadPoolExecutor for multi-view CPU fold"
    )

    learner, params = _make_learner(n_views=8, rows=512, cols=512)
    # 8 * 512 * 512 = 2,097,152 elements (>= 1M parallel threshold)
    slot = learner._slots[0]
    with torch.no_grad():
        for p in params.values():
            p.add_(torch.randn_like(p) * 0.05)

    # Reference serial fold computed explicitly with the exact shipped formula
    e_ref = slot.e.clone()
    e_ref_named = slot.layout.named(e_ref)
    pub_named = slot.layout.named(slot.pub)
    norm_sq_ref = 0.0
    for view in slot.layout.views:
        cur = view.select(params[view.name]).detach().to(device="cpu").float()
        ref = pub_named[view.key].float()
        delta = cur - ref
        e_ref_named[view.key].add_(delta)
        delta.pow_(2)
        norm_sq_ref += float(delta.sum())
    expected_norm = norm_sq_ref ** 0.5

    # Run _fold_progress and prove:
    # 1. torch.set_num_threads is NEVER called when fold_threads=0
    # 2. slot.e bits and fold_norm_last are 100% bit-identical to serial reference
    with mock.patch("torch.set_num_threads", side_effect=AssertionError("must not mutate global torch threads")):
        with slot.lock:
            learner._fold_progress(slot)

    assert torch.equal(slot.e.view(torch.int32), e_ref.view(torch.int32)), "slot.e FP32 bits drifted"
    assert learner.metrics()["fold_norm_last"] == expected_norm, "fold_norm_last drifted"


def test_fold_parallel_scaled_contribution_is_bit_exact():
    learner, params = _make_learner(n_views=6, rows=512, cols=512)
    learner._contribution_scale = lambda step: 0.375
    learner._step = 5
    slot = learner._slots[0]
    with torch.no_grad():
        for p in params.values():
            p.add_(torch.randn_like(p) * 0.03)

    e_ref = slot.e.clone()
    e_ref_named = slot.layout.named(e_ref)
    pub_named = slot.layout.named(slot.pub)
    norm_sq_ref = 0.0
    for view in slot.layout.views:
        cur = view.select(params[view.name]).detach().to(device="cpu").float()
        ref = pub_named[view.key].float()
        delta = (cur - ref) * 0.375
        e_ref_named[view.key].add_(delta)
        delta.pow_(2)
        norm_sq_ref += float(delta.sum())
    expected_norm = norm_sq_ref ** 0.5

    with slot.lock:
        learner._fold_progress(slot)

    assert torch.equal(slot.e.view(torch.int32), e_ref.view(torch.int32)), "scaled slot.e FP32 bits drifted"
    assert learner.metrics()["fold_norm_last"] == expected_norm, "scaled fold_norm_last drifted"
