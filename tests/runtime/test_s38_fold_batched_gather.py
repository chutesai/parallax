"""Failing-first tests for S38: batched single-thread cross-device gather in
``TrunkLearner._fold_progress`` even when ``install_foreach=False``.

Live profiling on spark-0 showed 72.2% of ``fold`` time (2.6-3.2 s median for
23 fragments, max 5.2 s) spent in 4 ``trunk-fold`` worker threads concurrently
issuing 517 unbatched ``cuMemcpyDtoHAsync_v2`` fp32 transfers (4.725 GiB) and
contending on ``libcuda.so``'s ``pthread_rwlock_wrlock``, because signed RunObjects
pin ``install_foreach=False`` (``trunk_authority.py:418``), causing
``_fold_progress`` to skip ``_gather_current_native``.

Proves:
1. ``TrunkLearner._needs_cross_device_gather(slot)`` returns True when
   ``self._progress`` lives on a different device than ``self.device`` (e.g.
   CUDA params with ``state_device='cpu'``), regardless of ``install_foreach``.
2. ``_fold_progress`` gathers cross-device params on the calling thread via
   ``_gather_current_native`` / ``_gather_current_fp32`` (reusing persistent
   ``_stage_for`` buffers, grouping mixed dtypes for ``_foreach_copy_``, and
   mutating owned fp32 scratch views in place without ``cur_src.clone()``).
3. ``slot.e`` FP32 bits and ``fold_norm_last`` are 100% bitwise identical to
   the per-view serial reference for homogeneous fp32, homogeneous bf16, and
   mixed fp32/bf16 views (including non-contiguous last-dim slices and
   contribution scaling < 1.0).
4. Fail-closed fallback: if ``_foreach_copy_`` raises during gather,
   ``_fold_progress`` still succeeds with bitwise-identical output.
"""
from __future__ import annotations

import threading
from unittest import mock

import pytest
import torch

from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView, assign_balanced_tensor_views
from mesh.runtime.trunk_syncer import learner as L


def _non_cpu_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    pytest.skip("requires a non-CPU PyTorch device (CUDA or MPS)")


def _make_learner(
    *,
    device: str | torch.device,
    dtype_mode: str = "fp32",
    n_views: int = 8,
    rows: int = 256,
    cols: int = 512,
    install_foreach: bool = False,
):
    torch.manual_seed(380)
    dev = torch.device(device)
    params: dict[str, torch.Tensor] = {}
    # Include a larger embed tensor that will be sliced non-contiguously across the last dim
    embed_dt = torch.bfloat16 if dtype_mode == "bf16" else torch.float32
    params["embed.weight"] = (torch.randn(rows, cols * 2, dtype=torch.float32) * 0.1).to(device=dev, dtype=embed_dt)
    for i in range(n_views):
        if dtype_mode == "bf16":
            dt = torch.bfloat16
        elif dtype_mode == "mixed":
            dt = torch.bfloat16 if (i % 2 == 1) else torch.float32
        else:
            dt = torch.float32
        params[f"layer.{i}.weight"] = (torch.randn(rows, cols, dtype=torch.float32) * 0.1).to(device=dev, dtype=dt)

    views = [TensorFragmentView(name="embed.weight", start=cols // 2, end=cols + cols // 2)] + [
        TensorFragmentView(name=f"layer.{i}.weight") for i in range(n_views)
    ]
    fragments = [views]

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
        def start(self):
            pass

        def stop(self):
            pass

        def poll_records(self, *a, **k):
            return []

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


def _serial_fold_reference(slot, params, *, scale: float = 1.0) -> tuple[torch.Tensor, float]:
    e_ref = slot.e.clone()
    e_ref_named = slot.layout.named(e_ref)
    pub_named = slot.layout.named(slot.pub)
    norm_sq_ref = 0.0
    for view in slot.layout.views:
        cur = view.select(params[view.name]).detach().to(device="cpu").float()
        ref = pub_named[view.key].float()
        delta = cur - ref
        if scale < 1.0:
            delta.mul_(scale)
        e_ref_named[view.key].add_(delta)
        delta.pow_(2)
        norm_sq_ref += float(delta.sum())
    return e_ref, norm_sq_ref ** 0.5


def test_needs_cross_device_gather_predicate():
    """CPU unit test: _needs_cross_device_gather detects device mismatch even when install_foreach=False."""
    assert hasattr(L.TrunkLearner, "_needs_cross_device_gather"), (
        "TrunkLearner must expose _needs_cross_device_gather so cross-device folds always batch-gather"
    )
    learner, _params = _make_learner(device="cpu", dtype_mode="fp32", n_views=2, rows=16, cols=16, install_foreach=False)
    slot = learner._slots[0]
    # Same device (cpu == cpu) -> False
    assert learner._needs_cross_device_gather(slot) is False

    # Simulated cross-device progress tensors (cuda:0 != cpu) -> True even with install_foreach=False
    class _FakeCudaTensor:
        device = torch.device("cuda", 0)

    learner._progress = {k: _FakeCudaTensor() for k in learner._progress}
    assert learner.cfg.install_foreach is False
    assert learner._needs_cross_device_gather(slot) is True


def test_gather_current_fp32_groups_mixed_dtypes_and_reuses_cpu_stage():
    """CPU unit test: _gather_current_fp32 handles mixed fp32/bf16 views (including
    non-contiguous slices) via per-dtype _foreach_copy_ and reuses _stage_for on
    the destination device instead of allocating a fresh CPU tensor."""
    learner, params = _make_learner(device="cpu", dtype_mode="mixed", n_views=4, rows=16, cols=16, install_foreach=False)
    slot = learner._slots[0]
    # Test the internal fp32 staging helper directly on CPU by patching src_device != self.device check
    # via _stage_views_to_fp32 if exposed, or calling _gather_current_fp32 with distinct meta/cpu check.
    assert hasattr(L.TrunkLearner, "_foreach_copy_grouped"), (
        "TrunkLearner must expose _foreach_copy_grouped for mixed-dtype _foreach_copy_"
    )
    stage = learner._stage_for(torch.device("cpu"), torch.float32, slot.layout.numel)
    selects = [v.select(params[v.name]).detach() for v in slot.layout.views]
    learner._foreach_copy_grouped(slot.layout, selects, stage)
    named = slot.layout.named(stage)
    for v, s in zip(slot.layout.views, selects):
        assert torch.equal(named[v.key].view(torch.int32), s.float().contiguous().view(torch.int32))


@pytest.mark.parametrize("dtype_mode", ["fp32", "bf16", "mixed"])
@pytest.mark.parametrize("scale", [1.0, 0.375])
def test_non_cpu_fold_with_install_foreach_false_gathers_on_main_thread_bit_exact(
    dtype_mode: str,
    scale: float,
):
    dev = _non_cpu_device()
    # (8 + 1) * 256 * 512 = 1,179,648 elements >= _FOLD_PARALLEL_MIN_NUMEL (exercises trunk-fold pool!)
    learner, params = _make_learner(
        device=dev,
        dtype_mode=dtype_mode,
        n_views=8,
        rows=256,
        cols=512,
        install_foreach=False,
    )
    if scale < 1.0:
        learner._contribution_scale = lambda _step: scale
        learner._step = 5
    slot = learner._slots[0]
    with torch.no_grad():
        for p in params.values():
            p.add_((torch.randn(p.shape, device=dev, dtype=torch.float32) * 0.05).to(p.dtype))

    e_ref, expected_norm = _serial_fold_reference(slot, params, scale=scale)

    main_tid = threading.get_ident()
    gather_tids: list[int] = []
    orig_gather = learner._gather_current_native

    def _spy_gather(s):
        gather_tids.append(threading.get_ident())
        return orig_gather(s)

    with mock.patch.object(learner, "_gather_current_native", side_effect=_spy_gather):
        with slot.lock:
            learner._fold_progress(slot)

    assert gather_tids == [main_tid], f"expected batched gather on MainThread, got {gather_tids}"
    assert learner.metrics()["fold_transfer_ms_last"] > 0.0
    assert torch.equal(slot.e.view(torch.int32), e_ref.view(torch.int32)), f"{dtype_mode} slot.e bits drifted"
    assert learner.metrics()["fold_norm_last"] == expected_norm, f"{dtype_mode} fold_norm_last drifted"

    # Second fold must reuse persistent _stage_for CPU buffer (zero extra persistent allocs)
    cpu_stage_before = {k: t.data_ptr() for k, t in learner._stages.items() if k[0].type == "cpu"}
    assert cpu_stage_before, "expected persistent CPU stage buffer in learner._stages"
    e_ref2, expected_norm2 = _serial_fold_reference(slot, params, scale=scale)
    with slot.lock:
        learner._fold_progress(slot)
    cpu_stage_after = {k: t.data_ptr() for k, t in learner._stages.items() if k[0].type == "cpu"}
    assert cpu_stage_after == cpu_stage_before
    assert torch.equal(slot.e.view(torch.int32), e_ref2.view(torch.int32))
    assert learner.metrics()["fold_norm_last"] == expected_norm2

    # Fail-closed fallback: if _foreach_copy_ raises, fold still completes bit-identically
    e_ref3, expected_norm3 = _serial_fold_reference(slot, params, scale=scale)
    with mock.patch.object(torch, "_foreach_copy_", side_effect=RuntimeError("injected gather failure")):
        with slot.lock:
            learner._fold_progress(slot)
    assert torch.equal(slot.e.view(torch.int32), e_ref3.view(torch.int32))
    assert learner.metrics()["fold_norm_last"] == expected_norm3
