"""Tests for PackedTernaryLinear residual buffer correctness.

Validates the bf16 CPU-pinned residual buffer that captures what
requantization discards, ensuring production packed ternary experts
are functionally equivalent to bf16 shadow weight training.
"""

import torch
import torch.nn as nn

from mesh.model.packed_ternary import (
    PackedTernaryLinear,
    PackedTernaryExpertMLP,
    PackedTernaryParamProxy,
    unpack_ternary,
)


def _make_ternary_linear(out_features=128, in_features=256, seed=42):
    """Create a simple nn.Linear with weights suitable for ternary quantization."""
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=False)
    # Scale weights to have reasonable ternary alpha
    linear.weight.data.normal_(0, 0.01)
    return linear


def _make_packed_expert(out_features=128, in_features=256, seed=42):
    """Create a PackedTernaryExpertMLP from random weights."""
    torch.manual_seed(seed)
    up = nn.Linear(in_features, out_features, bias=False)
    up.weight.data.normal_(0, 0.01)
    down = nn.Linear(out_features, in_features, bias=False)
    down.weight.data.normal_(0, 0.01)

    class FakeExpert:
        up_proj = up
        down_proj = down

    return PackedTernaryExpertMLP.from_ternary_expert(FakeExpert())


class TestRoundtripInvariant:
    """Verify dequant(packed, alpha) + residual ≈ original bf16."""

    def test_from_ternary_linear_preserves_weights(self):
        linear = _make_ternary_linear()
        w_orig = linear.weight.data.to(torch.bfloat16).clone()

        ptl = PackedTernaryLinear.from_ternary_linear(linear)

        # Reconstruct: dequant + residual
        w_int8 = unpack_ternary(ptl.packed_w, ptl.out_features, ptl.in_features)
        dequant = w_int8.to(torch.bfloat16) * ptl.alpha.to(torch.bfloat16)
        reconstructed = dequant + ptl._residual

        assert torch.allclose(reconstructed, w_orig, atol=1e-4), (
            f"Max error: {(reconstructed - w_orig).abs().max().item()}"
        )

    def test_residual_is_not_none(self):
        linear = _make_ternary_linear()
        ptl = PackedTernaryLinear.from_ternary_linear(linear)
        assert ptl._residual is not None

    def test_residual_is_bf16(self):
        linear = _make_ternary_linear()
        ptl = PackedTernaryLinear.from_ternary_linear(linear)
        assert ptl._residual.dtype == torch.bfloat16


class TestMultiFlushAccumulation:
    """Apply many small deltas across flush cycles, verify accuracy."""

    def test_100_flush_cycles_accurate(self):
        expert = _make_packed_expert()
        proxy = PackedTernaryParamProxy(expert, "up_proj")

        # Track cumulative delta applied
        cumulative_delta = torch.zeros(proxy.numel(), dtype=torch.bfloat16)

        # Get initial shadow weight
        view0 = proxy.data
        initial_shadow = view0._ensure_bf16().clone().view(-1)

        for i in range(100):
            view = proxy.data
            delta = torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-5
            view.view(-1).add_(delta)
            cumulative_delta.add_(delta)
            view.flush()

        # After 100 flushes, reconstruct and compare to expected
        view_final = proxy.data
        final_shadow = view_final._ensure_bf16().clone().view(-1)
        expected = initial_shadow + cumulative_delta

        rel_error = (final_shadow - expected).abs().mean() / expected.abs().mean()
        # bf16 arithmetic accumulates rounding error over 100 cycles;
        # 1% relative error is expected. The key invariant is that this
        # does NOT grow unboundedly (old code without residual diverges).
        assert rel_error < 0.02, f"Relative error: {rel_error.item()}"


class TestAlphaStability:
    """Verify alpha doesn't decay over many flush cycles."""

    def test_alpha_stable_over_50_flushes(self):
        expert = _make_packed_expert()
        proj = expert.up_proj
        alpha_initial = proj.alpha.item()

        proxy = PackedTernaryParamProxy(expert, "up_proj")
        for _ in range(50):
            view = proxy.data
            # Apply tiny delta (shouldn't change alpha meaningfully)
            delta = torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-6
            view.view(-1).add_(delta)
            view.flush()

        alpha_final = proj.alpha.item()
        # Alpha should NOT decay by 33% per 25 steps (the old bug)
        ratio = alpha_final / alpha_initial
        assert ratio > 0.9, (
            f"Alpha decayed too much: {alpha_initial} → {alpha_final} (ratio={ratio})"
        )


class TestSubThresholdAccumulation:
    """Verify sub-threshold deltas accumulate in residual and eventually cross threshold."""

    def test_sub_threshold_deltas_accumulate(self):
        expert = _make_packed_expert()
        proxy = PackedTernaryParamProxy(expert, "up_proj")
        proj = expert.up_proj

        # Apply many sub-threshold deltas in the same direction
        for _ in range(50):
            view = proxy.data
            # Constant positive delta, small enough to be sub-threshold individually
            delta = torch.full((proxy.numel(),), 1e-5, dtype=torch.bfloat16)
            view.view(-1).add_(delta)
            view.flush()

        # Residual should have accumulated sub-threshold components
        assert proj._residual is not None
        # The residual norm should be non-trivial (accumulated sub-threshold info)
        residual_norm = proj._residual.abs().mean().item()
        assert residual_norm > 0, "Residual should capture sub-threshold accumulation"


class TestResidualDevice:
    """Verify residual stays on CPU."""

    def test_residual_on_cpu_after_init(self):
        linear = _make_ternary_linear()
        ptl = PackedTernaryLinear.from_ternary_linear(linear)
        assert ptl._residual.device == torch.device("cpu")

    def test_residual_on_cpu_after_flush(self):
        expert = _make_packed_expert()
        proxy = PackedTernaryParamProxy(expert, "up_proj")

        view = proxy.data
        delta = torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-4
        view.view(-1).add_(delta)
        view.flush()

        assert expert.up_proj._residual.device == torch.device("cpu")


class TestResidualReuse:
    """Verify pinned memory buffer is reused across flushes (no reallocation)."""

    def test_data_ptr_unchanged_across_flushes(self):
        expert = _make_packed_expert()
        proxy = PackedTernaryParamProxy(expert, "up_proj")

        # First flush to create residual
        view = proxy.data
        view.view(-1).add_(torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-4)
        view.flush()

        ptr_first = expert.up_proj._residual.data_ptr()

        # Second flush — should reuse same allocation
        view2 = proxy.data
        view2.view(-1).add_(torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-4)
        view2.flush()

        ptr_second = expert.up_proj._residual.data_ptr()
        assert ptr_first == ptr_second, "Residual buffer should be reused, not reallocated"


class TestCPUOnlyCompatibility:
    """All operations work without CUDA."""

    def test_full_cycle_cpu_only(self):
        # This test runs on CPU regardless of CUDA availability
        expert = _make_packed_expert()
        proxy = PackedTernaryParamProxy(expert, "up_proj")

        # Full cycle: ensure_bf16 → delta → flush → ensure_bf16 again
        view = proxy.data
        shadow_before = view._ensure_bf16().clone()
        delta = torch.randn(proxy.numel(), dtype=torch.bfloat16) * 1e-4
        view.view(-1).add_(delta)
        view.flush()

        view2 = proxy.data
        shadow_after = view2._ensure_bf16().clone()

        # Shadow should differ by approximately the delta
        diff = shadow_after.view(-1) - shadow_before.view(-1)
        assert torch.allclose(diff, delta, atol=1e-3), (
            f"Max deviation from expected delta: {(diff - delta).abs().max().item()}"
        )


class TestResidualExcludedFromStateDict:
    """Verify _residual is NOT in state_dict (plain attribute, not buffer)."""

    def test_residual_not_in_state_dict(self):
        linear = _make_ternary_linear()
        ptl = PackedTernaryLinear.from_ternary_linear(linear)
        sd = ptl.state_dict()
        assert "_residual" not in sd
        assert all("residual" not in k for k in sd.keys())


class TestDequantizeIncludesResidual:
    """Verify the data view reconstructs full shadow (dequant + residual)."""

    def test_ensure_bf16_includes_residual(self):
        expert = _make_packed_expert()
        proj = expert.up_proj

        # Get dequantized without residual
        w_int8 = unpack_ternary(proj.packed_w, proj.out_features, proj.in_features)
        pure_dequant = w_int8.to(torch.bfloat16) * proj.alpha.to(torch.bfloat16)

        # Get shadow via proxy (should include residual)
        proxy = PackedTernaryParamProxy(expert, "up_proj")
        view = proxy.data
        shadow = view._ensure_bf16().clone()

        # They should differ by exactly the residual
        diff = shadow - pure_dequant
        assert torch.allclose(diff, proj._residual, atol=1e-6)
