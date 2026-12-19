"""Tests for grouped BMM MoE dispatch (_GroupedBMMMoEFn).

Verifies forward output and backward gradients match the per-expert loop
within bf16 tolerance.
"""

import torch
import torch.nn as nn

from mesh.model.expert import ExpertMLP
from mesh.model.moe_grouped import (
    _build_bmm_layout,
    grouped_bmm_moe_forward,
    install_stacked_expert_parameters,
)


def _make_experts(n_experts, d_model, hidden, device="cpu", dtype=torch.bfloat16):
    """Create a ModuleList of ExpertMLP with random weights."""
    experts = nn.ModuleList()
    for _ in range(n_experts):
        e = ExpertMLP(d_model, hidden).to(device=device, dtype=dtype)
        experts.append(e)
    return experts


def _reference_forward(expert_input, indices, weights, experts):
    """Per-expert loop reference (same as moe.py fallback path)."""
    n_tokens, d_model = expert_input.shape
    top_k = indices.shape[1]
    device = expert_input.device

    flat_expert_ids = indices.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_ids = (
        torch.arange(n_tokens, device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    )

    routed_out = torch.zeros_like(expert_input)
    sort_order = flat_expert_ids.argsort(stable=True)
    sorted_eids = flat_expert_ids[sort_order]
    sorted_tids = flat_token_ids[sort_order]
    sorted_wts = flat_weights[sort_order]

    changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
    starts = torch.cat([sorted_eids.new_zeros(1), changes])
    ends = torch.cat([changes, torch.tensor([len(sorted_eids)], device=device)])
    group_eids = sorted_eids[starts].tolist()

    for g_idx, eidx in enumerate(group_eids):
        s, e = starts[g_idx].item(), ends[g_idx].item()
        ti = sorted_tids[s:e]
        ew = sorted_wts[s:e]
        unique_ti, inv = ti.unique(return_inverse=True)
        expert_output = experts[eidx](expert_input[unique_ti])
        per_token_w = torch.zeros(unique_ti.shape[0], 1, device=ew.device, dtype=ew.dtype)
        per_token_w.scatter_add_(0, inv.unsqueeze(1), ew.unsqueeze(1))
        routed_out[unique_ti] += expert_output * per_token_w

    return routed_out


class TestGroupedBMMForward:
    """Forward correctness: grouped BMM matches per-expert loop."""

    def test_basic_forward(self):
        """Basic forward correctness with 4 experts, top-2 routing."""
        torch.manual_seed(42)
        n_experts, d_model, hidden = 4, 64, 128
        n_tokens, top_k = 32, 2

        experts = _make_experts(n_experts, d_model, hidden)
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        ref = _reference_forward(x, indices, weights, experts)
        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=False,
            chunk_size=2,
        )

        # bf16 tolerance: 1e-3 relative error
        assert torch.allclose(ref, out, rtol=1e-2, atol=1e-3), (
            f"Max diff: {(ref - out).abs().max().item()}"
        )

    def test_many_experts_sparse_routing(self):
        """32 experts with top-4 routing — most experts get 0-2 tokens."""
        torch.manual_seed(123)
        n_experts, d_model, hidden = 32, 64, 128
        n_tokens, top_k = 16, 4

        experts = _make_experts(n_experts, d_model, hidden)
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        ref = _reference_forward(x, indices, weights, experts)
        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=False,
            chunk_size=8,
        )

        # bf16 accumulation ordering differences → looser tolerance for many experts
        assert torch.allclose(ref, out, rtol=5e-2, atol=2e-2), (
            f"Max diff: {(ref - out).abs().max().item()}"
        )

    def test_single_token_per_expert(self):
        """Edge case: each expert gets exactly 1 token."""
        torch.manual_seed(7)
        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 4, 1

        experts = _make_experts(n_experts, d_model, hidden)
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.arange(n_experts).unsqueeze(1)  # Each token → different expert
        weights = torch.ones(n_tokens, top_k, dtype=torch.bfloat16)

        ref = _reference_forward(x, indices, weights, experts)
        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=False,
        )

        assert torch.allclose(ref, out, rtol=1e-2, atol=1e-3)


class TestGroupedBMMBackward:
    """Backward correctness: gradients match finite-difference / reference."""

    def test_input_gradient(self):
        """Gradient w.r.t. expert_input matches reference loop."""
        torch.manual_seed(42)
        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 8, 2

        experts = _make_experts(n_experts, d_model, hidden)
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        # Reference gradient
        x_ref = x.clone().requires_grad_(True)
        ref_out = _reference_forward(x_ref, indices, weights, experts)
        ref_out.sum().backward()
        grad_ref = x_ref.grad.clone()

        # Grouped BMM gradient
        x_test = x.clone().requires_grad_(True)
        test_out = grouped_bmm_moe_forward(
            x_test,
            indices,
            weights,
            experts,
            n_experts,
            ternary=False,
        )
        test_out.sum().backward()
        grad_test = x_test.grad.clone()

        # bf16 gradient tolerance is looser
        assert torch.allclose(grad_ref, grad_test, rtol=5e-2, atol=1e-2), (
            f"Input grad max diff: {(grad_ref - grad_test).abs().max().item()}"
        )

    def test_weight_gradient(self):
        """Gradient w.r.t. expert weights matches reference loop."""
        torch.manual_seed(42)
        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 8, 2

        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        # Reference gradient (through per-expert loop)
        experts_ref = _make_experts(n_experts, d_model, hidden)
        ref_out = _reference_forward(x, indices, weights, experts_ref)
        ref_out.sum().backward()
        ref_up_grads = [e.up_proj.weight.grad.clone() for e in experts_ref]

        # Grouped BMM gradient
        experts_test = _make_experts(n_experts, d_model, hidden)
        # Copy same weights
        for i in range(n_experts):
            experts_test[i].load_state_dict(experts_ref[i].state_dict())
        test_out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts_test,
            n_experts,
            ternary=False,
        )
        test_out.sum().backward()

        for i in range(n_experts):
            if experts_test[i].up_proj.weight.grad is not None and ref_up_grads[i] is not None:
                test_g = experts_test[i].up_proj.weight.grad
                ref_g = ref_up_grads[i]
                if ref_g.abs().max() > 0:
                    assert torch.allclose(ref_g, test_g, rtol=0.1, atol=1e-2), (
                        f"Expert {i} up_proj grad max diff: {(ref_g - test_g).abs().max().item()}"
                    )

    def test_routing_weight_gradient(self):
        """Gradient w.r.t. routing weights."""
        torch.manual_seed(42)
        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 8, 2

        experts = _make_experts(n_experts, d_model, hidden)
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16).requires_grad_(True)

        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=False,
        )
        out.sum().backward()

        assert weights.grad is not None, "Routing weight gradient should not be None"
        assert weights.grad.shape == weights.shape

    def test_stacked_parameters_preserve_gradients_and_checkpoint_keys(self):
        torch.manual_seed(73)
        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 8, 2
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_routed_experts = n_experts
                self.experts = _make_experts(n_experts, d_model, hidden)

        reference = Layer()
        stacked = Layer()
        stacked.load_state_dict(reference.state_dict())

        ref_out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            reference.experts,
            n_experts,
            ternary=False,
        )
        ref_out.sum().backward()
        ref_up = torch.stack(
            [expert.up_proj.weight.grad for expert in reference.experts]
        )
        ref_down = torch.stack(
            [expert.down_proj.weight.grad for expert in reference.experts]
        )

        installed = install_stacked_expert_parameters(stacked)
        assert len(installed) == 2
        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            stacked.experts,
            n_experts,
            ternary=False,
        )
        out.sum().backward()

        torch.testing.assert_close(out, ref_out)
        torch.testing.assert_close(
            stacked.experts._mesh_stacked_up_weight.grad.view_as(ref_up),
            ref_up,
        )
        torch.testing.assert_close(
            stacked.experts._mesh_stacked_down_weight.grad.view_as(ref_down),
            ref_down,
        )

        logical_state = stacked.state_dict()
        assert "experts._mesh_stacked_up_weight" not in logical_state
        assert "experts.0.up_proj.weight" in logical_state
        reloaded = Layer()
        install_stacked_expert_parameters(reloaded)
        reloaded.load_state_dict(logical_state)
        torch.testing.assert_close(
            reloaded.experts._mesh_stacked_up_weight,
            stacked.experts._mesh_stacked_up_weight,
        )


class TestGroupedBMMTernary:
    """Ternary STE correctness."""

    def test_ternary_matches_reference_forward_and_gradients(self):
        """Cached codes preserve ordinary per-expert ternary STE semantics."""
        torch.manual_seed(17)
        from mesh.model.ternary_expert import TernaryExpertMLP

        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 12, 2
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        experts_ref = nn.ModuleList(
            [TernaryExpertMLP(d_model, hidden).to(torch.bfloat16) for _ in range(n_experts)]
        )
        experts_test = nn.ModuleList(
            [TernaryExpertMLP(d_model, hidden).to(torch.bfloat16) for _ in range(n_experts)]
        )
        experts_test.load_state_dict(experts_ref.state_dict())

        x_ref = torch.randn(
            n_tokens, d_model, dtype=torch.bfloat16, requires_grad=True
        )
        x_test = x_ref.detach().clone().requires_grad_(True)
        ref = _reference_forward(x_ref, indices, weights, experts_ref)
        out = grouped_bmm_moe_forward(
            x_test,
            indices,
            weights,
            experts_test,
            n_experts,
            ternary=True,
        )
        assert torch.allclose(ref, out, rtol=2e-2, atol=2e-2)

        ref.float().square().mean().backward()
        out.float().square().mean().backward()
        assert torch.allclose(x_ref.grad, x_test.grad, rtol=0.1, atol=2e-2)
        for ref_expert, test_expert in zip(experts_ref, experts_test, strict=True):
            assert torch.allclose(
                ref_expert.up_proj.weight.grad,
                test_expert.up_proj.weight.grad,
                rtol=0.1,
                atol=2e-2,
            )
            assert torch.allclose(
                ref_expert.down_proj.weight.grad,
                test_expert.down_proj.weight.grad,
                rtol=0.1,
                atol=2e-2,
            )

    def test_ternary_cache_reuses_and_invalidates_on_weight_update(self):
        """Microbatches reuse codes, while an optimizer mutation rebuilds them."""
        torch.manual_seed(23)
        from mesh.model.ternary_expert import TernaryExpertMLP

        n_experts, d_model, hidden = 2, 16, 32
        experts = nn.ModuleList(
            [TernaryExpertMLP(d_model, hidden).to(torch.bfloat16) for _ in range(n_experts)]
        )
        x = torch.randn(8, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (8, 1))
        weights = torch.ones(8, 1, dtype=torch.bfloat16)

        grouped_bmm_moe_forward(
            x, indices, weights, experts, n_experts, ternary=True
        )
        first_cache = experts._mesh_grouped_ternary_cache
        grouped_bmm_moe_forward(
            x, indices, weights, experts, n_experts, ternary=True
        )
        second_cache = experts._mesh_grouped_ternary_cache
        assert first_cache[1][0] is second_cache[1][0]
        assert first_cache[1][6] is second_cache[1][6]
        assert second_cache[1][6].shape == second_cache[1][0].transpose(1, 2).shape
        assert second_cache[1][7].shape == second_cache[1][2].transpose(1, 2).shape

        with torch.no_grad():
            experts[0].up_proj.weight.add_(0.25)
        grouped_bmm_moe_forward(
            x, indices, weights, experts, n_experts, ternary=True
        )
        third_cache = experts._mesh_grouped_ternary_cache
        assert second_cache[1][0] is not third_cache[1][0]
        assert second_cache[1][6] is not third_cache[1][6]

    def test_ternary_forward(self):
        """Forward with ternary=True produces valid output."""
        torch.manual_seed(42)
        from mesh.model.ternary_expert import TernaryExpertMLP

        n_experts, d_model, hidden = 4, 32, 64
        n_tokens, top_k = 8, 2

        experts = nn.ModuleList([TernaryExpertMLP(d_model, hidden) for _ in range(n_experts)])
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.rand(n_tokens, top_k, dtype=torch.bfloat16)

        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=True,
        )
        assert out.shape == (n_tokens, d_model)
        assert not torch.isnan(out).any()

    def test_ternary_gradient_flows(self):
        """Gradients flow through ternary STE to shadow weights."""
        torch.manual_seed(42)
        from mesh.model.ternary_expert import TernaryExpertMLP

        n_experts, d_model, hidden = 2, 16, 32
        n_tokens, top_k = 4, 1

        experts = nn.ModuleList([TernaryExpertMLP(d_model, hidden) for _ in range(n_experts)])
        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.randint(0, n_experts, (n_tokens, top_k))
        weights = torch.ones(n_tokens, top_k, dtype=torch.bfloat16)

        out = grouped_bmm_moe_forward(
            x,
            indices,
            weights,
            experts,
            n_experts,
            ternary=True,
        )
        out.sum().backward()

        # Check that at least one expert has gradients on its shadow weights
        has_grad = False
        for e in experts:
            if e.up_proj.weight.grad is not None and e.up_proj.weight.grad.abs().max() > 0:
                has_grad = True
                break
        assert has_grad, "No gradients flowed through ternary STE"


class TestBuildBMMLayout:
    """Test _build_bmm_layout edge cases."""

    def test_empty_experts(self):
        """All tokens route to a single expert, other experts empty."""
        torch.manual_seed(42)
        n_tokens, d_model = 8, 32
        n_experts = 4

        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.zeros(n_tokens, 1, dtype=torch.long)  # All to expert 0
        weights = torch.ones(n_tokens, 1, dtype=torch.bfloat16)

        layout = _build_bmm_layout(x, indices, weights, n_experts)
        assert layout is not None
        _, active_ids, _, active_counts, _, _, _, _, _ = layout
        assert active_ids.shape[0] == 1  # Only expert 0 is active
        assert active_counts[0].item() == n_tokens

    def test_no_tokens(self):
        """Zero tokens returns None."""
        x = torch.randn(0, 32, dtype=torch.bfloat16)
        indices = torch.zeros(0, 1, dtype=torch.long)
        weights = torch.zeros(0, 1, dtype=torch.bfloat16)

        layout = _build_bmm_layout(x, indices, weights, 4)
        assert layout is None

    def test_alignment_padding(self):
        """Verify padding to m_align=16."""
        torch.manual_seed(42)
        n_tokens, d_model = 5, 32  # 5 tokens → padded to 16
        n_experts = 2

        x = torch.randn(n_tokens, d_model, dtype=torch.bfloat16)
        indices = torch.zeros(n_tokens, 1, dtype=torch.long)  # All to expert 0
        weights = torch.ones(n_tokens, 1, dtype=torch.bfloat16)

        layout = _build_bmm_layout(x, indices, weights, n_experts, m_align=16)
        assert layout is not None
        sorted_input, _, _, _, _, _, _, _, total_padded = layout
        assert total_padded == 16  # 5 → padded to 16
        assert sorted_input.shape[0] == 16

    def test_compact_layout_has_no_unowned_rows(self):
        """Native grouped kernels receive contiguous variable-length groups."""
        x = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
        indices = torch.tensor(
            [
                [2, 0],
                [1, 2],
                [0, 1],
                [2, 1],
                [0, 2],
                [1, 0],
            ],
            dtype=torch.long,
        )
        weights = torch.ones_like(indices, dtype=torch.float32)

        layout = _build_bmm_layout(x, indices, weights, 3, m_align=1)
        assert layout is not None
        (
            sorted_input,
            active_ids,
            offsets,
            counts,
            sorted_token_ids,
            _,
            _,
            sorted_expert_ids,
            total_rows,
        ) = layout

        assert active_ids.tolist() == [0, 1, 2]
        assert offsets.tolist() == [0, 4, 8]
        assert counts.tolist() == [4, 4, 4]
        assert total_rows == indices.numel()
        assert torch.equal(sorted_input, x.index_select(0, sorted_token_ids))
        assert sorted_expert_ids.tolist() == [0] * 4 + [1] * 4 + [2] * 4
