"""Tests for SigmoidRouter."""

import math

import torch
from mesh.model.router import (
    SigmoidRouter,
    quantile_balancing_dual_update,
    semantic_quantile_balancing_dual_update,
)


class TestSigmoidRouter:
    def test_output_shapes(self):
        router = SigmoidRouter(d_model=64, n_experts=8, top_k=2)
        x = torch.randn(2, 10, 64)
        indices, weights, logits = router(x)
        assert indices.shape == (20, 2)
        assert weights.shape == (20, 2)
        assert logits.shape == (20, 8)

    def test_top_k_indices_valid(self):
        router = SigmoidRouter(d_model=32, n_experts=8, top_k=3)
        x = torch.randn(1, 5, 32)
        indices, _, _ = router(x)
        assert (indices >= 0).all()
        assert (indices < 8).all()

    def test_weights_positive(self):
        router = SigmoidRouter(d_model=32, n_experts=8, top_k=2)
        x = torch.randn(1, 5, 32)
        _, weights, _ = router(x)
        assert (weights > 0).all()

    def test_scaling_factor(self):
        router1 = SigmoidRouter(d_model=32, n_experts=4, top_k=2, scaling_factor=1.0)
        router2 = SigmoidRouter(d_model=32, n_experts=4, top_k=2, scaling_factor=2.0)
        # Copy weights so they match.
        router2.gate.weight.data = router1.gate.weight.data.clone()
        x = torch.randn(1, 5, 32)
        _, w1, _ = router1(x)
        _, w2, _ = router2(x)
        assert torch.allclose(w2, w1 * 2.0, atol=1e-5)

    def test_adjust_bias(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        initial_bias = router.expert_bias.data.clone()
        # Simulate uneven load.
        load = torch.tensor([0.5, 0.3, 0.1, 0.1])
        router.adjust_bias(load, lr=0.1)
        assert not torch.allclose(router.expert_bias.data, initial_bias)

    def test_detect_collapse(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        # Set two experts to zero load.
        router.expert_load_counts = torch.tensor([0.5, 0.5, 0.0, 0.0])
        # After one round, not yet flagged (need min_consecutive=3).
        collapsed = router.detect_collapse(threshold=0.05)
        assert not collapsed[2].item()
        assert not collapsed[3].item()
        # After three rounds, should be flagged.
        router.detect_collapse(threshold=0.05)
        collapsed = router.detect_collapse(threshold=0.05)
        assert collapsed[2].item() is True
        assert collapsed[3].item() is True

    def test_detect_collapse_resets(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        router.expert_load_counts = torch.tensor([0.5, 0.5, 0.0, 0.0])
        router.detect_collapse(threshold=0.05)
        router.detect_collapse(threshold=0.05)
        # Expert 2 recovers before hitting min_consecutive.
        router.expert_load_counts = torch.tensor([0.25, 0.25, 0.25, 0.0])
        collapsed = router.detect_collapse(threshold=0.05)
        assert not collapsed[2].item()  # Reset because it recovered

    def test_2d_input(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        x = torch.randn(10, 32)
        indices, weights, logits = router(x)
        assert indices.shape == (10, 2)

    def test_load_tracking_in_train_mode(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        router.train()
        x = torch.randn(1, 20, 32)
        router(x)
        assert router.expert_load_counts.sum() > 0
        torch.testing.assert_close(router.expert_gate_mass.sum(), torch.tensor(1.0))

    def test_load_tracking_can_be_disabled_without_changing_routing(self):
        router = SigmoidRouter(d_model=32, n_experts=4, top_k=2)
        router.train()
        x = torch.randn(1, 20, 32)
        router.set_load_recording(False)
        indices_disabled, weights_disabled, logits_disabled = router(x)
        assert router.expert_load_counts.sum() == 0
        assert router.expert_gate_mass.sum() == 0

        router.set_load_recording(True)
        indices_enabled, weights_enabled, logits_enabled = router(x)
        assert router.expert_load_counts.sum() > 0
        assert router.expert_gate_mass.sum() > 0
        assert torch.equal(indices_disabled, indices_enabled)
        assert torch.equal(weights_disabled, weights_enabled)
        assert torch.equal(logits_disabled, logits_enabled)

    def test_min_owned_route_repairs_only_zero_owned_tokens(self):
        router = SigmoidRouter(d_model=4, n_experts=4, top_k=2)
        with torch.no_grad():
            router.gate.weight.copy_(torch.eye(4))
        x = torch.tensor(
            [
                [4.0, 3.0, 2.0, 1.0],  # raw top-2 has no owned expert
                [4.0, 3.0, 2.0, 5.0],  # owned expert 3 is already selected
            ]
        )
        owned = torch.tensor([False, False, False, True])

        raw_indices, _, _ = router(x)
        indices, weights, logits = router(
            x,
            owned_expert_mask=owned,
            min_owned_selections=1,
        )

        assert torch.equal(raw_indices[0], torch.tensor([0, 1]))
        assert set(indices[0].tolist()) == {0, 3}
        assert torch.equal(indices[1], raw_indices[1])
        assert owned[indices].any(dim=1).all()

        selected_gates = torch.sigmoid(logits).gather(1, indices)
        expected_weights = selected_gates / selected_gates.sum(dim=1, keepdim=True)
        torch.testing.assert_close(weights, expected_weights)
        torch.testing.assert_close(
            router._last_min_owned_forced_fraction,
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            router._last_min_owned_oracle_overlap,
            torch.tensor(0.75),
        )
        assert float(router._last_min_owned_affinity_regret) > 0.0
        assert float(router._last_min_owned_selection_score_regret) > 0.0

    def test_min_owned_route_uses_quantile_selection_scores(self):
        router = SigmoidRouter(
            d_model=4,
            n_experts=4,
            top_k=2,
            load_balancing="quantile",
        )
        with torch.no_grad():
            router.gate.weight.copy_(torch.eye(4))
            router.qb_beta.copy_(torch.tensor([0.0, 0.0, 0.0, -10.0]))
        x = torch.tensor(
            [
                [4.0, 3.0, 2.0, -4.0],
                [3.5, 3.0, 2.5, -4.5],
            ]
        )
        owned = torch.tensor([False, False, False, True])

        indices, _, _ = router(
            x,
            owned_expert_mask=owned,
            min_owned_selections=1,
        )

        assert 3 in indices[0].tolist()
        assert owned[indices].any(dim=1).all()

    def test_min_owned_route_requires_mask(self):
        router = SigmoidRouter(d_model=4, n_experts=4, top_k=2)
        try:
            router(torch.randn(2, 4), min_owned_selections=1)
        except ValueError as exc:
            assert "owned_expert_mask" in str(exc)
        else:
            raise AssertionError("minimum owned routing accepted a missing mask")

    def test_factorized_router_uses_normalized_prelatent_feature(self):
        torch.manual_seed(7)
        router = SigmoidRouter(
            d_model=32,
            n_experts=12,
            top_k=4,
            router_type="factorized_linear",
            routing_dim=8,
        )
        x = torch.randn(10, 32)
        indices, weights, logits = router(x)
        scaled_indices, scaled_weights, scaled_logits = router(x * 3.0)
        assert logits.shape == (10, 12)
        assert indices.shape == (10, 4)
        torch.testing.assert_close(scaled_logits, logits, rtol=1e-5, atol=1e-5)
        assert torch.equal(scaled_indices, indices)
        torch.testing.assert_close(scaled_weights, weights, rtol=1e-5, atol=1e-5)

    def test_factorized_router_multiple_prototypes(self):
        router = SigmoidRouter(
            d_model=16,
            n_experts=8,
            top_k=3,
            router_type="factorized_linear",
            routing_dim=4,
            prototypes_per_expert=2,
            prototype_temperature=0.5,
        )
        indices, weights, logits = router(torch.randn(6, 16))
        assert indices.shape == (6, 3)
        assert weights.shape == (6, 3)
        assert logits.shape == (6, 8)

    def test_semantic_quota_fixes_lane_count_and_mass(self):
        router = SigmoidRouter(
            d_model=32,
            n_experts=96,
            top_k=24,
            router_type="factorized_linear",
            routing_dim=16,
            selection_mode="semantic_quota",
            semantic_lanes=8,
            semantic_aligned_rows=1,
            semantic_free_rows=2,
        )
        indices, weights, _ = router(torch.randn(13, 32))
        lanes = indices.remainder(8)
        aligned_rows = indices[:, :8].div(8, rounding_mode="floor")

        assert indices.shape == (13, 24)
        assert weights.shape == (13, 24)
        assert torch.equal(aligned_rows, aligned_rows[:, :1].expand_as(aligned_rows))
        for lane in range(8):
            lane_mask = lanes.eq(lane)
            assert torch.equal(
                lane_mask.sum(dim=1), torch.full((13,), 3, dtype=torch.long)
            )
            torch.testing.assert_close(
                (weights * lane_mask).sum(dim=1),
                torch.full((13,), 1.0 / 8.0),
                rtol=1e-6,
                atol=1e-6,
            )
        assert float(router._last_semantic_lane_count_max_error) == 0.0
        assert float(router._last_semantic_lane_mass_max_error) < 1e-6
        assert torch.isfinite(router._last_semantic_aligned_row_load_cv)
        assert torch.isfinite(router._last_semantic_free_row_load_cv_mean)
        assert torch.isfinite(router._last_semantic_free_row_load_cv_max)

    def test_semantic_quota_and_global_control_share_score_parameters(self):
        common = dict(
            d_model=24,
            n_experts=96,
            top_k=24,
            router_type="factorized_linear",
            routing_dim=12,
        )
        control = SigmoidRouter(**common)
        quota = SigmoidRouter(
            **common,
            selection_mode="semantic_quota",
            semantic_lanes=8,
            semantic_aligned_rows=1,
            semantic_free_rows=2,
        )
        quota.load_state_dict(control.state_dict())
        x = torch.randn(7, 24)
        _, _, control_logits = control(x)
        _, quota_weights, quota_logits = quota(x)

        torch.testing.assert_close(quota_logits, control_logits)
        (quota_weights * torch.randn_like(quota_weights)).sum().backward()
        assert quota.query_proj.weight.grad is not None
        assert quota.expert_keys.grad is not None
        assert torch.isfinite(quota.query_proj.weight.grad).all()
        assert torch.isfinite(quota.expert_keys.grad).all()

    def test_quantile_balancing_improves_heldout_load(self):
        generator = torch.Generator().manual_seed(17)
        offsets = torch.tensor([2.0, 1.4, 0.8, 0.2, -0.2, -0.8, -1.4, -2.0])
        fit = torch.randn(4096, 8, generator=generator) + offsets
        heldout = torch.randn(4096, 8, generator=generator) + offsets
        _, beta = quantile_balancing_dual_update(
            fit,
            2,
            torch.zeros(8),
        )
        raw = heldout.topk(2, dim=1).indices
        balanced = (heldout - beta).topk(2, dim=1).indices
        raw_counts = torch.bincount(raw.reshape(-1), minlength=8).float()
        balanced_counts = torch.bincount(balanced.reshape(-1), minlength=8).float()
        raw_cv = raw_counts.std(unbiased=False) / raw_counts.mean()
        balanced_cv = balanced_counts.std(unbiased=False) / balanced_counts.mean()
        assert balanced_cv < raw_cv * 0.25

    def test_quantile_balancing_supports_fractional_column_target(self):
        generator = torch.Generator().manual_seed(19)
        scores = torch.randn(13, 6, generator=generator)
        indices, beta = quantile_balancing_dual_update(
            scores,
            2,
            torch.zeros(6),
        )

        assert indices.shape == (13, 2)
        assert beta.shape == (6,)
        assert torch.isfinite(beta).all()

        top = scores.topk(3, dim=1)
        residual = scores - top.values[:, -1:]
        ordered = residual.sort(dim=0, descending=True).values
        position = 13 * 2 / 6
        lower = math.floor(position)
        upper = math.ceil(position)
        fraction = position - lower
        expected = ordered[lower].lerp(ordered[upper], fraction)
        torch.testing.assert_close(beta, expected)

    def test_quantile_balancing_integer_target_is_unchanged(self):
        generator = torch.Generator().manual_seed(29)
        scores = torch.randn(16, 8, generator=generator)
        _, beta = quantile_balancing_dual_update(
            scores,
            2,
            torch.zeros(8),
        )

        top = scores.topk(3, dim=1)
        residual = scores - top.values[:, -1:]
        legacy = residual.topk(16 * 2 // 8 + 1, dim=0).values[-1]
        torch.testing.assert_close(beta, legacy)

    def test_quantile_router_accumulates_successor_without_changing_weights(self):
        router = SigmoidRouter(
            d_model=4,
            n_experts=8,
            top_k=2,
            load_balancing="quantile",
        )
        router.train()
        indices, weights, logits = router(torch.randn(16, 4))
        assert indices.shape == (16, 2)
        assert weights.shape == (16, 2)
        assert logits.shape == (16, 8)
        assert int(router.qb_beta_count) == 1
        assert torch.isfinite(router.qb_beta_accum).all()
        selected = torch.sigmoid(logits).gather(1, indices)
        expected = selected / selected.sum(dim=1, keepdim=True)
        torch.testing.assert_close(weights, expected)

    def test_semantic_quantile_balancing_improves_hierarchical_load(self):
        generator = torch.Generator().manual_seed(23)
        row_offset = torch.linspace(2.0, -2.0, 12).view(1, 12, 1)
        lane_offset = torch.linspace(0.5, -0.5, 8).view(1, 1, 8)
        fit = (
            torch.randn(4097, 12, 8, generator=generator)
            + row_offset
            + lane_offset
        )
        heldout = (
            torch.randn(4097, 12, 8, generator=generator)
            + row_offset
            + lane_offset
        )
        zeros_aligned = torch.zeros(12)
        zeros_free = torch.zeros(12, 8)
        aligned_target = zeros_aligned
        free_target = zeros_free
        # Hierarchical exclusion couples the aligned and free duals. A few
        # coordinate updates are expected before both constrained marginals
        # settle; production applies the same update once per step.
        for _ in range(5):
            _, _, aligned_target, free_target = semantic_quantile_balancing_dual_update(
                fit,
                aligned_rows=1,
                free_rows=2,
                aligned_beta=aligned_target,
                free_beta=free_target,
            )

        def load_cv(aligned_beta, free_beta):
            aligned, free, _, _ = semantic_quantile_balancing_dual_update(
                heldout,
                aligned_rows=1,
                free_rows=2,
                aligned_beta=aligned_beta,
                free_beta=free_beta,
                update_beta=False,
            )
            aligned_count = torch.bincount(
                aligned.reshape(-1), minlength=12
            ).view(12, 1)
            free_count = torch.stack(
                [
                    torch.bincount(free[:, :, lane].reshape(-1), minlength=12)
                    for lane in range(8)
                ],
                dim=1,
            )
            expert_count = aligned_count + free_count
            return expert_count.float().std(unbiased=False) / expert_count.float().mean()

        raw_cv = load_cv(zeros_aligned, zeros_free)
        balanced_cv = load_cv(aligned_target, free_target)
        assert balanced_cv < raw_cv * 0.10

    def test_semantic_quantile_router_preserves_lane_invariants(self):
        router = SigmoidRouter(
            d_model=32,
            n_experts=96,
            top_k=24,
            router_type="factorized_linear",
            routing_dim=16,
            selection_mode="semantic_quota",
            semantic_lanes=8,
            semantic_aligned_rows=1,
            semantic_free_rows=2,
            load_balancing="quantile",
            quantile_ema=0.0,
        )
        router.train()
        indices, weights, _ = router(torch.randn(13, 32))
        assert router.qb_beta is not None
        assert router.qb_beta.shape == (108,)
        assert router.qb_beta_count is not None
        assert int(router.qb_beta_count) == 1
        assert router.qb_beta_accum is not None
        assert torch.isfinite(router.qb_beta_accum).all()

        lanes = indices.remainder(8)
        for lane in range(8):
            lane_mask = lanes.eq(lane)
            assert torch.equal(
                lane_mask.sum(dim=1), torch.full((13,), 3, dtype=torch.long)
            )
            torch.testing.assert_close(
                (weights * lane_mask).sum(dim=1),
                torch.full((13,), 1.0 / 8.0),
                rtol=1e-6,
                atol=1e-6,
            )

        updated = router.apply_quantile_balance_target(router.qb_beta_accum)
        aligned = updated[:12]
        free = updated[12:].view(12, 8)
        torch.testing.assert_close(aligned.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            free.mean(dim=0), torch.zeros(8), atol=1e-6, rtol=0
        )
