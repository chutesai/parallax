"""Tests for mesh.eggroll.evaluate — stateless population evaluation."""

import torch
import torch.nn as nn
import pytest

from mesh.eggroll.evaluate import (
    factorized_linear_correction,
    evaluate_member,
    evaluate_population,
    PersistentHookEvaluator,
    premove_perturbations,
    premove_gradient_factors,
)
from mesh.eggroll.perturbation import ESParamSpec, Perturbation, generate_perturbation


class SimpleLinearModel(nn.Module):
    """A trivial model for testing: single linear layer."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TwoLayerModel(nn.Module):
    """Two linear layers for testing multi-param perturbation."""

    def __init__(self, d: int):
        super().__init__()
        self.layer1 = nn.Linear(d, d, bias=False)
        self.layer2 = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.layer1(x))


class TestFactorizedLinearCorrection:
    def test_matches_explicit(self):
        """Factorized correction matches explicitly materializing the perturbation."""
        m, n, r = 16, 8, 2
        x = torch.randn(4, n)
        A = torch.randn(m, r) * r**-0.5
        B = torch.randn(n, r) * r**-0.5
        sigma = 0.02
        sign = 1.0

        # Factorized
        correction = factorized_linear_correction(x, A, B, sign, sigma)

        # Explicit: delta_W = sigma * sign * A @ B.T, correction = x @ delta_W.T
        delta_W = sigma * sign * (A @ B.T)
        expected = x @ delta_W.T

        assert torch.allclose(correction, expected, atol=1e-6)

    def test_antithetic_negation(self):
        """Opposite signs produce opposite corrections."""
        x = torch.randn(4, 8)
        A = torch.randn(16, 2)
        B = torch.randn(8, 2)
        c_pos = factorized_linear_correction(x, A, B, 1.0, 0.02)
        c_neg = factorized_linear_correction(x, A, B, -1.0, 0.02)
        assert torch.allclose(c_pos, -c_neg, atol=1e-7)


class TestEvaluateMember:
    def test_base_weights_unchanged(self):
        """Evaluating a member must not modify the base model's parameters."""
        model = SimpleLinearModel(8, 16)
        original_weight = model.linear.weight.data.clone()

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        pert = generate_perturbation(spec, 42, 0, 0, 0)
        perts = {"linear.weight": pert}

        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).sum()

        evaluate_member(model, perts, 0.02, loss_fn)
        assert torch.equal(model.linear.weight.data, original_weight)

    def test_perturbed_output_differs(self):
        """Perturbed evaluation should produce a different loss than base."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).sum()

        # Base loss
        with torch.no_grad():
            base_loss = loss_fn(model)

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        pert = generate_perturbation(spec, 42, 0, 0, 0)
        perturbed_loss = evaluate_member(model, {"linear.weight": pert}, 0.5, loss_fn)

        # With sigma=0.5, the perturbation should be large enough to differ
        assert not torch.isclose(base_loss, perturbed_loss, atol=1e-6)

    def test_matches_explicit_perturbation(self):
        """Factorized evaluation matches explicitly perturbing the weight matrix."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)
        sigma = 0.1

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        pert = generate_perturbation(spec, 42, 0, 0, 0)

        # Factorized evaluation (via hooks)
        def loss_fn(m):
            return m(x).pow(2).sum()

        factorized_loss = evaluate_member(model, {"linear.weight": pert}, sigma, loss_fn)

        # Explicit: modify weight, evaluate, restore
        original_weight = model.linear.weight.data.clone()
        delta = sigma * pert.sign * (pert.A @ pert.B.T)
        model.linear.weight.data.add_(delta)
        with torch.no_grad():
            explicit_loss = loss_fn(model)
        model.linear.weight.data.copy_(original_weight)

        assert torch.allclose(factorized_loss, explicit_loss, atol=1e-5)


class TestEvaluatePopulation:
    def test_returns_correct_shape(self):
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).sum()

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        pop_size = 8
        all_perts = []
        for mid in range(pop_size):
            p = generate_perturbation(spec, 42, 0, 0, mid)
            all_perts.append({"linear.weight": p})

        losses = evaluate_population(model, all_perts, 0.02, loss_fn)
        assert losses.shape == (pop_size,)

    def test_base_weights_unchanged_after_population(self):
        """Evaluating entire population must not corrupt base weights."""
        model = TwoLayerModel(8)
        original_w1 = model.layer1.weight.data.clone()
        original_w2 = model.layer2.weight.data.clone()

        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        spec1 = ESParamSpec(name="layer1.weight", shape=(8, 8), rank=2)
        spec2 = ESParamSpec(name="layer2.weight", shape=(8, 8), rank=2)

        all_perts = []
        for mid in range(4):
            p1 = generate_perturbation(spec1, 42, 0, 0, mid)
            p2 = generate_perturbation(spec2, 42, 0, 1, mid)
            all_perts.append({"layer1.weight": p1, "layer2.weight": p2})

        evaluate_population(model, all_perts, 0.02, loss_fn)

        assert torch.equal(model.layer1.weight.data, original_w1)
        assert torch.equal(model.layer2.weight.data, original_w2)

    def test_antithetic_pairs_differ(self):
        """Antithetic partners should produce different losses."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        all_perts = []
        for mid in range(2):  # One pair
            p = generate_perturbation(spec, 42, 0, 0, mid)
            all_perts.append({"linear.weight": p})

        losses = evaluate_population(model, all_perts, 0.5, loss_fn)
        # With large sigma, the pair should produce different losses
        assert losses[0] != losses[1]


class TestPersistentHookEvaluator:
    def test_matches_sequential_evaluate(self):
        """PersistentHookEvaluator produces identical results to evaluate_population."""
        model = TwoLayerModel(8)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        spec1 = ESParamSpec(name="layer1.weight", shape=(8, 8), rank=2)
        spec2 = ESParamSpec(name="layer2.weight", shape=(8, 8), rank=2)
        sigma_map = {"layer1.weight": 0.1, "layer2.weight": 0.1}

        all_perts = []
        for mid in range(4):
            p1 = generate_perturbation(spec1, 42, 0, 0, mid)
            p2 = generate_perturbation(spec2, 42, 0, 1, mid)
            all_perts.append({"layer1.weight": p1, "layer2.weight": p2})

        # Sequential reference
        ref_losses = evaluate_population(model, all_perts, sigma_map, loss_fn)

        # Persistent hook evaluator
        evaluator = PersistentHookEvaluator(
            model,
            ["layer1.weight", "layer2.weight"],
            sigma_map,
        )
        try:
            pers_losses = evaluator.evaluate_population(all_perts, loss_fn)
        finally:
            evaluator.cleanup()

        assert torch.allclose(ref_losses, pers_losses, atol=1e-5)

    def test_base_weights_unchanged(self):
        """Persistent hooks must not modify base weights."""
        model = SimpleLinearModel(8, 16)
        original_weight = model.linear.weight.data.clone()
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).sum()

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        sigma_map = {"linear.weight": 0.5}
        all_perts = []
        for mid in range(4):
            p = generate_perturbation(spec, 42, 0, 0, mid)
            all_perts.append({"linear.weight": p})

        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)
        try:
            evaluator.evaluate_population(all_perts, loss_fn)
        finally:
            evaluator.cleanup()

        assert torch.equal(model.linear.weight.data, original_weight)

    def test_cleanup_removes_hooks(self):
        """After cleanup, model should behave as if no hooks exist."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).sum()

        sigma_map = {"linear.weight": 0.1}
        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)
        evaluator.cleanup()

        # After cleanup, forward pass should be unperturbed
        with torch.no_grad():
            base_loss = loss_fn(model)

        # Re-running should give same result (no stale hooks)
        with torch.no_grad():
            loss2 = loss_fn(model)

        assert torch.equal(base_loss, loss2)

    def test_no_hooks_active_between_members(self):
        """Between evaluate calls, hooks should produce no correction (empty _current_perts)."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)
        sigma_map = {"linear.weight": 0.5}

        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)
        try:
            # After init, hooks exist but _current_perts is empty → no correction
            with torch.no_grad():
                hooked_loss = model(x).sum()
            # Compare to base (should be identical since no perturbation active)
            evaluator.cleanup()
            with torch.no_grad():
                base_loss = model(x).sum()
            assert torch.equal(hooked_loss, base_loss)
        finally:
            evaluator.cleanup()

    def test_exception_clears_state(self):
        """If loss_fn raises, perturbation state should be cleared."""
        model = SimpleLinearModel(8, 16)
        sigma_map = {"linear.weight": 0.1}
        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        pert = generate_perturbation(spec, 42, 0, 0, 0)

        def bad_loss_fn(m):
            raise ValueError("test error")

        with pytest.raises(ValueError, match="test error"):
            evaluator.evaluate_member({"linear.weight": pert}, bad_loss_fn)

        # State should be cleared even after exception
        assert evaluator._current_perts == {}
        evaluator.cleanup()


class TestPersistentHookEvaluatorSigmaUpdate:
    def test_update_sigma_changes_behavior(self):
        """Updating sigma should change the perturbation magnitude."""
        model = SimpleLinearModel(8, 16)
        x = torch.randn(4, 8)

        def loss_fn(m):
            return m(x).pow(2).sum()

        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        sigma_map_small = {"linear.weight": 0.01}
        sigma_map_large = {"linear.weight": 10.0}

        pert = generate_perturbation(spec, 42, 0, 0, 0)
        perts = {"linear.weight": pert}

        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map_small)
        try:
            loss_small = evaluator.evaluate_member(perts, loss_fn)

            # Update sigma to much larger value.
            evaluator.update_sigma(sigma_map_large)

            loss_large = evaluator.evaluate_member(perts, loss_fn)

            # Larger sigma should produce a meaningfully different loss.
            assert not torch.isclose(loss_small, loss_large, atol=1e-3)
        finally:
            evaluator.cleanup()

    def test_update_sigma_does_not_rebuild_hooks(self):
        """update_sigma should not add new hooks — just update the mutable dict."""
        model = SimpleLinearModel(8, 16)
        sigma_map = {"linear.weight": 0.1}
        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)

        n_hooks_before = len(evaluator._handles)

        evaluator.update_sigma({"linear.weight": 0.5})

        n_hooks_after = len(evaluator._handles)
        assert n_hooks_before == n_hooks_after
        assert evaluator._sigma_map["linear.weight"] == 0.5
        evaluator.cleanup()

    def test_sigma_map_property_returns_copy(self):
        """sigma_map property should return a copy, not the internal dict."""
        model = SimpleLinearModel(8, 16)
        sigma_map = {"linear.weight": 0.1}
        evaluator = PersistentHookEvaluator(model, ["linear.weight"], sigma_map)

        returned = evaluator.sigma_map
        returned["linear.weight"] = 999.0

        # Internal state should not be affected.
        assert evaluator._sigma_map["linear.weight"] == 0.1
        evaluator.cleanup()


class TestPremovePerturbations:
    def test_preserves_values(self):
        """Pre-moved perturbations should have the same values."""
        spec = ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        all_perts = []
        for mid in range(4):
            p = generate_perturbation(spec, 42, 0, 0, mid)
            all_perts.append({"linear.weight": p})

        # Move to CPU (since tests run on CPU)
        moved = premove_perturbations(all_perts, torch.device("cpu"))

        for orig, mov in zip(all_perts, moved):
            p_orig = orig["linear.weight"]
            p_mov = mov["linear.weight"]
            assert torch.allclose(p_orig.A, p_mov.A)
            assert torch.allclose(p_orig.B, p_mov.B)
            assert p_orig.sign == p_mov.sign

    def test_empty_input(self):
        """Empty input returns empty output."""
        result = premove_perturbations([], torch.device("cpu"))
        assert result == []

    def test_antithetic_shares_tensors(self):
        """Antithetic pairs with shared data_ptrs should deduplicate moves."""
        ESParamSpec(name="linear.weight", shape=(16, 8), rank=2)
        # Create a pair that shares the same A/B tensors
        A = torch.randn(16, 2)
        B = torch.randn(8, 2)
        p_pos = Perturbation(A=A, B=B, sign=1.0)
        p_neg = Perturbation(A=A, B=B, sign=-1.0)
        all_perts = [{"linear.weight": p_pos}, {"linear.weight": p_neg}]

        moved = premove_perturbations(all_perts, torch.device("cpu"))

        # Both should have the same underlying tensor (deduped by data_ptr)
        assert moved[0]["linear.weight"].A.data_ptr() == moved[1]["linear.weight"].A.data_ptr()
        assert moved[0]["linear.weight"].B.data_ptr() == moved[1]["linear.weight"].B.data_ptr()


class TestPremoveGradientFactors:
    def test_preserves_values(self):
        """Pre-moved gradient factors should have the same values."""
        A_pops = {"p1": torch.randn(4, 16, 2), "p2": torch.randn(4, 8, 2)}
        B_pops = {"p1": torch.randn(4, 8, 2), "p2": torch.randn(4, 4, 2)}

        A_moved, B_moved = premove_gradient_factors(A_pops, B_pops, torch.device("cpu"))

        for name in A_pops:
            assert torch.allclose(A_pops[name], A_moved[name])
            assert torch.allclose(B_pops[name], B_moved[name])
