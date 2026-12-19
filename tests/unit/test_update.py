"""Tests for mesh.eggroll.update — fitness-weighted pseudo-gradients."""

import torch
import torch.nn as nn
import pytest

from mesh.eggroll.update import (
    compute_pseudo_gradient,
    compute_all_pseudo_gradients,
    inject_pseudo_gradients,
)
from mesh.eggroll.perturbation import ESParamSpec


class TestComputePseudoGradient:
    def test_shape(self):
        n_pairs, m, n, r = 4, 16, 8, 2
        A_pop = torch.randn(n_pairs, m, r)
        B_pop = torch.randn(n_pairs, n, r)
        fitness = torch.randn(n_pairs)
        grad = compute_pseudo_gradient(A_pop, B_pop, fitness, sigma=0.02)
        assert grad.shape == (m, n)

    def test_hand_computed(self):
        """Verify against hand-computed example.

        With 1 pair, G = (1/(1*sigma)) * f * A @ B.T
        """
        _m, _n, _r = 4, 3, 1
        A = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])  # (1, 4, 1)
        B = torch.tensor([[[5.0], [6.0], [7.0]]])  # (1, 3, 1)
        fitness = torch.tensor([2.0])  # (1,)
        sigma = 0.5

        grad = compute_pseudo_gradient(A, B, fitness, sigma)

        # Expected: (1/(2*1*0.5)) * 2.0 * [[1],[2],[3],[4]] @ [[5,6,7]]
        # = 2.0 * [[5,6,7],[10,12,14],[15,18,21],[20,24,28]]
        outer = torch.tensor(
            [
                [5, 6, 7],
                [10, 12, 14],
                [15, 18, 21],
                [20, 24, 28],
            ],
            dtype=torch.float32,
        )
        expected = 2.0 * outer
        assert torch.allclose(grad, expected, atol=1e-5)

    def test_zero_fitness(self):
        """Zero fitness → zero gradient."""
        A_pop = torch.randn(4, 16, 2)
        B_pop = torch.randn(4, 8, 2)
        fitness = torch.zeros(4)
        grad = compute_pseudo_gradient(A_pop, B_pop, fitness, 0.02)
        assert torch.allclose(grad, torch.zeros(16, 8), atol=1e-7)


class TestComputeAllPseudoGradients:
    def test_all_params(self):
        specs = [
            ESParamSpec(name="w1", shape=(16, 8), rank=2),
            ESParamSpec(name="w2", shape=(32, 16), rank=4),
        ]
        n_pairs = 4
        A_pops = {
            "w1": torch.randn(n_pairs, 16, 2),
            "w2": torch.randn(n_pairs, 32, 4),
        }
        B_pops = {
            "w1": torch.randn(n_pairs, 8, 2),
            "w2": torch.randn(n_pairs, 16, 4),
        }
        fitness = torch.randn(n_pairs)
        grads = compute_all_pseudo_gradients(specs, A_pops, B_pops, fitness, 0.02)
        assert grads["w1"].shape == (16, 8)
        assert grads["w2"].shape == (32, 16)


class TestInjectPseudoGradients:
    def test_sets_grad(self):
        model = nn.Linear(8, 16, bias=False)
        grad = torch.randn(16, 8)
        inject_pseudo_gradients(model, {"weight": grad})
        assert torch.equal(model.weight.grad, grad)

    def test_missing_param_raises(self):
        model = nn.Linear(8, 16, bias=False)
        with pytest.raises(KeyError, match="nonexistent"):
            inject_pseudo_gradients(model, {"nonexistent": torch.randn(1)})

    def test_overwrites_existing_grad(self):
        model = nn.Linear(8, 16, bias=False)
        model.weight.grad = torch.ones(16, 8)
        new_grad = torch.randn(16, 8)
        inject_pseudo_gradients(model, {"weight": new_grad})
        assert torch.equal(model.weight.grad, new_grad)
