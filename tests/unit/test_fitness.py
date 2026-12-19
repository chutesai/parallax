"""Tests for mesh.eggroll.fitness — fitness normalization."""

import torch
import pytest

from mesh.eggroll.fitness import (
    z_score_normalize,
    rank_based_shaping,
    antithetic_fitness,
)


class TestZScoreNormalize:
    def test_zero_mean(self):
        fitness = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        normalized = z_score_normalize(fitness)
        assert abs(normalized.mean().item()) < 1e-6

    def test_unit_variance(self):
        fitness = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        normalized = z_score_normalize(fitness)
        assert abs(normalized.std().item() - 1.0) < 0.1

    def test_constant_fitness(self):
        """All-same fitness should produce zeros (not NaN)."""
        fitness = torch.tensor([5.0, 5.0, 5.0, 5.0])
        normalized = z_score_normalize(fitness)
        assert not torch.any(torch.isnan(normalized))
        assert torch.allclose(normalized, torch.zeros_like(normalized), atol=1e-5)


class TestRankBasedShaping:
    def test_sums_to_zero(self):
        fitness = torch.tensor([10.0, 5.0, 1.0, 3.0, 7.0, 2.0])
        shaped = rank_based_shaping(fitness)
        assert abs(shaped.sum().item()) < 1e-6

    def test_best_gets_highest_utility(self):
        """Highest fitness (best) should get the highest utility."""
        fitness = torch.tensor([10.0, 1.0, 5.0, 3.0])
        shaped = rank_based_shaping(fitness)
        # Index 0 has the highest fitness (10.0), should have highest utility
        assert shaped[0] == shaped.max()

    def test_monotonic_ordering(self):
        """Higher fitness → higher utility (or equal for clamped tail)."""
        fitness = torch.tensor([1.0, 2.0, 3.0, 4.0])
        shaped = rank_based_shaping(fitness)
        # shaped should be non-decreasing (worst→best)
        for i in range(len(shaped) - 1):
            assert shaped[i] <= shaped[i + 1]
        # Best member (highest fitness=4.0, index 3) should have strictly highest utility
        assert shaped[3] > shaped[0]

    def test_tied_fitness_returns_zeros(self):
        """All-tied fitness should produce zero utilities (no spurious signal)."""
        fitness = torch.tensor([3.0, 3.0, 3.0, 3.0])
        shaped = rank_based_shaping(fitness)
        assert torch.allclose(shaped, torch.zeros(4))

    def test_invariant_to_scaling(self):
        """Rank-based shaping only depends on order, not magnitude."""
        f1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        f2 = torch.tensor([100.0, 200.0, 300.0, 400.0])
        s1 = rank_based_shaping(f1)
        s2 = rank_based_shaping(f2)
        assert torch.allclose(s1, s2, atol=1e-6)


class TestAntitheticFitness:
    def test_basic(self):
        fitness = torch.tensor([1.0, 3.0, 2.0, 4.0])
        result = antithetic_fitness(fitness)
        expected = torch.tensor([1.0 - 3.0, 2.0 - 4.0])
        assert torch.allclose(result, expected)

    def test_shape(self):
        fitness = torch.randn(8)
        result = antithetic_fitness(fitness)
        assert result.shape == (4,)

    def test_odd_raises(self):
        with pytest.raises(ValueError, match="even"):
            antithetic_fitness(torch.randn(7))

    def test_symmetric_cancellation(self):
        """If pos and neg members get same fitness, difference is zero."""
        fitness = torch.tensor([5.0, 5.0, 3.0, 3.0])
        result = antithetic_fitness(fitness)
        assert torch.allclose(result, torch.zeros(2))
