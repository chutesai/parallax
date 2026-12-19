"""Tests for mesh.eggroll.perturbation — rank-1 perturbation generation."""

import torch
import pytest

from mesh.eggroll.perturbation import (
    ESParamSpec,
    generate_factors,
    generate_perturbation,
    generate_population,
)
from mesh.eggroll.seed import make_generator


class TestGenerateFactors:
    def test_shapes(self):
        gen = make_generator(42)
        A, B = generate_factors(64, 32, 4, gen)
        assert A.shape == (64, 4)
        assert B.shape == (32, 4)

    def test_deterministic(self):
        A1, B1 = generate_factors(64, 32, 4, make_generator(42))
        A2, B2 = generate_factors(64, 32, 4, make_generator(42))
        assert torch.equal(A1, A2)
        assert torch.equal(B1, B2)

    def test_scaling(self):
        """Factors are scaled by 1/√r so outer product has O(1) entries."""
        gen = make_generator(42)
        rank = 16
        A, B = generate_factors(256, 128, rank, gen)
        # A @ B.T should have entries with std ≈ 1.0
        product = A @ B.T
        # Loose bound: std should be in [0.1, 10]
        assert 0.1 < product.std().item() < 10.0


class TestGeneratePerturbation:
    def test_antithetic_pairing(self):
        """Even and odd member_ids share factors but have opposite signs."""
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        p_even = generate_perturbation(spec, 42, 0, 0, 0)
        p_odd = generate_perturbation(spec, 42, 0, 0, 1)
        assert torch.equal(p_even.A, p_odd.A)
        assert torch.equal(p_even.B, p_odd.B)
        assert p_even.sign == 1.0
        assert p_odd.sign == -1.0

    def test_different_pairs_differ(self):
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        p0 = generate_perturbation(spec, 42, 0, 0, 0)
        p2 = generate_perturbation(spec, 42, 0, 0, 2)
        assert not torch.equal(p0.A, p2.A)

    def test_shape(self):
        spec = ESParamSpec(name="w", shape=(128, 64), rank=8)
        p = generate_perturbation(spec, 42, 0, 0, 0)
        assert p.A.shape == (128, 8)
        assert p.B.shape == (64, 8)


class TestGeneratePopulation:
    def test_shapes(self):
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        A_pop, B_pop, signs = generate_population(spec, 42, 0, 0, 8)
        assert A_pop.shape == (8, 64, 4)
        assert B_pop.shape == (8, 32, 4)
        assert signs.shape == (8,)

    def test_antithetic_signs(self):
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        _, _, signs = generate_population(spec, 42, 0, 0, 8)
        expected = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        assert torch.equal(signs, expected)

    def test_paired_factors_identical(self):
        """Antithetic pairs share the same A, B factors."""
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        A_pop, B_pop, _ = generate_population(spec, 42, 0, 0, 8)
        for pair_idx in range(4):
            assert torch.equal(A_pop[2 * pair_idx], A_pop[2 * pair_idx + 1])
            assert torch.equal(B_pop[2 * pair_idx], B_pop[2 * pair_idx + 1])

    def test_odd_population_raises(self):
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        with pytest.raises(ValueError, match="even"):
            generate_population(spec, 42, 0, 0, 7)

    def test_consistency_with_single(self):
        """Population generation matches individual generate_perturbation."""
        spec = ESParamSpec(name="w", shape=(64, 32), rank=4)
        A_pop, B_pop, signs = generate_population(spec, 42, 0, 0, 4)
        for member_id in range(4):
            p = generate_perturbation(spec, 42, 0, 0, member_id)
            assert torch.equal(A_pop[member_id], p.A)
            assert torch.equal(B_pop[member_id], p.B)
            assert signs[member_id].item() == p.sign
