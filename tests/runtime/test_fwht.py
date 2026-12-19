"""Tests for Fast Walsh-Hadamard Transform."""

import pytest
import torch

from mesh.runtime.compression.fwht import fwht, fwht_rotation, fwht_unrotation


class TestFWHT:
    """Core FWHT correctness tests."""

    def test_self_inverse(self):
        """fwht(fwht(x)) = d * x"""
        d = 64
        x = torch.randn(8, d)
        y = fwht(fwht(x))
        torch.testing.assert_close(y, d * x, atol=1e-4, rtol=1e-4)

    def test_power_of_2_required(self):
        """Non-power-of-2 dimensions should raise."""
        x = torch.randn(4, 7)
        with pytest.raises(ValueError, match="power-of-2"):
            fwht(x)

    def test_single_element(self):
        """d=1 is a valid power of 2."""
        x = torch.tensor([[3.0], [5.0]])
        y = fwht(x)
        torch.testing.assert_close(y, x)

    def test_known_values_d2(self):
        """For d=2, H = [[1,1],[1,-1]], so fwht([a,b]) = [a+b, a-b]."""
        x = torch.tensor([[3.0, 5.0]])
        y = fwht(x)
        expected = torch.tensor([[8.0, -2.0]])
        torch.testing.assert_close(y, expected)

    def test_batch_dimensions(self):
        """FWHT works with arbitrary batch dimensions."""
        x = torch.randn(2, 3, 32)
        y = fwht(fwht(x))
        torch.testing.assert_close(y, 32 * x, atol=1e-4, rtol=1e-4)


class TestFWHTRotation:
    """FWHT-based rotation for HQ4 compression."""

    def test_round_trip(self):
        """rotate → unrotate recovers original."""
        d = 128
        x = torch.randn(16, d)
        rotated = fwht_rotation(x, seed=42)
        recovered = fwht_unrotation(rotated, seed=42)
        cos_sim = torch.nn.functional.cosine_similarity(x, recovered, dim=-1)
        assert cos_sim.min() > 0.9999, f"Min cosine sim: {cos_sim.min()}"

    def test_deterministic_seed(self):
        """Same seed produces same rotation."""
        x = torch.randn(8, 64)
        r1 = fwht_rotation(x, seed=123)
        r2 = fwht_rotation(x, seed=123)
        torch.testing.assert_close(r1, r2)

    def test_different_seeds(self):
        """Different seeds produce different rotations."""
        x = torch.randn(8, 64)
        r1 = fwht_rotation(x, seed=1)
        r2 = fwht_rotation(x, seed=2)
        assert not torch.allclose(r1, r2)

    def test_preserves_norms(self):
        """Orthogonal rotation preserves vector norms."""
        x = torch.randn(16, 128)
        rotated = fwht_rotation(x, seed=42)
        norms_orig = x.norm(dim=-1)
        norms_rot = rotated.norm(dim=-1)
        torch.testing.assert_close(norms_orig, norms_rot, atol=1e-4, rtol=1e-4)

    def test_power_of_2_dimension(self):
        """Works with exact power-of-2 dimensions."""
        for d in [32, 64, 128, 256, 512]:
            x = torch.randn(4, d)
            rotated = fwht_rotation(x, seed=42)
            recovered = fwht_unrotation(rotated, seed=42)
            cos_sim = torch.nn.functional.cosine_similarity(x, recovered, dim=-1)
            assert cos_sim.min() > 0.999, f"d={d}: min cosine sim: {cos_sim.min()}"
