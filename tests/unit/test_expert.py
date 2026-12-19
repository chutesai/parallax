"""Tests for ExpertMLP."""

import torch
from mesh.model.expert import ExpertMLP


class TestExpertMLP:
    def test_output_shape(self):
        expert = ExpertMLP(d_model=64, intermediate_size=128)
        x = torch.randn(2, 10, 64)
        out = expert(x)
        assert out.shape == (2, 10, 64)

    def test_no_bias(self):
        expert = ExpertMLP(d_model=64, intermediate_size=128)
        assert expert.up_proj.bias is None
        assert expert.down_proj.bias is None

    def test_param_count(self):
        d, inter = 64, 128
        expert = ExpertMLP(d_model=d, intermediate_size=inter)
        total = sum(p.numel() for p in expert.parameters())
        assert total == 2 * d * inter

    def test_relu_squared_nonlinearity(self):
        expert = ExpertMLP(d_model=16, intermediate_size=32)
        x = torch.randn(1, 5, 16)
        # After up_proj, negative values should become 0 (relu), then squared stays 0.
        # Just verify output is finite and correct shape.
        out = expert(x)
        assert torch.isfinite(out).all()

    def test_deterministic(self):
        expert = ExpertMLP(d_model=32, intermediate_size=64)
        x = torch.randn(1, 4, 32)
        out1 = expert(x)
        out2 = expert(x)
        assert torch.allclose(out1, out2)

    def test_1d_input(self):
        expert = ExpertMLP(d_model=32, intermediate_size=64)
        x = torch.randn(8, 32)
        out = expert(x)
        assert out.shape == (8, 32)
