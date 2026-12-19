"""Tests for Mamba2Layer (requires mamba-ssm CUDA package).

These tests are skipped when mamba-ssm is not installed.
Run on a workstation (4090) for full coverage.
"""

import pytest
import torch

from mesh.model.mamba2 import MAMBA_AVAILABLE


@pytest.mark.skipif(not MAMBA_AVAILABLE, reason="mamba-ssm not installed")
class TestMamba2Layer:
    def test_output_shape(self):
        from mesh.model.mamba2 import Mamba2Layer

        layer = Mamba2Layer(d_model=256, d_state=64, expand=2, headdim=64)
        layer = layer.cuda()
        x = torch.randn(2, 32, 256, device="cuda")
        out = layer(x)
        assert out.shape == (2, 32, 256)

    def test_residual(self):
        from mesh.model.mamba2 import Mamba2Layer

        layer = Mamba2Layer(d_model=256)
        layer = layer.cuda()
        x = torch.randn(1, 16, 256, device="cuda")
        out = layer(x)
        assert not torch.allclose(out, x)

    def test_deterministic(self):
        from mesh.model.mamba2 import Mamba2Layer

        layer = Mamba2Layer(d_model=256)
        layer = layer.cuda()
        layer.eval()
        x = torch.randn(1, 16, 256, device="cuda")
        out1 = layer(x)
        out2 = layer(x)
        assert torch.allclose(out1, out2, atol=1e-5)


class TestMambaNotAvailable:
    def test_flag_export(self):
        # MAMBA_AVAILABLE should be a bool.
        assert isinstance(MAMBA_AVAILABLE, bool)

    @pytest.mark.skipif(MAMBA_AVAILABLE, reason="mamba-ssm is installed")
    def test_raises_without_mamba(self):
        from mesh.model.mamba2 import Mamba2Layer

        with pytest.raises(RuntimeError, match="mamba-ssm is not installed"):
            Mamba2Layer(d_model=256)
