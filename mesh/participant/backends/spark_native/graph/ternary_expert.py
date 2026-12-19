"""Ternary expert MLP with {-1, 0, 1} weights via STE.

Based on BitNet b1.58 (arXiv:2402.17764). Maintains full-precision shadow
weights for gradient computation; quantizes to ternary in forward pass via
straight-through estimator (STE). Compatible with Mesh's Taylor proxy
and top-k + EF compression pipeline.

Key design choices:
- Absmean weight quantization: scale = 1/mean(|W|), then round+clamp to {-1,0,1}
- STE: gradients pass through quantization unchanged
- Router stays full-precision (routing needs fine-grained scores)
- Shared experts stay full-precision (MoTE paper validates this)
- Only routed experts get ternary quantization
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# MESH_TERNARY_NATIVE: '' (off, default) | 'fp8' | 'fp8acc16' | 'mxfp4'
# Ternary weights are exact in e4m3/e2m1, so the native path only quantizes
# activations; forward runs on SM120 fp8/fp4 tensor cores, backward stays the
# bf16 STE math (shadow-weight training unchanged).
_NATIVE_MODE = os.environ.get("MESH_TERNARY_NATIVE", "").strip().lower()


class TernaryLinear(nn.Linear):
    """Linear layer with ternary {-1, 0, 1} weights via STE.

    Shadow weights (self.weight) are full-precision and updated by optimizer.
    Forward pass quantizes to ternary using absmean scaling + STE.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)

    @staticmethod
    def _ternary_quantize(w: torch.Tensor) -> torch.Tensor:
        """Quantize weights to {-1, 0, 1} * scale via STE.

        Uses absmean scaling: alpha = mean(|W|).
        Quantized: round(W / alpha) clamped to {-1, 0, 1}, then * alpha.
        STE: w + (quantized - w).detach() → forward uses quantized, backward uses w.
        """
        alpha = w.abs().mean().clamp(min=1e-5)
        w_scaled = w / alpha
        w_quant = w_scaled.round().clamp(-1, 1) * alpha
        return w + (w_quant - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _NATIVE_MODE:
            try:
                from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
                    native_ternary_supported,
                    ternary_linear_forward,
                )

                if native_ternary_supported(x, self.weight):
                    fmt = {
                        "mxfp4": "mxfp4",
                        "nvfp4": "nvfp4",
                        "fp8cublas": "fp8_cublas",
                        "fp8_cublas": "fp8_cublas",
                    }.get(_NATIVE_MODE, "fp8")
                    acc16 = _NATIVE_MODE == "fp8acc16"
                    return ternary_linear_forward(x, self.weight, fmt=fmt, acc16=acc16)
            except ImportError:
                pass
        w_q = self._ternary_quantize(self.weight)
        return F.linear(x, w_q)


class TernaryExpertMLP(nn.Module):
    """Two-matrix MLP expert with ternary weights and relu² activation.

    Drop-in replacement for ExpertMLP. Same interface, same activation,
    but weights quantized to {-1, 0, 1} in forward pass.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = TernaryLinear(d_model, intermediate_size)
        self.down_proj = TernaryLinear(intermediate_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        h = torch.relu(h) ** 2
        return self.down_proj(h)


class TernarySwiGLUExpertMLP(nn.Module):
    """Three-matrix MLP expert with ternary weights and SwiGLU activation.

    Drop-in replacement for SwiGLUExpertMLP with ternary quantization.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = TernaryLinear(d_model, intermediate_size)
        self.up_proj = TernaryLinear(d_model, intermediate_size)
        self.down_proj = TernaryLinear(intermediate_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
