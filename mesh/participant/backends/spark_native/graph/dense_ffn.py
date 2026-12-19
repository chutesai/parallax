"""Dense feed-forward transformer block."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SquaredRelu(torch.autograd.Function):
    """Memory-lean exact squared-ReLU.

    ``torch.relu(x) ** 2`` materializes an extra activation-sized temporary.
    This function keeps the same forward value and derivative while reusing the
    linear output storage in forward.  It saves the returned output, from which
    the derivative ``2 * relu(x)`` is recovered as ``2 * sqrt(y)``.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = x.clamp_min_(0)
        y.square_()
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        grad = 2.0 * torch.sqrt(y.float())
        return grad_output * grad.to(dtype=grad_output.dtype)


class DenseFFNLayer(nn.Module):
    """Pre-norm residual dense FFN.

    Uses the same two-matrix squared-ReLU MLP as the default expert FFN, or a
    three-matrix SwiGLU variant when requested. Biases are disabled so the
    projection linears can be swapped for low-precision kernels.
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        activation: str = "relu2",
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        if activation not in {"relu2", "swiglu"}:
            raise ValueError(f"unsupported dense FFN activation: {activation}")
        self.activation = activation
        self.norm = RMSNorm(d_model, eps=norm_eps)
        if activation == "swiglu":
            self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        if self.activation == "swiglu":
            h = F.silu(self.gate_proj(h)) * self.up_proj(h)
        else:
            h = _SquaredRelu.apply(self.up_proj(h))
        return residual + self.down_proj(h)
