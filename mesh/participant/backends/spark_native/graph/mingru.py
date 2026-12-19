"""minGRU layer — minimal gated recurrent unit with parallel training.

Based on "Were RNNs All We Needed?" (arXiv:2410.01201).
Gates depend only on input x_t (not hidden state), enabling parallel
training via associative scan in log-space. Pure PyTorch, no CUDA deps.

Drop-in replacement for Mamba-2 or Attention in the hybrid architecture.
Uses 'G' character in hybrid_override_pattern.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _heinsen_associative_scan_log(
    log_coeffs: torch.Tensor, log_values: torch.Tensor
) -> torch.Tensor:
    """Parallel associative scan in log-space (Heinsen, 2023).

    Computes h_t = coeff_t * h_{t-1} + value_t in O(n) work via cumsum + logcumsumexp.
    Forces FP32 for cumulative reductions (critical under bf16 autocast).
    """
    orig_dtype = log_coeffs.dtype
    log_coeffs = log_coeffs.float()
    log_values = log_values.float()
    a_star = log_coeffs.cumsum(dim=1)
    log_h0_plus_b_star = (log_values - a_star).logcumsumexp(dim=1)
    return (a_star + log_h0_plus_b_star).exp().to(orig_dtype)


def _g(x: torch.Tensor) -> torch.Tensor:
    """Activation enforcing positive values (for log-space scan)."""
    return torch.where(x >= 0, x + 0.5, x.sigmoid())


def _log_g(x: torch.Tensor) -> torch.Tensor:
    """Log of the activation function (numerically stable)."""
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


class MinGRU(nn.Module):
    """Minimal GRU: gates depend only on input, parallel via log-space scan.

    Args:
        dim: Input/output dimension.
        expansion_factor: Hidden dimension multiplier (default 2.0).
    """

    def __init__(self, dim: int, expansion_factor: float = 2.0) -> None:
        super().__init__()
        dim_inner = int(dim * expansion_factor)
        self.to_hidden_and_gate = nn.Linear(dim, dim_inner * 2, bias=False)
        self.to_out = nn.Linear(dim_inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with parallel scan (training mode).

        Args:
            x: (batch, seq_len, dim)
        Returns:
            (batch, seq_len, dim)
        """
        hidden, gate = self.to_hidden_and_gate(x).chunk(2, dim=-1)

        # Log-space coefficients for parallel scan
        log_coeffs = -F.softplus(gate)  # log(1 - sigmoid(gate))
        log_z = -F.softplus(-gate)  # log(sigmoid(gate))
        log_tilde_h = _log_g(hidden)
        log_values = log_z + log_tilde_h

        out = _heinsen_associative_scan_log(log_coeffs, log_values)
        return self.to_out(out)


class MinGRULayer(nn.Module):
    """Pre-norm minGRU layer matching the interface of Mamba2Layer/AttentionLayer.

    Args:
        d_model: Model dimension.
        expansion_factor: minGRU expansion (default 2.0).
    """

    def __init__(self, d_model: int, expansion_factor: float = 2.0, norm_eps: float = 1e-6) -> None:
        super().__init__()
        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.mingru = MinGRU(d_model, expansion_factor=expansion_factor)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Pre-norm residual: x + minGRU(norm(x))."""
        return x + self.mingru(self.norm(x))
