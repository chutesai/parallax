"""Mamba-2 layer wrapper with conditional import.

Requires the mamba-ssm package (CUDA only). When not available,
MAMBA_AVAILABLE is False and constructing a Mamba2Layer raises RuntimeError.
For CPU testing, use the stub via MeshModel(config, use_mamba_stub=True).
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from mamba_ssm.modules.mamba2 import Mamba2

    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False


class Mamba2Layer(nn.Module):
    """Pre-norm residual wrapper around Mamba-2.

    Args:
        d_model: Model dimension.
        d_state: SSM state dimension.
        expand: Expansion factor for inner dimension.
        headdim: Head dimension for Mamba-2.
        norm_eps: RMSNorm epsilon.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 64,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise RuntimeError(
                "mamba-ssm is not installed. Install it for GPU usage, "
                "or use MeshModel(config, use_mamba_stub=True) for CPU testing."
            )

        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.mamba = Mamba2(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        cu_seqlens: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        _needs_flatten = cu_seqlens is not None and B > 1
        h = self.norm(x)
        if _needs_flatten:
            h = h.reshape(1, B * S, D)
        h = self.mamba(h, cu_seqlens=cu_seqlens)
        if _needs_flatten:
            h = h.reshape(B, S, D)
        return x + h

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        """Forward pass with pre-norm and residual.

        Args:
            x: (batch, seq_len, d_model)
            cu_seqlens: Cumulative sequence lengths for packed batches.
                        Passed to Mamba2 to reset SSM state at document
                        boundaries.

        Returns:
            (batch, seq_len, d_model)
        """
        if getattr(self, "gradient_checkpointing", False) and self.training:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self._forward_impl, x, cu_seqlens, use_reentrant=False)
        return self._forward_impl(x, cu_seqlens)
