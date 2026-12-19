"""CPU stub for Mamba-2 layers used in integration testing.

Replaces Mamba-2 with a simple linear projection that preserves the
same input/output interface. This allows full-model shape and integration
tests to run on CPU without the mamba-ssm CUDA dependency.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Mamba2Stub(nn.Module):
    """Simple linear stand-in for Mamba-2 (CPU testing only).

    Same interface: (batch, seq_len, d_model) -> (batch, seq_len, d_model).

    Args:
        d_model: Model dimension.
    """

    def __init__(self, d_model: int, **kwargs) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Mamba2StubLayer(nn.Module):
    """Pre-norm residual wrapper around Mamba2Stub, matching Mamba2Layer interface.

    Args:
        d_model: Model dimension.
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
        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.mamba = Mamba2Stub(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mamba(self.norm(x))
