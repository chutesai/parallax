"""CPU stub for Mamba-3 layers used in syncer RDA reference and testing.

Registers identical parameter names and shapes as the real Mamba3 module
from mamba_ssm. This is critical: the syncer builds the model with stubs
(no CUDA/mamba_ssm required) but must produce the same named_parameters()
as composers running with real Mamba3, so RDA phase-2 param count validation
passes.

Parameter layout derived from mamba_ssm.Mamba3:
  dt_bias:          (nheads,)
  B_bias:           (nheads, mimo_rank, d_state)
  C_bias:           (nheads, mimo_rank, d_state)
  mimo_x:           (nheads, mimo_rank, headdim)     -- only if is_mimo
  mimo_z:           (nheads, mimo_rank, headdim)     -- only if is_mimo
  mimo_o:           (nheads, mimo_rank, headdim)     -- only if is_mimo
  D:                (nheads,)
  in_proj.weight:   (d_in_proj, d_model)
  B_norm.weight:    (d_state,)
  C_norm.weight:    (d_state,)
  out_proj.weight:  (d_model, d_inner)

d_in_proj formula (from mamba_ssm.Mamba3.__init__):
  ngroups = 1  (default)
  num_rope_angles = int(d_state * rope_fraction) // 2
  d_in_proj = 2*d_inner + 2*d_state*ngroups*mimo_rank + 3*nheads + num_rope_angles
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _StubRMSNorm(nn.Module):
    """Minimal RMSNorm stub matching mamba_ssm's RMSNormGated param layout (weight only)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Mamba3Stub(nn.Module):
    """Shape-matching stand-in for Mamba3 (CPU only, no mamba_ssm required).

    Registers the same parameters with the same shapes as the real Mamba3.
    Forward is a simple linear projection (not a real SSM).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 128,
        is_mimo: bool = False,
        mimo_rank: int = 4,
        rope_fraction: float = 0.5,
        chunk_size: int = 16,
        **kwargs,
    ) -> None:
        super().__init__()

        d_inner = d_model * expand
        nheads = d_inner // headdim
        ngroups = 1  # mamba_ssm default
        mimo_r = mimo_rank if is_mimo else 1
        num_rope_angles = int(d_state * rope_fraction) // 2

        # Match real Mamba3 param layout exactly
        self.dt_bias = nn.Parameter(torch.zeros(nheads))
        self.B_bias = nn.Parameter(torch.zeros(nheads, mimo_r, d_state))
        self.C_bias = nn.Parameter(torch.zeros(nheads, mimo_r, d_state))

        if is_mimo:
            self.mimo_x = nn.Parameter(torch.zeros(nheads, mimo_r, headdim))
            self.mimo_z = nn.Parameter(torch.zeros(nheads, mimo_r, headdim))
            self.mimo_o = nn.Parameter(torch.zeros(nheads, mimo_r, headdim))

        self.D = nn.Parameter(torch.ones(nheads))

        # in_proj: matches mamba_ssm.Mamba3 formula exactly
        d_in_proj = (
            2 * d_inner  # z + x
            + 2 * d_state * ngroups * mimo_r  # B + C
            + 3 * nheads  # dt (3 components)
            + num_rope_angles  # RoPE angles
        )
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        # B_norm, C_norm: mamba_ssm uses RMSNormGated (weight only, no bias)
        self.B_norm = _StubRMSNorm(d_state)
        self.C_norm = _StubRMSNorm(d_state)

        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.in_proj(x)[..., : self.out_proj.in_features])


class Mamba3StubLayer(nn.Module):
    """Pre-norm residual wrapper around Mamba3Stub, matching Mamba3Layer interface."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 64,
        is_mimo: bool = False,
        mimo_rank: int = 4,
        rope_fraction: float = 0.5,
        chunk_size: int = 16,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.mamba = Mamba3Stub(
            d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            is_mimo=is_mimo,
            mimo_rank=mimo_rank,
            rope_fraction=rope_fraction,
            chunk_size=chunk_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mamba(self.norm(x))
