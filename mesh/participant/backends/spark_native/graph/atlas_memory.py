"""ATLAS-style compressed context memory sidecar.

This is a conservative train-time approximation of a learned long-context
memory module: write token features into causal segment memories, then let each
token read from prior segment summaries.  It is intentionally a gated sidecar,
not a replacement for exact attention or recurrent mixers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AtlasMemoryAddon(nn.Module):
    """Gated compressed-memory residual add-on.

    The module summarizes each previous segment into a learned memory vector
    and lets tokens attend over those summaries.  The scalar gate is initialized
    near zero so the base architecture is preserved at initialization.
    """

    def __init__(
        self,
        d_model: int,
        *,
        memory_dim: int,
        segment_size: int = 64,
        gate_init: float = -5.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if memory_dim <= 0:
            raise ValueError("memory_dim must be positive")
        if segment_size <= 0:
            raise ValueError("segment_size must be positive")
        self.d_model = int(d_model)
        self.memory_dim = int(memory_dim)
        self.segment_size = int(segment_size)

        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.down_proj = nn.Linear(d_model, memory_dim, bias=False)
        self.write_score = nn.Linear(d_model, 1, bias=True)
        self.q_proj = nn.Linear(d_model, memory_dim, bias=False)
        self.k_proj = nn.Linear(memory_dim, memory_dim, bias=False)
        self.v_proj = nn.Linear(memory_dim, memory_dim, bias=False)
        self.out_proj = nn.Linear(memory_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def _segment_memory(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = z.shape
        seg = self.segment_size
        n_segments = (seq_len + seg - 1) // seg
        pad = n_segments * seg - seq_len

        weights = torch.sigmoid(self.write_score(h)).to(z.dtype)
        if pad:
            z = F.pad(z, (0, 0, 0, pad))
            weights = F.pad(weights, (0, 0, 0, pad))
        z = z.reshape(batch, n_segments, seg, self.memory_dim)
        weights = weights.reshape(batch, n_segments, seg, 1)
        numer = (z * weights).sum(dim=2)
        denom = weights.sum(dim=2).clamp_min(1e-6)
        return numer / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch, seq_len, _ = x.shape
        h = self.norm(x)
        z = self.down_proj(h)
        memory = self._segment_memory(h, z)

        q = self.q_proj(h)
        k = self.k_proj(memory)
        v = self.v_proj(memory)
        scores = torch.einsum("btd,bsd->bts", q.float(), k.float()) / math.sqrt(
            float(self.memory_dim)
        )

        token_segments = torch.arange(seq_len, device=x.device) // self.segment_size
        memory_segments = torch.arange(memory.shape[1], device=x.device)
        # Strictly previous segments only.  This avoids leaking future tokens
        # from the current segment's pooled memory summary.
        causal = memory_segments.unsqueeze(0) < token_segments.unsqueeze(1)
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        weights = torch.softmax(scores, dim=-1) * causal.unsqueeze(0).to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        read = torch.einsum("bts,bsd->btd", weights.to(v.dtype), v)
        delta = self.out_proj(read.to(x.dtype))
        gate = torch.sigmoid(self.gate).to(dtype=x.dtype, device=x.device)
        return residual + gate * delta
