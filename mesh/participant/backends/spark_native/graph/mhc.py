"""Manifold-constrained hyper-connections.

DeepSeek-V4's mHC keeps several residual streams per token.  Before each
sublayer it predicts token-dependent pre/post/combination coefficients from the
flattened streams; the combination matrix is projected with Sinkhorn
normalization.  The public API here stays split into ``pre`` and ``post`` so it
can wrap the existing layer stack in :mod:`mesh.participant.backends.spark_native.graph.hybrid`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _uniform_logit(n_streams: int, eps: float) -> float:
    prob = min(max((1.0 / n_streams) - eps, 1e-4), 1.0 - 1e-4)
    return torch.logit(torch.tensor(prob)).item()


class ManifoldConstrainedHyperConnection(nn.Module):
    """Per-layer mHC mixer over parallel residual streams.

    The wrapped sublayer operates on a standard ``[B, T, D]`` tensor.  Given
    streams ``[N, B, T, D]``, ``pre`` computes a token-dependent weighted sum
    over the N streams and stores the matching post/combination coefficients.
    ``post`` then distributes the sublayer delta back to all streams.
    """

    def __init__(
        self,
        n_streams: int = 4,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
        d_model: int | None = None,
        init_mode: str = "identity",
    ) -> None:
        super().__init__()
        if n_streams < 1:
            raise ValueError("n_streams must be >= 1")
        if init_mode not in {"identity", "deepseek"}:
            raise ValueError("init_mode must be 'identity' or 'deepseek'")
        self.n_streams = int(n_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)
        self.d_model = int(d_model) if d_model is not None else None
        self.init_mode = init_mode

        mix_dim = (2 + self.n_streams) * self.n_streams
        if self.d_model is not None:
            self.hc_fn: nn.Linear | None = nn.Linear(
                self.n_streams * self.d_model,
                mix_dim,
                bias=False,
                dtype=torch.float32,
            )
            if init_mode == "identity":
                nn.init.zeros_(self.hc_fn.weight)
            else:
                nn.init.normal_(self.hc_fn.weight, mean=0.0, std=0.02)
        else:
            self.hc_fn = None
        self.hc_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.empty(mix_dim, dtype=torch.float32))
        self._init_base()
        self._cached_post: torch.Tensor | None = None
        self._cached_comb: torch.Tensor | None = None
        self.pre_chunk_size = 32

    def _init_base(self) -> None:
        """Initialize close to a standard residual path."""
        n = self.n_streams
        with torch.no_grad():
            if self.init_mode == "deepseek":
                self.hc_base.zero_()
            else:
                self.hc_base[:n].fill_(_uniform_logit(n, self.eps))
                self.hc_base[n : 2 * n].zero_()
                comb = torch.full((n, n), -8.0, dtype=torch.float32)
                comb.fill_diagonal_(8.0)
                self.hc_base[2 * n :].copy_(comb.flatten())

    def _ensure_projection(self, streams: torch.Tensor) -> nn.Linear:
        n, _, _, d_model = streams.shape
        in_features = n * d_model
        out_features = (2 + n) * n
        if self.hc_fn is None:
            self.hc_fn = nn.Linear(
                in_features,
                out_features,
                bias=False,
                dtype=torch.float32,
                device=streams.device,
            )
            if self.init_mode == "identity":
                nn.init.zeros_(self.hc_fn.weight)
            else:
                nn.init.normal_(self.hc_fn.weight, mean=0.0, std=0.02)
        elif self.hc_fn.in_features != in_features or self.hc_fn.out_features != out_features:
            raise ValueError(
                "mHC stream shape does not match initialized projection: "
                f"got {in_features}->{out_features}, expected "
                f"{self.hc_fn.in_features}->{self.hc_fn.out_features}"
            )
        return self.hc_fn

    def _split_sinkhorn(self, mixes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        n = self.n_streams
        scale = self.hc_scale.to(device=mixes.device, dtype=mixes.dtype)
        base = self.hc_base.to(device=mixes.device, dtype=mixes.dtype)

        pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + self.eps
        post = 2.0 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
        comb = mixes[..., 2 * n :].reshape(*mixes.shape[:-1], n, n) * scale[2] + base[
            2 * n :
        ].reshape(n, n)
        comb = F.softmax(comb, dim=-1) + self.eps
        comb = comb / comb.sum(dim=-2, keepdim=True).clamp_min(self.eps)
        for _ in range(max(0, self.sinkhorn_iters - 1)):
            comb = comb / comb.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            comb = comb / comb.sum(dim=-2, keepdim=True).clamp_min(self.eps)
        return pre, post, comb

    def pre(self, streams: torch.Tensor) -> torch.Tensor:
        """Aggregate N streams to the sublayer input."""
        if streams.ndim != 4:
            raise ValueError("streams must have shape [N, B, T, D]")
        dtype = streams.dtype
        hc_fn = self._ensure_projection(streams)
        x = streams.permute(1, 2, 0, 3)
        batch, seq_len, n_streams, d_model = x.shape
        out = torch.empty(
            batch,
            seq_len,
            d_model,
            device=streams.device,
            dtype=dtype,
        )
        post_cache = torch.empty(
            batch,
            seq_len,
            n_streams,
            device=streams.device,
            dtype=dtype,
        )
        comb_cache = torch.empty(
            batch,
            seq_len,
            n_streams,
            n_streams,
            device=streams.device,
            dtype=dtype,
        )
        chunk_size = max(1, int(self.pre_chunk_size))
        scale_num = float(n_streams * d_model) ** 0.5
        eps_scaled = self.eps * float(n_streams * d_model)
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            x_chunk = x[:, start:end].contiguous()
            flat = x_chunk.flatten(2).float()
            norm = torch.linalg.vector_norm(flat, ord=2, dim=-1, keepdim=True)
            rsqrt = scale_num * torch.rsqrt(norm.square() + eps_scaled)
            mixes = hc_fn(flat) * rsqrt
            pre, post, comb = self._split_sinkhorn(mixes)
            post_cache[:, start:end] = post.to(dtype)
            comb_cache[:, start:end] = comb.to(dtype)
            out[:, start:end] = torch.sum(pre.to(dtype).unsqueeze(-1) * x_chunk, dim=2)
        self._cached_post = post_cache
        self._cached_comb = comb_cache
        return out

    def post(self, streams: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Mix residual streams and distribute the sublayer delta."""
        if self._cached_post is None or self._cached_comb is None:
            raise RuntimeError("pre() must be called before post()")
        post = self._cached_post.to(device=streams.device, dtype=streams.dtype)
        comb = self._cached_comb.to(device=streams.device, dtype=streams.dtype)
        mixed = torch.einsum("btij,ibtd->jbtd", comb, streams)
        for stream_idx in range(self.n_streams):
            mixed[stream_idx].addcmul_(
                delta,
                post[..., stream_idx].unsqueeze(-1),
            )
        self._cached_post = None
        self._cached_comb = None
        return mixed


class ManifoldConstrainedHyperConnectionHead(nn.Module):
    """Collapse mHC residual streams before the output head."""

    def __init__(
        self,
        n_streams: int = 4,
        eps: float = 1e-6,
        d_model: int | None = None,
        init_mode: str = "identity",
    ) -> None:
        super().__init__()
        if n_streams < 1:
            raise ValueError("n_streams must be >= 1")
        if init_mode not in {"identity", "deepseek"}:
            raise ValueError("init_mode must be 'identity' or 'deepseek'")
        self.n_streams = int(n_streams)
        self.eps = float(eps)
        self.d_model = int(d_model) if d_model is not None else None
        self.init_mode = init_mode

        if self.d_model is not None:
            self.hc_fn: nn.Linear | None = nn.Linear(
                self.n_streams * self.d_model,
                self.n_streams,
                bias=False,
                dtype=torch.float32,
            )
            if init_mode == "identity":
                nn.init.zeros_(self.hc_fn.weight)
            else:
                nn.init.normal_(self.hc_fn.weight, mean=0.0, std=0.02)
        else:
            self.hc_fn = None
        self.hc_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.empty(self.n_streams, dtype=torch.float32))
        self.pre_chunk_size = 32
        with torch.no_grad():
            if self.init_mode == "deepseek":
                self.hc_base.zero_()
            else:
                self.hc_base.fill_(_uniform_logit(self.n_streams, self.eps))

    def _ensure_projection(self, streams: torch.Tensor) -> nn.Linear:
        n, _, _, d_model = streams.shape
        in_features = n * d_model
        if self.hc_fn is None:
            self.hc_fn = nn.Linear(
                in_features,
                n,
                bias=False,
                dtype=torch.float32,
                device=streams.device,
            )
            if self.init_mode == "identity":
                nn.init.zeros_(self.hc_fn.weight)
            else:
                nn.init.normal_(self.hc_fn.weight, mean=0.0, std=0.02)
        elif self.hc_fn.in_features != in_features or self.hc_fn.out_features != n:
            raise ValueError(
                "mHC head stream shape does not match initialized projection: "
                f"got {in_features}->{n}, expected "
                f"{self.hc_fn.in_features}->{self.hc_fn.out_features}"
            )
        return self.hc_fn

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        if streams.ndim != 4:
            raise ValueError("streams must have shape [N, B, T, D]")
        dtype = streams.dtype
        hc_fn = self._ensure_projection(streams)
        x = streams.permute(1, 2, 0, 3)
        batch, seq_len, n_streams, d_model = x.shape
        out = torch.empty(
            batch,
            seq_len,
            d_model,
            device=streams.device,
            dtype=dtype,
        )
        scale_num = float(n_streams * d_model) ** 0.5
        eps_scaled = self.eps * float(n_streams * d_model)
        chunk_size = max(1, int(self.pre_chunk_size))
        scale = self.hc_scale.to(device=streams.device, dtype=torch.float32)
        base = self.hc_base.to(device=streams.device, dtype=torch.float32)
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            x_chunk = x[:, start:end].contiguous()
            flat = x_chunk.flatten(2).float()
            norm = torch.linalg.vector_norm(flat, ord=2, dim=-1, keepdim=True)
            rsqrt = scale_num * torch.rsqrt(norm.square() + eps_scaled)
            mixes = hc_fn(flat) * rsqrt
            pre = torch.sigmoid(mixes * scale + base) + self.eps
            out[:, start:end] = torch.sum(pre.to(dtype).unsqueeze(-1) * x_chunk, dim=2)
        return out
