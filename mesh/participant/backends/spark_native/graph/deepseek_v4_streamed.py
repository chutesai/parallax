"""Memory-bounded DeepSeek-V4 sparse-attention helpers.

These functions preserve the PyTorch reference semantics while avoiding the
large whole-sequence intermediates that make CSA unusable at realistic batch
sizes during training.  They are intentionally separate from the optional
TileLang inference kernel: this module is autograd-safe and can be used as a
correctness baseline for fused Triton/TileLang kernels.
"""

from __future__ import annotations

from typing import Optional

import torch


def csa_streaming_topk(
    q: torch.Tensor,
    k_idx: torch.Tensor,
    weights: torch.Tensor,
    *,
    top_k: int,
    causal_threshold: torch.Tensor,
    score_scale: float,
    query_chunk_size: int = 64,
    key_chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute CSA lightning-indexer top-k without materializing all scores.

    Args:
        q: ``[B, S, H_I, D_I]`` indexer queries.
        k_idx: ``[B, T, D_I]`` compressed indexer keys.
        weights: ``[B, S, H_I]`` per-indexer-head weights.
        top_k: number of compressed entries to keep.
        causal_threshold: ``[1, S]`` where entries ``>= threshold`` are illegal.
        score_scale: scalar applied after ReLU(QK).
        query_chunk_size: number of query positions per outer chunk.
        key_chunk_size: number of compressed keys per inner chunk.

    Returns:
        ``(indices, valid)`` with shape ``[B, S, min(top_k, T)]``. Invalid
        entries are padded with ``-1`` and ``False``.

    This intentionally computes top-k under ``torch.no_grad``.  The hard
    top-k index selection is non-differentiable in the current reference path
    too: index scores are used only to choose integer indices, not in a
    differentiable loss.  If we add an explicit indexer surrogate/auxiliary
    loss later, it should be wired separately and tested against that training
    recipe rather than accidentally relying on nonexistent gradients through
    integer top-k.
    """
    batch, seq_len, n_heads, head_dim = q.shape
    compressed_len = k_idx.size(1)
    if compressed_len == 0 or top_k <= 0:
        empty = torch.empty(batch, seq_len, 0, device=q.device, dtype=torch.long)
        return empty, empty.bool()

    keep = min(int(top_k), int(compressed_len))
    query_chunk_size = max(1, int(query_chunk_size))
    key_chunk_size = max(1, int(key_chunk_size))
    out_idx = torch.empty(batch, seq_len, keep, device=q.device, dtype=torch.long)
    out_valid = torch.empty(batch, seq_len, keep, device=q.device, dtype=torch.bool)

    with torch.no_grad():
        for q_start in range(0, seq_len, query_chunk_size):
            q_end = min(seq_len, q_start + query_chunk_size)
            q_chunk = q[:, q_start:q_end].float()
            w_chunk = weights[:, q_start:q_end].float()
            threshold = causal_threshold[:, q_start:q_end].unsqueeze(-1)
            chunk_len = q_end - q_start
            best_scores = torch.full(
                (batch, chunk_len, keep),
                float("-inf"),
                dtype=torch.float32,
                device=q.device,
            )
            best_indices = torch.full(
                (batch, chunk_len, keep),
                -1,
                dtype=torch.long,
                device=q.device,
            )

            for k_start in range(0, compressed_len, key_chunk_size):
                k_end = min(compressed_len, k_start + key_chunk_size)
                k_chunk = k_idx[:, k_start:k_end].float()
                scores = torch.einsum("bqhd,btd->bqht", q_chunk, k_chunk)
                scores = scores.relu().mul_(score_scale)
                scores = (scores * w_chunk.unsqueeze(-1)).sum(dim=2)
                entry_indices = torch.arange(
                    k_start,
                    k_end,
                    device=q.device,
                    dtype=torch.long,
                ).view(1, 1, -1)
                scores = scores.masked_fill(entry_indices >= threshold, float("-inf"))
                local_k = min(keep, k_end - k_start)
                local_scores, local_indices = scores.topk(local_k, dim=-1)
                local_indices = local_indices.to(torch.long) + k_start

                merged_scores = torch.cat([best_scores, local_scores], dim=-1)
                merged_indices = torch.cat([best_indices, local_indices], dim=-1)
                best_scores, pick = merged_scores.topk(keep, dim=-1)
                best_indices = torch.gather(merged_indices, -1, pick)

            valid = torch.isfinite(best_scores) & (best_indices >= 0)
            out_idx[:, q_start:q_end] = best_indices.masked_fill(~valid, -1)
            out_valid[:, q_start:q_end] = valid

    return out_idx, out_valid


def _sparse_attention_chunk(
    q_chunk: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_chunk: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    batch, chunk_len, n_heads, head_dim = q_chunk.shape
    valid = topk_chunk >= 0
    gather_idx = topk_chunk.clamp_min(0)
    batch_idx = torch.arange(batch, device=q_chunk.device).view(batch, 1, 1)
    gathered = kv[batch_idx, gather_idx]
    scores = torch.einsum("bqhd,bqkd->bhqk", q_chunk, gathered)
    scores = scores * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
    sink = attn_sink.to(device=q_chunk.device, dtype=scores.dtype).view(
        1,
        n_heads,
        1,
        1,
    )
    scores = torch.cat(
        [scores, sink.expand(batch, n_heads, chunk_len, 1)],
        dim=-1,
    )
    weights = scores.softmax(dim=-1)[..., :-1].to(dtype=q_chunk.dtype)
    return torch.einsum("bhqk,bqkd->bhqd", weights, gathered)


def streamed_sparse_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    query_chunk_size: int = 64,
) -> torch.Tensor:
    """Sparse MQA attention without whole-sequence gather materialization.

    Args mirror the reference sparse-attention path:
    ``q`` is ``[B,S,H,D]``, ``kv`` is ``[B,N,D]``, and ``topk_idxs`` is
    ``[B,S,K]`` with ``-1`` padding.  Output is ``[B,H,S,D]`` to match the
    internal layout expected by ``DeepSeekHCAAttentionLayer._project_output``.
    """
    if q.dim() != 4 or kv.dim() != 3:
        raise ValueError("q must be [B,S,H,D] and kv must be [B,N,D]")
    batch, seq_len, _, head_dim = q.shape
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    query_chunk_size = max(1, int(query_chunk_size))

    chunks: list[torch.Tensor] = []
    for start in range(0, seq_len, query_chunk_size):
        end = min(seq_len, start + query_chunk_size)
        q_chunk = q[:, start:end].contiguous()
        idx_chunk = topk_idxs[:, start:end].contiguous()
        out = _sparse_attention_chunk(
            q_chunk,
            kv,
            attn_sink,
            idx_chunk,
            float(softmax_scale),
        )
        chunks.append(out)
    return torch.cat(chunks, dim=2)
