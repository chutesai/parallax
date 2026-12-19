"""Exact tiled auxiliary block-score computation for the LMSA indexer loss.

Production entrypoint (CONTEXT_ELONGATION.md section 4, "auxiliary index-score
tiling"). The teacher/index score queries are processed in tiles of ``tile``
positions under activation checkpointing; every probe and every key is
retained, query positions are selected before GQA averaging, and the outputs
are the same block scores :meth:`MSAAttentionLayer._main_block_scores_for_positions`
and :meth:`MSAAttentionLayer._index_block_scores_for_positions` produce. Only
the workspace organisation changes: not top-k, attention range, teacher
sampling or the objective. Gradient summation order across tiles can differ
(documented BF16 accumulation-order difference).

Pure PyTorch; activated by :func:`mesh.model.longctx.install` only when
``index_score_tile > 0``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DEFAULT_TILE = 8


class _DocScoreGather(torch.autograd.Function):
    """Gather a relative score frame without saving full scores or indices.

    ATen gather saves its input and int64 indices even though backward only
    needs the input shape. Saving the small per-query starts instead keeps the
    one-shot doc workspace within the untiled OFF peak, including backward.
    """

    @staticmethod
    def forward(ctx, dots_full, lower, width):
        ctx.save_for_backward(lower)
        ctx.input_shape = dots_full.shape
        ctx.width = width
        offsets = torch.arange(width, device=dots_full.device)
        indices = (lower[..., None] + offsets).remainder(dots_full.shape[-1])
        indices = indices[:, None].expand(-1, dots_full.shape[1], -1, -1)
        return dots_full.gather(-1, indices)

    @staticmethod
    def backward(ctx, grad):
        (lower,) = ctx.saved_tensors
        offsets = torch.arange(ctx.width, device=grad.device)
        indices = (lower[..., None] + offsets).remainder(ctx.input_shape[-1])
        indices = indices[:, None].expand(-1, ctx.input_shape[1], -1, -1)
        return grad.new_zeros(ctx.input_shape).scatter_add_(-1, indices, grad), None, None


def score_tiles(layer, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor,
                *, main: bool, tile: int = DEFAULT_TILE) -> torch.Tensor:
    tile = int(tile)
    if tile <= 0:
        raise ValueError(f"index score tile must be positive, got {tile}")
    from mesh.model import doc_context
    starts = doc_context.current("attn")
    if starts is not None:
        results = []
        # Explicit input survives checkpoint recomputation outside the context.
        def compute_doc(queries, keys, pos, doc_starts):
            return layer._doc_block_scores(queries, keys, pos, doc_starts, main=main)
        for start in range(0, positions.numel(), tile):
            pos = positions[start:start + tile]
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
                result = checkpoint(compute_doc, q, k, pos, starts, use_reentrant=False)
            else:
                result = compute_doc(q, k, pos, starts)
            results.append(result)
        return torch.cat(results, dim=2)
    batch, length = q.shape[:2]
    blocks = (length + layer.block_size - 1) // layer.block_size
    pad = blocks * layer.block_size - length
    kp = F.pad(k, (0, 0, 0, 0, 0, pad)) if pad else k
    if main:
        kb = kp.view(batch, blocks, layer.block_size, layer.n_kv_heads, layer.head_dim)
    else:
        kb = kp.view(batch, blocks, layer.block_size, layer.head_dim)
    key_pos = torch.arange(blocks * layer.block_size, device=q.device).view(
        1, 1, 1, blocks, layer.block_size)

    def compute(selected, keys, pos):
        if main:
            selected = selected.view(batch, -1, layer.n_kv_heads,
                                     layer.n_groups, layer.head_dim).mean(dim=3)
            dots = torch.einsum('bqhd,bnkhd->bhqnk', selected, keys)
        else:
            dots = torch.einsum('bqhd,bnkd->bhqnk', selected, keys)
        dots = dots * (layer.head_dim ** -.5)
        dots = dots.masked_fill(key_pos > pos.view(1, 1, -1, 1, 1),
                                torch.finfo(dots.dtype).min)
        return dots.amax(dim=-1)

    results = []
    for start in range(0, positions.numel(), tile):
        pos = positions[start:start + tile]
        selected = q.index_select(1, pos)
        if torch.is_grad_enabled() and (selected.requires_grad or kb.requires_grad):
            result = checkpoint(compute, selected, kb, pos, use_reentrant=False)
        else:
            result = compute(selected, kb, pos)
        results.append(result)
    return torch.cat(results, dim=2)
