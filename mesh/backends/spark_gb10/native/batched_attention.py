"""Document-batched SWA & MSA attention eliminating the per-document Python loop.

Replaces `for row, start, end in layout.spans(): layer(x[row:row+1, start:end])` (~13 calls/layer)
with:
  1. Single batched `norm`, `q_proj`, `k_proj`, `v_proj` (and MSA `kv_down`, `k_up`, `v_up`, `index_*`)
     over the full `[B, L, D]` microbatch.
  2. Single vectorized per-document `RoPE(pos - doc_start)` matching per-document RoPE.
  3. SWA (`AttentionLayer`): ONE compiled `FlexAttention` call (or exact doc-masked SDPA on CPU)
     with document-boundary + sliding-window mask (`doc_id[b, q] == doc_id[b, kv] & causal & swa`).
  4. Single batched `o_proj` over `[B, L, D]`.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from ..graph.attention import (
    AttentionLayer,
    MSAAttentionLayer,
    _FusedRoPE,
    _load_msa_qstat_backend,
    _record_qk_clip_activations,
    _run_compiled_flex_attention,
)


def apply_rope_positions(rope, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x [B, H, L, D] using per-token local positions pos [B, L]."""
    max_p = int(pos.max().item()) + 1 if pos.numel() else 1
    if max_p > rope._cos.shape[0]:
        rope._build_cache(max_p)
    B, H, L, D = x.shape
    if x.is_cuda and x.dtype == torch.bfloat16 and D % 2 == 0 and D <= 256 and x.stride(-1) == 1:
        if B == 1:
            cos = rope._cos[pos[0]].to(x.dtype).contiguous()
            sin = rope._sin[pos[0]].to(x.dtype).contiguous()
            return _FusedRoPE.apply(x, cos, sin)
        cos = rope._cos[pos.reshape(-1)].to(x.dtype).contiguous()
        sin = rope._sin[pos.reshape(-1)].to(x.dtype).contiguous()
        xf = x.transpose(0, 1).contiguous().view(1, H, B * L, D)
        return _FusedRoPE.apply(xf, cos, sin).view(H, B, L, D).transpose(0, 1)
    cos = rope._cos[pos].unsqueeze(1).to(x.dtype)  # [B, 1, L, D/2]
    sin = rope._sin[pos].unsqueeze(1).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def prepare_doc_batch_context(layout, device: torch.device, swa_windows: set[int]) -> dict:
    """Build per-token local positions [B, L], doc_ids [B, L], and cached FlexAttention BlockMasks."""
    B, L = layout.rows, layout.sequence
    doc_id = torch.full((B, L), -1, dtype=torch.int32, device="cpu")
    pos = torch.zeros((B, L), dtype=torch.long, device="cpu")
    cur_doc = 0
    spans = list(layout.spans())
    for row, start, end in spans:
        doc_id[row, start:end] = cur_doc
        pos[row, start:end] = torch.arange(end - start, dtype=torch.long)
        cur_doc += 1
    if bool((doc_id < 0).any()):
        raise ValueError("document layout spans must cover every [B, L] token position")
    doc_id_dev = doc_id.to(device=device, non_blocking=(device.type == "cuda"))
    pos_dev = pos.to(device=device, non_blocking=(device.type == "cuda"))
    masks = {}
    if device.type == "cuda":
        for w in swa_windows:
            if w is None or w <= 0:
                def mask_mod(b, _h, q_idx, kv_idx, _d=doc_id_dev):
                    return (_d[b, q_idx] == _d[b, kv_idx]) & (kv_idx <= q_idx)
            else:
                win = int(w)
                def mask_mod(b, _h, q_idx, kv_idx, _d=doc_id_dev, _w=win):
                    return (_d[b, q_idx] == _d[b, kv_idx]) & (kv_idx <= q_idx) & (kv_idx > q_idx - _w)
            masks[w] = create_block_mask(
                mask_mod, B=B, H=None, Q_LEN=L, KV_LEN=L, device=device, BLOCK_SIZE=128
            )
    else:
        q_idx = torch.arange(L, device=device)[:, None]
        kv_idx = torch.arange(L, device=device)[None, :]
        for w in swa_windows:
            same_doc = doc_id_dev[:, :, None] == doc_id_dev[:, None, :]
            causal = kv_idx[None, :, :] <= q_idx[None, :, :]
            if w is not None and w > 0:
                causal = causal & (kv_idx[None, :, :] > q_idx[None, :, :] - int(w))
            masks[w] = (same_doc & causal).unsqueeze(1)  # [B, 1, L, L] bool
    return {"doc_id": doc_id_dev, "pos": pos_dev, "masks": masks, "spans": spans}


def batched_swa_forward(layer: AttentionLayer, x: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Single-launch batched SWA over [B, L, D] with exact document-boundary isolation."""
    residual = x
    xn = layer.norm(x)
    B, L, _ = xn.shape
    q = layer.q_proj(xn).view(B, L, layer.n_q_heads, layer.head_dim).transpose(1, 2)
    k = layer.k_proj(xn).view(B, L, layer.n_kv_heads, layer.head_dim).transpose(1, 2)
    v = layer.v_proj(xn).view(B, L, layer.n_kv_heads, layer.head_dim).transpose(1, 2)

    if layer.rope is not None:
        pos = ctx["pos"]
        q = apply_rope_positions(layer.rope, q, pos)
        k = apply_rope_positions(layer.rope, k, pos)

    _record_qk_clip_activations(layer, q.transpose(1, 2), k.transpose(1, 2))
    block_mask = ctx["masks"][layer.sliding_window_size]
    if x.is_cuda:
        attn_out = _run_compiled_flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
    else:
        n_rep = layer.n_q_heads // layer.n_kv_heads
        k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=block_mask)
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, -1)
    branch = layer.o_proj(attn_out)
    return branch if getattr(layer, "_spark_return_delta", False) else residual + branch


def batched_msa_forward(layer: MSAAttentionLayer, x: torch.Tensor, ctx: dict, mask: torch.Tensor) -> torch.Tensor:
    """Batched MSA projections + RoPE once on [B, L, D], matching MSAAttentionLayer selector semantics."""
    kv_precision = os.environ.get("MESH_MSA_KV_PRECISION", layer.msa_kv_precision).strip().lower()
    if kv_precision != "bf16":
        raise RuntimeError(
            f"batched_msa_forward supports msa_kv_precision='bf16' only (got {kv_precision!r}); "
            "use the standard selector path for non-BF16 KV precision"
        )
    residual = x
    xn = layer.norm(x)
    B, L, _ = xn.shape
    layer.last_aux_loss = None
    layer.last_msa_kv_precision = kv_precision

    q = layer.q_proj(xn).view(B, L, layer.n_q_heads, layer.head_dim)
    kv_src = layer._kv_source(xn)
    k, v = layer._project_kv(kv_src)
    q_idx, k_idx = layer._index_projections(xn)
    if layer.rope is not None:
        pos = ctx["pos"]
        q = apply_rope_positions(layer.rope, q.transpose(1, 2), pos).transpose(1, 2)
        k = apply_rope_positions(layer.rope, k.transpose(1, 2), pos).transpose(1, 2)
        q_idx = apply_rope_positions(layer.rope, q_idx.transpose(1, 2), pos).transpose(1, 2)
        k_idx = apply_rope_positions(layer.rope, k_idx.transpose(1, 2), pos).transpose(1, 2)

    if layer.training:
        _record_qk_clip_activations(layer, q, k)

    require_qstat = os.environ.get("MESH_REQUIRE_MSA_QSTAT", "0") == "1"
    readiness_gate = os.environ.get("MESH_MSA_READINESS_GATE", "0") == "1"
    dense_fallback = layer._dense_warmup_active or (
        readiness_gate and not bool(layer._sparse_readiness_ready)
    )
    if require_qstat and dense_fallback:
        raise RuntimeError(
            "MESH_REQUIRE_MSA_QSTAT=1, but batched_msa_forward entered dense warmup/readiness fallback"
        )
    use_torch_sparse = (not dense_fallback) and (
        (not q.is_cuda) or os.environ.get("MSA_FORCE_TORCH", "0") == "1"
    )
    if require_qstat and use_torch_sparse:
        raise RuntimeError("MESH_REQUIRE_MSA_QSTAT=1, but batched_msa_forward entered torch sparse path")
    build_k2q_csr, qstat_mod = (
        _load_msa_qstat_backend() if (not dense_fallback and not use_torch_sparse) else (None, None)
    )

    row_parts: list[list[tuple[int, int, torch.Tensor]]] = [[] for _ in range(B)]
    aux_terms = []
    for row, start, end in ctx["spans"]:
        seg_len = end - start
        qs = q[row:row + 1, start:end]
        ks = k[row:row + 1, start:end]
        vs = v[row:row + 1, start:end]
        qis = q_idx[row:row + 1, start:end]
        kis = k_idx[row:row + 1, start:end]
        if layer.training and layer.index_loss_weight > 0.0 and layer._index_aux_due:
            layer._update_index_aux_loss(qs, ks, qis, kis)
            if layer.last_aux_loss is not None:
                aux_terms.append(layer.last_aux_loss * mask[row, start:end].sum())
        if dense_fallback:
            layer.last_msa_backend = "dense_warmup"
            ao = layer._dense_main_attention(qs, ks, vs)
        elif use_torch_sparse:
            layer.last_msa_backend = "torch_sparse"
            q2k = layer._build_q2k_indices(qis, kis)
            ao = layer._torch_sparse_attention(qs, ks, vs, q2k)
        else:
            grad_impl = os.environ.get("FMHA_SM120_QSTAT_GRADS", "bf16").strip().lower()
            layer.last_msa_backend = f"sm120_qstat_{kv_precision}_grad_{grad_impl}"
            q2k = layer._build_q2k_indices(qis, kis)
            cu = torch.tensor([0, seg_len], dtype=torch.int32, device=x.device)
            num_blocks = (seg_len + layer.block_size - 1) // layer.block_size
            row_ptr, q_indices = build_k2q_csr(
                q2k, cu, cu, layer.block_size,
                total_k=seg_len, max_seqlen_k=seg_len, max_seqlen_q=seg_len,
                total_rows=num_blocks, qhead_per_kv=layer.n_groups, return_schedule=False,
            )
            ao = qstat_mod.sparse_attention_qstat(
                qs.reshape(seg_len, layer.n_q_heads, layer.head_dim).contiguous(),
                ks.reshape(seg_len, layer.n_kv_heads, layer.head_dim).contiguous(),
                vs.reshape(seg_len, layer.n_kv_heads, layer.head_dim).contiguous(),
                q2k, row_ptr, q_indices,
                topk=layer.sparse_topk, blk_kv=layer.block_size,
                softmax_scale=layer.head_dim ** -0.5, cu_seqlens_q=cu, cu_seqlens_k=cu,
            )
            if isinstance(ao, tuple):
                ao = ao[0]
        row_parts[row].append((start, end, ao.reshape(seg_len, -1)))
    if aux_terms:
        layer.last_aux_loss = sum(aux_terms) / mask.sum().clamp_min(1)
    assembled_rows = []
    for r in range(B):
        parts = sorted(row_parts[r], key=lambda item: item[0])
        cursor = 0
        for st, en, _ in parts:
            if st != cursor:
                raise ValueError(f"non-contiguous document spans on row {r}: expected {cursor}, got {st}")
            cursor = en
        if cursor != L:
            raise ValueError(f"incomplete document spans on row {r}: covered {cursor} of {L}")
        assembled_rows.append(torch.cat([p[2] for p in parts], dim=0))
    attn_out = torch.stack(assembled_rows, dim=0)
    branch = layer.o_proj(attn_out)
    return branch if getattr(layer, "_spark_return_delta", False) else residual + branch
