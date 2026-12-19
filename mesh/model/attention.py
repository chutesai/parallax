"""Grouped-Query Attention with Rotary Position Embeddings.

Implements the attention layers used in the Nemotron-3 hybrid architecture.
Only a few layers are attention (6 in the full model) — the rest are Mamba-2.
This keeps KV-cache overhead minimal while preserving associative recall.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.utils.checkpoint

from mesh.model.fp8_trunk import _hp_dtype, installed_family_enabled, msa_linear, msa_linear_pair, msa_projection_grads, shared_fp8_linears

try:
    from torch.nn.attention.flex_attention import (
        BlockMask,
        create_block_mask,
        flex_attention,
    )

    HAS_FLEX_ATTENTION = True
except ImportError:
    BlockMask = None
    create_block_mask = None
    flex_attention = None
    HAS_FLEX_ATTENTION = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# Disable cuDNN SDPA backend — Blackwell (B300) lacks valid cuDNN execution plans
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

# Try to import FlashAttention varlen for packed-batch support
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    HAS_FLASH = True
    HAS_FLASH_VARLEN = True
except ImportError:
    HAS_FLASH = False
    HAS_FLASH_VARLEN = False
    flash_attn_func = None
    flash_attn_varlen_func = None


def _supports_window_size(fn) -> bool:
    try:
        return "window_size" in inspect.signature(fn).parameters
    except Exception:
        return False


FLASH_SUPPORTS_WINDOW = HAS_FLASH and _supports_window_size(flash_attn_func)
FLASH_VARLEN_SUPPORTS_WINDOW = HAS_FLASH_VARLEN and _supports_window_size(flash_attn_varlen_func)

from mesh.model import doc_context

_FLEX_WINDOW_MASKS: dict[tuple[str, int, int, int], BlockMask] = {}
_COMPILED_FLEX_ATTENTION = None


def _compiled_flex_attention():
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        if not HAS_FLEX_ATTENTION:
            raise RuntimeError("FlexAttention is unavailable")
        _COMPILED_FLEX_ATTENTION = torch.compile(
            flex_attention, fullgraph=True, dynamic=False
        )
    return _COMPILED_FLEX_ATTENTION


@torch.compiler.disable
def _run_compiled_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_mask: "BlockMask",
    enable_gqa: bool,
) -> torch.Tensor:
    """Call the separately compiled FlexAttention kernel across a graph break."""
    return _compiled_flex_attention()(
        q,
        k,
        v,
        block_mask=block_mask,
        enable_gqa=enable_gqa,
    )


_FLEX_MASK_FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
)

# (device_type, device_index, seq_len) -> (live BlockMask, window scalar tensor)
_FLEX_LIVE_MASKS: dict[tuple[str, int, int], tuple["BlockMask", torch.Tensor]] = {}


# Document masks have fixed storage; stage refreshes their block classification.
_FLEX_DOC_MASKS = {}
_FLEX_DOC_LIVE_MASKS = {}


def _all_partial_window(source, mask_mod):
    width = source.kv_indices.shape[-1]
    slots = torch.arange(width, device=source.kv_indices.device)
    partial = torch.where(slots < source.kv_num_blocks[..., None], source.kv_indices, width)
    counts = source.kv_num_blocks
    if source.full_kv_num_blocks is not None:
        full = torch.where(slots < source.full_kv_num_blocks[..., None], source.full_kv_indices, width)
        partial = torch.cat((partial, full), dim=-1)
        counts = counts + source.full_kv_num_blocks
    indices = partial.sort(dim=-1).values[..., :width].to(torch.int32)
    return BlockMask.from_kv_blocks(counts, indices, BLOCK_SIZE=source.BLOCK_SIZE,
                                   mask_mod=mask_mod, seq_lengths=source.seq_lengths)


def _update_doc_blocks(mask, doc_start, window):
    """Classify with block endpoints, then pack both traversal directions.

    Valid doc_start rows are monotone and doc_start[q] <= q. Thus each
    query's visible interval [max(doc_start[q], q-window+1), q] has monotone
    endpoints. A block intersects these intervals iff its last key reaches
    the first lower endpoint and its first key precedes the last query.
    FULL requires the entire key block inside *every* query's interval.
    No token-pair matrix, host reads, or data-dependent shapes are needed.
    """
    seq_len = doc_start.shape[1]
    q_size, kv_size = mask.BLOCK_SIZE
    q_start = torch.arange(mask.kv_indices.shape[-2], device=doc_start.device) * q_size
    q_end = (q_start + q_size - 1).clamp(max=seq_len - 1)
    k_start = torch.arange(mask.kv_indices.shape[-1], device=doc_start.device) * kv_size
    k_end = (k_start + kv_size - 1).clamp(max=seq_len - 1)
    lower_first = torch.maximum(doc_start[:, q_start], q_start - window + 1)
    lower_last = torch.maximum(doc_start[:, q_end], q_end - window + 1)
    visible = (k_end[None, None, :] >= lower_first[:, :, None]) & (k_start[None, None, :] <= q_end[None, :, None])
    full = (k_start[None, None, :] >= lower_last[:, :, None]) & (k_end[None, None, :] <= q_start[None, :, None])
    # Padded lanes fail mask_mod's q < seq_len predicate. Keep edge tiles
    # partial so Flex's full-block shortcut never bypasses that predicate.
    full = full & ((q_start + q_size <= seq_len)[None, :, None]) & ((k_start + kv_size <= seq_len)[None, None, :])
    partial = visible & ~full
    for flags, prefix in ((partial, ""), (full, "full_")):
        for traversal, tiles in (("kv", flags), ("q", flags.transpose(-2, -1))):
            width = tiles.shape[-1]
            indices = torch.arange(width, device=doc_start.device, dtype=torch.int32)
            packed = torch.where(tiles, indices, width).sort(dim=-1).values
            # Inactive slots are never read, but valid indices make tooling
            # such as BlockMask.to_dense safe even with zero-count rows.
            packed = packed.clamp(max=width - 1)
            getattr(mask, prefix + traversal + "_num_blocks").copy_(tiles.sum(-1, dtype=torch.int32)[:, None])
            getattr(mask, prefix + traversal + "_indices").copy_(packed[:, None])


def _new_doc_mask(doc_start, window, mask_mod):
    # Use full-capacity buffers in both directions, including FULL even when
    # the first microbatch has none. Never replace any of these eight tensors.
    seq_len = doc_start.shape[1]
    blocks = (seq_len + 127) // 128
    counts = torch.zeros((doc_start.shape[0], 1, blocks), dtype=torch.int32, device=doc_start.device)
    indices = torch.zeros((*counts.shape, blocks), dtype=torch.int32, device=doc_start.device)
    mask = BlockMask(seq_lengths=(seq_len, seq_len), BLOCK_SIZE=(128, 128), mask_mod=mask_mod,
        kv_num_blocks=counts, kv_indices=indices,
        full_kv_num_blocks=counts.clone(), full_kv_indices=indices.clone(),
        q_num_blocks=counts.clone(), q_indices=indices.clone(),
        full_q_num_blocks=counts.clone(), full_q_indices=indices.clone())
    _refresh_doc_blocks(mask, doc_start, window)
    doc_context.register_attention_update(doc_start, id(mask),
        lambda: _refresh_doc_blocks(mask, doc_start, window))
    return mask


_COMPILED_DOC_BLOCK_UPDATE = None


def _refresh_doc_blocks(mask, doc_start, window):
    # Staging is outside the model graph. Fuse its elementwise/reduction work
    # on CUDA, without introducing an internal CUDA graph or a host read.
    global _COMPILED_DOC_BLOCK_UPDATE
    if doc_start.device.type == "cuda":
        if _COMPILED_DOC_BLOCK_UPDATE is None:
            _COMPILED_DOC_BLOCK_UPDATE = torch.compile(_update_doc_blocks, fullgraph=True, dynamic=False)
        _COMPILED_DOC_BLOCK_UPDATE(mask, doc_start, window)
    else:
        _update_doc_blocks(mask, doc_start, window)


def flex_doc_window_mask(*, device, seq_len, window, doc_start, dynamic=False):
    key = (device.type, int(device.index or 0), int(seq_len), id(doc_start))
    managed = torch.compiler.is_compiling()
    if not managed and device.type == "cuda":
        managed = torch.cuda.is_current_stream_capturing()
    if dynamic and managed:
        if key not in _FLEX_DOC_LIVE_MASKS:
            raise RuntimeError("docmask Flex live mask must be primed before capture")
        return _FLEX_DOC_LIVE_MASKS[key][0]
    static_key = (*key, int(window))
    if static_key not in _FLEX_DOC_MASKS:
        if managed:
            raise RuntimeError("docmask static mask must be registered before capture")
        def mask_mod(b, _h, q, kv):
            start = doc_start[b, q.clamp(max=seq_len - 1)]
            return (q < seq_len) & (kv <= q) & (kv > q - window) & (kv >= start)
        _FLEX_DOC_MASKS[static_key] = _new_doc_mask(doc_start, window, mask_mod)
    return _FLEX_DOC_MASKS[static_key]


def prime_doc_window_mask(*, device, seq_len, window, doc_start):
    key = (device.type, int(device.index or 0), int(seq_len), id(doc_start))
    # Both curriculum members are registered even before their first draw.
    for registered_window in {128, 2048, int(window)}:
        flex_doc_window_mask(device=device, seq_len=seq_len,
            window=registered_window, doc_start=doc_start)
    entry = _FLEX_DOC_LIVE_MASKS.get(key)
    if entry is None:
        scalar = torch.tensor(window, dtype=torch.int32, device=device)
        def mask_mod(b, _h, q, kv):
            start = doc_start[b, q.clamp(max=seq_len - 1)]
            return (q < seq_len) & (kv <= q) & (kv > q - scalar) & (kv >= start)
        live = _new_doc_mask(doc_start, scalar, mask_mod)
        _FLEX_DOC_LIVE_MASKS[key] = (live, scalar)
    else:
        live, scalar = entry
        scalar.fill_(window)
    # The legacy prime API also supports buffer_for(...).copy_(layout), as
    # used by GPU qualification. Refresh static/eager masks too: replay and
    # its eager reference can share this document buffer across layouts.
    doc_context._update_attention(doc_start)


def _doc_sdpa_mask(doc_start, window=None):
    pos = torch.arange(doc_start.shape[1], device=doc_start.device)
    q, k = pos[:, None], pos[None, :]
    mask = (k <= q) & (k >= doc_start[:, :, None])
    if window is not None:
        mask = mask & (k > q - window)
    return mask[:, None]


def flex_dynamic_window_mask(
    *, device: torch.device, seq_len: int, window: int
) -> "BlockMask":
    """Return a single reusable BlockMask retargeted to ``window`` in place.

    SWAX samples the sliding window per batch, but a CUDA graph bakes the
    window in when it is a Python int kernel argument. Two graphs would be
    needed, and two graph memory pools do not fit in 32 GB (a shared pool is
    only safe when graphs replay in capture order, which random sampling
    violates).

    Every window's BlockMask has identical tensor shapes at a fixed seq_len and
    BLOCK_SIZE, so one set of buffers can serve all of them. Both the block
    structure *and* the window used by ``mask_mod`` must be swapped: with a
    short window all work lands in partial blocks, which ``mask_mod`` masks, so
    swapping structure alone would still mask at the captured window. Keeping
    the window in a device tensor makes it runtime data.

    Verified bitwise identical to a freshly built mask for both 128 and 2048,
    and stable across alternating retargets.
    """
    key = (device.type, int(device.index or 0), int(seq_len))
    live_entry = _FLEX_LIVE_MASKS.get(key)
    if live_entry is None:
        window_scalar = torch.tensor(int(window), device=device, dtype=torch.int32)

        def dynamic_mask_mod(_batch, _head, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (kv_idx > q_idx - window_scalar)

        live = create_block_mask(
            dynamic_mask_mod,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
            BLOCK_SIZE=128,
        )
        _FLEX_LIVE_MASKS[key] = (live, window_scalar)
    else:
        live, window_scalar = live_entry

    source = _flex_sliding_window_mask(
        device=device, seq_len=seq_len, window=int(window)
    )
    for field in _FLEX_MASK_FIELDS:
        src = getattr(source, field, None)
        dst = getattr(live, field, None)
        if torch.is_tensor(src) and torch.is_tensor(dst):
            dst.copy_(src)
    window_scalar.fill_(int(window))
    return live


def flex_live_window_mask(
    *, device: torch.device, seq_len: int, window: int
) -> "BlockMask":
    """Read the live dynamic mask without recording its retarget writes.

    The training harness retargets the mask before entering a compiled forward
    or CUDA graph. Recording those writes inside the graph would restore the
    capture-time window on every replay and silently disable stochastic SWA.

    Eager callers must NOT go through the retargeting path: FlexAttention's
    backward saves the mask's int tensors, and ``flex_dynamic_window_mask``
    bumps their versions with ``copy_`` on every call — even for an unchanged
    window — so with two or more W-layers sharing the live mask, every
    backward except the last layer's dies with "modified by an inplace
    operation". Compiled frames dodge this only until a dynamo guard-churn
    (e.g. ReLoRA restart/rewarm transitions) exceeds the recompile limit and
    the frame falls back to eager. Eager reads therefore get the immutable
    per-(seq_len, window) cached mask, which nothing ever mutates.
    """
    key = (device.type, int(device.index or 0), int(seq_len))
    live_entry = _FLEX_LIVE_MASKS.get(key)
    managed_execution = torch.compiler.is_compiling()
    if not managed_execution and device.type == "cuda":
        managed_execution = torch.cuda.is_current_stream_capturing()

    if not managed_execution:
        return _flex_sliding_window_mask(
            device=device,
            seq_len=seq_len,
            window=window,
        )
    if live_entry is None:
        raise RuntimeError(
            "dynamic FlexAttention mask must be primed outside "
            "compilation or CUDA graph capture"
        )
    return live_entry[0]


def _flex_sliding_window_mask(
    *, device: torch.device, seq_len: int, window: int
) -> BlockMask:
    """Return a cached exact causal sliding-window FlexAttention mask."""
    key = (device.type, int(device.index or 0), int(seq_len), int(window))
    cached = _FLEX_WINDOW_MASKS.get(key)
    if cached is not None:
        return cached

    def mask_mod(_batch, _head, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx > q_idx - window)

    cached = create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        BLOCK_SIZE=128,
        _compile=True,
    )
    _FLEX_WINDOW_MASKS[key] = cached
    return cached


if HAS_TRITON:

    @triton.jit
    def _msa_index_block_max_kernel(
        q,
        k,
        out,
        seq_len: tl.constexpr,
        n_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        num_blocks: tl.constexpr,
        scale: tl.constexpr,
        block_q: tl.constexpr,
    ):
        batch_head_id = tl.program_id(0)
        q_block_id = tl.program_id(1)
        kv_block_id = tl.program_id(2)
        batch_id = batch_head_id // n_heads
        head_id = batch_head_id - batch_id * n_heads

        q_offsets = q_block_id * block_q + tl.arange(0, block_q)
        k_offsets = kv_block_id * block_size + tl.arange(0, block_size)
        d_offsets = tl.arange(0, 128)
        d_mask = d_offsets < head_dim

        q_ptrs = (
            q
            + (((batch_id * seq_len + q_offsets[:, None]) * n_heads + head_id) * head_dim)
            + d_offsets[None, :]
        )
        k_ptrs = k + ((batch_id * seq_len + k_offsets[:, None]) * head_dim) + d_offsets[None, :]

        q_tile = tl.load(
            q_ptrs,
            mask=(q_offsets[:, None] < seq_len) & d_mask[None, :],
            other=0.0,
        )
        k_tile = tl.load(
            k_ptrs,
            mask=(k_offsets[:, None] < seq_len) & d_mask[None, :],
            other=0.0,
        )
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
        valid = (
            (q_offsets[:, None] < seq_len)
            & (k_offsets[None, :] < seq_len)
            & (k_offsets[None, :] <= q_offsets[:, None])
        )
        scores = tl.where(valid, scores, -float("inf"))
        max_scores = tl.max(scores, axis=1)
        out_ptrs = (
            out
            + (((batch_id * n_heads + head_id) * seq_len + q_offsets) * num_blocks)
            + kv_block_id
        )
        tl.store(out_ptrs, max_scores, mask=q_offsets < seq_len)

    @triton.jit
    def _mxfp4_quantize_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        n_rows,
        ROWS_PER_PROG: tl.constexpr,
        D: tl.constexpr,
        G: tl.constexpr,
    ):
        """Fused MXFP4 producer: packed e2m1 nibbles + ue8m0 per-32 scales.

        One pass replacing the torch-composed chain (unflatten/amax/log2/
        bucketize/bit-pack ~10 launches).  Matches the MSA fork's
        quantize_mxfp4 layout: pairs packed low-nibble-first along the last
        axis, one shared power-of-two scale per 32 elements.
        """
        pid = tl.program_id(0)
        for i in tl.static_range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + i
            if row < n_rows:
                offs = tl.arange(0, D)
                x = tl.load(x_ptr + row * D + offs).to(tl.float32)
                xg = tl.reshape(x, (G, 32))
                amax = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-12)
                exp = tl.ceil(tl.log2(amax / 6.0))
                exp = tl.minimum(tl.maximum(exp, -127.0), 127.0)
                tl.store(
                    scale_ptr + row * G + tl.arange(0, G),
                    (exp + 127.0).to(tl.uint8),
                )
                scaled = xg / tl.exp2(exp)[:, None]
                v = tl.abs(scaled)
                # torch.bucketize(v, mids, right=False): count of mids strictly < v
                mag = (
                    (v > 0.25).to(tl.int32)
                    + (v > 0.75).to(tl.int32)
                    + (v > 1.25).to(tl.int32)
                    + (v > 1.75).to(tl.int32)
                    + (v > 2.5).to(tl.int32)
                    + (v > 3.5).to(tl.int32)
                    + (v > 5.0).to(tl.int32)
                )
                sign = (scaled < 0).to(tl.int32)
                nib = tl.reshape((sign << 3) | mag, (D // 2, 2))
                lo, hi = tl.split(nib)
                tl.store(
                    packed_ptr + row * (D // 2) + tl.arange(0, D // 2),
                    (lo | (hi << 4)).to(tl.uint8),
                )


def _fused_quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel MXFP4 quantization (layout-identical to fork's producer)."""
    d = int(x.shape[-1])
    if d % 32 != 0:
        raise ValueError("MXFP4 requires the last dim to be a multiple of 32")
    xc = x.contiguous()
    rows = xc.numel() // d
    packed = torch.empty(*x.shape[:-1], d // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(*x.shape[:-1], d // 32, dtype=torch.uint8, device=x.device)
    rows_per_prog = 4
    grid = ((rows + rows_per_prog - 1) // rows_per_prog,)
    _mxfp4_quantize_kernel[grid](
        xc,
        packed,
        scales,
        rows,
        ROWS_PER_PROG=rows_per_prog,
        D=d,
        G=d // 32,
        num_warps=2,
    )
    return packed, scales


def _k_projection(module: nn.Module) -> Optional[nn.Module]:
    """Resolve the module whose weight scales K: k_proj, or the latent K up-proj.

    Latent-KV MSA layers build K as ``k_up_proj(latent)``; K is linear in that
    weight, so scaling it is exactly equivalent to scaling a dense k_proj.
    """
    k_proj = getattr(module, "k_proj", None)
    if k_proj is None:
        k_proj = getattr(module, "k_up_proj", None)
    return k_proj


def _find_qk_layers(model: nn.Module) -> list[nn.Module]:
    """Find materialized Q/K attention projections through model wrappers."""

    results: list[nn.Module] = []
    for module in model.modules():
        q_proj = getattr(module, "q_proj", None)
        k_proj = _k_projection(module)
        if q_proj is None or k_proj is None:
            continue
        if not all(hasattr(module, attr) for attr in ("n_q_heads", "n_kv_heads", "head_dim")):
            continue
        q_weight = getattr(q_proj, "weight", None)
        k_weight = getattr(k_proj, "weight", None)
        if not torch.is_tensor(q_weight) or not torch.is_tensor(k_weight):
            continue
        n_q = int(module.n_q_heads)
        n_kv = int(module.n_kv_heads)
        head_dim = int(module.head_dim)
        if q_weight.ndim != 2 or k_weight.ndim != 2:
            continue
        if q_weight.shape[0] != n_q * head_dim or k_weight.shape[0] != n_kv * head_dim:
            continue
        results.append(module)
    return results


def configure_qk_clip_collection(model: nn.Module, *, enabled: bool) -> int:
    """Enable cheap activation-derived QK telemetry on compatible layers."""

    layers = _find_qk_layers(model)
    for layer in layers:
        layer._qk_clip_collect = bool(enabled)
        if not enabled:
            _reset_qk_clip_layer(layer)
    return len(layers)


def _reset_qk_clip_layer(layer: nn.Module) -> None:
    layer._qk_activation_bound_max = None
    layer._qk_same_token_logit_max = None
    layer._qk_observation_batches = 0


@torch.no_grad()
def _record_qk_clip_activations(
    layer: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
) -> None:
    """Record per-Q-head logit diagnostics without materializing QK^T.

    ``same_token`` is an observed valid causal logit and therefore a lower
    bound on the batch maximum. ``activation_bound`` uses Cauchy--Schwarz on
    the observed Q/K activations and is an upper bound on every (possibly
    masked) logit in the batch. The latter is conservative but costs O(BSHD),
    unlike recomputing the full O(BHS^2D) score matrix used by canonical
    QK-Clip.
    """

    if not bool(getattr(layer, "_qk_clip_collect", False)) or not layer.training:
        return
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("QK telemetry expects q/k in [batch, sequence, heads, dim]")
    n_q = int(layer.n_q_heads)
    n_kv = int(layer.n_kv_heads)
    head_dim = int(layer.head_dim)
    if n_q % n_kv != 0 or q.shape[2:] != (n_q, head_dim) or k.shape[2:] != (n_kv, head_dim):
        raise ValueError("QK telemetry tensor geometry disagrees with attention metadata")
    groups = n_q // n_kv
    qf = q.detach().float()
    kf = k.detach().float()
    q_norm = qf.square().sum(dim=-1).sqrt().amax(dim=(0, 1))
    k_norm = kf.square().sum(dim=-1).sqrt().amax(dim=(0, 1))
    k_norm_for_q = k_norm.repeat_interleave(groups)
    bound = q_norm.mul(k_norm_for_q).mul_(head_dim**-0.5)

    q_grouped = qf.view(qf.shape[0], qf.shape[1], n_kv, groups, head_dim)
    same_token = (
        q_grouped.mul(kf.unsqueeze(3))
        .sum(dim=-1)
        .mul_(head_dim**-0.5)
        .amax(dim=(0, 1))
        .reshape(n_q)
    )
    previous_bound = getattr(layer, "_qk_activation_bound_max", None)
    previous_same = getattr(layer, "_qk_same_token_logit_max", None)
    layer._qk_activation_bound_max = (
        bound if previous_bound is None else torch.maximum(previous_bound, bound)
    )
    layer._qk_same_token_logit_max = (
        same_token if previous_same is None else torch.maximum(previous_same, same_token)
    )
    layer._qk_observation_batches = int(getattr(layer, "_qk_observation_batches", 0)) + 1


def _distributed_max(values: torch.Tensor) -> torch.Tensor:
    result = values.detach().float().clone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.MAX)
    return result


@torch.no_grad()
def apply_qk_clip(
    model: nn.Module,
    *,
    tau: float | None,
    source: str = "activation_bound",
    alpha: float = 0.5,
    gqa_mode: str = "q_only",
    reset: bool = True,
) -> dict[str, float | int | str]:
    """Apply a distributed-safe post-step QK guard and return telemetry.

    Canonical MuonClip uses the exact per-head maximum attention logit already
    emitted by the attention kernel. Our Flash/MSA kernels do not expose that
    statistic, so ``activation_bound`` deliberately uses the conservative
    observed-activation bound recorded by :func:`_record_qk_clip_activations`.
    ``weight_estimate`` preserves the historical weight-norm heuristic for
    compatibility, but its threshold is not numerically comparable to Kimi's.

    GQA shares one K projection across several Q heads. ``q_only`` preserves
    true per-Q-head intervention by scaling only Q. ``balanced_group`` applies
    the same balanced Q/K scale to an entire KV group.
    """

    if tau is not None and tau <= 0.0:
        raise ValueError("QK-Clip tau must be positive or None")
    if source not in {"activation_bound", "weight_estimate"}:
        raise ValueError("QK-Clip source must be activation_bound or weight_estimate")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("QK-Clip alpha must be in [0, 1]")
    if gqa_mode not in {"q_only", "balanced_group"}:
        raise ValueError("QK-Clip GQA mode must be q_only or balanced_group")

    n_clipped = 0
    clipped_layers = 0
    missing_layers = 0
    layer_records: list[tuple[nn.Module, torch.Tensor]] = []
    same_records: list[tuple[nn.Module, torch.Tensor]] = []
    layer_type_max: dict[str, list[torch.Tensor]] = {}
    observation_batches = 0
    for layer in _find_qk_layers(model):
        head_dim = int(layer.head_dim)
        n_q = int(layer.n_q_heads)
        n_kv = int(layer.n_kv_heads)
        n_groups = n_q // n_kv
        q_w = layer.q_proj.weight.view(n_q, head_dim, -1)
        k_w = _k_projection(layer).weight.view(n_kv, head_dim, -1)

        same_token = getattr(layer, "_qk_same_token_logit_max", None)
        if same_token is not None:
            same_records.append((layer, same_token.detach().float()))
        observation_batches = max(
            observation_batches,
            int(getattr(layer, "_qk_observation_batches", 0)),
        )
        if source == "activation_bound":
            scores = getattr(layer, "_qk_activation_bound_max", None)
            if scores is None:
                missing_layers += 1
                if reset:
                    _reset_qk_clip_layer(layer)
                continue
            scores = scores.detach().float()
        else:
            q_norms = q_w.float().square().sum(dim=(1, 2)).sqrt()
            k_norms = k_w.float().square().sum(dim=(1, 2)).sqrt()
            scores = q_norms.mul(k_norms.repeat_interleave(n_groups)).mul_(
                head_dim**-0.5
            )
        layer_records.append((layer, scores))

    # Keep this at two tiny collectives per optimizer step regardless of layer
    # count. Per-layer MAX collectives are latency-dominated on PCIe systems.
    if layer_records and source == "activation_bound":
        flattened = _distributed_max(torch.cat([values for _, values in layer_records]))
        offset = 0
        reduced_records: list[tuple[nn.Module, torch.Tensor]] = []
        for layer, values in layer_records:
            end = offset + values.numel()
            reduced_records.append((layer, flattened[offset:end]))
            offset = end
        layer_records = reduced_records
    if same_records:
        flattened_same = _distributed_max(torch.cat([values for _, values in same_records]))
        offset = 0
        reduced_same: list[tuple[nn.Module, torch.Tensor]] = []
        for layer, values in same_records:
            end = offset + values.numel()
            reduced_same.append((layer, flattened_same[offset:end]))
            offset = end
        same_records = reduced_same

    all_sources = [values for _, values in layer_records]
    all_same_token = [values for _, values in same_records]
    for layer, scores in layer_records:
        head_dim = int(layer.head_dim)
        n_q = int(layer.n_q_heads)
        n_kv = int(layer.n_kv_heads)
        n_groups = n_q // n_kv
        q_w = layer.q_proj.weight.view(n_q, head_dim, -1)
        k_w = _k_projection(layer).weight.view(n_kv, head_dim, -1)
        layer_kind = "msa" if layer.__class__.__name__ == "MSAAttentionLayer" else "gqa"
        layer_type_max.setdefault(layer_kind, []).append(scores.amax())

        layer_clipped = 0
        if tau is not None:
            if n_groups == 1 or gqa_mode == "q_only":
                for q_head in range(n_q):
                    score = float(scores[q_head])
                    if score <= tau:
                        continue
                    gamma = tau / score
                    if n_groups == 1:
                        q_w[q_head].mul_(gamma**alpha)
                        k_w[q_head].mul_(gamma ** (1.0 - alpha))
                    else:
                        q_w[q_head].mul_(gamma)
                    layer_clipped += 1
            else:
                for kv_head in range(n_kv):
                    q_start = kv_head * n_groups
                    q_end = q_start + n_groups
                    score = float(scores[q_start:q_end].amax())
                    if score <= tau:
                        continue
                    gamma = tau / score
                    q_w[q_start:q_end].mul_(gamma**alpha)
                    k_w[kv_head].mul_(gamma ** (1.0 - alpha))
                    layer_clipped += n_groups
        n_clipped += layer_clipped
        clipped_layers += int(layer_clipped > 0)

    if reset:
        for layer in _find_qk_layers(model):
            _reset_qk_clip_layer(layer)

    metrics: dict[str, float | int | str] = {
        "qk_clip_source": source,
        "qk_clip_gqa_mode": gqa_mode,
        "qk_clip_heads": n_clipped,
        "qk_clip_layers": clipped_layers,
        "qk_clip_missing_layers": missing_layers,
        "qk_observation_batches": observation_batches,
    }
    if tau is not None:
        metrics["qk_clip_tau"] = float(tau)
    if all_sources:
        source_values = torch.cat(all_sources)
        metrics[f"qk_{source}_max"] = float(source_values.amax())
        metrics[f"qk_{source}_mean"] = float(source_values.mean())
    if all_same_token:
        same_values = torch.cat(all_same_token)
        metrics["qk_same_token_logit_max"] = float(same_values.amax())
        metrics["qk_same_token_logit_mean"] = float(same_values.mean())
    for layer_kind, values in layer_type_max.items():
        metrics[f"qk_{source}_{layer_kind}_max"] = float(torch.stack(values).amax())
    if n_clipped:
        from mesh.model.fp8_trunk import refresh_fp8_trunk_weights
        refresh_fp8_trunk_weights(model)
    return metrics


def qk_clip(model: nn.Module, tau: float = 100.0) -> int:
    """Compatibility wrapper for the historical weight-norm QK guard."""

    return int(
        apply_qk_clip(
            model,
            tau=tau,
            source="weight_estimate",
            alpha=0.5,
            gqa_mode="balanced_group",
        )["qk_clip_heads"]
    )


# Long-context hooks (mesh.model.longctx). Module globals set ONCE by
# longctx.install(); the flag-off path pays one `is not None` check.
_FUSED_ROPE = None
_FUSED_ROPE_SUPPORTS = None
_INDEX_SCORE_TILE = 0
_INDEX_SCORE_TILES_FN = None


def set_fused_rope(apply_fn, supports_fn) -> None:
    """Install (or clear, with ``None``) the fused RoPE rotation."""
    global _FUSED_ROPE, _FUSED_ROPE_SUPPORTS
    _FUSED_ROPE = apply_fn
    _FUSED_ROPE_SUPPORTS = supports_fn


def set_index_score_tile(tile: int, score_tiles_fn) -> None:
    """Install (tile > 0) or clear (0) tiled auxiliary block scores."""
    global _INDEX_SCORE_TILE, _INDEX_SCORE_TILES_FN
    _INDEX_SCORE_TILE = int(tile)
    _INDEX_SCORE_TILES_FN = score_tiles_fn if tile > 0 else None


class RoPE(nn.Module):
    """Rotary Position Embeddings.

    Precomputes cos/sin frequency tables up to max_seq_len.

    Args:
        head_dim: Dimension of each attention head (must be even).
        max_seq_len: Maximum sequence length for precomputed tables.
        base: RoPE base frequency.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Build lazily up to actual sequence lengths.  Long-context configs can
        # set max_seq_len=256K+ without allocating the full table at init.
        self._max_seq_len = int(max_seq_len)
        self._build_cache(min(int(max_seq_len), 8192))

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, head_dim/2)
        cos = freqs.cos()
        sin = freqs.sin()
        self.register_buffer("_cos", cos, persistent=False)
        self.register_buffer("_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply rotary embeddings to x.

        Args:
            x: (..., seq_len, head_dim)
            offset: Position offset for incremental decoding.

        Returns:
            Rotated tensor, same shape as x.
        """
        seq_len = x.shape[-2]
        end = offset + seq_len
        if end > self._cos.shape[0]:
            self._build_cache(end)
        cos = self._cos[offset:end].to(x.dtype)
        sin = self._sin[offset:end].to(x.dtype)

        if _FUSED_ROPE is not None and _FUSED_ROPE_SUPPORTS(x):
            # Long-context launch (mesh.model.longctx fused_rope): the Triton
            # kernel reproduces the BF16 product rounding below exactly.
            return _FUSED_ROPE(x, cos, sin)

        # Split into pairs and rotate.
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


def packed_document_bounds(
    cu_seqlens: torch.Tensor, *, batch: int, seq_len: int
) -> list[int]:
    """The flattened ``cu_seqlens`` of a packed micro-batch as a Python list,
    validated for the row-major layout mesh/data/packed_docs.py produces:
    starts at 0, ends at ``batch * seq_len``, strictly increasing, and every
    row start ``r * seq_len`` is a boundary (no document straddles rows)."""
    bounds = [int(v) for v in cu_seqlens.detach().reshape(-1).cpu().tolist()]
    total = int(batch) * int(seq_len)
    if not bounds or bounds[0] != 0 or bounds[-1] != total:
        raise RuntimeError(
            f"packed cu_seqlens must span [0, {total}] (got {bounds[:1]}..{bounds[-1:]})"
        )
    if any(b <= a for a, b in zip(bounds, bounds[1:])):
        raise RuntimeError("packed cu_seqlens must be strictly increasing")
    present = set(bounds)
    for r in range(int(batch)):
        if (r * int(seq_len)) not in present:
            raise RuntimeError(
                f"packed cu_seqlens: row {r} start {r * int(seq_len)} is not a document boundary"
            )
    return bounds


def is_packed_documents(cu_seqlens: Optional[torch.Tensor], *, batch: int) -> bool:
    """True when ``cu_seqlens`` carries more boundaries than one per row (the
    only cheap, sync-free test; a per-row-trivial ``cu`` takes the existing
    fixed-length paths, which validate it against ``arange``)."""
    return cu_seqlens is not None and int(cu_seqlens.numel()) != int(batch) + 1


def packed_document_attention_mask(
    cu_seqlens: torch.Tensor, *, batch: int, seq_len: int, device,
    window: Optional[int] = None,
) -> torch.Tensor:
    """Boolean (batch, 1, seq_len, seq_len) mask: key j visible to query i
    iff same document, j <= i (and within the sliding window when set)."""
    bounds = packed_document_bounds(cu_seqlens, batch=batch, seq_len=seq_len)
    doc_id = torch.empty(int(batch) * int(seq_len), dtype=torch.int64, device=device)
    for d, (a, b) in enumerate(zip(bounds, bounds[1:])):
        doc_id[a:b] = d
    doc_id = doc_id.view(int(batch), int(seq_len))
    pos = torch.arange(int(seq_len), device=device)
    causal = pos[None, :] <= pos[:, None]
    if window is not None and int(window) > 0:
        causal = causal & (pos[None, :] >= pos[:, None] - int(window) + 1)
    same_doc = doc_id[:, :, None] == doc_id[:, None, :]
    return (same_doc & causal[None]).unsqueeze(1)


class _PinnedSlidingWindow:
    """Preserve sealed pins through every runtime assignment, including eval."""

    @property
    def sliding_window_size(self):
        return getattr(self, "_pinned_sliding_window_size", None) or self._sliding_window_size

    @sliding_window_size.setter
    def sliding_window_size(self, value):
        self._sliding_window_size = getattr(self, "_pinned_sliding_window_size", None) or value
        # SWA-vs-full is structural; compiled frames test this bool, never the
        # (stochastic) window int, so a window switch is not a Dynamo guard.
        self._sliding_window_active = self._sliding_window_size is not None

    def _flex_window_dynamic(self) -> bool:
        return (os.environ.get("MESH_SWA_FLEX_DYNAMIC", "0") == "1"
                and getattr(self, "_pinned_sliding_window_size", None) is None)

    def _flex_window_arg(self) -> int:
        """Window for the Flex mask lookup.

        Inside a compiled frame an unpinned dynamic layer reads the LIVE mask,
        whose window is device data (block buffers + scalar) restaged outside
        any graph; the int is unused there. Reading the Python window would
        install a value guard, so a stochastic 128<->2048 switch recompiled
        the frame -- inside CUDA-graph capture (lambda L1, 2026-10-03).
        Pinned layers keep their constant 2048 (a guard that never changes).
        """
        if self._flex_window_dynamic() and torch.compiler.is_compiling():
            return 0
        return int(self.sliding_window_size)


class AttentionLayer(_PinnedSlidingWindow, nn.Module):
    """Grouped-Query Attention with RoPE, pre-norm, and residual.

    Args:
        d_model: Model dimension.
        n_q_heads: Number of query heads.
        n_kv_heads: Number of key/value heads (GQA grouping).
        head_dim: Per-head dimension.
        max_seq_len: Maximum sequence length.
        norm_eps: RMSNorm epsilon.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int = 2048,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        sliding_window_size: Optional[int] = None,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_groups = n_q_heads // n_kv_heads
        self.sliding_window_size = sliding_window_size
        self.use_rope = bool(use_rope)

        from mesh.model.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)

        self.q_proj = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, d_model, bias=False)

        self.rope = (
            RoPE(head_dim, max_seq_len=max_seq_len, base=rope_theta) if self.use_rope else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with GQA + RoPE + causal mask.

        Args:
            x: (batch, seq_len, d_model)
            cu_seqlens: Cumulative sequence lengths for packed batches (FA2 varlen).
                If provided, uses flash_attn_varlen_func for cross-document blocking.
            max_seqlen: Maximum document length in packed batch.
            attn_mask: Explicit attention mask for SDPA fallback (B, 1, S, S).

        Returns:
            (batch, seq_len, d_model)
        """
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl,
                x,
                cu_seqlens,
                max_seqlen,
                attn_mask,
                use_reentrant=False,
            )
        return self._forward_impl(x, cu_seqlens, max_seqlen, attn_mask)

    def _forward_impl(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Core forward logic (extracted for gradient checkpointing)."""
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape

        q, k, v = shared_fp8_linears(x, (self.q_proj, self.k_proj, self.v_proj))
        q = q.view(batch, seq_len, self.n_q_heads, self.head_dim)
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim)

        if self.rope is not None:
            q = self.rope(q.transpose(1, 2)).transpose(1, 2)
            k = self.rope(k.transpose(1, 2)).transpose(1, 2)

        _record_qk_clip_activations(self, q, k)

        flex_sliding_requested = (
            self._sliding_window_active
            and os.environ.get("MESH_SWA_FLEX", "0") == "1"
        )
        if flex_sliding_requested:
            if not HAS_FLEX_ATTENTION:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 requires torch FlexAttention"
                )
            if cu_seqlens is not None:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 does not yet support packed variable-length "
                    "documents; a document-aware Flex block mask is required"
                )
            if attn_mask is not None:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 owns the sliding mask and cannot accept "
                    "an additional attention mask"
                )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if doc_context.current("attn") is not None:
                block_mask = flex_doc_window_mask(
                    device=x.device, seq_len=seq_len, window=self._flex_window_arg(),
                    doc_start=doc_context.current("attn"),
                    dynamic=self._flex_window_dynamic())
            elif self._flex_window_dynamic():
                block_mask = flex_live_window_mask(
                    device=x.device,
                    seq_len=seq_len,
                    window=self._flex_window_arg(),
                )
            else:
                block_mask = _flex_sliding_window_mask(
                    device=x.device,
                    seq_len=seq_len,
                    window=int(self.sliding_window_size),
                )
            attn_out = _run_compiled_flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(
                batch, seq_len, -1
            )
        # FlashAttention varlen path for packed batches
        elif doc_context.current("attn") is not None:
            doc_mask = _doc_sdpa_mask(doc_context.current("attn"), self.sliding_window_size)
            if attn_mask is not None:
                if attn_mask.dtype != torch.bool:
                    raise RuntimeError("docmask requires a boolean additional attention mask")
                doc_mask = doc_mask & attn_mask
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=doc_mask, enable_gqa=True,
            ).transpose(1, 2).contiguous().view(batch, seq_len, -1)
        elif cu_seqlens is not None and HAS_FLASH_VARLEN:
            # FA2 varlen expects (total_tokens, n_heads, head_dim)
            q_flat = q.reshape(batch * seq_len, self.n_q_heads, self.head_dim)
            k_flat = k.reshape(batch * seq_len, self.n_kv_heads, self.head_dim)
            v_flat = v.reshape(batch * seq_len, self.n_kv_heads, self.head_dim)
            kwargs = {}
            if self.sliding_window_size is not None:
                if not FLASH_VARLEN_SUPPORTS_WINDOW:
                    raise RuntimeError(
                        "flash_attn_varlen_func does not support sliding window attention"
                    )
                kwargs["window_size"] = (int(self.sliding_window_size) - 1, 0)
            attn_out = flash_attn_varlen_func(
                q_flat,
                k_flat,
                v_flat,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=True,
                **kwargs,
            )
            attn_out = attn_out.reshape(batch, seq_len, -1)
        elif cu_seqlens is not None:
            # Packed documents without flash varlen (CPU tests, non-flash
            # builds): an explicit document-causal (+ sliding window) mask.
            # O(S^2) memory, so this is the reference path, never the
            # production one (the fleet has FA2 varlen).
            doc_mask = packed_document_attention_mask(
                cu_seqlens, batch=batch, seq_len=seq_len, device=x.device,
                window=self.sliding_window_size,
            )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=doc_mask,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        elif self.sliding_window_size is not None and HAS_FLASH and FLASH_SUPPORTS_WINDOW:
            attn_out = flash_attn_func(
                q,
                k,
                v,
                causal=True,
                window_size=(int(self.sliding_window_size) - 1, 0),
            ).reshape(batch, seq_len, -1)
        elif attn_mask is not None:
            # SDPA fallback with explicit mask (for packing without flash-attn)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        else:
            # Standard causal attention
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn_mask = None
            if self.sliding_window_size is not None:
                pos = torch.arange(seq_len, device=x.device)
                q_pos = pos[:, None]
                k_pos = pos[None, :]
                attn_mask = (k_pos <= q_pos) & (k_pos >= q_pos - int(self.sliding_window_size) + 1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=attn_mask is None,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)

        return residual + self.o_proj(attn_out)


def _load_msa_sparse_backend():
    """Load MiniMax sparse-attention primitives lazily.

    The MSA checkout is external to this repository on the experiment boxes.
    Import lazily so regular model import and CPU tests do not require the
    CuTe/Triton stack.
    """

    try:
        from fmha_sm100.sparse import build_k2q_csr, sparse_atten_func

        return build_k2q_csr, sparse_atten_func
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        if os.path.isdir(msa_python) and msa_python not in sys.path:
            sys.path.insert(0, msa_python)
        from fmha_sm100.sparse import build_k2q_csr, sparse_atten_func

        return build_k2q_csr, sparse_atten_func


def _load_msa_nvfp4_train_backend():
    """Load the native MSA NVFP4 K/V training path lazily."""

    try:
        from fmha_sm100.sparse import build_k2q_csr, sparse_atten_nvfp4_kv_train_func

        return build_k2q_csr, sparse_atten_nvfp4_kv_train_func
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        if os.path.isdir(msa_python) and msa_python not in sys.path:
            sys.path.insert(0, msa_python)
        from fmha_sm100.sparse import build_k2q_csr, sparse_atten_nvfp4_kv_train_func

        return build_k2q_csr, sparse_atten_nvfp4_kv_train_func


def _load_msa_nvfp4_packed_backend():
    """Load MSA NVFP4 packed-K/V helpers lazily."""

    try:
        from fmha_sm100.sparse import build_k2q_csr, quantize_kv_bf16_to_nvfp4_128x4
        from src.sm120.atten_triton import sparse_attention_nvfp4_kv_triton_autograd

        return (
            build_k2q_csr,
            quantize_kv_bf16_to_nvfp4_128x4,
            sparse_attention_nvfp4_kv_triton_autograd,
        )
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        msa_cute = os.path.join(msa_python, "fmha_sm100", "cute")
        for path in (msa_python, msa_cute):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        from fmha_sm100.sparse import build_k2q_csr, quantize_kv_bf16_to_nvfp4_128x4
        from src.sm120.atten_triton import sparse_attention_nvfp4_kv_triton_autograd

        return (
            build_k2q_csr,
            quantize_kv_bf16_to_nvfp4_128x4,
            sparse_attention_nvfp4_kv_triton_autograd,
        )


def _load_msa_fp8_packed_backend():
    """Load MSA FP8 packed-K/V helpers lazily."""

    try:
        from fmha_sm100.sparse import build_k2q_csr
        from src.sm120.atten_triton import sparse_attention_fp8_kv_triton_autograd

        return build_k2q_csr, sparse_attention_fp8_kv_triton_autograd
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        msa_cute = os.path.join(msa_python, "fmha_sm100", "cute")
        for path in (msa_python, msa_cute):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        from fmha_sm100.sparse import build_k2q_csr
        from src.sm120.atten_triton import sparse_attention_fp8_kv_triton_autograd

        return build_k2q_csr, sparse_attention_fp8_kv_triton_autograd


def _load_msa_qstat_backend():
    """Load the SM120 Q-stationary sparse-attention backend lazily.

    Single-pass online-softmax kernels (no partials/atomics/host syncs) with
    a native e4m3 x e4m3 tensor-core variant for fp8 K/V.
    """

    try:
        from fmha_sm100.sparse import build_k2q_csr
        from src.sm120 import qstat as sm120_qstat

        return build_k2q_csr, sm120_qstat
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        msa_cute = os.path.join(msa_python, "fmha_sm100", "cute")
        for path in (msa_python, msa_cute):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        from fmha_sm100.sparse import build_k2q_csr
        from src.sm120 import qstat as sm120_qstat

        return build_k2q_csr, sm120_qstat


def _load_msa_fp4_indexer_backend():
    """Load the native FP4 (MXFP4) block-score indexer lazily.

    Dense compute-bound scoring whose output only *ranks* KV pages — ~3x over
    bf16 scoring on sm_120.  Selection is discrete (no gradient flows through
    the full-sequence scoring pass), so quantized scoring changes nothing
    about training semantics; the bf16 einsum stays for the KL probes.
    """

    def _imports():
        from fmha_sm100.sparse import fp4_indexer_block_scores
        from src.sm120.qstat import quantize_mxfp4

        try:
            # Fused scoring+selection kernel (emits the q2k contract directly,
            # no score tensor).  Older fork checkouts lack it -> None.
            from fp4_indexer_interface import fp4_indexer_topk
        except ImportError:
            fp4_indexer_topk = None
        return fp4_indexer_block_scores, quantize_mxfp4, fp4_indexer_topk

    try:
        return _imports()
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        msa_cute = os.path.join(msa_python, "fmha_sm100", "cute")
        for path in (msa_python, msa_cute):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        return _imports()


def _load_msa_proxy_backend():
    """Load MiniMax dense-proxy max-score and sparse top-k selector."""

    try:
        from fmha_sm100 import fmha_sm100, fmha_sm100_plan, sparse_topk_select

        return fmha_sm100, fmha_sm100_plan, sparse_topk_select
    except ImportError:
        msa_root = os.environ.get("MSA_ROOT", "/opt/parallax/MSA")
        msa_python = os.path.join(msa_root, "python")
        if os.path.isdir(msa_python) and msa_python not in sys.path:
            sys.path.insert(0, msa_python)
        from fmha_sm100 import fmha_sm100, fmha_sm100_plan, sparse_topk_select

        return fmha_sm100, fmha_sm100_plan, sparse_topk_select


def _rope_apply_bshd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.to(device=x.device, dtype=x.dtype).view(1, x.shape[1], 1, -1)
    sin = sin.to(device=x.device, dtype=x.dtype).view(1, x.shape[1], 1, -1)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


def _rope_backward_bshd(grad: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.to(device=grad.device, dtype=grad.dtype).view(1, grad.shape[1], 1, -1)
    sin = sin.to(device=grad.device, dtype=grad.dtype).view(1, grad.shape[1], 1, -1)
    g1 = grad[..., 0::2]
    g2 = grad[..., 1::2]
    x1 = g1 * cos + g2 * sin
    x2 = -g1 * sin + g2 * cos
    return torch.stack((x1, x2), dim=-1).flatten(-2)


class _Nvfp4PackedKvProjection(torch.autograd.Function):
    """Project K/V, pack to NVFP4, and route dense K/V grads without saving K/V.

    The sparse-attention autograd kernel needs logical K/V inputs only as
    gradient targets. It reads packed K/V for math and returns dense dK/dV.
    This function provides tiny zero-stride logical stubs for that gradient
    edge, while packed data/scales are the real forward representation.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_kv_heads: int,
        head_dim: int,
        use_rope: bool,
    ):
        if x.ndim != 3:
            raise ValueError(f"expected x [B,S,D], got {tuple(x.shape)}")
        batch, seq_len, d_model = x.shape
        n_kv_heads = int(n_kv_heads)
        head_dim = int(head_dim)
        x_flat = x.reshape(batch * seq_len, d_model)
        k, v = msa_linear_pair(x_flat, k_weight, v_weight)
        k = k.view(batch, seq_len, n_kv_heads, head_dim)
        v = v.view(batch, seq_len, n_kv_heads, head_dim)
        if bool(use_rope):
            k = _rope_apply_bshd(k, cos, sin)
        k_flat = k.reshape(batch * seq_len, n_kv_heads, head_dim).contiguous()
        v_flat = v.reshape(batch * seq_len, n_kv_heads, head_dim).contiguous()
        _build, quantize_kv, _attn = _load_msa_nvfp4_packed_backend()
        k_q, v_q = quantize_kv(k_flat, v_flat)

        ctx.save_for_backward(x, k_weight, v_weight, cos, sin)
        ctx.fp8_hp_dtype = _hp_dtype()
        ctx.batch = int(batch)
        ctx.seq_len = int(seq_len)
        ctx.n_kv_heads = int(n_kv_heads)
        ctx.head_dim = int(head_dim)
        ctx.use_rope = bool(use_rope)

        stub_shape = (batch * seq_len, n_kv_heads, head_dim)
        stub_stride = (0, 0, 0)
        k_stub = torch.empty_strided(stub_shape, stub_stride, device=x.device, dtype=x.dtype)
        v_stub = torch.empty_strided(stub_shape, stub_stride, device=x.device, dtype=x.dtype)
        ctx.mark_non_differentiable(
            k_q.data,
            v_q.data,
            k_q.scale_128x4,
            v_q.scale_128x4,
            k_q.global_scale,
            v_q.global_scale,
        )
        return (
            k_stub,
            v_stub,
            k_q.data,
            v_q.data,
            k_q.scale_128x4,
            v_q.scale_128x4,
            k_q.global_scale,
            v_q.global_scale,
        )

    @staticmethod
    def backward(
        ctx,
        grad_k_stub: Optional[torch.Tensor],
        grad_v_stub: Optional[torch.Tensor],
        *_unused,
    ):
        x, k_weight, v_weight, cos, sin = ctx.saved_tensors
        batch = int(ctx.batch)
        seq_len = int(ctx.seq_len)
        n_kv_heads = int(ctx.n_kv_heads)
        head_dim = int(ctx.head_dim)
        d_model = int(x.shape[-1])
        x_flat = x.reshape(batch * seq_len, d_model)

        grad_x = torch.zeros_like(x_flat) if ctx.needs_input_grad[0] else None
        grad_k_weight = None
        grad_v_weight = None

        if grad_k_stub is not None:
            grad_k = grad_k_stub.reshape(batch, seq_len, n_kv_heads, head_dim)
            if ctx.use_rope:
                grad_k = _rope_backward_bshd(grad_k, cos, sin)
            grad_k_flat = grad_k.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_k_flat, x_flat, k_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[1]:
                    grad_k_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[1]:
                    grad_k_weight = grad_k_flat.transpose(0, 1).matmul(x_flat).to(k_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_k_flat.matmul(k_weight.to(grad_k_flat.dtype))

        if grad_v_stub is not None:
            grad_v_flat = grad_v_stub.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_v_flat, x_flat, v_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[2]:
                    grad_v_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[2]:
                    grad_v_weight = grad_v_flat.transpose(0, 1).matmul(x_flat).to(v_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_v_flat.matmul(v_weight.to(grad_v_flat.dtype))

        if grad_x is not None:
            grad_x = grad_x.reshape_as(x).to(x.dtype)
        return grad_x, grad_k_weight, grad_v_weight, None, None, None, None, None


class _Fp8PackedKvProjection(torch.autograd.Function):
    """Project K/V, cast to native FP8, and route BF16 K/V grads without saving K/V."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_kv_heads: int,
        head_dim: int,
        use_rope: bool,
    ):
        if x.ndim != 3:
            raise ValueError(f"expected x [B,S,D], got {tuple(x.shape)}")
        batch, seq_len, d_model = x.shape
        n_kv_heads = int(n_kv_heads)
        head_dim = int(head_dim)
        x_flat = x.reshape(batch * seq_len, d_model)
        k, v = msa_linear_pair(x_flat, k_weight, v_weight)
        k = k.view(batch, seq_len, n_kv_heads, head_dim)
        v = v.view(batch, seq_len, n_kv_heads, head_dim)
        if bool(use_rope):
            k = _rope_apply_bshd(k, cos, sin)
        k_flat = k.reshape(batch * seq_len, n_kv_heads, head_dim).contiguous()
        v_flat = v.reshape(batch * seq_len, n_kv_heads, head_dim).contiguous()
        k_fp8_u8 = k_flat.to(torch.float8_e4m3fn).view(torch.uint8)
        v_fp8_u8 = v_flat.to(torch.float8_e4m3fn).view(torch.uint8)

        ctx.save_for_backward(x, k_weight, v_weight, cos, sin)
        ctx.fp8_hp_dtype = _hp_dtype()
        ctx.batch = int(batch)
        ctx.seq_len = int(seq_len)
        ctx.n_kv_heads = int(n_kv_heads)
        ctx.head_dim = int(head_dim)
        ctx.use_rope = bool(use_rope)

        stub_shape = (batch * seq_len, n_kv_heads, head_dim)
        stub_stride = (0, 0, 0)
        k_stub = torch.empty_strided(stub_shape, stub_stride, device=x.device, dtype=x.dtype)
        v_stub = torch.empty_strided(stub_shape, stub_stride, device=x.device, dtype=x.dtype)
        ctx.mark_non_differentiable(k_fp8_u8, v_fp8_u8)
        return k_stub, v_stub, k_fp8_u8, v_fp8_u8

    @staticmethod
    def backward(
        ctx,
        grad_k_stub: Optional[torch.Tensor],
        grad_v_stub: Optional[torch.Tensor],
        *_unused,
    ):
        x, k_weight, v_weight, cos, sin = ctx.saved_tensors
        batch = int(ctx.batch)
        seq_len = int(ctx.seq_len)
        n_kv_heads = int(ctx.n_kv_heads)
        head_dim = int(ctx.head_dim)
        d_model = int(x.shape[-1])
        x_flat = x.reshape(batch * seq_len, d_model)

        grad_x = torch.zeros_like(x_flat) if ctx.needs_input_grad[0] else None
        grad_k_weight = None
        grad_v_weight = None

        if grad_k_stub is not None:
            grad_k = grad_k_stub.reshape(batch, seq_len, n_kv_heads, head_dim)
            if ctx.use_rope:
                grad_k = _rope_backward_bshd(grad_k, cos, sin)
            grad_k_flat = grad_k.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_k_flat, x_flat, k_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[1]:
                    grad_k_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[1]:
                    grad_k_weight = grad_k_flat.transpose(0, 1).matmul(x_flat).to(k_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_k_flat.matmul(k_weight.to(grad_k_flat.dtype))

        if grad_v_stub is not None:
            grad_v_flat = grad_v_stub.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_v_flat, x_flat, v_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[2]:
                    grad_v_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[2]:
                    grad_v_weight = grad_v_flat.transpose(0, 1).matmul(x_flat).to(v_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_v_flat.matmul(v_weight.to(grad_v_flat.dtype))

        if grad_x is not None:
            grad_x = grad_x.reshape_as(x).to(x.dtype)
        return grad_x, grad_k_weight, grad_v_weight, None, None, None, None, None


class _Fp8ScaledPackedKvProjection(torch.autograd.Function):
    """Project K/V, quantize to e4m3 with honest scales, route STE grads.

    Unlike ``_Fp8PackedKvProjection`` (raw cast, silent saturation above the
    e4m3 range), this emits per-token-per-head K scales and per-channel
    per-head V scales for the native-fp8 Q-stationary kernel, which applies
    them outside the MMA (K as a score column-scale, V on the output).
    Backward is straight-through to the pre-quantization K/V.
    """

    FP8_MAX = 448.0

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_kv_heads: int,
        head_dim: int,
        use_rope: bool,
    ):
        if x.ndim != 3:
            raise ValueError(f"expected x [B,S,D], got {tuple(x.shape)}")
        batch, seq_len, d_model = x.shape
        n_kv_heads = int(n_kv_heads)
        head_dim = int(head_dim)
        x_flat = x.reshape(batch * seq_len, d_model)
        k, v = msa_linear_pair(x_flat, k_weight, v_weight)
        k = k.view(batch, seq_len, n_kv_heads, head_dim)
        v = v.view(batch, seq_len, n_kv_heads, head_dim)
        if bool(use_rope):
            k = _rope_apply_bshd(k, cos, sin)
        k_flat = k.reshape(batch * seq_len, n_kv_heads, head_dim).float()
        v_flat = v.reshape(batch * seq_len, n_kv_heads, head_dim).float()
        fp8_max = _Fp8ScaledPackedKvProjection.FP8_MAX
        k_amax = k_flat.abs().amax(dim=-1).clamp_min(1e-6)
        v_amax = v_flat.abs().amax(dim=0).clamp_min(1e-6)
        k_u8 = (k_flat * (fp8_max / k_amax).unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
        v_u8 = (v_flat * (fp8_max / v_amax).unsqueeze(0)).to(torch.float8_e4m3fn).view(torch.uint8)
        k_scale = (k_amax / fp8_max).contiguous()
        v_scale = (v_amax / fp8_max).contiguous()

        ctx.save_for_backward(x, k_weight, v_weight, cos, sin)
        ctx.fp8_hp_dtype = _hp_dtype()
        ctx.batch = int(batch)
        ctx.seq_len = int(seq_len)
        ctx.n_kv_heads = int(n_kv_heads)
        ctx.head_dim = int(head_dim)
        ctx.use_rope = bool(use_rope)

        stub_shape = (batch * seq_len, n_kv_heads, head_dim)
        k_stub = torch.empty_strided(stub_shape, (0, 0, 0), device=x.device, dtype=x.dtype)
        v_stub = torch.empty_strided(stub_shape, (0, 0, 0), device=x.device, dtype=x.dtype)
        ctx.mark_non_differentiable(k_u8, v_u8, k_scale, v_scale)
        return k_stub, v_stub, k_u8, v_u8, k_scale, v_scale

    @staticmethod
    def backward(
        ctx,
        grad_k_stub: Optional[torch.Tensor],
        grad_v_stub: Optional[torch.Tensor],
        *_unused,
    ):
        x, k_weight, v_weight, cos, sin = ctx.saved_tensors
        batch = int(ctx.batch)
        seq_len = int(ctx.seq_len)
        n_kv_heads = int(ctx.n_kv_heads)
        head_dim = int(ctx.head_dim)
        d_model = int(x.shape[-1])
        x_flat = x.reshape(batch * seq_len, d_model)

        grad_x = torch.zeros_like(x_flat) if ctx.needs_input_grad[0] else None
        grad_k_weight = None
        grad_v_weight = None

        if grad_k_stub is not None:
            grad_k = grad_k_stub.reshape(batch, seq_len, n_kv_heads, head_dim)
            if ctx.use_rope:
                grad_k = _rope_backward_bshd(grad_k, cos, sin)
            grad_k_flat = grad_k.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_k_flat, x_flat, k_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[1]:
                    grad_k_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[1]:
                    grad_k_weight = grad_k_flat.transpose(0, 1).matmul(x_flat).to(k_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_k_flat.matmul(k_weight.to(grad_k_flat.dtype))

        if grad_v_stub is not None:
            grad_v_flat = grad_v_stub.reshape(batch * seq_len, n_kv_heads * head_dim).contiguous()
            if installed_family_enabled("msa"):
                dx, dw = msa_projection_grads(grad_v_flat, x_flat, v_weight, hp_dtype=ctx.fp8_hp_dtype)
                if ctx.needs_input_grad[2]:
                    grad_v_weight = dw
                if grad_x is not None:
                    grad_x = grad_x + dx
            else:
                if ctx.needs_input_grad[2]:
                    grad_v_weight = grad_v_flat.transpose(0, 1).matmul(x_flat).to(v_weight.dtype)
                if grad_x is not None:
                    grad_x = grad_x + grad_v_flat.matmul(v_weight.to(grad_v_flat.dtype))

        if grad_x is not None:
            grad_x = grad_x.reshape_as(x).to(x.dtype)
        return grad_x, grad_k_weight, grad_v_weight, None, None, None, None, None


class MSAAttentionLayer(nn.Module):
    """Paper-faithful MiniMax Sparse Attention global layer.

    MiniMax MSA is not just sparse attention with top-k over the main Q/K path.
    It has a separately trained index branch:

      * main branch: GQA Q/K/V/O used for the final sparse attention output;
      * index branch: low-rank Q/K projections from detached hidden states;
      * auxiliary KL loss: index block distribution tracks detached main-block
        scores;
      * sparse selection: top-k block selection from index scores, with the
        local causal block always retained.

    The production forward uses the MiniMax CSR sparse-attention kernel for the
    final attention pass.  A tiny torch reference path is available only for
    CPU/unit tests via ``MSA_FORCE_TORCH=1`` or non-CUDA input.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int = 128,
        max_seq_len: int = 2048,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        sparse_topk: int = 16,
        block_size: int = 128,
        kv_latent_dim: Optional[int] = None,
        use_rope: bool = True,
        index_rank: Optional[int] = None,
        index_loss_weight: float = 0.01,
        index_loss_tokens: int = 256,
        index_loss_every: int = 1,
        index_warmup_steps: int = 0,
        index_query_chunk: int = 64,
        force_local_blocks: int = 1,
    ) -> None:
        super().__init__()
        if head_dim != 128:
            raise ValueError(
                "MSAAttentionLayer requires internal head_dim=128 because the "
                f"MiniMax sparse training kernel currently supports D=128, got {head_dim}"
            )
        if n_q_heads % n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if sparse_topk not in {4, 8, 16, 32}:
            raise ValueError("MSA sparse_topk must be one of 4, 8, 16, 32")
        if block_size != 128:
            raise ValueError("MSA sparse kernel currently requires block_size=128")
        if kv_latent_dim is not None and kv_latent_dim < 0:
            raise ValueError("MSA kv_latent_dim must be positive or None")

        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.n_groups = self.n_q_heads // self.n_kv_heads
        self.sparse_topk = int(sparse_topk)
        self.block_size = int(block_size)
        self.kv_latent_dim = int(kv_latent_dim or 0)
        self.use_rope = bool(use_rope)
        self.index_rank = int(index_rank or max(8, d_model // 4))
        self.index_loss_weight = float(index_loss_weight)
        self.index_loss_tokens = int(index_loss_tokens)
        self.index_loss_every = max(1, int(index_loss_every))
        self.index_warmup_steps = max(0, int(index_warmup_steps))
        self.index_query_chunk = max(1, int(index_query_chunk))
        self.force_local_blocks = max(1, int(force_local_blocks))
        self.training_step: int = 0
        # Keep phase predicates separate from the raw step. Dynamo otherwise
        # specializes the attention graph on every integer step even though
        # only these two low-cardinality states affect forward behavior.
        self._index_aux_due = True
        self._dense_warmup_active = self.index_warmup_steps > 0
        self.register_buffer(
            "_sparse_readiness_ready",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "_sparse_readiness_streak",
            torch.tensor(0, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "_sparse_readiness_activation_step",
            torch.tensor(-1, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "_sparse_readiness_recall_ema",
            torch.tensor(float("nan"), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_sparse_readiness_mass_ema",
            torch.tensor(float("nan"), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_sparse_readiness_new_observations",
            torch.tensor(0, dtype=torch.int64),
            persistent=True,
        )
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_index_kl: Optional[torch.Tensor] = None
        self.last_index_kl_normalized: Optional[torch.Tensor] = None
        self.last_index_js: Optional[torch.Tensor] = None
        self.last_index_topk_recall: Optional[torch.Tensor] = None
        self.last_index_topk_mass: Optional[torch.Tensor] = None
        self.last_index_target_entropy: Optional[torch.Tensor] = None
        self.last_index_pred_entropy: Optional[torch.Tensor] = None
        self.msa_kv_precision = os.environ.get("MESH_MSA_KV_PRECISION", "bf16").strip().lower()
        if self.msa_kv_precision in {"fp4", "nvfp4-kv", "nvfp4_kv"}:
            self.msa_kv_precision = "nvfp4"
        if self.msa_kv_precision in {"fp8-kv", "fp8_kv", "e4m3", "e4m3fn"}:
            self.msa_kv_precision = "fp8"
        if self.msa_kv_precision not in {"bf16", "nvfp4", "fp8"}:
            raise ValueError(
                f"MESH_MSA_KV_PRECISION must be bf16, nvfp4, or fp8, got {self.msa_kv_precision!r}"
            )
        self.last_msa_kv_precision: str = self.msa_kv_precision
        self.last_msa_backend: str = "uninitialized"

        from mesh.model.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.q_proj = nn.Linear(d_model, self.n_q_heads * self.head_dim, bias=False)
        if self.kv_latent_dim:
            self.kv_down_proj = nn.Linear(d_model, self.kv_latent_dim, bias=False)
            self.kv_latent_norm = RMSNorm(self.kv_latent_dim, eps=norm_eps)
            self.k_up_proj = nn.Linear(
                self.kv_latent_dim, self.n_kv_heads * self.head_dim, bias=False
            )
            self.v_up_proj = nn.Linear(
                self.kv_latent_dim, self.n_kv_heads * self.head_dim, bias=False
            )
        else:
            self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q_heads * self.head_dim, d_model, bias=False)
        self.index_q_down = nn.Linear(d_model, self.index_rank, bias=False)
        self.index_q_up = nn.Linear(self.index_rank, self.n_kv_heads * self.head_dim, bias=False)
        self.index_k_down = nn.Linear(d_model, self.index_rank, bias=False)
        self.index_k_up = nn.Linear(self.index_rank, self.head_dim, bias=False)
        # Leader-exact indexer bundle (51f5 post-mortem R3, 2026-09-04):
        # block SELECTION reads the installed ACTIVE factors (checkpointed
        # buffers, identical fleet-wide once a bundle is installed); the
        # index aux loss trains the local SHADOW (the nn.Linear params).
        # Off by default -- `set_indexer_bundle_mode(True)` seeds the active
        # copy from the params, so legacy checkpoints load unchanged.
        self.indexer_bundle_mode = False
        for _nm in ("index_q_down", "index_q_up", "index_k_down", "index_k_up"):
            self.register_buffer(
                f"{_nm}_active",
                getattr(self, _nm).weight.detach().clone(),
                persistent=True,
            )
        self.register_buffer("_indexer_active_valid", torch.tensor(False))
        self.register_buffer("_indexer_active_term", torch.tensor(-1, dtype=torch.int64))
        self.register_buffer("_indexer_active_step", torch.tensor(-1, dtype=torch.int64))
        self.rope = (
            RoPE(self.head_dim, max_seq_len=max_seq_len, base=rope_theta) if self.use_rope else None
        )

    def set_training_step(self, step: int) -> None:
        self.training_step = int(step)
        self._index_aux_due = (
            self.index_loss_every <= 1
            or self.training_step % self.index_loss_every == 0
        )
        self._dense_warmup_active = (
            self.index_warmup_steps > 0
            and self.training_step < self.index_warmup_steps
        )

    @torch.no_grad()
    def record_sparse_readiness_observation(
        self,
        *,
        recall: torch.Tensor,
        selected_mass: torch.Tensor,
    ) -> None:
        """Accumulate selector health across microbatches without losing history."""

        recall_value = recall.detach().float().mean()
        mass_value = selected_mass.detach().float().mean()
        beta = 0.9
        finite = torch.isfinite(recall_value) & torch.isfinite(mass_value)
        recall_next = torch.where(
            torch.isfinite(self._sparse_readiness_recall_ema),
            self._sparse_readiness_recall_ema * beta + recall_value * (1.0 - beta),
            recall_value,
        )
        mass_next = torch.where(
            torch.isfinite(self._sparse_readiness_mass_ema),
            self._sparse_readiness_mass_ema * beta + mass_value * (1.0 - beta),
            mass_value,
        )
        self._sparse_readiness_recall_ema.copy_(
            torch.where(finite, recall_next, self._sparse_readiness_recall_ema)
        )
        self._sparse_readiness_mass_ema.copy_(
            torch.where(finite, mass_next, self._sparse_readiness_mass_ema)
        )
        self._sparse_readiness_new_observations.add_(finite.to(torch.int64))

    @torch.no_grad()
    def consume_sparse_readiness_health(self) -> tuple[float, float] | None:
        """Return smoothed health only when fresh observations were recorded."""

        if int(self._sparse_readiness_new_observations) == 0:
            return None
        self._sparse_readiness_new_observations.zero_()
        return (
            float(self._sparse_readiness_recall_ema),
            float(self._sparse_readiness_mass_ema),
        )

    @torch.no_grad()
    def update_sparse_readiness(
        self,
        *,
        recall: float,
        selected_mass: float,
        step: int,
        min_step: int,
        min_recall: float,
        min_mass: float,
        consecutive_steps: int,
    ) -> bool:
        """Advance a monotone selector-readiness gate from global-min metrics."""

        if bool(self._sparse_readiness_ready):
            return True
        ready_now = (
            int(step) >= int(min_step)
            and math.isfinite(float(recall))
            and math.isfinite(float(selected_mass))
            and float(recall) >= float(min_recall)
            and float(selected_mass) >= float(min_mass)
        )
        if ready_now:
            self._sparse_readiness_streak.add_(1)
        else:
            self._sparse_readiness_streak.zero_()
        if int(self._sparse_readiness_streak) >= max(1, int(consecutive_steps)):
            self._sparse_readiness_ready.fill_(True)
            self._sparse_readiness_activation_step.fill_(int(step))
        return bool(self._sparse_readiness_ready)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attn_mask is not None:
            raise RuntimeError("MSAAttentionLayer uses causal sparse attention only")
        if is_packed_documents(cu_seqlens, batch=x.shape[0]):
            return self._forward_packed_documents(x, cu_seqlens)
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl,
                x,
                cu_seqlens,
                max_seqlen,
                use_reentrant=False,
            )
        return self._forward_impl(x, cu_seqlens, max_seqlen)

    # Telemetry the per-document path merges token-weighted across documents.
    _PACKED_DIAGNOSTICS = (
        "last_index_kl", "last_index_kl_normalized", "last_index_js",
        "last_index_topk_recall", "last_index_topk_mass",
        "last_index_target_entropy", "last_index_pred_entropy",
    )

    def _forward_packed_documents(
        self, x: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        """Packed documents (MESH_PACKED_DOCS=1, mesh/data/packed_docs.py):
        every segment of ``cu_seqlens`` runs the fixed-length path as its own
        (1, L) sequence, so the learned block selector, the forced local
        blocks, the index aux loss and the sparse kernels all see document-
        aligned blocks and never a token of another document -- exactly the
        semantics of a separate selector path, realised by re-blocking per
        document. RoPE positions restart at each document (relative
        rotation: within-document scores are unchanged). The residual is
        added inside ``_forward_impl`` per segment. The index aux loss and
        the ``last_index_*`` diagnostics are merged token-weighted; the
        sparse-readiness observation is recorded once per document.

        Cost: one selector + kernel pass per document (a 32k row with 20
        documents = 20 launches per layer); batching the documents through
        the kernels' native varlen ``cu`` is a GPU-validated follow-up.
        """
        batch, seq_len, dim = x.shape
        bounds = packed_document_bounds(cu_seqlens, batch=batch, seq_len=seq_len)
        flat = x.reshape(batch * seq_len, dim)
        use_ckpt = bool(getattr(self, "gradient_checkpointing", False)) and self.training
        outs: list[torch.Tensor] = []
        aux_terms: list[tuple[int, torch.Tensor]] = []
        diag: dict[str, list[tuple[int, torch.Tensor]]] = {k: [] for k in self._PACKED_DIAGNOSTICS}
        for start, end in zip(bounds, bounds[1:]):
            piece = flat[start:end].unsqueeze(0)
            if use_ckpt:
                out = torch.utils.checkpoint.checkpoint(
                    self._forward_impl, piece, None, None, use_reentrant=False,
                )
            else:
                out = self._forward_impl(piece, None, None)
            outs.append(out.squeeze(0))
            weight = end - start
            if self.last_aux_loss is not None:
                aux_terms.append((weight, self.last_aux_loss))
            for key in self._PACKED_DIAGNOSTICS:
                value = getattr(self, key, None)
                if value is not None and torch.is_tensor(value):
                    diag[key].append((weight, value))
        y = torch.cat(outs, dim=0).reshape(batch, seq_len, dim)
        if aux_terms:
            total = float(sum(w for w, _ in aux_terms))
            self.last_aux_loss = sum((float(w) / total) * a for w, a in aux_terms)
        else:
            self.last_aux_loss = None
        for key, terms in diag.items():
            if terms:
                total = float(sum(w for w, _ in terms))
                setattr(self, key, sum((float(w) / total) * v for w, v in terms).detach())
        return y

    def _forward_impl(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape
        if seq_len <= 0:
            return residual
        if doc_context.current("attn") is not None and not (
            self._dense_warmup_active or (
                os.environ.get("MESH_MSA_READINESS_GATE", "0") == "1"
                and not bool(self._sparse_readiness_ready)
            )
        ):
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        self.last_aux_loss = None
        if self.training:
            # Index diagnostics are TRAINING captures: an interleaved eval
            # forward must not blank the values the step-line/W&B logger
            # reads between optimizer steps (pinned by
            # test_eval_preserves_captured_training_index_diagnostics; the
            # unconditional clear regressed it during the MSA refactors).
            self.last_index_kl = None
            self.last_index_kl_normalized = None
            self.last_index_js = None
            self.last_index_topk_recall = None
            self.last_index_topk_mass = None
            self.last_index_target_entropy = None
            self.last_index_pred_entropy = None

        kv_precision = (
            os.environ.get("MESH_MSA_KV_PRECISION", self.msa_kv_precision).strip().lower()
        )
        if kv_precision in {"fp4", "nvfp4-kv", "nvfp4_kv"}:
            kv_precision = "nvfp4"
        if kv_precision in {"fp8-kv", "fp8_kv", "e4m3", "e4m3fn"}:
            kv_precision = "fp8"
        if kv_precision not in {"bf16", "nvfp4", "fp8"}:
            raise ValueError(f"unsupported MSA K/V precision: {kv_precision!r}")
        self.last_msa_kv_precision = kv_precision
        use_packed_nvfp4_proj = (
            kv_precision == "nvfp4"
            and x.is_cuda
            and os.environ.get("MSA_FORCE_TORCH", "0") != "1"
            and os.environ.get("MESH_MSA_NVFP4_PACKED_KV_PROJ", "1") != "0"
        )
        use_packed_fp8_proj = (
            kv_precision == "fp8"
            and x.is_cuda
            and os.environ.get("MSA_FORCE_TORCH", "0") != "1"
            and os.environ.get("MESH_MSA_FP8_PACKED_KV_PROJ", "1") != "0"
        )
        # Q-stationary single-pass SM120 backend (default): no partials, no
        # atomics, native e4m3 MMA for the fp8 path.  Falls back to the legacy
        # two_phase/recompute backends when disabled or unavailable.
        use_qstat = (
            (kv_precision == "bf16" or (kv_precision == "fp8" and use_packed_fp8_proj))
            and x.is_cuda
            and self.n_groups in (1, 2, 4, 8)
            and os.environ.get("MSA_FORCE_TORCH", "0") != "1"
            and os.environ.get("MESH_MSA_SM120_QSTAT", "1") != "0"
        )

        if self.kv_latent_dim:
            q, kv_src = shared_fp8_linears(x, (self.q_proj, self.kv_down_proj))
            q = q.view(batch, seq_len, self.n_q_heads, self.head_dim)
            kv_src = self.kv_latent_norm(kv_src)
        else:
            q = self.q_proj(x).view(batch, seq_len, self.n_q_heads, self.head_dim)
            kv_src = self._kv_source(x)
        k: Optional[torch.Tensor]
        v: Optional[torch.Tensor]
        if use_packed_nvfp4_proj or use_packed_fp8_proj:
            k = None
            v = None
        else:
            k, v = self._project_kv(kv_src)
        if self.rope is not None:
            q = self.rope(q.transpose(1, 2)).transpose(1, 2)
            if k is not None:
                k = self.rope(k.transpose(1, 2)).transpose(1, 2)
        q_index, k_index = self._index_projections(x)
        if self.rope is not None:
            q_index = self.rope(q_index.transpose(1, 2)).transpose(1, 2)
            k_index = self.rope(k_index.transpose(1, 2)).transpose(1, 2)

        if self.training:
            needs_index_k = self.index_loss_weight > 0.0 and self._index_aux_due
            needs_qk_k = bool(getattr(self, "_qk_clip_collect", False))
            k_aux = None
            if k is None and (needs_index_k or needs_qk_k):
                with torch.no_grad():
                    k_aux = self._project_k(kv_src)
                    if self.rope is not None:
                        k_aux = self.rope(k_aux.transpose(1, 2)).transpose(1, 2)
            qk_k = k if k is not None else k_aux
            if qk_k is not None:
                _record_qk_clip_activations(self, q, qk_k)
            if needs_index_k and qk_k is not None:
                if self.indexer_bundle_mode:
                    # The aux loss must train the SHADOW factors, not the
                    # installed active copy that selection uses.
                    q_shadow, k_shadow = self._index_projections(x, shadow=True)
                    if self.rope is not None:
                        q_shadow = self.rope(q_shadow.transpose(1, 2)).transpose(1, 2)
                        k_shadow = self.rope(k_shadow.transpose(1, 2)).transpose(1, 2)
                    self._update_index_aux_loss(q, qk_k, q_shadow, k_shadow)
                else:
                    self._update_index_aux_loss(q, qk_k, q_index, k_index)

        if cu_seqlens is None:
            cu = torch.arange(
                0,
                (batch + 1) * seq_len,
                seq_len,
                dtype=torch.int32,
                device=x.device,
            )
            max_len = seq_len
        else:
            cu = cu_seqlens.to(device=x.device, dtype=torch.int32).contiguous()
            max_len = int(max_seqlen or seq_len)
            expected = torch.arange(
                0,
                (batch + 1) * seq_len,
                seq_len,
                dtype=torch.int32,
                device=x.device,
            )
            if cu.numel() != batch + 1 or not torch.equal(cu, expected):
                raise RuntimeError(
                    "MSAAttentionLayer currently supports unpacked fixed-length "
                    "batches only; packed variable-length MSA needs a separate selector path"
                )

        # NOTE: gate on training_step alone (not self.training): eval calls
        # during the dense-warmup phase must ALSO take the dense path — the
        # indexer is untrained and, worse, the sparse kernels' first JIT/launch
        # happening inside an eval was a reliable crash/instability source
        # (training_step is the last completed train step, so post-warmup
        # evals still correctly go sparse).
        require_qstat = os.environ.get("MESH_REQUIRE_MSA_QSTAT", "0") == "1"
        readiness_gate = os.environ.get("MESH_MSA_READINESS_GATE", "0") == "1"
        dense_fallback = self._dense_warmup_active or (
            readiness_gate and not bool(self._sparse_readiness_ready)
        )
        if require_qstat and dense_fallback:
            raise RuntimeError(
                "MESH_REQUIRE_MSA_QSTAT=1, but MSA entered dense warmup/readiness fallback "
                f"(training_step={self.training_step}, "
                f"index_warmup_steps={self.index_warmup_steps}, "
                f"readiness_gate={int(readiness_gate)})"
            )
        if dense_fallback:
            self.last_msa_backend = "dense_warmup"
            if k is None or v is None:
                k, v = self._project_kv(kv_src)
                if self.rope is not None:
                    k = self.rope(k.transpose(1, 2)).transpose(1, 2)
            attn_out = self._dense_main_attention(q, k, v)
            return residual + self.o_proj(attn_out.reshape(batch, seq_len, -1))

        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        q2k = self._build_q2k_indices(q_index, k_index)
        if (not q.is_cuda) or os.environ.get("MSA_FORCE_TORCH", "0") == "1":
            if require_qstat:
                raise RuntimeError(
                    "MESH_REQUIRE_MSA_QSTAT=1, but MSA entered the torch sparse fallback"
                )
            self.last_msa_backend = "torch_sparse"
            if k is None or v is None:
                k, v = self._project_kv(kv_src)
                if self.rope is not None:
                    k = self.rope(k.transpose(1, 2)).transpose(1, 2)
            attn_out = self._torch_sparse_attention(q, k, v, q2k)
            return residual + self.o_proj(attn_out.reshape(batch, seq_len, -1))

        if require_qstat and not use_qstat:
            raise RuntimeError(
                "MESH_REQUIRE_MSA_QSTAT=1, but this MSA invocation is not eligible "
                f"(kv_precision={kv_precision}, packed_fp8={use_packed_fp8_proj}, "
                f"n_groups={self.n_groups}, head_dim={self.head_dim})"
            )
        qstat_mod = None
        if use_qstat:
            try:
                build_k2q_csr, qstat_mod = _load_msa_qstat_backend()
            except ImportError as exc:
                if require_qstat:
                    raise RuntimeError(
                        "MESH_REQUIRE_MSA_QSTAT=1, but the SM120 qstat backend "
                        "could not be imported"
                    ) from exc
                use_qstat = False
        if use_qstat:
            grad_impl = os.environ.get("FMHA_SM120_QSTAT_GRADS", "bf16").strip().lower()
            self.last_msa_backend = f"sm120_qstat_{kv_precision}_grad_{grad_impl}"
        elif kv_precision == "nvfp4" and use_packed_nvfp4_proj:
            self.last_msa_backend = "sm120_packed_nvfp4"
            build_k2q_csr, _quantize_kv, sparse_atten_packed_func = _load_msa_nvfp4_packed_backend()
        elif kv_precision == "fp8" and use_packed_fp8_proj:
            self.last_msa_backend = "sm120_packed_fp8_triton"
            build_k2q_csr, sparse_atten_fp8_packed_func = _load_msa_fp8_packed_backend()
        elif kv_precision == "nvfp4":
            self.last_msa_backend = "sm120_nvfp4_train"
            build_k2q_csr, sparse_atten_func = _load_msa_nvfp4_train_backend()
        else:
            self.last_msa_backend = "sm120_sparse_default"
            build_k2q_csr, sparse_atten_func = _load_msa_sparse_backend()
        os.environ.setdefault("FMHA_SM120_BACKEND", "triton")
        os.environ.setdefault("FMHA_SM120_TRITON_STRICT", "1")
        os.environ.setdefault("FMHA_SM120_BACKWARD", "triton")
        os.environ.setdefault("FMHA_SM120_TRITON_MODE", "two_phase")
        if kv_precision == "nvfp4":
            os.environ.setdefault("FMHA_SM120_NVFP4_MODE", "csr")

        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        total_tokens = batch * seq_len
        total_rows = batch * num_blocks
        q_flat = q.reshape(total_tokens, self.n_q_heads, self.head_dim).contiguous()
        k_weight, v_weight = self._kv_weights()
        if kv_precision == "nvfp4" and use_packed_nvfp4_proj:
            if self.rope is not None:
                cos = self.rope._cos[:seq_len].to(device=x.device, dtype=x.dtype)
                sin = self.rope._sin[:seq_len].to(device=x.device, dtype=x.dtype)
            else:
                cos = torch.empty(0, device=x.device, dtype=x.dtype)
                sin = torch.empty(0, device=x.device, dtype=x.dtype)
            (
                k_stub,
                v_stub,
                k_packed,
                v_packed,
                k_scale_128x4,
                v_scale_128x4,
                k_global_scale,
                v_global_scale,
            ) = _Nvfp4PackedKvProjection.apply(
                kv_src,
                k_weight,
                v_weight,
                cos,
                sin,
                self.n_kv_heads,
                self.head_dim,
                self.rope is not None,
            )
        elif kv_precision == "fp8" and use_packed_fp8_proj:
            if self.rope is not None:
                cos = self.rope._cos[:seq_len].to(device=x.device, dtype=x.dtype)
                sin = self.rope._sin[:seq_len].to(device=x.device, dtype=x.dtype)
            else:
                cos = torch.empty(0, device=x.device, dtype=x.dtype)
                sin = torch.empty(0, device=x.device, dtype=x.dtype)
            if use_qstat:
                (
                    k_stub,
                    v_stub,
                    k_fp8_u8,
                    v_fp8_u8,
                    k_fp8_scale,
                    v_fp8_scale,
                ) = _Fp8ScaledPackedKvProjection.apply(
                    kv_src,
                    k_weight,
                    v_weight,
                    cos,
                    sin,
                    self.n_kv_heads,
                    self.head_dim,
                    self.rope is not None,
                )
            else:
                k_stub, v_stub, k_fp8_u8, v_fp8_u8 = _Fp8PackedKvProjection.apply(
                    kv_src,
                    k_weight,
                    v_weight,
                    cos,
                    sin,
                    self.n_kv_heads,
                    self.head_dim,
                    self.rope is not None,
                )
        else:
            if k is None or v is None:
                raise RuntimeError("internal MSA error: dense K/V missing for non-packed path")
            k_flat = k.reshape(total_tokens, self.n_kv_heads, self.head_dim).contiguous()
            v_flat = v.reshape(total_tokens, self.n_kv_heads, self.head_dim).contiguous()
        # Only the sparse_atten_func branches (nvfp4-non-packed / default bf16) consume
        # `schedule`; the qstat and packed-K/V kernels ignore it. Requesting it triggers
        # run_build_k2q_csr_with_schedule, which raises CUDA "invalid resource handle" on
        # this stack — so skip it unless a sparse_atten_func branch will actually use it.
        _need_schedule = (
            (not use_qstat)
            and not (kv_precision == "nvfp4" and use_packed_nvfp4_proj)
            and not (kv_precision == "fp8" and use_packed_fp8_proj)
        )
        if os.environ.get("MESH_DEBUG_K2Q"):
            print(
                f"[k2q] q2k={tuple(q2k.shape)} {q2k.dtype} contig={q2k.is_contiguous()} "
                f"dev={q2k.device} min={int(q2k.min())} max={int(q2k.max())} "
                f"cu={cu.tolist()} cu_dev={cu.device} total_k={total_tokens} "
                f"total_rows={total_rows} qhead_per_kv={self.n_groups} blk={self.block_size} "
                f"topk={self.sparse_topk} need_sched={_need_schedule}",
                flush=True,
            )
            torch.cuda.synchronize()
        _csr = build_k2q_csr(
            q2k,
            cu,
            cu,
            self.block_size,
            total_k=total_tokens,
            max_seqlen_k=max_len,
            max_seqlen_q=max_len,
            total_rows=total_rows,
            qhead_per_kv=self.n_groups,
            return_schedule=_need_schedule,
        )
        if _need_schedule:
            row_ptr, q_indices, schedule = _csr
        else:
            row_ptr, q_indices = _csr
            schedule = None
        if use_qstat and kv_precision == "bf16":
            attn_out = qstat_mod.sparse_attention_qstat(
                q_flat,
                k_flat,
                v_flat,
                q2k,
                row_ptr,
                q_indices,
                topk=self.sparse_topk,
                blk_kv=self.block_size,
                softmax_scale=self.head_dim**-0.5,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
            )
        elif use_qstat and kv_precision == "fp8":
            attn_out = qstat_mod.sparse_attention_qstat_fp8(
                q_flat,
                k_stub,
                v_stub,
                k_fp8_u8,
                v_fp8_u8,
                k_fp8_scale,
                v_fp8_scale,
                q2k,
                row_ptr,
                q_indices,
                topk=self.sparse_topk,
                blk_kv=self.block_size,
                softmax_scale=self.head_dim**-0.5,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
            )
        elif kv_precision == "nvfp4" and use_packed_nvfp4_proj:
            attn_out = sparse_atten_packed_func(
                q_flat,
                k_stub,
                v_stub,
                k_packed,
                v_packed,
                k_scale_128x4,
                v_scale_128x4,
                k_global_scale,
                v_global_scale,
                row_ptr,
                q_indices,
                q2k_indices=q2k,
                topk=self.sparse_topk,
                blk_kv=self.block_size,
                causal=True,
                softmax_scale=self.head_dim**-0.5,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                page_table=None,
            )
        elif kv_precision == "fp8" and use_packed_fp8_proj:
            attn_out = sparse_atten_fp8_packed_func(
                q_flat,
                k_stub,
                v_stub,
                k_fp8_u8,
                v_fp8_u8,
                row_ptr,
                q_indices,
                q2k_indices=q2k,
                topk=self.sparse_topk,
                blk_kv=self.block_size,
                causal=True,
                softmax_scale=self.head_dim**-0.5,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                page_table=None,
            )
        elif kv_precision == "nvfp4":
            attn_out = sparse_atten_func(
                q_flat,
                k_flat,
                v_flat,
                row_ptr,
                q_indices,
                self.sparse_topk,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                blk_kv=self.block_size,
                causal=True,
                return_softmax_lse=False,
                partial_dtype=torch.bfloat16,
                schedule=schedule,
                q2k_indices=q2k,
            )
        else:
            attn_out = sparse_atten_func(
                q_flat,
                k_flat,
                v_flat,
                row_ptr,
                q_indices,
                self.sparse_topk,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                blk_kv=self.block_size,
                causal=True,
                return_softmax_lse=False,
                partial_dtype=torch.bfloat16,
                schedule=schedule,
                q2k_indices=q2k,
            )
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        attn_out = attn_out.reshape(batch, seq_len, -1)
        return residual + self.o_proj(attn_out)

    def _kv_source(self, x: torch.Tensor) -> torch.Tensor:
        """Return the tensor K/V are projected from: hidden states or KV latent."""
        if self.kv_latent_dim:
            return self.kv_latent_norm(self.kv_down_proj(x))
        return x

    def _kv_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kv_latent_dim:
            return self.k_up_proj.weight, self.v_up_proj.weight
        return self.k_proj.weight, self.v_proj.weight

    def _project_k(self, kv_src: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = kv_src.shape
        k_weight, _ = self._kv_weights()
        return msa_linear(kv_src, k_weight).view(
            batch, seq_len, self.n_kv_heads, self.head_dim
        )

    def _project_kv(self, kv_src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = kv_src.shape
        k_weight, v_weight = self._kv_weights()
        k, v = msa_linear_pair(kv_src, k_weight, v_weight)
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        return k, v

    def _index_projections(
        self, x: torch.Tensor, *, shadow: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached-input index-branch Q/K tensors.

        The detach is semantically important: the auxiliary index KL trains the
        index branch, not the main backbone representation.

        In bundle mode the default (``shadow=False``) path reads the installed
        ACTIVE factors (what every box selects with); ``shadow=True`` reads the
        trainable params (what the aux loss trains and a leader publishes).
        """
        x_index = x.detach()
        if self.indexer_bundle_mode and not shadow:
            q_index = F.linear(
                F.linear(x_index, self.index_q_down_active), self.index_q_up_active
            ).view(x.shape[0], x.shape[1], self.n_kv_heads, self.head_dim)
            k_index = F.linear(
                F.linear(x_index, self.index_k_down_active), self.index_k_up_active
            ).view(x.shape[0], x.shape[1], 1, self.head_dim)
            return q_index, k_index
        q_index = self.index_q_up(self.index_q_down(x_index)).view(
            x.shape[0], x.shape[1], self.n_kv_heads, self.head_dim
        )
        k_index = self.index_k_up(self.index_k_down(x_index)).view(
            x.shape[0], x.shape[1], 1, self.head_dim
        )
        return q_index, k_index

    _INDEXER_FACTORS = ("index_q_down", "index_q_up", "index_k_down", "index_k_up")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        active_keys = [prefix + name + "_active" for name in self._INDEXER_FACTORS]
        present = [key in state_dict for key in active_keys]
        if any(present) and not all(present):
            error_msgs.append(prefix + "partial ACTIVE indexer checkpoint")
        if not any(present):
            valid = state_dict.get(prefix + '_indexer_active_valid')
            if valid is not None and bool(valid.item()):
                error_msgs.append(prefix + 'valid ACTIVE metadata without factor buffers')
            # Legacy checkpoints saved only shadow parameters. Seed ACTIVE from
            # the loaded shadow, not the new instance's random initialization.
            for name, key in zip(self._INDEXER_FACTORS, active_keys):
                state_dict[key] = state_dict.get(
                    prefix + name + ".weight", getattr(self, name).weight.detach()
                ).clone()
        for name, default in (("_indexer_active_valid", False),
                              ("_indexer_active_term", -1), ("_indexer_active_step", -1)):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = torch.full_like(getattr(self, name), default)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def set_indexer_bundle_mode(self, enabled: bool) -> None:
        """Flip leader-exact bundle mode. Enabling seeds the active copy from
        the current params so selection is continuous until the first bundle
        lands; disabling returns selection to the trainable params."""
        enabled = bool(enabled)
        if enabled and not self.indexer_bundle_mode and not bool(self._indexer_active_valid.item()):
            for name in self._INDEXER_FACTORS:
                getattr(self, f"{name}_active").copy_(getattr(self, name).weight)
        self._indexer_active_valid.fill_(enabled)
        self.indexer_bundle_mode = enabled

    @torch.no_grad()
    def install_indexer_factors(
        self, factors: dict, *, reset_shadow: bool
    ) -> None:
        """Install a published bundle: active copy always; the trainable
        shadow too when ``reset_shadow`` (followers, bounding private drift)."""
        for name in self._INDEXER_FACTORS:
            src = factors[name]
            dst = getattr(self, f"{name}_active")
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(
                    f"{name}: bundle shape {tuple(src.shape)} != {tuple(dst.shape)}"
                )
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            if reset_shadow:
                getattr(self, name).weight.copy_(dst)

    @torch.no_grad()
    def export_indexer_factors(self, *, shadow: bool = True) -> dict:
        """The four factors as a name -> tensor dict (shadow = trainable
        params, what a leader publishes; else the installed active copy)."""
        out = {}
        for name in self._INDEXER_FACTORS:
            src = getattr(self, name).weight if shadow else getattr(self, f"{name}_active")
            out[name] = src.detach()
        return out

    def _dense_main_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        if doc_context.current("attn") is not None:
            if q.is_cuda:
                mask = flex_doc_window_mask(device=q.device, seq_len=q.shape[1],
                    window=q.shape[1], doc_start=doc_context.current("attn"))
                out = _run_compiled_flex_attention(q_t, k_t, v_t, block_mask=mask, enable_gqa=True)
            else:
                out = F.scaled_dot_product_attention(q_t, k_t, v_t,
                    attn_mask=_doc_sdpa_mask(doc_context.current("attn")), enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, enable_gqa=True)
        return out.transpose(1, 2).contiguous()

    def _build_q2k_indices(self, q_index: torch.Tensor, k_index: torch.Tensor) -> torch.Tensor:
        """Build causal q->KV-block selections from the learned index branch."""
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        if q_index.is_cuda and os.environ.get("MSA_USE_FP4_INDEXER", "0") == "1":
            return self._build_q2k_indices_fp4(q_index, k_index)
        if q_index.is_cuda and HAS_TRITON and os.environ.get("MSA_USE_TRITON_SELECTOR", "0") == "1":
            return self._build_q2k_indices_triton(q_index, k_index)
        if q_index.is_cuda and os.environ.get("MSA_USE_PROXY_SELECTOR", "0") == "1":
            return self._build_q2k_indices_proxy_backend(q_index, k_index)
        return self._build_q2k_indices_torch(q_index, k_index)

    def _build_q2k_indices_fp4(self, q_index: torch.Tensor, k_index: torch.Tensor) -> torch.Tensor:
        """Build q2k via the MSA fork's native FP4 (MXFP4) block-score indexer.

        The fork kernel returns unscaled per-page max dot scores; top-k is
        scale-invariant, so selection matches the bf16 einsum up to FP4
        quantization (acceptance gate: >=99% top-k overlap).  Top-k semantics
        (any sparse_topk, per-query forced local blocks, -1 tail, ascending)
        stay OURS — only the expensive no-grad scoring pass is delegated.
        """
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        fp4_indexer_block_scores, quantize_mxfp4, fp4_indexer_topk = _load_msa_fp4_indexer_backend()
        if HAS_TRITON and os.environ.get("MESH_FUSED_MXFP4", "1") == "1":
            quantize_mxfp4 = _fused_quantize_mxfp4
        batch, seq_len, n_heads, head_dim = q_index.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        actual_topk = min(self.sparse_topk, num_blocks)
        device = q_index.device

        q = q_index.detach().reshape(batch * seq_len, n_heads, head_dim)
        q_fp4, q_scale = quantize_mxfp4(q)
        # Index K is MQA-compressed [B, S, 1, D]; page it into 128-token tiles.
        pad = num_blocks * self.block_size - seq_len
        k = k_index.detach()
        if pad:
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
        k_pages = k.reshape(batch * num_blocks, self.block_size, 1, head_dim).permute(
            0, 2, 1, 3
        )  # [pages, Hk=1, 128, D]
        k_fp4, k_scale = quantize_mxfp4(k_pages.contiguous())

        arange_b = torch.arange(batch + 1, device=device, dtype=torch.int32)
        cu = arange_b * seq_len
        cu_pages = arange_b * num_blocks
        kv_indices = torch.arange(batch * num_blocks, device=device, dtype=torch.int32)

        use_fused = (
            fp4_indexer_topk is not None and os.environ.get("MSA_FP4_FUSED_TOPK", "1") == "1"
        )
        if use_fused:
            # Fused scoring+selection: no score tensor, no permute, no separate
            # topk/forcing/assembly chain — the kernel emits the q2k contract.
            q2k = fp4_indexer_topk(
                q_fp4,
                k_fp4,
                q_scale,
                k_scale,
                cu,
                cu,
                cu_pages,
                topk=self.sparse_topk,
                max_seqlen_q=seq_len,
                max_seqlen_k=seq_len,
                kv_indices=kv_indices,
                fp4_format="mxfp4",
                causal=True,
                scale_layout="public",
                force_diagonal_blocks=max(1, int(self.force_local_blocks)),
            ).contiguous()
            self._maybe_audit_fp4_q2k(q2k, q_index, k_index)
            return q2k

        scores = fp4_indexer_block_scores(
            q_fp4,
            k_fp4,
            q_scale,
            k_scale,
            cu,
            cu,
            cu_pages,
            max_seqlen_q=seq_len,
            max_seqlen_k=seq_len,
            kv_indices=kv_indices,
            fp4_format="mxfp4",
            causal=True,
            scale_layout="public",
        )  # [Hq, num_blocks, batch*seq_len] fp32, -inf outside causal range
        scores = (
            scores.view(n_heads, num_blocks, batch, seq_len).permute(2, 0, 3, 1).contiguous()
        )  # [B, H, S, N]

        top_vals, top_idx = torch.topk(scores, k=actual_topk, dim=-1)
        top_idx = torch.where(top_vals.isfinite(), top_idx, -torch.ones_like(top_idx))
        positions = torch.arange(seq_len, device=device)
        selected = self._force_local_blocks(top_idx.to(torch.int64), positions)

        q2k = torch.full(
            (self.n_kv_heads, batch * seq_len, self.sparse_topk),
            -1,
            dtype=torch.int32,
            device=device,
        )
        q2k[:, :, :actual_topk] = (
            selected.permute(1, 0, 2, 3)
            .reshape(self.n_kv_heads, batch * seq_len, actual_topk)
            .to(torch.int32)
        )
        sort_key = torch.where(q2k < 0, torch.full_like(q2k, num_blocks), q2k)
        order = sort_key.argsort(dim=-1)
        q2k = q2k.gather(-1, order).contiguous()

        self._maybe_audit_fp4_q2k(q2k, q_index, k_index)
        return q2k

    def _maybe_audit_fp4_q2k(
        self, q2k: torch.Tensor, q_index: torch.Tensor, k_index: torch.Tensor
    ) -> None:
        """Compare fp4 selection vs the bf16 einsum reference (set overlap)."""
        audit_every = int(os.environ.get("MSA_FP4_INDEXER_AUDIT_EVERY", "0"))
        if audit_every <= 0:
            return
        self._fp4_audit_counter = getattr(self, "_fp4_audit_counter", 0) + 1
        if self._fp4_audit_counter % audit_every != 0:
            return
        ref = self._build_q2k_indices_torch(q_index, k_index)
        a = q2k.long()  # [H, T, topk], ascending, -1 tail
        b = ref.long()
        # Set overlap per row (slot-wise comparison would understate: one
        # inserted block shifts every later slot).
        member = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1)
        valid = a >= 0
        agree = (member & valid).sum().item()
        total = valid.sum().item()
        overlap = agree / max(total, 1)
        print(
            f"[fp4-indexer-audit] set_overlap={overlap:.4f} "
            f"({agree}/{total} selected blocks, call {self._fp4_audit_counter})",
            flush=True,
        )

    def _build_q2k_indices_triton(
        self, q_index: torch.Tensor, k_index: torch.Tensor
    ) -> torch.Tensor:
        """Build q2k with an SM120-friendly tiled proxy score kernel."""
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        if not HAS_TRITON:
            raise RuntimeError("MSA Triton selector requested, but triton is unavailable")
        batch, seq_len, _, _ = q_index.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        actual_topk = min(self.sparse_topk, num_blocks)
        block_q = int(os.environ.get("MSA_TRITON_SELECTOR_BLOCK_Q", "16"))
        q = q_index.detach().contiguous()
        # The index key branch is MQA-compressed: [B, S, 1, D].
        k = k_index.detach().contiguous().view(batch, seq_len, self.head_dim)
        scores = torch.empty(
            (batch, self.n_kv_heads, seq_len, num_blocks),
            dtype=torch.float32,
            device=q_index.device,
        )
        grid = (
            batch * self.n_kv_heads,
            triton.cdiv(seq_len, block_q),
            num_blocks,
        )
        _msa_index_block_max_kernel[grid](
            q,
            k,
            scores,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
            self.block_size,
            num_blocks,
            self.head_dim**-0.5,
            block_q,
            num_warps=4,
        )
        top_vals, top_idx = torch.topk(scores, k=actual_topk, dim=-1)
        top_idx = torch.where(top_vals.isfinite(), top_idx, -torch.ones_like(top_idx))
        positions = torch.arange(seq_len, device=q_index.device)
        selected = self._force_local_blocks(top_idx.to(torch.int64), positions)

        q2k = torch.full(
            (self.n_kv_heads, batch * seq_len, self.sparse_topk),
            -1,
            dtype=torch.int32,
            device=q_index.device,
        )
        q2k[:, :, :actual_topk] = (
            selected.permute(1, 0, 2, 3)
            .reshape(self.n_kv_heads, batch * seq_len, actual_topk)
            .to(torch.int32)
        )
        sort_key = torch.where(q2k < 0, torch.full_like(q2k, num_blocks), q2k)
        order = sort_key.argsort(dim=-1)
        return q2k.gather(-1, order).contiguous()

    def _build_q2k_indices_proxy_backend(
        self, q_index: torch.Tensor, k_index: torch.Tensor
    ) -> torch.Tensor:
        """Build q2k via MiniMax proxy max-score + sparse_topk_select."""
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        batch, seq_len, _, _ = q_index.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        pad = num_blocks * self.block_size - seq_len
        if pad:
            k_pad = F.pad(k_index.detach(), (0, 0, 0, 0, 0, pad))
        else:
            k_pad = k_index.detach()
        k_pages = (
            k_pad.view(batch, num_blocks, self.block_size, 1, self.head_dim)
            .reshape(batch * num_blocks, self.block_size, 1, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        q_flat = (
            q_index.detach().reshape(batch * seq_len, self.n_kv_heads, self.head_dim).contiguous()
        )
        qo_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=q_index.device)
        kv_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=q_index.device)
        kv_indices = torch.arange(batch * num_blocks, dtype=torch.int32, device=q_index.device)
        fmha_sm100, fmha_sm100_plan, sparse_topk_select = _load_msa_proxy_backend()
        plan = fmha_sm100_plan(
            qo_lens,
            kv_lens,
            self.n_kv_heads,
            num_kv_heads=1,
            causal=True,
            page_size=self.block_size,
            output_maxscore=True,
        )
        _out, max_score = fmha_sm100(
            q_flat,
            k_pages,
            k_pages,
            plan,
            sm_scale=1.0 / math.sqrt(self.head_dim),
            kv_indices=kv_indices,
            output_o=False,
            output_maxscore=True,
        )
        if max_score is None:
            raise RuntimeError("MiniMax MSA proxy backend did not return max_score")
        topk = min(self.sparse_topk, num_blocks)
        block_indexes = sparse_topk_select(max_score.contiguous(), topk, num_valid_pages=num_blocks)
        # MiniMax returns (total_q, proxy_q_heads, topk).  The proxy query heads
        # are the real KV heads, which is exactly our CSR q2k head dimension.
        selected = block_indexes.to(torch.int64).view(batch, seq_len, self.n_kv_heads, topk)
        selected = selected.permute(0, 2, 1, 3).contiguous()
        positions = torch.arange(seq_len, device=q_index.device)
        selected = self._force_local_blocks(selected, positions)
        q2k = torch.full(
            (self.n_kv_heads, batch * seq_len, self.sparse_topk),
            -1,
            dtype=torch.int32,
            device=q_index.device,
        )
        q2k[:, :, :topk] = (
            selected.permute(1, 0, 2, 3)
            .reshape(self.n_kv_heads, batch * seq_len, topk)
            .to(torch.int32)
        )
        sort_key = torch.where(q2k < 0, torch.full_like(q2k, num_blocks), q2k)
        order = sort_key.argsort(dim=-1)
        return q2k.gather(-1, order).contiguous()

    def _build_q2k_indices_torch(
        self, q_index: torch.Tensor, k_index: torch.Tensor
    ) -> torch.Tensor:
        """Torch reference q2k builder used for tests and CPU fallback."""
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        batch, seq_len, _, _ = q_index.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        actual_topk = min(self.sparse_topk, num_blocks)
        with torch.no_grad():
            selected_rows = []
            positions_all = torch.arange(seq_len, device=q_index.device)
            for start in range(0, seq_len, self.index_query_chunk):
                end = min(seq_len, start + self.index_query_chunk)
                positions = positions_all[start:end]
                scores = self._index_block_scores_for_positions(
                    q_index.detach(), k_index.detach(), positions
                )
                selected = self._select_topk_with_local(scores, positions, num_blocks)
                selected_rows.append(selected)
            top_idx = torch.cat(selected_rows, dim=2)

            q2k = torch.full(
                (self.n_kv_heads, batch * seq_len, self.sparse_topk),
                -1,
                dtype=torch.int32,
                device=q_index.device,
            )
            selected = top_idx.permute(1, 0, 2, 3).reshape(
                self.n_kv_heads, batch * seq_len, actual_topk
            )
            q2k[:, :, :actual_topk] = selected.to(torch.int32)
            sort_key = torch.where(
                q2k < 0,
                torch.full_like(q2k, num_blocks),
                q2k,
            )
            order = sort_key.argsort(dim=-1)
            q2k = q2k.gather(-1, order)
        return q2k.contiguous()

    def _select_topk_with_local(
        self, scores: torch.Tensor, positions: torch.Tensor, num_blocks: int
    ) -> torch.Tensor:
        """Select top-k blocks and force causal local blocks into each row."""
        actual_topk = min(self.sparse_topk, num_blocks)
        top_vals, top_idx = torch.topk(scores, k=actual_topk, dim=-1)
        valid = top_vals > (torch.finfo(top_vals.dtype).min / 2)
        top_idx = torch.where(top_vals.isfinite() & valid, top_idx, -torch.ones_like(top_idx))
        return self._force_local_blocks(top_idx.to(torch.int64), positions)

    def _force_local_blocks(self, top_idx: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Ensure current/near-local causal blocks are retained in selections.

        Slots holding already-forced blocks are protected so a later offset
        can never evict an earlier forced block (or a naturally-selected one
        that satisfied a previous offset).  Missing forced blocks fill the
        last unprotected slot, which holds the weakest (or padded -1) entry.
        """
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: sparse MSA has no document mask; run MSA dense")
        actual_topk = top_idx.shape[-1]
        n_forced = min(self.force_local_blocks, actual_topk)
        local = torch.div(positions, self.block_size, rounding_mode="floor")
        protected = torch.zeros_like(top_idx, dtype=torch.bool)
        slot_rank = torch.arange(actual_topk, device=top_idx.device).expand_as(top_idx)
        for offset in range(n_forced):
            forced = (local - offset).clamp_min(0)
            forced = forced.view(1, 1, -1, 1).expand(top_idx.shape[0], top_idx.shape[1], -1, 1)
            present = top_idx == forced
            protected = protected | present
            has_forced = present.any(dim=-1, keepdim=True)
            cand = torch.where(protected, torch.full_like(slot_rank, -1), slot_rank)
            fill = cand.argmax(dim=-1, keepdim=True)
            current = top_idx.gather(-1, fill)
            top_idx.scatter_(-1, fill, torch.where(has_forced, current, forced))
            protected.scatter_(-1, fill, protected.gather(-1, fill) | ~has_forced)
        return top_idx.to(torch.int64)

    def _doc_block_scores(self, q, k, positions, starts, *, main):
        from mesh.model.index_score_tiles import _DocScoreGather
        # Relative blocks reproduce each document run alone, even when an EOS
        # falls inside a physical block. Match OFF's one-shot workspace unless
        # the long-context hook explicitly requests checkpointed query tiles.
        batch, length = q.shape[:2]
        blocks = (length + self.block_size - 1) // self.block_size
        selected = q.index_select(1, positions)
        if main:
            selected = selected.view(batch, -1, self.n_kv_heads, self.n_groups, self.head_dim).mean(dim=3)
            dots_full = torch.einsum("bqhd,bkhd->bhqk", selected, k)
        else:
            # _index_projections returns Q [B,L,n_kv_heads,D] and shared
            # K [B,L,1,D]; removing that singleton broadcasts K over Q heads,
            # just as the old bqhd,bqkhd einsum did after gathering keys.
            dots_full = torch.einsum("bqhd,bkd->bhqk", selected, k.squeeze(2))
        dots_full = dots_full * (self.head_dim ** -0.5)
        lower = starts.index_select(1, positions).long()
        offsets = torch.arange(blocks * self.block_size, device=q.device)
        key_pos = lower[..., None] + offsets
        valid = (key_pos <= positions[None, :, None]) & (key_pos < length)
        # Gather scores, never per-query key vectors. Wrapping invalid positions
        # avoids clamping all of them onto the last key in gather's backward.
        # For padded sequences a row repeats at most ceil(padded_length / length)
        # indices; all invalid contributions are zero after masking.
        # The wrapper reconstructs int64 stride-zero head indices in backward
        # from lower, saving neither the full scores nor the large index frame.
        dots = _DocScoreGather.apply(dots_full, lower, blocks * self.block_size)
        # Mask before amax saves this output; in-place masking avoids another
        # floating score tensor beyond the OFF workspace.
        dots.masked_fill_(~valid[:, None], torch.finfo(dots.dtype).min)
        return dots.reshape(batch, dots.shape[1], positions.numel(), blocks, self.block_size).amax(-1)

    def _index_block_scores_for_positions(
        self, q_index: torch.Tensor, k_index: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        starts = doc_context.current("attn")
        if starts is not None and _INDEX_SCORE_TILES_FN is None:
            return self._doc_block_scores(q_index, k_index, positions, starts, main=False)
        if _INDEX_SCORE_TILES_FN is not None:
            return _INDEX_SCORE_TILES_FN(self, q_index, k_index, positions,
                                         main=False, tile=_INDEX_SCORE_TILE)
        batch, seq_len, _, _ = q_index.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        pad = num_blocks * self.block_size - seq_len
        if pad:
            k_pad = F.pad(k_index, (0, 0, 0, 0, 0, pad))
        else:
            k_pad = k_index
        k_blocks = k_pad.view(batch, num_blocks, self.block_size, 1, self.head_dim)
        k_blocks = k_blocks.squeeze(3)
        q_sel = q_index.index_select(1, positions)
        dots = torch.einsum("bqhd,bnkd->bhqnk", q_sel, k_blocks)
        dots = dots * (self.head_dim**-0.5)
        key_pos = torch.arange(num_blocks, device=q_index.device).view(
            1, 1, 1, num_blocks, 1
        ) * self.block_size + torch.arange(self.block_size, device=q_index.device).view(
            1, 1, 1, 1, self.block_size
        )
        q_pos = positions.view(1, 1, -1, 1, 1)
        dots = dots.masked_fill(key_pos > q_pos, torch.finfo(dots.dtype).min)
        return dots.amax(dim=-1)

    def _main_block_scores_for_positions(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        starts = doc_context.current("attn")
        if starts is not None and _INDEX_SCORE_TILES_FN is None:
            return self._doc_block_scores(q, k, positions, starts, main=True)
        if _INDEX_SCORE_TILES_FN is not None:
            return _INDEX_SCORE_TILES_FN(self, q, k, positions,
                                         main=True, tile=_INDEX_SCORE_TILE)
        batch, seq_len, _, _ = q.shape
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        pad = num_blocks * self.block_size - seq_len
        if pad:
            # k is (batch, seq, n_kv_heads, head_dim): pad the SEQUENCE dim
            # (the 4-pair form padded the batch dim; unreachable at 4k where
            # seq_len is a multiple of the block, reached by packed documents).
            k_pad = F.pad(k, (0, 0, 0, 0, 0, pad))
        else:
            k_pad = k
        k_blocks = k_pad.view(batch, num_blocks, self.block_size, self.n_kv_heads, self.head_dim)
        q_group = q.view(batch, seq_len, self.n_kv_heads, self.n_groups, self.head_dim).mean(dim=3)
        q_sel = q_group.index_select(1, positions)
        dots = torch.einsum("bqhd,bnkhd->bhqnk", q_sel, k_blocks)
        dots = dots * (self.head_dim**-0.5)
        key_pos = torch.arange(num_blocks, device=q.device).view(
            1, 1, 1, num_blocks, 1
        ) * self.block_size + torch.arange(self.block_size, device=q.device).view(
            1, 1, 1, 1, self.block_size
        )
        q_pos = positions.view(1, 1, -1, 1, 1)
        dots = dots.masked_fill(key_pos > q_pos, torch.finfo(dots.dtype).min)
        return dots.amax(dim=-1)

    def _update_index_aux_loss(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_index: torch.Tensor,
        k_index: torch.Tensor,
    ) -> None:
        if self.index_loss_weight <= 0.0:
            return
        if not self._index_aux_due:
            return
        seq_len = q.shape[1]
        if self.index_loss_tokens <= 0 or self.index_loss_tokens >= seq_len:
            positions = torch.arange(seq_len, device=q.device)
        else:
            # Deterministic evenly spaced probes avoid adding RNG state coupling
            # between DDP ranks while still covering early/mid/late positions.
            positions = (
                torch.linspace(
                    0,
                    seq_len - 1,
                    steps=self.index_loss_tokens,
                    device=q.device,
                )
                .round()
                .to(torch.long)
            )
        main_scores = self._main_block_scores_for_positions(q.detach(), k.detach(), positions)
        index_scores = self._index_block_scores_for_positions(q_index, k_index, positions)
        # Root-cause knobs for the indexer objective.  Forward KL against a
        # live, sharpening target is unbounded in exactly the failure
        # direction and has a tracking phase-transition at small batch
        # (target motion outpaces indexer learning -> compounding error).
        # MESH_INDEX_KL_TAU (default 1.0): temperature on the TARGET —
        #   tau > 1 bounds the peakiness the indexer must match; selection
        #   only needs ranking fidelity, not calibrated sharpness.
        # MESH_INDEX_KL_MODE (default "kl"): "js" swaps in Jensen-Shannon,
        #   which is bounded by ln(2) BY CONSTRUCTION — the objective
        #   mathematically cannot run away.
        _tau = float(os.environ.get("MESH_INDEX_KL_TAU", "1.0"))
        target = torch.softmax(main_scores.float() / max(_tau, 1e-6), dim=-1)
        log_pred = torch.log_softmax(index_scores.float(), dim=-1)
        with torch.no_grad():
            pred_probs = log_pred.exp()
            log_target = target.clamp_min(1e-12).log()
            self.last_index_kl_normalized = (
                (target * (log_target - log_pred)).sum(dim=-1).mean().detach()
            )
            mixture = 0.5 * (target + pred_probs)
            log_mixture = mixture.clamp_min(1e-12).log()
            self.last_index_js = (
                0.5
                * (
                    (target * (log_target - log_mixture)).sum(dim=-1)
                    + (pred_probs * (log_pred - log_mixture)).sum(dim=-1)
                )
                .mean()
                .detach()
            )
            self.last_index_target_entropy = (
                -(target * log_target).sum(dim=-1).mean().detach()
            )
            self.last_index_pred_entropy = (
                -(pred_probs * log_pred).sum(dim=-1).mean().detach()
            )
            topk = min(self.sparse_topk, int(main_scores.shape[-1]))
            valid_queries = torch.div(
                positions, self.block_size, rounding_mode="floor"
            ).add(1) >= topk
            if doc_context.current("attn") is not None:
                relative = positions[None] - doc_context.current("attn").index_select(1, positions)
                valid_queries = (relative.div(self.block_size, rounding_mode="floor").add(1) >= topk)[:, None]
            if topk > 0:
                teacher_topk = main_scores.float().topk(topk, dim=-1).indices
                pred_topk = index_scores.float().topk(topk, dim=-1).indices
                overlap = (
                    pred_topk.unsqueeze(-1)
                    .eq(teacher_topk.unsqueeze(-2))
                    .any(dim=-1)
                    .float()
                    .sum(dim=-1)
                    .div(float(topk))
                )
                # Boolean indexing allocates a data-dependent output and cannot
                # participate in whole-microbatch CUDA graph capture. This
                # masked reduction is exactly the same mean over valid query
                # positions while retaining a static tensor shape.
                valid = valid_queries.to(dtype=overlap.dtype)
                leading = overlap.numel() // max(1, int(valid.numel()))
                denominator = valid.sum() * float(leading)
                recall_sum = (overlap * valid).sum()
                self.last_index_topk_recall = torch.where(
                    denominator > 0,
                    recall_sum / denominator.clamp_min(1.0),
                    torch.full_like(recall_sum, float("nan")),
                ).detach()
                selected_mass = target.gather(dim=-1, index=pred_topk).sum(dim=-1)
                mass_sum = (selected_mass * valid).sum()
                self.last_index_topk_mass = torch.where(
                    denominator > 0,
                    mass_sum / denominator.clamp_min(1.0),
                    torch.full_like(mass_sum, float("nan")),
                ).detach()
                self.record_sparse_readiness_observation(
                    recall=self.last_index_topk_recall,
                    selected_mass=self.last_index_topk_mass,
                )
        _mode = os.environ.get("MESH_INDEX_KL_MODE", "kl").strip().lower()
        normalized_kl = (target * (log_target - log_pred)).sum(dim=-1).mean()
        if _mode == "js":
            pred = log_pred.exp()
            m = 0.5 * (target + pred)
            log_m = m.clamp_min(1e-12).log()
            # Reduce the categorical divergence per query before averaging
            # query/head/batch axes. F.kl_div(..., reduction="batchmean") sums
            # those axes and is therefore not bounded by ln(2) for this tensor.
            kl = 0.5 * (
                (target * (log_target - log_m)).sum(dim=-1)
                + (pred * (log_pred - log_m)).sum(dim=-1)
            ).mean()
            # Keep the historical raw batchmean KL visible for telemetry.
            with torch.no_grad():
                self.last_index_kl = F.kl_div(log_pred, target, reduction="batchmean").detach()
        else:
            kl = normalized_kl
            # Preserve the historical metric while the optimized objective is
            # normalized per query and independent of probe/head count.
            self.last_index_kl = F.kl_div(
                log_pred, target, reduction="batchmean"
            ).detach()
        # MESH_INDEX_KL_CAP: hard ceiling on the normalized per-query
        # divergence entering the loss. The historical raw batchmean KL stays
        # telemetry-only. JS is inherently bounded by ln(2); KL mode retains
        # this explicit defense. Set to 0 to disable the cap.
        _cap = float(os.environ.get("MESH_INDEX_KL_CAP", "512"))
        if _cap > 0:
            kl = kl.clamp(max=_cap)
        self.last_aux_loss = kl * self.index_loss_weight

    def _torch_sparse_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q2k: torch.Tensor,
    ) -> torch.Tensor:
        """Small reference implementation for unit tests."""
        batch, seq_len, _, _ = q.shape
        out = torch.zeros_like(q)
        q_flat_offset = 0
        for b in range(batch):
            for t in range(seq_len):
                for qh in range(self.n_q_heads):
                    kvh = qh // self.n_groups
                    blocks = q2k[kvh, q_flat_offset + t]
                    token_indices: list[int] = []
                    for block in blocks.tolist():
                        if block < 0:
                            continue
                        start = int(block) * self.block_size
                        end = min(seq_len, start + self.block_size)
                        token_indices.extend(i for i in range(start, end) if i <= t)
                    if not token_indices:
                        continue
                    idx = torch.tensor(token_indices, device=q.device, dtype=torch.long)
                    kk = k[b, idx, kvh].float()
                    vv = v[b, idx, kvh].float()
                    scores = torch.matmul(q[b, t, qh].float(), kk.T) * (self.head_dim**-0.5)
                    probs = torch.softmax(scores, dim=-1)
                    out[b, t, qh] = torch.matmul(probs, vv).to(out.dtype)
            q_flat_offset += seq_len
        return out


class MLAAttentionLayer(_PinnedSlidingWindow, nn.Module):
    """Token-addressable global attention with latent K/V projection.

    This is the training-time form of MLA-style compressed KV: each token has a
    latent KV vector, and K/V heads are reconstructed from that latent for dense
    global attention.  It preserves token addressability; it does not
    downsample or summarize positions.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        kv_latent_dim: int,
        max_seq_len: int = 2048,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        sliding_window_size: Optional[int] = None,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_groups = n_q_heads // n_kv_heads
        self.kv_latent_dim = int(kv_latent_dim)
        self.sliding_window_size = sliding_window_size
        self.use_rope = bool(use_rope)

        from mesh.model.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.q_proj = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.kv_down_proj = nn.Linear(d_model, self.kv_latent_dim, bias=False)
        self.k_up_proj = nn.Linear(self.kv_latent_dim, n_kv_heads * head_dim, bias=False)
        self.v_up_proj = nn.Linear(self.kv_latent_dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, d_model, bias=False)
        self.rope = (
            RoPE(head_dim, max_seq_len=max_seq_len, base=rope_theta) if self.use_rope else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl,
                x,
                cu_seqlens,
                max_seqlen,
                attn_mask,
                use_reentrant=False,
            )
        return self._forward_impl(x, cu_seqlens, max_seqlen, attn_mask)

    def _forward_impl(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape

        q, kv_latent = shared_fp8_linears(x, (self.q_proj, self.kv_down_proj))
        q = q.view(batch, seq_len, self.n_q_heads, self.head_dim)
        k = self.k_up_proj(kv_latent).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_up_proj(kv_latent).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        if self.rope is not None:
            q = self.rope(q.transpose(1, 2)).transpose(1, 2)
            k = self.rope(k.transpose(1, 2)).transpose(1, 2)

        flex_sliding_requested = (
            self._sliding_window_active
            and os.environ.get("MESH_SWA_FLEX", "0") == "1"
        )
        if flex_sliding_requested:
            if not HAS_FLEX_ATTENTION:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 requires torch FlexAttention"
                )
            if cu_seqlens is not None:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 does not yet support packed variable-length "
                    "documents; a document-aware Flex block mask is required"
                )
            if attn_mask is not None:
                raise RuntimeError(
                    "MESH_SWA_FLEX=1 owns the sliding mask and cannot accept "
                    "an additional attention mask"
                )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if doc_context.current("attn") is not None:
                block_mask = flex_doc_window_mask(
                    device=x.device, seq_len=seq_len, window=self._flex_window_arg(),
                    doc_start=doc_context.current("attn"),
                    dynamic=self._flex_window_dynamic())
            elif self._flex_window_dynamic():
                block_mask = flex_live_window_mask(
                    device=x.device,
                    seq_len=seq_len,
                    window=self._flex_window_arg(),
                )
            else:
                block_mask = _flex_sliding_window_mask(
                    device=x.device,
                    seq_len=seq_len,
                    window=int(self.sliding_window_size),
                )
            attn_out = _run_compiled_flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(
                batch, seq_len, -1
            )
        elif doc_context.current("attn") is not None:
            doc_mask = _doc_sdpa_mask(doc_context.current("attn"), self.sliding_window_size)
            if attn_mask is not None:
                if attn_mask.dtype != torch.bool:
                    raise RuntimeError("docmask requires a boolean additional attention mask")
                doc_mask = doc_mask & attn_mask
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=doc_mask, enable_gqa=True,
            ).transpose(1, 2).contiguous().view(batch, seq_len, -1)
        elif cu_seqlens is not None and HAS_FLASH_VARLEN:
            q_flat = q.reshape(batch * seq_len, self.n_q_heads, self.head_dim)
            k_flat = k.reshape(batch * seq_len, self.n_kv_heads, self.head_dim)
            v_flat = v.reshape(batch * seq_len, self.n_kv_heads, self.head_dim)
            kwargs = {}
            if self.sliding_window_size is not None:
                if not FLASH_VARLEN_SUPPORTS_WINDOW:
                    raise RuntimeError(
                        "flash_attn_varlen_func does not support sliding window attention"
                    )
                kwargs["window_size"] = (int(self.sliding_window_size) - 1, 0)
            attn_out = flash_attn_varlen_func(
                q_flat,
                k_flat,
                v_flat,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=True,
                **kwargs,
            ).reshape(batch, seq_len, -1)
        elif self.sliding_window_size is not None and HAS_FLASH and FLASH_SUPPORTS_WINDOW:
            attn_out = flash_attn_func(
                q,
                k,
                v,
                causal=True,
                window_size=(int(self.sliding_window_size) - 1, 0),
            ).reshape(batch, seq_len, -1)
        elif HAS_FLASH and self.sliding_window_size is None:
            attn_out = flash_attn_func(q, k, v, causal=True).reshape(batch, seq_len, -1)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if self.sliding_window_size is not None and attn_mask is None:
                pos = torch.arange(seq_len, device=x.device)
                q_pos = pos[:, None]
                k_pos = pos[None, :]
                attn_mask = (k_pos <= q_pos) & (k_pos >= q_pos - int(self.sliding_window_size) + 1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=attn_mask is None,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)

        return residual + self.o_proj(attn_out)


class DSAAttentionLayer(nn.Module):
    """DeepSeek/GLM-style sparse MLA attention with optional IndexShare.

    A ``dsa_full`` layer computes hard top-k token indices with a lightweight
    indexer over the current hidden states, then runs token-addressable sparse
    MLA over the selected original K/V tokens.  A ``dsa_shared`` layer reuses
    the most recent full layer's indices while recomputing its own Q/K/V.

    This is the training/reference path.  It is chunked to avoid materializing
    full SxS attention scores, but it is not a fused production kernel.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        kv_latent_dim: int,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        index_chunk_size: int = 64,
        attention_chunk_size: int = 32,
        index_mode: str = "full",
        max_seq_len: int = 2048,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if index_mode not in {"full", "shared"}:
            raise ValueError("index_mode must be 'full' or 'shared'")
        if n_q_heads % n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if index_topk < 1:
            raise ValueError("index_topk must be >= 1")
        if index_chunk_size < 1 or attention_chunk_size < 1:
            raise ValueError("DSA chunk sizes must be >= 1")

        from mesh.model.hybrid import RMSNorm

        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.n_groups = self.n_q_heads // self.n_kv_heads
        self.kv_latent_dim = int(kv_latent_dim)
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.index_chunk_size = int(index_chunk_size)
        self.attention_chunk_size = int(attention_chunk_size)
        self.index_mode = index_mode
        self.use_rope = bool(use_rope)
        self._dsa_context: dict[str, torch.Tensor] | None = None

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.q_proj = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.kv_down_proj = nn.Linear(d_model, self.kv_latent_dim, bias=False)
        self.k_up_proj = nn.Linear(self.kv_latent_dim, n_kv_heads * head_dim, bias=False)
        self.v_up_proj = nn.Linear(self.kv_latent_dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, d_model, bias=False)

        self.index_q_proj = nn.Linear(d_model, self.index_n_heads * self.index_head_dim, bias=False)
        self.index_k_proj = nn.Linear(d_model, self.index_head_dim, bias=False)

        self.rope = (
            RoPE(head_dim, max_seq_len=max_seq_len, base=rope_theta) if self.use_rope else None
        )

    def set_index_context(self, context: dict[str, torch.Tensor] | None) -> None:
        self._dsa_context = context

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: this attention class has no document mask")
        if cu_seqlens is not None or max_seqlen is not None or attn_mask is not None:
            raise NotImplementedError(
                "DSAAttentionLayer currently supports unpacked causal batches only"
            )
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl,
                x,
                use_reentrant=False,
            )
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)
        batch, seq_len, _ = x_norm.shape

        q, kv_latent = shared_fp8_linears(x_norm, (self.q_proj, self.kv_down_proj))
        q = q.view(batch, seq_len, self.n_q_heads, self.head_dim)
        k = self.k_up_proj(kv_latent).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_up_proj(kv_latent).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        if self.rope is not None:
            q = self.rope(q.transpose(1, 2)).transpose(1, 2)
            k = self.rope(k.transpose(1, 2)).transpose(1, 2)

        indices = self._indices_for_forward(x_norm)
        out = self._sparse_attention(q, k, v, indices)
        return residual + self.o_proj(out)

    def _indices_for_forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        context = self._dsa_context
        cached = None if context is None else context.get("dsa_indices")
        if self.index_mode == "shared" and cached is not None:
            return cached.to(device=x_norm.device)

        indices = self._compute_indices(x_norm)
        if context is not None:
            context["dsa_indices"] = indices.to(dtype=torch.int32)
        return indices

    def _compute_indices(self, x_norm: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x_norm.shape
        q_idx = self.index_q_proj(x_norm).view(
            batch, seq_len, self.index_n_heads, self.index_head_dim
        )
        k_idx = self.index_k_proj(x_norm)
        positions = torch.arange(seq_len, device=x_norm.device)
        topk = min(int(self.index_topk), seq_len)
        chunks: list[torch.Tensor] = []
        scale = 1.0 / math.sqrt(float(self.index_head_dim))

        for start in range(0, seq_len, self.index_chunk_size):
            end = min(seq_len, start + self.index_chunk_size)
            scores = torch.zeros(
                batch,
                end - start,
                seq_len,
                device=x_norm.device,
                dtype=torch.float32,
            )
            q_chunk = q_idx[:, start:end]
            for h in range(self.index_n_heads):
                scores.add_(
                    torch.einsum(
                        "bqd,bsd->bqs",
                        q_chunk[:, :, h].float(),
                        k_idx.float(),
                    ),
                    alpha=scale / float(self.index_n_heads),
                )
            q_pos = positions[start:end].view(1, end - start, 1)
            k_pos = positions.view(1, 1, seq_len)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            idx = scores.topk(k=topk, dim=-1).indices
            chunks.append(idx.to(dtype=torch.int32))
        return torch.cat(chunks, dim=1)

    def _sparse_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, _, _ = q.shape
        topk = indices.shape[-1]
        device = q.device
        positions = torch.arange(seq_len, device=device)
        q_h = q.transpose(1, 2).contiguous()  # [B, Hq, S, D]
        k_h = k.repeat_interleave(self.n_groups, dim=2).transpose(1, 2).contiguous()
        v_h = v.repeat_interleave(self.n_groups, dim=2).transpose(1, 2).contiguous()
        out_chunks: list[torch.Tensor] = []
        scale = 1.0 / math.sqrt(float(self.head_dim))

        for start in range(0, seq_len, self.attention_chunk_size):
            end = min(seq_len, start + self.attention_chunk_size)
            idx = indices[:, start:end].to(device=device, dtype=torch.long)
            q_chunk = q_h[:, :, start:end, :]
            gather_idx = idx[:, None, :, :, None].expand(
                batch,
                self.n_q_heads,
                end - start,
                topk,
                self.head_dim,
            )
            k_src = k_h[:, :, None, :, :].expand(
                batch,
                self.n_q_heads,
                end - start,
                seq_len,
                self.head_dim,
            )
            v_src = v_h[:, :, None, :, :].expand_as(k_src)
            k_sel = torch.gather(k_src, dim=3, index=gather_idx)
            v_sel = torch.gather(v_src, dim=3, index=gather_idx)
            logits = torch.einsum("bhqd,bhqtd->bhqt", q_chunk, k_sel).float() * scale
            q_pos = positions[start:end].view(1, 1, end - start, 1)
            valid = idx[:, None, :, :] <= q_pos
            logits = logits.masked_fill(~valid, float("-inf"))
            attn = logits.softmax(dim=-1).to(dtype=q.dtype)
            out = torch.einsum("bhqt,bhqtd->bhqd", attn, v_sel)
            out_chunks.append(out.transpose(1, 2).reshape(batch, end - start, -1))
        return torch.cat(out_chunks, dim=1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class DeepSeekHCAAttentionLayer(nn.Module):
    """DeepSeek-V4-style compressed attention.

    This is the autograd-safe training form.  It mirrors the public V4
    inference structure: low-rank Q, shared KV MQA, learned gated compression
    over fixed-size token blocks, exact local-window attention, partial RoPE,
    grouped low-rank output projection, and either:

    * HCA: dense attention over heavily-compressed historical entries.
    * CSA: overlapping compressed entries selected per query by a lightning
      indexer.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        head_dim: int,
        compress_ratio: int = 128,
        local_window_size: int = 128,
        q_lora_rank: Optional[int] = None,
        o_lora_rank: Optional[int] = None,
        o_groups: int = 8,
        rope_head_dim: Optional[int] = None,
        max_seq_len: int = 2048,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
        use_tilelang: bool = True,
        compression_type: str = "hca",
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_topk: int = 512,
        index_chunk_size: int = 8192,
    ) -> None:
        super().__init__()
        if compression_type not in {"hca", "csa"}:
            raise ValueError("compression_type must be 'hca' or 'csa'")
        if compress_ratio < 1:
            raise ValueError("compress_ratio must be >= 1")
        if local_window_size < 1:
            raise ValueError("local_window_size must be >= 1")
        if n_q_heads % o_groups != 0:
            raise ValueError("n_q_heads must be divisible by o_groups")
        rope_dim = head_dim if rope_head_dim is None else int(rope_head_dim)
        if rope_dim < 0 or rope_dim > head_dim:
            raise ValueError("rope_head_dim must be in [0, head_dim]")
        if rope_dim % 2 != 0:
            raise ValueError("rope_head_dim must be even")

        from mesh.model.hybrid import RMSNorm

        self.d_model = int(d_model)
        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = 1
        self.head_dim = int(head_dim)
        self.compress_ratio = int(compress_ratio)
        self.local_window_size = int(local_window_size)
        self.rope_head_dim = rope_dim
        self.use_rope = bool(use_rope and rope_dim > 0)
        self.use_tilelang = bool(use_tilelang)
        self.compression_type = compression_type
        self.is_csa = compression_type == "csa"
        self.norm_eps = float(norm_eps)
        self.o_groups = int(o_groups)
        self.heads_per_group = self.n_q_heads // self.o_groups
        self.q_lora_rank = int(q_lora_rank or max(1, d_model // 4))
        self.o_lora_rank = int(o_lora_rank or max(1, d_model // max(1, o_groups)))
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.index_chunk_size = int(index_chunk_size)

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.attn_sink = nn.Parameter(torch.zeros(n_q_heads, dtype=torch.float32))
        self.q_down_proj = nn.Linear(d_model, self.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(self.q_lora_rank, eps=norm_eps)
        self.q_up_proj = nn.Linear(self.q_lora_rank, n_q_heads * head_dim, bias=False)

        self.raw_kv_proj = nn.Linear(d_model, head_dim, bias=False)
        self.raw_kv_norm = RMSNorm(head_dim, eps=norm_eps)
        compress_out_dim = 2 * head_dim if self.is_csa else head_dim
        self.compress_kv_proj = nn.Linear(d_model, compress_out_dim, bias=False)
        self.compress_gate_proj = nn.Linear(d_model, compress_out_dim, bias=False)
        self.compress_norm = RMSNorm(head_dim, eps=norm_eps)
        self.compress_ape = nn.Parameter(
            torch.zeros(compress_ratio, compress_out_dim, dtype=torch.float32)
        )
        if self.is_csa:
            self.index_kv_proj = nn.Linear(
                d_model,
                2 * self.index_head_dim,
                bias=False,
            )
            self.index_gate_proj = nn.Linear(
                d_model,
                2 * self.index_head_dim,
                bias=False,
            )
            self.index_q_proj = nn.Linear(
                self.q_lora_rank,
                self.index_n_heads * self.index_head_dim,
                bias=False,
            )
            self.index_weights_proj = nn.Linear(
                d_model,
                self.index_n_heads,
                bias=False,
            )
            self.index_norm = RMSNorm(self.index_head_dim, eps=norm_eps)
            self.index_ape = nn.Parameter(
                torch.zeros(
                    compress_ratio,
                    2 * self.index_head_dim,
                    dtype=torch.float32,
                )
            )
        else:
            self.index_kv_proj = None
            self.index_gate_proj = None
            self.index_q_proj = None
            self.index_weights_proj = None
            self.index_norm = None
            self.index_ape = None

        self.wo_a = nn.Parameter(
            torch.empty(
                self.o_groups,
                self.o_lora_rank,
                self.heads_per_group * head_dim,
            )
        )
        self.wo_b = nn.Linear(self.o_groups * self.o_lora_rank, d_model, bias=False)
        nn.init.xavier_uniform_(self.wo_a)

        self.rope = (
            RoPE(self.rope_head_dim, max_seq_len=max_seq_len, base=rope_theta)
            if self.use_rope
            else None
        )

    def _apply_partial_rope(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        if self.rope is None or self.rope_head_dim == 0:
            return x
        rd = self.rope_head_dim
        end = int(positions.max().item()) + 1 if positions.numel() else 0
        if end > self.rope._cos.shape[0]:
            self.rope._build_cache(end)
        cos = self.rope._cos[positions].to(device=x.device, dtype=x.dtype)
        sin = self.rope._sin[positions].to(device=x.device, dtype=x.dtype)
        if inverse:
            sin = -sin
        while cos.ndim < x[..., -rd:].ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        tail = x[..., -rd:]
        rotated = (tail * cos.repeat_interleave(2, dim=-1)) + (
            _rotate_half(tail) * sin.repeat_interleave(2, dim=-1)
        )
        return torch.cat([x[..., :-rd], rotated], dim=-1)

    def _compress_hca(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        ratio = self.compress_ratio
        n_blocks = seq_len // ratio
        if n_blocks == 0:
            empty = x.new_empty(batch, 0, self.head_dim)
            positions = torch.empty(0, device=x.device, dtype=torch.long)
            return empty, positions

        cutoff = n_blocks * ratio
        kv = self.compress_kv_proj(x[:, :cutoff]).view(batch, n_blocks, ratio, self.head_dim)
        gate = (
            self.compress_gate_proj(x[:, :cutoff])
            .float()
            .view(batch, n_blocks, ratio, self.head_dim)
        )
        gate = gate + self.compress_ape.to(device=x.device).view(1, 1, ratio, self.head_dim)
        kv = (kv.float() * gate.softmax(dim=2)).sum(dim=2).to(dtype=x.dtype)
        kv = self.compress_norm(kv)
        positions = torch.arange(0, cutoff, ratio, device=x.device, dtype=torch.long)
        kv = self._apply_partial_rope(kv, positions)
        return kv, positions

    def _compress_overlap(
        self,
        kv_proj: nn.Linear,
        gate_proj: nn.Linear,
        norm: nn.Module,
        ape: torch.Tensor,
        x: torch.Tensor,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        ratio = self.compress_ratio
        n_blocks = seq_len // ratio
        if n_blocks == 0:
            empty = x.new_empty(batch, 0, head_dim)
            positions = torch.empty(0, device=x.device, dtype=torch.long)
            return empty, positions

        cutoff = n_blocks * ratio
        kv = kv_proj(x[:, :cutoff]).view(batch, n_blocks, ratio, 2 * head_dim)
        gate = (
            gate_proj(x[:, :cutoff])
            .float()
            .view(
                batch,
                n_blocks,
                ratio,
                2 * head_dim,
            )
        )
        gate = gate + ape.to(device=x.device).view(1, 1, ratio, 2 * head_dim)

        merged_kv = kv.new_zeros(batch, n_blocks, 2 * ratio, head_dim)
        merged_gate = gate.new_full(
            (batch, n_blocks, 2 * ratio, head_dim),
            float("-inf"),
        )
        # Current-window Cb occupies the second half.
        merged_kv[:, :, ratio:] = kv[..., head_dim:]
        merged_gate[:, :, ratio:] = gate[..., head_dim:]
        # Previous-window Ca occupies the first half.  The first compressed
        # entry has no prior window in stateless prefill, so it remains masked.
        if n_blocks > 1:
            merged_kv[:, 1:, :ratio] = kv[:, :-1, :, :head_dim]
            merged_gate[:, 1:, :ratio] = gate[:, :-1, :, :head_dim]

        compressed = (
            (merged_kv.float() * merged_gate.softmax(dim=2, dtype=torch.float32))
            .sum(dim=2)
            .to(dtype=x.dtype)
        )
        compressed = norm(compressed)
        positions = torch.arange(
            0,
            cutoff,
            ratio,
            device=x.device,
            dtype=torch.long,
        )
        compressed = self._apply_partial_rope(compressed, positions)
        return compressed, positions

    def _compress_csa(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._compress_overlap(
            self.compress_kv_proj,
            self.compress_gate_proj,
            self.compress_norm,
            self.compress_ape,
            x,
            self.head_dim,
        )

    def _compress_indexer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.index_kv_proj is None
            or self.index_gate_proj is None
            or self.index_norm is None
            or self.index_ape is None
        ):
            raise RuntimeError("CSA indexer projections are not initialized")
        return self._compress_overlap(
            self.index_kv_proj,
            self.index_gate_proj,
            self.index_norm,
            self.index_ape,
            x,
            self.index_head_dim,
        )

    def _compress_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_csa:
            return self._compress_csa(x)
        return self._compress_hca(x)

    def _attention_mask(
        self,
        seq_len: int,
        n_compressed: int,
        device: torch.device,
    ) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device)
        q_pos = pos[:, None]
        k_pos = pos[None, :]
        raw_mask = (k_pos <= q_pos) & (k_pos >= q_pos - self.local_window_size + 1)
        if n_compressed == 0:
            return raw_mask
        comp = torch.arange(n_compressed, device=device)
        comp_visible = comp[None, :] < ((pos + 1) // self.compress_ratio)[:, None]
        return torch.cat([raw_mask, comp_visible], dim=-1)

    def _attention_indices(
        self,
        seq_len: int,
        n_compressed: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device)
        local_len = min(seq_len, self.local_window_size)
        local_offsets = torch.arange(local_len, device=device)
        raw = (pos[:, None] - self.local_window_size + 1).clamp_min(0) + local_offsets[None, :]
        raw_valid = raw <= pos[:, None]
        if n_compressed == 0:
            return raw, raw_valid
        comp = seq_len + torch.arange(n_compressed, device=device)
        comp = comp.view(1, n_compressed).expand(seq_len, n_compressed)
        comp_valid = torch.arange(n_compressed, device=device).view(1, n_compressed) < (
            (pos + 1) // self.compress_ratio
        ).view(seq_len, 1)
        return torch.cat([raw, comp], dim=-1), torch.cat(
            [raw_valid, comp_valid],
            dim=-1,
        )

    def _batched_attention_indices(
        self,
        seq_len: int,
        n_compressed: int,
        batch: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idxs, valid = self._attention_indices(seq_len, n_compressed, device)
        return (
            idxs.unsqueeze(0).expand(batch, -1, -1),
            valid.unsqueeze(0).expand(batch, -1, -1),
        )

    def _csa_compressed_indices(
        self,
        x: torch.Tensor,
        q_residual: torch.Tensor,
        compressed_index_kv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        compressed_len = compressed_index_kv.size(1)
        if compressed_len == 0:
            empty = torch.empty(batch, seq_len, 0, device=x.device, dtype=torch.long)
            return empty, empty.bool()
        if self.index_q_proj is None or self.index_weights_proj is None:
            raise RuntimeError("CSA indexer projections are not initialized")

        if positions is None:
            positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        q = self.index_q_proj(q_residual).view(
            batch,
            seq_len,
            self.index_n_heads,
            self.index_head_dim,
        )
        q = self._apply_partial_rope(q.transpose(1, 2), positions).transpose(1, 2)
        weights = self.index_weights_proj(x).float() * (self.index_n_heads**-0.5)
        causal_threshold = ((positions + 1) // self.compress_ratio).view(1, seq_len)
        top_k = min(max(0, self.index_topk), compressed_len)
        from mesh.model.deepseek_v4_streamed import csa_streaming_topk

        # The old path materialized [B,S,H_I,T] score tiles and OOMed at
        # realistic CSA settings.  Stream over both query and compressed-key
        # axes instead.  The score math and top-k merge are equivalent to the
        # materialized reference; hard top-k remains non-differentiable.
        query_chunk_size = 64 if self.training else 256
        max_key_chunk = 256 if self.training else self.index_chunk_size
        key_chunk_size = min(max(1, self.index_chunk_size), max_key_chunk)
        return csa_streaming_topk(
            q,
            compressed_index_kv,
            weights,
            top_k=top_k,
            causal_threshold=causal_threshold,
            score_scale=self.index_head_dim**-0.5,
            query_chunk_size=query_chunk_size,
            key_chunk_size=key_chunk_size,
        )

    def init_decode_cache(self) -> dict[str, object]:
        """Create a small Python decode cache for correctness tests/inference glue.

        This cache is intentionally simple and tensor-list based.  It validates
        the public DeepSeek V4 cache semantics before any production paged-cache
        optimization is attempted.
        """
        return {
            "pos": 0,
            "raw_kv": None,
            "comp_kv": None,
            "comp_index_kv": None,
            "comp_buf_kv": [],
            "comp_buf_gate": [],
            "index_buf_kv": [],
            "index_buf_gate": [],
            "csa_prev_kv": None,
            "csa_prev_gate": None,
            "csa_index_prev_kv": None,
            "csa_index_prev_gate": None,
        }

    @staticmethod
    def _append_cache(cache: dict[str, object], key: str, value: torch.Tensor) -> None:
        existing = cache[key]
        cache[key] = value if existing is None else torch.cat([existing, value], dim=1)

    def _maybe_emit_hca_decode_block(
        self,
        cache: dict[str, object],
        pos: int,
        x: torch.Tensor,
    ) -> None:
        gate_pos = pos % self.compress_ratio
        cache["comp_buf_kv"].append(self.compress_kv_proj(x))
        gate = self.compress_gate_proj(x).float() + self.compress_ape[gate_pos].to(
            device=x.device
        ).view(1, 1, self.head_dim)
        cache["comp_buf_gate"].append(gate)
        if len(cache["comp_buf_kv"]) != self.compress_ratio:
            return
        kv = torch.cat(cache["comp_buf_kv"], dim=1)
        gate = torch.cat(cache["comp_buf_gate"], dim=1)
        compressed = (kv.float() * gate.softmax(dim=1)).sum(dim=1, keepdim=True).to(dtype=x.dtype)
        compressed = self.compress_norm(compressed)
        block_pos = torch.tensor(
            [pos + 1 - self.compress_ratio],
            device=x.device,
            dtype=torch.long,
        )
        compressed = self._apply_partial_rope(compressed, block_pos)
        self._append_cache(cache, "comp_kv", compressed)
        cache["comp_buf_kv"].clear()
        cache["comp_buf_gate"].clear()

    def _maybe_emit_overlap_decode_block(
        self,
        cache: dict[str, object],
        pos: int,
        x: torch.Tensor,
        *,
        kv_proj: nn.Linear,
        gate_proj: nn.Linear,
        norm: nn.Module,
        ape: torch.Tensor,
        head_dim: int,
        out_key: str,
        buf_kv_key: str,
        buf_gate_key: str,
        prev_kv_key: str,
        prev_gate_key: str,
    ) -> None:
        gate_pos = pos % self.compress_ratio
        cache[buf_kv_key].append(kv_proj(x))
        gate = gate_proj(x).float() + ape[gate_pos].to(device=x.device).view(
            1,
            1,
            2 * head_dim,
        )
        cache[buf_gate_key].append(gate)
        if len(cache[buf_kv_key]) != self.compress_ratio:
            return
        kv = torch.cat(cache[buf_kv_key], dim=1)
        gate = torch.cat(cache[buf_gate_key], dim=1)
        batch = kv.size(0)
        merged_kv = kv.new_zeros(batch, 1, 2 * self.compress_ratio, head_dim)
        merged_gate = gate.new_full(
            (batch, 1, 2 * self.compress_ratio, head_dim),
            float("-inf"),
        )
        prior_kv = cache[prev_kv_key]
        prior_gate = cache[prev_gate_key]
        if prior_kv is not None and prior_gate is not None:
            merged_kv[:, 0, : self.compress_ratio] = prior_kv.to(merged_kv.dtype)
            merged_gate[:, 0, : self.compress_ratio] = prior_gate.to(merged_gate.dtype)
        merged_kv[:, 0, self.compress_ratio :] = kv[..., head_dim:]
        merged_gate[:, 0, self.compress_ratio :] = gate[..., head_dim:]
        compressed = (
            (merged_kv.float() * merged_gate.softmax(dim=2, dtype=torch.float32))
            .sum(dim=2)
            .to(dtype=x.dtype)
        )
        compressed = norm(compressed)
        block_pos = torch.tensor(
            [pos + 1 - self.compress_ratio],
            device=x.device,
            dtype=torch.long,
        )
        compressed = self._apply_partial_rope(compressed, block_pos)
        self._append_cache(cache, out_key, compressed)
        cache[prev_kv_key] = kv[..., :head_dim].detach()
        cache[prev_gate_key] = gate[..., :head_dim].detach()
        cache[buf_kv_key].clear()
        cache[buf_gate_key].clear()

    def forward_step(
        self,
        x: torch.Tensor,
        cache: dict[str, object],
    ) -> torch.Tensor:
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: HCA decode has no document mask")
        if x.size(1) != 1:
            raise ValueError("forward_step expects exactly one token")
        residual = x
        x = self.norm(x)
        batch = x.size(0)
        pos = int(cache["pos"])
        positions = torch.tensor([pos], device=x.device, dtype=torch.long)

        q_residual = self.q_norm(self.q_down_proj(x))
        q = self.q_up_proj(q_residual).view(
            batch,
            1,
            self.n_q_heads,
            self.head_dim,
        )
        q = q * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + self.norm_eps)
        q = q.to(dtype=x.dtype)
        q = self._apply_partial_rope(q.transpose(1, 2), positions).transpose(1, 2)

        raw_kv = self.raw_kv_norm(self.raw_kv_proj(x))
        raw_kv = self._apply_partial_rope(raw_kv, positions)
        self._append_cache(cache, "raw_kv", raw_kv)

        if self.is_csa:
            if (
                self.index_kv_proj is None
                or self.index_gate_proj is None
                or self.index_norm is None
                or self.index_ape is None
            ):
                raise RuntimeError("CSA indexer projections are not initialized")
            self._maybe_emit_overlap_decode_block(
                cache,
                pos,
                x,
                kv_proj=self.compress_kv_proj,
                gate_proj=self.compress_gate_proj,
                norm=self.compress_norm,
                ape=self.compress_ape,
                head_dim=self.head_dim,
                out_key="comp_kv",
                buf_kv_key="comp_buf_kv",
                buf_gate_key="comp_buf_gate",
                prev_kv_key="csa_prev_kv",
                prev_gate_key="csa_prev_gate",
            )
            self._maybe_emit_overlap_decode_block(
                cache,
                pos,
                x,
                kv_proj=self.index_kv_proj,
                gate_proj=self.index_gate_proj,
                norm=self.index_norm,
                ape=self.index_ape,
                head_dim=self.index_head_dim,
                out_key="comp_index_kv",
                buf_kv_key="index_buf_kv",
                buf_gate_key="index_buf_gate",
                prev_kv_key="csa_index_prev_kv",
                prev_gate_key="csa_index_prev_gate",
            )
        else:
            self._maybe_emit_hca_decode_block(cache, pos, x)

        raw_all = cache["raw_kv"]
        comp_all = cache["comp_kv"]
        raw_len = raw_all.size(1)
        local_start = max(0, pos - self.local_window_size + 1)
        local = torch.arange(local_start, pos + 1, device=x.device, dtype=torch.long)
        local = local.view(1, 1, -1).expand(batch, -1, -1)
        local_valid = torch.ones_like(local, dtype=torch.bool)

        if comp_all is None:
            topk_idxs, topk_valid = local, local_valid
            kv = raw_all
        elif self.is_csa:
            index_all = cache["comp_index_kv"]
            comp_topk, comp_valid = self._csa_compressed_indices(
                x,
                q_residual,
                index_all,
                positions=positions,
            )
            comp_topk = (comp_topk + raw_len).masked_fill(~comp_valid, -1)
            topk_idxs = torch.cat([local, comp_topk], dim=-1)
            topk_valid = torch.cat([local_valid, comp_valid], dim=-1)
            kv = torch.cat([raw_all, comp_all], dim=1)
        else:
            comp = raw_len + torch.arange(
                comp_all.size(1),
                device=x.device,
                dtype=torch.long,
            )
            comp = comp.view(1, 1, -1).expand(batch, -1, -1)
            comp_valid = torch.ones_like(comp, dtype=torch.bool)
            topk_idxs = torch.cat([local, comp], dim=-1)
            topk_valid = torch.cat([local_valid, comp_valid], dim=-1)
            kv = torch.cat([raw_all, comp_all], dim=1)

        gathered = kv[
            torch.arange(batch, device=x.device).view(batch, 1, 1),
            topk_idxs.clamp_min(0),
        ]
        scores = torch.einsum("bhtd,btkd->bhtk", q.transpose(1, 2), gathered)
        scores = scores * (self.head_dim**-0.5)
        scores = scores.masked_fill(
            ~topk_valid.unsqueeze(1),
            torch.finfo(scores.dtype).min,
        )
        sink = self.attn_sink.to(device=x.device, dtype=scores.dtype).view(
            1,
            self.n_q_heads,
            1,
            1,
        )
        scores = torch.cat(
            [scores, sink.expand(batch, self.n_q_heads, 1, 1)],
            dim=-1,
        )
        weights = scores.softmax(dim=-1)[..., :-1].to(dtype=x.dtype)
        attn_out = torch.einsum("bhtk,btkd->bhtd", weights, gathered)
        cache["pos"] = pos + 1
        return self._project_output(residual, positions, attn_out)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if doc_context.current("attn") is not None:
            raise RuntimeError("MESH_DOCMASK=1: this attention class has no document mask")
        if attn_mask is not None:
            raise NotImplementedError(
                "DeepSeekHCAAttentionLayer does not accept external masks; use "
                "cu_seqlens for packed documents so compression stays per-document."
            )
        if cu_seqlens is not None:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                return torch.utils.checkpoint.checkpoint(
                    self._forward_packed,
                    x,
                    cu_seqlens,
                    use_reentrant=False,
                )
            return self._forward_packed(x, cu_seqlens)
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl,
                x,
                use_reentrant=False,
            )
        return self._forward_impl(x)

    def _forward_packed(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        flat = x.reshape(batch * seq_len, d_model)
        bounds = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        pieces = []
        last = 0
        for start, end in zip(bounds, bounds[1:]):
            if start > last:
                pieces.append(flat[last:start])
            if end > start:
                pieces.append(self._forward_impl(flat[start:end].unsqueeze(0)).squeeze(0))
            last = end
        if last < flat.size(0):
            pieces.append(flat[last:])
        return torch.cat(pieces, dim=0).view_as(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

        q_residual = self.q_norm(self.q_down_proj(x))
        q = self.q_up_proj(q_residual).view(batch, seq_len, self.n_q_heads, self.head_dim)
        q = q * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + self.norm_eps)
        q = q.to(dtype=x.dtype)
        q = self._apply_partial_rope(q.transpose(1, 2), positions).transpose(1, 2)

        raw_kv = self.raw_kv_norm(self.raw_kv_proj(x))
        raw_kv = self._apply_partial_rope(raw_kv, positions)
        comp_kv, _ = self._compress_kv(x)
        kv = torch.cat([raw_kv, comp_kv], dim=1)

        if self.is_csa:
            comp_index_kv, _ = self._compress_indexer(x)
            comp_topk, comp_valid = self._csa_compressed_indices(
                x,
                q_residual,
                comp_index_kv,
            )
            local_idxs, local_valid = self._batched_attention_indices(
                seq_len,
                0,
                batch,
                x.device,
            )
            if comp_topk.size(-1):
                comp_topk = comp_topk + seq_len
                comp_topk = comp_topk.masked_fill(~comp_valid, -1)
            topk_idxs = torch.cat([local_idxs, comp_topk], dim=-1)
            topk_valid = torch.cat([local_valid, comp_valid], dim=-1)
        else:
            topk_idxs, topk_valid = self._batched_attention_indices(
                seq_len,
                comp_kv.size(1),
                batch,
                x.device,
            )
        if (
            self.use_tilelang
            and not self.training
            and q.is_cuda
            and kv.is_cuda
            and q.dtype == torch.bfloat16
            and kv.dtype == torch.bfloat16
        ):
            try:
                from mesh.model.deepseek_v4_tilelang import sparse_attn
            except ImportError:
                sparse_attn = None
            if sparse_attn is not None:
                tilelang_idxs = topk_idxs.masked_fill(~topk_valid, -1)
                try:
                    attn_out = sparse_attn(
                        q.contiguous(),
                        kv.contiguous(),
                        self.attn_sink,
                        tilelang_idxs.contiguous(),
                        self.head_dim**-0.5,
                    ).transpose(1, 2)
                    return self._project_output(residual, positions, attn_out)
                except ImportError:
                    pass

        if self.use_tilelang and self.training and q.is_cuda:
            from mesh.model.deepseek_v4_streamed import streamed_sparse_attention

            streamed_idxs = topk_idxs.masked_fill(~topk_valid, -1)
            attn_out = streamed_sparse_attention(
                q,
                kv,
                self.attn_sink,
                streamed_idxs,
                softmax_scale=self.head_dim**-0.5,
                query_chunk_size=64,
            )
            return self._project_output(residual, positions, attn_out)

        q_attn = q.transpose(1, 2)
        gather_idxs = topk_idxs.clamp_min(0)
        batch_idxs = torch.arange(batch, device=x.device).view(batch, 1, 1)
        gathered = kv[batch_idxs, gather_idxs]
        scores = torch.einsum("bhtd,btkd->bhtk", q_attn, gathered)
        scores = scores * (self.head_dim**-0.5)
        scores = scores.masked_fill(
            ~topk_valid.unsqueeze(1),
            torch.finfo(scores.dtype).min,
        )
        sink = self.attn_sink.to(device=x.device, dtype=scores.dtype).view(
            1,
            self.n_q_heads,
            1,
            1,
        )
        scores = torch.cat(
            [scores, sink.expand(batch, self.n_q_heads, seq_len, 1)],
            dim=-1,
        )
        weights = scores.softmax(dim=-1)[..., :-1].to(dtype=x.dtype)
        attn_out = torch.einsum("bhtk,btkd->bhtd", weights, gathered)
        return self._project_output(residual, positions, attn_out)

    def _project_output(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = self._apply_partial_rope(
            attn_out,
            positions,
            inverse=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous()
        batch, seq_len, _ = residual.shape
        grouped = attn_out.view(
            batch,
            seq_len,
            self.o_groups,
            self.heads_per_group * self.head_dim,
        )
        projected = torch.einsum("btgd,grd->btgr", grouped, self.wo_a)
        return residual + self.wo_b(projected.flatten(2))
