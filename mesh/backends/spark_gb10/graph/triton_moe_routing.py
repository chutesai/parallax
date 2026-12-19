"""Triton routing helpers for grouped MoE tensors.

These kernels replace large PyTorch advanced-indexing temporaries around the
DeepGEMM grouped expert GEMMs. They do not change expert math; they only fuse
weighted gather/scatter routing.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional CUDA dependency
    triton = None
    tl = None
    HAS_TRITON = False


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


if HAS_TRITON:

    @triton.jit
    def _weighted_gather_kernel(
        source_ptr,
        token_ids_ptr,
        weights_ptr,
        layout_ptr,
        out_ptr,
        n_rows: tl.constexpr,
        d_model: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_om: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        block_d = tl.program_id(1)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_model
        valid = tl.load(layout_ptr + row) >= 0
        token = tl.load(token_ids_ptr + row, mask=row < n_rows, other=0)
        weight = tl.load(weights_ptr + row, mask=row < n_rows, other=0.0).to(tl.float32)
        x = tl.load(
            source_ptr + token * stride_sm + offs_d * stride_sd,
            mask=mask_d & valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + row * stride_om + offs_d * stride_od,
            (x * weight).to(tl.bfloat16),
            mask=mask_d,
        )

    @triton.jit
    def _weighted_gather_block_m_kernel(
        source_ptr,
        token_ids_ptr,
        weights_ptr,
        layout_ptr,
        out_ptr,
        n_rows: tl.constexpr,
        d_model: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_om: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        block_d = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        row_mask = rows < n_rows
        mask_d = offs_d < d_model
        valid = (tl.load(layout_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        token = tl.load(token_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        weight = tl.load(weights_ptr + rows, mask=valid, other=0.0).to(tl.float32)
        x = tl.load(
            source_ptr + token[:, None] * stride_sm + offs_d[None, :] * stride_sd,
            mask=valid[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + rows_i64[:, None] * stride_om + offs_d[None, :] * stride_od,
            (x * weight[:, None]).to(tl.bfloat16),
            mask=row_mask[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _weighted_scatter_add_kernel(
        source_ptr,
        token_ids_ptr,
        weights_ptr,
        layout_ptr,
        out_ptr,
        n_rows: tl.constexpr,
        d_model: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_om: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        block_d = tl.program_id(1)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_model
        valid = tl.load(layout_ptr + row) >= 0
        token = tl.load(token_ids_ptr + row, mask=row < n_rows, other=0)
        weight = tl.load(weights_ptr + row, mask=row < n_rows, other=0.0).to(tl.float32)
        x = tl.load(
            source_ptr + row * stride_sm + offs_d * stride_sd,
            mask=mask_d & valid,
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            out_ptr + token * stride_om + offs_d * stride_od,
            x * weight,
            sem="relaxed",
            mask=mask_d & valid,
        )

    @triton.jit
    def _weighted_scatter_add_block_m_kernel(
        source_ptr,
        token_ids_ptr,
        weights_ptr,
        layout_ptr,
        out_ptr,
        n_rows: tl.constexpr,
        d_model: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_om: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        block_d = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        row_mask = rows < n_rows
        mask_d = offs_d < d_model
        valid = (tl.load(layout_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        token = tl.load(token_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        weight = tl.load(weights_ptr + rows, mask=valid, other=0.0).to(tl.float32)
        x = tl.load(
            source_ptr + rows_i64[:, None] * stride_sm + offs_d[None, :] * stride_sd,
            mask=valid[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            out_ptr + token[:, None] * stride_om + offs_d[None, :] * stride_od,
            x * weight[:, None],
            sem="relaxed",
            mask=valid[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _scatter_add_block_m_kernel(
        source_ptr,
        token_ids_ptr,
        layout_ptr,
        out_ptr,
        n_rows: tl.constexpr,
        d_model: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_om: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        block_d = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        row_mask = rows < n_rows
        mask_d = offs_d < d_model
        valid = (tl.load(layout_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        token = tl.load(token_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        x = tl.load(
            source_ptr + rows_i64[:, None] * stride_sm + offs_d[None, :] * stride_sd,
            mask=valid[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            out_ptr + token[:, None] * stride_om + offs_d[None, :] * stride_od,
            x,
            sem="relaxed",
            mask=valid[:, None] & mask_d[None, :],
        )


def weighted_gather(
    source: torch.Tensor,
    token_ids: torch.Tensor,
    weights: torch.Tensor,
    grouped_layout: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Fill ``out[row] = source[token_ids[row]] * weights[row]`` for valid rows."""
    if not HAS_TRITON:
        return False
    if not (source.is_cuda and token_ids.is_cuda and weights.is_cuda and grouped_layout.is_cuda):
        return False
    if not out.is_cuda or source.dim() != 2 or out.dim() != 2:
        return False
    if out.shape[0] != token_ids.numel() or out.shape[1] != source.shape[1]:
        return False

    block_m = _env_int("MESH_TRITON_WEIGHTED_GATHER_BLOCK_M", 8)
    block_d = _env_int("MESH_TRITON_WEIGHTED_GATHER_BLOCK_D", 64)
    _weighted_gather_block_m_kernel[
        (triton.cdiv(out.shape[0], block_m), triton.cdiv(out.shape[1], block_d))
    ](
        source,
        token_ids,
        weights,
        grouped_layout,
        out,
        out.shape[0],
        out.shape[1],
        source.stride(0),
        source.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
    )
    return True


def scatter_add(
    source: torch.Tensor,
    token_ids: torch.Tensor,
    grouped_layout: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Accumulate ``source[row]`` into ``out[token_ids[row]]`` for valid rows."""
    if not HAS_TRITON:
        return False
    if not (source.is_cuda and token_ids.is_cuda and grouped_layout.is_cuda):
        return False
    if not out.is_cuda or source.dim() != 2 or out.dim() != 2:
        return False
    if source.shape[0] != token_ids.numel() or source.shape[1] != out.shape[1]:
        return False

    block_m = _env_int("MESH_TRITON_SCATTER_BLOCK_M", 8)
    block_d = _env_int("MESH_TRITON_SCATTER_BLOCK_D", 64)
    _scatter_add_block_m_kernel[
        (triton.cdiv(source.shape[0], block_m), triton.cdiv(source.shape[1], block_d))
    ](
        source,
        token_ids,
        grouped_layout,
        out,
        source.shape[0],
        source.shape[1],
        source.stride(0),
        source.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
    )
    return True


def weighted_scatter_add(
    source: torch.Tensor,
    token_ids: torch.Tensor,
    weights: torch.Tensor,
    grouped_layout: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Accumulate ``source[row] * weights[row]`` into ``out[token_ids[row]]``."""
    if not HAS_TRITON:
        return False
    if not (source.is_cuda and token_ids.is_cuda and weights.is_cuda and grouped_layout.is_cuda):
        return False
    if not out.is_cuda or source.dim() != 2 or out.dim() != 2:
        return False
    if source.shape[0] != token_ids.numel() or source.shape[1] != out.shape[1]:
        return False

    block_m = _env_int("MESH_TRITON_WEIGHTED_SCATTER_BLOCK_M", 8)
    block_d = _env_int("MESH_TRITON_WEIGHTED_SCATTER_BLOCK_D", 64)
    _weighted_scatter_add_block_m_kernel[
        (triton.cdiv(source.shape[0], block_m), triton.cdiv(source.shape[1], block_d))
    ](
        source,
        token_ids,
        weights,
        grouped_layout,
        out,
        source.shape[0],
        source.shape[1],
        source.stride(0),
        source.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
    )
    return True
