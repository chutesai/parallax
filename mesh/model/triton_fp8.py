"""Optional Triton helpers for low-precision expert kernels.

These kernels are deliberately optional. Import or compilation failures should
not affect Hopper/B200/B300/non-Blackwell runs; callers fall back to DeepGEMM's
portable cast helpers.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional CUDA-only dependency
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
    def _store_scale(
        s_ptr,
        scale,
        rows,
        row_mask,
        scale_col,
        n_scale_cols: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
    ):
        if packed_ue8m0:
            # DeepGEMM's SM100/SM120 1D1D kernels consume four UE8M0
            # exponents per int32 in MN-major, 16-byte TMA-aligned layout.
            # s_ptr is the uint8 backing storage of the returned int32 view.
            scale_bits = scale.to(tl.int32, bitcast=True)
            exponent = (scale_bits >> 23) & 0xFF
            packed_col = scale_col // 4
            packed_lane = scale_col % 4
            byte_offset = ((packed_col * aligned_rows + rows) * 4) + packed_lane
            tl.store(s_ptr + byte_offset, exponent.to(tl.uint8), mask=row_mask)
        else:
            tl.store(s_ptr + rows * n_scale_cols + scale_col, scale, mask=row_mask)

    @triton.jit
    def _relu2_to_fp8_kernel(
        x_ptr,
        y_ptr,
        s_ptr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_cols

        x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=0.0).to(tl.float32)
        # Match the eager reference exactly: clamp the BF16 GEMM output in
        # BF16, square in BF16, then quantize that rounded activation.
        r = tl.maximum(x, 0.0).to(tl.bfloat16).to(tl.float32)
        y = (r * r).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            # Match DeepGEMM's UE8M0 behavior closely enough for scale layout:
            # power-of-two scale rounded upward.
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        _store_scale(
            s_ptr,
            scale,
            row,
            True,
            block,
            n_scale_cols,
            packed_ue8m0,
            aligned_rows,
        )
        tl.store(y_ptr + row * (n_scale_cols * gran_k) + offs, y / scale, mask=mask)
        tl.store(y_ptr + row * (n_scale_cols * gran_k) + offs, 0.0, mask=~mask)

    @triton.jit
    def _swiglu_weight_to_fp8_kernel(
        x_ptr,
        weights_ptr,
        valid_ptr,
        y_ptr,
        s_ptr,
        inter: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        gran_k: tl.constexpr,
        clamp_value: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < inter
        valid = tl.load(valid_ptr + row) >= 0
        weight = tl.load(weights_ptr + row, mask=valid, other=0.0).to(tl.float32)

        gate = tl.load(x_ptr + row * (inter * 2) + offs, mask=mask & valid, other=0.0).to(
            tl.float32
        )
        up = tl.load(x_ptr + row * (inter * 2) + inter + offs, mask=mask & valid, other=0.0).to(
            tl.float32
        )
        if clamp_value > 0.0:
            gate = tl.minimum(tl.maximum(gate, -clamp_value), clamp_value)
            up = tl.minimum(tl.maximum(up, -clamp_value), clamp_value)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        y = gate * sig * up * weight

        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(s_ptr + row * n_scale_cols + block, scale)
        tl.store(y_ptr + row * (n_scale_cols * gran_k) + offs, y / scale, mask=mask)
        tl.store(y_ptr + row * (n_scale_cols * gran_k) + offs, 0.0, mask=~mask)

    @triton.jit
    def _swiglu_weight_to_fp8_block_m_kernel(
        x_ptr,
        weights_ptr,
        valid_ptr,
        y_ptr,
        s_ptr,
        n_rows: tl.constexpr,
        inter: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        gran_k: tl.constexpr,
        clamp_value: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        col_block = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < inter
        valid = (tl.load(valid_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        weight = tl.load(weights_ptr + rows, mask=valid, other=0.0).to(tl.float32)

        gate = tl.load(
            x_ptr + rows_i64[:, None] * (inter * 2) + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            x_ptr + rows_i64[:, None] * (inter * 2) + inter + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if clamp_value > 0.0:
            gate = tl.minimum(tl.maximum(gate, -clamp_value), clamp_value)
            up = tl.minimum(tl.maximum(up, -clamp_value), clamp_value)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        y = gate * sig * up * weight[:, None]
        y = tl.where(valid[:, None] & col_mask[None, :], y, 0.0)

        amax = tl.max(tl.abs(y), axis=1)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(s_ptr + rows_i64 * n_scale_cols + col_block, scale, mask=row_mask)
        tl.store(
            y_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            y / scale[:, None],
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            y_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            0.0,
            mask=row_mask[:, None] & ~col_mask[None, :],
        )

    @triton.jit
    def _gather_bf16_to_fp8_kernel(
        src_ptr,
        row_ids_ptr,
        valid_ptr,
        bf16_ptr,
        fp8_ptr,
        s_ptr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = block * BLOCK + tl.arange(0, BLOCK)
        col_mask = offs < n_cols
        valid = tl.load(valid_ptr + row) >= 0
        src_row = tl.load(row_ids_ptr + row)
        src_row = tl.where(valid, src_row, 0)

        x = tl.load(src_ptr + src_row * n_cols + offs, mask=col_mask, other=0.0).to(tl.float32)
        x = tl.where(valid, x, 0.0)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(bf16_ptr + row * n_cols + offs, x, mask=col_mask)
        tl.store(fp8_ptr + row * n_cols + offs, x / scale, mask=col_mask)
        tl.store(s_ptr + row * n_scale_cols + block, scale)

    @triton.jit
    def _gather_bf16_to_fp8_block_m_kernel(
        src_ptr,
        row_ids_ptr,
        valid_ptr,
        bf16_ptr,
        fp8_ptr,
        s_ptr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        col_block = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        valid = (tl.load(valid_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        src_row = tl.load(row_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)

        x = tl.load(
            src_ptr + src_row[:, None] * n_cols + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x = tl.where(valid[:, None] & col_mask[None, :], x, 0.0)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(
            bf16_ptr + rows_i64[:, None] * n_cols + cols[None, :],
            x,
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            x / scale[:, None],
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            0.0,
            mask=row_mask[:, None] & ~col_mask[None, :],
        )
        _store_scale(
            s_ptr,
            scale,
            rows_i64,
            row_mask,
            col_block,
            n_scale_cols,
            packed_ue8m0,
            aligned_rows,
        )

    @triton.jit
    def _gather_to_fp8_kernel(
        src_ptr,
        row_ids_ptr,
        valid_ptr,
        fp8_ptr,
        s_ptr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        offs = block * BLOCK + tl.arange(0, BLOCK)
        col_mask = offs < n_cols
        valid = tl.load(valid_ptr + row) >= 0
        src_row = tl.load(row_ids_ptr + row)
        src_row = tl.where(valid, src_row, 0)

        x = tl.load(src_ptr + src_row * n_cols + offs, mask=col_mask & valid, other=0.0).to(
            tl.float32
        )
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(fp8_ptr + row * (n_scale_cols * gran_k) + offs, x / scale, mask=col_mask)
        tl.store(fp8_ptr + row * (n_scale_cols * gran_k) + offs, 0.0, mask=~col_mask)
        tl.store(s_ptr + row * n_scale_cols + block, scale)

    @triton.jit
    def _gather_to_fp8_block_m_kernel(
        src_ptr,
        row_ids_ptr,
        valid_ptr,
        fp8_ptr,
        s_ptr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        col_block = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        valid = (tl.load(valid_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        src_row = tl.load(row_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        x = tl.load(
            src_ptr + src_row[:, None] * n_cols + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x = tl.where(valid[:, None] & col_mask[None, :], x, 0.0)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        _store_scale(
            s_ptr,
            scale,
            rows_i64,
            row_mask,
            col_block,
            n_scale_cols,
            packed_ue8m0,
            aligned_rows,
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            x / scale[:, None],
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            0.0,
            mask=row_mask[:, None] & ~col_mask[None, :],
        )

    @triton.jit
    def _gather_prequantized_fp8_block_m_kernel(
        src_fp8_ptr,
        src_scales_ptr,
        row_ids_ptr,
        valid_ptr,
        fp8_ptr,
        scales_ptr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        col_block = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        valid = (tl.load(valid_ptr + rows, mask=row_mask, other=-1) >= 0) & row_mask
        src_row = tl.load(row_ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)

        x = tl.load(
            src_fp8_ptr + src_row[:, None] * n_cols + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0.0,
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * n_cols + cols[None, :],
            x,
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * n_cols + cols[None, :],
            0.0,
            mask=row_mask[:, None] & ~col_mask[None, :],
        )
        scale = tl.load(src_scales_ptr + src_row * n_scale_cols + col_block, mask=valid, other=1.0)
        tl.store(scales_ptr + rows_i64 * n_scale_cols + col_block, scale, mask=row_mask)

    @triton.jit
    def _build_grouped_layout_gather_fp8_kernel(
        src_ptr,
        sorted_eids_ptr,
        sorted_tids_ptr,
        sorted_wts_ptr,
        src_offsets_ptr,
        dst_offsets_ptr,
        grouped_layout_ptr,
        out_tids_ptr,
        out_wts_ptr,
        bf16_ptr,
        fp8_ptr,
        s_ptr,
        n_assignments: tl.constexpr,
        d_model: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
        gran_k: tl.constexpr,
        stride_src_m: tl.constexpr,
        stride_src_d: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        assign_block = tl.program_id(0)
        col_block = tl.program_id(1)
        assign = assign_block * BLOCK_M + tl.arange(0, BLOCK_M)
        assign_mask = assign < n_assignments
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < d_model

        expert = tl.load(sorted_eids_ptr + assign, mask=assign_mask, other=0).to(tl.int64)
        tid = tl.load(sorted_tids_ptr + assign, mask=assign_mask, other=0).to(tl.int64)
        weight = tl.load(sorted_wts_ptr + assign, mask=assign_mask, other=0.0)
        src_start = tl.load(src_offsets_ptr + expert, mask=assign_mask, other=0).to(tl.int64)
        dst_start = tl.load(dst_offsets_ptr + expert, mask=assign_mask, other=0).to(tl.int64)
        dst = dst_start + assign.to(tl.int64) - src_start

        if col_block == 0:
            tl.store(grouped_layout_ptr + dst, expert.to(tl.int32), mask=assign_mask)
            tl.store(out_tids_ptr + dst, tid, mask=assign_mask)
            tl.store(out_wts_ptr + dst, weight, mask=assign_mask)

        x = tl.load(
            src_ptr + tid[:, None] * stride_src_m + cols[None, :] * stride_src_d,
            mask=assign_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(
            bf16_ptr + dst[:, None] * d_model + cols[None, :],
            x,
            mask=assign_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + dst[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            x / scale[:, None],
            mask=assign_mask[:, None] & col_mask[None, :],
        )
        _store_scale(
            s_ptr,
            scale,
            dst,
            assign_mask,
            col_block,
            n_scale_cols,
            packed_ue8m0,
            aligned_rows,
        )

    @triton.jit
    def _to_fp8_block_m_kernel(
        x_ptr,
        fp8_ptr,
        s_ptr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        n_scale_cols: tl.constexpr,
        use_ue8m0: tl.constexpr,
        packed_ue8m0: tl.constexpr,
        aligned_rows: tl.constexpr,
        gran_k: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        col_block = tl.program_id(1)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        rows_i64 = rows.to(tl.int64)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        x = tl.load(
            x_ptr + rows_i64[:, None] * n_cols + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1.0e-4)
        if use_ue8m0:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))

        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            x / scale[:, None],
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(
            fp8_ptr + rows_i64[:, None] * (n_scale_cols * gran_k) + cols[None, :],
            0.0,
            mask=row_mask[:, None] & ~col_mask[None, :],
        )
        _store_scale(
            s_ptr,
            scale,
            rows_i64,
            row_mask,
            col_block,
            n_scale_cols,
            packed_ue8m0,
            aligned_rows,
        )


def _allocate_scales(
    rows: int,
    scale_cols: int,
    *,
    device: torch.device,
    packed_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate scales and return (public tensor, kernel storage, aligned rows)."""
    if not packed_ue8m0:
        scales = torch.empty((rows, scale_cols), device=device, dtype=torch.float32)
        return scales, scales, rows

    # The public tensor exactly matches DeepGEMM's packed UE8M0 contract:
    # int32 [M, ceil(K_groups/4)], MN-major with a 16-byte aligned leading
    # dimension. Keep uint8 backing storage so independent Triton programs can
    # write one exponent byte without atomics.
    aligned_rows = ((rows + 3) // 4) * 4
    packed_cols = (scale_cols + 3) // 4
    storage = torch.zeros(aligned_rows * packed_cols * 4, device=device, dtype=torch.uint8)
    scales = storage.view(torch.int32).as_strided(
        (rows, packed_cols),
        (1, aligned_rows),
    )
    return scales, storage, aligned_rows


def relu2_to_fp8(
    x: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = 128,
    tma_packed_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``relu(x)^2`` cast to FP8 plus DeepGEMM-compatible scales.

    Returns None when Triton/FP8 is unavailable so callers can fall back.
    """
    if not HAS_TRITON or not x.is_cuda or x.dim() != 2:
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows, cols = x.shape
    scale_cols = triton.cdiv(cols, gran_k)
    padded_cols = scale_cols * gran_k
    y = torch.empty((rows, padded_cols), device=x.device, dtype=torch.float8_e4m3fn)
    packed = bool(tma_packed_scales and use_ue8m0)
    scales, scale_storage, aligned_rows = _allocate_scales(
        rows,
        scale_cols,
        device=x.device,
        packed_ue8m0=packed,
    )
    _relu2_to_fp8_kernel[(rows, scale_cols)](
        x,
        y,
        scale_storage,
        cols,
        scale_cols,
        use_ue8m0,
        packed,
        aligned_rows,
        gran_k,
        BLOCK=gran_k,
    )
    return y, scales


def swiglu_weight_to_fp8(
    x: torch.Tensor,
    weights: torch.Tensor,
    valid_layout: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = 128,
    clamp_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``silu(gate) * up * weight`` cast to FP8 plus scales."""
    if not HAS_TRITON or not x.is_cuda or x.dim() != 2:
        return None
    if weights.dim() != 1 or valid_layout.dim() != 1:
        return None
    if weights.numel() != x.shape[0] or valid_layout.numel() != x.shape[0]:
        return None
    if x.shape[1] % 2 != 0:
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows = int(x.shape[0])
    inter = int(x.shape[1] // 2)
    scale_cols = triton.cdiv(inter, gran_k)
    padded_cols = scale_cols * gran_k
    y = torch.empty((rows, padded_cols), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, scale_cols), device=x.device, dtype=torch.float32)
    block_m = _env_int("MESH_TRITON_SWIGLU_FP8_BLOCK_M", 16)
    _swiglu_weight_to_fp8_block_m_kernel[(triton.cdiv(rows, block_m), scale_cols)](
        x,
        weights,
        valid_layout,
        y,
        scales,
        rows,
        inter,
        scale_cols,
        use_ue8m0,
        gran_k,
        float(clamp_value),
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return y[:, :inter].contiguous(), scales


def gather_bf16_to_fp8(
    source: torch.Tensor,
    row_ids: torch.Tensor,
    valid_layout: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = 128,
    tma_packed_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather rows from ``source`` and emit BF16 + FP8 grouped-layout tensors."""
    if not HAS_TRITON or not source.is_cuda or source.dim() != 2:
        return None
    if row_ids.dim() != 1 or valid_layout.dim() != 1 or row_ids.numel() != valid_layout.numel():
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows = int(row_ids.numel())
    cols = source.shape[1]
    scale_cols = triton.cdiv(cols, gran_k)
    gathered = torch.empty((rows, cols), device=source.device, dtype=torch.bfloat16)
    fp8 = torch.empty((rows, cols), device=source.device, dtype=torch.float8_e4m3fn)
    packed = bool(tma_packed_scales and use_ue8m0)
    scales, scale_storage, aligned_rows = _allocate_scales(
        rows,
        scale_cols,
        device=source.device,
        packed_ue8m0=packed,
    )
    block_m = _env_int("MESH_TRITON_GATHER_BF16_FP8_BLOCK_M", 8)
    _gather_bf16_to_fp8_block_m_kernel[(triton.cdiv(rows, block_m), scale_cols)](
        source,
        row_ids,
        valid_layout,
        gathered,
        fp8,
        scale_storage,
        rows,
        cols,
        scale_cols,
        use_ue8m0,
        packed,
        aligned_rows,
        gran_k,
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return gathered, fp8, scales


def gather_to_fp8(
    source: torch.Tensor,
    row_ids: torch.Tensor,
    valid_layout: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = 128,
    tma_packed_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather rows from ``source`` and emit only FP8 + scales."""
    if not HAS_TRITON or not source.is_cuda or source.dim() != 2:
        return None
    if row_ids.dim() != 1 or valid_layout.dim() != 1 or row_ids.numel() != valid_layout.numel():
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows = int(row_ids.numel())
    cols = source.shape[1]
    scale_cols = triton.cdiv(cols, gran_k)
    padded_cols = scale_cols * gran_k
    fp8 = torch.empty((rows, padded_cols), device=source.device, dtype=torch.float8_e4m3fn)
    packed = bool(tma_packed_scales and use_ue8m0)
    scales, scale_storage, aligned_rows = _allocate_scales(
        rows,
        scale_cols,
        device=source.device,
        packed_ue8m0=packed,
    )
    block_m = _env_int("MESH_TRITON_GATHER_FP8_BLOCK_M", 8)
    _gather_to_fp8_block_m_kernel[(triton.cdiv(rows, block_m), scale_cols)](
        source,
        row_ids,
        valid_layout,
        fp8,
        scale_storage,
        rows,
        cols,
        scale_cols,
        use_ue8m0,
        packed,
        aligned_rows,
        gran_k,
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return fp8[:, :cols].contiguous(), scales


def tensor_to_fp8(
    x: torch.Tensor,
    *,
    use_ue8m0: bool,
    gran_k: int = 128,
    tma_packed_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Cast a contiguous 2-D tensor to FP8 with optional TMA-ready scales."""
    if not HAS_TRITON or not x.is_cuda or x.dim() != 2 or not x.is_contiguous():
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows, cols = (int(x.shape[0]), int(x.shape[1]))
    scale_cols = triton.cdiv(cols, gran_k)
    padded_cols = scale_cols * gran_k
    fp8 = torch.empty((rows, padded_cols), device=x.device, dtype=torch.float8_e4m3fn)
    packed = bool(tma_packed_scales and use_ue8m0)
    scales, scale_storage, aligned_rows = _allocate_scales(
        rows,
        scale_cols,
        device=x.device,
        packed_ue8m0=packed,
    )
    block_m = _env_int("MESH_TRITON_TO_FP8_BLOCK_M", 8)
    _to_fp8_block_m_kernel[(triton.cdiv(rows, block_m), scale_cols)](
        x,
        fp8,
        scale_storage,
        rows,
        cols,
        scale_cols,
        use_ue8m0,
        packed,
        aligned_rows,
        gran_k,
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return fp8[:, :cols].contiguous(), scales


def gather_prequantized_fp8(
    source_fp8: torch.Tensor,
    source_scales: torch.Tensor,
    row_ids: torch.Tensor,
    valid_layout: torch.Tensor,
    *,
    gran_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather pre-quantized FP8 rows and their scale rows into grouped layout."""
    if not HAS_TRITON or not source_fp8.is_cuda or source_fp8.dim() != 2:
        return None
    if source_scales.dim() != 2 or row_ids.dim() != 1 or valid_layout.dim() != 1:
        return None
    if row_ids.numel() != valid_layout.numel():
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    rows = int(row_ids.numel())
    cols = int(source_fp8.shape[1])
    scale_cols = int(source_scales.shape[1])
    if cols != scale_cols * gran_k:
        return None
    fp8 = torch.empty((rows, cols), device=source_fp8.device, dtype=source_fp8.dtype)
    scales = torch.empty((rows, scale_cols), device=source_scales.device, dtype=source_scales.dtype)
    block_m = _env_int("MESH_TRITON_GATHER_PREQUANT_FP8_BLOCK_M", 8)
    _gather_prequantized_fp8_block_m_kernel[(triton.cdiv(rows, block_m), scale_cols)](
        source_fp8,
        source_scales,
        row_ids,
        valid_layout,
        fp8,
        scales,
        rows,
        cols,
        scale_cols,
        gran_k,
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return fp8, scales


def build_grouped_layout_gather_fp8(
    source: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    *,
    n_experts: int,
    m_align: int,
    use_ue8m0: bool,
    gran_k: int = 128,
    tma_packed_scales: bool = False,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    """Build DeepGEMM grouped layout and gather+cast source rows in one GPU pass.

    Inputs must already be sorted by expert ID. The returned ``total_m`` is an
    overallocated aligned row count with invalid tail rows marked as ``-1`` in
    the grouped layout. DeepGEMM skips invalid rows; using a fixed upper bound
    avoids a GPU-to-CPU sync just to size the temporary tensors exactly.
    """
    if not HAS_TRITON:
        return None
    if not (
        source.is_cuda
        and sorted_expert_ids.is_cuda
        and sorted_token_ids.is_cuda
        and sorted_weights.is_cuda
    ):
        return None
    if (
        source.dim() != 2
        or sorted_expert_ids.dim() != 1
        or sorted_token_ids.dim() != 1
        or sorted_weights.dim() != 1
    ):
        return None
    if (
        sorted_expert_ids.numel() != sorted_token_ids.numel()
        or sorted_expert_ids.numel() != sorted_weights.numel()
    ):
        return None
    if n_experts <= 0 or m_align <= 0:
        return None
    if gran_k <= 0 or gran_k & (gran_k - 1):
        return None

    n_assignments = int(sorted_expert_ids.numel())
    d_model = int(source.shape[1])
    if n_assignments == 0:
        return None
    scale_cols = triton.cdiv(d_model, gran_k)
    padded_cols = scale_cols * gran_k
    max_total_m = triton.cdiv(n_assignments + n_experts * (m_align - 1), m_align) * m_align

    eids_i64 = sorted_expert_ids.to(torch.int64).contiguous()
    tids_i64 = sorted_token_ids.to(torch.int64).contiguous()
    weights = sorted_weights.contiguous()
    counts = torch.bincount(eids_i64.to(torch.int32), minlength=n_experts).to(torch.int64)
    src_offsets = torch.cumsum(counts, dim=0) - counts
    aligned_counts = torch.where(
        counts > 0,
        ((counts + (m_align - 1)) // m_align) * m_align,
        counts,
    )
    dst_offsets = torch.cumsum(aligned_counts, dim=0) - aligned_counts

    grouped_layout = torch.full((max_total_m,), -1, dtype=torch.int32, device=source.device)
    out_tids = torch.empty((max_total_m,), dtype=torch.int64, device=source.device)
    out_wts = torch.empty((max_total_m,), dtype=weights.dtype, device=source.device)
    gathered = torch.empty((max_total_m, d_model), dtype=torch.bfloat16, device=source.device)
    fp8 = torch.empty((max_total_m, padded_cols), dtype=torch.float8_e4m3fn, device=source.device)
    packed = bool(tma_packed_scales and use_ue8m0)
    scales, scale_storage, aligned_rows = _allocate_scales(
        max_total_m,
        scale_cols,
        device=source.device,
        packed_ue8m0=packed,
    )

    block_m = _env_int("MESH_TRITON_GROUPED_GATHER_FP8_BLOCK_M", 8)
    _build_grouped_layout_gather_fp8_kernel[(triton.cdiv(n_assignments, block_m), scale_cols)](
        source,
        eids_i64,
        tids_i64,
        weights,
        src_offsets,
        dst_offsets,
        grouped_layout,
        out_tids,
        out_wts,
        gathered,
        fp8,
        scale_storage,
        n_assignments,
        d_model,
        scale_cols,
        use_ue8m0,
        packed,
        aligned_rows,
        gran_k,
        source.stride(0),
        source.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=gran_k,
    )
    return (
        gathered,
        grouped_layout,
        out_wts,
        out_tids,
        max_total_m,
        dst_offsets,
        counts,
        fp8[:, :d_model].contiguous(),
        scales,
    )
