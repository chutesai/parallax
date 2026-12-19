"""Fused MXFP8 quantizer + LoRA coordinate projection for the compact C8 path.

The exact-C8 expert path streams every activation tile twice: once through
``_quant_grouped_rows_mxfp8_cutlass_kernel`` (CUTLASS MXFP8 operand bytes plus
swizzled UE8M0 scales) and once through
``_grouped_gemm_bf16_pair_output_kernel`` (the live/anchor LoRA coordinate
slabs). Both kernels also recompute the ReLU2 / ReLU2-derivative input
transform independently.

This module fuses them. One ``[BM, BK]`` load of ``x`` feeds both consumers and
the transform is computed once. Exactness is structural, not approximate:

  * the MXFP8 amax reduction is confined to a single ``(row, 32-column)`` block,
    so retiling the rows cannot change it;
  * the coordinate dot keeps ``BK=128`` and the same increasing-k traversal into
    one fp32 accumulator, so no output element's reduction order changes;
  * ``BM in {64, 128}`` keeps every tile inside one 128-row scale band.

The tiling is per active expert and therefore assumes the **compact** grouped
layout, where every row in ``[0, total_rows)`` belongs to exactly one active
expert. The padded/DDP layout keeps the unfused kernels: its inter-expert gap
rows must still receive quantized bytes.

Enable with ``MESH_FEDERATED_RELORA_FUSED_COORD_QUANT=1``.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

try:  # pragma: no cover - mirrors triton_ternary_native's import guard
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # noqa: BLE001
    HAS_TRITON = False


def fused_coord_quant_enabled() -> bool:
    return (
        HAS_TRITON
        and os.environ.get("MESH_FEDERATED_RELORA_FUSED_COORD_QUANT", "0") == "1"
    )


_CALLS = 0


def _reject(reason: str):
    """Fail closed by default.

    A silent fallback to the two-launch path is indistinguishable from a
    working fusion in a throughput measurement, so an enabled-but-unsupported
    configuration raises unless the operator explicitly opts out.
    """
    if os.environ.get(
        "MESH_FEDERATED_RELORA_FUSED_COORD_QUANT_STRICT", "1"
    ) == "1":
        raise RuntimeError(f"fused coord/quant is enabled but unsupported: {reason}")
    return None


if HAS_TRITON:

    @triton.jit
    def _fused_quant_pair_coord_kernel(
        x,                       # bf16 [rows, K]
        gate,                    # bf16 [rows, K] when RELU2_GRAD else dummy
        col_scales,              # fp32 [E, K] when COL_SCALES else dummy
        row_ids,                 # int64 [rows] when INDEXED else dummy
        first_live,              # bf16 [E, R, K] or [E, K, R] when TRANSPOSED
        first_anchor,
        quantized,               # uint8 [rows, K]
        swizzled_scales,         # uint8 [...]
        y_live,                  # bf16 [rows, R]
        y_anchor,                # bf16 [rows, R]
        active_experts,
        offsets,
        counts,
        tile_ends,
        K: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        COL_TILES: tl.constexpr,
        SEGMENT_BYTES: tl.constexpr,
        SCALE_ROW_TILE_BYTES: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        INDEXED: tl.constexpr,
        RAGGED_SCALES: tl.constexpr,
        RELU2: tl.constexpr,
        RELU2_GRAD: tl.constexpr,
        COL_SCALES: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        valid_tile = pid_t < tl.load(tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(active_experts + active_idx)
        expert_offset = tl.load(offsets + active_idx).to(tl.int64)
        count = tl.load(counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        local_row = tile_in_expert * BM + tl.arange(0, BM)
        om = expert_offset + local_row
        m_mask = tl.arange(0, BM) < nrows
        source_om = (
            tl.load(row_ids + om, mask=m_mask, other=0).to(tl.int64)
            if INDEXED
            else om.to(tl.int64)
        )

        rn = tl.arange(0, R)
        live_base = first_live + e.to(tl.int64) * R * K
        anchor_base = first_anchor + e.to(tl.int64) * R * K
        acc_live = tl.zeros((BM, R), dtype=tl.float32)
        acc_anchor = tl.zeros((BM, R), dtype=tl.float32)

        kg = tl.arange(0, BK // 32)
        scale_tile_h = local_row // 128
        outer = local_row % 128
        row_swz = (outer % 32) * 16 + (outer // 32) * 4

        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            a = tl.load(
                x + source_om[:, None] * K + ok[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )

            # ---- the input transform, computed ONCE for both consumers ----
            # The reference quantizer keeps it in fp32 after a BF16 round trip
            # and the reference coordinate kernel keeps the BF16, so
            # ``values`` and ``values.to(bf16)`` reproduce both bit for bit.
            values_f32 = a.to(tl.float32)
            if RELU2:
                activated = tl.maximum(values_f32, 0.0)
                values_f32 = (
                    activated * activated
                ).to(tl.bfloat16).to(tl.float32)
            if RELU2_GRAD:
                g = tl.load(
                    gate + source_om[:, None] * K + ok[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                values_f32 = (
                    values_f32 * (2.0 * tl.maximum(g, 0.0))
                ).to(tl.bfloat16).to(tl.float32)
            if RELU2 or RELU2_GRAD:
                ab = values_f32.to(tl.bfloat16)
            else:
                ab = a.to(tl.bfloat16)
            if COL_SCALES:
                # T2 row scales on a transposed (dgrad) projection: the base
                # GEMM's contraction axis carries the forward projection's
                # output-row scale. Fold it into the QUANTIZED operand only
                # (fp32, before the block scaling); the coordinate products
                # above keep the unscaled activation.
                values_f32 = values_f32 * tl.load(
                    col_scales + e.to(tl.int64) * K + ok[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                ).to(tl.float32)

            # ---- (i) the LoRA coordinate products -------------------------
            if TRANSPOSED:
                live_ptrs = live_base + ok[:, None].to(tl.int64) * R + rn[None, :]
                anchor_ptrs = (
                    anchor_base + ok[:, None].to(tl.int64) * R + rn[None, :]
                )
            else:
                live_ptrs = live_base + rn[None, :].to(tl.int64) * K + ok[:, None]
                anchor_ptrs = (
                    anchor_base + rn[None, :].to(tl.int64) * K + ok[:, None]
                )
            b0 = tl.load(live_ptrs).to(tl.bfloat16)
            b1 = tl.load(anchor_ptrs).to(tl.bfloat16)
            acc_live = tl.dot(ab, b0, acc_live, out_dtype=tl.float32)
            acc_anchor = tl.dot(ab, b1, acc_anchor, out_dtype=tl.float32)

            # ---- (ii) quantize the same registers -------------------------
            values = tl.reshape(values_f32, (BM, BK // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(values), axis=2), 1e-12)
            exponent = tl.ceil(tl.log2(amax / 448.0))
            exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
            encoded = (values / tl.exp2(exponent)[:, :, None]).to(tl.float8e4nv)
            tl.store(
                quantized + om[:, None] * K + ok[None, :],
                tl.reshape(encoded, (BM, BK)).to(tl.uint8, bitcast=True),
                mask=m_mask[:, None],
            )
            k_group = kk // 32 + kg
            tile_offset = 512 * (
                scale_tile_h[:, None] * COL_TILES + (k_group // 4)[None, :]
            )
            swizzled = tile_offset + row_swz[:, None] + (k_group % 4)[None, :]
            if RAGGED_SCALES:
                scale_base = (
                    (expert_offset + 127) // 128 + active_idx
                ) * SCALE_ROW_TILE_BYTES
            else:
                scale_base = active_idx.to(tl.int64) * SEGMENT_BYTES
            tl.store(
                swizzled_scales + scale_base + swizzled,
                (exponent + 127.0).to(tl.uint8),
                mask=m_mask[:, None],
            )

        tl.store(
            y_live + om[:, None] * R + rn[None, :],
            acc_live.to(tl.bfloat16),
            mask=m_mask[:, None],
        )
        tl.store(
            y_anchor + om[:, None] * R + rn[None, :],
            acc_anchor.to(tl.bfloat16),
            mask=m_mask[:, None],
        )


def _fused_tile_config() -> tuple[int, int, int]:
    """Return (BM, num_warps, num_stages) for the fused kernel.

    ``num_stages`` is pinned to 1 on purpose. Triton will not convert between
    the MMA-operand layout ``tl.dot`` needs and the blocked layout the 32-wide
    amax reduction needs, so it rematerializes the tile load. At one stage the
    second request is adjacent and hits in L1; pipelining separates them and the
    second request misses to L2 for no benefit.
    """
    bm = int(os.environ.get("MESH_FUSED_COORD_QUANT_BM", "0"))
    warps = int(os.environ.get("MESH_FUSED_COORD_QUANT_WARPS", "4"))
    stages = int(os.environ.get("MESH_FUSED_COORD_QUANT_STAGES", "1"))
    if bm and bm not in (64, 128):
        raise ValueError(
            "MESH_FUSED_COORD_QUANT_BM must be 64 or 128 so a tile stays "
            "inside one 128-row scale band"
        )
    if warps not in {1, 2, 4, 8}:
        raise ValueError(
            "MESH_FUSED_COORD_QUANT_WARPS must be one of 1, 2, 4, or 8"
        )
    if stages < 1 or stages > 5:
        raise ValueError("MESH_FUSED_COORD_QUANT_STAGES must be in [1, 5]")
    return bm, warps, stages


def fused_quant_pair_coordinates(
    x: torch.Tensor,
    first_live: torch.Tensor,
    first_anchor: torch.Tensor,
    direct_map,
    total_tiles: int,
    *,
    bm: int,
    max_rows_per_group: int,
    ragged_scales: bool,
    transposed: bool,
    row_ids: Optional[torch.Tensor] = None,
    relu2: bool = False,
    relu2_grad_gate: Optional[torch.Tensor] = None,
    live_out: Optional[torch.Tensor] = None,
    anchor_out: Optional[torch.Tensor] = None,
    column_scales: Optional[torch.Tensor] = None,
    swizzled_out: Optional[torch.Tensor] = None,
):
    """Quantize ``x`` and project both LoRA coordinate slabs in one pass.

    ``column_scales`` (fp32 ``[E, K]``, indexed by the ACTIVE expert id) is
    folded into the quantized operand before block scaling (T2 row scales on
    the transposed base GEMM); the coordinate slabs stay unscaled.

    ``swizzled_out`` optionally supplies scale storage, e.g. zero-initialized
    storage for byte-level testing of the unused scale padding. The default
    allocation and the bytes written by the kernel are unchanged.
    """
    active, offsets, counts, tile_ends = direct_map
    if column_scales is not None:
        column_scales = column_scales.contiguous()
        if column_scales.dtype != torch.float32 or column_scales.ndim != 2 \
                or int(column_scales.shape[1]) != int(x.shape[1]):
            raise ValueError("column_scales must be fp32 [E, K]")
    rows = int(row_ids.numel()) if row_ids is not None else int(x.shape[0])
    k = int(x.shape[1])
    bk = 128 if k >= 128 else k
    if k % bk:
        raise ValueError("fused coord/quant requires K % 128 == 0")
    if bm not in (64, 128):
        raise ValueError("fused coord/quant requires BM in {64, 128}")
    if max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be a multiple of 128")
    if relu2 and relu2_grad_gate is not None:
        raise ValueError("relu2 and relu2_grad_gate are mutually exclusive")
    if transposed:
        _, factor_k, rank = first_live.shape
    else:
        _, rank, factor_k = first_live.shape
    if factor_k != k:
        raise ValueError("LoRA first-factor K does not match the activation")

    k_groups = k // 32
    col_tiles = (k_groups + 3) // 4
    segment_bytes = (max_rows_per_group // 128) * col_tiles * 512
    scale_row_tile_bytes = col_tiles * 512
    groups = int(active.numel())
    scale_bytes = (
        (triton.cdiv(rows, 128) + groups) * scale_row_tile_bytes
        if ragged_scales
        else groups * segment_bytes
    )

    quantized = torch.empty((rows, k), dtype=torch.uint8, device=x.device)
    swizzled = (torch.empty(scale_bytes, dtype=torch.uint8, device=x.device)
                if swizzled_out is None else swizzled_out)
    if swizzled.shape != (scale_bytes,) or swizzled.dtype != torch.uint8 or swizzled.device != x.device or not swizzled.is_contiguous():
        raise ValueError("swizzled_out must be contiguous uint8 scale storage")
    # Every compact row is covered by exactly one tile, so both slabs are
    # written in full and need no zero fill.
    if live_out is None:
        live_out = torch.empty(rows, rank, dtype=torch.bfloat16, device=x.device)
    if anchor_out is None:
        anchor_out = torch.empty(
            rows, rank, dtype=torch.bfloat16, device=x.device
        )

    _, warps, stages = _fused_tile_config()
    _fused_quant_pair_coord_kernel[(total_tiles,)](
        x,
        relu2_grad_gate if relu2_grad_gate is not None else x,
        column_scales if column_scales is not None else x,
        row_ids if row_ids is not None else x,
        first_live,
        first_anchor,
        quantized,
        swizzled,
        live_out,
        anchor_out,
        active,
        offsets,
        counts,
        tile_ends,
        K=k,
        R=rank,
        BM=bm,
        BK=bk,
        COL_TILES=col_tiles,
        SEGMENT_BYTES=segment_bytes,
        SCALE_ROW_TILE_BYTES=scale_row_tile_bytes,
        TRANSPOSED=bool(transposed),
        INDEXED=row_ids is not None,
        RAGGED_SCALES=bool(ragged_scales),
        RELU2=bool(relu2),
        RELU2_GRAD=relu2_grad_gate is not None,
        COL_SCALES=column_scales is not None,
        N_ACTIVE=groups,
        SEARCH_STEPS=max(1, groups.bit_length()),
        num_warps=warps,
        num_stages=stages,
    )
    return quantized, swizzled, live_out, anchor_out


def relora_fused_projection(
    state,
    x: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    tile_map,
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    scale: float,
    *,
    projection: str,
    transposed: bool,
    max_rows_per_group: int,
    prefetch_projection=None,
    input_relu2: bool = False,
    input_relu2_grad_gate: Optional[torch.Tensor] = None,
    source_row_ids: Optional[torch.Tensor] = None,
    lora_epilogue: bool = False,
    column_scales: Optional[torch.Tensor] = None,
    precomputed: Optional[tuple] = None,
    t2_next: Optional[dict] = None,
):
    """One compact-layout projection with the quantizer and the LoRA
    coordinate kernel fused into a single pass over ``x``. ``column_scales``
    (T2 row scales of a transposed projection) ride into that one pass, so
    the fused quantization stays reusable by the GEMM under the row format.

    ``precomputed`` may supply (quantized, swizzled, live, anchor) from the
    fused backward-hidden pass with this exact layout and input transform.

    Returns ``(composed_output, live_coordinates)`` exactly as the two-launch
    reference path does, or ``None`` when this configuration is not covered
    (the caller then runs the reference path).
    """
    from mesh.model.cutlass_grouped_expert import _safe_group_row_capacity
    from mesh.model.federated_relora import _base_grouped_linear
    from mesh.model.moe_offload import _unpack_tile_map
    from mesh.model.triton_ternary_native import (
        _grouped_gemm_bf16_pair_reduce_kernel,
        grouped_tile_config,
    )

    global _CALLS
    if not HAS_TRITON or not x.is_cuda:
        return _reject("Triton CUDA is unavailable")
    if input_relu2 and input_relu2_grad_gate is not None:
        raise ValueError(
            "input_relu2 and input_relu2_grad_gate are mutually exclusive"
        )
    if factor_a.shape != anchor_a.shape or factor_b.shape != anchor_b.shape:
        return _reject("live and anchored LoRA factors differ in shape")
    _te, _tr0, _trr, total_tiles, direct_map = _unpack_tile_map(tile_map)
    if direct_map is None:
        return _reject("this tile map has no direct (sync-free) form")
    if not total_tiles:
        return None

    if transposed:
        _, input_features, rank = factor_b.shape
        _, stored_rank, output_features = factor_a.shape
    else:
        _, rank, input_features = factor_a.shape
        _, output_features, stored_rank = factor_b.shape
    if stored_rank != rank or rank < 1:
        return _reject("inconsistent LoRA rank")
    k = int(x.shape[1])
    if k != input_features or k % 128:
        return _reject(f"K={k} is not a multiple of 128 or mismatches the factor")

    bm, warps, stages = _fused_tile_config()
    tile_bm = grouped_tile_config()[0]
    if bm and bm != tile_bm:
        # A different BM needs its own tile_ends; keep the shared map instead.
        return _reject(
            f"MESH_FUSED_COORD_QUANT_BM={bm} does not match the shared "
            f"grouped tile map BM={tile_bm}"
        )
    bm = tile_bm
    if bm not in (64, 128):
        return _reject(f"MESH_GROUPED_BM={bm} must be 64 or 128")

    ragged_scales = os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1"
    requested_max_rows = int(
        os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")
    )
    if os.environ.get("MESH_CUTLASS_AUTO_GROW_ROWS", "0") == "1":
        return _reject("MESH_CUTLASS_AUTO_GROW_ROWS=1 resizes the scale layout")
    if _CALLS == 0:
        _CALLS = 1
        print(
            f"fused_coord_quant=active bm={bm} warps={warps} stages={stages} "
            f"ragged_scales={ragged_scales} projection={projection} "
            f"transposed={transposed} K={k} rank={rank} "
            f"lora_epilogue={bool(lora_epilogue)}",
            flush=True,
        )
    quant_max_rows = _safe_group_row_capacity(
        int(max_rows_per_group), requested_max_rows
    )

    first_live = factor_b if transposed else factor_a
    first_anchor = anchor_b if transposed else anchor_a
    second_live = factor_a if transposed else factor_b
    second_anchor = anchor_a if transposed else anchor_b

    row_ids = None
    if source_row_ids is not None:
        row_ids = source_row_ids.reshape(-1).to(
            device=x.device, dtype=torch.long
        ).contiguous()
    gate = (
        input_relu2_grad_gate.contiguous()
        if input_relu2_grad_gate is not None
        else None
    )

    if precomputed is None:
        quantized, swizzled, live_coordinates, anchor_coordinates = (
            fused_quant_pair_coordinates(
                x.contiguous(),
                first_live.contiguous(),
                first_anchor.contiguous(),
                direct_map,
                total_tiles,
                bm=bm,
                max_rows_per_group=quant_max_rows,
                ragged_scales=ragged_scales,
                transposed=transposed,
                row_ids=row_ids,
                relu2=bool(input_relu2),
                relu2_grad_gate=gate,
                column_scales=column_scales,
            )
        )
    else:
        quantized, swizzled, live_coordinates, anchor_coordinates = precomputed
    quant_column_scaled = column_scales is not None

    if lora_epilogue:
        # BOTH optimizations. The single fused kernel above already produced
        # the MXFP8 operand bytes, the swizzled scales and both coordinate
        # slabs; hand all of them to the fused-epilogue GEMM so the whole
        # projection costs one Triton launch plus one CUTLASS launch. Neither
        # the separate coordinate kernel nor the separate product-difference
        # reduce runs at all.
        epilogue_second_live = second_live
        epilogue_second_anchor = second_anchor
        if transposed:
            # [E, R, N] -> [E, N, R]: the epilogue stages the second factor in
            # shared memory and the pre-transposed layout is a contiguous read.
            epilogue_second_live = (
                epilogue_second_live.transpose(1, 2).contiguous()
            )
            epilogue_second_anchor = (
                epilogue_second_anchor.transpose(1, 2).contiguous()
            )
        composed = _base_grouped_linear(
            state,
            x,
            offsets,
            counts,
            tile_map,
            projection=projection,
            transposed=transposed,
            max_rows_per_group=max_rows_per_group,
            prefetch_projection=prefetch_projection,
            input_relu2=input_relu2,
            input_relu2_grad_gate=input_relu2_grad_gate,
            source_row_ids=source_row_ids,
            precomputed_quant=(quantized, swizzled, quant_max_rows),
            quant_column_scaled=quant_column_scaled,
            lora_live_coordinates=live_coordinates,
            lora_anchor_coordinates=anchor_coordinates,
            lora_second_live=epilogue_second_live,
            lora_second_anchor=epilogue_second_anchor,
            lora_scale=scale,
            lora_transposed=False,
            t2_next=t2_next,
        )
        if composed.shape != (
            int(live_coordinates.shape[0]),
            int(output_features),
        ):
            raise ValueError(
                "composed coord/quant + LoRA epilogue produced an output of "
                "the wrong shape"
            )
        return composed, live_coordinates

    output = _base_grouped_linear(
        state,
        x,
        offsets,
        counts,
        tile_map,
        projection=projection,
        transposed=transposed,
        max_rows_per_group=max_rows_per_group,
        prefetch_projection=prefetch_projection,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
        precomputed_quant=(quantized, swizzled, quant_max_rows),
        quant_column_scaled=quant_column_scaled,
    )
    if output.shape != (int(live_coordinates.shape[0]), int(output_features)):
        raise ValueError(
            "fused coord/quant produced a base output of the wrong shape"
        )
    output = output.contiguous()

    default_bn_output = 128 if output_features >= 128 else max(
        16,
        triton.next_power_of_2(output_features),
    )
    bn_output = int(
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_BN",
            str(default_bn_output),
        )
    )
    reduce_warps = int(
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_WARPS",
            "8" if bn_output >= 128 else "4",
        )
    )
    reduce_stages = int(
        os.environ.get("MESH_FEDERATED_RELORA_PAIR_REDUCE_STAGES", "2")
    )
    if bn_output < 16 or bn_output & (bn_output - 1) or bn_output > 128:
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_BN must be a power of two "
            "in [16, 128]"
        )
    if reduce_warps not in {1, 2, 4, 8}:
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_WARPS must be one of "
            "1, 2, 4, or 8"
        )
    if reduce_stages < 1 or reduce_stages > 5:
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_STAGES must be in [1, 5]"
        )
    active, direct_offsets, direct_counts, tile_ends = direct_map
    _grouped_gemm_bf16_pair_reduce_kernel[
        (total_tiles, triton.cdiv(output_features, bn_output))
    ](
        live_coordinates,
        anchor_coordinates,
        second_live.contiguous(),
        second_anchor.contiguous(),
        output,
        active,
        direct_offsets,
        direct_counts,
        tile_ends,
        N=output_features,
        K=rank,
        BM=bm,
        BN=bn_output,
        BK=max(16, triton.next_power_of_2(rank)),
        WEIGHT_TRANSPOSED=transposed,
        N_ACTIVE=int(active.numel()),
        SEARCH_STEPS=max(1, int(active.numel()).bit_length()),
        UPDATE_SCALE=float(scale),
        ADD_SEED=True,
        num_warps=reduce_warps,
        num_stages=reduce_stages,
    )
    return output, live_coordinates
