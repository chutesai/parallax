"""Experimental Triton kernels for frozen low-rank surrogate experts.

The production grouped surrogate path is correct but expensive at rank 32/64:
it sorts assignments, pads per-expert token groups, runs two batched GEMMs, then
gathers/scatters active rows. These kernels keep the same math while avoiding
the padded activation/output tensors.

Surrogate factors are frozen during the training step; refit happens
out-of-band. The route weights remain trainable. For mixed-VJP training the
custom backward also propagates a separately scaled input gradient without
building the padded grouped-BMM autograd graph.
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


if HAS_TRITON:

    @triton.jit
    def _surrogate_hidden_kernel(
        x_ptr,
        eids_ptr,
        tids_ptr,
        starts_ptr,
        ends_ptr,
        w_down_ptr,
        h_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_we: tl.constexpr,
        stride_wd: tl.constexpr,
        stride_wr: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)

        start = tl.load(starts_ptr + group)
        end = tl.load(ends_ptr + group)
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < end
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        expert = tl.load(eids_ptr + start)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            x = tl.load(
                x_ptr + tids[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                w_down_ptr
                + expert * stride_we
                + offs_k[:, None] * stride_wd
                + offs_r[None, :] * stride_wr,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc += tl.dot(x, w.to(x.dtype))

        relu = tl.maximum(acc, 0.0)
        h = relu * relu
        tl.store(
            h_ptr + offs_m[:, None] * rank + offs_r[None, :],
            h.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_r[None, :],
        )

    @triton.jit
    def _surrogate_scatter_kernel(
        h_ptr,
        eids_ptr,
        tids_ptr,
        weights_ptr,
        starts_ptr,
        ends_ptr,
        w_up_ptr,
        offset_ptr,
        out_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_we: tl.constexpr,
        stride_wr: tl.constexpr,
        stride_wd: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        stride_om: tl.constexpr,
        stride_outd: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)
        block_d = tl.program_id(2)

        start = tl.load(starts_ptr + group)
        end = tl.load(ends_ptr + group)
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = offs_m < end
        mask_d = offs_d < d_model

        expert = tl.load(eids_ptr + start)
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        route_w = tl.load(weights_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        h = tl.load(
            h_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        w = tl.load(
            w_up_ptr
            + expert * stride_we
            + offs_r[:, None] * stride_wr
            + offs_d[None, :] * stride_wd,
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        y = tl.dot(h, w.to(h.dtype)).to(tl.float32)
        if HAS_OFFSET:
            offset = tl.load(
                offset_ptr + expert * stride_oe + offs_d * stride_od,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            y += offset[None, :]
        y *= route_w[:, None]
        tl.atomic_add(
            out_ptr + tids[:, None] * stride_om + offs_d[None, :] * stride_outd,
            y,
            sem="relaxed",
            mask=mask_m[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _surrogate_route_weight_grad_kernel(
        x_ptr,
        grad_out_ptr,
        eids_ptr,
        tids_ptr,
        order_ptr,
        starts_ptr,
        ends_ptr,
        w_down_ptr,
        w_up_ptr,
        offset_ptr,
        grad_weights_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_gm: tl.constexpr,
        stride_gd: tl.constexpr,
        stride_wde: tl.constexpr,
        stride_wdd: tl.constexpr,
        stride_wdr: tl.constexpr,
        stride_wue: tl.constexpr,
        stride_wur: tl.constexpr,
        stride_wud: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)

        start = tl.load(starts_ptr + group)
        end = tl.load(ends_ptr + group)
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < end
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        original_pos = tl.load(order_ptr + offs_m, mask=mask_m, other=0)
        expert = tl.load(eids_ptr + start)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        hidden = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        grad_hidden = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        offset_utility = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            x = tl.load(
                x_ptr + tids[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_down = tl.load(
                w_down_ptr
                + expert * stride_wde
                + offs_k[:, None] * stride_wdd
                + offs_r[None, :] * stride_wdr,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            hidden += tl.dot(x, w_down.to(x.dtype))

            grad_out = tl.load(
                grad_out_ptr
                + tids[:, None] * stride_gm
                + offs_k[None, :] * stride_gd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_up_t = tl.load(
                w_up_ptr
                + expert * stride_wue
                + offs_r[None, :] * stride_wur
                + offs_k[:, None] * stride_wud,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            grad_hidden += tl.dot(grad_out, w_up_t.to(grad_out.dtype))
            if HAS_OFFSET:
                offset = tl.load(
                    offset_ptr + expert * stride_oe + offs_k * stride_od,
                    mask=mask_k,
                    other=0.0,
                )
                offset_utility += tl.sum(
                    grad_out.to(tl.float32) * offset[None, :].to(tl.float32),
                    axis=1,
                )

        relu = tl.maximum(hidden, 0.0)
        surrogate_hidden = relu * relu
        grad_weight = tl.sum(surrogate_hidden * grad_hidden, axis=1) + offset_utility
        tl.store(grad_weights_ptr + original_pos, grad_weight, mask=mask_m)

    @triton.jit
    def _surrogate_input_grad_hidden_kernel(
        x_ptr,
        grad_out_ptr,
        eids_ptr,
        tids_ptr,
        order_ptr,
        route_weights_ptr,
        input_coefficients_ptr,
        starts_ptr,
        ends_ptr,
        w_down_ptr,
        w_up_ptr,
        offset_ptr,
        grad_hidden_ptr,
        grad_weights_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_gm: tl.constexpr,
        stride_gd: tl.constexpr,
        stride_wde: tl.constexpr,
        stride_wdd: tl.constexpr,
        stride_wdr: tl.constexpr,
        stride_wue: tl.constexpr,
        stride_wur: tl.constexpr,
        stride_wud: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        WRITE_GRAD_WEIGHTS: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)

        start = tl.load(starts_ptr + group)
        end = tl.load(ends_ptr + group)
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < end
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        expert = tl.load(eids_ptr + start)
        vjp_scale = tl.load(
            route_weights_ptr + offs_m, mask=mask_m, other=0.0
        ).to(tl.float32) * tl.load(
            input_coefficients_ptr + offs_m, mask=mask_m, other=0.0
        ).to(tl.float32)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        surrogate_hidden = tl.load(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        preactivation = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        grad_hidden = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        offset_utility = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            x = tl.load(
                x_ptr + tids[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_down = tl.load(
                w_down_ptr
                + expert * stride_wde
                + offs_k[:, None] * stride_wdd
                + offs_r[None, :] * stride_wdr,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            preactivation += tl.dot(x, w_down.to(x.dtype))

            grad_out = tl.load(
                grad_out_ptr
                + tids[:, None] * stride_gm
                + offs_k[None, :] * stride_gd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_up_t = tl.load(
                w_up_ptr
                + expert * stride_wue
                + offs_r[None, :] * stride_wur
                + offs_k[:, None] * stride_wud,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            grad_hidden += tl.dot(grad_out, w_up_t.to(grad_out.dtype))
            if HAS_OFFSET:
                offset = tl.load(
                    offset_ptr + expert * stride_oe + offs_k * stride_od,
                    mask=mask_k,
                    other=0.0,
                )
                offset_utility += tl.sum(
                    grad_out.to(tl.float32) * offset[None, :].to(tl.float32),
                    axis=1,
                )

        if WRITE_GRAD_WEIGHTS:
            original_pos = tl.load(order_ptr + offs_m, mask=mask_m, other=0)
            grad_weight = tl.sum(surrogate_hidden * grad_hidden, axis=1) + offset_utility
            tl.store(grad_weights_ptr + original_pos, grad_weight, mask=mask_m)

        grad_preactivation = (
            grad_hidden
            * (2.0 * tl.maximum(preactivation, 0.0))
            * vjp_scale[:, None]
        )
        tl.store(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            grad_preactivation.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_r[None, :],
        )

    @triton.jit
    def _surrogate_input_grad_scatter_kernel(
        grad_hidden_ptr,
        eids_ptr,
        tids_ptr,
        starts_ptr,
        ends_ptr,
        w_down_ptr,
        grad_x_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_wde: tl.constexpr,
        stride_wdd: tl.constexpr,
        stride_wdr: tl.constexpr,
        stride_gxm: tl.constexpr,
        stride_gxd: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)
        block_d = tl.program_id(2)

        start = tl.load(starts_ptr + group)
        end = tl.load(ends_ptr + group)
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = offs_m < end
        mask_d = offs_d < d_model
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        expert = tl.load(eids_ptr + start)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        grad_hidden = tl.load(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        w_down_t = tl.load(
            w_down_ptr
            + expert * stride_wde
            + offs_d[None, :] * stride_wdd
            + offs_r[:, None] * stride_wdr,
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        grad_x = tl.dot(grad_hidden, w_down_t.to(grad_hidden.dtype)).to(tl.float32)
        tl.atomic_add(
            grad_x_ptr
            + tids[:, None] * stride_gxm
            + offs_d[None, :] * stride_gxd,
            grad_x,
            sem="relaxed",
            mask=mask_m[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _direct_tile_location(
        tile,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        total_tiles = tl.load(tile_ends_ptr + N_EXPERTS - 1)
        valid_tile = tile < total_tiles
        lo = 0
        hi = N_EXPERTS
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            mid_safe = tl.minimum(mid, N_EXPERTS - 1)
            mid_end = tl.load(tile_ends_ptr + mid_safe)
            move_right = (mid < N_EXPERTS) & (tile >= mid_end)
            lo = tl.where(move_right, mid + 1, lo)
            hi = tl.where(move_right, hi, mid)

        expert = tl.minimum(lo, N_EXPERTS - 1)
        previous_tile_end = tl.load(
            tile_ends_ptr + expert - 1,
            mask=expert > 0,
            other=0,
        )
        start = tl.load(starts_ptr + expert)
        count = tl.load(counts_ptr + expert)
        block_m = tile - previous_tile_end
        return expert, start, start + count, block_m, valid_tile

    @triton.jit
    def _surrogate_hidden_direct_kernel(
        x_ptr,
        tids_ptr,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        w_down_ptr,
        h_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_we: tl.constexpr,
        stride_wd: tl.constexpr,
        stride_wr: tl.constexpr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        tile = tl.program_id(0)
        expert, start, end, block_m, valid_tile = _direct_tile_location(
            tile,
            starts_ptr,
            counts_ptr,
            tile_ends_ptr,
            N_EXPERTS,
            SEARCH_STEPS,
            BLOCK_M,
        )
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = valid_tile & (offs_m < end)
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            x = tl.load(
                x_ptr + tids[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                w_down_ptr
                + expert * stride_we
                + offs_k[:, None] * stride_wd
                + offs_r[None, :] * stride_wr,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc += tl.dot(x, w.to(x.dtype))

        relu = tl.maximum(acc, 0.0)
        tl.store(
            h_ptr + offs_m[:, None] * rank + offs_r[None, :],
            (relu * relu).to(tl.bfloat16),
            mask=mask_m[:, None] & mask_r[None, :],
        )

    @triton.jit
    def _surrogate_scatter_direct_kernel(
        h_ptr,
        tids_ptr,
        weights_ptr,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        w_up_ptr,
        offset_ptr,
        out_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_we: tl.constexpr,
        stride_wr: tl.constexpr,
        stride_wd: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        stride_om: tl.constexpr,
        stride_outd: tl.constexpr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        tile = tl.program_id(0)
        block_d = tl.program_id(1)
        expert, start, end, block_m, valid_tile = _direct_tile_location(
            tile,
            starts_ptr,
            counts_ptr,
            tile_ends_ptr,
            N_EXPERTS,
            SEARCH_STEPS,
            BLOCK_M,
        )
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = valid_tile & (offs_m < end)
        mask_d = offs_d < d_model
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        route_w = tl.load(weights_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        h = tl.load(
            h_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        w = tl.load(
            w_up_ptr
            + expert * stride_we
            + offs_r[:, None] * stride_wr
            + offs_d[None, :] * stride_wd,
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        y = tl.dot(h, w.to(h.dtype)).to(tl.float32)
        if HAS_OFFSET:
            offset = tl.load(
                offset_ptr + expert * stride_oe + offs_d * stride_od,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            y += offset[None, :]
        y *= route_w[:, None]
        tl.atomic_add(
            out_ptr + tids[:, None] * stride_om + offs_d[None, :] * stride_outd,
            y,
            sem="relaxed",
            mask=mask_m[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _surrogate_route_weight_grad_saved_hidden_direct_kernel(
        hidden_ptr,
        grad_out_ptr,
        tids_ptr,
        order_ptr,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        w_up_ptr,
        offset_ptr,
        grad_weights_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_gm: tl.constexpr,
        stride_gd: tl.constexpr,
        stride_wue: tl.constexpr,
        stride_wur: tl.constexpr,
        stride_wud: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        tile = tl.program_id(0)
        expert, start, end, block_m, valid_tile = _direct_tile_location(
            tile,
            starts_ptr,
            counts_ptr,
            tile_ends_ptr,
            N_EXPERTS,
            SEARCH_STEPS,
            BLOCK_M,
        )
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = valid_tile & (offs_m < end)
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        original_pos = tl.load(order_ptr + offs_m, mask=mask_m, other=0)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        surrogate_hidden = tl.load(
            hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_hidden = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        offset_utility = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            grad_out = tl.load(
                grad_out_ptr
                + tids[:, None] * stride_gm
                + offs_k[None, :] * stride_gd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_up_t = tl.load(
                w_up_ptr
                + expert * stride_wue
                + offs_r[None, :] * stride_wur
                + offs_k[:, None] * stride_wud,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            grad_hidden += tl.dot(grad_out, w_up_t.to(grad_out.dtype))
            if HAS_OFFSET:
                offset = tl.load(
                    offset_ptr + expert * stride_oe + offs_k * stride_od,
                    mask=mask_k,
                    other=0.0,
                )
                offset_utility += tl.sum(
                    grad_out.to(tl.float32) * offset[None, :].to(tl.float32),
                    axis=1,
                )

        grad_weight = tl.sum(surrogate_hidden * grad_hidden, axis=1) + offset_utility
        tl.store(grad_weights_ptr + original_pos, grad_weight, mask=mask_m)

    @triton.jit
    def _surrogate_input_grad_hidden_direct_kernel(
        x_ptr,
        grad_out_ptr,
        tids_ptr,
        order_ptr,
        route_weights_ptr,
        input_coefficients_ptr,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        w_down_ptr,
        w_up_ptr,
        offset_ptr,
        grad_hidden_ptr,
        grad_weights_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_gm: tl.constexpr,
        stride_gd: tl.constexpr,
        stride_wde: tl.constexpr,
        stride_wdd: tl.constexpr,
        stride_wdr: tl.constexpr,
        stride_wue: tl.constexpr,
        stride_wur: tl.constexpr,
        stride_wud: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_od: tl.constexpr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        WRITE_GRAD_WEIGHTS: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        tile = tl.program_id(0)
        expert, start, end, block_m, valid_tile = _direct_tile_location(
            tile,
            starts_ptr,
            counts_ptr,
            tile_ends_ptr,
            N_EXPERTS,
            SEARCH_STEPS,
            BLOCK_M,
        )
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = valid_tile & (offs_m < end)
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)
        vjp_scale = tl.load(
            route_weights_ptr + offs_m, mask=mask_m, other=0.0
        ).to(tl.float32) * tl.load(
            input_coefficients_ptr + offs_m, mask=mask_m, other=0.0
        ).to(tl.float32)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        surrogate_hidden = tl.load(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        preactivation = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        grad_hidden = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        offset_utility = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, d_model, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < d_model
            x = tl.load(
                x_ptr + tids[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_down = tl.load(
                w_down_ptr
                + expert * stride_wde
                + offs_k[:, None] * stride_wdd
                + offs_r[None, :] * stride_wdr,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            preactivation += tl.dot(x, w_down.to(x.dtype))

            grad_out = tl.load(
                grad_out_ptr
                + tids[:, None] * stride_gm
                + offs_k[None, :] * stride_gd,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_up_t = tl.load(
                w_up_ptr
                + expert * stride_wue
                + offs_r[None, :] * stride_wur
                + offs_k[:, None] * stride_wud,
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            )
            grad_hidden += tl.dot(grad_out, w_up_t.to(grad_out.dtype))
            if HAS_OFFSET:
                offset = tl.load(
                    offset_ptr + expert * stride_oe + offs_k * stride_od,
                    mask=mask_k,
                    other=0.0,
                )
                offset_utility += tl.sum(
                    grad_out.to(tl.float32) * offset[None, :].to(tl.float32),
                    axis=1,
                )

        if WRITE_GRAD_WEIGHTS:
            original_pos = tl.load(order_ptr + offs_m, mask=mask_m, other=0)
            grad_weight = tl.sum(surrogate_hidden * grad_hidden, axis=1) + offset_utility
            tl.store(grad_weights_ptr + original_pos, grad_weight, mask=mask_m)

        grad_preactivation = (
            grad_hidden
            * (2.0 * tl.maximum(preactivation, 0.0))
            * vjp_scale[:, None]
        )
        tl.store(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            grad_preactivation.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_r[None, :],
        )

    @triton.jit
    def _surrogate_input_grad_scatter_direct_kernel(
        grad_hidden_ptr,
        tids_ptr,
        starts_ptr,
        counts_ptr,
        tile_ends_ptr,
        w_down_ptr,
        grad_x_ptr,
        d_model: tl.constexpr,
        rank: tl.constexpr,
        stride_wde: tl.constexpr,
        stride_wdd: tl.constexpr,
        stride_wdr: tl.constexpr,
        stride_gxm: tl.constexpr,
        stride_gxd: tl.constexpr,
        N_EXPERTS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        tile = tl.program_id(0)
        block_d = tl.program_id(1)
        expert, start, end, block_m, valid_tile = _direct_tile_location(
            tile,
            starts_ptr,
            counts_ptr,
            tile_ends_ptr,
            N_EXPERTS,
            SEARCH_STEPS,
            BLOCK_M,
        )
        offs_m = start + block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = valid_tile & (offs_m < end)
        mask_d = offs_d < d_model
        tids = tl.load(tids_ptr + offs_m, mask=mask_m, other=0)

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < rank
        grad_hidden = tl.load(
            grad_hidden_ptr + offs_m[:, None] * rank + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        w_down_t = tl.load(
            w_down_ptr
            + expert * stride_wde
            + offs_d[None, :] * stride_wdd
            + offs_r[:, None] * stride_wdr,
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        grad_x = tl.dot(grad_hidden, w_down_t.to(grad_hidden.dtype)).to(tl.float32)
        tl.atomic_add(
            grad_x_ptr
            + tids[:, None] * stride_gxm
            + offs_d[None, :] * stride_gxd,
            grad_x,
            sem="relaxed",
            mask=mask_m[:, None] & mask_d[None, :],
        )


def _block_rank(rank: int) -> int:
    if rank <= 16:
        return 16
    if rank <= 32:
        return 32
    if rank <= 64:
        return 64
    return 128


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(1, value)


def _surrogate_forward_impl(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    token_ids: torch.Tensor,
    weights: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    offset: torch.Tensor | None,
    *,
    output_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], bool]:
    d_model = int(x.shape[1])
    rank = int(w_down.shape[2])
    x = x.contiguous()
    expert_ids = expert_ids.contiguous()
    token_ids = token_ids.contiguous()
    weights = weights.contiguous()
    w_down = w_down.contiguous()
    w_up = w_up.contiguous()
    if offset is not None:
        offset = offset.contiguous()
    offset_ptr = w_up if offset is None else offset
    has_offset = offset is not None

    eids, sort_idx = expert_ids.sort(stable=False)
    tids = token_ids[sort_idx]
    route_w = weights[sort_idx].to(torch.float32)

    block_m = _env_int("MESH_TRITON_SURROGATE_BLOCK_M", 64)
    block_k = _env_int("MESH_TRITON_SURROGATE_BLOCK_K", 64)
    block_d = _env_int("MESH_TRITON_SURROGATE_BLOCK_D", 128)
    block_r = _block_rank(rank)
    h = torch.empty((eids.numel(), rank), dtype=torch.bfloat16, device=x.device)
    out_accum = torch.zeros((x.shape[0], d_model), dtype=torch.float32, device=x.device)

    direct = os.getenv("MESH_TRITON_SURROGATE_DIRECT", "1") != "0"
    if direct:
        n_experts = int(w_down.shape[0])
        counts = torch.bincount(eids, minlength=n_experts)
        ends = counts.cumsum(0)
        starts = ends - counts
        tile_counts = torch.div(counts + block_m - 1, block_m, rounding_mode="floor")
        tile_ends = tile_counts.cumsum(0)
        search_steps = max(1, (n_experts - 1).bit_length())
        max_tiles = triton.cdiv(eids.numel(), block_m) + n_experts

        _surrogate_hidden_direct_kernel[(max_tiles,)](
            x,
            tids,
            starts,
            counts,
            tile_ends,
            w_down,
            h,
            d_model,
            rank,
            x.stride(0),
            x.stride(1),
            w_down.stride(0),
            w_down.stride(1),
            w_down.stride(2),
            N_EXPERTS=n_experts,
            SEARCH_STEPS=search_steps,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
        )
        _surrogate_scatter_direct_kernel[
            (max_tiles, triton.cdiv(d_model, block_d))
        ](
            h,
            tids,
            route_w,
            starts,
            counts,
            tile_ends,
            w_up,
            offset_ptr,
            out_accum,
            d_model,
            rank,
            w_up.stride(0),
            w_up.stride(1),
            w_up.stride(2),
            0 if offset is None else offset.stride(0),
            0 if offset is None else offset.stride(1),
            out_accum.stride(0),
            out_accum.stride(1),
            N_EXPERTS=n_experts,
            SEARCH_STEPS=search_steps,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            HAS_OFFSET=has_offset,
        )
        return out_accum.to(output_dtype or x.dtype), (
            x,
            tids,
            sort_idx,
            starts,
            counts,
            tile_ends,
            w_down,
            w_up,
            offset_ptr,
            h,
            route_w,
        ), True

    if eids.numel() == 1:
        starts = torch.zeros(1, dtype=torch.long, device=x.device)
        ends = torch.ones(1, dtype=torch.long, device=x.device)
    else:
        changes = torch.where(eids[1:] != eids[:-1])[0] + 1
        starts = torch.cat([eids.new_zeros(1), changes])
        ends = torch.cat([changes, torch.tensor([eids.numel()], device=x.device)])

    n_groups = int(starts.numel())
    max_group = int((ends - starts).max().item())
    max_group_blocks = triton.cdiv(max_group, block_m)

    _surrogate_hidden_kernel[(n_groups, max_group_blocks)](
        x,
        eids,
        tids,
        starts,
        ends,
        w_down,
        h,
        d_model,
        rank,
        x.stride(0),
        x.stride(1),
        w_down.stride(0),
        w_down.stride(1),
        w_down.stride(2),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
    )
    _surrogate_scatter_kernel[(n_groups, max_group_blocks, triton.cdiv(d_model, block_d))](
        h,
        eids,
        tids,
        route_w,
        starts,
        ends,
        w_up,
        offset_ptr,
        out_accum,
        d_model,
        rank,
        w_up.stride(0),
        w_up.stride(1),
        w_up.stride(2),
        0 if offset is None else offset.stride(0),
        0 if offset is None else offset.stride(1),
        out_accum.stride(0),
        out_accum.stride(1),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        HAS_OFFSET=has_offset,
    )
    return out_accum.to(output_dtype or x.dtype), (
        x,
        eids,
        tids,
        sort_idx,
        starts,
        ends,
        w_down,
        w_up,
        offset_ptr,
        h,
        route_w,
    ), False


class _FrozenSurrogateAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        token_ids: torch.Tensor,
        weights: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        offset: torch.Tensor | None,
        input_vjp_coefficients: torch.Tensor | None,
        output_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        out, saved, direct = _surrogate_forward_impl(
            x,
            expert_ids,
            token_ids,
            weights,
            w_down,
            w_up,
            offset,
            output_dtype=output_dtype,
        )
        order = saved[2] if direct else saved[3]
        if input_vjp_coefficients is None:
            sorted_input_coefficients = torch.empty(
                0, dtype=torch.float32, device=x.device
            )
        else:
            sorted_input_coefficients = input_vjp_coefficients.contiguous().index_select(
                0, order
            ).to(torch.float32)
        ctx.save_for_backward(*saved, sorted_input_coefficients)
        ctx.direct = direct
        ctx.has_input_vjp = input_vjp_coefficients is not None
        ctx.weights_dtype = weights.dtype
        ctx.num_weights = int(weights.numel())
        ctx.has_offset = offset is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.direct:
            (
                x,
                tids,
                order,
                starts,
                counts,
                tile_ends,
                w_down,
                w_up,
                offset,
                hidden,
                route_weights,
                input_coefficients,
            ) = ctx.saved_tensors
            eids = ends = None
        else:
            (
                x,
                eids,
                tids,
                order,
                starts,
                ends,
                w_down,
                w_up,
                offset,
                hidden,
                route_weights,
                input_coefficients,
            ) = ctx.saved_tensors
            counts = tile_ends = None
        d_model = int(x.shape[1])
        rank = int(w_down.shape[2])
        block_m = _env_int("MESH_TRITON_SURROGATE_BLOCK_M", 64)
        block_k = _env_int("MESH_TRITON_SURROGATE_BLOCK_K", 64)
        block_d = _env_int("MESH_TRITON_SURROGATE_BLOCK_D", 128)
        block_r = _block_rank(rank)
        grad_out = grad_out.contiguous()
        grad_weights = None
        if ctx.needs_input_grad[3]:
            grad_weights = torch.empty(
                ctx.num_weights, dtype=torch.float32, device=x.device
            )
        needs_input_vjp = ctx.has_input_vjp and ctx.needs_input_grad[0]
        if ctx.direct and grad_weights is not None and not needs_input_vjp:
            assert counts is not None and tile_ends is not None
            n_experts = int(w_down.shape[0])
            search_steps = max(1, (n_experts - 1).bit_length())
            max_tiles = triton.cdiv(ctx.num_weights, block_m) + n_experts
            _surrogate_route_weight_grad_saved_hidden_direct_kernel[(max_tiles,)](
                hidden,
                grad_out,
                tids,
                order,
                starts,
                counts,
                tile_ends,
                w_up,
                offset,
                grad_weights,
                d_model,
                rank,
                grad_out.stride(0),
                grad_out.stride(1),
                w_up.stride(0),
                w_up.stride(1),
                w_up.stride(2),
                0 if not ctx.has_offset else offset.stride(0),
                0 if not ctx.has_offset else offset.stride(1),
                N_EXPERTS=n_experts,
                SEARCH_STEPS=search_steps,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                BLOCK_R=block_r,
                HAS_OFFSET=ctx.has_offset,
            )
        elif grad_weights is not None and not needs_input_vjp:
            assert eids is not None and ends is not None
            max_group = int((ends - starts).max().item())
            max_group_blocks = triton.cdiv(max_group, block_m)
            _surrogate_route_weight_grad_kernel[(int(starts.numel()), max_group_blocks)](
                x,
                grad_out,
                eids,
                tids,
                order,
                starts,
                ends,
                w_down,
                w_up,
                offset,
                grad_weights,
                d_model,
                rank,
                x.stride(0),
                x.stride(1),
                grad_out.stride(0),
                grad_out.stride(1),
                w_down.stride(0),
                w_down.stride(1),
                w_down.stride(2),
                w_up.stride(0),
                w_up.stride(1),
                w_up.stride(2),
                0 if not ctx.has_offset else offset.stride(0),
                0 if not ctx.has_offset else offset.stride(1),
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                BLOCK_R=block_r,
                HAS_OFFSET=ctx.has_offset,
            )

        grad_x = None
        if needs_input_vjp:
            grad_x_accum = torch.zeros(
                x.shape, dtype=torch.float32, device=x.device
            )
            if ctx.direct:
                assert counts is not None and tile_ends is not None
                n_experts = int(w_down.shape[0])
                search_steps = max(1, (n_experts - 1).bit_length())
                max_tiles = triton.cdiv(ctx.num_weights, block_m) + n_experts
                _surrogate_input_grad_hidden_direct_kernel[(max_tiles,)](
                    x,
                    grad_out,
                    tids,
                    order,
                    route_weights,
                    input_coefficients,
                    starts,
                    counts,
                    tile_ends,
                    w_down,
                    w_up,
                    offset,
                    hidden,
                    grad_weights if grad_weights is not None else route_weights,
                    d_model,
                    rank,
                    x.stride(0),
                    x.stride(1),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    w_down.stride(0),
                    w_down.stride(1),
                    w_down.stride(2),
                    w_up.stride(0),
                    w_up.stride(1),
                    w_up.stride(2),
                    0 if not ctx.has_offset else offset.stride(0),
                    0 if not ctx.has_offset else offset.stride(1),
                    N_EXPERTS=n_experts,
                    SEARCH_STEPS=search_steps,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    BLOCK_R=block_r,
                    WRITE_GRAD_WEIGHTS=grad_weights is not None,
                    HAS_OFFSET=ctx.has_offset,
                )
                _surrogate_input_grad_scatter_direct_kernel[
                    (max_tiles, triton.cdiv(d_model, block_d))
                ](
                    hidden,
                    tids,
                    starts,
                    counts,
                    tile_ends,
                    w_down,
                    grad_x_accum,
                    d_model,
                    rank,
                    w_down.stride(0),
                    w_down.stride(1),
                    w_down.stride(2),
                    grad_x_accum.stride(0),
                    grad_x_accum.stride(1),
                    N_EXPERTS=n_experts,
                    SEARCH_STEPS=search_steps,
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    BLOCK_R=block_r,
                )
            else:
                assert eids is not None and ends is not None
                max_group = int((ends - starts).max().item())
                max_group_blocks = triton.cdiv(max_group, block_m)
                grid = (int(starts.numel()), max_group_blocks)
                _surrogate_input_grad_hidden_kernel[grid](
                    x,
                    grad_out,
                    eids,
                    tids,
                    order,
                    route_weights,
                    input_coefficients,
                    starts,
                    ends,
                    w_down,
                    w_up,
                    offset,
                    hidden,
                    grad_weights if grad_weights is not None else route_weights,
                    d_model,
                    rank,
                    x.stride(0),
                    x.stride(1),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    w_down.stride(0),
                    w_down.stride(1),
                    w_down.stride(2),
                    w_up.stride(0),
                    w_up.stride(1),
                    w_up.stride(2),
                    0 if not ctx.has_offset else offset.stride(0),
                    0 if not ctx.has_offset else offset.stride(1),
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    BLOCK_R=block_r,
                    WRITE_GRAD_WEIGHTS=grad_weights is not None,
                    HAS_OFFSET=ctx.has_offset,
                )
                _surrogate_input_grad_scatter_kernel[
                    (
                        int(starts.numel()),
                        max_group_blocks,
                        triton.cdiv(d_model, block_d),
                    )
                ](
                    hidden,
                    eids,
                    tids,
                    starts,
                    ends,
                    w_down,
                    grad_x_accum,
                    d_model,
                    rank,
                    w_down.stride(0),
                    w_down.stride(1),
                    w_down.stride(2),
                    grad_x_accum.stride(0),
                    grad_x_accum.stride(1),
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    BLOCK_R=block_r,
                )
            grad_x = grad_x_accum.to(x.dtype)

        grad_weights_out = (
            None if grad_weights is None else grad_weights.to(ctx.weights_dtype)
        )
        return (
            grad_x,
            None,
            None,
            grad_weights_out,
            None,
            None,
            None,
            None,
            None,
        )


def surrogate_forward(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    token_ids: torch.Tensor,
    weights: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    offset: torch.Tensor | None = None,
    input_vjp_coefficients: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Run frozen low-rank surrogate assignments with Triton.

    Surrogate factors are stop-gradient, while routing weights retain their
    exact gradient. When ``input_vjp_coefficients`` is provided, each sorted
    assignment propagates ``coefficient * route_weight * J_surrogate`` to the
    input without changing its forward value or routing-weight gradient.
    Returns None when inputs are unsupported so callers can fall back.
    """
    if not HAS_TRITON:
        return None
    if not (x.is_cuda and expert_ids.is_cuda and token_ids.is_cuda and weights.is_cuda):
        return None
    if not (w_down.is_cuda and w_up.is_cuda):
        return None
    if x.dim() != 2 or w_down.dim() != 3 or w_up.dim() != 3:
        return None
    if expert_ids.numel() == 0:
        return torch.zeros_like(x)

    d_model = int(x.shape[1])
    rank = int(w_down.shape[2])
    if w_down.shape[1] != d_model or w_up.shape[1] != rank or w_up.shape[2] != d_model:
        return None
    if rank > 128:
        return None
    if offset is not None:
        if not offset.is_cuda or offset.dim() != 2:
            return None
        if offset.shape != (w_down.shape[0], d_model):
            return None

    if input_vjp_coefficients is not None:
        if not input_vjp_coefficients.is_cuda:
            return None
        if input_vjp_coefficients.dim() != 1:
            return None
        if input_vjp_coefficients.numel() != weights.numel():
            return None

    needs_input_vjp = input_vjp_coefficients is not None and x.requires_grad
    if torch.is_grad_enabled() and (weights.requires_grad or needs_input_vjp):
        return _FrozenSurrogateAutograd.apply(
            x,
            expert_ids,
            token_ids,
            weights,
            w_down,
            w_up,
            offset,
            input_vjp_coefficients,
            output_dtype,
        )
    out, _, _ = _surrogate_forward_impl(
        x,
        expert_ids,
        token_ids,
        weights,
        w_down,
        w_up,
        offset,
        output_dtype=output_dtype,
    )
    return out
