"""Native low-precision GEMM kernels for ternary experts on SM120.

Ternary weights (values in {-alpha, 0, +alpha}) are EXACTLY representable in
both e4m3 and e2m1 once alpha is factored out: the weight side of these GEMMs
has zero quantization error. Only dynamic activations are quantized (per-row
e4m3 scales for the mixed FP8xFP4 grouped path, per-32-block ue8m0 scales for
the dense MXFP4 path), and their inverse scales are applied outside the MMA.
Both paths therefore hit native SM120 tensor-core instructions without
materializing BF16 expert weights:

  * fp8  : mma.m16n8k32.e4m3.e4m3  (~537 TFLOPs measured w/ fp32 accum;
           the ACC16 variant accumulates BK-deep in fp16 and promotes to
           fp32 per K-tile — DeepSeek-style two-level accumulation — to
           unlock the full-rate fp16-accumulator path)
  * mxfp4: mma.kind::mxf4nvf4.block_scale (e2m1 x e2m1, ue8m0 scales;
           ~603 TFLOPs measured untuned)

Provided entry points:
  * quantize_rows_e4m3 / quantize_rows_mxfp4  — activation quantizers
  * pack_ternary_e2m1                          — exact ternary -> packed e2m1
  * ternary_gemm(x, w_ternary, alpha, fmt)     — dense y = x @ (alpha T)^T
  * grouped_ternary_gemm(...)                  — expert-sorted varlen grouped
        GEMM used for native forward and dgrad with persistent FP4 weights
  * TernaryNativeLinearFn / ternary_linear_forward — STE autograd wrapper
        (native forward, bf16 dgrad/wgrad so shadow-weight training is
        unchanged)
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional CUDA-only dependency
    triton = None
    tl = None
    HAS_TRITON = False


FP8_MAX = 448.0


def fused_route_backward(
    grad_output: torch.Tensor,
    expert_output: torch.Tensor,
    token_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    sort_order: torch.Tensor,
    *,
    output: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse assignment gather, router-weight gradient, and weighted dY.

    ``expert_output`` is the unweighted, expert-sorted output. The returned
    dY has the same sorted layout, while routing-weight gradients are written
    directly in the original flat-assignment order.
    """
    dy, grad_weights, _, _ = _fused_route_backward_impl(
        grad_output,
        expert_output,
        token_ids,
        routing_weights,
        sort_order,
        quantize_dy=False,
        output=output,
    )
    return dy, grad_weights


def fused_route_backward_cached_output(
    grad_output: torch.Tensor,
    expert_output_q: torch.Tensor,
    expert_output_scales: torch.Tensor,
    token_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    sort_order: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route backward from a row-scaled E4M3 expert-output cache.

    The live token path still consumes the BF16 expert output. Only the later
    router-weight dot product reads this compact cache; dY remains identical
    to :func:`fused_route_backward`.
    """
    dy, grad_weights, _, _ = _fused_route_backward_impl(
        grad_output,
        expert_output_q,
        token_ids,
        routing_weights,
        sort_order,
        quantize_dy=False,
        expert_output_scales=expert_output_scales,
    )
    return dy, grad_weights


def fused_route_backward_quantized(
    grad_output: torch.Tensor,
    expert_output: torch.Tensor,
    token_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    sort_order: torch.Tensor,
    *,
    column_scales: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route backward plus the exact row-scaled E4M3 encoding of BF16 dY.

    ``column_scales`` (fp32 ``[groups, d_model]``) with ``group_offsets`` /
    ``group_counts`` folds the T2 row scales of the down projection into the
    quantized dY (the transposed GEMM's contraction axis); the BF16 dY the
    adapters consume stays unscaled."""
    return _fused_route_backward_impl(
        grad_output,
        expert_output,
        token_ids,
        routing_weights,
        sort_order,
        quantize_dy=True,
        column_scales=column_scales,
        group_offsets=group_offsets,
        group_counts=group_counts,
    )


def _fused_route_backward_impl(
    grad_output: torch.Tensor,
    expert_output: torch.Tensor,
    token_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    sort_order: torch.Tensor,
    *,
    quantize_dy: bool,
    expert_output_scales: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    column_scales: Optional[torch.Tensor] = None,
    group_offsets: Optional[torch.Tensor] = None,
    group_counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not (HAS_TRITON and grad_output.is_cuda):
        raise RuntimeError("fused route backward requires CUDA Triton")
    if column_scales is not None:
        if not quantize_dy:
            raise ValueError("column_scales require quantize_dy")
        if group_offsets is None or group_counts is None:
            raise ValueError("column_scales require group_offsets and group_counts")
        column_scales = column_scales.contiguous()
        if column_scales.dtype != torch.float32 or column_scales.ndim != 2 \
                or int(column_scales.shape[1]) != int(expert_output.shape[1]) \
                or int(column_scales.shape[0]) != int(group_offsets.numel()):
            raise ValueError("column_scales must be fp32 [groups, d_model]")
    if expert_output.ndim != 2 or grad_output.ndim != 2:
        raise ValueError("grad_output and expert_output must be rank-2")
    n_assign, d_model = (int(v) for v in expert_output.shape)
    if d_model != int(grad_output.shape[1]):
        raise ValueError("expert and output gradient dimensions differ")
    if any(int(t.numel()) != n_assign for t in (token_ids, routing_weights, sort_order)):
        raise ValueError("assignment metadata length mismatch")
    if d_model > 8192:
        raise ValueError("fused route backward supports d_model <= 8192")
    cached_output = expert_output_scales is not None
    if cached_output:
        if expert_output.dtype != torch.uint8:
            raise ValueError("cached expert output must be uint8 E4M3 bytes")
        assert expert_output_scales is not None
        if (
            expert_output_scales.ndim != 1
            or int(expert_output_scales.numel()) != n_assign
            or expert_output_scales.dtype != torch.float32
            or expert_output_scales.device != expert_output.device
        ):
            raise ValueError(
                "cached expert-output scales must be FP32 [n_assign]"
            )
        expert_output_scales = expert_output_scales.contiguous()
    elif expert_output.dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("expert output must be BF16/FP16 or cached uint8")

    token_ids = token_ids.contiguous()
    routing_weights = routing_weights.contiguous()
    sort_order = sort_order.contiguous()
    expert_output = expert_output.contiguous()
    if output is None:
        dy = torch.empty(
            (n_assign, d_model),
            dtype=grad_output.dtype,
            device=expert_output.device,
        )
    else:
        if (
            output.shape != (n_assign, d_model)
            or output.dtype != grad_output.dtype
            or output.device != expert_output.device
            or not output.is_contiguous()
        ):
            raise ValueError(
                "route backward output must be contiguous and match dY"
            )
        if cached_output and output.data_ptr() == expert_output.data_ptr():
            raise ValueError(
                "uint8 route-output cache cannot alias the BF16 dY output"
            )
        dy = output
    grad_weights = torch.empty_like(routing_weights)
    dy_q = torch.empty_like(dy, dtype=torch.uint8) if quantize_dy else None
    dy_scales = (
        torch.empty(n_assign, device=dy.device, dtype=torch.float32)
        if quantize_dy
        else None
    )
    block_d = triton.next_power_of_2(d_model)
    groups = int(group_offsets.numel()) if column_scales is not None else 1
    _fused_route_backward_kernel[(n_assign,)](
        grad_output,
        expert_output,
        (
            expert_output_scales
            if expert_output_scales is not None
            else grad_weights
        ),
        token_ids,
        routing_weights,
        sort_order,
        dy,
        grad_weights,
        dy_q if dy_q is not None else dy,
        dy_scales if dy_scales is not None else grad_weights,
        column_scales if column_scales is not None else grad_weights,
        group_offsets.contiguous() if column_scales is not None else token_ids,
        group_counts.contiguous() if column_scales is not None else token_ids,
        n_assign,
        d_model,
        grad_output.stride(0),
        grad_output.stride(1),
        expert_output.stride(0),
        expert_output.stride(1),
        BLOCK_D=block_d,
        CACHED_EXPERT_OUTPUT=cached_output,
        QUANTIZE_DY=quantize_dy,
        COL_SCALES=column_scales is not None,
        GROUPS=groups,
        SEARCH_STEPS=max(1, groups.bit_length()),
        num_warps=8 if block_d >= 1024 else 4,
    )
    return dy, grad_weights, dy_q, dy_scales


if HAS_TRITON:

    @triton.jit
    def _sr_uniform01(seed, gidx):
        """Uniform [0,1) as a pure function of (seed, global element index).

        ``lowbias32`` (5 integer ops) rather than ``tl.rand``. Philox costs
        +36% to +92% on these quantizers; this hash costs +0.05% at
        owner-shard geometry and is statistically indistinguishable from
        Philox here (bias tables match to three decimals).
        """

        h = (gidx ^ seed).to(tl.uint32)
        h = h ^ (h >> 16)
        h = h * 0x7FEB352D
        h = h ^ (h >> 15)
        h = h * 0x846CA68B
        h = h ^ (h >> 16)
        # Construct a float in [1,2) from the mantissa, then shift to [0,1).
        bits = (h & 0x007FFFFF) | 0x3F800000
        return bits.to(tl.int32).to(tl.float32, bitcast=True) - 1.0

    @triton.jit
    def _sr_global_index(source_row, offsets, K: tl.constexpr):
        """Global element index, identical for gathered and ungathered rows.

        ``source_row`` is int64 on the indexed path and int32 otherwise, so it
        is widened unconditionally before the wrap to keep the two paths
        bit-identical for the same source row.
        """

        return (source_row.to(tl.int64) * K + offsets).to(tl.uint32)

    @triton.jit
    def _sr_e2m1_code(magnitude, u):
        """Stochastically rounded e2m1 magnitude code in [0, 7].

        ``SR_EXACT`` brackets the magnitude by the two adjacent e2m1 levels
        (0, .5, 1, 1.5, 2, 3, 4, 6) and rounds up with probability
        ``(m - lo) / (hi - lo)``. This is unbiased everywhere, including just
        above a binade boundary where an additive ULP dither is not: at
        m = 2+eps the dither spans [1.5, 3] and lands on 1.5 a quarter of the
        time, for a -6% local mean offset.
        """

        # Indicator chain against the levels themselves (not the midpoints).
        c1 = (magnitude >= 0.5).to(tl.int32)
        c2 = (magnitude >= 1.0).to(tl.int32)
        c3 = (magnitude >= 1.5).to(tl.int32)
        c4 = (magnitude >= 2.0).to(tl.int32)
        c5 = (magnitude >= 3.0).to(tl.int32)
        c6 = (magnitude >= 4.0).to(tl.int32)
        c7 = (magnitude >= 6.0).to(tl.int32)
        code_lo = c1 + c2 + c3 + c4 + c5 + c6 + c7
        lo = (
            0.5 * c1.to(tl.float32)
            + 0.5 * c2.to(tl.float32)
            + 0.5 * c3.to(tl.float32)
            + 0.5 * c4.to(tl.float32)
            + 1.0 * c5.to(tl.float32)
            + 1.0 * c6.to(tl.float32)
            + 2.0 * c7.to(tl.float32)
        )
        step = 0.5 + 0.5 * c4.to(tl.float32) + 1.0 * c6.to(tl.float32)
        probability = (magnitude - lo) / step
        return tl.minimum(code_lo + (u < probability).to(tl.int32), 7)

    @triton.jit
    def _sr_e4m3_value(scaled, u):
        """Stochastically rounded e4m3 value, exact lo/hi interpolation.

        Brackets ``|scaled|`` by the two adjacent e4m3 levels and rounds up
        with probability ``(m - lo) / (hi - lo)``. Normals truncate the fp32
        mantissa to e4m3's 3 bits; subnormals (below 2^-6) sit on a uniform
        2^-9 ladder. The saturating clamp is mandatory: without it the dither
        can push a value that sits at 448 past the e4m3 maximum and encode a
        NaN.
        """

        magnitude = tl.abs(scaled)
        bits = magnitude.to(tl.int32, bitcast=True)
        # Clear the 20 fp32 mantissa bits below e4m3's 3, i.e. truncate toward
        # zero. ``magnitude`` is non-negative so this stays in positive int32.
        truncated = (bits - (bits & 0x000FFFFF)).to(tl.float32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) - 127
        normal = magnitude >= 0.015625  # 2^-6, smallest e4m3 normal
        lo = tl.where(
            normal, truncated, tl.floor(magnitude * 512.0) * 0.001953125
        )
        step = tl.where(
            normal, tl.exp2((exponent - 3).to(tl.float32)), 0.001953125
        )
        rounded = lo + (u < ((magnitude - lo) / step)).to(tl.float32) * step
        rounded = tl.minimum(rounded, 448.0)
        return tl.where(scaled < 0, -rounded, rounded)

    @triton.jit
    def _sr_dither_ulp(scaled, u, MANTISSA: tl.constexpr, MIN_ULP: tl.constexpr):
        """Additive uniform dither scaled to the local ULP."""

        bits = scaled.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) - 127
        ulp = tl.maximum(
            tl.exp2((exponent - MANTISSA).to(tl.float32)), MIN_ULP
        )
        return scaled + (u - 0.5) * ulp

    @triton.jit
    def _dequant_rows_e4m3_kernel(
        input,
        scales,
        output,
        total,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        cols = offsets % K
        rows = offsets // K
        value = tl.load(input + offsets, mask=mask, other=0).to(
            tl.float8e4nv,
            bitcast=True,
        )
        scale = tl.load(scales + rows, mask=mask, other=0.0)
        tl.store(output + offsets, value.to(tl.float32) * scale, mask=mask)

    @triton.jit
    def _fused_relu2_forward_kernel(
        input,
        output,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        value = tl.load(input + offsets, mask=mask, other=0.0).to(tl.float32)
        value = tl.maximum(value, 0.0)
        tl.store(
            output + offsets,
            (value * value).to(output.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fused_swiglu_forward_kernel(
        up,
        gate,
        output,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        up_value = tl.load(up + offsets, mask=mask, other=0.0).to(tl.float32)
        gate_value = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp(-gate_value))
        value = up_value * gate_value * sigmoid
        tl.store(output + offsets, value.to(output.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_swiglu_backward_kernel(
        dh,
        up,
        gate,
        grad_up,
        grad_gate,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        dh_value = tl.load(dh + offsets, mask=mask, other=0.0).to(tl.float32)
        up_value = tl.load(up + offsets, mask=mask, other=0.0).to(tl.float32)
        gate_value = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp(-gate_value))
        silu = gate_value * sigmoid
        grad_up_value = dh_value * silu
        grad_gate_value = (
            dh_value
            * up_value
            * sigmoid
            * (1.0 + gate_value * (1.0 - sigmoid))
        )
        tl.store(
            grad_up + offsets,
            grad_up_value.to(grad_up.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            grad_gate + offsets,
            grad_gate_value.to(grad_gate.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _relu2_grad_materialize_kernel(
        dh,
        gate,
        output,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        dh_value = tl.load(dh + offsets, mask=mask, other=0.0).to(tl.float32)
        gate_value = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
        value = dh_value * (2.0 * tl.maximum(gate_value, 0.0))
        tl.store(output + offsets, value.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _fused_route_backward_kernel(
        grad_output,
        expert_output,
        expert_output_scales,
        token_ids,
        routing_weights,
        sort_order,
        dy,
        grad_weights,
        dy_q,
        dy_scales,
        col_scales,
        group_offsets,
        group_counts,
        n_assign,
        d_model: tl.constexpr,
        go_stride_m: tl.constexpr,
        go_stride_k: tl.constexpr,
        y_stride_m: tl.constexpr,
        y_stride_k: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CACHED_EXPERT_OUTPUT: tl.constexpr,
        QUANTIZE_DY: tl.constexpr,
        COL_SCALES: tl.constexpr,
        GROUPS: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d_model
        token = tl.load(token_ids + row).to(tl.int64)
        go = tl.load(
            grad_output + token * go_stride_m + cols * go_stride_k,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        y_raw = tl.load(
            expert_output + row * y_stride_m + cols * y_stride_k,
            mask=mask,
            other=0,
        )
        if CACHED_EXPERT_OUTPUT:
            y = (
                y_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                * tl.load(expert_output_scales + row).to(tl.float32)
            )
        else:
            y = y_raw.to(tl.float32)
        # Eager routing casts softmax weights to the BF16 expert-output dtype
        # before multiplying. Preserve that contract even when the router
        # stores its probabilities in FP32.
        routing_weight = (
            tl.load(routing_weights + row)
            .to(dy.dtype.element_ty)
            .to(tl.float32)
        )

        # Match the eager BF16 route multiply before deriving either output.
        dy_rounded = (go * routing_weight).to(dy.dtype.element_ty)
        tl.store(dy + row * d_model + cols, dy_rounded, mask=mask)
        if QUANTIZE_DY:
            dy_f32 = dy_rounded.to(tl.float32)
            if COL_SCALES:
                # T2 row scales: the down projection's output-row scale sits on
                # the contraction axis of the transposed (dgrad) GEMM that
                # consumes this quantization. Rows are expert-sorted: find the
                # row's group over offsets/counts and fold the per-(expert,
                # column) fp32 scale in BEFORE quantization (dy itself, the
                # adapter input, stays unscaled).
                lo = 0
                hi = GROUPS
                for _ in range(SEARCH_STEPS):
                    mid = (lo + hi) // 2
                    safe_mid = tl.minimum(mid, GROUPS - 1)
                    end = tl.load(group_offsets + safe_mid) + tl.load(group_counts + safe_mid)
                    left = (mid < GROUPS) & (row < end)
                    hi = tl.where(left, mid, hi)
                    lo = tl.where(left, lo, mid + 1)
                expert = tl.minimum(lo, GROUPS - 1)
                dy_f32 = dy_f32 * tl.load(
                    col_scales + expert.to(tl.int64) * d_model + cols, mask=mask, other=0.0
                ).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(dy_f32), axis=0), 1e-6)
            q = (dy_f32 * (448.0 / amax)).to(tl.float8e4nv)
            tl.store(
                dy_q + row * d_model + cols,
                q.to(tl.uint8, bitcast=True),
                mask=mask,
            )
            tl.store(dy_scales + row, amax / 448.0)
        original_row = tl.load(sort_order + row).to(tl.int64)
        tl.store(grad_weights + original_row, tl.sum(go * y, axis=0))


def fused_relu2_grad(
    dh: torch.Tensor,
    gate: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize ``dh * 2*relu(gate)`` with the eager BF16 contract."""
    if dh.shape != gate.shape or dh.dtype != torch.bfloat16:
        raise ValueError("fused ReLU2 backward requires matching BF16 tensors")
    if output is not None and (
        output.shape != dh.shape
        or output.dtype != dh.dtype
        or output.device != dh.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "fused ReLU2 backward output must be a matching contiguous tensor"
        )
    if not (HAS_TRITON and dh.is_cuda and gate.is_cuda):
        result = (dh.float() * (2.0 * torch.relu(gate).float())).to(
            torch.bfloat16
        )
        if output is not None:
            output.copy_(result)
            return output
        return result
    dh = dh.contiguous()
    gate = gate.contiguous()
    if output is None:
        output = torch.empty_like(dh)
    total = dh.numel()
    _relu2_grad_materialize_kernel[(triton.cdiv(total, 1024),)](
        dh,
        gate,
        output,
        total,
        BLOCK=1024,
        num_warps=4,
    )
    return output


def fused_relu2_forward(
    input: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``relu(input) ** 2`` in one CUDA kernel."""
    if input.dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("fused ReLU2 forward requires BF16 or FP16 input")
    if output is not None and (
        output.shape != input.shape
        or output.dtype != input.dtype
        or output.device != input.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "fused ReLU2 forward output must be a matching contiguous tensor"
        )
    if not (HAS_TRITON and input.is_cuda):
        result = torch.relu(input).square()
        if output is not None:
            output.copy_(result)
            return output
        return result
    input = input.contiguous()
    if output is None:
        output = torch.empty_like(input)
    total = input.numel()
    _fused_relu2_forward_kernel[(triton.cdiv(total, 1024),)](
        input,
        output,
        total,
        BLOCK=1024,
        num_warps=4,
    )
    return output


def fused_swiglu_forward(
    up: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Compute ``up * silu(gate)`` in one CUDA kernel."""
    if up.shape != gate.shape or up.dtype != gate.dtype:
        raise ValueError("fused SwiGLU forward requires matching tensors")
    if up.dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("fused SwiGLU forward requires BF16 or FP16 tensors")
    if not (HAS_TRITON and up.is_cuda and gate.is_cuda):
        return torch.nn.functional.silu(gate) * up
    up = up.contiguous()
    gate = gate.contiguous()
    output = torch.empty_like(up)
    total = up.numel()
    _fused_swiglu_forward_kernel[(triton.cdiv(total, 1024),)](
        up,
        gate,
        output,
        total,
        BLOCK=1024,
        num_warps=4,
    )
    return output


def fused_swiglu_backward(
    dh: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor,
    *,
    reuse_inputs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize both SwiGLU input gradients in one CUDA kernel.

    When ``reuse_inputs`` is true, the CUDA path overwrites the saved ``up``
    and ``gate`` preactivations after loading each element. Backward callers
    that no longer need those tensors avoid two hidden-width allocations.
    """
    if dh.shape != up.shape or up.shape != gate.shape:
        raise ValueError("fused SwiGLU backward requires matching tensors")
    if dh.dtype != up.dtype or up.dtype != gate.dtype:
        raise ValueError("fused SwiGLU backward requires matching dtypes")
    if up.dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("fused SwiGLU backward requires BF16 or FP16 tensors")
    if not (
        HAS_TRITON
        and dh.is_cuda
        and up.is_cuda
        and gate.is_cuda
    ):
        sigmoid = torch.sigmoid(gate.float())
        silu = gate.float() * sigmoid
        grad_up = dh.float() * silu
        grad_gate = (
            dh.float()
            * up.float()
            * sigmoid
            * (1.0 + gate.float() * (1.0 - sigmoid))
        )
        return grad_up.to(up.dtype), grad_gate.to(gate.dtype)
    dh = dh.contiguous()
    up = up.contiguous()
    gate = gate.contiguous()
    grad_up = up if reuse_inputs else torch.empty_like(up)
    grad_gate = gate if reuse_inputs else torch.empty_like(gate)
    total = up.numel()
    _fused_swiglu_backward_kernel[(triton.cdiv(total, 1024),)](
        dh,
        up,
        gate,
        grad_up,
        grad_gate,
        total,
        BLOCK=1024,
        num_warps=4,
    )
    return grad_up, grad_gate


def grouped_tile_config() -> tuple[int, int, int, int, int]:
    """Return the grouped-expert launch geometry selected for this process."""
    bm = int(os.environ.get("MESH_GROUPED_BM", "64"))
    bn = int(os.environ.get("MESH_GROUPED_BN", "128"))
    bk = int(os.environ.get("MESH_GROUPED_BK", "128"))
    warps = int(os.environ.get("MESH_GROUPED_WARPS", "8"))
    stages = int(os.environ.get("MESH_GROUPED_STAGES", "3"))
    for name, value in (("BM", bm), ("BN", bn), ("BK", bk)):
        if value < 16 or value & (value - 1):
            raise ValueError(f"MESH_GROUPED_{name} must be a power of two >= 16")
    return bm, bn, bk, warps, stages


# ---------------------------------------------------------------------------
# Activation quantizers
# ---------------------------------------------------------------------------


def quantize_rows_e4m3(
    x: torch.Tensor,
    *,
    relu2: bool = False,
    relu2_grad_gate: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic e4m3 quantization: returns (u8 view, fp32 row scales).

    Fused single-kernel path when triton is available (one read of x instead
    of the multi-pass torch chain); torch fallback otherwise.
    """
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    if relu2 and relu2_grad_gate is not None:
        raise ValueError("relu2 and relu2_grad_gate are mutually exclusive")
    if relu2_grad_gate is None:
        gate = x2d
        relu2_grad = False
    else:
        gate = relu2_grad_gate.reshape_as(x2d).contiguous()
        relu2_grad = True
    M, K = x2d.shape
    if HAS_TRITON and x.is_cuda and K <= 8192:
        if out is None:
            out = torch.empty((M, K), device=x.device, dtype=torch.uint8)
        elif (
            out.shape != (M, K)
            or out.dtype != torch.uint8
            or out.device != x.device
            or not out.is_contiguous()
        ):
            raise ValueError("FP8 output workspace must be contiguous uint8 [M, K]")
        if scales is None:
            scales = torch.empty((M,), device=x.device, dtype=torch.float32)
        elif (
            scales.shape != (M,)
            or scales.dtype != torch.float32
            or scales.device != x.device
            or not scales.is_contiguous()
        ):
            raise ValueError("FP8 scale workspace must be contiguous float32 [M]")
        BK = triton.next_power_of_2(K)
        _quant_rows_e4m3_kernel[(M,)](
            x2d,
            gate,
            out,
            scales,
            K,
            BK=BK,
            RELU2=bool(relu2),
            RELU2_GRAD=relu2_grad,
            num_warps=8 if BK >= 2048 else 4,
        )
        return out, scales
    if relu2:
        x2d = torch.relu(x2d).square().to(x2d.dtype)
    if relu2_grad:
        x2d = (
            x2d.float() * (2.0 * torch.relu(gate.float()))
        ).to(x2d.dtype)
    amax = x2d.abs().amax(dim=-1).clamp_min(1e-6).float()
    q = (x2d * (FP8_MAX / amax).unsqueeze(-1).to(x2d.dtype)).to(torch.float8_e4m3fn)
    q = q.view(torch.uint8)
    row_scales = amax / FP8_MAX
    if out is not None:
        out.copy_(q)
        q = out
    if scales is not None:
        scales.copy_(row_scales)
        row_scales = scales
    return q, row_scales


def dequantize_rows_e4m3(
    q: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize per-row E4M3 bytes without an FP32 intermediate."""
    if q.ndim != 2 or q.dtype != torch.uint8 or not q.is_contiguous():
        raise ValueError("FP8 input must be contiguous uint8 [M, K]")
    if (
        scales.shape != (q.shape[0],)
        or scales.dtype != torch.float32
        or scales.device != q.device
        or not scales.is_contiguous()
    ):
        raise ValueError("FP8 scales must be contiguous float32 [M]")
    if dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ValueError("FP8 dequantization output must be BF16, FP16, or FP32")
    if HAS_TRITON and q.is_cuda:
        output = torch.empty(q.shape, device=q.device, dtype=dtype)
        total = q.numel()
        _dequant_rows_e4m3_kernel[(triton.cdiv(total, 1024),)](
            q,
            scales,
            output,
            total,
            q.shape[1],
            BLOCK=1024,
            num_warps=4,
        )
        return output
    return (
        q.view(torch.float8_e4m3fn).float()
        * scales.unsqueeze(1)
    ).to(dtype)


def quantize_rows_e4m3_indexed(
    x: torch.Tensor,
    row_ids: torch.Tensor,
    *,
    relu2: bool = False,
    relu2_grad_gate: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather rows and quantize directly, without a BF16 expanded tensor."""
    if relu2 and relu2_grad_gate is not None:
        raise ValueError("relu2 and relu2_grad_gate are mutually exclusive")
    if not (HAS_TRITON and x.is_cuda):
        gate = (
            relu2_grad_gate[row_ids]
            if relu2_grad_gate is not None
            else None
        )
        return quantize_rows_e4m3(
            x[row_ids],
            relu2=relu2,
            relu2_grad_gate=gate,
            out=out,
            scales=scales,
        )
    x2d = x.reshape(-1, x.shape[-1])
    if relu2_grad_gate is None:
        gate = x2d
        relu2_grad = False
    else:
        gate = relu2_grad_gate.reshape_as(x2d).contiguous()
        relu2_grad = True
    row_ids = row_ids.contiguous()
    m = int(row_ids.numel())
    k = int(x2d.shape[1])
    if k > 8192:
        return quantize_rows_e4m3(
            x2d[row_ids],
            relu2=relu2,
            out=out,
            scales=scales,
        )
    if out is None:
        out = torch.empty((m, k), device=x.device, dtype=torch.uint8)
    elif (
        out.shape != (m, k)
        or out.dtype != torch.uint8
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("indexed FP8 output workspace must be uint8 [M, K]")
    if scales is None:
        scales = torch.empty((m,), device=x.device, dtype=torch.float32)
    elif (
        scales.shape != (m,)
        or scales.dtype != torch.float32
        or scales.device != x.device
        or not scales.is_contiguous()
    ):
        raise ValueError("indexed FP8 scale workspace must be float32 [M]")
    bk = triton.next_power_of_2(k)
    _quant_rows_e4m3_indexed_kernel[(m,)](
        x2d,
        gate,
        row_ids,
        out,
        scales,
        k,
        BK=bk,
        RELU2=bool(relu2),
        RELU2_GRAD=relu2_grad,
        num_warps=8 if bk >= 2048 else 4,
    )
    return out, scales


_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# --------------------------------------------------------------------------- #
# Stochastic rounding for the activation/gradient quantizers.
#
# Every quantizer here is round-to-nearest. RTN is unbiased only when the
# operand decorrelates fully between draws; in the real training regime the
# operand is slowly varying and the RTN error is *correlated across draws*, so
# it never averages out. Measured at per-draw decorrelation eps=0.01, MXFP4 RTN
# retains 92.7% of its error after 256 draws (a 10.8% permanent floor) and
# MXFP8 retains 74.5% (1.95% floor); the ideal 1/sqrt(N) value is 6.25%. That
# permanent bias survives the rank-16 consumer -- wgrad-level bias tracks
# elementwise bias to three decimals -- and is the mechanism behind the
# documented qstat silent val-flatline. Stochastic rounding restores 1/sqrt(N)
# at every decorrelation rate.
#
# Off by default. ``MESH_QUANT_STOCHASTIC_ROUNDING=0`` must be bit-identical to
# the shipped RTN kernels; every SR branch is a ``tl.constexpr`` specialization
# so the shipped path keeps its exact instruction sequence.
# --------------------------------------------------------------------------- #

SR_OFF = 0
SR_EXACT = 1  # explicit lo/hi interpolation between representable levels
SR_DITHER = 2  # additive ULP dither, then round-to-nearest

_SR_MODE_NAMES = {"exact": SR_EXACT, "dither": SR_DITHER}


def quant_stochastic_rounding_mode() -> int:
    """Resolve the active quantizer rounding mode from the environment.

    Returns ``SR_OFF`` (deterministic RTN, the shipped behaviour) unless
    ``MESH_QUANT_STOCHASTIC_ROUNDING=1``. ``MESH_QUANT_SR_MODE`` selects the
    dither construction: ``exact`` (default) interpolates between the two
    bracketing representable levels and is unbiased everywhere; ``dither``
    adds a uniform ULP-scaled perturbation before RTN, which is ~1 op cheaper
    but carries a residual negative bias just above each binade boundary
    (measured -1.6% on a constant-input probe, degrading the MXFP4 averaging
    slope from -0.50 to -0.41).
    """

    if os.environ.get("MESH_QUANT_STOCHASTIC_ROUNDING", "0") != "1":
        return SR_OFF
    name = os.environ.get("MESH_QUANT_SR_MODE", "exact").strip().lower()
    try:
        return _SR_MODE_NAMES[name]
    except KeyError:
        raise ValueError(
            "MESH_QUANT_SR_MODE must be one of "
            f"{sorted(_SR_MODE_NAMES)}, got {name!r}"
        ) from None


_SR_CONTEXT: dict[str, int] = {"step": 0, "microbatch": 0, "rank": 0}
_SR_CONTEXT_PUBLISHED = False
_SR_CONTEXT_WARNED = False


def set_quant_sr_context(
    *, step: int, microbatch: int, rank: int = 0
) -> None:
    """Publish the (step, microbatch, rank) that seeds quantizer dither.

    The training loop calls this once per microbatch. Seeds are a pure
    function of this context plus a per-call-site key, never a running
    counter: a global counter breaks repeat-invariance, ``GROUPS_PER_PROGRAM``
    reshape invariance, and row-gather permutation invariance, all three of
    which the seeding scheme below is required to preserve.
    """

    global _SR_CONTEXT_PUBLISHED
    _SR_CONTEXT["step"] = int(step)
    _SR_CONTEXT["microbatch"] = int(microbatch)
    _SR_CONTEXT["rank"] = int(rank)
    _SR_CONTEXT_PUBLISHED = True


def quant_sr_context() -> dict[str, int]:
    """Return a copy of the current stochastic-rounding seed context."""

    return dict(_SR_CONTEXT)


def sr_seed(
    step: int,
    microbatch: int,
    layer_key: object,
    rank: int,
    tag: str,
) -> int:
    """Derive a quantizer dither seed.

    Deliberately a hash and not a counter. The dither for one element is a
    pure function of ``(seed, global element index)``, so the same tensor
    quantized twice in one microbatch produces the same bits, a different
    ``GROUPS_PER_PROGRAM`` produces the same bits, and gathering rows through
    ``row_ids`` produces the same bits as quantizing the ungathered rows.
    """

    payload = f"{int(step)}|{int(microbatch)}|{layer_key}|{int(rank)}|{tag}"
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def resolve_sr_seed(
    seed: Optional[int], mode: int, *, layer_key: object, tag: str
) -> int:
    """Return an explicit seed, or derive one from the published context.

    Warns once if stochastic rounding is enabled while nothing has published a
    context. That combination is not a mild degradation -- the seed is then
    frozen at (step 0, microbatch 0), every microbatch redraws the *same*
    dither, and SR delivers no averaging at all while still costing its
    kernel time. Failing silently here would reproduce exactly the class of
    bug this feature exists to remove.
    """

    if mode == SR_OFF:
        # Never hash on the shipped path: this runs per quantizer call.
        return 0
    if seed is not None:
        return int(seed) & 0x7FFFFFFF
    global _SR_CONTEXT_WARNED
    if not _SR_CONTEXT_PUBLISHED and not _SR_CONTEXT_WARNED:
        _SR_CONTEXT_WARNED = True
        warnings.warn(
            "MESH_QUANT_STOCHASTIC_ROUNDING is on but no quantizer SR context "
            "has been published: seeds are frozen at (step=0, microbatch=0), "
            "so every microbatch redraws identical dither and stochastic "
            "rounding averages nothing. Call "
            "mesh.model.triton_ternary_native.set_quant_sr_context(step=..., "
            "microbatch=..., rank=...) once per microbatch, or pass an "
            "explicit seed= to the quantizer.",
            RuntimeWarning,
            stacklevel=3,
        )
    return sr_seed(
        _SR_CONTEXT["step"],
        _SR_CONTEXT["microbatch"],
        layer_key,
        _SR_CONTEXT["rank"],
        tag,
    )


def quantize_rows_mxfp4(
    x: torch.Tensor,
    row_ids: Optional[torch.Tensor] = None,
    *,
    seed: Optional[int] = None,
    layer_key: object = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-32-block MXFP4 quantization: returns (packed u8 [..,K/2], ue8m0 [..,K/32]).

    Rounds to nearest unless ``MESH_QUANT_STOCHASTIC_ROUNDING=1``; see
    :func:`quant_stochastic_rounding_mode`. ``seed`` overrides the seed derived
    from the published SR context, and ``layer_key`` distinguishes call sites
    that share a step/microbatch.
    """
    if x.shape[-1] % 32 != 0:
        raise ValueError("mxfp4 requires K % 32 == 0")
    sr_mode = quant_stochastic_rounding_mode()
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    source_rows, k = (int(v) for v in x2d.shape)
    if row_ids is None:
        rows = source_rows
        row_ids_arg = torch.empty(0, dtype=torch.long, device=x.device)
        indexed = False
    else:
        row_ids_arg = row_ids.reshape(-1).to(device=x.device, dtype=torch.long).contiguous()
        rows = int(row_ids_arg.numel())
        indexed = True
    if HAS_TRITON and x.is_cuda and k <= 8192:
        packed = torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
        scales = torch.empty((rows, k // 32), dtype=torch.uint8, device=x.device)
        groups_per_program = 8
        _quant_rows_mxfp4_kernel[(rows, triton.cdiv(k // 32, groups_per_program))](
            x2d,
            row_ids_arg,
            packed,
            scales,
            rows,
            K=k,
            GROUPS=k // 32,
            GROUPS_PER_PROGRAM=groups_per_program,
            INDEXED=indexed,
            seed=resolve_sr_seed(seed, sr_mode, layer_key=layer_key, tag="mxfp4"),
            SR=sr_mode,
            num_warps=4,
        )
        return packed, scales
    xf = (x2d if row_ids is None else x2d[row_ids_arg]).float()
    groups = xf.unflatten(-1, (-1, 32))
    amax = groups.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp_(-127.0, 127.0)
    scale_u8 = (exp + 127.0).to(torch.uint8)
    scaled = groups / torch.exp2(exp).unsqueeze(-1)
    levels = torch.tensor(_E2M1_LEVELS, device=x.device, dtype=torch.float32)
    mids = (levels[1:] + levels[:-1]) / 2.0
    mag = torch.bucketize(scaled.abs().contiguous(), mids)
    nib = ((scaled < 0).to(torch.uint8) << 3) | mag.to(torch.uint8)
    nib = nib.flatten(-2)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
    return packed, scale_u8.contiguous()


def quantize_rows_mxfp8(
    x: torch.Tensor,
    row_ids: Optional[torch.Tensor] = None,
    *,
    seed: Optional[int] = None,
    layer_key: object = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-32-block MXFP8 quantization.

    Returns an E4M3 byte view with shape ``[rows, K]`` and UE8M0 scale
    factors with shape ``[rows, K / 32]``. This is the numerical contract
    consumed by SM120 mixed MXFP8 x MXFP4 tensor-core kernels.

    Rounds to nearest unless ``MESH_QUANT_STOCHASTIC_ROUNDING=1``; see
    :func:`quant_stochastic_rounding_mode`.
    """
    if x.shape[-1] % 32 != 0:
        raise ValueError("mxfp8 requires K % 32 == 0")
    sr_mode = quant_stochastic_rounding_mode()
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    source_rows, k = (int(v) for v in x2d.shape)
    if row_ids is None:
        rows = source_rows
        row_ids_arg = torch.empty(0, dtype=torch.long, device=x.device)
        indexed = False
    else:
        row_ids_arg = row_ids.reshape(-1).to(device=x.device, dtype=torch.long).contiguous()
        rows = int(row_ids_arg.numel())
        indexed = True
    if HAS_TRITON and x.is_cuda and k <= 8192:
        quantized = torch.empty((rows, k), dtype=torch.uint8, device=x.device)
        scales = torch.empty((rows, k // 32), dtype=torch.uint8, device=x.device)
        groups_per_program = 8
        _quant_rows_mxfp8_kernel[(rows, triton.cdiv(k // 32, groups_per_program))](
            x2d,
            row_ids_arg,
            quantized,
            scales,
            K=k,
            GROUPS=k // 32,
            GROUPS_PER_PROGRAM=groups_per_program,
            INDEXED=indexed,
            seed=resolve_sr_seed(seed, sr_mode, layer_key=layer_key, tag="mxfp8"),
            SR=sr_mode,
            num_warps=4,
        )
        return quantized, scales
    xf = (x2d if row_ids is None else x2d[row_ids_arg]).float()
    groups = xf.unflatten(-1, (-1, 32))
    amax = groups.abs().amax(dim=-1).clamp_min(1e-12)
    exponent = torch.ceil(torch.log2(amax / FP8_MAX)).clamp_(-127.0, 127.0)
    scales = (exponent + 127.0).to(torch.uint8)
    quantized = (groups / torch.exp2(exponent).unsqueeze(-1)).to(
        torch.float8_e4m3fn
    )
    return quantized.flatten(-2).view(torch.uint8).contiguous(), scales.contiguous()


def swizzle_grouped_mxfp8_scales(
    scales: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    max_rows_per_group: int,
) -> torch.Tensor:
    """Convert compact MXFP8 scales to SM120's grouped 32x4x4 layout.

    Each expert receives a fixed-capacity scale segment. GEMM problem shapes
    still use the actual row counts, so this pads only a few megabytes of scale
    metadata and does not add expert GEMM work.
    """
    if scales.ndim != 2 or scales.dtype != torch.uint8:
        raise TypeError("MXFP8 scales must be a two-dimensional uint8 tensor")
    if offsets.ndim != 1 or counts.shape != offsets.shape:
        raise ValueError("grouped scale offsets/counts must be matching vectors")
    if max_rows_per_group <= 0 or max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be a positive multiple of 128")
    groups = int(offsets.numel())
    k_groups = int(scales.shape[1])
    col_tiles = (k_groups + 3) // 4
    segment_bytes = (max_rows_per_group // 128) * col_tiles * 512
    output = torch.empty(
        groups * segment_bytes, dtype=torch.uint8, device=scales.device
    )
    if groups == 0 or scales.numel() == 0:
        return output
    if not (HAS_TRITON and scales.is_cuda):
        raise RuntimeError("grouped MXFP8 scale swizzling requires Triton CUDA")
    total = groups * max_rows_per_group * k_groups
    _swizzle_grouped_mxfp8_scales_kernel[(triton.cdiv(total, 256),)](
        scales,
        offsets,
        counts,
        output,
        total,
        GROUPS=groups,
        MAX_ROWS=max_rows_per_group,
        K_GROUPS=k_groups,
        COL_TILES=col_tiles,
        SEGMENT_BYTES=segment_bytes,
        BLOCK=256,
    )
    return output


def quantize_grouped_rows_mxfp8_cutlass(
    x: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    max_rows_per_group: int,
    ragged_scales: bool = False,
    row_ids: Optional[torch.Tensor] = None,
    row_group_ids: Optional[torch.Tensor] = None,
    relu2: bool = False,
    relu2_grad_gate: Optional[torch.Tensor] = None,
    materialized_transform_out: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
    layer_key: object = "",
    column_scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows directly into CUTLASS MXFP8 data and scale layouts.

    ``column_scales`` (fp32 ``[groups, K]``, optional) multiplies every row of
    group ``e`` by ``column_scales[e]`` in fp32 after the activation transform
    and before quantization (T2 row scales on the transposed base GEMM).

    Rounds to nearest unless ``MESH_QUANT_STOCHASTIC_ROUNDING=1``; see
    :func:`quant_stochastic_rounding_mode`. Note that SR applies to the
    quantized bytes only -- ``materialized_transform_out`` keeps the exact
    BF16 activation the backward pass replays against.
    """
    if x.shape[-1] % 128:
        raise ValueError("CUTLASS MXFP8 quantization requires K % 128 == 0")
    if column_scales is None:
        col_scales_arg = None
        col_scales = False
    else:
        col_scales_arg = column_scales.contiguous()
        if col_scales_arg.shape != (int(offsets.numel()), int(x.shape[-1])):
            raise ValueError("column_scales must be [groups, K]")
        if col_scales_arg.dtype != torch.float32 or col_scales_arg.device != x.device:
            raise TypeError("column_scales must be fp32 on the input device")
        if materialized_transform_out is not None:
            raise ValueError("column_scales cannot be combined with a materialized transform")
        col_scales = True
    sr_mode = quant_stochastic_rounding_mode()
    if offsets.ndim != 1 or counts.shape != offsets.shape:
        raise ValueError("grouped offsets/counts must be matching vectors")
    if max_rows_per_group <= 0 or max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be a positive multiple of 128")
    if not (HAS_TRITON and x.is_cuda):
        raise RuntimeError("grouped CUTLASS MXFP8 quantization requires Triton CUDA")
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    if relu2 and relu2_grad_gate is not None:
        raise ValueError("relu2 and relu2_grad_gate are mutually exclusive")
    if relu2_grad_gate is None:
        gate_arg = x2d
        relu2_grad = False
    else:
        gate_arg = relu2_grad_gate.reshape(-1, x.shape[-1]).contiguous()
        if gate_arg.shape != x2d.shape:
            raise ValueError("relu2_grad_gate must match the quantized input shape")
        relu2_grad = True
    groups = int(offsets.numel())
    k = int(x2d.shape[1])
    if row_ids is None:
        rows = int(x2d.shape[0])
        row_ids_arg = offsets
        indexed = False
    else:
        row_ids_arg = row_ids.reshape(-1).to(device=x.device, dtype=torch.long).contiguous()
        rows = int(row_ids_arg.numel())
        indexed = True
    if row_group_ids is None:
        row_group_ids_arg = offsets
        direct_group_ids = False
    else:
        row_group_ids_arg = (
            row_group_ids.reshape(-1)
            .to(device=x.device, dtype=torch.long)
            .contiguous()
        )
        if int(row_group_ids_arg.numel()) != rows:
            raise ValueError("row_group_ids must identify every quantized row")
        direct_group_ids = True
    if materialized_transform_out is None:
        materialized_arg = x2d
        materialize_transform = False
    else:
        if not (relu2 or relu2_grad):
            raise ValueError(
                "materialized_transform_out requires relu2 or relu2_grad_gate"
            )
        if materialized_transform_out.shape != (rows, k):
            raise ValueError(
                "materialized_transform_out must match the quantized row layout"
            )
        if materialized_transform_out.dtype != torch.bfloat16:
            raise TypeError("materialized_transform_out must use BF16")
        materialized_arg = materialized_transform_out.contiguous()
        if materialized_arg.data_ptr() != materialized_transform_out.data_ptr():
            raise ValueError("materialized_transform_out must be contiguous")
        materialize_transform = True
    k_groups = k // 32
    col_tiles = (k_groups + 3) // 4
    segment_bytes = (max_rows_per_group // 128) * col_tiles * 512
    scale_row_tile_bytes = col_tiles * 512
    requested_k_groups = int(
        os.environ.get("MESH_CUTLASS_MXFP8_QUANT_K_GROUPS", "0")
    )
    if requested_k_groups < 0 or (
        requested_k_groups
        and (
            requested_k_groups < 4
            or requested_k_groups & (requested_k_groups - 1)
        )
    ):
        raise ValueError(
            "MESH_CUTLASS_MXFP8_QUANT_K_GROUPS must be zero or a "
            "power of two >= 4"
        )
    k_groups_per_program = (
        min(requested_k_groups, triton.next_power_of_2(k_groups))
        if requested_k_groups
        else triton.next_power_of_2(k_groups)
    )
    quant_warps = int(os.environ.get("MESH_CUTLASS_MXFP8_QUANT_WARPS", "8"))
    if quant_warps not in {1, 2, 4, 8}:
        raise ValueError(
            "MESH_CUTLASS_MXFP8_QUANT_WARPS must be one of 1, 2, 4, or 8"
        )
    quantized = torch.empty((rows, k), dtype=torch.uint8, device=x.device)
    scale_bytes = (
        (triton.cdiv(rows, 128) + groups) * scale_row_tile_bytes
        if ragged_scales
        else groups * segment_bytes
    )
    swizzled_scales = torch.empty(
        scale_bytes, dtype=torch.uint8, device=x.device
    )
    _quant_grouped_rows_mxfp8_cutlass_kernel[
        (rows, triton.cdiv(k_groups, k_groups_per_program))
    ](
        x2d,
        gate_arg,
        x2d if col_scales_arg is None else col_scales_arg,
        row_ids_arg,
        row_group_ids_arg,
        offsets,
        counts,
        quantized,
        swizzled_scales,
        materialized_arg,
        K=k,
        COL_SCALES=col_scales,
        GROUPS=groups,
        K_GROUPS=k_groups,
        K_GROUPS_PER_PROGRAM=k_groups_per_program,
        COL_TILES=col_tiles,
        SEGMENT_BYTES=segment_bytes,
        SCALE_ROW_TILE_BYTES=scale_row_tile_bytes,
        INDEXED=indexed,
        DIRECT_GROUP_IDS=direct_group_ids,
        RELU2=bool(relu2),
        RELU2_GRAD=relu2_grad,
        MATERIALIZE_TRANSFORM=materialize_transform,
        RAGGED_SCALES=bool(ragged_scales),
        SEARCH_STEPS=max(1, groups.bit_length()),
        seed=resolve_sr_seed(
            seed, sr_mode, layer_key=layer_key, tag="mxfp8_cutlass"
        ),
        SR=sr_mode,
        num_warps=quant_warps,
    )
    return quantized, swizzled_scales


def pack_ternary_e2m1(t: torch.Tensor) -> torch.Tensor:
    """Pack a ternary {-1,0,1} tensor (last dim K) into e2m1 nibbles, exactly.

    e2m1 codes: 0 -> 0b0000, +1 -> 0b0010, -1 -> 0b1010.
    """
    if t.shape[-1] % 2 != 0:
        raise ValueError("e2m1 packing requires K % 2 == 0")
    ti = t.to(torch.int8)
    nib = torch.where(
        ti == 0,
        torch.zeros_like(ti, dtype=torch.uint8),
        torch.where(
            ti > 0,
            torch.full_like(ti, 0b0010, dtype=torch.uint8),
            torch.full_like(ti, 0b1010, dtype=torch.uint8),
        ),
    )
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()


def pack_ternary_2bit(t: torch.Tensor, *, int64_offsets: bool = False) -> torch.Tensor:
    """Losslessly pack four {-1, 0, +1} values into each byte.

    The wire codes are 0 -> 0, +1 -> 1, and -1 -> 2. The returned tensor is
    flat because this codec is intended for contiguous collective payloads.
    """
    flat = t.reshape(-1).contiguous()
    n = int(flat.numel())
    out = torch.empty((n + 3) // 4, dtype=torch.uint8, device=t.device)
    if n == 0:
        return out
    if HAS_TRITON and t.is_cuda:
        _pack_ternary_2bit_kernel[(triton.cdiv(out.numel(), 256),)](
            flat,
            out,
            n,
            BLOCK=256,
            USE_INT64=bool(int64_offsets),
        )
        return out

    if n % 4:
        flat = torch.nn.functional.pad(flat, (0, 4 - n % 4))
    values = flat.view(-1, 4)
    codes = torch.where(values > 0, 1, torch.where(values < 0, 2, 0)).to(torch.uint8)
    return (
        codes[:, 0]
        | (codes[:, 1] << 2)
        | (codes[:, 2] << 4)
        | (codes[:, 3] << 6)
    ).contiguous()


def pack_ternary_2bit_kmajor(t: torch.Tensor, *, int64_offsets: bool = False) -> torch.Tensor:
    """Pack ``[E,N,K]`` ternary weights as ``[E,K/4,N]``.

    Four adjacent reduction values share one byte. This is the resident
    execution layout for the SM120 direct-2bit path: a kernel expands only its
    current tile into exact E2M1 nibbles before issuing FP4 tensor-core MMA.
    """

    if t.ndim != 3 or t.shape[-1] % 4:
        raise ValueError("K-major 2-bit packing requires [E,N,K] with K % 4 == 0")
    source = t.contiguous().to(torch.int8)
    e, n, k = (int(value) for value in source.shape)
    output = torch.empty((e, k // 4, n), dtype=torch.uint8, device=t.device)
    if not output.numel():
        return output
    if HAS_TRITON and t.is_cuda:
        _pack_ternary_2bit_kmajor_kernel[
            (triton.cdiv(output.numel(), 256),)
        ](
            source,
            output,
            e,
            n,
            k,
            BLOCK=256,
            USE_INT64=bool(int64_offsets),
        )
        return output
    values = source.reshape(e, n, k // 4, 4)
    codes = torch.where(values > 0, 1, torch.where(values < 0, 2, 0)).to(
        torch.uint8
    )
    packed = (
        codes[..., 0]
        | (codes[..., 1] << 2)
        | (codes[..., 2] << 4)
        | (codes[..., 3] << 6)
    )
    return packed.transpose(1, 2).contiguous()


def unpack_ternary_2bit(packed: torch.Tensor, numel: int, *, int64_offsets: bool = False) -> torch.Tensor:
    """Decode a flat 2-bit ternary payload into an int8 tensor."""
    if numel < 0 or packed.numel() * 4 < numel:
        raise ValueError("packed payload is too small for requested output")
    packed = packed.reshape(-1).contiguous()
    out = torch.empty(numel, dtype=torch.int8, device=packed.device)
    if numel == 0:
        return out
    if HAS_TRITON and packed.is_cuda:
        _unpack_ternary_2bit_kernel[(triton.cdiv(numel, 1024),)](
            packed,
            out,
            numel,
            BLOCK=1024,
            USE_INT64=bool(int64_offsets),
        )
        return out

    offsets = torch.arange(numel, device=packed.device)
    codes = (packed[offsets // 4] >> (2 * (offsets % 4))) & 0x3
    return torch.where(codes == 1, 1, torch.where(codes == 2, -1, 0)).to(torch.int8)


def unpack_ternary_2bit_rows(
    packed: torch.Tensor,
    row_ids: torch.Tensor,
    row_shape: tuple[int, ...],
    *,
    int64_offsets: bool = False,
) -> torch.Tensor:
    """Decode selected fixed-size rows from a flat exact 2-bit source."""
    row_numel = math.prod(row_shape)
    if row_numel % 4:
        raise ValueError("packed ternary row size must be divisible by four")
    packed = packed.reshape(-1).contiguous()
    row_ids = row_ids.reshape(-1).to(device=packed.device, dtype=torch.long).contiguous()
    rows = int(row_ids.numel())
    out = torch.empty((rows, row_numel), dtype=torch.int8, device=packed.device)
    if rows == 0:
        return out.reshape(rows, *row_shape)
    if HAS_TRITON and packed.is_cuda:
        total = rows * row_numel
        _unpack_ternary_2bit_rows_kernel[(triton.cdiv(total, 1024),)](
            packed,
            row_ids,
            out,
            row_numel,
            total,
            BLOCK=1024,
            USE_INT64=bool(int64_offsets),
        )
    else:
        packed_rows = packed.view(-1, row_numel // 4)[row_ids]
        decoded = unpack_ternary_2bit(packed_rows.reshape(-1), rows * row_numel)
        out.copy_(decoded.view_as(out))
    return out.reshape(rows, *row_shape)


def unpack_ternary_2bit_kmajor_rows(
    packed_kmajor: torch.Tensor,
    row_ids: torch.Tensor,
    output_shape: tuple[int, int],
) -> torch.Tensor:
    """Decode selected ``[E,K/4,N]`` rows into ``[rows,N,K]`` int8."""

    n, k = (int(value) for value in output_shape)
    if k % 4 or packed_kmajor.ndim != 3:
        raise ValueError("K-major 2-bit cache requires K % 4 == 0")
    if tuple(packed_kmajor.shape[1:]) != (k // 4, n):
        raise ValueError(
            f"packed 2-bit shape mismatch: expected [E,{k // 4},{n}], "
            f"got {tuple(packed_kmajor.shape)}"
        )
    packed_kmajor = packed_kmajor.contiguous()
    row_ids = row_ids.reshape(-1).to(
        device=packed_kmajor.device,
        dtype=torch.long,
    ).contiguous()
    rows = int(row_ids.numel())
    output = torch.empty(
        (rows, n, k),
        dtype=torch.int8,
        device=packed_kmajor.device,
    )
    if rows == 0:
        return output
    if HAS_TRITON and packed_kmajor.is_cuda:
        total = rows * n * k
        _unpack_ternary_2bit_kmajor_rows_kernel[
            (triton.cdiv(total, 1024),)
        ](
            packed_kmajor,
            row_ids,
            output,
            n,
            k,
            packed_kmajor.stride(0),
            packed_kmajor.stride(1),
            packed_kmajor.stride(2),
            total,
            BLOCK=1024,
        )
        return output
    packed = packed_kmajor.index_select(0, row_ids).permute(0, 2, 1)
    codes = torch.stack(
        tuple((packed >> shift) & 0x3 for shift in (0, 2, 4, 6)),
        dim=-1,
    ).reshape(rows, n, k)
    return torch.where(codes == 1, 1, torch.where(codes == 2, -1, 0)).to(
        torch.int8
    )


def expand_ternary_2bit_kmajor_to_e2m1_nmajor(
    packed_kmajor: torch.Tensor,
    output_shape: tuple[int, int],
    *,
    transposed: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand a resident 2-bit bank directly into CUTLASS packed E2M1.

    ``packed_kmajor`` stores logical ``[E, N, K]`` weights as
    ``[E, K / 4, N]``. CUTLASS consumes ``[E, N, K / 2]`` for the forward
    matrix or ``[E, K, N / 2]`` for its transpose. The CUDA path performs the
    conversion in one pass without an INT8 or BF16 intermediate.
    """

    n, k = (int(value) for value in output_shape)
    if packed_kmajor.ndim != 3:
        raise ValueError("packed 2-bit source must have three dimensions")
    source_k = int(packed_kmajor.shape[1]) * 4
    source_n = int(packed_kmajor.shape[2])
    if (
        k % 4
        or source_k < 1
        or source_n < 1
        or source_k > k
        or source_n > n
    ):
        raise ValueError(
            "packed 2-bit source must fit the requested logical output: "
            f"source=[E,{source_n},{source_k}] output=[E,{n},{k}]"
        )
    if transposed and n % 2:
        raise ValueError("transposed E2M1 expansion requires N % 2 == 0")
    target_shape = (
        (int(packed_kmajor.shape[0]), k, n // 2)
        if transposed
        else (int(packed_kmajor.shape[0]), n, k // 2)
    )
    if out is None:
        out = torch.empty(
            target_shape,
            dtype=torch.uint8,
            device=packed_kmajor.device,
        )
    elif out.dtype != torch.uint8 or tuple(out.shape) != target_shape:
        raise ValueError(
            f"E2M1 output must be uint8 {target_shape}, got "
            f"{out.dtype} {tuple(out.shape)}"
        )
    if out.device != packed_kmajor.device:
        raise ValueError("2-bit source and E2M1 output must share a device")
    if not out.numel():
        return out

    packed_kmajor = packed_kmajor.contiguous()
    if HAS_TRITON and packed_kmajor.is_cuda:
        tiled_forward = (
            not transposed
            and os.environ.get("MESH_CUTLASS_TILED_2BIT_EXPAND", "0") == "1"
        )
        tiled_transpose = (
            transposed
            and os.environ.get(
                "MESH_CUTLASS_TILED_2BIT_EXPAND_TRANSPOSE", "0"
            )
            == "1"
        )
        if tiled_forward:
            block_n = int(
                os.environ.get("MESH_CUTLASS_TILED_2BIT_BLOCK_N", "32")
            )
            block_q = int(
                os.environ.get("MESH_CUTLASS_TILED_2BIT_BLOCK_Q", "32")
            )
            num_warps = int(
                os.environ.get("MESH_CUTLASS_TILED_2BIT_NUM_WARPS", "8")
            )
            valid_blocks = {16, 32, 64, 128}
            if block_n not in valid_blocks or block_q not in valid_blocks:
                raise ValueError(
                    "tiled 2-bit expansion blocks must be one of "
                    f"{sorted(valid_blocks)}, got N={block_n}, Q={block_q}"
                )
            if num_warps not in {4, 8}:
                raise ValueError("tiled 2-bit expansion num_warps must be 4 or 8")
            _expand_ternary_2bit_kmajor_to_e2m1_nmajor_forward_tiled_kernel[
                (
                    int(packed_kmajor.shape[0]),
                    triton.cdiv(n, block_n),
                    triton.cdiv(k // 4, block_q),
                )
            ](
                packed_kmajor,
                out,
                n,
                k,
                source_n,
                source_k,
                packed_kmajor.stride(0),
                packed_kmajor.stride(1),
                packed_kmajor.stride(2),
                BLOCK_N=block_n,
                BLOCK_Q=block_q,
                num_warps=num_warps,
            )
        elif tiled_transpose:
            block_q = int(
                os.environ.get(
                    "MESH_CUTLASS_TILED_2BIT_TRANSPOSE_BLOCK_Q", "32"
                )
            )
            block_p = int(
                os.environ.get(
                    "MESH_CUTLASS_TILED_2BIT_TRANSPOSE_BLOCK_P", "64"
                )
            )
            num_warps = int(
                os.environ.get(
                    "MESH_CUTLASS_TILED_2BIT_TRANSPOSE_NUM_WARPS", "8"
                )
            )
            valid_blocks = {16, 32, 64, 128}
            if block_q not in valid_blocks or block_p not in valid_blocks:
                raise ValueError(
                    "tiled transpose expansion blocks must be one of "
                    f"{sorted(valid_blocks)}, got Q={block_q}, P={block_p}"
                )
            if num_warps not in {4, 8}:
                raise ValueError(
                    "tiled transpose expansion num_warps must be 4 or 8"
                )
            _expand_ternary_2bit_kmajor_to_e2m1_nmajor_transpose_tiled_kernel[
                (
                    int(packed_kmajor.shape[0]),
                    triton.cdiv(k // 4, block_q),
                    triton.cdiv(n // 2, block_p),
                )
            ](
                packed_kmajor,
                out,
                n,
                k,
                source_n,
                source_k,
                packed_kmajor.stride(0),
                packed_kmajor.stride(1),
                packed_kmajor.stride(2),
                BLOCK_Q=block_q,
                BLOCK_P=block_p,
                num_warps=num_warps,
            )
        else:
            _expand_ternary_2bit_kmajor_to_e2m1_nmajor_kernel[
                (triton.cdiv(out.numel(), 256),)
            ](
                packed_kmajor,
                out,
                int(packed_kmajor.shape[0]),
                n,
                k,
                source_n,
                source_k,
                packed_kmajor.stride(0),
                packed_kmajor.stride(1),
                packed_kmajor.stride(2),
                out.numel(),
                TRANSPOSED=transposed,
                BLOCK=256,
            )
        return out

    row_ids = torch.arange(
        int(packed_kmajor.shape[0]),
        dtype=torch.long,
        device=packed_kmajor.device,
    )
    decoded = unpack_ternary_2bit_kmajor_rows(
        packed_kmajor,
        row_ids,
        (source_n, source_k),
    )
    if source_n != n or source_k != k:
        decoded = torch.nn.functional.pad(
            decoded,
            (0, k - source_k, 0, n - source_n),
        )
    if transposed:
        decoded = decoded.transpose(1, 2).contiguous()
    out.copy_(pack_ternary_e2m1(decoded))
    return out


def unpack_ternary_e2m1_rows(
    packed_kmajor: torch.Tensor,
    row_ids: torch.Tensor,
    output_shape: tuple[int, int],
) -> torch.Tensor:
    """Decode selected exact-E2M1 rows from a persistent K-major FP4 cache.

    ``packed_kmajor`` has shape ``[E, K/2, N]`` and the result has shape
    ``[rows, N, K]``. Only E2M1 codes used by exact ternary weights are
    accepted semantically: 0x0 -> 0, 0x2 -> +1, and 0xA -> -1.
    """
    n, k = (int(v) for v in output_shape)
    if k % 2 or packed_kmajor.ndim != 3:
        raise ValueError("K-major E2M1 cache requires an even K and three dimensions")
    if tuple(packed_kmajor.shape[1:]) != (k // 2, n):
        raise ValueError(
            f"packed E2M1 shape mismatch: expected [E,{k // 2},{n}], "
            f"got {tuple(packed_kmajor.shape)}"
        )
    packed_kmajor = packed_kmajor.contiguous()
    row_ids = row_ids.reshape(-1).to(device=packed_kmajor.device, dtype=torch.long).contiguous()
    rows = int(row_ids.numel())
    out = torch.empty((rows, n, k), dtype=torch.int8, device=packed_kmajor.device)
    if rows == 0:
        return out
    if HAS_TRITON and packed_kmajor.is_cuda:
        total = rows * n * k
        _unpack_ternary_e2m1_rows_kernel[(triton.cdiv(total, 1024),)](
            packed_kmajor,
            row_ids,
            out,
            n,
            k,
            packed_kmajor.stride(0),
            packed_kmajor.stride(1),
            packed_kmajor.stride(2),
            total,
            BLOCK=1024,
        )
        return out

    packed = packed_kmajor.index_select(0, row_ids).permute(0, 2, 1)
    low = packed & 0x0F
    high = packed >> 4
    codes = torch.stack((low, high), dim=-1).reshape(rows, n, k)
    return torch.where(codes == 0x02, 1, torch.where(codes == 0x0A, -1, 0)).to(torch.int8)


def unpack_ternary_e2m1_nmajor_rows(
    packed_nmajor: torch.Tensor,
    row_ids: torch.Tensor,
    output_shape: tuple[int, int],
) -> torch.Tensor:
    """Decode selected rows from CUTLASS's ``[E,N,K/2]`` cache."""
    n, k = (int(v) for v in output_shape)
    if k % 2 or packed_nmajor.ndim != 3:
        raise ValueError("N-major E2M1 cache requires an even K and three dimensions")
    if tuple(packed_nmajor.shape[1:]) != (n, k // 2):
        raise ValueError(
            f"packed E2M1 shape mismatch: expected [E,{n},{k // 2}], "
            f"got {tuple(packed_nmajor.shape)}"
        )
    packed_nmajor = packed_nmajor.contiguous()
    row_ids = row_ids.reshape(-1).to(
        device=packed_nmajor.device, dtype=torch.long
    ).contiguous()
    rows = int(row_ids.numel())
    out = torch.empty((rows, n, k), dtype=torch.int8, device=packed_nmajor.device)
    if rows == 0:
        return out
    if HAS_TRITON and packed_nmajor.is_cuda:
        total = rows * n * k
        _unpack_ternary_e2m1_rows_kernel[(triton.cdiv(total, 1024),)](
            packed_nmajor,
            row_ids,
            out,
            n,
            k,
            packed_nmajor.stride(0),
            packed_nmajor.stride(2),
            packed_nmajor.stride(1),
            total,
            BLOCK=1024,
        )
        return out
    packed = packed_nmajor.index_select(0, row_ids)
    low = packed & 0x0F
    high = packed >> 4
    codes = torch.stack((low, high), dim=-1).reshape(rows, n, k)
    return torch.where(codes == 0x02, 1, torch.where(codes == 0x0A, -1, 0)).to(torch.int8)


def ternary_from_quantized(w_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover (T int8, alpha) from an STE-quantized ternary weight (alpha*T)."""
    alpha = w_q.abs().amax().clamp_min(1e-12).float()
    t = torch.round(w_q.float() / alpha).clamp_(-1, 1).to(torch.int8)
    return t, alpha


# ---------------------------------------------------------------------------
# Dense ternary GEMM kernels
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _pack_ternary_2bit_kernel(source, packed, N, BLOCK: tl.constexpr, USE_INT64: tl.constexpr = False):
        if USE_INT64:
            byte_offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            byte_offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        source_offsets = byte_offsets * 4
        packed_value = tl.zeros((BLOCK,), dtype=tl.int32)
        for lane in range(4):
            offsets = source_offsets + lane
            value = tl.load(source + offsets, mask=offsets < N, other=0).to(tl.int8)
            code = tl.where(value > 0, 1, tl.where(value < 0, 2, 0)).to(tl.int32)
            packed_value |= code << (2 * lane)
        tl.store(
            packed + byte_offsets,
            packed_value.to(tl.uint8),
            mask=byte_offsets < (N + 3) // 4,
        )

    @triton.jit
    def _pack_ternary_2bit_kmajor_kernel(
        source,
        packed,
        E: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_INT64: tl.constexpr = False,
    ):
        if USE_INT64:
            offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            total = tl.cast(E, tl.int64) * (K // 4) * N
        else:
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            total = E * (K // 4) * N
        n = offsets % N
        packed_k = (offsets // N) % (K // 4)
        expert = offsets // ((K // 4) * N)
        source_base = expert * N * K + n * K + packed_k * 4
        packed_value = tl.zeros((BLOCK,), dtype=tl.int32)
        for lane in range(4):
            value = tl.load(
                source + source_base + lane,
                mask=offsets < total,
                other=0,
            ).to(tl.int8)
            code = tl.where(value > 0, 1, tl.where(value < 0, 2, 0)).to(tl.int32)
            packed_value |= code << (2 * lane)
        tl.store(
            packed + offsets,
            packed_value.to(tl.uint8),
            mask=offsets < total,
        )

    @triton.jit
    def _unpack_ternary_2bit_kernel(packed, output, N, BLOCK: tl.constexpr, USE_INT64: tl.constexpr = False):
        if USE_INT64:
            offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        byte = tl.load(packed + offsets // 4, mask=offsets < N, other=0).to(tl.uint8)
        code = (byte >> ((offsets % 4) * 2)) & 0x3
        value = tl.where(code == 1, 1, tl.where(code == 2, -1, 0)).to(tl.int8)
        tl.store(output + offsets, value, mask=offsets < N)

    @triton.jit
    def _unpack_ternary_2bit_rows_kernel(
        packed,
        row_ids,
        output,
        row_numel: tl.constexpr,
        total,
        BLOCK: tl.constexpr,
        USE_INT64: tl.constexpr = False,
    ):
        if USE_INT64:
            offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = offsets // row_numel
        in_row = offsets % row_numel
        source_row = tl.load(row_ids + row, mask=offsets < total, other=0).to(tl.int64)
        source_offset = source_row * row_numel + in_row
        byte = tl.load(packed + source_offset // 4, mask=offsets < total, other=0).to(tl.uint8)
        code = (byte >> ((source_offset % 4) * 2)) & 0x3
        value = tl.where(code == 1, 1, tl.where(code == 2, -1, 0)).to(tl.int8)
        tl.store(output + offsets, value, mask=offsets < total)

    @triton.jit
    def _unpack_ternary_2bit_kmajor_rows_kernel(
        packed,
        row_ids,
        output,
        N: tl.constexpr,
        K: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_K: tl.constexpr,
        STRIDE_N: tl.constexpr,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = offsets // (N * K)
        in_row = offsets % (N * K)
        n = in_row // K
        k = in_row % K
        expert = tl.load(row_ids + row, mask=offsets < total, other=0).to(tl.int64)
        byte = tl.load(
            packed
            + expert * STRIDE_E
            + (k // 4) * STRIDE_K
            + n * STRIDE_N,
            mask=offsets < total,
            other=0,
        ).to(tl.uint8)
        code = (byte >> ((k & 3) * 2)) & 0x3
        value = tl.where(code == 1, 1, tl.where(code == 2, -1, 0)).to(tl.int8)
        tl.store(output + offsets, value, mask=offsets < total)

    @triton.jit
    def _expand_ternary_2bit_kmajor_to_e2m1_nmajor_kernel(
        packed,
        output,
        E: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        SOURCE_N: tl.constexpr,
        SOURCE_K: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_K: tl.constexpr,
        STRIDE_N: tl.constexpr,
        total,
        TRANSPOSED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        if TRANSPOSED:
            packed_n = N // 2
            expert = offsets // (K * packed_n)
            in_expert = offsets % (K * packed_n)
            k = in_expert // packed_n
            n_pair = in_expert % packed_n
            n0 = n_pair * 2
            source_base = (
                expert * STRIDE_E
                + (k // 4) * STRIDE_K
                + n0 * STRIDE_N
            )
            shift = (k & 3) * 2
            source0 = tl.load(
                packed + source_base,
                mask=(offsets < total) & (k < SOURCE_K) & (n0 < SOURCE_N),
                other=0,
            ).to(tl.uint8)
            source1 = tl.load(
                packed + source_base + STRIDE_N,
                mask=(offsets < total)
                & (k < SOURCE_K)
                & (n0 + 1 < SOURCE_N),
                other=0,
            ).to(tl.uint8)
            code0 = (source0 >> shift) & 0x3
            code1 = (source1 >> shift) & 0x3
        else:
            packed_k = K // 2
            expert = offsets // (N * packed_k)
            in_expert = offsets % (N * packed_k)
            n = in_expert // packed_k
            k_pair = in_expert % packed_k
            k0 = k_pair * 2
            source = tl.load(
                packed
                + expert * STRIDE_E
                + (k0 // 4) * STRIDE_K
                + n * STRIDE_N,
                mask=(offsets < total) & (k0 < SOURCE_K) & (n < SOURCE_N),
                other=0,
            ).to(tl.uint8)
            shift = (k0 & 3) * 2
            code0 = (source >> shift) & 0x3
            code1 = (source >> (shift + 2)) & 0x3
        nibble0 = (code0 * 2 + (code0 >> 1) * 6).to(tl.uint8)
        nibble1 = (code1 * 2 + (code1 >> 1) * 6).to(tl.uint8)
        tl.store(
            output + offsets,
            nibble0 | (nibble1 << 4),
            mask=offsets < total,
        )

    @triton.jit
    def _expand_ternary_2bit_kmajor_to_e2m1_nmajor_forward_tiled_kernel(
        packed,
        output,
        N: tl.constexpr,
        K: tl.constexpr,
        SOURCE_N: tl.constexpr,
        SOURCE_K: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_K: tl.constexpr,
        STRIDE_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """Coalesced [K/4,N] -> [N,K/2] transpose plus exact E2M1 lift."""

        expert = tl.program_id(0)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        q = tl.program_id(2) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        source = tl.load(
            packed
            + expert * STRIDE_E
            + q[:, None] * STRIDE_K
            + n[None, :] * STRIDE_N,
            mask=(q[:, None] < SOURCE_K // 4)
            & (n[None, :] < SOURCE_N),
            other=0,
        ).to(tl.uint8)
        source = tl.trans(source)

        code0 = source & 0x3
        code1 = (source >> 2) & 0x3
        code2 = (source >> 4) & 0x3
        code3 = (source >> 6) & 0x3
        nibble0 = (code0 * 2 + (code0 >> 1) * 6).to(tl.uint8)
        nibble1 = (code1 * 2 + (code1 >> 1) * 6).to(tl.uint8)
        nibble2 = (code2 * 2 + (code2 >> 1) * 6).to(tl.uint8)
        nibble3 = (code3 * 2 + (code3 >> 1) * 6).to(tl.uint8)
        byte01 = nibble0 | (nibble1 << 4)
        byte23 = nibble2 | (nibble3 << 4)
        expanded = tl.interleave(byte01, byte23)

        output_k = (
            tl.program_id(2) * (2 * BLOCK_Q)
            + tl.arange(0, 2 * BLOCK_Q)
        )
        tl.store(
            output
            + expert * N * (K // 2)
            + n[:, None] * (K // 2)
            + output_k[None, :],
            expanded,
            mask=(n[:, None] < N) & (output_k[None, :] < K // 2),
        )

    @triton.jit
    def _expand_ternary_2bit_kmajor_to_e2m1_nmajor_transpose_tiled_kernel(
        packed,
        output,
        N: tl.constexpr,
        K: tl.constexpr,
        SOURCE_N: tl.constexpr,
        SOURCE_K: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_K: tl.constexpr,
        STRIDE_N: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Lift one source pair once, then emit all four transposed K lanes."""

        expert = tl.program_id(0)
        q = tl.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        pair = tl.program_id(2) * BLOCK_P + tl.arange(0, BLOCK_P)
        source_mask = (q[:, None] < SOURCE_K // 4) & (
            2 * pair[None, :] + 1 < SOURCE_N
        )
        output_mask = (q[:, None] < K // 4) & (pair[None, :] < N // 2)
        source_base = (
            expert * STRIDE_E
            + q[:, None] * STRIDE_K
            + (2 * pair[None, :]) * STRIDE_N
        )
        source0 = tl.load(
            packed + source_base,
            mask=source_mask,
            other=0,
        ).to(tl.uint8)
        source1 = tl.load(
            packed + source_base + STRIDE_N,
            mask=source_mask,
            other=0,
        ).to(tl.uint8)

        for lane in range(4):
            shift = 2 * lane
            code0 = (source0 >> shift) & 0x3
            code1 = (source1 >> shift) & 0x3
            nibble0 = (code0 * 2 + (code0 >> 1) * 6).to(tl.uint8)
            nibble1 = (code1 * 2 + (code1 >> 1) * 6).to(tl.uint8)
            output_k = q * 4 + lane
            tl.store(
                output
                + expert * K * (N // 2)
                + output_k[:, None] * (N // 2)
                + pair[None, :],
                nibble0 | (nibble1 << 4),
                mask=output_mask,
            )

    @triton.jit
    def _unpack_ternary_e2m1_rows_kernel(
        packed,
        row_ids,
        output,
        N: tl.constexpr,
        K: tl.constexpr,
        STRIDE_E: tl.constexpr,
        STRIDE_K: tl.constexpr,
        STRIDE_N: tl.constexpr,
        total,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = offsets // (N * K)
        in_row = offsets % (N * K)
        n = in_row // K
        k = in_row % K
        expert = tl.load(row_ids + row, mask=offsets < total, other=0).to(tl.int64)
        byte = tl.load(
            packed + expert * STRIDE_E + (k // 2) * STRIDE_K + n * STRIDE_N,
            mask=offsets < total,
            other=0,
        ).to(tl.uint8)
        code = tl.where((k & 1) == 0, byte & 0x0F, byte >> 4)
        value = tl.where(code == 0x02, 1, tl.where(code == 0x0A, -1, 0)).to(tl.int8)
        tl.store(output + offsets, value, mask=offsets < total)

    @triton.jit
    def _quant_rows_e4m3_kernel(
        x,
        relu2_grad_gate,
        out,
        scales,
        K,
        BK: tl.constexpr,
        RELU2: tl.constexpr,
        RELU2_GRAD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ok = tl.arange(0, BK)
        mask = ok < K
        v = tl.load(x + row * K + ok, mask=mask, other=0.0).to(tl.float32)
        if RELU2:
            activated = tl.maximum(v, 0.0)
            v = (activated * activated).to(tl.bfloat16).to(tl.float32)
        if RELU2_GRAD:
            gate = tl.load(
                relu2_grad_gate + row * K + ok,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            v = (
                v * (2.0 * tl.maximum(gate, 0.0))
            ).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6)
        q = (v * (448.0 / amax)).to(tl.float8e4nv)
        tl.store(out + row * K + ok, q.to(tl.uint8, bitcast=True), mask=mask)
        tl.store(scales + row, amax / 448.0)

    @triton.jit
    def _quant_rows_e4m3_indexed_kernel(
        x,
        relu2_grad_gate,
        row_ids,
        out,
        scales,
        K,
        BK: tl.constexpr,
        RELU2: tl.constexpr,
        RELU2_GRAD: tl.constexpr,
    ):
        out_row = tl.program_id(0).to(tl.int64)
        source_row = tl.load(row_ids + out_row).to(tl.int64)
        ok = tl.arange(0, BK)
        mask = ok < K
        v = tl.load(x + source_row * K + ok, mask=mask, other=0.0).to(tl.float32)
        if RELU2:
            activated = tl.maximum(v, 0.0)
            v = (activated * activated).to(tl.bfloat16).to(tl.float32)
        if RELU2_GRAD:
            gate = tl.load(
                relu2_grad_gate + source_row * K + ok,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            v = (
                v * (2.0 * tl.maximum(gate, 0.0))
            ).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6)
        q = (v * (448.0 / amax)).to(tl.float8e4nv)
        tl.store(out + out_row * K + ok, q.to(tl.uint8, bitcast=True), mask=mask)
        tl.store(scales + out_row, amax / 448.0)

    @triton.jit
    def _quant_rows_mxfp4_kernel(
        x,
        row_ids,
        packed,
        scales,
        rows,
        K: tl.constexpr,
        GROUPS: tl.constexpr,
        GROUPS_PER_PROGRAM: tl.constexpr,
        INDEXED: tl.constexpr,
        seed,
        SR: tl.constexpr,
    ):
        row = tl.program_id(0)
        group_base = tl.program_id(1) * GROUPS_PER_PROGRAM
        groups = group_base + tl.arange(0, GROUPS_PER_PROGRAM)
        lanes = tl.arange(0, 32)
        valid_groups = groups < GROUPS
        source_row = tl.load(row_ids + row).to(tl.int64) if INDEXED else row
        offsets = groups[:, None] * 32 + lanes[None, :]
        values = tl.load(
            x + source_row * K + offsets,
            mask=valid_groups[:, None],
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-12)
        exponent = tl.ceil(tl.log2(amax / 6.0))
        exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
        tl.store(
            scales + row * GROUPS + groups,
            (exponent + 127.0).to(tl.uint8),
            mask=valid_groups,
        )
        scaled = values / tl.exp2(exponent)[:, None]
        if SR == 1:
            # Exact interpolation works on the magnitude, so the sign is taken
            # from the undithered value and can never be flipped by dither.
            code = _sr_e2m1_code(
                tl.abs(scaled),
                _sr_uniform01(seed, _sr_global_index(source_row, offsets, K)),
            )
        else:
            if SR == 2:
                # Additive ULP dither, then the shipped RTN chain. The clamp
                # is mandatory: dither can push past e2m1's max of 6.
                scaled = _sr_dither_ulp(
                    scaled,
                    _sr_uniform01(
                        seed, _sr_global_index(source_row, offsets, K)
                    ),
                    MANTISSA=1,
                    MIN_ULP=0.5,
                )
                scaled = tl.minimum(tl.maximum(scaled, -6.0), 6.0)
            magnitude = tl.abs(scaled)
            code = (
                (magnitude > 0.25).to(tl.int32)
                + (magnitude > 0.75).to(tl.int32)
                + (magnitude > 1.25).to(tl.int32)
                + (magnitude > 1.75).to(tl.int32)
                + (magnitude > 2.5).to(tl.int32)
                + (magnitude > 3.5).to(tl.int32)
                + (magnitude > 5.0).to(tl.int32)
            )
        nibbles = tl.reshape(
            ((scaled < 0).to(tl.int32) << 3) | code,
            (GROUPS_PER_PROGRAM * 16, 2),
        )
        low, high = tl.split(nibbles)
        packed_offsets = group_base * 16 + tl.arange(0, GROUPS_PER_PROGRAM * 16)
        tl.store(
            packed + row * (K // 2) + packed_offsets,
            (low | (high << 4)).to(tl.uint8),
            mask=packed_offsets < K // 2,
        )

    @triton.jit
    def _quant_rows_mxfp8_kernel(
        x,
        row_ids,
        quantized,
        scales,
        K: tl.constexpr,
        GROUPS: tl.constexpr,
        GROUPS_PER_PROGRAM: tl.constexpr,
        INDEXED: tl.constexpr,
        seed,
        SR: tl.constexpr,
    ):
        row = tl.program_id(0)
        group_base = tl.program_id(1) * GROUPS_PER_PROGRAM
        groups = group_base + tl.arange(0, GROUPS_PER_PROGRAM)
        lanes = tl.arange(0, 32)
        valid_groups = groups < GROUPS
        source_row = tl.load(row_ids + row).to(tl.int64) if INDEXED else row
        offsets = groups[:, None] * 32 + lanes[None, :]
        values = tl.load(
            x + source_row * K + offsets,
            mask=valid_groups[:, None],
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-12)
        exponent = tl.ceil(tl.log2(amax / 448.0))
        exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
        tl.store(
            scales + row * GROUPS + groups,
            (exponent + 127.0).to(tl.uint8),
            mask=valid_groups,
        )
        if SR == 0:
            encoded = (values / tl.exp2(exponent)[:, None]).to(tl.float8e4nv)
        else:
            scaled = values / tl.exp2(exponent)[:, None]
            u = _sr_uniform01(seed, _sr_global_index(source_row, offsets, K))
            if SR == 1:
                encoded = _sr_e4m3_value(scaled, u).to(tl.float8e4nv)
            else:
                # The clamp is mandatory: dither can push past e4m3's max.
                scaled = _sr_dither_ulp(
                    scaled, u, MANTISSA=3, MIN_ULP=0.001953125
                )
                encoded = tl.minimum(
                    tl.maximum(scaled, -448.0), 448.0
                ).to(tl.float8e4nv)
        tl.store(
            quantized + row * K + offsets,
            encoded.to(tl.uint8, bitcast=True),
            mask=valid_groups[:, None],
        )

    @triton.jit
    def _swizzle_grouped_mxfp8_scales_kernel(
        source,
        offsets,
        counts,
        output,
        total,
        GROUPS: tl.constexpr,
        MAX_ROWS: tl.constexpr,
        K_GROUPS: tl.constexpr,
        COL_TILES: tl.constexpr,
        SEGMENT_BYTES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        group_span = MAX_ROWS * K_GROUPS
        expert = linear // group_span
        within_expert = linear % group_span
        local_row = within_expert // K_GROUPS
        k_group = within_expert % K_GROUPS
        valid = (linear < total) & (expert < GROUPS)
        count = tl.load(counts + expert, mask=valid, other=0).to(tl.int64)
        valid &= local_row < count
        source_row = tl.load(offsets + expert, mask=valid, other=0).to(tl.int64)
        source_row += local_row

        scale_tile_h = local_row // 128
        scale_tile_w = k_group // 4
        tile_offset = 512 * (scale_tile_h * COL_TILES + scale_tile_w)
        outer = local_row % 128
        inner = k_group % 4
        swizzled = tile_offset + (outer % 32) * 16 + (outer // 32) * 4 + inner
        value = tl.load(
            source + source_row * K_GROUPS + k_group,
            mask=valid,
            other=127,
        )
        tl.store(output + expert * SEGMENT_BYTES + swizzled, value, mask=valid)

    @triton.jit
    def _quant_grouped_rows_mxfp8_cutlass_kernel(
        x,
        relu2_grad_gate,
        col_scales,
        row_ids,
        row_group_ids,
        offsets,
        counts,
        quantized,
        swizzled_scales,
        materialized_transform,
        K: tl.constexpr,
        COL_SCALES: tl.constexpr,
        GROUPS: tl.constexpr,
        K_GROUPS: tl.constexpr,
        K_GROUPS_PER_PROGRAM: tl.constexpr,
        COL_TILES: tl.constexpr,
        SEGMENT_BYTES: tl.constexpr,
        SCALE_ROW_TILE_BYTES: tl.constexpr,
        INDEXED: tl.constexpr,
        DIRECT_GROUP_IDS: tl.constexpr,
        RELU2: tl.constexpr,
        RELU2_GRAD: tl.constexpr,
        MATERIALIZE_TRANSFORM: tl.constexpr,
        RAGGED_SCALES: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        seed,
        SR: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if DIRECT_GROUP_IDS:
            requested_expert = tl.load(row_group_ids + row).to(tl.int64)
            valid_expert = (requested_expert >= 0) & (requested_expert < GROUPS)
            expert = tl.minimum(tl.maximum(requested_expert, 0), GROUPS - 1)
        else:
            lo = 0
            hi = GROUPS
            for _ in range(SEARCH_STEPS):
                mid = (lo + hi) // 2
                safe_mid = tl.minimum(mid, GROUPS - 1)
                end = tl.load(offsets + safe_mid) + tl.load(counts + safe_mid)
                left = (mid < GROUPS) & (row < end)
                hi = tl.where(left, mid, hi)
                lo = tl.where(left, lo, mid + 1)
            expert = tl.minimum(lo, GROUPS - 1)
            valid_expert = True
        expert_offset = tl.load(offsets + expert).to(tl.int64)
        expert_count = tl.load(counts + expert).to(tl.int64)
        local_row = row - expert_offset
        # Padded grouped layouts contain alignment gaps between experts.
        # Binary search maps a gap row to the following expert, which gives a
        # negative local_row. Never let those rows write before that expert's
        # scale segment; CUTLASS only consumes the counted rows.
        valid_row = valid_expert & (local_row >= 0) & (local_row < expert_count)
        source_row = tl.load(row_ids + row).to(tl.int64) if INDEXED else row

        lanes = tl.arange(0, 32)
        k_groups = (
            tl.program_id(1) * K_GROUPS_PER_PROGRAM
            + tl.arange(0, K_GROUPS_PER_PROGRAM)
        )
        valid_k_groups = k_groups < K_GROUPS
        k_offsets = k_groups[:, None] * 32 + lanes[None, :]
        values = tl.load(
            x + source_row * K + k_offsets,
            mask=valid_k_groups[:, None],
            other=0.0,
        ).to(tl.float32)
        if RELU2:
            activated = tl.maximum(values, 0.0)
            # Match the eager BF16 activation materialization exactly.
            values = (activated * activated).to(tl.bfloat16).to(tl.float32)
        if RELU2_GRAD:
            gate = tl.load(
                relu2_grad_gate + source_row * K + k_offsets,
                mask=valid_k_groups[:, None],
                other=0.0,
            ).to(tl.float32)
            values = (
                values * (2.0 * tl.maximum(gate, 0.0))
            ).to(tl.bfloat16).to(tl.float32)
        if COL_SCALES:
            # T2 row scales on a TRANSPOSED (dgrad) projection: the output-row
            # scale of the forward projection lives on this GEMM's contraction
            # axis, so scale the base input per (expert, column) in fp32 right
            # before quantization -- no materialized temporaries, no extra
            # bf16 rounding (adapter coordinates stay on the unscaled input).
            col_scale = tl.load(
                col_scales + expert * K + k_offsets,
                mask=valid_k_groups[:, None],
                other=0.0,
            ).to(tl.float32)
            values = values * col_scale
        if MATERIALIZE_TRANSFORM:
            tl.store(
                materialized_transform + row * K + k_offsets,
                values.to(tl.bfloat16),
                mask=valid_k_groups[:, None],
            )
        amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-12)
        exponent = tl.ceil(tl.log2(amax / 448.0))
        exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
        if SR == 0:
            encoded = (values / tl.exp2(exponent)[:, None]).to(tl.float8e4nv)
        else:
            scaled = values / tl.exp2(exponent)[:, None]
            # Index the dither by the *source* row so a gathered row and the
            # same row quantized ungathered get identical bits.
            u = _sr_uniform01(seed, _sr_global_index(source_row, k_offsets, K))
            if SR == 1:
                encoded = _sr_e4m3_value(scaled, u).to(tl.float8e4nv)
            else:
                # The clamp is mandatory: dither can push past e4m3's max.
                scaled = _sr_dither_ulp(
                    scaled, u, MANTISSA=3, MIN_ULP=0.001953125
                )
                encoded = tl.minimum(
                    tl.maximum(scaled, -448.0), 448.0
                ).to(tl.float8e4nv)
        tl.store(
            quantized + row * K + k_offsets,
            encoded.to(tl.uint8, bitcast=True),
            mask=valid_k_groups[:, None],
        )

        scale_tile_h = local_row // 128
        scale_tile_w = k_groups // 4
        tile_offset = 512 * (scale_tile_h * COL_TILES + scale_tile_w)
        outer = local_row % 128
        inner = k_groups % 4
        swizzled = tile_offset + (outer % 32) * 16 + (outer // 32) * 4 + inner
        scale_base = expert * SEGMENT_BYTES
        if RAGGED_SCALES:
            # One guard tile per preceding group covers the only possible
            # ceil(a+b) carry mismatch, so variable segments never overlap.
            scale_base = (
                (expert_offset + 127) // 128 + expert
            ) * SCALE_ROW_TILE_BYTES
        tl.store(
            swizzled_scales + scale_base + swizzled,
            (exponent + 127.0).to(tl.uint8),
            mask=valid_row & valid_k_groups,
        )

    @triton.jit
    def _ternary_gemm_fp8_kernel(
        xq,  # u8 view of e4m3 [M, K]
        x_scale,  # fp32 [M]
        wq,  # u8 view of e4m3 [N, K]  (values in {0, +-1}, exact)
        y,  # bf16 [M, N]
        alpha,  # fp32 scalar tensor
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ACC16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = pid_m * BM + tl.arange(0, BM)
        on = pid_n * BN + tl.arange(0, BN)
        m_mask = om < M
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            a = tl.load(xq + om[:, None] * K + ok[None, :], mask=m_mask[:, None], other=0).to(
                tl.float8e4nv, bitcast=True
            )
            b = tl.load(wq + on[None, :] * K + ok[:, None]).to(tl.float8e4nv, bitcast=True)
            if ACC16:
                # Two-level accumulation: fp16 within the BK slab (full-rate
                # tensor cores on RTX-class parts), fp32 across slabs.
                acc += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
            else:
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        av = tl.load(alpha)
        xs = tl.load(x_scale + om, mask=m_mask, other=0.0)
        out = acc * (xs * av)[:, None]
        tl.store(
            y + om[:, None] * N + on[None, :],
            out.to(y.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit
    def _ternary_gemm_mxfp4_kernel(
        xq,  # packed e2m1 [M, K//2]
        x_scale,  # ue8m0 [M, K//32]
        wq,  # packed e2m1 [N, K//2]
        w_scale,  # ue8m0 [N, K//32] (constant 127 == 1.0)
        y,  # bf16 [M, N]
        alpha,  # fp32 scalar tensor
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        om = pid_m * BM + tl.arange(0, BM)
        on = pid_n * BN + tl.arange(0, BN)
        m_mask = om < M
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            okp = kk // 2 + tl.arange(0, BK // 2)
            oks = kk // 32 + tl.arange(0, BK // 32)
            a = tl.load(
                xq + om[:, None] * (K // 2) + okp[None, :], mask=m_mask[:, None], other=0
            ).to(tl.uint8)
            asc = tl.load(
                x_scale + om[:, None] * (K // 32) + oks[None, :],
                mask=m_mask[:, None],
                other=127,
            ).to(tl.uint8)
            b = tl.load(wq + okp[:, None] * N + on[None, :]).to(tl.uint8)
            bsc = tl.load(w_scale + on[:, None] * (K // 32) + oks[None, :]).to(tl.uint8)
            acc += tl.dot_scaled(
                a,
                asc,
                "e2m1",
                b,
                bsc,
                "e2m1",
                lhs_k_pack=True,
                rhs_k_pack=True,
                out_dtype=tl.float32,
            )
        av = tl.load(alpha)
        out = acc * av
        tl.store(
            y + om[:, None] * N + on[None, :],
            out.to(y.dtype.element_ty),
            mask=m_mask[:, None],
        )

    # -----------------------------------------------------------------------
    # Grouped (expert-sorted, varlen) ternary GEMM
    # -----------------------------------------------------------------------

    @triton.jit
    def _grouped_ternary_gemm_fp8_kernel(
        xq,  # e4m3 [rows,K] or packed e2m1 [rows,K/2]
        x_scale,  # fp32 [rows] or ue8m0 [rows,K/32]
        wt,  # i8 [E,N,K] or packed e2m1 K-major [E,K/2,N]
        alphas,  # fp32 [E]
        lora_live_coordinates,  # optional bf16 [total_rows,R]
        lora_anchor_coordinates,  # optional bf16 [total_rows,*]
        lora_second_live,  # optional bf16 [E,N,R] or [E,R,N]
        lora_second_anchor,  # optional bf16 [E,N,R] or [E,R,N]
        y,  # bf16 [total_rows, N]
        activation_out,  # optional bf16 [total_rows, N]
        activation_gate,  # optional bf16 [total_rows, N]
        scatter_out,  # optional bf16 [n_tokens, N]
        scatter_tids,  # optional int64 [total_rows]
        scatter_weights,  # optional bf16 [total_rows]
        tile_expert,  # int32 [num_m_tiles] expert id per M tile
        tile_row0,  # int32 [num_m_tiles] first row of the tile
        tile_rows,  # int32 [num_m_tiles] valid rows in the tile
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        W_STRIDE_E: tl.constexpr,
        W_STRIDE_N: tl.constexpr,
        W_STRIDE_K: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ACC16: tl.constexpr,
        N_TILE_OFFSET: tl.constexpr,
        LORA_EPILOGUE: tl.constexpr,
        LORA_TRANSPOSED: tl.constexpr,
        LORA_R: tl.constexpr,
        LORA_BR: tl.constexpr,
        LORA_ANCHOR_STRIDE: tl.constexpr,
        LORA_SCALE: tl.constexpr,
        RELU2: tl.constexpr,
        RELU2_GRAD: tl.constexpr,
        SCATTER: tl.constexpr,
        SCATTER_WEIGHTED: tl.constexpr,
        STORE_Y: tl.constexpr,
        DIRECT_MAP: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        WEIGHT_FP4: tl.constexpr,
        WEIGHT_2BIT: tl.constexpr,
        WEIGHT_TRANSPOSED: tl.constexpr,
        ACT_FP4: tl.constexpr,
        ACT_MXFP8: tl.constexpr,
        ACTIVATION_ROW_START: tl.constexpr,
        ACTIVATION_ROW_END: tl.constexpr,
        ROW_SCALES: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1) + N_TILE_OFFSET
        if DIRECT_MAP:
            valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
            lo = 0
            hi = N_ACTIVE
            for _ in range(SEARCH_STEPS):
                mid = (lo + hi) // 2
                safe_mid = tl.minimum(mid, N_ACTIVE - 1)
                end = tl.load(direct_tile_ends + safe_mid)
                left = (mid < N_ACTIVE) & (pid_t < end)
                hi = tl.where(left, mid, hi)
                lo = tl.where(left, lo, mid + 1)
            active_idx = tl.minimum(lo, N_ACTIVE - 1)
            previous_end = tl.where(
                active_idx > 0,
                tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
                0,
            )
            tile_in_expert = pid_t - previous_end
            e = tl.load(direct_active_experts + active_idx)
            row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
            count = tl.load(direct_counts + active_idx)
            nrows = tl.where(valid_tile, tl.minimum(count - tile_in_expert * BM, BM), 0)
        else:
            e = tl.load(tile_expert + pid_t)
            row0 = tl.load(tile_row0 + pid_t)
            nrows = tl.load(tile_rows + pid_t)
        om = row0 + tl.arange(0, BM)
        m_mask = (
            (tl.arange(0, BM) < nrows)
            & (om >= ACTIVATION_ROW_START)
            & (om < ACTIVATION_ROW_END)
        )
        activation_rows = om - ACTIVATION_ROW_START
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        w_base = wt + e.to(tl.int64) * W_STRIDE_E
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            if ACT_FP4:
                okp_a = kk // 2 + tl.arange(0, BK // 2)
                oks_a = kk // 32 + tl.arange(0, BK // 32)
                a_bits = tl.load(
                    xq
                    + activation_rows[:, None].to(tl.int64) * (K // 2)
                    + okp_a[None, :],
                    mask=m_mask[:, None] & (okp_a[None, :] < (K // 2)),
                    other=0,
                ).to(tl.uint8)
                asc = tl.load(
                    x_scale + om[:, None].to(tl.int64) * (K // 32) + oks_a[None, :],
                    mask=m_mask[:, None] & (oks_a[None, :] < (K // 32)),
                    other=127,
                ).to(tl.uint8)
            else:
                a_bits = tl.load(
                    xq
                    + activation_rows[:, None].to(tl.int64) * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0,
                ).to(tl.uint8)
                if ACT_MXFP8:
                    oks_a = kk // 32 + tl.arange(0, BK // 32)
                    asc = tl.load(
                        x_scale
                        + activation_rows[:, None].to(tl.int64) * (K // 32)
                        + oks_a[None, :],
                        mask=m_mask[:, None] & (oks_a[None, :] < (K // 32)),
                        other=127,
                    ).to(tl.uint8)
            if WEIGHT_FP4:
                # SM120 mixed FP8xFP4 MMA. Activations retain the existing
                # per-row E4M3 quantization; exact ternary weights stay packed
                # E2M1 in K-major order for the entire FAA window. Unit UE8M0
                # block scales are synthesized in registers, so no weight
                # dequantization or scale-buffer traffic exists on this path.
                if WEIGHT_2BIT:
                    # Resident source packs four adjacent reduction trits per
                    # byte. Expand only this MMA tile into exact E2M1 nibbles.
                    # This retains FP4 tensor-core execution while halving the
                    # persistent cache relative to an E2M1 source.
                    if WEIGHT_TRANSPOSED:
                        # Four adjacent output lanes share one source byte.
                        # Load that byte once per reduction row, then expand
                        # all four selected trits into adjacent E2M1 columns.
                        pair = tl.arange(0, BK // 2)
                        source_k0 = kk + pair * 2
                        source_k1 = source_k0 + 1
                        output_quad = pid_n * (BN // 4) + tl.arange(0, BN // 4)
                        source0 = tl.load(
                            w_base
                            + output_quad[None, :].to(tl.int64)
                            * W_STRIDE_N
                            + source_k0[:, None].to(tl.int64) * W_STRIDE_K,
                            mask=(source_k0[:, None] < K)
                            & (output_quad[None, :] < (N // 4)),
                            other=0,
                        ).to(tl.uint8)
                        source1 = tl.load(
                            w_base
                            + output_quad[None, :].to(tl.int64)
                            * W_STRIDE_N
                            + source_k1[:, None].to(tl.int64) * W_STRIDE_K,
                            mask=(source_k1[:, None] < K)
                            & (output_quad[None, :] < (N // 4)),
                            other=0,
                        ).to(tl.uint8)
                        code00 = source0 & 0x3
                        code01 = (source0 >> 2) & 0x3
                        code02 = (source0 >> 4) & 0x3
                        code03 = (source0 >> 6) & 0x3
                        code10 = source1 & 0x3
                        code11 = (source1 >> 2) & 0x3
                        code12 = (source1 >> 4) & 0x3
                        code13 = (source1 >> 6) & 0x3

                        nibble00 = (code00 * 2 + (code00 >> 1) * 6).to(tl.uint8)
                        nibble01 = (code01 * 2 + (code01 >> 1) * 6).to(tl.uint8)
                        nibble02 = (code02 * 2 + (code02 >> 1) * 6).to(tl.uint8)
                        nibble03 = (code03 * 2 + (code03 >> 1) * 6).to(tl.uint8)
                        nibble10 = (code10 * 2 + (code10 >> 1) * 6).to(tl.uint8)
                        nibble11 = (code11 * 2 + (code11 >> 1) * 6).to(tl.uint8)
                        nibble12 = (code12 * 2 + (code12 >> 1) * 6).to(tl.uint8)
                        nibble13 = (code13 * 2 + (code13 >> 1) * 6).to(tl.uint8)
                        packed0 = nibble00 | (nibble10 << 4)
                        packed1 = nibble01 | (nibble11 << 4)
                        packed2 = nibble02 | (nibble12 << 4)
                        packed3 = nibble03 | (nibble13 << 4)
                        packed_even = tl.interleave(packed0, packed2)
                        packed_odd = tl.interleave(packed1, packed3)
                        b = tl.interleave(packed_even, packed_odd)
                    else:
                        # Each source byte supplies two adjacent packed-E2M1
                        # reduction bytes. Orient the tile so interleave grows
                        # K while preserving the [K/2, N] MMA contract.
                        quad = tl.arange(0, BK // 4)
                        packed_k = kk // 4 + quad
                        source_quad = tl.load(
                            w_base
                            + packed_k[None, :].to(tl.int64) * W_STRIDE_N
                            + on[:, None].to(tl.int64) * W_STRIDE_K,
                            mask=(packed_k[None, :] < (K // 4))
                            & n_mask[:, None],
                            other=0,
                        ).to(tl.uint8)
                        code0 = source_quad & 0x3
                        code1 = (source_quad >> 2) & 0x3
                        code2 = (source_quad >> 4) & 0x3
                        code3 = (source_quad >> 6) & 0x3
                        # Valid wire codes map 0->0x0, 1->0x2, 2->0xA.
                        nibble0 = (code0 * 2 + (code0 >> 1) * 6).to(tl.uint8)
                        nibble1 = (code1 * 2 + (code1 >> 1) * 6).to(tl.uint8)
                        nibble2 = (code2 * 2 + (code2 >> 1) * 6).to(tl.uint8)
                        nibble3 = (code3 * 2 + (code3 >> 1) * 6).to(tl.uint8)
                        packed01 = nibble0 | (nibble1 << 4)
                        packed23 = nibble2 | (nibble3 << 4)
                        b = tl.trans(tl.interleave(packed01, packed23))
                elif WEIGHT_TRANSPOSED:
                    # Source is the forward cache [source_K/2, source_N].
                    # For W^T, gather adjacent reduction values from source
                    # rows and repack their selected output nibble into the
                    # K-packed operand expected by dot_scaled. This is exact:
                    # no numeric conversion or requantization occurs.
                    pair = tl.arange(0, BK // 2)
                    source_k0 = kk + pair * 2
                    source_k1 = source_k0 + 1
                    source_packed_n = pid_n * (BN // 2) + tl.arange(0, BN // 2)
                    source0 = tl.load(
                        w_base
                        + source_packed_n[None, :].to(tl.int64) * W_STRIDE_N
                        + source_k0[:, None].to(tl.int64) * W_STRIDE_K,
                        mask=(source_k0[:, None] < K)
                        & (source_packed_n[None, :] < (N // 2)),
                        other=0,
                    ).to(tl.uint8)
                    source1 = tl.load(
                        w_base
                        + source_packed_n[None, :].to(tl.int64) * W_STRIDE_N
                        + source_k1[:, None].to(tl.int64) * W_STRIDE_K,
                        mask=(source_k1[:, None] < K)
                        & (source_packed_n[None, :] < (N // 2)),
                        other=0,
                    ).to(tl.uint8)
                    packed_even = ((source0 & 0x0F) | ((source1 & 0x0F) << 4)).to(
                        tl.uint8
                    )
                    packed_odd = ((source0 >> 4) | ((source1 >> 4) << 4)).to(tl.uint8)
                    b = tl.interleave(packed_even, packed_odd)
                else:
                    okp = kk // 2 + tl.arange(0, BK // 2)
                    b = tl.load(
                        w_base
                        + okp[:, None].to(tl.int64) * W_STRIDE_N
                        + on[None, :].to(tl.int64) * W_STRIDE_K,
                        mask=(okp[:, None] < (K // 2)) & n_mask[None, :],
                        other=0,
                    ).to(tl.uint8)
                if not ACT_FP4 and not ACT_MXFP8:
                    asc = tl.full((BM, BK // 32), 127, tl.uint8)
                bsc = tl.full((BN, BK // 32), 127, tl.uint8)
                acc += tl.dot_scaled(
                    a_bits,
                    asc,
                    "e2m1" if ACT_FP4 else "e4m3",
                    b,
                    bsc,
                    "e2m1",
                    lhs_k_pack=True,
                    rhs_k_pack=True,
                    out_dtype=tl.float32,
                )
            else:
                a = a_bits.to(tl.float8e4nv, bitcast=True)
                # Ternary values are exactly representable in e4m3. Encode
                # the three values in registers instead of materializing an
                # E*N*K fp8 copy before every GEMM.
                ti = tl.load(
                    w_base
                    + on[None, :].to(tl.int64) * W_STRIDE_N
                    + ok[:, None].to(tl.int64) * W_STRIDE_K,
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0,
                ).to(tl.int8)
                b = ti.to(tl.float32).to(tl.float8e4nv)
                if ACC16:
                    acc += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        if ROW_SCALES:
            av = tl.load(alphas + e * N + on, mask=n_mask, other=0)[None, :]
        else:
            av = tl.load(alphas + e)
        if ACT_FP4 or ACT_MXFP8:
            out = acc * av
        else:
            xs = tl.load(
                x_scale + activation_rows,
                mask=m_mask,
                other=0.0,
            )
            if ROW_SCALES:
                out = acc * xs[:, None] * av
            else:
                out = acc * (xs * av)[:, None]
        # Preserve the eager path's BF16 GEMM-output rounding before applying
        # the activation/derivative. This makes the fusion a traffic change,
        # not a precision-policy change.
        rounded = out.to(y.dtype.element_ty)
        if LORA_EPILOGUE:
            rr = tl.arange(0, LORA_BR)
            r_mask = rr < LORA_R
            live_coordinates = tl.load(
                lora_live_coordinates
                + om[:, None].to(tl.int64) * LORA_R
                + rr[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            anchor_coordinates = tl.load(
                lora_anchor_coordinates
                + om[:, None].to(tl.int64) * LORA_ANCHOR_STRIDE
                + rr[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            second_live_base = (
                lora_second_live + e.to(tl.int64) * N * LORA_R
            )
            second_anchor_base = (
                lora_second_anchor + e.to(tl.int64) * N * LORA_R
            )
            if LORA_TRANSPOSED:
                live_second = tl.load(
                    second_live_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :],
                    mask=r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_second = tl.load(
                    second_anchor_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :],
                    mask=r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                live_second = tl.load(
                    second_live_base
                    + on[None, :].to(tl.int64) * LORA_R
                    + rr[:, None],
                    mask=n_mask[None, :] & r_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_second = tl.load(
                    second_anchor_base
                    + on[None, :].to(tl.int64) * LORA_R
                    + rr[:, None],
                    mask=n_mask[None, :] & r_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            update = tl.dot(
                live_coordinates,
                live_second,
                out_dtype=tl.float32,
            )
            update -= tl.dot(
                anchor_coordinates,
                anchor_second,
                out_dtype=tl.float32,
            )
            update *= LORA_SCALE
            rounded = (
                update + rounded.to(tl.float32)
            ).to(y.dtype.element_ty)
        if RELU2:
            act = tl.maximum(rounded.to(tl.float32), 0.0)
            tl.store(
                activation_out + om[:, None].to(tl.int64) * N + on[None, :],
                (act * act).to(y.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        if RELU2_GRAD:
            gate = tl.load(
                activation_gate + om[:, None].to(tl.int64) * N + on[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            rounded = rounded.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
        if SCATTER:
            token_id = tl.load(scatter_tids + om, mask=m_mask, other=0).to(tl.int64)
            route_weight = (
                tl.load(scatter_weights + om, mask=m_mask, other=0.0).to(tl.float32)
                if SCATTER_WEIGHTED
                else 1.0
            )
            # Match the reference path's BF16 GEMM rounding, BF16 route
            # multiply, and BF16 index_add accumulation semantics.
            contribution = (rounded.to(tl.float32) * route_weight[:, None]).to(
                y.dtype.element_ty
            )
            tl.atomic_add(
                scatter_out + token_id[:, None] * N + on[None, :],
                contribution,
                mask=m_mask[:, None] & n_mask[None, :],
            )
            if STORE_Y:
                tl.store(
                    y + om[:, None].to(tl.int64) * N + on[None, :],
                    rounded.to(y.dtype.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            tl.store(
                y + om[:, None].to(tl.int64) * N + on[None, :],
                rounded.to(y.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )

    @triton.jit
    def _grouped_wgrad_kernel(
        left,  # [rows, R]
        left_relu2_grad_gate,  # optional [rows, R]
        right,  # [rows, C]
        offsets,  # [E]
        counts,  # [E]
        out,  # [E, R, C]
        expert_ids,  # optional output expert id per input group
        right_row_ids,  # optional [rows]
        R: tl.constexpr,
        C: tl.constexpr,
        BR: tl.constexpr,
        BC: tl.constexpr,
        BT: tl.constexpr,
        RIGHT_INDEXED: tl.constexpr,
        RIGHT_RELU2: tl.constexpr,
        LEFT_RELU2_GRAD: tl.constexpr,
        ACCUMULATE: tl.constexpr,
        FP32_ACC: tl.constexpr,
    ):
        eid = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_c = tl.program_id(2)
        rr = pid_r * BR + tl.arange(0, BR)
        cc = pid_c * BC + tl.arange(0, BC)
        rmask = rr < R
        cmask = cc < C
        row0 = tl.load(offsets + eid).to(tl.int64)
        count = tl.load(counts + eid).to(tl.int64)
        acc = tl.zeros((BR, BC), dtype=tl.float32)
        for start in range(0, count, BT):
            tt = start + tl.arange(0, BT)
            tmask = tt < count
            rows = row0 + tt
            a = tl.load(
                left + rows[:, None] * R + rr[None, :],
                mask=tmask[:, None] & rmask[None, :],
                other=0.0,
            )
            if LEFT_RELU2_GRAD:
                gate = tl.load(
                    left_relu2_grad_gate + rows[:, None] * R + rr[None, :],
                    mask=tmask[:, None] & rmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            right_rows = (
                tl.load(right_row_ids + rows, mask=tmask, other=0).to(tl.int64)
                if RIGHT_INDEXED
                else rows
            )
            b = tl.load(
                right + right_rows[:, None] * C + cc[None, :],
                mask=tmask[:, None] & cmask[None, :],
                other=0.0,
            )
            if RIGHT_RELU2:
                b = tl.maximum(b.to(tl.float32), 0.0)
                b = (b * b).to(tl.bfloat16)
            acc += tl.dot(tl.trans(a), b, out_dtype=tl.float32)
        out_eid = tl.load(expert_ids + eid).to(tl.int64) if ACCUMULATE else eid.to(tl.int64)
        out_ptr = out + out_eid * R * C + rr[:, None] * C + cc[None, :]
        mask = rmask[:, None] & cmask[None, :]
        if FP32_ACC:
            # An FP32 accumulation bank asked for an exact running sum. Rounding
            # the tile accumulator to BF16 first would throw away most of what
            # the wider bank was allocated to keep.
            rounded = acc
        else:
            rounded = acc.to(tl.bfloat16)
        if ACCUMULATE:
            previous = tl.load(out_ptr, mask=mask, other=0.0).to(tl.float32)
            rounded = (previous + rounded.to(tl.float32)).to(out.dtype.element_ty)
        tl.store(out_ptr, rounded, mask=mask)

    @triton.jit
    def _grouped_scatter_kernel(
        values,  # bf16 [rows, N]
        scatter_out,  # bf16 [tokens, N]
        scatter_tids,  # int64 [rows]
        scatter_weights,  # bf16/fp32 [rows]
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        WEIGHTED: tl.constexpr,
    ):
        """Scatter a grouped GEMM output with its original tile geometry."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(valid_tile, tl.minimum(count - tile_in_expert * BM, BM), 0)
        om = row0 + tl.arange(0, BM)
        on = pid_n * BN + tl.arange(0, BN)
        mask = (tl.arange(0, BM)[:, None] < nrows) & (on[None, :] < N)
        rounded = tl.load(
            values + om[:, None].to(tl.int64) * N + on[None, :],
            mask=mask,
            other=0.0,
        ).to(values.dtype.element_ty)
        token_id = tl.load(
            scatter_tids + om,
            mask=tl.arange(0, BM) < nrows,
            other=0,
        ).to(tl.int64)
        route_weight = (
            tl.load(
                scatter_weights + om,
                mask=tl.arange(0, BM) < nrows,
                other=0.0,
            ).to(tl.float32)
            if WEIGHTED
            else 1.0
        )
        contribution = (rounded.to(tl.float32) * route_weight[:, None]).to(
            values.dtype.element_ty
        )
        tl.atomic_add(
            scatter_out + token_id[:, None] * N + on[None, :],
            contribution,
            mask=mask,
        )

    @triton.jit
    def _deterministic_route_reduce_kernel(
        values,  # bf16 [sorted assignments, N]
        output,  # bf16 [tokens, N]
        inverse_sort,  # int64 [original assignment] -> sorted row
        token_offsets,  # int64 [tokens]
        token_counts,  # int64 [tokens]
        weights,  # optional bf16/fp32 [original assignments]
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        MAX_ASSIGNMENTS: tl.constexpr,
        WEIGHTED: tl.constexpr,
        ACCUMULATE_FP32: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        feature = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        feature_mask = feature < N
        count = tl.load(token_counts + token).to(tl.int64)
        base = tl.load(token_offsets + token).to(tl.int64)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for slot in range(MAX_ASSIGNMENTS):
            valid = slot < count
            original_row = base + slot
            sorted_row = tl.load(
                inverse_sort + original_row, mask=valid, other=0
            ).to(tl.int64)
            value = tl.load(
                values + sorted_row * N + feature,
                mask=valid & feature_mask,
                other=0.0,
            ).to(tl.float32)
            route_weight = (
                tl.load(weights + original_row, mask=valid, other=0.0).to(
                    tl.float32
                )
                if WEIGHTED
                else 1.0
            )
            contribution = value * route_weight
            if ACCUMULATE_FP32:
                acc += contribution
            else:
                contribution = contribution.to(tl.bfloat16).to(tl.float32)
                # Match BF16 index_add semantics, but in a fixed original-route
                # order so kernel scheduling cannot change the training path.
                acc = (acc + contribution).to(tl.bfloat16).to(tl.float32)
        tl.store(output + token * N + feature, acc, mask=feature_mask)

    @triton.jit
    def _deterministic_topk_route_reduce_kernel(
        values,  # bf16 [expert-sorted assignments, N]
        output,  # bf16 [tokens, N]
        inverse_sort,  # int64 [original assignment] -> sorted row
        weights,  # optional bf16/fp32 [original assignments]
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TOP_K: tl.constexpr,
        WEIGHTED: tl.constexpr,
        ACCUMULATE_FP32: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        feature = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        feature_mask = feature < N
        base = token * TOP_K
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for slot in range(TOP_K):
            original_row = base + slot
            sorted_row = tl.load(inverse_sort + original_row).to(tl.int64)
            value = tl.load(
                values + sorted_row * N + feature,
                mask=feature_mask,
                other=0.0,
            ).to(tl.float32)
            route_weight = (
                tl.load(weights + original_row).to(tl.float32)
                if WEIGHTED
                else 1.0
            )
            contribution = value * route_weight
            if ACCUMULATE_FP32:
                acc += contribution
            else:
                contribution = contribution.to(tl.bfloat16).to(tl.float32)
                acc = (acc + contribution).to(tl.bfloat16).to(tl.float32)
        tl.store(output + token * N + feature, acc, mask=feature_mask)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------


def ternary_gemm(
    x: torch.Tensor,
    t_i8: torch.Tensor,
    alpha: torch.Tensor,
    *,
    fmt: str = "fp8",
    acc16: bool = False,
    packed: Optional[dict] = None,
) -> torch.Tensor:
    """y = x @ (alpha * T)^T with a native low-precision GEMM.

    Args:
        x: (..., K) bf16/fp16/fp32 activations.
        t_i8: (N, K) int8 ternary weight values in {-1, 0, 1}.
        alpha: () fp32 scalar tensor.
        fmt: 'fp8' (e4m3 x e4m3) or 'mxfp4' (e2m1 x e2m1, block-scaled).
        acc16: fp8 only — two-level fp16/fp32 accumulation.
        packed: optional cache dict to reuse packed weights across calls.
    """
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2d.shape
    N = t_i8.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    if M == 0:
        return y.reshape(*orig_shape[:-1], N)

    if fmt == "fp8":
        key = "wq_fp8"
        if packed is None or key not in packed:
            wq = t_i8.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
            if packed is not None:
                packed[key] = wq
        else:
            wq = packed[key]
        xq, xs = quantize_rows_e4m3(x2d)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 128))
        _ternary_gemm_fp8_kernel[grid](
            xq,
            xs,
            wq,
            y,
            alpha.reshape(1),
            M,
            N=N,
            K=K,
            BM=64,
            BN=128,
            BK=128,
            ACC16=acc16,
            num_warps=8,
            num_stages=3,
        )
    elif fmt == "mxfp4":
        key = "wq_mxfp4"
        if packed is None or key not in packed:
            # K-major packed layout ([K/2, N]) keeps dot_scaled on the native
            # block-scaled MMA path (a transposed operand falls off it).
            wq = pack_ternary_e2m1(t_i8).t().contiguous()
            ws = torch.full((N, K // 32), 127, device=x.device, dtype=torch.uint8)
            if packed is not None:
                packed[key] = (wq, ws)
        else:
            wq, ws = packed[key]
        xq, xs = quantize_rows_mxfp4(x2d)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 128))
        _ternary_gemm_mxfp4_kernel[grid](
            xq,
            xs,
            wq,
            ws,
            y,
            alpha.reshape(1),
            M,
            N=N,
            K=K,
            BM=64,
            BN=128,
            BK=128,
            num_warps=8,
            num_stages=3,
        )
    else:
        raise ValueError(f"unknown fmt {fmt!r}")
    return y.reshape(*orig_shape[:-1], N)


def build_group_tile_map(
    expert_offsets: torch.Tensor,
    expert_counts: torch.Tensor,
    active_expert_ids: torch.Tensor,
    block_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """M-tile -> (expert, row range) map for the grouped kernel (GPU ops).

    One host sync (total tile count for the launch grid) — same order of
    host interaction as the existing chunked-bmm path.
    """
    tiles_per = (expert_counts + block_m - 1) // block_m
    total_tiles = int(tiles_per.sum().item())
    tile_expert = torch.repeat_interleave(active_expert_ids.to(torch.int32), tiles_per)
    # first tile index of each expert
    starts = torch.cumsum(tiles_per, 0) - tiles_per
    tile_idx = torch.arange(total_tiles, device=expert_counts.device)
    tile_in_expert = tile_idx - torch.repeat_interleave(starts, tiles_per)
    tile_row0 = (torch.repeat_interleave(expert_offsets, tiles_per) + tile_in_expert * block_m).to(
        torch.int32
    )
    remaining = (
        torch.repeat_interleave(expert_counts, tiles_per) - tile_in_expert * block_m
    ).clamp_max(block_m)
    return tile_expert, tile_row0, remaining.to(torch.int32), total_tiles


def build_group_tile_direct(
    expert_offsets: torch.Tensor,
    expert_counts: torch.Tensor,
    active_expert_ids: torch.Tensor,
    total_rows: int,
    block_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build sync-free grouped metadata and a conservative launch-grid bound."""
    tiles_per = (expert_counts + block_m - 1) // block_m
    tile_ends = torch.cumsum(tiles_per, 0)
    launch_tiles = (int(total_rows) + block_m - 1) // block_m + int(expert_counts.numel())
    return active_expert_ids, expert_offsets, expert_counts, tile_ends, launch_tiles


def grouped_ternary_gemm(
    x_sorted: torch.Tensor,
    t_i8_stack: Optional[torch.Tensor],
    alphas: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    total_tiles: int,
    *,
    acc16: bool = False,
    xq: Optional[torch.Tensor] = None,
    xs: Optional[torch.Tensor] = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: Optional[torch.Tensor] = None,
    relu2: bool = False,
    relu2_grad: Optional[torch.Tensor] = None,
    zero_fill: bool = True,
    scatter_out: Optional[torch.Tensor] = None,
    scatter_tids: Optional[torch.Tensor] = None,
    scatter_weights: Optional[torch.Tensor] = None,
    return_unscattered: bool = False,
    source_row_ids: Optional[torch.Tensor] = None,
    direct_map: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    weight_format: str = "fp8",
    activation_format: str = "fp8",
    packed_weights: Optional[torch.Tensor] = None,
    packed_weights_transposed: bool = False,
    output: Optional[torch.Tensor] = None,
    lora_live_coordinates: Optional[torch.Tensor] = None,
    lora_anchor_coordinates: Optional[torch.Tensor] = None,
    lora_second_live: Optional[torch.Tensor] = None,
    lora_second_anchor: Optional[torch.Tensor] = None,
    lora_scale: float = 1.0,
    lora_transposed: bool = False,
    _activation_row_start: int = 0,
    _activation_row_end: Optional[int] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Expert-sorted varlen grouped GEMM: y[rows_e] = x[rows_e] @ (a_e T_e)^T.

    x_sorted: (total_rows, K) expert-sorted tokens (mesh moe_grouped layout).
    t_i8_stack: (E, N, K) int8 ternary stacks. alphas: (E,) fp32.
    """
    K = int(x_sorted.shape[1])
    total_rows = int(source_row_ids.numel()) if source_row_ids is not None else int(x_sorted.shape[0])
    weight_2bit = weight_format == "fp8_fp4_2bit"
    weight_fp4 = weight_format in {"fp8_fp4", "fp8_fp4_2bit"}
    activation_fp4 = activation_format == "mxfp4"
    activation_mxfp8 = activation_format == "mxfp8"
    if weight_format not in ("fp8", "fp8_fp4", "fp8_fp4_2bit"):
        raise ValueError(f"unknown grouped weight format {weight_format!r}")
    if activation_format not in ("fp8", "mxfp8", "mxfp4"):
        raise ValueError(f"unknown grouped activation format {activation_format!r}")
    if (activation_fp4 or activation_mxfp8) and not weight_fp4:
        raise ValueError("block-scaled activations require persistent FP4 expert weights")
    # SM120's fp8 dot lowering is not reliable for a K-strided weight load.
    # Callers on the hot path provide a boundary-cached contiguous transpose;
    # retain a correctness fallback for other callers. In FP4 mode the packed
    # cache is the operand, so a non-contiguous int8 tensor is shape metadata
    # only and must not trigger a second full-size transpose cache.
    if weight_fp4 and packed_weights is not None:
        if packed_weights.dim() != 3:
            raise ValueError("packed FP4 expert weights must be three-dimensional")
        if packed_weights_transposed:
            E, packed_n, source_k = (int(v) for v in packed_weights.shape)
            N = packed_n * (4 if weight_2bit else 2)
            if source_k != K:
                raise ValueError(
                    f"transposed packed expert K mismatch: input K={K}, "
                    f"packed shape={tuple(packed_weights.shape)}"
                )
        else:
            E, packed_k, N = (int(v) for v in packed_weights.shape)
            packing = 4 if weight_2bit else 2
            if packed_k * packing != K:
                raise ValueError(
                    f"packed expert K mismatch: input K={K}, "
                    f"packed shape={tuple(packed_weights.shape)}"
                )
    else:
        if t_i8_stack is None:
            raise ValueError("int8 ternary weights are required when no FP4 cache is supplied")
        if t_i8_stack.stride(-1) != 1:
            t_i8_stack = t_i8_stack.contiguous()
        E, N, _ = t_i8_stack.shape
    if weight_fp4:
        if K % 32:
            raise ValueError(
                f"FP4 grouped GEMM reduction width must be divisible by 32, got K={K}"
            )
        if N % 2:
            raise ValueError(
                f"FP4 grouped GEMM output width must be even, got N={N}"
            )
        if weight_2bit and packed_weights_transposed and N % 4:
            raise ValueError(
                f"transposed 2-bit grouped GEMM output width must be divisible "
                f"by four, got N={N}"
            )
        if packed_weights is None:
            assert t_i8_stack is not None
            packed_weights = (
                pack_ternary_2bit_kmajor(t_i8_stack)
                if weight_2bit
                else pack_ternary_e2m1(t_i8_stack).transpose(1, 2).contiguous()
            )
        divisor = 4 if weight_2bit else 2
        expected = (
            (E, N // divisor, K)
            if packed_weights_transposed
            else (E, K // divisor, N)
        )
        if packed_weights.shape != expected or packed_weights.dtype != torch.uint8:
            raise ValueError(
                f"packed expert weights must be uint8 {expected}, got "
                f"{packed_weights.dtype} {tuple(packed_weights.shape)}"
            )
        weights = packed_weights
    else:
        weights = t_i8_stack
    if input_relu2 and input_relu2_grad_gate is not None:
        raise ValueError(
            "input_relu2 and input_relu2_grad_gate are mutually exclusive"
        )
    if input_relu2_grad_gate is not None:
        input_relu2_grad_gate = input_relu2_grad_gate.contiguous()
        if input_relu2_grad_gate.shape != x_sorted.shape:
            raise ValueError(
                "input_relu2_grad_gate must match the grouped GEMM input"
            )
        if xq is not None or xs is not None:
            raise ValueError(
                "prequantized activations cannot be combined with an input "
                "ReLU2 derivative"
            )
    if input_relu2 and (xq is not None or xs is not None):
        raise ValueError(
            "prequantized activations cannot be combined with input ReLU2"
        )
    if _activation_row_end is None:
        _activation_row_end = total_rows
    if not (
        0 <= _activation_row_start < _activation_row_end <= total_rows
    ):
        raise ValueError("activation row window is outside the grouped output")
    quant_input = x_sorted
    if (input_relu2 or input_relu2_grad_gate is not None) and (
        activation_fp4 or activation_mxfp8
    ):
        if input_relu2:
            quant_input = torch.relu(x_sorted).square().to(x_sorted.dtype)
        else:
            assert input_relu2_grad_gate is not None
            quant_input = (
                x_sorted.float()
                * (2.0 * torch.relu(input_relu2_grad_gate.float()))
            ).to(x_sorted.dtype)
        input_relu2 = False
        input_relu2_grad_gate = None
    stream_workspace_mb = int(
        os.environ.get("MESH_GROUPED_ACTIVATION_STREAM_MB", "0") or 0
    )
    stream_workspace_bytes = stream_workspace_mb * 1024 * 1024
    if (
        xq is None
        and xs is None
        and stream_workspace_bytes > 0
        and activation_format == "fp8"
        and _activation_row_start == 0
        and _activation_row_end == total_rows
        and total_rows * K > stream_workspace_bytes
    ):
        if output is None or scatter_out is not None or relu2 or relu2_grad is not None:
            raise ValueError(
                "streamed grouped activation quantization currently requires "
                "a provided ordinary output without output activation fusion"
            )
        chunk_rows = max(
            grouped_tile_config()[0],
            stream_workspace_bytes // K,
        )
        chunk_rows -= chunk_rows % grouped_tile_config()[0]
        quant_workspace = torch.empty(
            (chunk_rows, K),
            device=x_sorted.device,
            dtype=torch.uint8,
        )
        scale_workspace = torch.empty(
            (chunk_rows,),
            device=x_sorted.device,
            dtype=torch.float32,
        )
        for row_start in range(0, total_rows, chunk_rows):
            row_end = min(total_rows, row_start + chunk_rows)
            rows = row_end - row_start
            chunk_out = quant_workspace[:rows]
            chunk_scales = scale_workspace[:rows]
            if source_row_ids is None:
                gate_chunk = (
                    input_relu2_grad_gate[row_start:row_end]
                    if input_relu2_grad_gate is not None
                    else None
                )
                chunk_xq, chunk_xs = quantize_rows_e4m3(
                    x_sorted[row_start:row_end],
                    relu2=input_relu2,
                    relu2_grad_gate=gate_chunk,
                    out=chunk_out,
                    scales=chunk_scales,
                )
            else:
                chunk_xq, chunk_xs = quantize_rows_e4m3_indexed(
                    x_sorted,
                    source_row_ids[row_start:row_end],
                    relu2=input_relu2,
                    relu2_grad_gate=input_relu2_grad_gate,
                    out=chunk_out,
                    scales=chunk_scales,
                )
            grouped_ternary_gemm(
                x_sorted,
                t_i8_stack,
                alphas,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                acc16=acc16,
                xq=chunk_xq,
                xs=chunk_xs,
                input_relu2=False,
                zero_fill=False,
                source_row_ids=source_row_ids,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_weights,
                packed_weights_transposed=packed_weights_transposed,
                output=output,
                lora_live_coordinates=lora_live_coordinates,
                lora_anchor_coordinates=lora_anchor_coordinates,
                lora_second_live=lora_second_live,
                lora_second_anchor=lora_second_anchor,
                lora_scale=lora_scale,
                lora_transposed=lora_transposed,
                _activation_row_start=row_start,
                _activation_row_end=row_end,
            )
        return output
    if xq is None or xs is None:
        if activation_fp4:
            xq, xs = quantize_rows_mxfp4(quant_input, source_row_ids)
        elif activation_mxfp8:
            xq, xs = quantize_rows_mxfp8(quant_input, source_row_ids)
        elif source_row_ids is None:
            xq, xs = quantize_rows_e4m3(
                x_sorted,
                relu2=input_relu2,
                relu2_grad_gate=input_relu2_grad_gate,
            )
        else:
            xq, xs = quantize_rows_e4m3_indexed(
                x_sorted,
                source_row_ids,
                relu2=input_relu2,
                relu2_grad_gate=input_relu2_grad_gate,
            )
    if t_i8_stack is not None and t_i8_stack.dtype != torch.int8:
        raise TypeError(f"grouped ternary weights must be int8, got {t_i8_stack.dtype}")
    lora_values = (
        lora_live_coordinates,
        lora_anchor_coordinates,
        lora_second_live,
        lora_second_anchor,
    )
    lora_epilogue = all(value is not None for value in lora_values)
    if lora_epilogue != any(value is not None for value in lora_values):
        raise ValueError("the fused LoRA epilogue requires all four tensors")
    lora_rank = 1
    lora_br = 16
    lora_anchor_stride = 1
    if lora_epilogue:
        assert lora_live_coordinates is not None
        assert lora_anchor_coordinates is not None
        assert lora_second_live is not None
        assert lora_second_anchor is not None
        if relu2 or relu2_grad is not None or scatter_out is not None:
            raise ValueError(
                "the fused LoRA epilogue currently requires an ordinary "
                "grouped output"
            )
        if (
            lora_live_coordinates.ndim != 2
            or lora_live_coordinates.shape[0] != total_rows
            or lora_live_coordinates.dtype != torch.bfloat16
        ):
            raise ValueError(
                "live LoRA coordinates must be BF16 [total_rows, rank]"
            )
        lora_rank = int(lora_live_coordinates.shape[1])
        lora_br = max(16, triton.next_power_of_2(lora_rank))
        if lora_rank < 1 or lora_br > 128:
            raise ValueError("the fused LoRA epilogue supports ranks 1 through 128")
        expected_second = (
            (E, lora_rank, N) if lora_transposed else (E, N, lora_rank)
        )
        if (
            lora_second_live.shape != expected_second
            or lora_second_anchor.shape != expected_second
            or lora_second_live.dtype != torch.bfloat16
            or lora_second_anchor.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"LoRA second factors must be BF16 {expected_second}"
            )
        if (
            lora_anchor_coordinates.ndim != 2
            or lora_anchor_coordinates.shape[0] != total_rows
            or lora_anchor_coordinates.shape[1] < lora_rank
            or lora_anchor_coordinates.dtype != torch.bfloat16
        ):
            raise ValueError(
                "anchor LoRA storage must be BF16 [total_rows, >= rank]"
            )
        if not lora_anchor_coordinates.is_contiguous():
            raise ValueError("anchor LoRA storage must be contiguous")
        lora_anchor_stride = int(lora_anchor_coordinates.stride(0))
        lora_live_coordinates = lora_live_coordinates.contiguous()
        lora_second_live = lora_second_live.contiguous()
        lora_second_anchor = lora_second_anchor.contiguous()
    scatter = scatter_out is not None
    if scatter:
        if scatter_tids is None:
            raise ValueError("scatter_out requires scatter_tids")
        if scatter_out.ndim != 2 or scatter_out.shape[1] != N:
            raise ValueError("scatter_out must have shape [n_tokens, N]")
        scatter_weighted = scatter_weights is not None
        if scatter_tids.shape != (total_rows,) or (
            scatter_weighted and scatter_weights.shape != (total_rows,)
        ):
            raise ValueError("scatter metadata must have one entry per compact row")
        if scatter_out.dtype != torch.bfloat16:
            raise TypeError("fused grouped scatter currently requires BF16 output")
        y = (
            torch.empty((total_rows, N), device=x_sorted.device, dtype=torch.bfloat16)
            if return_unscattered
            else scatter_out
        )
        scatter_tids = scatter_tids.contiguous()
        scatter_weights = (
            scatter_weights.contiguous() if scatter_weighted else alphas
        )
    else:
        scatter_weighted = False
        if output is not None:
            if (
                output.shape != (total_rows, N)
                or output.dtype != torch.bfloat16
                or output.device != x_sorted.device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "grouped GEMM output must be contiguous BF16 "
                    "[total_rows, N] on the input device"
                )
            y = output
        else:
            make_output = torch.zeros if zero_fill else torch.empty
            y = make_output(
                (total_rows, N),
                device=x_sorted.device,
                dtype=torch.bfloat16,
            )
        scatter_out = y
        # Compile-time SCATTER=False means these pointers are never read.
        # Reuse existing tensors rather than introducing allocator traffic on
        # every ordinary grouped GEMM.
        scatter_tids = tile_row0
        scatter_weights = alphas
    activation_out = torch.empty_like(y) if relu2 else y
    if relu2_grad is not None:
        if relu2:
            raise ValueError("relu2 and relu2_grad are mutually exclusive")
        if relu2_grad.shape != y.shape:
            raise ValueError("relu2_grad must match the grouped GEMM output shape")
        activation_gate = relu2_grad.contiguous()
    else:
        activation_gate = y
    if total_tiles == 0:
        return (y, activation_out) if relu2 else y
    if direct_map is None:
        direct_active = tile_expert
        direct_offsets = tile_row0
        direct_counts = tile_rows
        direct_tile_ends = tile_rows
        n_active = 1
        search_steps = 0
        direct = False
    else:
        direct_active, direct_offsets, direct_counts, direct_tile_ends = direct_map
        n_active = int(direct_active.numel())
        # Lower-bound search over [0, N_ACTIVE) needs one extra iteration at
        # exact powers of two (e.g. 8 active experts needs 4, not 3).
        search_steps = max(1, n_active.bit_length())
        direct = True
    bm, bn, bk, warps, stages = grouped_tile_config()
    if packed_weights_transposed:
        bn = int(os.environ.get("MESH_GROUPED_TRANSPOSE_BN", "128"))
        bk = int(os.environ.get("MESH_GROUPED_TRANSPOSE_BK", "128"))
        warps = int(os.environ.get("MESH_GROUPED_TRANSPOSE_WARPS", "4"))
        stages = int(os.environ.get("MESH_GROUPED_TRANSPOSE_STAGES", "3"))
        if bn % 2 or bk % 32:
            raise ValueError("transpose FP4 tiles require even BN and BK divisible by 32")
    def launch(grid, *, n_tile_offset: int) -> None:
        _grouped_ternary_gemm_fp8_kernel[grid](
            xq,
            xs,
            weights,
            alphas.float(),
            lora_live_coordinates if lora_epilogue else y,
            lora_anchor_coordinates if lora_epilogue else y,
            lora_second_live if lora_epilogue else y,
            lora_second_anchor if lora_epilogue else y,
            y,
            activation_out,
            activation_gate,
            scatter_out,
            scatter_tids,
            scatter_weights,
            tile_expert,
            tile_row0,
            tile_rows,
            direct_active,
            direct_offsets,
            direct_counts,
            direct_tile_ends,
            W_STRIDE_E=weights.stride(0),
            ROW_SCALES=alphas.ndim == 2,
            W_STRIDE_N=weights.stride(1),
            W_STRIDE_K=weights.stride(2),
            N=N,
            K=K,
            BM=bm,
            BN=bn,
            BK=bk,
            ACC16=acc16,
            N_TILE_OFFSET=n_tile_offset,
            LORA_EPILOGUE=lora_epilogue,
            LORA_TRANSPOSED=lora_transposed,
            LORA_R=lora_rank,
            LORA_BR=lora_br,
            LORA_ANCHOR_STRIDE=lora_anchor_stride,
            LORA_SCALE=float(lora_scale),
            RELU2=relu2,
            RELU2_GRAD=relu2_grad is not None,
            SCATTER=scatter,
            SCATTER_WEIGHTED=scatter_weighted,
            STORE_Y=scatter and return_unscattered,
            DIRECT_MAP=direct,
            N_ACTIVE=n_active,
            SEARCH_STEPS=search_steps,
            WEIGHT_FP4=weight_fp4,
            WEIGHT_2BIT=weight_2bit,
            WEIGHT_TRANSPOSED=packed_weights_transposed,
            ACT_FP4=activation_fp4,
            ACT_MXFP8=activation_mxfp8,
            ACTIVATION_ROW_START=_activation_row_start,
            ACTIVATION_ROW_END=_activation_row_end,
            num_warps=warps,
            num_stages=stages,
        )

    n_tiles = triton.cdiv(N, bn)
    anchor_aliases_output = (
        lora_epilogue
        and lora_anchor_coordinates is not None
        and lora_anchor_coordinates.data_ptr() == y.data_ptr()
    )
    if anchor_aliases_output:
        # Anchor coordinates live in the first rank columns of ``y``. Process
        # every other output tile first, then overwrite tile zero only after
        # all consumers have read the temporary coordinates.
        if n_tiles > 1:
            launch((total_tiles, n_tiles - 1), n_tile_offset=1)
        launch((total_tiles, 1), n_tile_offset=0)
    else:
        launch((total_tiles, n_tiles), n_tile_offset=0)
    return (y, activation_out) if relu2 else y


def grouped_wgrad(
    left: torch.Tensor,
    right: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    right_row_ids: Optional[torch.Tensor] = None,
    right_relu2: bool = False,
    left_relu2_grad_gate: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Variable-length per-expert `left.T @ right` without padded 3-D copies."""
    if not (HAS_TRITON and left.is_cuda and right.is_cuda):
        raise RuntimeError("grouped_wgrad requires Triton CUDA")
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("grouped_wgrad expects 2-D row-major inputs")
    if right_row_ids is None and left.shape[0] != right.shape[0]:
        raise ValueError("grouped_wgrad row counts must match without indexed rows")
    if right_row_ids is not None and right_row_ids.numel() != left.shape[0]:
        raise ValueError("right_row_ids must have one entry per left row")
    left = left.contiguous()
    right = right.contiguous()
    if left_relu2_grad_gate is None:
        left_gate = left
        left_relu2_grad = False
    else:
        left_gate = left_relu2_grad_gate.contiguous()
        if left_gate.shape != left.shape:
            raise ValueError("left_relu2_grad_gate must match left")
        left_relu2_grad = True
    if right_row_ids is None:
        right_row_ids = offsets
        right_indexed = False
    else:
        right_row_ids = right_row_ids.contiguous()
        right_indexed = True
    # The tile GEMM multiplies ``left`` and ``right`` as loaded, except that
    # the relu^2 gate/source epilogues cast their operand to BF16. Refuse a
    # mixed pair up front: Triton would otherwise fail inside the kernel
    # compile ("Both operands must be same dtype"), far from the caller.
    effective_left = torch.bfloat16 if left_relu2_grad else left.dtype
    effective_right = torch.bfloat16 if right_relu2 else right.dtype
    if effective_left != effective_right:
        raise ValueError(
            "grouped_wgrad operands must share a dtype: "
            f"left {left.dtype} (relu2 grad gate={left_relu2_grad}) vs "
            f"right {right.dtype} (relu2 source={right_relu2}); the production "
            "lane passes bf16 activations and covectors"
        )
    e = int(offsets.numel())
    r = int(left.shape[1])
    c = int(right.shape[1])
    accumulate = out is not None
    cutlass_full_bank = (
        os.environ.get("MESH_WGRAD_CUTLASS", "0") == "1"
        and not right_indexed
        and not right_relu2
        and not left_relu2_grad
        and not accumulate
        and left.dtype == torch.bfloat16
        and right.dtype == torch.bfloat16
        and r >= 384
        and c >= 384
    )
    if cutlass_full_bank:
        from mesh.model.cutlass_grouped_expert import grouped_bf16_wgrad

        return grouped_bf16_wgrad(
            left,
            right,
            offsets,
            counts,
            max_rows_per_group=int(left.shape[0]),
        )
    if accumulate:
        if expert_ids is None or expert_ids.shape != (e,):
            raise ValueError("accumulating grouped wgrad requires one output expert id per group")
        if out.ndim != 3 or out.shape[1:] != (r, c):
            raise ValueError("grouped wgrad accumulation output has incompatible shape")
        if out.device != left.device:
            raise ValueError("grouped wgrad accumulation output must be on the input device")
        expert_ids = expert_ids.contiguous()
    else:
        out = torch.empty(e, r, c, dtype=torch.bfloat16, device=left.device)
        expert_ids = offsets
    # The production up-projection wgrad gathers input rows through
    # ``right_row_ids`` while the down-projection wgrad reads contiguous
    # expert-sorted rows. SM120 tuning shows that the indexed and contiguous
    # forms prefer different reduction tiles, so keep independently
    # auditable launch controls instead of compromising on one geometry.
    config_kind = "INDEXED" if right_indexed else "DENSE"

    def _config(name: str, default: int) -> int:
        value = os.environ.get(f"MESH_WGRAD_{config_kind}_{name}")
        if value is None:
            value = os.environ.get(f"MESH_WGRAD_{name}")
        return int(value) if value is not None else default

    # Adapter wgrads have one rank-sized dimension. The old 64x256 default
    # therefore spent most accumulator lanes on masks for rank-16 LTE heads.
    # Owner shards and large full-bank matrices also have independently
    # measured geometries, so do not force one compromise tile across them.
    owner_shard_full = e <= 32 and r > 32 and c > 32
    full_bank_large = (
        not owner_shard_full and r >= 384 and c >= 384
    )
    if owner_shard_full and right_indexed:
        # Owner-CV computes dense W1 gradients for only the local expert
        # shard. At C=8 this is 20 groups for the 5B qualification shape;
        # the narrower N tile raises SM120 occupancy by roughly 28% versus
        # the general 64x256 grouped-wgrad geometry.
        default_br, default_bc = 128, 64
    elif owner_shard_full:
        default_br, default_bc = 64, 128
    elif r <= 32 and c > 32:
        default_br, default_bc = 16, 256
    elif c <= 32 and r > 32:
        default_br, default_bc = 64, 16
    elif full_bank_large:
        # At the 5B rate-card geometry (160 groups and 384x1152 matrices),
        # square output tiles raise exact BF16 wgrad throughput by 9% on the
        # contiguous W2 path and 13% on indexed W1. Keep smaller proxy
        # matrices on their established geometry.
        default_br, default_bc = 128, 128
    else:
        default_br, default_bc = 64, 256
    br = _config("BR", default_br)
    bc = _config("BC", default_bc)
    if full_bank_large:
        default_bt = 64 if right_indexed else 16
    else:
        default_bt = 32 if right_indexed or owner_shard_full else 64
    bt = _config("BT", default_bt)
    warps = _config("WARPS", 4)
    stages = _config("STAGES", 3 if owner_shard_full else 2)
    grid = (e, triton.cdiv(r, br), triton.cdiv(c, bc))
    _grouped_wgrad_kernel[grid](
        left,
        left_gate,
        right,
        offsets,
        counts,
        out,
        expert_ids,
        right_row_ids,
        R=r,
        C=c,
        BR=br,
        BC=bc,
        BT=bt,
        RIGHT_INDEXED=right_indexed,
        RIGHT_RELU2=right_relu2,
        LEFT_RELU2_GRAD=left_relu2_grad,
        ACCUMULATE=accumulate,
        # Only the owner-full gradient banks pass ``out``; every other caller
        # keeps the exact BF16 contract because its output is BF16.
        FP32_ACC=bool(accumulate and out.dtype == torch.float32),
        num_warps=warps,
        num_stages=stages,
    )
    return out


def grouped_scatter(
    values: torch.Tensor,
    scatter_out: torch.Tensor,
    scatter_tids: torch.Tensor,
    direct_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    total_tiles: int,
    *,
    scatter_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Route grouped rows with the same BF16 atomic contract as the fused GEMM."""
    if not (HAS_TRITON and values.is_cuda):
        raise RuntimeError("grouped_scatter requires Triton CUDA")
    if values.ndim != 2 or scatter_out.ndim != 2:
        raise ValueError("grouped_scatter expects two-dimensional values/output")
    if values.shape[1] != scatter_out.shape[1]:
        raise ValueError("grouped_scatter feature dimensions must match")
    if scatter_tids.shape != (values.shape[0],):
        raise ValueError("grouped_scatter needs one token id per grouped row")
    active, offsets, counts, tile_ends = direct_map
    n_active = int(active.numel())
    if n_active == 0 or total_tiles == 0:
        return scatter_out
    values = values.contiguous()
    scatter_tids = scatter_tids.contiguous()
    weighted = scatter_weights is not None
    if scatter_weights is None:
        scatter_weights = offsets
    else:
        if scatter_weights.shape != (values.shape[0],):
            raise ValueError("grouped_scatter needs one weight per grouped row")
        scatter_weights = scatter_weights.contiguous()
    bm, bn, _bk, warps, stages = grouped_tile_config()
    _grouped_scatter_kernel[(total_tiles, triton.cdiv(values.shape[1], bn))](
        values,
        scatter_out,
        scatter_tids,
        scatter_weights,
        offsets,
        counts,
        tile_ends,
        N=values.shape[1],
        BM=bm,
        BN=bn,
        N_ACTIVE=n_active,
        SEARCH_STEPS=max(1, n_active.bit_length()),
        WEIGHTED=weighted,
        num_warps=warps,
        num_stages=stages,
    )
    return scatter_out


def deterministic_route_reduce(
    values: torch.Tensor,
    token_ids: torch.Tensor,
    sort_order: torch.Tensor,
    n_tokens: int,
    *,
    weights: Optional[torch.Tensor] = None,
    max_assignments: int = 64,
    accumulate_fp32: bool = False,
) -> torch.Tensor:
    """Reduce expert-sorted rows in deterministic original assignment order."""
    if not (HAS_TRITON and values.is_cuda):
        raise RuntimeError("deterministic_route_reduce requires Triton CUDA")
    if values.ndim != 2:
        raise ValueError("deterministic_route_reduce expects two-dimensional values")
    if token_ids.shape != sort_order.shape or token_ids.numel() != values.shape[0]:
        raise ValueError("route metadata must match the sorted assignment rows")
    if max_assignments <= 0:
        raise ValueError("max_assignments must be positive")
    values = values.contiguous()
    token_ids = token_ids.to(device=values.device, dtype=torch.long).contiguous()
    sort_order = sort_order.to(device=values.device, dtype=torch.long).contiguous()
    counts = torch.bincount(token_ids, minlength=n_tokens)
    offsets = torch.cumsum(counts, 0) - counts
    if os.environ.get("MESH_OFFLOAD_ROUTE_REDUCE_CHECK", "0") == "1":
        observed = int(counts.max().item()) if counts.numel() else 0
        if observed > max_assignments:
            raise RuntimeError(
                f"route count {observed} exceeds deterministic cap {max_assignments}"
            )
    inverse_sort = torch.empty_like(sort_order)
    inverse_sort.scatter_(
        0,
        sort_order,
        torch.arange(sort_order.numel(), device=values.device, dtype=torch.long),
    )
    output = torch.empty(
        n_tokens, values.shape[1], dtype=values.dtype, device=values.device
    )
    weighted = weights is not None
    if weights is None:
        weights = offsets
    else:
        if weights.shape != token_ids.shape:
            raise ValueError("route weights must match assignment metadata")
        weights = weights.contiguous()
    block_n = 128
    _deterministic_route_reduce_kernel[
        (n_tokens, triton.cdiv(values.shape[1], block_n))
    ](
        values,
        output,
        inverse_sort,
        offsets,
        counts,
        weights,
        N=values.shape[1],
        BLOCK_N=block_n,
        MAX_ASSIGNMENTS=max_assignments,
        WEIGHTED=weighted,
        ACCUMULATE_FP32=accumulate_fp32,
        num_warps=4,
    )
    return output


def deterministic_topk_route_reduce(
    values: torch.Tensor,
    sort_order: torch.Tensor,
    n_tokens: int,
    top_k: int,
    *,
    weights: Optional[torch.Tensor] = None,
    accumulate_fp32: bool = True,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reduce expert-sorted rows in fixed original top-k order.

    Unlike :func:`deterministic_route_reduce`, the MoE hot path already knows
    that every token has exactly ``top_k`` assignments. Specializing that
    invariant removes per-layer bincount/cumsum work and token-id storage.
    """
    if not (HAS_TRITON and values.is_cuda):
        raise RuntimeError("deterministic top-k route reduce requires Triton CUDA")
    if values.ndim != 2:
        raise ValueError("deterministic top-k route reduce expects rank-2 values")
    n_tokens = int(n_tokens)
    top_k = int(top_k)
    if n_tokens <= 0 or top_k <= 0 or top_k > 64:
        raise ValueError("fixed top-k route reduce requires 0 < top_k <= 64")
    n_assign, features = (int(v) for v in values.shape)
    if n_assign != n_tokens * top_k:
        raise ValueError("assignment rows do not match n_tokens * top_k")
    if sort_order.shape != (n_assign,):
        raise ValueError("sort order must contain one row per assignment")

    values = values.contiguous()
    sort_order = sort_order.to(
        device=values.device,
        dtype=torch.long,
    ).contiguous()
    inverse_sort = torch.empty_like(sort_order)
    inverse_sort.scatter_(
        0,
        sort_order,
        torch.arange(n_assign, device=values.device, dtype=torch.long),
    )
    weighted = weights is not None
    if weights is None:
        weights = inverse_sort
    else:
        if weights.shape != (n_assign,):
            raise ValueError("route weights must be flat original-order assignments")
        weights = weights.contiguous()
    if output is None:
        output = torch.empty(
            n_tokens,
            features,
            dtype=values.dtype,
            device=values.device,
        )
    elif (
        output.shape != (n_tokens, features)
        or output.dtype != values.dtype
        or output.device != values.device
        or not output.is_contiguous()
    ):
        raise ValueError("route output must be contiguous and match token rows")

    block_n = 128
    _deterministic_topk_route_reduce_kernel[
        (n_tokens, triton.cdiv(features, block_n))
    ](
        values,
        output,
        inverse_sort,
        weights,
        N=features,
        BLOCK_N=block_n,
        TOP_K=top_k,
        WEIGHTED=weighted,
        ACCUMULATE_FP32=bool(accumulate_fp32),
        num_warps=4,
    )
    return output


class TernaryNativeLinearFn(torch.autograd.Function):
    """STE ternary linear with a native fp8/fp4 forward.

    Forward: y = quant(x) @ (alpha T)^T on native tensor cores.
    Backward (unchanged STE semantics): dx = g @ (alpha T), dW_shadow = g^T x
    in bf16 — shadow-weight training is bit-compatible with TernaryLinear.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, shadow_weight: torch.Tensor, fmt: str, acc16: bool):
        alpha_mean = shadow_weight.abs().mean().clamp_min(1e-5)
        t = torch.round(shadow_weight.float() / alpha_mean).clamp_(-1, 1).to(torch.int8)
        if fmt == "nvfp4":
            y = ternary_gemm_nvfp4_fast(x, t, alpha_mean.float())
        elif fmt == "fp8_cublas":
            y = ternary_gemm_cublas(x, t, alpha_mean.float(), fmt=fmt)
        else:
            y = ternary_gemm(x, t, alpha_mean.float(), fmt=fmt, acc16=acc16)
        ctx.save_for_backward(x, t, alpha_mean)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, t, alpha = ctx.saved_tensors
        w_q = t.to(grad_out.dtype) * alpha.to(grad_out.dtype)
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        x2d = x.reshape(-1, x.shape[-1])
        grad_x = (g2d @ w_q).reshape_as(x)
        grad_w = g2d.t() @ x2d.to(g2d.dtype)
        return grad_x, grad_w, None, None


def ternary_linear_forward(
    x: torch.Tensor, shadow_weight: torch.Tensor, fmt: str = "fp8", acc16: bool = True
) -> torch.Tensor:
    return TernaryNativeLinearFn.apply(x, shadow_weight, fmt, acc16)


def native_ternary_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (HAS_TRITON and x.is_cuda):
        return False
    K = weight.shape[-1]
    N = weight.shape[0]
    return K % 32 == 0 and N % 16 == 0


# ---------------------------------------------------------------------------
# cuBLASLt backends via torch._scaled_mm (measured fastest on SM120:
# fp8 ~1.9x bf16, nvfp4 ~3.1x bf16 at 8192^3, same-run comparison)
# ---------------------------------------------------------------------------


def quantize_rows_nvfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4 activation quantization: e2m1 data + per-16-block e4m3 scales.

    Returns (packed fp4 tensor [M, K/2] viewed as float4_e2m1fn_x2,
    scales [M, K/16] float8_e4m3fn).
    """
    fp4_dt = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dt is None:
        raise RuntimeError("this torch build has no float4_e2m1fn_x2")
    xf = x.reshape(-1, x.shape[-1]).float()
    M, K = xf.shape
    if K % 16 != 0:
        raise ValueError("nvfp4 requires K % 16 == 0")
    g = xf.unflatten(-1, (-1, 16))
    amax = g.abs().amax(dim=-1).clamp_min(1e-6)
    scale = (amax / 6.0).to(torch.float8_e4m3fn)
    sf = scale.float().clamp_min(1e-12)
    scaled = g / sf.unsqueeze(-1)
    levels = torch.tensor(_E2M1_LEVELS, device=x.device, dtype=torch.float32)
    mids = (levels[1:] + levels[:-1]) / 2.0
    mag = torch.bucketize(scaled.abs().clamp_max(6.0).contiguous(), mids)
    nib = ((scaled < 0).to(torch.uint8) << 3) | mag.to(torch.uint8)
    nib = nib.flatten(-2)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
    return packed.view(fp4_dt), scale


def ternary_gemm_cublas(
    x: torch.Tensor,
    t_i8: torch.Tensor,
    alpha: torch.Tensor,
    *,
    fmt: str = "fp8_cublas",
    packed: Optional[dict] = None,
) -> torch.Tensor:
    """y = x @ (alpha T)^T via cuBLASLt _scaled_mm (fp8 or nvfp4).

    Ternary weights are exact in both formats (unit scales); alpha is applied
    to the bf16 output.
    """
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2d.shape
    N = t_i8.shape[0]
    if M == 0:
        return torch.zeros(*orig_shape[:-1], N, device=x.device, dtype=torch.bfloat16)

    if fmt == "fp8_cublas":
        key = "wq_fp8_cm"
        if packed is None or key not in packed:
            wq = t_i8.to(torch.float8_e4m3fn)  # (N, K) row-major
            wq_cm = wq.t()  # (K, N) column-major view for _scaled_mm rhs
            if packed is not None:
                packed[key] = wq_cm
        else:
            wq_cm = packed[key]
        xq_u8, xs = quantize_rows_e4m3(x2d)
        xq = xq_u8.view(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            xq,
            wq_cm,
            scale_a=xs.unsqueeze(1),
            scale_b=torch.ones(1, N, device=x.device) * alpha.float(),
            out_dtype=torch.bfloat16,
        )
        return out.reshape(*orig_shape[:-1], N)
    if fmt == "nvfp4":
        key = "wq_nvfp4"
        if packed is None or key not in packed:
            fp4_dt = getattr(torch, "float4_e2m1fn_x2")
            wq = pack_ternary_e2m1(t_i8).view(fp4_dt)
            ws = torch.ones(N, K // 16, device=x.device).to(torch.float8_e4m3fn)
            if packed is not None:
                packed[key] = (wq, ws)
        else:
            wq, ws = packed[key]
        xq, xs = quantize_rows_nvfp4(x2d)
        out = torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
        return (out * alpha.to(out.dtype)).reshape(*orig_shape[:-1], N)
    raise ValueError(f"unknown fmt {fmt!r}")


def to_blocked_scales(scales: torch.Tensor) -> torch.Tensor:
    """Rearrange [M, G] block scales into cuBLASLt's 128x4 swizzled layout.

    Required by torch._scaled_mm for nvfp4/mx formats on Blackwell; the plain
    row-major layout silently computes wrong results.
    """
    rows, cols = scales.shape
    n_row_blocks = (rows + 127) // 128
    n_col_blocks = (cols + 3) // 4
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    padded = scales
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(padded_rows, padded_cols, device=scales.device, dtype=scales.dtype)
        padded[:rows, :cols] = scales
    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def ternary_gemm_nvfp4_swizzled(
    x: torch.Tensor,
    t_i8: torch.Tensor,
    alpha: torch.Tensor,
    packed: Optional[dict] = None,
) -> torch.Tensor:
    """y = x @ (alpha T)^T via cuBLASLt NVFP4 with proper swizzled scales."""
    fp4_dt = getattr(torch, "float4_e2m1fn_x2")
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2d.shape
    N = t_i8.shape[0]
    key = "wq_nvfp4_sw"
    if packed is None or key not in packed:
        wq = pack_ternary_e2m1(t_i8).view(fp4_dt)
        ws = to_blocked_scales(torch.ones(N, K // 16, device=x.device).to(torch.float8_e4m3fn))
        if packed is not None:
            packed[key] = (wq, ws)
    else:
        wq, ws = packed[key]
    xq, xs = quantize_rows_nvfp4(x2d)
    xs_b = to_blocked_scales(xs)
    out = torch._scaled_mm(xq, wq.t(), scale_a=xs_b, scale_b=ws, out_dtype=torch.bfloat16)
    return (out * alpha.to(out.dtype)).reshape(*orig_shape[:-1], N)


if HAS_TRITON:

    @triton.jit
    def _quant_rows_nvfp4_swizzled_kernel(x, out_packed, scales_sw, K, ncb, BK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        G: tl.constexpr = BK // 16
        og = tl.arange(0, G)
        oi = tl.arange(0, 16)
        offs = og[:, None] * 16 + oi[None, :]
        mask = offs < K
        v = tl.load(x + row * K + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-6)
        sc = (amax / 6.0).to(tl.float8e4nv)
        sf = tl.maximum(sc.to(tl.float32), 1e-12)
        s = v / sf[:, None]
        sa = tl.minimum(tl.abs(s), 6.0)
        code = (
            (sa > 0.25).to(tl.uint8)
            + (sa > 0.75).to(tl.uint8)
            + (sa > 1.25).to(tl.uint8)
            + (sa > 1.75).to(tl.uint8)
            + (sa > 2.5).to(tl.uint8)
            + (sa > 3.5).to(tl.uint8)
            + (sa > 5.0).to(tl.uint8)
        )
        nib = tl.where(s < 0, code | 8, code).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(nib, (G, 8, 2)))
        byte = lo | (hi << 4)
        o8 = tl.arange(0, 8)
        off_b = og[:, None] * 8 + o8[None, :]
        tl.store(out_packed + row * (K // 2) + off_b, byte, mask=off_b < (K // 2))
        # store e4m3 scale bytes directly at cuBLASLt's 128x4 swizzled offsets
        rb = row // 128
        r_in = row % 128
        a = r_in // 32
        b = r_in % 32
        cb = og // 4
        c = og % 4
        sw = (rb * ncb + cb) * 512 + b * 16 + a * 4 + c
        tl.store(scales_sw + sw, sc.to(tl.uint8, bitcast=True), mask=og * 16 < K)


def quantize_rows_nvfp4_fused(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel NVFP4 quantization emitting cuBLASLt-swizzled scales."""
    fp4_dt = getattr(torch, "float4_e2m1fn_x2")
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2d.shape
    G = K // 16
    ncb = (G + 3) // 4
    m_pad = ((M + 127) // 128) * 128
    packed = torch.empty(M, K // 2, device=x.device, dtype=torch.uint8)
    scales = torch.zeros(m_pad * ncb * 4, device=x.device, dtype=torch.uint8)
    BK = triton.next_power_of_2(K)
    _quant_rows_nvfp4_swizzled_kernel[(M,)](
        x2d, packed, scales, K, ncb, BK=BK, num_warps=8 if BK >= 2048 else 4
    )
    return packed.view(fp4_dt), scales.view(torch.float8_e4m3fn)


def ternary_gemm_nvfp4_fast(
    x: torch.Tensor,
    t_i8: torch.Tensor,
    alpha: torch.Tensor,
    packed: Optional[dict] = None,
) -> torch.Tensor:
    """NVFP4 ternary GEMM with the fused quantizer (peak path)."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    N = t_i8.shape[0]
    K = x2d.shape[1]
    fp4_dt = getattr(torch, "float4_e2m1fn_x2")
    key = "wq_nvfp4_sw"
    if packed is None or key not in packed:
        wq = pack_ternary_e2m1(t_i8).view(fp4_dt)
        ws = to_blocked_scales(torch.ones(N, K // 16, device=x.device).to(torch.float8_e4m3fn))
        if packed is not None:
            packed[key] = (wq, ws)
    else:
        wq, ws = packed[key]
    xq, xs = quantize_rows_nvfp4_fused(x2d)
    out = torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
    return (out * alpha.to(out.dtype)).reshape(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# Generic bf16 grouped GEMM (N-masked, used for surrogate LoRA factors) and
# the fused surrogate forward: exact-ternary base + low-rank LoRA delta on
# the same expert-sorted varlen layout.
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _grouped_gemm_bf16_kernel(
        x,  # bf16 [total_rows, K]
        input_relu2_grad_gate,  # optional bf16 [total_rows, K]
        w,  # bf16 [E, N, K]
        y,  # bf16 [total_rows, N]
        tile_expert,
        tile_row0,
        tile_rows,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        DIRECT_MAP: tl.constexpr,
        WEIGHT_TRANSPOSED: tl.constexpr,
        INPUT_RELU2: tl.constexpr,
        INPUT_RELU2_GRAD: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        if DIRECT_MAP:
            valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
            lo = 0
            hi = N_ACTIVE
            for _ in range(SEARCH_STEPS):
                mid = (lo + hi) // 2
                safe_mid = tl.minimum(mid, N_ACTIVE - 1)
                end = tl.load(direct_tile_ends + safe_mid)
                left = (mid < N_ACTIVE) & (pid_t < end)
                hi = tl.where(left, mid, hi)
                lo = tl.where(left, lo, mid + 1)
            active_idx = tl.minimum(lo, N_ACTIVE - 1)
            previous_end = tl.where(
                active_idx > 0,
                tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
                0,
            )
            tile_in_expert = pid_t - previous_end
            e = tl.load(direct_active_experts + active_idx)
            row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
            count = tl.load(direct_counts + active_idx)
            nrows = tl.where(
                valid_tile,
                tl.minimum(count - tile_in_expert * BM, BM),
                0,
            )
        else:
            e = tl.load(tile_expert + pid_t)
            row0 = tl.load(tile_row0 + pid_t)
            nrows = tl.load(tile_rows + pid_t)
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        w_base = w + e.to(tl.int64) * N * K
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a = tl.load(
                x + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if INPUT_RELU2:
                activated = tl.maximum(a.to(tl.float32), 0.0)
                a = (activated * activated).to(tl.bfloat16)
            if INPUT_RELU2_GRAD:
                gate = tl.load(
                    input_relu2_grad_gate
                    + om[:, None].to(tl.int64) * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            if WEIGHT_TRANSPOSED:
                b = tl.load(
                    w_base + ok[:, None].to(tl.int64) * N + on[None, :],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                b = tl.load(
                    w_base + on[None, :].to(tl.int64) * K + ok[:, None],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        tl.store(
            y + om[:, None].to(tl.int64) * N + on[None, :],
            acc.to(y.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _grouped_gemm_bf16_product_difference_fused_kernel(
        x,
        input_relu2_grad_gate,
        first_live,
        first_anchor,
        second_live,
        second_anchor,
        y,
        live_coordinates,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        INPUT_RELU2: tl.constexpr,
        INPUT_RELU2_GRAD: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        UPDATE_SCALE: tl.constexpr,
        ADD_SEED: tl.constexpr,
    ):
        """Apply the anchored rank-R product difference in one grouped launch."""
        pid_t = tl.program_id(0)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        rr = tl.arange(0, R)
        r_mask = rr < R
        first_live_base = first_live + e.to(tl.int64) * R * K
        first_anchor_base = first_anchor + e.to(tl.int64) * R * K
        live_acc = tl.zeros((BM, R), dtype=tl.float32)
        anchor_acc = tl.zeros((BM, R), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a = tl.load(
                x + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if INPUT_RELU2:
                activated = tl.maximum(a.to(tl.float32), 0.0)
                a = (activated * activated).to(tl.bfloat16)
            if INPUT_RELU2_GRAD:
                gate = tl.load(
                    input_relu2_grad_gate
                    + om[:, None].to(tl.int64) * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            if TRANSPOSED:
                live_first_tile = tl.load(
                    first_live_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_first_tile = tl.load(
                    first_anchor_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                live_first_tile = tl.load(
                    first_live_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_first_tile = tl.load(
                    first_anchor_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            live_acc = tl.dot(a, live_first_tile, live_acc, out_dtype=tl.float32)
            anchor_acc = tl.dot(
                a,
                anchor_first_tile,
                anchor_acc,
                out_dtype=tl.float32,
            )
        live_rounded = live_acc.to(tl.bfloat16)
        anchor_rounded = anchor_acc.to(tl.bfloat16)
        tl.store(
            live_coordinates
            + om[:, None].to(tl.int64) * R
            + rr[None, :],
            live_rounded,
            mask=m_mask[:, None] & r_mask[None, :],
        )

        second_live_base = second_live + e.to(tl.int64) * N * R
        second_anchor_base = second_anchor + e.to(tl.int64) * N * R
        for nn in range(0, N, BN):
            on = nn + tl.arange(0, BN)
            n_mask = on < N
            if TRANSPOSED:
                live_second_tile = tl.load(
                    second_live_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :],
                    mask=r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_second_tile = tl.load(
                    second_anchor_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :],
                    mask=r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                live_second_tile = tl.load(
                    second_live_base
                    + on[None, :].to(tl.int64) * R
                    + rr[:, None],
                    mask=n_mask[None, :] & r_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                anchor_second_tile = tl.load(
                    second_anchor_base
                    + on[None, :].to(tl.int64) * R
                    + rr[:, None],
                    mask=n_mask[None, :] & r_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            result = tl.dot(
                live_rounded,
                live_second_tile,
                out_dtype=tl.float32,
            )
            result -= tl.dot(
                anchor_rounded,
                anchor_second_tile,
                out_dtype=tl.float32,
            )
            result *= UPDATE_SCALE
            output_offsets = om[:, None].to(tl.int64) * N + on[None, :]
            output_mask = m_mask[:, None] & n_mask[None, :]
            if ADD_SEED:
                result += tl.load(
                    y + output_offsets,
                    mask=output_mask,
                    other=0.0,
                ).to(tl.float32)
            tl.store(
                y + output_offsets,
                result.to(y.dtype.element_ty),
                mask=output_mask,
            )

    @triton.jit
    def _grouped_gemm_bf16_product_difference_fused_pair_kernel(
        x,
        input_relu2_grad_gate,
        first_live,
        first_anchor,
        second_live,
        second_anchor,
        y,
        live_coordinates,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        INPUT_RELU2: tl.constexpr,
        INPUT_RELU2_GRAD: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        UPDATE_SCALE: tl.constexpr,
        ADD_SEED: tl.constexpr,
    ):
        """Apply the anchored residual as two rank-2R tensor-core products."""
        pid_t = tl.program_id(0)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        rp = tl.arange(0, 2 * R)
        rr = rp % R
        anchor_lane = rp >= R
        first_live_base = first_live + e.to(tl.int64) * R * K
        first_anchor_base = first_anchor + e.to(tl.int64) * R * K
        pair_acc = tl.zeros((BM, 2 * R), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a = tl.load(
                x + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if INPUT_RELU2:
                activated = tl.maximum(a.to(tl.float32), 0.0)
                a = (activated * activated).to(tl.bfloat16)
            if INPUT_RELU2_GRAD:
                gate = tl.load(
                    input_relu2_grad_gate
                    + om[:, None].to(tl.int64) * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            if TRANSPOSED:
                live_ptrs = (
                    first_live_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :]
                )
                anchor_ptrs = (
                    first_anchor_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :]
                )
            else:
                live_ptrs = (
                    first_live_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None]
                )
                anchor_ptrs = (
                    first_anchor_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None]
                )
            live_tile = tl.load(
                live_ptrs,
                mask=k_mask[:, None] & (~anchor_lane)[None, :],
                other=0.0,
            )
            anchor_tile = tl.load(
                anchor_ptrs,
                mask=k_mask[:, None] & anchor_lane[None, :],
                other=0.0,
            )
            pair_acc = tl.dot(
                a,
                (live_tile + anchor_tile).to(tl.bfloat16),
                pair_acc,
                out_dtype=tl.float32,
            )
        pair_rounded = pair_acc.to(tl.bfloat16)
        tl.store(
            live_coordinates
            + om[:, None].to(tl.int64) * R
            + rr[None, :],
            pair_rounded,
            mask=m_mask[:, None] & (~anchor_lane)[None, :],
        )

        second_live_base = second_live + e.to(tl.int64) * N * R
        second_anchor_base = second_anchor + e.to(tl.int64) * N * R
        for nn in range(0, N, BN):
            on = nn + tl.arange(0, BN)
            n_mask = on < N
            if TRANSPOSED:
                live_ptrs = (
                    second_live_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :]
                )
                anchor_ptrs = (
                    second_anchor_base
                    + rr[:, None].to(tl.int64) * N
                    + on[None, :]
                )
            else:
                live_ptrs = (
                    second_live_base
                    + on[None, :].to(tl.int64) * R
                    + rr[:, None]
                )
                anchor_ptrs = (
                    second_anchor_base
                    + on[None, :].to(tl.int64) * R
                    + rr[:, None]
                )
            live_tile = tl.load(
                live_ptrs,
                mask=(~anchor_lane)[:, None] & n_mask[None, :],
                other=0.0,
            )
            anchor_tile = tl.load(
                anchor_ptrs,
                mask=anchor_lane[:, None] & n_mask[None, :],
                other=0.0,
            )
            result = tl.dot(
                pair_rounded,
                (live_tile - anchor_tile).to(tl.bfloat16),
                out_dtype=tl.float32,
            )
            result *= UPDATE_SCALE
            output_offsets = om[:, None].to(tl.int64) * N + on[None, :]
            output_mask = m_mask[:, None] & n_mask[None, :]
            if ADD_SEED:
                result += tl.load(
                    y + output_offsets,
                    mask=output_mask,
                    other=0.0,
                ).to(tl.float32)
            tl.store(
                y + output_offsets,
                result.to(y.dtype.element_ty),
                mask=output_mask,
            )

    @triton.jit
    def _grouped_gemm_bf16_product_pair_coordinates_kernel(
        x,
        input_relu2_grad_gate,
        first_live,
        first_anchor,
        pair_coordinates,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        TOTAL_ROWS: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        INPUT_RELU2: tl.constexpr,
        INPUT_RELU2_GRAD: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        """Project live and anchor factors as one rank-2R grouped GEMM."""
        pid_t = tl.program_id(0)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        rp = tl.arange(0, 2 * R)
        rr = rp % R
        anchor_lane = rp >= R
        first_live_base = first_live + e.to(tl.int64) * R * K
        first_anchor_base = first_anchor + e.to(tl.int64) * R * K
        pair_acc = tl.zeros((BM, 2 * R), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a = tl.load(
                x + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if INPUT_RELU2:
                activated = tl.maximum(a.to(tl.float32), 0.0)
                a = (activated * activated).to(tl.bfloat16)
            if INPUT_RELU2_GRAD:
                gate = tl.load(
                    input_relu2_grad_gate
                    + om[:, None].to(tl.int64) * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            if TRANSPOSED:
                live_ptrs = (
                    first_live_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :]
                )
                anchor_ptrs = (
                    first_anchor_base
                    + ok[:, None].to(tl.int64) * R
                    + rr[None, :]
                )
            else:
                live_ptrs = (
                    first_live_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None]
                )
                anchor_ptrs = (
                    first_anchor_base
                    + rr[None, :].to(tl.int64) * K
                    + ok[:, None]
                )
            live_tile = tl.load(
                live_ptrs,
                mask=k_mask[:, None] & (~anchor_lane)[None, :],
                other=0.0,
            )
            anchor_tile = tl.load(
                anchor_ptrs,
                mask=k_mask[:, None] & anchor_lane[None, :],
                other=0.0,
            )
            pair_tile = (live_tile + anchor_tile).to(tl.bfloat16)
            pair_acc = tl.dot(a, pair_tile, pair_acc, out_dtype=tl.float32)
        pair_rounded = pair_acc.to(tl.bfloat16)
        pair_offsets = (
            anchor_lane[None, :].to(tl.int64) * TOTAL_ROWS * R
            + om[:, None].to(tl.int64) * R
            + rr[None, :]
        )
        tl.store(
            pair_coordinates + pair_offsets,
            pair_rounded,
            mask=m_mask[:, None],
        )

    @triton.jit
    def _grouped_gemm_bf16_product_pair_reduce_kernel(
        pair_coordinates,
        second_live,
        second_anchor,
        y,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        TOTAL_ROWS: tl.constexpr,
        N: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        UPDATE_SCALE: tl.constexpr,
        ADD_SEED: tl.constexpr,
    ):
        """Reduce a signed rank-2R pair into the anchored product difference."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        rp = tl.arange(0, 2 * R)
        rr = rp % R
        anchor_lane = rp >= R
        coordinates = tl.load(
            pair_coordinates
            + anchor_lane[None, :].to(tl.int64) * TOTAL_ROWS * R
            + om[:, None].to(tl.int64) * R
            + rr[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        second_live_base = second_live + e.to(tl.int64) * N * R
        second_anchor_base = second_anchor + e.to(tl.int64) * N * R
        if TRANSPOSED:
            live_ptrs = (
                second_live_base
                + rr[:, None].to(tl.int64) * N
                + on[None, :]
            )
            anchor_ptrs = (
                second_anchor_base
                + rr[:, None].to(tl.int64) * N
                + on[None, :]
            )
        else:
            live_ptrs = (
                second_live_base
                + on[None, :].to(tl.int64) * R
                + rr[:, None]
            )
            anchor_ptrs = (
                second_anchor_base
                + on[None, :].to(tl.int64) * R
                + rr[:, None]
            )
        live_tile = tl.load(
            live_ptrs,
            mask=(~anchor_lane)[:, None] & n_mask[None, :],
            other=0.0,
        )
        anchor_tile = tl.load(
            anchor_ptrs,
            mask=anchor_lane[:, None] & n_mask[None, :],
            other=0.0,
        )
        signed_second = (live_tile - anchor_tile).to(tl.bfloat16)
        result = tl.dot(
            coordinates,
            signed_second,
            out_dtype=tl.float32,
        )
        result *= UPDATE_SCALE
        output_offsets = om[:, None].to(tl.int64) * N + on[None, :]
        output_mask = m_mask[:, None] & n_mask[None, :]
        if ADD_SEED:
            result += tl.load(
                y + output_offsets,
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            y + output_offsets,
            result.to(y.dtype.element_ty),
            mask=output_mask,
        )

    @triton.jit
    def _grouped_gemm_bf16_pair_output_kernel(
        x,
        input_relu2_grad_gate,
        source_row_ids,
        w0,
        w1,
        y0,
        y1,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        WEIGHT_TRANSPOSED: tl.constexpr,
        INPUT_RELU2: tl.constexpr,
        INPUT_RELU2_GRAD: tl.constexpr,
        INPUT_INDEXED: tl.constexpr,
        Y1_STRIDE: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        """Compute two grouped projections while loading the input tile once."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        source_om = (
            tl.load(source_row_ids + om, mask=m_mask, other=0).to(tl.int64)
            if INPUT_INDEXED
            else om.to(tl.int64)
        )
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        w0_base = w0 + e.to(tl.int64) * N * K
        w1_base = w1 + e.to(tl.int64) * N * K
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a = tl.load(
                x + source_om[:, None] * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if INPUT_RELU2:
                activated = tl.maximum(a.to(tl.float32), 0.0)
                a = (activated * activated).to(tl.bfloat16)
            if INPUT_RELU2_GRAD:
                gate = tl.load(
                    input_relu2_grad_gate
                    + source_om[:, None] * K
                    + ok[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = (
                    a.to(tl.float32) * (2.0 * tl.maximum(gate, 0.0))
                ).to(tl.bfloat16)
            if WEIGHT_TRANSPOSED:
                b0 = tl.load(
                    w0_base + ok[:, None].to(tl.int64) * N + on[None, :],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                b1 = tl.load(
                    w1_base + ok[:, None].to(tl.int64) * N + on[None, :],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                b0 = tl.load(
                    w0_base + on[None, :].to(tl.int64) * K + ok[:, None],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                b1 = tl.load(
                    w1_base + on[None, :].to(tl.int64) * K + ok[:, None],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            acc0 = tl.dot(a, b0, acc0, out_dtype=tl.float32)
            acc1 = tl.dot(a, b1, acc1, out_dtype=tl.float32)
        output_offsets = om[:, None].to(tl.int64) * N + on[None, :]
        y1_offsets = om[:, None].to(tl.int64) * Y1_STRIDE + on[None, :]
        output_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(y0 + output_offsets, acc0.to(y0.dtype.element_ty), mask=output_mask)
        tl.store(y1 + y1_offsets, acc1.to(y1.dtype.element_ty), mask=output_mask)

    @triton.jit
    def _grouped_gemm_bf16_pair_reduce_kernel(
        x0,
        x1,
        w0,
        w1,
        y,
        direct_active_experts,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        WEIGHT_TRANSPOSED: tl.constexpr,
        N_ACTIVE: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        UPDATE_SCALE: tl.constexpr,
        ADD_SEED: tl.constexpr,
    ):
        """Compute scale * (x0 W0^T - x1 W1^T), optionally into y."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        valid_tile = pid_t < tl.load(direct_tile_ends + (N_ACTIVE - 1))
        lo = 0
        hi = N_ACTIVE
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            safe_mid = tl.minimum(mid, N_ACTIVE - 1)
            end = tl.load(direct_tile_ends + safe_mid)
            left = (mid < N_ACTIVE) & (pid_t < end)
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
        active_idx = tl.minimum(lo, N_ACTIVE - 1)
        previous_end = tl.where(
            active_idx > 0,
            tl.load(direct_tile_ends + tl.maximum(active_idx - 1, 0)),
            0,
        )
        tile_in_expert = pid_t - previous_end
        e = tl.load(direct_active_experts + active_idx)
        row0 = tl.load(direct_offsets + active_idx) + tile_in_expert * BM
        count = tl.load(direct_counts + active_idx)
        nrows = tl.where(
            valid_tile,
            tl.minimum(count - tile_in_expert * BM, BM),
            0,
        )
        om = row0 + tl.arange(0, BM)
        m_mask = tl.arange(0, BM) < nrows
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        w0_base = w0 + e.to(tl.int64) * N * K
        w1_base = w1 + e.to(tl.int64) * N * K
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            ok = kk + tl.arange(0, BK)
            k_mask = ok < K
            a0 = tl.load(
                x0 + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            a1 = tl.load(
                x1 + om[:, None].to(tl.int64) * K + ok[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            if WEIGHT_TRANSPOSED:
                b0 = tl.load(
                    w0_base + ok[:, None].to(tl.int64) * N + on[None, :],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                b1 = tl.load(
                    w1_base + ok[:, None].to(tl.int64) * N + on[None, :],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                b0 = tl.load(
                    w0_base + on[None, :].to(tl.int64) * K + ok[:, None],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                b1 = tl.load(
                    w1_base + on[None, :].to(tl.int64) * K + ok[:, None],
                    mask=n_mask[None, :] & k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            acc += tl.dot(a0, b0, out_dtype=tl.float32)
            acc -= tl.dot(a1, b1, out_dtype=tl.float32)
        output_offsets = om[:, None].to(tl.int64) * N + on[None, :]
        output_mask = m_mask[:, None] & n_mask[None, :]
        result = acc * UPDATE_SCALE
        if ADD_SEED:
            result += tl.load(
                y + output_offsets,
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(y + output_offsets, result.to(y.dtype.element_ty), mask=output_mask)


def grouped_bf16_gemm(
    x_sorted: torch.Tensor,
    w_stack: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    total_tiles: int,
    *,
    direct_map: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    weight_transposed: bool = False,
    input_relu2: bool = False,
    input_relu2_grad_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_rows, K = x_sorted.shape
    if weight_transposed:
        E, stored_k, N = w_stack.shape
    else:
        E, N, stored_k = w_stack.shape
    if stored_k != K:
        raise ValueError(
            f"grouped bf16 GEMM K mismatch: input={K}, weight={stored_k}"
        )
    if input_relu2 and input_relu2_grad_gate is not None:
        raise ValueError(
            "input_relu2 and input_relu2_grad_gate are mutually exclusive"
        )
    if input_relu2_grad_gate is None:
        derivative_gate = x_sorted
        input_relu2_grad = False
    else:
        derivative_gate = input_relu2_grad_gate.contiguous()
        if derivative_gate.shape != x_sorted.shape:
            raise ValueError(
                "input_relu2_grad_gate must match the grouped BF16 GEMM input"
            )
        input_relu2_grad = True
    y = torch.zeros((total_rows, N), device=x_sorted.device, dtype=torch.bfloat16)
    if total_tiles == 0:
        return y
    bn = 128 if N >= 128 else max(16, triton.next_power_of_2(N))
    bk = 128 if K >= 128 else max(16, triton.next_power_of_2(K))
    if direct_map is None:
        direct_active = tile_expert
        direct_offsets = tile_row0
        direct_counts = tile_rows
        direct_tile_ends = tile_rows
        n_active = 1
        search_steps = 0
        direct = False
    else:
        direct_active, direct_offsets, direct_counts, direct_tile_ends = direct_map
        n_active = int(direct_active.numel())
        search_steps = max(1, n_active.bit_length())
        direct = True
    bm = grouped_tile_config()[0]
    grid = (total_tiles, triton.cdiv(N, bn))
    _grouped_gemm_bf16_kernel[grid](
        x_sorted,
        derivative_gate,
        w_stack,
        y,
        tile_expert,
        tile_row0,
        tile_rows,
        direct_active,
        direct_offsets,
        direct_counts,
        direct_tile_ends,
        N=N,
        K=K,
        BM=bm,
        BN=bn,
        BK=bk,
        DIRECT_MAP=direct,
        WEIGHT_TRANSPOSED=weight_transposed,
        INPUT_RELU2=bool(input_relu2),
        INPUT_RELU2_GRAD=input_relu2_grad,
        N_ACTIVE=n_active,
        SEARCH_STEPS=search_steps,
        num_warps=8 if bn >= 128 else 4,
        num_stages=2,
    )
    return y


def grouped_bf16_pair_coordinates(
    x_sorted: torch.Tensor,
    live_first: torch.Tensor,
    anchor_first: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    total_tiles: int,
    *,
    direct_map: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    transposed: bool = False,
    anchor_storage: Optional[torch.Tensor] = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: Optional[torch.Tensor] = None,
    source_row_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute live and anchor coordinates while loading each input tile once.

    ``anchor_storage`` may be a wider output tensor. Only its first ``rank``
    columns are populated; this lets a following fused base+LoRA kernel reuse
    the mandatory output allocation as temporary coordinate storage.

    ``source_row_ids`` gathers the sorted rows inside the kernel, exactly as
    ``grouped_bf16_product_difference`` already does, so an indirect-input
    caller never has to materialize ``x_sorted[source_row_ids]``.
    """
    if live_first.shape != anchor_first.shape:
        raise ValueError("live and anchor first factors must have identical shapes")
    if input_relu2 and input_relu2_grad_gate is not None:
        raise ValueError(
            "input_relu2 and input_relu2_grad_gate are mutually exclusive"
        )
    if source_row_ids is not None:
        if source_row_ids.ndim != 1:
            raise ValueError("source_row_ids must be one-dimensional")
        source_row_ids = source_row_ids.to(
            device=x_sorted.device,
            dtype=torch.long,
        ).contiguous()
    total_rows, actual_input_features = x_sorted.shape
    if source_row_ids is not None:
        total_rows = int(source_row_ids.numel())
    if transposed:
        _, input_features, rank = live_first.shape
    else:
        _, rank, input_features = live_first.shape
    if actual_input_features != input_features or rank < 1:
        raise ValueError("LoRA coordinate dimensions are inconsistent")
    if anchor_storage is None:
        anchor_storage = torch.empty(
            total_rows,
            rank,
            dtype=torch.bfloat16,
            device=x_sorted.device,
        )
    if (
        anchor_storage.ndim != 2
        or anchor_storage.shape[0] != total_rows
        or anchor_storage.shape[1] < rank
        or anchor_storage.dtype != torch.bfloat16
        or anchor_storage.device != x_sorted.device
        or not anchor_storage.is_contiguous()
    ):
        raise ValueError(
            "anchor storage must be contiguous BF16 [total_rows, >= rank]"
        )
    live_coordinates = torch.empty(
        total_rows,
        rank,
        dtype=torch.bfloat16,
        device=x_sorted.device,
    )
    if total_tiles == 0:
        return live_coordinates
    if direct_map is None or not HAS_TRITON or not x_sorted.is_cuda:
        if source_row_ids is not None:
            x_sorted = x_sorted[source_row_ids].contiguous()
            if input_relu2_grad_gate is not None:
                input_relu2_grad_gate = input_relu2_grad_gate[
                    source_row_ids
                ].contiguous()
        live_coordinates.copy_(
            grouped_bf16_gemm(
                x_sorted,
                live_first,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=transposed,
                input_relu2=input_relu2,
                input_relu2_grad_gate=input_relu2_grad_gate,
            )
        )
        anchor_storage[:, :rank].copy_(
            grouped_bf16_gemm(
                x_sorted,
                anchor_first,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=transposed,
                input_relu2=input_relu2,
                input_relu2_grad_gate=input_relu2_grad_gate,
            )
        )
        return live_coordinates
    if input_relu2_grad_gate is not None:
        if input_relu2_grad_gate.shape != x_sorted.shape:
            raise ValueError(
                "input_relu2_grad_gate must match the LoRA coordinate input"
            )
        derivative_gate = input_relu2_grad_gate.contiguous()
    else:
        derivative_gate = x_sorted
    active, offsets, counts, tile_ends = direct_map
    n_active = int(active.numel())
    search_steps = max(1, n_active.bit_length())
    bm = grouped_tile_config()[0]
    bn = max(16, triton.next_power_of_2(rank))
    default_bk = (
        128
        if input_features >= 128
        else max(16, triton.next_power_of_2(input_features))
    )
    bk = int(os.environ.get("MESH_GROUPED_COORDINATE_BK", str(default_bk)))
    warps = int(os.environ.get("MESH_GROUPED_COORDINATE_WARPS", "4"))
    stages = int(os.environ.get("MESH_GROUPED_COORDINATE_STAGES", "2"))
    if bk < 16 or bk & (bk - 1):
        raise ValueError(
            "MESH_GROUPED_COORDINATE_BK must be a power of two >= 16"
        )
    if warps not in {1, 2, 4, 8}:
        raise ValueError(
            "MESH_GROUPED_COORDINATE_WARPS must be one of 1, 2, 4, or 8"
        )
    if stages < 1:
        raise ValueError("MESH_GROUPED_COORDINATE_STAGES must be positive")
    _grouped_gemm_bf16_pair_output_kernel[
        (total_tiles, triton.cdiv(rank, bn))
    ](
        x_sorted.contiguous(),
        derivative_gate,
        x_sorted if source_row_ids is None else source_row_ids,
        live_first.contiguous(),
        anchor_first.contiguous(),
        live_coordinates,
        anchor_storage,
        active,
        offsets,
        counts,
        tile_ends,
        N=rank,
        K=input_features,
        BM=bm,
        BN=bn,
        BK=bk,
        WEIGHT_TRANSPOSED=transposed,
        INPUT_RELU2=bool(input_relu2),
        INPUT_RELU2_GRAD=input_relu2_grad_gate is not None,
        INPUT_INDEXED=source_row_ids is not None,
        Y1_STRIDE=int(anchor_storage.stride(0)),
        N_ACTIVE=n_active,
        SEARCH_STEPS=search_steps,
        num_warps=warps,
        num_stages=stages,
    )
    return live_coordinates


def grouped_bf16_product_difference(
    x_sorted: torch.Tensor,
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    total_tiles: int,
    *,
    direct_map: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    transposed: bool = False,
    scale: float = 1.0,
    seed: Optional[torch.Tensor] = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: Optional[torch.Tensor] = None,
    source_row_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``scale * (B A - B0 A0)`` in two grouped launches.

    The first launch shares each input tile across the live and anchored
    coordinate projections. The second launch reduces both products directly,
    optionally accumulating into an exact packed-base result. The returned
    coordinate tensor is the live branch and is retained for exact LoRA wgrads.
    """
    if input_relu2 and input_relu2_grad_gate is not None:
        raise ValueError(
            "input_relu2 and input_relu2_grad_gate are mutually exclusive"
        )
    if input_relu2_grad_gate is not None:
        if input_relu2_grad_gate.shape != x_sorted.shape:
            raise ValueError(
                "input_relu2_grad_gate must match the LoRA product input"
            )
        input_relu2_grad_gate = input_relu2_grad_gate.contiguous()
    if source_row_ids is not None:
        if source_row_ids.ndim != 1:
            raise ValueError("source_row_ids must be one-dimensional")
        source_row_ids = source_row_ids.to(
            device=x_sorted.device,
            dtype=torch.long,
        ).contiguous()
    if direct_map is None or not HAS_TRITON or not x_sorted.is_cuda:
        if source_row_ids is not None:
            x_sorted = x_sorted[source_row_ids].contiguous()
            if input_relu2_grad_gate is not None:
                input_relu2_grad_gate = input_relu2_grad_gate[
                    source_row_ids
                ].contiguous()
            source_row_ids = None
        if input_relu2:
            x_sorted = torch.relu(x_sorted).square().to(x_sorted.dtype)
        elif input_relu2_grad_gate is not None:
            x_sorted = (
                x_sorted.float()
                * (2.0 * torch.relu(input_relu2_grad_gate.float()))
            ).to(x_sorted.dtype)
        if transposed:
            live_coordinates = grouped_bf16_gemm(
                x_sorted,
                factor_b,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=True,
            )
            anchor_coordinates = grouped_bf16_gemm(
                x_sorted,
                anchor_b,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=True,
            )
            live = grouped_bf16_gemm(
                live_coordinates,
                factor_a,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=True,
            )
            anchor = grouped_bf16_gemm(
                anchor_coordinates,
                anchor_a,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
                weight_transposed=True,
            )
        else:
            live_coordinates = grouped_bf16_gemm(
                x_sorted,
                factor_a,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
            )
            anchor_coordinates = grouped_bf16_gemm(
                x_sorted,
                anchor_a,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
            )
            live = grouped_bf16_gemm(
                live_coordinates,
                factor_b,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
            )
            anchor = grouped_bf16_gemm(
                anchor_coordinates,
                anchor_b,
                tile_expert,
                tile_row0,
                tile_rows,
                total_tiles,
                direct_map=direct_map,
            )
        update = (live - anchor).mul_(float(scale))
        if seed is not None:
            update.add_(seed)
        return update, live_coordinates

    if factor_a.shape != anchor_a.shape or factor_b.shape != anchor_b.shape:
        raise ValueError("live and anchored LoRA factors must have identical shapes")
    total_rows = (
        int(source_row_ids.numel())
        if source_row_ids is not None
        else int(x_sorted.shape[0])
    )
    if transposed:
        _, input_features, rank = factor_b.shape
        _, stored_rank, output_features = factor_a.shape
    else:
        _, rank, input_features = factor_a.shape
        _, output_features, stored_rank = factor_b.shape
    if (
        int(x_sorted.shape[1]) != input_features
        or stored_rank != rank
        or rank < 1
    ):
        raise ValueError("LoRA product-difference dimensions are inconsistent")
    active, offsets, counts, tile_ends = direct_map
    n_active = int(active.numel())
    if n_active < 1 and total_tiles:
        raise ValueError("nonempty grouped LoRA work requires an active expert")
    fused_product = (
        os.environ.get(
            "MESH_FEDERATED_RELORA_FUSED_PRODUCT_DIFFERENCE",
            "0",
        )
        == "1"
    )
    fused_pair_product = (
        os.environ.get(
            "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_DIFFERENCE",
            "0",
        )
        == "1"
    )
    paired_product = (
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIRED_PRODUCT_DIFFERENCE",
            "0",
        )
        == "1"
    )
    optimized_product = fused_product or fused_pair_product or paired_product
    if source_row_ids is not None and optimized_product:
        x_sorted = x_sorted[source_row_ids].contiguous()
        if input_relu2_grad_gate is not None:
            input_relu2_grad_gate = input_relu2_grad_gate[
                source_row_ids
            ].contiguous()
        source_row_ids = None
    if (fused_pair_product or paired_product) and (
        rank & (rank - 1) or rank > 32
    ):
        raise ValueError(
            "paired product-difference kernels require a power-of-two "
            "rank no larger than 32"
        )
    pair_coordinates = (
        torch.empty(
            2,
            total_rows,
            rank,
            dtype=torch.bfloat16,
            device=x_sorted.device,
        )
        if paired_product
        else None
    )
    live_coordinates = (
        pair_coordinates[0]
        if pair_coordinates is not None
        else torch.empty(
            total_rows,
            rank,
            dtype=torch.bfloat16,
            device=x_sorted.device,
        )
        if optimized_product
        else torch.zeros(
            total_rows,
            rank,
            dtype=torch.bfloat16,
            device=x_sorted.device,
        )
    )
    if seed is None:
        output = (
            torch.empty(
                total_rows,
                output_features,
                dtype=torch.bfloat16,
                device=x_sorted.device,
            )
            if optimized_product
            else torch.zeros(
                total_rows,
                output_features,
                dtype=torch.bfloat16,
                device=x_sorted.device,
            )
        )
    else:
        if seed.shape != (total_rows, output_features):
            raise ValueError("LoRA product-difference seed has the wrong shape")
        output = seed.contiguous()
    if total_tiles == 0:
        return output, live_coordinates

    search_steps = max(1, n_active.bit_length())
    bm = grouped_tile_config()[0]
    bn_coordinates = max(16, triton.next_power_of_2(rank))
    default_bk_input = 128 if input_features >= 128 else max(
        16, triton.next_power_of_2(input_features)
    )
    bk_input = int(
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_BK",
            str(default_bk_input),
        )
    )
    coordinate_warps = int(
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_WARPS",
            "4",
        )
    )
    coordinate_stages = int(
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_STAGES",
            "2",
        )
    )
    if bk_input < 16 or bk_input & (bk_input - 1):
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_BK must be a "
            "power of two >= 16"
        )
    if coordinate_warps not in {1, 2, 4, 8}:
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_WARPS must be one "
            "of 1, 2, 4, or 8"
        )
    if coordinate_stages < 1 or coordinate_stages > 5:
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_COORDINATE_STAGES must be in [1, 5]"
        )
    first_weights = factor_b if transposed else factor_a
    first_anchors = anchor_b if transposed else anchor_a
    second_weights = factor_a if transposed else factor_b
    second_anchors = anchor_a if transposed else anchor_b
    if fused_pair_product:
        bn_output = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_BN",
                "64",
            )
        )
        product_warps = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_WARPS",
                "8",
            )
        )
        product_stages = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_STAGES",
                "2",
            )
        )
        if (
            bn_output < 16
            or bn_output & (bn_output - 1)
            or bn_output > 128
        ):
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_BN must be a "
                "power of two in [16, 128]"
            )
        if product_warps not in {1, 2, 4, 8}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_WARPS must be "
                "one of 1, 2, 4, or 8"
            )
        if product_stages < 1 or product_stages > 5:
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PAIR_PRODUCT_STAGES must be "
                "in [1, 5]"
            )
        _grouped_gemm_bf16_product_difference_fused_pair_kernel[
            (total_tiles,)
        ](
            x_sorted.contiguous(),
            (
                input_relu2_grad_gate
                if input_relu2_grad_gate is not None
                else x_sorted
            ),
            first_weights.contiguous(),
            first_anchors.contiguous(),
            second_weights.contiguous(),
            second_anchors.contiguous(),
            output,
            live_coordinates,
            active,
            offsets,
            counts,
            tile_ends,
            N=output_features,
            K=input_features,
            R=rank,
            BM=bm,
            BN=bn_output,
            BK=bk_input,
            TRANSPOSED=transposed,
            INPUT_RELU2=bool(input_relu2),
            INPUT_RELU2_GRAD=input_relu2_grad_gate is not None,
            N_ACTIVE=n_active,
            SEARCH_STEPS=search_steps,
            UPDATE_SCALE=float(scale),
            ADD_SEED=seed is not None,
            num_warps=product_warps,
            num_stages=product_stages,
        )
        return output, live_coordinates

    if paired_product:
        bn_output = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_PAIRED_PRODUCT_BN",
                "128",
            )
        )
        if (
            bn_output < 16
            or bn_output & (bn_output - 1)
            or bn_output > 128
        ):
            raise ValueError(
                "MESH_FEDERATED_RELORA_PAIRED_PRODUCT_BN must be a power "
                "of two in [16, 128]"
            )
        assert pair_coordinates is not None
        _grouped_gemm_bf16_product_pair_coordinates_kernel[(total_tiles,)](
            x_sorted.contiguous(),
            (
                input_relu2_grad_gate
                if input_relu2_grad_gate is not None
                else x_sorted
            ),
            first_weights.contiguous(),
            first_anchors.contiguous(),
            pair_coordinates,
            active,
            offsets,
            counts,
            tile_ends,
            TOTAL_ROWS=total_rows,
            K=input_features,
            R=rank,
            BM=bm,
            BK=bk_input,
            TRANSPOSED=transposed,
            INPUT_RELU2=bool(input_relu2),
            INPUT_RELU2_GRAD=input_relu2_grad_gate is not None,
            N_ACTIVE=n_active,
            SEARCH_STEPS=search_steps,
            num_warps=4,
            num_stages=2,
        )
        _grouped_gemm_bf16_product_pair_reduce_kernel[
            (total_tiles, triton.cdiv(output_features, bn_output))
        ](
            pair_coordinates,
            second_weights.contiguous(),
            second_anchors.contiguous(),
            output,
            active,
            offsets,
            counts,
            tile_ends,
            TOTAL_ROWS=total_rows,
            N=output_features,
            R=rank,
            BM=bm,
            BN=bn_output,
            TRANSPOSED=transposed,
            N_ACTIVE=n_active,
            SEARCH_STEPS=search_steps,
            UPDATE_SCALE=float(scale),
            ADD_SEED=seed is not None,
            num_warps=8,
            num_stages=2,
        )
        return output, live_coordinates

    if fused_product:
        bn_output = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_BN",
                "64",
            )
        )
        product_warps = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_WARPS",
                "8",
            )
        )
        product_stages = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_STAGES",
                "2",
            )
        )
        if (
            bn_output < 16
            or bn_output & (bn_output - 1)
            or bn_output > 128
        ):
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_BN must be a power "
                "of two in [16, 128]"
            )
        if product_warps not in {1, 2, 4, 8}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_WARPS must be one of "
                "1, 2, 4, or 8"
            )
        if product_stages < 1 or product_stages > 5:
            raise ValueError(
                "MESH_FEDERATED_RELORA_FUSED_PRODUCT_STAGES must be in [1, 5]"
            )
        _grouped_gemm_bf16_product_difference_fused_kernel[(total_tiles,)](
            x_sorted.contiguous(),
            (
                input_relu2_grad_gate
                if input_relu2_grad_gate is not None
                else x_sorted
            ),
            first_weights.contiguous(),
            first_anchors.contiguous(),
            second_weights.contiguous(),
            second_anchors.contiguous(),
            output,
            live_coordinates,
            active,
            offsets,
            counts,
            tile_ends,
            N=output_features,
            K=input_features,
            R=rank,
            BM=bm,
            BN=bn_output,
            BK=bk_input,
            TRANSPOSED=transposed,
            INPUT_RELU2=bool(input_relu2),
            INPUT_RELU2_GRAD=input_relu2_grad_gate is not None,
            N_ACTIVE=n_active,
            SEARCH_STEPS=search_steps,
            UPDATE_SCALE=float(scale),
            ADD_SEED=seed is not None,
            num_warps=product_warps,
            num_stages=product_stages,
        )
        return output, live_coordinates

    anchor_coordinates = torch.zeros_like(live_coordinates)
    coordinate_grid = (total_tiles, triton.cdiv(rank, bn_coordinates))
    _grouped_gemm_bf16_pair_output_kernel[coordinate_grid](
        x_sorted.contiguous(),
        (
            input_relu2_grad_gate
            if input_relu2_grad_gate is not None
            else x_sorted
        ),
        source_row_ids if source_row_ids is not None else x_sorted,
        first_weights.contiguous(),
        first_anchors.contiguous(),
        live_coordinates,
        anchor_coordinates,
        active,
        offsets,
        counts,
        tile_ends,
        N=rank,
        K=input_features,
        BM=bm,
        BN=bn_coordinates,
        BK=bk_input,
        WEIGHT_TRANSPOSED=transposed,
        INPUT_RELU2=bool(input_relu2),
        INPUT_RELU2_GRAD=input_relu2_grad_gate is not None,
        INPUT_INDEXED=source_row_ids is not None,
        Y1_STRIDE=rank,
        N_ACTIVE=n_active,
        SEARCH_STEPS=search_steps,
        num_warps=coordinate_warps,
        num_stages=coordinate_stages,
    )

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
        os.environ.get(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_STAGES",
            "2",
        )
    )
    if (
        bn_output < 16
        or bn_output & (bn_output - 1)
        or bn_output > 128
    ):
        raise ValueError(
            "MESH_FEDERATED_RELORA_PAIR_REDUCE_BN must be a power of "
            "two in [16, 128]"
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
    bk_rank = max(16, triton.next_power_of_2(rank))
    output_grid = (total_tiles, triton.cdiv(output_features, bn_output))
    _grouped_gemm_bf16_pair_reduce_kernel[output_grid](
        live_coordinates,
        anchor_coordinates,
        second_weights.contiguous(),
        second_anchors.contiguous(),
        output,
        active,
        offsets,
        counts,
        tile_ends,
        N=output_features,
        K=rank,
        BM=bm,
        BN=bn_output,
        BK=bk_rank,
        WEIGHT_TRANSPOSED=transposed,
        N_ACTIVE=n_active,
        SEARCH_STEPS=search_steps,
        UPDATE_SCALE=float(scale),
        ADD_SEED=seed is not None,
        num_warps=reduce_warps,
        num_stages=reduce_stages,
    )
    return output, live_coordinates


def grouped_ternary_lora_forward(
    x_sorted: torch.Tensor,
    t_stack: torch.Tensor,
    alphas: torch.Tensor,
    lora_a: torch.Tensor,  # (E, r, K) bf16
    lora_b: torch.Tensor,  # (E, N, r) bf16
    lora_scale: float,
    tile_expert: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    total_tiles: int,
) -> torch.Tensor:
    """Fused surrogate forward: y = x @ (alpha_e T_e + s B_e A_e)^T per group.

    Base runs on the exact-ternary native fp8 kernel; the low-rank delta runs
    as two skinny grouped bf16 GEMMs on the same varlen tile map — no
    per-expert host loops, no dense delta materialization.
    """
    base = grouped_ternary_gemm(
        x_sorted, t_stack, alphas, tile_expert, tile_row0, tile_rows, total_tiles
    )
    u = grouped_bf16_gemm(x_sorted, lora_a, tile_expert, tile_row0, tile_rows, total_tiles)
    delta = grouped_bf16_gemm(u, lora_b, tile_expert, tile_row0, tile_rows, total_tiles)
    return base + float(lora_scale) * delta
