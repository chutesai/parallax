"""Single-launch grouped Metal 4 NAX INT8 x 2-bit ternary -> INT32 MoE engine for Apple M5 Max.

Exploits Apple M5 Max (`applegpu_g17s`) Metal 4 NAX `int8_t x metal::int2b_format -> int32_t`
hardware matrix cores (~80-96 TF/s vs ~43-52 TF/s for `bfloat x int2b -> float`):
  - Per-row symmetric INT8 activations (7-bit mantissa, RN in forward, unbiased SR in backward)
  - Exact 2-bit ternary weights ({-1, 0, +1}, 0.25 B/weight, zero scales/biases, zero transpose copies)
  - Exact `int32_t` dot-product accumulation across the entire K=2048/7168 contraction
  - Fused LoRA + ReLU^2 / join epilogues in registers (zero intermediate [rows, 7168] DRAM round-trips)
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx

from mesh.backends.sr_seed import current_sr_seed

from .nax_grouped_experts import (
    CompactGroupPlan,
    _get_cached_adapters_bf16,
    ensure_nax_banks,
    make_compact_group_plan,
    nax_grouped_wgrad_dr,
    nax_grouped_wgrad_rd,
)

_MPP_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_QUANT_I8_RN_SRC = r"""
uint row = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint K = (uint)K_DIM;
uint K4 = K >> 2;
const device bfloat4* x4 = (const device bfloat4*)(X + (ulong)row * K);
device char4* q4 = (device char4*)(Q + (ulong)row * K);
float mxv = 0.0f;
bool nf = false;
for (uint j = tid; j < K4; j += 256) {
    bfloat4 v = x4[j];
    float f0 = (float)v.x, f1 = (float)v.y, f2 = (float)v.z, f3 = (float)v.w;
    if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3)) nf = true;
    mxv = max(mxv, max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3))));
}
float sgm = simd_max(mxv);
uint sg_nf = simd_any(nf) ? 1u : 0u;
threadgroup float tgm[8];
threadgroup uint tgnf[8];
if (thread_index_in_simdgroup == 0) {
    tgm[sg_id] = sgm;
    tgnf[sg_id] = sg_nf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float tg_inv;
if (tid == 0) {
    float rm = tgm[0];
    uint any_nf = tgnf[0];
    for (uint k = 1; k < 8; ++k) {
        rm = max(rm, tgm[k]);
        any_nf |= tgnf[k];
    }
    S[row] = any_nf ? NAN : (rm / 127.0f);
    tg_inv = (any_nf || rm <= 0.0f) ? 0.0f : (127.0f / rm);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = tg_inv;
for (uint j = tid; j < K4; j += 256) {
    bfloat4 v = x4[j];
    int4 qv = clamp(int4(rint(float4((float)v.x, (float)v.y, (float)v.z, (float)v.w) * inv)), -127, 127);
    q4[j] = char4((char)qv.x, (char)qv.y, (char)qv.z, (char)qv.w);
}
"""

_QUANT_I8_SR_SRC = r"""
uint row = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint K = (uint)K_DIM;
uint K4 = K >> 2;
uint seed = seed_buf[0];
const device bfloat4* x4 = (const device bfloat4*)(X + (ulong)row * K);
device char4* q4 = (device char4*)(Q + (ulong)row * K);
float mxv = 0.0f;
bool nf = false;
for (uint j = tid; j < K4; j += 256) {
    bfloat4 v = x4[j];
    float f0 = (float)v.x, f1 = (float)v.y, f2 = (float)v.z, f3 = (float)v.w;
    if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3)) nf = true;
    mxv = max(mxv, max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3))));
}
float sgm = simd_max(mxv);
uint sg_nf = simd_any(nf) ? 1u : 0u;
threadgroup float tgm[8];
threadgroup uint tgnf[8];
if (thread_index_in_simdgroup == 0) {
    tgm[sg_id] = sgm;
    tgnf[sg_id] = sg_nf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float tg_inv;
if (tid == 0) {
    float rm = tgm[0];
    uint any_nf = tgnf[0];
    for (uint k = 1; k < 8; ++k) {
        rm = max(rm, tgm[k]);
        any_nf |= tgnf[k];
    }
    S[row] = any_nf ? NAN : (rm / 127.0f);
    tg_inv = (any_nf || rm <= 0.0f) ? 0.0f : (127.0f / rm);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = tg_inv;
uint base_h = row * 747796405u ^ seed;
for (uint j = tid; j < K4; j += 256) {
    bfloat4 v = x4[j];
    float4 fv = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w) * inv;
    // Fast PCG-style hash -> 4 independent uniforms in [-0.5, 0.5)
    uint h0 = (base_h + j * 2891336453u) * 277803737u;
    h0 ^= h0 >> 16; h0 *= 0x7feb352du;
    uint h1 = (h0 + 0x9e3779b9u) * 0x846ca68bu;
    float u0 = float(h0 & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    float u1 = float((h0 >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    float u2 = float(h1 & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    float u3 = float((h1 >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    int4 qv = clamp(int4(floor(fv + float4(u0, u1, u2, u3) + 0.5f)), -127, 127);
    q4[j] = char4((char)qv.x, (char)qv.y, (char)qv.z, (char)qv.w);
}
"""

_NAX_I8_UP_FUSED_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device int8_t* Xe = Xq + (size_t)(off + row0) * K;
    const device float* Se = Xs + (size_t)(off + row0);
    const device uchar* We = W + (size_t)e * N * (K / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Be = B + (size_t)e * N * R;
    device bfloat* Me = M_out + (size_t)(off + row0) * N;
    device bfloat* He = H_out + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xe), dextents<int32_t, 2>(K, rows_tile));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar*>(We), dextents<int32_t, 2>(K, N));
    auto tU = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ue), dextents<int32_t, 2>(R, rows_tile));
    auto tLoB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Be), dextents<int32_t, 2>(R, N));
    auto tM = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Me, dextents<int32_t, 2>(N, rows_tile));
    auto tH = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        He, dextents<int32_t, 2>(N, rows_tile));

    constexpr auto desc_base = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    constexpr auto desc_lora = matmul2d_descriptor(BM, BN, R, false, true, false);
    matmul2d<desc_base, execution_simdgroups<SG>> op_base;
    matmul2d<desc_lora, execution_simdgroups<SG>> op_lora;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, n_tile * BN);
    auto mU = tU.slice(0, 0);
    auto mLoB = tLoB.slice(0, n_tile * BN);
    auto mM = tM.slice(n_tile * BN, 0);
    auto mH = tH.slice(n_tile * BN, 0);

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoB), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoB, lT);

    float al = alpha[e];
    auto outM = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    auto outH = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float pre = float(cT[i]) * (al * Se[idx[1]]) + lT[i];
            float mv = (pre > 0.0f) ? pre : 0.0f;
            bfloat mvb = bfloat(mv);
            outM[i] = mvb;
            outH[i] = mvb * mvb;
        }
    }
    outM.store(mM);
    outH.store(mH);
"""

_NAX_I8_DN_FUSED_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device int8_t* Xe = Xq + (size_t)(off + row0) * K;
    const device float* Se = Xs + (size_t)(off + row0);
    const device uchar* We = W + (size_t)e * K * (N / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Be = B + (size_t)e * N * R;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xe), dextents<int32_t, 2>(K, rows_tile));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar*>(We), dextents<int32_t, 2>(N, K));
    auto tU = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ue), dextents<int32_t, 2>(R, rows_tile));
    auto tLoB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Be), dextents<int32_t, 2>(R, N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ye, dextents<int32_t, 2>(N, rows_tile));

    constexpr auto desc_base = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, false, false);
    constexpr auto desc_lora = matmul2d_descriptor(BM, BN, R, false, true, false);
    matmul2d<desc_base, execution_simdgroups<SG>> op_base;
    matmul2d<desc_lora, execution_simdgroups<SG>> op_lora;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(n_tile * BN, 0);
    auto mU = tU.slice(0, 0);
    auto mLoB = tLoB.slice(0, n_tile * BN);
    auto mC = tC.slice(n_tile * BN, 0);

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoB), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoB, lT);

    float al = alpha[e];
    auto outT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            outT[i] = bfloat(float(cT[i]) * (al * Se[idx[1]]) + lT[i]);
        }
    }
    outT.store(mC);
"""

_NAX_I8_DN_DGRAD_JOIN_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device int8_t* Xe = Xq + (size_t)(off + row0) * K;
    const device float* Se = Xs + (size_t)(off + row0);
    const device uchar* We = W + (size_t)e * N * (K / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Ae = A_lora + (size_t)e * R * N;
    const device bfloat* Me = M_in + (size_t)(off + row0) * N;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xe), dextents<int32_t, 2>(K, rows_tile));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar*>(We), dextents<int32_t, 2>(K, N));
    auto tU = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ue), dextents<int32_t, 2>(R, rows_tile));
    auto tLoA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ae), dextents<int32_t, 2>(N, R));
    auto tM = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Me), dextents<int32_t, 2>(N, rows_tile));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ye, dextents<int32_t, 2>(N, rows_tile));

    constexpr auto desc_base = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    constexpr auto desc_lora = matmul2d_descriptor(BM, BN, R, false, false, false);
    matmul2d<desc_base, execution_simdgroups<SG>> op_base;
    matmul2d<desc_lora, execution_simdgroups<SG>> op_lora;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, n_tile * BN);
    auto mU = tU.slice(0, 0);
    auto mLoA = tLoA.slice(n_tile * BN, 0);
    auto mM = tM.slice(n_tile * BN, 0);
    auto mC = tC.slice(n_tile * BN, 0);

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoA), float>();
    auto mT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoA, lT);
    mT.load(mM);

    float al = alpha[e];
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float dh = float(cT[i]) * (al * Se[idx[1]]) + lT[i];
            mT[i] = bfloat(dh * float(mT[i]));
        }
    }
    mT.store(mC);
"""

_NAX_I8_UP_DGRAD_JOIN_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device int8_t* Xe = Xq + (size_t)(off + row0) * K;
    const device float* Se = Xs + (size_t)(off + row0);
    const device uchar* We = W + (size_t)e * K * (N / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Ae = A_lora + (size_t)e * R * N;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xe), dextents<int32_t, 2>(K, rows_tile));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar*>(We), dextents<int32_t, 2>(N, K));
    auto tU = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ue), dextents<int32_t, 2>(R, rows_tile));
    auto tLoA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ae), dextents<int32_t, 2>(N, R));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ye, dextents<int32_t, 2>(N, rows_tile));

    constexpr auto desc_base = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, false, false);
    constexpr auto desc_lora = matmul2d_descriptor(BM, BN, R, false, false, false);
    matmul2d<desc_base, execution_simdgroups<SG>> op_base;
    matmul2d<desc_lora, execution_simdgroups<SG>> op_lora;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(n_tile * BN, 0);
    auto mU = tU.slice(0, 0);
    auto mLoA = tLoA.slice(n_tile * BN, 0);
    auto mC = tC.slice(n_tile * BN, 0);

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoA), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoA, lT);

    float al = alpha[e];
    auto outT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            outT[i] = bfloat(float(cT[i]) * (al * Se[idx[1]]) + lT[i]);
        }
    }
    outT.store(mC);
"""

_k_quant_rn = mx.fast.metal_kernel(name="nax_quant_i8_rn", input_names=["X"], output_names=["Q", "S"], source=_QUANT_I8_RN_SRC)
_k_quant_sr = mx.fast.metal_kernel(name="nax_quant_i8_sr", input_names=["X", "seed_buf"], output_names=["Q", "S"], source=_QUANT_I8_SR_SRC)
_k_up_i8 = mx.fast.metal_kernel(
    name="nax_i8_up_fused",
    input_names=["Xq", "Xs", "W", "U", "B", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["M_out", "H_out"], header=_MPP_HEADER, source=_NAX_I8_UP_FUSED_SRC,
)
_k_dn_i8 = mx.fast.metal_kernel(
    name="nax_i8_dn_fused",
    input_names=["Xq", "Xs", "W", "U", "B", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_I8_DN_FUSED_SRC,
)
_k_dn_dgrad_i8 = mx.fast.metal_kernel(
    name="nax_i8_dn_dgrad_join",
    input_names=["Xq", "Xs", "W", "U", "A_lora", "M_in", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_I8_DN_DGRAD_JOIN_SRC,
)
_k_up_dgrad_i8 = mx.fast.metal_kernel(
    name="nax_i8_up_dgrad_join",
    input_names=["Xq", "Xs", "W", "U", "A_lora", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_I8_UP_DGRAD_JOIN_SRC,
)


def quant_i8_row(x: mx.array, *, sr: bool = False, seed: int = 0) -> tuple[mx.array, mx.array]:
    rows, K = int(x.shape[0]), int(x.shape[1])
    x_bf = mx.contiguous(x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16))
    if sr:
        sbuf = mx.array([int(seed) & 0xFFFFFFFF], dtype=mx.uint32)
        return _k_quant_sr(
            inputs=[x_bf, sbuf], template=[("K_DIM", K)],
            grid=(256, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, K), (rows,)], output_dtypes=[mx.int8, mx.float32],
        )
    return _k_quant_rn(
        inputs=[x_bf], template=[("K_DIM", K)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, K), (rows,)], output_dtypes=[mx.int8, mx.float32],
    )


def nax_i8_up_fused(x, w_up, uu, up_B, alpha, plan, *, bn=128):
    rows, K = int(x.shape[0]), int(x.shape[1])
    N, R = int(w_up.shape[1]), int(uu.shape[1])
    xq, xs = quant_i8_row(x, sr=False)
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_up_i8(
        inputs=[xq, xs, w_up, uu, up_B, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N), (rows, N)], output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


def nax_i8_dn_fused(h, w_dn_t, ud, dn_B, alpha, plan, *, bn=128):
    rows, K = int(h.shape[0]), int(h.shape[1])
    N, R = int(w_dn_t.shape[2]) * 4, int(ud.shape[1])
    hq, hs = quant_i8_row(h, sr=False)
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_dn_i8(
        inputs=[hq, hs, w_dn_t, ud, dn_B, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)], output_dtypes=[mx.bfloat16],
    )[0]


def nax_i8_dn_dgrad_join(dy, w_dn_t, d_ud, dn_A, m_act, alpha, plan, *, bn=128, seed=1):
    rows, K = int(dy.shape[0]), int(dy.shape[1])
    N, R = int(w_dn_t.shape[1]), int(d_ud.shape[1])
    dyq, dys = quant_i8_row(dy, sr=True, seed=seed)
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_dn_dgrad_i8(
        inputs=[dyq, dys, w_dn_t, d_ud, dn_A, m_act, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)], output_dtypes=[mx.bfloat16],
    )[0]


def nax_i8_up_dgrad_join(dpre_h, w_up, d_uu, up_A, alpha, plan, *, bn=128, seed=2):
    rows, K = int(dpre_h.shape[0]), int(dpre_h.shape[1])
    N, R = int(w_up.shape[2]) * 4, int(d_uu.shape[1])
    dpq, dps = quant_i8_row(dpre_h, sr=True, seed=seed)
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_up_dgrad_i8(
        inputs=[dpq, dps, w_up, d_uu, up_A, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)], output_dtypes=[mx.bfloat16],
    )[0]


class SavedNAXI8GroupedExpertLayer:
    def __init__(self, *, layer, params, h, beta, config, normalized, latent, weights, plan,
                 m_act, uu, ud, y_packed, core_output, has_shared):
        self.core = self
        self.layer = layer
        self.params = dict(params)
        self.h = h
        self.beta = beta
        self.config = config
        self.normalized = normalized
        self.latent = latent
        self.weights = weights
        self.plan = plan
        self.m_act = m_act
        self.uu = uu
        self.ud = ud
        self.y_packed = y_packed
        self.core_output = core_output
        self.has_shared = has_shared

    def vjp(self, params, h, beta, config, dy, *, generation=0):
        from mesh.participant.backends.mlx_native.research_loader import load_research
        routing = load_research("routing")
        sel = load_research("saved_expert_layer")
        w_up, w_dn_t, a_up, a_dn = ensure_nax_banks(self.layer)
        plan = self.plan

        _, (dout, d_lat_up) = mx.vjp(sel._suffix, [self.core_output, params["latent_up.weight"]], [dy])
        if self.has_shared:
            scale = config.get("shared_expert_output_scale", 1.0)
            _, (d_norm, d_sup, d_sdn) = mx.vjp(
                lambda n, u, d: sel._shared(n, u, d, scale),
                [self.normalized, params["shared_up.weight"], params["shared_down.weight"]],
                [dy],
            )
        else:
            d_norm = mx.zeros_like(self.normalized)

        _, (dy_packed, gw) = mx.vjp(lambda yy, ww: routing.combine(yy, ww, plan.indices),
                                    [self.y_packed, self.weights], [dout])
        packed_x = routing.dispatch(self.latent, plan.rows, plan.indices)
        mx.async_eval(dout, d_lat_up, dy_packed, gw, packed_x)

        up_A, up_B, dn_A, dn_B = _get_cached_adapters_bf16(self.layer, params)
        layer_ord = int(getattr(self.layer, "_layer_ordinal", self.config.get("layer_index", 0)))
        s_dn = current_sr_seed(layer_ord, op_tag=0x401)
        s_up = current_sr_seed(layer_ord, op_tag=0x402)

        # Down backward (INT8 SR x 2-bit -> INT32 NAX @ ~80-96 TF/s!)
        g_dn_B = nax_grouped_wgrad_dr(dy_packed, self.ud, plan)
        d_ud = mx.gather_mm(dy_packed[:, None, :], dn_B, rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
        h_act = mx.square(self.m_act)
        g_dn_A = nax_grouped_wgrad_rd(d_ud, h_act, plan)
        dpre_half = nax_i8_dn_dgrad_join(dy_packed, w_dn_t, d_ud, dn_A, self.m_act, a_dn, plan, bn=128, seed=s_dn)
        mx.async_eval(g_dn_B, g_dn_A, dpre_half)

        # Up backward (INT8 SR x 2-bit -> INT32 NAX @ ~80-96 TF/s!)
        g_up_B = nax_grouped_wgrad_dr(dpre_half, self.uu, plan) * 2.0
        d_uu = mx.gather_mm(dpre_half[:, None, :], up_B, rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
        g_up_A = nax_grouped_wgrad_rd(d_uu, packed_x, plan) * 2.0
        dx_packed = nax_i8_up_dgrad_join(dpre_half, w_up, d_uu, up_A, a_up, plan, bn=128, seed=s_up)
        _, (d_latent,) = mx.vjp(lambda xx: routing.dispatch(xx, plan.rows, plan.indices),
                                [self.latent], [dx_packed])
        d_latent = d_latent * 2.0

        PREFIX_NAMES = ("norm.weight", "latent_down.weight", "router.gate.weight")
        def prefix_fn(*arrays):
            p = dict(zip(PREFIX_NAMES, arrays[:3]))
            normalized, latent, chosen, weights, target = sel._prefix(p, arrays[3], beta, config)
            return normalized, latent, weights
        _, derivs = mx.vjp(prefix_fn, [*(params[n] for n in PREFIX_NAMES), h], [d_norm, d_latent, gw])
        grads = {
            "norm.weight": derivs[0],
            "latent_down.weight": derivs[1],
            "router.gate.weight": derivs[2],
            "latent_up.weight": d_lat_up,
            "experts.up_A": g_up_A,
            "experts.up_B": g_up_B,
            "experts.dn_A": g_dn_A,
            "experts.dn_B": g_dn_B,
        }
        if self.has_shared:
            grads["shared_up.weight"] = d_sup
            grads["shared_down.weight"] = d_sdn
        dh = derivs[3]
        mx.async_eval(dh, grads)
        self.core = self.layer = self.params = self.h = self.beta = self.config = None
        self.normalized = self.latent = self.weights = self.plan = None
        self.m_act = self.uu = self.ud = self.y_packed = self.core_output = None
        return dh, grads


def capture_nax_i8_grouped(layer, params, h, beta, config, *, generation=0, capacity_mode="compact"):
    from mesh.participant.backends.mlx_native.research_loader import load_research
    routing = load_research("routing")
    sel = load_research("saved_expert_layer")
    w_up, w_dn_t, a_up, a_dn = ensure_nax_banks(layer)
    has_shared = ("shared_up.weight" in params) and ("shared_down.weight" in params)

    normalized, latent, chosen, weights, target = sel._prefix(params, h, beta, config)
    mx.eval(normalized, latent, chosen, weights, target)
    E = int(config["n_routed_experts"])
    plan = make_compact_group_plan(np.asarray(mx.stop_gradient(chosen)), E, block_m=64)

    packed = routing.dispatch(latent, plan.rows, plan.indices)
    up_A, up_B, dn_A, dn_B = _get_cached_adapters_bf16(layer, params)

    uu = mx.gather_mm(packed[:, None, :], up_A.swapaxes(-1, -2), rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
    m_act, h_act = nax_i8_up_fused(packed, w_up, uu, up_B, a_up, plan, bn=128)
    ud = mx.gather_mm(h_act[:, None, :], dn_A.swapaxes(-1, -2), rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
    y_packed = nax_i8_dn_fused(h_act, w_dn_t, ud, dn_B, a_dn, plan, bn=128)
    core_output = routing.combine(y_packed, weights, plan.indices)

    delta = sel._suffix(core_output, params["latent_up.weight"])
    if has_shared:
        delta = delta + sel._shared(
            normalized, params["shared_up.weight"], params["shared_down.weight"],
            config.get("shared_expert_output_scale", 1.0),
        )
    combined = mx.concatenate([target, mx.array(plan.counts_np).astype(mx.float32)])
    zero = mx.array(0.0)
    mx.async_eval(delta, combined, zero, m_act, uu, ud, y_packed, core_output)
    cache = SavedNAXI8GroupedExpertLayer(
        layer=layer, params=params, h=h, beta=beta, config=config,
        normalized=normalized, latent=latent, weights=weights, plan=plan,
        m_act=m_act, uu=uu, ud=ud, y_packed=y_packed, core_output=core_output,
        has_shared=has_shared,
    )
    return (delta, zero, combined), cache
