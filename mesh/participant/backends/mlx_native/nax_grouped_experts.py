"""Single-launch grouped Metal 4 NAX 2-bit ternary MoE expert engine for Apple M5 Max (v2 fused).

Key M5 Max (applegpu_g17s) optimizations:
  1. Hardware-native `metal::int2b_format` (signed 2-bit {-2,-1,0,+1}, 0.25 B/w, ZERO scales/biases).
  2. Optimal bank orientation for ALL FOUR projections (51-54 TF/s on every GEMM):
     - W_up stored [E, f, z/4]: up_fwd (trans_r=true, 52 TF/s) & up_dgrad (trans_r=false, 51 TF/s)
     - W_dn stored [E, f, z/4] (transposed once at init!): dn_fwd (trans_r=false, 51 TF/s, -24% vs 39 TF/s!)
       & dn_dgrad (trans_r=true, 52 TF/s)! ZERO duplicate transpose banks (-9.2 GiB RAM on 63B!).
  3. Fused NAX cooperative_tensor epilogues eliminating [T*k, 7168] DRAM round-trips:
     - `nax_grouped_up_fused`: computes pre = alpha*(X @ W_up^T) + uu @ up_B^T in registers,
       writes m = relu(pre) AND h = m*m in ONE pass (eliminates pre + separate up_B + separate relu+sq!).
     - `nax_grouped_dn_dgrad_fused`: computes dh = alpha*(dY @ W_dn^T) + d_ud @ dn_A in registers,
       loads saved m into cooperative_tensor, writes dpre_half = dh * m directly!
  4. Single-launch Metal 4 NAX grouped FP32 adapter wgrad (`nax_grouped_wgrad_rd` / `dr`).
  5. Supports both n_sh == 0 (fine3_p14_e96_k4_f7168) and n_sh >= 1 (fine3_f7168_k10).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mlx.core as mx

_MPP_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# Fused up_fwd: pre = alpha[e]*(X @ W_up[e]^T) + uu @ up_B[e]^T -> writes m = max(pre, 0) and h = m*m!
_NAX_GRP_UP_FUSED_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device bfloat* Xe = X + (size_t)(off + row0) * K;
    const device uchar* We = W + (size_t)e * N * (K / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Be = B + (size_t)e * N * R;
    device bfloat* Me = M_out + (size_t)(off + row0) * N;
    device bfloat* He = H_out + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Xe), dextents<int32_t, 2>(K, rows_tile));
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

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoB), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoB, lT);

    float sc = alpha[e];
    auto outM = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    auto outH = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            float pre = cT[i] * sc + lT[i];
            float mv = (pre > 0.0f) ? pre : 0.0f;
            bfloat mvb = bfloat(mv);
            outM[i] = mvb;
            outH[i] = mvb * mvb;
        }
    }
    outM.store(mM);
    outH.store(mH);
"""

# Fused dn_fwd (W_dn stored [E, K=f, N/4=z/4], transpose_right=false -> 51 TF/s!) + ud @ dn_B^T!
_NAX_GRP_DN_FUSED_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device bfloat* Xe = X + (size_t)(off + row0) * K;
    const device uchar* We = W + (size_t)e * K * (N / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Be = B + (size_t)e * N * R;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Xe), dextents<int32_t, 2>(K, rows_tile));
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

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoB), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoB, lT);

    float sc = alpha[e];
    auto outT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            outT[i] = bfloat(cT[i] * sc + lT[i]);
        }
    }
    outT.store(mC);
"""

# Fused dn_dgrad_join: dpre_half = (alpha*(dY @ W_dn_T^T) + d_ud @ dn_A) * m_act
# Here W_dn is stored [E, N=f, K/4=z/4] -> transpose_right=true (52 TF/s!), dn_A is [E, R, N=f] (transpose_right=false)!
_NAX_GRP_DN_DGRAD_JOIN_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device bfloat* Xe = X + (size_t)(off + row0) * K;
    const device uchar* We = W + (size_t)e * N * (K / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Ae = A_lora + (size_t)e * R * N;
    const device bfloat* Me = M_in + (size_t)(off + row0) * N;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Xe), dextents<int32_t, 2>(K, rows_tile));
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

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoA), float>();
    auto mT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoA, lT);
    mT.load(mM);

    float sc = alpha[e];
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            float dh = cT[i] * sc + lT[i];
            mT[i] = bfloat(dh * float(mT[i]));
        }
    }
    mT.store(mC);
"""

# Fused up_dgrad_join: dx_half = alpha*(dpre_h @ W_up) + d_uu @ up_A
# W_up is stored [E, K=f, N/4=z/4] -> transpose_right=false (51 TF/s!), up_A is [E, R, N=z] (transpose_right=false)!
_NAX_GRP_UP_DGRAD_JOIN_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int tile_idx = int(tgid.y);
    int n_tile = int(tgid.x);
    int e = tile_e[tile_idx];
    int row0 = tile_row0[tile_idx];
    int off = offsets[e];
    int cnt = counts[e];
    int rem = cnt - row0;
    if (rem <= 0) return;

    const device bfloat* Xe = X + (size_t)(off + row0) * K;
    const device uchar* We = W + (size_t)e * K * (N / 4);
    const device bfloat* Ue = U + (size_t)(off + row0) * R;
    const device bfloat* Ae = A_lora + (size_t)e * R * N;
    device bfloat* Ye = Y + (size_t)(off + row0) * N;

    int rows_tile = (rem < BM) ? rem : BM;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Xe), dextents<int32_t, 2>(K, rows_tile));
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

    auto cT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto lT = op_lora.template get_destination_cooperative_tensor<decltype(mU), decltype(mLoA), float>();
    op_base.run(mA, mB, cT);
    op_lora.run(mU, mLoA, lT);

    float sc = alpha[e];
    auto outT = op_base.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            outT[i] = bfloat(cT[i] * sc + lT[i]);
        }
    }
    outT.store(mC);
"""

# Grouped adapter wgrad: G[e, R, D] = A[off:off+cnt, R]^T @ B[off:off+cnt, D] -> float32
# Optional SQ_B: compute B_sq = B * B on the fly? Wait: tensor_inline needs B directly; for g_dn_A we compute h=m*m or reuse h!
_NAX_GRP_WGRAD_RD_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int e = int(tgid.y);
    int d_tile = int(tgid.x);
    int off = offsets[e];
    int cnt = counts[e];
    device float* Ge = G + (size_t)e * R * D;
    if (cnt <= 0) {
        uint tid = thread_position_in_threadgroup.x;
        for (uint i = tid; i < R * BN; i += SG * 32) {
            uint r = i / BN, c = i % BN;
            if (d_tile * BN + int(c) < D) Ge[r * D + d_tile * BN + c] = 0.0f;
        }
        return;
    }
    const device bfloat* Ae = A + (size_t)off * R;
    const device bfloat* Be = B + (size_t)off * D;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ae), dextents<int32_t, 2>(R, cnt));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Be), dextents<int32_t, 2>(D, cnt));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Ge, dextents<int32_t, 2>(D, R));
    constexpr auto desc = matmul2d_descriptor(R, BN, static_cast<int>(dynamic_extent), true, false, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(d_tile * BN, 0);
    auto mC = tC.slice(d_tile * BN, 0);
    op.run(mA, mB, mC);
"""

_NAX_GRP_WGRAD_DR_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int e = int(tgid.y);
    int d_tile = int(tgid.x);
    int off = offsets[e];
    int cnt = counts[e];
    device float* Ge = G + (size_t)e * D * R;
    if (cnt <= 0) {
        uint tid = thread_position_in_threadgroup.x;
        for (uint i = tid; i < BM * R; i += SG * 32) {
            uint d = i / R, r = i % R;
            if (d_tile * BM + int(d) < D) Ge[(d_tile * BM + d) * R + r] = 0.0f;
        }
        return;
    }
    const device bfloat* Be = B + (size_t)off * D;
    const device bfloat* Ae = A + (size_t)off * R;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Be), dextents<int32_t, 2>(D, cnt));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(Ae), dextents<int32_t, 2>(R, cnt));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Ge, dextents<int32_t, 2>(R, D));
    constexpr auto desc = matmul2d_descriptor(BM, R, static_cast<int>(dynamic_extent), true, false, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(d_tile * BM, 0);
    auto mB = tB.slice(0, 0);
    auto mC = tC.slice(0, d_tile * BM);
    op.run(mA, mB, mC);
"""

_k_up_fused = mx.fast.metal_kernel(
    name="nax_grp_up_fused_v2",
    input_names=["X", "W", "U", "B", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["M_out", "H_out"], header=_MPP_HEADER, source=_NAX_GRP_UP_FUSED_SRC,
)
_k_dn_fused = mx.fast.metal_kernel(
    name="nax_grp_dn_fused_v2",
    input_names=["X", "W", "U", "B", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_GRP_DN_FUSED_SRC,
)
_k_dn_dgrad_join = mx.fast.metal_kernel(
    name="nax_grp_dn_dgrad_join_v2",
    input_names=["X", "W", "U", "A_lora", "M_in", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_GRP_DN_DGRAD_JOIN_SRC,
)
_k_up_dgrad_join = mx.fast.metal_kernel(
    name="nax_grp_up_dgrad_join_v2",
    input_names=["X", "W", "U", "A_lora", "alpha", "offsets", "counts", "tile_e", "tile_row0"],
    output_names=["Y"], header=_MPP_HEADER, source=_NAX_GRP_UP_DGRAD_JOIN_SRC,
)
_k_wgrad_rd = mx.fast.metal_kernel(
    name="nax_grp_wgrad_rd_v2",
    input_names=["A", "B", "offsets", "counts"],
    output_names=["G"], header=_MPP_HEADER, source=_NAX_GRP_WGRAD_RD_SRC,
)
_k_wgrad_dr = mx.fast.metal_kernel(
    name="nax_grp_wgrad_dr_v2",
    input_names=["B", "A", "offsets", "counts"],
    output_names=["G"], header=_MPP_HEADER, source=_NAX_GRP_WGRAD_DR_SRC,
)


_k_conv_same = mx.fast.metal_kernel(
    name="conv_affine2b_to_int2b_same",
    input_names=["W_in"], output_names=["W_out"],
    source=r"""
    uint idx = thread_position_in_grid.x;
    if (idx >= N_U32) return;
    uint w = W_in[idx];
    uint out = 0u;
    for (uint i = 0; i < 16; ++i) {
        uint c = (w >> (2u * i)) & 3u;
        // affine 0=-1 -> 3, 1=0 -> 0, 2=+1 -> 1
        uint s = (c == 0u) ? 3u : ((c == 2u) ? 1u : 0u);
        out |= (s << (2u * i));
    }
    W_out[idx] = out;
    """,
)

_k_conv_trans = mx.fast.metal_kernel(
    name="conv_affine2b_to_int2b_trans",
    input_names=["W_in"], output_names=["W_out"],
    source=r"""
    // W_in: [E, R, C/16] uint32 (affine 0=-1,1=0,2=+1) -> W_out: [E, C, R/4] uint8 (int2b 0=0,1=+1,3=-1)
    uint tid = thread_position_in_grid.x;
    uint total = E_N * C_DIM * (R_DIM / 4u);
    if (tid >= total) return;
    uint r4 = tid % (R_DIM / 4u);
    uint tmp = tid / (R_DIM / 4u);
    uint c = tmp % C_DIM;
    uint e = tmp / C_DIM;
    uint cw = c >> 4;
    uint cb = (c & 15u) * 2u;
    uint stride_r = C_DIM / 16u;
    uint base_e = e * R_DIM * stride_r;
    uchar out = 0;
    for (uint j = 0; j < 4; ++j) {
        uint r = r4 * 4u + j;
        uint w = W_in[base_e + r * stride_r + cw];
        uint aff = (w >> cb) & 3u;
        uint s = (aff == 0u) ? 3u : ((aff == 2u) ? 1u : 0u);
        out |= uchar(s << (2u * j));
    }
    W_out[tid] = out;
    """,
)


def _gpu_affine2b_to_int2b(words_u32: mx.array, transpose: bool = False) -> mx.array:
    E, R, kw = (int(x) for x in words_u32.shape)
    C = kw * 16
    if not transpose:
        n_u32 = E * R * kw
        out_u32 = _k_conv_same(
            inputs=[mx.contiguous(words_u32)],
            template=[("N_U32", n_u32)],
            grid=(n_u32, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(E, R, kw)], output_dtypes=[mx.uint32],
        )[0]
        arr = out_u32.view(mx.uint8).reshape(E, R, C // 4)
    else:
        total = E * C * (R // 4)
        arr = _k_conv_trans(
            inputs=[mx.contiguous(words_u32)],
            template=[("E_N", E), ("R_DIM", R), ("C_DIM", C)],
            grid=(total, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(E, C, R // 4)], output_dtypes=[mx.uint8],
        )[0]
    mx.eval(arr)
    return arr


def ensure_nax_banks(expert_layer) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Attach optimal-orientation pure 2-bit int2b banks (0.25 B/w, zero scales/biases/transposes):
      - W_up_int2b:   [E, f, z/4]  (up_fwd trans_r=true 52 TF/s, up_dgrad trans_r=false 51 TF/s)
      - W_dn_T_int2b: [E, f, z/4]  (dn_fwd trans_r=false 51 TF/s, dn_dgrad trans_r=true 52 TF/s!)
    """
    if not hasattr(expert_layer, "_nax_up_int2b"):
        E = int(expert_layer.up.words.shape[0])
        expert_layer._nax_up_int2b = _gpu_affine2b_to_int2b(expert_layer.up.words, transpose=False)
        expert_layer._nax_dn_t_int2b = _gpu_affine2b_to_int2b(expert_layer.dn.words, transpose=True)
        def _to_alpha_vec(val, count):
            if isinstance(val, mx.array) and val.ndim == 1 and int(val.shape[0]) == count:
                return val.astype(mx.float32)
            if isinstance(val, np.ndarray) and val.ndim == 1 and int(val.shape[0]) == count:
                return mx.array(val, dtype=mx.float32)
            return mx.full((count,), float(val), dtype=mx.float32)

        expert_layer._nax_up_alpha = _to_alpha_vec(expert_layer.up.alpha, E)
        expert_layer._nax_dn_alpha = _to_alpha_vec(expert_layer.dn.alpha, E)
        mx.eval(
            expert_layer._nax_up_int2b, expert_layer._nax_dn_t_int2b,
            expert_layer._nax_up_alpha, expert_layer._nax_dn_alpha,
        )
        # Drop duplicate affine words/transpose banks & scales/biases to free RAM!
        for proj in (expert_layer.up, expert_layer.dn):
            proj.words = mx.zeros((1,), mx.uint32)
            proj.transpose_words = None
            if hasattr(proj, "transpose_scales"):
                proj.transpose_scales = None
                proj.transpose_biases = None
    return (
        expert_layer._nax_up_int2b,
        expert_layer._nax_dn_t_int2b,
        expert_layer._nax_up_alpha,
        expert_layer._nax_dn_alpha,
    )


def unpack_nax_int2b_to_i8(arr_u8: mx.array | np.ndarray, *, transpose: bool = False) -> np.ndarray:
    """Unpack NAX int2b uint8 (0->0, 1->+1, 3->-1, 4 weights/byte) to int8 [-1, 0, +1]."""
    if isinstance(arr_u8, mx.array):
        mx.eval(arr_u8)
        raw = np.asarray(arr_u8, dtype=np.uint8)
    else:
        raw = np.asarray(arr_u8, dtype=np.uint8)
    # raw shape: [..., R, C//4]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes2 = (raw[..., None] >> shifts) & np.uint8(3)
    lut = np.array([0, 1, 0, -1], dtype=np.int8)
    unpacked = lut[codes2].reshape(*raw.shape[:-1], raw.shape[-1] * 4)
    if transpose:
        unpacked = np.swapaxes(unpacked, -2, -1)
    return np.ascontiguousarray(unpacked, dtype=np.int8)


def pack_i8_to_nax_int2b(codes_i8: np.ndarray, *, transpose: bool = False) -> mx.array:
    """Pack int8 [-1, 0, +1] array to NAX int2b uint8 (0->0, 1->+1, 3->-1, 4 weights/byte)."""
    arr = np.asarray(codes_i8, dtype=np.int8)
    if transpose:
        arr = np.swapaxes(arr, -2, -1)
    arr = np.ascontiguousarray(arr)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"pack_i8_to_nax_int2b requires last dim % 4 == 0, got {arr.shape}")
    # Map -1 -> 3, 0 -> 0, +1 -> 1
    enc = np.where(arr > 0, 1, np.where(arr < 0, 3, 0)).astype(np.uint8)
    enc = enc.reshape(*arr.shape[:-1], arr.shape[-1] // 4, 4)
    packed = (
        enc[..., 0]
        | (enc[..., 1] << np.uint8(2))
        | (enc[..., 2] << np.uint8(4))
        | (enc[..., 3] << np.uint8(6))
    ).astype(np.uint8)
    out = mx.array(packed, dtype=mx.uint8)
    mx.eval(out)
    return out


def extract_nax_expert_codes(expert_layer, expert_id: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Read (up_i8 [f, z], dn_i8 [z, f], alpha_up, alpha_dn) for one expert from an AppleExpertLayer."""
    eid = int(expert_id)
    if hasattr(expert_layer, "_nax_up_int2b"):
        up_i8 = unpack_nax_int2b_to_i8(expert_layer._nax_up_int2b[eid], transpose=False)
        dn_i8 = unpack_nax_int2b_to_i8(expert_layer._nax_dn_t_int2b[eid], transpose=True)
        mx.eval(expert_layer._nax_up_alpha, expert_layer._nax_dn_alpha)
        a_up = float(expert_layer._nax_up_alpha[eid].item())
        a_dn = float(expert_layer._nax_dn_alpha[eid].item())
        return up_i8, dn_i8, a_up, a_dn
    # Fallback for non-NAX layers with intact affine uint32 words (0=-1, 1=0, 2=+1).
    def _unpack_affine(proj):
        w = proj.words[eid]
        mx.eval(w)
        u32 = np.asarray(w, dtype=np.uint32)
        shifts = (2 * np.arange(16, dtype=np.uint32))
        vals = (((u32[..., None] >> shifts) & np.uint32(3)).astype(np.int8) - np.int8(1))
        return np.ascontiguousarray(vals.reshape(u32.shape[0], u32.shape[1] * 16), dtype=np.int8)

    def _alpha_of(proj):
        a = proj.alpha
        if isinstance(a, (tuple, list)):
            return float(a[eid])
        if isinstance(a, mx.array) and a.ndim == 1:
            mx.eval(a)
            return float(a[eid].item())
        return float(a)

    return _unpack_affine(expert_layer.up), _unpack_affine(expert_layer.dn), _alpha_of(expert_layer.up), _alpha_of(expert_layer.dn)


def update_nax_expert_row(
    expert_layer,
    expert_id: int,
    up_i8: np.ndarray,
    dn_i8: np.ndarray,
    alpha_up: float,
    alpha_dn: float,
) -> None:
    """Install updated ternary codes and FP32 scales for one expert into an AppleExpertLayer."""
    eid = int(expert_id)
    if hasattr(expert_layer, "_nax_up_int2b"):
        up_row = pack_i8_to_nax_int2b(up_i8, transpose=False)
        dn_row = pack_i8_to_nax_int2b(dn_i8, transpose=True)
        expert_layer._nax_up_int2b = expert_layer._nax_up_int2b.at[eid].add(
            up_row - expert_layer._nax_up_int2b[eid]
        )
        expert_layer._nax_dn_t_int2b = expert_layer._nax_dn_t_int2b.at[eid].add(
            dn_row - expert_layer._nax_dn_t_int2b[eid]
        )
        new_a_up = mx.array(float(alpha_up), dtype=mx.float32)
        new_a_dn = mx.array(float(alpha_dn), dtype=mx.float32)
        expert_layer._nax_up_alpha = expert_layer._nax_up_alpha.at[eid].add(
            new_a_up - expert_layer._nax_up_alpha[eid]
        )
        expert_layer._nax_dn_alpha = expert_layer._nax_dn_alpha.at[eid].add(
            new_a_dn - expert_layer._nax_dn_alpha[eid]
        )
        mx.eval(
            expert_layer._nax_up_int2b,
            expert_layer._nax_dn_t_int2b,
            expert_layer._nax_up_alpha,
            expert_layer._nax_dn_alpha,
        )
        clear_adapter_bf16_cache()
        return
    # Non-NAX path: pack affine uint32 words in place.
    from .research_loader import load_research
    ternary = load_research('ternary')
    up_w = mx.array(ternary.pack2(np.ascontiguousarray(up_i8, dtype=np.int8)[None, ...])[0], dtype=mx.uint32)
    dn_w = mx.array(ternary.pack2(np.ascontiguousarray(dn_i8, dtype=np.int8)[None, ...])[0], dtype=mx.uint32)
    expert_layer.up.words = expert_layer.up.words.at[eid].add(up_w - expert_layer.up.words[eid])
    expert_layer.dn.words = expert_layer.dn.words.at[eid].add(dn_w - expert_layer.dn.words[eid])
    mx.eval(expert_layer.up.words, expert_layer.dn.words)
    clear_adapter_bf16_cache()


@dataclass
class CompactGroupPlan:
    tokens: int
    topk: int
    experts: int
    counts_np: np.ndarray
    offsets: mx.array
    counts: mx.array
    rows: mx.array
    indices: mx.array
    rhs_idx: mx.array
    tile_e: mx.array
    tile_row0: mx.array
    n_tiles: int
    buckets: tuple = ()
    active_experts: int = 0


def make_compact_group_plan(chosen_np: np.ndarray, experts: int, block_m: int = 64) -> CompactGroupPlan:
    chosen_np = np.asarray(chosen_np, dtype=np.int32)
    T, k = chosen_np.shape
    flat = chosen_np.reshape(-1)
    order = np.argsort(flat, kind="stable").astype(np.int32)
    sorted_e = flat[order].astype(np.uint32)
    rows_np = (order // k).astype(np.int32)
    inv = np.empty(flat.size, dtype=np.int32)
    inv[order] = np.arange(flat.size, dtype=np.int32)
    counts_np = np.bincount(flat, minlength=experts).astype(np.int32)
    offsets_np = (np.cumsum(counts_np, dtype=np.int32) - counts_np).astype(np.int32)
    te, tr = [], []
    for e in range(experts):
        c = int(counts_np[e])
        for r0 in range(0, c, block_m):
            te.append(e)
            tr.append(r0)
    if not te:
        te, tr = [0], [0]
    return CompactGroupPlan(
        tokens=T, topk=k, experts=experts, counts_np=counts_np,
        offsets=mx.array(offsets_np, dtype=mx.int32),
        counts=mx.array(counts_np, dtype=mx.int32),
        rows=mx.array(rows_np, dtype=mx.int32),
        indices=mx.array(inv.reshape(T, k), dtype=mx.int32),
        rhs_idx=mx.array(sorted_e, dtype=mx.uint32),
        tile_e=mx.array(te, dtype=mx.int32),
        tile_row0=mx.array(tr, dtype=mx.int32),
        n_tiles=len(te),
    )


def nax_grouped_up_fused(x, w_up, uu, up_B, alpha, plan, *, bn=128):
    rows, K = int(x.shape[0]), int(x.shape[1])
    N, R = int(w_up.shape[1]), int(uu.shape[1])
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_up_fused(
        inputs=[x, w_up, uu, up_B, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N), (rows, N)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


def nax_grouped_dn_fused(h, w_dn_t, ud, dn_B, alpha, plan, *, bn=128):
    rows, K = int(h.shape[0]), int(h.shape[1])
    N, R = int(w_dn_t.shape[2]) * 4, int(ud.shape[1])
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_dn_fused(
        inputs=[h, w_dn_t, ud, dn_B, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)],
        output_dtypes=[mx.bfloat16],
    )[0]


def nax_grouped_dn_dgrad_join(dy, w_dn_t, d_ud, dn_A, m_act, alpha, plan, *, bn=128):
    rows, K = int(dy.shape[0]), int(dy.shape[1])
    N, R = int(w_dn_t.shape[1]), int(d_ud.shape[1])
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_dn_dgrad_join(
        inputs=[dy, w_dn_t, d_ud, dn_A, m_act, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)],
        output_dtypes=[mx.bfloat16],
    )[0]


def nax_grouped_up_dgrad_join(dpre_h, w_up, d_uu, up_A, alpha, plan, *, bn=128):
    rows, K = int(dpre_h.shape[0]), int(dpre_h.shape[1])
    N, R = int(w_up.shape[2]) * 4, int(d_uu.shape[1])
    bm, sg = 64, 4
    if N % bn != 0:
        bn = 64
    return _k_up_dgrad_join(
        inputs=[dpre_h, w_up, d_uu, up_A, alpha, plan.offsets, plan.counts, plan.tile_e, plan.tile_row0],
        template=[("K", K), ("N", N), ("R", R), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, plan.n_tiles, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(rows, N)],
        output_dtypes=[mx.bfloat16],
    )[0]


def nax_grouped_wgrad_rd(a: mx.array, b: mx.array, plan: CompactGroupPlan) -> mx.array:
    R, D = int(a.shape[1]), int(b.shape[1])
    bn, sg = 64, 4
    return _k_wgrad_rd(
        inputs=[a, b, plan.offsets, plan.counts],
        template=[("R", R), ("D", D), ("BN", bn), ("SG", sg)],
        grid=((D // bn) * sg * 32, plan.experts, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(plan.experts, R, D)],
        output_dtypes=[mx.float32],
    )[0]


def nax_grouped_wgrad_dr(b: mx.array, a: mx.array, plan: CompactGroupPlan) -> mx.array:
    D, R = int(b.shape[1]), int(a.shape[1])
    bm, sg = 64, 4
    return _k_wgrad_dr(
        inputs=[b, a, plan.offsets, plan.counts],
        template=[("D", D), ("R", R), ("BM", bm), ("SG", sg)],
        grid=((D // bm) * sg * 32, plan.experts, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(plan.experts, D, R)],
        output_dtypes=[mx.float32],
    )[0]


_ADAPTER_BF16_CACHE: dict[int, tuple[tuple[int, int, int, int], tuple[mx.array, mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array, mx.array]]] = {}


def clear_adapter_bf16_cache():
    _ADAPTER_BF16_CACHE.clear()


def _get_cached_adapters_bf16(layer, params) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """The four adapter factors of one layer as BF16 execution copies.

    Not kept: a layer casts its factors for its forward and again for its backward.  Kept across
    the step (as before), the casts of every layer stood on the device from the first forward to
    the last backward: 2.1 GiB at the launch shape exactly when the retained activations peak.
    The cast is exact and deterministic, so both casts are the same bytes.
    """
    return (
        params["experts.up_A"].astype(mx.bfloat16),
        params["experts.up_B"].astype(mx.bfloat16),
        params["experts.dn_A"].astype(mx.bfloat16),
        params["experts.dn_B"].astype(mx.bfloat16),
    )


class SavedNAXGroupedExpertLayer:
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

        # Down backward (FUSED dn_dgrad + d_ud @ dn_A + * m_act in ONE NAX kernel!)
        g_dn_B = nax_grouped_wgrad_dr(dy_packed, self.ud, plan)
        d_ud = mx.gather_mm(dy_packed[:, None, :], dn_B, rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
        h_act = mx.square(self.m_act)
        g_dn_A = nax_grouped_wgrad_rd(d_ud, h_act, plan)
        dpre_half = nax_grouped_dn_dgrad_join(dy_packed, w_dn_t, d_ud, dn_A, self.m_act, a_dn, plan, bn=128)
        mx.async_eval(g_dn_B, g_dn_A, dpre_half)

        # Up backward (FUSED up_dgrad + d_uu @ up_A in ONE NAX kernel!)
        g_up_B = nax_grouped_wgrad_dr(dpre_half, self.uu, plan) * 2.0
        d_uu = mx.gather_mm(dpre_half[:, None, :], up_B, rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
        g_up_A = nax_grouped_wgrad_rd(d_uu, packed_x, plan) * 2.0
        dx_packed = nax_grouped_up_dgrad_join(dpre_half, w_up, d_uu, up_A, a_up, plan, bn=128)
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
        # Clear ALL references (including self.core cycle & self.params!) so MLX immediately frees GPU memory!
        self.core = self.layer = self.params = self.h = self.beta = self.config = None
        self.normalized = self.latent = self.weights = self.plan = None
        self.m_act = self.uu = self.ud = self.y_packed = self.core_output = None
        return dh, grads


def capture_nax_grouped(layer, params, h, beta, config, *, generation=0, capacity_mode="compact"):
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
    m_act, h_act = nax_grouped_up_fused(packed, w_up, uu, up_B, a_up, plan, bn=128)
    ud = mx.gather_mm(h_act[:, None, :], dn_A.swapaxes(-1, -2), rhs_indices=plan.rhs_idx, sorted_indices=True)[:, 0, :]
    y_packed = nax_grouped_dn_fused(h_act, w_dn_t, ud, dn_B, a_dn, plan, bn=128)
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
    cache = SavedNAXGroupedExpertLayer(
        layer=layer, params=params, h=h, beta=beta, config=config,
        normalized=normalized, latent=latent, weights=weights, plan=plan,
        m_act=m_act, uu=uu, ud=ud, y_packed=y_packed, core_output=core_output,
        has_shared=has_shared,
    )
    return (delta, zero, combined), cache
