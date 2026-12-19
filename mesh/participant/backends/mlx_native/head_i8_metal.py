"""Algebraic-Split Metal 4 NAX INT8 x INT8 -> INT32 LM Head for Apple M5 Max (~112 TF/s).

Splits the cross-entropy gradient `dlogits = P/T - (1/T) * one_hot(y)` into:
  1. Smooth non-negative probability matrix `P_i8 [T, V]` (per-row exact analytical max
     `P_i8[t, v] = SR(127 * exp(z[t, v] - z_max[t]))`, `s_p[t] = exp(z_max[t] - lse[t]) / (127 * T)`),
     which uses half the memory of BF16 dlogits (824 MB vs 1.65 GB at T=4096, V=201216).
  2. Exact target gather-subtract for dX (`-W[y] / T`) and exact FP32 target scatter-subtract
     for dW (`-h / T`), avoiding the one-hot spike that destroys naive row-wise quantization.
  3. Scale absorption for dW: `sum_t (P_i8[t, v] * s_p[t]) * h[t, d] = sum_t P_i8[t, v] * (s_p[t] * h[t, d])`,
     absorbing per-token `s_p[t]` into the 100x smaller `[T, D]` activation matrix before per-column
     INT8 quantization so all three `[4096, 201216, 2048]` GEMMs (fwd, dX, dW) run on Metal 4 NAX
     `int8 x int8 -> int32` (~105-112 TF/s vs ~63 TF/s BF16).
"""
from __future__ import annotations

import warnings

import mlx.core as mx

from mesh.backends.sr_seed import current_sr_seed

from .nax_i8_grouped import quant_i8_row

_MPP_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# Per-column symmetric INT8 quantizer for [R, C] bfloat16 (C=2048, R=201216 or 4096)
_QUANT_I8_COL_SRC = r"""
uint col = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint R = (uint)R_DIM;
uint C = (uint)C_DIM;
float mxv = 0.0f;
bool nf = false;
for (uint r = tid; r < R; r += 256) {
    float fv = (float)X[(ulong)r * C + col];
    if (!isfinite(fv)) nf = true;
    mxv = max(mxv, abs(fv));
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
    S[col] = any_nf ? NAN : (rm / 127.0f);
    tg_inv = (any_nf || rm <= 0.0f) ? 0.0f : (127.0f / rm);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = tg_inv;
for (uint r = tid; r < R; r += 256) {
    float fv = (float)X[(ulong)r * C + col] * inv;
    int qv = clamp(int(rint(fv)), -127, 127);
    Q[(ulong)r * C + col] = (int8_t)qv;
}
"""

# Scale rows of h [T, D] by s_p [T] and quantize per-column to int8 (with optional SR)
_SCALE_QUANT_COL_SRC = r"""
uint col = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint R = (uint)R_DIM;
uint C = (uint)C_DIM;
uint seed = seed_buf[0];
float mxv = 0.0f;
bool nf = false;
for (uint r = tid; r < R; r += 256) {
    float fv = (float)X[(ulong)r * C + col] * ROW_S[r];
    if (!isfinite(fv)) nf = true;
    mxv = max(mxv, abs(fv));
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
    S[col] = any_nf ? NAN : (rm / 127.0f);
    tg_inv = (any_nf || rm <= 0.0f) ? 0.0f : (127.0f / rm);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = tg_inv;
uint base_h = col * 747796405u ^ seed;
for (uint r = tid; r < R; r += 256) {
    float fv = ((float)X[(ulong)r * C + col] * ROW_S[r]) * inv;
    uint h0 = (base_h + r * 2891336453u) * 277803737u;
    h0 ^= h0 >> 16; h0 *= 0x7feb352du;
    float u = float(h0 & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    int qv = clamp(int(floor(fv + u + 0.5f)), -127, 127);
    Q[(ulong)r * C + col] = (int8_t)qv;
}
"""

# Fused Online-LSE + Smooth Algebraic-Split P_i8 CE kernel:
#   P_i8[t, v] = SR(127 * exp(z[t, v] - z_max[t])) in [0, 127]
#   P_s[t]     = exp(z_max[t] - lse[t]) / (127 * T)
_FUSED_CE_SPLIT_I8_SRC = r"""
uint row = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint V = (uint)V_DIM;
uint V4 = V >> 2;
uint seed = seed_buf[0];

const device bfloat* row_b = logits + (ulong)row * V;
const device bfloat4* row_b4 = (const device bfloat4*)row_b;
device char4* out_q4 = (device char4*)(P_q + (ulong)row * V);

float m = -INFINITY;
float s = 0.0f;
bool nf = false;
for (uint j = tid; j < V4; j += 256) {
    bfloat4 v = row_b4[j];
    float x0 = (float)v.x, x1 = (float)v.y, x2 = (float)v.z, x3 = (float)v.w;
    if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2) || !isfinite(x3)) nf = true;
    float mx4 = max(max(x0, x1), max(x2, x3));
    float nm = max(m, mx4);
    float corr = (s > 0.0f) ? exp(m - nm) : 0.0f;
    s = s * corr + exp(x0 - nm) + exp(x1 - nm) + exp(x2 - nm) + exp(x3 - nm);
    m = nm;
}
float sg_m = simd_max(m);
float sg_s = simd_sum((s > 0.0f) ? (s * exp(m - sg_m)) : 0.0f);
uint sg_nf = simd_any(nf) ? 1u : 0u;
threadgroup float tg_m[8], tg_s[8];
threadgroup uint tg_nf[8];
threadgroup float tg_rm;
if (thread_index_in_simdgroup == 0) {
    tg_m[sg_id] = sg_m;
    tg_s[sg_id] = sg_s;
    tg_nf[sg_id] = sg_nf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

int tgt = labels[row];
float inv_t = scale_buf[0];
if (tid == 0) {
    float rm = tg_m[0];
    uint any_nf = tg_nf[0];
    for (uint k = 1; k < 8; ++k) {
        rm = max(rm, tg_m[k]);
        any_nf |= tg_nf[k];
    }
    float rs = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        if (tg_s[k] > 0.0f) rs += tg_s[k] * exp(tg_m[k] - rm);
    }
    float lse = rm + log(rs);
    tg_rm = rm;
    bool valid = (tgt >= 0 && (uint)tgt < V);
    float tgt_logit = valid ? (float)row_b[tgt] : 0.0f;
    bool row_bad = (any_nf != 0u) || !isfinite(lse) || !isfinite(tgt_logit);
    row_loss[row] = row_bad ? NAN : (valid ? (lse - tgt_logit) : 0.0f);
    P_s[row] = row_bad ? NAN : (valid ? (exp(rm - lse) * (inv_t / 127.0f)) : 0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float rm = tg_rm;
uint base_h = row * 747796405u ^ seed;
for (uint j = tid; j < V4; j += 256) {
    bfloat4 v = row_b4[j];
    float4 p = float4(exp((float)v.x - rm), exp((float)v.y - rm), exp((float)v.z - rm), exp((float)v.w - rm)) * 127.0f;
    uint h0 = (base_h + j * 2891336453u) * 277803737u;
    h0 ^= h0 >> 16; h0 *= 0x7feb352du;
    uint h1 = (h0 + 0x9e3779b9u) * 0x846ca68bu;
    float u0 = float(h0 & 0xFFFFu) * (1.0f / 65536.0f);
    float u1 = float((h0 >> 16) & 0xFFFFu) * (1.0f / 65536.0f);
    float u2 = float(h1 & 0xFFFFu) * (1.0f / 65536.0f);
    float u3 = float((h1 >> 16) & 0xFFFFu) * (1.0f / 65536.0f);
    int4 qv = clamp(int4(floor(p + float4(u0, u1, u2, u3))), 0, 127);
    out_q4[j] = char4((char)qv.x, (char)qv.y, (char)qv.z, (char)qv.w);
}
"""

# Metal 4 NAX int8 x int8 -> int32 GEMMs with row/col scale epilogues:
# 1) Fwd: C[M, N] bf16 = (A[M, K] @ B[N, K]^T) * (Sa[m] * Sb[n])
_NAX_I8_FWD_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, cT);
    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            outT[i] = bfloat(float(cT[i]) * (Sa[m0 + idx[1]] * Sb[n0 + idx[0]]));
        }
    }
    outT.store(mC);
"""

# 2) dX: C[M, N] fp32 = (A[M, K] @ B[K, N]) * (Sa[m] * Sb[n])  (trans_l=false, trans_r=false)
_NAX_I8_DX_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B), dextents<int32_t, 2>(N, K));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(n0, 0);
    auto mC = tC.slice(n0, m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, cT);
    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            outT[i] = float(cT[i]) * (Sa[m0 + idx[1]] * Sb[n0 + idx[0]]);
        }
    }
    outT.store(mC);
"""

# 3) dW: C[V, D] fp32 = (P_q[T, V]^T @ Ht_q[T, D]) * Ht_s[d]  (trans_l=true, trans_r=false)
_NAX_I8_DW_SRC = r"""
    uint2 tgid = threadgroup_position_in_grid.xy;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(A), dextents<int32_t, 2>(M, K));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B), dextents<int32_t, 2>(N, K));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), true, false, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(m0, 0);
    auto mB = tB.slice(n0, 0);
    auto mC = tC.slice(n0, m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, cT);
    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            outT[i] = float(cT[i]) * Sb[n0 + idx[0]];
        }
    }
    outT.store(mC);
"""

_k_qcol = mx.fast.metal_kernel(name="head_q_i8_col", input_names=["X"], output_names=["Q", "S"], source=_QUANT_I8_COL_SRC)
_k_sqcol = mx.fast.metal_kernel(name="head_sq_i8_col", input_names=["X", "ROW_S", "seed_buf"], output_names=["Q", "S"], source=_SCALE_QUANT_COL_SRC)
_k_ce_split = mx.fast.metal_kernel(name="head_ce_split_i8", input_names=["logits", "labels", "scale_buf", "seed_buf"],
                                   output_names=["P_q", "P_s", "row_loss"], source=_FUSED_CE_SPLIT_I8_SRC)
_k_fwd = mx.fast.metal_kernel(name="head_nax_i8_fwd", input_names=["A", "B", "Sa", "Sb"], output_names=["C"], header=_MPP_HEADER, source=_NAX_I8_FWD_SRC)
_k_dx = mx.fast.metal_kernel(name="head_nax_i8_dx", input_names=["A", "B", "Sa", "Sb"], output_names=["C"], header=_MPP_HEADER, source=_NAX_I8_DX_SRC)
_k_dw = mx.fast.metal_kernel(name="head_nax_i8_dw", input_names=["A", "B", "Sb"], output_names=["C"], header=_MPP_HEADER, source=_NAX_I8_DW_SRC)

_HEAD_I8_CACHE: list[tuple | None] = [None]
_WARNED_HEAD_I8_FALLBACK: set[tuple[int, int, int]] = set()


def clear_head_i8_cache():
    _HEAD_I8_CACHE[0] = None


def _get_cached_head_i8(head: mx.array):
    key_id = id(head)
    key_sh = (int(head.shape[0]), int(head.shape[1]))
    hit = _HEAD_I8_CACHE[0]
    if hit is not None and hit[0] == key_id and hit[1] == key_sh and hit[2] is head:
        return hit[3]
    V, D = key_sh
    w_bf = head.astype(mx.bfloat16)
    w_row_q, w_row_s = quant_i8_row(w_bf, sr=False)
    w_col_q, w_col_s = _k_qcol(
        inputs=[w_bf], template=[("R_DIM", V), ("C_DIM", D)],
        grid=(D * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(V, D), (D,)], output_dtypes=[mx.int8, mx.float32],
    )
    mx.eval(w_row_q, w_row_s, w_col_q, w_col_s)
    del w_bf
    pack = (w_row_q, w_row_s, w_col_q, w_col_s)
    _HEAD_I8_CACHE[0] = (key_id, key_sh, head, pack)
    return pack


def value_and_grad(
    hidden: mx.array,
    labels: mx.array,
    head: mx.array,
    chunk_size: int = 4096,
    *,
    allow_fallback: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Drop-in replacement for `head_configurable.value_and_grad` using Algebraic-Split NAX INT8."""
    T, D = int(hidden.shape[0]), int(hidden.shape[1])
    V = int(head.shape[0])
    if T % 128 != 0 or V % 128 != 0 or D % 128 != 0:
        if not allow_fallback:
            raise ValueError(
                f"head_i8_metal requires T, V, D divisible by 128 (got T={T}, V={V}, D={D}); "
                "pass allow_fallback=True to fall back to head_fast_metal with a warning"
            )
        sig = (T, V, D)
        if sig not in _WARNED_HEAD_I8_FALLBACK:
            _WARNED_HEAD_I8_FALLBACK.add(sig)
            warnings.warn(
                f"head_i8_metal falling back to head_fast_metal for shape T={T}, V={V}, D={D}.",
                RuntimeWarning,
                stacklevel=2,
            )
        from . import head_fast_metal
        return head_fast_metal.value_and_grad(hidden, labels, head, chunk_size=chunk_size)

    w_row_q, w_row_s, w_col_q, w_col_s = _get_cached_head_i8(head)
    h_bf = mx.contiguous(hidden if hidden.dtype == mx.bfloat16 else hidden.astype(mx.bfloat16))
    labels_i32 = mx.contiguous(labels if labels.dtype == mx.int32 else labels.astype(mx.int32))
    inv_t = 1.0 / float(T)
    scale_buf = mx.array([inv_t], dtype=mx.float32)
    seed_ce = mx.array([current_sr_seed(-1, op_tag=0x501)], dtype=mx.uint32)
    seed_dw = mx.array([current_sr_seed(-1, op_tag=0x502)], dtype=mx.uint32)

    # 1. Fwd logits @ ~112 TF/s
    h_q, h_s = quant_i8_row(h_bf, sr=False)
    logits = _k_fwd(
        inputs=[h_q, w_row_q, h_s, w_row_s],
        template=[("M", T), ("N", V), ("K", D), ("BM", 128), ("BN", 128), ("SG", 8)],
        grid=((V // 128) * 8 * 32, T // 128, 1), threadgroup=(8 * 32, 1, 1),
        output_shapes=[(T, V)], output_dtypes=[mx.bfloat16],
    )[0]

    # 2. Fused Online-LSE + Smooth SR P_i8 (824 MB instead of 1.65 GB BF16!)
    p_q, p_s, row_loss = _k_ce_split(
        inputs=[logits, labels_i32, scale_buf, seed_ce],
        template=[("V_DIM", V)],
        grid=(256, T, 1), threadgroup=(256, 1, 1),
        output_shapes=[(T, V), (T,), (T,)], output_dtypes=[mx.int8, mx.float32, mx.float32],
    )
    mx.eval(p_q, p_s, row_loss)
    del logits

    # 3. Algebraic-Split dX = P_i8 @ W_col_i8 - inv_T * W[labels]
    dx_smooth = _k_dx(
        inputs=[p_q, w_col_q, p_s, w_col_s],
        template=[("M", T), ("N", D), ("K", V), ("BM", 64), ("BN", 128), ("SG", 4)],
        grid=((D // 128) * 4 * 32, T // 64, 1), threadgroup=(4 * 32, 1, 1),
        output_shapes=[(T, D)], output_dtypes=[mx.float32],
    )[0]
    valid_m = ((labels_i32 >= 0) & (labels_i32 < V)).astype(mx.float32)[:, None]
    safe_lbl = mx.clip(labels_i32, 0, V - 1)
    dx = (dx_smooth - head[safe_lbl].astype(mx.float32) * (inv_t * valid_m)).astype(hidden.dtype)

    # 4. Algebraic-Split dW = P_i8^T @ (s_p * h)_i8 - inv_T * scatter_add(labels, h)
    ht_q, ht_s = _k_sqcol(
        inputs=[h_bf, p_s, seed_dw],
        template=[("R_DIM", T), ("C_DIM", D)],
        grid=(D * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(T, D), (D,)], output_dtypes=[mx.int8, mx.float32],
    )
    dw_smooth = _k_dw(
        inputs=[p_q, ht_q, ht_s],
        template=[("M", V), ("N", D), ("K", T), ("BM", 128), ("BN", 128), ("SG", 8)],
        grid=((D // 128) * 8 * 32, V // 128, 1), threadgroup=(8 * 32, 1, 1),
        output_shapes=[(V, D)], output_dtypes=[mx.float32],
    )[0]
    dw = dw_smooth.at[safe_lbl].add(-h_bf.astype(mx.float32) * (inv_t * valid_m))
    loss = mx.sum(row_loss) * inv_t
    mx.eval(loss, dx, dw)
    del p_q, p_s, row_loss, dx_smooth, dw_smooth
    return loss, dx, dw
