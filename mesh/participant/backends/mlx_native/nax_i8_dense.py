"""Metal 4 NAX INT8 x INT8 -> INT32 Dense Linear for Apple M5 Max (~98-112 TF/s vs ~58 TF/s BF16).

Drop-in replacement for `hybrid.linear(x, w, bias)` on large projections (M, N, K >= 512, % 128 == 0):
  - Forward:  Y = (RN(X)_row_i8 @ RN(W)_row_i8^T) * (x_s[:, None] * w_row_s[None, :])
  - Bwd dX:   dX = (SR(dY)_row_i8 @ RN(W)_col_i8) * (dy_s[:, None] * w_col_s[None, :])
  - Bwd dW:   either NAX INT8 (SR(dY)_col_i8^T @ RN(X)_col_i8) -> FP32, or exact BF16 -> FP32
  - Step-scoped weight cache keyed on `(id(w), shape)` eliminates 32x/update redundant FP32->BF16 casts
    and quantizes each dense weight matrix ONCE per 16-microbatch optimizer update.
"""
from __future__ import annotations

import mlx.core as mx

from mesh.backends.sr_seed import current_sr_seed

from .head_i8_metal import _k_dx, _k_fwd, _k_qcol
from .nax_i8_grouped import quant_i8_row

_MPP_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# Per-column symmetric INT8 quantizer with unbiased stochastic rounding for dY [M, N]
_QUANT_I8_COL_SR_SRC = r"""
uint col = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint R = (uint)R_DIM;
uint C = (uint)C_DIM;
uint seed = seed_buf[0];
float mxv = 0.0f;
for (uint r = tid; r < R; r += 256) {
    float v = abs((float)X[(ulong)r * C + col]);
    mxv = max(mxv, v);
}
float sgm = simd_max(mxv);
threadgroup float tgm[8];
if (thread_index_in_simdgroup == 0) tgm[sg_id] = sgm;
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float tg_inv;
if (tid == 0) {
    float rm = tgm[0];
    for (uint k = 1; k < 8; ++k) rm = max(rm, tgm[k]);
    S[col] = rm / 127.0f;
    tg_inv = (rm > 0.0f) ? (127.0f / rm) : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = tg_inv;
uint base_h = col * 747796405u ^ seed;
for (uint r = tid; r < R; r += 256) {
    float fv = (float)X[(ulong)r * C + col] * inv;
    uint h0 = (base_h + r * 2891336453u) * 277803737u;
    h0 ^= h0 >> 16; h0 *= 0x7feb352du;
    float u = float(h0 & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    int qv = clamp(int(floor(fv + u + 0.5f)), -127, 127);
    Q[(ulong)r * C + col] = (int8_t)qv;
}
"""

# dW: C[M=N, N=K] fp32 = (A[K=T, M=N]^T @ B[K=T, N=K]) * (Sa[m] * Sb[n])
_NAX_I8_DW_2S_SRC = r"""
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
            outT[i] = float(cT[i]) * (Sa[m0 + idx[1]] * Sb[n0 + idx[0]]);
        }
    }
    outT.store(mC);
"""

_k_qcol_sr = mx.fast.metal_kernel(
    name="dense_q_i8_col_sr",
    input_names=["X", "seed_buf"],
    output_names=["Q", "S"],
    source=_QUANT_I8_COL_SR_SRC,
)
_k_dw_2s = mx.fast.metal_kernel(
    name="dense_nax_i8_dw_2s",
    input_names=["A", "B", "Sa", "Sb"],
    output_names=["C"],
    header=_MPP_HEADER,
    source=_NAX_I8_DW_2S_SRC,
)

# Step-scoped weight quantization cache: cleared before AdamW each update.
_DENSE_I8_CACHE: dict[tuple[int, tuple[int, int]], tuple[mx.array, mx.array, mx.array]] = {}
_DENSE_SR_CTR = [1]
_DW_I8_MODE = [True]


def set_dense_dw_i8(enabled: bool):
    _DW_I8_MODE[0] = bool(enabled)


def reset_dense_sr_counter():
    _DENSE_SR_CTR[0] = 0


def clear_dense_i8_cache():
    _DENSE_I8_CACHE.clear()
    _DENSE_I8_COL_CACHE.clear()


def clear_dense_row_planes():
    """Drop the forward's planes only (a later forward product rebuilds its own)."""
    _DENSE_I8_CACHE.clear()


# The two quantized planes of a weight are built separately, each when it is first used: the
# forward reads the row plane, the backward the column plane, and the two usually see the weight
# through different array objects.  Built together (as before) the plane that was not used stayed
# an unevaluated node that kept the weight's BF16 copy alive: six bytes per weight element held
# across the step instead of two (5.7 GiB instead of 1.6 at the launch shape).  The planes
# themselves are the same kernels on the same input, so the values are unchanged.
_DENSE_I8_COL_CACHE: dict[tuple[int, tuple[int, int]], tuple[mx.array, mx.array, mx.array]] = {}


def _quant_w_row(w: mx.array):
    key = (id(w), (int(w.shape[0]), int(w.shape[1])))
    hit = _DENSE_I8_CACHE.get(key)
    if hit is not None and hit[0] is w:
        return hit[1], hit[2]
    w_bf = mx.contiguous(w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16))
    w_rq, w_rs = quant_i8_row(w_bf, sr=False)
    _DENSE_I8_CACHE[key] = (w, w_rq, w_rs)
    return w_rq, w_rs


def _quant_w_col(w: mx.array):
    key = (id(w), (int(w.shape[0]), int(w.shape[1])))
    hit = _DENSE_I8_COL_CACHE.get(key)
    if hit is not None and hit[0] is w:
        return hit[1], hit[2]
    N, K = int(w.shape[0]), int(w.shape[1])
    w_bf = mx.contiguous(w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16))
    w_cq, w_cs = _k_qcol(
        inputs=[w_bf], template=[("R_DIM", N), ("C_DIM", K)],
        grid=(K * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(N, K), (K,)], output_dtypes=[mx.int8, mx.float32],
    )
    _DENSE_I8_COL_CACHE[key] = (w, w_cq, w_cs)
    return w_cq, w_cs


def _quant_w_cached(w: mx.array):
    """Both planes of one weight (kept for callers that want the pair)."""
    w_rq, w_rs = _quant_w_row(w)
    w_cq, w_cs = _quant_w_col(w)
    return w_rq, w_rs, w_cq, w_cs


def _tile_cfg(M: int, N: int) -> tuple[int, int, int]:
    if M % 128 == 0 and N % 128 == 0 and (M // 128) * (N // 128) >= 160:
        return 128, 128, 8
    return 64, 128, 4


@mx.custom_function
def _nax_i8_matmul(x: mx.array, w: mx.array) -> mx.array:
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    x_bf = mx.contiguous(x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16))
    x_q, x_s = quant_i8_row(x_bf, sr=False)
    w_rq, w_rs = _quant_w_row(w)
    bm, bn, sg = _tile_cfg(M, N)
    return _k_fwd(
        inputs=[x_q, w_rq, x_s, w_rs],
        template=[("M", M), ("N", N), ("K", K), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((N // bn) * sg * 32, M // bm, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(M, N)], output_dtypes=[mx.bfloat16],
    )[0]


@_nax_i8_matmul.vjp
def _nax_i8_matmul_vjp(primals, cotangent, outputs):
    x, w = primals
    dy = cotangent
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    dy_bf = mx.contiguous(dy if dy.dtype == mx.bfloat16 else dy.astype(mx.bfloat16))
    x_bf = mx.contiguous(x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16))
    w_cq, w_cs = _quant_w_col(w)

    call_idx = _DENSE_SR_CTR[0]
    _DENSE_SR_CTR[0] = (call_idx + 1) & 0x7FFFFFFF
    seed_dx = current_sr_seed(call_idx, op_tag=0x601)
    dy_rq, dy_rs = quant_i8_row(dy_bf, sr=True, seed=seed_dx)
    bm, bn, sg = _tile_cfg(M, K)
    dx = _k_dx(
        inputs=[dy_rq, w_cq, dy_rs, w_cs],
        template=[("M", M), ("N", K), ("K", N), ("BM", bm), ("BN", bn), ("SG", sg)],
        grid=((K // bn) * sg * 32, M // bm, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(M, K)], output_dtypes=[mx.float32],
    )[0].astype(x.dtype)

    if _DW_I8_MODE[0]:
        seed_dw = mx.array([current_sr_seed(call_idx, op_tag=0x602)], dtype=mx.uint32)
        dy_cq, dy_cs = _k_qcol_sr(
            inputs=[dy_bf, seed_dw], template=[("R_DIM", M), ("C_DIM", N)],
            grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, N), (N,)], output_dtypes=[mx.int8, mx.float32],
        )
        x_cq, x_cs = _k_qcol(
            inputs=[x_bf], template=[("R_DIM", M), ("C_DIM", K)],
            grid=(K * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, K), (K,)], output_dtypes=[mx.int8, mx.float32],
        )
        bm2, bn2, sg2 = _tile_cfg(N, K)
        dw = _k_dw_2s(
            inputs=[dy_cq, x_cq, dy_cs, x_cs],
            template=[("M", N), ("N", K), ("K", M), ("BM", bm2), ("BN", bn2), ("SG", sg2)],
            grid=((K // bn2) * sg2 * 32, N // bm2, 1), threadgroup=(sg2 * 32, 1, 1),
            output_shapes=[(N, K)], output_dtypes=[mx.float32],
        )[0].astype(w.dtype)
    else:
        dw = (dy_bf.T @ x_bf).astype(w.dtype)
    return dx, dw


def linear_nax_i8(x: mx.array, w: mx.array, bias: mx.array | None = None) -> mx.array:
    """Drop-in replacement for `hybrid.linear` dispatching large 2D matmuls to NAX INT8."""
    if mx.default_device() == mx.gpu and x.ndim == 2 and w.ndim == 2:
        M, K = int(x.shape[0]), int(x.shape[1])
        N = int(w.shape[0])
        if M >= 512 and N >= 512 and K >= 512 and (M % 128 == 0) and (N % 128 == 0) and (K % 128 == 0):
            out = _nax_i8_matmul(x, w)
            return out if bias is None else (out + bias.astype(mx.bfloat16))
    out = x.astype(mx.bfloat16) @ w.astype(mx.bfloat16).swapaxes(-1, -2)
    return out if bias is None else (out + bias.astype(mx.bfloat16))
