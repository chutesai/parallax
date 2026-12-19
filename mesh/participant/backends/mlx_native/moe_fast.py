"""Single-launch sorted gather_qmm / gather_mm MoE core for Apple M5 Max (MLX).

Replaces ~47 per-capacity bucket subgraphs per layer with ONE sorted token
stream (M_tot = T * k, zero alignment padding):
  - Frozen 2-bit ternary up/down forward & dgrad via mx.gather_qmm(..., sorted_indices=True)
    (~57.8 TF/s on M5 Max Neural Accelerators).
  - Rank-r LoRA forward & dgrad via mx.gather_mm(..., sorted_indices=True).
  - LoRA adapter wgrads (g_up_A, g_up_B, g_dn_A, g_dn_B) via a single fused
    segmented Metal GEMM kernel reading directly from the sorted token stream.
"""
from __future__ import annotations

import mlx.core as mx

# Hardware simdgroup_bfloat8x8 segmented wgrad kernel (Apple GPU matrix units).
# For R=32 (or R=16): 1 threadgroup = 4 simdgroups = 128 threads.
# Computes out[e, n0:n0+32, 0:R] = sum_{m=offsets[e]}^{offsets[e+1]-1} A[m, n0:n0+32]^T @ B[m, 0:R].
# Bit-exact FP32 accumulation (rel-L2 = 0.000e+00 vs scalar), ~6.4x faster (2.76 ms at f=7168, r=32).
_sg_wgrad_nr = mx.fast.metal_kernel(
    name="mesh_moe_sg_wgrad_nr",
    header="#include <metal_simdgroup_matrix>\n",
    input_names=["A", "B", "offsets"],
    output_names=["out"],
    source=r"""
    uint e = threadgroup_position_in_grid.y;
    uint ntile = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup; // 0..3
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint n0 = ntile * 32;
    uint start = (uint)offsets[e];
    uint stop = (uint)offsets[e + 1];

    threadgroup bfloat As_T[32 * 32];
    threadgroup bfloat Bs[32 * R];
    threadgroup float Cs[32 * R];

    constexpr uint NTILES_R = R / 8;
    simdgroup_float8x8 acc[NTILES_R];
    for (uint j = 0; j < NTILES_R; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint m0 = start; m0 < stop; m0 += 32) {
        uint count = min(32u, stop - m0);
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint ml = idx >> 5;
            uint nl = idx & 31;
            As_T[nl * 32 + ml] = (ml < count && (n0 + nl) < N) ? A[(m0 + ml) * N + (n0 + nl)] : (bfloat)0.0f;
        }
        for (uint idx = tid; idx < 32 * R; idx += 128) {
            uint ml = idx / R;
            uint rl = idx % R;
            Bs[idx] = (ml < count) ? B[(m0 + ml) * R + rl] : (bfloat)0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0; k0 < 32; k0 += 8) {
            simdgroup_bfloat8x8 ma;
            simdgroup_load(ma, &As_T[(sg * 8) * 32 + k0], 32);
            for (uint j = 0; j < NTILES_R; ++j) {
                simdgroup_bfloat8x8 mb;
                simdgroup_load(mb, &Bs[k0 * R + j * 8], R);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < NTILES_R; ++j) {
        simdgroup_store(acc[j], &Cs[(sg * 8) * R + j * 8], R);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32 * R; idx += 128) {
        uint nl = idx / R;
        uint rl = idx % R;
        uint ng = n0 + nl;
        if (ng < N) {
            if (TRANSPOSE_OUT) out[(e * R + rl) * N + ng] = Cs[idx];
            else out[(e * N + ng) * R + rl] = Cs[idx];
        }
    }
    """,
)


def seg_wgrad(A_bf16, B_bf16, offsets_i32, E: int, *, transpose_out: bool = False):
    """Compute [E, N, R] (or [E, R, N] if transpose_out) FP32 segmented wgrad via simdgroup_matrix."""
    N = A_bf16.shape[1]
    R = B_bf16.shape[1]
    assert R % 8 == 0 and R <= 64, f"seg_wgrad requires R multiple of 8 <= 64, got {R}"
    ntiles = (N + 31) // 32
    out_shape = (E, R, N) if transpose_out else (E, N, R)
    return _sg_wgrad_nr(
        inputs=[A_bf16, B_bf16, offsets_i32],
        template=[("N", N), ("R", R), ("TRANSPOSE_OUT", int(transpose_out))],
        grid=(ntiles * 128, E, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )[0]


# Compute expert CSR offsets [E+1] on GPU from sorted expert ids [M_tot]
_sorted_offsets = mx.fast.metal_kernel(
    name="mesh_moe_sorted_offsets",
    input_names=["sorted_e"],
    output_names=["offsets"],
    source=r"""
    uint e = thread_position_in_grid.x;
    if (e > E) return;
    // Binary search for first index i in [0, M) where sorted_e[i] >= e
    uint lo = 0, hi = M;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if ((uint)sorted_e[mid] < e) lo = mid + 1;
        else hi = mid;
    }
    offsets[e] = (int)lo;
    """,
)


def compute_offsets(sorted_e_u32, E: int):
    M = sorted_e_u32.shape[0]
    return _sorted_offsets(
        inputs=[sorted_e_u32],
        template=[("E", E), ("M", M)],
        grid=(E + 1, 1, 1),
        threadgroup=(min(E + 1, 256), 1, 1),
        output_shapes=[(E + 1,)],
        output_dtypes=[mx.int32],
    )[0]


def fast_moe_core_fwd_bwd(
    x_bf16,          # [T, z] bf16
    chosen_i32,      # [T, k] int32
    weights_f32,     # [T, k] float32
    up_proj,         # TernaryProjection (with transpose_words precomputed or None)
    dn_proj,         # TernaryProjection (jit_transpose=True -> transpose2 on the fly)
    up_A, up_B, dn_A, dn_B,  # FP32 masters: [E, r, z], [E, f, r], [E, r, f], [E, z, r]
):
    """Differentiable single-launch sorted gather_qmm/gather_mm MoE core."""
    from .research_loader import load_research
    packing = load_research("packing")

    T, z = x_bf16.shape
    k = chosen_i32.shape[1]
    E, r, _ = up_A.shape
    f = up_B.shape[1]
    M_tot = T * k

    # Sort assignments by expert ID entirely on GPU (zero host sync!)
    flat_chosen = chosen_i32.reshape(-1)
    order = mx.argsort(flat_chosen)
    sorted_e = flat_chosen[order].astype(mx.uint32)
    offsets = compute_offsets(sorted_e, E)
    token_idx = (order // k).astype(mx.int32)
    w_sorted = weights_f32.reshape(-1)[order]

    # Pre-cast adapters to BF16 once per layer (transposed for gather_mm: [E, in, out])
    up_A_T = mx.swapaxes(up_A.astype(mx.bfloat16), -1, -2)  # [E, z, r]
    up_B_T = mx.swapaxes(up_B.astype(mx.bfloat16), -1, -2)  # [E, r, f]
    dn_A_T = mx.swapaxes(dn_A.astype(mx.bfloat16), -1, -2)  # [E, f, r]
    dn_B_T = mx.swapaxes(dn_B.astype(mx.bfloat16), -1, -2)  # [E, r, z]

    @mx.custom_function
    def core(x, w_f32, uA, uB, dA, dB):
        x_s = x[token_idx][:, None, :]  # [M_tot, 1, z]
        base_up = mx.gather_qmm(
            x_s, up_proj.words, up_proj.scales, up_proj.biases,
            rhs_indices=sorted_e, transpose=True, group_size=64, bits=2, sorted_indices=True,
        )
        u_up = mx.gather_mm(x_s, mx.swapaxes(uA.astype(mx.bfloat16), -1, -2), rhs_indices=sorted_e, sorted_indices=True)
        adapt_up = mx.gather_mm(u_up, mx.swapaxes(uB.astype(mx.bfloat16), -1, -2), rhs_indices=sorted_e, sorted_indices=True)
        m = mx.maximum(base_up + adapt_up, 0)  # [M_tot, 1, f] bf16
        h = mx.square(m)

        base_dn = mx.gather_qmm(
            h, dn_proj.words, dn_proj.scales, dn_proj.biases,
            rhs_indices=sorted_e, transpose=True, group_size=64, bits=2, sorted_indices=True,
        )
        u_dn = mx.gather_mm(h, mx.swapaxes(dA.astype(mx.bfloat16), -1, -2), rhs_indices=sorted_e, sorted_indices=True)
        adapt_dn = mx.gather_mm(u_dn, mx.swapaxes(dB.astype(mx.bfloat16), -1, -2), rhs_indices=sorted_e, sorted_indices=True)
        y_s = (base_dn + adapt_dn)[:, 0, :]  # [M_tot, z] bf16

        # Unsort and weighted combine in FP32
        inv_order = mx.argsort(order)
        y_tok = y_s[inv_order].reshape(T, k, z).astype(mx.float32)
        out = mx.sum(y_tok * w_f32[..., None], axis=1)  # [T, z] fp32
        return out, y_s, m, u_up, u_dn, x_s, inv_order

    @core.vjp
    def core_vjp(primals, cotangents, outputs):
        x, w_f32, uA, uB, dA, dB = primals
        dout = cotangents[0].astype(mx.float32)  # [T, z]
        _, y_s, m, u_up, u_dn, x_s, inv_order = outputs

        # Combine backward: gw and dy_sorted
        y_tok = y_s[inv_order].reshape(T, k, z).astype(mx.float32)
        gw = mx.sum(y_tok * dout[:, None, :], axis=-1)  # [T, k] fp32
        dy_s = (dout[token_idx] * w_f32.reshape(-1)[order][:, None]).astype(mx.bfloat16)  # [M_tot, z]
        dy_s3 = dy_s[:, None, :]

        # Down adapter gradients + down frozen dgrad
        dB_bf16 = dB.astype(mx.bfloat16)  # [E, z, r]
        dA_bf16 = dA.astype(mx.bfloat16)  # [E, r, f]
        uB_bf16 = uB.astype(mx.bfloat16)  # [E, f, r]
        uA_bf16 = uA.astype(mx.bfloat16)  # [E, r, z]

        g_dn_B = seg_wgrad(dy_s, u_dn[:, 0, :], offsets, E, transpose_out=False)  # [E, z, r]
        du_dn = mx.gather_mm(dy_s3, dB_bf16, rhs_indices=sorted_e, sorted_indices=True)  # [M_tot, 1, r]
        h = mx.square(m)
        g_dn_A = seg_wgrad(h[:, 0, :], du_dn[:, 0, :], offsets, E, transpose_out=True)  # [E, r, f]

        # Transpose dn.words once for all E experts (~2 ms!) -> 57.8 TF/s gather_qmm!
        if getattr(dn_proj, "transpose_words", None) is not None:
            dn_tw, dn_ts, dn_tb = dn_proj.transpose_words, dn_proj.transpose_scales, dn_proj.transpose_biases
        else:
            dn_tw = packing.transpose2(dn_proj.words)
            sh = (*dn_tw.shape[:-1], dn_tw.shape[-1] // 4)
            dn_ts = mx.broadcast_to(mx.full(sh[1:], dn_proj.alpha, mx.bfloat16), sh)
            dn_tb = mx.broadcast_to(mx.full(sh[1:], -dn_proj.alpha, mx.bfloat16), sh)

        dh_base = mx.gather_qmm(
            dy_s3, dn_tw, dn_ts, dn_tb,
            rhs_indices=sorted_e, transpose=True, group_size=64, bits=2, sorted_indices=True,
        )
        dh_adapt = mx.gather_mm(du_dn, dA_bf16, rhs_indices=sorted_e, sorted_indices=True)
        dh = dh_base + dh_adapt
        # ReLU2 derivative: 2 * m * dh (scale by 2 at end or inline)
        dpre = (dh * (m + m))  # [M_tot, 1, f] bf16

        # Up adapter gradients + up frozen dgrad
        g_up_B = seg_wgrad(dpre[:, 0, :], u_up[:, 0, :], offsets, E, transpose_out=False)  # [E, f, r]
        du_up = mx.gather_mm(dpre, uB_bf16, rhs_indices=sorted_e, sorted_indices=True)  # [M_tot, 1, r]
        g_up_A = seg_wgrad(x_s[:, 0, :], du_up[:, 0, :], offsets, E, transpose_out=True)  # [E, r, z]

        if getattr(up_proj, "transpose_words", None) is not None:
            up_tw, up_ts, up_tb = up_proj.transpose_words, up_proj.transpose_scales, up_proj.transpose_biases
        else:
            up_tw = packing.transpose2(up_proj.words)
            sh = (*up_tw.shape[:-1], up_tw.shape[-1] // 4)
            up_ts = mx.broadcast_to(mx.full(sh[1:], up_proj.alpha, mx.bfloat16), sh)
            up_tb = mx.broadcast_to(mx.full(sh[1:], -up_proj.alpha, mx.bfloat16), sh)

        dx_base = mx.gather_qmm(
            dpre, up_tw, up_ts, up_tb,
            rhs_indices=sorted_e, transpose=True, group_size=64, bits=2, sorted_indices=True,
        )
        dx_adapt = mx.gather_mm(du_up, uA_bf16, rhs_indices=sorted_e, sorted_indices=True)
        dx_s = (dx_base + dx_adapt)[:, 0, :]  # [M_tot, z] bf16
        dx = mx.sum(dx_s[inv_order].reshape(T, k, z).astype(mx.float32), axis=1).astype(x.dtype)
        return dx, gw, g_up_A, g_up_B, g_dn_A, g_dn_B

    out, *_ = core(x_bf16, weights_f32, up_A, up_B, dn_A, dn_B)
    return out
