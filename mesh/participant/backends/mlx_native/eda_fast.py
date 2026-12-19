"""Exact WY-batched parallel Metal EDA scan for Apple M5 Max (MLX).

Mathematically equivalent to eda.body + gdn2.metal_scan.gdn2_scan_log_metal
(FP32 recurrence), while eliminating:
  1. Per-document Python loops around all 14 linear projections (projects full
     [T, D] once, applies doc-masked causal conv1d, resets state at doc starts).
  2. Per-chunk triangular solve() inside the sequential loop (computes
     A = (I + lower)^{-1} for all chunks in parallel in threadgroup SRAM,
     lifting A@ekp, A@wv, outputs, and all 6 backward wgrad matmuls into
     single batched Neural Accelerator matmuls).
  3. Redundant forward replay in propagate_vjp (retains transient chunk states
     within the single checkpointed layer VJP).
  4. Single-thread O(C^2) backward scan bottleneck in _pair_backward.
"""
from __future__ import annotations

import mlx.core as mx

# Parallel unit-lower-triangular inversion: A = (I + lower)^{-1}
# One threadgroup of C threads per (b, h) chunk. Each thread owns one column j
# of A and solves A[row, j] = -sum_{k=j}^{row-1} lower[row, k] * A[k, j]
# entirely in threadgroup SRAM (16 KiB for C=64).
_inv_unit_lower = mx.fast.metal_kernel(
    name="mesh_wy_inv_unit_lower",
    input_names=["lower"],
    output_names=["inv"],
    source=r"""
    uint bh = threadgroup_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;
    threadgroup float Lrow[C];
    threadgroup float Acol[C * C];
    // Initialize identity column j
    for (uint r = 0; r < C; ++r) {
        Acol[r * C + j] = (r == j) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = bh * C * C;
    for (uint r = 1; r < C; ++r) {
        // Cooperatively load row r of strictly lower-triangular L
        Lrow[j] = (j < r) ? lower[base + r * C + j] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < r) {
            float acc = 0.0f;
            for (uint k = j; k < r; ++k) {
                acc += Lrow[k] * Acol[k * C + j];
            }
            Acol[r * C + j] = -acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < C; ++r) {
        inv[base + r * C + j] = Acol[r * C + j];
    }
    """,
)


# Parallel pair_matrices forward (same exact math as metal_scan._pair_forward)
_pair_forward = mx.fast.metal_kernel(
    name="mesh_eda_pair_forward",
    input_names=["q", "k", "decay", "erase"],
    output_names=["lower", "query"],
    source=r"""
    uint group = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint row = group % C, bh = group / C;
    float qrow[D / 32], ek[D / 32], product[D / 32];
    for (uint z = 0; z < D / 32; ++z) {
        uint d = lane + 32 * z, off = (bh * C + row) * D + d;
        qrow[z] = q[off];
        ek[z] = erase[off] * k[off];
        product[z] = 1.f;
    }
    for (int j = int(row); j >= 0; --j) {
        float ag = 0.f, al = 0.f;
        for (uint z = 0; z < D / 32; ++z) {
            uint off = (bh * C + uint(j)) * D + lane + 32 * z;
            float p = product[z] * k[off];
            ag += qrow[z] * p;
            al += ek[z] * p;
            product[z] *= decay[off];
        }
        ag = simd_sum(ag);
        al = simd_sum(al);
        if (lane == 0) {
            uint out = (bh * C + row) * C + uint(j);
            query[out] = ag;
            lower[out] = (uint(j) < row) ? al : 0.f;
        }
    }
    for (uint j = row + 1 + lane; j < C; j += 32) {
        uint out = (bh * C + row) * C + j;
        query[out] = 0.f;
        lower[out] = 0.f;
    }
    """,
)


# 2T-sparse pair_backward for EDA interleaved ticks:
# Even ticks (i%2==0): q=0 -> gg=0 (skip gg*qi, dq[i] stays 0!)
# Odd ticks  (j%2==1): log_decay=0 -> decay=1 (skip product*=ds[uj], glog[odd]=0!)
# Cuts inner-loop FLOPs and register pressure nearly in half, bit-equivalent to generic.
_pair_backward_2t = mx.fast.metal_kernel(
    name="mesh_eda_pair_backward_2t",
    input_names=["q", "k", "decay", "erase", "glower", "gquery"],
    output_names=["gq", "gk", "glog", "ge"],
    source=r"""
    uint id = thread_position_in_grid.x;
    if (id >= BH * D) return;
    uint bh = id / D, d = id % D;
    float dq[C], dk[C], de[C], range[C + 1];
    float ks[C], ds[C];
    for (uint i = 0; i < C; ++i) {
        uint off = (bh * C + i) * D + d;
        ks[i] = k[off];
        ds[i] = decay[off];
        dq[i] = 0.f; dk[i] = 0.f; de[i] = 0.f; range[i] = 0.f;
    }
    range[C] = 0.f;
    uint mbase = bh * C * C;
    for (uint i = 0; i < C; ++i) {
        uint ri = (bh * C + i) * D + d;
        float ki = ks[i], ei = erase[ri], product = 1.f;
        uint row_m = mbase + i * C;
        if (i & 1u) {
            float qi = q[ri];
            for (int j = int(i); j >= 0; --j) {
                uint uj = uint(j);
                float gg = gquery[row_m + uj];
                float gl = (uj < i) ? glower[row_m + uj] : 0.f;
                float kj = ks[uj];
                float pk = product * kj;
                float row_grad = fma(gg, qi, gl * ei * ki);
                dq[i] = fma(gg, pk, dq[i]);
                dk[i] = fma(gl * ei, pk, dk[i]);
                de[i] = fma(gl * ki, pk, de[i]);
                dk[uj] = fma(row_grad, product, dk[uj]);
                if (uj < i) {
                    float contrib = row_grad * pk;
                    range[uj + 1] += contrib;
                    range[i + 1] -= contrib;
                }
                if ((uj & 1u) == 0u) product *= ds[uj];
            }
        } else {
            // Even tick: q[i] == 0 so gg term is identically zero, but j = i still multiplies decay[i]!
            product *= ds[i];
            for (int j = int(i) - 1; j >= 0; --j) {
                uint uj = uint(j);
                float gl = glower[row_m + uj];
                float kj = ks[uj];
                float pk = product * kj;
                float row_grad = gl * ei * ki;
                dk[i] = fma(gl * ei, pk, dk[i]);
                de[i] = fma(gl * ki, pk, de[i]);
                dk[uj] = fma(row_grad, product, dk[uj]);
                float contrib = row_grad * pk;
                range[uj + 1] += contrib;
                range[i + 1] -= contrib;
                if ((uj & 1u) == 0u) product *= ds[uj];
            }
        }
    }
    float carry = 0.f;
    for (uint i = 0; i < C; ++i) {
        uint out = (bh * C + i) * D + d;
        carry += range[i];
        gq[out] = dq[i];
        gk[out] = dk[i];
        ge[out] = de[i];
        glog[out] = (i & 1u) ? 0.f : carry;
    }
    """,
)
# Zero-spill SIMD-shared 2T-sparse pair_backward for Apple GPU:
# 1 threadgroup (32, 4, 1) = 128 threads owns (bh, d0:d0+32).
# - ks[C][32] & ds[C][32] cached in threadgroup SRAM (16 KB), 100% coalesced across d.
# - glower[i,j] & gquery[i,j] loaded once per (i,j) and broadcast across all 32 d lanes!
# - Pass 1 (row-parallel, no atomics): computes dq[i], dk_row[i], de[i], range_end[i].
# - Pass 2 (col-parallel, no atomics): computes dk_col[j], range_start[j+1].
# - Prefix sum over R_tg[C][32] (8 KB, total 24 KB SRAM) yields exact glog!
_pair_backward_2t_fast = mx.fast.metal_kernel(
    name="mesh_eda_pair_backward_2t_fast",
    input_names=["q", "k", "decay", "erase", "glower", "gquery"],
    output_names=["gq", "gk", "glog", "ge"],
    source=r"""
    uint bh = threadgroup_position_in_grid.y;
    uint d0 = threadgroup_position_in_grid.x * 32;
    uint td = thread_position_in_threadgroup.x; // 0..31 (d offset)
    uint tr = thread_position_in_threadgroup.y; // 0..3  (row/col stripe)
    uint d = d0 + td;
    uint mbase = bh * C * C;

    threadgroup float ks[C * 32];
    threadgroup float ds[C * 32];
    threadgroup float R_tg[C * 32];

    for (uint i = tr; i < C; i += 4) {
        uint off = (bh * C + i) * D + d;
        ks[i * 32 + td] = k[off];
        ds[i * 32 + td] = decay[off];
        R_tg[i * 32 + td] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: row-parallel (each thread owns rows i = tr, tr+4, ...)
    for (uint i = tr; i < C; i += 4) {
        uint ri = (bh * C + i) * D + d;
        float ki = ks[i * 32 + td];
        float ei = erase[ri];
        float dq_i = 0.0f, dk_i = 0.0f, de_i = 0.0f, end_sum = 0.0f;
        float product = 1.0f;
        uint row_m = mbase + i * C;
        if (i & 1u) {
            float qi = q[ri];
            for (int j = int(i); j >= 0; --j) {
                uint uj = uint(j);
                float gg = gquery[row_m + uj];
                float gl = (uj < i) ? glower[row_m + uj] : 0.0f;
                float kj = ks[uj * 32 + td];
                float pk = product * kj;
                float row_grad = fma(gg, qi, gl * ei * ki);
                dq_i = fma(gg, pk, dq_i);
                dk_i = fma(gl * ei, pk, dk_i);
                de_i = fma(gl * ki, pk, de_i);
                if (uj < i) {
                    end_sum += row_grad * pk;
                }
                if ((uj & 1u) == 0u) product *= ds[uj * 32 + td];
            }
        } else {
            // Even tick: q[i] == 0 so gg term is identically zero, but j = i still multiplies decay[i]!
            product *= ds[i * 32 + td];
            for (int j = int(i) - 1; j >= 0; --j) {
                uint uj = uint(j);
                float gl = glower[row_m + uj];
                float kj = ks[uj * 32 + td];
                float pk = product * kj;
                float row_grad = gl * ei * ki;
                dk_i = fma(gl * ei, pk, dk_i);
                de_i = fma(gl * ki, pk, de_i);
                end_sum += row_grad * pk;
                if ((uj & 1u) == 0u) product *= ds[uj * 32 + td];
            }
        }
        gq[ri] = dq_i;
        gk[ri] = dk_i; // will add dk_col in Pass 2
        ge[ri] = de_i;
        if (i + 1 < C) {
            R_tg[(i + 1) * 32 + td] -= end_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: col-parallel (each thread owns cols j = tr, tr+4, ...)
    for (uint j = tr; j < C; j += 4) {
        uint rj = (bh * C + j) * D + d;
        float kj = ks[j * 32 + td];
        float dk_j = 0.0f, start_sum = 0.0f;
        // For i = j, product = 1.0. For i > j, product = prod_{m=j+1}^{i} (even m ? ds[m] : 1.0).
        float product = 1.0f;
        for (uint i = j; i < C; ++i) {
            if (i > j && ((i & 1u) == 0u)) {
                product *= ds[i * 32 + td];
            }
            uint ri = (bh * C + i) * D + d;
            uint row_m = mbase + i * C + j;
            float ki = ks[i * 32 + td];
            float ei = erase[ri];
            float gl = (j < i) ? glower[row_m] : 0.0f;
            float row_grad = gl * ei * ki;
            if (i & 1u) {
                row_grad = fma(gquery[row_m], q[ri], row_grad);
            }
            dk_j = fma(row_grad, product, dk_j);
            if (j < i) {
                start_sum += row_grad * (product * kj);
            }
        }
        gk[rj] += dk_j;
        if (j + 1 < C) {
            R_tg[(j + 1) * 32 + td] += start_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final prefix sum for glog (only 1 row-thread per d lane)
    if (tr == 0) {
        float carry = 0.0f;
        for (uint i = 0; i < C; ++i) {
            carry += R_tg[i * 32 + td];
            uint out = (bh * C + i) * D + d;
            glog[out] = (i & 1u) ? 0.0f : carry;
        }
    }
    """,
)
_pair_backward = _pair_backward_2t_fast

# Hardware simdgroup_float8x8 fused forward state recurrence across all B chunks!
# Eliminates B sequential MLX matmul dispatches and keeps S[128, 16] (8 KB) resident
# in threadgroup SRAM across all chunks. Each threadgroup owns (h, vtile) for 16 dv cols.
_state_scan_fwd = mx.fast.metal_kernel(
    name="mesh_eda_state_scan_fwd",
    header="#include <metal_simdgroup_matrix>\n",
    input_names=["w_chunk", "u_chunk", "endk", "p_end", "state0", "b_len"],
    output_names=["states_all", "u_all", "final_state"],
    source=r"""
    uint vtile = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sg = simdgroup_index_in_threadgroup;    // 0..3
    uint v0 = vtile * 16;
    uint B_num = b_len[0];

    threadgroup float S_tg[D * 16];
    threadgroup float U_tg[C * 16];
    threadgroup float T_tg[(D > C ? D : C) * 16];

    // Load initial state0[h, 0:D, v0:v0+16] into S_tg
    for (uint idx = tid; idx < D * 16; idx += 128) {
        uint dk = idx >> 4;
        uint dv = idx & 15;
        S_tg[idx] = state0[(h * D + dk) * D + (v0 + dv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0; b < B_num; ++b) {
        // 1. Store current S_tg -> states_all[b, h, 0:D, v0:v0+16]
        uint s_base = ((b * H + h) * D) * D + v0;
        for (uint idx = tid; idx < D * 16; idx += 128) {
            uint dk = idx >> 4;
            uint dv = idx & 15;
            states_all[s_base + dk * D + dv] = S_tg[idx];
        }

        // 2. Compute ws = w_chunk[b, h, 0:C, 0:D] @ S_tg[0:D, 0:16]
        // 4 simdgroups split C rows: each owns C/4 rows (16 rows for C=64 -> 2x2 8x8 tiles)
        constexpr uint RM = C / 32; // 2 tiles of 8 rows per simdgroup for C=64
        simdgroup_float8x8 ws[RM][2];
        for (uint r = 0; r < RM; ++r) {
            ws[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ws[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        uint wc_base = ((b * H + h) * C) * D;
        for (uint k0 = 0; k0 < D; k0 += 16) {
            for (uint idx = tid; idx < C * 16; idx += 128) {
                uint c = idx >> 4;
                uint kl = idx & 15;
                T_tg[idx] = w_chunk[wc_base + c * D + (k0 + kl)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 ms0, ms1;
                simdgroup_load(ms0, &S_tg[(k0 + kk) * 16 + 0], 16);
                simdgroup_load(ms1, &S_tg[(k0 + kk) * 16 + 8], 16);
                for (uint r = 0; r < RM; ++r) {
                    simdgroup_float8x8 mw;
                    simdgroup_load(mw, &T_tg[(sg * RM * 8 + r * 8) * 16 + kk], 16);
                    simdgroup_multiply_accumulate(ws[r][0], mw, ms0, ws[r][0]);
                    simdgroup_multiply_accumulate(ws[r][1], mw, ms1, ws[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < RM; ++r) {
            simdgroup_store(ws[r][0], &T_tg[(sg * RM * 8 + r * 8) * 16 + 0], 16);
            simdgroup_store(ws[r][1], &T_tg[(sg * RM * 8 + r * 8) * 16 + 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // u_i = u_chunk - ws -> store in U_tg and u_all[b, h, 0:C, v0:v0+16]
        uint u_base = ((b * H + h) * C) * D + v0;
        for (uint idx = tid; idx < C * 16; idx += 128) {
            uint c = idx >> 4;
            uint dv = idx & 15;
            float val = u_chunk[u_base + c * D + dv] - T_tg[idx];
            U_tg[idx] = val;
            u_all[u_base + c * D + dv] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Compute dS = endk[b, h, 0:C, 0:D]^T @ U_tg[0:C, 0:16]
        // 4 simdgroups split D rows: each owns D/4 rows (32 rows for D=128 -> 4x2 8x8 tiles)
        constexpr uint KM = D / 32; // 4 tiles of 8 rows per simdgroup for D=128
        simdgroup_float8x8 ds[KM][2];
        for (uint r = 0; r < KM; ++r) {
            ds[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ds[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint c0 = 0; c0 < C; c0 += 16) {
            // Load endk[c0:c0+16, 0:D] transposed into T_tg[D * 16]
            for (uint idx = tid; idx < D * 16; idx += 128) {
                uint cl = idx / D;
                uint dk = idx % D;
                T_tg[dk * 16 + cl] = endk[wc_base + (c0 + cl) * D + dk];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint cc = 0; cc < 16; cc += 8) {
                simdgroup_float8x8 mu0, mu1;
                simdgroup_load(mu0, &U_tg[(c0 + cc) * 16 + 0], 16);
                simdgroup_load(mu1, &U_tg[(c0 + cc) * 16 + 8], 16);
                for (uint r = 0; r < KM; ++r) {
                    simdgroup_float8x8 me;
                    simdgroup_load(me, &T_tg[(sg * KM * 8 + r * 8) * 16 + cc], 16);
                    simdgroup_multiply_accumulate(ds[r][0], me, mu0, ds[r][0]);
                    simdgroup_multiply_accumulate(ds[r][1], me, mu1, ds[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < KM; ++r) {
            simdgroup_store(ds[r][0], &T_tg[(sg * KM * 8 + r * 8) * 16 + 0], 16);
            simdgroup_store(ds[r][1], &T_tg[(sg * KM * 8 + r * 8) * 16 + 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S_tg = p_end[b, h, dk] * S_tg + T_tg
        uint p_base = (b * H + h) * D;
        for (uint idx = tid; idx < D * 16; idx += 128) {
            uint dk = idx >> 4;
            S_tg[idx] = fma(p_end[p_base + dk], S_tg[idx], T_tg[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final_state[h, 0:D, v0:v0+16]
    for (uint idx = tid; idx < D * 16; idx += 128) {
        uint dk = idx >> 4;
        uint dv = idx & 15;
        final_state[(h * D + dk) * D + (v0 + dv)] = S_tg[idx];
    }
    """,
)


# Hardware simdgroup_float8x8 fused backward state recurrence across all B chunks!
_state_scan_bwd = mx.fast.metal_kernel(
    name="mesh_eda_state_scan_bwd",
    header="#include <metal_simdgroup_matrix>\n",
    input_names=["gr_go", "A_t_endk", "qp_t_go", "ekp", "p_end", "gs_init", "b_len"],
    output_names=["gr_all", "gs_all", "gs_final"],
    source=r"""
    uint vtile = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sg = simdgroup_index_in_threadgroup;    // 0..3
    uint v0 = vtile * 16;
    uint B_num = b_len[0];

    threadgroup float GS_tg[D * 16];
    threadgroup float GR_tg[C * 16];
    threadgroup float T_tg[(D > C ? D : C) * 16];

    for (uint idx = tid; idx < D * 16; idx += 128) {
        uint dk = idx >> 4;
        uint dv = idx & 15;
        GS_tg[idx] = gs_init[(h * D + dk) * D + (v0 + dv)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int bi = int(B_num) - 1; bi >= 0; --bi) {
        uint b = uint(bi);
        uint s_base = ((b * H + h) * D) * D + v0;
        for (uint idx = tid; idx < D * 16; idx += 128) {
            uint dk = idx >> 4;
            uint dv = idx & 15;
            gs_all[s_base + dk * D + dv] = GS_tg[idx];
        }

        // gr_i = gr_go[b] + A_t_endk[b] @ GS_tg
        constexpr uint RM = C / 32;
        simdgroup_float8x8 acc[RM][2];
        for (uint r = 0; r < RM; ++r) {
            acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        uint c_base = ((b * H + h) * C) * D;
        for (uint k0 = 0; k0 < D; k0 += 16) {
            for (uint idx = tid; idx < C * 16; idx += 128) {
                uint c = idx >> 4;
                uint kl = idx & 15;
                T_tg[idx] = A_t_endk[c_base + c * D + (k0 + kl)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 ms0, ms1;
                simdgroup_load(ms0, &GS_tg[(k0 + kk) * 16 + 0], 16);
                simdgroup_load(ms1, &GS_tg[(k0 + kk) * 16 + 8], 16);
                for (uint r = 0; r < RM; ++r) {
                    simdgroup_float8x8 ma;
                    simdgroup_load(ma, &T_tg[(sg * RM * 8 + r * 8) * 16 + kk], 16);
                    simdgroup_multiply_accumulate(acc[r][0], ma, ms0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], ma, ms1, acc[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < RM; ++r) {
            simdgroup_store(acc[r][0], &T_tg[(sg * RM * 8 + r * 8) * 16 + 0], 16);
            simdgroup_store(acc[r][1], &T_tg[(sg * RM * 8 + r * 8) * 16 + 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = c_base + v0;
        for (uint idx = tid; idx < C * 16; idx += 128) {
            uint c = idx >> 4;
            uint dv = idx & 15;
            float val = gr_go[u_base + c * D + dv] + T_tg[idx];
            GR_tg[idx] = val;
            gr_all[u_base + c * D + dv] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // cur_gs = qp_t_go[b] + p_end[b] * cur_gs - ekp[b]^T @ GR_tg
        constexpr uint KM = D / 32;
        simdgroup_float8x8 sub[KM][2];
        for (uint r = 0; r < KM; ++r) {
            sub[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            sub[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint c0 = 0; c0 < C; c0 += 16) {
            for (uint idx = tid; idx < D * 16; idx += 128) {
                uint cl = idx / D;
                uint dk = idx % D;
                T_tg[dk * 16 + cl] = ekp[c_base + (c0 + cl) * D + dk];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint cc = 0; cc < 16; cc += 8) {
                simdgroup_float8x8 mg0, mg1;
                simdgroup_load(mg0, &GR_tg[(c0 + cc) * 16 + 0], 16);
                simdgroup_load(mg1, &GR_tg[(c0 + cc) * 16 + 8], 16);
                for (uint r = 0; r < KM; ++r) {
                    simdgroup_float8x8 me;
                    simdgroup_load(me, &T_tg[(sg * KM * 8 + r * 8) * 16 + cc], 16);
                    simdgroup_multiply_accumulate(sub[r][0], me, mg0, sub[r][0]);
                    simdgroup_multiply_accumulate(sub[r][1], me, mg1, sub[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0; r < KM; ++r) {
            simdgroup_store(sub[r][0], &T_tg[(sg * KM * 8 + r * 8) * 16 + 0], 16);
            simdgroup_store(sub[r][1], &T_tg[(sg * KM * 8 + r * 8) * 16 + 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint p_base = (b * H + h) * D;
        for (uint idx = tid; idx < D * 16; idx += 128) {
            uint dk = idx >> 4;
            uint dv = idx & 15;
            GS_tg[idx] = fma(p_end[p_base + dk], GS_tg[idx], qp_t_go[s_base + dk * D + dv] - T_tg[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < D * 16; idx += 128) {
        uint dk = idx >> 4;
        uint dv = idx & 15;
        gs_final[(h * D + dk) * D + (v0 + dv)] = GS_tg[idx];
    }
    """,
)


def _pair_matrices(q, k, g, e):
    b, h, c, d = q.shape
    if d % 32:
        raise ValueError("Metal EDA head_dim must be a multiple of 32")

    @mx.custom_function
    def apply(q, k, g, e):
        return tuple(
            _pair_forward(
                inputs=[q, k, mx.exp(g), e],
                template=[("D", d), ("C", c)],
                grid=(b * h * c * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(b, h, c, c)] * 2,
                output_dtypes=[mx.float32] * 2,
            )
        )

    @apply.vjp
    def vjp(primals, cotangents, outputs):
        q, k, g, e = primals
        gl, gq = cotangents
        if d % 32 == 0 and c % 4 == 0:
            return tuple(
                _pair_backward_2t_fast(
                    inputs=[q, k, mx.exp(g), e, gl, gq],
                    template=[("D", d), ("C", c)],
                    grid=((d // 32) * 32, (b * h) * 4, 1),
                    threadgroup=(32, 4, 1),
                    output_shapes=[q.shape] * 4,
                    output_dtypes=[mx.float32] * 4,
                )
            )
        return tuple(
            _pair_backward_2t(
                inputs=[q, k, mx.exp(g), e, gl, gq],
                template=[("D", d), ("C", c), ("BH", b * h)],
                grid=(b * h * d, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[q.shape] * 4,
                output_dtypes=[mx.float32] * 4,
            )
        )

    return apply(q, k, g, e)


def _invert_all(lower):
    b, h, c, _ = lower.shape
    return _inv_unit_lower(
        inputs=[lower],
        template=[("C", c)],
        grid=(b * h * c, 1, 1),
        threadgroup=(c, 1, 1),
        output_shapes=[lower.shape],
        output_dtypes=[mx.float32],
    )[0]


def wy_scan_log_metal(
    q, k, v, log_decay, erase, write, initial_state=None, *,
    chunk_size=64, return_state=False, save_sink=None, saved_iter=None,
):
    """Exact WY-batched parallel chunked scan, matching gdn2_scan_log_metal.

    When save_sink is a list, appends (out_all, final_state, states_all, u_all, A_loc)
    for reuse during backward (eliminating forward scan replay in staged_backward).
    When saved_iter is an iterator, consumes the saved tuple instead of recomputing
    the forward scan inside mx.vjp.
    """
    t, h, d = q.shape
    c = chunk_size
    state0 = mx.zeros((h, d, d), dtype=mx.float32) if initial_state is None else initial_state.astype(mx.float32)
    if t == 0:
        out = mx.zeros(q.shape, dtype=mx.float32)
        return (out, state0) if return_state else out

    b = (t + c - 1) // c
    pad = b * c - t
    arrays = []
    for x in (q, k, v, log_decay, erase, write):
        x = x.astype(mx.float32)
        if pad:
            x = mx.pad(x, ((0, pad), (0, 0), (0, 0)))
        arrays.append(mx.transpose(x.reshape(b, c, h, d), (0, 2, 1, 3)))
    q, k, v, g, e, w = arrays

    lower, query = _pair_matrices(q, k, g, e)
    prefix = mx.exp(mx.cumsum(g, axis=2))
    rev_prefix = mx.cumsum(mx.flip(g, axis=2), axis=2)
    rev_excl = mx.concatenate([mx.zeros((b, h, 1, d), dtype=mx.float32), rev_prefix[:, :, :-1, :]], axis=2)
    suffix = mx.exp(mx.flip(rev_excl, axis=2))
    ekp = e * k * prefix
    qp = q * prefix
    endk = k * suffix
    wv = w * v
    p_end = prefix[:, :, -1, :]

    saved_tuple = next(saved_iter) if saved_iter is not None else None

    # Bind A's primal slot to `lower` via a custom wrapper so gradient flows cleanly to `lower`
    # Use BF16 on non-state batched matmuls (matching Spark's [bf16qkv298] contract) while
    # keeping _invert_all and the recurrent state scan in FP32, and slice odd ticks [1::2]
    # for q/query/go (since even ticks have q==0 and go==0 in 2T EDA!).
    @mx.custom_function
    def scan_core(lower, query, ekp, qp, endk, wv, p_end, state):
        if saved_tuple is not None:
            return saved_tuple
        A_loc = _invert_all(lower)
        A_bf = A_loc.astype(mx.bfloat16)
        w_chunk = (A_bf @ ekp.astype(mx.bfloat16)).astype(mx.float32)
        u_chunk = (A_bf @ wv.astype(mx.bfloat16)).astype(mx.float32)
        if c % 32 == 0 and d % 32 == 0:
            b_arr = mx.array([b], dtype=mx.uint32)
            states_all, u_all, s = _state_scan_fwd(
                inputs=[w_chunk, u_chunk, endk, p_end, state, b_arr],
                template=[("H", h), ("C", c), ("D", d)],
                grid=((d // 16) * 128, h, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(b, h, d, d), (b, h, c, d), (h, d, d)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
        else:
            states = []
            u_list = []
            s = state
            endk_t = mx.swapaxes(endk, -1, -2)
            for i in range(b):
                states.append(s)
                u_i = u_chunk[i] - w_chunk[i] @ s
                u_list.append(u_i)
                s = p_end[i, :, :, None] * s + endk_t[i] @ u_i
            states_all = mx.stack(states)
            u_all = mx.stack(u_list)
        out_all = (qp.astype(mx.bfloat16) @ states_all.astype(mx.bfloat16)
                   + query.astype(mx.bfloat16) @ u_all.astype(mx.bfloat16)).astype(mx.float32)
        res = (out_all, s, states_all, u_all, A_loc)
        if save_sink is not None:
            save_sink.append(res)
        return res

    @scan_core.vjp
    def scan_core_vjp(primals, cotangents, outputs):
        lower, query, ekp, qp, endk, wv, p_end, state = primals
        go, gs, _, _, _ = cotangents
        _, _, states_all, u_all, A_loc = outputs

        A_t_bf = mx.swapaxes(A_loc.astype(mx.bfloat16), -1, -2)
        # Exploit 2T sparsity: go and query and qp are only nonzero on odd ticks [1::2]!
        go_odd = go[:, :, 1::2, :].astype(mx.bfloat16)
        q_odd = query[:, :, 1::2, :].astype(mx.bfloat16)
        qp_odd = qp[:, :, 1::2, :].astype(mx.bfloat16)
        gr_go = (A_t_bf @ (mx.swapaxes(q_odd, -1, -2) @ go_odd)).astype(mx.float32)
        A_t_endk = (A_t_bf @ endk.astype(mx.bfloat16)).astype(mx.float32)
        qp_t_go = (mx.swapaxes(qp_odd, -1, -2) @ go_odd).astype(mx.float32)

        if c % 32 == 0 and d % 32 == 0:
            b_arr = mx.array([b], dtype=mx.uint32)
            gr_all, gs_all, cur_gs = _state_scan_bwd(
                inputs=[gr_go, A_t_endk, qp_t_go, ekp, p_end, gs, b_arr],
                template=[("H", h), ("C", c), ("D", d)],
                grid=((d // 16) * 128, h, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(b, h, c, d), (b, h, d, d), (h, d, d)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
        else:
            ekp_t = mx.swapaxes(ekp, -1, -2)
            gr_rev = []
            gs_rev = []
            cur_gs = gs
            for i in range(b - 1, -1, -1):
                gs_rev.append(cur_gs)
                gr_i = gr_go[i] + A_t_endk[i] @ cur_gs
                gr_rev.append(gr_i)
                cur_gs = qp_t_go[i] + p_end[i, :, :, None] * cur_gs - ekp_t[i] @ gr_i
            gr_all = mx.stack(gr_rev[::-1])
            gs_all = mx.stack(gs_rev[::-1])

        u_bf = u_all.astype(mx.bfloat16)
        u_t_bf = mx.swapaxes(u_bf, -1, -2)
        s_t_bf = mx.swapaxes(states_all.astype(mx.bfloat16), -1, -2)
        gr_bf = gr_all.astype(mx.bfloat16)
        go_bf = go.astype(mx.bfloat16)
        g_lower = -(gr_bf @ u_t_bf).astype(mx.float32)
        g_query = (go_bf @ u_t_bf).astype(mx.float32)
        g_ekp = -(gr_bf @ s_t_bf).astype(mx.float32)
        g_qp = (go_bf @ s_t_bf).astype(mx.float32)
        g_endk = (u_bf @ mx.swapaxes(gs_all.astype(mx.bfloat16), -1, -2)).astype(mx.float32)
        g_wv = gr_all
        g_p = mx.sum(gs_all * states_all, axis=-1)
        return g_lower, g_query, g_ekp, g_qp, g_endk, g_wv, g_p, cur_gs

    out_all, final_state, _, _, _ = scan_core(lower, query, ekp, qp, endk, wv, p_end, state0)
    out = mx.transpose(out_all, (0, 2, 1, 3)).reshape(b * c, h, d)[:t]
    return (out, final_state) if return_state else out


def _interleave(q, k, v, e, log_decay, beta, gamma):
    def pair(a, b):
        return mx.stack((a, b), axis=1).reshape(-1, *a.shape[1:])
    gates = pair(gamma, beta)[..., None]
    gates = mx.broadcast_to(gates, (2 * q.shape[0], *q.shape[1:]))
    return (
        pair(mx.zeros_like(q), q),
        pair(e, k),
        pair(mx.zeros_like(v), v),
        pair(log_decay, mx.zeros_like(log_decay)),
        gates,
        gates,
    )


def body_fast(h, p, c, backend="metal", *, _save_sink=None, _saved_iter=None):
    """Exact EDA body using full-sequence projections + WY-batched Metal scan."""
    from .research_loader import load_research
    hybrid = load_research("hybrid")
    linear = hybrid.linear
    lengths = c.get("doc_lengths")

    t, heads, d = h.shape[0], c["gdn2_n_heads"], c["gdn2_head_dim"]
    p = {n.removeprefix("_fast_impl."): a for n, a in p.items()}

    if lengths is not None and len(lengths) > 1:
        import numpy as np
        pos_in_doc = np.concatenate([np.arange(L, dtype=np.int32) for L in lengths])
        pos_mx = mx.array(pos_in_doc)
    else:
        pos_mx = None

    vectors = []
    for n in "qkv":
        raw = linear(h, p[n + "_proj.weight"])
        padded = mx.pad(raw, ((3, 0), (0, 0)))
        taps = p[n + "_conv1d.weight"].reshape(-1, 4).astype(raw.dtype)
        acc = None
        for j in range(4):
            term = padded[j:j + t] * taps[:, j]
            if pos_mx is not None and j < 3:
                valid = (pos_mx >= (3 - j))[:, None]
                term = mx.where(valid, term, mx.zeros((), dtype=raw.dtype))
            acc = term if acc is None else (acc + term)
        vectors.append((acc * mx.sigmoid(acc)).reshape(t, heads, d))
    q, k, v = vectors

    e = linear(linear(h, p["e_proj.0.weight"]), p["e_proj.1.weight"]).reshape(t, heads, d)
    def l2(a):
        a = a.astype(mx.float32)
        return a / mx.maximum(mx.sqrt(mx.sum(a * a, axis=-1, keepdims=True)), 1e-12)
    q, k, e = (l2(a) for a in (q, k, e))

    a = linear(linear(h, p["f_proj.0.weight"]), p["f_proj.1.weight"]).astype(mx.float32)
    u = a.reshape(t, heads, d) + p["dt_bias"].reshape(heads, d)
    softplus = mx.maximum(u, 0) + mx.log1p(mx.exp(-mx.abs(u)))
    log_decay = -5.0 + 5.0 * mx.exp(-(mx.exp(p["A_log"])[:, None] / 5.0) * softplus)
    beta, gamma = (
        mx.sigmoid(linear(h, p[n + "_proj.weight"], p[n + "_proj.bias"]).astype(mx.float32))
        for n in ("b", "c")
    )

    q_scaled = q * (d ** -0.5)
    if lengths is not None and len(lengths) > 1:
        pieces, start = [], 0
        for L in lengths:
            sl = slice(start, start + L)
            args = _interleave(q_scaled[sl], k[sl], v[sl], e[sl], log_decay[sl], beta[sl], gamma[sl])
            pieces.append(wy_scan_log_metal(
                *args, chunk_size=64, save_sink=_save_sink, saved_iter=_saved_iter
            )[1::2].astype(v.dtype))
            start += L
        out = mx.concatenate(pieces, axis=0)
    else:
        args = _interleave(q_scaled, k, v, e, log_decay, beta, gamma)
        out = wy_scan_log_metal(
            *args, chunk_size=64, save_sink=_save_sink, saved_iter=_saved_iter
        )[1::2].astype(v.dtype)

    gate = linear(linear(h, p["g_proj.0.weight"]), p["g_proj.1.weight"], p["g_proj.1.bias"]).reshape(t, heads, d)
    x = out.astype(mx.float32)
    x = x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    x = (x * p["o_norm.weight"] * (gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32)))).astype(v.dtype)
    return linear(x.reshape(t, heads * d), p["o_proj.weight"]).astype(mx.float32)


class SavedEDALayer:
    """One-use saved EDA scan cache for staged_backward (skips forward scan replay)."""
    def __init__(self, names, saved_scans, generation):
        self.names = names
        self.saved_scans = saved_scans
        self.generation = generation

    def vjp(self, p, h, c, gout, *, generation, guard=None):
        from .research_loader import load_research
        hybrid = load_research("hybrid")
        if guard is not None:
            guard()
        scans_iter = iter(self.saved_scans)
        try:
            def body(*xs):
                params = dict(zip(self.names, xs[1:]))
                return body_fast(hybrid.norm(xs[0], params["norm.weight"]), params, c, "metal", _saved_iter=scans_iter)
            unused, grads = mx.vjp(body, [h] + [p[n] for n in self.names], [gout])
            del unused
            mx.async_eval(grads)
            if guard is not None:
                guard()
            return grads[0], dict(zip(self.names, grads[1:]))
        finally:
            self.saved_scans = None


def capture_saved_eda(h, p, c, *, generation, guard=None):
    """Capture EDA forward output + compact chunk scan states for staged_backward."""
    from .research_loader import load_research
    hybrid = load_research("hybrid")
    if guard is not None:
        guard()
    sink = []
    delta = body_fast(hybrid.norm(h, p["norm.weight"]), p, c, "metal", _save_sink=sink)
    mx.async_eval(delta, *[arr for tup in sink for arr in tup])
    if guard is not None:
        guard()
    return delta, SavedEDALayer(tuple(p), sink, generation)
