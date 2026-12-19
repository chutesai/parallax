"""Single-launch SM121 grouped NVFP4 x 2-bit in-register ternary MoE layer for Spark GB10 (v3).

Eliminates:
  - 96-bucket per-expert Python loop + CUTLASS pair8/F11 + forward cache + transpose banks
  - BOTH `_compact_dispatch_fwd` launches & `[rows, D]` `x_pack` buffers (direct L2-resident gather!)
  - `_grouped_expand_add_kernel` (fused directly into `up_dgrad` LoRA epilogue!)
  - `146.6 MB` `coord_part` write/read & `t2_reduce_coords_r_kernel` (direct L2-resident FP32 atomicAdd!)
  - `sqrtf` & 47% of `h_saved` traffic/VRAM (optional MXFP8 `m_pos` = E4M3FN + per-16 `ue8m0`!)
"""
from __future__ import annotations

import os
import types
import torch
import triton
import triton.language as tl

from mesh.backends.sr_seed import current_sr_seed

from .t2_nvfp4_grouped import (
    build_group_map_nosync,
    quantize_nvfp4_linear,
    t2_nvfp4_dn_dgrad_join,
    t2_nvfp4_grouped_gemm,
    t2_nvfp4_grouped_wgrad_dc_db,
)

_ORDERED_REDUCTIONS: bool = False


def set_ordered_reductions(enabled: bool) -> None:
    """Toggle deterministic ordered reductions vs FP32 atomicAdd in grouped MoE."""
    global _ORDERED_REDUCTIONS
    _ORDERED_REDUCTIONS = bool(enabled)


def is_ordered_reductions() -> bool:
    """Return True when grouped MoE uses deterministic ordered reductions."""
    return bool(_ORDERED_REDUCTIONS)


# ==============================================================================
# 1) Compact Unpadded Routing Kernels (combine / combine_bwd / dispatch_bwd)
# ==============================================================================
@triton.jit
def _compact_combine_fwd(Y, W, IDX, OUT, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    tok = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = tok.to(tl.int64) * K
    for k in range(K):
        row = tl.load(IDX + base + k).to(tl.int64)
        wt = tl.load(W + base + k)
        val = tl.load(Y + row * D + d, mask=d < D, other=0).to(tl.float32)
        acc += val * wt
    tl.store(OUT + tok.to(tl.int64) * D + d, acc.to(tl.bfloat16), mask=d < D)


@triton.jit
def _compact_combine_bwd(Y, DOUT, W, IDX, DY, DW, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    assign = tl.program_id(0)
    tok = assign // K
    row = tl.load(IDX + assign).to(tl.int64)
    wt = tl.load(W + assign)
    d = tl.arange(0, BLOCK)
    m = d < D
    g = tl.load(DOUT + tok.to(tl.int64) * D + d, mask=m, other=0).to(tl.float32)
    yv = tl.load(Y + row * D + d, mask=m, other=0).to(tl.float32)
    tl.store(DY + row * D + d, (g * wt).to(tl.bfloat16), mask=m)
    tl.store(DW + assign, tl.sum(g * yv, axis=0))


@triton.jit
def _compact_dispatch_bwd(DX_PACK, IDX, DX_OUT, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    tok = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = tok.to(tl.int64) * K
    for k in range(K):
        row = tl.load(IDX + base + k).to(tl.int64)
        acc += tl.load(DX_PACK + row * D + d, mask=d < D, other=0).to(tl.float32)
    tl.store(DX_OUT + tok.to(tl.int64) * D + d, acc.to(tl.bfloat16), mask=d < D)


# ==============================================================================
# 2) Single-Launch Grouped Rank-R Narrow Adapter Kernels (with direct L2 gather!)
# ==============================================================================
@triton.jit
def _grouped_compress_gather_kernel(
    X, ROWS_TOK, A_W, OFFSETS, COUNTS, TILE_ENDS, Z_OUT,
    E_TOTAL, D: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    """Z_OUT[row, R] = X[ROWS_TOK[row], D] @ A_W[e, R, D]^T in 1 launch (zero x_pack buffer!)."""
    gtile = tl.program_id(0)
    total_tiles = tl.load(TILE_ENDS + E_TOTAL - 1)
    if gtile >= total_tiles:
        return
    lo = 0
    hi = E_TOTAL
    for _ in range(8):
        mid = (lo + hi) >> 1
        te = tl.load(TILE_ENDS + mid)
        lo = tl.where(gtile < te, lo, mid + 1)
        hi = tl.where(gtile < te, mid, hi)
    e = lo
    prev = tl.where(e > 0, tl.load(TILE_ENDS + tl.maximum(e - 1, 0)), 0)
    mt = gtile - prev
    off = tl.load(OFFSETS + e)
    cnt = tl.load(COUNTS + e)
    row0 = mt * BM
    rm = row0 + tl.arange(0, BM)
    rmask = rm < cnt
    rr = tl.arange(0, R)

    tok_ids = tl.load(ROWS_TOK + (off + rm), mask=rmask, other=0).to(tl.int64)
    acc = tl.zeros((BM, R), dtype=tl.float32)
    x_base = X + tok_ids[:, None] * D
    a_base = A_W + e.to(tl.int64) * R * D + rr[None, :].to(tl.int64) * D
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        xv = tl.load(x_base + kk[None, :], mask=rmask[:, None], other=0)
        av = tl.load(a_base + kk[:, None])
        acc += tl.dot(xv, av)
    tl.store(Z_OUT + (off + rm[:, None]).to(tl.int64) * R + rr[None, :], acc.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _grouped_dzd_kernel(
    DY, DN_B, OFFSETS, COUNTS, TILE_ENDS, DZD_OUT,
    E_TOTAL, D: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    """DZD_OUT[row, R] = DY[row, D] @ DN_B[e, D, R] in 1 launch."""
    gtile = tl.program_id(0)
    total_tiles = tl.load(TILE_ENDS + E_TOTAL - 1)
    if gtile >= total_tiles:
        return
    lo = 0
    hi = E_TOTAL
    for _ in range(8):
        mid = (lo + hi) >> 1
        te = tl.load(TILE_ENDS + mid)
        lo = tl.where(gtile < te, lo, mid + 1)
        hi = tl.where(gtile < te, mid, hi)
    e = lo
    prev = tl.where(e > 0, tl.load(TILE_ENDS + tl.maximum(e - 1, 0)), 0)
    mt = gtile - prev
    off = tl.load(OFFSETS + e)
    cnt = tl.load(COUNTS + e)
    row0 = mt * BM
    rm = row0 + tl.arange(0, BM)
    rmask = rm < cnt
    rr = tl.arange(0, R)

    acc = tl.zeros((BM, R), dtype=tl.float32)
    dy_base = DY + (off + rm[:, None]).to(tl.int64) * D
    b_base = DN_B + e.to(tl.int64) * D * R + rr[None, :]
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        dyv = tl.load(dy_base + kk[None, :], mask=rmask[:, None], other=0)
        bv = tl.load(b_base + kk[:, None].to(tl.int64) * R)
        acc += tl.dot(dyv, bv)
    tl.store(DZD_OUT + (off + rm[:, None]).to(tl.int64) * R + rr[None, :], acc.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _grouped_wgrad_narrow_kernel(
    Z, X, ROWS_TOK, OFFSETS, COUNTS, G_OUT,
    D: tl.constexpr, R: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    TRANS_OUT: tl.constexpr, ACCUM: tl.constexpr, GATHER_X: tl.constexpr,
):
    """Zero-atomic 1-launch grouped narrow wgrad (optional direct gather of X[ROWS_TOK[row], :]):
       TRANS_OUT=False: G_OUT[e, R, D] += Z[off:off+cnt, R]^T @ X[src, D]   (for up_A)
       TRANS_OUT=True:  G_OUT[e, D, R] += X[src, D]^T @ Z[off:off+cnt, R]   (for dn_B)
    """
    nt = tl.program_id(0)
    e = tl.program_id(1)
    off = tl.load(OFFSETS + e)
    cnt = tl.load(COUNTS + e)
    cn = nt * BN + tl.arange(0, BN)
    rr = tl.arange(0, R)
    acc = tl.zeros((R, BN), dtype=tl.float32)
    for r0 in range(0, cnt, BM):
        rm = r0 + tl.arange(0, BM)
        rmask = rm < cnt
        zv = tl.load(Z + (off + rm[:, None]).to(tl.int64) * R + rr[None, :], mask=rmask[:, None], other=0)
        if GATHER_X:
            tok_ids = tl.load(ROWS_TOK + (off + rm), mask=rmask, other=0).to(tl.int64)
            xv = tl.load(X + tok_ids[:, None] * D + cn[None, :], mask=rmask[:, None], other=0)
        else:
            xv = tl.load(X + (off + rm[:, None]).to(tl.int64) * D + cn[None, :], mask=rmask[:, None], other=0)
        acc += tl.dot(tl.trans(zv), xv)
    if TRANS_OUT:
        ptr = G_OUT + e.to(tl.int64) * D * R + cn[:, None].to(tl.int64) * R + rr[None, :]
        val = tl.trans(acc)
    else:
        ptr = G_OUT + e.to(tl.int64) * R * D + rr[:, None].to(tl.int64) * D + cn[None, :]
        val = acc
    if ACCUM:
        val = val + tl.load(ptr)
    tl.store(ptr, val)


def _acquire_direct_grad(param: torch.nn.Parameter):
    """Allocate zeroed param.grad if None and return (grad, accum_bool)."""
    if param.grad is None:
        param.grad = torch.zeros_like(param)
        return param.grad, False
    return param.grad, True


class _GroupedT2NVFP4Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, up_A, up_B, dn_A, dn_B, chosen,
                bank_up, bank_dn, alpha_up, alpha_dn, step_id, layer_ref):
        T, D = x.shape
        k = chosen.shape[1]
        E = int(bank_up.shape[0])
        f = int(bank_up.shape[2])
        R = int(up_A.shape[1])
        rows = T * k
        save_m_fp8 = bool(getattr(layer_ref, "_grouped_save_m_fp8", True))

        # Zero-host-sync compact routing plan
        flat = chosen.reshape(-1)
        order = torch.argsort(flat, stable=True)
        rows_tok = (order // k).to(torch.int32).contiguous()
        inv = torch.empty_like(order, dtype=torch.int32)
        inv[order] = torch.arange(rows, device=x.device, dtype=torch.int32)
        idx_map = inv.view(T, k).contiguous()
        counts = torch.bincount(flat, minlength=E)
        gmap = build_group_map_nosync(counts, rows, block_m=64)
        active, offsets, counts_i64, tile_ends, max_tiles = gmap

        # Step-scoped BF16 adapter casts (cached by parameter _version -> 1 cast per step!)
        up_A_bf, up_A_t_bf, up_B_bf, dn_A_bf, dn_B_bf = _get_cached_bf16_adapters(
            layer_ref, up_A, up_B, dn_A, dn_B
        )

        # 1) Direct L2-gathered zu = x[rows_tok] @ up_A^T  (1 launch, ZERO x_pack buffer!)
        zu = torch.empty((rows, R), device=x.device, dtype=torch.bfloat16)
        _grouped_compress_gather_kernel[(max_tiles,)](
            x, rows_tok, up_A_bf, offsets, counts_i64, tile_ends, zu, E, D, R, 64, 64, num_warps=4
        )

        # 2) Direct L2-gathered NVFP4 quantize x[rows_tok] -> (xq, xs, x_tpair) (NaN-propagating!)
        xq, xs, x_tpair = quantize_nvfp4_linear(x, sr=False, auto_tscale=False, rows_tok=rows_tok)

        # 3) Fused up_fwd + LoRA + ReLU^2 + NVFP4 quant(hq, hs) + zd (ordered or L2-atomic) + (FP8 m_pos OR BF16 h)!
        use_coord_atomic = not _ORDERED_REDUCTIONS
        h_tpair = torch.ones((2,), device=x.device, dtype=torch.float32)
        saved_act, hq, hs, zd = t2_nvfp4_grouped_gemm(
            xq, xs, bank_up, False, gmap, f,
            alpha=alpha_up, tscale_pair=x_tpair, lora=(zu, up_B_bf), next_first=dn_A_bf,
            write_h=(2 if save_m_fp8 else 1), coord_atomic=use_coord_atomic,
            out_tscale_pair=h_tpair,
        )
        del xq, xs, x_tpair

        # 4) Fused dn_fwd + LoRA (propagates any nonfinite from up_fwd via h_tpair!)
        y_pack = t2_nvfp4_grouped_gemm(
            hq, hs, bank_dn, False, gmap, D,
            alpha=alpha_dn, tscale_pair=h_tpair, lora=(zd, dn_B_bf),
        )
        del hq, hs, h_tpair

        # 5) Compact combine -> [T, D] bf16
        out = torch.empty((T, D), device=x.device, dtype=torch.bfloat16)
        _compact_combine_fwd[(T, triton.cdiv(D, 1024))](y_pack, weights, idx_map, out, D, k, 1024, num_warps=8)

        if save_m_fp8:
            m_q, m_s = saved_act
            ctx.save_for_backward(x, weights, m_q, m_s, y_pack, zu, zd, rows_tok, idx_map,
                                  active, offsets, counts_i64, tile_ends)
        else:
            ctx.save_for_backward(x, weights, saved_act, y_pack, zu, zd, rows_tok, idx_map,
                                  active, offsets, counts_i64, tile_ends)
        ctx.save_m_fp8 = save_m_fp8
        ctx.params = (up_A, up_B, dn_A, dn_B)
        ctx.banks = (bank_up, bank_dn, alpha_up, alpha_dn)
        ctx.meta = (T, D, f, R, E, k, max_tiles, int(step_id))
        ctx.layer_ref = layer_ref
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        if ctx.save_m_fp8:
            (x, weights, m_q, m_s, y_pack, zu, zd, rows_tok, idx_map,
             active, offsets, counts_i64, tile_ends) = ctx.saved_tensors
            h_saved = None
        else:
            (x, weights, h_saved, y_pack, zu, zd, rows_tok, idx_map,
             active, offsets, counts_i64, tile_ends) = ctx.saved_tensors
            m_q = m_s = None
        up_A, up_B, dn_A, dn_B = ctx.params
        bank_up, bank_dn, alpha_up, alpha_dn = ctx.banks
        T, D, f, R, E, k, max_tiles, step_id = ctx.meta
        rows = T * k
        gmap = (active, offsets, counts_i64, tile_ends, max_tiles)

        up_A_bf, up_A_t_bf, up_B_bf, dn_A_bf, dn_B_bf = _get_cached_bf16_adapters(
            ctx.layer_ref, up_A, up_B, dn_A, dn_B
        )

        # 1) Combine backward -> dy_pack [rows, D] bf16 + dw [T, k] fp32
        dy_pack = torch.empty((rows, D), device=x.device, dtype=torch.bfloat16)
        dw = torch.empty_like(weights)
        _compact_combine_bwd[(rows,)](
            y_pack, grad_out.contiguous(), weights, idx_map, dy_pack, dw, D, k, triton.next_power_of_2(D), num_warps=4
        )
        del y_pack

        # 2) dzd = dy_pack @ dn_B  AND  dn_B.grad += dy_pack^T @ zd (zero-atomic direct .grad!)
        dzd = torch.empty((rows, R), device=x.device, dtype=torch.bfloat16)
        _grouped_dzd_kernel[(max_tiles,)](
            dy_pack, dn_B_bf, offsets, counts_i64, tile_ends, dzd, E, D, R, 64, 64, num_warps=4
        )
        if dn_B.requires_grad:
            g_dd, acc_dd = _acquire_direct_grad(dn_B)
            _grouped_wgrad_narrow_kernel[(D // 64, E)](
                zd, dy_pack, rows_tok, offsets, counts_i64, g_dd, D, R, 64, 64, True, acc_dd, False, num_warps=4
            )
        del zd

        # 3) SR-NVFP4 quantize dy_pack with device-side auto pow2 tscale (restart-reproducible SR seed)
        ordinal = int(ctx.layer_ref._grouped_ordinal)
        seed_dn = current_sr_seed(ordinal, op_tag=1)
        dyq, dys, dytp = quantize_nvfp4_linear(dy_pack, sr=True, seed=seed_dn, auto_tscale=True)
        del dy_pack

        # 4) Lean 0-spill 2-CTA/SM FUSED dn_dgrad + join + SR-NVFP4(dp) + L2-atomic dzu
        # Dynamic device-side dp_tscale scaled by per-layer max(alpha_dn) to avoid ue4m3 saturation
        # on trained per-expert alphas while staying zero-host-sync on the hot path.
        dp_tscale = float(getattr(ctx.layer_ref, "_grouped_dp_tscale", -0.25))
        seed_up = current_sr_seed(ordinal, op_tag=2)
        use_coord_atomic = not _ORDERED_REDUCTIONS
        dp_q, dp_s, dzu = t2_nvfp4_dn_dgrad_join(
            dyq, dys, bank_dn, gmap, f,
            alpha=alpha_dn, tscale_pair=dytp,
            h_saved=h_saved, m_saved_q=m_q, m_saved_s=m_s,
            dzd=dzd, dn_A=dn_A_bf, zu=zu, up_B=up_B_bf,
            dp_tscale=dp_tscale, sr_seed=seed_up, with_wgrad=False, coord_atomic=use_coord_atomic,
            out_tscale_pair=dytp,
        )
        del dyq, dys

        # 5) Zero-atomic direct .grad grouped wgrad for dn_A (dc) and up_B (db) with independent accum flags
        if dn_A.requires_grad or up_B.requires_grad:
            g_dc, acc_dc = _acquire_direct_grad(dn_A) if dn_A.requires_grad else (None, False)
            g_db, acc_db = _acquire_direct_grad(up_B) if up_B.requires_grad else (None, False)
            t2_nvfp4_grouped_wgrad_dc_db(
                h_saved, dp_q, dp_s, dzd, zu, gmap, g_dc, g_db,
                dp_tscale=dp_tscale, accum_dc=acc_dc, accum_db=acc_db,
                m_saved_q=m_q, m_saved_s=m_s, tscale_pair=dytp,
            )
        del h_saved, m_q, m_s, dzd, zu

        # 6) FUSED up_dgrad + dzu @ up_A in ONE launch (eliminates _grouped_expand_add_kernel!)
        dx_pack = t2_nvfp4_grouped_gemm(
            dp_q, dp_s, bank_up, True, gmap, D,
            alpha=alpha_up, tscale_pair=dytp, scalar_alpha=(1.0 / (-dp_tscale)),
            lora=(dzu, up_A_t_bf),
        )
        del dp_q, dp_s, dytp

        # 7) Direct L2-gathered up_A.grad += dzu^T @ x[rows_tok] (ZERO re-dispatch, ZERO x_pack buffer!)
        if up_A.requires_grad:
            g_da, acc_da = _acquire_direct_grad(up_A)
            _grouped_wgrad_narrow_kernel[(D // 64, E)](
                dzu, x, rows_tok, offsets, counts_i64, g_da, D, R, 64, 64, False, acc_da, True, num_warps=4
            )
        del dzu

        # 8) Compact dispatch backward -> dx [T, D]
        dx = torch.empty((T, D), device=x.device, dtype=torch.bfloat16)
        _compact_dispatch_bwd[(T, triton.cdiv(D, 1024))](dx_pack, idx_map, dx, D, k, 1024, num_warps=8)
        del dx_pack

        return dx, dw, None, None, None, None, None, None, None, None, None, None, None


def _get_cached_bf16_adapters(layer_ref, up_A, up_B, dn_A, dn_B):
    key = (up_A._version, up_B._version, dn_A._version, dn_B._version)
    cache = getattr(layer_ref, "_grouped_bf16_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    up_A_bf = up_A.detach().bfloat16().contiguous()
    casts = (
        up_A_bf,
        up_A_bf.transpose(1, 2).contiguous(),  # [E, D, R] for fused up_dgrad LoRA epilogue!
        up_B.detach().bfloat16().contiguous(),
        dn_A.detach().bfloat16().contiguous(),
        dn_B.detach().bfloat16().contiguous(),
    )
    layer_ref._grouped_bf16_cache = (key, casts)
    return casts


def install_grouped_t2_nvfp4(packed_layer, bank_up: torch.Tensor, bank_dn: torch.Tensor,
                             alpha_up: torch.Tensor, alpha_dn: torch.Tensor, ordinal: int = 0,
                             save_m_fp8: bool | None = None):
    """Install single-launch SM121 grouped NVFP4 x 2-bit ternary execution on a packed MoE layer."""
    packed_layer._grouped_bank_up = bank_up.contiguous()
    packed_layer._grouped_bank_dn = bank_dn.contiguous()
    packed_layer._grouped_alpha_up = alpha_up.float().contiguous()
    packed_layer._grouped_alpha_dn = alpha_dn.float().contiguous()
    max_alpha_dn = float(alpha_dn.detach().abs().max().item()) if alpha_dn.numel() > 0 else 1.0
    packed_layer._grouped_dp_tscale = -0.25 / max(1.0, max_alpha_dn)
    packed_layer._grouped_ordinal = int(ordinal)
    packed_layer._grouped_bf16_cache = None
    if save_m_fp8 is None:
        save_m_fp8 = os.environ.get("MESH_T2_SAVE_M_FP8", "1") != "0"
    packed_layer._grouped_save_m_fp8 = bool(save_m_fp8)
    packed_layer._sr_kernel_installed = True

    def forward(self, x, chosen, weights, step=0, plan=None):
        chosen = chosen.contiguous()
        weights = weights.contiguous()
        return _GroupedT2NVFP4Function.apply(
            x.contiguous(), weights,
            self.up_A, self.up_B, self.dn_A, self.dn_B,
            chosen,
            self._grouped_bank_up, self._grouped_bank_dn,
            self._grouped_alpha_up, self._grouped_alpha_dn,
            step, self,
        )

    packed_layer.forward = types.MethodType(forward, packed_layer)
    return packed_layer
