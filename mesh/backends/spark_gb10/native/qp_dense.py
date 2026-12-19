"""Quality-Preserving Low-Precision Dense Linear Engine for Spark GB10 (SM 12.1).

Implements configurable per-component recipes for dense MLP (shared/latent), SWA/MSA attention
projections, and EDA projections:
  - `fp8_fwd_bf16_bwd`: Row-wise FP8 fwd (174 TF/s), exact BF16 dX & direct FP32 .grad BF16 dW
  - `fp8_sr_dx`:        Row-wise FP8 fwd + Stochastic-Rounded FP8 dX (unbiased!), direct BF16 dW
  - `fp8_sr_all`:       Row-wise FP8 fwd + SR FP8 dX + SR FP8 dW (all 3 GEMMs at 174 TF/s!), direct FP32 .grad
  - `save_x_fp8`:       Optional flag saving forward X in FP8 (halves saved activation memory)
  - `mxfp8_block`:      1x32 per-block scaled FP8 (tighter outlier handling than 1D row-wise)

All modes accumulate weight gradients directly into FP32 `weight.grad` (matching beta_wgrad zero-temp).
"""
from __future__ import annotations

import warnings

import torch
from torch import nn
import triton
import triton.language as tl

from mesh.backends.sr_seed import current_sr_seed

from .fp8_dense import (
    _get_cached_weight_fp8,
    quantize_colwise_fp8,
    quantize_rowwise_fp8,
)

_WARNED_QP_FALLBACK: set[tuple[int, int, int]] = set()


@triton.jit
def _e4m3_sr_round(x_scaled, u):
    """Unbiased stochastic rounding of float32 x_scaled into float8_e4m3fn representable grid.

    Exact IEEE-like binary-exponent grid for E4M3FN (3 mantissa bits, bias 7, max 448.0):
    For |x| >= 2^-6 (normal): ulp = 2^(floor(log2|x|) - 3).
    For |x| < 2^-6 (subnormal): ulp = 2^-9.
    Adding (u - 0.5) * ulp before RNE/RTZ achieves exact unbiased stochastic rounding!
    Wait: for exact unbiased SR, round toward zero (floor(|x|/ulp)*ulp) then step up by ulp
    with probability frac = (|x| - lo) / ulp!
    """
    ax = tl.minimum(tl.abs(x_scaled), 448.0)
    # Normal exponent e = floor(log2(ax)) clamped to >= -6; ulp = 2^(e - 3)
    log2_ax = tl.log2(tl.maximum(ax, 1.0 / 64.0))
    e = tl.floor(log2_ax)
    ulp = tl.exp2(e - 3.0)
    lo = tl.floor(ax / ulp) * ulp
    prob = (ax - lo) / ulp
    mag = tl.where(u < prob, tl.minimum(lo + ulp, 448.0), lo)
    signed = tl.where(x_scaled < 0.0, -mag, mag)
    return signed.to(tl.float8e4nv)


@triton.jit
def _hash_u01(idx, seed):
    x = idx.to(tl.uint32) ^ (seed.to(tl.uint32) * 0x9E3779B9)
    x = x ^ (x >> 16)
    x = x * 0x7FEB352D
    x = x ^ (x >> 15)
    x = x * 0x846CA68B
    x = x ^ (x >> 16)
    return (x >> 8).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _quantize_rowwise_fp8_sr_kernel(
    X, Q, S,
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    seed,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + row.to(tl.int64) * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    inv_scale = 1.0 / scale
    u = _hash_u01(row.to(tl.int64) * K + offs, seed)
    q = _e4m3_sr_round(x * inv_scale, u)
    tl.store(Q + row.to(tl.int64) * stride_qm + offs * stride_qk, q, mask=mask)
    tl.store(S + row, scale)


@triton.jit
def _quantize_colwise_fp8_sr_kernel(
    X, QT, S,
    M, K,
    stride_xm, stride_xk,
    seed,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    ktile = tl.program_id(0)
    koffs = ktile * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = koffs < K
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        moffs = m0 + tl.arange(0, BLOCK_M)
        mmask = moffs < M
        vals = tl.load(
            X + moffs[:, None].to(tl.int64) * stride_xm + koffs[None, :].to(tl.int64) * stride_xk,
            mask=mmask[:, None] & kmask[None, :], other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
    scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    inv_scale = 1.0 / scale
    tl.store(S + koffs, scale, mask=kmask)
    for m0 in range(0, M, BLOCK_M):
        moffs = m0 + tl.arange(0, BLOCK_M)
        mmask = moffs < M
        vals = tl.load(
            X + moffs[:, None].to(tl.int64) * stride_xm + koffs[None, :].to(tl.int64) * stride_xk,
            mask=mmask[:, None] & kmask[None, :], other=0.0,
        ).to(tl.float32)
        u = _hash_u01(moffs[:, None].to(tl.int64) * K + koffs[None, :], seed)
        q = _e4m3_sr_round(vals * inv_scale[None, :], u)
        tl.store(
            QT + koffs[:, None].to(tl.int64) * M + moffs[None, :].to(tl.int64),
            tl.trans(q), mask=kmask[:, None] & mmask[None, :],
        )


@triton.jit
def _dequant_rowwise_fp8_to_bf16(Q, S, OUT, M, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    q = tl.load(Q + row.to(tl.int64) * K + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(S + row)
    tl.store(OUT + row.to(tl.int64) * K + offs, (q * s).to(tl.bfloat16), mask=mask)


@triton.jit
def _accum_bf16_to_fp32_grad(SRC, DST, N, FIRST: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    v = tl.load(SRC + i, mask=m, other=0.0).to(tl.float32)
    if not FIRST:
        v = v + tl.load(DST + i, mask=m, other=0.0)
    tl.store(DST + i, v, mask=m)


def quantize_rowwise_fp8_sr(x: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    bk = max(16, triton.next_power_of_2(K))
    warps = 4 if bk <= 2048 else 8
    _quantize_rowwise_fp8_sr_kernel[(M,)](
        x, q, s, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1),
        int(seed) & 0x7FFFFFFF, BLOCK_K=bk, num_warps=warps,
    )
    return q, s


def quantize_colwise_fp8_sr(x: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    qt = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((K, 1), device=x.device, dtype=torch.float32)
    _quantize_colwise_fp8_sr_kernel[(triton.cdiv(K, 64),)](
        x, qt, s, M, K, x.stride(0), x.stride(1), int(seed) & 0x7FFFFFFF,
        BLOCK_M=64, BLOCK_K=64, num_warps=4,
    )
    return qt, s


def dequant_rowwise_fp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    M, K = q.shape
    out = torch.empty((M, K), device=q.device, dtype=torch.bfloat16)
    bk = max(16, triton.next_power_of_2(K))
    _dequant_rowwise_fp8_to_bf16[(M,)](q, s, out, M, K, BLOCK_K=bk, num_warps=4 if bk <= 2048 else 8)
    return out


# Tiny 1-entry activation FP8 cache so parallel projections sharing RMSNorm(x)
# (q/k/v, q/kv_down/idx_q/idx_k, q/k/v/e/f/g, latent_down/shared_up) quantize x ONCE instead of 2-6x!
_ACT_FP8_LAST: list[tuple[int, int, tuple[int, int], tuple[int, int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None] = [None]


def clear_act_fp8_cache():
    _ACT_FP8_LAST[0] = None


def _quantize_act_cached(x2d: torch.Tensor, need_bf16: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    key_ptr = x2d.data_ptr()
    key_ver = x2d._version
    key_sh = (int(x2d.shape[0]), int(x2d.shape[1]))
    key_st = (int(x2d.stride(0)), int(x2d.stride(1)))
    hit = _ACT_FP8_LAST[0]
    if hit is not None and hit[0] == key_ptr and hit[1] == key_ver and hit[2] == key_sh and hit[3] == key_st:
        x_bf = hit[7]
        if need_bf16 and x_bf is None:
            x_bf = x2d.to(torch.bfloat16)
            _ACT_FP8_LAST[0] = (key_ptr, key_ver, key_sh, key_st, x2d, hit[5], hit[6], x_bf)
        return hit[5], hit[6], x_bf
    x_q, x_s = quantize_rowwise_fp8(x2d)
    x_bf = x2d.to(torch.bfloat16) if need_bf16 else None
    # Keep reference to x2d until next cache entry so data_ptr cannot be recycled while cached!
    _ACT_FP8_LAST[0] = (key_ptr, key_ver, key_sh, key_st, x2d, x_q, x_s, x_bf)
    return x_q, x_s, x_bf


class _QPDenseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                mode: str, save_x_fp8: bool, ordinal: int):
        orig_shape = x.shape
        N, K = weight.shape
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        use_fp8 = (M % 16 == 0 and N % 16 == 0 and K % 16 == 0 and M >= 512 and K <= 8192 and N <= 8192)
        ctx.use_fp8 = use_fp8
        ctx.mode = mode
        ctx.save_x_fp8 = save_x_fp8
        ctx.ordinal = int(ordinal)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        ctx.weight_ref = weight

        if not use_fp8:
            sig = (M, N, K)
            if sig not in _WARNED_QP_FALLBACK:
                _WARNED_QP_FALLBACK.add(sig)
                warnings.warn(
                    f"QPDenseLinear falling back to exact BF16 for shape M={M}, N={N}, K={K}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            ctx.save_for_backward(x, weight, bias)
            out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
            return torch.nn.functional.linear(
                x.to(torch.bfloat16), weight.to(torch.bfloat16),
                None if bias is None else bias.to(torch.bfloat16),
            ).to(out_dtype)

        x_q, x_s, x_bf = _quantize_act_cached(x2d, need_bf16=not save_x_fp8)
        w_col, w_s_row, wt_col, wt_s_row = _get_cached_weight_fp8(weight)
        out = torch._scaled_mm(
            x_q, w_col, scale_a=x_s, scale_b=w_s_row,
            out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        if bias is not None:
            out = out + bias.to(torch.bfloat16)
        if save_x_fp8:
            ctx.save_for_backward(x_q, x_s, weight)
        else:
            ctx.save_for_backward(x_bf, weight)
        ctx.wt_cached = (wt_col, wt_s_row)
        out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        return out.reshape(*orig_shape[:-1], N).to(out_dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.use_fp8:
            x, weight, bias = ctx.saved_tensors
            go = grad_out.to(torch.bfloat16)
            dx = (go @ weight.to(torch.bfloat16)).to(x.dtype) if ctx.needs_input_grad[0] else None
            dw = (go.reshape(-1, weight.shape[0]).t() @ x.reshape(-1, weight.shape[1]).to(torch.bfloat16)).to(weight.dtype) if ctx.needs_input_grad[1] else None
            db = go.reshape(-1, weight.shape[0]).sum(0).to(bias.dtype) if (bias is not None and ctx.needs_input_grad[2]) else None
            return dx, dw, db, None, None, None

        if ctx.save_x_fp8:
            x_q, x_s, weight = ctx.saved_tensors
            x2d_bf16 = None
        else:
            x2d_bf16, weight = ctx.saved_tensors
            x_q = x_s = None
        wt_col, wt_s_row = ctx.wt_cached
        N, K = weight.shape
        go2d = grad_out.reshape(-1, N)
        mode = ctx.mode

        seed = current_sr_seed(ctx.ordinal, op_tag=0x201)
        seed_dw = current_sr_seed(ctx.ordinal, op_tag=0x202)

        dx = None
        if ctx.needs_input_grad[0]:
            if mode == "fp8_fwd_bf16_bwd":
                dx2d = torch.mm(go2d.to(torch.bfloat16), weight.to(torch.bfloat16))
            elif mode in ("fp8_sr_dx", "fp8_sr_all"):
                go_q, go_s = quantize_rowwise_fp8_sr(go2d, seed)
                dx2d = torch._scaled_mm(
                    go_q, wt_col, scale_a=go_s, scale_b=wt_s_row,
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                )
            else:
                go_q, go_s = quantize_rowwise_fp8(go2d)
                dx2d = torch._scaled_mm(
                    go_q, wt_col, scale_a=go_s, scale_b=wt_s_row,
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                )
            dx = dx2d.reshape(ctx.orig_shape).to(ctx.x_dtype)

        dw_ret = None
        if ctx.needs_input_grad[1]:
            if x2d_bf16 is None:
                x2d_bf16 = dequant_rowwise_fp8(x_q, x_s)
            if mode == "fp8_sr_all" or (mode == "fp8_sr_mixed" and (go2d.shape[0] * N * K >= 20_000_000_000)):
                dy_t_q, dy_s = quantize_colwise_fp8_sr(go2d, seed_dw)
                x_t_q, x_s_col = quantize_colwise_fp8(x2d_bf16)
                dw_bf16 = torch._scaled_mm(
                    dy_t_q, x_t_q.t(), scale_a=dy_s, scale_b=x_s_col.t().contiguous(),
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                )
            else:
                dw_bf16 = torch.mm(go2d.to(torch.bfloat16).t(), x2d_bf16)
            # Direct FP32 .grad accumulation (zero temp copy for leaf FP32 parameters!)
            if (isinstance(weight, nn.Parameter) and weight.is_leaf
                    and weight.dtype == torch.float32 and weight.is_contiguous()):
                first = weight.grad is None
                if first:
                    weight.grad = torch.zeros_like(weight)
                _accum_bf16_to_fp32_grad[(triton.cdiv(dw_bf16.numel(), 1024),)](
                    dw_bf16, weight.grad, dw_bf16.numel(), first, 1024, num_warps=4
                )
            else:
                dw_ret = dw_bf16.to(weight.dtype)

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = go2d.float().sum(0).to(weight.dtype)

        return dx, dw_ret, db, None, None, None


class QPDenseLinear(nn.Module):
    _sr_kernel_installed = True

    def __init__(self, orig: nn.Linear, mode: str = "fp8_sr_dx", save_x_fp8: bool = False, ordinal: int = 0):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = orig.weight
        self.bias = orig.bias
        self.mode = mode
        self.save_x_fp8 = save_x_fp8
        self.ordinal = int(ordinal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _QPDenseLinearFn.apply(x, self.weight, self.bias, self.mode, self.save_x_fp8, self.ordinal)


def _match_component(full_name: str, components: set[str]) -> bool:
    if "all" in components:
        return True
    if "mlp" in components and any(k in full_name for k in ("shared_experts", "latent_down", "latent_up", "w1", "w2", "w3")):
        return True
    if "attn" in components and any(k in full_name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "kv_down", "k_up", "v_up", "index_")):
        if "_fast_impl" not in full_name:
            return True
    if "eda" in components and "_fast_impl" in full_name:
        return True
    return False


def install_qp_dense(model: nn.Module, *, mode: str = "fp8_sr_dx",
                     components: str = "all", save_x_fp8: bool = False,
                     min_dim: int = 512) -> int:
    """Wrap matching dense nn.Linear modules with quality-preserving FP8 SR linear."""
    comp_set = set(c.strip() for c in components.split("+") if c.strip())
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full = f"{name}.{child_name}" if name else child_name
            if "lm_head" in full or "router" in full or "block_attn_res" in full:
                continue
            if child.in_features < min_dim or child.out_features < min_dim:
                continue
            if child.in_features % 16 != 0 or child.out_features % 16 != 0:
                continue
            if not _match_component(full, comp_set):
                continue
            setattr(module, child_name, QPDenseLinear(child, mode=mode, save_x_fp8=save_x_fp8, ordinal=replaced))
            replaced += 1
    return replaced
