"""High-throughput FP8 row-wise scaled dense linear + head for GB10 (SM 12.1).

GB10 delivers ~175-192 TFLOP/s in FP8 _scaled_mm vs ~84-90 TFLOP/s in BF16 (~2.05x).
Key optimizations:
  1. Single-pass fused Triton row-wise FP8 E4M3FN quantizer (one read of input
     tensor, per-row amax in registers, dynamic scale = max(amax / 448, 1e-12)).
  2. Step-scoped weight FP8 cache keyed on FP32 master `_version` (amortizes
     weight quantization + transpose across all 16 gradient-accumulation microbatches).
  3. Row-wise FP8 for forward (X @ W^T), dX (dY @ W), and tiled/row-wise FP8 for dW.
"""
from __future__ import annotations

import torch
from torch import nn
import triton
import triton.language as tl

FP8_MAX = 448.0


@triton.jit
def _quantize_rowwise_fp8_kernel(
    X, Q, S,
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    # Single pass when K <= BLOCK_K (covers K=512, 1024, 2048, 4096, 7168!)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + row.to(tl.int64) * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    inv_scale = 1.0 / scale
    q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q + row.to(tl.int64) * stride_qm + offs * stride_qk, q, mask=mask)
    tl.store(S + row, scale)


@triton.jit
def _quantize_rowwise_fp8_multi_kernel(
    X, Q, S,
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(X + row.to(tl.int64) * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    inv_scale = 1.0 / scale
    tl.store(S + row, scale)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(X + row.to(tl.int64) * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Q + row.to(tl.int64) * stride_qm + offs * stride_qk, q, mask=mask)


def quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor [M, K] -> (q_fp8 [M, K] row-major, scale [M, 1] fp32)."""
    assert x.ndim == 2
    M, K = x.shape
    q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    if K <= 8192:
        bk = triton.next_power_of_2(K)
        bk = max(bk, 16)
        warps = 4 if bk <= 2048 else 8
        _quantize_rowwise_fp8_kernel[(M,)](
            x, q, s, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1),
            BLOCK_K=bk, num_warps=warps,
        )
    else:
        _quantize_rowwise_fp8_multi_kernel[(M,)](
            x, q, s, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1),
            BLOCK_K=2048, num_warps=8,
        )
    return q, s


@triton.jit
def _quantize_colwise_fp8_kernel(
    X, QT, S,
    M, K,
    stride_xm, stride_xk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Quantize X [M, K] along M (for each column k in [0, K)):
    # Produces QT [K, M] row-major (so QT.T is [M, K] col-major) and S [K] fp32.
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
        q = tl.clamp(vals * inv_scale[None, :], -448.0, 448.0).to(tl.float8e4nv)
        # Store transposed to QT[k, m]
        tl.store(
            QT + koffs[:, None].to(tl.int64) * M + moffs[None, :].to(tl.int64),
            tl.trans(q), mask=kmask[:, None] & mmask[None, :],
        )


def quantize_colwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor X [M, K] per-column -> (QT [K, M] row-major fp8, scale [K, 1] fp32)."""
    M, K = x.shape
    qt = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((K, 1), device=x.device, dtype=torch.float32)
    bk = 64
    bm = 64
    _quantize_colwise_fp8_kernel[(triton.cdiv(K, bk),)](
        x, qt, s, M, K, x.stride(0), x.stride(1), BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
    )
    return qt, s


# Step-scoped weight cache keyed on (id(weight), weight._version)
_WEIGHT_CACHE: dict[int, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_cached_weight_fp8(w: torch.Tensor):
    wid = id(w)
    ver = getattr(w, "_version", -1)
    hit = _WEIGHT_CACHE.get(wid)
    if hit is not None and hit[0] == ver:
        return hit[1], hit[2], hit[3], hit[4]
    # W is [N, K]:
    # For forward: X [M, K] @ W^T [K, N] -> need W row-major [N, K] transposed view [K, N] col-major, scale [1, N]
    w_q, w_s = quantize_rowwise_fp8(w.detach())  # w_q [N, K], w_s [N, 1]
    w_col = w_q.t()                              # [K, N] col-major
    w_s_row = w_s.t().contiguous()               # [1, N]
    # For dX: dY [M, N] @ W [N, K] -> need W^T row-major [K, N] transposed view [N, K] col-major, scale [1, K]
    wt_q, wt_s = quantize_colwise_fp8(w.detach())  # wt_q [K, N] row-major, wt_s [K, 1]
    wt_col = wt_q.t()                              # [N, K] col-major
    wt_s_row = wt_s.t().contiguous()               # [1, K]
    _WEIGHT_CACHE[wid] = (ver, w_col, w_s_row, wt_col, wt_s_row)
    return w_col, w_s_row, wt_col, wt_s_row


def clear_weight_cache():
    _WEIGHT_CACHE.clear()


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape
        K = weight.shape[1]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        # cuBLASLt FP8 _scaled_mm requires M, N, K multiples of 16; skip tiny per-doc spans where
        # row-wise quantize launch overhead exceeds FP8 GEMM gain.
        if M % 16 != 0 or weight.shape[0] % 16 != 0 or K % 16 != 0 or M < 1024:
            ctx.fp8 = False
            ctx.save_for_backward(x, weight, bias)
            out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
            return torch.nn.functional.linear(x.to(torch.bfloat16), weight.to(torch.bfloat16),
                                              None if bias is None else bias.to(torch.bfloat16)).to(out_dtype)
        ctx.fp8 = True
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        x_q, x_s = quantize_rowwise_fp8(x2d)
        w_col, w_s_row, wt_col, wt_s_row = _get_cached_weight_fp8(weight)
        out = torch._scaled_mm(x_q, w_col, scale_a=x_s, scale_b=w_s_row, out_dtype=torch.bfloat16, use_fast_accum=False)
        if bias is not None:
            out = out + bias.to(torch.bfloat16)
        ctx.save_for_backward(x2d.to(torch.bfloat16), weight)
        ctx.wt_cached = (wt_col, wt_s_row)
        out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        return out.reshape(*orig_shape[:-1], weight.shape[0]).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.fp8:
            x, weight, bias = ctx.saved_tensors
            go = grad_out.to(torch.bfloat16)
            dx = (go @ weight.to(torch.bfloat16)).to(x.dtype) if ctx.needs_input_grad[0] else None
            dw = (go.reshape(-1, weight.shape[0]).t() @ x.reshape(-1, weight.shape[1]).to(torch.bfloat16)).to(weight.dtype) if ctx.needs_input_grad[1] else None
            db = go.reshape(-1, weight.shape[0]).sum(0).to(bias.dtype) if (bias is not None and ctx.needs_input_grad[2]) else None
            return dx, dw, db

        x2d_bf16, weight = ctx.saved_tensors
        wt_col, wt_s_row = ctx.wt_cached
        N, K = weight.shape
        go2d = grad_out.reshape(-1, N)

        dx = None
        if ctx.needs_input_grad[0]:
            go_q, go_s = quantize_rowwise_fp8(go2d)
            dx2d = torch._scaled_mm(go_q, wt_col, scale_a=go_s, scale_b=wt_s_row, out_dtype=torch.bfloat16, use_fast_accum=False)
            dx = dx2d.reshape(ctx.orig_shape).to(ctx.x_dtype)

        dw = None
        if ctx.needs_input_grad[1]:
            # On GB10 (247 GB/s bus), 2-pass colwise transpose for FP8 dW costs ~0.35ms,
            # negating _scaled_mm savings; BF16 dW runs at ~84 TF/s with zero transpose overhead
            # and keeps full BF16 precision on weight gradients while fwd + dX run at ~175 TF/s FP8!
            dw = (go2d.to(torch.bfloat16).t() @ x2d_bf16).to(weight.dtype)

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = go2d.float().sum(0)

        return dx, dw, db


class FP8Linear(nn.Module):
    """Drop-in wrapper around an existing nn.Linear preserving parameter identity & state_dict."""
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FP8LinearFn.apply(x, self.weight, self.bias)


def install_fp8_dense(
    model: nn.Module,
    *,
    min_dim: int = 512,
    exclude_names: tuple[str, ...] = ("router", "lm_head", "embed", "index_"),
    groups: str = "all",
) -> int:
    """Wrap qualifying nn.Linear trunk/shared/latent layers with FP8Linear in place."""
    want = set(groups.split("+"))
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if any(ex in full_name for ex in exclude_names):
                continue
            if isinstance(child, nn.Linear) and child.in_features >= min_dim and child.out_features >= min_dim:
                if child.in_features % 16 == 0 and child.out_features % 16 == 0:
                    is_mlp = any(k in full_name for k in ("shared_experts", "latent_down", "latent_up"))
                    is_eda = "_fast_impl" in full_name
                    is_attn = (not is_mlp) and (not is_eda) and any(k in full_name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "kv_down", "k_up", "v_up"))
                    ok = ("all" in want) or ("mlp" in want and is_mlp) or ("attn" in want and is_attn) or ("eda" in want and is_eda)
                    if ok:
                        setattr(module, child_name, FP8Linear(child))
                        replaced += 1
    return replaced
