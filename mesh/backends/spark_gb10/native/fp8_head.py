"""FP8 row-wise tiled LM head for GB10 (SM 12.1).

Runs LM-head forward (X @ W^T) and dX (dY @ W) in row-wise FP8 _scaled_mm
(~174 TFLOP/s on GB10 vs ~85 TFLOP/s BF16 = 2.05x) while keeping dW in exact
tiled BF16 accumulated directly into owner.pending_grad (FP32).

Step-scoped FP8 weight cache (W_col [K, V] + WT_col [V, K] = 0.77 GiB total,
matching the BF16 weight cache footprint) is quantized once per update step
at begin_step() and freed at end_step() / invalidate().
"""
from __future__ import annotations

import torch
import triton

from .cached_head import _cast_accumulate
from .fp8_dense import quantize_colwise_fp8, quantize_rowwise_fp8


def install(tile: int = 32768, *, fp8_dx: bool = False):
    """Install FP8 row-wise fwd / exact BF16 dX (or opt-in FP8 dX) / tiled BF16 dW on BoundedBF16Head.

    Note: dLogits = (p - one_hot(y)) has a 200,000:1 per-row dynamic range at V=201216
    (-1.0 at target vs ~5e-6 on 201k non-target classes), which underflows FP8 E4M3 subnormals.
    Default fp8_dx=False runs fwd in row-wise FP8 (174 TF/s, -36% fwd_head) and dX in exact BF16.
    """
    from . import cached_head
    from mesh.backends.spark_gb10.head import BoundedBF16Head

    original = cached_head._HeadChunk

    def _ensure_fp8_cache(owner: BoundedBF16Head, wb: torch.Tensor):
        cache = getattr(owner, "_fp8_head_cache", None)
        if cache is not None and cache[0] == owner.epoch:
            return cache[1], cache[2], cache[3], cache[4]
        w_q, w_s = quantize_rowwise_fp8(wb)
        w_col = w_q.t()
        w_s_row = w_s.t().contiguous()
        if fp8_dx:
            wt_q, wt_s = quantize_colwise_fp8(wb)
            wt_col = wt_q.t()
            wt_s_row = wt_s.t().contiguous()
        else:
            wt_col, wt_s_row = None, None
        owner._fp8_head_cache = (owner.epoch, w_col, w_s_row, wt_col, wt_s_row)
        return w_col, w_s_row, wt_col, wt_s_row

    orig_end = BoundedBF16Head.end_step
    orig_inv = BoundedBF16Head.invalidate

    def _end_step(self):
        self._fp8_head_cache = None
        return orig_end(self)

    def _invalidate(self):
        self._fp8_head_cache = None
        return orig_inv(self)

    BoundedBF16Head.end_step = _end_step
    BoundedBF16Head.invalidate = _invalidate

    class FP8TiledHead(original):
        @staticmethod
        def forward(ctx, x, weight, cached_weight, owner, epoch):
            xb = x.to(torch.bfloat16)
            M = xb.numel() // cached_weight.shape[1]
            K = cached_weight.shape[1]
            V = cached_weight.shape[0]
            use_fp8 = (
                isinstance(owner, BoundedBF16Head)
                and owner._fused
                and M % 16 == 0 and K % 16 == 0 and V % 16 == 0 and M >= 256
            )
            ctx.owner = owner
            ctx.epoch = epoch
            ctx.consumed = False
            ctx.input_dtype = x.dtype
            ctx.use_fp8 = use_fp8
            ctx.save_for_backward(xb, cached_weight)
            if not use_fp8:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return torch.nn.functional.linear(xb, cached_weight)
            with torch.autocast(device_type=x.device.type, enabled=False):
                w_col, w_s_row, wt_col, wt_s_row = _ensure_fp8_cache(owner, cached_weight)
                x2d = xb.reshape(-1, K)
                xq, xs = quantize_rowwise_fp8(x2d)
                out = torch._scaled_mm(
                    xq, w_col, scale_a=xs, scale_b=w_s_row,
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                )
                ctx.wt_cached = (wt_col, wt_s_row)
                return out.reshape(*xb.shape[:-1], V)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            if not getattr(ctx, "use_fp8", False):
                return original.backward(ctx, grad_output)
            xb, wb = ctx.saved_tensors
            wt_col, wt_s_row = ctx.wt_cached
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                dy = grad_output.to(torch.bfloat16).reshape(-1, wb.shape[0])
                dx = None
                if ctx.needs_input_grad[0]:
                    if fp8_dx and wt_col is not None:
                        dy_q, dy_s = quantize_rowwise_fp8(dy)
                        dx2d = torch._scaled_mm(
                            dy_q, wt_col, scale_a=dy_s, scale_b=wt_s_row,
                            out_dtype=torch.bfloat16, use_fast_accum=False,
                        )
                    else:
                        dx2d = torch.mm(dy, wb)
                    dx = dx2d.reshape(xb.shape).to(ctx.input_dtype)
                if ctx.needs_input_grad[1]:
                    if ctx.consumed:
                        raise RuntimeError("Head accumulator supports one backward per forward graph")
                    ctx.consumed = True
                    owner = ctx.owner
                    owner._validate(ctx.epoch)
                    first = owner.pending_grad is None
                    if first:
                        owner.pending_grad = torch.empty_like(owner.weight)
                    workspace = getattr(owner, "_tiled_dw_workspace", None)
                    if workspace is None:
                        workspace = torch.empty((tile, wb.shape[1]), device=wb.device, dtype=torch.bfloat16)
                        owner._tiled_dw_workspace = workspace
                    x2d = xb.reshape(-1, wb.shape[1])
                    for lo in range(0, wb.shape[0], tile):
                        dw = workspace[:min(tile, wb.shape[0] - lo)]
                        torch.mm(dy[:, lo:lo + tile].T, x2d, out=dw)
                        dest = owner.pending_grad[lo:lo + dw.shape[0]]
                        _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                            dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False
                        )
                        del dw
                    owner.chunks_accumulated += 1
            return dx, None, None, None, None

    cached_head._HeadChunk = FP8TiledHead
    return FP8TiledHead
