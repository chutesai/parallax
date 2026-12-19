"""Fused routing and activation kernels for the isolated packed learner."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["R"])
def _dispatch(X, ROWS, Y, D: tl.constexpr, R, B: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    src = tl.load(ROWS + row)
    val = tl.load(X + tl.maximum(src, 0) * D + d, (d < D) & (src >= 0), other=0)
    tl.store(Y + row * D + d, val, d < D)


@triton.jit
def _reduce(Y, INDEX, ORDER, WEIGHTS, OUT, D: tl.constexpr, K: tl.constexpr,
            WEIGHTED: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for k in range(K):
        slot = tl.load(ORDER + token * K + k)
        row = tl.load(INDEX + token * K + slot)
        val = tl.load(Y + row * D + d, d < D, other=0).to(tl.float32)
        if WEIGHTED:
            w = tl.load(WEIGHTS + token * K + slot)
            val = val * w
        acc = acc + val
    tl.store(OUT + token * D + d, acc, d < D)


@triton.jit
def _combine_bwd(DOUT, Y, W, INDEX, DY, DW, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    assignment = tl.program_id(0)
    token = assignment // K
    row = tl.load(INDEX + assignment)
    w = tl.load(W + assignment)
    d = tl.arange(0, B)
    grad = tl.load(DOUT + token * D + d, d < D, other=0).to(tl.float32)
    val = tl.load(Y + row * D + d, d < D, other=0).to(tl.float32)
    tl.store(DY + row * D + d, grad * w, d < D)
    tl.store(DW + assignment, tl.sum(grad * val, axis=0))


@triton.jit
def _relu(X, DY, Y, N: tl.constexpr, BACKWARD: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.load(X + i, i < N, other=0).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + i, i < N, other=0).to(tl.float32)
        v = tl.where(p <= 0, 0., dy * (2. * p))
    else:
        h = tl.where(p < 0, 0., p)
        v = h * h
    tl.store(Y + i, v, i < N)


def dispatch(x, rows):
    x = x.contiguous()
    out = torch.empty((*rows.shape, x.shape[-1]), dtype=x.dtype, device=x.device)
    _dispatch[(rows.numel(), triton.cdiv(x.shape[-1], 256))](x, rows, out, x.shape[-1], rows.numel(), 256)
    return out


def dispatch_backward(dy, indices, order):
    dy = dy.contiguous()
    out = torch.empty((indices.shape[0], dy.shape[-1]), dtype=dy.dtype, device=dy.device)
    _reduce[(indices.shape[0], triton.cdiv(dy.shape[-1], 256))](
        dy, indices, order, indices, out, dy.shape[-1], indices.shape[1], False, 256, enable_fp_fusion=False)
    return out


def combine(y, weights, indices, order):
    y, weights = y.contiguous(), weights.contiguous()
    out = torch.empty((indices.shape[0], y.shape[-1]), dtype=torch.float32, device=y.device)
    _reduce[(indices.shape[0], triton.cdiv(y.shape[-1], 256))](
        y, indices, order, weights, out, y.shape[-1], indices.shape[1], True, 256, enable_fp_fusion=False)
    return out


def combine_backward(dout, y, weights, indices):
    dout, y, weights = dout.contiguous(), y.contiguous(), weights.contiguous()
    dy = torch.zeros_like(y)
    dw = torch.empty_like(weights)
    _combine_bwd[(indices.numel(),)](dout, y, weights, indices, dy, dw, y.shape[-1], indices.shape[1],
                                   triton.next_power_of_2(y.shape[-1]), enable_fp_fusion=False)
    return dy, dw


class ReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        out = torch.empty_like(x)
        _relu[(triton.cdiv(x.numel(), 256),)](x, x, out, x.numel(), False, 256, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        _relu[(triton.cdiv(x.numel(), 256),)](x, dy, dx, x.numel(), True, 256, enable_fp_fusion=False)
        return dx
