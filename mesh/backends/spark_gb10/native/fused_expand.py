"""Experimental rank-16 adapter expansion plus exact BF16 add/ReLU-square.

Forward component only. This file does not install into any model. The caller's
existing adapter/activation backward remains the reference until whole-layer
qualification passes.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _expand(Z, B, BASE, PRE, H, C: tl.constexpr, N: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr):
    e = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, 16)
    z = tl.load(Z + e*C*16 + m[:, None]*16 + r[None, :],
                m[:, None] < C, other=0)
    b = tl.load(B + e*N*16 + n[None, :]*16 + r[:, None],
                n[None, :] < N, other=0)
    adapter = tl.dot(z, b).to(tl.bfloat16).to(tl.float32)
    idx = e*C*N + m[:, None]*N + n[None, :]
    valid = (m[:, None] < C) & (n[None, :] < N)
    base = tl.load(BASE + idx, valid, other=0).to(tl.float32)
    pre = (base + adapter).to(tl.bfloat16).to(tl.float32)
    positive = tl.maximum(pre, 0.)
    tl.store(PRE + idx, pre, valid)
    tl.store(H + idx, positive*positive, valid)


def expand_add_relu(z, b, base, *, bm=16, bn=128):
    if not all(t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous()
               for t in (z, b, base)):
        raise ValueError('Contiguous CUDA BF16 tensors required')
    if z.ndim != 3 or b.ndim != 3 or z.shape[-1] != 16 or b.shape[-1] != 16:
        raise ValueError('Rank-16 batched adapter factors required')
    e, c, _ = z.shape
    if b.shape[0] != e or base.shape != (e, c, b.shape[1]):
        raise ValueError('Expert/capacity/output dimensions do not match')
    n = b.shape[1]
    pre, h = torch.empty_like(base), torch.empty_like(base)
    _expand[(triton.cdiv(c, bm), triton.cdiv(n, bn), e)](
        z, b, base, pre, h, c, n, bm, bn, num_warps=4,
        enable_fp_fusion=False)
    return pre, h
