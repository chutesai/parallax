"""Fused rotary embedding kernel for the long-context recipe.

Production entrypoint (CONTEXT_ELONGATION.md section 4, "Fused RoPE"). The
Triton kernel removes the full-size eager arithmetic temporaries of
:meth:`mesh.model.attention.RoPE.forward` while reproducing its BF16 product
rounding exactly (six output/gradient checks were bit-identical across
BF16/FP32, noncontiguous inputs, offsets and lengths 257/131072/262144).
Cache construction and position offsets stay with the RoPE module: only the
rotation arithmetic moves here.

Importing this module requires Triton; it is imported by
:func:`mesh.model.longctx.install` only when ``fused_rope`` is requested.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _rotate(X, C, S, Y, N: tl.constexpr, H: tl.constexpr, T: tl.constexpr,
            D: tl.constexpr, SB: tl.constexpr, SH: tl.constexpr,
            ST: tl.constexpr, SD: tl.constexpr, BACKWARD: tl.constexpr,
            BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pair < N
    d = pair % (D // 2)
    token = pair // (D // 2) % T
    head = pair // (D // 2 * T) % H
    batch = pair // (D // 2 * T * H)
    pos = batch * SB + head * SH + token * ST + 2 * d * SD
    x1 = tl.load(X + pos, valid, 0).to(tl.float32)
    x2 = tl.load(X + pos + SD, valid, 0).to(tl.float32)
    c = tl.load(C + token * (D // 2) + d, valid, 0).to(tl.float32)
    s = tl.load(S + token * (D // 2) + d, valid, 0).to(tl.float32)
    a = (x1 * c).to(X.dtype.element_ty).to(tl.float32)
    b = (x2 * s).to(X.dtype.element_ty).to(tl.float32)
    e = (x1 * s).to(X.dtype.element_ty).to(tl.float32)
    f = (x2 * c).to(X.dtype.element_ty).to(tl.float32)
    if BACKWARD:
        y1, y2 = a + b, f - e
    else:
        y1, y2 = a - b, e + f
    tl.store(Y + 2 * pair, y1, valid)
    tl.store(Y + 2 * pair + 1, y2, valid)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
           backward: bool = False) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    n = x.numel() // 2
    _rotate[(triton.cdiv(n, 256),)](
        x, cos, sin, out, n, *x.shape[1:], *x.stride(), backward, 256,
        enable_fp_fusion=False)
    return out


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return rotate(x, cos, sin)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return rotate(grad, cos, sin, True), None, None


def supports(x: torch.Tensor) -> bool:
    """True when the fused kernel handles ``x`` (the caller's (B, H, T, D))."""
    return x.is_cuda and x.ndim == 4 and x.dtype in SUPPORTED_DTYPES


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` (B, H, T, D) with tables ``cos``/``sin`` (T, D/2) in x.dtype."""
    return _FusedRoPE.apply(x, cos, sin)
