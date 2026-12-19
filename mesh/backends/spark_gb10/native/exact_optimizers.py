"""Exact FP32/BF16 AdamW cells; callers retain clipping, scheduling and version counters.

These operators preserve the measured instruction order. Optimizer cells are
raw stores, so the caller owns tensor versions and optimizer-state sequencing.
They are selected only by the explicit performance diagnostic profile.
Only row mode 5 is accepted; the other raw-kernel modes are component controls.
"""
import torch
import triton
import triton.language as tl

__all__ = ['row_adamw_', 'trunk_adamw_']


@triton.jit
def _sqrt_rn(x):
    return tl.inline_asm_elementwise('sqrt.rn.f32 $0, $1;', '=f,f', [x],
                                   dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _row_adamw(P, G, M, V, CLIP, SCALE, MASK, N, ROW: tl.constexpr,
               B1: tl.constexpr, B2: tl.constexpr, EPS: tl.constexpr,
               DECAY, MODE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    valid = i < N
    row = i//ROW
    g = tl.load(G+i, valid, other=0).to(tl.float32)*tl.load(CLIP)
    if G.dtype.element_ty == tl.float32:
        tl.store(G+i, g, valid)
    m0 = tl.load(M+i, valid, other=0)*B1
    v0 = tl.load(V+i, valid, other=0)*B2
    if MODE & 1:
        m = tl.fma(g, 1.-B1, m0)
    else:
        m = m0+g*(1.-B1)
    if MODE & 4:
        v = tl.fma(g*g, 1.-B2, v0)
    elif MODE & 2:
        v = tl.fma(g*(1.-B2), g, v0)
    else:
        v = v0+(g*g)*(1.-B2)
    tl.store(M+i, m, valid)
    tl.store(V+i, v, valid)
    update = tl.div_rn(m, _sqrt_rn(v)+EPS)
    mask = tl.load(MASK+row, valid, other=0)
    delta = (-tl.load(SCALE+row, valid, other=0)*mask)*update
    p = tl.load(P+i, valid, other=0).to(tl.float32)
    if DECAY != 0.:
        p = p*(1.-mask*DECAY)
    if P.dtype.element_ty == tl.bfloat16:
        delta = delta.to(tl.bfloat16).to(tl.float32)
    tl.store(P+i, p+delta, valid)


def fused(parameter, gradient, m, v, clip, scale, mask, *, beta1, beta2, eps, decay, mode):
    _row_adamw[(triton.cdiv(parameter.numel(), 1024),)](
        parameter, gradient, m, v, clip, scale, mask, parameter.numel(), parameter[0].numel(),
        beta1, beta2, eps, decay, mode, 1024, enable_fp_fusion=False)


@triton.jit
def _cell(P, G, M, V, N, B1: tl.constexpr, B2: tl.constexpr, EPS: tl.constexpr,
          DECAY, STEP, BC2, B: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    valid = i < N
    p = tl.load(P+i, valid, other=0)*DECAY
    g = tl.load(G+i, valid, other=0)
    old_m = tl.load(M+i, valid, other=0)
    m = tl.fma(1.-B1, g-old_m, old_m)
    v = tl.fma(1.-B2, g*g, tl.load(V+i, valid, other=0)*B2)
    denominator = tl.div_rn(_sqrt_rn(v), BC2)+EPS
    p = tl.fma(STEP, tl.div_rn(m, denominator), p)
    tl.store(P+i, p, valid)
    tl.store(M+i, m, valid)
    tl.store(V+i, v, valid)


def cell(p, g, m, v, *, step, beta1=.9, beta2=.999, lr=.001, wd=.01, eps=1e-8):
    _cell[(triton.cdiv(p.numel(), 1024),)](p, g, m, v, p.numel(), beta1, beta2, eps,
        1-lr*wd, -(lr/(1-beta1**step)), (1-beta2**step)**.5, 1024, enable_fp_fusion=False)


def row_adamw_(parameter, gradient, m, v, clip, scale, mask, *, beta1, beta2, eps, decay=0.):
    """Accepted cell; BF16 parameters retain the pre-add BF16 delta rounding."""
    if parameter.dtype == torch.bfloat16 and decay:
        raise ValueError('BF16 weight decay is outside the measured arithmetic contract')
    fused(parameter, gradient, m, v, clip, scale, mask,
          beta1=beta1, beta2=beta2, eps=eps, decay=decay, mode=5)


def trunk_adamw_(p, g, m, v, *, step, beta1=.9, beta2=.999, lr=.001, wd=.01, eps=1e-8):
    """FP32 foreach AdamW cell; caller advances the CPU step and tensor versions."""
    cell(p, g, m, v, step=step, beta1=beta1, beta2=beta2, lr=lr, wd=wd, eps=eps)
