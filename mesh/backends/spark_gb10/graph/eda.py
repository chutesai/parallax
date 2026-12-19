"""Lambda EDA: math/init copied from the pinned proxy (contract v2).

Proxy eda_mixer.py md5: 0c76d560e71fa222c3a8919674c83089.
Only decay_proj -> f_proj and gamma_proj -> c_proj are renamed. The mesh
pre-norm/residual wrapper uses the proxy RMSNorm math verbatim for parity.
The paper leaves dense H*16 bottlenecks, biased sigmoid gates, short convs,
SiLU output gating and dk**-0.5 readout scaling unspecified; these are binding
proxy conventions. Gate epsilon is sealed at 0.0, never read from the env.
"""
import math
import os
import torch
from torch import nn
from torch.nn import functional as F
from mesh.backends.spark_gb10.graph import doc_context
from mesh.backends.spark_gb10.graph.norm_gain import norm_gain_dtype


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=norm_gain_dtype()))
        self.eps = eps

    def forward(self, x):
        if (x.is_cuda and x.ndim >= 2
                and x.dtype in (torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.bfloat16, torch.float32)
                and self.weight.shape == (x.shape[-1],) and x.shape[-1] <= 8192):
            return _FusedRMSNorm.apply(x.contiguous(), self.weight, None,
                                       float(self.eps))
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)


def eda_safe_gate(a, dt_bias, A_log, ell=-5.0, *, gate_eps=0.0):
    """Proxy Eq.15 operation order, canonical [B,T,H,D] inputs only.

    Lambda seals gate_eps=0.0; no ambient GDN2_GATE_MIN_DECAY read.
    """
    if ell != -5.0 or gate_eps != 0.0:
        raise ValueError("lambda EDA requires ell=-5 and gate_eps=0")
    if (a.is_cuda and a.ndim == 4
            and a.dtype in (torch.bfloat16, torch.float32)
            and dt_bias.dtype in (torch.bfloat16, torch.float32)
            and A_log.dtype in (torch.bfloat16, torch.float32)
            and dt_bias.numel() == a.shape[-2] * a.shape[-1]
            and A_log.numel() == a.shape[-2] and a.shape[-1] <= 1024):
        return _FusedSafeGate.apply(a.contiguous(),
                                    dt_bias.contiguous().view(-1),
                                    A_log.contiguous().view(-1))
    a = a.float()
    H, K = a.shape[-2:]
    u = a + dt_bias.float().reshape(H, K)
    A = A_log.float().exp().reshape(H, 1)
    exponent = -(A / abs(ell)) * F.softplus(u)
    return ell + (-ell) * torch.exp(exponent)


_CONV_KERNELS = None


def _conv_kernels():
    """Build the fused doc-masked conv4+SiLU Triton kernels on first CUDA use.

    Lazy so CPU/meta imports of this module never require Triton.
    """
    global _CONV_KERNELS
    if _CONV_KERNELS is not None:
        return _CONV_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(X, W, DOC, Y, T, C, R, SX, BT: tl.constexpr, BC: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        pre = tl.zeros((BT, BC), tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            wv = tl.load(W + cols * 4 + tap, mask=cmask, other=0.0)
            pre += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
        y = pre * tl.sigmoid(pre)
        tl.store(Y + base, y, mask=(rows < R)[:, None] & cmask[None, :])

    @triton.jit
    def _grad_pre(X, W, DOC, DY, G, T, C, R, SX, BT: tl.constexpr, BC: tl.constexpr):
        # G = DY * silu'(pre) in FP32, with pre recomputed from X, W.
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        pre = tl.zeros((BT, BC), tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            wv = tl.load(W + cols * 4 + tap, mask=cmask, other=0.0)
            pre += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
        mask = (rows < R)[:, None] & cmask[None, :]
        dy = tl.load(DY + base, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(pre)
        tl.store(G + base, dy * (s * (1.0 + pre * (1.0 - s))), mask=mask)

    @triton.jit
    def _fwd_l2(X, W, DOC, Y, T, C, R, SX, eps, BT: tl.constexpr, BC: tl.constexpr):
        # _fwd plus per-tile L2 normalize; BC == head_dim, so one column
        # tile is exactly one head slice and the norm sum stays in-tile.
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        pre = tl.zeros((BT, BC), tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            wv = tl.load(W + cols * 4 + tap, mask=cmask, other=0.0)
            pre += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
        y = pre * tl.sigmoid(pre)
        n = tl.sqrt(tl.sum(y * y, axis=1))
        r = 1.0 / tl.maximum(n, eps)
        tl.store(Y + base, y * r[:, None],
                 mask=(rows < R)[:, None] & cmask[None, :])

    @triton.jit
    def _grad_pre_l2(X, W, DOC, DY, G, T, C, R, SX, eps, BT: tl.constexpr, BC: tl.constexpr):
        # _grad_pre with the _FusedL2Norm backward folded in: DY is the grad
        # wrt the normalized output; silu(pre) and its norm are recomputed
        # in-tile (BC == head_dim) exactly as _fwd_l2 computed them.
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        pre = tl.zeros((BT, BC), tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            wv = tl.load(W + cols * 4 + tap, mask=cmask, other=0.0)
            pre += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
        mask = (rows < R)[:, None] & cmask[None, :]
        s = tl.sigmoid(pre)
        y = pre * s
        n = tl.sqrt(tl.sum(y * y, axis=1))
        r = 1.0 / tl.maximum(n, eps)
        yn = y * r[:, None]
        dy = tl.load(DY + base, mask=mask, other=0.0).to(tl.float32)
        msum = tl.sum(dy * yn, axis=1)
        msum = tl.where(n <= eps, 0.0, msum)
        dyc = r[:, None] * (dy - yn * msum[:, None])
        tl.store(G + base, dyc * (s * (1.0 + pre * (1.0 - s))), mask=mask)

    @triton.jit
    def _dx(G, W, DOC, DX, T, C, R, BT: tl.constexpr, BC: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        acc = tl.zeros((BT, BC), tl.float32)
        for j in range(4):
            srow = rows + j
            doc_s = tl.load(DOC + srow, mask=srow < R, other=0)
            valid = ((t + j) < T) & (t >= doc_s) & (srow < R)
            gv = tl.load(G + base + j * C,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            wv = tl.load(W + cols * 4 + (3 - j), mask=cmask, other=0.0)
            acc += gv.to(tl.float32) * wv.to(tl.float32)[None, :]
        tl.store(DX + base, acc,
                 mask=(rows < R)[:, None] & cmask[None, :])

    @triton.jit
    def _dw(X, G, DOC, DW, T, C, R, SX, BR: tl.constexpr, BC: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        t = rows % T
        doc = tl.load(DOC + rows, mask=rows < R, other=0)
        cmask = cols < C
        base = rows.to(tl.int64)[:, None] * C + cols[None, :]
        base_x = rows.to(tl.int64)[:, None] * SX + cols[None, :]
        gv = tl.load(G + base, mask=(rows < R)[:, None] & cmask[None, :],
                     other=0.0).to(tl.float32)
        for tap in range(4):
            shift = tap - 3
            valid = ((t + shift) >= doc) & (rows < R)
            xv = tl.load(X + base_x + shift * SX,
                         mask=valid[:, None] & cmask[None, :], other=0.0)
            part = tl.sum(xv.to(tl.float32) * gv, axis=0)
            tl.atomic_add(DW + cols * 4 + tap, part, mask=cmask)

    _CONV_KERNELS = (_fwd, _grad_pre, _dx, _dw, _fwd_l2, _grad_pre_l2)
    return _CONV_KERNELS


class _DocCausalConvSilu(torch.autograd.Function):
    """Fused doc-masked causal conv4 + SiLU; math = the eager tap loop.

    Saves only (x, w, doc_start) via save_for_backward — no tensor is held on
    ctx (iteration 33's ctx stash defeated activation checkpointing, retained
    ~1.8 GB across the step and OOM'd the next step's head wgrad). The
    backward recomputes the pre-SiLU sum from x, w inside the kernels instead
    of saving an FP32 [B,T,C] pre-activation per conv.
    """

    @staticmethod
    def forward(ctx, x, w, doc_start):
        fwd = _conv_kernels()[0]
        B, T, C = x.shape
        R = B * T
        SX = x.stride(1)
        out_dtype = torch.promote_types(x.dtype, w.dtype)
        y = torch.empty((R, C), device=x.device, dtype=out_dtype)
        BT, BC = 64, 128
        grid = (triton_cdiv(R, BT), triton_cdiv(C, BC))
        fwd[grid](x, w, doc_start, y, T, C, R, SX, BT=BT, BC=BC, num_warps=8)
        ctx.save_for_backward(x, w, doc_start)
        ctx.shape = (B, T, C)
        ctx.sx = SX
        return y.view(B, T, C)

    @staticmethod
    def backward(ctx, dy):
        _, grad_pre, dxk, dwk = _conv_kernels()[:4]
        x, w, doc_start = ctx.saved_tensors
        B, T, C = ctx.shape
        R = B * T
        dy = dy.contiguous().view(R, C)
        BT, BC = 64, 128
        grid = (triton_cdiv(R, BT), triton_cdiv(C, BC))
        g = torch.empty((R, C), device=x.device, dtype=torch.float32)
        grad_pre[grid](x, w, doc_start, dy, g, T, C, R, ctx.sx, BT=BT, BC=BC, num_warps=8)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((R, C), device=x.device, dtype=x.dtype)
            dxk[grid](g, w, doc_start, dx, T, C, R, BT=BT, BC=BC, num_warps=8)
            dx = dx.view(B, T, C)
        if ctx.needs_input_grad[1]:
            allocate = torch.empty if getattr(dwk, 'overwrites_output', False) else torch.zeros
            dw = allocate((C, 4), device=x.device, dtype=torch.float32)
            BR, BCW = 128, 64
            dwk[(triton_cdiv(R, BR), triton_cdiv(C, BCW))](
                x, g, doc_start, dw, T, C, R, ctx.sx, BR=BR, BC=BCW, num_warps=4)
            dw = dw.to(w.dtype).view_as(w)
        return dx, dw, None


class _DocCausalConvSiluL2(torch.autograd.Function):
    """_DocCausalConvSilu + per-head L2 normalize (the q/k path), fused.

    Math = F.normalize(silu(conv4(x)).float(), dim=-1) over head_dim with
    eps=1e-12, FP32 output — the two separate fused ops it replaces. The
    conv kernel's BC tile equals head_dim, so each tile is one head slice
    and the norm (forward) / norm-plus-projection (backward) stay in
    registers: the unnormalized [B,T,C] FP32 conv output is never written,
    saved, or re-read. Saves only (x, w, doc_start) via save_for_backward
    like _DocCausalConvSilu; the backward recomputes silu(pre) and its
    norm in-tile instead of saving them.
    """

    @staticmethod
    def forward(ctx, x, w, doc_start, head_dim, out_bf16=False):
        # [l2bf16_346] out_bf16: the kernel's FP32 result is stored
        # rounded to BF16 (RNE at the Triton store, identical bits to
        # the caller's separate .to(bfloat16)); the backward reloads
        # DY and widens in-kernel, exactly as the deleted cast's
        # backward widened it. Math and saved tensors unchanged.
        fwd_l2 = _conv_kernels()[4]
        B, T, C = x.shape
        R = B * T
        SX = x.stride(1)
        y = torch.empty((R, C), device=x.device,
                        dtype=torch.bfloat16 if out_bf16 else torch.float32)
        BT, BC = 64, head_dim
        grid = (triton_cdiv(R, BT), triton_cdiv(C, BC))
        fwd_l2[grid](x, w, doc_start, y, T, C, R, SX, 1e-12,
                     BT=BT, BC=BC, num_warps=8)
        ctx.save_for_backward(x, w, doc_start)
        ctx.shape = (B, T, C)
        ctx.sx = SX
        ctx.head_dim = head_dim
        return y.view(B, T, C // head_dim, head_dim)

    @staticmethod
    def backward(ctx, dy):
        _, _, dxk, dwk, _, grad_pre_l2 = _conv_kernels()
        x, w, doc_start = ctx.saved_tensors
        B, T, C = ctx.shape
        R = B * T
        dy = dy.contiguous().view(R, C)
        BT, BC = 64, ctx.head_dim
        grid = (triton_cdiv(R, BT), triton_cdiv(C, BC))
        g = torch.empty((R, C), device=x.device, dtype=torch.float32)
        grad_pre_l2[grid](x, w, doc_start, dy, g, T, C, R, ctx.sx, 1e-12,
                          BT=BT, BC=BC, num_warps=8)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((R, C), device=x.device, dtype=x.dtype)
            dxk[(triton_cdiv(R, BT), triton_cdiv(C, 128))](
                g, w, doc_start, dx, T, C, R, BT=BT, BC=128, num_warps=8)
            dx = dx.view(B, T, C)
        if ctx.needs_input_grad[1]:
            allocate = torch.empty if getattr(dwk, 'overwrites_output', False) else torch.zeros
            dw = allocate((C, 4), device=x.device, dtype=torch.float32)
            BR, BCW = 128, 64
            dwk[(triton_cdiv(R, BR), triton_cdiv(C, BCW))](
                x, g, doc_start, dw, T, C, R, ctx.sx, BR=BR, BC=BCW, num_warps=4)
            dw = dw.to(w.dtype).view_as(w)
        return dx, dw, None, None, None


def _conv_then_l2(conv, p, docs, B, T, H, D, out_bf16=False):
    """Fused conv4+SiLU+L2 for q/k, or None to use the separate ops.

    Eligible only where the separate path is exactly reproduced: the
    fused-conv conditions, an FP32 conv weight (so the conv output the L2
    norm would have read is the unrounded FP32 silu result), and a
    power-of-two head_dim that can serve as the conv kernel's BC tile.
    """
    if docs is None:
        return None
    C = H * D
    if not (p.is_cuda and p.ndim == 3 and p.shape == (B, T, C)
            and p.dtype in (torch.bfloat16, torch.float32)
            and conv.weight.dtype == torch.float32
            and conv.weight.shape == (C, 1, 4)
            and docs.shape == (B, T)
            and docs.dtype in (torch.int32, torch.int64)
            and D in (32, 64, 128, 256)):
        return None
    if not (p.stride(2) == 1 and p.stride(1) >= C
            and p.stride(0) == T * p.stride(1)):
        p = p.contiguous()
    w = conv.weight.reshape(C, 4).contiguous()
    return _DocCausalConvSiluL2.apply(
        p, w, docs.to(torch.int32).contiguous().view(-1), D, bool(out_bf16))


def triton_cdiv(a, b):
    return (a + b - 1) // b


_NORM_KERNELS = None


def _norm_kernels():
    """Build the fused RMSNorm (optional SiLU gate) Triton kernels lazily.

    Same pattern as _conv_kernels: CPU/meta imports never require Triton.
    """
    global _NORM_KERNELS
    if _NORM_KERNELS is not None:
        return _NORM_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(X, W, G, Y, S, D, eps, BD: tl.constexpr, HAS_GATE: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BD)
        mask = cols < D
        base = row.to(tl.int64) * D + cols
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        s = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(S + row, s)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * s * w
        if HAS_GATE:
            g = tl.load(G + base, mask=mask, other=0.0).to(tl.float32)
            y = y * (g * tl.sigmoid(g))
        tl.store(Y + base, y, mask=mask)

    @triton.jit
    def _bwd(X, W, G, DY, S, DX, DG, DWP, D, R, rows_per_prog,
             BD: tl.constexpr, HAS_GATE: tl.constexpr):
        pid = tl.program_id(0)
        cols = tl.arange(0, BD)
        mask = cols < D
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros((BD,), tl.float32)
        start = pid * rows_per_prog
        end = tl.minimum(start + rows_per_prog, R)
        for row in range(start, end):
            base = row.to(tl.int64) * D + cols
            x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(S + row)
            xh = x * s
            dy = tl.load(DY + base, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g = tl.load(G + base, mask=mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g)
                u = g * sig
                tl.store(DG + base, dy * xh * w * (sig * (1.0 + g * (1.0 - sig))),
                         mask=mask)
                gg = dy * w * u
                dw += dy * xh * u
            else:
                gg = dy * w
                dw += dy * xh
            m = tl.sum(gg * xh, axis=0) / D
            tl.store(DX + base, s * (gg - xh * m), mask=mask)
        tl.store(DWP + pid.to(tl.int64) * D + cols, dw, mask=mask)

    @triton.jit
    def _dw_reduce(DWP, DW, D, NP, BD: tl.constexpr):
        cols = tl.arange(0, BD)
        mask = cols < D
        acc = tl.zeros((BD,), tl.float32)
        for p in range(NP):
            acc += tl.load(DWP + p.to(tl.int64) * D + cols, mask=mask, other=0.0)
        tl.store(DW + cols, acc, mask=mask)

    _NORM_KERNELS = (_fwd, _bwd, _dw_reduce)
    return _NORM_KERNELS


class _FusedRMSNorm(torch.autograd.Function):
    """Fused RMSNorm over the last dim, optionally times silu(gate); math =
    the eager _RMSNorm/_OutputNorm formulas in FP32 with one output cast.

    Saves only (x, w, s, gate-or-x) via save_for_backward, unconditional and
    fixed-arity like _DocCausalConvSilu (iteration 33's ctx stash defeated
    activation checkpointing). s is one FP32 per row. The backward keeps the
    weight gradient in per-program register partials reduced by a second
    kernel, so there are no atomic adds.
    """

    @staticmethod
    def forward(ctx, x, w, gate, eps):
        fwd, _, _ = _norm_kernels()
        D = x.shape[-1]
        x2 = x.view(-1, D)
        R = x2.shape[0]
        y = torch.empty_like(x2)
        s = torch.empty((R,), device=x.device, dtype=torch.float32)
        BD = 1 << (D - 1).bit_length()
        warps = 8 if BD >= 1024 else 4
        fwd[(R,)](x2, w, gate if gate is not None else x2, y, s, D, float(eps),
                  BD=BD, HAS_GATE=gate is not None, num_warps=warps)
        ctx.save_for_backward(x, w, s, gate if gate is not None else x)
        ctx.has_gate = gate is not None
        ctx.shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        _, bwd, dw_reduce = _norm_kernels()
        x, w, s, gate = ctx.saved_tensors
        D = x.shape[-1]
        x2 = x.view(-1, D)
        R = x2.shape[0]
        dy2 = dy.contiguous().view(-1, D)
        g2 = gate.view(-1, D) if ctx.has_gate else x2
        BD = 1 << (D - 1).bit_length()
        warps = 8 if BD >= 1024 else 4
        rpp = max(1, triton_cdiv(R, 256))
        NP = triton_cdiv(R, rpp)
        dx = torch.empty_like(x2)
        dg = torch.empty_like(g2) if ctx.has_gate else dx
        dwp = torch.empty((NP, D), device=x.device, dtype=torch.float32)
        bwd[(NP,)](x2, w, g2, dy2, s, dx, dg, dwp, D, R, rpp,
                   BD=BD, HAS_GATE=ctx.has_gate, num_warps=warps)
        dw = None
        if ctx.needs_input_grad[1]:
            dwf = torch.empty((D,), device=x.device, dtype=torch.float32)
            dw_reduce[(1,)](dwp, dwf, D, NP, BD=BD, num_warps=warps)
            dw = dwf.to(w.dtype)
        return (dx.view(ctx.shape) if ctx.needs_input_grad[0] else None, dw,
                dg.view(ctx.shape) if ctx.has_gate and ctx.needs_input_grad[2] else None,
                None)


_L2_KERNELS = None


def _l2_kernels():
    """Build the fused last-dim L2-normalize Triton kernels lazily."""
    global _L2_KERNELS
    if _L2_KERNELS is not None:
        return _L2_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(X, Y, N, D, eps, BD: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BD)
        mask = cols < D
        base = row.to(tl.int64) * D + cols
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        n = tl.sqrt(tl.sum(x * x, axis=0))
        tl.store(N + row, n)
        r = 1.0 / tl.maximum(n, eps)
        tl.store(Y + base, x * r, mask=mask)

    @triton.jit
    def _bwd(X, DY, N, DX, D, eps, BD: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BD)
        mask = cols < D
        base = row.to(tl.int64) * D + cols
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + base, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(N + row)
        r = 1.0 / tl.maximum(n, eps)
        y = x * r
        m = tl.sum(dy * y, axis=0)
        m = tl.where(n <= eps, 0.0, m)
        tl.store(DX + base, r * (dy - y * m), mask=mask)

    _L2_KERNELS = (_fwd, _bwd)
    return _L2_KERNELS


class _FusedL2Norm(torch.autograd.Function):
    """Fused F.normalize(x.float(), dim=-1) (p=2, eps=1e-12): FP32 math,
    FP32 output, the norm clamped below at eps exactly as eager.

    Saves only (x, n) via save_for_backward — x in its native (BF16) dtype
    plus one FP32 norm per row, vs the eager path's saved FP32 cast copy.
    No ctx tensor stash (iteration-33 lesson).
    """

    @staticmethod
    def forward(ctx, x, eps, out_bf16=False):
        # [l2bf16_346] out_bf16: store the FP32 result rounded to BF16
        # (identical bits to a following .to(bfloat16)); the backward
        # widens DY in-kernel, as the deleted cast's backward did.
        fwd, _ = _l2_kernels()
        D = x.shape[-1]
        x2 = x.view(-1, D)
        R = x2.shape[0]
        y = torch.empty(x2.shape, device=x.device,
                        dtype=torch.bfloat16 if out_bf16 else torch.float32)
        n = torch.empty((R,), device=x.device, dtype=torch.float32)
        BD = 1 << (D - 1).bit_length()
        warps = 8 if BD >= 1024 else 4
        fwd[(R,)](x2, y, n, D, float(eps), BD=BD, num_warps=warps)
        ctx.save_for_backward(x, n)
        ctx.eps = float(eps)
        ctx.shape = x.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        _, bwd = _l2_kernels()
        x, n = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        D = x.shape[-1]
        x2 = x.view(-1, D)
        R = x2.shape[0]
        dy2 = dy.contiguous().view(-1, D)
        dx = torch.empty_like(x2)
        BD = 1 << (D - 1).bit_length()
        warps = 8 if BD >= 1024 else 4
        bwd[(R,)](x2, dy2, n, dx, D, ctx.eps, BD=BD, num_warps=warps)
        return dx.view(ctx.shape), None, None


def _l2_normalize_lastdim(z, out_bf16=False):
    if (z.is_cuda and z.ndim >= 2
            and z.dtype in (torch.bfloat16, torch.float32)
            and z.shape[-1] <= 8192):
        return _FusedL2Norm.apply(z.contiguous(), 1e-12, bool(out_bf16))
    y = F.normalize(z.float(), dim=-1)
    return y.to(torch.bfloat16) if out_bf16 else y


_GATE_KERNELS = None


def _gate_kernels():
    """Build the fused safe-gate Triton kernels lazily.

    NOTE: this Triton accepts only a scalar tl.sum axis (iteration 37 used
    axis=(0, 1) and failed compilation); multi-dim reductions are nested
    single-axis tl.sum calls.
    """
    global _GATE_KERNELS
    if _GATE_KERNELS is not None:
        return _GATE_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(AIN, DT, ALOG, Y, C, R, D, BT: tl.constexpr, BD: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        head = tl.program_id(1)
        cols = tl.arange(0, BD)
        cmask = cols < D
        mask = (rows < R)[:, None] & cmask[None, :]
        base = rows.to(tl.int64)[:, None] * C + head * D + cols[None, :]
        a = tl.load(AIN + base, mask=mask, other=0.0).to(tl.float32)
        dt = tl.load(DT + head * D + cols, mask=cmask, other=0.0).to(tl.float32)
        big_a = tl.exp(tl.load(ALOG + head).to(tl.float32))
        u = a + dt[None, :]
        ue = tl.minimum(u, 20.0)
        s = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(ue)))
        e = tl.exp(-(big_a * 0.2) * s)
        tl.store(Y + base, -5.0 + 5.0 * e, mask=mask)

    @triton.jit
    def _bwd(AIN, DT, ALOG, DY, DA, DDT, DALOG, C, R, D, H,
             BT: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BT + tl.arange(0, BT)
        head = tl.program_id(1)
        cols = tl.arange(0, BD)
        cmask = cols < D
        mask = (rows < R)[:, None] & cmask[None, :]
        base = rows.to(tl.int64)[:, None] * C + head * D + cols[None, :]
        a = tl.load(AIN + base, mask=mask, other=0.0).to(tl.float32)
        dt = tl.load(DT + head * D + cols, mask=cmask, other=0.0).to(tl.float32)
        big_a = tl.exp(tl.load(ALOG + head).to(tl.float32))
        u = a + dt[None, :]
        ue = tl.minimum(u, 20.0)
        s = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(ue)))
        e = tl.exp(-(big_a * 0.2) * s)
        dy = tl.load(DY + base, mask=mask, other=0.0).to(tl.float32)
        dexp = dy * (5.0 * e)
        ds = dexp * (-(big_a * 0.2))
        du = ds * tl.where(u > 20.0, 1.0, tl.sigmoid(ue))
        tl.store(DA + base, du, mask=mask)
        tl.store(DDT + pid.to(tl.int64) * C + head * D + cols,
                 tl.sum(du, axis=0), mask=cmask)
        d_a = tl.sum(tl.sum(dexp * (-(s * 0.2)), axis=1), axis=0)
        tl.store(DALOG + pid * H + head, big_a * d_a)

    _GATE_KERNELS = (_fwd, _bwd)
    return _GATE_KERNELS


class _FusedSafeGate(torch.autograd.Function):
    """Fused eda_safe_gate: -5 + 5*exp(-(exp(A_log)/5)*softplus(a+dt_bias)),
    FP32 math and output, softplus threshold 20 exactly as eager F.softplus.

    One kernel per direction over [B*T, H*D] in (row-block, head) tiles vs
    eager's per-op [B,T,H,D] FP32 traffic (float cast, bias add, softplus,
    exp, affine, plus ~6 saved FP32 tensors and a like backward). Saves only
    (a, dt_bias, A_log) via save_for_backward, a in native BF16; the backward
    recomputes u/softplus/exp from them. sigmoid argument is clamped at 20
    (sigmoid(20) differs from 1 by 2e-9), avoiding overflow for u > 20 where
    the eager branch gradient is exactly 1.
    """

    @staticmethod
    def forward(ctx, a, dt_bias, A_log):
        fwd, _ = _gate_kernels()
        B, T, H, D = a.shape
        R, C = B * T, H * D
        a2 = a.view(R, C)
        y = torch.empty((R, C), device=a.device, dtype=torch.float32)
        BD = 1 << (D - 1).bit_length()
        BT = 32
        NB = triton_cdiv(R, BT)
        fwd[(NB, H)](a2, dt_bias, A_log, y, C, R, D, BT=BT, BD=BD, num_warps=4)
        ctx.save_for_backward(a, dt_bias, A_log)
        ctx.shape = a.shape
        ctx.dt_shape = dt_bias.shape
        ctx.al_shape = A_log.shape
        return y.view(a.shape)

    @staticmethod
    def backward(ctx, dy):
        _, bwd = _gate_kernels()
        a, dt_bias, A_log = ctx.saved_tensors
        B, T, H, D = a.shape
        R, C = B * T, H * D
        a2 = a.view(R, C)
        dy2 = dy.contiguous().view(R, C)
        BD = 1 << (D - 1).bit_length()
        BT = 32
        NB = triton_cdiv(R, BT)
        da = torch.empty_like(a2)
        ddt_part = torch.empty((NB, C), device=a.device, dtype=torch.float32)
        dalog_part = torch.empty((NB, H), device=a.device, dtype=torch.float32)
        bwd[(NB, H)](a2, dt_bias, A_log, dy2, da, ddt_part, dalog_part,
                     C, R, D, H, BT=BT, BD=BD, num_warps=4)
        ddt = None
        if ctx.needs_input_grad[1]:
            ddt = ddt_part.sum(0).to(dt_bias.dtype).view(ctx.dt_shape)
        dalog = None
        if ctx.needs_input_grad[2]:
            dalog = dalog_part.sum(0).to(A_log.dtype).view(ctx.al_shape)
        return (da.view(ctx.shape) if ctx.needs_input_grad[0] else None,
                ddt, dalog)


# beta330: direct widen-and-accumulate for the merged-projection wgrads.
# The stock backward widens each BF16 row block to a fresh FP32 tensor
# that AccumulateGrad re-reads at mb>=1 (8 B/elem round trip over
# 6816x2048 elems x 12 EDA layers). When MESH_BETA330=1 (default) and
# the leaf weight already has an FP32 .grad, one Triton pass widens the
# block straight into .grad and the node returns None for that weight;
# the first contribution still assigns block.float(), bit-identical.
_MERGED_BETA330_STATS = {'assigned': 0, 'fused': 0, 'stock': 0}
try:
    import triton as _triton330
    import triton.language as _tl330

    @_triton330.jit
    def _cast_accumulate330(SRC, DST, N: _tl330.constexpr,
                            BLOCK: _tl330.constexpr):
        offset = _tl330.program_id(0) * BLOCK + _tl330.arange(0, BLOCK)
        value = _tl330.load(SRC + offset, offset < N, other=0).to(
            _tl330.float32)
        value = _tl330.load(DST + offset, offset < N, other=0) + value
        _tl330.store(DST + offset, value, offset < N)
except Exception:  # pragma: no cover - Triton-less keeps stock path
    _triton330 = None


def _merged_beta330_accumulate(weight, src_flat, offset, block):
    """Widen-accumulate one BF16 row block into weight.grad.

    Returns True when the grad was fully handled (node returns None).
    src_flat is the flattened contiguous BF16 dW; the weight's block
    starts at element offset and spans weight.numel() elements.
    """
    if (os.environ.get('MESH_BETA330', '1') != '1'
            or not isinstance(weight, nn.Parameter)
            or not weight.is_leaf
            or getattr(weight, '_backward_hooks', None)
            or getattr(weight, '_post_accumulate_grad_hooks', None)):
        _MERGED_BETA330_STATS['stock'] += 1
        return False
    with torch.no_grad():
        grad = weight.grad
        if grad is None:
            weight.grad = block.float()
            _MERGED_BETA330_STATS['assigned'] += 1
            return True
        if (_triton330 is not None and grad.dtype == torch.float32
                and grad.is_contiguous() and grad.shape == weight.shape):
            seg = src_flat[offset:offset + weight.numel()]
            _cast_accumulate330[(_triton330.cdiv(seg.numel(), 1024),)](
                seg, grad, seg.numel(), 1024, enable_fp_fusion=False)
            _MERGED_BETA330_STATS['fused'] += 1
            return True
    _MERGED_BETA330_STATS['stock'] += 1
    return False


class _MergedHProj(torch.autograd.Function):
    """All eight h-fed first-stage EDA projections as one GEMM.

    Replicates the harness's autocast semantics explicitly: FP32 h and FP32
    weights are cast once to BF16 (instead of once per nn.Linear with the
    autocast weight-cast cache disabled), one BF16 GEMM produces all eight
    outputs as last-dim slices of one buffer, and the b/c biases are added
    in BF16. Backward is one dgrad GEMM (no eight partial dh buffers to
    cast and add) and one wgrad GEMM whose row blocks are cast back to
    FP32 per weight, as the separate autocast cast-backwards did. The only
    numeric difference vs the separate linears is cuBLAS tile/split-K
    reassociation inside the three GEMMs. Saves (hc, Wc) BF16 copies via
    save_for_backward, the same tensors the eight autocast mms saved in
    aggregate (one hc instead of eight).
    """

    @staticmethod
    def forward(ctx, h, wq, wk, wv, we, wf, wb, wc, wg, bb, cb):
        ws = (wq, wk, wv, we, wf, wb, wc, wg)
        sizes = tuple(w.shape[0] for w in ws)
        Wc = torch.cat(ws, dim=0).to(torch.bfloat16)
        hc = h.to(torch.bfloat16)
        y = torch.nn.functional.linear(hc, Wc)
        outs = list(y.split(sizes, dim=-1))
        outs[5] = outs[5] + bb.to(torch.bfloat16)
        outs[6] = outs[6] + cb.to(torch.bfloat16)
        ctx.save_for_backward(hc, Wc)
        ctx.sizes = sizes
        ctx.weight_refs = ws
        return tuple(outs)

    @staticmethod
    def backward(ctx, gq, gk, gv, ge, gf, gb, gc, gg):
        hc, Wc = ctx.saved_tensors
        grads = (gq, gk, gv, ge, gf, gb, gc, gg)
        gy = torch.cat([torch.zeros(
                (hc.shape[0], hc.shape[1], n), device=hc.device,
                dtype=torch.bfloat16) if g is None
            else g.to(torch.bfloat16).contiguous()
            for g, n in zip(grads, ctx.sizes)], dim=-1)
        dh = None
        if ctx.needs_input_grad[0]:
            dh = torch.matmul(gy, Wc).to(torch.float32)
        dws = [None] * 8
        if any(ctx.needs_input_grad[1:9]):
            dW = torch.matmul(gy.reshape(-1, gy.shape[-1]).t(),
                              hc.reshape(-1, hc.shape[-1]))
            blocks = dW.split(ctx.sizes, dim=0)
            dW_flat = dW.reshape(-1)
            dws = []
            offset = 0
            for d, need, w in zip(blocks, ctx.needs_input_grad[1:9],
                                  ctx.weight_refs):
                if not need:
                    dws.append(None)
                elif _merged_beta330_accumulate(w, dW_flat, offset, d):
                    dws.append(None)
                else:
                    dws.append(d.to(torch.float32))
                offset += w.numel()
        dbb = (gb.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[9] and gb is not None else None)
        dcb = (gc.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[10] and gc is not None else None)
        return (dh, *dws, dbb, dcb)


_MERGED_W_CACHE: dict[tuple, tuple] = {}


def clear_merged_h_cache():
    _MERGED_W_CACHE.clear()


class _MergedHProjFP8(torch.autograd.Function):
    """Single-GEMM FP8 (SR on dX, exact BF16 dW) merged 8-projection EDA input linear.

    Caches the concatenated FP8 weight (fwd + transposed bwd) across microbatches of an update
    (keyed by weight _version), avoiding 16x concat+cast traffic AND keeping 1 single dW GEMM.
    """

    @staticmethod
    def forward(ctx, h, wq, wk, wv, we, wf, wb, wc, wg, bb, cb, mode, ordinal):
        from mesh.backends.spark_gb10.native.fp8_dense import quantize_rowwise_fp8
        from mesh.backends.spark_gb10.native.qp_dense import _quantize_act_cached
        ws = (wq, wk, wv, we, wf, wb, wc, wg)
        sizes = tuple(w.shape[0] for w in ws)
        N_tot = sum(sizes)
        K = h.shape[-1]
        B, T = h.shape[0], h.shape[1]
        h2d = h.reshape(-1, K)
        # Step-scoped weight cache keyed on id + version of wq (all 8 update together at optimizer step)
        key = ("fp8", id(wq), wq._version)
        hit = _MERGED_W_CACHE.get(key)
        if hit is None:
            Wc_bf = torch.cat(ws, dim=0).to(torch.bfloat16)
            wq_row, ws_row = quantize_rowwise_fp8(Wc_bf)
            w_col = wq_row.t()
            w_s_col = ws_row.t()
            wt_row, wts_row = quantize_rowwise_fp8(Wc_bf.t().contiguous())
            wt_col = wt_row.t()
            wt_s_col = wts_row.t()
            hit = (w_col, w_s_col, wt_col, wt_s_col)
            # Clear stale version for this module
            for k_old in [k for k in _MERGED_W_CACHE if k[0] == "fp8" and k[1] == id(wq)]:
                del _MERGED_W_CACHE[k_old]
            _MERGED_W_CACHE[key] = hit
        w_col, w_s_col, wt_col, wt_s_col = hit
        h_q, h_s, hc = _quantize_act_cached(h2d, need_bf16=True)
        y = torch._scaled_mm(
            h_q, w_col, scale_a=h_s, scale_b=w_s_col,
            out_dtype=torch.bfloat16, use_fast_accum=False,
        ).view(B, T, N_tot)
        outs = list(y.split(sizes, dim=-1))
        outs[5] = outs[5] + bb.to(torch.bfloat16)
        outs[6] = outs[6] + cb.to(torch.bfloat16)
        ctx.save_for_backward(hc)
        ctx.wt_cached = (wt_col, wt_s_col)
        ctx.sizes = sizes
        ctx.weight_refs = ws
        ctx.mode = mode
        ctx.ordinal = int(ordinal)
        ctx.bt = (B, T)
        return tuple(outs)

    @staticmethod
    def backward(ctx, gq, gk, gv, ge, gf, gb, gc, gg):
        from mesh.backends.sr_seed import current_sr_seed
        from mesh.backends.spark_gb10.native.qp_dense import quantize_rowwise_fp8_sr
        (hc,) = ctx.saved_tensors
        B, T = ctx.bt
        grads = (gq, gk, gv, ge, gf, gb, gc, gg)
        gy = torch.cat([torch.zeros(
                (B, T, n), device=hc.device, dtype=torch.bfloat16) if g is None
            else g.to(torch.bfloat16).contiguous()
            for g, n in zip(grads, ctx.sizes)], dim=-1)
        gy2d = gy.reshape(-1, gy.shape[-1])
        dh = None
        if ctx.needs_input_grad[0]:
            wt_col, wt_s_col = ctx.wt_cached
            if ctx.mode == "fp8_fwd_bf16_bwd":
                Wc = torch.cat(ctx.weight_refs, dim=0).to(torch.bfloat16)
                dh = torch.matmul(gy2d, Wc).view(B, T, -1).to(torch.float32)
            else:
                seed = current_sr_seed(ctx.ordinal, op_tag=0x301)
                gy_q, gy_s = quantize_rowwise_fp8_sr(gy2d, seed)
                dh = torch._scaled_mm(
                    gy_q, wt_col, scale_a=gy_s, scale_b=wt_s_col,
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                ).view(B, T, -1).to(torch.float32)
        dws = [None] * 8
        if any(ctx.needs_input_grad[1:9]):
            dW = torch.matmul(gy2d.t(), hc)
            blocks = dW.split(ctx.sizes, dim=0)
            dW_flat = dW.reshape(-1)
            dws = []
            offset = 0
            for d, need, w in zip(blocks, ctx.needs_input_grad[1:9], ctx.weight_refs):
                if not need:
                    dws.append(None)
                elif _merged_beta330_accumulate(w, dW_flat, offset, d):
                    dws.append(None)
                else:
                    dws.append(d.to(torch.float32))
                offset += w.numel()
        dbb = (gb.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[9] and gb is not None else None)
        dcb = (gc.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[10] and gc is not None else None)
        return (dh, *dws, dbb, dcb, None, None)


class _MergedHProjNVFP4(torch.autograd.Function):
    """Single-GEMM NVFP4 (RHT-16 / 2D, SR on dX, exact BF16 dW) merged 8-projection EDA input linear."""

    @staticmethod
    def forward(ctx, h, wq, wk, wv, we, wf, wb, wc, wg, bb, cb, rht, block2d, ordinal):
        from mesh.backends.sr_seed import derive_sr_seed, get_sr_context
        from mesh.backends.spark_gb10.native import nvfp4_dense
        ext = nvfp4_dense.load_extension()
        ws = (wq, wk, wv, we, wf, wb, wc, wg)
        sizes = tuple(w.shape[0] for w in ws)
        N_tot = sum(sizes)
        N_pad = ((N_tot + 63) // 64) * 64
        K = h.shape[-1]
        B, T = h.shape[0], h.shape[1]
        M = B * T
        h2d = h.reshape(M, K)
        key = ("nvfp4", id(wq), wq._version, bool(rht), bool(block2d))
        hit = _MERGED_W_CACHE.get(key)
        if hit is None:
            Wc_bf = torch.cat(ws, dim=0).to(torch.bfloat16)
            if N_pad > N_tot:
                Wc_bf = torch.nn.functional.pad(Wc_bf, (0, 0, 0, N_pad - N_tot))
            run_seed, upd, _ = get_sr_context()
            rht_seed_fwd = derive_sr_seed(run_seed, upd, 0, -1, 0x101) & 0x7FFFFFFF
            rht_seed_bwd = derive_sr_seed(run_seed, upd, 0, int(ordinal), 0x302) & 0x7FFFFFFF
            if block2d and not rht:
                res = ext.quantize_nvfp4_2d_weight(Wc_bf)
                fwd_w = (res[0], res[1], res[2])
                bwd_w = (res[3], res[4], res[5])
            else:
                fwd_w = tuple(ext.quantize_nvfp4(Wc_bf, True, False, 0, bool(rht), rht_seed_fwd))
                bwd_w = tuple(ext.quantize_nvfp4(Wc_bf.t().contiguous(), True, False, 0, bool(rht), rht_seed_bwd))
            hit = (fwd_w, bwd_w, rht_seed_fwd, rht_seed_bwd)
            for k_old in [k for k in _MERGED_W_CACHE if k[0] == "nvfp4" and k[1] == id(wq)]:
                del _MERGED_W_CACHE[k_old]
            _MERGED_W_CACHE[key] = hit
        fwd_w, bwd_w, rht_seed_fwd, rht_seed_bwd = hit
        hc, (hq, hsf, hsc) = nvfp4_dense._quantize_act_nvfp4_cached(h2d, bool(rht), rht_seed_fwd)
        y = ext.nvfp4_gemm(fwd_w[0], fwd_w[1], fwd_w[2], hq, hsf, hsc, N_pad, M, K)
        if N_pad > N_tot:
            y = y[:, :N_tot]
        y = y.view(B, T, N_tot)
        outs = list(y.split(sizes, dim=-1))
        outs[5] = outs[5] + bb.to(torch.bfloat16)
        outs[6] = outs[6] + cb.to(torch.bfloat16)
        ctx.save_for_backward(hc)
        ctx.bwd_w = bwd_w
        ctx.rht = bool(rht)
        ctx.rht_seed_bwd = rht_seed_bwd
        ctx.sizes = sizes
        ctx.n_tot = N_tot
        ctx.n_pad = N_pad
        ctx.weight_refs = ws
        ctx.ordinal = int(ordinal)
        ctx.bt = (B, T)
        return tuple(outs)

    @staticmethod
    def backward(ctx, gq, gk, gv, ge, gf, gb, gc, gg):
        from mesh.backends.sr_seed import current_sr_seed
        from mesh.backends.spark_gb10.native import nvfp4_dense
        (hc,) = ctx.saved_tensors
        B, T = ctx.bt
        M, K = hc.shape
        grads = (gq, gk, gv, ge, gf, gb, gc, gg)
        gy = torch.cat([torch.zeros(
                (B, T, n), device=hc.device, dtype=torch.bfloat16) if g is None
            else g.to(torch.bfloat16).contiguous()
            for g, n in zip(grads, ctx.sizes)], dim=-1)
        gy2d = gy.reshape(M, ctx.n_tot)
        dh = None
        if ctx.needs_input_grad[0]:
            ext = nvfp4_dense.load_extension()
            gy_pad = torch.nn.functional.pad(gy2d, (0, ctx.n_pad - ctx.n_tot)) if ctx.n_pad > ctx.n_tot else gy2d
            seed = current_sr_seed(ctx.ordinal, op_tag=0x303)
            goq, gosf, gosc = ext.quantize_nvfp4(gy_pad, False, True, seed, ctx.rht, ctx.rht_seed_bwd)
            bw = ctx.bwd_w
            dh = ext.nvfp4_gemm(bw[0], bw[1], bw[2], goq, gosf, gosc, K, M, ctx.n_pad).view(B, T, K).to(torch.float32)
        dws = [None] * 8
        if any(ctx.needs_input_grad[1:9]):
            if nvfp4_dense._NVFP4_DW and (M % 64 == 0) and (K % 16 == 0):
                ext = nvfp4_dense.load_extension()
                gy_pad_dw = torch.nn.functional.pad(gy2d, (0, ctx.n_pad - ctx.n_tot)) if ctx.n_pad > ctx.n_tot else gy2d
                seed_dw = current_sr_seed(ctx.ordinal, op_tag=0x304)
                xt_q, xt_sf, xt_sc = ext.quantize_nvfp4_t(hc, True, False, 0)
                got_q, got_sf, got_sc = ext.quantize_nvfp4_t(gy_pad_dw, False, True, seed_dw)
                dW = ext.nvfp4_gemm(xt_q, xt_sf, xt_sc, got_q, got_sf, got_sc, K, ctx.n_pad, M)
                if ctx.n_pad > ctx.n_tot:
                    dW = dW[:ctx.n_tot].contiguous()
            else:
                dW = torch.matmul(gy2d.t(), hc)
            blocks = dW.split(ctx.sizes, dim=0)
            dW_flat = dW.reshape(-1)
            dws = []
            offset = 0
            for d, need, w in zip(blocks, ctx.needs_input_grad[1:9], ctx.weight_refs):
                if not need:
                    dws.append(None)
                elif _merged_beta330_accumulate(w, dW_flat, offset, d):
                    dws.append(None)
                else:
                    dws.append(d.to(torch.float32))
                offset += w.numel()
        dbb = (gb.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[9] and gb is not None else None)
        dcb = (gc.sum(dim=(0, 1)).to(torch.float32)
               if ctx.needs_input_grad[10] and gc is not None else None)
        return (dh, *dws, dbb, dcb, None, None, None)


def _merged_h_projections(m, h):
    """Merged first-stage projections, or None to use the separate linears.

    Eligible only for the measured harness configuration: CUDA, BF16
    autocast active, FP32 h/weights/biases. Every other case keeps the
    exact pre-existing per-linear path. When q_proj is wrapped by
    QPDenseLinear or NVFP4Linear, runs the single-GEMM FP8-SR or NVFP4
    merged projection with step-cached quantized weights.
    """
    if not (h.is_cuda and h.ndim == 3 and h.dtype == torch.float32):
        return None
    try:
        try:
            ac = torch.is_autocast_enabled('cuda')
        except TypeError:
            ac = torch.is_autocast_enabled()
        if not ac:
            return None
        get_dt = getattr(torch, 'get_autocast_dtype', None)
        dt = get_dt('cuda') if get_dt is not None else torch.get_autocast_gpu_dtype()
    except Exception:
        return None
    if dt != torch.bfloat16:
        return None
    ws = (m.q_proj.weight, m.k_proj.weight, m.v_proj.weight,
          m.e_proj[0].weight, m.f_proj[0].weight,
          m.b_proj.weight, m.c_proj.weight, m.g_proj[0].weight)
    K = h.shape[-1]
    if any(w.dtype != torch.float32 or w.ndim != 2 or w.shape[1] != K
           for w in ws):
        return None
    if (m.b_proj.bias.dtype != torch.float32
            or m.c_proj.bias.dtype != torch.float32
            or m.b_proj.bias.shape != (ws[5].shape[0],)
            or m.c_proj.bias.shape != (ws[6].shape[0],)):
        return None
    q_cls = type(m.q_proj).__name__
    ordinal = int(getattr(m.q_proj, "ordinal", 0))
    if q_cls == "QPDenseLinear" and sum(w.shape[0] for w in ws) % 16 == 0 and K % 16 == 0:
        return _MergedHProjFP8.apply(h, *ws, m.b_proj.bias, m.c_proj.bias, m.q_proj.mode, ordinal)
    if q_cls == "NVFP4Linear" and K % 64 == 0:
        return _MergedHProjNVFP4.apply(h, *ws, m.b_proj.bias, m.c_proj.bias, m.q_proj.rht, m.q_proj.block2d, ordinal)
    return _MergedHProj.apply(h, *ws, m.b_proj.bias, m.c_proj.bias)


class _CausalConv(nn.Conv1d):
    def __init__(self, channels):
        super().__init__(channels, channels, 4, groups=channels, bias=False)

    def forward(self, x, doc_start=None):
        if doc_start is None:
            y = super().forward(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2)
        elif (x.is_cuda and x.ndim == 3 and x.dtype in (torch.bfloat16, torch.float32)
              and self.weight.dtype in (torch.bfloat16, torch.float32)
              and self.weight.shape == (x.shape[2], 1, 4)
              and doc_start.shape == x.shape[:2]
              and doc_start.dtype in (torch.int32, torch.int64)):
            w = self.weight.reshape(x.shape[2], 4).contiguous()
            # Row-strided slices (merged-projection outputs) are read in
            # place via the kernels' SX stride; anything else is made
            # contiguous exactly as before.
            if not (x.stride(2) == 1 and x.stride(1) >= x.shape[2]
                    and x.stride(0) == x.shape[1] * x.stride(1)):
                x = x.contiguous()
            return _DocCausalConvSilu.apply(
                x, w,
                doc_start.to(torch.int32).contiguous().view(-1))
        else:
            # Fixed-shape taps: no data-dependent host work, including replay.
            T = x.shape[1]
            positions = torch.arange(T, device=x.device)
            padded = F.pad(x, (0, 0, 3, 0))
            y = torch.zeros_like(x)
            for tap in range(4):
                valid = (positions - (3 - tap))[None, :] >= doc_start
                y = y + padded[:, tap:tap + T] * valid[..., None] * self.weight[:, 0, tap]
        return F.silu(y)


class _OutputNorm(_RMSNorm):
    def forward(self, x, gate):
        if (x.is_cuda and gate.is_cuda and x.ndim >= 2 and gate.shape == x.shape
                and x.dtype in (torch.bfloat16, torch.float32)
                and gate.dtype in (torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.bfloat16, torch.float32)
                and self.weight.shape == (x.shape[-1],) and x.shape[-1] <= 8192):
            return _FusedRMSNorm.apply(x.contiguous(), self.weight,
                                       gate.contiguous(), float(self.eps))
        # Proxy _SiluRMSNorm: division by sqrt, per head, in fp32.
        xf = x.float()
        r = xf.square().mean(-1, keepdim=True).add(self.eps).sqrt()
        return (xf / r * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class _EDAMixer(nn.Module):
    def __init__(self, d_model, n_heads, head_dim, erase_rank, decay_rank, onorm_eps):
        super().__init__()
        C = n_heads * head_dim
        # Construction AND module traversal order match the proxy's RNG draws.
        self.q_proj = nn.Linear(d_model, C, bias=False)
        self.k_proj = nn.Linear(d_model, C, bias=False)
        self.v_proj = nn.Linear(d_model, C, bias=False)
        self.e_proj = nn.Sequential(nn.Linear(d_model, n_heads * erase_rank, bias=False),
                                    nn.Linear(n_heads * erase_rank, C, bias=False))
        self.f_proj = nn.Sequential(nn.Linear(d_model, n_heads * decay_rank, bias=False),
                                    nn.Linear(n_heads * decay_rank, C, bias=False))
        self.c_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        self.A_log = nn.Parameter(torch.empty(n_heads, dtype=torch.float32).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(C) * (math.log(.1) - math.log(.001)) + math.log(.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log._no_weight_decay = self.dt_bias._no_weight_decay = True
        self.q_conv1d, self.k_conv1d, self.v_conv1d = _CausalConv(C), _CausalConv(C), _CausalConv(C)
        self.g_proj = nn.Sequential(nn.Linear(d_model, head_dim, bias=False),
                                    nn.Linear(head_dim, C, bias=True))
        self.o_norm = _OutputNorm(head_dim, onorm_eps)
        self.o_proj = nn.Linear(C, d_model, bias=False)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.constant_(self.c_proj.bias, -2.)


class EDALayer(nn.Module):
    def __init__(self, d_model, n_heads, head_dim, *, chunk_size=64,
                 erase_rank=16, decay_rank=None, gate_lower=-5.0,
                 onorm_eps=1e-6, scale_mode="dk^-0.5", backend="auto"):
        super().__init__()
        decay_rank = 16 if decay_rank is None else decay_rank
        if min(d_model, n_heads, head_dim, erase_rank, decay_rank, chunk_size) <= 0:
            raise ValueError("EDA dimensions and ranks must be positive")
        if erase_rank != 16 or decay_rank != 16 or gate_lower != -5.0 or scale_mode != "dk^-0.5":
            raise ValueError("EDA requires erase/decay_rank=16, gate_lower=-5, scale_mode=dk^-0.5")
        if onorm_eps != 1e-6:
            raise ValueError("EDA requires proxy onorm_eps=1e-6")
        if chunk_size not in (32, 64):
            raise ValueError("KDA chunk_size must be 32 or 64")
        self.n_heads, self.head_dim = n_heads, head_dim
        self.chunk_size, self.backend = chunk_size, backend
        if backend in ('fla_kda_2t_graph', 'flashqla_eda'):
            doc_context.register_eda_graph_layer(self)
        self.scale = head_dim ** -.5  # proxy scale; paper Eq.22 unspecified.
        self.norm = _RMSNorm(d_model)
        self._fast_impl = _EDAMixer(d_model, n_heads, head_dim, erase_rank, decay_rank, onorm_eps)

    def forward(self, x, *, cu_seqlens=None, max_seqlen=None):
        from mesh.backends.spark_gb10.graph.eda_kernels import eda_recurrence
        from mesh.backends.spark_gb10.graph.eda_docmask import build_resets
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        m = self._fast_impl
        h = self.norm(x)
        # Current doc_context API has no component argument; GDN2 uses current().
        docs = doc_context.current()
        if docs is not None and (docs.shape != x.shape[:2] or docs.device != x.device):
            raise RuntimeError("EDA doc_start must match the input batch, sequence and device")
        if docs is not None and cu_seqlens is not None:
            raise RuntimeError("EDA cannot combine doc_context and cu_seqlens")
        if cu_seqlens is not None:
            if B != 1:
                raise ValueError("packed EDA expects batch size 1")
            positions = torch.arange(T, device=x.device)
            starts = cu_seqlens[:-1].to(device=x.device)
            docs = torch.where(positions[None, :] >= starts[:, None], starts[:, None], 0).amax(0)[None, :]
        plan = (doc_context.eda_graph_current()
                if docs is not None and self.backend in ('fla_kda_2t_graph', 'flashqla_eda')
                and cu_seqlens is None else None)
        if docs is not None and self.backend == 'fla_kda_2t':
            # The harness stages exact, compact offsets once for its static
            # documents, avoiding worst-case B*T sequence-state padding.
            plan = getattr(docs, '_mesh_eda_eager', None)
        reset = build_resets(docs, T) if docs is not None and plan is None else None
        merged = _merged_h_projections(m, h)
        if merged is not None:
            qp, kp, vp, e0, f0, bp, cp, g0 = merged
            e_mid, f_mid, g_mid = m.e_proj[1](e0), m.f_proj[1](f0), m.g_proj[1](g0)
            beta, gamma = bp.float().sigmoid(), cp.float().sigmoid()
        else:
            qp, kp, vp = m.q_proj(h), m.k_proj(h), m.v_proj(h)
            e_mid, f_mid, g_mid = m.e_proj(h), m.f_proj(h), m.g_proj(h)
            beta, gamma = m.b_proj(h).float().sigmoid(), m.c_proj(h).float().sigmoid()
        # [l2bf16_346] When the recurrence will consume q/k/e in BF16
        # anyway (bf16qkv298 below + the x.to(v.dtype) harmonization in
        # eda_recurrence), have the L2 epilogues store BF16 directly:
        # deletes the fwd .to(bfloat16) casts and their bwd widenings
        # (iter345 ops table: copy_ [1,4096,16,128] 60x fwd / 72x bwd).
        # Bit-identical: same FP32 math, RNE store, in-kernel widen.
        _l2bf16_346 = (x.is_cuda
                       and os.environ.get('MESH_EDA_BF16QKV298', '1') == '1'
                       and os.environ.get('MESH_L2BF16_346', '1') == '1')
        if _l2bf16_346 and not globals().get('_L2BF16_346_ANNOUNCED'):
            globals()['_L2BF16_346_ANNOUNCED'] = True
            print('[l2bf16_346] BF16-out L2 epilogues for q/k/e '
                  '(cast nodes deleted)', flush=True)
        q = _conv_then_l2(m.q_conv1d, qp, docs, B, T, H, D,
                          out_bf16=_l2bf16_346)
        if q is None:
            q = _l2_normalize_lastdim(
                m.q_conv1d(qp, docs).reshape(B, T, H, D),
                out_bf16=_l2bf16_346)
        k = _conv_then_l2(m.k_conv1d, kp, docs, B, T, H, D,
                          out_bf16=_l2bf16_346)
        if k is None:
            k = _l2_normalize_lastdim(
                m.k_conv1d(kp, docs).reshape(B, T, H, D),
                out_bf16=_l2bf16_346)
        v = m.v_conv1d(vp, docs).reshape(B, T, H, D)
        e = _l2_normalize_lastdim(e_mid.reshape(B, T, H, D),
                                  out_bf16=_l2bf16_346)
        log_decay = eda_safe_gate(f_mid.reshape(B, T, H, D),
                                  m.dt_bias.view(H, D), m.A_log,
                                  ell=-5.0, gate_eps=0.0)
        # ED-14: recurrence operands remain FP32, including under the learner's
        # BF16 projection autocast. Do not round normalized q/k/e to BF16.
        # [bf16qkv298] Rule-38(d) owner-sanctioned exception, CUDA only:
        # q/k/v enter the recurrence in BF16 (e rounds with k via the
        # x.to(v.dtype) harmonization in eda_recurrence); log_decay/beta/
        # gamma and all state accumulation stay FP32. CPU keeps ED-14.
        # MESH_EDA_BF16QKV298=0 restores the FP32 call verbatim.
        _bf16qkv298 = (x.is_cuda
                       and os.environ.get('MESH_EDA_BF16QKV298', '1') == '1')
        if _bf16qkv298 and not globals().get('_BF16QKV298_ANNOUNCED'):
            globals()['_BF16QKV298_ANNOUNCED'] = True
            print('[bf16qkv298] BF16 q/k/v EDA recurrence operands '
                  '(gates/state FP32)', flush=True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            if _bf16qkv298:
                o, _ = eda_recurrence(q.to(torch.bfloat16),
                                      k.to(torch.bfloat16),
                                      v.to(torch.bfloat16),
                                      e if _l2bf16_346 else e.float(),
                                      log_decay.float(), beta.float(), gamma.float(),
                                      cu_seqlens=plan, reset=reset, scale=self.scale, backend=self.backend)
            else:
                o, _ = eda_recurrence(q.float(), k.float(), v.float(), e.float(),
                                      log_decay.float(), beta.float(), gamma.float(),
                                      cu_seqlens=plan, reset=reset, scale=self.scale, backend=self.backend)
        o = m.o_norm(o.to(v.dtype), g_mid.reshape(B, T, H, D))
        branch = m.o_proj(o.reshape(B, T, H * D))
        return branch if getattr(self, "_spark_return_delta", False) else x + branch
