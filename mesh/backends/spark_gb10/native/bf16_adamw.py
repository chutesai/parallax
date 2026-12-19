"""BF16-m / FP32-v fused Triton AdamW for GB10 UMA memory relief.

Stores AdamW first moment m in bfloat16 (1-beta1 = 0.1 >> bf16 ULP 0.0078)
while preserving second moment v in fp32 (preventing beta2=0.999 rounding
stall where 0.001 < bf16 ULP 0.0078) and fp32 master parameters/compute.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sqrt_rn(x):
    return tl.inline_asm_elementwise("sqrt.rn.f32 $0, $1;", "=f,f", [x],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _bf16_row_adamw_kernel(
    P, G, M, V, CLIP, SCALE, MASK, N, ROW: tl.constexpr,
    B1: tl.constexpr, B2: tl.constexpr, EPS: tl.constexpr,
    DECAY, B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < N
    row = i // ROW
    g = tl.load(G + i, valid, other=0).to(tl.float32) * tl.load(CLIP)
    if G.dtype.element_ty == tl.float32:
        tl.store(G + i, g, valid)
    m0 = tl.load(M + i, valid, other=0).to(tl.float32) * B1
    v0 = tl.load(V + i, valid, other=0).to(tl.float32) * B2
    m = tl.fma(g, 1.0 - B1, m0)
    v = tl.fma(g * g, 1.0 - B2, v0)
    tl.store(M + i, m.to(tl.bfloat16), valid)
    tl.store(V + i, v, valid)
    update = tl.div_rn(m, _sqrt_rn(v) + EPS)
    mask = tl.load(MASK + row, valid, other=0)
    delta = (-tl.load(SCALE + row, valid, other=0) * mask) * update
    p = tl.load(P + i, valid, other=0).to(tl.float32)
    if DECAY != 0.0:
        p = p * (1.0 - mask * DECAY)
    if P.dtype.element_ty == tl.bfloat16:
        delta = delta.to(tl.bfloat16).to(tl.float32)
    tl.store(P + i, (p + delta).to(P.dtype.element_ty), valid)


@triton.jit
def _bf16_trunk_adamw_kernel(
    P, G, M, V, N,
    B1: tl.constexpr, B2: tl.constexpr, EPS: tl.constexpr,
    DECAY, STEP, BC2, B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < N
    p = tl.load(P + i, valid, other=0).to(tl.float32) * DECAY
    g = tl.load(G + i, valid, other=0).to(tl.float32)
    old_m = tl.load(M + i, valid, other=0).to(tl.float32)
    m = tl.fma(1.0 - B1, g - old_m, old_m)
    v = tl.fma(1.0 - B2, g * g, tl.load(V + i, valid, other=0).to(tl.float32) * B2)
    denom = tl.div_rn(_sqrt_rn(v), BC2) + EPS
    p = tl.fma(STEP, tl.div_rn(m, denom), p)
    tl.store(P + i, p.to(P.dtype.element_ty), valid)
    tl.store(M + i, m.to(tl.bfloat16), valid)
    tl.store(V + i, v, valid)


def bf16_row_adamw(parameter, gradient, m, v, clip, scale, mask, *, beta1, beta2, eps, decay=0.0):
    n = parameter.numel()
    _bf16_row_adamw_kernel[(triton.cdiv(n, 1024),)](
        parameter, gradient, m, v, clip, scale, mask, n, parameter[0].numel(),
        beta1, beta2, eps, decay, 1024, enable_fp_fusion=False,
    )


class BF16MomentTrunkAdamW:
    """Drop-in trunk AdamW storing m, v in bfloat16 with fp32 compute & master params."""
    def __init__(self, params, *, lr: float = 3e-5, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.step_count = 0
        self.m = [torch.zeros(p.shape, device=p.device, dtype=torch.bfloat16) for p in self.params]
        self.v = [torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in self.params]

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        decay = 1.0 - self.lr * self.wd
        step_size = -(self.lr / (1.0 - self.beta1 ** self.step_count))
        bc2 = (1.0 - self.beta2 ** self.step_count) ** 0.5
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            n = p.numel()
            _bf16_trunk_adamw_kernel[(triton.cdiv(n, 1024),)](
                p, g.contiguous(), m, v, n,
                self.beta1, self.beta2, self.eps, decay, step_size, bc2, 1024,
                enable_fp_fusion=False,
            )
            torch.autograd.graph.increment_version(p)


def convert_adapter_optimizer_to_bf16(adapter_opt):
    """Convert FederatedReLoRAAdamW moments to bf16-m / fp32-v and install bf16_row_adamw hook."""
    for pid, (m, v) in list(adapter_opt.moments.items()):
        adapter_opt.moments[pid] = (m.to(torch.bfloat16), v.to(torch.float32))
        del m, v
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def cell(self, runtime, parameter, clip, scale, mask, lr):
        del runtime
        m, v = self.moments[id(parameter)]
        bf16_row_adamw(
            parameter,
            parameter.grad,
            m,
            v,
            clip,
            scale,
            mask,
            beta1=self.config.beta1,
            beta2=self.config.beta2,
            eps=self.config.eps,
            decay=lr * self.config.adapter_weight_decay,
        )
        if parameter.grad.dtype == torch.float32:
            torch.autograd.graph.increment_version(parameter.grad)
        torch.autograd.graph.increment_version(parameter)

    adapter_opt._custom_adamw_param_step = cell
