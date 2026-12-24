"""Isolated packed expert layer; production never imports this module.

BF16 expert execution and FP32 adapter masters. Four batched matrix products
replace 4*E adapter products. Frozen base callbacks each become one autograd
node. Routing combines in FP32; input gradients also reduce in FP32 before one
BF16 rounding, deliberately differing from the old per-expert BF16 accumulation.
No claim of bitwise equivalence to that older accumulation order is made.
"""
from dataclasses import dataclass
from typing import Protocol
import torch
from torch import nn


@dataclass
class RoutePlan:
    counts: tuple
    indices: torch.Tensor  # [tokens, topk] -> flattened padded expert row
    rows: torch.Tensor     # [experts, capacity] -> token, -1 for padding
    slot_order: torch.Tensor  # expert-ascending slots per token
    capacity: int

    @property
    def experts(self):
        return len(self.counts)


def plan_routes(chosen, experts, alignment=16):
    """One host count transfer, no per-expert nonzero or scalar reads."""
    if chosen.ndim != 2 or chosen.dtype != torch.int64:
        raise ValueError('chosen must be int64 [tokens, topk]')
    if not chosen.numel() or alignment < 1:
        raise ValueError('nonempty routes and positive alignment required')
    flat = chosen.reshape(-1)
    counts_device = torch.bincount(flat, minlength=experts)
    counts = tuple(counts_device.cpu().tolist())
    if len(counts) != experts:
        raise ValueError('route expert id outside bank')
    capacity = ((max(counts) + alignment - 1) // alignment) * alignment
    order = flat.argsort(stable=True)
    ids = flat.index_select(0, order)
    offsets = counts_device.cumsum(0) - counts_device
    local_rows = torch.arange(flat.numel(), device=flat.device) - offsets[ids]
    destinations = ids * capacity + local_rows
    indices = torch.empty_like(flat)
    indices.scatter_(0, order, destinations)
    rows = torch.full((experts * capacity,), -1, dtype=torch.int64, device=flat.device)
    rows.scatter_(0, destinations, order // chosen.shape[1])
    return RoutePlan(counts, indices.reshape_as(chosen), rows.reshape(experts, capacity),
                     chosen.argsort(dim=-1, stable=True), capacity)


def _cuda_ops(tensor):
    if tensor.is_cuda:
        from . import routing_kernels
        return routing_kernels
    return None


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        ctx.plan = plan
        ctx.dtype = x.dtype
        ops = _cuda_ops(x)
        if ops:
            return ops.dispatch(x, plan.rows)
        rows = plan.rows.reshape(-1)
        out = x[rows.clamp_min(0)].clone()
        out[rows < 0] = 0
        return out.reshape(plan.experts, plan.capacity, x.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        plan = ctx.plan
        ops = _cuda_ops(dy)
        if ops:
            return ops.dispatch_backward(dy, plan.indices, plan.slot_order), None
        values = dy.reshape(-1, dy.shape[-1])[plan.indices].float()
        out = torch.zeros_like(values[:, 0])
        for k in range(plan.indices.shape[1]):
            slot = plan.slot_order[:, k]
            out = out + values[torch.arange(out.shape[0]), slot]
        return out.to(ctx.dtype), None


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, weights, plan):
        if weights.dtype != torch.float32:
            raise ValueError('router weights must be FP32')
        ctx.plan = plan
        ctx.save_for_backward(y, weights)
        ops = _cuda_ops(y)
        if ops:
            return ops.combine(y, weights, plan.indices, plan.slot_order)
        values = y.reshape(-1, y.shape[-1])[plan.indices].float()
        out = torch.zeros_like(values[:, 0])
        for k in range(plan.indices.shape[1]):
            slot = plan.slot_order[:, k]
            row = torch.arange(out.shape[0])
            out = out + values[row, slot] * weights[row, slot, None]
        return out

    @staticmethod
    def backward(ctx, dy):
        y, weights = ctx.saved_tensors
        plan = ctx.plan
        ops = _cuda_ops(y)
        if ops:
            gy, gw = ops.combine_backward(dy, y, weights, plan.indices)
            return gy, gw, None
        values = y.reshape(-1, y.shape[-1])[plan.indices].float()
        gw = (values * dy.float()[:, None]).sum(-1)
        gy = torch.zeros_like(y).reshape(-1, y.shape[-1])
        gy[plan.indices.reshape(-1)] = (dy.float()[:, None] * weights[..., None]).reshape(-1, y.shape[-1]).to(y.dtype)
        return gy.reshape_as(y), gw, None


class FrozenBackend(Protocol):
    def forward(self, x, counts, which): ...
    def backward(self, dy, counts, which, step): ...


class FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, backend, counts, which, step):
        ctx.backend, ctx.counts, ctx.which, ctx.step = backend, counts, which, step
        return backend.forward(x, counts, which)

    @staticmethod
    def backward(ctx, dy):
        dx = ctx.backend.backward(dy.to(torch.bfloat16).contiguous(), ctx.counts, ctx.which, ctx.step)
        return dx, None, None, None, None


class PackedExpertLayer(nn.Module):
    """Top-k expert stage, omitting router, trunk norm and latent projections.

    Grouped FP32 master tensors use one optimizer state each. With all experts
    active and block-aligned adapter sizes this matches old AdamW8bit block
    boundaries. Empty experts are rejected in training by default: a packed
    optimizer otherwise decays their weights/momenta unlike grad=None baseline.
    """
    def __init__(self, experts, din, hidden, rank, backend, device='cuda', require_all_active=True, initialize=True):
        super().__init__()
        self.expert_count, self.din, self.hidden, self.rank = experts, din, hidden, rank
        self.backend = backend
        self.require_all_active = require_all_active
        self.up_A = nn.Parameter(torch.empty(experts, rank, din, device=device, dtype=torch.float32))
        self.up_B = nn.Parameter(torch.empty(experts, hidden, rank, device=device, dtype=torch.float32))
        self.dn_A = nn.Parameter(torch.empty(experts, rank, hidden, device=device, dtype=torch.float32))
        self.dn_B = nn.Parameter(torch.empty(experts, din, rank, device=device, dtype=torch.float32))
        if initialize:
            with torch.no_grad():
                self.up_A.normal_(0, .01); self.dn_A.normal_(0, .01)
                self.up_B.normal_(0, .001); self.dn_B.normal_(0, .001)
        self.last_counts = None

    @classmethod
    def from_experts(cls, experts, backend, require_all_active=True):
        e0 = experts[0]
        obj = cls(len(experts), e0.base.Din, e0.base.W, e0.up_A.shape[0], backend,
                  e0.up_A.device, require_all_active, initialize=False)
        with torch.no_grad():
            for name in ('up_A', 'up_B', 'dn_A', 'dn_B'):
                p = getattr(obj, name)
                for i, expert in enumerate(experts):
                    p[i].copy_(getattr(expert, name))
        return obj

    def projection(self, x, counts, which, step):
        base = FrozenProjection.apply(x, self.backend, counts, which, step)
        # Explicit BF16 intermediates and master casts preserve adapter recipe.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = torch.bmm(x, getattr(self, which + '_A').bfloat16().transpose(1, 2))
            adapted = torch.bmm(z, getattr(self, which + '_B').bfloat16().transpose(1, 2))
        return base + adapted

    def forward(self, x, chosen, weights, step=0, plan=None):
        if x.dtype != torch.bfloat16:
            raise ValueError('expert inputs must be BF16')
        plan = plan or plan_routes(chosen, self.expert_count)
        if self.training and self.require_all_active and min(plan.counts) == 0:
            raise ValueError('inactive experts change packed optimizer semantics; use smaller bank or explicit opt-in')
        self.last_counts = plan.counts
        packed = Dispatch.apply(x, plan)
        pre = self.projection(packed, plan.counts, 'up', step)
        if pre.is_cuda:
            from .routing_kernels import ReLU2
            hidden = ReLU2.apply(pre)
        else:
            hidden = pre.float().relu().square().bfloat16()
        y = self.projection(hidden, plan.counts, 'dn', step)
        return Combine.apply(y, weights, plan)


class DenseReferenceBackend:
    """BF16 frozen dense oracle for tests; never a sparse-performance result."""
    def __init__(self, up, dn):
        self.up, self.dn = up.bfloat16(), dn.bfloat16()

    def forward(self, x, counts, which):
        return torch.bmm(x, getattr(self, which).transpose(1, 2))

    def backward(self, dy, counts, which, step):
        return torch.bmm(dy, getattr(self, which))


class TernaryCpuBackend:
    """Memory-bounded CPU ternary frozen backend for full-width shapes.

    Retains int8 ternary codes and scalar FP32 scales without materializing all experts in BF16/FP32 at once;
    computes each active expert's BF16 projection on demand with identical arithmetic to DenseReferenceBackend.
    """
    def __init__(self, up_codes, dn_codes, up_scales, dn_scales):
        self.up_codes, self.dn_codes = up_codes, dn_codes
        self.up_scales, self.dn_scales = up_scales, dn_scales

    def forward(self, x, counts, which):
        codes = self.up_codes if which == 'up' else self.dn_codes
        scales = self.up_scales if which == 'up' else self.dn_scales
        out = torch.zeros((x.shape[0], x.shape[1], codes.shape[1]), dtype=x.dtype, device=x.device)
        for e, c in enumerate(counts):
            if c > 0:
                w = (codes[e].float() * scales[e]).bfloat16()
                out[e, :c] = torch.matmul(x[e, :c], w.transpose(0, 1))
        return out

    def backward(self, dy, counts, which, step):
        codes = self.up_codes if which == 'up' else self.dn_codes
        scales = self.up_scales if which == 'up' else self.dn_scales
        dx = torch.zeros((dy.shape[0], dy.shape[1], codes.shape[2]), dtype=dy.dtype, device=dy.device)
        for e, c in enumerate(counts):
            if c > 0:
                w = (codes[e].float() * scales[e]).bfloat16()
                dx[e, :c] = torch.matmul(dy[e, :c], w)
        return dx
