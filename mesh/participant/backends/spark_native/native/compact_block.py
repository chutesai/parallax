"""Selective cheap recomputation; preserves qualified native projections."""
import types
import torch
import triton
from . import routing_kernels
from .fused_expand import expand_add_relu
from .fused_expand_v2 import expand_join
from .bucketed import plan_buckets, BucketBackend
from .pointer_routing import PointerDispatch, PointerCombine


def relu2(pre):
    h = torch.empty_like(pre)
    routing_kernels._relu[(triton.cdiv(pre.numel(), 256),)](
        pre, pre, h, pre.numel(), False, 256, enable_fp_fusion=False)
    return h


class CompactBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up_A, up_B, dn_A, dn_B, backend, counts, step,
                original_x, rows, policy):
        with torch.autocast('cuda', enabled=False):
            a, b, c, d = [v.bfloat16() for v in (up_A, up_B, dn_A, dn_B)]
            upbase = backend.forward(x, counts, 'up')
            zu = torch.bmm(x, a.transpose(1, 2))
            pre, h = expand_add_relu(zu, b, upbase)
            del upbase
            dnbase = backend.forward(h, counts, 'dn')
            zd = torch.bmm(h, c.transpose(1, 2))
            y = expand_join(zd, d, dnbase)
        ctx.backend, ctx.counts, ctx.step = backend, counts, step
        ctx.policy, ctx.xshape = policy, tuple(x.shape)
        # policy1 regenerates h; policy2 also reconstructs dispatched x;
        # policy3 additionally recasts the unchanged FP32 adapter masters.
        source = original_x if policy >= 2 else x
        factors = (up_A, up_B, dn_A, dn_B) if policy >= 3 else (a, b, c, d)
        ctx.save_for_backward(source, rows, zu, pre, zd, *factors)
        return y

    @staticmethod
    def backward(ctx, dy):
        source, rows, zu, pre, zd, a, b, c, d = ctx.saved_tensors
        backend, counts, step = ctx.backend, ctx.counts, ctx.step
        dy = dy.bfloat16().contiguous()
        with torch.autocast('cuda', enabled=False):
            if ctx.policy >= 3:
                a, b, c, d = [v.bfloat16() for v in (a, b, c, d)]
            h = relu2(pre)
            dzd = torch.bmm(dy, d)
            dd = torch.bmm(dy.transpose(1, 2), zd).float()
            dc = torch.bmm(dzd.transpose(1, 2), h).float()
            del h
            dhbase = backend.backward(dy, counts, 'dn', step)
            dpre = expand_join(dzd, c, dhbase, transposed=False, pre=pre)
            del dhbase, dzd
            dzu = torch.bmm(dpre, b)
            db = torch.bmm(dpre.transpose(1, 2), zu).float()
            x = routing_kernels.dispatch(source, rows).reshape(ctx.xshape) if ctx.policy >= 2 else source
            da = torch.bmm(dzu.transpose(1, 2), x).float()
            del x
            dxbase = backend.backward(dpre, counts, 'up', step)
            dx = expand_join(dzu, a, dxbase, transposed=False)
        # original_x is only a reconstruction source: its mathematical gradient
        # already follows dx through PointerDispatch, so never double-count it.
        return dx, da, db, dc, dd, None, None, None, None, None, None


def install(layer, policy=3, group_size=8):
    if policy not in (1, 2, 3):
        raise ValueError('policy must be 1 (h), 2 (h+x), or 3 (h+x+casts)')
    if not hasattr(layer.backend, 'native_transpose_banks'):
        raise ValueError('qualified native dgrad bank required')
    buckets = [BucketBackend(layer.backend, i, min(i+group_size, layer.expert_count))
               for i in range(0, layer.expert_count, group_size)]
    previous = layer.forward

    def forward(self, x, chosen, weights, step=0, plan=None):
        if plan is not None:
            raise ValueError('external plan unsupported')
        if not x.is_cuda or x.dtype != torch.bfloat16 or weights.dtype != torch.float32:
            raise ValueError('CUDA BF16 inputs and FP32 routing weights required')
        chosen, weights = chosen.contiguous(), weights.contiguous()
        plan = plan_buckets(chosen, self.expert_count, group_size)
        if self.training and self.require_all_active and min(plan.counts) == 0:
            raise ValueError('inactive expert optimizer semantics')
        plan.group_size, plan.chosen = group_size, chosen
        plan.offsets = torch.tensor([start for _, _, _, start, _ in plan.groups],
                                   device=x.device, dtype=torch.int64)
        self.last_counts, self.last_bucket_rows = plan.counts, plan.rows.numel()
        xgroups = PointerDispatch.apply(x, plan)
        if isinstance(xgroups, torch.Tensor):
            xgroups = (xgroups,)
        factors = [torch.split(getattr(self, n), group_size, dim=0)
                   for n in ('up_A', 'up_B', 'dn_A', 'dn_B')]
        outputs = []
        for g, (first, end, cap, start, stop) in enumerate(plan.groups):
            outputs.append(CompactBlock.apply(
                xgroups[g], *[p[g] for p in factors], buckets[g],
                plan.counts[first:end], step, x, plan.rows[start:stop], policy))
        return PointerCombine.apply(weights, plan, *outputs)

    layer.forward = types.MethodType(forward, layer)
    return previous
