"""BF16 producer destinations with the stock per-microbatch BF16 rounding.

Only one pending forward per bank may write directly. Overlapping graphs and
parameter hooks retain ordinary autograd assembly. Registries hold weak refs,
so discarding/restoring a learner releases its entire adapter storage.
"""
import weakref

import torch

ENABLED = True


def _pending(bank):
    # Tensor equality is elementwise, so do not use tensors as dictionary keys.
    entry = getattr(bank, '_spark_bf16_pending', ())
    return [ref for ref in entry if ref() is not None]


def info(value):
    # These are the actual split outputs handed to FusedBlock. Attach once
    # while splitting the bank rather than doing four storage/registry lookups
    # for every expert's forward. acquire still checks late graph overlap.
    return getattr(value, '_spark_bf16_record', None)


def acquire(record):
    bank, offset, shape, reference = record
    ctx = reference()
    if (ctx is None or not ctx.direct or getattr(bank, '_backward_hooks', None)
            or getattr(bank, '_post_accumulate_grad_hooks', None)):
        return None, None
    grad = bank.grad
    if grad is not None and (grad.dtype != bank.dtype or grad.shape != bank.shape
                             or not grad.is_contiguous()):
        return None, None
    if grad is None:
        bank.grad = grad = torch.empty_like(bank)
        ctx.fresh = True
    ctx.written = True
    count = 1
    for size in shape:
        count *= size
    return grad.view(-1)[offset:offset+count], 'assign' if ctx.fresh else 'accum'


class Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, group_size):
        ctx.bank, ctx.group_size, ctx.fresh, ctx.written = bank, group_size, False, False
        pending = _pending(bank)
        ctx.direct = not pending
        for reference in pending:
            reference().direct = False
        reference = weakref.ref(ctx)
        bank._spark_bf16_pending = pending+[reference]
        ctx.set_materialize_grads(False)
        outputs = tuple(bank.split(group_size, dim=0))
        offset = 0
        for part in outputs:
            part._spark_bf16_record = bank, offset, tuple(part.shape), reference
            offset += part.numel()
        return outputs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *gradients):
        bank = ctx.bank
        bank._spark_bf16_pending = [r for r in _pending(bank) if r() is not ctx]
        parts = bank.split(ctx.group_size, dim=0)
        grad = bank.grad
        compatible = (ctx.direct and not getattr(bank, '_backward_hooks', None)
            and not getattr(bank, '_post_accumulate_grad_hooks', None)
            and (grad is None or (grad.dtype == bank.dtype and grad.shape == bank.shape
                                  and grad.is_contiguous()))
            and all(g is None or (g.dtype == bank.dtype and g.shape == part.shape
                                  and g.device == bank.device)
                    for part, g in zip(parts, gradients, strict=True)))
        if not compatible:
            if ctx.written:
                raise RuntimeError('BF16 producer destination changed during backward')
            return torch.cat([torch.zeros_like(p) if g is None else g
                              for p, g in zip(parts, gradients, strict=True)]), None
        with torch.no_grad():
            assign = grad is None or ctx.fresh
            if grad is None:
                bank.grad = grad = torch.empty_like(bank)
            pointer = grad.untyped_storage().data_ptr()
            destinations, sources = [], []
            for destination, g in zip(grad.split(ctx.group_size), gradients, strict=True):
                if g is None:
                    if assign:
                        destination.zero_()
                    else:
                        destination.add_(0.)  # stock adds +0, including to -0
                elif g.untyped_storage().data_ptr() == pointer:
                    if g.data_ptr() != destination.data_ptr():
                        raise RuntimeError('BF16 producer returned the wrong destination slice')
                else:
                    destinations.append(destination)
                    sources.append(g)
            if sources:
                if assign:
                    torch._foreach_copy_(destinations, sources)
                else:
                    torch._foreach_add_(destinations, sources)
        return None, None


def split(bank, group_size):
    if (ENABLED and torch.is_grad_enabled() and isinstance(bank, torch.nn.Parameter)
            and bank.is_leaf and bank.requires_grad and bank.dtype == torch.bfloat16
            and bank.is_cuda and bank.is_contiguous()
            and not getattr(bank, '_backward_hooks', None)
            and not getattr(bank, '_post_accumulate_grad_hooks', None)):
        from .. import ordered
        if ordered.selected():
            return list(Split.apply(bank, group_size))
    return None
