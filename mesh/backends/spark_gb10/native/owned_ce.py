"""Consume a fresh head-logit buffer as its own CE gradient workspace.

The caller transfers sole ownership: no other consumer or retained-graph
backward may read these logits. The head saves its inputs and weight, not
its fresh linear output. The original CE backward reads only its own logit
element and immutable forward statistics before writing that same element.
Its arithmetic and launch geometry are unchanged.
"""
import torch
import triton
from .fused_ce import _CrossEntropySum, _backward


class _OwnedCrossEntropySum(_CrossEntropySum):
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss):
        if getattr(ctx, 'owned_consumed', False):
            raise RuntimeError('owned head logits support one backward per forward')
        ctx.owned_consumed = True
        logits, targets, stats = ctx.saved_tensors
        rows, vocab = logits.shape
        dx = logits.detach()
        _backward[(rows, triton.cdiv(vocab, 2048))](
            logits, targets, stats, grad_loss, dx, vocab, logits.stride(0), 2048)
        torch.autograd.graph.increment_version(logits)
        return dx, None


def head_cross_entropy_sum(logits, targets):
    """Private owned-head path; ordinary shared logits must use fused_ce."""
    if (logits.ndim != 2 or not logits.is_cuda or not logits.is_contiguous()
            or logits.dtype not in (torch.bfloat16, torch.float32) or not logits.numel()):
        raise ValueError('owned head CE requires nonempty contiguous CUDA logits')
    if (targets.shape != (logits.shape[0],) or targets.dtype != torch.int64
            or targets.device != logits.device or not targets.is_contiguous()):
        raise ValueError('owned head CE requires contiguous CUDA int64 targets')
    return _OwnedCrossEntropySum.apply(logits, targets)
