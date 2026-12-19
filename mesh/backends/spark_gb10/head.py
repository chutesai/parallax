"""Bound the cached head's transient dW lifetime without changing its sums."""
import torch
from .native import cached_head

CachedBF16Head = cached_head.CachedBF16Head
_cast_accumulate = getattr(cached_head, '_cast_accumulate', None)

# The production recipe keeps four head GEMMs and their BF16 dW rounding.
LOSS_CHUNK = 1024


def chunked_loss_sum(head, hidden, labels, *, recompute=False, chunk_size=None, loss_fn=None):
    """Keep the four 1024-token GEMMs and their backward accumulation order.

    Retaining logits removes only repeated head/CE forward work. The replay
    form remains available for the numerical oracle and constrained diagnostics.
    """
    from .native.fused_ce import cross_entropy_sum
    from torch.utils.checkpoint import checkpoint
    chunk_size = LOSS_CHUNK if chunk_size is None else chunk_size
    if chunk_size not in (1024, 4096):
        raise ValueError('unknown versioned head geometry')
    ce_fn = cross_entropy_sum if loss_fn is None else loss_fn
    def chunk_loss(h, y):
        return ce_fn(head(h), y)
    return sum(checkpoint(chunk_loss, hidden[i:i+chunk_size], labels[i:i+chunk_size],
                          use_reentrant=False, preserve_rng_state=False)
               if recompute else chunk_loss(hidden[i:i+chunk_size], labels[i:i+chunk_size])
               for i in range(0, hidden.shape[0], chunk_size))


class BoundedBF16Head(CachedBF16Head):
    def invalidate(self):
        """Discard execution caches after restore without changing durable grads."""
        self.cached_weight = self.pending_grad = self.deferred_dw = None
        self.active = False
        self.epoch += 1

    def _accumulate(self, dw, epoch):
        import triton
        self._validate(epoch)
        if dw.dtype != torch.bfloat16 or dw.shape != self.weight.shape:
            raise ValueError('Expected BF16 chunk dW with the master weight shape')
        dw = dw.contiguous()
        first = self.pending_grad is None
        if first:
            self.pending_grad = torch.empty_like(self.weight)
        # Widen the first chunk immediately. Deferring it until chunk two
        # overlaps TWO BF16 dWs with the new FP32 accumulator (0.767 GiB
        # avoidable at the frozen head shape). The exact same kernel widens
        # it, and every subsequent FP32 add and end_step commit is unchanged.
        _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
            dw, self.pending_grad, dw.numel(), first, 1024, enable_fp_fusion=False)
        self.chunks_accumulated += 1
