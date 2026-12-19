"""Token-order FP32 embedding accumulation with compact transient storage.

These operators preserve the measured instruction order. Optimizer cells are
raw stores, so the caller owns tensor versions and optimizer-state sequencing.
They are selected only by the explicit performance diagnostic profile.
Inputs are contiguous CUDA tensors. Call begin once, add gradients in original
microbatch order, then commit to the head's FP32 pending buffer. The caller
owns epoch invalidation and checkpoint boundaries.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _index_add(SORTED, ORDER, GO, DEST, T: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0)
    word = tl.load(SORTED+pos)
    previous = tl.load(SORTED+pos-1, pos > 0, other=-1)
    if word != previous:
        feature = tl.program_id(1)*B+tl.arange(0, B)
        value = tl.load(DEST+word*D+feature, feature < D, other=0)
        current = pos
        same = True
        while same:
            token = tl.load(ORDER+current)
            gradient = tl.load(GO+token*D+feature, feature < D, other=0)
            value = value+gradient
            current += 1
            following = tl.load(SORTED+current, current < T, other=-1)
            same = (current < T) & (following == word)
        tl.store(DEST+word*D+feature, value, feature < D)


def index_add(destination, ids, gradient, block=128):
    sorted_ids, order = ids.sort(stable=True)
    _index_add[(ids.numel(), triton.cdiv(destination.shape[1], block))](
        sorted_ids, order, gradient, destination, ids.numel(), destination.shape[1], block,
        enable_fp_fusion=False, num_warps=4)


@triton.jit
def _commit(DEST, BANK, MAP, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    row, column = i//D, i % D
    slot = tl.load(MAP+row, i < N, other=-1)
    grad = tl.load(BANK+tl.maximum(slot, 0)*D+column, (i < N) & (slot >= 0), other=0)
    value = tl.load(DEST+i, i < N, other=0)
    tl.store(DEST+i, value+grad, i < N)


class CompactGradient:
    def __init__(self, weight):
        self.weight = weight
        self.lookup = torch.empty((weight.shape[0],), device=weight.device, dtype=torch.int64)
        self.bank = None
        self.used = self.tokens = self.capacity = 0

    def begin(self, capacity):
        self.lookup.fill_(-1)
        self.capacity = min(capacity, self.weight.shape[0])
        self.bank = None
        self.used = self.tokens = 0

    def add(self, ids, gradient):
        assert gradient.dtype == torch.float32 and gradient.shape[1] == self.weight.shape[1]
        if self.bank is None:
            self.bank = torch.empty((self.capacity, self.weight.shape[1]),
                                    device=gradient.device, dtype=torch.float32)
        words = ids.unique(sorted=True)
        new = words[self.lookup[words] < 0]
        count = new.numel()
        if self.used+count > self.capacity:
            raise RuntimeError('compact embedding token capacity exceeded')
        if count:
            self.lookup.index_copy_(0, new, torch.arange(self.used, self.used+count,
                                                       device=ids.device, dtype=torch.int64))
            self.bank[self.used:self.used+count].zero_()
            self.used += count
        slots = self.lookup[ids]
        index_add(self.bank, slots, gradient)
        self.tokens += ids.numel()

    def commit(self, destination):
        if self.bank is not None:
            _commit[(triton.cdiv(destination.numel(), 1024),)](
                destination, self.bank, self.lookup, destination.numel(), destination.shape[1],
                1024, enable_fp_fusion=False)
        self.bank = None
