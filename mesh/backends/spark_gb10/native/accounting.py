"""Productive routing credit without a dynamic boolean-index allocation."""
import triton
import triton.language as tl


@triton.jit
def _counts(CHOSEN, MASK, COUNTS, SIZE: tl.constexpr, TOPK: tl.constexpr,
            ROW_STRIDE: tl.constexpr, COLUMN_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    valid = i < SIZE
    productive = tl.load(MASK+i//TOPK, valid, other=0)
    expert = tl.load(CHOSEN+(i//TOPK)*ROW_STRIDE+(i%TOPK)*COLUMN_STRIDE, valid, other=0)
    tl.atomic_add(COUNTS+expert, 1, valid & productive, sem='relaxed')


def add_productive_counts(chosen, mask, counts):
    if not (chosen.is_cuda and mask.is_contiguous()
            and chosen.ndim == 2 and chosen.shape[0] == mask.numel()):
        raise ValueError('CUDA routes and aligned contiguous productive mask required')
    _counts[(triton.cdiv(chosen.numel(), 256),)](
        chosen, mask, counts, chosen.numel(), chosen.shape[1], chosen.stride(0), chosen.stride(1), 256)
