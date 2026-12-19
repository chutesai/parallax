"""Stable integer route layout with disjoint direct stores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _layout(FLAT, ORDER, STARTS, OFFSETS, INDEX, ROWS, SIZE: tl.constexpr,
            TOPK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0, B)
    original = tl.load(ORDER+i, i < SIZE, other=0)
    expert = tl.load(FLAT+original, i < SIZE, other=0)
    start = tl.load(STARTS+expert)
    offset = tl.load(OFFSETS+expert)
    destination = offset+i-start
    # ORDER is a permutation, and each expert's rank has its own padded slot.
    # Both stores have unique destinations; no FP operation or atomic occurs.
    tl.store(INDEX+original, destination, i < SIZE)
    tl.store(ROWS+destination, original//TOPK, i < SIZE)


def plan_buckets(chosen, experts, group_size, alignment=16):
    from .bucketed import BucketPlan
    if chosen.ndim != 2 or chosen.dtype != torch.int64 or not chosen.numel():
        raise ValueError('int64 nonempty routes required')
    flat = chosen.reshape(-1)
    cd = torch.bincount(flat, minlength=experts)
    counts = tuple(cd.cpu().tolist())
    if len(counts) != experts:
        raise ValueError('invalid expert IDs')
    groups, offsets, starts, total, count = [], [], [], 0, 0
    for first in range(0, experts, group_size):
        end = min(first+group_size, experts)
        cap = max(alignment, (max(counts[first:end])+alignment-1)//alignment*alignment)
        start = total
        for expert in range(first, end):
            offsets.append(total)
            starts.append(count)
            count += counts[expert]
            total += cap
        groups.append((first, end, cap, start, total))
    metadata = torch.tensor([starts, offsets], device=chosen.device, dtype=torch.int64)
    order = flat.argsort(stable=True)
    indices = torch.empty_like(flat)
    rows = torch.full((total,), -1, dtype=torch.int64, device=flat.device)
    _layout[(triton.cdiv(flat.numel(), 256),)](
        flat, order, metadata[0], metadata[1], indices, rows, flat.numel(),
        chosen.shape[1], 256)
    return BucketPlan(counts, indices.reshape_as(chosen), rows,
                      chosen.argsort(dim=-1, stable=True), tuple(groups))

