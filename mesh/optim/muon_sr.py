"""Stateless SR writeback: no master weights, RNG state or persistent buffers."""
from __future__ import annotations

import hashlib
import torch


def parameter_seed(name: str) -> int:
    """31-bit per-parameter seed: always an i32 runtime scalar in the Triton kernel (Triton types
    a Python int by VALUE, i32 below 2**31 else i64, independently of do_not_specialize), so the
    seed never doubles the kernel's variants."""
    return int.from_bytes(hashlib.blake2s(name.encode(), digest_size=4).digest(), 'little') & 0x7FFFFFFF


def _noise(indices, seed, step):
    """16-bit rounding noise per (element index, parameter seed, step): int64
    arithmetic with a 32-bit mask after every multiply -- the CUDA kernel
    (muon_sr_cuda._writeback) runs the identical masked int64 sequence."""
    x = ((indices & 0xFFFFFFFF) ^ (seed & 0xFFFFFFFF) ^ (((step & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFF


@torch.no_grad()
def sr_writeback_(weight, update, *, lr, wd, scale, step, name, element_offset=0, step_offset=1):
    """w <- SR_bf16(w - lr * (scale*u + wd*w)), indexed by step/name/element.

    ``step`` is the optimizer's existing scalar state, before this update.
    CUDA evaluates everything in registers; CPU uses bounded scratch blocks.
    """
    seed = parameter_seed(name)
    if weight.is_cuda:
        from mesh.optim.muon_sr_cuda import writeback
        writeback(weight, update, float(lr), float(wd), float(scale), step, seed, int(element_offset), int(step_offset))
        torch.autograd.graph.increment_version(weight)
        return
    flat_w = weight.reshape(-1)
    flat_u = update.reshape(-1)
    for start in range(0, weight.numel(), 65536):
        end = min(weight.numel(), start + 65536)
        w = flat_w[start:end].float()
        new = w - lr * (scale * flat_u[start:end].float() + wd * w)
        idx = torch.arange(start + element_offset, end + element_offset, device=w.device, dtype=torch.int64)
        random = _noise(idx, seed, int(step) + step_offset)
        bits = new.contiguous().view(torch.int32).to(torch.int64)
        rounded = ((bits + random) & -65536).to(torch.int32).view(torch.float32)
        rounded = torch.where(torch.isfinite(new), rounded, new)
        flat_w[start:end].copy_(rounded)
    if not weight.is_contiguous():
        weight.copy_(flat_w.reshape_as(weight))
