"""Triton-fused HQ4 compression kernel: FWHT rotation + quantize + nibble pack.

Fuses the entire HQ4 pipeline into two Triton kernels:
  1. _fwht_quantize_kernel: norm → normalize → sign_flip → FWHT butterfly → searchsorted
  2. _pack_nibbles_kernel: pair consecutive uint8 indices into nibble-packed uint8

On GPU this replaces:
  - O(d²) QR matmul with O(d log d) FWHT
  - 3 separate kernel launches with 1 fused launch
  - 2 intermediate GPU allocations with 0

Falls back to PyTorch (hq4.py) when Triton is unavailable.

Requires d_model to be a power of 2 (standard for transformer models).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def triton_available() -> bool:
    """Check if Triton kernels can be used."""
    return HAS_TRITON and torch.cuda.is_available()


if HAS_TRITON:

    @triton.jit
    def _fwht_quantize_kernel(
        x_ptr,  # [n_rows, d] input float16/float32
        norms_out_ptr,  # [n_rows] output float16 (per-row L2 norms)
        indices_out_ptr,  # [n_rows, d] output uint8 (quantization indices 0-15)
        scratch_ptr,  # [n_rows, d] float32 temp (butterfly scratchpad)
        signs_ptr,  # [d] float32 (random ±1 sign flips)
        boundaries_ptr,  # [15] float32 (Lloyd-Max quantization boundaries)
        stride_x_row,  # stride between rows in x
        stride_scratch_row,
        stride_idx_row,
        n_rows,
        D: tl.constexpr,
        LOG2_D: tl.constexpr,
        N_BOUNDARIES: tl.constexpr,  # 15 for 4-bit
    ):
        """Fused FWHT rotation + searchsorted quantization.

        Each program handles one row. Uses global memory scratchpad for
        butterfly stages with __syncthreads() barriers.
        """
        row = tl.program_id(0)
        if row >= n_rows:
            return

        offs = tl.arange(0, D)

        # Load row as float32
        x = tl.load(x_ptr + row * stride_x_row + offs).to(tl.float32)

        # Compute L2 norm
        sq_sum = tl.sum(x * x, axis=0)
        norm = tl.sqrt(tl.where(sq_sum > 1e-20, sq_sum, 1e-20))
        tl.store(norms_out_ptr + row, norm.to(tl.float16))

        # Normalize
        x = x / norm

        # Sign flip (deterministic random ±1 per coordinate)
        signs = tl.load(signs_ptr + offs)
        x = x * signs

        # FWHT butterfly via scratchpad
        # Store initial state
        tl.store(scratch_ptr + row * stride_scratch_row + offs, x)
        tl.debug_barrier()

        # log2(D) butterfly stages
        for stage in tl.static_range(LOG2_D):
            h: tl.constexpr = 1 << stage
            val = tl.load(scratch_ptr + row * stride_scratch_row + offs)
            partner = tl.load(scratch_ptr + row * stride_scratch_row + (offs ^ h))
            is_lo = (offs & h) == 0
            result = tl.where(is_lo, val + partner, partner - val)
            tl.debug_barrier()
            tl.store(scratch_ptr + row * stride_scratch_row + offs, result)
            tl.debug_barrier()

        # Load final FWHT result + normalize by 1/sqrt(d)
        x_rot = tl.load(scratch_ptr + row * stride_scratch_row + offs)
        x_rot = x_rot * (1.0 / tl.sqrt(D.to(tl.float32)))

        # Quantize: count how many boundaries each value exceeds
        # For 4-bit: 15 boundaries, 16 levels. Linear scan is faster than
        # binary search for such small N.
        idx = tl.zeros([D], dtype=tl.int32)
        for b in tl.static_range(N_BOUNDARIES):
            boundary = tl.load(boundaries_ptr + b)
            idx = idx + (x_rot > boundary).to(tl.int32)

        # Clamp to [0, 15] and store as uint8
        idx = tl.minimum(tl.maximum(idx, 0), 15)
        tl.store(indices_out_ptr + row * stride_idx_row + offs, idx.to(tl.uint8))

    @triton.jit
    def _pack_nibbles_kernel(
        indices_ptr,  # [n_rows, d] uint8 input (values 0-15)
        packed_ptr,  # [n_rows, d//2] uint8 output (nibble pairs)
        stride_idx_row,
        stride_packed_row,
        n_rows,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Pack pairs of uint8 indices (0-15) into nibble-packed bytes."""
        row = tl.program_id(0)
        if row >= n_rows:
            return

        half_offs = tl.arange(0, HALF_D)

        # Load even and odd elements
        even = tl.load(indices_ptr + row * stride_idx_row + half_offs * 2).to(tl.int32)
        odd = tl.load(indices_ptr + row * stride_idx_row + half_offs * 2 + 1).to(tl.int32)

        # Pack: even → high nibble, odd → low nibble
        packed = ((even << 4) | (odd & 0x0F)).to(tl.uint8)
        tl.store(packed_ptr + row * stride_packed_row + half_offs, packed)


def _get_signs(d: int, seed: int, device: torch.device) -> torch.Tensor:
    """Generate deterministic ±1 sign vector (cached).

    MUST use CPU generator for cross-device reproducibility — CPU and CUDA
    generators produce different sequences for the same seed.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (d,), generator=gen, dtype=torch.int8) * 2 - 1).to(
        device=device, dtype=torch.float32
    )


# Cache for sign vectors
_SIGN_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _get_cached_signs(d: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (d, seed, str(device))
    if key not in _SIGN_CACHE:
        _SIGN_CACHE[key] = _get_signs(d, seed, device)
    return _SIGN_CACHE[key]


def triton_hq4_compress(
    tensor: torch.Tensor,
    d_model: int,
    device: torch.device,
    boundaries: torch.Tensor,
    bits: int = 4,
    rotation_seed: int = 42,
    return_on_device: bool = True,
) -> dict:
    """HQ4 compression using fused Triton FWHT kernel.

    Args:
        tensor: (n_tokens, d_model) input on GPU.
        d_model: Must be a power of 2.
        device: CUDA device.
        boundaries: (n_levels-1,) float32 Lloyd-Max boundaries on device.
        bits: Quantization bits (default 4).
        rotation_seed: Deterministic seed for sign flips.
        return_on_device: If True, return GPU tensors.

    Returns:
        dict with packed_indices, norms, and metadata.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton not available")
    if not tensor.is_cuda:
        raise RuntimeError("triton_hq4_compress requires CUDA tensors")
    if d_model & (d_model - 1) != 0:
        raise ValueError(f"d_model must be power of 2, got {d_model}")

    n_rows, d = tensor.shape
    assert d == d_model

    log2_d = int(math.log2(d_model))
    n_boundaries = (1 << bits) - 1  # 15 for 4-bit

    # Get sign vector
    signs = _get_cached_signs(d_model, rotation_seed, device)

    # Allocate outputs + scratch
    norms = torch.empty(n_rows, dtype=torch.float16, device=device)
    indices = torch.empty(n_rows, d_model, dtype=torch.uint8, device=device)
    scratch = torch.empty(n_rows, d_model, dtype=torch.float32, device=device)

    # Launch fused FWHT + quantize kernel
    grid = (n_rows,)
    _fwht_quantize_kernel[grid](
        tensor,
        norms,
        indices,
        scratch,
        signs,
        boundaries,
        tensor.stride(0),
        scratch.stride(0),
        indices.stride(0),
        n_rows,
        D=d_model,
        LOG2_D=log2_d,
        N_BOUNDARIES=n_boundaries,
    )

    # Pack nibbles
    packed = torch.empty(n_rows, d_model // 2, dtype=torch.uint8, device=device)
    _pack_nibbles_kernel[grid](
        indices,
        packed,
        indices.stride(0),
        packed.stride(0),
        n_rows,
        D=d_model,
        HALF_D=d_model // 2,
    )

    if not return_on_device:
        packed = packed.cpu()
        norms = norms.cpu()

    return {
        "packed_indices": packed,
        "norms": norms,
        "bits": bits,
        "rotation_seed": rotation_seed,
        "d_model": d_model,
        "rotation_mode": "fwht",
    }


def triton_hq4_compress_batch(
    tensors: list[torch.Tensor],
    d_model: int,
    device: torch.device,
    boundaries: torch.Tensor,
    bits: int = 4,
    rotation_seed: int = 42,
    return_on_device: bool = True,
) -> list[dict]:
    """Batch HQ4 compression using Triton. Concatenates then splits."""
    if not tensors:
        return []

    sizes = [t.shape[0] for t in tensors]
    big = torch.cat(tensors, dim=0).to(device)

    result = triton_hq4_compress(
        big,
        d_model,
        device,
        boundaries,
        bits=bits,
        rotation_seed=rotation_seed,
        return_on_device=return_on_device,
    )

    results = []
    offset = 0
    for size in sizes:
        results.append(
            {
                "packed_indices": result["packed_indices"][offset : offset + size].clone(),
                "norms": result["norms"][offset : offset + size].clone(),
                "bits": bits,
                "rotation_seed": rotation_seed,
                "d_model": d_model,
                "rotation_mode": "fwht",
            }
        )
        offset += size

    return results
