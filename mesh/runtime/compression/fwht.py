"""Fast Walsh-Hadamard Transform for HQ4 rotation.

O(d log d) vs O(d²) for QR rotation. Operates in-place on the last dimension.
Requires power-of-2 dimension (pad if needed).

The FWHT produces an orthogonal rotation (H/√d is orthogonal) that decorrelates
coordinates for quantization. Must be empirically validated against QR-based HQ4
before shipping as default — the post-rotation distribution may differ from the
Beta((d-1)/2, (d-1)/2) assumption in the Lloyd-Max codebook.
"""

from __future__ import annotations

import torch


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized Fast Walsh-Hadamard Transform along the last dimension.

    Input shape: (..., d) where d must be a power of 2.
    Output shape: same as input.

    The transform is its own inverse (up to scaling by d):
        fwht(fwht(x)) = d * x

    Runs in O(n * d * log(d)) for n rows of dimension d.
    """
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {d}")

    out = x.clone()
    h = 1
    while h < d:
        # Butterfly: for each pair (i, i+h), compute (a+b, a-b)
        # Reshape to expose pairs along a dimension for vectorized ops
        out = out.view(*out.shape[:-1], -1, 2 * h)
        lo = out[..., :h]
        hi = out[..., h:]
        a = lo + hi
        b = lo - hi
        out[..., :h] = a
        out[..., h:] = b
        out = out.view(*x.shape)
        h *= 2

    return out


def _pad_to_power_of_2(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad last dimension to next power of 2 if needed."""
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) == 0:
        return x, d
    # Next power of 2
    d_padded = 1 << (d - 1).bit_length()
    padding = d_padded - d
    return torch.nn.functional.pad(x, (0, padding)), d_padded


def _sign_flip(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Apply random ±1 sign flip per coordinate (deterministic from seed).

    This randomizes the coordinate system before FWHT to improve the
    distribution of post-rotation coordinates for quantization.

    Signs are ALWAYS generated on CPU for cross-device reproducibility
    (CPU and CUDA generators produce different sequences for the same seed).
    """
    d = x.shape[-1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (d,), generator=gen, dtype=torch.int8) * 2 - 1).to(
        device=x.device, dtype=x.dtype
    )
    return x * signs, signs


def fwht_rotation(
    x: torch.Tensor,
    seed: int = 42,
    normalize: bool = True,
) -> torch.Tensor:
    """Apply FWHT-based orthogonal rotation to rows of x.

    Equivalent to multiplying by H * diag(signs) / sqrt(d), where H is the
    Hadamard matrix and signs are random ±1 from the seed.

    Args:
        x: (..., d) tensor. d will be padded to power of 2 if needed.
        seed: Deterministic seed for sign flips.
        normalize: If True, divide by sqrt(d) for orthonormal rotation.

    Returns:
        Rotated tensor, same shape as input (truncated back if padded).
    """
    orig_d = x.shape[-1]
    x_pad, d = _pad_to_power_of_2(x)
    x_flip, _ = _sign_flip(x_pad, seed)
    out = fwht(x_flip)
    if normalize:
        out = out / (d**0.5)
    # Truncate back to original dimension if we padded
    if d != orig_d:
        out = out[..., :orig_d]
    return out


def fwht_unrotation(
    x: torch.Tensor,
    seed: int = 42,
    orig_d: int | None = None,
) -> torch.Tensor:
    """Inverse of fwht_rotation: unrotate rows of x.

    H^{-1} = H/d, so: unrotate = diag(signs) * H * x / d * sqrt(d)
    = diag(signs) * fwht(x) / sqrt(d)

    Args:
        x: (..., d) rotated tensor.
        seed: Must match the seed used in fwht_rotation.
        orig_d: Original dimension before padding (if padding was used).

    Returns:
        Unrotated tensor.
    """
    d_in = x.shape[-1]
    target_d = orig_d if orig_d is not None else d_in

    # If the original was padded, we need to work in the padded space
    if target_d != d_in:
        x_pad, d = _pad_to_power_of_2(torch.nn.functional.pad(x, (0, target_d - d_in)))
    else:
        x_pad, d = _pad_to_power_of_2(x)

    # FWHT is self-inverse up to factor d
    out = fwht(x_pad) / (d**0.5)

    # Undo sign flips — MUST use CPU generator to match compression
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (d,), generator=gen, dtype=torch.int8) * 2 - 1).to(
        device=out.device, dtype=out.dtype
    )
    out = out * signs

    # Truncate to original dimension
    if d != target_d:
        out = out[..., :target_d]

    return out
