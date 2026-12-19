"""HQ4 (HIGGS Quantization 4-bit) compression for Mesh wire protocol.

HIGGS: random orthogonal rotation + Lloyd-Max codebook scalar quantization.
We apply the HIGGS technique to activation sketches (not just weights).
TurboQuant extends HIGGS with QJL, which we tested and found harmful (+0.527 nats).

Supports QR-based rotation (O(d²), legacy) and FWHT rotation
(O(d log d), production default). FWHT is 180x fewer FLOPs for d=2048.

When Triton is available (GPU), rotation_mode="triton" uses a fused FWHT+quantize+pack
kernel that eliminates intermediate allocations and reduces to 2 kernel launches.

Extracted from mesh/utils/compression.py for production use. The research
code continues to use the original module; this is the production path.
"""

from __future__ import annotations

import math
import time

import torch

from mesh.runtime.compression.fwht import fwht_rotation, fwht_unrotation

try:
    from mesh.runtime.compression.triton_hq4 import (
        triton_available,
        triton_hq4_compress,
        triton_hq4_compress_batch,
    )

    _HAS_TRITON_HQ4 = True
except ImportError:
    _HAS_TRITON_HQ4 = False


# ──────────────────────────── Lloyd-Max Codebook ─────────────────────────────

_CODEBOOK_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _beta_logpdf(x: float, d: int) -> float:
    alpha = (d - 1) / 2.0
    if abs(x) >= 1.0:
        return -float("inf")
    return (alpha - 1) * math.log(1 - x * x)


def _beta_pdf(x: float, d: int) -> float:
    return math.exp(_beta_logpdf(x, d))


def _conditional_mean(lo: float, hi: float, d: int) -> float:
    n_points = 500
    dx = (hi - lo) / n_points
    if dx <= 0:
        return (lo + hi) / 2.0
    num = 0.0
    den = 0.0
    for i in range(n_points):
        x = lo + (i + 0.5) * dx
        p = _beta_pdf(x, d)
        num += x * p
        den += p
    if den == 0:
        return (lo + hi) / 2.0
    return num / den


def compute_lloyd_max_codebook(d: int, bits: int, max_iter: int = 200, tol: float = 1e-12) -> dict:
    """Compute Lloyd-Max codebook for the post-rotation coordinate distribution."""
    n_levels = 1 << bits
    centroids = [(2 * i + 1) / n_levels - 1.0 for i in range(n_levels)]

    prev_mse = float("inf")
    iteration = 0
    for iteration in range(max_iter):
        boundaries = [(centroids[i] + centroids[i + 1]) / 2.0 for i in range(n_levels - 1)]
        new_centroids = []
        for i in range(n_levels):
            lo = boundaries[i - 1] if i > 0 else -1.0
            hi = boundaries[i] if i < n_levels - 1 else 1.0
            new_centroids.append(_conditional_mean(lo, hi, d))
        centroids = new_centroids

        boundaries = [(centroids[i] + centroids[i + 1]) / 2.0 for i in range(n_levels - 1)]

        mse = 0.0
        n_points = 1000
        for i in range(n_levels):
            lo = boundaries[i - 1] if i > 0 else -1.0
            hi = boundaries[i] if i < n_levels - 1 else 1.0
            dx = (hi - lo) / n_points
            if dx <= 0:
                continue
            for j in range(n_points):
                x = lo + (j + 0.5) * dx
                p = _beta_pdf(x, d)
                mse += (x - centroids[i]) ** 2 * p * dx

        if abs(prev_mse - mse) < tol:
            break
        prev_mse = mse

    return {
        "centroids": centroids,
        "boundaries": boundaries,
        "mse": mse,
        "iterations": iteration + 1,
    }


def get_codebook(d: int, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Get cached codebook tensors for (d, bits). Computes on first call."""
    key = (d, bits)
    if key not in _CODEBOOK_CACHE:
        time.time()
        result = compute_lloyd_max_codebook(d, bits)
        time.time()
        centroids = torch.tensor(result["centroids"], dtype=torch.float32)
        boundaries = torch.tensor(result["boundaries"], dtype=torch.float32)
        _CODEBOOK_CACHE[key] = (centroids, boundaries)

    c, b = _CODEBOOK_CACHE[key]
    return c.to(device), b.to(device)


# ──────────────────────────── Rotation matrices ──────────────────────────────

_ROTATION_CACHE: dict[tuple[int, str, int], torch.Tensor] = {}


def get_rotation_matrix(d: int, device: torch.device, seed: int = 42) -> torch.Tensor:
    """Get a d×d orthogonal rotation matrix (deterministic from seed, cached)."""
    key = (d, "rotation", seed)
    if key not in _ROTATION_CACHE:
        gen = torch.Generator().manual_seed(seed)
        A = torch.randn(d, d, generator=gen)
        Q, R = torch.linalg.qr(A)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1
        Q = Q * signs.unsqueeze(0)
        _ROTATION_CACHE[key] = Q
    return _ROTATION_CACHE[key].to(device)


# ──────────────────────────── Nibble packing ─────────────────────────────────


def pack_nibbles(uint8_indices: torch.Tensor) -> torch.Tensor:
    """Pack uint8 indices (values 0-15) into nibble pairs (2 per byte)."""
    assert uint8_indices.dtype == torch.uint8
    shape = uint8_indices.shape
    if shape[-1] % 2 != 0:
        raise ValueError(f"pack_nibbles requires even last dim, got {shape[-1]}")
    flat = uint8_indices.reshape(-1, shape[-1])
    high = flat[:, 0::2] << 4
    low = flat[:, 1::2] & 0x0F
    packed = (high | low).to(torch.uint8)
    return packed.reshape(*shape[:-1], shape[-1] // 2)


def unpack_nibbles(packed: torch.Tensor, orig_last_dim: int) -> torch.Tensor:
    """Unpack nibble-packed bytes back to uint8 indices."""
    shape = packed.shape
    flat = packed.reshape(-1, shape[-1])
    high = (flat >> 4) & 0x0F
    low = flat & 0x0F
    n_rows = flat.shape[0]
    out = torch.empty(n_rows, orig_last_dim, dtype=torch.uint8, device=packed.device)
    out[:, 0::2] = high
    out[:, 1::2] = low
    return out.reshape(*shape[:-1], orig_last_dim)


# ──────────────────────────── HQ4 Compression ────────────────────────────────


def hq_compress(
    tensor: torch.Tensor,
    d_model: int,
    device: torch.device,
    bits: int = 4,
    rotation_seed: int = 42,
    rotation_mode: str = "qr",
    return_on_device: bool = False,
) -> dict:
    """HIGGS-based MSE compression with nibble packing.

    Args:
        tensor: (n_tokens, d_model) float tensor.
        d_model: Model dimension (for codebook computation).
        device: Target device.
        bits: Quantization bits (default 4).
        rotation_seed: Deterministic seed for rotation matrix.
        rotation_mode: "qr" (validated), "fwht" (O(d log d)), or "triton" (fused GPU kernel).
        return_on_device: If True, keep packed_indices and norms on device (for async D2H).

    Returns:
        dict with 'packed_indices', 'norms', 'bits', 'rotation_seed', 'd_model', 'rotation_mode'.
    """
    # Triton fused path: FWHT + quantize + pack in 2 kernel launches.
    # Falls back to PyTorch FWHT if Triton kernel fails (e.g. unsupported SM arch).
    if rotation_mode == "triton" and _HAS_TRITON_HQ4 and triton_available():
        try:
            _, boundaries = get_codebook(d_model, bits, device)
            return triton_hq4_compress(
                tensor,
                d_model,
                device,
                boundaries,
                bits=bits,
                rotation_seed=rotation_seed,
                return_on_device=return_on_device,
            )
        except Exception:
            pass  # fall through to PyTorch FWHT path

    centroids, boundaries = get_codebook(d_model, bits, device)

    n, d = tensor.shape
    x = tensor.float().to(device)

    norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    x_normalized = x / norms

    if rotation_mode in ("fwht", "triton"):
        # FWHT: O(d log d) rotation — 180x fewer FLOPs than QR for d=2048
        x_rot = fwht_rotation(x_normalized, seed=rotation_seed)
    else:
        Pi = get_rotation_matrix(d_model, device, seed=rotation_seed)
        x_rot = x_normalized @ Pi.t()

    indices = torch.searchsorted(boundaries, x_rot.reshape(-1)).reshape(n, d)
    indices = indices.clamp(0, (1 << bits) - 1).to(torch.uint8)
    packed = pack_nibbles(indices)

    if not return_on_device:
        packed = packed.cpu()
        norms = norms.squeeze(-1).cpu()
    else:
        norms = norms.squeeze(-1)

    # Record actual rotation used (workers need this for decompression)
    actual_rotation = "fwht" if rotation_mode in ("fwht", "triton") else rotation_mode

    return {
        "packed_indices": packed,
        "norms": norms,
        "bits": bits,
        "rotation_seed": rotation_seed,
        "d_model": d_model,
        "rotation_mode": actual_rotation,
    }


def hq_compress_batch(
    tensors: list[torch.Tensor],
    d_model: int,
    device: torch.device,
    bits: int = 4,
    rotation_seed: int = 42,
    rotation_mode: str = "qr",
    return_on_device: bool = False,
) -> list[dict]:
    """Batch HQ4 compression — one rotation + quantize for all tensors."""
    if not tensors:
        return []

    # Triton fused path: FWHT + quantize + pack in 2 kernel launches.
    # Falls back to PyTorch FWHT if Triton kernel fails (e.g. unsupported SM arch).
    if rotation_mode == "triton" and _HAS_TRITON_HQ4 and triton_available():
        try:
            _, boundaries = get_codebook(d_model, bits, device)
            return triton_hq4_compress_batch(
                tensors,
                d_model,
                device,
                boundaries,
                bits=bits,
                rotation_seed=rotation_seed,
                return_on_device=return_on_device,
            )
        except Exception:
            pass  # fall through to PyTorch FWHT path

    centroids, boundaries = get_codebook(d_model, bits, device)

    sizes = [t.shape[0] for t in tensors]
    big = torch.cat(tensors, dim=0).float().to(device)
    total_n = big.shape[0]

    norms = big.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    x_normalized = big / norms

    if rotation_mode in ("fwht", "triton"):
        # FWHT: O(d log d) rotation — 180x fewer FLOPs than QR for d=2048
        x_rot = fwht_rotation(x_normalized, seed=rotation_seed)
    else:
        Pi = get_rotation_matrix(d_model, device, seed=rotation_seed)
        x_rot = x_normalized @ Pi.t()

    indices = torch.searchsorted(boundaries, x_rot.reshape(-1)).reshape(total_n, d_model)
    indices = indices.clamp(0, (1 << bits) - 1).to(torch.uint8)
    packed = pack_nibbles(indices)

    if not return_on_device:
        packed = packed.cpu()
        norms = norms.squeeze(-1).cpu()
    else:
        norms = norms.squeeze(-1)

    # Record actual rotation used (workers need this for decompression)
    actual_rotation = "fwht" if rotation_mode in ("fwht", "triton") else rotation_mode

    results = []
    offset = 0
    for size in sizes:
        results.append(
            {
                "packed_indices": packed[offset : offset + size].clone(),
                "norms": norms[offset : offset + size].clone(),
                "bits": bits,
                "rotation_seed": rotation_seed,
                "d_model": d_model,
                "rotation_mode": actual_rotation,
            }
        )
        offset += size

    return results


def hq_decompress(compressed: dict, device: torch.device) -> torch.Tensor:
    """HIGGS-based MSE decompression.

    Accepts both torch.Tensor and raw bytes for packed_indices/norms
    (raw bytes come from wire decode; tensors come from in-process compression).
    """
    d_model = compressed["d_model"]
    bits = compressed["bits"]
    rotation_seed = compressed["rotation_seed"]
    rotation_mode = compressed.get("rotation_mode", "qr")

    centroids, _ = get_codebook(d_model, bits, device)

    packed = compressed["packed_indices"]
    if isinstance(packed, (bytes, bytearray)):
        packed = torch.frombuffer(bytearray(packed), dtype=torch.uint8)
    packed = packed.to(device)

    norms = compressed["norms"]
    if isinstance(norms, (bytes, bytearray)):
        raw = bytearray(norms)
        # Auto-detect dtype from byte count: try float16 first, fall back to float32
        if len(raw) % 2 == 0:
            candidate = torch.frombuffer(raw, dtype=torch.float16)
            # Sanity: packed should have candidate.shape[0] * (d_model//2) elements
            if packed.numel() == candidate.shape[0] * (d_model // 2):
                norms = candidate
            else:
                norms = torch.frombuffer(raw, dtype=torch.float32)
        else:
            norms = torch.frombuffer(raw, dtype=torch.float32)
    norms = norms.to(device).float()  # decompress always uses float norms

    # Reshape from wire-flat 1D to expected 2D shapes
    if packed.dim() == 1:
        n_tokens = norms.shape[0]
        packed = packed.reshape(n_tokens, d_model // 2)  # nibble-packed: d_model/2 bytes per row

    indices = unpack_nibbles(packed, d_model)
    x_rot = centroids[indices.long()]

    if rotation_mode == "fwht":
        x_recon = fwht_unrotation(x_rot, seed=rotation_seed)
    else:
        Pi = get_rotation_matrix(d_model, device, seed=rotation_seed)
        x_recon = x_rot @ Pi

    return x_recon * norms.unsqueeze(-1)


def hq_compressed_size(n_tokens: int, d_model: int, bits: int = 4) -> int:
    """Compute compressed size in bytes for HQ4."""
    bytes_per_row = d_model // 2 + 4  # nibble-packed indices + fp32 norm
    return n_tokens * bytes_per_row
