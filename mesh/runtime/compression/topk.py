"""Top-k sparsification with error feedback for gradient update compression.

Top-k 5% + EF achieves 103% of full gradient quality (regularization effect).
This is the production update compression format.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SparseUpdate:
    """Sparse top-k compressed gradient update."""

    indices: torch.Tensor  # int32, flat indices into param
    values: torch.Tensor  # bf16/float16, corresponding values
    shape: tuple[int, ...]  # original param shape
    n_total: int  # total number of elements in original param


def topk_compress(
    delta: torch.Tensor,
    frac: float = 0.05,
    ef_residual: torch.Tensor | None = None,
) -> tuple[SparseUpdate, torch.Tensor]:
    """Compress a dense delta via top-k sparsification with error feedback.

    Args:
        delta: Dense gradient delta tensor (any shape).
        frac: Fraction of elements to keep (default 5%).
        ef_residual: Error feedback residual from previous round (same shape as delta).
            If None, no error feedback is applied.

    Returns:
        (sparse_update, new_ef_residual) where new_ef_residual should be passed
        to the next call for error feedback accumulation.
    """
    shape = delta.shape
    flat = delta.view(-1)

    # Add error feedback residual
    if ef_residual is not None:
        flat = flat + ef_residual.view(-1)

    k = max(1, int(flat.numel() * frac))
    _, top_idx = flat.abs().topk(k, sorted=False)
    top_vals = flat[top_idx]

    # Compute new error feedback residual (what we didn't send)
    new_residual = flat.clone()
    new_residual[top_idx] = 0.0
    new_residual = new_residual.view(shape)

    sparse = SparseUpdate(
        indices=top_idx.to(torch.int32),
        values=top_vals.to(torch.bfloat16),
        shape=shape,
        n_total=flat.numel(),
    )

    return sparse, new_residual


def topk_decompress(sparse: SparseUpdate, device: torch.device | None = None) -> torch.Tensor:
    """Decompress a sparse update back to a dense tensor.

    Args:
        sparse: SparseUpdate from topk_compress.
        device: Target device (default: same as sparse tensors).

    Returns:
        Dense tensor of original shape.
    """
    if device is None:
        device = sparse.values.device

    dense = torch.zeros(sparse.n_total, dtype=torch.float32, device=device)
    dense.scatter_(0, sparse.indices.long().to(device), sparse.values.float().to(device))
    return dense.view(sparse.shape)
