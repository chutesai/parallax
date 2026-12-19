"""Fitness-weighted pseudo-gradient computation for EGGROLL.

Given a population of rank-r perturbations (A_i, B_i) and their
antithetic fitness differences f_i, the pseudo-gradient for parameter W is:

    G = (1 / (n_pairs * σ)) * Σ_i  f_i * A_i @ B_i.T

Using einsum for the batched outer product:
    G = (1 / (n_pairs * σ)) * einsum('nir,njr->ij', F*A, B)

where F*A means each A_i is scaled by f_i.

These pseudo-gradients are stored in param.grad so that any standard
torch.optim optimizer (Adam, SGD, etc.) can consume them directly.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from mesh.eggroll.perturbation import ESParamSpec


def compute_pseudo_gradient(
    A_pop: torch.Tensor,
    B_pop: torch.Tensor,
    fitness: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Compute the pseudo-gradient for one parameter.

    Args:
        A_pop: Left factors for positive members only, (n_pairs, m, r).
        B_pop: Right factors for positive members only, (n_pairs, n, r).
        fitness: Antithetic fitness differences, (n_pairs,).
        sigma: Perturbation scale.

    Returns:
        Pseudo-gradient, shape (m, n).
    """
    n_pairs = fitness.shape[0]
    # Ensure fitness is on the same device as perturbation factors.
    fitness = fitness.to(A_pop.device)
    # Scale A by fitness: (n_pairs, m, r)
    weighted_A = A_pop * fitness[:, None, None]
    # Batched outer product and sum: einsum('nir,njr->ij')
    grad = torch.einsum("nir,njr->ij", weighted_A, B_pop)
    # Standard antithetic ES estimator: 1 / (2 * n_pairs * sigma)
    # The population has 2*n_pairs members total.
    grad = grad / (2 * n_pairs * sigma)
    return grad


def compute_all_pseudo_gradients(
    param_specs: Sequence[ESParamSpec],
    A_pops: dict[str, torch.Tensor],
    B_pops: dict[str, torch.Tensor],
    fitness: torch.Tensor,
    sigma: float | dict[str, float],
) -> dict[str, torch.Tensor]:
    """Compute pseudo-gradients for all perturbed parameters.

    Args:
        param_specs: Parameter specifications.
        A_pops: Dict mapping param name → (n_pairs, m, r) — positive members only.
        B_pops: Dict mapping param name → (n_pairs, n, r) — positive members only.
        fitness: Antithetic fitness differences, (n_pairs,).
        sigma: Perturbation scale — single float or per-param dict.

    Returns:
        Dict mapping param name → pseudo-gradient tensor (m, n).
    """
    grads = {}
    for spec in param_specs:
        s = sigma[spec.name] if isinstance(sigma, dict) else sigma
        grads[spec.name] = compute_pseudo_gradient(
            A_pops[spec.name],
            B_pops[spec.name],
            fitness,
            s,
        )
    return grads


def compute_partial_pseudo_gradient(
    A_pop: torch.Tensor,
    B_pop: torch.Tensor,
    fitness: torch.Tensor,
) -> torch.Tensor:
    """Compute unnormalized pseudo-gradient contribution from a subset of pairs.

    For distributed ES: each worker computes its partial contribution,
    then AllReduce sums them. Caller normalizes by (2 * n_total_pairs * sigma).

    Args:
        A_pop: Left factors for positive members only, (n_pairs, m, r).
        B_pop: Right factors for positive members only, (n_pairs, n, r).
        fitness: Antithetic fitness differences for this subset, (n_pairs,).

    Returns:
        Unnormalized pseudo-gradient, shape (m, n).
    """
    fitness = fitness.to(A_pop.device)
    weighted_A = A_pop * fitness[:, None, None]
    return torch.einsum("nir,njr->ij", weighted_A, B_pop)


def inject_pseudo_gradients(
    model: nn.Module,
    pseudo_grads: dict[str, torch.Tensor],
) -> None:
    """Write pseudo-gradients into param.grad for consumption by torch.optim.

    This allows using standard optimizers (Adam, SGD) without modification.
    Existing .grad values are overwritten.

    Args:
        model: The model whose parameters will receive pseudo-gradients.
        pseudo_grads: Dict mapping param name → gradient tensor.
    """
    param_dict = dict(model.named_parameters())
    for name, grad in pseudo_grads.items():
        if name not in param_dict:
            raise KeyError(f"Parameter '{name}' not found in model")
        param = param_dict[name]
        param.grad = grad.to(param.device, param.dtype)


def compute_integer_accumulator(
    A_pop: torch.Tensor,
    B_pop: torch.Tensor,
    fitness: torch.Tensor,
) -> torch.Tensor:
    """Compute integer accumulator Z for threshold-based updates.

    Z[i,j] = sum_k fitness[k] * sum_r A[k,i,r] * B[k,j,r]

    All inputs are int8, computation in int32. Returns int32.

    Overflow guard: worst case per entry = rank * n_pairs * 127^2.
    For rank=1, pop=256 (128 pairs): 128 * 16129 = 2,064,512. Fits int32.

    Args:
        A_pop: (n_pairs, m, r) int8 — positive member factors.
        B_pop: (n_pairs, n, r) int8 — positive member factors.
        fitness: (n_pairs,) int8 — ternary fitness {-1, 0, +1}.

    Returns:
        Z: (m, n) int32 accumulator.
    """
    n_pairs = A_pop.shape[0]
    r = A_pop.shape[2] if A_pop.dim() == 3 else 1
    max_val = r * n_pairs * 127 * 127
    if max_val >= 2**31:
        raise OverflowError(
            f"Int32 overflow possible: rank={r}, n_pairs={n_pairs}, "
            f"max_val={max_val} >= 2^31. Use smaller population or rank."
        )

    weighted_A = A_pop.to(torch.int32) * fitness.to(torch.int32)[:, None, None]
    return torch.einsum("nir,njr->ij", weighted_A, B_pop.to(torch.int32))
