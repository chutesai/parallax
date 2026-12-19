"""Fitness normalization for EGGROLL.

Raw fitness scores (losses) from population evaluation need to be
normalized before computing weighted updates. This module provides:

1. Z-score normalization (center and scale).
2. Rank-based fitness shaping (more robust to outliers).
3. Correct handling of antithetic pairs (subtract paired member's fitness).
"""

from __future__ import annotations

import torch


def z_score_normalize(fitness: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Center and scale fitness scores to zero mean, unit variance.

    Args:
        fitness: Raw fitness scores, shape (population_size,).
        eps: Small constant for numerical stability.

    Returns:
        Normalized scores, same shape.
    """
    mean = fitness.mean()
    std = fitness.std()
    return (fitness - mean) / (std + eps)


def rank_based_shaping(fitness: torch.Tensor) -> torch.Tensor:
    """Rank-based fitness shaping (Salimans et al. 2017, Appendix A).

    Replaces raw fitness values with utilities derived from rank.
    More robust to outliers than z-score normalization.

    The utility for rank k out of n is:
        u_k = max(0, log(n/2 + 1) - log(k)) / sum_utilities - 1/n

    Higher fitness = better. The member with the highest fitness gets
    rank 0 (best) and the highest utility. This matches the convention
    used in the optimizer where fitness = -loss.

    Args:
        fitness: Fitness scores, shape (population_size,). Higher is better.

    Returns:
        Shaped utilities, same shape. Sums to zero, in [-1/n, ~log(n)/n].
    """
    n = fitness.shape[0]

    # Check for all-tied fitness (e.g., flat loss landscape).
    # In this case, all members are equivalent — return zeros (no signal).
    if fitness.max() == fitness.min():
        return torch.zeros_like(fitness)

    # Sort descending (highest fitness = rank 0 = best).
    sorted_indices = fitness.argsort(descending=True)
    ranks = torch.empty_like(sorted_indices)
    ranks[sorted_indices] = torch.arange(n, device=fitness.device)

    # Utilities from Salimans et al. 2017.
    log_term = torch.log(torch.tensor(n / 2.0 + 1.0, dtype=fitness.dtype))
    raw_utilities = torch.clamp(
        log_term - torch.log(ranks.float() + 1.0),
        min=0.0,
    )
    utilities = raw_utilities / raw_utilities.sum() - 1.0 / n
    return utilities


def antithetic_fitness(fitness: torch.Tensor) -> torch.Tensor:
    """Compute antithetic fitness differences.

    For antithetic pairs (2k, 2k+1), the effective fitness used for
    the update is: f(2k) - f(2k+1). This halves variance compared
    to using single-sided perturbations.

    The returned tensor has one value per *pair* (half the population size).

    Args:
        fitness: Normalized fitness, shape (population_size,).
                 Must be even length, with pairs at indices (2k, 2k+1).

    Returns:
        Antithetic differences, shape (population_size // 2,).
    """
    if fitness.shape[0] % 2 != 0:
        raise ValueError("Population size must be even for antithetic pairs")
    pos = fitness[0::2]  # even indices: positive perturbation
    neg = fitness[1::2]  # odd indices: negative (antithetic)
    return pos - neg


def ars_normalize(fitness: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Augmented Random Search normalization: divide by std(fitness).

    Stabilizes effective learning rate as model improves and fitness
    variance shrinks. Unlike z-score, this preserves the mean (zero after
    rank shaping) and only rescales magnitude.

    Args:
        fitness: Fitness scores (typically after rank shaping), shape (population_size,).
        eps: Small constant for numerical stability.

    Returns:
        Normalized fitness, same shape.
    """
    std = fitness.std()
    if std < eps:
        return fitness
    return fitness / std


def elite_selection(
    raw_losses: torch.Tensor,
    anti_fitness: torch.Tensor,
    fraction: float,
) -> torch.Tensor:
    """Zero out low-signal antithetic pairs based on raw proxy evidence.

    Selects the top `fraction` of pairs by |raw_delta| (absolute difference
    between positive and negative member losses). Low-signal pairs (small
    |delta|) are zeroed out in the shaped anti_fitness.

    This follows the reviewer's advice: select elites from raw proxy evidence
    (before rank shaping), not from shaped utilities.

    Args:
        raw_losses: Raw losses, shape (population_size,). Must be even.
        anti_fitness: Shaped antithetic fitness, shape (n_pairs,).
        fraction: Fraction of pairs to keep (1.0 = keep all, 0.5 = top half).

    Returns:
        Filtered anti_fitness with low-signal pairs zeroed, shape (n_pairs,).
    """
    if fraction >= 1.0:
        return anti_fitness

    n_pairs = anti_fitness.shape[0]
    # Raw pairwise deltas (before any shaping)
    pos_losses = raw_losses[0::2]
    neg_losses = raw_losses[1::2]
    raw_delta = (pos_losses - neg_losses).abs()

    # Keep top fraction by |raw_delta|
    k = max(1, int(n_pairs * fraction))
    _, top_indices = raw_delta.topk(k)

    mask = torch.zeros(n_pairs, device=anti_fitness.device, dtype=anti_fitness.dtype)
    mask[top_indices] = 1.0
    return anti_fitness * mask


def ternary_fitness(losses: torch.Tensor) -> torch.Tensor:
    """Antithetic pair losses -> {-1, 0, +1} int8.

    For antithetic pairs (2k, 2k+1):
    - If loss[2k] < loss[2k+1] (positive perturbation is better): +1
    - If loss[2k] > loss[2k+1]: -1
    - If equal: 0

    Args:
        losses: Raw losses, shape (population_size,). Must be even.

    Returns:
        Ternary fitness, shape (population_size // 2,), dtype int8.
    """
    if losses.shape[0] % 2 != 0:
        raise ValueError("Population size must be even for antithetic pairs")
    pos = losses[0::2]  # positive perturbation losses
    neg = losses[1::2]  # negative perturbation losses
    # Lower loss = better. If neg > pos, positive is better -> +1.
    return (neg - pos).sign().to(torch.int8)
