"""Rank-1 perturbation generation for EGGROLL.

EGGROLL perturbs weight matrices W ∈ R^(m×n) using rank-r factors:
    A ∈ R^(m×r),  B ∈ R^(n×r)
so the perturbed weight is  W + σ·(A @ B.T).

This module generates A and B from a deterministic seed, supports
antithetic (paired) sampling, and can batch-generate perturbations
for an entire population without Python loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from mesh.eggroll.seed import derive_generator


@dataclass(frozen=True)
class Perturbation:
    """A single rank-r perturbation for one parameter."""

    A: torch.Tensor  # (m, r)
    B: torch.Tensor  # (n, r)
    sign: float  # +1 or -1 (antithetic)


@dataclass(frozen=True)
class ESParamSpec:
    """Specifies which parameters are perturbed and at what rank."""

    name: str
    shape: tuple[int, ...]  # original parameter shape (must be 2-D for low-rank)
    rank: int  # perturbation rank r
    sigma_scale: float = 1.0  # RMS of reference weight for relative sigma


def generate_factors(
    m: int,
    n: int,
    rank: int,
    generator: torch.Generator,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate A ∈ R^(m×r), B ∈ R^(n×r) from the given generator.

    Entries are iid standard normal, scaled by 1/√r so that A @ B.T
    has entries of O(1) regardless of rank.
    """
    scale = rank**-0.5
    A = torch.randn(m, rank, generator=generator, dtype=dtype, device="cpu") * scale
    B = torch.randn(n, rank, generator=generator, dtype=dtype, device="cpu") * scale
    return A, B


def generate_perturbation(
    spec: ESParamSpec,
    base_seed: int,
    step: int,
    param_group: int,
    member_id: int,
    dtype: torch.dtype = torch.float32,
) -> Perturbation:
    """Generate a single perturbation for one parameter and one population member.

    Antithetic sampling: even member_id → sign=+1, odd → sign=-1.
    Paired members (2k, 2k+1) share the same factors but opposite sign.
    """
    # Antithetic pair: both members in a pair use the same seed (from the even id).
    pair_id = member_id // 2
    sign = 1.0 if member_id % 2 == 0 else -1.0

    gen = derive_generator(base_seed, step, param_group, pair_id)
    m, n = spec.shape
    A, B = generate_factors(m, n, spec.rank, gen, dtype=dtype)
    return Perturbation(A=A, B=B, sign=sign)


def generate_population(
    spec: ESParamSpec,
    base_seed: int,
    step: int,
    param_group: int,
    population_size: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-generate perturbations for the full population.

    Returns stacked tensors (no Python loops over members for the actual
    computation — the generation itself is sequential because each member
    needs its own RNG stream, but the results are stacked for downstream
    batched math).

    Args:
        spec: Parameter specification.
        base_seed: Root seed.
        step: ES round number.
        param_group: Parameter index.
        population_size: Must be even (antithetic pairing).
        dtype: Tensor dtype.

    Returns:
        A_pop: (population_size, m, r)
        B_pop: (population_size, n, r)
        signs: (population_size,)  — +1 or -1
    """
    if population_size % 2 != 0:
        raise ValueError("population_size must be even for antithetic sampling")

    m, n = spec.shape
    num_pairs = population_size // 2

    A_pairs = []
    B_pairs = []

    for pair_idx in range(num_pairs):
        gen = derive_generator(base_seed, step, param_group, pair_idx)
        A, B = generate_factors(m, n, spec.rank, gen, dtype=dtype)
        A_pairs.append(A)
        B_pairs.append(B)

    # Stack pairs: (num_pairs, m, r) and (num_pairs, n, r).
    A_pair_stack = torch.stack(A_pairs)
    B_pair_stack = torch.stack(B_pairs)

    # Expand to full population by repeating each pair (positive then negative).
    # Uses expand + reshape to share memory instead of duplicating tensors.
    # Result: [A0, A0, A1, A1, ...] — same tensor object per pair.
    A_pop = A_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, m, spec.rank)
    B_pop = B_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, n, spec.rank)

    # Signs: [+1, -1, +1, -1, ...]
    signs_t = torch.tensor([1.0, -1.0] * num_pairs, dtype=dtype)

    return A_pop, B_pop, signs_t


def generate_population_pairs(
    spec: ESParamSpec,
    base_seed: int,
    step: int,
    param_group: int,
    pair_ids: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate perturbation factors for specific pair IDs only.

    Like generate_population but only generates factors for the specified
    pairs. Each pair's RNG is independent (via derive_generator), so we
    can jump directly to any pair without generating all preceding pairs.

    Args:
        spec: Parameter specification.
        base_seed: Root seed.
        step: ES round number.
        param_group: Parameter index.
        pair_ids: Pair indices to generate (0-indexed).
        dtype: Tensor dtype.

    Returns:
        A_pop: (2*len(pair_ids), m, r) — interleaved pos/neg per pair.
        B_pop: (2*len(pair_ids), n, r)
        signs: (2*len(pair_ids),) — +1, -1 alternating.
    """
    m, n = spec.shape
    n_pairs = len(pair_ids)

    if n_pairs == 0:
        return (
            torch.empty(0, m, spec.rank, dtype=dtype),
            torch.empty(0, n, spec.rank, dtype=dtype),
            torch.empty(0, dtype=dtype),
        )

    A_pairs = []
    B_pairs = []

    for pair_idx in pair_ids:
        gen = derive_generator(base_seed, step, param_group, pair_idx)
        A, B = generate_factors(m, n, spec.rank, gen, dtype=dtype)
        A_pairs.append(A)
        B_pairs.append(B)

    A_pair_stack = torch.stack(A_pairs)
    B_pair_stack = torch.stack(B_pairs)

    population_size = n_pairs * 2
    A_pop = A_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, m, spec.rank)
    B_pop = B_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, n, spec.rank)

    signs_t = torch.tensor([1.0, -1.0] * n_pairs, dtype=dtype)

    return A_pop, B_pop, signs_t


def generate_int8_factors(
    m: int,
    n: int,
    rank: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate int8 factors A in Z^(m x r), B in Z^(n x r).

    Entries are iid uniform in [-127, 128) (int8 range).
    No scaling — the raw integer values are used in the int32 accumulator.
    """
    A = torch.randint(-127, 128, (m, rank), generator=generator, dtype=torch.int8)
    B = torch.randint(-127, 128, (n, rank), generator=generator, dtype=torch.int8)
    return A, B


def generate_int8_population_pairs(
    spec: ESParamSpec,
    base_seed: int,
    step: int,
    param_group: int,
    pair_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate int8 perturbation factors for specific pair IDs.

    Same structure as generate_population_pairs but with int8 factors.

    Returns:
        A_pop: (2*len(pair_ids), m, r) int8 — interleaved pos/neg per pair.
        B_pop: (2*len(pair_ids), n, r) int8
        signs: (2*len(pair_ids),) float — +1, -1 alternating.
    """
    m, n = spec.shape
    n_pairs = len(pair_ids)

    if n_pairs == 0:
        return (
            torch.empty(0, m, spec.rank, dtype=torch.int8),
            torch.empty(0, n, spec.rank, dtype=torch.int8),
            torch.empty(0, dtype=torch.float32),
        )

    A_pairs = []
    B_pairs = []

    for pair_idx in pair_ids:
        gen = derive_generator(base_seed, step, param_group, pair_idx)
        A, B = generate_int8_factors(m, n, spec.rank, gen)
        A_pairs.append(A)
        B_pairs.append(B)

    A_pair_stack = torch.stack(A_pairs)
    B_pair_stack = torch.stack(B_pairs)

    population_size = n_pairs * 2
    A_pop = A_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, m, spec.rank)
    B_pop = B_pair_stack.unsqueeze(1).expand(-1, 2, -1, -1).reshape(population_size, n, spec.rank)

    signs_t = torch.tensor([1.0, -1.0] * n_pairs, dtype=torch.float32)

    return A_pop, B_pop, signs_t
