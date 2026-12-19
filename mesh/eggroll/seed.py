"""Deterministic seed derivation for EGGROLL.

All randomness in EGGROLL flows from a single base seed through a
deterministic integer arithmetic schedule. This ensures that any worker
can reconstruct the exact perturbations used by any other worker, given
only the base seed and the position identifiers (step, param_group, member_id).

RNG is CPU-only via torch.Generator to avoid CUDA nondeterminism.
"""

import torch

# Large primes for mixing. Chosen to be coprime and spread across the
# 64-bit range so that small changes in inputs produce large changes in output.
_P1 = 6_364_136_223_846_793_005
_P2 = 1_442_695_040_888_963_407
_P3 = 2_862_933_555_777_941_757
_P4 = 3_037_000_499

# Mask to keep values in int64 range (torch.Generator uses 64-bit seeds).
_MASK = (1 << 63) - 1


def derive_seed(
    base_seed: int,
    step: int,
    param_group: int,
    member_id: int,
) -> int:
    """Derive a deterministic seed from position identifiers.

    Uses integer arithmetic mixing (no hashing, no Python hash()).
    The same inputs always produce the same output, across machines
    and Python versions.

    Args:
        base_seed: Root seed for the entire training run.
        step: ES round / step number.
        param_group: Index identifying the parameter being perturbed.
        member_id: Population member index.

    Returns:
        A non-negative 63-bit integer seed.
    """
    s = base_seed
    s = ((s ^ (step * _P1)) + _P2) & _MASK
    s = ((s ^ (param_group * _P3)) + _P4) & _MASK
    s = ((s ^ (member_id * _P2)) + _P1) & _MASK
    # Final avalanche: ensure all bits are mixed.
    s = ((s >> 33) ^ s) & _MASK
    s = (s * _P3) & _MASK
    s = ((s >> 33) ^ s) & _MASK
    return s


def make_generator(seed: int) -> torch.Generator:
    """Create a CPU torch.Generator seeded deterministically.

    Always CPU — CUDA generators are not reproducible across devices.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


def derive_generator(
    base_seed: int,
    step: int,
    param_group: int,
    member_id: int,
) -> torch.Generator:
    """Convenience: derive seed and create a generator in one call."""
    return make_generator(derive_seed(base_seed, step, param_group, member_id))
