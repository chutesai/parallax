"""Gradient-aligned adapter reseed ("GA-A", after LoRA-GA arXiv 2407.05000) -- pure math.

NEXT.md section 5A.2 (sealed semantics, design ruling 2026-09-19 round 1): at
genesis and at every head restart the learner samples the dense expert-weight
gradient G (per expert, per projection) over the first K micro-batches after
the reset and installs

    A_init = GA_ROW_SCALE * V_r^T      (rows = the top-r right singular vectors of G)
    B_init = 0

so the fresh head's ROW SPACE is the top-r right singular subspace of the data
it is about to train on, instead of a random subspace.  ``B = 0`` keeps the
genesis product exactly zero, so the owner still synthesizes every anchor from
the seed (the product subtraction is zero whatever A is) and NO genesis row
crosses the wire: the head's first capture ships the ordinary genesis-anchored
delta ``H - H_seed`` through the factor codec (byte accounting identical to
the legacy zero_b path).  This is the deliberate departure from the paper,
whose init puts U[r+1:2r] into B and subtracts the non-zero initial product
from the frozen weight (a data-dependent genesis product the owner could not
synthesize).

Scaling (``GA_ROW_SCALE = 1/sqrt(3)``): the rows of A are orthonormal before
scaling, so ``|A|_F = GA_ROW_SCALE * sqrt(r)``.  The legacy zero_b A is
``uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))``, ``E[a^2] = 1/(3 fan_in)``,
``E|A|_F^2 = r/3``: the aligned A is ENERGY-MATCHED to the legacy random A
(the adapter LR / AdamW tuning of the lane carries over unchanged), not the
paper's SGD "stable-output" rule (``d_out^(1/4)/sqrt(gamma)``, ``eta =
alpha/sqrt(r)``), which is meaningless under AdamW's elementwise
normalization.

What the alignment buys under AdamW: the first B step is ``-lr *
sign(gB) = -lr * sign(G A^T)`` (elementwise, after Adam's first-step
normalization), so the first product update ``s * dB * A`` lies EXACTLY in
the row space ``span(V_r)`` while its column side (the U_r directions that a
plain-gradient step would carry, ``dW = -lr s^2 c^2 P_r(G)`` under SGD) is
sign-distorted.  The row space is what the fold's rank-r subspace diversity is
about; the column side self-corrects within a few Adam steps.

Numerics: the rank-r directions come from the Gram matrix of the smaller side
(one batched ``eigh`` on ``(S, n, n)`` or ``(S, m, m)`` per projection per
alignment wave) -- deterministic for identical input on identical hardware,
which the box-synchronous ranks need (the same reduced sample -> bit-identical
heads).  On CUDA the sample bank is bf16 (the owner-path accumulate kernels):
the Gram is formed in fp32 from a bf16-rounded matrix, so singular values
below ~1e-2 of sigma_max are noise; rank 16 of a real expert gradient sits far
above that.

Everything here is float32 on the caller's device and free of fleet state;
``federated_relora.py`` owns sampling, holds and installs.
"""
from __future__ import annotations

import math

import torch

# |A_init|_F == E|A_zero_b|_F  (see the module docstring).
GA_ROW_SCALE = 1.0 / math.sqrt(3.0)


@torch.no_grad()
def top_singular_directions_batched(
    grads: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-``rank`` singular triplets of a stack ``grads`` (S, m, n) via ONE
    batched ``eigh`` on the smaller Gram.

    Returns ``(U_r (S, m, r), sigma (S, r), V_r (S, n, r))`` in DESCENDING
    singular value order, float32.  Exactly rank-deficient samples (fewer than
    ``rank`` non-zero singular values) return zero columns for the missing
    directions.
    """
    if grads.ndim != 3:
        raise ValueError("gradient samples must be a (S, m, n) stack")
    _s, m, n = grads.shape
    r = int(rank)
    if r <= 0 or r > min(m, n):
        raise ValueError(
            f"rank {r} must lie in [1, min(m, n)={min(m, n)}] for {m}x{n} samples"
        )
    g = grads.detach().to(torch.float32)
    if n <= m:
        gram = g.transpose(1, 2) @ g  # (S, n, n)
        evals, evecs = torch.linalg.eigh(gram)
        v = evecs[:, :, -r:].flip(-1)  # (S, n, r), descending
        sigma = evals[:, -r:].flip(-1).clamp_min(0.0).sqrt()  # (S, r)
        u = g @ v  # (S, m, r) = U_r * sigma
        safe = sigma.clamp_min(1e-30).unsqueeze(1)
        u = torch.where(sigma.unsqueeze(1) > 0, u / safe, torch.zeros_like(u))
    else:
        gram = g @ g.transpose(1, 2)  # (S, m, m)
        evals, evecs = torch.linalg.eigh(gram)
        u = evecs[:, :, -r:].flip(-1)  # (S, m, r)
        sigma = evals[:, -r:].flip(-1).clamp_min(0.0).sqrt()
        v = g.transpose(1, 2) @ u  # (S, n, r) = V_r * sigma
        safe = sigma.clamp_min(1e-30).unsqueeze(1)
        v = torch.where(sigma.unsqueeze(1) > 0, v / safe, torch.zeros_like(v))
    return u, sigma, v


@torch.no_grad()
def top_singular_directions(
    grad: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-matrix form of ``top_singular_directions_batched``:
    ``(U_r (m x r), sigma (r,), V_r (n x r))``."""
    if grad.ndim != 2:
        raise ValueError("gradient sample must be a matrix")
    u, sigma, v = top_singular_directions_batched(grad.unsqueeze(0), rank)
    return u[0], sigma[0], v[0]


@torch.no_grad()
def gradient_aligned_factors_batched(
    grads: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GA-A aligned init for a stack of sampled gradients (S, m, n).

    Returns ``(A_init (S, r, n), US (S, m, r), sigma (S, r))``: ``A_init`` is
    the factor to install (``B_init`` is zero by contract), ``US = U_r
    diag(sigma)`` and ``sigma`` are kept for the first-fold alignment
    telemetry (``P_r(G) = US @ (A_init / GA_ROW_SCALE)``).
    """
    u, sigma, v = top_singular_directions_batched(grads, rank)
    a_init = v.transpose(1, 2).contiguous() * GA_ROW_SCALE
    us = u * sigma.unsqueeze(1)
    return a_init, us, sigma


@torch.no_grad()
def gradient_aligned_factors(
    grad: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-matrix form of ``gradient_aligned_factors_batched``."""
    if grad.ndim != 2:
        raise ValueError("gradient sample must be a matrix")
    a_init, us, sigma = gradient_aligned_factors_batched(grad.unsqueeze(0), rank)
    return a_init[0], us[0], sigma[0]


@torch.no_grad()
def rank_r_projection(us: torch.Tensor, anchor_a: torch.Tensor) -> torch.Tensor:
    """Dense ``P_r(G) = US @ V_r^T`` with ``V_r^T = anchor_a / GA_ROW_SCALE``
    (the aligned genesis row) -- tests and the smoke script only."""
    return us.to(torch.float32) @ (anchor_a.to(torch.float32) / GA_ROW_SCALE)


@torch.no_grad()
def first_fold_alignment(
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    anchor_a: torch.Tensor,
    us: torch.Tensor,
    scale: float,
) -> float:
    """Cosine between the head's first fold delta ``s B A`` (genesis product
    zero, so the delta is the product itself) and the rank-r projected
    DESCENT direction ``-P``, ``P = US V^T`` with ``V^T = anchor_a /
    GA_ROW_SCALE`` (the aligned genesis row, orthonormal rows up to the row
    scale): +1 means the head moved exactly along the full-gradient rank-r
    step, 0 orthogonal, -1 against it (NEXT.md 5A.2 telemetry, sign chosen so
    that "aligned" reads positive).

    All in r x r algebra: ``<B A, U S V^T> = sum((B^T US) * (A V))``,
    ``|B A|^2 = <B^T B, A A^T>``, ``|P| = |US|_F``.  Returns 0.0 when either
    side has no mass (a head that never moved, or an empty sample).
    """
    a = factor_a.detach().to(torch.float32)
    b = factor_b.detach().to(torch.float32)
    v = anchor_a.detach().to(torch.float32).transpose(0, 1) / GA_ROW_SCALE  # n x r
    us_f = us.detach().to(torch.float32)
    bt_us = b.transpose(0, 1) @ us_f  # r x r
    av = a @ v  # r x r
    numerator = -float(scale) * float((bt_us * av).sum().item())  # descent = -P
    delta_norm = float(scale) * math.sqrt(
        max(
            0.0,
            float(((b.transpose(0, 1) @ b) * (a @ a.transpose(0, 1))).sum().item()),
        )
    )
    proj_norm = float(us_f.norm().item())
    if delta_norm <= 1e-30 or proj_norm <= 1e-30:
        return 0.0
    value = numerator / (delta_norm * proj_norm)
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


@torch.no_grad()
def anchor_signature(anchor_a: torch.Tensor) -> torch.Tensor:
    """Cheap (2,) fp64 fingerprint of an anchor row (sum, sum of squares):
    the first-fold telemetry refuses to compare against an anchor that moved
    between alignment and the first capture."""
    a = anchor_a.detach().to(torch.float64)
    return torch.stack([a.sum(), a.square().sum()]).cpu()
