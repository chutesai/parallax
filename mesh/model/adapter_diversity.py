"""Owner-side fleet-diversity telemetry for the stacked learner A factors.

NEXT.md 5A "Decentralized semantics": every learner trains an expert in its
own rank-r subspace and the owner folds the mean of their products, so the
fleet's update has rank up to ``n_learners x r``.  A fleet-wide basis would
collapse that to ``r``; this module makes such a collapse visible at every
fold, per expert and per projection, from the A factors the owner already
holds (up to 31 x 16 rows):

* ``effective_rank``: the ENTROPY-based effective rank of Roy & Vetterli
  (2007) of the stacked matrix ``[A_1; ...; A_n]`` (n*r x d): with
  ``p_i = sigma_i / sum(sigma)`` over its singular values,
  ``erank = exp(-sum p_i log p_i)``.  Identical subspaces give ~r, fully
  diverse orthogonal subspaces give ~n*r.  (Chosen over a singular-value
  threshold because it needs no scale-dependent cutoff; the stacked rows of
  different learners carry different norms.)
* ``mean_principal_angle``: the mean over learner PAIRS of the mean of the r
  principal angles (radians) between the row spaces of ``A_i`` and ``A_j``
  (QR of each ``A_i^T`` -> orthonormal basis ``Q_i``; the cosines are the
  singular values of ``Q_i^T Q_j``).  0 = identical subspaces, pi/2 =
  orthogonal.

One small SVD (n*r x d) plus n QRs and n^2 r x r SVDs per call: cheap at
n <= 31, r = 16, d <= 2304.  Pure function of the stack; the single call
site is the owner aggregation's diagnostics block.
"""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def factor_stack_diversity(a_stack: torch.Tensor) -> dict[str, float]:
    """Diversity statistics of ``a_stack`` (n, r, d): see the module docstring.

    Returns ``{"effective_rank", "mean_principal_angle", "learners"}``.  A
    stack with fewer than two learners reports ``mean_principal_angle`` as
    ``nan`` and the effective rank of the single learner; an all-zero stack
    reports zero effective rank.
    """
    if a_stack.ndim != 3:
        raise ValueError("factor stack must be (learners, rank, fan_in)")
    n, r, d = a_stack.shape
    stack = a_stack.detach().to(torch.float32)
    out = {"effective_rank": 0.0, "mean_principal_angle": math.nan, "learners": float(n)}
    if n == 0:
        return out
    flat = stack.reshape(n * r, d)
    finite = bool(torch.isfinite(flat).all())
    if finite:
        sigma = torch.linalg.svdvals(flat)
        total = float(sigma.sum().item())
        if total > 0.0:
            p = sigma / total
            p = p[p > 0]
            out["effective_rank"] = float(torch.exp(-(p * p.log()).sum()).item())
    if n < 2 or not finite:
        return out
    # Orthonormal row-space bases (d x r each) through QR of A_i^T.
    q, _ = torch.linalg.qr(stack.transpose(1, 2))  # (n, d, r)
    cross = torch.einsum("idr,jds->ijrs", q, q)  # (n, n, r, r)
    cosines = torch.linalg.svdvals(cross).clamp(-1.0, 1.0)  # (n, n, r)
    angles = torch.acos(cosines).mean(dim=-1)  # (n, n)
    pair_mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=angles.device), diagonal=1)
    out["mean_principal_angle"] = float(angles[pair_mask].mean().item())
    return out
