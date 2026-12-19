"""LoRA-Pro factor-gradient correction (arXiv 2407.18242, Theorem 2.1) -- pure math.

For a low-rank head ``W = W0 + s B A`` (``B``: m x r, ``A``: r x n) with the
plain factor gradients ``gA = s B^T g`` and ``gB = s g A^T`` (``g`` = dL/dW),
the LoRA-Pro gradients minimize ``|s B gA' + s gB' A - g|_F`` over the factor
gradients and have the closed form

    gA' = (1/s^2) (B^T B)^{-1} gA + X A
    gB' = (1/s^2) [I - B (B^T B)^{-1} B^T] gB (A A^T)^{-1} - B X

with ``X`` (r x r) the solution of the Sylvester equation

    B^T B X + X A A^T = -(1/s^2) (B^T B)^{-1} gA A^T .

The equivalent product update ``s (B gA' + gB' A) = P_B g + (I - P_B) g P_A``
is the low-rank projection of the full gradient whichever ``X`` is used;
``X`` is the paper's choice that keeps the factor gradients closest to the
plain ones.  ``eps * I`` regularizes ``B^T B`` and ``A A^T`` before inversion
(OUR guard, not the paper's -- the paper assumes invertible Grams; a fresh
``B = 0`` head makes ``B^T B`` exactly zero).  The Sylvester equation is solved batched through
the eigendecompositions of the two symmetric positive definite Grams
(Bartels-Stewart on r x r), so the whole correction is a handful of r x r
(16 x 16) operations per expert per projection.

NEXT.md 5A.3 hands the corrected FACTOR gradients to the existing AdamW
(moments on the adjusted gradients).  The paper's Algorithm 2 runs Adam on
the dense equivalent gradient instead, which needs m x n moments per expert;
that variant is deliberately NOT implemented (documented in the T8 report).

A non-finite adjustment for an expert falls back to that expert's raw
gradients (``ok`` mask False) so a single degenerate head can never poison
a step.
"""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def _solve_sylvester_spd(
    p: torch.Tensor, q: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """Batched ``P X + X Q = C`` for symmetric positive definite ``P``, ``Q``."""
    lam_p, u_p = torch.linalg.eigh(p)
    lam_q, u_q = torch.linalg.eigh(q)
    c_tilde = u_p.transpose(-1, -2) @ c @ u_q
    denom = lam_p.unsqueeze(-1) + lam_q.unsqueeze(-2)
    x_tilde = c_tilde / denom
    return u_p @ x_tilde @ u_q.transpose(-1, -2)


@torch.no_grad()
def lora_pro_correct(
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    *,
    scale: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LoRA-Pro corrected gradients, batched over the leading expert dim.

    Shapes: ``grad_a``/``factor_a`` (E, r, n), ``grad_b``/``factor_b``
    (E, m, r).  Returns ``(grad_a', grad_b', ok)`` in float32 with ``ok``
    (E,) bool; rows with ``ok == False`` hold the RAW gradients (the
    adjustment was non-finite for that expert).
    """
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("product scale must be finite and positive")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("LoRA-Pro regularization must be finite and positive")
    ga = grad_a.detach().to(torch.float32)
    gb = grad_b.detach().to(torch.float32)
    a = factor_a.detach().to(torch.float32)
    b = factor_b.detach().to(torch.float32)
    if ga.ndim != 3 or gb.ndim != 3 or a.shape != ga.shape or b.shape != gb.shape:
        raise ValueError("LoRA-Pro expects (E, r, n) A-side and (E, m, r) B-side stacks")
    e, r, _n = ga.shape
    if gb.shape[0] != e or gb.shape[2] != r:
        raise ValueError("LoRA-Pro factor stacks disagree on experts or rank")
    inv_s2 = 1.0 / (float(scale) * float(scale))
    eye = torch.eye(r, dtype=torch.float32, device=ga.device).expand(e, r, r)
    btb = b.transpose(1, 2) @ b + float(eps) * eye
    aat = a @ a.transpose(1, 2) + float(eps) * eye
    # (B^T B)^{-1} gA  and  gB (A A^T)^{-1} through SPD solves (no explicit inverse).
    btb_inv_ga = torch.linalg.solve(btb, ga)  # (E, r, n)
    ga_plain = inv_s2 * btb_inv_ga
    # [I - B (B^T B)^{-1} B^T] gB = gB - B (B^T B)^{-1} (B^T gB)
    bt_gb = b.transpose(1, 2) @ gb  # (E, r, r)
    proj_gb = gb - b @ torch.linalg.solve(btb, bt_gb)  # (E, m, r)
    gb_plain = inv_s2 * torch.linalg.solve(
        aat, proj_gb.transpose(1, 2)
    ).transpose(1, 2)  # (E, m, r) = proj_gb (A A^T)^{-1}
    rhs = -(ga_plain @ a.transpose(1, 2))  # -(1/s^2)(B^T B)^{-1} gA A^T
    x = _solve_sylvester_spd(btb, aat, rhs)
    ga_pro = ga_plain + x @ a
    gb_pro = gb_plain - b @ x
    ok = torch.isfinite(ga_pro).flatten(1).all(dim=1) & torch.isfinite(gb_pro).flatten(1).all(dim=1)
    keep = ok.view(e, 1, 1)
    ga_pro = torch.where(keep, ga_pro, ga)
    gb_pro = torch.where(keep, gb_pro, gb)
    return ga_pro, gb_pro, ok


@torch.no_grad()
def equivalent_update(
    grad_a: torch.Tensor, grad_b: torch.Tensor, factor_a: torch.Tensor, factor_b: torch.Tensor, *, scale: float
) -> torch.Tensor:
    """``s (B gA + gB A)`` -- the product-space gradient the factor step realizes."""
    a = factor_a.to(torch.float32)
    b = factor_b.to(torch.float32)
    return float(scale) * (b @ grad_a.to(torch.float32) + grad_b.to(torch.float32) @ a)


@torch.no_grad()
def low_rank_projection(
    full_grad: torch.Tensor, factor_a: torch.Tensor, factor_b: torch.Tensor
) -> torch.Tensor:
    """``P_B g + (I - P_B) g P_A`` -- the LoRA-Pro target (tests / smoke only)."""
    a = factor_a.to(torch.float64)
    b = factor_b.to(torch.float64)
    g = full_grad.to(torch.float64)
    p_b = b @ torch.linalg.pinv(b.transpose(-1, -2) @ b) @ b.transpose(-1, -2)
    p_a = a.transpose(-1, -2) @ torch.linalg.pinv(a @ a.transpose(-1, -2)) @ a
    eye = torch.eye(p_b.shape[-1], dtype=torch.float64, device=g.device)
    return p_b @ g + (eye - p_b) @ g @ p_a
