"""Product-space Muon updates for anchored low-rank expert adapters.

The factor convention in Mesh is ``W_delta = scale * B @ A`` with
``A[..., rank, in]`` and ``B[..., out, rank]``.  LoRA-Muon is written in the
paper convention ``W_delta = A_paper @ B_paper.T``; therefore
``A_paper = sqrt(scale) * B`` and ``B_paper = sqrt(scale) * A.T``.

The inverse-root and Polar Express coefficient sequences are copied from
Algorithm 1 and Appendix C of arXiv:2606.12921.  The optional ``owner_match``
orthogonalizer uses Mesh's existing dense-Muon polynomial so a qualification
arm can isolate product-space geometry from the numerical matrix-sign kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mesh.optim.muon import newton_schulz_orthogonalize


_POLAR_EXPRESS_COEFFICIENTS = (
    (7.2086, -15.5131, 9.0178),
    (3.9623, -2.5813, 0.4542),
    (3.9466, -2.5765, 0.4544),
    (3.8991, -2.5671, 0.4566),
    (3.7186, -2.5308, 0.4653),
    (3.1390, -2.3073, 0.4733),
    (2.1715, -1.5246, 0.3885),
    (1.8648, -1.2224, 0.3577),
)

_INVERSE_ROOT_COEFFICIENTS = (
    (7.424865680309214, -18.39581635618996, 12.896720413604342),
    (3.4877256051546017, -2.3300436563986993, 0.4404692168431095),
    (2.7766085124882527, -2.070643152532662, 0.46302261050004967),
    (1.9913142104341506, -1.373936700681269, 0.3875934979568538),
    (1.8754637749479246, -1.2505152090010534, 0.37505152463617264),
    (1.874999066623701, -1.2499981332141676, 0.37499906659046633),
    (1.875, -1.25, 0.375),
)


@dataclass(frozen=True)
class LoRAMuonFactorUpdate:
    """One batched product-space update and its conditioning diagnostics."""

    next_a: torch.Tensor
    next_b: torch.Tensor
    tangent_alignment: torch.Tensor
    tangent_norm: torch.Tensor
    gram_condition: torch.Tensor
    factor_log_balance: torch.Tensor


def polar_express_orthogonalize(
    matrices: torch.Tensor,
    *,
    steps: int = 8,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate a matrix-sign/polar factor with Polar Express."""

    if matrices.ndim not in {2, 3}:
        raise ValueError("Polar Express input must be a matrix or matrix batch")
    if not 1 <= steps <= len(_POLAR_EXPRESS_COEFFICIENTS):
        raise ValueError(
            f"Polar Express steps must be in [1, {len(_POLAR_EXPRESS_COEFFICIENTS)}]"
        )
    if eps <= 0.0:
        raise ValueError("Polar Express epsilon must be positive")

    squeeze = matrices.ndim == 2
    values = matrices.unsqueeze(0) if squeeze else matrices
    compute_dtype = torch.bfloat16 if values.device.type == "cuda" else torch.float32
    values = values.to(dtype=compute_dtype)
    transposed = values.shape[-2] > values.shape[-1]
    if transposed:
        values = values.transpose(-2, -1)
    values = values / values.float().norm(dim=(-2, -1), keepdim=True).clamp_min(eps).to(
        values.dtype
    )
    for a, b, c in _POLAR_EXPRESS_COEFFICIENTS[:steps]:
        gram = values @ values.transpose(-2, -1)
        values = a * values + (b * gram + c * (gram @ gram)) @ values
    if transposed:
        values = values.transpose(-2, -1)
    return values.squeeze(0) if squeeze else values


def matrix_inverse_sqrt_ns(
    matrices: torch.Tensor,
    *,
    steps: int = 7,
    eps: float = 1e-5,
    gamma: float = 1.001,
) -> torch.Tensor:
    """Damped Newton--Schulz inverse square root for a PSD matrix batch."""

    if matrices.ndim not in {2, 3}:
        raise ValueError("inverse-root input must be a matrix or matrix batch")
    if matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("inverse-root input must be square")
    if not 1 <= steps <= len(_INVERSE_ROOT_COEFFICIENTS):
        raise ValueError(
            f"inverse-root steps must be in [1, {len(_INVERSE_ROOT_COEFFICIENTS)}]"
        )
    if eps <= 0.0 or gamma <= 1.0:
        raise ValueError("inverse-root epsilon must be positive and gamma > 1")

    squeeze = matrices.ndim == 2
    psd = matrices.unsqueeze(0) if squeeze else matrices
    psd = 0.5 * (psd.float() + psd.float().transpose(-2, -1))
    batch = psd.shape[0]
    rank = psd.shape[-1]
    eye = torch.eye(rank, dtype=torch.float32, device=psd.device).expand(batch, -1, -1)
    norms = psd.norm(dim=(-2, -1), keepdim=True)
    active = norms > torch.finfo(torch.float32).tiny
    safe_norms = torch.where(active, norms, torch.ones_like(norms))
    iterate = psd / safe_norms + eps * eye
    inverse_root = eye.clone()
    gamma3 = gamma**3
    gamma5 = gamma**5
    for a, b, c in _INVERSE_ROOT_COEFFICIENTS[:steps]:
        iterate2 = iterate @ iterate
        polynomial = (
            (a / gamma) * eye + (b / gamma3) * iterate + (c / gamma5) * iterate2
        )
        inverse_root = inverse_root @ polynomial
        polynomial2 = polynomial @ polynomial
        iterate = iterate @ polynomial2
        iterate = 0.5 * (iterate + iterate.transpose(-2, -1))
    inverse_root = inverse_root / safe_norms.sqrt()
    inverse_root = torch.where(active, inverse_root, torch.zeros_like(inverse_root))
    return inverse_root.squeeze(0) if squeeze else inverse_root


def _trace_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left * right.transpose(-2, -1)).sum(dim=(-2, -1))


def _frobenius_condition_proxy(
    gram: torch.Tensor,
    inverse_root: torch.Tensor,
) -> torch.Tensor:
    """Solver-free condition proxy using the inverse root already computed.

    ``torch.linalg.eigvalsh`` creates a cuSOLVER handle and workspace. That is
    disproportionate for rank-16 telemetry and can fail when a 32 GB worker is
    otherwise running near its steady-state HBM ceiling. The normalized
    Frobenius condition is one for an isotropic Gram and grows with anisotropy:

        ||G||_F ||G^-1||_F / rank.

    It is diagnostic only and does not alter the LoRA-Muon update.
    """

    inverse_gram = inverse_root.transpose(-2, -1) @ inverse_root
    rank = gram.shape[-1]
    condition = (
        gram.float().norm(dim=(-2, -1))
        * inverse_gram.float().norm(dim=(-2, -1))
        / float(rank)
    )
    return condition.clamp_min(1.0)


def lora_muon_factor_update(
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    direction_a: torch.Tensor,
    direction_b: torch.Tensor,
    *,
    learning_rate: float | torch.Tensor,
    scale: float = 1.0,
    weight_decay: float = 0.0,
    orthogonalizer: str = "owner_match",
    sign_steps: int = 5,
    inverse_root_steps: int = 7,
    inverse_root_eps: float = 1e-5,
    collect_diagnostics: bool = True,
    validate_step_values: bool = True,
) -> LoRAMuonFactorUpdate:
    """Apply one gauge-aware LoRA-Muon step to ``scale * B @ A``.

    Inputs may be a single factor pair or a batch. ``learning_rate`` is the
    desired ambient spectral radius, before LoRA-Muon's equal half-radius
    allocation to the two tangent components.
    """

    if factor_a.ndim not in {2, 3} or factor_b.ndim != factor_a.ndim:
        raise ValueError("LoRA-Muon factors must be matrices or matrix batches")
    if factor_a.shape[-2] != factor_b.shape[-1]:
        raise ValueError("LoRA-Muon factor ranks do not match")
    if direction_a.shape != factor_a.shape or direction_b.shape != factor_b.shape:
        raise ValueError("LoRA-Muon direction shapes must match their factors")
    if scale <= 0.0:
        raise ValueError("LoRA-Muon product scale must be positive")
    if weight_decay < 0.0:
        raise ValueError("LoRA-Muon weight decay must be non-negative")
    if orthogonalizer not in {"owner_match", "polar_express"}:
        raise ValueError(
            "LoRA-Muon orthogonalizer must be owner_match or polar_express"
        )

    squeeze = factor_a.ndim == 2
    a = factor_a.unsqueeze(0) if squeeze else factor_a
    b = factor_b.unsqueeze(0) if squeeze else factor_b
    da_direction = direction_a.unsqueeze(0) if squeeze else direction_a
    db_direction = direction_b.unsqueeze(0) if squeeze else direction_b
    a = a.float()
    b = b.float()
    da_direction = da_direction.float()
    db_direction = db_direction.float()

    root_scale = math.sqrt(float(scale))
    paper_a = root_scale * b
    paper_b = root_scale * a.transpose(-2, -1)
    paper_direction_a = db_direction / root_scale
    paper_direction_b = da_direction.transpose(-2, -1) / root_scale
    gram_a = paper_a.transpose(-2, -1) @ paper_a
    gram_b = paper_b.transpose(-2, -1) @ paper_b
    inverse_a = matrix_inverse_sqrt_ns(
        gram_a,
        steps=inverse_root_steps,
        eps=inverse_root_eps,
    )
    inverse_b = matrix_inverse_sqrt_ns(
        gram_b,
        steps=inverse_root_steps,
        eps=inverse_root_eps,
    )

    whitened_a = paper_direction_a @ inverse_b
    whitened_b = paper_direction_b @ inverse_a
    if orthogonalizer == "polar_express":
        signed_a = polar_express_orthogonalize(whitened_a, steps=sign_steps)
        signed_b = polar_express_orthogonalize(whitened_b, steps=sign_steps)
    else:
        signed_a = newton_schulz_orthogonalize(whitened_a, steps=sign_steps)
        signed_b = newton_schulz_orthogonalize(whitened_b, steps=sign_steps)

    eta = torch.as_tensor(learning_rate, dtype=torch.float32, device=a.device)
    if eta.ndim == 0:
        eta = eta.expand(a.shape[0])
    if eta.shape != (a.shape[0],):
        raise ValueError(
            "LoRA-Muon learning rate must be scalar or one value per batch row"
        )
    if validate_step_values:
        eta_nonnegative = torch.all(eta >= 0.0)
        if eta.is_cuda and hasattr(torch, "_assert_async"):
            torch._assert_async(
                eta_nonnegative,
                "LoRA-Muon learning rate must be non-negative",
            )
        elif not bool(eta_nonnegative):
            raise ValueError("LoRA-Muon learning rate must be non-negative")
    eta_view = eta.view(-1, 1, 1)
    delta_paper_a = -0.5 * eta_view * (signed_a.float() @ inverse_b)
    delta_paper_b = -0.5 * eta_view * (signed_b.float() @ inverse_a)
    delta_b = delta_paper_a / root_scale
    delta_a = delta_paper_b.transpose(-2, -1) / root_scale

    decay_squared = 1.0 - weight_decay * eta
    if validate_step_values:
        decay_positive = torch.all(decay_squared > 0.0)
        if decay_squared.is_cuda and hasattr(torch, "_assert_async"):
            torch._assert_async(
                decay_positive,
                "LoRA-Muon split weight decay became non-positive",
            )
        elif not bool(decay_positive):
            raise ValueError("LoRA-Muon split weight decay became non-positive")
    decay = decay_squared.sqrt().view(-1, 1, 1)
    next_a = decay * a + delta_a / decay
    next_b = decay * b + delta_b / decay

    if not collect_diagnostics:
        zeros = torch.zeros(
            a.shape[0],
            dtype=torch.float32,
            device=a.device,
        )
        if squeeze:
            zeros = zeros[0]
        return LoRAMuonFactorUpdate(
            next_a=next_a[0] if squeeze else next_a,
            next_b=next_b[0] if squeeze else next_b,
            tangent_alignment=zeros,
            tangent_norm=zeros,
            gram_condition=zeros,
            factor_log_balance=zeros,
        )

    # Report the first-order product-space geometry before the O(eta^2)
    # cross term. These r-by-r contractions avoid materializing dense updates.
    delta_b_gram = delta_b.transpose(-2, -1) @ delta_b
    a_gram = a @ a.transpose(-2, -1)
    b_gram = b.transpose(-2, -1) @ b
    delta_a_gram = delta_a @ delta_a.transpose(-2, -1)
    b_component_sq = _trace_product(delta_b_gram, a_gram).clamp_min(0.0)
    a_component_sq = _trace_product(b_gram, delta_a_gram).clamp_min(0.0)
    cross = _trace_product(
        delta_b.transpose(-2, -1) @ b,
        delta_a @ a.transpose(-2, -1),
    )
    denominator = (b_component_sq * a_component_sq).sqrt().clamp_min(1e-30)
    alignment = (cross / denominator).clamp(-1.0, 1.0)
    tangent_sq = (b_component_sq + a_component_sq + 2.0 * cross).clamp_min(0.0)
    tangent_norm = float(scale) * tangent_sq.sqrt()
    gram_condition = torch.maximum(
        _frobenius_condition_proxy(gram_a, inverse_a),
        _frobenius_condition_proxy(gram_b, inverse_b),
    )
    factor_log_balance = (
        paper_a.norm(dim=(-2, -1)).clamp_min(1e-30).log()
        - paper_b.norm(dim=(-2, -1)).clamp_min(1e-30).log()
    )

    if squeeze:
        return LoRAMuonFactorUpdate(
            next_a=next_a[0],
            next_b=next_b[0],
            tangent_alignment=alignment[0],
            tangent_norm=tangent_norm[0],
            gram_condition=gram_condition[0],
            factor_log_balance=factor_log_balance[0],
        )
    return LoRAMuonFactorUpdate(
        next_a=next_a,
        next_b=next_b,
        tangent_alignment=alignment,
        tangent_norm=tangent_norm,
        gram_condition=gram_condition,
        factor_log_balance=factor_log_balance,
    )
