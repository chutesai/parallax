"""Core math and state guards for the evolved Parallax MoE design.

The helpers in this module are deliberately independent of the optimized MoE
dispatch implementation.  That keeps the estimator identities testable on CPU
and lets CUDA/Triton dispatch paths share one definition of the training
semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Final, Mapping

import torch


INPUT_VJP_MODES: Final[tuple[str, ...]] = (
    "detached",
    "scaled_owned",
    "shrinkage_owned",
    "mixed_vjp",
    "full_control_variate",
)


@dataclass(frozen=True)
class OwnerRoutingGeometry:
    """Per-token ownership count and normalized selected gate mass."""

    selected_count: torch.Tensor
    selected_count_share: torch.Tensor
    gate_mass: torch.Tensor


def owner_routing_geometry(
    selected_expert_ids: torch.Tensor,
    selected_weights: torch.Tensor,
    owned_expert_mask: torch.Tensor,
) -> OwnerRoutingGeometry:
    """Return unambiguous ownership geometry for one routed token batch.

    ``selected_weights`` may include the router's output scaling factor. Gate
    mass is normalized per token here, so the target remains ``1/G`` even when
    the model scales the final MoE mixture.
    """

    if selected_expert_ids.ndim != 2:
        raise ValueError("selected_expert_ids must have shape (tokens, top_k)")
    if selected_weights.shape != selected_expert_ids.shape:
        raise ValueError("selected_weights must match selected_expert_ids")
    if owned_expert_mask.ndim != 1 or owned_expert_mask.dtype != torch.bool:
        raise ValueError("owned_expert_mask must be a one-dimensional bool tensor")
    if selected_expert_ids.numel() == 0:
        empty = selected_weights.new_empty((selected_expert_ids.shape[0],)).float()
        return OwnerRoutingGeometry(
            selected_count=selected_expert_ids.new_zeros(
                (selected_expert_ids.shape[0],), dtype=torch.int64
            ),
            selected_count_share=empty,
            gate_mass=empty,
        )
    minimum = int(selected_expert_ids.min())
    maximum = int(selected_expert_ids.max())
    if minimum < 0 or maximum >= owned_expert_mask.numel():
        raise ValueError("selected expert id is outside owned_expert_mask")

    owned = owned_expert_mask.to(device=selected_expert_ids.device).index_select(
        0, selected_expert_ids.reshape(-1).long()
    ).reshape_as(selected_expert_ids)
    selected_count = owned.sum(dim=-1, dtype=torch.int64)
    normalized_weights = selected_weights.detach().float()
    normalized_weights = normalized_weights / normalized_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    return OwnerRoutingGeometry(
        selected_count=selected_count,
        selected_count_share=selected_count.float()
        / max(1, int(selected_expert_ids.shape[-1])),
        gate_mass=(normalized_weights * owned.float()).sum(dim=-1),
    )


def summarize_owner_routing_geometry(
    geometry: OwnerRoutingGeometry,
    *,
    logical_composers: int,
) -> dict[str, torch.Tensor]:
    """Summarize ownership geometry without retaining token-level samples."""

    if logical_composers <= 0:
        raise ValueError("logical_composers must be positive")
    count = geometry.selected_count.float()
    count_share = geometry.selected_count_share.float()
    gate_mass = geometry.gate_mass.float()
    if count.numel() == 0:
        raise ValueError("cannot summarize an empty token batch")
    quantiles = torch.quantile(
        gate_mass,
        gate_mass.new_tensor((0.01, 0.05, 0.50, 0.95)),
    )
    target = 1.0 / float(logical_composers)
    return {
        "owner_selected_count_mean": count.mean(),
        "owner_selected_count_p0": (count == 0).float().mean(),
        "owner_selected_count_lt2": (count < 2).float().mean(),
        "owner_selected_count_lt3": (count < 3).float().mean(),
        "owner_selected_count_share_mean": count_share.mean(),
        "owner_gate_mass_mean": gate_mass.mean(),
        "owner_gate_mass_q01": quantiles[0],
        "owner_gate_mass_q05": quantiles[1],
        "owner_gate_mass_q50": quantiles[2],
        "owner_gate_mass_q95": quantiles[3],
        "owner_gate_mass_below_0p25_target": (
            gate_mass < 0.25 * target
        ).float().mean(),
        "owner_gate_mass_below_0p50_target": (
            gate_mass < 0.50 * target
        ).float().mean(),
        "owner_gate_mass_below_0p75_target": (
            gate_mass < 0.75 * target
        ).float().mean(),
    }


class _PublishedSurrogateRouterCredit(torch.autograd.Function):
    """Zero-valued forward that supplies the selected router utilities.

    ``weights`` remains connected to the router logits.  Published surrogate
    outputs and owner residuals are values only: this node must never leak main
    loss gradients into surrogate or real-expert parameters.
    """

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        published_outputs: torch.Tensor,
        owner_residuals: torch.Tensor,
        owner_mask: torch.Tensor,
        rho_s: float,
        inverse_owner_scale: float,
    ) -> torch.Tensor:
        if published_outputs.ndim != 3:
            raise ValueError("published_outputs must have shape (tokens, top_k, dim)")
        if owner_residuals.shape != published_outputs.shape:
            raise ValueError("owner_residuals must match published_outputs")
        if owner_mask.shape != weights.shape:
            raise ValueError("owner_mask must match weights")
        if published_outputs.shape[:2] != weights.shape:
            raise ValueError("published_outputs leading dimensions must match weights")
        ctx.rho_s = float(rho_s)
        ctx.inverse_owner_scale = float(inverse_owner_scale)
        ctx.save_for_backward(
            published_outputs.detach(),
            owner_residuals.detach(),
            owner_mask.detach(),
        )
        return published_outputs.new_zeros(
            published_outputs.shape[0], published_outputs.shape[-1]
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        published, residuals, owner_mask = ctx.saved_tensors
        correction_scale = ctx.rho_s * ctx.inverse_owner_scale
        credit_output = published + residuals * owner_mask.unsqueeze(-1) * correction_scale
        grad_weights = (grad_output.unsqueeze(1) * credit_output).sum(dim=-1)
        return grad_weights, None, None, None, None, None


def published_surrogate_router_credit(
    weights: torch.Tensor,
    published_outputs: torch.Tensor,
    owner_residuals: torch.Tensor,
    owner_mask: torch.Tensor,
    *,
    rho_s: float,
    inverse_owner_scale: float,
) -> torch.Tensor:
    """Return a numerically-zero output carrying the router score estimator.

    At equal ownership probability ``1/G``:

    * ``rho_s=0`` gives uniform published-surrogate credit;
    * ``rho_s=1/G`` exactly recovers mixed real-owner/surrogate-remote credit;
    * ``rho_s=1`` applies the full inverse-owner residual correction.

    The complete selected-set Jacobian is supplied by autograd through the
    selected sigmoid normalization that produced ``weights``.
    """

    return _PublishedSurrogateRouterCredit.apply(
        weights,
        published_outputs,
        owner_residuals,
        owner_mask,
        float(rho_s),
        float(inverse_owner_scale),
    )


class _OwnerResidualRouterCorrection(torch.autograd.Function):
    """Sparse correction from the mixed router estimator to arbitrary rho_s."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        owner_residuals: torch.Tensor,
        owner_positions: torch.Tensor,
        rho_s: float,
        inverse_owner_scale: float,
    ) -> torch.Tensor:
        if weights.ndim != 2:
            raise ValueError("weights must have shape (tokens, top_k)")
        if owner_residuals.ndim != 2:
            raise ValueError("owner_residuals must have shape (owned_assignments, dim)")
        if owner_positions.ndim != 1 or owner_positions.numel() != owner_residuals.shape[0]:
            raise ValueError("owner_positions must identify every owner residual")
        ctx.top_k = int(weights.shape[1])
        ctx.correction_scale = float(rho_s) * float(inverse_owner_scale) - 1.0
        ctx.save_for_backward(owner_residuals.detach(), owner_positions.detach())
        return owner_residuals.new_zeros(weights.shape[0], owner_residuals.shape[-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        residuals, owner_positions = ctx.saved_tensors
        grad_weights = grad_output.new_zeros(
            grad_output.shape[0] * ctx.top_k,
        )
        if owner_positions.numel() and ctx.correction_scale != 0.0:
            token_positions = torch.div(
                owner_positions,
                ctx.top_k,
                rounding_mode="floor",
            )
            utilities = (
                grad_output.index_select(0, token_positions) * residuals
            ).sum(dim=-1)
            grad_weights.index_copy_(
                0,
                owner_positions,
                utilities * ctx.correction_scale,
            )
        return grad_weights.view(grad_output.shape[0], ctx.top_k), None, None, None, None


def owner_residual_router_correction(
    weights: torch.Tensor,
    owner_residuals: torch.Tensor,
    owner_positions: torch.Tensor,
    *,
    rho_s: float,
    inverse_owner_scale: float,
) -> torch.Tensor:
    """Zero-valued sparse correction on top of the mixed router gradient.

    The ordinary mixed forward already supplies ``published + owner_residual``
    on owned assignments and ``published`` elsewhere.  The target estimator is
    ``published + rho_s * inverse_owner_scale * owner_residual``.  Their
    difference is owner-sparse, avoiding retention of ``O(tokens * top_k * d)``
    published outputs solely for router backward.
    """

    return _OwnerResidualRouterCorrection.apply(
        weights,
        owner_residuals,
        owner_positions,
        float(rho_s),
        float(inverse_owner_scale),
    )


def input_vjp_coefficients(
    owner_mask: torch.Tensor,
    *,
    mode: str,
    rho_x: float,
    inverse_owner_scale: float,
    owned_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-assignment real and surrogate input-VJP coefficients."""

    if mode not in INPUT_VJP_MODES:
        raise ValueError(f"unsupported expert input VJP mode: {mode!r}")
    owner = owner_mask.to(dtype=torch.float32)
    remote = 1.0 - owner
    if mode == "detached":
        real = owner
        surrogate = torch.zeros_like(owner)
    elif mode == "scaled_owned":
        # Horvitz-Thompson owned-only VJP. This operating mode is defined by
        # the ownership inclusion probability and is independent of the
        # control-variate interpolation used by ``full_control_variate``.
        real = owner * float(inverse_owner_scale)
        surrogate = torch.zeros_like(owner)
    elif mode == "shrinkage_owned":
        if owned_scale is None or not math.isfinite(float(owned_scale)):
            raise ValueError("shrinkage_owned requires a finite owned_scale")
        if not 1.0 <= float(owned_scale) <= float(inverse_owner_scale):
            raise ValueError("owned_scale must be in [1, inverse_owner_scale]")
        real = owner * float(owned_scale)
        surrogate = torch.zeros_like(owner)
    elif mode == "mixed_vjp":
        real = owner
        surrogate = remote
    else:
        residual_scale = float(rho_x) * float(inverse_owner_scale)
        real = owner * residual_scale
        surrogate = torch.ones_like(owner) - owner * residual_scale
    return real.to(dtype=owner_mask.dtype if owner_mask.is_floating_point() else torch.float32), (
        surrogate.to(
            dtype=owner_mask.dtype if owner_mask.is_floating_point() else torch.float32
        )
    )


def owned_input_vjp_scale(
    *,
    mode: str,
    rho_x: float,
    inverse_owner_scale: float,
    owned_scale: float | None = None,
) -> float:
    """Return the assignment-independent exact-owner input-gradient scale.

    Keeping this as host-side configuration avoids extracting the same scalar
    from a CUDA coefficient tensor in every MoE layer and microbatch.
    """

    if mode not in INPUT_VJP_MODES:
        raise ValueError(f"unsupported expert input VJP mode: {mode!r}")
    if mode in {"detached", "mixed_vjp"}:
        return 1.0
    if mode == "scaled_owned":
        return float(inverse_owner_scale)
    if mode == "shrinkage_owned":
        if owned_scale is None or not math.isfinite(float(owned_scale)):
            raise ValueError("shrinkage_owned requires a finite owned_scale")
        if not 1.0 <= float(owned_scale) <= float(inverse_owner_scale):
            raise ValueError("owned_scale must be in [1, inverse_owner_scale]")
        return float(owned_scale)
    return float(rho_x) * float(inverse_owner_scale)


def selected_sigmoid_jacobian_transpose(
    selected_logits: torch.Tensor,
    utility: torch.Tensor,
    *,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Explicit selected-sigmoid Jacobian transpose used by identity tests."""

    affinity = torch.sigmoid(selected_logits)
    denom = affinity.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    weights = affinity / denom
    mean_utility = (weights * utility).sum(dim=-1, keepdim=True)
    return (
        float(scaling_factor)
        * affinity
        * (1.0 - affinity)
        / denom
        * (utility - mean_utility)
    )


def selected_sigmoid_single_slot_jacobian_norm_sq(
    selected_logits: torch.Tensor,
    selected_slot: torch.Tensor,
    utility: torch.Tensor,
    *,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Return ``|J.T u|^2`` when ``u`` is nonzero at one selected slot.

    Surrogate health evaluates one expert assignment at a time, so its router
    utility vector has exactly one nonzero entry. Expanding that scalar to a
    full top-k vector and materializing the full Jacobian result needlessly
    doubles the largest temporary in the fitter. This is the same selected-
    sigmoid Jacobian norm in closed form.
    """

    if selected_logits.ndim < 1:
        raise ValueError("selected logits must have at least one dimension")
    if selected_slot.shape != selected_logits.shape[:-1]:
        raise ValueError("selected slot must match selected-logit batch dimensions")
    if utility.shape != selected_slot.shape:
        raise ValueError("utility must match selected slot")
    slot = selected_slot.long().unsqueeze(-1)
    affinity = torch.sigmoid(selected_logits)
    denominator = affinity.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    selected_weight = affinity.gather(-1, slot).squeeze(-1) / denominator.squeeze(-1)
    derivative = affinity * (1.0 - affinity) / denominator
    derivative_sq_sum = derivative.square().sum(dim=-1)
    selected_derivative_sq = derivative.gather(-1, slot).squeeze(-1).square()
    norm_sq = (
        selected_weight.square() * derivative_sq_sum
        + selected_derivative_sq * (1.0 - 2.0 * selected_weight)
    )
    return (
        float(scaling_factor) ** 2
        * utility.to(dtype=norm_sq.dtype).square()
        * norm_sq.clamp_min(0.0)
    )


def surrogate_health_components(
    real_output: torch.Tensor,
    surrogate_output: torch.Tensor,
    route_weight: torch.Tensor,
    downstream_covector: torch.Tensor,
    *,
    selected_logits: torch.Tensor | None = None,
    selected_slot: torch.Tensor | None = None,
    router_scaling_factor: float = 1.0,
    forward_weight: float = 1.0,
    utility_weight: float = 0.25,
    coherent_bias_weight: float = 0.25,
    tail_weight: float = 0.25,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Return the raw, pre-control-variate surrogate-health components.

    Every value has one entry per sample. The coherent-bias term is a batch
    statistic repeated over samples so downstream block/FDR logic can consume
    one aligned vector without losing the component-level telemetry.
    """

    if real_output.shape != surrogate_output.shape:
        raise ValueError("real and surrogate outputs must have identical shapes")
    if downstream_covector.shape != real_output.shape:
        raise ValueError("downstream covector must match expert outputs")
    n_samples = int(real_output.shape[0])
    route_weight = route_weight.reshape(n_samples).float()
    real = real_output.float()
    residual = real - surrogate_output.float()
    covector = downstream_covector.float()

    forward = route_weight.square() * residual.square().sum(dim=-1)
    forward = forward / real.square().sum(dim=-1).clamp_min(float(eps))

    utility_residual = (covector * residual).sum(dim=-1)
    if selected_logits is not None or selected_slot is not None:
        if selected_logits is None or selected_slot is None:
            raise ValueError("selected logits and slots must be supplied together")
        if selected_logits.shape[0] != n_samples:
            raise ValueError("selected logits must have one row per sample")
        route = selected_sigmoid_single_slot_jacobian_norm_sq(
            selected_logits.float(),
            selected_slot.reshape(-1),
            utility_residual,
            scaling_factor=router_scaling_factor,
        )
        reference_utility = (covector * real).sum(dim=-1).square()
        route = route / reference_utility.clamp_min(float(eps))
    else:
        route = route_weight.square() * utility_residual.square()
        reference_utility = (route_weight * (covector * real).sum(dim=-1)).square()
        route = route / reference_utility.clamp_min(float(eps))

    weighted_residual = route_weight.unsqueeze(1) * residual
    coherent = weighted_residual.mean(dim=0).square().sum()
    coherent = coherent / (
        (route_weight.unsqueeze(1) * real).square().mean(dim=0).sum().clamp_min(float(eps))
    )

    difficulty = covector.square().sum(dim=-1).sqrt()
    difficulty_scale = difficulty.median().clamp_min(float(eps))
    tail_multiplier = 1.0 + float(tail_weight) * (
        difficulty / difficulty_scale
    ).clamp(min=0.0, max=4.0)
    coherent_vector = coherent.expand_as(forward)
    total = tail_multiplier * (
        float(forward_weight) * forward
        + float(utility_weight) * route
        + float(coherent_bias_weight) * coherent_vector
    )
    return {
        "forward": forward,
        "router_utility": route,
        "coherent_bias": coherent_vector,
        "tail_multiplier": tail_multiplier,
        "total": total,
    }


def batched_surrogate_health_components(
    real_output: torch.Tensor,
    surrogate_output: torch.Tensor,
    route_weight: torch.Tensor,
    downstream_covector: torch.Tensor,
    *,
    selected_logits: torch.Tensor | None = None,
    selected_slot: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    router_scaling_factor: float = 1.0,
    forward_weight: float = 1.0,
    utility_weight: float = 0.25,
    coherent_bias_weight: float = 0.25,
    tail_weight: float = 0.25,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Vectorized surrogate health for independent expert sample batches.

    Inputs use ``(experts, samples, dim)`` geometry. ``valid_mask`` excludes
    right-padding independently for every expert, so each row is exactly the
    same statistic as :func:`surrogate_health_components` on its valid slice.
    """

    if real_output.ndim != 3:
        raise ValueError("batched expert outputs must have shape (experts, samples, dim)")
    if real_output.shape != surrogate_output.shape:
        raise ValueError("real and surrogate outputs must have identical shapes")
    if downstream_covector.shape != real_output.shape:
        raise ValueError("downstream covector must match expert outputs")
    if route_weight.shape != real_output.shape[:2]:
        raise ValueError("route weight must have shape (experts, samples)")
    expert_count, sample_count, _ = real_output.shape
    if valid_mask is None:
        valid = torch.ones(
            expert_count,
            sample_count,
            dtype=torch.bool,
            device=real_output.device,
        )
    else:
        if valid_mask.shape != real_output.shape[:2]:
            raise ValueError("valid mask must have shape (experts, samples)")
        valid = valid_mask.to(device=real_output.device, dtype=torch.bool)
    valid_float = valid.float()
    valid_count = valid_float.sum(dim=1).clamp_min(1.0)

    weight = route_weight.float()
    real = real_output.float()
    residual = real - surrogate_output.float()
    covector = downstream_covector.float()

    forward = weight.square() * residual.square().sum(dim=-1)
    forward = forward / real.square().sum(dim=-1).clamp_min(float(eps))

    utility_residual = (covector * residual).sum(dim=-1)
    if selected_logits is not None or selected_slot is not None:
        if selected_logits is None or selected_slot is None:
            raise ValueError("selected logits and slots must be supplied together")
        if selected_logits.shape[:2] != real_output.shape[:2]:
            raise ValueError("selected logits must have one row per expert sample")
        if selected_slot.shape != real_output.shape[:2]:
            raise ValueError("selected slot must have shape (experts, samples)")
        route = selected_sigmoid_single_slot_jacobian_norm_sq(
            selected_logits.float(),
            selected_slot,
            utility_residual,
            scaling_factor=router_scaling_factor,
        )
        reference_utility = (covector * real).sum(dim=-1).square()
        route = route / reference_utility.clamp_min(float(eps))
    else:
        route = weight.square() * utility_residual.square()
        reference_utility = (weight * (covector * real).sum(dim=-1)).square()
        route = route / reference_utility.clamp_min(float(eps))

    weighted_residual = weight.unsqueeze(-1) * residual
    coherent_numerator = (
        (weighted_residual * valid_float.unsqueeze(-1)).sum(dim=1)
        / valid_count.unsqueeze(-1)
    ).square().sum(dim=-1)
    coherent_denominator = (
        ((weight.unsqueeze(-1) * real).square() * valid_float.unsqueeze(-1)).sum(dim=1)
        / valid_count.unsqueeze(-1)
    ).sum(dim=-1).clamp_min(float(eps))
    coherent = coherent_numerator / coherent_denominator

    difficulty = covector.square().sum(dim=-1).sqrt()
    # torch.median uses the lower middle value. Sorting masked rows and indexing
    # by each valid count reproduces that behavior without an expert-side loop.
    sorted_difficulty = difficulty.masked_fill(~valid, float("inf")).sort(dim=1).values
    median_index = ((valid_count.long() - 1) // 2).unsqueeze(1)
    difficulty_scale = sorted_difficulty.gather(1, median_index).squeeze(1)
    difficulty_scale = difficulty_scale.clamp_min(float(eps))
    tail_multiplier = 1.0 + float(tail_weight) * (
        difficulty / difficulty_scale.unsqueeze(1)
    ).clamp(min=0.0, max=4.0)
    coherent_vector = coherent.unsqueeze(1).expand_as(forward)
    total = tail_multiplier * (
        float(forward_weight) * forward
        + float(utility_weight) * route
        + float(coherent_bias_weight) * coherent_vector
    )
    zeros = torch.zeros((), dtype=total.dtype, device=total.device)
    return {
        "forward": torch.where(valid, forward, zeros),
        "router_utility": torch.where(valid, route, zeros),
        "coherent_bias": torch.where(valid, coherent_vector, zeros),
        "tail_multiplier": torch.where(valid, tail_multiplier, zeros),
        "total": torch.where(valid, total, zeros),
    }


@torch.no_grad()
def fit_batched_affine_calibration(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    prior_gain: torch.Tensor | None = None,
    prior_offset: torch.Tensor | None = None,
    ridge_ratio: float = 1e-3,
    gain_limit: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-expert, per-channel affine calibration in one WLS pass."""

    if prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError("prediction and target must share shape (experts, tokens, d)")
    experts, tokens, channels = prediction.shape
    if weights is None:
        sample_weights = torch.ones(
            experts,
            tokens,
            dtype=torch.float32,
            device=prediction.device,
        )
    else:
        if weights.shape != prediction.shape[:2]:
            raise ValueError("affine weights must have shape (experts, tokens)")
        sample_weights = weights.detach().float().clamp_min(0.0)
    if valid_mask is not None:
        if valid_mask.shape != prediction.shape[:2]:
            raise ValueError("affine valid_mask must have shape (experts, tokens)")
        sample_weights = sample_weights * valid_mask.to(
            device=prediction.device,
            dtype=torch.float32,
        )
    finite = torch.isfinite(prediction).all(dim=-1) & torch.isfinite(target).all(
        dim=-1
    )
    sample_weights = sample_weights * finite.float()
    denominator = sample_weights.sum(dim=1, keepdim=True)
    normalized = sample_weights / denominator.clamp_min(1e-12)
    prediction_f32 = prediction.detach().float()
    target_f32 = target.detach().float()
    prediction_mean = (normalized.unsqueeze(-1) * prediction_f32).sum(dim=1)
    target_mean = (normalized.unsqueeze(-1) * target_f32).sum(dim=1)
    centered_prediction = prediction_f32 - prediction_mean.unsqueeze(1)
    centered_target = target_f32 - target_mean.unsqueeze(1)
    variance = (
        normalized.unsqueeze(-1) * centered_prediction.square()
    ).sum(dim=1)
    covariance = (
        normalized.unsqueeze(-1) * centered_prediction * centered_target
    ).sum(dim=1)
    target_variance = (
        normalized.unsqueeze(-1) * centered_target.square()
    ).sum(dim=1)
    if prior_gain is None:
        gain_prior = torch.ones(
            experts,
            channels,
            dtype=torch.float32,
            device=prediction.device,
        )
    else:
        if prior_gain.shape != (experts, channels):
            raise ValueError("prior_gain must have shape (experts, d)")
        gain_prior = prior_gain.detach().float()
    ridge = float(ridge_ratio) * (variance + target_variance).clamp_min(1e-8)
    gain = (covariance + ridge * gain_prior) / (variance + ridge).clamp_min(
        1e-12
    )
    gain.clamp_(min=-float(gain_limit), max=float(gain_limit))
    offset = target_mean - gain * prediction_mean
    has_samples = denominator.squeeze(1) > 0
    if prior_offset is None:
        offset_prior = torch.zeros_like(offset)
    else:
        if prior_offset.shape != (experts, channels):
            raise ValueError("prior_offset must have shape (experts, d)")
        offset_prior = prior_offset.detach().float()
    gain = torch.where(has_samples.unsqueeze(1), gain, gain_prior)
    offset = torch.where(has_samples.unsqueeze(1), offset, offset_prior)
    return gain.to(dtype=prediction.dtype), offset.to(dtype=prediction.dtype)


def surrogate_health_error(
    real_output: torch.Tensor,
    surrogate_output: torch.Tensor,
    route_weight: torch.Tensor,
    downstream_covector: torch.Tensor,
    *,
    selected_logits: torch.Tensor | None = None,
    selected_slot: torch.Tensor | None = None,
    router_scaling_factor: float = 1.0,
    forward_weight: float = 1.0,
    utility_weight: float = 0.25,
    coherent_bias_weight: float = 0.25,
    tail_weight: float = 0.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-sample raw surrogate harm used for fit and acceptance."""

    return surrogate_health_components(
        real_output,
        surrogate_output,
        route_weight,
        downstream_covector,
        selected_logits=selected_logits,
        selected_slot=selected_slot,
        router_scaling_factor=router_scaling_factor,
        forward_weight=forward_weight,
        utility_weight=utility_weight,
        coherent_bias_weight=coherent_bias_weight,
        tail_weight=tail_weight,
        eps=eps,
    )["total"]


def block_effective_sample_size(values: torch.Tensor, max_lag: int = 8) -> float:
    """Estimate time-series effective sample size from positive autocorrelation."""

    x = values.detach().float().reshape(-1)
    n = int(x.numel())
    if n <= 1:
        return float(n)
    centered = x - x.mean()
    variance = centered.square().mean()
    if not torch.isfinite(variance) or float(variance) <= 1e-20:
        return float(n)
    rho_sum = 0.0
    for lag in range(1, min(int(max_lag), n - 1) + 1):
        rho = float((centered[:-lag] * centered[lag:]).mean() / variance)
        if not math.isfinite(rho) or rho <= 0.0:
            break
        rho_sum += rho
    return max(1.0, min(float(n), float(n) / (1.0 + 2.0 * rho_sum)))


@dataclass(frozen=True)
class PublicationDecision:
    accepted: bool
    mean_improvement: float
    lower_confidence_bound: float
    effective_samples: float
    bytes_estimate: int
    benefit_per_byte: float
    reason: str
    p_value: float = 1.0
    forced: bool = False
    max_age_service: bool = False
    published_mean_error: float = float("nan")
    candidate_mean_error: float = float("nan")


def evaluate_publication_candidate(
    published_error: torch.Tensor,
    candidate_error: torch.Tensor,
    *,
    bytes_estimate: int,
    min_effective_samples: int = 32,
    z_value: float = 1.96,
    min_lcb: float = 0.0,
    min_raw_health: float = 0.0,
    min_benefit_per_byte: float = 0.0,
    max_lag: int = 8,
    block_size: int = 16,
    force_initial: bool = False,
    max_age_service: bool = False,
    max_age_min_finite_samples: int | None = None,
    max_age_error_ceiling: float = 0.0,
    max_age_relative_regression: float = 0.0,
) -> PublicationDecision:
    """Held-out, block-aware surrogate publication decision.

    Samples are expected in temporal order.  We first average contiguous
    blocks, then estimate autocorrelation between those block means.  This
    avoids treating many adjacent tokens from the same calibration microbatch
    as independent evidence while retaining an effective-sample count in token
    units for the configured publication threshold.
    """

    if published_error.shape != candidate_error.shape:
        raise ValueError("published and candidate errors must have identical shapes")
    if not math.isfinite(float(max_age_error_ceiling)) or max_age_error_ceiling < 0.0:
        raise ValueError("max_age_error_ceiling must be finite and nonnegative")
    if (
        not math.isfinite(float(max_age_relative_regression))
        or max_age_relative_regression < 0.0
    ):
        raise ValueError("max_age_relative_regression must be finite and nonnegative")
    deadline_min_samples = (
        int(min_effective_samples)
        if max_age_min_finite_samples is None
        else int(max_age_min_finite_samples)
    )
    if deadline_min_samples < 1:
        raise ValueError("max_age_min_finite_samples must be positive")
    published = published_error.detach().float().reshape(-1)
    candidate = candidate_error.detach().float().reshape(-1)
    valid = torch.isfinite(published) & torch.isfinite(candidate)
    finite = (published - candidate)[valid]
    published_mean = float(published[valid].mean()) if valid.any() else float("nan")
    candidate_mean = float(candidate[valid].mean()) if valid.any() else float("nan")
    if finite.numel() == 0:
        return PublicationDecision(
            False,
            0.0,
            0.0,
            0.0,
            bytes_estimate,
            0.0,
            "no_finite_samples",
            max_age_service=bool(max_age_service),
            published_mean_error=published_mean,
            candidate_mean_error=candidate_mean,
        )
    if int(block_size) <= 0:
        raise ValueError("block_size must be positive")
    blocks = [
        chunk.mean()
        for chunk in finite.split(int(block_size))
        if chunk.numel() > 0
    ]
    block_values = torch.stack(blocks)
    n_eff_blocks = block_effective_sample_size(block_values, max_lag=max_lag)
    # Publication evidence is counted in independent blocks, not tokens. A
    # threshold of 32 therefore requires roughly 32 independent time blocks,
    # rather than two 16-token blocks being inflated back to 32 observations.
    n_eff = n_eff_blocks
    mean = float(finite.mean())
    if block_values.numel() > 1:
        standard_error = float(block_values.std(unbiased=True)) / math.sqrt(
            max(n_eff_blocks, 1.0)
        )
    else:
        standard_error = float("inf")
    raw_lcb = mean - float(z_value) * standard_error
    # One temporal block has no estimable standard error. Ordinary admission
    # still rejects it through effective-sample/LCB gates, while max-age
    # service may accept based on its separate finite-sample non-regression
    # contract. Keep authenticated decision metadata finite in either case.
    lcb = raw_lcb if math.isfinite(raw_lcb) else 0.0
    if math.isfinite(standard_error) and standard_error > 0.0:
        z_score = mean / standard_error
        p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    elif mean > 0.0 and standard_error == 0.0:
        p_value = 0.0
    else:
        p_value = 1.0
    benefit_per_byte = lcb / max(1, int(bytes_estimate))
    finite_samples = int(valid.sum())
    if force_initial:
        reason = "forced_initial_publication"
        accepted = math.isfinite(mean)
    elif max_age_service and finite_samples < deadline_min_samples:
        accepted, reason = False, "max_age_insufficient_finite_samples"
    elif max_age_service and candidate_mean > published_mean:
        if (
            float(max_age_error_ceiling) > 0.0
            and candidate_mean <= float(max_age_error_ceiling)
        ):
            accepted, reason = True, "accepted_max_age_health_ceiling"
        elif (
            float(max_age_relative_regression) > 0.0
            and candidate_mean
            <= published_mean * (1.0 + float(max_age_relative_regression))
        ):
            accepted, reason = True, "accepted_max_age_relative_health"
        else:
            accepted, reason = False, "max_age_candidate_regression"
    elif max_age_service:
        # At the service deadline, freshness is preferable to waiting forever
        # for a statistically significant improvement over an already-strong
        # surrogate. The candidate still must be non-regressing on a minimum
        # held-out population; ordinary publications retain the stricter LCB
        # and FDR gates below.
        accepted, reason = True, "accepted_max_age_nonregression"
    elif published_mean < float(min_raw_health):
        accepted, reason = False, "raw_health_below_threshold"
    elif n_eff < float(min_effective_samples):
        accepted, reason = False, "insufficient_effective_samples"
    elif lcb <= float(min_lcb):
        accepted, reason = False, "lcb_below_threshold"
    elif benefit_per_byte <= float(min_benefit_per_byte):
        accepted, reason = False, "benefit_per_byte_below_price"
    else:
        accepted = True
        reason = "accepted_max_age_service" if max_age_service else "accepted"
    return PublicationDecision(
        accepted,
        mean,
        lcb,
        n_eff,
        int(bytes_estimate),
        benefit_per_byte,
        reason,
        p_value,
        bool(force_initial or (max_age_service and accepted)),
        bool(max_age_service),
        published_mean,
        candidate_mean,
    )


def benjamini_hochberg_mask(p_values: torch.Tensor, fdr: float) -> torch.Tensor:
    """Return the Benjamini-Hochberg acceptance mask for one publication wave."""

    p = p_values.detach().float().reshape(-1)
    if p.numel() == 0:
        return torch.zeros_like(p_values, dtype=torch.bool)
    if not 0.0 < float(fdr) <= 1.0:
        raise ValueError("fdr must be in (0, 1]")
    safe = torch.where(torch.isfinite(p), p, torch.ones_like(p))
    sorted_p, order = safe.sort()
    thresholds = torch.arange(1, p.numel() + 1, device=p.device, dtype=p.dtype)
    thresholds.mul_(float(fdr) / float(p.numel()))
    passed = sorted_p <= thresholds
    accepted = torch.zeros_like(p, dtype=torch.bool)
    if passed.any():
        last = int(passed.nonzero(as_tuple=True)[0][-1])
        accepted[order[: last + 1]] = True
    return accepted.reshape_as(p_values)


def sequential_fdr_budget(fdr: float, wave_index: int) -> float:
    """Return a summable per-wave FDR budget for repeated publication tests.

    The ``6 / (pi^2 * t^2)`` schedule sums to one, so applying BH within each
    wave at this level bounds the total nominal budget across an unbounded run.
    This is intentionally conservative until an online-FDR controller is
    validated against the actual correlated expert stream.
    """

    if not 0.0 < float(fdr) <= 1.0:
        raise ValueError("fdr must be in (0, 1]")
    if int(wave_index) < 0:
        raise ValueError("wave_index must be nonnegative")
    wave = int(wave_index) + 1
    return float(fdr) * 6.0 / (math.pi**2 * float(wave * wave))


def estimate_svd_delta_payload_bytes(
    named_shapes: Mapping[str, tuple[int, ...] | list[int] | torch.Size],
    *,
    svd_rank: int,
) -> int:
    """Return the exact byte count of the ``SVD1`` delta wire format.

    Two-dimensional tensors whose smaller dimension exceeds ``svd_rank`` use
    BF16 U/V factors and FP32 singular values. Other tensors use the full BF16
    fallback. Counting names and framing matters for a hard publication budget;
    using dense tensor bytes would reject the very updates compression makes
    affordable.
    """

    rank = int(svd_rank)
    if rank <= 0:
        raise ValueError("svd_rank must be positive")
    total = 8  # magic + tensor count
    for name, raw_shape in named_shapes.items():
        encoded_name = str(name).encode("utf-8")
        if not encoded_name or len(encoded_name) > 4096:
            raise ValueError("tensor names must contain 1..4096 UTF-8 bytes")
        shape = tuple(int(dimension) for dimension in raw_shape)
        if not shape or any(dimension <= 0 for dimension in shape):
            raise ValueError(f"invalid tensor shape for {name!r}: {shape}")
        total += 4 + len(encoded_name) + 1
        if len(shape) == 2 and min(shape) > rank:
            rows, columns = shape
            k = min(rank, rows, columns)
            total += 12 + rows * k * 2 + k * 4 + k * columns * 2
        else:
            numel = math.prod(shape)
            total += 4 + 4 * len(shape) + 4 + numel * 2
    return total


def canonicalize_relu2_factors(
    down: torch.Tensor,
    up: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove positive column-scale gauge from a ReLU-squared factorization."""

    if down.ndim != 2 or up.ndim != 2 or down.shape[1] != up.shape[0]:
        raise ValueError("expected down=(d,r), up=(r,d)")
    scale = down.float().norm(dim=0).clamp_min(float(eps))
    canonical_down = down / scale.to(dtype=down.dtype).unsqueeze(0)
    canonical_up = up * scale.square().to(dtype=up.dtype).unsqueeze(1)
    return canonical_down, canonical_up


def _maximum_weight_assignment(similarity: torch.Tensor) -> list[int]:
    """Return the deterministic maximum-weight square assignment by row."""

    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("similarity must be square")
    if not torch.isfinite(similarity).all():
        raise ValueError("similarity must be finite")

    # Publication is infrequent and ranks are small. Running the Hungarian
    # bookkeeping on CPU avoids device-dependent tie behavior and keeps the
    # result identical across composers.
    cost = -similarity.detach().double().cpu()
    rank = int(cost.shape[0])
    row_potential = [0.0] * (rank + 1)
    col_potential = [0.0] * (rank + 1)
    matched_row = [0] * (rank + 1)
    predecessor = [0] * (rank + 1)

    for row in range(1, rank + 1):
        matched_row[0] = row
        current_col = 0
        min_cost = [float("inf")] * (rank + 1)
        used = [False] * (rank + 1)
        while True:
            used[current_col] = True
            current_row = matched_row[current_col]
            delta = float("inf")
            next_col = 0
            for col in range(1, rank + 1):
                if used[col]:
                    continue
                reduced = (
                    float(cost[current_row - 1, col - 1])
                    - row_potential[current_row]
                    - col_potential[col]
                )
                if reduced < min_cost[col]:
                    min_cost[col] = reduced
                    predecessor[col] = current_col
                if min_cost[col] < delta:
                    delta = min_cost[col]
                    next_col = col
            for col in range(rank + 1):
                if used[col]:
                    row_potential[matched_row[col]] += delta
                    col_potential[col] -= delta
                else:
                    min_cost[col] -= delta
            current_col = next_col
            if matched_row[current_col] == 0:
                break

        while True:
            previous_col = predecessor[current_col]
            matched_row[current_col] = matched_row[previous_col]
            current_col = previous_col
            if current_col == 0:
                break

    assignment = [-1] * rank
    for col in range(1, rank + 1):
        assignment[matched_row[col] - 1] = col - 1
    return assignment


def align_relu2_factors(
    candidate_down: torch.Tensor,
    candidate_up: torch.Tensor,
    reference_down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Globally align hidden-unit permutation, then canonicalize scale.

    ReLU is not sign invariant, so similarity is not absolutized and no sign
    flips are introduced.
    """

    cand_down, cand_up = canonicalize_relu2_factors(candidate_down, candidate_up)
    ref_down, _ = canonicalize_relu2_factors(
        reference_down,
        torch.ones(
            reference_down.shape[1],
            1,
            device=reference_down.device,
            dtype=reference_down.dtype,
        ),
    )
    similarity = ref_down.float().T @ cand_down.float()
    permutation = _maximum_weight_assignment(similarity)
    perm = torch.tensor(permutation, device=candidate_down.device, dtype=torch.long)
    return cand_down.index_select(1, perm), cand_up.index_select(0, perm)


@dataclass(frozen=True)
class SurrogateManifest:
    expert_id: int
    version: int
    base_checksum: str
    rho_s: float
    rho_x: float
    inverse_owner_scale: float


@dataclass(frozen=True)
class SemanticStepContext:
    """Immutable metadata linking one router and owned-expert update."""

    tx_id: str
    manifest_epoch: int
    manifest_digest: str
    credit_manifest_digest: str
    router_version: int
    latent_version: int
    ownership_epoch: int
    token_count: int
    router_contribution_digest: str
    expert_event_digest: str

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            {
                "credit_manifest_digest": self.credit_manifest_digest,
                "expert_event_digest": self.expert_event_digest,
                "latent_version": int(self.latent_version),
                "manifest_digest": self.manifest_digest,
                "manifest_epoch": int(self.manifest_epoch),
                "ownership_epoch": int(self.ownership_epoch),
                "router_contribution_digest": self.router_contribution_digest,
                "router_version": int(self.router_version),
                "token_count": int(self.token_count),
                "tx_id": self.tx_id,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    @property
    def digest(self) -> str:
        return hashlib.blake2b(self.canonical_bytes(), digest_size=16).hexdigest()


def semantic_transaction_id(
    *,
    run_id: str,
    composer_id: int,
    step: int,
    recovery_generation: int = 0,
    router_version: int = 0,
    latent_version: int = 0,
    ownership_epoch: int = 0,
    session_id: str | None = None,
) -> str:
    """Return a restart-stable transaction ID for one recovery generation.

    ``session_id`` remains an accepted compatibility argument but is
    deliberately excluded: a syncer restart must not assign a second identity
    to the same logical step. A coordinated rollback increments
    ``recovery_generation`` and therefore fences the abandoned suffix.
    """

    del session_id
    payload = (
        f"{run_id}\0{int(recovery_generation)}\0{int(composer_id)}\0{int(step)}"
        f"\0{int(router_version)}\0{int(latent_version)}\0{int(ownership_epoch)}"
    ).encode()
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def credit_manifest_id(
    layer_versions: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    rho_s: list[float] | tuple[float, ...],
    rho_x: list[float] | tuple[float, ...],
    inverse_owner_scale: list[float] | tuple[float, ...],
    router_version: int = 0,
    latent_version: int = 0,
) -> str:
    """Hash the semantic state that defines one router-credit transaction."""

    n_layers = len(layer_versions)
    if not (
        len(rho_s) == n_layers
        and len(rho_x) == n_layers
        and len(inverse_owner_scale) == n_layers
    ):
        raise ValueError("credit manifest metadata must match the layer count")
    digest = hashlib.sha256()
    digest.update(struct.pack("<qqI", int(router_version), int(latent_version), n_layers))
    for layer_index, versions in enumerate(layer_versions):
        canonical = versions.detach().to(dtype=torch.int64, device="cpu").contiguous()
        digest.update(struct.pack("<I", layer_index))
        digest.update(struct.pack("<I", canonical.numel()))
        digest.update(canonical.numpy().tobytes())
        digest.update(
            struct.pack(
                "<ddd",
                float(rho_s[layer_index]),
                float(rho_x[layer_index]),
                float(inverse_owner_scale[layer_index]),
            )
        )
    return digest.hexdigest()


def tensor_checksum(*tensors: torch.Tensor) -> str:
    """Stable checksum for infrequent surrogate publication transactions."""

    digest = hashlib.blake2b(digest_size=16)
    for tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        # NumPy cannot materialize torch.bfloat16 directly. Hash the exact
        # storage bytes through a uint8 view so every PyTorch dtype, including
        # BF16 transport tensors, follows the same deterministic path.
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def install_indexed_rows_(
    destination: torch.Tensor,
    expert_ids: list[int] | torch.Tensor,
    source: torch.Tensor,
) -> None:
    """Install transported rows without advanced-indexing copy semantics."""

    index = torch.as_tensor(expert_ids, device=destination.device, dtype=torch.long)
    expected = (int(index.numel()), *destination.shape[1:])
    if tuple(source.shape) != expected:
        raise ValueError(f"surrogate row shape mismatch: expected {expected}, got {source.shape}")
    destination.index_copy_(
        0,
        index,
        source.to(device=destination.device, dtype=destination.dtype),
    )


def validate_manifest_transition(
    current: SurrogateManifest,
    incoming: SurrogateManifest,
    *,
    expected_rho_s: float,
    expected_rho_x: float,
    expected_inverse_owner_scale: float,
) -> None:
    """Reject stale or estimator-incompatible surrogate transactions."""

    if incoming.expert_id != current.expert_id:
        raise ValueError("surrogate transaction expert mismatch")
    if incoming.version != current.version + 1:
        raise ValueError("surrogate transaction version is not consecutive")
    if incoming.base_checksum != current.base_checksum:
        raise ValueError("surrogate transaction base checksum mismatch")
    expected = (expected_rho_s, expected_rho_x, expected_inverse_owner_scale)
    actual = (incoming.rho_s, incoming.rho_x, incoming.inverse_owner_scale)
    if any(not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12) for a, b in zip(actual, expected)):
        raise ValueError("surrogate transaction estimator manifest mismatch")
