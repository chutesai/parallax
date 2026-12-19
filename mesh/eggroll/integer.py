"""Integer ES (EGG-style) for EGGROLL.

Implements the core integer ES algorithm from the EGG paper:
- Fixed-point int8 canonical weights (value = int8_val / 2^fixed_point_bits)
- Threshold-based one-bin updates (no Adam, no optimizer state)
- Int32 accumulator for fitness-weighted perturbation sums
- Int4 exploration mode (16-value search space)

The key insight: instead of searching R^n (float ES), we search Z^n_256 (int8)
or Z^n_16 (int4). Every perturbation produces a provably distinct model,
fitness rankings are sharper, and there's zero optimizer state.

Forward pass uses dequantized float weights — the model architecture is unchanged.
Only the update rule is integer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn

from mesh.eggroll.evaluate import (
    PersistentHookEvaluator,
    premove_perturbations,
)
from mesh.eggroll.perturbation import (
    ESParamSpec,
    Perturbation,
    generate_population,
)


# --- Fixed-point constants ---

FIXED_POINT_BITS_INT8 = 4
FIXED_POINT_SCALE_INT8 = 1 << FIXED_POINT_BITS_INT8  # 16

FIXED_POINT_BITS_INT4 = 2
FIXED_POINT_SCALE_INT4 = 1 << FIXED_POINT_BITS_INT4  # 4


# --- Quantization ---


def quantize_to_int8(tensor: torch.Tensor) -> torch.Tensor:
    """Float -> int8 fixed-point. Real value = int8_val / 16."""
    return (tensor * FIXED_POINT_SCALE_INT8).round().clamp(-127, 127).to(torch.int8)


def dequantize_from_int8(tensor: torch.Tensor) -> torch.Tensor:
    """Int8 fixed-point -> float32."""
    return tensor.float() / FIXED_POINT_SCALE_INT8


def quantize_to_int4(tensor: torch.Tensor, fixed_point_bits: int = 2) -> torch.Tensor:
    """Float -> int4 fixed-point (stored as int8, values in [-8, 7]).

    Real value = int4_val / 2^fixed_point_bits.
    Default: fixed_point_bits=2 -> range [-2.0, +1.75], resolution 0.25.
    """
    scale = 1 << fixed_point_bits
    return (tensor * scale).round().clamp(-8, 7).to(torch.int8)


def dequantize_from_int4(tensor: torch.Tensor, fixed_point_bits: int = 2) -> torch.Tensor:
    """Int4 fixed-point -> float32."""
    return tensor.float() / (1 << fixed_point_bits)


def quantize_commit_accumulated(
    param: torch.Tensor,
    int8_base: torch.Tensor,
    fixed_point_bits: int = FIXED_POINT_BITS_INT8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize-commit only where Adam's accumulated delta exceeds half a bin.

    Instead of snapping all weights every round (which destroys Adam's progress),
    only snap weights where the float value has drifted far enough from the int8
    lattice point to justify moving to the next lattice point.

    Args:
        param: Current float parameter (post-Adam-step).
        int8_base: Current int8 canonical weights.
        fixed_point_bits: Quantization scale.

    Returns:
        (updated_param, updated_int8_base, n_committed): Float param snapped
        where appropriate, updated int8 base, count of committed weights.
    """
    fp_scale = 1 << fixed_point_bits
    half_bin = 0.5 / fp_scale

    # Current lattice value for each weight.
    lattice = int8_base.float() / fp_scale

    # How far has Adam moved from the lattice?
    delta = param.data - lattice.to(param.device, param.dtype)

    # Only snap weights where delta exceeds half a bin.
    exceed = delta.abs() > half_bin

    if exceed.any():
        # For exceeded weights, snap to nearest lattice point.
        new_int8 = (param.data[exceed] * fp_scale).round().clamp(-127, 127).to(torch.int8)
        int8_base[exceed.cpu()] = new_int8.cpu()
        # Write back the snapped value.
        param.data[exceed] = (new_int8.float() / fp_scale).to(param.dtype).to(param.device)

    n_committed = exceed.sum().item()
    return param, int8_base, n_committed


def quantize_model_weights(
    model: nn.Module,
    param_names: set[str],
    use_int4: bool = False,
    fixed_point_bits: int | None = None,
) -> dict[str, torch.Tensor]:
    """Quantize specified params to int8/int4, return canonical copies.

    Does NOT modify model params. Returns a dict of int8 tensors.
    """
    if fixed_point_bits is None:
        fixed_point_bits = FIXED_POINT_BITS_INT4 if use_int4 else FIXED_POINT_BITS_INT8

    int_weights = {}
    for name, param in model.named_parameters():
        if name in param_names:
            if use_int4:
                int_weights[name] = quantize_to_int4(param.data, fixed_point_bits)
            else:
                int_weights[name] = quantize_to_int8(param.data)
    return int_weights


# --- Integer ES Config ---


@dataclass
class IntegerESConfig:
    """Configuration for pure integer ES (EGG-style)."""

    population_size: int = 64
    sigma_shift: int = 8  # perturbation magnitude via bit-shift
    alpha: float = 0.05  # target fraction of weights updating per round
    alpha_decay: float = 1.0  # multiplicative decay on alpha
    alpha_min: float = 0.001
    fixed_point_bits: int = 4  # int8: 4, int4: 2
    use_int4: bool = False
    autocast: bool = False  # disabled by default (bf16 can alias one-bin moves)
    fitness_mode: str = "ternary"  # "ternary" or "rank"
    batches_per_round: int = 1
    rank: int = 1  # perturbation rank
    accumulate_z: bool = True  # cumulative Z across rounds (like momentum)


# --- Threshold computation ---


def compute_threshold(
    pop_size: int,
    alpha: float,
    factor_scale: float = 40.0,
    rank: int = 1,
) -> float:
    """Z-test threshold from alpha (target update fraction).

    Higher alpha -> lower threshold -> more weights update per round.
    Lower alpha -> higher threshold -> fewer weights update.

    The threshold is in accumulator units (int32 scale). Under the null
    hypothesis (random fitness), each Z[i,j] entry has:
      stddev = sqrt(n_pairs * rank) * factor_scale^2
    because the accumulator sums n_pairs*rank products of A*B factors,
    each with E[A^2] ≈ E[B^2] ≈ factor_scale^2.
    """
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    z_crit = math.sqrt(2 * math.log(2.0 / alpha))
    n_pairs = pop_size // 2
    return z_crit * math.sqrt(n_pairs * rank) * (factor_scale**2)


# --- One-bin update ---


def apply_integer_update(
    int_weights: torch.Tensor,
    Z: torch.Tensor,
    threshold: float,
    use_int4: bool = False,
) -> torch.Tensor:
    """One-bin moves where |Z| >= threshold. Returns updated int8.

    Each weight moves by exactly +1 or -1 in integer space
    (= 1/16 in real value for int8, 1/4 for int4).
    """
    update_mask = Z.abs().float() >= threshold
    direction = Z.sign().to(torch.int16)
    updated = int_weights.to(torch.int16) + direction * update_mask.to(torch.int16)
    if use_int4:
        return updated.clamp(-8, 7).to(torch.int8)
    return updated.clamp(-127, 127).to(torch.int8)


# --- Ternary fitness ---


def ternary_fitness(losses: torch.Tensor) -> torch.Tensor:
    """Antithetic pair losses -> {-1, 0, +1} int8.

    losses[2k] = positive perturbation, losses[2k+1] = negative.
    If negative loss > positive loss (positive is better), fitness = +1.
    """
    pos = losses[0::2]
    neg = losses[1::2]
    return (neg - pos).sign().to(torch.int8)


# --- Integer accumulator ---


def compute_integer_accumulator(
    A_pop: torch.Tensor,  # (n_pairs, m, r) int8
    B_pop: torch.Tensor,  # (n_pairs, n, r) int8
    fitness: torch.Tensor,  # (n_pairs,) int8 {-1,0,+1}
) -> torch.Tensor:
    """Z[i,j] = sum_k fitness[k] * sum_r A[k,i,r] * B[k,j,r]. Returns int32.

    Overflow guard: worst case per entry = rank * n_pairs * 127^2 = rank * n_pairs * 16129.
    For rank=1, pop=256 (128 pairs): 128 * 16129 = 2,064,512. Fits int32 (max ~2.1B).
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


# --- IntegerEggrollOptimizer ---


class IntegerEggrollOptimizer:
    """Pure integer ES. No Adam, no optimizer state.

    Canonical weights are int8 fixed-point. Forward pass dequantizes to float.
    Update rule: threshold-based one-bin moves on int8 weights.

    Usage:
        config = IntegerESConfig(population_size=64, sigma_shift=8, alpha=0.05)
        specs = [ESParamSpec(name="layer.weight", shape=(512, 256), rank=1)]
        opt = IntegerEggrollOptimizer(model, specs, config, base_seed=42)

        for step in range(num_steps):
            result = opt.step(step, loss_fn)
    """

    def __init__(
        self,
        model: nn.Module,
        param_specs: Sequence[ESParamSpec],
        config: IntegerESConfig,
        base_seed: int,
    ):
        self.model = model
        self.param_specs = list(param_specs)
        self.config = config
        self.base_seed = base_seed
        self._alpha = config.alpha
        self._step_count = 0

        # Map param names to param references.
        es_param_names = {s.name for s in param_specs}
        self._param_name_to_param: dict[str, nn.Parameter] = {}
        for name, param in model.named_parameters():
            if name in es_param_names:
                self._param_name_to_param[name] = param

        # Quantize initial weights to int8 (canonical copies).
        self._int8_weights: dict[str, torch.Tensor] = {}
        for spec in param_specs:
            param = self._param_name_to_param[spec.name]
            if config.use_int4:
                self._int8_weights[spec.name] = quantize_to_int4(
                    param.data, config.fixed_point_bits
                )
            else:
                self._int8_weights[spec.name] = quantize_to_int8(param.data)

        # Write dequantized weights back to model (snap to lattice).
        self._sync_model_from_int8()

        # Cumulative Z accumulators (like momentum — accumulate signal across rounds).
        self._z_accum: dict[str, torch.Tensor] = {}
        if config.accumulate_z:
            for spec in param_specs:
                m, n = spec.shape
                self._z_accum[spec.name] = torch.zeros(m, n, dtype=torch.float32)

        # Persistent evaluator (created on first step).
        self._evaluator: PersistentHookEvaluator | None = None

    def _sync_model_from_int8(self):
        """Write dequantized int8 weights back to model float params."""
        for spec in self.param_specs:
            param = self._param_name_to_param[spec.name]
            if self.config.use_int4:
                float_val = dequantize_from_int4(
                    self._int8_weights[spec.name], self.config.fixed_point_bits
                )
            else:
                float_val = dequantize_from_int8(self._int8_weights[spec.name])
            param.data.copy_(float_val.to(param.device, param.dtype))

    def _get_evaluator(self, sigma_map: dict[str, float]) -> PersistentHookEvaluator:
        """Get or create evaluator."""
        if self._evaluator is None:
            param_names = [spec.name for spec in self.param_specs]
            self._evaluator = PersistentHookEvaluator(
                self.model,
                param_names,
                sigma_map,
            )
        else:
            self._evaluator.update_sigma(sigma_map)
        return self._evaluator

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def alpha(self) -> float:
        return self._alpha

    def step(
        self,
        step: int,
        loss_fn: Callable[[nn.Module], torch.Tensor],
    ) -> dict:
        """Execute one integer ES round.

        Returns dict with loss, update_frac, alpha, alias_count.
        """
        pop_size = self.config.population_size
        n_pairs = pop_size // 2
        fp_bits = self.config.fixed_point_bits

        # Effective sigma for float perturbation hooks.
        fp_scale = 1 << fp_bits  # 16 for int8, 4 for int4
        effective_sigma = 1.0 / (fp_scale * (1 << self.config.sigma_shift))

        # Build sigma map for evaluator.
        sigma_map = {spec.name: effective_sigma for spec in self.param_specs}

        # 1. Generate perturbations (float, for hook evaluation).
        all_member_perts: list[dict[str, Perturbation]] = [{} for _ in range(pop_size)]
        # Also collect int8 factors for accumulator.
        int8_A_pops: dict[str, torch.Tensor] = {}
        int8_B_pops: dict[str, torch.Tensor] = {}

        for pg_idx, spec in enumerate(self.param_specs):
            A_pop, B_pop, signs = generate_population(
                spec,
                self.base_seed,
                step,
                pg_idx,
                pop_size,
            )

            # Build per-member perturbation dicts for evaluation (float).
            for member_id in range(pop_size):
                all_member_perts[member_id][spec.name] = Perturbation(
                    A=A_pop[member_id],
                    B=B_pop[member_id],
                    sign=signs[member_id].item(),
                )

            # Convert float factors to int8 for accumulator (positive members only).
            # Fixed scale: factors are ~N(0, 1/sqrt(r)). For rank=1, stddev=1.
            # Use a fixed scale of 40 (covers ~3.2 sigma, stable across rounds).
            A_pos = A_pop[0::2]  # (n_pairs, m, r)
            B_pos = B_pop[0::2]  # (n_pairs, n, r)
            _FACTOR_SCALE = 40.0  # fixed, not data-dependent
            int8_A_pops[spec.name] = (A_pos * _FACTOR_SCALE).round().clamp(-127, 127).to(torch.int8)
            int8_B_pops[spec.name] = (B_pos * _FACTOR_SCALE).round().clamp(-127, 127).to(torch.int8)

        # Pre-move perturbations to device.
        model_device = next(self.model.parameters()).device
        if model_device.type != "cpu":
            all_member_perts = premove_perturbations(all_member_perts, model_device)

        # 2. Evaluate population.
        evaluator = self._get_evaluator(sigma_map)

        if self.config.autocast and model_device.type == "cuda":
            original_loss_fn = loss_fn

            def loss_fn(m):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return original_loss_fn(m)

        was_training = self.model.training
        self.model.eval()
        losses = evaluator.evaluate_population(all_member_perts, loss_fn)
        if was_training:
            self.model.train()

        # 3. Count aliases (identical loss to base — one-bin move was invisible).
        losses.mean().item()
        alias_count = 0
        for i in range(n_pairs):
            if losses[2 * i].item() == losses[2 * i + 1].item():
                alias_count += 1

        # 4. Fitness shaping.
        if self.config.fitness_mode == "ternary":
            fit = ternary_fitness(losses)
        else:
            # Rank-based: use existing rank shaping on full population,
            # then reduce to antithetic differences and sign.
            from mesh.eggroll.fitness import rank_based_shaping, antithetic_fitness

            raw_fitness = -losses
            shaped = rank_based_shaping(raw_fitness)
            anti = antithetic_fitness(shaped)
            fit = anti.sign().to(torch.int8)

        # 5. Compute int32 accumulator Z per param.
        threshold = compute_threshold(
            pop_size,
            self._alpha,
            factor_scale=_FACTOR_SCALE,
            rank=self.config.rank,
        )
        total_updated = 0
        total_weights = 0

        # Move fitness to CPU for accumulator computation (int8 factors are CPU).
        fit_cpu = fit.cpu()

        for spec in self.param_specs:
            A_int8 = int8_A_pops[spec.name]
            B_int8 = int8_B_pops[spec.name]

            Z = compute_integer_accumulator(A_int8, B_int8, fit_cpu)

            # 6. Apply threshold update.
            old_weights = self._int8_weights[spec.name]

            if self.config.accumulate_z:
                # Accumulate Z across rounds (like momentum). This lets weak
                # per-round signals build up over time, critical for high-dim params.
                self._z_accum[spec.name] += Z.float()
                Z_eff = self._z_accum[spec.name].to(old_weights.device)

                update_mask = Z_eff.abs() >= threshold
                direction = Z_eff.sign().to(torch.int16)
                updated = old_weights.to(torch.int16) + direction * update_mask.to(torch.int16)
                if self.config.use_int4:
                    self._int8_weights[spec.name] = updated.clamp(-8, 7).to(torch.int8)
                else:
                    self._int8_weights[spec.name] = updated.clamp(-127, 127).to(torch.int8)

                # Reset accumulated Z for weights that were updated.
                self._z_accum[spec.name][update_mask.cpu()] = 0.0
            else:
                Z = Z.to(old_weights.device)
                self._int8_weights[spec.name] = apply_integer_update(
                    old_weights,
                    Z,
                    threshold,
                    use_int4=self.config.use_int4,
                )

            n_updated = (self._int8_weights[spec.name] != old_weights).sum().item()
            total_updated += n_updated
            total_weights += old_weights.numel()

        # 7. Dequantize back to model.
        self._sync_model_from_int8()

        # 8. Alpha decay.
        self._alpha = max(
            self._alpha * self.config.alpha_decay,
            self.config.alpha_min,
        )

        self._step_count += 1

        update_frac = total_updated / max(total_weights, 1)
        return {
            "loss": losses.mean().item(),
            "update_frac": update_frac,
            "alpha": self._alpha,
            "alias_count": alias_count,
            "alias_rate": alias_count / max(n_pairs, 1),
            "threshold": threshold,
        }

    def state_dict(self) -> dict:
        """Checkpoint: int8 weights + step + alpha + z_accum."""
        d = {
            "format_version": 2,
            "quantization": "int4_fixed_point" if self.config.use_int4 else "int8_fixed_point",
            "fixed_point_bits": self.config.fixed_point_bits,
            "int8_weights": {k: v.clone() for k, v in self._int8_weights.items()},
            "step_count": self._step_count,
            "alpha": self._alpha,
            "base_seed": self.base_seed,
            "config": {
                "population_size": self.config.population_size,
                "sigma_shift": self.config.sigma_shift,
                "alpha": self.config.alpha,
                "alpha_decay": self.config.alpha_decay,
                "alpha_min": self.config.alpha_min,
                "fixed_point_bits": self.config.fixed_point_bits,
                "use_int4": self.config.use_int4,
                "fitness_mode": self.config.fitness_mode,
                "rank": self.config.rank,
            },
        }
        if self._z_accum:
            d["z_accum"] = {k: v.clone() for k, v in self._z_accum.items()}
        return d

    def load_state_dict(self, state: dict) -> None:
        """Restore from checkpoint."""
        import warnings

        version = state.get("format_version", 1)
        if version < 2:
            warnings.warn(
                f"Loading old checkpoint format (version {version}). "
                "Int8 weights may not be present.",
                stacklevel=2,
            )

        self._int8_weights = {k: v.clone() for k, v in state["int8_weights"].items()}
        self._step_count = state["step_count"]
        self._alpha = state["alpha"]
        self.base_seed = state["base_seed"]

        # Restore Z accumulators if present.
        if "z_accum" in state and self._z_accum:
            for k, v in state["z_accum"].items():
                if k in self._z_accum:
                    self._z_accum[k] = v.clone()

        # Sync model params from loaded int8 weights.
        self._sync_model_from_int8()

    def cleanup(self):
        """Remove persistent hooks."""
        if self._evaluator is not None:
            self._evaluator.cleanup()
            self._evaluator = None
