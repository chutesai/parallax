"""EGGROLL ES Optimizer.

Wraps the full EGGROLL loop: generate perturbations → evaluate population →
normalize fitness → compute pseudo-gradients → step optimizer.

Supports:
- Threshold-based updates (skip small perturbations, an EGGROLL feature).
- Learning rate and sigma scheduling.
- Full state checkpointing (model weights + Adam moments + step count + sigma).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn

from mesh.eggroll.evaluate import (
    PersistentHookEvaluator,
    premove_perturbations,
    premove_gradient_factors,
)
from mesh.eggroll.fitness import (
    antithetic_fitness,
    rank_based_shaping,
    z_score_normalize,
)
from mesh.eggroll.perturbation import (
    ESParamSpec,
    Perturbation,
    generate_population,
)
from mesh.eggroll.update import compute_pseudo_gradient


@dataclass
class ESConfig:
    """Configuration for the ES optimizer."""

    population_size: int = 64
    sigma: float = 0.005
    sigma_decay: float = 1.0  # multiplicative decay per step
    sigma_min: float = 0.001
    learning_rate: float = 0.001
    lr_decay: float = 1.0
    lr_min: float = 1e-5
    use_rank_shaping: bool = True
    threshold: float = 0.0  # skip updates with |grad| < threshold
    relative_sigma: bool = False  # if True, sigma is relative to param RMS
    autocast: bool = False  # bf16 autocast for forward pass evaluation
    quantize_commit: bool = False  # snap weights to int8 lattice after each Adam step


class EggrollOptimizer:
    """Full EGGROLL optimization loop.

    Usage:
        config = ESConfig(population_size=64, sigma=0.02)
        specs = [ESParamSpec(name="layer.weight", shape=(512, 256), rank=4)]
        opt = EggrollOptimizer(model, specs, config, base_seed=42)

        for step in range(num_steps):
            loss = opt.step(step, loss_fn)
    """

    def __init__(
        self,
        model: nn.Module,
        param_specs: Sequence[ESParamSpec],
        config: ESConfig,
        base_seed: int,
    ):
        self.model = model
        self.param_specs = list(param_specs)
        self.config = config
        self.base_seed = base_seed

        self._sigma = config.sigma
        self._lr = config.learning_rate

        # Gradient guide for guided ES (Tier 3b).
        # Maps param_name -> (u, v) where u (m,r), v (n,r) are top-r SVD
        # directions of the local gradient. When set, perturbation factors
        # are biased toward these directions.
        self._gradient_guide: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        self._guide_alpha: float = 0.3

        # Use Adam as the inner optimizer on pseudo-gradients.
        # Only optimize the parameters that are in the ES map.
        es_param_names = {s.name for s in param_specs}
        es_params = []
        self._param_name_to_param: dict[str, nn.Parameter] = {}
        for name, param in model.named_parameters():
            if name in es_param_names:
                es_params.append(param)
                self._param_name_to_param[name] = param

        # If relative_sigma, compute per-param sigma_scale from RMS of weights.
        if config.relative_sigma:
            updated_specs = []
            for spec in self.param_specs:
                param = self._param_name_to_param[spec.name]
                rms = param.data.float().pow(2).mean().sqrt().item()
                rms = max(rms, 1e-8)  # floor to avoid zero sigma
                updated_specs.append(
                    ESParamSpec(
                        name=spec.name,
                        shape=spec.shape,
                        rank=spec.rank,
                        sigma_scale=rms,
                    )
                )
            self.param_specs = updated_specs

        self.inner_optimizer = torch.optim.Adam(es_params, lr=self._lr)
        self._step_count = 0
        self._evaluator: PersistentHookEvaluator | None = None
        self._evaluator_sigma_map: dict[str, float] = {}

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def lr(self) -> float:
        return self._lr

    def set_gradient_guide(
        self,
        grads: dict[str, torch.Tensor],
        alpha: float = 0.3,
    ) -> None:
        """Set gradient-based guide directions for biased perturbations.

        Computes the top-r SVD of each parameter's gradient and stores the
        left/right singular vectors. Subsequent calls to step() will mix
        these directions into the random perturbation factors:

            a = sqrt(1 - alpha^2) * a_rand + alpha * u
            b = sqrt(1 - alpha^2) * b_rand + alpha * v

        This biases the search toward the gradient direction while preserving
        exploration via the random component. The gradient itself is never
        communicated — only the resulting fitness scalars leave the worker.

        Args:
            grads: Maps param name -> gradient tensor (same shape as param).
            alpha: Mixing coefficient. 0 = pure random (no guidance),
                   1 = pure gradient direction (no exploration).
        """
        self._guide_alpha = alpha
        self._gradient_guide = {}
        for spec in self.param_specs:
            if spec.name not in grads:
                continue
            g = grads[spec.name].float()
            if g.ndim != 2:
                continue
            r = spec.rank
            # Top-r SVD of gradient → best rank-r approximation direction.
            U, S, Vh = torch.linalg.svd(g, full_matrices=False)
            u = U[:, :r]  # (m, r)
            v = Vh[:r].T  # (n, r)
            self._gradient_guide[spec.name] = (u.cpu(), v.cpu())

    def clear_gradient_guide(self) -> None:
        """Remove gradient guide, reverting to pure random perturbations."""
        self._gradient_guide = None

    def _get_evaluator(self, sigma_map: dict[str, float]) -> PersistentHookEvaluator:
        """Get or create a PersistentHookEvaluator, updating sigma if needed."""
        if self._evaluator is None:
            param_names = [spec.name for spec in self.param_specs]
            self._evaluator = PersistentHookEvaluator(
                self.model,
                param_names,
                sigma_map,
            )
        elif self._evaluator_sigma_map != sigma_map:
            # Sigma changed (e.g., decay) — update in-place, no hook rebuild.
            self._evaluator.update_sigma(sigma_map)
        self._evaluator_sigma_map = dict(sigma_map)
        return self._evaluator

    def step(
        self,
        step: int,
        loss_fn: Callable[[nn.Module], torch.Tensor],
        router_bias_input_ids: torch.Tensor | None = None,
    ) -> float:
        """Execute one full ES step.

        1. Generate population of perturbations.
        2. Evaluate all members (persistent hooks, pre-moved factors, optional autocast).
        3. Normalize fitness.
        4. Compute pseudo-gradients.
        5. Step the inner optimizer.
        5b. Optionally adjust router biases (requires router_bias_input_ids).
        6. Decay sigma and lr.

        Args:
            step: Current step number (used for seed derivation).
            loss_fn: Callable taking the model, returning scalar loss.
            router_bias_input_ids: Optional batch for router bias adjustment.
                When provided, runs a load-tracking forward pass and adjusts biases.

        Returns:
            Mean loss across population.
        """
        pop_size = self.config.population_size

        # 1. Generate perturbations for all params and all members.
        A_pops: dict[str, torch.Tensor] = {}
        B_pops: dict[str, torch.Tensor] = {}
        all_member_perts: list[dict[str, Perturbation]] = [{} for _ in range(pop_size)]

        for pg_idx, spec in enumerate(self.param_specs):
            A_pop, B_pop, signs = generate_population(
                spec,
                self.base_seed,
                step,
                pg_idx,
                pop_size,
            )

            # Gradient-guided ES: mix SVD direction into random factors.
            # Δ = σ * (sqrt(1-α²) * a_rand @ b_rand.T + α * u @ v.T)
            # This biases perturbations toward the gradient direction while
            # preserving exploration. The gradient never leaves the worker.
            if self._gradient_guide is not None and spec.name in self._gradient_guide:
                alpha = self._guide_alpha
                scale = (1.0 - alpha * alpha) ** 0.5
                u, v = self._gradient_guide[spec.name]
                u, v = u.to(A_pop.dtype), v.to(B_pop.dtype)
                # Mix into every member's factors (antithetic signs preserved).
                A_pop = scale * A_pop + alpha * u.unsqueeze(0)
                B_pop = scale * B_pop + alpha * v.unsqueeze(0)

            # Store only positive-member factors for gradient computation.
            A_pops[spec.name] = A_pop[0::2]  # (n_pairs, m, r)
            B_pops[spec.name] = B_pop[0::2]  # (n_pairs, n, r)

            # Build per-member perturbation dicts for evaluation.
            for member_id in range(pop_size):
                all_member_perts[member_id][spec.name] = Perturbation(
                    A=A_pop[member_id],
                    B=B_pop[member_id],
                    sign=signs[member_id].item(),
                )

        # Build per-param sigma dict (sigma_rel * sigma_scale per param).
        sigma_map: dict[str, float] = {}
        for spec in self.param_specs:
            sigma_map[spec.name] = self._sigma * spec.sigma_scale

        # Pre-move perturbation factors to model device (eliminates many small transfers).
        model_device = next(self.model.parameters()).device
        if model_device.type != "cpu":
            all_member_perts = premove_perturbations(all_member_perts, model_device)
            A_pops, B_pops = premove_gradient_factors(A_pops, B_pops, model_device)

        # 2. Evaluate population using persistent hooks.
        evaluator = self._get_evaluator(sigma_map)

        # Wrap loss_fn with autocast if enabled.
        if self.config.autocast and model_device.type == "cuda":
            original_loss_fn = loss_fn

            def loss_fn(m):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return original_loss_fn(m)

        # Set model to eval mode during ES evaluation (prevents router buffer mutations).
        was_training = self.model.training
        self.model.eval()
        losses = evaluator.evaluate_population(all_member_perts, loss_fn)
        if was_training:
            self.model.train()

        # 3. Normalize fitness.
        # Note: lower loss = better, so we negate for fitness (higher = better).
        raw_fitness = -losses
        if self.config.use_rank_shaping:
            fitness = rank_based_shaping(raw_fitness)
        else:
            fitness = z_score_normalize(raw_fitness)

        # 4. Antithetic differences and pseudo-gradients.
        anti_fitness = antithetic_fitness(fitness)

        self.inner_optimizer.zero_grad()
        for pg_idx, spec in enumerate(self.param_specs):
            grad = compute_pseudo_gradient(
                A_pops[spec.name],
                B_pops[spec.name],
                anti_fitness,
                sigma_map[spec.name],
            )
            # Threshold: skip tiny updates.
            if self.config.threshold > 0:
                mask = grad.abs() < self.config.threshold
                grad = grad.masked_fill(mask, 0.0)

            param = self._param_name_to_param[spec.name]
            # ES pseudo-gradient points in the direction of improvement.
            # Adam minimizes, so we negate (Adam will subtract the gradient,
            # which moves params in the direction of improvement).
            param.grad = (-grad).to(param.device, param.dtype)

        # 5. Step inner optimizer.
        self.inner_optimizer.step()

        # 5a. Quantize-commit: snap weights to int8 lattice where accumulated
        # Adam delta exceeds half a bin. Preserves Adam's fine-grained progress
        # while keeping weights close to the int8 lattice.
        if self.config.quantize_commit:
            from mesh.eggroll.integer import (
                quantize_commit_accumulated,
                quantize_to_int8,
            )

            total_committed = 0
            for spec in self.param_specs:
                param = self._param_name_to_param[spec.name]
                name = spec.name
                if not hasattr(self, "_int8_base"):
                    self._int8_base = {}
                if name not in self._int8_base:
                    self._int8_base[name] = quantize_to_int8(param.data).cpu()
                param, self._int8_base[name], n = quantize_commit_accumulated(
                    param,
                    self._int8_base[name],
                )
                total_committed += n
            self._last_commit_count = total_committed

        self._step_count += 1

        # 5b. Router bias adjustment (if model supports it and batch provided).
        if router_bias_input_ids is not None and hasattr(self.model, "forward_with_load_tracking"):
            with torch.no_grad():
                was_training_bias = self.model.training
                self.model.eval()
                self.model.forward_with_load_tracking(router_bias_input_ids)
                if was_training_bias:
                    self.model.train()
                self.model.adjust_router_biases(lr=0.01)

        # 6. Decay schedules.
        self._sigma = max(
            self._sigma * self.config.sigma_decay,
            self.config.sigma_min,
        )
        self._lr = max(
            self._lr * self.config.lr_decay,
            self.config.lr_min,
        )
        # Update optimizer LR.
        for pg in self.inner_optimizer.param_groups:
            pg["lr"] = self._lr

        return losses.mean().item()

    @property
    def step_count(self) -> int:
        """Number of ES steps completed. Use this to resume at the correct step.

        When resuming from a checkpoint, pass ``opt.step_count`` as the
        starting step to ensure the RNG trajectory continues correctly::

            state = torch.load("checkpoint.pt")
            opt.load_state_dict(state)
            for step in range(opt.step_count, total_steps):
                opt.step(step, loss_fn)
        """
        return self._step_count

    def state_dict(self) -> dict:
        """Full checkpoint: model + optimizer + ES state.

        The ``step_count`` field records how many ES steps have been completed.
        When resuming, use it as the starting step number to avoid repeating
        the same RNG trajectory (seed derivation depends on the step argument).
        """
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.inner_optimizer.state_dict(),
            "step_count": self._step_count,
            "sigma": self._sigma,
            "lr": self._lr,
            "config": {
                "population_size": self.config.population_size,
                "sigma": self.config.sigma,
                "sigma_decay": self.config.sigma_decay,
                "sigma_min": self.config.sigma_min,
                "learning_rate": self.config.learning_rate,
                "lr_decay": self.config.lr_decay,
                "lr_min": self.config.lr_min,
                "use_rank_shaping": self.config.use_rank_shaping,
                "threshold": self.config.threshold,
                "relative_sigma": self.config.relative_sigma,
                "autocast": self.config.autocast,
                "quantize_commit": self.config.quantize_commit,
            },
            "base_seed": self.base_seed,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore from checkpoint.

        Warns if the saved config differs from the current optimizer's config,
        since this can silently change algorithm behavior.
        """
        import warnings

        # Validate config compatibility.
        saved_config = state.get("config", {})
        current_config = {
            "population_size": self.config.population_size,
            "sigma": self.config.sigma,
            "sigma_decay": self.config.sigma_decay,
            "sigma_min": self.config.sigma_min,
            "learning_rate": self.config.learning_rate,
            "lr_decay": self.config.lr_decay,
            "lr_min": self.config.lr_min,
            "use_rank_shaping": self.config.use_rank_shaping,
            "threshold": self.config.threshold,
            "relative_sigma": self.config.relative_sigma,
            "autocast": self.config.autocast,
            "quantize_commit": self.config.quantize_commit,
        }
        mismatches = {
            k: (saved_config.get(k), current_config[k])
            for k in current_config
            if k in saved_config and saved_config[k] != current_config[k]
        }
        if mismatches:
            warnings.warn(
                f"ESConfig mismatch between checkpoint and current optimizer: "
                f"{mismatches}. The current config will be used for future steps, "
                f"but saved optimizer state (Adam moments) was tuned for the old config.",
                stacklevel=2,
            )

        # Load model weights with strict=False for cross-architecture compat.
        missing, unexpected = self.model.load_state_dict(
            state["model_state_dict"],
            strict=False,
        )
        if missing:
            warnings.warn(
                f"Missing keys when loading checkpoint (new optional modules): {missing}",
                stacklevel=2,
            )
        if unexpected:
            warnings.warn(
                f"Unexpected keys in checkpoint (removed modules): {unexpected}",
                stacklevel=2,
            )

        # Load optimizer state — catch mismatch from architecture changes.
        try:
            self.inner_optimizer.load_state_dict(state["optimizer_state_dict"])
        except (RuntimeError, ValueError) as e:
            warnings.warn(
                f"Could not restore Adam state (architecture changed?): {e}. "
                f"Reinitializing optimizer with fresh state.",
                stacklevel=2,
            )
            # Recreate with same params but fresh moments.
            es_param_names = {s.name for s in self.param_specs}
            es_params = [p for n, p in self.model.named_parameters() if n in es_param_names]
            self.inner_optimizer = torch.optim.Adam(es_params, lr=self._lr)

        self._step_count = state["step_count"]
        self._sigma = state["sigma"]
        self._lr = state["lr"]
        self.base_seed = state["base_seed"]
        for pg in self.inner_optimizer.param_groups:
            pg["lr"] = self._lr

        # Invalidate evaluator so hooks are re-created with fresh sigma.
        if self._evaluator is not None:
            self._evaluator.cleanup()
            self._evaluator = None
            self._evaluator_sigma_map = {}

        # Recompute sigma_scale from loaded model weights (not stale init weights).
        if self.config.relative_sigma:
            updated_specs = []
            for spec in self.param_specs:
                param = self._param_name_to_param[spec.name]
                rms = param.data.float().pow(2).mean().sqrt().item()
                rms = max(rms, 1e-8)
                updated_specs.append(
                    ESParamSpec(
                        name=spec.name,
                        shape=spec.shape,
                        rank=spec.rank,
                        sigma_scale=rms,
                    )
                )
            self.param_specs = updated_specs
