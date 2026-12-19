"""Sketch-based fitness evaluation for v4 production-faithful workers.

Workers receive an ExpertSketch (inputs + output gradients) and evaluate
perturbations using a first-order Taylor proxy with trust-region penalty.
NO full model access required — just a standalone ExpertMLP.

The Taylor proxy:
    proxy = (delta * output_gradients).sum() + lambda * delta.pow(2).sum()

where delta = expert_mlp(perturbed_inputs) - expert_mlp(inputs) measures
how much the expert output changed. The first term is the linear Taylor
expansion of loss change. The trust penalty keeps proposals within the
region where the linear approximation is valid.

This module integrates with the existing EGGROLL perturbation + population
infrastructure. Workers generate populations via generate_population(),
evaluate via SketchFitnessEvaluator, and compute pseudo-gradients via
compute_pseudo_gradient() — the same pipeline as full-model ES, just with
a different fitness function.
"""

from __future__ import annotations


import torch
import torch.nn as nn

from mesh.eggroll.evaluate import factorized_linear_correction
from mesh.eggroll.perturbation import ESParamSpec, Perturbation
from mesh.utils.activation_sketch import ExpertSketch


class SketchFitnessEvaluator:
    """Evaluates expert perturbations using Taylor proxy on activation sketches.

    The evaluator holds:
      - A standalone ExpertMLP (the expert being evolved)
      - An ExpertSketch (inputs + gradients from Composer)
      - Reference outputs (computed locally once at init)

    It supports the same PersistentHook pattern as the full-model evaluator:
    hooks are registered once, perturbation data is swapped per member.

    Args:
        expert: The ExpertMLP being evolved.
        sketch: The activation sketch from Composer.
        trust_lambda: Trust-region penalty coefficient. Higher = more conservative.
        autocast: Use bf16 autocast for expert forward passes.
    """

    def __init__(
        self,
        expert: nn.Module,
        sketch: ExpertSketch,
        trust_lambda: float = 0.1,
        autocast: bool = False,
    ):
        self.expert = expert
        self.sketch = sketch
        self.trust_lambda = trust_lambda
        self.autocast = autocast
        self.device = next(expert.parameters()).device

        # Dequantize sketch tensors once
        self._inputs = sketch.dequantize_inputs().to(self.device)
        self._gradients = sketch.dequantize_gradients().to(self.device)
        self._routing_weights = (
            sketch.routing_weights.float().to(self.device)
            if sketch.routing_weights is not None
            else None
        )

        # Compute reference outputs once (unperturbed expert on sketch inputs)
        with torch.inference_mode():
            if self.autocast and self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self._reference = expert(self._inputs).float()
            else:
                self._reference = expert(self._inputs).float()

        # Hook state for persistent hooks
        self._current_perts: dict[str, Perturbation] = {}
        self._sigma_map: dict[str, float] = {}
        self._handles: list[torch.utils.hooks.RemovableHook] = []
        self._hooked = False

    def refresh_reference(self) -> None:
        """Recompute cached reference output after expert weights change.

        Must be called after any Adam step that modifies the expert's weights,
        otherwise the Taylor proxy's delta = output - reference drifts and
        fitness estimates become meaningless.
        """
        with torch.inference_mode():
            if self.autocast and self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self._reference = self.expert(self._inputs).float()
            else:
                self._reference = self.expert(self._inputs).float()

    def setup_hooks(
        self,
        param_specs: list[ESParamSpec],
        sigma_map: dict[str, float],
    ) -> None:
        """Register persistent forward hooks on expert linear layers.

        Must be called before evaluate_population(). Follows the same
        pattern as PersistentHookEvaluator.

        Args:
            param_specs: ESParamSpec list for the expert's parameters.
            sigma_map: Per-param sigma values.
        """
        self.cleanup()
        self._sigma_map = dict(sigma_map)

        for spec in param_specs:
            # Expert param names are like "up_proj.weight" (relative to expert)
            parts = spec.name.rsplit(".", 1)
            if len(parts) != 2:
                raise ValueError(f"Cannot hook param '{spec.name}'")
            module_path, attr = parts
            if attr != "weight":
                raise ValueError(f"Only weight perturbations supported, got '{attr}'")

            # Navigate to the module
            module = self.expert
            for part in module_path.split("."):
                module = getattr(module, part)

            if not isinstance(module, nn.Linear):
                raise TypeError(f"Expected nn.Linear, got {type(module).__name__}")

            h = module.register_forward_hook(self._make_hook(spec.name))
            self._handles.append(h)

        self._hooked = True

    def _make_hook(self, param_name: str):
        def hook(mod, inp, output):
            pert = self._current_perts.get(param_name)
            if pert is None:
                return output
            x = inp[0]
            sigma = self._sigma_map[param_name]
            correction = factorized_linear_correction(
                x,
                pert.A.to(x.device, x.dtype),
                pert.B.to(x.device, x.dtype),
                pert.sign,
                sigma,
            )
            return output + correction

        return hook

    def update_sigma(self, sigma_map: dict[str, float]) -> None:
        """Update sigma values without rebuilding hooks."""
        self._sigma_map.update(sigma_map)

    def proxy_loss(self, perturbed_output: torch.Tensor) -> torch.Tensor:
        """Compute Taylor proxy loss for a single perturbed expert output.

        The sketch gradients are d(loss)/d(layer_output), NOT d(loss)/d(expert_output).
        For a routed expert, the true first-order loss change is:
            sum(routing_weight * delta_expert * d(loss)/d(layer_output))

        So routing weights are REQUIRED for mathematical correctness. Without them,
        we'd be treating all tokens equally regardless of routing weight.

        Both terms are normalized by n_tokens for scale stability across sketch sizes.

        Args:
            perturbed_output: (n_tokens, d_model) expert output under perturbation.

        Returns:
            Scalar proxy loss (lower = better expert change).
        """
        delta = perturbed_output - self._reference
        n_tokens = delta.shape[0]

        if self._routing_weights is not None:
            # Correct first-order Taylor with routing weights
            weights = self._routing_weights.unsqueeze(-1)  # (n_tokens, 1)
            taylor_term = (delta * self._gradients * weights).sum() / n_tokens
            trust_penalty = self.trust_lambda * (delta.pow(2) * weights).sum() / n_tokens
        else:
            # Fallback: unweighted (mathematically approximate)
            taylor_term = (delta * self._gradients).sum() / n_tokens
            trust_penalty = self.trust_lambda * delta.pow(2).sum() / n_tokens

        return taylor_term + trust_penalty

    def evaluate_member(
        self,
        perturbations: dict[str, Perturbation],
    ) -> torch.Tensor:
        """Evaluate a single population member using the Taylor proxy.

        Args:
            perturbations: Map from param name to Perturbation.

        Returns:
            Scalar proxy loss tensor.
        """
        if not self._hooked:
            raise RuntimeError("Call setup_hooks() before evaluate_member()")

        self._current_perts = perturbations
        try:
            with torch.inference_mode():
                if self.autocast and self.device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = self.expert(self._inputs).float()
                else:
                    output = self.expert(self._inputs)
            return self.proxy_loss(output)
        finally:
            self._current_perts = {}

    def evaluate_population(
        self,
        all_perturbations: list[dict[str, Perturbation]],
    ) -> torch.Tensor:
        """Evaluate all population members using persistent hooks.

        Args:
            all_perturbations: List of perturbation dicts, one per member.

        Returns:
            Tensor of shape (population_size,) with proxy loss per member.
        """
        if not self._hooked:
            raise RuntimeError("Call setup_hooks() before evaluate_population()")

        losses = []
        try:
            for member_perts in all_perturbations:
                self._current_perts = member_perts
                with torch.inference_mode():
                    if self.autocast and self.device.type == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            output = self.expert(self._inputs).float()
                    else:
                        output = self.expert(self._inputs)
                losses.append(self.proxy_loss(output).detach())
        finally:
            self._current_perts = {}
        return torch.stack(losses)

    def cleanup(self):
        """Remove all persistent hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_perts = {}
        self._hooked = False

    def __del__(self):
        self.cleanup()


def build_expert_param_specs(
    expert: nn.Module,
    rank: int = 1,
    prefix: str = "",
) -> list[ESParamSpec]:
    """Build ESParamSpec list for a standalone ExpertMLP.

    Unlike get_expert_param_specs in the workflow (which uses full model paths),
    this builds specs relative to the expert module itself.

    Args:
        expert: The ExpertMLP module.
        rank: Perturbation rank.
        prefix: Optional prefix for param names (default: no prefix).

    Returns:
        List of ESParamSpec for the expert's weight matrices.
    """
    specs = []
    for name, param in expert.named_parameters():
        if param.dim() == 2:
            full_name = f"{prefix}{name}" if prefix else name
            specs.append(ESParamSpec(name=full_name, shape=param.shape, rank=rank))
    return specs
