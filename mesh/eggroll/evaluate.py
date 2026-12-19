"""Stateless population evaluation for EGGROLL.

Applies rank-r perturbations to model parameters and evaluates fitness
*without ever corrupting the base weights*. Uses EGGROLL's factorized
forward trick:

    (W + σ·sign·A@B.T) @ x.T  =  W @ x.T  +  σ·sign·(A @ (B.T @ x.T))

The right-hand side never materializes the full perturbed weight matrix,
saving O(mn) memory per perturbation in favor of O((m+n)r) factors.

For a linear layer y = x @ W.T + bias, the factorized computation is:
    y_perturbed = y_base + σ·sign·((x @ B) @ A.T)

Each population member runs a full forward pass with hooks adding the
low-rank correction to each linear layer's output on the fly.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from mesh.eggroll.perturbation import Perturbation


def factorized_linear_correction(
    x: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    sign: float,
    sigma: float,
) -> torch.Tensor:
    """Compute the low-rank correction to a linear layer's output.

    Given base output y_base = x @ W.T, the perturbed output is:
        y_base + sigma * sign * (x @ B) @ A.T

    Args:
        x: Input activations, (..., n) where n = input features.
        A: Left factor, (m, r) where m = output features.
        B: Right factor, (n, r).
        sign: +1 or -1 (antithetic).
        sigma: Perturbation scale.

    Returns:
        Correction tensor, same shape as y_base: (..., m).
    """
    # x @ B → (..., r), then @ A.T → (..., m)
    return (sigma * sign) * ((x @ B) @ A.T)


def evaluate_member(
    model: nn.Module,
    perturbations: dict[str, Perturbation],
    sigma: float | dict[str, float],
    loss_fn: Callable[[nn.Module], torch.Tensor],
) -> torch.Tensor:
    """Evaluate a single population member by temporarily hooking the model.

    This registers forward hooks on perturbed linear layers to add the
    low-rank correction, evaluates loss, then removes all hooks.
    The base model parameters are never modified.

    Args:
        model: The base model (parameters are NOT modified).
        perturbations: Map from parameter name to its Perturbation.
        sigma: Perturbation scale — either a single float (global) or
               a dict mapping param name → per-param sigma.
        loss_fn: Callable that takes the model, runs a forward pass,
                 and returns a scalar loss tensor.

    Returns:
        Scalar loss tensor.
    """
    # Normalize sigma to per-param dict.
    if isinstance(sigma, (int, float)):
        sigma_map = {name: float(sigma) for name in perturbations}
    else:
        sigma_map = sigma
    handles = []
    hooked_params: set[str] = set()
    # Build a mapping from module to the perturbations that apply to it.
    # Parameter names are like "layers.0.weight" — we need the module "layers.0"
    # and the parameter attr "weight".
    module_perturbations: dict[nn.Module, list[tuple[str, str, Perturbation]]] = {}
    for param_name, pert in perturbations.items():
        parts = param_name.rsplit(".", 1)
        if len(parts) != 2:
            raise ValueError(
                f"Cannot hook root-level parameter '{param_name}'. "
                f"Only nested parameters (e.g., 'layer.weight') are supported."
            )
        module_path, attr = parts
        module = _get_module(model, module_path)
        if module not in module_perturbations:
            module_perturbations[module] = []
        module_perturbations[module].append((param_name, attr, pert))

    for module, perts in module_perturbations.items():
        if not isinstance(module, nn.Linear):
            unhooked = [name for name, _, _ in perts]
            raise TypeError(
                f"Perturbation hooking only supports nn.Linear modules, "
                f"but got {type(module).__name__} for params: {unhooked}"
            )
        # For nn.Linear, forward is: output = input @ weight.T + bias
        # We need to add: sigma * sign * (input @ B) @ A.T for weight perturbation
        weight_perts = [(name, p) for name, attr, p in perts if attr == "weight"]
        non_weight = [name for name, attr, _ in perts if attr != "weight"]
        if non_weight:
            raise ValueError(
                f"Only 'weight' perturbations are supported on Linear layers, "
                f"but got perturbations for: {non_weight}"
            )
        if weight_perts:
            pname, pert = weight_perts[0]
            hooked_params.add(pname)
            param_sigma = sigma_map[pname]

            def make_hook(p: Perturbation, s: float):
                def hook(mod, input, output):
                    x = input[0]
                    correction = factorized_linear_correction(
                        x,
                        p.A.to(x.device, x.dtype),
                        p.B.to(x.device, x.dtype),
                        p.sign,
                        s,
                    )
                    return output + correction

                return hook

            h = module.register_forward_hook(make_hook(pert, param_sigma))
            handles.append(h)

    try:
        with torch.inference_mode():
            loss = loss_fn(model)
    finally:
        for h in handles:
            h.remove()

    return loss


def evaluate_population(
    model: nn.Module,
    all_perturbations: list[dict[str, Perturbation]],
    sigma: float | dict[str, float],
    loss_fn: Callable[[nn.Module], torch.Tensor],
) -> torch.Tensor:
    """Evaluate all population members sequentially.

    Args:
        model: The base model (never modified).
        all_perturbations: List of perturbation dicts, one per member.
        sigma: Perturbation scale — single float or per-param dict.
        loss_fn: Loss function taking the model.

    Returns:
        Tensor of shape (population_size,) with loss per member.
    """
    losses = []
    for member_perts in all_perturbations:
        loss = evaluate_member(model, member_perts, sigma, loss_fn)
        losses.append(loss.detach())
    return torch.stack(losses)


class PersistentHookEvaluator:
    """Evaluator that registers hooks once and swaps perturbation data per member.

    Avoids the overhead of registering/removing hooks for every population member.
    Uses mutable reference swapping (not in-place mutation) for compile safety.

    Usage:
        evaluator = PersistentHookEvaluator(model, perturbations_template, sigma_map)
        losses = evaluator.evaluate_population(all_member_perts, loss_fn)
        evaluator.cleanup()
    """

    def __init__(
        self,
        model: nn.Module,
        param_names: list[str],
        sigma_map: dict[str, float],
    ):
        self.model = model
        self._sigma_map: dict[str, float] = dict(sigma_map)
        self._current_perts: dict[str, Perturbation] = {}
        self._handles: list[torch.utils.hooks.RemovableHook] = []
        self._param_names: list[str] = list(param_names)

        # Pre-resolve module lookups once.
        self._module_info: list[tuple[str, nn.Module]] = []
        for param_name in param_names:
            parts = param_name.rsplit(".", 1)
            if len(parts) != 2:
                raise ValueError(
                    f"Cannot hook root-level parameter '{param_name}'. "
                    f"Only nested parameters (e.g., 'layer.weight') are supported."
                )
            module_path, attr = parts
            if attr != "weight":
                raise ValueError(
                    f"Only 'weight' perturbations are supported, got '{attr}' for {param_name}"
                )
            module = _get_module(model, module_path)
            if not isinstance(module, nn.Linear):
                raise TypeError(
                    f"Perturbation hooking only supports nn.Linear modules, "
                    f"but got {type(module).__name__} for param: {param_name}"
                )
            self._module_info.append((param_name, module))

        # Register persistent hooks.
        for param_name, module in self._module_info:
            h = module.register_forward_hook(self._make_hook(param_name))
            self._handles.append(h)

    def update_sigma(self, sigma_map: dict[str, float]) -> None:
        """Update sigma values without rebuilding hooks.

        Hooks read from self._sigma_map each forward pass, so updating
        the dict is sufficient — no need to re-register hooks.
        """
        self._sigma_map.update(sigma_map)

    @property
    def sigma_map(self) -> dict[str, float]:
        """Current sigma map (read-only view)."""
        return dict(self._sigma_map)

    def _make_hook(self, param_name: str):
        def hook(mod, input, output):
            pert = self._current_perts.get(param_name)
            if pert is None:
                return output
            x = input[0]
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

    def evaluate_member(
        self,
        perturbations: dict[str, Perturbation],
        loss_fn: Callable[[nn.Module], torch.Tensor],
    ) -> torch.Tensor:
        """Evaluate a single member by swapping perturbation references."""
        self._current_perts = perturbations
        try:
            with torch.inference_mode():
                loss = loss_fn(self.model)
        finally:
            self._current_perts = {}
        return loss

    def evaluate_population(
        self,
        all_perturbations: list[dict[str, Perturbation]],
        loss_fn: Callable[[nn.Module], torch.Tensor],
    ) -> torch.Tensor:
        """Evaluate all population members using persistent hooks."""
        losses = []
        try:
            for member_perts in all_perturbations:
                self._current_perts = member_perts
                with torch.inference_mode():
                    loss = loss_fn(self.model)
                losses.append(loss.detach())
        finally:
            self._current_perts = {}
        return torch.stack(losses)

    def cleanup(self):
        """Remove all persistent hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_perts = {}

    def __del__(self):
        self.cleanup()


def premove_perturbations(
    all_member_perts: list[dict[str, Perturbation]],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> list[dict[str, Perturbation]]:
    """Move all perturbation factors to target device/dtype in one pass.

    Eliminates many small CPU->GPU transfers during evaluation by
    pre-moving all A/B factors as contiguous tensors on the target device.

    Args:
        all_member_perts: List of perturbation dicts per population member.
        device: Target device (e.g., cuda:0).
        dtype: Target dtype (default float32, autocast handles bf16).

    Returns:
        New list of perturbation dicts with factors on target device.
    """
    if not all_member_perts:
        return all_member_perts

    # Collect all unique (A, B) tensors by data_ptr to avoid moving duplicates.
    # Antithetic pairs share the same A/B tensor objects.
    moved_tensors: dict[int, torch.Tensor] = {}

    def move_tensor(t: torch.Tensor) -> torch.Tensor:
        ptr = t.data_ptr()
        if ptr not in moved_tensors:
            moved_tensors[ptr] = t.to(device, dtype).contiguous()
        return moved_tensors[ptr]

    result = []
    for member_perts in all_member_perts:
        new_perts = {}
        for name, pert in member_perts.items():
            new_perts[name] = Perturbation(
                A=move_tensor(pert.A),
                B=move_tensor(pert.B),
                sign=pert.sign,
            )
        result.append(new_perts)
    return result


def premove_gradient_factors(
    A_pops: dict[str, torch.Tensor],
    B_pops: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Move gradient computation factors (A_pops, B_pops) to target device.

    These are the positive-member-only factor slabs used for pseudo-gradient
    einsum computation. Moving them to GPU lets the einsum run on GPU.

    Args:
        A_pops: Dict of param_name -> (n_pairs, m, r) tensors.
        B_pops: Dict of param_name -> (n_pairs, n, r) tensors.
        device: Target device.

    Returns:
        Tuple of (A_pops_moved, B_pops_moved) with contiguous tensors on device.
    """
    A_moved = {name: t.to(device).contiguous() for name, t in A_pops.items()}
    B_moved = {name: t.to(device).contiguous() for name, t in B_pops.items()}
    return A_moved, B_moved


def _get_module(model: nn.Module, path: str) -> nn.Module:
    """Get a submodule by dot-separated path."""
    parts = path.split(".")
    mod = model
    for part in parts:
        mod = getattr(mod, part)
    return mod
