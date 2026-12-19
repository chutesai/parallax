"""Scaled Muon/NorMuon with explicit attention-head and expert ownership.

The implementation follows the Moonlight/Kimi scaling convention: momentum is
orthogonalized with the quintic Newton--Schulz iteration and the resulting
matrix is multiplied by ``0.2 * sqrt(max(rows, cols))``.  Q/K/V projection
weights can be split into independent head (or head-group) optimization units.
Each routed-expert matrix is always an independent unit; expert matrices are
never concatenated before orthogonalization.

NorMuon optionally applies the paper's neuron-wise second-moment normalization
after orthogonalization, then restores each unit's pre-normalization Frobenius
norm. Muon and NorMuon are paired with AdamW for parameters where matrix
orthogonalization is not appropriate (embeddings, output heads, routers,
sparse-attention indexers, surrogates, vectors, and scalars). The optional int8
momentum format uses independent blockwise symmetric scales for every unit.
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class MuonUnitSpec:
    """One independently orthogonalized row range of a matrix parameter."""

    row_start: int
    row_end: int
    kind: str
    label: str

    @property
    def rows(self) -> int:
        return self.row_end - self.row_start


@dataclass(frozen=True)
class MuonParameterSpec:
    """Muon partition for one complete model parameter."""

    name: str
    parameter: nn.Parameter
    units: tuple[MuonUnitSpec, ...]
    category: str


@dataclass(frozen=True)
class MuonParameterPlan:
    """Deterministic partition of model parameters between Muon and AdamW."""

    specs: tuple[MuonParameterSpec, ...]
    scope: str
    head_group_size: int
    excluded: tuple[tuple[str, str], ...]

    @property
    def parameter_ids(self) -> frozenset[int]:
        return frozenset(id(spec.parameter) for spec in self.specs)

    def summary(self) -> dict[str, int | str]:
        categories: dict[str, int] = {}
        units = 0
        parameters = 0
        elements = 0
        for spec in self.specs:
            categories[spec.category] = categories.get(spec.category, 0) + 1
            units += len(spec.units)
            parameters += spec.parameter.numel()
            elements += sum(unit.rows * spec.parameter.shape[1] for unit in spec.units)
        result: dict[str, int | str] = {
            "scope": self.scope,
            "head_group_size": self.head_group_size,
            "muon_tensors": len(self.specs),
            "muon_units": units,
            "muon_parameters": parameters,
            "muon_unit_elements": elements,
            "adamw_tensors": len(self.excluded),
        }
        for category, count in sorted(categories.items()):
            result[f"muon_{category}_tensors"] = count
        return result


_HEAD_PROJECTION_NAMES = frozenset(
    {"q_proj", "k_proj", "v_proj", "q_up_proj", "k_up_proj", "v_up_proj"}
)


def _parameter_owner_modules(model: nn.Module) -> dict[int, tuple[str, nn.Module]]:
    owners: dict[int, tuple[str, nn.Module]] = {}
    for module_name, module in model.named_modules():
        for _local_name, parameter in module.named_parameters(recurse=False):
            owners.setdefault(id(parameter), (module_name, module))
    return owners


def _is_attention_module(
    module: nn.Module,
    *,
    attention_modules: Sequence[str] = ("mesh.model.attention",),
) -> bool:
    return module.__class__.__module__ in attention_modules and all(
        hasattr(module, attr) for attr in ("n_q_heads", "n_kv_heads", "head_dim")
    )


def _explicit_adamw_reason(
    name: str,
    parameter: nn.Parameter,
    owner_module: nn.Module | None,
) -> str | None:
    if parameter.ndim != 2 or min(parameter.shape) < 2:
        return "not_a_matrix"
    if isinstance(owner_module, nn.Embedding) or name == "embed.weight":
        return "embedding"
    if name == "lm_head.weight" or ".lm_head." in f".{name}.":
        return "output_head"
    padded = f".{name}."
    if ".router." in padded:
        return "router"
    if any(
        fragment in padded
        for fragment in (
            ".index_q_",
            ".index_k_",
            ".index_weights_",
            ".index_gate_",
            ".index_kv_",
        )
    ):
        return "attention_indexer"
    if "surrogate" in name.lower() or "calibration" in name.lower():
        return "surrogate_or_calibration"
    return None


def _attention_projection_units(
    model: nn.Module,
    *,
    head_group_size: int,
    attention_modules: Sequence[str] = ("mesh.model.attention",),
) -> tuple[dict[int, tuple[MuonUnitSpec, ...]], frozenset[int]]:
    head_units: dict[int, tuple[MuonUnitSpec, ...]] = {}
    attention_matrix_ids: set[int] = set()
    parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    for module_name, module in model.named_modules():
        if not _is_attention_module(module, attention_modules=attention_modules):
            continue
        for projection_name in _HEAD_PROJECTION_NAMES:
            projection = getattr(module, projection_name, None)
            if not isinstance(projection, nn.Linear):
                continue
            parameter = projection.weight
            name = parameter_names.get(id(parameter), f"{module_name}.{projection_name}.weight")
            n_heads = int(
                module.n_q_heads if projection_name.startswith("q") else module.n_kv_heads
            )
            head_dim = int(module.head_dim)
            if parameter.shape[0] != n_heads * head_dim:
                raise ValueError(
                    f"cannot head-split {name}: rows={parameter.shape[0]} but "
                    f"n_heads*head_dim={n_heads}*{head_dim}"
                )
            if n_heads % head_group_size != 0:
                raise ValueError(
                    f"head group size {head_group_size} does not divide {n_heads} for {name}"
                )
            units = []
            for first_head in range(0, n_heads, head_group_size):
                row_start = first_head * head_dim
                row_end = (first_head + head_group_size) * head_dim
                units.append(
                    MuonUnitSpec(
                        row_start=row_start,
                        row_end=row_end,
                        kind="attention_head",
                        label=f"{name}:heads[{first_head}:{first_head + head_group_size}]",
                    )
                )
            head_units[id(parameter)] = tuple(units)
            attention_matrix_ids.add(id(parameter))
        output = getattr(module, "o_proj", None)
        if isinstance(output, nn.Linear):
            attention_matrix_ids.add(id(output.weight))
    return head_units, frozenset(attention_matrix_ids)


def build_muon_parameter_plan(
    model: nn.Module,
    *,
    scope: str = "hidden",
    head_group_size: int = 1,
    routed_expert_output_adamw: bool = False,
    attention_modules: Sequence[str] = ("mesh.model.attention",),
) -> MuonParameterPlan:
    """Build a strict, name-stable Muon plan.

    ``targeted`` selects routed-expert matrices and attention Q/K/V/O weights.
    ``hidden`` selects every eligible hidden matrix while retaining explicit
    AdamW exclusions.  In either scope, recognized attention Q/K/V projections
    are partitioned by their declared head geometry.
    """

    if scope not in {"targeted", "hidden"}:
        raise ValueError("Muon scope must be 'targeted' or 'hidden'")
    if head_group_size < 1:
        raise ValueError("head_group_size must be >= 1")
    owners = _parameter_owner_modules(model)
    head_units, attention_matrix_ids = _attention_projection_units(
        model, head_group_size=head_group_size, attention_modules=attention_modules
    )
    specs: list[MuonParameterSpec] = []
    excluded: list[tuple[str, str]] = []
    seen_ids: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen_ids:
            continue
        seen_ids.add(id(parameter))
        owner_module = owners.get(id(parameter), ("", None))[1]
        reason = _explicit_adamw_reason(name, parameter, owner_module)
        if reason is not None:
            excluded.append((name, reason))
            continue
        is_stacked_expert = bool(
            getattr(parameter, "_mesh_routed_expert_parameter", False)
        )
        is_routed_expert = is_stacked_expert or (
            ".experts." in f".{name}."
            and ".shared_experts." not in f".{name}."
        )
        is_attention_matrix = id(parameter) in attention_matrix_ids
        is_routed_expert_output = is_routed_expert and (
            getattr(parameter, "_mesh_expert_projection", None) == "down"
            or any(
                fragment in f".{name}."
                for fragment in (
                    ".down_proj.weight.",
                    ".w2.weight.",
                    ".out_proj.weight.",
                )
            )
        )
        if routed_expert_output_adamw and is_routed_expert_output:
            excluded.append((name, "routed_expert_output_adamw"))
            continue
        if scope == "targeted" and not (is_routed_expert or is_attention_matrix):
            excluded.append((name, "outside_targeted_scope"))
            continue
        units = head_units.get(id(parameter))
        if is_stacked_expert:
            rows = int(getattr(parameter, "_mesh_expert_rows"))
            experts = int(getattr(parameter, "_mesh_expert_count"))
            if rows * experts != int(parameter.shape[0]):
                raise ValueError(
                    f"stacked expert geometry does not cover {name}: "
                    f"{experts}*{rows} != {parameter.shape[0]}"
                )
            category = "routed_expert"
            units = tuple(
                MuonUnitSpec(
                    row_start=expert_id * rows,
                    row_end=(expert_id + 1) * rows,
                    kind=category,
                    label=f"{name}:expert[{expert_id}]",
                )
                for expert_id in range(experts)
            )
        elif units is not None:
            category = "attention_head"
        else:
            if parameter.ndim != 2:
                raise AssertionError(f"non-matrix escaped Muon exclusions: {name}")
            category = (
                "routed_expert"
                if is_routed_expert
                else "attention"
                if is_attention_matrix
                else "hidden"
            )
            units = (
                MuonUnitSpec(
                    row_start=0,
                    row_end=int(parameter.shape[0]),
                    kind=category,
                    label=name,
                ),
            )
        covered_rows = sum(unit.rows for unit in units)
        if covered_rows != int(parameter.shape[0]):
            raise ValueError(
                f"Muon units do not cover {name}: {covered_rows} != {parameter.shape[0]} rows"
            )
        specs.append(
            MuonParameterSpec(
                name=name,
                parameter=parameter,
                units=units,
                category=category,
            )
        )
    return MuonParameterPlan(
        specs=tuple(specs),
        scope=scope,
        head_group_size=head_group_size,
        excluded=tuple(excluded),
    )


@contextlib.contextmanager
def _matmul_tf32(enabled: bool):
    """Temporarily allow TF32 tensor cores for FP32 matmuls."""

    if not enabled:
        yield
        return
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def newton_schulz_orthogonalize(
    matrices: torch.Tensor,
    *,
    steps: int = 5,
    compute_dtype: torch.dtype | None = None,
    allow_tf32: bool = False,
) -> torch.Tensor:
    """Approximate the polar factor for a matrix or batch of matrices.

    ``compute_dtype`` overrides the default BF16 iteration. The authoritative
    owner path runs wider than BF16 because the polar factor is ill-conditioned
    in the small singular directions, where BF16 costs about two decimal
    digits.

    ``allow_tf32`` keeps the iterate and its accumulation in FP32 while letting
    the three matmuls use TF32 tensor cores. Measured at the 5B owner geometry
    ([20,1152,384] and [20,384,1152], 32 MoE layers): BF16 118.93 ms/step,
    TF32 100.04 ms/step, FP32 204.72 ms/step -- TF32 is *cheaper* than the
    shipped BF16, not a premium. Its orthogonalization error is ~1e2 better
    than BF16 and ~26x worse than FP32, which end-to-end is hidden by the BF16
    owner-update wire rounding.
    """

    if matrices.ndim not in {2, 3}:
        raise ValueError("Newton--Schulz input must be a matrix or matrix batch")
    if steps < 1:
        raise ValueError("Newton--Schulz steps must be >= 1")
    squeeze = matrices.ndim == 2
    x = matrices.unsqueeze(0) if squeeze else matrices
    if compute_dtype is None:
        compute_dtype = (
            torch.bfloat16 if x.device.type == "cuda" else torch.float32
        )
    if allow_tf32 and compute_dtype is not torch.float32:
        raise ValueError("allow_tf32 requires an FP32 compute dtype")
    if compute_dtype is torch.float16:
        # Normalize in FP32 before casting to FP16 so large raw gradients cannot overflow FP16 max (65504).
        x_f = x.float()
        transposed = x_f.shape[-2] > x_f.shape[-1]
        if transposed:
            x_f = x_f.transpose(-2, -1)
        norm = x_f.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        x = (x_f / (1.01 * norm)).to(dtype=torch.float16)
    else:
        x = x.to(dtype=compute_dtype)
        transposed = x.shape[-2] > x.shape[-1]
        if transposed:
            x = x.transpose(-2, -1)
        norm = x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        x = x / (1.01 * norm)
    a, b, c = 3.4445, -4.7750, 2.0315
    with _matmul_tf32(allow_tf32):
        for _ in range(steps):
            gram = x @ x.transpose(-2, -1)
            correction = b * gram + c * (gram @ gram)
            x = a * x + correction @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.squeeze(0) if squeeze else x


def normuon_normalize(
    updates: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Apply NorMuon's norm-preserving row-wise adaptive normalization.

    ``updates`` is one matrix or a batch of matrices and ``second_moment`` has
    one FP32 scalar per output row. The statistic is intentionally not bias
    corrected, matching Algorithm 1 and the official implementation.
    """

    if updates.ndim not in {2, 3}:
        raise ValueError("NorMuon updates must be a matrix or matrix batch")
    if not 0.0 <= beta2 < 1.0:
        raise ValueError("NorMuon beta2 must be in [0, 1)")
    if eps <= 0.0:
        raise ValueError("NorMuon epsilon must be positive")
    squeeze = updates.ndim == 2
    batched = updates.unsqueeze(0) if squeeze else updates
    moments = second_moment.unsqueeze(0) if squeeze else second_moment
    expected = (*batched.shape[:-1], 1)
    if tuple(moments.shape) != expected:
        raise ValueError(
            f"NorMuon second-moment shape {tuple(moments.shape)} != {expected}"
        )
    update_fp32 = batched.float()
    original_norm = update_fp32.norm(dim=(-2, -1), keepdim=True)
    row_mean_square = update_fp32.square().mean(dim=-1, keepdim=True)
    moments.mul_(beta2).add_(row_mean_square, alpha=1.0 - beta2)
    normalized = update_fp32 / moments.sqrt().add(eps)
    normalized_norm = normalized.norm(dim=(-2, -1), keepdim=True)
    normalized.mul_(original_norm / normalized_norm.clamp_min(eps))
    result = normalized.to(dtype=updates.dtype)
    return result.squeeze(0) if squeeze else result


def _quantize_blockwise_int8(
    values: torch.Tensor,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.ndim != 2:
        raise ValueError("blockwise quantization expects [batch, elements]")
    batch, elements = values.shape
    blocks = (elements + block_size - 1) // block_size
    padded_elements = blocks * block_size
    if padded_elements != elements:
        values = torch.nn.functional.pad(values, (0, padded_elements - elements))
    blocked = values.float().view(batch, blocks, block_size)
    amax = blocked.abs().amax(dim=-1)
    scales = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    quantized = torch.round(blocked / scales.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return quantized.view(batch, padded_elements)[:, :elements], scales


def _dequantize_blockwise_int8(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    *,
    block_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if quantized.ndim != 2 or scales.ndim != 2:
        raise ValueError("blockwise dequantization expects two matrix batches")
    batch, elements = quantized.shape
    blocks = scales.shape[1]
    padded_elements = blocks * block_size
    q = quantized
    if padded_elements != elements:
        q = torch.nn.functional.pad(q, (0, padded_elements - elements))
    values = q.view(batch, blocks, block_size).to(dtype=torch.float32)
    values.mul_(scales.float().unsqueeze(-1))
    return values.view(batch, padded_elements)[:, :elements].to(dtype=dtype)


@dataclass(frozen=True)
class _RuntimeUnit:
    spec: MuonParameterSpec
    unit_index: int
    group_index: int

    @property
    def unit(self) -> MuonUnitSpec:
        return self.spec.units[self.unit_index]


class BatchedMuon:
    """Batched Muon update engine owned by :class:`HybridMuonAdamW`."""

    def __init__(
        self,
        plan: MuonParameterPlan,
        *,
        outer_param_groups: list[dict[str, Any]],
        parameter_group_indices: dict[int, int],
        lr_multiplier: float,
        routed_expert_lr_multiplier: float,
        momentum: float,
        nesterov: bool,
        ns_steps: int,
        variant: str,
        normuon_beta2: float,
        normuon_eps: float,
        momentum_dtype: str,
        state_block_size: int,
        max_batch_elements: int,
        telemetry_every: int,
        ns_dtype: str | None = None,
        grad_momentum_dtype: str | None = None,
    ) -> None:
        if lr_multiplier <= 0:
            raise ValueError("Muon LR multiplier must be > 0")
        if routed_expert_lr_multiplier <= 0:
            raise ValueError("routed-expert Muon LR multiplier must be > 0")
        if not 0 <= momentum < 1:
            raise ValueError("Muon momentum must be in [0, 1)")
        if variant not in {"scaled_muon", "normuon"}:
            raise ValueError("Muon variant must be scaled_muon or normuon")
        if not 0 <= normuon_beta2 < 1:
            raise ValueError("NorMuon beta2 must be in [0, 1)")
        if normuon_eps <= 0:
            raise ValueError("NorMuon epsilon must be positive")
        if momentum_dtype not in {"fp32", "int8"}:
            raise ValueError("Muon momentum dtype must be fp32 or int8")
        if state_block_size < 1 or max_batch_elements < 1:
            raise ValueError("Muon state block and batch limits must be positive")
        if telemetry_every < 0:
            raise ValueError("Muon telemetry cadence must be non-negative")
        if ns_dtype not in {None, "fp32", "bf16", "fp16"}:
            raise ValueError("Muon ns_dtype must be None, fp32, bf16, or fp16")
        if grad_momentum_dtype not in {None, "fp32", "bf16"}:
            raise ValueError("Muon grad_momentum_dtype must be None, fp32, or bf16")
        self.plan = plan
        self.outer_param_groups = outer_param_groups
        self.parameter_group_indices = parameter_group_indices
        self.lr_multiplier = float(lr_multiplier)
        self.routed_expert_lr_multiplier = float(routed_expert_lr_multiplier)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.variant = variant
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        self.momentum_dtype = momentum_dtype
        self.state_block_size = int(state_block_size)
        self.max_batch_elements = int(max_batch_elements)
        self.telemetry_every = int(telemetry_every)
        self.ns_dtype = ns_dtype
        self.grad_momentum_dtype = grad_momentum_dtype
        self.sr_writeback = os.environ.get("MESH_MUON_SR_WRITEBACK", "0") == "1"
        self._completed_steps = 0
        # Optional applied-update accounting (mesh.optim.applied_update):
        # when set, `_apply_chunk` credits the measured Frobenius norm of
        # every write to a watched parameter (step AND replay_window).
        self.update_norm_sink = None
        self.state: dict[nn.Parameter, dict[str, Any]] = {}
        self._buckets: dict[tuple[int, int, int, str], list[_RuntimeUnit]] = {}
        for spec in plan.specs:
            group_index = parameter_group_indices[id(spec.parameter)]
            for unit_index, unit in enumerate(spec.units):
                # Category is part of the bucket because routed experts may use
                # a C8-specific LR shrinkage without changing attention or
                # other hidden-matrix Muon updates.
                key = (
                    group_index,
                    unit.rows,
                    int(spec.parameter.shape[1]),
                    spec.category,
                )
                self._buckets.setdefault(key, []).append(
                    _RuntimeUnit(spec=spec, unit_index=unit_index, group_index=group_index)
                )
        self.last_metrics: dict[str, float | int] = {}

    def _ensure_state(self, spec: MuonParameterSpec) -> dict[str, Any]:
        state = self.state.setdefault(spec.parameter, {})
        if state:
            return state
        parameter = spec.parameter
        state["step"] = torch.zeros((), dtype=torch.int64, device=parameter.device)
        if self.momentum_dtype == "fp32":
            state["muon_momentum"] = torch.zeros_like(parameter, dtype=torch.float32)
        else:
            max_elements = max(unit.rows * int(parameter.shape[1]) for unit in spec.units)
            max_blocks = (max_elements + self.state_block_size - 1) // self.state_block_size
            state["muon_momentum_q"] = torch.zeros_like(parameter, dtype=torch.int8)
            state["muon_momentum_scales"] = torch.zeros(
                (len(spec.units), max_blocks),
                dtype=torch.float32,
                device=parameter.device,
            )
        if self.variant == "normuon":
            state["normuon_second_moment"] = torch.zeros(
                (int(parameter.shape[0]), 1),
                dtype=torch.float32,
                device=parameter.device,
            )
        return state

    def _normuon_second_moment_batch(
        self,
        runtime_units: Sequence[_RuntimeUnit],
    ) -> torch.Tensor:
        return torch.stack(
            [
                self._ensure_state(runtime.spec)["normuon_second_moment"][
                    runtime.unit.row_start : runtime.unit.row_end
                ]
                for runtime in runtime_units
            ]
        )

    def _store_normuon_second_moment_batch(
        self,
        runtime_units: Sequence[_RuntimeUnit],
        second_moment: torch.Tensor,
    ) -> None:
        destinations = [
            self._ensure_state(runtime.spec)["normuon_second_moment"][
                runtime.unit.row_start : runtime.unit.row_end
            ]
            for runtime in runtime_units
        ]
        torch._foreach_copy_(destinations, list(second_moment.unbind(0)))

    def _momentum_batch(
        self,
        runtime_units: Sequence[_RuntimeUnit],
        *,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.momentum_dtype == "fp32":
            return torch.stack(
                [
                    self._ensure_state(runtime.spec)["muon_momentum"][
                        runtime.unit.row_start : runtime.unit.row_end
                    ].reshape(-1)
                    for runtime in runtime_units
                ]
            ).to(dtype=compute_dtype)
        q = torch.stack(
            [
                self._ensure_state(runtime.spec)["muon_momentum_q"][
                    runtime.unit.row_start : runtime.unit.row_end
                ].reshape(-1)
                for runtime in runtime_units
            ]
        )
        elements = q.shape[1]
        blocks = (elements + self.state_block_size - 1) // self.state_block_size
        scales = torch.stack(
            [
                self._ensure_state(runtime.spec)["muon_momentum_scales"][
                    runtime.unit_index, :blocks
                ]
                for runtime in runtime_units
            ]
        )
        return _dequantize_blockwise_int8(
            q,
            scales,
            block_size=self.state_block_size,
            dtype=compute_dtype,
        )

    def _store_momentum_batch(
        self,
        runtime_units: Sequence[_RuntimeUnit],
        momentum: torch.Tensor,
        *,
        collect_quantization_error: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.momentum_dtype == "fp32":
            destinations = [
                self._ensure_state(runtime.spec)["muon_momentum"][
                    runtime.unit.row_start : runtime.unit.row_end
                ]
                for runtime in runtime_units
            ]
            sources = [row.reshape_as(destination).float() for row, destination in zip(momentum, destinations)]
            torch._foreach_copy_(destinations, sources)
            if collect_quantization_error:
                zeros = torch.zeros(
                    momentum.shape[0], dtype=torch.float32, device=momentum.device
                )
                energy = torch.linalg.vector_norm(momentum, dim=1, dtype=torch.float32).square()
                return zeros, energy
            return None
        quantized, scales = _quantize_blockwise_int8(
            momentum,
            block_size=self.state_block_size,
        )
        q_destinations = [
            self._ensure_state(runtime.spec)["muon_momentum_q"][
                runtime.unit.row_start : runtime.unit.row_end
            ]
            for runtime in runtime_units
        ]
        q_sources = [row.reshape_as(destination) for row, destination in zip(quantized, q_destinations)]
        torch._foreach_copy_(q_destinations, q_sources)
        blocks = scales.shape[1]
        scale_destinations = [
            self._ensure_state(runtime.spec)["muon_momentum_scales"][
                runtime.unit_index, :blocks
            ]
            for runtime in runtime_units
        ]
        torch._foreach_copy_(scale_destinations, list(scales.unbind(0)))
        if collect_quantization_error:
            error = torch.zeros(momentum.shape[0], device=momentum.device)
            energy = torch.zeros_like(error)
            width = max(self.state_block_size, (65536 // self.state_block_size) * self.state_block_size)
            for start in range(0, momentum.shape[1], width):
                stop = min(start + width, momentum.shape[1])
                restored = _dequantize_blockwise_int8(
                    quantized[:, start:stop],
                    scales[:, start // self.state_block_size:math.ceil(stop / self.state_block_size)],
                    block_size=self.state_block_size, dtype=torch.float32)
                reference = momentum[:, start:stop].float()
                error.add_((restored - reference).square().sum(dim=1))
                energy.add_(reference.square().sum(dim=1))
            return error, energy
        return None

    @staticmethod
    def _accumulate_telemetry(totals, runtime_units, *, parameters, gradients, directions,
                              updates, lr, scale, weight_decay):
        # Stream pre-write norms through bounded scratch; never stack full fp32
        # weight/gradient/direction/update batches merely to observe an update.
        for runtime, parameter, gradient, direction, update in zip(
                runtime_units, parameters, gradients, directions, updates):
            values = {k: torch.zeros((), device=parameter.device) for k in
                      ("weight_sq", "gradient_sq", "direction_sq", "step_sq", "quant_error_sq", "momentum_sq")}
            tensors = [t.reshape(-1) for t in (parameter, gradient, direction, update)]
            for start in range(0, parameter.numel(), 65536):
                w, g, d, u = [t[start:start + 65536].float() for t in tensors]
                applied = lr * (scale * u + weight_decay * w)
                for key, tensor in (("weight_sq", w), ("gradient_sq", g),
                                    ("direction_sq", d), ("step_sq", applied)):
                    values[key].add_(tensor.square().sum())
            values["elements"] = parameter.numel()
            values["relative_step_max"] = (values["step_sq"] / values["weight_sq"].clamp_min(
                torch.finfo(torch.float32).tiny)).sqrt()
            category = runtime.spec.category
            current = totals.get(category)
            if current is None:
                totals[category] = values
            else:
                for key in values:
                    if key == "relative_step_max":
                        current[key] = torch.maximum(current[key], values[key])
                    else:
                        current[key] = current[key] + values[key]

    @staticmethod
    def _finalize_telemetry(
        totals: dict[str, dict[str, torch.Tensor | int]],
    ) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {}
        for category, values in sorted(totals.items()):
            elements = max(1, int(values["elements"]))
            weight_rms = (values["weight_sq"] / elements).sqrt()  # type: ignore[operator]
            gradient_rms = (values["gradient_sq"] / elements).sqrt()  # type: ignore[operator]
            direction_rms = (values["direction_sq"] / elements).sqrt()  # type: ignore[operator]
            step_rms = (values["step_sq"] / elements).sqrt()  # type: ignore[operator]
            prefix = f"optimizer_muon_{category}"
            metrics[f"{prefix}_elements"] = elements
            metrics[f"{prefix}_weight_rms"] = float(weight_rms)
            metrics[f"{prefix}_gradient_rms"] = float(gradient_rms)
            metrics[f"{prefix}_direction_rms"] = float(direction_rms)
            metrics[f"{prefix}_step_rms"] = float(step_rms)
            metrics[f"{prefix}_relative_step_rms"] = float(
                step_rms / weight_rms.clamp_min(torch.finfo(torch.float32).tiny)
            )
            metrics[f"{prefix}_relative_step_max"] = float(values["relative_step_max"])
            momentum_sq = values["momentum_sq"]
            if float(momentum_sq) > 0.0:
                metrics[f"{prefix}_momentum_quant_relative_rms"] = float(
                    (values["quant_error_sq"] / momentum_sq).sqrt()  # type: ignore[operator]
                )
        return metrics

    @torch.no_grad()
    def _apply_chunk(
        self,
        runtime_units: Sequence[_RuntimeUnit],
        gradients: torch.Tensor,
        *,
        rows: int,
        cols: int,
        lr: float,
        weight_decay: float,
        telemetry_totals: dict[str, dict[str, torch.Tensor | int]] | None = None,
        sr_step_offset: int = 1,
    ) -> None:
        """The Muon update for one batched chunk of units.

        ``step`` and ``replay_window`` both route through here, deliberately.
        A canonical window replay is only sound if a replayed substep is the
        same update the skipped local step would have taken, and the only way
        to guarantee that is to share the code rather than to mirror it.

        Mirroring was tried first and was wrong in five separate places at
        once: the momentum here takes the raw gradient where the legacy
        ``apply_selected_muon`` kernel dampens it by ``1 - momentum``, the
        Nesterov blend differs to match, the scale is Moonlight's
        ``0.2*sqrt(max(rows, cols))`` rather than a fan-out ratio, the
        Newton-Schulz normaliser carries 1.01 slack and runs BF16 on CUDA, and
        the momentum round-trip is blockwise int8 with per-block scales rather
        than a dtype cast. Every one of those is silent: shapes match, nothing
        raises, and the fleet simply stops taking the same step.
        """
        collect_telemetry = telemetry_totals is not None
        # detach(), NOT .data: `.data` returns a tensor with a DETACHED version
        # counter, so the foreach writes below would never advance
        # `parameter._version`. Derived-weight caches (packed ternary experts,
        # GDN2 derived projections) key their invalidation on that counter and
        # would silently serve stale weights after every Muon step. detach()
        # shares the parameter's version counter, so in-place writes bump it
        # exactly as torch.optim's own optimizers do.
        parameter_views = [
            runtime.spec.parameter.detach()[
                runtime.unit.row_start : runtime.unit.row_end
            ]
            for runtime in runtime_units
        ]
        # Applied-update measurement (install-survival gate): snapshot the
        # watched units BEFORE the write; the credited norm is the actual
        # after-minus-before of THIS chunk (rounding included), fp32.
        sink = self.update_norm_sink
        measured_before: list[tuple[int, torch.Tensor]] = []
        if sink is not None:
            for index, runtime in enumerate(runtime_units):
                if sink.watches(runtime.spec.parameter):
                    measured_before.append((index, parameter_views[index].clone()))
        if self.grad_momentum_dtype is None:
            compute_dtype = (
                torch.bfloat16 if gradients.device.type == "cuda" else torch.float32
            )
        else:
            compute_dtype = {
                "fp32": torch.float32,
                "bf16": torch.bfloat16,
            }[self.grad_momentum_dtype]
        ns_compute_dtype = (
            None
            if self.ns_dtype is None
            else {
                "fp32": torch.float32,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }[self.ns_dtype]
        )
        gradient_flat = gradients.to(dtype=compute_dtype).reshape(
            len(runtime_units), -1
        )
        momentum = self._momentum_batch(
            runtime_units,
            compute_dtype=compute_dtype,
        )
        momentum.mul_(self.momentum).add_(gradient_flat)
        if self.nesterov:
            direction = gradient_flat.add(momentum, alpha=self.momentum)
        else:
            direction = momentum
        direction = direction.view(len(runtime_units), rows, cols)
        update = newton_schulz_orthogonalize(
            direction, steps=self.ns_steps, compute_dtype=ns_compute_dtype
        )
        if self.variant == "normuon":
            second_moment = self._normuon_second_moment_batch(runtime_units)
            update = normuon_normalize(
                update,
                second_moment,
                beta2=self.normuon_beta2,
                eps=self.normuon_eps,
            )
            self._store_normuon_second_moment_batch(
                runtime_units,
                second_moment,
            )
        scale = 0.2 * math.sqrt(float(max(rows, cols)))
        if collect_telemetry:
            self._accumulate_telemetry(
                telemetry_totals, runtime_units, parameters=parameter_views,
                gradients=gradients, directions=direction, updates=update,
                lr=lr, scale=scale, weight_decay=weight_decay)
        if self.sr_writeback:
            from mesh.optim.muon_sr import sr_writeback_
            for runtime, destination, matrix in zip(runtime_units, parameter_views, update.unbind(0)):
                if destination.dtype == torch.bfloat16:
                    sr_writeback_(destination, matrix, lr=lr, wd=weight_decay, scale=scale,
                                  step=self._ensure_state(runtime.spec)["step"], name=runtime.spec.name,
                                  element_offset=runtime.unit.row_start * cols, step_offset=sr_step_offset)
                else:
                    destination.add_(matrix.float().mul(scale).add(destination.float(), alpha=weight_decay), alpha=-lr)
        else:
            if weight_decay:
                torch._foreach_mul_(parameter_views, 1.0 - lr * weight_decay)
            if all(destination.dtype == update.dtype for destination in parameter_views):
                update_views = list(update.unbind(0))
            else:
                update_views = [
                    matrix.to(dtype=destination.dtype)
                    for matrix, destination in zip(update.unbind(0), parameter_views)
                ]
            torch._foreach_add_(parameter_views, update_views, alpha=-lr * scale)
        if measured_before:
            assert sink is not None
            per_parameter: dict[int, tuple[nn.Parameter, torch.Tensor]] = {}
            for index, before in measured_before:
                parameter = runtime_units[index].spec.parameter
                delta_sq = parameter_views[index].float().sub(before.float()).pow(2).sum()
                previous = per_parameter.get(id(parameter))
                per_parameter[id(parameter)] = (
                    parameter,
                    delta_sq if previous is None else previous[1] + delta_sq,
                )
            for parameter, delta_sq in per_parameter.values():
                sink.add_squared(parameter, delta_sq, substeps=1)
            measured_before.clear()
        quantization = self._store_momentum_batch(
            runtime_units,
            momentum,
            collect_quantization_error=collect_telemetry,
        )
        if quantization is not None:
            for i, runtime in enumerate(runtime_units):
                totals = telemetry_totals[runtime.spec.category]
                totals["quant_error_sq"].add_(quantization[0][i])
                totals["momentum_sq"].add_(quantization[1][i])

    @torch.no_grad()
    def replay_window(
        self,
        window_grads: dict[nn.Parameter, torch.Tensor],
        *,
        learning_rates: Sequence[float],
        group_lr_fn=None,
    ) -> int:
        """Replay ``len(learning_rates)`` Muon substeps from one window gradient.

        This is the Muon half of the qualified GDN2 recipe: the selected views
        are held out of the local optimizer for a whole window, their gradients
        accumulate at a single shared parameter point, that accumulation is
        low-rank averaged across the fleet, and the window is then replayed
        here. Every composer replays the same substeps from the same gradient
        at the same anchor, so the recurrent path cannot drift between
        boundaries.

        ``learning_rates`` carries one entry per substep so a replayed window
        follows the schedule the skipped local steps would have followed,
        rather than pinning the whole window to the boundary's LR. The values
        are the trainer's scheduled LR *before* Muon's own multipliers; the
        group LR, ``lr_multiplier`` and the routed-expert multiplier are
        reapplied here exactly as ``step`` applies them.

        ``group_lr_fn`` optionally computes static and live group LR factors
        at each event, using the trainer's normal group-LR function. None
        retains the historical replay arithmetic exactly.

        Gradients are keyed by Parameter and must be full-parameter shaped.
        Unit decomposition stays the optimizer's own, because the Muon head
        grouping does not have to line up with whatever row ranges the caller's
        selectors produced -- and a mismatch there would silently update the
        wrong rows.
        """
        events = len(learning_rates)
        if events < 1:
            raise ValueError("canonical replay needs at least one event")
        if not window_grads:
            return 0
        for parameter, grad in window_grads.items():
            if tuple(grad.shape) != tuple(parameter.shape):
                raise ValueError(
                    "canonical replay expects full-parameter window gradients: "
                    f"got {tuple(grad.shape)} for parameter {tuple(parameter.shape)}"
                )
        replayed = 0
        touched: dict[int, MuonParameterSpec] = {}
        for (group_index, rows, cols, category), bucket in self._buckets.items():
            active = [
                runtime
                for runtime in bucket
                if runtime.spec.parameter in window_grads
            ]
            if not active:
                continue
            _replay_cap = int(
                os.environ.get("MESH_MUON_REPLAY_MAX_BATCH_ELEMENTS", "0") or 0
            )
            # Replay runs inside the tier1-wave + fold memory peak; its
            # dequant transient (max_batch_elements * bf16) must be
            # cappable independently of the per-step path.
            _replay_limit = (
                min(self.max_batch_elements, _replay_cap)
                if _replay_cap > 0
                else self.max_batch_elements
            )
            units_per_chunk = max(1, _replay_limit // max(1, rows * cols))
            group = self.outer_param_groups[group_index]
            category_lr_multiplier = (
                self.routed_expert_lr_multiplier
                if category == "routed_expert"
                else 1.0
            )
            weight_decay = float(group.get("weight_decay", 0.0))
            maximize = bool(group.get("maximize", False))
            for offset in range(0, len(active), units_per_chunk):
                runtime_units = active[offset : offset + units_per_chunk]
                gradients = torch.stack(
                    [
                        window_grads[runtime.spec.parameter][
                            runtime.unit.row_start : runtime.unit.row_end
                        ].detach()
                        for runtime in runtime_units
                    ]
                )
                if maximize:
                    gradients = gradients.neg()
                for event_index, event_lr in enumerate(learning_rates):
                    # The scheduled LR varies per substep, so the chunk is
                    # replayed one event at a time against the SAME window
                    # gradient -- momentum evolves across events exactly as it
                    # would have locally.
                    self._apply_chunk(
                        runtime_units,
                        gradients,
                        rows=rows,
                        cols=cols,
                        lr=(float(event_lr) if group_lr_fn is None else group_lr_fn(float(event_lr), group))
                        * self.lr_multiplier
                        * category_lr_multiplier,
                        weight_decay=weight_decay,
                        telemetry_totals=None,
                        sr_step_offset=event_index + 1,
                    )
                for runtime in runtime_units:
                    touched[id(runtime.spec.parameter)] = runtime.spec
                    replayed += runtime.unit.rows * cols
        for spec in touched.values():
            self._ensure_state(spec)["step"].add_(events)
        return replayed

    @torch.no_grad()
    def step(self) -> dict[str, float | int]:
        started = time.perf_counter()
        self._completed_steps += 1
        collect_telemetry = (
            self.telemetry_every > 0
            and self._completed_steps % self.telemetry_every == 0
        )
        telemetry_totals: dict[str, dict[str, torch.Tensor | int]] = {}
        active_units = 0
        active_parameters: dict[int, MuonParameterSpec] = {}
        chunks = 0
        for (group_index, rows, cols, category), bucket in self._buckets.items():
            active = [runtime for runtime in bucket if runtime.spec.parameter.grad is not None]
            if not active:
                continue
            units_per_chunk = max(1, self.max_batch_elements // max(1, rows * cols))
            group = self.outer_param_groups[group_index]
            category_lr_multiplier = (
                self.routed_expert_lr_multiplier
                if category == "routed_expert"
                else 1.0
            )
            lr = float(group["lr"]) * self.lr_multiplier * category_lr_multiplier
            weight_decay = float(group.get("weight_decay", 0.0))
            for offset in range(0, len(active), units_per_chunk):
                runtime_units = active[offset : offset + units_per_chunk]
                gradients = torch.stack(
                    [
                        runtime.spec.parameter.grad[
                            runtime.unit.row_start : runtime.unit.row_end
                        ].detach()
                        for runtime in runtime_units
                    ]
                )
                if bool(group.get("maximize", False)):
                    gradients.neg_()
                self._apply_chunk(
                    runtime_units,
                    gradients,
                    rows=rows,
                    cols=cols,
                    lr=lr,
                    weight_decay=weight_decay,
                    telemetry_totals=telemetry_totals if collect_telemetry else None,
                )
                active_units += len(runtime_units)
                chunks += 1
                for runtime in runtime_units:
                    active_parameters[id(runtime.spec.parameter)] = runtime.spec
        step_by_device: dict[torch.device, list[torch.Tensor]] = {}
        for spec in active_parameters.values():
            st = self._ensure_state(spec)["step"]
            step_by_device.setdefault(st.device, []).append(st)
        for step_tensors in step_by_device.values():
            torch._foreach_add_(step_tensors, 1)
        state_bytes = 0
        for state in self.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    state_bytes += value.numel() * value.element_size()
        self.last_metrics = {
            "optimizer_muon_active_units": active_units,
            "optimizer_muon_active_tensors": len(active_parameters),
            "optimizer_muon_chunks": chunks,
            "optimizer_muon_state_bytes": state_bytes,
            "optimizer_muon_dispatch_ms": (time.perf_counter() - started) * 1000.0,
            "optimizer_muon_telemetry_collected": int(collect_telemetry),
            "optimizer_muon_lr_multiplier": self.lr_multiplier,
            "optimizer_muon_routed_expert_lr_multiplier": (
                self.routed_expert_lr_multiplier
            ),
            "optimizer_normuon_enabled": int(self.variant == "normuon"),
            "optimizer_normuon_beta2": self.normuon_beta2,
            **self._finalize_telemetry(telemetry_totals),
        }
        return dict(self.last_metrics)

    def state_dict(self) -> dict[str, Any]:
        states: dict[str, dict[str, Any]] = {}
        for spec in self.plan.specs:
            state = self.state.get(spec.parameter)
            if state is None:
                continue
            states[spec.name] = {
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in state.items()
            }
        return {
            "version": 2,
            "variant": self.variant,
            "normuon_beta2": self.normuon_beta2,
            "normuon_eps": self.normuon_eps,
            "momentum_dtype": self.momentum_dtype,
            "state_block_size": self.state_block_size,
            "states": states,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        version = int(payload.get("version", -1))
        if version not in {1, 2}:
            raise ValueError("unsupported BatchedMuon checkpoint version")
        checkpoint_variant = (
            str(payload.get("variant", "scaled_muon"))
            if version >= 2
            else "scaled_muon"
        )
        if checkpoint_variant != self.variant:
            raise ValueError(
                "Muon variant mismatch: "
                f"checkpoint={checkpoint_variant} runtime={self.variant}"
            )
        if version >= 2 and (
            float(payload.get("normuon_beta2", -1.0)) != self.normuon_beta2
            or float(payload.get("normuon_eps", -1.0)) != self.normuon_eps
        ):
            raise ValueError("NorMuon normalization settings differ from checkpoint")
        if payload.get("momentum_dtype") != self.momentum_dtype:
            raise ValueError(
                "Muon momentum dtype mismatch: "
                f"checkpoint={payload.get('momentum_dtype')} runtime={self.momentum_dtype}"
            )
        if int(payload.get("state_block_size", -1)) != self.state_block_size:
            raise ValueError("Muon state block size differs from checkpoint")
        specs = {spec.name: spec for spec in self.plan.specs}
        unknown = sorted(set(payload.get("states", {})) - set(specs))
        if unknown:
            raise ValueError(f"Muon checkpoint contains unknown parameters: {unknown[:8]}")
        self.state.clear()
        for name, saved in payload.get("states", {}).items():
            spec = specs[name]
            restored: dict[str, Any] = {}
            for key, value in saved.items():
                restored[key] = (
                    value.to(device=spec.parameter.device) if torch.is_tensor(value) else value
                )
            self.state[spec.parameter] = restored


class _CombinedOptimizerState(MutableMapping[nn.Parameter, dict[str, Any]]):
    def __init__(self, optimizer: "HybridMuonAdamW") -> None:
        self.optimizer = optimizer

    def _resolve(self, key: nn.Parameter) -> tuple[MutableMapping[Any, dict[str, Any]], Any]:
        """``(mapping, actual key)``: a mastered AdamW parameter's state lives
        under its fp32 master (``adam_fp32_master``); a big-lane parameter
        (chunked master) has no single entry and resolves to a private empty
        dict so callers such as ``reset_optimizer_slices`` see "no state"."""
        if id(key) in self.optimizer.muon_parameter_ids:
            return self.optimizer.muon.state, key
        lanes = self.optimizer.adam_master
        if lanes is not None:
            lane = lanes.lane_of(key)
            if lane == "small":
                return lanes.small.state_for(key)
            if lane == "blockwise":
                return lanes.blockwise.state_for(key)
            if lane is not None:
                return self.optimizer._big_state_facade, id(key)
        if self.optimizer.adamw is None:
            raise KeyError(key)
        return self.optimizer.adamw.state, key

    def __getitem__(self, key: nn.Parameter) -> dict[str, Any]:
        mapping, actual = self._resolve(key)
        if actual not in mapping:
            mapping[actual] = {}
        return mapping[actual]

    def __setitem__(self, key: nn.Parameter, value: dict[str, Any]) -> None:
        mapping, actual = self._resolve(key)
        mapping[actual] = value

    def __delitem__(self, key: nn.Parameter) -> None:
        mapping, actual = self._resolve(key)
        del mapping[actual]

    def __iter__(self) -> Iterator[nn.Parameter]:
        yielded: set[int] = set()
        mappings = [self.optimizer.muon.state]
        if self.optimizer.adamw is not None:
            mappings.append(self.optimizer.adamw.state)
        for mapping in mappings:
            for key in mapping:
                if id(key) not in yielded:
                    yielded.add(id(key))
                    yield key
        lanes = self.optimizer.adam_master
        if lanes is not None:
            for lane in (lanes.small, lanes.blockwise):
                if lane.optimizer is None:
                    continue
                for p, m in zip(lane.params, lane.masters):
                    if m in lane.optimizer.state and id(p) not in yielded:
                        yielded.add(id(p))
                        yield p

    def __len__(self) -> int:
        return sum(1 for _ in self)


class HybridMuonAdamW:
    """Optimizer facade combining batched Muon and an ordinary AdamW backend."""

    def __init__(
        self,
        param_groups: Sequence[dict[str, Any]],
        *,
        plan: MuonParameterPlan,
        lr: float,
        adamw_backend: str = "auto",
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        muon_lr_multiplier: float = 1.0,
        muon_routed_expert_lr_multiplier: float = 1.0,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_variant: str = "scaled_muon",
        muon_beta2: float = 0.95,
        muon_eps: float = 1e-10,
        muon_momentum_dtype: str = "int8",
        muon_state_block_size: int = 2048,
        muon_max_batch_elements: int = 32 * 1024 * 1024,
        muon_telemetry_every: int = 100,
        muon_ns_dtype: str | None = None,
        muon_grad_momentum_dtype: str | None = None,
        adam_fp32_master: Any | None = None,
        parameter_names: Mapping[int, str] | None = None,
    ) -> None:
        """``adam_fp32_master``: an enabled ``mesh.optim.adam_fp32_master.
        AdamMasterPolicy`` gives every low-precision AdamW-managed parameter
        an fp32 master the backend steps (the bf16 parameter becomes the
        rounded shadow; ``parameter_names`` = ``{id(param): name}`` is then
        required for lane / family / alias naming). None (the default) is the
        legacy in-place path, byte-identical."""
        if adamw_backend not in {"auto", "torch", "bnb8bit"}:
            raise ValueError("AdamW backend must be auto, torch, or bnb8bit")
        self.param_groups: list[dict[str, Any]] = []
        parameter_group_indices: dict[int, int] = {}
        all_ids: set[int] = set()
        for group_index, source_group in enumerate(param_groups):
            group = dict(source_group)
            group["params"] = list(source_group["params"])
            group.setdefault("lr", lr)
            group.setdefault("weight_decay", 0.0)
            group.setdefault("betas", adamw_betas)
            group.setdefault("eps", adamw_eps)
            for parameter in group["params"]:
                if id(parameter) in all_ids:
                    raise ValueError("parameter occurs in more than one optimizer group")
                all_ids.add(id(parameter))
                parameter_group_indices[id(parameter)] = group_index
            self.param_groups.append(group)
        missing = plan.parameter_ids - all_ids
        if missing:
            raise ValueError(f"Muon plan contains {len(missing)} parameters outside optimizer groups")
        self.muon_parameter_ids = plan.parameter_ids
        self.muon = BatchedMuon(
            plan,
            outer_param_groups=self.param_groups,
            parameter_group_indices=parameter_group_indices,
            lr_multiplier=muon_lr_multiplier,
            routed_expert_lr_multiplier=muon_routed_expert_lr_multiplier,
            momentum=muon_momentum,
            nesterov=muon_nesterov,
            ns_steps=muon_ns_steps,
            variant=muon_variant,
            normuon_beta2=muon_beta2,
            normuon_eps=muon_eps,
            momentum_dtype=muon_momentum_dtype,
            state_block_size=muon_state_block_size,
            max_batch_elements=muon_max_batch_elements,
            telemetry_every=muon_telemetry_every,
            ns_dtype=muon_ns_dtype,
            grad_momentum_dtype=muon_grad_momentum_dtype,
        )
        adam_groups: list[dict[str, Any]] = []
        for group_index, group in enumerate(self.param_groups):
            params = [p for p in group["params"] if id(p) not in self.muon_parameter_ids]
            if not params:
                continue
            adam_group = dict(group)
            adam_group["params"] = params
            adam_group["_mesh_parent_group_index"] = group_index
            adam_groups.append(adam_group)
        self.adamw: Any | None = None
        self.adamw_backend = "none"
        self.adam_master: Any | None = None
        self._big_state_facade: dict[int, dict[str, Any]] = {}
        self.adam_master_load_note: str = ""
        wants_bnb = bool(adam_groups) and (
            adamw_backend == "bnb8bit"
            or (adamw_backend == "auto" and any(p.is_cuda for group in adam_groups for p in group["params"]))
        )
        resolved_backend = "torch"
        if wants_bnb:
            try:
                import bitsandbytes  # noqa: F401

                resolved_backend = "bnb8bit"
            except Exception:
                if adamw_backend == "bnb8bit":
                    raise
        if adam_groups and adam_fp32_master is not None and bool(getattr(adam_fp32_master, "enabled", False)):
            from mesh.optim.adam_fp32_master import AdamMasterLanes

            self.adam_master = AdamMasterLanes(
                adam_groups, self.param_groups, policy=adam_fp32_master,
                names=dict(parameter_names or {}), lr=lr, backend=resolved_backend,
            )
            mastered = self.adam_master.parameter_ids
            stripped: list[dict[str, Any]] = []
            for group in adam_groups:
                rest = [p for p in group["params"] if id(p) not in mastered]
                if rest:
                    stripped.append({**group, "params": rest})
            adam_groups = stripped
        if adam_groups:
            if resolved_backend == "bnb8bit":
                try:
                    import bitsandbytes as bnb

                    self.adamw = bnb.optim.AdamW8bit(adam_groups, lr=lr)
                    self.adamw_backend = "bnb8bit"
                except Exception:
                    if adamw_backend == "bnb8bit":
                        raise
            if self.adamw is None:
                use_fused = any(p.is_cuda for group in adam_groups for p in group["params"])
                try:
                    self.adamw = torch.optim.AdamW(adam_groups, lr=lr, fused=use_fused)
                    self.adamw_backend = "torch_fused" if use_fused else "torch"
                except (RuntimeError, ValueError):
                    self.adamw = torch.optim.AdamW(adam_groups, lr=lr)
                    self.adamw_backend = "torch"
        elif self.adam_master is not None:
            self.adamw_backend = resolved_backend
        self.state: MutableMapping[nn.Parameter, dict[str, Any]] = _CombinedOptimizerState(self)
        self.last_step_metrics: dict[str, float | int] = {}
        self._adamw_census_taken = False
        self._adamw_watched: list[nn.Parameter] = []
        self._adamw_watched_sink_id: int | None = None
        self.adamw_measure_snapshot_device: str | None = None
        self._sync_adamw_groups()

    # ---- applied-update measurement (install-survival gate) -------------
    @property
    def update_norm_sink(self):
        return self.muon.update_norm_sink

    def attach_update_norm_sink(self, sink, *, adamw_snapshot_device: str | None = None) -> None:
        """Route every applied write to a watched parameter into ``sink``
        (mesh.optim.applied_update.AppliedUpdateSink): Muon chunks are
        measured inside ``_apply_chunk``; the AdamW half is measured by a
        clone-before / diff-after of the WATCHED AdamW-managed parameters
        (``adamw_snapshot_device`` = cpu offloads that transient)."""
        self.muon.update_norm_sink = sink
        self.adamw_measure_snapshot_device = adamw_snapshot_device
        self._adamw_watched = []
        self._adamw_watched_sink_id = None

    def _adamw_watched_parameters(self, sink) -> list[nn.Parameter]:
        if self._adamw_watched_sink_id != id(sink):
            self._adamw_watched = [
                p
                for group in self.param_groups
                for p in group["params"]
                if id(p) not in self.muon_parameter_ids and sink.watches(p)
            ]
            self._adamw_watched_sink_id = id(sink)
        return self._adamw_watched

    def _sync_adamw_groups(self) -> None:
        if self.adamw is None:
            return
        for group in self.adamw.param_groups:
            parent = self.param_groups[int(group["_mesh_parent_group_index"])]
            for key in ("lr", "weight_decay", "betas", "eps", "maximize"):
                if key in parent:
                    group[key] = parent[key]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if set_to_none:
                    parameter.grad = None
                else:
                    if parameter.grad.grad_fn is not None:
                        parameter.grad.detach_()
                    parameter.grad.zero_()

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        started = time.perf_counter()
        self._sync_adamw_groups()
        if self.adam_master is not None:
            # External writers (trunk installs, replays, restores) rewrote
            # the bf16 shadow since the last write-back: re-seed the master
            # there BEFORE stepping, else the write-back would undo them.
            self.adam_master.resync_from_params()
        if self.adamw is not None or self.adam_master is not None:
            sink = self.muon.update_norm_sink
            watched = self._adamw_watched_parameters(sink) if sink is not None else []
            if watched:
                with sink.measure(
                    watched, substeps=1, snapshot_device=self.adamw_measure_snapshot_device
                ):
                    self._adamw_half_step()
            else:
                self._adamw_half_step()
        adam_dispatch_ms = (time.perf_counter() - started) * 1000.0
        muon_metrics = self.muon.step()
        self.last_step_metrics = {
            **muon_metrics,
            "optimizer_adamw_dispatch_ms": adam_dispatch_ms,
            "optimizer_adamw_backend": self.adamw_backend,
        }
        if muon_metrics.get("optimizer_muon_telemetry_collected") or not self._adamw_census_taken:
            # trunk/opt_*: AdamW state presence over the in-place backend AND the fp32-master lanes (bnb 8-bit
            # keeps small tensors 32-bit and allocates lazily) + aliases of Muon's per-family telemetry
            from mesh.runtime.opt_telemetry import adamw_state_census, muon_aliases

            masters = self.adam_master
            lanes = [] if masters is None else [getattr(masters, "small", None), getattr(masters, "blockwise", None),
                                                *list(getattr(masters, "big", None) or [])]
            optimizers = [self.adamw, *(getattr(lane, "optimizer", None) for lane in lanes)]
            self.last_step_metrics.update(adamw_state_census(optimizers, self.adamw_backend))
            self.last_step_metrics.update(muon_aliases(muon_metrics))
            self._adamw_census_taken = True
        if self.adam_master is not None:
            self.last_step_metrics.update(self.adam_master.metrics())
        return loss

    def _adamw_half_step(self) -> None:
        """The in-place backend over the unmastered AdamW parameters, then the
        master lanes (stage grads, step the masters, write ``bf16(master)``
        back into the shadows) -- both inside the sink's measure window."""
        if self.adamw is not None:
            self.adamw.step()
        if self.adam_master is not None:
            self.adam_master.step()

    # ---- fp32 masters (mesh.optim.adam_fp32_master) -----------------------
    def adam_master_aliases(self) -> dict[str, torch.Tensor]:
        """``name -> fp32 master`` for every mastered AdamW parameter (empty
        without the flag). The trunk learner takes this map as its
        ``progress_source`` AND as an install alias; the node fan-out as an
        alias. Partial by design: Muon-owned tensors have no master."""
        if self.adam_master is None:
            return {}
        return self.adam_master.aliases_by_name()

    def adam_scoped_parameters(self) -> list[nn.Parameter]:
        """Every parameter the AdamW half manages (mastered or not)."""
        return [p for group in self.param_groups for p in group["params"] if id(p) not in self.muon_parameter_ids]

    def reset_master_parameter_state(self, param: nn.Parameter, *, whole: bool) -> int | None:
        """``reset_optimizer_slices`` hook: None when ``param`` has no
        chunked (big-lane) master -- the caller's ordinary path then handles
        it through ``optimizer.state`` -- else the number of chunk states
        reset (whole views only: Adam moments cannot be reset per slice)."""
        lanes = self.adam_master
        if lanes is None or not (lanes.lane_of(param) or "").startswith("big"):
            return None
        return lanes.reset_big_state(param) if whole else 0

    def manages_with_muon(self, parameter: nn.Parameter) -> bool:
        """Whether this parameter is updated by Muon rather than the AdamW half.

        Canonical replay must ask, not assume. ``build_muon_parameter_plan``
        diverts non-matrices, embeddings, lm_head, router, attention indexer and
        surrogate params to AdamW even under ``scope="hidden"``, so a selector
        list that looks like it names Muon tensors can still contain some the
        Muon engine has never seen -- and those need the AdamW replay path.
        """
        return id(parameter) in self.muon_parameter_ids

    def replay_window(
        self,
        window_grads: dict[nn.Parameter, torch.Tensor],
        *,
        learning_rates: Sequence[float],
        group_lr_fn=None,
    ) -> int:
        """Replay a held-out canonical window through the Muon engine."""
        return self.muon.replay_window(
            window_grads,
            learning_rates=learning_rates,
            group_lr_fn=group_lr_fn,
        )

    def metrics(self) -> dict[str, float | int | str]:
        return dict(self.last_step_metrics)

    def state_dict(self) -> dict[str, Any]:
        out = {
            "mesh_optimizer_format": "hybrid_muon_adamw_v1",
            "adamw_backend": self.adamw_backend,
            "adamw": None if self.adamw is None else self.adamw.state_dict(),
            "muon": self.muon.state_dict(),
        }
        if self.adam_master is not None:
            # fp32 masters + their lane optimizer states (exact; the sub-ulp
            # carry survives a resume). ckpt_q8 passes this key through.
            out["adam_fp32_master"] = self.adam_master.state_dict()
        return out

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if payload.get("mesh_optimizer_format") != "hybrid_muon_adamw_v1":
            raise ValueError(
                "checkpoint optimizer is not HybridMuonAdamW; optimizer transitions "
                "must start a new optimizer state explicitly"
            )
        saved_adam = payload.get("adamw")
        if (saved_adam is None) != (self.adamw is None):
            raise ValueError("AdamW parameter partition differs from optimizer checkpoint")
        if self.adamw is not None:
            try:
                saved_n = sum(len(g["params"]) for g in saved_adam["param_groups"])
                ours_n = sum(len(g["params"]) for g in self.adamw.param_groups)
            except (KeyError, TypeError):
                saved_n = ours_n = None
            if saved_n is not None and saved_n != ours_n:
                raise ValueError(
                    "AdamW parameter partition differs from optimizer checkpoint "
                    f"({saved_n} vs {ours_n} in-place AdamW parameters: MESH_ADAM_FP32_MASTER "
                    "toggled between the writer and this run?); optimizer transitions must "
                    "start a new optimizer state explicitly"
                )
            self.adamw.load_state_dict(saved_adam)
            for group in self.adamw.param_groups:
                idx = group.get("_mesh_parent_group_index")
                if idx is not None and 0 <= int(idx) < len(self.param_groups):
                    parent = self.param_groups[int(idx)]
                    for key in ("lr", "weight_decay", "betas", "eps", "maximize"):
                        if key in group:
                            parent[key] = group[key]
        self.muon.load_state_dict(payload["muon"])
        saved_master = payload.get("adam_fp32_master")
        self.adam_master_load_note = ""
        if self.adam_master is not None:
            if saved_master is None:
                # A checkpoint written without masters (the flag was off, or
                # an export / pack boot): masters := the restored parameters.
                # Loss-neutral -- nothing re-freezes, only the sub-ulp carry
                # starts at zero.
                self.adam_master.reseed_from_params()
                self.adam_master_load_note = "masters re-seeded from parameters (checkpoint carried none)"
            else:
                mismatches = self.adam_master.load_state_dict(saved_master)
                total = sum(mismatches.values())
                self.adam_master_load_note = (
                    f"masters restored; {total} positions disagree with the restored parameters "
                    "and re-seed on the first step" if total else "masters restored"
                )
        elif saved_master is not None:
            self.adam_master_load_note = "checkpoint carries fp32 masters but the flag is off: ignored"
        self._sync_adamw_groups()
