"""Numerical and control primitives for hidden-channel expert fragmentation."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import time
from typing import Literal, Sequence

import torch
import torch.distributed as dist


PartitionStrategy = Literal["contiguous", "interleaved", "random", "importance"]


@dataclass(frozen=True)
class FragmentEvaluation:
    """Forward and first-order quantities for one hidden-channel fragment."""

    output: torch.Tensor
    input_vjp: torch.Tensor
    hidden: torch.Tensor
    up_gradient: torch.Tensor
    down_gradient: torch.Tensor
    gate_gradient: torch.Tensor | None = None


@dataclass
class FragmentGradientControl:
    """Installed all-real fragment-gradient control and its hook handles."""

    fragments: int
    replicas_per_fragment: int
    fragment_id: int
    partition_strategy: PartitionStrategy
    expert_count: int
    parameter_count: int
    handles: list[torch.utils.hooks.RemovableHandle]

    def remove(self) -> None:
        """Remove every gradient hook installed by this control."""

        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@dataclass(frozen=True)
class FragmentSurrogateRuntime:
    """Configuration for a production-shaped fragmented-expert control."""

    fragments: int
    replicas_per_fragment: int
    fragment_id: int
    surrogate_rank: int
    partition_strategy: PartitionStrategy
    forward_blend: float


def _iter_moe_layers(model: torch.nn.Module):
    for module in model.modules():
        if hasattr(module, "n_routed_experts") and hasattr(module, "experts"):
            yield module


def install_fragment_surrogate_runtime(
    model: torch.nn.Module,
    *,
    rank: int,
    world_size: int,
    fragments: int,
    surrogate_rank: int,
    partition_strategy: PartitionStrategy = "interleaved",
    calibration_ring_size: int = 32,
    forward_blend: float = 1.0,
) -> FragmentSurrogateRuntime:
    """Install local-real plus detached remote-fragment surrogate execution.

    This runtime is an algorithmic simulator: complete expert parameters may
    remain mirrored for DDP state assembly, but each live MoE graph executes
    only ``1 / fragments`` of every selected real expert.
    """

    if fragments <= 1 or world_size % fragments:
        raise ValueError("fragments must divide world_size and exceed one")
    if surrogate_rank <= 0:
        raise ValueError("fragment surrogate rank must be positive")
    if not 0.0 <= float(forward_blend) <= 1.0:
        raise ValueError("fragment forward blend must be in [0, 1]")
    if partition_strategy not in {"contiguous", "interleaved"}:
        raise ValueError("live fragmented execution supports fixed channel partitions")
    fragment_id = int(rank) % int(fragments)
    layer_count = 0
    for layer in _iter_moe_layers(model):
        owned = set(range(int(layer.n_routed_experts)))
        layer.install_surrogates(
            owned_experts=owned,
            owned_shared=None,
            surrogate_rank=int(surrogate_rank),
            shared_surrogate_rank=int(surrogate_rank),
            detach_routed=True,
            detach_shared=False,
            owned_input_grad_scale=1.0,
            surrogate_affine=False,
            router_score_cv_rho=None,
            expert_input_vjp_mode="detached",
            expert_input_vjp_rho=0.0,
            inverse_owner_scale=float(fragments),
        )
        layer.install_fragmented_surrogate_execution(
            fragments=int(fragments),
            fragment_id=fragment_id,
            partition_strategy=partition_strategy,
            forward_blend=float(forward_blend),
        )
        layer._cal_ring_max = max(1, int(calibration_ring_size))
        layer_count += 1
    if layer_count == 0:
        raise ValueError("fragmented execution found no MoE layers")
    return FragmentSurrogateRuntime(
        fragments=int(fragments),
        replicas_per_fragment=int(world_size) // int(fragments),
        fragment_id=fragment_id,
        surrogate_rank=int(surrogate_rank),
        partition_strategy=partition_strategy,
        forward_blend=float(forward_blend),
    )


@contextlib.contextmanager
def fragment_exact_forward(model: torch.nn.Module):
    """Temporarily evaluate the assembled all-real experts."""

    layers = list(_iter_moe_layers(model))
    previous = [bool(getattr(layer, "_anchor_exact", False)) for layer in layers]
    for layer in layers:
        layer._anchor_exact = True
    try:
        yield
    finally:
        for layer, value in zip(layers, previous, strict=True):
            layer._anchor_exact = value


def refit_and_exchange_fragment_surrogates(
    model: torch.nn.Module,
    *,
    runtime: FragmentSurrogateRuntime,
    rank: int,
    group,
    n_steps: int,
    max_tokens_per_expert: int,
    fit_batch_size: int,
) -> dict[str, float]:
    """Fit one canonical surrogate per fragment and publish every bank row."""

    if not dist.is_initialized() or dist.get_world_size(group) <= 1:
        raise RuntimeError("fragment surrogate exchange requires a process group")
    started = time.perf_counter()
    layers = list(_iter_moe_layers(model))
    leader = int(runtime.fragment_id)
    fitted = 0
    if int(rank) == leader:
        for layer in layers:
            layer._expert_fragment_refit_active = True
            try:
                fitted_ids = layer.refit_batch_vectorized(
                    list(range(int(layer.n_routed_experts))),
                    n_steps=max(1, int(n_steps)),
                    max_tokens_per_expert=max(1, int(max_tokens_per_expert)),
                    fit_batch_size=max(1, int(fit_batch_size)),
                )
            finally:
                layer._expert_fragment_refit_active = False
            fitted += len(fitted_ids)
            layer.install_fragment_surrogate_bank_row(runtime.fragment_id)

    dist.barrier(group=group)
    payload_bytes = 0
    for layer in layers:
        for fragment_id in range(runtime.fragments):
            source_rank = int(fragment_id)
            down = layer._fragment_surr_down_bank[fragment_id]
            up = layer._fragment_surr_up_bank[fragment_id]
            dist.broadcast(down, src=source_rank, group=group)
            dist.broadcast(up, src=source_rank, group=group)
            payload_bytes += int(down.numel() * down.element_size())
            payload_bytes += int(up.numel() * up.element_size())
        layer.rebuild_remote_fragment_surrogate_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {
        "fragment_surrogate_refit_ms": (time.perf_counter() - started) * 1000.0,
        "fragment_surrogate_refit_experts": float(fitted),
        "fragment_surrogate_collective_bytes": float(payload_bytes),
        "fragment_surrogate_remote_rank": float(
            (runtime.fragments - 1) * runtime.surrogate_rank
        ),
    }


def validate_fragment_partition(
    partition: Sequence[torch.Tensor],
    *,
    hidden_width: int,
) -> tuple[torch.Tensor, ...]:
    """Validate that fragments are equal-width and exactly cover hidden channels."""

    if hidden_width <= 0:
        raise ValueError("hidden_width must be positive")
    if not partition:
        raise ValueError("fragment partition must not be empty")
    normalized = tuple(value.detach().long().cpu().reshape(-1) for value in partition)
    widths = {int(value.numel()) for value in normalized}
    if len(widths) != 1 or 0 in widths:
        raise ValueError("fragments must have the same positive width")
    flattened = torch.cat(normalized)
    if flattened.numel() != hidden_width:
        raise ValueError("fragment partition does not contain hidden_width entries")
    if bool((flattened < 0).any()) or bool((flattened >= hidden_width).any()):
        raise ValueError("fragment partition contains an out-of-range channel")
    if not torch.equal(flattened.sort().values, torch.arange(hidden_width)):
        raise ValueError("fragment partition must contain each channel exactly once")
    return normalized


def build_fragment_partition(
    hidden_width: int,
    fragments: int,
    *,
    strategy: PartitionStrategy = "interleaved",
    seed: int = 0,
    importance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Build a deterministic equal-width hidden-channel partition."""

    if fragments <= 0:
        raise ValueError("fragments must be positive")
    if hidden_width <= 0 or hidden_width % fragments:
        raise ValueError("fragments must evenly divide hidden_width")
    width = hidden_width // fragments
    if strategy == "contiguous":
        partition = tuple(
            torch.arange(fragment * width, (fragment + 1) * width)
            for fragment in range(fragments)
        )
    elif strategy == "interleaved":
        partition = tuple(
            torch.arange(fragment, hidden_width, fragments)
            for fragment in range(fragments)
        )
    elif strategy == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        permutation = torch.randperm(hidden_width, generator=generator)
        partition = tuple(
            permutation[fragment * width : (fragment + 1) * width].sort().values
            for fragment in range(fragments)
        )
    elif strategy == "importance":
        if importance is None:
            raise ValueError("importance strategy requires channel importance")
        scores = importance.detach().float().cpu().reshape(-1)
        if scores.numel() != hidden_width:
            raise ValueError("importance must have one value per hidden channel")
        if not torch.isfinite(scores).all() or bool((scores < 0).any()):
            raise ValueError("importance must be finite and nonnegative")
        bins: list[list[int]] = [[] for _ in range(fragments)]
        totals = [0.0] * fragments
        order = sorted(
            range(hidden_width),
            key=lambda channel: (-float(scores[channel]), channel),
        )
        for channel in order:
            candidates = [
                fragment for fragment in range(fragments) if len(bins[fragment]) < width
            ]
            selected = min(candidates, key=lambda fragment: (totals[fragment], fragment))
            bins[selected].append(channel)
            totals[selected] += float(scores[channel])
        partition = tuple(torch.tensor(sorted(values), dtype=torch.long) for values in bins)
    else:
        raise ValueError(f"unsupported fragment partition strategy: {strategy!r}")
    return validate_fragment_partition(partition, hidden_width=hidden_width)


def fragment_importance(
    hidden: torch.Tensor,
    down_weight: torch.Tensor,
    routed_covector: torch.Tensor,
    *,
    sample_scale: torch.Tensor | None = None,
    utility_weight: float = 1.0,
) -> torch.Tensor:
    """Estimate per-channel forward and task-utility energy."""

    if hidden.ndim != 2 or down_weight.ndim != 2 or routed_covector.ndim != 2:
        raise ValueError("importance inputs must be matrices")
    if hidden.shape[0] != routed_covector.shape[0]:
        raise ValueError("hidden and routed_covector rows must align")
    if hidden.shape[1] != down_weight.shape[1]:
        raise ValueError("hidden width and down_weight columns must align")
    if routed_covector.shape[1] != down_weight.shape[0]:
        raise ValueError("output width and down_weight rows must align")
    if utility_weight < 0:
        raise ValueError("utility_weight must be nonnegative")
    if sample_scale is None:
        scale = torch.ones(hidden.shape[0], device=hidden.device, dtype=torch.float32)
    else:
        if sample_scale.ndim != 1 or sample_scale.shape[0] != hidden.shape[0]:
            raise ValueError("sample_scale must have one value per row")
        scale = sample_scale.float().to(hidden.device)
    values = hidden.float()
    output_rows = down_weight.float().t()
    forward = values.square() * output_rows.square().sum(dim=1).unsqueeze(0)
    utility = values * (routed_covector.float() @ down_weight.float())
    return ((forward + float(utility_weight) * utility.square()) * scale.unsqueeze(1)).sum(
        dim=0
    )


def evaluate_fragment(
    expert_input: torch.Tensor,
    routed_covector: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    channels: torch.Tensor,
    *,
    gate_weight: torch.Tensor | None = None,
    sample_scale: torch.Tensor | None = None,
) -> FragmentEvaluation:
    """Evaluate one exact fragment and its analytical first-order quantities.

    Projection weights use PyTorch ``nn.Linear`` orientation: up/gate are
    ``[hidden, input]`` and down is ``[output, hidden]``.
    """

    if expert_input.ndim != 2 or routed_covector.ndim != 2:
        raise ValueError("expert_input and routed_covector must be matrices")
    if expert_input.shape[0] != routed_covector.shape[0]:
        raise ValueError("expert_input and routed_covector rows must align")
    if up_weight.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("expert weights must be matrices")
    if expert_input.shape[1] != up_weight.shape[1]:
        raise ValueError("expert input width is incompatible with up_weight")
    if routed_covector.shape[1] != down_weight.shape[0]:
        raise ValueError("routed covector width is incompatible with down_weight")
    if up_weight.shape[0] != down_weight.shape[1]:
        raise ValueError("up and down hidden widths differ")
    if gate_weight is not None and gate_weight.shape != up_weight.shape:
        raise ValueError("gate and up weights must have identical shapes")
    channel_ids = channels.detach().long().to(expert_input.device).reshape(-1)
    if not channel_ids.numel():
        raise ValueError("fragment must contain at least one hidden channel")
    if bool((channel_ids < 0).any()) or bool((channel_ids >= up_weight.shape[0]).any()):
        raise ValueError("fragment contains an out-of-range hidden channel")

    x = expert_input.float()
    covector = routed_covector.float()
    if sample_scale is not None:
        if sample_scale.ndim != 1 or sample_scale.shape[0] != x.shape[0]:
            raise ValueError("sample_scale must have one value per assignment")
        covector = covector * sample_scale.float().to(covector.device).unsqueeze(1)
    up = up_weight.float().to(x.device).index_select(0, channel_ids)
    down = down_weight.float().to(x.device).index_select(1, channel_ids)
    up_pre = x @ up.t()
    gate_gradient = None
    if gate_weight is None:
        relu = torch.relu(up_pre)
        hidden = relu.square()
        hidden_gradient = covector @ down
        up_pre_gradient = hidden_gradient * (2.0 * relu)
        input_vjp = up_pre_gradient @ up
        up_gradient = up_pre_gradient.t() @ x
    else:
        gate = gate_weight.float().to(x.device).index_select(0, channel_ids)
        gate_pre = x @ gate.t()
        gate_activation = torch.nn.functional.silu(gate_pre)
        hidden = gate_activation * up_pre
        hidden_gradient = covector @ down
        up_pre_gradient = hidden_gradient * gate_activation
        sigmoid = torch.sigmoid(gate_pre)
        silu_gradient = sigmoid * (1.0 + gate_pre * (1.0 - sigmoid))
        gate_pre_gradient = hidden_gradient * up_pre * silu_gradient
        input_vjp = up_pre_gradient @ up + gate_pre_gradient @ gate
        up_gradient = up_pre_gradient.t() @ x
        gate_gradient = gate_pre_gradient.t() @ x
    return FragmentEvaluation(
        output=hidden @ down.t(),
        input_vjp=input_vjp,
        hidden=hidden,
        up_gradient=up_gradient,
        down_gradient=covector.t() @ hidden,
        gate_gradient=gate_gradient,
    )


def assemble_fragment_gradients(
    partition: Sequence[torch.Tensor],
    evaluations: Sequence[FragmentEvaluation],
    *,
    hidden_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Assemble disjoint local fragment gradients into full expert matrices."""

    normalized = validate_fragment_partition(partition, hidden_width=hidden_width)
    if len(normalized) != len(evaluations):
        raise ValueError("one fragment evaluation is required per partition entry")
    reference = evaluations[0]
    input_width = int(reference.up_gradient.shape[1])
    output_width = int(reference.down_gradient.shape[0])
    device = reference.up_gradient.device
    up = torch.zeros(hidden_width, input_width, dtype=torch.float32, device=device)
    down = torch.zeros(output_width, hidden_width, dtype=torch.float32, device=device)
    has_gate = reference.gate_gradient is not None
    gate = (
        torch.zeros_like(up)
        if has_gate
        else None
    )
    for channels, evaluation in zip(normalized, evaluations, strict=True):
        ids = channels.to(device)
        expected_width = int(ids.numel())
        if evaluation.up_gradient.shape != (expected_width, input_width):
            raise ValueError("fragment up-gradient shape is incompatible")
        if evaluation.down_gradient.shape != (output_width, expected_width):
            raise ValueError("fragment down-gradient shape is incompatible")
        if (evaluation.gate_gradient is not None) != has_gate:
            raise ValueError("fragment gate-gradient presence differs")
        up.index_copy_(0, ids, evaluation.up_gradient.float())
        down.index_copy_(1, ids, evaluation.down_gradient.float())
        if gate is not None and evaluation.gate_gradient is not None:
            gate.index_copy_(0, ids, evaluation.gate_gradient.float())
    return up, down, gate


def concatenate_parameter_gradients(
    up_gradient: torch.Tensor,
    down_gradient: torch.Tensor,
    gate_gradient: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flatten expert projection gradients into one metric vector."""

    values = [up_gradient.float().reshape(-1), down_gradient.float().reshape(-1)]
    if gate_gradient is not None:
        values.append(gate_gradient.float().reshape(-1))
    return torch.cat(values)


def _fragment_gradient_hook(
    channel_mask: torch.Tensor,
    *,
    hidden_axis: int,
    scale: float,
):
    """Build a leaf-gradient hook for one hidden-channel projection."""

    if hidden_axis not in (0, 1):
        raise ValueError("hidden_axis must be 0 or 1")

    def hook(gradient: torch.Tensor) -> torch.Tensor:
        if gradient.ndim != 2 or gradient.shape[hidden_axis] != channel_mask.numel():
            raise RuntimeError("expert projection gradient changed shape after hook setup")
        shape = [1, 1]
        shape[hidden_axis] = int(channel_mask.numel())
        return gradient * channel_mask.to(dtype=gradient.dtype).view(shape) * float(scale)

    return hook


def install_fragment_gradient_control(
    model: torch.nn.Module,
    *,
    rank: int,
    world_size: int,
    fragments: int,
    partition_strategy: PartitionStrategy = "interleaved",
    seed: int = 0,
) -> FragmentGradientControl:
    """Restrict each rank to one hidden fragment of every routed expert.

    This is an optimistic all-real control, not the production fragmented
    execution path. Every rank retains and evaluates the complete expert, while
    leaf-gradient hooks keep only the rank's assigned hidden channels. Standard
    DDP then assembles a complete gradient from the disjoint rank groups.

    DDP averages over ``world_size`` ranks. Each fragment has
    ``world_size / fragments`` contributors, so retained gradients are scaled by
    ``fragments`` to produce the mean over that fragment's contributor group.
    """

    if world_size <= 1:
        raise ValueError("fragment-gradient control requires distributed training")
    if fragments <= 1 or world_size % fragments:
        raise ValueError("fragments must divide world_size and be greater than one")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    if partition_strategy == "importance":
        raise ValueError("live gradient control does not support dynamic importance bins")

    fragment_id = rank % fragments
    replicas_per_fragment = world_size // fragments
    handles: list[torch.utils.hooks.RemovableHandle] = []
    expert_count = 0
    parameter_count = 0
    moe_ordinal = 0

    for module in model.modules():
        experts = getattr(module, "experts", None)
        n_routed_experts = getattr(module, "n_routed_experts", None)
        if experts is None or n_routed_experts is None:
            continue
        if len(experts) != int(n_routed_experts):
            raise ValueError("routed expert roster length is inconsistent")
        for expert_id, expert in enumerate(experts):
            if expert is None:
                raise ValueError("all-real gradient control requires every expert resident")
            up = getattr(expert, "up_proj", None)
            down = getattr(expert, "down_proj", None)
            gate = getattr(expert, "gate_proj", None)
            if up is None or down is None or not hasattr(up, "weight") or not hasattr(
                down, "weight"
            ):
                raise ValueError("fragment-gradient control requires two-matrix experts")
            hidden_width = int(up.weight.shape[0])
            if down.weight.ndim != 2 or int(down.weight.shape[1]) != hidden_width:
                raise ValueError("expert projection hidden widths are inconsistent")
            partition = build_fragment_partition(
                hidden_width,
                fragments,
                strategy=partition_strategy,
                seed=int(seed) + moe_ordinal * int(n_routed_experts) + expert_id,
            )
            selected = partition[fragment_id].to(device=up.weight.device)
            channel_mask = torch.zeros(
                hidden_width,
                dtype=torch.bool,
                device=up.weight.device,
            )
            channel_mask.index_fill_(0, selected, True)
            projections = [(up.weight, 0), (down.weight, 1)]
            if gate is not None:
                if not hasattr(gate, "weight") or gate.weight.shape != up.weight.shape:
                    raise ValueError("expert gate and up projections are inconsistent")
                projections.append((gate.weight, 0))
            for parameter, hidden_axis in projections:
                if not parameter.requires_grad:
                    raise ValueError("fragment-gradient control requires trainable experts")
                handles.append(
                    parameter.register_hook(
                        _fragment_gradient_hook(
                            channel_mask,
                            hidden_axis=hidden_axis,
                            scale=float(fragments),
                        )
                    )
                )
                parameter_count += 1
            expert_count += 1
        moe_ordinal += 1

    if expert_count == 0:
        raise ValueError("fragment-gradient control found no routed experts")
    return FragmentGradientControl(
        fragments=int(fragments),
        replicas_per_fragment=int(replicas_per_fragment),
        fragment_id=int(fragment_id),
        partition_strategy=partition_strategy,
        expert_count=int(expert_count),
        parameter_count=int(parameter_count),
        handles=handles,
    )
