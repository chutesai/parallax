"""Grouped BMM MoE forward+backward for non-SM90 GPUs (A100, L40S, 4090, etc.).

Replaces the per-expert Python loop with chunked torch.bmm calls, processing
CHUNK_SIZE experts at a time. Modeled on _DeepGEMMMoETrainFn but uses bf16 bmm
instead of FP8 grouped GEMM (no DeepGEMM / SM90 requirement).

Trainable expert Parameters are explicit custom-function inputs. The ternary
path avoids restacking masters during gradient accumulation and returns the
grouped STE wgrads directly to the individual Parameters.

Memory-efficient backward: recomputes forward per chunk instead of saving
large activation tensors.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import NamedTuple

import torch
import torch.nn as nn

# The production SM120 ternary path is packed_fp4: exact ternary codes execute
# as MXFP4 weights on tensor cores. The older fp8 mode remains only for
# controlled diagnostics and must not be selected by Track H launchers.
_MOE_TERNARY_NATIVE = os.environ.get("MESH_MOE_TERNARY_NATIVE", "").strip().lower()
_MOE_TERNARY_DGRAD_NATIVE = os.environ.get(
    "MESH_MOE_TERNARY_DGRAD_NATIVE",
    _MOE_TERNARY_NATIVE,
).strip().lower()
_MOE_FINITE_CHECK = os.environ.get("MESH_MOE_FINITE_CHECK", "0") == "1"
_MOE_FUSED_RELU2 = os.environ.get("MESH_GROUPED_MOE_FUSED_RELU2", "1") == "1"
_MOE_FUSED_RELU2_QUANT = (
    os.environ.get("MESH_CUTLASS_FUSED_RELU2_QUANT", "1") == "1"
    # Sparse execution must own the down projection too: the fused relu2
    # epilogue pins it to the dense kernel, capping sparse coverage at 1/3
    # of expert GEMM work (up fwd+recompute only). Unfused, the down
    # projection's fwd+recompute also run sparse (2/3 coverage); the
    # separate relu2 pass costs one activation-sized read, the sparse GEMM
    # saves ~37% of a far larger matmul.
    and os.environ.get("MESH_SPARSE_FP4", "0") != "1"
)
_MOE_FUSED_RELU2_GRAD_QUANT = (
    os.environ.get("MESH_CUTLASS_FUSED_RELU2_GRAD_QUANT", "0") == "1"
)


def _relu2_forward(input: torch.Tensor) -> torch.Tensor:
    if _MOE_FUSED_RELU2 and input.dtype in {torch.bfloat16, torch.float16}:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_relu2_forward

        return fused_relu2_forward(input)
    return torch.relu(input).square()


def _relu2_grad(dh: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (
        _MOE_FUSED_RELU2
        and dh.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
    ):
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_relu2_grad

        return fused_relu2_grad(dh, gate)
    return dh * (2.0 * torch.relu(gate))


def _assert_finite(stage: str, **values: torch.Tensor | None) -> None:
    if not _MOE_FINITE_CHECK:
        return
    for name, value in values.items():
        if value is None or value.numel() == 0:
            continue
        if not bool(torch.isfinite(value).all().item()):
            finite = value.detach().float()
            finite = finite[torch.isfinite(finite)]
            absmax = float(finite.abs().max().item()) if finite.numel() else float("nan")
            raise FloatingPointError(
                f"grouped MoE non-finite at {stage}.{name}; "
                f"shape={tuple(value.shape)} dtype={value.dtype} "
                f"finite_absmax={absmax:.6g}"
            )


class _TernaryStackCache(NamedTuple):
    t_up: torch.Tensor
    a_up: torch.Tensor
    t_down: torch.Tensor
    a_down: torch.Tensor
    t_gate: torch.Tensor | None
    a_gate: torch.Tensor | None
    t_up_t: torch.Tensor
    t_down_t: torch.Tensor
    t_gate_t: torch.Tensor | None
    fp4_up: torch.Tensor | None
    fp4_down: torch.Tensor | None
    fp4_gate: torch.Tensor | None
    fp4_up_t: torch.Tensor | None
    fp4_down_t: torch.Tensor | None
    fp4_gate_t: torch.Tensor | None


def _ternary_24_enabled() -> bool:
    return os.environ.get("MESH_TERNARY_24", "0") == "1"


def _enforce_ternary_24(codes: torch.Tensor, detached: torch.Tensor) -> torch.Tensor:
    """Project ternary codes onto the sm120 FP4 structured-sparse pattern.

    Blackwell FP4 sparsity is PAIR-granular (probed on PRO 6000, cuSPARSELt
    0.8.1, 2026-08-20): within every aligned group of 8 elements (4 pairs),
    at most 2 pairs may be nonzero; values inside a kept pair are free
    (including zero — half-pairs compress exactly). Element-wise 2-of-4
    singles, the textbook 2:4 rule, is NOT the fp4 contract: patterns that
    straddle pairs silently lose the odd element at compression.

    Keep the 2 pairs with the largest combined |master| mass per group of
    8 and zero the rest. Masters adapt through the straight-through
    estimator, so the projection is trainable-in rather than a one-shot
    accuracy cliff.
    """
    last = codes.shape[-1]
    if last % 8 != 0:
        return codes
    lead = codes.shape[:-1]
    g_codes = codes.view(*lead, last // 8, 4, 2)
    mag = detached.abs().view(*lead, last // 8, 4, 2)
    # Rank pairs by combined master mass, but never keep a pair whose codes
    # are both already zero.
    pair_mag = (mag * (g_codes != 0)).sum(dim=-1)
    keep_pairs = torch.zeros_like(pair_mag, dtype=torch.bool)
    keep_pairs.scatter_(-1, pair_mag.topk(2, dim=-1).indices, True)
    kept = torch.where(
        keep_pairs.unsqueeze(-1), g_codes, torch.zeros_like(g_codes)
    )
    return kept.view_as(codes)


def _quantize_ternary_stack(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact int8 ternary codes and the per-expert BF16-derived scale."""
    detached = weights.detach()
    alpha = detached.abs().mean(dim=(-1, -2), keepdim=True).clamp(min=1e-5)
    codes = (detached / alpha).round().clamp_(-1, 1).to(torch.int8)
    if _ternary_24_enabled():
        codes = _enforce_ternary_24(codes, detached)
    return codes.contiguous(), alpha.reshape(-1).float().contiguous()


def _get_cached_ternary_stacks(
    experts: nn.ModuleList,
    all_up: torch.Tensor | None = None,
    all_down: torch.Tensor | None = None,
    all_gate: torch.Tensor | None = None,
) -> _TernaryStackCache:
    """Cache packed execution weights until an optimizer mutates a master.

    Gradient accumulation reuses identical expert weights for every microbatch.
    Parameter version counters make that invariant explicit. The optional
    stacks let fragment callers reuse an existing materialization; ordinary
    grouped dispatch builds them only on a cache miss.
    """
    first = experts[0]
    stacked_up = getattr(experts, "_mesh_stacked_up_weight", None)
    stacked_down = getattr(experts, "_mesh_stacked_down_weight", None)
    stacked_gate = getattr(experts, "_mesh_stacked_gate_weight", None)
    has_stacked = stacked_up is not None
    if has_stacked != (stacked_down is not None):
        raise RuntimeError("stacked expert up/down parameters are incomplete")
    has_gate = stacked_gate is not None if has_stacked else hasattr(first, "gate_proj")
    n_experts = len(experts)
    if has_stacked:
        inter = int(getattr(stacked_up, "_mesh_expert_rows"))
        d_model = int(stacked_up.shape[1])
        up_weight = stacked_up.view(n_experts, inter, d_model)[0]
        down_rows = int(getattr(stacked_down, "_mesh_expert_rows"))
        down_weight = stacked_down.view(n_experts, down_rows, inter)[0]
        version_key = (
            stacked_up._version,
            stacked_down._version,
            stacked_gate._version if stacked_gate is not None else -1,
        )
        if all_up is None:
            all_up = stacked_up.view(n_experts, inter, d_model)
        if all_down is None:
            all_down = stacked_down.view(n_experts, down_rows, inter)
        if stacked_gate is not None and all_gate is None:
            all_gate = stacked_gate.view(n_experts, inter, d_model)
    else:
        up_weight = first.up_proj.weight
        down_weight = first.down_proj.weight
        version_key = tuple(
            value
            for expert in experts
            for value in (
                expert.up_proj.weight._version,
                expert.down_proj.weight._version,
                (
                    expert.gate_proj.weight._version
                    if hasattr(expert, "gate_proj")
                    else -1
                ),
            )
        )
    cache_key = (
        _MOE_TERNARY_NATIVE,
        str(up_weight.device),
        up_weight.dtype,
        (n_experts, *up_weight.shape),
        (n_experts, *down_weight.shape),
        (
            (n_experts, *first.gate_proj.weight.shape)
            if has_gate
            else None
        ),
        version_key,
    )
    cached = getattr(experts, "_mesh_grouped_ternary_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    with torch.no_grad():
        if all_up is None:
            all_up = torch.stack([expert.up_proj.weight for expert in experts])
        if all_down is None:
            all_down = torch.stack([expert.down_proj.weight for expert in experts])
        if has_gate and all_gate is None:
            all_gate = torch.stack(
                [expert.gate_proj.weight for expert in experts]
            )
        t_up, a_up = _quantize_ternary_stack(all_up)
        t_down, a_down = _quantize_ternary_stack(all_down)
        if all_gate is not None:
            t_gate, a_gate = _quantize_ternary_stack(all_gate)
        else:
            t_gate = None
            a_gate = None
        t_up_t = t_up.transpose(1, 2).contiguous()
        t_down_t = t_down.transpose(1, 2).contiguous()
        t_gate_t = (
            t_gate.transpose(1, 2).contiguous()
            if t_gate is not None
            else None
        )
        if _MOE_TERNARY_NATIVE == "packed_fp4":
            from mesh.participant.backends.spark_native.graph.triton_ternary_native import pack_ternary_e2m1

            fp4_up = pack_ternary_e2m1(t_up)
            fp4_down = pack_ternary_e2m1(t_down)
            fp4_gate = (
                pack_ternary_e2m1(t_gate)
                if t_gate is not None
                else None
            )
            fp4_up_t = pack_ternary_e2m1(t_up_t)
            fp4_down_t = pack_ternary_e2m1(t_down_t)
            fp4_gate_t = (
                pack_ternary_e2m1(t_gate_t)
                if t_gate_t is not None
                else None
            )
            # Transposed stacks are NOT pair-sparse along their contraction
            # dim (the 2:4 constraint lives on k): the sparse execution
            # path must never compress them (cuSPARSELt clips silently).
            # 2:4 accelerates only k-contractions, so dgrad stays dense.
            for _t in (fp4_up_t, fp4_down_t, fp4_gate_t):
                if _t is not None:
                    _t._mesh_transposed_stack = True
        else:
            fp4_up = fp4_down = fp4_gate = None
            fp4_up_t = fp4_down_t = fp4_gate_t = None
    result = _TernaryStackCache(
        t_up=t_up,
        a_up=a_up,
        t_down=t_down,
        a_down=a_down,
        t_gate=t_gate,
        a_gate=a_gate,
        t_up_t=t_up_t,
        t_down_t=t_down_t,
        t_gate_t=t_gate_t,
        fp4_up=fp4_up,
        fp4_down=fp4_down,
        fp4_gate=fp4_gate,
        fp4_up_t=fp4_up_t,
        fp4_down_t=fp4_down_t,
        fp4_gate_t=fp4_gate_t,
    )
    experts._mesh_grouped_ternary_cache = (cache_key, result)
    return result


def _stacked_expert_parameter_views(
    experts: nn.ModuleList,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    up = getattr(experts, "_mesh_stacked_up_weight", None)
    down = getattr(experts, "_mesh_stacked_down_weight", None)
    gate = getattr(experts, "_mesh_stacked_gate_weight", None)
    if up is None:
        if down is not None or gate is not None:
            raise RuntimeError("stacked expert parameter registry is incomplete")
        return None
    if down is None:
        raise RuntimeError("stacked expert down parameter is missing")
    n_experts = len(experts)
    up_rows = int(getattr(up, "_mesh_expert_rows"))
    down_rows = int(getattr(down, "_mesh_expert_rows"))
    d_model = int(up.shape[1])
    intermediate = int(down.shape[1])
    if up_rows != intermediate:
        raise RuntimeError("stacked expert up/down geometry is inconsistent")
    up_view = up.view(n_experts, up_rows, d_model)
    down_view = down.view(n_experts, down_rows, intermediate)
    gate_view = (
        gate.view(n_experts, up_rows, d_model)
        if gate is not None
        else None
    )
    return up_view, down_view, gate_view


def install_stacked_expert_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    """Replace per-expert leaves with one 2-D Parameter per projection.

    The grouped kernel already consumes and returns complete expert stacks.
    Keeping those stacks as Parameters removes thousands of AccumulateGrad
    leaves while preserving independent per-expert Muon units and logical
    checkpoint keys.
    """

    installed: list[nn.Parameter] = []
    for layer in model.modules():
        experts = getattr(layer, "experts", None)
        n_routed = getattr(layer, "n_routed_experts", None)
        if not isinstance(experts, nn.ModuleList) or n_routed is None:
            continue
        if len(experts) != int(n_routed) or not experts:
            continue
        resident = [expert for expert in experts if expert is not None]
        if len(resident) != len(experts):
            continue
        if getattr(experts, "_mesh_stacked_up_weight", None) is not None:
            installed.extend(
                parameter
                for parameter in (
                    experts._mesh_stacked_up_weight,
                    experts._mesh_stacked_down_weight,
                    getattr(experts, "_mesh_stacked_gate_weight", None),
                )
                if parameter is not None
            )
            continue
        has_gate = hasattr(resident[0], "gate_proj")
        if any(hasattr(expert, "gate_proj") != has_gate for expert in resident):
            raise ValueError("stacked experts require one expert architecture per layer")
        if not all(
            hasattr(expert, "up_proj")
            and isinstance(expert.up_proj.weight, nn.Parameter)
            and hasattr(expert, "down_proj")
            and isinstance(expert.down_proj.weight, nn.Parameter)
            for expert in resident
        ):
            continue

        up_shape = tuple(resident[0].up_proj.weight.shape)
        down_shape = tuple(resident[0].down_proj.weight.shape)
        up = nn.Parameter(
            torch.stack([expert.up_proj.weight.detach() for expert in resident]).reshape(
                len(resident) * up_shape[0],
                up_shape[1],
            ),
            requires_grad=resident[0].up_proj.weight.requires_grad,
        )
        down = nn.Parameter(
            torch.stack(
                [expert.down_proj.weight.detach() for expert in resident]
            ).reshape(
                len(resident) * down_shape[0],
                down_shape[1],
            ),
            requires_grad=resident[0].down_proj.weight.requires_grad,
        )
        gate = None
        if has_gate:
            gate_shape = tuple(resident[0].gate_proj.weight.shape)
            gate = nn.Parameter(
                torch.stack(
                    [expert.gate_proj.weight.detach() for expert in resident]
                ).reshape(
                    len(resident) * gate_shape[0],
                    gate_shape[1],
                ),
                requires_grad=resident[0].gate_proj.weight.requires_grad,
            )

        for parameter, rows, projection in (
            (up, up_shape[0], "up"),
            (down, down_shape[0], "down"),
            (gate, up_shape[0], "gate"),
        ):
            if parameter is None:
                continue
            parameter._mesh_expert_count = len(resident)
            parameter._mesh_expert_rows = int(rows)
            parameter._mesh_expert_projection = projection
            parameter._mesh_routed_expert_parameter = True

        experts.register_parameter("_mesh_stacked_up_weight", up)
        experts.register_parameter("_mesh_stacked_down_weight", down)
        if gate is not None:
            experts.register_parameter("_mesh_stacked_gate_weight", gate)

        up_view = up.view(len(resident), *up_shape)
        down_view = down.view(len(resident), *down_shape)
        gate_view = gate.view(len(resident), *gate_shape) if gate is not None else None
        for expert_id, expert in enumerate(resident):
            del expert.up_proj._parameters["weight"]
            expert.up_proj.weight = up_view[expert_id]
            del expert.down_proj._parameters["weight"]
            expert.down_proj.weight = down_view[expert_id]
            if gate_view is not None:
                del expert.gate_proj._parameters["weight"]
                expert.gate_proj.weight = gate_view[expert_id]

        def _logical_state_dict_hook(
            module,
            state_dict,
            prefix,
            _local_metadata,
            _up_shape=up_shape,
            _down_shape=down_shape,
            _gate_shape=(gate_shape if gate is not None else None),
        ):
            stack_prefix = f"{prefix}experts."
            stacked_up_key = f"{stack_prefix}_mesh_stacked_up_weight"
            stacked_down_key = f"{stack_prefix}_mesh_stacked_down_weight"
            stacked_gate_key = f"{stack_prefix}_mesh_stacked_gate_weight"
            stacked_up_value = state_dict.pop(stacked_up_key)
            stacked_down_value = state_dict.pop(stacked_down_key)
            stacked_gate_value = state_dict.pop(stacked_gate_key, None)
            for expert_id in range(len(module.experts)):
                state_dict[
                    f"{stack_prefix}{expert_id}.up_proj.weight"
                ] = stacked_up_value.view(len(module.experts), *_up_shape)[expert_id]
                state_dict[
                    f"{stack_prefix}{expert_id}.down_proj.weight"
                ] = stacked_down_value.view(len(module.experts), *_down_shape)[expert_id]
                if stacked_gate_value is not None:
                    assert _gate_shape is not None
                    state_dict[
                        f"{stack_prefix}{expert_id}.gate_proj.weight"
                    ] = stacked_gate_value.view(
                        len(module.experts), *_gate_shape
                    )[expert_id]

        def _logical_load_state_dict_hook(
            module,
            state_dict,
            prefix,
            _local_metadata,
            _strict,
            _missing_keys,
            _unexpected_keys,
            _error_messages,
            _up_shape=up_shape,
            _down_shape=down_shape,
            _gate_shape=(gate_shape if gate is not None else None),
        ):
            stack_prefix = f"{prefix}experts."
            stacked_up_key = f"{stack_prefix}_mesh_stacked_up_weight"
            stacked_down_key = f"{stack_prefix}_mesh_stacked_down_weight"
            stacked_gate_key = f"{stack_prefix}_mesh_stacked_gate_weight"
            if stacked_up_key not in state_dict:
                up_keys = [
                    f"{stack_prefix}{expert_id}.up_proj.weight"
                    for expert_id in range(len(module.experts))
                ]
                if all(key in state_dict for key in up_keys):
                    state_dict[stacked_up_key] = torch.stack(
                        [state_dict.pop(key) for key in up_keys]
                    ).reshape(len(module.experts) * _up_shape[0], _up_shape[1])
            if stacked_down_key not in state_dict:
                down_keys = [
                    f"{stack_prefix}{expert_id}.down_proj.weight"
                    for expert_id in range(len(module.experts))
                ]
                if all(key in state_dict for key in down_keys):
                    state_dict[stacked_down_key] = torch.stack(
                        [state_dict.pop(key) for key in down_keys]
                    ).reshape(
                        len(module.experts) * _down_shape[0],
                        _down_shape[1],
                    )
            if _gate_shape is not None and stacked_gate_key not in state_dict:
                gate_keys = [
                    f"{stack_prefix}{expert_id}.gate_proj.weight"
                    for expert_id in range(len(module.experts))
                ]
                if all(key in state_dict for key in gate_keys):
                    state_dict[stacked_gate_key] = torch.stack(
                        [state_dict.pop(key) for key in gate_keys]
                    ).reshape(
                        len(module.experts) * _gate_shape[0],
                        _gate_shape[1],
                    )

        layer.register_state_dict_post_hook(_logical_state_dict_hook)
        layer.register_load_state_dict_pre_hook(_logical_load_state_dict_hook)
        installed.extend((up, down))
        if gate is not None:
            installed.append(gate)
    if not installed:
        raise ValueError("no eligible routed experts for stacked Parameters")
    return tuple(installed)


def _build_bmm_layout(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    n_experts: int,
    m_align: int = 16,
):
    """Sort tokens by expert, filter active, pad for tensor-core alignment.

    Only processes experts with tokens assigned (critical for 256 experts with
    top-16 routing where many experts may get 0 tokens).

    Returns:
        None if no tokens assigned, otherwise tuple of:
        - sorted_input: (total_padded, d) padded input in expert-sorted order
        - active_expert_ids: (E_active,) expert indices with >0 tokens
        - expert_offsets: (E_active,) start offset in sorted_input per active expert
        - expert_real_counts: (E_active,) real (unpadded) token count per active expert
        - sorted_token_ids: (total_real,) original token IDs in sorted order
        - sorted_weights: (total_real,) routing weights in sorted order
        - orig_flat_idx: (total_real,) original flat index for routing weight grad
        - sorted_expert_ids: (total_real,) expert ID for each compact row
        - total_padded: total rows including padding
    """
    n_tokens, d_model = expert_input.shape
    device = expert_input.device

    # Expand top-k assignments
    flat_indices = indices.reshape(-1)
    flat_weights = weights.reshape(-1)
    if flat_indices.numel() == 0:
        return None

    flat_token_ids = (
        torch.arange(n_tokens, device=device).unsqueeze(1).expand_as(indices).reshape(-1)
    )

    # Sort by expert index
    sort_order = flat_indices.argsort(stable=True)
    sorted_expert_ids = flat_indices[sort_order]
    sorted_token_ids = flat_token_ids[sort_order]
    sorted_weights = flat_weights[sort_order]

    # Count tokens per expert
    expert_counts = torch.bincount(sorted_expert_ids.int(), minlength=n_experts).to(torch.int64)

    # Filter to active experts only
    active_mask = expert_counts > 0
    active_expert_ids = active_mask.nonzero(as_tuple=True)[0]
    active_counts = expert_counts[active_expert_ids]

    # Native grouped kernels accept compact variable-length groups. Keep their
    # rows contiguous so every output row is owned by CUTLASS and no padding
    # needs to be quantized or initialized.
    if m_align <= 1:
        offsets = active_counts.cumsum(0) - active_counts
        total_real = int(sorted_token_ids.numel())
        return (
            expert_input.index_select(0, sorted_token_ids).contiguous(),
            active_expert_ids,
            offsets,
            active_counts,
            sorted_token_ids,
            sorted_weights,
            sort_order,
            sorted_expert_ids,
            total_real,
        )

    # Compute padded sizes (align to m_align for tensor cores)
    padded_counts = ((active_counts + m_align - 1) // m_align) * m_align
    total_padded = int(padded_counts.sum())

    # Build offset arrays
    offsets = padded_counts.cumsum(0) - padded_counts

    # Build sorted_input with padding
    sorted_input = torch.zeros(total_padded, d_model, dtype=expert_input.dtype, device=device)

    # Map every real assignment directly to its padded destination row. This
    # keeps layout construction on-device instead of synchronizing once per
    # active expert through Tensor.item().
    source_offsets = expert_counts.cumsum(0) - expert_counts
    within_expert = torch.arange(
        sorted_expert_ids.numel(), dtype=torch.int64, device=device
    ) - source_offsets.index_select(0, sorted_expert_ids)
    padded_offsets_by_expert = torch.zeros(
        n_experts, dtype=torch.int64, device=device
    )
    padded_offsets_by_expert.index_copy_(0, active_expert_ids, offsets)
    destination_rows = (
        padded_offsets_by_expert.index_select(0, sorted_expert_ids) + within_expert
    )
    sorted_input.index_copy_(
        0,
        destination_rows,
        expert_input.index_select(0, sorted_token_ids),
    )

    return (
        sorted_input,
        active_expert_ids,
        offsets,
        active_counts,
        sorted_token_ids,
        sorted_weights,
        sort_order,  # orig_flat_idx for routing weight grad
        sorted_expert_ids,
        total_padded,
    )


_CUTLASS_UNIT_SCALE_CACHE: dict[
    tuple[str, int, int], torch.Tensor
] = {}


def _cutlass_unit_weight_scales(
    *,
    n: int,
    k: int,
    device: torch.device,
) -> torch.Tensor:
    key = (str(device), int(n), int(k))
    cached = _CUTLASS_UNIT_SCALE_CACHE.get(key)
    if cached is None:
        from mesh.participant.backends.spark_native.graph.cutlass_grouped_expert import unit_mxfp4_weight_scales

        cached = unit_mxfp4_weight_scales(n, k, device=device)
        _CUTLASS_UNIT_SCALE_CACHE[key] = cached
    return cached


def _packed_fp4_grouped_linear(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    proven_max_rows_per_group: int,
    zero_unwritten_rows: bool = True,
    relu2: bool = False,
    relu2_grad_gate: torch.Tensor | None = None,
    materialized_transform_out: torch.Tensor | None = None,
    row_group_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    from mesh.participant.backends.spark_native.graph.cutlass_grouped_expert import grouped_mxfp8_fp4_forward

    k = int(x.shape[1])
    # Sparse NVFP4 execution (cuSPARSELt 2:4-pair path): sound only when
    # MESH_TERNARY_24=1 keeps the stacks pair-sparse-legal (illegal
    # patterns are SILENTLY clipped by compression). The relu2-fused down
    # projection stays on the dense kernel — the sparse path has no fused
    # epilogue yet, and the caller computes h explicitly on that branch.
    if (
        os.environ.get("MESH_SPARSE_FP4", "0") == "1"
        and os.environ.get("MESH_TERNARY_24", "0") == "1"
        and not relu2
        and materialized_transform_out is None
        and not getattr(packed_weights, "_mesh_transposed_stack", False)
    ):
        from mesh.participant.backends.spark_native.graph.sparse_fp4_expert import sparse_fp4_grouped_linear

        return sparse_fp4_grouped_linear(
            x,
            packed_weights,
            alphas,
            offsets,
            counts,
            output_features=output_features,
        )
    return grouped_mxfp8_fp4_forward(
        x.contiguous(),
        packed_weights,
        alphas,
        offsets,
        counts,
        output_features=output_features,
        max_rows_per_group=int(
            os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")
        ),
        weight_scales=_cutlass_unit_weight_scales(
            n=output_features,
            k=k,
            device=x.device,
        ),
        proven_max_rows_per_group=proven_max_rows_per_group,
        relu2=relu2,
        relu2_grad_gate=relu2_grad_gate,
        materialized_transform_out=materialized_transform_out,
        row_group_ids=row_group_ids,
        # The DDP layout pads each active expert independently. CUTLASS writes
        # only counted rows, but grouped wgrad consumes the complete padded
        # tensor. Zero those gaps so 0 * an uninitialized Inf cannot create a
        # NaN. Compact C8 calls use the default false path and avoid this fill.
        zero_unwritten_rows=zero_unwritten_rows,
    )


def _native_dgrad_backward(
    ctx,
    grad_output,
    expert_input,
    indices,
    active_expert_ids,
    offsets,
    active_counts,
    sorted_token_ids,
    sorted_weights,
    sort_order,
):
    """Task #19: native expert dgrad — dx = g @ (alpha*T)^T via the grouped
    exact-ternary kernel, on the padded expert-sorted layout (no host loops,
    no per-chunk padding rebuilds).

    Native: recompute (up_pre, h, y) + dgrad (dh, dx) = 6 grouped GEMMs.
    Kept on bmm: the two wgrad reductions (grouped varlen wgrad is a separate
    kernel task) — but they now consume the natively-computed activations, so
    the old per-chunk forward recompute disappears entirely.
    """
    from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
        build_group_tile_map,
        grouped_ternary_gemm,
    )

    device = grad_output.device
    n_tokens = ctx._n_tokens
    d_model = ctx._d_model
    n_experts = ctx._n_experts
    intermediate_size = ctx._intermediate_size
    ternary_cache = ctx._ternary_cache
    assert ternary_cache is not None
    cache = ternary_cache
    t_up = cache.t_up
    a_up = cache.a_up
    t_dn = cache.t_down
    a_dn = cache.a_down
    t_gate = cache.t_gate
    a_gate = cache.a_gate
    t_up_t = cache.t_up_t
    t_dn_t = cache.t_down_t
    t_gate_t = cache.t_gate_t
    use_swiglu = t_gate is not None
    total_padded = ctx._total_padded
    packed_fp4 = (
        ctx._native_format == "packed_fp4"
        and _MOE_TERNARY_DGRAD_NATIVE == "packed_fp4"
    )

    fuse_relu2_quant = (
        packed_fp4
        and not use_swiglu
        and _MOE_FUSED_RELU2_QUANT
    )
    if use_swiglu:
        assert a_gate is not None

    if packed_fp4:
        # CUTLASS consumes offsets/counts directly. Building the legacy tile
        # map would add a device-to-host synchronization to every projection.
        te = tr0 = trr = None
        ntiles = 0
        sorted_group_ids = (
            indices.reshape(-1)
            .index_select(0, sort_order)
            .to(dtype=torch.long)
            .contiguous()
        )
    else:
        sorted_group_ids = None
        te, tr0, trr, ntiles = build_group_tile_map(
            offsets,
            active_counts,
            active_expert_ids,
            block_m=64,
        )
    n_real = int(sorted_token_ids.numel())
    compact_layout = bool(ctx._compact_layout)
    fused_compact_routing = (
        compact_layout
        and os.environ.get(
            "MESH_MOE_FUSED_COMPACT_ROUTING",
            "1",
        )
        == "1"
    )
    deterministic_compact_routing = (
        compact_layout
        and os.environ.get(
            "MESH_MOE_DETERMINISTIC_COMPACT_ROUTING",
            "1",
        )
        == "1"
    )
    real_rows = None
    if not compact_layout:
        real_rows = torch.repeat_interleave(offsets, active_counts) + (
            torch.arange(n_real, device=device)
            - torch.repeat_interleave(
                torch.cumsum(active_counts, 0) - active_counts,
                active_counts,
            )
        )

    in_dt = expert_input.dtype
    if compact_layout:
        sorted_x = expert_input.index_select(0, sorted_token_ids).contiguous()
    else:
        assert real_rows is not None
        sorted_x = torch.zeros(total_padded, d_model, dtype=in_dt, device=device)
        sorted_x[real_rows] = expert_input[sorted_token_ids].to(in_dt)

    # Recompute forward on the native path (same math the fwd used).
    if packed_fp4:
        assert cache.fp4_up is not None
        up_pre = _packed_fp4_grouped_linear(
            sorted_x,
            cache.fp4_up,
            a_up,
            offsets,
            active_counts,
            output_features=intermediate_size,
            proven_max_rows_per_group=n_tokens,
            zero_unwritten_rows=not ctx._compact_layout,
            row_group_ids=sorted_group_ids,
        )
    else:
        up_pre = grouped_ternary_gemm(
            sorted_x.contiguous(), t_up, a_up, te, tr0, trr, ntiles
        )
    if use_swiglu:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_swiglu_forward

        assert t_gate is not None and a_gate is not None
        if packed_fp4:
            assert cache.fp4_gate is not None
            gate_pre = _packed_fp4_grouped_linear(
                sorted_x,
                cache.fp4_gate,
                a_gate,
                offsets,
                active_counts,
                output_features=intermediate_size,
                proven_max_rows_per_group=n_tokens,
                zero_unwritten_rows=not ctx._compact_layout,
                row_group_ids=sorted_group_ids,
            )
        else:
            gate_pre = grouped_ternary_gemm(
                sorted_x.contiguous(),
                t_gate,
                a_gate,
                te,
                tr0,
                trr,
                ntiles,
            )
        h = fused_swiglu_forward(up_pre, gate_pre)
    else:
        gate_pre = None
        h = torch.empty_like(up_pre) if fuse_relu2_quant else _relu2_forward(up_pre)
    if packed_fp4:
        assert cache.fp4_down is not None
        y = _packed_fp4_grouped_linear(
            up_pre if fuse_relu2_quant else h,
            cache.fp4_down,
            a_dn,
            offsets,
            active_counts,
            output_features=d_model,
            proven_max_rows_per_group=n_tokens,
            zero_unwritten_rows=not ctx._compact_layout,
            relu2=fuse_relu2_quant,
            materialized_transform_out=h if fuse_relu2_quant else None,
            row_group_ids=sorted_group_ids,
        )
    else:
        y = grouped_ternary_gemm(
            h.contiguous(), t_dn, a_dn, te, tr0, trr, ntiles
        )
    _assert_finite(
        "backward_recompute_hidden",
        sorted_input=sorted_x,
        up_pre=up_pre,
        gate_pre=gate_pre,
        hidden=h,
    )
    _assert_finite("backward_recompute_output", output=y)

    if fused_compact_routing:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_route_backward

        # The unweighted output is dead after the router dot product. Reuse
        # its allocation for dY instead of materializing another full
        # assignment tensor.
        dy, grad_flat_weights = fused_route_backward(
            grad_output,
            y,
            sorted_token_ids,
            sorted_weights,
            sort_order,
            output=y,
        )
        grad_weights = grad_flat_weights.reshape(ctx._indices_shape).to(
            ctx._weights_dtype
        )
    else:
        if real_rows is None:
            real_rows = torch.arange(n_real, device=device)
        # Routing-weight grad: dot of UNWEIGHTED expert output with grad_output.
        go_real = grad_output[sorted_token_ids]
        gw = (go_real.float() * y[real_rows].float()).sum(dim=-1)
        n_flat = ctx._indices_shape[0] * ctx._indices_shape[1]
        grad_flat_weights = torch.zeros(
            n_flat,
            dtype=torch.float32,
            device=device,
        )
        grad_flat_weights.index_add_(0, sort_order, gw)
        grad_weights = grad_flat_weights.reshape(ctx._indices_shape).to(
            ctx._weights_dtype
        )

        # dy on the padded layout (router-weighted).
        dy = torch.zeros(total_padded, d_model, dtype=in_dt, device=device)
        dy[real_rows] = (
            go_real * sorted_weights.unsqueeze(1).to(go_real.dtype)
        ).to(in_dt)

    # dgrad: dh = dy @ (a_dn T_dn); dx = g_up @ (a_up T_up) — the same kernel
    # fed the transposed int8 stacks ((a T^T)^T = a T).
    if packed_fp4:
        assert cache.fp4_down_t is not None
        dh = _packed_fp4_grouped_linear(
            dy,
            cache.fp4_down_t,
            a_dn,
            offsets,
            active_counts,
            output_features=intermediate_size,
            proven_max_rows_per_group=n_tokens,
            zero_unwritten_rows=not ctx._compact_layout,
            row_group_ids=sorted_group_ids,
        )
    else:
        dh = grouped_ternary_gemm(
            dy.contiguous(), t_dn_t, a_dn, te, tr0, trr, ntiles
        )
    _assert_finite("backward_hidden_vjp", output_covector=dy, hidden_covector=dh)
    if use_swiglu:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_swiglu_backward

        assert (
            gate_pre is not None
            and t_gate is not None
            and a_gate is not None
            and t_gate_t is not None
        )
        g_up, g_gate = fused_swiglu_backward(dh, up_pre, gate_pre)
        if packed_fp4:
            assert cache.fp4_up_t is not None and cache.fp4_gate_t is not None
            dx = _packed_fp4_grouped_linear(
                g_up.to(in_dt),
                cache.fp4_up_t,
                a_up,
                offsets,
                active_counts,
                output_features=d_model,
                proven_max_rows_per_group=n_tokens,
                zero_unwritten_rows=not ctx._compact_layout,
                row_group_ids=sorted_group_ids,
            )
            dx.add_(
                _packed_fp4_grouped_linear(
                    g_gate.to(in_dt),
                    cache.fp4_gate_t,
                    a_gate,
                    offsets,
                    active_counts,
                    output_features=d_model,
                    proven_max_rows_per_group=n_tokens,
                    zero_unwritten_rows=not ctx._compact_layout,
                    row_group_ids=sorted_group_ids,
                )
            )
        else:
            dx = grouped_ternary_gemm(
                g_up.to(in_dt).contiguous(),
                t_up_t,
                a_up,
                te,
                tr0,
                trr,
                ntiles,
            )
            dx.add_(
                grouped_ternary_gemm(
                    g_gate.to(in_dt).contiguous(),
                    t_gate_t,
                    a_gate,
                    te,
                    tr0,
                    trr,
                    ntiles,
                )
            )
    else:
        fuse_relu2_grad_quant = (
            packed_fp4 and _MOE_FUSED_RELU2_GRAD_QUANT
        )
        g_up = (
            torch.empty_like(dh)
            if fuse_relu2_grad_quant
            else _relu2_grad(dh, up_pre)
        )
        g_gate = None
        if packed_fp4:
            assert cache.fp4_up_t is not None
            dx = _packed_fp4_grouped_linear(
                dh if fuse_relu2_grad_quant else g_up.to(in_dt),
                cache.fp4_up_t,
                a_up,
                offsets,
                active_counts,
                output_features=d_model,
                proven_max_rows_per_group=n_tokens,
                zero_unwritten_rows=not ctx._compact_layout,
                relu2_grad_gate=up_pre if fuse_relu2_grad_quant else None,
                materialized_transform_out=(
                    g_up if fuse_relu2_grad_quant else None
                ),
                row_group_ids=sorted_group_ids,
            )
        else:
            dx = grouped_ternary_gemm(
                g_up.to(in_dt).contiguous(),
                t_up_t,
                a_up,
                te,
                tr0,
                trr,
                ntiles,
            )
    _assert_finite(
        "backward_input_vjp",
        up_covector=g_up,
        gate_covector=g_gate,
        input_covector=dx,
    )

    grad_expert_input = torch.zeros(
        n_tokens,
        d_model,
        dtype=ctx._input_dtype,
        device=device,
    )
    if deterministic_compact_routing:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
            deterministic_topk_route_reduce,
        )

        deterministic_topk_route_reduce(
            dx,
            sort_order,
            n_tokens,
            int(ctx._indices_shape[1]),
            accumulate_fp32=(
                os.environ.get(
                    "MESH_MOE_ROUTE_ACCUM_FP32",
                    "1",
                )
                == "1"
            ),
            output=grad_expert_input,
        )
    elif fused_compact_routing:
        from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
            build_group_tile_direct,
            grouped_scatter,
            grouped_tile_config,
        )

        direct_map = build_group_tile_direct(
            offsets,
            active_counts,
            active_expert_ids,
            total_rows=n_real,
            block_m=grouped_tile_config()[0],
        )
        grouped_scatter(
            dx,
            grad_expert_input,
            sorted_token_ids,
            direct_map[:4],
            direct_map[4],
        )
    else:
        assert real_rows is not None
        grad_expert_input.index_add_(
            0,
            sorted_token_ids,
            dx[real_rows].to(ctx._input_dtype),
        )

    # wgrad on batched bmm over the padded 3D views, consuming the natively-
    # computed activations.  Replaces the per-expert sliced-GEMM loop (~88 x 2
    # launches per layer per micro — the 22k-launches/step hotspot) with 2
    # chunked bmms + 4 scatters per layer; padding rows are zero, so results
    # match the old loop within bf16 accumulate order.
    from mesh.model.moe_offload import _Padded3D, batched_padded_wgrads

    grad_all_up = torch.zeros(
        n_experts, intermediate_size, d_model, dtype=torch.bfloat16, device=device
    )
    grad_all_down = torch.zeros(
        n_experts, d_model, intermediate_size, dtype=torch.bfloat16, device=device
    )
    triton_wgrad = (
        os.environ.get("MESH_OFFLOAD_TRITON_WGRAD", "0") == "1"
        and dy.is_cuda
    )
    if triton_wgrad and g_gate is None:
        pad3 = None
    else:
        if real_rows is None:
            real_rows = torch.arange(n_real, device=device)
        pad3 = _Padded3D(
            offsets,
            active_counts,
            real_rows,
            total_padded,
            device,
        )
    dW_up, dW_dn = batched_padded_wgrads(
        dy,
        h,
        g_up.to(dy.dtype),
        sorted_x,
        pad3,
        offsets=offsets,
        counts=active_counts,
    )
    grad_all_up.index_copy_(0, active_expert_ids, dW_up)
    grad_all_down.index_copy_(0, active_expert_ids, dW_dn)
    if g_gate is not None:
        grad_all_gate = torch.zeros_like(grad_all_up)
        gate_3d = pad3.to3d(g_gate.to(torch.bfloat16))
        x_3d = pad3.to3d(sorted_x.to(torch.bfloat16))
        dW_gate = torch.bmm(gate_3d.transpose(1, 2), x_3d)
        grad_all_gate.index_copy_(0, active_expert_ids, dW_gate)
    else:
        grad_all_gate = None
    _assert_finite(
        "backward_weight_grad",
        up=grad_all_up,
        down=grad_all_down,
        gate=grad_all_gate,
    )

    return (
        grad_expert_input,
        grad_weights,
        None,
        grad_all_up.to(ctx._expert_w_dtype),
        grad_all_down.to(ctx._expert_w_dtype),
        (
            grad_all_gate.to(ctx._expert_w_dtype)
            if grad_all_gate is not None
            else None
        ),
        None,
        None,
        None,
    )


class _GroupedBMMMoEFn(torch.autograd.Function):
    """Autograd function for chunked BMM MoE dispatch with weight gradients.

    Takes stacked tensor weights as explicit inputs (not expert ModuleList)
    so autograd can flow gradients back to them. Forward and backward process
    experts in chunks of chunk_size to bound temporary memory.
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,  # (n_tokens, d_model), requires_grad
        weights,  # (n_tokens, top_k), requires_grad (router weights)
        indices,  # (n_tokens, top_k), no grad
        all_up_w,  # (E, intermediate, d_model), requires_grad
        all_down_w,  # (E, d_model, intermediate), requires_grad
        all_gate_w,  # optional (E, intermediate, d_model), requires_grad
        ternary_cache,  # optional detached (codes, scales) tuple
        n_experts,  # int
        chunk_size,  # int
    ):
        n_tokens, d_model = expert_input.shape
        device = expert_input.device
        if all_up_w is None:
            if ternary_cache is None:
                raise ValueError("master stacks are required without ternary cache")
            t_up, _a_up, _t_down, _a_down, t_gate, _a_gate, *_ = ternary_cache
            intermediate_size = int(t_up.shape[1])
            use_swiglu = t_gate is not None
            expert_w_dtype = ctx._parameter_dtype
        else:
            intermediate_size = int(all_up_w.shape[1])
            use_swiglu = all_gate_w is not None
            expert_w_dtype = all_up_w.dtype

        compact_layout = (
            ternary_cache is not None
            and _MOE_TERNARY_NATIVE == "packed_fp4"
            and expert_input.is_cuda
            and d_model % 32 == 0
            and intermediate_size % 32 == 0
        )
        layout = _build_bmm_layout(
            expert_input,
            indices,
            weights,
            n_experts,
            m_align=1 if compact_layout else 16,
        )
        if layout is None:
            ctx._zero = True
            ctx._n_tokens = n_tokens
            ctx._d_model = d_model
            ctx._indices_shape = indices.shape
            ctx._input_dtype = expert_input.dtype
            ctx._weights_dtype = weights.dtype
            ctx._expert_w_dtype = expert_w_dtype
            ctx._n_experts = n_experts
            ctx._intermediate_size = intermediate_size
            ctx._use_swiglu = use_swiglu
            return torch.zeros(n_tokens, d_model, dtype=expert_input.dtype, device=device)

        (
            sorted_input,
            active_expert_ids,
            offsets,
            active_counts,
            sorted_token_ids,
            sorted_weights,
            sort_order,
            sorted_group_ids,
            total_padded,
        ) = layout
        ctx._zero = False

        n_active = active_expert_ids.shape[0]
        output = torch.zeros(n_tokens, d_model, dtype=expert_input.dtype, device=device)

        if (
            ternary_cache is not None
            and
            _MOE_TERNARY_NATIVE in {"fp8", "packed_fp4"}
            and expert_input.is_cuda
            and d_model % 32 == 0
            and intermediate_size % 32 == 0
        ):
            from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
                build_group_tile_map,
                grouped_ternary_gemm,
            )

            cache = ternary_cache
            t_up = cache.t_up
            a_up = cache.a_up
            t_dn = cache.t_down
            a_dn = cache.a_down
            t_gate = cache.t_gate
            a_gate = cache.a_gate
            packed_fp4 = (
                _MOE_TERNARY_NATIVE == "packed_fp4"
                and int(active_expert_ids.shape[0]) == int(n_experts)
            )
            fuse_relu2_quant = (
                packed_fp4
                and not use_swiglu
                and _MOE_FUSED_RELU2_QUANT
            )
            if use_swiglu:
                assert t_gate is not None and a_gate is not None
            if packed_fp4:
                # CUTLASS consumes offsets/counts directly. Avoid the legacy
                # tile-map host synchronization on this hot path.
                te = tr0 = trr = None
                ntiles = 0
            else:
                te, tr0, trr, ntiles = build_group_tile_map(
                    offsets,
                    active_counts,
                    active_expert_ids,
                    block_m=64,
                )
            if packed_fp4:
                assert cache.fp4_up is not None
                up_pre = _packed_fp4_grouped_linear(
                    sorted_input,
                    cache.fp4_up,
                    a_up,
                    offsets,
                    active_counts,
                    output_features=intermediate_size,
                    proven_max_rows_per_group=n_tokens,
                    zero_unwritten_rows=not compact_layout,
                    row_group_ids=sorted_group_ids,
                )
            else:
                up_pre = grouped_ternary_gemm(
                    sorted_input.contiguous(),
                    t_up,
                    a_up,
                    te,
                    tr0,
                    trr,
                    ntiles,
                )
            if use_swiglu:
                from mesh.participant.backends.spark_native.graph.triton_ternary_native import fused_swiglu_forward

                assert t_gate is not None and a_gate is not None
                if packed_fp4:
                    assert cache.fp4_gate is not None
                    gate_pre = _packed_fp4_grouped_linear(
                        sorted_input,
                        cache.fp4_gate,
                        a_gate,
                        offsets,
                        active_counts,
                        output_features=intermediate_size,
                        proven_max_rows_per_group=n_tokens,
                        zero_unwritten_rows=not compact_layout,
                        row_group_ids=sorted_group_ids,
                    )
                else:
                    gate_pre = grouped_ternary_gemm(
                        sorted_input.contiguous(),
                        t_gate,
                        a_gate,
                        te,
                        tr0,
                        trr,
                        ntiles,
                    )
                h = fused_swiglu_forward(up_pre, gate_pre)
            else:
                h = None if fuse_relu2_quant else _relu2_forward(up_pre)
            if packed_fp4:
                assert cache.fp4_down is not None
                y_sorted = _packed_fp4_grouped_linear(
                    up_pre if fuse_relu2_quant else h,
                    cache.fp4_down,
                    a_dn,
                    offsets,
                    active_counts,
                    output_features=d_model,
                    proven_max_rows_per_group=n_tokens,
                    zero_unwritten_rows=not compact_layout,
                    relu2=fuse_relu2_quant,
                    row_group_ids=sorted_group_ids,
                )
            else:
                assert h is not None
                y_sorted = grouped_ternary_gemm(
                    h.contiguous(), t_dn, a_dn, te, tr0, trr, ntiles
                )
            _assert_finite(
                "forward_hidden",
                sorted_input=sorted_input,
                up_pre=up_pre,
                gate_pre=gate_pre if use_swiglu else None,
                hidden=h,
            )
            _assert_finite("forward_output", output=y_sorted)
            fused_compact_routing = (
                compact_layout
                and os.environ.get(
                    "MESH_MOE_FUSED_COMPACT_ROUTING",
                    "1",
                )
                == "1"
            )
            deterministic_compact_routing = (
                compact_layout
                and os.environ.get(
                    "MESH_MOE_DETERMINISTIC_COMPACT_ROUTING",
                    "1",
                )
                == "1"
            )
            if deterministic_compact_routing:
                from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
                    deterministic_topk_route_reduce,
                )

                deterministic_topk_route_reduce(
                    y_sorted,
                    sort_order,
                    n_tokens,
                    int(indices.shape[1]),
                    weights=weights.reshape(-1),
                    accumulate_fp32=(
                        os.environ.get(
                            "MESH_MOE_ROUTE_ACCUM_FP32",
                            "1",
                        )
                        == "1"
                    ),
                    output=output,
                )
            elif fused_compact_routing:
                from mesh.participant.backends.spark_native.graph.triton_ternary_native import (
                    build_group_tile_direct,
                    grouped_scatter,
                    grouped_tile_config,
                )

                direct_map = build_group_tile_direct(
                    offsets,
                    active_counts,
                    active_expert_ids,
                    total_rows=int(sorted_token_ids.numel()),
                    block_m=grouped_tile_config()[0],
                )
                grouped_scatter(
                    y_sorted,
                    output,
                    sorted_token_ids,
                    direct_map[:4],
                    direct_map[4],
                    scatter_weights=sorted_weights,
                )
            else:
                # Padded fallbacks still need the explicit real-row gather.
                real_rows = torch.repeat_interleave(offsets, active_counts) + (
                    torch.arange(sorted_token_ids.numel(), device=device)
                    - torch.repeat_interleave(
                        torch.cumsum(active_counts, 0) - active_counts,
                        active_counts,
                    )
                )
                weighted = y_sorted[real_rows] * sorted_weights.unsqueeze(1).to(
                    y_sorted.dtype
                )
                output.index_add_(
                    0,
                    sorted_token_ids,
                    weighted.to(output.dtype),
                )

            ctx.save_for_backward(
                expert_input,
                indices,
                weights,
                active_expert_ids,
                offsets,
                active_counts,
                sorted_token_ids,
                sorted_weights,
                sort_order,
            )
            ctx._all_up_w = None
            ctx._all_down_w = None
            ctx._all_gate_w = None
            ctx._ternary_cache = ternary_cache
            ctx._n_tokens = n_tokens
            ctx._d_model = d_model
            ctx._indices_shape = indices.shape
            ctx._input_dtype = expert_input.dtype
            ctx._weights_dtype = weights.dtype
            ctx._expert_w_dtype = expert_w_dtype
            ctx._n_experts = n_experts
            ctx._intermediate_size = intermediate_size
            ctx._chunk_size = chunk_size
            ctx._total_padded = total_padded
            ctx._use_swiglu = use_swiglu
            ctx._native_format = "packed_fp4" if packed_fp4 else "fp8"
            ctx._compact_layout = compact_layout
            return output

        if ternary_cache is not None:
            t_up, a_up, t_down, a_down, t_gate, a_gate, *_ = ternary_cache
            assert all_up_w is not None and all_down_w is not None
            all_up_exec = t_up.to(all_up_w.dtype) * a_up.to(all_up_w.dtype).view(
                -1, 1, 1
            )
            all_down_exec = t_down.to(all_down_w.dtype) * a_down.to(
                all_down_w.dtype
            ).view(-1, 1, 1)
            all_gate_exec = (
                t_gate.to(all_gate_w.dtype)
                * a_gate.to(all_gate_w.dtype).view(-1, 1, 1)
                if all_gate_w is not None
                and t_gate is not None
                and a_gate is not None
                else None
            )
        else:
            all_up_exec = all_up_w
            all_down_exec = all_down_w
            all_gate_exec = all_gate_w

        # Process in chunks of chunk_size active experts
        for chunk_start in range(0, n_active, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_active)
            c_eids = active_expert_ids[chunk_start:chunk_end]
            c_offsets = offsets[chunk_start:chunk_end]
            c_counts = active_counts[chunk_start:chunk_end]
            n_chunk = chunk_end - chunk_start

            # Determine max padded size for this chunk
            c_padded = torch.tensor(
                [((c.item() + 15) // 16) * 16 for c in c_counts],
                dtype=torch.int64,
                device=device,
            )
            max_M = c_padded.max().item()

            # Gather chunk inputs into (n_chunk, max_M, d)
            padded_x = torch.zeros(n_chunk, max_M, d_model, dtype=expert_input.dtype, device=device)
            for i in range(n_chunk):
                count = c_counts[i].item()
                off = c_offsets[i].item()
                padded_x[i, :count] = sorted_input[off : off + count]

            # Gather weights for this chunk, cast to input dtype for bmm
            chunk_up = all_up_exec[c_eids].to(
                expert_input.dtype
            )  # (n_chunk, intermediate, d_model)
            chunk_down = all_down_exec[c_eids].to(
                expert_input.dtype
            )  # (n_chunk, d_model, intermediate)
            chunk_gate = (
                all_gate_exec[c_eids].to(expert_input.dtype)
                if all_gate_exec is not None
                else None
            )

            # Forward: x @ up^T -> activation -> @ down^T.
            up_pre = torch.bmm(
                padded_x, chunk_up.transpose(-1, -2)
            )  # (n_chunk, max_M, intermediate)
            if chunk_gate is not None:
                gate_pre = torch.bmm(padded_x, chunk_gate.transpose(-1, -2))
                h = torch.nn.functional.silu(gate_pre) * up_pre
            else:
                h = _relu2_forward(up_pre)
            padded_out = torch.bmm(h, chunk_down.transpose(-1, -2))  # (n_chunk, max_M, d_model)

            # Scatter weighted outputs back to token positions
            # Compute source offset into sorted_token_ids for this chunk
            src_offsets_chunk = torch.zeros(n_chunk, dtype=torch.int64, device=device)
            if chunk_start > 0:
                src_offsets_chunk[0] = active_counts[:chunk_start].sum()
            if n_chunk > 1:
                src_offsets_chunk[1:] = src_offsets_chunk[0] + c_counts[:-1].cumsum(0)

            for i in range(n_chunk):
                count = c_counts[i].item()
                src_off = src_offsets_chunk[i].item()
                tids = sorted_token_ids[src_off : src_off + count]
                wts = sorted_weights[src_off : src_off + count]
                out_i = padded_out[i, :count]
                weighted = out_i * wts.unsqueeze(1).to(out_i.dtype)
                output.index_add_(0, tids, weighted)

        # Save for backward — layout metadata + expert_input for recompute
        ctx.save_for_backward(
            expert_input,
            indices,
            weights,
            active_expert_ids,
            offsets,
            active_counts,
            sorted_token_ids,
            sorted_weights,
            sort_order,
        )
        # Weight tensors saved as ctx attrs (not in save_for_backward to avoid
        # double-counting in memory tracking, and because they're parameter tensors
        # whose lifetime is already managed by the optimizer).
        ctx._all_up_w = all_up_exec.detach()
        ctx._all_down_w = all_down_exec.detach()
        ctx._all_gate_w = (
            all_gate_exec.detach() if all_gate_exec is not None else None
        )
        ctx._ternary_cache = ternary_cache
        ctx._n_tokens = n_tokens
        ctx._d_model = d_model
        ctx._indices_shape = indices.shape
        ctx._input_dtype = expert_input.dtype
        ctx._weights_dtype = weights.dtype
        ctx._expert_w_dtype = expert_w_dtype
        ctx._n_experts = n_experts
        ctx._intermediate_size = intermediate_size
        ctx._chunk_size = chunk_size
        ctx._total_padded = total_padded
        ctx._use_swiglu = use_swiglu

        return output

    @staticmethod
    def backward(ctx, grad_output):
        if ctx._zero:
            n = ctx._n_tokens
            d = ctx._d_model
            E = ctx._n_experts
            inter = ctx._intermediate_size
            dev = grad_output.device
            wd = ctx._expert_w_dtype
            return (
                torch.zeros(n, d, dtype=ctx._input_dtype, device=dev),
                torch.zeros(ctx._indices_shape, dtype=ctx._weights_dtype, device=dev),
                None,
                torch.zeros(E, inter, d, dtype=wd, device=dev),
                torch.zeros(E, d, inter, dtype=wd, device=dev),
                (
                    torch.zeros(E, inter, d, dtype=wd, device=dev)
                    if ctx._use_swiglu
                    else None
                ),
                None,
                None,
                None,
            )

        (
            expert_input,
            indices,
            weights,
            active_expert_ids,
            offsets,
            active_counts,
            sorted_token_ids,
            sorted_weights,
            sort_order,
        ) = ctx.saved_tensors

        n_tokens = ctx._n_tokens
        d_model = ctx._d_model
        n_experts = ctx._n_experts
        intermediate_size = ctx._intermediate_size
        chunk_size = ctx._chunk_size
        device = grad_output.device

        # Retrieve detached weight tensors saved in forward (needed for recompute + dW)
        all_up_w = ctx._all_up_w
        all_down_w = ctx._all_down_w
        all_gate_w = ctx._all_gate_w
        use_swiglu = all_gate_w is not None

        n_active = active_expert_ids.shape[0]

        if (
            os.environ.get("MESH_MOE_NATIVE_DGRAD", "0") == "1"
            and _MOE_TERNARY_NATIVE in {"fp8", "packed_fp4"}
            and ctx._ternary_cache is not None
            and grad_output.is_cuda
            and d_model % 32 == 0
            and intermediate_size % 32 == 0
        ):
            return _native_dgrad_backward(
                ctx,
                grad_output,
                expert_input,
                indices,
                active_expert_ids,
                offsets,
                active_counts,
                sorted_token_ids,
                sorted_weights,
                sort_order,
            )

        grad_expert_input = torch.zeros(n_tokens, d_model, dtype=ctx._input_dtype, device=device)
        grad_all_up = torch.zeros(
            n_experts, intermediate_size, d_model, dtype=torch.bfloat16, device=device
        )
        grad_all_down = torch.zeros(
            n_experts, d_model, intermediate_size, dtype=torch.bfloat16, device=device
        )
        grad_all_gate = (
            torch.zeros(
                n_experts,
                intermediate_size,
                d_model,
                dtype=torch.bfloat16,
                device=device,
            )
            if use_swiglu
            else None
        )

        # Routing weight gradient accumulator (flat)
        n_flat = ctx._indices_shape[0] * ctx._indices_shape[1]
        grad_flat_weights = torch.zeros(n_flat, dtype=grad_output.dtype, device=device)

        for chunk_start in range(0, n_active, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_active)
            c_eids = active_expert_ids[chunk_start:chunk_end]
            c_offsets = offsets[chunk_start:chunk_end]
            c_counts = active_counts[chunk_start:chunk_end]
            n_chunk = chunk_end - chunk_start

            c_padded = torch.tensor(
                [((c.item() + 15) // 16) * 16 for c in c_counts],
                dtype=torch.int64,
                device=device,
            )
            max_M = c_padded.max().item()

            # Source offset into sorted_token_ids
            src_offsets_chunk = torch.zeros(n_chunk, dtype=torch.int64, device=device)
            if chunk_start > 0:
                src_offsets_chunk[0] = active_counts[:chunk_start].sum()
            if n_chunk > 1:
                src_offsets_chunk[1:] = src_offsets_chunk[0] + c_counts[:-1].cumsum(0)

            # ---- Recompute forward for this chunk ----
            padded_x = torch.zeros(n_chunk, max_M, d_model, dtype=expert_input.dtype, device=device)
            for i in range(n_chunk):
                count = c_counts[i].item()
                c_offsets[i].item()
                src_off = src_offsets_chunk[i].item()
                tids = sorted_token_ids[src_off : src_off + count]
                padded_x[i, :count] = expert_input[tids]

            chunk_up = all_up_w[c_eids].to(expert_input.dtype)  # (n_chunk, inter, d)
            chunk_down = all_down_w[c_eids].to(expert_input.dtype)  # (n_chunk, d, inter)
            chunk_gate = (
                all_gate_w[c_eids].to(expert_input.dtype)
                if all_gate_w is not None
                else None
            )

            # Recompute forward
            up_pre = torch.bmm(padded_x, chunk_up.transpose(-1, -2))  # (n_chunk, max_M, inter)
            if chunk_gate is not None:
                gate_pre = torch.bmm(padded_x, chunk_gate.transpose(-1, -2))
                h_act = torch.nn.functional.silu(gate_pre) * up_pre
            else:
                gate_pre = None
                h_act = _relu2_forward(up_pre)
            padded_out = torch.bmm(h_act, chunk_down.transpose(-1, -2))  # (n_chunk, max_M, d)

            # ---- Backward through this chunk ----

            # Gather grad_output for this chunk's tokens, weighted by routing weights
            grad_padded_out = torch.zeros(
                n_chunk, max_M, d_model, dtype=grad_output.dtype, device=device
            )
            for i in range(n_chunk):
                count = c_counts[i].item()
                src_off = src_offsets_chunk[i].item()
                tids = sorted_token_ids[src_off : src_off + count]
                wts = sorted_weights[src_off : src_off + count]
                grad_padded_out[i, :count] = grad_output[tids] * wts.unsqueeze(1).to(
                    grad_output.dtype
                )

            # 1. Routing weight gradient: d(loss)/d(w_j) = dot(grad_output[tid_j], expert_out_j)
            for i in range(n_chunk):
                count = c_counts[i].item()
                src_off = src_offsets_chunk[i].item()
                tids = sorted_token_ids[src_off : src_off + count]
                orig_idx = sort_order[src_off : src_off + count]
                go = grad_output[tids]  # (count, d)
                eo = padded_out[i, :count]  # (count, d)
                gw = (go * eo.to(go.dtype)).sum(dim=-1)  # (count,)
                grad_flat_weights.index_add_(0, orig_idx, gw)

            # 2. dW_down = grad_padded_out^T @ h_act: (n_chunk, d, max_M) @ (n_chunk, max_M, inter)
            grad_down_chunk = torch.bmm(
                grad_padded_out.to(torch.bfloat16).transpose(1, 2),
                h_act.to(torch.bfloat16),
            )  # (n_chunk, d, inter)
            for i in range(n_chunk):
                eid = c_eids[i]
                grad_all_down[eid] += grad_down_chunk[i]

            # 3. Backward through down_proj: grad_h_act = grad_padded_out @ W_down
            grad_h_act = torch.bmm(
                grad_padded_out.to(chunk_down.dtype),
                chunk_down,  # (n_chunk, d, inter) → result: (n_chunk, max_M, inter)
            )

            # 4. Activation backward.
            if gate_pre is not None:
                gate_sigmoid = torch.sigmoid(gate_pre)
                gate_value = gate_pre * gate_sigmoid
                grad_up_out = grad_h_act * gate_value
                grad_gate_out = (
                    grad_h_act
                    * up_pre
                    * gate_sigmoid
                    * (1.0 + gate_pre * (1.0 - gate_sigmoid))
                )
            else:
                grad_up_out = _relu2_grad(grad_h_act, up_pre)
                grad_gate_out = None

            # 5. dW_up = grad_up_out^T @ padded_x: (n_chunk, inter, max_M) @ (n_chunk, max_M, d)
            grad_up_chunk = torch.bmm(
                grad_up_out.to(torch.bfloat16).transpose(1, 2),
                padded_x.to(torch.bfloat16),
            )  # (n_chunk, inter, d)
            for i in range(n_chunk):
                eid = c_eids[i]
                grad_all_up[eid] += grad_up_chunk[i]
            if grad_gate_out is not None:
                grad_gate_chunk = torch.bmm(
                    grad_gate_out.to(torch.bfloat16).transpose(1, 2),
                    padded_x.to(torch.bfloat16),
                )
                assert grad_all_gate is not None
                for i in range(n_chunk):
                    eid = c_eids[i]
                    grad_all_gate[eid] += grad_gate_chunk[i]
            else:
                grad_gate_chunk = None

            # 6. Backward through up_proj: grad_input = grad_up_out @ W_up
            grad_padded_x = torch.bmm(
                grad_up_out.to(chunk_up.dtype),
                chunk_up,  # (n_chunk, inter, d) → result: (n_chunk, max_M, d)
            )
            if grad_gate_out is not None:
                assert chunk_gate is not None
                grad_padded_x.add_(
                    torch.bmm(
                        grad_gate_out.to(chunk_gate.dtype),
                        chunk_gate,
                    )
                )

            # 7. Scatter grad_input back to token positions
            for i in range(n_chunk):
                count = c_counts[i].item()
                src_off = src_offsets_chunk[i].item()
                tids = sorted_token_ids[src_off : src_off + count]
                grad_expert_input.index_add_(
                    0,
                    tids,
                    grad_padded_x[i, :count].to(ctx._input_dtype),
                )

            # Free chunk temporaries
            del padded_x, padded_out, up_pre, h_act, grad_padded_out
            del grad_h_act, grad_up_out, grad_padded_x
            del grad_down_chunk, grad_up_chunk
            if gate_pre is not None:
                del gate_pre, grad_gate_out, grad_gate_chunk

        grad_weights = grad_flat_weights.reshape(ctx._indices_shape).to(ctx._weights_dtype)

        # Return grads in forward-argument order.
        return (
            grad_expert_input,
            grad_weights,
            None,
            grad_all_up.to(ctx._expert_w_dtype),
            grad_all_down.to(ctx._expert_w_dtype),
            (
                grad_all_gate.to(ctx._expert_w_dtype)
                if grad_all_gate is not None
                else None
            ),
            None,
            None,
            None,
        )


class _GroupedBMMMoEParameterFn(torch.autograd.Function):
    """Grouped expert execution without materializing master stacks per micro.

    The native ternary path consumes the immutable code cache. Individual
    expert Parameters remain explicit autograd inputs, and backward splits the
    grouped STE wgrad directly onto those Parameters. A stack is built inside
    the custom forward only for non-native fallbacks.
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,
        weights,
        indices,
        ternary_cache,
        n_experts,
        chunk_size,
        has_gate,
        *parameter_weights,
    ):
        n_experts = int(n_experts)
        has_gate = bool(has_gate)
        expected = n_experts * (3 if has_gate else 2)
        if len(parameter_weights) != expected:
            raise ValueError(
                f"expected {expected} grouped expert weights, "
                f"got {len(parameter_weights)}"
            )
        up_weights = parameter_weights[:n_experts]
        down_weights = parameter_weights[n_experts : 2 * n_experts]
        gate_weights = (
            parameter_weights[2 * n_experts :]
            if has_gate
            else ()
        )
        native = (
            ternary_cache is not None
            and _MOE_TERNARY_NATIVE in {"fp8", "packed_fp4"}
            and expert_input.is_cuda
            and expert_input.shape[1] % 32 == 0
            and ternary_cache[0].shape[1] % 32 == 0
        )
        ctx._parameter_dtype = parameter_weights[0].dtype
        ctx._parameter_n_experts = n_experts
        ctx._parameter_has_gate = has_gate
        if native:
            all_up = all_down = all_gate = None
        else:
            all_up = torch.stack(up_weights)
            all_down = torch.stack(down_weights)
            all_gate = torch.stack(gate_weights) if has_gate else None
        return _GroupedBMMMoEFn.forward(
            ctx,
            expert_input,
            weights,
            indices,
            all_up,
            all_down,
            all_gate,
            ternary_cache,
            n_experts,
            int(chunk_size),
        )

    @staticmethod
    def backward(ctx, grad_output):
        grouped_grads = _GroupedBMMMoEFn.backward(ctx, grad_output)
        grad_input, grad_weights = grouped_grads[:2]
        grad_up, grad_down, grad_gate = grouped_grads[3:6]
        parameter_grads = [
            *grad_up.unbind(0),
            *grad_down.unbind(0),
        ]
        if ctx._parameter_has_gate:
            if grad_gate is None:
                raise RuntimeError("missing grouped gate gradient")
            parameter_grads.extend(grad_gate.unbind(0))
        return (
            grad_input,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            *parameter_grads,
        )


class GroupedExpertGradientAccumulator:
    """One layer's exact expert gradients without per-Parameter autograd sinks.

    The grouped backward already produces complete ``(expert, row, col)``
    gradient stacks. Returning 160 views from every projection and every
    microbatch makes autograd launch one accumulation kernel per expert. This
    object keeps the same gradients in two or three persistent layer tensors,
    starts the final-micro all-reduces as soon as this layer's backward
    finishes, then exposes per-expert views to the unchanged optimizer.
    """

    def __init__(
        self,
        experts: nn.ModuleList,
        *,
        process_group=None,
        world_size: int = 1,
    ) -> None:
        resident = [expert for expert in experts if expert is not None]
        if len(resident) != len(experts) or not resident:
            raise ValueError("grouped expert accumulation requires every expert resident")
        has_gate = hasattr(resident[0], "gate_proj")
        if any(hasattr(expert, "gate_proj") != has_gate for expert in resident):
            raise ValueError("grouped expert accumulation requires one expert architecture")

        self.experts = experts
        self.up_parameters = tuple(expert.up_proj.weight for expert in resident)
        self.down_parameters = tuple(expert.down_proj.weight for expert in resident)
        self.gate_parameters = (
            tuple(expert.gate_proj.weight for expert in resident)
            if has_gate
            else ()
        )
        first = resident[0]
        self.up = torch.zeros(
            len(resident),
            *first.up_proj.weight.shape,
            dtype=first.up_proj.weight.dtype,
            device=first.up_proj.weight.device,
        )
        self.down = torch.zeros(
            len(resident),
            *first.down_proj.weight.shape,
            dtype=first.down_proj.weight.dtype,
            device=first.down_proj.weight.device,
        )
        self.gate = (
            torch.zeros(
                len(resident),
                *first.gate_proj.weight.shape,
                dtype=first.gate_proj.weight.dtype,
                device=first.gate_proj.weight.device,
            )
            if has_gate
            else None
        )
        self.process_group = process_group
        self.world_size = int(world_size)
        self.sync_on_backward = False
        self._works: list[object] = []
        self._sync_started = False

    @property
    def parameters(self) -> tuple[nn.Parameter, ...]:
        return (
            *self.up_parameters,
            *self.down_parameters,
            *self.gate_parameters,
        )

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        if self.gate is None:
            return self.up, self.down
        return self.up, self.down, self.gate

    def begin_step(self) -> None:
        if self._works:
            raise RuntimeError("expert-gradient all-reduce still pending at step start")
        torch._foreach_zero_(list(self.buffers))
        self.sync_on_backward = False
        self._sync_started = False

    def accumulate(
        self,
        grad_up: torch.Tensor,
        grad_down: torch.Tensor,
        grad_gate: torch.Tensor | None,
    ) -> None:
        self.up.add_(grad_up)
        self.down.add_(grad_down)
        if self.gate is not None:
            if grad_gate is None:
                raise RuntimeError("missing grouped gate gradient")
            self.gate.add_(grad_gate)
        elif grad_gate is not None:
            raise RuntimeError("unexpected grouped gate gradient")
        if not self.sync_on_backward:
            return
        if self._sync_started:
            raise RuntimeError("final-micro expert gradient accumulated more than once")
        self._sync_started = True
        if self.world_size > 1:
            import torch.distributed as dist

            self._works = [
                dist.all_reduce(
                    buffer,
                    op=dist.ReduceOp.SUM,
                    group=self.process_group,
                    async_op=True,
                )
                for buffer in self.buffers
            ]

    def finish_step(self) -> None:
        if not self._sync_started:
            raise RuntimeError("final-micro expert gradient was not accumulated")
        for work in self._works:
            work.wait()
        self._works.clear()
        if self.world_size > 1:
            torch._foreach_mul_(list(self.buffers), 1.0 / float(self.world_size))
        for parameter, gradient in zip(
            self.up_parameters,
            self.up.unbind(0),
            strict=True,
        ):
            parameter.grad = gradient
        for parameter, gradient in zip(
            self.down_parameters,
            self.down.unbind(0),
            strict=True,
        ):
            parameter.grad = gradient
        if self.gate is not None:
            for parameter, gradient in zip(
                self.gate_parameters,
                self.gate.unbind(0),
                strict=True,
            ):
                parameter.grad = gradient
        self.sync_on_backward = False


class GroupedExpertGradientAccumulators:
    """Step-level coordinator for all grouped expert layers."""

    def __init__(self, layers: Iterable[GroupedExpertGradientAccumulator]) -> None:
        self.layers = tuple(layers)
        self.parameter_ids = frozenset(
            id(parameter)
            for layer in self.layers
            for parameter in layer.parameters
        )

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        return tuple(buffer for layer in self.layers for buffer in layer.buffers)

    def begin_step(self) -> None:
        for layer in self.layers:
            layer.begin_step()

    def set_final_backward(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.sync_on_backward = bool(enabled)

    def finish_step(self) -> None:
        for layer in self.layers:
            layer.finish_step()


def install_grouped_expert_gradient_accumulators(
    model: nn.Module,
    *,
    process_group=None,
    world_size: int = 1,
) -> GroupedExpertGradientAccumulators:
    """Install exact layerwise gradient sinks on eligible resident MoE layers."""

    installed: list[GroupedExpertGradientAccumulator] = []
    for layer in model.modules():
        experts = getattr(layer, "experts", None)
        n_routed = getattr(layer, "n_routed_experts", None)
        if not isinstance(experts, nn.ModuleList) or n_routed is None:
            continue
        if len(experts) != int(n_routed):
            continue
        resident = [expert for expert in experts if expert is not None]
        if len(resident) != int(n_routed) or not resident:
            continue
        if not all(
            hasattr(expert, "up_proj")
            and hasattr(expert.up_proj, "weight")
            and hasattr(expert, "down_proj")
            and hasattr(expert.down_proj, "weight")
            for expert in resident
        ):
            continue
        accumulator = GroupedExpertGradientAccumulator(
            experts,
            process_group=process_group,
            world_size=world_size,
        )
        layer._grouped_expert_grad_accumulator = accumulator
        installed.append(accumulator)
    if not installed:
        raise ValueError("no eligible resident MoE layers for grouped expert accumulation")
    return GroupedExpertGradientAccumulators(installed)


class _GroupedBMMMoEAccumFn(torch.autograd.Function):
    """Grouped ternary execution with layerwise gradient accumulation."""

    @staticmethod
    def forward(
        ctx,
        expert_input,
        weights,
        indices,
        ternary_cache,
        n_experts,
        chunk_size,
        has_gate,
        accumulator,
    ):
        if not isinstance(accumulator, GroupedExpertGradientAccumulator):
            raise TypeError("invalid grouped expert gradient accumulator")
        ctx._parameter_dtype = accumulator.up.dtype
        ctx._accumulator = accumulator
        return _GroupedBMMMoEFn.forward(
            ctx,
            expert_input,
            weights,
            indices,
            None,
            None,
            None,
            ternary_cache,
            int(n_experts),
            int(chunk_size),
        )

    @staticmethod
    def backward(ctx, grad_output):
        grouped_grads = _GroupedBMMMoEFn.backward(ctx, grad_output)
        grad_input, grad_weights = grouped_grads[:2]
        grad_up, grad_down, grad_gate = grouped_grads[3:6]
        ctx._accumulator.accumulate(grad_up, grad_down, grad_gate)
        return (
            grad_input,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def grouped_bmm_moe_forward(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    experts: nn.ModuleList,
    n_routed_experts: int,
    ternary: bool = False,
    chunk_size: int = 8,
    grad_accumulator: GroupedExpertGradientAccumulator | None = None,
) -> torch.Tensor:
    """Differentiable grouped BMM forward for trainable experts with weight gradients.

    Stacks expert weights, optionally applies ternary STE, and runs chunked BMM.
    Backward computes gradients for expert weights, expert input, and routing weights.

    This is the A100/L40S/4090 counterpart to deepgemm_moe_forward_train (H100+).

    Args:
        expert_input: (n_tokens, d_model) — post-norm tokens.
        indices: (n_tokens, top_k) — expert assignments.
        weights: (n_tokens, top_k) — routing weights.
        experts: nn.ModuleList of ExpertMLP/TernaryExpertMLP.
        n_routed_experts: total number of routed experts.
        ternary: if True, apply vectorized ternary STE quantization.
        chunk_size: number of experts to process per BMM call.

    Returns:
        (n_tokens, d_model) — weighted sum of expert outputs.
    """
    stacked = _stacked_expert_parameter_views(experts)
    if stacked is not None:
        all_up, all_down, all_gate = stacked
        has_gate = all_gate is not None
        if grad_accumulator is not None:
            raise ValueError(
                "stacked expert Parameters and manual gradient accumulation "
                "are mutually exclusive"
            )
        ternary_cache = (
            _get_cached_ternary_stacks(
                experts,
                all_up,
                all_down,
                all_gate,
            )
            if ternary
            else None
        )
        return _GroupedBMMMoEFn.apply(
            expert_input,
            weights,
            indices,
            all_up,
            all_down,
            all_gate,
            ternary_cache,
            n_routed_experts,
            chunk_size,
        )

    up_weights = tuple(expert.up_proj.weight for expert in experts)
    down_weights = tuple(expert.down_proj.weight for expert in experts)
    has_gate = hasattr(experts[0], "gate_proj")
    gate_weights = (
        tuple(expert.gate_proj.weight for expert in experts)
        if has_gate
        else ()
    )

    if ternary:
        ternary_cache = _get_cached_ternary_stacks(experts)
        if grad_accumulator is not None:
            return _GroupedBMMMoEAccumFn.apply(
                expert_input,
                weights,
                indices,
                ternary_cache,
                n_routed_experts,
                chunk_size,
                has_gate,
                grad_accumulator,
            )
        return _GroupedBMMMoEParameterFn.apply(
            expert_input,
            weights,
            indices,
            ternary_cache,
            n_routed_experts,
            chunk_size,
            has_gate,
            *up_weights,
            *down_weights,
            *gate_weights,
        )

    # The dense fallback retains the established differentiable-stack path.
    all_up = torch.stack(up_weights)
    all_down = torch.stack(down_weights)
    all_gate = torch.stack(gate_weights) if has_gate else None

    return _GroupedBMMMoEFn.apply(
        expert_input,
        weights,
        indices,
        all_up,
        all_down,
        all_gate,
        None,
        n_routed_experts,
        chunk_size,
    )


@torch.compiler.disable
def grouped_bmm_moe_fragment_forward(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    experts: nn.ModuleList,
    n_routed_experts: int,
    channels: torch.Tensor,
    ternary: bool = False,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Run one hidden-channel fragment of every selected expert.

    The hidden slice is taken after whole-expert ternary quantization. This
    preserves the ordinary expert's per-matrix quantization scale while the
    autograd graph reaches only the selected up rows and down columns.
    """

    resident = [expert for expert in experts if expert is not None]
    if len(resident) != int(n_routed_experts):
        raise ValueError("fragmented grouped dispatch requires every expert resident")
    channel_ids = channels.to(device=expert_input.device, dtype=torch.long).reshape(-1)
    if channel_ids.numel() == 0:
        raise ValueError("fragmented grouped dispatch requires a nonempty channel set")

    all_up = torch.stack([expert.up_proj.weight for expert in resident])
    all_down = torch.stack([expert.down_proj.weight for expert in resident])
    all_gate = (
        torch.stack([expert.gate_proj.weight for expert in resident])
        if hasattr(resident[0], "gate_proj")
        else None
    )
    ternary_cache = (
        _get_cached_ternary_stacks(experts, all_up, all_down, all_gate)
        if ternary
        else None
    )
    all_up = all_up.index_select(1, channel_ids)
    all_down = all_down.index_select(2, channel_ids)
    if all_gate is not None:
        all_gate = all_gate.index_select(1, channel_ids)
    if ternary_cache is not None:
        ternary_cache = _TernaryStackCache(
            t_up=ternary_cache.t_up.index_select(1, channel_ids),
            a_up=ternary_cache.a_up,
            t_down=ternary_cache.t_down.index_select(2, channel_ids),
            a_down=ternary_cache.a_down,
            t_gate=(
                ternary_cache.t_gate.index_select(1, channel_ids)
                if ternary_cache.t_gate is not None
                else None
            ),
            a_gate=ternary_cache.a_gate,
            t_up_t=ternary_cache.t_up_t.index_select(2, channel_ids),
            t_down_t=ternary_cache.t_down_t.index_select(1, channel_ids),
            t_gate_t=(
                ternary_cache.t_gate_t.index_select(2, channel_ids)
                if ternary_cache.t_gate_t is not None
                else None
            ),
            fp4_up=None,
            fp4_down=None,
            fp4_gate=None,
            fp4_up_t=None,
            fp4_down_t=None,
            fp4_gate_t=None,
        )
    return _GroupedBMMMoEFn.apply(
        expert_input,
        weights,
        indices,
        all_up,
        all_down,
        all_gate,
        ternary_cache,
        n_routed_experts,
        chunk_size,
    )
