"""Fragment scheduling and coupled-memory Sparse-RDA primitives.

The functions in this module are deliberately independent of transport.  The
local C-sweep harness and the production syncer must share the same fragment
ordering and outer-update math even though one uses collectives and the other
uses asynchronous RPCs.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TensorFragmentView:
    """A whole tensor or a contiguous slice of its last dimension."""

    name: str
    start: int | None = None
    end: int | None = None
    # The async fragment worker hands the collective PRE-SLICED snapshot
    # tensors, so its shim views must not slice again (start/end None) while
    # still reporting the ORIGINAL slice key -- per-slice state like
    # debt_pressure_ages is keyed on it, and a collapsed key would collide
    # every fragment's slice of the same tensor onto one entry.
    key_override: str | None = None

    @property
    def key(self) -> str:
        if self.key_override is not None:
            return self.key_override
        if self.start is None or self.end is None:
            return self.name
        return f"{self.name}::last[{self.start}:{self.end}]"

    def select(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.start is None or self.end is None:
            return tensor
        return tensor[..., self.start : self.end]


def assign_balanced_tensor_views(
    param_shapes: Mapping[str, Sequence[int]],
    n_fragments: int,
    *,
    split_last_dim_names: Sequence[str] = (),
) -> list[list[TensorFragmentView]]:
    """Build balanced fragments, optionally slicing sensitive large tensors.

    Every split tensor contributes one contiguous last-dimension slice to each
    fragment. Corresponding embedding/head slices therefore share a cadence,
    while ordinary tensors are greedily packed around those fixed loads.
    """
    if n_fragments < 1:
        raise ValueError(f"n_fragments must be >= 1, got {n_fragments}")
    split_names = set(split_last_dim_names)
    missing = sorted(split_names.difference(param_shapes))
    if missing:
        raise ValueError(f"cannot split unknown tensors: {missing[:3]}")

    fragments: list[list[TensorFragmentView]] = [[] for _ in range(n_fragments)]
    loads = [0] * n_fragments
    for name in sorted(split_names):
        shape = tuple(int(dim) for dim in param_shapes[name])
        if not shape or shape[-1] < n_fragments:
            raise ValueError(
                f"tensor {name!r} last dimension must be >= n_fragments: {shape}"
            )
        prefix = math.prod(shape[:-1]) if len(shape) > 1 else 1
        for fragment_id in range(n_fragments):
            start = (fragment_id * shape[-1]) // n_fragments
            end = ((fragment_id + 1) * shape[-1]) // n_fragments
            view = TensorFragmentView(name=name, start=start, end=end)
            fragments[fragment_id].append(view)
            loads[fragment_id] += prefix * (end - start)

    whole_items = []
    for name, raw_shape in param_shapes.items():
        if name in split_names:
            continue
        shape = tuple(int(dim) for dim in raw_shape)
        whole_items.append((math.prod(shape), name))
    whole_items.sort(key=lambda item: (-item[0], item[1]))
    for size, name in whole_items:
        fragment_id = min(range(n_fragments), key=lambda idx: (loads[idx], idx))
        fragments[fragment_id].append(TensorFragmentView(name=name))
        loads[fragment_id] += size

    for views in fragments:
        views.sort(key=lambda view: view.key)
    return fragments


def assign_balanced_tensor_fragments(
    param_names: Sequence[str],
    param_sizes: Mapping[str, int],
    n_fragments: int,
) -> list[list[str]]:
    """Greedily place individual whole tensors into balanced fragments.

    Ties are resolved by parameter name and then fragment index so every
    learner obtains an identical assignment without communicating it.
    """
    if n_fragments < 1:
        raise ValueError(f"n_fragments must be >= 1, got {n_fragments}")
    if len(set(param_names)) != len(param_names):
        raise ValueError("param_names must be unique")
    missing = [name for name in param_names if name not in param_sizes]
    if missing:
        raise ValueError(f"missing sizes for parameters: {missing[:3]}")
    invalid = [name for name in param_names if int(param_sizes[name]) < 0]
    if invalid:
        raise ValueError(f"parameter sizes must be non-negative: {invalid[:3]}")

    items = sorted(
        ((int(param_sizes[name]), name) for name in param_names),
        key=lambda item: (-item[0], item[1]),
    )
    fragments: list[list[str]] = [[] for _ in range(n_fragments)]
    loads = [0] * n_fragments
    for size, name in items:
        fragment_id = min(range(n_fragments), key=lambda idx: (loads[idx], idx))
        fragments[fragment_id].append(name)
        loads[fragment_id] += size
    for names in fragments:
        names.sort()
    return fragments


def fragment_offsets(
    n_fragments: int,
    interval: int,
    *,
    phase: int = 0,
) -> tuple[int, ...]:
    """Return distinct offsets for a per-fragment recurrence interval.

    Offset ``1`` is serviced on learner step 1 and offset ``0`` on learner
    step ``interval``.  Thus ``P == H`` issues fragment zero first and exactly
    one fragment on every step.
    """
    if interval < 1:
        raise ValueError(f"interval must be >= 1, got {interval}")
    if n_fragments < 1 or n_fragments > interval:
        raise ValueError(
            f"n_fragments must be in [1, interval], got {n_fragments} and {interval}"
        )
    phase = int(phase) % interval
    offsets = tuple(
        (1 + (fragment_id * interval) // n_fragments + phase) % interval
        for fragment_id in range(n_fragments)
    )
    if len(set(offsets)) != len(offsets):
        raise AssertionError("fragment offsets must be distinct")
    return offsets


def due_fragment_ids(
    completed_step: int,
    *,
    n_fragments: int,
    interval: int,
    phase: int = 0,
    start_step: int = 0,
) -> tuple[int, ...]:
    """Return the fragment IDs due after ``completed_step`` learner steps."""
    if start_step < 0:
        raise ValueError(f"start_step must be non-negative, got {start_step}")
    relative_step = int(completed_step) - int(start_step)
    if relative_step < 1:
        return ()
    step_offset = relative_step % int(interval)
    return tuple(
        fragment_id
        for fragment_id, offset in enumerate(
            fragment_offsets(n_fragments, interval, phase=phase)
        )
        if offset == step_offset
    )


def fragment_boundary_index(
    completed_step: int,
    *,
    fragment_id: int,
    n_fragments: int,
    interval: int,
    phase: int = 0,
    start_step: int = 0,
) -> int:
    """Return the one-based boundary count for a fragment due at this step."""
    if start_step < 0:
        raise ValueError(f"start_step must be non-negative, got {start_step}")
    offsets = fragment_offsets(n_fragments, interval, phase=phase)
    if fragment_id < 0 or fragment_id >= len(offsets):
        raise ValueError(f"invalid fragment_id={fragment_id}")
    offset = offsets[fragment_id]
    first_step = offset if offset > 0 else interval
    relative_step = int(completed_step) - int(start_step)
    if relative_step < first_step or relative_step % interval != offset:
        raise ValueError(f"fragment {fragment_id} is not due at step {completed_step}")
    return 1 + (relative_step - first_step) // interval


@dataclass(frozen=True)
class CoupledMemoryCoefficients:
    """Effective trust coefficients for one fragment boundary."""

    progress: float
    alignment_gate: float
    effective_momentum: float
    momentum_cap_ratio: float
    debt_offer_cap_ratio: float
    combined_stale_cap_ratio: float
    rda_max_amplification: float


def _linear_ramp(start: float, end: float, progress: float) -> float:
    progress = min(1.0, max(0.0, float(progress)))
    return float(start) + (float(end) - float(start)) * progress


def consensus_amp_gate(consensus: float, floor: float, full: float) -> float:
    """Trust earned by measured directional agreement, in [0, 1].

    0 at/below `floor` (decorrelated peers: no radial restoration, no
    momentum bonus), 1 at/above `full` (agreeing peers: the static schedule
    applies unchanged). Linear between — smooth, deterministic, and
    identical on every peer computing the same merge.
    """
    if full <= floor:
        raise ValueError("consensus gate needs full > floor")
    return min(1.0, max(0.0, (float(consensus) - floor) / (full - floor)))


def coupled_memory_coefficients(
    *,
    boundary_index: int,
    ramp_boundaries: int,
    fresh_momentum_cos: float,
    momentum_start: float,
    momentum_end: float,
    momentum_alignment_floor: float,
    momentum_alignment_full: float,
    momentum_cap_start: float,
    momentum_cap_end: float,
    debt_offer_cap_start: float,
    debt_offer_cap_end: float,
    combined_stale_cap_start: float,
    combined_stale_cap_end: float,
    rda_max_amplification_start: float,
    rda_max_amplification_end: float,
) -> CoupledMemoryCoefficients:
    """Build deterministic coefficients from progress and temporal alignment."""
    if boundary_index < 1:
        raise ValueError("boundary_index must be one-based")
    if ramp_boundaries <= 1:
        progress = 1.0
    else:
        progress = min(1.0, (boundary_index - 1) / float(ramp_boundaries - 1))
    if momentum_alignment_full <= momentum_alignment_floor:
        raise ValueError("momentum_alignment_full must exceed its floor")
    alignment_gate = min(
        1.0,
        max(
            0.0,
            (float(fresh_momentum_cos) - float(momentum_alignment_floor))
            / (float(momentum_alignment_full) - float(momentum_alignment_floor)),
        ),
    )
    momentum_max = _linear_ramp(momentum_start, momentum_end, progress)
    return CoupledMemoryCoefficients(
        progress=progress,
        alignment_gate=alignment_gate,
        effective_momentum=momentum_max * alignment_gate,
        momentum_cap_ratio=_linear_ramp(momentum_cap_start, momentum_cap_end, progress),
        debt_offer_cap_ratio=_linear_ramp(
            debt_offer_cap_start, debt_offer_cap_end, progress
        ),
        combined_stale_cap_ratio=_linear_ramp(
            combined_stale_cap_start, combined_stale_cap_end, progress
        ),
        rda_max_amplification=_linear_ramp(
            rda_max_amplification_start,
            rda_max_amplification_end,
            progress,
        ),
    )


def consensus_tempered_rda(
    peer_directions: torch.Tensor,
    exact_norms: torch.Tensor,
    *,
    max_amplification: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """RDA with a cap on amplification over the ordinary mean direction.

    ``peer_directions`` contains sparse approximations to peer directions.  A
    peer is normalized after compression, matching directional Sparse-RDA.
    ``max_amplification=1`` keeps the ordinary direction-mean magnitude;
    sufficiently large values recover full radial restoration.
    """
    if peer_directions.ndim != 2:
        raise ValueError("peer_directions must have shape [peers, values]")
    if exact_norms.ndim != 1 or exact_norms.numel() != peer_directions.shape[0]:
        raise ValueError("exact_norms must contain one scalar per peer")
    if max_amplification < 1.0:
        raise ValueError("max_amplification must be >= 1")

    eps = torch.finfo(torch.float32).tiny
    directions = peer_directions.float()
    norms = directions.norm(dim=1)
    nonzero = norms > 0
    zero = torch.zeros_like(directions[0])
    if not bool(nonzero.any()):
        metrics = {
            "direction_consensus": torch.zeros((), device=directions.device),
            "rda_requested_amplification": torch.zeros((), device=directions.device),
            "rda_accepted_amplification": torch.zeros((), device=directions.device),
            "rda_output_norm": torch.zeros((), device=directions.device),
        }
        return zero, metrics

    unit_mean = (directions[nonzero] / norms[nonzero].clamp(min=eps).unsqueeze(1)).mean(
        dim=0
    )
    consensus = unit_mean.norm()
    if float(consensus.item()) <= 1e-12:
        metrics = {
            "direction_consensus": consensus,
            "rda_requested_amplification": torch.zeros_like(consensus),
            "rda_accepted_amplification": torch.zeros_like(consensus),
            "rda_output_norm": torch.zeros_like(consensus),
        }
        return zero, metrics

    requested = consensus.reciprocal()
    accepted = torch.clamp(
        requested,
        max=torch.as_tensor(
            max_amplification,
            dtype=requested.dtype,
            device=requested.device,
        ),
    )
    mean_norm = exact_norms.float().mean()
    merged = unit_mean.mul(mean_norm * accepted)
    metrics = {
        "direction_consensus": consensus,
        "rda_requested_amplification": requested,
        "rda_accepted_amplification": accepted,
        "rda_output_norm": merged.norm(),
    }
    return merged, metrics


def offered_debt_scale(
    *,
    fresh_norm: torch.Tensor,
    debt_norm: torch.Tensor,
    offer_cap_ratio: float,
) -> torch.Tensor:
    """Return how much conserved debt may enter this boundary's debt lane."""
    if offer_cap_ratio < 0.0:
        raise ValueError("offer_cap_ratio must be non-negative")
    eps = torch.finfo(torch.float32).tiny
    return torch.clamp(
        fresh_norm.float().mul(float(offer_cap_ratio))
        / debt_norm.float().clamp(min=eps),
        min=0.0,
        max=1.0,
    )


def fold_local_ef_into_source(
    source: torch.Tensor,
    debt: torch.Tensor,
    *,
    fold: bool,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """When there is no debt packet, leftover EF rides this top-k.

    `scale` is the normal-lane fresh norm (unit-direction encode). Sensitive
    tensors encode in parameter space, so scale is None.
    """
    if not fold:
        return source
    leftover = debt.float()
    if scale is not None:
        leftover = leftover.div(scale)
    return source.float().add(leftover)


def conserved_debt_update(
    debt: torch.Tensor,
    fresh: torch.Tensor,
    transmitted_fresh: torch.Tensor,
    transmitted_debt: torch.Tensor,
    *,
    accepted_debt_scale: float | torch.Tensor = 1.0,
    momentum_credit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Advance codec debt while crediting accepted corrections and momentum."""
    if not (
        debt.shape == fresh.shape == transmitted_fresh.shape == transmitted_debt.shape
    ):
        raise ValueError("all debt tensors must have identical shapes")
    scale = torch.as_tensor(
        accepted_debt_scale,
        dtype=torch.float32,
        device=debt.device,
    ).clamp(0.0, 1.0)
    credit = (
        torch.zeros_like(debt, dtype=torch.float32)
        if momentum_credit is None
        else momentum_credit.float()
    )
    if credit.shape != debt.shape:
        raise ValueError("momentum_credit must have the same shape as debt")
    # e + d - q_f - lambda*q_e - c_m. The (1-lambda) rejected correction
    # remains explicitly owed. c_m is restricted to the positively aligned
    # component of an update that was actually applied to every learner.
    return (
        debt.float()
        .add(fresh.float())
        .sub(transmitted_fresh.float())
        .sub(transmitted_debt.float().mul(scale))
        .sub(credit)
    )


def positive_momentum_debt_credit_scale(
    debt: torch.Tensor,
    momentum_contribution: torch.Tensor,
    *,
    max_scale: float = 1.0,
) -> torch.Tensor:
    """Return the applied-momentum fraction that can repay aligned debt.

    The result is the positive projection of ``debt`` onto the applied
    momentum direction, capped so debt accounting never claims more than the
    configured fraction of the momentum update actually received.
    """
    if debt.shape != momentum_contribution.shape:
        raise ValueError("debt and momentum_contribution must have identical shapes")
    if not (0.0 <= max_scale <= 1.0):
        raise ValueError("max_scale must be in [0, 1]")
    momentum = momentum_contribution.float().reshape(-1)
    denom = momentum.square().sum()
    if float(denom.item()) <= torch.finfo(torch.float32).tiny:
        return torch.zeros((), dtype=torch.float32, device=debt.device)
    projection = torch.dot(debt.float().reshape(-1), momentum) / denom
    return projection.clamp(0.0, float(max_scale))


def maximum_debt_scale_for_stale_cap(
    momentum_contribution: torch.Tensor,
    debt_correction: torch.Tensor,
    *,
    stale_cap_norm: torch.Tensor,
) -> torch.Tensor:
    """Largest lambda in [0,1] with ||momentum + lambda*debt|| <= cap."""
    momentum = momentum_contribution.float().reshape(-1)
    debt = debt_correction.float().reshape(-1)
    cap = stale_cap_norm.float().clamp(min=0.0)
    full = momentum.add(debt).norm()
    if bool(full <= cap):
        return torch.ones((), dtype=torch.float32, device=momentum.device)
    momentum_norm = momentum.norm()
    if bool(momentum_norm > cap):
        return torch.zeros((), dtype=torch.float32, device=momentum.device)
    a = torch.dot(debt, debt)
    if float(a.item()) <= torch.finfo(torch.float32).tiny:
        return torch.ones((), dtype=torch.float32, device=momentum.device)
    b = torch.dot(momentum, debt)
    c = torch.dot(momentum, momentum) - cap.square()
    discriminant = torch.clamp(b.square() - a * c, min=0.0)
    root = (-b + torch.sqrt(discriminant)) / a
    return root.clamp(0.0, 1.0)


def cap_vector_norm_(tensor: torch.Tensor, max_norm: torch.Tensor) -> torch.Tensor:
    """Scale a vector in place and return the applied scale."""
    norm = tensor.float().norm()
    eps = torch.finfo(torch.float32).tiny
    scale = torch.clamp(max_norm.float() / norm.clamp(min=eps), max=1.0)
    tensor.mul_(scale.to(dtype=tensor.dtype))
    return scale


def scalar_cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Cosine similarity returning zero when either vector is zero."""
    left_f = left.float().reshape(-1)
    right_f = right.float().reshape(-1)
    denom = left_f.norm().mul(right_f.norm())
    if float(denom.item()) <= torch.finfo(torch.float32).tiny:
        return torch.zeros((), dtype=torch.float32, device=left.device)
    value = torch.dot(left_f, right_f) / denom
    return value.clamp(-1.0, 1.0)


def finite_float(value: torch.Tensor) -> float:
    """Convert a scalar tensor to a finite Python value.

    STRICT on purpose: a non-finite value here means a real numerical result
    went bad, and applying it silently is worse than stopping. Use
    `telemetry_float` for reported diagnostics, which must never be fatal.
    """
    result = float(value.detach().float().cpu())
    if not math.isfinite(result):
        raise ValueError(f"expected finite scalar, got {result}")
    return result


def telemetry_float(value) -> tuple:
    """Scalar for REPORTING. Returns (value, was_nonfinite).

    A converged fragment has a zero local delta, so every ratio normalised by
    it is inf. So do a paused node, a straggler and an untouched fragment --
    the ordinary operating conditions of a federated run. Killing the round
    over a number nobody trains on is a self-inflicted outage, so substitute
    0.0 and COUNT it. Counting is the point: silently zeroing would hide the
    genuine numerical trouble the strict check exists to catch.
    """
    result = float(value.detach().float().cpu()) if torch.is_tensor(value) else float(value)
    if not math.isfinite(result):
        return 0.0, True
    return result, False


@dataclass(frozen=True)
class CoupledSparseRDAConfig:
    """Transport-independent knobs for one coupled-memory fragment exchange."""

    density: float = 0.0625
    debt_density_ratio: float = 0.25
    sensitive_density: float = 1.0
    # Explicit full-support avg keys (e.g. GDN2 recurrence controls). Empty
    # preserves legacy geometry; quantization error still rides exact EF.
    dense_sensitive_names: tuple[str, ...] = ()
    block_size: int = 4096
    value_bits: int = 4
    outer_lr: float = 0.7
    pull_lr: float = 1.0
    ramp_boundaries: int = 64
    momentum_start: float = 0.2
    momentum_end: float = 0.7
    momentum_alignment_floor: float = 0.0
    momentum_alignment_full: float = 0.5
    momentum_cap_start: float = 0.25
    momentum_cap_end: float = 0.75
    debt_offer_cap_start: float = 0.25
    debt_offer_cap_end: float = 0.5
    combined_stale_cap_start: float = 0.5
    combined_stale_cap_end: float = 1.0
    rda_max_amplification_start: float = 1.5
    rda_max_amplification_end: float = 4.0
    negative_momentum_decay: float = 0.25
    sensitive_momentum_scale: float = 0.5
    momentum_debt_credit_max: float = 0.0
    # ---- dynamic regime controller (all default OFF = legacy behavior) ----
    # The hybrid's failure mode: at plateau, peer sparse directions
    # decorrelate (SNR falls), direction_consensus drops, and the RDA's
    # radial restoration (1/consensus, capped by the PROGRESS-ramped
    # amplification) amplifies hardest exactly when the content is
    # noisiest — a positive feedback loop measured as growing-amplitude
    # loss oscillation at each arm's own plateau (gsplit ~11.9k,
    # gcsrda ~6.6k, 2026-08-19). These knobs condition the outer loop on
    # REAL-TIME telemetry instead of the static schedule:
    #   dynamic_consensus_amp — amplification above 1.0 is EARNED by
    #     measured consensus (smooth ramp from amp_floor to amp_full);
    #   dynamic_momentum_consensus — the momentum ceiling earns the same
    #     gate, blending RDA+momentum (high consensus regime) toward
    #     EF-dominant (low consensus regime);
    #   outer_gain_cap_ratio — trust region: the applied outer update is
    #     capped at ratio x the local inner window movement, bounding the
    #     outer/inner gain whatever its source;
    #   debt_leak_threshold/decay — conserve EF while it is fresh signal,
    #     leak it once debt/fresh exceeds the threshold (stale EF at
    #     plateau is noise re-injection, not conservation).
    dynamic_consensus_amp: bool = False
    consensus_amp_floor: float = 0.15
    consensus_amp_full: float = 0.5
    dynamic_momentum_consensus: bool = False
    outer_gain_cap_ratio: float = 0.0
    debt_leak_threshold: float = 0.0
    debt_leak_decay: float = 0.9

    def validate(self) -> None:
        for name, value in (
            ("density", self.density),
            ("sensitive_density", self.sensitive_density),
        ):
            if not (0.0 < value <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        if not (0.0 <= self.debt_density_ratio <= 1.0):
            raise ValueError("debt_density_ratio must be in [0, 1]")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.value_bits not in {2, 4, 8, 16, 32}:
            raise ValueError(f"unsupported value_bits={self.value_bits}")
        if not (0.0 < self.pull_lr <= 1.0):
            raise ValueError("pull_lr must be in (0, 1]")
        if self.ramp_boundaries < 1:
            raise ValueError("ramp_boundaries must be positive")
        if not (0.0 <= self.negative_momentum_decay <= 1.0):
            raise ValueError("negative_momentum_decay must be in [0, 1]")
        if not (0.0 <= self.sensitive_momentum_scale <= 1.0):
            raise ValueError("sensitive_momentum_scale must be in [0, 1]")
        if not (0.0 <= self.momentum_debt_credit_max <= 1.0):
            raise ValueError("momentum_debt_credit_max must be in [0, 1]")
        if self.consensus_amp_full <= self.consensus_amp_floor:
            raise ValueError(
                "consensus_amp_full must exceed consensus_amp_floor"
            )
        if self.outer_gain_cap_ratio < 0.0:
            raise ValueError("outer_gain_cap_ratio must be >= 0")
        if self.debt_leak_threshold < 0.0:
            raise ValueError("debt_leak_threshold must be >= 0")
        if not (0.0 <= self.debt_leak_decay <= 1.0):
            raise ValueError("debt_leak_decay must be in [0, 1]")


@dataclass
class _BlockPacket:
    """Local reconstruction plus the tensors used by the diagnostic collective."""

    numel: int
    n_blocks: int
    block_size: int
    dense: bool
    indices: torch.Tensor | None
    values: torch.Tensor
    scales: torch.Tensor
    reconstruction: torch.Tensor
    payload_bits: int


def _encode_block_packet(
    source: torch.Tensor,
    *,
    density: float,
    block_size: int,
    value_bits: int,
) -> _BlockPacket:
    flat = source.float().reshape(-1)
    numel = flat.numel()
    n_blocks = (numel + block_size - 1) // block_size
    padded_numel = n_blocks * block_size
    if padded_numel == numel:
        blocks = flat.view(n_blocks, block_size)
    else:
        padded = torch.zeros(
            padded_numel,
            dtype=torch.float32,
            device=flat.device,
        )
        padded[:numel].copy_(flat)
        blocks = padded.view(n_blocks, block_size)

    dense = density >= 1.0
    if dense:
        indices = None
        selected = blocks
        selected_count = numel
    else:
        k = min(block_size, max(1, int(math.ceil(block_size * density))))
        _, indices = blocks.abs().topk(k, dim=1, sorted=False)
        indices = indices.to(torch.int32).contiguous()
        selected = blocks.gather(1, indices.long())
        selected_count = n_blocks * k

    if value_bits == 32:
        values = selected.contiguous()
        scales = torch.empty(0, dtype=torch.float32, device=flat.device)
        dequantized = values
    elif value_bits == 16:
        values = selected.to(torch.float16).contiguous()
        scales = torch.empty(0, dtype=torch.float32, device=flat.device)
        dequantized = values.float()
    else:
        qmax = float((1 << (value_bits - 1)) - 1)
        scales = selected.abs().amax(dim=1).div(qmax).clamp(min=1e-12)
        values = (
            torch.round(selected / scales[:, None])
            .clamp(-qmax, qmax)
            .to(torch.int8)
            .contiguous()
        )
        dequantized = values.float() * scales[:, None]

    reconstructed_blocks = torch.zeros_like(blocks)
    if dense:
        reconstructed_blocks.copy_(dequantized)
    else:
        assert indices is not None
        reconstructed_blocks.scatter_(1, indices.long(), dequantized)
    reconstruction = reconstructed_blocks.reshape(-1)[:numel]

    payload_bits = selected_count * value_bits
    if not dense:
        index_bits = max(1, int(math.ceil(math.log2(block_size))))
        payload_bits += selected_count * index_bits
    if value_bits not in {16, 32}:
        payload_bits += n_blocks * 16
    return _BlockPacket(
        numel=numel,
        n_blocks=n_blocks,
        block_size=block_size,
        dense=dense,
        indices=indices,
        values=values,
        scales=scales,
        reconstruction=reconstruction,
        payload_bits=payload_bits,
    )


class RDACollective:
    """A transport usable anywhere `coupled_sparse_rda_collective` takes a group.

    Subclasses carry the outer step across boundaries a process group cannot
    reach. Only two primitives are needed, because the outer step's entire wire
    protocol is "how many peers are there" and "give me every peer's packed
    packet"; everything else is local arithmetic.

    Dispatch is by the EXPLICIT `is_rda_collective` capability flag, never by
    inheritance alone: making `BackboneRDACollective` a subclass silently
    rerouted the csrda outer lane's ~255MB-per-fragment gathers onto the
    relay (never sized for them) and wedged c32-atlas-c fleet-wide in
    `_block_for_pending` at the first heavy outer sync. A transport must OPT
    IN to receiving `coupled_sparse_rda_collective` traffic.
    """

    is_rda_collective = True

    def world_size(self) -> int:
        raise NotImplementedError

    def rank(self) -> int:
        raise NotImplementedError

    def all_gather(
        self,
        out_list: list[torch.Tensor],
        tensor: torch.Tensor,
    ) -> None:
        """Fill `out_list[i]` with peer i's copy of `tensor`, in rank order.

        Rank order is load-bearing: peer weights are indexed positionally, so a
        transport that returns peers in arrival order would silently apply the
        wrong weight to each peer.
        """
        raise NotImplementedError


def _rda_world_size(group) -> int:
    if getattr(group, "is_rda_collective", False):
        return int(group.world_size())
    return int(dist.get_world_size(group))


def _rda_all_gather(out_list, tensor, group) -> None:
    if getattr(group, "is_rda_collective", False):
        group.all_gather(out_list, tensor)
        return
    dist.all_gather(out_list, tensor, group=group)


def _gather_block_packets(
    packets: Mapping[str, _BlockPacket],
    *,
    group,
) -> tuple[dict[str, list[torch.Tensor]], int, int]:
    """Gather all fragment packets in three packed collectives at most."""
    if not packets:
        return {}, 0, 0
    world_size = _rda_world_size(group)
    packet_keys = list(packets)
    packet_values = [packets[key].values.reshape(-1) for key in packet_keys]
    packed_values = torch.cat(packet_values).contiguous()
    gathered_values = [torch.empty_like(packed_values) for _ in range(world_size)]
    _rda_all_gather(gathered_values, packed_values, group)
    collective_calls = 1

    scale_parts = [
        packets[key].scales.reshape(-1)
        for key in packet_keys
        if packets[key].scales.numel()
    ]
    if scale_parts:
        packed_scales = torch.cat(scale_parts).contiguous()
        gathered_scales = [torch.empty_like(packed_scales) for _ in range(world_size)]
        _rda_all_gather(gathered_scales, packed_scales, group)
        collective_calls += 1
    else:
        packed_scales = torch.empty(
            0,
            dtype=torch.float32,
            device=packed_values.device,
        )
        gathered_scales = [packed_scales] * world_size

    index_parts = [
        packets[key].indices.reshape(-1)
        for key in packet_keys
        if packets[key].indices is not None
    ]
    if index_parts:
        packed_indices = torch.cat(index_parts).contiguous()
        gathered_indices = [torch.empty_like(packed_indices) for _ in range(world_size)]
        _rda_all_gather(gathered_indices, packed_indices, group)
        collective_calls += 1
    else:
        packed_indices = torch.empty(
            0,
            dtype=torch.int32,
            device=packed_values.device,
        )
        gathered_indices = [packed_indices] * world_size

    result = {key: [] for key in packet_keys}
    for peer_id in range(world_size):
        value_offset = 0
        scale_offset = 0
        index_offset = 0
        for key in packet_keys:
            packet = packets[key]
            value_count = packet.values.numel()
            values = gathered_values[peer_id][
                value_offset : value_offset + value_count
            ].reshape_as(packet.values)
            value_offset += value_count

            if packet.scales.numel():
                scale_count = packet.scales.numel()
                scales = gathered_scales[peer_id][
                    scale_offset : scale_offset + scale_count
                ].reshape_as(packet.scales)
                scale_offset += scale_count
            else:
                scales = packet.scales

            if packet.indices is not None:
                index_count = packet.indices.numel()
                indices = gathered_indices[peer_id][
                    index_offset : index_offset + index_count
                ].reshape_as(packet.indices)
                index_offset += index_count
            else:
                indices = None

            if packet.values.dtype == torch.int8:
                selected = values.float() * scales[:, None]
            else:
                selected = values.float()
            blocks = torch.zeros(
                (packet.n_blocks, packet.block_size),
                dtype=torch.float32,
                device=values.device,
            )
            if indices is None:
                blocks.copy_(selected)
            else:
                blocks.scatter_(1, indices.long(), selected)
            result[key].append(blocks.reshape(-1)[: packet.numel])

    packed_buffer_bytes = (
        packed_values.numel() * packed_values.element_size()
        + packed_scales.numel() * packed_scales.element_size()
        + packed_indices.numel() * packed_indices.element_size()
    )
    return result, collective_calls, packed_buffer_bytes


def _mapping_norm(
    values: Mapping[str, torch.Tensor], keys: Sequence[str]
) -> torch.Tensor:
    if not keys:
        raise ValueError("cannot compute a norm over an empty mapping")
    first = values[keys[0]]
    squared = torch.zeros((), dtype=torch.float32, device=first.device)
    for key in keys:
        squared.add_(values[key].float().square().sum())
    return squared.sqrt()


def _mapping_dot(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    keys: Sequence[str],
) -> torch.Tensor:
    if not keys:
        raise ValueError("cannot compute a dot product over an empty mapping")
    first = left[keys[0]]
    result = torch.zeros((), dtype=torch.float32, device=first.device)
    for key in keys:
        result.add_(torch.sum(left[key].float() * right[key].float()))
    return result


def _mapping_cosine(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    keys: Sequence[str],
) -> torch.Tensor:
    if not keys:
        raise ValueError("cannot compute cosine over an empty mapping")
    left_norm = _mapping_norm(left, keys)
    right_norm = _mapping_norm(right, keys)
    denom = left_norm * right_norm
    if float(denom.item()) <= torch.finfo(torch.float32).tiny:
        return torch.zeros((), dtype=torch.float32, device=left_norm.device)
    return (_mapping_dot(left, right, keys) / denom).clamp(-1.0, 1.0)


def _mapping_cosine_from_norms(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    keys: Sequence[str],
    *,
    left_norm: torch.Tensor,
    right_norm: torch.Tensor,
) -> torch.Tensor:
    denom = left_norm * right_norm
    if float(denom.item()) <= torch.finfo(torch.float32).tiny:
        return torch.zeros((), dtype=torch.float32, device=left_norm.device)
    return (_mapping_dot(left, right, keys) / denom).clamp(-1.0, 1.0)


def _mapping_scale_(
    values: Mapping[str, torch.Tensor],
    keys: Sequence[str],
    scale: torch.Tensor,
) -> None:
    for key in keys:
        values[key].mul_(scale.to(dtype=values[key].dtype))


def _mapping_positive_momentum_debt_credit_scale(
    debt: Mapping[str, torch.Tensor],
    momentum: Mapping[str, torch.Tensor],
    keys: Sequence[str],
    *,
    max_scale: float,
) -> torch.Tensor:
    if not (0.0 <= max_scale <= 1.0):
        raise ValueError("max_scale must be in [0, 1]")
    if max_scale == 0.0:
        return torch.zeros((), dtype=torch.float32, device=debt[keys[0]].device)
    momentum_norm_sq = _mapping_dot(momentum, momentum, keys)
    if float(momentum_norm_sq.item()) <= torch.finfo(torch.float32).tiny:
        return torch.zeros((), dtype=torch.float32, device=momentum_norm_sq.device)
    projection = _mapping_dot(debt, momentum, keys) / momentum_norm_sq
    return projection.clamp(0.0, float(max_scale))


def _mapping_maximum_debt_scale(
    momentum: Mapping[str, torch.Tensor],
    debt: Mapping[str, torch.Tensor],
    keys: Sequence[str],
    *,
    cap: torch.Tensor,
) -> torch.Tensor:
    momentum_norm = _mapping_norm(momentum, keys)
    debt_norm = _mapping_norm(debt, keys)
    full_squared = (
        momentum_norm.square()
        + debt_norm.square()
        + 2.0 * _mapping_dot(momentum, debt, keys)
    ).clamp(min=0.0)
    if bool(full_squared.sqrt() <= cap):
        return torch.ones((), dtype=torch.float32, device=cap.device)
    if bool(momentum_norm > cap):
        return torch.zeros((), dtype=torch.float32, device=cap.device)
    a = debt_norm.square()
    if float(a.item()) <= torch.finfo(torch.float32).tiny:
        return torch.ones((), dtype=torch.float32, device=cap.device)
    b = _mapping_dot(momentum, debt, keys)
    c = momentum_norm.square() - cap.square()
    root = (-b + torch.sqrt(torch.clamp(b.square() - a * c, min=0.0))) / a
    return root.clamp(0.0, 1.0)


# The coupled Sparse-RDA apply algebra is versioned: the semantic hash
# (WSC_CSRDA_MERGE.md §2.4) includes this integer, so any change to the
# post-merge math or its iteration order MUST bump it — two boxes running
# different apply algebra over identical committed bytes would fork
# replicated state with nothing raising.
CSRDA_APPLY_ABI = 1


@dataclass
class _FragmentEncoding:
    """Everything the local-encode phase produces, shared verbatim by the
    gather path, the relay-merge path and ordered replay."""

    views_by_key: dict
    normal_keys: list
    sensitive_keys: list
    param_views: dict
    ref_views: dict
    debt_views: dict
    momentum_views: dict
    deltas: dict
    host_state_writeback: dict
    fresh_norms: dict
    debt_norms: dict
    local_alignment: dict
    debt_offer_scales: dict
    fresh_packets: dict
    debt_packets: dict
    local_fresh_transmitted: dict
    local_debt_transmitted: dict
    payload_bits: int
    normal_sparse_norm: torch.Tensor
    progress: float
    # Per-lane fresh magnitude REPORTED on the wire (summary slot 0). Equal
    # to `fresh_norms` except for the exact-zero-window shape, where it is
    # the window an in-call replay banked into debt (see
    # `_encode_fragment_lanes`). None = same object as fresh_norms.
    raw_norms: dict | None = None

    def __post_init__(self) -> None:
        if self.raw_norms is None:
            self.raw_norms = self.fresh_norms


def _encode_fragment_lanes(
    *,
    parameters,
    fragment_views,
    sensitive_names,
    references,
    debts,
    momentum_buffers,
    boundary_index,
    config,
    encode_packets: bool = True,
    banked_fresh_norms: Mapping[str, torch.Tensor] | None = None,
) -> _FragmentEncoding:
    """Local phase of the boundary: views, deltas, norms, offer scales and
    (optionally) the codec packets. Pure code motion from the collective —
    the gather path's numerics are pinned by suites and must not move.

    ``encode_packets=False`` is the replay/excluded shape: no packets are
    built and the local transmitted reconstructions are exact zeros, which
    is precisely the conserved-debt accounting an excluded contributor needs
    (WSC_CSRDA_MERGE.md §5.2).

    ``banked_fresh_norms`` (per lane): the fresh window an ordered replay
    banked into debt EARLIER IN THE SAME CALL (the replay's exclusion
    apply snaps the shadow params to the replayed reference at
    ``pull_lr == 1``, so the current window it leaves behind is exactly
    zero). With the EF fold that banked window is precisely what this
    offer ships, so it is the honest fresh magnitude to report."""
    deltas: dict[str, torch.Tensor] = {}
    debt_views: dict[str, torch.Tensor] = {}
    momentum_views: dict[str, torch.Tensor] = {}
    param_views: dict[str, torch.Tensor] = {}
    ref_views: dict[str, torch.Tensor] = {}
    views_by_key: dict[str, TensorFragmentView] = {}
    # key -> (ref, debt, momentum) host views, present only for state that had
    # to be staged onto the compute device. Empty when state is already there.
    _host_state_writeback: dict[str, tuple] = {}
    normal_keys: list[str] = []
    sensitive_keys: list[str] = []

    for view in fragment_views:
        if view.name not in parameters:
            raise KeyError(f"missing parameter {view.name!r}")
        if (
            view.name not in references
            or view.name not in debts
            or view.name not in momentum_buffers
        ):
            raise KeyError(f"fragment state was not initialized for {view.name!r}")
        key = view.key
        if key in views_by_key:
            raise ValueError(f"duplicate fragment view {key!r}")
        views_by_key[key] = view
        param_view = view.select(parameters[view.name])
        ref_view = view.select(references[view.name])
        debt_view = view.select(debts[view.name])
        momentum_view = view.select(momentum_buffers[view.name])
        if not (
            param_view.shape == ref_view.shape == debt_view.shape == momentum_view.shape
        ):
            raise ValueError(f"state shape mismatch for {key!r}")
        # Sync state may be host resident (`state_device=cpu`) while the
        # parameter lives on the accelerator. Stage this fragment's state onto
        # the parameter's device so the arithmetic below has one device, and
        # remember the host view so the mutated buffers can be written back.
        # `.to()` is a no-op when the devices already match, so the
        # `state_device=gpu` path is unchanged.
        compute_device = param_view.device
        if ref_view.device != compute_device:
            _host_state_writeback[key] = (ref_view, debt_view, momentum_view)
            ref_view = ref_view.to(compute_device)
            debt_view = debt_view.to(compute_device)
            momentum_view = momentum_view.to(compute_device)
        param_views[key] = param_view
        ref_views[key] = ref_view
        debt_views[key] = debt_view
        momentum_views[key] = momentum_view
        deltas[key] = param_view.float().sub(ref_view.float())
        if view.name in sensitive_names:
            sensitive_keys.append(key)
        else:
            normal_keys.append(key)

    fresh_norms: dict[str, torch.Tensor] = {}
    debt_norms: dict[str, torch.Tensor] = {}
    local_alignment: dict[str, dict[str, torch.Tensor]] = {}
    for lane, keys in (("normal", normal_keys), ("sensitive", sensitive_keys)):
        if keys:
            fresh_norms[lane] = _mapping_norm(deltas, keys)
            debt_norms[lane] = _mapping_norm(debt_views, keys)
            momentum_norm = _mapping_norm(momentum_views, keys)
            local_alignment[lane] = {
                "raw_momentum_cos": _mapping_cosine_from_norms(
                    deltas,
                    momentum_views,
                    keys,
                    left_norm=fresh_norms[lane],
                    right_norm=momentum_norm,
                ),
                "raw_debt_cos": _mapping_cosine_from_norms(
                    deltas,
                    debt_views,
                    keys,
                    left_norm=fresh_norms[lane],
                    right_norm=debt_norms[lane],
                ),
                "debt_momentum_cos": _mapping_cosine_from_norms(
                    debt_views,
                    momentum_views,
                    keys,
                    left_norm=debt_norms[lane],
                    right_norm=momentum_norm,
                ),
            }

    progress = (
        1.0
        if config.ramp_boundaries <= 1
        else min(1.0, (boundary_index - 1) / float(config.ramp_boundaries - 1))
    )
    debt_offer_cap = _linear_ramp(
        config.debt_offer_cap_start,
        config.debt_offer_cap_end,
        progress,
    )
    debt_offer_scales: dict[str, torch.Tensor] = {}
    for lane in fresh_norms:
        debt_offer_scales[lane] = offered_debt_scale(
            fresh_norm=fresh_norms[lane],
            debt_norm=debt_norms[lane],
            offer_cap_ratio=(
                debt_offer_cap
                * (config.sensitive_momentum_scale if lane == "sensitive" else 1.0)
            ),
        )

    # NORMAL-LANE ENCODE UNIT (51ef trunk-lane incident, 2026-09-02). The
    # unit-direction encode divides the fresh window AND the folded EF by
    # the fresh norm. An EXACTLY zero window is an ordinary operating
    # condition, not a numerical fault: an ordered replay earlier in this
    # same call snapped the shadow params to the replayed reference
    # (pull_lr == 1) and banked the whole local window into debt; an
    # untouched/converged fragment; a paused box. Dividing the banked EF
    # by the 1e-24 clamp produced ~1e21 packet values whose squares
    # overflow float32 in `normal_sparse_norm` (slot0=0.0, slot1=inf) and
    # the normative-summary gate QUARANTINED the offer -- on every box of
    # the same depth-2 stagger parity at once, which left rounds never-born
    # fleet-wide. The unit is a pure scale convention (the relay
    # renormalises every packet by its own q; local consumption multiplies
    # back by the same unit), so only the REPORTED raw norm has to be
    # right: with the EF fold, the banked window is exactly what this offer
    # ships, so it is the honest fresh magnitude (the same number a box
    # whose skipped boundary resolved terminal reports for the same
    # window). A genuinely non-finite window is NOT zero and still flows
    # into the normative gate (loud quarantine).
    raw_norms: dict[str, torch.Tensor] = dict(fresh_norms)
    encode_norms: dict[str, torch.Tensor] = dict(fresh_norms)
    fold_ef = config.debt_density_ratio == 0.0
    # Per-lane EF fold switch: the normal lane may NOT fold when it has no
    # magnitude to report (below) -- the relay scales every merged normal
    # direction by the cohort mean of slot 0, so a direction shipped under
    # a zero reported magnitude would be debited locally (transmitted !=
    # 0) yet applied at zero by the fleet: a conservation leak (Review
    # review r1). Such a box offers a TRUE zero packet and keeps its EF
    # until a window with a real (fresh or banked) magnitude exists.
    fold_normal_ef = fold_ef
    if "normal" in fresh_norms and float(fresh_norms["normal"].item()) == 0.0:
        _banked = (banked_fresh_norms or {}).get("normal")
        _banked_value = float(_banked) if _banked is not None else 0.0
        _zero = fresh_norms["normal"]
        if fold_ef and math.isfinite(_banked_value) and _banked_value > 0.0:
            _unit = torch.full_like(_zero, _banked_value)
            raw_norms["normal"] = _unit
            encode_norms["normal"] = _unit
        else:
            # Untouched/converged fragment (with or without residual EF):
            # a legitimate ZERO contribution -- finite summary, zero
            # packets, nothing transmitted, nothing debited.
            encode_norms["normal"] = torch.ones_like(_zero)
            fold_normal_ef = False

    fresh_packets: dict[str, _BlockPacket] = {}
    debt_packets: dict[str, _BlockPacket] = {}
    local_fresh_transmitted: dict[str, torch.Tensor] = {}
    local_debt_transmitted: dict[str, torch.Tensor] = {}
    payload_bits = 0
    if encode_packets:
        for key in normal_keys + sensitive_keys:
            lane = "sensitive" if key in sensitive_keys else "normal"
            if lane == "normal":
                source = deltas[key].div(encode_norms[lane].clamp(min=1e-24))
                density = config.density
            else:
                source = deltas[key]
                density = (1.0 if views_by_key[key].name.split("::", 1)[0] in config.dense_sensitive_names
                           else config.sensitive_density)
            source = fold_local_ef_into_source(
                source,
                debt_views[key],
                fold=(fold_normal_ef if lane == "normal" else fold_ef),
                scale=(
                    encode_norms[lane].clamp(min=1e-24)
                    if lane == "normal"
                    else None
                ),
            )
            fresh_packet = _encode_block_packet(
                source,
                density=density,
                block_size=config.block_size,
                value_bits=config.value_bits,
            )
            fresh_packets[key] = fresh_packet
            if lane == "normal":
                local_fresh_transmitted[key] = fresh_packet.reconstruction.reshape_as(
                    deltas[key]
                ).mul(encode_norms[lane])
            else:
                local_fresh_transmitted[key] = fresh_packet.reconstruction.reshape_as(
                    deltas[key]
                )
            payload_bits += fresh_packet.payload_bits

            debt_density = config.density * config.debt_density_ratio
            if lane == "sensitive":
                debt_density = (1.0 if views_by_key[key].name.split("::", 1)[0] in config.dense_sensitive_names
                                and config.debt_density_ratio > 0.0
                                else config.sensitive_density * config.debt_density_ratio)
            if debt_density > 0.0:
                offered = debt_views[key].float().mul(debt_offer_scales[lane])
                debt_packet = _encode_block_packet(
                    offered,
                    density=min(1.0, debt_density),
                    block_size=config.block_size,
                    value_bits=config.value_bits,
                )
                debt_packets[key] = debt_packet
                local_debt_transmitted[key] = debt_packet.reconstruction.reshape_as(
                    deltas[key]
                )
                payload_bits += debt_packet.payload_bits
            else:
                local_debt_transmitted[key] = torch.zeros_like(deltas[key])
    else:
        # Excluded/replay accounting: nothing was transmitted into this
        # round's merge, so the conserved-debt update must see exact zeros.
        for key in normal_keys + sensitive_keys:
            local_fresh_transmitted[key] = torch.zeros_like(deltas[key])
            local_debt_transmitted[key] = torch.zeros_like(deltas[key])

    normal_sparse_norm = torch.zeros(
        (),
        dtype=torch.float32,
        device=deltas[(normal_keys or sensitive_keys)[0]].device,
    )
    if normal_keys and encode_packets:
        for key in normal_keys:
            normal_sparse_norm.add_(fresh_packets[key].reconstruction.square().sum())
        normal_sparse_norm.sqrt_()

    return _FragmentEncoding(
        views_by_key=views_by_key,
        normal_keys=normal_keys,
        sensitive_keys=sensitive_keys,
        param_views=param_views,
        ref_views=ref_views,
        debt_views=debt_views,
        momentum_views=momentum_views,
        deltas=deltas,
        host_state_writeback=_host_state_writeback,
        fresh_norms=fresh_norms,
        debt_norms=debt_norms,
        local_alignment=local_alignment,
        debt_offer_scales=debt_offer_scales,
        fresh_packets=fresh_packets,
        debt_packets=debt_packets,
        local_fresh_transmitted=local_fresh_transmitted,
        local_debt_transmitted=local_debt_transmitted,
        payload_bits=payload_bits,
        normal_sparse_norm=normal_sparse_norm,
        progress=progress,
        raw_norms=raw_norms,
    )


def _apply_merged_fragment(
    enc: _FragmentEncoding,
    *,
    fragment_views,
    fresh_merged: dict,
    debt_merged: dict,
    rda_metrics: dict,
    peer_alignment_stats: dict,
    boundary_index: int,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool,
    debt_pressure_ages,
    included: bool = True,
    payload_bits: int = 0,
    collective_calls: int = 1,
    packed_collective_buffer_bytes: int = 0,
) -> dict:
    """Post-merge apply: §2.1 step 4, shared verbatim by the gather path, the
    relay-merge path and ordered replay. `included=False` zeroes the local
    transmitted reconstructions so the whole delta stays conserved in debt
    (exclusion semantics, WSC_CSRDA_MERGE.md §5.2). Any change here MUST
    bump CSRDA_APPLY_ABI."""
    views_by_key = enc.views_by_key
    normal_keys = enc.normal_keys
    sensitive_keys = enc.sensitive_keys
    param_views = enc.param_views
    ref_views = enc.ref_views
    debt_views = enc.debt_views
    momentum_views = enc.momentum_views
    deltas = enc.deltas
    fresh_norms = enc.fresh_norms
    debt_norms = enc.debt_norms
    debt_offer_scales = enc.debt_offer_scales
    if included:
        local_fresh_transmitted = enc.local_fresh_transmitted
        local_debt_transmitted = enc.local_debt_transmitted
    else:
        local_fresh_transmitted = {
            key: torch.zeros_like(enc.deltas[key])
            for key in normal_keys + sensitive_keys
        }
        local_debt_transmitted = {
            key: torch.zeros_like(enc.deltas[key])
            for key in normal_keys + sensitive_keys
        }

    accepted_debt_scales: dict[str, torch.Tensor] = {}
    momentum_debt_credits: dict[str, torch.Tensor] = {}
    lane_metrics: dict[str, torch.Tensor | float] = {}
    for lane, keys in (("normal", normal_keys), ("sensitive", sensitive_keys)):
        if not keys:
            continue
        fresh_norm = _mapping_norm(fresh_merged, keys)
        old_momentum_cos = _mapping_cosine(fresh_merged, momentum_views, keys)
        offered_debt_fresh_cos = _mapping_cosine(fresh_merged, debt_merged, keys)
        offered_debt_old_momentum_cos = _mapping_cosine(
            debt_merged, momentum_views, keys
        )
        coefficients = coupled_memory_coefficients(
            boundary_index=boundary_index,
            ramp_boundaries=config.ramp_boundaries,
            fresh_momentum_cos=finite_float(old_momentum_cos),
            momentum_start=config.momentum_start,
            momentum_end=config.momentum_end,
            momentum_alignment_floor=config.momentum_alignment_floor,
            momentum_alignment_full=config.momentum_alignment_full,
            momentum_cap_start=config.momentum_cap_start,
            momentum_cap_end=config.momentum_cap_end,
            debt_offer_cap_start=config.debt_offer_cap_start,
            debt_offer_cap_end=config.debt_offer_cap_end,
            combined_stale_cap_start=config.combined_stale_cap_start,
            combined_stale_cap_end=config.combined_stale_cap_end,
            rda_max_amplification_start=config.rda_max_amplification_start,
            rda_max_amplification_end=config.rda_max_amplification_end,
        )
        sensitivity_scale = (
            config.sensitive_momentum_scale if lane == "sensitive" else 1.0
        )
        effective_momentum = (
            0.0
            if force_fresh_only
            else coefficients.effective_momentum * sensitivity_scale
        )
        _lane_consensus = (
            telemetry_float(rda_metrics["direction_consensus"])[0]
            if (lane == "normal" and "direction_consensus" in rda_metrics)
            else None
        )
        if (
            config.dynamic_momentum_consensus
            and _lane_consensus is not None
        ):
            # Regime blend: high consensus -> RDA+momentum dominant, low
            # consensus -> momentum fades toward the EF-dominant regime.
            # Deterministic across peers: consensus comes from the shared
            # merge, never from local state.
            effective_momentum *= consensus_amp_gate(
                _lane_consensus,
                config.consensus_amp_floor,
                config.consensus_amp_full,
            )
        if float(old_momentum_cos.item()) < 0.0:
            _mapping_scale_(
                momentum_views,
                keys,
                torch.as_tensor(
                    config.negative_momentum_decay,
                    dtype=torch.float32,
                    device=fresh_norm.device,
                ),
            )
        for key in keys:
            momentum_views[key].mul_(effective_momentum).add_(fresh_merged[key])
        momentum_contribution = {
            key: momentum_views[key].float().mul(effective_momentum) for key in keys
        }
        momentum_cap = fresh_norm.mul(
            coefficients.momentum_cap_ratio * sensitivity_scale
        )
        momentum_norm = _mapping_norm(momentum_contribution, keys)
        momentum_scale = torch.clamp(
            momentum_cap / momentum_norm.clamp(min=torch.finfo(torch.float32).tiny),
            max=1.0,
        )
        _mapping_scale_(momentum_contribution, keys, momentum_scale)
        _mapping_scale_(momentum_views, keys, momentum_scale)

        debt_norm_before = _mapping_norm(debt_merged, keys)
        debt_cap = fresh_norm.mul(coefficients.debt_offer_cap_ratio * sensitivity_scale)
        debt_pre_scale = torch.clamp(
            debt_cap / debt_norm_before.clamp(min=torch.finfo(torch.float32).tiny),
            max=1.0,
        )
        _mapping_scale_(debt_merged, keys, debt_pre_scale)
        stale_cap = fresh_norm.mul(
            coefficients.combined_stale_cap_ratio * sensitivity_scale
        )
        debt_stale_scale = _mapping_maximum_debt_scale(
            momentum_contribution,
            debt_merged,
            keys,
            cap=stale_cap,
        )
        _mapping_scale_(debt_merged, keys, debt_stale_scale)
        accepted_debt_scale = debt_pre_scale * debt_stale_scale
        accepted_debt_scales[lane] = accepted_debt_scale

        accepted_debt_momentum_cos = _mapping_cosine(
            debt_merged, momentum_contribution, keys
        )
        credit_scale = _mapping_positive_momentum_debt_credit_scale(
            debt_views,
            momentum_contribution,
            keys,
            max_scale=config.momentum_debt_credit_max,
        )
        for key in keys:
            momentum_debt_credits[key] = momentum_contribution[key].mul(credit_scale)

        updates: dict[str, torch.Tensor] = {}
        for key in keys:
            updates[key] = (
                fresh_merged[key] + momentum_contribution[key] + debt_merged[key]
            )
        outer_gain_scale = torch.ones(
            (), dtype=torch.float32, device=fresh_norm.device
        )
        if (
            config.outer_gain_cap_ratio > 0.0
            and lane == "normal"
            and "rda_mean_raw_norm" in rda_metrics
        ):
            # Trust region on the OUTER loop: the applied update may not
            # exceed ratio x the fleet-mean inner window movement. Uses the
            # merge's mean_raw_norm — identical on every peer — never local
            # deltas, which would fork the shared references. Debt and
            # momentum books scale by the same factor so conservation
            # accounting matches what was actually applied.
            _inner_norm = rda_metrics["rda_mean_raw_norm"].to(
                fresh_norm.device
            )
            _pre_norm = _mapping_norm(updates, keys)
            outer_gain_scale = torch.clamp(
                (config.outer_gain_cap_ratio * _inner_norm)
                / _pre_norm.clamp(min=torch.finfo(torch.float32).tiny),
                max=1.0,
            )
            _mapping_scale_(updates, keys, outer_gain_scale)
            _mapping_scale_(debt_merged, keys, outer_gain_scale)
            _mapping_scale_(momentum_views, keys, outer_gain_scale)
            _mapping_scale_(momentum_contribution, keys, outer_gain_scale)
            for key in keys:
                momentum_debt_credits[key] = momentum_debt_credits[key].mul(
                    outer_gain_scale
                )
            accepted_debt_scales[lane] = (
                accepted_debt_scales[lane] * outer_gain_scale
            )
        for key in keys:
            view = views_by_key[key]
            new_ref = ref_views[key].float().add(updates[key], alpha=config.outer_lr)
            ref_views[key].copy_(new_ref.to(dtype=ref_views[key].dtype))
            target = new_ref.to(dtype=param_views[key].dtype)
            if config.pull_lr >= 1.0:
                param_views[key].copy_(target)
            else:
                param_views[key].add_(
                    target.sub(param_views[key]), alpha=config.pull_lr
                )

        applied_norm = _mapping_norm(updates, keys)
        accepted_debt_norm = _mapping_norm(debt_merged, keys)
        accepted_momentum_norm = _mapping_norm(momentum_contribution, keys)
        momentum_debt_credit_norm = _mapping_norm(momentum_debt_credits, keys)
        lane_metrics.update(
            {
                f"{lane}_fresh_norm": fresh_norm,
                f"{lane}_fresh_momentum_cos": old_momentum_cos,
                f"{lane}_offered_debt_fresh_cos": offered_debt_fresh_cos,
                f"{lane}_offered_debt_old_momentum_cos": (
                    offered_debt_old_momentum_cos
                ),
                f"{lane}_accepted_debt_momentum_cos": (accepted_debt_momentum_cos),
                f"{lane}_effective_momentum": effective_momentum,
                f"{lane}_momentum_scale": momentum_scale,
                f"{lane}_momentum_fresh_ratio": accepted_momentum_norm
                / fresh_norm.clamp(min=torch.finfo(torch.float32).tiny),
                f"{lane}_debt_norm": debt_norms[lane],
                f"{lane}_debt_fresh_ratio": debt_norms[lane]
                / fresh_norms[lane].clamp(min=torch.finfo(torch.float32).tiny),
                f"{lane}_debt_offer_scale": debt_offer_scales[lane],
                f"{lane}_accepted_debt_scale": accepted_debt_scale,
                f"{lane}_accepted_debt_fresh_ratio": accepted_debt_norm
                / fresh_norm.clamp(min=torch.finfo(torch.float32).tiny),
                f"{lane}_momentum_debt_credit_scale": credit_scale,
                f"{lane}_momentum_debt_credit_norm": momentum_debt_credit_norm,
                f"{lane}_momentum_debt_credit_debt_ratio": (
                    momentum_debt_credit_norm
                    / debt_norms[lane].clamp(min=torch.finfo(torch.float32).tiny)
                ),
                f"{lane}_applied_fresh_ratio": applied_norm
                / fresh_norm.clamp(min=torch.finfo(torch.float32).tiny),
                f"{lane}_combined_stale_cap_ratio": (
                    coefficients.combined_stale_cap_ratio * sensitivity_scale
                ),
                f"{lane}_outer_gain_scale": outer_gain_scale,
            }
        )
        for name, stats in peer_alignment_stats.get(lane, {}).items():
            lane_metrics[f"{lane}_local_{name}_mean"] = stats[0]
            lane_metrics[f"{lane}_local_{name}_min"] = stats[1]
            lane_metrics[f"{lane}_local_{name}_max"] = stats[2]

    for key in normal_keys + sensitive_keys:
        lane = "sensitive" if key in sensitive_keys else "normal"
        next_debt = conserved_debt_update(
            debt_views[key],
            deltas[key],
            local_fresh_transmitted[key],
            local_debt_transmitted[key],
            accepted_debt_scale=accepted_debt_scales[lane],
            momentum_credit=momentum_debt_credits[key],
        )
        debt_views[key].copy_(next_debt.to(dtype=debt_views[key].dtype))

        if debt_pressure_ages is not None:
            local_fresh_norm = deltas[key].float().norm()
            local_debt_norm = next_debt.float().norm()
            pressure = bool(
                local_debt_norm
                > local_fresh_norm.clamp(min=torch.finfo(torch.float32).tiny)
            )
            debt_pressure_ages[key] = (
                int(debt_pressure_ages.get(key, 0)) + 1 if pressure else 0
            )
            if (
                config.debt_leak_threshold > 0.0
                and debt_pressure_ages[key] > config.debt_leak_threshold
            ):
                # Sustained debt pressure = the EF store outweighs fresh
                # signal boundary after boundary (the plateau regime).
                # Conserving it verbatim re-injects stale noise forever;
                # leak it geometrically instead. Local-only state — the
                # shared references are untouched, so peer refs stay
                # identical.
                debt_views[key].mul_(config.debt_leak_decay)

    all_keys = normal_keys + sensitive_keys
    raw_norm = _mapping_norm(deltas, all_keys)
    transmitted_fresh_norm = _mapping_norm(local_fresh_transmitted, all_keys)
    raw_codec_dot = _mapping_dot(deltas, local_fresh_transmitted, all_keys)
    raw_codec_cos = raw_codec_dot / (
        raw_norm.mul(transmitted_fresh_norm).clamp(min=torch.finfo(torch.float32).tiny)
    )
    next_debt_norm = _mapping_norm(debt_views, all_keys)

    metrics: dict[str, float | int | str] = {
        "boundary_index": int(boundary_index),
        "tensor_views": len(fragment_views),
        "normal_views": len(normal_keys),
        "sensitive_views": len(sensitive_keys),
        "params": sum(param_views[key].numel() for key in all_keys),
        "payload_bytes": int(math.ceil(payload_bits / 8.0)),
        "collective_calls": collective_calls,
        "packed_collective_buffer_bytes": packed_collective_buffer_bytes,
        "raw_norm": finite_float(raw_norm),
        "fresh_codec_cos": finite_float(raw_codec_cos),
        "next_debt_norm": finite_float(next_debt_norm),
        "next_debt_raw_ratio": (
            finite_float(
                next_debt_norm / raw_norm.clamp(min=torch.finfo(torch.float32).tiny)
            )
            if float(raw_norm) > 0.0
            else 0.0
        ),
        "force_fresh_only": int(force_fresh_only),
        "view_keys": ",".join(view.key for view in fragment_views),
    }
    if debt_pressure_ages is not None:
        active_ages = [int(debt_pressure_ages.get(key, 0)) for key in all_keys]
        metrics["max_debt_pressure_age"] = max(active_ages, default=0)
        metrics["mean_debt_pressure_age"] = (
            sum(active_ages) / float(len(active_ages)) if active_ages else 0.0
        )
    nonfinite_metrics = 0
    for name, value in rda_metrics.items():
        metrics[name], bad = telemetry_float(value)
        nonfinite_metrics += int(bad)
    for name, value in lane_metrics.items():
        metrics[name], bad = telemetry_float(value)
        nonfinite_metrics += int(bad)
    # Visible, not swallowed: a rising count means a real numerical problem,
    # a steady small one means fragments are converged or idle.
    metrics["nonfinite_metrics"] = nonfinite_metrics
    metrics["included"] = int(included)
    # Publish the staged state back to its host buffers. References, debts and
    # momentum are all mutated in place above; dropping any one of them would
    # silently reset that lane's error feedback every boundary, which is
    # exactly the kind of failure that shows up as slow quality loss rather
    # than an exception.
    for key, (host_ref, host_debt, host_momentum) in enc.host_state_writeback.items():
        host_ref.copy_(ref_views[key])
        host_debt.copy_(debt_views[key])
        host_momentum.copy_(momentum_views[key])
    return metrics


@torch.no_grad()
def coupled_sparse_rda_collective(
    *,
    parameters: Mapping[str, torch.Tensor],
    fragment_views: Sequence[TensorFragmentView],
    sensitive_names: frozenset[str],
    group,
    references: dict[str, torch.Tensor],
    debts: dict[str, torch.Tensor],
    momentum_buffers: dict[str, torch.Tensor],
    debt_pressure_ages: dict[str, int] | None = None,
    boundary_index: int,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool = False,
    applied_seq: int = 0,
    ref_chain: int | None = None,
) -> tuple[int, int, dict[str, float | int | str]]:
    """Synchronize one fragment with separate fresh and compression-debt lanes.

    This is a diagnostic collective implementation. Production uses the same
    math with packed asynchronous RPC transport.
    """
    config.validate()
    # Relay-merge dispatch FIRST — before `_rda_world_size`, which only
    # understands process groups and `is_rda_collective` transports and whose
    # fall-through (`group.size()`) is exactly how the dead interim transport
    # died silently (WSC_CSRDA_MERGE.md §0). Opt-in by explicit capability
    # flag, never by inheritance — the `is_rda_collective` lesson.
    if getattr(group, "is_csrda_merge_transport", False):
        return _csrda_merge_exchange(
            parameters=parameters,
            fragment_views=fragment_views,
            sensitive_names=sensitive_names,
            group=group,
            references=references,
            debts=debts,
            momentum_buffers=momentum_buffers,
            debt_pressure_ages=debt_pressure_ages,
            boundary_index=boundary_index,
            config=config,
            force_fresh_only=force_fresh_only,
            applied_seq=applied_seq,
            ref_chain=ref_chain,
        )
    if group is None or _rda_world_size(group) <= 1:
        return 0, 0, {}
    if boundary_index < 1:
        raise ValueError("boundary_index must be one-based")
    if not fragment_views:
        return 0, 0, {}

    world_size = _rda_world_size(group)
    enc = _encode_fragment_lanes(
        parameters=parameters,
        fragment_views=fragment_views,
        sensitive_names=sensitive_names,
        references=references,
        debts=debts,
        momentum_buffers=momentum_buffers,
        boundary_index=boundary_index,
        config=config,
    )
    normal_keys = enc.normal_keys
    sensitive_keys = enc.sensitive_keys
    deltas = enc.deltas
    fresh_norms = enc.fresh_norms
    local_alignment = enc.local_alignment
    fresh_packets = enc.fresh_packets
    debt_packets = enc.debt_packets
    normal_sparse_norm = enc.normal_sparse_norm
    payload_bits = enc.payload_bits
    progress = enc.progress

    zero = torch.zeros_like(normal_sparse_norm)
    local_summary_values = [
        enc.raw_norms.get("normal", zero),
        normal_sparse_norm,
    ]
    for lane in ("normal", "sensitive"):
        alignment = local_alignment.get(lane, {})
        local_summary_values.extend(
            alignment.get(name, zero)
            for name in (
                "raw_momentum_cos",
                "raw_debt_cos",
                "debt_momentum_cos",
            )
        )
    local_summary = torch.stack(local_summary_values)
    gathered_summaries = [torch.empty_like(local_summary) for _ in range(world_size)]
    _rda_all_gather(gathered_summaries, local_summary, group)
    peer_summaries = torch.stack(gathered_summaries)
    peer_raw_norms = (
        peer_summaries[:, 0]
        if normal_keys
        else torch.empty(0, device=normal_sparse_norm.device)
    )
    peer_sparse_norms = (
        peer_summaries[:, 1]
        if normal_keys
        else torch.empty(0, device=normal_sparse_norm.device)
    )
    nonzero_peer_count = int((peer_sparse_norms > 0).sum().item())
    peer_alignment: dict[str, dict[str, torch.Tensor]] = {}
    for lane_index, lane in enumerate(("normal", "sensitive")):
        if lane not in local_alignment:
            continue
        start = 2 + 3 * lane_index
        peer_alignment[lane] = {
            "raw_momentum_cos": peer_summaries[:, start],
            "raw_debt_cos": peer_summaries[:, start + 1],
            "debt_momentum_cos": peer_summaries[:, start + 2],
        }
    payload_bits += local_summary.numel() * local_summary.element_size() * 8

    fresh_merged: dict[str, torch.Tensor] = {}
    debt_merged: dict[str, torch.Tensor] = {}
    normal_unit_mean: dict[str, torch.Tensor] = {}
    wire_packets: dict[str, _BlockPacket] = {
        f"fresh:{key}": packet for key, packet in fresh_packets.items()
    }
    wire_packets.update({f"debt:{key}": packet for key, packet in debt_packets.items()})
    (
        gathered_packet_tensors,
        packed_collective_calls,
        packed_collective_buffer_bytes,
    ) = _gather_block_packets(wire_packets, group=group)
    for key in normal_keys + sensitive_keys:
        peer_fresh = gathered_packet_tensors[f"fresh:{key}"]
        if key in normal_keys:
            unit_sum = torch.zeros_like(peer_fresh[0])
            for peer_id, peer in enumerate(peer_fresh):
                peer_norm = peer_sparse_norms[peer_id]
                if float(peer_norm.item()) > 0.0:
                    unit_sum.add_(peer / peer_norm)
            normal_unit_mean[key] = unit_sum.div(max(1, nonzero_peer_count)).reshape_as(
                deltas[key]
            )
        else:
            fresh_merged[key] = (
                torch.stack(peer_fresh).mean(dim=0).reshape_as(deltas[key])
            )

        if key in debt_packets:
            peer_debt = gathered_packet_tensors[f"debt:{key}"]
            debt_merged[key] = (
                torch.stack(peer_debt).mean(dim=0).reshape_as(deltas[key])
            )
        else:
            debt_merged[key] = torch.zeros_like(deltas[key])

    rda_metrics: dict[str, torch.Tensor] = {}
    if normal_keys:
        consensus = _mapping_norm(normal_unit_mean, normal_keys)
        requested_amplification = (
            consensus.reciprocal()
            if float(consensus.item()) > 1e-12
            else torch.zeros_like(consensus)
        )
        max_amplification = _linear_ramp(
            config.rda_max_amplification_start,
            config.rda_max_amplification_end,
            progress,
        )
        if config.dynamic_consensus_amp:
            # Radial restoration above 1.0 is EARNED by measured agreement:
            # decorrelated peers get the plain direction-mean magnitude
            # instead of 1/consensus noise amplification (the plateau
            # oscillation pump this controller exists to break).
            _amp_gate = consensus_amp_gate(
                float(consensus.item()),
                config.consensus_amp_floor,
                config.consensus_amp_full,
            )
            max_amplification = 1.0 + (max_amplification - 1.0) * _amp_gate
        accepted_amplification = torch.clamp(
            requested_amplification,
            max=max_amplification,
        )
        mean_raw_norm = peer_raw_norms.mean()
        for key in normal_keys:
            fresh_merged[key] = normal_unit_mean[key].mul(
                mean_raw_norm * accepted_amplification
            )
        rda_metrics = {
            "direction_consensus": consensus,
            "rda_requested_amplification": requested_amplification,
            "rda_accepted_amplification": accepted_amplification,
            "rda_mean_raw_norm": mean_raw_norm,
        }

    peer_alignment_stats: dict[str, dict[str, tuple]] = {}
    for lane, values in peer_alignment.items():
        peer_alignment_stats[lane] = {
            name: (peer_values.mean(), peer_values.min(), peer_values.max())
            for name, peer_values in values.items()
        }

    metrics = _apply_merged_fragment(
        enc,
        fragment_views=fragment_views,
        fresh_merged=fresh_merged,
        debt_merged=debt_merged,
        rda_metrics=rda_metrics,
        peer_alignment_stats=peer_alignment_stats,
        boundary_index=boundary_index,
        config=config,
        force_fresh_only=force_fresh_only,
        debt_pressure_ages=debt_pressure_ages,
        included=True,
        payload_bits=payload_bits,
        collective_calls=packed_collective_calls + 1,
        packed_collective_buffer_bytes=packed_collective_buffer_bytes,
    )
    return metrics["payload_bytes"], metrics["params"], metrics


# ---------------------------------------------------------------------------
# Relay-merge path (WSC_CSRDA_MERGE.md §7)
# ---------------------------------------------------------------------------


def _csrda_wire_packet(packet: _BlockPacket, *, value_bits: int):
    """torch `_BlockPacket` -> `csrda_wire.Packet` (CPU numpy views)."""
    from mesh.runtime.backbone import csrda_wire as wire

    if packet.values.dtype == torch.int8:
        values = packet.values.numpy()
        scales = packet.scales.numpy()
    else:
        values = packet.values.numpy()
        scales = None
    indices = None
    if packet.indices is not None:
        indices = packet.indices.numpy()
    k = packet.values.shape[1] if packet.values.ndim == 2 else packet.block_size
    return wire.Packet(
        sparse=not packet.dense,
        k=int(k),
        values=values,
        scales=scales,
        indices=indices,
    )


def _csrda_key_order(fragment_views) -> list:
    keys = [view.key for view in fragment_views]
    if keys != sorted(keys):
        raise ValueError(
            "csrda merge transport requires canonically ordered fragment views"
        )
    return keys


def csrda_semantic_fields(
    *,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool,
    sensitive_names,
    key_geometry,
    param_dtype: str,
    ref_dtype: str,
) -> dict:
    """Inputs to the SHARED recursion, and nothing else (§2.4). Encode-only
    parameters (density, debt_density_ratio, sensitive_density, block_size,
    value_bits) are deliberately excluded — heterogeneous values are legal
    within a round and self-described on the wire."""
    return {
        "apply_abi": CSRDA_APPLY_ABI,
        "outer_lr": config.outer_lr,
        "pull_lr": config.pull_lr,
        "ramp_boundaries": config.ramp_boundaries,
        "momentum_start": config.momentum_start,
        "momentum_end": config.momentum_end,
        "momentum_alignment_floor": config.momentum_alignment_floor,
        "momentum_alignment_full": config.momentum_alignment_full,
        "momentum_cap_start": config.momentum_cap_start,
        "momentum_cap_end": config.momentum_cap_end,
        "debt_offer_cap_start": config.debt_offer_cap_start,
        "debt_offer_cap_end": config.debt_offer_cap_end,
        "combined_stale_cap_start": config.combined_stale_cap_start,
        "combined_stale_cap_end": config.combined_stale_cap_end,
        "rda_max_amplification_start": config.rda_max_amplification_start,
        "rda_max_amplification_end": config.rda_max_amplification_end,
        "negative_momentum_decay": config.negative_momentum_decay,
        "sensitive_momentum_scale": config.sensitive_momentum_scale,
        "momentum_debt_credit_max": config.momentum_debt_credit_max,
        # Dynamic regime controller: ref-affecting knobs MUST be in the
        # fingerprint (mismatched peers fork loudly at the chain tripwire
        # instead of diverging silently). debt_leak_* is local-only state
        # and deliberately excluded.
        "dynamic_consensus_amp": bool(config.dynamic_consensus_amp),
        "consensus_amp_floor": config.consensus_amp_floor,
        "consensus_amp_full": config.consensus_amp_full,
        "dynamic_momentum_consensus": bool(config.dynamic_momentum_consensus),
        "outer_gain_cap_ratio": config.outer_gain_cap_ratio,
        "force_fresh_only": bool(force_fresh_only),
        "sensitive_names": tuple(sorted(sensitive_names)),
        "key_geometry": tuple(key_geometry),
        "param_dtype": str(param_dtype),
        "ref_dtype": str(ref_dtype),
        "apply_device": "cpu",
    }


def _csrda_ref_hash(enc: _FragmentEncoding, key_order) -> int:
    """blake2b-8 of the bf16-cast reference slices in canonical key order —
    the §5.5 fork tripwire. Taken pre-apply for the boundary being encoded."""
    import hashlib as _hashlib

    digest = _hashlib.blake2b(digest_size=8)
    for key in key_order:
        ref = enc.ref_views[key].detach().to(torch.bfloat16)
        digest.update(ref.view(torch.int16).numpy().tobytes())
    return int.from_bytes(digest.digest(), "little")


def _csrda_merged_from_result(
    result,
    enc: _FragmentEncoding,
    *,
    key_order,
    config: CoupledSparseRDAConfig,
    boundary_index: int,
):
    """CSRR sums -> (fresh_merged, debt_merged, rda_metrics,
    peer_alignment_stats): the §2.2 consumer math, deterministic fp32 on
    identical committed bytes on every box."""
    if len(result.keys) != len(key_order):
        raise ValueError(
            f"committed result carries {len(result.keys)} keys, fragment has "
            f"{len(key_order)}"
        )
    n_contrib = max(1, int(result.n_contrib))
    n_nz = int(result.n_nz)
    fresh_merged: dict[str, torch.Tensor] = {}
    debt_merged: dict[str, torch.Tensor] = {}
    normal_unit_mean: dict[str, torch.Tensor] = {}
    for key, result_key in zip(key_order, result.keys):
        template = enc.deltas[key]
        if result_key.numel != template.numel():
            raise ValueError(
                f"committed result key numel {result_key.numel} != "
                f"{template.numel()} for {key!r}"
            )
        fresh = torch.from_numpy(result_key.fresh.values.copy()).reshape_as(
            template
        )
        if key in enc.normal_keys:
            normal_unit_mean[key] = fresh.div(max(1, n_nz))
        else:
            fresh_merged[key] = fresh.div(n_contrib)
        if result_key.debt is not None:
            debt_merged[key] = torch.from_numpy(
                result_key.debt.values.copy()
            ).reshape_as(template).div(n_contrib)
        else:
            debt_merged[key] = torch.zeros_like(template)

    progress = (
        1.0
        if config.ramp_boundaries <= 1
        else min(1.0, (boundary_index - 1) / float(config.ramp_boundaries - 1))
    )
    rda_metrics: dict[str, torch.Tensor] = {}
    if enc.normal_keys:
        consensus = _mapping_norm(normal_unit_mean, enc.normal_keys)
        requested_amplification = (
            consensus.reciprocal()
            if float(consensus.item()) > 1e-12
            else torch.zeros_like(consensus)
        )
        max_amplification = _linear_ramp(
            config.rda_max_amplification_start,
            config.rda_max_amplification_end,
            progress,
        )
        if config.dynamic_consensus_amp:
            # Radial restoration above 1.0 is EARNED by measured agreement:
            # decorrelated peers get the plain direction-mean magnitude
            # instead of 1/consensus noise amplification (the plateau
            # oscillation pump this controller exists to break).
            _amp_gate = consensus_amp_gate(
                float(consensus.item()),
                config.consensus_amp_floor,
                config.consensus_amp_full,
            )
            max_amplification = 1.0 + (max_amplification - 1.0) * _amp_gate
        accepted_amplification = torch.clamp(
            requested_amplification,
            max=max_amplification,
        )
        mean_raw_norm = torch.tensor(
            result.sum_raw_norms / n_contrib, dtype=torch.float32
        )
        for key in enc.normal_keys:
            fresh_merged[key] = normal_unit_mean[key].mul(
                mean_raw_norm * accepted_amplification
            )
        rda_metrics = {
            "direction_consensus": consensus,
            "rda_requested_amplification": requested_amplification,
            "rda_accepted_amplification": accepted_amplification,
            "rda_mean_raw_norm": mean_raw_norm,
        }

    # cos_stats rows: [normal x3, sensitive x3] as (sum, min, max)
    names = ("raw_momentum_cos", "raw_debt_cos", "debt_momentum_cos")
    peer_alignment_stats: dict[str, dict[str, tuple]] = {}
    for lane_index, lane in enumerate(("normal", "sensitive")):
        if lane not in enc.local_alignment:
            continue
        stats = {}
        for offset, name in enumerate(names):
            row = result.cos_stats[3 * lane_index + offset]
            stats[name] = (
                torch.tensor(row[0] / n_contrib, dtype=torch.float32),
                torch.tensor(row[1], dtype=torch.float32),
                torch.tensor(row[2], dtype=torch.float32),
            )
        peer_alignment_stats[lane] = stats
    return fresh_merged, debt_merged, rda_metrics, peer_alignment_stats


def _csrda_merge_exchange(
    *,
    parameters,
    fragment_views,
    sensitive_names,
    group,
    references,
    debts,
    momentum_buffers,
    debt_pressure_ages,
    boundary_index: int,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool,
    applied_seq: int = 0,
    ref_chain: int | None = None,
) -> tuple[int, int, dict[str, float | int | str]]:
    """Relay-merge boundary: settle missed rounds, encode, exchange, apply.

    Runs on the async worker's SHADOW state (WSC_CSRDA_MERGE.md §7). The
    apply device is pinned to CPU (§2.4): fp32 op sequences are not
    bit-portable across backends and references/momentum are replicated
    state.
    """
    import numpy as np

    from mesh.runtime.backbone import csrda_wire as wire

    if boundary_index < 1:
        raise ValueError("boundary_index must be one-based")
    if not fragment_views:
        return 0, 0, {}
    if config.pull_lr < 1.0:
        raise ValueError(
            "csrda relay merge requires pull_lr == 1.0 (exclusion accounting "
            "is derived at the normative pull; see WSC_CSRDA_MERGE.md §5.2)"
        )
    if config.block_size > 65535:
        raise ValueError("csrda wire requires block_size <= 65535")
    for view in fragment_views:
        if view.select(parameters[view.name]).device.type != "cpu":
            raise ValueError(
                "csrda relay merge requires CPU-resident shadow state "
                "(WSC_CSRDA_MERGE.md §2.4)"
            )

    key_order = _csrda_key_order(fragment_views)
    key_geometry = tuple(
        (
            view.key,
            int(view.select(parameters[view.name]).numel()),
            wire.LANE_SENSITIVE if view.name in sensitive_names else wire.LANE_NORMAL,
            str(parameters[view.name].dtype),
            str(references[view.name].dtype),
        )
        for view in fragment_views
    )
    geometry = wire.geometry_hash(
        [(key, numel, lane) for key, numel, lane, _pd, _rd in key_geometry],
        block_size=config.block_size,
        value_bits=config.value_bits,
    )
    first_view = fragment_views[0]
    semantic = wire.semantic_hash(
        csrda_semantic_fields(
            config=config,
            force_fresh_only=force_fresh_only,
            sensitive_names=sensitive_names,
            key_geometry=key_geometry,
            param_dtype="per-key",
            ref_dtype="per-key",
        )
    )
    expectations = {
        "geometry_hash": geometry,
        "semantic_hash": semantic,
        "topology_digest": int(group.topology_digest_value),
    }

    # --- 1. settle missed boundaries (ordered replay, §5.3) ----------------
    _frag_for_cursor, _ = group.round_context()
    _cursor_fn = getattr(group, "settled_boundary", None)
    # HELD-OFFER protocol (51f0 catch-up cascade, 2026-09-02). Stage-A's
    # "a behind box contributes NOTHING" left every round never-born once
    # the whole fleet was behind by one undecided gap (a relay stall put
    # every owner one boundary back; the gap decided only after the
    # never-born envelope, longer than the boundary cadence; nobody ever
    # offered again). The invariant "a live owner fleet never leaves a
    # round with zero contributions" needs the OFFER to land at the due
    # step regardless of the cursor, while consumption stays exactly-once:
    #   1. QUICK settle: arm every gap's never-born clock, replay what is
    #      already decided, never wait for a decision;
    #   2. encode the window against the last APPLIED reference and offer
    #      it NOW (a stale-composition contributor merges exactly like a
    #      box whose skipped boundaries resolved terminal: the relay
    #      normalises every packet by its own q and keeps applied_seq /
    #      ref_hash only for the cohort-scoped fork tripwire);
    #   3. after the exchange, settle FULLY to boundary-1, then apply b
    #      with the conservation delta RECOMPUTED from the shadow -- zero
    #      when a committed gap's exclusion apply banked the window, the
    #      window itself when every gap was terminal -- against the
    #      encode's transmitted reconstruction: consumed exactly once.
    # A terminal b never advances the cursor past an undecided gap. An
    # unresolvable hold fails the worker loudly (counted): the offer was
    # merged but not consumed locally -- the bounded double-offer-at-1/P
    # shape every post-contribute worker failure already has.
    _held_enabled = (
        _os.environ.get("MESH_PX_CSRDA_HELD_OFFERS", "1") == "1"
        # A fetch-only follower never offers: it keeps the full first
        # pass (a quick pass would only make it defer more on slow links).
        and _os.environ.get("MESH_PX_CSRDA_FETCH_ONLY", "0") != "1"
        and _cursor_fn is not None
        and getattr(group, "supports_quick_settle", False)
        and hasattr(group, "settle_missed_provisional")
    )
    replays, skip_current = group.settle_missed(
        current_boundary=boundary_index,
        expectations=expectations,
        **({"quick": True} if _held_enabled else {}),
    )
    replayed = 0
    # v7: seed from the durable cursor so a no-replay pass still reports
    # (and gates on) the true contiguous position.
    settled_through = (
        int(_cursor_fn(int(_frag_for_cursor)))
        if _cursor_fn is not None
        # Transports without a settlement cursor (loopback/test) have no
        # ordering discipline to enforce: treat as caught up.
        else int(boundary_index) - 1
    )
    last_metrics: dict[str, float | int | str] = {}
    # The fresh window the replays below BANK into debt (exclusion apply,
    # §5.2). Each replay's exclusion apply snaps the shadow params to the
    # replayed reference (pull_lr == 1), so the current-boundary encode
    # after it sees an exactly-zero window while the whole local window
    # sits in debt. The banked magnitude is handed to the encode as the
    # honest fresh norm of what the EF fold then ships (51ef incident:
    # dividing that EF by a zero window overflowed to inf and quarantined
    # the offer on every box of one stagger parity at once).
    _banked_sq: dict[str, float] = {}

    def _apply_replays(_replays) -> None:
        nonlocal replayed, settled_through, last_metrics
        for replay in _replays:
            enc_replay = _encode_fragment_lanes(
                parameters=parameters,
                fragment_views=fragment_views,
                sensitive_names=sensitive_names,
                references=references,
                debts=debts,
                momentum_buffers=momentum_buffers,
                boundary_index=int(replay.boundary_index),
                config=config,
                encode_packets=False,
            )
            for _lane, _norm in enc_replay.fresh_norms.items():
                _value = float(_norm.item())
                if math.isfinite(_value):
                    _banked_sq[_lane] = (
                        _banked_sq.get(_lane, 0.0) + _value * _value
                    )
            verify_replay = getattr(group, "verify_replay_ref_hash", None)
            if verify_replay is not None:
                # v36: peers contributed to this round carrying their
                # chain at their SETTLED watermark. Project OUR chain to
                # the same watermark — the contributors' uniform
                # applied_seq, not b-1: under drain pipelining every
                # contributor can uniformly carry an older watermark, and
                # a b-1 projection would false-fork against it.
                # Mixed-cohort rounds are skipped by the verifier, so the
                # [0] read only matters when seqs are uniform.
                # (apply_chain_prev was only correct when decode itself
                # advanced the chain, and broke on re-decoded rounds.)
                if hasattr(group, "projected_chain"):
                    _replay_seqs = getattr(replay, "applied_seqs", None)
                    _through = (
                        int(_replay_seqs[0])
                        if _replay_seqs is not None and len(_replay_seqs) > 0
                        else int(replay.boundary_index) - 1
                    )
                    own_replay_hash = group.projected_chain(
                        int(replay.fragment_id), _through
                    )
                elif hasattr(group, "apply_chain_prev"):
                    own_replay_hash = group.apply_chain_prev(
                        int(replay.fragment_id)
                    )
                else:
                    own_replay_hash = _csrda_ref_hash(enc_replay, key_order)
                verify_replay(own_replay_hash, replay)
            merged = _csrda_merged_from_result(
                replay, enc_replay, key_order=key_order, config=config,
                boundary_index=int(replay.boundary_index),
            )
            last_metrics = _apply_merged_fragment(
                enc_replay,
                fragment_views=fragment_views,
                fresh_merged=merged[0],
                debt_merged=merged[1],
                rda_metrics=merged[2],
                peer_alignment_stats=merged[3],
                boundary_index=int(replay.boundary_index),
                config=config,
                force_fresh_only=force_fresh_only,
                debt_pressure_ages=debt_pressure_ages,
                included=False,
            )
            replayed += 1
            settled_through = int(replay.boundary_index)

    _apply_replays(replays)

    if skip_current:
        # Replay-only settlement (checkpoint drain): no contribution.
        # Fetch-only followers zero their banked exclusion debt HERE too
        # (Review re-review-2 #8): this exit precedes the fetch-only
        # branch, and a checkpoint drain landing between passes would
        # otherwise persist history-dependent debt into the local shard.
        import os as _os_skip

        if _os_skip.environ.get("MESH_PX_CSRDA_FETCH_ONLY", "0") == "1":
            for _debt_s in debts.values():
                _debt_s.zero_()
            if debt_pressure_ages is not None:
                debt_pressure_ages.clear()
        # v7 (TRUNK_LANE_REDESIGN §5.1): the cursor NEVER jumps -- it
        # advanced inside settle_missed exactly through the contiguous
        # decided prefix (applied results via the replay loop above;
        # terminal skips durably justified). Report what actually settled;
        # unresolved boundaries retry next pass.
        metrics = dict(last_metrics)
        metrics["csrda_replayed_rounds"] = replayed
        metrics["csrda_settled_through"] = int(settled_through)
        metrics["payload_bytes"] = 0
        metrics.setdefault("params", 0)
        return 0, int(metrics.get("params", 0)), metrics

    # --- FETCH-ONLY branch (GLOBAL_FLEET_PLAN.md learner contract) ---------
    # A follower never offers: skip packet encode and payload entirely,
    # wait for the owners' committed round, apply it with the exclusion
    # shape (local transmitted = 0 -> ref/param follow the shared chain
    # bit-identically), then DISCARD the local window instead of
    # conserving it -- a permanent non-contributor conserving EF would
    # accumulate debt without bound and its debt store shapes nothing
    # (it never ships). Same contiguity discipline as contributors.
    import os as _os_env

    if _os_env.environ.get("MESH_PX_CSRDA_FETCH_ONLY", "0") == "1":
        # Follower discard at branch ENTRY (Review re-review P1#7): the
        # replay loop above banks local drift into debt via the exclusion
        # apply, and the deferred/terminal exits below return early — a
        # follower's debt store is ALWAYS meaningless (it never offers),
        # so it is zeroed on every pass, not only after a successful
        # current fetch. debt_pressure_ages likewise.
        for _name_f, _debt_f in debts.items():
            _debt_f.zero_()
        if debt_pressure_ages is not None:
            debt_pressure_ages.clear()
        _caught_up_f = int(settled_through) >= int(boundary_index) - 1
        if not _caught_up_f:
            metrics = dict(last_metrics)
            metrics["csrda_replayed_rounds"] = replayed
            metrics["csrda_settled_through"] = int(settled_through)
            metrics["csrda_included"] = 0
            metrics["csrda_fetch_only"] = 1
            metrics["csrda_apply_deferred"] = 1
            metrics["payload_bytes"] = 0
            metrics.setdefault("params", 0)
            return 0, int(metrics.get("params", 0)), metrics
        enc_f = _encode_fragment_lanes(
            parameters=parameters,
            fragment_views=fragment_views,
            sensitive_names=sensitive_names,
            references=references,
            debts=debts,
            momentum_buffers=momentum_buffers,
            boundary_index=boundary_index,
            config=config,
            encode_packets=False,
        )
        _frag_id, _ctx_boundary = group.round_context()
        if int(_ctx_boundary) != int(boundary_index):
            raise ValueError(
                f"csrda round context boundary {_ctx_boundary} != "
                f"{boundary_index}"
            )
        _own_hash = (
            int(ref_chain)
            if ref_chain is not None
            else (
                group.apply_chain(int(_frag_id))
                if hasattr(group, "apply_chain")
                else _csrda_ref_hash(enc_f, key_order)
            )
        )
        result, rx_bytes = group.fetch_fragment(
            expectations=expectations,
            ref_hash=_own_hash,
            applied_seq=int(applied_seq),
        )
        if result is None:
            metrics = dict(last_metrics)
            metrics["csrda_replayed_rounds"] = replayed
            metrics["csrda_settled_through"] = int(boundary_index)
            metrics["csrda_included"] = 0
            metrics["csrda_fetch_only"] = 1
            metrics["csrda_current_terminal"] = 1
            metrics["payload_bytes"] = 0
            metrics.setdefault("params", 0)
            return 0, int(metrics.get("params", 0)), metrics
        merged_f = _csrda_merged_from_result(
            result, enc_f, key_order=key_order, config=config,
            boundary_index=boundary_index,
        )
        metrics = _apply_merged_fragment(
            enc_f,
            fragment_views=fragment_views,
            fresh_merged=merged_f[0],
            debt_merged=merged_f[1],
            rda_metrics=merged_f[2],
            peer_alignment_stats=merged_f[3],
            boundary_index=int(boundary_index),
            config=config,
            force_fresh_only=force_fresh_only,
            debt_pressure_ages=debt_pressure_ages,
            included=False,
        )
        # Zero again after the current apply (the exclusion apply banked
        # this window's drift; entry-zeroing covers the next pass, this
        # covers metrics/readers inside this one).
        for _name, _debt in debts.items():
            _debt.zero_()
        metrics["csrda_replayed_rounds"] = replayed
        metrics["csrda_settled_through"] = int(boundary_index)
        metrics["csrda_included"] = 0
        metrics["csrda_fetch_only"] = 1
        metrics["csrda_contrib_bytes"] = 0
        metrics["csrda_result_bytes"] = int(rx_bytes)
        metrics["payload_bytes"] = 0
        return 0, int(metrics.get("params", 0)), metrics

    # --- 2/3. encode the contribution against caught-up references ---------
    enc = _encode_fragment_lanes(
        parameters=parameters,
        fragment_views=fragment_views,
        sensitive_names=sensitive_names,
        references=references,
        debts=debts,
        momentum_buffers=momentum_buffers,
        boundary_index=boundary_index,
        config=config,
        banked_fresh_norms={
            _lane: torch.tensor(math.sqrt(_sq), dtype=torch.float32)
            for _lane, _sq in _banked_sq.items()
        },
    )
    zero = torch.zeros((), dtype=torch.float32)
    summary = np.zeros(8, dtype=np.float32)
    summary[0] = float(enc.raw_norms.get("normal", zero))
    summary[1] = float(enc.normal_sparse_norm)
    for lane_index, lane in enumerate(("normal", "sensitive")):
        alignment = enc.local_alignment.get(lane, {})
        for offset, name in enumerate(
            ("raw_momentum_cos", "raw_debt_cos", "debt_momentum_cos")
        ):
            summary[2 + 3 * lane_index + offset] = float(
                alignment.get(name, zero)
            )
    # A single non-finite stat slot (0/0 cosine during catch-up — b003
    # n7: fragments rejected wire-side every boundary for it) must not
    # mute an otherwise-healthy fragment offer: the summary is advisory
    # telemetry for the merge, the payload lanes are what commits.
    if not np.all(np.isfinite(summary[2:])):
        # Slots 2-7 are advisory alignment telemetry — a 0/0 cosine
        # during catch-up must not fail the wire's finiteness gate for a
        # healthy payload (b003 n7). Slots 0-1 are NORMATIVE (the relay
        # accumulates raw_norm and consumers scale by its mean): those
        # stay unsanitized — a non-finite normative slot keeps today's
        # refused-offer semantics rather than silently altering the
        # committed merge scale.
        summary[2:] = np.nan_to_num(
            summary[2:], nan=0.0, posinf=0.0, neginf=0.0
        )
    contribution_keys = []
    for view in fragment_views:
        key = view.key
        fresh_packet = enc.fresh_packets[key]
        debt_packet = enc.debt_packets.get(key)
        contribution_keys.append(
            wire.ContributionKey(
                numel=int(fresh_packet.numel),
                n_blocks=int(fresh_packet.n_blocks),
                lane=(
                    wire.LANE_SENSITIVE
                    if view.name in sensitive_names
                    else wire.LANE_NORMAL
                ),
                fresh=_csrda_wire_packet(
                    fresh_packet, value_bits=config.value_bits
                ),
                debt=(
                    _csrda_wire_packet(debt_packet, value_bits=config.value_bits)
                    if debt_packet is not None
                    else None
                ),
            )
        )
    fragment_id, ctx_boundary = group.round_context()
    if int(ctx_boundary) != int(boundary_index):
        raise ValueError(
            f"csrda round context boundary {ctx_boundary} != {boundary_index}"
        )
    _encode = (
        wire.encode_contribution_buffered
        if _os.environ.get("MESH_PX_CSRDA_ENCODE_OFFGIL", "0") == "1"
        else wire.encode_contribution
    )
    # B2 (b010 mass-death fix): an encode-side numeric failure (non-finite
    # normative summary, bad packet scales) is a LOCAL PRODUCER fault, not
    # a WAN fault. It must never fail the round: peers commit without us,
    # and this box must still CONSUME that committed result or the blob
    # rots past TTL and kills every pure consumer (f10b17). Capture the
    # typed failure here; the exchange section falls back to fetch-only.
    _own_ref_hash = (
        int(ref_chain)
        if ref_chain is not None
        else (
            group.apply_chain(int(fragment_id))
            if hasattr(group, "apply_chain")
            else _csrda_ref_hash(enc, key_order)
        )
    )
    _numeric_fail = None
    if not np.all(np.isfinite(summary[:2])):
        _numeric_fail = (
            f"normative summary non-finite: slot0={summary[0]!r} "
            f"slot1={summary[1]!r}"
        )
    payload = None
    if _numeric_fail is None:
        try:
            payload = _encode(
                wire.Contribution(
                    fragment_id=int(fragment_id),
                    boundary_index=int(boundary_index),
                    box_id=int(group.rank()),
                    geometry_hash=geometry,
                    semantic_hash=semantic,
                    topology_digest=int(group.topology_digest_value),
                    # v28/v36: apply-digest chain, snapshot-time preferred
                    # (hoisted to _own_ref_hash — shared with the numeric
                    # fetch-only fallback below).
                    ref_hash=_own_ref_hash,
                    applied_seq=int(applied_seq),
                    summary=summary,
                    block_size=int(config.block_size),
                    value_bits=int(config.value_bits),
                    keys=contribution_keys,
                )
            )
        except wire.CsrdaWireError as exc:
            _numeric_fail = f"wire encode: {exc}"

    # --- 4. exchange -------------------------------------------------------
    # v7 §5.2 CONTIGUITY GATE (Stage-A form, Review/Review code review): the
    # current boundary may only APPLY when the cursor has reached
    # boundary-1. Behind that we contribute NOTHING this window -- an
    # offer whose apply defers cannot be consumed exactly-once without
    # the Stage-B offer WAL (a deferred-included offer would re-conserve
    # in debt and fold twice; a released gate would re-offer the same
    # window). The window accumulates locally (the normal not-submitted
    # conservation), peers commit without us under grace, and the pump
    # catches the cursor up; the next caught-up window ships everything.
    _caught_up = int(settled_through) >= int(boundary_index) - 1
    _held = False
    _rec = getattr(group, "_record", None)
    if not _caught_up:
        if not _held_enabled:
            metrics = dict(last_metrics)
            metrics["csrda_replayed_rounds"] = replayed
            metrics["csrda_settled_through"] = int(settled_through)
            metrics["csrda_included"] = 0
            metrics["csrda_contrib_bytes"] = 0
            metrics["csrda_result_bytes"] = 0
            metrics["csrda_apply_deferred"] = 1
            metrics["payload_bytes"] = 0
            metrics.setdefault("params", 0)
            return (
                metrics["payload_bytes"], int(metrics.get("params", 0)), metrics
            )
        # HELD OFFER (protocol above): offer now, consume after catch-up.
        _held = True
        if callable(_rec):
            _rec("csrda_held_offers")
        _hn = getattr(group, "_held_offer_logged", 0)
        setattr(group, "_held_offer_logged", _hn + 1)
        if _hn < 10 or _hn % 50 == 0:
            print(
                f"csrda_held_offer fragment={fragment_id} "
                f"boundary={boundary_index} cursor={settled_through} "
                f"n={_hn + 1}",
                flush=True,
            )
    if _numeric_fail is not None:
        # B2 NUMERIC FALLBACK: local producer fault — quarantine the
        # contribution, CONSUME the committed round anyway. The window's
        # delta conserves locally exactly like an excluded offer; the
        # settlement cursor advances; the blob cannot rot into the
        # f10b17 fatal-expiry cascade. Bounded, loud diagnostics.
        _qn = getattr(group, "_encode_quarantine_logged", 0)
        setattr(group, "_encode_quarantine_logged", _qn + 1)
        if _qn < 10 or _qn % 20 == 0:
            print(
                f"csrda_encode_QUARANTINE fragment={fragment_id} "
                f"boundary={boundary_index} n={_qn + 1} "
                f"consuming-round-anyway err={_numeric_fail[:220]}",
                flush=True,
            )
        # This box has PASSED the window and will not offer into it: the
        # consume fetch is a settle probe, so a round nobody births is
        # tombstoned by the relay's gap clock inside one commit envelope
        # instead of dead-waiting the full fetch chain, failing the
        # worker and tearing the fragment pipeline down (the 51ef cascade
        # seed). Fetch-only/opportunistic transports stay passive.
        _fetch_kwargs = dict(
            expectations=expectations,
            ref_hash=_own_ref_hash,
            applied_seq=int(applied_seq),
        )
        if getattr(group, "supports_settle_probe", False):
            _fetch_kwargs["settle_probe"] = True
        result, rx_bytes = group.fetch_fragment(**_fetch_kwargs)
        included, tx_bytes = False, 0
    else:
        result, included, tx_bytes, rx_bytes = group.exchange_fragment(payload)
    if _held:
        # --- 4b. catch up to boundary-1 (the offer has landed) -------------
        # Full budgets now: the gaps' clocks were armed by the quick pass
        # and the exchange above, so a never-born gap decides within its
        # envelope and a late-born gap commits within the chain. The
        # replay-only (checkpoint) mark is never consumed here.
        # PROVISIONAL continuation (Review r3 #2): every pass starts from
        # the boundary this call already applied on its shadow -- never
        # from the durable cursor, which the confirm seam owns -- so a
        # committed replay is handed back exactly once. The durable cursor
        # is never written here; the writeback confirms the whole prefix.
        _passes = 0
        while int(settled_through) < int(boundary_index) - 1 and _passes < 3:
            _passes += 1
            _before = int(settled_through)
            _more, _decided = group.settle_missed_provisional(
                current_boundary=boundary_index,
                expectations=expectations,
                after_boundary=int(settled_through),
            )
            _apply_replays(_more)
            settled_through = max(int(settled_through), int(_decided))
            if int(settled_through) == _before:
                break
        if int(settled_through) < int(boundary_index) - 1:
            if callable(_rec):
                _rec("csrda_held_offer_abandoned")
            raise RuntimeError(
                f"csrda_held_offer_abandoned fragment={fragment_id} "
                f"boundary={boundary_index}: predecessors undecided "
                f"(cursor {settled_through}) after {_passes} settle passes; "
                "the offer was merged but not consumed locally (bounded "
                "double-offer: EF re-offers the window next boundary)"
            )
        # The conservation delta is what the shadow holds NOW: exactly
        # zero when a committed gap's exclusion apply banked the window,
        # the encoded window itself when every gap resolved terminal.
        # `local_fresh_transmitted` stays the encode's (what shipped).
        from dataclasses import replace as _dc_replace_enc

        enc = _dc_replace_enc(
            enc,
            deltas={
                key: enc.param_views[key].float().sub(enc.ref_views[key].float())
                for key in enc.deltas
            },
        )
    if result is None:
        # v7 §4.6: the round resolved durably UNCOMMITTED. Nothing applies;
        # the window conserves locally (exact-zero-reconstruction excluded
        # shape rides the NEXT boundary); the client already advanced its
        # cursor past the terminal.
        metrics = dict(last_metrics)
        metrics["csrda_replayed_rounds"] = replayed
        metrics["csrda_settled_through"] = int(boundary_index)
        metrics["csrda_included"] = 0
        metrics["csrda_current_terminal"] = 1
        metrics["csrda_held_offer"] = int(_held)
        metrics["csrda_contrib_bytes"] = int(tx_bytes)
        metrics["csrda_result_bytes"] = 0
        metrics["payload_bytes"] = int(tx_bytes)
        metrics.setdefault("params", 0)
        return metrics["payload_bytes"], int(metrics.get("params", 0)), metrics

    # --- 5. apply the committed round --------------------------------------
    merged = _csrda_merged_from_result(
        result, enc, key_order=key_order, config=config,
        boundary_index=boundary_index,
    )
    metrics = _apply_merged_fragment(
        enc,
        fragment_views=fragment_views,
        fresh_merged=merged[0],
        debt_merged=merged[1],
        rda_metrics=merged[2],
        peer_alignment_stats=merged[3],
        boundary_index=boundary_index,
        config=config,
        force_fresh_only=force_fresh_only,
        debt_pressure_ages=debt_pressure_ages,
        included=included,
        payload_bits=int(tx_bytes) * 8,
        collective_calls=1,
        packed_collective_buffer_bytes=int(rx_bytes),
    )
    metrics["csrda_replayed_rounds"] = replayed
    metrics["csrda_settled_through"] = int(boundary_index)  # caught-up apply
    metrics["csrda_included"] = int(included)
    metrics["csrda_held_offer"] = int(_held)
    metrics["csrda_contrib_bytes"] = int(tx_bytes)
    metrics["csrda_result_bytes"] = int(rx_bytes)
    metrics["csrda_contributors"] = int(result.n_contrib)
    return metrics["payload_bytes"], metrics["params"], metrics


# ---------------------------------------------------------------------------
# Depth-2 speculative pipeline (WSC_CSRDA_MERGE.md §7 + Review depth-2 design,
# 2026-08-26). A node whose boundary-b offer is still in flight may offer
# b+1 as the DISJOINT fresh window S[b+1] - S[b]. This is translation-
# invariant: with pull_lr == 1 the serialized path would encode exactly
# (S[b+1] + C[b]) - T[b] = S[b+1] - S[b] after b applies, so the wire bytes
# match what the caught-up path would have sent. The window is encoded
# against the b-capture as a PSEUDO-reference (encode-only offer frontier —
# never a reference: references are replicated global state and advancing a
# box-local one forks replicas). The offer carries NO debt lane and folds no
# EF (post-b debt is unknowable before b resolves: q_f/λ/momentum-credit are
# merge-derived), and tags its composition with the genuinely CONFIRMED
# applied_seq/ref_chain prefix. Exchange and finalize are split: the worker
# only encodes + exchanges; the outcome finalizes on the apply thread
# strictly AFTER b, against canonical post-b reference/debt/momentum.
# ---------------------------------------------------------------------------


@torch.no_grad()
def csrda_speculative_exchange(
    *,
    parameters,
    fragment_views,
    sensitive_names,
    group,
    pseudo_references,
    ref_dtypes,
    boundary_index: int,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool,
    applied_seq: int,
    ref_chain: int | None,
) -> tuple[int, dict]:
    """Encode the fresh window S[b+1]-S[b] and exchange it; NO apply, NO
    predecessor settlement. Returns ``(tx_bytes, ctx)`` where ``ctx`` holds
    everything ``csrda_finalize_speculative`` needs after b resolves.

    ``pseudo_references`` is the predecessor's parameter capture S[b],
    keyed like ``parameters``. ``ref_dtypes`` maps key -> str dtype of the
    CANONICAL reference tensors — the semantic hash must fingerprint the
    replicated reference dtype, never the pseudo capture's."""
    import numpy as np

    from dataclasses import replace as _dc_replace

    from mesh.runtime.backbone import csrda_wire as wire

    if boundary_index < 2:
        raise ValueError("speculative boundary must have a predecessor")
    if not fragment_views:
        # Complete terminal ctx (Review depth-2 review #7): finalize reads
        # boundary_index/tx_bytes unconditionally.
        return 0, {
            "result": None,
            "included": False,
            "boundary_index": int(boundary_index),
            "tx_bytes": 0,
            "rx_bytes": 0,
        }
    if config.pull_lr < 1.0:
        raise ValueError(
            "csrda speculative window requires pull_lr == 1.0 (translation "
            "invariance of the fresh window holds only at the normative pull)"
        )
    for view in fragment_views:
        if view.select(parameters[view.name]).device.type != "cpu":
            raise ValueError(
                "csrda relay merge requires CPU-resident shadow state "
                "(WSC_CSRDA_MERGE.md §2.4)"
            )

    key_order = _csrda_key_order(fragment_views)
    key_geometry = tuple(
        (
            view.key,
            int(view.select(parameters[view.name]).numel()),
            wire.LANE_SENSITIVE if view.name in sensitive_names else wire.LANE_NORMAL,
            str(parameters[view.name].dtype),
            str(ref_dtypes[view.key]),
        )
        for view in fragment_views
    )
    geometry = wire.geometry_hash(
        [(key, numel, lane) for key, numel, lane, _pd, _rd in key_geometry],
        block_size=config.block_size,
        value_bits=config.value_bits,
    )
    # Same semantic cohort as the peers' caught-up contributions at this
    # boundary: encode-only knobs (debt_density_ratio et al.) are excluded
    # from the fingerprint by contract, and force_fresh_only is passed
    # through unchanged — EF/momentum handling for THIS offer happens
    # locally at finalize, never via a wire-visible semantic flag.
    semantic = wire.semantic_hash(
        csrda_semantic_fields(
            config=config,
            force_fresh_only=force_fresh_only,
            sensitive_names=sensitive_names,
            key_geometry=key_geometry,
            param_dtype="per-key",
            ref_dtype="per-key",
        )
    )

    # Keyed by NAME with full parameter-shaped tensors (Review depth-2
    # review #6): _encode_fragment_lanes indexes state by view.name then
    # slices with view.select — key-keyed selected-shape zeros break on
    # sliced views.
    zeros_by_name: dict = {}
    for view in fragment_views:
        if view.name not in zeros_by_name:
            zeros_by_name[view.name] = torch.zeros_like(
                parameters[view.name], dtype=torch.float32
            )
    enc = _encode_fragment_lanes(
        parameters=parameters,
        fragment_views=fragment_views,
        sensitive_names=sensitive_names,
        # deltas = params - pseudo_refs = S[b+1] - S[b]: the pure window.
        references=pseudo_references,
        # Zero debt + debt_density_ratio=0: no debt lane on the wire, and
        # the EF fold folds an exact zero (spec: no debt/EF while b is
        # unresolved). Legal within a round — lanes are self-described.
        debts={n: t for n, t in zeros_by_name.items()},
        momentum_buffers={n: t.clone() for n, t in zeros_by_name.items()},
        boundary_index=boundary_index,
        config=_dc_replace(config, debt_density_ratio=0.0),
    )

    zero = torch.zeros((), dtype=torch.float32)
    summary = np.zeros(8, dtype=np.float32)
    summary[0] = float(enc.raw_norms.get("normal", zero))
    summary[1] = float(enc.normal_sparse_norm)
    for lane_index, lane in enumerate(("normal", "sensitive")):
        alignment = enc.local_alignment.get(lane, {})
        for offset, name in enumerate(
            ("raw_momentum_cos", "raw_debt_cos", "debt_momentum_cos")
        ):
            summary[2 + 3 * lane_index + offset] = float(alignment.get(name, zero))
    # Same sanitization as the normal offer path: advisory stats must
    # not fail the wire's finiteness gate for a healthy payload.
    if not np.all(np.isfinite(summary[2:])):
        # Slots 2-7 are advisory alignment telemetry — a 0/0 cosine
        # during catch-up must not fail the wire's finiteness gate for a
        # healthy payload (b003 n7). Slots 0-1 are NORMATIVE (the relay
        # accumulates raw_norm and consumers scale by its mean): those
        # stay unsanitized — a non-finite normative slot keeps today's
        # refused-offer semantics rather than silently altering the
        # committed merge scale.
        summary[2:] = np.nan_to_num(
            summary[2:], nan=0.0, posinf=0.0, neginf=0.0
        )

    contribution_keys = []
    for view in fragment_views:
        key = view.key
        fresh_packet = enc.fresh_packets[key]
        contribution_keys.append(
            wire.ContributionKey(
                numel=int(fresh_packet.numel),
                n_blocks=int(fresh_packet.n_blocks),
                lane=(
                    wire.LANE_SENSITIVE
                    if view.name in sensitive_names
                    else wire.LANE_NORMAL
                ),
                fresh=_csrda_wire_packet(fresh_packet, value_bits=config.value_bits),
                debt=None,
            )
        )
    fragment_id, ctx_boundary = group.round_context()
    if int(ctx_boundary) != int(boundary_index):
        raise ValueError(
            f"csrda round context boundary {ctx_boundary} != {boundary_index}"
        )
    if ref_chain is None and hasattr(group, "apply_chain"):
        ref_chain = group.apply_chain(int(fragment_id))
    if ref_chain is None:
        raise ValueError(
            "csrda speculative offer requires a confirmed apply-chain tag "
            "(a pseudo-reference hash would false-fork the cohort)"
        )
    _encode = (
        wire.encode_contribution_buffered
        if _os.environ.get("MESH_PX_CSRDA_ENCODE_OFFGIL", "0") == "1"
        else wire.encode_contribution
    )
    # B2 note: the SPECULATIVE path keeps original raise-on-encode-failure
    # semantics (its finalize contract cannot safely consume fetch-only);
    # a numeric failure here tears down speculation once, and the NORMAL
    # path's quarantine fallback guarantees the committed round is still
    # consumed every boundary — no TTL rot.
    payload = _encode(
        wire.Contribution(
            fragment_id=int(fragment_id),
            boundary_index=int(boundary_index),
            box_id=int(group.rank()),
            geometry_hash=geometry,
            semantic_hash=semantic,
            topology_digest=int(group.topology_digest_value),
            ref_hash=int(ref_chain),
            applied_seq=int(applied_seq),
            summary=summary,
            block_size=int(config.block_size),
            value_bits=int(config.value_bits),
            keys=contribution_keys,
        )
    )
    result, included, tx_bytes, rx_bytes = group.exchange_fragment(payload)
    return int(tx_bytes), {
        "result": result,
        "included": bool(included),
        "tx_bytes": int(tx_bytes),
        "rx_bytes": int(rx_bytes),
        "enc": enc,
        "key_order": key_order,
        "boundary_index": int(boundary_index),
    }


@torch.no_grad()
def csrda_finalize_speculative(
    *,
    ctx: dict,
    fragment_views,
    spec_snapshots,
    references,
    debts,
    momentum_buffers,
    debt_pressure_ages,
    config: CoupledSparseRDAConfig,
    force_fresh_only: bool,
    carry_delta: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict | None, dict | None, dict]:
    """Finalize a speculative b+1 outcome strictly AFTER b resolved.

    ``carry_delta`` (Review r3 #4, terminal predecessor): what the head's
    apply left UN-BANKED in params-vs-reference, per key -- ``T[b] - R[b]``
    from the head result: exactly zero for a committed head (the pull
    snaps both), the head's whole window ``S[b] - R`` for a terminal head
    that replayed nothing. Added to this finalize's conservation delta so
    the successor's apply banks it into debt instead of dropping it (the
    correction ``T[b+1] - (S[b+1] + C[b])`` rebases params onto the new
    reference and would otherwise erase it from params-vs-reference).

    Runs the shared consumer math (`_csrda_merged_from_result` +
    `_apply_merged_fragment`) against CLONES of the canonical post-b
    reference/debt/momentum (failure atomicity, Review depth-2 review #2:
    every fallible step — decode, merge math, dtype transfers — completes
    before the caller touches ANY canonical state; a mid-way error leaves
    b's state fully intact) with the STORED window reconstruction as the
    conservation delta. Returns ``(targets, staged, metrics)``:
    ``targets`` maps key -> T[b+1] in parameter dtype; ``staged`` carries
    the post-b+1 references/debts/momentum/ages clones for the caller to
    copy back AFTER live corrections landed. Both are None for a terminal
    round. The caller applies ``live += T[b+1] - (S[b+1] + C[b])`` — the
    §5 correction source — so both corrections together preserve the
    optimizer work."""
    boundary_index = int(ctx["boundary_index"])
    if ctx.get("result") is None:
        # Terminal round: nothing committed, nothing applies. The window
        # stays embedded in (params - references) and every future normal
        # window offers it — reference-based conservation needs no carry
        # field. (Spec item 6's coalescing falls out of this identity.)
        return None, None, {
            "boundary_index": boundary_index,
            "csrda_settled_through": boundary_index,
            "csrda_current_terminal": 1,
            "csrda_included": 0,
            "csrda_speculative": 1,
            "csrda_contrib_bytes": int(ctx.get("tx_bytes", 0)),
            "csrda_result_bytes": 0,
            "payload_bytes": int(ctx.get("tx_bytes", 0)),
            "params": 0,
        }
    enc_spec: _FragmentEncoding = ctx["enc"]
    param_views = {
        key: spec_snapshots[key].detach().clone() for key in enc_spec.deltas
    }
    ref_views: dict = {}
    debt_views: dict = {}
    momentum_views: dict = {}
    staged_ages: dict = dict(debt_pressure_ages) if (
        debt_pressure_ages is not None
    ) else None
    for view in fragment_views:
        key = view.key
        ref_views[key] = view.select(references[view.name]).clone()
        debt_views[key] = view.select(debts[view.name]).clone()
        momentum_views[key] = view.select(momentum_buffers[view.name]).clone()
    fin_deltas = enc_spec.deltas
    if carry_delta:
        fin_deltas = {}
        for key, window in enc_spec.deltas.items():
            carry = carry_delta.get(key)
            fin_deltas[key] = (
                window
                if carry is None
                else window.float().add(carry.to(window.device).float())
            )
    enc_fin = _FragmentEncoding(
        views_by_key=enc_spec.views_by_key,
        normal_keys=enc_spec.normal_keys,
        sensitive_keys=enc_spec.sensitive_keys,
        param_views=param_views,
        ref_views=ref_views,
        debt_views=debt_views,
        momentum_views=momentum_views,
        deltas=fin_deltas,
        host_state_writeback={},
        fresh_norms=enc_spec.fresh_norms,
        debt_norms=enc_spec.debt_norms,
        local_alignment=enc_spec.local_alignment,
        debt_offer_scales=enc_spec.debt_offer_scales,
        fresh_packets=enc_spec.fresh_packets,
        debt_packets=enc_spec.debt_packets,
        local_fresh_transmitted=enc_spec.local_fresh_transmitted,
        local_debt_transmitted=enc_spec.local_debt_transmitted,
        payload_bits=int(ctx.get("tx_bytes", 0)) * 8,
        normal_sparse_norm=enc_spec.normal_sparse_norm,
        progress=enc_spec.progress,
        raw_norms=enc_spec.raw_norms,
    )
    merged = _csrda_merged_from_result(
        ctx["result"],
        enc_fin,
        key_order=ctx["key_order"],
        config=config,
        boundary_index=boundary_index,
    )
    metrics = _apply_merged_fragment(
        enc_fin,
        fragment_views=fragment_views,
        fresh_merged=merged[0],
        debt_merged=merged[1],
        rda_metrics=merged[2],
        peer_alignment_stats=merged[3],
        boundary_index=boundary_index,
        config=config,
        force_fresh_only=force_fresh_only,
        debt_pressure_ages=staged_ages,
        included=bool(ctx["included"]),
        payload_bits=int(ctx.get("tx_bytes", 0)) * 8,
        collective_calls=1,
        packed_collective_buffer_bytes=int(ctx.get("rx_bytes", 0)),
    )
    metrics["csrda_settled_through"] = boundary_index
    metrics["csrda_included"] = int(bool(ctx["included"]))
    metrics["csrda_speculative"] = 1
    metrics["csrda_contrib_bytes"] = int(ctx.get("tx_bytes", 0))
    metrics["csrda_result_bytes"] = int(ctx.get("rx_bytes", 0))
    metrics["csrda_contributors"] = int(ctx["result"].n_contrib)
    staged = {
        "references": ref_views,
        "debts": debt_views,
        "momentum": momentum_views,
        "ages": staged_ages,
    }
    return param_views, staged, metrics


import os as _os
import time as _time


class AsyncCoupledFragmentWorker:
    """Runs the coupled Sparse-RDA fragment collective OFF the training thread.

    Measured on c24prod-08060130: the synchronous call cost 300-800 ms of
    every ~6.2 s step (sparseloco_ms), the single largest per-step tax after
    checkpoints. This worker removes it from the hot path without touching
    the collective's math:

      * The training thread SNAPSHOTS the fragment's parameter slices to CPU
        (~45 MB, ~15 ms) and submits a job; the worker runs the UNCHANGED
        `coupled_sparse_rda_collective` against the snapshot over a dedicated
        GLOO group (state is CPU-resident already, so nothing stages to GPU
        and the hot NCCL communicator is never shared across threads).
      * Lane state (references / debts / momentum) is passed as live row
        VIEWS: torch slices share storage, so the worker's state mutations
        land in the real buffers. Only the parameter write is deferred.
      * The parameter pull is captured as a delta vs the snapshot and applied
        by the training thread at the NEXT fragment boundary (one step late).
        Error feedback + outer momentum make a one-step-delayed outer step
        semantically benign -- the same contract the FAA boundary pipeline
        and every DiLoCo-family async variant rely on.
      * `drain()` (wait idle, then apply the pending delta) MUST run before
        any checkpoint payload capture: the worker may have advanced refs/EF
        for a pull the params have not absorbed yet, and saving that split
        state would bake in a permanent offset on resume.

    Fragments select DISJOINT row ranges of the lane's tensors, so a job for
    fragment f+1 never races the state rows of in-flight fragment f; a
    single-slot queue plus the boundary cadence (one fragment per step)
    keeps at most one job in flight regardless.
    """

    def __init__(self) -> None:
        import queue as _queue
        import threading as _threading

        self._in: "_queue.Queue" = _queue.Queue(maxsize=2)
        self._ready: list = []
        self._error: BaseException | None = None
        self._lock = _threading.Lock()
        self._idle = _threading.Event()
        self._idle.set()
        self._thread = _mesh_threads.Thread(
            target=self._run, name=self.thread_name, daemon=True
        )
        self._thread.start()

    # Overridable so a second lane (the dense quant-delta merge pipelines
    # through this exact worker) shows up under its own thread name and
    # perf-trace tag instead of masquerading as csrda.
    thread_name = "csrda-fragment-worker"
    trace_tag = "csrda_frag"

    def _run(self) -> None:
        while True:
            job = self._in.get()
            if job is None:
                return
            self._idle.clear()
            started = _time.perf_counter()
            from mesh.runtime import perf_trace as _pt
            _pt.event(self.trace_tag, int(job.get("fragment_id", -1)), "coll_start")
            try:
                # Per-job collective: default is the coupled Sparse-RDA
                # fragment collective; a job may carry its own `fn` with the
                # SAME contract -- fn(**kwargs) -> (payload_bytes, n_params,
                # metrics), mutating kwargs["parameters"] in place. The
                # delta-vs-before / delayed-apply algebra below is what makes
                # the one-boundary-late apply preserve local progress, and it
                # is shared verbatim across lanes.
                fn = job.get("fn") or coupled_sparse_rda_collective
                payload_bytes, n_params, metrics = fn(
                    **job["kwargs"]
                )
                deltas = {}
                working = job["kwargs"]["parameters"]
                for key, before in job["before"].items():
                    deltas[key] = working[key] - before
                with self._lock:
                    self._ready.append(
                        {
                            "applies": job["applies"],
                            "deltas": deltas,
                            "payload_bytes": payload_bytes,
                            "n_params": n_params,
                            "metrics": dict(metrics),
                            "worker_ms": (_time.perf_counter() - started) * 1000.0,
                            "fragment_id": job["fragment_id"],
                        }
                    )
            except BaseException as exc:  # noqa: BLE001 - re-raised on main
                with self._lock:
                    self._error = exc
            finally:
                self._idle.set()

    def submit(self, job: dict) -> None:
        self._raise_if_failed()
        from mesh.runtime import perf_trace as _pt
        # BACKPRESSURE BOUND (2026-08-19 rank0 host-RAM leak): jobs carry
        # full CPU snapshots (before/applies/kwargs), and the queue was
        # unbounded — a lane whose collective runs slower than its boundary
        # cadence (WAN tails) accumulated gigabytes per boundary until the
        # OOM-killer fired (~10GB/20min measured). Skipping a boundary is
        # ALWAYS safe in these lanes: the un-shipped delta stays in
        # (param - reference) / EF and re-offers next window. Degraded
        # cadence is visible (skip counter); host death was not.
        cap = int(_os.environ.get("MESH_CSRDA_WORKER_MAX_QUEUE", "2"))
        if cap > 0 and self._in.qsize() >= cap:
            with self._lock:
                self._submit_skipped = (
                    getattr(self, "_submit_skipped", 0) + 1
                )
                skipped = self._submit_skipped
            _pt.event(
                self.trace_tag,
                int(job.get("fragment_id", -1)),
                "submit_skipped_backpressure",
            )
            if skipped <= 8 or skipped % 50 == 0:
                print(
                    f"csrda_worker_backpressure trace={self.trace_tag} "
                    f"skipped={skipped} queue={self._in.qsize()}",
                    flush=True,
                )
            return
        _pt.event(self.trace_tag, int(job.get("fragment_id", -1)), "submit")
        self._idle.clear()
        self._in.put(job)

    def poll_apply(self) -> dict | None:
        """Apply the oldest completed result on the CALLING thread."""
        self._raise_if_failed()
        with self._lock:
            if not self._ready:
                return None
            result = self._ready.pop(0)
        applied_started = _time.perf_counter()
        # The apply targets are VIEWS of live nn.Parameters (row/slice
        # selects). In-place math on an autograd leaf's view raises outside
        # no_grad -- the synchronous csrda path always applied under
        # no_grad, and this thread-shifted apply must match it exactly.
        with torch.no_grad():
            for key, target in result["applies"].items():
                delta = result["deltas"][key]
                target.add_(
                    delta.to(device=target.device, dtype=target.dtype)
                )
        result["apply_ms"] = (_time.perf_counter() - applied_started) * 1000.0
        from mesh.runtime import perf_trace as _pt
        _pt.event(
            self.trace_tag, int(result.get("fragment_id", -1)), "applied",
            worker_ms=round(result.get("worker_ms", 0.0), 1),
        )
        return result

    def wait_apply(self, timeout_s: float = 300.0) -> dict | None:
        """Apply the oldest result, WAITING for in-flight work to finish.

        Called at every fragment boundary before submitting the next job.
        `poll_apply` alone made the apply step rank-LOCAL: a rank whose
        worker finished 2 ms late applied fragment f one boundary later than
        its peers, so replicas that were bit-identical under the synchronous
        collective held different weights for a full cadence window while
        per-step gradient averaging mixed them (2026-08-07 audit). Waiting
        pins every rank's apply of fragment f to boundary f+1; the wait only
        blocks when the collective ran longer than a step -- where the
        synchronous path would have blocked the whole step anyway.
        """
        deadline = _time.monotonic() + timeout_s
        while True:
            result = self.poll_apply()
            if result is not None:
                return result
            if self._in.empty() and self._idle.is_set():
                with self._lock:
                    if not self._ready:
                        return None
                continue
            if _time.monotonic() > deadline:
                raise TimeoutError(
                    "csrda fragment worker result did not arrive in time"
                )
            _time.sleep(0.002)

    def drain(self, timeout_s: float = 300.0) -> list:
        """Finish in-flight work and apply EVERYTHING. Checkpoint-safe point."""
        deadline = _time.monotonic() + timeout_s
        while not self._in.empty() or not self._idle.is_set():
            self._raise_if_failed()
            if _time.monotonic() > deadline:
                raise TimeoutError("csrda fragment worker did not drain in time")
            _time.sleep(0.005)
        self._raise_if_failed()
        applied = []
        while True:
            result = self.poll_apply()
            if result is None:
                return applied
            applied.append(result)

    def _raise_if_failed(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise RuntimeError("csrda fragment worker failed") from error


class AsyncQuantDeltaWorker(AsyncCoupledFragmentWorker):
    """The dense quant-delta merge, pipelined like the csrda fragments.

    Same machinery, different lane: jobs carry their own collective `fn`
    (the trainer's `post_step_quant_delta_sync` run against a CPU snapshot
    over a dedicated gloo group), and the parameter pull lands as a delta at
    step N+1 -- so the on-thread cost at an every-24 boundary drops from the
    full merge (measured 1.9-3.5 s when the lane is active) to the snapshot
    (~15 ms), and the one-step-late apply keeps local optimizer progress via
    the shared delta-vs-before algebra. State (refs/EF/outer momentum) must
    be CPU-resident: the worker thread must never issue CUDA (capture-gate
    hazard) nor share the hot NCCL communicator.
    """

    thread_name = "quant-delta-worker"
    trace_tag = "quant_delta"
