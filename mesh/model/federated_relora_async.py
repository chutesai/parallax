"""Snapshot-safe bridge from federated ReLoRA state to async transport.

The training step may continue while an accepted expert update is encoded,
published, decoded, and repacked. A local LTE head must therefore advance only
to the exact factor/token snapshot included by the owner. Advancing to its
current factors would silently discard all optimization performed in flight.
"""

from __future__ import annotations

from mesh.runtime.fold_cadence import policy_state, policy_version, capture_clock_fields, fleet_clock, publication_clock

import json
import math
import threading
import time
import os
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Mapping

from mesh.model.row_scales import flatten as _flatten_alphas

import torch

from mesh.model.federated_relora import (
    FederatedReLoRACoordinator,
    PreparedFederatedCodeInstall,
    _FoldItem,
    periodic_restart_due,
)
from mesh.runtime.active_assignment import physical_owner
from mesh.runtime.async_expert_state import (
    CommittedInstallError,
    ExpertStateArtifact,
    ExpertStateKey,
    PreparedExpertState,
)
from mesh.runtime.federated_relora_state import (
    DecodedFederatedExpertState,
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)
from mesh.runtime.federated_relora_evidence import (
    EncodedFederatedHeadEvidence,
    FederatedHeadEvidence,
    encode_federated_head_evidence,
)

if TYPE_CHECKING:
    from mesh.model.federated_relora import FederatedReLoRALayerRuntime


# v2 (2026-08-23): inner frame is FRS2 (adds the -2 refusal sentinel to
# contribution_sequences). The codec string is the OUTER acceptance gate:
# bumping it makes an old binary reject the whole artifact cleanly.
_CODEC = "federated-relora-state-v2"


# --------------------------------------------------------------- r37 A5 helpers
# r37 A5: how many (base, scale) claims the artifact ledger keeps PER KEY. Bounded per
# key rather than globally so the ledger can never forget a triple an install still in
# flight will commit (Review round 3, P1).
_ISSUED_SLOTS_PER_KEY = 8


class _Unset:
    """Distinguishes "no record" from a POISONED record (r37 A5 seed conflicts)."""

    __slots__ = ()


_UNSET = _Unset()


def _batch_finite_enabled() -> bool:
    """r37 A5 kill switch: ``0`` restores the per-row ``bool(isfinite(row).all())``."""

    return os.environ.get("MESH_FEDERATED_RELORA_FOLD_BATCH_FINITE", "1") != "0"


def _seed_lock(bridge):
    """The seed bookkeeping lock, or a no-op for the stub bridges the harnesses use."""

    lock = getattr(bridge, "_checksum_seed_lock", None)
    return nullcontext() if lock is None else lock


def _purge_seeded_checksums(bridge) -> None:
    """Drop every checksum that came from a seed (Review round 2, P2).

    Disabling the mechanism must not leave OTHER keys' unverified seeds readable: the
    audit tick is a process-global counter, so a second bad seed could sit in the cache
    for an unbounded number of reads of ITS key. One bad seed means the invariant is
    false, so every seeded row goes, the pending side table is cleared, and the artifact
    ledger with it.

    Module level, not a method: the authoritative readers are called with STUB bridges
    (the coherence harnesses) that carry only the dicts.
    """
    with _seed_lock(bridge):
        seeded = getattr(bridge, "_checksum_seeded", None)
        cache = getattr(bridge, "_checksum_cache", None)
        if seeded:
            if cache:
                for cache_key in tuple(seeded):
                    cache.pop(cache_key, None)
            seeded.clear()
        pending = getattr(bridge, "_checksum_seed_pending", None)
        if pending:
            pending.clear()
        # The ledger is POISONED, never cleared (Review round 4, P1). Forgetting a
        # claim lets a different artifact re-record that triple clean, and an install
        # still in flight for the first one would then be seeded from the second --
        # reads would return the first artifact's bytes under the second's checksum,
        # and the same-version conflict guard would wave the second one through. A
        # poisoned slot is never seeded again; the per-key ring bounds the cost.
        issued = getattr(bridge, "_artifact_state_checksums", None)
        if issued:
            # snapshot: a prepare worker may be inserting a key meanwhile
            for ring in tuple(issued.values()):
                for slot in tuple(ring):
                    ring[slot] = None
    _stats = getattr(bridge, "_prepare_stats", None)
    if _stats is None:
        _stats = bridge._prepare_stats = {}
    _stats["authoritative_read_seed_purges"] = (
        _stats.get("authoritative_read_seed_purges", 0.0) + 1.0
    )


def _retire_seeds_if_rolled_back(bridge) -> None:
    """Drop every outstanding seed once the kill switch goes off, live."""
    if not (
        getattr(bridge, "_checksum_seeded", None)
        or getattr(bridge, "_checksum_seed_pending", None)
    ):
        return
    if os.environ.get("MESH_FEDERATED_RELORA_AUTH_READ_SEED", "1") != "0":
        return
    _purge_seeded_checksums(bridge)


def finite_flags(rows, *, batched: bool | None = None) -> list[bool]:
    """``[bool(torch.isfinite(row).all()) for row in rows]`` -- with ONE device sync.

    r37 A5. Per row, ``bool(tensor)`` is a device->host synchronization: the training
    thread blocks until everything queued ahead of it has run. Inside the fold's admit
    phase the rows are DECODED in the same loop (an H2D plus the unpack kernels), so the
    legacy shape was launch-wait-launch-wait -- N full round trips with no overlap, on a
    roster of up to ``world_size`` rows per cohort.

    Batched, every row's reduction is issued first and the host reads the stacked result
    once. The verdicts are elementwise identical: ``isfinite(row).all()`` is evaluated per
    row exactly as before, only the host read is shared. Rows on different devices are
    grouped, so a mixed-residency cohort costs one sync PER DEVICE, never one per row, and
    ``torch.stack`` can never see a cross-device list.
    """

    rows = list(rows)
    if not rows:
        return []
    if batched is None:
        batched = _batch_finite_enabled()
    if not batched:
        return [bool(torch.isfinite(row).all()) for row in rows]
    flags: list[bool | None] = [None] * len(rows)
    groups: dict[tuple, list[int]] = {}
    for index, row in enumerate(rows):
        device = row.device
        groups.setdefault((device.type, device.index), []).append(index)
    for indices in groups.values():
        if len(indices) == 1:
            flags[indices[0]] = bool(torch.isfinite(rows[indices[0]]).all())
            continue
        stacked = torch.stack(
            [torch.isfinite(rows[index]).all() for index in indices]
        )
        for index, value in zip(indices, stacked.tolist(), strict=True):
            flags[index] = bool(value)
    return [bool(flag) for flag in flags]

_PREPARED_EVIDENCE_CPU = (
    os.environ.get(
        "MESH_FEDERATED_RELORA_PREPARED_EVIDENCE_DEVICE", "cuda"
    ).strip().lower()
    == "cpu"
)


def _offload_encoded(
    encoded: EncodedFederatedHeadEvidence,
) -> EncodedFederatedHeadEvidence:
    """Retained-copy device policy for the pending-evidence pool.

    The pool holds reconstructed + EF rows per pending key until the owner
    folds; under leader-only capture every lane's keys concentrate on local
    rank 0, where the device-resident pool alone can exceed the headroom.
    Every consumer is device-agnostic (cross-device copy_, CPU-native wire
    reference, CPU snapshot rows already flow through the same sinks), so
    host residency changes bytes, not semantics. Call sites must order this
    AFTER the side-stream fence so the copies read finished encodes.
    """
    if not _PREPARED_EVIDENCE_CPU:
        return encoded
    moved = {}
    for field in ("reconstructed", "next_error_feedback"):
        value = getattr(encoded, field)
        if value is not None and value.is_cuda:
            moved[field] = value.to("cpu")
    if not moved:
        return encoded
    return replace(encoded, **moved)


def _box_member_totals_of(snapshot) -> list[tuple[int, ...]] | None:
    """The captured box member totals of one snapshot as the runtime's ACK
    paths take them (one tuple per expert), or None for a flat capture on a
    rank without box counts (current totals become the baseline)."""
    totals = tuple(getattr(snapshot, "box_member_totals", ()) or ())
    return [totals] if totals else None


def _local_node_composer_ids(composer_id: int, world_size: int) -> list[int]:
    """Composer ids on this physical node (same span rule as the controller)."""
    import os as _os

    span = max(1, int(_os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8))
    start = (int(composer_id) // span) * span
    return [c for c in range(start, start + span) if c < int(world_size)]


def _reanchor_lag_limit(policy=None) -> int:
    """Versions of lag the OWNER will still admit (`0 < row_lag <= limit`).

    Sender-side cleanup must use the same limit the owner admission path
    uses, or an uploaded row is destroyed before re-anchor can fold it.

    With a sealed expert profile the value is the profile's.  With nothing
    sealed it is what the base commit reads: the process environment.
    """
    from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY

    if policy is not None and policy is not DEFAULT_EXPERT_LANE_POLICY:
        return max(0, int(getattr(policy, "reanchor_lag", 2)))
    import os as _os

    try:
        return max(
            0,
            int(_os.environ.get("MESH_FEDERATED_RELORA_REANCHOR_LAG", "2") or 2),
        )
    except (TypeError, ValueError):
        return 2


def _reset_head_after_absolute_refusals() -> int:
    """Consecutive refused plain-absolute resyncs on one key before the
    sender resets its head generation (livelock breaker, never the first
    response). The owner consumes a plain absolute on a stale slot as a
    zero-contribution re-anchor, so this should not trigger on a current
    fleet; it bounds an unknown refusal loop instead of looping forever."""
    import os as _os

    try:
        return max(
            1,
            int(
                _os.environ.get(
                    "MESH_FEDERATED_RELORA_RESET_HEAD_AFTER_REFUSALS", "3"
                )
                or 3
            ),
        )
    except (TypeError, ValueError):
        return 3


def _reanchor_only_deferral_limit() -> int:
    """Attempts an all-re-anchor cohort is held for before it is consumed
    as zero-contribution re-anchors (Review b019 round-2 #6)."""
    import os as _os

    try:
        return max(
            1,
            int(
                _os.environ.get(
                    "MESH_FEDERATED_RELORA_REANCHOR_ONLY_DEFERRALS", "3"
                )
                or 3
            ),
        )
    except (TypeError, ValueError):
        return 3


class IssuedVersionCollision(RuntimeError):
    """A mint path asked for a version this owner already issued (or another
    fold reserved) for the key -- the same-version fork class (start022,
    2026-09-09). Every mint path issues under ``_issue_lock``; folds reserve
    their number before the first master mutation, so this is a bug guard,
    never a routine refusal."""


class FoldInProgress(RuntimeError):
    """A repair/terminal keyframe was requested while an owner fold for the
    key is between its version reservation and its self-stage. The pump
    retries next poll; minting now would re-label the pre-fold bytes at the
    fold's version (the start022 fork)."""


@dataclass(frozen=True)

class AuthoritativeExpertState:
    key: ExpertStateKey
    runtime_index: int
    expert_id: int
    codes: torch.Tensor
    alphas: torch.Tensor
    carry: torch.Tensor
    base_version: int
    scale_version: int
    checksum: str


@dataclass(frozen=True)
class LocalHeadSnapshot:
    key: ExpertStateKey
    runtime_index: int
    expert_id: int
    base_version: int
    sequence: int
    factor_rows: torch.Tensor
    assignment_counts: torch.Tensor
    total_assignment_counts: torch.Tensor
    # Full-state checksum of the bank this snapshot was captured against;
    # rides the evidence manifest so the owner can reject right-version
    # wrong-content bases. Empty on snapshots restored from pre-field
    # checkpoints.
    base_checksum: str = ""
    # This head restarted its anchor generation (wrong-base reset after
    # repair); the owner must zero its stored factor anchor before
    # consuming. Sticky until one of this rank's rows is consumed.
    anchor_reset: bool = False
    # Head-write generation at capture time; rides reset markers so the
    # owner's slot-zeroing is idempotent PER GENERATION -- a duplicate
    # marker (lost ACK, TTL expiry regeneration) must not re-zero a slot
    # already healed for this generation (Review ae65 r9 #1).
    head_generation: int = -1
    # BOX ROW (WP11, adapter box sync): set on the box leader's snapshot when
    # the box holds this row bit-identically on every rank -- the row ships
    # once, stamped with the box's composer ids and token weight, and the
    # other ranks skip the capture. Empty on every other snapshot (and on
    # snapshots restored from older checkpoints). The local count tensors
    # above keep their per-rank meaning (anchor validation at install).
    box_participants: tuple[int, ...] = ()
    box_participant_counts: tuple[int, ...] = ()
    box_assignment_count: int = -1
    box_total_assignment_count: int = -1
    # The box members' cumulative token totals at capture (every capture on a
    # box-synced rank, box row or not): the ACK advances the box anchor to
    # this boundary, so a delayed ACK never erases the window accumulated
    # since (Review round 6 #2).
    box_member_totals: tuple[int, ...] = ()
    fold_policy_version: int = 0
    fold_window_index: int = -1
    fleet_capture_tokens: int = 0
    fold_window_tokens: int = 0
    fold_window_origin: int = 0


@dataclass(frozen=True)
class PreparedAsyncFederatedInstall:
    artifact: ExpertStateArtifact
    decoded: DecodedFederatedExpertState
    code_install: PreparedFederatedCodeInstall
    local_snapshot: LocalHeadSnapshot | None

    def is_ready(self) -> bool:
        return self.code_install.is_ready()


@dataclass(frozen=True)
class AsyncOwnerFoldResult:
    artifact: ExpertStateArtifact
    contribution_sequences: torch.Tensor
    delta_norm: float
    applied_delta_norm: float
    owner_full_delta_norm: float
    authoritative_delta_norm: float
    quant_residual_norm: float
    quant_master_norm: float
    carry_error_ratio: float
    fold_hysteresis_margin: float = 0.0
    accepted_assignment_total: int | None = None


# CPU qualification soak knob (ops/qual/soak_fleet.py lanes_fold_pipeline):
# MESH_QUAL_FOLD_TAIL_FAULT_ONCE=1 makes the FIRST pipelined fold tail raise on
# the worker so the retry / rollback recovery path is drilled on real folds.
# Read once at import; never set by a production wrapper.
from mesh.runtime.qual_context import qual_knob as _qual_knob

_QUAL_FOLD_TAIL_FAULT = {"armed": _qual_knob("MESH_QUAL_FOLD_TAIL_FAULT_ONCE") == "1", "fired": False}


def _qual_fold_tail_compute(compute, key):
    if not _QUAL_FOLD_TAIL_FAULT["armed"] or _QUAL_FOLD_TAIL_FAULT["fired"]:
        return compute

    def _faulting():
        if not _QUAL_FOLD_TAIL_FAULT["fired"]:
            _QUAL_FOLD_TAIL_FAULT["fired"] = True
            raise RuntimeError(
                "MESH_QUAL_FOLD_TAIL_FAULT_ONCE: injected fold-tail fault for "
                f"{getattr(key, 'wire_key', key)!r}"
            )
        return compute()

    return _faulting


@dataclass(frozen=True)
class _FoldTailInputs:
    """Snapshots the training thread hands to the background fold pipeline
    (mesh/model/federated_relora_fold_pipeline.py): fp32 COPIES of the
    masters after the apply, the alphas, the scale policy and the previous
    authoritative codes/alphas on the CPU. The worker reads nothing live."""

    masters: tuple[torch.Tensor, ...]
    old_alphas: tuple[float, ...]
    fold_number: int
    scale_policy: str
    scale_ema: float
    scale_update_every: int
    ternary_24: bool
    previous_codes: torch.Tensor
    previous_alphas: torch.Tensor
    previous_carry: torch.Tensor
    base_version: int
    new_version: int
    previous_scale_version: int
    contribution_sequences: torch.Tensor
    restart_after_apply: bool
    hysteresis: float = 0.0
    scale_rows: tuple[int, int] | None = None
    policy: object = None
    window_key: int = -1


@dataclass
class _FoldTail:
    """What the worker returns: the requantized state and its encoded patch."""

    new_codes: torch.Tensor
    new_alphas: torch.Tensor
    alpha_values: tuple[float, ...]
    quant: dict
    alpha_changed: bool
    new_scale_version: int
    encoded: object
    flips: int
    alpha_max_delta: float
    worker_ms: float = 0.0
    fold_number: int = 0
    window_key: int = -1


@dataclass(frozen=True)
class _FoldRollbackState:
    """Everything `_apply_owner_delta` + `_settle_owner_factor_anchor` change,
    captured on the training thread right BEFORE the apply when the tail is
    going to the background pipeline, so a tail that cannot be committed can
    be rolled back (Review round 2, #3): fp32 master copies, the decay
    product, the outer-momentum tuple, the control-variate master anchors and
    staged full target, the factor-anchor rows and the reset-generation
    ledger entries for the key."""

    masters: tuple
    decay_product: float
    outer_momentum: tuple | None
    master_anchors: tuple | None
    staged_full_target: object | None
    factor_anchor_rows: object | None
    reset_ledger: dict
    # fold balance: the fleet-term Muon buffers and fold count for the key
    # ((buffers, folds) or None when the key had no state before the apply)
    fleet_muon: tuple | None = None
    # r33 round 7: the post-issuance bookkeeping the commit path advances BEFORE the transaction
    # closes -- restored with the masters so re-offered rows meet the same references
    consumed_sequences: object | None = None     # torch tensor clone or None (absent before)
    stale_anchor_slots: frozenset | None = None
    box_covered: dict | None = None
    lineage_ring: tuple | None = None
    issued_version: int | None = None            # the issued-version / scale / restart floors before
    issued_scale: int | None = None              # the commit (an artifact issued inside a rolled-back
    issued_restart_floor: int | None = None      # transaction was never published: its number is retracted)
    # r33 round 8: protocol state the commit path writes at issuance / restart / refusal handling
    restarted_tokens: int | None = None          # fleet_clock(rt).restarted[eid]
    rewarm_duration: int | None = None           # fleet_clock(rt).rewarm_durations[eid]
    restart_rewarm_window: object | None = None  # self._restart_rewarm_windows[key]
    pending_fold_version: object | None = None   # self._pending_fold_versions[key] (the activation fence)
    pending_refusals: object | None = None       # self._pending_refusals[key] (undelivered -2 ACKs)
    pending_quantizer_policy: object | None = None   # runtime.pending_quantizer_policy[eid]
    restart_drain: object | None = None          # fleet_clock(rt).restart_drains[eid] (retention counter)


@dataclass(eq=False)
class PendingOwnerFold:
    """A fold whose masters are already applied and whose TAIL (requantize +
    encode) runs on the background fold pipeline. `commit_evidence_cohort`
    returns it instead of an AsyncOwnerFoldResult; the controller commits it
    (`finish_pending_fold`) at a later model-safe boundary or abandons it."""

    key: ExpertStateKey
    item: object
    ticket: object
    previous: AuthoritativeExpertState
    source_step: int
    activation_step: int
    update_id: str
    contribution_sequences: torch.Tensor
    delta_norm: float
    applied_delta_norm: float
    owner_full_delta_norm: float
    authoritative_delta_norm: float
    restart_after_apply: bool
    noop_watermark: dict
    participation: tuple  # (composer_id, semantics, participants, masked) rows for the consumed/stale bookkeeping
    submitted_at: float = field(default_factory=time.monotonic)
    reference_window_tokens: int = 0  # pinned before an asynchronous tail crosses a stage
    fleet_clock_state: dict | None = None
    rewarm_token_length: int = 0
    rollback: object = None  # _FoldRollbackState captured before the apply (pipeline path)
    recovery: str = ""  # "" | "retried" | "rolled_back" | "discarded" (set by recover_deferred_fold_tail)
    lineage_epoch: int = -1  # the key's lineage when the masters moved (round 4: a replaced lineage discards)
    prepared: bool = False  # ACK context (contribution sequences, participation, restart flag) filled in
    accepted_assignment_total: int | None = None



@dataclass
class _AdmitContext:
    """Everything one admission attempt needs, shared by the legacy inline path and the
    r37 split path (pure classification + on-thread apply). Device handles live here;
    the PICKLABLE snapshots the classifier takes are built by ``_admit_snapshots``."""

    key: "ExpertStateKey"
    evidence: tuple
    runtime_index: int
    expert_id: int
    runtime: object
    item: object
    owner: int
    previous: object
    quorum: int
    required_ids: frozenset
    require_checksum: bool
    device: object
    zero_row: object
    stored_anchor_rows: object
    source_step: int


@dataclass(frozen=True)
class _AdmitKey:
    """The fold pipeline key of an ADMIT ticket (r37 A3).

    Distinct from the expert key the fold TAIL uses, so one key can hold both without
    colliding with the pipeline's one-ticket-per-key rule, and so the controller can tell
    an admit outcome from a tail outcome in the shared FIFO."""

    key: object

    @property
    def wire_key(self) -> str:
        return f"admit:{getattr(self.key, 'wire_key', self.key)}"


@dataclass
class _PendingAdmit:
    """An admit ticket in flight, or its delivered decisions awaiting the next fold."""

    ticket: object
    witness: str
    submitted_step: int
    decisions: object = None


def _admit_max_defer_steps() -> int:
    """Polls a fold may wait for an in-flight admit ticket before folding synchronously."""
    try:
        return max(1, int(
            os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MAX_DEFER_STEPS", "4") or 4))
    except (TypeError, ValueError):
        return 4


def _admit_min_offload_ms() -> float:
    """How expensive the classification must MEASURE before it is worth a sidecar ticket.

    Offloading costs this key one fold poll (submit, defer, restore the roster, re-take it
    next poll). Measured on the r37 bench (docs/ops/R37_OWNER_LANE.md), the pure
    classification is 0.2 ms at C=32, 0.8 ms at C=80 and 2.6 ms at C=160 -- far below the
    fold-phase admit lap, which is dominated by the authoritative-state checksum and the
    per-row device decode. Paying a poll for 1 ms would be a regression, so the lane arms
    itself only once a key's own synchronous classification (EWMA) crosses this floor.
    0 forces it on (tests, and any fleet whose rosters make classification dominate)."""
    try:
        return max(0.0, float(
            os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT_MIN_MS", "5") or 5))
    except (TypeError, ValueError):
        return 5.0


@dataclass
class _AdmitResult:
    """What admission hands the rest of ``commit_evidence_cohort``."""

    by_composer: dict
    client_rows: dict
    prereduced_slots: set
    reanchor_slots: set
    desync_drops: list


def _compute_fold_tail(inputs: _FoldTailInputs) -> _FoldTail:
    """The fold tail as a pure function (worker side, CPU-only): requantize the
    master snapshots, encode the state patch against the previous codes,
    compute the fold-quality numbers. Same functions, same order, same bytes
    as the synchronous tail in `commit_evidence_cohort`."""
    from mesh.model.federated_relora import requantize_masters
    from mesh.model.row_scales import flatten as _flatten_alphas
    from mesh.runtime.federated_relora_state import encode_federated_expert_state

    t0 = time.perf_counter()
    codes, alpha_values, quant = requantize_masters(
        inputs.masters,
        inputs.old_alphas,
        scale_policy=inputs.scale_policy,
        scale_ema=inputs.scale_ema,
        scale_update_every=inputs.scale_update_every,
        fold_number=inputs.fold_number,
        permit_scale_update=True,
        ternary_24=inputs.ternary_24,
        previous_codes=inputs.previous_codes,
        hysteresis=inputs.hysteresis,
        policy=inputs.policy,
    )
    new_codes = torch.cat(tuple(code.reshape(-1) for code in codes))
    new_alphas = _flatten_alphas(alpha_values, row_scales=inputs.scale_rows is not None)
    alpha_changed = bool(torch.any(new_alphas != inputs.previous_alphas))
    new_scale_version = int(inputs.previous_scale_version) + int(alpha_changed)
    encoded = encode_federated_expert_state(
        inputs.previous_codes,
        new_codes,
        new_alphas,
        torch.empty(0, dtype=torch.bfloat16),  # canonical carry is OFF when the tail is deferred (see _fold_pipeline_for)
        kind="patch",
        base_version=int(inputs.base_version),
        new_version=int(inputs.new_version),
        scale_version=new_scale_version,
        contribution_sequences=inputs.contribution_sequences,
        restart_after_apply=bool(inputs.restart_after_apply),
        scale_rows=inputs.scale_rows,
    )
    flips = int((new_codes != inputs.previous_codes).sum())
    alpha_max_delta = float((new_alphas - inputs.previous_alphas).abs().max())
    return _FoldTail(
        new_codes=new_codes,
        new_alphas=new_alphas,
        alpha_values=tuple(alpha_values),
        quant=dict(quant),
        alpha_changed=alpha_changed,
        new_scale_version=new_scale_version,
        encoded=encoded,
        flips=flips,
        alpha_max_delta=alpha_max_delta,
        worker_ms=(time.perf_counter() - t0) * 1000.0,
        fold_number=int(inputs.fold_number),
        window_key=int(inputs.window_key),
    )


from contextlib import contextmanager as _contextmanager


@_contextmanager
def _gated_prepare_stream(bridge, stream):
    """Enter the prepare side-stream AFTER the caller holds the capture gate.

    The activation-event wait below enqueues cudaStreamWaitEvent -- itself a
    capture-invalidating CUDA action under capture_error_mode="global" -- so
    it must not run before CAPTURE_GATE.background() is held (Review blocking
    finding #1: both prepare variants issued this wait BEFORE acquiring the
    gate, racing the msa phase-transition recapture once
    `_last_activation_event` was populated). Use strictly as the SECOND item
    of a `with CAPTURE_GATE.background(), _gated_prepare_stream(...)`
    statement: with-items enter left to right, so the gate is held first.
    """
    if stream is None:
        yield
        return
    # Order side-stream reads after the last activation's default-stream
    # state writes -- and only those, not the training kernels queued behind
    # them.
    gate = getattr(bridge, "_last_activation_event", None)
    if gate is not None:
        stream.wait_event(gate)
    with torch.cuda.stream(stream):
        yield


class StagedSpoolReference:
    """Pre-serialized spool reference row (WS-B F3b).

    Built by the evidence-prepare worker on ITS stream at encode time, so
    the publish worker's spool detour commits already-staged CPU bytes
    behind a CUDA event fence instead of paying a default-stream D2H per
    artifact.
    """

    __slots__ = ("sequence", "_row", "_event", "_cached")

    def __init__(self, sequence: int, row, event=None) -> None:
        self.sequence = int(sequence)
        self._row = row  # bf16 CPU tensor (pinned when copied off-device)
        self._event = event  # CUDA event fencing the async D2H, if any
        self._cached: bytes | None = None

    def reference_bytes(self) -> bytes:
        if self._cached is None:
            if self._event is not None:
                # Event fence: the D2H was issued on the prepare worker's
                # stream; commit only after it lands.
                self._event.synchronize()
            self._cached = (
                self._row.contiguous().view(torch.uint8).numpy().tobytes()
            )
        return self._cached


def _stage_spool_reference(
    reference: torch.Tensor, sequence: int
) -> StagedSpoolReference:
    row = reference.detach().reshape(-1)
    if row.is_cuda:
        host = torch.empty(
            row.numel(), dtype=torch.bfloat16, device="cpu", pin_memory=True
        )
        host.copy_(row.to(torch.bfloat16), non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        return StagedSpoolReference(sequence, host, event)
    # CPU-resident reference: clone so later in-place advances of the live
    # reference row cannot mutate the staged snapshot.
    return StagedSpoolReference(
        sequence, row.to(torch.bfloat16).clone(), None
    )


@dataclass(frozen=True)
class PreparedLocalHeadEvidence:
    snapshot: LocalHeadSnapshot
    encoded: EncodedFederatedHeadEvidence
    # WS-B F3b: staged spool reference bytes, present only when
    # MESH_FEDERATED_RELORA_PREREDUCE_WORKER=1 and the row is a non-owned
    # delta destined for the prereduce spool. None keeps the historical
    # dispatch path byte-identical.
    spool_reference: StagedSpoolReference | None = None


class OwnerSelfStageRefused(RuntimeError):
    """A minted lineage reset the owner's own receiver refused to stage."""


def _capture_stage_is_async(tensor) -> bool:
    """Whether staging this tensor enqueues a DMA that must be fenced.

    A seam, not a policy: only a device tensor's `copy_(non_blocking=True)`
    is asynchronous, but tests with no CUDA device need to drive the fence
    and its failure path.
    """
    return bool(tensor.is_cuda)


def _capture_stage_event():
    """The single fence behind a batch's staged copies (fault-injection seam)."""
    return torch.cuda.Event()


def _capture_pool_forced() -> bool:
    """Test-only: route HOST-resident capture tensors through the pinned
    pool as well, so the staging/copy-out/exhaustion behaviour is
    exercisable on a machine with no CUDA device. Never set in production
    (a host tensor has nothing to stage and the copy is pure overhead)."""
    return (
        os.environ.get("MESH_FEDERATED_RELORA_CAPTURE_PINNED_POOL_FORCE", "0")
        == "1"
    )


_SNAPSHOT_MISSING = object()


class _SnapshotStore(dict):
    """`{(key, sequence): LocalHeadSnapshot}` with an O(1) per-key index.

    r37 A1.2. The install paths (`apply_prepared`, `_post_commit_bookkeeping`,
    `_drop_key_snapshots`, the retirement sweep) all needed "every snapshot
    belonging to THIS key" and got it by materialising and walking the whole
    mapping. On an owner that mapping holds thousands of pending sequences,
    and the walk runs under `_snapshot_lock` on the TRAINING thread once per
    installed artifact (~68 per poll).

    Subclassing `dict` rather than keeping a parallel index beside it is
    deliberate: every existing mutation site -- `__setitem__`, `pop`, and the
    `clear()` on checkpoint load/reset -- keeps working unchanged and cannot
    drift out of step with the index. Per-key iteration order is exactly the
    order the full-mapping walk produced (insertion order restricted to the
    key), so the callers' behaviour is identical.
    """

    __slots__ = ("_by_key",)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self._by_key: dict[object, dict[int, object]] = {}
        if args or kwargs:
            self.update(*args, **kwargs)

    # -- reads -------------------------------------------------------
    def items_for_key(self, key) -> tuple:
        """`((key, sequence), snapshot)` pairs for `key`, insertion-ordered.

        Returns a materialised tuple: callers mutate the mapping while
        iterating (eviction), exactly as they did over `tuple(items())`.
        """
        bucket = self._by_key.get(key)
        if not bucket:
            return ()
        return tuple(((key, sequence), value) for sequence, value in bucket.items())

    def keys_for_key(self, key) -> tuple:
        bucket = self._by_key.get(key)
        if not bucket:
            return ()
        return tuple((key, sequence) for sequence in bucket)

    # -- mutations ---------------------------------------------------
    def __setitem__(self, compound, value) -> None:
        # Transactional. An entry present in the mapping but missing from the
        # index (or the reverse) is a retained snapshot that no cleanup path
        # -- install, retirement, key drop -- can find, so a MemoryError
        # between the two writes would leak its tensors for the rest of the
        # run.
        key, sequence = compound
        by_key = self._by_key
        bucket = by_key.get(key)
        created = bucket is None
        previous = _SNAPSHOT_MISSING
        try:
            if created:
                bucket = by_key[key] = {}
            else:
                previous = bucket.get(sequence, _SNAPSHOT_MISSING)
            bucket[sequence] = value
            super().__setitem__(compound, value)
        except BaseException:
            if created:
                by_key.pop(key, None)
            elif previous is _SNAPSHOT_MISSING:
                bucket.pop(sequence, None)
                if not bucket:
                    by_key.pop(key, None)
            else:
                bucket[sequence] = previous
            raise

    def __delitem__(self, compound) -> None:
        super().__delitem__(compound)
        self._unindex(compound)

    def _unindex(self, compound) -> None:
        key, sequence = compound
        bucket = self._by_key.get(key)
        if bucket is None:
            return
        bucket.pop(sequence, None)
        if not bucket:
            self._by_key.pop(key, None)

    def pop(self, compound, *default):
        try:
            value = super().pop(compound)
        except KeyError:
            if default:
                return default[0]
            raise
        self._unindex(compound)
        return value

    def popitem(self):
        compound, value = super().popitem()
        self._unindex(compound)
        return compound, value

    def clear(self) -> None:
        super().clear()
        self._by_key.clear()

    def setdefault(self, compound, default=None):
        if compound in self:
            return self[compound]
        self[compound] = default
        return default

    def update(self, *args, **kwargs) -> None:  # noqa: D102
        for other in args:
            pairs = other.items() if hasattr(other, "items") else other
            for compound, value in pairs:
                self[compound] = value
        for compound, value in kwargs.items():
            self[compound] = value

    def copy(self) -> "_SnapshotStore":
        return _SnapshotStore(self)


class FederatedReLoRAAsyncBridge:
    """Create, prepare, and atomically activate per-expert WAN artifacts."""

    def __init__(
        self,
        coordinator: FederatedReLoRACoordinator,
        *,
        run_id: str,
        membership_epoch: int,
        expert_lane_policy=None,
    ) -> None:
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        if not run_id:
            raise ValueError("async federated ReLoRA run id must be non-empty")
        if membership_epoch < 0:
            raise ValueError("membership epoch must be non-negative")
        self.coordinator = coordinator
        self._expert_policy = extract_expert_lane_policy(expert_lane_policy)
        self.run_id = str(run_id)
        self.membership_epoch = int(membership_epoch)
        self.composer_id = int(coordinator.composer_id)
        self.world_size = int(coordinator.world_size)
        self._locations: dict[ExpertStateKey, tuple[int, int]] = {}
        for runtime_index, runtime in enumerate(coordinator.runtimes):
            for expert_id in range(runtime.n_experts):
                key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                if key in self._locations:
                    raise ValueError(
                        f"duplicate asynchronous expert key {key.wire_key}"
                    )
                self._locations[key] = (runtime_index, expert_id)
        # Sequences are validated per (key, composer) by receivers that outlive
        # this process -- the backbone relays hold node-level evidence state
        # across trainer restarts and reject non-advancing sequences. A counter
        # that restarts at 0 therefore silently blacklists every offer from a
        # relaunched trainer (the 2026-08-07 desync). Seeding with a per-launch
        # wall-clock base keeps restarts monotonic; the 2**20 spacing leaves
        # ~1M snapshots per key within one launch before colliding with a
        # launch started one second later.
        launch_sequence_base = int(time.time()) << 20
        self._next_sequences = {
            key: launch_sequence_base for key in self._locations
        }
        self._snapshots: _SnapshotStore = _SnapshotStore()
        self._prepared_evidence: dict[
            tuple[ExpertStateKey, int],
            PreparedLocalHeadEvidence,
        ] = {}
        self._uploaded_evidence: set[tuple[ExpertStateKey, int]] = set()
        # Owner-side ledger of the last CONSUMED snapshot sequence per
        # composer per key: the reference generation delta evidence must be
        # taken against. Ephemeral by design (see commit_evidence_cohort).
        # Delta rows in flight (sent, not yet acked/declared dead), keyed by
        # expert key -> snapshot sequence. While a key has an unacked delta,
        # the next capture ships ABSOLUTE-bf16: a second delta captured
        # against the same reference generation is dropped by the owner as a
        # reference desync (ack race, 2026-08-07 audit) and forces a resync;
        # an absolute row is always consumable and resets the anchor exactly.
        self._inflight_delta_sequences: dict = {}
        # UPLOAD TOKEN (Review b019 round-2 #1): snapshots whose encoded
        # artifact the publisher may still hold or deliver. Set at encode
        # time with the delta pin, cleared when the publisher reports the
        # upload durable (commit_local_evidence_upload) or dropped
        # (discard_local_snapshot). A pending snapshot is RETAINED across an
        # overtaking install like an uploaded one, so its pin stays live
        # exactly as long as the owner might still consume the row.
        self._pending_publish: set[tuple[ExpertStateKey, int]] = set()
        self._consumed_evidence_sequences: dict[
            ExpertStateKey, torch.Tensor
        ] = {}
        # Composers whose last consumption ran through a pre-reduced node row
        # (their owner-side anchor slot no longer tracks their reference).
        self._owner_intake: dict[ExpertStateKey, dict[int, int]] = {}
        self._stale_anchor_slots: dict[ExpertStateKey, set[int]] = {}
        # WP11: per key, the box members covered by a consumed box row and the
        # step that row was captured at; a member's own flat row captured at or
        # before it is refused (it would re-anchor at an older head and the
        # next delta would replay the interval up to the box capture)
        self._box_covered_steps: dict[ExpertStateKey, dict[int, int]] = {}
        self._box_rows_admitted: dict[ExpertStateKey, dict[int, tuple[tuple[int, ...], int]]] = {}
        # Durable per-key ReLoRA restart watermark (Review restart review,
        # Q1/Q5): the highest restart boundary this node has EXECUTED. Every
        # artifact -- patch or repair keyframe -- carries the owner's
        # last_restart_version; an install whose manifest exceeds this
        # watermark executes the restart, so missed flagged boundaries heal
        # at the next install of any kind. Checkpointed and restored across
        # both fences with the other durable ledgers.
        self._restart_applied_versions: dict[ExpertStateKey, int] = {}
        # Length belongs to a restart boundary, including delayed installs,
        # missed-boundary repair, failed-reset retries and checkpoint resume.
        self._restart_rewarm_windows: dict[ExpertStateKey, tuple[int, int]] = {}
        # Keep the installed (or retry-pinned) head separately: issuing the
        # next restart must not change repairs for the still-installed one.
        self._restart_head_rewarm_windows: dict[ExpertStateKey, tuple[int, int]] = {}
        # KNOWN ZERO for every hosted key at cold start (Review b019 round-8):
        # a genuinely fresh key must be distinguishable from one of unknown
        # provenance (legacy checkpoint), or a no-op artifact minted at a
        # cadence multiple would cadence-floor the missing entry and
        # advertise a boundary no contributing fold ever crossed -- every
        # consumer below it would discard its head. The entry is durable
        # (checkpointed with the ledger) and becomes exact truth as
        # boundaries execute.
        for _hosted in self._locations:
            self._restart_applied_versions[_hosted] = 0
        # Version whose install last popped the key's lineage ring: no base
        # below it can re-anchor again (see _apply_restart_after_install).
        self._lineage_floor: dict[ExpertStateKey, int] = {}
        # ASYNC_EXPERT_LANE_V2 §2.1: per-expert ring of superseded bases
        # (version, checksum), newest last. Evidence whose (base_version,
        # base_checksum) matches a ring entry within the lag bound is
        # re-anchored into the current fold instead of dropped: delta rows
        # reconstruct against SEQUENCE-addressed anchors (version drift
        # cannot corrupt them) and the consumed-sequence ledger already
        # rejects double-consumption, so the only cost of lag is first-order
        # staleness -- accepted by design, bounded by the ring length.
        # In-memory only: after a resume the ring is empty, lag rows are
        # excluded once, and senders self-heal with an absolute resync.
        self._base_lineage: dict[ExpertStateKey, list[tuple[int, str]]] = {}
        # Highest base_version this owner has ever ISSUED per key (Review
        # 51f2 r2 #2): folds create and publish v+1 before it activates
        # locally, so the live version can lag what the fleet already holds
        # -- and a deadline-latched save keeps the live version while the
        # pending artifact is lost. Durable (bridge state_dict); repairs
        # mint above it and folds refuse to start below it.
        self._issued_versions: dict[ExpertStateKey, int] = {}
        # Highest scale_version ever issued per key (Review 51f2 r3 #3): a
        # pending alpha-changing fold issues (v+1, s+1); a consumer that
        # installed it refuses any keyframe at scale s (the keyframe
        # install path requires next_scale >= current_scale), so a repair
        # after a deadline save must floor its scale here too.
        self._issued_scales: dict[ExpertStateKey, int] = {}
        # Version-issuance lock + fold-in-progress fence (start022 fork
        # postmortem, 2026-09-09): the training-thread fold computed base+1
        # at fold START and recorded it only at create_artifact, hundreds
        # of ms later; in that window the poll-thread repair/census pump
        # (encode_keyframe) minted max(base, issued)+1 = the SAME number
        # with the PRE-fold bytes and advanced the owner base. Whichever
        # artifact reached a receiver second was refused (learners
        # poisoned; the relay bank kept the keyframe and served the
        # same-version absolute forever). Now every mint path issues under
        # _issue_lock, a fold RESERVES its number right before its first
        # master mutation and keeps the key in _folds_in_progress until
        # the controller self-staged the artifact (fold_finished) or the
        # fold aborted (fold_aborted); repair/terminal keyframes raise
        # FoldInProgress meanwhile (the pump backs off and retries).
        self._issue_lock = threading.RLock()
        self._reserved_versions: dict[ExpertStateKey, int] = {}
        self._folds_in_progress: dict[ExpertStateKey, float] = {}
        # Fold artifacts created but not yet ACTIVATED on this owner
        # (version, created_at): a repair keyframe minted meanwhile would
        # carry the pre-fold bytes above the fold's version and roll the
        # key back on every receiver. Cleared lazily once the live base
        # reaches the version (or after FOLD_FENCE_MAX_S).
        self._pending_fold_versions: dict[ExpertStateKey, tuple[int, float]] = {}
        # Lineage epoch per owned key (2026-09-09): bumped by a lineage
        # reset (encode_keyframe(lineage_reset=True)); stamped on every
        # artifact; receivers adopt a strictly higher epoch unconditionally.
        # Durable (state_dict) so a resume never re-issues an old epoch.
        self._lineage_epochs: dict[ExpertStateKey, int] = {}
        # Receiver hook (set by the controller): an accepted re-root
        # identity for a key lets the prepare/commit same-version fences
        # admit exactly that artifact (operator resync / higher writer term).
        self.reroot_check = None
        # Owner-side repair scheduling hook (set by the controller to
        # schedule_repair_keyframe): the admission loop and the watermark
        # refusal request a fenced, bumped repair keyframe through it.
        self.repair_request_sink = None
        self._snapshot_lock = threading.RLock()
        # Callbacks fired after load_state_dict fences off a cross-generation
        # (or declared cross-run) checkpoint. The controller registers here so
        # its capture bookkeeping (_pending_keys/_captured/_prepared_uploads)
        # drops coherently with the snapshot store those entries reference.
        # Fence-orphaned entries otherwise survive as zombies: their prepare
        # jobs fail forever, the refresh valve exempts them as "live", and the
        # pending cap wedges capture fleet-wide (c32allon 2026-08-08).
        self._fence_listeners: list = []
        # Owner-side self-delivery hook for repair keyframes (51f2 fork fix,
        # 2026-09-03). encode_keyframe mints a NEW version and advances this
        # owner's authoritative version synchronously; the owner's own
        # receiver must see that artifact exactly like a fold's (the
        # controller stages every committed fold into its own receiver), or
        # its staged tail falls behind the coordinator and the owner refuses
        # its own next patch. The controller sets this to
        # state_receiver.stage; harnesses without a receiver leave it None.
        self.owner_keyframe_sink = None
        # Every committed install must drop this bridge's version-keyed
        # checksum cache rows for that key: a same-version repair keyframe
        # changes CONTENT without advancing (key, base, scale), so a cached
        # checksum survives the install, evidence then ships the stale value,
        # admission rejects it, and the periodic cache verification raises.
        # r37 A5 (Review round 5): the artifact ledger and the seed bookkeeping are
        # read-modify-written from PREPARE WORKER threads as well as the training
        # thread. Two prepares of different artifacts at one (key, base, scale) could
        # both see an empty slot and the later one would overwrite the first claim
        # instead of poisoning it -- which is exactly the mis-seed the poison rule
        # exists to prevent. One lock covers every mutation of the ledger, the seed
        # marks and the pending side table.
        self._checksum_seed_lock = threading.RLock()
        coordinator.add_install_listener(self._invalidate_state_checksum_cache)
        # F5 (start035): every factor-wire-reference invalidation the
        # coordinator performs (orphan freeze, quarantine, head resets)
        # retires this bridge's in-flight snapshots of those keys first.
        _add_ref_listener = getattr(
            coordinator, "add_wire_reference_invalidation_listener", None
        )
        if _add_ref_listener is not None:
            _add_ref_listener(self._retire_snapshots_for_reference)

    def _invalidate_state_checksum_cache(
        self,
        runtime_index: int,
        expert_id: int,
        old_base: int,
        old_scale: int,
        new_base: int,
        new_scale: int,
    ) -> None:
        cache = getattr(self, "_checksum_cache", None)
        runtime = self.coordinator.runtimes[runtime_index]
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        with _seed_lock(self):
            issued = getattr(self, "_artifact_state_checksums", None)
            if issued:
                _ring = issued.get(key)
                # Poisoned, not dropped, for the same reason the purge poisons: a
                # forgotten claim can be re-recorded by a different artifact (round 4).
                if _ring is not None and (int(old_base), int(old_scale)) in _ring:
                    _ring[(int(old_base), int(old_scale))] = None
            pending = getattr(self, "_checksum_seed_pending", None)
            if pending:
                pending.pop((key, int(old_base), int(old_scale)), None)
                pending.pop((key, int(new_base), int(new_scale)), None)
            seeded = getattr(self, "_checksum_seeded", None)
            if seeded:
                seeded.discard((key, int(old_base), int(old_scale)))
                seeded.discard((key, int(new_base), int(new_scale)))
        if cache:
            cache.pop((key, old_base, old_scale), None)
            cache.pop((key, new_base, new_scale), None)
        self._seed_installed_state_checksum(
            runtime_index, expert_id, key, int(new_base), int(new_scale)
        )

    def _carry_checksum_provenance(self, key, source: tuple, target: tuple) -> None:
        """A cache row copied from another keeps that row's SEED provenance.

        r37 A5 (Review round 3, P2). The repair-keyframe mint and
        `install_promotion_targets` copy `current.checksum` onto a new
        `(key, base, scale)` because the content is byte-identical. If the source row
        was a post-probation seed -- served without a recompute -- the copy was an
        unmarked seed: a purge would miss it, and its audit-tick mismatch would take the
        FATAL branch instead of healing."""
        with _seed_lock(self):
            seeded = getattr(self, "_checksum_seeded", None)
            if not seeded:
                return
            if (key, int(source[0]), int(source[1])) in seeded:
                seeded.add((key, int(target[0]), int(target[1])))

    def _seed_installed_state_checksum(
        self,
        runtime_index: int,
        expert_id: int,
        key: "ExpertStateKey",
        new_base: int,
        new_scale: int,
    ) -> None:
        """r37 A5: hand the version-keyed checksum cache the value the install just wrote.

        The install committed the codes/alphas/carry of an artifact THIS bridge issued, and
        that artifact's manifest checksum is `federated_expert_state_checksum` over exactly
        that content. So the state now at `(key, new_base, new_scale)` hashes to it, and
        the next `read_authoritative_state` -- the fold's own read, one poll later -- can be
        served without the gather-and-hash round trip.

        The assumption being traded on is narrower than the cache's existing one: not just
        "content changes advance a version" (which the read path already relies on) but
        "the bank round-trips the installed content". That is why a seeded row is
        PROVISIONAL: the first read of a seeded row for a key recomputes and compares, and
        a mismatch disables seeding for the process instead of raising (see
        `read_authoritative_state`). A key that has passed that check keeps serving seeds.

        Nothing is seeded when this composer is not the item's owner -- another writer's
        artifact could have landed at the same triple."""
        if os.environ.get("MESH_FEDERATED_RELORA_AUTH_READ_SEED", "1") == "0":
            return
        if getattr(self, "_checksum_seed_disabled", False):
            return
        with _seed_lock(self):
            self._seed_installed_state_checksum_locked(
                runtime_index, expert_id, key, int(new_base), int(new_scale)
            )

    def _seed_installed_state_checksum_locked(
        self,
        runtime_index: int,
        expert_id: int,
        key: "ExpertStateKey",
        new_base: int,
        new_scale: int,
    ) -> None:
        """`_seed_installed_state_checksum`'s body, under `_checksum_seed_lock`: the
        ledger lookup, the probation counter and the cache/side-table write are ONE
        transaction against the ledger writers (Review round 5, P1)."""
        issued = getattr(self, "_artifact_state_checksums", None)
        if not issued:
            return
        record = issued.get(key, {}).get((int(new_base), int(new_scale)), _UNSET)
        if record is _UNSET or record is None or not record[1]:
            # no record, a poisoned triple, or one no decode ever confirmed
            return
        checksum = record[0]
        try:
            if self.coordinator._owner(_FoldItem(runtime_index, expert_id)) != self.composer_id:
                return
        except Exception:  # noqa: BLE001 - no owner view: do not seed
            return
        cache_key = (key, int(new_base), int(new_scale))
        # Probation is per key, and it RE-ARMS: every Nth seed for a key is provisional
        # again, so a trusted seed that goes wrong for an unforeseen reason is bounded by
        # N folds of that key instead of by the process-global audit counter. N = 64
        # costs 1/64 of the legacy checksum.
        _counts = getattr(self, "_checksum_seed_counts", None)
        if _counts is None:
            _counts = self._checksum_seed_counts = {}
        _seen = _counts.get(key, 0) + 1
        _counts[key] = _seen
        _reverify = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_AUTH_READ_SEED_REVERIFY", "64"
                )
            ),
        )
        _trusted = (
            key in (getattr(self, "_checksum_seed_proven", None) or ())
            and _seen % _reverify != 0
        )
        if _trusted:
            # This key has already had a seed verified against its bank. Later seeds for
            # it go straight into the shared cache, where the capture path's
            # `read_authoritative_meta` fast path and the promotion trigger's direct
            # lookup will also serve them -- and are marked so that an audit-tick
            # mismatch heals instead of raising.
            cache = getattr(self, "_checksum_cache", None)
            if cache is None:
                cache = self._checksum_cache = {}
            cache[cache_key] = str(checksum)
            if len(cache) > 65536:
                cache.clear()
                cache[cache_key] = str(checksum)
            seeded = getattr(self, "_checksum_seeded", None)
            if seeded is None:
                seeded = self._checksum_seeded = set()
            seeded.add(cache_key)
        else:
            # PROBATION. An unverified seed never enters `_checksum_cache`: that dict is
            # read directly by `read_authoritative_meta`'s fast path (the capture builds
            # every evidence row's base checksum from it) and by the promotion trigger's
            # canonical-tuple lookup, neither of which can verify anything. It waits in a
            # side table that ONLY `read_authoritative_state` consults, and that reader
            # recomputes and compares before the value is ever served.
            pending = getattr(self, "_checksum_seed_pending", None)
            if pending is None:
                pending = self._checksum_seed_pending = {}
            if len(pending) > 8192:
                pending.clear()
            pending[cache_key] = str(checksum)
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _stats["authoritative_read_seeds"] = (
            _stats.get("authoritative_read_seeds", 0.0) + 1.0
        )

    def add_fence_listener(self, listener) -> None:
        """Register a callback invoked after a checkpoint fence discard."""

        self._fence_listeners.append(listener)

    def _notify_fence_listeners(self) -> None:
        for listener in tuple(self._fence_listeners):
            listener()

    def _record_owner_intake(self, key, sequences):
        # Called only after the numerical fold has consumed these original
        # contribution sequences, in both inline and pipeline completion paths.
        rows = self._owner_intake.setdefault(key, {})
        for composer, seq in enumerate(sequences.tolist()):
            if seq >= 0:
                rows[composer] = int(seq)

    def owner_bookkeeping(self, *, geometry, block, stream_ids=None):
        """Snapshot actual consumed and fold-intake ledgers at a safe point.

        stream_ids is the supervisor's authenticated stream naming table. A
        nonempty ledger without that table refuses; no identity is fabricated.
        Missing old-checkpoint intake cannot be repaired from a caller vector.
        """
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus as D
        from mesh.runtime.backbone.dyn_handlers.publication import vector
        slots = {(l, e) for b, l, e in geometry.slots if b == block}
        def encoded(rows):
            values = []
            for key, by_composer in rows.items():
                if (key.layer_index, key.expert_id) not in slots:
                    continue
                for composer, seq in by_composer.items():
                    if seq < 0:
                        continue
                    name = (stream_ids or {}).get((key.layer_index, key.expert_id, composer))
                    if name is None:
                        raise DynError(D.REFUSED_BINDING, 'authenticated stream name missing')
                    values.append(dict(stream_id=name, seq=seq))
            values.sort(key=lambda r: r['stream_id'])
            vector(values)
            return cbor.encode(values)
        with self._snapshot_lock:
            consumed = {k: dict(enumerate(t.detach().cpu().tolist()))
                        for k, t in self._consumed_evidence_sequences.items()}
            return dict(consumed_sequences=encoded(consumed),
                        evidence_watermarks=encoded(self._owner_intake))

    def decode_owner_keyframe(self, item, *, runtime_index, expert_id):
        """Use the actual FRS2/FRS3 decoder with resident original layout.

        Empty carry and factored carry use the runtime's actual packed width;
        row scales retain FP16 bits, scale version, and their original axes.
        This preflight performs no model mutation.
        """
        runtime = self.coordinator.runtimes[runtime_index]
        if (item['layer'], item['expert']) != (runtime.layer_ordinal, expert_id):
            raise ValueError('owner keyframe targets another expert')
        shapes = [[name, list(getattr(runtime.state, 't_dn' if name == 'down' else 't_'+name).shape[1:])]
                  for name in runtime.projection_names]
        if item['shapes'] != shapes:
            raise ValueError('owner keyframe original projection axes/shape differ')
        decoded = decode_federated_expert_state(item['payload'], torch.empty(0, dtype=torch.int8),
            expected_kind='keyframe', expected_base_version=-1,
            expected_new_version=item['new_version'], expected_state_checksum=item['checksum'],
            expected_alpha_count=runtime.alpha_count, expected_scale_rows=runtime.scale_rows,
            expected_carry_count=runtime.packed_carry_width(), device=runtime.state.device)
        if decoded.scale_version != item['scale_version']:
            raise ValueError('owner keyframe scale version differs')
        return decoded

    def _restore_durable_ledgers(self, payload) -> tuple[int, int, int]:
        """Restore the durable protocol trio from a checkpoint payload.

        Consumption ledger, stale-anchor marks, and base lineage are durable
        truth from the same quiesced fleet barrier as the coordinator's
        `owner_factor_anchors` and the runtimes' sender references. EVERY
        fence (epoch and run alike) must restore them together with those
        surviving halves -- clearing any one of them while the others
        restore re-creates the P0 #1 replay through that fence's door (Review
        review 4: the run-fence variant replays node-folded mass on stage
        transitions). Caller holds `_snapshot_lock`.

        FAIL CLOSED on pre-ledger checkpoints (Review review 5, D1). A
        payload written before the ledger fields existed restores the
        coordinator anchors and runtime references but would leave these
        maps EMPTY -- the anchors then have no staleness marks and the first
        plain absolute from a node-consumed member replays folded mass.
        Every current state_dict() writes all three keys unconditionally
        (empty lists included), so key ABSENCE is a reliable schema
        discriminator. Such checkpoints cannot be made safe by any bridge-
        side default; the operator must cold-start the generation.
        """
        for _required in (
            "consumed_evidence_sequences",
            "stale_anchor_slots",
            "base_lineage",
            # Reset-generation ledger joins the durable set (Review ae65
            # r11 #2): restoring anchors without it lets a post-fence
            # duplicate marker re-zero a healed slot. Same remedy as the
            # trio -- cold-start the generation for pre-field checkpoints.
            "reset_zeroed_generations",
        ):
            if _required not in payload:
                raise RuntimeError(
                    "async bridge checkpoint predates the durable protocol "
                    f"ledgers (missing {_required!r}). Resuming it would "
                    "restore owner anchors without their staleness marks "
                    "and replay node-folded mass (review-5 D1). Cold-start "
                    "the generation instead (purge checkpoints; the fleet "
                    "re-bootstraps from the authoritative masters)."
                )
        self._consumed_evidence_sequences.clear()
        for layer_index, expert_id, values in payload.get(
            "consumed_evidence_sequences", ()
        ):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations and len(values) == self.world_size:
                self._consumed_evidence_sequences[_k] = torch.tensor(
                    [int(v) for v in values], dtype=torch.int64
                )
        # Old checkpoints retain numerical state, but cannot assert an owner
        # capture cut without the separately persisted intake ledger.
        self._owner_intake = {ExpertStateKey(int(l), int(e)): {int(c): int(v) for c, v in rows}
                              for l, e, rows in payload.get('owner_intake', ())}
        self._stale_anchor_slots.clear()
        for layer_index, expert_id, slots in payload.get(
            "stale_anchor_slots", ()
        ):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._stale_anchor_slots[_k] = set(int(c) for c in slots)
        self._box_covered_steps.clear()
        for layer_index, expert_id, pairs in payload.get("box_covered_steps", ()):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._box_covered_steps[_k] = {int(c): int(s) for c, s in pairs}
        # Reset-generation ledger rides the SAME fences (Review ae65 r10 #2):
        # forgetting it across an epoch/run fence lets a duplicate marker
        # re-zero a healed slot post-resume. Key presence is enforced by the
        # required-ledger check above (r11 #2: fail-closed pairing).
        self._reset_zeroed_generations = {
            (ExpertStateKey(int(li), int(ei)), int(comp)): int(gen)
            for li, ei, comp, gen in payload.get(
                "reset_zeroed_generations", ()
            )
            if ExpertStateKey(int(li), int(ei)) in self._locations
        }
        state = policy_state(self.coordinator)
        if payload.get("fold_cadence") is not None and state is not None:
            state.restore(payload["fold_cadence"])
        self._lineage_token_weights = {}
        self._lineage_clock_stamps = {ExpertStateKey(int(li), int(ei)): int(t)
                                      for li, ei, t in payload.get("lineage_clock_stamps", ())}
        for li, ei, v, w in payload.get("lineage_token_weights", ()):
            self._lineage_token_weights.setdefault(ExpertStateKey(int(li), int(ei)), {})[int(v)] = int(w)
        self._base_lineage.clear()
        for layer_index, expert_id, ring in payload.get("base_lineage", ()):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k not in self._locations:
                continue
            self._base_lineage[_k] = [
                (int(version), str(checksum)) for version, checksum in ring
            ]
        # Restart watermarks are durable truth like the rest (Review restart
        # review, Q5). Absent key = pre-restart-feature checkpoint: empty is
        # safe for INSTALLS -- the worst case is one redundant restart
        # re-execution at the next flagged install. It is NOT safe as an
        # exact no-op watermark (round-6 H3): the ledger's provenance is
        # unknown, so no-op artifacts fall back to the cadence floor until
        # a boundary executes under this process.
        self._restart_ledger_legacy = "restart_applied_versions" not in payload
        self._restart_applied_versions.clear()
        for layer_index, expert_id, version in payload.get(
            "restart_applied_versions", ()
        ):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._restart_applied_versions[_k] = int(version)
        # Lineage floor rides with the ring it describes. Absent key =
        # pre-feature checkpoint: empty is safe (the controller falls back
        # to the hold/strike closure until the next restart).
        self._lineage_floor = {}
        for layer_index, expert_id, version in payload.get(
            "lineage_floor", ()
        ):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._lineage_floor[_k] = int(version)
        self._restart_rewarm_windows = {
            ExpertStateKey(int(layer), int(expert)): (int(boundary), int(length))
            for layer, expert, boundary, length in payload.get("restart_rewarm_windows", ())
            if ExpertStateKey(int(layer), int(expert)) in self._locations
        }
        self._restart_head_rewarm_windows = {
            ExpertStateKey(int(layer), int(expert)): (int(boundary), int(length))
            for layer, expert, boundary, length in payload.get("restart_head_rewarm_windows", ())
            if ExpertStateKey(int(layer), int(expert)) in self._locations
        }
        self._restart_epoch_pins = {}
        for row in payload.get("restart_epoch_pins", ()):
            layer_index, expert_id, boundary, epoch = row[:4]
            install_version = int(row[4]) if len(row) > 4 else -1
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                if install_version < 0:
                    # Legacy four-field pin (round-6 M6): normalize ONCE to
                    # a concrete cleanup version -- the restored live base,
                    # never below the boundary -- so later retries do not
                    # drift with the live base and the next save migrates.
                    try:
                        _ri, _eid, _rt = self._runtime_for(_k)
                        install_version = max(
                            int(boundary), int(_rt.base_versions[_eid])
                        )
                    except Exception:  # noqa: BLE001
                        install_version = int(boundary)
                self._restart_epoch_pins[_k] = (
                    int(boundary), int(epoch), int(install_version)
                )
                # A pin AHEAD of a backward-restored base on an OWNED key
                # can never be retried locally (round-7 L9): repair minting,
                # folds and capture are all gated on it. Fail loudly here
                # (torn/rolled-back checkpoint) instead of freezing the key
                # silently; learners get the base from the owner's next
                # artifact and keep theirs.
                try:
                    from mesh.model.federated_relora import _FoldItem as _RFI

                    _ri, _eid, _rt = self._runtime_for(_k)
                    _owner = int(self.coordinator._owner(_RFI(int(_ri), int(_eid))))
                    _live = int(_rt.base_versions[_eid])
                except Exception:  # noqa: BLE001 - ownership unknown: keep
                    _owner, _live = -1, int(install_version)
                if _owner == int(self.composer_id) and _live < int(install_version):
                    raise RuntimeError(
                        "restart pin for owned key "
                        f"{_k.wire_key} targets install v{int(install_version)} "
                        f"but the restored base is v{_live}: torn or "
                        "rolled-back checkpoint; the key could never be "
                        "retried locally. Restore a matching checkpoint or "
                        "cold-start the generation."
                    )
                # A pinned boundary is a restart mid-retry: re-arm the
                # capture quarantine the checkpoint could not carry (round-4
                # H2) so the partially restarted head never ships before
                # the retry artifact completes it.
                try:
                    _ri, _eid, _rt = self._runtime_for(_k)
                    _inc = getattr(_rt, "reset_incomplete", None)
                    if _inc is None:
                        _inc = set()
                        _rt.reset_incomplete = _inc
                    _inc.add(int(_eid))
                except Exception:  # noqa: BLE001 - best effort on load
                    pass
        # Issued-version watermark: restored as max(saved, live) so a
        # pre-feature checkpoint degrades to the live version. Absent key =
        # pre-feature checkpoint (empty is the live floor).
        self._issued_versions.clear()
        self._issued_scales.clear()
        for layer_index, expert_id, version in payload.get(
            "issued_versions", ()
        ):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._note_issued(_k, int(version))
        for layer_index, expert_id, scale in payload.get("issued_scales", ()):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations:
                self._note_issued(_k, -1, int(scale))
        for layer_index, expert_id, epoch in payload.get("lineage_epochs", ()):
            _k = ExpertStateKey(int(layer_index), int(expert_id))
            if _k in self._locations and int(epoch) > self._lineage_epochs.get(_k, 0):
                self._lineage_epochs[_k] = int(epoch)
        # Restored lineage rings must be unambiguous: one checksum per
        # version (a pre-fix checkpoint could carry duplicates). Keep the
        # OLDEST entry per version, drop the rest, count the conflicts.
        _dupes = 0.0
        for _k, ring in list(self._base_lineage.items()):
            seen: dict[int, str] = {}
            kept: list[tuple[int, str]] = []
            for version, checksum in ring:
                if int(version) in seen:
                    if seen[int(version)] != str(checksum):
                        _dupes += 1.0
                    continue
                seen[int(version)] = str(checksum)
                kept.append((int(version), str(checksum)))
            self._base_lineage[_k] = kept
        if _dupes:
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            _stats["lineage_version_conflicts_restored"] = _dupes
            print(
                "[federated-relora] restored lineage rings carried "
                f"{int(_dupes)} same-version conflicting entries; kept the "
                "oldest per version",
                flush=True,
            )
        return (
            len(self._consumed_evidence_sequences),
            len(self._stale_anchor_slots),
            len(self._base_lineage),
        )

    def _runtime_for(
        self,
        key: ExpertStateKey,
    ) -> tuple[int, int, FederatedReLoRALayerRuntime]:
        try:
            runtime_index, expert_id = self._locations[key]
        except KeyError as exc:
            raise ValueError(f"unknown asynchronous expert key {key.wire_key}") from exc
        return (
            runtime_index,
            expert_id,
            self.coordinator.runtimes[runtime_index],
        )

    def head_is_keyframe(self, key: ExpertStateKey) -> bool:
        """True while the key's live base version is one THIS owner minted as a
        repair/reset keyframe and no fold has advanced it since (start023 row
        76). A further repair mint would only inflate the version; consumers
        that lag need delivery of the existing head, not a new number."""
        versions = getattr(self, "_keyframe_versions", None)
        if not versions or key not in versions:
            return False
        try:
            _ri, expert_id, runtime = self._runtime_for(key)
        except Exception:  # noqa: BLE001
            return False
        return int(runtime.base_versions[expert_id]) == int(versions[key])

    def _note_issued(
        self, key: ExpertStateKey, version: int, scale: int | None = None
    ) -> None:
        """Record that this owner issued ``version`` (and ``scale``) for ``key``."""
        previous = self._issued_versions.get(key, -1)
        if int(version) > previous:
            self._issued_versions[key] = int(version)
        if scale is not None and int(scale) > self._issued_scales.get(key, -1):
            self._issued_scales[key] = int(scale)

    def issued_floor(self, key: ExpertStateKey) -> int:
        """Highest base_version ever issued for ``key`` (live or pending)."""
        _ri, _eid, runtime = self._runtime_for(key)
        return max(
            int(self._issued_versions.get(key, -1)),
            int(runtime.base_versions[_eid]),
        )

    def issued_scale_floor(self, key: ExpertStateKey) -> int:
        """Highest scale_version ever issued for ``key`` (live or pending)."""
        _ri, _eid, runtime = self._runtime_for(key)
        return max(
            int(self._issued_scales.get(key, -1)),
            int(runtime.scale_versions[_eid]),
        )

    # ---- version issuance protocol (start022 fork postmortem) ----------

    FOLD_FENCE_MAX_S = 600.0

    def fold_in_progress(self, key: ExpertStateKey) -> bool:
        """True while a fold for ``key`` is between its reservation and its
        artifact creation, or while its created artifact has not activated
        on this owner (live base below the fold's version). A fence older
        than FOLD_FENCE_MAX_S is a leak (an exception between reservation
        and return, an own-install that never landed) and is cleared,
        counted, so repairs can never be starved forever."""
        with self._issue_lock:
            now = time.monotonic()
            since = self._folds_in_progress.get(key)
            if since is not None:
                if now - float(since) > self.FOLD_FENCE_MAX_S:
                    self._folds_in_progress.pop(key, None)
                    self._reserved_versions.pop(key, None)
                    self._count_stat("fold_fence_stale_cleared")
                else:
                    return True
            pending = self._pending_fold_versions.get(key)
            if pending is None:
                return False
            version, created_at = pending
            try:
                _ri, _eid, runtime = self._runtime_for(key)
                live = int(runtime.base_versions[_eid])
            except Exception:  # noqa: BLE001 - unknown key: nothing pending
                self._pending_fold_versions.pop(key, None)
                return False
            if live >= int(version):
                self._pending_fold_versions.pop(key, None)
                return False
            if now - float(created_at) > self.FOLD_FENCE_MAX_S:
                self._pending_fold_versions.pop(key, None)
                self._count_stat("fold_pending_stale_cleared")
                return False
            return True

    def _count_stat(self, name: str, value: float = 1.0) -> None:
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _stats[name] = _stats.get(name, 0.0) + float(value)

    def reserve_fold_version(self, key: ExpertStateKey, version: int) -> bool:
        """Reserve ``version`` for a fold about to mutate masters and fence
        the key. False = the number is already issued (a repair or census
        keyframe re-labelled the base meanwhile): the caller refuses the
        fold BEFORE any mutation and requests the fenced repair."""
        with self._issue_lock:
            if self.fold_in_progress(key):
                # A previous fold for this key never cleared its fence (an
                # exception past the reservation). Folds for one key are
                # sequential on the training thread, so recover here.
                self._folds_in_progress.pop(key, None)
                self._reserved_versions.pop(key, None)
                _stats = getattr(self, "_prepare_stats", None)
                if _stats is None:
                    _stats = self._prepare_stats = {}
                _stats["fold_fence_recovered"] = (
                    _stats.get("fold_fence_recovered", 0.0) + 1.0
                )
            if int(version) <= self.issued_floor(key):
                return False
            self._reserved_versions[key] = int(version)
            self._folds_in_progress[key] = time.monotonic()
            return True

    def fold_aborted(self, key: ExpertStateKey) -> None:
        """The fold refused after reserving: nothing was published and no
        other mint path could observe the reservation (they refuse while
        the fence is up), so the number is free again."""
        try:   # r36: an aborted (or lineage-discarded) fold leaves no telemetry state behind
            if hasattr(self, "_pending_fold_agreement"):
                self._pending_fold_agreement.pop(key, None)
            _inv = getattr(self.coordinator, "invalidate_owner_movement", None)
            if _inv is not None:
                _ri, _eid, _rt = self._runtime_for(key)
                _inv((int(_ri), int(_eid)))
        except Exception:  # noqa: BLE001
            pass
        with self._issue_lock:
            self._folds_in_progress.pop(key, None)
            self._reserved_versions.pop(key, None)

    def fold_finished(self, key: ExpertStateKey) -> None:
        """Optional controller hook after the self-stage of a fold artifact
        (the pending-activation fence, checked against the live base, keeps
        covering the key until the owner's own install lands)."""
        with self._issue_lock:
            self._folds_in_progress.pop(key, None)

    def _reserve_issue(
        self, key: ExpertStateKey, version: int, scale: int | None = None
    ) -> None:
        """create_artifact's issuance: the number must be above everything
        issued unless it is THIS fold's own reservation."""
        with self._issue_lock:
            reserved = self._reserved_versions.get(key)
            if int(version) <= self.issued_floor(key) and reserved != int(version):
                _stats = getattr(self, "_prepare_stats", None)
                if _stats is None:
                    _stats = self._prepare_stats = {}
                _stats["issued_version_collisions"] = (
                    _stats.get("issued_version_collisions", 0.0) + 1.0
                )
                raise IssuedVersionCollision(
                    f"{key.wire_key}: v{int(version)} is not above the issued "
                    f"floor v{self.issued_floor(key)} (reserved {reserved})"
                )
            if reserved == int(version):
                self._reserved_versions.pop(key, None)
                # Created: the reservation fence ends, the pending-activation
                # fence begins (repairs wait until this version is live).
                self._folds_in_progress.pop(key, None)
                self._pending_fold_versions[key] = (int(version), time.monotonic())
            self._note_issued(key, int(version), scale)

    def _create_fold_artifact(self, previous, **kw) -> ExpertStateArtifact:
        """create_artifact for a fold that reserved its version."""
        return self.create_artifact(previous, **kw)

    def _mint_floor(self, key: ExpertStateKey) -> int:
        """Highest number any path may already hold for ``key``: issued,
        live, or reserved by a fold in progress."""
        with self._issue_lock:
            return max(
                int(self.issued_floor(key)),
                int(self._reserved_versions.get(key, -1)),
            )

    def _request_repair(self, key: ExpertStateKey, reason: str) -> bool:
        """Ask the controller for a fenced, bumped repair keyframe (owner side)."""
        sink = getattr(self, "repair_request_sink", None)
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _stats[f"repair_requested_{reason}"] = (
            _stats.get(f"repair_requested_{reason}", 0.0) + 1.0
        )
        if sink is None:
            return False
        try:
            return bool(sink(key))
        except Exception as error:  # noqa: BLE001 - never sink a fold on it
            _stats["repair_request_errors"] = (
                _stats.get("repair_request_errors", 0.0) + 1.0
            )
            print(
                "[federated-relora] repair request for "
                f"{key.wire_key} ({reason}) failed: {error!r}",
                flush=True,
            )
            return False

    def _assert_commit_fresh(self, prepared) -> None:
        """Commit-time CAS (Review 51f2 r3 #4): the prepared install must
        still apply to the CURRENT authoritative state.

        Prepare validated against the state it observed; two artifacts
        prepared against the same base can both pass and land in order.
        Versions are host-side ints (free); the checksum is consulted only
        when the versions tie (cache hit in the common case).
        """
        manifest = prepared.artifact.manifest
        floor = getattr(self, "_quarantine_floors", {}).get(manifest.key)
        if floor is not None and (int(manifest.new_version) <= floor[0]
                                  or int(manifest.writer_term) < floor[1]):
            # Receiver handles this commit refusal per key and requests repair.
            raise ValueError(f"quarantined stale install: {manifest.key.wire_key}")
        runtime_index, expert_id, runtime = self._runtime_for(manifest.key)
        current_base = int(runtime.base_versions[expert_id])
        if manifest.kind == "patch":
            if current_base != int(manifest.base_version):
                raise RuntimeError(
                    "expert-state patch base moved before commit for "
                    f"{manifest.key.wire_key}: prepared against "
                    f"v{int(manifest.base_version)}, live v{current_base}"
                )
            return
        if current_base > int(manifest.new_version):
            raise RuntimeError(
                "stale keyframe at commit for "
                f"{manifest.key.wire_key}: v{int(manifest.new_version)} "
                f"behind live v{current_base}"
            )
        if current_base == int(manifest.new_version):
            _base, _scale, checksum = self.read_authoritative_meta(
                runtime_index=runtime_index, expert_id=expert_id
            )
            if str(checksum) != str(manifest.new_checksum):
                _stats = getattr(self, "_prepare_stats", None)
                if _stats is None:
                    _stats = self._prepare_stats = {}
                if self._reroot_admitted(manifest):
                    _stats["reroot_admitted_at_commit"] = (
                        _stats.get("reroot_admitted_at_commit", 0.0) + 1.0
                    )
                    return
                _stats["same_version_keyframe_refused_at_commit"] = (
                    _stats.get("same_version_keyframe_refused_at_commit", 0.0)
                    + 1.0
                )
                raise RuntimeError(
                    "[federated-relora] REFUSED same-version keyframe with "
                    f"different content at COMMIT for {manifest.key.wire_key} "
                    f"v{int(manifest.new_version)} (held {str(checksum)[:12]} "
                    f"vs offered {str(manifest.new_checksum)[:12]})"
                )

    def _lineage_append(
        self, key: ExpertStateKey, version: int, checksum: str, *, reference_window_tokens: int = 0,
        reference_clock_tokens: int | None = None
    ) -> bool:
        """Append a superseded (version, checksum) to the re-anchor ring.

        One entry per version, ever (Review 51f2 r2 #3): a second checksum
        for a version already in the ring would make the lookup ambiguous
        (first match wins -> the wrong replica's evidence folds). With the
        issued-version watermark that cannot happen; if it does, REFUSE the
        append loudly rather than duplicate. An identical pair is a no-op.
        """
        ring = self._base_lineage.setdefault(key, [])
        for held_version, held_checksum in ring:
            if int(held_version) != int(version):
                continue
            if str(held_checksum) == str(checksum):
                return True
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            count = _stats.get("lineage_version_conflicts", 0.0) + 1.0
            _stats["lineage_version_conflicts"] = count
            if count <= 16.0 or count % 100.0 == 0.0:
                print(
                    "[federated-relora] REFUSED lineage append for "
                    f"{key.wire_key} v{int(version)}: ring holds "
                    f"{str(held_checksum)[:12]}, offered {str(checksum)[:12]} "
                    f"(total {int(count)})",
                    flush=True,
                )
            return False
        ring.append((int(version), str(checksum)))
        rt = self._runtime_for(key)[2]
        drain = fleet_clock(rt).restart_drains.get(key.expert_id)
        if drain is not None and drain["phase"] == "COLLECT":
            # Journal phase publications are not training windows. Retain
            # every exact base referenced by the retiring epoch until commit.
            if len(ring) > 4096:
                raise RuntimeError("restart drain exceeded bounded lineage")
            return True
        _ri, _eid, runtime = self._runtime_for(key)
        horizon = int(getattr(runtime.config, "reanchor_tokens", 0))
        if horizon and runtime.config.tokens_per_step_ref:
            from mesh.runtime.fold_cadence import stage_schedule
            window = reference_window_tokens or stage_schedule(runtime.config, getattr(runtime, "cadence_accum_now", 0))["window_tokens"]
            if runtime.config.fold_every_tokens and fleet_clock(runtime).observed:
                stamps = getattr(self, "_lineage_clock_stamps", None)
                if stamps is None:
                    stamps = self._lineage_clock_stamps = {}
                now = fleet_clock(runtime).tokens if reference_clock_tokens is None else reference_clock_tokens
                window = max(1, now - stamps.get(key, now))
                stamps[key] = now
            weights = getattr(self, "_lineage_token_weights", None)
            if weights is None:
                weights = self._lineage_token_weights = {}
            weights = weights.setdefault(key, {})
            retained = {v for v, _ in ring}
            for v in set(weights) - retained:
                weights.pop(v)
            weights[int(version)] = window
            # Missing historical weights on an older checkpoint are conservative:
            # one reference token, retained until known newer windows cover H.
            total = sum(weights.get(v, 1) for v, _ in ring)
            while len(ring) > 1 and total - weights.get(ring[0][0], 1) >= horizon:
                old, _ = ring.pop(0)
                total -= weights.pop(old, 1)
            if len(ring) > 4096:
                raise RuntimeError("fold lineage exceeds 4096 versions; refuse pruning live lineage")
        else:
            del ring[:-max(1, _reanchor_lag_limit(getattr(self, "_expert_policy", None)))]
        return True

    def reanchor_lag_limit(self, key: ExpertStateKey) -> int:
        """Historical ring controls admission during stage changes."""
        _ri, _eid, runtime = self._runtime_for(key)
        _pol_lag = _reanchor_lag_limit(getattr(self, "_expert_policy", None))
        record = fleet_clock(runtime).restart_drains.get(_eid)
        if record is not None and record["phase"] == "COLLECT":
            ring = self._base_lineage.get(key, ())
            if ring:
                return max(_pol_lag, int(runtime.base_versions[_eid]) - min(v for v, _ in ring))
        if not getattr(runtime.config, "reanchor_tokens", 0):
            return _pol_lag
        from mesh.runtime.fold_cadence import retention_bound
        current = int(runtime.base_versions[_eid])
        lag = retention_bound(runtime.config)
        state = policy_state(self.coordinator)
        if state is not None:
            from dataclasses import replace
            for policy in state.policies:
                config = replace(runtime.config, fold_every_tokens=policy.fold_every_tokens, fold_min_steps=policy.min_steps,
                                 fold_every=max(1, round(policy.fold_every_tokens / runtime.config.tokens_per_step_ref)))
                lag = max(lag, retention_bound(config))
        return max([lag] + [current - int(v) for v, _ in self._base_lineage.get(key, ())])

    def _lineage_lookup(
        self, key: ExpertStateKey, version: int
    ) -> str | None:
        """Checksum recorded for ``version`` in the ring, or None.

        Unambiguous by construction (_lineage_append); if a ring ever holds
        two checksums for one version, treat it as ABSENT (the row is
        excluded, never folded against a guessed base) and count it.
        """
        matches = {
            str(checksum)
            for held_version, checksum in self._base_lineage.get(key, ())
            if int(held_version) == int(version)
        }
        if len(matches) == 1:
            return next(iter(matches))
        if len(matches) > 1:
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            _stats["lineage_ambiguous_lookups"] = (
                _stats.get("lineage_ambiguous_lookups", 0.0) + 1.0
            )
        return None

    def _reroot_admitted(self, manifest) -> bool:
        """True when this receiver's stage() accepted exactly this artifact
        as a re-root (operator resync or a strictly higher writer term):
        the same-version fences at prepare/commit then admit it."""
        check = getattr(self, "reroot_check", None)
        if check is None:
            return False
        try:
            return bool(check(manifest.key, manifest.idempotency_key))
        except Exception:  # noqa: BLE001 - a hook error never widens admission
            return False

    def _refuse_same_version_keyframe_conflict(
        self, current: AuthoritativeExpertState, manifest
    ) -> None:
        """Fail closed on a keyframe that claims the HELD version with other bytes.

        Second fence behind AsyncExpertStateReceiver.stage (the wire entry
        point refuses this before prepare): an install path reached directly
        (harness, a future transport) must never let a same-version keyframe
        REPLACE the row. Replacing it is how the 51f2 fork spread -- every
        receiver of the frame took the new bytes, every receiver that missed
        it kept the old ones, both at one (base, scale). Identical bytes are
        an idempotent re-delivery and pass; the version-bump minting rule
        means only the defect class ever trips this.
        """
        if manifest.kind != "keyframe":
            return
        if int(manifest.new_version) != int(current.base_version):
            return
        if str(manifest.new_checksum) == str(current.checksum):
            return
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        if self._reroot_admitted(manifest):
            _stats["reroot_admitted_at_prepare"] = (
                _stats.get("reroot_admitted_at_prepare", 0.0) + 1.0
            )
            return
        count = _stats.get("same_version_keyframe_refused", 0.0) + 1.0
        _stats["same_version_keyframe_refused"] = count
        message = (
            "[federated-relora] REFUSED same-version keyframe with different "
            f"content for {manifest.key.wire_key} v{int(manifest.new_version)} "
            f"(held {str(current.checksum)[:12]} vs offered "
            f"{str(manifest.new_checksum)[:12]}; total {int(count)})"
        )
        if count <= 16.0 or count % 100.0 == 0.0:
            print(message, flush=True)
        raise RuntimeError(message)

    @torch.no_grad()
    def read_authoritative_meta(
        self,
        *,
        runtime_index: int,
        expert_id: int,
    ) -> tuple[int, int, str]:
        """(base_version, scale_version, checksum) WITHOUT materialising codes.

        Capture batching, step 1 (2026-08-23, Review MFU #1). The capture path
        reads only `base_version` and `checksum` from the authoritative state,
        but `read_authoritative_state` gathered the full codes tensor and
        `.clone()`d codes+alphas on EVERY call -- on a checksum-cache HIT that
        needed none of it. At 128 due keys/step that was ~226 MB of gather +
        ~226 MB of clone on the training thread per flowing step, inside
        `train_ms` (measured `relora_poll_ms` up to 1.7 s on ae55). Content
        changes only through `_install_codes`, which advances a version, so
        `(key, base_version, scale_version)` identifies the state exactly: on
        a cache hit we return the cached checksum and touch no tensors.
        The bounded verify-every-N audit is preserved on the slow path.
        """
        runtime = self.coordinator.runtimes[runtime_index]
        if not 0 <= expert_id < runtime.n_experts:
            raise ValueError("expert id is out of range")
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        base_version = int(runtime.base_versions[expert_id])
        scale_version = int(runtime.scale_versions[expert_id])
        import os as _os

        _cache = getattr(self, "_checksum_cache", None)
        if _cache is None:
            _cache = self._checksum_cache = {}
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        # r37 A5 (Review round 3, P2): the seed rollback must precede EVERY cache-serving
        # fast path, not only the full read's -- this one builds the base checksum of
        # every evidence row the capture ships.
        _retire_seeds_if_rolled_back(self)
        _cache_key = (key, base_version, scale_version)
        _verify_every = max(
            1, int(_os.environ.get("MESH_CHECKSUM_CACHE_VERIFY_EVERY", "64"))
        )
        # Peek, do not increment: the full reader increments the shared
        # counter itself. Counting here too made audit tick N arrive at the
        # verifier as N+1 and never verify (Review review 2026-08-23).
        _calls = _stats.get("checksum_cache_calls", 0.0) + 1.0
        checksum = _cache.get(_cache_key)
        if checksum is not None and _calls % _verify_every != 0.0:
            _stats["checksum_cache_calls"] = _calls
            _stats["checksum_cache_hits"] = (
                _stats.get("checksum_cache_hits", 0.0) + 1.0
            )
            _stats["checksum_meta_fastpath"] = (
                _stats.get("checksum_meta_fastpath", 0.0) + 1.0
            )
            return base_version, scale_version, checksum
        # Miss or audit tick: fall through to the full read (computes,
        # verifies and caches). Same behaviour as before on this path.
        full = self.read_authoritative_state(
            runtime_index=runtime_index, expert_id=expert_id
        )
        return int(full.base_version), int(full.scale_version), full.checksum

    @torch.no_grad()
    def read_authoritative_state(
        self,
        *,
        runtime_index: int,
        expert_id: int,
        force_checksum: bool = False,
    ) -> AuthoritativeExpertState:
        """The authoritative (version, content, checksum) triple for one expert.

        ``force_checksum`` is for readers whose PURPOSE is to verify what the bank
        holds -- the install read-back audit above all (r37 integration review, P1).
        The ordinary read may serve a cached checksum, and since r37 A5 that cached
        value can be a SEED taken from the manifest of the artifact the install wrote.
        An audit that compares a seeded checksum against that same manifest compares
        the manifest with itself: it passes with divergent bank bytes and counts a
        verification that never happened.

        Under ``force_checksum`` the checksum is ALWAYS hashed from the gathered bank
        (the install fence and the epoch re-read still bracket it, so a torn read is
        still retried), a provisional seed is never picked up -- so an audit can
        neither consume nor satisfy a key's probation -- and the freshly computed
        value replaces whatever the cache held, dropping that row's seed marks. A
        cached value that DISAGREES is still reported exactly as it is on the sampled
        audit tick: fatal for a read-derived row, self-healing for a seeded one.
        """
        runtime = self.coordinator.runtimes[runtime_index]
        if not 0 <= expert_id < runtime.n_experts:
            raise ValueError("expert id is out of range")
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        item = _FoldItem(runtime_index, expert_id)
        import os as _os

        _cache = getattr(self, "_checksum_cache", None)
        if _cache is None:
            _cache = self._checksum_cache = {}
        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _verify_every = max(
            1, int(_os.environ.get("MESH_CHECKSUM_CACHE_VERIFY_EVERY", "64"))
        )
        # r37 A5: turning the seed knob off mid-run must also RETIRE the seeds already
        # outstanding, or the rollback only stops new ones (Review round 2, P2).
        # `_cache` is the same dict object the purge pops from, so it stays valid.
        _retire_seeds_if_rolled_back(self)
        _epochs = getattr(runtime, "install_epochs", None)
        _fence = getattr(self.coordinator, "install_fence", None)
        _computed = None
        # start023 row 95 (2026-09-09): (version, content) is read as ONE
        # coherent pair. commit_code_install queues the bank writes on the
        # activation stream, publishes an install event, bumps the CPU
        # install epoch and only then the versions. This reader orders its
        # gather after that event (a no-op on the activation stream itself)
        # and re-reads the epoch after hashing: a change means an install
        # straddled the read -- the pair is torn, so it is neither cached
        # nor verified, and the read is taken again. Before this, a
        # transport prepare worker or the capture side stream could gather
        # the OLD bank under the NEW version and cache that checksum for the
        # version's whole life: every evidence row then shipped a base
        # checksum the owner rejected as wrong-base, patch prepares failed
        # their base check, and owners re-minted keyframes to "heal" it.
        for _attempt in range(4):
            _epoch0 = int(_epochs[expert_id]) if _epochs is not None else 0
            if _fence is not None:
                _fence()
            codes, alphas = self.coordinator._current_codes_and_alphas([item])
            carry = runtime.pack_carry_rows([expert_id])[0].detach().clone()
            base_version = int(runtime.base_versions[expert_id])
            scale_version = int(runtime.scale_versions[expert_id])
            # The checksum hashes the full codes tensor via a D2H copy --
            # from a worker thread that then waits on queued work. Measured
            # at ~170ms per artifact and immune to job coalescing, it was
            # the gate on the whole fold pipeline. Content changes only
            # through _install_codes, which advances both versions, so
            # (key, base_version, scale_version) identifies the state exactly.
            _cache_key = (key, base_version, scale_version)
            checksum = _cache.get(_cache_key)
            _calls = _stats.get("checksum_cache_calls", 0.0) + 1.0
            _stats["checksum_cache_calls"] = _calls
            if checksum is not None:
                _stats["checksum_cache_hits"] = (
                    _stats.get("checksum_cache_hits", 0.0) + 1.0
                )
            # r37 A5: a row the install listener SEEDED from the artifact it installed is
            # PROVISIONAL until this key has verified one. It lives in a side table, not
            # in `_checksum_cache`, so no other reader can serve it; this reader picks it
            # up only to recompute and compare it, which is the whole safety argument.
            _pending_seeds = getattr(self, "_checksum_seed_pending", None)
            _provisional = False
            if checksum is None and _pending_seeds and not force_checksum:
                _seed_value = _pending_seeds.get(_cache_key)
                if _seed_value is not None:
                    checksum = str(_seed_value)
                    _provisional = True
            _computed = None
            if (
                checksum is None
                or _provisional
                or force_checksum
                or _calls % _verify_every == 0.0
            ):
                _t_checksum = time.perf_counter()
                try:
                    _computed = federated_expert_state_checksum(
                        codes,
                        alphas,
                        carry,
                        scale_version=scale_version,
                        scale_rows=runtime.scale_rows,
                    )
                except Exception as _cs_err:
                    # ae65 postmortem: two nodes died here with "alphas must be
                    # positive" and no key context. Name the key, the values, and
                    # sweep the whole bank so one crash yields a corruption MAP
                    # (one expert = targeted bad write; a contiguous run = a
                    # neighboring-buffer stomp).
                    _bad_map: list[str] = []
                    try:
                        for _ri, _rt in enumerate(self.coordinator.runtimes):
                            for _proj in _rt.projection_names:
                                _a = getattr(
                                    _rt.state,
                                    "a_dn" if _proj == "down" else f"a_{_proj}",
                                )
                                _mask = (_a <= 0) | ~torch.isfinite(_a)
                                if bool(_mask.any()):
                                    _ids = _mask.nonzero().reshape(-1)
                                    _bad_map.append(
                                        f"runtime={_ri} proj={_proj} "
                                        f"local_ids={_ids.detach().cpu().tolist()[:64]} "
                                        f"values={_a.index_select(0, _ids).detach().cpu().tolist()[:64]}"
                                    )
                    except Exception:  # noqa: BLE001 - diagnostic must not mask
                        _bad_map.append("bank sweep itself failed")
                    raise RuntimeError(
                        f"authoritative state invalid for {key} "
                        f"base_version={base_version} scale_version={scale_version} "
                        f"alphas={alphas.detach().cpu().tolist()} "
                        f"bank_sweep=[{'; '.join(_bad_map) or 'no other corruption'}]"
                    ) from _cs_err
                finally:
                    _stats["authoritative_read_checksum_ms"] = (
                        _stats.get("authoritative_read_checksum_ms", 0.0)
                        + (time.perf_counter() - _t_checksum) * 1000.0
                    )
                _stats["authoritative_read_misses"] = (
                    _stats.get("authoritative_read_misses", 0.0) + 1.0
                )
                if force_checksum:
                    _stats["authoritative_read_forced"] = (
                        _stats.get("authoritative_read_forced", 0.0) + 1.0
                    )
            else:
                _stats["authoritative_read_hits"] = (
                    _stats.get("authoritative_read_hits", 0.0) + 1.0
                )
            _epoch1 = int(_epochs[expert_id]) if _epochs is not None else 0
            if _epoch1 != _epoch0:
                _stats["checksum_torn_reads"] = (
                    _stats.get("checksum_torn_reads", 0.0) + 1.0
                )
                continue
            if _computed is not None:
                if checksum is not None:
                    _stats["checksum_cache_verifications"] = (
                        _stats.get("checksum_cache_verifications", 0.0) + 1.0
                    )
                    if _computed != checksum and (
                        _provisional
                        or _cache_key in (getattr(self, "_checksum_seeded", None) or ())
                    ):
                        # r37 A5: a SEEDED row is an optimization with weaker provenance
                        # than a row this reader computed -- it asserts the bank
                        # round-trips the installed artifact byte for byte. Its failure
                        # mode must be self-healing, not a dead owner: drop the row, stop
                        # seeding for the life of the process (a violation here is
                        # structural, not per key), and serve the recomputed value.
                        self._checksum_seed_disabled = True
                        _purge_seeded_checksums(self)
                        _stats["authoritative_read_seed_rejected"] = (
                            _stats.get("authoritative_read_seed_rejected", 0.0) + 1.0
                        )
                        print(
                            "[federated-relora] authoritative checksum SEED rejected for "
                            f"{key} base_version={base_version} "
                            f"scale_version={scale_version}: seeded {checksum} but the "
                            f"bank hashes to {_computed}; seeding disabled for this "
                            "process (MESH_FEDERATED_RELORA_AUTH_READ_SEED)",
                            flush=True,
                        )
                    elif _computed != checksum:
                        # The version-advance invariant this cache rests on is
                        # false. Fail loudly: a wrong checksum silently breaks
                        # patch-chain version fencing.
                        raise RuntimeError(
                            "authoritative checksum cache mismatch for "
                            f"{key} base_version={base_version} "
                            f"scale_version={scale_version}: cached {checksum} "
                            f"but recomputed {_computed}. State changed without "
                            "advancing a version."
                        )
                    elif _provisional:
                        # The seed for this key checks out; future seeds for it are served
                        # without a recompute, subject to the ordinary periodic audit.
                        with _seed_lock(self):
                            _proven = getattr(self, "_checksum_seed_proven", None)
                            if _proven is None:
                                _proven = self._checksum_seed_proven = set()
                            _proven.add(key)
                        _stats["authoritative_read_seed_proven"] = (
                            _stats.get("authoritative_read_seed_proven", 0.0) + 1.0
                        )
                # Whatever it was, this row is now READ-DERIVED: drop both seed marks so
                # a later audit-tick mismatch on it is the fatal invariant violation it
                # has always been. Under the lock (Review round 6, P1): this runs on
                # prepare workers, and a promotion rollback rebuilding the same set
                # would otherwise take "Set changed size during iteration" -- midway
                # through a multi-key abort.
                with _seed_lock(self):
                    _seeded_rows = getattr(self, "_checksum_seeded", None)
                    if _seeded_rows:
                        _seeded_rows.discard(_cache_key)
                    if _pending_seeds:
                        _pending_seeds.pop(_cache_key, None)
                checksum = _computed
                _cache[_cache_key] = checksum
                if len(_cache) > 65536:
                    _cache.clear()
                    _cache[_cache_key] = checksum
            break
        else:
            # Four straddled reads in a row: installs are landing faster than
            # this reader hashes. Serve THIS read's content with its own
            # checksum, uncached, rather than spin; the next read retries.
            _stats["checksum_torn_reads_exhausted"] = (
                _stats.get("checksum_torn_reads_exhausted", 0.0) + 1.0
            )
            checksum = federated_expert_state_checksum(
                codes, alphas, carry, scale_version=scale_version, scale_rows=runtime.scale_rows
            )
        return AuthoritativeExpertState(
            key=key,
            runtime_index=runtime_index,
            expert_id=expert_id,
            codes=codes.detach().clone(),
            alphas=alphas.detach().clone(),
            carry=carry,
            base_version=base_version,
            scale_version=scale_version,
            checksum=checksum,
        )

    def read_authoritative_snapshot(
        self,
        *,
        runtime_index: int,
        expert_id: int,
    ):
        """Gather a coherent CPU snapshot of one expert under the install fence without hashing.

        Used by verify_initialization so callers can hash and verify across CPU workers
        once instead of hashing synchronously on the main thread and again on workers.
        """
        from types import SimpleNamespace

        runtime = self.coordinator.runtimes[runtime_index]
        if not 0 <= expert_id < runtime.n_experts:
            raise ValueError("expert id is out of range")
        item = _FoldItem(runtime_index, expert_id)
        _epochs = getattr(runtime, "install_epochs", None)
        _fence = getattr(self.coordinator, "install_fence", None)
        for _attempt in range(4):
            _epoch0 = int(_epochs[expert_id]) if _epochs is not None else 0
            if _fence is not None:
                _fence()
            codes, alphas = self.coordinator._current_codes_and_alphas([item])
            carry = runtime.pack_carry_rows([expert_id])[0]
            base_version = int(runtime.base_versions[expert_id])
            scale_version = int(runtime.scale_versions[expert_id])
            cpu_codes = codes.detach().to(device="cpu", copy=True)
            cpu_alphas = alphas.detach().to(device="cpu", copy=True)
            cpu_carry = carry.detach().to(device="cpu", copy=True) if carry is not None else None
            _epoch1 = int(_epochs[expert_id]) if _epochs is not None else 0
            if _epoch1 == _epoch0:
                return SimpleNamespace(
                    codes=cpu_codes,
                    alphas=cpu_alphas,
                    carry=cpu_carry,
                    base_version=base_version,
                    scale_version=scale_version,
                    install_epoch=_epoch0,
                )
        full = self.read_authoritative_state(
            runtime_index=runtime_index, expert_id=expert_id, force_checksum=True
        )
        return SimpleNamespace(
            codes=full.codes.detach().to(device="cpu", copy=True),
            alphas=full.alphas.detach().to(device="cpu", copy=True),
            carry=full.carry.detach().to(device="cpu", copy=True) if full.carry is not None else None,
            base_version=full.base_version,
            scale_version=full.scale_version,
            install_epoch=int(_epochs[expert_id]) if _epochs is not None else 0,
        )

    def record_verified_checksum(
        self,
        *,
        runtime_index: int,
        expert_id: int,
        base_version: int,
        scale_version: int,
        checksum: str,
        install_epoch: int,
    ) -> None:
        """Record an externally verified read-derived checksum if the install epoch is unchanged."""
        runtime = self.coordinator.runtimes[runtime_index]
        _epochs = getattr(runtime, "install_epochs", None)
        if _epochs is not None and int(_epochs[expert_id]) != install_epoch:
            return
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        _cache = getattr(self, "_checksum_cache", None)
        if _cache is None:
            _cache = self._checksum_cache = {}
        _cache_key = (key, base_version, scale_version)
        prev = _cache.get(_cache_key)
        if prev is not None and prev != checksum:
            if _cache_key not in (getattr(self, "_checksum_seeded", None) or ()):
                raise RuntimeError(
                    f"authoritative checksum cache mismatch for {key} "
                    f"base_version={base_version} scale_version={scale_version}: "
                    f"cached {prev} but verified {checksum}"
                )
        with _seed_lock(self):
            _seeded_rows = getattr(self, "_checksum_seeded", None)
            if _seeded_rows:
                _seeded_rows.discard(_cache_key)
            _pending_seeds = getattr(self, "_checksum_seed_pending", None)
            if _pending_seeds:
                _pending_seeds.pop(_cache_key, None)
        _cache[_cache_key] = checksum
        if len(_cache) > 65536:
            _cache.clear()
            _cache[_cache_key] = checksum

    @torch.no_grad()
    def capture_local_head(
        self,
        *,
        runtime_index: int,
        expert_id: int,
    ) -> LocalHeadSnapshot:
        runtime = self.coordinator.runtimes[runtime_index]
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        expected = self._locations.get(key)
        if expected != (runtime_index, expert_id):
            raise ValueError("expert is not registered with the async bridge")
        ids = torch.tensor(
            [expert_id],
            dtype=torch.long,
            device=runtime.total_assignment_counts.device,
        )
        # Version+checksum read as one coherent pair (cache-served after the
        # first computation per version), BEFORE the snapshot lock: the
        # checksum's D2H read must not serialize other capture threads.
        _auth_version, _auth_scale, _auth_checksum = self.read_authoritative_meta(
            runtime_index=runtime_index,
            expert_id=expert_id,
        )
        # ASYNC_EXPERT_LANE_V2 §2.2 (av3 OOM bisect, 2026-08-18): snapshots
        # default to HOST memory. Thousands of in-flight keys' small
        # odd-sized device clones shredded the CUDA allocator — both the
        # 4096- and 8192-cap generations died at the same step with tracked
        # peak 13GB under the OOM line (fragmentation, not residency). The
        # D2H cost is ~100KB per capture (~15MB/s at cadence); every
        # consumer is device-agnostic (encode branches on is_cuda, the wire
        # reference is CPU-native, anchor writes are cross-device copy_).
        # MESH_FEDERATED_RELORA_SNAPSHOT_DEVICE=cuda restores device-resident
        # snapshots for one generation of rollback.
        import os as _os_cap

        _snap_cpu = (
            _os_cap.environ.get(
                "MESH_FEDERATED_RELORA_SNAPSHOT_DEVICE", "cpu"
            ).strip().lower()
            != "cuda"
        )

        def _snap(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.detach()
            if _snap_cpu and tensor.is_cuda:
                return tensor.cpu()
            return tensor.clone()

        # Boundary-pinned counts when armed (overlap mode): the live tensors
        # already include the CURRENT step's routing while the factors do
        # not include its optimizer -- see snapshot_capture_counts.
        _counts_src, _total_src = runtime.capture_count_sources()
        _row_counts = _counts_src.index_select(0, ids)
        # Re-established owner damping (B5): the OWNER's own evidence row for
        # an expert it adopted carries a scaled assignment count during the
        # rewarm window (its weight in the fold ramps floor -> 1.0; no
        # consumer sees anything but a smaller count). Outside the window
        # the scale is exactly 1.0 and this branch is never taken.
        _scale_fn = getattr(getattr(self.coordinator, "optimizer", None), "owner_contribution_scale", None)
        _mine = expert_id in getattr(runtime, "owner_expert_ids", ()) or (
            self.coordinator._owner(_FoldItem(runtime_index, expert_id)) == self.composer_id
        )
        if _scale_fn is not None and _mine:
            _scale = float(_scale_fn(runtime, expert_id))
            if _scale < 1.0:
                _raw = int(_row_counts.reshape(-1)[0])
                if _raw > 0:
                    _row_counts = torch.full_like(
                        _row_counts, max(1, int(round(_raw * _scale)))
                    )
                _stats = getattr(self, "_wire_stats", None)
                if _stats is None:
                    _stats = self._wire_stats = {}
                _stats["contribution_ramp_scaled"] = (
                    _stats.get("contribution_ramp_scaled", 0.0) + 1.0
                )
        _box_fields = self._box_snapshot_fields(
            runtime, expert_id, mine=bool(_mine), scale_fn=_scale_fn
        )
        with self._snapshot_lock:
            sequence = self._next_sequences[key]
            self._next_sequences[key] = sequence + 1
            snapshot = LocalHeadSnapshot(
                fold_policy_version=policy_version(self.coordinator),
                **capture_clock_fields(runtime, expert_id),
                key=key,
                runtime_index=runtime_index,
                expert_id=expert_id,
                base_version=int(_auth_version),
                base_checksum=_auth_checksum,
                anchor_reset=expert_id
                in getattr(runtime, "pending_anchor_resync", ()),
                head_generation=int(
                    runtime.head_generation_view()[expert_id]
                ),
                sequence=sequence,
                factor_rows=_snap(runtime.pack_factor_rows([expert_id])),
                assignment_counts=_snap(_row_counts),
                total_assignment_counts=_snap(
                    _total_src.index_select(0, ids)
                ),
                **_box_fields,
            )
            self._snapshots[(key, sequence)] = snapshot
        return snapshot

    @torch.no_grad()
    def capture_local_heads(
        self,
        *,
        runtime_index: int,
        expert_ids: list[int],
    ) -> list[LocalHeadSnapshot]:
        """Batched `capture_local_head` for several experts of ONE runtime.

        WP7 (2026-09-14). Per key, `capture_local_head` costs one H2D (the
        id tensor), a per-parameter gather + cat and THREE blocking D2H
        copies (`MESH_FEDERATED_RELORA_SNAPSHOT_DEVICE=cpu`); under the async
        poll lane those copies wait behind the training step's kernels, so
        the capture phase measured 679 ms per poll on the P2 rescue (77 due
        keys x ~9 ms of round trips) -- lane-worker time, not training-thread
        time, but the whole lane poll idles for it. This path gathers every
        due expert of the runtime with ONE `pack_factor_rows(expert_ids)`,
        ONE `index_select` per count source and ONE D2H per tensor, then
        builds the per-key snapshots from contiguous row copies. Bytes are
        identical to the per-key path: `pack_factor_rows` gathers with
        `index_select` in the given order and row i of the batch IS
        `pack_factor_rows([expert_ids[i]])`; the per-key bookkeeping
        (authoritative meta, owner contribution ramp, sequence assignment
        under `_snapshot_lock`, `_snapshots` registration) is repeated
        verbatim per key, in order. Callers that need the snapshots on the
        side stream use this inside `_capture_stream_scope` exactly as they
        did the per-key call.
        """
        if not expert_ids:
            return []
        runtime = self.coordinator.runtimes[runtime_index]
        for expert_id in expert_ids:
            key = ExpertStateKey(runtime.layer_ordinal, expert_id)
            expected = self._locations.get(key)
            if expected != (runtime_index, expert_id):
                raise ValueError("expert is not registered with the async bridge")
        import os as _os_cap

        _snap_cpu = (
            _os_cap.environ.get(
                "MESH_FEDERATED_RELORA_SNAPSHOT_DEVICE", "cpu"
            ).strip().lower()
            != "cuda"
        )

        def _snap_batch(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.detach()
            if _snap_cpu and tensor.is_cuda:
                return tensor.cpu()
            return tensor.clone()

        # R37 A2: resolve the authoritative meta for EVERY key first. The
        # checksum cache falls through to the full `read_authoritative_state`
        # on its audit tick (every MESH_CHECKSUM_CACHE_VERIFY_EVERY=64th
        # call), which gathers the codes and checksums them over a blocking
        # D2H. Left where it was -- inside the snapshot loop -- that sync
        # lands BETWEEN the asynchronous staging copies and the event that
        # fences them, which both stalls the lane mid-batch and defeats the
        # single-wait design. Here it runs before anything is enqueued.
        _meta = [
            self.read_authoritative_meta(
                runtime_index=runtime_index, expert_id=int(expert_id)
            )
            for expert_id in expert_ids
        ]

        ids = torch.tensor(
            list(expert_ids),
            dtype=torch.long,
            device=runtime.total_assignment_counts.device,
        )
        _counts_src, _total_src = runtime.capture_count_sources()
        # Enqueue every gather first, then convert: the first D2H waits for
        # the queue once; the others are already complete behind it.
        rows_dev = runtime.pack_factor_rows(list(expert_ids))
        counts_dev = _counts_src.index_select(0, ids)
        totals_dev = _total_src.index_select(0, ids)
        _pool = self._capture_pinned_pool()
        _leases: list = []
        _async = [False, False]      # [issued, drained]

        def _stage(name: str, tensor: torch.Tensor) -> torch.Tensor:
            """Host copy of one capture tensor, non-blocking where possible.

            With a pinned slot the copy is issued on the CURRENT stream (the
            capture side stream) and fenced once, for all three tensors, by
            the event in `_drain`; without one this is exactly the pre-A2
            blocking `.cpu()`. The returned buffer is staging only -- the
            snapshots below clone out of it before the lease is released.
            """
            tensor = tensor.detach()
            if not _snap_cpu:
                return tensor.clone()
            if _pool is not None and (tensor.is_cuda or _capture_pool_forced()):
                lease = _pool.acquire(
                    name=name, shape=tuple(tensor.shape), dtype=tensor.dtype
                )
                if lease is not None:
                    _fenced = _capture_stage_is_async(tensor)
                    _leases.append((lease, _fenced))
                    lease.tensor.copy_(tensor, non_blocking=True)
                    if _fenced:
                        _async[0] = True
                    return lease.tensor
            return _snap_batch(tensor)

        def _drain() -> None:
            """Wait out the staged copies. Lane thread only, never the
            trainer: this runs inside the controller poll, which the poll
            lane executes on its worker (the training thread's only
            exposure is `wait_capture_fenced`, and the whole capture phase
            is already complete before that returns).

            `_async[1]` is set only once a synchronize has RETURNED: a
            failed record/synchronize leaves the call undrained so the
            caller quarantines the buffers instead of handing them to the
            next capture with a live DMA still writing into them (Review
            R37 A2 round 1, P1)."""
            if not _async[0] or _async[1]:
                return
            _t_wait = time.perf_counter()
            try:
                _event = _capture_stage_event()
                _event.record()
                _event.synchronize()
                _async[1] = True
            finally:
                if _pool is not None:
                    _pool.note_wait((time.perf_counter() - _t_wait) * 1000.0)

        try:
            rows_all = _stage("factor_rows", rows_dev)
            counts_all = _stage("assignment_counts", counts_dev)
            totals_all = _stage("total_assignment_counts", totals_dev)
            _drain()
            out = self._capture_snapshot_rows(
                runtime=runtime,
                runtime_index=runtime_index,
                expert_ids=expert_ids,
                meta=_meta,
                rows_all=rows_all,
                counts_all=counts_all,
                totals_all=totals_all,
            )
        finally:
            # A lease is only ever released once its DMA has landed: the
            # next acquirer would otherwise be handed memory an in-flight
            # copy is still writing into. On the error path the drain is
            # best effort, and if it could not be established the staged
            # buffers are QUARANTINED rather than released -- that costs
            # one buffer (already inside the pool's bound) and a permanent
            # fallback for its kind, against silently torn evidence.
            try:
                _drain()
            except Exception:  # noqa: BLE001 - the leases must still be resolved
                pass
            for _lease, _needs_fence in _leases:
                if _needs_fence and not _async[1]:
                    _lease.abandon()
                else:
                    _lease.release()
        return out

    @torch.no_grad()
    def _capture_snapshot_rows(
        self,
        *,
        runtime,
        runtime_index: int,
        expert_ids,
        meta,
        rows_all: torch.Tensor,
        counts_all: torch.Tensor,
        totals_all: torch.Tensor,
    ) -> list[LocalHeadSnapshot]:
        """Per-key snapshots from the staged batch, copied OUT of it.

        Every tensor a snapshot keeps is fresh storage: snapshots live
        until an activation retires them (up to ~2,000 pending keys), and a
        view of a pooled staging buffer would be overwritten by the next
        poll. See mesh/model/federated_relora_capture_pool.py.
        """

        def _copy_out(view: torch.Tensor) -> torch.Tensor:
            # Explicit fresh (never pinned, never pool-backed) storage:
            # `clone()` of a pinned staging row could inherit the pinned
            # allocator, which would put every retained snapshot -- up to
            # ~2,000 of them -- into the very resource the pool bounds.
            fresh = torch.empty(view.shape, dtype=view.dtype, device=view.device)
            fresh.copy_(view)
            return fresh

        _scale_fn = getattr(getattr(self.coordinator, "optimizer", None), "owner_contribution_scale", None)
        out: list[LocalHeadSnapshot] = []
        for i, expert_id in enumerate(expert_ids):
            key = ExpertStateKey(runtime.layer_ordinal, expert_id)
            _auth_version, _auth_scale, _auth_checksum = meta[i]
            _row_counts = _copy_out(counts_all[i : i + 1])
            _mine = expert_id in getattr(runtime, "owner_expert_ids", ()) or (
                self.coordinator._owner(_FoldItem(runtime_index, expert_id)) == self.composer_id
            )
            if _scale_fn is not None and _mine:
                _scale = float(_scale_fn(runtime, expert_id))
                if _scale < 1.0:
                    _raw = int(_row_counts.reshape(-1)[0])
                    if _raw > 0:
                        _row_counts = torch.full_like(
                            _row_counts, max(1, int(round(_raw * _scale)))
                        )
                    _stats = getattr(self, "_wire_stats", None)
                    if _stats is None:
                        _stats = self._wire_stats = {}
                    _stats["contribution_ramp_scaled"] = (
                        _stats.get("contribution_ramp_scaled", 0.0) + 1.0
                    )
            _box_fields = self._box_snapshot_fields(
                runtime, expert_id, mine=bool(_mine), scale_fn=_scale_fn
            )
            with self._snapshot_lock:
                sequence = self._next_sequences[key]
                self._next_sequences[key] = sequence + 1
                snapshot = LocalHeadSnapshot(
                    fold_policy_version=policy_version(self.coordinator),
                    **capture_clock_fields(runtime, expert_id),
                    key=key,
                    runtime_index=runtime_index,
                    expert_id=expert_id,
                    base_version=int(_auth_version),
                    base_checksum=_auth_checksum,
                    anchor_reset=expert_id
                    in getattr(runtime, "pending_anchor_resync", ()),
                    head_generation=int(
                        runtime.head_generation_view()[expert_id]
                    ),
                    sequence=sequence,
                    factor_rows=_copy_out(rows_all[i : i + 1]),
                    assignment_counts=_row_counts,
                    total_assignment_counts=_copy_out(totals_all[i : i + 1]),
                    **_box_fields,
                )
                self._snapshots[(key, sequence)] = snapshot
            out.append(snapshot)
        return out

    def _capture_pinned_pool(self):
        """The process's capture staging pool, or None when it is off.

        MESH_FEDERATED_RELORA_CAPTURE_PINNED_POOL=0 restores the pre-A2
        blocking `.cpu()` path. Slots = min(the controller's
        `max_capture_per_poll` (published as `capture_pool_slots`; 64 is
        the config default and the fallback here), the most experts
        registered on any ONE runtime (`_capture_rows_bound`)). A
        controller-built `capture_local_heads` call stages exactly one
        runtime's due experts -- distinct registered ids of that runtime,
        at most the per-poll budget -- so it never asks for more rows than
        that and the slot cap never causes a fallback for it. A direct call
        with duplicate ids (or more ids than the budget) can exceed the cap
        and takes the existing byte-identical blocking fallback. Zeta (2026-09-23): production
        pins the budget at 100000, which sized the bf16 factor-rows buffer
        at 100000 x 86016 x 2 B = ~16 GiB pinned per rank; capped by the
        runtime it is 256 x 168 KiB = 42 MiB. The pool allocates lazily and
        never grows past `slots * width * itemsize` per buffer, at most
        MESH_FEDERATED_RELORA_CAPTURE_PINNED_BUFFERS (6) buffers.
        """
        if (
            os.environ.get("MESH_FEDERATED_RELORA_CAPTURE_PINNED_POOL", "1")
            != "1"
        ):
            return None
        pool = getattr(self, "_capture_pool", None)
        if pool is None:
            from mesh.model.federated_relora_capture_pool import (
                PinnedCapturePool,
            )

            budget = int(getattr(self, "capture_pool_slots", 0) or 0) or 64
            bound = self._capture_rows_bound()
            slots = min(budget, bound) if bound > 0 else budget
            pool = self._capture_pool = PinnedCapturePool(
                slots=slots,
                max_buffers=int(
                    os.environ.get(
                        "MESH_FEDERATED_RELORA_CAPTURE_PINNED_BUFFERS", "6"
                    )
                    or 6
                ),
            )
        return pool

    def _capture_rows_bound(self) -> int:
        """Most rows one `capture_local_heads` call can stage: the largest
        number of experts registered on a single runtime. Derived from the
        same registration map the call validates its ids against, so it is
        exact for the live coordinator (never a hard-coded expert count)."""
        per_runtime: dict[int, int] = {}
        for runtime_index, _expert_id in self._locations.values():
            per_runtime[runtime_index] = per_runtime.get(runtime_index, 0) + 1
        return max(per_runtime.values(), default=0)

    @property
    def capture_pool_stats(self) -> dict:
        """Cumulative pool counters (`wait_ms`, `fallbacks`, `bytes`, ...).

        Empty while the pool has never been built, so a caller sampling
        deltas around a poll sees zeros rather than a missing attribute.
        """
        pool = getattr(self, "_capture_pool", None)
        return dict(pool.stats) if pool is not None else {}

    def _note_box_covered(self, key, slot: int, participants) -> None:
        """After a box row is consumed: every OTHER member is covered up to the
        row's capture step (stashed at admission; the manifest is gone by the
        deferred tail). A member's own row captured at or before it is refused."""
        if not participants:
            return
        admitted = self._box_rows_admitted.get(key, {})
        entry = admitted.pop(int(slot), None)
        if entry is None:
            return
        _parts, step = entry
        covered = self._box_covered_steps.setdefault(key, {})
        for member in participants:
            if int(member) == int(slot):
                continue
            covered[int(member)] = max(int(covered.get(int(member), -1)), int(step))

    def _box_snapshot_fields(
        self, runtime, expert_id: int, *, mine: bool, scale_fn
    ) -> dict:
        """BOX ROW fields for a snapshot (WP11): empty unless the adapter
        optimizer says THIS rank ships this row for its box (adapter box sync
        holds it bit-identical on every rank and this rank is the row's
        leader). The owner's re-established contribution ramp (B5) scales the
        box count exactly as it scales the local one."""
        fields: dict = {}
        _totals_at = getattr(runtime, "box_member_totals_at", None)
        if _totals_at is not None:
            _member_totals = tuple(_totals_at(expert_id))
            if _member_totals:
                fields["box_member_totals"] = _member_totals
        _box_row = getattr(
            getattr(self.coordinator, "optimizer", None), "box_evidence_row", None
        )
        if _box_row is None:
            return fields
        row = _box_row(runtime, expert_id)
        if row is None:
            return fields
        participants, counts, window, total, _member_totals = row
        if _member_totals:
            fields["box_member_totals"] = tuple(int(v) for v in _member_totals)
        if scale_fn is not None and mine:
            scale = float(scale_fn(runtime, expert_id))
            if scale < 1.0:
                if int(window) > 0:
                    window = max(1, int(round(int(window) * scale)))
                counts = tuple(
                    max(1, int(round(int(c) * scale))) if int(c) > 0 else 0
                    for c in counts
                )
        fields.update(
            {
                "box_participants": tuple(int(p) for p in participants),
                "box_participant_counts": tuple(int(c) for c in counts),
                "box_assignment_count": int(window),
                "box_total_assignment_count": int(total),
            }
        )
        return fields

    def _note_box_row_encoded(self, snapshot, encoded) -> None:
        """Leader-row telemetry (WP11): one box row shipped, and the bytes the
        other members did not ship (the same row, once per member)."""
        parts = getattr(snapshot, "box_participants", ())
        if not parts:
            return
        note = getattr(
            getattr(self.coordinator, "optimizer", None), "note_box_evidence", None
        )
        if note is None:
            return
        note(
            leader_rows=1,
            bytes_saved=int(encoded.artifact.manifest.payload_bytes)
            * max(0, len(parts) - 1),
        )

    def _box_leader_evidence_active(self) -> bool:
        fn = getattr(
            getattr(self.coordinator, "optimizer", None),
            "_box_leader_evidence_active",
            None,
        )
        return bool(fn()) if fn is not None else False

    def _spool_staging_active(self, key: ExpertStateKey) -> bool:
        """Whether this row's spool reference should be staged at prepare.

        WS-B F3b, gated with the prereduce worker flag: only non-owned delta
        rows detour through the prereduce spool, and only when node
        prereduce is on at all. Flag off returns False everywhere, keeping
        prepared evidence byte-identical to the historical path.
        """
        import os as _os

        if self._box_leader_evidence_active():
            # WP11: box rows (and per-rank disagreeing rows) ship flat; the
            # node prereduce spool would only wait for members that never come
            return False
        if (
            _os.environ.get("MESH_FEDERATED_RELORA_PREREDUCE_WORKER", "0")
            != "1"
            or _os.environ.get("MESH_FEDERATED_RELORA_NODE_PREREDUCE", "0")
            != "1"
        ):
            return False
        world = max(1, int(self.world_size))
        return physical_owner(key.expert_id, world, layer_index=key.layer_index) != int(self.composer_id)

    @torch.no_grad()
    def prepare_local_evidence(
        self,
        snapshot: LocalHeadSnapshot,
        *,
        source_step: int,
        stream: torch.cuda.Stream | None = None,
    ) -> PreparedLocalHeadEvidence:
        from mesh.runtime.capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.background():
            return self._prepare_local_evidence(
                snapshot, source_step=source_step, stream=stream
            )

    def _prepare_local_evidence(
        self,
        snapshot: LocalHeadSnapshot,
        *,
        source_step: int,
        stream: torch.cuda.Stream | None = None,
    ) -> PreparedLocalHeadEvidence:
        runtime_index, expert_id, runtime = self._runtime_for(snapshot.key)
        snapshot_key = (snapshot.key, snapshot.sequence)
        with self._snapshot_lock:
            if (
                runtime_index != snapshot.runtime_index
                or expert_id != snapshot.expert_id
                or snapshot.base_version != int(runtime.base_versions[expert_id])
                or self._snapshots.get(snapshot_key) is not snapshot
            ):
                raise RuntimeError("local head snapshot is stale or not registered")
            existing = self._prepared_evidence.get(snapshot_key)
            if existing is not None:
                return existing
        config = runtime.config
        delta_reference: torch.Tensor | None = None
        reference_sequence = -1
        with self._snapshot_lock:
            # r38 (Review r2 #1): retire a due pin FIRST, then read the wire
            # reference and the pin under the same lock hold -- an expiry
            # invalidates the reference, and a reference cached before it
            # would otherwise still ship a delta.
            self._expire_delta_pin_if_due(snapshot.key)
            if config.factor_wire_semantics == "delta":
                delta_reference, reference_sequence = (
                    runtime.factor_wire_reference_state(snapshot.expert_id)
                )
            # Orphan-safe: a pin whose snapshot is gone is cleared here too,
            # or it would force this and every later capture to an absolute.
            delta_in_flight = self._delta_pin_live(snapshot.key)
        # anchor_reset MUST ride a lossless absolute: deltas cannot carry
        # the reset marker on the wire, so a pending-reset snapshot shipped
        # as delta reaches the owner as an ordinary row, gets subtracted
        # against the STALE anchor slot, and the ACK would release the
        # quarantine off the local flag alone (Review ae65 r7 -- reproduced
        # end-to-end: master moved 0.308 from a supposedly reset head).
        use_delta = (
            delta_reference is not None
            and not delta_in_flight
            and not snapshot.anchor_reset
        )
        residual = (
            runtime.factor_wire_residual_rows([expert_id])[0]
            if (
                # Reset markers ship lossless bf16 with no EF: the row IS
                # the exact fresh-generation head.
                not snapshot.anchor_reset
                and (
                    (use_delta and config.factor_wire_error_feedback)
                    or (
                        config.factor_wire_semantics == "absolute"
                        and config.factor_wire_format == "hq4"
                        and config.factor_wire_error_feedback
                    )
                )
            )
            else None
        )
        side_stream = stream if snapshot.factor_rows.is_cuda else None
        if side_stream is not None:
            # Producer fence + allocator safety, exactly as
            # moe_offload.SharedStagePool.stage_layer does. The snapshot rows
            # and the error-feedback residual are produced on the compute
            # stream; encoding them on an unfenced side stream is a
            # read-before-write race, and their blocks could be recycled by the
            # compute stream while the encoder is still reading them.
            side_stream.wait_stream(torch.cuda.current_stream())
            for source in (snapshot.factor_rows, residual):
                if source is not None and source.is_cuda:
                    source.record_stream(side_stream)
        stream_context = (
            torch.cuda.stream(side_stream)
            if side_stream is not None
            else nullcontext()
        )
        with stream_context:
            if use_delta:
                wire_row = snapshot.factor_rows[0].float() - delta_reference.to(
                    device=snapshot.factor_rows.device,
                    dtype=torch.float32,
                )
                wire_codec = config.factor_wire_format
                wire_semantics = "delta"
                wire_anchor_sequence = reference_sequence
                with self._snapshot_lock:
                    if config.fold_every_tokens > 0 and self._snapshots.get(snapshot_key) is not snapshot:
                        raise RuntimeError("local head snapshot retired during policy activation")
                    self._inflight_delta_sequences[snapshot.key] = int(
                        snapshot.sequence
                    )
                    self._stamp_delta_pin(snapshot.key)
            else:
                # Bootstrap/resync rows in delta mode ship ABSOLUTE and
                # lossless: quantization error on an absolute snapshot is
                # amplified by owner anchor subtraction. Legacy absolute mode
                # keeps its configured codec byte for byte.
                wire_row = snapshot.factor_rows[0]
                wire_codec = (
                    "bf16"
                    if (
                        config.factor_wire_semantics == "delta"
                        # A reset marker must be LOSSLESS in every mode: the
                        # owner zeroes the slot and consumes the row as the
                        # head's exact fresh-generation state -- hq4/i8
                        # error there becomes permanent master error (Review
                        # ae65 r8 #3).
                        or snapshot.anchor_reset
                    )
                    else config.factor_wire_format
                )
                wire_semantics = "absolute"
                wire_anchor_sequence = -1
            encoded = encode_federated_head_evidence(
                wire_row,
                run_id=self.run_id,
                adapter_scaling=config.adapter_scaling,
                membership_epoch=self.membership_epoch,
                key=snapshot.key,
                composer_id=self.composer_id,
                base_version=snapshot.base_version,
                snapshot_sequence=snapshot.sequence,
                source_step=source_step,
                assignment_count=(
                    int(snapshot.box_assignment_count)
                    if getattr(snapshot, "box_participants", ())
                    else int(snapshot.assignment_counts[0])
                ),
                total_assignment_count=(
                    int(snapshot.box_total_assignment_count)
                    if getattr(snapshot, "box_participants", ())
                    else int(snapshot.total_assignment_counts[0])
                ),
                # box row (WP11): the leader's row on behalf of its box
                participants=tuple(getattr(snapshot, "box_participants", ())),
                participant_counts=tuple(
                    getattr(snapshot, "box_participant_counts", ())
                ),
                codec=wire_codec,
                block_size=(
                    config.factor_wire_block_size
                    if wire_codec in {"hq4", "i8"}
                    else 1
                ),
                rotation_seed=config.factor_wire_rotation_seed,
                error_feedback=residual,
                semantics=wire_semantics,
                anchor_sequence=wire_anchor_sequence,
                base_checksum=snapshot.base_checksum,
                fold_policy_version=snapshot.fold_policy_version,
                fold_window_index=snapshot.fold_window_index,
                fleet_capture_tokens=snapshot.fleet_capture_tokens,
                fold_window_tokens=snapshot.fold_window_tokens,
                fold_window_origin=snapshot.fold_window_origin,
                # Only legal on absolute rows; a reset invalidates the wire
                # reference so its rows ARE absolute, this is the belt.
                anchor_reset=(
                    snapshot.anchor_reset and wire_semantics == "absolute"
                ),
                reset_generation=(
                    int(snapshot.head_generation)
                    if snapshot.anchor_reset and wire_semantics == "absolute"
                    else -1
                ),
                # Genesis-anchored delta: the owner synthesizes the anchor
                # from this epoch (anchor_sequence == -2).
                anchor_epoch=(
                    runtime.factor_wire_reference_epoch_of(expert_id)
                    if use_delta and int(wire_anchor_sequence) == -2
                    else -1
                ),
            )
            self._note_box_row_encoded(snapshot, encoded)
            staged_reference = (
                _stage_spool_reference(delta_reference, reference_sequence)
                if use_delta and self._spool_staging_active(snapshot.key)
                else None
            )
        # UPLOAD TOKEN for EVERY prepared row (Review b019 round-4 M5):
        # bootstrap / resync / anchor_reset ABSOLUTES are publisher-held
        # exactly like deltas. Without a token an overtaking activation
        # evicted the un-uploaded absolute and retired its handle, so the
        # publisher's later result could neither commit nor discard it --
        # an anchor_reset marker then never cleared its quarantine.
        with self._snapshot_lock:
            # Activation may retire a token-policy capture during encoding.
            # Do not recreate its upload token after discard released it.
            if config.fold_every_tokens > 0 and self._snapshots.get(snapshot_key) is not snapshot:
                raise RuntimeError("local head snapshot retired during policy activation")
            self._pending_publish.add((snapshot.key, int(snapshot.sequence)))
        if side_stream is not None:
            # Consumer fence. The encoded frame is handed to the transport and
            # its error-feedback residual is later stored back into the live
            # head from the compute stream, so that stream must be ordered
            # after the encode and must keep the side-stream blocks alive.
            done = torch.cuda.Event()
            done.record(side_stream)
            current = torch.cuda.current_stream()
            current.wait_event(done)
            for produced in (
                encoded.reconstructed,
                encoded.next_error_feedback,
            ):
                if produced is not None and produced.is_cuda:
                    produced.record_stream(current)
        encoded = _offload_encoded(encoded)
        prepared = PreparedLocalHeadEvidence(
            snapshot=snapshot,
            encoded=encoded,
            spool_reference=staged_reference,
        )
        with self._snapshot_lock:
            if (
                snapshot.base_version != int(runtime.base_versions[expert_id])
                or self._snapshots.get(snapshot_key) is not snapshot
            ):
                raise RuntimeError(
                    "local head snapshot became stale while evidence was encoded"
                )
            existing = self._prepared_evidence.get(snapshot_key)
            if existing is not None:
                return existing
            self._prepared_evidence[snapshot_key] = prepared
            return prepared

    @torch.no_grad()
    def prepare_local_evidence_group(
        self,
        snapshots,
        *,
        source_step: int,
        stream: torch.cuda.Stream | None = None,
    ):
        """Encode a whole owner group in one batched compress/decompress/D2H.

        Byte-identical frames to per-item `prepare_local_evidence` (per-block
        quantization is row-independent); one GIL-holding python pass instead
        of one per artifact. Non-uniform groups fall back to the per-item
        path -- correctness first, batching only when shapes agree.
        """
        import os as _os

        from mesh.runtime.capture_gate import CAPTURE_GATE

        snapshots = list(snapshots)
        if not snapshots:
            return ()
        # Re-entrant: the fallback below calls prepare_local_evidence, which
        # takes the same gate.
        with CAPTURE_GATE.background():
            return self._prepare_local_evidence_group_inner(
                snapshots, source_step=source_step, stream=stream
            )

    def _prepare_local_evidence_group_inner(
        self,
        snapshots,
        *,
        source_step: int,
        stream: torch.cuda.Stream | None = None,
    ):
        import os as _os

        if _os.environ.get("MESH_EVIDENCE_BATCH_ENCODE", "1") != "1" or len(
            snapshots
        ) == 1:
            return tuple(
                self.prepare_local_evidence(
                    snapshot, source_step=source_step, stream=stream
                )
                for snapshot in snapshots
            )
        entries = []
        signature = None
        uniform = True
        for snapshot in snapshots:
            runtime_index, expert_id, runtime = self._runtime_for(snapshot.key)
            config = runtime.config
            sig = (
                config.factor_wire_format,
                config.factor_wire_semantics,
                int(config.factor_wire_block_size),
                int(config.factor_wire_rotation_seed),
                bool(config.factor_wire_error_feedback),
                int(snapshot.factor_rows.numel()),
                str(snapshot.factor_rows.device),
            )
            if signature is None:
                signature = sig
            elif sig != signature:
                uniform = False
            if snapshot.anchor_reset:
                # Reset markers take the per-item path: it forces the
                # lossless bf16 absolute in EVERY wire mode (Review ae65
                # r8 #3) and keeps the batch shape uniform.
                uniform = False
            entries.append((snapshot, runtime_index, expert_id, runtime))
        if not uniform:
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            _stats["evidence_group_fallback"] = (
                _stats.get("evidence_group_fallback", 0.0) + 1.0
            )
            # BATCH SPLIT (2026-08-25): one anchor_reset row used to drop
            # the ENTIRE batch to the fat per-item path -- on the
            # fastest-folding node that meant ~15x the fallbacks and ~1.6x
            # the evidence bytes (measured n3 vs n0 at step 400, ae80).
            # Resets and odd-signature rows still take the per-item path
            # (the lossless-absolute contract is untouched); the majority
            # uniform sub-batch keeps the compact group encoding. Results
            # reassemble in the caller's original order.
            _sig_of = {}
            _groups: dict = {}
            for _i, _sn in enumerate(snapshots):
                _ri, _eid, _rt = self._runtime_for(_sn.key)
                _cfg = _rt.config
                _sg = (
                    _cfg.factor_wire_format,
                    _cfg.factor_wire_semantics,
                    int(_cfg.factor_wire_block_size),
                    int(_cfg.factor_wire_rotation_seed),
                    bool(_cfg.factor_wire_error_feedback),
                    int(_sn.factor_rows.numel()),
                    str(_sn.factor_rows.device),
                )
                _sig_of[_i] = _sg
                if not _sn.anchor_reset:
                    _groups.setdefault(_sg, []).append(_i)
            _best = max(_groups.values(), key=len) if _groups else []
            if len(_best) >= 2 and len(_best) < len(snapshots):
                _stats["evidence_group_split"] = (
                    _stats.get("evidence_group_split", 0.0) + 1.0
                )
                _best_set = set(_best)
                _sub = [snapshots[_i] for _i in _best]
                _sub_results = self._prepare_local_evidence_group_inner(
                    _sub, source_step=source_step, stream=stream
                )
                _out: list = [None] * len(snapshots)
                for _slot, _res in zip(_best, _sub_results, strict=True):
                    _out[_slot] = _res
                for _i, _sn in enumerate(snapshots):
                    if _i not in _best_set:
                        _out[_i] = self.prepare_local_evidence(
                            _sn, source_step=source_step, stream=stream
                        )
                return tuple(_out)
            return tuple(
                self.prepare_local_evidence(
                    snapshot, source_step=source_step, stream=stream
                )
                for snapshot in snapshots
            )
        codec, semantics, block_size, rotation_seed, use_ef, _width, _dev = (
            signature
        )
        with self._snapshot_lock:
            for snapshot, runtime_index, expert_id, runtime in entries:
                snapshot_key = (snapshot.key, snapshot.sequence)
                if (
                    runtime_index != snapshot.runtime_index
                    or expert_id != snapshot.expert_id
                    or snapshot.base_version
                    != int(runtime.base_versions[expert_id])
                    or self._snapshots.get(snapshot_key) is not snapshot
                ):
                    raise RuntimeError(
                        "local head snapshot is stale or not registered"
                    )
        delta_references = None
        anchor_sequences = None
        if semantics == "delta":
            references = []
            sequences = []
            with self._snapshot_lock:
                # r38 (Review r2 #1): expiry, reference read and pin check
                # under one lock hold (see _prepare_local_evidence).
                for snapshot, _ri, _eid, runtime in entries:
                    self._expire_delta_pin_if_due(snapshot.key)
                    reference, sequence = runtime.factor_wire_reference_state(
                        snapshot.expert_id
                    )
                    references.append(reference)
                    sequences.append(sequence)
                # Orphan-safe, per key (Review b019 review #1): a pin whose
                # snapshot is gone is cleared instead of forcing this whole
                # batch to absolutes.
                inflight = {
                    entry[0].key
                    for entry in entries
                    if self._delta_pin_live(entry[0].key)
                }
            valid_flags = [
                reference is not None
                and entry[0].key not in inflight
                # Same contract as the single path: anchor_reset rows must
                # ship as lossless absolutes carrying the wire marker.
                and not entry[0].anchor_reset
                for reference, entry in zip(references, entries, strict=True)
            ]
            if all(valid_flags):
                delta_references = references
                anchor_sequences = sequences
            elif any(valid_flags):
                # Mixed bootstrap/steady-state group: correctness first,
                # batching only when every row takes the same wire shape.
                return tuple(
                    self.prepare_local_evidence(
                        snapshot, source_step=source_step, stream=stream
                    )
                    for snapshot in snapshots
                )
            else:
                # Whole group is bootstrapping/resyncing: absolute rows,
                # always lossless in delta mode.
                codec = "bf16"
                semantics = "absolute"
        residuals = None
        if use_ef and semantics == "delta":
            residuals = [
                runtime.factor_wire_residual_rows([expert_id])[0]
                for _snapshot, _ri, expert_id, runtime in entries
            ]
        with self._snapshot_lock:
            for entry_snapshot, _ri, _eid, runtime in entries:
                if (runtime.config.fold_every_tokens > 0
                        and self._snapshots.get((entry_snapshot.key, entry_snapshot.sequence)) is not entry_snapshot):
                    raise RuntimeError("local head snapshot retired during policy activation")
            for entry_snapshot, *_ in entries:
                # Upload token for every member, absolutes included
                # (round-4 M5); the delta pin only for delta members.
                self._pending_publish.add(
                    (entry_snapshot.key, int(entry_snapshot.sequence))
                )
                if semantics == "delta" and delta_references is not None:
                    self._inflight_delta_sequences[entry_snapshot.key] = int(
                        entry_snapshot.sequence
                    )
                    self._stamp_delta_pin(entry_snapshot.key)
        side_stream = (
            stream if entries[0][0].factor_rows.is_cuda else None
        )
        if side_stream is not None:
            side_stream.wait_stream(torch.cuda.current_stream())
            for snapshot, _ri, _eid, _rt in entries:
                if snapshot.factor_rows.is_cuda:
                    snapshot.factor_rows.record_stream(side_stream)
            if residuals is not None:
                for residual in residuals:
                    if residual is not None and residual.is_cuda:
                        residual.record_stream(side_stream)
        from contextlib import nullcontext as _nullcontext

        from mesh.runtime.federated_relora_evidence_batch_encode import (
            encode_federated_head_evidence_rows,
        )

        stream_context = (
            torch.cuda.stream(side_stream)
            if side_stream is not None
            else _nullcontext()
        )
        with stream_context:
            if delta_references is not None:
                rows = torch.stack(
                    [
                        snapshot.factor_rows.reshape(-1).float()
                        - reference.to(
                            device=snapshot.factor_rows.device,
                            dtype=torch.float32,
                        )
                        for (snapshot, *_), reference in zip(
                            entries, delta_references, strict=True
                        )
                    ]
                )
            else:
                rows = torch.stack(
                    [snapshot.factor_rows.reshape(-1) for snapshot, *_ in entries]
                )
            ef_rows = (
                torch.stack([residual.reshape(-1) for residual in residuals])
                if residuals is not None
                else None
            )
            metas = [
                {
                    "key": snapshot.key,
                    "base_version": snapshot.base_version,
                    "base_checksum": snapshot.base_checksum,
                    "fold_policy_version": snapshot.fold_policy_version,
                    "fold_window_index": snapshot.fold_window_index,
                    "fleet_capture_tokens": snapshot.fleet_capture_tokens,
                    "fold_window_tokens": snapshot.fold_window_tokens,
                    "fold_window_origin": snapshot.fold_window_origin,
                    "anchor_reset": snapshot.anchor_reset,
                    "reset_generation": int(
                        getattr(snapshot, "head_generation", -1)
                    ),
                    "snapshot_sequence": snapshot.sequence,
                    "assignment_count": (
                        int(snapshot.box_assignment_count)
                        if getattr(snapshot, "box_participants", ())
                        else int(snapshot.assignment_counts[0])
                    ),
                    "total_assignment_count": (
                        int(snapshot.box_total_assignment_count)
                        if getattr(snapshot, "box_participants", ())
                        else int(snapshot.total_assignment_counts[0])
                    ),
                    # box row (WP11): the leader's row on behalf of its box
                    "participants": tuple(
                        getattr(snapshot, "box_participants", ())
                    ),
                    "participant_counts": tuple(
                        getattr(snapshot, "box_participant_counts", ())
                    ),
                    "anchor_sequence": (
                        int(anchor_sequences[index])
                        if anchor_sequences is not None
                        else -1
                    ),
                    # Genesis-anchored rows (-2) carry the seed epoch; the
                    # manifest validates epoch >= 0 with the sentinel, so
                    # dropping this on the BATCH path killed the first
                    # owner-phase genesis capture (Review genesis review,
                    # production breaker 1 -- the single-row path had it,
                    # the default batched path did not).
                    "anchor_epoch": (
                        entries[index][3].factor_wire_reference_epoch_of(
                            entries[index][0].expert_id
                        )
                        if anchor_sequences is not None
                        and int(anchor_sequences[index]) == -2
                        else -1
                    ),
                }
                for index, (snapshot, *_) in enumerate(entries)
            ]
            encoded_list = encode_federated_head_evidence_rows(
                rows,
                metas,
                run_id=self.run_id,
                adapter_scaling=runtime.config.adapter_scaling,
                membership_epoch=self.membership_epoch,
                composer_id=self.composer_id,
                source_step=source_step,
                codec=codec,
                block_size=block_size if codec in {"hq4", "i8"} else 1,
                rotation_seed=rotation_seed,
                error_feedback_rows=ef_rows,
                semantics=semantics,
            )
            for (snapshot, *_), encoded in zip(entries, encoded_list, strict=True):
                self._note_box_row_encoded(snapshot, encoded)
            staged_references: list[StagedSpoolReference | None]
            if semantics == "delta" and delta_references is not None:
                staged_references = [
                    (
                        _stage_spool_reference(reference, int(sequence))
                        if self._spool_staging_active(entry[0].key)
                        else None
                    )
                    for entry, reference, sequence in zip(
                        entries,
                        delta_references,
                        anchor_sequences,
                        strict=True,
                    )
                ]
            else:
                staged_references = [None] * len(entries)
        if side_stream is not None:
            done = torch.cuda.Event()
            done.record(side_stream)
            current = torch.cuda.current_stream()
            current.wait_event(done)
            for encoded in encoded_list:
                for produced in (
                    encoded.reconstructed,
                    encoded.next_error_feedback,
                ):
                    if produced is not None and produced.is_cuda:
                        produced.record_stream(current)
        prepared_list = []
        with self._snapshot_lock:
            for (snapshot, _ri, expert_id, runtime), encoded, staged in zip(
                entries, encoded_list, staged_references, strict=True
            ):
                snapshot_key = (snapshot.key, snapshot.sequence)
                if (
                    snapshot.base_version
                    != int(runtime.base_versions[expert_id])
                    or self._snapshots.get(snapshot_key) is not snapshot
                ):
                    raise RuntimeError(
                        "local head snapshot became stale while evidence "
                        "was encoded"
                    )
                existing = self._prepared_evidence.get(snapshot_key)
                if existing is not None:
                    prepared_list.append(existing)
                    continue
                prepared = PreparedLocalHeadEvidence(
                    snapshot=snapshot,
                    encoded=_offload_encoded(encoded),
                    spool_reference=staged,
                )
                self._prepared_evidence[snapshot_key] = prepared
                prepared_list.append(prepared)
        return tuple(prepared_list)

    @torch.no_grad()
    def commit_local_evidence_upload(
        self,
        prepared: PreparedLocalHeadEvidence,
    ) -> bool:
        """Record durable upload; EF commits only when the owner acknowledges it.

        Returns False when the snapshot was already dropped (fold consumed
        it, zombie/expire released it, or a later capture replaced it)
        while Deliver was still inflight. That is a no-op, not a crash:
        ae41 n2/n3 rank6 died on ``RuntimeError: cannot commit an unknown
        local evidence upload`` at fold 320 after ``relora_age_warning``
        pumped the publisher.
        """

        snapshot = prepared.snapshot
        snapshot_key = (snapshot.key, snapshot.sequence)
        with self._snapshot_lock:
            # The publisher is done with this artifact either way.
            self._pending_publish.discard(snapshot_key)
            current = self._snapshots.get(snapshot_key)
            if current is not snapshot:
                return False
            if self._prepared_evidence.get(snapshot_key) is not prepared:
                return False
            self._uploaded_evidence.add(snapshot_key)
            if bool(
                getattr(
                    prepared.encoded.artifact.manifest, "anchor_reset", False
                )
            ):
                # Serialize reset markers: exactly ONE in flight per key.
                # Two delayed markers each zero the owner slot; the second
                # zeroes an already-HEALED slot and destroys the legitimate
                # anchor (Review ae65 r8 #1 -- master moved 0.14).
                _resets = getattr(self, "_inflight_reset_keys", None)
                if _resets is None:
                    _resets = self._inflight_reset_keys = set()
                _resets.add(snapshot.key)
            return True

    def delta_in_flight(self, key: ExpertStateKey) -> bool:
        """Whether an uploaded DELTA for this key is still unacked.

        The controller's capture gate (node prereduce, non-owner keys): a
        capture taken now would ship a plain absolute -- the one row a
        node-row-staled owner slot cannot fold exactly -- so the key waits
        for its ACK (reference advances) or the row's eviction (the
        in-flight pin is released either way; bounded by the re-anchor
        ring). The head keeps everything; the next delta is cumulative.
        """
        with self._snapshot_lock:
            self._expire_delta_pin_if_due(key)
            return self._delta_pin_live(key)

    def snapshot_pending_publish(self, snapshot: LocalHeadSnapshot) -> bool:
        """Whether the publisher may still hold/deliver this snapshot's row."""
        with self._snapshot_lock:
            return (snapshot.key, int(snapshot.sequence)) in self._pending_publish

    def snapshot_registered(self, snapshot: LocalHeadSnapshot) -> bool:
        """Whether this exact snapshot is still on file (pending or uploaded)."""
        with self._snapshot_lock:
            return (
                self._snapshots.get((snapshot.key, int(snapshot.sequence)))
                is snapshot
            )

    def _delta_pin_live(self, key: ExpertStateKey) -> bool:
        """Whether the key's delta pin refers to a snapshot still on file.

        Caller holds `_snapshot_lock`. A pin whose snapshot is gone is an
        ORPHAN (Review b019 review #1): the pin is set at ENCODE time, before
        upload, and an overtaking install used to evict an un-uploaded
        snapshot without releasing it -- after which no ACK path existed and
        the capture gate blocked the key forever. Every eviction path now
        releases the pin; this is the belt: an orphan is cleared on sight.
        """
        pinned = self._inflight_delta_sequences.get(key)
        if pinned is None:
            return False
        if (key, int(pinned)) in self._snapshots:
            return True
        self._inflight_delta_sequences.pop(key, None)
        self._wire_stats = getattr(self, "_wire_stats", {})
        self._wire_stats["orphan_delta_pins_cleared"] = (
            self._wire_stats.get("orphan_delta_pins_cleared", 0.0) + 1.0
        )
        return False

    def _expire_delta_pin_if_due(self, key: ExpertStateKey) -> bool:
        """Retire the key's delta pin when its token bound has passed
        (r38). Caller holds `_snapshot_lock`. Called by the capture gate
        AND at the head of both encode paths BEFORE the wire reference is
        read (Review r2 #1), so an expiry can never sit between a cached
        reference and the delta decision. Pure liveness stays in
        `_delta_pin_live`."""
        pinned = self._inflight_delta_sequences.get(key)
        if pinned is None or (key, int(pinned)) not in self._snapshots:
            return False
        if not self._delta_pin_expired(key):
            return False
        return self._retire_expired_delta_pin(key, int(pinned))

    def _retire_snapshots_for_reference(
        self, runtime_index: int, expert_ids
    ) -> int:
        """Mark every registered snapshot of these experts ``retired`` (F5).

        Called BEFORE their factor wire reference is invalidated. A retired
        snapshot stays registered (its publish/eviction lifecycle is
        unchanged); only its eventual install ACK changes: it takes the
        retired arm of `_acknowledge_consumed_snapshot` -- the reference is
        not advanced/committed, and the next capture resyncs with a lossless
        absolute. The marker rides the snapshot OBJECT, so an install that
        already holds a pointer to it (prepared before the invalidation)
        sees it too. Returns the number newly marked.
        """
        wanted = {int(expert_id) for expert_id in expert_ids}
        if not wanted:
            return 0
        try:
            _semantics_cfg = self.coordinator.runtimes[
                int(runtime_index)
            ].config.factor_wire_semantics
        except (AttributeError, IndexError, TypeError):
            _semantics_cfg = "delta"
        if _semantics_cfg != "delta":
            # Absolute wire mode has no reference to go stale: its rows keep
            # their ordinary ACK (anchor + counts).
            return 0
        marked = 0
        try:
            _layer = int(self.coordinator.runtimes[int(runtime_index)].layer_ordinal)
        except (AttributeError, IndexError, TypeError):
            _layer = None
        with self._snapshot_lock:
            _by_key = getattr(self._snapshots, "items_for_key", None)
            if _layer is not None and _by_key is not None:
                # per-key index (Review r4 P2): never scan the whole store
                _candidates = [
                    item
                    for expert_id in sorted(wanted)
                    for item in _by_key(ExpertStateKey(_layer, expert_id))
                ]
            else:
                _candidates = tuple(self._snapshots.items())
            for snapshot_key, snapshot in _candidates:
                if (
                    int(snapshot.runtime_index) != int(runtime_index)
                    or int(snapshot.expert_id) not in wanted
                    or bool(getattr(snapshot, "retired", False))
                ):
                    continue
                # An already-encoded ABSOLUTE row is self-contained (it does
                # not ride the reference): its ACK may still re-anchor. A
                # head rewrite that killed its generation is caught at the
                # ACK by the head-generation check. Everything else -- a
                # DELTA row, or one whose encode may be racing this call
                # with a reference it read before the invalidation -- is
                # retired.
                _evidence = self._prepared_evidence.get(snapshot_key)
                try:
                    _semantics = _evidence.encoded.artifact.manifest.semantics
                except AttributeError:
                    _semantics = None
                if _semantics == "absolute":
                    continue
                object.__setattr__(snapshot, "retired", True)
                marked += 1
            if marked:
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["reference_invalidation_retired_rows"] = (
                    self._wire_stats.get(
                        "reference_invalidation_retired_rows", 0.0
                    )
                    + float(marked)
                )
        return marked

    def invalidate_wire_reference(self, key: ExpertStateKey) -> None:
        """Invalidate one key's factor wire reference AND retire its
        in-flight snapshots (the one helper every bridge/controller site
        uses; the coordinator's `invalidate_wire_references` is the same
        contract for coordinator-side sites)."""
        runtime_index, expert_id, runtime = self._runtime_for(key)
        self._invalidate_wire_reference_at(runtime_index, expert_id, runtime)

    def _invalidate_wire_reference_at(
        self, runtime_index: int, expert_id: int, runtime=None
    ) -> None:
        # Same contract as the coordinator's `invalidate_wire_references`:
        # retire the in-flight snapshots FIRST, then drop the reference --
        # both inside one `_snapshot_lock` hold, the lock the install ACK
        # holds across its check-and-advance.
        if runtime is None:
            runtime = self.coordinator.runtimes[int(runtime_index)]
        with self._snapshot_lock:
            self._retire_snapshots_for_reference(
                int(runtime_index), [int(expert_id)]
            )
            runtime.invalidate_factor_wire_reference([int(expert_id)])

    def _retire_expired_delta_pin(self, key: ExpertStateKey, pinned: int) -> bool:
        """Terminal retirement of a delta row whose pin outlived its bound
        (r38, epsilon 2026-09-22; Review #5). Caller holds `_snapshot_lock`.

        The pin's only release paths were the owner's ACK (consumed) and the
        row's eviction at install; a learner whose state consumer fell
        behind had neither for hours, every capture waited on an ACK that
        could not come, and the box contributed nothing. Past
        MESH_FEDERATED_RELORA_DELTA_PIN_MAX_WINDOWS (default and cap 2 since
        F-A2: inside the owner's 3-cadence recovery threshold) the row is
        RETIRED, not merely
        unpinned: a later ACK for it finds no snapshot (the existing
        "consumed a row we no longer hold" path), and the wire reference is
        invalidated so the next capture ships a lossless ABSOLUTE that
        re-anchors the node row instead of a delta against a reference the
        owner may no longer hold. A row the publisher still holds
        (pending-publish) is not ours to end (round-3 M1): it keeps its pin.
        """
        snapshot_key = (key, int(pinned))
        if snapshot_key in self._pending_publish:
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["delta_pin_expiry_deferred_publishing"] = (
                self._wire_stats.get("delta_pin_expiry_deferred_publishing", 0.0) + 1.0
            )
            return False
        snapshot = self._snapshots.get(snapshot_key)
        if snapshot is not None:
            self._snapshots.pop(snapshot_key)
            self._prepared_evidence.pop(snapshot_key, None)
            self._uploaded_evidence.discard(snapshot_key)
            if getattr(snapshot, "anchor_reset", False):
                getattr(self, "_inflight_reset_keys", set()).discard(key)
            # Review r2 #2 / r3 P2: an install already PREPARED against this
            # row keeps a pointer to the snapshot OBJECT; its activation
            # must take the missing-row path, never anchor the raw rows of
            # a retired row. The marker rides the object itself, so it
            # lives exactly as long as any retained pointer does.
            object.__setattr__(snapshot, "retired", True)
        self._inflight_delta_sequences.pop(key, None)
        stamps = getattr(self, "_delta_pin_stamps", None)
        if stamps:
            stamps.pop(key, None)
        try:
            self.invalidate_wire_reference(key)
        except (ValueError, AttributeError):
            pass
        self._wire_stats = getattr(self, "_wire_stats", {})
        self._wire_stats["delta_pins_expired"] = (
            self._wire_stats.get("delta_pins_expired", 0.0) + 1.0
        )
        return True

    def _delta_pin_clock(self, key: ExpertStateKey) -> tuple[int | None, int]:
        """(fleet clock tokens now or None when no observed token clock,
        one fold window in tokens) for the key's runtime. Step-cadence
        fleets and unobserved clocks return (None, 0): no expiry."""
        try:
            _ri, _eid, runtime = self._runtime_for(key)
        except ValueError:
            return None, 0
        config = runtime.config
        if not int(getattr(config, "fold_every_tokens", 0) or 0):
            return None, 0
        clock = fleet_clock(runtime)
        if not getattr(clock, "observed", False):
            return None, 0
        accum = int(getattr(runtime, "cadence_accum_now", 0) or 0)
        memo = getattr(self, "_delta_pin_window_memo", None)
        if memo is None:
            memo = self._delta_pin_window_memo = {}
        # Review #6: apply_fold_policy() replaces runtime.config in place of
        # the runtime, so the schedule-defining object is part of the key.
        memo_key = (id(runtime), id(config), accum)
        window = memo.get(memo_key)
        if window is None:
            try:
                from mesh.runtime.fold_cadence import stage_schedule
                window = int(stage_schedule(config, accum)["window_tokens"])
            except Exception:  # noqa: BLE001 - schedule unavailable: no expiry
                return None, 0
            memo[memo_key] = window
        return int(clock.tokens), max(1, window)

    def _stamp_delta_pin(self, key: ExpertStateKey) -> None:
        """Remember the fleet clock at which the key's delta pin was set
        (caller holds `_snapshot_lock`). Overwritten by the next pin; only
        consulted while a pin exists, so a stale stamp is harmless."""
        now, _window = self._delta_pin_clock(key)
        stamps = getattr(self, "_delta_pin_stamps", None)
        if stamps is None:
            stamps = self._delta_pin_stamps = {}
        if now is None:
            stamps.pop(key, None)
        else:
            stamps[key] = int(now)

    def _delta_pin_expired(self, key: ExpertStateKey) -> bool:
        """Whether the key's delta pin has outlived
        MESH_FEDERATED_RELORA_DELTA_PIN_MAX_WINDOWS fold windows (default and
        cap 2 -- inside the owner's 3-cadence recovery threshold, F-A2; 0
        disables) of fleet
        tokens since it was set."""
        try:
            max_windows = float(
                os.environ.get("MESH_FEDERATED_RELORA_DELTA_PIN_MAX_WINDOWS", "2")
                or 2.0
            )
        except ValueError:
            max_windows = 2.0
        if max_windows <= 0:
            return False
        # F-A2 (start035 quarantine RCA): the pin must release BEFORE the
        # owner's 3-cadence recovery threshold -- at 4 windows it outlived
        # it and a key whose row was lost stayed at nodes=1 until the owner
        # fenced it. Clamped to 2 windows; the env can only lower it.
        max_windows = min(max_windows, 2.0)
        stamps = getattr(self, "_delta_pin_stamps", None)
        born = stamps.get(key) if stamps else None
        if born is None:
            return False
        now, window = self._delta_pin_clock(key)
        if now is None:
            return False
        return (int(now) - int(born)) > max_windows * window

    def reset_capture_blocked(self, key: ExpertStateKey) -> bool:
        """Whether evidence capture for this key must pause (reset safety).

        True while (a) a wrong-base/RESET_HEAD reset started but did not
        complete -- capturing then would ship a PARTIAL head as a marked
        fresh-generation absolute (Review ae65 r8 #2) -- or (b) a reset
        marker for this key is already uploaded and unconsumed -- a second
        marker would re-zero the healed owner slot (r8 #1).
        """
        location = self._locations.get(key)
        if location is None:
            return False
        runtime_index, expert_id = location
        runtime = self.coordinator.runtimes[runtime_index]
        if expert_id in getattr(runtime, "reset_incomplete", ()):
            return True
        if expert_id not in getattr(runtime, "pending_anchor_resync", ()):
            return False
        return key in getattr(self, "_inflight_reset_keys", ())

    def discard_local_snapshot(self, snapshot: LocalHeadSnapshot) -> None:
        """Forget a failed/stale immutable offer without changing the live head."""

        snapshot_key = (snapshot.key, snapshot.sequence)
        with self._snapshot_lock:
            # The publisher dropped (or finished with) this artifact.
            self._pending_publish.discard(snapshot_key)
            if self._snapshots.get(snapshot_key) is snapshot:
                self._snapshots.pop(snapshot_key)
                self._prepared_evidence.pop(snapshot_key, None)
                self._uploaded_evidence.discard(snapshot_key)
                if getattr(snapshot, "anchor_reset", False):
                    # Same gate-reopen contract as _evict_dead_upload.
                    getattr(self, "_inflight_reset_keys", set()).discard(
                        snapshot.key
                    )
            # A discarded delta must release its in-flight pin, or every
            # later capture for this key is forced to an absolute
            # (use_delta = reference_valid AND not delta_in_flight). The
            # prereduce direct-drop path (review 4, Q1/Q2) discards
            # deltas routinely; without this rewind each drop would
            # permanently absolutize the key. STRICTLY this snapshot's pin
            # (Review b019 round-2 #1): `<=` released an OLDER live delta's
            # pin when a NEWER absolute was discarded. Released even when
            # the snapshot is no longer registered (an overtaking install
            # evicted it first): the publisher has now let go of it.
            inflight = self._inflight_delta_sequences.get(snapshot.key)
            if inflight is not None and int(inflight) == int(snapshot.sequence):
                self._inflight_delta_sequences.pop(snapshot.key, None)

    def _apply_evidence_retirements(self, manifest) -> None:
        """Resolve exact owner-retired offers without acknowledging their mass.

        Applied only with validated authoritative state at a model-safe
        boundary. A policy change alone cannot release a row that an old
        round may still consume. Sequence equality also protects a newer
        upload from delayed/replayed retirement records.
        """
        saved = (manifest.fleet_fold_clock or {}).get("retired_evidence", {})
        eid = manifest.key.expert_id
        rows = [tuple(map(int, row)) for row in saved.get(str(eid), saved.get(eid, ()))]
        if not rows:
            return
        retired = set(rows)
        with self._snapshot_lock:
            # r37 A1.2: this key's snapshots only (was a walk of every
            # pending snapshot on the box).
            snapshots = [s for _sk, s in self._snapshots.items_for_key(manifest.key)
                         if (s.fold_policy_version, s.base_version, self.composer_id, s.sequence) in retired]
        for snapshot in snapshots:
            self.discard_local_snapshot(snapshot)
        runtime = self._runtime_for(manifest.key)[2]
        clock = fleet_clock(runtime)
        clock.retired_evidence[eid] = sorted(set(clock.retired_evidence.get(eid, ())) | retired)
        callback = getattr(self, "on_evidence_retired", None)
        if callback is not None:
            callback(manifest.key, retired)

    @torch.no_grad()
    def _last_restart_boundary(
        self, runtime, new_version: int, *, restart_phase: int = 0, key: ExpertStateKey | None = None
    ) -> int:
        """Highest restart boundary at or below new_version (0 = none).

        WP4 (2026-09-14): with the key's restart phase ``p`` (see
        federated_relora.restart_phase_for_key) the restart versions are the
        ``v`` with ``(v + p) % every == 0``, so the boundary at or below
        ``new_version`` is ``new_version - ((new_version + p) % every)``,
        floored at 0; ``p = 0`` is the legacy cadence floor exactly.

        Review round 5 (P2): with ``key`` the result never falls below the
        lineage's ESTABLISHED restart floor -- the highest watermark this
        owner issued for the key (a lineage reset advertises its own
        version) or applied -- so an ordinary or retried fold after a reset
        advertises (version, watermark) monotonically."""
        every = int(getattr(runtime.config, "restart_every_folds", 0) or 0)
        if getattr(self, "restart_drain_lane", None) is not None and key is not None:
            _drain_restart = getattr(self, "_drain_committing_key", None) == key and getattr(self, "_drain_commit_restart", True)
            return int(new_version) if _drain_restart else self._restart_watermark_floor(key)
        if runtime.config.fold_every_tokens and runtime.config.restart_every_tokens and key is not None:
            from mesh.runtime.fold_cadence import token_restart_due
            return int(new_version) if token_restart_due(runtime, key.expert_id) else self._restart_watermark_floor(key)
        if every <= 0:
            boundary = 0
        else:
            boundary = int(new_version) - ((int(new_version) + int(restart_phase)) % every)
        if key is not None:
            boundary = max(boundary, min(int(new_version), self._restart_watermark_floor(key)))
        return boundary if boundary > 0 else 0

    def _restart_watermark_floor(self, key: ExpertStateKey) -> int:
        """The highest restart watermark issued (any artifact this owner
        created for the key) or applied for ``key``."""
        floors = getattr(self, "_issued_restart_floors", None)
        issued = int(floors.get(key, 0)) if floors else 0
        applied = int((getattr(self, "_restart_applied_versions", None) or {}).get(key, 0) or 0)
        return max(issued, applied, 0)

    def _note_issued_restart_watermark(self, key: ExpertStateKey, watermark: int) -> None:
        floors = getattr(self, "_issued_restart_floors", None)
        if floors is None:
            floors = self._issued_restart_floors = {}
        floors[key] = max(int(floors.get(key, 0)), int(watermark))

    def _restart_phase_for(self, key: ExpertStateKey) -> int:
        """WP4: the key's restart phase offset from its layer runtime
        (``restart_phases``, a pure function of (layer, expert) and the sealed
        config, identical on every replica); 0 when spreading is off or the
        runtime predates the field (legacy rule)."""
        _ri, _eid, _rt = self._runtime_for(key)
        phases = getattr(_rt, "restart_phases", None)
        if phases is None:
            return 0
        return int(phases[int(_eid)])

    def _publication_lineage(self, key: ExpertStateKey) -> int:
        """The lineage this owner stamps on a fold for ``key``: its own mint
        counter raised to the lineage its bank HOLDS for the key (Review
        round-14 P1: a restored / hydrated / re-dispatched owner whose
        previous life minted a reset carries lineage N in its bank while
        the counter restarts at 0; a lineage-0 fold is then refused by
        every receiver as superseded, its own included). The provider is
        wired by the controller to the receiver's held lineage."""
        held = int(self._lineage_epochs.get(key, 0))
        provider = getattr(self, "lineage_provider", None)
        if provider is not None:
            try:
                bank = int(provider(key))
            except Exception:  # noqa: BLE001 - the counter stands
                bank = 0
            if bank > held:
                self._lineage_epochs[key] = bank
                self._publication_lineage_adoptions = int(getattr(self, "_publication_lineage_adoptions", 0)) + 1
                held = bank
        return held

    def create_artifact(
        self,
        previous: AuthoritativeExpertState,
        *,
        new_codes: torch.Tensor,
        new_alphas: torch.Tensor,
        new_carry: torch.Tensor | None,
        new_version: int,
        new_scale_version: int,
        contribution_sequences: torch.Tensor,
        source_step: int,
        activation_step: int,
        update_id: str,
        kind: str = "patch",
        restart_after_apply: bool = False,
        restart_boundary_version: int | None = None,
        restart_watermark_exact: int | None = None,
        lineage_epoch: int | None = None,
    ) -> ExpertStateArtifact:
        _ri, _eid, _rt = self._runtime_for(previous.key)
        # restart_boundary_version: the version whose restart boundary this
        # artifact advertises. Folds advertise new_version (they merged the
        # heads, so a boundary there restarts them). A versioned NO-OP fold
        # (repair keyframe) merged nothing and must not create a boundary:
        # a restart there would discard every consumer's unfolded head mass.
        # restart_watermark_exact (round-5 M3): a NO-OP artifact carries the
        # owner's APPLIED watermark verbatim -- cadence-flooring it turned a
        # promotion's exact restart (v5 at cadence 4) back into v4, so a
        # consumer healing through such a frame skipped that head reset.
        if restart_watermark_exact is not None:
            _w = int(restart_watermark_exact)
            if not 0 <= _w <= int(new_version):
                raise ValueError(
                    "restart watermark must lie within [0, new_version]"
                )
            last_restart_version = _w
        else:
            last_restart_version = self._last_restart_boundary(
                _rt,
                int(
                    new_version
                    if restart_boundary_version is None
                    else restart_boundary_version
                ),
                restart_phase=self._restart_phase_for(previous.key),
                key=previous.key,
            )
        if previous.key not in self._locations:
            raise ValueError("previous state targets an unknown expert")
        if contribution_sequences.shape != (self.world_size,):
            raise ValueError("one contribution sequence is required per composer")
        encoded = encode_federated_expert_state(
            previous.codes,
            new_codes,
            new_alphas,
            new_carry,
            kind=kind,
            base_version=previous.base_version if kind == "patch" else -1,
            new_version=int(new_version),
            scale_version=int(new_scale_version),
            contribution_sequences=contribution_sequences,
            restart_after_apply=bool(restart_after_apply),
            scale_rows=_rt.scale_rows,
        )
        del restart_after_apply  # decision authority is the manifest field
        return self._artifact_from_encoded(
            previous,
            encoded,
            kind=kind,
            new_version=int(new_version),
            new_scale_version=int(new_scale_version),
            source_step=int(source_step),
            activation_step=int(activation_step),
            update_id=update_id,
            last_restart_version=last_restart_version,
            lineage_epoch=lineage_epoch,
        )

    def _artifact_from_encoded(
        self,
        previous: AuthoritativeExpertState,
        encoded,
        *,
        kind: str,
        new_version: int,
        new_scale_version: int,
        source_step: int,
        activation_step: int,
        update_id: str,
        last_restart_version: int,
        lineage_epoch: int | None,
        fleet_clock_state: dict | None = None,
    ) -> ExpertStateArtifact:
        """The issuance half of `create_artifact` (training thread only): the
        artifact record + the issued-version reservation. The background
        fold pipeline encodes on its worker and commits through here."""
        # B5: every ownership-bearing publication carries the slot's
        # CURRENT writer term + assignment revision (0/0 pre-promotion —
        # legacy-identical). Receivers fence anything below the slot term.
        from mesh.runtime.active_assignment import (
            assignment_revision as _asg_revision,
        )
        from mesh.runtime.active_assignment import (
            writer_term_for_expert as _writer_term,
        )

        artifact = ExpertStateArtifact.create(
            run_id=self.run_id,
            membership_epoch=self.membership_epoch,
            key=previous.key,
            kind=kind,
            codec=_CODEC,
            base_version=previous.base_version if kind == "patch" else -1,
            new_version=int(new_version),
            update_id=update_id,
            source_step=int(source_step),
            activation_step=int(activation_step),
            base_checksum=previous.checksum if kind == "patch" else "",
            new_checksum=encoded.state_checksum,
            payload=encoded.payload,
            last_restart_version=last_restart_version,
            restart_rewarm_steps=self._restart_rewarm_length(previous.key, last_restart_version),
            fold_cadence=policy_state(self.coordinator).state_dict() if policy_state(self.coordinator) else None,
            fleet_fold_clock=(fleet_clock_state if fleet_clock_state is not None else
                              publication_clock(self._runtime_for(previous.key)[2], previous.key.expert_id, restart=last_restart_version == new_version)),
            writer_term=_writer_term(
                previous.key.expert_id, self.world_size, layer_index=previous.key.layer_index
            ),
            assignment_revision=_asg_revision(),
            lineage_epoch=(
                self._publication_lineage(previous.key)
                if lineage_epoch is None
                else int(lineage_epoch)
            ),
        )
        # Issued-version watermark: recorded at CREATION (before local
        # activation), so a pending artifact already fences the number;
        # a number at/below the floor that is not this fold's own
        # reservation is a collision (IssuedVersionCollision).
        self._reserve_issue(previous.key, int(new_version), int(new_scale_version))
        # Review round 5 (P2): the issued watermark becomes the key's restart
        # floor for every later cadence-derived fold watermark.
        self._note_issued_restart_watermark(previous.key, int(last_restart_version))
        if int(last_restart_version) == int(new_version):
            rt = self._runtime_for(previous.key)[2]
            if rt.config.fold_every_tokens:
                saved = artifact.manifest.fleet_fold_clock
                fleet_clock(rt).restarted[previous.key.expert_id] = int(saved["tokens"])
                fleet_clock(rt).rewarm_durations[previous.key.expert_id] = int(saved.get("rewarm_durations", {}).get(previous.key.expert_id, 0))
        if artifact.manifest.restart_rewarm_steps:
            self._restart_rewarm_windows[previous.key] = (
                int(last_restart_version), artifact.manifest.restart_rewarm_steps)
        self._note_issued_state_checksum(
            previous.key,
            int(new_version),
            int(new_scale_version),
            str(encoded.state_checksum),
        )
        return artifact

    # ------------------------------------------------- r37 A5: authoritative read cache
    def _note_issued_state_checksum(
        self,
        key: "ExpertStateKey",
        base_version: int,
        scale_version: int,
        checksum: str,
        *,
        confirmed: bool = False,
    ) -> None:
        """Record what the state at ``(key, base, scale)`` will hash to once installed.

        r37 A5. The owner's fold reads the authoritative state at the TOP of every fold
        (`commit_evidence_cohort`), and the previous fold's install moved the version --
        which is exactly what the version-keyed checksum cache is keyed on, and what the
        install listener evicts. So the fold's read MISSES structurally, every time, and
        pays a full bank checksum (a blocking device->host gather plus a sha256) on the
        training thread inside `fold_admit_state_ms`.

        `encode_federated_expert_state` already computed `federated_expert_state_checksum`
        over exactly the codes/alphas/carry the install will write, with the same layout --
        it IS the value the next read recomputes. Recording it here lets the install
        listener seed the cache. A triple offered two DIFFERENT checksums is poisoned and
        never seeded.

        ``confirmed`` marks a record taken from an artifact that was actually DECODED for
        installation (`prepare_artifact`), whose payload the decoder verified against this
        very checksum. Only a confirmed record may seed (Review round 2, P1): an artifact
        this owner merely ISSUED is not necessarily the one that installs at its version
        -- a canonical artifact from the promotion machine or a peer can land at the same
        (key, base, scale), and seeding from the abandoned one would hand the cache a
        checksum for bytes the bank does not hold."""
        with _seed_lock(self):
            self._note_issued_state_checksum_locked(
                key, int(base_version), int(scale_version), str(checksum), bool(confirmed)
            )

    def _note_issued_state_checksum_locked(
        self, key, base_version: int, scale_version: int, checksum: str, confirmed: bool
    ) -> None:
        """`_note_issued_state_checksum`'s body, under `_checksum_seed_lock`.

        The read-modify-write MUST be atomic (Review round 5, P1): two prepare workers
        claiming one `(key, base, scale)` with different artifacts could both see an
        empty slot, and the later write would replace the first claim instead of
        poisoning it -- the exact mis-seed the poison rule exists to prevent."""
        issued = getattr(self, "_artifact_state_checksums", None)
        if issued is None:
            issued = self._artifact_state_checksums = {}
        ring = issued.get(key)
        if ring is None:
            ring = issued[key] = {}
        slot = (int(base_version), int(scale_version))
        held = ring.get(slot, _UNSET)
        if held is None:
            return                          # already poisoned: never seed this triple
        if held is _UNSET:
            ring[slot] = (str(checksum), bool(confirmed))
            # Bounded PER KEY, and the eviction takes the LOWEST version. A flat
            # ledger with a global cap could FORGET a triple and then let a second,
            # different artifact record it clean, so an install still in flight for
            # the first one would be seeded from the second (Review round 3, P1).
            # Evicting the lowest version cannot do that: an install that far behind
            # this key's newest prepare can no longer commit (a patch checks the live
            # base, a keyframe only jumps forward).
            while len(ring) > _ISSUED_SLOTS_PER_KEY:
                ring.pop(min(ring))
            return
        if held[0] != str(checksum):
            # Two artifacts claim the same (key, base, scale) with different bytes -- an
            # issued-but-abandoned artifact and the canonical one that actually installs,
            # say (Review round 2, P1). The cache must not be seeded from either: poison
            # the triple for the life of the entry.
            ring[slot] = None
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            _stats["authoritative_read_seed_conflicts"] = (
                _stats.get("authoritative_read_seed_conflicts", 0.0) + 1.0
            )
            return
        if confirmed and not held[1]:
            ring[slot] = (held[0], True)

    @torch.no_grad()
    def terminal_owner_master_artifact(self, key: ExpertStateKey, *, completed_step: int) -> ExpertStateArtifact:
        """Quantize the stopped owner's latest masters without inventing a cohort.

        Terminal inference export only. No optimizer step, peer contribution,
        adapter ACK or restart is synthesized. Repeated calls return the same
        immutable artifact, including after an enqueue failure.
        """
        runtime_index, expert_id, runtime = self._runtime_for(key)
        item = _FoldItem(runtime_index, expert_id)
        if self.coordinator._owner(item) != self.composer_id:
            raise ValueError("terminal master publication requires the active owner")
        cache = getattr(self, "_terminal_master_artifacts", None)
        if cache is None:
            cache = self._terminal_master_artifacts = {}
        from mesh.runtime.active_assignment import writer_term_for_expert
        current_term = writer_term_for_expert(key.expert_id, self.world_size, layer_index=key.layer_index)
        if key in cache:
            step, artifact = cache[key]
            if int(artifact.manifest.writer_term) > current_term:
                raise RuntimeError("terminal master writer term regressed")
            if int(artifact.manifest.writer_term) == current_term:
                if step != int(completed_step):
                    raise RuntimeError("terminal master publication cannot cross training steps")
                return artifact
            # Same process re-adopted this key under a new fenced term. Its
            # staged masters/base may differ; the old artifact cannot recur.
            del cache[key]
        if key in getattr(self, "_restart_epoch_pins", {}):
            raise RuntimeError("terminal master publication during unfinished restart")
        if self.fold_in_progress(key):
            raise FoldInProgress(
                f"terminal master for {key.wire_key} deferred: owner fold in progress"
            )
        self.coordinator._fence_owner_masters()
        state = runtime.state
        lid = state.lid_of[expert_id]
        masters = [state.masters_up[lid], state.masters_dn[lid]]
        if runtime.has_gate:
            masters.append(state.masters_gate[lid])
        # r37 A5: one stacked device read for the two or three masters, not one each.
        if not all(finite_flags(masters)):
            raise ValueError("nonfinite terminal owner master")
        previous = self.read_authoritative_state(runtime_index=runtime_index, expert_id=expert_id)
        codes, alpha_values, _ = self.coordinator._requantize_item(
            item, permit_scale_update=True, previous_codes=previous.codes,
        )
        carry, _ = self.coordinator._canonical_carry_row(item, codes, alpha_values)
        new_alphas = _flatten_alphas(alpha_values, device=previous.alphas.device, row_scales=runtime.scale_rows is not None)
        with self._issue_lock:
            version = max(previous.base_version, self._mint_floor(key)) + 1
            scale_version = max(previous.scale_version, self.issued_scale_floor(key)) + int(bool(torch.any(new_alphas != previous.alphas)))
            artifact = self.create_artifact(previous,
                new_codes=torch.cat(tuple(code.reshape(-1) for code in codes)),
                new_alphas=new_alphas, new_carry=carry, new_version=version,
                new_scale_version=scale_version,
                contribution_sequences=torch.full((self.world_size,), -1, dtype=torch.int64),
                source_step=int(completed_step), activation_step=int(completed_step),
                update_id=f"terminal-master:{int(completed_step)}:{version}", kind="keyframe",
                **self._noop_restart_watermark(key, previous.base_version))
        cache[key] = (int(completed_step), artifact)
        self._lineage_append(key, previous.base_version, previous.checksum)
        return artifact

    @torch.no_grad()
    def abandon_pending_fold(self, key: ExpertStateKey) -> None:
        """Lineage reset: the fold artifact pending for ``key`` (if any) is
        superseded by the reset keyframe; drop its fences and reservation."""
        with self._issue_lock:
            self._folds_in_progress.pop(key, None)
            # start023 row 78: the abandoned fold may already be PUBLISHED (a
            # relay row learners installed). Its number stays burned: the reset
            # keyframe must claim above it, or the fleet forks at one version
            # (same-version content conflicts on every receiver, 15:10Z).
            for burned in (
                self._reserved_versions.pop(key, None),
                self._pending_fold_versions.pop(key, None),
            ):
                if burned is not None:
                    if isinstance(burned, (tuple, list)):   # (version, monotonic)
                        burned = burned[0]
                    try:
                        self._note_issued(key, int(burned))
                    except Exception:  # noqa: BLE001 - bookkeeping only
                        pass

    def lineage_epoch(self, key: ExpertStateKey) -> int:
        return int(self._lineage_epochs.get(key, 0))

    def encode_keyframe(
        self,
        wire_key: str,
        *,
        lineage_reset: bool = False,
        reason: str = "",
        force: bool = False,
        version_floor: int | None = None,
        lineage_floor: int | None = None,
        require_self_stage: bool = False,
    ) -> ExpertStateArtifact:
        """Full-state repair keyframe at a NEW version (a versioned no-op fold).

        ``lineage_reset=True`` (2026-09-09): the keyframe carries a BUMPED
        lineage epoch and a forced head restart at its version, so every
        receiver adopts it unconditionally (discarding pending evidence,
        poison/repair debt and its adapter/EF/anchor state for the key) and
        re-anchors there; ``reason`` tags the update id. Resets ignore the
        fold-in-progress/pending-activation fence (``force``) -- the pending
        fold artifact is superseded.

        A consumer whose patch chain broke (missed artifact, restart) cannot
        apply any further patches; a keyframe re-roots the chain via the
        allow_version_jump activation path. Content is the CURRENT
        authoritative state -- nothing is recomputed.

        Minting rule (51f2 fork postmortem, 2026-09-03): the keyframe claims
        ``base_version + 1`` (never the current version). The old rule
        re-minted the CURRENT version with whatever bytes this owner held at
        encode time; after a checkpoint resume (owner rows are rebuilt from
        FP32 masters) or any drift between the original publication and the
        repair, those bytes differed from what consumers already held at
        that version. Delivery is not universal, so the fleet split into
        replica groups holding different bytes at ONE (base, scale) -- 3,505
        of 4,096 keys at the step-1600 commit -- and every "repair" widened
        the split. A fresh version can never collide with a prior
        publication: consumers at v jump forward, consumers that already
        hold the same bytes install an identical row under a new number,
        and the join-pack assembler's same-version fork detector stays
        meaningful. Promotion floors remain LOWER BOUNDS on both versions;
        scale_version is unchanged unless its floor applies.

        The OWNER advances too, synchronously, exactly the fields a fold
        install commits (runtime.base_versions/scale_versions), plus the
        lineage ring a fold records so in-flight evidence against the old
        base still re-anchors; the self-delivery sink hands the artifact to
        this owner's own receiver so its staged tail follows.
        """
        key = next(
            (k for k in self._locations if k.wire_key == wire_key), None
        )
        if key is None:
            raise ValueError(f"unknown wire key {wire_key!r}")
        if key in (getattr(self, "_restart_epoch_pins", None) or {}):
            # A coordinated restart for this key is mid-retry (round-6
            # H2): a bump now would advertise a watermark below the pending
            # boundary and let a lagging consumer jump past it.
            raise RuntimeError(
                f"repair keyframe refused for {wire_key}: coordinated "
                "restart pending retry"
            )
        if lineage_reset:
            force = True
        if force:
            self.abandon_pending_fold(key)
        elif self.fold_in_progress(key):
            # start022 fork postmortem: a fold for this key is between its
            # version reservation and its self-stage; minting now would
            # re-label the PRE-fold bytes at the fold's version. The pump
            # treats this as a transient encode failure and retries.
            raise FoldInProgress(
                f"repair keyframe deferred for {wire_key}: owner fold in progress"
            )
        runtime_index, expert_id, runtime = self._runtime_for(key)
        # Verification purpose (r37 integration review): the repair re-roots the
        # fleet's chain from this checksum and copies it onto the minted version, so
        # it is hashed from the bank, never served from the cache.
        current = self.read_authoritative_state(
            runtime_index=runtime_index,
            expert_id=expert_id,
            force_checksum=True,
        )
        sequences = torch.full((self.world_size,), -1, dtype=torch.int64)
        # Promotion floor (C=80 elastic owners): a promoted owner's local
        # versions start at v0 while consumers already hold v_k; keyframe
        # installs only jump FORWARD, so the repair keyframe must claim
        # ABOVE the floor the wrapper derives from the join step (versions
        # advance <=1 per fold). The floor is the highest version any
        # consumer may already hold; minting AT it would collide with a
        # consumer that holds it with other bytes (refused under the
        # same-version rule, Review 51f2 review #4), so the mint is strictly
        # greater: max(current + 1, floor + 1). Unset floor (0) is inert.
        with self._issue_lock:
            _version_floor = int(
                os.environ.get("MESH_FEDERATED_RELORA_PROMOTE_VERSION_FLOOR", "0")
            )
            # Above the LIVE version AND above every version this owner ever
            # issued (a pending fold artifact, or one lost to a deadline save
            # and restored via the watermark): a repair can never re-mint a
            # number the fleet may already hold with other bytes.
            new_version = max(
                max(int(current.base_version), self._mint_floor(key)) + 1,
                _version_floor + 1 if _version_floor > 0 else 0,
                # Review round-9 P1: above whatever the owner's OWN receiver
                # holds or has staged (received state can sit above the
                # bridge's counters), else the self-stage is refused.
                (int(version_floor) + 1) if version_floor is not None else 0,
            )
            # SAME mechanism for scale_version (OWNER_PROMOTE runbook blocker
            # 3): the keyframe install path requires next_scale >= current_scale
            # even under allow_version_jump (federated_relora._install:
            # macro-EMA consumers refuse a scale downgrade), so a promoted owner
            # whose pack-loaded scale sits below versions the dead owner
            # published after the pack's cut would have EVERY promotion
            # keyframe rejected. The wrapper floors it exactly like base. No
            # bump here: alphas did not change.
            new_scale_version = max(
                int(current.scale_version),
                # Issued-scale watermark (Review 51f2 r3 #3): a consumer that
                # installed a pending alpha-changing fold sits at s+1 and
                # refuses a keyframe at s (scale never decreases on install).
                self.issued_scale_floor(key),
                int(
                    os.environ.get(
                        "MESH_FEDERATED_RELORA_PROMOTE_SCALE_FLOOR", "0"
                    )
                ),
            )
            _reset_epoch = max(
                int(self._lineage_epochs.get(key, 0)),
                int(lineage_floor) if lineage_floor is not None else 0,
            ) + 1
            # start023 row 76: remember that THIS version is a keyframe (not a fold)
            # so the pump can refuse to mint head+1 while the head itself is an
            # undelivered repair (version inflation starved quorum on n9-n15).
            _kf = getattr(self, '_keyframe_versions', None)
            if _kf is None:
                _kf = self._keyframe_versions = {}
            _kf[key] = int(new_version)
            artifact = self.create_artifact(
                current,
                new_codes=current.codes,
                new_alphas=current.alphas,
                new_carry=current.carry,
                new_version=new_version,
                new_scale_version=new_scale_version,
                contribution_sequences=sequences,
                source_step=0,
                activation_step=0,
                update_id=(
                    # Time component (Review round-2 #4): identical (run, epoch,
                    # key, version) repairs across two rollbacks must not alias
                    # at relay dedup -- the first copy's mailbox row is already
                    # consumed, and a deduped reoffer would never be reinserted.
                    f"repair-{self.composer_id}-{wire_key}-v{new_version}"
                    f"-t{int(time.time())}"
                    if not lineage_reset
                    else f"lineage-{_reset_epoch}-{reason or 'auto'}-{self.composer_id}"
                    f"-{wire_key}-v{new_version}-t{int(time.time())}"
                ),
                kind="keyframe",
                lineage_epoch=_reset_epoch if lineage_reset else None,
                # The bump never introduces a ReLoRA restart boundary: nothing
                # was merged, so heads must survive. The boundary at/below the
                # CURRENT version is what the old same-version frame carried;
                # missed-boundary healing (watermark) is unchanged, and if the
                # bumped version is itself a boundary the next real fold's
                # artifact (boundary at/below ITS version) executes it on every
                # node at that install.
                # The applied watermark, exact (round-5 M3): a consumer healing
                # through this frame executes exactly what the owner executed
                # (cadence floor when the ledger's provenance is unknown).
                # A lineage RESET instead forces the head restart at its own
                # version on every receiver (adapter/EF/anchor state dies).
                **(
                    # Exact watermark AT this version (a cadence-floored
                    # boundary would be 0 when restart_every is off).
                    {"restart_after_apply": True, "restart_watermark_exact": int(new_version)}
                    if lineage_reset
                    else self._noop_restart_watermark(current.key, int(current.base_version))
                ),
            )
            if lineage_reset:
                self._lineage_epochs[key] = int(_reset_epoch)
                self._count_stat("lineage_resets_minted")
            # --- owner-side advance: the same fields commit_code_install writes
            # for a fold (federated_relora.py commit_code_install), applied here
            # because the CONTENT is unchanged -- there is nothing to install,
            # only the version label moves. Every later fold on this owner
            # reads the new version, so no patch can ever target the version
            # this keyframe claims; evidence captured from now on stamps it.
            runtime.base_versions[expert_id] = int(new_version)
            runtime.scale_versions[expert_id] = int(new_scale_version)
            # Lineage ring, exactly as the fold records it: evidence rows still
            # in flight against the superseded base re-anchor into the next fold
            # (content-identical, so the re-anchor is exact). One entry per
            # version; a conflicting entry is refused, never duplicated.
            self._lineage_append(
                key, int(current.base_version), str(current.checksum)
            )
            # The state checksum does not include base_version, so with an
            # unchanged scale the new (key, base, scale) row hashes to exactly
            # the string just read; seed the cache and skip a 170 ms D2H recompute
            # per key on the next read (resume pumps 64 keys per owner).
            if int(new_scale_version) == int(current.scale_version):
                _cache = getattr(self, "_checksum_cache", None)
                if _cache is None:
                    _cache = self._checksum_cache = {}
                _cache[(key, int(new_version), int(new_scale_version))] = str(
                    current.checksum
                )
                self._carry_checksum_provenance(
                    key,
                    (int(current.base_version), int(current.scale_version)),
                    (int(new_version), int(new_scale_version)),
                )
            _stats = getattr(self, "_prepare_stats", None)
            if _stats is None:
                _stats = self._prepare_stats = {}
            _stats["repair_keyframes_minted"] = (
                _stats.get("repair_keyframes_minted", 0.0) + 1.0
            )
        sink = getattr(self, "owner_keyframe_sink", None)
        if sink is not None:
            # Self-delivery: the owner's receiver stages the keyframe like a
            # fold artifact (tail -> new version), activates it as a no-op
            # content install, and the owner's next patch chains cleanly.
            # A refusal here (receiver ahead of the coordinator, or a
            # duplicate identity) leaves the receiver's tail behind the
            # coordinator: loud + counted; the next accepted root heals it
            # (a keyframe above the receiver's active version re-roots).
            if sink(artifact) is False:
                refused = _stats.get("owner_keyframe_self_stage_refused", 0.0) + 1.0
                _stats["owner_keyframe_self_stage_refused"] = refused
                if refused <= 16.0 or refused % 100.0 == 0.0:
                    print(
                        "[federated-relora] owner receiver REFUSED its own "
                        f"repair keyframe for {wire_key} v{int(new_version)} "
                        f"(total {int(refused)}); coordinator advanced, "
                        "receiver tail did not -- next root re-roots it",
                        flush=True,
                    )
                if require_self_stage:
                    # A lineage reset the owner itself did not accept is not
                    # a reset (Review round-9 P1): the caller keeps its fence
                    # and retries with the receiver's floors.
                    raise OwnerSelfStageRefused(
                        f"{wire_key} v{int(new_version)} refused by the owner's receiver"
                    )
        return artifact

    # ---- B5 live trigger: promotion targets + per-key ledgers -----------

    def wire_key_for(self, runtime_index: int, expert_id: int) -> str:
        """Wire key of one (runtime, expert) pair in this bridge's namespace."""
        runtime = self.coordinator.runtimes[int(runtime_index)]
        return ExpertStateKey(runtime.layer_ordinal, int(expert_id)).wire_key

    def wire_index(self) -> dict[str, tuple[ExpertStateKey, int, int]]:
        """WP8: {wire_key: (key, runtime_index, expert_id)} for every key of
        this bridge, built in one pass (``key_for_wire`` is a linear scan per
        call, which made the promotion attestation quadratic in the key
        count). A fresh dict per call: nothing to invalidate."""
        return {
            key.wire_key: (key, int(location[0]), int(location[1]))
            for key, location in self._locations.items()
        }

    def key_for_wire(self, wire_key: str) -> ExpertStateKey:
        key = next((k for k in self._locations if k.wire_key == wire_key), None)
        if key is None:
            raise ValueError(f"unknown wire key {wire_key!r}")
        return key

    @torch.no_grad()
    def install_promotion_targets(
        self, wire_key: str, *, target_base: int, target_scale: int
    ) -> dict:
        """Step 4-6 LOCAL install of a promotion's (base, scale) floors for
        one key on the candidate, BEFORE any publication (arch review risk
        #7): the same fields the repair keyframe mint advances — versions,
        the re-anchor lineage ring and the checksum cache seed. Returns
        the snapshot ``revert_promotion_targets`` restores on a pre-CAS
        abort (the machine's 'staging discarded, old map untouched').
        Content is untouched: promotion preserves codes/alphas/carry
        byte-exactly, so the checksum carries over."""
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.wire.status import DynError, DynStatus

        if isinstance(active_assignment(), BlockAssignment):
            raise DynError(DynStatus.REFUSED_BINDING, "block failover installs exact committed version floors")
        key = self.key_for_wire(wire_key)
        runtime_index, expert_id, runtime = self._runtime_for(key)
        # Verification purpose: the staging gate asserts the local bank equals the
        # canonical tuple, and copies this checksum onto the promoted version.
        current = self.read_authoritative_state(
            runtime_index=runtime_index, expert_id=expert_id, force_checksum=True
        )
        snapshot = {
            "wire_key": str(wire_key),
            "base_version": int(current.base_version),
            "scale_version": int(current.scale_version),
            "checksum": str(current.checksum),
            "issued_version": int(self._issued_versions.get(key, -1)),
            "issued_scale": int(self._issued_scales.get(key, -1)),
            "lineage_len": len(self._base_lineage.get(key, [])),
        }
        if int(target_base) <= int(current.base_version):
            raise ValueError(
                f"promotion target base {target_base} for {wire_key} is not "
                f"above the resident base {current.base_version}"
            )
        if int(target_scale) < int(current.scale_version):
            raise ValueError(
                f"promotion target scale {target_scale} for {wire_key} is "
                f"below the resident scale {current.scale_version}"
            )
        runtime.base_versions[expert_id] = int(target_base)
        runtime.scale_versions[expert_id] = int(target_scale)
        self._lineage_append(
            key, int(current.base_version), str(current.checksum)
        )
        if int(target_scale) == int(current.scale_version):
            _cache = getattr(self, "_checksum_cache", None)
            if _cache is None:
                _cache = self._checksum_cache = {}
            _cache[(key, int(target_base), int(target_scale))] = str(
                current.checksum
            )
            self._carry_checksum_provenance(
                key,
                (int(current.base_version), int(current.scale_version)),
                (int(target_base), int(target_scale)),
            )
        self._note_issued(key, int(target_base), int(target_scale))
        return snapshot

    @torch.no_grad()
    def revert_promotion_targets(self, snapshot: dict) -> None:
        """Undo ``install_promotion_targets`` (pre-CAS abort only)."""
        key = self.key_for_wire(str(snapshot["wire_key"]))
        _ri, expert_id, runtime = self._runtime_for(key)
        runtime.base_versions[expert_id] = int(snapshot["base_version"])
        runtime.scale_versions[expert_id] = int(snapshot["scale_version"])
        ring = self._base_lineage.get(key)
        if ring is not None:
            del ring[int(snapshot["lineage_len"]):]
        for ledger, field in (
            (self._issued_versions, "issued_version"),
            (self._issued_scales, "issued_scale"),
        ):
            previous = int(snapshot[field])
            if previous < 0:
                ledger.pop(key, None)
            else:
                ledger[key] = previous
        _stale = (
            lambda k: k[0] == key and int(k[1]) > int(snapshot["base_version"])
        )
        _cache = getattr(self, "_checksum_cache", None)
        if _cache is not None:
            _cache = {k: v for k, v in _cache.items() if not _stale(k)}
            self._checksum_cache = _cache
        # r37 A5: the seed ledger and the provisional set follow the cache back, or a
        # re-mint at the reverted number would be seeded from the abandoned artifact.
        with _seed_lock(self):
            _issued = getattr(self, "_artifact_state_checksums", None)
            if _issued:
                _ring = _issued.get(key)
                if _ring is not None:
                    for _slot in tuple(_ring):
                        if int(_slot[0]) > int(snapshot["base_version"]):
                            # poisoned, not dropped (Review round 4, P1)
                            _ring[_slot] = None
            _seeded = getattr(self, "_checksum_seeded", None)
            if _seeded:
                self._checksum_seeded = {k for k in _seeded if not _stale(k)}
            _pending = getattr(self, "_checksum_seed_pending", None)
            if _pending:
                self._checksum_seed_pending = {
                    k: v for k, v in _pending.items() if not _stale(k)
                }

    def reset_promotion_key_ledgers(self, wire_keys) -> frozenset:
        """Forced head-generation reset, bridge half (REQUIRED_RESET_DOMAINS):
        the per-key consumed-sequence ledger restarts (every contributor's
        next row is fresh under the new writer term) and the factor-wire
        error feedback for the key is dropped (pre-term residuals must not
        replay into the new head generation). Returns the domains cleared."""
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.wire.status import DynError, DynStatus

        if isinstance(active_assignment(), BlockAssignment):
            raise DynError(DynStatus.REFUSED_BINDING, "block failover preserves committed consumed vectors")
        cleared = set()
        for wire_key in wire_keys:
            key = self.key_for_wire(str(wire_key))
            lane = getattr(self, "restart_drain_lane", None)
            record = fleet_clock(self._runtime_for(key)[2]).restart_drains.get(key.expert_id)
            if record is not None and record["phase"] != "RESEEDED" and lane is None:
                # A checkpoint from a drain-ON run resumed with the lane OFF:
                # the record cannot be resolved here; say so once and treat
                # it as closed rather than wedging every promotion.
                print(f"relora_restart_drain_ignored={{\"key\": \"{wire_key}\", \"phase\": \"{record['phase']}\", "
                      f"\"epoch\": {record['epoch']}, \"reason\": \"lane_off\"}}", flush=True)
                fleet_clock(self._runtime_for(key)[2]).restart_drains.pop(key.expert_id, None)
            if lane is not None and not lane.resolve_promotion(key):
                raise RuntimeError(f"promotion awaits retiring epoch drain for {wire_key}")
            runtime_index, expert_id, runtime = self._runtime_for(key)
            seq = self._consumed_evidence_sequences.get(key)
            if seq is not None:
                seq.fill_(-1)
            self._owner_intake.pop(key, None)
            cleared.add("consumed_sequences")
            residual = getattr(runtime, "factor_wire_residual", None)
            if residual is not None:
                residual[int(expert_id)].zero_()
            cleared.add("error_feedback")
        return frozenset(cleared)

    @torch.no_grad()
    def encode_promotion_keyframe(self, spec) -> ExpertStateArtifact:
        """B5 step-6 keyframe: cut-bound, per-key explicit targets.

        ``spec`` is a mesh.runtime.promotion.PromotionKeyframeSpec. Unlike
        the legacy repair path (scalar env version floor — arch review
        flagged it), every field is explicit: target base/scale from the
        canonical selection, the NEW writer term, the actual source
        composer/step, and the forced restart watermark. The content is
        the CURRENT authoritative state, which the promotion machine has
        already verified equals the canonical tuple and was installed
        locally at the targets BEFORE this publication (staging gate).
        """
        key = next(
            (k for k in self._locations if k.wire_key == spec.key), None
        )
        if key is None:
            raise ValueError(f"unknown wire key {spec.key!r}")
        runtime_index, expert_id, _runtime = self._runtime_for(key)
        # Verification purpose: publication is gated on the local bank matching the
        # canonical tuple.
        current = self.read_authoritative_state(
            runtime_index=runtime_index,
            expert_id=expert_id,
            force_checksum=True,
        )
        if int(current.base_version) != int(spec.target_base) or int(
            current.scale_version
        ) != int(spec.target_scale):
            # The staging gate installs base AND scale floors locally
            # before publication; publishing anything else would emit
            # content the candidate does not run (risk #7).
            raise ValueError(
                f"promotion keyframe for {spec.key}: local state "
                f"({current.base_version},{current.scale_version}) != "
                f"targets ({spec.target_base},{spec.target_scale}); "
                "local install must precede publication"
            )
        sequences = torch.full((self.world_size,), -1, dtype=torch.int64)
        encoded = encode_federated_expert_state(
            current.codes,
            current.codes,
            current.alphas,
            current.carry,
            kind="keyframe",
            base_version=-1,
            new_version=int(spec.target_base),
            scale_version=int(spec.target_scale),
            scale_rows=_runtime.scale_rows,
            contribution_sequences=sequences,
            restart_after_apply=True,
        )
        artifact = ExpertStateArtifact.create(
            run_id=self.run_id,
            membership_epoch=self.membership_epoch,
            key=key,
            kind="keyframe",
            codec=_CODEC,
            base_version=-1,
            new_version=int(spec.target_base),
            update_id=(
                f"promote-{spec.source_composer}-{spec.key}"
                f"-t{int(spec.writer_term)}-b{int(spec.target_base)}"
            ),
            source_step=int(spec.source_step),
            activation_step=max(int(spec.source_step), 0),
            base_checksum="",
            new_checksum=encoded.state_checksum,
            payload=encoded.payload,
            # Forced restart: every consumer's adapter head dies at
            # install (exactly-once via the receiver watermark).
            last_restart_version=int(spec.target_base),
            restart_rewarm_steps=self._restart_rewarm_length(key, int(spec.target_base)),
            fold_cadence=policy_state(self.coordinator).state_dict() if policy_state(self.coordinator) else None,
            fleet_fold_clock=publication_clock(self._runtime_for(key)[2], key.expert_id, restart=True),
            writer_term=int(spec.writer_term),
        )
        self._note_issued(key, int(spec.target_base), int(spec.target_scale))
        if artifact.manifest.restart_rewarm_steps:
            self._restart_rewarm_windows[key] = (int(spec.target_base), artifact.manifest.restart_rewarm_steps)
        return artifact

    def _admit_cohort_legacy(self, ctx: "_AdmitContext"):
        """PRE-r37 inline admission, moved here VERBATIM as the compatibility path.

        `MESH_FEDERATED_RELORA_FOLD_ADMIT_SPLIT=0` selects it; the r37 differential test
        (tests/test_r37_admit_classification.py) drives both paths over the same randomized
        cohorts and asserts decision-identical behaviour. Returns None to refuse the fold.
        """
        import os as _os_adm

        key = ctx.key
        evidence = ctx.evidence
        runtime_index = ctx.runtime_index
        expert_id = ctx.expert_id
        runtime = ctx.runtime
        item = ctx.item
        owner = ctx.owner
        previous = ctx.previous
        quorum = ctx.quorum
        required_ids = ctx.required_ids
        require_checksum = ctx.require_checksum
        device = ctx.device
        zero_row = ctx.zero_row
        stored_anchor_rows = ctx.stored_anchor_rows
        by_composer: dict[int, FederatedHeadEvidence] = {}
        checksum_rejects = 0
        # Cohort-release contract (round-4 #2): the controller's take() was
        # destructive, so when exclusions sink the cohort below quorum it
        # must know WHICH rows were poison to re-offer the healthy rest.
        self.last_cohort_checksum_shortfall = False
        self.last_cohort_incomplete = False
        self.last_checksum_rejected_composers: set[int] = set()
        # PARTICIPANT ids of every checksum-rejected row (a node row's slot
        # composer is not its only member): the controller's fork detector
        # decides owner-vs-learner per participant, never per slot.
        self.last_checksum_rejected_participants: set[int] = set()
        def _note_checksum_reject(rejected_manifest) -> None:
            self.last_checksum_rejected_composers.add(
                int(rejected_manifest.composer_id)
            )
            parts = rejected_manifest.participants
            if parts:
                self.last_checksum_rejected_participants.update(
                    int(p) for p in parts
                )
            else:
                self.last_checksum_rejected_participants.add(
                    int(rejected_manifest.composer_id)
                )
        # Aggregate (node) rows dropped for PARTICIPANT anchor desync. Such a
        # row is terminally undecodable: its members' references cannot be
        # un-mixed, so re-offering it to the inbox makes every retry drop it
        # again and abort -- an infinite loop in which no state artifact is
        # ever produced and the pending -2 refusals can never reach their
        # senders (Review review 3, blocker 4). Identities, not composer ids:
        # the aggregate's slot composer is NOT the desynced participant.
        self.last_desync_rejected_rows: set[str] = set()
        # ASYNC_EXPERT_LANE_V2 §2.1: rows against a recent superseded base
        # re-anchor into this fold instead of dying. The version check used
        # to be a hard raise; under async pacing "arrived one fold late" is
        # the COMMON case, and dropping it was the direct cause of the
        # un-landed adapter mass / surr-real gap (3-5k QUALITY-LOSS drops
        # per run, 2026-08-17).
        reanchor_limit = self.reanchor_lag_limit(key)
        lineage = self._base_lineage.get(key, [])
        current_version = int(runtime.base_versions[expert_id])
        fold_policy = policy_state(self.coordinator)
        for artifact in evidence:
            if artifact is None:
                continue
            manifest = artifact.manifest
            capture_policy_ok = (
                manifest.fold_policy_version <= policy_version(self.coordinator)
                and fold_policy.accepts_capture(manifest.fold_policy_version, manifest.fleet_capture_tokens)
                if fold_policy is not None else manifest.fold_policy_version == 0
            )
            if not capture_policy_ok:
                self.last_desync_rejected_rows.add(str(manifest.idempotency_key))
                continue
            if (
                manifest.run_id != self.run_id
                or manifest.membership_epoch != self.membership_epoch
                or manifest.key != key
                or manifest.factor_width != self.coordinator.factor_width
            ):
                raise RuntimeError("incompatible or stale federated head evidence")
            _floor = int(self._restart_applied_versions.get(key, 0))
            if _floor and int(manifest.base_version) < _floor:
                # EVIDENCE FLOOR (Review restart review, Q2): this row was
                # captured against a head generation that a ReLoRA restart
                # retired. With the owner anchor popped, consuming it would
                # replay the dead head. The lineage clear at restart already
                # blocks the re-anchor path; this is the explicit, durable
                # rule. Terminal by identity so the abort-restore machinery
                # never resurrects it.
                try:
                    self.last_desync_rejected_rows.add(
                        str(manifest.idempotency_key)
                    )
                except Exception:  # noqa: BLE001
                    pass
                # Owner coverage (Review r2 #1 / r3 #2): a floor row is a
                # non-fork terminal drop ONLY if its base content agrees
                # with the lineage it claims. A row that predates the
                # restart AND disagrees with that base is a fork that also
                # happens to be dead -- record the checksum reject so the
                # fork takes precedence over every exemption and strikes.
                # Every checksum the ring holds for that version (a restart
                # clears the ring, so this is usually empty and the row is
                # simply dead evidence; when the ring DOES know the base,
                # a stamp matching none of its candidates is a fork).
                _floor_candidates = {
                    str(checksum)
                    for version, checksum in lineage
                    if int(version) == int(manifest.base_version)
                }
                if (
                    require_checksum
                    and _floor_candidates
                    and str(manifest.base_checksum) not in _floor_candidates
                ):
                    checksum_rejects += 1
                    _note_checksum_reject(manifest)
                    self.evidence_base_checksum_rejects = (
                        getattr(self, "evidence_base_checksum_rejects", 0) + 1
                    )
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["restart_floor_rows_dropped"] = (
                    self._wire_stats.get("restart_floor_rows_dropped", 0.0)
                    + 1.0
                )
                continue
            row_lag = current_version - int(manifest.base_version)
            if (
                row_lag > 0
                and manifest.base_checksum
                and str(manifest.base_checksum) == str(previous.checksum)
            ):
                # start023 ledger row 80: repair/reset keyframes re-label the
                # SAME bytes at new versions (row 76), so a row captured against
                # any of those versions was captured against the CURRENT
                # content. Admit it as current instead of a beyond-ring strike:
                # each strike minted the next keyframe, moved the ring again and
                # starved quorum (436 mints vs 46 folds on one owner rank).
                self.evidence_content_identical_admitted = (
                    getattr(self, "evidence_content_identical_admitted", 0) + 1
                )
                self._count_stat("evidence_content_identical_admitted")
                row_lag = 0
            if row_lag != 0:
                # Unambiguous ring lookup (Review 51f2 r2 #3): exactly one
                # checksum per version or the row is treated as out of ring.
                lineage_checksum = self._lineage_lookup(
                    key, int(manifest.base_version)
                )
                in_ring = (
                    0 < row_lag <= reanchor_limit
                    and lineage_checksum is not None
                )
                # Every checksum the ring holds for that version. An
                # AMBIGUOUS version (two candidates after a re-issue) makes
                # the row unverifiable ONLY if its stamp matches one of the
                # candidates; a stamp matching none of them -- or no stamp
                # under strict checksums -- is a proven fork whatever the
                # ambiguity (Review 51f2 r4 #1), and must be rejected like
                # any wrong-base row instead of evicted as unverifiable.
                _ring_candidates = {
                    str(checksum)
                    for version, checksum in lineage
                    if int(version) == int(manifest.base_version)
                }
                if (
                    0 < row_lag <= reanchor_limit
                    and require_checksum
                    and _ring_candidates
                    and (
                        not manifest.base_checksum
                        or str(manifest.base_checksum) not in _ring_candidates
                    )
                ):
                    # In-ring row whose base CONTENT does not match the
                    # lineage: the sender's bank forked from that base (or
                    # the row is unstamped under strict checksums). This is
                    # the same wrong-base condition the current-version
                    # branch below rejects, and it must be classified the
                    # same way: a CHECKSUM reject whose composer the
                    # controller evicts on an abort. Filing it under the
                    # plain lag exclusion (51f2, 2026-09-03) left it
                    # non-terminal: the controller restored it on every
                    # abort, the trigger counted it toward the bar every
                    # time, and a DEAD sender's forked row wedged the key
                    # forever (fold aborts -> version never advances -> the
                    # row never leaves the ring).
                    checksum_rejects += 1
                    _note_checksum_reject(manifest)
                    count = (
                        getattr(self, "evidence_base_checksum_rejects", 0) + 1
                    )
                    self.evidence_base_checksum_rejects = count
                    if count <= 8 or count % 100 == 0:
                        print(
                            "[wrong-base-evidence] rejected contribution "
                            f"from composer {manifest.composer_id} for "
                            f"{key.wire_key} at v{manifest.base_version} "
                            f"(lag {row_lag}): sender base checksum "
                            f"{str(manifest.base_checksum)[:12] or '<unstamped>'}"
                            " != lineage "
                            f"{'/'.join(c[:12] for c in sorted(_ring_candidates))} "
                            f"(total {count})",
                            flush=True,
                        )
                    continue
                if not in_ring:
                    # Future-versioned, beyond the ring, or from before a
                    # resume (empty ring). Exclude -- never raise: the
                    # sender's sequence-addressed anchor machinery re-ships
                    # the mass or heals with an absolute resync next window.
                    # TERMINAL by identity: a row that reaches the commit
                    # outside the ring (a live sender's beyond-ring rows
                    # are HELD upstream and never taken) is one whose base
                    # the lineage cannot vouch for -- ambiguous after a
                    # version re-issue, or pre-resume. It is unverifiable,
                    # not a proven fork: evict it so the sender's next
                    # capture (against the CURRENT base, fully checksum-
                    # verified) replaces it, and let owner coverage treat
                    # it as a non-fork drop rather than restore-and-block
                    # on it forever (Review 51f2 r3 #4).
                    try:
                        self.last_desync_rejected_rows.add(
                            str(manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    count = getattr(self, "evidence_lag_rejected", 0) + 1
                    self.evidence_lag_rejected = count
                    # Repair-debt closure for the backbone lane (Review 51f2
                    # r3 #2): a consumer sitting in repair_required keeps
                    # capturing against its frozen base; once that base
                    # leaves the ring its rows land HERE, never as a
                    # wrong-base shortfall, so nothing else would ever mint
                    # the strictly higher root it waits for. After N
                    # beyond-ring exclusions for one key, request a fenced
                    # bumped repair (dedup'd by the controller); a genuine
                    # laggard costs one keyframe per N exclusions.
                    _lag_strikes = getattr(self, "_lag_repair_strikes", None)
                    if _lag_strikes is None:
                        _lag_strikes = self._lag_repair_strikes = {}
                    _lag_strikes[key] = _lag_strikes.get(key, 0) + 1
                    _lag_threshold = max(
                        1,
                        int(
                            _os_adm.environ.get(
                                "MESH_FEDERATED_RELORA_LAG_REPAIR_STRIKES", "3"
                            )
                            or 3
                        ),
                    )
                    if _lag_strikes[key] >= _lag_threshold:
                        _lag_strikes[key] = 0
                        self._request_repair(key, "beyond_ring_lag")
                    if count <= 8 or count % 100 == 0:
                        print(
                            "[lag-evidence] excluded contribution from "
                            f"composer {manifest.composer_id} for "
                            f"{key.wire_key}: base v{manifest.base_version} "
                            f"vs current v{current_version} (lag {row_lag}, "
                            f"ring {len(lineage)}, limit {reanchor_limit}; "
                            f"total {count})",
                            flush=True,
                        )
                    continue
                count = getattr(self, "evidence_reanchored", 0) + 1
                self.evidence_reanchored = count
                self.evidence_reanchor_max_lag = max(
                    int(getattr(self, "evidence_reanchor_max_lag", 0)),
                    int(row_lag),
                )
                if manifest.composer_id in by_composer:
                    raise RuntimeError("duplicate composer in evidence cohort")
                by_composer[manifest.composer_id] = artifact
                continue
            if not manifest.base_checksum:
                # Every current sender stamps its base checksum (single,
                # batch, and prereduced paths). An UNSTAMPED row can no
                # longer prove which base it was computed against, and this
                # fleet deploys atomically and relaunches fresh -- fail-open
                # compat is not worth reopening the wrong-base hole. Set
                # MESH_FEDERATED_RELORA_REQUIRE_BASE_CHECKSUM=0 only for a
                # deliberately mixed fleet of old senders.
                if require_checksum:
                    checksum_rejects += 1
                    _note_checksum_reject(manifest)
                    count = (
                        getattr(self, "evidence_missing_checksum_rejects", 0)
                        + 1
                    )
                    self.evidence_missing_checksum_rejects = count
                    if count <= 8 or count % 100 == 0:
                        print(
                            "[unstamped-evidence] rejected contribution "
                            f"from composer {manifest.composer_id} for "
                            f"{key.wire_key} at v{manifest.base_version}: "
                            "no base checksum "
                            "(MESH_FEDERATED_RELORA_REQUIRE_BASE_CHECKSUM=1;"
                            f" total {count})",
                            flush=True,
                        )
                    continue
            elif manifest.base_checksum != previous.checksum:
                # Right version, wrong base CONTENT: the sender's bank does
                # not match the authoritative state (legacy resume reverted
                # it, or a nonquiescent save split owner and consumer).
                # Version admission cannot see this, and folding adapters
                # trained on a wrong base bakes the error into the master.
                # Exclude the row; the sender re-captures once its bank is
                # repaired (keyframe) and its next row carries a matching
                # checksum.
                checksum_rejects += 1
                _note_checksum_reject(manifest)
                count = getattr(self, "evidence_base_checksum_rejects", 0) + 1
                self.evidence_base_checksum_rejects = count
                if count <= 8 or count % 100 == 0:
                    print(
                        "[wrong-base-evidence] rejected contribution from "
                        f"composer {manifest.composer_id} for {key.wire_key} "
                        f"at v{manifest.base_version}: sender base checksum "
                        f"{manifest.base_checksum[:12]} != authoritative "
                        f"{previous.checksum[:12]} (total {count})",
                        flush=True,
                    )
                continue
            if manifest.composer_id in by_composer:
                raise RuntimeError("duplicate composer in evidence cohort")
            by_composer[manifest.composer_id] = artifact
        def _cohort_size() -> int:
            return sum(
                max(1, len(a.manifest.participants))
                for a in by_composer.values()
            )

        def _admitted_participants() -> set[int]:
            admitted: set[int] = set()
            for slot_id, a in by_composer.items():
                parts = a.manifest.participants
                if parts:
                    admitted.update(int(p) for p in parts)
                else:
                    admitted.add(int(slot_id))
            return admitted

        def _terminally_dropped_participants() -> set[int]:
            """Participants of roster rows evicted BY IDENTITY this attempt.

            Those are the non-fork drops -- reference desync (the fold's
            artifact carries their -2 and the sender resyncs with an
            absolute), aggregate overlap (unique members re-spool), restart
            floor (a retired head generation). Nothing is learned from the
            row and nothing is lost by folding without it, so under owner
            coverage such a row must not sink the fold -- aborting would
            only delay the very artifact that heals its sender (the
            refused-headroom livelock, Review review 4 Q3). Checksum
            (wrong-base) rejects are deliberately NOT here: a forked
            owner row keeps refusing the fold.
            """
            dropped: set[int] = set()
            for a in evidence:
                if a is None:
                    continue
                identity = str(a.manifest.idempotency_key)
                if identity not in self.last_desync_rejected_rows:
                    continue
                parts = a.manifest.participants
                if parts:
                    dropped.update(int(p) for p in parts)
                else:
                    dropped.add(int(a.manifest.composer_id))
            return dropped

        def _cohort_short() -> bool:
            """Numeric bar AND owner-coverage set, on the CURRENT by_composer.

            Called at every refusal site so a row popped later (desync,
            overlap) re-runs both checks. Owner coverage refuses when a
            required composer is missing for any reason OTHER than a
            terminal non-fork drop (see _terminally_dropped_participants),
            and always when no required composer was admitted at all (a
            key never folds on learner rows alone). Sets the
            restore-contract flags when short: ``last_cohort_incomplete``
            always, and ``last_cohort_checksum_shortfall`` iff a
            wrong-base/unstamped row was rejected in this attempt -- the
            controller's self-heal keyframe keys off that flag, so a
            shortfall made only of absent or desynced rows never
            masquerades as a fork.
            """
            short = _cohort_size() < quorum
            if not short and required_ids:
                admitted = _admitted_participants()
                missing = required_ids - admitted
                # A checksum-rejected (forked) participant blocks even if
                # some OTHER row naming it was evicted as a non-fork drop
                # (Review r2 #1: the exemption is per cause, and a fork
                # takes precedence over any exemption).
                # ...and independently of `missing` (Review r3 #1): a
                # required composer whose wrong-base row was rejected
                # blocks even when another admitted row still names it.
                blocking = (missing - _terminally_dropped_participants()) | (
                    required_ids & self.last_checksum_rejected_participants
                )
                if not (required_ids & admitted):
                    blocking = blocking or set(missing)
                if blocking:
                    self.last_cohort_missing_required = set(blocking)
                    short = True
            if short:
                self.last_cohort_incomplete = True
                if checksum_rejects:
                    self.last_cohort_checksum_shortfall = True
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["cohort_refusals"] = (
                    self._wire_stats.get("cohort_refusals", 0.0) + 1.0
                )
                if self.last_cohort_missing_required:
                    self._wire_stats["cohort_refusals_owner_missing"] = (
                        self._wire_stats.get(
                            "cohort_refusals_owner_missing", 0.0
                        )
                        + 1.0
                    )
            return short

        if _cohort_short():
            # ae39 n1: take() counted 8 local rows as min_participants,
            # then lag/desync exclusions shrank the cohort and this raise
            # killed the box while remotes were live but unpublished
            # (evidence HOL 950s). Same restore contract as checksum
            # shortfall: do not fold, do not crash.
            return None
        if (
            runtime.config.merge_rule == "owner_full_control_variate"
            and owner not in by_composer
        ):
            # The owner's own row is absent from an otherwise admissible
            # cohort. Seen at resume (2026-09-01 box-n: a checkpoint saved
            # mid-quiesce held a quorum-complete REMOTE cohort while the
            # owner's row sat in _prepared_uploads) and in steady state
            # under relay overload (epsilon 2026-09-20 09:33Z, owner n1:
            # the owner row was still in flight / evicted when the remote
            # rows completed the cohort). Both are inventory lag, not a
            # fork: DEFER exactly like the quorum shortfall above (fail
            # closed for THIS fold: nothing published, version reservation
            # and fold fence released by the caller's None path) and fold
            # once the owner re-captures. This used to raise RuntimeError
            # on the training thread and kill the box; a missing row can
            # never justify that. MESH_RELORA_OWNER_COHORT_DEFER=0 restores
            # the raise for a controlled test only.
            self.last_cohort_incomplete = True
            self.last_cohort_missing_required = set(
                self.last_cohort_missing_required or ()
            ) | {int(owner)}
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["cohort_refusals"] = (
                self._wire_stats.get("cohort_refusals", 0.0) + 1.0
            )
            self._wire_stats["cohort_refusals_owner_missing"] = (
                self._wire_stats.get("cohort_refusals_owner_missing", 0.0) + 1.0
            )
            count = getattr(self, "owner_cohort_deferrals", 0) + 1
            self.owner_cohort_deferrals = count
            self._wire_stats["owner_cohort_deferrals"] = float(count)
            if count <= 8 or count % 100 == 0:
                print(
                    "[owner-cohort-defer] owner row absent for "
                    f"{key.wire_key} (owner={owner}, deferral {count}); "
                    "fold skipped this poll, waiting for owner recapture",
                    flush=True,
                )
            streaks = getattr(self, "_owner_cohort_defer_streaks", None)
            if streaks is None:
                streaks = self._owner_cohort_defer_streaks = {}
            streak = streaks.get(key, 0) + 1
            streaks[key] = streak
            threshold = max(1, int(os.environ.get("MESH_RELORA_OWNER_COHORT_DEFER_LIMIT", "8")))
            if streak == threshold:
                # Existing controller sink hands this to the resume pump,
                # which fences and deduplicates owner repairs.
                sink = getattr(self, "repair_request_sink", None)
                if sink is not None:
                    sink(key)
                print("owner_cohort_defer_stuck=" + json.dumps({
                    "key": key.wire_key, "owner": int(owner),
                    "deferrals": streak, "recapture_scheduled": sink is not None,
                }, sort_keys=True), flush=True)
            if os.environ.get("MESH_RELORA_OWNER_COHORT_DEFER", "1") == "0":
                raise RuntimeError("owner-full evidence cohort is missing its owner")
            return None
        desync_drops: list[int] = []
        client_rows_by_composer: dict[int, torch.Tensor] = {}
        prereduced_slots: set[int] = set()
        # Composers whose plain absolute landed on a node-row-staled slot
        # and is consumed as a zero-contribution RE-ANCHOR (merge weight 0,
        # anchor := row, ACKed); see the absolute branch below.
        reanchor_slots: set[int] = set()
        consumed_map = self._consumed_evidence_sequences.get(key)
        stale_slots = self._stale_anchor_slots.get(key, set())
        box_covered = self._box_covered_steps.get(key, {})

        def _expected_sequence(composer_id: int) -> int:
            return (
                int(consumed_map[composer_id])
                if consumed_map is not None
                else -1
            )

        # CROSS-ROW PARTICIPANT OVERLAP GUARD (Review review 4, Q2). One
        # cohort must never fold the same composer twice -- once through a
        # node row's participant list and once through its own flat slot
        # (at-least-once relay delivery can offer both). The aggregate wins:
        # it carries more members and its participant anchors were already
        # validated as a set. The duplicate flat row is dropped WITHOUT a
        # refusal (the sender's snapshot is consumed via the aggregate and
        # acked normally). Probed by the reviewer at 0.249 relative error
        # when both landed.
        # TWO-PASS admission (Review review 5, D5): aggregates validate
        # FIRST, and a flat row defers only to an aggregate that actually
        # SURVIVED. The earlier pre-scan dropped the flat duplicate before
        # the aggregate was validated, so a stale aggregate could both die
        # AND take the composer's valid flat row with it -- a wrongful -2
        # and a pointless resync for a healthy sender.
        _admitted_aggregate_participants: set[int] = set()
        _admission_order = sorted(
            tuple(by_composer.items()),
            # aggregates first, then BOX ROWS (flat rows carrying their box's
            # participants, WP11), then plain flat rows: a plain flat row
            # defers to any surviving row that already names its composer
            key=lambda kv: 0
            if kv[1].manifest.semantics == "delta_prereduced"
            else (1 if kv[1].manifest.participants else 2),
        )
        for composer_id, artifact in _admission_order:
            if composer_id not in by_composer:
                continue  # popped by an earlier admission decision
            row_manifest = artifact.manifest
            _covered = set(_admitted_aggregate_participants)
            for _bc, _ba in by_composer.items():
                # box rows admitted so far (WP11): their members fold through
                # the leader's row exactly like a node row's participants
                if (
                    int(_bc) in client_rows_by_composer
                    and _ba.manifest.semantics != "delta_prereduced"
                    and _ba.manifest.participants
                ):
                    _covered.update(int(pp) for pp in _ba.manifest.participants)
            # WP11 covered-step guard, in-cohort half: a member's own flat row
            # captured at or before a box row (admitted in THIS cohort or
            # recorded in the ledger) that names it would re-anchor its slot
            # at an older head; refuse it (-2, terminal by identity) rather
            # than drop it silently.
            _covered_step_now = int(box_covered.get(int(composer_id), -1))
            for _bc, _ba in by_composer.items():
                if (
                    int(_bc) != int(composer_id)
                    and int(_bc) in client_rows_by_composer
                    and _ba.manifest.semantics != "delta_prereduced"
                    and int(composer_id) in _ba.manifest.participants
                ):
                    _covered_step_now = max(
                        _covered_step_now, int(_ba.manifest.source_step)
                    )
            if (
                row_manifest.semantics != "delta_prereduced"
                and not row_manifest.participants
                and int(composer_id) != int(owner)
                and _covered_step_now >= 0
                and int(row_manifest.source_step) <= _covered_step_now
            ):
                desync_drops.append(int(composer_id))
                try:
                    self.last_desync_rejected_rows.add(
                        str(row_manifest.idempotency_key)
                    )
                except Exception:  # noqa: BLE001 - telemetry only
                    pass
                by_composer.pop(composer_id)
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["box_covered_rows_refused"] = (
                    self._wire_stats.get("box_covered_rows_refused", 0.0) + 1.0
                )
                continue
            if (
                row_manifest.semantics != "delta_prereduced"
                and not row_manifest.participants
                and int(composer_id) in _covered
                # The owner's own row is structural for owner-CV merges and
                # can never legitimately appear in an aggregate (owners do
                # not spool); never let a malformed aggregate starve it.
                and int(composer_id) != int(owner)
            ):
                # Cross-row overlap (review 4, Q2): the same composer is
                # already folding through a VALIDATED aggregate; folding its
                # flat row too would double-count it. Dropped without
                # refusal -- the aggregate consume acks its snapshot.
                by_composer.pop(composer_id)
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["duplicate_participant_rows_dropped"] = (
                    self._wire_stats.get(
                        "duplicate_participant_rows_dropped", 0.0
                    )
                    + 1.0
                )
                continue
            if row_manifest.semantics == "delta":
                # The delta is only meaningful against the reference this
                # composer last had CONSUMED. A mismatch means reference
                # desync (typically a restart on either side); drop the row
                # and let the sender self-heal with an absolute resync. Its
                # reference does not advance, so no learning is lost. The
                # map is deliberately ephemeral: after an owner restart every
                # delta row is dropped once and the fleet resyncs lossless.
                # A stale anchor slot (this composer was last consumed inside
                # a pre-reduced node row, so our stored anchor no longer
                # tracks its reference) is the same condition: drop, resync.
                _row_anchor = int(row_manifest.anchor_sequence)
                if _row_anchor == -2:
                    # GENESIS-anchored delta: valid only for a composer the
                    # owner has never consumed (expected -1) with no stale
                    # mark. The anchor is SYNTHESIZED from the shared
                    # CPU-deterministic seed path -- bit-identical to the
                    # row the member's reset installed -- so the bf16
                    # genesis absolute never crosses the wire.
                    if (
                        _expected_sequence(composer_id) != -1
                        or composer_id in stale_slots
                    ):
                        try:
                            self.last_desync_rejected_rows.add(
                                str(row_manifest.idempotency_key)
                            )
                        except Exception:  # noqa: BLE001
                            pass
                        desync_drops.append(composer_id)
                        by_composer.pop(composer_id)
                        continue
                    decoded_delta = artifact.decode_factor_row(
                        device=device
                    ).reshape(-1)
                    genesis_anchor = runtime.genesis_packed_row(
                        expert_id,
                        epoch=int(row_manifest.anchor_epoch),
                        composer_id=int(composer_id),
                    ).to(device=device).reshape(-1)
                    # STAGE the synthesized row as this composer's
                    # SUBTRACTION anchor for the aggregation (Review balanced
                    # review): the client row below is the reconstructed
                    # ABSOLUTE H = genesis + delta, and aggregation subtracts
                    # owner_factor_anchors -- empty for a never-consumed
                    # composer -- so without this the genesis PRODUCT
                    # M(H_genesis) folds into the master. zero_b masked it
                    # (M = 0); anchored_balanced folds -1.21x the init
                    # product at C=32 owner-CV. Transactional: aggregation
                    # copies it onto its LOCAL anchor clone only.
                    _gen_map = getattr(
                        self.coordinator,
                        "_pending_genesis_anchor_rows",
                        None,
                    )
                    if _gen_map is None:
                        _gen_map = {}
                        self.coordinator._pending_genesis_anchor_rows = (
                            _gen_map
                        )
                    _gen_map.setdefault(
                        (item.runtime_index, item.expert_id), {}
                    )[int(composer_id)] = (
                        genesis_anchor.detach().to(torch.bfloat16).cpu()
                    )
                    client_rows_by_composer[composer_id] = (
                        (genesis_anchor.float() + decoded_delta.float())
                        # fp32 add -> bf16 round: the EXACT arithmetic the
                        # member's advance_factor_wire_reference uses, so
                        # the owner's staged anchor mirrors the member's
                        # reference BIT FOR BIT on every fleet dtype (the
                        # fp32 fixture caught a 4e-3 drift without this;
                        # bf16 fleets were accidentally exact).
                        .to(torch.bfloat16)
                        .to(runtime.a_up.dtype)
                        .reshape(1, -1)
                    )
                    self._wire_stats = getattr(self, "_wire_stats", {})
                    self._wire_stats["genesis_anchored_deltas"] = (
                        self._wire_stats.get("genesis_anchored_deltas", 0.0)
                        + 1.0
                    )
                    continue
                if _row_anchor != _expected_sequence(
                    composer_id
                ) or composer_id in stale_slots:
                    # A plain FACTOR delta is uninterpretable from a stale
                    # slot: the owner would need M(H2)-M(H1) but the factor
                    # delta only gives dH=(A2-A1,B2-B1), whose product
                    # (B2-B1)(A2-A1) drops the cross terms B1*dA + dB*A1
                    # (0.999 rel error; exactly zero on a B-only change).
                    # Review review 2 correction: a stale-slot member must ship
                    # a MATRIX_DELTA (semantics="delta_matrix"), handled
                    # below. A plain factor delta here is a genuine desync;
                    # refuse it and let the sender resync.
                    #
                    # TERMINAL by identity (Review review 4, Q3): the mismatch
                    # is immutable, so restoring this row on the abort just
                    # replays refuse->abort forever, the -2 never ships, and
                    # RESET_HEAD is unreachable. Evict it; the sender's next
                    # capture is the resync vehicle.
                    try:
                        self.last_desync_rejected_rows.add(
                            str(row_manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001 - never block the fold
                        pass
                    desync_drops.append(composer_id)
                    by_composer.pop(composer_id)
                    continue
                decoded_delta = artifact.decode_factor_row(
                    device=device
                ).reshape(-1)
                anchor_row = (
                    stored_anchor_rows[composer_id]
                    .to(device=device)
                    .float()
                    if stored_anchor_rows is not None
                    else zero_row.reshape(-1).float()
                )
                client_rows_by_composer[composer_id] = (
                    (anchor_row + decoded_delta.float())
                    # fp32 add -> bf16 round: mirrors the member's
                    # advance_factor_wire_reference arithmetic exactly (its
                    # docstring always claimed the owner did this; the sync
                    # path did, the async path did not). Keeps the owner
                    # anchor bit-identical to the member reference on every
                    # fleet dtype -- the invariant that makes lossy delta
                    # wires safe indefinitely.
                    .to(torch.bfloat16)
                    .to(runtime.a_up.dtype)
                    .reshape(1, -1)
                )
            elif row_manifest.semantics == "delta_prereduced":
                # AGGREGATE-vs-AGGREGATE overlap (Review review 6, F3): two
                # valid aggregates can share a participant (leader-crash
                # regrouping resurrects spool files after a claim TTL while
                # the first row still sits in a publisher). Folding both
                # counts the shared member twice and makes the ACK stamp
                # last-writer-wins. First admitted wins; the later row drops
                # WITHOUT refusal -- its unique members' rows simply die
                # unconsumed (-1), are retained sender-side, and re-spool
                # into the next window.
                if any(
                    int(pp) in _admitted_aggregate_participants
                    for pp in row_manifest.participants
                ):
                    # TERMINAL by identity (Review review 8, H2): the two
                    # overlapping aggregates are both immutable, so
                    # restoring this one on a quorum abort re-collides on
                    # every retry -- a deterministic key wedge. Evict it;
                    # its unique members' spool files re-group into a fresh
                    # non-overlapping row on the next leader scan.
                    try:
                        self.last_desync_rejected_rows.add(
                            str(row_manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    by_composer.pop(composer_id)
                    self._wire_stats = getattr(self, "_wire_stats", {})
                    self._wire_stats[
                        "overlapping_aggregates_dropped"
                    ] = self._wire_stats.get(
                        "overlapping_aggregates_dropped", 0.0
                    ) + 1.0
                    continue
                # Every member's reference generation must match, or the mean
                # inside the row is polluted and the WHOLE row is dropped;
                # unconsumed members detect that via the ack and resync.
                _mismatched = [
                    int(participant)
                    for participant, anchor_sequence in zip(
                        row_manifest.participants,
                        row_manifest.participant_anchor_sequences,
                        strict=True,
                    )
                    if int(anchor_sequence) != _expected_sequence(participant)
                    # A genesis-anchored member (-2) matches a never-consumed
                    # ledger slot (-1): node rows are pre-anchored, so the
                    # owner needs no synthesized anchor -- only agreement
                    # that neither side has consumed anything yet.
                    and not (
                        int(anchor_sequence) == -2
                        and _expected_sequence(participant) == -1
                    )
                ]
                if _mismatched:
                    # Review review 2, P0 #5: name the PARTICIPANTS that are
                    # actually desynced, not the aggregate's slot composer.
                    # The old code put the slot id in desync_drops, so a
                    # healthy first member got -2 (corrupt resync path) and
                    # the genuinely mismatched member got -1 (retained a dead
                    # upload). Healthy participants of a rejected aggregate
                    # are NOT refused: their rows are re-spooled on the next
                    # scan and fold once the mismatched member resyncs.
                    desync_drops.extend(_mismatched)
                    # TERMINAL for this exact aggregate (Review review 3,
                    # blocker 4). The controller restores the roster on every
                    # abort, excluding only CHECKSUM-rejected composers -- and
                    # this row's slot composer is not the desynced
                    # participant, so the same undecodable aggregate came
                    # back, was dropped again, and aborted again forever. No
                    # artifact is ever published, so the -2 refusals queued
                    # above can never reach the senders that need to resync.
                    # Evict the aggregate by identity; its HEALTHY members
                    # keep their references and re-spool into a fresh node
                    # row on the next scan.
                    try:
                        self.last_desync_rejected_rows.add(
                            str(row_manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001 - telemetry only
                        pass
                    by_composer.pop(composer_id)
                    continue
                client_rows_by_composer[composer_id] = (
                    artifact.decode_factor_row(device=device)
                    .reshape(1, -1)
                    .to(runtime.a_up.dtype)
                )
                prereduced_slots.add(composer_id)
                _admitted_aggregate_participants.update(
                    int(pp) for pp in row_manifest.participants
                )
            else:
                _covered_step = box_covered.get(int(composer_id))
                if (
                    _covered_step is not None
                    and int(row_manifest.source_step) <= int(_covered_step)
                ):
                    # BOX-COVERED ROW (WP11): this member's work up to the box
                    # row's capture step was folded through the leader's slot;
                    # a row of its own captured at or before that step would
                    # re-anchor the slot at an OLDER head and the member's next
                    # delta would replay the interval. Refuse it (-2, terminal
                    # by identity): the sender evicts it and resyncs with a
                    # fresh absolute, which re-anchors only.
                    desync_drops.append(int(composer_id))
                    try:
                        self.last_desync_rejected_rows.add(
                            str(row_manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001 - telemetry only
                        pass
                    by_composer.pop(composer_id)
                    self._wire_stats = getattr(self, "_wire_stats", {})
                    self._wire_stats["box_covered_rows_refused"] = (
                        self._wire_stats.get("box_covered_rows_refused", 0.0) + 1.0
                    )
                    continue
                if (
                    composer_id in stale_slots
                    and not row_manifest.anchor_reset
                ):
                    # STALE-SLOT RE-ANCHOR (b019 reset-loop fix, 2026-09-05).
                    # This composer was last consumed inside a node row, so
                    # our stored factor anchor predates that fold and the
                    # composer's individual increment since then is not
                    # separable from the node mean. Subtracting the stored
                    # anchor from this absolute would REPLAY the node-folded
                    # interval; zeroing it would replay the whole persistent
                    # head (Leg B of the review-3 P0 #1 closure). The old
                    # answer was to REFUSE (-2) and let the sender escalate
                    # to a head-generation reset. Under node prereduce that
                    # ladder LOOPED: every routine plain absolute (a dead
                    # upload, a delta still in flight at capture) hit a slot
                    # the previous node row had just re-staled, was refused,
                    # and the learner zeroed its adapter head -- ~4,000
                    # resets per rank in 1,000 steps, learners at loss 6.0
                    # against owners at 3.5.
                    #
                    # The sound, non-destructive consume: RE-ANCHOR ONLY.
                    # The row is EXCLUDED from the merge's participant mask
                    # (exactly zero contribution: no replay, no double
                    # count, and no dilution -- the merge is a mean over
                    # participants, so a zero row with a live mask would
                    # halve a two-row fold), its anchor slot is staged to H
                    # in the same transaction as the model commit (see the
                    # post-aggregation patch below), the staleness mark
                    # clears (flat consumption), and the sender is ACKed at
                    # this sequence so it commits H as its wire reference.
                    # Its next delta is then exactly interpretable again.
                    # Cost: the un-folded increment of this ONE composer
                    # since its last node-row consume -- the same mass a
                    # refusal would have dropped, without destroying the
                    # learner's head. The anchor_reset absolute (zeroed
                    # slot) remains the vehicle for a genuinely reset head.
                    _reanchor_row = artifact.decode_factor_row(
                        device=device
                    ).reshape(1, -1)
                    if not bool(torch.isfinite(_reanchor_row).all()):
                        # WIRE-CORRUPT re-anchor (Review b019 round-4 H1):
                        # the sender's encoder refuses non-finite rows, so
                        # this row can never be useful. Refuse it TERMINALLY
                        # at admission -- by identity, so the controller
                        # never restores it (under owner_coverage an all-
                        # poisoned roster would otherwise be restored
                        # forever) -- and deliver -2 through this fold's
                        # artifact or the pending-refusal ledger so the
                        # sender resyncs. Nothing settles, nothing ACKs.
                        try:
                            self.last_desync_rejected_rows.add(
                                str(row_manifest.idempotency_key)
                            )
                        except Exception:  # noqa: BLE001 - telemetry only
                            pass
                        desync_drops.append(composer_id)
                        by_composer.pop(composer_id)
                        self._wire_stats = getattr(self, "_wire_stats", {})
                        self._wire_stats[
                            "stale_slot_reanchor_nonfinite_rejected"
                        ] = (
                            self._wire_stats.get(
                                "stale_slot_reanchor_nonfinite_rejected", 0.0
                            )
                            + 1.0
                        )
                        continue
                    client_rows_by_composer[composer_id] = _reanchor_row
                    reanchor_slots.add(int(composer_id))
                    self._wire_stats = getattr(self, "_wire_stats", {})
                    _n_reanchor = (
                        self._wire_stats.get(
                            "stale_slot_absolute_reanchors", 0.0
                        )
                        + 1.0
                    )
                    self._wire_stats["stale_slot_absolute_reanchors"] = (
                        _n_reanchor
                    )
                    if _n_reanchor <= 8.0 or _n_reanchor % 100.0 == 0.0:
                        print(
                            "[stale-slot-reanchor] "
                            f"{key.wire_key} composer {int(composer_id)}: "
                            "plain absolute on a node-row-staled slot "
                            "consumed as a zero-contribution re-anchor "
                            f"(seq {int(row_manifest.snapshot_sequence)}; "
                            f"total {int(_n_reanchor)})",
                            flush=True,
                        )
                    continue
                _already_zeroed = False
                if row_manifest.anchor_reset:
                    # Idempotent per generation (Review ae65 r9 #1): a
                    # duplicate marker (lost ACK, sender TTL expiry
                    # regeneration) for a generation this owner already
                    # zeroed consumes as a PLAIN absolute -- re-zeroing
                    # would destroy the healed slot's legitimate anchor.
                    _rg = int(
                        getattr(row_manifest, "reset_generation", -1)
                    )
                    _zeroed_ledger = getattr(
                        self, "_reset_zeroed_generations", None
                    )
                    _already_zeroed = (
                        _rg >= 0
                        and _zeroed_ledger is not None
                        and _zeroed_ledger.get(
                            (key, int(composer_id))
                        ) == _rg
                    )
                if (
                    row_manifest.anchor_reset
                    and not _already_zeroed
                    and stored_anchor_rows is not None
                ):
                    # The sender's head restarted its anchor generation
                    # (wrong-base reset after repair): the stored anchor
                    # predates the reset, and subtracting it from a fresh
                    # head UNDOES learning already folded into the base
                    # (round-4 #1). STAGED, not zeroed in place (review 4
                    # residual): the fold can still abort after this point,
                    # and an in-place zero_() would mutate the durable
                    # anchor outside the stage/settle transaction that P0 #4
                    # established. The aggregation zeroes its LOCAL clone
                    # for these slots; the staged next_anchor_rows then
                    # re-anchor on the consumed row iff the fold commits.
                    _reset_slots = (
                        self.coordinator._pending_anchor_reset_slots
                        if hasattr(
                            self.coordinator, "_pending_anchor_reset_slots"
                        )
                        else None
                    )
                    if _reset_slots is None:
                        _reset_slots = {}
                        self.coordinator._pending_anchor_reset_slots = (
                            _reset_slots
                        )
                    _reset_slots.setdefault(
                        (item.runtime_index, item.expert_id), set()
                    ).add(int(composer_id))
                    self._wire_stats = getattr(self, "_wire_stats", {})
                    self._wire_stats["anchor_reset_slots_cleared"] = (
                        self._wire_stats.get("anchor_reset_slots_cleared", 0.0)
                        + 1.0
                    )
                client_rows_by_composer[composer_id] = (
                    artifact.decode_factor_row(device=device).reshape(1, -1)
                )
        if desync_drops:
            # Remember the refusal until a fold artifact carries it to the
            # sender as -2 (2026-08-23). The refusing fold frequently ABORTS
            # (the drop takes the cohort below quorum, e.g. the node-row
            # stale-slot case), so the refusal would otherwise be invisible
            # and the sender would retain a row the owner will never accept.
            _pend = getattr(self, "_pending_refusals", None)
            if _pend is None:
                _pend = self._pending_refusals = {}
            _pend.setdefault(key, set()).update(int(c) for c in desync_drops)
            stats = getattr(self, "_wire_stats", None)
            if stats is None:
                stats = self._wire_stats = {}
            stats["evidence_reference_desync_drops"] = stats.get(
                "evidence_reference_desync_drops", 0.0
            ) + float(len(desync_drops))
            if stats.get("desync_print_lines", 0.0) < 50.0:
                stats["desync_print_lines"] = (
                    stats.get("desync_print_lines", 0.0) + 1.0
                )
                print(
                    "[federated-relora] dropped desynced delta evidence for "
                    f"{key.wire_key} v{int(runtime.base_versions[expert_id])} "
                    f"from composers {desync_drops}; they will resync with "
                    "absolute rows. Total "
                    f"{int(stats['evidence_reference_desync_drops'])}.",
                    flush=True,
                )
            if _cohort_short() or (
                runtime.config.merge_rule == "owner_full_control_variate"
                and owner not in by_composer
            ):
                self.last_cohort_incomplete = True
                return None
        # Review review 7, G2: overlap drops (flat-vs-aggregate and
        # aggregate-vs-aggregate) shrink the cohort WITHOUT entering
        # desync_drops, so the gated check above never ran for them. A
        # below-quorum merge here would fold a partial cohort that the
        # policy explicitly refused to fold. Unconditional re-check.
        if _cohort_short() or (
            runtime.config.merge_rule == "owner_full_control_variate"
            and owner not in by_composer
        ):
            self.last_cohort_incomplete = True
            return None
        return _AdmitResult(
            by_composer=by_composer,
            client_rows=client_rows_by_composer,
            prereduced_slots=prereduced_slots,
            reanchor_slots=reanchor_slots,
            desync_drops=desync_drops,
        )

    # ------------------------------------------------------------ r37 A3: admit split
    def _admit_snapshots(self, ctx: "_AdmitContext", nonfinite_slots=frozenset()):
        """The PICKLABLE inputs of `classify_evidence_rows`: (rows, policy, ledger).

        Manifests only -- classification never decodes, so a payload never travels. Cost is
        O(world_size) attribute reads plus one `state_dict()` of the fold policy."""
        from mesh.model.federated_relora_admit import (
            admit_ledger_snapshot,
            admit_policy_snapshot,
        )

        runtime = ctx.runtime
        rows = tuple(None if a is None else a.manifest for a in ctx.evidence)
        policy = admit_policy_snapshot(
            policy_state(self.coordinator),
            policy_version=policy_version(self.coordinator),
            require_checksum=bool(ctx.require_checksum),
            reanchor_limit=self.reanchor_lag_limit(ctx.key),
            owner_control_variate=(
                runtime.config.merge_rule == "owner_full_control_variate"
            ),
            lag_repair_strikes=int(
                os.environ.get("MESH_FEDERATED_RELORA_LAG_REPAIR_STRIKES", "3") or 3
            ),
            owner_cohort_defer_limit=int(
                os.environ.get("MESH_RELORA_OWNER_COHORT_DEFER_LIMIT", "8") or 8
            ),
            owner_cohort_defer_raises=(
                os.environ.get("MESH_RELORA_OWNER_COHORT_DEFER", "1") == "0"
            ),
        )
        ledger = admit_ledger_snapshot(
            self,
            key=ctx.key,
            runtime=runtime,
            expert_id=ctx.expert_id,
            previous=ctx.previous,
            quorum=int(ctx.quorum),
            required_ids=ctx.required_ids,
            owner=int(ctx.owner),
            has_stored_anchors=ctx.stored_anchor_rows is not None,
            nonfinite_slots=nonfinite_slots,
        )
        return rows, policy, ledger

    def _admit_cohort_split(self, ctx: "_AdmitContext"):
        """r37 A3 admission: pure classification + on-thread apply. None refuses the fold.

        With the fold sidecar live the classification runs THERE: the first attempt submits
        a `fold_admit` ticket and defers the fold by one poll (nothing is rejected, every
        row is restored); the next attempt applies the decisions iff the staleness witness
        still matches. Everything else -- a moved cohort, a late ticket, a refused submit, a
        poisoned pipeline, a dead child -- classifies synchronously right here."""
        from mesh.model.federated_relora_admit import classify_evidence_rows

        _t = time.perf_counter()
        rows, policy, ledger = self._admit_snapshots(ctx)
        self._count_stat("fold_admit_snapshot_ms", (time.perf_counter() - _t) * 1000.0)
        decisions = None
        pipeline = self._admit_offload_pipeline(ctx)
        if pipeline is None:
            # The lane went away between the submit and the retry (a dead or poisoned child,
            # a disabled knob, the cost floor): release whatever this key still holds and
            # count the fallback, or the marker and the ticket would both leak.
            self._abandon_admit_key(ctx.key)
        else:
            witness = self._admit_witness(ctx, rows, policy, ledger)
            decisions = self._take_admit_decisions(ctx, witness)
            if decisions is None and self._submit_admit_ticket(
                    pipeline, ctx, rows, policy, ledger, witness):
                return self._defer_for_admit_ticket(ctx)
        if decisions is None:
            t0 = time.perf_counter()
            decisions = classify_evidence_rows(rows, policy, ledger)
            _ms = (time.perf_counter() - t0) * 1000.0
            self._count_stat("fold_admit_classify_ms", _ms)
            self._note_admit_classify_ms(ctx.key, _ms)
        else:
            # The worker timed the SAME computation: feed it back so a key whose cohorts got
            # cheap disarms the lane instead of staying armed on one old expensive sample.
            _off = float(getattr(decisions, "classify_ms", 0.0))
            self._count_stat("fold_phase_admit_offthread_ms", _off)
            if _off > 0.0:
                self._note_admit_classify_ms(ctx.key, _off)
        _t = time.perf_counter()
        _result = self.apply_admit_decisions(
            ctx, decisions, rows=rows, policy=policy, ledger=ledger)
        self._count_stat("fold_admit_apply_ms", (time.perf_counter() - _t) * 1000.0)
        return _result

    # --------------------------------------------- r37 A3: the fold_admit sidecar ticket
    def _admit_offload_pipeline(self, ctx: "_AdmitContext"):
        """The sidecar pipeline when it may take this key's admit classification.

        Requires: the fold sidecar (not the WP1 thread -- a thread saves nothing here, the
        classification is pure Python holding the GIL), the split path, the knob, a live
        child, and no admit ticket already delivered-but-unconsumed for another cohort."""
        if os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_ADMIT", "1") != "1":
            return None
        pipeline = self._fold_pipeline_for(ctx.runtime)
        if pipeline is None or getattr(pipeline, "sidecar_alive", None) is not True:
            return None
        floor = _admit_min_offload_ms()
        if floor > 0.0 and self._admit_classify_cost(ctx.key) < floor:
            # Not worth a poll yet (or never measured): classify on the thread and let the
            # EWMA decide. Counted so a fleet can see the lane is armed but idle.
            self._count_stat("fold_sidecar_admit_below_threshold")
            return None
        return pipeline

    def _admit_classify_cost(self, key) -> float:
        """This KEY's EWMA of what its classification costs, in milliseconds.

        Per key, not per bridge (Review round 3): one expensive expert must not arm the lane
        for every other one. Fed by BOTH paths -- a synchronous classification and a
        sidecar hit's own worker timing -- so a key whose cohorts get cheap disarms itself
        instead of ratcheting on one expensive sample."""
        return float((getattr(self, "_admit_classify_ewmas", None) or {}).get(key, 0.0))

    def _note_admit_classify_ms(self, key, ms: float) -> None:
        ewmas = getattr(self, "_admit_classify_ewmas", None)
        if ewmas is None:
            ewmas = self._admit_classify_ewmas = {}
        if len(ewmas) >= 512 and key not in ewmas:
            ewmas.pop(next(iter(ewmas)), None)
        previous = float(ewmas.get(key, 0.0))
        ewmas[key] = float(ms) if previous <= 0.0 else (0.8 * previous + 0.2 * float(ms))

    def _admit_witness(self, ctx: "_AdmitContext", rows, policy, ledger) -> str:
        from mesh.model.federated_relora_admit import cohort_witness

        try:
            fold_epoch = int(fleet_clock(ctx.runtime).restarted.get(ctx.expert_id, 0))
        except Exception:  # noqa: BLE001 - no clock: the other witness parts still hold
            fold_epoch = -1
        return cohort_witness(
            rows, ledger, policy,
            fold_epoch=fold_epoch,
            lineage_epoch=int(self.lineage_epoch(ctx.key)),
            apply_generation=int(self.apply_generation(ctx.key)),
        )

    def _admit_deferred_keys(self) -> set:
        """Keys whose CURRENT fold attempt sequence already paid a deferral.

        A fold defers for an admit ticket AT MOST ONCE (Review r1 P1 #2): the next attempt
        for that key either applies the ticket's decisions or classifies synchronously.
        Without it an expired-but-matching result, or any non-ok delivery, would simply
        submit another ticket and defer again -- the key would never fold."""
        deferred = getattr(self, "_admit_deferred_once", None)
        if deferred is None:
            deferred = self._admit_deferred_once = set()
        return deferred

    def _abandon_admit_key(self, key, pipeline=None) -> bool:
        """Release every admit resource held for ``key`` and count the fallback ONCE.

        Called when the key is about to classify on the training thread after having paid a
        poll for a ticket -- the defer-once gate, and the path where the pipeline died or
        poisoned itself between the submit and the retry (that one used to leak both the
        marker and the ticket)."""
        tickets, ready, _misses = self._admit_state()
        deferred = self._admit_deferred_keys()
        ticket = tickets.pop(key, None)
        ready.pop(key, None)
        if ticket is not None:
            pipeline = pipeline if pipeline is not None else getattr(self, "_fold_pipeline", None)
            if pipeline is not None:
                try:
                    pipeline.forget(_AdmitKey(key))
                except Exception:  # noqa: BLE001 - best effort; the dispatcher refunds
                    pass
            self._count_stat("fold_sidecar_admit_late")
        if key in deferred:
            deferred.discard(key)
            self._count_stat("fold_sidecar_admit_fallbacks")
            return True
        return False

    def _admit_state(self) -> tuple[dict, dict, dict]:
        tickets = getattr(self, "_admit_tickets", None)
        if tickets is None:
            tickets = self._admit_tickets = {}
        ready = getattr(self, "_admit_ready", None)
        if ready is None:
            ready = self._admit_ready = {}
        misses = getattr(self, "_admit_misses", None)
        if misses is None:
            misses = self._admit_misses = {}
        return tickets, ready, misses

    def admit_tickets_pending(self) -> int:
        """Admit tickets submitted to the sidecar whose outcome has not been routed back.

        The controller keeps draining the pipeline while this is non-zero even when no fold
        TAIL is pending, so an admit result can never be stranded in the FIFO."""
        return len(getattr(self, "_admit_tickets", None) or {})

    def deliver_admit_outcome(self, outcome) -> bool:
        """Route one `FoldOutcome` whose ticket is an admit ticket. False = not ours.

        Called by the controller's take() loop: a ticket is handed out exactly once, so the
        decisions land here or nowhere. A non-ok outcome (stale base, worker error, deadline)
        is counted and dropped -- the next fold attempt classifies synchronously."""
        ticket = getattr(outcome, "ticket", None)
        key = getattr(ticket, "key", None)
        if not isinstance(key, _AdmitKey):
            return False
        tickets, ready, _misses = self._admit_state()
        pending = tickets.pop(key.key, None)
        if pending is None or pending.ticket is not ticket:
            # A ticket this bridge already abandoned (forget) and the dispatcher finished
            # anyway: never applied, never counted as a hit.
            self._count_stat("fold_sidecar_admit_orphans")
            return True
        status = str(getattr(outcome, "status", "error"))
        if status != "ok" or outcome.result is None:
            # The REASON only: the fallback itself is counted once, by the fold attempt that
            # falls back (the defer-once gate). Counting it here too double-counted one
            # ticket (Review round 2, P2 #3).
            self._count_stat(f"fold_sidecar_admit_{status}")
            return True
        decisions = outcome.result
        if str(getattr(decisions, "witness", "")) != pending.witness:
            # Impossible through the pipeline (the sequence is matched) -- kept as the
            # last line of defence against a result reaching the wrong cohort.
            self._count_stat("fold_sidecar_admit_witness_mismatch")
            return True
        self._count_stat("fold_sidecar_admit_jobs")
        self._count_stat("fold_sidecar_admit_ms", float(getattr(ticket, "worker_ms", 0.0)))
        if len(ready) >= 256:
            ready.pop(next(iter(ready)), None)
        ready[key.key] = _PendingAdmit(
            ticket=None, witness=pending.witness, submitted_step=pending.submitted_step,
            decisions=decisions,
        )
        return True

    def abandon_admit_tickets(self, reason: str = "") -> int:
        """Drop every in-flight admit ticket (the pipeline died / is closing). The next fold
        attempt for each key classifies synchronously."""
        tickets, ready, _misses = self._admit_state()
        pipeline = getattr(self, "_fold_pipeline", None)
        dropped = 0
        for key in list(tickets):
            dropped += 1
            self._abandon_admit_key(key, pipeline)
        ready.clear()
        for key in list(self._admit_deferred_keys()):
            self._abandon_admit_key(key, pipeline)
        if dropped and reason:
            self._count_stat(f"fold_sidecar_admit_abandoned_{reason}")
        return dropped

    def _take_admit_decisions(self, ctx: "_AdmitContext", witness: str):
        """Decisions delivered for this key, iff they were computed for THIS cohort.

        The staleness witness covers the exact row set, the ledger rows admission reads, the
        policy epoch and the key's fold/lineage/apply generation: anything that moved while
        the ticket was in flight (a new row arrived, a restart re-seeded the head, a lineage
        reset re-rooted the key, the masters moved) fails the comparison and the caller
        re-classifies SYNCHRONOUSLY. Decisions are never applied to a cohort they were not
        computed for."""
        _tickets, ready, misses = self._admit_state()
        pending = ready.pop(ctx.key, None)
        if pending is None:
            return None
        if pending.witness != witness:
            self._count_stat("fold_sidecar_admit_stale")
            misses[ctx.key] = int(misses.get(ctx.key, 0)) + 1
            return None
        if int(ctx.source_step) - int(pending.submitted_step) > _admit_max_defer_steps() * 4:
            # Delivered but never consumed for many polls: the cohort this was computed for
            # is long gone even if the witness still matches. Never applied.
            self._count_stat("fold_sidecar_admit_expired")
            return None
        misses.pop(ctx.key, None)
        self._admit_deferred_keys().discard(ctx.key)
        self._count_stat("fold_sidecar_admit_hits")
        return pending.decisions

    def _submit_admit_ticket(self, pipeline, ctx: "_AdmitContext", rows, policy, ledger,
                             witness: str) -> bool:
        """Submit this cohort's classification and DEFER the fold by one poll. True = deferred.

        The trainer never blocks on the sidecar: when a ticket for this key is already in
        flight past the deferral bound, when the budget refuses the submit, when the pipeline
        is poisoned or when the key has missed too often, this returns False and the caller
        folds synchronously on the training thread."""
        from mesh.model.federated_relora_admit import AdmitJobInputs

        tickets, _ready, misses = self._admit_state()
        deferred_once = self._admit_deferred_keys()
        if ctx.key in deferred_once:
            # This key already spent a poll on a ticket for this fold. Whatever happened to
            # it (never delivered, delivered stale, delivered past its expiry, delivered as
            # an error), the fold happens NOW on the training thread.
            self._abandon_admit_key(ctx.key, pipeline)
            return False
        if int(misses.get(ctx.key, 0)) > 0:
            # Consecutive witness misses: this key's cohort keeps moving between polls, so a
            # ticket would only cost a poll. Skip the offload for as many attempts as it
            # missed, then try again (self-healing, no permanent opt-out).
            misses[ctx.key] = int(misses[ctx.key]) - 1
            self._count_stat("fold_sidecar_admit_cooldown_skips")
            return False
        if tickets.get(ctx.key) is not None:
            # Unreachable through the defer-once gate above (a submitted ticket always marks
            # the key), but a ticket left by an earlier generation must never wedge a fold:
            # abandon it and classify synchronously.
            self._abandon_admit_key(ctx.key, pipeline)
            self._count_stat("fold_sidecar_admit_fallbacks")
            return False
        inputs = AdmitJobInputs(
            rows=rows, policy=policy, ledger=ledger, witness=witness,
            admission_bytes=AdmitJobInputs.estimate_bytes(rows, ledger, policy, witness),
        )
        try:
            ticket = pipeline.submit(
                _AdmitKey(ctx.key), int(ctx.previous.base_version), None,
                step=int(ctx.source_step), job=("fold_admit", inputs),
            )
        except Exception:  # noqa: BLE001 - budget exhausted, poisoned, closed: stay synchronous
            # No ticket was submitted and no poll was paid, so this is not a fallback: the
            # fold classifies on the thread exactly as it would with the lane off.
            self._count_stat("fold_sidecar_admit_refused")
            return False
        tickets[ctx.key] = _PendingAdmit(
            ticket=ticket, witness=witness, submitted_step=int(ctx.source_step),
        )
        deferred_once.add(ctx.key)
        self._count_stat("fold_sidecar_admit_submitted")
        self._count_stat("fold_sidecar_admit_deferrals")
        return True

    def _defer_for_admit_ticket(self, ctx: "_AdmitContext") -> None:
        """Refuse THIS fold attempt cleanly: nothing was classified, so nothing is rejected.

        Every row goes back to the inbox through the controller's unconditional restore and
        the fold runs on the next poll with the ticket's decisions. No version was reserved,
        no master moved, no ACK or refusal was queued."""
        self.last_cohort_checksum_shortfall = False
        self.last_cohort_incomplete = True
        self.last_checksum_rejected_composers = set()
        self.last_checksum_rejected_participants = set()
        self.last_desync_rejected_rows = set()
        self.last_admit_deferred = True
        return None

    def _run_admit_effects(self, key, owner: int, effects) -> None:
        """Execute a classification's EFFECTS in the order the inline path produced them."""
        from mesh.model.federated_relora_admit import (
            E_ATTR_ADD, E_ATTR_MAX, E_DEFER_SINK, E_DEFER_STREAK, E_LAG_STRIKES,
            E_PREPARE_STAT, E_PRINT, E_REPAIR, E_WIRE_MIRROR, E_WIRE_STAT,
        )

        for effect in effects:
            kind = effect[0]
            if kind == E_WIRE_STAT:
                stats = self._wire_stats = getattr(self, "_wire_stats", {})
                stats[effect[1]] = stats.get(effect[1], 0.0) + float(effect[2])
            elif kind == E_WIRE_MIRROR:
                stats = self._wire_stats = getattr(self, "_wire_stats", {})
                stats[effect[1]] = float(getattr(self, effect[2], 0) or 0)
            elif kind == E_PREPARE_STAT:
                self._count_stat(effect[1], float(effect[2]))
            elif kind == E_ATTR_ADD:
                # Increment, never a snapshot write-back: these counters are BRIDGE-global
                # and another key's fold may have advanced them while the ticket was in
                # flight (Review r1 P2 #3).
                setattr(self, effect[1], int(getattr(self, effect[1], 0) or 0) + int(effect[2]))
            elif kind == E_ATTR_MAX:
                setattr(self, effect[1],
                        max(int(getattr(self, effect[1], 0) or 0), int(effect[2])))
            elif kind == E_PRINT:
                print(effect[1], flush=True)
            elif kind == E_REPAIR:
                self._request_repair(key, effect[1])
            elif kind == E_LAG_STRIKES:
                strikes = getattr(self, "_lag_repair_strikes", None)
                if strikes is None:
                    strikes = self._lag_repair_strikes = {}
                strikes[key] = int(effect[1])
            elif kind == E_DEFER_STREAK:
                streaks = getattr(self, "_owner_cohort_defer_streaks", None)
                if streaks is None:
                    streaks = self._owner_cohort_defer_streaks = {}
                streaks[key] = int(effect[1])
            elif kind == E_DEFER_SINK:
                sink = getattr(self, "repair_request_sink", None)
                if sink is not None:
                    sink(key)
                print("owner_cohort_defer_stuck=" + json.dumps({
                    "key": key.wire_key, "owner": int(owner),
                    "deferrals": int(effect[1]), "recapture_scheduled": sink is not None,
                }, sort_keys=True), flush=True)
            else:  # noqa: RET506 - an unknown effect is a programming error, never silent
                raise RuntimeError(f"unknown admit effect {kind!r}")

    @torch.no_grad()
    def apply_admit_decisions(self, ctx: "_AdmitContext", decisions, *, rows, policy, ledger):
        """Training thread: mirror the classification onto the bridge and do the DEVICE work.

        Order matches the inline path's observable behaviour: the refusal/ACK ledgers and
        the flags first (the inline path assigned them as it walked), then the effects (stat
        bumps, log lines, repair requests) in their original order, then the per-row device
        work in ADMISSION order. Gates 3/4 are evaluated over the POST-DECODE cohort by
        `finalize_admission`.

        The one classification input a pure function cannot see is whether a row DECODES to
        finite factors. Stale-slot re-anchor candidates are therefore decoded FIRST (exactly
        the rows the inline path decodes there), and if any is non-finite the cohort is
        re-classified with that row listed as such: it is then refused terminally AND stops
        covering the flat rows of its box members, which is what the inline path does and
        what a decision plan computed without it got wrong (Review r1 P1 #1)."""
        from dataclasses import replace as _replace

        from mesh.model.federated_relora_admit import (
            ADMIT_ABSOLUTE, ADMIT_DELTA, ADMIT_GENESIS_DELTA, ADMIT_PREREDUCED,
            ADMIT_REANCHOR_CANDIDATE, ADMIT_VERDICTS, DROP_AGGREGATE_DESYNC,
            DROP_BOX_COVERED_COHORT, DROP_BOX_COVERED_LEDGER, DROP_DELTA_DESYNC,
            DROP_GENESIS_DESYNC, DROP_REANCHOR_NONFINITE, PASS_A_ADMIT, PASS_A_REANCHORED,
            classify_evidence_rows, finalize_admission,
        )

        key, runtime, item, device = ctx.key, ctx.runtime, ctx.item, ctx.device
        # ---- the decode-dependent verdict, resolved to a FIXPOINT before anything lands.
        # Removing a poisoned row can un-drop a covered flat row, which may itself be a
        # stale-slot candidate, so the loop repeats (bounded by the roster) until no newly
        # decoded candidate is non-finite.
        decoded_reanchors: dict[int, torch.Tensor] = {}
        for _ in range(int(ledger.world_size) + 1):
            fresh = [d for d in decisions.order
                     if d.verdict == ADMIT_REANCHOR_CANDIDATE
                     and int(d.composer_id) not in decoded_reanchors]
            if not fresh:
                break
            poisoned: set[int] = set()
            # r37 A5: decode the WHOLE wave first (each decode is an H2D plus unpack
            # kernels), then read every verdict with one device sync. The legacy shape
            # synced inside the loop, so each row's decode waited out the previous row's
            # kernels -- N round trips for N rows. The per-row predicate is unchanged.
            _wave = [
                ctx.evidence[decision.slot].decode_factor_row(device=device).reshape(1, -1)
                for decision in fresh
            ]
            for decision, row in zip(fresh, _wave, strict=True):
                decoded_reanchors[int(decision.composer_id)] = row
            for decision, _finite in zip(fresh, finite_flags(_wave), strict=True):
                if not _finite:
                    poisoned.add(int(decision.composer_id))
            if not poisoned - set(ledger.nonfinite_slots):
                break
            ledger = _replace(
                ledger, nonfinite_slots=frozenset(set(ledger.nonfinite_slots) | poisoned))
            decisions = classify_evidence_rows(rows, policy, ledger)
            self._count_stat("fold_admit_nonfinite_reclassified")
        self.last_cohort_checksum_shortfall = bool(decisions.cohort_checksum_shortfall)
        self.last_cohort_incomplete = bool(decisions.cohort_incomplete)
        self.last_checksum_rejected_composers = set(decisions.checksum_rejected_composers)
        self.last_checksum_rejected_participants = set(decisions.checksum_rejected_participants)
        self.last_desync_rejected_rows = set(decisions.desync_identities)
        if decisions.missing_required:
            self.last_cohort_missing_required = set(decisions.missing_required)
        self._run_admit_effects(key, int(ctx.owner), decisions.effects)
        if decisions.fatal:
            raise RuntimeError(decisions.fatal)
        if decisions.refusal is not None:
            return None

        by_composer: dict[int, FederatedHeadEvidence] = {}
        for decision in decisions.pass_a:
            if decision.verdict in (PASS_A_ADMIT, PASS_A_REANCHORED):
                by_composer[int(decision.composer_id)] = ctx.evidence[decision.slot]
        client_rows_by_composer: dict[int, torch.Tensor] = {}
        prereduced_slots: set[int] = set()
        reanchor_slots: set[int] = set()
        # Rebuilt IN ADMISSION ORDER (not copied from the plan) so a non-finite re-anchor
        # refused below lands in the same position the inline path put it in.
        desync_drops: list[int] = []
        stored_anchor_rows = ctx.stored_anchor_rows
        zero_row = ctx.zero_row
        for decision in decisions.order:
            composer_id = int(decision.composer_id)
            verdict = decision.verdict
            if verdict not in ADMIT_VERDICTS:
                by_composer.pop(composer_id, None)
                if verdict in (DROP_BOX_COVERED_COHORT, DROP_BOX_COVERED_LEDGER,
                               DROP_GENESIS_DESYNC, DROP_DELTA_DESYNC,
                               DROP_REANCHOR_NONFINITE):
                    desync_drops.append(composer_id)
                elif verdict == DROP_AGGREGATE_DESYNC:
                    desync_drops.extend(int(p) for p in decision.desync_participants)
                continue
            artifact = ctx.evidence[decision.slot]
            if verdict == ADMIT_GENESIS_DELTA:
                decoded_delta = artifact.decode_factor_row(device=device).reshape(-1)
                genesis_anchor = runtime.genesis_packed_row(
                    ctx.expert_id,
                    epoch=int(decision.anchor_epoch),
                    composer_id=composer_id,
                ).to(device=device).reshape(-1)
                _gen_map = getattr(self.coordinator, "_pending_genesis_anchor_rows", None)
                if _gen_map is None:
                    _gen_map = {}
                    self.coordinator._pending_genesis_anchor_rows = _gen_map
                _gen_map.setdefault((item.runtime_index, item.expert_id), {})[composer_id] = (
                    genesis_anchor.detach().to(torch.bfloat16).cpu()
                )
                client_rows_by_composer[composer_id] = (
                    (genesis_anchor.float() + decoded_delta.float())
                    .to(torch.bfloat16)
                    .to(runtime.a_up.dtype)
                    .reshape(1, -1)
                )
            elif verdict == ADMIT_DELTA:
                decoded_delta = artifact.decode_factor_row(device=device).reshape(-1)
                _sparse_anchors = (
                    getattr(self.coordinator, "sparse_owner_factor_anchors", None) or {}
                ).get((item.runtime_index, item.expert_id))
                if _sparse_anchors is not None and composer_id in _sparse_anchors:
                    anchor_row = _sparse_anchors[composer_id].to(device=device).float()
                elif stored_anchor_rows is not None and 0 <= composer_id < stored_anchor_rows.shape[0]:
                    anchor_row = stored_anchor_rows[composer_id].to(device=device).float()
                else:
                    anchor_row = zero_row.reshape(-1).float()
                client_rows_by_composer[composer_id] = (
                    (anchor_row + decoded_delta.float())
                    .to(torch.bfloat16)
                    .to(runtime.a_up.dtype)
                    .reshape(1, -1)
                )
            elif verdict == ADMIT_PREREDUCED:
                client_rows_by_composer[composer_id] = (
                    artifact.decode_factor_row(device=device)
                    .reshape(1, -1)
                    .to(runtime.a_up.dtype)
                )
                prereduced_slots.add(composer_id)
            elif verdict == ADMIT_REANCHOR_CANDIDATE:
                # Decoded above and proven finite by the fixpoint; its counter and log line
                # were emitted with the other effects, in admission order.
                client_rows_by_composer[composer_id] = decoded_reanchors[composer_id]
                reanchor_slots.add(composer_id)
            else:   # ADMIT_ABSOLUTE
                if decision.stage_anchor_reset:
                    # STAGED, not zeroed in place: the fold can still abort after this point
                    # (review 4 residual); the aggregation zeroes its LOCAL clone.
                    _reset_slots = getattr(
                        self.coordinator, "_pending_anchor_reset_slots", None
                    )
                    if _reset_slots is None:
                        _reset_slots = {}
                        self.coordinator._pending_anchor_reset_slots = _reset_slots
                    _reset_slots.setdefault(
                        (item.runtime_index, item.expert_id), set()
                    ).add(composer_id)
                client_rows_by_composer[composer_id] = (
                    artifact.decode_factor_row(device=device).reshape(1, -1)
                )

        wire = self._wire_stats = getattr(self, "_wire_stats", {})
        final = finalize_admission(
            rows=rows,
            by_composer={c: a.manifest for c, a in by_composer.items()},
            ledger=ledger,
            policy=policy,
            desync_identities=self.last_desync_rejected_rows,
            desync_drops=desync_drops,
            checksum_rejects=int(decisions.checksum_rejects),
            checksum_rejected_participants=self.last_checksum_rejected_participants,
            desync_print_lines=float(wire.get("desync_print_lines", 0.0)),
            desync_drop_total=float(wire.get("evidence_reference_desync_drops", 0.0)),
            current_version=int(runtime.base_versions[ctx.expert_id]),
        )
        if final.pending_refusals:
            _pend = getattr(self, "_pending_refusals", None)
            if _pend is None:
                _pend = self._pending_refusals = {}
            _pend.setdefault(key, set()).update(int(c) for c in final.pending_refusals)
        self._run_admit_effects(key, int(ctx.owner), final.effects)
        if final.cohort_incomplete:
            self.last_cohort_incomplete = True
        if final.cohort_checksum_shortfall:
            self.last_cohort_checksum_shortfall = True
        if final.missing_required:
            self.last_cohort_missing_required = set(final.missing_required)
        if final.refusal is not None:
            return None
        return _AdmitResult(
            by_composer=by_composer,
            client_rows=client_rows_by_composer,
            prereduced_slots=prereduced_slots,
            reanchor_slots=reanchor_slots,
            desync_drops=desync_drops,
        )

    @torch.no_grad()
    def commit_evidence_cohort(
        self,
        *,
        key: ExpertStateKey,
        evidence: tuple[FederatedHeadEvidence | None, ...],
        source_step: int,
        activation_step: int,
        update_id: str,
        min_participants: int | None = None,
        required_participants: frozenset[int] | set[int] | None = None,
    ) -> AsyncOwnerFoldResult:
        """Fold one complete asynchronous fleet cohort at its authoritative owner.

        ``min_participants`` is the NUMERIC bar: the admitted cohort (flat
        rows count 1, node rows count their participants) must reach it.

        ``required_participants`` (owner-coverage quorum policy, 51f2
        2026-09-03): composer ids that MUST be admitted, on top of the
        numeric bar. The controller passes the OWNER-role composers on live
        owner nodes whose rows it took; every other row in the roster
        (learners, dead owner nodes' stragglers) is an optional
        contributor -- folded when admissible, silently excluded when not,
        and NEVER able to sink the fold. An owner row that fails admission
        (wrong-base checksum, reference desync, overlap) still refuses the
        fold exactly as before, so a real fork on an owner cannot be
        papered over. None keeps the historical numeric-only contract.
        """

        runtime_index, expert_id, runtime = self._runtime_for(key)
        item = _FoldItem(runtime_index, expert_id)
        owner = self.coordinator._owner(item)
        self.coordinator._require_fold_item(item)
        if self.composer_id != owner:
            raise RuntimeError("only the authoritative owner may fold LTE evidence")
        head_age_tokens = max(0, fleet_clock(runtime).tokens - fleet_clock(runtime).restarted.get(expert_id, 0))
        # Fold sub-phase timers (WP1, 2026-09-14): cumulative training-thread
        # milliseconds per phase, exported with the bridge stats as
        # relora_async_fold_phase_{admit,aggregate,apply,tail}_ms so the
        # 1-1.7 s fold-step stalls seen on the P2 rescue owners can be
        # attributed (poll_fold_ms alone cannot).
        _t_phase = time.perf_counter()

        def _phase(name: str) -> None:
            nonlocal _t_phase
            now = time.perf_counter()
            self._count_stat(f"fold_phase_{name}_ms", (now - _t_phase) * 1000.0)
            _t_phase = now

        # r37 A3: close the admit lap on EVERY exit, not only the successful one, and record
        # the device work that runs after the per-row apply (the non-finite mask, the
        # re-anchor staging, the gathered count tensors) as its own sub-timer. Without both,
        # fold_phase_admit_ms and the fold_admit_* decomposition measure different intervals
        # (Review round 4) -- and a refused attempt's admit time used to vanish entirely.
        _t_admit_post: list = [None]     # armed once the per-row apply has finished

        def _admit_done() -> None:
            now = time.perf_counter()
            if _t_admit_post[0] is not None:
                self._count_stat("fold_admit_postdecode_ms",
                                 (now - _t_admit_post[0]) * 1000.0)
                _t_admit_post[0] = None      # never counted twice, and an early refusal
                                             # (which never reached the post-decode lap)
                                             # contributes nothing to it
            _phase("admit")

        open_fleet = bool(
            getattr(getattr(self, "_expert_policy", None), "open_fleet_sparse_fold", False)
        )
        if open_fleet:
            if not evidence:
                raise ValueError("evidence roster must be non-empty")
        elif len(evidence) != self.world_size:
            raise ValueError("evidence roster must contain one slot per composer")
        if runtime.config.fold_every_tokens:
            versions = {a.manifest.fold_policy_version for a in evidence if a is not None}
            pinned_policy = fleet_clock(runtime).round_policies.get(expert_id)
            if len(versions) > 1 or (versions and pinned_policy is not None
                                    and versions != {pinned_policy}):
                raise ValueError("evidence cohort must match one pinned fold policy epoch")
        quorum = self.world_size if min_participants is None else int(min_participants)
        if open_fleet:
            if quorum < 1:
                raise ValueError("invalid asynchronous evidence quorum")
        elif not 1 <= quorum <= self.world_size:
            raise ValueError("invalid asynchronous evidence quorum")
        required_ids: frozenset[int] = (
            frozenset(int(c) for c in required_participants)
            if required_participants
            else frozenset()
        )
        if open_fleet:
            if any(c < 0 for c in required_ids):
                raise ValueError("required participants must be non-negative composer ids")
        elif any(not 0 <= c < self.world_size for c in required_ids):
            raise ValueError("required participants must be composer ids")
        # Which required composers were missing from the admitted cohort on
        # the last refusal (telemetry for the controller's shortfall print).
        self.last_cohort_missing_required: set[int] = set()
        # r37 A3: True when this attempt returned None ONLY because the cohort's admit
        # classification is in flight in the sidecar. Not a shortfall: the controller
        # re-offers every row and retries on the next poll without a cooldown.
        self.last_admit_deferred = False
        # r37 A3 sub-timers: fold_phase_admit_ms is the SUM of the authoritative-state read
        # (a full-bank checksum on a cache miss), the picklable snapshot, the row
        # classification and the device-side apply. Measuring them apart is what showed the
        # admit lap is state+device bound, not classification bound.
        _t_state = time.perf_counter()
        previous = self.read_authoritative_state(
            runtime_index=runtime_index,
            expert_id=expert_id,
        )
        self._count_stat("fold_admit_state_ms", (time.perf_counter() - _t_state) * 1000.0)
        # Issued-version watermark (Review 51f2 r2 #2): a fold starts ONLY
        # from a base at or above every version this owner ever issued.
        # Below it, a v+1 patch would re-mint a number the fleet may already
        # hold (a pending or save-lost artifact) with different bytes. The
        # repair keyframe (mints above the watermark) re-roots the key
        # first; the controller fences folds while it is scheduled. Refused
        # BEFORE any master mutation, loudly, and reported like a shortfall
        # (None -> the controller restores the roster).
        _issued = self.issued_floor(key)
        if int(previous.base_version) < int(_issued):
            self.last_cohort_checksum_shortfall = False
            self.last_cohort_incomplete = False
            self.last_checksum_rejected_composers = set()
            _wm_stats = getattr(self, "_prepare_stats", None)
            if _wm_stats is None:
                _wm_stats = self._prepare_stats = {}
            _wm_count = _wm_stats.get("fold_refused_below_watermark", 0.0) + 1.0
            _wm_stats["fold_refused_below_watermark"] = _wm_count
            if _wm_count <= 16.0 or _wm_count % 100.0 == 0.0:
                print(
                    "[federated-relora] fold REFUSED for "
                    f"{key.wire_key}: live base v{int(previous.base_version)} "
                    f"is below the issued watermark v{int(_issued)}; a repair "
                    "keyframe must re-root the key first "
                    f"(total {int(_wm_count)})",
                    flush=True,
                )
            # Structured closure (Review 51f2 r3 #2): this refusal is not a
            # wrong-base shortfall, so the controller's self-heal ladder
            # never sees it -- request the fenced, bumped repair directly.
            self._request_repair(key, "below_issued_watermark")
            _admit_done()
            return None
        import os as _os_adm

        require_checksum = (
            _os_adm.environ.get(
                "MESH_FEDERATED_RELORA_REQUIRE_BASE_CHECKSUM", "1"
            )
            == "1"
        )
        # `previous` was read once above the admission loop; nothing between
        # there and here mutates authoritative state.
        device = runtime.state.device
        zero_row = torch.zeros(
            1,
            self.coordinator.factor_width,
            dtype=runtime.a_up.dtype,
            device=device,
        )
        stored_anchor_rows = self.coordinator.owner_factor_anchors.get(
            (runtime_index, expert_id)
        )
        # Set when an all-re-anchor cohort is consumed past its deferral
        # bound: the resulting artifact is an ACK-only version bump and must
        # not mint a restart boundary (Review b019 round-3 M7).
        _forced_reanchor_consume = False
        # Fresh derivation per attempt: a slot staged by an ABORTED attempt
        # must not zero an anchor in a later fold whose rows are different
        # (each attempt re-validates every row and re-stages below).
        _stale_reset_map = getattr(
            self.coordinator, "_pending_anchor_reset_slots", None
        )
        if _stale_reset_map is not None:
            _stale_reset_map.pop((item.runtime_index, item.expert_id), None)
        _stale_genesis_map = getattr(
            self.coordinator, "_pending_genesis_anchor_rows", None
        )
        if _stale_genesis_map is not None:
            _stale_genesis_map.pop((item.runtime_index, item.expert_id), None)
        _admit_ctx = _AdmitContext(
            key=key,
            evidence=evidence,
            runtime_index=runtime_index,
            expert_id=expert_id,
            runtime=runtime,
            item=item,
            owner=int(owner),
            previous=previous,
            quorum=int(quorum),
            required_ids=required_ids,
            require_checksum=bool(require_checksum),
            device=device,
            zero_row=zero_row,
            stored_anchor_rows=stored_anchor_rows,
            source_step=int(source_step),
        )
        # r37 A3: admission = a PURE classification (classify_evidence_rows, optionally in
        # the fold sidecar) + an on-thread apply that performs the ledger writes and the
        # device-side anchor reconstruction. ADMIT_SPLIT=0 restores the pre-r37 inline path
        # byte for byte (kept for the differential test and for a one-flag rollback).
        _admitted = (
            self._admit_cohort_legacy(_admit_ctx)
            if _os_adm.environ.get("MESH_FEDERATED_RELORA_FOLD_ADMIT_SPLIT", "1") == "0"
            else self._admit_cohort_split(_admit_ctx)
        )
        if _admitted is None:
            _admit_done()
            return None
        by_composer = _admitted.by_composer
        client_rows_by_composer = _admitted.client_rows
        prereduced_slots = _admitted.prereduced_slots
        reanchor_slots = _admitted.reanchor_slots
        desync_drops = _admitted.desync_drops
        _t_admit_post[0] = time.perf_counter()   # everything below is the post-decode lap

        def _admitted_participants() -> set[int]:
            """Participants of the ADMITTED cohort (a node/box row votes for its members).

            Both admission paths close over their own copy while they run; the post-decode
            owner-coverage check below needs it over the FINAL cohort."""
            admitted: set[int] = set()
            for slot_id, a in by_composer.items():
                parts = a.manifest.participants
                if parts:
                    admitted.update(int(p) for p in parts)
                else:
                    admitted.add(int(slot_id))
            return admitted
        # Effective-participation mask (Review ae65 r11 #1 / r12 #2): rows
        # whose decoded factors are non-finite get masked by the
        # aggregation -- their anchors never settle and they must never be
        # positively ACKed. Computed ONCE here; the ACK build and stale
        # walk reuse it.
        # r37 A5: ONE stacked device read for the whole cohort instead of one per row.
        _mask_items = list(client_rows_by_composer.items())
        _masked_nonfinite: set[int] = {
            int(composer_id)
            for (composer_id, _crow), _finite in zip(
                _mask_items, finite_flags([row for _c, row in _mask_items]), strict=True
            )
            if not _finite
        }
        _ug = getattr(self, "update_guards", None)
        if _ug is not None:
            _ug.filter_decoded_rows(key, client_rows_by_composer, by_composer, _masked_nonfinite)
        if (
            runtime.config.merge_rule == "owner_full_control_variate"
            and int(owner) in _masked_nonfinite
        ):
            # A masked OWNER row zeroes the ENTIRE fleet correction under
            # owner-CV; committing would settle and positively ACK healthy
            # members whose learning was never applied -- irrecoverable
            # loss (Review r12 #2 repro). Abort: no artifact, no ACKs,
            # every row retained for the next attempt.
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["cv_owner_masked_aborts"] = (
                self._wire_stats.get("cv_owner_masked_aborts", 0.0) + 1.0
            )
            _admit_done()
            return None
        if required_ids and _masked_nonfinite:
            # Owner coverage after masking (Review r2 #3): a required row
            # whose decoded factors are non-finite is admitted by the
            # cohort check but contributes nothing, so a fold whose ONLY
            # admitted owner rows are masked would be learner-only in
            # effect. Masked rows are quarantine, not a fork -- they are
            # exempt like a terminal drop -- but the floor "at least one
            # required owner actually contributes" must hold post-mask.
            _masked_parts: set[int] = set()
            for slot_id in _masked_nonfinite:
                _row = by_composer.get(int(slot_id))
                _parts = _row.manifest.participants if _row is not None else ()
                if _parts:
                    _masked_parts.update(int(p) for p in _parts)
                else:
                    _masked_parts.add(int(slot_id))
            if not ((required_ids & _admitted_participants()) - _masked_parts):
                self.last_cohort_incomplete = True
                self.last_cohort_missing_required = set(
                    required_ids & _masked_parts
                )
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["owner_coverage_masked_aborts"] = (
                    self._wire_stats.get("owner_coverage_masked_aborts", 0.0)
                    + 1.0
                )
                _admit_done()
                return None
        _defer_map = getattr(self, "_reanchor_only_deferrals", None)
        if _defer_map is None:
            _defer_map = self._reanchor_only_deferrals = {}
        if by_composer and all(
            int(composer_id) in reanchor_slots for composer_id in by_composer
        ):
            # Every admitted row is a re-anchor: nothing would participate
            # in the merge (the aggregation refuses an empty participant
            # set). Hold the cohort -- the rows stay in the inbox, neither
            # refused nor evicted -- until a contributing row joins them,
            # for a BOUNDED number of attempts (Review b019 round-2 #6: the
            # controller restores the cohort on every None, so an all-
            # re-anchor healing cohort deferred forever). Past the bound
            # the rows are consumed as zero-contribution re-anchors anyway:
            # each finite row participates against ITSELF (staged as its
            # own subtraction anchor, so its delta is exactly zero and the
            # aggregation's own writeback settles its slot to the row).
            self._wire_stats = getattr(self, "_wire_stats", {})
            _deferred = int(_defer_map.get(key, 0)) + 1
            if _deferred < _reanchor_only_deferral_limit():
                _defer_map[key] = _deferred
                self.last_cohort_incomplete = True
                self._wire_stats["reanchor_only_cohort_deferrals"] = (
                    self._wire_stats.get(
                        "reanchor_only_cohort_deferrals", 0.0
                    )
                    + 1.0
                )
                _admit_done()
                return None
            _defer_map.pop(key, None)
            _gen_map = getattr(
                self.coordinator, "_pending_genesis_anchor_rows", None
            )
            if _gen_map is None:
                _gen_map = {}
                self.coordinator._pending_genesis_anchor_rows = _gen_map
            for _rc in sorted(reanchor_slots):
                if int(_rc) in _masked_nonfinite:
                    continue
                _gen_map.setdefault(
                    (item.runtime_index, item.expert_id), {}
                )[int(_rc)] = (
                    client_rows_by_composer[int(_rc)]
                    .detach()
                    .reshape(-1)
                    .cpu()
                )
                reanchor_slots.discard(int(_rc))
            if all(
                int(composer_id) in reanchor_slots
                for composer_id in by_composer
            ):
                # Every row non-finite (Review b019 round-3 M8): holding
                # would loop forever (the controller restores the identical
                # roster and pending-gated senders cannot replace it).
                # Evict the poisoned rows TERMINALLY by identity so they are
                # not restored, and queue -2 refusals so the next real fold
                # tells their senders to resync. Anchors never settle for
                # them (masked); nothing is positively ACKed.
                _pend = getattr(self, "_pending_refusals", None)
                if _pend is None:
                    _pend = self._pending_refusals = {}
                for composer_id, poisoned in tuple(by_composer.items()):
                    try:
                        self.last_desync_rejected_rows.add(
                            str(poisoned.manifest.idempotency_key)
                        )
                    except Exception:  # noqa: BLE001 - telemetry only
                        pass
                    _pend.setdefault(key, set()).add(int(composer_id))
                    by_composer.pop(composer_id, None)
                self._wire_stats["reanchor_only_cohorts_poisoned"] = (
                    self._wire_stats.get("reanchor_only_cohorts_poisoned", 0.0)
                    + 1.0
                )
                self.last_cohort_incomplete = True
                _admit_done()
                return None
            _forced_reanchor_consume = True
            self._wire_stats["reanchor_only_cohorts_consumed"] = (
                self._wire_stats.get("reanchor_only_cohorts_consumed", 0.0)
                + 1.0
            )
        else:
            _defer_map.pop(key, None)
        if open_fleet:
            slot_ids: tuple[int, ...] = tuple(sorted(int(c) for c in by_composer.keys()))
        else:
            slot_ids = tuple(range(self.world_size))
        gathered = [
            client_rows_by_composer.get(composer_id, zero_row)
            for composer_id in slot_ids
        ]
        # r37 A5: ONE host tensor, ONE host->device copy. The legacy shape was
        # `world_size` separate `torch.tensor([...], device=cuda)` calls -- one pageable
        # H2D per composer for one integer each, on the training thread, inside the admit
        # lap. The aggregate takes the (world_size, items) tensor directly and moves it
        # once; it also validates the counts on the HOST, so the non-negative check stops
        # being a device sync. `0` restores the per-composer device tensors.
        from mesh.runtime.expert_sync_scale import (
            stale_lag_alpha as _stale_lag_alpha,
            stale_lag_effective_count as _stale_lag_effective_count,
        )

        _lag_alpha = _stale_lag_alpha(getattr(self, "_expert_policy", None))
        _lag_weighting = str(getattr(runtime.config, "merge_weighting", "sqrt_assignment"))
        _cur_base_v = int(previous.base_version)
        _lag_weighted_cnt = 0
        _counts_rows = []
        for composer_id in slot_ids:
            if composer_id in by_composer:
                _art = by_composer[composer_id]
                _raw_cnt = int(_art.manifest.assignment_count)
                if _lag_alpha > 0.0:
                    _row_lag = max(0, _cur_base_v - int(_art.manifest.base_version))
                    if _row_lag > 0 and _raw_cnt > 0:
                        _raw_cnt = _stale_lag_effective_count(
                            _raw_cnt, _row_lag, alpha=_lag_alpha, weighting=_lag_weighting,
                        )
                        _lag_weighted_cnt += 1
                _counts_rows.append([_raw_cnt])
            else:
                _counts_rows.append([0])
        if _lag_weighted_cnt > 0:
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["stale_lag_weighted_rows"] = (
                self._wire_stats.get("stale_lag_weighted_rows", 0.0)
                + float(_lag_weighted_cnt)
            )
        if os.environ.get("MESH_FEDERATED_RELORA_FOLD_COUNTS_HOST", "1") != "0":
            gathered_counts = torch.tensor(_counts_rows, dtype=torch.int64, device="cpu")
        else:
            gathered_counts = [
                torch.tensor(row, dtype=torch.int64, device=device)
                for row in _counts_rows
            ]
        # Version reservation + fold-in-progress fence (start022 fork
        # postmortem, 2026-09-09): everything below mutates masters,
        # anchors and quantization state. Reserve base+1 under the issue
        # lock so the poll-thread repair/census pump cannot mint it with
        # the pre-fold bytes meanwhile (encode_keyframe raises
        # FoldInProgress until the controller self-stages this artifact).
        # A reservation refusal means a keyframe re-labelled the base since
        # the watermark check above: refuse BEFORE any mutation (the
        # controller restores the cohort) and request the fenced repair.
        if not self.reserve_fold_version(key, int(previous.base_version) + 1):
            self.last_cohort_checksum_shortfall = False
            self.last_cohort_incomplete = False
            self.last_checksum_rejected_composers = set()
            _rv_stats = getattr(self, "_prepare_stats", None)
            if _rv_stats is None:
                _rv_stats = self._prepare_stats = {}
            _rv_stats["fold_refused_version_reserved"] = (
                _rv_stats.get("fold_refused_version_reserved", 0.0) + 1.0
            )
            self._request_repair(key, "version_reserved")
            _admit_done()
            return None
        _admit_done()
        if (
            runtime.config.merge_rule == "owner_full_control_variate"
            and (runtime_index, expert_id)
            not in self.coordinator.pending_owner_full_targets
        ):
            local_id = runtime.state.lid_of[expert_id]
            targets = [runtime.state.masters_up[local_id]]
            if runtime.has_gate:
                targets.append(runtime.state.masters_gate[local_id])
            targets.append(runtime.state.masters_dn[local_id])
            self.coordinator.stage_owner_full_target(
                runtime_index=runtime_index,
                expert_id=expert_id,
                base_version=previous.base_version,
                matrices=tuple(targets),
            )
        pre_anchored_mask = None
        row_multiplicity = None
        # BOX ROWS (WP11): flat rows carrying their box's participants vote
        # once per member in a uniform merge, exactly like a node row (their
        # counts are already the box sums for an assignment-weighted merge);
        # unlike node rows they are ordinary anchored rows (no pre-anchoring).
        _box_slots = {
            int(c)
            for c, a in by_composer.items()
            if int(c) not in prereduced_slots and a.manifest.participants
        }
        self._box_rows_admitted[key] = {
            int(c): (
                tuple(int(pp) for pp in by_composer[c].manifest.participants),
                int(by_composer[c].manifest.source_step),
            )
            for c in _box_slots
        }
        if prereduced_slots:
            pre_anchored_mask = torch.tensor(
                [
                    [composer_id in prereduced_slots]
                    for composer_id in slot_ids
                ],
                dtype=torch.bool,
                device=device,
            )
        row_sqrt_counts = None
        if _box_slots:
            # Review round 6 #4: under sqrt_assignment a box row weighs the sum
            # of its members' sqrt counts (their identical flat rows' weight)
            row_sqrt_counts = torch.tensor(
                [
                    [
                        float(
                            sum(
                                float(max(0, int(c))) ** 0.5
                                for c in by_composer[composer_id].manifest.participant_counts
                            )
                        )
                        if composer_id in _box_slots
                        and by_composer[composer_id].manifest.participant_counts
                        else 0.0
                    ]
                    for composer_id in slot_ids
                ],
                dtype=torch.float64,
                device=device,
            )
        if prereduced_slots or _box_slots:
            row_multiplicity = torch.tensor(
                [
                    [
                        float(
                            max(
                                1,
                                len(
                                    by_composer[
                                        composer_id
                                    ].manifest.participants
                                ),
                            )
                        )
                        if composer_id in by_composer
                        else 1.0
                    ]
                    for composer_id in slot_ids
                ],
                dtype=torch.float64,
                device=device,
            )
        deltas, _agreement = self.coordinator._aggregate_owner_deltas(
            [item],
            gathered,
            gathered_counts,
            participant_mask=torch.tensor(
                [
                    [
                        composer_id in by_composer
                        # Re-anchored absolutes are consumed (ACKed,
                        # anchored, un-staled) but contribute nothing.
                        and int(composer_id) not in reanchor_slots
                    ]
                    for composer_id in slot_ids
                ],
                dtype=torch.bool,
                device=device,
            ),
            pre_anchored_mask=pre_anchored_mask,
            row_multiplicity=row_multiplicity,
            row_sqrt_counts=row_sqrt_counts,
            contributor_ids=slot_ids if open_fleet else None,
        )
        try:   # r36: keep the agreement statistics for the fold telemetry (async path dropped them)
            if not hasattr(self, "_pending_fold_agreement"):
                self._pending_fold_agreement = {}
            self._pending_fold_agreement.pop(key, None)
            if len(self._pending_fold_agreement) >= 512:
                self._pending_fold_agreement.pop(next(iter(self._pending_fold_agreement)), None)
            self._pending_fold_agreement[key] = dict(_agreement) if _agreement else None
        except Exception:  # noqa: BLE001
            pass
        if reanchor_slots:
            _staged_sparse_map = getattr(
                self.coordinator, "_staged_sparse_owner_factor_anchors", None
            )
            _staged_map = getattr(
                self.coordinator, "_staged_owner_factor_anchors", None
            )
            _staged_rows = (
                _staged_map.get((runtime_index, expert_id))
                if _staged_map
                else None
            )
            _staged_sparse = (
                _staged_sparse_map.get((runtime_index, expert_id))
                if _staged_sparse_map is not None
                else None
            )
            if _staged_sparse is not None or _staged_rows is not None:
                for _rc in reanchor_slots:
                    if int(_rc) in _masked_nonfinite:
                        self._wire_stats = getattr(self, "_wire_stats", {})
                        self._wire_stats[
                            "stale_slot_reanchor_nonfinite_withheld"
                        ] = (
                            self._wire_stats.get(
                                "stale_slot_reanchor_nonfinite_withheld",
                                0.0,
                            )
                            + 1.0
                        )
                        continue
                    if _staged_sparse is not None:
                        _staged_sparse[int(_rc)] = (
                            client_rows_by_composer[int(_rc)]
                            .detach()
                            .reshape(-1)
                            .to(device="cpu", dtype=runtime.a_up.dtype)
                            .clone()
                        )
                    elif _staged_rows is not None and 0 <= int(_rc) < _staged_rows.shape[0]:
                        _staged_rows[int(_rc)] = (
                            client_rows_by_composer[int(_rc)]
                            .detach()
                            .reshape(-1)
                            .to(
                                device=_staged_rows.device,
                                dtype=_staged_rows.dtype,
                            )
                        )
        matrix_deltas = deltas[0]
        # Count only rows used by aggregation, not the pre-admission inbox
        # or ACKs (re-anchor-only rows are ACKed without contributing).
        # Forced recovery removes finite rows from reanchor_slots so they can
        # aggregate against themselves; their accepted learning remains zero.
        accepted_assignment_total = None
        if runtime.config.fold_every_tokens:
            accepted_assignment_total = 0 if _forced_reanchor_consume else sum(
                int(a.manifest.assignment_count)
                for cid, a in by_composer.items()
                if cid not in reanchor_slots and cid not in _masked_nonfinite
            )
        delta_norm = sum(
            float(delta.square().sum().item()) for delta in matrix_deltas
        ) ** 0.5
        _phase("aggregate")
        # Background fold pipeline: capture the pre-apply state so a tail that
        # can never be committed is rolled back instead of leaving the masters
        # advanced with no artifact (Review round 2, #3). Synchronous path: no.
        # Decided ONCE, here, for the whole commit (Review round 3, #3): every
        # path that can end in a tail failure -- the worker, the submission
        # fallback, a pipeline that poisons itself between here and the tail
        # -- carries the rollback state and takes the guarded route.
        _pipeline = self._fold_pipeline_for(runtime)
        # r33 round 6: the synchronous path carries the rollback state and the transaction too --
        # a failure anywhere after the apply (partial apply, requantize, encode, issuance) resolves
        # through the transaction: masters restored byte for byte, the cohort's rows re-offered
        _rollback_state = self._capture_fold_rollback_state(item, runtime)
        # Review round 5 (#3): the fold TRANSACTION is allocated and registered
        # BEFORE the apply. Nothing sits between "masters moved" and
        # "transaction registered": an apply that raises midway, a failing
        # anchor settle, a failing ledger update all resolve through the
        # transaction (rollback to the pre-apply copies); the controller
        # refuses checkpoint readiness while it is open. It closes on the
        # non-finite skip (masters untouched), on issuance, rollback or
        # discard.
        _txn = None
        if True:   # r33 round 6: registered for BOTH paths (see the rollback capture above)
            from mesh.runtime.fold_cadence import stage_schedule
            _txn = PendingOwnerFold(
                accepted_assignment_total=accepted_assignment_total,
                fleet_clock_state=publication_clock(runtime, expert_id),
                rewarm_token_length=self.coordinator.optimizer._rewarm_duration_tokens(runtime),
                reference_window_tokens=stage_schedule(runtime.config, getattr(runtime, "cadence_accum_now", 0))["window_tokens"],
                key=key,
                item=item,
                ticket=None,
                previous=previous,
                source_step=int(source_step),
                activation_step=int(activation_step),
                update_id=str(update_id),
                contribution_sequences=torch.full((self.world_size,), -1, dtype=torch.int64),
                delta_norm=float(delta_norm),
                applied_delta_norm=0.0,
                owner_full_delta_norm=0.0,
                authoritative_delta_norm=0.0,
                restart_after_apply=False,
                noop_watermark={},
                participation=(),
                rollback=_rollback_state,
                lineage_epoch=int(self.lineage_epoch(key)),
            )
            self._register_fold_transaction(_txn)
        # r33 round 5/6: the per-key apply generation is bumped BEFORE the first possible write
        # (a partial apply that raises midway still counts as "moved"); the non-finite skip below
        # (masters untouched by contract) takes it back
        _gens = getattr(self, "_apply_generations", None)
        if _gens is None:
            _gens = self._apply_generations = {}
        _gens[key] = int(_gens.get(key, 0)) + 1
        _apply_result = self.coordinator._apply_owner_delta(
            item, *matrix_deltas
        )
        if _apply_result is None:
            _gens[key] = max(0, int(_gens.get(key, 0)) - 1)
        # Settle the anchor staged by aggregation in the SAME transaction as
        # the model commit (Review review 3, blocker 3). On the skip below we
        # return None: no state artifact is published, so no sender is ACKed
        # and every reference stays put -- rolling the anchor back is what
        # keeps the two sides consistent and preserves the rejected window's
        # mass for the next fold. Committing it here (the old behaviour) lost
        # that mass permanently while the senders advanced nothing.
        self.coordinator._settle_owner_factor_anchor(
            item, commit=_apply_result is not None
        )
        if _apply_result is not None:
            # Reset-generation ledger, recorded IMMEDIATELY after the
            # settle that rewrote the durable anchors (Review ae65 r10
            # residual): an exception anywhere later in this commit tail
            # then takes the safe _already_zeroed path on the retried row
            # instead of re-zeroing the just-healed slot. Participation-
            # coupled: a non-finite row was masked by the aggregation (its
            # anchor did NOT settle), so its generation is not recorded
            # (Review r10 #1).
            for _rc_id, _rc_artifact in by_composer.items():
                _rc_manifest = _rc_artifact.manifest
                if not bool(getattr(_rc_manifest, "anchor_reset", False)):
                    continue
                _rg = int(getattr(_rc_manifest, "reset_generation", -1))
                _row = client_rows_by_composer.get(int(_rc_id))
                # r37 A5: `_masked_nonfinite` IS this predicate, computed once for the
                # cohort above; `client_rows_by_composer` is not mutated in between, so
                # re-reading the device per anchor-reset row only re-synced the thread.
                if (
                    _rg >= 0
                    and _row is not None
                    and int(_rc_id) not in _masked_nonfinite
                ):
                    _zeroed_ledger = getattr(
                        self, "_reset_zeroed_generations", None
                    )
                    if _zeroed_ledger is None:
                        _zeroed_ledger = (
                            self._reset_zeroed_generations
                        ) = {}
                    _zeroed_ledger[(key, int(_rc_id))] = _rg
        _phase("apply")
        if _apply_result is None:
            # Non-finite merged update: the coordinator skipped the fold and
            # kept the expert's previous authoritative state (see
            # federated_relora.py, MESH_FEDERATED_RELORA_SKIP_NONFINITE_FOLD).
            # Abort THIS cohort commit the same way -- unpacking None here
            # killed a fleet at step 380 (c24prod-08051310, a bad GPU emitting
            # non-finite values into evidence). The skip is the contract;
            # honor it at every level. The coordinator kept the previous
            # state, so the reserved version is released with the fence.
            if _txn is not None:
                self._close_fold_transaction(key, _txn)  # masters untouched
            self.fold_aborted(key)
            return None
        # KNOWN GAP (Review review 2, P1 #8, deferred 2026-08-23): the sync
        # driver `maybe_fold` applies `restart_every_folds` (ReLoRA periodic
        # head restart) here; the async owner fold does NOT. So under async,
        # RESTART_EVERY behaves as 0 (no periodic restart) -- a known-stable
        # configuration, NOT corruption. Enabling it needs fleet-consistent
        # restart epochs (every node must restart the same key at the same
        # fold), which the staggered async path cannot guarantee without the
        # same epoch machinery the token-fold work introduces. Tracked; do
        # not bolt in per-owner restarts (they would fork the base per node).
        (
            applied_delta_norm,
            owner_full_delta_norm,
            authoritative_delta_norm,
        ) = _apply_result
        if _txn is not None:
            # The transaction was registered before the apply; now that the
            # apply reported, carry its norms (telemetry of the result).
            _txn.applied_delta_norm = float(applied_delta_norm)
            _txn.owner_full_delta_norm = float(owner_full_delta_norm)
            _txn.authoritative_delta_norm = float(authoritative_delta_norm)
        # Background fold pipeline (WP1, 2026-09-14): with the masters applied
        # and the anchor settled above (the transactional part, training
        # thread), the TAIL -- requantize + patch encode -- is pure. When the
        # pipeline is enabled for this runtime the tail runs on its worker
        # from SNAPSHOTS taken here, and the artifact is issued at a later
        # model-safe boundary (`finish_pending_fold`). Off (default): the
        # synchronous tail below, byte for byte the shipped behaviour.
        _tail_inputs = None
        # (_pipeline was decided before the apply, with the rollback capture;
        # the master snapshot is taken inside the guarded transaction below.)
        if _pipeline is not None:
            codes = alpha_values = quant = carry = carry_metrics = None
            new_codes = new_alphas = None
            alpha_changed = False
        else:
            codes, alpha_values, quant = self.coordinator._requantize_item(
                item,
                permit_scale_update=True,
                previous_codes=previous.codes,
            )
            carry, carry_metrics = self.coordinator._canonical_carry_row(
                item,
                codes,
                alpha_values,
            )
            new_codes = torch.cat(tuple(code.reshape(-1) for code in codes))
            new_alphas = _flatten_alphas(alpha_values, device=device, row_scales=runtime.scale_rows is not None)
            alpha_changed = bool(torch.any(new_alphas != previous.alphas))
        sequence_values = [-1] * self.world_size
        sparse_seq_updates: dict[int, int] = {}
        for composer_id, cohort_artifact in by_composer.items():
            cohort_manifest = cohort_artifact.manifest
            if int(composer_id) in _masked_nonfinite:
                continue
            _allow_var_contrib = bool(getattr(self, "allow_variable_contributor_count", False))
            if cohort_manifest.semantics == "delta_prereduced":
                for participant, participant_sequence in zip(
                    cohort_manifest.participants,
                    cohort_manifest.participant_sequences,
                    strict=True,
                ):
                    p_int = int(participant)
                    if 0 <= p_int < len(sequence_values):
                        sequence_values[p_int] = int(participant_sequence)
                    elif _allow_var_contrib or bool(
                        getattr(getattr(self, "_expert_policy", None), "open_fleet_sparse_fold", False)
                    ):
                        sparse_seq_updates[p_int] = int(participant_sequence)
                    else:
                        sequence_values[p_int] = int(participant_sequence)
            else:
                c_int = int(composer_id)
                if 0 <= c_int < len(sequence_values):
                    sequence_values[c_int] = int(cohort_manifest.snapshot_sequence)
                elif _allow_var_contrib or bool(
                    getattr(getattr(self, "_expert_policy", None), "open_fleet_sparse_fold", False)
                ):
                    sparse_seq_updates[c_int] = int(cohort_manifest.snapshot_sequence)
                else:
                    sequence_values[c_int] = int(cohort_manifest.snapshot_sequence)
        # Explicit refusal signal (2026-08-23): a composer whose delta was
        # dropped for reference desync gets -2, not -1, so its sender evicts
        # the refused upload and resyncs instead of retaining it.
        _pend = getattr(self, "_pending_refusals", None) or {}
        _refused_all = set(int(c) for c in desync_drops) | set(_pend.get(key, ()))
        for _refused in _refused_all:
            if 0 <= int(_refused) < len(sequence_values):
                # only override an ABSENT slot: if this composer's newer row
                # was consumed in this very fold, that supersedes the refusal
                if sequence_values[int(_refused)] < 0:
                    sequence_values[int(_refused)] = -2
        if key in _pend:
            _pend.pop(key, None)
        contribution_sequences = torch.tensor(
            sequence_values,
            dtype=torch.int64,
        )
        # Coordinated async ReLoRA restart (closes the P1 #8 gap; 2026-08-23).
        # The SYNC driver's predicate is fold_number = epochs+1 with
        # restart at fold_number % restart_every_folds == 0; under async the
        # per-key fold count IS the version, so new_version carries the same
        # meaning on every node. The flag rides the artifact and every
        # receiver -- owner included -- executes the head restart AFTER
        # installing the new base (see _apply_restart_after_install), which
        # makes the restart fleet-coordinated per key without any extra
        # round trip. The dormant-triad verdict (RESTART_EVERY=8, REWARM=48)
        # measured ~one composer-doubling of quality at C=32; this is the
        # lever that was silently inert under async.
        _restart_every = int(
            getattr(runtime.config, "restart_every_folds", 0) or 0
        )
        _new_version = previous.base_version + 1
        _restart_after_apply = (
            _restart_every > 0
            # WP4 (2026-09-14): the SAME per-key rule as the sync driver
            # (periodic_restart_due with the key's restart phase), so restart
            # spreading holds under async where production runs.
            and periodic_restart_due(
                int(_new_version), self._restart_phase_for(key), _restart_every
            )
            # An ACK-only re-anchor bump folds no learner evidence: it must
            # not introduce a restart boundary (round-3 M7). Like a repair
            # keyframe, it advertises the boundary at/below the PREVIOUS
            # version; the next contributing fold executes a deferred one.
            and not _forced_reanchor_consume
        )
        if runtime.config.fold_every_tokens and runtime.config.restart_every_tokens:
            from mesh.runtime.fold_cadence import token_restart_due
            _restart_after_apply = token_restart_due(runtime, expert_id) and not _forced_reanchor_consume
        if getattr(self, "restart_drain_lane", None) is not None:
            _restart_after_apply = (getattr(self, "_drain_committing_key", None) == key
                                    and getattr(self, "_drain_commit_restart", True))
        if _pipeline is not None:
            # Review round 3/4 (#3): EVERYTHING after the apply -- the ACK
            # context, the master snapshot, the submission -- runs inside the
            # registered transaction. Any failure here is recovered the same
            # way as a failed worker tail: retry synchronously against the
            # live masters (when the ACK context is complete), else roll back;
            # a None return takes the caller's abort path (reservation
            # released, the cohort's evidence re-offered). If recovery itself
            # fails the transaction stays open and blocks checkpoint
            # readiness until the controller resolves it.
            pending = _txn
            try:
                _noop_kwargs = (
                    self._noop_restart_watermark(key, int(previous.base_version))
                    if _forced_reanchor_consume
                    else {}
                )
                participation = tuple(
                    (
                        int(composer_id),
                        str(cohort_artifact.manifest.semantics),
                        tuple(int(p) for p in (cohort_artifact.manifest.participants or ())),
                        int(composer_id) in _masked_nonfinite,
                    )
                    for composer_id, cohort_artifact in by_composer.items()
                )
                pending.contribution_sequences = contribution_sequences
                pending.restart_after_apply = bool(_restart_after_apply)
                pending.noop_watermark = dict(_noop_kwargs)
                pending.participation = participation
                pending.prepared = True
                # The deferred tail records the same per-contributor sequences the
                # inline fold records (the name was read there without being defined).
                pending.sparse_seq_updates = dict(sparse_seq_updates)
                _snapshot = self._snapshot_fold_tail_inputs(item, runtime, previous)
                _inputs = replace(
                    _snapshot,
                    base_version=int(previous.base_version),
                    new_version=int(_new_version),
                    previous_scale_version=int(previous.scale_version),
                    contribution_sequences=contribution_sequences.clone(),
                    restart_after_apply=bool(_restart_after_apply),
                )
                try:
                    _submit_kwargs = {"step": int(source_step)}
                    if hasattr(_pipeline, "sidecar_alive"):
                        _submit_kwargs["job"] = ("fold_tail", _inputs)   # r34: runs in the sidecar process
                    pending.ticket = _pipeline.submit(
                        key,
                        int(previous.base_version),
                        _qual_fold_tail_compute(lambda: _compute_fold_tail(_inputs), key),
                        **_submit_kwargs,
                    )
                except Exception:
                    self._count_stat("fold_tail_submit_failed")
                    raise
            except Exception as _prepare_error:  # noqa: BLE001 - never lose an applied fold
                self._count_stat("fold_tail_prepare_failed")
                print(
                    "[fold-pipeline] post-apply preparation for "
                    f"{key.wire_key} failed ({_prepare_error!r}); recovering "
                    "synchronously (retry, else rollback)",
                    flush=True,
                )
                result = self.recover_deferred_fold_tail(
                    pending, f"post-apply preparation failed: {_prepare_error!r}"
                )
                if result is not None:
                    getattr(self, "_owner_cohort_defer_streaks", {}).pop(key, None)
                _phase("tail")
                return result
            self._count_stat("fold_tail_deferred")
            getattr(self, "_owner_cohort_defer_streaks", {}).pop(key, None)
            _phase("tail")
            return pending
        try:
            artifact = self._create_fold_artifact(
                    previous,
                    new_codes=new_codes,
                    new_alphas=new_alphas,
                    new_carry=carry,
                    new_version=_new_version,
                new_scale_version=previous.scale_version + int(alpha_changed),
                contribution_sequences=contribution_sequences,
                source_step=source_step,
                activation_step=activation_step,
                update_id=update_id,
                restart_after_apply=_restart_after_apply,
                # An ACK-only bump advertises the boundary this owner has
                # actually EXECUTED (round-4 M4): "at/below the previous
                # version" let two consecutive no-op bumps (or a repair bump
                # followed by one) execute a boundary no contributing fold
                # ever crossed.
                **(
                    self._noop_restart_watermark(key, int(previous.base_version))
                    if _forced_reanchor_consume
                    else {}
                ),
            )
        except IssuedVersionCollision as collision:
            # Bug guard (the fence makes this unreachable): never publish a
            # colliding number. r33 round 6: the transaction rolls the masters
            # back (the caller re-offers the cohort); the fenced repair re-roots the key.
            if _txn is not None:
                try:
                    self.rollback_deferred_fold(_txn, "version collision")
                except Exception as _rb:  # noqa: BLE001 - r33 round 7: an unresolved rollback is NOT
                    # an ordinary refusal (the caller would re-offer over moved masters): raise, the
                    # controller's commit guard resolves/quarantines the key with the transaction open
                    raise RuntimeError(
                        f"fold artifact refused for {key.wire_key} ({collision}) and the rollback failed: {_rb!r}"
                    ) from _rb
            self.fold_aborted(key)
            print(
                f"[federated-relora] fold artifact REFUSED for {key.wire_key}: "
                f"{collision}",
                flush=True,
            )
            self._request_repair(key, "version_collision")
            return None
        # ASYNC_EXPERT_LANE_V2 §2.1: the base this fold superseded joins the
        # lineage ring, so evidence captured against it can still re-anchor
        # into the next few folds. Newest last, trimmed to the lag bound;
        # one entry per version (a conflict is refused loudly, never a
        # silent duplicate -- Review 51f2 r2 #3).
        self._lineage_append(
            key, int(previous.base_version), str(previous.checksum)
        )
        # Record what this fold consumed: composers absent from the cohort
        # keep their previous consumed sequence (their reference is intact).
        consumed = self._consumed_evidence_sequences.get(key)
        if consumed is None:
            consumed = torch.full((self.world_size,), -1, dtype=torch.int64)
            self._consumed_evidence_sequences[key] = consumed
        participated = contribution_sequences >= 0
        consumed[participated] = contribution_sequences[participated]
        if sparse_seq_updates:
            import collections as _collections

            sparse_map = getattr(self, "_sparse_consumed_sequences", None)
            if sparse_map is None:
                sparse_map = self._sparse_consumed_sequences = {}
            key_lru = sparse_map.get(key)
            if key_lru is None:
                key_lru = sparse_map[key] = _collections.OrderedDict()
            for scid, sseq in sparse_seq_updates.items():
                key_lru[int(scid)] = int(sseq)
                key_lru.move_to_end(int(scid))
            while len(key_lru) > 4096:
                key_lru.popitem(last=False)
        self._record_owner_intake(key, contribution_sequences)
        # Anchor-slot staleness: a composer consumed through a node row has
        # no owner-side anchor update, so its INDIVIDUAL delta rows are
        # uninterpretable until an absolute (or flat delta) row refreshes the
        # slot. Flat consumption of any kind clears the mark.
        stale = self._stale_anchor_slots.setdefault(key, set())
        for composer_id, cohort_artifact in by_composer.items():
            if int(composer_id) in _masked_nonfinite:
                # A masked row changed nothing -- staleness marks must not
                # move for it (same participation contract as the ACK).
                continue
            cohort_manifest = cohort_artifact.manifest
            if cohort_manifest.semantics == "delta_prereduced":
                stale.update(cohort_manifest.participants)
            else:
                stale.discard(composer_id)
                self._box_covered_steps.get(key, {}).pop(int(composer_id), None)
                # BOX ROW (WP11; Review round 6 #1): the other members' work
                # was folded through the leader's slot, so their own slots
                # are stale from here -- a later flat delta is refused
                # (resync with an absolute) and the absolute re-anchors only,
                # never replaying what the box row already folded.
                stale.update(
                    int(pp)
                    for pp in cohort_manifest.participants
                    if int(pp) != int(composer_id)
                )
                self._note_box_covered(key, int(composer_id), cohort_manifest.participants)
            # Reset-generation recording moved next to the anchor settle
            # (see the _settle_owner_factor_anchor site): it must be
            # settle-adjacent so a later commit-tail exception cannot
            # leave a healed slot unrecorded.
        # --- fold QUALITY telemetry (the sync path has always had this) ------
        # GROUND TRUTH, not an attribute guess: the first version of this
        # read used getattr on a field that does not exist, the except-default
        # made every round report zero flips, and a false smoking gun nearly
        # shipped. new_codes and previous.codes are both in scope -- compare
        # the tensors themselves.
        _flips = int((new_codes.cpu() != previous.codes.cpu()).sum())
        _alpha_max_delta = float((new_alphas.cpu() - previous.alphas.cpu()).abs().max())
        _stats = self._fold_quality_stats()
        _stats["async_fold_rounds"] += 1.0
        _stats["fold_hysteresis_margin"] = float(quant["fold_hysteresis_margin"])
        from mesh.model.federated_relora import fold_window_key
        _wk = fold_window_key(runtime)
        self._merge_fold_flip_classes(
            _stats, quant, _wk if _wk >= 0 else int(runtime.epochs[item.expert_id]) + 1)
        self._absorb_factor_diversity(_stats, item)
        self._absorb_fold_telemetry(_stats, key, applied_delta_norm=applied_delta_norm, quant=quant)   # r36
        _stats["async_fold_flip_count"] += float(_flips)
        # A round that flips NO trits moved the shared base not at all, however
        # large the merged delta was. A rising count here is the smoking gun.
        if _flips == 0:
            _stats["async_fold_zero_flip_rounds"] += 1.0
        if alpha_changed:
            _stats["async_fold_alpha_updates"] += 1.0
        _stats["async_fold_alpha_max_delta"] = max(
            _stats.get("async_fold_alpha_max_delta", 0.0), _alpha_max_delta
        )
        try:
            # the update the master received (== the merge output on the
            # linear path at outer lr 1; the Muon step under fold balance)
            _stats["async_fold_applied_delta_norm_sum"] += float(applied_delta_norm)
            _stats["async_fold_authoritative_delta_norm_sum"] += float(
                authoritative_delta_norm
            )
        except Exception:
            pass

        carry_target = float(carry_metrics["target_norm_sq"])
        carry_error_ratio = (
            (float(carry_metrics["error_norm_sq"]) / carry_target) ** 0.5
            if carry_target > 0.0
            else 0.0
        )
        _phase("tail")
        getattr(self, "_owner_cohort_defer_streaks", {}).pop(key, None)
        if runtime.config.fold_every_tokens:
            clock = fleet_clock(runtime)
            ages = [max(0, clock.tokens - a.manifest.fleet_capture_tokens) for a in by_composer.values()]
            participants = {p for a in by_composer.values() for p in (a.manifest.participants or (a.manifest.composer_id,))}
            print("relora_fold_evidence=" + json.dumps({
                "key": key.wire_key, "version": _new_version,
                "unique_contributors": len(participants),
                "assignment_count": accepted_assignment_total,
                "capture_age_tokens_mean": sum(ages) / max(1, len(ages)),
                "capture_age_tokens_max": max(ages, default=0),
                "head_age_tokens": head_age_tokens,
                "policy": getattr(self.coordinator, "last_fold_policy", {}),
            }, sort_keys=True), flush=True)
        _result = AsyncOwnerFoldResult(
            accepted_assignment_total=accepted_assignment_total,
            artifact=artifact,
            contribution_sequences=contribution_sequences,
            delta_norm=delta_norm,
            applied_delta_norm=applied_delta_norm,
            owner_full_delta_norm=owner_full_delta_norm,
            authoritative_delta_norm=authoritative_delta_norm,
            quant_residual_norm=float(quant["quant_residual_norm"]),
            quant_master_norm=float(quant["master_norm"]),
            fold_hysteresis_margin=float(quant["fold_hysteresis_margin"]),
            carry_error_ratio=carry_error_ratio,
        )
        if _txn is not None:
            # r33 round 6/7: issued and the result built -- the transaction commits LAST (nothing
            # fallible follows; a failure above resolves through the open transaction)
            self._commit_fold_dump(item)
            self._close_fold_transaction(key, _txn)
        return _result

    def _commit_fold_dump(self, item) -> None:
        """Sampled fold dump: queued only as the fold transaction closes
        committed; a rollback before this point discards it."""
        _commit = getattr(self.coordinator, "fold_dump_commit", None)
        if _commit is not None:
            _commit((int(item.runtime_index), int(item.expert_id)))

    def _absorb_factor_diversity(self, stats: dict, item) -> None:
        """T8 (NEXT.md 5A): fold the owner aggregation's factor-diversity
        result for this key into the fold-quality stats (exported by the
        controller as metrics): running sums/counts of the entropy effective
        rank and the mean principal angle of the learners' A factors over
        the projections, the last fold's values, and a rate-limited
        per-fold line. Missing result (diagnostics off/failed) = no-op."""
        if item is None:
            return
        try:
            result = self.coordinator.pop_factor_diversity(item.runtime_index, item.expert_id)
        except Exception:  # noqa: BLE001
            result = None
        if not result:
            return
        for name in ("async_fold_a_effective_rank_sum", "async_fold_a_effective_rank_count",
                     "async_fold_a_principal_angle_sum", "async_fold_a_principal_angle_count"):
            stats.setdefault(name, 0.0)
        learners = 0.0
        for values in result.values():
            learners = max(learners, float(values.get("learners", 0.0)))
            erank = float(values.get("effective_rank", 0.0))
            angle = float(values.get("mean_principal_angle", float("nan")))
            if math.isfinite(erank):
                stats["async_fold_a_effective_rank_sum"] += erank
                stats["async_fold_a_effective_rank_count"] += 1.0
                stats["async_fold_a_effective_rank_last"] = erank
            if math.isfinite(angle):
                stats["async_fold_a_principal_angle_sum"] += angle
                stats["async_fold_a_principal_angle_count"] += 1.0
                stats["async_fold_a_principal_angle_last"] = angle
        stats["async_fold_a_learners_last"] = learners
        self._factor_diversity_lines = getattr(self, "_factor_diversity_lines", 0) + 1
        if self._factor_diversity_lines <= 256 or self._factor_diversity_lines % 64 == 0:
            print(
                "relora_fold_factor_diversity="
                + json.dumps(
                    {
                        "runtime": int(item.runtime_index),
                        "expert": int(item.expert_id),
                        "learners": learners,
                        **{
                            projection: {
                                "effective_rank": round(float(values.get("effective_rank", 0.0)), 3),
                                "principal_angle": round(float(values.get("mean_principal_angle", float("nan"))), 4),
                            }
                            for projection, values in result.items()
                        },
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    # ---- background fold pipeline (WP1, 2026-09-14) -----------------------

    def enable_fold_pipeline(self, pipeline) -> None:
        """Install the bounded background pipeline (mesh/model/
        federated_relora_fold_pipeline.FoldPipeline). None disables."""
        self._fold_pipeline = pipeline

    def _fold_pipeline_for(self, runtime):
        """The pipeline when it may take this runtime's fold tail: enabled,
        not poisoned, canonical carry OFF (the carry factorization is
        randomized per fold and stays synchronous)."""
        if getattr(self, "_drain_committing_key", None) is not None:
            return None
        pipeline = getattr(self, "_fold_pipeline", None)
        if pipeline is None or not pipeline.enabled:
            return None
        if bool(getattr(runtime, "canonical_carry_enabled", False)):
            return None
        return pipeline

    def _fold_quality_stats(self) -> dict:
        """The fold stats dict the controller merges into W&B metrics (the
        one carrying fold_hysteresis_margin); created on first use."""
        _stats = getattr(self, "_fold_quality", None)
        if _stats is None:
            _stats = self._fold_quality = {
                "async_fold_flip_count": 0.0,
                "async_fold_zero_flip_rounds": 0.0,
                "async_fold_alpha_updates": 0.0,
                "async_fold_applied_delta_norm_sum": 0.0,
                "async_fold_authoritative_delta_norm_sum": 0.0,
                "async_fold_rounds": 0.0,
            }
        return _stats

    # r36 fold telemetry: the aggregation's agreement statistics (computed by
    # `_aggregate_owner_deltas`, previously discarded on the async path), the owner's
    # sampled movement-vs-correction cosine, the fold's update size relative to the
    # masters and the near-threshold pool -- all running sum/count/last, exported by
    # the controller as relora_async_<name>. Every step is telemetry: never raises.
    _AGREEMENT_KEYS = (
        ("client_pair_cos", "pair_cos_sum", "pair_cos_count"),
        ("client_to_mean_cos", "mean_cos_sum", "mean_cos_count"),
        ("client_participation_rank", "effective_rank_sum", "effective_rank_count"),
        ("merge_cancellation", "cancellation_sum", "cancellation_count"),
    )

    @staticmethod
    def _accumulate_fold_stat(stats: dict, name: str, value: float) -> None:
        if value is None or not math.isfinite(float(value)):
            return
        stats[f"async_fold_{name}_sum"] = stats.get(f"async_fold_{name}_sum", 0.0) + float(value)
        stats[f"async_fold_{name}_count"] = stats.get(f"async_fold_{name}_count", 0.0) + 1.0
        stats[f"async_fold_{name}_last"] = float(value)

    def _absorb_fold_telemetry(self, stats: dict, key, *, applied_delta_norm=None, quant=None) -> None:
        try:
            agreement = self._pending_fold_agreement.pop(key, None) if hasattr(self, "_pending_fold_agreement") else None
            if agreement:
                for name, sum_key, count_key in self._AGREEMENT_KEYS:
                    count = float(agreement.get(count_key, 0.0) or 0.0)
                    if count > 0:
                        self._accumulate_fold_stat(stats, name, float(agreement.get(sum_key, 0.0)) / count)
            _pop = getattr(self.coordinator, "pop_owner_remote_cosine", None)
            if _pop is not None:
                try:   # the coordinator keys its telemetry by (runtime index, expert id)
                    _ri, _eid, _rt = self._runtime_for(key)
                    _ck = (int(_ri), int(_eid))
                except Exception:  # noqa: BLE001
                    _ck = key
                cos = _pop(_ck)   # host read of the 0-d accumulators happens here, not in the apply
                if cos is not None:
                    self._accumulate_fold_stat(stats, "owner_remote_cos", cos)
            if quant is not None:
                master_norm = float(quant.get("master_norm", 0.0) or 0.0)
                if applied_delta_norm is not None and master_norm > 0:
                    self._accumulate_fold_stat(stats, "update_over_master", float(applied_delta_norm) / master_norm)
                if "quant_near_threshold_frac" in quant:
                    self._accumulate_fold_stat(stats, "near_threshold_frac", float(quant["quant_near_threshold_frac"]))
                if "quant_near_zero_mass" in quant:
                    self._accumulate_fold_stat(stats, "near_zero_mass", float(quant["quant_near_zero_mass"]))
        except Exception:  # noqa: BLE001 - telemetry only
            pass

    _FOLD_FLIP_WINDOWS_KEPT = 3

    def _merge_fold_flip_classes(self, stats: dict, quant: dict, window_key: int) -> None:
        """§6.0 flip decomposition, per fold per OWNER (T2 reviews I3/G3, r2
        I1): class counts are summed over every expert tail of the same fold
        WINDOW (`fold_window_key`: the fleet clock window shared by all of the
        owner's experts, not the per-expert fold number) before the
        shares/rates are computed; the last few windows are kept so a tail
        that lands after a newer window opened still aggregates into its own
        window and the emitted shares are those of the tail's window. The
        cumulative counts keep growing; the policy stats take the window's
        max/flags via merge_fold_policy_stats."""
        from mesh.model.federated_relora import (
            _FOLD_FLIP_KEYS, _fold_flip_shares, merge_fold_policy_stats,
        )
        windows = getattr(self, "_fold_flip_windows", None)
        if windows is None:
            windows = self._fold_flip_windows = {}
        key = int(window_key)
        window = windows.get(key)
        if window is None:
            window = windows[key] = {"policy": {}}
            for stale in sorted(windows)[:-self._FOLD_FLIP_WINDOWS_KEPT]:
                windows.pop(stale, None)
        merge_fold_policy_stats(window["policy"], quant)
        stats.update(window["policy"])
        if "fold_flip_total" not in quant:
            return
        for name in _FOLD_FLIP_KEYS:
            stats[name] = stats.get(name, 0.0) + float(quant.get(name, 0))
            window[name] = window.get(name, 0) + int(quant.get(name, 0))
        window["experts"] = window.get("experts", 0) + 1
        stats.update(_fold_flip_shares(window))
        stats["fold_flip_window_fold"] = float(key)
        stats["fold_flip_window_experts"] = float(window["experts"])

    def _merge_pair_support_telemetry(self) -> None:
        """After an owner install commits: the coordinator's pair-support
        returned-rate window metrics ride the same fold stats dict."""
        extra = self.coordinator.pair_support_metrics
        if extra:
            self._fold_quality_stats().update(extra)

    def _snapshot_fold_tail_inputs(self, item, runtime, previous) -> "_FoldTailInputs":
        """Training thread, after the apply: fence the owner masters, then
        CLONE the fp32 master views and copy the previous authoritative
        codes/alphas to the CPU. The worker reads nothing live."""
        from mesh.model.federated_relora import _ternary_24_enabled

        self.coordinator._fence_owner_masters()
        masters, old_alphas, fold_number = self.coordinator._requantize_inputs(item)
        ternary_24 = bool(_ternary_24_enabled())
        policy = self.coordinator.fold_quantizer_policy(runtime, item.expert_id, int(fold_number))
        from mesh.model.federated_relora import fold_window_key
        inputs = _FoldTailInputs(
            window_key=fold_window_key(runtime),
            masters=tuple(m.detach().to("cpu", copy=True).float() for m in masters),
            old_alphas=tuple(torch.as_tensor(a).detach().cpu().clone() if runtime.scale_rows else float(a) for a in old_alphas),
            scale_rows=runtime.scale_rows,
            policy=policy,
            fold_number=int(fold_number),
            scale_policy=str(runtime.config.scale_policy),
            scale_ema=float(runtime.config.scale_ema),
            scale_update_every=int(runtime.config.scale_update_every),
            ternary_24=ternary_24,
            hysteresis=self.coordinator.fold_hysteresis_margin() if ternary_24 else 0.0,
            previous_codes=previous.codes.detach().to("cpu", copy=True),
            previous_alphas=previous.alphas.detach().to("cpu", copy=True).float(),
            previous_carry=previous.carry.detach().to("cpu", copy=True),
            base_version=int(previous.base_version),
            new_version=int(previous.base_version) + 1,
            previous_scale_version=int(previous.scale_version),
            contribution_sequences=torch.zeros(0, dtype=torch.int64),
            restart_after_apply=False,
        )
        _dumps = getattr(self.coordinator, "_fold_dumps", None)
        if _dumps and "master_after" in _dumps.get((int(item.runtime_index), int(item.expert_id)), {}):
            # Sampled fold dump: what the (possibly background) tail requantizes.
            self.coordinator._fold_dump_record(
                (int(item.runtime_index), int(item.expert_id)),
                requant_masters=inputs.masters,
                old_alphas=inputs.old_alphas,
                previous_codes=inputs.previous_codes,
                previous_alphas=inputs.previous_alphas,
                requant_params=self.coordinator._fold_dump_requant_params(
                    runtime, inputs.fold_number, True, inputs.ternary_24, inputs.hysteresis, inputs.policy
                ),
            )
        return inputs

    def finish_pending_fold(self, pending: "PendingOwnerFold", tail: "_FoldTail"):
        """Training thread, model-safe boundary: issue the artifact from the
        worker's encoded tail and run the bookkeeping the synchronous tail
        runs (lineage ring, consumed sequences, stale anchor slots, fold
        quality telemetry). Returns AsyncOwnerFoldResult, or None on an
        issued-version collision (fold aborted, repair requested)."""
        return self._finish_fold_tail(pending, tail)

    def apply_generation(self, key) -> int:
        """How many times this key's masters were applied by an owner fold in this process
        (r33 round 5). Unchanged across a failed commit == the masters did not move."""
        return int((getattr(self, "_apply_generations", None) or {}).get(key, 0))

    def _capture_fold_rollback_state(self, item, runtime) -> "_FoldRollbackState":
        """Training thread, BEFORE `_apply_owner_delta`: copy everything the
        apply + anchor settle will change (see _FoldRollbackState)."""
        coord = self.coordinator
        coord._fence_owner_masters()
        masters, _alphas, _fold_number = coord._requantize_inputs(item)
        key = (int(item.runtime_index), int(item.expert_id))
        momentum = getattr(coord, "owner_outer_momentum", {}).get(key)
        _muon = getattr(coord, "fleet_muon_state", {}).get(key)
        anchors = getattr(coord, "owner_master_anchors", {}).get(key)
        factor_rows = getattr(coord, "owner_factor_anchors", {}).get(key)
        ledger = getattr(self, "_reset_zeroed_generations", None) or {}
        state_key = ExpertStateKey(runtime.layer_ordinal, int(item.expert_id))
        _consumed = getattr(self, "_consumed_evidence_sequences", {}).get(state_key)
        _stale = getattr(self, "_stale_anchor_slots", {}).get(state_key)
        _covered = getattr(self, "_box_covered_steps", {}).get(state_key)
        _ring = getattr(self, "_base_lineage", {}).get(state_key)
        _iv = getattr(self, "_issued_versions", {}).get(state_key)
        _is = getattr(self, "_issued_scales", {}).get(state_key)
        _ir = (getattr(self, "_issued_restart_floors", None) or {}).get(state_key)
        import copy as _copy
        from mesh.runtime.fold_cadence import fleet_clock as _fleet_clock
        _clock = _fleet_clock(runtime)
        _eid = int(item.expert_id)
        _restarted = getattr(_clock, "restarted", {}).get(_eid)
        _rewarm = getattr(_clock, "rewarm_durations", {}).get(_eid)
        _drain = getattr(_clock, "restart_drains", {}).get(_eid)
        _rw = (getattr(self, "_restart_rewarm_windows", None) or {}).get(state_key)
        _pfv = (getattr(self, "_pending_fold_versions", None) or {}).get(state_key)
        _pref = (getattr(self, "_pending_refusals", None) or {}).get(state_key)
        _pqp = (getattr(runtime, "pending_quantizer_policy", None) or {}).get(_eid)
        return _FoldRollbackState(
            restarted_tokens=None if _restarted is None else int(_restarted),
            rewarm_duration=None if _rewarm is None else int(_rewarm),
            restart_rewarm_window=None if _rw is None else _copy.deepcopy(_rw),
            pending_fold_version=None if _pfv is None else tuple(_pfv),
            pending_refusals=None if _pref is None else _copy.deepcopy(_pref),
            pending_quantizer_policy=None if _pqp is None else _copy.deepcopy(_pqp),
            restart_drain=None if _drain is None else _copy.deepcopy(_drain),
            issued_version=None if _iv is None else int(_iv),
            issued_scale=None if _is is None else int(_is),
            issued_restart_floor=None if _ir is None else int(_ir),
            consumed_sequences=None if _consumed is None else _consumed.detach().clone(),
            stale_anchor_slots=None if _stale is None else frozenset(_stale),
            box_covered=None if _covered is None else dict(_covered),
            lineage_ring=None if _ring is None else tuple(tuple(e) for e in _ring),
            masters=tuple(m.detach().to("cpu", copy=True).float() for m in masters),
            decay_product=float(runtime.decay_products[item.expert_id]),
            outer_momentum=(
                None if momentum is None else tuple(t.detach().clone() for t in momentum)
            ),
            fleet_muon=(
                None if _muon is None
                else (tuple(t.detach().clone() for t in _muon[0]), int(_muon[1]))
            ),
            master_anchors=(
                None if anchors is None else tuple(t.detach().clone() for t in anchors)
            ),
            staged_full_target=getattr(coord, "pending_owner_full_targets", {}).get(key),
            factor_anchor_rows=None if factor_rows is None else factor_rows.detach().clone(),
            reset_ledger={
                k: v for k, v in ledger.items()
                if isinstance(k, tuple) and len(k) == 2 and k[0] == state_key
            },
        )

    def recover_deferred_fold_tail(self, pending: "PendingOwnerFold", reason: str):
        """A deferred tail that failed, went stale, or was refused at issuance
        (Review round 2, #3): the masters already moved, so the fold is either
        RETRIED -- the tail recomputed synchronously on the training thread
        from the LIVE masters against the live authoritative base (one
        attempt; a moved base gets a fresh version reservation) -- or ROLLED
        BACK (`rollback_deferred_fold`). Returns the AsyncOwnerFoldResult of
        a successful retry, None after a rollback. Never leaves the masters
        advanced with no artifact."""
        self._count_stat("fold_tail_recoveries")
        # Review round 4 (#3): a fold whose lineage was REPLACED underneath it
        # (lineage reset) belongs to a retired cohort. Its ACKs, ledger and
        # pre-fold masters must never be transplanted into the new lineage:
        # no retry, no rollback -- discard. A same-lineage relabel (repair
        # keyframe: base moved, lineage unchanged) is retried below.
        if int(pending.lineage_epoch) >= 0 and int(self.lineage_epoch(pending.key)) != int(pending.lineage_epoch):
            self._discard_deferred_fold(
                pending,
                f"{reason}; lineage {int(pending.lineage_epoch)} replaced by "
                f"{int(self.lineage_epoch(pending.key))}",
            )
            return None
        if not pending.prepared:
            # The failure hit before the ACK context existed: nothing to
            # publish faithfully -- roll back.
            self.rollback_deferred_fold(pending, f"{reason} (before the ACK context)")
            return None
        try:
            result = self._retry_deferred_fold_tail(pending)
        except Exception as error:  # noqa: BLE001 - deterministic tail failure / no version
            self._count_stat("fold_tail_retry_failed")
            print(
                "[fold-pipeline] retry of the fold tail for "
                f"{pending.key.wire_key} FAILED ({error!r}) after {reason}; "
                "rolling the fold back",
                flush=True,
            )
            result = None
        if result is not None:
            pending.recovery = "retried"
            try:   # r33 round 10: telemetry after a successful (closed) retry never loses the result
                self._count_stat("fold_tail_retried")
                print(
                    "[fold-pipeline] fold tail for "
                    f"{pending.key.wire_key} v{int(result.artifact.manifest.new_version)} "
                    f"RETRIED synchronously after {reason}",
                    flush=True,
                )
            except Exception:  # noqa: BLE001
                pass
            return result
        self.rollback_deferred_fold(pending, reason)
        return None

    # ---- fold transaction registry (Review round 4, #3) ----------------------

    def _fold_transactions(self) -> dict:
        registry = getattr(self, "_open_fold_transactions", None)
        if registry is None:
            registry = self._open_fold_transactions = {}
        return registry

    def _register_fold_transaction(self, pending: "PendingOwnerFold") -> None:
        self._fold_transactions()[pending.key] = pending

    def _close_fold_transaction(self, key: ExpertStateKey, pending=None) -> None:
        registry = self._fold_transactions()
        current = registry.get(key)
        if current is None:
            return
        if pending is None or current is pending or getattr(pending, "update_id", None) == current.update_id:
            registry.pop(key, None)

    def open_fold_transaction_keys(self) -> tuple:
        """Keys whose masters moved for a fold that has neither an artifact nor
        a rollback yet (deferred tails included). Non-empty = not checkpointable."""
        return tuple(self._fold_transactions().keys())

    def open_fold_transaction(self, key: ExpertStateKey):
        return self._fold_transactions().get(key)

    def resolve_open_fold_transaction(self, key: ExpertStateKey, reason: str) -> None:
        """Resolve a transaction the controller does not track (an exception
        escaped the commit after the masters moved): roll back, or discard
        when the lineage was replaced meanwhile. Never a retry: the
        controller has no publication context for it."""
        pending = self._fold_transactions().get(key)
        if pending is None:
            return
        self._count_stat("fold_tail_escaped_resolved")
        self.rollback_deferred_fold(pending, f"escaped transaction: {reason}")

    def _discard_deferred_fold(self, pending: "PendingOwnerFold", reason: str) -> None:
        """Drop a fold whose lineage was replaced: release the reservation and
        the transaction; touch neither the masters (they are the new
        lineage's) nor the consumed-evidence record nor the ledger."""
        self.fold_aborted(pending.key)
        # the fleet-term Muon buffer followed the retired lineage's masters
        getattr(self.coordinator, "fleet_muon_state", {}).pop(
            (int(pending.item.runtime_index), int(pending.item.expert_id)), None)
        pending.recovery = "discarded"
        self._close_fold_transaction(pending.key, pending)
        self._count_stat("fold_tail_discarded_lineage_replaced")
        print(
            "[fold-pipeline] fold for "
            f"{pending.key.wire_key} v{int(pending.previous.base_version) + 1} "
            f"DISCARDED ({reason}): retired cohort, nothing transplanted",
            flush=True,
        )

    def _retry_deferred_fold_tail(self, pending: "PendingOwnerFold"):
        key = pending.key
        item = pending.item
        runtime_index, expert_id, runtime = self._runtime_for(key)
        live = self.read_authoritative_state(
            runtime_index=runtime_index, expert_id=expert_id
        )
        new_version = int(live.base_version) + 1
        # A fresh reservation for the retry: the original one may have been
        # released (issuance refused) or invalidated (base moved).
        self.fold_aborted(key)
        if not self.reserve_fold_version(key, new_version):
            raise RuntimeError(
                f"v{new_version} is not above the issued floor "
                f"v{self.issued_floor(key)}"
            )
        restart_every = int(getattr(runtime.config, "restart_every_folds", 0) or 0)
        # Review round 3 (P3): the SAME per-key rule as the normal path (WP4,
        # periodic_restart_due with the key's restart phase). A non-empty
        # noop watermark marks an ACK-only re-anchor bump: no boundary.
        restart_after_apply = (
            restart_every > 0
            and periodic_restart_due(
                int(new_version), self._restart_phase_for(key), restart_every
            )
            and not pending.noop_watermark
        )
        if runtime.config.fold_every_tokens and runtime.config.restart_every_tokens:
            from mesh.runtime.fold_cadence import token_restart_due
            restart_after_apply = pending.restart_after_apply and not pending.noop_watermark
        snapshot = self._snapshot_fold_tail_inputs(item, runtime, live)
        inputs = replace(
            snapshot,
            base_version=int(live.base_version),
            new_version=new_version,
            previous_scale_version=int(live.scale_version),
            contribution_sequences=pending.contribution_sequences.clone(),
            restart_after_apply=bool(restart_after_apply),
        )
        tail = _compute_fold_tail(inputs)
        retried = replace(
            pending, previous=live, restart_after_apply=bool(restart_after_apply)
        )
        result = self._finish_fold_tail(retried, tail)
        if result is None:
            raise RuntimeError("artifact issuance refused at retry (version collision)")
        return result

    def rollback_deferred_fold(self, pending: "PendingOwnerFold", reason: str) -> None:
        """Restore the pre-fold state captured by `_capture_fold_rollback_state`
        and release the version reservation. The expert's owner-full steps
        landed between the apply and this rollback are discarded with it
        (bounded: at most the pipeline's staleness window). Raises if no
        rollback state exists -- failing loudly beats a silently advanced
        master. The controller re-offers the cohort's evidence rows."""
        rb = pending.rollback
        if rb is None:
            raise RuntimeError(
                f"fold tail for {pending.key.wire_key} cannot be rolled back: no "
                "pre-apply state was captured (masters advanced, no artifact)"
            )
        _registered = self._fold_transactions().get(pending.key)
        if _registered is None or (_registered is not pending and getattr(_registered, "update_id", None) != pending.update_id):
            # r33 round 10: the transaction is CLOSED (its tail issued and committed): the artifact's
            # number may be observed -- never restore masters or floors over it, whoever asks
            pending.recovery = "issued_lost"
            self._count_stat("fold_tail_rollback_refused_closed")
            print(
                f"[fold-pipeline] rollback of {pending.key.wire_key} REFUSED ({reason}): its transaction "
                "is closed (issued); masters and floors kept",
                flush=True,
            )
            return
        if int(pending.lineage_epoch) >= 0 and int(self.lineage_epoch(pending.key)) != int(pending.lineage_epoch):
            # The masters now belong to a replaced lineage: restoring the
            # pre-fold copies would clobber the reset. Discard instead.
            self._discard_deferred_fold(pending, f"{reason}; lineage replaced before rollback")
            return
        coord = self.coordinator
        item = pending.item
        _ri, _eid, runtime = self._runtime_for(pending.key)
        coord._fence_owner_masters()
        state = runtime.state
        local_id = state.lid_of[item.expert_id]
        live = [state.masters_up[local_id]]
        if runtime.has_gate:
            live.append(state.masters_gate[local_id])
        live.append(state.masters_dn[local_id])
        for master, snapshot in zip(live, rb.masters, strict=True):
            master.copy_(snapshot.to(device=master.device, dtype=master.dtype))
        if getattr(runtime, "owner_full_step_disabled", False):
            # Pure-ReLoRA owner: the applied fold reset the product to 1 and
            # training has accrued decay since; the retried fold owes both.
            runtime.decay_products[item.expert_id] = rb.decay_product * float(
                runtime.decay_products[item.expert_id]
            )
        else:
            runtime.decay_products[item.expert_id] = rb.decay_product
        key = (int(item.runtime_index), int(item.expert_id))
        momentum_store = getattr(coord, "owner_outer_momentum", None)
        if momentum_store is not None:
            if rb.outer_momentum is None:
                momentum_store.pop(key, None)
            else:
                momentum_store[key] = tuple(t.clone() for t in rb.outer_momentum)
        muon_store = getattr(coord, "fleet_muon_state", None)
        if muon_store is not None:
            # the buffer absorbed this fold's mean during the apply
            if rb.fleet_muon is None:
                muon_store.pop(key, None)
            else:
                muon_store[key] = (tuple(t.clone() for t in rb.fleet_muon[0]), int(rb.fleet_muon[1]))
        anchor_store = getattr(coord, "owner_master_anchors", None)
        if anchor_store is not None:
            if rb.master_anchors is None:
                anchor_store.pop(key, None)
            else:
                anchor_store[key] = tuple(t.clone() for t in rb.master_anchors)
        _inv = getattr(coord, "invalidate_owner_movement", None)   # r36: a rolled-back fold measures nothing
        if _inv is not None:
            try:
                _inv(key)
            except Exception:  # noqa: BLE001
                pass
        targets = getattr(coord, "pending_owner_full_targets", None)
        if targets is not None and rb.staged_full_target is not None:
            targets[key] = rb.staged_full_target
        factor_store = getattr(coord, "owner_factor_anchors", None)
        if factor_store is not None:
            if rb.factor_anchor_rows is None:
                factor_store.pop(key, None)
            else:
                factor_store[key] = rb.factor_anchor_rows.clone()
        ledger = getattr(self, "_reset_zeroed_generations", None)
        if ledger is not None:
            for k in [k for k in ledger if isinstance(k, tuple) and len(k) == 2 and k[0] == pending.key]:
                ledger.pop(k, None)
            ledger.update(rb.reset_ledger)
        # r33 round 7: the post-issuance bookkeeping goes back with the masters
        _consumed_map = getattr(self, "_consumed_evidence_sequences", None)
        if _consumed_map is not None:
            if rb.consumed_sequences is None:
                _consumed_map.pop(pending.key, None)
            else:
                _consumed_map[pending.key] = rb.consumed_sequences.clone()
        _stale_map = getattr(self, "_stale_anchor_slots", None)
        if _stale_map is not None:
            if rb.stale_anchor_slots is None:
                _stale_map.pop(pending.key, None)
            else:
                _stale_map[pending.key] = set(rb.stale_anchor_slots)
        _covered_map = getattr(self, "_box_covered_steps", None)
        if _covered_map is not None:
            if rb.box_covered is None:
                _covered_map.pop(pending.key, None)
            else:
                _covered_map[pending.key] = dict(rb.box_covered)
        _ring_map = getattr(self, "_base_lineage", None)
        if _ring_map is not None:
            if rb.lineage_ring is None:
                _ring_map.pop(pending.key, None)
            else:
                _ring_map[pending.key] = [list(e) if isinstance(e, (list, tuple)) else e for e in rb.lineage_ring]
        # an artifact issued inside this transaction was never published (the commit did not
        # return): retract its number so the next fold is not held for a phantom activation
        for store_name, value in (("_issued_versions", rb.issued_version), ("_issued_scales", rb.issued_scale),
                                  ("_issued_restart_floors", rb.issued_restart_floor)):
            store = getattr(self, store_name, None)
            if store is None:
                continue
            if value is None:
                store.pop(pending.key, None)
            else:
                store[pending.key] = int(value)
        # r33 round 8: the restart / activation-fence / refusal / policy-pin state goes back too
        def _restore(store, k, value):
            if store is None:
                return
            if value is None:
                store.pop(k, None)
            else:
                store[k] = value
        import copy as _copy
        from mesh.runtime.fold_cadence import fleet_clock as _fleet_clock
        _clock = _fleet_clock(runtime)
        _eid = int(item.expert_id)
        _restore(getattr(_clock, "restarted", None), _eid, rb.restarted_tokens)
        _restore(getattr(_clock, "rewarm_durations", None), _eid, rb.rewarm_duration)
        _restore(getattr(_clock, "restart_drains", None), _eid, None if rb.restart_drain is None else _copy.deepcopy(rb.restart_drain))
        _restore(getattr(self, "_restart_rewarm_windows", None), pending.key, None if rb.restart_rewarm_window is None else _copy.deepcopy(rb.restart_rewarm_window))
        _restore(getattr(self, "_pending_fold_versions", None), pending.key, rb.pending_fold_version)
        _restore(getattr(self, "_pending_refusals", None), pending.key, None if rb.pending_refusals is None else _copy.deepcopy(rb.pending_refusals))
        _restore(getattr(runtime, "pending_quantizer_policy", None), _eid, None if rb.pending_quantizer_policy is None else _copy.deepcopy(rb.pending_quantizer_policy))
        self.fold_aborted(pending.key)
        pending.recovery = "rolled_back"
        self._close_fold_transaction(pending.key, pending)
        self._count_stat("fold_tail_rolled_back")
        print(
            "[fold-pipeline] fold for "
            f"{pending.key.wire_key} v{int(pending.previous.base_version) + 1} "
            f"ROLLED BACK ({reason}): masters, anchors and reservation restored; "
            "the cohort's evidence is re-offered",
            flush=True,
        )

    @staticmethod
    def _checked_watermark(watermark: int, new_version: int) -> int:
        if not 0 <= int(watermark) <= int(new_version):
            raise ValueError("restart watermark must lie within [0, new_version]")
        return int(watermark)

    def _finish_fold_tail(self, pending: "PendingOwnerFold", tail: "_FoldTail"):
        key = pending.key
        previous = pending.previous
        _ri, _eid, _rt = self._runtime_for(key)
        new_version = int(previous.base_version) + 1
        token_watermark = None
        clock_state = pending.fleet_clock_state
        if clock_state is not None and _rt.config.restart_every_tokens:
            token_watermark = new_version if pending.restart_after_apply else self._restart_watermark_floor(key)
            if pending.restart_after_apply:
                clock_state["restarted"][_eid] = clock_state["tokens"]
                clock_state["rewarm_durations"][_eid] = pending.rewarm_token_length
        try:
            artifact = self._artifact_from_encoded(
                previous,
                tail.encoded,
                kind="patch",
                new_version=new_version,
                new_scale_version=int(tail.new_scale_version),
                source_step=int(pending.source_step),
                activation_step=int(pending.activation_step),
                update_id=pending.update_id,
                last_restart_version=(
                    self._checked_watermark(int(pending.noop_watermark["restart_watermark_exact"]), new_version)
                    if "restart_watermark_exact" in pending.noop_watermark
                    else token_watermark if token_watermark is not None
                    else self._last_restart_boundary(
                        _rt,
                        int(pending.noop_watermark.get("restart_boundary_version", new_version)),
                        restart_phase=self._restart_phase_for(key),
                        key=key,
                    )
                ),
                lineage_epoch=None,
                fleet_clock_state=clock_state,
            )
        except IssuedVersionCollision as collision:
            self.fold_aborted(key)
            print(
                f"[federated-relora] fold artifact REFUSED for {key.wire_key}: "
                f"{collision}",
                flush=True,
            )
            self._request_repair(key, "version_collision")
            return None
        _finish_dump = getattr(self.coordinator, "_fold_dump_finish", None)
        if _finish_dump is not None:
            _finish_dump(
                pending.item, new_codes=tail.new_codes, new_alphas=tail.new_alphas,
                quant=tail.quant, requant_path="pipeline", source_step=int(pending.source_step),
            )
        self._lineage_append(key, int(previous.base_version), str(previous.checksum),
                             reference_window_tokens=pending.reference_window_tokens,
                             reference_clock_tokens=clock_state["tokens"] if clock_state is not None else None)
        consumed = self._consumed_evidence_sequences.get(key)
        if consumed is None:
            consumed = torch.full((self.world_size,), -1, dtype=torch.int64)
            self._consumed_evidence_sequences[key] = consumed
        contribution_sequences = pending.contribution_sequences
        participated = contribution_sequences >= 0
        consumed[participated] = contribution_sequences[participated]
        sparse_seq_updates = getattr(pending, "sparse_seq_updates", None) or {}
        if sparse_seq_updates:
            import collections as _collections

            sparse_map = getattr(self, "_sparse_consumed_sequences", None)
            if sparse_map is None:
                sparse_map = self._sparse_consumed_sequences = {}
            key_lru = sparse_map.get(key)
            if key_lru is None:
                key_lru = sparse_map[key] = _collections.OrderedDict()
            for scid, sseq in sparse_seq_updates.items():
                key_lru[int(scid)] = int(sseq)
                key_lru.move_to_end(int(scid))
            while len(key_lru) > 4096:
                key_lru.popitem(last=False)
        self._record_owner_intake(key, contribution_sequences)
        stale = self._stale_anchor_slots.setdefault(key, set())
        for composer_id, semantics, participants, masked in pending.participation:
            if masked:
                continue
            if semantics == "delta_prereduced":
                stale.update(participants)
            else:
                stale.discard(composer_id)
                self._box_covered_steps.get(key, {}).pop(int(composer_id), None)
                # box row (WP11; Review round 6 #1): same as the synchronous site
                stale.update(int(pp) for pp in participants if int(pp) != int(composer_id))
                self._note_box_covered(key, int(composer_id), participants)
        _stats = self._fold_quality_stats()
        _stats["async_fold_rounds"] += 1.0
        _stats["fold_hysteresis_margin"] = float(tail.quant["fold_hysteresis_margin"])
        self._merge_fold_flip_classes(
            _stats, tail.quant, tail.window_key if tail.window_key >= 0 else int(tail.fold_number))
        self._absorb_factor_diversity(_stats, getattr(pending, "item", None))
        self._absorb_fold_telemetry(_stats, key, applied_delta_norm=getattr(pending, "applied_delta_norm", None), quant=tail.quant)   # r36
        _stats["async_fold_flip_count"] += float(tail.flips)
        if tail.flips == 0:
            _stats["async_fold_zero_flip_rounds"] += 1.0
        if tail.alpha_changed:
            _stats["async_fold_alpha_updates"] += 1.0
        _stats["async_fold_alpha_max_delta"] = max(
            _stats.get("async_fold_alpha_max_delta", 0.0), float(tail.alpha_max_delta)
        )
        try:
            _stats["async_fold_applied_delta_norm_sum"] += float(pending.applied_delta_norm)
            _stats["async_fold_authoritative_delta_norm_sum"] += float(
                pending.authoritative_delta_norm
            )
        except Exception:
            pass
        _result = AsyncOwnerFoldResult(
            accepted_assignment_total=pending.accepted_assignment_total,
            artifact=artifact,
            contribution_sequences=contribution_sequences,
            delta_norm=float(pending.delta_norm),
            applied_delta_norm=float(pending.applied_delta_norm),
            owner_full_delta_norm=float(pending.owner_full_delta_norm),
            authoritative_delta_norm=float(pending.authoritative_delta_norm),
            quant_residual_norm=float(tail.quant["quant_residual_norm"]),
            quant_master_norm=float(tail.quant["master_norm"]),
            fold_hysteresis_margin=float(tail.quant["fold_hysteresis_margin"]),
            carry_error_ratio=0.0,
        )
        # r33 round 8/9: telemetry BEFORE the close and non-throwing; the deferred transaction
        # closes LAST (result built, nothing fallible left between the close and the return)
        try:
            self._count_stat("fold_tail_committed")
            self._count_stat("fold_tail_worker_ms", float(tail.worker_ms))
            self._count_stat("fold_tail_commit_latency_ms", (time.monotonic() - pending.submitted_at) * 1000.0)
        except Exception:  # noqa: BLE001 - telemetry never decides a transaction
            pass
        self._commit_fold_dump(pending.item)
        self._close_fold_transaction(key, pending)
        return _result

    @torch.no_grad()
    def prepare_artifact(
        self,
        artifact: ExpertStateArtifact,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> PreparedAsyncFederatedInstall:
        manifest = artifact.manifest
        if manifest.run_id != self.run_id:
            raise RuntimeError("expert-state artifact belongs to a different run")
        if manifest.membership_epoch != self.membership_epoch:
            raise RuntimeError("expert-state membership epoch mismatch")
        if manifest.codec != _CODEC:
            raise RuntimeError("unsupported federated ReLoRA state codec")
        import time as _time

        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _t0 = _time.perf_counter()
        # This runs on a prepare WORKER thread. CUDA graph capture on the
        # training thread runs in "global" error mode, where our kernels would
        # invalidate its capture, so stand aside while one is in progress.
        # The gate enters FIRST: _gated_prepare_stream's activation-event wait
        # is itself CUDA and used to run before the gate (Review blocking #1).
        from mesh.runtime.capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.background(), _gated_prepare_stream(self, stream):
            runtime_index, expert_id, runtime = self._runtime_for(manifest.key)
            current = self.read_authoritative_state(
                runtime_index=runtime_index,
                expert_id=expert_id,
            )
            _t_read = _time.perf_counter()
            if manifest.kind == "patch":
                if current.base_version != manifest.base_version:
                    raise RuntimeError("expert-state patch base version is not active")
                if current.checksum != manifest.base_checksum:
                    raise RuntimeError("expert-state patch base checksum is not active")
            self._refuse_same_version_keyframe_conflict(current, manifest)
            _allow_var_contrib = bool(getattr(self, "allow_variable_contributor_count", False))
            decoded = decode_federated_expert_state(
                artifact.payload,
                current.codes,
                expected_kind=manifest.kind,
                expected_base_version=manifest.base_version,
                expected_new_version=manifest.new_version,
                expected_state_checksum=manifest.new_checksum,
                expected_alpha_count=runtime.alpha_count,
                expected_scale_rows=runtime.scale_rows,
                expected_carry_count=runtime.packed_carry_width(),
                expected_contributor_count=(None if _allow_var_contrib else self.world_size),
                device=runtime.state.device,
            )
            # r37 A5 (Review round 2, P1): the seed must come from the artifact that
            # actually installs, not from one this owner merely issued. The decode above
            # verified this payload against this checksum, so record it CONFIRMED; a
            # second, different artifact at the same (key, base, scale) poisons the triple
            # and nothing is seeded for it.
            self._note_issued_state_checksum(
                manifest.key,
                int(decoded.new_version),
                int(decoded.scale_version),
                str(decoded.state_checksum),
                confirmed=True,
            )
            _t_decode = _time.perf_counter()
            if _allow_var_contrib:
                sequence = (
                    int(decoded.contribution_sequences[self.composer_id])
                    if 0 <= int(self.composer_id) < len(decoded.contribution_sequences)
                    else -1
                )
            else:
                sequence = int(decoded.contribution_sequences[self.composer_id])
            with self._snapshot_lock:
                local_snapshot = (
                    self._snapshots.get((manifest.key, sequence))
                    if sequence >= 0
                    else None
                )
            if sequence >= 0 and local_snapshot is None:
                # The owner folded our contribution but our snapshot for that
                # sequence is gone (timeout-discard racing a late delivery,
                # pending-refresh re-capture, or a resume). This used to be a
                # hard RuntimeError, and one hit wedged the expert on this
                # composer permanently: the install never applied, our base
                # version froze, every later capture shipped stale evidence,
                # and the owner starved of quorum -- the fleet-wide fold
                # collapse at ~step 128-160 (2026-08-17). The snapshot is only
                # an anchor VALIDATION input; the install payload is entirely
                # owner-provided. Degrade softly: skip validation, take the
                # install, and invalidate the factor-wire reference so the
                # next capture ships a lossless absolute row instead of a
                # delta against an anchor the owner may no longer hold.
                self._invalidate_wire_reference_at(
                    runtime_index, expert_id, runtime
                )
                _stats["prepare_snapshot_missing"] = (
                    _stats.get("prepare_snapshot_missing", 0.0) + 1.0
                )
            if local_snapshot is not None:
                runtime.validate_anchor_snapshot(
                    [expert_id],
                    local_snapshot.factor_rows,
                    local_snapshot.total_assignment_counts,
                )
            _t_validate = _time.perf_counter()
            item = _FoldItem(runtime_index, expert_id)
            versions = torch.tensor(
                [[manifest.new_version, decoded.scale_version]],
                dtype=torch.int64,
                device=runtime.state.device,
            )
            code_install = self.coordinator.prepare_code_install(
                [item],
                decoded.codes,
                decoded.alphas,
                versions,
                decoded.carry.reshape(1, -1),
                advance_versions=True,
                # EXPERT_VERSION_LOG.md §3.1: a relay-consolidated patch
                # (update_id "evl-cons-*") spans several versions by design
                # -- it chains from this rank's exact (base, checksum) and
                # verifies against the owner's stamped new_checksum -- so it
                # jumps like a keyframe (Review EVL-client r4 #1).
                allow_version_jump=(
                    manifest.kind == "keyframe"
                    or str(manifest.update_id).startswith("evl-cons-")
                ),
                stream=stream,
                record_event=True,
            )
        _t_install = _time.perf_counter()
        _stats["prepare_calls"] = _stats.get("prepare_calls", 0.0) + 1.0
        _stats["prepare_read_ms"] = _stats.get("prepare_read_ms", 0.0) + (
            _t_read - _t0
        ) * 1000.0
        _stats["prepare_decode_ms"] = _stats.get("prepare_decode_ms", 0.0) + (
            _t_decode - _t_read
        ) * 1000.0
        _stats["prepare_validate_ms"] = _stats.get(
            "prepare_validate_ms", 0.0
        ) + (_t_validate - _t_decode) * 1000.0
        _stats["prepare_install_ms"] = _stats.get("prepare_install_ms", 0.0) + (
            _t_install - _t_validate
        ) * 1000.0
        return PreparedAsyncFederatedInstall(
            artifact=artifact,
            decoded=decoded,
            code_install=code_install,
            local_snapshot=local_snapshot,
        )

    @torch.no_grad()
    def prepare_artifacts(
        self,
        artifacts,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[PreparedAsyncFederatedInstall, ...]:
        """Prepare a coalesced group with ONE packing pass per artifact kind.

        The serial loop pays a fixed per-artifact toll -- a packing-kernel
        storm plus a versions-tensor D2H sync inside prepare_code_install --
        measured at ~31ms x ~68 artifacts/step of prepare-worker time. The
        batch keeps the serial contract exactly: per-member decode and
        validation (identical math, same order), a raise on any member fails
        the whole job just as the serial fn did, and split_code_install
        returns per-member installs so activation and invalidation stay
        individual.

        MESH_STATE_PREPARE_BATCH=0 restores the serial path.
        MESH_STATE_PREPARE_PARITY=1 runs BOTH, compares every staged byte,
        and returns the serial result -- prepare has no live-state side
        effects, so parity can be proven against real traffic before the
        batched path is trusted.
        """
        import os as _os

        artifacts = tuple(artifacts)
        if (
            len(artifacts) <= 1
            or _os.environ.get("MESH_STATE_PREPARE_BATCH", "1") == "0"
        ):
            return tuple(
                self.prepare_artifact(a, stream=stream) for a in artifacts
            )
        if _os.environ.get("MESH_STATE_PREPARE_PARITY", "0") == "1":
            serial = tuple(
                self.prepare_artifact(a, stream=stream) for a in artifacts
            )
            batched = self._prepare_artifacts_batched(artifacts, stream=stream)
            self._compare_prepared_parity(serial, batched)
            return serial
        return self._prepare_artifacts_batched(artifacts, stream=stream)

    @torch.no_grad()
    def _prepare_artifacts_batched(
        self,
        artifacts,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[PreparedAsyncFederatedInstall, ...]:
        import time as _time

        _stats = getattr(self, "_prepare_stats", None)
        if _stats is None:
            _stats = self._prepare_stats = {}
        _t0 = _time.perf_counter()
        for artifact in artifacts:
            manifest = artifact.manifest
            if manifest.run_id != self.run_id:
                raise RuntimeError(
                    "expert-state artifact belongs to a different run"
                )
            if manifest.membership_epoch != self.membership_epoch:
                raise RuntimeError("expert-state membership epoch mismatch")
            if manifest.codec != _CODEC:
                raise RuntimeError("unsupported federated ReLoRA state codec")
        members: list = []
        _t_read_total = 0.0
        # Same worker-thread contract as prepare_artifact: stand aside for
        # CUDA graph capture rather than invalidate it. The gate enters FIRST;
        # _gated_prepare_stream's activation-event wait is itself CUDA and
        # used to run before the gate (Review blocking #1).
        from mesh.runtime.capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.background(), _gated_prepare_stream(self, stream):
            for artifact in artifacts:
                manifest = artifact.manifest
                _m0 = _time.perf_counter()
                runtime_index, expert_id, runtime = self._runtime_for(
                    manifest.key
                )
                current = self.read_authoritative_state(
                    runtime_index=runtime_index,
                    expert_id=expert_id,
                )
                _t_read_total += _time.perf_counter() - _m0
                if manifest.kind == "patch":
                    if current.base_version != manifest.base_version:
                        raise RuntimeError(
                            "expert-state patch base version is not active"
                        )
                    if current.checksum != manifest.base_checksum:
                        raise RuntimeError(
                            "expert-state patch base checksum is not active"
                        )
                self._refuse_same_version_keyframe_conflict(current, manifest)
                _allow_var_contrib = bool(getattr(self, "allow_variable_contributor_count", False))
                decoded = decode_federated_expert_state(
                    artifact.payload,
                    current.codes,
                    expected_kind=manifest.kind,
                    expected_base_version=manifest.base_version,
                    expected_new_version=manifest.new_version,
                    expected_state_checksum=manifest.new_checksum,
                    expected_alpha_count=runtime.alpha_count,
                    expected_scale_rows=runtime.scale_rows,
                    expected_carry_count=runtime.packed_carry_width(),
                    expected_contributor_count=(None if _allow_var_contrib else self.world_size),
                    device=runtime.state.device,
                )
                # r37 A5 (Review round 2, P1): the seed comes from the artifact that
                # actually installs -- this decode verified the payload against this
                # checksum.
                self._note_issued_state_checksum(
                    manifest.key,
                    int(decoded.new_version),
                    int(decoded.scale_version),
                    str(decoded.state_checksum),
                    confirmed=True,
                )
                if _allow_var_contrib:
                    sequence = (
                        int(decoded.contribution_sequences[self.composer_id])
                        if 0 <= int(self.composer_id) < len(decoded.contribution_sequences)
                        else -1
                    )
                else:
                    sequence = int(
                        decoded.contribution_sequences[self.composer_id]
                    )
                with self._snapshot_lock:
                    local_snapshot = (
                        self._snapshots.get((manifest.key, sequence))
                        if sequence >= 0
                        else None
                    )
                if sequence >= 0 and local_snapshot is None:
                    # Second copy of the snapshot-missing tripwire (the
                    # BATCH prepare path -- the `spb:` failures). The
                    # 2026-08-18 soft-recovery only patched the singular
                    # prepare_artifact; this site kept hard-raising and is
                    # what the incident arms were actually hitting. Same
                    # recovery: the snapshot is only a validation input,
                    # the install payload is owner-provided -- skip
                    # validation, take the install, resync the factor wire
                    # with a lossless absolute row next capture.
                    self._invalidate_wire_reference_at(
                        runtime_index, expert_id, runtime
                    )
                    _sstats = getattr(self, "_prepare_stats", None)
                    if _sstats is None:
                        _sstats = self._prepare_stats = {}
                    _sstats["prepare_snapshot_missing"] = (
                        _sstats.get("prepare_snapshot_missing", 0.0) + 1.0
                    )
                if local_snapshot is not None:
                    runtime.validate_anchor_snapshot(
                        [expert_id],
                        local_snapshot.factor_rows,
                        local_snapshot.total_assignment_counts,
                    )
                members.append(
                    (
                        artifact,
                        _FoldItem(runtime_index, expert_id),
                        decoded,
                        local_snapshot,
                    )
                )
            _t_decode = _time.perf_counter()
            device = self.coordinator.runtimes[0].state.device
            install_by_position: dict[int, object] = {}
            # One batched install per JUMP POLICY: allow_version_jump is a
            # cohort-level flag. Keyframes and relay-consolidated patches
            # ("evl-cons-*", EXPERT_VERSION_LOG.md §3.1) jump; owner patches
            # do not (Review EVL-client r4 #1).
            def _jumps(a) -> bool:
                return a.manifest.kind == "keyframe" or str(
                    a.manifest.update_id
                ).startswith("evl-cons-")

            for kind, jump in (("patch", False), ("patch", True), ("keyframe", True)):
                positions = [
                    index
                    for index, (a, _item, _d, _s) in enumerate(members)
                    if a.manifest.kind == kind and _jumps(a) == jump
                ]
                if not positions:
                    continue
                items = [members[i][1] for i in positions]
                codes = torch.cat(
                    [members[i][2].codes.reshape(-1) for i in positions]
                )
                alphas = torch.cat(
                    [members[i][2].alphas.reshape(-1) for i in positions]
                )
                carry = torch.cat(
                    [members[i][2].carry.reshape(1, -1) for i in positions],
                    dim=0,
                )
                versions = torch.tensor(
                    [
                        [
                            members[i][0].manifest.new_version,
                            members[i][2].scale_version,
                        ]
                        for i in positions
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                cohort = self.coordinator.prepare_code_install(
                    items,
                    codes,
                    alphas,
                    versions,
                    carry,
                    advance_versions=True,
                    allow_version_jump=jump,
                    stream=stream,
                    record_event=True,
                )
                splits = self.coordinator.split_code_install(cohort)
                for member_index, position in enumerate(positions):
                    install_by_position[position] = splits[member_index]
        _t_install = _time.perf_counter()
        count = float(len(artifacts))
        _stats["prepare_calls"] = _stats.get("prepare_calls", 0.0) + count
        _stats["prepare_batched_groups"] = (
            _stats.get("prepare_batched_groups", 0.0) + 1.0
        )
        _stats["prepare_read_ms"] = (
            _stats.get("prepare_read_ms", 0.0) + _t_read_total * 1000.0
        )
        _stats["prepare_decode_ms"] = _stats.get("prepare_decode_ms", 0.0) + (
            (_t_decode - _t0) - _t_read_total
        ) * 1000.0
        _stats["prepare_install_ms"] = _stats.get(
            "prepare_install_ms", 0.0
        ) + (_t_install - _t_decode) * 1000.0
        return tuple(
            PreparedAsyncFederatedInstall(
                artifact=artifact,
                decoded=decoded,
                code_install=install_by_position[index],
                local_snapshot=snapshot,
            )
            for index, (artifact, _item, decoded, snapshot) in enumerate(
                members
            )
        )

    def _compare_prepared_parity(self, serial, batched) -> None:
        """Bitwise-compare two preparations of one group; log the verdict."""
        import dataclasses as _dc

        _stats = self._prepare_stats

        def _staged(prepared):
            code = prepared.code_install
            yield "versions", code.versions
            yield "versions_list", getattr(code, "versions_list", None)
            for member in code.runtime_rows:
                yield "local_ids", member.local_ids
                yield "selected_alphas", member.selected_alphas
                yield "selected_carry", member.selected_carry
                yield "positions_list", getattr(
                    member, "positions_list", None
                )
                yield "local_ids_list", getattr(
                    member, "local_ids_list", None
                )
                rows = member.rows
                if rows is None:
                    continue
                for field in _dc.fields(rows):
                    if field.name in ("ready_event", "prepare_stream"):
                        continue
                    value = getattr(rows, field.name)
                    if isinstance(value, dict):
                        for key in sorted(value, key=repr):
                            yield f"rows.{field.name}[{key}]", value[key]
                    else:
                        yield f"rows.{field.name}", value

        mismatches: list = []
        # Parity runs on the prepare WORKER thread after both gated
        # preparations returned: its device synchronize and tensor compares
        # are background CUDA and must stand aside for a capture too (Review
        # promoted finding; the gate is re-entrant if a caller already holds
        # it).
        from mesh.runtime.capture_gate import CAPTURE_GATE

        try:
            with CAPTURE_GATE.background():
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                for index, (a, b) in enumerate(
                    zip(serial, batched, strict=True)
                ):
                    for (name_a, va), (name_b, vb) in zip(
                        _staged(a), _staged(b), strict=True
                    ):
                        if name_a != name_b:
                            mismatches.append((index, f"{name_a}!={name_b}"))
                            break
                        if torch.is_tensor(va) != torch.is_tensor(vb):
                            mismatches.append((index, f"{name_a}:type"))
                            continue
                        if torch.is_tensor(va):
                            if va.shape != vb.shape or va.dtype != vb.dtype:
                                mismatches.append((index, f"{name_a}:shape"))
                            elif not torch.equal(va, vb):
                                mismatches.append((index, f"{name_a}:bytes"))
                        elif va != vb:
                            mismatches.append((index, f"{name_a}:host"))
        except Exception as exc:  # a structural difference IS a mismatch
            mismatches.append((-1, f"structure:{type(exc).__name__}"))
        outcome = (
            "prepare_parity_groups_ok"
            if not mismatches
            else "prepare_parity_groups_mismatch"
        )
        _stats[outcome] = _stats.get(outcome, 0.0) + 1.0
        if mismatches:
            seen = _stats.get("prepare_parity_log_lines", 0.0)
            if seen < 20.0:
                _stats["prepare_parity_log_lines"] = seen + 1.0
                print(
                    f"prepare_parity_MISMATCH n={len(mismatches)} "
                    f"first={mismatches[:6]}",
                    flush=True,
                )

    @staticmethod
    def is_ready(prepared: PreparedAsyncFederatedInstall) -> bool:
        return prepared.is_ready()

    @torch.no_grad()
    def apply_prepared_many(self, prepared_list) -> None:
        """Cohort activation: batch the GPU commits, keep per-artifact books.

        The 82ms/step of per-artifact commit overhead is launch-bound; one
        merged commit per poll collapses it. Validation and post-commit
        bookkeeping remain exactly the per-artifact code, run around the
        single merged commit.

        b129 OOM root cause (rca_oom/ROOT_CAUSE.md): a failed cohort used to
        keep every member AND the merged ``torch.cat`` copy alive through
        exception reference cycles (``_first_error`` + ``raise ... from
        _first_error``) until a gen-2 collection. Now the merge, commit and
        bookkeeping run in `_install_cohort`, which drops the merged copy in a
        ``finally``, reduces every caught error to its repr and returns a
        tensor-free outcome; the error raised here is built from strings after
        that frame is gone, and this frame clears its cohort list. The
        cohort's transient peak (members + merged copy) is bounded at
        admission/selection time by the receiver's device budget, never here.
        """
        import os as _os

        prepared_list = list(prepared_list)
        if not prepared_list:
            return
        if (
            len(prepared_list) == 1
            or _os.environ.get("MESH_ACTIVATION_COHORT", "0") != "1"
        ):
            try:
                for prepared in prepared_list:
                    self.apply_prepared(prepared)
            finally:
                prepared = None
                prepared_list.clear()
            return
        try:
            outcome = self._install_cohort(prepared_list)
        finally:
            # This frame is on the traceback of whatever is raised below (or
            # of a fatal error from the helper): it must not hold the cohort.
            prepared_list.clear()
        commit_error = outcome["commit_error"]
        if commit_error is not None:
            # Nothing landed (the merged commit validates every member before
            # it mutates the bank): the receiver rolls the cohort back. The
            # error is already scrubbed (no frames, no tensors).
            raise commit_error
        first = outcome["first_bookkeeping_error"]
        if first is not None:
            # The merged install is COMMITTED: the receiver keeps its
            # bookkeeping and records the error (Review round-14 P1). No
            # `from`: the original exception is reduced to its repr.
            error = CommittedInstallError(f"post-commit bookkeeping failed: {first}")
            error.failed_members = max(1, int(outcome["bookkeeping_failures"]))
            raise error

    def _commit_cohort(self, prepared_list) -> bool:
        """Merge and commit the cohort. The merged copy lives only in this
        frame and is dropped before the frame exits, however it exits.

        Review fix-review r6 P1: the merge runs before any bank write; an
        exception raised by ``commit_code_install`` itself may come after it
        has written bank rows, so it is FATAL (``_commit_or_die``) -- the
        trainer stops loudly instead of the receiver rolling back versions
        over changed bytes."""
        merged = self.coordinator.merge_prepared_code_installs(
            [prepared.code_install for prepared in prepared_list]
        )
        try:
            return self._commit_or_die(merged, require_ready=False)
        finally:
            del merged

    def _commit_or_die(self, install, *, require_ready: bool) -> bool:
        """commit_code_install; an exception from inside it may follow a bank
        write, so it is FATAL (never a receiver rollback). Its two documented
        pre-mutation refusals stay ordinary failures: a False return
        (readiness) and the alpha validation that runs before any write
        (identified by its message; no extra device sync is added here)."""
        try:
            return bool(
                self.coordinator.commit_code_install(install, require_ready=require_ready)
            )
        except BaseException as error:  # noqa: BLE001
            if getattr(error, "fatal", False):
                raise
            if isinstance(error, RuntimeError) and str(error).startswith(
                "commit_code_install would write non-positive alphas"
            ):
                raise
            fatal = RuntimeError(
                "expert-state commit failed after it may have mutated the bank "
                f"(bank/receiver consistency cannot be guaranteed): {error!r}"
            )
            fatal.fatal = True  # type: ignore[attr-defined]
            raise fatal from error

    def _install_cohort(self, prepared_list) -> dict:
        """CAS + ONE merged commit + per-member bookkeeping; returns a
        tensor-free outcome. Only a FATAL error (integrity tripwire)
        propagates; a failed CAS/merge/commit is returned (scrubbed) as
        ``commit_error`` with nothing committed -- the historical all-or-
        nothing cohort semantics."""
        from mesh.runtime.async_expert_state import (
            install_error_record,
            scrub_exception,
        )

        outcome: dict = {
            "commit_error": None,
            "bookkeeping_failures": 0,
            "first_bookkeeping_error": None,
        }
        try:
            # Commit-time CAS for every member BEFORE the merged commit: one
            # stale member fails the cohort (the receiver rolls the selection
            # back and routes the keys through repair).
            for prepared in prepared_list:
                self._assert_commit_fresh(prepared)
            if not self._commit_cohort(prepared_list):
                raise RuntimeError("cohort expert state failed to activate")
        except BaseException as error:  # noqa: BLE001
            if getattr(error, "fatal", False):
                raise
            # Scrubbed in place: no frames (so no merged copy) survive.
            scrub_exception(error)
            outcome["commit_error"] = error
            return outcome
        try:
            self._merge_pair_support_telemetry()
        except Exception as error:  # noqa: BLE001 - after the commit:
            # a committed-install error, never an uncommitted one
            self._record_cohort_bookkeeping_error(
                outcome, install_error_record(error), count=False
            )
        # Per-member isolation (Review restart review 2, Q3): every member's
        # base is already COMMITTED by the merged install above, so one
        # member's bookkeeping exception must not skip the remaining
        # members' bookkeeping -- and in particular must not skip their
        # flagged RESTARTS (each member's restart rides its own
        # bookkeeping's finally). Record the first error (as text) and keep
        # going.
        fatal_error: BaseException | None = None
        for prepared in prepared_list:
            try:
                self._post_commit_bookkeeping(prepared)
            except BaseException as error:  # noqa: BLE001
                if getattr(error, "fatal", False):
                    if fatal_error is None:
                        fatal_error = error
                    continue
                self._record_cohort_bookkeeping_error(
                    outcome, install_error_record(error)
                )
        # start023 row 86: production activates through THIS merged path
        # (MESH_ACTIVATION_COHORT=1), so the install-readback audit must hook
        # here too, or it never runs (3,168 activations, 0 audits on v7b).
        # Review round-15 P1: the audit and the fence event are post-commit
        # too -- any failure there is a committed-install error.
        try:
            _device = self.coordinator.runtimes[0].state.device
            if _device.type == "cuda":
                # Review restart review, Q3b: recorded AFTER bookkeeping and the
                # restarts so the fence covers the restart's factor writes too;
                # a successor side-stream prepare must not race any of it.
                # Round-16: recorded BEFORE the readback audit so an audit
                # failure can never leave prepare workers on an old fence.
                _event = torch.cuda.Event()
                _event.record(torch.cuda.current_stream(_device))
                self._last_activation_event = _event
            # r37 A1.3: the cohort IS the poll -- sample it once, read back one
            # member (rotating). Ticking per member ran ~2 full authoritative
            # reads, each a device sync, on the training thread every poll.
            self._audit_install_cohort(prepared_list)
        except BaseException as error:  # noqa: BLE001
            if getattr(error, "fatal", False):
                if fatal_error is None:
                    fatal_error = error
            else:
                self._record_cohort_bookkeeping_error(
                    outcome, install_error_record(error), count=False
                )
        if fatal_error is not None:
            raise fatal_error
        return outcome

    @staticmethod
    def _record_cohort_bookkeeping_error(outcome: dict, record, *, count: bool = True) -> None:
        if count:
            outcome["bookkeeping_failures"] += 1
        if outcome["first_bookkeeping_error"] is None:
            outcome["first_bookkeeping_error"] = repr(record)

    # Alphas, carry, positions, versions and host caches ride beside the
    # packed rows; they are small next to them.
    _PREPARED_STATE_SIDE_BYTES = 1 << 20

    @torch.no_grad()
    def prepared_state_bytes_bound(self) -> int:
        """Bytes ONE prepared expert state retains, derived by construction
        from the code that allocates them (b129 OOM RCA; computed once at
        startup, the device budget provisions the lane's fixed prepare slots
        and cohort merge headroom with it):

        * the packed rows: one dry ``prepare_ternary_rows`` of a zero row per
          runtime -- the same packers, so every enabled encoding (ternary2,
          fp4, cutlass, transposes) is counted exactly (packed sizes depend
          only on shapes);
        * the gathered int8 code rows ``prepare_code_install`` builds (the
          legacy/test path keeps them as views; counted either way);
        * ``decoded.codes``: the canonical int8 codes of every projection;
        * carry rows (decoded + selected), at fp32 as an upper bound;
        * a side allowance for alphas, positions, ids, versions.
        """
        best = 0
        for runtime in self.coordinator.runtimes:
            state = runtime.state
            device = getattr(state, "device", None)
            inter, d_in = int(state.inter), int(state.d_in)
            gated = getattr(state, "a_gate", None) is not None
            projections = 3 if gated else 2
            codes_bytes = projections * inter * d_in
            total = 2 * codes_bytes   # gathered code rows + decoded.codes
            if hasattr(state, "prepare_ternary_rows"):
                ids = torch.zeros(1, dtype=torch.long, device=device)
                up = torch.zeros((1, inter, d_in), dtype=torch.int8, device=device)
                dn = torch.zeros((1, d_in, inter), dtype=torch.int8, device=device)
                gate = (
                    torch.zeros((1, inter, d_in), dtype=torch.int8, device=device)
                    if gated
                    else None
                )
                rows = state.prepare_ternary_rows(ids, up, dn, gate, record_event=False)
                views: set = set()
                for tensor in rows.tensors():
                    key = (tensor.data_ptr(), tensor.numel() * tensor.element_size())
                    if key not in views:
                        views.add(key)
                        total += key[1]
                del rows, ids, up, dn, gate
            try:
                carry_width = int(runtime.packed_carry_width())
            except Exception:  # noqa: BLE001
                carry_width = 0
            total += 2 * 4 * carry_width
            best = max(best, total)
        return int(best) + self._PREPARED_STATE_SIDE_BYTES

    def _acknowledge_consumed_snapshot(self, snapshot) -> None:
        """Advance member-side baselines for a fold-consumed local snapshot.

        Absolute rows (legacy mode, bootstrap, resync): the owner consumed the
        exact bf16 snapshot -- commit it as both the model anchor and the
        delta-wire reference. Delta rows: the owner consumed the DEQUANTIZED
        delta, so anchors and reference advance by exactly that; the shortfall
        stays in the local head (plus the EF residual) and ships next window.
        """
        # ONE lock hold for the decision AND the reference/anchor writes
        # (F5): the r38 pin expiry runs on prepare workers under this lock
        # and invalidates the reference -- a check-then-advance split across
        # two holds raced it back into the "never committed" raise.
        with self._snapshot_lock:
            self._acknowledge_consumed_snapshot_locked(snapshot)

    def _acknowledge_consumed_snapshot_locked(self, snapshot) -> None:
        runtime = self.coordinator.runtimes[snapshot.runtime_index]
        snapshot_key = (snapshot.key, snapshot.sequence)
        with self._snapshot_lock:
            _retired_ack = bool(getattr(snapshot, "retired", False))
            local_evidence = self._prepared_evidence.get(snapshot_key)
            # Any ack for this key's in-flight (or earlier) delta resolves the
            # in-flight state; the next capture may ship delta again.
            inflight = self._inflight_delta_sequences.get(snapshot.key)
            if inflight is not None and inflight <= int(snapshot.sequence):
                self._inflight_delta_sequences.pop(snapshot.key, None)
            # A consumed row of ours ends any refused-absolute streak.
            self._clear_absolute_refusal_strikes(snapshot.key)
        _gone_reason = None
        if not _retired_ack:
            _gone_reason = self._consumed_row_reference_gone(
                runtime, snapshot, local_evidence
            )
        if _retired_ack or _gone_reason is not None:
            # r38 (Review r2 #2): the row was retired (pin bound, or a wire
            # reference invalidation -- F5) after this install was prepared,
            # or (F5, belt and braces) the reference it was encoded against
            # is gone / the head it was captured from was rewritten. Either
            # way the reference must NOT be advanced/committed from it: the
            # consumed row resolves as "resync with a lossless absolute on
            # the next capture".
            self._acknowledge_without_wire_reference(
                runtime,
                snapshot,
                local_evidence,
                reason=(
                    "retired_row_acks" if _retired_ack else _gone_reason
                ),
            )
            return
        if snapshot.anchor_reset:
            # Whatever the outcome below, this key's reset row is no longer
            # in flight -- the serialization gate must reopen so a
            # persisting quarantine can ship a FRESH marker.
            getattr(self, "_inflight_reset_keys", set()).discard(snapshot.key)
            # Release the quarantine ONLY when the owner actually consumed
            # the reset: a lossless absolute whose manifest carries the
            # anchor_reset marker. The local flag alone is not proof -- a
            # row that shipped as a delta reached the owner WITHOUT the
            # marker and was subtracted against the stale slot (Review ae65
            # r7). The encode paths force absolutes for pending resets, so
            # a non-qualifying manifest here means quarantine must persist.
            _reset_manifest = None
            try:
                _reset_manifest = local_evidence.encoded.artifact.manifest
            except AttributeError:
                _reset_manifest = None
            if (
                _reset_manifest is not None
                and _reset_manifest.semantics == "absolute"
                and bool(getattr(_reset_manifest, "anchor_reset", False))
            ):
                pending_resync = getattr(
                    runtime, "pending_anchor_resync", None
                )
                if pending_resync is not None:
                    pending_resync.discard(snapshot.expert_id)
        config = runtime.config
        manifest = (
            local_evidence.encoded.artifact.manifest
            if local_evidence is not None
            else None
        )
        if manifest is not None and manifest.semantics == "delta":
            if config.factor_wire_error_feedback:
                runtime.store_factor_wire_residual_rows(
                    [snapshot.expert_id],
                    local_evidence.encoded.next_error_feedback.reshape(1, -1),
                )
            reconstructed = local_evidence.encoded.reconstructed.reshape(1, -1)
            runtime.advance_factor_wire_reference(
                snapshot.expert_id,
                reconstructed[0],
                snapshot.sequence,
            )
            runtime.anchor_rows_from_reconstructed(
                [snapshot.expert_id],
                reconstructed,
                snapshot.total_assignment_counts,
                box_member_totals=_box_member_totals_of(snapshot),
            )
            return
        if manifest is not None and config.factor_wire_semantics == "delta":
            # A consumed absolute row supersedes any accumulated delta
            # residual; carrying it forward would replay pre-resync error.
            if config.factor_wire_error_feedback:
                runtime.store_factor_wire_residual_rows(
                    [snapshot.expert_id],
                    torch.zeros_like(snapshot.factor_rows.reshape(1, -1)),
                )
            runtime.commit_factor_wire_reference(
                snapshot.expert_id,
                snapshot.factor_rows[0],
                snapshot.sequence,
            )
        elif manifest is None and config.factor_wire_semantics == "delta":
            # We cannot know what was shipped; force a lossless resync.
            runtime.invalidate_factor_wire_reference([snapshot.expert_id])
        if (
            local_evidence is not None
            and config.factor_wire_semantics == "absolute"
            and config.factor_wire_format == "hq4"
            and config.factor_wire_error_feedback
        ):
            runtime.store_factor_wire_residual_rows(
                [snapshot.expert_id],
                local_evidence.encoded.next_error_feedback.reshape(1, -1),
            )
        runtime.anchor_rows_from_snapshot(
            [snapshot.expert_id],
            snapshot.factor_rows,
            snapshot.total_assignment_counts,
            box_member_totals=_box_member_totals_of(snapshot),
        )

    @staticmethod
    def _consumed_row_reference_gone(runtime, snapshot, local_evidence):
        """Why a fold-consumed row can no longer ACK through the normal
        wire-reference arms, or None when it can (F5, start035).

        * ``consumed_row_generation_changed``: the head this row was captured
          from was rewritten since (freeze, reset, restart, GA reseed bump
          the head generation and re-root the anchors). Anchoring or
          committing a dead generation's row resurrects it.
        * ``consumed_delta_reference_gone``: a DELTA row whose reference was
          invalidated after the encode (orphan freeze / quarantine / head
          reset / box skip / pin expiry). Advancing it raised
          "cannot advance a factor wire reference that was never committed".
        * ``consumed_delta_reference_moved``: the reference is valid but is
          not the one the delta was encoded against (sequence or genesis
          epoch differ) -- advancing it would compound two histories.
        """
        captured_generation = int(getattr(snapshot, "head_generation", -1))
        if captured_generation >= 0:
            try:
                current_generation = int(
                    runtime.head_generation_view()[snapshot.expert_id]
                )
            except (AttributeError, IndexError, TypeError):
                current_generation = captured_generation
            if current_generation != captured_generation:
                return "consumed_row_generation_changed"
        try:
            manifest = local_evidence.encoded.artifact.manifest
        except AttributeError:
            return None
        if manifest.semantics != "delta":
            return None
        reference, sequence = runtime.factor_wire_reference_state(
            snapshot.expert_id
        )
        if reference is None:
            return "consumed_delta_reference_gone"
        if int(sequence) != int(manifest.anchor_sequence):
            return "consumed_delta_reference_moved"
        if int(manifest.anchor_sequence) == -2 and int(
            getattr(manifest, "anchor_epoch", -1)
        ) != int(runtime.factor_wire_reference_epoch_of(snapshot.expert_id)):
            return "consumed_delta_reference_moved"
        return None

    def _acknowledge_without_wire_reference(
        self, runtime, snapshot, local_evidence, *, reason: str
    ) -> None:
        """ACK a consumed row whose wire reference cannot follow it (F5).

        Invariants (gradient-mass conservation):
        * The wire reference stays INVALID, so the next capture of this key
          ships a lossless bf16 ABSOLUTE H'. The owner consumes it against
          its per-composer slot, which already holds everything it folded
          from us (including this row), so it receives exactly H' - slot:
          nothing lost, nothing counted twice.
        * The EF residual is ZEROED (delta mode): a lossless absolute
          supersedes the quantization tail -- the same rule the absolute
          ACK arm applies -- and a tail of a rewritten head is dead mass.
        * The local ANCHOR follows what the owner folded ONLY while the head
          generation is unchanged and the row's evidence is still held
          (delta: + dequantized delta, absolute: the exact row), so the
          local forward (base + head - anchor) does not count the folded
          mass twice until the resync. After a head rewrite the anchors
          were re-rooted at the rewritten head; they are left alone.
        """
        self._wire_stats = getattr(self, "_wire_stats", {})
        self._wire_stats[reason] = self._wire_stats.get(reason, 0.0) + 1.0
        if snapshot.anchor_reset:
            # The reset row is no longer in flight; the quarantine
            # (pending_anchor_resync) persists -- a fresh marker ships.
            getattr(self, "_inflight_reset_keys", set()).discard(snapshot.key)
        config = runtime.config
        if config.factor_wire_semantics != "delta":
            return
        # Sequence-aware (OOM RCA F1): a reference committed from a NEWER
        # consumed row of ours already supersedes this ACK -- a stale or
        # retired ACK must never invalidate it (nor touch its EF residual or
        # the anchors that newer ACK set). Provenance: snapshot sequences are
        # per-key monotonic across launches (launch time << 20, +1 per
        # capture), and a reference only takes a row's sequence when that
        # row's ACK commits/advances it (or a checkpoint restores exactly
        # that), so a valid reference sequence above this row's IS a later
        # consumed row of ours. Genesis (-2) and invalid (-1) never qualify.
        _reference, _reference_sequence = runtime.factor_wire_reference_state(
            snapshot.expert_id
        )
        if _reference is not None and int(_reference_sequence) > int(
            snapshot.sequence
        ):
            self._wire_stats["stale_ack_newer_reference_kept"] = (
                self._wire_stats.get("stale_ack_newer_reference_kept", 0.0)
                + 1.0
            )
            return
        runtime.invalidate_factor_wire_reference([snapshot.expert_id])
        if config.factor_wire_error_feedback:
            runtime.store_factor_wire_residual_rows(
                [snapshot.expert_id],
                torch.zeros(
                    1,
                    runtime.packed_factor_width(),
                    dtype=torch.bfloat16,
                ),
            )
        if reason == "consumed_row_generation_changed":
            return
        captured_generation = int(getattr(snapshot, "head_generation", -1))
        try:
            if captured_generation < 0 or captured_generation != int(
                runtime.head_generation_view()[snapshot.expert_id]
            ):
                return
        except (AttributeError, IndexError, TypeError):
            return
        try:
            manifest = local_evidence.encoded.artifact.manifest
        except AttributeError:
            # Evidence gone (pin expiry pops it): the owner consumed THIS row
            # (its sequence is in the fold) -- as an absolute (exact) or a
            # delta (exact up to its quantization tail). Anchoring the exact
            # snapshot under-counts at most that tail locally, which the
            # next lossless absolute delivers to the owner anyway; leaving
            # the anchor would count the whole folded row twice locally.
            manifest = None
        try:
            if manifest is not None and manifest.semantics == "delta":
                # Same totals guard the absolute arm applies internally.
                runtime.validate_anchor_snapshot(
                    [snapshot.expert_id],
                    snapshot.factor_rows,
                    snapshot.total_assignment_counts,
                )
                runtime.anchor_rows_from_reconstructed(
                    [snapshot.expert_id],
                    local_evidence.encoded.reconstructed.reshape(1, -1),
                    snapshot.total_assignment_counts,
                    box_member_totals=_box_member_totals_of(snapshot),
                )
            else:
                runtime.anchor_rows_from_snapshot(
                    [snapshot.expert_id],
                    snapshot.factor_rows,
                    snapshot.total_assignment_counts,
                    box_member_totals=_box_member_totals_of(snapshot),
                )
        except (RuntimeError, ValueError):
            # A newer ACK already anchored past this row: the anchor is
            # ahead of it, leave it.
            self._wire_stats["reference_gone_anchor_skipped"] = (
                self._wire_stats.get("reference_gone_anchor_skipped", 0.0)
                + 1.0
            )

    def _post_commit_bookkeeping(self, prepared) -> None:
        # LAST, after every other install bookkeeping: the coordinated
        # ReLoRA head restart the artifact may carry (manifest watermark).
        # The callers wrap the bookkeeping above in try/finally so a
        # bookkeeping exception cannot skip a flagged restart (Review restart
        # review, Q3).
        # Per-stage isolation (F5 / OOM RCA F1, start035): the bank is
        # already COMMITTED when this runs, so one failing stage (e.g. the
        # consumed-row ACK) must not skip the others -- evidence retirement
        # and dead-upload eviction were skipped with it, leaking host
        # snapshots and leaving pins/tokens live. Every stage runs; the first
        # non-fatal error is re-raised at the end (the callers still see a
        # committed-install error); a `fatal` error propagates immediately.
        _first_error: Exception | None = None

        def _stage_failed(stage: str, error: Exception) -> None:
            nonlocal _first_error
            if getattr(error, "fatal", False):
                raise error
            self._wire_stats = getattr(self, "_wire_stats", {})
            _name = f"post_commit_stage_errors_{stage}"
            self._wire_stats[_name] = self._wire_stats.get(_name, 0.0) + 1.0
            if _first_error is None:
                _first_error = error

        try:
            snapshot = prepared.local_snapshot
            manifest = prepared.artifact.manifest
            if snapshot is not None:
                try:
                    self._acknowledge_consumed_snapshot(snapshot)
                except Exception as error:  # noqa: BLE001 - stage isolation
                    _stage_failed("ack", error)
            try:
                self._apply_evidence_retirements(manifest)
            except Exception as error:  # noqa: BLE001 - stage isolation
                _stage_failed("retirements", error)
            # Node-level prereduce EF commit (2026-08-23): the owner consumed
            # a fold that includes this node's members (their sequences are in
            # `contribution_sequences`), so the node row we shipped for
            # (key, old base) was CONSUMED. Promote its candidate residual.
            # This is the same event member EF commits on; a WAN ACK alone is
            # not enough (an owner-dropped row must not rotate the residual).
            _cb = getattr(self, "on_node_row_consumed", None)
            if _cb is not None:
                # Review review 2, blocker 1: fire ONLY if this node's span
                # participated in the fold. Under QUORUM_FRAC=0.75 a straggler
                # node's leader still applies the artifact; promoting its pending
                # residual there would carry the quant-error of a row the owner
                # NEVER applied into the next window -- the factor-space failure
                # class again. Pass the participation set so the controller can
                # commit (we were folded) or discard (we were absent).
                try:
                    _cs_t = prepared.decoded.contribution_sequences
                    _ids = _local_node_composer_ids(int(self.composer_id), int(self.world_size))
                    _participated = any(int(_cs_t[i]) >= 0 for i in _ids if 0 <= i < int(_cs_t.numel()))
                except Exception:  # noqa: BLE001
                    _participated = False
                try:
                    _consumed = {
                        int(i): int(_cs_t[i])
                        for i in range(int(_cs_t.numel()))
                        if int(_cs_t[i]) >= 0
                    }
                except Exception:  # noqa: BLE001
                    _consumed = None
                try:
                    _cb(
                        manifest.key,
                        int(manifest.new_version) - 1,
                        int(manifest.new_version),
                        participated=_participated,
                        consumed=_consumed,
                    )
                except Exception as error:  # noqa: BLE001 - stage isolation
                    _stage_failed("node_row", error)
            try:
                _runtime_index, expert_id, runtime = self._runtime_for(
                    manifest.key
                )
                runtime.epochs[expert_id] = max(
                    int(runtime.epochs[expert_id]),
                    int(manifest.new_version),
                )
            except Exception as error:  # noqa: BLE001 - stage isolation
                _stage_failed("epochs", error)
            consumed_key = (
                (snapshot.key, snapshot.sequence) if snapshot is not None else None
            )
            # What the owner's fold says it consumed from THIS composer. -1 means
            # none of our rows went into this fold; otherwise it is the sequence
            # it folded. Distinguishes a row the owner may still re-anchor
            # (pending: owner consumed nothing of ours, or something OLDER) from
            # one it has moved past or REFUSED (it consumed this or a newer one).
            _owner_consumed_seq = -1
            try:
                _dec = getattr(prepared, "decoded", None)
                _cs = getattr(_dec, "contribution_sequences", None)
                if _cs is not None:
                    _owner_consumed_seq = int(_cs[int(self.composer_id)])
            except Exception:  # noqa: BLE001
                _owner_consumed_seq = -1

            def _retainable(sk, owner_seq: int) -> bool:
                # `contribution_sequences[us]` is a PER-FOLD record: -1 means the
                # owner folded nothing of ours THIS time -- our last anchor is
                # still what it holds, so an uploaded row anchored on that is
                # PENDING and re-anchorable. Any explicit sequence means the
                # owner consumed that row: a row anchored on it is current; a
                # row anchored on something OLDER was superseded/refused (the
                # desync case) and must evict -> absolute resync, as before.
                if owner_seq == -2:
                    return False  # owner REFUSED our row: evict -> absolute resync
                pe = self._prepared_evidence.get(sk)
                if pe is None and sk in self._pending_publish:
                    # Token set, wire record not yet registered (the
                    # worker is still encoding): the token is authoritative
                    # (round-5 M6) -- retain, never evict mid-encode.
                    return True
                try:
                    anchor = int(pe.encoded.artifact.manifest.anchor_sequence)
                except Exception:  # noqa: BLE001
                    return False  # unknown -> evict (old behaviour)
                if owner_seq == -1:
                    return True   # not in this fold: our anchor is still current
                # The owner's admission rule is EQUALITY (`_expected_sequence`).
                # `>=` kept offering a row anchored on a NEWER sequence than the
                # owner consumed, which it refuses -- the wedge -2 exists to stop,
                # just slower (Review review 2, item 4).
                return anchor == owner_seq
            if int(_owner_consumed_seq) >= 0:
                # The owner consumed a row of ours (whether or not we still
                # hold that snapshot): any refused-absolute streak is over.
                self._clear_absolute_refusal_strikes(manifest.key)
            with self._snapshot_lock:
                # r37 A1.2: indexed by key. Was `tuple(self._snapshots.items())` --
                # a full materialise + walk of every pending snapshot on the box,
                # under `_snapshot_lock`, on the TRAINING thread, once per
                # installed artifact. Same per-key order (insertion order
                # restricted to the key), same lock, and `items_for_key` also
                # returns a materialised tuple, so eviction while iterating is
                # as safe as it was.
                for snapshot_key, local_snapshot in self._snapshots.items_for_key(
                    manifest.key
                ):
                    if local_snapshot.base_version < manifest.new_version:
                        # Re-anchor retention (2026-08-23). The owner admits a
                        # row up to REANCHOR_LAG versions behind, but this
                        # cleanup used to delete EVERY older snapshot on the
                        # first unrelated base advance and invalidate the wire
                        # reference -- so re-anchor never fired and each advance
                        # forced a fresh lossless bf16 ABSOLUTE from all 8 local
                        # ranks. Absolutes bypass NODE_PREREDUCE and measured
                        # 91.6% of evidence bytes on the wire (34-47 Mbps/node
                        # against a 20 Mbps target). Keep an uploaded, still
                        # admissible row so its owner can fold it.
                        _lag = int(manifest.new_version) - int(
                            local_snapshot.base_version
                        )
                        if (
                            (
                                snapshot_key in self._uploaded_evidence
                                # Publisher may still deliver it (round-2
                                # #1): retain exactly like an uploaded row.
                                or snapshot_key in self._pending_publish
                            )
                            and snapshot_key != consumed_key
                            and 0 < _lag <= self.reanchor_lag_limit(manifest.key)
                            # The OWNER'S admission rule, evaluated locally: it
                            # accepts a delta only if row.anchor_sequence equals
                            # the sequence it last consumed from us, which the
                            # state artifact reports in contribution_sequences.
                            # A REFUSED row (desync) fails this -> evict+resync.
                            and _retainable(snapshot_key, _owner_consumed_seq)
                        ):
                            self.reanchor_rows_retained = (
                                getattr(self, "reanchor_rows_retained", 0) + 1
                            )
                            # The row is retained for the OWNER to re-anchor,
                            # and its delta pin STAYS LIVE (Review b019 round-2
                            # #1): releasing it here let the next capture ship
                            # a second delta against the same reference before
                            # the first resolved -- refused on consume, its
                            # cumulative increment lost. Under node prereduce
                            # the capture gate holds the key until the ACK or
                            # the ring eviction releases the pin; elsewhere the
                            # next capture ships an exact absolute.
                            continue
                        try:
                            self._evict_dead_upload(
                                snapshot_key,
                                local_snapshot,
                                consumed_key=consumed_key,
                                owner_consumed_seq=_owner_consumed_seq,
                                refusal_epoch=int(manifest.new_version),
                            )
                        except Exception as error:  # noqa: BLE001 - per-row isolation
                            _stage_failed("evict", error)
        finally:
            self._apply_restart_after_install_guarded(prepared)
        if _first_error is not None:
            raise _first_error

    def _evict_dead_upload(
        self,
        snapshot_key,
        local_snapshot,
        *,
        consumed_key,
        owner_consumed_seq: int,
        refusal_epoch: int | None = None,
    ) -> None:
        """Evict one uploaded-but-dead snapshot and pick the right resync.

        RESYNC POLICY (b019 reset-loop fix, 2026-09-05; supersedes the
        review-3 escalation ladder):

        * NOT REFUSED (-1: the owner folded nothing of ours; or it consumed
          a NEWER row of ours whose ACK just advanced the reference): the
          wire reference is still exactly what the owner's ledger points
          at, so the next capture ships a DELTA against it. The old code
          invalidated the reference on EVERY dead upload and forced a plain
          absolute -- which, under node prereduce, always met a slot the
          previous node row had staled: refused, head reset, repeat.
        * REFUSED (-2) on a delta: reference desync (the owner consumed
          something we never saw, or restarted). Invalidate; the next
          capture is a plain absolute. A fresh owner slot consumes it
          exactly; a node-row-staled slot consumes it as a
          zero-contribution RE-ANCHOR (commit_evidence_cohort) -- never a
          refusal, never a reset.
        * REFUSED (-2) on a plain ABSOLUTE: no longer expected from a
          current owner. Kept only as a bounded livelock breaker: after
          `_RESET_HEAD_AFTER_ABSOLUTE_REFUSALS` consecutive refused
          absolutes on one key the head generation resets (anchor_reset
          absolute, slot zeroed at the owner). One refusal never discards
          adapter progress.
        """
        evicted_evidence = self._prepared_evidence.get(snapshot_key)
        self._snapshots.pop(snapshot_key)
        self._prepared_evidence.pop(snapshot_key, None)
        was_uploaded = snapshot_key in self._uploaded_evidence
        self._uploaded_evidence.discard(snapshot_key)
        if getattr(local_snapshot, "anchor_reset", False):
            # An evicted reset row reopens the serialization gate: the
            # quarantine persists and the next capture ships a fresh marker.
            getattr(self, "_inflight_reset_keys", set()).discard(
                snapshot_key[0]
            )
        # Release THIS snapshot's delta pin BEFORE any early return (Review
        # b019 review #1, round-2 #1): the pin is set at encode time, so an
        # un-uploaded snapshot evicted by an overtaking install carried its
        # pin to the grave and the capture gate blocked the key forever.
        # Strictly per snapshot: an older live delta's pin must survive the
        # eviction of a newer absolute. A pending-publish snapshot only
        # reaches this point once it is beyond the re-anchor ring (the
        # cleanup loop retains it inside), where the owner can no longer
        # fold it -- so the publisher's late delivery is harmless.
        self._pending_publish.discard(snapshot_key)
        stale_inflight = self._inflight_delta_sequences.get(snapshot_key[0])
        if stale_inflight is not None and int(stale_inflight) == int(
            snapshot_key[1]
        ):
            self._inflight_delta_sequences.pop(snapshot_key[0], None)
        if not (was_uploaded and snapshot_key != consumed_key):
            return
        evicted_semantics = None
        try:
            evicted_semantics = (
                evicted_evidence.encoded.artifact.manifest.semantics
            )
        except AttributeError:
            evicted_semantics = None
        did_reset = False
        refused = int(owner_consumed_seq) == -2
        if (
            refused
            and evicted_semantics == "absolute"
            and not local_snapshot.anchor_reset
        ):
            _strikes = getattr(self, "_absolute_refusal_strikes", None)
            if _strikes is None:
                _strikes = self._absolute_refusal_strikes = {}
            _epochs = getattr(self, "_absolute_refusal_strike_epochs", None)
            if _epochs is None:
                _epochs = self._absolute_refusal_strike_epochs = {}
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["absolute_resync_refusals"] = (
                self._wire_stats.get("absolute_resync_refusals", 0.0) + 1.0
            )
            # ONE strike per refusing install (Review b019 review #5): the
            # -2 is a per-composer sentinel that the cleanup loop applies to
            # EVERY retained snapshot of this key, so several uploaded plain
            # absolutes evicted by one artifact must not each count -- one
            # refusal could otherwise manufacture the whole reset threshold.
            if refusal_epoch is not None and _epochs.get(
                snapshot_key[0]
            ) == int(refusal_epoch):
                _count = int(_strikes.get(snapshot_key[0], 0))
            else:
                _count = int(_strikes.get(snapshot_key[0], 0)) + 1
                _strikes[snapshot_key[0]] = _count
                if refusal_epoch is not None:
                    _epochs[snapshot_key[0]] = int(refusal_epoch)
            if _count >= _reset_head_after_absolute_refusals():
                # The count restarts; the EPOCH marker stays for the rest of
                # this install (Review b019 round-2 #2): further absolutes
                # evicted by the same artifact must not count -- with
                # threshold 1 they would reseed once per snapshot.
                _strikes.pop(snapshot_key[0], None)
                try:
                    self.coordinator.reset_adapter_head_generation(
                        local_snapshot.runtime_index,
                        local_snapshot.expert_id,
                        reason=(
                            f"owner refused {_count} consecutive plain "
                            "absolute resyncs (livelock breaker)"
                        ),
                    )
                    did_reset = True
                    self._wire_stats["head_generation_resets"] = (
                        self._wire_stats.get("head_generation_resets", 0.0)
                        + 1.0
                    )
                except Exception:  # noqa: BLE001 - fall back to plain resync
                    did_reset = False
        if not did_reset:
            _runtime = self.coordinator.runtimes[local_snapshot.runtime_index]
            _ref_seq = -1
            _ref_valid = False
            try:
                _ref_seq = int(
                    _runtime.factor_wire_reference_sequence[
                        local_snapshot.expert_id
                    ]
                )
                _ref_valid = bool(
                    _runtime.factor_wire_reference_valid[
                        local_snapshot.expert_id
                    ]
                )
            except (AttributeError, TypeError, IndexError):
                _ref_seq = -1
                _ref_valid = False
            if _ref_seq == -2 and not refused:
                # GENESIS reference, not refused: the owner still holds
                # nothing of ours, so the deterministic genesis remains the
                # exact base -- the next capture ships a fresh genesis
                # DELTA. Invalidating here forced a plain absolute whose
                # zero-anchor consume folds the anchored_balanced init
                # product into the master (Review balanced review: the
                # pre-consume invalidation edge).
                pass
            elif (
                not refused
                and _ref_valid
                and (
                    int(owner_consumed_seq) == -1
                    or consumed_key is not None
                )
            ):
                # Dead but NOT refused, and the reference is intact: either
                # the owner folded nothing of ours (its ledger still points
                # at our reference) or it consumed a newer row of ours that
                # this very install just ACKed (the reference advanced with
                # it). The next capture ships a DELTA against the reference
                # the owner expects; the head still holds the full increment.
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["dead_upload_reference_kept"] = (
                    self._wire_stats.get("dead_upload_reference_kept", 0.0)
                    + 1.0
                )
            else:
                # Refused (reference desync), or the owner consumed a row of
                # ours we no longer hold (the ACK could not advance the
                # reference): resync with a lossless absolute next capture.
                self._invalidate_wire_reference_at(
                    local_snapshot.runtime_index,
                    local_snapshot.expert_id,
                    _runtime,
                )

    def _clear_absolute_refusal_strikes(self, key: ExpertStateKey) -> None:
        """A consumed row of ours ends any refused-absolute streak.

        Called from the ACK path AND from the install cleanup whenever the
        artifact reports a positive sequence for this composer (Review b019
        review #7): a positive ACK whose snapshot was already GC'd never
        reaches _acknowledge_consumed_snapshot, which used to be the only
        clearing site, so a healed key kept its stale strikes.
        """
        _strikes = getattr(self, "_absolute_refusal_strikes", None)
        if _strikes:
            _strikes.pop(key, None)
        _epochs = getattr(self, "_absolute_refusal_strike_epochs", None)
        if _epochs:
            _epochs.pop(key, None)

    def _install_audit_every(self) -> int:
        """Audit cadence: `MESH_FEDERATED_RELORA_INSTALL_AUDIT_EVERY` (default
        32, unchanged; 0 = off). The value stays live -- only the parse is
        cached, keyed on the raw string, because this is read on the TRAINING
        thread once per installed artifact."""

        raw = os.environ.get("MESH_FEDERATED_RELORA_INSTALL_AUDIT_EVERY", "32")
        cached = getattr(self, "_install_audit_every_cached", None)
        if cached is not None and cached[0] == raw:
            return cached[1]
        try:
            every = int(raw or 0)
        except ValueError:
            every = 32
        self._install_audit_every_cached = (raw, every)
        return every

    def _should_audit_install(self) -> bool:
        """Tick the audit sampler once. All of the first 64 ticks, then every
        `_install_audit_every()`-th. One tick is one INSTALL on the single-key
        path and one POLL on the cohort path (r37 A1.3): with a cohort the
        readback is a full `read_authoritative_state` (gather + checksum D2H,
        i.e. a device sync) and ticking per member put ~2 of them on the
        training thread in EVERY poll."""

        every = self._install_audit_every()
        if every <= 0:
            return False
        count = self._install_audit_count = getattr(self, "_install_audit_count", 0) + 1
        return count <= 64 or count % every == 0

    def _audit_install_cohort(self, prepared_list) -> None:
        """Per-POLL audit for the merged cohort path.

        The cohort is one poll's worth of installs, so it is sampled once as a
        poll and, when it fires, exactly ONE member is read back -- rotating
        through the cohort positions so coverage still spreads across keys
        instead of always re-reading the lowest-sorted one.
        """

        if not prepared_list or not self._should_audit_install():
            return
        rotor = int(getattr(self, "_install_audit_rotor", 0))
        self._install_audit_rotor = rotor + 1
        self._count_stat("install_readback_cohort_audits")
        self._audit_install_readback(
            prepared_list[rotor % len(prepared_list)], sampled=False
        )

    def _audit_install_readback(self, prepared, *, sampled: bool = True) -> None:
        """start023 ledger row 80: after an install, the bank must read back
        EXACTLY the artifact's state (codes, alphas, carry, scale). Learners'
        evidence rows stamped base checksums that matched NO relay row while the
        owners' own keys round-tripped exactly, so a consumer's readback of an
        installed artifact diverges from the artifact -- this names the
        component, once per key, sampled (all of the first 64 ticks, then
        every MESH_FEDERATED_RELORA_INSTALL_AUDIT_EVERY, default 32; 0 = off).

        `sampled=False` means the caller already ticked the sampler
        (`_audit_install_cohort`) and this member is the one it chose.
        """
        if sampled and not self._should_audit_install():
            return
        try:
            manifest = prepared.artifact.manifest
            runtime_index, expert_id, _runtime = self._runtime_for(manifest.key)
            # r37 integration review, P1: the audit's whole job is to hash the BANK
            # and compare it with the manifest. Served from the cache it could compare
            # the manifest with itself -- A5 seeds the cache from that same manifest --
            # and pass with divergent bytes. Never cached, never seeded.
            current = self.read_authoritative_state(
                runtime_index=runtime_index, expert_id=expert_id, force_checksum=True
            )
            if int(current.base_version) != int(manifest.new_version):
                return  # another install landed meanwhile; not this artifact's readback
            if str(current.checksum) == str(manifest.new_checksum):
                self._count_stat("install_readback_verified")
                return
            self._count_stat("install_readback_mismatch")
            seen = getattr(self, "_install_readback_reported", None)
            if seen is None:
                seen = self._install_readback_reported = set()
            if manifest.key in seen:
                return
            seen.add(manifest.key)
            decoded = prepared.decoded
            d_codes = decoded.codes.reshape(-1).to(current.codes.device)
            r_codes = current.codes.reshape(-1)
            if d_codes.numel() == r_codes.numel():
                diff = d_codes != r_codes
                codes_diff = int(diff.sum())
                first = int(torch.nonzero(diff)[0]) if codes_diff else -1
            else:
                codes_diff, first = -1, -1
            d_al = decoded.alphas.reshape(-1).float().to(current.alphas.device)
            r_al = current.alphas.reshape(-1).float()
            alpha_max = (
                float((d_al - r_al).abs().max()) if d_al.numel() == r_al.numel() else float("nan")
            )
            print(
                "[install-readback-mismatch] "
                f"{manifest.key.wire_key} v{int(manifest.new_version)} kind={manifest.kind}: "
                f"manifest {str(manifest.new_checksum)[:12]} != readback {str(current.checksum)[:12]}; "
                f"codes_diff={codes_diff}/{int(r_codes.numel())} (artifact {int(d_codes.numel())}) "
                f"first_diff={first} alphas_max_abs_diff={alpha_max:.3e} "
                f"alphas={d_al.tolist()} vs {r_al.tolist()} "
                f"carry={int(decoded.carry.numel())}/{int(current.carry.numel())} "
                f"scale={int(decoded.scale_version)}/{int(current.scale_version)} "
                f"id={manifest.idempotency_key[-72:]}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - audit only, never blocks an install
            self._count_stat("install_readback_audit_errors")
            if getattr(self, "_install_audit_error_logged", 0) < 3:
                self._install_audit_error_logged = getattr(self, "_install_audit_error_logged", 0) + 1
                print(f"[install-readback-audit] skipped: {error!r}", flush=True)

    def apply_prepared(self, prepared: PreparedAsyncFederatedInstall) -> None:
        snapshot = prepared.local_snapshot
        if snapshot is not None:
            runtime = self.coordinator.runtimes[snapshot.runtime_index]
            runtime.validate_anchor_snapshot(
                [snapshot.expert_id],
                snapshot.factor_rows,
                snapshot.total_assignment_counts,
            )
        # Commit-time CAS: the state prepare observed must still be live.
        self._assert_commit_fresh(prepared)
        # b129 OOM RCA / Review fix-review r15: the same commit boundary as the
        # cohort path -- a pre-mutation refusal is an ordinary failure, any
        # other exception from inside the commit is fatal.
        if not self._commit_or_die(prepared.code_install, require_ready=True):
            raise RuntimeError("asynchronous expert state was not ready to activate")
        self._merge_pair_support_telemetry()
        try:
            # ONE bookkeeping implementation for the single-key and cohort
            # paths (F5): this path used to carry a verbatim copy of
            # `_post_commit_bookkeeping`, so fixes landed in one and not the
            # other. `_post_commit_bookkeeping` runs every stage in isolation
            # and the flagged ReLoRA restart LAST in its finally.
            _event_error: Exception | None = None
            try:
                _device = self.coordinator.runtimes[0].state.device
                if _device.type == "cuda":
                    # Prepare workers wait on this instead of the full default queue;
                    # recorded here so it covers every commit op just enqueued.
                    _event = torch.cuda.Event()
                    _event.record(torch.cuda.current_stream(_device))
                    self._last_activation_event = _event
            except Exception as error:  # noqa: BLE001 - bookkeeping still runs
                _event_error = error
            self._post_commit_bookkeeping(prepared)
            if _event_error is not None:
                raise _event_error
            # Round-16: the readback audit runs LAST, after the restart-
            # protecting block above, so an audit failure can never skip a
            # flagged restart; its failure is a committed-install error.
            self._audit_install_readback(prepared)
        except CommittedInstallError:
            raise
        except BaseException as error:  # noqa: BLE001
            if getattr(error, "fatal", False):
                raise
            # The single-key install is COMMITTED above: post-commit
            # bookkeeping failures must not roll the receiver back
            # (Review round-14 P1).
            raise CommittedInstallError(
                f"post-commit bookkeeping failed: {error!r}"
            ) from error

    def _apply_restart_after_install_guarded(self, prepared) -> None:
        """Run the coordinated restart; on failure make the retry REACHABLE.

        Review b019 round-4 H2: a restart that fails midway leaves the key
        quarantined (reset_incomplete) and pinned (_restart_epoch_pins).
        The controller poll re-executes it in place (retry_pinned_restart)
        before folding the key again; this wrapper only records the failure.
        The exception still propagates to the receiver.
        """
        try:
            self._apply_restart_after_install(prepared)
        except Exception:
            key = prepared.artifact.manifest.key
            try:
                self._on_restart_failed(key)
            except Exception:  # noqa: BLE001 - never mask the real failure
                pass
            if self._restart_retry_armed(key):
                # INSTALL COMMITTED, RESTART PENDING (Review b019 round-5
                # H1): the base and tensors are already advanced, the pin
                # and capture quarantine are armed, and the poll re-executes
                # the restart in place. Propagating an ordinary apply error
                # here made the receiver roll back its version/checksum
                # ledger (and, in cohort mode, every member's) while the
                # runtime stayed advanced -- persistent repair churn.
                self._wire_stats["relora_async_restart_failures_deferred"] = (
                    self._wire_stats.get(
                        "relora_async_restart_failures_deferred", 0.0
                    )
                    + 1.0
                )
                # One immediate in-place retry (round-6 H1): a transient
                # fault heals before training touches the partially reset
                # head; a persistent one stays pinned/quarantined for the
                # poll-boundary retry.
                if self.retry_pinned_restart(key):
                    self._wire_stats[
                        "relora_async_restart_failures_healed_inline"
                    ] = (
                        self._wire_stats.get(
                            "relora_async_restart_failures_healed_inline", 0.0
                        )
                        + 1.0
                    )
                return
            raise

    def _restart_retry_armed(self, key: ExpertStateKey) -> bool:
        """Whether a failed restart left the key pinned AND quarantined."""
        if key not in (getattr(self, "_restart_epoch_pins", None) or {}):
            return False
        try:
            _ri, expert_id, runtime = self._runtime_for(key)
        except Exception:  # noqa: BLE001
            return False
        return int(expert_id) in getattr(runtime, "reset_incomplete", ())

    def _on_restart_failed(self, key: ExpertStateKey) -> None:
        # The retry is artifact-free (retry_pinned_restart, driven from the
        # controller poll), so no repair keyframe is requested here: a bump
        # would only add version churn and could not heal an owned key.
        self._wire_stats = getattr(self, "_wire_stats", {})
        self._wire_stats["relora_async_restart_failures"] = (
            self._wire_stats.get("relora_async_restart_failures", 0.0) + 1.0
        )

    def _apply_restart_after_install(self, prepared) -> None:
        """Coordinated async ReLoRA head restart, executed at INSTALL time.

        Closes the P1 #8 gap: the sync driver restarts inside its lockstep
        fold; async folds are per-key and staggered, so the restart decision
        rides the fold artifact (FRS2 flag, owner predicate identical to the
        sync path) and EVERY node -- owner included -- executes it here,
        right after installing the new base. That makes the restart
        fleet-coordinated per key with no extra round trip, and the
        deterministic re-seed (epoch == new_version, already advanced by the
        install) reproduces identical fresh heads for the same composer on
        every replica of that composer's state.

        What restarts, mirroring the sync path plus the async-only ledgers:
        head factors re-seeded + runtime anchors re-rooted (reset_rows, which
        also invalidates the sender wire reference); adapter optimizer moments
        and per-expert step counters zeroed -- which IS the LR rewarm: the
        adapter schedule scales by steps/rewarm_steps until the counter
        refills; the owner factor anchor for the key popped; node-EF residuals
        and pre-restart inbox rows dropped via the controller hook; and this
        bridge's snapshots/pending rows/stale marks/refusals for the key
        cleared. The inbox purge is version-bounded and the per-composer
        sequence replay-guard survives, so late pre-restart rows die loudly
        while post-restart traffic is untouched.
        """
        manifest = prepared.artifact.manifest
        key = manifest.key
        saved_drains = (manifest.fleet_fold_clock or {}).get("restart_drains", {})
        record = saved_drains.get(str(key.expert_id), saved_drains.get(key.expert_id))
        if record is not None:
            rt = self._runtime_for(key)[2]
            current = fleet_clock(rt).restart_drains.get(key.expert_id)
            if current is None or (record["epoch"], record["revision"]) >= (current["epoch"], current["revision"]):
                fleet_clock(rt).restart_drains[key.expert_id] = record
                lane = getattr(self, "restart_drain_lane", None)
                if lane is not None:
                    # A COLLECT record never freezes on install: the head
                    # trains until the cutoff (NEXT section 5 (2)); the
                    # lane freezes after its final capture and thaws here.
                    # A publication that reseeds this head (a promotion
                    # keyframe during an unfinished drain) lets the lane
                    # take the retiring final BEFORE the reset below.
                    lane.record_installed(key, record, reseeds=int(
                        getattr(manifest, "last_restart_version", 0) or 0
                    ) > int(self._restart_applied_versions.get(key, 0)))
                elif record["phase"] != "COLLECT":
                    getattr(rt, "drain_frozen", set()).discard(key.expert_id)
        if manifest.fleet_fold_clock is not None:
            # The head's pinned policy rides every publication: a joining
            # learner adopts it from its first install, not only at a restart.
            from mesh.runtime.fold_cadence import pin_head_policy
            policies = manifest.fleet_fold_clock.get("head_policies", {})
            policy = policies.get(str(key.expert_id), policies.get(key.expert_id))
            if policy is not None:
                pin_head_policy(self._runtime_for(key)[2], key.expert_id, policy)  # version 0 unpins
        boundary = int(getattr(manifest, "last_restart_version", 0) or 0)
        if boundary <= 0:
            return
        applied = int(self._restart_applied_versions.get(key, 0))
        if boundary <= applied:
            return
        if manifest.fleet_fold_clock is not None:
            rt = self._runtime_for(key)[2]
            clock = fleet_clock(rt)
            for name in ("restarted", "rewarm_durations"):
                values = manifest.fleet_fold_clock.get(name, {})
                value = values.get(str(key.expert_id), values.get(key.expert_id))
                if value is not None:
                    getattr(clock, name)[key.expert_id] = int(value)
        self._execute_restart(key, boundary, int(manifest.new_version),
                              rewarm_steps=manifest.restart_rewarm_steps)

    def _noop_restart_watermark(self, key: ExpertStateKey, base: int) -> dict:
        """create_artifact kwargs for a NO-OP artifact's restart field.

        Exact applied watermark normally (round-5 M3). When the ledger was
        absent from the checkpoint this process resumed from (round-6 H3)
        its provenance is unknown, so fall back to the cadence floor of the
        current base -- never synthesize an exact zero.
        """
        # UNKNOWN provenance (round-7 H3): a key with NO ledger entry -- a
        # promoted/reintroduced owner staging a key it never restarted, or
        # a legacy checkpoint -- is not a known zero. Advertise the cadence
        # floor of the current base (the pre-M3 contract): a consumer that
        # already executed that boundary skips it; one that did not
        # executes it; the owner executes it at its next fold install. An
        # explicit entry (including a recorded zero) is exact.
        # Absence alone is the unknown signal (round-8): every hosted key
        # starts with an explicit 0 at construction, a legacy load clears
        # the map, and a key regains an exact entry the moment it executes
        # a boundary -- a sticky global legacy flag would keep flooring a
        # key whose exact truth is already recorded.
        applied = self._restart_applied_versions.get(key)
        if applied is None:
            return {"restart_boundary_version": int(base)}
        return {"restart_watermark_exact": int(applied)}

    def retry_pinned_restart(self, key: ExpertStateKey) -> bool:
        """Re-execute a coordinated restart whose first attempt failed.

        Review b019 round-4 H2. The epoch pin makes the re-execution
        idempotent, so no new artifact is needed: the poll retries it in
        place (owners cannot receive their own repair keyframes through the
        install path, so an artifact-based retry could never heal an owned
        key). Returns True when the key is no longer pinned.
        """
        pins = getattr(self, "_restart_epoch_pins", None) or {}
        pin = pins.get(key)
        if pin is None:
            return True
        if key not in self._locations:
            return False
        _ri, expert_id, runtime = self._runtime_for(key)
        live_base = int(runtime.base_versions[expert_id])
        if len(pin) > 2:
            # Logical version = the LIVE base (round-7 M: a newer artifact
            # may have activated since); the cleanup cutoff is taken from
            # the pin inside _execute_restart (round-5 M2).
            version = max(live_base, int(pin[2]))
            if live_base < int(pin[2]):
                # A restored pin AHEAD of a backward-restored runtime
                # (round-6 L9): executing it would set future floor and
                # watermark state against a base that never installed it.
                # Stay pinned and quarantined until the base catches up.
                self._wire_stats = getattr(self, "_wire_stats", {})
                self._wire_stats["relora_async_restart_retry_ahead_of_base"] = (
                    self._wire_stats.get(
                        "relora_async_restart_retry_ahead_of_base", 0.0
                    )
                    + 1.0
                )
                return False
        else:
            version = max(live_base, int(pin[0]))
        try:
            self._execute_restart(key, int(pin[0]), version)
        except Exception:  # noqa: BLE001 - stays pinned and quarantined
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["relora_async_restart_retry_failures"] = (
                self._wire_stats.get("relora_async_restart_retry_failures", 0.0)
                + 1.0
            )
            return False
        return key not in pins

    def _restart_rewarm_length(self, key: ExpertStateKey, boundary: int) -> int:
        if boundary <= 0 or not self.coordinator.optimizer.config.rewarm_tokens:
            return 0
        for windows in (self._restart_rewarm_windows, self._restart_head_rewarm_windows):
            previous = windows.get(key)
            if previous is not None and previous[0] == boundary:
                return previous[1]
        return self.coordinator.optimizer.effective_rewarm_steps()

    def _execute_restart(
        self, key: ExpertStateKey, boundary: int, new_version: int, *, rewarm_steps: int = 0
    ) -> None:
        """The coordinated restart proper (see _apply_restart_after_install)."""
        length = self._restart_rewarm_length(key, boundary)
        if rewarm_steps:
            length = int(rewarm_steps)
        if length:
            self._restart_head_rewarm_windows[key] = (int(boundary), length)
        runtime_index, expert_id, runtime = self._runtime_for(key)
        # SELF-CONTAINED epoch (Review restart review 2, Q4): the epoch
        # advance normally happens inside the bookkeeping this restart's
        # finally wraps -- an ACK exception could reach here with the STALE
        # epoch, reseeding with a different seed than every other node and
        # burning the watermark. Derive the epoch from the manifest, which
        # is what every replica agrees on, regardless of how much of the
        # bookkeeping ran.
        # EPOCH PIN (Review b019 round-2 #5): the seed for this boundary is
        # fixed on the FIRST attempt and reused by any retry, so a failure
        # anywhere between the reseed and the watermark (recorded LAST in
        # this function) makes the next install re-run an IDEMPOTENT reseed
        # -- bit-identical head, same genesis epoch -- instead of a second,
        # different one. Every other step below is a pop/discard and is
        # idempotent by construction.
        _pins = getattr(self, "_restart_epoch_pins", None)
        if _pins is None:
            _pins = self._restart_epoch_pins = {}
        _pinned = _pins.get(key)
        # Logical progress is separate from the seed epoch (round-3 M5): a
        # retry on a later manifest seeds with the PINNED epoch but leaves
        # the runtime's logical epoch at the later value a clean replica has.
        _logical_epoch = max(
            int(runtime.epochs[expert_id]), int(new_version)
        )
        # cleanup_version: the version whose install first executed (and
        # failed) this boundary. A retry -- explicit, or a NEWER artifact
        # carrying the same boundary -- anchors the ring floor, the inbox
        # purge and the lineage filter there (round-6 M5), never at a live
        # version that moved since; the logical epoch still follows
        # new_version.
        cleanup_version = int(new_version)
        if _pinned is not None and int(_pinned[0]) == int(boundary):
            _epoch = int(_pinned[1])
            if len(_pinned) > 2:
                cleanup_version = min(int(_pinned[2]), int(new_version))
            self._wire_stats = getattr(self, "_wire_stats", {})
            self._wire_stats["relora_async_restart_retries"] = (
                self._wire_stats.get("relora_async_restart_retries", 0.0)
                + 1.0
            )
        else:
            _epoch = int(_logical_epoch)
            # The pin carries the FAILED INSTALL's version (round-5 M2): a
            # retry must clean up (ring floor, inbox purge) at that version,
            # never at a live version a repair bump or activation moved
            # since -- that purged valid post-restart evidence.
            _pins[key] = (int(boundary), int(_epoch), int(new_version))
        # QUARANTINE (round-3 M6): arm reset_incomplete BEFORE the first
        # destructive write, exactly like the wrong-base reset. A failure
        # between here and the watermark leaves the key capture-blocked
        # (reset_capture_blocked) until the retry completes the restart, so
        # a partially restarted head never ships. Cleared last, below.
        _incomplete = getattr(runtime, "reset_incomplete", None)
        if _incomplete is None:
            _incomplete = set()
            runtime.reset_incomplete = _incomplete
        _incomplete.add(expert_id)
        try:
            runtime.epochs[expert_id] = int(_epoch)
            # Single reseed (Review restart review, Q4): optimizer.reset_rows()
            # would call runtime.reset_rows(increment_epoch=True) AGAIN --
            # double-seeding the head and leaving epochs = new_version + 1,
            # after which sparse participation makes epochs diverge across
            # composers. reset_expert_state clears moments + step counters (the
            # step counter IS the per-expert LR rewarm) without touching the
            # head. The epoch used for the deterministic seed is the pinned
            # one (new_version on a first attempt).
            # T8: the reseed mode is read AT the restart boundary (a control
            # pushed in the same step as this install is honoured).
            _opt = getattr(self.coordinator, "optimizer", None)
            if _opt is not None and hasattr(_opt, "_refresh_live_reseed_mode"):
                _opt._refresh_live_reseed_mode()
            runtime.reset_rows([expert_id], increment_epoch=False)
            # The head (and its genesis reference epoch) is seeded from the
            # pinned epoch; logical progress resumes at the later value.
        finally:
            # The head (and its genesis reference epoch) is seeded from the
            # pinned epoch; logical progress resumes at the later value
            # EVEN IF the reseed raised (round-7 M: an inline retry after a
            # newer same-boundary activation must not rewind the epoch).
            runtime.epochs[expert_id] = max(int(_logical_epoch), int(_epoch))
        self.coordinator.optimizer.reset_expert_state(runtime, expert_id)
        if length:
            self.coordinator.optimizer.rewarm_lengths[id(runtime)][expert_id] = length
        if runtime.config.fold_every_tokens and runtime.config.rewarm_tokens:
            clock = fleet_clock(runtime)
            opt = self.coordinator.optimizer
            from mesh.runtime.fold_cadence import head_policy
            opt.rewarm_lengths[id(runtime)][expert_id] = head_policy(runtime, expert_id)["rewarm_min_updates"]
            opt.rewarm_token_starts[id(runtime)][expert_id] = clock.restarted.get(expert_id, clock.tokens)
            opt.rewarm_token_lengths[id(runtime)][expert_id] = clock.rewarm_durations.get(expert_id, opt._rewarm_duration_tokens(runtime))
        # LINEAGE FLOOR (Review b019 review #3): the ring below is popped at
        # THIS install, so no base below this artifact's version can ever
        # re-anchor again -- including a base at/above the boundary when the
        # boundary was DEFERRED (a repair keyframe v3->v4 skips the restart;
        # the v4->v5 fold executes boundary 4, so base-v4 evidence is dead
        # although it is not "pre-boundary"). The controller's inbox rules
        # key off this floor, not the boundary.
        _floor_map = getattr(self, "_lineage_floor", None)
        if _floor_map is None:
            _floor_map = self._lineage_floor = {}
        _floor_map[key] = max(
            int(_floor_map.get(key, 0)), int(cleanup_version)
        )
        self.coordinator.owner_factor_anchors.pop(
            (runtime_index, expert_id), None
        )
        # The reset quarantine is moot after a coordinated restart (Review
        # b019 review #2): the head was fully re-seeded just above, the
        # owner popped every anchor slot for the key, and the reset marker's
        # snapshot is deleted below -- an un-ACKed marker would otherwise
        # leave reset_capture_blocked() true forever.
        _pending_resync = getattr(runtime, "pending_anchor_resync", None)
        if _pending_resync is not None:
            _pending_resync.discard(expert_id)
        hook = getattr(self.coordinator, "on_heads_restarted", None)
        if hook is not None:
            try:
                # Purge cutoff is this install's version minus one: after
                # the ring pop no base below it can fold on this node, and
                # a deferred boundary leaves dead rows AT the boundary base
                # (Review b019 review #3). The Review genesis-review concern
                # (a healing node deleting post-restart genesis rows) is
                # moot for the same reason -- those rows cannot re-anchor
                # here either; their senders recapture against the current
                # base. Owners install their own versions in order, so on
                # the only node with an inbox the cutoff is exact.
                hook(
                    runtime.layer_ordinal,
                    [expert_id],
                    int(cleanup_version) - 1,
                )
            except TypeError:
                # Older two-argument handlers (sync-path registrations).
                hook(runtime.layer_ordinal, [expert_id])
            except Exception:  # noqa: BLE001 - cleanup must not kill install
                pass
        with self._snapshot_lock:
            for snapshot_key in self._snapshots.keys_for_key(key):   # r37 A1.2: indexed
                self._snapshots.pop(snapshot_key)
                self._prepared_evidence.pop(snapshot_key, None)
                self._uploaded_evidence.discard(snapshot_key)
            self._inflight_delta_sequences.pop(key, None)
            # The reset-marker serialization gate and any refused-absolute
            # streak belong to the dead generation (Review b019 review #2/#7).
            getattr(self, "_inflight_reset_keys", set()).discard(key)
            self._clear_absolute_refusal_strikes(key)
            self._stale_anchor_slots.pop(key, None)
            # Every composer restarts this key at the SAME artifact install,
            # and the reset commits a GENESIS reference (anchor -2). The
            # consumed-sequence ledger must return to never-consumed (-1) or
            # the owner would refuse every post-restart genesis delta. The
            # inbox's wall-clock replay guard is separate and survives.
            self._consumed_evidence_sequences.pop(key, None)
            self._owner_intake.pop(key, None)
            _pend = getattr(self, "_pending_refusals", None)
            if _pend:
                _pend.pop(key, None)
            # Pre-restart bases must not be re-anchorable (Review restart
            # review, Q2: a delayed pre-restart row rode the lineage ring
            # into the fold and, with the owner anchor popped, replayed the
            # dead head). The ring restarts from the post-restart base:
            # entries at/above the cleanup version are POST-restart bases
            # (a content-identical bump between a failed attempt and its
            # retry) and stay foldable (round-6 M5); on a first attempt
            # every entry is below it and the ring empties as before.
            _ring = self._base_lineage.get(key)
            if _ring:
                _kept = [
                    (int(v), str(c))
                    for v, c in _ring
                    if int(v) >= int(cleanup_version)
                ]
                if _kept:
                    self._base_lineage[key] = _kept
                else:
                    self._base_lineage.pop(key, None)
            # Publisher tokens for the popped snapshots die with them.
            self._pending_publish = {
                sk for sk in self._pending_publish if sk[0] != key
            }
        # Diagnostics BEFORE the commit point and non-throwing (round-3 L1):
        # a logging error must not report a failed apply after the base
        # committed, nor sit between the watermark and the quarantine clear.
        self._wire_stats = getattr(self, "_wire_stats", {})
        self._wire_stats["relora_async_restarts"] = (
            self._wire_stats.get("relora_async_restarts", 0.0) + 1.0
        )
        restart_count = int(self._wire_stats["relora_async_restarts"])
        # Keep the initial examples, then emit bounded progress forever.
        # The previous first-eight-only log looked like restarts stopped.
        if restart_count <= 8 or restart_count % 1024 == 0:
            try:
                print(
                    "[relora-async-restart] "
                    f"{key.wire_key} v{int(new_version)} boundary={int(boundary)} "
                    f"completed_total={restart_count}: head "
                    "re-seeded (epoch-deterministic), adapter optimizer + "
                    "rewarm reset, owner anchor/EF/inbox/bridge ledgers for "
                    "the dead head generation cleared.",
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - diagnostics never fail a restart
                pass
        # WATERMARK LAST (round-2 #5): every step above is idempotent under
        # the epoch pin, so an exception anywhere leaves the boundary
        # un-recorded and the next flagged install re-executes it whole.
        # The three statements below are the literal final, non-throwing
        # operations: watermark, pin release, quarantine clear.
        self._restart_applied_versions[key] = boundary
        _pins.pop(key, None)
        _incomplete.discard(expert_id)

    def prepare_receiver_state_many(
        self,
        artifacts,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> tuple:
        """Receiver-facing name for the batched preparation."""
        return self.prepare_artifacts(artifacts, stream=stream)

    def apply_receiver_state_many(self, prepared_list) -> None:
        values = []
        for prepared in prepared_list:
            value = prepared.value
            if not isinstance(value, PreparedAsyncFederatedInstall):
                raise TypeError(
                    "receiver prepared an incompatible expert-state value"
                )
            if value.artifact.manifest != prepared.artifact.manifest:
                raise RuntimeError(
                    "prepared expert-state manifest changed before activation"
                )
            snapshot = value.local_snapshot
            if snapshot is not None:
                runtime = self.coordinator.runtimes[snapshot.runtime_index]
                runtime.validate_anchor_snapshot(
                    [snapshot.expert_id],
                    snapshot.factor_rows,
                    snapshot.total_assignment_counts,
                )
            values.append(value)
        try:
            self.apply_prepared_many(values)
        finally:
            # b129 OOM RCA: this frame (and the no_grad wrapper's args) sit on
            # the traceback of any install error -- they must not pin the
            # cohort's GPU tensors.
            values.clear()

    def apply_receiver_state(self, prepared: PreparedExpertState) -> None:
        value = prepared.value
        if not isinstance(value, PreparedAsyncFederatedInstall):
            raise TypeError("receiver prepared an incompatible expert-state value")
        if value.artifact.manifest != prepared.artifact.manifest:
            raise RuntimeError("prepared expert-state manifest changed before activation")
        self.apply_prepared(value)

    def active_roster(
        self,
    ) -> tuple[dict[ExpertStateKey, int], dict[ExpertStateKey, str]]:
        versions: dict[ExpertStateKey, int] = {}
        checksums: dict[ExpertStateKey, str] = {}
        for key, (runtime_index, expert_id) in self._locations.items():
            # Attestation surface (built once at controller construction): every
            # checksum here is hashed from the bank, never served from the cache.
            state = self.read_authoritative_state(
                runtime_index=runtime_index,
                expert_id=expert_id,
                force_checksum=True,
            )
            versions[key] = state.base_version
            checksums[key] = state.checksum
        return versions, checksums

    @property
    def pending_snapshot_count(self) -> int:
        with self._snapshot_lock:
            return len(self._snapshots)

    @property
    def pending_prepared_evidence_count(self) -> int:
        with self._snapshot_lock:
            return len(self._prepared_evidence)

    def state_dict(self) -> dict[str, object]:
        # §12 STAGE-SEAM AUDIT (Review convergence item 2): everything in
        # this payload is PROTOCOL/LEDGER state — pending refusals,
        # reset-generation ledgers, sequence counters, snapshots,
        # prepared evidence (whose next_error_feedback is wire-lane EF,
        # not an optimizer moment), lineage rings, consumption ledgers,
        # stale-anchor marks, restart_applied_versions. It contains NO
        # Adam/Muon moments (the nested expert optimizer serializes via
        # the coordinator's "optimizer" entry, which federated_relora.py
        # drops under MESH_STAGE_SEAM=1), so a stage seam restores this
        # payload unchanged.
        with self._snapshot_lock:
            return {
                "run_id": self.run_id,
                "membership_epoch": self.membership_epoch,
                # Owner-side refusals not yet delivered as -2 (Review review 2,
                # item 5): without this, a resume forgets the refusal and the
                # refused composer retains a dead row for a full lag window.
                "pending_refusals": [
                    (key.layer_index, key.expert_id, sorted(int(c) for c in comps))
                    for key, comps in (getattr(self, "_pending_refusals", None) or {}).items()
                ],
                # Owner-side reset-generation ledger (Review ae65 r9 #1): a
                # duplicate marker arriving after a resume must still be
                # recognized as already-zeroed.
                "reset_zeroed_generations": [
                    (key.layer_index, key.expert_id, int(composer), int(gen))
                    for (key, composer), gen in (
                        getattr(self, "_reset_zeroed_generations", None) or {}
                    ).items()
                ],
                "next_sequences": [
                    (key.layer_index, key.expert_id, value)
                    for key, value in self._next_sequences.items()
                ],
                "snapshots": [
                    {
                        "layer_index": snapshot.key.layer_index,
                        "expert_id": snapshot.key.expert_id,
                        "runtime_index": snapshot.runtime_index,
                        "base_version": snapshot.base_version,
                        "base_checksum": snapshot.base_checksum,
                        "fold_policy_version": snapshot.fold_policy_version,
                        "fold_window_index": snapshot.fold_window_index,
                        "fleet_capture_tokens": snapshot.fleet_capture_tokens,
                        "fold_window_tokens": snapshot.fold_window_tokens,
                        "fold_window_origin": snapshot.fold_window_origin,
                        "anchor_reset": bool(snapshot.anchor_reset),
                        "head_generation": int(
                            getattr(snapshot, "head_generation", -1)
                        ),
                        "sequence": snapshot.sequence,
                        "factor_rows": snapshot.factor_rows.detach().cpu(),
                        "assignment_counts": (
                            snapshot.assignment_counts.detach().cpu()
                        ),
                        "total_assignment_counts": (
                            snapshot.total_assignment_counts.detach().cpu()
                        ),
                        # box fields (WP11; Review round 6 #3): a pending box
                        # row must still prepare as a box row after a resume
                        "box_participants": [
                            int(p) for p in getattr(snapshot, "box_participants", ())
                        ],
                        "box_participant_counts": [
                            int(c) for c in getattr(snapshot, "box_participant_counts", ())
                        ],
                        "box_assignment_count": int(
                            getattr(snapshot, "box_assignment_count", -1)
                        ),
                        "box_total_assignment_count": int(
                            getattr(snapshot, "box_total_assignment_count", -1)
                        ),
                        "box_member_totals": [
                            int(v) for v in getattr(snapshot, "box_member_totals", ())
                        ],
                    }
                    for snapshot in self._snapshots.values()
                ],
                "prepared_evidence": [
                    {
                        "layer_index": prepared.snapshot.key.layer_index,
                        "expert_id": prepared.snapshot.key.expert_id,
                        "sequence": prepared.snapshot.sequence,
                        "artifact": prepared.encoded.artifact.to_bytes(),
                        "reconstructed": (
                            prepared.encoded.reconstructed.detach().cpu()
                        ),
                        "next_error_feedback": (
                            prepared.encoded.next_error_feedback.detach().cpu()
                        ),
                        "wire_error_norm": prepared.encoded.wire_error_norm,
                        "uploaded": key in self._uploaded_evidence,
                    }
                    for key, prepared in self._prepared_evidence.items()
                ],
                # ASYNC_EXPERT_LANE_V2 §2.1 (review finding #2): the base
                # lineage ring must survive a resume, or every lag-1 row in
                # flight across the restart hits the empty-ring exclusion —
                # re-creating one window of the exact QUALITY-LOSS class the
                # ring exists to remove.
                "base_lineage": [
                    (key.layer_index, key.expert_id, list(ring))
                    for key, ring in self._base_lineage.items()
                ],
                "fold_cadence": (policy_state(self.coordinator).state_dict()
                                 if policy_state(self.coordinator) is not None else None),
                "lineage_token_weights": [(k.layer_index, k.expert_id, v, w)
                                          for k, weights in getattr(self, "_lineage_token_weights", {}).items()
                                          for v, w in weights.items()],
                "lineage_clock_stamps": [(k.layer_index, k.expert_id, t)
                                          for k, t in getattr(self, "_lineage_clock_stamps", {}).items()],
                # Owner-side delta-reference ledgers (Review review 2, P0 #3).
                # Sender references are checkpointed (federated_relora.py);
                # without these the owner resumes with an EMPTY ledger,
                # expects anchor_sequence -1 from every composer, refuses
                # every restored delta, and the cohort returns None -- so no
                # artifact even exists to carry the -2 refusal. Both sides of
                # the protocol must restore together.
                "owner_intake": [(k.layer_index, k.expert_id, sorted(rows.items()))
                                  for k, rows in self._owner_intake.items()],
                "consumed_evidence_sequences": [
                    (key.layer_index, key.expert_id, t.detach().cpu().tolist())
                    for key, t in self._consumed_evidence_sequences.items()
                ],
                "stale_anchor_slots": [
                    (key.layer_index, key.expert_id, sorted(int(c) for c in slots))
                    for key, slots in self._stale_anchor_slots.items()
                ],
                "box_covered_steps": [
                    (key.layer_index, key.expert_id, sorted((int(c), int(s)) for c, s in steps.items()))
                    for key, steps in self._box_covered_steps.items()
                    if steps
                ],
                "restart_rewarm_windows": [
                    (key.layer_index, key.expert_id, boundary, length)
                    for key, (boundary, length) in self._restart_rewarm_windows.items()
                ],
                "restart_head_rewarm_windows": [
                    (key.layer_index, key.expert_id, boundary, length)
                    for key, (boundary, length) in self._restart_head_rewarm_windows.items()
                ],
                "restart_applied_versions": [
                    (key.layer_index, key.expert_id, int(version))
                    for key, version in self._restart_applied_versions.items()
                ],
                "lineage_floor": [
                    (key.layer_index, key.expert_id, int(version))
                    for key, version in getattr(
                        self, "_lineage_floor", {}
                    ).items()
                ],
                # A boundary whose restart is mid-retry keeps its seed pin
                # across a resume (round-2 #5).
                "restart_epoch_pins": [
                    (
                        key.layer_index,
                        key.expert_id,
                        int(pin[0]),
                        int(pin[1]),
                        int(pin[2]) if len(pin) > 2 else -1,
                    )
                    for key, pin in getattr(
                        self, "_restart_epoch_pins", {}
                    ).items()
                ],
                # Issued-version watermark (Review 51f2 r2 #2): the highest
                # base_version this owner ever created per key, INCLUDING a
                # fold artifact created but not yet activated at save time.
                # Without it a resume rebuilds post-fold masters under the
                # pre-fold version and the repair re-mints the published
                # v+1 with different bytes.
                "issued_versions": [
                    (key.layer_index, key.expert_id, int(version))
                    for key, version in self._issued_versions.items()
                ],
                "issued_scales": [
                    (key.layer_index, key.expert_id, int(scale))
                    for key, scale in self._issued_scales.items()
                ],
                "lineage_epochs": [
                    (key.layer_index, key.expert_id, int(epoch))
                    for key, epoch in self._lineage_epochs.items()
                ],
            }

    def load_state_dict(self, payload: Mapping[str, object]) -> None:
        if payload["run_id"] != self.run_id:
            from mesh.runtime.fleet_generation import resume_run_id

            expected = resume_run_id()
            if not expected or str(payload["run_id"]) != expected:
                raise RuntimeError("async bridge checkpoint run id mismatch")
            # Stage transition (finding #13): the checkpoint was written by
            # the DECLARED predecessor run. Pending snapshots and prepared
            # evidence are stamped with the old run id -- peers under this
            # run would reject every one -- so drop them exactly like a
            # cross-generation resume; they re-capture within one fold
            # window. The sequence counters keep this launch's fresh
            # wall-clock base. The predecessor's run id is NEVER adopted.
            print(
                "[stage-transition] async bridge checkpoint is from "
                f"declared predecessor run {payload['run_id']!r}; this run "
                f"is {self.run_id!r}. Discarding "
                f"{len(payload.get('snapshots', ()))} snapshot(s) and "
                f"{len(payload.get('prepared_evidence', ()))} prepared "
                "evidence artifact(s); they re-capture within one fold "
                "window.",
                flush=True,
            )
            with self._snapshot_lock:
                self._snapshots.clear()
                self._prepared_evidence.clear()
                self._uploaded_evidence.clear()
                self._inflight_delta_sequences.clear()
                self._pending_refusals = {}
                # Review review 4, THE remaining blocker: this fence used to
                # scorch the ledger/stale marks and invalidate references
                # while the coordinator checkpoint restored the matching
                # owner_factor_anchors -- so after a stage transition every
                # node-consumed member shipped a plain absolute into an
                # UNMARKED stale slot and the merge replayed the folded
                # node-row interval. A declared-predecessor checkpoint is
                # the same quiesced cut as the coordinator/runtime halves;
                # the durable trio restores together here exactly as it
                # does across the epoch fence.
                _counts = self._restore_durable_ledgers(payload)
            print(
                "[stage-transition] restored durable ledgers across the "
                f"run fence: {_counts[0]} consumption ledger(s), "
                f"{_counts[1]} stale-slot set(s), {_counts[2]} lineage "
                "ring(s); sender wire references stay valid.",
                flush=True,
            )
            self._notify_fence_listeners()
            return
        if int(payload["membership_epoch"]) != self.membership_epoch:
            from mesh.runtime.fleet_generation import epoch_fence_enabled

            if not epoch_fence_enabled():
                raise RuntimeError(
                    "async bridge checkpoint membership epoch mismatch"
                )
            # Generation fencing: with epochs derived from the fleet
            # generation, EVERY resume crosses an epoch boundary (each
            # barrier mints a new launch_id), so a same-run checkpoint from
            # another epoch is the normal case, not corruption. Its pending
            # snapshots and prepared evidence are stamped with the dead
            # generation's epoch -- peers would reject every one of them --
            # so drop them here and let the fold window re-capture. The
            # sequence counters keep this launch's fresh wall-clock base
            # (strictly ahead of anything the old generation shipped to the
            # relays). The epoch itself is NEVER adopted from a checkpoint:
            # resurrecting it is exactly the rollback-resume poisoning this
            # fence exists to stop.
            print(
                "[epoch-fence] async bridge checkpoint is from membership "
                f"epoch {int(payload['membership_epoch'])}; this generation "
                f"is epoch {self.membership_epoch}. Discarding "
                f"{len(payload.get('snapshots', ()))} snapshot(s) and "
                f"{len(payload.get('prepared_evidence', ()))} prepared "
                "evidence artifact(s) from the previous generation; they "
                "re-capture within one fold window.",
                flush=True,
            )
            with self._snapshot_lock:
                # TRANSIENT state dies with the generation: pending snapshots
                # and prepared/uploaded rows are stamped with the dead
                # epoch (peers reject them), and dead-generation refusals
                # name composers whose rows no longer exist (Review review 3,
                # #7). They re-capture within one fold window.
                self._snapshots.clear()
                self._prepared_evidence.clear()
                self._uploaded_evidence.clear()
                self._inflight_delta_sequences.clear()
                self._pending_refusals = {}
                # DURABLE protocol truth RESTORES across the fence (Review
                # review 4, Q4 -- this replaced an earlier fix that cleared
                # it). The owner consumption ledger, the anchor staleness
                # marks, the coordinator's owner_factor_anchors, and the
                # senders' wire references are four views of ONE fact,
                # checkpointed at the same quiesced fleet barrier. Clearing
                # the bridge halves while the coordinator/runtime halves
                # restore re-creates the P0 #1 replay through the resume
                # door: a node-consumed member's restored anchor SURVIVES
                # while its stale mark is dropped, so its first post-resume
                # absolute is anchored against the pre-node-fold row and
                # replays the folded interval. Snapshot sequences are
                # wall-clock based and strictly monotonic ACROSS generations
                # by design, so the restored ledger compares correctly
                # against new-generation rows. `next_sequences` deliberately
                # KEEPS this launch's fresh base (never rewound -- a rewind
                # could collide with rows the dead generation already
                # shipped to the relays).
                _counts = self._restore_durable_ledgers(payload)
            print(
                "[epoch-fence] restored durable ledgers across the fence: "
                f"{_counts[0]} consumption ledger(s), {_counts[1]} "
                f"stale-slot set(s), {_counts[2]} lineage ring(s); sender "
                "wire references stay valid (both halves restore from the "
                "same quiesced cut, so post-resume deltas fold without an "
                "absolute burst).",
                flush=True,
            )
            self._notify_fence_listeners()
            return
        _pr = payload.get("pending_refusals")
        if _pr:
            self._pending_refusals = {
                ExpertStateKey(int(li), int(ei)): set(int(c) for c in comps)
                for li, ei, comps in _pr
            }
        _rzg = payload.get("reset_zeroed_generations")
        if _rzg:
            self._reset_zeroed_generations = {
                (ExpertStateKey(int(li), int(ei)), int(comp)): int(gen)
                for li, ei, comp, gen in _rzg
            }
        with self._snapshot_lock:
            next_sequences = dict(self._next_sequences)
            for layer_index, expert_id, value in payload["next_sequences"]:
                key = ExpertStateKey(int(layer_index), int(expert_id))
                if key not in self._locations or int(value) < 0:
                    raise RuntimeError("invalid async bridge sequence checkpoint")
                next_sequences[key] = int(value)
            self._next_sequences = next_sequences
            # Shared with both fences -- includes the review-5 D1 schema
            # fail-closed check for pre-ledger checkpoints.
            self._restore_durable_ledgers(payload)
            self._snapshots.clear()
            for saved in payload["snapshots"]:
                key = ExpertStateKey(
                    int(saved["layer_index"]),
                    int(saved["expert_id"]),
                )
                runtime_index, expert_id, runtime = self._runtime_for(key)
                if (
                    runtime_index != int(saved["runtime_index"])
                    or expert_id != int(saved["expert_id"])
                ):
                    raise RuntimeError("async bridge snapshot location mismatch")
                sequence = int(saved["sequence"])
                snapshot = LocalHeadSnapshot(
                    key=key,
                    runtime_index=runtime_index,
                    expert_id=expert_id,
                    base_version=int(saved["base_version"]),
                    base_checksum=str(saved.get("base_checksum", "")),
                    fold_policy_version=int(saved.get("fold_policy_version", 0)),
                    fold_window_index=int(saved.get("fold_window_index", -1)),
                    fleet_capture_tokens=int(saved.get("fleet_capture_tokens", 0)),
                    fold_window_tokens=int(saved.get("fold_window_tokens", 0)),
                    fold_window_origin=int(saved.get("fold_window_origin", 0)),
                    anchor_reset=bool(saved.get("anchor_reset", False)),
                    head_generation=int(saved.get("head_generation", -1)),
                    sequence=sequence,
                    factor_rows=saved["factor_rows"].to(runtime.state.device),
                    assignment_counts=saved["assignment_counts"].to(
                        runtime.state.device
                    ),
                    total_assignment_counts=saved["total_assignment_counts"].to(
                        runtime.state.device
                    ),
                    box_participants=tuple(
                        int(p) for p in saved.get("box_participants", ())
                    ),
                    box_participant_counts=tuple(
                        int(c) for c in saved.get("box_participant_counts", ())
                    ),
                    box_assignment_count=int(saved.get("box_assignment_count", -1)),
                    box_total_assignment_count=int(
                        saved.get("box_total_assignment_count", -1)
                    ),
                    box_member_totals=tuple(
                        int(v) for v in saved.get("box_member_totals", ())
                    ),
                )
                runtime.validate_anchor_snapshot(
                    [expert_id],
                    snapshot.factor_rows,
                    snapshot.total_assignment_counts,
                )
                self._snapshots[(key, sequence)] = snapshot
            self._prepared_evidence.clear()
            self._uploaded_evidence.clear()
            for saved in payload.get("prepared_evidence", []):
                key = ExpertStateKey(
                    int(saved["layer_index"]),
                    int(saved["expert_id"]),
                )
                sequence = int(saved["sequence"])
                snapshot = self._snapshots.get((key, sequence))
                if snapshot is None:
                    raise RuntimeError(
                        "async bridge evidence checkpoint has no factor snapshot"
                    )
                artifact = FederatedHeadEvidence.from_bytes(saved["artifact"])
                encoded = EncodedFederatedHeadEvidence(
                    artifact=artifact,
                    reconstructed=saved["reconstructed"].to(
                        snapshot.factor_rows.device
                    ),
                    next_error_feedback=saved["next_error_feedback"].to(
                        snapshot.factor_rows.device
                    ),
                    wire_error_norm=float(saved["wire_error_norm"]),
                )
                prepared = PreparedLocalHeadEvidence(
                    snapshot=snapshot,
                    encoded=encoded,
                )
                self._prepared_evidence[(key, sequence)] = prepared
                if bool(saved["uploaded"]):
                    self._uploaded_evidence.add((key, sequence))
