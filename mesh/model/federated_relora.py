"""Exact-base federated ReLoRA for owner-sharded routed experts.

Every composer executes the same authoritative packed ternary expert bank and
trains a private low-rank update.  At staggered boundaries, adapter endpoints
are sent to the expert owner, merged as exact incremental products, folded
into the owner's persistent FP32 master, requantized, and broadcast back as
exact ternary codes.  Persistent heads are re-anchored at ordinary boundaries;
optional true ReLoRA restarts reset a head and its optimizer state.

This module deliberately does not reuse surrogate coordinates. Adapter
updates are parameter-space deltas to the exact expert matrices, so this
channel needs no function lift or surrogate-error compensation term. The
default ``fleet_average`` rule is the all-exact LTE quality control. The
``owner_full_control_variate`` rule additionally accumulates exact dense
gradients for each composer's 1/C owner shard, advances its FP32 masters with a
separate optimizer/clip domain, and atomically commits
``owner_target + lambda * (fleet_lte - owner_lte)``. The packed base remains
canonical inside each fold window. Tangent-channel lifting and heterogeneous
forward dispatch live outside this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mesh.optim.lora_muon import lora_muon_factor_update
from mesh.runtime.federated_relora_state import federated_expert_state_checksum
from mesh.model.federated_relora_owner_lane import (
    OwnerMasterLaneFailed,
    OwnerMasterLaneTimeout,
)
from mesh.runtime.active_assignment import publishing_owner as physical_owner
from mesh.optim.muon import (
    _dequantize_blockwise_int8,
    _quantize_blockwise_int8,
    newton_schulz_orthogonalize,
    normuon_normalize,
)

if TYPE_CHECKING:
    from mesh.model.moe_offload import OffloadedExpertState

# T8 (NEXT.md 5A): the two live adapter controls and their value sets live
# with the runtime_controls registry (one definition); the config fields
# below hold the sealed value.
from mesh.runtime.runtime_controls import (  # noqa: E402
    ADAPTER_GRAD_CORRECTION_MODES,
    ADAPTER_RESEED_MODES,
    FLEET_CORRECTION_SCALE_MAX,
    FLEET_MUON_BALANCE_MAX,
)
# Sample-row state machine (per expert, host side).
_GA_IDLE, _GA_ARMED, _GA_SAMPLING, _GA_READY = 0, 1, 2, 3


ADAPTER_SCALING_MODES = ("classic", "rslora")
# r37 A6: owned-row accumulation policy under owner step cadence (see config).
OWNER_ACCUM_DTYPES = ("bf16", "fp32")


def _matrices_norm(matrices) -> torch.Tensor:
    """Frobenius norm over a tuple of same-device matrices, as a 0-d tensor
    (no host sync; fold telemetry reads it later)."""
    return torch.sqrt(sum(matrix.float().square().sum() for matrix in matrices))


def adapter_product_scale(alpha: float, rank: int, scaling: str = "classic") -> float:
    """The LoRA product scale s in W_eff = W + s * B A.

    ``classic``: alpha / rank (LoRA). ``rslora``: alpha / sqrt(rank) (rank-stabilized LoRA,
    Kalajdzievski 2023): at alpha 16, rank 16 the classic scale is 1.0 and the rslora scale 4.0."""
    if scaling not in ADAPTER_SCALING_MODES:
        raise ValueError("adapter_scaling must be classic or rslora")
    if int(rank) <= 0:
        raise ValueError("rank must be positive")
    if scaling == "rslora":
        return float(alpha) / math.sqrt(float(rank))
    return float(alpha) / float(rank)

@dataclass(frozen=True)
class FederatedReLoRAConfig:
    rank: int = 16
    alpha: float = 16.0
    activation_recompute: str = "full"
    learning_rate_multiplier: float = 1.0
    adapter_weight_decay: float = 0.0
    adapter_optimizer: str = "adamw"
    adapter_initialization: str = "zero_b"
    adapter_muon_momentum: float = 0.95
    adapter_muon_momentum_dtype: str = "fp32"
    adapter_muon_state_block_size: int = 2048
    adapter_muon_nesterov: bool = True
    adapter_muon_lr_scale: float = 0.2
    adapter_muon_orthogonalizer: str = "owner_match"
    adapter_muon_sign_steps: int = 5
    adapter_muon_inverse_root_steps: int = 7
    adapter_muon_inverse_root_eps: float = 1e-5
    base_weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    rewarm_steps: int = 8
    rewarm_tokens: int = 0  # unset: legacy step-count schedule
    rewarm_min_steps: int = 8
    fold_start_step: int = 32
    fold_every: int = 32
    late_fold_start_step: int = 768
    late_fold_every: int = 128
    fold_min_global_assignments: int = 0
    fold_max_staleness_steps: int = 0
    fold_probe_every: int = 8
    layer_phase_stride: int = 7
    seed: int = 0x52454C4F5241
    sparse_flip_threshold: float = 0.05
    persistent_heads: bool = True
    restart_every_folds: int = 0
    # WP4 (2026-09-14): per-key fold/restart phase spreading + cadence in tokens.
    #   restart_phase_spread: "hash" = every key restarts at fold numbers offset by a
    #     stable hash of (layer, expert) mod restart_every_folds, so the fleet sees a
    #     uniform restart stream instead of fleet-wide waves every restart period
    #     (the P2 rescue measured ~2 h waves at 150/4); "off" = the legacy rule
    #     (restart when the key's own fold count hits a multiple).
    #   fold_phase_mode: "stride" = the legacy first-fold phase
    #     (expert_id + layer_ordinal * layer_phase_stride) mod fold_every;
    #     "hash" = stable hash of (layer, expert) mod fold_every; "off" = phase 0.
    #   cadence_accum_ref: the sealed launch accumulation count the fold/rewarm
    #     cadences were tuned at; > 0 scales fold_every / late_fold_every /
    #     rewarm_steps by accum_ref / accum_now whenever the live count changes
    #     (150/4/48 at 20 -> 75/300/24 at 40 -> 38/152/12 at 80) so exposure stays
    #     constant in TOKENS; 0 = fixed step cadences (legacy).
    #   Dataclass defaults are the LEGACY behaviour ("off" / "stride" / 0) so a
    #   directly constructed config (harnesses, tests) keeps its exact restart
    #   versions; production opts in through the trainer's env defaults
    #   (MESH_FEDERATED_RELORA_RESTART_PHASE_SPREAD=hash in run_training_node.sh).
    restart_phase_spread: str = "off"
    fold_phase_mode: str = "stride"
    cadence_accum_ref: int = 0
    # Token-keyed fold cadence (2026-09-16, docs/ops/FOLD_CADENCE_TOKENS.md).
    #   fold_every_tokens: the FLEET tokens one fold window covers (0 = the
    #     step cadence above is the primary control, legacy). The trainer
    #     uses the authority's fleet served-token total for capture/rounds.
    #     fold_every is only a reference step estimate for transport sizing;
    #     the exact token window is max(target, floor * stage reference rate).
    #   fold_expert_trigger_tokens: per-expert trigger, OFF at 0: a key is
    #     ALSO due for capture once its own evidence tokens (assignments on
    #     this box since its last capture anchor) reach the threshold; the
    #     step cadence stays as the ceiling. Experimental (doc section d).
    #   tokens_per_step_ref: the FLEET tokens one step consumes at
    #     cadence_accum_ref (the trainer's _resolve_fold_cadence value, 0 when
    #     the cadence is step-keyed). Consumed only by the token-denominated
    #     fold quorum grace / deadline slack knobs
    #     (federated_relora_controller.relora_fold_deadline_steps).
    fold_every_tokens: int = 0
    fold_expert_trigger_tokens: int = 0
    tokens_per_step_ref: int = 0
    fold_min_steps: int = 0  # legacy construction unchanged; token launches default 26
    restart_every_tokens: int = 0  # unset = legacy fold-count knob
    reanchor_tokens: int = 0  # unset = legacy version-count knob
    cadence_stage_counts: tuple[int, ...] = ()
    merge_weighting: str = "uniform"
    outer_learning_rate: float = 1.0
    outer_momentum: float = 0.0
    scale_policy: str = "macro_ema"
    scale_update_every: int = 8
    scale_ema: float = 0.9
    merge_rule: str = "fleet_average"
    fleet_correction_scale: float = 1.0
    # Fold balance (owner_full_control_variate). The legacy fold commits
    # owner_target + s * (fleet_mean - owner_adapter): one scale on both
    # terms, so no live knob could move the fleet term alone. Measured on
    # zeta b135 (1200 folds, 3 owners): owner full-rank movement 1.50 per
    # fold, correction 0.78, cosine -0.054; the correction is ~all the
    # owner-adapter subtraction and the fleet term from the other 22 nodes
    # is ~0.16. The subtracted rank-16 AdamW adapter barely resembles the
    # owner's Muon trajectory, so that term buys little and costs trit churn.
    #   owner_subtraction_coefficient: c in owner_target + s * mean - c *
    #     owner_adapter. None = legacy (c = s) on the linear path and the
    #     design's c = 1 under muon (where s does not scale the fleet term;
    #     fleet_muon_balance does). Env
    #     MESH_FEDERATED_RELORA_OWNER_SUBTRACTION_COEF ("" = legacy).
    #   fleet_update_optimizer: "linear" (the scaled mean) or "muon": the
    #     fleet mean goes through a per-expert Nesterov momentum buffer at the
    #     owner and a Newton-Schulz polar factor, rescaled per matrix to
    #     fleet_muon_balance x the owner's full-rank movement this fold
    #     (control variate) or to RMS fleet_muon_rms x fleet scale
    #     (fleet_average, where the fleet scale also scales the linear mean). Each
    #     fold is one optimizer step; momentum is not optional (subspaces are
    #     redrawn every fold, so one fold's polar factor weights projection
    #     noise like signal; the buffer keeps what persists across folds).
    #     The first fleet_muon_warmup_folds folds of a buffer ramp the step
    #     linearly (-1 = round(1 / (1 - beta))). Default beta 0.8 (5-fold
    #     horizon): persistent heads reset every ~10 folds, and a longer
    #     horizon would carry the old subspace's direction across a reset.
    owner_subtraction_coefficient: float | None = None
    fleet_update_optimizer: str = "linear"
    fleet_muon_balance: float = 1.0
    fleet_muon_beta: float = 0.8
    fleet_muon_warmup_folds: int = -1
    # fleet_average + muon: per-matrix RMS of the fleet step at fleet scale
    # 1. 1.2e-4 reproduces the b135 fleet term (~0.16 per fold over the
    # 2304x384 up and down matrices); the live fleet scale multiplies it.
    fleet_muon_rms: float = 1.2e-4
    owner_learning_rate_multiplier: float = 1.0
    owner_max_grad_norm: float = 1.0
    # r37 A6 owner step cadence: the expert-lane optimizer lap
    # (FederatedReLoRAAdamW.step -- adapter AdamW, master sync, box sync,
    # owner full-rank step, owner-master lane) runs once every K training
    # steps; the other K-1 steps only accumulate gradients (adapter factor
    # grads in place, owned full-rank grads in fp32 accumulators) and the lap
    # steps on the MEAN over the window, so clipping and the LR keep their
    # per-step semantics. 1 = the sealed per-step lap, byte-for-byte. Live:
    # runtime_controls entry `owner_step_every` (applied when the current
    # window closes, never mid-window). Env: MESH_FEDERATED_RELORA_OWNER_STEP_EVERY.
    owner_step_every: int = 1
    # Pure-ReLoRA owners (owner_full_control_variate only). True (default) =
    # the owner accumulates exact dense wgrads for its owned experts and takes
    # its own full-rank optimizer step, byte-for-byte the sealed behaviour.
    # False = the owner computes NO owned-expert dense gradient (no grouped
    # wgrad into owner banks, no intra-composer owner all_reduce, no owner
    # AdamW/Muon step, no owner-lane H2D/D2H): the owner is one more learner
    # whose adapter row is part of the fleet mean. The staged owner target
    # then equals the pre-window anchor, so the fold commits
    # anchor * decay + s * (fleet_mean - c * owner_adapter); c must be 0
    # (owner_subtraction_coefficient=0.0) for the plain scaled fleet mean.
    # Anchors, staged targets, adoption/demotion, EVL and telemetry are
    # unchanged. Env: MESH_FEDERATED_RELORA_OWNER_FULL_STEP (default "1").
    owner_full_step: bool = True
    # Where a deferred step's OWNED full-rank gradient accumulates while a
    # cadence window is open: "bf16" (default) = IN the existing owner bank
    # (grouped_wgrad keeps summing into it across the window; zero extra
    # memory; up to K-1 adds rounded in the bank's dtype -- bf16 on CUDA);
    # "fp32" = a lazily allocated fp32 side accumulator per owned row (exact
    # sum; 1.81 GB / 2.72 GB gated per owner at production geometry). Only a
    # memory/precision policy: never checkpointed state, a resume may differ.
    # Env: MESH_FEDERATED_RELORA_OWNER_ACCUM_DTYPE.
    owner_accum_dtype: str = "bf16"
    # P3 token-weighted owner step (Muon owner optimizers): each owned row's
    # post-Newton-Schulz update is scaled by min(1, sqrt(n / n_fair)), n = the
    # routed tokens behind that row's owner gradient this window, n_fair =
    # this composer's routed rows over the window / n_experts. Newton-Schulz
    # otherwise gives a starved row a full-size step on a noisy gradient.
    # Env: MESH_FEDERATED_RELORA_OWNER_TOKEN_SCALED_STEP (1 = on).
    owner_token_scaled_step: bool = False
    owner_optimizer: str = "adamw"
    owner_muon_momentum: float = 0.95
    owner_muon_beta2: float = 0.95
    owner_muon_eps: float = 1e-10
    owner_muon_nesterov: bool = True
    owner_muon_ns_steps: int = 5
    owner_muon_momentum_dtype: str = "int8"
    owner_muon_state_block_size: int = 2048
    factor_wire_format: str = "bf16"
    factor_wire_semantics: str = "absolute"
    factor_wire_block_size: int = 512
    factor_wire_error_feedback: bool = False
    factor_wire_rotation_seed: int = 0x485134
    code_wire_format: str = "legacy"
    canonical_carry_rank: int = 0
    canonical_carry_oversample: int = 4
    canonical_carry_power_iters: int = 1
    macro_flip_audit_samples: int = 0
    macro_flip_audit_lags: tuple[int, ...] = (2, 4, 8)
    macro_flip_audit_seed: int = 0x54524954
    # ---- adapter lane (WP2, 2026-09-14) -----------------------------------
    # One explicit expert LR contract: eta_adapter = lr_lane * adapter_lr_ratio
    # * warm_key [* the Muon shape term sqrt(max(m, n)) * adapter_muon_lr_scale].
    # lr_lane is the scheduled LR handed to step() (the trainer already folds the
    # live global and expert-lane multipliers into it). 1.0 = the legacy
    # contract byte-for-byte; the production wrapper sets 0.10 (Review #2).
    adapter_lr_ratio: float = 1.0
    # Adapter product scaling (owner 2026-09-21, the selected rsLoRA recipe):
    #   "classic" = alpha / rank (the legacy contract: 1.0 at alpha 16, rank 16);
    #   "rslora"  = alpha / sqrt(rank) (Kalajdzievski 2023, rank-stabilized: the
    #   product B A contributes 4x at rank 16 and the factor gradients stop
    #   shrinking with the rank). One number, ``scale``, read by the fused
    #   forward/backward kernels, the fold apply, the evidence codec and the
    #   LoRA-Pro correction alike, so every path sees the same product. Sealed
    #   for a run (every box must agree: the owner folds what the learners
    #   trained under); too hot -> tune down live through ``adapter_lr``.
    adapter_scaling: str = "classic"
    # Box sync: average adapter gradients over the box's local ranks BEFORE the
    # clip and the optimizer (the per-expert batch grows from one rank's routed
    # tokens to the box's), gate every row on a box-wide active mask and on the
    # ranks agreeing on the row's reset epoch, so the ranks' heads stay
    # identical. Requires adapter_genesis_scope="box" (identical genesis).
    adapter_box_sync: bool = False
    # Genesis seeding scope: "composer" = every logical composer (rank) seeds its
    # own heads (legacy); "box" = the box's composers share one genesis (the
    # owner synthesizes anchors with the same mapping).
    adapter_genesis_scope: str = "composer"
    adapter_node_span: int = 1
    # WP11: under box sync every rank of a box holds bit-identical adapters for
    # the rows in agreement, so only the box's leader (the owner when it lives
    # on the box, else the box's first composer) captures/publishes evidence for
    # them, stamped with the box's composer ids and token weight; the other ranks
    # publish only their disagreeing rows. Effective only with adapter_box_sync
    # + adapter_genesis_scope="box" + adapter_node_span > 1.
    adapter_box_leader_evidence: bool = False  # WP11, DEFERRED from the 2026-09 launch (Review r6 P1/P2 open)
    # P4: a row whose owner is NOT on the box gets its evidence leader from a
    # stable hash of (layer_ordinal, expert_id) over the box members instead of
    # always the first one (which did every foreign row's capture work). The
    # owner stays the leader of its own rows; box resync still broadcasts from
    # the first rank. Env: MESH_FEDERATED_RELORA_BOX_EVIDENCE_LEADER_HASHED.
    box_evidence_leader_hashed: bool = False
    # AdamW adapters: fp32 masters (the bf16 factor mirrors bf16(master), so a
    # 2e-5 step is never rounded away -- the bf16 in-place freeze class) and
    # mixed-precision moments ("int8_bf16": first moment int8 blockwise + fp32
    # scales, second moment bf16; "fp32": both fp32, the legacy layout).
    adapter_master_fp32: bool = False
    adapter_adamw_moment_dtype: str = "fp32"
    # ---- adapter optimality program (T8, NEXT.md 5A, 2026-09-19) ----------
    # adapter_reseed: "ga" = LoRA-GA gradient-aligned reseed at genesis and at
    #   every head restart (mesh/model/adapter_reseed.py: the learner samples
    #   the dense expert gradient over the first `adapter_reseed_sample_batches`
    #   micro-batches after the reset while the head is HELD, then installs
    #   A = GA_ROW_SCALE * V_r^T = V_r^T / sqrt(3), B = 0); "zero_b" = today's
    #   seeded init, bit-identical.
    #   Live override: runtime_controls entry `adapter_reseed`, read at every
    #   reset boundary (the optimizer refreshes the runtime's live mode each
    #   step, so async-lane restarts see it too).
    # adapter_reseed_slots: concurrent sampling rows per layer. The sample
    #   bank (slots x dense expert gradient per projection) is allocated ONCE
    #   per layer when the sealed mode is "ga" (lazily on a live switch) so
    #   the sampling kernels are graph-safe (launched unconditionally,
    #   zero-count groups do no work); a row waits for a free slot (held).
    #   Waves advance per K MICRO-BATCHES: the trainer calls the optimizer's
    #   microbatch_boundary() after every micro-batch's backward, a slot that
    #   sampled K micro-batches aligns its row and hands off at once, so a
    #   genesis of E experts per layer takes ceil(E/slots) x K micro-batches
    #   (128/4 x 4 = 128 micro-batches, < 2 optimizer steps at accum 80).
    # adapter_reseed_hold_max_steps: a sampling row whose sample never lands
    #   (or is never agreed across a box-synchronous box) falls back to the
    #   seeded zero_b head after this many optimizer steps (counted).
    # adapter_grad_correction: "lorapro" = LoRA-Pro factor-gradient correction
    #   on every learner adapter step (mesh/model/lora_pro.py), moments on the
    #   adjusted gradients; "none" = today's raw gradients, bit-identical.
    #   Live override: runtime_controls entry `adapter_grad_correction`, read
    #   at each box's next step.
    # Dataclass defaults are the LEGACY behaviour; the sealed launch opts in
    # through the wrapper env (MESH_FEDERATED_RELORA_ADAPTER_RESEED=ga,
    # MESH_FEDERATED_RELORA_ADAPTER_GRAD_CORRECTION=lorapro).
    adapter_reseed: str = "zero_b"
    adapter_reseed_sample_batches: int = 4
    adapter_reseed_slots: int = 4
    adapter_reseed_hold_max_steps: int = 8
    adapter_grad_correction: str = "none"
    adapter_grad_correction_eps: float = 1e-8
    # Post-reseed transient guard (review r1 I2): a row whose corrected
    # gradient norm exceeds this multiple of its raw norm keeps the raw
    # gradient for that step (counted). The correction divides by B^T B,
    # which is ~lr^2 m I right after a reseed.
    adapter_grad_correction_max_ratio: float = 32.0

    def __post_init__(self) -> None:
        if self.adapter_lr_ratio <= 0.0 or not math.isfinite(self.adapter_lr_ratio):
            raise ValueError("adapter_lr_ratio must be finite and positive")
        if self.adapter_scaling not in ADAPTER_SCALING_MODES:
            raise ValueError("adapter_scaling must be classic or rslora")
        if self.adapter_reseed not in ADAPTER_RESEED_MODES:
            raise ValueError("adapter_reseed must be ga or zero_b")
        if self.adapter_reseed_sample_batches < 1:
            raise ValueError("adapter_reseed_sample_batches must be >= 1")
        if self.adapter_reseed_slots < 1:
            raise ValueError("adapter_reseed_slots must be >= 1")
        if self.adapter_reseed_hold_max_steps < 1:
            raise ValueError("adapter_reseed_hold_max_steps must be >= 1")
        if self.adapter_grad_correction not in ADAPTER_GRAD_CORRECTION_MODES:
            raise ValueError("adapter_grad_correction must be lorapro or none")
        if (
            not math.isfinite(self.adapter_grad_correction_eps)
            or self.adapter_grad_correction_eps <= 0.0
        ):
            raise ValueError("adapter_grad_correction_eps must be finite and positive")
        if (
            not math.isfinite(self.adapter_grad_correction_max_ratio)
            or self.adapter_grad_correction_max_ratio < 1.0
        ):
            raise ValueError("adapter_grad_correction_max_ratio must be finite and >= 1")
        if self.adapter_genesis_scope not in {"composer", "box"}:
            raise ValueError("adapter_genesis_scope must be composer or box")
        if self.adapter_node_span < 1:
            raise ValueError("adapter_node_span must be >= 1")
        if self.adapter_box_sync and self.adapter_genesis_scope != "box":
            raise ValueError(
                "adapter_box_sync averages gradients across a box's ranks; the ranks "
                "must share genesis (adapter_genesis_scope='box')"
            )
        if self.adapter_adamw_moment_dtype not in {"fp32", "int8_bf16"}:
            raise ValueError("adapter_adamw_moment_dtype must be fp32 or int8_bf16")
        if self.rank <= 0:
            raise ValueError("federated ReLoRA rank must be positive")
        if self.alpha <= 0.0:
            raise ValueError("federated ReLoRA alpha must be positive")
        if self.activation_recompute not in {"full", "up", "none"}:
            raise ValueError(
                "federated ReLoRA activation recompute must be full, up, or none"
            )
        if self.learning_rate_multiplier <= 0.0:
            raise ValueError("adapter learning-rate multiplier must be positive")
        if not 0.0 <= self.adapter_weight_decay:
            raise ValueError("adapter weight decay must be non-negative")
        if self.adapter_optimizer not in {"adamw", "lora_muon"}:
            raise ValueError("adapter optimizer must be adamw or lora_muon")
        if self.adapter_initialization not in {"zero_b", "anchored_balanced"}:
            raise ValueError(
                "adapter initialization must be zero_b or anchored_balanced"
            )
        if not 0.0 <= self.adapter_muon_momentum < 1.0:
            raise ValueError("adapter Muon momentum must be in [0, 1)")
        if self.adapter_muon_momentum_dtype not in {"fp32", "bf16", "int8"}:
            raise ValueError(
                "adapter Muon momentum dtype must be fp32, bf16, or int8"
            )
        if self.adapter_muon_state_block_size < 1:
            raise ValueError("adapter Muon state block size must be positive")
        if self.adapter_muon_lr_scale <= 0.0:
            raise ValueError("adapter Muon LR scale must be positive")
        if self.adapter_muon_orthogonalizer not in {
            "owner_match",
            "polar_express",
        }:
            raise ValueError(
                "adapter Muon orthogonalizer must be owner_match or polar_express"
            )
        maximum_sign_steps = (
            5 if self.adapter_muon_orthogonalizer == "owner_match" else 8
        )
        if not 1 <= self.adapter_muon_sign_steps <= maximum_sign_steps:
            raise ValueError(
                "adapter Muon sign steps exceed the selected orthogonalizer"
            )
        if not 1 <= self.adapter_muon_inverse_root_steps <= 7:
            raise ValueError("adapter Muon inverse-root steps must be in [1, 7]")
        if self.adapter_muon_inverse_root_eps <= 0.0:
            raise ValueError("adapter Muon inverse-root epsilon must be positive")
        if not 0.0 <= self.base_weight_decay:
            raise ValueError("base weight decay must be non-negative")
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ValueError("Adam betas must be in [0, 1)")
        if self.eps <= 0.0:
            raise ValueError("Adam epsilon must be positive")
        if self.max_grad_norm < 0.0:
            raise ValueError("adapter max grad norm must be non-negative")
        if self.rewarm_tokens < 0 or self.rewarm_min_steps < 0:
            raise ValueError("adapter rewarm token horizon and floor must be non-negative")
        if self.rewarm_tokens and (self.tokens_per_step_ref <= 0 or self.cadence_accum_ref <= 0):
            raise ValueError("token rewarm requires a sealed token/accumulation reference")
        if self.rewarm_steps < 0:
            raise ValueError("adapter rewarm steps must be non-negative")
        if self.fold_start_step <= 0 or self.fold_every <= 0:
            raise ValueError("fold start/cadence must be positive")
        if self.late_fold_every < 0 or self.late_fold_start_step < 0:
            raise ValueError("late fold schedule values must be non-negative")
        if self.fold_min_global_assignments < 0:
            raise ValueError("minimum fold assignments must be non-negative")
        if self.fold_max_staleness_steps < 0:
            raise ValueError("maximum fold staleness must be non-negative")
        if self.fold_probe_every <= 0:
            raise ValueError("fold probe cadence must be positive")
        if not 0.0 <= self.sparse_flip_threshold <= 1.0:
            raise ValueError("sparse flip threshold must be in [0, 1]")
        # (2026-08-23, revised same day): the blanket restart x
        # anchored_balanced guard is gone -- wire-free genesis removed the
        # replay path for DELTA wire semantics (post-restart rows are
        # genesis deltas whose anchors the owner synthesizes exactly, gauge
        # included, and stages into the aggregation subtraction). The ONE
        # remaining unsafe combination is the legacy ABSOLUTE wire, which
        # ignores genesis references entirely: a post-restart zero-learning
        # absolute fold applies M(H_genesis) unsubtracted (Review balanced
        # round 2 reproduced 0.357 master movement). Refuse exactly that.
        if (
            self.restart_every_folds > 0
            and self.adapter_initialization == "anchored_balanced"
            and self.factor_wire_semantics == "absolute"
        ):
            raise ValueError(
                "periodic restarts with anchored_balanced require the delta "
                "factor wire (genesis synthesis); the legacy absolute wire "
                "folds the reseeded init product as learning"
            )
        if self.restart_every_folds < 0:
            raise ValueError("restart cadence must be non-negative")
        if self.restart_phase_spread not in {"hash", "off"}:
            raise ValueError("restart_phase_spread must be 'hash' or 'off'")
        if self.fold_phase_mode not in {"stride", "hash", "off"}:
            raise ValueError("fold_phase_mode must be 'stride', 'hash' or 'off'")
        if self.cadence_accum_ref < 0:
            raise ValueError("cadence_accum_ref must be non-negative (0 = fixed step cadences)")
        if min(self.fold_min_steps, self.restart_every_tokens, self.reanchor_tokens) < 0:
            raise ValueError("fold floor and token horizons must be non-negative")
        if self.fold_every_tokens < 0:
            raise ValueError("fold_every_tokens must be non-negative (0 = step-keyed cadence)")
        if self.fold_expert_trigger_tokens < 0:
            raise ValueError("fold_expert_trigger_tokens must be non-negative (0 = off)")
        if self.tokens_per_step_ref < 0:
            raise ValueError("tokens_per_step_ref must be non-negative (0 = unknown)")
        if self.fold_every_tokens and (self.tokens_per_step_ref <= 0 or self.cadence_accum_ref <= 0):
            raise ValueError("fleet-token folds require a sealed tokens_per_step_ref and cadence_accum_ref")
        if self.merge_weighting not in {"uniform", "assignment", "sqrt_assignment"}:
            raise ValueError(
                "merge weighting must be uniform, assignment, or sqrt_assignment"
            )
        if self.outer_learning_rate <= 0.0:
            raise ValueError("outer learning rate must be positive")
        if not 0.0 <= self.outer_momentum < 1.0:
            raise ValueError("outer momentum must be in [0, 1)")
        if self.scale_policy not in {"dynamic", "frozen", "macro_ema"}:
            raise ValueError("scale policy must be dynamic, frozen, or macro_ema")
        if self.scale_update_every <= 0:
            raise ValueError("scale update cadence must be positive")
        if not 0.0 <= self.scale_ema < 1.0:
            raise ValueError("scale EMA must be in [0, 1)")
        if self.merge_rule not in {"fleet_average", "owner_full_control_variate"}:
            raise ValueError(
                "merge rule must be fleet_average or owner_full_control_variate"
            )
        if not 0.0 <= self.fleet_correction_scale <= FLEET_CORRECTION_SCALE_MAX:
            raise ValueError(
                f"fleet correction scale must be in [0, {FLEET_CORRECTION_SCALE_MAX}]"
            )
        if self.owner_subtraction_coefficient is not None and not (
            0.0 <= self.owner_subtraction_coefficient <= 2.0
        ):
            raise ValueError("owner subtraction coefficient must be in [0, 2]")
        if self.fleet_update_optimizer not in {"linear", "muon"}:
            raise ValueError("fleet update optimizer must be linear or muon")
        if self.fleet_update_optimizer == "muon":
            if self.outer_momentum != 0.0:
                raise ValueError(
                    "fleet_update_optimizer=muon carries its own momentum; "
                    "outer_momentum must be 0"
                )
        if not 0.0 < self.fleet_muon_balance <= FLEET_MUON_BALANCE_MAX:
            raise ValueError(
                f"fleet muon balance must be in (0, {FLEET_MUON_BALANCE_MAX}]"
            )
        if not 0.0 < self.fleet_muon_rms <= 1e-2:
            raise ValueError("fleet muon rms must be in (0, 1e-2]")
        if not 0.0 <= self.fleet_muon_beta < 1.0:
            raise ValueError("fleet muon beta must be in [0, 1)")
        if not isinstance(self.fleet_muon_warmup_folds, int) or self.fleet_muon_warmup_folds < -1:
            raise ValueError("fleet muon warmup folds must be an integer >= -1")
        if self.owner_learning_rate_multiplier <= 0.0:
            raise ValueError("owner learning-rate multiplier must be positive")
        if self.owner_max_grad_norm < 0.0:
            raise ValueError("owner max grad norm must be non-negative")
        if not isinstance(self.owner_step_every, int) or isinstance(self.owner_step_every, bool) or self.owner_step_every < 1:
            raise ValueError("owner_step_every must be an integer >= 1")
        if not isinstance(self.owner_full_step, bool):
            raise ValueError("owner_full_step must be a bool")
        if not self.owner_full_step:
            if self.merge_rule != "owner_full_control_variate":
                raise ValueError(
                    "owner_full_step=False applies only to merge_rule="
                    "owner_full_control_variate"
                )
            if self.owner_subtraction_coefficient != 0.0:
                # Without an owner full-rank step there is nothing for the
                # owner-adapter subtraction to control: c > 0 (or the legacy
                # c = s) would cancel the owner's own data out of the fold.
                raise ValueError(
                    "owner_full_step=False requires owner_subtraction_coefficient=0 "
                    "(MESH_FEDERATED_RELORA_OWNER_SUBTRACTION_COEF=0)"
                )
        if self.owner_accum_dtype not in OWNER_ACCUM_DTYPES:
            raise ValueError("owner_accum_dtype must be bf16 or fp32")
        if self.owner_optimizer not in {"adamw", "scaled_muon", "normuon"}:
            raise ValueError("owner optimizer must be adamw, scaled_muon, or normuon")
        if not 0.0 <= self.owner_muon_momentum < 1.0:
            raise ValueError("owner Muon momentum must be in [0, 1)")
        if not 0.0 <= self.owner_muon_beta2 < 1.0:
            raise ValueError("owner NorMuon beta2 must be in [0, 1)")
        if self.owner_muon_eps <= 0.0:
            raise ValueError("owner NorMuon epsilon must be positive")
        if self.owner_muon_ns_steps < 1:
            raise ValueError("owner Muon Newton--Schulz steps must be positive")
        if self.owner_muon_momentum_dtype not in {"fp32", "int8"}:
            raise ValueError("owner Muon momentum dtype must be fp32 or int8")
        if self.owner_muon_state_block_size < 1:
            raise ValueError("owner Muon state block size must be positive")
        env_fwf = os.environ.get("MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT", "").strip().lower()
        if env_fwf and self.factor_wire_format == "bf16":
            object.__setattr__(self, "factor_wire_format", env_fwf)
        env_fws = os.environ.get("MESH_FEDERATED_RELORA_FACTOR_WIRE_SEMANTICS", "").strip().lower()
        if env_fws and self.factor_wire_semantics == "absolute":
            object.__setattr__(self, "factor_wire_semantics", env_fws)
        if self.factor_wire_format not in {"bf16", "hq4", "i8"}:
            raise ValueError("factor wire format must be bf16, hq4, or i8")
        if self.factor_wire_semantics not in {"absolute", "delta"}:
            raise ValueError("factor wire semantics must be absolute or delta")
        if self.factor_wire_semantics == "delta" and not self.persistent_heads:
            raise ValueError("delta factor wire requires persistent heads")
        if (
            self.factor_wire_format in {"hq4", "i8"}
            and self.factor_wire_error_feedback
            and self.factor_wire_semantics == "absolute"
        ):
            raise ValueError(
                "quantized factor error feedback is incompatible with absolute "
                "persistent-head snapshots; set factor_wire_semantics=delta"
            )
        if (
            self.factor_wire_format == "i8"
            and self.factor_wire_semantics == "absolute"
        ):
            raise ValueError(
                "i8 factor wire requires delta semantics: quantization error "
                "on an absolute snapshot is amplified by owner anchor "
                "subtraction into the (much smaller) per-window delta"
            )
        if self.factor_wire_block_size < 2 or (
            self.factor_wire_block_size & (self.factor_wire_block_size - 1)
        ):
            raise ValueError("factor wire block size must be a power of two >= 2")
        if self.factor_wire_rotation_seed < 0:
            raise ValueError("factor wire rotation seed must be non-negative")
        if self.code_wire_format not in {"legacy", "tensor_adaptive"}:
            raise ValueError(
                "code wire format must be legacy or tensor_adaptive"
            )
        if self.canonical_carry_rank < 0:
            raise ValueError("canonical carry rank must be non-negative")
        if self.canonical_carry_oversample < 0:
            raise ValueError("canonical carry oversampling must be non-negative")
        if self.canonical_carry_power_iters < 0:
            raise ValueError("canonical carry power iterations must be non-negative")
        if self.macro_flip_audit_samples < 0:
            raise ValueError("macro flip audit sample count must be non-negative")
        if (
            any(int(lag) <= 0 for lag in self.macro_flip_audit_lags)
            or tuple(sorted(set(self.macro_flip_audit_lags)))
            != self.macro_flip_audit_lags
        ):
            raise ValueError(
                "macro flip audit lags must be unique positive values in order"
            )
        if self.macro_flip_audit_seed < 0:
            raise ValueError("macro flip audit seed must be non-negative")

    @property
    def scale(self) -> float:
        """The adapter product scale: alpha / rank (classic) or alpha / sqrt(rank) (rslora)."""
        return adapter_product_scale(self.alpha, self.rank, self.adapter_scaling)


_OWNER_MUON_PRECISIONS = ("bf16", "tf32", "fp32")


def _step_sync_hoist_active() -> bool:
    """r37 A5 kill switch: ``0`` restores the per-layer optimizer-step host reads."""

    return os.environ.get("MESH_FEDERATED_RELORA_STEP_SYNC_HOIST", "1") != "0"


_NO_LIVE_ROWS_ALARM = {"at": 0.0, "count": 0}


def relora_graph_gradient_verdict(
    metrics: dict, *, now: float | None = None, alarm_every_s: float = 60.0
) -> str | None:
    """The trainer's captured-graph gradient tripwire (n18 RCA, start035).

    Returns an error message to RAISE, or None. `present != expected` is
    graph loss. A zero norm is graph loss ONLY when rows that were routed
    this step and are not frozen exist (`relora_adapter_live_rows > 0`) and
    their rank-local, pre-mask gradient is exactly zero. With no live rows
    (every row frozen or unrouted) a zero norm is legitimate: the box keeps
    training its trunk and a rate-limited RELORA_LEARNER_NO_LIVE_EXPERT_ROWS
    alarm reports useless expert compute instead of a crash. Rows from an
    optimizer that predates the live-row fields fall back to `norm > 0`.
    """
    expected = int(metrics.get("relora_adapter_parameter_tensors", 0))
    present = int(metrics.get("relora_adapter_gradient_tensors", 0))
    grad_norm = float(metrics.get("relora_adapter_grad_norm", 0.0))
    if present != expected:
        return (
            "microbatch CUDA graph lost federated ReLoRA "
            f"gradients: present={present}/{expected}, norm={grad_norm:.6g}"
        )
    if "relora_adapter_live_rows" not in metrics:
        if grad_norm <= 0.0:
            return (
                "microbatch CUDA graph lost federated ReLoRA "
                f"gradients: present={present}/{expected}, norm={grad_norm:.6g}"
            )
        return None
    live_rows = int(metrics.get("relora_adapter_live_rows", 0))
    live_norm = float(metrics.get("relora_adapter_live_grad_norm", 0.0))
    if live_rows > 0:
        if live_norm <= 0.0:
            return (
                "microbatch CUDA graph lost federated ReLoRA gradients: "
                f"present={present}/{expected}, live_rows={live_rows}, "
                f"live_norm={live_norm:.6g} (routed, unfrozen rows accumulated "
                "nothing)"
            )
        return None
    now = time.time() if now is None else float(now)
    _NO_LIVE_ROWS_ALARM["count"] += 1
    if now - float(_NO_LIVE_ROWS_ALARM["at"]) >= float(alarm_every_s):
        _NO_LIVE_ROWS_ALARM["at"] = now
        print(
            "RELORA_LEARNER_NO_LIVE_EXPERT_ROWS "
            f"frozen={int(metrics.get('relora_adapter_frozen_rows', 0))} "
            f"norm={grad_norm:.6g} occurrences={int(_NO_LIVE_ROWS_ALARM['count'])} "
            "action=none (trunk keeps training; expert compute is idle)",
            flush=True,
        )
    return None


def _stacked_host_values(tensors: list[torch.Tensor]) -> list:
    """Read several 0-dim tensors with ONE device->host synchronization.

    r37 A5. `bool(t)` / `int(t)` per tensor is one sync each, and on the optimizer step
    those were PER LAYER -- the thread stalled on the device once per layer to learn one
    integer. Stacking the reductions and reading the stack once is the same arithmetic
    with one stall. Tensors are grouped by device, so a mixed-residency lane costs one
    sync per device and `torch.stack` never sees a cross-device list.
    """

    if not tensors:
        return []
    values: list = [None] * len(tensors)
    groups: dict[tuple, list[int]] = {}
    for index, tensor in enumerate(tensors):
        device = tensor.device
        groups.setdefault((device.type, device.index), []).append(index)
    for indices in groups.values():
        if len(indices) == 1:
            values[indices[0]] = tensors[indices[0]].item()
            continue
        stacked = torch.stack([tensors[index] for index in indices]).tolist()
        for index, value in zip(indices, stacked, strict=True):
            values[index] = value
    return values


def _stage_seam_moment_drop_active() -> bool:
    """STATELESS_FLEET.md §12 stage seam (Review final review B21/item 2).

    MESH_STAGE_SEAM=1 (exported by scripts/stage_transition.py
    --stage-seam) declares a stage-boundary resume: EVERY optimizer-like
    state is dropped fleet-wide — the trainer's main optimizer AND the
    federated coordinator's nested expert moments (which restore BEFORE
    the trainer's seam guard, so the drop must be gated here). Lane and
    protocol state (banks, versions, checksums, anchors, outer momentum,
    consumption ledgers, last_restart_version) restores unchanged.
    """
    return os.environ.get("MESH_STAGE_SEAM", "0").strip() == "1"


def _owner_muon_precision() -> str:
    """Precision of the authoritative owner Muon / Newton-Schulz compute.

    ``bf16`` (default) is the shipped behaviour. ``tf32`` keeps the iterate and
    its accumulation in FP32 and relaxes only the matmuls; it is both more
    accurate and *faster* than BF16 at the 5B owner geometry. ``fp32`` is the
    reference-accuracy setting and costs about 2x BF16.

    ``MESH_OWNER_MUON_FP32=1`` is honoured as a legacy alias for ``fp32``.
    """

    precision = os.environ.get("MESH_OWNER_MUON_PRECISION")
    if precision is None:
        return "fp32" if os.environ.get("MESH_OWNER_MUON_FP32", "0") == "1" else "bf16"
    precision = precision.strip().lower()
    if precision not in _OWNER_MUON_PRECISIONS:
        raise ValueError(
            "MESH_OWNER_MUON_PRECISION must be one of "
            f"{list(_OWNER_MUON_PRECISIONS)}, got {precision!r}"
        )
    return precision


_OWNER_MUON_STATE_DEVICES = ("gpu", "cpu", "master")


def _owner_muon_state_device(compute_device: torch.device) -> torch.device:
    """Residency of the authoritative owner Muon optimizer state.

    The AdamW owner path allocates its moments with ``torch.zeros_like(master)``
    and the masters follow ``MESH_OFFLOAD_OWNER_MASTER_DEVICE`` (default
    ``cpu``), so selecting AdamW leaves the owner optimizer state in host RAM.
    The Muon path instead allocated on ``gradient_bank.device`` -- always CUDA
    -- so merely *choosing* ``owner_optimizer=scaled_muon`` silently migrated
    the whole owner optimizer state into VRAM. At the 107B C=8 geometry that is
    12 GiB of INT8 momentum (48 GiB if ``owner_muon_momentum_dtype=fp32``) per
    GPU that the AdamW path never charged.

    ``gpu`` (default) preserves the shipped behaviour byte for byte.
    ``master`` mirrors ``MESH_OFFLOAD_OWNER_MASTER_DEVICE`` so the two owner
    optimizers charge HBM identically. ``cpu`` forces host residency.

    Only the *residency* changes: shapes, dtypes, slot indices and the on-disk
    checkpoint format are untouched, because ``state_dict`` already stores
    ``.cpu()`` copies and the loader already retargets with
    ``value.to(device=target.device)``.
    """

    policy = os.environ.get(
        "MESH_FEDERATED_RELORA_OWNER_MUON_STATE_DEVICE",
        "gpu",
    ).strip().lower()
    if policy not in _OWNER_MUON_STATE_DEVICES:
        raise ValueError(
            "MESH_FEDERATED_RELORA_OWNER_MUON_STATE_DEVICE must be one of "
            f"{list(_OWNER_MUON_STATE_DEVICES)}, got {policy!r}"
        )
    if policy == "gpu":
        return compute_device
    if policy == "cpu":
        return torch.device("cpu")
    master_policy = os.environ.get(
        "MESH_OFFLOAD_OWNER_MASTER_DEVICE",
        "cpu",
    ).strip().lower()
    if master_policy not in {"cpu", "gpu"}:
        raise ValueError("MESH_OFFLOAD_OWNER_MASTER_DEVICE must be cpu or gpu")
    return compute_device if master_policy == "gpu" else torch.device("cpu")


def _code_flip_chunk_elements() -> int:
    """Elements compared per pass when diffing authoritative ternary codes.

    ``0`` (default) keeps the shipped single-shot comparison. A positive value
    caps the transient bool mask -- and therefore the fold-time memory spike --
    at that many elements per pass without changing the result.
    """

    raw = os.environ.get(
        "MESH_FEDERATED_RELORA_CODE_FLIP_CHUNK", "0"
    ).strip()
    if not raw:
        return 0
    try:
        chunk = int(raw)
    except ValueError as error:
        raise ValueError(
            "MESH_FEDERATED_RELORA_CODE_FLIP_CHUNK must be an integer number "
            f"of elements, got {raw!r}"
        ) from error
    if chunk < 0:
        raise ValueError(
            "MESH_FEDERATED_RELORA_CODE_FLIP_CHUNK must be non-negative"
        )
    return chunk


# Sparse code patches carry flip positions as INT32 on the wire.
_CODE_FLIP_POSITION_LIMIT = 0x7FFFFFFF


def _ternary_24_enabled() -> bool:
    """2:4-constrained ternarization (sparse-NVFP4 readiness A/B).

    When on, every produced code vector keeps at most 2 nonzeros per
    aligned group of 4 (the smallest-|master| surplus codes are zeroed).
    Masters stay continuous, and the fold re-ternarizes from masters every
    cadence, so this is an STE-style trainable constraint, not a one-shot
    projection: training routes weight mass into the surviving slots.
    Measured baseline (gsplit@12288 masters): unconstrained absmean gives
    31.7% zeros with 62% of groups violating; the A/B prices the constraint.
    """
    return os.environ.get("MESH_TERNARY_24", "0").strip() == "1"


def _ternary_24_pattern() -> str:
    """Quality A/B selector; ignored when the sparsity experiment is off."""
    if not _ternary_24_enabled():
        return "pair8"
    pattern = os.environ.get("MESH_TERNARY_24_PATTERN", "").strip() or "pair8"
    if pattern not in {"pair8", "elem4", "elem4t", "none"}:
        raise ValueError(f"invalid MESH_TERNARY_24_PATTERN: {pattern!r}")
    if pattern != "pair8" and os.environ.get("MESH_TERNARY_24_WIRE", "0").strip() == "1":
        raise ValueError("MESH_TERNARY_24_WIRE=1 requires MESH_TERNARY_24_PATTERN=pair8")
    return pattern


_ELEM4T_MASKS: torch.Tensor | None = None


def _elem4t_maximal_masks() -> torch.Tensor:
    """All MAXIMAL 4x4 0/1 masks with <= 2 ones per row and per column (186 of
    them, row-major bit i = element (i // 4, i % 4), ascending integer order).
    Selection values are clamped >= 0, so the optimum over every legal mask
    (7343) is always attained on a maximal one; the 90 2-regular masks are NOT
    enough (e.g. rows {0,1},{0,2},{1,2} saturate three columns)."""
    global _ELEM4T_MASKS
    if _ELEM4T_MASKS is None:
        def legal(m):
            bits = [(m >> i) & 1 for i in range(16)]
            return (all(sum(bits[r * 4:r * 4 + 4]) <= 2 for r in range(4))
                    and all(sum(bits[c::4]) <= 2 for c in range(4)))
        legal_set = {m for m in range(1 << 16) if legal(m)}
        maximal = [m for m in sorted(legal_set)
                   if all((m | (1 << i)) == m or (m | (1 << i)) not in legal_set for i in range(16))]
        _ELEM4T_MASKS = torch.tensor([[(m >> i) & 1 for i in range(16)] for m in maximal], dtype=torch.float64)
    return _ELEM4T_MASKS


@torch.no_grad()
def _project_ternary_pattern(code, master, *, alpha, previous_codes, hysteresis, pattern):
    """Element projection, with a single per-element incumbent bonus.

    For elem4t the first maximum over the 186 maximal legal masks
    (`_elem4t_maximal_masks`) wins: the exact optimum over all masks with
    <= 2 nonzeros per row and column of each 4x4 block. Scores and the
    block/mask matmul use float64 on the input device, including CUDA, to
    avoid float32 selection drift. alpha=None is mask-only, without
    incumbency.
    """
    if pattern not in {"elem4", "elem4t", "none"}:
        raise ValueError(f"invalid MESH_TERNARY_24_PATTERN: {pattern!r}")
    if not math.isfinite(hysteresis) or hysteresis < 0:
        raise ValueError("ternary projection hysteresis must be finite and non-negative")
    _check_ternary_hysteresis(hysteresis)
    if pattern == "elem4" and (master.ndim == 0 or master.shape[-1] % 4):
        raise ValueError("elem4 requires the last dimension divisible by 4")
    if pattern == "elem4t" and (master.ndim < 2 or any(d % 4 for d in master.shape[-2:])):
        raise ValueError("elem4t requires both last dimensions divisible by 4")
    magnitude = master.double().abs()
    incumbent = torch.zeros_like(code, dtype=torch.bool)
    candidate = code != 0
    if alpha is None:
        score = magnitude
        values = code
    else:
        a = torch.as_tensor(alpha, device=master.device, dtype=torch.float64)
        if not bool(torch.isfinite(a).all()) or bool((a <= 0).any()):
            raise ValueError("ternary projection alpha must be finite and positive")
        if a.numel() > 1:
            a = (a.reshape(*([1] * (master.ndim - 2)), -1, 1)
                 if master.ndim > 1 and a.numel() == master.shape[-2]
                 else a.reshape(*master.shape[:-1], 1))
        if hysteresis > 0 and previous_codes is not None:
            if previous_codes.shape != code.shape:
                raise ValueError("previous ternary codes must match the code shape")
            incumbent = previous_codes.to(code.device) != 0
            candidate = torch.where(incumbent, magnitude >= a * ((1 - hysteresis) / 2), candidate)
        score = 2 * a * magnitude - a.square() + hysteresis * a.square() * incumbent
        values = master.sign().to(torch.int8)
    if pattern == "none":
        keep = candidate
    elif pattern == "elem4":
        # Stable sorts: score, then incumbency, then lower element index.
        priority = incumbent.reshape(-1, 4).to(torch.int8).argsort(dim=-1, descending=True, stable=True)
        scores = score.masked_fill(~candidate, -torch.inf).reshape(-1, 4)
        ranked = scores.gather(-1, priority).argsort(dim=-1, descending=True, stable=True)
        order = priority.gather(-1, ranked)
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep.scatter_(-1, order[:, :2], True)
        keep = keep.reshape_as(code) & candidate
    else:
        masks = _elem4t_maximal_masks().to(master.device)
        out, width = master.shape[-2:]
        def blocks(x):
            return x.reshape(-1, out // 4, 4, width // 4, 4).permute(0, 1, 3, 2, 4).reshape(-1, 16)
        v = blocks(torch.where(candidate, score.clamp_min(0), 0))
        selected = masks[(v @ masks.T).argmax(-1)]
        keep = selected.reshape(-1, out // 4, width // 4, 4, 4).permute(0, 1, 3, 2, 4).reshape_as(code).bool() & candidate
    return torch.where(keep, values, torch.zeros_like(values))


# NEXT.md §6.4: the incumbent bonus h is applied at BOTH discrete levels (pair
# support and the element threshold band); above 0.5 the element band
# [alpha(1-h)/2, alpha(1+h)/2] is wider than alpha_row and the support freezes.
TERNARY_HYSTERESIS_MAX = 0.5


def _check_ternary_hysteresis(margin: float) -> float:
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("ternary hysteresis must be finite and non-negative")
    if margin > TERNARY_HYSTERESIS_MAX:
        raise ValueError(
            f"ternary hysteresis {margin} exceeds {TERNARY_HYSTERESIS_MAX}: a band "
            "wider than alpha_row would freeze the support (NEXT.md §6.4)"
        )
    return margin


def _ternary_24_hysteresis(controls=None) -> float:
    """Owner-only fold-time control; clearing restores the generation seal."""
    margin = _check_ternary_hysteresis(float(os.environ.get("MESH_TERNARY_24_HYSTERESIS", "0")))
    if controls is not None:
        # Step-less polling checks EVERY fold, independently of trainer polling.
        controls.poll()
        entry = controls.active().get("ternary_hysteresis")
        if entry is not None:
            margin = _check_ternary_hysteresis(float(entry.margin))
    return margin


@torch.no_grad()
def _ternary_24_keep_mask(
    code: torch.Tensor, master: torch.Tensor, *, alpha: float | None = None,
    previous_codes: torch.Tensor | None = None, hysteresis: float = 0.0,
) -> torch.Tensor:
    """The pair SUPPORT of `_enforce_ternary_24` as a ``[groups, 4]`` bool
    mask (which of the 4 pairs of every 8-element group are kept), computed
    exactly as the projection does; exposed so the element band can tell a
    kept pair with zeros inside from a dropped pair."""
    if not math.isfinite(hysteresis) or hysteresis < 0:
        raise ValueError("ternary projection hysteresis must be finite and non-negative")
    _check_ternary_hysteresis(hysteresis)
    if hysteresis > 0 and alpha is None:
        raise ValueError("ternary projection hysteresis requires alpha")
    flat = code.reshape(-1, 4, 2)
    magnitude = master.reshape(-1, 4, 2).abs()
    if alpha is None:
        mag = (magnitude * (flat != 0)).sum(dim=-1)
    else:
        if not bool(torch.isfinite(torch.as_tensor(alpha)).all()) or bool((torch.as_tensor(alpha) <= 0).any()):
            raise ValueError("ternary projection alpha must be finite and positive")
        if isinstance(alpha, torch.Tensor) and alpha.numel() > 1:
            alpha = alpha.to(master.device).reshape(-1, 1).expand_as(master).reshape(-1, 4, 2)
        mag = ((2.0 * alpha * magnitude - alpha * alpha).clamp_min(0)
               * (flat != 0)).sum(dim=-1)
    if hysteresis > 0 and previous_codes is not None:
        if previous_codes.shape != code.shape:
            raise ValueError("previous ternary codes must match the code shape")
        incumbent = previous_codes.to(code.device).reshape(-1, 4, 2).ne(0).any(-1)
        # Stable ordering puts incumbents first at the exact margin boundary.
        # Top-2 also bounds the support if a legacy prior has >2 active pairs.
        priority = incumbent.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
        bonus = hysteresis * alpha * alpha
        if isinstance(bonus, torch.Tensor) and bonus.ndim == 3:
            bonus = bonus[..., 0]
        score = mag + incumbent * bonus
        ranked = score.gather(-1, priority).argsort(dim=-1, descending=True, stable=True)
        order = priority.gather(-1, ranked)
    else:
        order = mag.argsort(dim=-1, descending=True)
    keep = torch.zeros_like(mag, dtype=torch.bool)
    keep.scatter_(-1, order[:, :2], True)
    return keep


@torch.no_grad()
def _apply_ternary_24_keep(code: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    flat = code.reshape(-1, 4, 2)
    return torch.where(keep.unsqueeze(-1), flat, torch.zeros_like(flat)).reshape(code.shape)


@torch.no_grad()
def _enforce_ternary_24(
    code: torch.Tensor, master: torch.Tensor, *, alpha: float | None = None,
    previous_codes: torch.Tensor | None = None, hysteresis: float = 0.0, pattern: str | None = None,
) -> torch.Tensor:
    """Dispatch the selected pattern; the legacy pair8 contract follows.

    Blackwell FP4 structured sparsity operates on aligned element PAIRS
    (probed on PRO 6000, cuSPARSELt 0.8.1, 2026-08-20): per aligned group
    of 8 elements (4 pairs) at most 2 pairs may be nonzero; values inside
    a kept pair are free, including zero. Element-wise 2-of-4 singles is
    NOT the fp4 hardware contract — straddling patterns silently lose the
    odd element at compression.

    With alpha supplied, codes must be nearest ternary quantization at
    that scale. Choose pairs by squared-error improvement over zero:
    sum(max(0, 2*alpha*abs(master) - alpha**2)). This lets gradient pressure
    move support while minimizing the fixed-scale reconstruction error.
    alpha=None preserves legacy callers that only request a legal mask.

    Positive hysteresis gives previously nonzero pairs a hysteresis*alpha**2
    score advantage. A challenger must strictly exceed that advantage to
    evict an incumbent; remaining slots use the same top-2 rule. This only
    remembers pair support, not signs or zeros within a pair. Zero hysteresis
    takes the exact legacy path, including its tie ordering.
    """
    pattern = _ternary_24_pattern() if pattern is None else pattern
    if pattern != "pair8":
        if os.environ.get("MESH_TERNARY_24_WIRE", "0").strip() == "1":
            raise ValueError("MESH_TERNARY_24_WIRE=1 requires MESH_TERNARY_24_PATTERN=pair8")
        return _project_ternary_pattern(code, master, alpha=alpha,
            previous_codes=previous_codes, hysteresis=hysteresis, pattern=pattern)
    keep = _ternary_24_keep_mask(
        code, master, alpha=alpha, previous_codes=previous_codes, hysteresis=hysteresis,
    )
    return _apply_ternary_24_keep(code, keep)


@torch.no_grad()
def _ternary_element_band(
    master: torch.Tensor, alpha, previous_codes: torch.Tensor, hysteresis: float,
    codes: torch.Tensor, keep: torch.Tensor,
) -> torch.Tensor:
    """NEXT.md §6.0(c): the element-level incumbent band, the second discrete
    level of the single `ternary_hysteresis` control h (the pair-support
    bonus in `_ternary_24_keep_mask` is the first).

    Order (design ruling 2026-09-19): RoundClip first, then pair support by
    reconstruction gain over those codes (plus the pair bonus), then this band
    ONLY inside pairs kept on BOTH the previous and the current fold. Inside
    such a pair every element keeps its previous zero/nonzero state unless the
    reconstruction gain of switching exceeds h*alpha_row^2: a previously-zero
    element becomes nonzero only when |m| > alpha_row*(1+h)/2 and a
    previously-nonzero element becomes zero only when |m| < alpha_row*(1-h)/2;
    the sign of a nonzero element always follows the master (no sign
    hysteresis beyond the dead zone). Elements of pairs NOT kept previously
    have no incumbency and stay at plain RoundClip (pair ENTRY is governed by
    the pair bonus alone); pairs not kept now stay zero. ``alpha`` is a scalar
    (two-scalar fallback) or the per-output-row vector; callers skip the band
    at h == 0 or without previous codes (legacy bytes bit-identical).
    """
    if isinstance(alpha, torch.Tensor) and alpha.numel() > 1:
        if alpha.numel() != master.shape[0]:
            raise ValueError("element band alpha must carry one scale per output row")
        alpha = alpha.to(master.device, torch.float32).reshape(-1, 1)
    else:
        alpha = float(alpha)
    if previous_codes.numel() != master.numel():
        raise ValueError("previous ternary codes must match the master shape")
    prior = previous_codes.to(master.device).reshape_as(master)
    prior_kept = prior.reshape(-1, 4, 2).ne(0).any(-1)                       # [groups, 4]
    both = (prior_kept & keep).unsqueeze(-1).expand(-1, 4, 2).reshape(master.shape)
    incumbent = prior != 0
    magnitude = master.abs()
    enter = magnitude > alpha * ((1.0 + hysteresis) / 2.0)
    stay = magnitude >= alpha * ((1.0 - hysteresis) / 2.0)
    nonzero = torch.where(incumbent, stay, enter)
    banded = torch.where(nonzero, torch.sign(master), torch.zeros_like(master)).to(torch.int8)
    return torch.where(both, banded, codes)


# NEXT.md §6.0 telemetry: the per-fold trit-flip decomposition and the pair
# support "returned" rate over the last PAIR_SUPPORT_WINDOW committed folds.
PAIR_SUPPORT_WINDOW = 4
_FOLD_FLIP_KEYS = (
    "fold_flip_pair_mask", "fold_flip_threshold", "fold_flip_sign", "fold_flip_total",
    "fold_pair_support_changed", "fold_pairs", "fold_trits",
)


@torch.no_grad()
def _ternary_flip_classes(prior: torch.Tensor, code: torch.Tensor) -> dict[str, int]:
    """Split the trits that changed between two code tensors of one projection
    into three classes: pair-mask changes (elements of pairs whose support
    changed), threshold flicker (zero <-> nonzero inside pairs kept on both
    sides) and sign flips (nonzero -> opposite nonzero). Tensor ops on the
    codes already in hand; no master copies."""
    prior = prior.to(code.device).reshape_as(code)
    changed = prior != code
    prior_kept = prior.reshape(-1, 2).ne(0).any(-1)
    kept = code.reshape(-1, 2).ne(0).any(-1)
    support_changed = prior_kept != kept
    pair_mask = changed.reshape(-1, 2) & support_changed[:, None]
    sign = (prior != 0) & (code != 0) & changed
    total = int(changed.sum())
    n_pair_mask = int(pair_mask.sum())
    n_sign = int(sign.sum())
    return {
        "fold_flip_pair_mask": n_pair_mask,
        "fold_flip_threshold": total - n_pair_mask - n_sign,
        "fold_flip_sign": n_sign,
        "fold_flip_total": total,
        "fold_pair_support_changed": int(support_changed.sum()),
        "fold_pairs": int(kept.numel()),
        "fold_trits": int(code.numel()),
    }


def fold_window_key(runtime) -> int:
    """The fold WINDOW an owner's expert tails belong to, shared by all of the
    owner's experts (T2 review r2 I1): the fleet clock's UNPHASED window index
    at capture time under the token cadence (an expert whose phased boundary
    sits at the end of window k and captures past the unphased boundary lands
    in k+1: the counts are kept, one expert's membership shifts by a window).
    Returns -1 under the step cadence (tests/soaks); callers then fall back
    to ``epochs + 1``, the RESTART epoch, so the async shares there are
    cumulative since the last ReLoRA restart, not per fold (r3 N3)."""
    config = runtime.config
    if int(getattr(config, "fold_every_tokens", 0) or 0) > 0:
        from mesh.runtime.fold_cadence import fleet_clock
        accum = int(getattr(runtime, "cadence_accum_now", 0) or 0) or int(
            getattr(config, "cadence_accum_ref", 0) or 0
        )
        try:
            return int(fleet_clock(runtime).window(config, accum)[0])
        except Exception:  # noqa: BLE001 - schedule unavailable: fall through
            pass
    return -1


def _fold_flip_shares(counts: dict) -> dict[str, float]:
    """Per-fold shares of the three flip classes plus the trit flip rate."""
    total = float(counts.get("fold_flip_total", 0))
    return {
        "fold_flip_pair_mask_share": float(counts.get("fold_flip_pair_mask", 0)) / max(1.0, total),
        "fold_flip_threshold_share": float(counts.get("fold_flip_threshold", 0)) / max(1.0, total),
        "fold_flip_sign_share": float(counts.get("fold_flip_sign", 0)) / max(1.0, total),
        "fold_trit_flip_rate": total / max(1.0, float(counts.get("fold_trits", 0))),
        "fold_pair_support_change_rate": float(counts.get("fold_pair_support_changed", 0))
        / max(1.0, float(counts.get("fold_pairs", 0))),
    }


_PAIR_BIT_WEIGHTS = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32)
_POPCOUNT8 = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int64)


@torch.no_grad()
def _pack_pair_support(codes: torch.Tensor) -> torch.Tensor:
    """One projection's pair-support mask (pair nonzero?) packed 8 pairs per
    byte ON THE CODES' DEVICE, then moved once (~55 KB per production
    projection per fold; T2 review r2 N5: one device->host copy)."""
    kept = codes.reshape(-1, 2).ne(0).any(-1).to(torch.int32)
    pad = (-kept.numel()) % 8
    if pad:
        kept = torch.cat([kept, torch.zeros(pad, dtype=torch.int32, device=kept.device)])
    weights = _PAIR_BIT_WEIGHTS.to(kept.device)
    return (kept.reshape(-1, 8) * weights).sum(-1).to(torch.uint8).cpu()


@torch.no_grad()
def _pair_support_transitions(history) -> tuple[int, int]:
    """(changed, returned) pair counts over a window of packed support masks,
    oldest first: changed = support differed at least once between
    consecutive folds; returned = it changed at least twice, i.e. left a
    support and later came back (for a binary state two transitions ARE a
    return). Popcount over the packed XORs."""
    if len(history) < 2:
        return 0, 0
    flips = [(a ^ b) for a, b in zip(history[:-1], history[1:])]
    at_least_one = flips[0].clone()
    at_least_two = torch.zeros_like(at_least_one)
    for f in flips[1:]:
        at_least_two |= at_least_one & f
        at_least_one |= f
    changed = int(_POPCOUNT8[at_least_one.long()].sum())
    returned = int(_POPCOUNT8[at_least_two.long()].sum())
    return changed, returned


def _lazy_fold_codes_enabled() -> bool:
    """Read each owner's prior ternary codes at its point of use.

    ``0`` (default) keeps the shipped eager materialisation of every owner's
    cohort before the collectives.
    """

    return (
        os.environ.get("MESH_FEDERATED_RELORA_LAZY_FOLD_CODES", "0").strip()
        == "1"
    )


# Delta rows anchored on a SYNTHESIZED genesis reference carry this sentinel
# in anchor_sequence (with the genesis epoch on the manifest). -1 remains
# "absolute"; >= 0 remains "anchored on the consumed snapshot sequence".
GENESIS_ANCHOR_SEQUENCE = -2


def _seed_for(
    base_seed: int,
    *,
    composer_id: int,
    layer_ordinal: int,
    expert_id: int,
    epoch: int,
    matrix: int,
) -> int:
    # SplitMix-style integer mixing keeps reset streams isolated without
    # perturbing the model/data RNG streams.
    value = int(base_seed) & 0x7FFFFFFFFFFFFFFF
    for component in (composer_id, layer_ordinal, expert_id, epoch, matrix):
        value ^= (int(component) + 0x9E3779B97F4A7C15 + (value << 6) + (value >> 2))
        value &= 0x7FFFFFFFFFFFFFFF
    return value


def _debug_assert_finite(stage: str, **tensors: torch.Tensor) -> None:
    if os.environ.get("MESH_FEDERATED_RELORA_FINITE_CHECK", "0") != "1":
        return
    for name, tensor in tensors.items():
        finite = torch.isfinite(tensor)
        if not bool(finite.all()):
            raise FloatingPointError(
                f"non-finite federated ReLoRA tensor at {stage}:{name}: "
                f"{int((~finite).sum().item())}/{tensor.numel()}"
            )


@torch.no_grad()
def factorize_canonical_carry(
    residual: torch.Tensor,
    *,
    rank: int,
    oversample: int = 4,
    power_iters: int = 1,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return ``A, B`` with ``B @ A`` approximating a quantization residual."""

    matrix = residual.detach().float()
    if matrix.ndim != 2:
        raise ValueError("canonical carry factorization requires a matrix")
    effective_rank = min(int(rank), *matrix.shape)
    if effective_rank <= 0:
        return (
            torch.empty(0, matrix.shape[1], device=matrix.device),
            torch.empty(matrix.shape[0], 0, device=matrix.device),
            0.0,
        )
    target_norm = matrix.norm()
    if float(target_norm) == 0.0:
        return (
            torch.zeros(
                effective_rank,
                matrix.shape[1],
                dtype=torch.bfloat16,
                device=matrix.device,
            ),
            torch.zeros(
                matrix.shape[0],
                effective_rank,
                dtype=torch.bfloat16,
                device=matrix.device,
            ),
            0.0,
        )
    sketch_rank = min(
        min(matrix.shape),
        effective_rank + max(0, int(oversample)),
    )
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    omega = torch.randn(
        matrix.shape[1],
        sketch_rank,
        generator=generator,
        dtype=torch.float32,
        device=matrix.device,
    )
    basis = matrix @ omega
    basis = torch.linalg.qr(basis, mode="reduced").Q
    for _ in range(int(power_iters)):
        basis = matrix @ (matrix.transpose(0, 1) @ basis)
        basis = torch.linalg.qr(basis, mode="reduced").Q
    small = basis.transpose(0, 1) @ matrix
    left_small, singular, right = torch.linalg.svd(
        small,
        full_matrices=False,
    )
    left = basis @ left_small[:, :effective_rank]
    root = singular[:effective_rank].clamp_min(0.0).sqrt()
    factor_b = left * root.unsqueeze(0)
    factor_a = root.unsqueeze(1) * right[:effective_rank]
    reconstructed = factor_b @ factor_a
    relative_error = float(
        (matrix - reconstructed).norm().div(target_norm.clamp_min(1e-30)).item()
    )
    return factor_a.to(torch.bfloat16), factor_b.to(torch.bfloat16), relative_error


FROZEN_FOLD_SENTINEL = 1 << 62   # next_fold_steps value of a frozen (orphaned) expert: never due


def stable_key_phase(layer_ordinal: int, expert_id: int, modulus: int, salt: str = "fold") -> int:
    """Deterministic phase in [0, modulus) for a wire key, identical on every
    replica (blake2b of the key text; independent of PYTHONHASHSEED, process,
    box or torch seed). modulus <= 1 -> 0."""
    if int(modulus) <= 1:
        return 0
    digest = hashlib.blake2b(
        f"{salt}:{int(layer_ordinal)}:{int(expert_id)}".encode("ascii"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") % int(modulus)


def fold_phase_for_key(config: "FederatedReLoRAConfig", layer_ordinal: int, expert_id: int) -> int:
    """First-fold phase of a key within one fold cadence (WP4 fold_phase_mode)."""
    cadence = max(1, int(config.fold_every))
    mode = getattr(config, "fold_phase_mode", "stride")
    if mode == "off":
        return 0
    if mode == "hash":
        return stable_key_phase(layer_ordinal, expert_id, cadence, salt="fold")
    return (int(expert_id) + int(layer_ordinal) * int(config.layer_phase_stride)) % cadence


def restart_phase_for_key(config: "FederatedReLoRAConfig", layer_ordinal: int, expert_id: int) -> int:
    """Restart phase offset in [0, restart_every_folds) for a key (WP4
    restart_phase_spread); 0 when spreading is off or restarts are disabled."""
    every = int(config.restart_every_folds)
    if every <= 1 or getattr(config, "restart_phase_spread", "hash") != "hash":
        return 0
    return stable_key_phase(layer_ordinal, expert_id, every, salt="restart")


def periodic_restart_due(fold_number: int, restart_phase: int, restart_every_folds: int) -> bool:
    """The ReLoRA periodic-restart rule with a per-key phase: restart on the
    folds whose (fold_number + phase) is a multiple of the restart period.
    phase 0 reproduces the legacy rule exactly."""
    every = int(restart_every_folds)
    if every <= 0:
        return False
    return (int(fold_number) + int(restart_phase)) % every == 0


def scaled_cadence_steps(base_steps: int, accum_ref: int, accum_now: int) -> int:
    """A step cadence tuned at ``accum_ref`` micro-batches per step, re-expressed
    at the live count ``accum_now`` so it covers the same number of TOKENS:
    round(base * accum_ref / accum_now), never below 1. accum_ref or
    accum_now <= 0 -> the base cadence (scaling off / count unknown)."""
    base = int(base_steps)
    if int(accum_ref) <= 0 or int(accum_now) <= 0 or base <= 0:
        return base
    return max(1, int(round(base * float(accum_ref) / float(accum_now))))


def _frozen_mask_cpu(runtime) -> torch.Tensor:
    """The frozen mask on the host, as ONE copy (never one read per expert)."""
    frozen = runtime.frozen_experts
    return frozen if frozen.device.type == "cpu" else frozen.to("cpu")


def _due_experts_fast(runtime, completed_step: int) -> list[int]:
    """Vectorised `due_experts` (R37 A2). Identical result and order."""
    if int(runtime.n_experts) <= 0:
        return []
    if runtime.config.fold_every_tokens:
        from mesh.runtime.fold_cadence import due_experts_tokens, fleet_clock

        return due_experts_tokens(
            runtime,
            fleet_clock(runtime),
            frozen_fn=lambda: _frozen_mask_cpu(runtime),
        )
    next_steps = runtime.next_fold_steps
    threshold = int(getattr(runtime.config, "fold_expert_trigger_tokens", 0) or 0)
    if threshold > 0:
        # Per-expert trigger (OFF by default): evidence tokens since the
        # key's last capture anchor reach the threshold, OR the step
        # cadence is due (the ceiling). One host read per call, only while
        # the mode is on.
        evidence = runtime.fold_evidence_tokens().to("cpu")
        due = (next_steps <= completed_step) | (evidence >= threshold)
    else:
        # O(1) gate. Freezing only RAISES next_fold_steps (to
        # FROZEN_FOLD_SENTINEL), so the minimum over ALL experts -- frozen
        # ones included -- is an exact lower bound on the first step at
        # which anything in this layer can be due. Below it there is
        # nothing to mask and nothing to copy back from the device.
        if completed_step < int(next_steps.min()):
            return []
        due = next_steps <= completed_step
    due = due & ~_frozen_mask_cpu(runtime)
    return torch.nonzero(due, as_tuple=False).flatten().tolist()


def _due_experts_legacy(runtime, completed_step: int) -> list[int]:
    """The pre-R37 scan, verbatim: kill switch and differential reference."""
    self = runtime
    if self.config.fold_every_tokens:
        from mesh.runtime.fold_cadence import fleet_clock
        clock = fleet_clock(self)
        return [e for e in range(self.n_experts)
                if not bool(self.frozen_experts[e])
                and clock.due(e, self.config, self.cadence_accum_now, layer_ordinal=self.layer_ordinal)]
    threshold = int(getattr(self.config, "fold_expert_trigger_tokens", 0) or 0)
    if threshold > 0:
        # Per-expert trigger (OFF by default): evidence tokens since the
        # key's last capture anchor reach the threshold, OR the step
        # cadence is due (the ceiling). One host read per call, only
        # while the mode is on.
        evidence = self.fold_evidence_tokens().cpu()
        return [
            expert_id
            for expert_id in range(self.n_experts)
            if (
                completed_step >= int(self.next_fold_steps[expert_id])
                or int(evidence[expert_id]) >= threshold
            )
            and not bool(self.frozen_experts[expert_id])
        ]
    return [
        expert_id
        for expert_id in range(self.n_experts)
        if completed_step >= int(self.next_fold_steps[expert_id])
        and not bool(self.frozen_experts[expert_id])
    ]


def _capture_fast_scan() -> bool:
    """R37 A2 kill switch for the vectorised capture due scan.

    Read at call time (never cached at import) so a live run can be flipped
    back to the pre-A2 Python scan without a restart, and so tests can drive
    both paths in one process.
    """
    return os.environ.get("MESH_FEDERATED_RELORA_CAPTURE_FAST_SCAN", "1") == "1"


def next_capture_step(runtime, expert_id: int, completed_step: int) -> int:
    if runtime.config.fold_every_tokens:
        raise RuntimeError("token folds use fleet_fold_clock, not next_capture_step")
    return int(completed_step) + runtime.fold_cadence(completed_step)


from mesh.model.row_scales import broadcast as _row_scale_broadcast, flatten as _flatten_alphas


class FederatedReLoRALayerRuntime:
    """Local adapters and fold metadata for one MoE layer."""

    def __init__(
        self,
        *,
        state: OffloadedExpertState,
        layer_ordinal: int,
        composer_id: int,
        world_size: int,
        config: FederatedReLoRAConfig,
    ) -> None:
        if len(state.expert_ids) != state.n_routed_experts:
            raise ValueError("federated ReLoRA requires every exact expert resident")
        if state.train_wgrads:
            raise ValueError("federated ReLoRA exact bases must not train full wgrads")
        from mesh.model.row_scales import initialize_state
        initialize_state(state)
        self.state = state
        self.layer_ordinal = int(layer_ordinal)
        self.composer_id = int(composer_id)
        self.world_size = int(world_size)
        self.config = config
        self.n_experts = int(state.n_routed_experts)
        self.d_in = int(state.d_in)
        self.inter = int(state.inter)
        self.rank = int(config.rank)
        self.has_gate = state.expert_activation == "swiglu"
        self.adapters_enabled = True
        device = state.device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        self.a_up = torch.nn.Parameter(
            torch.empty(self.n_experts, self.rank, self.d_in, device=device, dtype=dtype)
        )
        self.b_up = torch.nn.Parameter(
            torch.zeros(self.n_experts, self.inter, self.rank, device=device, dtype=dtype)
        )
        self.a_gate = (
            torch.nn.Parameter(
                torch.empty(
                    self.n_experts,
                    self.rank,
                    self.d_in,
                    device=device,
                    dtype=dtype,
                )
            )
            if self.has_gate
            else None
        )
        self.b_gate = (
            torch.nn.Parameter(
                torch.zeros(
                    self.n_experts,
                    self.inter,
                    self.rank,
                    device=device,
                    dtype=dtype,
                )
            )
            if self.has_gate
            else None
        )
        self.a_dn = torch.nn.Parameter(
            torch.empty(self.n_experts, self.rank, self.inter, device=device, dtype=dtype)
        )
        self.b_dn = torch.nn.Parameter(
            torch.zeros(self.n_experts, self.d_in, self.rank, device=device, dtype=dtype)
        )
        self.assignment_counts = torch.zeros(
            self.n_experts, dtype=torch.int64, device=device
        )
        self.step_assignment_counts = torch.zeros(
            self.n_experts, dtype=torch.int64, device=device
        )
        self.total_assignment_counts = torch.zeros(
            self.n_experts, dtype=torch.int64, device=device
        )
        self.anchor_total_assignment_counts = torch.zeros(
            self.n_experts, dtype=torch.int64, device=device
        )
        # Box member token counts (WP11, adapter box sync): (box_world, E) CPU
        # int64 lifetime totals of every box member's step counts (all-reduced
        # each synced step under leader-only evidence) and the totals at this
        # rank's last anchor/ack/reset -- the box twin of the local
        # (total_assignment_counts, anchor_total_assignment_counts) pair, so the
        # box's leader stamps its row with the box's window weight. None until
        # the first synced step under leader-only evidence.
        self.box_member_total_assignment_counts: torch.Tensor | None = None
        self.box_member_anchor_total_assignment_counts: torch.Tensor | None = None
        self.epochs = torch.zeros(self.n_experts, dtype=torch.int64, device="cpu")
        # The canonical head identity: the genesis epoch this row's head was
        # LAST seeded from (set by reset_rows). Two ranks hold the same head
        # only if they seeded from the same (composer-scope, epoch) genesis and
        # applied identical updates since; `epochs` alone advances on ordinary
        # installs and the head-write generation is a local count.
        self.head_epochs = torch.zeros(self.n_experts, dtype=torch.int64, device="cpu")
        # ORPHAN FREEZE (USER 2026-09-12): experts whose owner block is retired
        # with no adopter. A frozen expert computes EXACTLY the last installed
        # base (B factors zero, anchors at that zero head), is never captured
        # (fold sentinel) and never updated by the adapter optimizer
        # (apply_frozen_mask), identically on every box, until an adopter's
        # publication re-enables it. See freeze_experts / unfreeze_experts.
        self.frozen_experts = torch.zeros(self.n_experts, dtype=torch.bool, device=device)
        self.quarantined_experts = torch.zeros_like(self.frozen_experts)
        self.last_fold_steps = torch.zeros(self.n_experts, dtype=torch.int64, device="cpu")
        self.next_fold_steps = torch.empty(
            self.n_experts, dtype=torch.int64, device="cpu"
        )
        self.decay_products = torch.ones(
            self.n_experts, dtype=torch.float64, device="cpu"
        )
        self.base_versions = torch.zeros(
            self.n_experts, dtype=torch.int64, device="cpu"
        )
        self.scale_versions = torch.zeros(
            self.n_experts, dtype=torch.int64, device="cpu"
        )
        # start023 row 95: per-expert install epoch, bumped by
        # commit_code_install BEFORE the versions move. Readers on another
        # stream compare it around their (version, content) read; a change
        # means an install straddled the read and the pair is torn.
        self.install_epochs = torch.zeros(
            self.n_experts, dtype=torch.int64, device="cpu"
        )
        # WP4: per-key fold phase (fold_phase_mode) and restart phase
        # (restart_phase_spread) are pure functions of (layer, expert) and
        # the sealed config -> identical on every replica of the key.
        self.restart_phases = torch.zeros(self.n_experts, dtype=torch.int64, device="cpu")
        # Live accumulation count for cadence-in-tokens (0 = unknown -> the
        # sealed step cadences); set through the coordinator's set_live_accum.
        self.cadence_accum_now = 0
        # Token-keyed cadence accounting: total_assignment_counts at each
        # key's last capture anchor (async lane) / fold (sync path); evidence
        # tokens since = total - mark. Device-resident so marking never syncs.
        self.fold_token_marks = torch.zeros(self.n_experts, dtype=torch.int64, device=device)
        for expert_id in range(self.n_experts):
            phase = fold_phase_for_key(config, self.layer_ordinal, expert_id)
            self.next_fold_steps[expert_id] = int(config.fold_start_step) + phase
            self.restart_phases[expert_id] = restart_phase_for_key(
                config, self.layer_ordinal, expert_id
            )
        # T8 gradient-aligned reseed state: declared BEFORE the genesis reset
        # below arms it (genesis uses the same hook as every restart).
        self._ga_init_state()
        self.reset_rows(list(range(self.n_experts)), increment_epoch=False)
        self.anchor_a_up = self.a_up.detach().clone()
        self.anchor_b_up = self.b_up.detach().clone()
        self.anchor_a_gate = (
            self.a_gate.detach().clone() if self.a_gate is not None else None
        )
        self.anchor_b_gate = (
            self.b_gate.detach().clone() if self.b_gate is not None else None
        )
        self.anchor_a_dn = self.a_dn.detach().clone()
        self.anchor_b_dn = self.b_dn.detach().clone()
        carry_rank = int(config.canonical_carry_rank)
        if carry_rank > min(self.d_in, self.inter):
            raise ValueError(
                "canonical carry rank cannot exceed the expert matrix rank"
            )
        self.carry_a_up = (
            torch.zeros(
                self.n_experts,
                carry_rank,
                self.d_in,
                dtype=dtype,
                device=device,
            )
            if carry_rank
            else None
        )
        self.carry_b_up = (
            torch.zeros(
                self.n_experts,
                self.inter,
                carry_rank,
                dtype=dtype,
                device=device,
            )
            if carry_rank
            else None
        )
        self.carry_a_gate = (
            torch.zeros_like(self.carry_a_up)
            if carry_rank and self.has_gate
            else None
        )
        self.carry_b_gate = (
            torch.zeros_like(self.carry_b_up)
            if carry_rank and self.has_gate
            else None
        )
        self.carry_a_dn = (
            torch.zeros(
                self.n_experts,
                carry_rank,
                self.inter,
                dtype=dtype,
                device=device,
            )
            if carry_rank
            else None
        )
        self.carry_b_dn = (
            torch.zeros(
                self.n_experts,
                self.d_in,
                carry_rank,
                dtype=dtype,
                device=device,
            )
            if carry_rank
            else None
        )
        # Allocated lazily because a production rank-16 bank can require
        # several GB of BF16 error-feedback state. It is part of the optimizer
        # state and must survive checkpoints once the HQ4 wire path is active.
        self.factor_wire_residual: torch.Tensor | None = None
        # Delta factor wire: the last CONSUMED wire value per expert, kept on
        # the CPU so it never competes with training VRAM. It mirrors the
        # owner's stored anchor row for this composer bit for bit (both sides
        # advance by the same dequantized wire delta, in the same fp32->bf16
        # arithmetic). Deliberately ephemeral: after a restart the store is
        # empty, the next capture ships a lossless absolute row, and both
        # sides re-converge -- no checkpoint coupling.
        # Declared non-destructively: `reset_rows` (called earlier in
        # __init__) may already have committed the GENESIS reference here
        # (I4, 2026-08-23). Unconditional `= None` would silently discard it
        # and every first capture would fall back to a bf16 absolute.
        if getattr(self, "factor_wire_reference", None) is None:
            self.factor_wire_reference: torch.Tensor | None = None
            self.factor_wire_reference_valid: torch.Tensor | None = None
            self.factor_wire_reference_sequence: torch.Tensor | None = None
        self.owner_full_enabled = (
            config.merge_rule == "owner_full_control_variate"
        )
        # Pure-ReLoRA owner (config.owner_full_step=False): owner structures,
        # masters and anchors stay; the dense owned-expert gradient banks are
        # allocated with ZERO rows and no owner optimizer step runs.
        self.owner_full_step_disabled = bool(
            self.owner_full_enabled and not config.owner_full_step
        )
        self.owner_expert_ids = (
            [
                expert_id
                for expert_id in range(self.n_experts)
                if physical_owner(expert_id, self.world_size, layer_index=self.layer_ordinal) == self.composer_id
            ]
            if self.owner_full_enabled
            else []
        )
        self.owner_local_ids = [
            state.lid_of[expert_id] for expert_id in self.owner_expert_ids
        ]
        if self.owner_full_enabled:
            if not hasattr(state, "opt_state"):
                state.opt_state = {}
            missing_masters = [
                expert_id
                for expert_id, local_id in zip(
                    self.owner_expert_ids, self.owner_local_ids, strict=True
                )
                if local_id not in state.masters_up
                or local_id not in state.masters_dn
                or (self.has_gate and local_id not in state.masters_gate)
            ]
            if missing_masters:
                raise ValueError(
                    "owner-full federated ReLoRA is missing authoritative masters "
                    f"for experts {missing_masters[:8]}"
                )
        owner_count = len(self.owner_local_ids) if self.owner_full_enabled else 0
        self.owner_local_ids_tensor = torch.tensor(
            self.owner_local_ids,
            dtype=torch.long,
            device=device,
        )
        owner_master_banks = [state.masters_up]
        if self.has_gate:
            owner_master_banks.append(state.masters_gate)
        owner_master_banks.append(state.masters_dn)
        self.owner_masters_by_projection = tuple(
            tuple(bank[local_id] for local_id in self.owner_local_ids)
            for bank in owner_master_banks
        )
        # The differential-precision argument for the C8 role split rests on the
        # owner holding an *exact* full-rank gradient. A BF16 bank cannot: the
        # grouped wgrad kernel re-rounds the running sum on every one of the 32
        # grad-accum microbatches, so the rounding error compounds instead of
        # averaging (measured 7.1e-3 relative L2 at 32 microbatches versus
        # 3.9e-7 for an FP32 bank at the 5B owner geometry -- and 1.7e-3 for an
        # FP32 bank whose kernel still rounds the increment, so the bank is
        # only worth allocating together with the FP32_ACC kernel path).
        # FP32 costs +1.05 GiB resident and +10.8 ms/step, so it stays opt-in
        # until the memory budget has room.
        owner_grad_fp32 = os.environ.get("MESH_OWNER_GRAD_FP32", "0") == "1"
        owner_grad_dtype = (
            torch.bfloat16
            if device.type == "cuda" and not owner_grad_fp32
            else torch.float32
        )
        owner_bank_rows = 0 if self.owner_full_step_disabled else owner_count
        self.owner_grad_up = torch.zeros(
            owner_bank_rows,
            self.inter,
            self.d_in,
            dtype=owner_grad_dtype,
            device=device,
        )
        self.owner_grad_gate = (
            torch.zeros_like(self.owner_grad_up) if self.has_gate else None
        )
        self.owner_grad_dn = torch.zeros(
            owner_bank_rows,
            self.d_in,
            self.inter,
            dtype=owner_grad_dtype,
            device=device,
        )
        self.owner_grad_touched = torch.zeros(
            owner_count,
            dtype=torch.bool,
            device=device,
        )
        # Routed tokens behind each owned row's gradient bank, and every
        # routed row this composer processed (all experts), since the last
        # zero_owner_grad: the token-weighted owner step and its telemetry.
        self.owner_grad_tokens = torch.zeros(
            owner_count,
            dtype=torch.float32,
            device=device,
        )
        self.owner_grad_tokens_total = torch.zeros(
            (), dtype=torch.float32, device=device
        )
        self.owner_grad_output_ids = torch.arange(
            owner_count,
            dtype=torch.long,
            device=device,
        )
        state.federated_relora = self
        # Owner fold policy snapshots (mesh/model/quantizer_policy.py), pinned
        # per expert from the fold's requantization until its install commits
        # so a re-issued publication reproduces identical bytes.
        self.pending_quantizer_policy: dict[int, object] = {}

    @property
    def parameters(self) -> tuple[torch.nn.Parameter, ...]:
        if self.has_gate:
            assert self.a_gate is not None and self.b_gate is not None
            return (
                self.a_up,
                self.b_up,
                self.a_gate,
                self.b_gate,
                self.a_dn,
                self.b_dn,
            )
        return self.a_up, self.b_up, self.a_dn, self.b_dn

    @property
    def factor_pairs(
        self,
    ) -> tuple[tuple[torch.nn.Parameter, torch.nn.Parameter], ...]:
        if self.has_gate:
            assert self.a_gate is not None and self.b_gate is not None
            return (
                (self.a_up, self.b_up),
                (self.a_gate, self.b_gate),
                (self.a_dn, self.b_dn),
            )
        return (self.a_up, self.b_up), (self.a_dn, self.b_dn)

    @property
    def factor_names(self) -> tuple[str, ...]:
        if self.has_gate:
            return "a_up", "b_up", "a_gate", "b_gate", "a_dn", "b_dn"
        return "a_up", "b_up", "a_dn", "b_dn"

    @property
    def projection_names(self) -> tuple[str, ...]:
        return ("up", "gate", "down") if self.has_gate else ("up", "down")

    @property
    def matrix_count(self) -> int:
        return len(self.projection_names)

    @property
    def scale_rows(self):
        return (self.inter, self.d_in) if self.state.a_up.ndim == 2 else None

    @property
    def alpha_count(self):
        return sum(self.scale_rows) if self.scale_rows else self.matrix_count

    def alpha_slice(self, projection_index):
        if self.scale_rows is None:
            return projection_index
        start = sum(self.scale_rows[:projection_index])
        return slice(start, start + self.scale_rows[projection_index])

    @property
    def canonical_carry_enabled(self) -> bool:
        return self.carry_a_up is not None

    @property
    def carry_factors(self) -> tuple[torch.Tensor, ...]:
        if not self.canonical_carry_enabled:
            return ()
        assert self.carry_a_up is not None and self.carry_b_up is not None
        assert self.carry_a_dn is not None and self.carry_b_dn is not None
        if self.has_gate:
            assert self.carry_a_gate is not None and self.carry_b_gate is not None
            return (
                self.carry_a_up,
                self.carry_b_up,
                self.carry_a_gate,
                self.carry_b_gate,
                self.carry_a_dn,
                self.carry_b_dn,
            )
        return self.carry_a_up, self.carry_b_up, self.carry_a_dn, self.carry_b_dn

    @property
    def carry_factor_names(self) -> tuple[str, ...]:
        if not self.canonical_carry_enabled:
            return ()
        if self.has_gate:
            return (
                "carry_a_up",
                "carry_b_up",
                "carry_a_gate",
                "carry_b_gate",
                "carry_a_dn",
                "carry_b_dn",
            )
        return "carry_a_up", "carry_b_up", "carry_a_dn", "carry_b_dn"

    def packed_carry_width(self) -> int:
        return sum(int(value[0].numel()) for value in self.carry_factors)

    def pack_carry_rows(self, expert_ids: list[int]) -> torch.Tensor:
        if not self.canonical_carry_enabled:
            return torch.empty(
                len(expert_ids),
                0,
                dtype=self.a_up.dtype,
                device=self.a_up.device,
            )
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.a_up.device)
        return torch.cat(
            [
                factor.index_select(0, ids).reshape(len(expert_ids), -1)
                for factor in self.carry_factors
            ],
            dim=1,
        )

    @torch.no_grad()
    def install_carry_rows(
        self,
        expert_ids: list[int],
        packed: torch.Tensor,
    ) -> None:
        if not self.canonical_carry_enabled:
            if packed.numel():
                raise ValueError("received carry rows while canonical carry is disabled")
            return
        if packed.shape != (len(expert_ids), self.packed_carry_width()):
            raise ValueError("canonical carry row payload has the wrong shape")
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.a_up.device)
        cursor = 0
        for factor in self.carry_factors:
            width = int(factor[0].numel())
            rows = packed[:, cursor : cursor + width].reshape(
                len(expert_ids), *factor.shape[1:]
            )
            factor.index_copy_(0, ids, rows.to(device=factor.device, dtype=factor.dtype))
            cursor += width

    @property
    def effective_scale(self) -> float:
        return self.config.scale if self.adapters_enabled else 0.0

    @property
    def owner_gradient_tensors(self) -> tuple[torch.Tensor, ...]:
        if not self.owner_full_enabled or getattr(
            self, "owner_full_step_disabled", False
        ):
            return ()
        if self.has_gate:
            assert self.owner_grad_gate is not None
            return self.owner_grad_up, self.owner_grad_gate, self.owner_grad_dn
        return self.owner_grad_up, self.owner_grad_dn

    @torch.no_grad()
    def zero_owner_grad(self, *, keep_tokens: bool = False) -> None:
        for gradient in self.owner_gradient_tensors:
            gradient.zero_()
        self.owner_grad_touched.zero_()
        if not keep_tokens:
            self.owner_grad_tokens.zero_()
            self.owner_grad_tokens_total.zero_()

    @torch.no_grad()
    def accumulate_owner_full_wgrads(
        self,
        *,
        expert_input: torch.Tensor,
        input_row_ids: torch.Tensor | None,
        hidden: torch.Tensor,
        hidden_is_relu2_source: bool,
        output_covector: torch.Tensor,
        up_covector: torch.Tensor,
        up_relu2_grad_gate: torch.Tensor | None,
        gate_covector: torch.Tensor | None,
        offsets: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        """Accumulate exact dense gradients for this composer's 1/C masters."""
        if (
            not self.owner_full_enabled
            or getattr(self, "owner_full_step_disabled", False)
            or not self.owner_local_ids
        ):
            return
        from mesh.model.triton_ternary_native import grouped_wgrad

        owner_offsets = offsets.index_select(0, self.owner_local_ids_tensor)
        owner_counts = counts.index_select(0, self.owner_local_ids_tensor)
        grouped_wgrad(
            up_covector.to(torch.bfloat16),
            expert_input.to(torch.bfloat16),
            owner_offsets,
            owner_counts,
            right_row_ids=input_row_ids,
            left_relu2_grad_gate=up_relu2_grad_gate,
            out=self.owner_grad_up,
            expert_ids=self.owner_grad_output_ids,
        )
        grouped_wgrad(
            output_covector.to(torch.bfloat16),
            hidden.to(torch.bfloat16),
            owner_offsets,
            owner_counts,
            right_relu2=hidden_is_relu2_source,
            out=self.owner_grad_dn,
            expert_ids=self.owner_grad_output_ids,
        )
        if self.has_gate:
            assert gate_covector is not None and self.owner_grad_gate is not None
            grouped_wgrad(
                gate_covector.to(torch.bfloat16),
                expert_input.to(torch.bfloat16),
                owner_offsets,
                owner_counts,
                right_row_ids=input_row_ids,
                out=self.owner_grad_gate,
                expert_ids=self.owner_grad_output_ids,
            )
        self.owner_grad_touched.logical_or_(owner_counts > 0)
        self.owner_grad_tokens.add_(owner_counts)
        self.owner_grad_tokens_total.add_(counts.sum())

    # ------------------------------------------------------------------
    # T8 (NEXT.md 5A.2): gradient-aligned reseed -- sampling + alignment
    # ------------------------------------------------------------------
    # Per-row state machine (host): IDLE -> ARMED (reset ran, waiting for a
    # sample slot) -> SAMPLING (slot assigned; the backward accumulates the
    # dense expert gradient for the first K micro-batches) -> READY (K
    # micro-batches sampled) -> IDLE (aligned, or fell back to the seeded
    # zero_b head). A row is HELD (no adapter update, gradients discarded)
    # from ARMED until it leaves READY, so "the head takes no update during
    # sampling" holds by construction. The optimizer drives the transitions
    # at its step boundary (ga_step); this class owns the tensors.
    #
    # Graph safety: when the sealed mode is "ga" the S-slot sample bank is
    # allocated at construction and the sampling kernels launch on EVERY
    # backward with device-side enable masks (zero-count groups do no work),
    # so a captured micro-batch graph replays them; the host only rewrites
    # the slot tensors between steps.
    def _ga_init_state(self) -> None:
        config = self.config
        device = self.state.device
        n = self.n_experts
        self.ga_live_mode: str | None = None
        self.ga_enabled = config.adapter_reseed == "ga"
        self.ga_state = torch.zeros(n, dtype=torch.int8, device="cpu")
        self.ga_slot_of = torch.full((n,), -1, dtype=torch.int64, device="cpu")
        self.ga_hold_steps = torch.zeros(n, dtype=torch.int64, device="cpu")
        # The captured micro-batch graphs reference the slot tensors and the
        # bank: every (re)allocation after construction flags a recapture
        # (the trainer evicts its graphs at the next step boundary).
        self.ga_graph_recapture = False
        self.ga_bank: list[torch.Tensor] = []
        self.ga_slots = 0
        # Rows that left the state machine during the CURRENT optimizer step
        # (aligned / fell back at a micro-batch boundary): held for the step.
        self.ga_finished_this_step: set[int] = set()
        self.ga_hook_calls = 0
        self._ga_allocate_bank(min(n, int(config.adapter_reseed_slots)) if self.ga_enabled else 0, initial=True)
        # Telemetry: US = U_r diag(sigma) per projection (bf16, CPU) kept until
        # the head's first capture; the first-fold cosine is computed there.
        self.ga_ref_us: dict[int, list[torch.Tensor]] = {}
        self.ga_ref_anchor_sig: dict[int, list[torch.Tensor]] = {}
        self.ga_pending_first_fold: set[int] = set()
        self.ga_align_ms = 0.0
        self.ga_align_events: list[dict] = []
        self.ga_first_fold_events: list[dict] = []
        self.ga_counters = {
            "aligned": 0,
            "fallback_no_tokens": 0,
            "fallback_no_sample": 0,
            "fallback_not_agreed": 0,
            "fallback_nonfinite": 0,
        }

    def _ga_allocate_bank(self, slots: int, *, initial: bool = False) -> None:
        """(Re)allocate the S-slot sample bank and the device slot tensors.
        Rows in flight are dropped by the caller (the bank is only resized
        when nothing is pending)."""
        device = self.state.device
        slots = int(slots)
        self.ga_slots = slots
        self.ga_slot_expert = torch.full((slots,), -1, dtype=torch.int64, device="cpu")
        self.ga_slot_lid = torch.zeros(slots, dtype=torch.long, device=device)
        self.ga_slot_active = torch.zeros(slots, dtype=torch.int64, device=device)
        self.ga_slot_sampled = torch.zeros(slots, dtype=torch.int64, device=device)
        self.ga_slot_tokens = torch.zeros(slots, dtype=torch.int64, device=device)
        self.ga_slot_ids = torch.arange(slots, dtype=torch.long, device=device)
        # Host shadow of ga_slot_sampled: advanced once per micro-batch by the
        # optimizer's microbatch_boundary() hook (the device counter advances
        # in the captured forward), so readiness never needs a device sync.
        self.ga_slot_host_sampled = [0] * slots
        bank_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and os.environ.get("MESH_OWNER_GRAD_FP32", "0") != "1"
            else torch.float32
        )
        self.ga_bank = []
        if slots > 0:
            for projection in self.projection_names:
                out_features = self.d_in if projection == "down" else self.inter
                in_features = self.inter if projection == "down" else self.d_in
                self.ga_bank.append(
                    torch.zeros(slots, out_features, in_features, dtype=bank_dtype, device=device)
                )
        if not initial:
            self.ga_graph_recapture = True

    def _ga_enable_live(self) -> None:
        """Live `adapter_reseed=ga` on a process sealed zero_b: allocate the
        S-slot bank now (the sampling kernels start launching on the next
        eager backward; captured graphs are evicted through the recapture
        flag) -- review r1 G2. Called ONLY by the optimizer's box-wide
        enable at the step top (_ga_sync_enable), for every runtime at once."""
        self.ga_enabled = True
        self._ga_allocate_bank(min(self.n_experts, int(self.config.adapter_reseed_slots)))
        self.ga_counters["lazy_enabled"] = self.ga_counters.get("lazy_enabled", 0) + 1

    def adapter_reseed_mode(self) -> str:
        live = getattr(self, "ga_live_mode", None)
        if live in ADAPTER_RESEED_MODES:
            return str(live)
        return str(self.config.adapter_reseed)

    @property
    def ga_bank_bytes(self) -> int:
        return sum(int(t.numel()) * t.element_size() for t in getattr(self, "ga_bank", ()))

    def _ga_arm(self, expert_ids: list[int]) -> None:
        """Arm rows for alignment (called at the end of every reset)."""
        if not expert_ids or not hasattr(self, "ga_state"):
            return
        if self.adapter_reseed_mode() != "ga":
            return
        if not getattr(self, "ga_enabled", False):
            # A live `ga` on a zero_b-sealed process is enabled BOX-WIDE for
            # every runtime at the optimizer's step top (review r2 I1), never
            # here: a reset that lands before that boundary keeps the seeded
            # head; the next one is aligned.
            return
        for expert_id in expert_ids:
            eid = int(expert_id)
            if int(self.ga_state[eid]) == _GA_SAMPLING or int(self.ga_state[eid]) == _GA_READY:
                self._ga_release_slot(eid)
            self.ga_state[eid] = _GA_ARMED
            self.ga_hold_steps[eid] = 0
            self.ga_ref_us.pop(eid, None)
            self.ga_ref_anchor_sig.pop(eid, None)
            self.ga_pending_first_fold.discard(eid)
        self._ga_assign_slots()

    def _ga_release_slot(self, expert_id: int) -> None:
        slot = int(self.ga_slot_of[expert_id])
        if slot < 0:
            return
        self.ga_slot_of[expert_id] = -1
        self.ga_slot_expert[slot] = -1
        self.ga_slot_active[slot] = 0
        self.ga_slot_sampled[slot] = 0
        self.ga_slot_host_sampled[slot] = 0
        self.ga_slot_tokens[slot] = 0

    def _ga_assign_slots(self) -> None:
        """Give free slots to ARMED rows (lowest expert id first: deterministic
        across the ranks of a box for identical armed sets)."""
        if not self.ga_slots:
            return
        free = [s for s in range(self.ga_slots) if int(self.ga_slot_expert[s]) < 0]
        if not free:
            return
        armed = torch.nonzero(self.ga_state == _GA_ARMED).flatten().tolist()
        for slot, eid in zip(free, armed):
            eid = int(eid)
            self.ga_slot_expert[slot] = eid
            self.ga_slot_of[eid] = slot
            self.ga_state[eid] = _GA_SAMPLING
            self.ga_hold_steps[eid] = 0
            self.ga_slot_lid[slot] = int(self.state.lid_of[eid])
            self.ga_slot_sampled[slot] = 0
            self.ga_slot_host_sampled[slot] = 0
            self.ga_slot_tokens[slot] = 0
            for bank in self.ga_bank:
                bank[slot].zero_()
            # Written LAST: the captured kernels read it.
            self.ga_slot_active[slot] = 1

    def ga_hold_mask(self) -> torch.Tensor:
        """Rows held (no adapter update) this step, on the state device."""
        if not getattr(self, "ga_enabled", False):
            return torch.zeros(self.n_experts, dtype=torch.bool, device=self.state.device)
        return (self.ga_state != _GA_IDLE).to(self.state.device)

    def ga_pending_count(self) -> int:
        if not getattr(self, "ga_enabled", False):
            return 0
        return int((self.ga_state != _GA_IDLE).sum().item())

    @torch.no_grad()
    def ga_note_microbatch(self) -> None:
        """Once per real (non-recompute) micro-batch, BEFORE its backward:
        advance the per-slot sample counter (device op; graph-replayable)."""
        if not getattr(self, "ga_enabled", False) or not self.ga_slots:
            return
        self.ga_slot_sampled.add_(self.ga_slot_active)

    @torch.no_grad()
    def ga_sample_wgrads(
        self,
        *,
        expert_input: torch.Tensor,
        input_row_ids: torch.Tensor | None,
        hidden: torch.Tensor,
        hidden_is_relu2_source: bool,
        output_covector: torch.Tensor,
        up_covector: torch.Tensor,
        up_relu2_grad_gate: torch.Tensor | None,
        gate_covector: torch.Tensor | None,
        offsets: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        """Accumulate the dense expert-weight gradient of the sampling slots'
        experts into the bank (CUDA path; the same grouped wgrad kernels and
        arguments as the owner path). Launched on every backward; slots that
        are inactive or past K micro-batches carry zero counts."""
        if not getattr(self, "ga_enabled", False) or not self.ga_slots:
            return
        from mesh.model.triton_ternary_native import grouped_wgrad

        k = int(self.config.adapter_reseed_sample_batches)
        enable = (self.ga_slot_active > 0) & (self.ga_slot_sampled <= k)
        slot_offsets = offsets.index_select(0, self.ga_slot_lid)
        slot_counts = counts.index_select(0, self.ga_slot_lid) * enable.to(counts.dtype)
        bank = self.ga_bank
        grouped_wgrad(
            up_covector.to(torch.bfloat16),
            expert_input.to(torch.bfloat16),
            slot_offsets,
            slot_counts,
            right_row_ids=input_row_ids,
            left_relu2_grad_gate=up_relu2_grad_gate,
            out=bank[0],
            expert_ids=self.ga_slot_ids,
        )
        if self.has_gate:
            assert gate_covector is not None
            grouped_wgrad(
                gate_covector.to(torch.bfloat16),
                expert_input.to(torch.bfloat16),
                slot_offsets,
                slot_counts,
                right_row_ids=input_row_ids,
                out=bank[1],
                expert_ids=self.ga_slot_ids,
            )
        grouped_wgrad(
            output_covector.to(torch.bfloat16),
            hidden.to(torch.bfloat16),
            slot_offsets,
            slot_counts,
            right_relu2=hidden_is_relu2_source,
            out=bank[-1],
            expert_ids=self.ga_slot_ids,
        )
        self.ga_slot_tokens.add_(slot_counts.to(self.ga_slot_tokens.dtype))

    def ga_cpu_sampling_slot(self, local_id: int) -> int | None:
        """CPU reference path: the sampling slot of a local expert id whose
        sample is still open this micro-batch, else None."""
        if not getattr(self, "ga_enabled", False) or not self.ga_slots:
            return None
        k = int(self.config.adapter_reseed_sample_batches)
        for slot in range(self.ga_slots):
            if (
                int(self.ga_slot_active[slot]) > 0
                and int(self.ga_slot_lid[slot]) == int(local_id)
                and int(self.ga_slot_sampled[slot]) <= k
            ):
                return slot
        return None

    @torch.no_grad()
    def ga_cpu_sink(self, slot: int, projection_index: int, dense_grad: torch.Tensor, rows: int) -> None:
        bank = self.ga_bank[projection_index]
        bank[slot].add_(dense_grad.to(bank.dtype))
        if projection_index == 0:
            self.ga_slot_tokens[slot] += int(rows)

    def ga_note_microbatch_host(self) -> None:
        """Host twin of ga_note_microbatch: called once per micro-batch AFTER
        its backward (optimizer.microbatch_boundary); no device sync."""
        if not getattr(self, "ga_enabled", False) or not self.ga_slots:
            return
        self.ga_hook_calls += 1
        for slot in range(self.ga_slots):
            if int(self.ga_slot_expert[slot]) >= 0:
                self.ga_slot_host_sampled[slot] += 1

    def ga_ready_slots(self) -> list[int]:
        """Slots whose sample is complete (K micro-batches, host shadow)."""
        if not getattr(self, "ga_enabled", False) or not self.ga_slots:
            return []
        k = int(self.config.adapter_reseed_sample_batches)
        return [
            s
            for s in range(self.ga_slots)
            if int(self.ga_slot_expert[s]) >= 0 and self.ga_slot_host_sampled[s] >= k
        ]

    @torch.no_grad()
    def ga_align_rows(
        self,
        expert_ids: list[int],
        samples: list[torch.Tensor],
        tokens: list[int],
        *,
        fleet_tokens: int | None = None,
    ) -> list[int]:
        """Install the gradient-aligned head for each row from its (possibly
        box-reduced) sample; rows without routed tokens or with a non-finite
        sample keep the seeded zero_b head. Returns the aligned ids.

        One batched Gram ``eigh`` per projection for the whole wave (review
        r1 I3) and one host transfer of the telemetry scalars; the wire
        reference is NOT touched (B = 0: the seed row remains the exact
        genesis anchor, review r1 I4)."""
        from mesh.model.adapter_reseed import (
            anchor_signature,
            gradient_aligned_factors_batched,
        )

        started = time.perf_counter()
        scale = float(self.config.scale)
        n_rows = len(expert_ids)
        if n_rows == 0:
            return []
        token_ok = [int(t) > 0 for t in tokens]
        rows = [i for i in range(n_rows) if token_ok[i]]
        for i in range(n_rows):
            if not token_ok[i]:
                self._ga_finish(int(expert_ids[i]), "fallback_no_tokens", tokens=int(tokens[i]))
        if not rows:
            self.ga_align_ms += (time.perf_counter() - started) * 1000.0
            return []
        row_index = torch.tensor(rows, dtype=torch.long, device=samples[0].device)
        finite = torch.ones(len(rows), dtype=torch.bool, device=samples[0].device)
        a_inits: list[torch.Tensor] = []
        us_list: list[torch.Tensor] = []
        sigma_top: list[torch.Tensor] = []
        energy: list[torch.Tensor] = []
        for bank_index, _projection in enumerate(self.projection_names):
            grads = samples[bank_index].index_select(0, row_index).to(torch.float32)
            finite &= torch.isfinite(grads).flatten(1).all(dim=1)
            grads = torch.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
            a_init, us, sigma = gradient_aligned_factors_batched(grads, self.rank)
            finite &= torch.isfinite(a_init).flatten(1).all(dim=1)
            a_inits.append(a_init)
            us_list.append(us)
            total = grads.flatten(1).norm(dim=1)
            sigma_top.append(sigma[:, 0])
            energy.append(torch.where(total > 0, sigma.norm(dim=1) / total.clamp_min(1e-30), torch.zeros_like(total)))
        # ONE host transfer for the wave's telemetry + finite verdicts.
        scalars = torch.stack([finite.to(torch.float32), *sigma_top, *energy], dim=0).cpu()
        finite_host = scalars[0] > 0.5
        n_proj = len(self.projection_names)
        us_host = [us.to(torch.bfloat16).cpu() for us in us_list]
        aligned: list[int] = []
        for j, i in enumerate(rows):
            eid = int(expert_ids[i])
            if not bool(finite_host[j]):
                self._ga_finish(eid, "fallback_nonfinite", tokens=int(tokens[i]))
                continue
            for (factor_a, factor_b), a_init in zip(self.factor_pairs, a_inits, strict=True):
                factor_a[eid].copy_(a_init[j].to(factor_a.dtype))
                factor_b[eid].zero_()
            for anchor, parameter in zip(self.anchors, self.parameters, strict=True):
                anchor[eid].copy_(parameter[eid])
            # Every head rewrite bumps the generation (fp32 masters re-root
            # on the factor; box sync resyncs the row from the leader).
            self.bump_head_generations([eid])
            self.ga_ref_us[eid] = [us[j] for us in us_host]
            self.ga_ref_anchor_sig[eid] = [anchor_signature(anchor[eid]) for anchor in self.anchors[::2]]
            self.ga_pending_first_fold.add(eid)
            self.ga_align_events.append(
                {
                    "layer": int(self.layer_ordinal),
                    "expert": eid,
                    "tokens": int(tokens[i]),
                    "sigma_top": [float(scalars[1 + p][j]) for p in range(n_proj)],
                    "rank_r_energy": [float(scalars[1 + n_proj + p][j]) for p in range(n_proj)],
                    "fleet_tokens": fleet_tokens,
                }
            )
            self._ga_finish(eid, "aligned", tokens=int(tokens[i]))
            aligned.append(eid)
        self.ga_align_ms += (time.perf_counter() - started) * 1000.0
        return aligned

    def _ga_finish(self, expert_id: int, outcome: str, *, tokens: int = 0) -> None:
        eid = int(expert_id)
        self._ga_release_slot(eid)
        self.ga_state[eid] = _GA_IDLE
        self.ga_hold_steps[eid] = 0
        self.ga_counters[outcome] = self.ga_counters.get(outcome, 0) + 1
        if outcome != "aligned":
            self.ga_align_events.append(
                {
                    "layer": int(self.layer_ordinal),
                    "expert": eid,
                    "tokens": int(tokens),
                    "fallback": outcome,
                }
            )

    def ga_fallback_rows(self, expert_ids: list[int], reason: str) -> None:
        for expert_id in expert_ids:
            self._ga_finish(int(expert_id), reason)

    def ga_cancel(self, expert_ids: list[int] | None = None) -> int:
        """Drop pending alignment state (all rows when ``expert_ids`` is None)
        without touching the factors: a restored checkpoint or an orphan
        freeze rewrote the head, so the seeded-genesis sample no longer
        applies. Returns the number of rows cancelled."""
        if not getattr(self, "ga_enabled", False):
            return 0
        ids = (
            torch.nonzero(self.ga_state != _GA_IDLE).flatten().tolist()
            if expert_ids is None
            else [int(e) for e in expert_ids if int(self.ga_state[int(e)]) != _GA_IDLE]
        )
        for eid in ids:
            self._ga_release_slot(int(eid))
            self.ga_state[int(eid)] = _GA_IDLE
            self.ga_hold_steps[int(eid)] = 0
            self.ga_ref_us.pop(int(eid), None)
            self.ga_ref_anchor_sig.pop(int(eid), None)
            self.ga_pending_first_fold.discard(int(eid))
            self.ga_finished_this_step.discard(int(eid))
        if ids:
            self._ga_assign_slots()
        return len(ids)

    @torch.no_grad()
    def ga_note_capture(self, expert_ids: list[int]) -> None:
        """First capture after an alignment: cosine of the fold delta (the
        head's product; genesis product is zero) with the sampled gradient's
        rank-r projection, per projection and averaged."""
        pending = getattr(self, "ga_pending_first_fold", None)
        if not pending:
            return
        from mesh.model.adapter_reseed import anchor_signature, first_fold_alignment

        scale = float(self.config.scale)
        for expert_id in expert_ids:
            eid = int(expert_id)
            if eid not in pending:
                continue
            refs = self.ga_ref_us.pop(eid, None)
            signatures = self.ga_ref_anchor_sig.pop(eid, None)
            pending.discard(eid)
            if refs is None:
                continue
            if signatures is not None and any(
                not torch.equal(anchor_signature(anchor[eid]), sig)
                for anchor, sig in zip(self.anchors[::2], signatures, strict=True)
            ):
                # The anchor advanced between alignment and this capture
                # (an owner anchor install / resync): the sampled reference
                # no longer describes this head's genesis; count, no cosine.
                self.ga_counters["first_fold_anchor_moved"] = (
                    self.ga_counters.get("first_fold_anchor_moved", 0) + 1
                )
                continue
            cosines: list[float] = []
            for (factor_a, factor_b), anchor_a, us in zip(
                self.factor_pairs, self.anchors[::2], refs, strict=True
            ):
                cosines.append(
                    first_fold_alignment(
                        factor_a[eid],
                        factor_b[eid],
                        anchor_a[eid],
                        us.to(device=factor_a.device),
                        scale,
                    )
                )
            self.ga_first_fold_events.append(
                {
                    "layer": int(self.layer_ordinal),
                    "expert": eid,
                    "cos": cosines,
                    "cos_mean": sum(cosines) / max(1, len(cosines)),
                }
            )

    @torch.no_grad()
    def rebind_owner_block(self, adopted_expert_ids: list[int]) -> list[int]:
        """B5 adoption: extend this runtime's owner structures to cover
        ``adopted_expert_ids`` whose fp32 masters were JUST committed into
        ``state`` (commit_owner_adoption). Every structure the __init__
        latch derives from ``owner_expert_ids`` is rebuilt: local ids +
        tensor, master views, gradient banks, touched mask, output ids.
        Only legal at a step boundary with the promotion fences held —
        an in-flight gradient accumulation refuses loudly. The adopted
        ids are passed EXPLICITLY (not recomputed from the routing
        registry) because local install completes BEFORE the assignment
        flips routing; after the flip a recomputation yields the same
        set."""
        if not self.owner_full_enabled:
            raise RuntimeError(
                "owner adoption requires owner_full_control_variate"
            )
        adopted = sorted({int(e) for e in adopted_expert_ids})
        if not adopted:
            raise ValueError("rebind_owner_block needs at least one expert")
        for expert_id in adopted:
            if expert_id in self.owner_expert_ids:
                raise RuntimeError(f"expert {expert_id} is already owned")
            if expert_id not in self.state.lid_of:
                raise ValueError(f"expert {expert_id} is not layer-local")
        # Owner-master lane: the master views + gradient banks rebuilt
        # below may still be read by an in-flight landing.
        _fence = getattr(self.state, "owner_master_fence", None)
        if _fence is not None:
            _fence()
        if self.owner_local_ids and bool(self.owner_grad_touched.any()):
            raise RuntimeError(
                "owner gradients are mid-accumulation; rebind only at a "
                "step boundary under the promotion fences"
            )
        device = self.state.device
        new_ids = sorted(set(self.owner_expert_ids) | set(adopted))
        new_lids = [self.state.lid_of[e] for e in new_ids]
        missing = [
            expert_id
            for expert_id, local_id in zip(new_ids, new_lids, strict=True)
            if local_id not in self.state.masters_up
            or local_id not in self.state.masters_dn
            or (self.has_gate and local_id not in self.state.masters_gate)
        ]
        if missing:
            raise ValueError(
                f"adoption rebind is missing fp32 masters for {missing[:8]}"
            )
        self._rebuild_owner_structures(new_ids)
        if getattr(self, "owner_full_step_disabled", False):
            # Pure-ReLoRA owner: the fold decays the master by this expert's
            # decay product, which a non-owner accumulated since genesis
            # without ever consuming it. The adopted master is current
            # authority as of now: restart the product here.
            for expert_id in adopted:
                self.decay_products[int(expert_id)] = 1.0
        return adopted

    @torch.no_grad()
    def unbind_owner_block(self, released_expert_ids: list[int]) -> list[int]:
        """Inverse of rebind_owner_block (planned handoff DEMOTION, B5
        trigger): shrink this runtime's owner structures so ``released``
        experts are no longer owned here. The fp32 masters stay in
        ``state`` until the coordinator drops them (demote_owner_block);
        every __init__-derived structure is rebuilt for the remaining set
        (possibly empty: a demoted holder becomes a pure learner). Only
        legal at a step boundary with the promotion fences held."""
        if not self.owner_full_enabled:
            raise RuntimeError("owner demotion requires owner_full_control_variate")
        released = sorted({int(e) for e in released_expert_ids})
        if not released:
            raise ValueError("unbind_owner_block needs at least one expert")
        for expert_id in released:
            if expert_id not in self.owner_expert_ids:
                raise RuntimeError(f"expert {expert_id} is not owned here")
        _fence = getattr(self.state, "owner_master_fence", None)
        if _fence is not None:
            _fence()
        if self.owner_local_ids and bool(self.owner_grad_touched.any()):
            raise RuntimeError(
                "owner gradients are mid-accumulation; unbind only at a "
                "step boundary under the promotion fences"
            )
        new_ids = sorted(set(self.owner_expert_ids) - set(released))
        self._rebuild_owner_structures(new_ids)
        return released

    def _rebuild_owner_structures(self, new_ids: list[int]) -> None:
        """Rebuild every owner structure the __init__ latch derives from
        ``owner_expert_ids`` for exactly ``new_ids`` (masters must already
        be resident in ``state`` for each id)."""
        device = self.state.device
        new_lids = [self.state.lid_of[e] for e in new_ids]
        self.owner_expert_ids = new_ids
        self.owner_local_ids = new_lids
        self.owner_local_ids_tensor = torch.tensor(
            new_lids, dtype=torch.long, device=device
        )
        owner_master_banks = [self.state.masters_up]
        if self.has_gate:
            owner_master_banks.append(self.state.masters_gate)
        owner_master_banks.append(self.state.masters_dn)
        self.owner_masters_by_projection = tuple(
            tuple(bank[local_id] for local_id in new_lids)
            for bank in owner_master_banks
        )
        count = len(new_lids)
        owner_grad_fp32 = os.environ.get("MESH_OWNER_GRAD_FP32", "0") == "1"
        grad_dtype = (
            torch.bfloat16
            if device.type == "cuda" and not owner_grad_fp32
            else torch.float32
        )
        bank_rows = 0 if getattr(self, "owner_full_step_disabled", False) else count
        self.owner_grad_up = torch.zeros(
            bank_rows, self.inter, self.d_in, dtype=grad_dtype, device=device
        )
        self.owner_grad_gate = (
            torch.zeros_like(self.owner_grad_up) if self.has_gate else None
        )
        self.owner_grad_dn = torch.zeros(
            bank_rows, self.d_in, self.inter, dtype=grad_dtype, device=device
        )
        self.owner_grad_touched = torch.zeros(
            count, dtype=torch.bool, device=device
        )
        self.owner_grad_tokens = torch.zeros(
            count, dtype=torch.float32, device=device
        )
        self.owner_grad_output_ids = torch.arange(
            count, dtype=torch.long, device=device
        )

    @property
    def anchors(self) -> tuple[torch.Tensor, ...]:
        if self.has_gate:
            assert self.anchor_a_gate is not None and self.anchor_b_gate is not None
            return (
                self.anchor_a_up,
                self.anchor_b_up,
                self.anchor_a_gate,
                self.anchor_b_gate,
                self.anchor_a_dn,
                self.anchor_b_dn,
            )
        return self.anchor_a_up, self.anchor_b_up, self.anchor_a_dn, self.anchor_b_dn

    @torch.no_grad()
    def anchor_rows(self, expert_ids: list[int]) -> None:
        """Make the current persistent heads the zero-contribution baseline."""
        if not expert_ids:
            return
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.state.device)
        for anchor, parameter in zip(self.anchors, self.parameters, strict=True):
            anchor.index_copy_(0, ids, parameter.index_select(0, ids))
        cpu_ids = ids.cpu()
        self.epochs.index_add_(
            0,
            cpu_ids,
            torch.ones_like(cpu_ids, dtype=self.epochs.dtype),
        )
        self.assignment_counts.index_fill_(0, ids, 0)
        self.anchor_total_assignment_counts.index_copy_(
            0,
            ids,
            self.total_assignment_counts.index_select(0, ids),
        )
        # Same ACK-repin contract as anchor_rows_from_snapshot.
        self.sync_capture_count_pin(expert_ids)
        self._anchor_box_member_counts(expert_ids)

    @torch.no_grad()
    def anchor_rows_from_snapshot(
        self,
        expert_ids: list[int],
        factor_rows: torch.Tensor,
        total_assignment_counts: torch.Tensor,
        *,
        box_member_totals=None,
    ) -> None:
        """Commit an uploaded head snapshot without discarding newer local work."""
        self.validate_anchor_snapshot(
            expert_ids,
            factor_rows,
            total_assignment_counts,
        )
        if not expert_ids:
            return
        parts = self.unpack_factor_rows(factor_rows)

        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.state.device)
        snapshot_totals = total_assignment_counts.to(
            device=self.assignment_counts.device,
            dtype=self.assignment_counts.dtype,
        )
        current_totals = self.total_assignment_counts.index_select(0, ids)

        for anchor, snapshot in zip(self.anchors, parts, strict=True):
            anchor.index_copy_(
                0,
                ids,
                snapshot.to(device=anchor.device, dtype=anchor.dtype),
            )
        cpu_ids = ids.cpu()
        self.epochs.index_add_(
            0,
            cpu_ids,
            torch.ones_like(cpu_ids, dtype=self.epochs.dtype),
        )
        self.assignment_counts.index_copy_(
            0,
            ids,
            current_totals - snapshot_totals,
        )
        self.anchor_total_assignment_counts.index_copy_(
            0,
            ids,
            snapshot_totals,
        )
        # ACKs rewrite window counts; an armed capture pin must follow
        # immediately -- the expert can be due again before the next
        # boundary re-pin (Review ae65 r4 #1).
        self.sync_capture_count_pin(expert_ids)
        self._anchor_box_member_counts(expert_ids, box_member_totals)

    @torch.no_grad()
    def anchor_rows_from_reconstructed(
        self,
        expert_ids: list[int],
        reconstructed_delta_rows: torch.Tensor,
        total_assignment_counts: torch.Tensor,
        *,
        box_member_totals=None,
    ) -> None:
        """Advance anchors by the consumed dequantized wire delta.

        The delta-wire twin of `anchor_rows_from_snapshot`: under lossy
        codecs the fleet folded dequant(delta), not the exact local snapshot,
        so the zero-contribution baseline must advance by exactly what was
        folded -- the shortfall stays in local heads (and the EF residual)
        and ships next window. fp32 add, bf16 round: identical arithmetic to
        the wire reference and the owner anchor.
        """
        if not expert_ids:
            return
        if reconstructed_delta_rows.shape != (
            len(expert_ids),
            self.packed_factor_width(),
        ):
            raise ValueError("reconstructed delta rows have the wrong shape")
        if total_assignment_counts.shape != (len(expert_ids),):
            raise ValueError("snapshot total assignment counts have the wrong shape")
        delta_parts = self.unpack_factor_rows(
            reconstructed_delta_rows.to(device=self.state.device)
        )
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.state.device)
        snapshot_totals = total_assignment_counts.to(
            device=self.assignment_counts.device,
            dtype=self.assignment_counts.dtype,
        )
        current_totals = self.total_assignment_counts.index_select(0, ids)
        for anchor, delta in zip(self.anchors, delta_parts, strict=True):
            updated = (
                anchor.index_select(0, ids).float() + delta.float()
            ).to(anchor.dtype)
            anchor.index_copy_(0, ids, updated)
        cpu_ids = ids.cpu()
        self.epochs.index_add_(
            0,
            cpu_ids,
            torch.ones_like(cpu_ids, dtype=self.epochs.dtype),
        )
        self.assignment_counts.index_copy_(
            0,
            ids,
            current_totals - snapshot_totals,
        )
        self.anchor_total_assignment_counts.index_copy_(
            0,
            ids,
            snapshot_totals,
        )
        # Same ACK-repin contract as anchor_rows_from_snapshot.
        self.sync_capture_count_pin(expert_ids)
        self._anchor_box_member_counts(expert_ids, box_member_totals)

    @torch.no_grad()
    def validate_anchor_snapshot(
        self,
        expert_ids: list[int],
        factor_rows: torch.Tensor,
        total_assignment_counts: torch.Tensor,
    ) -> None:
        if not expert_ids:
            return
        if len(set(expert_ids)) != len(expert_ids):
            raise ValueError("snapshot expert ids must be unique")
        parts = self.unpack_factor_rows(factor_rows)
        if any(part.shape[0] != len(expert_ids) for part in parts):
            raise ValueError("snapshot factor row count does not match expert ids")
        if total_assignment_counts.shape != (len(expert_ids),):
            raise ValueError("snapshot total assignment counts have the wrong shape")
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.state.device)
        snapshot_totals = total_assignment_counts.to(
            device=self.assignment_counts.device,
            dtype=self.assignment_counts.dtype,
        )
        current_totals = self.total_assignment_counts.index_select(0, ids)
        anchored_totals = self.anchor_total_assignment_counts.index_select(0, ids)
        if bool((snapshot_totals < anchored_totals).any()):
            raise RuntimeError("snapshot predates the currently committed head anchor")
        if bool((snapshot_totals > current_totals).any()):
            raise RuntimeError(
                "snapshot assignment total exceeds the current lifetime count"
            )

    def genesis_composer_id(self, composer_id: int) -> int:
        """The composer whose seed roots this head's genesis: the composer itself
        (legacy) or, under adapter_genesis_scope="box", the first logical composer
        of its box (composer ids are box-aligned: base = position * node_span, see
        ops/a1/gen_prod_wrappers.py). Members and owners both go through here, so
        an owner-synthesized anchor row equals the row the member installed."""
        composer_id = int(composer_id)
        if self.config.adapter_genesis_scope != "box":
            return composer_id
        span = max(1, int(self.config.adapter_node_span))
        return (composer_id // span) * span

    def _genesis_cpu_factors(
        self, expert_id: int, *, epoch: int, composer_id: int | None = None
    ) -> list[torch.Tensor]:
        """CPU-deterministic fresh adapter factors, in `parameters` order.

        THE single source of genesis values, shared by `reset_rows` (which
        copies them into the live factors) and `genesis_packed_row` (which
        the OWNER uses to synthesize a never-consumed member's anchor row).
        Generation is pinned to CPU torch.Generators and only then moved to
        the caller's device: same-seed generators produce DIFFERENT streams
        on CPU vs CUDA (the FWHT sign-flip bug class), which is exactly what
        killed the first wire-free-genesis attempt (I4, 2026-08-23 -- folds
        diverged at cycle 3 when owner and member sat on different devices).
        With CPU pinning the packed genesis row is bit-identical everywhere,
        so genesis NEVER crosses the wire: the owner reconstructs it from
        (seed, composer, layer, expert, epoch) and the fresh-start census --
        measured at ~17 GB/node of bf16 absolutes, 91.6% of evidence bytes
        -- disappears.
        """
        target = self.genesis_composer_id(
            int(self.composer_id if composer_id is None else composer_id)
        )
        reset_targets = [(self.a_up, self.b_up, self.d_in, self.inter)]
        if self.a_gate is not None:
            assert self.b_gate is not None
            reset_targets.append((self.a_gate, self.b_gate, self.d_in, self.inter))
        reset_targets.append((self.a_dn, self.b_dn, self.inter, self.d_in))
        parts: list[torch.Tensor] = []
        for matrix, (factor_a, factor_b, a_fan_in, b_fan_in) in enumerate(
            reset_targets
        ):
            generator = torch.Generator()  # CPU, ALWAYS -- see docstring
            generator.manual_seed(
                _seed_for(
                    self.config.seed,
                    composer_id=target,
                    layer_ordinal=self.layer_ordinal,
                    expert_id=expert_id,
                    epoch=int(epoch),
                    matrix=matrix,
                )
            )
            bound = 1.0 / math.sqrt(float(a_fan_in))
            a_cpu = torch.empty(
                factor_a.shape[1:], dtype=factor_a.dtype, device="cpu"
            )
            a_cpu.uniform_(-bound, bound, generator=generator)
            b_cpu = torch.zeros(
                factor_b.shape[1:], dtype=factor_b.dtype, device="cpu"
            )
            if self.config.adapter_initialization == "anchored_balanced":
                b_generator = torch.Generator()
                b_generator.manual_seed(
                    _seed_for(
                        self.config.seed,
                        composer_id=target,
                        layer_ordinal=self.layer_ordinal,
                        expert_id=expert_id,
                        epoch=int(epoch),
                        matrix=matrix + len(reset_targets),
                    )
                )
                b_bound = 1.0 / math.sqrt(float(b_fan_in))
                b_cpu.uniform_(-b_bound, b_bound, generator=b_generator)
                norm_a = a_cpu.float().norm().clamp_min(1e-30)
                norm_b = b_cpu.float().norm().clamp_min(1e-30)
                gauge = (norm_a / norm_b).sqrt()
                a_cpu.div_(gauge.to(a_cpu.dtype))
                b_cpu.mul_(gauge.to(b_cpu.dtype))
            parts.append(a_cpu)
            parts.append(b_cpu)
        return parts

    @torch.no_grad()
    def genesis_packed_row(
        self, expert_id: int, *, epoch: int, composer_id: int | None = None
    ) -> torch.Tensor:
        """The packed factor row a fresh head has at (composer, epoch).

        Owner-side genesis synthesis: bit-identical to the row the member's
        `reset_rows` installed, so a genesis DELTA anchors against it exactly
        and the bf16 absolute never ships. Supports BOTH inits: zero_b and
        anchored_balanced share `_genesis_cpu_factors` (CPU-pinned, gauge
        math included), so the nonzero balanced product is synthesized and
        subtracted exactly -- the pre-genesis Q2a replay class cannot occur.
        """
        parts = self._genesis_cpu_factors(
            expert_id, epoch=epoch, composer_id=composer_id
        )
        # BF16, ALWAYS: the member's committed wire reference is bf16, and
        # its delta is H - bf16(ref). Synthesizing in the factor dtype broke
        # fp32 fleets (Review genesis review: 6,138/12,288 elements differed
        # under mixed fp32/bf16); rounding here restores the identity
        # bf16(genesis) + delta == H exactly, for every factor dtype.
        return (
            torch.cat([part.reshape(-1) for part in parts])
            .to(torch.bfloat16)
            .unsqueeze(0)
        )

    @torch.no_grad()
    def reset_rows(self, expert_ids: list[int], *, increment_epoch: bool = True) -> None:
        if not expert_ids:
            return
        self.bump_head_generations(expert_ids)
        # EF residual dies WITH the head it compensated (Review design jury,
        # 2026-08-25): the wire residual is the quantization tail of the
        # PRE-reset head's last shipped row. Left in place, the first
        # post-reset genesis delta (FACTOR_WIRE_EF=1 in production) folds
        # that stale mass into `H_now - genesis` and the owner reconstructs
        # a head offset by a dead generation's tail -- the wrong-base class,
        # small but systematic, once per restart per expert.
        _residual = getattr(self, "factor_wire_residual", None)
        if _residual is not None:
            for _eid in expert_ids:
                _residual[int(_eid)].zero_()
        for expert_id in expert_ids:
            if increment_epoch:
                self.epochs[expert_id] += 1
            epoch = int(self.epochs[expert_id])
            self.head_epochs[expert_id] = epoch
            cpu_parts = self._genesis_cpu_factors(expert_id, epoch=epoch)
            for parameter, cpu_part in zip(
                self.parameters, cpu_parts, strict=True
            ):
                parameter[expert_id].copy_(cpu_part)
            self.assignment_counts[expert_id] = 0
            self.anchor_total_assignment_counts[expert_id] = (
                self.total_assignment_counts[expert_id]
            )
            if hasattr(self, "anchor_a_up"):
                for anchor, parameter in zip(
                    self.anchors,
                    self.parameters,
                    strict=True,
                ):
                    anchor[expert_id].copy_(parameter[expert_id])
        # GENESIS REFERENCE (2026-08-23, supersedes the rejected I4 note that
        # lived here). The I4 attempt failed for two stacked reasons, both
        # now fixed: (a) same-seed torch.Generators produce different
        # streams on CPU vs CUDA, so the owner could not reproduce a
        # member's genesis row -- generation is now pinned to CPU
        # generators in _genesis_cpu_factors, making the packed row
        # bit-identical on every device; (b) the owner held no anchor for a
        # never-consumed composer and reconstructed `0 + delta`, losing the
        # A term -- the owner now SYNTHESIZES the genesis anchor from the
        # same shared function when a delta arrives with the genesis
        # sentinel (anchor_sequence == -2, epoch carried on the manifest).
        # The first capture after any reset therefore ships a DELTA (zero,
        # at genesis) and the fresh-start bf16 census never crosses the
        # wire. Both inits commit genesis: anchored_balanced synthesis is
        # exact via the shared CPU seeding function (gauge included).
        if True:
            # T8: a head restarted before its first capture never logs a
            # "first fold" event from the pre-reset head (the reference
            # pack below goes through the capture hook).
            _pending_first = getattr(self, "ga_pending_first_fold", None)
            if _pending_first:
                for expert_id in expert_ids:
                    _pending_first.discard(int(expert_id))
                    self.ga_ref_us.pop(int(expert_id), None)
            self._ensure_factor_wire_reference()
            for expert_id in expert_ids:
                packed = self.pack_factor_rows([expert_id])[0]
                self.factor_wire_reference[expert_id].copy_(
                    packed.detach().reshape(-1).to(
                        device="cpu", dtype=torch.bfloat16
                    )
                )
                self.factor_wire_reference_valid[expert_id] = True
                self.factor_wire_reference_sequence[expert_id] = (
                    GENESIS_ANCHOR_SEQUENCE
                )
                self.factor_wire_reference_epoch[expert_id] = int(
                    self.epochs[expert_id]
                )
        # T8: a gradient-aligned reseed replaces this seeded head's A once its
        # sample lands (the same hook at genesis and at every restart). The
        # seed row STAYS the genesis wire reference: B is zero on the aligned
        # head, so the owner's synthesized anchor product is exact and the
        # first capture ships the ordinary genesis-anchored delta (no
        # absolute row, byte accounting as legacy). No-op unless the live
        # reseed mode is "ga".
        self._ga_arm(expert_ids)
        # Resets rewrite counts and factors atomically; an armed capture pin
        # must follow, or a same-boundary capture reads pre-reset counts.
        self.sync_capture_count_pin(expert_ids)
        self._anchor_box_member_counts(expert_ids)

    @torch.no_grad()
    def observe_assignments(self, local_expert_ids: torch.Tensor) -> None:
        # torch.bincount performs a host interaction while sizing its CUDA
        # output, which prevents whole-microbatch CUDA graph capture. Routed
        # IDs have a fixed cardinality, so a static scatter is equivalent and
        # remains entirely on device.
        flat_ids = local_expert_ids.reshape(-1)
        counts = torch.zeros_like(self.assignment_counts)
        counts.scatter_add_(
            0,
            flat_ids,
            torch.ones_like(flat_ids, dtype=counts.dtype),
        )
        self.assignment_counts.add_(counts)
        self.step_assignment_counts.add_(counts)
        self.total_assignment_counts.add_(counts)

    @torch.no_grad()
    def zero_step_assignments(self) -> None:
        self.step_assignment_counts.zero_()

    @torch.no_grad()
    def accumulate_base_decay(self, scheduled_lr: float) -> None:
        if self.config.base_weight_decay == 0.0:
            return
        factor = 1.0 - float(scheduled_lr) * float(self.config.base_weight_decay)
        if factor <= 0.0:
            raise RuntimeError("federated ReLoRA base weight decay became non-positive")
        self.decay_products.mul_(factor)

    def due_experts(self, completed_step: int) -> list[int]:
        """Experts whose capture is due at ``completed_step``, ascending.

        R37 A2 (2026-09-21): the scan is vectorised. The pre-A2 body below
        (`_due_experts_legacy`, kept verbatim as the kill switch and as the
        differential test's reference) walked every expert in Python and
        read `frozen_experts[e]` one element at a time -- on a CUDA box that
        is a BLOCKING device-to-host copy per expert per poll, E*layers of
        them (measured as the bulk of `capture_build_ms` = 380 ms/step on
        the owner), and in token mode it rebuilt `stage_schedule()` per
        expert on top. The fast path does one host read per layer and only
        when something can be due; the returned list is identical, including
        its order. MESH_FEDERATED_RELORA_CAPTURE_FAST_SCAN=0 restores the
        legacy scan.
        """
        completed_step = int(completed_step)
        if _capture_fast_scan():
            return _due_experts_fast(self, completed_step)
        return _due_experts_legacy(self, completed_step)

    @torch.no_grad()
    def mark_fold_tokens(self, expert_ids) -> None:
        """Token-keyed cadence accounting: pin the keys' evidence-token
        marks at the current lifetime assignment totals (the capture anchor
        on the async lane, the fold on the sync path). Device op, no sync."""
        ids = [int(expert_id) for expert_id in expert_ids]
        if not ids:
            return
        marks = self.fold_token_marks
        index = torch.tensor(ids, dtype=torch.long, device=marks.device)
        marks.index_copy_(
            0,
            index,
            self.total_assignment_counts.index_select(0, index).to(
                device=marks.device, dtype=marks.dtype
            ),
        )

    @torch.no_grad()
    def fold_evidence_tokens(self) -> torch.Tensor:
        """Per-expert assignment tokens on this box since the key's last
        evidence-token mark (device tensor; the caller decides when to sync)."""
        marks = self.fold_token_marks
        return self.total_assignment_counts.to(device=marks.device, dtype=marks.dtype) - marks

    # ---- orphan freeze (USER 2026-09-12) -------------------------------------
    @torch.no_grad()
    def freeze_experts(self, expert_ids, *, completed_step: int) -> list[int]:
        """Freeze orphaned experts: the head contributes nothing (B zero), the
        anchors re-root at that zero head (a later capture never ships the
        discarded drift as a negative delta), the head generation bumps, no
        capture is ever due, and the optimizer skips the rows. Returns the
        ids newly frozen (already-frozen ids are no-ops)."""
        newly: list[int] = []
        for expert_id in expert_ids:
            eid = int(expert_id)
            if bool(self.frozen_experts[eid]):
                continue
            for _factor_a, factor_b in self.factor_pairs:
                factor_b[eid].zero_()
            for anchor, parameter in zip(self.anchors, self.parameters, strict=True):
                anchor[eid].copy_(parameter[eid])
            self.bump_head_generations([eid])
            self.frozen_experts[eid] = True
            self.next_fold_steps[eid] = FROZEN_FOLD_SENTINEL
            newly.append(eid)
        if newly:
            self.ga_cancel(newly)
        return newly

    @torch.no_grad()
    def unfreeze_experts(self, expert_ids, *, completed_step: int) -> list[int]:
        """Re-enable experts whose block got an adopter: capture becomes due
        one cadence out; the head relearns from zero exactly like after a
        ReLoRA restart (the adopter's first keyframe re-seeds it anyway)."""
        freed: list[int] = []
        for expert_id in expert_ids:
            eid = int(expert_id)
            if not bool(self.frozen_experts[eid]) or bool(self.quarantined_experts[eid]):
                continue
            self.frozen_experts[eid] = False
            self.next_fold_steps[eid] = int(completed_step) + self.fold_cadence(int(completed_step))
            freed.append(eid)
        self.mark_fold_tokens(freed)
        return freed

    @torch.no_grad()
    def apply_frozen_mask(self, *, frozen_count: int | None = None) -> int:
        """Top of every adapter optimizer step: frozen rows lose their routing
        credit (both optimizer paths derive their active set from it) and
        their gradient, so nothing moves them; the B factors are re-zeroed so
        the head contributes EXACTLY nothing even if an asynchronous writer
        (an install-driven ReLoRA restart, a late fold result) touched the
        row since the freeze. Returns the frozen count.

        r37 A5: ``frozen_count`` is this layer's ``frozen_experts.sum()``, already on the
        host because the optimizer read the WHOLE lane's counts in one stacked transfer.
        `sum() == 0` is exactly `not any()`, and the count is exactly what the legacy
        `int(mask.sum().item())` returned, so the behaviour is unchanged -- what goes away
        is one or two device synchronizations PER LAYER, per step."""
        if frozen_count is None:
            # Legacy: two device reads per layer per step (`any()`, then `sum()`).
            if not bool(self.frozen_experts.any()):
                return 0
        elif int(frozen_count) <= 0:
            return 0
        mask = self.frozen_experts
        self.step_assignment_counts[mask] = 0
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.grad[mask] = 0
        for _factor_a, factor_b in self.factor_pairs:
            factor_b[mask] = 0
        if frozen_count is None:
            return int(mask.sum().item())
        return int(frozen_count)

    def fold_cadence(self, completed_step: int) -> int:
        cadence = int(self.config.fold_every)
        if (
            not self.config.fold_every_tokens
            and self.config.late_fold_every > 0
            and completed_step >= self.config.late_fold_start_step
        ):
            cadence = int(self.config.late_fold_every)
        # WP4 cadence in tokens: the sealed step cadence re-expressed at the
        # live accumulation count (no-op while cadence_accum_ref == 0).
        from mesh.runtime.fold_cadence import stage_schedule
        return stage_schedule(self.config, getattr(self, "cadence_accum_now", 0), base_steps=cadence)["cadence_steps"]

    def schedule_next_fold(self, expert_id: int, completed_step: int) -> None:
        _prev_last = int(self.last_fold_steps[expert_id])
        self.last_fold_steps[expert_id] = int(completed_step)
        if self.config.fold_every_tokens:
            from mesh.runtime.fold_cadence import fleet_clock
            clock = fleet_clock(self)
            _had_capture = int(expert_id) in clock.captured
            _prev_capture = clock.captured.get(int(expert_id))
            clock.captured.setdefault(int(expert_id), clock.tokens)
            try:
                self.mark_fold_tokens([expert_id])
            except BaseException:
                # r33 round 20: transactional -- a failed token mark (allocation / device work)
                # leaves no partial schedule write behind, so a replay sees the pre-attempt state
                self.last_fold_steps[expert_id] = _prev_last
                if _had_capture:
                    clock.captured[int(expert_id)] = _prev_capture
                else:
                    clock.captured.pop(int(expert_id), None)
                raise
            return
        proposed = next_capture_step(self, expert_id, completed_step)
        current = int(self.next_fold_steps[expert_id])
        if int(completed_step) < current < proposed:
            # capture-anchored schedule already set for this round; anchoring
            # here (activation) would add the whole pipeline latency to every
            # key's effective fold interval (measured 59-step cycles against
            # fold_every=32). If the pipeline is slower than the cadence the
            # capture-time schedule is already in the past and we fall through.
            return
        self.next_fold_steps[expert_id] = proposed
        # No capture anchored this window (sync path, or a pipeline slower
        # than the cadence): the fold is the evidence-token mark.
        try:
            self.mark_fold_tokens([expert_id])
        except BaseException:
            # r33 round 21: transactional on the step path too -- no partial schedule write survives
            self.next_fold_steps[expert_id] = current
            self.last_fold_steps[expert_id] = _prev_last
            raise

    def defer_fold(self, expert_id: int, completed_step: int) -> None:
        if self.config.fold_every_tokens:
            return
        self.next_fold_steps[expert_id] = (
            int(completed_step) + int(self.config.fold_probe_every)
        )

    def head_generation_view(self) -> torch.Tensor:
        """Per-expert head-write generation, bumped by every head reset.

        Consumers (async Tier-1) snapshot it at gather and compare at
        install: a correction computed against generation G must never be
        copied over a head that a coordinated restart or RESET_HEAD moved
        to G+1 in between -- that resurrects the dead generation (Review
        ae65 round-2, blocking #2).
        """
        generations = getattr(self, "_head_write_generations", None)
        if generations is None:
            generations = torch.zeros(self.n_experts, dtype=torch.int64)
            self._head_write_generations = generations
        return generations

    def bump_head_generations(self, expert_ids: list[int]) -> None:
        generations = self.head_generation_view()
        for expert_id in expert_ids:
            generations[int(expert_id)] += 1

    def snapshot_capture_counts(self) -> None:
        """Pin the count tensors captures read to the last model-safe boundary.

        The overlapped capture runs after this step's forward routed (counts
        already include it) but before this step's optimizer (factors do
        not). Reading live counts there binds step-N counts to step-(N-1)
        factors; on acknowledgment the count baseline advances past learning
        that was never captured, so a sparsely-routed expert's next delta
        ships with zero assignment credit while its anchor still advances
        (Review ae65 round-2, blocking #1). Call at the post-optimizer
        boundary; captures read the pinned pair, keeping (factors, counts)
        transactional. Never armed => captures read live tensors (the
        non-overlapped legacy path).
        """
        boundary = getattr(self, "_capture_counts_boundary", None)
        if boundary is None:
            self._capture_counts_boundary = (
                self.assignment_counts.detach().clone(),
                self.total_assignment_counts.detach().clone(),
            )
        else:
            boundary[0].copy_(self.assignment_counts)
            boundary[1].copy_(self.total_assignment_counts)

    def capture_count_sources(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(assignment_counts, total_assignment_counts) as captures see them."""
        boundary = getattr(self, "_capture_counts_boundary", None)
        if boundary is None:
            return self.assignment_counts, self.total_assignment_counts
        return boundary

    def note_box_member_step_counts(self, member_counts: torch.Tensor) -> None:
        """Accumulate one synced step's per-member step counts ((box_world, E),
        every member's row filled by the box all-reduce) into the lifetime
        box totals; (re)allocates when the box shape changes."""
        counts = member_counts.detach().to("cpu", torch.int64)
        totals = self.box_member_total_assignment_counts
        if totals is None or tuple(totals.shape) != tuple(counts.shape):
            totals = torch.zeros_like(counts)
            self.box_member_total_assignment_counts = totals
            self.box_member_anchor_total_assignment_counts = torch.zeros_like(counts)
        totals.add_(counts)

    def box_window_counts(self, expert_id: int) -> tuple[list[int], int] | None:
        """(per-member window counts since this rank's last anchor, box lifetime
        total) for one expert, or None before any synced step recorded them."""
        totals = self.box_member_total_assignment_counts
        anchors = self.box_member_anchor_total_assignment_counts
        if totals is None or anchors is None:
            return None
        column = int(expert_id)
        window = (totals[:, column] - anchors[:, column]).clamp_min(0)
        return [int(v) for v in window.tolist()], int(totals[:, column].sum().item())

    def _anchor_box_member_counts(self, expert_ids, member_totals=None) -> None:
        """Box twin of the local anchor-total update: the window restarts at
        this rank's anchor/ack/reset (a no-op before any synced step).

        ``member_totals`` (Review round 6 #2): the per-member cumulative totals
        the acked SNAPSHOT captured (one tuple per expert), so a delayed ACK
        advances the anchor to that captured boundary instead of erasing the
        window accumulated since -- exactly the local `snapshot_totals`
        contract. Never moves an anchor backwards. Without it (anchor_rows,
        reset_rows) the current totals become the baseline."""
        totals = self.box_member_total_assignment_counts
        anchors = self.box_member_anchor_total_assignment_counts
        if totals is None or anchors is None:
            return
        ids = [int(e) for e in expert_ids]
        if not ids:
            return
        index = torch.tensor(ids, dtype=torch.long)
        if member_totals is None:
            anchors[:, index] = totals[:, index]
            return
        for expert_id, captured in zip(ids, member_totals, strict=True):
            if captured is None or len(captured) != int(anchors.shape[0]):
                anchors[:, expert_id] = totals[:, expert_id]
                continue
            captured_t = torch.tensor([int(v) for v in captured], dtype=torch.int64)
            anchors[:, expert_id] = torch.maximum(anchors[:, expert_id], captured_t)

    def box_member_totals_at(self, expert_id: int) -> tuple[int, ...]:
        """The members' cumulative totals for one expert right now (stamped on
        every capture on a box-synced rank), () before any synced step."""
        totals = self.box_member_total_assignment_counts
        if totals is None:
            return ()
        return tuple(int(v) for v in totals[:, int(expert_id)].tolist())

    def sync_capture_count_pin(self, expert_ids: list[int]) -> None:
        """Re-pin specific experts after a boundary-side count mutation.

        Head resets (restart reseed, wrong-base repair, RESET_HEAD) rewrite
        counts and factors ATOMICALLY on the training thread; a capture
        after the reset must see the reset counts, not the pre-reset pin
        (Review ae65 r3 #1: pump captures after a mid-pump restart).
        No-op when the pin is not armed.
        """
        boundary = getattr(self, "_capture_counts_boundary", None)
        if boundary is None or not expert_ids:
            return
        ids = torch.tensor(
            expert_ids, dtype=torch.long, device=self.assignment_counts.device
        )
        boundary[0].index_copy_(
            0, ids, self.assignment_counts.index_select(0, ids)
        )
        boundary[1].index_copy_(
            0, ids, self.total_assignment_counts.index_select(0, ids)
        )

    def packed_factor_width(self) -> int:
        up_width = self.rank * self.d_in + self.inter * self.rank
        down_width = self.rank * self.inter + self.d_in * self.rank
        return up_width * (2 if self.has_gate else 1) + down_width

    def pack_factor_rows(self, expert_ids: list[int]) -> torch.Tensor:
        if not expert_ids:
            return torch.empty(0, dtype=self.a_up.dtype, device=self.a_up.device)
        if getattr(self, "ga_pending_first_fold", None):
            # T8 telemetry: the first capture of an aligned head.
            self.ga_note_capture(expert_ids)
        ids = torch.tensor(expert_ids, dtype=torch.long, device=self.a_up.device)
        rows = []
        for tensor in self.parameters:
            rows.append(tensor.index_select(0, ids).reshape(len(expert_ids), -1))
        return torch.cat(rows, dim=1).contiguous()

    def unpack_factor_rows(
        self, payload: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        width = self.packed_factor_width()
        if payload.ndim != 2 or payload.shape[1] != width:
            raise ValueError(
                f"adapter payload must be [n,{width}], got {tuple(payload.shape)}"
            )
        parts: list[torch.Tensor] = []
        offset = 0
        for projection in self.projection_names:
            in_features = self.inter if projection == "down" else self.d_in
            out_features = self.d_in if projection == "down" else self.inter
            a_end = offset + self.rank * in_features
            b_end = a_end + out_features * self.rank
            parts.append(
                payload[:, offset:a_end].reshape(-1, self.rank, in_features)
            )
            parts.append(
                payload[:, a_end:b_end].reshape(-1, out_features, self.rank)
            )
            offset = b_end
        if offset != width:
            raise RuntimeError("federated ReLoRA factor payload was not consumed exactly")
        return tuple(parts)

    def factor_wire_residual_rows(self, expert_ids: list[int]) -> torch.Tensor:
        if not expert_ids:
            return torch.empty(
                0,
                self.packed_factor_width(),
                dtype=torch.bfloat16,
                device="cpu",
            )
        if self.factor_wire_residual is None:
            # CPU slab: the lossless reference already lives on host.
            # A dense GPU [E, packed] bank is 0.66 GiB of HBM that the
            # encode path (prepared-evidence device=cpu) immediately D2Hs.
            self.factor_wire_residual = torch.zeros(
                self.n_experts,
                self.packed_factor_width(),
                dtype=torch.bfloat16,
                device="cpu",
            )
        ids = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        return self.factor_wire_residual.index_select(0, ids)

    @torch.no_grad()
    def store_factor_wire_residual_rows(
        self, expert_ids: list[int], values: torch.Tensor
    ) -> None:
        if not expert_ids:
            return
        if self.factor_wire_residual is None:
            self.factor_wire_residual = torch.zeros(
                self.n_experts,
                self.packed_factor_width(),
                dtype=torch.bfloat16,
                device="cpu",
            )
        ids = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        self.factor_wire_residual.index_copy_(
            0,
            ids,
            values.to(
                device=self.factor_wire_residual.device,
                dtype=self.factor_wire_residual.dtype,
            ),
        )

    def _ensure_factor_wire_reference(self) -> None:
        # `reset_rows` runs during __init__ (line ~641) BEFORE the reference
        # attributes are declared (~722); the genesis-reference commit calls
        # this from there. getattr keeps that ordering safe.
        if getattr(self, "factor_wire_reference", None) is None:
            self.factor_wire_reference = torch.zeros(
                self.n_experts,
                self.packed_factor_width(),
                dtype=torch.bfloat16,
                device="cpu",
            )
            self.factor_wire_reference_valid = torch.zeros(
                self.n_experts, dtype=torch.bool, device="cpu"
            )
            self.factor_wire_reference_sequence = torch.full(
                (self.n_experts,), -1, dtype=torch.int64, device="cpu"
            )
        if getattr(self, "factor_wire_reference_epoch", None) is None:
            # Epoch the (genesis) reference was seeded at: the owner
            # synthesizes the matching anchor from this value, carried on
            # the wire manifest for genesis-anchored deltas. Backfilled
            # idempotently so pre-existing reference tensors (restored
            # checkpoints, earlier ensure calls) gain it too.
            self.factor_wire_reference_epoch = torch.full(
                (self.n_experts,), -1, dtype=torch.int64, device="cpu"
            )

    def factor_wire_reference_epoch_of(self, expert_id: int) -> int:
        if getattr(self, "factor_wire_reference_epoch", None) is None:
            return -1
        return int(self.factor_wire_reference_epoch[expert_id])

    @torch.no_grad()
    def factor_wire_reference_state(
        self, expert_id: int
    ) -> tuple[torch.Tensor | None, int]:
        """Return (reference row on CPU, its consumed sequence) or (None, -1)."""
        if getattr(self, "factor_wire_reference", None) is None or not bool(
            self.factor_wire_reference_valid[expert_id]
        ):
            return None, -1
        return (
            self.factor_wire_reference[expert_id],
            int(self.factor_wire_reference_sequence[expert_id]),
        )

    @torch.no_grad()
    def commit_factor_wire_reference(
        self, expert_id: int, row: torch.Tensor, sequence: int
    ) -> None:
        """Set the reference to a consumed ABSOLUTE wire row (bootstrap/resync)."""
        self._ensure_factor_wire_reference()
        self.factor_wire_reference[expert_id].copy_(
            row.detach().reshape(-1).to(device="cpu", dtype=torch.bfloat16)
        )
        self.factor_wire_reference_valid[expert_id] = True
        self.factor_wire_reference_sequence[expert_id] = int(sequence)
        # Consumed references are sequence-anchored, never genesis.
        self.factor_wire_reference_epoch[expert_id] = -1

    @torch.no_grad()
    def advance_factor_wire_reference(
        self, expert_id: int, reconstructed_delta: torch.Tensor, sequence: int
    ) -> None:
        """Advance by a consumed dequantized DELTA, mirroring the owner anchor.

        fp32 add then bf16 round, the same arithmetic the owner uses to store
        its anchor row, so the two references never drift apart.
        """
        if self.factor_wire_reference is None or not bool(
            self.factor_wire_reference_valid[expert_id]
        ):
            raise RuntimeError(
                "cannot advance a factor wire reference that was never committed"
            )
        updated = (
            self.factor_wire_reference[expert_id].float()
            + reconstructed_delta.detach().reshape(-1).float().cpu()
        ).to(torch.bfloat16)
        self.factor_wire_reference[expert_id].copy_(updated)
        self.factor_wire_reference_sequence[expert_id] = int(sequence)
        self.factor_wire_reference_epoch[expert_id] = -1

    @torch.no_grad()
    def invalidate_factor_wire_reference(self, expert_ids: list[int]) -> None:
        # reset_rows runs during __init__, before these attributes exist.
        if getattr(self, "factor_wire_reference_valid", None) is None or (
            not expert_ids
        ):
            return
        for expert_id in expert_ids:
            self.factor_wire_reference_valid[expert_id] = False
            self.factor_wire_reference_sequence[expert_id] = -1

    def state_dict(self) -> dict[str, object]:
        from mesh.runtime.fold_cadence import fleet_clock
        payload: dict[str, object] = {
            **({"row_scale_format": 1, "scale_rows": self.scale_rows} if self.scale_rows else {}),
            "fleet_fold_clock": fleet_clock(self).state_dict(),
            "expert_activation": self.state.expert_activation,
            "assignment_counts": self.assignment_counts.detach().cpu(),
            "total_assignment_counts": self.total_assignment_counts.detach().cpu(),
            "anchor_total_assignment_counts": (
                self.anchor_total_assignment_counts.detach().cpu()
            ),
            "box_member_total_assignment_counts": (
                None
                if self.box_member_total_assignment_counts is None
                else self.box_member_total_assignment_counts.clone()
            ),
            "box_member_anchor_total_assignment_counts": (
                None
                if self.box_member_anchor_total_assignment_counts is None
                else self.box_member_anchor_total_assignment_counts.clone()
            ),
            "epochs": self.epochs.clone(),
            "head_epochs": self.head_epochs.clone(),
            "last_fold_steps": self.last_fold_steps.clone(),
            "next_fold_steps": self.next_fold_steps.clone(),
            "frozen_experts": self.frozen_experts.detach().cpu().clone(),
            "quarantined_experts": self.quarantined_experts.detach().cpu().clone(),
            "decay_products": self.decay_products.clone(),
            "base_versions": self.base_versions.clone(),
            "scale_versions": self.scale_versions.clone(),
            "quant_alpha_up": self.state.a_up.detach().cpu(),
            "quant_alpha_dn": self.state.a_dn.detach().cpu(),
            # Armed anchor-generation resets must survive a checkpoint
            # (round-5 #1): the owner's stored factor anchor is durable on
            # ITS side, so a resume that forgets this flag ships the first
            # post-resume row WITHOUT anchor_reset and the stale anchor
            # subtraction returns.
            "pending_anchor_resync": sorted(
                int(expert_id)
                for expert_id in getattr(self, "pending_anchor_resync", ())
            ),
            # Incomplete-reset quarantine must survive a resume: a restored
            # partially-reset head shipping as a marked fresh-generation
            # absolute is Review ae65 r9 #3.
            "reset_incomplete": sorted(
                int(expert_id)
                for expert_id in getattr(self, "reset_incomplete", ())
            ),
            # The live counter must survive a resume (Review ae65 r10 #3):
            # a reset counter reuses generations, causing redundant zeroing
            # or false duplicate recognition against the owner's ledger.
            "head_write_generations": self.head_generation_view().clone(),
        }
        for name, parameter in zip(self.factor_names, self.parameters, strict=True):
            payload[name] = parameter.detach().cpu()
        for name, anchor in zip(self.factor_names, self.anchors, strict=True):
            payload[f"anchor_{name}"] = anchor.detach().cpu()
        if self.state.a_gate is not None:
            payload["quant_alpha_gate"] = self.state.a_gate.detach().cpu()
        if self.factor_wire_residual is not None:
            payload["factor_wire_residual"] = self.factor_wire_residual.detach().cpu()
        # The delta-wire REFERENCE must survive resume (2026-08-23, I4). It
        # was never checkpointed; resume was safe only because valid=False
        # forced an absolute. With a genesis reference that is no longer
        # true: a missing reference on resume would make the first delta a
        # silent wrong-anchor row. Persist all three tensors together.
        if getattr(self, "factor_wire_reference", None) is not None:
            payload["factor_wire_reference"] = self.factor_wire_reference.detach().cpu()
            payload["factor_wire_reference_valid"] = (
                self.factor_wire_reference_valid.detach().cpu()
            )
            payload["factor_wire_reference_sequence"] = (
                self.factor_wire_reference_sequence.detach().cpu()
            )
            payload["factor_wire_reference_epoch"] = (
                self.factor_wire_reference_epoch.detach().cpu()
            )
        for name, factor in zip(
            self.carry_factor_names,
            self.carry_factors,
            strict=True,
        ):
            payload[name] = factor.detach().cpu()
        return payload

    @torch.no_grad()
    def load_state_dict(self, payload: dict[str, object]) -> None:
        saved_rows = tuple(payload['scale_rows']) if payload.get('row_scale_format') == 1 else None
        if saved_rows != self.scale_rows:
            raise ValueError('checkpoint row-scale format differs from the sealed runtime')
        checkpoint_activation = payload.get("expert_activation", "relu2")
        if checkpoint_activation != self.state.expert_activation:
            raise RuntimeError("federated ReLoRA expert activation mismatch")
        # PREFLIGHT (Review r12 / Review r13): every fallible validation runs
        # BEFORE the first tensor copy -- raising midway leaves a torn
        # in-memory runtime if the caller catches.
        _hwg_raw = payload.get("head_write_generations")
        if _hwg_raw is None:
            raise ValueError(
                "runtime checkpoint predates the reset-generation protocol "
                "(missing head_write_generations); cold-start the "
                "generation instead of resuming"
            )
        if not isinstance(_hwg_raw, torch.Tensor) or tuple(
            _hwg_raw.shape
        ) != (self.n_experts,):
            raise ValueError(
                "checkpoint head_write_generations must be a "
                f"({self.n_experts},) tensor, got "
                f"{type(_hwg_raw).__name__} "
                f"{tuple(getattr(_hwg_raw, 'shape', ()))}"
            )
        _hwg_float = _hwg_raw.detach().cpu().float()
        if (
            not bool(torch.isfinite(_hwg_float).all())
            or bool((_hwg_float < 0).any())
            or not bool((_hwg_float == _hwg_float.round()).all())
        ):
            # Rollback/reuse would collide with the owner's equality-based
            # duplicate ledger, misclassifying a genuine reset as already
            # zeroed (Review r13 #1).
            raise ValueError(
                "checkpoint head_write_generations must be non-negative "
                "integers"
            )
        _hwg_validated = _hwg_raw.detach().cpu().to(torch.int64)
        for _name in ("quant_alpha_up", "quant_alpha_dn", "quant_alpha_gate"):
            _value = payload.get(_name)
            if _value is None:
                continue
            _value = _value.float()
            if not bool(torch.isfinite(_value).all()) or bool(
                (_value <= 0).any()
            ):
                raise ValueError(
                    f"checkpoint {_name} contains non-positive or "
                    "non-finite quant scales; refusing to restore a "
                    "poisoned expert bank"
                )
        for name in self.factor_names:
            target = getattr(self, name)
            target.copy_(payload[name].to(device=target.device, dtype=target.dtype))
        for name, target in zip(self.factor_names, self.anchors, strict=True):
            source = payload[f"anchor_{name}"]
            target.copy_(source.to(device=target.device, dtype=target.dtype))
        self.assignment_counts.copy_(
            payload["assignment_counts"].to(self.assignment_counts.device)
        )
        self.total_assignment_counts.copy_(
            payload["total_assignment_counts"].to(self.total_assignment_counts.device)
        )
        saved_anchor_totals = payload.get("anchor_total_assignment_counts")
        if saved_anchor_totals is None:
            saved_anchor_totals = (
                payload["total_assignment_counts"] - payload["assignment_counts"]
            ).clamp_min(0)
        self.anchor_total_assignment_counts.copy_(
            saved_anchor_totals.to(self.anchor_total_assignment_counts.device)
        )
        _box_totals = payload.get("box_member_total_assignment_counts")
        _box_anchors = payload.get("box_member_anchor_total_assignment_counts")
        if (
            _box_totals is not None
            and _box_anchors is not None
            and tuple(_box_totals.shape) == tuple(_box_anchors.shape)
        ):
            self.box_member_total_assignment_counts = _box_totals.to("cpu", torch.int64).clone()
            self.box_member_anchor_total_assignment_counts = _box_anchors.to(
                "cpu", torch.int64
            ).clone()
        else:
            self.box_member_total_assignment_counts = None
            self.box_member_anchor_total_assignment_counts = None
        self.epochs.copy_(payload["epochs"])
        # older checkpoints carry no head identity: fall back to the epoch
        # counter (the box sync re-establishes identity by resync anyway)
        self.head_epochs.copy_(payload.get("head_epochs", payload["epochs"]))
        self.last_fold_steps.copy_(payload["last_fold_steps"])
        self.next_fold_steps.copy_(payload["next_fold_steps"])
        if payload.get("fleet_fold_clock") is not None:
            from mesh.runtime.fold_cadence import fleet_clock
            fleet_clock(self).restore(payload["fleet_fold_clock"])
        _quarantined = payload.get("quarantined_experts")
        if isinstance(_quarantined, torch.Tensor):
            self.quarantined_experts.copy_(_quarantined.to(self.quarantined_experts.device))
        else:
            self.quarantined_experts.zero_()
        _frozen = payload.get("frozen_experts")
        if _frozen is not None:
            self.frozen_experts.copy_(_frozen.to(self.frozen_experts.device))
        self.decay_products.copy_(payload["decay_products"])
        self.base_versions.copy_(payload.get("base_versions", self.base_versions))
        self.scale_versions.copy_(payload.get("scale_versions", self.scale_versions))
        _ref = payload.get("factor_wire_reference")
        if _ref is not None:
            self._ensure_factor_wire_reference()
            self.factor_wire_reference.copy_(_ref.to(torch.bfloat16))
            self.factor_wire_reference_valid.copy_(
                payload["factor_wire_reference_valid"].to(torch.bool)
            )
            self.factor_wire_reference_sequence.copy_(
                payload["factor_wire_reference_sequence"].to(torch.int64)
            )
            _ref_epoch = payload.get("factor_wire_reference_epoch")
            if _ref_epoch is not None:
                self.factor_wire_reference_epoch.copy_(
                    _ref_epoch.to(torch.int64)
                )
            else:
                # Pre-genesis checkpoint: references (if any) are consumed-
                # sequence anchored, epoch never read for them.
                self.factor_wire_reference_epoch.fill_(-1)
            # FAIL SAFE: a genesis-marked reference (sequence -2) without a
            # seed epoch cannot be encoded (manifest validation requires
            # epoch >= 0 with the -2 sentinel) -- a capture would crash at
            # encode. Invalidate such rows; the next capture resyncs with a
            # lossless absolute exactly like the pre-genesis flow.
            _genesis_no_epoch = (
                (self.factor_wire_reference_sequence == -2)
                & (self.factor_wire_reference_epoch < 0)
            )
            if bool(_genesis_no_epoch.any()):
                self.invalidate_factor_wire_reference(
                    [int(i) for i in torch.nonzero(_genesis_no_epoch).flatten()]
                )
        elif os.environ.get("MESH_FEDERATED_RELORA_GENESIS_REFERENCE", "1") == "1":
            # FAIL CLOSED (Review review): a checkpoint without the reference
            # under I4 must not silently re-genesis; the next capture resyncs
            # with an absolute exactly as before.
            if getattr(self, "factor_wire_reference", None) is not None:
                self.factor_wire_reference_valid.zero_()
        factor_wire_residual = payload.get("factor_wire_residual")
        if factor_wire_residual is not None:
            self.factor_wire_residual = factor_wire_residual.to(
                device="cpu", dtype=torch.bfloat16
            )
        elif self.config.factor_wire_format == "hq4":
            self.factor_wire_residual = None
        for name, target in zip(
            self.carry_factor_names,
            self.carry_factors,
            strict=True,
        ):
            source = payload.get(name)
            if source is None:
                target.zero_()
            else:
                target.copy_(source.to(device=target.device, dtype=target.dtype))
        # T8: the restored heads replace the seeded genesis this process armed
        # in __init__; a pending alignment would overwrite them with a fresh
        # aligned head. Not checkpointed by design (a row mid-sample at save
        # time simply keeps its restored head).
        self.ga_cancel()
        self.pending_anchor_resync = {
            int(expert_id)
            for expert_id in payload.get("pending_anchor_resync", ())
        }
        self.reset_incomplete = {
            int(expert_id)
            for expert_id in payload.get("reset_incomplete", ())
        }
        # Validated in the preflight; commit the copies here.
        self.head_generation_view().copy_(_hwg_validated)
        if "quant_alpha_up" in payload:
            # Positivity/finiteness validated in the preflight (ae65
            # postmortem, Review D + r13 ordering).
            self.state.a_up.copy_(
                payload["quant_alpha_up"].to(
                    device=self.state.a_up.device, dtype=self.state.a_up.dtype
                )
            )
            self.state.a_dn.copy_(
                payload["quant_alpha_dn"].to(
                    device=self.state.a_dn.device, dtype=self.state.a_dn.dtype
                )
            )
            if self.state.a_gate is not None:
                self.state.a_gate.copy_(
                    payload["quant_alpha_gate"].to(
                        device=self.state.a_gate.device,
                        dtype=self.state.a_gate.dtype,
                    )
                )


def _direct_tile_map(
    offsets: torch.Tensor,
    counts: torch.Tensor,
    active_lids: torch.Tensor,
    total_rows: int,
):
    from mesh.model.triton_ternary_native import (
        build_group_tile_direct,
        grouped_tile_config,
    )

    return build_group_tile_direct(
        offsets,
        counts,
        active_lids,
        total_rows=total_rows,
        block_m=grouped_tile_config()[0],
    )


_T2_SKIPS: set[str] = set()


def _t2_grouped_linear(
    state,
    x: torch.Tensor,
    tile_map,
    *,
    projection: str,
    transposed: bool,
    alpha: torch.Tensor,
    output_features: int,
    precomputed_quant,
    input_column_scales,
    lora_live_coordinates,
    lora_anchor_coordinates,
    lora_second_live,
    lora_second_anchor,
    lora_scale: float,
    lora_transposed: bool,
    t2_next: dict | None = None,
):
    """Route one CUTLASS-path projection to the t2 register-expansion kernel
    (MESH_T2_GROUPED=1). Returns None (caller runs the staged CUTLASS path)
    whenever the configuration is outside what the kernel covers; the reason
    is logged once."""
    from mesh.model.t2_grouped import t2_enabled

    if not t2_enabled():
        return None
    from mesh.model.moe_offload import _sparse_fp4_wanted, _unpack_tile_map

    reason = None
    if precomputed_quant is None:
        reason = "no precomputed MXFP8 activation (fused coord/quant path not active)"
    elif _sparse_fp4_wanted():
        reason = "MESH_SPARSE_FP4=1"
    elif input_column_scales is not None:
        reason = "column scales not folded into the shared quantization"
    elif lora_live_coordinates is not None and lora_transposed:
        reason = "transposed second LoRA factor layout"
    elif lora_live_coordinates is not None and any(
        t is None or t.ndim != 2 or int(t.shape[1]) != 16 or not t.is_contiguous()
        for t in (lora_live_coordinates, lora_anchor_coordinates)
    ):
        reason = "LoRA coordinates are not contiguous [rows, 16] slabs"
    elif projection not in {"up", "down"}:
        reason = f"projection {projection!r}"
    elif int(output_features) % 128 or int(x.shape[-1]) % 128:
        reason = f"shape N={int(output_features)} K={int(x.shape[-1])}"
    _te, _tr0, _trr, launch_tiles, direct_map = _unpack_tile_map(tile_map)
    if reason is None and direct_map is None:
        reason = "tile map has no direct form"
    if reason is None:
        from mesh.model.triton_ternary_native import grouped_tile_config

        if grouped_tile_config()[0] != 64:
            reason = "MESH_GROUPED_BM != 64"
    if reason is not None:
        if reason not in _T2_SKIPS:
            _T2_SKIPS.add(reason)
            print(f"t2_grouped=skipped reason={reason} projection={projection} transposed={transposed}", flush=True)
        return None
    from mesh.model.t2_grouped import t2_grouped_gemm

    quantized, swizzled, quant_max_rows = precomputed_quant
    if int(quantized.shape[1]) != int(x.shape[-1]):
        raise ValueError("precomputed MXFP8 activation width does not match the projection input")
    lora = None
    if lora_live_coordinates is not None:
        lora = (lora_live_coordinates, lora_anchor_coordinates, lora_second_live, lora_second_anchor)
    row_scale = alpha if alpha.ndim == 2 else None
    scalar_alpha = alpha if alpha.ndim == 1 else None
    banks = getattr(state, "_ternary2_cache", None)
    bank = None
    if banks is not None and not getattr(state, "_ternary2_source_on_host", False):
        bank = banks[0] if projection == "up" else banks[1]
    if bank is None or not bank.is_cuda or not bank.is_contiguous():
        # Never build or move a bank here: host-source / compact-FP4 configurations keep the staged path.
        if "bank" not in _T2_SKIPS:
            _T2_SKIPS.add("bank")
            print("t2_grouped=skipped reason=no resident GPU 2-bit bank (prepare_ternary2_caches)", flush=True)
        return None
    next_kwargs = {}
    if (
        t2_next is not None
        and lora is not None
        and not transposed
        and projection == "up"
        and os.environ.get("MESH_T2_FUSED_NEXT_OPERAND", "1") == "1"
    ):
        first_live, first_anchor = t2_next["first_live"], t2_next["first_anchor"]
        n_out = int(output_features)
        if (
            first_live.dtype == torch.bfloat16
            and first_anchor.dtype == torch.bfloat16
            and tuple(first_live.shape[1:]) == (16, n_out)
            and n_out % 256 == 0
            and tuple(first_anchor.shape) == tuple(first_live.shape)
        ):
            from mesh.model.cutlass_grouped_expert import _safe_group_row_capacity

            rows = int(quantized.shape[0])
            groups = int(direct_map[0].numel())
            ragged = os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1"
            col_tiles = n_out // 128
            # The down projection's quantizer sizes its scale storage from the same capacity.
            next_capacity = _safe_group_row_capacity(
                int(t2_next["max_rows_per_group"]),
                int(os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")),
            )
            scale_bytes = (
                ((rows + 127) // 128 + groups) * col_tiles * 512
                if ragged
                else groups * (next_capacity // 128) * col_tiles * 512
            )
            next_kwargs = dict(next_first=(first_live, first_anchor), next_scale_bytes=scale_bytes)
    result = t2_grouped_gemm(
        quantized,
        swizzled,
        bank,
        bool(transposed),
        direct_map,
        int(launch_tiles),
        int(output_features),
        row_scale=row_scale,
        alpha=scalar_alpha,
        lora=lora,
        lora_scale=float(lora_scale),
        ragged=os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1",
        max_rows_per_group=int(quant_max_rows),
        **next_kwargs,
    )
    if next_kwargs:
        y, hq, hs, live, anchor = result
        t2_next["out"] = (hq, hs, live, anchor)
        return y
    return result


def _base_grouped_linear(
    state: OffloadedExpertState,
    x: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    tile_map,
    *,
    projection: str,
    transposed: bool,
    max_rows_per_group: int,
    prefetch_projection: tuple[str, bool] | None = None,
    activation_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: torch.Tensor | None = None,
    source_row_ids: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    lora_live_coordinates: torch.Tensor | None = None,
    lora_anchor_coordinates: torch.Tensor | None = None,
    lora_second_live: torch.Tensor | None = None,
    lora_second_anchor: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    lora_transposed: bool = False,
    precomputed_quant: tuple | None = None,
    quant_column_scaled: bool = False,
    t2_next: dict | None = None,
) -> torch.Tensor:
    """One exact packed ternary grouped projection with no weight gradient."""
    from mesh.model.moe_offload import (
        _cutlass_grouped_gemm,
        _sparse_fp4_blob_key,
        _unpack_tile_map,
        _use_cutlass_grouped_experts,
    )
    from mesh.model.triton_ternary_native import grouped_ternary_gemm

    active_lids = state.all_lids
    if projection not in {"up", "gate", "down"}:
        raise ValueError(f"unknown expert projection {projection!r}")
    if projection == "gate" and state.a_gate is None:
        raise ValueError("gate projection requested for a ReLU2 expert")
    alpha = (
        state.a_up
        if projection == "up"
        else state.a_gate
        if projection == "gate"
        else state.a_dn
    )
    output_features = (
        state.d_in
        if transposed and projection in {"up", "gate"}
        else state.inter
        if transposed
        else state.inter
        if projection in {"up", "gate"}
        else state.d_in
    )
    input_column_scales = None
    if alpha.ndim == 2 and transposed:
        # T2 row scales on a transposed (dgrad) projection: the forward
        # projection's output-row scales sit on this GEMM's contraction axis.
        # A shared quantization produced WITH these column scales (the fused
        # coordquant pass or the route-backward dY quantizer) is reused as is
        # (quant_column_scaled). Otherwise the production CUTLASS path folds
        # the scales into its MXFP8 quantizer (per-(expert, column) fp32
        # multiply before quantization, no temporaries) and the Triton
        # fallback pre-scales the base input in bounded chunks. Either way the
        # kernel sees unit alphas and the adapter coordinates stay unscaled.
        # Consumer-aware (T2 review r3 N1): the CUTLASS consumer only takes
        # `precomputed_quant`; a scaled `activation_quant` (the Triton per-row
        # fp8 format) would be dropped there and the wrapper would quantize
        # the UNSCALED input under unit alphas, so it never counts as reuse
        # on that path.
        cutlass_consumer = _use_cutlass_grouped_experts(state, active_lids)
        reuse = quant_column_scaled and (
            precomputed_quant is not None
            or (activation_quant is not None and not cutlass_consumer)
        )
        if not reuse:
            activation_quant = precomputed_quant = None
            if _use_cutlass_grouped_experts(state, active_lids):
                input_column_scales = alpha.contiguous()
            else:
                from mesh.model.row_scales import scale_grouped_input
                x = scale_grouped_input(x, alpha, offsets, counts, row_ids=source_row_ids,
                                        relu2=input_relu2, grad_gate=input_relu2_grad_gate)
                source_row_ids = None
                input_relu2 = False
                input_relu2_grad_gate = None
        alpha = torch.ones(alpha.shape[0], device=x.device, dtype=torch.float32)
    if _use_cutlass_grouped_experts(state, active_lids):
        if lora_live_coordinates is not None and not _cutlass_lora_epilogue():
            raise ValueError("CUTLASS grouped experts do not support a LoRA epilogue")
        cutlass_row_ids = source_row_ids
        if (
            source_row_ids is not None
            and os.environ.get(
                "MESH_FEDERATED_RELORA_CUTLASS_INDEXED_INPUT", "1"
            )
            != "1"
        ):
            x = x[source_row_ids].contiguous()
            if input_relu2_grad_gate is not None:
                input_relu2_grad_gate = input_relu2_grad_gate[
                    source_row_ids
                ].contiguous()
            cutlass_row_ids = None
        t2_result = _t2_grouped_linear(
            state,
            x,
            tile_map,
            projection=projection,
            transposed=transposed,
            alpha=alpha,
            output_features=output_features,
            precomputed_quant=precomputed_quant,
            input_column_scales=input_column_scales,
            lora_live_coordinates=lora_live_coordinates,
            lora_anchor_coordinates=lora_anchor_coordinates,
            lora_second_live=lora_second_live,
            lora_second_anchor=lora_second_anchor,
            lora_scale=lora_scale,
            lora_transposed=lora_transposed,
            t2_next=t2_next,
        )
        if t2_result is not None:
            return t2_result
        packed = state.cutlass_fp4_projection_stack(
            projection, transposed=transposed
        )
        if prefetch_projection is not None:
            next_projection, next_transposed = prefetch_projection
            state.prefetch_cutlass_fp4_projection(
                next_projection,
                transposed=next_transposed,
                avoid=packed,
            )
        return _cutlass_grouped_gemm(
            state,
            x.contiguous(),
            packed,
            alpha,
            offsets,
            counts,
            output_features=output_features,
            row_ids=cutlass_row_ids,
            relu2=input_relu2,
            relu2_grad_gate=input_relu2_grad_gate,
            max_rows_per_group=max_rows_per_group,
            lora_live_coordinates=lora_live_coordinates,
            lora_anchor_coordinates=lora_anchor_coordinates,
            lora_second_live=lora_second_live,
            lora_second_anchor=lora_second_anchor,
            lora_scale=lora_scale,
            lora_transposed=lora_transposed,
            precomputed_quant=precomputed_quant,
            sparse_blob_key=_sparse_fp4_blob_key(
                projection, transposed=transposed
            ),
            input_column_scales=input_column_scales,
        )
    if precomputed_quant is not None:
        raise ValueError(
            "precomputed MXFP8 activations require the CUTLASS grouped path"
        )

    te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
    weight_format = os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
    activation_format = os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8")
    packed = None
    source = None
    if weight_format == "fp8_fp4":
        packed = state.fp4_projection_stack(projection, transposed=transposed)
        if not state.has_compact_fp4_source:
            source = state.ternary_projection_stack(
                projection, transposed=transposed
            )
    elif weight_format == "fp8_fp4_2bit":
        packed = state.ternary2_projection_stack(projection)
        if not state.has_compact_fp4_source:
            source = state.ternary_projection_stack(
                projection, transposed=transposed
            )
    else:
        source = state.ternary_projection_stack(
            projection, transposed=transposed
        )
    assert alpha is not None
    return grouped_ternary_gemm(
        x.contiguous(),
        source,
        alpha,
        te,
        tr0,
        trr,
        ntiles,
        zero_fill=False,
        direct_map=direct_map,
        xq=activation_quant[0] if activation_quant is not None else None,
        xs=activation_quant[1] if activation_quant is not None else None,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
        weight_format=weight_format,
        activation_format=activation_format,
        packed_weights=packed,
        packed_weights_transposed=transposed
        and (weight_format == "fp8_fp4_2bit" or state.fp4_single_cache),
        output=output,
        lora_live_coordinates=lora_live_coordinates,
        lora_anchor_coordinates=lora_anchor_coordinates,
        lora_second_live=lora_second_live,
        lora_second_anchor=lora_second_anchor,
        lora_scale=lora_scale,
        lora_transposed=lora_transposed,
    )


def _lora_grouped_linear(
    x: torch.Tensor,
    weights: torch.Tensor,
    tile_map,
    *,
    transposed: bool = False,
    input_relu2: bool = False,
    input_relu2_grad_gate: torch.Tensor | None = None,
    source_row_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    from mesh.model.moe_offload import _unpack_tile_map
    from mesh.model.triton_ternary_native import grouped_bf16_gemm

    if source_row_ids is not None:
        x = x[source_row_ids].contiguous()
        if input_relu2_grad_gate is not None:
            input_relu2_grad_gate = input_relu2_grad_gate[
                source_row_ids
            ].contiguous()
    te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
    return grouped_bf16_gemm(
        x.contiguous(),
        weights.contiguous(),
        te,
        tr0,
        trr,
        ntiles,
        direct_map=direct_map,
        weight_transposed=transposed,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
    )


_LORA_EPILOGUE_ANNOUNCED = False


def _cutlass_lora_epilogue() -> bool:
    """Fuse the anchored rank-R correction into the CUTLASS grouped epilogue.

    Default OFF. When off, every path below is byte-for-byte the stock
    two-pass sequence (stock CUTLASS grouped GEMM, then the Triton
    ``grouped_bf16_product_difference`` reduce seeded with the base result).
    """
    return os.environ.get("MESH_FEDERATED_RELORA_LORA_EPILOGUE", "0") == "1"


def _relora_fuse_relu2_forward_inputs(*, has_gate: bool) -> bool:
    """Fuse ReLU2 into the down-projection GEMM unless sparse-FP4 needs it unfused."""
    from mesh.model.moe_offload import _sparse_fp4_wanted

    return (
        not has_gate
        and os.environ.get(
            "MESH_FEDERATED_RELORA_FUSE_RELU2_FORWARD_INPUTS",
            "0",
        )
        == "1"
        and not _sparse_fp4_wanted()
    )


def _lora_grouped_product_difference(
    x: torch.Tensor,
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    tile_map,
    *,
    transposed: bool = False,
    scale: float = 1.0,
    seed: torch.Tensor | None = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: torch.Tensor | None = None,
    source_row_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from mesh.model.moe_offload import _unpack_tile_map
    from mesh.model.triton_ternary_native import (
        grouped_bf16_product_difference,
    )

    te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
    return grouped_bf16_product_difference(
        x.contiguous(),
        factor_a,
        factor_b,
        anchor_a,
        anchor_b,
        te,
        tr0,
        trr,
        ntiles,
        direct_map=direct_map,
        transposed=transposed,
        scale=scale,
        seed=seed,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
    )


def _relora_grouped_projection(
    state: OffloadedExpertState,
    x: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    tile_map,
    factor_a: torch.Tensor,
    factor_b: torch.Tensor,
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    scale: float,
    *,
    projection: str,
    transposed: bool,
    max_rows_per_group: int,
    prefetch_projection: tuple[str, bool] | None = None,
    activation_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    input_relu2: bool = False,
    input_relu2_grad_gate: torch.Tensor | None = None,
    source_row_ids: torch.Tensor | None = None,
    activation_quant_column_scaled: bool = False,
    precomputed: tuple | None = None,
    row_column_scales=...,
    precomputed_consumed: list[bool] | None = None,
    t2_next: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose one exact projection and anchored LoRA update.

    The optimized path stores anchor coordinates in the first rank columns of
    the mandatory output allocation, then folds the rank update into the exact
    ternary GEMM epilogue. The fallback remains the arithmetic oracle.
    A supplied row_column_scales object is shared with precomputed quantization.
    precomputed_consumed reports acceptance so callers can discard fused wgrads
    whenever the projection takes a fallback.
    """
    from mesh.model.moe_offload import (
        _sparse_fp4_wanted,
        _unpack_tile_map,
        _use_cutlass_grouped_experts,
    )

    runtime = getattr(state, "federated_relora", None)
    carry_free = runtime is None or not runtime.canonical_carry_enabled
    # T2 row scales on a transposed projection: the forward projection's
    # per-output-row scale bank ([E, K] here) is folded into whichever single
    # quantization pass produces the base operand, so it is not re-quantized.
    _alpha_bank = state.a_up if projection in {"up", "gate"} else state.a_dn
    if row_column_scales is ...:
        row_column_scales = (
            _alpha_bank.contiguous()
            if transposed and _alpha_bank is not None and _alpha_bank.ndim == 2
            else None
        )
    if precomputed_consumed is not None:
        precomputed_consumed[:] = [False]
    cutlass_grouped = _use_cutlass_grouped_experts(state, state.all_lids)
    lora_epilogue = _cutlass_lora_epilogue() and cutlass_grouped and carry_free

    if cutlass_grouped and carry_free:
        # (A) The CUTLASS MXFP8 quantizer and the LoRA coordinate kernel stream
        # the same activation. On the compact layout one kernel serves both.
        # When (B) is also on, that one kernel's operand bytes, swizzled scales
        # AND coordinate slabs all feed a single fused-epilogue GEMM.
        from mesh.model.fused_coordquant import (
            fused_coord_quant_enabled,
            relora_fused_projection,
        )

        if fused_coord_quant_enabled() and not _sparse_fp4_wanted():
            fused_result = relora_fused_projection(
                state,
                x,
                offsets,
                counts,
                tile_map,
                factor_a,
                factor_b,
                anchor_a,
                anchor_b,
                scale,
                projection=projection,
                transposed=transposed,
                max_rows_per_group=max_rows_per_group,
                prefetch_projection=prefetch_projection,
                input_relu2=input_relu2,
                input_relu2_grad_gate=input_relu2_grad_gate,
                source_row_ids=source_row_ids,
                lora_epilogue=lora_epilogue,
                column_scales=row_column_scales,
                precomputed=precomputed,
                t2_next=t2_next,
            )
            if fused_result is not None:
                if precomputed_consumed is not None:
                    precomputed_consumed[:] = [precomputed is not None]
                return fused_result

    if lora_epilogue:
        from mesh.model.triton_ternary_native import (
            grouped_bf16_pair_coordinates,
        )

        global _LORA_EPILOGUE_ANNOUNCED
        if not _LORA_EPILOGUE_ANNOUNCED:
            _LORA_EPILOGUE_ANNOUNCED = True
            print(
                "[lora-epilogue] fused CUTLASS rank-R epilogue ACTIVE "
                f"(first call: projection={projection} transposed={transposed})",
                flush=True,
            )

        te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
        total_rows = (
            int(source_row_ids.numel())
            if source_row_ids is not None
            else int(x.shape[0])
        )
        first_live = factor_b if transposed else factor_a
        first_anchor = anchor_b if transposed else anchor_a
        second_live = factor_a if transposed else factor_b
        second_anchor = anchor_a if transposed else anchor_b
        rank = int(first_live.shape[2] if transposed else first_live.shape[1])
        anchor_coordinates = torch.empty(
            total_rows,
            rank,
            dtype=torch.bfloat16,
            device=x.device,
        )
        live_coordinates = grouped_bf16_pair_coordinates(
            x.contiguous(),
            first_live,
            first_anchor,
            te,
            tr0,
            trr,
            ntiles,
            direct_map=direct_map,
            transposed=transposed,
            anchor_storage=anchor_coordinates,
            input_relu2=input_relu2,
            input_relu2_grad_gate=input_relu2_grad_gate,
            source_row_ids=source_row_ids,
        )
        if transposed:
            # The transposed call site stores its second factor as [E, R, N].
            # Staging that layout into shared memory is a strided gather; the
            # pre-transposed [E, N, R] layout is bitwise identical and about
            # four times faster in the epilogue, so pay the transpose here.
            second_live = second_live.transpose(1, 2).contiguous()
            second_anchor = second_anchor.transpose(1, 2).contiguous()
        composed = _base_grouped_linear(
            state,
            x,
            offsets,
            counts,
            tile_map,
            projection=projection,
            transposed=transposed,
            max_rows_per_group=max_rows_per_group,
            prefetch_projection=prefetch_projection,
            activation_quant=activation_quant,
            quant_column_scaled=activation_quant_column_scaled,
            input_relu2=input_relu2,
            input_relu2_grad_gate=input_relu2_grad_gate,
            source_row_ids=source_row_ids,
            lora_live_coordinates=live_coordinates,
            lora_anchor_coordinates=anchor_coordinates,
            lora_second_live=second_live,
            lora_second_anchor=second_anchor,
            lora_scale=scale,
            lora_transposed=False,
        )
        return composed, live_coordinates

    fused = (
        os.environ.get("MESH_FEDERATED_RELORA_FUSED_BASE_LORA", "0")
        == "1"
        and os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8") == "fp8"
        and not _use_cutlass_grouped_experts(state, state.all_lids)
        and carry_free
    )
    if fused:
        from mesh.model.triton_ternary_native import (
            grouped_bf16_pair_coordinates,
        )

        coordinate_input = x
        derivative_gate = input_relu2_grad_gate
        if source_row_ids is not None:
            coordinate_input = x[source_row_ids].contiguous()
            if derivative_gate is not None:
                derivative_gate = derivative_gate[source_row_ids].contiguous()
        total_rows = int(coordinate_input.shape[0])
        output_features = (
            int(factor_a.shape[2])
            if transposed
            else int(factor_b.shape[1])
        )
        output = torch.empty(
            total_rows,
            output_features,
            dtype=torch.bfloat16,
            device=x.device,
        )
        first_live = factor_b if transposed else factor_a
        first_anchor = anchor_b if transposed else anchor_a
        second_live = factor_a if transposed else factor_b
        second_anchor = anchor_a if transposed else anchor_b
        if (
            os.environ.get(
                "MESH_FEDERATED_RELORA_ANCHOR_IN_OUTPUT",
                "0",
            )
            == "1"
        ):
            anchor_coordinates = output
        else:
            rank = int(first_live.shape[2] if transposed else first_live.shape[1])
            anchor_coordinates = torch.empty(
                total_rows,
                rank,
                dtype=torch.bfloat16,
                device=x.device,
            )
        te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
        live_coordinates = grouped_bf16_pair_coordinates(
            coordinate_input.contiguous(),
            first_live,
            first_anchor,
            te,
            tr0,
            trr,
            ntiles,
            direct_map=direct_map,
            transposed=transposed,
            anchor_storage=anchor_coordinates,
            input_relu2=input_relu2,
            input_relu2_grad_gate=derivative_gate,
        )
        composed = _base_grouped_linear(
            state,
            x,
            offsets,
            counts,
            tile_map,
            projection=projection,
            transposed=transposed,
            max_rows_per_group=max_rows_per_group,
            prefetch_projection=prefetch_projection,
            activation_quant=activation_quant,
            quant_column_scaled=activation_quant_column_scaled,
            input_relu2=input_relu2,
            input_relu2_grad_gate=input_relu2_grad_gate,
            source_row_ids=source_row_ids,
            output=output,
            lora_live_coordinates=live_coordinates,
            lora_anchor_coordinates=anchor_coordinates,
            lora_second_live=second_live,
            lora_second_anchor=second_anchor,
            lora_scale=scale,
            lora_transposed=transposed,
        )
        return composed, live_coordinates

    base = _base_grouped_linear(
        state,
        x,
        offsets,
        counts,
        tile_map,
        projection=projection,
        transposed=transposed,
        max_rows_per_group=max_rows_per_group,
        prefetch_projection=prefetch_projection,
        activation_quant=activation_quant,
            quant_column_scaled=activation_quant_column_scaled,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
    )
    carry = _canonical_carry_grouped_linear(
        state,
        x,
        tile_map,
        projection=projection,
        transposed=transposed,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
    )
    if carry is not None:
        base.add_(carry)
    return _lora_grouped_product_difference(
        x,
        factor_a,
        factor_b,
        anchor_a,
        anchor_b,
        tile_map,
        transposed=transposed,
        scale=scale,
        seed=base,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
    )


def _canonical_carry_grouped_linear(
    state: OffloadedExpertState,
    x: torch.Tensor,
    tile_map,
    *,
    projection: str,
    transposed: bool = False,
    input_relu2: bool = False,
    input_relu2_grad_gate: torch.Tensor | None = None,
    source_row_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    runtime = getattr(state, "federated_relora", None)
    if runtime is None or not runtime.canonical_carry_enabled:
        return None
    # Callers name the projection "down"; the runtime factor attrs are
    # carry_{a,b}_dn (b008 genesis died fleet-wide on this mismatch).
    _proj = "dn" if projection == "down" else projection
    factor_a = getattr(runtime, f"carry_a_{_proj}")
    factor_b = getattr(runtime, f"carry_b_{_proj}")
    assert factor_a is not None and factor_b is not None
    if transposed:
        coordinates = _lora_grouped_linear(
            x,
            factor_b,
            tile_map,
            transposed=True,
            input_relu2=input_relu2,
            input_relu2_grad_gate=input_relu2_grad_gate,
            source_row_ids=source_row_ids,
        )
        return _lora_grouped_linear(
            coordinates,
            factor_a,
            tile_map,
            transposed=True,
        )
    coordinates = _lora_grouped_linear(
        x,
        factor_a,
        tile_map,
        input_relu2=input_relu2,
        input_relu2_grad_gate=input_relu2_grad_gate,
        source_row_ids=source_row_ids,
    )
    return _lora_grouped_linear(coordinates, factor_b, tile_map)


def _relora_grouped_down_forward(
    state: OffloadedExpertState,
    hidden_or_source: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    tile_map,
    a_dn: torch.Tensor,
    b_dn: torch.Tensor,
    anchor_a_dn: torch.Tensor,
    anchor_b_dn: torch.Tensor,
    scale: float,
    *,
    max_rows_per_group: int,
    input_relu2: bool = False,
    precomputed: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    y, u_dn = _relora_grouped_projection(
        state,
        hidden_or_source,
        offsets,
        counts,
        tile_map,
        a_dn,
        b_dn,
        anchor_a_dn,
        anchor_b_dn,
        scale,
        projection="down",
        transposed=False,
        max_rows_per_group=max_rows_per_group,
        input_relu2=input_relu2,
        precomputed=precomputed,
    )
    _debug_assert_finite(
        "forward_down_adapter",
        coordinates=u_dn,
        output=y,
    )
    _debug_assert_finite("forward_down_composition", output=y)
    return y, u_dn


def _relora_grouped_forward(
    state: OffloadedExpertState,
    x_sorted: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    tile_map,
    a_up: torch.Tensor,
    b_up: torch.Tensor,
    a_gate: torch.Tensor | None,
    b_gate: torch.Tensor | None,
    a_dn: torch.Tensor,
    b_dn: torch.Tensor,
    anchor_a_up: torch.Tensor,
    anchor_b_up: torch.Tensor,
    anchor_a_gate: torch.Tensor | None,
    anchor_b_gate: torch.Tensor | None,
    anchor_a_dn: torch.Tensor,
    anchor_b_dn: torch.Tensor,
    scale: float,
    *,
    max_rows_per_group: int,
    input_row_ids: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    shared_input_quant = None
    if (
        a_gate is not None
        and os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8") == "fp8"
        and os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8") == "fp8"
    ):
        from mesh.model.triton_ternary_native import (
            quantize_rows_e4m3,
            quantize_rows_e4m3_indexed,
        )

        shared_input_quant = (
            quantize_rows_e4m3(x_sorted)
            if input_row_ids is None
            else quantize_rows_e4m3_indexed(x_sorted, input_row_ids)
        )
    # t2 (MESH_T2_GROUPED=1): the up GEMM's epilogue also produces the down projection's MXFP8 operand
    # and LoRA coordinates (relu^2 applied on the fly), replacing the separate quant+coords pass over up_pre.
    t2_next = None
    if (
        a_gate is None
        and _relora_fuse_relu2_forward_inputs(has_gate=False)
        and os.environ.get("MESH_T2_GROUPED", "0") == "1"
        and os.environ.get("MESH_T2_FUSED_NEXT_OPERAND", "1") == "1"
    ):
        t2_next = {
            "first_live": a_dn,
            "first_anchor": anchor_a_dn,
            "max_rows_per_group": max_rows_per_group,
        }
    up_pre, u_up = _relora_grouped_projection(
        state,
        x_sorted,
        offsets,
        counts,
        tile_map,
        a_up,
        b_up,
        anchor_a_up,
        anchor_b_up,
        scale,
        projection="up",
        transposed=False,
        max_rows_per_group=max_rows_per_group,
        prefetch_projection=(
            ("gate", False) if a_gate is not None else ("down", False)
        ),
        activation_quant=shared_input_quant,
        source_row_ids=input_row_ids,
        t2_next=t2_next,
    )
    _debug_assert_finite(
        "forward_up_adapter",
        coordinates=u_up,
        composed=up_pre,
    )
    gate_pre = None
    u_gate = None
    fuse_relu2_forward_inputs = _relora_fuse_relu2_forward_inputs(
        has_gate=a_gate is not None
    )
    if a_gate is not None:
        assert b_gate is not None
        assert anchor_a_gate is not None and anchor_b_gate is not None
        gate_pre, u_gate = _relora_grouped_projection(
            state,
            x_sorted,
            offsets,
            counts,
            tile_map,
            a_gate,
            b_gate,
            anchor_a_gate,
            anchor_b_gate,
            scale,
            projection="gate",
            transposed=False,
            max_rows_per_group=max_rows_per_group,
            prefetch_projection=("down", False),
            activation_quant=shared_input_quant,
            source_row_ids=input_row_ids,
        )
        if os.environ.get("MESH_FEDERATED_RELORA_FUSED_SWIGLU", "0") == "1":
            from mesh.model.triton_ternary_native import fused_swiglu_forward

            h = fused_swiglu_forward(up_pre, gate_pre)
        else:
            h = F.silu(gate_pre) * up_pre
        _debug_assert_finite(
            "forward_gate_composition",
            coordinates=u_gate,
            gate_pre=gate_pre,
        )
    elif fuse_relu2_forward_inputs:
        # Keep the BF16 preactivation as the sole hidden-width tensor. Every
        # down-projection consumer applies ReLU2 while loading it.
        h = up_pre
    else:
        if os.environ.get("MESH_FEDERATED_RELORA_FUSED_RELU2", "0") == "1":
            from mesh.model.triton_ternary_native import fused_relu2_forward

            h = fused_relu2_forward(up_pre)
        else:
            h = torch.relu(up_pre) ** 2
    _debug_assert_finite("forward_up_composition", up_pre=up_pre, hidden=h)
    y, u_dn = _relora_grouped_down_forward(
        state,
        h,
        offsets,
        counts,
        tile_map,
        a_dn,
        b_dn,
        anchor_a_dn,
        anchor_b_dn,
        scale,
        max_rows_per_group=max_rows_per_group,
        input_relu2=fuse_relu2_forward_inputs,
        precomputed=(
            t2_next["out"]
            if t2_next is not None and "out" in t2_next and fuse_relu2_forward_inputs and h is up_pre
            else None
        ),
    )
    return up_pre, gate_pre, h, y, u_up, u_gate, u_dn


def _cutlass_row_capacity(n_tokens: int) -> int:
    requested = int(
        os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")
    )
    if requested <= 0 or requested % 128:
        raise ValueError(
            "MESH_CUTLASS_MAX_ROWS_PER_GROUP must be a positive multiple of 128"
        )
    if os.environ.get("MESH_CUTLASS_AUTO_GROW_ROWS", "0") != "1":
        return requested
    proven_capacity = ((int(n_tokens) + 127) // 128) * 128
    return max(requested, proven_capacity)


class _FederatedReLoRAMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_input,
        assignment_weights,
        assignment_token_ids,
        assignment_local_expert_ids,
        a_up,
        b_up,
        a_gate,
        b_gate,
        a_dn,
        b_dn,
        anchor_a_up,
        anchor_b_up,
        anchor_a_gate,
        anchor_b_gate,
        anchor_a_dn,
        anchor_b_dn,
        state,
        scale,
    ):
        from mesh.model.moe_offload import (
            _build_flat_layout,
            _check_cutlass_group_capacity,
        )

        n_tokens, d_model = expert_input.shape
        indirect_input = (
            os.environ.get(
                "MESH_FEDERATED_RELORA_INDIRECT_INPUT",
                "0",
            )
            == "1"
        )
        layout = _build_flat_layout(
            expert_input,
            assignment_local_expert_ids,
            assignment_token_ids,
            compact=True,
            materialize_input=not indirect_input,
            fixed_active_lids=state.all_lids,
        )
        if layout is None:
            ctx.zero = True
            ctx.n_tokens = n_tokens
            ctx.d_model = d_model
            ctx.n_assignments = int(assignment_weights.numel())
            ctx.input_dtype = expert_input.dtype
            ctx.weights_dtype = assignment_weights.dtype
            return torch.zeros_like(expert_input)
        ctx.zero = False
        (
            x_sorted,
            active_lids,
            offsets,
            counts,
            sorted_token_ids,
            sort_order,
            _real_rows,
            total_rows,
            _n_real,
            _max_count,
        ) = layout
        tile_map = _direct_tile_map(offsets, counts, active_lids, total_rows)
        # A single expert cannot receive more than one assignment per token,
        # so n_tokens is a proven bound. Grow only the MXFP8 scale workspace;
        # this does not alter routing or model semantics.
        max_rows_per_group = _cutlass_row_capacity(n_tokens)
        _check_cutlass_group_capacity(
            state,
            active_lids,
            counts,
            max_rows_per_group,
        )
        has_gate = bool(a_gate.numel())
        _up_pre, _gate_pre, _h, y, _u_up, _u_gate, _u_dn = (
            _relora_grouped_forward(
            state,
            x_sorted,
            offsets,
            counts,
            tile_map,
            a_up,
            b_up,
            a_gate if has_gate else None,
            b_gate if has_gate else None,
            a_dn,
            b_dn,
            anchor_a_up,
            anchor_b_up,
            anchor_a_gate if has_gate else None,
            anchor_b_gate if has_gate else None,
            anchor_a_dn,
            anchor_b_dn,
                float(scale),
                max_rows_per_group=max_rows_per_group,
                input_row_ids=sorted_token_ids if indirect_input else None,
            )
        )
        _debug_assert_finite(
            "forward",
            up_pre=_up_pre,
            hidden=_h,
            output=y,
            up_coordinates=_u_up,
            down_coordinates=_u_dn,
        )
        sorted_weights = assignment_weights.detach()[sort_order]
        output = torch.zeros_like(expert_input)
        if os.environ.get("MESH_FEDERATED_RELORA_FUSED_ROUTE_FWD", "0") == "1":
            from mesh.model.triton_ternary_native import grouped_scatter

            grouped_scatter(
                y,
                output,
                sorted_token_ids,
                tile_map[:4],
                int(tile_map[-1]),
                scatter_weights=sorted_weights,
            )
        else:
            output.index_add_(
                0,
                sorted_token_ids,
                (y * sorted_weights.unsqueeze(1).to(y.dtype)).to(output.dtype),
            )
        ctx.state = state
        ctx.scale = float(scale)
        ctx.n_tokens = n_tokens
        ctx.d_model = d_model
        ctx.n_assignments = int(assignment_weights.numel())
        ctx.input_dtype = expert_input.dtype
        ctx.weights_dtype = assignment_weights.dtype
        ctx.total_rows = int(total_rows)
        ctx.tile_count = int(tile_map[-1])
        ctx.max_rows_per_group = max_rows_per_group
        ctx.has_gate = has_gate
        ctx.indirect_input = indirect_input
        runtime = getattr(state, "federated_relora", None)
        activation_recompute = (
            runtime.config.activation_recompute if runtime is not None else "full"
        )
        ctx.activation_recompute = activation_recompute
        route_output_cache = os.environ.get(
            "MESH_FEDERATED_RELORA_ROUTE_OUTPUT_CACHE",
            "bf16",
        ).strip().lower()
        if route_output_cache not in {"bf16", "fp8"}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_ROUTE_OUTPUT_CACHE must be bf16 or fp8"
            )
        ctx.route_output_cache_fp8 = (
            route_output_cache == "fp8" and activation_recompute == "none"
        )
        up_cache = os.environ.get(
            "MESH_FEDERATED_RELORA_UP_CACHE",
            "bf16",
        ).strip().lower()
        if up_cache not in {"bf16", "fp8"}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_UP_CACHE must be bf16 or fp8"
            )
        ctx.up_cache_fp8 = (
            up_cache == "fp8" and activation_recompute == "none"
        )
        if ctx.up_cache_fp8 and has_gate:
            raise RuntimeError(
                "FP8 up-cache storage currently supports ReLU2 experts only"
            )
        if (
            ctx.route_output_cache_fp8
            and os.environ.get("MESH_FEDERATED_RELORA_FUSED_ROUTE_BWD", "0")
            != "1"
        ):
            raise RuntimeError(
                "FP8 route-output caching requires fused route backward"
            )
        pack_index_metadata = (
            os.environ.get(
                "MESH_FEDERATED_RELORA_INT32_INDEX_CACHE",
                "0",
            )
            == "1"
        )
        if pack_index_metadata and ctx.n_assignments >= torch.iinfo(
            torch.int32
        ).max:
            raise RuntimeError(
                "federated ReLoRA assignment metadata exceeds int32 capacity"
            )
        ctx.int32_index_cache = pack_index_metadata
        saved_sorted_token_ids = (
            sorted_token_ids.to(torch.int32)
            if pack_index_metadata
            else sorted_token_ids
        )
        saved_sort_order = (
            sort_order.to(torch.int32)
            if pack_index_metadata
            else sort_order
        )
        empty = expert_input.new_empty(0)
        forward_saved: tuple[torch.Tensor, ...] = ()
        if activation_recompute == "up":
            forward_saved = (
                _up_pre,
                _gate_pre if _gate_pre is not None else empty,
                _u_up,
                _u_gate if _u_gate is not None else empty,
            )
        elif activation_recompute == "none":
            if ctx.up_cache_fp8:
                from mesh.model.triton_ternary_native import (
                    quantize_rows_e4m3,
                )

                up_saved, up_saved_scales = quantize_rows_e4m3(_up_pre)
            else:
                up_saved, up_saved_scales = _up_pre, empty
            if ctx.route_output_cache_fp8:
                from mesh.model.triton_ternary_native import (
                    quantize_rows_e4m3,
                )

                y_saved, y_saved_scales = quantize_rows_e4m3(y)
                forward_saved = (
                    up_saved,
                    up_saved_scales,
                    _gate_pre if _gate_pre is not None else empty,
                    y_saved,
                    y_saved_scales,
                    _u_up,
                    _u_gate if _u_gate is not None else empty,
                    _u_dn,
                )
            else:
                forward_saved = (
                    up_saved,
                    up_saved_scales,
                    _gate_pre if _gate_pre is not None else empty,
                    y,
                    _u_up,
                    _u_gate if _u_gate is not None else empty,
                    _u_dn,
                )
        ctx.save_for_backward(
            expert_input,
            assignment_weights,
            saved_sorted_token_ids,
            active_lids,
            offsets,
            counts,
            saved_sort_order,
            tile_map[3],
            a_up,
            b_up,
            a_gate,
            b_gate,
            a_dn,
            b_dn,
            anchor_a_up,
            anchor_b_up,
            anchor_a_gate,
            anchor_b_gate,
            anchor_a_dn,
            anchor_b_dn,
            *forward_saved,
        )
        if (
            os.environ.get("MESH_FEDERATED_RELORA_MEMORY_TRACE", "0") == "1"
            and os.environ.get("LOCAL_RANK", "0") == "0"
            and expert_input.is_cuda
        ):
            allocated = torch.cuda.memory_allocated(expert_input.device)
            reserved = torch.cuda.memory_reserved(expert_input.device)
            print(
                "federated_relora_memory "
                f"layer={state.layer_key} rows={total_rows} "
                f"up_cache={'fp8' if ctx.up_cache_fp8 else 'bf16'} "
                "route_cache="
                f"{'fp8' if ctx.route_output_cache_fp8 else 'bf16'} "
                f"allocated_mib={allocated / 1048576.0:.3f} "
                f"reserved_mib={reserved / 1048576.0:.3f}",
                flush=True,
            )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.zero:
            return (
                torch.zeros(
                    ctx.n_tokens,
                    ctx.d_model,
                    dtype=ctx.input_dtype,
                    device=grad_output.device,
                ),
                torch.zeros(
                    ctx.n_assignments,
                    dtype=ctx.weights_dtype,
                    device=grad_output.device,
                ),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        saved = ctx.saved_tensors
        (
            expert_input,
            assignment_weights,
            sorted_token_ids,
            active_lids,
            offsets,
            counts,
            sort_order,
            tile_ends,
            a_up,
            b_up,
            a_gate,
            b_gate,
            a_dn,
            b_dn,
            anchor_a_up,
            anchor_b_up,
            anchor_a_gate,
            anchor_b_gate,
            anchor_a_dn,
            anchor_b_dn,
        ) = saved[:20]
        if ctx.int32_index_cache:
            sorted_token_ids = sorted_token_ids.to(torch.long)
            sort_order = sort_order.to(torch.long)
        forward_saved = saved[20:]
        state = ctx.state
        sorted_weights = assignment_weights.detach()[sort_order]
        input_row_ids = sorted_token_ids if ctx.indirect_input else None
        expert_input_source = expert_input.detach()
        if not ctx.indirect_input:
            expert_input_source = expert_input_source[
                sorted_token_ids
            ].contiguous()
        tile_map = (
            active_lids,
            offsets,
            counts,
            tile_ends,
            ctx.tile_count,
        )
        fuse_relu2_forward_inputs = (
            not ctx.has_gate
            and os.environ.get(
                "MESH_FEDERATED_RELORA_FUSE_RELU2_FORWARD_INPUTS",
                "0",
            )
            == "1"
        )
        recompute_hidden_for_wgrad = (
            not ctx.has_gate
            and not fuse_relu2_forward_inputs
            and os.environ.get(
                "MESH_FEDERATED_RELORA_RECOMPUTE_HIDDEN_FOR_WGRAD",
                "0",
            )
            == "1"
        )
        if ctx.activation_recompute == "full":
            up_pre, gate_pre, h, y, u_up, u_gate, u_dn = (
                _relora_grouped_forward(
                    state,
                    expert_input_source,
                    offsets,
                    counts,
                    tile_map,
                    a_up,
                    b_up,
                    a_gate if ctx.has_gate else None,
                    b_gate if ctx.has_gate else None,
                    a_dn,
                    b_dn,
                    anchor_a_up,
                    anchor_b_up,
                    anchor_a_gate if ctx.has_gate else None,
                    anchor_b_gate if ctx.has_gate else None,
                    anchor_a_dn,
                    anchor_b_dn,
                    ctx.scale,
                    max_rows_per_group=ctx.max_rows_per_group,
                    input_row_ids=input_row_ids,
                )
            )
        else:
            if ctx.activation_recompute == "up":
                up_pre = forward_saved[0]
                gate_pre = forward_saved[1] if ctx.has_gate else None
                y_saved_scales = None
                u_up = forward_saved[2]
            else:
                up_pre = forward_saved[0]
                if ctx.up_cache_fp8:
                    from mesh.model.triton_ternary_native import (
                        dequantize_rows_e4m3,
                    )

                    up_pre = dequantize_rows_e4m3(
                        up_pre,
                        forward_saved[1],
                        dtype=expert_input.dtype,
                    )
                cursor = 2
                gate_pre = forward_saved[cursor] if ctx.has_gate else None
                cursor += 1
                y = forward_saved[cursor]
                cursor += 1
                if ctx.route_output_cache_fp8:
                    y_saved_scales = forward_saved[cursor]
                    cursor += 1
                else:
                    y_saved_scales = None
                u_up = forward_saved[cursor]
                cursor += 1
                u_gate = forward_saved[cursor] if ctx.has_gate else None
                cursor += 1
                u_dn = forward_saved[cursor]
            if ctx.activation_recompute == "up":
                u_gate = forward_saved[3] if ctx.has_gate else None
            hidden_needed_before_wgrad = (
                ctx.activation_recompute == "up"
                or not recompute_hidden_for_wgrad
            )
            if gate_pre is not None:
                if (
                    os.environ.get(
                        "MESH_FEDERATED_RELORA_FUSED_SWIGLU", "0"
                    )
                    == "1"
                ):
                    from mesh.model.triton_ternary_native import (
                        fused_swiglu_forward,
                    )

                    h = fused_swiglu_forward(up_pre, gate_pre)
                else:
                    h = F.silu(gate_pre) * up_pre
            elif fuse_relu2_forward_inputs:
                h = up_pre
            elif hidden_needed_before_wgrad:
                if (
                    os.environ.get(
                        "MESH_FEDERATED_RELORA_FUSED_RELU2", "0"
                    )
                    == "1"
                ):
                    from mesh.model.triton_ternary_native import (
                        fused_relu2_forward,
                    )

                    h = fused_relu2_forward(up_pre)
                else:
                    h = torch.relu(up_pre).square()
            else:
                h = None
            if ctx.activation_recompute == "up":
                assert h is not None
                y, u_dn = _relora_grouped_down_forward(
                    state,
                    h,
                    offsets,
                    counts,
                    tile_map,
                    a_dn,
                    b_dn,
                    anchor_a_dn,
                    anchor_b_dn,
                    ctx.scale,
                    max_rows_per_group=ctx.max_rows_per_group,
                    input_relu2=fuse_relu2_forward_inputs,
                )
        dy_activation_quant = None
        dy_quant_column_scaled = False
        if os.environ.get("MESH_FEDERATED_RELORA_FUSED_ROUTE_BWD", "0") == "1":
            route_quant_requested = (
                os.environ.get(
                    "MESH_FEDERATED_RELORA_FUSED_ROUTE_QUANT",
                    "0",
                )
                == "1"
            )
            if route_quant_requested and (
                os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8") != "fp8"
                or os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8") != "fp8"
            ):
                raise RuntimeError(
                    "fused ReLoRA route quantization requires the native "
                    "FP8 weight and activation path"
                )
            if route_quant_requested:
                if ctx.route_output_cache_fp8:
                    raise RuntimeError(
                        "FP8 route-output caching does not yet combine with "
                        "dY route quantization"
                    )
                from mesh.model.triton_ternary_native import (
                    fused_route_backward_quantized,
                )

                # T2 row scales: the down projection's output-row scales sit
                # on the contraction axis of the transposed GEMM that consumes
                # this shared dY quantization; fold them into this one pass so
                # the transposed projection reuses it instead of re-quantizing.
                _dy_column_scales = (
                    state.a_dn.contiguous() if state.a_dn.ndim == 2 else None
                )
                (
                    dy,
                    grad_assignment_weights,
                    dy_q,
                    dy_scales,
                ) = fused_route_backward_quantized(
                    grad_output,
                    y,
                    sorted_token_ids,
                    sorted_weights,
                    sort_order,
                    column_scales=_dy_column_scales,
                    group_offsets=offsets if _dy_column_scales is not None else None,
                    group_counts=counts if _dy_column_scales is not None else None,
                )
                dy_activation_quant = (dy_q, dy_scales)
                dy_quant_column_scaled = _dy_column_scales is not None
            else:
                if ctx.route_output_cache_fp8:
                    from mesh.model.triton_ternary_native import (
                        fused_route_backward_cached_output,
                    )

                    assert y_saved_scales is not None
                    dy, grad_assignment_weights = (
                        fused_route_backward_cached_output(
                            grad_output,
                            y,
                            y_saved_scales,
                            sorted_token_ids,
                            sorted_weights,
                            sort_order,
                        )
                    )
                else:
                    from mesh.model.triton_ternary_native import (
                        fused_route_backward,
                    )

                    route_backward_inplace = (
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_ROUTE_BWD_INPLACE",
                            "0",
                        )
                        == "1"
                    )
                    dy, grad_assignment_weights = fused_route_backward(
                        grad_output,
                        y,
                        sorted_token_ids,
                        sorted_weights,
                        sort_order,
                        output=y if route_backward_inplace else None,
                    )
        else:
            go = grad_output[sorted_token_ids]
            grad_weight_sorted = (go.float() * y.float()).sum(dim=-1)
            grad_assignment_weights = torch.zeros(
                ctx.n_assignments,
                dtype=torch.float32,
                device=grad_output.device,
            )
            grad_assignment_weights.index_copy_(
                0,
                sort_order,
                grad_weight_sorted,
            )
            dy = (go * sorted_weights.unsqueeze(1).to(go.dtype)).to(torch.bfloat16)
        _debug_assert_finite(
            "backward_inputs",
            output_covector=dy,
            up_pre=up_pre,
            hidden=(h if h is not None else torch.empty(0, device=dy.device)),
            output=(
                y
                if not ctx.route_output_cache_fp8
                else torch.empty(0, device=dy.device)
            ),
        )
        _debug_assert_finite("backward_output_covector", dy=dy)
        # Routing-weight gradients are the final consumer of the unweighted
        # expert output. Release it before allocating hidden-width dgrad
        # workspaces; at the one-million-token proxy this is 64 MiB/rank.
        del y
        if recompute_hidden_for_wgrad:
            # ``h`` is not consumed by the input-VJP path. Recreating one
            # elementwise ReLU2 result immediately before the down-adapter
            # and owner wgrads avoids overlapping it with dgrad quantization.
            if h is not None:
                del h

        dh, v_dn = _relora_grouped_projection(
            state,
            dy,
            offsets,
            counts,
            tile_map,
            a_dn,
            b_dn,
            anchor_a_dn,
            anchor_b_dn,
            ctx.scale,
            projection="down",
            transposed=True,
            max_rows_per_group=ctx.max_rows_per_group,
            prefetch_projection=("up", True),
            activation_quant=dy_activation_quant,
            activation_quant_column_scaled=dy_quant_column_scaled,
        )
        fuse_relu2_derivative = (
            not ctx.has_gate
            and os.environ.get(
                "MESH_FEDERATED_RELORA_FUSE_RELU2_DERIVATIVE",
                "0",
            )
            == "1"
        )
        relu2_backward_inplace = (
            fuse_relu2_derivative
            and os.environ.get(
                "MESH_FEDERATED_RELORA_RELU2_BWD_INPLACE",
                "0",
            )
            == "1"
        )
        up_relu2_grad_gate = None
        if ctx.has_gate:
            assert gate_pre is not None
            if os.environ.get("MESH_FEDERATED_RELORA_FUSED_SWIGLU", "0") == "1":
                from mesh.model.triton_ternary_native import (
                    fused_swiglu_backward,
                )

                g_up, g_gate = fused_swiglu_backward(
                    dh,
                    up_pre,
                    gate_pre,
                    reuse_inputs=(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_SWIGLU_BWD_REUSE_INPUTS",
                            "0",
                        )
                        == "1"
                    ),
                )
            else:
                sigmoid_gate = torch.sigmoid(gate_pre)
                silu_gate = gate_pre * sigmoid_gate
                g_up = dh * silu_gate
                g_gate = dh * up_pre * (
                    sigmoid_gate * (1.0 + gate_pre * (1.0 - sigmoid_gate))
                )
            up_covector = g_up
        elif relu2_backward_inplace:
            # ``dh`` is dead after the up input-VJP. Materialize the ReLU2
            # derivative into that same storage so grouped projection/wgrad
            # kernels no longer need to retain and reload ``up_pre`` as a
            # derivative gate. Once input-VJP finishes, ``up_pre`` can itself
            # be overwritten with the hidden activation for W1/W2 wgrads.
            from mesh.model.triton_ternary_native import fused_relu2_grad

            up_covector = fused_relu2_grad(dh, up_pre, output=dh)
            g_gate = None
        elif fuse_relu2_derivative:
            # Keep the hidden covector in its pre-activation form. The exact
            # base projection, LoRA coordinate projection, and grouped
            # wgrads apply the BF16-rounded ReLU2 derivative while loading it.
            up_covector = dh
            up_relu2_grad_gate = up_pre
            g_gate = None
        else:
            if os.environ.get("MESH_FEDERATED_RELORA_FUSED_RELU2", "0") == "1":
                from mesh.model.triton_ternary_native import fused_relu2_grad

                g_up = fused_relu2_grad(dh, up_pre)
            else:
                g_up = dh * (2.0 * torch.relu(up_pre))
            g_gate = None
            up_covector = g_up
        _debug_assert_finite(
            "backward_hidden_covector",
            adapter_coordinates=v_dn,
            composed_covector=dh,
            up_covector=up_covector,
        )
        # SwiGLU backward has consumed the hidden covector. Keeping these
        # aliases alive until function exit unnecessarily overlaps a full
        # hidden-width tensor with the up/gate input-VJP projections.
        del dh

        row_column_scales = (
            state.a_up.contiguous()
            if state.a_up is not None and state.a_up.ndim == 2 else None
        )
        precomputed_consumed = [False]
        fused_hidden = None
        if os.environ.get("MESH_FEDERATED_RELORA_FUSED_BWD_HIDDEN", "0") == "1":
            from mesh.model.fused_bwd_hidden import prepare_fused_bwd_hidden

            fused_hidden = prepare_fused_bwd_hidden(
                state, up_covector, up_pre,
                h if not recompute_hidden_for_wgrad else None, u_up, v_dn,
                b_up, anchor_b_up, tile_map,
                column_scales=row_column_scales,
                up_relu2_grad_gate=up_relu2_grad_gate,
                has_gate=ctx.has_gate, fuse_derivative=fuse_relu2_derivative,
                backward_inplace=relu2_backward_inplace,
                hidden_is_relu2_source=fuse_relu2_forward_inputs,
                max_rows_per_group=ctx.max_rows_per_group,
            )

        dx_sorted, v_up = _relora_grouped_projection(
            state,
            up_covector,
            offsets,
            counts,
            tile_map,
            a_up,
            b_up,
            anchor_a_up,
            anchor_b_up,
            ctx.scale,
            projection="up",
            transposed=True,
            max_rows_per_group=ctx.max_rows_per_group,
            input_relu2_grad_gate=up_relu2_grad_gate,
            precomputed=fused_hidden[:4] if fused_hidden is not None else None,
            row_column_scales=row_column_scales,
            precomputed_consumed=precomputed_consumed,
            prefetch_projection=(
                ("gate", True) if ctx.has_gate else None
            ),
        )
        if not precomputed_consumed[0]:
            fused_hidden = None
        if fused_hidden is not None:
            # The GEMM has consumed operand bytes/scales/anchor coordinates.
            # Retain only the two gradients; v_up owns live coordinates now.
            fused_hidden = (None, None, None, None, *fused_hidden[4:])
        v_gate = None
        if ctx.has_gate:
            assert g_gate is not None
            dx_gate, v_gate = _relora_grouped_projection(
                state,
                g_gate,
                offsets,
                counts,
                tile_map,
                a_gate,
                b_gate,
                anchor_a_gate,
                anchor_b_gate,
                ctx.scale,
                projection="gate",
                transposed=True,
                max_rows_per_group=ctx.max_rows_per_group,
            )
            dx_sorted.add_(dx_gate)
        _debug_assert_finite(
            "backward_input_covector",
            adapter_coordinates=v_up,
            input_covector=dx_sorted,
        )
        grad_input = torch.zeros_like(expert_input)
        if (
            os.environ.get(
                "MESH_FEDERATED_RELORA_FUSED_INPUT_SCATTER",
                "0",
            )
            == "1"
        ):
            from mesh.model.triton_ternary_native import grouped_scatter

            grouped_scatter(
                dx_sorted,
                grad_input,
                sorted_token_ids,
                tile_map[:4],
                ctx.tile_count,
            )
        else:
            grad_input.index_add_(
                0,
                sorted_token_ids,
                dx_sorted.to(grad_input.dtype),
            )
        # The routed input gradient is now authoritative. Release its compact
        # expert-sorted workspaces before recreating hidden activations for
        # adapter/owner wgrads at large microbatch sizes.
        del dx_sorted

        from mesh.model.triton_ternary_native import grouped_wgrad

        hidden_is_relu2_source = fuse_relu2_forward_inputs
        if recompute_hidden_for_wgrad:
            if os.environ.get("MESH_FEDERATED_RELORA_FUSED_RELU2", "0") == "1":
                from mesh.model.triton_ternary_native import fused_relu2_forward

                h = fused_relu2_forward(
                    up_pre,
                    output=up_pre if relu2_backward_inplace else None,
                )
            else:
                if relu2_backward_inplace:
                    up_pre.copy_(torch.relu(up_pre).square())
                    h = up_pre
                else:
                    h = torch.relu(up_pre).square()
            if relu2_backward_inplace:
                hidden_is_relu2_source = False
        assert h is not None
        grad_b_dn = grouped_wgrad(dy, u_dn, offsets, counts).mul_(ctx.scale)
        if fused_hidden is not None:
            grad_b_up = fused_hidden[4].mul_(ctx.scale)
        else:
            grad_b_up = grouped_wgrad(
                up_covector, u_up, offsets, counts,
                left_relu2_grad_gate=up_relu2_grad_gate,
            ).mul_(ctx.scale)
        if fused_hidden is not None and hidden_is_relu2_source:
            grad_a_dn = fused_hidden[5].mul_(ctx.scale)
        else:
            grad_a_dn = grouped_wgrad(
                v_dn,
                h,
                offsets,
                counts,
                right_relu2=hidden_is_relu2_source,
            ).mul_(ctx.scale)
        if ctx.has_gate:
            assert g_gate is not None and u_gate is not None and v_gate is not None
            adapter_rank = int(v_up.shape[1])
            grad_a_pair = grouped_wgrad(
                torch.cat((v_up, v_gate), dim=1),
                expert_input_source,
                offsets,
                counts,
                right_row_ids=input_row_ids,
            ).mul_(ctx.scale)
            grad_a_up, grad_a_gate = grad_a_pair.split(adapter_rank, dim=1)
            grad_b_gate = grouped_wgrad(
                g_gate, u_gate, offsets, counts
            ).mul_(ctx.scale)
        else:
            grad_a_up = grouped_wgrad(
                v_up,
                expert_input_source,
                offsets,
                counts,
                right_row_ids=input_row_ids,
            ).mul_(ctx.scale)
            grad_a_gate = grad_b_gate = None
        runtime = getattr(state, "federated_relora", None)
        if runtime is not None:
            runtime.accumulate_owner_full_wgrads(
                expert_input=expert_input_source,
                input_row_ids=input_row_ids,
                hidden=h,
                hidden_is_relu2_source=hidden_is_relu2_source,
                output_covector=dy,
                up_covector=up_covector,
                up_relu2_grad_gate=up_relu2_grad_gate,
                gate_covector=g_gate,
                offsets=offsets,
                counts=counts,
            )
            if getattr(runtime, "ga_enabled", False):
                # T8 gradient-aligned reseed: the dense gradient sample of
                # the rows in their first K micro-batches after a reset
                # (same kernels/arguments as the owner path above).
                runtime.ga_sample_wgrads(
                    expert_input=expert_input_source,
                    input_row_ids=input_row_ids,
                    hidden=h,
                    hidden_is_relu2_source=hidden_is_relu2_source,
                    output_covector=dy,
                    up_covector=up_covector,
                    up_relu2_grad_gate=up_relu2_grad_gate,
                    gate_covector=g_gate,
                    offsets=offsets,
                    counts=counts,
                )
        _debug_assert_finite(
            "backward_adapter_gradients",
            grad_a_up=grad_a_up,
            grad_b_up=grad_b_up,
            grad_a_gate=(
                grad_a_gate if grad_a_gate is not None else torch.empty(0)
            ),
            grad_b_gate=(
                grad_b_gate if grad_b_gate is not None else torch.empty(0)
            ),
            grad_a_dn=grad_a_dn,
            grad_b_dn=grad_b_dn,
        )
        return (
            grad_input,
            grad_assignment_weights.to(ctx.weights_dtype),
            None,
            None,
            grad_a_up.to(a_up.dtype),
            grad_b_up.to(b_up.dtype),
            grad_a_gate.to(a_gate.dtype) if grad_a_gate is not None else None,
            grad_b_gate.to(b_gate.dtype) if grad_b_gate is not None else None,
            grad_a_dn.to(a_dn.dtype),
            grad_b_dn.to(b_dn.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _cpu_reference_forward(
    runtime: FederatedReLoRALayerRuntime,
    expert_input: torch.Tensor,
    assignment_weights: torch.Tensor,
    assignment_token_ids: torch.Tensor,
    assignment_local_expert_ids: torch.Tensor,
) -> torch.Tensor:
    state = runtime.state
    output = torch.zeros_like(expert_input)
    for expert_id in range(runtime.n_experts):
        positions = (assignment_local_expert_ids == expert_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            continue
        token_ids = assignment_token_ids[positions]
        x = expert_input[token_ids]
        ids = torch.tensor([expert_id], dtype=torch.long, device=state.device)
        t_up, t_dn = state.ternary_rows(ids)
        w_up = t_up[0].to(x.dtype) * _row_scale_broadcast(state.a_up[expert_id].to(x.dtype))
        w_dn = t_dn[0].to(x.dtype) * _row_scale_broadcast(state.a_dn[expert_id].to(x.dtype))
        scale = runtime.effective_scale
        up_delta = F.linear(
            F.linear(x, runtime.a_up[expert_id].to(x.dtype)), runtime.b_up[expert_id].to(x.dtype)
        ) - F.linear(
            F.linear(x, runtime.anchor_a_up[expert_id].to(x.dtype)),
            runtime.anchor_b_up[expert_id].to(x.dtype),
        )
        up = F.linear(x, w_up) + scale * up_delta
        if runtime.canonical_carry_enabled:
            up = up + F.linear(F.linear(x, runtime.carry_a_up[expert_id].to(x.dtype)),
                               runtime.carry_b_up[expert_id].to(x.dtype))
        # T8 gradient-aligned reseed, CPU reference path: the dense weight
        # gradient of a sampling expert through tensor hooks on the
        # pre-activations (dL/dW_up = up_grad^T x, dL/dW_dn = y_grad^T h),
        # the same quantities the CUDA grouped wgrad accumulates.
        ga_slot = runtime.ga_cpu_sampling_slot(expert_id) if getattr(runtime, "ga_enabled", False) else None
        if ga_slot is not None and up.requires_grad:
            _x_rows = x.detach()
            _n_rows = int(_x_rows.shape[0])
            up.register_hook(
                lambda g, _s=ga_slot, _x=_x_rows, _n=_n_rows: runtime.ga_cpu_sink(
                    _s, 0, g.detach().float().transpose(0, 1) @ _x.float(), _n
                )
            )
        if runtime.has_gate:
            assert runtime.a_gate is not None and runtime.b_gate is not None
            assert runtime.anchor_a_gate is not None
            assert runtime.anchor_b_gate is not None
            assert state.a_gate is not None
            t_gate = state.ternary_projection_rows(ids, "gate")
            w_gate = t_gate[0].to(x.dtype) * state.a_gate[expert_id].to(x.dtype)
            gate_delta = F.linear(
                F.linear(x, runtime.a_gate[expert_id].to(x.dtype)), runtime.b_gate[expert_id].to(x.dtype)
            ) - F.linear(
                F.linear(x, runtime.anchor_a_gate[expert_id].to(x.dtype)),
                runtime.anchor_b_gate[expert_id].to(x.dtype),
            )
            gate = F.linear(x, w_gate) + scale * gate_delta
            if runtime.canonical_carry_enabled:
                gate = gate + F.linear(F.linear(x, runtime.carry_a_gate[expert_id].to(x.dtype)),
                                       runtime.carry_b_gate[expert_id].to(x.dtype))
            if ga_slot is not None and gate.requires_grad:
                gate.register_hook(
                    lambda g, _s=ga_slot, _x=x.detach(): runtime.ga_cpu_sink(
                        _s, 1, g.detach().float().transpose(0, 1) @ _x.float(), 0
                    )
                )
            h = F.silu(gate) * up
        else:
            h = torch.relu(up) ** 2
        dn_delta = F.linear(
            F.linear(h, runtime.a_dn[expert_id].to(h.dtype)), runtime.b_dn[expert_id].to(h.dtype)
        ) - F.linear(
            F.linear(h, runtime.anchor_a_dn[expert_id].to(h.dtype)),
            runtime.anchor_b_dn[expert_id].to(h.dtype),
        )
        y = F.linear(h, w_dn) + scale * dn_delta
        if runtime.canonical_carry_enabled:
            y = y + F.linear(F.linear(h, runtime.carry_a_dn[expert_id].to(h.dtype)),
                             runtime.carry_b_dn[expert_id].to(h.dtype))
        if ga_slot is not None and y.requires_grad:
            y.register_hook(
                lambda g, _s=ga_slot, _h=h.detach(), _p=len(runtime.projection_names) - 1: (
                    runtime.ga_cpu_sink(_s, _p, g.detach().float().transpose(0, 1) @ _h.float(), 0)
                )
            )
        output.index_add_(
            0,
            token_ids,
            y * assignment_weights[positions].unsqueeze(1).to(y.dtype),
        )
    return output


def federated_relora_assignments_forward(
    runtime: FederatedReLoRALayerRuntime,
    expert_input: torch.Tensor,
    assignment_expert_ids: torch.Tensor,
    assignment_token_ids: torch.Tensor,
    assignment_weights: torch.Tensor,
) -> torch.Tensor:
    local_ids = runtime.state.g2l[assignment_expert_ids]
    if not expert_input.is_cuda and torch.any(local_ids < 0):
        raise RuntimeError("federated ReLoRA received a non-resident expert assignment")
    if torch.is_grad_enabled() and runtime.adapters_enabled:
        # Skipped on activation-checkpoint replay: assignment counts are
        # lifetime accumulators that feed fold admission, anchor-snapshot
        # validation and the saved state dict, and grad is enabled on the
        # replay so is_grad_enabled() alone does not exclude it.
        from mesh.model.recompute_guard import is_recompute

        if not is_recompute():
            runtime.observe_assignments(local_ids.detach())
            if getattr(runtime, "ga_enabled", False):
                # T8: one sample micro-batch for the sampling slots (device
                # counter; the backward reads it).
                runtime.ga_note_microbatch()
    if expert_input.is_cuda:
        empty = expert_input.new_empty(0)
        return _FederatedReLoRAMoEFn.apply(
            expert_input,
            assignment_weights,
            assignment_token_ids.detach(),
            local_ids.detach(),
            runtime.a_up,
            runtime.b_up,
            runtime.a_gate if runtime.a_gate is not None else empty,
            runtime.b_gate if runtime.b_gate is not None else empty,
            runtime.a_dn,
            runtime.b_dn,
            runtime.anchor_a_up,
            runtime.anchor_b_up,
            runtime.anchor_a_gate if runtime.anchor_a_gate is not None else empty,
            runtime.anchor_b_gate if runtime.anchor_b_gate is not None else empty,
            runtime.anchor_a_dn,
            runtime.anchor_b_dn,
            runtime.state,
            runtime.effective_scale,
        )
    return _cpu_reference_forward(
        runtime,
        expert_input,
        assignment_weights,
        assignment_token_ids,
        local_ids,
    )


def federated_relora_routed_forward(
    runtime: FederatedReLoRALayerRuntime,
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    n_tokens, top_k = indices.shape
    token_ids = (
        torch.arange(n_tokens, device=expert_input.device)
        .unsqueeze(1)
        .expand(-1, top_k)
        .reshape(-1)
    )
    return federated_relora_assignments_forward(
        runtime,
        expert_input,
        indices.reshape(-1),
        token_ids,
        weights.reshape(-1),
    )


@torch.compiler.disable
def federated_relora_routed_forward_tiled(
    runtime: FederatedReLoRALayerRuntime,
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    token_chunk: int,
) -> torch.Tensor:
    """Long-context expert token tiling (mesh.model.longctx
    ``expert_token_chunk``). Routing was already computed on the complete
    sequence. Only the token-independent expert MLP is tiled;
    attention/GDN2 still consume the full context. Autograd sums
    factor/owner gradients from every tile, with the original (global-loss)
    cotangent scale unchanged.

    This is a Dynamo graph boundary on purpose (the tiles drive the custom
    autograd op that mutates persistent FAA buffers) and is only reached when
    the tile is configured: the flag-off dispatch never sees the decorator."""
    token_chunk = int(token_chunk)
    if token_chunk <= 0:
        raise ValueError("token_chunk must be positive")
    n_tokens = indices.shape[0]
    if n_tokens <= token_chunk:
        return federated_relora_routed_forward(runtime, expert_input, indices, weights)
    return torch.cat([
        federated_relora_routed_forward(
            runtime, expert_input[start:start + token_chunk],
            indices[start:start + token_chunk], weights[start:start + token_chunk],
        )
        for start in range(0, n_tokens, token_chunk)
    ], dim=0)


class FederatedReLoRAAdamW:
    """Configurable adapter optimizer plus a 1/C full-rank owner optimizer."""

    def __init__(
        self,
        runtimes: list[FederatedReLoRALayerRuntime],
        config: FederatedReLoRAConfig,
        *,
        zeros_like=None,
    ) -> None:
        # ``zeros_like`` (default: torch.zeros_like) makes the zero moments.  A host that never
        # steps this optimizer (the MLX learner: its adapters are stepped on the device) passes
        # an allocator whose zeros take memory only where they are written.
        _moment_zeros = torch.zeros_like if zeros_like is None else zeros_like
        self.runtimes = list(runtimes)
        self.config = config
        self.moments: dict[
            int, tuple[torch.Tensor, torch.Tensor | None]
        ] = {}
        self.adapter_momentum_scales: dict[int, torch.Tensor] = {}
        self.steps: dict[int, torch.Tensor] = {}
        self.rewarm_lengths: dict[int, torch.Tensor] = {}
        self.rewarm_token_starts: dict[int, torch.Tensor] = {}
        self.rewarm_token_lengths: dict[int, torch.Tensor] = {}
        self.owner_muon_state: dict[
            tuple[int, str], dict[str, torch.Tensor]
        ] = {}
        # Per-row owner LR rewarm (B5 adoption ColdOptimizerContract):
        # (id(runtime), expert_id) -> [remaining_steps, total_steps]. An
        # adopted row's owner update is scaled by (1 - remaining/total)
        # until the ramp completes; empty = the historical step, exactly.
        self.owner_rewarm: dict[tuple[int, int], list[int]] = {}
        # Re-established owner damping (B5, MESH_PROMOTION_REWARM_CONTRIBUTION_*):
        # the adopted block's OUTWARD contribution weight ramps from this
        # floor to 1.0 over the same window; 1.0 = ramp off (inert).
        self.owner_contribution_floor: float = 1.0
        self._optimizer_steps = 0
        self._adapter_muon_telemetry_every = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_ADAPTER_MUON_TELEMETRY_EVERY",
                    "100",
                )
            ),
        )
        self._adapter_muon_group_layers = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_ADAPTER_MUON_GROUP_LAYERS",
                    "4",
                )
            ),
        )
        self._adapter_muon_last_stats = {
            "tangent_update_norm": 0.0,
            "tangent_alignment_mean": 0.0,
            "gram_condition_mean": 0.0,
            "gram_condition_max": 0.0,
            "factor_log_balance_abs_mean": 0.0,
            "eta_mean": 0.0,
        }
        # ---- adapter lane (WP2): box sync, fp32 masters, mixed moments ----
        # `adapter_reduce_group`: the box's local-rank process group (the trainer
        # hands over model_sync_group); None or a 1-rank group = no reduction.
        # `_adapter_collective`: test hook, (tensor, op, key) -> in-place reduce.
        self.adapter_reduce_group = None
        self._adapter_collective = None
        # theta B6: every K optimizer steps (0 = off) the box ranks all-gather a
        # deterministic digest of their adapter state (bf16 factors, fp32
        # masters, int8 first moments + scales, bf16 second moments) and report
        # how many ranks differ from the box's rank 0 (telemetry; no math).
        try:
            self._adapter_rank_digest_every = max(0, int(os.environ.get(
                "MESH_FEDERATED_RELORA_ADAPTER_RANK_DIGEST_EVERY", "256")))
        except ValueError:
            self._adapter_rank_digest_every = 0
        # the cadence gates a COLLECTIVE: agreed box-wide once (MAX over
        # [K, -K]) at the first synced lap; a disagreement disables it
        self._adapter_rank_digest_agreed: int | None = None
        self._adapter_rank_digest_laps = 0
        self.adapter_masters: dict[int, torch.Tensor] = {}
        self._adapter_master_generations: dict[int, torch.Tensor] = {}
        self.contract_logger = print
        self._lr_contract_logged = False
        self._box_sync_stats = {"bytes": 0, "ms": 0.0, "disagree_rows": 0, "resync_rows": 0, "identity_mismatch_rows": 0, "base_skew_rows": 0, "head_epoch_skew_rows": 0, "base_skew_max": 0, "base_skew_steps_max": 0, "active": 0}
        self._box_agree_ids: dict[int, torch.Tensor | None] = {}
        self._box_prev_agree: dict[int, torch.Tensor] = {}
        self._box_gen_tracked: dict[int, torch.Tensor] = {}
        self._box_resync_ids: dict[int, torch.Tensor] = {}
        # ---- A4 (R37 owner lane): coalesced box sync ---------------------
        # MESH_FEDERATED_RELORA_BOX_SYNC_COALESCE=0 restores the per-layer
        # legacy collectives byte for byte (rollback knob); 1 (default) folds
        # every layer's identity metadata into one min + one max collective,
        # the factor gradients into size-capped SUM buckets, the resync into
        # one broadcast per dtype, and every per-layer host sync into ONE
        # readback per step. See docs/ops/R37_OWNER_LANE.md.
        self._box_sync_coalesce = (
            os.environ.get(
                "MESH_FEDERATED_RELORA_BOX_SYNC_COALESCE", "1"
            ).strip()
            == "1"
        )
        try:
            bucket_mb = float(
                os.environ.get("MESH_FEDERATED_RELORA_BOX_SYNC_BUCKET_MB", "64")
                or 64
            )
        except (TypeError, ValueError):
            bucket_mb = 64.0
        self._box_sync_bucket_bytes = max(1, int(bucket_mb * 1024 * 1024))
        # The cap is a per-rank env read, so the box MIN-reduces it with the
        # identity metadata and every rank plans with the agreed value: two
        # ranks of one box that were launched with different caps would
        # otherwise build different numbers of buckets and mis-pair their
        # collectives (Review A4 round 1, P1 #1).
        self._box_sync_bucket_agreed: int | None = None
        self._box_sync_coalesce_agreed: bool | None = None
        # Persistent PINNED staging for the one host->device upload of the
        # step's identity metadata: a pageable `.to(device)` blocks the
        # training thread on the copy (Review A4 round 3, P2 #2). Safe to reuse
        # across steps because the step's readback syncs after the upload.
        self._box_host_staging: torch.Tensor | None = None
        self._box_sync_layout_cache: dict | None = None
        self._box_base_skew_streak_flat: torch.Tensor | None = None
        self._box_skew_crossed_mask: torch.Tensor | None = None
        self._box_resync_any = False
        self._box_resync_ids_host: dict[int, torch.Tensor] = {}
        # per-row streak of consecutive steps with base-version skew across the
        # box (an install that landed on some ranks only); a streak crossing
        # MESH_FEDERATED_RELORA_BOX_SKEW_ALARM_STEPS is printed (rate-limited)
        self._box_base_skew_streak: dict[int, torch.Tensor] = {}
        self._box_skew_alarms = 0
        self._box_skew_alarm_steps: int | None = None
        # leader-only evidence telemetry (WP11): cumulative since process start
        self._box_evidence_stats = {"leader_rows": 0, "skipped_rows": 0, "bytes_saved": 0}
        # ---- T8 (NEXT.md 5A): live adapter controls + telemetry -----------
        # `runtime_controls`: the trainer's RuntimeControls reader (polled and
        # broadcast at step top by TrainerControls; read here without polling
        # so every rank sees the identical installed document). None = the
        # sealed config values.
        self.runtime_controls = None
        self._ga_hold_masks: dict[int, torch.Tensor] = {}
        self._ga_step_stats = {"aligned": 0, "fallback": 0, "pending": 0, "waiting_agreement": 0}
        self._ga_hook_index = 0
        self._lorapro_dev_acc: torch.Tensor | None = None
        self._lorapro_stats = {
            "rows": 0,
            "ratio_sum": 0.0,
            "ratio_max": 0.0,
            "capped_rows_total": 0,
            "nonfinite_rows_total": 0,
            "active": 0,
            "ms": 0.0,
        }
        self._ga_first_fold_stats = {"count": 0, "cos_sum": 0.0, "cos_min": 1.0}
        self._ga_log_lines = 0
        adamw_mixed = (
            config.adapter_optimizer == "adamw"
            and config.adapter_adamw_moment_dtype == "int8_bf16"
        )
        for runtime in self.runtimes:
            self.steps[id(runtime)] = torch.zeros(
                runtime.n_experts, dtype=torch.int64, device=runtime.state.device
            )
            self.rewarm_lengths[id(runtime)] = torch.zeros_like(self.steps[id(runtime)])
            self.rewarm_token_starts[id(runtime)] = torch.zeros_like(self.steps[id(runtime)])
            self.rewarm_token_lengths[id(runtime)] = torch.zeros_like(self.steps[id(runtime)])
            self._adapter_master_generations[id(runtime)] = (
                runtime.head_generation_view().clone()
            )
            for parameter in runtime.parameters:
                int8_momentum = (
                    config.adapter_optimizer == "lora_muon"
                    and config.adapter_muon_momentum_dtype == "int8"
                )
                momentum_dtype = (
                    torch.int8
                    if (int8_momentum or adamw_mixed)
                    else torch.bfloat16
                    if config.adapter_optimizer == "lora_muon"
                    and config.adapter_muon_momentum_dtype == "bf16"
                    and parameter.device.type == "cuda"
                    else torch.float32
                )
                self.moments[id(parameter)] = (
                    _moment_zeros(parameter, dtype=momentum_dtype),
                    (
                        _moment_zeros(
                            parameter,
                            dtype=(torch.bfloat16 if adamw_mixed else torch.float32),
                        )
                        if config.adapter_optimizer == "adamw"
                        else None
                    ),
                )
                if config.adapter_optimizer == "adamw" and config.adapter_master_fp32:
                    self.adapter_masters[id(parameter)] = (
                        parameter.detach().to(torch.float32).clone()
                    )
                if int8_momentum or adamw_mixed:
                    elements = int(parameter[0].numel())
                    blocks = (
                        elements + config.adapter_muon_state_block_size - 1
                    ) // config.adapter_muon_state_block_size
                    self.adapter_momentum_scales[id(parameter)] = torch.zeros(
                        (int(parameter.shape[0]), blocks),
                        dtype=torch.float32,
                        device=parameter.device,
                    )
        self.last_metrics: dict[str, float | int] = {}
        # MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1: land the owner's full-rank
        # master update OFF the training thread (owner-box MFU, 2026-09-05;
        # mesh/model/federated_relora_owner_lane.py). Read once here so the
        # residency of the owner Muon state (pinned host memory under the
        # lane) is fixed for the process. Default off: the synchronous path
        # below is byte-for-byte the shipped behaviour.
        self._owner_lane = None
        self._owner_lane_stage: dict[tuple[int, str, str], torch.Tensor] = {}
        self._owner_step_thread_ms = 0.0
        self._owner_lane_wait_ms_step = 0.0
        # Jobs submitted this step whose host go-signal is still unset, and
        # the compute device whose stream carries their copies. Released by
        # _release_owner_lane() on the TRAINING thread after a CUDA event
        # sync -- the worker never touches CUDA (graph-capture safety, see
        # federated_relora_owner_lane.py).
        self._owner_lane_unreleased: list = []
        self._owner_lane_release_devices: set = set()
        self._owner_lane_all_devices: set = set()
        self._owner_lane_release_sync_ms = 0.0
        self._owner_grads_prereduced = False
        # r37 A6 owner step cadence (config.owner_step_every, live entry
        # `owner_step_every`). TRANSIENT: none of it is checkpointed; a restart
        # opens a fresh window.
        #   _owner_step_every_live    the live override (None = the sealed value)
        #   _owner_step_every_active  the K the OPEN window was opened with (a
        #                             live change lands when the window closes)
        #   _owner_step_window        steps accumulated in the open window (0 =
        #                             closed: the parameter grads are consumed)
        #   _owner_grad_accumulators  id(runtime) -> (fp32 banks per projection,
        #                             touched-slot union) for the OWNED rows only,
        #                             allocated lazily on the first deferred step
        self._owner_step_every_live: int | None = None
        # This lap's P3 token scales (touched rows) and P5 owned-row token
        # shares (NaN = the layer routed nothing), reduced once for telemetry.
        self._owner_token_scales: list[torch.Tensor] = []
        self._owner_token_share_rows: list[torch.Tensor] = []
        self._owner_step_every_active = int(config.owner_step_every)
        self._owner_step_window = 0
        self._owner_grad_accumulators: dict[
            int, tuple[list[torch.Tensor], torch.Tensor]
        ] = {}
        self._owner_step_skipped_total = 0
        # Window ACTIVITY (id(runtime) -> int64 per expert): the routing counts
        # of the window's earlier steps, folded into step_assignment_counts at
        # the lap so the active set is the union. Kept apart from
        # step_assignment_counts, which stays PER STEP: the nonfinite guard's
        # rollback (`discard_step`) subtracts only the rejected step's credit.
        self._window_assignment_counts: dict[int, torch.Tensor] = {}
        # Pending ACCEPTED credit (id(runtime) -> int64 per expert): the same
        # counts, but this is the box-member lifetime ledger's input (the
        # member-count collective at the lap) and is NEVER dropped by a window
        # discard -- a discarded window's steps were accepted forwards. Only a
        # managed reset of a row drops the row's pending credit (its local
        # anchor moved past those steps). `_window_member_extra` carries the
        # difference (credit - activity) from the lap's fold to its collective.
        self._window_pending_credit: dict[int, torch.Tensor] = {}
        self._window_member_extra: dict[int, torch.Tensor] = {}
        # Head-generation snapshot at the window's first step (K>1 only): at
        # the lap a row whose generation moved since was replaced by an outside
        # writer (install/repair/restore) and its accumulated grad is dropped.
        # A MANAGED reset (reset_rows / reset_expert_state) drops the row's
        # grads itself and queues the row for a snapshot REFRESH at the next
        # step (the reset's own bump is then the baseline, so a later outside
        # replacement in the same window is still detected -- Review r2 #2).
        self._window_generations: dict[int, torch.Tensor] = {}
        self._window_reset_pending: dict[int, set[int]] = {}
        if os.environ.get(
            "MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD", "0"
        ) == "1" and any(
            runtime.owner_full_enabled
            and not getattr(runtime, "owner_full_step_disabled", False)
            for runtime in self.runtimes
        ):
            # (pure-ReLoRA owners submit no owner-master work: no lane)
            from mesh.model.federated_relora_owner_lane import OwnerMasterLane

            self._owner_lane = OwnerMasterLane()
            for runtime in self.runtimes:
                # Master readers that cannot reach the optimizer (checkpoint
                # expert export in moe_offload, the B5 adoption rebind)
                # fence through the offload state.
                runtime.state.owner_master_fence = self.drain_owner_lane

    @property
    def owner_lane_enabled(self) -> bool:
        return self._owner_lane is not None

    def drain_owner_lane(self, *, timeout_s: float | None = None) -> float:
        """Land every in-flight owner master update (no-op when idle).

        Every consumer of the owner masters / owner optimizer state calls
        this first -- folds (stage_owner_full_target, _apply_owner_delta,
        _requantize_item, _canonical_carry_row), checkpoints (state_dict /
        load_state_dict), the checkpoint expert export and adoption
        rebinds -- so no reader ever sees a master with a step still in
        flight. Returns the milliseconds blocked; re-raises a landing
        failure on the calling (training) thread.
        """
        lane = self._owner_lane
        if lane is None:
            return 0.0
        if timeout_s is None:
            timeout_s = float(
                os.environ.get("MESH_FEDERATED_RELORA_OWNER_LANE_DRAIN_S", "300")
                or 300
            )
        try:
            self._release_owner_lane(timeout_s=timeout_s)
            waited = lane.drain(timeout_s=timeout_s)
        except (OwnerMasterLaneFailed, OwnerMasterLaneTimeout):
            # Fatal-and-fenced (Review round two, #3/#4): no DMA may be left
            # in flight against the staging buffers / pinned state when
            # the caller unwinds; the lane stays poisoned.
            self._owner_lane_fence_devices()
            raise
        self._owner_lane_wait_ms_step += waited
        return waited

    def _owner_lane_fence_devices(self) -> None:
        """Device-wide synchronize of every compute device the lane ever
        used (failure path only; never on the hot path). Patchable."""
        for device in list(self._owner_lane_all_devices):
            if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(device)
                except Exception as err:  # noqa: BLE001 - best effort on a dying rank
                    print(f"[owner-lane] fence {device} failed: {err!r}", flush=True)

    def pre_capture_fence(self) -> float:
        """Call on the training thread BEFORE every CUDA-graph capture.

        Lands every in-flight owner master update (release after the
        training thread's own CUDA event sync + drain of the worker), so
        during the capture the lane is idle: no landing runs, and every
        pinned async copy the lane enqueued on the training stream has
        completed. The worker never issues CUDA calls in any case, and its
        landings hold CAPTURE_GATE.background(), so this is belt and
        braces -- cheap (captures are rare, landings take milliseconds).
        Returns the milliseconds blocked.
        """
        return self.drain_owner_lane()

    def _owner_lane_ready_marker(self, device: torch.device):
        """A CUDA event recorded on the current stream of ``device`` --
        synchronized by the TRAINING thread only (never by the worker).
        Patchable in tests (CPU fixtures never reach it)."""
        marker = torch.cuda.Event()
        marker.record(torch.cuda.current_stream(device))
        return marker

    def _release_owner_lane(self, *, timeout_s: float | None = None) -> None:
        """Host go-signal for this step's lane jobs: wait (on THIS thread,
        outside any capture) for the stream that carries their D2H/H2D
        copies, then release them to the worker. Idempotent.

        Device provenance survives a failed sync (Review round two, #2):
        the device set and the jobs are kept until every marker
        synchronized, so a later drain retries the fence instead of
        releasing over an incomplete DMA; on failure the devices are
        fenced before re-raising. With ``timeout_s`` the marker is polled
        (``query``) and a stalled GPU poisons the lane (teardown path).
        """
        lane = self._owner_lane
        if lane is None or not self._owner_lane_unreleased:
            return
        # A poisoned lane never releases (and never re-polls a stalled
        # marker): the failure is re-raised at once, jobs stay unreleased.
        lane.raise_if_failed()
        devices = set(self._owner_lane_release_devices)
        t0 = time.perf_counter()
        try:
            for device in devices:
                # One marker per compute device whose current stream carries
                # this step's copies (never the bare current_stream() of
                # whatever device is current).
                if getattr(device, "type", None) != "cuda":
                    continue
                marker = self._owner_lane_ready_marker(device)
                if timeout_s is None:
                    marker.synchronize()
                    continue
                deadline = t0 + float(timeout_s)
                while not marker.query():
                    if time.perf_counter() >= deadline:
                        lane.poison(
                            f"owner-lane release marker on {device} not complete "
                            f"after {float(timeout_s):.1f}s",
                            surfaced=True,
                        )
                        raise OwnerMasterLaneTimeout(
                            f"owner-lane release marker on {device} not complete "
                            f"after {float(timeout_s):.1f}s; lane poisoned"
                        )
                    time.sleep(0.001)
        except BaseException:
            self._owner_lane_fence_devices()
            raise
        self._owner_lane_release_sync_ms += (time.perf_counter() - t0) * 1000.0
        self._owner_lane_release_devices.clear()
        jobs, self._owner_lane_unreleased = self._owner_lane_unreleased, []
        for job in jobs:
            lane.release(job)

    def close(self, timeout_s: float = 60.0) -> None:
        """Land what is queued and stop the lane worker, end-to-end bounded
        by ``timeout_s`` (Review round two, #4): the release marker is
        polled, the drain is timed, a timeout poisons the lane and fences
        the device; the worker is then stopped. Idempotent."""
        lane = self._owner_lane
        if lane is None:
            return
        t0 = time.perf_counter()
        try:
            self._release_owner_lane(timeout_s=timeout_s)
        except (OwnerMasterLaneFailed, OwnerMasterLaneTimeout) as err:
            print(f"[owner-lane] close: {err}", flush=True)
            lane.poison(f"close: {err}")
        except BaseException as err:  # noqa: BLE001 - teardown must finish
            print(f"[owner-lane] close: release failed: {err!r}", flush=True)
            lane.poison(f"close: {err!r}")
        try:
            lane.close(timeout_s=max(0.0, timeout_s - (time.perf_counter() - t0)))
        except OwnerMasterLaneFailed as err:
            print(f"[owner-lane] close: {err}", flush=True)
        finally:
            self._owner_lane_fence_devices()

    def _owner_state_zeros(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        compute_device: torch.device,
    ) -> torch.Tensor:
        """Owner optimizer state allocation. Under the lane a host-resident
        state is PINNED so its per-step H2D/D2H copies are asynchronous
        (same shape/dtype/bytes; residency only)."""
        device = torch.device(device)
        pin = bool(
            self._owner_lane is not None
            and device.type == "cpu"
            and torch.device(compute_device).type == "cuda"
            and torch.cuda.is_available()
        )
        return torch.zeros(shape, dtype=dtype, device=device, pin_memory=pin)

    def _owner_lane_staging(
        self,
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        name: str,
        *,
        dtype: torch.dtype,
        trailing_shape: tuple[int, ...],
        rows: int,
        pin: bool,
    ) -> torch.Tensor:
        """Persistent host staging buffer for one (layer, projection, use):
        pinned when the compute device is CUDA so the copies through it are
        truly asynchronous. Sized for every owned row; a step uses the first
        ``touched`` rows. Reused every step -- the previous job for this
        layer must have landed (`wait_runtime`) before reuse, which
        `_step_owner_full_muon_lane` guarantees."""
        key = (id(runtime), projection, name)
        shape = (int(rows),) + tuple(int(s) for s in trailing_shape)
        buffer = self._owner_lane_stage.get(key)
        if (
            buffer is not None
            and tuple(buffer.shape) == shape
            and buffer.dtype == dtype
            and bool(buffer.is_pinned()) == bool(pin)
        ):
            return buffer
        buffer = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=bool(pin))
        self._owner_lane_stage[key] = buffer
        return buffer

    def zero_grad(self) -> None:
        """Top of the training step. Under owner step cadence (A6) an OPEN
        window carries the adapter factor grads, the owner accumulators and
        the step assignment credit into the next step untouched: the trainer
        calls this every step, the grads are consumed only at the lap."""
        if self.grads_carried():
            # the step's routing credit was folded into the window activity
            # by the deferred step; the per-step counter restarts
            for runtime in self.runtimes:
                runtime.zero_step_assignments()
            return
        for runtime in self.runtimes:
            for parameter in runtime.parameters:
                parameter.grad = None
            runtime.zero_owner_grad()
            runtime.zero_step_assignments()

    # ------------------------------------------------------------------
    # r37 A6: owner step cadence
    # ------------------------------------------------------------------
    def grads_carried(self) -> bool:
        """True while an accumulation window is open: the factor ``.grad``
        buffers (and the owner accumulators / step assignment credit) hold
        earlier steps' gradients and must not be zeroed by anyone."""
        return self._owner_step_window > 0

    def carried_parameter_ids(self) -> set[int]:
        """id() of every factor Parameter whose ``.grad`` buffer carries an
        open window (empty when no window is open): the trainer's graph
        capture / eviction helpers PRESERVE those buffers instead of zeroing /
        detaching them, so a rank-local capture decision never touches the
        window counter (Review r2 #1)."""
        if not self.grads_carried():
            return set()
        return {id(p) for runtime in self.runtimes for p in runtime.parameters}

    def set_owner_step_every(self, every: int | None) -> None:
        """Live sink (runtime_controls entry ``owner_step_every``): None restores
        the sealed value. Latched only; the value takes effect when the OPEN
        window closes (the next lap), never mid-window, so a window is always
        stepped with the K it was opened with."""
        if every is None:
            self._owner_step_every_live = None
            return
        value = int(every)
        if value < 1:
            raise ValueError("owner_step_every must be >= 1")
        self._owner_step_every_live = value

    def effective_owner_step_every(self) -> int:
        live = self._owner_step_every_live
        return int(self.config.owner_step_every if live is None else live)

    def owner_step_window(self) -> int:
        return int(self._owner_step_window)

    def owner_accum_in_bank(self) -> bool:
        """True in the default ``owner_accum_dtype=bf16`` mode: deferred owned
        gradients accumulate IN the owner bank (no side buffer)."""
        return str(self.config.owner_accum_dtype) != "fp32"

    def owner_window_carried(self) -> bool:
        """The explicit 'carried' marker for boundary readers of the owner
        banks (adoption commit / demote): True while an open window holds
        earlier steps' owned gradients IN the bank (in-bank mode). In fp32
        mode the bank is empty between steps and this is False."""
        return self.grads_carried() and self.owner_accum_in_bank()

    def _owner_grad_accumulator_bytes(self) -> int:
        total = 0
        for banks, touched in self._owner_grad_accumulators.values():
            total += sum(int(b.numel()) * int(b.element_size()) for b in banks)
            total += int(touched.numel()) * int(touched.element_size())
        return total

    @torch.no_grad()
    def _owner_window_accumulators(
        self, runtime: FederatedReLoRALayerRuntime
    ) -> tuple[list[torch.Tensor], torch.Tensor] | None:
        """The runtime's fp32 owner-gradient accumulators (owned rows only),
        allocated lazily: bank.shape x fp32 per projection + one bool per
        owned slot. Zeroed after every lap, dropped by ``remap_owner_rows``."""
        if not runtime.owner_full_enabled:
            return None
        banks = runtime.owner_gradient_tensors
        if not banks:
            return None
        entry = self._owner_grad_accumulators.get(id(runtime))
        if entry is not None and all(
            a.shape == b.shape for a, b in zip(entry[0], banks, strict=True)
        ):
            return entry
        entry = (
            [torch.zeros(b.shape, dtype=torch.float32, device=b.device) for b in banks],
            torch.zeros_like(runtime.owner_grad_touched),
        )
        self._owner_grad_accumulators[id(runtime)] = entry
        return entry

    @torch.no_grad()
    def _owner_window_defer(self) -> None:
        """A non-lap step: fold this step's owner banks into the fp32
        accumulators (touched slots OR-ed) and clear the banks, so the next
        forward's grouped_wgrad accumulates into zero exactly as today and the
        boundary invariant ``owner_grad_touched == 0`` (adoption commit) holds
        between steps. The adapter factor grads stay in ``parameter.grad``."""
        for runtime in self.runtimes:
            activity = self._window_assignment_counts.get(id(runtime))
            if activity is None:
                activity = torch.zeros_like(runtime.step_assignment_counts)
                self._window_assignment_counts[id(runtime)] = activity
            activity.add_(runtime.step_assignment_counts)
            credit = self._window_pending_credit.get(id(runtime))
            if credit is None:
                credit = torch.zeros_like(runtime.step_assignment_counts)
                self._window_pending_credit[id(runtime)] = credit
            credit.add_(runtime.step_assignment_counts)
        if self.owner_accum_in_bank():
            # Default: the bank IS the accumulator. grouped_wgrad adds the next
            # step's rows into it and ORs the touched mask, exactly as it sums
            # the micro-batches of one step; nothing to move, nothing to clear.
            return
        for runtime in self.runtimes:
            entry = self._owner_window_accumulators(runtime)
            if entry is None:
                continue
            banks, touched = entry
            for accumulator, bank in zip(banks, runtime.owner_gradient_tensors, strict=True):
                accumulator.add_(bank.to(torch.float32))
            touched.logical_or_(runtime.owner_grad_touched)
            # token counts are window totals (not a bank): they stay in place
            runtime.zero_owner_grad(keep_tokens=True)

    @torch.no_grad()
    def _owner_window_close(self, steps: int) -> None:
        """The lap step of a K>1 window: replace every gradient by its MEAN
        over the window's ``steps`` steps -- adapter factor grads in place (the
        bf16/fp32 buffer the trainer accumulated into), owner banks from the
        fp32 accumulators (cast once to the bank dtype), touched = the union.
        The accumulators are zeroed here (kept allocated: freeing them would
        return nothing at the forward/backward peak of the next window)."""
        scale = 1.0 / float(steps)
        for runtime in self.runtimes:
            activity = self._window_assignment_counts.get(id(runtime))
            if activity is not None:
                # the lap's active set is the union over the window; the
                # box-member ledger additionally receives the accepted credit
                # of steps whose activity a discard dropped (Review r2 #3)
                runtime.step_assignment_counts.add_(activity)
                self._owner_window_flush_credit(runtime, activity)
                activity.zero_()
            for parameter in runtime.parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            self._owner_window_drop_stale_rows(runtime)
            if not runtime.owner_full_enabled:
                continue
            if self.owner_accum_in_bank():
                for bank in runtime.owner_gradient_tensors:
                    bank.mul_(scale)
                continue
            entry = self._owner_grad_accumulators.get(id(runtime))
            if entry is None:
                # fp32 mode with no side accumulator (dropped by an adoption
                # rebind mid-window): the earlier steps contributed zero, the
                # bank holds only the lap step's rows -- still a window mean.
                for bank in runtime.owner_gradient_tensors:
                    bank.mul_(scale)
                continue
            banks, touched = entry
            for accumulator, bank in zip(banks, runtime.owner_gradient_tensors, strict=True):
                if accumulator.shape != bank.shape:
                    continue
                accumulator.add_(bank.to(torch.float32)).mul_(scale)
                bank.copy_(accumulator.to(bank.dtype))
                accumulator.zero_()
            runtime.owner_grad_touched.logical_or_(touched)
            touched.zero_()
        # the window is consumed: the generation snapshot belongs to it (the
        # next window re-snapshots at its first step)
        self._window_generations = {}
        self._window_reset_pending = {}

    @torch.no_grad()
    def discard_owner_step_window(self) -> None:
        """Drop an open window's accumulated gradients (nonfinite-guard skip,
        checkpoint load): adapter factor grads zeroed IN PLACE (the buffers
        stay attached for captured graphs), owner banks + accumulators
        zeroed, step assignment credit cleared, window counter reset. A
        closed window (K=1, or right after a lap) has nothing to drop."""
        if self._owner_step_window == 0:
            return
        for runtime in self.runtimes:
            for parameter in runtime.parameters:
                if parameter.grad is not None:
                    parameter.grad.zero_()
            entry = self._owner_grad_accumulators.get(id(runtime))
            if entry is not None:
                for accumulator in entry[0]:
                    accumulator.zero_()
                entry[1].zero_()
            runtime.zero_owner_grad()
            activity = self._window_assignment_counts.get(id(runtime))
            if activity is not None:
                activity.zero_()
        # The per-step credit ledgers are NOT touched here: the guard already
        # rolled back the rejected step's own credit (`discard_step`), and the
        # earlier accepted steps keep theirs (their forwards happened) -- their
        # pending box-member credit (`_window_pending_credit`) stays queued
        # and reaches the ledger at the next lap.
        self._window_generations.clear()
        self._window_reset_pending.clear()
        self._owner_step_window = 0

    @torch.no_grad()
    def discard_owner_window_layer(self, runtime: FederatedReLoRALayerRuntime) -> None:
        """Adoption commit / demotion of this layer's owner block mid-window:
        drop the layer's OWNER accumulation (bank + touched in in-bank mode,
        the fp32 side accumulators otherwise) BEFORE the rebind, so the
        rebind's `owner_grad_touched == 0` fence holds and no partially
        committed transition can be left behind. The adapter lane's window is
        untouched; the lap still divides by the window length."""
        if self._owner_step_window == 0 or not runtime.owner_full_enabled:
            return
        runtime.zero_owner_grad()
        self._owner_grad_accumulators.pop(id(runtime), None)

    @torch.no_grad()
    def _owner_window_open_snapshot(self) -> None:
        """First step of a K>1 window: remember every head's write generation
        so the lap can tell an OUTSIDE replacement from a managed reset."""
        self._window_generations = {
            id(runtime): runtime.head_generation_view().clone() for runtime in self.runtimes
        }
        self._window_reset_pending = {}

    @torch.no_grad()
    def _owner_window_refresh_reset_rows(self) -> None:
        """Top of every step of an open K>1 window: rows a managed reset
        handled since the last step take the reset's generation as their
        baseline. The reset ran between steps, so its bump is complete here;
        any LATER bump (an outside replacement) still trips the lap check."""
        if not self._window_reset_pending:
            return
        for runtime in self.runtimes:
            rows = self._window_reset_pending.get(id(runtime))
            opened = self._window_generations.get(id(runtime))
            if not rows or opened is None:
                continue
            index = torch.tensor(sorted(rows), dtype=torch.long)
            current = runtime.head_generation_view().to(opened.device)
            opened[index] = current[index]
        self._window_reset_pending = {}

    @torch.no_grad()
    def _owner_window_drop_stale_rows(self, runtime: FederatedReLoRALayerRuntime) -> None:
        """At the lap of a K>1 window: a row whose head generation moved since
        the window opened WITHOUT a managed reset (`_owner_window_discard_rows`
        marked it handled) had its factor replaced by a writer outside the
        optimizer; the window's mean gradient for it was taken against the old
        factor -- drop it. Independent of fp32 master allocation."""
        opened = self._window_generations.get(id(runtime))
        if opened is None:
            return
        current = runtime.head_generation_view()
        stale = current != opened.to(current.device)
        if not bool(stale.any()):
            return
        ids = stale.nonzero(as_tuple=True)[0].to(runtime.state.device)
        for parameter in runtime.parameters:
            if parameter.grad is not None:
                parameter.grad.index_fill_(0, ids, 0)

    @torch.no_grad()
    def _owner_window_discard_rows(
        self, runtime: FederatedReLoRALayerRuntime, expert_ids
    ) -> None:
        """A head or master REPLACEMENT mid-window (reseed, restart, wrong-base
        reset, freeze/unfreeze): the rows' accumulated gradients were taken
        against the old factors and would land on the re-rooted ones at the
        lap -- drop exactly those rows (adapter grads and, for owned experts,
        the owner accumulator slot). The rows' PENDING box-member credit is
        dropped whether or not gradient accumulation is open: a discard keeps
        credit behind on a closed window, and the reset moves the row's local
        anchor past it (Review r3 #2). Otherwise a no-op on a closed window."""
        ids = [int(e) for e in expert_ids]
        if not ids:
            return
        credit = self._window_pending_credit.get(id(runtime))
        if credit is not None:
            credit[ids] = 0
        if self._owner_step_window == 0:
            return
        for parameter in runtime.parameters:
            if parameter.grad is not None:
                parameter.grad[ids] = 0
        activity = self._window_assignment_counts.get(id(runtime))
        if activity is not None:
            activity[ids] = 0
        self._window_reset_pending.setdefault(id(runtime), set()).update(ids)
        if not runtime.owner_full_enabled:
            return
        slots = [
            slot for slot, expert in enumerate(runtime.owner_expert_ids) if int(expert) in ids
        ]
        if not slots:
            return
        runtime.owner_grad_tokens[slots] = 0
        if self.owner_accum_in_bank():
            for bank in runtime.owner_gradient_tensors:
                bank[slots] = 0
            runtime.owner_grad_touched[slots] = False
            return
        entry = self._owner_grad_accumulators.get(id(runtime))
        if entry is not None:
            slots = [slot for slot in slots if slot < int(entry[1].shape[0])]
            for accumulator in entry[0]:
                accumulator[slots] = 0
            entry[1][slots] = False

    @torch.no_grad()
    def _owner_window_flush_credit(
        self, runtime: FederatedReLoRALayerRuntime, activity: torch.Tensor | None
    ) -> None:
        """Every lap, whatever the window length: hand the outstanding pending
        credit (minus the activity the lap already folded into the step
        counts) to this lap's member-count collectives, then clear it. A
        one-step window (K=1) entered with credit left by a discard flushes
        it here too (Review r3 #3); with nothing outstanding nothing is
        recorded and `_box_member_step_counts` keeps the tensor identity."""
        credit = self._window_pending_credit.get(id(runtime))
        if credit is None:
            return
        extra = credit if activity is None else credit - activity
        if bool(extra.any()):
            self._window_member_extra[id(runtime)] = extra.clone()
        credit.zero_()

    def _box_member_step_counts(self, runtime: FederatedReLoRALayerRuntime) -> torch.Tensor:
        """The lap's input to the box-member lifetime ledger: this step's
        counts plus the window's accepted credit, INCLUDING the steps whose
        gradient activity a discard dropped. K=1 / no window: the step counts
        tensor itself (bitwise the legacy path)."""
        extra = self._window_member_extra.get(id(runtime))
        if extra is None:
            return runtime.step_assignment_counts
        return runtime.step_assignment_counts + extra.to(runtime.step_assignment_counts.dtype)

    def _owner_cadence_metrics(self, *, skipped: bool) -> dict[str, float | int]:
        return {
            "relora_owner_step_every": int(self._owner_step_every_active),
            "relora_owner_step_every_live": int(self.effective_owner_step_every()),
            "relora_owner_step_skipped": int(skipped),
            "relora_owner_step_skipped_total": int(self._owner_step_skipped_total),
            "relora_owner_step_window": int(self._owner_step_window),
            "relora_owner_grad_accumulator_bytes": self._owner_grad_accumulator_bytes(),
            "relora_owner_accum_in_bank": int(self.owner_accum_in_bank()),
        }

    # Lap-only cost keys: a skipped step reports them as 0 (no lap ran).
    _OWNER_CADENCE_ZEROED_KEYS = (
        "relora_adapter_optimizer_ms",
        "relora_owner_step_ms",
        "relora_owner_lane_wait_ms",
        "relora_owner_lane_release_sync_ms",
        "relora_adapter_reduce_ms",
        "relora_adapter_reduce_bytes",
        "relora_adapter_resync_rows",
        "relora_adapter_epoch_disagree_rows",
        "relora_owner_full_active_experts",
        "relora_owner_full_update_norm",
        "relora_owner_full_gradient_d2h_bytes",
        "relora_owner_full_d2h_bytes",
        "relora_adapter_active_experts",
        "relora_adapter_frozen_rows",
        "relora_lorapro_ms",
        "relora_lorapro_rows",
        "relora_ga_align_ms",
        "relora_ga_aligned_rows",
        "relora_ga_fallback_rows",
    )

    # Every key a lap row carries (the literal in step() + the optimality
    # block), with its zero value: the deferred-row schema before the first
    # lap. tests/test_federated_relora_owner_cadence.py pins this against a
    # real lap row so the two cannot drift.
    _LAP_ROW_FLOAT_KEYS = (
        "relora_adapter_grad_norm", "relora_adapter_clip_coefficient",
        "relora_adapter_live_grad_norm", "relora_adapter_full_grad_norm",
        "relora_adapter_muon_tangent_update_norm", "relora_adapter_muon_tangent_alignment_mean",
        "relora_adapter_muon_gram_condition_mean", "relora_adapter_muon_gram_condition_max",
        "relora_adapter_muon_factor_log_balance_abs_mean", "relora_adapter_muon_eta_mean",
        "relora_owner_full_grad_norm", "relora_owner_full_clip_coefficient", "relora_owner_full_update_norm",
        "relora_owner_token_scale_mean", "relora_owner_token_scale_min",
        "relora_owner_row_token_share_mean", "relora_owner_row_token_share_min",
        "relora_owner_step_ms", "relora_owner_lane_wait_ms", "relora_owner_lane_last_land_ms",
        "relora_owner_lane_last_release_wait_ms", "relora_owner_lane_release_sync_ms",
        "relora_owner_lane_land_ms_total", "relora_owner_lane_landed", "relora_owner_lane_errors",
        "relora_lr_lane", "relora_lr_adapter_ratio", "relora_lr_adapter_applied",
        "relora_lr_adapter_effective_mean", "relora_lr_adapter_effective_min", "relora_lr_adapter_effective_max",
        "relora_adapter_reduce_ms", "relora_adapter_optimizer_ms",
        "relora_ga_first_fold_cos_mean", "relora_ga_first_fold_cos_min", "relora_ga_align_ms",
        "relora_lorapro_norm_ratio_mean", "relora_lorapro_norm_ratio_max", "relora_lorapro_ms",
    )
    _LAP_ROW_INT_KEYS = (
        "relora_adapter_parameter_tensors", "relora_adapter_frozen_rows", "relora_adapter_gradient_tensors",
        "relora_adapter_live_rows",
        "relora_adapter_missing_gradient_tensors", "relora_adapter_active_experts",
        "relora_adapter_optimizer_adamw", "relora_adapter_optimizer_lora_muon",
        "relora_adapter_optimizer_state_bytes", "relora_total_assignment_counts_sum",
        "relora_adapter_muon_telemetry_collected", "relora_adapter_muon_group_layers",
        "relora_owner_full_active_experts", "relora_owner_full_gradient_d2h_bytes", "relora_owner_full_d2h_bytes",
        "relora_owner_token_scaled_rows_below_0p5", "relora_owner_rows_below_0p2_fair",
        "relora_owner_optimizer_scaled_muon", "relora_owner_optimizer_normuon",
        "relora_owner_muon_state_bytes", "relora_owner_muon_state_device_bytes",
        "relora_owner_lane_enabled", "relora_owner_lane_pending",
        "relora_adapter_box_sync", "relora_adapter_reduce_bytes", "relora_adapter_epoch_disagree_rows",
        "relora_adapter_resync_rows", "relora_adapter_head_identity_mismatch_rows",
        "relora_adapter_base_version_skew_rows", "relora_adapter_base_version_skew_max",
        "relora_adapter_base_skew_steps_max", "relora_adapter_head_epoch_skew_rows",
        "relora_adapter_evidence_leader_rows", "relora_adapter_evidence_skipped_rows",
        "relora_adapter_evidence_bytes_saved", "relora_adapter_master_fp32", "relora_adapter_master_bytes",
        "relora_adapter_reseed_ga", "relora_ga_aligned_rows", "relora_ga_fallback_rows", "relora_ga_pending_rows",
        "relora_ga_waiting_agreement_rows", "relora_ga_aligned_total", "relora_ga_fallback_no_tokens_total",
        "relora_ga_fallback_no_sample_total", "relora_ga_fallback_not_agreed_total",
        "relora_ga_fallback_nonfinite_total", "relora_ga_first_fold_count", "relora_ga_bank_bytes",
        "relora_ga_lazy_enabled_total", "relora_ga_hook_calls", "relora_ga_first_fold_anchor_moved_total",
        "relora_adapter_grad_correction_lorapro", "relora_lorapro_rows", "relora_lorapro_capped_rows_total",
        "relora_lorapro_nonfinite_rows_total",
    )

    @torch.no_grad()
    def _owner_token_metrics(self) -> dict[str, float | int]:
        """P3 scale factor (mean/min over touched rows, rows below 0.5) and
        P5 owned-row token share vs fair (min/mean, rows below 0.2) for this
        rank's lap: one host read for all six values."""
        empty = torch.zeros(0, dtype=torch.float32)
        scales = (
            torch.cat([t.float() for t in self._owner_token_scales]).cpu()
            if self._owner_token_scales else empty
        )
        shares = (
            torch.cat([t.float() for t in self._owner_token_share_rows]).cpu()
            if self._owner_token_share_rows else empty
        )
        shares = shares[~torch.isnan(shares)]
        return {
            "relora_owner_token_scale_mean": float(scales.mean()) if scales.numel() else 1.0,
            "relora_owner_token_scale_min": float(scales.min()) if scales.numel() else 1.0,
            "relora_owner_token_scaled_rows_below_0p5": int((scales < 0.5).sum()),
            "relora_owner_row_token_share_mean": float(shares.mean()) if shares.numel() else 0.0,
            "relora_owner_row_token_share_min": float(shares.min()) if shares.numel() else 0.0,
            "relora_owner_rows_below_0p2_fair": int((shares < 0.2).sum()),
        }

    def _lap_row_template(self) -> dict[str, float | int]:
        row: dict[str, float | int] = {key: 0.0 for key in self._LAP_ROW_FLOAT_KEYS}
        row.update({key: 0 for key in self._LAP_ROW_INT_KEYS})
        # the config-derived constants a lap reports
        row["relora_adapter_optimizer_adamw"] = int(self.config.adapter_optimizer == "adamw")
        row["relora_adapter_optimizer_lora_muon"] = int(self.config.adapter_optimizer == "lora_muon")
        row["relora_adapter_muon_group_layers"] = int(self._adapter_muon_group_layers)
        row["relora_owner_optimizer_scaled_muon"] = int(self.config.owner_optimizer == "scaled_muon")
        row["relora_owner_optimizer_normuon"] = int(self.config.owner_optimizer == "normuon")
        row["relora_owner_lane_enabled"] = int(self._owner_lane is not None)
        row["relora_lr_adapter_ratio"] = self.effective_adapter_lr_ratio()
        row["relora_adapter_master_fp32"] = int(bool(self.adapter_masters))
        row["relora_adapter_master_bytes"] = self._adapter_master_bytes()
        row["relora_adapter_reseed_ga"] = int(self.live_adapter_reseed_mode() == "ga")
        row["relora_adapter_grad_correction_lorapro"] = int(self.live_adapter_grad_correction_mode() == "lorapro")
        row["relora_lorapro_norm_ratio_mean"] = 1.0
        return row

    @torch.no_grad()
    def _live_row_probe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(live rows, rank-local pre-mask adapter gradient norm) as device
        scalars, read by the caller in its one host read (n18 RCA, start035).

        A LIVE row was routed this step (`step_assignment_counts > 0`) and is
        not frozen. The norm is taken BEFORE the frozen mask, GA holds and the
        box all-reduce, from this rank's own gradients. Graph loss (a stale
        AccumulateGrad target after an eviction) leaves the WHOLE buffer at
        zero, so "live rows exist and the local pre-mask norm is exactly 0"
        is its signature, while a zero clip norm with no live rows (every row
        frozen or unrouted) is legitimate. The norm is deliberately over the
        whole local buffer, not row-masked: graph loss is a whole-buffer
        event, so a row mask adds ~4 kernels per layer per step for no extra
        detection, and a single zero LIVE row among nonzero rows is not graph
        loss. Cost: one foreach norm over the factor grads and one stacked
        mask reduction -- no per-row kernels and no full-size temporaries."""
        device = self.runtimes[0].state.device if self.runtimes else torch.device("cpu")
        counts: list[torch.Tensor] = []
        frozen: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        for runtime in self.runtimes:
            step_counts = getattr(runtime, "step_assignment_counts", None)
            if step_counts is not None:
                counts.append(step_counts.to(device) > 0)
                mask = getattr(runtime, "frozen_experts", None)
                frozen.append(
                    torch.zeros_like(counts[-1])
                    if mask is None
                    else mask.to(device=device, dtype=torch.bool)
                )
            for parameter in runtime.parameters:
                if parameter.grad is not None:
                    grads.append(parameter.grad.detach())
        if counts:
            live_rows = (torch.cat(counts) & ~torch.cat(frozen)).sum()
        else:
            live_rows = torch.zeros((), dtype=torch.int64, device=device)
        if grads:
            per_tensor = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
            live_norm = torch.linalg.vector_norm(
                torch.stack([t.to(device) for t in per_tensor])
            )
        else:
            live_norm = torch.zeros((), dtype=torch.float32, device=device)
        return live_rows, live_norm

    def _owner_cadence_skipped_metrics(
        self, started: float, *, live_probe=None
    ) -> dict[str, float | int]:
        """The per-step telemetry row of a deferred (non-lap) step: the last
        lap's row (the full lap schema, zero-valued, before the first lap)
        with every lap-only cost/count at 0, the cheap presence counts
        recomputed, and the cadence counters."""
        row = dict(self.last_metrics) if self.last_metrics else self._lap_row_template()
        for key in [k for k in row if k.startswith("relora_adapter_rank_digest_")]:
            del row[key]   # a skipped step ran no digest: never re-report the last lap's
        for key in self._OWNER_CADENCE_ZEROED_KEYS:
            # materialized even before the first lap: the row's column set
            # must not depend on whether a lap has run yet
            row[key] = 0.0 if key.endswith(("_ms", "_norm")) else 0
        adapter_parameter_tensors = 0
        gradients: list[torch.Tensor] = []
        for runtime in self.runtimes:
            for parameter in runtime.parameters:
                adapter_parameter_tensors += 1
                if parameter.grad is not None:
                    gradients.append(parameter.grad.detach())
        row["relora_adapter_parameter_tensors"] = adapter_parameter_tensors
        row["relora_adapter_gradient_tensors"] = len(gradients)
        row["relora_adapter_missing_gradient_tensors"] = (
            adapter_parameter_tensors - len(gradients)
        )
        # The trainer's captured-graph tripwire reads the norm every step
        # (present == expected and norm > 0): the norm of the ACCUMULATED
        # factor grads so far (one host read, as the lap's own norm costs).
        # n18 RCA: the live-row probe rides the same single host read.
        _live_rows_t, _live_norm_t = (
            live_probe if live_probe is not None else self._live_row_probe()
        )
        if gradients:
            per_tensor = torch._foreach_norm(gradients, 2.0, dtype=torch.float32)
            _norm_t = torch.linalg.vector_norm(torch.stack(per_tensor))
        else:
            _norm_t = torch.zeros((), dtype=torch.float32, device=_live_norm_t.device)
        _norm, _live_rows, _live_norm = _stacked_host_values(
            [_norm_t, _live_rows_t.to(torch.float32), _live_norm_t.to(_norm_t.device)]
        )
        row["relora_adapter_grad_norm"] = float(_norm)
        row["relora_adapter_full_grad_norm"] = float(_norm)
        row["relora_adapter_live_rows"] = int(_live_rows)
        row["relora_adapter_live_grad_norm"] = float(_live_norm)
        row.update(self._owner_cadence_metrics(skipped=True))
        row["relora_adapter_optimizer_ms"] = 0.0
        row["relora_owner_step_defer_ms"] = (time.perf_counter() - started) * 1000.0
        return row

    @torch.no_grad()
    def reset_expert_state(
        self,
        runtime: FederatedReLoRALayerRuntime,
        expert_id: int,
    ) -> None:
        """Discard one expert's adapter optimizer state (moments + steps).

        Used when the adapter itself is discarded -- updates learned against
        a wrong base carry moments pointed the wrong way, and bias
        correction must restart with the fresh head.
        """
        self.steps[id(runtime)][expert_id] = 0
        self.rewarm_lengths[id(runtime)][expert_id] = self.effective_rewarm_steps()
        self._reset_token_rewarm(runtime, [expert_id])
        # A6: the head is being replaced (freeze/unfreeze, wrong-base reset,
        # install-driven restart): an open window's gradient for this row
        # belongs to the old head.
        self._owner_window_discard_rows(runtime, [expert_id])
        for parameter in runtime.parameters:
            momentum, variance = self.moments[id(parameter)]
            momentum[expert_id].zero_()
            if variance is not None:
                variance[expert_id].zero_()
            scales = self.adapter_momentum_scales.get(id(parameter))
            if scales is not None:
                scales[expert_id].zero_()

    @torch.no_grad()
    def _owner_muon_state_for(
        self,
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        gradient_bank: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        key = (id(runtime), projection)
        state = self.owner_muon_state.get(key)
        if state is not None:
            return state
        rows = len(runtime.owner_expert_ids)
        elements = int(gradient_bank[0].numel())
        # NOT gradient_bank.device: that hard-coded CUDA residency is what made
        # selecting Muon silently migrate the owner optimizer state into VRAM
        # while the AdamW path kept it beside the host-resident masters.
        device = _owner_muon_state_device(gradient_bank.device)
        compute_device = gradient_bank.device

        def _zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return self._owner_state_zeros(
                shape, dtype=dtype, device=device, compute_device=compute_device
            )

        state = {
            "step": _zeros((rows,), torch.int64),
        }
        if self.config.owner_muon_momentum_dtype == "fp32":
            state["momentum"] = _zeros((rows, elements), torch.float32)
        else:
            blocks = (
                elements + self.config.owner_muon_state_block_size - 1
            ) // self.config.owner_muon_state_block_size
            state["momentum_q"] = _zeros((rows, elements), torch.int8)
            state["momentum_scales"] = _zeros((rows, blocks), torch.float32)
        if self.config.owner_optimizer == "normuon":
            state["second_moment"] = _zeros(
                (rows, int(gradient_bank.shape[-2]), 1), torch.float32
            )
        self.owner_muon_state[key] = state
        return state

    @torch.no_grad()
    def remap_owner_rows(
        self,
        runtime: "FederatedReLoRALayerRuntime",
        old_expert_ids: list[int],
        new_expert_ids: list[int],
    ) -> None:
        """B5 adoption: owner_muon_state rows are POSITIONAL over the
        runtime's owner set; after a rebind the set grew (and possibly
        reordered). Surviving experts carry their momentum to their new
        row; adopted rows stay zero — cold by the ColdOptimizerContract.
        Absent entries stay absent (lazy creation builds them at the new
        shape)."""
        # The lane worker may still be scattering momentum rows into the
        # tensors this rebuilds: land everything first.
        self.drain_owner_lane()
        # A6: the owner set (and the bank geometry) changed; an open window's
        # owner accumulators for this layer are positional over the OLD set
        # and are dropped (re-allocated lazily at the next deferred step).
        self._owner_grad_accumulators.pop(id(runtime), None)
        old_position = {int(e): i for i, e in enumerate(old_expert_ids)}
        for key in [
            k for k in self.owner_muon_state if k[0] == id(runtime)
        ]:
            state = self.owner_muon_state[key]
            remapped: dict[str, torch.Tensor] = {}
            for name, tensor in state.items():
                new_tensor = self._owner_state_zeros(
                    (len(new_expert_ids),) + tuple(tensor.shape[1:]),
                    dtype=tensor.dtype,
                    device=tensor.device,
                    compute_device=runtime.state.device,
                )
                for new_index, expert_id in enumerate(new_expert_ids):
                    old_index = old_position.get(int(expert_id))
                    if old_index is not None and old_index < tensor.shape[0]:
                        new_tensor[new_index] = tensor[old_index]
                remapped[name] = new_tensor
            self.owner_muon_state[key] = remapped

    # ---- B5 adoption/handoff: warm owner rows + per-row rewarm ----------

    @torch.no_grad()
    def export_owner_rows(
        self,
        runtime: "FederatedReLoRALayerRuntime",
        expert_ids: list[int],
    ) -> dict[int, dict[str, dict[str, torch.Tensor]]]:
        """{expert_id: {projection: {state_name: row (cpu clone)}}} for the
        owner optimizer rows of ``expert_ids`` (planned handoff: the
        holder ships its WARM Muon/int8 momentum to the adopter). Rows are
        positional over ``runtime.owner_expert_ids``; a projection whose
        state was never created (no owner step yet) exports nothing for
        it (the adopter then stays cold for that projection)."""
        self.drain_owner_lane()
        position = {int(e): i for i, e in enumerate(runtime.owner_expert_ids)}
        out: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
        for expert_id in expert_ids:
            row = position.get(int(expert_id))
            if row is None:
                raise RuntimeError(f"expert {expert_id} is not owned here")
            per_projection: dict[str, dict[str, torch.Tensor]] = {}
            for projection in runtime.projection_names:
                state = self.owner_muon_state.get((id(runtime), projection))
                if state is None:
                    continue
                per_projection[projection] = {
                    name: tensor[row].detach().to("cpu").clone()
                    for name, tensor in state.items()
                    if tensor.shape[0] > row
                }
            out[int(expert_id)] = per_projection
        return out

    @torch.no_grad()
    def import_owner_rows(
        self,
        runtime: "FederatedReLoRALayerRuntime",
        rows: dict[int, dict[str, dict[str, torch.Tensor]]],
    ) -> int:
        """Install exported owner rows for experts this runtime now OWNS
        (adopter side of a planned handoff, after commit_owner_adoption).
        Layout (dtype/shape per state name) must match this optimizer's
        configuration exactly; a mismatch raises and the caller keeps the
        cold rows (documented degradation). Returns rows installed."""
        self.drain_owner_lane()
        if getattr(runtime, "owner_full_step_disabled", False):
            # Pure-ReLoRA owner: there is no owner optimizer to warm; the
            # adopter keeps no owner rows (documented degradation = cold).
            return 0
        position = {int(e): i for i, e in enumerate(runtime.owner_expert_ids)}
        banks = dict(
            zip(runtime.projection_names, runtime.owner_gradient_tensors, strict=True)
        )
        installed = 0
        for expert_id, per_projection in rows.items():
            row = position.get(int(expert_id))
            if row is None:
                raise RuntimeError(f"expert {expert_id} is not owned here")
            for projection, names in per_projection.items():
                if projection not in banks:
                    raise ValueError(f"unknown projection {projection!r}")
                state = self._owner_muon_state_for(
                    runtime, projection, banks[projection]
                )
                if set(names) != set(state):
                    raise ValueError(
                        f"warm owner state layout for {projection} is "
                        f"{sorted(names)}, this optimizer holds {sorted(state)}"
                    )
                for name, value in names.items():
                    target = state[name]
                    if (
                        tuple(value.shape) != tuple(target.shape[1:])
                        or value.dtype != target.dtype
                    ):
                        raise ValueError(
                            f"warm owner state {projection}/{name} shape/dtype "
                            f"{tuple(value.shape)}/{value.dtype} != "
                            f"{tuple(target.shape[1:])}/{target.dtype}"
                        )
                    target[row] = value.to(target.device)
            installed += 1
        return installed

    def start_owner_rewarm(
        self,
        runtime: "FederatedReLoRALayerRuntime",
        expert_ids: list[int],
        steps: int,
    ) -> None:
        """Arm the per-row LR ramp for freshly adopted (cold) owner rows."""
        total = int(steps)
        if total <= 0:
            return
        for expert_id in expert_ids:
            self.owner_rewarm[(id(runtime), int(expert_id))] = [total, total]

    def owner_rewarm_active(
        self, runtime: "FederatedReLoRALayerRuntime", expert_ids: list[int]
    ) -> bool:
        return all(
            (id(runtime), int(e)) in self.owner_rewarm for e in expert_ids
        )

    def owner_contribution_scale(
        self, runtime: "FederatedReLoRALayerRuntime", expert_id: int
    ) -> float:
        """Outward-contribution multiplier of one owned expert.

        Exactly 1.0 outside a rewarm window (no entry, or the ramp is off:
        floor 1.0) — the multiplier is never applied then, so the ramp is
        structurally inert after its window. Inside the window it rises
        linearly from ``owner_contribution_floor`` to 1.0 as the per-row
        rewarm advances (same clock as the owner LR ramp)."""
        floor = float(self.owner_contribution_floor)
        if floor >= 1.0:
            return 1.0
        entry = self.owner_rewarm.get((id(runtime), int(expert_id)))
        if entry is None:
            return 1.0
        progress = 1.0 - float(entry[0]) / float(max(1, entry[1]))
        return min(1.0, floor + (1.0 - floor) * progress)

    def _advance_owner_rewarm(self) -> None:
        if not self.owner_rewarm:
            return
        for key in list(self.owner_rewarm):
            entry = self.owner_rewarm[key]
            entry[0] -= 1
            if entry[0] <= 0:
                del self.owner_rewarm[key]

    def _owner_rewarm_scale(
        self,
        runtime: "FederatedReLoRALayerRuntime",
        touched_slot_list,
        device: torch.device,
    ) -> torch.Tensor | None:
        """(n_touched,) multiplier for rows mid-rewarm, else None."""
        if not self.owner_rewarm:
            return None
        scales = []
        any_ramp = False
        for slot in touched_slot_list:
            expert_id = int(runtime.owner_expert_ids[int(slot)])
            entry = self.owner_rewarm.get((id(runtime), expert_id))
            if entry is None:
                scales.append(1.0)
            else:
                any_ramp = True
                scales.append(1.0 - float(entry[0]) / float(max(1, entry[1])))
        if not any_ramp:
            return None
        return torch.tensor(scales, dtype=torch.float32, device=device)

    @staticmethod
    def _owner_token_shares(
        runtime: FederatedReLoRALayerRuntime,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(shares, routed): each owned row's routed tokens this owner-step
        window over the fair share n_fair = this composer's routed rows (all
        experts, top_k included) / n_experts, and whether the composer routed
        anything at all (a 0-dim bool; kept on device -- no host sync)."""
        fair = runtime.owner_grad_tokens_total / float(runtime.n_experts)
        return runtime.owner_grad_tokens / fair.clamp_min(1e-12), fair > 0

    @torch.no_grad()
    def _owner_token_step_scale(
        self,
        runtime: FederatedReLoRALayerRuntime,
        touched_slots: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor | None:
        """P3 (config.owner_token_scaled_step): the touched rows' post-Newton-
        Schulz update scale min(1, sqrt(n / n_fair)) (1 when the window routed
        no tokens); None when off, leaving the update untouched."""
        if not runtime.config.owner_token_scaled_step:
            return None
        shares, routed = self._owner_token_shares(runtime)
        rows = shares.index_select(0, self._slots_on(touched_slots, shares))
        scale = torch.where(routed, rows.sqrt().clamp(max=1.0), 1.0).to(device)
        self._owner_token_scales.append(scale)
        return scale

    @staticmethod
    def _slots_on(
        touched_slots: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Index tensor retargeted to whichever device holds ``target``.

        Returns ``touched_slots`` itself when the devices already agree, so the
        shipped all-GPU path performs no extra copy.
        """

        if touched_slots.device == target.device:
            return touched_slots
        return touched_slots.to(target.device)

    def _owner_muon_momentum_batch(
        self,
        state: dict[str, torch.Tensor],
        touched_slots: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        # The row gather happens wherever the state lives, but the arithmetic
        # (the fp32->compute cast, and the blockwise dequantisation) still runs
        # on the compute device with the same inputs in the same order, so the
        # returned values are unchanged by the residency policy.
        compute_device = touched_slots.device
        if self.config.owner_muon_momentum_dtype == "fp32":
            momentum = state["momentum"]
            rows = momentum.index_select(0, self._slots_on(touched_slots, momentum))
            return rows.to(device=compute_device, dtype=dtype)
        quantized = state["momentum_q"]
        scales = state["momentum_scales"]
        quantized_rows = quantized.index_select(
            0, self._slots_on(touched_slots, quantized)
        )
        scale_rows = scales.index_select(0, self._slots_on(touched_slots, scales))
        return _dequantize_blockwise_int8(
            quantized_rows.to(compute_device),
            scale_rows.to(compute_device),
            block_size=self.config.owner_muon_state_block_size,
            dtype=dtype,
        )

    def _store_owner_muon_momentum_batch(
        self,
        state: dict[str, torch.Tensor],
        touched_slots: torch.Tensor,
        momentum: torch.Tensor,
    ) -> None:
        if self.config.owner_muon_momentum_dtype == "fp32":
            target = state["momentum"]
            target.index_copy_(
                0,
                self._slots_on(touched_slots, target),
                momentum.float().to(target.device),
            )
        else:
            # Quantise on the compute device exactly as before, then ship the
            # narrow INT8 payload to wherever the state lives.
            quantized, scales = _quantize_blockwise_int8(
                momentum,
                block_size=self.config.owner_muon_state_block_size,
            )
            quantized_target = state["momentum_q"]
            scales_target = state["momentum_scales"]
            quantized_target.index_copy_(
                0,
                self._slots_on(touched_slots, quantized_target),
                quantized.to(quantized_target.device),
            )
            scales_target.index_copy_(
                0,
                self._slots_on(touched_slots, scales_target),
                scales.to(scales_target.device),
            )
        step = state["step"]
        step_slots = self._slots_on(touched_slots, step)
        step.index_add_(
            0,
            step_slots,
            torch.ones_like(step_slots, dtype=step.dtype),
        )

    def _owner_muon_state_bytes(self, *, device_resident_only: bool = False) -> int:
        return sum(
            value.numel() * value.element_size()
            for state in self.owner_muon_state.values()
            for value in state.values()
            if not device_resident_only or value.device.type != "cpu"
        )

    def _adapter_state_bytes(self) -> int:
        momentum_bytes = sum(
            value.numel() * value.element_size()
            for first, second in self.moments.values()
            for value in (first, second)
            if value is not None
        )
        scale_bytes = sum(
            value.numel() * value.element_size()
            for value in self.adapter_momentum_scales.values()
        )
        return momentum_bytes + scale_bytes

    def _adapter_muon_momentum_batch(
        self,
        parameter: torch.nn.Parameter,
        momentum: torch.Tensor,
        active_ids: torch.Tensor,
    ) -> torch.Tensor:
        selected = momentum.index_select(0, active_ids)
        if momentum.dtype != torch.int8:
            return selected.float()
        rows = int(active_ids.numel())
        scales = self.adapter_momentum_scales[id(parameter)].index_select(
            0, active_ids
        )
        return _dequantize_blockwise_int8(
            selected.reshape(rows, -1),
            scales,
            block_size=self.config.adapter_muon_state_block_size,
            dtype=torch.float32,
        ).view(rows, *parameter.shape[1:])

    def _store_adapter_muon_momentum_batch(
        self,
        parameter: torch.nn.Parameter,
        momentum: torch.Tensor,
        active_ids: torch.Tensor,
        selected: torch.Tensor,
    ) -> None:
        if momentum.dtype != torch.int8:
            momentum.index_copy_(
                0,
                active_ids,
                selected.to(momentum.dtype),
            )
            return
        rows = int(active_ids.numel())
        quantized, scales = _quantize_blockwise_int8(
            selected.reshape(rows, -1),
            block_size=self.config.adapter_muon_state_block_size,
        )
        momentum.index_copy_(
            0,
            active_ids,
            quantized.view(rows, *parameter.shape[1:]),
        )
        self.adapter_momentum_scales[id(parameter)].index_copy_(
            0,
            active_ids,
            scales,
        )

    @torch.no_grad()
    def _step_adapter_lora_muon_group(
        self,
        prepared: list[
            tuple[
                FederatedReLoRALayerRuntime,
                torch.Tensor,
                torch.Tensor,
            ]
        ],
        *,
        lr: float,
        adapter_clip: torch.Tensor,
        collect_diagnostics: bool,
    ) -> tuple[dict[str, torch.Tensor], int]:
        device = prepared[0][0].state.device
        totals = {
            name: torch.zeros((), dtype=torch.float32, device=device)
            for name in (
                "tangent_norm_sq",
                "alignment",
                "condition",
                "condition_max",
                "balance",
                "eta",
            )
        }
        samples = 0
        max_pairs = max(len(runtime.factor_pairs) for runtime, _, _ in prepared)
        for pair_index in range(max_pairs):
            shape_groups: dict[
                tuple[tuple[int, ...], tuple[int, ...]],
                list[
                    tuple[
                        FederatedReLoRALayerRuntime,
                        torch.Tensor,
                        torch.Tensor,
                        torch.nn.Parameter,
                        torch.nn.Parameter,
                    ]
                ],
            ] = {}
            for runtime, active_ids, warm in prepared:
                if pair_index >= len(runtime.factor_pairs):
                    continue
                factor_a, factor_b = runtime.factor_pairs[pair_index]
                if factor_a.grad is None and factor_b.grad is None:
                    continue
                if factor_a.grad is None or factor_b.grad is None:
                    raise RuntimeError(
                        "LoRA-Muon requires gradients for both factors"
                    )
                if active_ids.numel() == 0:
                    continue
                key = (
                    tuple(factor_a.shape[1:]),
                    tuple(factor_b.shape[1:]),
                )
                shape_groups.setdefault(key, []).append(
                    (runtime, active_ids, warm, factor_a, factor_b)
                )

            for entries in shape_groups.values():
                factor_a_rows = []
                factor_b_rows = []
                direction_a_rows = []
                direction_b_rows = []
                eta_rows = []
                momentum_rows = []
                row_counts = []
                beta = float(self.config.adapter_muon_momentum)
                for runtime, active_ids, warm, factor_a, factor_b in entries:
                    grad_a = (
                        factor_a.grad.detach()
                        .index_select(0, active_ids)
                        .float()
                        .mul_(adapter_clip)
                    )
                    grad_b = (
                        factor_b.grad.detach()
                        .index_select(0, active_ids)
                        .float()
                        .mul_(adapter_clip)
                    )
                    momentum_a, variance_a = self.moments[id(factor_a)]
                    momentum_b, variance_b = self.moments[id(factor_b)]
                    assert variance_a is None and variance_b is None
                    selected_momentum_a = self._adapter_muon_momentum_batch(
                        factor_a,
                        momentum_a,
                        active_ids,
                    )
                    selected_momentum_b = self._adapter_muon_momentum_batch(
                        factor_b,
                        momentum_b,
                        active_ids,
                    )
                    selected_momentum_a.mul_(beta).add_(
                        grad_a, alpha=1.0 - beta
                    )
                    selected_momentum_b.mul_(beta).add_(
                        grad_b, alpha=1.0 - beta
                    )
                    direction_a = (
                        selected_momentum_a.mul(beta).add(
                            grad_a, alpha=1.0 - beta
                        )
                        if self.config.adapter_muon_nesterov
                        else selected_momentum_a
                    )
                    direction_b = (
                        selected_momentum_b.mul(beta).add(
                            grad_b, alpha=1.0 - beta
                        )
                        if self.config.adapter_muon_nesterov
                        else selected_momentum_b
                    )
                    ambient_scale = (
                        float(self.config.adapter_muon_lr_scale)
                        * math.sqrt(
                            float(max(factor_b.shape[-2], factor_a.shape[-1]))
                        )
                    )
                    factor_a_rows.append(factor_a.index_select(0, active_ids))
                    factor_b_rows.append(factor_b.index_select(0, active_ids))
                    direction_a_rows.append(direction_a)
                    direction_b_rows.append(direction_b)
                    eta_rows.append(
                        lr
                        * ambient_scale
                        * warm.index_select(0, active_ids)
                    )
                    self._record_adapter_decay(runtime, eta_rows[-1], self.config.adapter_weight_decay)
                    momentum_rows.append(
                        (
                            momentum_a,
                            momentum_b,
                            selected_momentum_a,
                            selected_momentum_b,
                        )
                    )
                    row_counts.append(int(active_ids.numel()))

                factor_update = lora_muon_factor_update(
                    torch.cat(factor_a_rows, dim=0),
                    torch.cat(factor_b_rows, dim=0),
                    torch.cat(direction_a_rows, dim=0),
                    torch.cat(direction_b_rows, dim=0),
                    learning_rate=torch.cat(eta_rows, dim=0),
                    scale=entries[0][0].config.scale,
                    weight_decay=self.config.adapter_weight_decay,
                    orthogonalizer=self.config.adapter_muon_orthogonalizer,
                    sign_steps=self.config.adapter_muon_sign_steps,
                    inverse_root_steps=self.config.adapter_muon_inverse_root_steps,
                    inverse_root_eps=self.config.adapter_muon_inverse_root_eps,
                    collect_diagnostics=collect_diagnostics,
                    validate_step_values=False,
                )
                offset = 0
                for (
                    (_runtime, active_ids, _warm, factor_a, factor_b),
                    (
                        momentum_a,
                        momentum_b,
                        selected_momentum_a,
                        selected_momentum_b,
                    ),
                    rows,
                ) in zip(entries, momentum_rows, row_counts, strict=True):
                    row_slice = slice(offset, offset + rows)
                    self._store_adapter_muon_momentum_batch(
                        factor_a,
                        momentum_a,
                        active_ids,
                        selected_momentum_a,
                    )
                    self._store_adapter_muon_momentum_batch(
                        factor_b,
                        momentum_b,
                        active_ids,
                        selected_momentum_b,
                    )
                    factor_a.index_copy_(
                        0,
                        active_ids,
                        factor_update.next_a[row_slice].to(factor_a.dtype),
                    )
                    factor_b.index_copy_(
                        0,
                        active_ids,
                        factor_update.next_b[row_slice].to(factor_b.dtype),
                    )
                    offset += rows

                if collect_diagnostics:
                    totals["tangent_norm_sq"].add_(
                        factor_update.tangent_norm.square().sum()
                    )
                    totals["alignment"].add_(
                        factor_update.tangent_alignment.sum()
                    )
                    totals["condition"].add_(
                        factor_update.gram_condition.sum()
                    )
                    torch.maximum(
                        totals["condition_max"],
                        factor_update.gram_condition.max(),
                        out=totals["condition_max"],
                    )
                    totals["balance"].add_(
                        factor_update.factor_log_balance.abs().sum()
                    )
                    totals["eta"].add_(torch.cat(eta_rows, dim=0).sum())
                    samples += sum(row_counts)
        return totals, samples

    @torch.no_grad()
    def _step_owner_full_adamw(
        self,
        runtime: FederatedReLoRALayerRuntime,
        *,
        scheduled_lr: float,
        clip: float,
    ) -> tuple[int, float, int]:
        if not runtime.owner_full_enabled:
            return 0, 0.0, 0
        touched_slots_tensor = runtime.owner_grad_touched.nonzero(as_tuple=True)[0]
        if touched_slots_tensor.numel() == 0:
            runtime.zero_owner_grad()
            return 0, 0.0, 0
        touched_slots = touched_slots_tensor.tolist()
        lr = (
            float(scheduled_lr)
            * float(runtime.config.owner_learning_rate_multiplier)
        )
        beta1 = float(runtime.config.beta1)
        beta2 = float(runtime.config.beta2)
        update_norm_sq = 0.0
        copied_bytes = 0
        master_device = runtime.state.masters_up[
            runtime.owner_local_ids[int(touched_slots[0])]
        ].device
        owner_gradients: dict[str, torch.Tensor] = {}
        for projection, gradient_bank in zip(
            runtime.projection_names,
            runtime.owner_gradient_tensors,
            strict=True,
        ):
            selected = gradient_bank.index_select(0, touched_slots_tensor)
            if selected.device != master_device:
                copied_bytes += int(selected.numel() * selected.element_size())
            # Transfer the compact BF16 bank once per projection. CPU-backed
            # masters retain the original BF16 PCIe payload; GPU-backed owner
            # shards stay entirely on-device.
            # .float() deferred past the stream sync below — an eager CPU
            # conversion here reads the async D2H destination before the
            # copy lands (same torn-read class as the muon path).
            owner_gradients[projection] = selected.to(
                master_device,
                non_blocking=True,
            )
        if copied_bytes and master_device.type == "cpu":
            # non_blocking D2H into pageable memory returns BEFORE the copy
            # lands; the CPU-side reads below are undefined until the source
            # stream drains. Event-scoped: a device-wide synchronize() also
            # waited tier1's side-stream QR (15-33s) and inflated the
            # rank-heavy poll (Review 2026-08-21 §5); the copies were issued
            # on the CURRENT stream, so waiting that stream's event is the
            # exact fence.
            _ev = torch.cuda.Event()
            _ev.record(torch.cuda.current_stream())
            _ev.synchronize()
        owner_gradients = {
            projection: gradient.float()
            for projection, gradient in owner_gradients.items()
        }
        for touched_index, slot in enumerate(touched_slots):
            local_id = runtime.owner_local_ids[int(slot)]
            state = runtime.state.opt_state.get(local_id)
            if state is None:
                state = {"step": 0}
                for projection, master in zip(
                    runtime.projection_names,
                    [
                        runtime.state.masters_up[local_id],
                        *(
                            [runtime.state.masters_gate[local_id]]
                            if runtime.has_gate
                            else []
                        ),
                        runtime.state.masters_dn[local_id],
                    ],
                    strict=True,
                ):
                    state[f"m_{projection}"] = torch.zeros_like(master)
                    state[f"v_{projection}"] = torch.zeros_like(master)
                runtime.state.opt_state[local_id] = state
            step = int(state["step"]) + 1
            state["step"] = step
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            masters = [runtime.state.masters_up[local_id]]
            if runtime.has_gate:
                masters.append(runtime.state.masters_gate[local_id])
            masters.append(runtime.state.masters_dn[local_id])
            for projection, master, gradient_bank in zip(
                runtime.projection_names,
                masters,
                (
                    owner_gradients[projection]
                    for projection in runtime.projection_names
                ),
                strict=True,
            ):
                gradient = gradient_bank[touched_index].mul_(clip)
                if not bool(torch.isfinite(gradient).all()):
                    raise FloatingPointError(
                        "non-finite full-rank owner gradient at "
                        f"layer={runtime.layer_ordinal} expert={local_id} "
                        f"projection={projection}"
                    )
                momentum = state[f"m_{projection}"]
                variance = state[f"v_{projection}"]
                if runtime.config.base_weight_decay:
                    master.mul_(1.0 - lr * runtime.config.base_weight_decay)
                momentum.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                variance.mul_(beta2).addcmul_(
                    gradient, gradient, value=1.0 - beta2
                )
                update = momentum / (variance.sqrt() / math.sqrt(bc2) + runtime.config.eps)
                update.mul_(-lr / bc1)
                master.add_(update)
                if os.environ.get("MESH_MASTER_AUDIT", "0") == "1" and not bool(
                    torch.isfinite(master).all()
                ):
                    print(
                        "MASTER_AUDIT writer=owner_grad_adam "
                        f"layer={runtime.layer_ordinal} expert={local_id} "
                        f"proj={projection} "
                        f"grad_fin={bool(torch.isfinite(gradient).all())} "
                        f"mom_fin={bool(torch.isfinite(momentum).all())} "
                        f"var_min={float(variance.min())} "
                        f"upd_fin={bool(torch.isfinite(update).all())}",
                        flush=True,
                    )
                update_norm_sq += float(update.square().sum().item())
        runtime.zero_owner_grad()
        return len(touched_slots), math.sqrt(update_norm_sq), copied_bytes

    @torch.no_grad()
    def _step_owner_full_muon(
        self,
        runtime: FederatedReLoRALayerRuntime,
        *,
        scheduled_lr: float,
        clip: float,
    ) -> tuple[int, torch.Tensor, int]:
        if not runtime.owner_full_enabled:
            return (
                0,
                torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=runtime.state.device,
                ),
                0,
            )
        dense_owner_step = (
            os.environ.get(
                "MESH_FEDERATED_RELORA_OWNER_DENSE_STEP",
                "0",
            )
            == "1"
        )
        if dense_owner_step:
            # NO ASSERT. The old guard aborted the run whenever any owned
            # expert went untouched in a step -- which folds make routine at
            # C=8 by ~step 350, and worse as C rises (experts/owner = n/C).
            #
            # It was guarding a danger that does not exist: zero_owner_grad()
            # (:874) zeroes BOTH the gradient banks and owner_grad_touched every
            # step, so an untouched expert's bank holds exactly zero, not stale
            # data. Applying the owner step to it is well defined -- Newton-
            # Schulz of a zero gradient is zero, so it degenerates to a
            # momentum-only update, which is what a normal optimizer does and
            # what the sparse path WRONGLY SKIPS.
            #
            # Dense therefore keeps its reason for existing (one fewer D2H
            # active-row fence per MoE layer, batched foreach master updates)
            # without the abort. Set MESH_FEDERATED_RELORA_OWNER_DENSE_ASSERT=1
            # to restore the old strict behaviour for debugging.
            if os.environ.get(
                "MESH_FEDERATED_RELORA_OWNER_DENSE_ASSERT", "0"
            ) == "1":
                all_touched = runtime.owner_grad_touched.all()
                if runtime.owner_grad_touched.is_cuda and hasattr(
                    torch, "_assert_async"
                ):
                    torch._assert_async(
                        all_touched,
                        "dense owner step requires every owned expert to be touched",
                    )
                elif not bool(all_touched):
                    raise RuntimeError(
                        "dense owner step requires every owned expert to be touched"
                    )
            touched_slots = torch.arange(
                len(runtime.owner_local_ids),
                dtype=torch.long,
                device=runtime.state.device,
            )
            touched_slot_list = range(len(runtime.owner_local_ids))
        else:
            _pre = getattr(self, "_owner_touched_lists", None)
            if _pre is not None and id(runtime) in _pre:
                # Owner-master lane: every layer's touched set was read in
                # ONE device sync at the top of step() (the per-layer
                # nonzero().tolist() drained the stream 32 times per step,
                # serializing the layers' GPU work behind the launches).
                touched_slot_list = list(_pre[id(runtime)])
                rows_all = len(runtime.owner_local_ids)
                touched_slots = (
                    torch.arange(
                        rows_all, dtype=torch.long, device=runtime.state.device
                    )
                    if touched_slot_list == list(range(rows_all))
                    else torch.tensor(
                        touched_slot_list,
                        dtype=torch.long,
                        device=runtime.state.device,
                    )
                )
            else:
                touched_slots = runtime.owner_grad_touched.nonzero(as_tuple=True)[0]
                touched_slot_list = touched_slots.tolist()
        if touched_slots.numel() == 0:
            runtime.zero_owner_grad()
            return (
                0,
                torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=runtime.state.device,
                ),
                0,
            )
        lr = (
            float(scheduled_lr)
            * float(runtime.config.owner_learning_rate_multiplier)
        )
        momentum_coefficient = float(runtime.config.owner_muon_momentum)
        # Host-side list (dense: range) -- indexing the device tensor here
        # was one D2H sync per active layer (Review review #6).
        first_local_id = runtime.owner_local_ids[int(touched_slot_list[0])]
        master_device = runtime.state.masters_up[first_local_id].device
        if self._owner_lane is not None and master_device.type == "cpu":
            # MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1 with host masters:
            # same arithmetic, host landing on the lane worker. GPU-resident
            # masters (MESH_OFFLOAD_OWNER_MASTER_DEVICE=gpu) already land
            # stream-ordered and keep the path below.
            return self._step_owner_full_muon_lane(
                runtime,
                touched_slots=touched_slots,
                touched_slot_list=[int(slot) for slot in touched_slot_list],
                lr=lr,
                momentum_coefficient=momentum_coefficient,
                master_device=master_device,
                clip=clip,
            )
        owner_updates: dict[str, torch.Tensor] = {}
        copied_bytes = 0
        token_scale = self._owner_token_step_scale(
            runtime, touched_slots, touched_slots.device
        )
        for projection, gradient_bank in zip(
            runtime.projection_names,
            runtime.owner_gradient_tensors,
            strict=True,
        ):
            gradients = gradient_bank.index_select(0, touched_slots)
            finite = torch.isfinite(gradients).all()
            if gradients.is_cuda and hasattr(torch, "_assert_async"):
                torch._assert_async(
                    finite,
                    "non-finite full-rank owner gradient at "
                    f"layer={runtime.layer_ordinal} projection={projection}",
                )
            elif not bool(finite):
                raise FloatingPointError(
                    "non-finite full-rank owner gradient at "
                    f"layer={runtime.layer_ordinal} projection={projection}"
                )
            # BF16 Muon is the single largest error source on the authoritative
            # owner path. Newton-Schulz is an orthogonalisation, so BF16 noise
            # is amplified in the small-singular-value subspace that cosine
            # similarity hides, and how badly depends on the conditioning of
            # the owner gradient: measured end-to-end master-delta error with
            # the shipped settings ranges 2.5% (well-conditioned) to 37%
            # (activation covariance decaying as 1/i). Widening this compute
            # *together with* the FP32 gradient bank collapses it to 0.17% at
            # every conditioning -- neither fix alone is worth much, because
            # the errors compound through the Newton-Schulz nonlinearity.
            #
            # TF32 is the recommended setting, not FP32: it keeps the iterate
            # and its accumulation in FP32 and only relaxes the matmuls, which
            # measured *faster than the shipped BF16* (100.0 vs 118.9 ms/step
            # at the 5B owner geometry) where FP32 costs 204.7 ms/step. The
            # residual 0.17% is the BF16 owner-update wire rounding below,
            # which swamps the TF32-vs-FP32 difference.
            precision = _owner_muon_precision()
            compute_dtype = (
                torch.bfloat16
                if gradients.device.type == "cuda" and precision == "bf16"
                else torch.float32
            )
            owner_muon_tf32 = (
                precision == "tf32" and gradients.device.type == "cuda"
            )
            gradient_flat = gradients.to(dtype=compute_dtype).reshape(
                gradients.shape[0], -1
            )
            gradient_flat.mul_(clip)
            state = self._owner_muon_state_for(
                runtime, projection, gradient_bank
            )
            momentum = self._owner_muon_momentum_batch(
                state, touched_slots, dtype=compute_dtype
            )
            momentum.mul_(momentum_coefficient).add_(gradient_flat)
            direction = (
                gradient_flat.add(momentum, alpha=momentum_coefficient)
                if runtime.config.owner_muon_nesterov
                else momentum
            )
            direction = direction.view_as(gradients)
            update = newton_schulz_orthogonalize(
                direction,
                steps=runtime.config.owner_muon_ns_steps,
                compute_dtype=compute_dtype,
                allow_tf32=owner_muon_tf32,
            )
            if runtime.config.owner_optimizer == "normuon":
                second_moment_state = state["second_moment"]
                second_moment_slots = self._slots_on(
                    touched_slots, second_moment_state
                )
                second_moment = second_moment_state.index_select(
                    0, second_moment_slots
                ).to(update.device)
                update = normuon_normalize(
                    update,
                    second_moment,
                    beta2=runtime.config.owner_muon_beta2,
                    eps=runtime.config.owner_muon_eps,
                )
                second_moment_state.index_copy_(
                    0,
                    second_moment_slots,
                    second_moment.to(second_moment_state.device),
                )
            scale = 0.2 * math.sqrt(
                float(max(gradients.shape[-2], gradients.shape[-1]))
            )
            update.mul_(-lr * scale)
            if token_scale is not None:
                update.mul_(token_scale.to(update.dtype).view(-1, 1, 1))
            # Preserve the qualified BF16 owner-update wire rounding even when
            # the owner's master shard is resident on the same GPU.
            transfer = (
                update.to(dtype=torch.bfloat16)
                if update.device.type == "cuda"
                else update.float()
            )
            if transfer.device != master_device:
                copied_bytes += int(transfer.numel() * transfer.element_size())
            # Landing dtype conversion is deferred: chaining .float() here
            # reads the D2H destination BEFORE the async copy lands (the
            # eager CPU op is not stream-ordered) — that torn read was the
            # ae01-ae06 non-finite master epidemic on the scaled_muon path.
            owner_updates[projection] = transfer.to(
                master_device,
                non_blocking=True,
            )
            self._store_owner_muon_momentum_batch(
                state,
                touched_slots,
                momentum,
            )

        if copied_bytes and master_device.type == "cpu":
            # non_blocking D2H: undefined until the stream drains. Event on
            # the issuing stream, not device-wide (Review 2026-08-21 §5).
            _ev = torch.cuda.Event()
            _ev.record(torch.cuda.current_stream())
            _ev.synchronize()
        owner_updates = {
            projection: update.float()
            for projection, update in owner_updates.items()
        }

        masters_by_projection: dict[str, list[torch.Tensor]] = {
            projection: [] for projection in runtime.projection_names
        }
        for projection, master_bank in zip(
            runtime.projection_names,
            runtime.owner_masters_by_projection,
            strict=True,
        ):
            masters_by_projection[projection] = [
                master_bank[int(slot)] for slot in touched_slot_list
            ]

        update_norm_sq = torch.zeros(
            (),
            dtype=torch.float32,
            device=master_device,
        )
        decay = 1.0 - lr * runtime.config.base_weight_decay
        _rewarm = self._owner_rewarm_scale(runtime, touched_slot_list, master_device)
        for projection in runtime.projection_names:
            masters = masters_by_projection[projection]
            updates = owner_updates[projection]
            if _rewarm is not None:
                updates = updates * _rewarm.to(updates.device).view(
                    -1, *([1] * (updates.dim() - 1))
                )
            update_norm_sq.add_(updates.float().square().sum())
            if runtime.config.base_weight_decay:
                torch._foreach_mul_(masters, decay)
            torch._foreach_add_(masters, list(updates.unbind(0)))
            if os.environ.get("MESH_MASTER_AUDIT", "0") == "1":
                for slot, master in zip(touched_slot_list, masters):
                    if not bool(torch.isfinite(master).all()):
                        print(
                            "MASTER_AUDIT writer=owner_muon "
                            f"layer={runtime.layer_ordinal} slot={int(slot)} "
                            f"proj={projection} "
                            f"upd_fin={bool(torch.isfinite(updates).all())}",
                            flush=True,
                        )
        runtime.zero_owner_grad()
        return (
            int(touched_slots.numel()),
            update_norm_sq.sqrt(),
            copied_bytes,
        )

    def _owner_touched_slot_lists(self) -> dict[int, list[int]]:
        """Every owner-full layer's touched slot list from ONE device sync
        (a single concatenated D2H of the bool masks); keyed by id(runtime).
        Same values as the per-layer `owner_grad_touched.nonzero().tolist()`."""
        owned = [
            runtime
            for runtime in self.runtimes
            if runtime.owner_full_enabled
            and runtime.owner_grad_touched.numel() > 0
            and not getattr(runtime, "owner_full_step_disabled", False)
        ]
        if not owned:
            return {}
        flat = torch.cat([runtime.owner_grad_touched.reshape(-1) for runtime in owned])
        flat = flat.to("cpu")
        lists: dict[int, list[int]] = {}
        offset = 0
        for runtime in owned:
            count = int(runtime.owner_grad_touched.numel())
            lists[id(runtime)] = (
                flat[offset : offset + count].nonzero(as_tuple=True)[0].tolist()
            )
            offset += count
        return lists

    def _owner_lane_gather_rows(
        self,
        source: torch.Tensor,
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        name: str,
        *,
        touched_slots: torch.Tensor,
        slots_cpu: torch.Tensor,
        dense: bool,
        rows_all: int,
        compute_device: torch.device,
    ) -> torch.Tensor:
        """Fresh copy of the touched rows of ``source`` on ``compute_device``.

        Same bytes as ``source.index_select(0, slots).to(compute_device)``
        (the synchronous path); under the lane the H2D is asynchronous:
        dense touched set -> whole pinned tensor; sparse -> index_select
        into pinned staging, then H2D. Always a copy (never an alias of the
        live state: the callers mutate the result in place).
        """
        if source.device == compute_device:
            return source.index_select(0, self._slots_on(touched_slots, source))
        if dense:
            return source.to(compute_device, non_blocking=True, copy=True)
        stage = self._owner_lane_staging(
            runtime,
            projection,
            name,
            dtype=source.dtype,
            trailing_shape=tuple(source.shape[1:]),
            rows=rows_all,
            pin=compute_device.type == "cuda",
        )
        n = int(slots_cpu.numel())
        torch.index_select(source, 0, slots_cpu, out=stage[:n])
        return stage[:n].to(compute_device, non_blocking=True, copy=True)

    def _owner_lane_scatter_rows(
        self,
        target: torch.Tensor,
        value: torch.Tensor,
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        name: str,
        *,
        touched_slots: torch.Tensor,
        slots_cpu: torch.Tensor,
        dense: bool,
        rows_all: int,
    ):
        """Write the touched rows of ``value`` back into ``target`` -- same
        bytes as ``target.index_copy_(0, slots, value.to(target.device))``.
        Returns None when the write is complete/enqueued, else a callable
        the lane worker runs after the ready event (sparse host scatter)."""
        if target.device == value.device:
            target.index_copy_(0, self._slots_on(touched_slots, target), value)
            return None
        if dense:
            # D2H straight into the pinned live state (index_copy_ with
            # arange == full overwrite); ordered on the training stream
            # behind this step's H2D read of the same tensor.
            target.copy_(value, non_blocking=True)
            return None
        stage = self._owner_lane_staging(
            runtime,
            projection,
            name,
            dtype=target.dtype,
            trailing_shape=tuple(target.shape[1:]),
            rows=rows_all,
            pin=value.device.type == "cuda",
        )
        n = int(value.shape[0])
        stage[:n].copy_(value, non_blocking=True)

        def _scatter() -> None:
            target.index_copy_(0, slots_cpu, stage[:n])

        return _scatter

    def _owner_muon_momentum_batch_lane(
        self,
        state: dict[str, torch.Tensor],
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        *,
        touched_slots: torch.Tensor,
        slots_cpu: torch.Tensor,
        dense: bool,
        rows_all: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        compute_device = touched_slots.device
        gather = dict(
            touched_slots=touched_slots,
            slots_cpu=slots_cpu,
            dense=dense,
            rows_all=rows_all,
            compute_device=compute_device,
        )
        if self.config.owner_muon_momentum_dtype == "fp32":
            rows = self._owner_lane_gather_rows(
                state["momentum"], runtime, projection, "momentum", **gather
            )
            return rows.to(dtype=dtype)
        quantized_rows = self._owner_lane_gather_rows(
            state["momentum_q"], runtime, projection, "momentum_q", **gather
        )
        scale_rows = self._owner_lane_gather_rows(
            state["momentum_scales"], runtime, projection, "momentum_scales", **gather
        )
        return _dequantize_blockwise_int8(
            quantized_rows,
            scale_rows,
            block_size=self.config.owner_muon_state_block_size,
            dtype=dtype,
        )

    def _store_owner_muon_momentum_batch_lane(
        self,
        state: dict[str, torch.Tensor],
        momentum: torch.Tensor,
        runtime: FederatedReLoRALayerRuntime,
        projection: str,
        *,
        touched_slots: torch.Tensor,
        slots_cpu: torch.Tensor,
        dense: bool,
        rows_all: int,
    ):
        scatter = dict(
            touched_slots=touched_slots,
            slots_cpu=slots_cpu,
            dense=dense,
            rows_all=rows_all,
        )
        landings = []
        if self.config.owner_muon_momentum_dtype == "fp32":
            landings.append(
                self._owner_lane_scatter_rows(
                    state["momentum"],
                    momentum.float(),
                    runtime,
                    projection,
                    "momentum_store",
                    **scatter,
                )
            )
        else:
            # Quantise on the compute device exactly as the sync path, then
            # ship the narrow INT8 payload to wherever the state lives.
            quantized, scales = _quantize_blockwise_int8(
                momentum,
                block_size=self.config.owner_muon_state_block_size,
            )
            landings.append(
                self._owner_lane_scatter_rows(
                    state["momentum_q"],
                    quantized,
                    runtime,
                    projection,
                    "momentum_q_store",
                    **scatter,
                )
            )
            landings.append(
                self._owner_lane_scatter_rows(
                    state["momentum_scales"],
                    scales,
                    runtime,
                    projection,
                    "momentum_scales_store",
                    **scatter,
                )
            )
        step = state["step"]
        step_slots = (
            slots_cpu if step.device.type == "cpu" else self._slots_on(touched_slots, step)
        )
        step.index_add_(
            0,
            step_slots,
            torch.ones_like(step_slots, dtype=step.dtype),
        )
        landings = [landing for landing in landings if landing is not None]
        if not landings:
            return None

        def _land_all() -> None:
            for landing in landings:
                landing()

        return _land_all

    @torch.no_grad()
    def _step_owner_full_muon_lane(
        self,
        runtime: FederatedReLoRALayerRuntime,
        *,
        touched_slots: torch.Tensor,
        touched_slot_list: list[int],
        lr: float,
        momentum_coefficient: float,
        master_device: torch.device,
        clip: float,
    ) -> tuple[int, torch.Tensor, int]:
        """Lane variant of the tail of `_step_owner_full_muon`
        (MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1, host-resident masters).

        Same arithmetic, same order, same bytes as the synchronous path;
        only WHERE each piece runs changes:
          training thread -- gradient gather + clip, momentum H2D (from
            the pinned state; asynchronous), Newton-Schulz, the bf16 update
            and int8 momentum D2H into pinned host memory (asynchronous),
            the step counter, ONE CUDA event per layer. Returns without a
            host<->device synchronization.
          lane worker (mesh/model/federated_relora_owner_lane.py) -- waits
            on the event, then the fp32 master decay + add, the
            MESH_MASTER_AUDIT read and, for a non-dense touched set, the
            momentum scatter -- the same CPU tensor ops as the sync path.
        The update norm is reduced on the compute device from the same bf16
        wire values (the sync path reduces the fp32 host copy: equal up to
        summation order; telemetry only). The synchronous path's per-layer
        cost was ~10 host<->device syncs per (layer, projection) plus the
        host passes, 0.8-1.0 s/step across the box (n0, 2026-09-05).
        """
        guard = getattr(self, '_handoff_fold_guard', None)
        if guard is not None:
            for slot in touched_slot_list:
                guard(runtime, runtime.owner_expert_ids[slot])
        lane = self._owner_lane
        assert lane is not None
        # Fatal-and-fenced: a poisoned lane raises HERE, before this layer
        # mutates any state (step counter, dense momentum D2H) -- never
        # after (Review round two, #3).
        lane.raise_if_failed()
        # This layer's previous job wrote the momentum state and used the
        # staging buffers reused below: it must have landed. Submitted a
        # full step earlier, so in practice already done (counted in
        # relora_owner_lane_wait_ms when not).
        self._owner_lane_wait_ms_step += lane.wait_runtime(id(runtime))
        self._owner_lane_all_devices.add(touched_slots.device)
        rows_all = len(runtime.owner_local_ids)
        n_touched = int(touched_slots.numel())
        dense = touched_slot_list == list(range(rows_all))
        compute_device = touched_slots.device
        slots_cpu = torch.tensor(touched_slot_list, dtype=torch.long)
        precision = _owner_muon_precision()
        pin = compute_device.type == "cuda"
        copied_bytes = 0
        update_norm_sq = torch.zeros(
            (), dtype=torch.float32, device=compute_device
        )
        landing: list[tuple[str, torch.Tensor, object, object]] = []
        token_scale = self._owner_token_step_scale(
            runtime, touched_slots, compute_device
        )
        for projection, gradient_bank in zip(
            runtime.projection_names,
            runtime.owner_gradient_tensors,
            strict=True,
        ):
            gradients = gradient_bank.index_select(0, touched_slots)
            finite = torch.isfinite(gradients).all()
            if gradients.is_cuda and hasattr(torch, "_assert_async"):
                torch._assert_async(
                    finite,
                    "non-finite full-rank owner gradient at "
                    f"layer={runtime.layer_ordinal} projection={projection}",
                )
            elif not bool(finite):
                raise FloatingPointError(
                    "non-finite full-rank owner gradient at "
                    f"layer={runtime.layer_ordinal} projection={projection}"
                )
            compute_dtype = (
                torch.bfloat16
                if gradients.device.type == "cuda" and precision == "bf16"
                else torch.float32
            )
            owner_muon_tf32 = (
                precision == "tf32" and gradients.device.type == "cuda"
            )
            gradient_flat = gradients.to(dtype=compute_dtype).reshape(
                gradients.shape[0], -1
            )
            gradient_flat.mul_(clip)
            state = self._owner_muon_state_for(
                runtime, projection, gradient_bank
            )
            momentum = self._owner_muon_momentum_batch_lane(
                state,
                runtime,
                projection,
                touched_slots=touched_slots,
                slots_cpu=slots_cpu,
                dense=dense,
                rows_all=rows_all,
                dtype=compute_dtype,
            )
            momentum.mul_(momentum_coefficient).add_(gradient_flat)
            direction = (
                gradient_flat.add(momentum, alpha=momentum_coefficient)
                if runtime.config.owner_muon_nesterov
                else momentum
            )
            direction = direction.view_as(gradients)
            update = newton_schulz_orthogonalize(
                direction,
                steps=runtime.config.owner_muon_ns_steps,
                compute_dtype=compute_dtype,
                allow_tf32=owner_muon_tf32,
            )
            second_moment_landing = None
            if runtime.config.owner_optimizer == "normuon":
                second_moment_state = state["second_moment"]
                second_moment = self._owner_lane_gather_rows(
                    second_moment_state,
                    runtime,
                    projection,
                    "second_moment",
                    touched_slots=touched_slots,
                    slots_cpu=slots_cpu,
                    dense=dense,
                    rows_all=rows_all,
                    compute_device=update.device,
                )
                update = normuon_normalize(
                    update,
                    second_moment,
                    beta2=runtime.config.owner_muon_beta2,
                    eps=runtime.config.owner_muon_eps,
                )
                second_moment_landing = self._owner_lane_scatter_rows(
                    second_moment_state,
                    second_moment,
                    runtime,
                    projection,
                    "second_moment_store",
                    touched_slots=touched_slots,
                    slots_cpu=slots_cpu,
                    dense=dense,
                    rows_all=rows_all,
                )
            scale = 0.2 * math.sqrt(
                float(max(gradients.shape[-2], gradients.shape[-1]))
            )
            update.mul_(-lr * scale)
            if token_scale is not None:
                update.mul_(token_scale.to(update.dtype).view(-1, 1, 1))
            # Same qualified BF16 owner-update wire rounding as the sync path.
            transfer = (
                update.to(dtype=torch.bfloat16)
                if update.device.type == "cuda"
                else update.float()
            )
            update_norm_sq.add_(transfer.float().square().sum())
            if transfer.device != master_device:
                copied_bytes += int(transfer.numel() * transfer.element_size())
            stage = self._owner_lane_staging(
                runtime,
                projection,
                "update",
                dtype=transfer.dtype,
                trailing_shape=tuple(transfer.shape[1:]),
                rows=rows_all,
                pin=pin,
            )
            stage[:n_touched].copy_(transfer, non_blocking=True)
            momentum_landing = self._store_owner_muon_momentum_batch_lane(
                state,
                momentum,
                runtime,
                projection,
                touched_slots=touched_slots,
                slots_cpu=slots_cpu,
                dense=dense,
                rows_all=rows_all,
            )
            landing.append(
                (projection, stage, momentum_landing, second_moment_landing)
            )
        masters_by_projection = {
            projection: [master_bank[int(slot)] for slot in touched_slot_list]
            for projection, master_bank in zip(
                runtime.projection_names,
                runtime.owner_masters_by_projection,
                strict=True,
            )
        }
        base_weight_decay = float(runtime.config.base_weight_decay)
        decay = 1.0 - lr * base_weight_decay
        audit = os.environ.get("MESH_MASTER_AUDIT", "0") == "1"
        layer_ordinal = int(runtime.layer_ordinal)
        _rewarm = self._owner_rewarm_scale(
            runtime, touched_slot_list, torch.device("cpu")
        )

        def _land() -> None:
            for projection, stage, momentum_landing, second_moment_landing in landing:
                masters = masters_by_projection[projection]
                updates = stage[:n_touched].float()
                if _rewarm is not None:
                    updates = updates * _rewarm.view(
                        -1, *([1] * (updates.dim() - 1))
                    )
                if base_weight_decay:
                    torch._foreach_mul_(masters, decay)
                torch._foreach_add_(masters, list(updates.unbind(0)))
                if audit:
                    for slot, master in zip(touched_slot_list, masters):
                        if not bool(torch.isfinite(master).all()):
                            print(
                                "MASTER_AUDIT writer=owner_muon_lane "
                                f"layer={layer_ordinal} slot={int(slot)} "
                                f"proj={projection} "
                                f"upd_fin={bool(torch.isfinite(updates).all())}",
                                flush=True,
                            )
                if momentum_landing is not None:
                    momentum_landing()
                if second_moment_landing is not None:
                    second_moment_landing()

        # Host go-signal: everything the worker reads (update + momentum
        # staging, the pinned state) was enqueued on THIS stream; the
        # training thread synchronizes its own CUDA event at the end of
        # step() (_release_owner_lane) and only then sets the signal. The
        # worker itself never calls into CUDA (global-mode graph capture
        # on this process invalidates on ANY thread's cudaEventSynchronize).
        ready = threading.Event()
        # Record the device BEFORE submit: if submit raises (the worker
        # poisoned the lane meanwhile) the copies enqueued above are
        # fenced before the error propagates.
        self._owner_lane_release_devices.add(compute_device)
        try:
            job = lane.submit(runtime_key=id(runtime), land=_land, ready=ready)
        except OwnerMasterLaneFailed:
            self._owner_lane_fence_devices()
            raise
        self._owner_lane_unreleased.append(job)
        # Stream-ordered behind the gradient reads above.
        runtime.zero_owner_grad()
        return (n_touched, update_norm_sq.sqrt(), copied_bytes)

    @torch.no_grad()
    def _reduce_owner_grads_intra_composer(self, runtime) -> None:
        """Sum owner gradients across the composer's G ranks (G>1 only).

        Ownership is composer-level, but with G>1 each rank inside a composer
        draws a DIFFERENT data shard (training_data_seed keys on the process
        rank). Without this the owner would step on 1/(C*G) of the corpus while
        TRACK_H.md:557 requires its full 1/C share, and the composer's G ranks
        would silently diverge -- they never compare, since cross-composer
        collectives run on shard groups (one rank per composer).

        No-op at G=1 (`composer_replica_group` is None), so the C=8/G=1 arms are
        bitwise unaffected.
        """
        if getattr(runtime, "owner_full_step_disabled", False):
            # pure-ReLoRA owner: no owned-expert gradient exists to reduce
            return
        group = getattr(self, "composer_replica_group", None)
        if group is None:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size(group) <= 1:
            return
        grads = [runtime.owner_grad_up, runtime.owner_grad_dn]
        if runtime.owner_grad_gate is not None:
            grads.append(runtime.owner_grad_gate)
        for tensor in grads:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        # "touched" is a coverage flag, not an addend: MAX, not SUM.
        dist.all_reduce(
            runtime.owner_grad_touched, op=dist.ReduceOp.MAX, group=group
        )
        if runtime.config.owner_token_scaled_step:
            # the token-weighted step must see the tokens behind the SUMMED
            # bank, identically on the composer's G ranks
            dist.all_reduce(runtime.owner_grad_tokens, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(runtime.owner_grad_tokens_total, op=dist.ReduceOp.SUM, group=group)

    def _step_owner_full(
        self,
        runtime: FederatedReLoRALayerRuntime,
        *,
        scheduled_lr: float,
        clip: float,
    ) -> tuple[int, float | torch.Tensor, int]:
        if getattr(runtime, "owner_full_step_disabled", False):
            # Pure-ReLoRA owner: no full-rank step. The masters stay at the
            # pre-window anchor, so the staged fold target equals the anchor.
            return 0, 0.0, 0
        if self.config.owner_optimizer in {"scaled_muon", "normuon"}:
            return self._step_owner_full_muon(
                runtime,
                scheduled_lr=scheduled_lr,
                clip=clip,
            )
        return self._step_owner_full_adamw(
            runtime,
            scheduled_lr=scheduled_lr,
            clip=clip,
        )

    @torch.no_grad()
    def effective_rewarm_steps(self) -> int:
        """Derive from the sealed reference and fleet stage, never local tokens."""
        ref = int(self.config.cadence_accum_ref)
        accum = int(getattr(self, "live_accum", 0) or ref)
        if self.config.rewarm_tokens:
            if self.config.fold_every_tokens:
                return self.config.rewarm_min_steps
            base = max(1, round(self.config.rewarm_tokens / self.config.tokens_per_step_ref))
            return max(self.config.rewarm_min_steps, scaled_cadence_steps(base, ref, accum))
        return scaled_cadence_steps(int(self.config.rewarm_steps), ref, accum)

    def _record_adapter_decay(self, runtime, eta, weight_decay):
        if self._adapter_decay_exposure is not None:
            total, samples = self._adapter_decay_exposure[id(runtime)]
            total.add_(eta.sum() * weight_decay)
            self._adapter_decay_exposure[id(runtime)] = (total, samples + eta.numel())

    def _adapter_rewarm_scale(self, runtime, step_float):
        if self.config.fold_every_tokens and self.config.rewarm_tokens:
            from mesh.runtime.fold_cadence import fleet_clock
            lengths = self.rewarm_token_lengths[id(runtime)]
            lengths.copy_(torch.where(lengths == 0, self._rewarm_duration_tokens(runtime), lengths))
            elapsed = fleet_clock(runtime).tokens - self.rewarm_token_starts[id(runtime)]
            floors = self.rewarm_lengths[id(runtime)]
            floors.copy_(torch.where(floors == 0, self.config.rewarm_min_steps, floors))
            return torch.minimum(
                (elapsed.to(step_float.dtype) / lengths.clamp_min(1)).clamp(0, 1),
                (step_float / floors.clamp_min(1)).clamp(0, 1))
        length = self.effective_rewarm_steps()
        if self.config.rewarm_tokens:
            # Pin once per head, including a head born before a stage change.
            # Persist this tensor so resume cannot shorten an in-flight ramp.
            lengths = self.rewarm_lengths[id(runtime)]
            lengths.copy_(torch.where(lengths == 0, length, lengths))
            return (step_float / lengths.clamp_min(1)).clamp_max(1.0)
        if length > 0:
            return (step_float / float(length)).clamp_max(1.0)
        return torch.ones_like(step_float)

    def _rewarm_duration_tokens(self, runtime):
        cfg = runtime.config
        return cfg.rewarm_tokens

    def _reset_token_rewarm(self, runtime, expert_ids):
        if not self.config.fold_every_tokens or not self.config.rewarm_tokens:
            return
        from mesh.runtime.fold_cadence import fleet_clock, head_policy
        self.rewarm_token_starts[id(runtime)][expert_ids] = fleet_clock(runtime).tokens
        self.rewarm_token_lengths[id(runtime)][expert_ids] = self._rewarm_duration_tokens(runtime)
        for expert in expert_ids:
            self.rewarm_lengths[id(runtime)][expert] = head_policy(runtime, expert)["rewarm_min_updates"]

    # ------------------------------------------------------------------
    # Adapter lane (WP2, 2026-09-14): LR contract, box sync, masters, moments
    # ------------------------------------------------------------------
    def _adapter_lr(self, lr_lane: float) -> float:
        """eta_adapter = lr_lane * adapter_lr_ratio (* warm_key per row, and for
        LoRA-Muon the shape term adapter_muon_lr_scale * sqrt(max(m, n)))."""
        return float(lr_lane) * self.effective_adapter_lr_ratio()

    def set_adapter_lr_ratio(self, ratio: float | None) -> None:
        self._live_adapter_lr_ratio = ratio

    def effective_adapter_lr_ratio(self) -> float:
        ratio = getattr(self, "_live_adapter_lr_ratio", None)
        return float(self.config.adapter_lr_ratio if ratio is None else ratio)

    def _log_lr_contract(self, scheduled_lr: float, lr_lane: float, lr_adapter: float) -> None:
        if self._lr_contract_logged or self.contract_logger is None:
            return
        self._lr_contract_logged = True
        shape_term = (
            f"x adapter_muon_lr_scale={self.config.adapter_muon_lr_scale:g} x sqrt(max(m,n))"
            if self.config.adapter_optimizer == "lora_muon"
            else "(AdamW: no shape term)"
        )
        self.contract_logger(
            "relora_lr_contract="
            + json.dumps(
                {
                    "scheduled_lr_in": float(scheduled_lr),
                    "learning_rate_multiplier": float(self.config.learning_rate_multiplier),
                    "lr_lane": float(lr_lane),
                    "adapter_lr_ratio": float(self.config.adapter_lr_ratio),
                    "lr_adapter": float(lr_adapter),
                    "adapter_formula": "lr_adapter x warm_key " + shape_term,
                    # NEXT section 5 rewarm: in token-fold mode warm_key =
                    # min(1, fleet tokens since reseed / rewarm_tokens,
                    # real local updates / rewarm_min_steps); the legacy
                    # step ramp only when the token knobs are unset.
                    "rewarm_rule": (
                        f"min(1, dT_fleet/{self.config.rewarm_tokens}, u/{self.config.rewarm_min_steps})"
                        if self.config.fold_every_tokens and self.config.rewarm_tokens
                        else f"steps/{self.effective_rewarm_steps()}"
                    ),
                    "rewarm_min_updates": int(self.config.rewarm_min_steps),
                    "owner_formula": "scheduled_lr_in x owner_learning_rate_multiplier="
                    f"{self.config.owner_learning_rate_multiplier:g} (owner masters; "
                    "learning_rate_multiplier does NOT apply there)",
                    "adapter_optimizer": self.config.adapter_optimizer,
                    "adapter_box_sync": bool(self._adapter_box_sync_active()),
                    # A4: both are per-rank env reads and MUST match across a
                    # box (the cap is min-reduced, the path is not) -- logged
                    # so a mismatched launch is visible before the first step
                    "adapter_box_sync_coalesce": bool(self._box_sync_coalesce),
                    "adapter_box_sync_bucket_bytes": int(self._box_sync_bucket_bytes),
                    "adapter_genesis_scope": self.config.adapter_genesis_scope,
                    "adapter_master_fp32": bool(self.adapter_masters),
                    "adapter_adamw_moment_dtype": self.config.adapter_adamw_moment_dtype,
                    "betas": [self.config.beta1, self.config.beta2],
                    "eps": self.config.eps,
                },
                sort_keys=True,
            )
        )

    def _adapter_box_sync_active(self) -> bool:
        if not self.config.adapter_box_sync:
            return False
        if self._adapter_collective is not None:
            return True
        group = self.adapter_reduce_group
        if group is None:
            return False
        if not (dist.is_available() and dist.is_initialized()):
            return False
        return dist.get_world_size(group) > 1

    def _adapter_all_reduce(self, tensor: torch.Tensor, op: str, key: str) -> None:
        """In-place collective over the box group. op: sum | max | min | bcast
        (bcast = copy the group's first rank's tensor to every rank)."""
        if self._adapter_collective is not None:
            self._adapter_collective(tensor, op, key)
            return
        group = self.adapter_reduce_group
        if op == "bcast":
            dist.broadcast(tensor, src=dist.get_global_rank(group, 0), group=group)
            return
        ops = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}
        if getattr(self, "_overlap_issuing", False):
            self._overlap_sequence.append((key, op, str(tensor.dtype), tuple(tensor.shape)))
            work = dist.all_reduce(tensor, op=ops[op], group=group, async_op=True)
            self._overlap_works.append(work)
            # Only this side stream waits. Metadata consumers and div/copy-out
            # retain the legacy dependencies; trunk compute remains independent.
            work.wait()
        else:
            dist.all_reduce(tensor, op=ops[op], group=group)

    _RANK_DIGEST_CATEGORIES = ("bf16", "master", "m_int8", "m_scales", "v")
    _RANK_DIGEST_CHUNK = 1 << 22
    _RANK_DIGEST_SAMPLES = 4096

    @classmethod
    @torch.no_grad()
    def _digest_tensor_into(cls, acc: torch.Tensor, tensor: torch.Tensor, salt: int = 0) -> None:
        """acc[0] += fp64 sum, acc[1] += fp64 sum of squares, acc[2] += a
        strided-sample hash (weights derived from the position AND `salt`, the
        tensor's ordinal in its category, so equal-shaped tensors exchanging
        values do not cancel): deterministic for identical bytes on every rank;
        chunked (bounded temporaries)."""
        flat = tensor.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return
        for start in range(0, n, cls._RANK_DIGEST_CHUNK):
            chunk = flat[start:start + cls._RANK_DIGEST_CHUNK].to(torch.float64)
            acc[0] += chunk.sum()
            acc[1] += torch.dot(chunk, chunk)
        stride = max(1, n // cls._RANK_DIGEST_SAMPLES)
        index = torch.arange(0, n, stride, device=flat.device, dtype=torch.int64)
        weights = ((index * 2654435761 + int(salt) * 40503 + 1) % 2147483647).to(torch.float64) / 2147483647.0 - 0.5
        acc[2] += torch.dot(flat.index_select(0, index).to(torch.float64), weights)

    def _adapter_rank_digest_cadence(self, device: torch.device) -> int:
        """The box-agreed digest cadence (one tiny collective, once): the local
        env value when every rank asked for the same K, else 0 (off) + a line."""
        agreed = self._adapter_rank_digest_agreed
        if agreed is None and int(self._adapter_box_world()) <= 1:
            agreed = self._adapter_rank_digest_agreed = int(self._adapter_rank_digest_every)   # nothing to agree
        if agreed is None:
            local = int(self._adapter_rank_digest_every)
            both = torch.tensor([local, -local], dtype=torch.int64, device=device)
            self._adapter_all_reduce(both, "max", "box:rank_digest_every")
            high, low = int(both[0]), -int(both[1])
            agreed = local if high == low else 0
            if high != low:
                print(
                    f"WARNING relora_adapter_rank_digest_every_disagreement local={local} "
                    f"box_min={low} box_max={high}: rank digest OFF for this box",
                    flush=True,
                )
            self._adapter_rank_digest_agreed = agreed
        return agreed

    def _adapter_rank_digest_rows(self, runtime: FederatedReLoRALayerRuntime) -> torch.Tensor | None:
        """Rows the box promises to hold bit-identically after this step: all
        of them, unless the box disagreed on some rows this step (base / head
        generation skew keeps a LOCAL gradient there by design); then the
        agreed rows plus the rows the resync just re-rooted. The selection is
        derived from box-wide agreed metadata, so it is identical on every rank."""
        agree = self._box_agree_ids.get(id(runtime))
        if agree is None:
            return None
        resync = self._box_resync_ids.get(id(runtime))
        rows = agree if resync is None or resync.numel() == 0 else torch.cat([agree, resync.to(agree.device)])
        return torch.unique(rows)

    @torch.no_grad()
    def _adapter_rank_digest_vector(self, device: torch.device) -> torch.Tensor:
        """This rank's digest: 3 fp64 stats per category, runtimes and factors
        in a fixed order, over the rows the box promises to hold identically."""
        acc = {c: torch.zeros(3, dtype=torch.float64, device=device) for c in self._RANK_DIGEST_CATEGORIES}

        def take(tensor: torch.Tensor, rows: torch.Tensor | None) -> torch.Tensor:
            return tensor if rows is None else tensor.index_select(0, rows.to(tensor.device))

        ordinal = 0   # the tensor's fixed position in the walk: salts its sample weights
        for runtime in self.runtimes:
            rows = self._adapter_rank_digest_rows(runtime)
            for parameter in runtime.parameters:
                key = id(parameter)
                ordinal += 1
                self._digest_tensor_into(acc["bf16"], take(parameter.detach(), rows), ordinal)
                master = self.adapter_masters.get(key)
                if master is not None:
                    self._digest_tensor_into(acc["master"], take(master, rows), ordinal)
                moments = self.moments.get(key)
                if moments is not None:
                    first, second = moments
                    self._digest_tensor_into(acc["m_int8"], take(first, rows), ordinal)
                    if second is not None:
                        self._digest_tensor_into(acc["v"], take(second, rows), ordinal)
                scales = self.adapter_momentum_scales.get(key)
                if scales is not None:
                    self._digest_tensor_into(acc["m_scales"], take(scales, rows), ordinal)
        return torch.cat([acc[c] for c in self._RANK_DIGEST_CATEGORIES])

    @torch.no_grad()
    def _adapter_rank_digest_check(self, device: torch.device) -> dict[str, float]:
        """All-gather (zero-filled rows + SUM over the box group) every rank's
        digest; count the ranks whose digest differs from the box's rank 0.
        Box sync promises bit-identical adapters and moments on every rank, so
        any difference (exact comparison) is a divergence; max_rel_diff sizes it."""
        world = int(self._adapter_box_world())
        rank = int(self._box_rank(self.runtimes[0]))
        mine = self._adapter_rank_digest_vector(device)
        gathered = torch.zeros((world, mine.numel()), dtype=torch.float64, device=device)
        gathered[min(rank, world - 1)].copy_(mine)
        if world > 1:
            self._adapter_all_reduce(gathered, "sum", "box:rank_digest")
        host = gathered.cpu()
        ref = host[0]
        both_nan = torch.isnan(host) & torch.isnan(ref).unsqueeze(0)
        differs = (host != ref.unsqueeze(0)) & ~both_nan        # identical NaN bytes are identical
        rel = torch.nan_to_num(
            (host - ref.unsqueeze(0)).abs() / ref.abs().clamp_min(1e-300).unsqueeze(0), nan=float("inf"))
        per_cat = differs.reshape(world, len(self._RANK_DIGEST_CATEGORIES), 3).any(dim=2)
        mismatch = int(differs.any(dim=1).sum())
        out = {
            "relora_adapter_rank_digest_checked": 1.0,
            "relora_adapter_rank_digest_world": float(world),
            "relora_adapter_rank_digest_mismatch": float(mismatch),
            "relora_adapter_rank_digest_max_rel_diff": float(rel[differs].max()) if mismatch else 0.0,
            "relora_adapter_rank_digest_nonfinite": float(int((~torch.isfinite(host)).any(dim=1).sum())),
        }
        for index, category in enumerate(self._RANK_DIGEST_CATEGORIES):
            out[f"relora_adapter_rank_digest_mismatch_{category}"] = float(per_cat[:, index].sum())
        if mismatch:
            bad = [int(r) for r in torch.nonzero(differs.any(dim=1)).reshape(-1)]
            print(
                f"WARNING relora_adapter_rank_digest_mismatch={mismatch} step={self._optimizer_steps} "
                f"box_rank={rank} ranks={bad} max_rel_diff={out['relora_adapter_rank_digest_max_rel_diff']:.3e} "
                + " ".join(f"{c}={int(per_cat[:, i].sum())}" for i, c in enumerate(self._RANK_DIGEST_CATEGORIES)),
                flush=True,
            )
        return out

    def _adapter_box_world(self) -> int:
        if self._adapter_collective is not None:
            return int(getattr(self._adapter_collective, "world_size", 1))
        return int(dist.get_world_size(self.adapter_reduce_group))

    @torch.no_grad()
    def _box_sync_adapter_grads(self, runtime: FederatedReLoRALayerRuntime) -> torch.Tensor:
        """Average this layer's adapter factor gradients over the box's ranks and
        return the row-active mask this rank must step with.

        Rows whose BASE VERSION differs across the ranks (a fold install landed
        on some ranks first -- the shm hand-off delivers it to the others within
        a poll) keep their LOCAL gradient until the install lands everywhere:
        their heads sit on different bases, so they are never averaged; once
        the versions agree the row is resynced from the leader (need_resync).
        Rows whose genesis EPOCH differs on an AGREED base (a unilateral
        RESET_HEAD / wrong-base reseed on some ranks) are reconciled at once:
        stepped locally this step, then overwritten with the leader's state
        (factors, masters, moments, steps, head_epochs/epochs) after the
        update, so the identity converges at the next step. The leader's head
        is canonical: a reset on the leader propagates to the box, a reset on a
        non-leader is undone (its anchor_reset marker stays armed). Rows every
        rank agrees on use the averaged gradient and a box-wide active mask, so
        identical genesis + identical updates keep the heads bit-identical."""
        device = runtime.state.device
        tag = f"L{runtime.layer_ordinal}"
        world = self._adapter_box_world()
        # Head IDENTITY (integrated review P1 #2, round 2): a row is averaged
        # only when every rank holds the SAME head -- the genesis epoch it was
        # seeded from AND the base version it sits on must agree. Local write
        # counters (head generations) never gate agreement: they only TRIGGER
        # a resync when they change (a unilateral RESET_HEAD / wrong-base
        # repair / freeze), so a row can never stay permanently out of
        # agreement because two ranks' counters drifted apart. `epochs` alone
        # is not an identity either: ordinary installs advance it.
        head_epochs = runtime.head_epochs.to(device)
        head_min = head_epochs.clone()
        head_max = head_epochs.clone()
        self._adapter_all_reduce(head_min, "min", f"{tag}:head_epoch_min")
        self._adapter_all_reduce(head_max, "max", f"{tag}:head_epoch_max")
        base_versions = runtime.base_versions.to(device)
        base_min = base_versions.clone()
        base_max = base_versions.clone()
        self._adapter_all_reduce(base_min, "min", f"{tag}:base_min")
        self._adapter_all_reduce(base_max, "max", f"{tag}:base_max")
        base_mismatch = base_min != base_max
        head_mismatch = head_min != head_max
        identity_mismatch = base_mismatch | head_mismatch
        agree = ~identity_mismatch
        # head-epoch skew on an agreed base: reconcile from the leader after
        # this step (see the docstring); base skew waits for the install
        reconcile = head_mismatch & ~base_mismatch
        self._box_sync_stats["identity_mismatch_rows"] += int(identity_mismatch.sum().item())
        self._box_sync_stats["base_skew_rows"] += int(base_mismatch.sum().item())
        self._box_sync_stats["head_epoch_skew_rows"] += int(reconcile.sum().item())
        if bool(base_mismatch.any()):
            self._box_sync_stats["base_skew_max"] = max(
                int(self._box_sync_stats["base_skew_max"]),
                int((base_max - base_min).max().item()),
            )
        self._note_box_base_skew(runtime, base_mismatch, base_min, base_max)
        generations = runtime.head_generation_view()
        tracked = self._box_gen_tracked.get(id(runtime))
        if tracked is None:
            tracked = generations.clone()
            self._box_gen_tracked[id(runtime)] = tracked
        head_changed = (generations != tracked).to(device)
        tracked.copy_(generations)
        frozen = runtime.frozen_experts.to(device)
        local_active = (runtime.step_assignment_counts > 0) & ~frozen
        box_active = local_active.to(torch.int32)
        self._adapter_all_reduce(box_active, "max", f"{tag}:active")
        # a row frozen HERE never becomes active through a peer (orphan freeze
        # keeps rank identity: Review WP2 review, P1 #2)
        box_active = (box_active > 0) & ~frozen
        if self._box_leader_evidence_active():
            # every member's step counts, one int64 collective per layer: the
            # box's leader stamps its evidence row with the box's token weight
            member_counts = torch.zeros(
                (world, runtime.n_experts), dtype=torch.int64, device=device
            )
            member_counts[self._box_rank(runtime)] = self._box_member_step_counts(runtime).to(
                device=device, dtype=torch.int64
            )
            self._adapter_all_reduce(member_counts, "sum", f"{tag}:member_counts")
            runtime.note_box_member_step_counts(member_counts)
        # Rows the ranks re-agree on this step were stepped locally while they
        # disagreed: their gradients stay local this step and, after the update,
        # the group's first rank broadcasts the rows' state so every rank is
        # bit-identical again (factors, masters, moments, step counters).
        prev = self._box_prev_agree.get(id(runtime))
        if prev is None:
            # first synced step (fresh process, or after a checkpoint load where
            # every rank restored its OWN adapters): establish identity by
            # resyncing every agreeing row from the group's first rank
            prev = torch.zeros_like(agree)
        # The resync decision is COLLECTIVE: a row is resynced when ANY rank
        # did not hold it in agreement last step (fresh process, checkpoint
        # load, a disagreement that just ended on that rank) OR wrote its head
        # outside the optimizer since last step (write counter changed), so
        # every rank joins the same broadcasts and every unilateral head write
        # is reconciled at the next step.
        need = (~prev | head_changed).to(torch.int32)
        self._adapter_all_reduce(need, "max", f"{tag}:need_resync")
        newly = agree & (need > 0)
        # reconciled rows hold the leader's state (and identity) by the next
        # step, so they count as agreeing for the next resync decision
        self._box_prev_agree[id(runtime)] = (agree | reconcile).clone()
        self._box_resync_ids[id(runtime)] = (newly | reconcile).nonzero(as_tuple=True)[0]
        agree = agree & ~newly
        disagree_ids = (~agree).nonzero(as_tuple=True)[0]
        frozen_ids = frozen.nonzero(as_tuple=True)[0]
        payload = 0
        # one presence collective per layer (a factor with no local gradient
        # still joins the sum with zeros when any peer has one)
        presence = torch.tensor(
            [0 if parameter.grad is None else 1 for parameter in runtime.parameters],
            dtype=torch.int32,
            device=device,
        )
        self._adapter_all_reduce(presence, "max", f"{tag}:presence")
        presence_flags = presence.tolist()
        for index, (name, parameter) in enumerate(
            zip(runtime.factor_names, runtime.parameters, strict=True)
        ):
            grad = parameter.grad
            if int(presence_flags[index]) == 0:
                continue
            if grad is None:
                parameter.grad = torch.zeros_like(parameter)
                grad = parameter.grad
            if not grad.is_contiguous():
                grad = grad.contiguous()
                parameter.grad = grad
            keep = grad.index_select(0, disagree_ids) if disagree_ids.numel() else None
            self._adapter_all_reduce(grad, "sum", f"{tag}:{name}:grad")
            grad.div_(world)
            payload += grad.numel() * grad.element_size()
            if keep is not None:
                grad.index_copy_(0, disagree_ids, keep)
            if frozen_ids.numel():
                grad.index_fill_(0, frozen_ids, 0)
        self._box_sync_stats["bytes"] += payload
        self._box_sync_stats["disagree_rows"] += int(disagree_ids.numel())
        self._box_sync_stats["resync_rows"] += int(self._box_resync_ids[id(runtime)].numel())
        # The clip norm below must be identical on every rank; rows carrying a
        # LOCAL gradient (generation disagreement) are excluded from it on
        # every rank (the finite check still sees every gradient).
        self._box_agree_ids[id(runtime)] = (
            None if disagree_ids.numel() == 0 else agree.nonzero(as_tuple=True)[0]
        )
        return torch.where(agree, box_active, local_active)

    @torch.no_grad()
    def _box_resync_rows(self, runtime: FederatedReLoRALayerRuntime) -> int:
        """After the update: rows that re-agreed (or are being reconciled) this
        step take the group's first rank's state -- factors, fp32 masters,
        moments + scales, step counters, token rewarm clocks, and the head
        identity (head_epochs, epochs) -- restoring bit-identity across the box."""
        ids = self._box_resync_ids.get(id(runtime))
        if ids is None or ids.numel() == 0:
            return 0
        tag = f"L{runtime.layer_ordinal}:resync"
        for name, parameter in zip(runtime.factor_names, runtime.parameters, strict=True):
            rows = parameter.detach().index_select(0, ids).contiguous()
            self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}:param")
            parameter.index_copy_(0, ids, rows)
            master = self.adapter_masters.get(id(parameter))
            if master is not None:
                rows = master.index_select(0, ids).contiguous()
                self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}:master")
                master.index_copy_(0, ids, rows)
            m, v = self.moments[id(parameter)]
            rows = m.index_select(0, ids).contiguous()
            self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}:m")
            m.index_copy_(0, ids, rows)
            if v is not None:
                rows = v.index_select(0, ids).contiguous()
                self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}:v")
                v.index_copy_(0, ids, rows)
            scales = self.adapter_momentum_scales.get(id(parameter))
            if scales is not None:
                rows = scales.index_select(0, ids).contiguous()
                self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}:scales")
                scales.index_copy_(0, ids, rows)
        steps = self.steps[id(runtime)]
        rows = steps.index_select(0, ids.to(steps.device)).contiguous()
        self._adapter_all_reduce(rows, "bcast", f"{tag}:steps")
        steps.index_copy_(0, ids.to(steps.device), rows)
        if self.config.fold_every_tokens and self.config.rewarm_tokens:
            # The rewarm clock belongs to the canonical head, just like its
            # moments. A unilateral reset may change both its start and its
            # pinned duration; retaining either local value breaks parity on
            # subsequent updates. Keep legacy collectives unchanged when off.
            for name in ("rewarm_lengths", "rewarm_token_starts", "rewarm_token_lengths"):
                tensor = getattr(self, name)[id(runtime)]
                tensor_ids = ids.to(tensor.device)
                rows = tensor.index_select(0, tensor_ids).contiguous()
                self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}")
                tensor.index_copy_(0, tensor_ids, rows)
        # the head identity travels with the head: a reconciled row (unilateral
        # reseed) must report the leader's genesis epoch from now on, or the
        # gate would see the same skew again next step
        device = runtime.state.device
        cpu_ids = ids.cpu()
        for name, tensor in (("head_epochs", runtime.head_epochs), ("epochs", runtime.epochs)):
            rows = tensor.index_select(0, cpu_ids).to(device).contiguous()
            self._adapter_all_reduce(rows, "bcast", f"{tag}:{name}")
            tensor.index_copy_(0, cpu_ids, rows.to(tensor.device))
        return int(ids.numel())

    # ------------------------------------------------------------------
    # A4 (R37 owner lane): coalesced box sync
    # ------------------------------------------------------------------
    # The legacy pair above issues, PER LAYER, eight small identity
    # collectives, one gradient all-reduce per factor and one broadcast per
    # resynced tensor, plus five host syncs. A production owner (32 layers x
    # 6 factors x 128 experts) pays ~420 serialised collectives and ~160 host
    # syncs per step for a few MB of payload: py-spy puts the optimizer step
    # at ~24% of a 12.3 s step, ~13% in `_box_sync_adapter_grads` and ~9% in
    # `_box_resync_rows`. The cost is the LAUNCH COUNT, not the bytes.
    #
    # The coalesced path below keeps every reduction and every mask
    # elementwise-identical to the legacy path -- same operands, same op, same
    # algebra, same order -- but issues ONE min + ONE max (+ one member-count
    # sum) for every layer's metadata and reads ONE host readback per step.
    # MESH_FEDERATED_RELORA_BOX_SYNC_COALESCE=0 restores the legacy path.

    def _box_stage_to_device(
        self, parts: list[torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        """The step's one host->device upload of the identity metadata.

        A pageable `.to(device)` is synchronous with respect to the training
        thread: it waits out the copy. The parts are assembled into a
        persistent PINNED int64 buffer and uploaded non-blocking instead, so
        the only place the thread waits for the device is the readback. Reuse
        across steps is safe because that readback syncs after this upload.
        Falls back to a plain copy when pinning is unavailable (CPU build)."""
        total = sum(int(part.numel()) for part in parts)
        buffer = self._box_host_staging
        if buffer is None or buffer.numel() != total:
            buffer = None
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    buffer = torch.empty(total, dtype=torch.int64, pin_memory=True)
                except (RuntimeError, NotImplementedError, AssertionError):
                    buffer = None
            if buffer is None:
                buffer = torch.empty(total, dtype=torch.int64)
            self._box_host_staging = buffer
        cursor = 0
        for part in parts:
            width = int(part.numel())
            if width:
                buffer[cursor : cursor + width].copy_(part.reshape(-1))
            cursor += width
        return buffer.to(device, non_blocking=bool(buffer.is_pinned()))

    def _box_sync_coalesce_active(self) -> bool:
        """Whether THIS box runs the coalesced path -- agreed collectively, once.

        The knob is a per-rank environment read and the two paths issue
        DIFFERENT collectives, so the choice cannot be left to the local value:
        a rank launched with COALESCE=0 next to peers on 1 would pair a
        one-layer min against a whole-optimizer min and hang the box (Review A4
        round 2, P1 #1). Both paths therefore open with the same one-element
        MIN at the first synced step, and the box falls back to the legacy path
        unless EVERY rank asked for the coalesced one. The flag is fixed for
        the process, so this costs one tiny collective and one read, once."""
        if not self.runtimes:
            return False
        agreed = self._box_sync_coalesce_agreed
        if agreed is None:
            flag = torch.tensor(
                [1 if self._box_sync_coalesce else 0],
                dtype=torch.int64,
                device=self.runtimes[0].state.device,
            )
            self._adapter_all_reduce(flag, "min", "box:coalesce")
            agreed = bool(int(flag.item()))
            self._box_sync_coalesce_agreed = agreed
            if agreed != bool(self._box_sync_coalesce):
                print(
                    "relora_box_sync_coalesce_disagreement="
                    + json.dumps(
                        {
                            "local": bool(self._box_sync_coalesce),
                            "agreed": agreed,
                            "composer": int(self.runtimes[0].composer_id),
                            "hint": "MESH_FEDERATED_RELORA_BOX_SYNC_COALESCE "
                            "differs across the box; the box fell back to the "
                            "legacy per-layer path",
                        }
                    ),
                    flush=True,
                )
        return agreed

    def _box_sync_layout(self) -> dict:
        """The structural, rank-identical layout of the coalesced buffers:
        every runtime's expert rows, then every runtime's factor slots, in
        `self.runtimes` order. Identical on every rank of the box (the roster
        and the module structure are sealed), so every rank fills and slices
        the flat buffers the same way. Cached: the runtime list is fixed."""
        cache = self._box_sync_layout_cache
        if cache is not None and cache["runtimes"] == len(self.runtimes):
            return cache
        expert_offsets: list[int] = []
        expert_counts: list[int] = []
        param_offsets: list[int] = []
        param_counts: list[int] = []
        experts = 0
        params = 0
        for runtime in self.runtimes:
            expert_offsets.append(experts)
            expert_counts.append(int(runtime.n_experts))
            experts += int(runtime.n_experts)
            param_offsets.append(params)
            param_counts.append(len(runtime.parameters))
            params += len(runtime.parameters)
        cache = {
            "runtimes": len(self.runtimes),
            "expert_offsets": expert_offsets,
            "expert_counts": expert_counts,
            "experts": experts,
            "param_offsets": param_offsets,
            "param_counts": param_counts,
            "params": params,
        }
        self._box_sync_layout_cache = cache
        return cache

    @torch.no_grad()
    def _box_sync_metadata(self, layout: dict) -> dict:
        """Phase 1: every layer's identity metadata in ONE min + ONE max
        collective (+ one member-count sum), then the per-layer masks and ONE
        host readback.

        The flat MIN buffer carries [head_epochs, base_versions]; the flat MAX
        buffer carries [head_epochs, base_versions, active, need_resync,
        presence]. Those are exactly the legacy per-layer collectives, so the
        reduced values -- and therefore every mask below -- are identical."""
        device = self.runtimes[0].state.device
        world = self._adapter_box_world()
        experts = int(layout["experts"])
        params = int(layout["params"])
        # ---- local contributions ------------------------------------------
        # The CPU-resident identity vectors travel in ONE host->device copy
        # (the legacy path pays two per layer). The head-write generations are
        # compared and re-tracked BEFORE the collective, exactly as the legacy
        # path does for its layer, so `need` carries this rank's head writes.
        changed_parts: list[torch.Tensor] = []
        for runtime in self.runtimes:
            generations = runtime.head_generation_view()
            tracked = self._box_gen_tracked.get(id(runtime))
            if tracked is None:
                tracked = generations.clone()
                self._box_gen_tracked[id(runtime)] = tracked
            changed_parts.append((generations != tracked).to(torch.int64))
            tracked.copy_(generations)
        presence_local = torch.tensor(
            [
                0 if parameter.grad is None else 1
                for runtime in self.runtimes
                for parameter in runtime.parameters
            ],
            dtype=torch.int64,
        )
        staged = self._box_stage_to_device(
            [
                torch.cat([runtime.head_epochs for runtime in self.runtimes]).to(
                    torch.int64
                ),
                torch.cat([runtime.base_versions for runtime in self.runtimes]).to(
                    torch.int64
                ),
                torch.cat(changed_parts),
                presence_local,
                # the gradient bucket cap travels with them: storing a Python
                # scalar into a CUDA view is a blocking copy of its own
                # (Review A4 round 4, P2 #1)
                torch.tensor([int(self._box_sync_bucket_bytes)], dtype=torch.int64),
            ],
            device,
        )
        head_local = staged[0:experts]
        base_local = staged[experts : 2 * experts]
        head_changed = staged[2 * experts : 3 * experts] > 0
        presence_staged = staged[3 * experts : 3 * experts + params]
        cap_staged = staged[3 * experts + params :]
        frozen = torch.cat(
            [runtime.frozen_experts.to(device) for runtime in self.runtimes]
        )
        counts = torch.cat(
            [
                runtime.step_assignment_counts.to(device=device, dtype=torch.int64)
                for runtime in self.runtimes
            ]
        )
        # a row frozen HERE is never active and never becomes active through a
        # peer (orphan freeze keeps rank identity: Review WP2 review, P1 #2)
        local_active = (counts > 0) & ~frozen
        prev_agree = torch.cat(
            [
                (
                    torch.zeros(
                        int(runtime.n_experts), dtype=torch.bool, device=device
                    )
                    if self._box_prev_agree.get(id(runtime)) is None
                    else self._box_prev_agree[id(runtime)].to(device)
                )
                for runtime in self.runtimes
            ]
        )
        # The resync decision is COLLECTIVE: a row is resynced when ANY rank
        # did not hold it in agreement last step or wrote its head outside the
        # optimizer since last step (see `_box_sync_adapter_grads`).
        need = (~prev_agree) | head_changed
        meta_min = torch.empty(2 * experts + 1, dtype=torch.int64, device=device)
        meta_min[:experts] = head_local
        meta_min[experts : 2 * experts] = base_local
        # the gradient bucket cap rides the min reduction: every rank plans
        # with the SMALLEST cap in the box, so the plans cannot diverge
        meta_min[2 * experts :] = cap_staged
        meta_max = torch.empty(
            4 * experts + params, dtype=torch.int64, device=device
        )
        meta_max[: 2 * experts] = meta_min[: 2 * experts]
        meta_max[2 * experts : 3 * experts] = local_active
        meta_max[3 * experts : 4 * experts] = need
        meta_max[4 * experts :] = presence_staged
        self._adapter_all_reduce(meta_min, "min", "box:meta_min")
        self._adapter_all_reduce(meta_max, "max", "box:meta_max")
        member: torch.Tensor | None = None
        if self._box_leader_evidence_active():
            # every member's step counts, ONE int64 collective for the whole
            # box: the box's leader stamps its evidence row with the box's
            # token weight
            member = torch.zeros(
                (world, experts), dtype=torch.int64, device=device
            )
            member[self._box_rank(self.runtimes[0])] = (
                counts
                if not self._window_member_extra
                else torch.cat(
                    [
                        self._box_member_step_counts(runtime).to(device=device, dtype=torch.int64)
                        for runtime in self.runtimes
                    ]
                )
            )
            self._adapter_all_reduce(member, "sum", "box:member_counts")
        # ---- masks (identical algebra to the legacy path) -------------------
        head_min = meta_min[:experts]
        base_min = meta_min[experts : 2 * experts]
        head_max = meta_max[:experts]
        base_max = meta_max[experts : 2 * experts]
        base_mismatch = base_min != base_max
        head_mismatch = head_min != head_max
        identity_mismatch = base_mismatch | head_mismatch
        agreed = ~identity_mismatch
        # head-epoch skew on an agreed base: reconcile from the leader after
        # this step; base skew waits for the install
        reconcile = head_mismatch & ~base_mismatch
        box_active = (meta_max[2 * experts : 3 * experts] > 0) & ~frozen
        need_any = meta_max[3 * experts : 4 * experts] > 0
        presence = meta_max[4 * experts :]
        newly = agreed & need_any
        resync = newly | reconcile
        prev_next = agreed | reconcile
        agree = agreed & ~newly
        active = torch.where(agree, box_active, local_active)
        steps_max, crossed_any = self._box_note_base_skew_flat(
            layout, base_mismatch, device
        )
        zero = torch.zeros((), dtype=torch.int64, device=device)
        skew_max = (
            torch.where(base_mismatch, base_max - base_min, zero).max()
            if experts
            else zero
        )
        # ---- ONE host readback ---------------------------------------------
        # Everything the host needs this step -- the stats counters, the
        # gradient presence, and the agree/resync/frozen masks the id lists and
        # the per-layer fast paths are cut from -- in a single D2H.
        parts = [
            torch.stack(
                [
                    identity_mismatch.sum(),
                    base_mismatch.sum(),
                    reconcile.sum(),
                    skew_max,
                    steps_max,
                    (~agree).sum(),
                    resync.sum(),
                    crossed_any.to(torch.int64),
                ]
            ),
            meta_min[2 * experts :],
            presence,
            agree.to(torch.int64),
            resync.to(torch.int64),
            frozen.to(torch.int64),
        ]
        if member is not None:
            parts.append(member.reshape(-1))
        host = torch.cat(parts).cpu()
        values = host[:9].tolist()
        self._box_sync_bucket_agreed = max(1, int(values[8]))
        cursor = 9
        presence_flags = host[cursor : cursor + params].tolist()
        cursor += params
        agree_host = host[cursor : cursor + experts].bool()
        cursor += experts
        resync_host = host[cursor : cursor + experts].bool()
        cursor += experts
        frozen_host = host[cursor : cursor + experts].bool()
        cursor += experts
        if member is not None:
            member_host = host[cursor : cursor + world * experts].reshape(
                world, experts
            )
            for index, runtime in enumerate(self.runtimes):
                offset = layout["expert_offsets"][index]
                width = layout["expert_counts"][index]
                runtime.note_box_member_step_counts(
                    member_host[:, offset : offset + width].contiguous()
                )
        stats = self._box_sync_stats
        stats["identity_mismatch_rows"] += int(values[0])
        stats["base_skew_rows"] += int(values[1])
        stats["head_epoch_skew_rows"] += int(values[2])
        stats["base_skew_max"] = max(int(stats["base_skew_max"]), int(values[3]))
        stats["base_skew_steps_max"] = max(
            int(stats["base_skew_steps_max"]), int(values[4])
        )
        stats["disagree_rows"] += int(values[5])
        stats["resync_rows"] += int(values[6])
        if int(values[7]):
            self._box_report_base_skew(layout, base_min, base_max)
        # ---- per-layer views, id lists and the row masks --------------------
        # The id lists are cut on the HOST from the readback and staged back in
        # ONE host->device copy: `nonzero` on the device would sync per layer.
        host_chunks: list[torch.Tensor] = []
        spans: list[tuple[str, int, int, int]] = []
        for index, runtime in enumerate(self.runtimes):
            offset = layout["expert_offsets"][index]
            width = layout["expert_counts"][index]
            agree_layer = agree_host[offset : offset + width]
            if not bool(agree_layer.all()):
                ids = agree_layer.nonzero(as_tuple=True)[0]
                spans.append(("agree", index, sum(c.numel() for c in host_chunks), ids.numel()))
                host_chunks.append(ids)
            resync_layer = resync_host[offset : offset + width]
            if bool(resync_layer.any()):
                ids = resync_layer.nonzero(as_tuple=True)[0]
                spans.append(("resync", index, sum(c.numel() for c in host_chunks), ids.numel()))
                host_chunks.append(ids)
        combined_host = (
            torch.cat(host_chunks) if host_chunks else torch.zeros(0, dtype=torch.int64)
        )
        combined = combined_host.to(device)
        empty_ids = torch.zeros(0, dtype=torch.int64, device=device)
        agree_ids: dict[int, torch.Tensor | None] = {
            id(runtime): None for runtime in self.runtimes
        }
        resync_ids: dict[int, torch.Tensor] = {
            id(runtime): empty_ids for runtime in self.runtimes
        }
        resync_ids_host: dict[int, torch.Tensor] = {}
        for kind, index, start, length in spans:
            runtime = self.runtimes[index]
            if kind == "agree":
                agree_ids[id(runtime)] = combined[start : start + length]
            else:
                resync_ids[id(runtime)] = combined[start : start + length]
                resync_ids_host[id(runtime)] = combined_host[start : start + length]
        active_masks: dict[int, torch.Tensor] = {}
        disagree_layer: list[bool] = []
        frozen_layer: list[bool] = []
        for index, runtime in enumerate(self.runtimes):
            offset = layout["expert_offsets"][index]
            width = layout["expert_counts"][index]
            self._box_prev_agree[id(runtime)] = prev_next[
                offset : offset + width
            ].clone()
            active_masks[id(runtime)] = active[offset : offset + width]
            disagree_layer.append(
                not bool(agree_host[offset : offset + width].all())
            )
            frozen_layer.append(bool(frozen_host[offset : offset + width].any()))
        # The clip norm below must be identical on every rank; rows carrying a
        # LOCAL gradient are excluded from it on every rank (the finite check
        # still sees every gradient).
        self._box_agree_ids = agree_ids
        self._box_resync_ids = resync_ids
        self._box_resync_ids_host = resync_ids_host
        self._box_resync_any = bool(int(values[6]))
        return {
            "world": world,
            "device": device,
            "active": active_masks,
            "presence": presence_flags,
            "agree": agree,
            "frozen": frozen,
            "disagree_layer": disagree_layer,
            "frozen_layer": frozen_layer,
            "resync_ids_host": resync_ids_host,
        }

    @torch.no_grad()
    def _box_note_base_skew_flat(
        self, layout: dict, base_mismatch: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat twin of `_note_box_base_skew`: one add/mul over every layer's
        streak (the per-runtime entries are views into one buffer) and a
        device-side max/crossed, so the alarm costs no host sync of its own --
        its two scalars ride the step's single readback."""
        experts = int(layout["experts"])
        streak = self._box_base_skew_streak_flat
        if streak is None or streak.numel() != experts:
            streak = torch.zeros(experts, dtype=torch.int64, device=device)
            self._box_base_skew_streak_flat = streak
            for index, runtime in enumerate(self.runtimes):
                offset = layout["expert_offsets"][index]
                width = layout["expert_counts"][index]
                self._box_base_skew_streak[id(runtime)] = streak[
                    offset : offset + width
                ]
        streak.add_(1).mul_(base_mismatch.to(streak.dtype))
        if self._box_skew_alarm_steps is None:
            try:
                self._box_skew_alarm_steps = max(
                    1,
                    int(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_BOX_SKEW_ALARM_STEPS", "64"
                        )
                        or 64
                    ),
                )
            except (TypeError, ValueError):
                self._box_skew_alarm_steps = 64
        if experts == 0:
            zero = torch.zeros((), dtype=torch.int64, device=device)
            return zero, zero.bool()
        crossed = streak == int(self._box_skew_alarm_steps)
        self._box_skew_crossed_mask = crossed
        return streak.max(), crossed.any()

    def _box_report_base_skew(
        self, layout: dict, base_min: torch.Tensor, base_max: torch.Tensor
    ) -> None:
        """The legacy per-layer skew alarm, reached only when the step's single
        readback says a row crossed the threshold."""
        crossed_mask = self._box_skew_crossed_mask
        if crossed_mask is None:
            return
        # one device read for the whole optimizer, then host arithmetic: the
        # legacy path took a `nonzero` and up to 24 element reads PER LAYER on
        # the alarm step (Review A4 round 1, P2 #5)
        experts = int(layout["experts"])
        landed = torch.cat(
            [crossed_mask.to(torch.int64), base_min, base_max]
        ).to("cpu")
        crossed_host = landed[:experts].bool()
        base_min = landed[experts : 2 * experts]
        base_max = landed[2 * experts :]
        for index, runtime in enumerate(self.runtimes):
            offset = layout["expert_offsets"][index]
            width = layout["expert_counts"][index]
            crossed = crossed_host[offset : offset + width].nonzero(as_tuple=True)[0]
            if crossed.numel() == 0:
                continue
            self._box_skew_alarms += int(crossed.numel())
            if self._box_skew_alarms > 8 and self._box_skew_alarms % 100 != 0:
                continue
            rows = crossed[:8].tolist()
            layer_min = base_min[offset : offset + width]
            layer_max = base_max[offset : offset + width]
            print(
                "relora_box_base_skew_persistent="
                + json.dumps(
                    {
                        "layer": int(runtime.layer_ordinal),
                        "composer": int(runtime.composer_id),
                        "rows": int(crossed.numel()),
                        "steps": int(self._box_skew_alarm_steps),
                        "experts": [
                            {
                                "expert": int(e),
                                "base_local": int(runtime.base_versions[int(e)]),
                                "base_min": int(layer_min[int(e)]),
                                "base_max": int(layer_max[int(e)]),
                            }
                            for e in rows
                        ],
                        "total": int(self._box_skew_alarms),
                        "hint": "a rank of this box is not installing fold state "
                        "(node-level relay state needs the shm hand-off)",
                    }
                ),
                flush=True,
            )

    @staticmethod
    def _box_row_view(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """A row mask shaped to broadcast over `like` (rows = dim 0)."""
        return mask.reshape((mask.numel(),) + (1,) * (like.dim() - 1))

    @staticmethod
    def _box_foreach_copy(
        destinations: list[torch.Tensor], sources: list[torch.Tensor]
    ) -> None:
        """One multi-tensor copy instead of N launches (the pack/unpack of a
        bucket is 2 x the bucket's bytes of device traffic; the LAUNCHES are
        what A4 is buying back)."""
        if not destinations:
            return
        batched = getattr(torch, "_foreach_copy_", None)
        if batched is not None:
            batched(destinations, sources)
            return
        for destination, source in zip(destinations, sources, strict=True):
            destination.copy_(source)

    def _box_bucket_plan(
        self, presence: list[int], cap: int | None = None
    ) -> list[list[tuple[int, int]]]:
        """Group every PRESENT factor gradient into contiguous, single-dtype,
        size-capped buckets (MESH_FEDERATED_RELORA_BOX_SYNC_BUCKET_MB, 64 MiB).

        A pure function of the AGREED presence vector and the sealed module
        structure, so every rank builds the identical plan and issues the
        identical all-reduces in the identical order. A factor larger than the
        cap gets a bucket of its own."""
        layout = self._box_sync_layout()
        if cap is None:
            cap = self._box_sync_bucket_agreed or self._box_sync_bucket_bytes
        cap = max(1, int(cap))
        buckets: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []
        current_bytes = 0
        current_dtype: torch.dtype | None = None
        for index, runtime in enumerate(self.runtimes):
            offset = layout["param_offsets"][index]
            for position, parameter in enumerate(runtime.parameters):
                if not int(presence[offset + position]):
                    continue
                size = parameter.numel() * parameter.element_size()
                if current and (
                    parameter.dtype != current_dtype or current_bytes + size > cap
                ):
                    buckets.append(current)
                    current = []
                    current_bytes = 0
                current_dtype = parameter.dtype
                current.append((index, position))
                current_bytes += size
        if current:
            buckets.append(current)
        return buckets

    @torch.no_grad()
    def _box_reduce_bucket(
        self, bucket: int, entries: list[tuple[int, int]], layout: dict, meta: dict
    ) -> int:
        """One bucket: pack, ONE SUM all-reduce, unpack. Every reference to the
        staging buffer is a local of this call, so it is released before the
        next bucket allocates (Review A4 round 2, P2 #2)."""
        world = int(meta["world"])
        device = meta["device"]
        agree = meta["agree"]
        frozen = meta["frozen"]
        payload = 0
        grads: list[torch.Tensor] = []
        for index, position in entries:
            parameter = self.runtimes[index].parameters[position]
            grad = parameter.grad
            if grad is None:
                # a peer has one: join the sum with zeros
                parameter.grad = torch.zeros_like(parameter)
                grad = parameter.grad
            if not grad.is_contiguous():
                grad = grad.contiguous()
                parameter.grad = grad
            grads.append(grad)
            payload += grad.numel() * grad.element_size()
        leading = entries[0][0]
        if len(entries) == 1 and not meta["disagree_layer"][leading]:
            # nothing to preserve: reduce in place, no staging at all
            grad = grads[0]
            self._adapter_all_reduce(grad, "sum", f"box:grads:{bucket}")
            grad.div_(world)
            if meta["frozen_layer"][leading]:
                offset = layout["expert_offsets"][leading]
                width = layout["expert_counts"][leading]
                grad.masked_fill_(
                    self._box_row_view(frozen[offset : offset + width], grad), 0
                )
            return payload
        total = sum(grad.numel() for grad in grads)
        buffer = torch.empty(total, dtype=grads[0].dtype, device=device)
        views: list[torch.Tensor] = []
        cursor = 0
        for grad in grads:
            views.append(buffer[cursor : cursor + grad.numel()].view_as(grad))
            cursor += grad.numel()
        self._box_foreach_copy(views, grads)
        self._adapter_all_reduce(buffer, "sum", f"box:grads:{bucket}")
        buffer.div_(world)
        plain_destinations: list[torch.Tensor] = []
        plain_sources: list[torch.Tensor] = []
        zero_after: list[tuple[torch.Tensor, torch.Tensor]] = []
        for (index, _position), grad, view in zip(entries, grads, views, strict=True):
            offset = layout["expert_offsets"][index]
            width = layout["expert_counts"][index]
            if meta["disagree_layer"][index]:
                # rows out of agreement keep their LOCAL gradient; the
                # transient dies with the copy, so a layer that is BOTH
                # skewed and frozen never holds two (Review A4 round 4, P2 #2)
                grad.copy_(
                    torch.where(
                        self._box_row_view(~agree[offset : offset + width], grad),
                        grad,
                        view,
                    )
                )
            else:
                plain_destinations.append(grad)
                plain_sources.append(view)
            if meta["frozen_layer"][index]:
                zero_after.append(
                    (grad, self._box_row_view(frozen[offset : offset + width], grad))
                )
        self._box_foreach_copy(plain_destinations, plain_sources)
        # after the reduced rows landed: frozen wins, in place (the legacy
        # index_copy-then-index_fill order)
        for grad, mask in zero_after:
            grad.masked_fill_(mask, 0)
        return payload

    @torch.no_grad()
    def _box_sync_grads(self, layout: dict, meta: dict) -> None:
        """Phase 2: average the box's factor gradients, ONE SUM all-reduce per
        bucket instead of one per factor per layer.

        The gradients themselves are never destroyed: the bucket buffer IS the
        staging copy, so restoring the LOCAL gradient of a row out of agreement
        needs no second copy and the transient is bounded by the bucket cap
        rather than by the lane's gradient footprint. Post-processing is the
        legacy one expressed with the device masks instead of `nonzero` id
        lists: rows out of agreement keep their local gradient, frozen rows are
        zeroed afterwards (frozen wins, as in the legacy index_copy-then-
        index_fill order), and a factor no rank holds a gradient for is skipped
        on every rank (presence is a box-wide max)."""
        payload = 0
        plan = self._box_bucket_plan(meta["presence"], self._box_sync_bucket_agreed)
        for bucket, entries in enumerate(plan):
            payload += self._box_reduce_bucket(bucket, entries, layout, meta)
        self._box_sync_stats["bytes"] += payload

    @torch.no_grad()
    def _box_sync_adapter_grads_coalesced(self) -> dict[int, torch.Tensor]:
        """The coalesced twin of `_box_sync_adapter_grads` for the WHOLE
        optimizer: identical semantics, one collective per op kind."""
        layout = self._box_sync_layout()
        meta = self._box_sync_metadata(layout)
        self._box_sync_grads(layout, meta)
        return meta["active"]

    @torch.no_grad()
    def _box_resync_rows_coalesced(self) -> int:
        """Coalesced twin of `_box_resync_rows` for the WHOLE optimizer.

        Every layer's resynced rows, for every tensor that travels with the
        head -- factors, fp32 masters, moments + scales, step counters, token
        rewarm clocks and the head identity (head_epochs, epochs) -- are packed
        by (residency, dtype) into ONE flat buffer per group and broadcast from
        the group's first rank in ONE collective, then scattered back with
        index_copy_. The legacy path issues one broadcast per tensor per layer
        (~36 per layer, ~1150 for a 32-layer owner) whenever any row resyncs.

        WHETHER a layer takes part is collectively agreed -- the resync mask is
        cut from the step's min/max reductions, so it is identical on every
        rank -- and the tensor order is structural, so every rank issues the
        identical broadcasts in the identical order. With no resynced row
        anywhere the whole path is skipped on every rank at once (no
        collective, no allocation). The CPU-resident head identity travels
        through one host->device staging buffer and returns in one
        device->host copy for the whole optimizer, not two per layer."""
        if not self._box_resync_any:
            return 0
        device = self.runtimes[0].state.device
        groups: dict[tuple[bool, torch.dtype], list[tuple]] = {}
        rows_total = 0
        for runtime in self.runtimes:
            ids = self._box_resync_ids.get(id(runtime))
            if ids is None or ids.numel() == 0:
                continue
            ids_host = self._box_resync_ids_host.get(id(runtime))
            if ids_host is None:
                ids_host = ids.to("cpu")
            rows_total += int(ids.numel())
            staged: list[torch.Tensor] = []
            for parameter in runtime.parameters:
                staged.append(parameter.detach())
                master = self.adapter_masters.get(id(parameter))
                if master is not None:
                    staged.append(master)
                first, second = self.moments[id(parameter)]
                staged.append(first)
                if second is not None:
                    staged.append(second)
                scales = self.adapter_momentum_scales.get(id(parameter))
                if scales is not None:
                    staged.append(scales)
            staged.append(self.steps[id(runtime)])
            if self.config.fold_every_tokens and self.config.rewarm_tokens:
                # The rewarm clock belongs to the canonical head, just like its
                # moments (a unilateral reset may move both its start and its
                # pinned duration). Off = the legacy set of tensors, exactly.
                for name in (
                    "rewarm_lengths",
                    "rewarm_token_starts",
                    "rewarm_token_lengths",
                ):
                    staged.append(getattr(self, name)[id(runtime)])
            # the head identity travels with the head: a reconciled row must
            # report the leader's genesis epoch from now on
            staged.append(runtime.head_epochs)
            staged.append(runtime.epochs)
            for tensor in staged:
                on_host = tensor.device.type != device.type
                key = (on_host, tensor.dtype)
                width = int(tensor[0].numel()) if tensor.shape[0] else 0
                groups.setdefault(key, []).append(
                    (
                        tensor,
                        ids_host if on_host else ids,
                        ids_host,
                        int(ids.numel()) * width,
                    )
                )
        # The startup resync covers EVERY agreeing row of every layer, so a
        # group is capped at the same byte budget as a gradient bucket and each
        # chunk's buffer is released before the next is allocated: packing a
        # whole lane's factors + masters + moments at once would be multiple
        # GiB (Review A4 round 1, P1 #2). The chunking is a pure function of the
        # agreed row counts, the structural tensor order and the agreed cap, so
        # every rank cuts the identical chunks.
        cap = max(1, int(self._box_sync_bucket_agreed or self._box_sync_bucket_bytes))
        chunk_index = 0
        for (on_host, dtype), group in groups.items():
            itemsize = group[0][0].element_size()
            start = 0
            while start < len(group):
                stop = start
                total = 0
                while stop < len(group):
                    size = group[stop][3]
                    if stop > start and (total + size) * itemsize > cap:
                        break
                    total += size
                    stop += 1
                self._box_broadcast_chunk(
                    chunk_index, group[start:stop], total, dtype, on_host, device
                )
                chunk_index += 1
                start = stop
        return rows_total

    @torch.no_grad()
    def _box_broadcast_chunk(
        self,
        chunk: int,
        entries: list[tuple],
        total: int,
        dtype: torch.dtype,
        on_host: bool,
        device: torch.device,
    ) -> None:
        """One resync chunk: pack the rows, ONE broadcast from the group's
        first rank, scatter back. Every reference to the staging buffers is a
        local of this call, so they are released before the next chunk
        allocates (Review A4 round 2, P2 #2)."""
        staging = (
            torch.empty(total, dtype=dtype)
            if on_host
            else torch.empty(total, dtype=dtype, device=device)
        )
        cursor = 0
        for tensor, select, _ids_host, size in entries:
            if size:
                # gather straight into the slice: an index_select() transient
                # would double the chunk's peak (Review A4 round 3, P2 #1)
                torch.index_select(
                    tensor,
                    0,
                    select,
                    out=staging[cursor : cursor + size].view(
                        (select.numel(),) + tuple(tensor.shape[1:])
                    ),
                )
            cursor += size
        buffer = staging.to(device) if on_host else staging
        self._adapter_all_reduce(buffer, "bcast", f"box:resync:{chunk}")
        landed = buffer.to("cpu") if on_host else buffer
        cursor = 0
        for tensor, select, _ids_host, size in entries:
            if size:
                tensor.index_copy_(
                    0,
                    select,
                    landed[cursor : cursor + size].view(
                        (select.numel(),) + tuple(tensor.shape[1:])
                    ),
                )
            cursor += size

    # ---- leader-only evidence under box sync (WP11) ---------------------------
    def _box_leader_evidence_active(self) -> bool:
        """Only the box's leader ships evidence for rows the box holds
        bit-identically: box sync on, box-scoped genesis, a real span."""
        return bool(
            self.config.adapter_box_leader_evidence
            and self.config.adapter_genesis_scope == "box"
            and int(self.config.adapter_node_span) > 1
            and self._adapter_box_sync_active()
        )

    def _box_members(self, runtime: FederatedReLoRALayerRuntime) -> list[int]:
        """The box's composer ids in group-rank order (composer ids are
        box-aligned: base = position x node_span, see gen_prod_wrappers)."""
        span = max(1, int(self.config.adapter_node_span))
        start = (int(runtime.composer_id) // span) * span
        return [start + i for i in range(self._adapter_box_world())]

    def _box_rank(self, runtime: FederatedReLoRALayerRuntime) -> int:
        span = max(1, int(self.config.adapter_node_span))
        if (
            self._adapter_collective is None
            and self.adapter_reduce_group is not None
            and dist.is_available()
            and dist.is_initialized()
        ):
            return int(dist.get_rank(self.adapter_reduce_group))
        return int(runtime.composer_id) % span

    def box_evidence_leader(self, runtime: FederatedReLoRALayerRuntime, expert_id: int) -> int:
        """The composer that ships this row's evidence for the box: the OWNER
        when it lives on the box (its row stays structural and lands on the
        local floor), else the box's first composer -- or, with
        box_evidence_leader_hashed, the member picked by a stable hash of
        (layer, expert), so the foreign rows' capture spreads over the box."""
        members = self._box_members(runtime)
        owner = int(physical_owner(int(expert_id), max(1, int(runtime.world_size)), layer_index=runtime.layer_ordinal))
        if owner in members:
            return owner
        if self.config.box_evidence_leader_hashed:
            return members[
                stable_key_phase(runtime.layer_ordinal, expert_id, len(members), salt="box_leader")
            ]
        return members[0]

    def _box_row_in_agreement(self, runtime: FederatedReLoRALayerRuntime, expert_id: int) -> bool:
        prev = self._box_prev_agree.get(id(runtime))
        if prev is None:
            return False
        return bool(prev[int(expert_id)]) and not bool(runtime.frozen_experts[int(expert_id)])

    def box_evidence_row(self, runtime: FederatedReLoRALayerRuntime, expert_id: int):
        """None unless THIS rank ships this row for its box; else
        (participants, participant_counts, assignment_count, total_assignment_count):
        the box's composer ids, each member's window token count since this
        rank's last anchor, and their sums -- the weight the owner folds."""
        if not self._box_leader_evidence_active():
            return None
        if not self._box_row_in_agreement(runtime, expert_id):
            return None
        if self.box_evidence_leader(runtime, expert_id) != int(runtime.composer_id):
            return None
        counts = runtime.box_window_counts(int(expert_id))
        if counts is None:
            return None
        window, total = counts
        members = self._box_members(runtime)
        if len(window) != len(members):
            return None
        return (
            tuple(members),
            tuple(window),
            int(sum(window)),
            int(total),
            runtime.box_member_totals_at(int(expert_id)),
        )

    def box_evidence_skip(self, runtime: FederatedReLoRALayerRuntime, expert_id: int) -> bool:
        """True when this rank must not capture this row: the box holds it
        bit-identically and another rank is its leader."""
        if not self._box_leader_evidence_active():
            return False
        if not self._box_row_in_agreement(runtime, expert_id):
            return False
        return self.box_evidence_leader(runtime, expert_id) != int(runtime.composer_id)

    def note_box_evidence(self, *, leader_rows: int = 0, skipped_rows: int = 0, bytes_saved: int = 0) -> None:
        stats = self._box_evidence_stats
        stats["leader_rows"] += int(leader_rows)
        stats["skipped_rows"] += int(skipped_rows)
        stats["bytes_saved"] += int(bytes_saved)

    def _note_box_base_skew(
        self,
        runtime: FederatedReLoRALayerRuntime,
        base_mismatch: torch.Tensor,
        base_min: torch.Tensor,
        base_max: torch.Tensor,
    ) -> None:
        """Track per-row base-version skew streaks and print (rate-limited) when
        a row has been skewed for MESH_FEDERATED_RELORA_BOX_SKEW_ALARM_STEPS
        consecutive steps: an install that never lands on some rank (the CPU
        soak's node-level state without the shm hand-off) shows up here as a
        row the box reduction never covers."""
        streak = self._box_base_skew_streak.get(id(runtime))
        if streak is None or streak.shape != base_mismatch.shape:
            streak = torch.zeros(base_mismatch.shape, dtype=torch.int64, device=base_mismatch.device)
            self._box_base_skew_streak[id(runtime)] = streak
        streak.add_(1).mul_(base_mismatch.to(streak.dtype))
        if streak.numel():
            self._box_sync_stats["base_skew_steps_max"] = max(
                int(self._box_sync_stats["base_skew_steps_max"]), int(streak.max().item())
            )
        if self._box_skew_alarm_steps is None:
            try:
                self._box_skew_alarm_steps = max(
                    1, int(os.environ.get("MESH_FEDERATED_RELORA_BOX_SKEW_ALARM_STEPS", "64") or 64)
                )
            except (TypeError, ValueError):
                self._box_skew_alarm_steps = 64
        crossed = (streak == int(self._box_skew_alarm_steps)).nonzero(as_tuple=True)[0]
        if crossed.numel() == 0:
            return
        self._box_skew_alarms += int(crossed.numel())
        if self._box_skew_alarms > 8 and self._box_skew_alarms % 100 != 0:
            return
        rows = crossed[:8].tolist()
        print(
            "relora_box_base_skew_persistent="
            + json.dumps(
                {
                    "layer": int(runtime.layer_ordinal),
                    "composer": int(runtime.composer_id),
                    "rows": int(crossed.numel()),
                    "steps": int(self._box_skew_alarm_steps),
                    "experts": [
                        {
                            "expert": int(e),
                            "base_local": int(runtime.base_versions[int(e)]),
                            "base_min": int(base_min[int(e)]),
                            "base_max": int(base_max[int(e)]),
                        }
                        for e in rows
                    ],
                    "total": int(self._box_skew_alarms),
                    "hint": "a rank of this box is not installing fold state "
                    "(node-level relay state needs the shm hand-off)",
                }
            ),
            flush=True,
        )

    def _adapter_active_mask(
        self, runtime: FederatedReLoRALayerRuntime, box_active: dict[int, torch.Tensor]
    ) -> torch.Tensor:
        mask = box_active.get(id(runtime))
        if mask is None:
            mask = runtime.step_assignment_counts > 0
        hold = self._ga_hold_masks.get(id(runtime))
        if hold is not None:
            # T8: rows held for gradient-aligned sampling take no update.
            mask = mask & ~hold
        frozen = getattr(runtime, "drain_frozen", ())
        if frozen:
            mask = mask.clone()
            mask[list(frozen)] = False
        return mask

    # ------------------------------------------------------------------
    # T8 (NEXT.md 5A.2): gradient-aligned reseed -- the step-boundary driver
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _ga_process_ready(
        self, runtime: FederatedReLoRALayerRuntime, *, collective: bool, key_suffix: str = ""
    ) -> list[int]:
        """Align the rows whose sample is complete and hand their slots to
        armed rows. Under box sync the ``ga_ready`` MIN all-reduce is issued
        UNCONDITIONALLY by every caller (the caller guarantees every rank
        calls this at the same point); the sample / token SUMs are
        conditioned only on the reduced agreed set. Returns the agreed ids."""
        device = runtime.state.device
        ready_ids = sorted(int(runtime.ga_slot_expert[s]) for s in runtime.ga_ready_slots())
        for eid in ready_ids:
            runtime.ga_state[eid] = _GA_READY
        agreed_ids = ready_ids
        if collective:
            flag = torch.zeros(runtime.n_experts, dtype=torch.int32, device=device)
            if ready_ids:
                flag[torch.tensor(ready_ids, dtype=torch.long, device=device)] = 1
            self._adapter_all_reduce(flag, "min", f"L{runtime.layer_ordinal}:ga_ready{key_suffix}")
            agreed_ids = [int(i) for i in torch.nonzero(flag > 0).flatten().tolist()]
        if not agreed_ids:
            return []
        slots = [int(runtime.ga_slot_of[eid]) for eid in agreed_ids]
        slot_index = torch.tensor(slots, dtype=torch.long, device=device)
        samples = [bank.index_select(0, slot_index).to(torch.float32) for bank in runtime.ga_bank]
        tokens = runtime.ga_slot_tokens.index_select(0, slot_index).clone()
        if collective:
            for p, sample in enumerate(samples):
                self._adapter_all_reduce(sample, "sum", f"L{runtime.layer_ordinal}:ga_sample{p}{key_suffix}")
            self._adapter_all_reduce(tokens, "sum", f"L{runtime.layer_ordinal}:ga_tokens{key_suffix}")
        fleet_tokens = None
        if runtime.config.fold_every_tokens:
            from mesh.runtime.fold_cadence import fleet_clock

            fleet_tokens = int(fleet_clock(runtime).tokens)
        aligned = runtime.ga_align_rows(agreed_ids, samples, tokens.tolist(), fleet_tokens=fleet_tokens)
        if aligned:
            # The 5 rewarm rule is measured from the ALIGNED init.
            self.steps[id(runtime)][torch.tensor(aligned, dtype=torch.long, device=device)] = 0
            self._reset_token_rewarm(runtime, aligned)
            if self._box_leader_evidence_active():
                # Only the box's evidence leader captures the row: drop the
                # first-fold reference on the other ranks (host RAM).
                for eid in aligned:
                    if self.box_evidence_leader(runtime, eid) != int(runtime.composer_id):
                        runtime.ga_ref_us.pop(eid, None)
                        runtime.ga_ref_anchor_sig.pop(eid, None)
                        runtime.ga_pending_first_fold.discard(eid)
        self._ga_step_stats["aligned"] += len(aligned)
        self._ga_step_stats["fallback"] += len(agreed_ids) - len(aligned)
        runtime.ga_finished_this_step.update(int(e) for e in agreed_ids)
        # Hand-off: the freed slots take the next armed rows at once.
        runtime._ga_assign_slots()
        return agreed_ids

    @torch.no_grad()
    def microbatch_boundary(self) -> None:
        """Per-MICRO-BATCH wave hook (owner correction 2026-09-19): the
        trainer calls this after every micro-batch's backward, outside any
        graph capture. Advances the host sample counters; a slot that sampled
        its K micro-batches aligns its row and hands off immediately, so the
        S slots of a layer serve ceil(E/S) waves in ceil(E/S) x K
        micro-batches instead of one wave per optimizer step. Box sync: ONE
        unconditional MAX all-reduce of a per-layer "any ready" flag every
        call (every rank calls this once per micro-batch), then the per-layer
        collectives only for layers ready somewhere (symmetric)."""
        runtimes = [rt for rt in self.runtimes if getattr(rt, "ga_enabled", False)]
        if not runtimes:
            return
        for runtime in runtimes:
            runtime.ga_note_microbatch_host()
        self._ga_hook_index += 1
        collective = self._adapter_box_sync_active() and self._adapter_box_world() > 1
        if collective:
            device = runtimes[0].state.device
            any_ready = torch.tensor(
                [1 if runtime.ga_ready_slots() else 0 for runtime in runtimes],
                dtype=torch.int32,
                device=device,
            )
            self._adapter_all_reduce(any_ready, "max", f"ga_any_ready#m{self._ga_hook_index}")
            selected = [rt for rt, flag in zip(runtimes, any_ready.tolist()) if flag > 0]
        else:
            selected = [rt for rt in runtimes if rt.ga_ready_slots()]
        for runtime in selected:
            self._ga_process_ready(runtime, collective=collective, key_suffix=f"#m{self._ga_hook_index}")

    @torch.no_grad()
    def _ga_step(self, runtime: FederatedReLoRALayerRuntime, *, box_sync: bool) -> torch.Tensor | None:
        """Step-boundary driver: align rows whose sample completed since the
        last micro-batch hook (or every ready row when the trainer never
        calls the hook: waves then advance per step), apply the hold
        deadline, hand free slots to armed rows, and return the hold mask
        (device bool) or None when nothing is held.

        Box sync (review r1 B1): the collectives NEVER depend on this rank's
        local pending state -- every rank issues the ``ga_ready`` MIN and the
        ``ga_hold`` MAX all-reduce on every step of a ga-enabled runtime (an
        all-zero payload when nothing is pending); the sample / token SUMs
        are conditioned only on the REDUCED agreed set. Rows held on any
        rank are held on every rank, so asymmetric resets never let the
        ranks' heads diverge: the odd rank waits for agreement until its
        hold deadline, then keeps the seeded (leader-resynced) head."""
        if not runtime.ga_enabled:
            return None
        device = runtime.state.device
        collective = box_sync and self._adapter_box_world() > 1
        k = int(runtime.config.adapter_reseed_sample_batches)
        max_hold = int(runtime.config.adapter_reseed_hold_max_steps)
        pending = runtime.ga_state != _GA_IDLE
        runtime.ga_hold_steps[pending] += 1
        self._ga_process_ready(runtime, collective=collective)
        # Deadlines: a sampling/ready row that never landed or was never
        # agreed keeps the seeded head (counted); armed rows wait for a slot.
        expired: list[tuple[int, str]] = []
        for eid in torch.nonzero(
            (runtime.ga_state == _GA_SAMPLING) | (runtime.ga_state == _GA_READY)
        ).flatten().tolist():
            eid = int(eid)
            if int(runtime.ga_hold_steps[eid]) < max_hold:
                continue
            slot = int(runtime.ga_slot_of[eid])
            sampled = runtime.ga_slot_host_sampled[slot] if slot >= 0 else 0
            expired.append((eid, "fallback_not_agreed" if sampled >= k else "fallback_no_sample"))
        for eid, reason in expired:
            runtime.ga_fallback_rows([eid], reason)
            self._ga_step_stats["fallback"] += 1
        self._ga_step_stats["waiting_agreement"] += int((runtime.ga_state == _GA_READY).sum().item())
        runtime._ga_assign_slots()
        self._ga_step_stats["pending"] += runtime.ga_pending_count()
        # Rows that left the state machine THIS step (aligned or fallen back,
        # at a micro-batch boundary or here) stay held for this step: their
        # accumulated gradients were taken against the pre-alignment head.
        # Their first update is next step.
        finished = sorted(runtime.ga_finished_this_step | {eid for eid, _reason in expired})
        runtime.ga_finished_this_step = set()
        hold = runtime.ga_hold_mask()
        if finished:
            hold[torch.tensor(finished, dtype=torch.long, device=device)] = True
        if collective:
            # UNCONDITIONAL: rows held anywhere in the box are held everywhere.
            hold_flag = hold.to(torch.int32)
            self._adapter_all_reduce(hold_flag, "max", f"L{runtime.layer_ordinal}:ga_hold")
            hold = hold_flag > 0
        if not bool(hold.any()):
            return None
        return hold

    def _ga_drain_events(self) -> None:
        """Rank-0 telemetry lines (contract_logger) + step aggregates."""
        for runtime in self.runtimes:
            if not getattr(runtime, "ga_enabled", False):
                continue
            first_fold = runtime.ga_first_fold_events
            for event in first_fold:
                stats = self._ga_first_fold_stats
                stats["count"] += 1
                stats["cos_sum"] += float(event["cos_mean"])
                stats["cos_min"] = min(stats["cos_min"], float(event["cos_mean"]))
            if self.contract_logger is not None:
                if runtime.ga_align_events and self._ga_log_lines < 4096:
                    self._ga_log_lines += 1
                    self.contract_logger(
                        "relora_ga_align=" + json.dumps(runtime.ga_align_events[:64], sort_keys=True)
                    )
                if first_fold and self._ga_log_lines < 4096:
                    self._ga_log_lines += 1
                    self.contract_logger(
                        "relora_ga_first_fold=" + json.dumps(first_fold[:64], sort_keys=True)
                    )
            runtime.ga_align_events.clear()
            first_fold.clear()

    # ------------------------------------------------------------------
    # T8 (NEXT.md 5A.3): LoRA-Pro factor-gradient correction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _lorapro_correct_grads(self, runtime: FederatedReLoRALayerRuntime, active: torch.Tensor) -> None:
        """Replace the raw factor gradients of the active rows by the LoRA-Pro
        corrected ones IN PLACE, AFTER the lane-wide clip coefficient was taken
        from the raw gradients (AdamW downstream sees the adjusted gradients;
        moments on the adjusted gradients per NEXT.md 5A.3). Rows whose
        adjusted/raw norm ratio exceeds ``adapter_grad_correction_max_ratio``
        keep the raw gradient for the step (counted)."""
        from mesh.model.lora_pro import lora_pro_correct

        started = time.perf_counter()
        ids = torch.nonzero(active).flatten()
        if ids.numel() == 0:
            return
        scale = float(runtime.config.scale)
        eps = float(runtime.config.adapter_grad_correction_eps)
        max_ratio = float(runtime.config.adapter_grad_correction_max_ratio)
        for factor_a, factor_b in runtime.factor_pairs:
            if factor_a.grad is None or factor_b.grad is None:
                continue
            ga_raw = factor_a.grad.index_select(0, ids)
            gb_raw = factor_b.grad.index_select(0, ids)
            ga_pro, gb_pro, ok = lora_pro_correct(
                ga_raw,
                gb_raw,
                factor_a.detach().index_select(0, ids),
                factor_b.detach().index_select(0, ids),
                scale=scale,
                eps=eps,
            )
            raw_norm = (
                ga_raw.float().flatten(1).square().sum(dim=1)
                + gb_raw.float().flatten(1).square().sum(dim=1)
            ).sqrt()
            new_norm = (
                ga_pro.flatten(1).square().sum(dim=1) + gb_pro.flatten(1).square().sum(dim=1)
            ).sqrt()
            ratio = torch.where(raw_norm > 0, new_norm / raw_norm.clamp_min(1e-30), torch.ones_like(raw_norm))
            capped = ratio > max_ratio
            keep = (~capped).view(-1, 1, 1)
            ga_pro = torch.where(keep, ga_pro, ga_raw.float())
            gb_pro = torch.where(keep, gb_pro, gb_raw.float())
            ratio = torch.where(capped, torch.ones_like(ratio), ratio)
            # Device accumulators, read ONCE per step in the metrics (no
            # per-pair host syncs, review r2 N6).
            acc = self._lorapro_device_stats(ratio.device)
            acc[0] += ratio.sum()
            acc[1] = torch.maximum(acc[1], ratio.max())
            acc[2] += capped.sum()
            acc[3] += (~ok).sum()
            self._lorapro_stats["rows"] += int(ids.numel())
            factor_a.grad.index_copy_(0, ids, ga_pro.to(factor_a.grad.dtype))
            factor_b.grad.index_copy_(0, ids, gb_pro.to(factor_b.grad.dtype))
        self._lorapro_stats["ms"] += (time.perf_counter() - started) * 1000.0

    def _lorapro_device_stats(self, device) -> torch.Tensor:
        """(4,) fp32 accumulator on ``device``: ratio sum, ratio max, capped
        rows, non-finite rows for the current step."""
        acc = self._lorapro_dev_acc
        if acc is None or acc.device != device:
            acc = self._lorapro_dev_acc = torch.zeros(4, dtype=torch.float32, device=device)
        return acc

    def _lorapro_read_device_stats(self) -> None:
        """One host transfer per step: fold the device accumulators into the
        host stats and zero them."""
        acc = self._lorapro_dev_acc
        if acc is None:
            return
        ratio_sum, ratio_max, capped, nonfinite = acc.tolist()
        self._lorapro_stats["ratio_sum"] += float(ratio_sum)
        self._lorapro_stats["ratio_max"] = max(float(self._lorapro_stats.get("ratio_max", 0.0)), float(ratio_max))
        self._lorapro_stats["capped_rows_total"] = self._lorapro_stats.get("capped_rows_total", 0) + int(capped)
        self._lorapro_stats["nonfinite_rows_total"] += int(nonfinite)
        acc.zero_()

    @torch.no_grad()
    def _a5_hoist_active(self) -> bool:
        """r37 A5: the per-step host-read hoist, read at CALL time so a live run can be
        rolled back without a restart. `_a5_step_sync_hoist` is a per-instance override
        for the harnesses (two optimizers with different settings in one process)."""
        override = getattr(self, "_a5_step_sync_hoist", None)
        if override is not None:
            return bool(override)
        return _step_sync_hoist_active()

    def _step_frozen_counts(self) -> list[int] | None:
        """This step's frozen row count per layer, read from the device ONCE.

        r37 A5. ``None`` restores the per-layer ``any()`` / ``sum().item()`` reads
        (``MESH_FEDERATED_RELORA_STEP_SYNC_HOIST=0``), as does a lane whose runtimes do
        not carry a frozen mask."""
        if not self._a5_hoist_active():
            return None
        masks = [getattr(runtime, "frozen_experts", None) for runtime in self.runtimes]
        if any(mask is None for mask in masks):
            return None
        return [int(value) for value in _stacked_host_values([m.sum() for m in masks])]

    def _adapter_master_changed_mask(
        self, runtime: FederatedReLoRALayerRuntime, generations: torch.Tensor
    ) -> torch.Tensor:
        """Rows whose fp32 master must be re-rooted on the live factor. Pure device
        work: no host read, so a whole lane's worth can be built before reading any."""
        tracked = self._adapter_master_generations[id(runtime)]
        changed = (generations != tracked).to(runtime.state.device)
        # Content check: any writer that bypasses the optimizer (Tier-1
        # consensus installs, a stage-seam restore that drops the optimizer
        # payload, repairs) leaves the factor != bf16(master); those rows
        # re-root on the factor (Review WP2 review, P1 #3/#4). The optimizer
        # itself always leaves factor == bf16(master), so ordinary steps
        # match exactly and this is one elementwise compare per tensor.
        for parameter in runtime.parameters:
            master = self.adapter_masters.get(id(parameter))
            if master is None:
                continue
            mirror = master.to(parameter.dtype)
            differs = (parameter.detach() != mirror).flatten(1).any(dim=1)
            changed |= differs
        return changed

    def _plan_adapter_master_sync(self) -> dict[int, tuple] | None:
        """{id(runtime): (changed mask or None, generations)} for the WHOLE lane.

        r37 A5. `_sync_adapter_masters` ends in `changed.nonzero()`, whose output shape
        is data dependent -- on CUDA that is a device synchronization, taken PER LAYER, to
        discover that in the steady state nothing was re-seeded at all. The masks cost no
        host read, so they are all built here and ONE stacked `any()` says which layers
        need the `nonzero` (and the index_copy) at all.

        Safe to build up front: everything that writes another layer's parameters or
        masters -- the box resync, the reseed step -- has already run when this is called,
        and the caller's loop body only touches its OWN runtime.

        ``None`` restores the per-layer path.
        """
        if not self.adapter_masters or not self._a5_hoist_active():
            return None
        generations = {
            id(runtime): runtime.head_generation_view() for runtime in self.runtimes
        }
        masks = {
            id(runtime): self._adapter_master_changed_mask(
                runtime, generations[id(runtime)]
            )
            for runtime in self.runtimes
        }
        order = list(masks)
        flags = _stacked_host_values([masks[rid].any() for rid in order])
        return {
            rid: ((masks[rid] if bool(flag) else None), generations[rid])
            for rid, flag in zip(order, flags, strict=True)
        }

    def _sync_adapter_masters(
        self, runtime: FederatedReLoRALayerRuntime, *, plan: dict | None = None
    ) -> int:
        """Re-root the fp32 masters of rows whose head was re-seeded since the
        last step (every reset path bumps the head generation)."""
        if not self.adapter_masters:
            return 0
        entry = None if plan is None else plan.get(id(runtime))
        if entry is None:
            generations = runtime.head_generation_view()
            changed = self._adapter_master_changed_mask(runtime, generations)
        else:
            changed, generations = entry
        tracked = self._adapter_master_generations[id(runtime)]
        if changed is None:
            # The step's single read already said this layer has nothing to re-root.
            tracked.copy_(generations)
            return 0
        ids = changed.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            tracked.copy_(generations)
            return 0
        for parameter in runtime.parameters:
            master = self.adapter_masters.get(id(parameter))
            if master is None:
                continue
            master.index_copy_(0, ids, parameter.detach().index_select(0, ids).to(torch.float32))
        tracked.copy_(generations)
        return int(ids.numel())

    def _adamw_moments_load(
        self, parameter: torch.nn.Parameter, m: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if m.dtype == torch.int8:
            rows = int(parameter.shape[0])
            scales = self.adapter_momentum_scales[id(parameter)]
            m_f = _dequantize_blockwise_int8(
                m.reshape(rows, -1),
                scales,
                block_size=self.config.adapter_muon_state_block_size,
                dtype=torch.float32,
            ).view_as(parameter)
        else:
            m_f = m.float()
        return m_f, v.float()

    def _adamw_moments_store(
        self,
        parameter: torch.nn.Parameter,
        m: torch.Tensor,
        v: torch.Tensor,
        m_f: torch.Tensor,
        v_f: torch.Tensor,
    ) -> None:
        if m.dtype == torch.int8:
            rows = int(parameter.shape[0])
            quantized, scales = _quantize_blockwise_int8(
                m_f.reshape(rows, -1),
                block_size=self.config.adapter_muon_state_block_size,
            )
            m.copy_(quantized.view_as(parameter))
            self.adapter_momentum_scales[id(parameter)].copy_(scales)
        else:
            m.copy_(m_f)
        v.copy_(v_f.to(v.dtype))

    def _adapter_master_bytes(self) -> int:
        return sum(int(t.numel()) * 4 for t in self.adapter_masters.values())

    @torch.no_grad()
    def launch_box_sync(self, scheduled_lr: float, *, collective_prefix=(), check_sequence=False) -> None:
        """Issue on the training thread and existing group; compute on a side
        stream so the trunk stream does not inherit adapter Work dependencies.
        Metadata readback still gates bucket selection. No new communicator.
        Call immediately before step(), after the last external adapter-grad consumer.
        The caller must agree check_sequence across ranks before launching.
        """
        if os.environ.get("MESH_STEP_END_OVERLAP", "0") != "1":
            return
        if getattr(self, "_pending_step_phases", None) is not None:
            raise RuntimeError("box sync already launched")
        if self._adapter_collective is not None:
            raise RuntimeError("step-end overlap requires the native distributed group")
        if self._adapter_box_sync_active() and not self._box_sync_coalesce_active():
            raise RuntimeError("step-end overlap requires coalesced box sync")
        device = self.runtimes[0].state.device
        stream = None
        if device.type == "cuda":
            stream = getattr(self, "_step_end_stream", None)
            if stream is None:
                stream = self._step_end_stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
        self._overlap_works = []
        self._overlap_sequence = list(collective_prefix)
        self._overlap_issuing = True
        phases = self._step_phases(scheduled_lr)
        import contextlib
        try:
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                try:
                    next(phases)
                    result = None
                except StopIteration as done:
                    result = done.value
            self._pending_step_phases = (phases, scheduled_lr, stream, result)
        except BaseException:
            try:
                self._join_box_sync(stream)
            finally:
                phases.close()
            raise
        finally:
            self._overlap_issuing = False
        if check_sequence and self._adapter_box_sync_active():
            from mesh.runtime.step_end_overlap import check_collective_sequence
            try:
                check_collective_sequence(self._overlap_sequence, group=self.adapter_reduce_group,
                                          device=device, step=self._optimizer_steps)
            except BaseException:
                try:
                    self._join_box_sync(stream)
                finally:
                    phases.close()
                raise

    def _join_box_sync(self, stream):
        """Order every issued work and copy-out on the consuming stream."""
        error = None
        try:
            for work in self._overlap_works:
                try:
                    work.wait()
                except BaseException as exc:
                    if error is None:
                        error = exc
        finally:
            if stream is not None:
                torch.cuda.current_stream(self.runtimes[0].state.device).wait_stream(stream)
            self._pending_step_phases = None
            self._overlap_works = []
        if error is not None:
            raise error

    @torch.no_grad()
    def step(self, scheduled_lr: float) -> dict[str, float | int]:
        pending = getattr(self, "_pending_step_phases", None)
        if pending is None:
            phases = self._step_phases(scheduled_lr)
            # The default path does not yield: preserve its exact operation order.
        else:
            phases, launched_lr, stream, result = pending
        try:
            if pending is not None:
                self._join_box_sync(stream)
                if stream is not None:
                    current = torch.cuda.current_stream(self.runtimes[0].state.device)
                    from mesh.runtime.step_end_overlap import record_phase_tensors
                    if phases.gi_frame is not None:
                        record_phase_tensors(phases.gi_frame.f_locals, current)
                    for runtime in self.runtimes:
                        record_phase_tensors([p.grad for p in runtime.parameters], current)
                if scheduled_lr != launched_lr:
                    raise ValueError("scheduled LR changed after box-sync launch")
                if result is not None:
                    return result
            try:
                next(phases)
            except StopIteration as done:
                return done.value
            raise RuntimeError("unexpected step-end phase boundary")
        finally:
            phases.close()

    def _step_phases(self, scheduled_lr: float):
        started = time.perf_counter()
        self._optimizer_steps += 1
        # n18 RCA (start035): live rows and the rank-local adapter gradient
        # norm, taken FIRST -- before a K>1 window close drops stale-
        # generation rows, before the frozen mask, GA holds and box sync.
        _live_rows_t, _live_norm_t = self._live_row_probe()
        # r37 A6 owner step cadence. A window opens on its first step with the
        # K in force THEN (a live change lands at the next window); the lap
        # runs on the window's K-th step over the MEAN gradient. K=1: every
        # step is a lap and nothing below this block is touched.
        if self._owner_step_window == 0:
            self._owner_step_every_active = self.effective_owner_step_every()
            if self._owner_step_every_active > 1:
                self._owner_window_open_snapshot()
        else:
            self._owner_window_refresh_reset_rows()
        self._owner_step_window += 1
        _window_steps = self._owner_step_window
        if _window_steps < self._owner_step_every_active:
            self._owner_window_defer()
            self._owner_step_skipped_total += 1
            # The GA micro-batch hook numbering restarts every step on every
            # rank (its collectives are keyed by it); the GA row counters keep
            # accumulating and land in the lap's row for the whole window.
            self._ga_hook_index = 0
            return self._owner_cadence_skipped_metrics(
                started, live_probe=(_live_rows_t, _live_norm_t)
            )
        if _window_steps > 1:
            self._owner_window_close(_window_steps)
        elif self._window_pending_credit:
            # a one-step window (K=1) reached with credit a discard left behind
            for runtime in self.runtimes:
                self._owner_window_flush_credit(runtime, None)
        # Orphan freeze: frozen rows carry no routing credit and no gradient
        # into either optimizer path below.
        frozen_rows = 0
        # r37 A5: one stacked device->host read for the whole lane's frozen counts. The
        # legacy shape was `frozen_experts.any()` per layer (plus a `sum().item()` on any
        # layer that had one) -- 32 to 64 synchronizations per step on a 32-layer owner,
        # for one integer each, before the step had done anything.
        _frozen_counts = self._step_frozen_counts()
        for _index, _runtime in enumerate(self.runtimes):
            frozen_rows += _runtime.apply_frozen_mask(
                frozen_count=None if _frozen_counts is None else _frozen_counts[_index]
            )
        self._advance_owner_rewarm()
        self._owner_step_thread_ms = 0.0
        self._owner_lane_wait_ms_step = 0.0
        self._owner_lane_release_sync_ms = 0.0
        collect_adapter_muon_telemetry = (
            self.config.adapter_optimizer == "lora_muon"
            and (
                self._optimizer_steps == 1
                or self._optimizer_steps % self._adapter_muon_telemetry_every == 0
            )
        )
        device = self.runtimes[0].state.device
        # Intra-composer owner-gradient reduction (G>1) FIRST: the owner
        # clip coefficient below must be computed from the REDUCED
        # gradients, or each replica clips the shared sum with its own
        # coefficient and the replicas' masters diverge (Review round two,
        # #1). G=1 (production) reduces nothing.
        for runtime in self.runtimes:
            self._reduce_owner_grads_intra_composer(runtime)
        self._owner_grads_prereduced = True
        # Adapter box sync (WP2): average the factor gradients over the box's
        # ranks BEFORE the clip norm below (the clip coefficient must be computed
        # from the reduced gradients, or the ranks clip the shared mean with
        # different coefficients and their heads diverge).
        self._box_sync_stats = {"bytes": 0, "ms": 0.0, "disagree_rows": 0, "resync_rows": 0, "identity_mismatch_rows": 0, "base_skew_rows": 0, "head_epoch_skew_rows": 0, "base_skew_max": 0, "base_skew_steps_max": 0, "active": 0}
        self._box_agree_ids = {}
        self._box_resync_ids = {}
        self._box_resync_ids_host = {}
        self._box_resync_any = False
        box_active: dict[int, torch.Tensor] = {}
        if self._adapter_box_sync_active():
            sync_started = time.perf_counter()
            if self._box_sync_coalesce_active():
                # A4: one collective per op kind for the whole optimizer
                box_active = self._box_sync_adapter_grads_coalesced()
            else:
                for runtime in self.runtimes:
                    box_active[id(runtime)] = self._box_sync_adapter_grads(runtime)
            self._box_sync_stats["ms"] = (time.perf_counter() - sync_started) * 1000.0
            self._box_sync_stats["active"] = 1
        if getattr(self, "_overlap_issuing", False):
            yield  # step() joins payload and copy-out before any adapter consumer
        # ---- T8 (NEXT.md 5A): gradient-aligned reseed step ----------------
        # BEFORE the clip norm below: held rows contribute no gradient (their
        # accumulated gradients were taken against the pre-alignment head).
        # LoRA-Pro runs AFTER the raw-norm clip coefficient (see below).
        self._refresh_live_reseed_mode()
        self._ga_sync_enable()
        self._ga_hold_masks = {}
        for runtime in self.runtimes:
            hold = self._ga_step(runtime, box_sync=bool(box_active))
            if hold is None:
                continue
            self._ga_hold_masks[id(runtime)] = hold
            hold_ids = torch.nonzero(hold).flatten()
            if hold_ids.numel() == 0:
                continue
            for parameter in runtime.parameters:
                if parameter.grad is not None:
                    parameter.grad.index_fill_(0, hold_ids, 0)
        correction_mode = self.live_adapter_grad_correction_mode()
        self._lorapro_stats.update({"rows": 0, "ratio_sum": 0.0, "ratio_max": 0.0, "ms": 0.0,
                                    "active": int(correction_mode == "lorapro")})
        adapter_gradients: list[torch.Tensor] = []
        owner_gradients: list[torch.Tensor] = []
        adapter_parameter_tensors = 0
        adapter_clip_gradients: list[torch.Tensor] = []
        for runtime in self.runtimes:
            agree_ids = self._box_agree_ids.get(id(runtime))
            for parameter in runtime.parameters:
                adapter_parameter_tensors += 1
                if parameter.grad is not None:
                    grad = parameter.grad.detach()
                    adapter_gradients.append(grad)
                    # box sync with a generation disagreement this step: the
                    # shared clip coefficient sees only the box-averaged rows;
                    # the finite check (below) still sees every gradient
                    adapter_clip_gradients.append(
                        grad if agree_ids is None else grad.index_select(0, agree_ids)
                    )
            for gradient in runtime.owner_gradient_tensors:
                owner_gradients.append(gradient.detach())

        def combined_norm(gradients: list[torch.Tensor]) -> torch.Tensor:
            if not gradients:
                return torch.zeros((), dtype=torch.float32, device=device)
            per_tensor = torch._foreach_norm(
                gradients,
                2.0,
                dtype=torch.float32,
            )
            return torch.linalg.vector_norm(torch.stack(per_tensor))

        adapter_grad_norm = combined_norm(adapter_clip_gradients)
        owner_grad_norm = combined_norm(owner_gradients)
        adapter_full_norm = (
            adapter_grad_norm
            if len(adapter_clip_gradients) == len(adapter_gradients)
            and all(a is b for a, b in zip(adapter_clip_gradients, adapter_gradients))
            else combined_norm(adapter_gradients)
        )
        norms_finite = (
            torch.isfinite(adapter_grad_norm)
            & torch.isfinite(adapter_full_norm)
            & torch.isfinite(owner_grad_norm)
        )
        if device.type == "cuda" and hasattr(torch, "_assert_async"):
            torch._assert_async(
                norms_finite,
                "non-finite federated ReLoRA adapter or owner gradient norm",
            )
        elif not bool(norms_finite):
            failures = []
            for runtime in self.runtimes:
                for factor_name, parameter in zip(
                    runtime.factor_names, runtime.parameters, strict=True
                ):
                    if parameter.grad is None:
                        continue
                    finite = torch.isfinite(parameter.grad)
                    if not bool(finite.all()):
                        failures.append(
                            f"layer={runtime.layer_ordinal}:{factor_name}:"
                            f"nonfinite={int((~finite).sum().item())}"
                        )
                if runtime.owner_full_enabled and runtime.owner_gradient_tensors:
                    for projection, gradient in zip(
                        runtime.projection_names,
                        runtime.owner_gradient_tensors,
                        strict=True,
                    ):
                        finite = torch.isfinite(gradient)
                        if not bool(finite.all()):
                            failures.append(
                                f"layer={runtime.layer_ordinal}:owner_{projection}:"
                                f"nonfinite={int((~finite).sum().item())}"
                            )
            detail = ", ".join(failures[:8]) or "finite factors overflowed global norm"
            raise FloatingPointError(
                f"non-finite federated ReLoRA adapter gradient: {detail}"
            )
        if self.config.max_grad_norm > 0.0:
            adapter_clip = torch.clamp(
                torch.tensor(
                    self.config.max_grad_norm,
                    device=adapter_grad_norm.device,
                    dtype=adapter_grad_norm.dtype,
                )
                / adapter_grad_norm.clamp_min(1e-12),
                max=1.0,
            )
        else:
            adapter_clip = torch.ones_like(adapter_grad_norm)
        if self.config.owner_max_grad_norm > 0.0:
            owner_clip = torch.clamp(
                torch.tensor(
                    self.config.owner_max_grad_norm,
                    device=owner_grad_norm.device,
                    dtype=owner_grad_norm.dtype,
                )
                / owner_grad_norm.clamp_min(1e-12),
                max=1.0,
            )
        else:
            owner_clip = torch.ones_like(owner_grad_norm)
        if correction_mode == "lorapro":
            # T8 LoRA-Pro (review r1 I2): the lane-wide clip coefficient above
            # is computed from the RAW gradients exactly as on the legacy
            # path and applied to the corrected ones below, so one expert's
            # post-reseed transient (the correction divides by B^T B ~ lr^2 m
            # right after a reseed) cannot shrink every expert's step; the
            # per-row max-ratio guard bounds the transient row itself.
            for runtime in self.runtimes:
                correct_rows = self._adapter_active_mask(runtime, box_active) & ~runtime.frozen_experts
                self._lorapro_correct_grads(runtime, correct_rows)
        lr = float(scheduled_lr) * float(self.config.learning_rate_multiplier)
        if lr < 0.0:
            raise ValueError("federated ReLoRA learning rate must be non-negative")
        lr_adapter = self._adapter_lr(lr)
        self._log_lr_contract(scheduled_lr, lr, lr_adapter)
        active_total = torch.zeros(
            (), dtype=torch.int64, device=self.runtimes[0].state.device
        )
        owner_active_total = 0
        owner_update_norm_sq = torch.zeros(
            (), dtype=torch.float32, device=device
        )
        self._owner_token_scales = []
        self._owner_token_share_rows = []
        owner_gradient_bytes = 0
        adapter_tangent_norm_sq = torch.zeros(
            (), dtype=torch.float32, device=device
        )
        adapter_muon_alignment_sum = torch.zeros_like(adapter_tangent_norm_sq)
        adapter_muon_condition_sum = torch.zeros_like(adapter_tangent_norm_sq)
        adapter_muon_condition_max = torch.zeros_like(adapter_tangent_norm_sq)
        adapter_muon_balance_sum = torch.zeros_like(adapter_tangent_norm_sq)
        adapter_muon_eta_sum = torch.zeros_like(adapter_tangent_norm_sq)
        adapter_muon_samples = 0
        owner_clip_value = (
            1.0
            # pure-ReLoRA owners: no owner gradient, no clip, no D2H sync
            if not owner_gradients
            and all(getattr(r, "owner_full_step_disabled", False) for r in self.runtimes)
            else float(owner_clip.item())
        )
        warm_sum = torch.zeros((), dtype=torch.float32, device=device)
        warm_min = torch.ones((), dtype=torch.float32, device=device)
        warm_max = torch.zeros((), dtype=torch.float32, device=device)
        # Owner-master lane: one host sync for every layer's touched set.
        # The intra-composer MAX reduction of the touched masks (G>1) must
        # precede that read, or a row touched only by a peer replica would
        # be skipped locally and the replicas' masters/momentum diverge
        # (Review review #1): run every layer's reduction first, then read
        # once. G=1 (production) reduces nothing; the sync path keeps its
        # per-layer call order untouched.
        self._owner_touched_lists = (
            self._owner_touched_slot_lists() if self._owner_lane is not None else None
        )
        # Lambda exposure is the mean applied eta*WD across active factor
        # pairs, including ambient and per-row rewarm scaling. No collective.
        self._adapter_decay_exposure = (
            {id(runtime): (torch.zeros((), device=device), 0) for runtime in self.runtimes}
            if self.config.adapter_optimizer == "lora_muon"
            and os.environ.get("MESH_LR_SCHEDULE_SPEC", "").strip() == "lambda_v2"
            else None
        )
        grouped_lora_muon = (
            self.config.adapter_optimizer == "lora_muon"
            and self._adapter_muon_group_layers > 1
        )
        grouped_prepared: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        if grouped_lora_muon:
            ordered_prepared = []
            for runtime in self.runtimes:
                active = self._adapter_active_mask(runtime, box_active)
                active_total.add_(active.sum())
                steps = self.steps[id(runtime)]
                steps.add_(active.to(steps.dtype))
                step_float = steps.clamp_min(1).to(torch.float32)
                warm = self._adapter_rewarm_scale(runtime, step_float)
                active_ids = active.nonzero(as_tuple=True)[0]
                grouped_prepared[id(runtime)] = (active, warm)
                ordered_prepared.append((runtime, active_ids, warm))
            group_size = self._adapter_muon_group_layers
            for start in range(0, len(ordered_prepared), group_size):
                group_totals, group_samples = (
                    self._step_adapter_lora_muon_group(
                        ordered_prepared[start : start + group_size],
                        lr=lr_adapter,
                        adapter_clip=adapter_clip,
                        collect_diagnostics=collect_adapter_muon_telemetry,
                    )
                )
                adapter_tangent_norm_sq.add_(
                    group_totals["tangent_norm_sq"]
                )
                adapter_muon_alignment_sum.add_(group_totals["alignment"])
                adapter_muon_condition_sum.add_(group_totals["condition"])
                torch.maximum(
                    adapter_muon_condition_max,
                    group_totals["condition_max"],
                    out=adapter_muon_condition_max,
                )
                adapter_muon_balance_sum.add_(group_totals["balance"])
                adapter_muon_eta_sum.add_(group_totals["eta"])
                adapter_muon_samples += group_samples
        # r37 A5: one device read for the whole lane's master re-root decision (see
        # `_plan_adapter_master_sync`), taken after every writer of another layer's
        # parameters has run and before the first layer's update.
        _master_sync_plan = (self._plan_adapter_master_sync()
                             if self.config.adapter_optimizer == "adamw" else None)
        for runtime in self.runtimes:
            if grouped_lora_muon:
                active, warm = grouped_prepared[id(runtime)]
            else:
                active = self._adapter_active_mask(runtime, box_active)
                active_total.add_(active.sum())
                steps = self.steps[id(runtime)]
                steps.add_(active.to(steps.dtype))
                step_float = steps.clamp_min(1).to(torch.float32)
                bc1 = 1.0 - self.config.beta1**step_float
                bc2 = 1.0 - self.config.beta2**step_float
                warm = self._adapter_rewarm_scale(runtime, step_float)
                row_mask = active.to(torch.float32)
            warm_sum.add_((warm * active.to(warm.dtype)).sum())
            warm_min = torch.minimum(warm_min, torch.where(active, warm, torch.ones_like(warm)).min())
            warm_max = torch.maximum(warm_max, torch.where(active, warm, torch.zeros_like(warm)).max())
            if self.config.adapter_optimizer == "adamw":
                row_scale = (lr_adapter * warm * torch.sqrt(bc2) / bc1).to(torch.float32)
                self._sync_adapter_masters(runtime, plan=_master_sync_plan)
                for parameter in runtime.parameters:
                    if parameter.grad is None:
                        continue
                    custom_step = getattr(self, "_custom_adamw_param_step", None)
                    if custom_step is not None:
                        custom_step(
                            self,
                            runtime,
                            parameter,
                            adapter_clip,
                            row_scale,
                            row_mask,
                            lr_adapter,
                        )
                        continue
                    grad = parameter.grad.detach().float().mul_(adapter_clip)
                    m, v = self.moments[id(parameter)]
                    assert v is not None
                    view_shape = (runtime.n_experts,) + (1,) * (
                        parameter.ndim - 1
                    )
                    mask_view = row_mask.view(view_shape)
                    m_f, v_f = self._adamw_moments_load(parameter, m, v)
                    m_f.mul_(self.config.beta1).add_(
                        grad, alpha=1.0 - self.config.beta1
                    )
                    v_f.mul_(self.config.beta2).addcmul_(
                        grad, grad, value=1.0 - self.config.beta2
                    )
                    self._adamw_moments_store(parameter, m, v, m_f, v_f)
                    update = m_f / (v_f.sqrt() + self.config.eps)
                    delta = -row_scale.view(view_shape) * mask_view * update
                    master = self.adapter_masters.get(id(parameter))
                    if master is not None:
                        # fp32 master owns the value; the bf16 factor mirrors it
                        # (shadow == bf16(master), the WP-K rule).
                        if self.config.adapter_weight_decay:
                            master.mul_(
                                1.0
                                - mask_view
                                * (lr_adapter * self.config.adapter_weight_decay)
                            )
                        master.add_(delta)
                        parameter.copy_(master.to(parameter.dtype))
                    else:
                        if self.config.adapter_weight_decay:
                            parameter.mul_(
                                1.0
                                - mask_view.to(parameter.dtype)
                                * (lr_adapter * self.config.adapter_weight_decay)
                            )
                        parameter.add_(delta.to(parameter.dtype))
            elif not grouped_lora_muon:
                active_ids = active.nonzero(as_tuple=True)[0]
                for factor_a, factor_b in runtime.factor_pairs:
                    if factor_a.grad is None and factor_b.grad is None:
                        continue
                    if factor_a.grad is None or factor_b.grad is None:
                        raise RuntimeError(
                            "LoRA-Muon requires gradients for both factors"
                        )
                    if active_ids.numel() == 0:
                        continue
                    grad_a = (
                        factor_a.grad.detach()
                        .index_select(0, active_ids)
                        .float()
                        .mul_(adapter_clip)
                    )
                    grad_b = (
                        factor_b.grad.detach()
                        .index_select(0, active_ids)
                        .float()
                        .mul_(adapter_clip)
                    )
                    momentum_a, variance_a = self.moments[id(factor_a)]
                    momentum_b, variance_b = self.moments[id(factor_b)]
                    assert variance_a is None and variance_b is None
                    selected_momentum_a = momentum_a.index_select(
                        0, active_ids
                    ).float()
                    selected_momentum_b = momentum_b.index_select(
                        0, active_ids
                    ).float()
                    beta = float(self.config.adapter_muon_momentum)
                    selected_momentum_a.mul_(beta).add_(
                        grad_a, alpha=1.0 - beta
                    )
                    selected_momentum_b.mul_(beta).add_(
                        grad_b, alpha=1.0 - beta
                    )
                    if self.config.adapter_muon_nesterov:
                        direction_a = selected_momentum_a.mul(beta).add(
                            grad_a, alpha=1.0 - beta
                        )
                        direction_b = selected_momentum_b.mul(beta).add(
                            grad_b, alpha=1.0 - beta
                        )
                    else:
                        direction_a = selected_momentum_a
                        direction_b = selected_momentum_b
                    momentum_a.index_copy_(
                        0,
                        active_ids,
                        selected_momentum_a.to(momentum_a.dtype),
                    )
                    momentum_b.index_copy_(
                        0,
                        active_ids,
                        selected_momentum_b.to(momentum_b.dtype),
                    )

                    ambient_scale = (
                        float(self.config.adapter_muon_lr_scale)
                        * math.sqrt(
                            float(max(factor_b.shape[-2], factor_a.shape[-1]))
                        )
                    )
                    eta = (
                        lr_adapter
                        * ambient_scale
                        * warm.index_select(0, active_ids)
                    )
                    self._record_adapter_decay(runtime, eta, runtime.config.adapter_weight_decay)
                    factor_update = lora_muon_factor_update(
                        factor_a.index_select(0, active_ids),
                        factor_b.index_select(0, active_ids),
                        direction_a,
                        direction_b,
                        learning_rate=eta,
                        scale=runtime.config.scale,
                        weight_decay=runtime.config.adapter_weight_decay,
                        orthogonalizer=(
                            runtime.config.adapter_muon_orthogonalizer
                        ),
                        sign_steps=runtime.config.adapter_muon_sign_steps,
                        inverse_root_steps=(
                            runtime.config.adapter_muon_inverse_root_steps
                        ),
                        inverse_root_eps=(
                            runtime.config.adapter_muon_inverse_root_eps
                        ),
                        collect_diagnostics=collect_adapter_muon_telemetry,
                        validate_step_values=False,
                    )
                    factor_a.index_copy_(
                        0,
                        active_ids,
                        factor_update.next_a.to(factor_a.dtype),
                    )
                    factor_b.index_copy_(
                        0,
                        active_ids,
                        factor_update.next_b.to(factor_b.dtype),
                    )
                    samples = int(active_ids.numel())
                    if collect_adapter_muon_telemetry:
                        adapter_tangent_norm_sq.add_(
                            factor_update.tangent_norm.square().sum()
                        )
                        adapter_muon_alignment_sum.add_(
                            factor_update.tangent_alignment.sum()
                        )
                        adapter_muon_condition_sum.add_(
                            factor_update.gram_condition.sum()
                        )
                        torch.maximum(
                            adapter_muon_condition_max,
                            factor_update.gram_condition.max(),
                            out=adapter_muon_condition_max,
                        )
                        adapter_muon_balance_sum.add_(
                            factor_update.factor_log_balance.abs().sum()
                        )
                        adapter_muon_eta_sum.add_(eta.sum())
                        adapter_muon_samples += samples
            if not self._owner_grads_prereduced:
                self._reduce_owner_grads_intra_composer(runtime)
            if (
                runtime.owner_full_enabled
                and runtime.owner_local_ids
                and not getattr(runtime, "owner_full_step_disabled", False)
            ):
                shares, routed = self._owner_token_shares(runtime)
                self._owner_token_share_rows.append(
                    torch.where(routed, shares, float("nan")).to(device)
                )
            _owner_t0 = time.perf_counter()
            owner_active, owner_update_norm, copied_bytes = self._step_owner_full(
                runtime,
                scheduled_lr=scheduled_lr,
                clip=owner_clip_value,
            )
            self._owner_step_thread_ms += (
                time.perf_counter() - _owner_t0
            ) * 1000.0
            owner_active_total += owner_active
            owner_update_norm_sq.add_(
                torch.as_tensor(
                    owner_update_norm,
                    dtype=torch.float32,
                    device=device,
                ).square()
            )
            owner_gradient_bytes += copied_bytes
        self._owner_touched_lists = None
        self._owner_grads_prereduced = False
        # Owner-master lane: this step's copies are on the current stream;
        # wait for them HERE (training thread, no capture in flight) and
        # hand the landings to the worker.
        self._release_owner_lane()
        if os.environ.get("MESH_FEDERATED_RELORA_FINITE_CHECK", "0") == "1":
            failures = []
            for runtime in self.runtimes:
                for factor_name, parameter in zip(
                    runtime.factor_names, runtime.parameters, strict=True
                ):
                    finite = torch.isfinite(parameter)
                    if not bool(finite.all()):
                        failures.append(
                            f"layer={runtime.layer_ordinal}:{factor_name}:"
                            f"nonfinite={int((~finite).sum().item())}"
                        )
            if failures:
                raise FloatingPointError(
                    "non-finite federated ReLoRA adapter after optimizer step: "
                    + ", ".join(failures[:8])
                )
        if collect_adapter_muon_telemetry:
            self._adapter_muon_last_stats = {
                "tangent_update_norm": float(
                    adapter_tangent_norm_sq.sqrt().item()
                ),
                "tangent_alignment_mean": (
                    float(adapter_muon_alignment_sum.item())
                    / max(adapter_muon_samples, 1)
                ),
                "gram_condition_mean": (
                    float(adapter_muon_condition_sum.item())
                    / max(adapter_muon_samples, 1)
                ),
                "gram_condition_max": float(
                    adapter_muon_condition_max.item()
                ),
                "factor_log_balance_abs_mean": (
                    float(adapter_muon_balance_sum.item())
                    / max(adapter_muon_samples, 1)
                ),
                "eta_mean": (
                    float(adapter_muon_eta_sum.item())
                    / max(adapter_muon_samples, 1)
                ),
            }
        muon_stats = self._adapter_muon_last_stats
        if box_active:
            if self._box_sync_coalesce_agreed:
                self._box_resync_rows_coalesced()
            else:
                for runtime in self.runtimes:
                    self._box_resync_rows(runtime)
        rank_digest_metrics: dict[str, float] = {}
        if box_active:
            # every box rank reaches this point in lockstep (box_active is a
            # box-wide decision, like the resync collectives just above); the
            # cadence counts synced LAPS (an owner-cadence skip returns earlier
            # on every rank alike)
            every = self._adapter_rank_digest_cadence(device)
            self._adapter_rank_digest_laps += 1
            if every > 0 and self._adapter_rank_digest_laps % every == 0:
                rank_digest_metrics = self._adapter_rank_digest_check(device)
        _tail_scalars = [
            adapter_grad_norm.to(torch.float64),
            _live_rows_t.to(device=adapter_full_norm.device, dtype=torch.float64),
            _live_norm_t.to(device=adapter_full_norm.device, dtype=torch.float64),
            adapter_full_norm.to(torch.float64),
            adapter_clip.to(torch.float64),
            active_total.to(torch.float64),
            owner_grad_norm.to(torch.float64),
            owner_clip.to(torch.float64),
            owner_update_norm_sq.sqrt().to(torch.float64),
            warm_sum.to(torch.float64),
            warm_min.to(torch.float64),
            warm_max.to(torch.float64),
            *[rt.total_assignment_counts.sum().to(torch.float64) for rt in self.runtimes],
        ]
        _tail_values = _stacked_host_values(_tail_scalars)
        (
            _grad_norm_v,
            _live_rows_v,
            _live_norm_v,
            _full_norm_v,
            _adapter_clip_v,
            _active_total_v,
            _owner_grad_norm_v,
            _owner_clip_v,
            _owner_update_norm_v,
            _warm_sum_v,
            _warm_min_v,
            _warm_max_v,
        ) = _tail_values[:12]
        _active_total_i = int(_active_total_v)
        _total_assignment_counts_sum = int(sum(int(v) for v in _tail_values[12:]))
        self.last_metrics = {
            **rank_digest_metrics,
            "relora_adapter_grad_norm": float(_grad_norm_v),
            # n18 RCA: the tripwire's inputs. `grad_norm` is the (possibly
            # agree-restricted) CLIP norm; the full norm is its own field.
            "relora_adapter_live_rows": int(_live_rows_v),
            "relora_adapter_live_grad_norm": float(_live_norm_v),
            "relora_adapter_full_grad_norm": float(_full_norm_v),
            "relora_adapter_parameter_tensors": adapter_parameter_tensors,
            "relora_adapter_frozen_rows": int(frozen_rows),
            "relora_adapter_gradient_tensors": len(adapter_gradients),
            "relora_adapter_missing_gradient_tensors": (
                adapter_parameter_tensors - len(adapter_gradients)
            ),
            "relora_adapter_clip_coefficient": float(_adapter_clip_v),
            "relora_adapter_active_experts": _active_total_i,
            "relora_adapter_optimizer_adamw": int(
                self.config.adapter_optimizer == "adamw"
            ),
            "relora_adapter_optimizer_lora_muon": int(
                self.config.adapter_optimizer == "lora_muon"
            ),
            "relora_adapter_optimizer_state_bytes": self._adapter_state_bytes(),
            "relora_total_assignment_counts_sum": _total_assignment_counts_sum,
            "relora_adapter_muon_telemetry_collected": int(
                collect_adapter_muon_telemetry
            ),
            "relora_adapter_muon_group_layers": (
                self._adapter_muon_group_layers
            ),
            "relora_adapter_muon_tangent_update_norm": muon_stats[
                "tangent_update_norm"
            ],
            "relora_adapter_muon_tangent_alignment_mean": muon_stats[
                "tangent_alignment_mean"
            ],
            "relora_adapter_muon_gram_condition_mean": muon_stats[
                "gram_condition_mean"
            ],
            "relora_adapter_muon_gram_condition_max": muon_stats[
                "gram_condition_max"
            ],
            "relora_adapter_muon_factor_log_balance_abs_mean": muon_stats[
                "factor_log_balance_abs_mean"
            ],
            "relora_adapter_muon_eta_mean": muon_stats["eta_mean"],
            "relora_owner_full_grad_norm": float(_owner_grad_norm_v),
            "relora_owner_full_clip_coefficient": float(_owner_clip_v),
            "relora_owner_full_active_experts": owner_active_total,
            "relora_owner_full_update_norm": float(_owner_update_norm_v),
            "relora_owner_full_gradient_d2h_bytes": owner_gradient_bytes,
            "relora_owner_full_d2h_bytes": owner_gradient_bytes,
            **self._owner_token_metrics(),
            "relora_owner_optimizer_scaled_muon": int(
                self.config.owner_optimizer == "scaled_muon"
            ),
            "relora_owner_optimizer_normuon": int(
                self.config.owner_optimizer == "normuon"
            ),
            "relora_owner_muon_state_bytes": self._owner_muon_state_bytes(),
            # Split out so a host-resident owner Muon state stops being counted
            # against the HBM budget it no longer occupies.
            "relora_owner_muon_state_device_bytes": self._owner_muon_state_bytes(
                device_resident_only=True
            ),
            # Owner-master lane telemetry (MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD).
            # relora_owner_step_ms is the TRAINING THREAD's time inside the
            # owner step this step (sync path: the whole step; lane: launches
            # + waits); relora_owner_lane_wait_ms the part of it (plus any
            # drain this step) spent blocked on the worker; the lane_*
            # figures are the worker's own cost.
            "relora_owner_step_ms": self._owner_step_thread_ms,
            "relora_owner_lane_enabled": int(self._owner_lane is not None),
            "relora_owner_lane_wait_ms": self._owner_lane_wait_ms_step,
            "relora_owner_lane_pending": (
                int(self._owner_lane.pending) if self._owner_lane is not None else 0
            ),
            "relora_owner_lane_last_land_ms": (
                float(self._owner_lane.last_land_ms)
                if self._owner_lane is not None
                else 0.0
            ),
            "relora_owner_lane_last_release_wait_ms": (
                float(self._owner_lane.last_release_wait_ms)
                if self._owner_lane is not None
                else 0.0
            ),
            # Training-thread time in the end-of-step CUDA event sync that
            # gates the release: the owner step's GPU work (NS + copies)
            # still lands on the critical path here.
            "relora_owner_lane_release_sync_ms": self._owner_lane_release_sync_ms,
            "relora_owner_lane_land_ms_total": (
                float(self._owner_lane.metrics["owner_lane_land_ms"])
                if self._owner_lane is not None
                else 0.0
            ),
            "relora_owner_lane_landed": (
                float(self._owner_lane.metrics["owner_lane_landed"])
                if self._owner_lane is not None
                else 0.0
            ),
            "relora_owner_lane_errors": (
                float(self._owner_lane.metrics["owner_lane_errors"])
                if self._owner_lane is not None
                else 0.0
            ),
            "relora_lr_lane": float(lr),
            "relora_lr_adapter_ratio": self.effective_adapter_lr_ratio(),
            "relora_lr_adapter_applied": float(lr_adapter),
            "relora_lr_adapter_effective_mean": float(lr_adapter) * float(_warm_sum_v) / max(1, _active_total_i),
            "relora_lr_adapter_effective_min": float(lr_adapter) * float(_warm_min_v) if _active_total_i else 0.0,
            "relora_lr_adapter_effective_max": float(lr_adapter) * float(_warm_max_v),
            "relora_adapter_box_sync": int(self._box_sync_stats["active"]),
            "relora_adapter_reduce_bytes": int(self._box_sync_stats["bytes"]),
            "relora_adapter_reduce_ms": float(self._box_sync_stats["ms"]),
            "relora_adapter_epoch_disagree_rows": int(self._box_sync_stats["disagree_rows"]),
            "relora_adapter_resync_rows": int(self._box_sync_stats["resync_rows"]),
            "relora_adapter_head_identity_mismatch_rows": int(self._box_sync_stats["identity_mismatch_rows"]),
            "relora_adapter_base_version_skew_rows": int(self._box_sync_stats["base_skew_rows"]),
            "relora_adapter_base_version_skew_max": int(self._box_sync_stats["base_skew_max"]),
            "relora_adapter_base_skew_steps_max": int(self._box_sync_stats["base_skew_steps_max"]),
            "relora_adapter_head_epoch_skew_rows": int(self._box_sync_stats["head_epoch_skew_rows"]),
            "relora_adapter_evidence_leader_rows": int(self._box_evidence_stats["leader_rows"]),
            "relora_adapter_evidence_skipped_rows": int(self._box_evidence_stats["skipped_rows"]),
            "relora_adapter_evidence_bytes_saved": int(self._box_evidence_stats["bytes_saved"]),
            "relora_adapter_master_fp32": int(bool(self.adapter_masters)),
            "relora_adapter_master_bytes": self._adapter_master_bytes(),
            "relora_adapter_optimizer_ms": (time.perf_counter() - started) * 1000.0,
        }
        if self._adapter_decay_exposure is not None:
            exposures = [self._adapter_decay_exposure[id(runtime)] for runtime in self.runtimes]
            values = _stacked_host_values([total / max(1, samples) for total, samples in exposures])
            self.last_metrics.update({f"relora_adapter_decay_applied_{index}": float(value)
                                      for index, value in enumerate(values)})
        self._ga_drain_events()
        self.last_metrics.update(self._adapter_optimality_metrics(correction_mode))
        # The reseed step stats accumulate across this step's micro-batch
        # hooks and the step boundary; reset for the next step.
        self._ga_step_stats = {"aligned": 0, "fallback": 0, "pending": 0, "waiting_agreement": 0}
        self._ga_hook_index = 0
        # A6: the lap consumed the window; the trainer's next zero_grad clears
        # the grads and the next step opens a new window (with the live K).
        self.last_metrics.update(self._owner_cadence_metrics(skipped=False))
        self._owner_step_window = 0
        self._window_member_extra = {}
        return dict(self.last_metrics)

    def _adapter_optimality_metrics(self, correction_mode: str) -> dict[str, float | int]:
        """T8 telemetry (NEXT.md 5A): reseed events + LoRA-Pro norm ratio."""
        ga = self._ga_step_stats
        first_fold = self._ga_first_fold_stats
        counters = {"aligned": 0, "fallback_no_tokens": 0, "fallback_no_sample": 0,
                    "fallback_not_agreed": 0, "fallback_nonfinite": 0}
        bank_bytes = 0
        align_ms = 0.0
        hook_calls = 0
        for runtime in self.runtimes:
            for key, value in getattr(runtime, "ga_counters", {}).items():
                counters[key] = counters.get(key, 0) + int(value)
            bank_bytes += int(getattr(runtime, "ga_bank_bytes", 0))
            align_ms += float(getattr(runtime, "ga_align_ms", 0.0))
            if hasattr(runtime, "ga_align_ms"):
                runtime.ga_align_ms = 0.0
            # per enabled runtime (every runtime sees the same hook calls):
            # == the step's micro-batch count when the trainer hook is wired
            hook_calls = max(hook_calls, int(getattr(runtime, "ga_hook_calls", 0)))
            if hasattr(runtime, "ga_hook_calls"):
                runtime.ga_hook_calls = 0
        self._lorapro_read_device_stats()
        pro = self._lorapro_stats
        return {
            "relora_adapter_reseed_ga": int(self.live_adapter_reseed_mode() == "ga"),
            "relora_ga_aligned_rows": int(ga["aligned"]),
            "relora_ga_fallback_rows": int(ga["fallback"]),
            "relora_ga_pending_rows": int(ga["pending"]),
            "relora_ga_waiting_agreement_rows": int(ga["waiting_agreement"]),
            "relora_ga_aligned_total": int(counters["aligned"]),
            "relora_ga_fallback_no_tokens_total": int(counters["fallback_no_tokens"]),
            "relora_ga_fallback_no_sample_total": int(counters["fallback_no_sample"]),
            "relora_ga_fallback_not_agreed_total": int(counters["fallback_not_agreed"]),
            "relora_ga_fallback_nonfinite_total": int(counters["fallback_nonfinite"]),
            "relora_ga_first_fold_count": int(first_fold["count"]),
            "relora_ga_first_fold_cos_mean": (
                float(first_fold["cos_sum"]) / max(1, int(first_fold["count"]))
            ),
            "relora_ga_first_fold_cos_min": float(first_fold["cos_min"]) if first_fold["count"] else 0.0,
            "relora_ga_bank_bytes": bank_bytes,
            "relora_ga_align_ms": align_ms,
            "relora_ga_lazy_enabled_total": int(counters.get("lazy_enabled", 0)),
            "relora_ga_hook_calls": hook_calls,
            "relora_ga_first_fold_anchor_moved_total": int(counters.get("first_fold_anchor_moved", 0)),
            "relora_adapter_grad_correction_lorapro": int(correction_mode == "lorapro"),
            "relora_lorapro_rows": int(pro["rows"]),
            "relora_lorapro_norm_ratio_mean": (
                float(pro["ratio_sum"]) / max(1, int(pro["rows"])) if pro["rows"] else 1.0
            ),
            "relora_lorapro_norm_ratio_max": float(pro.get("ratio_max", 0.0)),
            "relora_lorapro_capped_rows_total": int(pro.get("capped_rows_total", 0)),
            "relora_lorapro_nonfinite_rows_total": int(pro["nonfinite_rows_total"]),
            "relora_lorapro_ms": float(pro["ms"]),
        }

    # ------------------------------------------------------------------
    # T8 (NEXT.md 5A): live control readers
    # ------------------------------------------------------------------
    def _live_control_mode(self, entry_name: str, sealed: str, allowed: tuple[str, ...]) -> str:
        controls = self.runtime_controls
        if controls is None:
            return sealed
        try:
            entry = controls.active().get(entry_name)
        except Exception:  # noqa: BLE001 - a controls fault never breaks a step
            return sealed
        mode = getattr(entry, "mode", None)
        if mode in allowed:
            return str(mode)
        return sealed

    def live_adapter_reseed_mode(self) -> str:
        return self._live_control_mode(
            "adapter_reseed", self.config.adapter_reseed, ADAPTER_RESEED_MODES
        )

    def live_adapter_grad_correction_mode(self) -> str:
        return self._live_control_mode(
            "adapter_grad_correction",
            self.config.adapter_grad_correction,
            ADAPTER_GRAD_CORRECTION_MODES,
        )

    def _refresh_live_reseed_mode(self) -> None:
        mode = self.live_adapter_reseed_mode()
        for runtime in self.runtimes:
            runtime.ga_live_mode = mode

    @torch.no_grad()
    def _ga_sync_enable(self) -> None:
        """GA enablement is a BOX-WIDE, ALL-LAYER property decided at one
        agreed point (review r2 I1): at the step top every rank issues one
        always-executed MAX all-reduce of "this rank wants GA on" (live mode
        ga and some runtime not enabled); when any rank wants it, EVERY rank
        enables EVERY runtime (lazy bank allocation + graph recapture flag)
        before any ga collective of this step, so microbatch_boundary and
        _ga_step issue their collectives for the same runtime set on every
        rank by construction. Without box sync the decision is local."""
        want = self.live_adapter_reseed_mode() == "ga" and any(
            not getattr(runtime, "ga_enabled", False) for runtime in self.runtimes
        )
        if self._adapter_box_sync_active() and self._adapter_box_world() > 1:
            flag = torch.tensor(
                [1 if want else 0], dtype=torch.int32, device=self.runtimes[0].state.device
            )
            self._adapter_all_reduce(flag, "max", "ga_enable")  # UNCONDITIONAL, every step
            want = int(flag.item()) > 0
        if not want:
            return
        for runtime in self.runtimes:
            if not getattr(runtime, "ga_enabled", False):
                runtime._ga_enable_live()

    def consume_graph_recapture(self) -> bool:
        """True once after any runtime (re)allocated its sample bank (live
        enable, genesis shrink): the trainer evicts its captured micro-batch
        graphs at the next step boundary so the new slot tensors are captured."""
        flagged = False
        for runtime in self.runtimes:
            if getattr(runtime, "ga_graph_recapture", False):
                runtime.ga_graph_recapture = False
                flagged = True
        return flagged

    @torch.no_grad()
    def reset_rows(
        self, runtime: FederatedReLoRALayerRuntime, expert_ids: list[int]
    ) -> None:
        if not expert_ids:
            return
        # T8: the reseed mode is read at the reset boundary.
        self._refresh_live_reseed_mode()
        ids = torch.tensor(expert_ids, dtype=torch.long, device=runtime.state.device)
        self.steps[id(runtime)].index_fill_(0, ids, 0)
        self.rewarm_lengths[id(runtime)].index_fill_(0, ids, self.effective_rewarm_steps())
        self._reset_token_rewarm(runtime, expert_ids)
        # A6: a ReLoRA restart re-seeds these heads; drop the open window's
        # gradient rows for them (taken against the heads being replaced).
        self._owner_window_discard_rows(runtime, expert_ids)
        for parameter in runtime.parameters:
            m, v = self.moments[id(parameter)]
            m.index_fill_(0, ids, 0.0)
            scales = self.adapter_momentum_scales.get(id(parameter))
            if scales is not None:
                scales.index_fill_(0, ids, 0.0)
            if v is not None:
                v.index_fill_(0, ids, 0.0)
        runtime.reset_rows(expert_ids, increment_epoch=True)

    def state_dict(self) -> dict[str, object]:
        # In-flight owner master updates must land before the owner Muon
        # state below is copied (lane worker writes it).
        self.drain_owner_lane()
        return {
            "adapter_optimizer": self.config.adapter_optimizer,
            "live_adapter_lr_ratio": getattr(self, "_live_adapter_lr_ratio", None),
            # A6: the sealed cadence is a config field (checked at load like
            # the optimizer kind); the live override rides like adapter_lr's.
            # The window counter and the fp32 accumulators are TRANSIENT.
            "owner_step_every": int(self.config.owner_step_every),
            "live_owner_step_every": self._owner_step_every_live,
            # the accumulation policy is recorded for the record; a resume
            # under the other policy is accepted (transient buffers only)
            "owner_accum_dtype": str(self.config.owner_accum_dtype),
            # pending ACCEPTED box-member credit (Review r3 #1): the local
            # lifetime totals it belongs with are checkpointed by the runtime,
            # so it must survive a resume too (window grads/counters do not)
            "window_pending_credit": [
                (
                    self._window_pending_credit[id(runtime)].cpu().clone()
                    if id(runtime) in self._window_pending_credit
                    else None
                )
                for runtime in self.runtimes
            ],
            "adapter_muon_momentum_dtype": (
                self.config.adapter_muon_momentum_dtype
            ),
            "adapter_muon_state_block_size": (
                self.config.adapter_muon_state_block_size
            ),
            "owner_optimizer": self.config.owner_optimizer,
            "adapter_adamw_moment_dtype": self.config.adapter_adamw_moment_dtype,
            "adapter_masters": [
                [
                    (
                        self.adapter_masters[id(parameter)].cpu()
                        if id(parameter) in self.adapter_masters
                        else None
                    )
                    for parameter in runtime.parameters
                ]
                for runtime in self.runtimes
            ],
            "adapter_master_generations": [
                self._adapter_master_generations[id(runtime)].clone()
                for runtime in self.runtimes
            ],
            "steps": [self.steps[id(runtime)].cpu() for runtime in self.runtimes],
            "rewarm_lengths": [self.rewarm_lengths[id(runtime)].cpu() for runtime in self.runtimes],
            "rewarm_token_starts": [self.rewarm_token_starts[id(runtime)].cpu() for runtime in self.runtimes],
            "rewarm_token_lengths": [self.rewarm_token_lengths[id(runtime)].cpu() for runtime in self.runtimes],
            "moments": [
                [
                    tuple(
                        value.cpu() if value is not None else None
                        for value in self.moments[id(parameter)]
                    )
                    for parameter in runtime.parameters
                ]
                for runtime in self.runtimes
            ],
            "adapter_momentum_scales": [
                [
                    (
                        self.adapter_momentum_scales[id(parameter)].cpu()
                        if id(parameter) in self.adapter_momentum_scales
                        else None
                    )
                    for parameter in runtime.parameters
                ]
                for runtime in self.runtimes
            ],
            "owner_full_opt_state": [
                {
                    int(local_id): {
                        key: (
                            value.detach().clone()
                            if torch.is_tensor(value)
                            else int(value)
                        )
                        for key, value in state.items()
                    }
                    for local_id, state in getattr(
                        runtime.state, "opt_state", {}
                    ).items()
                }
                for runtime in self.runtimes
            ],
            "owner_muon_state": [
                {
                    projection: {
                        key: value.detach().cpu().clone()
                        for key, value in self.owner_muon_state[
                            (id(runtime), projection)
                        ].items()
                    }
                    for projection in runtime.projection_names
                    if (id(runtime), projection) in self.owner_muon_state
                }
                for runtime in self.runtimes
            ],
        }

    @torch.no_grad()
    def load_state_dict(self, payload: dict[str, object]) -> None:
        self.drain_owner_lane()
        self.set_adapter_lr_ratio(payload.get("live_adapter_lr_ratio"))
        # A6: a resume opens a fresh window (nothing transient is restored);
        # the sealed cadence must match, as the optimizer kind must. An older
        # checkpoint without the key is accepted (it ran at K=1 by definition
        # and the window state it lacks is transient anyway).
        self.discard_owner_step_window()
        checkpoint_owner_step_every = payload.get("owner_step_every")
        if (
            checkpoint_owner_step_every is not None
            and int(checkpoint_owner_step_every) != int(self.config.owner_step_every)
        ):
            raise RuntimeError(
                "federated ReLoRA owner step cadence mismatch: "
                f"checkpoint={int(checkpoint_owner_step_every)} "
                f"runtime={int(self.config.owner_step_every)}"
            )
        self.set_owner_step_every(payload.get("live_owner_step_every"))
        # the pre-load pending credit belongs to the state being replaced
        self._window_pending_credit = {}
        self._window_member_extra = {}
        saved_credit = payload.get("window_pending_credit")
        if saved_credit is not None:
            for runtime, credit in zip(self.runtimes, saved_credit, strict=True):
                if credit is not None and bool(credit.any()):
                    self._window_pending_credit[id(runtime)] = credit.to(
                        device=runtime.step_assignment_counts.device,
                        dtype=runtime.step_assignment_counts.dtype,
                    ).clone()
        checkpoint_adapter_optimizer = payload.get(
            "adapter_optimizer", "adamw"
        )
        if checkpoint_adapter_optimizer != self.config.adapter_optimizer:
            raise RuntimeError(
                "federated ReLoRA adapter optimizer mismatch: "
                f"checkpoint={checkpoint_adapter_optimizer} "
                f"runtime={self.config.adapter_optimizer}"
            )
        checkpoint_momentum_dtype = payload.get("adapter_muon_momentum_dtype")
        if checkpoint_momentum_dtype is None:
            first_momentum = payload["moments"][0][0][0]
            checkpoint_momentum_dtype = (
                "int8"
                if first_momentum.dtype == torch.int8
                else "bf16"
                if first_momentum.dtype == torch.bfloat16
                else "fp32"
            )
        if (
            self.config.adapter_optimizer == "lora_muon"
            and checkpoint_momentum_dtype
            != self.config.adapter_muon_momentum_dtype
        ):
            raise RuntimeError(
                "federated ReLoRA adapter Muon momentum dtype mismatch: "
                f"checkpoint={checkpoint_momentum_dtype} "
                f"runtime={self.config.adapter_muon_momentum_dtype}"
            )
        checkpoint_block_size = int(
            payload.get("adapter_muon_state_block_size", 2048)
        )
        adapter_int8_moments = (
            self.config.adapter_optimizer == "lora_muon"
            and self.config.adapter_muon_momentum_dtype == "int8"
        ) or (
            self.config.adapter_optimizer == "adamw"
            and self.config.adapter_adamw_moment_dtype == "int8_bf16"
        )
        if (
            adapter_int8_moments
            and checkpoint_block_size
            != self.config.adapter_muon_state_block_size
        ):
            raise RuntimeError(
                "federated ReLoRA adapter int8 moment block-size mismatch: "
                f"checkpoint={checkpoint_block_size} "
                f"runtime={self.config.adapter_muon_state_block_size}"
            )
        checkpoint_moment_layout = payload.get("adapter_adamw_moment_dtype", "fp32")
        if (
            self.config.adapter_optimizer == "adamw"
            and checkpoint_moment_layout != self.config.adapter_adamw_moment_dtype
        ):
            raise RuntimeError(
                "federated ReLoRA adapter AdamW moment layout mismatch: "
                f"checkpoint={checkpoint_moment_layout} "
                f"runtime={self.config.adapter_adamw_moment_dtype}"
            )
        checkpoint_owner_optimizer = payload.get("owner_optimizer", "adamw")
        if checkpoint_owner_optimizer != self.config.owner_optimizer:
            raise RuntimeError(
                "federated ReLoRA owner optimizer mismatch: "
                f"checkpoint={checkpoint_owner_optimizer} "
                f"runtime={self.config.owner_optimizer}"
            )
        for runtime, lengths in zip(self.runtimes, payload.get("rewarm_lengths", [None] * len(self.runtimes)), strict=True):
            target = self.rewarm_lengths[id(runtime)]
            if lengths is None:
                target.fill_(self.effective_rewarm_steps())
            else:
                target.copy_(lengths.to(target.device))
        for runtime, steps, runtime_moments in zip(
            self.runtimes, payload["steps"], payload["moments"], strict=True
        ):
            self.steps[id(runtime)].copy_(steps.to(runtime.state.device))
            index = self.runtimes.index(runtime)
            for name in ("rewarm_token_starts", "rewarm_token_lengths"):
                if name in payload:
                    target = getattr(self, name)[id(runtime)]
                    target.copy_(payload[name][index].to(target.device))
            for parameter, (m_source, v_source) in zip(
                runtime.parameters, runtime_moments, strict=True
            ):
                m, v = self.moments[id(parameter)]
                m.copy_(m_source.to(m.device))
                if v is None:
                    if v_source is not None:
                        raise RuntimeError(
                            "LoRA-Muon checkpoint unexpectedly contains "
                            "adapter second moments"
                        )
                else:
                    if v_source is None:
                        raise RuntimeError(
                            "AdamW checkpoint is missing adapter second moments"
                        )
                    v.copy_(v_source.to(v.device))
        # fp32 masters: restore when the checkpoint carries them, else re-root
        # them on the (already restored) factors -- the masters must never lag
        # the factors they shadow.
        masters_payload = payload.get("adapter_masters")
        generations_payload = payload.get("adapter_master_generations")
        for index, runtime in enumerate(self.runtimes):
            for p_index, parameter in enumerate(runtime.parameters):
                master = self.adapter_masters.get(id(parameter))
                if master is None:
                    continue
                source = None
                if masters_payload is not None:
                    source = masters_payload[index][p_index]
                if source is None:
                    master.copy_(parameter.detach().to(torch.float32))
                else:
                    master.copy_(source.to(master.device))
            tracked = self._adapter_master_generations[id(runtime)]
            if generations_payload is not None:
                tracked.copy_(generations_payload[index].to(tracked.device))
            else:
                tracked.copy_(runtime.head_generation_view())
        # every rank restored its own adapters: re-establish box identity at
        # the next synced step (resync of every agreeing row)
        self._box_prev_agree = {}
        self._box_gen_tracked = {}
        self._box_base_skew_streak = {}
        # the coalesced path's per-runtime entries are VIEWS into this buffer:
        # dropping the dict without it would keep counting the old streaks and
        # never rebuild the views (Review A4 round 1, P2 #4)
        self._box_base_skew_streak_flat = None
        scale_payload = payload.get(
            "adapter_momentum_scales",
            [
                [None for _parameter in runtime.parameters]
                for runtime in self.runtimes
            ],
        )
        for runtime, runtime_scales in zip(
            self.runtimes,
            scale_payload,
            strict=True,
        ):
            for parameter, source in zip(
                runtime.parameters,
                runtime_scales,
                strict=True,
            ):
                target = self.adapter_momentum_scales.get(id(parameter))
                if target is None:
                    if source is not None:
                        raise RuntimeError(
                            "adapter checkpoint unexpectedly contains int8 scales"
                        )
                else:
                    if source is None:
                        raise RuntimeError(
                            "int8 adapter checkpoint is missing momentum scales"
                        )
                    target.copy_(source.to(target.device))
        owner_states = payload.get(
            "owner_full_opt_state", [{} for _runtime in self.runtimes]
        )
        _dropped_owner_rows = 0
        for runtime, runtime_states in zip(
            self.runtimes, owner_states, strict=True
        ):
            if getattr(runtime, "owner_full_step_disabled", False):
                # Resume of an owner-step checkpoint into a pure-ReLoRA owner:
                # the owner optimizer state has no consumer; do not hold it.
                _dropped_owner_rows += len(runtime_states)
                runtime.state.opt_state = {}
                continue
            runtime.state.opt_state = {
                int(local_id): {
                    key: (
                        value.float()
                        # blocking on purpose: a non_blocking D2H chained
                        # into .clone() snapshots the race (undefined bytes)
                        .to(runtime.state.masters_up[int(local_id)].device)
                        .clone()
                        if torch.is_tensor(value)
                        else int(value)
                    )
                    for key, value in state.items()
                }
                for local_id, state in runtime_states.items()
            }
        saved_muon_states = payload.get(
            "owner_muon_state", [{} for _runtime in self.runtimes]
        )
        self.owner_muon_state.clear()
        for runtime, runtime_states in zip(
            self.runtimes, saved_muon_states, strict=True
        ):
            if not runtime_states:
                continue
            if getattr(runtime, "owner_full_step_disabled", False):
                _dropped_owner_rows += len(runtime_states)
                continue
            gradient_banks = dict(
                zip(
                    runtime.projection_names,
                    runtime.owner_gradient_tensors,
                    strict=True,
                )
            )
            unknown = set(runtime_states) - set(gradient_banks)
            if unknown:
                raise RuntimeError(
                    "federated ReLoRA owner Muon checkpoint has unknown "
                    f"projections: {sorted(unknown)}"
                )
            for projection, saved in runtime_states.items():
                target = self._owner_muon_state_for(
                    runtime, projection, gradient_banks[projection]
                )
                if set(saved) != set(target):
                    raise RuntimeError(
                        "federated ReLoRA owner Muon checkpoint state mismatch"
                    )
                for key, value in saved.items():
                    if value.shape != target[key].shape:
                        raise RuntimeError(
                            "federated ReLoRA owner Muon checkpoint shape mismatch"
                        )
                    target[key].copy_(
                        value.to(device=target[key].device, dtype=target[key].dtype)
                    )
        if _dropped_owner_rows:
            print(
                "relora_owner_full_step_disabled_dropped_owner_state="
                f"{_dropped_owner_rows}",
                flush=True,
            )


@dataclass(frozen=True)
class _FoldItem:
    runtime_index: int
    expert_id: int


@dataclass(frozen=True)
class _PreparedRuntimeCodeRows:
    runtime_index: int
    positions: torch.Tensor
    local_ids: torch.Tensor
    selected_alphas: torch.Tensor
    selected_carry: torch.Tensor
    rows: object | None
    legacy_codes: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None


@dataclass(frozen=True)
class PreparedFederatedCodeInstall:
    owner_items: tuple[_FoldItem, ...]
    runtime_rows: tuple[_PreparedRuntimeCodeRows, ...]
    versions: torch.Tensor
    advance_versions: bool

    def is_ready(self) -> bool:
        return all(
            member.rows is None or bool(member.rows.is_ready())
            for member in self.runtime_rows
        )


_CHUNKED_CODE_CHECKSUM_ANNOUNCED = [False]


def _chunked_code_checksum_enabled() -> bool:
    """OFF by default.

    Announces once from inside the code path, because a flag being present in
    the environment is evidence that it was exported, not that it was applied.
    """
    on = (
        os.environ.get("MESH_FEDERATED_RELORA_CHUNKED_CODE_CHECKSUM", "0").strip()
        == "1"
    )
    if on and not _CHUNKED_CODE_CHECKSUM_ANNOUNCED[0]:
        _CHUNKED_CODE_CHECKSUM_ANNOUNCED[0] = True
        print(
            f"CHUNKED_CODE_CHECKSUM ACTIVE rank={os.environ.get('RANK', '?')} "
            f"chunk_elems={_code_checksum_chunk_elems()}",
            flush=True,
        )
    return on


# Matches mesh/runtime/ternary_patch_codec.py:_TENSOR_REDUCTION_CHUNK_NUMEL,
# which already chunks the same class of reduction; keep the two in step.
_CODE_CHECKSUM_CHUNK_NUMEL = 32 * 1024 * 1024


def _code_checksum_chunk_elems() -> int:
    try:
        chunk = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_CODE_CHECKSUM_CHUNK_ELEMS",
                str(_CODE_CHECKSUM_CHUNK_NUMEL),
            )
        )
    except ValueError:
        chunk = _CODE_CHECKSUM_CHUNK_NUMEL
    return max(1, chunk)


def _exact_int64_sum(t: torch.Tensor, *, absolute: bool = False) -> int:
    """Exact integer sum without materialising an int64 copy of the whole tensor.

    ``t.sum(dtype=torch.int64)`` allocates an int64 intermediate over every
    element. For the int8 expert-code bank that is an 8x blow-up to produce a
    single scalar -- MEASURED at 48.00 GiB from a 6.00 GiB tensor at C=8 with 16
    MoE layers, and 96.00 GiB at the full 32, against a 94.97 GiB card.

    Integer addition is exact and associative, so accumulating slice sums into a
    Python int -- arbitrary precision, so it cannot overflow -- yields the
    identical value. This is bitwise equality by construction, not a tolerance.

    ``absolute`` replicates ``t.abs().sum(...)``, including int8 wrap semantics
    (``abs(-128) == -128`` in int8), so the result matches the unchunked form
    even on out-of-range input while avoiding the full-size ``.abs()`` copy.
    """
    flat = t.reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0
    chunk = _code_checksum_chunk_elems()
    total = 0
    for start in range(0, n, chunk):
        part = flat[start : start + chunk]
        if absolute:
            part = part.abs()
        total += int(part.sum(dtype=torch.int64).item())
    return total


def _code_checksum_sum(t: torch.Tensor, *, absolute: bool = False) -> torch.Tensor:
    """0-dim int64 tensor form of :func:`_exact_int64_sum`, for ``torch.stack``."""
    if _chunked_code_checksum_enabled():
        return torch.tensor(
            _exact_int64_sum(t, absolute=absolute),
            dtype=torch.int64,
            device=t.device,
        )
    x = t.abs() if absolute else t
    return x.sum(dtype=torch.int64)


def _pack_ternary_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack int8 ternary codes {-1, 0, 1} into 2-bit pairs, 4 per byte.

    Row-wise along the last dimension so each expert row unpacks
    independently. Widths that are not a multiple of four are zero-padded
    (code 0); :func:`_unpack_ternary_codes` truncates back to the caller's
    width. Values outside {-1, 0, 1} are rejected -- a corrupted bank must
    fail at save, not round-trip as garbage.
    """
    if codes.dtype != torch.int8:
        raise ValueError(f"ternary pack expects int8 codes, got {codes.dtype}")
    if codes.numel() and not bool(((codes >= -1) & (codes <= 1)).all()):
        raise ValueError("ternary pack expects codes in {-1, 0, 1}")
    remainder = codes.shape[-1] % 4
    if remainder:
        codes = torch.cat(
            (
                codes,
                torch.zeros(
                    *codes.shape[:-1],
                    4 - remainder,
                    dtype=torch.int8,
                    device=codes.device,
                ),
            ),
            dim=-1,
        )
    shifted = (codes + 1).to(torch.uint8).reshape(*codes.shape[:-1], -1, 4)
    return (
        shifted[..., 0]
        | (shifted[..., 1] << 2)
        | (shifted[..., 2] << 4)
        | (shifted[..., 3] << 6)
    )


def _unpack_ternary_codes(packed: torch.Tensor, width: int) -> torch.Tensor:
    """Inverse of :func:`_pack_ternary_codes`; ``width`` is the unpacked size."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"ternary unpack expects uint8, got {packed.dtype}")
    padded_width = packed.shape[-1] * 4
    if not padded_width - 3 <= width <= padded_width:
        raise ValueError(
            f"ternary unpack width {width} does not fit packed width "
            f"{packed.shape[-1]} bytes"
        )
    parts = torch.stack(
        (
            packed & 0x3,
            (packed >> 2) & 0x3,
            (packed >> 4) & 0x3,
            (packed >> 6) & 0x3,
        ),
        dim=-1,
    ).reshape(*packed.shape[:-1], padded_width)
    if parts.numel() and bool((parts == 3).any()):
        # 0b11 encodes nothing; decoding it as +2 would silently poison the
        # bank. Only corruption can produce it.
        raise ValueError("ternary unpack found reserved bit pattern 0b11")
    return parts[..., :width].to(torch.int8) - 1


def _resident_code_row(state, local_id: int, projection: str) -> torch.Tensor:
    """One expert's exact resident code row in ANY source mode: through the
    state's ``ternary_projection_rows`` (int8 banks, 2-bit device/host source,
    FP4 packed source -- moe_offload); minimal diagnostic states without the
    reader (the prepare_ternary_rows shim pattern) keep full int8 banks."""
    reader = getattr(state, "ternary_projection_rows", None)
    if reader is None:
        bank = {"up": state.t_up, "down": state.t_dn, "gate": state.t_gate}[projection]
        return bank[int(local_id)]
    device = getattr(state, "device", None) or state.a_up.device
    ids = torch.tensor([int(local_id)], dtype=torch.long, device=device)
    return reader(ids, projection)[0]


@torch.no_grad()
def reconstruct_owner_masters(
    runtime: FederatedReLoRALayerRuntime, expert_id: int
) -> dict[str, torch.Tensor]:
    """B5 staging: rebuild an expert's fp32 masters from the RESIDENT
    consumer rows — codes x alpha + canonical carry, NO requantize. This
    is byte-for-byte the content every consumer executes (the
    _exact_reference semantics), so a promotion that adopts it changes
    nothing the fleet runs; only the dead owner's private fp32 tail is
    lost, which is the accepted degradation."""
    state = runtime.state
    local_id = state.lid_of[int(expert_id)]
    # Read the resident code rows through the state's source-mode reader (the
    # reader the authoritative checksum and every owner fold use), NEVER by
    # indexing ``state.t_up`` directly: under the compact 2-bit / FP4 source
    # (MESH_OFFLOAD_NATIVE_FORMAT=fp8_fp4_2bit, the production boxes) the int8
    # banks are size-0 placeholders (moe_offload.compact_ternary2_source) and a
    # direct index raised ``IndexError: index 8 is out of bounds for dimension
    # 0 with size 0`` on every rank of a learner adopting a dead owner's block
    # at CMD_STAGE (GPU drill D, 2026-09-12): hook_error x3, block orphaned.
    up = _resident_code_row(state, local_id, "up").float() * _row_scale_broadcast(state.a_up[local_id])
    down = _resident_code_row(state, local_id, "down").float() * _row_scale_broadcast(state.a_dn[local_id])
    gate = (
        _resident_code_row(state, local_id, "gate").float() * state.a_gate[local_id]
        if runtime.has_gate
        else None
    )
    if runtime.canonical_carry_enabled:
        up = up + (
            runtime.carry_b_up[local_id].float()
            @ runtime.carry_a_up[local_id].float()
        )
        down = down + (
            runtime.carry_b_dn[local_id].float()
            @ runtime.carry_a_dn[local_id].float()
        )
        if gate is not None and runtime.carry_b_gate is not None:
            gate = gate + (
                runtime.carry_b_gate[local_id].float()
                @ runtime.carry_a_gate[local_id].float()
            )
    masters = {"up": up.cpu(), "down": down.cpu()}
    if gate is not None:
        masters["gate"] = gate.cpu()
    return masters


_NEAR_THRESHOLD_BAND = 0.1


# Muon pooling telemetry: the per-key sketch of the previous applied fleet
# step (see FederatedReLoRACoordinator._sketch_fleet_step).
_FLEET_STEP_SKETCH_DIMS = 256
_FLEET_STEP_SKETCH_SEED = 0x5EED_F1EE


def _fold_ref_rows_env() -> int:
    """MESH_FEDERATED_RELORA_FOLD_REF_ROWS (sealed; default 0 = off).

    Thin-cohort coverage for the owner fold's fleet term: the merge is a
    weighted MEAN over the participating rows, so a cohort of n near-
    orthogonal rows of norm a has ||mean|| ~ a / sqrt(n) and a 1-3 row
    cohort (deep-age floor; the norm clip is bypassed below its minimum)
    hands the fleet step one row's raw adapter. With ref > 0 the fleet
    term is scaled by min(1, n_eff / ref), n_eff = 1 / (largest normalized
    merge weight): no row then lands more than 1/ref of its adapter, the
    share it has in a full cohort of ref equal rows (for n equal rows
    n_eff = n: the rows absent from a thin cohort count as zero, i.e. the
    mean a full cohort with zero-delta rows would give), so the step is
    ~a * sqrt(n) / ref <= the full-cohort ~a / sqrt(ref). A cohort whose
    largest weight is <= 1/ref (any cohort of >= ref equal rows) is
    untouched, byte-for-byte. Live override: the ``fold_coverage``
    runtime control (``ref_rows``).
    """
    raw = os.environ.get("MESH_FEDERATED_RELORA_FOLD_REF_ROWS", "0")
    try:
        value = int(str(raw).strip() or "0")
    except ValueError as exc:
        raise ValueError(
            "MESH_FEDERATED_RELORA_FOLD_REF_ROWS must be a non-negative integer"
        ) from exc
    if not 0 <= value <= 4096:
        raise ValueError(
            "MESH_FEDERATED_RELORA_FOLD_REF_ROWS must be in [0, 4096]"
        )
    return value


def _owner_movement_stride() -> int:
    import os as _os
    try:
        return int(_os.environ.get("MESH_FEDERATED_RELORA_OWNER_MOVEMENT_SAMPLE_STRIDE", "32") or 0)
    except ValueError:
        return 32


def _owner_movement_sampled(runtime_index: int, expert_id: int) -> bool:
    """r36: membership of the sampled owner-movement telemetry set (stable hash, stride from
    MESH_FEDERATED_RELORA_OWNER_MOVEMENT_SAMPLE_STRIDE, default 32 -> ~8 of 256 owned keys; 0 = off)."""
    stride = _owner_movement_stride()
    if stride <= 0:
        return False
    return ((int(runtime_index) * 1000003 + int(expert_id) * 7919) % stride) == 0


def requantize_masters(
    masters,
    old_alphas,
    *,
    scale_policy: str,
    scale_ema: float,
    scale_update_every: int,
    fold_number: int,
    permit_scale_update: bool,
    ternary_24: bool,
    previous_codes: torch.Tensor | None = None,
    hysteresis: float = 0.0,
    policy=None,
) -> tuple[tuple[torch.Tensor, ...], tuple[float, ...], dict[str, float | int]]:
    """The fold's requantization as a PURE function of its inputs (the math of
    `FederatedReLoRACoordinator._requantize_item`, byte for byte): ternary
    codes + per-matrix alphas + the quantization telemetry. CPU-safe, no
    coordinator state: the background fold pipeline runs it on master
    SNAPSHOTS off the training thread and the synchronous path runs it on the
    live fp32 views -- same bytes either way (tests/test_federated_relora_fold_pipeline.py)."""
    pattern = _ternary_24_pattern() if ternary_24 else "pair8"
    update_scale = permit_scale_update and (
        scale_policy == "dynamic"
        or (scale_policy == "macro_ema" and int(fold_number) % int(scale_update_every) == 0)
    )
    codes = []
    new_alphas = []
    residual_sq = master_sq = 0.0
    scale_changed = 0
    near_threshold = near_total = near_zero = 0   # r36 telemetry
    ls_max_relative_change = 0.0
    flip_counts: dict[str, int] = {}
    # Previous codes serve the incumbent bonus and the element band (h > 0)
    # and, at any h, the §6.0 flip decomposition telemetry.
    previous = (
        previous_codes.reshape(-1).split([m.numel() for m in masters])
        if ternary_24 and previous_codes is not None
        else [None] * len(masters)
    )
    for master, old_alpha, prior in zip(masters, old_alphas, previous, strict=True):
        if isinstance(old_alpha, torch.Tensor) and old_alpha.numel() > 1:
            old_alpha = old_alpha.to(master.device).float()
            target = master.abs().mean(-1).clamp_min(1e-5)
            refresh = permit_scale_update and policy is not None and policy.ls_refresh
            new_alpha = (scale_ema * old_alpha + (1 - scale_ema) * target
                         if update_scale and scale_policy == "macro_ema"
                         else target if update_scale else old_alpha)
            if refresh:
                new_alpha = old_alpha
            new_alpha = new_alpha.half().float()
            code = (master / new_alpha[:, None]).round().clamp(-1, 1).to(torch.int8)
            if ternary_24 and pattern != "pair8":
                code = _project_ternary_pattern(code, master, alpha=new_alpha,
                    previous_codes=None if prior is None else prior.reshape_as(code),
                    hysteresis=hysteresis, pattern=pattern)
            elif ternary_24:
                keep = _ternary_24_keep_mask(code, master, alpha=new_alpha,
                    hysteresis=hysteresis,
                    previous_codes=None if prior is None else prior.reshape_as(code))
                code = _apply_ternary_24_keep(code, keep)
                if prior is not None and hysteresis > 0:
                    # §6.0(c): element band inside pairs kept on both sides,
                    # with the scale the support was selected with.
                    code = _ternary_element_band(master, new_alpha, prior, hysteresis, code, keep)
            if refresh:
                from mesh.model.quantizer_policy import fit_row_scales
                new_alpha = fit_row_scales(master, code, old_alpha, policy.ls_bound)
                ls_max_relative_change = max(ls_max_relative_change, float((new_alpha / old_alpha - 1).abs().max()))
            residual_sq += float((master - code.float() * new_alpha[:, None]).square().sum())
            master_sq += float(master.square().sum())
            scale_changed += int((new_alpha != old_alpha).any())
            try:   # r36 telemetry (isolated; bytes above are already final)
                _x = (master / new_alpha[:, None]).abs_()
                _nz = (_x < 0.5).sum(); _nt = ((_x - 0.5).abs_() < _NEAR_THRESHOLD_BAND).sum()
                _pair = torch.stack((_nz, _nt)).tolist()
                if near_total >= 0:
                    near_zero += int(_pair[0]); near_threshold += int(_pair[1]); near_total += int(_x.numel())
                del _x, _nz, _nt
            except Exception:  # noqa: BLE001
                near_total = -1
            if prior is not None:
                for name, value in _ternary_flip_classes(prior, code).items():
                    flip_counts[name] = flip_counts.get(name, 0) + value
            codes.append(code)
            new_alphas.append(new_alpha)
            continue
        target_alpha = float(master.abs().mean().clamp_min(1e-5).item())
        if update_scale:
            if scale_policy == "macro_ema":
                new_alpha = float(scale_ema) * float(old_alpha) + (1.0 - float(scale_ema)) * target_alpha
            else:
                new_alpha = target_alpha
        else:
            new_alpha = max(1e-5, float(old_alpha))
        code = torch.round(master / new_alpha).clamp_(-1, 1).to(torch.int8)
        if ternary_24 and pattern != "pair8":
            code = _project_ternary_pattern(code, master, alpha=new_alpha,
                previous_codes=None if prior is None else prior.reshape_as(code),
                hysteresis=hysteresis, pattern=pattern)
        elif ternary_24:
            keep = _ternary_24_keep_mask(
                code, master, alpha=new_alpha, hysteresis=hysteresis,
                previous_codes=None if prior is None else prior.reshape_as(code),
            )
            code = _apply_ternary_24_keep(code, keep)
            if prior is not None and hysteresis > 0:
                code = _ternary_element_band(master, new_alpha, prior, hysteresis, code, keep)
        residual = master - code.float() * new_alpha
        residual_sq += float(residual.square().sum().item())
        master_sq += float(master.square().sum().item())
        scale_changed += int(new_alpha != old_alpha)
        try:   # r36 telemetry (isolated; bytes above are already final)
            _x = (master / new_alpha).abs_()
            _nz = (_x < 0.5).sum(); _nt = ((_x - 0.5).abs_() < _NEAR_THRESHOLD_BAND).sum()
            _pair = torch.stack((_nz, _nt)).tolist()
            if near_total >= 0:
                near_zero += int(_pair[0]); near_threshold += int(_pair[1]); near_total += int(_x.numel())
            del _x, _nz, _nt
        except Exception:  # noqa: BLE001
            near_total = -1
        if prior is not None:
            for name, value in _ternary_flip_classes(prior, code).items():
                flip_counts[name] = flip_counts.get(name, 0) + value
        codes.append(code)
        new_alphas.append(new_alpha)
    return (
        tuple(codes),
        tuple(new_alphas),
        {
            "fold_hysteresis_margin": float(hysteresis),
            "quant_residual_norm": math.sqrt(residual_sq),
            "master_norm": math.sqrt(master_sq),
            "scale_changed": scale_changed,
            # r36: share of masters within +-0.1 (in alpha units) of the 0.5 exposure threshold --
            # the pool that any fold can flip; a saturating cumulative code change with a large
            # pool means the updates hover instead of drifting
            "quant_near_threshold_frac": (near_threshold / near_total) if near_total > 0 else float("nan"),
            # Sparse-BitNet (arXiv 2603.05168) "near-zero mass" P(|m|/alpha < 0.5): a ternary QAT that is
            # learning polarizes (this mass falls over training); a hovering one keeps it flat
            "quant_near_zero_mass": (near_zero / near_total) if near_total > 0 else float("nan"),
            **flip_counts,
            **({"fold_ls_refresh": int(policy.ls_refresh), "fold_ls_bound": policy.ls_bound,
                "fold_ls_max_relative_change": ls_max_relative_change}
               if policy is not None and policy.ls_refresh else {}),
            **({'fold_support_decay': policy.support_decay}
               if policy is not None and policy.support_decay else {}),
        },
    )


def requantize_sample(masters, alphas, previous_codes, policy=None, *,
                      hysteresis: float = 0.0, ternary_24: bool | None = None,
                      scale_policy: str = "frozen", scale_ema: float = 0.99,
                      scale_update_every: int = 1, fold_number: int = 1):
    """PURE sample-only requantization for telemetry (T1's owner-only vs
    owner+correction publication-loss probe): the exact fold math of
    `requantize_masters` on the given masters/alphas/previous codes and policy
    snapshot, returning ``(codes, alphas, stats)`` and mutating NO incumbent
    codes, scales, policy pins, support windows or telemetry accumulators.
    ``ternary_24`` defaults to the sealed env; ``previous_codes`` may be None
    (no incumbency, no flip telemetry)."""
    if ternary_24 is None:
        ternary_24 = _ternary_24_enabled()
    masters = [m.detach() for m in masters]
    alphas = [a.detach().clone() if isinstance(a, torch.Tensor) else float(a) for a in alphas]
    previous = None if previous_codes is None else previous_codes.detach()
    return requantize_masters(
        masters, alphas, scale_policy=scale_policy, scale_ema=scale_ema,
        scale_update_every=scale_update_every, fold_number=fold_number,
        permit_scale_update=True, ternary_24=bool(ternary_24),
        previous_codes=previous, hysteresis=float(hysteresis), policy=policy,
    )


def merge_fold_policy_stats(target: dict, quant: dict) -> None:
    """Fold-level view of the per-expert policy stats: flags/bounds are the
    fold's (identical across its experts), the LS change is the MAX over the
    fold's experts (T2 review I3)."""
    for name, value in quant.items():
        if name == "fold_ls_max_relative_change":
            target[name] = max(float(target.get(name, 0.0)), float(value))
        elif name.startswith(("fold_ls_", "fold_support_")):
            target[name] = value


class FederatedReLoRACoordinator:
    """Owner-directed adapter aggregation, master fold, and code broadcast."""

    def __init__(
        self,
        runtimes: list[FederatedReLoRALayerRuntime],
        optimizer: FederatedReLoRAAdamW,
        *,
        composer_id: int,
        world_size: int,
        group=None,
    ) -> None:
        if not runtimes:
            raise ValueError("federated ReLoRA coordinator needs at least one layer")
        self.runtimes = list(runtimes)
        self.optimizer = optimizer
        self.composer_id = int(composer_id)
        self.world_size = int(world_size)
        self.group = group
        # Ownership roster and collective group are two DIFFERENT axes.
        #
        # `world_size` is the logical composer roster C: the ownership modulus
        # `expert_id % C`, which across a WAN fleet spans several nodes.
        # `group` is this node's local collective, and a local collective can
        # only ever address ranks inside itself. Derive the node's window in
        # the logical roster so owner ids can be translated explicitly instead
        # of being passed to `src=` and silently aliasing the wrong rank.
        if dist.is_available() and dist.is_initialized():
            self.local_group_size = int(dist.get_world_size(group))
            self.local_composer_base = self.composer_id - int(dist.get_rank(group))
        else:
            self.local_group_size = self.world_size
            self.local_composer_base = 0
        # True when the roster is larger than this node's collective, i.e. some
        # owners are unreachable by any local collective. Those payloads must
        # travel the WAN plane (FederatedReLoRAAsyncController).
        self.roster_spans_nodes = self.local_group_size < self.world_size
        self.offnode_code_sync_skipped = 0
        self.offnode_code_sync_restored = 0
        # Checkpoint-restored off-node code banks, keyed by
        # (runtime_index, expert_id); consumed by
        # `synchronize_authoritative_codes` during `load_state_dict` and
        # cleared afterwards. Without these, a resume reverts every off-node
        # owned expert base to its step-0 seed quantization (the "same seed,
        # same quantiser" identity is only true before step 1) and repair is
        # left to budget-paced post-resume keyframes -- measured on
        # c32allon-08081440 as divergent PXCODEBANK digests across nodes at
        # both resumes and a persistent post-resume train-loss offset.
        self._restored_offnode_code_banks: dict[tuple[int, int], torch.Tensor] = {}
        # Keys whose banks a LEGACY (pre-schema-10) resume left at their seed
        # quantization. Until an authoritative install commits for such a
        # key, its bank is wrong-base: folds and evidence for it must not
        # run, or adapters trained against the wrong base fold permanent
        # error into the right-version master. Cleared per key by
        # `commit_code_install`; consulted by `_due_items` and the async
        # controller's capture path.
        self.unrepaired_offnode_keys: set[tuple[int, int]] = set()
        # §6.0 telemetry: packed pair-support masks of the last
        # PAIR_SUPPORT_WINDOW COMMITTED owner folds per (runtime, expert), and
        # the metrics derived from them at the last install (merged into the
        # fold stats dict by both fold drivers).
        self.pair_support_history: dict[tuple[int, int], list[torch.Tensor]] = {}
        # Per owner expert: (changed, returned, pairs, folds) of its current
        # window; pair_support_metrics sums them over the owner's experts so
        # every rate has the owner's fold-sized denominator (T2 review I3/G3).
        self.pair_support_window_stats: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        self.pair_support_metrics: dict[str, float] = {}
        # MESH_FEDERATED_RELORA_ACCEPT_BASE_DOWNGRADE is a checkpoint-load
        # recovery valve ONLY, and single-use: it arms once from the
        # environment and is consumed by the first load_state_dict whether
        # or not it fires. It CANNOT repair off-node consumer-ahead
        # checkpoints -- the off-node load path feeds prepare_code_install
        # the consumer's own stored version, so the later (lower)
        # authoritative keyframe was already rejected upstream of this
        # valve. Schema-10 checkpoints carry validated bank coverage and
        # refuse the valve outright.
        self._accept_base_downgrade_token = (
            os.environ.get("MESH_FEDERATED_RELORA_ACCEPT_BASE_DOWNGRADE", "0")
            == "1"
        )
        self._in_checkpoint_load = False
        # Fired by commit_code_install for EVERY committed item with
        # (runtime_index, expert_id, old_base, old_scale, new_base,
        # new_scale). The async bridge registers here to invalidate its
        # version-keyed checksum cache: a same-version repair keyframe
        # changes content WITHOUT advancing versions, so a cache keyed only
        # by version serves the stale checksum afterwards -- evidence then
        # carries it, gets rejected at admission, and the periodic cache
        # verification kills the process.
        self._install_listeners: list = []
        # start023 row 95: CUDA event recorded on the commit stream after the
        # bank writes of the LAST commit_code_install and published before its
        # version bumps; install_fence() orders any other stream after it.
        self._last_install_event = None
        self.wrong_base_adapters_reset = 0
        # Byzantine influence bounding at the merge. See COMMIT_PROTOCOL.md §4:
        # participants are attested, but attestation proves identity, not
        # honesty. "none" reproduces the plain weighted mean bit for bit.
        self._robust_merge_mode = (
            os.environ.get("MESH_FEDERATED_RELORA_ROBUST_MERGE", "none")
            .strip()
            .lower()
        )
        if self._robust_merge_mode not in {"none", "norm_clip"}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_ROBUST_MERGE must be none or norm_clip"
            )
        self._robust_merge_multiplier = float(
            os.environ.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3.0")
        )
        if self._robust_merge_multiplier <= 1.0:
            raise ValueError(
                "MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER must exceed 1.0; "
                "at or below 1 the clip binds on ordinary honest spread"
            )
        # A median needs enough contributors to be meaningful. Below this the
        # clip is skipped entirely rather than applied against a median of two,
        # which an attacker holding one of the two slots would control.
        self._robust_merge_min_clients = int(
            os.environ.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4")
        )
        self._fold_ref_rows = _fold_ref_rows_env()
        self.robust_merge_clipped = 0
        self.robust_merge_considered = 0
        self.robust_merge_bypass_undersized = 0
        self.robust_merge_bypass_zero_median = 0
        widths = {runtime.packed_factor_width() for runtime in runtimes}
        if len(widths) != 1:
            raise ValueError("all federated ReLoRA layers must share one expert shape")
        activations = {runtime.state.expert_activation for runtime in runtimes}
        if len(activations) != 1:
            raise ValueError(
                "all federated ReLoRA layers must share one expert activation"
            )
        self.factor_width = widths.pop()
        self.matrix_count = runtimes[0].matrix_count
        self.alpha_count = runtimes[0].alpha_count
        carry_widths = {runtime.packed_carry_width() for runtime in runtimes}
        if len(carry_widths) != 1:
            raise ValueError("all federated ReLoRA layers must share one carry shape")
        self.carry_width = carry_widths.pop()
        if (
            runtimes[0].config.factor_wire_format == "hq4"
            and self.factor_width % runtimes[0].config.factor_wire_block_size
        ):
            raise ValueError(
                "HQ4 factor wire block size must divide the packed factor width: "
                f"{self.factor_width} % "
                f"{runtimes[0].config.factor_wire_block_size} != 0"
            )
        self.total_uplink_bytes = 0
        self.total_downlink_bytes = 0
        self.total_folds = 0
        # Owner-side copy of the factors last committed by each client. This
        # makes persistent LTE heads cost one factor payload per boundary:
        # the owner forms BA - B_anchor A_anchor without retransmitting anchors.
        self.owner_factor_anchors: dict[tuple[int, int], torch.Tensor] = {}
        anchor_device = os.environ.get(
            "MESH_FEDERATED_RELORA_OWNER_ANCHOR_DEVICE",
            "cpu",
        ).strip().lower()
        if anchor_device not in {"cpu", "gpu"}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_OWNER_ANCHOR_DEVICE must be cpu or gpu"
            )
        self._owner_factor_anchor_device = anchor_device
        master_anchor_device = os.environ.get(
            "MESH_FEDERATED_RELORA_OWNER_MASTER_ANCHOR_DEVICE",
            "cpu",
        ).strip().lower()
        if master_anchor_device not in {"cpu", "gpu"}:
            raise ValueError(
                "MESH_FEDERATED_RELORA_OWNER_MASTER_ANCHOR_DEVICE must be cpu or gpu"
            )
        self._owner_master_anchor_device = master_anchor_device
        # Phase-split fold. The per-owner loop issues world_size independent
        # collective chains back to back, so every composer blocks inside
        # `broadcast(src=k)` while composer k runs its owner-side aggregation.
        # That serializes world_size independent GPU pipelines and pays a full
        # host round trip per collective. The batched path runs the identical
        # arithmetic but groups the collectives by phase, so all owners compute
        # concurrently and the fleet pays O(1) rather than O(world_size)
        # synchronizations. Bitwise identical; see bench_asyncfold/NOTES.md.
        self._fold_fast = os.environ.get(
            "MESH_FEDERATED_RELORA_FOLD_FAST",
            "0",
        ).strip() == "1"
        self.owner_outer_momentum: dict[
            tuple[int, int], tuple[torch.Tensor, ...]
        ] = {}
        # Fold balance (see FederatedReLoRAConfig.fleet_update_optimizer).
        # _fold_balance_pending: merge -> apply hand-off per key (None = the
        # fold was skipped). fleet_muon_state: per owned expert, the fleet
        # term's Nesterov buffer (one per matrix, master device) and the
        # number of folds it has absorbed; checkpointed with the masters.
        # _fold_term_norms: (fleet term, owner subtraction) norms as 0-d
        # tensors for the fold economics line.
        self._fold_balance_pending: dict[tuple[int, int], dict | None] = {}
        self.fleet_muon_state: dict[
            tuple[int, int], tuple[tuple[torch.Tensor, ...], int]
        ] = {}
        self._fold_term_norms: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._fold_muon_meta: dict[tuple[int, int], dict] = {}
        self._fold_anchor_reset_keys: set[tuple[int, int]] = set()
        # Sampled fold dump (offline fold replay): per (runtime_index,
        # expert_id), a fold whose epoch+1 is a multiple of EVERY is stashed
        # at merge time, extended at apply and requantization, and written on
        # a daemon thread. Empty dir = off.
        # `~` expands per box (home directories differ across the fleet).
        # Disk safety, enforced by the writer thread: the dump directory is an
        # LRU capped at FOLD_DUMP_MAX_GB (oldest files deleted after each
        # write), and nothing is written -- or even staged on the training
        # thread -- while the filesystem has less than FOLD_DUMP_MIN_FREE_GB
        # free. A dump is diagnostics: it never fills a training box's disk.
        self._fold_dump_dir = os.path.expanduser(
            os.environ.get("MESH_FEDERATED_RELORA_FOLD_DUMP_DIR", "").strip()
        )
        self._fold_dump_every = max(
            1, int(os.environ.get("MESH_FEDERATED_RELORA_FOLD_DUMP_EVERY", "64") or 64)
        )
        self._fold_dump_max_bytes = int(
            float(os.environ.get("MESH_FEDERATED_RELORA_FOLD_DUMP_MAX_GB", "10") or 10) * 2**30
        )
        self._fold_dump_min_free_bytes = int(
            float(os.environ.get("MESH_FEDERATED_RELORA_FOLD_DUMP_MIN_FREE_GB", "50") or 50) * 2**30
        )
        self._fold_dump_disk_ok = True
        self._fold_dumps: dict[tuple[int, int], dict] = {}
        self.fold_dump_stats = {"armed": 0, "queued": 0, "written": 0, "dropped": 0, "failed": 0,
                                "skipped_disk": 0, "evicted_files": 0}
        self._fold_dump_queue = None
        if self._fold_dump_dir:
            print(
                "relora_fold_dump_enabled="
                + json.dumps({"dir": self._fold_dump_dir, "every": self._fold_dump_every,
                              "max_gb": self._fold_dump_max_bytes / 2**30,
                              "min_free_gb": self._fold_dump_min_free_bytes / 2**30}),
                flush=True,
            )
        # In owner_full_control_variate mode the direct owner optimizer stages
        # its complete post-window master target here. The fold replaces that
        # target's low-rank estimator component with the fleet estimate while
        # retaining the owner's full-rank complement. Requiring an explicit
        # target prevents a misconfigured hybrid run from silently becoming
        # pure federated ReLoRA.
        self.pending_owner_full_targets: dict[
            tuple[int, int], tuple[int, tuple[torch.Tensor, ...]]
        ] = {}
        # Full-rank owner masters advance during a canonical packed-base window.
        # Preserve the common pre-window master so fold telemetry and
        # quantization-survival ratios include the owner update, not only the
        # fleet correction applied after it.
        self.owner_master_anchors: dict[
            tuple[int, int], tuple[torch.Tensor, ...]
        ] = {}
        # r36 fold telemetry: under the fleet_average rule the owner's own full-rank
        # movement between folds is not anchored (the control-variate rule anchors every
        # key). A SAMPLED subset of keys keeps a CPU anchor so the cosine between the
        # owner's movement and the fleet correction is measurable at ~57 MB per owner
        # (MESH_FEDERATED_RELORA_OWNER_MOVEMENT_SAMPLE_STRIDE keys, 0 = off).
        self.owner_movement_anchors: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        # (dot, movement_sq, correction_sq) as 0-d tensors on the master device: the host read
        # happens in the fold telemetry absorb, never in the apply phase (no training-thread sync)
        self._owner_remote_pending: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._owner_remote_cos: dict[tuple[int, int], float] = {}
        self._owner_movement_scratch: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}
        # Optional sampled audit of whether frequent ternary commits represent
        # durable progress or repeated threshold chatter. Histories are keyed
        # by (layer runtime, expert, projection) and remain on CPU.
        self.macro_flip_history: dict[
            tuple[int, int, int], list[torch.Tensor]
        ] = {}
        self._macro_sample_indices: dict[
            tuple[int, str], torch.Tensor
        ] = {}
        # Pre-window anchors are clones of the live masters: land any
        # in-flight owner step first (Review review #7).
        self._fence_owner_masters()
        for runtime_index, runtime in enumerate(self.runtimes):
            if not runtime.owner_full_enabled:
                continue
            for expert_id in runtime.owner_expert_ids:
                local_id = runtime.state.lid_of[expert_id]
                matrices = [runtime.state.masters_up[local_id]]
                if runtime.has_gate:
                    matrices.append(runtime.state.masters_gate[local_id])
                matrices.append(runtime.state.masters_dn[local_id])
                anchor_device = (
                    matrices[0].device
                    if self._owner_master_anchor_device == "gpu"
                    else torch.device("cpu")
                )
                self.owner_master_anchors[(runtime_index, expert_id)] = tuple(
                    value.detach()
                    .float()
                    # blocking: see the resume-path comment — clone after a
                    # non_blocking D2H snapshots undefined bytes
                    .to(anchor_device)
                    .clone()
                    for value in matrices
                )

    # -- B5 owner adoption (promotion transaction) -------------------------
    @torch.no_grad()
    def prepare_owner_adoption(
        self, adopted: list[tuple[int, int]], *, committed_masters=None,
    ) -> dict[str, int]:
        """Stage masters for ``(runtime_index, expert_id)`` pairs this node
        is adopting. Dynamic callers supply verified committed_masters keyed
        by (runtime_index, expert_id); legacy callers reconstruct resident
        consumer rows. Nothing visible changes until commit. Refuses double
        prepare, already-owned experts, and unknown keys."""
        if getattr(self, "_adoption_prepared", None):
            raise RuntimeError(
                "owner adoption already prepared; commit or abort first"
            )
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment

        if committed_masters is None and isinstance(active_assignment(), BlockAssignment):
            from mesh.wire.status import DynError, DynStatus
            raise DynError(DynStatus.REFUSED_BINDING, "dynamic adoption requires verified committed masters")
        if committed_masters is not None and set(committed_masters) != set(adopted):
            raise ValueError("committed master set must equal the complete adopted slice")
        by_runtime: dict[int, list[int]] = {}
        for runtime_index, expert_id in adopted:
            runtime_index = int(runtime_index)
            expert_id = int(expert_id)
            if not 0 <= runtime_index < len(self.runtimes):
                raise ValueError(f"unknown runtime index {runtime_index}")
            runtime = self.runtimes[runtime_index]
            if expert_id in runtime.owner_expert_ids:
                raise RuntimeError(
                    f"expert {expert_id} runtime {runtime_index} already owned"
                )
            if expert_id not in runtime.state.lid_of:
                raise ValueError(
                    f"expert {expert_id} not local to runtime {runtime_index}"
                )
            rows = by_runtime.setdefault(runtime_index, [])
            if expert_id in rows:
                raise ValueError(f"duplicate adoption of expert {expert_id}")
            rows.append(expert_id)
        staged_bytes = 0
        prepared_states: list[int] = []
        try:
            for runtime_index, expert_ids in by_runtime.items():
                runtime = self.runtimes[runtime_index]
                state = runtime.state
                staged: dict[int, dict[str, torch.Tensor]] = {}
                for expert_id in expert_ids:
                    if committed_masters is None:
                        masters = reconstruct_owner_masters(runtime, expert_id)
                    else:
                        source = committed_masters[(runtime_index, expert_id)]
                        expected = {"up", "down", "gate"} if runtime.has_gate else {"up", "down"}
                        if set(source) != expected:
                            raise ValueError("committed masters omit an expert projection")
                        masters = {name: value.detach().float().cpu().contiguous().clone()
                                   for name, value in source.items()}
                        for name, value in masters.items():
                            resident_shape = _resident_code_row(state, state.lid_of[expert_id], name).shape
                            if value.shape != resident_shape or not bool(torch.isfinite(value).all()):
                                raise ValueError("committed master shape/value differs from sealed expert geometry")
                    staged[state.lid_of[expert_id]] = masters
                    staged_bytes += sum(
                        value.numel() * 4 for value in masters.values()
                    )
                if hasattr(state, "prepare_owner_adoption"):
                    state.prepare_owner_adoption(staged)
                else:
                    # Minimal test/diagnostic states (prepare_ternary_rows
                    # shim pattern): stage on the state object directly.
                    if getattr(state, "_adoption_staged", None):
                        raise RuntimeError("adoption already staged")
                    for local_id in staged:
                        if local_id in state.masters_up:
                            raise RuntimeError(
                                f"lid {local_id} already holds a master"
                            )
                    state._adoption_staged = staged
                prepared_states.append(runtime_index)
        except Exception:
            for runtime_index in prepared_states:
                state = self.runtimes[runtime_index].state
                if hasattr(state, "abort_owner_adoption"):
                    state.abort_owner_adoption()
                else:
                    state._adoption_staged = None
            raise
        self._adoption_prepared = {
            runtime_index: sorted(expert_ids)
            for runtime_index, expert_ids in by_runtime.items()
        }
        return {
            "experts": sum(len(v) for v in by_runtime.values()),
            "bytes": staged_bytes,
        }

    @torch.no_grad()
    def commit_owner_adoption(self) -> dict[int, list[int]]:
        """Flip the staged adoption live: state masters visible, runtime
        owner structures rebuilt, optimizer rows remapped (cold for
        adopted keys), pre-window anchors recorded. All-or-nothing guard
        first; per-runtime commits then run under the promotion fences
        (no fold/evidence in flight by contract)."""
        prepared = getattr(self, "_adoption_prepared", None)
        if not prepared:
            raise RuntimeError("no owner adoption prepared")
        # Owner-master lane: land every in-flight master update BEFORE the
        # state maps flip (Review review #2) -- a landing that raised after
        # the commit would leave live maps bound to old runtime views with
        # no rollback. rebind_owner_block re-fences (no-op then).
        self._fence_owner_masters()
        for runtime_index in prepared:
            runtime = self.runtimes[runtime_index]
            # A6: an open cadence window holds earlier steps' owned gradients
            # in the bank (in-bank mode) / side accumulators; drop this
            # layer's owner window BEFORE the fence and the commit, so the
            # fence below and the rebind's own fence see an empty bank and a
            # failure cannot leave masters committed with the rebind refused.
            self.optimizer.discard_owner_window_layer(runtime)
            if runtime.owner_local_ids and bool(
                runtime.owner_grad_touched.any()
            ):
                raise RuntimeError(
                    "owner gradients mid-accumulation; commit adoption only "
                    "at a step boundary"
                )
        committed: dict[int, list[int]] = {}
        for runtime_index, expert_ids in prepared.items():
            runtime = self.runtimes[runtime_index]
            state = runtime.state
            old_expert_ids = list(runtime.owner_expert_ids)
            if hasattr(state, "commit_owner_adoption"):
                state.commit_owner_adoption()
            else:
                staged = state._adoption_staged
                for local_id, row in staged.items():
                    state.masters_up[local_id] = row["up"]
                    state.masters_dn[local_id] = row["down"]
                    if "gate" in row:
                        state.masters_gate[local_id] = row["gate"]
                owned = getattr(state, "owned_lids", None)
                if owned is not None:
                    owned |= set(staged)
                state._adoption_staged = None
            runtime.rebind_owner_block(expert_ids)
            self.optimizer.remap_owner_rows(
                runtime, old_expert_ids, runtime.owner_expert_ids
            )
            for expert_id in expert_ids:
                local_id = state.lid_of[expert_id]
                matrices = [state.masters_up[local_id]]
                if runtime.has_gate:
                    matrices.append(state.masters_gate[local_id])
                matrices.append(state.masters_dn[local_id])
                anchor_device = (
                    matrices[0].device
                    if self._owner_master_anchor_device == "gpu"
                    else torch.device("cpu")
                )
                self.owner_master_anchors[(runtime_index, expert_id)] = tuple(
                    value.detach().float().to(anchor_device).clone()
                    for value in matrices
                )
            committed[runtime_index] = list(expert_ids)
        self._adoption_prepared = None
        return committed

    def abort_owner_adoption(self) -> None:
        """Release staged adoption capacity. Zero side effects."""
        prepared = getattr(self, "_adoption_prepared", None)
        if prepared:
            for runtime_index in prepared:
                state = self.runtimes[runtime_index].state
                if hasattr(state, "abort_owner_adoption"):
                    state.abort_owner_adoption()
                else:
                    state._adoption_staged = None
        self._adoption_prepared = None

    @torch.no_grad()
    def demote_owner_block(
        self, released: list[tuple[int, int]]
    ) -> dict[int, list[int]]:
        """Planned handoff DEMOTION (B5 trigger, mirror of
        commit_owner_adoption): stop owning ``(runtime_index, expert_id)``
        pairs on this node after the adopter's assignment went ACTIVE.
        Owner structures shrink, optimizer rows for surviving experts keep
        their momentum (released rows are dropped), fp32 masters leave the
        state, and every owner-private ledger for the pairs is cleared.
        Refuses unknown/unowned pairs loudly; only legal at a step
        boundary under the promotion fences."""
        by_runtime: dict[int, list[int]] = {}
        for runtime_index, expert_id in released:
            runtime_index = int(runtime_index)
            expert_id = int(expert_id)
            if not 0 <= runtime_index < len(self.runtimes):
                raise ValueError(f"unknown runtime index {runtime_index}")
            runtime = self.runtimes[runtime_index]
            if expert_id not in runtime.owner_expert_ids:
                raise RuntimeError(
                    f"expert {expert_id} runtime {runtime_index} is not owned"
                )
            rows = by_runtime.setdefault(runtime_index, [])
            if expert_id not in rows:
                rows.append(expert_id)
        if not by_runtime:
            raise ValueError("demote_owner_block needs at least one expert")
        self._fence_owner_masters()
        for runtime_index in by_runtime:
            runtime = self.runtimes[runtime_index]
            self.optimizer.discard_owner_window_layer(runtime)   # A6, see commit_owner_adoption
            if runtime.owner_local_ids and bool(
                runtime.owner_grad_touched.any()
            ):
                raise RuntimeError(
                    "owner gradients mid-accumulation; demote only at a "
                    "step boundary"
                )
        demoted: dict[int, list[int]] = {}
        for runtime_index, expert_ids in by_runtime.items():
            runtime = self.runtimes[runtime_index]
            state = runtime.state
            old_expert_ids = list(runtime.owner_expert_ids)
            runtime.unbind_owner_block(expert_ids)
            self.optimizer.remap_owner_rows(
                runtime, old_expert_ids, runtime.owner_expert_ids
            )
            lids = [state.lid_of[e] for e in expert_ids]
            if hasattr(state, "demote_owner_rows"):
                state.demote_owner_rows(lids)
            else:
                for lid in lids:
                    state.masters_up.pop(lid, None)
                    state.masters_dn.pop(lid, None)
                    if getattr(state, "masters_gate", None) is not None:
                        state.masters_gate.pop(lid, None)
                owned = getattr(state, "owned_lids", None)
                if owned is not None:
                    owned -= set(lids)
            for expert_id in expert_ids:
                key = (runtime_index, int(expert_id))
                self.owner_master_anchors.pop(key, None)
                self.pending_owner_full_targets.pop(key, None)
                self.owner_outer_momentum.pop(key, None)
                self.owner_factor_anchors.pop(key, None)
                self.fleet_muon_state.pop(key, None)
                self._fold_balance_pending.pop(key, None)
                self._fold_term_norms.pop(key, None)
                self._fold_muon_meta.pop(key, None)
                getattr(self, "_fold_muon_pool", {}).pop(key, None)
                getattr(self, "_fleet_muon_prev_sketch", {}).pop(key, None)
                self._fold_anchor_reset_keys.discard(key)
            demoted[runtime_index] = sorted(int(e) for e in expert_ids)
        return demoted

    @torch.no_grad()
    def stage_owner_full_target(
        self,
        *,
        runtime_index: int,
        expert_id: int,
        base_version: int,
        matrices: tuple[torch.Tensor, ...],
    ) -> None:
        """Stage one owner's complete post-optimizer master for an atomic fold.

        `matrices` are absolute FP32/BF16 master values after the owner's full
        optimizer, including its weight decay. They are not gradients or
        additive deltas. The coordinator adds only the fleet-minus-owner
        low-rank correction before requantization.
        """
        if getattr(self, "_handoff_stopped_slots", None):
            from mesh.runtime.dyn_ownership.handoff import require_donor_fold
            require_donor_fold(self, int(runtime_index), int(expert_id))
        # The staged target is the post-optimizer master: land every
        # in-flight owner step first (no-op without the lane / when idle).
        self._fence_owner_masters()
        runtime = self.runtimes[int(runtime_index)]
        expert_id = int(expert_id)
        if expert_id < 0 or expert_id >= runtime.n_experts:
            raise ValueError(f"invalid staged owner expert id {expert_id}")
        self._require_fold_item(_FoldItem(int(runtime_index), expert_id))
        if physical_owner(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
            raise ValueError(
                f"composer {self.composer_id} cannot stage owner target for "
                f"expert {expert_id}"
            )
        if len(matrices) != runtime.matrix_count:
            raise ValueError("staged owner target matrix count mismatch")
        if int(base_version) != int(runtime.base_versions[expert_id]):
            raise ValueError(
                "staged owner target base version does not match the active base"
            )
        expected_shapes = [(runtime.inter, runtime.d_in)]
        if runtime.has_gate:
            expected_shapes.append((runtime.inter, runtime.d_in))
        expected_shapes.append((runtime.d_in, runtime.inter))
        staged: list[torch.Tensor] = []
        for matrix, expected in zip(matrices, expected_shapes, strict=True):
            if tuple(matrix.shape) != expected:
                raise ValueError(
                    f"staged owner target shape {tuple(matrix.shape)} != {expected}"
                )
            # One owned allocation/conversion. float().clone() allocated a
            # second full master when the source was BF16; never alias the
            # live matrix even when it already is FP32.
            value = matrix.detach().to(dtype=torch.float32, copy=True)
            if not bool(torch.isfinite(value).all()):
                # Fail immediately: the D2H torn-read writer class is fixed
                # (ae07), so a non-finite master here is a real numeric event.
                # A retry-heal would hide any regression of that class as
                # "healed" instead of failing the generation (fail-closed
                # fold contract).
                _bad = ~torch.isfinite(value)
                print(
                    "owner_fold_nonfinite_FATAL expert="
                    f"{expert_id} runtime={int(runtime_index)} "
                    f"bad={int(_bad.sum())}/{value.numel()} "
                    f"finite_max={float(value[~_bad].abs().max()) if bool((~_bad).any()) else -1.0:.3e}",
                    flush=True,
                )
                raise FloatingPointError(
                    "non-finite staged owner full target"
                )
            staged.append(value)
        self.pending_owner_full_targets[(int(runtime_index), expert_id)] = (
            int(base_version),
            tuple(staged),
        )

    @torch.no_grad()
    def _reanchor_pure_owner_keys(self) -> None:
        """Resume of an owner-step checkpoint into a pure-ReLoRA owner: the
        restored anchors predate owner steps that are already in the masters
        (and in any staged target). Re-anchor every owned key at its staged
        target (or its current master) so the first pure fold measures zero
        owner movement -- the fleet Muon reference then falls back to the
        fleet mean norm like every later fold. The committed master is
        unchanged: a fold writes target * decay + update regardless of the
        anchor."""
        for runtime_index, runtime in enumerate(self.runtimes):
            if not getattr(runtime, "owner_full_step_disabled", False):
                continue
            for expert_id in runtime.owner_expert_ids:
                key = (runtime_index, int(expert_id))
                staged = self.pending_owner_full_targets.get(key)
                if staged is not None:
                    matrices = list(staged[1])
                else:
                    local_id = runtime.state.lid_of[expert_id]
                    matrices = [runtime.state.masters_up[local_id]]
                    if runtime.has_gate:
                        matrices.append(runtime.state.masters_gate[local_id])
                    matrices.append(runtime.state.masters_dn[local_id])
                device = self._owner_master_anchor_storage_device(runtime_index, int(expert_id))
                self.owner_master_anchors[key] = tuple(
                    value.detach().float().to(device, non_blocking=False).clone()
                    for value in matrices
                )

    def _fence_owner_masters(self) -> None:
        """Land in-flight owner master updates (owner-master lane) before
        any read/write of the fp32 masters or the owner optimizer state.
        Cheap no-op when the lane is off or idle."""
        drain = getattr(getattr(self, "optimizer", None), "drain_owner_lane", None)
        if drain is not None:
            drain()

    def _owner(self, item: _FoldItem) -> int:
        return physical_owner(item.expert_id, self.world_size,
                               layer_index=self.runtimes[item.runtime_index].layer_ordinal)

    def _fold_item_allowed(self, item: _FoldItem) -> bool:
        from mesh.runtime.dyn_ownership.handoff import donor_fold_allowed
        return donor_fold_allowed(self, item.runtime_index, item.expert_id) and self._owner(item) >= 0

    def _require_fold_item(self, item: _FoldItem) -> None:
        if not self._fold_item_allowed(item):
            from mesh.wire.status import DynError, DynStatus
            raise DynError(DynStatus.REFUSED_STATE, "queued fold block has no ACTIVE publisher or is HANDOFF fenced")

    def _require_runtime_fold(self, runtime, expert_id: int) -> None:
        runtime_index = next(i for i, r in enumerate(self.runtimes) if r is runtime)
        self._require_fold_item(_FoldItem(runtime_index, expert_id))

    def _owner_local_src(self, owner: int) -> int | None:
        """Rank of logical composer `owner` inside `self.group`, else None.

        None means the owner lives on another node: no local collective can
        carry its payload, and the caller must either route over the WAN plane
        or refuse. Never fall back to the untranslated id -- that is the bug
        this function exists to prevent.
        """
        offset = int(owner) - self.local_composer_base
        if 0 <= offset < self.local_group_size:
            return offset
        return None

    def _owner_master_anchor_storage_device(
        self,
        runtime_index: int,
        expert_id: int,
    ) -> torch.device:
        if self._owner_master_anchor_device == "cpu":
            return torch.device("cpu")
        runtime = self.runtimes[runtime_index]
        local_id = runtime.state.lid_of[expert_id]
        return runtime.state.masters_up[local_id].device

    def _due_items(self, completed_step: int, *, force: bool = False) -> list[_FoldItem]:
        return [
            _FoldItem(runtime_index, expert_id)
            for runtime_index, runtime in enumerate(self.runtimes)
            for expert_id in (
                [e for e in range(runtime.n_experts) if not bool(runtime.frozen_experts[e])]
                if force and runtime.config.fold_every_tokens
                else runtime.due_experts(completed_step)
            )
            # A legacy resume left this key's bank at its seed quantization;
            # folding it would merge evidence computed against a wrong base.
            # It rejoins the schedule at the first authoritative install.
            if (runtime_index, expert_id) not in self.unrepaired_offnode_keys
            and self._fold_item_allowed(_FoldItem(runtime_index, expert_id))
        ]

    def _assert_cohort_consensus(self, due: list[_FoldItem]) -> None:
        if self.world_size == 1:
            return
        if self._fold_fast:
            self._assert_cohort_consensus_batched(due)
            return
        device = self.runtimes[0].state.device
        count = torch.tensor([len(due)], dtype=torch.int64, device=device)
        count_min = count.clone()
        count_max = count.clone()
        dist.all_reduce(count_min, op=dist.ReduceOp.MIN, group=self.group)
        dist.all_reduce(count_max, op=dist.ReduceOp.MAX, group=self.group)
        if int(count_min.item()) != int(count_max.item()):
            raise RuntimeError("federated ReLoRA fold count diverged across composers")
        if not due:
            return
        signature = torch.tensor(
            [
                item.runtime_index * self.runtimes[item.runtime_index].n_experts
                + item.expert_id
                for item in due
            ],
            dtype=torch.int64,
            device=device,
        )
        epochs = torch.tensor(
            [
                int(self.runtimes[item.runtime_index].epochs[item.expert_id])
                for item in due
            ],
            dtype=torch.int64,
            device=device,
        )
        base_versions = torch.tensor(
            [
                int(
                    self.runtimes[item.runtime_index].base_versions[item.expert_id]
                )
                for item in due
            ],
            dtype=torch.int64,
            device=device,
        )
        scale_versions = torch.tensor(
            [
                int(
                    self.runtimes[item.runtime_index].scale_versions[item.expert_id]
                )
                for item in due
            ],
            dtype=torch.int64,
            device=device,
        )
        for name, values in (
            ("cohort", signature),
            ("epoch", epochs),
            ("base_version", base_versions),
            ("scale_version", scale_versions),
        ):
            minima = values.clone()
            maxima = values.clone()
            dist.all_reduce(minima, op=dist.ReduceOp.MIN, group=self.group)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self.group)
            if not torch.equal(minima, maxima):
                raise RuntimeError(
                    f"federated ReLoRA {name} diverged across composers"
                )

    def _assert_cohort_consensus_batched(self, due: list[_FoldItem]) -> None:
        """Same divergence checks, two all_reduces instead of ten.

        ``min`` over ``[v, -v]`` yields ``min(v)`` and ``-max(v)`` together, so
        one MIN reduction proves equality of a whole vector. The count probe
        stays separate: a diverged count means diverged tensor shapes, and a
        mismatched collective shape hangs NCCL instead of raising.
        """

        device = self.runtimes[0].state.device
        count = len(due)
        probe = torch.tensor([count, -count], dtype=torch.int64, device=device)
        dist.all_reduce(probe, op=dist.ReduceOp.MIN, group=self.group)
        low, negative_high = probe.tolist()
        if low != -negative_high:
            raise RuntimeError("federated ReLoRA fold count diverged across composers")
        if not due:
            return
        fields = ("cohort", "epoch", "base_version", "scale_version")
        values: list[int] = []
        for item in due:
            runtime = self.runtimes[item.runtime_index]
            values.append(item.runtime_index * runtime.n_experts + item.expert_id)
        for item in due:
            values.append(int(self.runtimes[item.runtime_index].epochs[item.expert_id]))
        for item in due:
            values.append(
                int(self.runtimes[item.runtime_index].base_versions[item.expert_id])
            )
        for item in due:
            values.append(
                int(self.runtimes[item.runtime_index].scale_versions[item.expert_id])
            )
        stacked = torch.tensor(values, dtype=torch.int64, device=device)
        packed = torch.cat((stacked, stacked.neg()))
        dist.all_reduce(packed, op=dist.ReduceOp.MIN, group=self.group)
        minima, negative_maxima = packed.chunk(2)
        if not torch.equal(minima, negative_maxima.neg()):
            disagreement = (minima != negative_maxima.neg()).view(len(fields), count)
            failed = disagreement.any(dim=1).tolist()
            name = next(
                field for field, bad in zip(fields, failed, strict=True) if bad
            )
            raise RuntimeError(
                f"federated ReLoRA {name} diverged across composers"
            )

    def _gather_to_owner(self, payload: torch.Tensor, owner: int) -> list[torch.Tensor] | None:
        if self.world_size == 1:
            return [payload]
        gathered = [torch.empty_like(payload) for _ in range(self.world_size)] if self.composer_id == owner else None
        dist.gather(payload, gather_list=gathered, dst=owner, group=self.group)
        return gathered

    def set_live_accum(self, accum_now: int) -> dict | None:
        """WP4 cadence in tokens: tell every layer runtime and the adapter
        optimizer the live accumulation count so fold_every / late_fold_every /
        rewarm_steps scale by cadence_accum_ref / accum_now (exposure constant in
        tokens). Returns the effective cadences on a change (for the rank-0
        log) and None when nothing changed or scaling is off."""
        accum_now = int(accum_now)
        config = self.runtimes[0].config if self.runtimes else getattr(self.optimizer, "config", None)
        ref = int(getattr(config, "cadence_accum_ref", 0) or 0) if config is not None else 0
        if ref <= 0 or accum_now <= 0:
            return None
        if getattr(self, "_live_accum_applied", None) == accum_now:
            return None
        self._live_accum_applied = accum_now
        for runtime in self.runtimes:
            runtime.cadence_accum_now = accum_now
            if runtime.config.restart_every_tokens and runtime.config.tokens_per_step_ref:
                from mesh.runtime.fold_cadence import stage_schedule
                every = stage_schedule(runtime.config, accum_now)["restart_every_folds"]
                runtime.config = replace(runtime.config, restart_every_folds=every)
                runtime.restart_phases = tuple(restart_phase_for_key(runtime.config, runtime.layer_ordinal, e)
                                               for e in range(runtime.n_experts))
        config = self.runtimes[0].config if self.runtimes else config
        self.optimizer.live_accum = accum_now
        from mesh.runtime.fold_cadence import stage_schedule
        fold_every = stage_schedule(config, accum_now)["cadence_steps"]
        late = scaled_cadence_steps(int(config.late_fold_every), ref, accum_now) if int(config.late_fold_every) > 0 else 0
        rewarm = FederatedReLoRAAdamW.effective_rewarm_steps(self.optimizer)
        return {
            "accum": accum_now, "accum_ref": ref, "scale": round(ref / accum_now, 6),
            "fold_every": fold_every, "late_fold_every": late, "rewarm_steps": rewarm,
            "restart_every_folds": int(config.restart_every_folds),
            "restart_period_steps": fold_every * int(config.restart_every_folds),
        }

    def fold_policy_state(self):
        from mesh.runtime.fold_cadence import FoldPolicyState
        if not self.runtimes or not self.runtimes[0].config.fold_every_tokens:
            return None
        if not hasattr(self, "_fold_policy_state"):
            self._fold_policy_state = FoldPolicyState(self.runtimes[0].config)
        return self._fold_policy_state

    def set_fold_clock(self, tokens) -> bool:
        from mesh.runtime.fold_cadence import fleet_clock
        for runtime in self.runtimes:
            if runtime.config.fold_every_tokens:
                fleet_clock(runtime).observe(tokens)
        if self.runtimes and self.runtimes[0].config.fold_every_tokens:
            self.fold_policy_tokens = fleet_clock(self.runtimes[0]).tokens
            return tokens is not None and int(tokens) == self.fold_policy_tokens
        return False

    def fold_clock_tokens(self) -> int:
        from mesh.runtime.fold_cadence import fleet_clock
        return fleet_clock(self.runtimes[0]).tokens

    def apply_fold_policy(self, step: int) -> None:
        state = self.fold_policy_state()
        if state is None:
            return
        policy = state.at(self.fold_clock_tokens())
        if getattr(self, "_fold_policy_applied", 0) == policy.policy_version:
            return
        self._fold_policy_applied = policy.policy_version
        for rt in self.runtimes:
            from mesh.runtime.fold_cadence import fleet_clock
            clock = fleet_clock(rt)  # Seal the phase grid before replacing the step cadence.
            rt.config = replace(rt.config, fold_every_tokens=policy.fold_every_tokens,
                                fold_every=max(1, round(policy.fold_every_tokens / rt.config.tokens_per_step_ref)),
                                fold_min_steps=policy.min_steps)
            clock.origin = policy.activate_at_tokens
            # Open phased rounds retain their boundary, index and duration:
            # activation can precede their grace deadline. The controller
            # closes or carries them using the ordinary quorum/deadline path.
        self._live_accum_applied = None
        self.set_live_accum(getattr(self.runtimes[0], "cadence_accum_now", 0) or self.runtimes[0].config.cadence_accum_ref)

    def fold_token_metrics(self) -> dict[str, float]:
        """Token-keyed cadence telemetry (docs/ops/FOLD_CADENCE_TOKENS.md):
        per-expert evidence tokens since each key's last mark, over every
        unfrozen key on this box (mean/min/max/cv), plus the fleet token-clock
        view the trainer stashes in ``fold_clock_metrics`` (tokens since the
        last global fold boundary, measured tokens per fold). Empty unless a
        token control is configured (fold_every_tokens or the per-expert
        trigger) or MESH_FEDERATED_RELORA_FOLD_TOKEN_METRICS=1: the default
        poll stays free of the one host read this costs."""
        runtimes = [r for r in self.runtimes if hasattr(r, "fold_evidence_tokens")]
        if not runtimes:
            return {}
        config = runtimes[0].config
        enabled = (
            int(getattr(config, "fold_every_tokens", 0) or 0) > 0
            or int(getattr(config, "fold_expert_trigger_tokens", 0) or 0) > 0
            or os.environ.get("MESH_FEDERATED_RELORA_FOLD_TOKEN_METRICS", "0") == "1"
        )
        if not enabled:
            return {}
        evidence = torch.cat([r.fold_evidence_tokens().reshape(-1) for r in runtimes]).to(torch.float64)
        live = ~torch.cat([r.frozen_experts.reshape(-1).to(evidence.device) for r in runtimes])
        values = evidence[live].cpu()
        metrics: dict[str, float] = {}
        if values.numel() > 0:
            mean = float(values.mean())
            std = float(values.std(unbiased=False)) if values.numel() > 1 else 0.0
            metrics.update({
                "fold_evidence_tokens_per_expert_mean": mean,
                "fold_evidence_tokens_per_expert_min": float(values.min()),
                "fold_evidence_tokens_per_expert_max": float(values.max()),
                "fold_evidence_tokens_per_expert_cv": (std / mean) if mean > 0.0 else 0.0,
                "fold_evidence_tokens_per_expert_keys": float(values.numel()),
            })
        for name, value in dict(getattr(self, "fold_clock_metrics", None) or {}).items():
            metrics[str(name)] = float(value)
        return metrics

    @staticmethod
    def _runtime_groups(
        items: list[_FoldItem],
    ) -> list[tuple[int, list[tuple[int, _FoldItem]]]]:
        grouped: dict[int, list[tuple[int, _FoldItem]]] = {}
        for position, item in enumerate(items):
            grouped.setdefault(item.runtime_index, []).append((position, item))
        return list(grouped.items())

    def _pack_local_factor_rows(self, items: list[_FoldItem]) -> torch.Tensor:
        """Pack one boundary with O(layers) launches rather than O(experts)."""
        device = self.runtimes[0].state.device
        if not items:
            return torch.empty(
                0,
                self.factor_width,
                dtype=self.runtimes[0].a_up.dtype,
                device=device,
            )
        result = torch.empty(
            len(items),
            self.factor_width,
            dtype=self.runtimes[0].a_up.dtype,
            device=device,
        )
        for runtime_index, members in self._runtime_groups(items):
            runtime = self.runtimes[runtime_index]
            expert_ids = [item.expert_id for _position, item in members]
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            result.index_copy_(
                0,
                positions,
                runtime.pack_factor_rows(expert_ids),
            )
        # Producer-side attribution (gen fb15f008): if THIS box is about to
        # ship a non-finite row, say so in its own log — the aggregator's
        # quarantine excludes the row either way (rows are NOT sanitized
        # here; masking them would hide the source), but only this print
        # names the producer directly.
        bad_local = (~torch.isfinite(result).all(dim=1)).nonzero(
            as_tuple=False
        ).flatten().tolist()
        if bad_local:
            print(
                "relora_nonfinite_produced="
                + json.dumps(
                    {
                        "rows": len(bad_local),
                        "layer_expert": [
                            (
                                int(items[i].runtime_index),
                                int(items[i].expert_id),
                            )
                            for i in bad_local[:16]
                        ],
                    }
                ),
                flush=True,
            )
        return result

    def _factor_wire_residual_rows(self, items: list[_FoldItem]) -> torch.Tensor:
        device = self.runtimes[0].state.device
        result = torch.empty(
            len(items),
            self.factor_width,
            dtype=torch.bfloat16,
            device=device,
        )
        for runtime_index, members in self._runtime_groups(items):
            runtime = self.runtimes[runtime_index]
            expert_ids = [item.expert_id for _position, item in members]
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            rows = runtime.factor_wire_residual_rows(expert_ids).to(
                device=device, dtype=result.dtype
            )
            result.index_copy_(0, positions, rows)
        return result

    @torch.no_grad()
    def _store_factor_wire_residual_rows(
        self, items: list[_FoldItem], residual: torch.Tensor
    ) -> None:
        device = self.runtimes[0].state.device
        for runtime_index, members in self._runtime_groups(items):
            runtime = self.runtimes[runtime_index]
            expert_ids = [item.expert_id for _position, item in members]
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            runtime.store_factor_wire_residual_rows(
                expert_ids, residual.index_select(0, positions)
            )

    @torch.no_grad()
    def _gather_factor_rows(
        self,
        local_rows: torch.Tensor,
        items: list[_FoldItem],
        owner: int,
    ) -> tuple[list[torch.Tensor] | None, int, float]:
        """Gather one factor cohort using the configured production wire codec."""
        config = self.runtimes[0].config
        remote = self.composer_id != owner
        if config.factor_wire_format == "bf16":
            gathered = self._gather_to_owner(local_rows, owner)
            wire_bytes = (
                int(local_rows.numel() * local_rows.element_size()) if remote else 0
            )
            return gathered, wire_bytes, 0.0

        from mesh.runtime.compression.hq4 import hq_compress, hq_decompress

        block_size = int(config.factor_wire_block_size)
        corrected = local_rows.float()
        if config.factor_wire_error_feedback:
            corrected = corrected + self._factor_wire_residual_rows(items).float()
        blocks = corrected.reshape(-1, block_size)
        compressed = hq_compress(
            blocks,
            block_size,
            device=local_rows.device,
            bits=4,
            rotation_seed=int(config.factor_wire_rotation_seed),
            rotation_mode="triton" if local_rows.is_cuda else "fwht",
            return_on_device=True,
        )
        packed = compressed["packed_indices"].contiguous()
        norms = compressed["norms"].float().contiguous()
        local_reconstructed = hq_decompress(
            {
                "packed_indices": packed,
                "norms": norms,
                "bits": 4,
                "rotation_seed": int(config.factor_wire_rotation_seed),
                "d_model": block_size,
                "rotation_mode": "fwht",
            },
            local_rows.device,
        ).reshape_as(corrected)
        wire_error = corrected - local_reconstructed
        if config.factor_wire_error_feedback:
            self._store_factor_wire_residual_rows(items, wire_error)
        _debug_assert_finite(
            "factor_wire_hq4",
            corrected=corrected,
            reconstructed=local_reconstructed,
            residual=wire_error,
        )

        gathered_packed = self._gather_to_owner(packed, owner)
        gathered_norms = self._gather_to_owner(norms, owner)
        gathered_rows = None
        if self.composer_id == owner:
            assert gathered_packed is not None and gathered_norms is not None
            gathered_rows = []
            for client_packed, client_norms in zip(
                gathered_packed, gathered_norms, strict=True
            ):
                reconstructed = hq_decompress(
                    {
                        "packed_indices": client_packed,
                        "norms": client_norms,
                        "bits": 4,
                        "rotation_seed": int(config.factor_wire_rotation_seed),
                        "d_model": block_size,
                        "rotation_mode": "fwht",
                    },
                    local_rows.device,
                ).reshape_as(local_rows)
                gathered_rows.append(reconstructed.to(local_rows.dtype))
        wire_bytes = (
            int(
                packed.numel() * packed.element_size()
                + norms.numel() * norms.element_size()
                + 32
            )
            if remote
            else 0
        )
        return gathered_rows, wire_bytes, float(wire_error.norm().item())

    def _pack_local_assignment_counts(self, items: list[_FoldItem]) -> torch.Tensor:
        device = self.runtimes[0].state.device
        result = torch.empty(len(items), dtype=torch.int64, device=device)
        for runtime_index, members in self._runtime_groups(items):
            runtime = self.runtimes[runtime_index]
            expert_ids = torch.tensor(
                [item.expert_id for _position, item in members],
                dtype=torch.long,
                device=device,
            )
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            result.index_copy_(
                0,
                positions,
                runtime.assignment_counts.index_select(0, expert_ids),
            )
        return result

    @torch.no_grad()
    def _admit_owner_items(
        self,
        owner_items: list[_FoldItem],
        owner: int,
        *,
        completed_step: int,
        force: bool,
    ) -> tuple[
        list[_FoldItem],
        list[_FoldItem],
        list[torch.Tensor] | None,
        int,
        int,
    ]:
        """Admit factor uploads by fleet evidence while preserving all debt."""
        local_counts = self._pack_local_assignment_counts(owner_items)
        gathered_counts = self._gather_to_owner(local_counts, owner)
        decision = torch.empty(
            len(owner_items),
            dtype=torch.uint8,
            device=local_counts.device,
        )
        global_assignment_count = 0
        if self.composer_id == owner:
            assert gathered_counts is not None
            fleet_counts = torch.stack(gathered_counts).sum(dim=0)
            global_assignment_count = int(fleet_counts.sum().item())
            admitted = []
            threshold = int(
                self.runtimes[0].config.fold_min_global_assignments
            )
            max_staleness = int(
                self.runtimes[0].config.fold_max_staleness_steps
            )
            for position, item in enumerate(owner_items):
                runtime = self.runtimes[item.runtime_index]
                stale = (
                    max_staleness > 0
                    and completed_step
                    - int(runtime.last_fold_steps[item.expert_id])
                    >= max_staleness
                )
                admitted.append(
                    force
                    or threshold == 0
                    or int(fleet_counts[position]) >= threshold
                    or stale
                )
            decision.copy_(
                torch.tensor(admitted, dtype=torch.uint8, device=decision.device)
            )
        if self.world_size > 1:
            dist.broadcast(decision, src=owner, group=self.group)
        admitted_mask = [bool(value) for value in decision.cpu().tolist()]
        admitted_positions = [
            position for position, admitted in enumerate(admitted_mask) if admitted
        ]
        positions = torch.tensor(
            admitted_positions,
            dtype=torch.long,
            device=local_counts.device,
        )
        admitted_items = [owner_items[position] for position in admitted_positions]
        deferred_items = [
            item
            for admitted, item in zip(admitted_mask, owner_items, strict=True)
            if not admitted
        ]
        admitted_counts = None
        if self.composer_id == owner:
            assert gathered_counts is not None
            admitted_counts = [
                values.index_select(0, positions) for values in gathered_counts
            ]
        probe_wire_bytes = (
            int(local_counts.numel() * local_counts.element_size())
            if self.composer_id != owner
            else 0
        )
        return (
            admitted_items,
            deferred_items,
            admitted_counts,
            probe_wire_bytes,
            global_assignment_count,
        )

    @torch.no_grad()
    def _admit_all_owners_batched(
        self,
        due: list[_FoldItem],
        *,
        completed_step: int,
        force: bool,
    ) -> tuple[
        dict[int, list[_FoldItem]],
        dict[int, list[int]],
        list[_FoldItem],
        torch.Tensor,
        int,
        int,
    ]:
        """Admit every owner's cohort from one all_gather.

        The per-owner path gathers counts to each owner and broadcasts that
        owner's admission mask back, i.e. ``2 * world_size`` blocking
        collectives. Admission is a pure integer predicate over the fleet
        counts, ``last_fold_steps`` (advanced identically on every composer by
        the consensus-checked schedule), and replicated config, so publishing
        the counts once lets every composer derive the identical mask locally.
        """

        device = self.runtimes[0].state.device
        local_counts = self._pack_local_assignment_counts(due)
        # Portable all_gather contract: Gloo accepts only a flat 1-D input
        # and a flat 1-D output, which NCCL also accepts. Reshape after.
        fleet = torch.empty(
            self.world_size * len(due), dtype=torch.int64, device=device
        )
        dist.all_gather_into_tensor(
            fleet, local_counts.reshape(-1).contiguous(), group=self.group
        )
        fleet = fleet.view(self.world_size, len(due))
        totals = fleet.sum(dim=0).tolist()
        threshold = int(self.runtimes[0].config.fold_min_global_assignments)
        max_staleness = int(self.runtimes[0].config.fold_max_staleness_steps)
        committed: dict[int, list[_FoldItem]] = {}
        positions: dict[int, list[int]] = {}
        deferred: list[_FoldItem] = []
        probe_bytes = 0
        probe_assignments = 0
        for owner in range(self.world_size):
            candidates = [
                (index, item)
                for index, item in enumerate(due)
                if self._owner(item) == owner
            ]
            if not candidates:
                continue
            if owner != self.composer_id:
                probe_bytes += len(candidates) * local_counts.element_size()
            else:
                probe_assignments = sum(totals[index] for index, _item in candidates)
            admitted_items: list[_FoldItem] = []
            admitted_positions: list[int] = []
            for index, item in candidates:
                runtime = self.runtimes[item.runtime_index]
                stale = (
                    max_staleness > 0
                    and completed_step - int(runtime.last_fold_steps[item.expert_id])
                    >= max_staleness
                )
                if force or threshold == 0 or totals[index] >= threshold or stale:
                    admitted_items.append(item)
                    admitted_positions.append(index)
                else:
                    deferred.append(item)
            if admitted_items:
                committed[owner] = admitted_items
                positions[owner] = admitted_positions
        return committed, positions, deferred, fleet, probe_bytes, probe_assignments

    @torch.no_grad()
    def _gather_factor_rows_batched(
        self,
        items: list[_FoldItem],
        owner_slice: slice,
        owner_widths: list[int],
    ) -> tuple[list[torch.Tensor] | None, int, list[float]]:
        """Publish one wire-encoded factor cohort with a single collective.

        Every composer holds the identical committed item list, so the whole
        cohort is one equal-sized all_gather instead of ``world_size`` gathers
        rooted at different owners. HQ4 is blockwise and the packed factor
        width is an exact multiple of the block, so compressing the cohort in
        one call reproduces the per-owner rows bit for bit.
        """

        config = self.runtimes[0].config
        if config.factor_wire_semantics != "absolute":
            raise RuntimeError(
                "delta factor wire requires the async evidence path; the "
                "collective gather has no per-composer reference bookkeeping"
            )
        local_rows = self._pack_local_factor_rows(items)
        owner_count = owner_slice.stop - owner_slice.start
        per_owner_error: list[float] = []

        if config.factor_wire_format == "bf16":
            flat = torch.empty(
                self.world_size * local_rows.numel(),
                dtype=local_rows.dtype,
                device=local_rows.device,
            )
            dist.all_gather_into_tensor(
                flat, local_rows.reshape(-1).contiguous(), group=self.group
            )
            stacked = flat.view(self.world_size, *local_rows.shape)
            gathered = (
                [stacked[composer, owner_slice] for composer in range(self.world_size)]
                if owner_count
                else None
            )
            remote = len(items) - owner_count
            per_item = local_rows.shape[1] * local_rows.element_size()
            return gathered, int(remote * per_item), per_owner_error

        from mesh.runtime.compression.hq4 import hq_compress, hq_decompress

        block_size = int(config.factor_wire_block_size)
        corrected = local_rows.float()
        if config.factor_wire_error_feedback:
            corrected = corrected + self._factor_wire_residual_rows(items).float()
        compressed = hq_compress(
            corrected.reshape(-1, block_size),
            block_size,
            device=local_rows.device,
            bits=4,
            rotation_seed=int(config.factor_wire_rotation_seed),
            rotation_mode="triton" if local_rows.is_cuda else "fwht",
            return_on_device=True,
        )
        packed = compressed["packed_indices"].contiguous()
        norms = compressed["norms"].float().contiguous()
        local_reconstructed = hq_decompress(
            {
                "packed_indices": packed,
                "norms": norms,
                "bits": 4,
                "rotation_seed": int(config.factor_wire_rotation_seed),
                "d_model": block_size,
                "rotation_mode": "fwht",
            },
            local_rows.device,
        ).reshape_as(corrected)
        wire_error = corrected - local_reconstructed
        if config.factor_wire_error_feedback:
            self._store_factor_wire_residual_rows(items, wire_error)
        _debug_assert_finite(
            "factor_wire_hq4",
            corrected=corrected,
            reconstructed=local_reconstructed,
            residual=wire_error,
        )

        packed_flat = torch.empty(
            self.world_size * packed.numel(),
            dtype=packed.dtype,
            device=packed.device,
        )
        norms_flat = torch.empty(
            self.world_size * norms.numel(),
            dtype=norms.dtype,
            device=norms.device,
        )
        handles = [
            dist.all_gather_into_tensor(
                packed_flat,
                packed.reshape(-1).contiguous(),
                group=self.group,
                async_op=True,
            ),
            dist.all_gather_into_tensor(
                norms_flat,
                norms.reshape(-1).contiguous(),
                group=self.group,
                async_op=True,
            ),
        ]
        # Per-owner wire error norms for telemetry, one host sync for the fleet.
        rows_error = wire_error.reshape(len(items), -1).square().sum(dim=1)
        owner_error_sq = torch.zeros(self.world_size, dtype=torch.float64, device=local_rows.device)
        cursor = 0
        for owner, width in enumerate(owner_widths):
            if width:
                owner_error_sq[owner] = rows_error[cursor : cursor + width].sum()
            cursor += width
        per_owner_error = [value**0.5 for value in owner_error_sq.tolist()]
        for handle in handles:
            handle.wait()

        gathered_rows = None
        if owner_count:
            packed_rows = packed_flat.reshape(self.world_size, len(items), -1)
            norm_rows = norms_flat.reshape(self.world_size, len(items), -1)
            gathered_rows = [
                hq_decompress(
                    {
                        "packed_indices": packed_rows[composer, owner_slice]
                        .reshape(-1)
                        .contiguous(),
                        "norms": norm_rows[composer, owner_slice]
                        .reshape(-1)
                        .contiguous(),
                        "bits": 4,
                        "rotation_seed": int(config.factor_wire_rotation_seed),
                        "d_model": block_size,
                        "rotation_mode": "fwht",
                    },
                    local_rows.device,
                )
                .reshape(owner_count, self.factor_width)
                .to(local_rows.dtype)
                for composer in range(self.world_size)
            ]
        # Uplink accounting excludes the composer's own cohort, which never
        # leaves the node, and charges the 32-byte frame once per remote owner.
        per_item = (
            packed.numel() * packed.element_size()
            + norms.numel() * norms.element_size()
        ) // max(1, len(items))
        remote_owners = sum(
            1
            for owner, width in enumerate(owner_widths)
            if width and owner != self.composer_id
        )
        wire_bytes = int(
            (len(items) - owner_count) * per_item + 32 * remote_owners
        )
        return gathered_rows, wire_bytes, per_owner_error

    def _current_codes_and_alphas(
        self, items: list[_FoldItem]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read packed-source rows in layer batches while preserving item order."""
        device = self.runtimes[0].state.device
        matrix_numel = self.runtimes[0].inter * self.runtimes[0].d_in
        codes = torch.empty(
            len(items),
            self.matrix_count,
            matrix_numel,
            dtype=torch.int8,
            device=device,
        )
        alphas = torch.empty(
            len(items), self.alpha_count, dtype=torch.float32, device=device
        )
        for runtime_index, members in self._runtime_groups(items):
            runtime = self.runtimes[runtime_index]
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            local_ids = torch.tensor(
                [runtime.state.lid_of[item.expert_id] for _position, item in members],
                dtype=torch.long,
                device=device,
            )
            code_rows = torch.stack(
                tuple(
                    runtime.state.ternary_projection_rows(local_ids, projection).reshape(
                        len(members), -1
                    )
                    for projection in runtime.projection_names
                ),
                dim=1,
            )
            alpha_rows = torch.cat([
                getattr(runtime.state, "a_dn" if projection == "down" else f"a_{projection}")
                .index_select(0, local_ids).reshape(len(members), -1)
                for projection in runtime.projection_names
            ], dim=1).float()
            codes.index_copy_(0, positions, code_rows)
            alphas.index_copy_(0, positions, alpha_rows)
        return codes.reshape(-1), alphas.reshape(-1)

    def _macro_sample_positions(
        self,
        matrix_numel: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        cache_key = (int(matrix_numel), str(device))
        cached = self._macro_sample_indices.get(cache_key)
        if cached is not None:
            return cached
        count = min(
            int(matrix_numel),
            int(self.runtimes[0].config.macro_flip_audit_samples),
        )
        if count <= 0:
            result = torch.empty(0, dtype=torch.long, device=device)
        elif count == matrix_numel:
            result = torch.arange(matrix_numel, dtype=torch.long, device=device)
        else:
            # A coprime modular stride gives a deterministic sample without
            # allocating randperm(matrix_numel), which matters at prod widths.
            seed = int(self.runtimes[0].config.macro_flip_audit_seed)
            offset = seed % matrix_numel
            stride = max(1, (seed // max(1, matrix_numel)) % matrix_numel)
            while math.gcd(stride, matrix_numel) != 1:
                stride += 1
                if stride >= matrix_numel:
                    stride = 1
            result = (
                offset
                + torch.arange(count, dtype=torch.long, device=device) * stride
            ) % matrix_numel
        self._macro_sample_indices[cache_key] = result
        return result

    @torch.no_grad()
    def _update_macro_flip_audit(
        self,
        owner_items: list[_FoldItem],
        new_codes: torch.Tensor,
    ) -> dict[str, int]:
        config = self.runtimes[0].config
        lags = config.macro_flip_audit_lags
        metrics: dict[str, int] = {"sampled_rows": 0}
        for lag in lags:
            prefix = f"lag{lag}"
            metrics[f"{prefix}_observations"] = 0
            metrics[f"{prefix}_unique_flips"] = 0
            metrics[f"{prefix}_transitions"] = 0
            metrics[f"{prefix}_returns"] = 0
            metrics[f"{prefix}_reversals"] = 0
        if config.macro_flip_audit_samples <= 0 or not owner_items:
            return metrics

        matrix_numel = self.runtimes[0].inter * self.runtimes[0].d_in
        positions = self._macro_sample_positions(
            matrix_numel,
            device=new_codes.device,
        )
        if not positions.numel():
            return metrics
        sampled = (
            new_codes.reshape(len(owner_items), self.matrix_count, matrix_numel)
            .index_select(2, positions)
            .cpu()
        )
        max_lag = max(lags, default=0)
        metrics["sampled_rows"] = len(owner_items) * self.matrix_count
        for item_index, item in enumerate(owner_items):
            for matrix_offset in range(self.matrix_count):
                key = (item.runtime_index, item.expert_id, matrix_offset)
                current = sampled[item_index, matrix_offset].clone()
                history = self.macro_flip_history.setdefault(key, [])
                for lag in lags:
                    if len(history) < lag:
                        continue
                    states = [*history[-lag:], current]
                    start = states[0]
                    cumulative = torch.zeros_like(start, dtype=torch.int16)
                    last_direction = torch.zeros_like(start, dtype=torch.int8)
                    reversals = torch.zeros_like(start, dtype=torch.bool)
                    transitioned = torch.zeros_like(start, dtype=torch.bool)
                    for previous, following in zip(
                        states[:-1], states[1:], strict=True
                    ):
                        direction = (following - previous).sign().to(torch.int8)
                        changed = direction != 0
                        cumulative.add_(changed.to(cumulative.dtype))
                        reversals.logical_or_(
                            changed
                            & (last_direction != 0)
                            & (direction != last_direction)
                        )
                        transitioned.logical_or_(changed)
                        last_direction.copy_(
                            torch.where(changed, direction, last_direction)
                        )
                    prefix = f"lag{lag}"
                    metrics[f"{prefix}_observations"] += int(current.numel())
                    metrics[f"{prefix}_unique_flips"] += int(
                        (current != start).sum().item()
                    )
                    metrics[f"{prefix}_transitions"] += int(
                        cumulative.sum().item()
                    )
                    metrics[f"{prefix}_returns"] += int(
                        ((current == start) & transitioned).sum().item()
                    )
                    metrics[f"{prefix}_reversals"] += int(
                        reversals.sum().item()
                    )
                history.append(current)
                if len(history) > max_lag:
                    del history[:-max_lag]
        return metrics

    @staticmethod
    def _stable_rank(matrix: torch.Tensor, *, iterations: int = 4) -> float:
        frobenius_sq = matrix.float().square().sum()
        if float(frobenius_sq.item()) <= 1e-20:
            return 0.0
        work = matrix.float()
        vector = torch.ones(work.shape[1], dtype=work.dtype, device=work.device)
        vector.div_(vector.norm().clamp_min(1e-20))
        for _ in range(iterations):
            left = work @ vector
            left.div_(left.norm().clamp_min(1e-20))
            vector = work.transpose(0, 1) @ left
            vector.div_(vector.norm().clamp_min(1e-20))
        spectral_sq = (work @ vector).square().sum().clamp_min(1e-20)
        return float((frobenius_sq / spectral_sq).item())

    # T8 owner-side telemetry: bounded stash of per-fold factor-diversity
    # results, popped by the fold's stats consumer (async lane); the sync
    # driver leaves them for the next fold to evict.
    _FACTOR_DIVERSITY_STASH_MAX = 4096

    @torch.no_grad()
    def _note_factor_diversity(
        self,
        runtime: FederatedReLoRALayerRuntime,
        item: _FoldItem,
        factor_parts: tuple[torch.Tensor, ...],
        dense_ids: torch.Tensor,
        item_pre_anchored: torch.Tensor | None,
    ) -> None:
        try:
            from mesh.model.adapter_diversity import factor_stack_diversity

            keep = None
            if item_pre_anchored is not None:
                # A pre-reduced node row is a box MEAN of deltas, not any
                # learner's A: leave it out of the subspace statistics.
                keep = ~item_pre_anchored.index_select(0, dense_ids.to(item_pre_anchored.device))
            per_projection: dict[str, dict[str, float]] = {}
            for projection, a_stack in zip(runtime.projection_names, factor_parts[::2], strict=True):
                stack = a_stack if keep is None else a_stack[keep.to(a_stack.device)]
                per_projection[projection] = factor_stack_diversity(stack)
            stash = getattr(self, "_fold_factor_diversity", None)
            if stash is None:
                stash = self._fold_factor_diversity = {}
            while len(stash) >= self._FACTOR_DIVERSITY_STASH_MAX:
                stash.pop(next(iter(stash)))
            stash[(int(item.runtime_index), int(item.expert_id))] = per_projection
        except Exception:  # noqa: BLE001 - diagnostics only
            self._factor_diversity_failures = getattr(self, "_factor_diversity_failures", 0) + 1

    def pop_factor_diversity(self, runtime_index: int, expert_id: int) -> dict | None:
        stash = getattr(self, "_fold_factor_diversity", None)
        if not stash:
            return None
        return stash.pop((int(runtime_index), int(expert_id)), None)

    @torch.no_grad()
    def _settle_owner_factor_anchor(self, item, *, commit: bool) -> None:
        """Install or drop the anchor staged for one item by aggregation.

        Review review 3, blocker 3: anchor writeback must be part of the same
        transaction as the model commit. `commit=False` (non-finite fold
        skipped) leaves the PREVIOUS anchor in place, so the senders' rows
        stay unconsumed and their next delta still carries the mass.
        """
        staged = getattr(self, "_staged_owner_factor_anchors", None)
        staged_sparse = getattr(self, "_staged_sparse_owner_factor_anchors", None)
        anchor_key = (item.runtime_index, item.expert_id)
        if staged_sparse:
            s_updates = staged_sparse.pop(anchor_key, None)
            if s_updates is not None:
                if commit:
                    import collections as _collections

                    store = getattr(self, "sparse_owner_factor_anchors", None)
                    if store is None:
                        store = self.sparse_owner_factor_anchors = {}
                    lru = store.get(anchor_key)
                    if lru is None:
                        lru = store[anchor_key] = _collections.OrderedDict()
                    max_sparse = 256
                    for scid, srow in s_updates.items():
                        lru[int(scid)] = srow
                        lru.move_to_end(int(scid))
                    while len(lru) > max_sparse:
                        lru.popitem(last=False)
                else:
                    self._owner_anchor_rollbacks = (
                        getattr(self, "_owner_anchor_rollbacks", 0) + 1
                    )
        if not staged:
            return
        rows = staged.pop(anchor_key, None)
        if rows is None:
            return
        if commit:
            self.owner_factor_anchors[anchor_key] = rows
        else:
            self._owner_anchor_rollbacks = (
                getattr(self, "_owner_anchor_rollbacks", 0) + 1
            )

    def _aggregate_owner_deltas(
        self,
        owner_items: list[_FoldItem],
        gathered: list[torch.Tensor],
        gathered_counts: list[torch.Tensor] | torch.Tensor | None = None,
        participant_mask: torch.Tensor | None = None,
        *,
        collect_diagnostics: bool = True,
        pre_anchored_mask: torch.Tensor | None = None,
        row_multiplicity: torch.Tensor | None = None,
        row_sqrt_counts: torch.Tensor | None = None,
        contributor_ids: tuple[int, ...] | None = None,
    ) -> tuple[list[tuple[torch.Tensor, ...]], dict[str, float]]:
        if not owner_items:
            return [], {}
        sparse_mode = contributor_ids is not None
        slot_count = len(contributor_ids) if sparse_mode else self.world_size
        # Resolve once before materializing a fold. In-flight tail retries use
        # the already merged master snapshot, never a newly polled policy.
        economics = self.snapshot_fold_economics()
        fold_clip_counts = getattr(self, "fold_clip_counts", None)
        if fold_clip_counts is None:
            fold_clip_counts = self.fold_clip_counts = {}
        if row_sqrt_counts is not None:
            if row_sqrt_counts.shape != (slot_count, len(owner_items)):
                raise RuntimeError(
                    "federated ReLoRA row sqrt counts have the wrong shape"
                )
        # Fresh staging per aggregation: an earlier call that raised before
        # its caller could settle must not leak anchors into this fold.
        self._staged_owner_factor_anchors = {}
        self._staged_sparse_owner_factor_anchors = {}
        # Dense clients expanded at once per item (0 = whole cohort, the
        # legacy path). Resolved once per aggregation, never per item.
        client_chunk = self._owner_fold_client_chunk()
        client_rows = torch.stack(gathered).reshape(
            slot_count, len(owner_items), self.factor_width
        )
        # PERMISSIONLESS-HARDWARE RULE (gen fb15f008, step 231): NO
        # whole-payload fail-stop here. A single contributor's non-finite
        # row for a single expert executed a healthy 32-GPU fleet — while
        # the per-item quarantine below (drop the poisoned client for the
        # poisoned item, zero its merge weight, keep it out of the anchor
        # writeback) was already written and could never run because this
        # guard fired first. Detection/attribution lives in that loop.
        if gathered_counts is None:
            client_counts = torch.ones(
                slot_count,
                len(owner_items),
                dtype=torch.float64,
                device=client_rows.device,
            )
        else:
            # r37 A5: `gathered_counts` may be ONE tensor of shape
            # (slot_count, items) instead of a list of per-composer scalars.
            staged = (
                gathered_counts
                if isinstance(gathered_counts, torch.Tensor)
                else torch.stack(gathered_counts)
            )
            if int(staged.numel()) != slot_count * len(owner_items):
                raise RuntimeError(
                    "federated ReLoRA assignment counts have the wrong shape"
                )
            staged = staged.reshape(slot_count, len(owner_items))
            if bool((staged < 0).any()):
                raise RuntimeError("federated ReLoRA assignment counts must be non-negative")
            client_counts = staged.to(
                device=client_rows.device, dtype=torch.float64
            )
        if participant_mask is None:
            participating = torch.ones(
                slot_count,
                len(owner_items),
                dtype=torch.bool,
                device=client_rows.device,
            )
        else:
            if participant_mask.shape != (slot_count, len(owner_items)):
                raise RuntimeError(
                    "federated ReLoRA participant mask has the wrong shape"
                )
            participating = participant_mask.to(
                device=client_rows.device,
                dtype=torch.bool,
            )
        if bool((participating.sum(dim=0) == 0).any()):
            raise RuntimeError("federated ReLoRA merge has no participating client")
        client_counts = client_counts * participating
        if pre_anchored_mask is not None:
            if pre_anchored_mask.shape != (slot_count, len(owner_items)):
                raise RuntimeError(
                    "federated ReLoRA pre-anchored mask has the wrong shape"
                )
            pre_anchored_mask = pre_anchored_mask.to(
                device=client_rows.device, dtype=torch.bool
            )
        if row_multiplicity is not None:
            if row_multiplicity.shape != (slot_count, len(owner_items)):
                raise RuntimeError(
                    "federated ReLoRA row multiplicity has the wrong shape"
                )
            row_multiplicity = row_multiplicity.to(
                device=client_rows.device, dtype=torch.float64
            )
            if bool((row_multiplicity < 1).any() & participating.any()):
                # Multiplicity below one on a participating row would silently
                # shrink its vote; only >=1 (or exactly the default) is valid.
                if bool(((row_multiplicity < 1) & participating).any()):
                    raise RuntimeError(
                        "participating rows must carry multiplicity >= 1"
                    )
        deltas: list[tuple[torch.Tensor, ...]] = []
        stats = {
            "pair_cos_sum": 0.0,
            "pair_cos_count": 0.0,
            "mean_cos_sum": 0.0,
            "mean_cos_count": 0.0,
            "effective_rank_sum": 0.0,
            "effective_rank_count": 0.0,
            "cancellation_sum": 0.0,
            "cancellation_count": 0.0,
            "aggregate_stable_rank_sum": 0.0,
            "aggregate_stable_rank_count": 0.0,
            "merge_effective_clients_sum": 0.0,
            "merge_effective_clients_count": 0.0,
            "merge_assignment_count_sum": 0.0,
        }
        for item_index, item in enumerate(owner_items):
            runtime = self.runtimes[item.runtime_index]
            weighting = economics.get("merge_weighting", runtime.config.merge_weighting)
            clip_before = (self.robust_merge_clipped, self.robust_merge_considered)
            item_participating = participating[:, item_index]
            # A participant with non-finite factor rows must not reach the
            # anchor update or the weighted merge: one such contribution
            # poisoned the merged delta and killed the node. Drop exactly the
            # poisoned client(s) for exactly this item; zero their counts too,
            # since merge weights are computed from counts and a zeroed matrix
            # with live weight would dilute the surviving evidence.
            _row_finite = torch.isfinite(client_rows[:, item_index]).all(dim=1)
            if not bool(_row_finite.all()):
                _dropped = int((item_participating & ~_row_finite).sum().item())
                if _dropped:
                    self._nonfinite_evidence_drops = (
                        getattr(self, "_nonfinite_evidence_drops", 0) + _dropped
                    )
                    print(
                        "[federated-relora] dropped "
                        f"{_dropped} non-finite evidence row(s) for expert "
                        f"{item.expert_id} runtime {item.runtime_index}; "
                        f"total {self._nonfinite_evidence_drops}",
                        flush=True,
                    )
                item_participating = item_participating & _row_finite
                client_counts[:, item_index] = client_counts[
                    :, item_index
                ] * _row_finite.to(client_counts.dtype)
                if not bool(item_participating.any()):
                    # Every participating row poisoned. Raising here was
                    # itself a fleet-killer (audit A4): the deep-age
                    # quorum floor folds SINGLE-contributor cohorts, so
                    # one remote NaN row made "every row poisoned" true
                    # and executed the owner. The masked merge below
                    # yields a ZERO delta — a no-op fold that keeps the
                    # prior authoritative state, which is exactly the
                    # correct skip. Count it loudly instead of dying.
                    self._nonfinite_item_folds_skipped = (
                        getattr(self, "_nonfinite_item_folds_skipped", 0)
                        + 1
                    )
                    print(
                        "relora_all_rows_poisoned_fold_skipped="
                        + json.dumps(
                            {
                                "expert": int(item.expert_id),
                                "runtime": int(item.runtime_index),
                                "total": self._nonfinite_item_folds_skipped,
                            }
                        ),
                        flush=True,
                    )
            _dump = self._fold_dump_begin(item, runtime, item_participating)
            _dump_clip: list | None = [] if _dump is not None else None
            # Keep identity/anchor bookkeeping in global composer slots, but
            # never expand absent or quarantined rows into dense matrices.
            # Node pre-reduction leaves most of the 280 slots empty.
            dense_ids = item_participating.nonzero(as_tuple=True)[0]
            factor_parts = runtime.unpack_factor_rows(
                client_rows[:, item_index].index_select(0, dense_ids)
            )
            # Streaming fold (MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK
            # > 0): the cohort is NEVER expanded into n_dense x out x in
            # matrices here. `_merge_dense_clients_chunked` below builds the
            # products chunk by chunk from `factor_parts`/`anchor_parts`.
            # On the sealed 8b shape with 239 contributors the expansion
            # (products + anchor products + the telemetry concatenation)
            # was ~4 GB of fp32 transients per expert and OOM-killed every
            # owner at every fold on a 5090 with ~2 GB free.
            client_matrices = (
                [
                    torch.bmm(b.float(), a.float())
                    for a, b in zip(
                        factor_parts[::2], factor_parts[1::2], strict=True
                    )
                ]
                if client_chunk <= 0
                else None
            )
            anchor_parts: tuple[torch.Tensor, ...] | None = None
            anchor_key = (item.runtime_index, item.expert_id)
            item_pre_anchored = (
                pre_anchored_mask[:, item_index]
                if pre_anchored_mask is not None
                else None
            )
            if collect_diagnostics:
                # T8 (NEXT.md 5A, decentralized semantics): fleet diversity
                # of the learners' A factors for this fold (single call site;
                # mesh/model/adapter_diversity.py). Telemetry never kills an
                # owner: any failure is counted and skipped.
                self._note_factor_diversity(
                    runtime, item, factor_parts, dense_ids, item_pre_anchored
                )
            # anchor_reset rows staged by the admission path (review 4
            # residual): their subtraction must be a no-op THIS fold, but
            # the durable anchor is only rewritten by settle-on-commit.
            _reset_slots_map = getattr(
                self, "_pending_anchor_reset_slots", None
            )
            _reset_slots = (
                _reset_slots_map.pop(anchor_key, None)
                if _reset_slots_map
                else None
            )
            if _reset_slots:
                # An anchor_reset row carries its head's whole product (its
                # anchor subtracts nothing this fold): the fleet-term Muon
                # buffer for this key cold-starts rather than orthogonalize
                # that spike at full owner scale.
                self._fold_anchor_reset_keys.add(
                    (int(anchor_key[0]), int(anchor_key[1]))
                )
            _genesis_map = getattr(
                self, "_pending_genesis_anchor_rows", None
            )
            _genesis_rows = (
                _genesis_map.pop(anchor_key, None) if _genesis_map else None
            )
            if runtime.config.persistent_heads and sparse_mode:
                sparse_store = getattr(self, "sparse_owner_factor_anchors", None)
                stored_sparse = sparse_store.get(anchor_key) if sparse_store else None
                anchor_rows = torch.zeros(
                    slot_count,
                    self.factor_width,
                    dtype=client_rows.dtype,
                    device=client_rows.device,
                )
                has_any_anchor = False
                for s_idx, s_cid in enumerate(contributor_ids):
                    if (
                        item_pre_anchored is not None
                        and bool(item_pre_anchored[s_idx].item())
                    ) or (_reset_slots and int(s_cid) in _reset_slots):
                        continue
                    if _genesis_rows and int(s_cid) in _genesis_rows:
                        anchor_rows[s_idx] = _genesis_rows[int(s_cid)].to(
                            device=anchor_rows.device, dtype=anchor_rows.dtype
                        )
                        has_any_anchor = True
                    elif stored_sparse is not None and int(s_cid) in stored_sparse:
                        anchor_rows[s_idx] = stored_sparse[int(s_cid)].to(
                            device=anchor_rows.device, dtype=anchor_rows.dtype
                        )
                        has_any_anchor = True
                if has_any_anchor:
                    anchor_parts = runtime.unpack_factor_rows(
                        anchor_rows.index_select(0, dense_ids.to(anchor_rows.device))
                    )
                    if client_matrices is not None:
                        for client_matrix, anchor_a, anchor_b in zip(
                            client_matrices,
                            anchor_parts[::2],
                            anchor_parts[1::2],
                            strict=True,
                        ):
                            client_matrix.sub_(
                                torch.bmm(anchor_b.float(), anchor_a.float())
                            )
                anchor_update_mask = item_participating
                if item_pre_anchored is not None:
                    anchor_update_mask = item_participating & ~item_pre_anchored
                participant_ids = torch.nonzero(
                    anchor_update_mask,
                    as_tuple=True,
                )[0]
                staged_updates: dict[int, torch.Tensor] = {}
                for s_idx_t in participant_ids.tolist():
                    s_cid = int(contributor_ids[int(s_idx_t)])
                    staged_updates[s_cid] = (
                        client_rows[int(s_idx_t), item_index]
                        .detach()
                        .to(device="cpu", dtype=client_rows.dtype)
                        .clone()
                    )
                self._staged_sparse_owner_factor_anchors[anchor_key] = staged_updates
            elif runtime.config.persistent_heads:
                stored_anchor_rows = self.owner_factor_anchors.get(anchor_key)
                anchor_rows = stored_anchor_rows
                if stored_anchor_rows is None and _genesis_rows:
                    # First-ever consume for this key: no stored anchors,
                    # but genesis composers still need their synthesized
                    # rows SUBTRACTED (Review balanced review: without this,
                    # M(H_genesis) folds into the master -- zero_b masked
                    # it, anchored_balanced folds -1.21x the init product).
                    # A zero base with genesis slots filled is transactional
                    # local state; the durable bank stays untouched until
                    # settle-on-commit.
                    stored_anchor_rows = torch.zeros(
                        self.world_size,
                        self.factor_width,
                        dtype=client_rows.dtype,
                        device=(
                            client_rows.device
                            if self._owner_factor_anchor_device == "gpu"
                            else torch.device("cpu")
                        ),
                    )
                    anchor_rows = stored_anchor_rows
                if stored_anchor_rows is not None:
                    anchor_rows = stored_anchor_rows.to(
                        device=client_rows.device,
                        dtype=client_rows.dtype,
                        non_blocking=True,
                    )
                    if (
                        (
                            item_pre_anchored is not None
                            and bool(item_pre_anchored.any())
                        )
                        or _reset_slots
                        or _genesis_rows
                    ):
                        # Pre-reduced node rows are ALREADY deltas; zeroing
                        # their anchor slot makes the subtraction a no-op.
                        # anchor_reset slots likewise subtract nothing --
                        # on the LOCAL clone only. Genesis slots subtract
                        # the SYNTHESIZED row.
                        anchor_rows = anchor_rows.clone()
                        if item_pre_anchored is not None and bool(
                            item_pre_anchored.any()
                        ):
                            anchor_rows[item_pre_anchored] = 0.0
                        if _reset_slots:
                            for _rc in _reset_slots:
                                if 0 <= int(_rc) < anchor_rows.shape[0]:
                                    anchor_rows[int(_rc)] = 0.0
                        if _genesis_rows:
                            for _gc, _grow in _genesis_rows.items():
                                if 0 <= int(_gc) < anchor_rows.shape[0]:
                                    anchor_rows[int(_gc)] = _grow.to(
                                        device=anchor_rows.device,
                                        dtype=anchor_rows.dtype,
                                    )
                    anchor_parts = runtime.unpack_factor_rows(
                        anchor_rows.index_select(0, dense_ids.to(anchor_rows.device))
                    )
                    if client_matrices is not None:
                        for client_matrix, anchor_a, anchor_b in zip(
                            client_matrices,
                            anchor_parts[::2],
                            anchor_parts[1::2],
                            strict=True,
                        ):
                            client_matrix.sub_(
                                torch.bmm(anchor_b.float(), anchor_a.float())
                            )
                anchor_storage_device = (
                    client_rows.device
                    if self._owner_factor_anchor_device == "gpu"
                    else torch.device("cpu")
                )
                next_anchor_rows = (
                    stored_anchor_rows.detach().clone()
                    if stored_anchor_rows is not None
                    else torch.zeros(
                        self.world_size,
                        self.factor_width,
                        dtype=client_rows.dtype,
                        device=anchor_storage_device,
                    )
                )
                anchor_update_mask = item_participating
                if item_pre_anchored is not None:
                    # A node row is not any single composer's absolute; the
                    # anchor slot it sits on stays untouched (and is marked
                    # stale by the caller for individual-row validation).
                    anchor_update_mask = item_participating & ~item_pre_anchored
                participant_ids = torch.nonzero(
                    anchor_update_mask,
                    as_tuple=True,
                )[0]
                next_anchor_rows.index_copy_(
                    0,
                    participant_ids.to(next_anchor_rows.device),
                    client_rows[
                        participant_ids,
                        item_index,
                    ]
                    .detach()
                    .to(
                        device=next_anchor_rows.device,
                        dtype=next_anchor_rows.dtype,
                        # async only device-side: a D2H feeding a CPU
                        # index_copy_ is read before the copy lands
                        non_blocking=next_anchor_rows.is_cuda,
                    ),
                )
                # STAGED, not committed (Review review 3, blocker 3).
                # `_apply_owner_delta()` below can still reject this item
                # (non-finite merged update -> returns None, fold skipped,
                # master unchanged). Writing the anchor here consumed the
                # senders' contributions anyway: their next delta is taken
                # against the ADVANCED anchor, so the rejected window's mass
                # is silently lost forever (probed: retry of the healthy
                # restored row committed with delta_norm == 0.0). The caller
                # settles this per item after apply succeeds or fails.
                self._staged_owner_factor_anchors[anchor_key] = next_anchor_rows
            if client_matrices is not None:
                for client_matrix in client_matrices:
                    client_matrix.mul_(runtime.config.scale)
            if collect_diagnostics and client_matrices is not None:
              # DIAGNOSTICS-ONLY, OOM-SAFE (b005 owner deaths 2026-08-28):
              # this cat materializes n_clients x item_params purely for
              # cosine/Gram telemetry, and it SCALES WITH CONTRIBUTOR
              # COUNT — at 19+ learners it exceeded 5090 headroom and
              # killed the fold. Telemetry must never kill an owner:
              # on OOM, skip this item's diagnostics and count it.
              try:
                client_flat = torch.cat(
                    tuple(matrix.flatten(1) for matrix in client_matrices),
                    dim=1,
                )
                gram = client_flat @ client_flat.transpose(0, 1)
                norms = gram.diagonal().clamp_min(0.0).sqrt()
                denom = norms[:, None] * norms[None, :]
                valid = denom > 1e-20
                pair_mask = torch.triu(valid, diagonal=1)
                if bool(pair_mask.any()):
                    pair_cos = gram / denom.clamp_min(1e-20)
                    stats["pair_cos_sum"] += float(
                        pair_cos[pair_mask].sum().item()
                    )
                    stats["pair_cos_count"] += float(pair_mask.sum().item())

                mean_flat = client_flat.mean(dim=0)
                mean_norm = mean_flat.norm()
                mean_valid = norms > 1e-10
                if float(mean_norm.item()) > 1e-10 and bool(mean_valid.any()):
                    mean_cos = (client_flat @ mean_flat) / (
                        norms * mean_norm
                    ).clamp_min(1e-20)
                    stats["mean_cos_sum"] += float(
                        mean_cos[mean_valid].sum().item()
                    )
                    stats["mean_cos_count"] += float(mean_valid.sum().item())

                # For the positive-semidefinite client Gram matrix, the
                # spectral participation ratio is trace(G)^2 / ||G||_F^2.
                eigen_sum = gram.diagonal().clamp_min(0.0).sum()
                eigen_square_sum = gram.square().sum()
                if (
                    bool(torch.isfinite(eigen_sum))
                    and bool(torch.isfinite(eigen_square_sum))
                    and float(eigen_square_sum.item()) > 1e-20
                ):
                    effective_rank = eigen_sum.square() / eigen_square_sum
                    stats["effective_rank_sum"] += float(
                        effective_rank.item()
                    )
                    stats["effective_rank_count"] += 1.0
                    mean_client_norm = norms.mean()
                    if float(mean_client_norm.item()) > 1e-10:
                        stats["cancellation_sum"] += float(
                            (mean_norm / mean_client_norm).item()
                        )
                        stats["cancellation_count"] += 1.0
              except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                stats["diag_oom_skipped"] = (
                    stats.get("diag_oom_skipped", 0.0) + 1.0
                )

            counts = client_counts[:, item_index]
            if weighting == "uniform":
                raw_weights = item_participating.to(torch.float64)
                if row_multiplicity is not None:
                    # A pre-reduced node row is the mean of several composers'
                    # deltas: in a uniform merge it votes once per member,
                    # which reproduces the flat per-composer mean exactly.
                    raw_weights = raw_weights * row_multiplicity[:, item_index]
                merge_weights = (
                    raw_weights / raw_weights.sum().clamp_min(1.0)
                ).float()
            else:
                if weighting == "sqrt_assignment":
                    raw_weights = counts.sqrt()
                    if row_sqrt_counts is not None:
                        # BOX ROWS (Review round 6 #4): a box row weighs the SUM
                        # of its members' sqrt counts -- what their identical
                        # flat rows would have weighed -- not sqrt(sum).
                        _sq = row_sqrt_counts[:, item_index].to(
                            device=raw_weights.device, dtype=torch.float64
                        )
                        raw_weights = torch.where(
                            _sq > 0,
                            _sq * item_participating.to(torch.float64),
                            raw_weights,
                        )
                else:
                    raw_weights = counts
                weight_sum = raw_weights.sum()
                if float(weight_sum.item()) <= 0.0:
                    fallback = item_participating.to(torch.float64)
                    merge_weights = (
                        fallback / fallback.sum().clamp_min(1.0)
                    ).float()
                else:
                    merge_weights = (raw_weights / weight_sum).float()
            # Thin-cohort coverage (MESH_FEDERATED_RELORA_FOLD_REF_ROWS / the
            # fold_coverage control; see _fold_ref_rows_env): the fleet term
            # is scaled by min(1, effective_rows / ref), effective_rows =
            # 1 / (largest normalized merge weight), so no row lands more
            # than 1/ref of its adapter (n equal rows: n / ref). Off (ref 0):
            # no host read, nothing below changes.
            fold_ref_rows = int(
                economics.get("fold_ref_rows", getattr(self, "_fold_ref_rows", 0))
            )
            coverage = 1.0
            coverage_meta: dict | None = None
            if fold_ref_rows > 0:
                _w = merge_weights.detach().to(device="cpu", dtype=torch.float64)
                fold_rows = int((_w > 0).sum().item())
                _positive = _w[_w > 0]
                if _positive.numel() == 0:
                    effective_rows = 0.0
                elif bool((_positive == _positive[0]).all()):
                    # equal weights (identical raw weights normalize to the
                    # identical fp32 value): exactly the row count, so a full
                    # equal cohort is exactly coverage 1 (1/(1/n) in fp32
                    # need not be n)
                    effective_rows = float(fold_rows)
                else:
                    effective_rows = 1.0 / float(_positive.max().item())
                coverage = min(1.0, effective_rows / fold_ref_rows)
                coverage_meta = {
                    "fleet_coverage": coverage,
                    "fold_rows": fold_rows,
                    "fold_effective_rows": effective_rows,
                    "fold_ref_rows": fold_ref_rows,
                }
            _ug = getattr(self, "update_guards", None)
            _ug_merged = None
            if _ug is not None:
                merge_weights, client_matrices, _ug_merged, _ug_stats = _ug.screen_and_adjust_expert_matrices(
                    item_key=(int(item.runtime_index), int(item.expert_id)),
                    dense_ids=dense_ids,
                    client_matrices=client_matrices,
                    factor_parts=factor_parts,
                    anchor_parts=anchor_parts,
                    runtime=runtime,
                    merge_weights=merge_weights,
                )
            _clip_multiplicity = None
            if self._robust_merge_mode == "norm_clip":
                # BOX ROWS (WP11; Review round 7): a box row is its members'
                # identical rows, so the median and the minimum-client check
                # see the EXPANDED cohort (multiplicity from the admission);
                # pre-anchored node rows keep counting once, as before.
                if row_multiplicity is not None:
                    _clip_multiplicity = row_multiplicity[:, item_index].index_select(
                        0, dense_ids
                    )
                    if item_pre_anchored is not None:
                        _clip_multiplicity = torch.where(
                            item_pre_anchored.index_select(0, dense_ids),
                            torch.ones_like(_clip_multiplicity),
                            _clip_multiplicity,
                        )
                if client_matrices is not None:
                    _scales = self._clip_client_influence(
                        client_matrices,
                        torch.ones(dense_ids.numel(), dtype=torch.bool, device=dense_ids.device),
                        multiplicity=_clip_multiplicity,
                        multiplier=economics.get("norm_clip_multiplier"),
                    )
                    if _dump_clip is not None:
                        _dump_clip.extend(_scales)
            stats["merge_effective_clients_sum"] += float(
                merge_weights.square().sum().clamp_min(1e-20).reciprocal().item()
            )
            stats["merge_effective_clients_count"] += 1.0
            stats["merge_assignment_count_sum"] += float(counts.sum().item())
            owner_client_matrices: tuple[torch.Tensor, ...] | None = None
            if _ug_merged is not None:
                merged_matrices = _ug_merged
            elif client_matrices is not None:
                merged_matrices = tuple(
                    (matrix * merge_weights.index_select(0, dense_ids)[:, None, None]).sum(dim=0)
                    for matrix in client_matrices
                )
            else:
                # The control variate needs the owner's OWN (clipped, scaled)
                # product, which the streaming merge would otherwise discard
                # with its chunk: ask for that one dense slot up front.
                _owner_dense_slot = None
                if runtime.config.merge_rule == "owner_full_control_variate":
                    _cv_owner = self._owner(item)
                    _cv_retiring = getattr(self, "_retiring_owner_composer", None)
                    if _cv_retiring is not None:
                        _cv_owner = int(_cv_retiring)
                    if sparse_mode:
                        _cv_slot = (
                            contributor_ids.index(int(_cv_owner))
                            if int(_cv_owner) in contributor_ids
                            else None
                        )
                    else:
                        _cv_slot = int(_cv_owner)
                    if _cv_slot is not None and bool(item_participating[_cv_slot]):
                        _owner_dense_slot = int(
                            (dense_ids == _cv_slot).nonzero(as_tuple=True)[0].item()
                        )
                merged_matrices, owner_client_matrices = (
                    self._merge_dense_clients_chunked(
                        runtime,
                        factor_parts,
                        anchor_parts,
                        merge_weights.index_select(0, dense_ids),
                        chunk=client_chunk,
                        stats=stats,
                        collect_diagnostics=collect_diagnostics,
                        clip_multiplicity=_clip_multiplicity,
                        clip_multiplier=economics.get("norm_clip_multiplier"),
                        owner_dense=_owner_dense_slot,
                        clip_scales_out=_dump_clip,
                    )
                )
            if _dump is not None:
                # clip_scales: one (n_dense,) factor per projection, None =
                # bypassed; [] = norm clip off. fleet_mean: the weighted merge
                # of scale * (B A - B0 A0) * clip, before any fold-balance term.
                self._fold_dump_record(
                    anchor_key,
                    factor_names=list(runtime.factor_names),
                    client_rows=client_rows[:, item_index].index_select(0, dense_ids),
                    factor_parts=factor_parts,
                    anchor_parts=anchor_parts,
                    dense_ids=dense_ids,
                    participating=item_participating,
                    pre_anchored=item_pre_anchored,
                    assignment_counts=counts,
                    row_multiplicity=None if row_multiplicity is None else row_multiplicity[:, item_index],
                    row_sqrt_counts=None if row_sqrt_counts is None else row_sqrt_counts[:, item_index],
                    merge_weighting=weighting,
                    merge_weights=merge_weights,
                    dense_merge_weights=merge_weights.index_select(0, dense_ids),
                    robust_merge_mode=self._robust_merge_mode,
                    robust_merge_multiplier=(
                        self._robust_merge_multiplier
                        if economics.get("norm_clip_multiplier") is None
                        else economics.get("norm_clip_multiplier")
                    ),
                    robust_merge_min_clients=self._robust_merge_min_clients,
                    clip_multiplicity=_clip_multiplicity,
                    clip_scales=_dump_clip,
                    adapter_product_scale=float(runtime.config.scale),
                    economics=dict(economics),
                    fleet_mean=merged_matrices,
                )
                if coverage_meta is not None:
                    # the thin-cohort scale on the fleet term; fleet_mean
                    # above is before it (knob off: the legacy record)
                    self._fold_dump_record(
                        anchor_key, fleet_coverage=coverage, fold_coverage=coverage_meta
                    )
            if runtime.config.merge_rule == "owner_full_control_variate":
                owner_rank = self._owner(item)
                retiring_owner = getattr(self, "_retiring_owner_composer", None)
                if retiring_owner is not None:
                    owner_rank = int(retiring_owner)
                if sparse_mode:
                    owner_slot = (
                        contributor_ids.index(int(owner_rank))
                        if int(owner_rank) in contributor_ids
                        else None
                    )
                else:
                    owner_slot = int(owner_rank)
                if owner_slot is None or not bool(item_participating[owner_slot]):
                    # Gen 587530b3 (step 235): the control variate is
                    # undefined without the owner's row — but raising here
                    # executed a healthy fleet over one absent/quarantined
                    # owner contribution (reachable via the deep-age
                    # quorum floor AND the non-finite quarantine). The
                    # sound outcome is the established zero-delta skip:
                    # prior authoritative state stands, and the owner's
                    # evidence rides the next cohort.
                    self._owner_absent_folds_skipped = (
                        getattr(self, "_owner_absent_folds_skipped", 0) + 1
                    )
                    print(
                        "relora_owner_absent_fold_skipped="
                        + json.dumps(
                            {
                                "expert": int(item.expert_id),
                                "runtime": int(item.runtime_index),
                                "total": self._owner_absent_folds_skipped,
                            }
                        ),
                        flush=True,
                    )
                    merged_matrices = tuple(
                        torch.zeros_like(merged) for merged in merged_matrices
                    )
                    # A skipped fold must not step the fleet momentum buffer.
                    # It still settles the staged anchors, the anchor_reset
                    # row's included, so that row's product never enters a
                    # later fold: no cold start is owed.
                    self._fold_balance_pending[(int(item.runtime_index), int(item.expert_id))] = None
                    self._fold_anchor_reset_keys.discard(
                        (int(item.runtime_index), int(item.expert_id))
                    )
                    self.discard_fold_dump(anchor_key)
                else:
                    correction_scale = float(
                        economics.get("fleet_correction_scale", runtime.config.fleet_correction_scale)
                    )
                    owner_coefficient = economics.get(
                        "owner_subtraction_coefficient",
                        runtime.config.owner_subtraction_coefficient,
                    )
                    if getattr(runtime, "owner_full_step_disabled", False) and (
                        owner_coefficient is None or float(owner_coefficient) != 0.0
                    ):
                        # Pure-ReLoRA owner: no full-rank step for the owner
                        # subtraction to control; a live fold_balance
                        # owner_coefficient would cancel the owner's own row
                        # out of the mean. Pinned to 0 (sealed validation too).
                        if not getattr(self, "_pure_owner_coefficient_pinned_logged", False):
                            self._pure_owner_coefficient_pinned_logged = True
                            print(
                                "relora_owner_full_step_disabled_owner_coefficient_pinned="
                                + json.dumps({"requested": owner_coefficient}),
                                flush=True,
                            )
                        owner_coefficient = 0.0
                    fleet_optimizer = economics.get(
                        "fleet_update_optimizer", runtime.config.fleet_update_optimizer
                    )
                    owner_dense = int((dense_ids == owner_slot).nonzero(as_tuple=True)[0].item())
                    owner_products = (
                        tuple(matrix[owner_dense] for matrix in client_matrices)
                        if client_matrices is not None
                        else owner_client_matrices
                    )
                    if owner_products is None:
                        raise RuntimeError(
                            "federated ReLoRA streaming merge lost the owner product"
                        )
                    key = (int(item.runtime_index), int(item.expert_id))
                    if _dump is not None:
                        self._fold_dump_record(
                            key,
                            owner_rank=int(owner_rank),
                            owner_dense=owner_dense,
                            owner_products=owner_products,
                            fleet_correction_scale=correction_scale,
                            owner_subtraction_coefficient=owner_coefficient,
                            fleet_update_optimizer=fleet_optimizer,
                        )
                    use_muon = fleet_optimizer == "muon"
                    cold_start = key in self._fold_anchor_reset_keys
                    if use_muon and runtime.config.outer_momentum != 0.0:
                        # outer momentum is a sealed-config choice; the live
                        # control cannot stack a second buffer on it
                        use_muon = False
                        self._note_fold_balance_muon_ignored(runtime)
                    if not use_muon:
                        # A linear fold ends any Muon run for this key (a later
                        # switch back starts cold); the apply drops the buffer
                        # inside the fold transaction.
                        self._fold_balance_pending[key] = {"drop_state": True}
                    self._fold_anchor_reset_keys.discard(key)
                    # Thin-cohort coverage scales the WHOLE correction (the
                    # fleet term and the owner subtraction alike): a thin
                    # estimate of fleet - c * owner shrinks toward zero, and
                    # an owner-only cohort under the tied c = 1 formula stays
                    # an exact zero correction.
                    if use_muon:
                        # The fleet mean goes to _apply_owner_delta unscaled;
                        # the owner subtraction rides beside it so the polar
                        # factor sees the fleet term alone. Unset coefficient
                        # = the design's 1x control variate.
                        coefficient = 1.0 if owner_coefficient is None else float(owner_coefficient)
                        self._fold_balance_pending[key] = {
                            "cold_start": cold_start,
                            "owner_terms": (
                                None
                                if coefficient == 0.0
                                else tuple(
                                    owner_product.float() * coefficient
                                    if coverage == 1.0
                                    else owner_product.float() * coefficient * coverage
                                    for owner_product in owner_products
                                )
                            ),
                            "reference": "owner_movement",
                            "balance": float(
                                economics.get("fleet_muon_balance", runtime.config.fleet_muon_balance)
                            ),
                            "owner_coefficient": coefficient,
                        }
                        merged_matrices = tuple(merged.float() for merged in merged_matrices)
                    elif owner_coefficient is None:
                        # Legacy: one scale on both terms, byte-for-byte.
                        self._fold_term_norms[key] = (
                            correction_scale * _matrices_norm(merged_matrices),
                            correction_scale * _matrices_norm(owner_products),
                        )
                        merged_matrices = tuple(
                            (merged - owner_product).mul_(correction_scale)
                            for merged, owner_product in zip(
                                merged_matrices, owner_products, strict=True
                            )
                        )
                    else:
                        coefficient = float(owner_coefficient)
                        self._fold_term_norms[key] = (
                            correction_scale * _matrices_norm(merged_matrices),
                            coefficient * _matrices_norm(owner_products),
                        )
                        merged_matrices = tuple(
                            merged.mul(correction_scale).sub_(owner_product, alpha=coefficient)
                            for merged, owner_product in zip(
                                merged_matrices, owner_products, strict=True
                            )
                        )
                    if coverage_meta is not None:
                        self._fold_balance_pending[key]["coverage_meta"] = coverage_meta
                        if use_muon:
                            self._fold_balance_pending[key]["coverage"] = coverage
                        elif coverage != 1.0:
                            fleet_norm, owner_norm = self._fold_term_norms[key]
                            self._fold_term_norms[key] = (
                                coverage * fleet_norm, coverage * owner_norm,
                            )
                            merged_matrices = tuple(
                                merged.mul_(coverage) for merged in merged_matrices
                            )
            elif runtime.config.merge_rule == "fleet_average":
                # The owner is one more learner that hosts the masters: the
                # fold applies the (scaled) fleet mean, or a Muon step on it
                # sized in learning-rate units.
                key = (int(item.runtime_index), int(item.expert_id))
                fleet_scale = float(
                    economics.get("fleet_correction_scale", runtime.config.fleet_correction_scale)
                )
                use_muon = (
                    economics.get("fleet_update_optimizer", runtime.config.fleet_update_optimizer)
                    == "muon"
                )
                if use_muon and runtime.config.outer_momentum != 0.0:
                    use_muon = False
                    self._note_fold_balance_muon_ignored(runtime)
                cold_start = key in self._fold_anchor_reset_keys
                self._fold_anchor_reset_keys.discard(key)
                if use_muon:
                    self._fold_balance_pending[key] = {
                        "cold_start": cold_start,
                        "owner_terms": None,
                        "reference": "rms",
                        "rms": float(runtime.config.fleet_muon_rms) * fleet_scale,
                        "owner_coefficient": 0.0,
                    }
                    merged_matrices = tuple(merged.float() for merged in merged_matrices)
                else:
                    self._fold_balance_pending[key] = {"drop_state": True}
                    if fleet_scale != 1.0:
                        merged_matrices = tuple(
                            merged.mul(fleet_scale) for merged in merged_matrices
                        )
                    if coverage != 1.0:
                        # thin-cohort coverage (see the control-variate branch)
                        merged_matrices = tuple(
                            merged.mul(coverage) for merged in merged_matrices
                        )
                if coverage_meta is not None:
                    if coverage_meta["fold_rows"] == 0:
                        # Every row quarantined: no evidence, so no fleet
                        # state moves either (the owner-absent skip's rule):
                        # the Muon buffer neither decays nor counts a fold.
                        self._fold_balance_pending[key] = None
                        merged_matrices = tuple(
                            torch.zeros_like(merged, dtype=torch.float32)
                            for merged in merged_matrices
                        )
                    else:
                        self._fold_balance_pending[key]["coverage_meta"] = coverage_meta
                        if use_muon:
                            self._fold_balance_pending[key]["coverage"] = coverage
            if _dump is not None:
                # What the merge hands `_apply_owner_delta` (the fleet mean
                # itself under fleet_update_optimizer=muon).
                self._fold_dump_record(anchor_key, merge_output=merged_matrices)
            if collect_diagnostics:
                for matrix in merged_matrices:
                    stable_rank = self._stable_rank(matrix)
                    if stable_rank > 0.0:
                        stats["aggregate_stable_rank_sum"] += stable_rank
                        stats["aggregate_stable_rank_count"] += 1.0
            deltas.append(merged_matrices)
            # THIS item's clip rate (a multi-item aggregate must not share one pair).
            fold_clip_counts[(item.runtime_index, item.expert_id)] = (
                self.robust_merge_clipped - clip_before[0], self.robust_merge_considered - clip_before[1])
        return deltas, stats

    @staticmethod
    def _owner_fold_client_chunk() -> int:
        """Dense clients the owner fold expands at once (0 = whole cohort).

        MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK, default 32. The
        unchunked path materializes, per expert, every contributing client's
        full fp32 projection matrices (n_dense x out x in), the same-shaped
        anchor products and a concatenated copy for the merge telemetry. At
        n_dense = 239 on the sealed 8b shape (up 2304x384, down 384x2304)
        that is ~1.7 + 0.8 + 1.7 GB of transients per expert on a 5090 that
        has ~2 GB free at fold time: `Tried to allocate 808.00 MiB` at the
        anchor bmm, every owner, every fold. With a chunk the transients are
        O(chunk x out x in) and the result is the same merge.
        """
        raw = os.environ.get(
            "MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", "32"
        )
        try:
            value = int(str(raw).strip() or "32")
        except ValueError as exc:
            raise ValueError(
                "MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK must be an integer"
            ) from exc
        return max(0, value)

    @torch.no_grad()
    def _merge_dense_clients_chunked(
        self,
        runtime: FederatedReLoRALayerRuntime,
        factor_parts: tuple[torch.Tensor, ...],
        anchor_parts: tuple[torch.Tensor, ...] | None,
        dense_weights: torch.Tensor,
        *,
        chunk: int,
        stats: dict[str, float],
        collect_diagnostics: bool,
        clip_multiplicity: torch.Tensor | None,
        clip_multiplier: float | None,
        owner_dense: int | None,
        clip_scales_out: list | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None]:
        """Weighted merge of one item's dense clients, `chunk` clients at a time.

        Client by client this is the unchunked arithmetic, in the same order:
        ``(B @ A - anchor_B @ anchor_A) * scale``, times the norm-clip factor,
        times the merge weight, summed over clients into ONE (out x in)
        accumulator per projection (fp64, cast to fp32 once at the end). Only
        `chunk` clients are ever expanded to dense matrices.

        The norm clip needs every client's norm before it can scale anyone
        (median over the multiplicity-expanded cohort), and the merge
        telemetry needs the client Gram matrix: pass 1 streams the products
        once to collect the per-client norms (scalars), the client Gram
        (n_dense x n_dense, accumulated block by block from chunk pairs) and
        the mean-vector sums; pass 2 streams them again to apply clip
        factors and weights, take the owner's own product for the control
        variate and dot each client against the mean vector. Neither pass
        holds more than two chunks of products. The clip factors and
        counters come from the same `_clip_client_scales` as the unchunked
        path, so the clip decisions are identical.

        Returns the merged matrices and, when `owner_dense` is given, that
        client's clipped, scaled products (the control-variate subtrahend).
        """
        if chunk <= 0:
            raise ValueError("streaming owner merge needs a positive chunk")
        n_dense = int(factor_parts[0].shape[0])
        n_projections = len(factor_parts) // 2
        adapter_scale = runtime.config.scale
        device = factor_parts[0].device
        # (out, in) per projection from the factor shapes: B is (n, out, r),
        # A is (n, r, in). Fixed up front so an empty cohort (every row
        # quarantined) still yields the zero delta the unchunked path does.
        shapes = [
            (int(factor_parts[2 * p + 1].shape[1]), int(factor_parts[2 * p].shape[2]))
            for p in range(n_projections)
        ]
        bounds = [
            (start, min(start + chunk, n_dense))
            for start in range(0, n_dense, chunk)
        ]

        def _products(start: int, end: int) -> list[torch.Tensor]:
            built: list[torch.Tensor] = []
            for p in range(n_projections):
                a = factor_parts[2 * p][start:end]
                b = factor_parts[2 * p + 1][start:end]
                product = torch.bmm(b.float(), a.float())
                if anchor_parts is not None:
                    product.sub_(
                        torch.bmm(
                            anchor_parts[2 * p + 1][start:end].float(),
                            anchor_parts[2 * p][start:end].float(),
                        )
                    )
                product.mul_(adapter_scale)
                built.append(product)
            return built

        norm_clip = self._robust_merge_mode == "norm_clip"
        clip_norms = (
            [
                torch.empty(n_dense, dtype=torch.float32, device=device)
                for _ in range(n_projections)
            ]
            if norm_clip
            else None
        )
        # Telemetry state (DIAGNOSTICS-ONLY, OOM-SAFE as before: on OOM the
        # item's diagnostics are dropped and counted, never the merge).
        diagnostics = bool(collect_diagnostics) and n_dense > 0
        gram: torch.Tensor | None = None
        mean_parts: list[torch.Tensor] | None = None
        if diagnostics:
            gram = torch.zeros(
                n_dense, n_dense, dtype=torch.float32, device=device
            )
            mean_parts = [
                torch.zeros(shape, dtype=torch.float32, device=device)
                for shape in shapes
            ]
        # ---- pass 1: per-client norms, client Gram, mean-vector sums ----
        if clip_norms is not None or diagnostics:
            for chunk_index, (start, end) in enumerate(bounds):
                products = _products(start, end)
                if clip_norms is not None:
                    for p, product in enumerate(products):
                        clip_norms[p][start:end] = product.reshape(
                            product.shape[0], -1
                        ).norm(dim=1)
                if diagnostics and gram is not None and mean_parts is not None:
                    try:
                        flats = [product.flatten(1) for product in products]
                        for p, product in enumerate(products):
                            mean_parts[p].add_(product.sum(dim=0))
                        block = flats[0] @ flats[0].transpose(0, 1)
                        for flat in flats[1:]:
                            block.addmm_(flat, flat.transpose(0, 1))
                        gram[start:end, start:end] = block
                        for start_j, end_j in bounds[chunk_index + 1 :]:
                            others = _products(start_j, end_j)
                            block = flats[0] @ others[0].flatten(1).transpose(0, 1)
                            for flat, other in zip(
                                flats[1:], others[1:], strict=True
                            ):
                                block.addmm_(flat, other.flatten(1).transpose(0, 1))
                            gram[start:end, start_j:end_j] = block
                            gram[start_j:end_j, start:end] = block.transpose(0, 1)
                            del others
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        diagnostics = False
                        gram = None
                        mean_parts = None
                        stats["diag_oom_skipped"] = (
                            stats.get("diag_oom_skipped", 0.0) + 1.0
                        )
                del products
        norms: torch.Tensor | None = None
        mean_norm: torch.Tensor | None = None
        mean_valid: torch.Tensor | None = None
        mean_cos_active = False
        if diagnostics and gram is not None and mean_parts is not None:
            norms = gram.diagonal().clamp_min(0.0).sqrt()
            denom = norms[:, None] * norms[None, :]
            valid = denom > 1e-20
            pair_mask = torch.triu(valid, diagonal=1)
            if bool(pair_mask.any()):
                pair_cos = gram / denom.clamp_min(1e-20)
                stats["pair_cos_sum"] += float(pair_cos[pair_mask].sum().item())
                stats["pair_cos_count"] += float(pair_mask.sum().item())
            for mean_part in mean_parts:
                mean_part.div_(float(n_dense))
            mean_norm = torch.stack(
                [mean_part.norm() for mean_part in mean_parts]
            ).norm()
            mean_valid = norms > 1e-10
            mean_cos_active = float(mean_norm.item()) > 1e-10 and bool(
                mean_valid.any()
            )
            # For the positive-semidefinite client Gram matrix, the
            # spectral participation ratio is trace(G)^2 / ||G||_F^2.
            eigen_sum = gram.diagonal().clamp_min(0.0).sum()
            eigen_square_sum = gram.square().sum()
            if (
                bool(torch.isfinite(eigen_sum))
                and bool(torch.isfinite(eigen_square_sum))
                and float(eigen_square_sum.item()) > 1e-20
            ):
                effective_rank = eigen_sum.square() / eigen_square_sum
                stats["effective_rank_sum"] += float(effective_rank.item())
                stats["effective_rank_count"] += 1.0
                mean_client_norm = norms.mean()
                if float(mean_client_norm.item()) > 1e-10:
                    stats["cancellation_sum"] += float(
                        (mean_norm / mean_client_norm).item()
                    )
                    stats["cancellation_count"] += 1.0
        clip_scales: list[torch.Tensor | None] | None = None
        if clip_norms is not None:
            clip_scales = self._clip_client_scales(
                clip_norms,
                torch.ones(n_dense, dtype=torch.bool, device=device),
                multiplicity=clip_multiplicity,
                multiplier=clip_multiplier,
            )
            if clip_scales_out is not None:
                clip_scales_out.extend(clip_scales)
        # ---- pass 2: clip, weight, accumulate; owner product; mean dots ----
        accumulators = [
            torch.zeros(shape, dtype=torch.float64, device=device)
            for shape in shapes
        ]
        owner_products: list[torch.Tensor | None] | None = (
            [None] * n_projections if owner_dense is not None else None
        )
        mean_dots = (
            torch.zeros(n_dense, dtype=torch.float32, device=device)
            if mean_cos_active and mean_parts is not None
            else None
        )
        for start, end in bounds:
            products = _products(start, end)
            if mean_dots is not None and mean_parts is not None:
                for product, mean_part in zip(products, mean_parts, strict=True):
                    mean_dots[start:end] += product.flatten(1) @ mean_part.flatten()
            weights = dense_weights[start:end].to(
                device=device, dtype=torch.float32
            )[:, None, None]
            for p, product in enumerate(products):
                if clip_scales is not None and clip_scales[p] is not None:
                    product.mul_(clip_scales[p][start:end, None, None])
                if (
                    owner_products is not None
                    and owner_dense is not None
                    and start <= owner_dense < end
                ):
                    owner_products[p] = product[owner_dense - start].clone()
                accumulators[p].add_((product * weights).sum(dim=0))
            del products
        if mean_dots is not None and norms is not None and mean_norm is not None:
            mean_cos = mean_dots / (norms * mean_norm).clamp_min(1e-20)
            stats["mean_cos_sum"] += float(mean_cos[mean_valid].sum().item())
            stats["mean_cos_count"] += float(mean_valid.sum().item())
        merged = tuple(
            accumulator.to(torch.float32) for accumulator in accumulators
        )
        if owner_products is None:
            return merged, None
        if any(product is None for product in owner_products):
            raise RuntimeError(
                "federated ReLoRA streaming merge: owner slot outside the cohort"
            )
        return merged, tuple(owner_products)  # type: ignore[arg-type]

    @torch.no_grad()
    def _clip_client_scales(
        self,
        client_norms: list[torch.Tensor],
        participating: torch.Tensor,
        multiplicity: torch.Tensor | None = None,
        multiplier: float | None = None,
    ) -> list[torch.Tensor | None]:
        """Norm-clip factors per projection from the per-client Frobenius norms.

        One entry per projection: a (n_clients,) factor in (0, 1] to multiply
        each client's matrix by, or None when that projection is bypassed
        (undersized cohort, non-finite/zero median). Owns the clip counters;
        `_clip_client_influence` (whole-cohort matrices) and the streaming
        merge (norms gathered chunk by chunk) both decide through here.
        """
        # ``multiplicity`` (WP11): how many contributors each transmitted row
        # stands for (a box row = its members, each holding the box norm); the
        # median and the minimum-client bar are taken over that expanded
        # cohort, exactly what the members' identical flat rows would give.
        if multiplicity is None:
            counts = torch.ones(
                participating.shape[0], dtype=torch.long, device=participating.device
            )
        else:
            counts = (
                multiplicity.to(device=participating.device, dtype=torch.float64)
                .round()
                .long()
                .clamp_min(1)
            )
        active = int((counts * participating.to(counts.dtype)).sum().item())
        if active < self._robust_merge_min_clients:
            self.robust_merge_bypass_undersized = getattr(self, "robust_merge_bypass_undersized", 0) + len(client_norms)
            return [None] * len(client_norms)
        scales: list[torch.Tensor | None] = []
        for norms in client_norms:
            median = torch.repeat_interleave(
                norms[participating], counts[participating]
            ).median()
            limit = median * (self._robust_merge_multiplier if multiplier is None else multiplier)
            if not bool(torch.isfinite(limit)) or float(limit.item()) <= 0.0:
                self.robust_merge_bypass_zero_median = getattr(self, "robust_merge_bypass_zero_median", 0) + 1
                scales.append(None)
                continue
            scale = (limit / norms.clamp_min(1e-12)).clamp(max=1.0)
            scale = torch.where(participating, scale, torch.ones_like(scale))
            self.robust_merge_clipped += int(
                ((scale < 1.0).to(counts.dtype) * counts).sum().item()
            )
            self.robust_merge_considered += active
            scales.append(scale)
        return scales

    @torch.no_grad()
    def _clip_client_influence(
        self,
        client_matrices: list[torch.Tensor],
        participating: torch.Tensor,
        multiplicity: torch.Tensor | None = None,
        multiplier: float | None = None,
    ) -> list[torch.Tensor | None]:
        """Scale down any contributor far outside the cohort norm, in place.

        Applied per projection matrix. The threshold is the MEDIAN norm over
        participating contributors times a multiplier -- median, because an
        attacker can inflate a mean and thereby raise their own allowance.

        Non-participants are left untouched: their rows are excluded from the
        merge by weight anyway, and folding their (often zero) norms into the
        median would drag the threshold toward zero and clip honest peers.
        """
        scales = self._clip_client_scales(
            [
                matrix.reshape(matrix.shape[0], -1).norm(dim=1)
                for matrix in client_matrices
            ],
            participating,
            multiplicity=multiplicity,
            multiplier=multiplier,
        )
        for matrix, scale in zip(client_matrices, scales, strict=True):
            if scale is not None:
                matrix.mul_(scale[:, None, None])
        return scales

    _OWNER_MOVEMENT_MAX_KEYS = 64

    def _owner_movement_before_apply(self, mkey, masters, updates, outer_scale):
        """r36: if `mkey` is sampled and anchored, accumulate dot(movement, correction), |movement|^2
        and |correction|^2 as 0-d tensors on the master device (no host sync). Returns whether the
        key is sampled. Any failure disables the measurement for this fold only."""
        try:
            if not _owner_movement_sampled(*mkey):
                if (self.owner_movement_anchors or self._owner_remote_pending or self._owner_movement_scratch) \
                        and _owner_movement_stride() <= 0:
                    # sampling disabled live: drop anchors, pending measurements and the scratch,
                    # whatever is still populated
                    self.owner_movement_anchors.clear()
                    self._owner_remote_pending.clear()
                    self._owner_movement_scratch.clear()
                return False
            anchors = self.owner_movement_anchors.get(mkey)
            if anchors is None or len(anchors) != len(masters):
                return True
            dev = masters[0].device
            acc = self._owner_movement_scratch.get((dev, ("acc",)))
            if acc is None:   # three 0-d accumulators per device, allocated once
                acc = torch.zeros(3, dtype=torch.float32, device=dev)
                self._owner_movement_scratch[(dev, ("acc",))] = acc
            acc.zero_()
            dot, mov, cor = acc[0], acc[1], acc[2]
            for master, anchor, update in zip(masters, anchors, updates, strict=True):
                if dev.type == "cuda":
                    scratch = self._owner_movement_scratch.get((dev, tuple(master.shape)))
                    if scratch is None:
                        scratch = torch.empty_like(master)
                        self._owner_movement_scratch[(dev, tuple(master.shape))] = scratch
                    scratch.copy_(anchor, non_blocking=True)   # pinned host -> device on the stream
                    full_delta = master - scratch
                else:
                    full_delta = master - anchor
                # one transient matrix (full_delta); the three reductions are flat dot products
                # (scalar results only, no further matrix temporaries)
                _fd = full_delta.reshape(-1)
                _up = update.reshape(-1)
                mov += torch.dot(_fd, _fd)
                dot += torch.dot(_fd, _up)
                cor += torch.dot(_up, _up)
                del _fd, _up, full_delta
            # a clone per sampled fold: three floats (the shared accumulator is reused next fold)
            self._owner_remote_pending[mkey] = (acc.clone(), float(outer_scale))
            return True
        except Exception:  # noqa: BLE001 - telemetry only: never leave a stale anchor behind
            self.invalidate_owner_movement(mkey)
            return False

    def _owner_movement_after_apply(self, mkey, masters, sampled: bool) -> None:
        """r36: re-anchor a sampled key on the post-fold masters (pinned host copies, async D2H on
        the stream; consumed only after the next fold's stream work, never read by the host here)."""
        try:
            if not sampled:
                return
            if mkey not in self.owner_movement_anchors and len(self.owner_movement_anchors) >= self._OWNER_MOVEMENT_MAX_KEYS:
                return
            previous = self.owner_movement_anchors.get(mkey)
            anchors = []
            for i, master in enumerate(masters):
                buf = previous[i] if previous is not None and previous[i].shape == master.shape else None
                if buf is None:
                    buf = torch.empty(master.shape, dtype=torch.float32, device="cpu",
                                      pin_memory=master.device.type == "cuda")
                buf.copy_(master.detach().float(), non_blocking=master.device.type == "cuda")
                anchors.append(buf)
            self.owner_movement_anchors[mkey] = tuple(anchors)
        except Exception:  # noqa: BLE001 - telemetry only
            self.owner_movement_anchors.pop(mkey, None)

    def pop_owner_remote_cosine(self, mkey) -> float | None:
        """r36: the sampled owner-movement cosine for `mkey` (host read here, off the apply phase)."""
        pending = self._owner_remote_pending.pop(mkey, None)
        if pending is None:
            return None
        try:
            acc, outer_scale = pending
            dot, mov, cor = (float(v) for v in acc.tolist())   # ONE host read
            dot *= float(outer_scale); cor *= float(outer_scale) ** 2
            den = math.sqrt(max(0.0, mov)) * math.sqrt(max(0.0, cor))
            return dot / den if den > 0 else None
        except Exception:  # noqa: BLE001
            return None

    def invalidate_owner_movement(self, mkey) -> None:
        """r36: a rolled-back or abandoned fold leaves no anchor and no pending measurement."""
        self.owner_movement_anchors.pop(mkey, None)
        self._owner_remote_pending.pop(mkey, None)
        self._owner_remote_cos.pop(mkey, None)
        self.discard_fold_dump(mkey)

    # -- sampled fold dump (MESH_FEDERATED_RELORA_FOLD_DUMP_DIR) ------------
    # Stash lifecycle per key: _fold_dump_begin (merge) -> _fold_dump_record
    # (merge, apply) -> _fold_dump_finish (requantization done) ->
    # fold_dump_commit (the fold can no longer roll back: artifact issued, or
    # the sync driver's requantization). Only a committed stash is written;
    # every skip/abort/rollback discards. Nothing here may raise into the fold.
    _FOLD_DUMP_MAX_STASHED = 16
    _FOLD_DUMP_QUEUE_SIZE = 4

    @staticmethod
    def _fold_dump_cpu(value, staged: list):
        """Host copies (never views of live state) of the tensors in `value`.
        CUDA sources go to pinned buffers non_blocking; `staged` is set
        non-empty so the caller records the event the writer waits on."""
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.is_cuda:
                out = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
                staged.append(out)   # registered BEFORE the copy: kept alive on any failure
                out.copy_(value, non_blocking=True)
                return out
            return value.clone()
        if isinstance(value, (tuple, list)):
            return [FederatedReLoRACoordinator._fold_dump_cpu(v, staged) for v in value]
        if isinstance(value, dict):
            return {k: FederatedReLoRACoordinator._fold_dump_cpu(v, staged) for k, v in value.items()}
        return value

    def _fold_dump_stage(self, dump: dict, fields: dict) -> None:
        staged: list = []
        try:
            dump.update({name: self._fold_dump_cpu(value, staged) for name, value in fields.items()})
            if staged:
                event = torch.cuda.Event()
                event.record()
                dump.setdefault("_events", []).append(event)
        except BaseException:
            # copies already queued by this call target pinned buffers that the
            # error path is about to release: land them, or keep them forever
            if staged:
                self._fold_dump_settle(staged)
            raise

    def _fold_dump_drop(self, key) -> None:
        """Remove a stash without writing it. Its pinned host buffers may still
        be the targets of queued non_blocking D2H copies: wait for them before
        the allocator can hand the storage out again."""
        self._fold_dump_wait(self._fold_dumps.pop(key, None) if self._fold_dumps else None)

    @staticmethod
    def _fold_dump_depin(value):
        if isinstance(value, torch.Tensor):
            return value.clone() if value.is_pinned() else value
        if isinstance(value, (tuple, list)):
            return [FederatedReLoRACoordinator._fold_dump_depin(v) for v in value]
        if isinstance(value, dict):
            return {k: FederatedReLoRACoordinator._fold_dump_depin(v) for k, v in value.items()}
        return value

    # buffers whose D2H completion could not be confirmed: never freed; the first
    # one disables dumping for the process, so this holds at most a few stashes
    _FOLD_DUMP_UNCONFIRMED: list = []

    def _fold_dump_settle(self, holder) -> bool:
        """Land every queued copy (device-wide), or keep `holder` alive forever
        and disable dumping. Returns True when the copies are known complete."""
        try:
            torch.cuda.synchronize()
            return True
        except BaseException:  # noqa: BLE001
            FederatedReLoRACoordinator._FOLD_DUMP_UNCONFIRMED.append(holder)
            self._fold_dump_dir = ""
            print("relora_fold_dump_disabled=" + json.dumps({"reason": "unconfirmed D2H copy completion"}), flush=True)
            return False

    def _fold_dump_wait(self, dump) -> bool:
        """True when every copy into `dump` is known complete."""
        for event in (dump or {}).get("_events", ()):
            try:
                event.synchronize()
            except Exception:  # noqa: BLE001
                return self._fold_dump_settle(dump)
        return True

    def _fold_dump_error(self, where: str, error: BaseException, key=None) -> None:
        if key is not None:
            self._fold_dump_drop(key)
        self.fold_dump_stats["failed"] += 1
        if self.fold_dump_stats["failed"] <= 5:
            print(
                "relora_fold_dump_error="
                + json.dumps({
                    "where": where,
                    "key": None if key is None else [int(k) for k in key],
                    "error": repr(error)[:300],
                    "failed": self.fold_dump_stats["failed"],
                }),
                flush=True,
            )

    def _fold_dump_begin(self, item: _FoldItem, runtime, participating: torch.Tensor) -> dict | None:
        """Merge time: sample this fold of `item` or not; always replaces a
        stale stash of the key."""
        if not self._fold_dump_dir:
            return None
        key = (int(item.runtime_index), int(item.expert_id))
        self._fold_dump_drop(key)
        try:
            epoch = int(runtime.epochs[item.expert_id]) + 1
            if epoch % self._fold_dump_every or not bool(participating.any()):
                return None
            if not self._fold_dump_disk_ok and (
                time.monotonic() - getattr(self, "_fold_dump_last_disk_check", 0.0)
                < self._FOLD_DUMP_RECHECK_S
                or not self._fold_dump_disk_room(self._fold_dump_dir)
            ):
                # below the free-space floor (rechecked at most once a minute):
                # stage nothing
                self.fold_dump_stats["skipped_disk"] += 1
                return None
            if len(self._fold_dumps) >= self._FOLD_DUMP_MAX_STASHED:
                # Evict only a stash still before its apply; an applied one may
                # be waiting on a pipeline tail. None evictable: skip this one.
                victim = next((k for k, d in self._fold_dumps.items() if "master_after" not in d), None)
                if victim is None:
                    self.fold_dump_stats["skipped_full"] = self.fold_dump_stats.get("skipped_full", 0) + 1
                    return None
                self._fold_dump_drop(victim)
                self.fold_dump_stats["dropped"] += 1
            try:
                window_tokens = int(self.fold_clock_tokens()) if runtime.config.fold_every_tokens else None
            except Exception:  # noqa: BLE001
                window_tokens = None
            dump = {
                "meta": {
                    "runtime_index": key[0],
                    "layer_ordinal": int(runtime.layer_ordinal),
                    "expert_id": key[1],
                    "epoch": epoch,
                    "base_version": int(runtime.base_versions[item.expert_id]),
                    "composer_id": int(self.composer_id),
                    "world_size": int(self.world_size),
                    "owner": int(self._owner(item)),
                    "fold_window": int(fold_window_key(runtime)),
                    "fold_clock_tokens": window_tokens,
                    "step": getattr(self, "runtime_controls_step", None),
                    "time": time.time(),
                    "config": asdict(runtime.config),
                },
            }
            self._fold_dumps[key] = dump
            self.fold_dump_stats["armed"] += 1
            return dump
        except Exception as error:  # noqa: BLE001
            self._fold_dump_error("begin", error, key)
            return None

    def _fold_dump_record(self, key, **fields) -> None:
        dump = self._fold_dumps.get(key) if self._fold_dumps else None
        if dump is None:
            return
        try:
            self._fold_dump_stage(dump, fields)
        except Exception as error:  # noqa: BLE001
            self._fold_dump_error("record", error, key)

    def discard_fold_dump(self, key) -> None:
        if self._fold_dumps:
            self._fold_dump_drop((int(key[0]), int(key[1])))

    def _fold_dump_finish(self, item: _FoldItem, **fields) -> None:
        """Requantization done: complete an APPLIED fold's stash (not queued
        until `fold_dump_commit`)."""
        key = (int(item.runtime_index), int(item.expert_id))
        dump = self._fold_dumps.get(key) if self._fold_dumps else None
        if dump is None or "master_after" not in dump:
            return
        self._fold_dump_record(key, requantized=True, **fields)

    def fold_dump_commit(self, key) -> None:
        """The fold committed: queue its completed stash for the writer."""
        key = (int(key[0]), int(key[1]))
        dump = self._fold_dumps.get(key) if self._fold_dumps else None
        if dump is None or not dump.get("requantized"):
            return
        self._fold_dumps.pop(key, None)
        try:
            import queue

            # The writer thread must never touch CUDA (a CUDA call off the
            # training thread during a global-mode graph capture invalidates the
            # capture): land the pinned D2H copies here and hand the writer
            # ordinary host tensors; the pinned buffers are released here too.
            if not self._fold_dump_wait(dump):
                dump = None   # held forever by _fold_dump_settle; never cloned or queued
                return
            dump.pop("_events", None)
            dump = self._fold_dump_depin(dump)
            path = os.path.join(
                self._fold_dump_dir,
                f"fold_l{key[0]}_e{key[1]}_v{dump['meta']['epoch']}_{self.composer_id}.pt",
            )
            try:
                self._fold_dump_writer().put_nowait((path, dump))
                self.fold_dump_stats["queued"] += 1
                dump = None
            except queue.Full:
                self.fold_dump_stats["dropped"] += 1
        except Exception as error:  # noqa: BLE001
            self._fold_dump_error("commit", error)
        finally:
            # not handed to the writer: its pinned buffers die here
            self._fold_dump_wait(dump)

    def _fold_dump_writer(self):
        if self._fold_dump_queue is None:
            import queue

            work: queue.Queue = queue.Queue(maxsize=self._FOLD_DUMP_QUEUE_SIZE)

            def _run() -> None:
                while True:
                    path, payload = work.get()
                    try:
                        # host tensors only (landed + de-pinned at commit): no CUDA here
                        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                        if not self._fold_dump_disk_room(os.path.dirname(path) or ".",
                                                         need=self._fold_dump_nbytes(payload)):
                            self.fold_dump_stats["skipped_disk"] += 1
                            continue
                        tmp = f"{path}.tmp.{os.getpid()}"
                        try:
                            torch.save(payload, tmp)
                            os.replace(tmp, path)
                        except BaseException:
                            try:
                                os.unlink(tmp)
                            except OSError:
                                pass
                            raise
                        self.fold_dump_stats["written"] += 1
                        self._fold_dump_enforce_budget(os.path.dirname(path) or ".")
                    except Exception as error:  # noqa: BLE001
                        self._fold_dump_error("write", error)
                    finally:
                        del payload
                        work.task_done()

            threading.Thread(target=_run, name="relora-fold-dump", daemon=True).start()
            self._fold_dump_queue = work
        return self._fold_dump_queue

    _FOLD_DUMP_WRITE_ESTIMATE = 128 * 2**20
    _FOLD_DUMP_RECHECK_S = 60.0

    @staticmethod
    def _fold_dump_nbytes(value) -> int:
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, (tuple, list)):
            return sum(FederatedReLoRACoordinator._fold_dump_nbytes(v) for v in value)
        if isinstance(value, dict):
            return sum(FederatedReLoRACoordinator._fold_dump_nbytes(v) for v in value.values())
        return 0

    def _fold_dump_disk_room(self, directory: str, need: int | None = None) -> bool:
        """Writer thread: is there room for one more dump above the floor?
        Latches `_fold_dump_disk_ok` so merges stop staging copies while the
        disk is low, and releases it once space is back."""
        import shutil

        try:
            free = shutil.disk_usage(directory).free
        except OSError:
            free = 0
        # reserve the payload itself (+5% and 16 MiB of serialization overhead);
        # several ranks of a box may pass together: the floor is 50 GiB by design
        reserve = self._FOLD_DUMP_WRITE_ESTIMATE if need is None else int(need * 1.05) + 16 * 2**20
        # a recheck without a payload uses the largest reserve seen so far, so
        # it cannot clear a latch the real payload would trip again
        self._fold_dump_reserve_max = max(getattr(self, "_fold_dump_reserve_max", 0), reserve)
        reserve = self._fold_dump_reserve_max
        self._fold_dump_last_disk_check = time.monotonic()
        ok = free - reserve >= self._fold_dump_min_free_bytes
        if ok != self._fold_dump_disk_ok:
            self._fold_dump_disk_ok = ok
            print(
                "relora_fold_dump_disk="
                + json.dumps({"ok": ok, "free_gb": round(free / 2**30, 2),
                              "min_free_gb": self._fold_dump_min_free_bytes / 2**30,
                              "skipped": self.fold_dump_stats["skipped_disk"]}),
                flush=True,
            )
        return ok

    def _fold_dump_enforce_budget(self, directory: str) -> None:
        """Writer thread: keep the dump directory under its byte budget by
        deleting the oldest dumps (and any orphaned temp files)."""
        entries = []
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.startswith("fold_") or not entry.is_file():
                    continue
                st = entry.stat()
                if ".tmp." in entry.name:
                    if time.time() - st.st_mtime > 3600:   # an interrupted write
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
                    continue
                entries.append((st.st_mtime, st.st_size, entry.path))
        total = sum(size for _, size, _ in entries)
        for _, size, path in sorted(entries):
            if total <= self._fold_dump_max_bytes:
                break
            try:
                os.unlink(path)
                total -= size
                self.fold_dump_stats["evicted_files"] += 1
            except OSError:
                pass

    def flush_fold_dumps(self, timeout_s: float = 30.0) -> bool:
        """Wait (bounded) for queued dumps to land; for tests and shutdown."""
        work = self._fold_dump_queue
        deadline = time.monotonic() + timeout_s
        while work is not None and work.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        return work is None or not work.unfinished_tasks

    def _note_fold_balance_muon_ignored(self, runtime) -> None:
        """A live muon request under sealed outer momentum runs linear: the
        live control cannot stack a second buffer on the sealed one."""
        self._fold_balance_ignored_muon = getattr(self, "_fold_balance_ignored_muon", 0) + 1
        if self._fold_balance_ignored_muon in (1, 100, 10000):
            print(
                "relora_fold_balance_muon_IGNORED="
                + json.dumps({"reason": "outer_momentum>0",
                              "outer_momentum": runtime.config.outer_momentum,
                              "count": self._fold_balance_ignored_muon}),
                flush=True,
            )

    @torch.no_grad()
    def _apply_fold_balance(self, key, runtime, updates, anchors, targets, dump_key):
        """Apply-time half of the fold balance, inside the fold transaction
        (after the rollback snapshot): a Muon fold steps the buffer; a linear
        fold ends the key's Muon run (the merge only marks it)."""
        pending = self._fold_balance_pending.pop(key, None)
        # Economics metadata is per fold: nothing a previous (failed) apply
        # left behind may reach this fold's line.
        self._fold_muon_meta.pop(key, None)
        getattr(self, "_fold_muon_pool", {}).pop(key, None)
        coverage_meta = None if pending is None else pending.get("coverage_meta")
        if dump_key is not None:
            muon = self.fleet_muon_state.get(key)
            self._fold_dump_record(
                dump_key,
                fold_balance_pending=pending,
                fleet_muon_state_before=(
                    None if muon is None else {"buffers": muon[0], "folds": int(muon[1])}
                ),
            )
        if pending is None:
            return updates
        if pending.get("drop_state"):
            self.fleet_muon_state.pop(key, None)
            if coverage_meta is not None:
                self._fold_muon_meta[key] = dict(coverage_meta)
            return updates
        updates = self._fleet_muon_updates(key, runtime, updates, anchors, targets, pending)
        if coverage_meta is not None:
            self._fold_muon_meta.setdefault(key, {}).update(coverage_meta)
        if dump_key is not None:
            muon = self.fleet_muon_state.get(key)
            self._fold_dump_record(
                dump_key,
                fleet_muon_state_after={"buffers": muon[0], "folds": int(muon[1])},
                fleet_muon_pool=dict(getattr(self, "_fold_muon_pool", {}).get(key) or {}),
            )
        return updates

    @torch.no_grad()
    def _fleet_muon_updates(
        self,
        key: tuple[int, int],
        runtime: FederatedReLoRALayerRuntime,
        means: tuple[torch.Tensor, ...],
        anchors: tuple[torch.Tensor, ...] | None,
        targets: tuple[torch.Tensor, ...] | None,
        pending: dict,
    ) -> tuple[torch.Tensor, ...]:
        """The fleet term as one Nesterov-momentum Muon step at the owner.

        Per matrix: buffer <- beta * buffer + mean; direction = polar factor
        of (mean + beta * buffer); the step is the direction rescaled, times
        a linear ramp over the buffer's first warmup folds (a cold buffer
        has averaged over few folds). Scale reference:
          owner_full_control_variate: norm = balance x the owner's
            full-rank movement this fold (target - anchor);
          fleet_average: RMS = fleet_muon_rms x fleet scale (learning-rate
            units: independent of the node count and of mean vs sum).
        The owner subtraction, if any, is applied after the polar factor,
        unorthogonalized. Returns the updates `_apply_owner_delta` adds.
        """
        config = runtime.config
        beta = float(config.fleet_muon_beta)
        warmup = int(config.fleet_muon_warmup_folds)
        if warmup < 0:
            warmup = max(1, round(1.0 / (1.0 - beta)))
        cold_start = bool(pending.get("cold_start"))
        state = None if cold_start else self.fleet_muon_state.get(key)
        if state is None:
            buffers = tuple(torch.zeros_like(mean, dtype=torch.float32) for mean in means)
            folds = 0
        else:
            buffers, folds = state
        ramp = 1.0 if warmup == 0 else min(1.0, (folds + 1) / warmup)
        owner_terms = pending["owner_terms"]
        # Thin-cohort coverage (1.0 = off): the buffer absorbs the covered
        # mean (a thin cohort's rows keep their full-cohort share of the
        # momentum instead of dominating it for 1/(1-beta) folds) and the
        # step size is scaled by it under every reference. The owner terms
        # arrive already scaled.
        coverage = float(pending.get("coverage", 1.0))
        # Masters (and so the buffers) usually live in host memory: run the
        # polar factors on the GPU with TF32 matmuls (fp32 iterate), all
        # matrices launched before one wait for the copies back.
        ns_device = means[0].device
        if ns_device.type != "cuda" and torch.cuda.is_available():
            ns_device = torch.device("cuda", torch.cuda.current_device())
        inputs = []
        # Pooling telemetry (0-d tensors, read only when the economics line
        # prints): this fold's incoming (coverage-scaled) mean's norm and the
        # buffer's after the update (a cold-start fold keeps the mean out of
        # the buffer, so there the ratio compares against the untouched one).
        dev0 = means[0].device
        mean_sq = torch.zeros((), dtype=torch.float32, device=dev0)
        for mean, buffer in zip(means, buffers, strict=True):
            mean = mean.float()
            if coverage != 1.0:
                mean = mean * coverage
            mean_sq += mean.square().sum().to(dev0)
            if cold_start:
                # An anchor_reset fold: step on this fold's mean alone at the
                # first ramp and keep it OUT of the buffer (a whole-head
                # product would otherwise steer the polar factor for folds).
                inputs.append(mean)
            else:
                buffer.mul_(beta).add_(mean)
                inputs.append(mean + beta * buffer)
        directions = [
            newton_schulz_orthogonalize(
                (value.pin_memory() if value.device.type == "cpu" and ns_device.type == "cuda" else value)
                .to(ns_device, non_blocking=True),
                steps=5,
                compute_dtype=torch.float32,
                allow_tf32=ns_device.type == "cuda",
            )
            for value in inputs
        ]
        if ns_device != means[0].device:
            host = []
            for direction in directions:
                out = torch.empty(direction.shape, dtype=direction.dtype, pin_memory=True)
                out.copy_(direction, non_blocking=True)
                host.append(out)
            torch.cuda.current_stream(ns_device).synchronize()
            directions = [out.to(means[0].device) for out in host]
        steps = []
        fleet_sq = torch.zeros((), dtype=torch.float32, device=means[0].device)
        sketch = torch.zeros(_FLEET_STEP_SKETCH_DIMS, dtype=torch.float32, device=dev0)
        for index, (mean, direction) in enumerate(zip(means, directions, strict=True)):
            mean = mean.float()
            if pending["reference"] == "owner_movement":
                owner_norm = (targets[index].to(mean.device) - anchors[index].to(mean.device)).norm()
                # An owner that did not move this fold (no routed tokens)
                # gives no reference: fall back to the fleet mean's norm.
                size = torch.where(owner_norm > 0, owner_norm, mean.norm()) * pending["balance"]
            else:
                size = pending["rms"] * math.sqrt(direction.numel())
            if coverage != 1.0:
                size = size * coverage
            step = direction * (ramp * size / direction.norm().clamp_min(1e-12))
            fleet_sq += step.square().sum()
            self._sketch_fleet_step(sketch, index, step)
            if owner_terms is not None:
                step = step - owner_terms[index].to(step.device)
            steps.append(step)
        folds_after = 0 if cold_start else folds + 1
        self.fleet_muon_state[key] = (buffers, folds_after)
        buffer_norm = torch.sqrt(
            sum(buffer.float().square().sum().to(dev0) for buffer in buffers)
        )
        mean_norm = torch.sqrt(mean_sq)
        pool = {
            "fleet_muon_buffer_norm": buffer_norm,
            "fleet_muon_mean_norm": mean_norm,
            "fleet_muon_buffer_mean_ratio": buffer_norm / mean_norm.clamp_min(1e-30),
        }
        # Cosine against the previous fold's applied fleet step of THIS
        # buffer run: the stored sketch is tagged with the buffer tuple's
        # identity and fold count, so a rollback (buffers restored as
        # clones), a dropped/re-created buffer or a restart never pairs
        # this step with a step the state no longer follows.
        store = self.__dict__.setdefault("_fleet_muon_prev_sketch", {})
        previous = store.get(key)
        if (
            previous is not None
            and state is not None
            and previous[1] == (id(state[0]), int(state[1]))
        ):
            prev_sketch = previous[0].to(dev0)
            pool["fleet_muon_step_prev_cos"] = torch.dot(sketch, prev_sketch) / (
                sketch.norm() * prev_sketch.norm()
            ).clamp_min(1e-30)
        store[key] = (sketch, (id(buffers), folds_after))
        self.__dict__.setdefault("_fold_muon_pool", {})[key] = pool
        self._fold_term_norms[key] = (
            torch.sqrt(fleet_sq),
            _matrices_norm(owner_terms) if owner_terms is not None
            else torch.zeros((), dtype=torch.float32),
        )
        meta = {
            "fleet_muon_folds": 0 if cold_start else folds + 1,
            "fleet_muon_cold_start": cold_start,
            "fleet_muon_ramp": ramp,
            "owner_subtraction_coefficient": float(pending["owner_coefficient"]),
        }
        if pending["reference"] == "owner_movement":
            meta["fleet_muon_balance"] = float(pending["balance"])
        else:
            meta["fleet_muon_rms"] = float(pending["rms"])
        self._fold_muon_meta[key] = meta
        return tuple(steps)

    def _sketch_fleet_step(self, sketch: torch.Tensor, index: int, step: torch.Tensor) -> None:
        """Add one matrix of the fleet step into a CountSketch of the whole
        step: every element goes to one of _FLEET_STEP_SKETCH_DIMS buckets
        with a random sign, from a hash fixed per (matrix index, size) and
        seed (the same for every key and process). Inner products and so
        the cosine are preserved in expectation (error ~ 1/sqrt(dims)),
        at 256 floats per key instead of a full-step copy (~10 MB fp32 per
        expert on the 8b shape, GBs of host memory over an owner's block).
        The hash tables are cached per (device, index, numel): a few MB."""
        cache = self.__dict__.setdefault("_fleet_step_sketch_hash", {})
        numel = int(step.numel())
        slot = (str(step.device), int(index), numel)
        table = cache.get(slot)
        if table is None:
            gen = torch.Generator().manual_seed(
                _FLEET_STEP_SKETCH_SEED + 1_000_003 * int(index) + numel
            )
            buckets = torch.randint(
                0, _FLEET_STEP_SKETCH_DIMS, (numel,), generator=gen, dtype=torch.int64
            )
            signs = torch.randint(0, 2, (numel,), generator=gen).float().mul_(2.0).sub_(1.0)
            if step.device.type == "cuda":
                # once per (device, matrix, size) per process; pinned +
                # non_blocking so the host does not wait on the copy
                buckets = buckets.pin_memory().to(step.device, non_blocking=True)
                signs = signs.pin_memory().to(step.device, non_blocking=True)
            table = (buckets, signs)
            cache[slot] = table
        buckets, signs = table
        contribution = torch.zeros(
            _FLEET_STEP_SKETCH_DIMS, dtype=torch.float32, device=step.device
        ).index_add_(0, buckets, step.reshape(-1).float() * signs)
        sketch.add_(contribution.to(sketch.device))

    @torch.no_grad()
    def _apply_owner_delta(
        self,
        item: _FoldItem,
        *deltas: torch.Tensor,
    ) -> tuple[float, float, float]:
        self._require_fold_item(item)
        self._fence_owner_masters()
        runtime = self.runtimes[item.runtime_index]
        state = runtime.state
        local_id = state.lid_of[item.expert_id]
        if local_id not in state.masters_up:
            raise RuntimeError(
                f"rank {self.composer_id} does not own master for expert {item.expert_id}"
            )
        if len(deltas) != runtime.matrix_count:
            raise RuntimeError("federated ReLoRA merged update matrix count mismatch")
        if any(not bool(torch.isfinite(delta).all()) for delta in deltas):
            import os as _os

            if _os.environ.get(
                "MESH_FEDERATED_RELORA_SKIP_NONFINITE_FOLD", "1"
            ) == "1":
                # Skip THIS expert's fold and keep its previous authoritative
                # state. Applying the update would poison the expert; ending the
                # run punishes every other composer for one bad merge, and with
                # no checkpointing a restart cannot resume.
                self._nonfinite_fold_skipped = (
                    getattr(self, "_nonfinite_fold_skipped", 0) + 1
                )
                if self._nonfinite_fold_skipped in (1, 10, 100, 1000):
                    print(
                        "relora_nonfinite_fold_skipped="
                        f"{self._nonfinite_fold_skipped}",
                        flush=True,
                    )
                self._fold_balance_pending.pop((int(item.runtime_index), int(item.expert_id)), None)
                self._fold_term_norms.pop((int(item.runtime_index), int(item.expert_id)), None)
                self.discard_fold_dump((item.runtime_index, item.expert_id))
                return None
            raise FloatingPointError("non-finite federated ReLoRA merged update")
        masters = [state.masters_up[local_id]]
        if runtime.has_gate:
            masters.append(state.masters_gate[local_id])
        masters.append(state.masters_dn[local_id])
        master_device = masters[0].device
        _dump_key = (int(item.runtime_index), int(item.expert_id))
        _dumping = bool(self._fold_dumps) and _dump_key in self._fold_dumps
        if _dumping:
            # CPU copies: the masters are overwritten in place below.
            self._fold_dump_record(
                _dump_key,
                master_before=masters,
                decay_product=float(runtime.decay_products[item.expert_id]),
                outer_learning_rate=float(runtime.config.outer_learning_rate),
                outer_momentum=float(runtime.config.outer_momentum),
            )
        updates = tuple(
            delta.float().to(master_device, non_blocking=True) for delta in deltas
        )
        if master_device.type == "cpu" and any(d.is_cuda for d in deltas):
            # Event on the issuing stream, not device-wide (Review §5).
            _ev = torch.cuda.Event()
            _ev.record(torch.cuda.current_stream())
            _ev.synchronize()
        if runtime.config.outer_momentum > 0.0:
            key = (item.runtime_index, item.expert_id)
            momentum = self.owner_outer_momentum.get(key)
            if momentum is None:
                momentum = tuple(torch.zeros_like(update) for update in updates)
                self.owner_outer_momentum[key] = momentum
            for value, update in zip(momentum, updates, strict=True):
                value.mul_(runtime.config.outer_momentum).add_(update)
            updates = momentum
        decay = float(runtime.decay_products[item.expert_id])
        outer_scale = float(runtime.config.outer_learning_rate)
        owner_full_delta_sq = 0.0
        owner_correction_dot = 0.0
        authoritative_delta_sq = 0.0
        targets = None
        if runtime.config.merge_rule == "owner_full_control_variate":
            key = (item.runtime_index, item.expert_id)
            staged = self.pending_owner_full_targets.pop(key, None)
            if staged is None:
                raise RuntimeError(
                    "owner-full control-variate fold has no staged full-rank "
                    f"target for layer {item.runtime_index} expert {item.expert_id}"
                )
            staged_version, targets = staged
            if staged_version != int(runtime.base_versions[item.expert_id]):
                raise RuntimeError("staged owner full target became version-stale")
            anchors = self.owner_master_anchors.get(key)
            if anchors is None:
                raise RuntimeError(
                    "owner-full control-variate fold has no pre-window master anchor"
                )
            if _dumping:
                self._fold_dump_record(
                    _dump_key,
                    owner_master_anchors=anchors,
                    owner_full_target=targets,
                    owner_full_target_version=int(staged_version),
                )
            updates = self._apply_fold_balance(
                key, runtime, updates, anchors, targets, _dump_key if _dumping else None
            )
            # Pure-ReLoRA owner (owner_full_step=False): no owner optimizer ran,
            # so the target is the untouched anchor and the base weight decay
            # the owner step would have applied comes from the accumulated
            # decay product instead (the fleet_average rule's arithmetic).
            # Owner movement telemetry stays target - anchor (= 0).
            pure_decay = (
                decay if getattr(runtime, "owner_full_step_disabled", False) else None
            )
            for master, anchor, target, update in zip(
                masters, anchors, targets, updates, strict=True
            ):
                # The absolute target already includes the direct owner's
                # optimizer and decoupled decay. Add only the homogeneous
                # fleet-minus-owner estimator correction.
                target = target.to(master.device)
                full_delta = target - anchor.to(master.device)
                correction = update * outer_scale
                owner_correction_dot += float((full_delta * correction).sum().item())
                owner_full_delta_sq += float(full_delta.square().sum().item())
                if pure_decay is None:
                    authoritative_delta_sq += float(
                        (full_delta + correction).square().sum().item()
                    )
                    master.copy_(target).add_(update, alpha=outer_scale)
                else:
                    authoritative_delta_sq += float(
                        (full_delta + target * (pure_decay - 1.0) + correction)
                        .square().sum().item()
                    )
                    master.copy_(target).mul_(pure_decay).add_(update, alpha=outer_scale)
                if os.environ.get("MESH_MASTER_AUDIT", "0") == "1" and not bool(
                    torch.isfinite(master).all()
                ):
                    print(
                        "MASTER_AUDIT writer=cv_delta "
                        f"expert={int(item.expert_id)} "
                        f"tgt_fin={bool(torch.isfinite(target).all())} "
                        f"anc_fin={bool(torch.isfinite(anchor).all())} "
                        f"upd_fin={bool(torch.isfinite(update).all())} "
                        f"scale={float(outer_scale)}",
                        flush=True,
                    )
            _anchor_dev = self._owner_master_anchor_storage_device(
                item.runtime_index,
                item.expert_id,
            )
            self.owner_master_anchors[key] = tuple(
                master.detach()
                .float()
                # async only device-side: chaining .clone() on a D2H
                # snapshots undefined bytes (torn-read class)
                .to(_anchor_dev, non_blocking=_anchor_dev.type == "cuda")
                .clone()
                for master in masters
            )
        else:
            _mkey = (int(item.runtime_index), int(item.expert_id))
            updates = self._apply_fold_balance(
                _mkey, runtime, updates, None, None, _dump_key if _dumping else None
            )
            # r36 telemetry: the owner's own movement since the previous fold against the fleet
            # correction about to land, on a SAMPLED subset of keys. Everything device-side
            # (0-d accumulators, one transient matrix), the host read deferred to the fold
            # telemetry absorb; isolated so a failure can never touch the fold.
            _movement = self._owner_movement_before_apply(_mkey, masters, updates, outer_scale)
            for master, update in zip(masters, updates, strict=True):
                authoritative_delta_sq += float(
                    (
                        master * (decay - 1.0)
                        + update * outer_scale
                    ).square().sum().item()
                )
                master.mul_(decay).add_(update, alpha=outer_scale)
            self._owner_movement_after_apply(_mkey, masters, _movement)
        if _dumping:
            # master_after = target + outer_learning_rate * final_update
            # (control variate; decay_product * target + ... for a pure-ReLoRA
            # owner, owner_full_step=False) or decay * master_before +
            # outer_lr * update.
            self._fold_dump_record(_dump_key, final_update=updates, master_after=masters)
        runtime.decay_products[item.expert_id] = 1.0
        correction_norm = math.sqrt(
            sum(float(update.square().sum().item()) for update in updates)
        ) * outer_scale
        _clip_counts = getattr(self, "fold_clip_counts", {}).pop((item.runtime_index, item.expert_id), (0, 0))
        self.last_fold_economics = {
            "layer": runtime.layer_ordinal, "expert": item.expert_id,
            "fleet_correction_norm": correction_norm,
            "owner_movement_norm": math.sqrt(owner_full_delta_sq),
            "correction_owner_ratio": correction_norm / max(math.sqrt(owner_full_delta_sq), 1e-30),
            "correction_owner_cosine": owner_correction_dot / max(correction_norm * math.sqrt(owner_full_delta_sq), 1e-30),
            "clip_rate": _clip_counts[0] / max(1, _clip_counts[1]),
            "clip_considered": _clip_counts[1],
        }
        # Fleet term vs owner-adapter subtraction (0-d tensors; read on the
        # host only when the economics line is printed).
        _terms = self._fold_term_norms.pop((int(item.runtime_index), int(item.expert_id)), None)
        _meta = self._fold_muon_meta.pop((int(item.runtime_index), int(item.expert_id)), None)
        _pool = getattr(self, "_fold_muon_pool", {}).pop((int(item.runtime_index), int(item.expert_id)), None)
        if _meta is not None:
            self.last_fold_economics.update(_meta)
        if _dumping:
            self._fold_dump_record(_dump_key, fold_economics=dict(self.last_fold_economics))
        if runtime.config.merge_rule == "owner_full_control_variate":
            self._sample_publication_loss(
                item,
                runtime,
                masters,
                targets
                if pure_decay is None or pure_decay == 1.0
                # pure-ReLoRA owner: the pre-correction baseline is the decayed target
                else tuple(target * pure_decay for target in targets),
            )
        if runtime.config.merge_rule in ("owner_full_control_variate", "fleet_average"):
            _every = int(getattr(self, "publication_loss_sample_every", 0) or 0) or 32
            # MESH_FEDERATED_RELORA_FOLD_ECONOMICS_EVERY: log every Nth fold
            # regardless (1 = every fold; 0 = the sampling cadence only).
            _econ_every = int(os.environ.get("MESH_FEDERATED_RELORA_FOLD_ECONOMICS_EVERY", "0") or 0)
            _epoch = int(runtime.epochs[item.expert_id]) + 1
            if (
                getattr(self, "last_fold_policy", None)
                or _epoch % _every == 0
                or (_econ_every > 0 and _epoch % _econ_every == 0)
            ):
                if _terms is not None:
                    self.last_fold_economics["fleet_term_norm"] = float(_terms[0]) * outer_scale
                    self.last_fold_economics["owner_subtraction_norm"] = float(_terms[1]) * outer_scale
                    if owner_full_delta_sq > 0.0:
                        self.last_fold_economics["fleet_owner_ratio"] = (
                            float(_terms[0]) * outer_scale / math.sqrt(owner_full_delta_sq)
                        )
                if _pool:
                    # Muon pooling (host read here only): buffer vs this
                    # fold's absorbed mean, and the step's turn since the
                    # previous fold (CountSketch cosine)
                    for _name, _value in _pool.items():
                        self.last_fold_economics[_name] = float(_value)
                if owner_full_delta_sq == 0.0:
                    # fleet_average: no owner full-rank movement to compare with
                    for _name in ("correction_owner_ratio", "correction_owner_cosine", "owner_movement_norm"):
                        self.last_fold_economics.pop(_name, None)
                # A live control is set, or the sampling cadence: with everything
                # OFF the line is bounded to one in `_every` folds.
                print("relora_fold_economics=" + json.dumps(self.last_fold_economics, sort_keys=True), flush=True)
        return (
            correction_norm,
            math.sqrt(owner_full_delta_sq),
            math.sqrt(authoritative_delta_sq),
        )

    @torch.no_grad()
    def _requantize_item(
        self,
        item: _FoldItem,
        *,
        permit_scale_update: bool,
        previous_codes: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[float, ...], dict[str, float | int]]:
        self._fence_owner_masters()
        runtime = self.runtimes[item.runtime_index]
        masters, old_alphas, fold_number = self._requantize_inputs(item)
        ternary_24 = _ternary_24_enabled()
        hysteresis = self.fold_hysteresis_margin() if ternary_24 else 0.0
        policy = self.fold_quantizer_policy(
            runtime, item.expert_id if permit_scale_update else None, fold_number)
        _dump_key = (int(item.runtime_index), int(item.expert_id))
        _dumping = bool(self._fold_dumps) and "master_after" in self._fold_dumps.get(_dump_key, {})
        if _dumping:
            try:
                _prior = (
                    self._current_codes_and_alphas([item])
                    if previous_codes is None
                    else (previous_codes, None)
                )
            except Exception as error:  # noqa: BLE001
                _prior = (None, None)
                self._fold_dump_error("previous_codes", error)
            self._fold_dump_record(
                _dump_key,
                previous_codes=_prior[0],
                previous_alphas=_prior[1],
                old_alphas=old_alphas,
                requant_params=self._fold_dump_requant_params(
                    runtime, fold_number, permit_scale_update, ternary_24, hysteresis, policy
                ),
            )
        if hysteresis > 0 and previous_codes is None:
            # Read through the packed-source accessor, including up/gate/down.
            previous_codes = self._current_codes_and_alphas([item])[0].reshape(-1)
        result = requantize_masters(
            masters,
            old_alphas,
            scale_policy=runtime.config.scale_policy,
            scale_ema=runtime.config.scale_ema,
            scale_update_every=runtime.config.scale_update_every,
            fold_number=fold_number,
            permit_scale_update=permit_scale_update,
            ternary_24=ternary_24,
            previous_codes=previous_codes,
            hysteresis=hysteresis,
            policy=policy,
        )
        if _dumping:
            # The requantization read the live masters == master_after.
            self._fold_dump_finish(
                item, new_codes=result[0], new_alphas=result[1], quant=result[2], requant_path="inline"
            )
        return result

    @staticmethod
    def _fold_dump_requant_params(
        runtime, fold_number, permit_scale_update, ternary_24, hysteresis, policy
    ) -> dict:
        return {
            "fold_number": int(fold_number),
            "permit_scale_update": bool(permit_scale_update),
            "ternary_24": bool(ternary_24),
            "hysteresis": float(hysteresis),
            "policy": asdict(policy) if hasattr(policy, "__dataclass_fields__") else repr(policy),
            "scale_policy": str(runtime.config.scale_policy),
            "scale_ema": float(runtime.config.scale_ema),
            "scale_update_every": int(runtime.config.scale_update_every),
            "scale_rows": runtime.scale_rows,
        }

    @torch.no_grad()
    def _record_pair_support(self, runtime, item: _FoldItem) -> None:
        """Once per COMMITTED owner fold: push the installed pair-support
        mask into the expert's window and refresh the returned-rate metrics
        (NEXT.md §6.0; delta baseline 26% of support changes reverse)."""
        key = (item.runtime_index, item.expert_id)
        local_id = runtime.state.lid_of[item.expert_id]
        support = torch.cat([
            _pack_pair_support(_resident_code_row(runtime.state, local_id, projection))
            for projection in runtime.projection_names
        ])
        history = self.pair_support_history.setdefault(key, [])
        history.append(support)
        del history[:-PAIR_SUPPORT_WINDOW]
        if len(history) < 2:
            return
        changed, returned = _pair_support_transitions(history)
        pairs = runtime.matrix_count * runtime.inter * runtime.d_in // 2
        self.pair_support_window_stats[key] = (changed, returned, pairs, len(history))
        # Experts that left this owner (failover / roster change) drop out of
        # the aggregate and their windows are released (T2 review r2 N4).
        for departed in [
            k for k in self.pair_support_window_stats
            if k[1] not in self.runtimes[k[0]].owner_expert_ids
        ]:
            self.pair_support_window_stats.pop(departed, None)
            self.pair_support_history.pop(departed, None)
        # The owner's view: sums over ALL its experts' current windows, so the
        # rates carry a fold-sized denominator instead of one expert's.
        stats = self.pair_support_window_stats.values()
        total_changed = float(sum(s[0] for s in stats))
        total_returned = float(sum(s[1] for s in stats))
        total_pairs = float(sum(s[2] for s in stats))
        acc = self.pair_support_metrics
        acc["fold_pair_support_window_changed"] = total_changed
        acc["fold_pair_support_window_returned"] = total_returned
        acc["fold_pair_support_window_pairs"] = total_pairs
        acc["fold_pair_support_window_experts"] = float(len(self.pair_support_window_stats))
        acc["fold_pair_support_window_folds"] = float(min(s[3] for s in stats))
        acc["fold_pair_support_changed_frac"] = total_changed / max(1.0, total_pairs)
        acc["fold_pair_support_returned_frac"] = total_returned / max(1.0, total_pairs)
        acc["fold_pair_support_returned_rate"] = total_returned / max(1.0, total_changed)

    def fold_quantizer_policy(self, runtime, expert_id=None, fold_number=None):
        """Snapshot the owner fold policy at EVERY fold requantization (owner
        ruling 2026-09-19, T2 review N5/G4): the snapshot is pinned as
        ``(marker, policy)`` for the expert until that fold's install commits;
        a later requantization supersedes the pin with a fresh snapshot. The
        marker is the expert's RESTART epoch + 1 (``runtime.epochs``, the
        ReLoRA restart counter, not a per-fold counter): the install-time
        compare therefore only guarantees that a pin taken before a ReLoRA
        restart is not applied after it (T2 review r3 N3)."""
        from mesh.model.quantizer_policy import snapshot_policy
        policy = snapshot_policy(getattr(self, 'owner_runtime_controls', None),
                                 row_scales=runtime.scale_rows is not None)
        if expert_id is not None:
            runtime.pending_quantizer_policy[expert_id] = (fold_number, policy)
        return policy

    def fold_hysteresis_margin(self) -> float:
        return _ternary_24_hysteresis(getattr(self, "owner_runtime_controls", None))

    # NEXT section 5 telemetry: sampled owner-only vs owner-plus-correction
    # publication loss through the REAL quantizer. The quantizer entry is
    # T2's pure ``requantize_sample`` (no incumbent/scale mutation); until
    # integration wires it the adapter raises NotImplementedError and this
    # site records the gap once. ``publication_loss_sample_every`` = 0
    # (default) never calls it: zero behavior change.
    publication_loss_sample_every: int = 0

    def _sample_publication_loss(self, item, runtime, masters, targets) -> None:
        every = int(getattr(self, "publication_loss_sample_every", 0) or 0)
        if every <= 0 or targets is None:
            return
        fold_number = int(runtime.epochs[item.expert_id]) + 1
        if fold_number % every:
            return
        from mesh.runtime.relora_quantizer_sample import publication_loss
        try:
            sample = publication_loss(self, item, owner_only=tuple(targets), corrected=tuple(masters))
        except NotImplementedError as exc:
            if not getattr(self, "_publication_loss_unavailable_logged", False):
                self._publication_loss_unavailable_logged = True
                print(f"relora_publication_loss_sample_unavailable={exc}", flush=True)
            return
        self.last_fold_economics["publication_loss"] = sample

    def snapshot_fold_economics(self) -> dict:
        controls = getattr(self, "owner_runtime_controls", None)
        if controls is None:
            return {}
        step = getattr(self, "runtime_controls_step", None)
        controls.poll(step)
        active = controls.active(step)
        result = {}
        if "norm_clip" in active:
            result["norm_clip_multiplier"] = active["norm_clip"].multiplier
        entry = active.get("head_policy")
        for runtime in getattr(self, "runtimes", ()):
            runtime.next_head_policy = (None if entry is None else {
                "policy_version": entry.policy_version,
                "restart_every_tokens": entry.restart_every_tokens,
                "rewarm_min_updates": entry.rewarm_min_updates,
            })
        if "fleet_correction_scale" in active:
            result["fleet_correction_scale"] = active["fleet_correction_scale"].scale
        balance = active.get("fold_balance")
        if balance is not None:
            if balance.owner_coefficient is not None:
                result["owner_subtraction_coefficient"] = balance.owner_coefficient
            if balance.fleet_optimizer is not None:
                result["fleet_update_optimizer"] = balance.fleet_optimizer
            if balance.muon_balance is not None:
                result["fleet_muon_balance"] = balance.muon_balance
        if "fold_coverage" in active:
            result["fold_ref_rows"] = int(active["fold_coverage"].ref_rows)
        if "merge_weighting" in active:
            mode = active["merge_weighting"].mode
            result["merge_weighting"] = "sqrt_assignment" if mode == "sqrt" else mode
        self.last_fold_policy = result
        return result

    def _requantize_inputs(
        self, item: _FoldItem
    ) -> tuple[list[torch.Tensor], list[float], int]:
        """The fold tail's inputs: fp32 views of the masters (up, [gate], dn),
        their current alphas and the fold number. Callers that hand the tail
        to the background fold pipeline snapshot (clone) these on the
        training thread AFTER `_fence_owner_masters()`."""
        runtime = self.runtimes[item.runtime_index]
        state = runtime.state
        local_id = state.lid_of[item.expert_id]
        masters = [state.masters_up[local_id].float()]
        old_alphas = [state.a_up[local_id].detach().clone() if runtime.scale_rows else float(state.a_up[local_id].item())]
        if runtime.has_gate:
            assert state.a_gate is not None
            masters.append(state.masters_gate[local_id].float())
            old_alphas.append(float(state.a_gate[local_id].item()))
        masters.append(state.masters_dn[local_id].float())
        old_alphas.append(state.a_dn[local_id].detach().clone() if runtime.scale_rows else float(state.a_dn[local_id].item()))
        fold_number = int(runtime.epochs[item.expert_id]) + 1
        return masters, old_alphas, fold_number


    @torch.no_grad()
    def _canonical_carry_row(
        self,
        item: _FoldItem,
        codes: tuple[torch.Tensor, ...],
        alphas: tuple[float, ...],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        runtime = self.runtimes[item.runtime_index]
        if not runtime.canonical_carry_enabled:
            return (
                torch.empty(
                    0,
                    dtype=torch.bfloat16,
                    device=runtime.state.device,
                ),
                {
                    "target_norm_sq": 0.0,
                    "error_norm_sq": 0.0,
                },
            )
        self._fence_owner_masters()
        local_id = runtime.state.lid_of[item.expert_id]
        masters = [runtime.state.masters_up[local_id]]
        if runtime.has_gate:
            masters.append(runtime.state.masters_gate[local_id])
        masters.append(runtime.state.masters_dn[local_id])
        factors: list[torch.Tensor] = []
        target_norm_sq = 0.0
        error_norm_sq = 0.0
        for matrix_index, (master, code, alpha) in enumerate(
            zip(masters, codes, alphas, strict=True)
        ):
            residual = master.detach().float() - code.float() * _row_scale_broadcast(torch.as_tensor(alpha, device=master.device))
            factor_a, factor_b, relative_error = factorize_canonical_carry(
                residual,
                rank=runtime.config.canonical_carry_rank,
                oversample=runtime.config.canonical_carry_oversample,
                power_iters=runtime.config.canonical_carry_power_iters,
                seed=_seed_for(
                    runtime.config.seed,
                    composer_id=self.composer_id,
                    layer_ordinal=runtime.layer_ordinal,
                    expert_id=item.expert_id,
                    epoch=int(runtime.epochs[item.expert_id]) + 1,
                    matrix=0xC0 + matrix_index,
                ),
            )
            target_sq = float(residual.square().sum().item())
            target_norm_sq += target_sq
            error_norm_sq += target_sq * relative_error * relative_error
            factors.extend((factor_a.reshape(-1), factor_b.reshape(-1)))
        row = torch.cat(factors).to(
            device=runtime.state.device,
            dtype=torch.bfloat16,
            non_blocking=runtime.state.device.type == "cuda",
        )
        if row.numel() != runtime.packed_carry_width():
            raise RuntimeError("canonical carry factorization width mismatch")
        return row, {
            "target_norm_sq": target_norm_sq,
            "error_norm_sq": error_norm_sq,
        }

    @staticmethod
    def _code_flip_indices(
        old_codes: torch.Tensor, owner_codes: torch.Tensor
    ) -> torch.Tensor:
        """Ascending INT32 positions where the authoritative codes changed.

        ``(owner_codes != old_codes).nonzero()`` materialises a bool mask the
        full width of the code cohort -- 12 GiB at the 107B C=8 fold geometry,
        on top of the two 12 GiB INT8 operands. Comparing in chunks caps that
        mask at the chunk width.

        Chunking is exact, not approximate: ``nonzero`` on a 1-D mask returns
        ascending positions, the chunks are visited in ascending order, and
        each chunk's local positions are shifted by its own start, so the
        concatenation is the identical ascending sequence the single-shot call
        produces. The INT32 narrowing is likewise value-preserving below the
        guard asserted here.
        """

        numel = int(old_codes.numel())
        # The wire format carries flip positions as INT32. Beyond 2**31-1
        # elements the narrowing wraps and silently corrupts the patch -- it
        # does not merely lose precision. Fail closed instead.
        if numel > _CODE_FLIP_POSITION_LIMIT:
            raise RuntimeError(
                "federated ReLoRA sparse code patch cannot address "
                f"{numel} elements: the wire format stores flip positions as "
                "INT32 (limit 2,147,483,647). Fold fewer experts per cohort "
                "or switch code_wire_format to 'tensor_adaptive'."
            )
        chunk = _code_flip_chunk_elements()
        if chunk <= 0 or numel <= chunk:
            return (owner_codes != old_codes).nonzero(as_tuple=True)[0].to(
                torch.int32
            )
        parts: list[torch.Tensor] = []
        for start in range(0, numel, chunk):
            stop = min(start + chunk, numel)
            local = (
                owner_codes[start:stop] != old_codes[start:stop]
            ).nonzero(as_tuple=True)[0]
            if local.numel():
                parts.append(local.add_(start).to(torch.int32))
        if not parts:
            return torch.empty(0, dtype=torch.int32, device=old_codes.device)
        return torch.cat(parts)

    @staticmethod
    def _t24_wire_enabled() -> bool:
        # Pair-sparse wire (1.125 b/w vs 2.0) — only sound when every code
        # producer runs the MESH_TERNARY_24 pair projection; env is
        # launch-uniform so both ends agree. Decoder cross-checks payload
        # size, so a mixed fleet fails loudly instead of decoding garbage.
        if os.environ.get("MESH_TERNARY_24_WIRE", "0") == "1" and _ternary_24_pattern() != "pair8":
            raise ValueError("MESH_TERNARY_24_WIRE=1 requires MESH_TERNARY_24_PATTERN=pair8")
        return (
            os.environ.get("MESH_TERNARY_24_WIRE", "0") == "1"
            and _ternary_24_enabled()
        )

    @staticmethod
    def _pack_dense_codes(values: torch.Tensor) -> torch.Tensor:
        if FederatedReLoRACoordinator._t24_wire_enabled():
            from mesh.runtime.compression.ternary24_wire import (
                pack_ternary24_pairs,
            )

            return pack_ternary24_pairs(values.contiguous())
        from mesh.model.triton_ternary_native import pack_ternary_2bit

        return pack_ternary_2bit(values.contiguous())

    @staticmethod
    def _unpack_dense_codes(payload: torch.Tensor, numel: int) -> torch.Tensor:
        if FederatedReLoRACoordinator._t24_wire_enabled():
            from mesh.runtime.compression.ternary24_wire import (
                unpack_ternary24_pairs,
            )

            expected = (numel // 8 * 9 + 7) // 8
            if abs(int(payload.numel()) - expected) > 8:
                raise RuntimeError(
                    "ternary24 wire payload size mismatch "
                    f"({int(payload.numel())} bytes for {numel} codes, "
                    f"expected ~{expected}) — sender is not running the "
                    "pair-sparse codec"
                )
            return unpack_ternary24_pairs(payload, numel)
        from mesh.model.triton_ternary_native import unpack_ternary_2bit

        return unpack_ternary_2bit(payload, numel)

    @torch.no_grad()
    def _broadcast_codes(
        self,
        owner: int,
        owner_items: list[_FoldItem],
        owner_codes: torch.Tensor | None,
        owner_alphas: torch.Tensor | None,
        owner_carry_rows: torch.Tensor | None = None,
        *,
        advance_versions: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, int | float],
    ]:
        device = self.runtimes[0].state.device
        src_rank = self._owner_local_src(owner)
        if src_rank is None:
            raise RuntimeError(
                "federated ReLoRA code broadcast cannot reach composer "
                f"{owner} from this node's roster window "
                f"[{self.local_composer_base}, "
                f"{self.local_composer_base + self.local_group_size}): a local "
                "collective cannot carry an off-node owner's codes. Route this "
                "payload over the WAN state plane instead "
                "(MESH_FEDERATED_RELORA_ASYNC_CONTROLLER=1)."
            )
        old_codes, old_alphas = self._current_codes_and_alphas(owner_items)
        # CHECKPOINT LOAD (WP10 round 8 restart blocker): the receivers' old
        # codes may lag the owner by an install window (owner installs its
        # fold at once, siblings a poll later; the version guard below already
        # tolerates that skew), so a diff against the OWNER's old codes is
        # undecodable there -- one flip apart, checksum refused, rank 0 hung
        # in the collective. At load every rank adopts the owner's rebuilt
        # bank DENSE, whatever it held.
        _load_dense = bool(getattr(self, "_in_checkpoint_load", False))
        compact_wire = (
            self.runtimes[0].config.code_wire_format == "tensor_adaptive"
            and not _load_dense
        )
        header = torch.zeros(15 if compact_wire else 9, dtype=torch.int64, device=device)
        flip_indices = flip_values = dense_payload = None
        compact_positions = compact_values = None
        owner_versions = None
        if self.composer_id == owner:
            assert owner_codes is not None and owner_alphas is not None
            if owner_carry_rows is None:
                owner_carry_rows = (
                    torch.stack(
                        [
                            self.runtimes[item.runtime_index]
                            .pack_carry_rows([item.expert_id])[0]
                            .to(dtype=torch.bfloat16)
                            for item in owner_items
                        ]
                    )
                    if owner_items
                    else torch.empty(
                        0,
                        self.carry_width,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                )
            if not bool(torch.isfinite(owner_alphas).all()):
                raise FloatingPointError("non-finite federated ReLoRA scale payload")
            if owner_carry_rows.shape != (len(owner_items), self.carry_width):
                raise RuntimeError("canonical carry payload shape mismatch")
            if owner_carry_rows.numel() and not bool(
                torch.isfinite(owner_carry_rows).all()
            ):
                raise FloatingPointError("non-finite canonical carry payload")
            version_rows = []
            for item_index, item in enumerate(owner_items):
                runtime = self.runtimes[item.runtime_index]
                base_version = int(runtime.base_versions[item.expert_id])
                scale_version = int(runtime.scale_versions[item.expert_id])
                alpha_changed = bool(
                    torch.any(
                        owner_alphas[
                            self.alpha_count
                            * item_index : self.alpha_count
                            * (item_index + 1)
                        ]
                        != old_alphas[
                            self.alpha_count
                            * item_index : self.alpha_count
                            * (item_index + 1)
                        ]
                    )
                )
                version_rows.append(
                    (
                        base_version + int(advance_versions),
                        scale_version + int(advance_versions and alpha_changed),
                    )
                )
            owner_versions = torch.tensor(
                version_rows, dtype=torch.int64, device=device
            )
            alpha_bits = owner_alphas.contiguous().view(torch.int32).to(torch.int64)
            carry_bits = (
                owner_carry_rows.contiguous().view(torch.int16).to(torch.int64)
            )
            checksum = (
                (
                    _exact_int64_sum(owner_codes)
                    if _chunked_code_checksum_enabled()
                    else int(owner_codes.sum(dtype=torch.int64).item())
                ),
                (
                    _exact_int64_sum(owner_codes, absolute=True)
                    if _chunked_code_checksum_enabled()
                    else int(owner_codes.abs().sum(dtype=torch.int64).item())
                ),
                int(alpha_bits.sum(dtype=torch.int64).item()),
                int(owner_versions.sum(dtype=torch.int64).item()),
                int(carry_bits.sum(dtype=torch.int64).item()),
            )
            if compact_wire:
                from mesh.runtime.ternary_patch_codec import (
                    encode_ternary_patch_tensors,
                )

                compact_patch = encode_ternary_patch_tensors(
                    old_codes,
                    owner_codes,
                    base_version=0,
                    new_version=1,
                )
                compact_positions = compact_patch.positions
                compact_values = compact_patch.values
                header[:12].copy_(compact_patch.header_tensor(device=device))
                header[12] = checksum[2]
                header[13] = checksum[3]
                header[14] = checksum[4]
            else:
                flip_indices = self._code_flip_indices(old_codes, owner_codes)
                flips = int(flip_indices.numel())
                sparse = flips <= int(
                    old_codes.numel()
                    * self.runtimes[0].config.sparse_flip_threshold
                )
                if _load_dense:
                    sparse = False
                if sparse:
                    flip_values = owner_codes.index_select(0, flip_indices.long())
                    payload_bytes = flips * 5
                    mode = 1
                else:
                    dense_payload = self._pack_dense_codes(owner_codes)
                    payload_bytes = int(dense_payload.numel())
                    mode = 0
                header.copy_(
                    torch.tensor(
                        [mode, old_codes.numel(), flips, payload_bytes, *checksum],
                        dtype=torch.int64,
                        device=device,
                    )
                )
        if self.world_size > 1:
            dist.broadcast(header, src=src_rank, group=self.group)
        if compact_wire:
            from mesh.runtime.ternary_patch_codec import (
                decode_ternary_patch_tensors,
                tensor_ternary_patch_from_header,
            )

            header_words = [int(value) for value in header.tolist()]
            (
                _codec_version,
                codec_mode,
                numel,
                flips,
                _base_version,
                _new_version,
                position_bytes,
                value_bytes,
                _old_code_sum,
                _old_code_abs_sum,
                expected_code_sum,
                expected_code_abs_sum,
                expected_alpha_bits_sum,
                expected_version_sum,
                expected_carry_bits_sum,
            ) = header_words
            if self.composer_id != owner:
                compact_positions = torch.empty(
                    position_bytes, dtype=torch.uint8, device=device
                )
                compact_values = torch.empty(
                    value_bytes, dtype=torch.uint8, device=device
                )
            if self.world_size > 1 and position_bytes:
                dist.broadcast(compact_positions, src=src_rank, group=self.group)
            if self.world_size > 1 and value_bytes:
                dist.broadcast(compact_values, src=src_rank, group=self.group)
            compact_patch = tensor_ternary_patch_from_header(
                header[:12],
                compact_positions,
                compact_values,
            )
            new_codes = decode_ternary_patch_tensors(
                old_codes,
                compact_patch,
                expected_base_version=0,
            )
            payload_bytes = compact_patch.payload_bytes
            mode = int(compact_patch.mode != "base243")
        else:
            codec_mode = -1
            (
                mode,
                numel,
                flips,
                payload_bytes,
                expected_code_sum,
                expected_code_abs_sum,
                expected_alpha_bits_sum,
                expected_version_sum,
                expected_carry_bits_sum,
            ) = (int(value) for value in header.tolist())
            if mode == 1:
                if self.composer_id != owner:
                    flip_indices = torch.empty(
                        flips, dtype=torch.int32, device=device
                    )
                    flip_values = torch.empty(
                        flips, dtype=torch.int8, device=device
                    )
                if self.world_size > 1 and flips:
                    dist.broadcast(flip_indices, src=src_rank, group=self.group)
                    dist.broadcast(flip_values, src=src_rank, group=self.group)
                new_codes = old_codes.clone()
                if flips:
                    new_codes.index_copy_(0, flip_indices.long(), flip_values)
            else:
                dense_size = (numel + 3) // 4
                if self.composer_id != owner:
                    dense_payload = torch.empty(
                        dense_size, dtype=torch.uint8, device=device
                    )
                if self.world_size > 1:
                    dist.broadcast(dense_payload, src=src_rank, group=self.group)
                new_codes = self._unpack_dense_codes(dense_payload, numel)
        if numel != int(old_codes.numel()):
            raise RuntimeError("federated ReLoRA code payload shape diverged across ranks")
        alpha_count = self.alpha_count * len(owner_items)
        if self.composer_id != owner:
            owner_alphas = torch.empty(alpha_count, dtype=torch.float32, device=device)
        if self.world_size > 1 and alpha_count:
            dist.broadcast(owner_alphas, src=src_rank, group=self.group)
        if self.composer_id != owner:
            owner_versions = torch.empty(
                len(owner_items), 2, dtype=torch.int64, device=device
            )
        if self.world_size > 1 and owner_items:
            dist.broadcast(owner_versions, src=src_rank, group=self.group)
        if self.composer_id != owner:
            owner_carry_rows = torch.empty(
                len(owner_items),
                self.carry_width,
                dtype=torch.bfloat16,
                device=device,
            )
        if self.world_size > 1 and owner_carry_rows.numel():
            dist.broadcast(owner_carry_rows, src=src_rank, group=self.group)
        alpha_bits = owner_alphas.contiguous().view(torch.int32).to(torch.int64)
        carry_bits = owner_carry_rows.contiguous().view(torch.int16).to(torch.int64)
        observed_checksum = (
            (
                _exact_int64_sum(new_codes)
                if _chunked_code_checksum_enabled()
                else int(new_codes.sum(dtype=torch.int64).item())
            ),
            (
                _exact_int64_sum(new_codes, absolute=True)
                if _chunked_code_checksum_enabled()
                else int(new_codes.abs().sum(dtype=torch.int64).item())
            ),
            int(alpha_bits.sum(dtype=torch.int64).item()),
            int(owner_versions.sum(dtype=torch.int64).item()),
            int(carry_bits.sum(dtype=torch.int64).item()),
        )
        expected_checksum = (
            expected_code_sum,
            expected_code_abs_sum,
            expected_alpha_bits_sum,
            expected_version_sum,
            expected_carry_bits_sum,
        )
        if observed_checksum != expected_checksum:
            raise RuntimeError(
                "federated ReLoRA code/scale/version checksum mismatch: "
                f"expected={expected_checksum} observed={observed_checksum}"
            )
        macro_audit = {
            "sampled_rows": 0,
            **{
                f"lag{lag}_{name}": 0
                for lag in self.runtimes[0].config.macro_flip_audit_lags
                for name in (
                    "observations",
                    "unique_flips",
                    "transitions",
                    "returns",
                    "reversals",
                )
            },
        }
        if advance_versions and self.composer_id == owner:
            macro_audit = self._update_macro_flip_audit(
                owner_items,
                new_codes,
            )
        alpha_relative = (owner_alphas - old_alphas).abs() / old_alphas.abs().clamp_min(
            1e-12
        )
        visible_delta_sq = torch.zeros((), dtype=torch.float32, device=device)
        cursor = 0
        for item_index, item in enumerate(owner_items):
            runtime = self.runtimes[item.runtime_index]
            matrix_numel = runtime.inter * runtime.d_in
            for matrix_offset in range(runtime.matrix_count):
                old_part = old_codes[cursor : cursor + matrix_numel].float()
                new_part = new_codes[cursor : cursor + matrix_numel].float()
                alpha_offset = runtime.alpha_count * item_index
                selection = runtime.alpha_slice(matrix_offset)
                old_alpha = old_alphas[alpha_offset:alpha_offset + runtime.alpha_count][selection]
                new_alpha = owner_alphas[alpha_offset:alpha_offset + runtime.alpha_count][selection]
                if runtime.scale_rows:
                    old_part = old_part.reshape(runtime.scale_rows[matrix_offset], -1)
                    new_part = new_part.reshape_as(old_part)
                    old_alpha, new_alpha = old_alpha[:, None], new_alpha[:, None]
                visible_delta_sq.add_(
                    (new_part * new_alpha - old_part * old_alpha).square().sum()
                )
                cursor += matrix_numel
        wire_metrics: dict[str, int | float] = {
            "mode": mode,
            "codec_mode": codec_mode,
            "flips": flips,
            "numel": numel,
            "flip_rate": float(flips) / max(1, numel),
            "alpha_rel_rms": float(alpha_relative.square().mean().sqrt().item())
            if alpha_count
            else 0.0,
            "alpha_rel_max": float(alpha_relative.max().item())
            if alpha_count
            else 0.0,
            "visible_delta_norm": float(visible_delta_sq.sqrt().item()),
            "code_payload_bytes": payload_bytes,
            "header_bytes": int(header.numel() * header.element_size()),
            "payload_bytes": (
                payload_bytes
                + alpha_count * 4
                + int(owner_versions.numel() * owner_versions.element_size())
                + int(owner_carry_rows.numel() * owner_carry_rows.element_size())
                + int(header.numel() * header.element_size())
            ),
            "checksum_verified": 1,
        }
        wire_metrics.update(
            {f"macro_{key}": value for key, value in macro_audit.items()}
        )
        return (
            new_codes,
            owner_alphas,
            owner_versions,
            owner_carry_rows,
            wire_metrics,
        )

    @torch.no_grad()
    def _broadcast_codes_batched(
        self,
        plans: list[tuple[int, list[_FoldItem]]],
        owner_codes: torch.Tensor | None,
        owner_alphas: torch.Tensor | None,
        owner_carry_rows: torch.Tensor | None,
        *,
        advance_versions: bool,
    ) -> dict[int, tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, int | float],
    ]]:
        """Publish every owner's cohort in two collectives instead of ~6 each.

        The per-owner path is a header broadcast, a host read of that header to
        size the payload, then four to five more broadcasts -- repeated
        ``world_size`` times. Each composer is the sole source for exactly one
        cohort, so the headers form one equal-shaped all_gather, and once every
        header is known every payload length is known too: the code patch,
        scales, versions, and carry concatenate into a single padded byte
        cohort published by one more all_gather. The encoded bytes and the
        decode order are unchanged, so the installed codes are bitwise equal.
        """

        device = self.runtimes[0].state.device
        _load_dense = bool(getattr(self, "_in_checkpoint_load", False))
        compact_wire = (
            self.runtimes[0].config.code_wire_format == "tensor_adaptive"
            and not _load_dense
        )
        header_width = 15 if compact_wire else 9
        by_owner = dict(plans)
        # Reading every owner's cohort up front holds all C cohorts live at
        # once -- the entire 12 GiB routed-code set at the 107B C=8 fold, on
        # top of the equally large `results`. Nothing in this function installs
        # into the packed source (the caller installs from the returned
        # `results`), so no read can observe another owner's write and
        # deferring each read to its point of use is value-identical. Lazily,
        # at most this composer's own cohort plus the one being decoded is
        # resident.
        old_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        lazy_old_state = _lazy_fold_codes_enabled()
        if not lazy_old_state:
            old_state = {
                owner: self._current_codes_and_alphas(items)
                for owner, items in plans
            }

        def old_state_for(owner: int) -> tuple[torch.Tensor, torch.Tensor]:
            cached = old_state.get(owner)
            if cached is not None:
                return cached
            value = self._current_codes_and_alphas(by_owner[owner])
            old_state[owner] = value
            return value

        header = torch.zeros(header_width, dtype=torch.int64, device=device)
        code_payload = torch.empty(0, dtype=torch.uint8, device=device)
        mine = by_owner.get(self.composer_id)
        if mine is not None:
            assert owner_codes is not None and owner_alphas is not None
            old_codes, old_alphas = old_state_for(self.composer_id)
            if owner_carry_rows is None:
                owner_carry_rows = torch.empty(
                    len(mine), self.carry_width, dtype=torch.bfloat16, device=device
                )
            if not bool(torch.isfinite(owner_alphas).all()):
                raise FloatingPointError("non-finite federated ReLoRA scale payload")
            if owner_carry_rows.shape != (len(mine), self.carry_width):
                raise RuntimeError("canonical carry payload shape mismatch")
            if owner_carry_rows.numel() and not bool(
                torch.isfinite(owner_carry_rows).all()
            ):
                raise FloatingPointError("non-finite canonical carry payload")
            version_rows = []
            for item_index, item in enumerate(mine):
                runtime = self.runtimes[item.runtime_index]
                window = slice(
                    self.alpha_count * item_index,
                    self.alpha_count * (item_index + 1),
                )
                alpha_changed = bool(
                    torch.any(owner_alphas[window] != old_alphas[window])
                )
                version_rows.append(
                    (
                        int(runtime.base_versions[item.expert_id])
                        + int(advance_versions),
                        int(runtime.scale_versions[item.expert_id])
                        + int(advance_versions and alpha_changed),
                    )
                )
            owner_versions = torch.tensor(
                version_rows, dtype=torch.int64, device=device
            )
            alpha_bits = owner_alphas.contiguous().view(torch.int32).to(torch.int64)
            carry_bits = owner_carry_rows.contiguous().view(torch.int16).to(torch.int64)
            checksum = torch.stack(
                (
                    _code_checksum_sum(owner_codes),
                    _code_checksum_sum(owner_codes, absolute=True),
                    alpha_bits.sum(dtype=torch.int64),
                    owner_versions.sum(dtype=torch.int64),
                    carry_bits.sum(dtype=torch.int64),
                )
            )
            if compact_wire:
                from mesh.runtime.ternary_patch_codec import (
                    encode_ternary_patch_tensors,
                )

                compact_patch = encode_ternary_patch_tensors(
                    old_codes, owner_codes, base_version=0, new_version=1
                )
                header[:12].copy_(compact_patch.header_tensor(device=device))
                header[12:15].copy_(checksum[2:])
                code_payload = torch.cat(
                    (
                        compact_patch.positions.reshape(-1).view(torch.uint8),
                        compact_patch.values.reshape(-1).view(torch.uint8),
                    )
                )
            else:
                flip_indices = self._code_flip_indices(old_codes, owner_codes)
                flips = int(flip_indices.numel())
                sparse = flips <= int(
                    old_codes.numel()
                    * self.runtimes[0].config.sparse_flip_threshold
                )
                if _load_dense:
                    sparse = False
                if sparse:
                    flip_values = owner_codes.index_select(0, flip_indices.long())
                    payload_bytes = flips * 5
                    mode = 1
                    code_payload = torch.cat(
                        (
                            flip_indices.contiguous().view(torch.uint8),
                            flip_values.contiguous().view(torch.uint8),
                        )
                    )
                else:
                    dense = self._pack_dense_codes(owner_codes)
                    payload_bytes = int(dense.numel())
                    mode = 0
                    code_payload = dense.contiguous().view(torch.uint8)
                header[:4].copy_(
                    torch.tensor(
                        [mode, old_codes.numel(), flips, payload_bytes],
                        dtype=torch.int64,
                        device=device,
                    )
                )
                header[4:9].copy_(checksum)
            # int64 versions lead the tail and the code patch is padded to an
            # 8-byte boundary so every field can be reinterpreted in place on
            # the receiver without a realigning copy.
            pad = (-code_payload.numel()) % 8
            code_payload = torch.cat(
                (
                    code_payload,
                    torch.zeros(pad, dtype=torch.uint8, device=device),
                    owner_versions.contiguous().reshape(-1).view(torch.uint8),
                    owner_alphas.contiguous().reshape(-1).view(torch.uint8),
                    owner_carry_rows.contiguous().reshape(-1).view(torch.uint8),
                )
            )

        headers = torch.empty(
            self.world_size * header_width, dtype=torch.int64, device=device
        )
        dist.all_gather_into_tensor(headers, header, group=self.group)
        headers = headers.view(self.world_size, header_width).tolist()

        def code_bytes(owner: int) -> int:
            words = headers[owner]
            if compact_wire:
                return int(words[6]) + int(words[7])
            if int(words[0]) == 1:
                return int(words[2]) * 5
            return (int(words[1]) + 3) // 4

        def tail_bytes(owner: int) -> int:
            count = len(by_owner.get(owner, ()))
            return (
                self.alpha_count * count * 4
                + count * 2 * 8
                + count * self.carry_width * 2
            )

        def tail_offset(owner: int) -> int:
            length = code_bytes(owner)
            return length + (-length) % 8

        sizes = [
            tail_offset(owner) + tail_bytes(owner)
            for owner in range(self.world_size)
        ]
        stride = max(sizes) if sizes else 0
        stride += (-stride) % 8
        cohort = torch.empty(
            self.world_size * stride, dtype=torch.uint8, device=device
        )
        if stride:
            slot = torch.zeros(stride, dtype=torch.uint8, device=device)
            if code_payload.numel():
                slot[: code_payload.numel()] = code_payload
            dist.all_gather_into_tensor(cohort, slot, group=self.group)
        cohort = cohort.view(self.world_size, stride)

        results: dict[int, tuple] = {}
        for owner, owner_items in plans:
            old_codes, old_alphas = old_state_for(owner)
            words = headers[owner]
            payload = cohort[owner]
            body = payload[: code_bytes(owner)]
            tail = payload[tail_offset(owner) : tail_offset(owner) + tail_bytes(owner)]
            count = len(owner_items)
            alpha_count = self.alpha_count * count
            versions = tail[: count * 16].view(torch.int64).reshape(count, 2)
            cursor = count * 16
            alphas = tail[cursor : cursor + alpha_count * 4].view(torch.float32)
            cursor += alpha_count * 4
            carry = (
                tail[cursor : cursor + count * self.carry_width * 2]
                .view(torch.bfloat16)
                .reshape(count, self.carry_width)
            )
            if compact_wire:
                from mesh.runtime.ternary_patch_codec import (
                    decode_ternary_patch_tensors,
                    tensor_ternary_patch_from_header,
                )

                codec_mode = int(words[1])
                numel = int(words[2])
                flips = int(words[3])
                position_bytes = int(words[6])
                expected = tuple(int(words[index]) for index in (10, 11, 12, 13, 14))
                compact_patch = tensor_ternary_patch_from_header(
                    torch.tensor(words[:12], dtype=torch.int64, device=device),
                    body[:position_bytes].contiguous(),
                    body[position_bytes:].contiguous(),
                )
                new_codes = decode_ternary_patch_tensors(
                    old_codes, compact_patch, expected_base_version=0
                )
                payload_bytes = compact_patch.payload_bytes
                mode = int(compact_patch.mode != "base243")
            else:
                codec_mode = -1
                mode, numel, flips, payload_bytes = (int(value) for value in words[:4])
                expected = tuple(int(value) for value in words[4:9])
                if mode == 1:
                    new_codes = old_codes.clone()
                    if flips:
                        indices = body[: flips * 4].contiguous().view(torch.int32)
                        values = body[flips * 4 :].contiguous().view(torch.int8)
                        new_codes.index_copy_(0, indices.long(), values)
                else:
                    new_codes = self._unpack_dense_codes(body.contiguous(), numel)
            if numel != int(old_codes.numel()):
                raise RuntimeError(
                    "federated ReLoRA code payload shape diverged across ranks"
                )
            observed = torch.stack(
                (
                    _code_checksum_sum(new_codes),
                    _code_checksum_sum(new_codes, absolute=True),
                    alphas.contiguous().view(torch.int32).to(torch.int64).sum(),
                    versions.sum(dtype=torch.int64),
                    carry.contiguous().view(torch.int16).to(torch.int64).sum(),
                )
            ).tolist()
            if tuple(int(value) for value in observed) != expected:
                raise RuntimeError(
                    "federated ReLoRA code/scale/version checksum mismatch: "
                    f"expected={expected} observed={tuple(observed)}"
                )
            macro_audit = {
                "sampled_rows": 0,
                **{
                    f"lag{lag}_{name}": 0
                    for lag in self.runtimes[0].config.macro_flip_audit_lags
                    for name in (
                        "observations",
                        "unique_flips",
                        "transitions",
                        "returns",
                        "reversals",
                    )
                },
            }
            if advance_versions and self.composer_id == owner:
                macro_audit = self._update_macro_flip_audit(owner_items, new_codes)
            alpha_relative = (alphas - old_alphas).abs() / old_alphas.abs().clamp_min(
                1e-12
            )
            visible_delta_sq = torch.zeros((), dtype=torch.float32, device=device)
            cursor = 0
            for item_index, item in enumerate(owner_items):
                runtime = self.runtimes[item.runtime_index]
                matrix_numel = runtime.inter * runtime.d_in
                for matrix_offset in range(runtime.matrix_count):
                    old_part = old_codes[cursor : cursor + matrix_numel].float()
                    new_part = new_codes[cursor : cursor + matrix_numel].float()
                    alpha_offset = runtime.alpha_count * item_index
                    selection = runtime.alpha_slice(matrix_offset)
                    new_alpha = alphas[alpha_offset:alpha_offset + runtime.alpha_count][selection]
                    old_alpha = old_alphas[alpha_offset:alpha_offset + runtime.alpha_count][selection]
                    if runtime.scale_rows:
                        old_part = old_part.reshape(runtime.scale_rows[matrix_offset], -1)
                        new_part = new_part.reshape_as(old_part)
                        old_alpha, new_alpha = old_alpha[:, None], new_alpha[:, None]
                    visible_delta_sq.add_(
                        (
                            new_part * new_alpha
                            - old_part * old_alpha
                        )
                        .square()
                        .sum()
                    )
                    cursor += matrix_numel
            wire_metrics: dict[str, int | float] = {
                "mode": mode,
                "codec_mode": codec_mode,
                "flips": flips,
                "numel": numel,
                "flip_rate": float(flips) / max(1, numel),
                "alpha_rel_rms": float(alpha_relative.square().mean().sqrt().item())
                if alpha_count
                else 0.0,
                "alpha_rel_max": float(alpha_relative.max().item())
                if alpha_count
                else 0.0,
                "visible_delta_norm": float(visible_delta_sq.sqrt().item()),
                "code_payload_bytes": payload_bytes,
                "header_bytes": header_width * 8,
                "payload_bytes": (
                    payload_bytes
                    + alpha_count * 4
                    + count * 2 * 8
                    + count * self.carry_width * 2
                    + header_width * 8
                ),
                "checksum_verified": 1,
            }
            wire_metrics.update(
                {f"macro_{key}": value for key, value in macro_audit.items()}
            )
            results[owner] = (
                new_codes,
                alphas,
                versions,
                carry,
                wire_metrics,
            )
            if lazy_old_state:
                # This owner's prior codes are never read again; drop the
                # cohort so the next iteration's read replaces it rather than
                # adding to it.
                old_state.pop(owner, None)
        return results

    @torch.no_grad()
    def prepare_code_install(
        self,
        owner_items: list[_FoldItem],
        new_codes: torch.Tensor,
        alphas: torch.Tensor,
        versions: torch.Tensor,
        carry_rows: torch.Tensor,
        *,
        advance_versions: bool,
        allow_version_jump: bool = False,
        stream: torch.cuda.Stream | None = None,
        record_event: bool = True,
    ) -> PreparedFederatedCodeInstall:
        """Decode and repack a complete cohort without changing live state."""

        device = self.runtimes[0].state.device
        matrix_numel = self.runtimes[0].inter * self.runtimes[0].d_in
        expected_numel = len(owner_items) * self.matrix_count * matrix_numel
        if int(new_codes.numel()) != expected_numel:
            raise RuntimeError(
                "federated ReLoRA code payload was not consumed exactly"
            )
        code_rows = new_codes.reshape(
            len(owner_items), self.matrix_count, matrix_numel
        )
        alpha_rows = alphas.reshape(len(owner_items), self.alpha_count)
        if carry_rows.shape != (len(owner_items), self.carry_width):
            raise RuntimeError("canonical carry install payload has the wrong shape")
        prepared_runtime_rows: list[_PreparedRuntimeCodeRows] = []
        for runtime_index, members in self._runtime_groups(owner_items):
            runtime = self.runtimes[runtime_index]
            state = runtime.state
            positions = torch.tensor(
                [position for position, _item in members],
                dtype=torch.long,
                device=device,
            )
            local_ids = torch.tensor(
                [state.lid_of[item.expert_id] for _position, item in members],
                dtype=torch.long,
                device=device,
            )
            selected_codes = code_rows.index_select(0, positions)
            selected_alphas = alpha_rows.index_select(0, positions)
            if runtime.scale_rows:
                selected_alphas = selected_alphas.half().float()
            selected_carry = carry_rows.index_select(0, positions)
            # ae65 postmortem tripwire: two nodes died when a bank alpha went
            # non-positive AFTER decode validation passed, so the corruption
            # is in this post-decode device plumbing or an out-of-band stomp.
            # Validate at the staging boundary (side stream, off the step
            # path) so a recurrence names the WRITER, not a later capture.
            if not bool((selected_alphas > 0).all()) or not bool(
                torch.isfinite(selected_alphas).all()
            ):
                raise RuntimeError(
                    "prepare_code_install staged non-positive alphas for "
                    f"experts {[item.expert_id for _p, item in members]} "
                    f"runtime={runtime_index}: "
                    f"{selected_alphas.detach().cpu().tolist()}"
                )
            projection_codes = {
                projection: selected_codes[:, matrix_index].reshape(
                    -1,
                    runtime.d_in if projection == "down" else runtime.inter,
                    runtime.inter if projection == "down" else runtime.d_in,
                )
                for matrix_index, projection in enumerate(runtime.projection_names)
            }
            legacy_codes = None
            if hasattr(state, "prepare_ternary_rows"):
                prepared = state.prepare_ternary_rows(
                    local_ids,
                    projection_codes["up"],
                    projection_codes["down"],
                    projection_codes.get("gate"),
                    stream=stream,
                    record_event=record_event,
                )
            else:
                # Minimal test/diagnostic states retain the old immediate API.
                prepared = None
                legacy_codes = (
                    projection_codes["up"],
                    projection_codes["down"],
                    projection_codes.get("gate"),
                )
            prepared_runtime_rows.append(
                _PreparedRuntimeCodeRows(
                    runtime_index=runtime_index,
                    positions=positions,
                    local_ids=local_ids,
                    selected_alphas=selected_alphas,
                    selected_carry=selected_carry,
                    rows=prepared,
                    legacy_codes=legacy_codes,
                )
            )
        # One device read for the cohort: the per-item `.item()` pair below was
        # two host syncs per expert, i.e. hundreds per fold step.
        version_pairs = versions.tolist()
        for item_index, item in enumerate(owner_items):
            runtime = self.runtimes[item.runtime_index]
            expected_base = int(runtime.base_versions[item.expert_id]) + int(
                advance_versions
            )
            next_base = int(version_pairs[item_index][0])
            next_scale = int(version_pairs[item_index][1])
            current_scale = int(runtime.scale_versions[item.expert_id])
            if allow_version_jump:
                # >= not >: the checkpoint-load synchronize broadcasts to
                # every composer on the node INCLUDING the owner, whose local
                # version already equals the broadcast version.
                base_valid = next_base >= int(runtime.base_versions[item.expert_id])
                scale_valid = next_scale >= current_scale
                if (
                    (not base_valid or not scale_valid)
                    and self._in_checkpoint_load
                    and self._owner_local_src(self._owner(item)) is not None
                    and self.composer_id != self._owner(item)
                ):
                    # ON-NODE OWNER REBUILD, receiver AHEAD (WP10 round 8):
                    # the owner's save predates a fold it had already
                    # published and this sibling installed. The owner's
                    # masters are the authority its next fold starts from;
                    # a sibling keeping the newer bank would fork at that
                    # fold, and the relay re-delivers the published version
                    # to both. Adopt the owner's rebuild, count it, say so.
                    count = getattr(self, "offnode_code_sync_downgraded", 0) + 1
                    self.offnode_code_sync_downgraded = count
                    if count <= 8 or count % 100 == 0:
                        print(
                            "[federated-relora] checkpoint-load rebuild: "
                            f"layer {runtime.layer_ordinal} expert "
                            f"{item.expert_id} local base="
                            f"{int(runtime.base_versions[item.expert_id])} "
                            f"scale={current_scale} -> on-node owner base="
                            f"{next_base} scale={next_scale}; adopting the "
                            f"owner's rebuilt bank (total this rank: {count})",
                            flush=True,
                        )
                    base_valid = True
                    scale_valid = True
                if (
                    (not base_valid or not scale_valid)
                    and self._in_checkpoint_load
                    and self._accept_base_downgrade_token
                ):
                    # Recovery valve (2026-08-08 stream-loss aftermath): ranks
                    # that sat pinned in repair_required saved LOCAL version
                    # claims ahead of the fleet-authoritative canonical
                    # table, so the checkpoint itself is internally
                    # inconsistent. Restoring coherence means accepting the
                    # authoritative (lower) version; the post-resume keyframe
                    # pump then re-anchors every key forward. Structurally
                    # confined to checkpoint-load synchronize (the fold path
                    # never sets _in_checkpoint_load) and consumed by the
                    # first load whether or not it fires. LIMITATION: this
                    # can only fire where a LOWER authoritative version
                    # reaches this install -- the on-node owner broadcast.
                    # The off-node bank restore feeds this install the
                    # consumer's OWN stored version, so an off-node
                    # consumer-ahead checkpoint never reaches this branch;
                    # such checkpoints need the schema-10 validated banks,
                    # which also refuse this valve entirely.
                    count = getattr(self, "_base_downgrades_accepted", 0) + 1
                    self._base_downgrades_accepted = count
                    print(
                        "[base-downgrade-recovery] accepting authoritative "
                        f"DOWNGRADE for layer {runtime.layer_ordinal} expert "
                        f"{item.expert_id}: local base="
                        f"{int(runtime.base_versions[item.expert_id])} scale="
                        f"{current_scale} -> authoritative base={next_base} "
                        f"scale={next_scale} (total this rank: {count})",
                        flush=True,
                    )
                    base_valid = True
                    scale_valid = True
            else:
                base_valid = next_base == expected_base
                scale_valid = (
                    next_scale >= current_scale
                    and next_scale
                    <= current_scale + int(advance_versions)
                )
            if not base_valid:
                raise RuntimeError(
                    f"federated ReLoRA base version jump for layer "
                    f"{runtime.layer_ordinal} expert {item.expert_id}: "
                    f"expected {'>=' + str(int(runtime.base_versions[item.expert_id])) if allow_version_jump else expected_base}, "
                    f"got {next_base}"
                )
            if not scale_valid:
                raise RuntimeError(
                    f"federated ReLoRA scale version jump for layer "
                    f"{runtime.layer_ordinal} expert {item.expert_id}: "
                    f"current {current_scale}, got {next_scale}"
                )
        _versions_list = versions.tolist()
        for _member in prepared_runtime_rows:
            # Cache the D2H reads on the PREPARE stream: commit must never
            # sync the default stream (measured 82ms/step across ~77
            # activations).
            object.__setattr__(
                _member, "positions_list", _member.positions.tolist()
            )
            object.__setattr__(
                _member,
                "local_ids_list",
                [int(v) for v in _member.local_ids.tolist()],
            )
        _prepared_out = PreparedFederatedCodeInstall(
            owner_items=tuple(owner_items),
            runtime_rows=tuple(prepared_runtime_rows),
            versions=versions,
            advance_versions=bool(advance_versions),
        )
        object.__setattr__(_prepared_out, "versions_list", _versions_list)
        return _prepared_out

    @torch.no_grad()
    def merge_prepared_code_installs(
        self,
        prepared_list,
    ) -> "PreparedFederatedCodeInstall":
        """Concatenate prepared installs into ONE cohort commit.

        Pure data plumbing: every tensor field cats along dim 0, positions
        offset by each artifact's owner_items base, and all side-stream
        fences are consolidated onto the compute stream here so the merged
        object needs none.
        """
        import torch as _torch

        if len(prepared_list) == 1:
            return prepared_list[0]
        device = self.runtimes[0].state.device
        current = (
            _torch.cuda.current_stream(device)
            if device.type == "cuda"
            else None
        )
        owner_items: list = []
        versions_parts = []
        versions_lists: list = []
        by_runtime: dict = {}
        for prepared in prepared_list:
            base = len(owner_items)
            owner_items.extend(prepared.owner_items)
            versions_parts.append(prepared.versions)
            vlist = getattr(prepared, "versions_list", None)
            versions_lists.extend(
                vlist if vlist is not None else prepared.versions.tolist()
            )
            for member in prepared.runtime_rows:
                rows = member.rows
                if rows is not None and current is not None:
                    if rows.ready_event is not None:
                        current.wait_event(rows.ready_event)
                    elif rows.prepare_stream is not None:
                        current.wait_stream(rows.prepare_stream)
                    for staged in rows.tensors():
                        if staged.is_cuda:
                            staged.record_stream(current)
                if current is not None:
                    # Aux tensors were allocated on the prepare side stream;
                    # the cats below consume them here. record_stream keeps
                    # their storage from being recycled under the queued cat
                    # (the ae65 exact-zero-alphas class). versions included:
                    # commit reads the host versions_list today, but nothing
                    # enforces that forever.
                    if prepared.versions.is_cuda:
                        prepared.versions.record_stream(current)
                    for _aux in (
                        member.selected_alphas,
                        member.selected_carry,
                        member.positions,
                        member.local_ids,
                    ):
                        if _aux is not None and _aux.is_cuda:
                            _aux.record_stream(current)
                    if member.legacy_codes is not None:
                        for _aux in member.legacy_codes:
                            if _aux is not None and _aux.is_cuda:
                                _aux.record_stream(current)
                by_runtime.setdefault(member.runtime_index, []).append(
                    (base, member)
                )
        merged_rows = []
        for runtime_index, members in by_runtime.items():
            positions = _torch.cat(
                [base + m.positions for base, m in members]
            )
            local_ids = _torch.cat([m.local_ids for _b, m in members])
            alphas = _torch.cat([m.selected_alphas for _b, m in members])
            carry = _torch.cat([m.selected_carry for _b, m in members])
            rows0 = members[0][1].rows
            merged_prepared_rows = None
            legacy = None
            if rows0 is None:
                legacy_parts = [m.legacy_codes for _b, m in members]
                legacy = tuple(
                    _torch.cat([part[i] for part in legacy_parts])
                    if legacy_parts[0][i] is not None
                    else None
                    for i in range(3)
                )
            else:
                import dataclasses as _dc

                field_values = {}
                for field in _dc.fields(rows0):
                    name = field.name
                    v0 = getattr(rows0, name)
                    if name in ("ready_event", "prepare_stream"):
                        field_values[name] = None
                        continue
                    if isinstance(v0, _torch.Tensor):
                        field_values[name] = _torch.cat(
                            [getattr(m.rows, name) for _b, m in members]
                        )
                    elif isinstance(v0, dict):
                        field_values[name] = {
                            k: _torch.cat(
                                [getattr(m.rows, name)[k] for _b, m in members]
                            )
                            for k in v0
                        }
                    elif v0 is None:
                        field_values[name] = None
                    else:
                        field_values[name] = v0
                merged_prepared_rows = type(rows0)(**field_values)
            merged_rows.append(
                _PreparedRuntimeCodeRows(
                    runtime_index=runtime_index,
                    positions=positions,
                    local_ids=local_ids,
                    selected_alphas=alphas,
                    selected_carry=carry,
                    rows=merged_prepared_rows,
                    legacy_codes=legacy,
                )
            )
            # Derive the host caches from the members' own caches when every
            # member carries them (prepare and split always set them): the
            # .tolist() fallback is a default-stream sync on the TRAINING
            # thread, which is exactly what these caches exist to avoid.
            _pos_lists = [
                getattr(m, "positions_list", None) for _b, m in members
            ]
            _lid_lists = [
                getattr(m, "local_ids_list", None) for _b, m in members
            ]
            object.__setattr__(
                merged_rows[-1],
                "positions_list",
                (
                    [
                        base + p
                        for (base, _m), plist in zip(members, _pos_lists)
                        for p in plist
                    ]
                    if all(plist is not None for plist in _pos_lists)
                    else positions.tolist()
                ),
            )
            object.__setattr__(
                merged_rows[-1],
                "local_ids_list",
                (
                    [v for llist in _lid_lists for v in llist]
                    if all(llist is not None for llist in _lid_lists)
                    else [int(v) for v in local_ids.tolist()]
                ),
            )
        merged = PreparedFederatedCodeInstall(
            owner_items=tuple(owner_items),
            runtime_rows=tuple(merged_rows),
            versions=_torch.cat(versions_parts),
            advance_versions=all(
                bool(prepared.advance_versions) for prepared in prepared_list
            ),
        )
        object.__setattr__(merged, "versions_list", versions_lists)
        return merged

    def split_code_install(
        self,
        prepared: PreparedFederatedCodeInstall,
    ) -> tuple[PreparedFederatedCodeInstall, ...]:
        """Per-member installs from one batched preparation (merge's inverse).

        A coalesced prepare batches many experts through one packing pass,
        but the receiver's contract is per-member: versions chain per key
        and one member can be invalidated while its groupmates activate.
        Every split is a dim-0 view sharing the batch's storage and ready
        event, and the host-side caches are sliced rather than re-read, so
        no device sync happens here and cohort activation can merge the
        splits straight back into one commit.
        """

        if len(prepared.owner_items) == 1:
            return (prepared,)
        # Host-side replay of the grouping that laid out the batched
        # tensors -- same helper, same ordering, no device reads.
        groups = self._runtime_groups(list(prepared.owner_items))
        rows_by_runtime = {
            member.runtime_index: member for member in prepared.runtime_rows
        }
        locator: dict[int, tuple[int, int]] = {}
        for runtime_index, group_members in groups:
            for row_index, (position, _item) in enumerate(group_members):
                locator[position] = (runtime_index, row_index)
        versions_list = getattr(prepared, "versions_list", None)
        if versions_list is None:
            versions_list = prepared.versions.tolist()
        zero = getattr(self, "_split_zero_position", None)
        if zero is None or zero.device != self.runtimes[0].state.device:
            zero = torch.zeros(
                1, dtype=torch.long, device=self.runtimes[0].state.device
            )
            self._split_zero_position = zero
        splits: list[PreparedFederatedCodeInstall] = []
        for position, item in enumerate(prepared.owner_items):
            runtime_index, row_index = locator[position]
            group = rows_by_runtime[runtime_index]
            group_lids = getattr(group, "local_ids_list", None)
            legacy = group.legacy_codes
            member = _PreparedRuntimeCodeRows(
                runtime_index=runtime_index,
                # Shared read-only zero: the member is alone in its install,
                # so its cohort position is 0. merge() adds offsets into a
                # NEW tensor and commit reads the cached list, so sharing
                # one tensor across members is safe.
                positions=zero,
                local_ids=group.local_ids[row_index : row_index + 1],
                selected_alphas=group.selected_alphas[
                    row_index : row_index + 1
                ],
                selected_carry=group.selected_carry[row_index : row_index + 1],
                rows=(
                    None
                    if group.rows is None
                    else group.rows.select_row(row_index)
                ),
                legacy_codes=(
                    None
                    if legacy is None
                    else tuple(
                        None
                        if projection is None
                        else projection[row_index : row_index + 1]
                        for projection in legacy
                    )
                ),
            )
            object.__setattr__(member, "positions_list", [0])
            if group_lids is not None:
                object.__setattr__(
                    member, "local_ids_list", [group_lids[row_index]]
                )
            split = PreparedFederatedCodeInstall(
                owner_items=(item,),
                runtime_rows=(member,),
                versions=prepared.versions[position : position + 1],
                advance_versions=prepared.advance_versions,
            )
            object.__setattr__(
                split, "versions_list", [versions_list[position]]
            )
            splits.append(split)
        return tuple(splits)

    @torch.no_grad()
    def commit_code_install(
        self,
        prepared: PreparedFederatedCodeInstall,
        *,
        require_ready: bool = True,
    ) -> bool:
        """Atomically commit one fully prepared cohort at a model boundary."""

        if require_ready and not prepared.is_ready():
            return False
        # Pre-install CONTENT checksums for barrier-armed keys (round-4 #3):
        # the adapter reset below must fire only on a GENUINE content change.
        # A higher-version keyframe with identical content (zero-function
        # fold) must clear the barrier WITHOUT discarding a valid adapter.
        # scale_version=0 on both sides makes the compare version-blind.
        pre_repair_content: dict[tuple[int, int], str] = {}
        if self.unrepaired_offnode_keys:
            for item in prepared.owner_items:
                repair_key = (item.runtime_index, item.expert_id)
                if repair_key in self.unrepaired_offnode_keys:
                    pre_repair_content[repair_key] = (
                        self._expert_content_checksum(item)
                    )
        # Pre-mutation pass. The aux tensors (alphas/carry/positions/ids)
        # are allocated on the prepare side stream: record_stream them onto
        # the commit stream, or the allocator recycles their blocks under
        # the queued index_copy_ and the delayed copy reads recycled bytes
        # (exact zeros) into the live bank. Then order this stream after the
        # prepare work and validate every member's alphas BEFORE any live
        # mutation, so a poisoned cohort cannot leave new codes paired with
        # old alphas.
        _commit_device = self.runtimes[0].state.device
        if _commit_device.type == "cuda":
            _commit_stream = torch.cuda.current_stream(_commit_device)
            for member in prepared.runtime_rows:
                rows = member.rows
                if rows is not None:
                    if getattr(rows, "ready_event", None) is not None:
                        _commit_stream.wait_event(rows.ready_event)
                    elif getattr(rows, "prepare_stream", None) is not None:
                        _commit_stream.wait_stream(rows.prepare_stream)
                for _tensor in (
                    member.selected_alphas,
                    member.selected_carry,
                    member.positions,
                    member.local_ids,
                ):
                    if _tensor is not None and _tensor.is_cuda:
                        _tensor.record_stream(_commit_stream)
                if member.legacy_codes is not None:
                    for _tensor in member.legacy_codes:
                        if _tensor is not None and _tensor.is_cuda:
                            _tensor.record_stream(_commit_stream)
        for member in prepared.runtime_rows:
            if not bool((member.selected_alphas > 0).all()) or not bool(
                torch.isfinite(member.selected_alphas).all()
            ):
                raise RuntimeError(
                    "commit_code_install would write non-positive alphas for "
                    f"experts {[item.expert_id for item in prepared.owner_items]} "
                    f"runtime={member.runtime_index}: "
                    f"{member.selected_alphas.detach().cpu().tolist()}"
                )
        for member in prepared.runtime_rows:
            runtime = self.runtimes[member.runtime_index]
            state = runtime.state
            if member.rows is None:
                assert member.legacy_codes is not None
                state.update_ternary_rows(
                    member.local_ids,
                    member.legacy_codes[0],
                    member.legacy_codes[1],
                    member.legacy_codes[2],
                )
            else:
                committed = state.commit_prepared_ternary_rows(
                    member.rows,
                    require_ready=False,
                )
                if not committed:
                    raise RuntimeError(
                        "prepared expert rows changed readiness during commit"
                    )
            for matrix_index, projection in enumerate(runtime.projection_names):
                alpha = getattr(
                    state, "a_dn" if projection == "down" else f"a_{projection}"
                )
                alpha.index_copy_(
                    0,
                    member.local_ids,
                    member.selected_alphas[:, runtime.alpha_slice(matrix_index)].to(alpha.dtype),
                )
            _positions = getattr(member, "positions_list", None)
            if _positions is None:
                _positions = member.positions.tolist()
            runtime.install_carry_rows(
                [
                    int(prepared.owner_items[position].expert_id)
                    for position in _positions
                ],
                member.selected_carry,
            )
            if getattr(state, "_w_cache", None) is not None:
                _lids = getattr(member, "local_ids_list", None)
                if _lids is None:
                    _lids = [int(value) for value in member.local_ids.tolist()]
                state.refresh_dequant_rows(_lids)

        # start023 row 95 (2026-09-09): the bank writes above are QUEUED on the
        # commit stream while the version bumps below are immediate on the
        # CPU. A reader on another stream (transport prepare workers, the
        # evidence capture side stream) that read the bumped version and
        # gathered the bank before the queued writes landed cached a torn
        # (version, checksum) pair -- every later evidence row shipped the
        # OLD content's checksum under the NEW version (owners rejected them
        # as wrong-base and re-minted keyframes), and patch prepares failed
        # their base check. Publish an event covering the writes BEFORE any
        # version moves, and bump the per-expert install epoch first so a
        # straddling reader can tell.
        if _commit_device.type == "cuda":
            _install_event = torch.cuda.Event()
            _install_event.record(_commit_stream)
            self._last_install_event = _install_event
        version_pairs = getattr(prepared, "versions_list", None)
        if version_pairs is None:
            version_pairs = prepared.versions.tolist()
        for item_index, item in enumerate(prepared.owner_items):
            runtime = self.runtimes[item.runtime_index]
            old_base = int(runtime.base_versions[item.expert_id])
            old_scale = int(runtime.scale_versions[item.expert_id])
            new_base = int(version_pairs[item_index][0])
            new_scale = int(version_pairs[item_index][1])
            _epochs = getattr(runtime, "install_epochs", None)
            if _epochs is not None:
                _epochs[item.expert_id] += 1
            runtime.base_versions[item.expert_id] = new_base
            if new_base > old_base:
                pinned = runtime.pending_quantizer_policy.get(item.expert_id)
                # The pin is (restart-epoch marker, policy): a pin taken in a
                # different ReLoRA restart epoch than the install is not this
                # fold's policy (T2 review r2/r3 N3): skip it, do not apply.
                # Folds within one restart epoch share the marker.
                installing_fold = int(runtime.epochs[item.expert_id]) + 1
                policy = (
                    pinned[1]
                    if pinned is not None and (pinned[0] is None or int(pinned[0]) == installing_fold)
                    else None
                )
                if policy is not None and policy.support_decay and item.expert_id in runtime.owner_expert_ids:
                    # The install is the successful fold's model-safe boundary.
                    # Fence background owner updates before touching FP32 masters.
                    from mesh.model.quantizer_policy import decay_nonkept_pairs
                    self._fence_owner_masters()
                    local_id = runtime.state.lid_of[item.expert_id]
                    for projection in runtime.projection_names:
                        suffix = 'dn' if projection == 'down' else projection
                        master = getattr(runtime.state, 'masters_' + suffix)[local_id]
                        codes = _resident_code_row(runtime.state, local_id, projection)
                        decay_nonkept_pairs(master, codes, policy.support_decay)
                runtime.pending_quantizer_policy.pop(item.expert_id, None)
                if item.expert_id in runtime.owner_expert_ids:
                    self._record_pair_support(runtime, item)
            runtime.scale_versions[item.expert_id] = new_scale
            repair_key = (item.runtime_index, item.expert_id)
            if repair_key in self.unrepaired_offnode_keys:
                # An authoritative install is exactly the repair a legacy
                # resume was waiting on: the key's bank is trustworthy
                # again. The adapters are trustworthy only if the install
                # did not actually CHANGE the base content: if it did,
                # every update since the resume was learned against the
                # wrong base, and folding that learning into the repaired
                # master would poison it -- discard the head and its
                # optimizer state. An equal-content install (any version
                # relation) keeps the valid adapter.
                self.unrepaired_offnode_keys.discard(repair_key)
                if self._expert_content_checksum(
                    item
                ) != pre_repair_content.get(repair_key):
                    self._reset_wrong_base_adapters(item)
                else:
                    self.repair_barrier_cleared_without_reset = (
                        getattr(
                            self, "repair_barrier_cleared_without_reset", 0
                        )
                        + 1
                    )
            for listener in self._install_listeners:
                try:
                    listener(
                        item.runtime_index,
                        item.expert_id,
                        old_base,
                        old_scale,
                        new_base,
                        new_scale,
                    )
                except Exception as error:  # noqa: BLE001
                    # Review round-15 P1: the bank and versions are WRITTEN
                    # above; a notification failure must not escape as an
                    # uncommitted install (the receiver would roll its
                    # bookkeeping back over committed bytes). Counted, the
                    # first few printed, the remaining listeners still run.
                    self.install_listener_errors = (
                        int(getattr(self, "install_listener_errors", 0)) + 1
                    )
                    if self.install_listener_errors <= 8:
                        print(
                            "[federated-relora] install listener failed after "
                            f"commit (runtime {item.runtime_index} expert "
                            f"{item.expert_id} v{new_base}): {error!r}",
                            flush=True,
                        )
        # ae65 postmortem tripwire (bank sweep): the staged values above were
        # validated positive, so a non-positive alpha in the bank NOW means an
        # out-of-band writer stomped it (e.g. a mis-sized ternary H2D into the
        # adjacent fp32 scale storage). Sweeping every touched runtime's full
        # scale stacks localizes the stomp to the install that caused it.
        if os.environ.get("MESH_RELORA_ALPHA_SWEEP", "1") == "1":
            for member in prepared.runtime_rows:
                runtime = self.runtimes[member.runtime_index]
                state = runtime.state
                for projection in runtime.projection_names:
                    alpha = getattr(
                        state,
                        "a_dn" if projection == "down" else f"a_{projection}",
                    )
                    if not bool((alpha > 0).all()) or not bool(
                        torch.isfinite(alpha).all()
                    ):
                        _bad = (
                            ((alpha <= 0) | ~torch.isfinite(alpha))
                            .nonzero()
                            .reshape(-1)
                        )
                        _fatal = RuntimeError(
                            "bank alpha corruption after commit: runtime="
                            f"{member.runtime_index} projection={projection} "
                            f"bad_local_ids={_bad.detach().cpu().tolist()[:64]} "
                            f"values={alpha.index_select(0, _bad).detach().cpu().tolist()[:64]} "
                            "installed experts="
                            f"{[item.expert_id for item in prepared.owner_items]}"
                        )
                        # Review round-16: an integrity tripwire is FATAL -- never
                        # a committed-install bookkeeping error the receiver
                        # records and moves past.
                        _fatal.fatal = True  # type: ignore[attr-defined]
                        raise _fatal
        return True

    def install_fence(self) -> None:
        """Order the CALLER's current stream after the last committed bank
        install (start023 row 95). A no-op on the commit stream itself and on
        CPU banks; a cudaStreamWaitEvent elsewhere, taken under the capture
        gate because that call invalidates a running CUDA-graph capture."""

        event = getattr(self, "_last_install_event", None)
        if event is None:
            return
        device = self.runtimes[0].state.device
        if device.type != "cuda":
            return
        from mesh.runtime.capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.background():
            torch.cuda.current_stream(device).wait_event(event)

    def add_install_listener(self, listener) -> None:
        """Register a callback fired after every committed code install."""

        self._install_listeners.append(listener)

    def add_wire_reference_invalidation_listener(self, listener) -> None:
        """Register ``listener(runtime_index, expert_ids)``, fired by
        `invalidate_wire_references` BEFORE the references are dropped."""

        listeners = getattr(self, "_wire_reference_invalidation_listeners", None)
        if listeners is None:
            listeners = self._wire_reference_invalidation_listeners = []
        listeners.append(listener)

    def invalidate_wire_references(self, runtime_index: int, expert_ids) -> None:
        """THE invalidation point for a factor wire reference (F5, start035).

        A row encoded as a DELTA against the reference may still be in flight
        when the reference dies (orphan freeze, per-key quarantine, head
        reset, box-evidence skip). If the owner folds it, its install ACK
        must not try to advance a reference that no longer exists (it raised
        "cannot advance a factor wire reference that was never committed" ->
        CommittedInstallError on ~every learner). The listeners (the async
        bridge) retire every in-flight snapshot of these keys FIRST, so the
        ACK takes the retired arm: the reference stays invalid and the next
        capture ships a lossless absolute.
        """
        ids = [int(expert_id) for expert_id in expert_ids]
        if not ids:
            return
        # Ordering is the safety argument (no shared lock needed here): the
        # listener retires under the bridge's snapshot lock, and the install
        # ACK reads `retired` and the reference and advances it inside ONE
        # hold of that lock -- so the drop below lands either after that ACK
        # completed or after the retirement it would observe.
        for listener in tuple(
            getattr(self, "_wire_reference_invalidation_listeners", ()) or ()
        ):
            listener(int(runtime_index), ids)
        self.runtimes[int(runtime_index)].invalidate_factor_wire_reference(ids)

    @torch.no_grad()
    def _expert_content_checksum(self, item: _FoldItem) -> str:
        """Version-blind full-content hash (codes + alphas + carry)."""
        runtime = self.runtimes[item.runtime_index]
        codes, alphas = self._current_codes_and_alphas([item])
        return federated_expert_state_checksum(
            codes,
            alphas,
            runtime.pack_carry_rows([item.expert_id])[0],
            scale_version=0,
            scale_rows=runtime.scale_rows,
        )

    @torch.no_grad()
    def reset_adapter_head_generation(
        self, runtime_index: int, expert_id: int, *, reason: str
    ) -> None:
        """RESET_HEAD (Review review 3): safe recovery for a sender whose
        owner-side anchor is unrecoverable (stale slot + refused resync).

        Same mechanics as the wrong-base repair reset: the adapter head's B
        factors zero (the head contributes nothing and relearns), anchors
        re-root, the adapter optimizer restarts, the wire reference is
        invalidated, and `pending_anchor_resync` arms `anchor_reset` on the
        next absolute -- which the owner may then legally consume against a
        zeroed slot. Bounded cost: this expert's uncommitted local window.
        """
        self._reset_wrong_base_adapters(
            _FoldItem(int(runtime_index), int(expert_id))
        )
        # RESET_HEAD is the STALE-SLOT escalation: the owner refused a plain
        # absolute, so the next row must be the anchor_reset ABSOLUTE that
        # zeroes the slot -- not a genesis delta (a stale slot refuses
        # those too, wasting a refusal round-trip). Invalidate the genesis
        # reference the reset just committed.
        self.invalidate_wire_references(int(runtime_index), [int(expert_id)])
        self.head_generation_resets = (
            getattr(self, "head_generation_resets", 0) + 1
        )
        if self.head_generation_resets <= 8 or (
            self.head_generation_resets % 100 == 0
        ):
            print(
                "[head-generation-reset] layer runtime "
                f"{int(runtime_index)} expert {int(expert_id)}: {reason}; "
                "adapter head re-seeded, anchor_reset armed (total this "
                f"rank: {self.head_generation_resets})",
                flush=True,
            )

    @torch.no_grad()
    @torch.no_grad()
    def freeze_orphaned_experts(self, runtime_index: int, expert_ids, *, completed_step: int) -> list[int]:
        """Orphan freeze for one layer (USER 2026-09-12): runtime-level freeze
        plus the content-generating state around it -- the adapter optimizer
        moments (a stale moment pushes a zeroed B off zero on the next step)
        and the delta-wire reference (the next capture, after an unfreeze,
        must be an absolute row)."""
        runtime = self.runtimes[int(runtime_index)]
        newly = runtime.freeze_experts(expert_ids, completed_step=int(completed_step))
        for eid in newly:
            self.optimizer.reset_expert_state(runtime, eid)
        if newly:
            self.invalidate_wire_references(int(runtime_index), list(newly))
            self.orphaned_experts_frozen = getattr(self, "orphaned_experts_frozen", 0) + len(newly)
        return newly

    @torch.no_grad()
    def unfreeze_orphaned_experts(self, runtime_index: int, expert_ids, *, completed_step: int) -> list[int]:
        runtime = self.runtimes[int(runtime_index)]
        freed = runtime.unfreeze_experts(expert_ids, completed_step=int(completed_step))
        for eid in freed:
            self.optimizer.reset_expert_state(runtime, eid)
        if freed:
            self.orphaned_experts_unfrozen = getattr(self, "orphaned_experts_unfrozen", 0) + len(freed)
        return freed

    @torch.no_grad()
    def _reset_wrong_base_adapters(self, item: _FoldItem) -> None:
        """Discard one expert's adapter head after a wrong-base repair.

        The bank just snapped from the seed-reverted content to the owner's
        authoritative state; adapter updates accumulated in between were
        learned against the wrong base and must not survive into evidence.
        B factors zero (the head contributes nothing and relearns), anchors
        re-root at the reset head so anchored evidence starts at zero, and
        the adapter optimizer restarts its moments and bias correction.
        """
        runtime = self.runtimes[item.runtime_index]
        expert_id = item.expert_id
        # Arm the Tier-1 holdoff BEFORE the first destructive write (Review
        # ae65 r6): if anything below raises, the zeroed/partially-reset
        # head must already be fenced -- a zero head with no pending bit is
        # exactly the fail-open the collective holdoff exists to prevent.
        # The set stays armed on failure (fail-closed); the caller's
        # fallback path keeps the expert quarantined until an anchor_reset
        # absolute is consumed.
        _pending_resync = getattr(runtime, "pending_anchor_resync", None)
        if _pending_resync is None:
            _pending_resync = set()
            runtime.pending_anchor_resync = _pending_resync
        _pending_resync.add(expert_id)
        # reset_incomplete blocks CAPTURE until the reset finishes: a
        # mid-reset failure otherwise ships a PARTIAL head as a marked
        # fresh-generation absolute, and the owner treats all its remaining
        # pre-reset mass as new learning (Review ae65 r8 #2). Cleared only
        # at the successful end of this function; a retry that completes
        # clears it then.
        _incomplete = getattr(runtime, "reset_incomplete", None)
        if _incomplete is None:
            _incomplete = set()
            runtime.reset_incomplete = _incomplete
        _incomplete.add(expert_id)
        runtime.bump_head_generations([expert_id])
        for _factor_a, factor_b in runtime.factor_pairs:
            factor_b[expert_id].zero_()
        for anchor, parameter in zip(
            runtime.anchors, runtime.parameters, strict=True
        ):
            anchor[expert_id].copy_(parameter[expert_id])
        # Ledger + wire-reference clears, exactly like the normal post-fold
        # head reset (round-4 #1): without them the next row rides the OLD
        # anchor generation -- the owner subtracts its stored per-composer
        # factor anchor from a zero-B row and UNDOES learning already in the
        # repaired base. Zeroed assignment counts take this head's weight
        # out of the merge until it accrues fresh routing; the consumed
        # anchor watermark and the invalidated delta-wire reference make the
        # next capture an absolute, fresh-generation row.
        runtime.assignment_counts[expert_id] = 0
        runtime.anchor_total_assignment_counts[expert_id] = (
            runtime.total_assignment_counts[expert_id]
        )
        runtime.sync_capture_count_pin([expert_id])
        # The adapter optimizer's moments are CONTENT-GENERATING state:
        # stale wrong-base Adam moments push the zeroed B off zero on the
        # next step (Review ae65 r9 #2 probe: 0.028 after one zero-gradient
        # step), and that content would ship as fresh-generation learning.
        # Reset them INSIDE the destructive section.
        self.optimizer.reset_expert_state(runtime, expert_id)
        # HEAD CONTENT (factors, anchors, counts, optimizer moments) is now
        # fully reset -- from here the head is safe to ship as a marked
        # lossless absolute even if the remaining bookkeeping below fails
        # (the marker forces the absolute encode regardless of reference
        # validity, and the owner zeroes the slot before consuming).
        # Clearing the capture block HERE and not at the function end is
        # deliberate: a failure below must not quarantine a correctly-reset
        # head forever (r7 E2E), while a failure ABOVE keeps the block
        # because partial content must never ship (r8 #2, r9 #2).
        runtime.reset_incomplete.discard(expert_id)
        self.invalidate_wire_references(item.runtime_index, [expert_id])
        # Owner-side anchor generation: the ledger clears above cover only
        # THIS rank. The owner's stored per-composer factor anchor predates
        # the reset, so subsequent rows carry `anchor_reset` on the wire
        # (sticky until one is consumed) and the owner zeroes the slot
        # before consuming.
        pending_resync = getattr(runtime, "pending_anchor_resync", None)
        if pending_resync is None:
            pending_resync = set()
            runtime.pending_anchor_resync = pending_resync
        pending_resync.add(expert_id)
        self.wrong_base_adapters_reset += 1
        if self.wrong_base_adapters_reset <= 8 or (
            self.wrong_base_adapters_reset % 100 == 0
        ):
            print(
                "[wrong-base-adapter-reset] repaired layer "
                f"{runtime.layer_ordinal} expert {expert_id}: bank restored "
                "to authoritative state; seed-base adapter head and its "
                "optimizer moments discarded (total this rank: "
                f"{self.wrong_base_adapters_reset})",
                flush=True,
            )

    @torch.no_grad()
    def _install_codes(
        self,
        owner_items: list[_FoldItem],
        new_codes: torch.Tensor,
        alphas: torch.Tensor,
        versions: torch.Tensor,
        carry_rows: torch.Tensor,
        *,
        advance_versions: bool,
        allow_version_jump: bool = False,
    ) -> None:
        """Synchronous harness wrapper; WAN receivers use prepare/commit."""

        prepared = self.prepare_code_install(
            owner_items,
            new_codes,
            alphas,
            versions,
            carry_rows,
            advance_versions=advance_versions,
            allow_version_jump=allow_version_jump,
            record_event=False,
        )
        if not self.commit_code_install(prepared, require_ready=False):
            raise RuntimeError("synchronous federated code install was deferred")

    @torch.no_grad()
    def authoritative_code_digest(self, *, sample_experts: int = 8) -> dict:
        """Digest of this rank's ternary code bank, for cross-node comparison.

        `synchronize_authoritative_codes` skips owners that live on another
        node because no local collective can address them; correctness then
        rests on every composer having built an identical bank from the same
        seed. This turns that from an assumption into a checked fact: every
        rank prints its digest and the launcher refuses to proceed unless all
        composers agree.

        Per (layer, projection) it reports the exact sum and absolute sum over
        every expert -- which catches a different seed, a different quantiser,
        a different scale, or a different expert->slot assignment -- plus the
        same pair for `sample_experts` individual experts, which localises a
        mismatch to a specific expert instead of only proving one exists.

        This is a consistency digest, not a cryptographic hash: it would not
        detect a permutation of identical values within one expert row. That
        is not a failure mode of seeded construction.
        """
        from mesh.runtime.owner_modulus import owner_modulus as _om

        digest: dict = {
            "composer_id": int(self.composer_id),
            "roster": int(self.world_size),
            # Ownership modulus is LAUNCH IDENTITY (Review fleet-plan review
            # P1 #10): a composer defaulting to modulus=roster while the
            # fleet runs modulus<roster routes evidence/state to the wrong
            # owners while still matching the seed digest. The step-0 gate
            # compares full digests, so a mismatch here refuses the launch.
            "owner_modulus": int(_om(self.world_size)),
            "layers": {},
        }
        for runtime_index, runtime in enumerate(self.runtimes):
            local_ids = sorted(
                int(lid) for lid in runtime.state.lid_of.values()
            )
            if not local_ids:
                continue
            layer: dict = {}
            # Chunk the expert axis. `ternary_projection_rows` UNPACKS to int8,
            # so asking for the whole layer at once materialises the full
            # unpacked bank for that projection. Host and device memory are the
            # recurring wall on these nodes; a digest must not be the thing
            # that pushes startup over.
            chunk = 32
            for projection in runtime.projection_names:
                total = 0
                total_abs = 0
                for start in range(0, len(local_ids), chunk):
                    id_tensor = torch.tensor(
                        local_ids[start : start + chunk],
                        dtype=torch.long,
                        device=runtime.state.device,
                    )
                    rows = runtime.state.ternary_projection_rows(
                        id_tensor, projection
                    )
                    total += _exact_int64_sum(rows)
                    total_abs += _exact_int64_sum(rows, absolute=True)
                    del rows
                layer[projection] = [total, total_abs]
            # Per-expert detail for a deterministic sample (stride, not head,
            # so the sample spans the whole bank rather than one corner).
            stride = max(1, len(local_ids) // max(1, sample_experts))
            picked = local_ids[::stride][:sample_experts]
            samples: dict = {}
            for lid in picked:
                one = torch.tensor(
                    [lid], dtype=torch.long, device=runtime.state.device
                )
                per_projection = []
                for projection in runtime.projection_names:
                    row = runtime.state.ternary_projection_rows(one, projection)
                    per_projection.append(
                        [
                            _exact_int64_sum(row),
                            _exact_int64_sum(row, absolute=True),
                        ]
                    )
                samples[str(lid)] = per_projection
            layer["samples"] = samples
            digest["layers"][str(runtime_index)] = layer
        return digest

    @torch.no_grad()
    def synchronize_authoritative_codes(self, *, owned_codes=None) -> None:
        """Rebuild banks from masters, using saved incumbent support on resume."""
        self._fence_owner_masters()
        device = self.runtimes[0].state.device
        all_items = [
            _FoldItem(runtime_index, expert_id)
            for runtime_index, runtime in enumerate(self.runtimes)
            for expert_id in range(runtime.n_experts)
            if self._fold_item_allowed(_FoldItem(runtime_index, expert_id))
        ]
        # The owners that hold something, in ascending order (as the walk over every composer id
        # of the roster visited them).  The roster size is not a number of owners: for a learner
        # of the learner tier it is its leased composer id plus one (16,385 and up, to 990,001),
        # and the walk asked every expert's owner once for each of those ids.
        items_by_owner: dict[int, list] = {}
        for item in all_items:
            items_by_owner.setdefault(int(self._owner(item)), []).append(item)
        for owner in sorted(o for o in items_by_owner if 0 <= o < int(self.world_size)):
            owner_items = items_by_owner[owner]
            if self._owner_local_src(owner) is None:
                # Off-node owner. At CHECKPOINT LOAD the schema-10 payload
                # carries the consumer-side bank for these experts; install it
                # so the resume is bank-exact (alphas/versions/carry come from
                # the already-restored runtime state).
                if self._restored_offnode_code_banks:
                    restored = [
                        self._restored_offnode_code_banks.get(
                            (item.runtime_index, item.expert_id)
                        )
                        for item in owner_items
                    ]
                    missing = [
                        item
                        for item, entry in zip(
                            owner_items, restored, strict=True
                        )
                        if entry is None
                    ]
                    if missing:
                        # load_state_dict validated exact coverage; a hole
                        # here is an internal invariant break, never a
                        # silent skip.
                        raise RuntimeError(
                            "federated ReLoRA staged code banks lost "
                            f"coverage for owner {owner}: first missing "
                            f"runtime {missing[0].runtime_index} expert "
                            f"{missing[0].expert_id} ({len(missing)} total)"
                        )
                    matrix_numel = (
                        self.runtimes[0].inter * self.runtimes[0].d_in
                    )
                    self._install_codes(
                        owner_items,
                        torch.cat(
                            [
                                _unpack_ternary_codes(entry, matrix_numel)
                                .reshape(-1)
                                .to(device=device)
                                for entry in restored
                            ]
                        ),
                        self._current_codes_and_alphas(owner_items)[1],
                        torch.tensor(
                            [
                                [
                                    int(
                                        self.runtimes[
                                            item.runtime_index
                                        ].base_versions[item.expert_id]
                                    ),
                                    int(
                                        self.runtimes[
                                            item.runtime_index
                                        ].scale_versions[item.expert_id]
                                    ),
                                ]
                                for item in owner_items
                            ],
                            dtype=torch.int64,
                        ),
                        torch.cat(
                            [
                                # Source dtype preserved: install_carry_rows
                                # converts at the copy. (The wire path
                                # canonicalizes carry to BF16 -- exact for
                                # the production adapter dtype -- but a
                                # local restore has no wire and should not
                                # round FP32 carry through BF16.)
                                self.runtimes[item.runtime_index]
                                .pack_carry_rows([item.expert_id])
                                for item in owner_items
                            ]
                        ),
                        advance_versions=False,
                        allow_version_jump=True,
                    )
                    self.offnode_code_sync_restored += len(owner_items)
                    continue
                # Fresh start (or pre-schema-10 checkpoint): every composer
                # builds the model from the same seed and quantises it with
                # the same deterministic quantiser, so this rank's bank
                # already equals what that owner would send. That identity is
                # only true before step 1 -- `authoritative_code_digest()`
                # proves whether the banks actually agree across the fleet.
                self.offnode_code_sync_skipped += len(owner_items)
                continue
            owner_codes = owner_alphas = owner_carry_rows = None
            if self.composer_id == owner:
                code_parts = []
                alpha_parts = []
                carry_parts = []
                for item in owner_items:
                    previous_codes = None
                    runtime = self.runtimes[item.runtime_index]
                    if owned_codes is not None:
                        runtime = self.runtimes[item.runtime_index]
                        # Decode one expert at a time; do not stage an extra
                        # full int8 owner bank on the accelerator at resume.
                        previous_codes = _unpack_ternary_codes(
                            owned_codes[(item.runtime_index, item.expert_id)],
                            runtime.inter * runtime.d_in,
                        ).reshape(-1)
                    codes, alphas, _quant = self._requantize_item(
                        item, permit_scale_update=False,
                        previous_codes=previous_codes,
                    )
                    if runtime.scale_rows and previous_codes is not None:
                        codes = tuple(part.reshape_as(master) for part, master in zip(
                            previous_codes.split([m.numel() for m in codes]), codes, strict=True))
                    carry, _carry_metrics = self._canonical_carry_row(
                        item,
                        codes,
                        alphas,
                    )
                    code_parts.extend(
                        code.to(device=device, non_blocking=True).reshape(-1)
                        for code in codes
                    )
                    alpha_parts.extend(_flatten_alphas(alphas, row_scales=runtime.scale_rows is not None).tolist())
                    carry_parts.append(carry)
                owner_codes = torch.cat(code_parts)
                owner_alphas = torch.tensor(
                    alpha_parts, dtype=torch.float32, device=device
                )
                owner_carry_rows = torch.stack(carry_parts)
            new_codes, alphas, versions, carry_rows, _wire = self._broadcast_codes(
                owner,
                owner_items,
                owner_codes,
                owner_alphas,
                owner_carry_rows,
                advance_versions=False,
            )
            # allow_version_jump: this runs at checkpoint load, where per-rank
            # shard version skew is EXPECTED, not corruption. Measured
            # 2026-08-06 (c24prod-08052335): the step-500 quiesce captured the
            # owner shard of layer0.expert24 at v4 but consumer shards at v3
            # (owner-side install applied before the save, consumer-side
            # activations not), and the strict contiguity guard turned every
            # fleet resume into a crash loop ("expected 3, got 4" x24
            # launches). The version number here is bookkeeping: the CONTENT
            # is rebuilt from the owner's checkpointed FP32 masters either
            # way, and authoritative_code_digest() still proves fleet-wide
            # agreement before step 1. Adopting the owner's version is the
            # only load-time behavior consistent with that rebuild.
            self._install_codes(
                owner_items,
                new_codes,
                alphas,
                versions,
                carry_rows,
                advance_versions=False,
                allow_version_jump=True,
            )

    @torch.no_grad()
    def maybe_fold(
        self,
        completed_step: int,
        *,
        force: bool = False,
    ) -> dict[str, float | int]:
        if self.roster_spans_nodes:
            raise RuntimeError(
                "the synchronous federated ReLoRA fold requires the entire "
                "composer roster inside one collective group (roster="
                f"{self.world_size}, local group={self.local_group_size}). A "
                "roster spanning nodes must fold through "
                "FederatedReLoRAAsyncController."
            )
        started = time.perf_counter()
        due = [item for item in self._due_items(completed_step, force=force)
               if self._fold_item_allowed(item)]
        if not due:
            return {
                "relora_fold_due": 0,
                "relora_fold_items": 0,
                "relora_fold_ms": 0.0,
            }
        self._assert_cohort_consensus(due)
        device = self.runtimes[0].state.device
        metrics: dict[str, float | int] = {
            "relora_fold_due": 1,
            "relora_fold_candidates": len(due),
            "relora_fold_items": 0,
        }
        fold_telemetry_every = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_FOLD_TELEMETRY_EVERY",
                    "100",
                )
            ),
        )
        collect_fold_telemetry = (
            force
            or completed_step == self.runtimes[0].config.fold_start_step
            or completed_step % fold_telemetry_every == 0
        )
        metrics["relora_fold_telemetry_collected"] = int(
            collect_fold_telemetry
        )
        uplink_bytes = downlink_bytes = trit_flips = sparse_cohorts = dense_cohorts = 0
        count_probe_bytes = count_probe_assignments = 0
        # Separable code-patch accounting.  ``code_bytes`` is the ternary patch
        # itself; ``header_bytes_total`` is its frame; dense cohorts are FULL
        # KEYFRAMES (2-bit packed whole-cohort rebroadcast), sparse cohorts are
        # incremental trit-flip patches.  The keyframe is the burst that sizes
        # the WAN, so it is separated from the incremental traffic.
        code_bytes_total = header_bytes_total = 0
        dense_code_bytes = sparse_code_bytes = 0
        varint_cohorts = bitmap_cohorts = base243_cohorts = 0
        delta_norm_sq = applied_delta_norm_sq = visible_delta_norm_sq = 0.0
        factor_wire_error_norm_sq = 0.0
        owner_full_delta_norm_sq = authoritative_delta_norm_sq = 0.0
        quant_residual_norm_sq = quant_master_norm_sq = 0.0
        carry_target_norm_sq = carry_error_norm_sq = 0.0
        scale_changes = 0
        alpha_rel_sq_sum = alpha_rel_max = 0.0
        alpha_rel_count = 0
        macro_flip_totals = {
            "sampled_rows": 0,
            **{
                f"lag{lag}_{name}": 0
                for lag in self.runtimes[0].config.macro_flip_audit_lags
                for name in (
                    "observations",
                    "unique_flips",
                    "transitions",
                    "returns",
                    "reversals",
                )
            },
        }
        agreement = {
            "pair_cos_sum": 0.0,
            "pair_cos_count": 0.0,
            "mean_cos_sum": 0.0,
            "mean_cos_count": 0.0,
            "effective_rank_sum": 0.0,
            "effective_rank_count": 0.0,
            "cancellation_sum": 0.0,
            "cancellation_count": 0.0,
            "aggregate_stable_rank_sum": 0.0,
            "aggregate_stable_rank_count": 0.0,
            "merge_effective_clients_sum": 0.0,
            "merge_effective_clients_count": 0.0,
            "merge_assignment_count_sum": 0.0,
        }
        committed: list[_FoldItem] = []
        deferred: list[_FoldItem] = []

        def absorb_wire(wire: dict[str, int | float], owner_items: list[_FoldItem]) -> None:
            nonlocal trit_flips, downlink_bytes, sparse_cohorts, dense_cohorts
            nonlocal varint_cohorts, bitmap_cohorts, base243_cohorts
            nonlocal alpha_rel_sq_sum, alpha_rel_count, alpha_rel_max
            nonlocal visible_delta_norm_sq
            nonlocal code_bytes_total, header_bytes_total
            nonlocal dense_code_bytes, sparse_code_bytes
            trit_flips += int(wire["flips"])
            downlink_bytes += int(wire["payload_bytes"])
            sparse_cohorts += int(wire["mode"] == 1)
            dense_cohorts += int(wire["mode"] == 0)
            code_bytes_total += int(wire["code_payload_bytes"])
            header_bytes_total += int(wire["header_bytes"])
            if int(wire["mode"]) == 0:
                dense_code_bytes += int(wire["code_payload_bytes"])
            else:
                sparse_code_bytes += int(wire["code_payload_bytes"])
            varint_cohorts += int(wire["codec_mode"] == 0)
            bitmap_cohorts += int(wire["codec_mode"] == 1)
            base243_cohorts += int(wire["codec_mode"] == 2)
            alpha_rel_sq_sum += float(wire["alpha_rel_rms"]) ** 2 * len(owner_items)
            alpha_rel_count += len(owner_items)
            alpha_rel_max = max(alpha_rel_max, float(wire["alpha_rel_max"]))
            visible_delta_norm_sq += float(wire["visible_delta_norm"]) ** 2
            for key in macro_flip_totals:
                macro_flip_totals[key] += int(wire[f"macro_{key}"])

        if self._fold_fast and self.world_size > 1:
            (
                cohorts,
                cohort_positions,
                deferred,
                fleet_counts,
                probe_bytes,
                probe_assignments,
            ) = self._admit_all_owners_batched(
                due,
                completed_step=completed_step,
                force=force,
            )
            count_probe_bytes += probe_bytes
            uplink_bytes += probe_bytes
            count_probe_assignments += probe_assignments
            for item in deferred:
                self.runtimes[item.runtime_index].defer_fold(
                    item.expert_id,
                    completed_step,
                )
            plans = [
                (owner, cohorts[owner])
                for owner in range(self.world_size)
                if owner in cohorts
            ]
            widths = [len(cohorts.get(owner, ())) for owner in range(self.world_size)]
            for _owner, owner_items in plans:
                committed.extend(owner_items)
            if committed:
                start = sum(widths[: self.composer_id])
                gathered, wire_bytes, wire_errors = self._gather_factor_rows_batched(
                    committed,
                    slice(start, start + widths[self.composer_id]),
                    widths,
                )
                uplink_bytes += wire_bytes
                for owner, width in enumerate(widths):
                    if width and wire_errors:
                        factor_wire_error_norm_sq += wire_errors[owner] ** 2
                owner_codes = owner_alphas = owner_carry_rows = None
                mine = cohorts.get(self.composer_id)
                if mine:
                    assert gathered is not None
                    selection = torch.tensor(
                        cohort_positions[self.composer_id],
                        dtype=torch.long,
                        device=device,
                    )
                    gathered_counts = [
                        fleet_counts[composer].index_select(0, selection)
                        for composer in range(self.world_size)
                    ]
                    for item in mine:
                        runtime = self.runtimes[item.runtime_index]
                        if (
                            runtime.config.merge_rule == "owner_full_control_variate"
                            and (item.runtime_index, item.expert_id)
                            not in self.pending_owner_full_targets
                        ):
                            local_id = runtime.state.lid_of[item.expert_id]
                            targets = [runtime.state.masters_up[local_id]]
                            if runtime.has_gate:
                                targets.append(runtime.state.masters_gate[local_id])
                            targets.append(runtime.state.masters_dn[local_id])
                            self.stage_owner_full_target(
                                runtime_index=item.runtime_index,
                                expert_id=item.expert_id,
                                base_version=int(
                                    runtime.base_versions[item.expert_id]
                                ),
                                matrices=tuple(targets),
                            )
                    deltas, owner_agreement = self._aggregate_owner_deltas(
                        mine,
                        gathered,
                        gathered_counts,
                        collect_diagnostics=collect_fold_telemetry,
                    )
                    for key, value in owner_agreement.items():
                        agreement[key] += value
                    code_parts = []
                    alpha_parts = []
                    carry_parts = []
                    for item, matrix_deltas in zip(mine, deltas, strict=True):
                        delta_norm_sq += sum(
                            float(delta.pow(2).sum()) for delta in matrix_deltas
                        )
                        _apply_result = self._apply_owner_delta(
                            item, *matrix_deltas
                        )
                        self._settle_owner_factor_anchor(
                            item, commit=_apply_result is not None
                        )
                        if _apply_result is None:
                            # Audit A5: non-finite merged update — the fold
                            # was skipped and prior authoritative state
                            # kept (MESH_FEDERATED_RELORA_SKIP_NONFINITE_
                            # FOLD). Unpacking None here killed the box
                            # with a TypeError where the design says skip;
                            # the async path learned this at
                            # c24prod-08051310, this sync path never did.
                            # Requantize below still runs against the
                            # UNCHANGED state so the positional
                            # code_parts contract stays intact.
                            applied_norm = 0.0
                            owner_full_norm = 0.0
                            authoritative_norm = 0.0
                        else:
                            (
                                applied_norm,
                                owner_full_norm,
                                authoritative_norm,
                            ) = _apply_result
                        applied_delta_norm_sq += applied_norm * applied_norm
                        owner_full_delta_norm_sq += owner_full_norm * owner_full_norm
                        authoritative_delta_norm_sq += (
                            authoritative_norm * authoritative_norm
                        )
                        codes, alphas, quant = self._requantize_item(
                            item, permit_scale_update=True
                        )
                        # sync driver: no rollback past requantization
                        self.fold_dump_commit((item.runtime_index, item.expert_id))
                        carry, carry_metrics = self._canonical_carry_row(
                            item,
                            codes,
                            alphas,
                        )
                        carry_target_norm_sq += float(carry_metrics["target_norm_sq"])
                        carry_error_norm_sq += float(carry_metrics["error_norm_sq"])
                        metrics["fold_hysteresis_margin"] = quant["fold_hysteresis_margin"]
                        merge_fold_policy_stats(metrics, quant)
                        for name in _FOLD_FLIP_KEYS:
                            if name in quant:
                                metrics[name] = metrics.get(name, 0) + quant[name]
                        quant_residual_norm_sq += (
                            float(quant["quant_residual_norm"]) ** 2
                        )
                        quant_master_norm_sq += float(quant["master_norm"]) ** 2
                        scale_changes += int(quant["scale_changed"])
                        code_parts.extend(
                            code.to(device=device, non_blocking=True).reshape(-1)
                            for code in codes
                        )
                        alpha_parts.extend(_flatten_alphas(alphas, row_scales=runtime.scale_rows is not None).tolist())
                        carry_parts.append(carry)
                    owner_codes = torch.cat(code_parts)
                    owner_alphas = torch.tensor(
                        alpha_parts, dtype=torch.float32, device=device
                    )
                    owner_carry_rows = torch.stack(carry_parts)
                published = self._broadcast_codes_batched(
                    plans,
                    owner_codes,
                    owner_alphas,
                    owner_carry_rows,
                    advance_versions=True,
                )
                for owner, owner_items in plans:
                    new_codes, alphas, versions, carry_rows, wire = published[owner]
                    absorb_wire(wire, owner_items)
                    self._install_codes(
                        owner_items,
                        new_codes,
                        alphas,
                        versions,
                        carry_rows,
                        advance_versions=True,
                    )
            due = []

        for owner in range(self.world_size):
            candidate_items = [item for item in due if self._owner(item) == owner]
            if not candidate_items:
                continue
            (
                owner_items,
                owner_deferred,
                gathered_counts,
                local_probe_bytes,
                owner_probe_assignments,
            ) = self._admit_owner_items(
                candidate_items,
                owner,
                completed_step=completed_step,
                force=force,
            )
            count_probe_bytes += local_probe_bytes
            uplink_bytes += local_probe_bytes
            if self.composer_id == owner:
                count_probe_assignments += owner_probe_assignments
            deferred.extend(owner_deferred)
            for item in owner_deferred:
                self.runtimes[item.runtime_index].defer_fold(
                    item.expert_id,
                    completed_step,
                )
            if not owner_items:
                continue
            committed.extend(owner_items)
            local_rows = self._pack_local_factor_rows(owner_items)
            gathered, local_wire_bytes, local_wire_error = self._gather_factor_rows(
                local_rows, owner_items, owner
            )
            factor_wire_error_norm_sq += local_wire_error * local_wire_error
            uplink_bytes += local_wire_bytes
            owner_codes = owner_alphas = owner_carry_rows = None
            if self.composer_id == owner:
                assert gathered is not None
                assert gathered_counts is not None
                for item in owner_items:
                    runtime = self.runtimes[item.runtime_index]
                    if (
                        runtime.config.merge_rule
                        == "owner_full_control_variate"
                        and (item.runtime_index, item.expert_id)
                        not in self.pending_owner_full_targets
                    ):
                        local_id = runtime.state.lid_of[item.expert_id]
                        targets = [runtime.state.masters_up[local_id]]
                        if runtime.has_gate:
                            targets.append(runtime.state.masters_gate[local_id])
                        targets.append(runtime.state.masters_dn[local_id])
                        self.stage_owner_full_target(
                            runtime_index=item.runtime_index,
                            expert_id=item.expert_id,
                            base_version=int(
                                runtime.base_versions[item.expert_id]
                            ),
                            matrices=tuple(targets),
                        )
                deltas, owner_agreement = self._aggregate_owner_deltas(
                    owner_items,
                    gathered,
                    gathered_counts,
                    collect_diagnostics=collect_fold_telemetry,
                )
                for key, value in owner_agreement.items():
                    agreement[key] += value
                code_parts = []
                alpha_parts = []
                carry_parts = []
                for item, matrix_deltas in zip(owner_items, deltas, strict=True):
                    delta_norm_sq += sum(
                        float(delta.pow(2).sum()) for delta in matrix_deltas
                    )
                    _apply_result = self._apply_owner_delta(
                        item, *matrix_deltas
                    )
                    self._settle_owner_factor_anchor(
                        item, commit=_apply_result is not None
                    )
                    if _apply_result is None:
                        # Audit A5 — same contract as the async path and
                        # the sibling sync site: skip means skip, never
                        # TypeError. Requantize below reads the unchanged
                        # authoritative state.
                        applied_norm = 0.0
                        owner_full_norm = 0.0
                        authoritative_norm = 0.0
                    else:
                        (
                            applied_norm,
                            owner_full_norm,
                            authoritative_norm,
                        ) = _apply_result
                    applied_delta_norm_sq += applied_norm * applied_norm
                    owner_full_delta_norm_sq += owner_full_norm * owner_full_norm
                    authoritative_delta_norm_sq += (
                        authoritative_norm * authoritative_norm
                    )
                    codes, alphas, quant = self._requantize_item(
                        item, permit_scale_update=True
                    )
                    # sync driver: no rollback past requantization
                    self.fold_dump_commit((item.runtime_index, item.expert_id))
                    carry, carry_metrics = self._canonical_carry_row(
                        item,
                        codes,
                        alphas,
                    )
                    carry_target_norm_sq += float(
                        carry_metrics["target_norm_sq"]
                    )
                    carry_error_norm_sq += float(
                        carry_metrics["error_norm_sq"]
                    )
                    metrics["fold_hysteresis_margin"] = quant["fold_hysteresis_margin"]
                    merge_fold_policy_stats(metrics, quant)
                    for name in _FOLD_FLIP_KEYS:
                        if name in quant:
                            metrics[name] = metrics.get(name, 0) + quant[name]
                    quant_residual_norm_sq += float(quant["quant_residual_norm"]) ** 2
                    quant_master_norm_sq += float(quant["master_norm"]) ** 2
                    scale_changes += int(quant["scale_changed"])
                    code_parts.extend(
                        code.to(device=device, non_blocking=True).reshape(-1)
                        for code in codes
                    )
                    alpha_parts.extend(_flatten_alphas(alphas, row_scales=runtime.scale_rows is not None).tolist())
                    carry_parts.append(carry)
                owner_codes = torch.cat(code_parts)
                owner_alphas = torch.tensor(alpha_parts, dtype=torch.float32, device=device)
                owner_carry_rows = torch.stack(carry_parts)
            new_codes, alphas, versions, carry_rows, wire = self._broadcast_codes(
                owner,
                owner_items,
                owner_codes,
                owner_alphas,
                owner_carry_rows,
                advance_versions=True,
            )
            trit_flips += int(wire["flips"])
            downlink_bytes += int(wire["payload_bytes"])
            sparse_cohorts += int(wire["mode"] == 1)
            dense_cohorts += int(wire["mode"] == 0)
            code_bytes_total += int(wire["code_payload_bytes"])
            header_bytes_total += int(wire["header_bytes"])
            if int(wire["mode"]) == 0:
                dense_code_bytes += int(wire["code_payload_bytes"])
            else:
                sparse_code_bytes += int(wire["code_payload_bytes"])
            varint_cohorts += int(wire["codec_mode"] == 0)
            bitmap_cohorts += int(wire["codec_mode"] == 1)
            base243_cohorts += int(wire["codec_mode"] == 2)
            alpha_rel_sq_sum += float(wire["alpha_rel_rms"]) ** 2 * len(
                owner_items
            )
            alpha_rel_count += len(owner_items)
            alpha_rel_max = max(alpha_rel_max, float(wire["alpha_rel_max"]))
            visible_delta_norm_sq += float(wire["visible_delta_norm"]) ** 2
            for key in macro_flip_totals:
                macro_flip_totals[key] += int(wire[f"macro_{key}"])
            self._install_codes(
                owner_items,
                new_codes,
                alphas,
                versions,
                carry_rows,
                advance_versions=True,
            )

        owner_stats = torch.tensor(
            [
                delta_norm_sq,
                agreement["pair_cos_sum"],
                agreement["pair_cos_count"],
                agreement["mean_cos_sum"],
                agreement["mean_cos_count"],
                agreement["effective_rank_sum"],
                agreement["effective_rank_count"],
                agreement["cancellation_sum"],
                agreement["cancellation_count"],
                agreement["aggregate_stable_rank_sum"],
                agreement["aggregate_stable_rank_count"],
                agreement["merge_effective_clients_sum"],
                agreement["merge_effective_clients_count"],
                agreement["merge_assignment_count_sum"],
                applied_delta_norm_sq,
                owner_full_delta_norm_sq,
                authoritative_delta_norm_sq,
                quant_residual_norm_sq,
                quant_master_norm_sq,
                carry_target_norm_sq,
                carry_error_norm_sq,
                scale_changes,
                count_probe_assignments,
            ],
            dtype=torch.float64,
            device=device,
        )
        if self.world_size > 1:
            dist.all_reduce(owner_stats, op=dist.ReduceOp.SUM, group=self.group)
        (
            delta_norm_sq,
            pair_cos_sum,
            pair_cos_count,
            mean_cos_sum,
            mean_cos_count,
            effective_rank_sum,
            effective_rank_count,
            cancellation_sum,
            cancellation_count,
            aggregate_stable_rank_sum,
            aggregate_stable_rank_count,
            merge_effective_clients_sum,
            merge_effective_clients_count,
            merge_assignment_count_sum,
            applied_delta_norm_sq,
            owner_full_delta_norm_sq,
            authoritative_delta_norm_sq,
            quant_residual_norm_sq,
            quant_master_norm_sq,
            carry_target_norm_sq,
            carry_error_norm_sq,
            scale_changes,
            count_probe_assignments,
        ) = (float(value) for value in owner_stats.tolist())
        macro_keys = tuple(macro_flip_totals)
        macro_stats = torch.tensor(
            [macro_flip_totals[key] for key in macro_keys],
            dtype=torch.float64,
            device=device,
        )
        if self.world_size > 1:
            dist.all_reduce(macro_stats, op=dist.ReduceOp.SUM, group=self.group)
        macro_flip_totals = {
            key: int(value)
            for key, value in zip(
                macro_keys,
                macro_stats.tolist(),
                strict=True,
            )
        }
        restarted_heads = 0
        for runtime_index, members in self._runtime_groups(committed):
            runtime = self.runtimes[runtime_index]
            anchor_ids = []
            restart_ids = []
            for _position, item in members:
                fold_number = int(runtime.epochs[item.expert_id]) + 1
                # WP4: per-key restart phase (0 without spreading = legacy rule)
                _restart_phases = getattr(runtime, "restart_phases", None)
                periodic_restart = periodic_restart_due(
                    fold_number,
                    int(_restart_phases[item.expert_id]) if _restart_phases is not None else 0,
                    int(runtime.config.restart_every_folds),
                )
                if runtime.config.fold_every_tokens and runtime.config.restart_every_tokens:
                    from mesh.runtime.fold_cadence import token_restart_due, fleet_clock
                    periodic_restart = token_restart_due(runtime, item.expert_id)
                    if periodic_restart:
                        fleet_clock(runtime).restarted[item.expert_id] = fleet_clock(runtime).tokens
                        from mesh.runtime.fold_cadence import next_head_policy, pin_head_policy
                        pin_head_policy(runtime, item.expert_id, next_head_policy(runtime))
                if runtime.config.persistent_heads and not periodic_restart:
                    anchor_ids.append(item.expert_id)
                else:
                    restart_ids.append(item.expert_id)
                    self.owner_factor_anchors.pop(
                        (item.runtime_index, item.expert_id), None
                    )
                runtime.schedule_next_fold(item.expert_id, completed_step)
                if runtime.config.fold_every_tokens:
                    from mesh.runtime.fold_cadence import fleet_clock
                    fleet_clock(runtime).captured[item.expert_id] = fleet_clock(runtime).tokens
            runtime.anchor_rows(anchor_ids)
            if restart_ids:
                self.optimizer.reset_rows(runtime, restart_ids)
                restarted_heads += len(restart_ids)
                # A ReLoRA restart resets the adapter head; any node-row EF
                # residual for these keys describes a head that no longer
                # exists. Drop it (Review review 2, blocker 3) -- same event
                # that pops owner_factor_anchors above.
                _hook = getattr(self, "on_heads_restarted", None)
                if _hook is not None:
                    try:
                        _hook(runtime.layer_ordinal, list(restart_ids))
                    except Exception:  # noqa: BLE001
                        pass
        self.total_uplink_bytes += uplink_bytes
        self.total_downlink_bytes += downlink_bytes
        self.total_folds += len(committed)
        metrics.update(
            {
                "relora_fold_items": len(committed),
                "relora_fold_deferred_items": len(deferred),
                "relora_fold_count_probe_bytes_per_composer": count_probe_bytes,
                "relora_fold_count_probe_assignments": count_probe_assignments,
                "relora_fold_uplink_bytes_per_composer": uplink_bytes,
                "relora_fold_downlink_bytes_per_composer": downlink_bytes,
                "relora_fold_code_payload_bytes": code_bytes_total,
                "relora_fold_code_header_bytes": header_bytes_total,
                "relora_fold_keyframe_bytes": dense_code_bytes,
                "relora_fold_sparse_patch_bytes": sparse_code_bytes,
                "relora_fold_factor_uplink_bytes": max(
                    0, uplink_bytes - count_probe_bytes
                ),
                "relora_fold_trit_flips": trit_flips,
                "relora_fold_sparse_cohorts": sparse_cohorts,
                "relora_fold_dense_cohorts": dense_cohorts,
                "relora_fold_varint_cohorts": varint_cohorts,
                "relora_fold_bitmap_cohorts": bitmap_cohorts,
                "relora_fold_base243_cohorts": base243_cohorts,
                "relora_fold_delta_norm": math.sqrt(delta_norm_sq),
                "relora_fold_applied_delta_norm": math.sqrt(applied_delta_norm_sq),
                "relora_fold_owner_full_delta_norm": math.sqrt(
                    owner_full_delta_norm_sq
                ),
                "relora_fold_authoritative_delta_norm": math.sqrt(
                    authoritative_delta_norm_sq
                ),
                "relora_fold_visible_delta_norm": math.sqrt(
                    visible_delta_norm_sq
                ),
                "relora_fold_quant_visibility_ratio": math.sqrt(
                    visible_delta_norm_sq
                )
                / max(1e-30, math.sqrt(authoritative_delta_norm_sq)),
                "relora_fold_trit_flip_rate": trit_flips
                / max(
                    1,
                    len(committed)
                    * self.matrix_count
                    * self.runtimes[0].inter
                    * self.runtimes[0].d_in,
                ),
                "relora_fold_alpha_rel_rms": math.sqrt(
                    alpha_rel_sq_sum / max(1, alpha_rel_count)
                ),
                "relora_fold_alpha_rel_max": alpha_rel_max,
                "relora_fold_client_pair_cos_mean": pair_cos_sum
                / max(1.0, pair_cos_count),
                "relora_fold_client_to_mean_cos": mean_cos_sum
                / max(1.0, mean_cos_count),
                "relora_fold_client_delta_participation_rank": effective_rank_sum
                / max(1.0, effective_rank_count),
                "relora_fold_aggregate_update_stable_rank": (
                    aggregate_stable_rank_sum
                    / max(1.0, aggregate_stable_rank_count)
                ),
                "relora_fold_merge_cancellation_ratio": cancellation_sum
                / max(1.0, cancellation_count),
                "relora_fold_merge_effective_clients": merge_effective_clients_sum
                / max(1.0, merge_effective_clients_count),
                "relora_fold_assignment_count": merge_assignment_count_sum,
                "relora_fold_quant_residual_norm": math.sqrt(
                    quant_residual_norm_sq
                ),
                "relora_fold_quant_residual_ratio": math.sqrt(
                    quant_residual_norm_sq
                )
                / max(1e-30, math.sqrt(quant_master_norm_sq)),
                "relora_fold_carry_target_norm": math.sqrt(
                    carry_target_norm_sq
                ),
                "relora_fold_carry_error_ratio": math.sqrt(
                    carry_error_norm_sq
                )
                / max(1e-30, math.sqrt(carry_target_norm_sq)),
                "relora_fold_carry_rank": int(
                    self.runtimes[0].config.canonical_carry_rank
                ),
                "relora_fold_scale_changes": int(scale_changes),
                "relora_fold_restarted_heads": restarted_heads,
                "relora_fold_total_items": self.total_folds,
                "relora_fold_total_uplink_bytes": self.total_uplink_bytes,
                "relora_fold_total_downlink_bytes": self.total_downlink_bytes,
                "relora_factor_wire_hq4": int(
                    self.runtimes[0].config.factor_wire_format == "hq4"
                ),
                "relora_factor_wire_error_norm": math.sqrt(
                    factor_wire_error_norm_sq
                ),
                "relora_fold_ms": (time.perf_counter() - started) * 1000.0,
            }
        )
        metrics["relora_macro_flip_audit_sampled_rows"] = macro_flip_totals[
            "sampled_rows"
        ]
        for lag in self.runtimes[0].config.macro_flip_audit_lags:
            prefix = f"lag{lag}"
            observations = macro_flip_totals[f"{prefix}_observations"]
            unique_flips = macro_flip_totals[f"{prefix}_unique_flips"]
            transitions = macro_flip_totals[f"{prefix}_transitions"]
            returns = macro_flip_totals[f"{prefix}_returns"]
            reversals = macro_flip_totals[f"{prefix}_reversals"]
            metrics[f"relora_macro_flip_{prefix}_observations"] = observations
            metrics[f"relora_macro_flip_{prefix}_unique_rate"] = (
                unique_flips / max(1, observations)
            )
            metrics[f"relora_macro_flip_{prefix}_transition_rate"] = (
                transitions / max(1, observations)
            )
            metrics[f"relora_macro_flip_{prefix}_coalescing_ratio"] = (
                unique_flips / max(1, transitions)
            )
            metrics[f"relora_macro_flip_{prefix}_return_rate"] = (
                returns / max(1, observations)
            )
            metrics[f"relora_macro_flip_{prefix}_reversal_rate"] = (
                reversals / max(1, observations)
            )
        if "fold_flip_total" in metrics:
            metrics.update(_fold_flip_shares(metrics))
        metrics.update(self.pair_support_metrics)
        return metrics

    @torch.no_grad()
    def force_fold(self, completed_step: int) -> dict[str, float | int]:
        """Merge every nonzero adapter before export or a quiescent checkpoint."""
        for runtime in self.runtimes:
            runtime.next_fold_steps.fill_(int(completed_step))
        metrics = self.maybe_fold(completed_step, force=True)
        metrics["relora_force_fold"] = 1
        return metrics

    @torch.no_grad()
    def _offnode_expert_keys(self) -> set[tuple[int, int]]:
        """(runtime_index, expert_id) for every expert with an off-node owner."""
        return {
            (runtime_index, expert_id)
            for runtime_index, runtime in enumerate(self.runtimes)
            for expert_id in range(runtime.n_experts)
            if self._owner_local_src(
                self._owner(_FoldItem(runtime_index, expert_id))
            )
            is None
        }

    def _bank_row_binding(
        self,
        runtime_index: int,
        expert_id: int,
        base_version: int,
        state_checksum: str,
    ) -> str:
        """Bind one bank row's codes to its identity and version metadata.

        The state checksum alone covers codes+alphas+carry+scale_version;
        prefixing the identity and base version means a row swapped with
        another expert's -- or paired with metadata from a different
        snapshot -- can never validate.
        """
        return hashlib.sha256(
            (
                "mesh-relora-bank-row-v1|"
                f"{int(runtime_index)}|{int(expert_id)}|"
                f"{int(base_version)}|{state_checksum}"
            ).encode()
        ).hexdigest()

    @staticmethod
    def _fast_checksum_enabled() -> bool:
        raw = os.environ.get("MESH_CKPT_FAST_RESTORE", "0").strip().lower()
        return raw not in ("0", "false", "no", "off", "")

    @staticmethod
    def _write_row_checksum_cache_enabled() -> bool:
        raw = os.environ.get("MESH_CKPT_WRITE_ROW_CHECKSUM_CACHE", "0").strip().lower()
        return raw not in ("0", "false", "no", "off", "")

    @staticmethod
    def _get_checksum_pool():
        from concurrent.futures import ThreadPoolExecutor
        pool = getattr(FederatedReLoRACoordinator, "_shared_checksum_pool", None)
        if pool is None:
            raw_w = os.environ.get("MESH_CKPT_RESTORE_WORKERS", "").strip()
            workers = int(raw_w) if raw_w.isdigit() and int(raw_w) > 0 else min(12, max(4, os.cpu_count() or 4))
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="relora-cksum")
            FederatedReLoRACoordinator._shared_checksum_pool = pool
        return pool

    def _row_tensor_stamp(self, runtime_index: int, expert_id: int) -> tuple:
        """Exact version stamp of all tensors backing one expert row; any in-place mutation invalidates it."""
        runtime = self.runtimes[runtime_index]
        st = runtime.state
        parts: list[object] = [
            int(runtime.base_versions[expert_id]),
            int(runtime.scale_versions[expert_id]),
            int(runtime.install_epochs[expert_id]) if getattr(runtime, "install_epochs", None) is not None else 0,
        ]
        for attr in ("t_up", "t_dn", "t_gate", "a_up", "a_dn", "a_gate", "_packed_source_up", "_packed_source_dn", "_packed_source_gate"):
            t = getattr(st, attr, None)
            if isinstance(t, torch.Tensor):
                parts.append((id(t), int(t._version)))
            else:
                parts.append(None)
        t2 = getattr(st, "_ternary2_cache", None)
        if isinstance(t2, tuple):
            parts.append(tuple((id(x), int(x._version)) if isinstance(x, torch.Tensor) else None for x in t2))
        else:
            parts.append(None)
        carry_factors = getattr(runtime, "carry_factors", None)
        if carry_factors is not None:
            parts.append(
                tuple((id(f), int(f._version)) if isinstance(f, torch.Tensor) else None for f in carry_factors)
            )
        else:
            parts.append(None)
        carry_t = getattr(runtime, "carry", None)
        if isinstance(carry_t, torch.Tensor):
            parts.append((id(carry_t), int(carry_t._version)))
        else:
            parts.append(None)
        parts.append(bool(getattr(runtime, "canonical_carry_enabled", False)))
        return tuple(parts)

    def _get_cached_row_checksum(
        self,
        runtime_index: int,
        expert_id: int,
        *,
        for_write: bool = False,
    ) -> str | None:
        if for_write:
            if not self._write_row_checksum_cache_enabled():
                return None
        else:
            if not self._fast_checksum_enabled():
                return None
        cache = getattr(self, "_verified_row_checksum_cache", None)
        if not cache:
            return None
        entry = cache.get((int(runtime_index), int(expert_id)))
        if entry is None:
            return None
        stamp, checksum = entry
        if stamp != self._row_tensor_stamp(runtime_index, expert_id):
            return None
        return checksum

    def _put_cached_row_checksum(self, runtime_index: int, expert_id: int, checksum: str) -> None:
        cache = getattr(self, "_verified_row_checksum_cache", None)
        if cache is None:
            cache = {}
            self._verified_row_checksum_cache = cache
        cache[(int(runtime_index), int(expert_id))] = (
            self._row_tensor_stamp(runtime_index, expert_id),
            str(checksum),
        )

    def _expert_state_checksum_rows(
        self,
        runtime_index: int,
        expert_ids: list[int],
        *,
        use_cache: bool | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Packed codes + full-state checksums for a chunk of one runtime.

        Uses the same byte convention as the async wire
        (`read_authoritative_state`): flat int8 codes from
        `_current_codes_and_alphas`, flat float32 alphas, packed carry row.
        """
        runtime = self.runtimes[runtime_index]
        items = [_FoldItem(runtime_index, expert_id) for expert_id in expert_ids]
        codes, alphas = self._current_codes_and_alphas(items)
        codes = codes.reshape(len(items), self.matrix_count, -1)
        alphas = alphas.reshape(len(items), self.alpha_count)
        packed = _pack_ternary_codes(codes).cpu()

        write_cache_on = self._write_row_checksum_cache_enabled()
        effective_use_cache = write_cache_on if use_cache is None else (bool(use_cache) and write_cache_on)

        cached_results: list[str | None] = [
            self._get_cached_row_checksum(runtime_index, eid, for_write=True) if effective_use_cache else None
            for eid in expert_ids
        ]
        uncached_rows = [
            (row, eid) for row, (eid, hit) in enumerate(zip(expert_ids, cached_results, strict=True))
            if hit is None
        ]
        if not uncached_rows:
            del codes, alphas
            return packed, [str(hit) for hit in cached_results]

        # Bulk D2H copy once for uncached rows instead of per-row sync inside worker threads.
        if len(uncached_rows) == len(expert_ids):
            codes_cpu = codes.detach().cpu()
            alphas_cpu = alphas.detach().cpu()
            carry = runtime.pack_carry_rows(list(expert_ids))
            row_map = {row: row for row in range(len(expert_ids))}
        else:
            sel_idx = [row for row, _eid in uncached_rows]
            sel_eids = [eid for _row, eid in uncached_rows]
            codes_cpu = codes[sel_idx].detach().cpu()
            alphas_cpu = alphas[sel_idx].detach().cpu()
            carry = runtime.pack_carry_rows(sel_eids)
            row_map = {orig_row: pos for pos, (orig_row, _eid) in enumerate(uncached_rows)}

        def _row_checksum(row_and_eid: tuple[int, int]) -> tuple[int, int, str]:
            orig_row, expert_id = row_and_eid
            pos = row_map[orig_row]
            cksum = federated_expert_state_checksum(
                codes_cpu[pos].reshape(-1),
                alphas_cpu[pos].reshape(-1),
                carry[pos],
                scale_version=int(runtime.scale_versions[expert_id]),
                scale_rows=runtime.scale_rows,
            )
            return orig_row, expert_id, cksum

        if len(uncached_rows) > 1:
            pool = self._get_checksum_pool()
            computed = list(pool.map(_row_checksum, uncached_rows))
        else:
            computed = [_row_checksum(pair) for pair in uncached_rows]

        for orig_row, expert_id, cksum in computed:
            cached_results[orig_row] = cksum
            if write_cache_on:
                self._put_cached_row_checksum(runtime_index, expert_id, cksum)

        del codes, alphas, codes_cpu, alphas_cpu, carry
        return packed, [str(x) for x in cached_results]

    @torch.no_grad()
    def expert_state_manifest(self) -> dict[str, tuple[int, int, str]]:
        """Full-state hash per expert for cross-rank resume verification.

        "runtime:expert" -> (base_version, scale_version, checksum). Ranks
        holding an expert at EQUAL versions must report EQUAL checksums; any
        difference is bank divergence the version numbers cannot see. This is
        the enforceable replacement for the sum/abs-sum digest, which a swap
        of two unsampled rows defeats.
        """
        manifest: dict[str, tuple[int, int, str]] = {}
        chunk = 32
        for runtime_index, runtime in enumerate(self.runtimes):
            for start in range(0, runtime.n_experts, chunk):
                ids = list(range(start, min(start + chunk, runtime.n_experts)))
                _packed, checksums = self._expert_state_checksum_rows(
                    runtime_index, ids
                )
                for expert_id, checksum in zip(ids, checksums, strict=True):
                    manifest[f"{runtime_index}:{expert_id}"] = (
                        int(runtime.base_versions[expert_id]),
                        int(runtime.scale_versions[expert_id]),
                        checksum,
                    )
        return manifest

    @torch.no_grad()
    def _export_offnode_code_banks(self) -> dict[str, dict[str, object]]:
        """Snapshot the ternary banks of every off-node-owned expert.

        `synchronize_authoritative_codes` rebuilds on-node banks from the
        checkpointed FP32 masters, but it cannot reach off-node owners -- and
        the "same seed, same quantiser" identity it falls back on is only true
        before step 1. Persisting the consumer-side banks (2-bit packed, ~1/4
        of the int8 footprint) makes a resume bank-exact instead of reverting
        off-node experts to their seed quantization.

        Alphas, versions, and carry stay in the runtime state_dict; each row
        here carries a binding checksum over identity + versions + full state
        so the load can prove codes and restored metadata came from the same
        snapshot.
        """
        banks: dict[str, dict[str, object]] = {}
        chunk = 32
        offnode = self._offnode_expert_keys()
        for runtime_index, runtime in enumerate(self.runtimes):
            offnode_ids = sorted(
                expert_id
                for index, expert_id in offnode
                if index == runtime_index
            )
            if not offnode_ids:
                continue
            code_rows: list[torch.Tensor] = []
            row_checksums: list[str] = []
            for start in range(0, len(offnode_ids), chunk):
                ids = offnode_ids[start : start + chunk]
                packed, state_checksums = self._expert_state_checksum_rows(
                    runtime_index, ids
                )
                code_rows.append(packed)
                row_checksums.extend(
                    self._bank_row_binding(
                        runtime_index,
                        expert_id,
                        int(runtime.base_versions[expert_id]),
                        state_checksum,
                    )
                    for expert_id, state_checksum in zip(
                        ids, state_checksums, strict=True
                    )
                )
            banks[str(runtime_index)] = {
                "expert_ids": list(offnode_ids),
                "codes": torch.cat(code_rows, dim=0),
                "row_checksums": row_checksums,
            }
        return banks

    @torch.no_grad()
    def _export_owned_row_checksums(self, *, use_cache: bool | None = None) -> dict[str, tuple[int, int, str]]:
        """Live-bank (base, scale, state checksum) of every OWNED expert row."""
        rows: dict[str, tuple[int, int, str]] = {}
        chunk = 32
        write_cache_on = self._write_row_checksum_cache_enabled()
        effective_use_cache = write_cache_on if use_cache is None else (bool(use_cache) and write_cache_on)
        for runtime_index, runtime in enumerate(self.runtimes):
            # Same ownership filter synchronize_authoritative_codes rebuilds
            # under (physical owner == this composer), not the owner-full
            # roster, which is empty outside that merge rule.
            owned = sorted(
                int(expert_id)
                for expert_id in range(runtime.n_experts)
                if self._owner(_FoldItem(runtime_index, expert_id))
                == self.composer_id
            )
            uncached_owned: list[int] = []
            for expert_id in owned:
                hit = (
                    self._get_cached_row_checksum(runtime_index, expert_id, for_write=True)
                    if effective_use_cache
                    else None
                )
                if hit is not None:
                    rows[f"{runtime_index}:{expert_id}"] = (
                        int(runtime.base_versions[expert_id]),
                        int(runtime.scale_versions[expert_id]),
                        str(hit),
                    )
                else:
                    uncached_owned.append(expert_id)
            for start in range(0, len(uncached_owned), chunk):
                ids = uncached_owned[start : start + chunk]
                _packed, checksums = self._expert_state_checksum_rows(
                    runtime_index, ids, use_cache=False
                )
                for expert_id, checksum in zip(ids, checksums, strict=True):
                    rows[f"{runtime_index}:{expert_id}"] = (
                        int(runtime.base_versions[expert_id]),
                        int(runtime.scale_versions[expert_id]),
                        str(checksum),
                    )
        return rows

    @torch.no_grad()
    def _verify_owned_row_rebuild(self, payload: dict[str, object]) -> int:
        """Compare rebuilt owner rows against the saved live-bank checksums.

        Runs after synchronize_authoritative_codes rebuilt every owned row
        from the restored FP32 masters. A mismatch means the bytes this
        owner now holds at (base, scale) are NOT the bytes it published
        under that label before the save (torn save: masters post-fold,
        bank/version pre-fold). Since repair keyframes now mint a NEW
        version, the divergence is survivable -- the post-resume keyframe
        pump re-roots every consumer at base+1 with the rebuilt bytes -- so
        the default is a loud, counted alert; set
        MESH_FEDERATED_RELORA_OWNER_ROW_CHECKSUM_MODE=fail to refuse the
        resume instead. Returns the mismatch count.
        """
        self.owner_row_rebuild_mismatches = 0
        self.owner_row_rebuild_verified = 0
        self.owner_row_rebuild_mismatch_keys: list[tuple[int, int]] = []
        if "owned_row_checksums" not in payload:
            return 0  # pre-feature checkpoint: nothing to prove against
        stored = dict(payload["owned_row_checksums"] or {})
        live = self._export_owned_row_checksums(use_cache=False)
        # Coverage is exact when the field is present (Review 51f2 review
        # #8): the saved owned-row set must be THIS process's owned-row set.
        # A hole means a topology/ownership change the modulus/roster gates
        # did not catch, or a truncated payload -- never a silent skip.
        if set(stored) != set(live):
            missing = sorted(set(live) - set(stored))
            unexpected = sorted(set(stored) - set(live))
            raise RuntimeError(
                "federated ReLoRA owned-row checksum coverage mismatch: "
                f"missing={missing[:8]} ({len(missing)} total) "
                f"unexpected={unexpected[:8]} ({len(unexpected)} total); "
                "the checkpoint's owned rows are not this process's owned rows"
            )
        mismatches: list[str] = []
        for name, expected in sorted(stored.items()):
            got = live[str(name)]
            expected_tuple = (
                int(expected[0]),
                int(expected[1]),
                str(expected[2]),
            )
            if got != expected_tuple:
                mismatches.append(
                    f"{name}: saved v{expected_tuple[0]}/s{expected_tuple[1]}/"
                    f"{expected_tuple[2][:12]} rebuilt v{got[0]}/s{got[1]}/"
                    f"{got[2][:12]}"
                )
                runtime_index, expert_id = str(name).split(":")
                self.owner_row_rebuild_mismatch_keys.append(
                    (int(runtime_index), int(expert_id))
                )
        self.owner_row_rebuild_mismatches = len(mismatches)
        self.owner_row_rebuild_verified = len(stored)
        if mismatches:
            mode = (
                os.environ.get(
                    "MESH_FEDERATED_RELORA_OWNER_ROW_CHECKSUM_MODE", "alert"
                )
                .strip()
                .lower()
            )
            message = (
                "[federated-relora] OWNER ROW REBUILD MISMATCH: "
                f"{len(mismatches)}/{len(stored)} owned rows re-derived "
                "from FP32 masters (codes/alphas/carry at the SAVED base and "
                "scale) differ from the live-bank bytes published under "
                "that version -- a save that was not fold-aligned (deadline "
                "latch with the owner's fold artifact pending, or master "
                "drift between folds under owner_full_control_variate). "
                "These keys are re-rooted at issued+1 by mandatory repair "
                "keyframes; first: "
                f"{mismatches[:8]}"
            )
            print(message, flush=True)
            if mode == "fail":
                raise RuntimeError(message)
        return len(mismatches)

    def state_dict(self) -> dict[str, object]:
        # Schema 10 == "offnode_code_banks is present and complete". With the
        # export disabled (or a roster that never spans nodes) the payload is
        # a plain schema-9 checkpoint: the absent key is the explicit legacy
        # marker, and the load path arms the per-key repair barrier instead
        # of trusting seed-identity banks. Never write 10 with empty banks.
        # Masters + owner optimizer state are copied below: land every
        # in-flight owner step first.
        self._fence_owner_masters()
        export_banks = self.roster_spans_nodes and os.environ.get(
            "MESH_FEDERATED_RELORA_CHECKPOINT_OFFNODE_CODES", "1"
        ) == "1"
        from mesh.runtime.owner_modulus import owner_modulus as _om

        payload: dict[str, object] = {
            "schema_version": 10 if export_banks else 9,
            # Ownership identity: which composer owns which experts is a
            # property OF this checkpoint's masters. A resume under a
            # different modulus would load masters for experts the rank no
            # longer owns (and miss ones it now does) — refuse at load.
            "owner_modulus": int(_om(self.world_size)),
            "owner_roster": int(self.world_size),
        }
        if export_banks:
            payload["offnode_code_banks"] = self._export_offnode_code_banks()
        # Owner rows are rebuilt from FP32 masters, with saved incumbent
        # support when hysteresis is active (synchronize_authoritative_codes).
        # Masters move at FOLD time (in commit_evidence_cohort) while
        # the bank row + version move at the fold artifact's ACTIVATION,
        # which a deadline-latched checkpoint drain freezes with the owner's
        # own artifact still queued. Such a save carries post-fold masters
        # under a pre-fold version: the rebuilt row at resume differs from
        # the bytes published under that version (51f2 fork class). Persist
        # the live-bank state checksum per owned row so the load can prove
        # (or loudly count) rebuild fidelity per key.
        payload["owned_row_checksums"] = self._export_owned_row_checksums()
        # Hysteresis makes incumbent support part of the quantizer state.
        # Fresh initialization cannot reproduce it from the masters alone.
        # Keep legacy checkpoints unchanged when hysteresis is disabled.
        if self.runtimes[0].scale_rows or (_ternary_24_enabled() and self.fold_hysteresis_margin()):
            payload["owned_code_support"] = {
                key: _pack_ternary_codes(
                    self._current_codes_and_alphas([
                        _FoldItem(*(int(part) for part in key.split(":")))
                    ])[0].reshape(self.matrix_count, -1)
                ).cpu()
                for key in payload["owned_row_checksums"]
            }
        payload.update({
            "config": asdict(self.runtimes[0].config),
            "runtimes": [runtime.state_dict() for runtime in self.runtimes],
            "optimizer": self.optimizer.state_dict(),
            "owned_masters": [
                {
                    int(local_id): {
                        "up": master.detach().cpu().clone(),
                        "dn": runtime.state.masters_dn[local_id]
                        .detach()
                        .cpu()
                        .clone(),
                        **(
                            {
                                "gate": runtime.state.masters_gate[
                                    local_id
                                ]
                                .detach()
                                .cpu()
                                .clone()
                            }
                            if runtime.has_gate
                            else {}
                        ),
                    }
                    for local_id, master in runtime.state.masters_up.items()
                }
                for runtime in self.runtimes
            ],
            "total_uplink_bytes": self.total_uplink_bytes,
            "total_downlink_bytes": self.total_downlink_bytes,
            "total_folds": self.total_folds,
            "owner_factor_anchors": {
                f"{runtime_index}:{expert_id}": values.detach().cpu().clone()
                for (runtime_index, expert_id), values in self.owner_factor_anchors.items()
            },
            "owner_outer_momentum": {
                f"{runtime_index}:{expert_id}": {
                    (
                        "dn" if projection == "down" else projection
                    ): value.detach().cpu().clone()
                    for projection, value in zip(
                        self.runtimes[runtime_index].projection_names,
                        values,
                        strict=True,
                    )
                }
                for (runtime_index, expert_id), values in self.owner_outer_momentum.items()
            },
            # Fold balance: the fleet term's Muon buffers (absent key = none).
            "fleet_muon_state": {
                f"{runtime_index}:{expert_id}": {
                    "folds": int(folds),
                    "buffers": tuple(value.detach().cpu().clone() for value in buffers),
                }
                for (runtime_index, expert_id), (buffers, folds) in self.fleet_muon_state.items()
            },
            "pending_owner_full_targets": {
                f"{runtime_index}:{expert_id}": {
                    "base_version": base_version,
                    "matrices": tuple(
                        value.detach().cpu().clone() for value in matrices
                    ),
                }
                for (
                    runtime_index,
                    expert_id,
                ), (
                    base_version,
                    matrices,
                ) in self.pending_owner_full_targets.items()
            },
            "owner_master_anchors": {
                f"{runtime_index}:{expert_id}": tuple(
                    value.detach().cpu().clone() for value in matrices
                )
                for (
                    runtime_index,
                    expert_id,
                ), matrices in self.owner_master_anchors.items()
            },
            "macro_flip_history": {
                f"{runtime_index}:{expert_id}:{matrix_offset}": tuple(
                    value.detach().cpu().clone() for value in history
                )
                for (
                    runtime_index,
                    expert_id,
                    matrix_offset,
                ), history in self.macro_flip_history.items()
            },
        })
        return payload

    def load_state_dict(self, payload: dict[str, object]) -> None:
        self._fence_owner_masters()
        schema_version = int(payload.get("schema_version", 1))
        if schema_version not in {4, 5, 6, 7, 8, 9, 10}:
            raise RuntimeError(
                f"unsupported federated ReLoRA checkpoint schema {schema_version}"
            )
        from mesh.runtime.owner_modulus import owner_modulus as _om

        # Ownership identity gate (see state_dict). Legacy checkpoints
        # (no key) recorded modulus == their roster; compare against that.
        _ckpt_roster = int(payload.get("owner_roster", self.world_size))
        _ckpt_modulus = int(payload.get("owner_modulus", _ckpt_roster))
        _live_modulus = int(_om(self.world_size))
        _live_non_owner = all(not rt.state.masters_up for rt in self.runtimes)
        _ckpt_non_owner = all(not masters for masters in (payload.get("owned_masters") or ()))
        _class_template_restore = (
            _live_non_owner and _ckpt_non_owner and _ckpt_roster <= int(self.world_size)
        )
        if not _class_template_restore and _ckpt_modulus != _live_modulus:
            raise RuntimeError(
                "federated ReLoRA checkpoint ownership mismatch: checkpoint "
                f"owner_modulus={_ckpt_modulus} (roster {_ckpt_roster}) but "
                f"this launch runs owner_modulus={_live_modulus} (roster "
                f"{self.world_size}); a modulus change remaps every expert "
                "and is only legal at a fresh generation"
            )
        # Roster too (Review re-review-2 #6): owner_factor_anchors are dense
        # [roster, factor_width] rows — restoring old-roster anchors into a
        # different-roster run subtracts misaligned contributor history at
        # the next aggregation (or shape-fails late). The async controller
        # already rejects roster changes; this covers coordinator-only
        # resumes with the same refusal.
        if not _class_template_restore and "owner_roster" in payload and _ckpt_roster != int(self.world_size):
            raise RuntimeError(
                "federated ReLoRA checkpoint roster mismatch: checkpoint "
                f"roster={_ckpt_roster} but this launch runs roster="
                f"{self.world_size}; contributor-axis state (factor "
                "anchors) does not migrate across roster changes"
            )
        expected_config = asdict(self.runtimes[0].config)
        checkpoint_config = dict(payload.get("config", {}))
        for key, value in asdict(FederatedReLoRAConfig()).items():
            checkpoint_config.setdefault(key, value)
        # Activation retention changes only the local backward execution plan.
        # It does not alter model, optimizer, fold, or wire semantics and may be
        # retuned after a resume for a different GPU memory envelope.
        checkpoint_config["activation_recompute"] = expected_config[
            "activation_recompute"
        ]
        # Pure-ReLoRA owner switch (owner_full_step) and the owner-adapter
        # subtraction coefficient it requires may change across a resume: the
        # owner optimizer state is dropped (load below) and every staged
        # target/anchor stays valid, so the next fold is well defined either
        # way. The coefficient is also a live control (fold_balance). Only
        # when this run disables the owner step: default resumes keep the
        # exact-equality check.
        _resume_from_owner_step = bool(
            checkpoint_config.get("owner_full_step", True)
        ) and not bool(expected_config.get("owner_full_step", True))
        for retune_field in (
            ("owner_full_step", "owner_subtraction_coefficient")
            if not expected_config.get("owner_full_step", True)
            else ()
        ):
            if checkpoint_config.get(retune_field) != expected_config.get(retune_field):
                print(
                    "[federated-relora] resume retunes "
                    f"{retune_field}: {checkpoint_config.get(retune_field)}"
                    f" -> {expected_config.get(retune_field)}",
                    flush=True,
                )
                checkpoint_config[retune_field] = expected_config.get(retune_field)
        # Fold CADENCE is wall-clock-bound and step-denominated: stage
        # transitions rescale it with grad-accum to HOLD the wall cadence
        # (scripts/c1t_stage_configs.py), so a resume across a stage
        # boundary legitimately carries different step counts (Review
        # round-2 #17 -- the exact-equality check was the third stage-
        # transition hard stop). Restored next_fold_steps stay on the old
        # schedule for at most one cycle: every fold re-arms its key at the
        # new cadence.
        for cadence_field in (
            "fold_start_step",
            "fold_every",
            "late_fold_start_step",
            "late_fold_every",
        ) + (("fold_every_tokens", "fold_min_steps", "cadence_stage_counts")
             if expected_config.get("fold_every_tokens", 0) else ()) + (
                 ("restart_every_folds",) if expected_config.get("restart_every_tokens", 0) else ()):
            if checkpoint_config.get(cadence_field) != expected_config.get(
                cadence_field
            ):
                print(
                    "[federated-relora] resume retunes fold cadence "
                    f"{cadence_field}: {checkpoint_config.get(cadence_field)}"
                    f" -> {expected_config.get(cadence_field)}",
                    flush=True,
                )
                checkpoint_config[cadence_field] = expected_config.get(
                    cadence_field
                )
        if checkpoint_config != expected_config:
            raise RuntimeError(
                "federated ReLoRA checkpoint configuration does not match the run"
            )
        for runtime, state in zip(
            self.runtimes, payload["runtimes"], strict=True
        ):
            runtime.load_state_dict(state)
        for runtime, masters in zip(
            self.runtimes, payload["owned_masters"], strict=True
        ):
            expected = set(runtime.state.masters_up)
            observed = {int(local_id) for local_id in masters}
            if expected != observed:
                raise RuntimeError(
                    "federated ReLoRA checkpoint owner-master roster mismatch"
                )
            for local_id, values in masters.items():
                local_id = int(local_id)
                runtime.state.masters_up[local_id].copy_(values["up"])
                runtime.state.masters_dn[local_id].copy_(values["dn"])
                if runtime.has_gate:
                    runtime.state.masters_gate[local_id].copy_(values["gate"])
        if _stage_seam_moment_drop_active():
            # §12 STAGE SEAM (Review final review B21 / convergence item 2):
            # MESH_STAGE_SEAM=1 drops EVERY optimizer-like state, and the
            # federated coordinator restores BEFORE the trainer's main-
            # optimizer seam guard — so the drop must happen HERE, or the
            # nested expert moments survive the seam. The entire
            # "optimizer" entry is skipped (the freshly constructed
            # FederatedReLoRAAdamW keeps its zero moments / step
            # counters), because everything it serializes is per-step-
            # calibrated inner-optimizer state:
            #   - adapter Adam/Muon moments (m, v) + int8 momentum scales
            #   - per-expert optimizer step counters (rewarm restarts
            #     fresh — the same contract as reset_expert_state)
            #   - owner fp32 AdamW opt_state (m_*/v_* moments + step)
            #   - owner Muon state (momentum / momentum_q /
            #     momentum_scales / normuon variance)
            # Everything else in the checkpoint is LANE/protocol state
            # and restores bitwise: banks + versions + checksums (the
            # runtime state_dicts + offnode_code_banks), fp32 masters,
            # factor/master anchors, pending owner targets, wire
            # references + EF residual, macro-flip history, and
            # owner_outer_momentum — the expert lane's OUTER momentum is
            # canonical-base state (STATELESS_FLEET.md §2 "fp32 outer
            # momenta"), aggregation-lane memory rather than per-box
            # moment calibration, exactly like the csrda/tree outer
            # momentum the seam also keeps (it rides
            # parallax_sync_state.production_async_v1, untouched by the
            # seam guard).
            print(
                "stage_seam_relora="
                + json.dumps(
                    {
                        "dropped": [
                            "optimizer.moments(adapter Adam/Muon m,v)",
                            "optimizer.adapter_momentum_scales",
                            "optimizer.steps(per-expert counters)",
                            "optimizer.owner_full_opt_state"
                            "(m_*/v_* moments + step)",
                            "optimizer.owner_muon_state"
                            "(momentum/momentum_q/momentum_scales"
                            "/variance)",
                        ],
                        "kept": [
                            "runtimes(banks/factors/anchors/versions"
                            "/alphas/carry/wire refs/EF residual)",
                            "owned_masters(fp32)",
                            "offnode_code_banks+row_checksums",
                            "owner_factor_anchors",
                            "owner_master_anchors",
                            "pending_owner_full_targets",
                            "macro_flip_history",
                            "owner_outer_momentum",
                            "byte/fold counters",
                        ],
                        "kept_outer_momentum_because": (
                            "outer momentum is LANE state (canonical "
                            "base §2 fp32 outer momenta), not per-box "
                            "Adam/Muon calibration; csrda/tree outer "
                            "momentum is likewise kept via "
                            "parallax_sync_state"
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        else:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.total_uplink_bytes = int(payload.get("total_uplink_bytes", 0))
        self.total_downlink_bytes = int(payload.get("total_downlink_bytes", 0))
        self.total_folds = int(payload.get("total_folds", 0))
        self.owner_factor_anchors = {
            tuple(int(part) for part in key.split(":")): values.to(
                device=(
                    self.runtimes[0].state.device
                    if self._owner_factor_anchor_device == "gpu"
                    else torch.device("cpu")
                ),
                # blocking: chained .clone() on an async D2H tears (ae07 class)
                non_blocking=False,
            ).clone()
            for key, values in payload.get("owner_factor_anchors", {}).items()
        }
        self.owner_outer_momentum = {
            parsed_key: tuple(
                values["dn" if projection == "down" else projection]
                .float()
                .to(
                    self.runtimes[parsed_key[0]]
                    .state.masters_up[
                        self.runtimes[parsed_key[0]].state.lid_of[parsed_key[1]]
                    ]
                    .device,
                    # blocking: chained .clone() on an async D2H tears (ae07 class)
                non_blocking=False,
                )
                .clone()
                for projection in self.runtimes[parsed_key[0]].projection_names
            )
            for key, values in payload.get("owner_outer_momentum", {}).items()
            for parsed_key in [tuple(int(part) for part in key.split(":"))]
        }
        # Absent in checkpoints from before the fold-balance controls: an
        # empty state starts cold buffers (the warmup ramp covers them).
        self.fleet_muon_state = {
            parsed_key: (
                tuple(
                    buffer.float()
                    .to(
                        self.runtimes[parsed_key[0]]
                        .state.masters_up[
                            self.runtimes[parsed_key[0]].state.lid_of[parsed_key[1]]
                        ]
                        .device,
                        non_blocking=False,
                    )
                    .clone()
                    for buffer in values["buffers"]
                ),
                int(values["folds"]),
            )
            for key, values in payload.get("fleet_muon_state", {}).items()
            for parsed_key in [tuple(int(part) for part in key.split(":"))]
        }
        self._fold_balance_pending = {}
        self._fold_term_norms = {}
        self._fold_muon_meta = {}
        self._fold_muon_pool = {}
        self._fleet_muon_prev_sketch = {}
        self.pending_owner_full_targets = {
            parsed_key: (
                int(values["base_version"]),
                tuple(
                    matrix.float()
                    .to(
                        self.runtimes[parsed_key[0]]
                        .state.masters_up[
                            self.runtimes[parsed_key[0]].state.lid_of[parsed_key[1]]
                        ]
                        .device,
                        # blocking: chained .clone() on an async D2H tears (ae07 class)
                non_blocking=False,
                    )
                    .clone()
                    for matrix in values["matrices"]
                ),
            )
            for key, values in payload.get("pending_owner_full_targets", {}).items()
            for parsed_key in [tuple(int(part) for part in key.split(":"))]
        }
        if schema_version >= 5:
            self.owner_master_anchors = {
                parsed_key: tuple(
                    matrix.float()
                    .to(
                        self._owner_master_anchor_storage_device(*parsed_key),
                        # blocking: chained .clone() on an async D2H tears (ae07 class)
                non_blocking=False,
                    )
                    .clone()
                    for matrix in matrices
                )
                for key, matrices in payload.get("owner_master_anchors", {}).items()
                for parsed_key in [tuple(int(part) for part in key.split(":"))]
            }
        else:
            # Schema 4 did not persist pre-window owner anchors. Starting from
            # the restored masters preserves update semantics; only the first
            # post-resume window's owner-delta telemetry loses pre-checkpoint
            # history.
            self.owner_master_anchors = {}
            for runtime_index, runtime in enumerate(self.runtimes):
                if not runtime.owner_full_enabled:
                    continue
                for expert_id in runtime.owner_expert_ids:
                    local_id = runtime.state.lid_of[expert_id]
                    matrices = [runtime.state.masters_up[local_id]]
                    if runtime.has_gate:
                        matrices.append(runtime.state.masters_gate[local_id])
                    matrices.append(runtime.state.masters_dn[local_id])
                    self.owner_master_anchors[(runtime_index, expert_id)] = tuple(
                        value.detach()
                        .float()
                        .to(
                            self._owner_master_anchor_storage_device(
                                runtime_index,
                                expert_id,
                            ),
                            non_blocking=True,
                        )
                        .clone()
                        for value in matrices
                    )
        if _resume_from_owner_step:
            self._reanchor_pure_owner_keys()
        self.macro_flip_history = {
            parsed_key: [
                value.to(dtype=torch.int8, device="cpu").clone()
                for value in history
            ]
            for key, history in payload.get("macro_flip_history", {}).items()
            for parsed_key in [tuple(int(part) for part in key.split(":"))]
        }
        # Schema 10: stage checkpointed off-node code banks so the
        # synchronize below installs the saved bank content for owners it
        # cannot reach, instead of leaving those experts at their seed
        # quantization. Coverage and per-row binding checksums are validated
        # HERE, before any install: a partial or mixed-snapshot payload must
        # stop the process, not silently strand right-version wrong-base
        # experts after their metadata already loaded. The whole tail runs
        # under one finally so the downgrade valve is consumed and the load
        # flag cleared on EVERY exit, including validation failures.
        try:
            self._load_code_banks_and_synchronize(payload, schema_version)
        finally:
            self._in_checkpoint_load = False
            # Single-use whether or not it fired: the valve exists for one
            # explicitly operator-armed load, never for later installs.
            self._accept_base_downgrade_token = False
            self._restored_offnode_code_banks = {}

    def _load_code_banks_and_synchronize(
        self,
        payload: dict[str, object],
        schema_version: int,
    ) -> None:
        banks_present = "offnode_code_banks" in payload
        if schema_version >= 10 and not banks_present:
            raise RuntimeError(
                "schema-10 federated ReLoRA checkpoint has no "
                "offnode_code_banks; refusing a resume that would revert "
                "off-node expert banks to their seed quantization"
            )
        expected_offnode = self._offnode_expert_keys()
        self._restored_offnode_code_banks = {}
        if banks_present:
            stored_bindings: dict[tuple[int, int], str] = {}
            for runtime_key, bank in dict(
                payload["offnode_code_banks"] or {}
            ).items():
                runtime_index = int(runtime_key)
                codes = bank["codes"]
                row_checksums = list(bank.get("row_checksums", []))
                expert_ids = [int(value) for value in bank["expert_ids"]]
                if len(row_checksums) != len(expert_ids):
                    raise RuntimeError(
                        "federated ReLoRA code bank rows and checksums "
                        f"disagree for runtime {runtime_index}: "
                        f"{len(expert_ids)} rows, {len(row_checksums)} checksums"
                    )
                for row_index, expert_id in enumerate(expert_ids):
                    self._restored_offnode_code_banks[
                        (runtime_index, expert_id)
                    ] = codes[row_index]
                    stored_bindings[(runtime_index, expert_id)] = row_checksums[
                        row_index
                    ]
            restored_keys = set(self._restored_offnode_code_banks)
            if restored_keys != expected_offnode:
                missing = sorted(expected_offnode - restored_keys)
                unexpected = sorted(restored_keys - expected_offnode)
                raise RuntimeError(
                    "federated ReLoRA code bank coverage mismatch (topology "
                    "changed or payload truncated): "
                    f"missing={missing[:8]} ({len(missing)} total) "
                    f"unexpected={unexpected[:8]} ({len(unexpected)} total). "
                    "Recovery: resume with the ORIGINAL roster/topology and "
                    "re-save, or start a fresh run -- a reshaped fleet "
                    "cannot adopt these banks."
                )
            # Bind every payload row to the metadata the runtime restore just
            # installed. Recomputing the state checksum from the PAYLOAD
            # codes against the RESTORED alphas/carry/versions proves both
            # halves came from the same snapshot -- a swapped row or a bank
            # mixed with another checkpoint's runtimes fails here.
            matrix_numel = self.runtimes[0].inter * self.runtimes[0].d_in
            verified_offnode_checksums: dict[tuple[int, int], str] = {}
            sorted_items = sorted(self._restored_offnode_code_banks.items())
            if self._fast_checksum_enabled() and len(sorted_items) > 1:
                from collections import deque as _deque

                pool = self._get_checksum_pool()
                max_inflight = min(24, max(4, (os.cpu_count() or 4) * 2))

                def _verify_one_offnode(args):
                    ri, eid, packed_cpu, alphas_cpu, carry_row, base_v, scale_v, scale_rows, expected_binding = args
                    codes = _unpack_ternary_codes(packed_cpu, matrix_numel).reshape(-1)
                    state_checksum = federated_expert_state_checksum(
                        codes,
                        alphas_cpu,
                        carry_row,
                        scale_version=scale_v,
                        scale_rows=scale_rows,
                    )
                    binding = self._bank_row_binding(ri, eid, base_v, state_checksum)
                    if binding != expected_binding:
                        raise RuntimeError(
                            "federated ReLoRA code bank row checksum mismatch "
                            f"for runtime {ri} expert {eid}: "
                            "codes and restored metadata are not from the same "
                            "snapshot"
                        )
                    return ri, eid, state_checksum

                pending_futs = _deque()
                try:
                    for (runtime_index, expert_id), packed in sorted_items:
                        runtime = self.runtimes[runtime_index]
                        alphas_cpu = torch.cat([
                            (runtime.state.a_dn if projection == "down" else getattr(runtime.state, f"a_{projection}"))
                            [runtime.state.lid_of[expert_id]].detach().cpu().reshape(-1)
                            for projection in runtime.projection_names
                        ])
                        carry_row = runtime.pack_carry_rows([expert_id])[0]
                        packed_cpu = packed.detach().cpu() if packed.is_cuda else packed
                        fut = pool.submit(
                            _verify_one_offnode,
                            (
                                runtime_index,
                                expert_id,
                                packed_cpu,
                                alphas_cpu,
                                carry_row,
                                int(runtime.base_versions[expert_id]),
                                int(runtime.scale_versions[expert_id]),
                                runtime.scale_rows,
                                stored_bindings[(runtime_index, expert_id)],
                            ),
                        )
                        pending_futs.append(fut)
                        if len(pending_futs) >= max_inflight:
                            ri, eid, cksum = pending_futs.popleft().result()
                            verified_offnode_checksums[(ri, eid)] = cksum
                    while pending_futs:
                        ri, eid, cksum = pending_futs.popleft().result()
                        verified_offnode_checksums[(ri, eid)] = cksum
                except BaseException:
                    while pending_futs:
                        pending_futs.popleft().cancel()
                    raise
            else:
                for (runtime_index, expert_id), packed in sorted_items:
                    runtime = self.runtimes[runtime_index]
                    codes = _unpack_ternary_codes(
                        packed, matrix_numel
                    ).reshape(-1)
                    alphas = torch.cat([
                        (runtime.state.a_dn if projection == "down" else getattr(runtime.state, f"a_{projection}"))
                        [runtime.state.lid_of[expert_id]].detach().cpu().reshape(-1)
                        for projection in runtime.projection_names
                    ])
                    state_checksum = federated_expert_state_checksum(
                        codes,
                        alphas,
                        runtime.pack_carry_rows([expert_id])[0],
                        scale_version=int(runtime.scale_versions[expert_id]),
                        scale_rows=runtime.scale_rows,
                    )
                    binding = self._bank_row_binding(
                        runtime_index,
                        expert_id,
                        int(runtime.base_versions[expert_id]),
                        state_checksum,
                    )
                    if binding != stored_bindings[(runtime_index, expert_id)]:
                        raise RuntimeError(
                            "federated ReLoRA code bank row checksum mismatch "
                            f"for runtime {runtime_index} expert {expert_id}: "
                            "codes and restored metadata are not from the same "
                            "snapshot"
                        )
                    verified_offnode_checksums[(runtime_index, expert_id)] = state_checksum
            if self._accept_base_downgrade_token:
                print(
                    "[federated-relora] refusing "
                    "MESH_FEDERATED_RELORA_ACCEPT_BASE_DOWNGRADE on a "
                    "schema-10 checkpoint: validated bank coverage makes "
                    "the recovery valve unnecessary and unsafe",
                    flush=True,
                )
                self._accept_base_downgrade_token = False
        elif expected_offnode:
            # Legacy resume on a spanning roster: the off-node banks below
            # are about to be left at their seed quantization. Arm the
            # per-key repair barrier -- folds and evidence for these keys
            # stay blocked until an authoritative install (the post-resume
            # owner keyframe) commits, so wrong-base adapters can never fold
            # into right-version masters.
            self.unrepaired_offnode_keys = set(expected_offnode)
            print(
                "[federated-relora] UNSAFE legacy resume: "
                f"{len(expected_offnode)} off-node expert banks revert to "
                "seed quantization; folds/evidence for those keys are "
                "blocked until keyframe repair. Re-save with schema-10 "
                "code banks to make resumes bank-exact.",
                flush=True,
            )
        self._in_checkpoint_load = True
        owned_codes = None
        if "owned_code_support" in payload:
            support = payload["owned_code_support"]
            expected = {
                f"{ri}:{eid}" for ri, rt in enumerate(self.runtimes)
                for eid in range(rt.n_experts)
                if self._owner(_FoldItem(ri, eid)) == self.composer_id
            }
            if set(support) != expected:
                raise RuntimeError("federated ReLoRA owned-code support coverage mismatch")
            owned_codes = {}
            for key, packed in support.items():
                ri, eid = (int(part) for part in key.split(":"))
                rt = self.runtimes[ri]
                width = rt.inter * rt.d_in
                if tuple(packed.shape) != (len(rt.projection_names), (width + 3) // 4):
                    raise RuntimeError("federated ReLoRA owned-code support shape mismatch")
                owned_codes[(ri, eid)] = packed
        if owned_codes is None:
            self.synchronize_authoritative_codes()
        else:
            self.synchronize_authoritative_codes(owned_codes=owned_codes)
        if banks_present and verified_offnode_checksums and self._fast_checksum_enabled():
            for (ri, eid), cksum in verified_offnode_checksums.items():
                self._put_cached_row_checksum(ri, eid, cksum)
        # Owner rows were just REBUILT from masters; prove they are the bytes
        # the save's live bank held under the same version (or count and
        # shout -- see _verify_owned_row_rebuild).
        self._verify_owned_row_rebuild(payload)
