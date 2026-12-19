"""Live, no-restart owner promotion TRIGGER for the production trainer.

Track B5 (RELIABILITY_CAMPAIGN.md; DRILLS.md D2). The pieces existed —
the pure machine (promotion.py), the executor (promotion_executor.
run_promotion), the production hooks (promotion_adoption.
ProductionPromotionHooks), the relay side (server GetAssignment /
ProposeAssignment / ActivateAssignment, escrow, promotion heads) — but
nothing in the trainer ever CALLED them: owner n14 died on 2026-09-07 and
the fleet held. This module is the caller. It runs on the TRAINING
THREAD at a model-safe boundary (the periodic trigger poll in the step
loop, or from inside the start-line owner hold via
``LaunchGate.wait(while_held=...)`` where the model is idle by
construction) and consumes exactly what the coordinator side writes into
the relay AssignmentStore.

Roles (decided identically on every rank of a box from one broadcast
snapshot of the relay state):

* ADOPTER — a PENDING record maps the block's checkpoint slot to THIS
  physical node: run the full machine (fence -> RECONCILE -> snapshot ->
  stage -> escrow -> CAS (idempotent: the coordinator's PENDING is
  re-proposed byte-identically) -> heads -> local install -> activate ->
  ACTIVE). RECONCILE (2026-09-12, CPU soak ``owner_death_between_saves``):
  after FREEZE and before VERIFY_BANK every rank converges its resident
  bank for the adopted keys to ONE authority, the relay keyframe head
  store's head per key (the dead owner's last publication): a rank BEHIND
  the head fetches and installs the head frame (the join-hydration head
  source + the receiver's own admission gate, on the training thread), a
  rank AT the head keeps it, a rank AHEAD of the head or holding another
  checksum at the head's version is a TORN box (abort ``bank_torn``, a
  durable per-rank row naming the keys/versions). Without it a per-rank
  version skew for a dead owner's keys was PERMANENT (no new rows ever
  arrive for them) and every attempt aborted ``rank_error`` forever. Then
  flip the roles: expert-lane owner duties (bank adoption rebinds the
  owner structures, owner rows cold + per-row rewarm), the checkpoint
  slot (a fleet-checkpoint coordinator is rebuilt for the adopted slot
  from the ACTIVE record — MESH_FLEET_CHECKPOINT_SLOT is no longer an env
  contract), the trunk-lane role weight (backbone weight 1 + re-register,
  TrunkLearner.set_owner_role; the relay-side syncer home follows the
  ACTIVE record through ``roster_with_assignment``) and the process-wide
  routing registry (controller.set_owner_assignment, LAST).
* HOLDER (planned handoff, ``mode: handoff``) — the CURRENT holder is
  alive: at its next boundary it drains the block (lands owner masters,
  flushes its publish queue, mints one fresh keyframe per key so every
  consumer — the adopter included — holds exactly the holder's deployed
  content), ships its WARM owner optimizer rows + fp32 masters as escrowed
  sibling artifacts (``warm_owner_state:<wire_key>``, bound to the pending
  digest), freezes its writer role for the block and records the
  ``holder_drained:slot=<slot>`` head. After ACTIVE it DEMOTES itself
  (owner structures shrink, masters drop, checkpoint slot released, trunk
  weight 0, routing follows the record) and never re-acquires the block.
* SURVIVOR — every other node installs each new ACTIVE record at the
  trigger cadence (routing flips fleet-wide; evidence for the block goes
  to the new holder) and, while a PENDING stands, a healthy prior-holder
  node publishes its consumer-bank attestation for the block
  (``adoption_attest:slot=<slot>:composer=<cid>``) so the adopter's
  snapshot reaches its >= 2 independent attestations over the relay.

Contract with the coordinator side (what this module CONSUMES):

* The PENDING record is the ``OwnerAssignment`` JSON in
  ``AssignmentState.pending_json`` (served by any relay). Fields used:
  ``run_id``/``generation`` (must match this trainer), ``revision``,
  ``prev_digest`` (must name the ACTIVE record, or — higher-term retry — a
  PENDING this box has seen), ``checkpoint_slot_to_node`` (exactly ONE
  block moves vs. the parent: that slot; its new node is the adopter,
  the parent's node is the holder/dead node), ``activation_step`` (the
  model-safe boundary; with MESH_PROMOTION_ACTIVATE_AT=pending it is also
  the ``at_step`` sent to ActivateAssignment, so the coordinator sets it to
  a FINALIZED fleet-checkpoint step — the relay's B13b fence), the block's
  ``slot_terms`` (the new term; used as the machine's ``term_floor`` so the
  candidate this box rebuilds digests to the standing PENDING), and an
  optional top-level ``mode`` key (``"failover"`` default | ``"handoff"``;
  ignored by the record parser, read here from the raw JSON).
* Optional promotion head ``promotion_intent:slot=<slot>`` (PutPromotionHeads,
  ``writer_term`` = the block's new term):
  ``{"schema": "promotion_intent:1", "mode": "failover"|"handoff",
  "pending_digest": ..., "checkpoint_slot": N, "adopter_node": A,
  "holder_node": H, "writer_term": T, "failure_proof": {"dead_node": H,
  "kind": "lease_expired"|"positive", "detail": "...", "observed_step": S},
  "requested_step": S}``. ``mode`` here overrides nothing in the record
  but fills in when the record carries none. Without a failure proof, a
  failover over a RETIRED block derives one from the retirement (kind
  positive, observed_step = the retire record's activation step); any
  other failover without a proof is REFUSED (absence is not death).
* Written by THIS module for the coordinator/others to consume:
  ``holder_drained:slot=<slot>`` = ``{"schema": "holder_drained:1",
  "node": H, "slot": N, "step": S, "digest": <pending digest>,
  "writer_term": T, "warm_state": {wire_key: cid}, "masters_included":
  true, "bank": {wire_key: [base, scale, checksum]} (the exporting rank's
  resident tuple at drain time), "exported_by": {wire_key: rank}}``. A
  block is drained RANK-SPLIT (2026-09-12): an original holder's ranks each
  own one slot of the block (fp32 masters + optimizer rows for those experts
  only), so every key is landed, minted and exported by the lowest rank
  that owns it (``CMD_DRAIN`` + a gather; a transport without a gather --
  the terminal filesystem epoch -- keeps the leader-only drain).
  The coordinator's post-retirement fallback of a drained handoff (the
  holder demoted at the retirement and cannot re-drain for a new
  candidate) publishes a FAILOVER-mode intent that carries the drain's
  ``warm_state`` + ``warm_bank`` (the ``bank`` above): the adopter applies
  a key's warm masters only when its resident checksum after the install
  still equals the drain-time checksum (``promotion_warm_state_SKIPPED
  reason=content_moved`` otherwise; ``promotion_role_flip warm_source=
  drained|intent``).
  ``owner_full_disabled`` refuses BOTH the drain and the adoption on a
  trainer that does not run ``merge_rule=owner_full_control_variate``:
  without owner-full masters ``owner_expert_ids`` is empty on every runtime
  (a legitimate owner looks like a non-owner to every owner-state check --
  the v12 CPU soak's ``holder_not_owner`` on a live holder) and
  ``rebind_owner_block`` refuses the adoption post-commit anyway.
  ``adoption_attest:slot=<slot>:composer=<cid>`` =
  ``{"schema": "adoption_attest:1", "source_composer": C, "pending_digest":
  ..., "prior_digest": ..., "writer_term": T, "entries": {wire_key: [base,
  scale, checksum, observed_term]}}``; and on a post-commit failure the
  local file ``<state dir>/promotion_retry_directive.json`` =
  ``{"against_digest", "checkpoint_slot", "term_floor", "node", "step"}``
  (the HigherTermRetry the coordinator turns into a higher-term PENDING
  naming ANOTHER adopter; this box burns the digest and never retries it).
  The SAME directive is published when a promotion aborts
  MESH_PROMOTION_ABORT_RETRY_LIMIT times in a row on one pending digest
  (``promotion_abandoned=``): the adopter stops retrying, the coordinator
  names another adopter, and survivors treat the PENDING the directive
  names as gone (no attestation churn, no ``role=survivor pending`` line
  per poll). The coordinator's retry intent names the ORIGINAL dead node
  as ``holder_node`` / ``failure_proof.dead_node``; the trainer accepts
  that form as well as the burned adopter (the machine's dead node for the
  chained candidate) and normalizes the proof.
* The relay assignment chain is LINEAR with one PENDING slot: a burned
  PENDING can only be superseded by a same-block adoption chained onto it
  (server r2 P0-4; a retirement chained onto it is refused as
  retire+remap). Until a replacement adopter's CAS lands, another slot's
  FENCE/RETIRE waits at the coordinator (``pending_conflict``) -- but its
  HOLDER DRAIN never does: every intent head is parsed against the ACTIVE
  record independently of a PENDING standing for another block (the soak's
  box-0 handoff never drained behind box-3's stuck adoption), and an
  adopter whose CAS could not win while another block's PENDING stands
  waits (``pending_other_slot``) instead of staging/discarding every poll.

Flags (all documented here; defaults keep the production behaviour of
start012 — the trigger is OFF):

* MESH_PROMOTION_TRIGGER=0|1 — build and service the trigger (default 0).
* MESH_PROMOTION_TRIGGER_POLL_STEPS (24) — step cadence of the relay
  poll in the training loop (rank 0 fetches, verdict broadcast locally).
* MESH_PROMOTION_TRIGGER_HOLD_POLL_S (10) — wall-clock cadence of the
  poll while the start-line owner gate holds the trainer.
* MESH_PROMOTION_PHASE_BUDGET_S (120) — bound per machine phase; a phase
  that would exceed it aborts pre-CAS (retried at the next poll).
* MESH_PROMOTION_ATTEST_WAIT_S (60) — bounded wait for >= min
  attestations (subset of the phase budget).
* MESH_PROMOTION_MIN_ATTESTATIONS (2), MESH_PROMOTION_ESCROW_QUORUM (2).
* MESH_PROMOTION_ACTIVATE_AT=pending|current — ``at_step`` for the relay
  activation: the PENDING's activation_step (default; matches the relay's
  finalized-step fence) or the trainer's current step (drills with
  MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE=0).
* MESH_PROMOTION_HANDOFF_DRAIN_BUDGET_S (300) — the holder's drain bound;
  a holder that cannot drain in time aborts its drain cleanly (nothing
  published, no drained head) and the map stays untouched.
* MESH_PROMOTION_OWNER_REWARM_STEPS (64) — per-row owner LR rewarm for
  adopted (cold) rows.
* MESH_PROMOTION_REWARM_CONTRIBUTION_RAMP=1|0 (1) and
  MESH_PROMOTION_REWARM_CONTRIBUTION_FLOOR (0.25) — re-established owner
  damping: during the rewarm window the adopted block's OUTWARD
  contribution — the new owner's own evidence-row weight (assignment
  count) for its adopted experts, hence its share of every fold and of
  the keyframes those folds publish — ramps linearly from the floor to
  1.0 (FederatedReLoRAAdamW.owner_contribution_scale, applied in
  FederatedReLoRAAsyncBridge.capture_local_head). Consumers see only a
  smaller count. Structurally inert after the window: the multiplier is
  exactly 1.0 and never applied, which is why the default is ON.
* MESH_PROMOTION_ABORT_RETRY_LIMIT (3) — consecutive box-local aborts of
  ONE pending digest (``rank_error``, ``bank_torn``, ``reconcile_error``,
  ``hook_error``, the machine's own pre-CAS codes ...; never the relay-side
  waits ``cas_lost`` / ``attestations`` / ``fence_incomplete`` /
  ``cas_rpc_failed`` / ``evidence_failed``) after which the adopter
  ABANDONS the digest: burns it locally, publishes the higher-term retry
  directive (``promotion_retry:slot=S``, term_floor = the block's new term
  + 1) and never retries it. 0 = unbounded (the pre-2026-09-12 livelock).
* MESH_PROMOTION_RECONCILE_BUDGET_S (0 = the phase budget) — wall-clock
  bound of the per-rank head fetch + install during RECONCILE.
* MESH_PROMOTION_STATE_DIR — where the trigger persists its small state
  (burned digests, demoted/adopted slots, restart watermark, the abort
  streak, the retry directive); default: the run's log directory.
* MESH_PROMOTION_RELAYS — comma list of relay endpoints for the fence /
  escrow / heads surface; default: the backbone connection's endpoint
  plus the peers Register returned (INV-2: trainers dial relays only).
* MESH_FINALITY_ATTEST=1|0 (1) and MESH_FINALITY_ATTEST_STEPS (0 = the
  poll cadence) — assignment-finality attestations (R1,
  mesh/runtime/assignment_finality.py): rank 0 publishes head
  ``finality_attest:node=<N>`` (writer_term = step) carrying its installed
  ACTIVE digest/revision, its installed trunk publication version per
  fragment (RoleFlipHooks.trunk_versions) and its expert keyframe frontier
  per checkpoint slot ({wire_key: [base, scale]}). The coordinator builds
  the ``assignment_finality:slot=S`` certificate from a quorum of these, so
  an owner death before the first checkpoint can still be fenced/adopted.
  Only active under MESH_PROMOTION_TRIGGER=1 (the site is not built
  otherwise). An intent whose ``finality.kind`` is ``genesis`` may carry
  ``requested_step`` 0 (activation at step 0: genesis finality).

Log tokens (stable ``key=value`` JSON lines): promotion_trigger_state=,
promotion_trigger_wait=, promotion_trigger_refused=, promotion_started=,
promotion_result=, promotion_role_flip=, promotion_retry_directive=,
promotion_holder_drained=, promotion_holder_demoted=,
promotion_attestation_published=, owner_assignment_install=,
promotion_zombie_REFUSED=, promotion_trigger_ERROR=,
finality_attest_published=, promotion_block_fenced_pending=,
promotion_reconcile= (every rank: at/behind/installed counts and the
non-``at`` rows), promotion_reconcile_ERROR= (the torn rank's durable
row), promotion_abandoned= (the retry bound reached: burned digest +
directive).
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import dataclasses
import hashlib
import io
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from mesh.runtime.async_expert_state import CommittedInstallError
from mesh.runtime.owner_assignment import (
    AssignmentError,
    OwnerAssignment,
    assignment_digest,
    identity_assignment,
    promote_block,
)
from mesh.runtime.promotion import (
    PROOF_LEASE_EXPIRED,
    PROOF_POSITIVE,
    REQUIRED_RESET_DOMAINS,
    ActivationReport,
    BankAttestation,
    BankKeyState,
    CatalogEntry,
    ColdOptimizerContract,
    FailureProof,
    HeadResetReport,
    HigherTermRetry,
    LocalInstallEntry,
    MasterStagingEntry,
    PromotionAborted,
    PromotionContext,
    PromotionError,
    PromotionPhase,
    StagingBundle,
)
from mesh.runtime.promotion_adoption import (
    AdoptionInstaller,
    ProductionPromotionHooks,
)
from mesh.runtime.promotion_executor import (
    PromotionResult,
    RelayAssignmentClient,
    _candidate_preview,
    run_promotion,
)

# ---- flags -----------------------------------------------------------------

ENV_ENABLE = "MESH_PROMOTION_TRIGGER"
ENV_POLL_STEPS = "MESH_PROMOTION_TRIGGER_POLL_STEPS"
ENV_HOLD_POLL_S = "MESH_PROMOTION_TRIGGER_HOLD_POLL_S"
ENV_PHASE_BUDGET_S = "MESH_PROMOTION_PHASE_BUDGET_S"
ENV_ATTEST_WAIT_S = "MESH_PROMOTION_ATTEST_WAIT_S"
ENV_MIN_ATTESTATIONS = "MESH_PROMOTION_MIN_ATTESTATIONS"
ENV_ESCROW_QUORUM = "MESH_PROMOTION_ESCROW_QUORUM"
ENV_ACTIVATE_AT = "MESH_PROMOTION_ACTIVATE_AT"
ENV_HANDOFF_DRAIN_BUDGET_S = "MESH_PROMOTION_HANDOFF_DRAIN_BUDGET_S"
ENV_OWNER_REWARM_STEPS = "MESH_PROMOTION_OWNER_REWARM_STEPS"
ENV_CONTRIBUTION_RAMP = "MESH_PROMOTION_REWARM_CONTRIBUTION_RAMP"
ENV_CONTRIBUTION_FLOOR = "MESH_PROMOTION_REWARM_CONTRIBUTION_FLOOR"
ENV_STATE_DIR = "MESH_PROMOTION_STATE_DIR"
ENV_RELAYS = "MESH_PROMOTION_RELAYS"
ENV_FINALITY_ATTEST = "MESH_FINALITY_ATTEST"
ENV_FINALITY_ATTEST_STEPS = "MESH_FINALITY_ATTEST_STEPS"
ENV_ABORT_RETRY_LIMIT = "MESH_PROMOTION_ABORT_RETRY_LIMIT"
ENV_RECONCILE_BUDGET_S = "MESH_PROMOTION_RECONCILE_BUDGET_S"
ENV_ASYNC_POLL = "MESH_PROMOTION_TRIGGER_ASYNC"
ENV_ACTIVATION_RETRY_LIMIT = "MESH_PROMOTION_ACTIVATION_RETRY_LIMIT"
PROGRESS_SCHEMA = "promotion_progress:1"


def progress_head_key(checkpoint_slot: int) -> str:
    """The adopter's attempt-progress head (read by the coordinator: a chosen adopter
    that is still installing is never reselected -- 2026-09-23 slot-0 incident)."""
    return f"promotion_progress:slot={int(checkpoint_slot)}"

# Abort codes that describe the RELAY/COORDINATOR side not being ready (another
# candidate's map stands, attestors have not published, a relay is unreachable,
# a CAS outcome is unknown): they never count toward the abort retry bound.
RETRY_BOUND_EXEMPT_CODES = frozenset({"cas_lost", "attestations", "fence_incomplete", "cas_rpc_failed", "evidence_failed", "reconcile_pending",
                                      "intent_superseded", "assignment_base_changed"})
# F3 (2026-09-23 slot 14): pre-CAS aborts the SAME adopter should simply retry (the relay
# heads were unreadable / DEADLINE_EXCEEDED, a receiver prepare was in flight, the CAS
# outcome was unknown, attestors had not published). The progress head carries
# ``retryable`` so the coordinator keeps the adopter instead of reselecting, and the
# trainer retries at its NEXT step (urgent poll) instead of the next 24-step poll.
RETRYABLE_ABORT_CODES = frozenset({"reconcile_error", "reconcile_pending", "cas_rpc_failed", "attestations",
                                   "fence_incomplete", "evidence_failed", "hook_error", "cas_lost", "assignment_base_changed",
                                   "intent_superseded"})
# the most next-step retry wakes one intent gets before the cadence poll takes over
RETRY_WAKE_LIMIT = 5
EXPERT_SYNC_SCHEMA = "expert_sync:1"
# I8 (rca_join sections 6-7, RC10): an adopter becomes a checkpoint WRITER at activation.
# Learners boot with the learner save policy (SAFE_RECLAIM=0, the 93e9 successor wave)
# while owners are measured at ~109.8e9: the owner wave the adopter must be able to hold
# is sealed as MESH_CHECKPOINT_OWNER_WAVE_BYTES (fallback: the node's own initial wave).
ENV_OWNER_WAVE = "MESH_CHECKPOINT_OWNER_WAVE_BYTES"
ENV_CHECKPOINT_DIR = "MESH_PROMOTION_CHECKPOINT_DIR"
ENV_REQUIRE_OWNER_CAPACITY = "MESH_PROMOTION_REQUIRE_OWNER_CAPACITY"


def _gpu_headroom_verdict() -> dict:
    """Is THIS rank's GPU genuinely full (b131)? The process CUDA memory budget
    answers with a sanity floor (device free + reusable allocator cache, never a
    prediction of the adoption's growth: an adopter that later OOMs is a dead
    owner the normal failover replaces); no budget (CPU / budget off) = ok. A
    probe failure is a refusal."""
    try:
        from mesh.runtime.cuda_memory_guard import adoption_headroom_verdict

        return dict(adoption_headroom_verdict())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"gpu_headroom_probe_failed:{type(exc).__name__}"}


def _require_gpu_headroom() -> None:
    """Every rank's pre-CAS freeze vote: raise (the vote fails, the attempt
    aborts before any CAS) when this rank's GPU cannot hold an owner slot."""
    verdict = _gpu_headroom_verdict()
    if verdict.get("ok") is False:
        raise RuntimeError(f"gpu_headroom_insufficient: {json.dumps(verdict, sort_keys=True)}")


def _require_owner_capacity() -> bool:
    return str(os.environ.get(ENV_REQUIRE_OWNER_CAPACITY, "0")).strip() == "1"
# bookkeeping errors (receiver + reconcile) counted as "recent" in the attestation
EXPERT_SYNC_ERROR_WINDOW_S = 600.0

MODE_FAILOVER = "failover"
MODE_HANDOFF = "handoff"
# The coordinator's RETRACTION of an intent it aborted (a handoff whose drain timed
# out): the head keeps its key and writer term, carries mode "withdrawn" and names
# nobody. Every trainer drops the candidate silently -- a holder that drained for
# it abandons the drain (resumes owner duties), the adopter never proposes -- so a
# coordinator abort and the trainers' autonomous intent-only completion can no
# longer disagree about the map (CPU soak 2026-09-12: the trainers completed the
# handoff minutes after the coordinator had written aborted.json).
MODE_WITHDRAWN = "withdrawn"

ROLE_ADOPTER = "adopter"
ROLE_HOLDER = "holder"
ROLE_SURVIVOR = "survivor"

INTENT_SCHEMA = "promotion_intent:1"
DRAINED_SCHEMA = "holder_drained:1"
ATTEST_SCHEMA = "adoption_attest:1"
WARM_STATE_SCHEMA = "warm_owner_state:1"
RETRY_DIRECTIVE_FILE = "promotion_retry_directive.json"
STATE_FILE = "promotion_trigger_state.json"


def trigger_enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_ENABLE, "0")).strip() == "1"


@dataclass(frozen=True)
class TriggerConfig:
    poll_steps: int = 24
    hold_poll_s: float = 10.0
    phase_budget_s: float = 120.0
    attest_wait_s: float = 60.0
    min_attestations: int = 2
    escrow_quorum: int = 2
    activate_at: str = "pending"
    handoff_drain_budget_s: float = 300.0
    owner_rewarm_steps: int = 64
    # Re-established owner damping: the adopted block's outward
    # contribution (the owner's own evidence-row weight for its adopted
    # experts) ramps floor -> 1.0 over the rewarm window. ON by default:
    # the multiplier is structurally 1.0 (never applied) after the window.
    contribution_ramp: bool = True
    contribution_floor: float = 0.25
    # Assignment-finality attestations (R1): published every attest_steps
    # (0 = the poll cadence) while the trigger is built.
    finality_attest: bool = True
    attest_steps: int = 0
    # Consecutive box-local aborts of one pending digest before the adopter
    # abandons it (burned digest + retry directive). 0 = unbounded.
    abort_retry_limit: int = 3
    # Wall-clock bound of the per-rank RECONCILE (head fetch + install); 0 =
    # the phase budget.
    reconcile_budget_s: float = 0.0
    # WP8 (2026-09-14): the leader's relay reads of a poll (GetAssignment +
    # GetPromotionHeads on EVERY pinned relay, sequential WAN RPCs) and the
    # attestation put run on a poll worker thread instead of the training
    # thread (measured ~10 s every 24 steps on every box of the P2 rescue:
    # 6.6% of wall time, the 7 other ranks waiting at the lockstep
    # broadcast). The snapshot for the poll at step S is fetched at step
    # S-1 -- one step older than today's inline read, which a 24-step
    # cadence already tolerates; the plan / lockstep / execute path is
    # unchanged and still runs on every rank at step S. Default off =
    # today's inline RPCs.
    async_poll: bool = False
    # An adopter whose LOCAL install completed but whose relay activation is still
    # refused (the digest is PENDING at the authority: finality not yet visible, a
    # transient authority error) retries the (idempotent) activation at this many
    # polls before it ABANDONS the attempt conditionally at the authority (withdraw
    # iff still PENDING; 2026-09-23 slot-13 review P0). An unknown outcome never
    # counts: nothing destructive runs while the authority cannot answer.
    activation_retry_limit: int = 5

    @property
    def contribution_floor_effective(self) -> float:
        return float(self.contribution_floor) if self.contribution_ramp else 1.0

    @property
    def attest_steps_effective(self) -> int:
        return int(self.attest_steps) if int(self.attest_steps) > 0 else int(self.poll_steps)

    @property
    def reconcile_budget_effective(self) -> float:
        return float(self.reconcile_budget_s) if float(self.reconcile_budget_s) > 0 else float(self.phase_budget_s)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "TriggerConfig":
        env = os.environ if env is None else env

        def _int(name: str, default: int) -> int:
            raw = str(env.get(name, "")).strip()
            return int(raw) if raw else int(default)

        def _float(name: str, default: float) -> float:
            raw = str(env.get(name, "")).strip()
            return float(raw) if raw else float(default)

        activate_at = str(env.get(ENV_ACTIVATE_AT, "pending")).strip() or "pending"
        if activate_at not in ("pending", "current"):
            raise ValueError(f"{ENV_ACTIVATE_AT} must be pending|current, got {activate_at!r}")
        cfg = cls(
            poll_steps=_int(ENV_POLL_STEPS, 24),
            hold_poll_s=_float(ENV_HOLD_POLL_S, 10.0),
            phase_budget_s=_float(ENV_PHASE_BUDGET_S, 120.0),
            attest_wait_s=_float(ENV_ATTEST_WAIT_S, 60.0),
            min_attestations=_int(ENV_MIN_ATTESTATIONS, 2),
            escrow_quorum=_int(ENV_ESCROW_QUORUM, 2),
            activate_at=activate_at,
            handoff_drain_budget_s=_float(ENV_HANDOFF_DRAIN_BUDGET_S, 300.0),
            owner_rewarm_steps=_int(ENV_OWNER_REWARM_STEPS, 64),
            contribution_ramp=str(env.get(ENV_CONTRIBUTION_RAMP, "1")).strip() != "0",
            contribution_floor=_float(ENV_CONTRIBUTION_FLOOR, 0.25),
            finality_attest=str(env.get(ENV_FINALITY_ATTEST, "1")).strip() != "0",
            attest_steps=_int(ENV_FINALITY_ATTEST_STEPS, 0),
            abort_retry_limit=_int(ENV_ABORT_RETRY_LIMIT, 3),
            reconcile_budget_s=_float(ENV_RECONCILE_BUDGET_S, 0.0),
            async_poll=str(env.get(ENV_ASYNC_POLL, "0")).strip() == "1",
            activation_retry_limit=_int(ENV_ACTIVATION_RETRY_LIMIT, 5),
        )
        if cfg.activation_retry_limit < 1:
            raise ValueError(f"{ENV_ACTIVATION_RETRY_LIMIT} must be >= 1")
        if cfg.poll_steps < 1 or cfg.phase_budget_s <= 0 or cfg.hold_poll_s <= 0:
            raise ValueError("promotion trigger cadence/budget must be positive")
        if cfg.attest_steps < 0:
            raise ValueError(f"{ENV_FINALITY_ATTEST_STEPS} must be >= 0")
        if cfg.abort_retry_limit < 0:
            raise ValueError(f"{ENV_ABORT_RETRY_LIMIT} must be >= 0 (0 = unbounded)")
        if cfg.reconcile_budget_s < 0:
            raise ValueError(f"{ENV_RECONCILE_BUDGET_S} must be >= 0 (0 = the phase budget)")
        if not 0.0 < cfg.contribution_floor <= 1.0:
            raise ValueError(f"{ENV_CONTRIBUTION_FLOOR} must be in (0, 1], got {cfg.contribution_floor}")
        return cfg


# ---- errors ----------------------------------------------------------------


class TriggerRefusal(PromotionError):
    """A PENDING/ACTIVE state this box refuses to act on (logged, retried
    or skipped; never silently ignored)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"promotion trigger refused [{code}]: {detail}")
        self.code = code
        self.detail = detail


class ZombieOwnerRefused(RuntimeError):
    """This box holds owner state for a block the ACTIVE assignment gave
    to another node: a returning dead owner. Fail closed."""


class PromotionIntegrityError(RuntimeError):
    """An invariant the transaction relies on is violated locally."""


# ---- contract keys -------------------------------------------------------


def intent_head_key(checkpoint_slot: int) -> str:
    return f"promotion_intent:slot={int(checkpoint_slot)}"


def drained_head_key(checkpoint_slot: int) -> str:
    return f"holder_drained:slot={int(checkpoint_slot)}"


def drain_attempt_id(head: Mapping | None) -> tuple:
    """The identity of ONE drain attempt: (digest, intent nonce, drain step). A
    tombstone (``abandoned``) is written for exactly this attempt -- a FRESH drain of
    the same digest at the same term (a retried handoff request) carries another
    nonce/step and is never overwritten by a replayed tombstone (2026-09-12)."""
    head = head if isinstance(head, Mapping) else {}
    try:
        step = int(head.get("step", 0) or 0)
    except (TypeError, ValueError):
        step = 0
    return (str(head.get("digest", "") or ""), str(head.get("intent_nonce", "") or ""), step)


def intent_completed_by(active: OwnerAssignment | None, intent: Mapping) -> bool:
    """True when the transition ``intent`` names already ACTIVATED: the ACTIVE record
    maps the block to the intent's adopter, un-retired, at or above the intent's
    writer term. Such a head is TERMINAL for every trainer (the coordinator retracts
    it after ``owner_transition_complete``; until that reaches a box -- or under an
    older coordinator that never writes one -- the parse would refuse it as
    ``intent_holder_mismatch`` at every poll: owner-full soak 2026-09-12)."""
    if active is None or not isinstance(intent, Mapping):
        return False
    try:
        slot = int(intent["checkpoint_slot"])
        adopter = int(intent["adopter_node"])
        term = int(intent["writer_term"])
    except (KeyError, TypeError, ValueError):
        return False
    if adopter < 0 or not 0 <= slot < int(active.owner_node_count()) or slot in active.retired_slot_set:
        return False
    if int(active.node_of(slot)) != adopter:
        return False
    if max(int(active.term_of(s)) for s in active.block_slots(slot)) >= term:
        return True
    # The ACTIVE record already maps the (un-retired) block to the intent's adopter but at
    # a LOWER term than the head: the coordinator reselected (term_floor bumps) while an
    # earlier attempt of this same adopter won its CAS at its older term, and the head was
    # rebound to the winner at the reselected term (owner_failover._rebind_to_pending:
    # max(record term, standing intent term)). Nothing is left to do for ANY box -- the
    # adopter already holds the block, the named holder no longer does -- so the head is
    # terminal (2026-09-23 b129 slot 14: every other box refused it as
    # ``intent_holder_mismatch`` at every poll after 14 -> n17). An intent naming its own
    # holder as the adopter is malformed and never terminal here.
    try:
        holder = int(intent.get("holder_node", -1))
    except (TypeError, ValueError):
        return False
    return holder != adopter


def drain_nonce_matches(drained_nonce, intent_nonce) -> bool:
    """A drain answers a request when their nonces agree; an EMPTY nonce on either
    side (an older trainer's drain, a record-path adoption with no intent head, a
    failover-style intent) binds by digest alone (compat)."""
    a, b = str(drained_nonce or ""), str(intent_nonce or "")
    return not a or not b or a == b


def attest_head_prefix(checkpoint_slot: int) -> str:
    return f"adoption_attest:slot={int(checkpoint_slot)}:composer="


def attest_head_key(checkpoint_slot: int, composer_id: int) -> str:
    return attest_head_prefix(checkpoint_slot) + str(int(composer_id))


def warm_state_escrow_key(wire_key: str, digest: str = "") -> str:
    """Escrow key of one warm owner-state artifact. Digest-scoped (the candidate
    digest the drain binds to): escrow rows are write-once per (run, key) at the
    relay, so a re-drain for another candidate of the same handoff never
    collides with -- or releases -- another attempt's rows (Review round 4 #5).
    The adopter fetches the artifacts by cid from the drained head, never by key."""
    return f"warm_owner_state:{wire_key}" + (f":{str(digest)[:16]}" if digest else "")


RETRY_SCHEMA = "promotion_retry:1"


def retry_head_key(checkpoint_slot: int) -> str:
    return f"promotion_retry:slot={int(checkpoint_slot)}"


# ---- parsing the PENDING record ------------------------------------------


@dataclass(frozen=True)
class PendingAdoption:
    """One block adoption this box is asked to act on.

    ``candidate`` is the successor record: the standing PENDING (record
    path) or the deterministic PREVIEW this box rebuilds from the intent
    head (intent-only path, ``from_intent``; ``pending`` is None until the
    adopter's own CAS proposes it). ``pending_digest`` is the candidate's
    digest in both cases — the value every party (holder drain, warm
    state escrow, attestation) binds to."""

    candidate: OwnerAssignment
    prior: OwnerAssignment
    pending_digest: str
    prior_digest: str
    checkpoint_slot: int
    adopter_node: int
    holder_node: int
    mode: str
    activation_step: int
    new_term: int
    intent: dict = field(default_factory=dict)
    drained: dict | None = None
    pending: OwnerAssignment | None = None
    from_intent: bool = False
    # Higher-term retry chained onto a burned PENDING: ``prior`` is that PENDING
    # (its adopter is the machine's dead node), ``chain_base`` the record the
    # burned PENDING itself chained onto (the ACTIVE retirement, or the
    # identity record) -- the original dead holder and the term consumer banks
    # still carry live there.
    chained_retry: bool = False
    chain_base: OwnerAssignment | None = None
    # The standing PENDING was ABANDONED (a retry directive names it, or this
    # box burned it): survivors treat it as gone; it only serves as the chain
    # parent of the higher-term retry.
    burned: bool = False

    @property
    def block_slots(self) -> tuple[int, ...]:
        return self.candidate.block_slots(self.checkpoint_slot)

    @property
    def original_holder(self) -> int:
        """The node that held the block under the chain base (the burned
        adopter's own prior); the holder itself outside a chained retry."""
        if self.chain_base is not None:
            return int(self.chain_base.node_of(self.checkpoint_slot))
        return int(self.holder_node)


def _intent_int(intent: Mapping, name: str) -> int:
    try:
        return int(intent[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise TriggerRefusal("intent_malformed", f"promotion_intent lacks integer {name!r}: {exc}") from None


def candidate_preview(
    prior: OwnerAssignment,
    *,
    checkpoint_slot: int,
    adopter_node: int,
    activation_step: int,
    new_term: int,
    node_layout: Mapping[int, int] | None = None,
) -> OwnerAssignment:
    """The successor record EVERY party of an intent-only promotion agrees
    on: promote_block is pure, so the holder (drain binding), the survivors
    and the adopter (its CAS candidate) compute the same digest from the
    ACTIVE record + the intent's slot / adopter / term / requested step,
    under the fleet's node->composer layout (MESH_OWNER_NODE_COMPOSER_MAP
    fleet-wide; the adopter adds its own base)."""
    from mesh.runtime.active_assignment import node_composer_layout_from_env

    layout = dict(node_composer_layout_from_env() or {})
    if node_layout:
        layout.update({int(n): int(b) for n, b in dict(node_layout).items()})
    return promote_block(
        prior,
        checkpoint_slot=int(checkpoint_slot),
        new_physical_node=int(adopter_node),
        activation_step=int(activation_step),
        term_floor=int(new_term),
        node_layout=layout or None,
    )


def parse_intent_adoption(
    *,
    active: OwnerAssignment | None,
    intent: Mapping,
    identity: OwnerAssignment,
    drained: Mapping | None = None,
    run_id: str = "",
    node_layout: Mapping[int, int] | None = None,
    prior_override: OwnerAssignment | None = None,
    chain: Mapping[str, OwnerAssignment] | None = None,
) -> PendingAdoption:
    """Intent-only path: the coordinator NAMES the adopter through the
    ``promotion_intent:slot=S`` head and never proposes a record (the
    relay demands adoption evidence only the adopter's bank can produce).
    The prior is the ACTIVE record (or the identity record before the
    first promotion); the candidate is the deterministic preview.

    ``prior_override``: the higher-term retry after a burned attempt — the
    failed PENDING still stands at the relay and the retry must chain onto
    it (the store supersedes the parent). The intent may name the failed
    adopter as ``holder_node`` (the machine's dead node for the chained
    candidate) OR the ORIGINAL dead holder (what the coordinator's
    ``_adopt`` writes: ``holder=int(node)`` from the slot's evidence
    receipt) or omit it; ``chain_base`` keeps the original for the proof
    and the observation binding."""
    if str(intent.get("schema", "")) != INTENT_SCHEMA:
        raise TriggerRefusal("intent_schema", f"promotion_intent schema {intent.get('schema')!r}")
    chain_base: OwnerAssignment | None = None
    if prior_override is not None:
        prior = prior_override
        chain_base = chain_base_of(prior, active=active, chain=chain, identity=identity)
        if chain_base is None:
            # a retry chained onto a PENDING whose ancestry this box cannot name: the
            # original holder / the banks' live term are unknown -- refuse, never guess
            raise TriggerRefusal(
                "parent_unknown",
                f"retry over pending {assignment_digest(prior)[:16]} whose ancestry reaches no ACTIVE/identity record this box has seen",
            )
    else:
        prior = active if active is not None else identity
    if run_id and str(prior.run_id) != str(run_id):
        raise TriggerRefusal("run_mismatch", f"prior run {prior.run_id!r} != {run_id!r}")
    slot = _intent_int(intent, "checkpoint_slot")
    adopter = _intent_int(intent, "adopter_node")
    new_term = _intent_int(intent, "writer_term")
    requested = _intent_int(intent, "requested_step")
    if not 0 <= slot < int(prior.owner_node_count()):
        raise TriggerRefusal("intent_slot", f"checkpoint slot {slot} outside the roster")
    holder = int(prior.node_of(slot))
    accepted_holders = {holder}
    if chain_base is not None and 0 <= slot < int(chain_base.owner_node_count()):
        accepted_holders.add(int(chain_base.node_of(slot)))
    if "holder_node" in intent and int(intent["holder_node"]) not in accepted_holders:
        raise TriggerRefusal(
            "intent_holder_mismatch",
            f"intent names holder {intent['holder_node']} for block {slot}, the prior maps it to {holder}"
            + (f" (chained retry: the original holder was {sorted(accepted_holders - {holder})})" if chain_base is not None else ""),
        )
    old_term = max(int(prior.term_of(s)) for s in prior.block_slots(slot))
    if new_term <= old_term:
        raise TriggerRefusal("intent_term", f"intent writer_term {new_term} is not above the block's term {old_term}")
    if requested <= 0:
        # Genesis finality (R1): activation at step 0 is legitimate only when
        # the intent says so explicitly; a missing/other step is malformed.
        finality = intent.get("finality") if isinstance(intent.get("finality"), Mapping) else {}
        if not (requested == 0 and str(finality.get("kind", "")) == "genesis"):
            raise TriggerRefusal("intent_step", f"requested_step {requested} must be > 0 (or 0 under genesis finality)")
    mode = str(intent.get("mode", MODE_FAILOVER) or MODE_FAILOVER).strip().lower()
    if mode not in (MODE_FAILOVER, MODE_HANDOFF):
        raise TriggerRefusal("mode_unknown", f"mode {mode!r} is not failover|handoff")
    if adopter == holder and slot not in prior.retired_slot_set:
        raise TriggerRefusal("no_move", f"intent keeps block {slot} on node {holder}")
    if "adopter_composer_base" in intent:
        # Join-world ownership (D3): an intent naming an admitted JOINER carries the
        # adopter's composer base. It is derived (D1: position == node), never guessed:
        # it must equal adopter * node_span and any sealed layout entry for the adopter,
        # else every party would build a different candidate digest (fail loud here).
        base = _intent_int(intent, "adopter_composer_base")
        from mesh.runtime.active_assignment import node_composer_layout_from_env

        sealed = dict(node_composer_layout_from_env() or {})
        sealed.update({int(n): int(b) for n, b in dict(node_layout or {}).items()})
        if base != adopter * int(prior.node_span) or int(sealed.get(adopter, base)) != base:
            raise TriggerRefusal(
                "adopter_layout",
                f"intent adopter_composer_base {base} for node {adopter} is not node*span="
                f"{adopter * int(prior.node_span)} (sealed layout {sealed.get(adopter)})",
            )
        # the verified base is the layout entry every party builds the candidate with (never
        # the owner_assignment blind node*span fallback, never a cap at the sealed map's size)
        node_layout = dict(node_layout or {})
        node_layout[adopter] = base
    try:
        candidate = candidate_preview(
            prior,
            checkpoint_slot=slot,
            adopter_node=adopter,
            activation_step=requested,
            new_term=new_term,
            node_layout=node_layout,
        )
    except AssignmentError as exc:
        raise TriggerRefusal("candidate_invalid", str(exc)) from None
    digest = assignment_digest(candidate)
    if drained and str(drained.get("digest", "")) != digest:
        drained = None
    if drained and drained.get("abandoned"):
        drained = None
    if drained and drained.get("intent_nonce") and intent.get("nonce") and str(drained.get("intent_nonce")) != str(intent.get("nonce")):
        # a drain for an EARLIER request of the same slot/term/target: never this one's
        drained = None
    return PendingAdoption(
        candidate=candidate,
        prior=prior,
        pending_digest=digest,
        prior_digest=assignment_digest(prior),
        checkpoint_slot=slot,
        adopter_node=adopter,
        holder_node=holder,
        mode=mode,
        activation_step=requested,
        new_term=int(candidate.term_of(slot * int(prior.node_span))),
        intent=dict(intent),
        drained=dict(drained) if drained else None,
        pending=None,
        from_intent=True,
        chained_retry=prior_override is not None,
        chain_base=chain_base,
    )


def chain_base_of(
    prior: OwnerAssignment,
    *,
    active: OwnerAssignment | None,
    chain: Mapping[str, OwnerAssignment] | None,
    identity: OwnerAssignment | None,
) -> OwnerAssignment | None:
    """The ORIGINAL ancestor of a chained retry: walk ``prior``'s ancestry
    through the PENDINGs this box has seen until the ACTIVE record (or the
    identity record) -- the same answer whether the standing record is the
    first burned attempt or the third (``base -> burned A -> burned B ->
    candidate``), so the record path and the intent path agree on the
    original dead holder and on the term consumer banks still carry. None
    when the ancestry leaves the records this box can name."""
    seen: set[str] = set()
    node = prior
    while True:
        parent = str(node.prev_digest)
        if active is not None and assignment_digest(active) == parent:
            return active
        if identity is not None and assignment_digest(identity) == parent:
            return identity
        if parent in seen or not chain or parent not in chain:
            return None
        seen.add(parent)
        node = chain[parent]


def _moved_blocks(parent: OwnerAssignment, child: OwnerAssignment) -> list[int]:
    return [
        block
        for block, _ in child.checkpoint_slot_to_node
        if child.node_of(block) != parent.node_of(block)
        or (block in parent.retired_slot_set and block not in child.retired_slot_set)
    ]


def parse_pending_adoption(
    *,
    active: OwnerAssignment | None,
    pending: OwnerAssignment,
    raw_pending: Mapping | None = None,
    chain: Mapping[str, OwnerAssignment] | None = None,
    intent: Mapping | None = None,
    drained: Mapping | None = None,
    run_id: str = "",
    generation: str = "",
) -> PendingAdoption:
    """Resolve one standing PENDING into the adoption it describes.

    ``chain``: records this box has seen, by digest (a higher-term retry
    chains onto a PENDING the relay no longer serves). ``intent``: the
    parsed ``promotion_intent:slot=N`` head (or None). Refuses (raises
    TriggerRefusal) anything that is not a single-block adoption chained
    onto a record this box can name."""
    from mesh.runtime.owner_assignment import identity_assignment

    if run_id and str(pending.run_id) != str(run_id):
        raise TriggerRefusal("run_mismatch", f"pending run {pending.run_id!r} != {run_id!r}")
    if generation and str(pending.generation) != str(generation):
        raise TriggerRefusal(
            "generation_mismatch", f"pending generation {pending.generation!r} != {generation!r}"
        )
    pending_digest = assignment_digest(pending)
    prior: OwnerAssignment | None = None
    chained_retry = False
    chain_base: OwnerAssignment | None = None
    ident = identity_assignment(
        run_id=str(pending.run_id),
        generation=str(pending.generation),
        owner_modulus=int(pending.owner_modulus),
        node_span=int(pending.node_span),
    )
    if active is not None and assignment_digest(active) == str(pending.prev_digest):
        prior = active
    elif chain and str(pending.prev_digest) in chain:
        # a higher-term retry chained onto a PENDING this box has seen (the
        # burned attempt): the record that PENDING chained onto is the chain
        # base -- the original dead holder and the consumer banks' live term
        prior = chain[str(pending.prev_digest)]
        chained_retry = True
        chain_base = chain_base_of(prior, active=active, chain=chain, identity=ident)
        if chain_base is None:
            raise TriggerRefusal(
                "parent_unknown",
                f"pending {pending_digest[:16]} chains onto pending {str(pending.prev_digest)[:16]} whose "
                "ancestry reaches no ACTIVE/identity record this box has seen",
            )
    else:
        if assignment_digest(ident) == str(pending.prev_digest):
            prior = ident
    if prior is None:
        raise TriggerRefusal(
            "parent_unknown",
            f"pending {pending_digest[:16]} chains onto {str(pending.prev_digest)[:16]} "
            "which is neither the ACTIVE record, the identity record nor a "
            "PENDING this box has seen",
        )
    moved = _moved_blocks(prior, pending)
    if len(moved) != 1:
        raise TriggerRefusal(
            "not_single_block", f"pending moves blocks {moved}; the trigger adopts exactly one"
        )
    slot = int(moved[0])
    adopter = int(pending.node_of(slot))
    holder = int(prior.node_of(slot))
    if adopter == holder and slot not in prior.retired_slot_set:
        raise TriggerRefusal("no_move", f"block {slot} keeps node {holder}")
    mode = ""
    if raw_pending is not None and raw_pending.get("mode"):
        mode = str(raw_pending.get("mode")).strip().lower()
    elif intent and intent.get("mode"):
        mode = str(intent.get("mode")).strip().lower()
    elif drained and str(drained.get("digest", "")) == pending_digest and not drained.get("abandoned"):
        # no mode anywhere (a plain record; the intent head retracted or gone) but a
        # holder_drained certificate binds to THIS candidate: only a handoff has one
        mode = MODE_HANDOFF
    mode = mode or MODE_FAILOVER
    if mode not in (MODE_FAILOVER, MODE_HANDOFF):
        raise TriggerRefusal("mode_unknown", f"mode {mode!r} is not failover|handoff")
    if intent and intent.get("pending_digest") and str(intent["pending_digest"]) != pending_digest:
        # A stale intent head (previous attempt) must not steer this one.
        intent = {}
    if drained and str(drained.get("digest", "")) != pending_digest:
        drained = None
    if drained and drained.get("abandoned"):
        drained = None
    if drained and intent and drained.get("intent_nonce") and intent.get("nonce") and str(drained.get("intent_nonce")) != str(intent.get("nonce")):
        drained = None
    new_term = max(int(pending.term_of(s)) for s in pending.block_slots(slot))
    return PendingAdoption(
        candidate=pending,
        prior=prior,
        pending_digest=pending_digest,
        prior_digest=assignment_digest(prior),
        checkpoint_slot=slot,
        adopter_node=adopter,
        holder_node=holder,
        mode=mode,
        activation_step=int(pending.activation_step),
        new_term=int(new_term),
        intent=dict(intent or {}),
        drained=dict(drained) if drained else None,
        pending=pending,
        from_intent=False,
        chained_retry=chained_retry,
        chain_base=chain_base,
    )


def failure_proof_for(adoption: PendingAdoption) -> FailureProof:
    """The machine's step-1 input. Handoff: the intent itself (planned).
    Failover: the intent's proof, else a retirement-derived proof, else
    REFUSE — mere absence is never death.

    Chained retry (a burned PENDING stands): the machine promotes over the
    burned adopter (``holder_node``), while the coordinator's proof names
    the ORIGINAL dead node (the death that started the transition). The
    proof is normalized onto the chain -- the burned attempt never became
    a writer, so the original death still proves the block has no live
    holder -- and a missing proof derives from the chain base's retirement
    exactly like the unchained path derives from the prior's."""
    slot = adoption.checkpoint_slot
    if adoption.mode == MODE_HANDOFF:
        requested = int(adoption.intent.get("requested_step", adoption.activation_step - 1))
        return FailureProof(
            dead_node=adoption.holder_node,
            kind=PROOF_POSITIVE,
            detail="planned handoff (holder alive and cooperating)",
            observed_step=min(int(requested), int(adoption.activation_step) - 1),
        )
    proof = adoption.intent.get("failure_proof")
    if isinstance(proof, Mapping):
        kind = str(proof.get("kind", ""))
        if kind not in (PROOF_LEASE_EXPIRED, PROOF_POSITIVE):
            raise TriggerRefusal("proof_kind", f"failure proof kind {kind!r}")
        dead = int(proof.get("dead_node", adoption.holder_node))
        detail = str(proof.get("detail", ""))[:200]
        if dead != adoption.holder_node:
            if adoption.chained_retry and dead == adoption.original_holder:
                detail = (
                    f"retry over burned pending {adoption.prior_digest[:16]} (original dead node {dead}): "
                    + detail
                )[:200]
                dead = int(adoption.holder_node)
            else:
                raise TriggerRefusal(
                    "proof_node", f"proof names node {dead}, block {slot} was held by {adoption.holder_node}"
                )
        return FailureProof(
            dead_node=dead,
            kind=kind,
            detail=detail,
            observed_step=int(proof.get("observed_step", -1)),
        )
    if adoption.prior.is_retired(slot):
        return FailureProof(
            dead_node=adoption.holder_node,
            kind=PROOF_POSITIVE,
            detail=f"block {slot} retired at revision {adoption.prior.revision}",
            observed_step=int(adoption.prior.activation_step),
        )
    if adoption.chained_retry and adoption.chain_base is not None and adoption.chain_base.is_retired(slot):
        return FailureProof(
            dead_node=adoption.holder_node,
            kind=PROOF_POSITIVE,
            detail=(
                f"block {slot} retired at revision {adoption.chain_base.revision}; retry over burned "
                f"pending {adoption.prior_digest[:16]} (burned adopter {adoption.holder_node})"
            )[:200],
            observed_step=int(adoption.chain_base.activation_step),
        )
    raise TriggerRefusal(
        "no_failure_proof",
        f"failover of block {slot} carries no failure proof (promotion_intent head) "
        "and the prior record does not retire the block; absence is not death",
    )


def classify_role(adoption: PendingAdoption, *, node_id: int) -> str:
    node = int(node_id)
    if node == adoption.adopter_node:
        return ROLE_ADOPTER
    if node == adoption.holder_node:
        return ROLE_HOLDER
    return ROLE_SURVIVOR


def node_holds(record: OwnerAssignment, node_id: int) -> tuple[int, ...]:
    """Checkpoint slots ``node_id`` holds under ``record`` (retired excluded)."""
    return tuple(
        sorted(
            int(slot)
            for slot, node in record.checkpoint_slot_to_node
            if int(node) == int(node_id) and int(slot) not in record.retired_slot_set
        )
    )


def block_slots_of(record: OwnerAssignment, checkpoint_slot: int) -> tuple[int, ...]:
    return tuple(record.block_slots(int(checkpoint_slot)))


# ---- relay-side syncer home helper ---------------------------------------


def roster_with_assignment(roster: Mapping[int, Any], active: OwnerAssignment, *, learner_weight: float = 0.0):
    """The trunk syncer roster under an ACTIVE owner assignment.

    Owners are exactly the nodes that hold a non-retired checkpoint slot
    (any roster member: a plan learner, a spare id -- I10 holder-following);
    a former owner that no longer holds a block becomes a learner at
    ``learner_weight``; every other non-holder KEEPS its own weight (a plan
    learner's mass is never cleared by an assignment change: a roster with a
    zero-weight spare entry used to drag ``learner_weight`` -- the caller's min
    over non-owners -- down to 0 for every learner). Incarnations and
    throughput are untouched. Returns a NEW dict (Member objects rebuilt with
    the same type) — the caller hands it to TrunkSyncer.update_roster, which
    takes effect for offers admitted after the call (the next window boundary)."""
    holders = {
        int(node)
        for slot, node in active.checkpoint_slot_to_node
        if int(slot) not in active.retired_slot_set
    }
    out = {}
    for node, member in dict(roster).items():
        node = int(node)
        is_owner = node in holders
        if is_owner:
            weight = 1.0
        elif bool(getattr(member, "owner", False)):
            weight = float(learner_weight)
        else:
            weight = float(member.weight)
        out[node] = type(member)(
            incarnation=int(member.incarnation), weight=weight, owner=bool(is_owner)
        )
    return out


def throughput_with_assignment(throughput: Mapping[int, Any], active: OwnerAssignment, *, spares=(),
                               admitted=()) -> dict:
    """I10 companion of ``roster_with_assignment`` for the trunk homes: every HOLDER of a
    live block counts toward mass (``ThroughputClass.active_for_mass=True``) -- a promoted
    spare-id joiner included -- while a SPARE that no longer holds a block keeps mass only
    while it is still an admitted joiner (``admitted``); plan learners' flags are never
    cleared. Returns a NEW dict (dataclasses.replace), untouched entries shared."""
    holders = {int(node) for slot, node in active.checkpoint_slot_to_node if int(slot) not in active.retired_slot_set}
    spares = {int(n) for n in spares}
    admitted = {int(n) for n in admitted}
    out = {}
    for node, klass in dict(throughput).items():
        node = int(node)
        wanted = klass.active_for_mass
        if node in holders:
            wanted = True
        elif node in spares:
            wanted = node in admitted
        out[node] = klass if wanted == klass.active_for_mass else dataclasses.replace(klass, active_for_mass=bool(wanted))
    return out


# ---- zombie refusal ------------------------------------------------------


def refuse_zombie_owner(
    active: OwnerAssignment | None,
    *,
    node_id: int,
    owned_expert_ids: Iterable[int],
    demoted_slots: Iterable[int] = (),
) -> None:
    """Fail CLOSED when this box owns experts of a block the ACTIVE record
    gives to another node (a dead owner returning with its old role), or
    of a block it was demoted from (never re-acquire). Called at boot
    (before the first step) and at every ACTIVE install."""
    if active is None:
        return
    owned = sorted({int(e) for e in owned_expert_ids})
    if not owned:
        return
    modulus = int(active.owner_modulus)
    span = int(active.node_span)
    mine = set(node_holds(active, node_id))
    foreign: dict[int, int] = {}
    for expert_id in owned:
        slot = expert_id % modulus
        block = slot // span
        if block in mine and block not in set(demoted_slots):
            continue
        foreign[block] = int(active.node_of(block))
    if foreign:
        raise ZombieOwnerRefused(
            f"node {int(node_id)} holds owner state for blocks {sorted(foreign)} that the "
            f"ACTIVE assignment (revision {active.revision}) maps to nodes "
            f"{[foreign[b] for b in sorted(foreign)]}; a returning/demoted owner must "
            "not resume owner duties — relaunch as a learner (join path) or wait "
            "for a PENDING that names this node as adopter"
        )


# ---- rank lockstep -------------------------------------------------------

CMD_FREEZE = 1
CMD_STAGE = 2
CMD_INSTALL = 3
CMD_UNFREEZE = 4
CMD_DISCARD = 5
CMD_ACTIVE = 6
CMD_DONE = 7
CMD_DEMOTE = 8
CMD_WARM = 9
CMD_VERIFY_BANK = 10  # post-freeze: every rank's resident (base, scale, checksum, term) per key must equal rank 0's
CMD_ENTER = 11  # leader's entry handshake: every rank votes it is inside the follow loop before any command
CMD_RECONCILE = 12  # post-freeze, pre-verify: every rank converges its resident bank to the relay head per key
CMD_DRAIN = 13  # holder drain: every rank lands/mints/exports the block keys ITS composer owns (rank-split blocks)

# ---- reconcile decision table (pure) ------------------------------------------

RECONCILE_AT = "at"          # resident (base, scale, checksum) == the head's: keep
RECONCILE_BEHIND = "behind"  # resident (base, scale) below the head's: fetch + install the head frame
RECONCILE_AHEAD = "ahead"    # resident (base, scale) or observed term above the head's: torn (nothing to fetch)
RECONCILE_FORKED = "forked"  # same (base, scale), another checksum: torn (a fork at one version)
RECONCILE_TORN = frozenset({RECONCILE_AHEAD, RECONCILE_FORKED})


def reconcile_decision(local, head) -> str:
    """Classify one rank's resident bank tuple against the relay head tuple.
    Both are ``(base, scale, checksum, writer_term)``. Convergence is judged
    on content -- (base, scale) then checksum; the observed writer term only
    matters when the rank saw a term the authority never published (ahead:
    a frame refused or unrecorded at the head store cannot be reconciled by
    fetching), a lower observed term is caught up by the install."""
    lb, ls, lc, lt = int(local[0]), int(local[1]), str(local[2]), int(local[3])
    hb, hs, hc, ht = int(head[0]), int(head[1]), str(head[2]), int(head[3])
    if lt > ht:
        return RECONCILE_AHEAD
    if (lb, ls) < (hb, hs):
        return RECONCILE_BEHIND
    if (lb, ls) > (hb, hs):
        return RECONCILE_AHEAD
    if lc != hc:
        return RECONCILE_FORKED
    return RECONCILE_AT


def head_tuple_of(item) -> tuple[int, int, str, int]:
    """``(base, scale, checksum, writer_term)`` of a relay head item (the
    gRPC KeyframeHeadItem or join_hydration.HeadItem: same field names)."""
    return (
        int(item.base_version),
        int(item.scale_version),
        str(item.state_checksum),
        int(getattr(item, "writer_term", 0)),
    )


class ReconcileError(RuntimeError):
    """The reconcile could not complete on this rank for a RETRYABLE reason
    (relay fetch failed, head moved while fetching, an install already in
    flight for the key, budget exhausted): the attempt aborts
    ``reconcile_error`` and the next poll retries (bounded by the abort
    retry limit)."""


class ReconcilePendingError(ReconcileError):
    """A prepare for an adopted key is still IN FLIGHT on this rank's receiver
    (submitted by a receiver poll, not yet collected by the next one). Its
    result is tombstoned, but a FAILED completion would invalidate whatever
    tail stands at that poll -- including a catch-up copy -- so the attempt
    waits for the next receiver poll instead: abort ``reconcile_pending``,
    never counted toward the abort retry bound."""


class BankTornError(RuntimeError):
    """This rank's resident bank cannot converge to the relay head for some
    key (ahead of the head, or another checksum at the head's version, or
    the receiver refused the head frame): the box is TORN. Abort
    ``bank_torn``; ``keys`` lists the offending keys, ``rows`` the
    per-key (local, head, decision) detail persisted per rank."""

    def __init__(self, detail: str, *, keys=(), rows=()):
        super().__init__(detail)
        self.keys = [str(k) for k in keys]
        self.rows = [dict(r) for r in rows]


class LocalBroadcast:
    """World-size-1 transport: the leader's bytes are returned as-is."""

    def broadcast_bytes(self, data: bytes | None) -> bytes:
        if data is None:
            raise PromotionIntegrityError("follower broadcast with no leader (world size 1)")
        return bytes(data)

    def all_ok(self, ok: bool) -> bool:
        return bool(ok)

    def gather_bytes(self, data: bytes) -> list[bytes]:
        return [bytes(data)]


class TorchBroadcast:
    """torch.distributed broadcast of a byte string from rank 0 over the
    node-local default group (the only torch.distributed world in
    production: eight ranks of one box)."""

    def __init__(self, device, group=None) -> None:
        self.device = device
        self.group = group

    @property
    def collective_timeout_ms(self):
        import torch
        import torch.distributed as dist

        group = self.group if self.group is not None else dist.group.WORLD
        timeout = getattr(getattr(group, "options", None), "_timeout", None)
        # Recent Torch wraps backend options in a generic ProcessGroup.
        # Read the transport's actual backend rather than silently hiding
        # an exposed gloo/NCCL timeout on that wrapper.
        backend_of = getattr(group, "_get_backend", None)
        if timeout is None and backend_of is not None:
            backend = backend_of(torch.device(self.device))
            timeout = getattr(getattr(backend, "options", None), "_timeout", None)
        return None if timeout is None else int(timeout.total_seconds() * 1000)

    def broadcast_bytes(self, data: bytes | None) -> bytes:
        import torch
        import torch.distributed as dist

        header = torch.zeros(1, dtype=torch.int64, device=self.device)
        if data is not None:
            header[0] = len(data)
        dist.broadcast(header, src=0, group=self.group)
        length = int(header.item())
        buf = torch.zeros(max(length, 1), dtype=torch.uint8, device=self.device)
        if data is not None and length:
            buf[:length].copy_(
                torch.frombuffer(bytearray(data), dtype=torch.uint8).to(self.device)
            )
        dist.broadcast(buf, src=0, group=self.group)
        return bytes(buf[:length].cpu().numpy().tobytes()) if length else b""

    def all_ok(self, ok: bool) -> bool:
        """MIN-reduce of one flag over the group: True only when EVERY rank
        succeeded. Every rank must call it at the same lockstep point."""
        import torch
        import torch.distributed as dist

        flag = torch.tensor([1 if ok else 0], dtype=torch.int64, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        return bool(int(flag.item()))

    def gather_bytes(self, data: bytes) -> list[bytes]:
        """Every rank's byte string, in rank order, on every rank (an
        all_gather of the lengths, then of the zero-padded buffers). Every
        rank must call it at the same lockstep point."""
        import torch
        import torch.distributed as dist

        raw = bytes(data)
        world = int(dist.get_world_size(self.group))
        length = torch.tensor([len(raw)], dtype=torch.int64, device=self.device)
        lengths = [torch.zeros(1, dtype=torch.int64, device=self.device) for _ in range(world)]
        dist.all_gather(lengths, length, group=self.group)
        sizes = [int(t.item()) for t in lengths]
        width = max(max(sizes), 1)
        buf = torch.zeros(width, dtype=torch.uint8, device=self.device)
        if raw:
            buf[: len(raw)].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(self.device))
        parts = [torch.zeros(width, dtype=torch.uint8, device=self.device) for _ in range(world)]
        dist.all_gather(parts, buf, group=self.group)
        return [bytes(part[:size].cpu().numpy().tobytes()) if size else b"" for part, size in zip(parts, sizes)]


class RankLockstep:
    """Leader (rank 0) commands, followers execute the same local op.

    Payloads are JSON dicts (small control data). ``lead`` on the leader
    both broadcasts and returns the payload; ``follow`` on a follower
    blocks for the next command. World size 1: pure passthrough."""

    def __init__(self, *, rank: int, world_size: int, transport=None, light_transport=None) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.transport = transport if transport is not None else LocalBroadcast()
        # the per-step urgent-watch decision rides a CPU (gloo) group when one exists: no
        # device tensor, no stream sync on the training thread (TorchBroadcast on the
        # trainer's CUDA device would .item() -> synchronize every step while a block is
        # retired); None = the main transport (tests, world size 1)
        self.light_transport = light_transport

    @property
    def is_leader(self) -> bool:
        return self.rank == 0

    def lead(self, cmd: int, payload: Mapping | None = None) -> dict:
        if not self.is_leader:
            raise PromotionIntegrityError("only rank 0 leads the promotion lockstep")
        body = {"cmd": int(cmd), "payload": dict(payload or {})}
        if self.world_size > 1:
            self.transport.broadcast_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
        return body["payload"]

    def follow(self) -> tuple[int, dict]:
        if self.is_leader:
            raise PromotionIntegrityError("rank 0 never follows")
        raw = self.transport.broadcast_bytes(None)
        body = json.loads(raw.decode("utf-8"))
        return int(body["cmd"]), dict(body.get("payload") or {})

    def light_snapshot(self, data: Mapping | None) -> dict:
        """``snapshot`` over the CPU light transport (the per-step urgent decision)."""
        if self.world_size <= 1 or self.light_transport is None:
            return self.snapshot(data)
        if self.is_leader:
            self.light_transport.broadcast_bytes(json.dumps(dict(data or {}), sort_keys=True).encode("utf-8"))
            return dict(data or {})
        return json.loads(self.light_transport.broadcast_bytes(None).decode("utf-8"))

    def snapshot(self, data: Mapping | None) -> dict:
        """Broadcast the leader's relay snapshot to every rank."""
        if self.world_size <= 1:
            return dict(data or {})
        if self.is_leader:
            raw = json.dumps(dict(data or {}), sort_keys=True).encode("utf-8")
            self.transport.broadcast_bytes(raw)
            return dict(data or {})
        return json.loads(self.transport.broadcast_bytes(None).decode("utf-8"))

    def sync(self, ok: bool) -> bool:
        """Rank agreement after a mutating command: True only when every rank
        of the box applied it. Called by the leader after its own local op
        and by every follower after its handler, at the same point of the
        command sequence, so a follower failure aborts the adoption instead
        of silently splitting the box (2026-09-11 n16: a follower left the
        lockstep on a swallowed handler error and the leader's later abort
        broadcast collided with the trainer's fleet-hold poll -> SIGABRT)."""
        if self.world_size <= 1:
            return bool(ok)
        agree = getattr(self.transport, "all_ok", None)
        if agree is None:
            raise PromotionIntegrityError(
                f"lockstep transport {type(self.transport).__name__} has no all_ok: rank agreement is mandatory"
            )
        return bool(agree(bool(ok)))

    @property
    def can_gather(self) -> bool:
        """Whether the transport carries a per-rank gather (world size 1 always
        can). A transport without one (the terminal filesystem epoch) keeps the
        legacy leader-only paths; every rank sees the same answer because every
        rank of a box runs the same transport class."""
        return self.world_size <= 1 or getattr(self.transport, "gather_bytes", None) is not None

    def gather(self, payload: Mapping | None) -> list[dict]:
        """Every rank's small JSON payload, in rank order, on every rank (the
        per-rank facts a leader-only decision needs: owned keys, escrow cids).
        Called by every rank at the same lockstep point."""
        body = json.dumps(dict(payload or {}), sort_keys=True).encode("utf-8")
        if self.world_size <= 1:
            return [json.loads(body.decode("utf-8"))]
        gather = getattr(self.transport, "gather_bytes", None)
        if gather is None:
            raise PromotionIntegrityError(
                f"lockstep transport {type(self.transport).__name__} has no gather_bytes: per-rank facts cannot be collected"
            )
        return [json.loads(raw.decode("utf-8")) if raw else {} for raw in gather(body)]

    def snapshot_cbor(self, data=None, *, max_bytes):
        """Block-control snapshot, preserving binary CIDs and canonical rows."""
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus

        raw = cbor.encode(data) if self.is_leader else None
        if self.world_size > 1:
            raw = self.transport.broadcast_bytes(raw)
        if raw is None or len(raw) > max_bytes:
            raise DynError(DynStatus.SIZE_LIMIT, "block control snapshot exceeds sealed control limit")
        return cbor.decode(raw)

    def gather_cbor(self, data, *, max_bytes):
        """All N rank facts, positional; failures never become partial READY."""
        from mesh.wire import cbor
        from mesh.wire.status import DynError, DynStatus

        raw = cbor.encode(data)
        if len(raw) > max_bytes:
            raise DynError(DynStatus.SIZE_LIMIT, "rank fact exceeds sealed control limit")
        if self.world_size <= 1:
            return [cbor.decode(raw)]
        gather = getattr(self.transport, "gather_bytes", None)
        if gather is None:
            raise PromotionIntegrityError("all-rank byte gathering is required")
        result = gather(raw)
        if len(result) != self.world_size:
            raise PromotionIntegrityError("rank fact vector is partial")
        if any(len(part) > max_bytes for part in result):
            raise DynError(DynStatus.SIZE_LIMIT, "received rank fact exceeds sealed control limit")
        return [cbor.decode(part) for part in result]


def _vote(lockstep: "RankLockstep", ok: bool) -> tuple[bool, bool]:
    """(every rank ok, no rank ok). Two MIN-votes tell a coordinated failure (all
    ranks failed the same way: the executor's post-commit path handles it) from a
    TORN box (some ranks succeeded): the latter is raised on every rank."""
    all_ok = lockstep.sync(ok)
    none_ok = lockstep.sync(not ok)
    return all_ok, none_ok


class LockstepRankError(RuntimeError):
    """A follower rank failed a mutating lockstep command (pre-CAS): the
    leader aborts the adoption cleanly."""


class _RoleFlipFailure(RuntimeError):
    """The post-CAS role flip failed on some or every rank of the box."""


class _UnresolvedPublication(Exception):
    """The holder_drained put was issued and its outcome is unknown (control flow only)."""


def bank_digest(local, wire_keys) -> str:
    """sha256 of this rank's resident (base, scale, checksum, writer term) per roster
    key: identical on every rank of a consistent box (content, not just versions)."""
    tuples = local.bank_tuples(wire_keys)  # [base, scale, checksum, writer_term]
    raw = json.dumps({str(k): [int(v[0]), int(v[1]), str(v[2]), int(v[3])] for k, v in tuples.items()}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---- persisted trigger state --------------------------------------------


@dataclass
class TriggerState:
    burned_digests: set[str] = field(default_factory=set)
    demoted_slots: set[int] = field(default_factory=set)
    adopted_slots: set[int] = field(default_factory=set)
    restart_watermark: int = 0
    installed_revision: int = -1
    seen_chain: dict[str, dict] = field(default_factory=dict)
    attested_digests: set[str] = field(default_factory=set)
    drained_digest: str = ""
    # the coordinator request (intent nonce) the standing drain answered: a drain is
    # live for (digest, nonce), never for the digest alone -- a retried attempt of the
    # same slot/term/target previews the SAME digest under a new nonce (2026-09-12)
    drained_nonce: str = ""
    # {"digest", "count", "codes"}: consecutive box-local aborts of ONE pending
    # digest (the abort retry bound); empty once an attempt reaches ACTIVE /
    # FAILED_POST_COMMIT, the digest changes, or the digest is abandoned.
    abort_streak: dict = field(default_factory=dict)
    # {against_digest: retry head}: directives not yet ACKNOWLEDGED by the relay
    # (our record standing, or a newer one for the slot); republished every poll.
    retry_directives: dict = field(default_factory=dict)
    # {slot: tombstoned holder_drained head} whose put failed: replayed every poll.
    drain_tombstones: dict = field(default_factory=dict)
    # In-memory mirror of the adopter's ATTEMPT JOURNAL (AttemptJournal, its own
    # fsynced file -- never the advisory state file above; 2026-09-23 review P0): written BEFORE
    # the proposal RPC ("cas_sent") and BEFORE the activation RPC
    # ("activation_sent"), cleared once the outcome is resolved. A journal that
    # survives a crash/relaunch is resolved at the assignment authority before
    # this box starts any other adoption. {"digest", "slot", "revision", "stage",
    # "new_term", "activation_at", "token", "installed", "typed_refusal",
    # "activation_attempts", "since_step"}.
    attempt: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "burned_digests": sorted(self.burned_digests),
            "demoted_slots": sorted(self.demoted_slots),
            "adopted_slots": sorted(self.adopted_slots),
            "restart_watermark": int(self.restart_watermark),
            "installed_revision": int(self.installed_revision),
            "attested_digests": sorted(self.attested_digests),
            "drained_digest": self.drained_digest,
            "drained_nonce": self.drained_nonce,
            "abort_streak": dict(self.abort_streak or {}),
            "retry_directives": {str(k): dict(v) for k, v in (self.retry_directives or {}).items()},
            "drain_tombstones": {str(k): dict(v) for k, v in (self.drain_tombstones or {}).items()},
        }

    @classmethod
    def load(cls, path: Path | None) -> "TriggerState":
        state = cls()
        if path is None or not path.is_file():
            return state
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            return state
        state.burned_digests = {str(d) for d in raw.get("burned_digests", [])}
        state.demoted_slots = {int(s) for s in raw.get("demoted_slots", [])}
        state.adopted_slots = {int(s) for s in raw.get("adopted_slots", [])}
        state.restart_watermark = int(raw.get("restart_watermark", 0))
        state.attested_digests = {str(d) for d in raw.get("attested_digests", [])}
        state.drained_digest = str(raw.get("drained_digest", ""))
        state.drained_nonce = str(raw.get("drained_nonce", "") or "")
        streak = raw.get("abort_streak")
        if isinstance(streak, dict) and streak.get("digest"):
            state.abort_streak = {
                "digest": str(streak.get("digest", "")),
                "count": int(streak.get("count", 0) or 0),
                "codes": [str(c) for c in (streak.get("codes") or [])][-8:],
            }
        directives = raw.get("retry_directives")
        if isinstance(directives, dict):
            state.retry_directives = {str(k): dict(v) for k, v in directives.items() if isinstance(v, dict)}
        tombstones = raw.get("drain_tombstones")
        if isinstance(tombstones, dict):
            state.drain_tombstones = {str(k): dict(v) for k, v in tombstones.items() if isinstance(v, dict)}
        return state

    def save(self, path: Path | None) -> None:
        if path is None:
            return
        try:
            tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(self.to_json(), sort_keys=True, indent=1))
            os.replace(tmp, path)
        except OSError:
            pass  # state is advisory across restarts; the relay is the truth


ATTEMPT_JOURNAL_FILE = "promotion_attempt_journal.json"


class JournalWriteError(RuntimeError):
    """The attempt journal could not be made durable: the RPC it guards must not run."""


class AttemptJournal:
    """The adopter's DURABLE attempt journal (2026-09-23 slot-13 review, round 2 P0).

    Unlike the advisory trigger state, a write here is a PRECONDITION of the RPC it
    guards (the proposal, the activation): it is fsynced (file + directory) and a
    failure raises JournalWriteError, so no RPC runs whose outcome a relaunch could
    not resolve. An existing but unreadable journal is CORRUPT: the site starts no
    adoption until an operator inspects it (``corrupt`` names the error). Leader only;
    ``path`` None (tests without a state dir) keeps it in memory."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.corrupt = ""

    def load(self) -> dict:
        """The raw journal document: the attempt fields (``digest``...) plus the
        durable ``failed_active`` fences and ``obligations`` (retry heads naming an
        ACTIVE digest this box failed after, kept until the relay acknowledges)."""
        if self.path is None or not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            self.corrupt = f"{type(exc).__name__}: {exc}"[:200]
            return {}
        if not isinstance(raw, dict):
            self.corrupt = f"journal is a {type(raw).__name__}, not an object"
            return {}
        return dict(raw)

    def save(self, entry: Mapping) -> None:
        if self.path is None:
            return
        try:
            tmp = self.path.with_name(self.path.name + f".tmp.{os.getpid()}")
            with open(tmp, "w") as handle:
                handle.write(json.dumps(dict(entry or {}), sort_keys=True))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
            dirfd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        except OSError as exc:
            raise JournalWriteError(f"attempt journal {self.path} not durable: {exc}") from exc
        self.corrupt = ""


# ---- relay client (rank 0 control I/O; blob fetch on every rank) ----------


class _ConnShim:
    def __init__(self, stub, run_id: str) -> None:
        self.stub = stub
        self.run_id = str(run_id)


class RelayPromotionClient:
    """Thin relay surface used by the trigger. ``stubs``: {endpoint: stub}
    for the pinned relay set; the first stub answers reads (any relay
    pulls through to the authority; writes forward)."""

    def __init__(self, *, run_id: str, stubs: Mapping[str, Any], timeout_s: float = 15.0) -> None:
        if not stubs:
            raise ValueError("promotion relay client needs >= 1 relay stub")
        self.run_id = str(run_id)
        self.stubs = dict(stubs)
        self.timeout_s = float(timeout_s)
        from mesh.runtime.promotion_relay import PromotionRelaySurface

        self.surface = PromotionRelaySurface(self.run_id, self.stubs)
        self.assignment = RelayAssignmentClient(
            _ConnShim(self.primary, self.run_id), timeout_s=self.timeout_s
        )

    @property
    def primary(self):
        return next(iter(self.stubs.values()))

    def _pb(self):
        from mesh.runtime.backbone import backbone_pb2 as pb

        return pb

    def assignment_state(self) -> tuple[str, str]:
        pb = self._pb()
        state = self.primary.GetAssignment(
            pb.AssignmentQuery(run_id=self.run_id), timeout=self.timeout_s
        )
        return str(state.active_json or ""), str(state.pending_json or "")

    def resolve(self, digest: str, *, burn_if_absent: bool = False, abandon: Mapping | None = None,
                requested_by: str = "") -> dict:
        """The assignment AUTHORITY's digest-specific outcome of ``digest``
        (promotion_relay.resolve_assignment): the first pinned relay that
        answers (every relay forwards to the authority; one that cannot reach
        it answers UNAVAILABLE and the next is tried). Raises ResolveUnavailable
        when none answers -- the caller's attempt stays unresolved."""
        from mesh.runtime.promotion_relay import ResolveUnavailable, resolve_assignment

        errors = []
        for name, stub in self.stubs.items():
            try:
                return resolve_assignment(
                    stub, self.run_id, digest=str(digest), burn_if_absent=bool(burn_if_absent),
                    abandon=dict(abandon) if abandon is not None else None,
                    requested_by=str(requested_by), timeout_s=self.timeout_s,
                )
            except ResolveUnavailable as exc:
                errors.append(f"{name}: {exc}")
                continue
        raise ResolveUnavailable("; ".join(errors)[:400] or "no relay")

    def spread_resolution(self, digest: str, *, requested_by: str = "") -> dict:
        """Replay the (read-only) resolution through EVERY relay after an
        abandonment: a mirror that holds the withdrawn PENDING applies the
        authority's burn to its replica (its monotonic install keeps a newer
        local PENDING otherwise). Best effort, {relay: status | error}."""
        from mesh.runtime.promotion_relay import resolve_assignment

        out = {}
        for name, stub in self.stubs.items():
            try:
                out[name] = str(resolve_assignment(stub, self.run_id, digest=str(digest), requested_by=str(requested_by),
                                                   timeout_s=self.timeout_s).get("status", ""))
            except Exception as exc:  # noqa: BLE001 - replayed by the next resolution
                out[name] = f"error:{type(exc).__name__}"
        return out

    def get_heads(self, keys: list[str] | None = None) -> dict[str, str]:
        return self.surface.get_heads(keys)

    def put_head(self, key: str, record: Mapping) -> bool:
        record_json = json.dumps(dict(record), sort_keys=True)
        standing = self.surface.put_heads({key: record_json})
        return standing.get(key) == record_json

    def list_keyframe_heads(self, wire_keys: list[str]) -> dict[str, Any]:
        pb = self._pb()
        listing = self.primary.ListKeyframeHeads(
            pb.KeyframeHeadQuery(run_id=self.run_id, wire_keys=list(wire_keys)),
            timeout=self.timeout_s,
        )
        heads = {str(item.wire_key): item for item in listing.items}
        # A promotion catalog must not freeze at an owner's last explicit
        # keyframe when the durable patch bank is newer. Use the same bounded
        # materialization RPC as joiners before publishing adoption evidence.
        from concurrent.futures import ThreadPoolExecutor
        from mesh.runtime.join_hydration import GrpcKeyframeHeadSource, verify_keyframe_frame
        source = GrpcKeyframeHeadSource(self.primary, run_id=self.run_id, timeout_s=self.timeout_s)
        pending = []
        for key in wire_keys:
            item = heads.get(key)
            if item is None or not item.cid or (
                int(item.membership_epoch), int(item.writer_term), int(item.base_version)
            ) < (int(item.tail_epoch), int(item.tail_term), int(item.tail_version)):
                pending.append(key)
        def materialize(key):
            found = source.fetch_head(key)
            if found is None:
                return key, None
            head, payload = found
            verify_keyframe_frame(payload, head, run_id=self.run_id)
            return key, None if head.stale else head
        with _mesh_threads.ThreadPoolExecutor(max_workers=2, thread_name_prefix="adoption-heads") as pool:
            for key, head in pool.map(materialize, pending):
                if head is None:
                    heads.pop(key, None)  # catalog coverage refuses; no genesis fallback
                else:
                    heads[key] = head
        return heads

    def fetch_head_frame(self, wire_key: str, *, timeout_s: float | None = None):
        """``(HeadItem, ExpertStateArtifact)`` for the relay's CURRENT head of
        ``wire_key`` -- the join-hydration head source (bounded
        materialization) with the frame verified against the head that named
        it -- or None when the store holds no frame for the key. Every rank
        calls this for its own behind keys during RECONCILE (blob fetch is
        per rank by design: no NCCL of multi-MB payloads). ``timeout_s``: the
        caller's remaining budget (default: the client timeout, at least 60 s)."""
        from mesh.runtime.join_hydration import GrpcKeyframeHeadSource, verify_keyframe_frame

        budget = max(self.timeout_s, 60.0) if timeout_s is None else max(0.001, float(timeout_s))
        source = GrpcKeyframeHeadSource(self.primary, run_id=self.run_id, timeout_s=budget)
        found = source.fetch_head(str(wire_key))
        if found is None:
            return None
        head, payload = found
        artifact = verify_keyframe_frame(payload, head, run_id=self.run_id)
        return head, artifact

    def escrow_blob(self, key: str, payload: bytes, binding: Mapping, *, quorum: int) -> str:
        receipts = self.surface.escrow(key, payload, dict(binding), quorum=quorum)
        return str(receipts[0].cid)

    def fetch_blob(self, cid: str) -> bytes:
        """A blob by cid from ANY pinned relay: escrow pins it at ``quorum``
        relays in the ESCROWING box's stub order, and the fetching box's
        primary may not be among them (the CPU soak's adopter found every
        warm-state blob ``blob_not_found`` on its primary, 2026-09-12). The
        primary is tried first; the last error is raised when none has it."""
        pb = self._pb()
        error: Exception | None = None
        for stub in self.stubs.values():
            chunks = []
            try:
                for chunk in stub.FetchBlob(
                    pb.BlobRequest(run_id=self.run_id, cid=str(cid)), timeout=max(self.timeout_s, 120.0)
                ):
                    chunks.append(bytes(chunk.payload))
            except Exception as exc:  # noqa: BLE001 - try the next relay
                error = exc
                continue
            return b"".join(chunks)
        if error is not None:
            raise error
        raise RuntimeError(f"no relay serves blob {cid}")


# ---- local adoption ops (every rank) -------------------------------------


def _sha256_tensors(tensors: Iterable) -> str:
    hasher = hashlib.sha256()
    for value in tensors:
        hasher.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


class PromotionCheckpointLock:
    """Promotion / checkpoint-cut mutual exclusion on THIS process (every
    rank holds it in lockstep). The trainer's save gate consults ``held``;
    a save due while held is skipped loudly (never a mixed-assignment
    cut).

    OWNED BY ONE ATTEMPT (2026-09-23 slot-13 review P0): ``acquire`` returns
    the attempt TOKEN (``token`` when given -- every rank of a box acquires
    under the leader's token -- else a fresh one) or None when another attempt
    holds it; ``release(token)`` releases only for that token. A failed
    acquire owns nothing, so it can never release (or clean up after) the
    attempt that does."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.held = False
        self.holder = ""
        self.token = ""

    def acquire(self, who: str = "promotion", *, token: str | None = None) -> str | None:
        with self._lock:
            if self.held:
                return None
            self.held = True
            self.holder = str(who)
            self.token = str(token or uuid.uuid4().hex)
            return self.token

    def release(self, token: str | None) -> bool:
        """Release when ``token`` owns the lock; False (and no change) otherwise."""
        with self._lock:
            if not self.held or not token or str(token) != self.token:
                return False
            self.held = False
            self.holder = ""
            self.token = ""
            return True


class LocalAdoptionOps:
    """Per-rank physical operations of one block adoption.

    ``controller``: FederatedReLoRAAsyncController (freeze/reset/publish
    seams); ``coordinator``: FederatedReLoRACoordinator; ``optimizer``:
    FederatedReLoRAAdamW; ``bridge``: FederatedReLoRAAsyncBridge. All
    duck-typed (tests fabricate a tiny bank with the real coordinator /
    runtime / bridge and a fake controller)."""

    def export_exact_slot(self, runtime_index, expert_id):
        """S4 fold-boundary seam; keeps this node's learner work alive."""
        from mesh.runtime.dyn_ownership.state import export_slot
        return export_slot(self.coordinator, runtime_index, expert_id, bridge=self.bridge)

    def install_exact_slice(self, state, slots, *, install_router, read_router):
        from mesh.runtime.dyn_ownership.handoff import install_exact_slice
        return install_exact_slice(self.coordinator, state, slots, bridge=self.bridge,
                                   install_router=install_router, read_router=read_router)

    def __init__(
        self,
        *,
        controller,
        coordinator,
        optimizer,
        bridge,
        checkpoint_lock: PromotionCheckpointLock,
        owner_rewarm_steps: int = 64,
        process_group=None,
        completed_step: Callable[[], int] | None = None,
    ) -> None:
        self.controller = controller
        self.coordinator = coordinator
        self.optimizer = optimizer
        self.bridge = bridge
        self.checkpoint_lock = checkpoint_lock
        self.owner_rewarm_steps = int(owner_rewarm_steps)
        self.process_group = process_group
        self._completed_step = completed_step or (lambda: 0)
        self.installer = AdoptionInstaller(
            coordinator,
            resolve_key=self.resolve_key,
            completed_step=lambda: int(self._completed_step()),
            process_group=process_group,
        )
        self._snapshots: list[dict] = []
        self._frozen_keys: tuple = ()
        # RECONCILE bookkeeping for the running attempt: the head frames this rank
        # installed (catch the receiver up on a pre-CAS abort) and the last
        # catch-up summary (emitted by the site after the attempt).
        self.reconcile_installed: list[tuple[str, Any]] = []
        # CommittedInstallError tolerated by install_head (bank committed, bookkeeping
        # failed): the running count and the recent (monotonic, key, error) rows the
        # expert-sync attestation reports (TrainerPromotionSite.expert_sync_attestation).
        self.reconcile_bookkeeping_errors = 0
        self.recent_bookkeeping_errors: list[tuple[float, str, str]] = []
        self.last_catchup: dict = {}
        # {wire_key: head frame} this rank installed (or fetched for a key whose
        # pending receiver copy of the head was discarded): the catch-up copy for
        # every later pre-CAS abort of the same head, until the block is ACTIVE.
        self.head_frames: dict[str, Any] = {}

    # -- key namespace -----------------------------------------------------
    def resolve_key(self, wire_key: str) -> tuple[int, int]:
        key = self.bridge.key_for_wire(str(wire_key))
        runtime_index, expert_id, _runtime = self.bridge._runtime_for(key)
        return int(runtime_index), int(expert_id)

    def state_key(self, wire_key: str):
        return self.bridge.key_for_wire(str(wire_key))

    def block_roster(self, record: OwnerAssignment, checkpoint_slot: int) -> tuple[tuple[str, ...], tuple[tuple[str, int], ...]]:
        """The COMPLETE key universe of the block on this trainer (every
        runtime x every block expert), with each key's logical slot."""
        modulus = int(record.owner_modulus)
        slots = set(record.block_slots(int(checkpoint_slot)))
        keys: list[str] = []
        key_slots: list[tuple[str, int]] = []
        for runtime_index, runtime in enumerate(self.coordinator.runtimes):
            experts = sorted(
                int(e) for e in runtime.state.lid_of if (int(e) % modulus) in slots
            )
            if not experts:
                raise PromotionIntegrityError(
                    f"runtime {runtime_index} holds no expert of block {checkpoint_slot}"
                )
            for expert_id in experts:
                wire_key = self.bridge.wire_key_for(runtime_index, expert_id)
                keys.append(wire_key)
                key_slots.append((wire_key, expert_id % modulus))
        return tuple(keys), tuple(key_slots)

    # -- step 1: freeze ---------------------------------------------------
    def freeze(self, wire_keys: Iterable[str]) -> None:
        keys = tuple(wire_keys)
        self.controller.freeze_promotion_keys([self.state_key(k) for k in keys])
        self._frozen_keys = keys

    def unfreeze(self, *, catch_up: bool = False) -> int:
        """Lift the promotion freeze (the controller replays its stash through
        ``receive_state``). ``catch_up`` (the pre-CAS abort paths): FIRST catch
        the receiver's bookkeeping up on the head frames the reconcile
        installed and prune the stash of frames those heads supersede -- both
        while intake is still frozen, so nothing older than the installed
        head reaches the receiver behind the catch-up copy (Review round 2
        #2). The ACTIVE path passes False: the promotion keyframe at head + 1
        is what the receiver follows there, and a head-version copy would be
        stranded by the STAGE bump."""
        installed, self.reconcile_installed = self.reconcile_installed, []
        self.last_catchup = {}
        if catch_up:
            # every head this rank holds a frame for: installed this attempt, or a key
            # whose queued receiver copy of the SAME head the reconcile discarded
            # (a previous abort's catch-up, a relay delivery): the receiver's tail was
            # reset to its active row, so the copy must be staged again
            candidates = {k: a for k, a in self.head_frames.items()}
            candidates.update(dict(installed))
            if candidates:
                self.last_catchup = self._catch_up_receiver(sorted(candidates.items()))
        else:
            self.head_frames = {}
        self._frozen_keys = ()
        return int(self.controller.unfreeze_promotion_keys())

    def _catch_up_receiver(self, installed) -> dict:
        summary = {"keys": len(installed), "staged": 0, "refused": 0, "skipped": [], "stash_pruned": 0}
        heads: dict = {}
        for wire_key, artifact in installed:
            manifest = artifact.manifest
            runtime_index, expert_id = self.resolve_key(wire_key)
            # Verification purpose (r37 integration review): this asks whether the
            # BANK is at the installed head, so the checksum is hashed, not cached.
            current = self.bridge.read_authoritative_state(runtime_index=runtime_index, expert_id=expert_id, force_checksum=True)
            if int(current.base_version) != int(manifest.new_version) or str(current.checksum) != str(manifest.new_checksum):
                # the bank is NOT at the installed head (an unresolved CAS keeps the STAGE
                # bump and its fences by contract; or the head moved on): a queued head copy
                # would be stranded -- leave the receiver alone (Review round 2 #1) and forget
                # the frame (it no longer describes this bank)
                summary["skipped"].append(str(wire_key))
                self.head_frames.pop(str(wire_key), None)
                continue
            receiver = getattr(self.controller, "state_receiver", None)
            active = getattr(receiver, "active_versions", None)
            probe = getattr(receiver, "has_pending_state", None)
            key = self.state_key(wire_key)
            heads[key] = int(manifest.new_version)   # the stash is pruned against every verified head (Review round 4 #3)
            if isinstance(active, dict) and int(active.get(key, -1)) >= int(manifest.new_version):
                continue  # the receiver already follows this head
            if probe is not None and probe(key):
                continue  # a copy is already queued (this attempt installed nothing new)
            verdict = self.stage_receiver(artifact)
            if verdict == "staged":
                summary["staged"] += 1
            elif verdict == "rerooted":
                summary["staged"] += 1
                summary["rerooted"] = int(summary.get("rerooted", 0)) + 1
            elif verdict == "refused":
                summary["refused"] += 1
        summary["stash_pruned"] = self._prune_stash(heads)
        return summary

    def _prune_stash(self, heads: Mapping) -> int:
        """Drop stashed inbound frames the installed head supersedes (a keyframe
        at or below it, a patch chained below it): replayed after the catch-up
        they could only be refused -- or, for a legacy patch under a stale base,
        invalidate the catch-up copy and leave repair debt. Frames above the
        head stay (they apply on top)."""
        stash = getattr(self.controller, "_promotion_stash", None)
        if not isinstance(stash, list) or not heads:
            return 0
        kept = []
        dropped = 0
        for artifact in stash:
            manifest = artifact.manifest
            head = heads.get(manifest.key)
            if head is None:
                kept.append(artifact)
            elif manifest.kind == "keyframe" and int(manifest.new_version) > int(head):
                kept.append(artifact)
            elif manifest.kind == "patch" and int(manifest.base_version) >= int(head):
                kept.append(artifact)
            else:
                dropped += 1
        stash[:] = kept
        return dropped

    # -- step 2: local bank -----------------------------------------------
    def bank_states(self, wire_keys: Iterable[str], *, bind: Callable[[int, int], tuple[str, int]]) -> list[BankKeyState]:
        """``bind(slot, observed_term) -> (assignment_digest, writer_term)``
        maps the bank's observed writer term onto the machine's binding
        (see TrainerPromotionSite._bind_observation)."""
        import torch

        receiver = getattr(self.controller, "state_receiver", None)
        repair_required = set(getattr(receiver, "_repair_required", ()) or ())
        out = []
        for wire_key in wire_keys:
            key = self.state_key(wire_key)
            runtime_index, expert_id = self.resolve_key(wire_key)
            current = self.bridge.read_authoritative_state(
                runtime_index=runtime_index, expert_id=expert_id, force_checksum=True
            )
            alphas = current.alphas
            finite = bool(torch.isfinite(alphas).all()) and bool(
                torch.isfinite(current.carry).all()
            )
            positive = bool((alphas > 0).all())
            observed = int(self.controller.bank_writer_term(key))
            digest, term = bind(int(expert_id), observed)
            out.append(
                BankKeyState(
                    key=str(wire_key),
                    base_version=int(current.base_version),
                    scale_version=int(current.scale_version),
                    checksum=str(current.checksum),
                    assignment_digest=digest,
                    writer_term=term,
                    finite=finite,
                    alphas_positive=positive,
                    repair_required=key in repair_required,
                    divergent_tail=False,
                )
            )
        return out

    def bank_tuples(
        self,
        wire_keys: Iterable[str],
        *,
        index: Mapping | None = None,
        checksums: bool = True,
    ) -> dict[str, list]:
        """{wire_key: [base, scale, checksum, observed_term]} — the
        attestation payload a survivor publishes.

        ``checksums=False`` returns `""` in the checksum slot and reads ONLY the
        version counters -- no gather, no hash, no cache. The finality frontier
        (`attestation_record`) publishes base/scale and discards the checksum, and it
        runs across the resident roster every finality cadence on the training thread;
        hashing whole banks for counters it throws away is pure cost (r37 integration
        round 2, P1). Every caller that actually attests CONTENT -- `bank_digest`, the
        warm-bank comparison, the promotion before/after tuples, the published attest
        entries -- keeps the default and gets a checksum hashed from the bank.

        ``index`` (WP8, from ``bank_index()``): resolve every key through one
        wire->(key, runtime, expert) map and take (base, scale, checksum) from
        the runtime's CPU version arrays plus the bridge's checksum cache,
        falling back to ``read_authoritative_state`` on a cache miss. Without
        it (the default) every key costs two linear scans of the bridge's key
        map (``key_for_wire``) and one device gather: 4,096 keys x 4,096-key
        scans = ~10 s on the training thread per poll (P2 rescue, 2026-09-14).
        The values are the ones ``read_authoritative_state`` returns: the
        cache is keyed by (key, base, scale) and content only changes through
        an install that advances both versions.

        A checksum a CONTENT attestation carries is hashed from the bank, never
        served from a seeded cache row: since r37 A5 a cached row can be a seed taken
        from the manifest of the artifact an install wrote, which is not evidence
        about what the bank holds."""
        out = {}
        if index is None:
            for wire_key in wire_keys:
                key = self.state_key(wire_key)
                runtime_index, expert_id = self.resolve_key(wire_key)
                if not checksums:
                    runtime = self.bridge.coordinator.runtimes[int(runtime_index)]
                    out[str(wire_key)] = [
                        int(runtime.base_versions[int(expert_id)]),
                        int(runtime.scale_versions[int(expert_id)]),
                        "",
                        int(self.controller.bank_writer_term(key)),
                    ]
                    continue
                current = self.bridge.read_authoritative_state(
                    runtime_index=runtime_index, expert_id=expert_id, force_checksum=True
                )
                out[str(wire_key)] = [
                    int(current.base_version),
                    int(current.scale_version),
                    str(current.checksum),
                    int(self.controller.bank_writer_term(key)),
                ]
            return out
        keys, versions = index["keys"], index["versions"]
        # r37 A5 (Review round 4, P2): this reads the bridge's version-keyed checksum
        # cache DIRECTLY, so the seed rollback has to be honoured here too -- otherwise
        # an attestation could carry a seeded checksum after the knob went off.
        from mesh.model.federated_relora_async import _retire_seeds_if_rolled_back

        if checksums:
            _retire_seeds_if_rolled_back(self.bridge)
        cache = getattr(self.bridge, "_checksum_cache", None) or {}
        for wire_key in wire_keys:
            key, runtime_index, expert_id = keys[str(wire_key)]
            base_list, scale_list = versions[int(runtime_index)]
            base_version = int(base_list[int(expert_id)])
            scale_version = int(scale_list[int(expert_id)])
            if not checksums:
                # versions only: the index already holds them on the host
                out[str(wire_key)] = [
                    base_version,
                    scale_version,
                    "",
                    int(self.controller.bank_writer_term(key)),
                ]
                continue
            checksum = cache.get((key, base_version, scale_version))
            # r37 integration review: a SEEDED row is a manifest checksum this process
            # has not hashed against the bank at this version. An attestation must not
            # carry one -- fall through to the forced read for those.
            if checksum is not None and (key, base_version, scale_version) in (
                getattr(self.bridge, "_checksum_seeded", None) or ()
            ):
                checksum = None
            if checksum is None:
                current = self.bridge.read_authoritative_state(
                    runtime_index=int(runtime_index), expert_id=int(expert_id),
                    force_checksum=True,
                )
                base_version = int(current.base_version)
                scale_version = int(current.scale_version)
                checksum = str(current.checksum)
            out[str(wire_key)] = [
                base_version,
                scale_version,
                str(checksum),
                int(self.controller.bank_writer_term(key)),
            ]
        return out

    def bank_index(self) -> dict:
        """WP8: one O(N) snapshot for ``bank_tuples(index=...)``: the bridge's
        wire->(key, runtime, expert) map and every runtime's (base, scale)
        version lists (CPU tensors, one ``tolist`` each)."""
        return {
            "keys": self.bridge.wire_index(),
            "versions": [
                (runtime.base_versions.tolist(), runtime.scale_versions.tolist())
                for runtime in self.coordinator.runtimes
            ],
        }

    # -- step 1b: reconcile (per rank) -------------------------------------
    def note_writer_term(self, wire_key: str, term: int) -> bool:
        """Record ``term`` as observed inbound state for the key (what the
        controller's ``receive_state`` does for a delivered frame): the
        reconcile install IS an observation of the head's writer term, so
        VERIFY_BANK's per-key term agrees across ranks afterwards."""
        key = self.state_key(wire_key)
        terms = getattr(self.controller, "_bank_writer_terms", None)
        if terms is None:
            terms = getattr(self.controller, "terms", None)  # test doubles
        if not isinstance(terms, dict):
            return False
        if int(term) > int(terms.get(key, 0)):
            terms[key] = int(term)
            return True
        return False

    def receiver_pending(self, wire_keys: Iterable[str]) -> list[str]:
        """Keys with an install IN FLIGHT on this rank's receiver (a staged
        tail ahead of the active row, a prepare running, or a prepared frame
        waiting for activation). Empty for harness receivers without the
        probe."""
        receiver = getattr(self.controller, "state_receiver", None)
        probe = getattr(receiver, "has_pending_state", None)
        if probe is None:
            return []
        return [str(k) for k in wire_keys if probe(self.state_key(k))]

    def receiver_discard_pending(self, wire_keys: Iterable[str]) -> list[str]:
        """DISCARD pending receiver work for the adopted keys before the
        reconcile (``AsyncExpertStateReceiver.invalidate_pending``: queued /
        prepared / in-flight frames, poison and repair debt for the key). A
        pending frame is either at or below the head the reconcile installs
        (superseded) or above it (the relay re-serves it after the promotion:
        the have-vector stays behind) -- never something the bank needs from
        the receiver. Discarding instead of refusing means a box that cannot
        poll its receiver (a start-line HOLD) still converges (Review round 2
        #3). Raises ReconcileError when the receiver cannot discard."""
        receiver = getattr(self.controller, "state_receiver", None)
        probe = getattr(receiver, "has_pending_state", None)
        if probe is None:
            return []
        invalidate = getattr(receiver, "invalidate_pending", None)
        floors = getattr(receiver, "floors", None)
        active = getattr(receiver, "active_versions", None)
        # Repair debt for an adopted key is stale once the bank converges to the head
        # (the debt came from a prepare the reconcile itself tombstoned, or a stale relay
        # patch); left in place it would fail the machine's bank_repair_required gate at
        # every attempt (Review round 4 #2). The same discard retires it.
        debt = getattr(receiver, "_repair_required", None)
        discarded: list[str] = []
        for wire_key in wire_keys:
            key = self.state_key(wire_key)
            indebted = isinstance(debt, (set, frozenset, dict)) and key in debt
            if not probe(key) and not indebted:
                continue
            if invalidate is None:
                raise ReconcileError(
                    f"{wire_key}: an install for the key is in flight on this rank and the receiver cannot "
                    "discard it; retry at the next poll"
                )
            invalidate(key)
            # Verify through the receiver's public TAIL probe (floors = max(active, tail)):
            # queued and prepared frames are gone when the tail is back at the active row.
            # A prepare still running on the receiver's worker keeps `has_pending_state`
            # true until the next receiver poll pops it, but its result is tombstoned
            # (invalidated identity) and discarded there -- never applied -- so it must
            # not block a box that cannot poll its receiver (Review round 3).
            if floors is not None and isinstance(active, dict) and key in active:
                if int(floors(key)[0]) != int(active[key]):
                    raise ReconcileError(f"{wire_key}: pending receiver work could not be discarded; retry at the next poll")
                if probe(key):
                    # tail clean, still pending: a prepare in flight on the receiver's worker.
                    # Tombstoned, but a FAILED completion invalidates the tail at the poll that
                    # collects it -- the poll that has not happened yet -- so a catch-up copy
                    # staged now could be dropped with repair debt. Wait for that poll (never
                    # counted toward the abort bound; under a HOLD nothing is ever submitted).
                    raise ReconcilePendingError(
                        f"{wire_key}: a prepare for the key is in flight on this rank's receiver; retry after its next poll"
                    )
            elif probe(key):
                raise ReconcileError(f"{wire_key}: pending receiver work could not be discarded; retry at the next poll")
            discarded.append(str(wire_key))
        return discarded

    def install_head(self, wire_key: str, artifact, *, deadline: float) -> dict:
        """Install ONE authority head frame into this rank's resident bank NOW
        (the RECONCILE step, training thread, keys frozen): the same two
        bridge calls the receiver's own activation makes (``prepare_artifact``
        + ``apply_prepared``; precedent: the controller's terminal owner
        flush), then the head's writer term is noted as observed.

        Deliberately NOT through the receiver: a copy queued there would be
        applied at the receiver's next poll -- AFTER the promotion's STAGE has
        bumped the bank to head + 1 -- and ``_assert_commit_fresh`` would then
        raise "stale keyframe at commit" out of the trainer's poll (the
        controller does not guard it). The receiver's bookkeeping catches up
        in ``unfreeze(catch_up=True)`` on a pre-CAS abort and through the
        promotion keyframe at head + 1 on ACTIVE (rank 0 publishes and
        self-stages it; followers self-stage the same keyframe).

        ``deadline``: ONE absolute monotonic deadline for the whole reconcile;
        checked before preparing, after preparing (an expired prepare is
        discarded, never applied) and while waiting for readiness."""
        if self.receiver_pending([wire_key]):
            # defensive: receiver_discard_pending ran for every adopted key first and the
            # keys are frozen; anything still pending here is an in-flight prepare
            raise ReconcilePendingError(
                f"{wire_key}: pending receiver work for the key on this rank; retry after its next poll"
            )
        now = time.monotonic
        if now() >= float(deadline):
            raise ReconcileError(f"{wire_key}: reconcile budget exhausted before preparing the head; not installed")
        prepared = self.bridge.prepare_artifact(artifact)
        if now() >= float(deadline):
            raise ReconcileError(f"{wire_key}: reconcile budget exhausted after preparing the head; not applied")
        while not self.bridge.is_ready(prepared):
            if now() >= float(deadline):
                raise ReconcileError(f"{wire_key}: reconcile budget exhausted waiting for the head install; not applied")
            time.sleep(0.001)
        if now() >= float(deadline):
            # readiness may have arrived after the deadline passed inside the last sleep
            raise ReconcileError(f"{wire_key}: reconcile budget exhausted before applying the head; not applied")
        bookkeeping_error = ""
        try:
            self.bridge.apply_prepared(prepared)
        except CommittedInstallError as exc:
            # The bank COMMITTED the head (the bytes are installed); only the post-commit
            # bookkeeping failed (e.g. a delta ACK against a factor wire reference an
            # orphan-freeze / quarantine / head reset invalidated after encode). Exactly the
            # receiver's rule (async_expert_state.py AsyncExpertStateReceiver.poll: count it,
            # keep the activation): the key IS at the head -- the post-install bank re-read
            # proves it -- so the reconcile counts it and treats it as installed instead of
            # aborting the whole attempt pre-CAS (2026-09-23 slot 14: n18 wasted 124
            # committed installs on reconcile_error). A FATAL error still raises.
            if getattr(exc, "fatal", False):
                raise
            bookkeeping_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self.reconcile_bookkeeping_errors = int(getattr(self, "reconcile_bookkeeping_errors", 0)) + 1
            recent = getattr(self, "recent_bookkeeping_errors", None)
            if recent is None:
                recent = self.recent_bookkeeping_errors = []
            recent.append((time.monotonic(), str(wire_key), bookkeeping_error))
            del recent[:-32]
        manifest = artifact.manifest
        term_noted = self.note_writer_term(wire_key, int(getattr(manifest, "writer_term", 0)))
        self.reconcile_installed.append((str(wire_key), artifact))
        self.head_frames[str(wire_key)] = artifact
        out = {
            "version": int(manifest.new_version),
            "checksum": str(manifest.new_checksum),
            "term": int(getattr(manifest, "writer_term", 0)),
            "term_noted": bool(term_noted),
        }
        if bookkeeping_error:
            out["bookkeeping_error"] = bookkeeping_error
        return out

    def stage_receiver(self, artifact) -> str | None:
        """Stage one frame whose bytes the bank already holds at its version
        into the receiver (the receiver's bookkeeping catch-up: its tail
        advances under its lock at once -- a stale relay consolidation is
        refused without invalidation, the relay's absolute is a known
        identity -- and its next poll re-applies the identical bytes, the
        promotion keyframe's own self-stage path).

        A frame the receiver already KNOWS (a queued copy of the same head the
        reconcile discarded, or a legacy re-delivery) is refused as a
        duplicate by the plain path; the receiver's operator-resync arm
        (``force_reroot``) re-admits exactly a known head through its forced
        path, so the catch-up arms it and stages once more. Returns
        ``"staged"`` | ``"rerooted"`` | ``"refused"``; None when the receiver
        has no ``stage`` (harness). Never raises."""
        receiver = getattr(self.controller, "state_receiver", None)
        stage = getattr(receiver, "stage", None)
        if stage is None:
            return None
        try:
            if bool(stage(artifact)):
                return "staged"
            reroot = getattr(receiver, "force_reroot", None)
            if reroot is None:
                return "refused"
            reroot([artifact.manifest.key])
            return "rerooted" if bool(stage(artifact)) else "refused"
        except Exception:  # noqa: BLE001 - best effort: the relay's next absolute re-roots the receiver
            return "refused"

    # -- steps 4-6: stage --------------------------------------------------
    def stage(self, selections: Iterable[Mapping], *, new_term: int, watermark: int, source_step: int) -> StagingBundle:
        """Local install of the (base, scale) floors + master staging +
        forced head reset for every key. ``selections``: dicts with
        key/checksum/target_base/target_scale (the machine's canonical
        selections, JSON-shaped so followers get the same input)."""
        rows = [dict(sel) for sel in selections]
        keys = [str(r["key"]) for r in rows]
        if not keys:
            raise PromotionIntegrityError("stage received no selections")
        self._snapshots = []
        try:
            for row in rows:
                self._snapshots.append(
                    self.bridge.install_promotion_targets(
                        str(row["key"]),
                        target_base=int(row["target_base"]),
                        target_scale=int(row["target_scale"]),
                    )
                )
            self.installer.prepare(keys)
        except Exception:
            self.discard()
            raise
        digests = self._staged_master_digests(keys)
        cleared = self._head_reset(keys, watermark=watermark)
        masters = tuple(
            MasterStagingEntry(
                key=str(row["key"]),
                source_checksum=str(row["checksum"]),
                master_digest=digests[str(row["key"])],
                carry_preserved=True,
                requantized=False,
            )
            for row in rows
        )
        installs = tuple(
            LocalInstallEntry(
                key=str(row["key"]),
                base_version=int(row["target_base"]),
                scale_version=int(row["target_scale"]),
                checksum=str(row["checksum"]),
                writer_term=int(new_term),
            )
            for row in rows
        )
        rewarm = getattr(self.optimizer, "config", None)
        return StagingBundle(
            masters=masters,
            head_reset=HeadResetReport(
                keys=tuple(keys),
                reset_once=True,
                cleared_domains=frozenset(cleared),
                watermark=int(watermark),
            ),
            cold_optimizer=ColdOptimizerContract(
                moments_zero=True,
                steps_zero=True,
                rewarm_active=self.owner_rewarm_steps > 0 or bool(
                    getattr(rewarm, "rewarm_steps", 0)
                ),
                source="cold",
            ),
            local_install=installs,
            source_step=int(source_step),
            restart_watermark=int(watermark),
        )

    def _staged_master_digests(self, keys: Iterable[str]) -> dict[str, str]:
        out = {}
        for wire_key in keys:
            runtime_index, expert_id = self.resolve_key(wire_key)
            runtime = self.coordinator.runtimes[runtime_index]
            state = runtime.state
            staged = getattr(state, "_adoption_staged", None) or {}
            row = staged.get(state.lid_of[int(expert_id)])
            if not row:
                raise PromotionIntegrityError(
                    f"no staged masters for {wire_key} after prepare"
                )
            names = ["up"] + (["gate"] if "gate" in row else []) + ["down"]
            out[str(wire_key)] = _sha256_tensors(row[name] for name in names)
        return out

    def _head_reset(self, keys: Iterable[str], *, watermark: int) -> frozenset:
        keys = list(keys)
        cleared: set[str] = set()
        state_keys = [self.state_key(k) for k in keys]
        cleared |= set(self.bridge.reset_promotion_key_ledgers(keys))
        cleared |= set(self.controller.reset_promotion_key_state(state_keys, watermark=int(watermark)))
        for wire_key in keys:
            runtime_index, expert_id = self.resolve_key(wire_key)
            self.coordinator.reset_adapter_head_generation(
                runtime_index, expert_id, reason=f"promotion watermark {int(watermark)}"
            )
            pair = (int(runtime_index), int(expert_id))
            self.coordinator.pending_owner_full_targets.pop(pair, None)
            self.coordinator.owner_outer_momentum.pop(pair, None)
            runtime = self.coordinator.runtimes[runtime_index]
            for parameter in getattr(runtime, "parameters", ()):
                grad = getattr(parameter, "grad", None)
                if grad is not None and grad.shape[0] > int(expert_id):
                    grad[int(expert_id)].zero_()
        cleared |= {
            "adapter_factors",
            "adapter_optimizer",
            "wire_references",
            "owner_factor_anchors",
            "pending_full_targets",
            "outer_momentum",
            "gradient_accumulation",
        }
        missing = REQUIRED_RESET_DOMAINS - cleared
        if missing:
            raise PromotionIntegrityError(
                f"head reset could not clear domains {sorted(missing)}"
            )
        return frozenset(cleared)

    # -- step 8: install --------------------------------------------------
    def install(self, wire_keys: Iterable[str], *, completed_step: int) -> ActivationReport:
        keys = tuple(wire_keys)
        self.installer.completed_step = lambda: int(completed_step)
        specs = [_KeySpec(k) for k in keys]
        report = self.installer.install_locally(specs)
        self._snapshots = []
        for wire_key in keys:
            runtime_index, expert_id = self.resolve_key(wire_key)
            self.optimizer.start_owner_rewarm(
                self.coordinator.runtimes[runtime_index], [expert_id], self.owner_rewarm_steps
            )
        return report

    # -- cleanup ----------------------------------------------------------
    def discard(self) -> None:
        try:
            self.installer.abort()
        finally:
            snapshots, self._snapshots = self._snapshots, []
            for snapshot in reversed(snapshots):
                self.bridge.revert_promotion_targets(snapshot)

    # -- warm handoff -------------------------------------------------------
    def export_warm_state(self, wire_key: str) -> bytes:
        import torch

        runtime_index, expert_id = self.resolve_key(wire_key)
        runtime = self.coordinator.runtimes[runtime_index]
        state = runtime.state
        lid = state.lid_of[int(expert_id)]
        masters = {"up": state.masters_up[lid].detach().float().cpu().clone(), "down": state.masters_dn[lid].detach().float().cpu().clone()}
        if getattr(runtime, "has_gate", False):
            masters["gate"] = state.masters_gate[lid].detach().float().cpu().clone()
        rows = self.optimizer.export_owner_rows(runtime, [int(expert_id)])
        payload = {
            "schema": WARM_STATE_SCHEMA,
            "wire_key": str(wire_key),
            "masters": masters,
            "optimizer": rows.get(int(expert_id), {}),
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def apply_warm_state(self, wire_key: str, payload: bytes) -> dict:
        import torch

        data = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        if str(data.get("schema")) != WARM_STATE_SCHEMA or str(data.get("wire_key")) != str(wire_key):
            raise ValueError(f"warm state payload is not {WARM_STATE_SCHEMA} for {wire_key}")
        runtime_index, expert_id = self.resolve_key(wire_key)
        runtime = self.coordinator.runtimes[runtime_index]
        state = runtime.state
        lid = state.lid_of[int(expert_id)]
        masters = data.get("masters") or {}
        banks = {"up": state.masters_up, "down": state.masters_dn}
        if getattr(runtime, "has_gate", False):
            banks["gate"] = state.masters_gate
        with torch.no_grad():
            for name, bank in banks.items():
                value = masters.get(name)
                if value is None:
                    raise ValueError(f"warm state for {wire_key} lacks master {name}")
                target = bank[lid]
                if tuple(value.shape) != tuple(target.shape):
                    raise ValueError(
                        f"warm master {name} shape {tuple(value.shape)} != {tuple(target.shape)}"
                    )
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"warm master {name} for {wire_key} is not finite")
                target.copy_(value.to(target.device, target.dtype))
            anchors = getattr(self.coordinator, "owner_master_anchors", None)
            pair = (int(runtime_index), int(expert_id))
            if anchors is not None and pair in anchors:
                matrices = [state.masters_up[lid]]
                if getattr(runtime, "has_gate", False):
                    matrices.append(state.masters_gate[lid])
                matrices.append(state.masters_dn[lid])
                anchor_device = anchors[pair][0].device
                anchors[pair] = tuple(m.detach().float().to(anchor_device).clone() for m in matrices)
        optimizer_rows = data.get("optimizer") or {}
        installed = 0
        if optimizer_rows:
            installed = self.optimizer.import_owner_rows(runtime, {int(expert_id): optimizer_rows})
            self.optimizer.owner_rewarm.pop((id(runtime), int(expert_id)), None)
        return {"masters": len(banks), "optimizer_rows": int(installed)}

    # -- demotion -----------------------------------------------------------
    def demote(self, wire_keys: Iterable[str]) -> dict:
        keys = tuple(wire_keys)
        pairs = [self.resolve_key(k) for k in keys]
        demoted = self.coordinator.demote_owner_block(pairs)
        purged = int(self.controller.purge_evidence_for_keys([self.state_key(k) for k in keys]))
        for runtime_index, expert_id in pairs:
            self.optimizer.owner_rewarm.pop((id(self.coordinator.runtimes[runtime_index]), int(expert_id)), None)
        return {"runtimes": len(demoted), "experts": sum(len(v) for v in demoted.values()), "evidence_purged": purged}


class _KeySpec:
    __slots__ = ("key",)

    def __init__(self, key: str) -> None:
        self.key = str(key)


# ---- the trainer site ----------------------------------------------------


@dataclass
class RoleFlipHooks:
    """Trainer-supplied levers the role flip pulls (all optional)."""

    set_trunk_owner: Callable[[bool], None] | None = None
    set_connection_weight: Callable[[float], None] | None = None
    csrda_role_flip: Callable[[str], None] | None = None
    fleet_checkpoint_factory: Callable[[int, OwnerAssignment], Any] | None = None
    release_fleet_checkpoint: Callable[[], None] | None = None
    # {fragment_id: installed publication version} for the finality attestation.
    trunk_versions: Callable[[], Mapping[int, int]] | None = None


class _PollFuture:
    """Result slot of one poll-worker job (WP8)."""

    __slots__ = ("_event", "_value", "_error")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._value = None
        self._error: BaseException | None = None

    def done(self) -> bool:
        return self._event.is_set()

    def result(self, timeout: float | None = None):
        if not self._event.wait(timeout):
            raise TimeoutError("promotion poll worker did not finish in time")
        if self._error is not None:
            raise self._error
        return self._value


class _PollWorker:
    """One daemon thread running the leader's relay RPCs off the training
    thread (WP8, MESH_PROMOTION_TRIGGER_ASYNC=1): FIFO, so an attestation put
    submitted after a snapshot prefetch never overtakes it. No CUDA, no
    collective ever runs here -- gRPC stubs only."""

    def __init__(self, name: str) -> None:
        import queue as _queue

        self._queue: "_queue.Queue" = _queue.Queue()
        self._thread = _mesh_threads.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable, *args) -> _PollFuture:
        fut = _PollFuture()
        self._queue.put((fn, args, fut))
        return fut

    def _run(self) -> None:
        while True:
            fn, args, fut = self._queue.get()
            try:
                fut._value = fn(*args)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the training thread by result()
                fut._error = exc
            finally:
                fut._event.set()


class TrainerPromotionSite:
    """The trainer-side facade the step loop / owner hold services."""

    @classmethod
    def for_block_mode(cls, lockstep, *, local=None):
        """Construct the dynamic facade without invoking J's legacy mounts."""
        site = object.__new__(cls)
        site.lockstep, site.local = lockstep, local
        return site

    def prepare_handoff_ready(self, **kwargs):
        from mesh.runtime.dyn_ownership.handoff import prepare_handoff_ready
        return prepare_handoff_ready(self.lockstep, **kwargs)

    def gather_donor_cut(self, coordinator, **kwargs):
        from mesh.runtime.dyn_ownership.handoff import gather_donor_cut
        return gather_donor_cut(self.lockstep, coordinator, **kwargs)

    def remap_owner_blocks(self, coordinator, **kwargs):
        from mesh.runtime.dyn_ownership.remap import remap_owner_blocks
        return remap_owner_blocks(self.lockstep, coordinator, **kwargs)

    def prepare_failover_ready(self, *, load_attempt, prepare_state, install_slice, target_pubkey, run_object, signing_seed=None):
        """S3 model-safe-boundary API; returns Signed<ready>, never activates.

        load_attempt reads A's committed attempt on rank 0. prepare_state
        reconstructs verified committed bytes or loads the eligible manifest;
        install_slice stages/binds this rank's tensor state under the caller's
        owner-lane fence. Any failure after install_slice starts requires node
        abort; the old process must not resume training after a torn install.
        """
        from mesh.runtime.promotion_adoption import prepare_failover_ready

        return prepare_failover_ready(
            self.lockstep, load_attempt=load_attempt, prepare_state=prepare_state,
            install_slice=install_slice, target_pubkey=target_pubkey, run_object=run_object, signing_seed=signing_seed)

    def __init__(
        self,
        *,
        config: TriggerConfig,
        controller,
        local: LocalAdoptionOps,
        relay: RelayPromotionClient | None,
        lockstep: RankLockstep,
        node_id: int,
        node_count: int,
        composer_base: int,
        node_span: int,
        run_id: str,
        generation: str,
        role_hooks: RoleFlipHooks | None = None,
        state_path: Path | None = None,
        directive_path: Path | None = None,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        node_layout: Mapping[int, int] | None = None,
    ) -> None:
        self.config = config
        self.controller = controller
        self.local = local
        self.relay = relay
        self.lockstep = lockstep
        self.node_id = int(node_id)
        self.node_count = int(node_count)
        self.composer_base = int(composer_base)
        self.node_span = int(node_span)
        self.run_id = str(run_id)
        self.generation = str(generation)
        self.hooks = role_hooks or RoleFlipHooks()
        self.state_path = state_path
        self.directive_path = directive_path
        self.state = TriggerState.load(state_path)
        self.journal = AttemptJournal(state_path.with_name(ATTEMPT_JOURNAL_FILE) if state_path is not None else None)
        raw_journal = self.journal.load() if self.lockstep_is_leader_hint(lockstep) else {}
        self.state.attempt = {k: v for k, v in raw_journal.items() if k not in ("failed_active", "obligations")} \
            if raw_journal.get("digest") else {}
        # ACTIVE digests this box failed after (never installed/acknowledged as owner
        # here) and the retry heads that tell the coordinator so, both DURABLE in the
        # journal until the relay acknowledged the head (round 3 P0-2 / P1-5)
        _failed = raw_journal.get("failed_active") or {}
        # {ACTIVE digest: checkpoint slot} this box failed after
        self.failed_active: dict = (
            {str(d): int(v) for d, v in _failed.items()} if isinstance(_failed, Mapping) else {str(d): -1 for d in _failed}
        )
        # the durable fence restores the never-reacquire rule even when the advisory
        # state (demoted_slots) was lost (round 4 P0)
        self.state.demoted_slots.update(int(v) for v in self.failed_active.values() if int(v) >= 0)
        self.obligations: dict = {str(k): dict(v) for k, v in dict(raw_journal.get("obligations") or {}).items()
                                  if isinstance(v, Mapping)}
        for digest, head in self.obligations.items():
            self.state.retry_directives.setdefault(digest, dict(head))
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.node_layout = dict(node_layout or {})
        # D3 layout rule (2026-09-23): this box's registered composer base must be the
        # one every other party derives for it -- the sealed MESH_OWNER_NODE_COMPOSER_MAP
        # entry, or node*span for a node the map does not name (a fresh joiner identity,
        # join_node D1: position == node). A divergence would make this box's candidate
        # digests differ from every survivor's and the relay's: the box never adopts
        # (refused at preflight, attested adopter-ineligible) and says so loudly; the
        # sealed entry keeps winning for everything else (the historical setdefault).
        self.adoption_layout_error = ""
        sealed_base = self.node_layout.get(self.node_id)
        derived = int(sealed_base) if sealed_base is not None else self.node_id * self.node_span
        if self.node_span > 0 and derived != self.composer_base:
            self.adoption_layout_error = (
                f"node {self.node_id}: composer base {self.composer_base} != "
                + (f"sealed layout {int(sealed_base)}" if sealed_base is not None else f"node*span={derived}")
                + " -- this box can never adopt a block")
        self.node_layout.setdefault(self.node_id, self.composer_base)
        self._identity: OwnerAssignment | None = None
        self.holder_role: bool | None = None
        self.checkpoint_lock = local.checkpoint_lock
        self._checkpoint_coordinator = None
        self._checkpoint_coordinator_dirty = False
        self._chain: dict[str, OwnerAssignment] = {}
        self._active: OwnerAssignment | None = None
        self._last_hold_poll = float("-inf")
        self._holder_frozen_keys: tuple[str, ...] = ()
        self._holder_frozen_digest = ""
        self._last_wait_reason = ""
        self.last_result: PromotionResult | None = None
        self.last_retry: HigherTermRetry | None = None
        self.events: list[dict] = []
        self._last_attest_step = -1
        self._pending_fenced_blocks: tuple[int, ...] = ()
        # RECONCILE: the relay heads the ranks converged to in the running
        # attempt (reused as the machine's catalog), the streak verdict the
        # leader carries in DONE, and the block a standing PENDING moves (an
        # adopter for ANOTHER block waits instead of staging every poll).
        self._reconcile_heads: dict | None = None
        self._streak_verdict_pending: dict | None = None
        self._standing_pending_slot: int | None = None
        self._withdrawn_slots: set = set()
        self._drained_heads_by_slot: dict = {}
        # WP8 async poll: the worker running the leader's relay reads and the
        # attestation put, the snapshot prefetched for the next poll step
        # (target step, future) and the training-thread timers of the last
        # poll (ms; `step_timers()` rides the MESH_STEP_TIMERS row).
        self._poll_worker: _PollWorker | None = None
        self._prefetched: tuple[int, _PollFuture] | None = None
        self.poll_timers: dict[str, float] = {}
        self._attest_put_worker_ms: float | None = None
        # The RETAINED adoption attempt on every rank (2026-09-23 slot-13 review
        # P0): an attempt whose outcome is not resolved (proposal outcome unknown,
        # activation outcome unknown, or a post-commit failure whose resources
        # are held until the map moves past it / the authority burns it). Holds
        # the attempt token (lock ownership), its keys and the PendingAdoption;
        # resolved at the authority before this box starts anything else.
        self._attempt: dict | None = None
        # the token of the attempt currently running on this rank (leader and
        # followers alike): every lock release of the attempt is scoped to it
        self._attempt_token: str = ""
        self._holder_lock_token: str | None = None
        self._attempt_keys: tuple = ()
        self._done_retain: dict | None = None
        self._done_burn = False
        # F2 urgent poll (2026-09-23 slot 14): while a block is retired/fenced awaiting an
        # adopter (or an intent names this box) the trigger checks the intent heads EVERY
        # step -- a cached read on the poll worker, one small lockstep broadcast -- and runs
        # the full poll as soon as an intent naming it appears or changes; otherwise the
        # 24-step cadence (~190 s at 8 s/step) blew the coordinator's 120 s budget.
        # ``_urgent`` is derived from the broadcast snapshot on EVERY rank (symmetric).
        self._urgent = False
        self._watch_slots: tuple[int, ...] = ()
        self._seen_intents: dict[int, str] = {}
        self._light_future: _PollFuture | None = None
        self._retry_wakes: dict[str, int] = {}
        self._retry_armed = ""
        self._contention_parents: dict[int, tuple[str, int]] = {}
        self._stale_intent_alarms: set[tuple[int, int]] = set()
        self._awaiting_published: dict[int, str] = {}
        # expert-sync attestation (F1): refreshed on the training thread, read by the
        # presence heartbeat thread through register_presence_extra (a plain dict swap)
        self._step_clock: tuple[float, int] | None = None
        self._step_s: float | None = None
        self._last_reconcile_ok_step: int | None = None
        self._receiver_error_samples: list[tuple[float, float]] = []
        self._behind_future: tuple[int, tuple, _PollFuture] | None = None
        self._keys_behind: dict[str, int] = {}
        self.sync_sources: dict[str, Callable[[], Any]] = {}
        # I8: the run's checkpoint directory (the saver's; set by build_trainer_promotion_site)
        self.checkpoint_dir: Path | None = None
        self._capacity: dict = {}
        self._expert_sync: dict = {}
        self._register_expert_sync_extra()

    @staticmethod
    def lockstep_is_leader_hint(lockstep) -> bool:
        return bool(getattr(lockstep, "is_leader", True))

    def _persist_journal(self, *, strict: bool) -> None:
        """Leader: write the in-memory journal mirror durably. ``strict``: a failure
        raises JournalWriteError (the guarded RPC must not run); otherwise it is
        logged and the next resolution rewrites it (resolution is idempotent)."""
        if not self.lockstep.is_leader:
            return
        document = dict(self.state.attempt or {})
        if getattr(self, "failed_active", None):
            document["failed_active"] = {str(d): int(v) for d, v in sorted(self.failed_active.items())}
        if getattr(self, "obligations", None):
            document["obligations"] = {k: dict(v) for k, v in self.obligations.items()}
        try:
            self.journal.save(document)
        except JournalWriteError as exc:
            self._emit("promotion_journal_ERROR", error=str(exc)[:240], strict=bool(strict))
            if strict:
                raise

    # -- logging -----------------------------------------------------------
    def _emit_abort_residue(self) -> None:
        """Rollback coverage is partial by design of the seams: version metadata,
        lineage and staged masters are restored on a pre-CAS abort; the forced head
        reset of the frozen keys is NOT undone: adapter heads were re-seeded and
        their unmerged evidence discarded (which is not a completed fold). Reported
        from every rank whose stage ran, so it is never silent."""
        reset = getattr(self, "_last_head_reset", None)
        if reset is None:
            return
        self._last_head_reset = None
        self._emit(
            "promotion_abort_residue",
            keys=len(getattr(reset, "keys", ()) or ()),
            unreverted_domains=sorted(getattr(reset, "cleared_domains", ()) or ()),
            note="adapter heads re-seeded and unmerged evidence discarded for the frozen keys; not restored",
            every_rank=True,
        )

    def _record_rank_error(self, token: str, exc: BaseException, **fields) -> None:
        """A rank-side failure: emitted from THIS rank (stdout + stderr) and appended
        durably to ``<state dir>/promotion_errors_rank<r>.jsonl`` with the traceback."""
        import traceback

        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        row = {"node": self.node_id, "rank": self.lockstep.rank, "error": repr(exc)[:300], **fields}
        # The printed row carries the traceback tail too: repr(exc) alone hid the
        # file:line of the adopter's STAGE IndexError (GPU drill D, 2026-09-12)
        self._emit(token, **{k: v for k, v in row.items() if k not in ("node", "rank")}, traceback=tb[-1500:])
        try:
            if self.state_path is not None:
                path = Path(self.state_path).parent / f"promotion_errors_rank{self.lockstep.rank}.jsonl"
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**row, "token": token, "at": time.time(), "traceback": tb}, sort_keys=True) + "\n")
        except Exception:  # noqa: BLE001 - durability is best effort
            pass

    def _emit(self, token: str, every_rank: bool = False, **fields) -> None:
        row = {"node": self.node_id, "rank": self.lockstep.rank, **fields}
        self.events.append({"token": token, **row})
        # rank 0 owns the log; ERROR tokens and every_rank rows (abort residue) are printed
        # from EVERY rank (stdout and stderr, the latter is what torchrun forwards for
        # non-zero ranks) and appended durably per rank, so a follower-side fact is never
        # invisible again (2026-09-11 n16)
        if self.lockstep.rank == 0 or every_rank or token.endswith("_ERROR"):
            try:
                line = f"{token}=" + json.dumps(row, sort_keys=True, default=str)
                self.log(line)
                if self.lockstep.rank != 0:
                    import sys

                    print(f"[rank{self.lockstep.rank}] {line}", file=sys.stderr, flush=True)
                    if every_rank:
                        self._durable_rank_row({**row, "token": token})
            except Exception:  # noqa: BLE001 - logging must never break the trigger
                pass

    def _durable_rank_row(self, row: Mapping) -> None:
        try:
            if self.state_path is not None:
                path = Path(self.state_path).parent / f"promotion_errors_rank{self.lockstep.rank}.jsonl"
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**dict(row), "at": time.time()}, sort_keys=True, default=str) + "\n")
        except Exception:  # noqa: BLE001 - durability is best effort
            pass

    def _refuse_intent_once(self, slot: int, intent: Mapping, exc: "TriggerRefusal", completed_step: int) -> None:
        """An intent refusal is logged ONCE per (slot, code, head identity): the same
        standing head is re-parsed at every poll and a refusal is a property of the head,
        not of the poll (b129: ``intent_holder_mismatch`` for a completed transition's
        head on every box, every poll). A changed head logs again."""
        if self.lockstep.is_leader and isinstance(intent, Mapping):
            try:
                token = (int(slot), _intent_int(intent, "writer_term"), _intent_int(intent, "adopter_node"))
            except TriggerRefusal:
                token = None
            published = getattr(self, "_intent_refusal_progress", set())
            if token is not None and token[2] == int(self.node_id) and token not in published:
                self._publish_progress({**intent, "checkpoint_slot": slot}, "aborted", completed_step,
                                       abort_code=f"refused:{exc.code}", retryable=False)
                published.add(token)
                self._intent_refusal_progress = published
        seen = getattr(self, "_intent_refusals_seen", None)
        if seen is None:
            seen = self._intent_refusals_seen = {}
        identity = (str(exc.code), json.dumps(dict(intent), sort_keys=True, default=str)
                    if isinstance(intent, Mapping) else repr(intent))
        if seen.get(int(slot)) == identity:
            return
        seen[int(slot)] = identity
        self._emit("promotion_trigger_refused", code=exc.code, detail=exc.detail[:240], slot=slot)

    def _wait(self, reason: str, **fields) -> None:
        if reason != self._last_wait_reason:
            self._last_wait_reason = reason
            self._emit("promotion_trigger_wait", reason=reason, **fields)

    # -- cadence -----------------------------------------------------------
    def _cadence_due(self, completed_step: int) -> bool:
        return int(completed_step) % int(self.config.poll_steps) == 0

    def due(self, completed_step: int) -> bool:
        """The trainer calls this at EVERY step (training thread, every rank): the
        cadence poll, or -- in urgent mode (``_urgent``, symmetric on every rank) --
        every step, where ``service`` first runs the cheap light check."""
        self._note_step(int(completed_step))
        return self._cadence_due(completed_step) or bool(self._urgent)

    def _note_step(self, completed_step: int) -> None:
        """Observed seconds per optimizer step (EMA over the due() calls) for the
        expert-sync attestation: the coordinator sizes nothing on it, it is telemetry
        of the pickup latency (poll_steps x step_s)."""
        now = self.clock()
        previous = self._step_clock
        self._step_clock = (now, int(completed_step))
        if previous is None or int(completed_step) <= int(previous[1]):
            return
        per_step = (now - float(previous[0])) / float(int(completed_step) - int(previous[1]))
        if per_step <= 0:
            return
        self._step_s = per_step if self._step_s is None else 0.8 * float(self._step_s) + 0.2 * per_step

    # -- F2: the urgent (per-step) intent watch ------------------------------
    def _watched_slots(self, snap: Mapping) -> tuple[int, ...]:
        """Slots this box watches every step, from the BROADCAST snapshot (identical on
        every rank): blocks retired (ACTIVE) or being retired (a PENDING retirement) while
        this box is not a holder -- a potential adopter -- plus every slot whose standing
        intent names this box and is not completed/withdrawn."""
        slots: set[int] = set()
        try:
            active = OwnerAssignment.from_json_dict(json.loads(snap["active_json"])) if snap.get("active_json") else None
            pending = OwnerAssignment.from_json_dict(json.loads(snap["pending_json"])) if snap.get("pending_json") else None
        except Exception:  # noqa: BLE001 - malformed records: nothing to watch
            return ()
        record = active if active is not None else self.identity_record()
        learner = not node_holds(record, self.node_id)
        if learner:
            slots.update(int(s) for s in record.retired_slot_set)
            if pending is not None:
                slots.update(int(s) for s in set(pending.retired_slot_set) - set(record.retired_slot_set))
        for key, raw in dict(snap.get("heads") or {}).items():
            if not str(key).startswith("promotion_intent:"):
                continue
            try:
                head = json.loads(raw)
                slot = int(str(key).rsplit("=", 1)[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not isinstance(head, Mapping) or str(head.get("mode", "")).strip().lower() == MODE_WITHDRAWN:
                continue
            try:
                named = int(head.get("adopter_node", -1)) == self.node_id
            except (TypeError, ValueError):
                named = False
            if named and not intent_completed_by(active, head):
                slots.add(slot)
        blocks = int(record.owner_node_count())
        return tuple(sorted(s for s in slots if 0 <= s < blocks))

    def _update_watch(self, snap: Mapping) -> None:
        """Every rank, after the broadcast: the watched slots, urgent mode and the
        intents this full poll already processed (the light check wakes on a CHANGE)."""
        watched = self._watched_slots(snap)
        heads = dict(snap.get("heads") or {})
        self._wake_pending = None       # this full poll saw the current state: a pending wake is moot
        self._watch_slots = watched
        self._urgent = bool(watched)
        self._seen_intents = {int(s): str(heads.get(intent_head_key(s)) or "") for s in watched}
        if not watched:
            self._retry_armed = ""

    def _drain_light_future(self) -> None:
        """Never let a light read overlap a full snapshot fetch on the relay surface."""
        future, self._light_future = self._light_future, None
        if future is not None:
            try:
                future.result()
            except Exception:  # noqa: BLE001 - a discarded light read
                pass

    def _light_intents(self, keys: list[str]) -> dict[str, str]:
        return {k: v for k, v in (self.relay.get_heads(keys) or {}).items() if v}

    def _leader_light_check(self, completed_step: int) -> tuple[bool, str]:
        """Leader: (wake, why). Wakes when a retry is armed (a retryable abort of an
        attempt the standing intent still names) or when the cached read of a watched
        slot's intent head shows a head naming this box that the last full poll did not
        see. The read runs on the poll worker; the result is consumed at a later step
        (never a WAN round trip on the training thread)."""
        # A decided wake waits for its FULL snapshot, fetched on the poll worker: the step that
        # runs the full poll then consumes a ready snapshot (never a WAN fetch, never a wait on
        # a queued light read on the training thread)
        pending = self.__dict__.get("_wake_pending")
        if pending is not None:
            why_pending, snapshot = pending
            if not snapshot.done():
                return False, ""
            self._wake_pending = None
            self._prefetched = (int(completed_step), snapshot)
            return True, why_pending
        if self._retry_armed:
            count = self._retry_wakes.get(self._retry_armed, 0)
            if count < RETRY_WAKE_LIMIT:
                self._retry_wakes[self._retry_armed] = count + 1
                return self._arm_wake("retry")
            self._retry_armed = ""
        if self.relay is None or not self._watch_slots:
            return False, ""
        wake, why = False, ""
        future = self._light_future
        if future is not None and future.done():
            self._light_future = None
            try:
                heads = future.result()
            except Exception:  # noqa: BLE001 - a failed light read: the cadence poll still runs
                heads = {}
            for slot in self._watch_slots:
                raw = str(heads.get(intent_head_key(slot)) or "")
                if not raw or raw == self._seen_intents.get(int(slot), ""):
                    continue
                self._seen_intents[int(slot)] = raw
                try:
                    head = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(head, Mapping) and str(head.get("mode", "")).strip().lower() != MODE_WITHDRAWN \
                        and int(head.get("adopter_node", -1)) == self.node_id:
                    wake, why = True, f"intent:{slot}"
        if wake:
            return self._arm_wake(why)
        if self._light_future is None:
            keys = [intent_head_key(s) for s in self._watch_slots]
            self._light_future = self._worker().submit(self._light_intents, keys)
        return wake, why

    def _arm_wake(self, why: str) -> tuple[bool, str]:
        """Queue the woken poll's full snapshot on the poll worker (after any light read in
        flight: one worker, FIFO, fetches never overlap) and wake at the step it is ready.
        Without a relay (tests / world size 1) the wake is immediate."""
        if self.relay is None:
            return True, why
        self._wake_pending = (why, self._worker().submit(self._fetch_snapshot))
        return False, ""

    def _light_wake(self, completed_step: int) -> bool:
        """Every rank (the leader decides, the snapshot broadcast makes it symmetric):
        whether this non-cadence step runs the full poll."""
        decision = None
        if self.lockstep.is_leader:
            try:
                wake, why = self._leader_light_check(int(completed_step))
            except Exception as exc:  # noqa: BLE001 - never kill the trainer from a light check
                self._emit("promotion_trigger_ERROR", phase="light_check", error=repr(exc)[:160])
                wake, why = False, ""
            decision = {"wake": bool(wake), "why": why}
        decision = self.lockstep.light_snapshot(decision)
        if decision.get("wake"):
            self._emit("promotion_trigger_wake", why=str(decision.get("why", "")), step=int(completed_step))
        return bool(decision.get("wake"))

    # -- F1: the expert-sync attestation ------------------------------------
    def _register_expert_sync_extra(self) -> None:
        try:
            import weakref

            from mesh.runtime.start_line import register_presence_extra

            ref = weakref.ref(self)

            def source():
                site = ref()
                return None if site is None else (site._expert_sync or None)

            register_presence_extra("expert_sync", source)
        except Exception:  # noqa: BLE001 - a heartbeat without the attestation ranks last
            pass

    def expert_sync_attestation(self) -> dict:
        return dict(self._expert_sync or {})

    def _quarantined_by_block(self, record: OwnerAssignment) -> tuple[int, dict[str, int], dict[str, list]]:
        """(total, {block: count}, {watched block: sorted "layer:expert" identities}) of this
        rank's quarantined keys. Identities are published for the WATCHED (retired) blocks
        only, so the coordinator can subtract exactly the keys every candidate quarantined
        (a fleet-wide quarantine) -- equal counts are never mistaken for shared keys."""
        floors = getattr(getattr(self.local, "bridge", None), "_quarantine_floors", None)
        if not isinstance(floors, Mapping):
            return 0, {}, {}
        modulus, span = int(record.owner_modulus), max(1, int(record.node_span))
        watched = {str(int(s)) for s in self._watch_slots}
        out: dict[str, int] = {}
        keys: dict[str, list] = {b: [] for b in watched}
        total = 0
        for key in list(floors.keys()):
            expert = getattr(key, "expert_id", None)
            layer = getattr(key, "layer_index", None)
            if expert is None and isinstance(key, tuple) and len(key) == 2:
                layer, expert = key
            if expert is None:
                continue
            total += 1
            block = str((int(expert) % modulus) // span)
            out[block] = out.get(block, 0) + 1
            if block in watched:
                keys[block].append(f"{layer}:{int(expert)}")
        return total, out, {b: sorted(v) for b, v in keys.items()}

    def _recent_bookkeeping_errors(self) -> int:
        now = time.monotonic()
        window = EXPERT_SYNC_ERROR_WINDOW_S
        reconcile = [row for row in list(getattr(self.local, "recent_bookkeeping_errors", ()) or ())
                     if now - float(row[0]) <= window]
        receiver_count = 0.0
        receiver = getattr(self.controller, "state_receiver", None)
        metrics = getattr(receiver, "metrics", None)
        if callable(metrics):
            try:
                value = float(dict(metrics()).get("post_commit_bookkeeping_errors", 0.0))
            except Exception:  # noqa: BLE001 - telemetry only
                value = None
            if value is not None:
                samples = [(t, v) for t, v in self._receiver_error_samples if now - t <= window]
                samples.append((now, value))
                self._receiver_error_samples = samples[-64:]
                receiver_count = max(0.0, value - samples[0][1])
        return int(len(reconcile) + receiver_count)

    def _refresh_capacity_async(self) -> None:
        pending = self.__dict__.get("_capacity_future")
        if pending is not None:
            if not pending.done():
                return
            self._capacity_future = None
            try:
                self._capacity = pending.result()
            except Exception as exc:  # noqa: BLE001 - unknown, never ok
                self._capacity = {"ok": None, "reason": f"capacity_error:{type(exc).__name__}"}
        self._capacity_future = self._worker().submit(self.owner_save_capacity)

    def _block_locations(self, record: OwnerAssignment, slot: int) -> tuple:
        """((wire_key, runtime_index, expert_id), ...) of a watched block, resolved ONCE per
        (assignment revision, slot) through one O(N) wire index -- never the bridge's
        per-key linear ``key_for_wire`` scan on the training thread (2 x K x N string
        compares per step while a block is retired)."""
        cache = self.__dict__.setdefault("_block_location_cache", {})
        token = (int(getattr(record, "revision", 0) or 0), str(getattr(record, "generation", "")), int(slot))
        hit = cache.get(token)
        if hit is None:
            keys, _ = self.local.block_roster(record, int(slot))
            index = self.local.bridge.wire_index()
            hit = tuple((str(k), int(index[str(k)][1]), int(index[str(k)][2])) for k in keys)
            if len(cache) > 64:
                cache.clear()
            cache[token] = hit
        return hit

    def _bank_versions(self, locations) -> dict:
        """{wire_key: (base, scale)} from the runtimes' CPU version tensors (no device read)."""
        runtimes = self.local.coordinator.runtimes
        return {key: (int(runtimes[ri].base_versions[eid]), int(runtimes[ri].scale_versions[eid]))
                for key, ri, eid in locations}

    def _measure_keys_behind(self, record: OwnerAssignment) -> None:
        """Leader, learner, cadence: keys of each WATCHED block below the relay's
        keyframe head (one ListKeyframeHeads on the poll worker, compared with the bank
        at the next refresh on the training thread). EVERY rank measures its own bank (the
        coordinator takes the worst rank: a leader at the head never hides a behind
        follower -- n18 had ranks 2..7 189 keys behind, rank 0 125). Best effort."""
        if self.relay is None or not self._watch_slots:
            self._keys_behind = {}
            return
        pending = self._behind_future
        if pending is not None and pending[2].done():
            self._behind_future = None
            by_slot, _all, future = pending
            try:
                listing = future.result()
                measured = {}
                for slot, keys in by_slot:
                    local = self._bank_versions(self._block_locations(record, int(slot)))
                    behind, complete = 0, True
                    for key in keys:
                        item = listing.get(str(key))
                        if item is None:
                            complete = False   # a key without a listed head: the slot is UNKNOWN
                            break
                        head = head_tuple_of(item)
                        # the DURABLE head: the relay's patch tail may be newer than the last
                        # explicit keyframe (base) -- a bank at the old keyframe is behind
                        target = max(int(head[0]), int(getattr(item, "tail_version", -1) or -1))
                        mine = tuple(local.get(str(key)) or (0, 0))
                        if int(mine[0]) < target or (int(mine[0]) == int(head[0]) == target and int(mine[1]) < int(head[1])):
                            behind += 1
                    if complete:
                        measured[str(slot)] = int(behind)
                self._keys_behind = measured
            except Exception:  # noqa: BLE001 - unknown, never a wrong number
                self._keys_behind = {}
        if self._behind_future is None:
            by_slot = []
            for slot in self._watch_slots:          # EVERY watched block, one listing
                try:
                    keys = tuple(k for k, _ri, _eid in self._block_locations(record, int(slot)))
                except Exception:  # noqa: BLE001
                    continue
                by_slot.append((int(slot), keys))
            stub = getattr(self.relay, "primary", None)
            if stub is None or not by_slot:
                return
            all_keys = tuple(k for _, keys in by_slot for k in keys)

            def listing(keys=all_keys):
                pb = self.relay._pb()
                reply = stub.ListKeyframeHeads(pb.KeyframeHeadQuery(run_id=self.run_id, wire_keys=list(keys)),
                                               timeout=self.relay.timeout_s)
                return {str(item.wire_key): item for item in reply.items}
            self._behind_future = (tuple(by_slot), all_keys, self._worker().submit(listing))

    def _owner_wave_bytes(self) -> int:
        """The SEALED owner wave (MESH_CHECKPOINT_OWNER_WAVE_BYTES) -- never the learner's
        own initial wave (93e9 successor literal < the measured 109.8e9 owner wave): an
        unsealed owner wave means capacity UNKNOWN (ok=None), never a false ``ok``."""
        for name in (ENV_OWNER_WAVE,):
            raw = str(os.environ.get(name, "") or "").strip()
            if raw:
                try:
                    value = int(float(raw))
                except ValueError:
                    continue
                if value > 0:
                    return value
        return 0

    def owner_save_capacity(self) -> dict:
        """I8: can this box hold an OWNER checkpoint wave in the run's checkpoint
        directory? {ok: True|False|None, reason, available_bytes, required_bytes,
        wave_bytes}; ``ok`` is None (unknown: never gated) without a checkpoint
        directory, a fleet-checkpoint factory or a known wave size. Read-only (the
        saver's own capacity_plan; no reclamation)."""
        if self.checkpoint_dir is None or self.hooks.fleet_checkpoint_factory is None:
            return {"ok": None, "reason": "no_checkpoint_dir"}
        wave = self._owner_wave_bytes()
        if wave <= 0:
            return {"ok": None, "reason": "wave_size_unknown"}
        try:
            from mesh.runtime.checkpoint_save_guard import CheckpointCapacitySkip, check_capacity

            plan = check_capacity(
                Path(self.checkpoint_dir), expected_ranks=int(self.lockstep.world_size),
                reference_directory=os.environ.get("MESH_CHECKPOINT_CAPACITY_REFERENCE_DIR") or None,
                initial_wave_bytes=wave,
                reserve_bytes=int(os.environ.get("MESH_CHECKPOINT_RESERVE_BYTES", str(8 << 30))),
                growth_factor=float(os.environ.get("MESH_CHECKPOINT_GROWTH_FACTOR", "1.10")),
            )
        except CheckpointCapacitySkip as exc:
            return {"ok": False, "reason": str(exc)[:120], "wave_bytes": wave}
        except Exception as exc:  # noqa: BLE001 - an unreadable disk is not capacity
            return {"ok": False, "reason": f"capacity_probe_failed:{type(exc).__name__}", "wave_bytes": wave}
        return {"ok": True, "reason": "ready", "wave_bytes": wave,
                "available_bytes": int(plan.get("available_bytes") or 0),
                "required_bytes": int(plan.get("required_bytes") or 0)}

    def _install_owner_save_policy(self) -> None:
        """I8, every rank, at the ACTIVE role flip (before any other lever): the saver
        reads its policy from os.environ at save time, so the OWNER policy is installed
        in-process (SAFE_RECLAIM=1, the owner wave) and the capacity is re-proven; a
        failure raises into the role flip's fatal vote (the box never becomes a holder
        that cannot write its checkpoint)."""
        if (self.checkpoint_dir is None or self.hooks.fleet_checkpoint_factory is None) and not _require_owner_capacity():
            return
        wave = self._owner_wave_bytes()
        os.environ["MESH_CHECKPOINT_SAFE_RECLAIM"] = "1"
        if wave > 0:
            os.environ["MESH_CHECKPOINT_INITIAL_WAVE_BYTES"] = str(wave)
        verdict = self.owner_save_capacity()
        self._capacity = dict(verdict)
        if verdict.get("ok") is False or (_require_owner_capacity() and verdict.get("ok") is not True):
            raise RuntimeError(f"owner checkpoint capacity not proven at activation: {verdict.get('reason')}")
        self._emit("promotion_owner_save_policy", wave_bytes=wave, capacity=verdict.get("reason"), every_rank=True)

    def _refresh_expert_sync(self, completed_step: int, *, measure: bool = False, measure_behind: bool = False) -> None:
        """Training thread (every full poll; EVERY STEP on every rank while a block is
        watched): rebuild the attestation dict the presence heartbeat publishes (a dict
        swap; the heartbeat thread only reads). ``measure_behind``: the per-rank keys-behind
        measurement (one async listing in flight at a time, consumed at a later step);
        ``measure``: that plus the capacity attestation (cadence)."""
        try:
            record = self._active if self._active is not None else self.identity_record()
            total, by_block, identities = self._quarantined_by_block(record)
            if measure or measure_behind:
                self._measure_keys_behind(record)
            if measure and not node_holds(record, self.node_id):
                # the adopter capacity attestation (statvfs + checkpoint-dir scans) runs on the
                # poll worker; the result is consumed at a later refresh (never on the step)
                self._refresh_capacity_async()
            evl_lag = None
            source = self.sync_sources.get("evl_lag_s")
            if source is not None:
                try:
                    value = source()
                    evl_lag = None if value is None else float(value)
                except Exception:  # noqa: BLE001 - unknown lag is reported as unknown
                    evl_lag = None
            try:
                bank = bool(list(self.local.coordinator.runtimes))
            except Exception:  # noqa: BLE001
                bank = False
            eligible = bool(self.relay is not None and self.hooks.fleet_checkpoint_factory is not None and bank
                            and not getattr(self, "adoption_layout_error", ""))
            self._expert_sync = {
                "schema": EXPERT_SYNC_SCHEMA, "node": int(self.node_id), "rank": int(self.lockstep.rank),
                "step": int(completed_step), "quarantined_total": int(total), "quarantined_by_block": by_block,
                "quarantined_keys": identities,
                "keys_behind_head": dict(self._keys_behind), "evl_lag_s": evl_lag,
                "bookkeeping_errors_recent": self._recent_bookkeeping_errors(),
                "last_reconcile_ok_step": self._last_reconcile_ok_step,
                "poll_steps": int(self.config.poll_steps),
                "step_s": None if self._step_s is None else round(float(self._step_s), 3),
                "adopter_eligible": eligible,
                "capacity": dict(self._capacity) if self._capacity else None,
                "awaiting": {str(k): int(v) for k, v in sorted(self._awaiting_terms().items())},
                **({"layout_error": str(self.adoption_layout_error)[:200]} if getattr(self, "adoption_layout_error", "") else {}),
            }
        except Exception as exc:  # noqa: BLE001 - the attestation never kills the trainer
            self._emit("promotion_trigger_ERROR", phase="expert_sync", error=repr(exc)[:160])

    def _awaiting_terms(self) -> dict[int, int]:
        out = {}
        for slot, raw in self._seen_intents.items():
            try:
                head = json.loads(raw) if raw else None
            except ValueError:
                head = None
            if isinstance(head, Mapping) and int(head.get("adopter_node", -1)) == self.node_id:
                out[int(slot)] = int(head.get("writer_term", -1))
        return out

    # -- WP8: the leader's relay reads off the training thread -------------
    def prefetch_due(self, completed_step: int) -> bool:
        """The poll at ``completed_step + 1`` is due and the async poll is on:
        the leader fetches that poll's relay snapshot NOW on the poll worker
        (followers never fetch; they receive the lockstep broadcast)."""
        return (
            bool(self.config.async_poll)
            and self.lockstep.is_leader
            and self.relay is not None
            and self._cadence_due(int(completed_step) + 1)
        )

    def prefetch(self, completed_step: int) -> None:
        target = int(completed_step) + 1
        if self._prefetched is not None and self._prefetched[0] == target:
            return
        pending = self.__dict__.get("_wake_pending")
        if pending is not None:
            # a woken poll's snapshot is already queued (requested at most a few steps ago):
            # the cadence poll consumes THAT one -- never two full relay reads back to back
            self._wake_pending = None
            self._prefetched = (target, pending[1])
            return
        self._prefetched = (target, self._worker().submit(self._fetch_snapshot))

    def _worker(self) -> _PollWorker:
        if self._poll_worker is None:
            self._poll_worker = _PollWorker(name=f"promotion-poll-n{self.node_id}")
        return self._poll_worker

    def _take_snapshot(self, completed_step: int) -> dict:
        """The leader's snapshot for THIS poll: the one prefetched for this
        step when the async poll is on (waits for the worker when still in
        flight), else today's inline fetch. A prefetch made for another step
        (a skipped poll) is dropped, never reused. Errors become the same
        ``{"error": ...}`` verdict the inline path produces."""
        t0 = time.perf_counter()
        self._drain_light_future()
        prefetched = self._prefetched
        self._prefetched = None
        source = 0.0
        try:
            if prefetched is not None and prefetched[0] == int(completed_step):
                source = 1.0
                snap = prefetched[1].result()
            else:
                if prefetched is not None:
                    # A prefetch for another step (a skipped poll): let it
                    # finish before fetching inline -- two fetches must never
                    # overlap on the relay surface (get_heads records its
                    # partial-read errors on the shared surface object).
                    try:
                        prefetched[1].result()
                    except Exception:  # noqa: BLE001 - its verdict is discarded with it
                        pass
                snap = self._fetch_snapshot()
        except Exception as exc:  # noqa: BLE001 - relay hiccup: retry next poll
            snap = {"error": repr(exc)[:200]}
        self.poll_timers["fetch_ms"] = (time.perf_counter() - t0) * 1000.0
        self.poll_timers["fetch_prefetched"] = source
        return snap

    def step_timers(self) -> dict[str, float]:
        """Training-thread ms of the last poll (MESH_STEP_TIMERS rows):
        ``promotion_poll_fetch_ms`` (snapshot wait: the inline RPCs, or the
        wait for the prefetch), ``promotion_poll_fetch_prefetched`` (1 = the
        prefetched snapshot served), ``promotion_poll_attest_ms`` (record
        build, plus the put when synchronous) and, once an async put has
        run, ``promotion_poll_attest_put_worker_ms`` (the worker's put).
        ``poll_timers`` is written by the training thread only; the worker
        reports through its own attribute (no shared dict mutation)."""
        out = {f"promotion_poll_{key}": float(value) for key, value in self.poll_timers.items()}
        put_ms = self._attest_put_worker_ms
        if put_ms is not None:
            out["promotion_poll_attest_put_worker_ms"] = float(put_ms)
        return out

    def while_held(self, completed_step: int | None = None) -> None:
        """Owner-hold service (LaunchGate.wait while_held): rate-limited by
        the leader's clock; EVERY rank must enter at the same hold poll.
        A local timer here would let one rank skip the service collectives."""
        now = self.clock()
        due = self.lockstep.snapshot(
            {"due": now - self._last_hold_poll >= float(self.config.hold_poll_s)}
            if self.lockstep.is_leader else None
        )["due"]
        if not due:
            return
        self._last_hold_poll = now
        self.service(int(completed_step if completed_step is not None else self.local._completed_step()), held=True)

    def checkpoint_locked(self) -> bool:
        return bool(self.checkpoint_lock.held)

    def checkpoint_coordinator(self, current):
        """The fleet-checkpoint coordinator the trainer should use now."""
        if self._checkpoint_coordinator_dirty:
            self._checkpoint_coordinator_dirty = False
            return self._checkpoint_coordinator
        return current

    def owned_expert_ids(self) -> list[int]:
        owned: set[int] = set()
        for runtime in self.local.coordinator.runtimes:
            owned.update(int(e) for e in getattr(runtime, "owner_expert_ids", ()))
        return sorted(owned)

    def boot_fence(self) -> dict:
        """EVERY rank at boot (a lockstep broadcast of the LEADER's durable journal):
        the ACTIVE digests this box failed after and its unresolved post-CAS attempt
        (round 5 P0). Followers hold no journal; they adopt the leader's fences here,
        before any rank resumes owner duties."""
        doc = None
        if self.lockstep.is_leader:
            unresolved = {}
            entry = dict(self.state.attempt or {})
            if entry.get("digest") and str(entry.get("stage", "")) in ("cas_sent", "committed", "activation_sent", "abandoned"):
                unresolved = {"digest": str(entry["digest"]), "slot": int(entry.get("slot", -1)), "stage": str(entry["stage"])}
            doc = {"failed_active": {str(d): int(v) for d, v in self.failed_active.items()}, "unresolved": unresolved,
                   "corrupt": str(self.journal.corrupt or "")}
        doc = self.lockstep.snapshot(doc) if self.lockstep.world_size > 1 else dict(doc or {})
        for d, v in dict(doc.get("failed_active") or {}).items():
            self.failed_active.setdefault(str(d), int(v))
            if int(v) >= 0:
                self.state.demoted_slots.add(int(v))
        return doc

    def refuse_zombie_owner_at_boot(self, active: OwnerAssignment | None) -> None:
        fence = self.boot_fence()
        if fence.get("corrupt"):
            # the leader's attempt journal is unreadable: it may name an attempt that
            # ACTIVATED with a partial role flip. No rank resumes ANY owner work and no
            # map is installed as this box's before an operator inspects it (round 6 P0)
            self._journal_corrupt = str(fence["corrupt"])
            if self.owned_expert_ids():
                raise ZombieOwnerRefused(
                    f"node {self.node_id}: the promotion attempt journal is unreadable ({fence['corrupt']}); "
                    "restored owner rows are refused until it is inspected -- relaunch as a learner"
                )
            self._emit("promotion_boot_journal_corrupt_fenced", error=str(fence["corrupt"])[:200])
            return
        unresolved = dict(fence.get("unresolved") or {})
        fenced_slots = set(self.state.demoted_slots) | {int(v) for v in self.failed_active.values() if int(v) >= 0}
        if unresolved.get("digest") and int(unresolved.get("slot", -1)) >= 0:
            # an attempt whose outcome is not resolved yet (it may have ACTIVATED, the role
            # flip may be partial): no rank resumes owner work for that block before the
            # authority resolved it -- restored owner rows fail closed (relaunch as learner)
            fenced_slots.add(int(unresolved["slot"]))
            self._attempt_fence = {str(unresolved["digest"])}
        refuse_zombie_owner(
            active,
            node_id=self.node_id,
            owned_expert_ids=self.owned_expert_ids(),
            demoted_slots=fenced_slots,
        )
        if active is not None and (assignment_digest(active) in self.failed_active
                                   or assignment_digest(active) == str(unresolved.get("digest", ""))):
            # an ACTIVE this box failed after (durable journal fence): never adopted as
            # this box's map at boot -- no owner role, no routing as its holder (round 4 P0)
            self._emit("promotion_boot_failed_active_fenced", digest=assignment_digest(active)[:16])
            return
        if active is not None:
            self._active = active
            self._chain[assignment_digest(active)] = active
            self.state.installed_revision = int(active.revision)
            self.holder_role = bool(node_holds(active, self.node_id))

    # -- identity / geometry -----------------------------------------------
    def identity_record(self) -> OwnerAssignment:
        """The implicit genesis record of this fleet (prior before the
        first promotion; every party must build it from the same shape)."""
        if self._identity is None:
            from mesh.runtime.owner_modulus import owner_modulus

            self._identity = identity_assignment(
                run_id=self.run_id,
                generation=self.generation,
                owner_modulus=int(owner_modulus(int(self.local.coordinator.world_size))),
                node_span=int(self.node_span),
            )
        return self._identity

    def _block_count(self, active: OwnerAssignment | None) -> int:
        record = active if active is not None else self.identity_record()
        return int(record.owner_node_count())

    # -- the poll ----------------------------------------------------------
    def _fetch_snapshot(self) -> dict:
        active_json, pending_json = self.relay.assignment_state()
        snap: dict = {"active_json": active_json, "pending_json": pending_json, "heads": {}}
        try:
            active = OwnerAssignment.from_json_dict(json.loads(active_json)) if active_json else None
            blocks = range(self._block_count(active))
            # Intent + drained heads for EVERY block: the coordinator names
            # adopters through promotion_intent heads (no PENDING of its own),
            # so the poll must see them without a record standing. Retry heads
            # name the PENDING an adopter abandoned (survivors treat it as gone).
            wanted = (
                [intent_head_key(s) for s in blocks]
                + [drained_head_key(s) for s in blocks]
                + [retry_head_key(s) for s in blocks]
            )
            snap["heads"] = {k: v for k, v in self.relay.get_heads(wanted).items() if v}
            if self._holder_frozen_keys:
                # a frozen holder decides an ABANDONMENT from this snapshot on every rank:
                # the assignment state must be at least as fresh as the heads (a retraction
                # written after the adopter's CAS/activation must never be paired with an
                # older "no PENDING" read -- the drain would be abandoned and its escrow
                # released under a live adoption). One extra read, only while frozen.
                snap["active_json"], snap["pending_json"] = self.relay.assignment_state()
            partial = list(getattr(getattr(self.relay, "surface", None), "last_read_errors", None) or [])
            if partial:
                # some relay failed: the union may hide the authority's heads (not authoritative)
                snap["heads_partial"] = [str(name) for name, _ in partial]
        except Exception as exc:  # noqa: BLE001 - heads are advisory at fetch time
            snap["heads_error"] = repr(exc)[:160]
        return snap

    def service(self, completed_step: int, *, held: bool = False, terminal: bool = False) -> None:
        """One trigger poll on EVERY rank (leader fetches, all decide)."""
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.wire.status import DynError, DynStatus

        if isinstance(active_assignment(), BlockAssignment):
            raise DynError(DynStatus.REFUSED_STATE, "block transitions use prepare_failover_ready and A2 transactions")
        if terminal and (not held or not getattr(self.lockstep.transport, "terminal_stopped", False)):
            raise PromotionIntegrityError("terminal promotion requires a stopped-rank filesystem epoch")
        if not held and not terminal and not self._cadence_due(int(completed_step)):
            # F2 urgent mode (due() said yes off-cadence): the cheap light check decides,
            # identically on every rank, whether this step runs the full poll
            if not self._light_wake(int(completed_step)):
                # F1: a block is retired/watched -- every rank keeps its own keys-behind
                # measurement fresh EVERY step (rank-local, no collective)
                self._refresh_expert_sync(int(completed_step), measure_behind=True)
                return
        snap = None
        if self.lockstep.is_leader:
            if self.relay is None:
                snap = {"error": "relay unavailable"}
            # WP8: the prefetched snapshot when the async poll is on, else
            # the inline fetch (identical error handling either way).
            else:
                try:
                    snap = self._take_snapshot(int(completed_step))
                except Exception as exc:  # reach the snapshot even on empty HTTP bodies
                    snap = {"error": type(exc).__name__}
        if self.lockstep.is_leader and isinstance(snap, dict) and not snap.get("error"):
            # every rank must refuse to install the box's OWN unresolved/failed ACTIVE
            # digest (followers hold no journal): the leader's fence rides the snapshot
            fence = set(self.failed_active)
            retained = (self._attempt or {}).get("digest") or (self.state.attempt or {}).get("digest")
            if retained:
                fence.add(str(retained))
            snap["attempt_fence"] = sorted(fence)
            if self.journal.corrupt:
                snap["journal_corrupt"] = str(self.journal.corrupt)
        snap = self.lockstep.snapshot(snap)
        if snap.get("error"):
            self._emit("promotion_trigger_ERROR", phase="poll", error=snap["error"])
            return
        self._retry_armed = ""
        self._service_step = int(completed_step)
        try:
            self._update_watch(snap)
        except Exception as exc:  # noqa: BLE001 - the watch is an accelerator, never a failure
            # deterministic fallback (the cadence poll): urgent mode must never differ
            # between the ranks of a box (every urgent step is a lockstep collective)
            self._urgent, self._watch_slots, self._seen_intents = False, (), {}
            self._emit("promotion_trigger_ERROR", phase="watch", error=repr(exc)[:160])
        self._terminal_stopped = bool(terminal)
        plan: dict = {"action": "none"}
        fatal: BaseException | None = None
        try:
            try:
                plan = self._dispatch(snap, int(completed_step), held=held) or plan
            except (ZombieOwnerRefused, PromotionIntegrityError) as exc:
                # Fatal on THIS rank: reported through the plan snapshot / the fatal vote below
                # and raised on EVERY rank after them, never before (Review round 1 #6: a rank
                # dying before the next collective leaves its peers in the trainer's collective)
                fatal = exc
                plan = {"action": "fatal", "error": f"{type(exc).__name__}: {str(exc)[:200]}", "rank": int(self.lockstep.rank)}
            except TriggerRefusal as exc:
                self._emit("promotion_trigger_refused", code=exc.code, detail=exc.detail[:240])
                plan = {"action": "none", "refused": exc.code}
            except Exception as exc:  # noqa: BLE001 - never kill the trainer from a poll
                self._record_rank_error("promotion_trigger_ERROR", exc, phase="dispatch")
                plan = {"action": "none", "error": repr(exc)[:120]}
            # Agreed entry (2026-09-11 n16): the LEADER's plan is broadcast to every rank
            # and every rank executes that plan, so rank 0 can never lead a command while a
            # follower decided on its own (rank-local state, a refusal, an exception) to stay
            # out of the follow loop. Followers' own plans are discarded.
            if not isinstance(plan, dict):
                plan = {"action": "none"}
            plan = self.lockstep.snapshot(plan if self.lockstep.is_leader else None) if self.lockstep.world_size > 1 else plan
            action = str(plan.get("action", "none")) if isinstance(plan, dict) else "none"
            if self.lockstep.world_size > 1 and not self.lockstep.sync(fatal is None and action != "fatal"):
                # a fatal trigger error on ANY rank (the leader's travelled in the plan, a
                # follower's in its vote): every rank raises the same way -- coordinated shutdown
                detail = plan.get("error") if action == "fatal" else (f"{type(fatal).__name__}: {str(fatal)[:200]}" if fatal is not None else "a peer rank")
                if fatal is not None:
                    self._record_rank_error("promotion_trigger_FATAL", fatal, phase="dispatch")
                raise fatal if fatal is not None else PromotionIntegrityError(f"fatal trigger error on another rank of this box: {detail}")
            if fatal is not None:
                raise fatal
            if action != "none":
                try:
                    self._execute(plan, int(completed_step))
                except ZombieOwnerRefused:
                    raise
                except PromotionIntegrityError:
                    raise
                except TriggerRefusal as exc:
                    self._emit("promotion_trigger_refused", code=exc.code, detail=exc.detail[:240])
                except Exception as exc:  # noqa: BLE001 - contained: the lockstep itself stays symmetric
                    self._record_rank_error("promotion_trigger_ERROR", exc, phase="execute")
        finally:
            self._terminal_stopped = False
        self._maybe_attest(int(completed_step))
        self._republish_retry_directives()
        self._republish_drain_tombstones()
        self._refresh_expert_sync(int(completed_step), measure=self._cadence_due(int(completed_step)),
                                  measure_behind=bool(self._watch_slots))

    def _republish_drain_tombstones(self) -> None:
        """Tombstones of abandoned drains whose put failed: replayed every poll until
        the relay holds them (or a newer head for the slot supersedes them)."""
        if not self.lockstep.is_leader or self.relay is None or not self.state.drain_tombstones:
            return
        for slot, head in list(self.state.drain_tombstones.items()):
            try:
                current = self.relay.get_heads([drained_head_key(int(slot))]).get(drained_head_key(int(slot)))
                if current:
                    parsed = json.loads(current)
                    if drain_attempt_id(parsed) != drain_attempt_id(head) or parsed.get("abandoned"):
                        # a NEWER drain of the slot stands (a later handoff at the same term --
                        # the SAME digest under another request nonce/step included), or the
                        # tombstone already does: never overwrite it (Review round 4 #5). The
                        # compare-and-set is sound client-side: this box is the only same-term
                        # writer of its block's drained head, and the replay runs on the
                        # leader's poll thread after the drain.
                        self.state.drain_tombstones.pop(str(slot), None)
                        self._save_state()
                        self._emit("promotion_holder_drain_tombstone_superseded", slot=int(slot),
                                   digest=str(head.get("digest", ""))[:16], standing_nonce=str(parsed.get("intent_nonce", ""))[:16])
                        continue
                standing = self.relay.surface.put_heads({drained_head_key(int(slot)): json.dumps(dict(head), sort_keys=True)})
            except Exception as exc:  # noqa: BLE001 - next poll
                self._emit("promotion_holder_drain_tombstone_ERROR", slot=int(slot), error=repr(exc)[:160])
                continue
            held = standing.get(drained_head_key(int(slot)))
            try:
                superseded = bool(held) and int(json.loads(held).get("writer_term", -1)) > int(head.get("writer_term", -1))
            except (TypeError, ValueError):
                superseded = False
            if held == json.dumps(dict(head), sort_keys=True) or superseded:
                self.state.drain_tombstones.pop(str(slot), None)
                self._save_state()
                self._emit("promotion_holder_drain_tombstoned", slot=int(slot), digest=str(head.get("digest", ""))[:16], replayed=True)

    def _execute(self, plan: Mapping, completed_step: int) -> None:
        """Every rank executes the leader's plan; the adoption/holder entry
        handshakes (CMD_ENTER + vote) make sure all ranks are inside the
        matching follow loop before rank 0 leads a single command."""
        action = str(plan.get("action"))
        if action == "resolve":
            self._apply_resolution(plan, completed_step)
            return
        adoption = getattr(self, "_adoptions_by_digest", {}).get(str(plan.get("pending")))
        if action == "adopt":
            self._adopt(adoption, completed_step)
        elif action == "holder":
            self._holder(adoption, completed_step)

    # -- assignment-finality attestation (R1) ------------------------------
    def attestation_record(self, completed_step: int) -> dict:
        """This box's ``finality_attest:1`` head: installed record identity,
        trunk publication versions per fragment and the expert keyframe
        frontier per checkpoint slot ({wire_key: [base, scale]})."""
        from mesh.runtime.assignment_finality import ATTEST_SCHEMA

        record = self._active if self._active is not None else self.identity_record()
        frontier: dict[str, dict] = {}
        # WP8: with the async poll the payload is built through one indexed
        # snapshot (bank_index) instead of two key-map scans + one device
        # gather per key -- same values, ~10 s -> ~10 ms for 4,096 keys.
        index = self.local.bank_index() if self.config.async_poll else None
        for block in range(int(record.owner_node_count())):
            try:
                keys, _ = self.local.block_roster(record, block)
                # versions only: the frontier below publishes [base, scale] and
                # discards the checksum, so hashing the banks for it is pure cost
                # (r37 integration round 2, P1)
                tuples = self.local.bank_tuples(keys, index=index, checksums=False)
            except Exception as exc:  # noqa: BLE001 - a block this box cannot see is omitted
                self._emit("finality_attest_block_skipped", block=int(block), error=repr(exc)[:160])
                continue
            frontier[str(block)] = {str(k): [int(v[0]), int(v[1])] for k, v in tuples.items()}
        trunk: dict[str, int] = {}
        if self.hooks.trunk_versions is not None:
            try:
                trunk = {str(int(p)): int(v) for p, v in dict(self.hooks.trunk_versions() or {}).items()}
            except Exception as exc:  # noqa: BLE001
                self._emit("finality_attest_trunk_unavailable", error=repr(exc)[:160])
        return {
            "schema": ATTEST_SCHEMA,
            "node": int(self.node_id),
            "step": int(completed_step),
            "run_id": self.run_id,
            "generation": self.generation,
            "assignment_digest": assignment_digest(record),
            "assignment_revision": int(record.revision),
            "trunk_versions": trunk,
            "expert_frontier": frontier,
            "issued_at": float(time.time()),
            "writer_term": int(completed_step),
        }

    def _maybe_attest(self, completed_step: int) -> None:
        t0 = time.perf_counter()
        try:
            self._attest(int(completed_step))
        finally:
            self.poll_timers["attest_ms"] = (time.perf_counter() - t0) * 1000.0

    def _attest(self, completed_step: int) -> None:
        if not self.lockstep.is_leader or self.relay is None or not self.config.finality_attest:
            return
        cadence = int(self.config.attest_steps_effective)
        if int(completed_step) % cadence != 0 or int(completed_step) <= self._last_attest_step:
            return
        from mesh.runtime.assignment_finality import attest_key

        try:
            record = self.attestation_record(int(completed_step))
        except Exception as exc:  # noqa: BLE001 - attestation is best-effort, never kills the trainer
            self._emit("promotion_trigger_ERROR", phase="attest", error=repr(exc)[:240])
            return
        key = attest_key(self.node_id)
        if self.config.async_poll:
            # WP8: the record is built here (training thread, local reads at
            # the model-safe point); the put runs on the poll worker and its
            # standing verdict is logged from there. The cadence guard is
            # taken now so a slow put never double-submits this step.
            self._last_attest_step = int(completed_step)
            self._worker().submit(self._put_attestation, key, record, int(completed_step))
            return
        try:
            ok = self.relay.put_head(key, record)
        except Exception as exc:  # noqa: BLE001 - attestation is best-effort, never kills the trainer
            self._emit("promotion_trigger_ERROR", phase="attest", error=repr(exc)[:240])
            return
        self._last_attest_step = int(completed_step)
        self._emit(
            "finality_attest_published",
            step=int(completed_step),
            revision=int(record["assignment_revision"]),
            blocks=len(record["expert_frontier"]),
            fragments=len(record["trunk_versions"]),
            standing=bool(ok),
        )

    def _put_attestation(self, key: str, record: Mapping, completed_step: int) -> None:
        """Poll-worker side of the async attestation: the put and its log line."""
        t0 = time.perf_counter()
        try:
            ok = self.relay.put_head(key, record)
        except Exception as exc:  # noqa: BLE001 - best-effort, retried at the next cadence
            self._emit("promotion_trigger_ERROR", phase="attest", error=repr(exc)[:240])
            return
        finally:
            # one float attribute, never the training thread's poll_timers dict
            self._attest_put_worker_ms = (time.perf_counter() - t0) * 1000.0
        self._emit(
            "finality_attest_published",
            step=int(completed_step),
            revision=int(record["assignment_revision"]),
            blocks=len(record["expert_frontier"]),
            fragments=len(record["trunk_versions"]),
            standing=bool(ok),
            async_put=True,
        )

    def _watch_pending_retirement(self, active: OwnerAssignment | None, pending: OwnerAssignment | None) -> None:
        """A PENDING that retires a block THIS box holds: the relays refuse
        this box on every lane from now on (R2 lane fences); the ACTIVE
        retirement demotes it locally (``_install_active``). Observation only,
        logged once per PENDING window."""
        if pending is None:
            if self._pending_fenced_blocks:
                self._pending_fenced_blocks = ()
            return
        base_retired = set(active.retired_slot_set) if active is not None else set()
        mine = set(node_holds(active if active is not None else self.identity_record(), self.node_id))
        fenced = tuple(sorted((set(pending.retired_slot_set) - base_retired) & mine))
        if fenced and fenced != self._pending_fenced_blocks:
            self._pending_fenced_blocks = fenced
            self._emit(
                "promotion_block_fenced_pending",
                blocks=list(fenced),
                revision=int(pending.revision),
                digest=assignment_digest(pending)[:16],
            )

    def _dispatch(self, snap: Mapping, completed_step: int, *, held: bool):
        """The leader's plan for this poll. A RETAINED attempt (an unresolved outcome
        or held post-commit resources) is resolved first, and while it stands this
        box starts no other adoption or drain (2026-09-23 slot-13 review P0:
        "authority unavailable -> retain, no new destructive attempt")."""
        self._pending_resolution = None
        plan = self._dispatch_inner(snap, completed_step, held=held)
        resolution, self._pending_resolution = self._pending_resolution, None
        if self.lockstep.is_leader and self.journal.corrupt:
            # an existing journal that cannot be read may name an attempt whose outcome
            # is unresolved: fail CLOSED (no adoption, no drain) until an operator
            # inspects/removes it (round 2 P0)
            self._wait("attempt_journal_corrupt", error=self.journal.corrupt, path=str(self.journal.path))
            return {"action": "none"}
        if resolution is not None:
            return resolution
        if self._attempt is not None or (self.lockstep.is_leader and self.state.attempt):
            return {"action": "none"}
        return plan

    def _dispatch_inner(self, snap: Mapping, completed_step: int, *, held: bool) -> None:
        active = None
        pending = None
        raw_pending = None
        if snap.get("active_json"):
            active = OwnerAssignment.from_json_dict(json.loads(snap["active_json"]))
        if snap.get("pending_json"):
            raw_pending = json.loads(snap["pending_json"])
            pending = OwnerAssignment.from_json_dict(raw_pending)
        self._attempt_fence = {str(d) for d in (snap.get("attempt_fence") or [])}
        if snap.get("journal_corrupt"):
            self._journal_corrupt = str(snap["journal_corrupt"])
        if active is not None:
            self._install_active(active, completed_step)
        # ORPHAN FREEZE (USER 2026-09-12): the last poll's records, read by
        # the controller's orphan policy (a PENDING retirement = fenced owner).
        self.last_active = active
        self.last_pending = pending
        self._watch_pending_retirement(active, pending)
        if self.lockstep.is_leader and (self._attempt is not None or self.state.attempt):
            self._pending_resolution = self._resolution_plan(snap, active, completed_step)
        heads = snap.get("heads") or {}
        intents: dict[int, dict] = {}
        drains: dict[int, dict] = {}
        retries: dict[int, dict] = {}
        for key, value in heads.items():
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError):
                continue
            try:
                slot = int(key.rsplit("=", 1)[1])
            except (IndexError, ValueError):
                continue
            if key.startswith("promotion_intent:"):
                intents[slot] = parsed
            elif key.startswith("holder_drained:"):
                drains[slot] = parsed
                if isinstance(parsed, dict) and parsed.get("abandoned"):
                    drains.pop(slot, None)   # a tombstoned drain binds nothing
            elif key.startswith("promotion_retry:") and isinstance(parsed, dict) and str(parsed.get("schema", "")) == RETRY_SCHEMA:
                retries[slot] = parsed
        adoptions: list[PendingAdoption] = []
        record_adoption: PendingAdoption | None = None
        self._adoptions_by_digest = {}
        self._standing_pending_slot = None
        self._drained_heads_by_slot = {
            int(k.rsplit("=", 1)[1]): json.loads(v) for k, v in heads.items()
            if k.startswith("holder_drained:") and isinstance(json.loads(v), dict)
        }
        retirement_only = False
        if pending is not None:
            self._chain[assignment_digest(pending)] = pending
            try:
                probe = parse_pending_adoption(
                    active=active,
                    pending=pending,
                    raw_pending=raw_pending,
                    chain=self._chain,
                    intent=None,
                    drained=None,
                    run_id=self.run_id,
                    generation=self.generation,
                )
            except TriggerRefusal as exc:
                retirement_only = True
                if exc.code == "not_single_block":
                    # The coordinator's RETIREMENT fence (a PENDING that moves no block) is
                    # not an adoption: observed by _watch_pending_retirement above, never a
                    # per-poll refusal, and never a reason to skip the other blocks' intents
                    # (a holder drains, a retry parses). The relay's single PENDING slot is
                    # still taken: intent-path adopters of other blocks wait on it.
                    base_retired = set(active.retired_slot_set) if active is not None else set()
                    fenced = sorted(set(pending.retired_slot_set) - base_retired)
                    self._standing_pending_slot = int(fenced[0]) if len(fenced) == 1 else -1
                    self._wait(
                        f"pending_retirement:{assignment_digest(pending)[:16]}",
                        blocks=fenced,
                        revision=int(pending.revision),
                        step=int(completed_step),
                    )
                else:
                    # A PENDING this box cannot resolve (a retry chained onto a parent it never
                    # saw after a relaunch, a foreign run/generation...): the refusal is
                    # contained to that transition -- the relay's PENDING slot is marked taken
                    # (adopters of every block wait) and the other blocks' intents still
                    # parse against ACTIVE (a holder drains) -- Review round 3 #4.
                    self._standing_pending_slot = -1
                    self._wait(
                        f"pending_unresolved:{assignment_digest(pending)[:16]}:{exc.code}",
                        code=exc.code,
                        detail=exc.detail[:200],
                        revision=int(pending.revision),
                        step=int(completed_step),
                    )
        if pending is not None and not retirement_only:
            record_intent = intents.get(probe.checkpoint_slot)
            if isinstance(record_intent, Mapping) and str(record_intent.get("mode", "")).strip().lower() == MODE_WITHDRAWN:
                # a RETRACTED intent never steers a standing PENDING's mode (the adopter's
                # own CAS must still complete): the record parses on its own
                record_intent = None
            try:
                record_adoption = parse_pending_adoption(
                    active=active,
                    pending=pending,
                    raw_pending=raw_pending,
                    chain=self._chain,
                    intent=record_intent,
                    drained=drains.get(probe.checkpoint_slot),
                    run_id=self.run_id,
                    generation=self.generation,
                )
            except TriggerRefusal as exc:
                # the intent/drained-bound parse can refuse too (a malformed intent mode...):
                # contained like the preliminary one (Review round 4 #7)
                retirement_only = True
                record_adoption = None
                self._standing_pending_slot = int(probe.checkpoint_slot)
                self._wait(
                    f"pending_unresolved:{assignment_digest(pending)[:16]}:{exc.code}",
                    code=exc.code,
                    detail=exc.detail[:200],
                    revision=int(pending.revision),
                    step=int(completed_step),
                )
        if record_adoption is not None:
            self._standing_pending_slot = int(record_adoption.checkpoint_slot)
            # An ABANDONED pending (its adopter published the retry directive
            # against it, or this box burned it): gone for survivors and for
            # its adopter; it still chains the higher-term retry intent below.
            retry = retries.get(record_adoption.checkpoint_slot)
            burned = (
                record_adoption.pending_digest in self.state.burned_digests
                or (retry is not None and str(retry.get("against_digest", "")) == record_adoption.pending_digest)
            )
            if burned:
                record_adoption = dataclasses.replace(record_adoption, burned=True)
            adoptions.append(record_adoption)
        # Intent path (the coordinator contract): every intent head names a
        # block adoption; parse each, refusals are per intent. An intent for
        # the standing PENDING's block that names ANOTHER adopter is the
        # higher-term retry and chains onto the pending; the same attempt is
        # carried by the record path. Any OTHER block's intent is an
        # independent transition against the ACTIVE record: a PENDING standing
        # for one block never hides it (CPU soak 2026-09-12: box 0's planned
        # handoff never drained behind box 3's stuck adoption, and a drained
        # holder would have ABANDONED its drain the moment another block's
        # PENDING appeared).
        withdrawn_slots = {
            int(slot) for slot, head in intents.items()
            if str(head.get("mode", "")).strip().lower() == MODE_WITHDRAWN
        }
        terminal_intents = 0   # retracted/completed heads: explained once, never a per-poll line
        for slot in sorted(intents):
            if int(slot) in withdrawn_slots:
                # the coordinator retracted this slot's intent: no candidate (a drained
                # holder abandons below; nothing is refused at every poll)
                self._wait(f"intent_withdrawn:{slot}", slot=int(slot), writer_term=intents[slot].get("writer_term"))
                terminal_intents += 1
                continue
            if intent_completed_by(active, intents[slot]):
                # the transition this head names already ACTIVATED (installed above; a
                # holder demoted, an adopter promoted): terminal -- one dedup'd wait line,
                # never a refusal at every poll while the coordinator's retraction is on
                # its way (or never comes)
                self._wait(f"intent_completed:{slot}", slot=int(slot), adopter=intents[slot].get("adopter_node"),
                           writer_term=intents[slot].get("writer_term"))
                terminal_intents += 1
                continue
            prior_override = None
            if record_adoption is not None and slot == record_adoption.checkpoint_slot:
                if int(intents[slot].get("adopter_node", -1)) == record_adoption.adopter_node:
                    continue
                if not record_adoption.burned:
                    # an intent naming ANOTHER adopter beside a LIVE (un-abandoned) PENDING of the
                    # same block is never a higher-term retry: chaining onto it would supersede
                    # an adopter that may be installing right now (2026-09-23 slot-0 incident:
                    # n18 chained over n16's live PENDING after the coordinator reselected on a
                    # phase deadline). Only an abandoned PENDING (its retry head names it, or
                    # this box burned it) is chained onto; the coordinator withdraws a dead
                    # adopter's PENDING instead.
                    self._wait(f"pending_live_other_adopter:{slot}", slot=int(slot), pending=record_adoption.pending_digest[:16],
                               adopter=record_adoption.adopter_node, intent_adopter=intents[slot].get("adopter_node"))
                    continue
                prior_override = pending
            try:
                parsed_intent = parse_intent_adoption(
                    active=active,
                    intent=intents[slot],
                    identity=self.identity_record(),
                    drained=drains.get(slot),
                    run_id=self.run_id,
                    node_layout=self.node_layout,
                    prior_override=prior_override,
                    chain=self._chain,
                )
            except TriggerRefusal as exc:
                try:
                    stale = (active is not None and exc.code == "candidate_invalid"
                             and _intent_int(intents[slot], "requested_step") < int(active.activation_step))
                    if stale:
                        parse_intent_adoption(
                            active=active, intent=dict(intents[slot], requested_step=int(active.activation_step)),
                            identity=self.identity_record(), drained=drains.get(slot), run_id=self.run_id,
                            node_layout=self.node_layout, prior_override=prior_override, chain=self._chain)
                except TriggerRefusal:
                    stale = False
                if stale:
                    # A later transition advanced ACTIVE past this intent's boundary: the
                    # coordinator re-certifies and republishes it for the SAME adopter. A
                    # wait, never a refusal (a terminal abort would make it reselect).
                    alarm_key = (int(slot), int(intents[slot].get("writer_term", 0)))
                    if alarm_key not in self._stale_intent_alarms:
                        self._stale_intent_alarms.add(alarm_key)
                        self._emit("promotion_intent_stale", slot=int(slot), writer_term=alarm_key[1],
                                   requested_step=intents[slot].get("requested_step"),
                                   activation_step=int(active.activation_step), alarm=True)
                    self._wait(f"intent_stale:{slot}", slot=int(slot), requested_step=intents[slot].get("requested_step"),
                               activation_step=int(active.activation_step))
                    continue
                self._refuse_intent_once(slot, intents[slot], exc, completed_step)
                continue
            # An intent-only candidate the adopter ABANDONED (the retry head names the
            # preview digest, or this box burned it -- e.g. after the relay WITHDREW the
            # burned PENDING and only the intent head still names the old adopter): gone
            # for survivors, no attestation churn, one dedup'd wait line.
            retry = retries.get(slot)
            if parsed_intent.pending_digest in self.state.burned_digests or (
                retry is not None and str(retry.get("against_digest", "")) == parsed_intent.pending_digest
            ):
                parsed_intent = dataclasses.replace(parsed_intent, burned=True)
            adoptions.append(parsed_intent)
        if not snap.get("heads_error") and not snap.get("heads_partial"):
            # a drain is abandoned only on an AUTHORITATIVE view: an unreadable head store
            # (heads_error, empty heads) or a union that skipped a failing relay (heads_partial)
            # says nothing about the intent (Review rounds 4 #2 / 5 #1)
            self._maybe_abandon_drain(active, adoptions)
        self._withdrawn_slots = withdrawn_slots
        self._adoptions_by_digest = {a.pending_digest: a for a in adoptions}
        if not adoptions:
            if terminal_intents and not snap.get("heads_error"):
                # the terminal-intent line above already says why (a second, alternating
                # ``no_adoption`` line would re-arm the dedup and log both at every poll)
                return {"action": "none"}
            # Deduplicated (one line per reason change): a poll that sees no
            # adoption says WHY -- an unreadable head store (``heads_error``)
            # used to stall every adoption silently (CPU qualification soak,
            # ops/qual/soak_fleet.py, 2026-09-07).
            self._wait(f"no_adoption:heads={len(heads)}:pending={int(pending is not None)}:error={bool(snap.get('heads_error'))}",
                       heads=len(heads), error=snap.get("heads_error"), pending=bool(pending), step=int(completed_step))
            return {"action": "none"}
        acted = False
        plan: dict = {"action": "none"}
        for adoption in adoptions:
            role = classify_role(adoption, node_id=self.node_id)
            if (
                adoption.chained_retry
                and adoption.mode == MODE_HANDOFF
                and not adoption.burned
                and self.node_id == adoption.original_holder
                and self.node_id != adoption.adopter_node
                and self._owns_block(adoption)
            ):
                # a planned handoff retried on another adopter: the drain certificate the
                # new candidate needs (bound to ITS digest) can only come from the box that
                # still holds the block -- the ORIGINAL holder, not the burned adopter the
                # chain names as the machine's dead node (Review round 3 #3)
                role = ROLE_HOLDER
            elif role == ROLE_HOLDER and int(adoption.checkpoint_slot) in withdrawn_slots:
                # the coordinator RETRACTED this slot's intent while a PENDING (the adopter's
                # CAS from an earlier snapshot) still carries the record path: the holder
                # never drains for it again (the adopter already holds a certificate bound
                # to that digest, else it could not have proposed); it demotes at ACTIVE
                # through the install path like any survivor (Review round 2 #2)
                self._wait(f"intent_withdrawn:{adoption.checkpoint_slot}", slot=int(adoption.checkpoint_slot), pending=adoption.pending_digest[:16])
                continue
            elif (
                role == ROLE_HOLDER
                and not adoption.chained_retry
                and adoption.prior.is_retired(adoption.checkpoint_slot)
                and not self._owns_block(adoption)
            ):
                # The prior RETIRED the block and this box no longer holds owner state for
                # it (it demoted at the retirement, or relaunched as a learner): the record's
                # stale holder entry names it, but it is not a live holder of anything --
                # a plain survivor of the adoption. A failover-style adoption after a drained
                # handoff (the coordinator's post-retire fallback) must never be refused as
                # ``failover_names_live_holder`` by the demoted holder at every poll.
                role = ROLE_SURVIVOR
            if adoption.burned:
                # gone: no attestation churn, no per-poll state line, nothing led
                self._wait(
                    f"pending_burned:{adoption.pending_digest[:16]}",
                    slot=adoption.checkpoint_slot,
                    pending=adoption.pending_digest[:16],
                    adopter=adoption.adopter_node,
                    step=int(completed_step),
                )
                continue
            if role == ROLE_HOLDER and adoption.chained_retry and self.node_id == adoption.holder_node:
                # this box is the BURNED adopter the retry chains over (the machine's
                # "dead node"): it never installed the block, nothing to drain or demote
                self._wait(
                    f"retry_chain_parent:{adoption.pending_digest[:16]}",
                    slot=adoption.checkpoint_slot,
                    pending=adoption.pending_digest[:16],
                    adopter=adoption.adopter_node,
                )
                continue
            self._emit(
                "promotion_trigger_state",
                role=role,
                mode=adoption.mode,
                slot=adoption.checkpoint_slot,
                adopter=adoption.adopter_node,
                holder=adoption.holder_node,
                pending=adoption.pending_digest[:16],
                revision=int(adoption.candidate.revision),
                from_intent=bool(adoption.from_intent),
                chained_retry=bool(adoption.chained_retry),
                held=bool(held),
                step=int(completed_step),
            )
            if role == ROLE_SURVIVOR:
                if self.lockstep.is_leader:
                    self._survivor_attest(adoption)
            elif acted:
                self._wait("one_adoption_per_poll", slot=adoption.checkpoint_slot)
            elif role == ROLE_ADOPTER:
                acted = True
                plan = {"action": "adopt", "pending": adoption.pending_digest, "slot": int(adoption.checkpoint_slot)}
            else:
                acted = True
                plan = {"action": "holder", "pending": adoption.pending_digest, "slot": int(adoption.checkpoint_slot)}
        return plan

    # -- ACTIVE install (survivors, holders, adopters alike) ----------------
    def _install_active(self, active: OwnerAssignment, completed_step: int) -> None:
        digest = assignment_digest(active)
        self._chain[digest] = active
        if getattr(self, "_journal_corrupt", "") and set(node_holds(active, self.node_id)) - set(
            node_holds(self._active, self.node_id) if self._active is not None else ()
        ):
            # an unreadable journal: never take on a NEW block from an ACTIVE record
            self._wait(f"attempt_journal_corrupt_install:{digest[:16]}", revision=int(active.revision))
            return
        if digest in getattr(self, "_attempt_fence", set()) or digest in self.failed_active:
            # checked BEFORE the same-digest shortcut: a fenced ACTIVE is never this
            # box's installed map, however it got there (round 4 P0)
            self._wait(f"attempt_active_fenced:{digest[:16]}", revision=int(active.revision))
            return
        previous = self._active
        if previous is not None and assignment_digest(previous) == digest:
            return
        if previous is not None and int(active.revision) <= int(previous.revision):
            return
        if (self._attempt is not None and str(self._attempt.get("digest", "")) == digest) \
                or digest in getattr(self, "_attempt_fence", set()):
            # THIS box's own retained attempt landed (a lost activation reply, a late
            # activation), or an ACTIVE this box failed after (a relaunch, a torn flip):
            # routing flips LAST, inside the completed role flip the resolution performs
            # after the AUTHORITY confirmed it -- never as a bare survivor install, and
            # a failed one never (the coordinator re-arms the block's failover)
            self._wait(f"attempt_active_fenced:{digest[:16]}", revision=int(active.revision))
            return
        owned_before = self.owned_expert_ids()
        my_slots_after = set(node_holds(active, self.node_id))
        # A block this box holds owner state for moved elsewhere while this
        # box is alive: it was declared dead (failover) or handed off
        # (handoff). Either way this box must stop acting as its owner NOW
        # and never re-acquire it.
        lost = sorted(
            {
                (int(e) % int(active.owner_modulus)) // int(active.node_span)
                for e in owned_before
            }
            - my_slots_after
        )
        # The local transitions FIRST; the record is marked installed only once every one of
        # them succeeded. A failure (demotion, unfreeze, role change) is an integrity error:
        # service()'s fatal vote stops every rank of the box instead of leaving this rank with
        # partial owner state and an already-advanced _active that never retries (Review round 4 #3).
        try:
            self.controller.set_owner_assignment(active)
            if lost:
                self._demote_blocks(active, lost, completed_step, reason="assignment_moved")
            # Post-commit-failure fences (kept by contract) lift once the map moved
            # past the failed attempt -- through the attempt RESOLUTION (_resolution_plan:
            # an ACTIVE at or beyond the attempt's revision that is not it), scoped to
            # the attempt's token on every rank; never a blanket release of whatever
            # holds the lock (2026-09-23 review P0).
        except Exception as exc:  # noqa: BLE001 - converted: never a swallowed partial install
            self._record_rank_error("promotion_install_ERROR", exc, phase="install_active", revision=int(active.revision))
            raise PromotionIntegrityError(
                f"ACTIVE r{int(active.revision)} install failed on this rank ({type(exc).__name__}: {str(exc)[:200]})"
            ) from exc
        self._active = active
        self.state.installed_revision = int(active.revision)
        self.holder_role = bool(my_slots_after)
        self.local.head_frames = {}   # attempts over the previous map are over: no catch-up copies to keep
        self._emit(
            "owner_assignment_install",
            revision=int(active.revision),
            digest=digest[:16],
            holder=self.holder_role,
            step=int(completed_step),
        )
        self._save_state()

    def _save_state(self) -> None:
        if self.lockstep.is_leader:
            self.state.save(self.state_path)

    def _maybe_abandon_drain(self, active: OwnerAssignment | None, adoptions) -> None:
        # A holder that drained for a handoff nobody pursues any more (the
        # intent head and any PENDING for that candidate are gone: the
        # coordinator aborted) resumes owner duties. A candidate that
        # ACTIVATED moved the block away and _install_active already
        # demoted this box, clearing the frozen keys. The drain is live for
        # (digest, request nonce): a retried request of the same slot/term/target
        # previews the SAME digest under a NEW nonce, and the adopter refuses the
        # old certificate (parse_*: intent_nonce != nonce) -- the old drain is
        # abandoned here so the holder re-drains for the new request instead of
        # waiting for an activation that can never come (2026-09-12).
        if not self._holder_frozen_keys:
            return
        for adoption in adoptions:
            if adoption.pending_digest != self._holder_frozen_digest:
                continue
            if not adoption.from_intent:
                # a standing PENDING: the adopter's CAS bound THIS digest (it needed the
                # certificate to propose); live whatever intent head stands now (Review: a
                # replaced head's nonce is attached to the record by parse_pending_adoption)
                return
            if drain_nonce_matches(self.state.drained_nonce, (adoption.intent or {}).get("nonce", "")):
                return
        try:
            replayed = self.local.unfreeze()
        except Exception as exc:  # noqa: BLE001 - never a swallowed partial transition
            # every rank runs this from the same snapshot; a rank whose unfreeze failed must not
            # resume beside ranks that did: the dispatch fatal vote stops the box (Review round 5 #2)
            self._record_rank_error("promotion_abandon_ERROR", exc, phase="abandon_drain", digest=self._holder_frozen_digest[:16])
            raise PromotionIntegrityError(f"drain abandonment failed on this rank ({type(exc).__name__}: {str(exc)[:200]})") from exc
        self._emit(
            "promotion_holder_drain_ABANDONED",
            digest=self._holder_frozen_digest[:16],
            nonce=str(self.state.drained_nonce or "")[:16],
            replayed=replayed,
        )
        if self.lockstep.is_leader and self.relay is not None:
            # the warm rows escrowed under the abandoned digest are stale the moment this
            # holder resumes ownership; released so a re-drain for a retried request that
            # previews the SAME digest (write-once escrow keys) can escrow fresh ones
            released = 0
            for wire_key in self._holder_frozen_keys:
                try:
                    released += int(self.relay.surface.release_escrow(warm_state_escrow_key(wire_key, self._holder_frozen_digest)) or 0)
                except Exception:  # noqa: BLE001 - a stale row under a digest-scoped key is harmless
                    pass
            if released:
                self._emit("promotion_holder_drain_escrow_released", digest=self._holder_frozen_digest[:16], released=released)
            # TOMBSTONE the drained head (same key + term: ``abandoned: true``): the relay's
            # drained-handoff exemption and the coordinator's binding must not read a
            # drain this holder resumed ownership from as a live one (Review round 2 #6).
            # Bound to THIS attempt (digest + the nonce it answered): a fresh drain of the
            # same digest for another request is never the one tombstoned.
            try:
                slot = None
                for a_slot, head in (self._drained_heads_by_slot or {}).items():
                    if (
                        str(head.get("digest", "")) == self._holder_frozen_digest
                        and int(head.get("node", -1)) == int(self.node_id)
                        and drain_nonce_matches(head.get("intent_nonce", ""), self.state.drained_nonce)
                        and not head.get("abandoned")
                    ):
                        slot = int(a_slot)
                        break
                if slot is not None:
                    head = dict(self._drained_heads_by_slot[slot])
                    head["abandoned"] = True
                    head["abandoned_step"] = int(self.local._completed_step())
                    # remembered BEFORE the put: a failed or unresolved put is replayed at
                    # every poll until the relay holds the tombstone (a stale live drain
                    # would otherwise still exempt this holder's composers at a later failure)
                    self.state.drain_tombstones[str(slot)] = dict(head)
                    self._save_state()
                    if self.relay.put_head(drained_head_key(slot), head):
                        self.state.drain_tombstones.pop(str(slot), None)
                        self._save_state()
                        self._emit("promotion_holder_drain_tombstoned", slot=slot, digest=self._holder_frozen_digest[:16])
                    else:
                        self._emit("promotion_holder_drain_tombstone_ERROR", slot=slot, error="lost the term race; replayed")
            except Exception as exc:  # noqa: BLE001 - replayed at the next poll (state carries the tombstone)
                self._emit("promotion_holder_drain_tombstone_ERROR", error=repr(exc)[:160])
        self._holder_frozen_keys = ()
        self._holder_frozen_digest = ""
        self.state.drained_digest = ""
        self.state.drained_nonce = ""
        self._save_state()

    # -- adopter path ------------------------------------------------------
    def _prepare_adoption(self, adoption: PendingAdoption, completed_step: int):
        """Leader preflight. Returns (context, proof, keys, watermark, activation_at),
        None for a wait, raises TriggerRefusal for a refusal."""
        if adoption.pending_digest in self.state.burned_digests:
            self._wait("burned_digest", pending=adoption.pending_digest[:16])
            return None
        if adoption.from_intent:
            parent = assignment_digest(adoption.prior)
            contended = self._contention_parents.get(int(adoption.checkpoint_slot))
            if contended and contended[0] == parent and int(completed_step) < contended[1]:
                self._wait("contended_parent", slot=adoption.checkpoint_slot, parent=parent[:16])
                return None
            contenders = [a.checkpoint_slot for a in self._adoptions_by_digest.values()
                          if a.from_intent and not a.burned
                          and assignment_digest(a.prior) == parent]
            if (self._standing_pending_slot is None and contenders
                    and int(adoption.checkpoint_slot) != min(contenders)):
                self._wait("intent_other_slot", slot=adoption.checkpoint_slot,
                           standing_slot=min(contenders), parent=parent[:16])
                return None
        if adoption.checkpoint_slot in self.state.demoted_slots:
            raise TriggerRefusal(
                "reacquire_refused",
                f"this node was demoted from block {adoption.checkpoint_slot}; it never re-acquires it",
            )
        # rebind_owner_block refuses every merge rule but owner-full: refuse BEFORE the CAS
        # by the configuration instead of burning the digest post-commit at every adopter
        self._refuse_without_owner_full(f"the adoption of block {adoption.checkpoint_slot}")
        if getattr(self, "adoption_layout_error", ""):
            raise TriggerRefusal("adopter_layout", self.adoption_layout_error)
        capacity = self.owner_save_capacity()
        self._capacity = dict(capacity)
        if capacity.get("ok") is False or (_require_owner_capacity() and capacity.get("ok") is not True):
            # I8: never propose a PENDING this box could not checkpoint as the owner (a
            # sealed-profile box needs a POSITIVE proof: an unknown wave is a refusal)
            raise TriggerRefusal("capacity_insufficient", f"owner checkpoint capacity not proven: {capacity.get('reason')}")
        gpu = _gpu_headroom_verdict()
        self._capacity["gpu"] = gpu
        if gpu.get("ok") is False:
            # the adopter's GPU is genuinely full (or unprobeable): refuse
            # BEFORE any CAS (non-retryable: the coordinator names another
            # adopter at once)
            raise TriggerRefusal("gpu_headroom_insufficient", f"adopter GPU headroom: {json.dumps(gpu, sort_keys=True)}")
        # A terminal epoch is already an all-rank model-safe boundary; it has
        # no future optimizer step at which a coordinator's activation step
        # could be reached. Keep the real completed-step/token counters and
        # every ownership/fencing check, bypassing only this scheduling wait.
        # With activate_at=pending the relay certifies the boundary on the owners'
        # clocks; the adopter's own completed_step is unrelated to that step.
        if (self.config.activate_at == "current" and int(completed_step) < int(adoption.activation_step)
                and not getattr(self, "_terminal_stopped", False)):
            self._wait("activation_step", step=int(completed_step), activation_step=adoption.activation_step)
            return None
        if adoption.mode == MODE_HANDOFF and adoption.drained is None:
            # The drained head must bind to THIS candidate's digest (the
            # holder computed the same preview); anything else is not ours.
            self._wait("holder_drained", slot=adoption.checkpoint_slot, candidate=adoption.pending_digest[:16])
            return None
        standing = self._standing_pending_slot
        if adoption.from_intent and standing is not None and int(standing) != int(adoption.checkpoint_slot):
            # The relay's single PENDING slot is taken by ANOTHER block's transition:
            # this candidate chains onto ACTIVE and its CAS would lose first-wins.
            # Wait (the holder of a planned handoff drains meanwhile) instead of
            # staging + escrowing + discarding at every poll and burning the digest.
            self._wait(
                "pending_other_slot",
                slot=adoption.checkpoint_slot,
                standing_slot=int(standing),
                candidate=adoption.pending_digest[:16],
            )
            return None
        if self.hooks.fleet_checkpoint_factory is None:
            raise TriggerRefusal(
                "checkpoint_slot_unavailable",
                "no fleet-checkpoint factory: this box cannot take the adopted checkpoint slot "
                "(MESH_FLEET_CHECKPOINT_RUN_ID/LAYOUT_ID, MESH_PX_ROOT must be exported to learners)",
            )
        proof = failure_proof_for(adoption)
        keys, key_slots = self.local.block_roster(adoption.prior, adoption.checkpoint_slot)
        from mesh.runtime.active_assignment import node_composer_layout_from_env

        layout = dict(node_composer_layout_from_env() or {})
        layout.update(self.node_layout)
        context = PromotionContext(
            # The machine binds the transaction to the PRIOR record's identity
            # (run/generation are digested into every record of the chain).
            run_id=str(adoption.prior.run_id),
            generation=str(adoption.prior.generation),
            prior=adoption.prior,
            checkpoint_slot=adoption.checkpoint_slot,
            dead_node=adoption.holder_node,
            candidate_node=self.node_id,
            key_roster=keys,
            key_slots=key_slots,
            durability_quorum=int(self.config.escrow_quorum),
            min_attestations=int(self.config.min_attestations),
            term_floor=int(adoption.new_term),
            # PHYSICAL roster bound: ``node_count`` arrives as MESH_PX_OUTER_NODES
            # (the OWNER count, C24_NODE_COUNT); every learner's node id lies
            # beyond it, so the sealed composer map (which names every physical
            # node) widens the bound -- otherwise every learner adoption aborts
            # with "candidate node N outside the fleet roster" (found by the
            # CPU qualification soak, ops/qual/soak_fleet.py, 2026-09-07).
            fleet_node_count=max(int(self.node_count), (max(int(n) for n in layout) + 1) if layout else 0),
            prior_restart_watermark=int(self.state.restart_watermark),
            node_layout=tuple(sorted((int(n), int(b)) for n, b in layout.items())),
        )
        preview = assignment_digest(_candidate_preview(context, adoption.activation_step))
        if preview != adoption.pending_digest:
            raise TriggerRefusal(
                "pending_digest_mismatch",
                f"this box rebuilds candidate {preview[:16]} but the standing PENDING is "
                f"{adoption.pending_digest[:16]} (term_floor={adoption.new_term}, "
                f"layout={sorted(layout.items())})",
            )
        watermark = max(int(self.state.restart_watermark), int(completed_step)) + 1
        activation_at = (
            int(adoption.activation_step)
            if self.config.activate_at == "pending"
            else max(int(completed_step), int(adoption.activation_step))
        )
        return context, proof, keys, watermark, activation_at

    def _adopt(self, adoption: PendingAdoption | None, completed_step: int) -> None:
        """Adopter path on every rank. Leader: preflight, then the CMD_ENTER
        handshake (every rank votes it is inside the follow loop), then lead.
        Followers: CMD_ENTER, local readiness vote, then follow. Nothing is led
        unless the vote is unanimous (2026-09-11 n16: agreed entry)."""
        if not self.lockstep.is_leader:
            self._follow_adopt(adoption, completed_step)
            return
        assert adoption is not None
        entry: dict = {"pending": adoption.pending_digest, "slot": int(adoption.checkpoint_slot), "abort": "", "fatal": False}
        prepared = None
        refusal: BaseException | None = None
        try:
            prepared = self._prepare_adoption(adoption, completed_step)
        except TriggerRefusal as exc:
            refusal = exc
            entry["abort"] = f"refused:{exc.code}"
        except Exception as exc:  # noqa: BLE001 - reported through the handshake, then re-raised
            refusal = exc
            entry["abort"] = f"error:{type(exc).__name__}: {str(exc)[:200]}"
            # service() re-raises these two out of the trainer poll (the leader would die while the
            # followers carried on to the trainer's next collective): the verdict travels in the
            # handshake so every rank exits the same way (Review round 1 #6)
            entry["fatal"] = isinstance(exc, (PromotionIntegrityError, ZombieOwnerRefused))
        if prepared is None and not entry["abort"]:
            entry["abort"] = "wait"
        # F2/F3 progress at intent pickup (same service as the poll that saw the intent):
        # a wait is ``awaiting`` (a slow-but-alive adopter is never reselected), a refusal
        # is a NON-retryable ``aborted`` (the coordinator names another adopter at once --
        # a refusing box must never look alive-and-progressing), any other preflight error
        # a retryable one; a started attempt publishes ``started`` below.
        if entry["abort"] == "wait":
            self._publish_awaiting(adoption, completed_step)
        elif isinstance(refusal, TriggerRefusal):
            self._publish_progress(adoption, "aborted", completed_step, abort_code=f"refused:{refusal.code}",
                                   retryable=False)
        elif refusal is not None:
            self._publish_progress(adoption, "aborted", completed_step, abort_code="preflight_error",
                                   retryable=not entry["fatal"])
        if prepared is not None:
            _context, _proof, keys, watermark, activation_at = prepared
            entry.update(keys=list(keys), watermark=int(watermark), activation_at=int(activation_at), completed_step=int(completed_step))
        self.lockstep.lead(CMD_ENTER, entry)
        agreed = self.lockstep.sync(not entry["abort"])
        if refusal is not None:
            raise refusal
        if entry["abort"] == "wait":
            return
        if not agreed:
            self._emit(
                "promotion_entry_REFUSED",
                slot=adoption.checkpoint_slot,
                pending=adoption.pending_digest[:16],
                reason="a rank is not ready (its promotion_follower_ERROR names the cause)",
            )
            return
        context, proof, keys, watermark, activation_at = prepared
        self._emit(
            "promotion_started",
            slot=adoption.checkpoint_slot,
            mode=adoption.mode,
            keys=len(keys),
            pending=adoption.pending_digest[:16],
            activation_at=activation_at,
            watermark=watermark,
        )
        self._torn = None
        self._attempt_keys = tuple(keys)
        self._publish_progress(adoption, "started", completed_step)
        result = self._lead_adoption(adoption, context, proof, keys, watermark, activation_at, completed_step)
        self._finish_then_raise_if_torn(adoption, result, watermark, completed_step)

    def _follow_adopt(self, adoption: PendingAdoption | None, completed_step: int) -> None:
        cmd, payload = self.lockstep.follow()
        if cmd != CMD_ENTER:
            raise PromotionIntegrityError(f"adopter follower expected CMD_ENTER, got {cmd}")
        ok = not payload.get("abort")
        keys = tuple(str(k) for k in (payload.get("keys") or ()))
        if ok:
            try:
                if adoption is None or adoption.pending_digest != str(payload.get("pending")):
                    raise PromotionIntegrityError("this rank does not hold the leader's pending adoption")
                if self.hooks.fleet_checkpoint_factory is None:
                    raise TriggerRefusal(
                        "checkpoint_slot_unavailable",
                        "no fleet-checkpoint factory on this rank",
                    )
                local_keys, _slots = self.local.block_roster(adoption.prior, adoption.checkpoint_slot)
                if tuple(local_keys) != keys:
                    raise PromotionIntegrityError(
                        f"block roster differs from rank 0 ({len(local_keys)} vs {len(keys)} keys)"
                    )
            except Exception as exc:  # noqa: BLE001 - voted down, never raised out of the handshake
                ok = False
                self._record_rank_error("promotion_follower_ERROR", exc, cmd=CMD_ENTER, phase="entry")
        if not self.lockstep.sync(ok):
            if payload.get("fatal"):
                # the leader's preparation hit a fatal (integrity) error and raises out of its
                # poll: this rank raises the same way, coordinated (Review round 1 #6)
                raise PromotionIntegrityError(f"leader fatal at adoption entry: {payload.get('abort')}")
            return  # unanimous verdict: nothing was led
        assert adoption is not None
        watermark = int(payload["watermark"])
        activation_at = int(payload["activation_at"])
        self._torn = None
        self._attempt_keys = tuple(keys)
        result = self._follow_adoption(adoption, keys, watermark, activation_at, completed_step)
        self._finish_then_raise_if_torn(adoption, result, watermark, completed_step)

    def _finish_then_raise_if_torn(self, adoption: PendingAdoption, result: PromotionResult, watermark: int, completed_step: int) -> None:
        """Finalize, then raise the agreed fatal verdict. A finalization failure (state save,
        directive write) can never MASK a verdict every rank already agreed on (Review round 2
        #3): it is recorded and folded into the same PromotionIntegrityError."""
        torn, self._torn = self._torn, None
        try:
            self._finish_adoption(adoption, result, watermark, completed_step)
        except Exception as exc:  # noqa: BLE001 - never hides an agreed fatal verdict
            if torn:
                self._record_rank_error("promotion_finish_ERROR", exc, phase="finish")
                raise PromotionIntegrityError((torn + f"; finalization also failed: {exc!r}")[:400]) from exc
            raise
        if torn:
            raise PromotionIntegrityError(torn)

    def _reconcile_catchup(self) -> None:
        """Every rank, after the attempt: report the receiver catch-up
        ``LocalAdoptionOps.unfreeze(catch_up=True)`` performed on the pre-CAS
        abort path (staged head copies, skipped keys whose bank is not at the
        head -- an unresolved CAS keeps the STAGE bump -- and pruned stash
        frames). Nothing on ACTIVE: the promotion keyframe at head + 1 is what
        the receiver follows there."""
        summary, self.local.last_catchup = dict(self.local.last_catchup or {}), {}
        if not summary:
            return
        self._emit(
            "promotion_reconcile_catchup",
            keys=int(summary.get("keys", 0)),
            staged=int(summary.get("staged", 0)),
            refused=int(summary.get("refused", 0)),
            skipped=list(summary.get("skipped") or [])[:8],
            rerooted=int(summary.get("rerooted", 0)),
            stash_pruned=int(summary.get("stash_pruned", 0)),
            every_rank=bool(summary.get("refused") or summary.get("skipped")),
        )

    # -- attempt journal + authoritative resolution (2026-09-23 slot-13 review P0) --
    def _journal_attempt(self, adoption: PendingAdoption, stage: str, digest: str, *, token: str,
                         activation_at: int, completed_step: int) -> None:
        """Leader: the durable attempt journal, written BEFORE each ambiguous RPC
        (``cas_sent``, ``activation_sent``) and at the CAS win (``committed``)."""
        if not self.lockstep.is_leader:
            return
        entry = dict(self.state.attempt or {})
        if str(entry.get("digest", "")) != str(digest):
            entry = {"activation_attempts": 0, "since_step": int(completed_step)}
        entry.update(
            digest=str(digest), slot=int(adoption.checkpoint_slot), revision=int(adoption.candidate.revision),
            stage=str(stage), new_term=int(adoption.new_term), activation_at=int(activation_at), token=str(token),
            from_intent=bool(adoption.from_intent),
        )
        self.state.attempt = entry
        # durable BEFORE the guarded RPC or not at all (raises JournalWriteError)
        self._persist_journal(strict=True)
        self._publish_progress(adoption, {"cas_sent": "proposed", "committed": "committed",
                                          "activation_sent": "installed"}.get(stage, stage), completed_step)

    def _intent_superseded(self, adoption: PendingAdoption) -> str:
        """Leader, pre-CAS (F4): the reason this intent-path attempt must not propose --
        the standing ``promotion_intent:slot=S`` head now carries a higher writer term,
        names another adopter, or was withdrawn -- or "" (proceed; an unreadable head
        never blocks: the relay's first-wins PENDING slot and the coordinator's rebind
        keep a late CAS safe, this guard only removes the race)."""
        if self.relay is None:
            return ""
        try:
            raw = self.relay.get_heads([intent_head_key(int(adoption.checkpoint_slot))]).get(
                intent_head_key(int(adoption.checkpoint_slot)))
            head = json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            return ""
        if not isinstance(head, Mapping):
            return ""
        mine = dict(adoption.intent or {})
        try:
            standing_term = int(head.get("writer_term", -1))
            my_term = int(mine.get("writer_term", -1))
            adopter = int(head.get("adopter_node", -1))
        except (TypeError, ValueError):
            return ""
        if str(head.get("mode", "")).strip().lower() == MODE_WITHDRAWN and standing_term >= my_term:
            return f"intent withdrawn at term {standing_term}"
        if standing_term > my_term:
            return f"intent moved to term {standing_term} (adopter {adopter}) above this attempt's {my_term}"
        if adopter != self.node_id and standing_term >= my_term:
            return f"intent names adopter {adopter} at term {standing_term}"
        return ""

    def _publish_awaiting(self, adoption: PendingAdoption, completed_step: int) -> None:
        """Leader: the ``awaiting`` progress head for an intent naming this box, once per
        (slot, candidate digest) per cadence poll (a wait keeps it fresh without spam)."""
        if not self.lockstep.is_leader or self.relay is None:
            return
        slot = int(adoption.checkpoint_slot)
        key = f"{adoption.pending_digest}:{int(completed_step) // max(1, int(self.config.poll_steps))}"
        if self._awaiting_published.get(slot) == key:
            return
        self._awaiting_published[slot] = key
        self._publish_progress(adoption, "awaiting", completed_step)

    def _publish_progress(self, adoption: PendingAdoption | Mapping, stage: str, completed_step: int, **extra) -> None:
        """Leader, best effort: the attempt-progress head the coordinator reads before
        reselecting a chosen adopter (a box still installing is never replaced).
        ``extra``: an abort's ``abort_code`` / ``retryable`` / ``attempts`` (F3)."""
        if not self.lockstep.is_leader or self.relay is None:
            return
        # A parse refusal has no valid candidate digest; its intent still binds
        # the progress verdict to the named adopter and writer term.
        slot = int(adoption["checkpoint_slot"]) if isinstance(adoption, Mapping) else int(adoption.checkpoint_slot)
        term = int(adoption["writer_term"]) if isinstance(adoption, Mapping) else int(adoption.new_term)
        pending = str(adoption.get("pending_digest") or "") if isinstance(adoption, Mapping) else str(adoption.pending_digest)
        record = {
            "schema": PROGRESS_SCHEMA, "node": int(self.node_id), "slot": slot,
            "pending": pending, "writer_term": term, "stage": str(stage),
            "step": int(completed_step), "attempt": str(self._attempt_token or ""),
            **{k: v for k, v in extra.items() if v is not None},
        }
        try:
            self.relay.put_head(progress_head_key(slot), record)
        except Exception as exc:  # noqa: BLE001 - advisory for the coordinator
            self._emit("promotion_progress_ERROR", slot=slot, error=repr(exc)[:160])

    def _authority_verdict(self, digest: str) -> str:
        """The executor's ``assignment_status`` hook (leader): the AUTHORITY's view of
        an ambiguous activation -- active | pending | abandoned | unknown. A digest
        that was active and already replaced is ``unknown`` here (never a role flip
        onto a map that moved on); the next poll resolves it against the map."""
        try:
            record = self.relay.resolve(str(digest), requested_by=f"node{self.node_id}")
        except Exception as exc:  # noqa: BLE001 - no answer is never a verdict
            self._emit("promotion_attempt_resolution_UNAVAILABLE", pending=str(digest)[:16], error=repr(exc)[:200])
            return "unknown"
        status = str(record.get("status", ""))
        self._emit("promotion_attempt_resolution", pending=str(digest)[:16], status=status, phase="activation")
        return {"active": "active", "pending": "pending", "burned": "abandoned"}.get(status, "unknown")

    @staticmethod
    def _grpc_code_name(exc: BaseException | None) -> str:
        codes = getattr(exc, "code", None)
        if not callable(codes):
            return ""
        try:
            code = codes()
        except Exception:  # noqa: BLE001
            return ""
        return str(getattr(code, "name", code) or "")

    def _resolve_refused_cas(self, adoption: PendingAdoption, hooks) -> dict | None:
        """Leader, inline: a proposal RPC that failed with a TYPED authority refusal
        (FAILED_PRECONDITION / INVALID_ARGUMENT -- status preserved through mirrors)
        is resolved at the authority, digest-specifically: ``absent`` (this refusal
        is the only proposal of the digest in flight from this box: proven not
        landed), ``pending`` (the standing PENDING is someone else's record, e.g.
        the coordinator's; this box never persisted heads or requested activation)
        or ``burned`` -> known outcome, pre-commit semantics. An absent proposal
        refused for a superseded parent retries as ``assignment_base_changed``;
        invalid/burned proposals stay terminal (``cas_refused``). Anything else (UNKNOWN from an old
        mirror, a timeout, an unreachable authority, an ACTIVE digest) -> None: the
        attempt is retained and resolved at the next poll."""
        exc = getattr(hooks, "cas_error", None)
        if self._grpc_code_name(exc) not in ("FAILED_PRECONDITION", "INVALID_ARGUMENT"):
            return None
        digest = str(getattr(hooks, "proposed_digest", "") or adoption.pending_digest)
        try:
            record = self.relay.resolve(digest, requested_by=f"node{self.node_id}")
        except Exception as err:  # noqa: BLE001 - unresolved: retained
            self._emit("promotion_attempt_resolution_UNAVAILABLE", pending=digest[:16], error=repr(err)[:200])
            return None
        status = str(record.get("status", ""))
        self._emit("promotion_attempt_resolution", pending=digest[:16], status=status, phase="cas_refused",
                   refusal=self._grpc_code_name(exc), detail=str(getattr(exc, "details", lambda: "")() if callable(getattr(exc, "details", None)) else "")[:200])
        if status == "absent":
            # The authority proves this digest never landed. Only parent refusals
            # may retry on a changed base; invalid evidence and burned replays stay
            # terminal even if another transition happened at the same time.
            detail = str(exc.details()) if callable(getattr(exc, "details", None)) else ""
            parent_refusal = detail.startswith(("assignment_genesis_revision:", "assignment_genesis_prev_mismatch"))
            active_digest = str(record.get("active_digest", ""))
            changed = active_digest and active_digest != str(adoption.candidate.prev_digest)
            code = "assignment_base_changed" if parent_refusal and changed else "cas_refused"
            return {"code": code, "status": status, "burn": False}
        if status == "pending" and str(record.get("pending_digest", "")) == digest:
            return {"code": "cas_refused", "status": status, "burn": False}
        if status == "burned":
            return {"code": "cas_refused", "status": status, "burn": True}
        return None

    def _retain_record(self, adoption: PendingAdoption, result: PromotionResult | None, hooks, *, token: str,
                       activation_at: int, completed_step: int) -> dict | None:
        """Leader: the attempt every rank RETAINS after this result, or None."""
        mutated = bool(getattr(getattr(self.local, "installer", None), "last_commit_may_have_mutated", False))
        base = {
            "digest": str(adoption.pending_digest), "slot": int(adoption.checkpoint_slot),
            "revision": int(adoption.candidate.revision), "token": str(token), "new_term": int(adoption.new_term),
            "activation_at": int(activation_at), "since_step": int(completed_step),
            "record_json": json.dumps(adoption.candidate.to_json_dict(), sort_keys=True),
            "finality_stale": bool(getattr(hooks, "finality_stale", False)),
            "installed": mutated, "typed_refusal": bool(self._grpc_code_name(getattr(hooks, "cas_error", None))),
            # the escrow rows this attempt asked to pin, bound to its digest: released
            # (digest-bound) when the attempt is re-run or abandoned before any burn
            "escrow": [[str(k), str(d)] for k, d in list(getattr(hooks, "_escrowed_bound", []) or [])],
        }
        if result is None:
            # an exception escaped after the proposal was sent: the outcome is unknown
            if not getattr(hooks, "cas_attempted", False):
                return None
            stage = str((self.state.attempt or {}).get("stage") or "cas_sent")
            return dict(base, stage=stage)
        if result.phase == PromotionPhase.UNRESOLVED and result.abort_code == "post_cas_exception":
            return dict(base, stage=str((self.state.attempt or {}).get("stage") or "cas_sent"))
        if result.phase == PromotionPhase.UNRESOLVED:
            return dict(base, stage="activation_sent", installed=True)
        if result.phase == PromotionPhase.FAILED_POST_COMMIT and result.abort_code != "role_flip_failure":
            # resources stay held (the executor's contract) until the map moves past the
            # attempt or the authority burns/withdraws it -- then released by token
            return dict(base, stage="abandoned")
        if result.phase == PromotionPhase.ABORTED and result.abort_code == "cas_rpc_failed" and getattr(hooks, "cas_attempted", False):
            return dict(base, stage="cas_sent", installed=False)
        return None

    def _retry_directive_for(self, digest: str, slot: int, new_term: int, completed_step: int) -> dict:
        directive = {
            "schema": RETRY_SCHEMA, "against_digest": str(digest), "checkpoint_slot": int(slot),
            "term_floor": int(new_term) + 1, "node": int(self.node_id), "step": int(completed_step),
            "writer_term": int(new_term) + 1,
        }
        for rec in (self.state.attempt or {}, self._attempt or {}):
            if str(rec.get("digest", "")) == str(digest) and rec.get("finality_stale"):
                directive["reason"] = "finality_stale"
        return directive

    def _resolution_plan(self, snap: Mapping, active: OwnerAssignment | None, completed_step: int) -> dict | None:
        """Leader: the verdict for the retained attempt (None = nothing retained).

        Facts first (an ACTIVE record is an authority decision even when served by a
        lagging mirror, which only ever shows the authority's past): our digest ACTIVE
        -> landed; an ACTIVE at or beyond our revision that is not ours -> the map
        moved past the attempt (it can never activate). Otherwise the AUTHORITY's
        digest-specific answer decides; no answer -> wait, nothing destructive, no
        new attempt."""
        att = self._attempt
        journal = dict(self.state.attempt or {})
        if att is None and not journal:
            return None
        rec = att if att is not None else journal
        digest = str(rec.get("digest", ""))
        stage = str(rec.get("stage", ""))
        revision = int(rec.get("revision", -1))
        slot = int(rec.get("slot", -1))
        new_term = int(rec.get("new_term", 0))
        in_memory = att is not None
        plan = {"action": "resolve", "digest": digest, "slot": slot, "in_memory": in_memory, "stage": stage,
                "cleanup": "none", "burn": False, "directive": None, "record_json": ""}
        # (an ACTIVE naming the attempt is NOT taken from the snapshot: a partitioned
        # mirror serves its cached ACTIVE -- only the authority's answer below may flip
        # the roles; round 3 P0-1)
        if active is not None and assignment_digest(active) != digest and int(active.revision) >= revision >= 0:
            return dict(plan, verdict="release" if in_memory else "clear", cleanup="moved", burn=True, why="map_moved")
        typed = bool(rec.get("typed_refusal"))
        try:
            answer = self.relay.resolve(digest, requested_by=f"node{self.node_id}")
            if str(answer.get("status", "")) == "absent" and stage == "cas_sent" and not typed:
                # an UNKNOWN proposal outcome the authority never held: made FINAL now --
                # tombstoned together with this box's retry directive (one authority
                # transaction), so a late/in-flight proposal of it loses the CAS and the
                # coordinator names a higher-term adopter
                answer = self.relay.resolve(
                    digest, abandon=self._retry_directive_for(digest, slot, new_term, completed_step),
                    requested_by=f"node{self.node_id}",
                )
        except Exception as exc:  # noqa: BLE001 - unresolved: retained, nothing destructive
            self._wait(f"attempt_unresolved:{digest[:16]}:authority_unavailable", stage=stage, error=repr(exc)[:200])
            return {"action": "none"}
        status = str(answer.get("status", ""))
        self._emit("promotion_attempt_resolution", pending=digest[:16], status=status, stage=stage,
                   tombstoned=bool(answer.get("tombstoned")), in_memory=in_memory, phase="poll")
        if status == "active":
            record_json = str(rec.get("record_json") or "")
            return dict(plan, verdict="landed" if (in_memory and record_json) else "failed_after_activation",
                        record_json=record_json, why="authority_active")
        if status == "superseded_active":
            return dict(plan, verdict="release" if in_memory else "clear", cleanup="moved", why="authority_superseded")
        if (status == "absent" and answer.get("tombstoned")) or (status == "burned" and answer.get("abandoned")):
            # THIS resolution made the attempt final (tombstoned / withdrawn with the
            # retry directive in the same authority transaction): it can never land
            return dict(plan, verdict="release" if in_memory else "clear",
                        cleanup="precommit" if stage == "cas_sent" else "moved", burn=True,
                        directive=self._retry_directive_for(digest, slot, new_term, completed_step),
                        why="authority_abandoned")
        if status == "burned" and answer.get("tombstoned"):
            return dict(plan, verdict="release" if in_memory else "clear", cleanup="precommit", burn=True,
                        directive=self._retry_directive_for(digest, slot, new_term, completed_step),
                        why="authority_absent_tombstoned")
        if status == "burned":
            return dict(plan, verdict="release" if in_memory else "clear",
                        cleanup="precommit" if stage == "cas_sent" else "moved", burn=True,
                        directive=self._retry_directive_for(digest, slot, new_term, completed_step)
                        if rec.get("finality_stale") else None, why="authority_burned")
        if status == "absent":
            if stage == "cas_sent":
                # a typed refusal proved this box's only proposal of the digest never
                # landed (an untyped outcome would have been tombstoned above)
                return dict(plan, verdict="release" if in_memory else "clear", cleanup="precommit", why="authority_absent")
            self._wait(f"attempt_unresolved:{digest[:16]}:absent_after_{stage}", stage=stage)
            return {"action": "none"}
        if status != "pending":
            self._wait(f"attempt_unresolved:{digest[:16]}:{status or 'no_status'}", stage=stage)
            return {"action": "none"}
        # the digest is the standing PENDING
        if stage == "cas_sent":
            # heads never persisted, activation never requested by this box: the attempt
            # is re-run from scratch on the record path (the STAGE bump is reverted)
            return dict(plan, verdict="release" if in_memory else "clear", cleanup="precommit", why="pending_rerun")
        if stage == "abandoned":
            # a post-commit failure this box already published the retry directive
            # for (it never requested activation): the coordinator supersedes the
            # PENDING with a higher-term adopter or withdraws it -- both burn it at the
            # authority, which releases this box (status burned / the map moves). The
            # wait is BOUNDED (round 2 P1): past activation_retry_limit polls the box
            # withdraws the (never-activated) PENDING itself, conditionally.
            polls = int(rec.get("abandoned_polls", 0)) + 1
            rec["abandoned_polls"] = polls
            if self.state.attempt:
                # durable: a relaunched box keeps counting toward the bound (round 3 P1-6)
                self.state.attempt = dict(self.state.attempt, abandoned_polls=polls)
                self._persist_journal(strict=False)
            if polls < int(self.config.activation_retry_limit):
                self._wait(f"attempt_awaiting_supersede:{digest[:16]}", slot=slot, polls=polls)
                return {"action": "none"}
        if stage == "activation_sent" and in_memory:
            try:
                activation_at = int(rec.get("activation_at", 0))
                if rec.get("finality_stale"):
                    # The coordinator can replace the certificate while this exact
                    # PENDING remains fenced. Its intent binds the new boundary to
                    # this digest; another attempt's slot head cannot move it.
                    raw = self.relay.get_heads([intent_head_key(slot)]).get(intent_head_key(slot))
                    intent = json.loads(raw) if raw else {}
                    if (str(intent.get("pending_digest", "")) == digest
                            and int(intent.get("adopter_node", -1)) == int(self.node_id)):
                        activation_at = max(activation_at, int(intent.get("requested_step", 0)))
                if activation_at > int(completed_step):
                    self._wait(f"attempt_finality_boundary:{digest[:16]}", at_step=activation_at)
                    return {"action": "none"}
                self.relay.assignment.activate(digest, activation_at)
                self._emit("promotion_attempt_activation_retried", pending=digest[:16], ok=True)
                return dict(plan, verdict="landed", record_json=str(rec.get("record_json") or ""), why="activation_retry")
            except Exception as exc:  # noqa: BLE001 - counted below
                count = int(rec.get("activation_attempts", 0)) + 1
                rec["activation_attempts"] = count
                rec["finality_stale"] = bool(rec.get("finality_stale") or _stale_finality_refusal(exc))
                journal_entry = dict(self.state.attempt or {})
                if journal_entry:
                    journal_entry["activation_attempts"] = count
                    journal_entry["finality_stale"] = rec["finality_stale"]
                    self.state.attempt = journal_entry
                    self._persist_journal(strict=False)
                self._emit("promotion_activation_ERROR", pending=digest[:16], error=repr(exc)[:300], attempt=count,
                           limit=int(self.config.activation_retry_limit), phase="resolution")
                if count < int(self.config.activation_retry_limit):
                    self._wait(f"attempt_activation_retry:{digest[:16]}", attempts=count)
                    return {"action": "none"}
        # conditional abandonment AT THE AUTHORITY: withdraw iff still PENDING (a late
        # activation can never land afterwards; one that won the race is reported)
        directive = self._retry_directive_for(digest, slot, new_term, completed_step)
        if rec.get("finality_stale"):
            self.state.attempt = dict(self.state.attempt or {}, finality_stale=True)
            self._persist_journal(strict=True)
            directive["reason"] = "finality_stale"
            self._emit("promotion_finality_refresh_exhausted", slot=slot, pending=digest[:16],
                       limit=int(self.config.activation_retry_limit), retryable=True)
        try:
            answer = self.relay.resolve(digest, abandon=directive, requested_by=f"node{self.node_id}")
        except Exception as exc:  # noqa: BLE001 - retried at the next poll
            self._wait(f"attempt_abandon_unavailable:{digest[:16]}", error=repr(exc)[:200])
            return {"action": "none"}
        status = str(answer.get("status", ""))
        self._emit("promotion_attempt_abandoned_at_authority", pending=digest[:16], status=status,
                   abandoned=bool(answer.get("abandoned")), stage=stage)
        if status == "active":
            record_json = str(rec.get("record_json") or "")
            return dict(plan, verdict="landed" if (in_memory and record_json) else "clear", record_json=record_json,
                        why="abandon_raced_activation")
        if status == "burned":
            try:
                self.relay.spread_resolution(digest, requested_by=f"node{self.node_id}")
            except Exception:  # noqa: BLE001 - mirrors follow at their next resolution/pull
                pass
            return dict(plan, verdict="release" if in_memory else "clear", cleanup="moved", burn=True,
                        directive=directive, why="abandoned")
        self._wait(f"attempt_abandon_unresolved:{digest[:16]}:{status}", stage=stage)
        return {"action": "none"}

    def _record_failed_active(self, digest: str, slot: int, new_term: int, completed_step: int) -> None:
        """Leader: an ACTIVE digest this box failed after. The fence (never install /
        acknowledge it here) and the retry head naming it become DURABLE in the journal
        in ONE write, replacing the attempt entry; the obligation leaves the journal
        only once the relay acknowledged the head (_republish_retry_directives)."""
        self.failed_active[str(digest)] = int(slot)
        self.state.demoted_slots.add(int(slot))
        if not self.lockstep.is_leader:
            return
        directive = self._retry_directive_for(digest, slot, new_term, completed_step)
        self.obligations[str(digest)] = dict(directive)
        self.state.retry_directives[str(digest)] = dict(directive)
        self.state.attempt = {}
        self._persist_journal(strict=False)
        self._save_state()

    def _undo_install(self, att: Mapping) -> dict:
        """Demote the owner rows a never-activated install bound on THIS rank."""
        keys = [str(k) for k in (att.get("keys") or ())]
        owned = set(self.owned_expert_ids())
        mine = [k for k in keys if self.local.resolve_key(k)[1] in owned]
        if not mine:
            return {"experts": 0}
        return dict(self.local.demote(mine))

    def _apply_resolution(self, plan: Mapping, completed_step: int) -> None:
        """EVERY rank: apply the leader's verdict for the retained attempt."""
        verdict = str(plan.get("verdict", ""))
        digest = str(plan.get("digest", ""))
        att = self._attempt if self._attempt is not None and str(self._attempt.get("digest", "")) == digest else None
        if verdict == "landed" and plan.get("in_memory"):
            record = OwnerAssignment.from_json_dict(json.loads(str(plan["record_json"])))
            adoption = att.get("adoption") if att is not None else None
            keys = tuple(str(k) for k in ((att or {}).get("keys") or ()))
            self._attempt_token = str((att or {}).get("token", ""))
            error: BaseException | None = None
            if self.lockstep.is_leader:
                try:
                    self._on_active(adoption, record, keys, completed_step, lead=True)
                except Exception as exc:  # noqa: BLE001 - reach the vote first
                    error = exc
            else:
                cmd, payload = self.lockstep.follow()
                try:
                    if cmd != CMD_ACTIVE or adoption is None:
                        raise PromotionIntegrityError(f"resolved activation: expected CMD_ACTIVE with the retained attempt (cmd {cmd})")
                    _leader_composer = payload.get("leader_composer")
                    self._on_active(adoption, record, keys, completed_step, lead=False, warm=payload.get("warm") or {},
                                    keyframe_specs=payload.get("keyframe_specs") or [], warm_source=str(payload.get("warm_source") or ""),
                                    leader_composer=None if _leader_composer is None else int(_leader_composer))
                except Exception as exc:  # noqa: BLE001 - reach the vote first
                    error = exc
            all_ok, none_ok = _vote(self.lockstep, error is None)
            if not all_ok:
                if error is not None:
                    self._record_rank_error("promotion_resolution_ERROR", error, phase="landed")
                # the relay names this box the owner: a partial flip is a torn box --
                # coordinated shutdown, the relaunch re-derives the roles from the relay
                raise PromotionIntegrityError(
                    f"resolved activation of {digest[:16]}: role flip failed on {'every rank' if none_ok else 'some ranks'}"
                )
            self.state.adopted_slots.add(int(plan.get("slot", -1)))
            self.state.abort_streak = {}
            self.last_result = PromotionResult(phase=PromotionPhase.ACTIVE, assignment_digest=digest)
            self._attempt = None
            self.state.attempt = {}
            self._persist_journal(strict=False)
            self._save_state()
            self._emit("promotion_result", slot=int(plan.get("slot", -1)), phase=PromotionPhase.ACTIVE.value, abort_code="",
                       abort_detail="", digest=digest[:16], attempts=0, resolved=str(plan.get("why", "")))
            return
        if verdict == "failed_after_activation":
            # the authority ACTIVATED this box's attempt but the box holds none of its
            # local state (a crash/relaunch between the activation and the role flip, or
            # a flip that tore): never acknowledged as an owner -- the retry directive
            # naming the ACTIVE digest tells the coordinator the new owner failed after
            # activation (owner recovery: fence/retire the block, adopt elsewhere), and
            # this box never re-acquires the block
            slot = int(plan.get("slot", -1))
            self.state.demoted_slots.add(slot)
            self._attempt = None
            self._record_failed_active(digest, slot, int((self.state.attempt or {}).get("new_term", 0)), completed_step)
            self._save_state()
            self._emit("promotion_attempt_FAILED_AFTER_ACTIVATION", pending=digest[:16], slot=slot,
                       why=str(plan.get("why", "")), every_rank=True)
            if self.lockstep.is_leader:
                self._republish_retry_directives()
            return
        ok = True
        if verdict == "release" and plan.get("in_memory"):
            try:
                if att is None:
                    raise PromotionIntegrityError(f"this rank holds no retained attempt {digest[:16]}")
                token = str(att.get("token", ""))
                if str(plan.get("cleanup")) == "precommit":
                    # never installed: revert the STAGE bump, catch the receiver up
                    self.local.discard()
                    self.local.unfreeze(catch_up=True)
                else:
                    if att.get("installed"):
                        summary = self._undo_install(att)
                        self._emit("promotion_attempt_install_undone", pending=digest[:16], every_rank=True, **summary)
                    self.local.unfreeze()
                self.checkpoint_lock.release(token)
            except Exception as exc:  # noqa: BLE001 - voted: a partial release is fatal for the box
                ok = False
                self._record_rank_error("promotion_resolution_ERROR", exc, phase="release")
            if self.lockstep.world_size > 1:
                ok = self.lockstep.sync(ok)
            if not ok:
                raise PromotionIntegrityError(f"release of the resolved attempt {digest[:16]} failed on this box")
        if plan.get("burn"):
            self.state.burned_digests.add(digest)
        escrow_rows = list((att or {}).get("escrow") or (self.state.attempt or {}).get("escrow") or [])
        self._attempt = None
        self.local.head_frames = {}
        directive = plan.get("directive")
        if self.lockstep.is_leader:
            if str(plan.get("cleanup")) == "precommit" and escrow_rows and self.relay is not None:
                # the attempt never activated and is re-run or abandoned: its pins go --
                # each bound to ITS digest (a contender's rows under the same key stay)
                release = getattr(self.relay.surface, "release_escrow_bound", None)
                for key, bound in escrow_rows:
                    try:
                        if release is not None:
                            release(str(key), str(bound))
                    except Exception as exc:  # noqa: BLE001 - a leaked pin is GC'd with the digest's burn
                        self._emit("promotion_attempt_escrow_release_ERROR", key=str(key), error=repr(exc)[:160])
            if isinstance(directive, Mapping):
                self.state.retry_directives[str(directive["against_digest"])] = dict(directive)
                if self.directive_path is not None:
                    try:
                        self.directive_path.write_text(json.dumps(
                            {k: directive[k] for k in ("against_digest", "checkpoint_slot", "term_floor", "node", "step")},
                            sort_keys=True, indent=1))
                    except OSError:
                        pass
                self._save_state()   # the directive is recorded BEFORE the journal goes
            self.state.attempt = {}
            self._persist_journal(strict=False)
        self._save_state()
        self._emit("promotion_attempt_resolved", pending=digest[:16], verdict=verdict, why=str(plan.get("why", "")),
                   cleanup=str(plan.get("cleanup", "")), burned=bool(plan.get("burn")), directive=bool(directive),
                   every_rank=True)
        if isinstance(directive, Mapping) and self.lockstep.is_leader:
            self._republish_retry_directives()

    def _finish_adoption(self, adoption: PendingAdoption, result: PromotionResult, watermark: int, completed_step: int) -> None:
        self.last_result = result
        if result.phase == PromotionPhase.ABORTED and result.abort_code in ("cas_lost", "assignment_base_changed"):
            # A stale ACTIVE snapshot must not cause immediate expensive retries.
            # A new parent bypasses the wait; the cadence bound also permits a
            # retry if the winner was withdrawn without advancing ACTIVE.
            self._contention_parents[int(adoption.checkpoint_slot)] = (
                assignment_digest(adoption.prior), int(completed_step) + int(self.config.poll_steps))
        self.state.restart_watermark = max(self.state.restart_watermark, watermark)
        self._reconcile_catchup()
        verdict, self._streak_verdict_pending = self._streak_verdict_pending, None
        retain, self._done_retain = getattr(self, "_done_retain", None), None
        burn, self._done_burn = bool(getattr(self, "_done_burn", False)), False
        if retain:
            # every rank keeps the SAME attempt (the leader's token/stage) with its OWN
            # knowledge of whether its install may have mutated owner banks
            mutated = bool(getattr(getattr(self.local, "installer", None), "last_commit_may_have_mutated", False))
            self._attempt = dict(retain, adoption=adoption, keys=list(self._attempt_keys or ()),
                                 installed=bool(retain.get("installed")) or mutated)
            if self.lockstep.is_leader:
                self.state.attempt = dict(self.state.attempt or {}, **{k: v for k, v in retain.items() if k != "record_json"},
                                          record_json=str(retain.get("record_json") or ""))
                self._persist_journal(strict=False)
            self._emit("promotion_attempt_retained", pending=adoption.pending_digest[:16], stage=str(retain.get("stage")),
                       installed=bool(self._attempt["installed"]), attempt=str(retain.get("token", ""))[:40], every_rank=True)
        else:
            self._attempt = None
            if self.lockstep.is_leader and self.state.attempt:
                if result.phase == PromotionPhase.FAILED_POST_COMMIT and result.abort_code == "role_flip_failure":
                    # the relay ACTIVATED the attempt and the box tore: a failed ACTIVE --
                    # fenced here and its directive durable until the relay acknowledges it
                    self._record_failed_active(adoption.pending_digest, adoption.checkpoint_slot,
                                               int(adoption.new_term), completed_step)
                else:
                    self.state.attempt = {}
                    self._persist_journal(strict=False)
        if burn:
            self.state.burned_digests.add(adoption.pending_digest)
        if result.phase == PromotionPhase.ACTIVE:
            self.state.adopted_slots.add(adoption.checkpoint_slot)
            self.state.abort_streak = {}
        elif result.phase == PromotionPhase.UNRESOLVED:
            # the local install completed; the relay activation outcome is UNKNOWN:
            # fences/lock/staging stay, no burn, no directive -- resolved at the
            # authority at the next poll (landed -> the role flip completes)
            self.state.abort_streak = {}
        elif result.phase == PromotionPhase.FAILED_POST_COMMIT:
            self.state.burned_digests.add(adoption.pending_digest)
            self.state.abort_streak = {}
            self.last_retry = result.retry
            if result.retry is not None and self.lockstep.is_leader:
                self._write_retry_directive(result.retry, completed_step)
        elif result.phase == PromotionPhase.ABORTED and verdict is not None:
            # the leader's verdict (carried in DONE): every rank keeps the same streak
            self.state.abort_streak = {k: verdict[k] for k in ("digest", "count", "codes")} if int(verdict.get("count", 0)) > 0 else {}
        self._save_state()
        self._emit(
            "promotion_result",
            slot=adoption.checkpoint_slot,
            phase=result.phase.value,
            abort_code=result.abort_code,
            abort_detail=str(result.abort_detail)[:200],
            digest=str(result.assignment_digest)[:16],
            attempts=int((verdict or {}).get("count", 0)) if result.phase == PromotionPhase.ABORTED else 0,
        )
        stage = {
            PromotionPhase.ACTIVE: "active", PromotionPhase.UNRESOLVED: "unresolved",
            PromotionPhase.FAILED_POST_COMMIT: "failed_post_commit",
        }.get(result.phase, "aborted")
        abandon = bool(result.phase == PromotionPhase.ABORTED and verdict is not None and verdict.get("abandon"))
        code = str(result.abort_code or "")
        retryable = bool(stage == "aborted" and not abandon and code in RETRYABLE_ABORT_CODES)
        if self.lockstep.is_leader:
            extra = {}
            if stage == "unresolved" and (self._attempt or {}).get("finality_stale"):
                extra = {"abort_code": "finality_stale", "retryable": True}
            if stage == "aborted":
                extra = {"abort_code": code, "retryable": retryable,
                         "attempts": int((verdict or {}).get("count", 0))}
            self._publish_progress(adoption, stage, completed_step, **extra)
        if retryable and adoption.from_intent:
            # F3: retry at the NEXT step (urgent light check), not at the next cadence poll;
            # bounded per candidate digest (RETRY_WAKE_LIMIT), then the cadence takes over
            self._retry_armed = str(adoption.pending_digest)
        if abandon:
            self._abandon(adoption, verdict, completed_step)

    def _streak_verdict(self, adoption: PendingAdoption, result: PromotionResult | None) -> dict:
        """The abort streak ``result`` leaves for the pending digest and whether
        the retry bound is reached (pure; the leader computes it and DONE
        carries it so every rank applies the same verdict even after a
        relaunch, where only rank 0 reloads the persisted streak)."""
        digest = adoption.pending_digest
        streak = dict(self.state.abort_streak or {})
        same = str(streak.get("digest", "")) == digest
        count = int(streak.get("count", 0) or 0) if same else 0
        codes = [str(c) for c in (streak.get("codes") or [])] if same else []
        if (
            result is None
            or result.phase != PromotionPhase.ABORTED
            or str(result.abort_code or "") in RETRY_BOUND_EXEMPT_CODES
        ):
            return {"digest": digest, "count": 0, "codes": [], "abandon": False}
        count += 1
        codes = (codes + [str(result.abort_code or "aborted")])[-8:]
        limit = int(self.config.abort_retry_limit)
        return {"digest": digest, "count": count, "codes": codes, "abandon": bool(limit > 0 and count >= limit)}

    def _abandon(self, adoption: PendingAdoption, verdict: Mapping, completed_step: int) -> None:
        """The retry bound: burn the digest on every rank, publish the SAME
        higher-term retry directive a post-commit failure publishes (rank 0:
        local file + ``promotion_retry:slot=S`` head) so the coordinator
        names ANOTHER adopter, and never retry this digest here. Survivors
        that see the directive treat the PENDING as gone (``_dispatch``)."""
        retry = HigherTermRetry(
            against_digest=adoption.pending_digest,
            checkpoint_slot=int(adoption.checkpoint_slot),
            term_floor=int(adoption.new_term) + 1,
        )
        # ONE state write carries the burn AND the outstanding directive: a crash
        # between them would reload a burned attempt with nothing to republish
        # (Review round 2 #4). Publication follows the write.
        self.state.burned_digests.add(adoption.pending_digest)
        self.state.abort_streak = {}
        self.last_retry = retry
        self.local.head_frames = {}   # this box never retries the digest: nothing to catch up
        head = self._record_retry_directive(retry, completed_step) if self.lockstep.is_leader else None
        self._save_state()
        self._emit(
            "promotion_abandoned",
            slot=adoption.checkpoint_slot,
            pending=adoption.pending_digest[:16],
            attempts=int(verdict.get("count", 0)),
            codes=list(verdict.get("codes") or []),
            limit=int(self.config.abort_retry_limit),
            term_floor=int(retry.term_floor),
            from_intent=bool(adoption.from_intent),
            step=int(completed_step),
            every_rank=True,
        )
        if head is not None:
            self._emit("promotion_retry_directive", **{k: head[k] for k in ("against_digest", "checkpoint_slot", "term_floor", "node", "step")})
            self._republish_retry_directives()

    def _lead_adoption(self, adoption, context, proof, keys, watermark, activation_at, completed_step) -> PromotionResult:
        lock = self.checkpoint_lock
        local = self.local
        lockstep = self.lockstep
        relay = self.relay
        site = self
        # the ATTEMPT identity (2026-09-23 review P0): every rank acquires the checkpoint
        # lock under this token, and every cleanup of the attempt is scoped to it
        token = f"{self.node_id}:{adoption.pending_digest[:12]}:{uuid.uuid4().hex[:8]}"
        self._attempt_token = token

        def agreed(cmd: int, op):
            """Leader-side local op followed by rank agreement: the leader's
            own failure still reaches the sync (followers never hang), a
            follower failure raises LockstepRankError (pre-CAS abort)."""
            error = None
            value = None
            try:
                value = op()
            except Exception as exc:  # noqa: BLE001 - reported through the sync, then re-raised
                error = exc
            if not lockstep.sync(error is None):
                if error is not None:
                    raise error
                raise LockstepRankError(f"a follower rank failed lockstep command {cmd}")
            if error is not None:
                raise error
            return value

        def freeze_slots(_slots):
            lockstep.lead(CMD_FREEZE, {"keys": list(keys), "token": token})

            def _freeze_with_headroom():
                _require_gpu_headroom()      # every rank votes its own GPU (pre-CAS)
                local.freeze(keys)

            agreed(CMD_FREEZE, _freeze_with_headroom)
            # RECONCILE (2026-09-12): with the keys frozen on every rank (no new frame
            # enters any rank's receiver for them), every rank converges its resident
            # bank to the relay head per key -- a rank behind the head fetches and
            # installs it, a rank ahead / forked is a torn box. Without it a per-rank
            # skew for a dead owner's keys is permanent and VERIFY_BANK fails forever.
            site._reconcile_lead(keys)
            site._publish_progress(adoption, "reconciled", completed_step)
            # Box-wide bank agreement (2026-09-11 n16): the machine checks only rank 0's
            # tuple against the canonical floor, but each follower's STAGE compares the
            # target against ITS resident version and raises when that rank installed
            # one more version before its freeze. After the reconcile a divergence here
            # is unexpected (a frame landed between the two steps): abort with a named
            # reason, the next poll retries.
            digest = bank_digest(local, keys)
            lockstep.lead(CMD_VERIFY_BANK, {"digest": digest})
            if not lockstep.sync(True):
                raise LockstepRankError("resident bank versions diverged across ranks after freeze+reconcile")

        def unfreeze_slots():
            lockstep.lead(CMD_UNFREEZE, {"token": token})
            error = None
            try:
                local.unfreeze(catch_up=True)
            except Exception as exc:  # noqa: BLE001 - cleanup: voted, logged, never hidden
                error = exc
            if not lockstep.sync(error is None):
                # recorded in the shared tracker (never raised: the checkpoint lock release that
                # follows in release_fences must still run); DONE carries the verdict to every rank
                site._record_rank_error("promotion_cleanup_ERROR", error or RuntimeError("a rank failed to unfreeze"), cmd=CMD_UNFREEZE)
                cleanup_failed.append("unfreeze: " + (f"leader {error!r}"[:160] if error is not None else "a rank failed to unfreeze"))

        def bank_states():
            return local.bank_states(keys, bind=lambda expert_id, term: site._bind_observation(adoption, expert_id, term))

        def relay_catalog():
            return site._relay_catalog(adoption, keys)

        def peer_attestations():
            return site._wait_attestations(adoption, keys)

        def stage_block(selections):
            rows = [
                {
                    "key": s.key,
                    "checksum": s.checksum,
                    "target_base": int(s.target_base),
                    "target_scale": int(s.target_scale),
                }
                for s in selections
            ]
            lockstep.lead(
                CMD_STAGE,
                {"rows": rows, "new_term": int(adoption.new_term), "watermark": int(watermark), "source_step": int(completed_step)},
            )
            def _stage():
                bundle = local.stage(rows, new_term=adoption.new_term, watermark=watermark, source_step=completed_step)
                site._last_head_reset = getattr(bundle, "head_reset", None)  # before the vote: residue is reported even when a peer fails
                return bundle

            bundle = agreed(CMD_STAGE, _stage)
            site._publish_progress(adoption, "staged", completed_step)
            return bundle

        def keyframe_payload(spec) -> bytes:
            artifact = local.bridge.encode_promotion_keyframe(spec)
            site._encoded_keyframes[spec.key] = artifact
            site._keyframe_specs[spec.key] = {
                "key": str(spec.key), "logical_slot": int(spec.logical_slot), "base_from": int(spec.base_from),
                "target_base": int(spec.target_base), "target_scale": int(spec.target_scale), "checksum": str(spec.checksum),
                "writer_term": int(spec.writer_term), "source_composer": int(spec.source_composer),
                "source_step": int(spec.source_step), "restart_watermark": int(spec.restart_watermark),
                "master_digest": str(spec.master_digest),
            }
            return artifact.to_bytes()

        installer = _LockstepInstaller(local, lockstep, keys, activation_at, on_torn=lambda msg: setattr(site, "_torn", msg))
        hooks = _TriggerHooks(
            surface=relay.surface,
            assignment_client=relay.assignment,
            installer=installer,
            bank_states=bank_states,
            relay_catalog=relay_catalog,
            peer_attestations=peer_attestations,
            stage_block=stage_block,
            keyframe_payload=keyframe_payload,
            freeze_slots=freeze_slots,
            unfreeze_slots=unfreeze_slots,
            acquire_checkpoint_lock=lambda: lock.acquire("adoption", token=token),
            release_checkpoint_lock=lambda: lock.release(token),
            escrow_quorum=int(self.config.escrow_quorum),
            # Record path: the standing PENDING is the relay fence and every
            # relay must serve it. Intent path: no record stands until OUR
            # CAS — step 1 is the reachability probe; the fence spreads
            # right after the proposal wins (_TriggerHooks).
            pending_digest="" if adoption.from_intent else adoption.pending_digest,
        )
        hooks.from_intent = bool(adoption.from_intent)
        hooks.evidence_builder = lambda candidate: site._put_adoption_evidence(adoption, candidate, hooks)
        # the attempt journal (leader, durable BEFORE each ambiguous RPC) and the
        # authority's digest-specific verdict for an ambiguous activation reply
        hooks.journal = lambda stage, digest: site._journal_attempt(
            adoption, stage, digest, token=token, activation_at=activation_at, completed_step=completed_step)
        hooks.assignment_status = site._authority_verdict
        hooks.progress = lambda stage: site._publish_progress(adoption, stage, completed_step)
        if adoption.from_intent:
            hooks.pre_cas_guard = lambda: site._intent_superseded(adoption)
        def activation_error(exc):
            hooks.finality_stale = bool(getattr(hooks, "finality_stale", False) or _stale_finality_refusal(exc))
            site._emit("promotion_activation_ERROR", slot=adoption.checkpoint_slot,
                       pending=adoption.pending_digest[:16], error=repr(exc)[:300], attempt=token)
            if hooks.finality_stale:
                site.state.attempt = dict(site.state.attempt or {}, finality_stale=True)
                site._persist_journal(strict=True)
                site._publish_progress(adoption, "awaiting_finality_refresh", completed_step,
                                       abort_code="finality_stale", retryable=True)
        hooks.on_activation_error = activation_error
        self._encoded_keyframes: dict[str, Any] = {}
        self._keyframe_specs: dict[str, dict] = {}
        self._last_head_reset = None
        self._reconcile_heads = None
        self.local.reconcile_installed = []
        self.local.last_catchup = {}
        self._streak_verdict_pending = None
        result: PromotionResult | None = None
        hooks.cleanup_failed = cleanup_failed = []   # the shared tracker (see _TriggerHooks)
        done_burn: list = []                          # a resolved refusal of a burned digest

        def pre_commit_cleanup():
            """Discard the staging AND release the fences, each attempted regardless of the
            other's outcome (Review round 1 #7: a failed DISCARD vote used to skip the
            coordinated UNFREEZE and left every rank frozen with the checkpoint lock held).
            The hooks record every failure in the shared tracker; a failure on any rank is
            fatal for the box: DONE carries it and every rank raises after DONE."""
            hooks.discard_staging()
            hooks.release_fences()

        def lead_active(record):
            """Post-CAS role flip: every rank flips, then votes. Any failure (on every rank
            or on some) becomes an explicit shared FAILED_POST_COMMIT result with a
            HigherTermRetry (burned digest, directive for the coordinator) carried to
            every rank by DONE, then every rank raises after DONE: the flip's levers may
            be partially moved, so the box shuts down coordinated and re-derives its
            roles from the relay on relaunch."""
            error = None
            try:
                self._on_active(adoption, record, keys, completed_step, lead=True)
            except Exception as exc:  # noqa: BLE001 - reach the vote first
                error = exc
            all_ok, none_ok = _vote(lockstep, error is None)
            if all_ok:
                return
            detail = ("every rank" if none_ok else "some ranks") + " failed the role flip" + (f" (leader: {error!r})" if error is not None else "")
            site._torn = "adoption role flip: " + detail
            raise _RoleFlipFailure(detail)

        try:
            try:
                result = run_promotion(
                    context,
                    proof,
                    hooks,
                    activation_step=int(adoption.activation_step),
                    nonce=f"trigger-{self.node_id}-{adoption.pending_digest[:12]}",
                    on_active=lead_active,
                )
                if result.abort_code == "intent_superseded" and result.phase != PromotionPhase.ABORTED:
                    # the guard aborted from inside a pre-CAS hook: the executor already
                    # discarded the staging and released the fences (pre-commit semantics)
                    result = dataclasses.replace(result, phase=PromotionPhase.ABORTED)
                if result.abort_code == "cas_rpc_failed" and not hooks.cas_attempted:
                    # The evidence head (or its verification) -- or the durable attempt
                    # journal -- failed BEFORE any proposal RPC: the CAS outcome is known
                    # (none), so pre-commit cleanup applies instead of the executor's
                    # "re-query before cleanup" stance.
                    pre_commit_cleanup()
                    result = PromotionResult(
                        phase=PromotionPhase.ABORTED,
                        abort_code="journal_failed" if hooks.journal_error else "evidence_failed",
                        abort_detail=str(result.abort_detail)[:300],
                    )
                elif result.abort_code == "cas_rpc_failed":
                    # The proposal RPC failed: the outcome is resolved at the AUTHORITY
                    # (digest-specific), never from a string match or a possibly stale
                    # mirror read (2026-09-23 review, hunk 4 replaced). Only a TYPED
                    # refusal is resolved inline; anything else is retained and resolved
                    # at the next poll (with an absent digest tombstoned first).
                    verdict = site._resolve_refused_cas(adoption, hooks)
                    if verdict is not None:
                        pre_commit_cleanup()
                        result = PromotionResult(
                            phase=PromotionPhase.ABORTED,
                            abort_code=verdict["code"],
                            abort_detail=str(result.abort_detail)[:240] + f" [authority: {verdict['status']}]",
                        )
                        done_burn.append(bool(verdict.get("burn")))
            except _RoleFlipFailure as exc:
                # The map moved and the flip failed on this box: the explicit shared
                # post-commit result (same shape as the executor's activation_failure):
                # burned digest + HigherTermRetry so the coordinator adopts elsewhere.
                result = PromotionResult(
                    phase=PromotionPhase.FAILED_POST_COMMIT,
                    assignment_digest=adoption.pending_digest,
                    abort_code="role_flip_failure",
                    abort_detail=str(exc)[:300],
                    retry=HigherTermRetry(
                        against_digest=adoption.pending_digest,
                        checkpoint_slot=int(adoption.checkpoint_slot),
                        term_floor=int(adoption.new_term) + 1,
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                if hooks.cas_attempted:
                    # Post-CAS exceptions are converted by the executor itself; anything
                    # escaping here is unexpected. The outcome is UNKNOWN: keep every
                    # resource, RETAIN the attempt on every rank (DONE carries it) and let
                    # the authority resolve it at the next poll -- never a silent raise
                    # that leaves the ranks with different attempt state.
                    site._record_rank_error("promotion_post_cas_ERROR", exc, phase="post_cas")
                    result = PromotionResult(
                        phase=PromotionPhase.UNRESOLVED,
                        assignment_digest=adoption.pending_digest,
                        abort_code="post_cas_exception",
                        abort_detail=repr(exc)[:300],
                    )
                    return result
                # A pre-CAS hook failed outright (relay RPC error, escrow
                # refusal, staging exception): pre-commit semantics — the
                # staging is discarded, fences released, old map untouched.
                pre_commit_cleanup()
                self._emit_abort_residue()
                # rank 0's own hook failure, durable with its traceback (the
                # result row carries repr(exc) only)
                site._record_rank_error("promotion_hook_ERROR", exc, phase="pre_cas")
                if isinstance(exc, BankTornError):
                    abort_code = "bank_torn"
                elif isinstance(exc, ReconcilePendingError):
                    abort_code = "reconcile_pending"
                elif isinstance(exc, ReconcileError):
                    abort_code = "reconcile_error"
                elif isinstance(exc, LockstepRankError):
                    abort_code = "rank_error"
                else:
                    abort_code = "hook_error"
                result = PromotionResult(
                    phase=PromotionPhase.ABORTED,
                    abort_code=abort_code,
                    abort_detail=repr(exc)[:300],
                )
            if cleanup_failed and not site._torn:
                # every cleanup path (executor-driven or ours) reports through the tracker: a
                # failure anywhere leaves frozen keys / a held lock possible -> coordinated shutdown
                for line in cleanup_failed:
                    site._record_rank_error("promotion_cleanup_ERROR", RuntimeError(line), phase="cleanup")
                site._torn = "pre-commit cleanup failed on this box: " + "; ".join(cleanup_failed)[:300]
            return result
        finally:
            done = {"phase": result.phase.value if result is not None else "error", "cleanup_failed": list(cleanup_failed)}
            if result is not None:
                done.update(
                    abort_code=str(result.abort_code or ""),
                    abort_detail=str(result.abort_detail or "")[:300],
                    assignment_digest=str(result.assignment_digest or ""),
                    retry=(
                        {"against_digest": result.retry.against_digest, "checkpoint_slot": int(result.retry.checkpoint_slot), "term_floor": int(result.retry.term_floor)}
                        if result.retry is not None else None
                    ),
                )
            done["burn"] = bool(done_burn and done_burn[-1])
            # the RETAINED attempt (outcome unresolved, or a post-commit failure whose
            # resources stay held): every rank keeps the same token/stage (DONE carries it)
            done["retain"] = site._retain_record(adoption, result, hooks, token=token, activation_at=activation_at,
                                                 completed_step=completed_step)
            site._done_retain, site._done_burn = done["retain"], done["burn"]
            # the abort retry bound: ONE verdict (rank 0's streak) applied on every rank
            try:
                self._streak_verdict_pending = self._streak_verdict(adoption, result)
            except Exception as exc:  # noqa: BLE001 - never blocks DONE
                self._record_rank_error("promotion_trigger_ERROR", exc, phase="streak")
                self._streak_verdict_pending = None
            done["streak"] = dict(self._streak_verdict_pending or {})
            lockstep.lead(CMD_DONE, done)

    def _follow_adoption(self, adoption, keys, watermark, activation_at, completed_step) -> PromotionResult:
        local = self.local
        phase = PromotionPhase.ABORTED
        abort_code = "follower"
        failed: list[str] = []  # this rank's handler failures, in order
        torn: list[str] = []  # post-CAS votes that failed: raised after DONE (coordinated)
        local_code = ""  # a named abort this rank itself raised (bank_torn): reported over follower_error
        local.reconcile_installed = []
        local.last_catchup = {}
        fenced_token = ""   # the lock token THIS rank acquired for the attempt ('' = none)
        self._done_retain, self._done_burn = None, False

        def attempt(cmd: int, op) -> bool:
            """Run a handler; a failure is recorded durably from THIS rank and voted
            down through sync(), never raised out of the loop: the command sequence
            stays symmetric on every rank (2026-09-11 n16)."""
            try:
                op()
                return True
            except Exception as exc:  # noqa: BLE001 - reported, the vote decides
                failed.append(f"cmd{cmd}:{type(exc).__name__}: {str(exc)[:200]}")
                self._record_rank_error("promotion_follower_ERROR", exc, cmd=int(cmd))
                return False

        while True:
            cmd, payload = self.lockstep.follow()
            if cmd == CMD_FREEZE:
                def _freeze():
                    nonlocal fenced_token
                    # b131: a genuinely full (or unprobeable) GPU votes the
                    # attempt down before any lock or CAS
                    _require_gpu_headroom()
                    wanted = str(payload.get("token") or "")
                    self._attempt_token = wanted
                    got = self.checkpoint_lock.acquire("adoption", token=wanted or None)
                    if not got:
                        # another attempt owns this rank's lock: this rank owns nothing of the
                        # attempt and must never unfreeze/release on its behalf (review P0)
                        raise PromotionIntegrityError(
                            f"checkpoint lock held by another attempt ({self.checkpoint_lock.holder})"
                        )
                    fenced_token = got
                    local.freeze(payload["keys"])

                self.lockstep.sync(attempt(cmd, _freeze))
            elif cmd == CMD_RECONCILE:
                # two votes, symmetric with the leader: (every rank reconciled, no rank torn)
                if payload.get("abort"):
                    # the leader could not read the relay heads: nothing runs here, the
                    # leader aborts reconcile_error after the votes
                    self.lockstep.sync(False)
                    self.lockstep.sync(True)
                    self.lockstep.sync(True)
                else:
                    ok = False
                    torn_here = False
                    pending_here = False
                    try:
                        self._reconcile_rank(keys, payload.get("authority") or {}, budget_s=float(payload.get("budget_s") or 0.0))
                        ok = True
                    except BankTornError as exc:
                        torn_here = True
                        failed.append(f"cmd{cmd}:bank_torn: {str(exc)[:200]}")
                        self._record_rank_error("promotion_reconcile_ERROR", exc, cmd=int(cmd), keys=list(exc.keys), rows=list(exc.rows)[:8])
                    except ReconcilePendingError as exc:
                        pending_here = True
                        failed.append(f"cmd{cmd}:reconcile_pending: {str(exc)[:200]}")
                        self._emit("promotion_reconcile_pending", cmd=int(cmd), detail=str(exc)[:200], every_rank=True)
                    except Exception as exc:  # noqa: BLE001 - voted down, recorded durably
                        failed.append(f"cmd{cmd}:{type(exc).__name__}: {str(exc)[:200]}")
                        self._record_rank_error("promotion_follower_ERROR", exc, cmd=int(cmd))
                    self.lockstep.sync(ok)
                    self.lockstep.sync(not torn_here)
                    self.lockstep.sync(not pending_here)
                    if torn_here:
                        local_code = "bank_torn"
            elif cmd == CMD_VERIFY_BANK:
                def _verify():
                    if bank_digest(local, keys) != str(payload.get("digest")):
                        raise RuntimeError("resident bank (base, scale, checksum, term) differs from rank 0 after freeze+reconcile")

                self.lockstep.sync(attempt(cmd, _verify))
            elif cmd == CMD_STAGE:
                def _stage():
                    bundle = local.stage(
                        payload["rows"],
                        new_term=int(payload["new_term"]),
                        watermark=int(payload["watermark"]),
                        source_step=int(payload["source_step"]),
                    )
                    self._last_head_reset = getattr(bundle, "head_reset", None)

                self.lockstep.sync(attempt(cmd, _stage))
            elif cmd == CMD_INSTALL:
                # post-CAS: a rank that already failed must not install a partial block;
                # disagreement is a torn box and is raised on EVERY rank (coordinated)
                ok = (not failed) and attempt(
                    cmd, lambda: local.install(payload["keys"], completed_step=int(payload["completed_step"]))
                )
                all_ok, none_ok = _vote(self.lockstep, ok)
                mutated = bool(getattr(local.installer, "last_commit_may_have_mutated", False))
                none_mutated = self.lockstep.sync(not mutated)
                if not all_ok and not none_mutated:
                    # post-CAS failure after SOME rank entered the mutating commit: the box may be
                    # torn. Recorded now, raised after DONE (coordinated shutdown) so the command
                    # stream stays symmetric; the leader raises on the same votes.
                    torn.append(f"install failed after owner banks may have changed (this rank ok={ok} mutated={mutated}, failures={failed[:3]})")
            elif cmd == CMD_ACTIVE:
                def _active():
                    record = OwnerAssignment.from_json_dict(json.loads(payload["record_json"]))
                    _leader_composer = payload.get("leader_composer")
                    self._on_active(adoption, record, keys, completed_step, lead=False, warm=payload.get("warm") or {},
                                    keyframe_specs=payload.get("keyframe_specs") or [], warm_source=str(payload.get("warm_source") or ""),
                                    leader_composer=None if _leader_composer is None else int(_leader_composer))

                ok = (not failed) and attempt(cmd, _active)
                all_ok, none_ok = _vote(self.lockstep, ok)
                if not all_ok:
                    torn.append(f"role flip failed on {'every rank' if none_ok else 'some ranks'} (this rank ok={ok}, failures={failed[:3]})")
            elif cmd == CMD_DISCARD:
                # the vote reaches the leader's shared tracker; the verdict comes back in DONE
                # (a rank never decides the cleanup outcome on its own, Review round 2 #1)
                self.lockstep.sync(attempt(cmd, local.discard))
            elif cmd == CMD_UNFREEZE:
                if fenced_token:
                    ok = attempt(cmd, lambda: local.unfreeze(catch_up=True))
                    self.checkpoint_lock.release(fenced_token)
                    fenced_token = ""
                else:
                    ok = True   # never fenced here: nothing of this attempt to lift
                    self._emit("promotion_cleanup_skipped_not_owner", cmd=int(cmd), attempt=str(payload.get("token", ""))[:40])
                self.lockstep.sync(ok)
            elif cmd == CMD_DONE:
                phase = PromotionPhase(payload.get("phase", "aborted")) if payload.get("phase") in {p.value for p in PromotionPhase} else PromotionPhase.ABORTED
                if phase == PromotionPhase.ACTIVE and (failed or torn):
                    torn.append(f"leader reports ACTIVE but this rank failed: {failed[:3]}")
                if payload.get("cleanup_failed"):
                    # the leader's verdict: the box is not provably clean (frozen keys / a held
                    # checkpoint lock may remain) -> every rank raises after DONE (coordinated)
                    torn.append("pre-commit cleanup failed: " + "; ".join(payload.get("cleanup_failed") or [])[:300])
                if phase != PromotionPhase.ACTIVE:
                    self._emit_abort_residue()
                box_code = str(payload.get("abort_code") or "")
                if phase == PromotionPhase.ACTIVE:
                    abort_code = ""
                elif box_code in ("bank_torn", "reconcile_error", "reconcile_pending"):
                    # the RECONCILE verdict is the box's, on every rank (this rank's own failure,
                    # torn or retryable, is in the detail below) -- Review round 1 #5
                    abort_code = box_code
                else:
                    abort_code = local_code or ("follower_error" if failed else (box_code or "follower"))
                streak = payload.get("streak")
                self._streak_verdict_pending = dict(streak) if isinstance(streak, dict) and streak.get("digest") else None
                retry_doc = payload.get("retry")
                leader_retry = (
                    HigherTermRetry(against_digest=str(retry_doc["against_digest"]), checkpoint_slot=int(retry_doc["checkpoint_slot"]), term_floor=int(retry_doc["term_floor"]))
                    if isinstance(retry_doc, dict) else None
                )
                leader_detail = str(payload.get("abort_detail") or "")
                leader_digest = str(payload.get("assignment_digest") or "")
                self._done_retain = dict(payload["retain"]) if isinstance(payload.get("retain"), dict) else None
                self._done_burn = bool(payload.get("burn"))
                break
        if torn:
            self._torn = "adoption " + "; ".join(torn)[:400]
        # the leader's full post-commit result reaches every rank (retry directive included)
        detail = "; ".join(failed)[:300] if failed else leader_detail
        return PromotionResult(phase=phase, assignment_digest=leader_digest, abort_code=abort_code, abort_detail=detail, retry=leader_retry)
    def _bind_observation(self, adoption: PendingAdoption, expert_id: int, observed_term: int) -> tuple[str, int]:
        """Map an observed writer term to the machine's (digest, term) binding.

        Bound to the PRIOR when the observation carries the prior's term
        for the slot. Higher-term retry (the prior is a PENDING that failed
        AFTER its CAS and never became a writer: no state was ever
        published under its burned term): an observation at the ACTIVE
        record's term is the same content the failed attempt saw, so it
        binds to the prior too. Anything else is reported as observed
        (an unbound / foreign-term row) and the machine refuses it."""
        slot = int(expert_id) % int(adoption.prior.owner_modulus)
        prior_term = int(adoption.prior.term_of(slot))
        if int(observed_term) == prior_term:
            return adoption.prior_digest, prior_term
        if adoption.prior.is_retired(adoption.checkpoint_slot) and int(observed_term) < prior_term:
            # A RETIRED block has no holder: its retire revision advanced the
            # term purely as a zombie fence and nothing was ever written under
            # it, so content observed at any lower term is the block's last
            # published state — bound to the prior.
            return adoption.prior_digest, prior_term
        # The record the prior chained onto: the burned PENDING's own parent for
        # a chained retry (the ACTIVE retirement, whose fence term nothing was
        # ever written under either), else the installed ACTIVE record.
        base = adoption.chain_base if adoption.chain_base is not None else self._active
        if base is None:
            # Identity era: the standing map IS the implicit identity record.
            from mesh.runtime.owner_assignment import identity_assignment

            base = identity_assignment(
                run_id=str(adoption.prior.run_id),
                generation=str(adoption.prior.generation),
                owner_modulus=int(adoption.prior.owner_modulus),
                node_span=int(adoption.prior.node_span),
            )
        if assignment_digest(base) != adoption.prior_digest and int(adoption.prior.revision) > int(base.revision):
            base_term = int(base.term_of(slot))
            if int(observed_term) == base_term:
                return adoption.prior_digest, prior_term
            if base.is_retired(adoption.checkpoint_slot) and int(observed_term) < base_term:
                return adoption.prior_digest, prior_term
        return "", int(observed_term)

    # -- RECONCILE: every rank converges to the relay head per key --------------
    def _reconcile_authority(self, keys) -> dict:
        """Leader: the relay keyframe head store's head per key -- the dead
        owner's last publication, materialized from the durable patch bank
        when newer (RelayPromotionClient.list_keyframe_heads) -- as the JSON
        table the lockstep broadcasts. A key with no head is omitted (the
        machine's catalog coverage abort names it)."""
        heads = self.relay.list_keyframe_heads(list(keys))
        self._reconcile_heads = heads
        out: dict[str, dict] = {}
        for key in keys:
            item = heads.get(key)
            if item is None:
                continue
            base, scale, checksum, term = head_tuple_of(item)
            out[str(key)] = {
                "base": base,
                "scale": scale,
                "checksum": checksum,
                "term": term,
                "cid": str(getattr(item, "cid", "") or ""),
                "epoch": int(getattr(item, "membership_epoch", 0) or 0),
            }
        return out

    def _reconcile_lead(self, keys) -> None:
        """Leader side of CMD_RECONCILE (after FREEZE, before VERIFY_BANK):
        read the authority, broadcast it, reconcile rank 0's own bank, then
        two symmetric votes -- (every rank reconciled, no rank torn) -- so a
        torn rank aborts ``bank_torn`` and a retryable failure anywhere aborts
        ``reconcile_error`` (never ``rank_error``: the ranks did not diverge,
        one of them could not reach the head)."""
        lockstep = self.lockstep
        authority: dict = {}
        read_error: BaseException | None = None
        try:
            authority = self._reconcile_authority(keys)
        except Exception as exc:  # noqa: BLE001 - reported through the votes, then raised
            read_error = exc
        budget = float(self.config.reconcile_budget_effective)
        lockstep.lead(
            CMD_RECONCILE,
            {"authority": authority, "abort": "" if read_error is None else repr(read_error)[:200], "budget_s": budget},
        )
        if read_error is not None:
            lockstep.sync(False)
            lockstep.sync(True)
            lockstep.sync(True)   # the third (pending) vote: every path votes three times (Review round 4 #1)
            raise ReconcileError(f"relay heads unreadable for the reconcile: {read_error!r}"[:300]) from read_error
        ok = False
        torn: BankTornError | None = None
        error: BaseException | None = None
        try:
            self._reconcile_rank(keys, authority, budget_s=budget)
            ok = True
        except BankTornError as exc:
            torn = exc
            self._record_rank_error("promotion_reconcile_ERROR", exc, cmd=CMD_RECONCILE, keys=list(exc.keys), rows=list(exc.rows)[:8])
        except Exception as exc:  # noqa: BLE001 - reach the votes first; durable like a follower's
            error = exc
            self._record_rank_error("promotion_reconcile_ERROR", exc, cmd=CMD_RECONCILE, retryable=True)
        all_ok = lockstep.sync(ok)
        none_torn = lockstep.sync(torn is None)
        # third symmetric vote: "no rank is merely waiting for its receiver" -- a follower's
        # in-flight prepare must surface as the bound-exempt reconcile_pending, not reconcile_error
        self._follower_reconcile_pending = not lockstep.sync(not isinstance(error, ReconcilePendingError))
        if all_ok:
            return
        if not none_torn:
            detail = str(torn)[:200] if torn is not None else "a follower rank's promotion_reconcile_ERROR names the keys"
            raise BankTornError(
                "resident bank torn on this box: some rank cannot converge to the relay head (" + detail + ")",
                keys=list(torn.keys) if torn is not None else [],
                rows=list(torn.rows) if torn is not None else [],
            )
        if error is not None:
            if isinstance(error, ReconcilePendingError):
                raise error
            raise ReconcileError(f"reconcile failed on rank 0: {error!r}"[:300]) from error
        if getattr(self, "_follower_reconcile_pending", False):
            raise ReconcilePendingError("a follower rank has a prepare in flight for an adopted key; retry after its next receiver poll")
        raise ReconcileError("a follower rank failed the reconcile (its promotion_follower_ERROR names the cause)")

    def _reconcile_rank(self, keys, authority: Mapping, *, budget_s: float) -> dict:
        """THIS rank's convergence (every rank, inside the lockstep, keys
        frozen). Per key: ``reconcile_decision`` on the resident tuple vs the
        head -- ``at`` keeps (a lower observed term is noted), ``behind``
        fetches the head frame through this rank's relay client, checks it is
        the SAME head the leader listed, installs it (LocalAdoptionOps.
        install_head) and re-reads the bank, ``ahead`` / ``forked`` (or a
        post-install mismatch) is torn. Emits ``promotion_reconcile=`` on
        every rank; raises BankTornError (all torn keys listed) or
        ReconcileError (retryable)."""
        keys = tuple(str(k) for k in keys)
        report = {"keys": len(keys), "at": 0, "behind": 0, "installed": 0, "term_noted": 0, "missing": [], "rows": [],
                  "bookkeeping_errors": 0}
        torn_rows: list[dict] = []
        clock = time.monotonic
        deadline = clock() + float(budget_s) if float(budget_s) > 0 else None
        # No install for ANY adopted key may stay in flight on this rank: pending
        # receiver work for the keys is DISCARDED (superseded by the head, or re-served
        # by the relay later), the keys are frozen (nothing new enters the receiver) and
        # the reconcile queues nothing -- so the receiver holds no frame the STAGE bump
        # could strand, and a box that cannot poll its receiver (a start-line HOLD)
        # still converges (Review round 2 #3).
        report["pending_discarded"] = self.local.receiver_discard_pending(keys)
        failure: BaseException | None = None
        for wire_key in keys:
            head = authority.get(str(wire_key))
            if not isinstance(head, Mapping):
                report["missing"].append(str(wire_key))
                continue
            head_t = (int(head["base"]), int(head["scale"]), str(head["checksum"]), int(head.get("term", 0)))
            local = tuple(self.local.bank_tuples([wire_key])[str(wire_key)])
            decision = reconcile_decision(local, head_t)
            row = {"key": str(wire_key), "local": [int(local[0]), int(local[1]), str(local[2])[:16], int(local[3])],
                   "head": [head_t[0], head_t[1], head_t[2][:16], head_t[3]], "decision": decision}
            if decision == RECONCILE_AT:
                report["at"] += 1
                if int(local[3]) < head_t[3] and self.local.note_writer_term(wire_key, head_t[3]):
                    report["term_noted"] += 1
                    report["rows"].append(dict(row, decision="at:term_noted"))
                cached = self.local.head_frames.get(str(wire_key))
                if str(wire_key) in report["pending_discarded"] and (
                    cached is None or int(cached.manifest.new_version) != head_t[0] or str(cached.manifest.new_checksum) != head_t[2]
                ):
                    # the receiver's copy of THIS head was just discarded: keep the head frame so
                    # a pre-CAS abort can restore the receiver's copy (the bank is at the head;
                    # nothing installs). Best effort: a fetch failure only costs the catch-up.
                    try:
                        if self.relay is not None:
                            found = self.relay.fetch_head_frame(str(wire_key), timeout_s=(deadline - clock()) if deadline is not None else None)
                            if found is not None and head_tuple_of(found[0]) == head_t:
                                self.local.head_frames[str(wire_key)] = found[1]
                                row["catchup_frame"] = "fetched"
                                report["rows"].append(dict(row, decision="at:catchup_frame"))
                    except Exception as exc:  # noqa: BLE001
                        row["catchup_frame"] = f"unavailable: {type(exc).__name__}: {str(exc)[:80]}"
                        report["rows"].append(dict(row, decision="at:catchup_frame"))
                continue
            if decision in RECONCILE_TORN:
                torn_rows.append(row)
                report["rows"].append(row)
                continue
            # behind: fetch + install the head under ONE absolute deadline, then prove
            # convergence. A retryable failure here never hides a torn key found earlier
            # (or later): torn takes precedence in the verdict (Review round 1 #6).
            report["behind"] += 1
            try:
                remaining = (deadline - clock()) if deadline is not None else 60.0
                if remaining <= 0:
                    raise ReconcileError(f"reconcile budget {budget_s:.0f}s exhausted before {wire_key}")
                if self.relay is None:
                    raise ReconcileError(f"{wire_key}: this rank has no relay client to fetch the head frame")
                found = self.relay.fetch_head_frame(str(wire_key), timeout_s=remaining)
                if found is None:
                    raise ReconcileError(f"{wire_key}: the relay holds no frame for the head it listed")
                served, artifact = found
                served_t = head_tuple_of(served)
                if served_t != head_t:
                    raise ReconcileError(
                        f"{wire_key}: the head moved during the reconcile (listed {head_t[:2]}/{head_t[2][:16]}/t{head_t[3]}, "
                        f"fetched {served_t[:2]}/{served_t[2][:16]}/t{served_t[3]}); retry at the next poll"
                    )
                remaining = (deadline - clock()) if deadline is not None else 60.0
                if remaining <= 0:
                    raise ReconcileError(f"reconcile budget {budget_s:.0f}s exhausted after fetching {wire_key}: not installed")
                installed = self.local.install_head(str(wire_key), artifact, deadline=(deadline if deadline is not None else clock() + 60.0))
            except Exception as exc:  # noqa: BLE001 - recorded on the row; the verdict below decides
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                report["rows"].append(row)
                failure = exc
                break
            after = tuple(self.local.bank_tuples([wire_key])[str(wire_key)])
            verdict = reconcile_decision(after, head_t)
            row.update(installed=installed, after=[int(after[0]), int(after[1]), str(after[2])[:16], int(after[3])])
            if verdict != RECONCILE_AT:
                row["decision"] = f"behind:post_install_{verdict}"
                torn_rows.append(row)
            else:
                report["installed"] += 1
                if installed.get("term_noted"):
                    report["term_noted"] += 1
                if installed.get("bookkeeping_error"):
                    # committed in the bank, bookkeeping failed (install_head): installed, counted
                    report["bookkeeping_errors"] += 1
                    row["decision"] = "behind:installed_bookkeeping_error"
            report["rows"].append(row)
        # keys after a failure were not examined: they stay unlisted (the next attempt sees them)
        self._emit(
            "promotion_reconcile",
            keys=report["keys"],
            at=report["at"],
            behind=report["behind"],
            installed=report["installed"],
            term_noted=report["term_noted"],
            bookkeeping_errors=report["bookkeeping_errors"],
            torn=len(torn_rows),
            missing=report["missing"][:8],
            pending_discarded=report["pending_discarded"][:8],
            error=(f"{type(failure).__name__}: {str(failure)[:160]}" if failure is not None else ""),
            rows=report["rows"][:16],
            every_rank=bool(report["rows"] or report["missing"] or failure is not None),
        )
        if not torn_rows and failure is not None:
            if isinstance(failure, (ReconcileError, BankTornError)):
                raise failure
            raise ReconcileError(f"{type(failure).__name__}: {str(failure)[:200]}") from failure
        if not torn_rows and failure is None:
            self._last_reconcile_ok_step = int(getattr(self, "_service_step", 0) or 0) or None
        if torn_rows:
            raise BankTornError(
                "resident bank cannot converge to the relay head for "
                + ", ".join(f"{r['key']}({r['decision']}: local {r['local'][:2]} head {r['head'][:2]})" for r in torn_rows[:4])
                + (f"; also {type(failure).__name__}: {str(failure)[:120]}" if failure is not None else ""),
                keys=[r["key"] for r in torn_rows],
                rows=torn_rows,
            )
        return report

    def _relay_catalog(self, adoption: PendingAdoption, keys) -> list[CatalogEntry]:
        # The heads every rank just converged to (RECONCILE, same attempt, keys
        # frozen) ARE the relay high-water the machine compares against; a
        # second listing could only differ by a publication that landed in
        # between, which the next attempt sees anyway.
        heads, self._reconcile_heads = self._reconcile_heads, None
        if heads is None:
            heads = self.relay.list_keyframe_heads(list(keys))
        out = []
        for wire_key in keys:
            item = heads.get(wire_key)
            if item is None:
                # No relay head for the key: the machine's catalog coverage
                # abort names it (never synthesize a catalog row).
                continue
            _ri, expert_id = self.local.resolve_key(wire_key)
            digest, term = self._bind_observation(adoption, expert_id, int(getattr(item, "writer_term", 0)))
            out.append(
                CatalogEntry(
                    key=str(wire_key),
                    base_version=int(item.base_version),
                    scale_version=int(item.scale_version),
                    checksum=str(item.state_checksum),
                    cid=str(getattr(item, "cid", "")),
                    assignment_digest=digest,
                    writer_term=term,
                )
            )
        return out

    def _put_adoption_evidence(self, adoption: PendingAdoption, candidate: OwnerAssignment, hooks) -> None:
        """B12 evidence head BEFORE the CAS (intent path): the candidate's
        bank tuples, the relay catalog and the >= 2 prior-holder attestations
        the machine just verified, with the version/scale floors the staged
        targets ratify. Built + self-verified by the shared algebra, then
        persisted at ``adoption_evidence_key(slot)``; the authority
        re-verifies it against the proposal."""
        from mesh.runtime.promotion import (
            adoption_evidence_key,
            build_adoption_evidence,
        )

        bank = {b.key: (int(b.base_version), int(b.scale_version), str(b.checksum)) for b in getattr(hooks, "seen_bank", [])}
        catalog = {c.key: (int(c.base_version), int(c.scale_version), str(c.checksum)) for c in getattr(hooks, "seen_catalog", [])}
        attestations = {
            int(att.source_composer): {e.key: (int(e.base_version), int(e.scale_version), str(e.checksum)) for e in att.entries}
            for att in getattr(hooks, "seen_attestations", [])
        }
        runtimes = self.local.coordinator.runtimes
        n_experts = {int(getattr(rt, "n_experts", 0)) for rt in runtimes}
        if len(n_experts) != 1:
            raise PromotionIntegrityError(f"runtimes disagree on n_experts: {sorted(n_experts)}")
        version_floor = max(base for base, _s, _c in bank.values()) + 1
        scale_floor = max(scale for _b, scale, _c in bank.values())
        evidence = build_adoption_evidence(
            prior=adoption.prior,
            candidate=candidate,
            checkpoint_slot=int(adoption.checkpoint_slot),
            version_floor=int(version_floor),
            scale_floor=int(scale_floor),
            bank=bank,
            catalog=catalog,
            attestations=attestations,
            moe_layers=len(runtimes),
            n_experts=n_experts.pop(),
        )
        if not self.relay.put_head(adoption_evidence_key(int(adoption.checkpoint_slot)), evidence):
            raise PromotionError("adoption evidence head lost the term-monotonic write")
        self._emit(
            "promotion_evidence_published",
            slot=adoption.checkpoint_slot,
            keys=len(bank),
            attestors=sorted(attestations),
            version_floor=int(version_floor),
            scale_floor=int(scale_floor),
        )

    def _wait_attestations(self, adoption: PendingAdoption, keys) -> list[BankAttestation]:
        deadline = self.clock() + min(float(self.config.attest_wait_s), float(self.config.phase_budget_s))
        # Targeted reads: one head per prior-holder composer (never a full
        # head listing, which grows with every promoted expert key).
        wanted = [attest_head_key(adoption.checkpoint_slot, c) for c in sorted(adoption.prior.holders)]
        while True:
            heads = self.relay.get_heads(wanted)
            atts: list[BankAttestation] = []
            for key, value in heads.items():
                try:
                    rec = json.loads(value)
                except (TypeError, ValueError):
                    continue
                # An attestation is about the PRIOR state of the block under
                # the intended new term (not about one candidate digest):
                # the same attestation serves a retry on another adopter.
                if (
                    str(rec.get("schema")) != ATTEST_SCHEMA
                    or str(rec.get("prior_digest")) != adoption.prior_digest
                    or int(rec.get("writer_term", -1)) != int(adoption.new_term)
                ):
                    continue
                entries = []
                for wire_key, tup in dict(rec.get("entries") or {}).items():
                    try:
                        base, scale, checksum, term = tup
                    except (TypeError, ValueError):
                        continue
                    _ri, expert_id = self.local.resolve_key(wire_key)
                    digest, bound_term = self._bind_observation(adoption, expert_id, int(term))
                    entries.append(
                        CatalogEntry(
                            key=str(wire_key),
                            base_version=int(base),
                            scale_version=int(scale),
                            checksum=str(checksum),
                            assignment_digest=digest,
                            writer_term=bound_term,
                        )
                    )
                atts.append(BankAttestation(source_composer=int(rec.get("source_composer", -1)), entries=tuple(entries)))
            if len(atts) >= int(self.config.min_attestations) or self.clock() >= deadline:
                return atts
            self.sleep(2.0)

    def _warm_state_for(self, adoption: PendingAdoption, keys) -> tuple[dict, str]:
        """{wire_key: cid} of the WARM owner state this adoption applies after
        ACTIVE, and where it came from.

        * ``drained``: a planned handoff whose ``holder_drained`` head binds to
          THIS candidate's digest (the holder drained for exactly this attempt).
        * ``intent``: the coordinator carried a completed drain's ``warm_state``
          + ``warm_bank`` in the intent head of a FAILOVER-style adoption (the
          post-retirement fallback of a drained handoff: the holder was demoted
          at the retirement and cannot re-drain for the new candidate). The
          masters are valid only for keys whose content is still exactly what
          the holder drained -- the (base, scale, checksum) the exporting rank
          recorded -- so every key is checked against THIS rank's resident tuple
          after the install; a key that moved (a burned attempt's published
          keyframe, a fold nobody expected) stays cold and is reported.
        * nothing: cold rows (the documented failover fallback)."""
        if adoption.mode == MODE_HANDOFF and adoption.drained:
            return dict(adoption.drained.get("warm_state") or {}), "drained"
        carried = adoption.intent.get("warm_state") if isinstance(adoption.intent, Mapping) else None
        if not isinstance(carried, Mapping) or not carried:
            return {}, ""
        bank = adoption.intent.get("warm_bank")
        if not isinstance(bank, Mapping) or not bank:
            self._emit("promotion_warm_state_SKIPPED", reason="unverifiable",
                       detail="the intent carries warm_state without warm_bank (drain-time tuples): cold rows")
            return {}, ""
        try:
            resident = self.local.bank_tuples(keys)
        except Exception as exc:  # noqa: BLE001 - cold rows are the documented fallback
            self._emit("promotion_warm_state_SKIPPED", reason="bank_unreadable", error=repr(exc)[:160])
            return {}, ""
        usable: dict = {}
        stale: list = []
        for wire_key in keys:
            cid = carried.get(wire_key)
            expected = bank.get(wire_key)
            if not cid or not isinstance(expected, (list, tuple)) or len(expected) < 3:
                continue
            current = resident.get(wire_key)
            if current is None or str(current[2]) != str(expected[2]):
                stale.append(str(wire_key))
                continue
            usable[str(wire_key)] = str(cid)
        if stale:
            self._emit("promotion_warm_state_SKIPPED", reason="content_moved", keys=stale[:16], count=len(stale),
                       detail="resident content differs from the drain-time checksum: those rows stay cold")
        return usable, ("intent" if usable else "")

    def _rank_composer_id(self) -> int:
        """The composer id THIS RANK publishes under -- the roster-asserted
        identity of its own relay connection (production: the bridge's
        ``composer_id`` = logical composer base + rank). Falls back to
        ``composer_base + lockstep rank`` for a bridge without one."""
        cid = getattr(getattr(self.local, "bridge", None), "composer_id", None)
        if cid is None:
            return int(self.composer_base) + int(self.lockstep.rank)
        return int(cid)

    def _key_holder_composer(self, record: OwnerAssignment, wire_key: str) -> int:
        """The ONE composer the relay's per-key fence admits a keyframe for
        ``wire_key`` from (server._keyframe_put_fence: ``expert_id %
        owner_modulus`` -> ``record.holder_of``)."""
        _runtime_index, expert_id = self.local.resolve_key(str(wire_key))
        return int(record.holder_of(int(expert_id) % int(record.owner_modulus)))

    def _on_active(self, adoption: PendingAdoption, record: OwnerAssignment, keys, completed_step: int, *, lead: bool, warm: Mapping | None = None, keyframe_specs=None, warm_source: str = "", leader_composer: int | None = None) -> None:
        """Routing flips LAST, after every local role lever moved."""
        warm_cids: dict = {}
        my_composer = self._rank_composer_id()
        if lead:
            warm_cids, warm_source = self._warm_state_for(adoption, keys)
            leader_composer = my_composer
        specs = [dict(self._keyframe_specs.get(k) or {}) for k in keys if self._keyframe_specs.get(k)] if lead else list(keyframe_specs or [])
        if lead:
            self.lockstep.lead(
                CMD_ACTIVE,
                {"record_json": json.dumps(record.to_json_dict()), "warm": warm_cids, "keyframe_specs": specs, "warm_source": warm_source,
                 "leader_composer": int(my_composer)},
            )
        else:
            warm_cids = dict(warm or {})
        # I8: AFTER CMD_ACTIVE was led, so every rank is inside this role flip and a
        # failure here reaches the symmetric role-flip vote on every rank (never a leader
        # raising while its followers wait in lockstep.follow). The pre-CAS preflight
        # already refused a box whose owner wave does not fit; this re-check only catches
        # a disk that filled since (-> coordinated FAILED_POST_COMMIT + retry directive).
        self._install_owner_save_policy()

        def _publishes_here(wire_key: str) -> bool:
            # Per-KEY publication under the relay's holder fence (GPU drill D,
            # 2026-09-12): the relay admits the replacement keyframe for slot S
            # ONLY from the composer ``record.holder_of(S)`` names, and an
            # adopter box spans node_span composers (one per rank). The leader
            # used to publish every adopted key under ITS composer id, so the
            # keys of its sibling ranks' slots were refused ``not_key_holder``
            # forever (requeued endlessly on the adopter; survivors never
            # unfroze those experts). Each rank publishes the keys its OWN
            # composer holds and self-stages the rest (byte-identical content).
            # Ranks that share one composer id (span-1 replicas) defer to the
            # leader so a key is offered once; the relay dedups exact retries.
            holder = self._key_holder_composer(record, wire_key)
            spec_row = self._keyframe_specs.get(wire_key) if lead else next((r for r in specs if str(r.get("key")) == wire_key), None)
            declared = None if not spec_row else spec_row.get("source_composer")
            if declared is not None and int(declared) != int(holder):
                # the STAGED spec (promotion.py: candidate_base + lane) and the
                # ACTIVE record disagree on the slot's composer: the record is
                # what the relay fences by; say so once per key
                self._emit("promotion_keyframe_source_composer_mismatch", key=wire_key, spec=int(declared), holder=int(holder), every_rank=True)
            if int(holder) != int(my_composer):
                return False
            return bool(lead) or (leader_composer is not None and int(leader_composer) != int(my_composer))
        applied = 0
        if warm_cids and self.relay is not None:
            for wire_key in keys:
                cid = warm_cids.get(wire_key)
                if not cid:
                    continue
                try:
                    payload = self.relay.fetch_blob(str(cid))
                    self.local.apply_warm_state(wire_key, payload)
                    applied += 1
                except Exception as exc:  # noqa: BLE001 - cold rows are the documented fallback
                    self._emit("promotion_warm_state_SKIPPED", key=wire_key, error=repr(exc)[:160])
        self._flip_roles_to_owner(adoption, record)
        self.controller.set_owner_assignment(record)
        self._active = record
        self._chain[assignment_digest(record)] = record
        self.state.installed_revision = int(record.revision)
        self.holder_role = True
        # The executor keeps post-CAS fences by contract (the map moved);
        # on ACTIVE the block is OWNED here, so the local freeze lifts now
        # (stashed frames replay: zombie old-term frames die at the term
        # fence under the record just installed) and the checkpoint lock
        # releases — the next save includes the adopted slot.
        replayed = self.local.unfreeze()
        self.checkpoint_lock.release(self._attempt_token)
        self_staged = 0
        published = 0
        if lead:
            for wire_key in keys:
                artifact = self._encoded_keyframes.get(wire_key)
                if artifact is None:
                    continue
                if _publishes_here(str(wire_key)):
                    self.controller.publish_promotion_keyframe(artifact, completed_step=int(completed_step))
                    published += 1
                    continue
                # a sibling rank's slot: that rank publishes it under the holder's
                # composer id; this rank only follows its own bank (see below)
                try:
                    if self.local.stage_receiver(artifact) in ("staged", "rerooted"):
                        self_staged += 1
                except Exception as exc:  # noqa: BLE001 - reported, never fails the flip
                    self._emit("promotion_keyframe_self_stage_ERROR", key=str(wire_key), error=repr(exc)[:160], every_rank=True)
        else:
            # Followers encode the SAME promotion keyframe (the leader's spec, from
            # this rank's byte-identical adopted content). A key THIS rank's
            # composer holds is published from here (the relay's per-key fence
            # admits it from no other composer); every other key is self-staged
            # into the receiver: the receiver's tail moves to the promotion
            # target at once (a stale relay consolidation is refused without
            # invalidation) and its next poll applies the identical bytes -- the
            # follower's active bookkeeping follows the bank without waiting for the
            # relay to deliver the publication (Review round 1 #1). Self-staging is
            # best effort (a failure leaves only the delivery window); a publish
            # failure is the leader's failure too and propagates.
            from types import SimpleNamespace as _Spec

            for row in specs:
                wire_key = str(row.get("key"))
                mine = _publishes_here(wire_key)
                try:
                    artifact = self.local.bridge.encode_promotion_keyframe(_Spec(**row))
                except Exception as exc:  # noqa: BLE001 - reported; fatal only for a key this rank must publish
                    self._emit("promotion_keyframe_self_stage_ERROR", key=wire_key, error=repr(exc)[:160], every_rank=True)
                    if mine:
                        # this rank is the ONLY publisher of the key (the relay
                        # admits it from no other composer): losing it silently
                        # would leave the key's consumers without the keyframe
                        raise
                    continue
                if mine:
                    self.controller.publish_promotion_keyframe(artifact, completed_step=int(completed_step))
                    published += 1
                    continue
                try:
                    if self.local.stage_receiver(artifact) in ("staged", "rerooted"):
                        self_staged += 1
                except Exception as exc:  # noqa: BLE001 - reported, never fails the flip
                    self._emit("promotion_keyframe_self_stage_ERROR", key=wire_key, error=repr(exc)[:160], every_rank=True)
        self._emit(
            "promotion_role_flip",
            role="owner",
            slot=adoption.checkpoint_slot,
            revision=int(record.revision),
            warm_applied=applied,
            warm_source=str(warm_source),
            keys=len(keys),
            replayed=replayed,
            self_staged=self_staged,
            published=published,
            composer=int(my_composer),
        )

    def _flip_roles_to_owner(self, adoption: PendingAdoption, record: OwnerAssignment) -> None:
        if self.hooks.fleet_checkpoint_factory is not None and self.lockstep.is_leader:
            self._checkpoint_coordinator = self.hooks.fleet_checkpoint_factory(int(adoption.checkpoint_slot), record)
            self._checkpoint_coordinator_dirty = True
        if self.hooks.set_trunk_owner is not None:
            self.hooks.set_trunk_owner(True)
        if self.hooks.set_connection_weight is not None:
            self.hooks.set_connection_weight(1.0)
        if self.hooks.csrda_role_flip is not None:
            self.hooks.csrda_role_flip("owner")

    def _flip_roles_to_learner(self) -> None:
        if self.hooks.release_fleet_checkpoint is not None and self.lockstep.is_leader:
            self.hooks.release_fleet_checkpoint()
        self._checkpoint_coordinator = None
        self._checkpoint_coordinator_dirty = True
        if self.hooks.set_trunk_owner is not None:
            self.hooks.set_trunk_owner(False)
        if self.hooks.set_connection_weight is not None:
            self.hooks.set_connection_weight(0.0)
        if self.hooks.csrda_role_flip is not None:
            self.hooks.csrda_role_flip("learner")

    def _record_retry_directive(self, retry: HigherTermRetry, completed_step: int) -> dict:
        """Leader: the retry head for ``retry``, written to the local directive
        file and recorded as OUTSTANDING in the trigger state (NOT saved here:
        the caller saves it together with whatever burned the digest)."""
        directive = {
            "against_digest": retry.against_digest,
            "checkpoint_slot": int(retry.checkpoint_slot),
            "term_floor": int(retry.term_floor),
            "node": self.node_id,
            "step": int(completed_step),
        }
        if self.directive_path is not None:
            try:
                self.directive_path.write_text(json.dumps(directive, sort_keys=True, indent=1))
            except OSError:
                pass
        # The coordinator consumes the directive from the store: a term-monotonic
        # head per slot (term_floor strictly increases across failed attempts, so a
        # later failure overwrites). The head stays OUTSTANDING (persisted with the
        # burned digest) until the relay acknowledges it -- a relay hiccup or a
        # relaunch between the burn and the put must never leave the coordinator's
        # PENDING standing with no directive (Review round 1 #3).
        head = {"schema": RETRY_SCHEMA, "writer_term": int(retry.term_floor), **directive}
        self.state.retry_directives[str(retry.against_digest)] = head
        return head

    def _write_retry_directive(self, retry: HigherTermRetry, completed_step: int) -> None:
        """Post-commit failure path: record (state + local file), save, publish."""
        directive = {
            "against_digest": retry.against_digest,
            "checkpoint_slot": int(retry.checkpoint_slot),
            "term_floor": int(retry.term_floor),
            "node": self.node_id,
            "step": int(completed_step),
        }
        self._emit("promotion_retry_directive", **directive)
        if not self.lockstep.is_leader:
            return
        self._record_retry_directive(retry, completed_step)
        self._save_state()
        self._republish_retry_directives()

    def _publish_retry_head(self, head: Mapping) -> bool:
        """One put of a retry head. True when it is ACKNOWLEDGED: our record
        stands, or a record with a higher term_floor already stands for the
        slot (a later failure's directive supersedes ours by contract)."""
        key = retry_head_key(int(head["checkpoint_slot"]))
        if self.relay.put_head(key, head):
            return True
        standing = self.relay.get_heads([key]).get(key)
        try:
            standing_term = int(json.loads(standing).get("writer_term", -1)) if standing else -1
        except (TypeError, ValueError):
            standing_term = -1
        if standing_term > int(head["writer_term"]):
            self._emit("promotion_retry_head_SUPERSEDED", slot=int(head["checkpoint_slot"]), standing_term=standing_term)
            return True
        self._emit("promotion_retry_head_LOST", slot=int(head["checkpoint_slot"]))
        return False

    def _republish_retry_directives(self) -> None:
        """Leader, every poll: put every outstanding retry head until the relay
        acknowledges it (durable across relaunches through the trigger state)."""
        if not self.lockstep.is_leader or self.relay is None or not self.state.retry_directives:
            return
        acknowledged = []
        for digest, head in list(self.state.retry_directives.items()):
            try:
                if self._publish_retry_head(head):
                    acknowledged.append(digest)
            except Exception as exc:  # noqa: BLE001 - retried at the next poll; the local file + log line carry it
                self._emit("promotion_retry_head_ERROR", slot=int(head.get("checkpoint_slot", -1)), error=repr(exc)[:160])
        if acknowledged:
            for digest in acknowledged:
                self.state.retry_directives.pop(digest, None)
            if any(d in self.obligations for d in acknowledged):
                # the coordinator's recovery input is durable at the relay now
                for digest in acknowledged:
                    self.obligations.pop(digest, None)
                self._persist_journal(strict=False)
            self._save_state()
            self._emit("promotion_retry_directive_acknowledged", digests=[d[:16] for d in acknowledged],
                       outstanding=len(self.state.retry_directives))

    # -- holder path (planned handoff) --------------------------------------
    def _owner_full_enabled(self) -> bool:
        """Whether this trainer runs the owner-full control-variate merge: the
        ONLY configuration with fp32 owner masters + owner optimizer rows, i.e.
        the only one a block can be drained from (warm state) or adopted into
        (``rebind_owner_block`` refuses everything else). Under
        ``fleet_average`` every runtime's ``owner_expert_ids`` is EMPTY by
        construction, so a legitimate owner looks like a non-owner to every
        owner-state check (the v12 CPU soak's ``holder_not_owner`` on a live
        holder, 2026-09-12: the soak trainer ran without
        MESH_FEDERATED_RELORA_MERGE_RULE=owner_full_control_variate)."""
        runtimes = list(self.local.coordinator.runtimes)
        return bool(runtimes) and all(bool(getattr(r, "owner_full_enabled", True)) for r in runtimes)

    def _refuse_without_owner_full(self, what: str) -> None:
        if not self._owner_full_enabled():
            rules = sorted({str(getattr(getattr(r, "config", None), "merge_rule", "?")) for r in self.local.coordinator.runtimes})
            raise TriggerRefusal(
                "owner_full_disabled",
                f"{what} needs the owner-full control-variate merge (fp32 owner masters + optimizer rows); "
                f"this trainer runs merge_rule={rules} -- export MESH_FEDERATED_RELORA_MERGE_RULE=owner_full_control_variate",
            )

    def _own_block_keys(self, keys: Iterable[str]) -> list[str]:
        """The block keys THIS RANK's composer holds owner state for (its runtimes'
        ``owner_expert_ids``). An original holder is rank-split: each rank owns
        its own composer's slot of the block; an adopted block is replicated on
        every rank (the adoption rebinds every block expert on every rank)."""
        owned = set(self.owned_expert_ids())
        return [str(k) for k in keys if self.local.resolve_key(k)[1] in owned]

    def _owns_block(self, adoption: PendingAdoption) -> bool:
        """Whether THIS box still holds owner state for the block (its runtimes
        own the block's experts): only such a box can drain it. Rank-local by
        construction (rank 0 asks about its own composer); with node_span ==
        local ranks every rank of a live holder owns one slot of the block, so
        the leader's answer is the box's answer."""
        modulus = int(adoption.prior.owner_modulus)
        slots = set(adoption.block_slots)
        return any((int(e) % modulus) in slots for e in self.owned_expert_ids())

    def _holder(self, adoption: PendingAdoption | None, completed_step: int) -> None:
        if not self.lockstep.is_leader:
            self._follow_holder(adoption, completed_step)
            return
        assert adoption is not None
        entry: dict = {"pending": adoption.pending_digest, "slot": int(adoption.checkpoint_slot), "abort": "", "fatal": False}
        refusal: BaseException | None = None
        keys: tuple = ()
        locked = False
        try:
            if adoption.mode != MODE_HANDOFF:
                # Failover names THIS live node as dead: a coordinator error or
                # a partition. Refuse loudly (the machine will fence this node's
                # old term at activation; the survivor install then demotes).
                raise TriggerRefusal(
                    "failover_names_live_holder",
                    f"failover PENDING {adoption.pending_digest[:16]} declares node {self.node_id} dead "
                    "but it is alive and servicing the trigger",
                )
            # A trainer without owner-full masters has nothing to drain (and nothing an
            # adopter could apply): refuse by the CONFIGURATION, never as "not the owner"
            # (2026-09-12 v12 soak: every fleet_average owner refused holder_not_owner).
            self._refuse_without_owner_full(f"the handoff drain of block {adoption.checkpoint_slot}")
            if not self._owns_block(adoption):
                # named holder of a block this box holds no owner state for (demoted, a
                # relaunch as a learner, a stale intent): nothing to drain -- refuse by name
                # instead of failing inside the drain's warm-state export every poll
                raise TriggerRefusal(
                    "holder_not_owner",
                    f"handoff of block {adoption.checkpoint_slot} names node {self.node_id} as holder "
                    f"but rank {self.lockstep.rank} of this box holds no owner state for it "
                    f"(owned experts {self.owned_expert_ids()[:8]}, block slots {list(adoption.block_slots)}, "
                    f"demoted slots {sorted(self.state.demoted_slots)})",
                )
            if self.state.drained_digest == adoption.pending_digest and self._holder_frozen_keys:
                if not adoption.from_intent or drain_nonce_matches(self.state.drained_nonce, (adoption.intent or {}).get("nonce", "")):
                    self._wait("holder_waiting_activation", pending=adoption.pending_digest[:16])
                else:
                    # the standing drain answered an EARLIER request of this digest (the adopter
                    # refuses it): abandoned on the next authoritative poll, then re-drained
                    self._wait("holder_drain_stale_attempt", pending=adoption.pending_digest[:16],
                               drained_nonce=str(self.state.drained_nonce)[:16], nonce=str((adoption.intent or {}).get("nonce", ""))[:16])
                entry["abort"] = "wait"
            else:
                keys, _slots = self.local.block_roster(adoption.prior, adoption.checkpoint_slot)
                # The drain itself is a cut-exclusion window (leader-only lock,
                # released on every exit): after it the holder KEEPS its checkpoint
                # slot until ACTIVE.
                token = self.checkpoint_lock.acquire("handoff")
                if not token:
                    self._wait("checkpoint_lock_busy", holder=self.checkpoint_lock.holder)
                    entry["abort"] = "wait"
                else:
                    locked = True
                    self._holder_lock_token = token
                    entry["keys"] = list(keys)
        except TriggerRefusal as exc:
            refusal = exc
            entry["abort"] = f"refused:{exc.code}"
        except Exception as exc:  # noqa: BLE001
            refusal = exc
            entry["abort"] = f"error:{type(exc).__name__}: {str(exc)[:200]}"
            # the same fatal propagation as the adopter handshake (Review round 3 #2): what
            # service() re-raises on the leader must be raised on every rank after the vote
            entry["fatal"] = isinstance(exc, (PromotionIntegrityError, ZombieOwnerRefused))
        self.lockstep.lead(CMD_ENTER, entry)
        agreed = self.lockstep.sync(not entry["abort"])
        if refusal is not None:
            raise refusal
        if entry["abort"] == "wait":
            return
        if not agreed:
            if locked:
                self._release_holder_lock()
            self._emit("promotion_entry_REFUSED", slot=adoption.checkpoint_slot, pending=adoption.pending_digest[:16], reason="a rank is not ready")
            return
        self._lead_holder_drain(adoption, keys, completed_step)

    def _release_holder_lock(self) -> None:
        """Release the holder drain's checkpoint lock -- only THIS drain's token."""
        token, self._holder_lock_token = self._holder_lock_token, None
        if token:
            self.checkpoint_lock.release(token)

    def _follow_holder(self, adoption: PendingAdoption | None, completed_step: int) -> None:
        cmd, payload = self.lockstep.follow()
        if cmd != CMD_ENTER:
            raise PromotionIntegrityError(f"holder follower expected CMD_ENTER, got {cmd}")
        ok = not payload.get("abort")
        keys = tuple(str(k) for k in (payload.get("keys") or ()))
        if ok:
            try:
                if adoption is None or adoption.pending_digest != str(payload.get("pending")):
                    raise PromotionIntegrityError("this rank does not hold the leader's pending adoption")
                local_keys, _slots = self.local.block_roster(adoption.prior, adoption.checkpoint_slot)
                if tuple(local_keys) != keys:
                    raise PromotionIntegrityError("block roster differs from rank 0")
            except Exception as exc:  # noqa: BLE001
                ok = False
                self._record_rank_error("promotion_follower_ERROR", exc, cmd=CMD_ENTER, phase="holder_entry")
        if not self.lockstep.sync(ok):
            if payload.get("fatal"):
                raise PromotionIntegrityError(f"leader fatal at holder entry: {payload.get('abort')}")
            return
        assert adoption is not None
        self._follow_holder_drain(adoption, keys, completed_step)
    def _lead_holder_drain(self, adoption: PendingAdoption, keys, completed_step: int) -> None:
        """The holder's drain. DONE is ALWAYS led (a ``finally``), carrying the single verdict
        every rank acts on: ``phase`` (drained | drain_aborted), ``cleanup_failed`` (a failed
        unfreeze vote after an abort) and ``fatal`` (an integrity error, or a finalization
        failure after the drained head stands). Any verdict other than a clean drain or a
        clean abort raises PromotionIntegrityError on every rank after DONE (Review round 3
        #1-#3: a state-save failure used to skip DONE and a failed unfreeze let ranks carry
        on with owner keys possibly frozen).

        RANK-SPLIT blocks (2026-09-12): an ORIGINAL holder's block is split across its
        ranks -- each rank's composer owns one slot of the block and holds fp32 masters +
        optimizer rows for THOSE experts only (an adopted block is replicated on every
        rank). The leader used to land, mint and export every key itself and failed inside
        the warm-state export on the keys of the other ranks' composers. Now every key is
        drained by exactly ONE rank, the lowest rank that owns it: a coverage gather before
        anything is frozen (every key must be owned by some rank, else a clean abort), the
        FREEZE on every rank, ``CMD_DRAIN`` (each rank lands its owner lane, flushes its
        publisher, mints its keys' keyframes, exports and escrows its warm state), a result
        gather, and the leader records the union in ``holder_drained`` (``warm_state``,
        ``bank`` = per-key (base, scale, checksum) at drain time, ``exported_by``). A
        transport without a gather (the terminal filesystem epoch) keeps the leader-only
        drain."""
        budget = float(self.config.handoff_drain_budget_s)
        deadline = self.clock() + budget
        partitioned = bool(self.lockstep.can_gather)
        # the checkpoint lock was taken by _holder before the entry handshake
        warm: dict[str, str] = {}
        bank: dict[str, list] = {}
        exported_by: dict[str, int] = {}
        cleanup_failed: list[str] = []
        fatal = ""
        phase = "drain_aborted"
        frozen_led = False              # CMD_FREEZE was led: an abort must lead CMD_UNFREEZE
        publication_attempted = False   # the holder_drained put was issued: its outcome may be UNKNOWN
        try:
            try:
                assign: dict[str, int] = {}
                if partitioned:
                    # the gather ALWAYS happens once entered (Review round 2 #3): a rank whose
                    # ownership lookup raises still contributes an empty row instead of
                    # leaving its peers inside the collective
                    try:
                        mine_now = self._own_block_keys(keys)
                    except Exception as exc:  # noqa: BLE001 - reported through coverage
                        self._record_rank_error("promotion_holder_ERROR", exc, phase="coverage")
                        mine_now = []
                    owned_by_rank = self.lockstep.gather({"owned": mine_now})
                    for rank, row in enumerate(owned_by_rank):
                        for key in row.get("owned") or ():
                            assign.setdefault(str(key), int(rank))
                    missing = [k for k in keys if k not in assign]
                    if missing:
                        raise LockstepRankError(
                            f"drain_coverage: no rank of this box holds owner state for {missing[:8]} "
                            f"({len(missing)}/{len(keys)} keys; owned per rank: "
                            f"{[len(r.get('owned') or ()) for r in owned_by_rank]})"
                        )
                else:
                    assign = {str(k): 0 for k in keys}
                self.lockstep.lead(CMD_FREEZE, {"keys": list(keys)})
                frozen_led = True
                error = None
                try:
                    self.local.freeze(keys)
                except Exception as exc:  # noqa: BLE001 - reach the vote first
                    error = exc
                if not self.lockstep.sync(error is None):
                    raise error if error is not None else LockstepRankError("a follower rank failed to freeze for the drain")
                previous = str(self.state.drained_digest or "")
                # A RE-DRAIN: for another candidate of the same handoff (the first adopter
                # burned; the coordinator retried on another node) release ONLY the warm rows
                # this holder escrowed under the previous digest (digest-scoped keys: another
                # attempt's rows are never touched); and ALWAYS the rows under the digest being
                # drained now -- write-once escrow keys, and a relaunch (frozen keys are not
                # persisted) or a swallowed abandonment release can leave this holder's own
                # stale rows there (the blobs changed since) -- then escrow fresh ones. No
                # other box escrows these keys, and this holder drains only when no drain of
                # this (digest, request) is live.
                released = 0
                for stale in [d for d in dict.fromkeys((previous, adoption.pending_digest)) if d]:
                    for wire_key in keys:
                        try:
                            released += int(self.relay.surface.release_escrow(warm_state_escrow_key(wire_key, stale)) or 0)
                        except Exception:  # noqa: BLE001 - a stale row is harmless under digest-scoped keys
                            pass
                if released or (previous and previous != adoption.pending_digest):
                    self._emit("promotion_holder_redrain", slot=adoption.checkpoint_slot, previous=previous[:16],
                               pending=adoption.pending_digest[:16], released=released)
                drain_payload = {
                    "assign": dict(assign),
                    "budget_s": float(budget),
                    "pending": adoption.pending_digest,
                    "term": int(adoption.new_term),
                    "quorum": int(self.config.escrow_quorum),
                    "step": int(completed_step),
                }
                mine = [k for k in keys if int(assign.get(str(k), -1)) == int(self.lockstep.rank)]
                if partitioned:
                    self.lockstep.lead(CMD_DRAIN, drain_payload)
                    rows = self.lockstep.gather(self._drain_rank(adoption, mine, drain_payload, completed_step, deadline))
                else:
                    rows = [self._drain_rank(adoption, mine, drain_payload, completed_step, deadline)]
                failed = [(rank, row) for rank, row in enumerate(rows) if not row.get("ok")]
                for rank, row in enumerate(rows):
                    for wire_key, cid in (row.get("warm") or {}).items():
                        warm[str(wire_key)] = str(cid)
                        exported_by[str(wire_key)] = int(rank)
                    for wire_key, tup in (row.get("bank") or {}).items():
                        bank[str(wire_key)] = [int(tup[0]), int(tup[1]), str(tup[2])]
                if failed:
                    detail = "; ".join(f"rank {rank}: {str(row.get('error'))[:160]}" for rank, row in failed)
                    raise LockstepRankError(f"drain failed on {len(failed)} rank(s): {detail}"[:400])
                if set(warm) != set(str(k) for k in keys):
                    raise PromotionIntegrityError(
                        f"drain exported {len(warm)} of {len(keys)} keys (missing {sorted(set(keys) - set(warm))[:8]})"
                    )
                record = {
                    "schema": DRAINED_SCHEMA,
                    "node": self.node_id,
                    "slot": int(adoption.checkpoint_slot),
                    "step": int(completed_step),
                    "digest": adoption.pending_digest,
                    "writer_term": int(adoption.new_term),
                    # the handoff request this drain answers (the coordinator's intent nonce):
                    # the coordinator binds its drained receipt on it, so a drain for an
                    # earlier, aborted request of the same slot/term never satisfies a new one
                    "intent_nonce": str(adoption.intent.get("nonce", "") or ""),
                    "warm_state": {str(k): warm[str(k)] for k in keys},
                    "masters_included": True,
                    # (base, scale, checksum) per key at drain time, read on the rank that
                    # exported it: a later adopter (a failover-style adoption after the
                    # retirement, a chained retry) applies the warm masters only for keys whose
                    # content is still exactly this (see _on_active).
                    "bank": {str(k): bank[str(k)] for k in keys if str(k) in bank},
                    "exported_by": {str(k): exported_by[str(k)] for k in keys},
                }
                publication_attempted = True
                if not self.relay.put_head(drained_head_key(adoption.checkpoint_slot), record):
                    publication_attempted = False           # a definite answer: the head was NOT stored
                    raise PromotionIntegrityError("holder_drained head lost the term race")
            except Exception as exc:  # noqa: BLE001 - abort cleanly: old map untouched
                if publication_attempted:
                    # The put was issued and its outcome is UNKNOWN (an RPC error after the relay
                    # may have stored the certificate): the adopter may already act on it, so
                    # the holder stays FROZEN and the warm-state escrow is retained; the box shuts
                    # down coordinated and reconciles against the relay heads on relaunch
                    # (Review round 4 #1). Nothing is unfrozen or released here.
                    self._release_holder_lock()
                    self._emit("promotion_holder_drain_UNRESOLVED", slot=adoption.checkpoint_slot, error=repr(exc)[:200], warm=len(warm))
                    fatal = f"holder_drained publication outcome unknown: {type(exc).__name__}: {str(exc)[:200]}"
                    raise _UnresolvedPublication()
                if frozen_led:
                    self.lockstep.lead(CMD_UNFREEZE, {})
                    cleanup_error = None
                    try:
                        self.local.unfreeze()
                    except Exception as unfreeze_exc:  # noqa: BLE001
                        cleanup_error = unfreeze_exc
                    if not self.lockstep.sync(cleanup_error is None):
                        self._record_rank_error("promotion_cleanup_ERROR", cleanup_error or RuntimeError("a rank failed to unfreeze"), cmd=CMD_UNFREEZE)
                        cleanup_failed.append("unfreeze: " + (repr(cleanup_error)[:160] if cleanup_error is not None else "a rank failed to unfreeze"))
                self._release_holder_lock()
                for wire_key in list(warm):
                    try:
                        self.relay.surface.release_escrow(warm_state_escrow_key(wire_key, adoption.pending_digest))
                    except Exception:  # noqa: BLE001
                        pass
                self._emit("promotion_holder_drain_ABORTED", slot=adoption.checkpoint_slot, error=repr(exc)[:200])
                if isinstance(exc, (PromotionIntegrityError, ZombieOwnerRefused)):
                    fatal = f"{type(exc).__name__}: {str(exc)[:200]}"
            else:
                self._release_holder_lock()
                phase = "drained"
                try:
                    self._holder_frozen_keys = tuple(keys)
                    self._holder_frozen_digest = adoption.pending_digest
                    self.state.drained_digest = adoption.pending_digest
                    self.state.drained_nonce = str((adoption.intent or {}).get("nonce", "") or "")
                    self._save_state()
                except Exception as exc:  # noqa: BLE001 - the drained head STANDS: finalization must not split the box
                    self._record_rank_error("promotion_finish_ERROR", exc, phase="holder_drain")
                    fatal = f"holder finalization failed after holder_drained stands: {exc!r}"[:300]
        except _UnresolvedPublication:
            phase = "drain_unresolved"
        finally:
            self.lockstep.lead(CMD_DONE, {"phase": phase, "cleanup_failed": list(cleanup_failed), "fatal": fatal})
        if phase == "drained" and not fatal:
            self._emit(
                "promotion_holder_drained",
                slot=adoption.checkpoint_slot,
                keys=len(keys),
                warm=len(warm),
                ranks=sorted({int(r) for r in exported_by.values()}),
                step=int(completed_step),
                pending=adoption.pending_digest[:16],
            )
        if fatal or cleanup_failed:
            raise PromotionIntegrityError("holder drain: " + "; ".join(([fatal] if fatal else []) + cleanup_failed)[:400])

    def _follow_holder_drain(self, adoption: PendingAdoption, keys, completed_step: int) -> None:
        def attempt(cmd: int, op) -> bool:
            try:
                op()
                return True
            except Exception as exc:  # noqa: BLE001 - voted down, recorded durably
                self._record_rank_error("promotion_follower_ERROR", exc, cmd=int(cmd), phase="holder_drain")
                return False

        if self.lockstep.can_gather:
            # coverage facts for the leader's key partition (before anything is frozen);
            # a failed lookup contributes an empty row -- the gather is never skipped
            try:
                mine_now = self._own_block_keys(keys)
            except Exception as exc:  # noqa: BLE001 - voted through coverage, recorded durably
                self._record_rank_error("promotion_follower_ERROR", exc, phase="coverage")
                mine_now = []
            self.lockstep.gather({"owned": mine_now})
        while True:
            cmd, payload = self.lockstep.follow()
            if cmd == CMD_FREEZE:
                self.lockstep.sync(attempt(cmd, lambda: self.local.freeze(payload["keys"])))
            elif cmd == CMD_DRAIN:
                assign = payload.get("assign") or {}
                mine = [k for k in keys if int(assign.get(str(k), -1)) == int(self.lockstep.rank)]
                deadline = self.clock() + float(payload.get("budget_s") or self.config.handoff_drain_budget_s)
                self.lockstep.gather(self._drain_rank(adoption, mine, payload, completed_step, deadline))
            elif cmd == CMD_UNFREEZE:
                self.lockstep.sync(attempt(cmd, self.local.unfreeze))
            elif cmd == CMD_DONE:
                if payload.get("phase") == "drained":
                    self._holder_frozen_keys = tuple(keys)
                    self._holder_frozen_digest = adoption.pending_digest
                    self.state.drained_digest = adoption.pending_digest
                    self.state.drained_nonce = str((adoption.intent or {}).get("nonce", "") or "")
                verdict = ([payload["fatal"]] if payload.get("fatal") else []) + list(payload.get("cleanup_failed") or [])
                if verdict:
                    # the leader's verdict: raised on every rank after DONE (coordinated)
                    raise PromotionIntegrityError("holder drain: " + "; ".join(verdict)[:400])
                break

    def _drain_rank(self, adoption: PendingAdoption, mine, payload: Mapping, completed_step: int, deadline: float) -> dict:
        """THIS rank's share of the drain (leader and followers alike): land its owner
        lane, flush its publisher, mint one fresh keyframe per assigned key, flush again,
        export + escrow the warm owner state of every assigned key. Never raises: the
        result row travels through the gather and the leader decides (a rank's failure is
        recorded durably from that rank). A rank with no assigned key only flushes."""
        row: dict = {"ok": False, "error": "", "warm": {}, "bank": {}, "keys": list(mine)}
        try:
            if not self._drain_block(list(mine), completed_step, deadline):
                raise TimeoutError(f"drain exceeded {float(payload.get('budget_s') or 0):.0f}s")
            if mine and self.relay is None:
                raise PromotionIntegrityError("this rank has no relay client to escrow its warm owner state")
            for wire_key in mine:
                if self.clock() >= deadline:
                    raise TimeoutError(f"warm export exceeded {float(payload.get('budget_s') or 0):.0f}s")
                blob = self.local.export_warm_state(wire_key)
                row["warm"][str(wire_key)] = self.relay.escrow_blob(
                    warm_state_escrow_key(wire_key, str(payload["pending"])),
                    blob,
                    {
                        "assignment_digest": str(payload["pending"]),
                        "writer_term": int(payload["term"]),
                        "kind": "warm_owner_state",
                        "schema": WARM_STATE_SCHEMA,
                    },
                    quorum=int(payload.get("quorum") or self.config.escrow_quorum),
                )
            if mine:
                row["bank"] = {str(k): [int(v[0]), int(v[1]), str(v[2])] for k, v in self.local.bank_tuples(mine).items()}
            row["ok"] = True
        except Exception as exc:  # noqa: BLE001 - the verdict travels through the gather
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            if self.lockstep.rank != 0:
                self._record_rank_error("promotion_follower_ERROR", exc, cmd=CMD_DRAIN, phase="holder_drain")
            for wire_key in list(row["warm"]):
                try:
                    self.relay.surface.release_escrow(warm_state_escrow_key(wire_key, str(payload["pending"])))
                except Exception:  # noqa: BLE001
                    pass
            row["warm"] = {}
        return row

    def _drain_block(self, keys, completed_step: int, deadline: float) -> bool:
        """Land THIS rank's owner masters, flush its publish queue, mint one fresh
        keyframe per key of ``keys`` (the keys this rank's composer owns), flush again.
        Bounded by ``deadline``."""
        drain = getattr(self.local.optimizer, "drain_owner_lane", None)
        if drain is not None:
            drain()
        if not self._flush_publisher(completed_step, deadline):
            return False
        for wire_key in keys:
            artifact = self.local.bridge.encode_keyframe(wire_key)
            self.controller.publish_promotion_keyframe(artifact, completed_step=int(completed_step))
        return self._flush_publisher(completed_step, deadline)

    def _flush_publisher(self, completed_step: int, deadline: float) -> bool:
        publisher = getattr(self.controller, "state_publisher", None)
        poll = getattr(self.controller, "poll", None)
        while True:
            metrics = publisher.metrics() if publisher is not None else {}
            if float(metrics.get("queue_items", 0.0)) == 0.0 and float(metrics.get("inflight", 0.0)) == 0.0:
                return True
            if self.clock() >= deadline:
                return False
            if poll is not None:
                poll(completed_step=int(completed_step), mutate=True)
            self.sleep(0.5)

    def _demote_blocks(self, active: OwnerAssignment, blocks, completed_step: int, *, reason: str) -> None:
        keys: list[str] = []
        for block in blocks:
            block_keys, _ = self.local.block_roster(active, int(block))
            keys.extend(block_keys)
        owned = set(self.owned_expert_ids())
        keys = [k for k in keys if self.local.resolve_key(k)[1] in owned]
        if not keys:
            return
        summary = self.local.demote(keys)
        replayed = self.local.unfreeze()
        # the demoted holder released its drain lock at the end of the drain; a lock
        # still held here belongs to another attempt (released by ITS token only)
        self._release_holder_lock()
        self._holder_frozen_keys = ()
        self._holder_frozen_digest = ""
        self.state.drained_nonce = ""
        self.state.demoted_slots.update(int(b) for b in blocks)
        self.holder_role = bool(node_holds(active, self.node_id))
        self._flip_roles_to_learner()
        self._emit(
            "promotion_holder_demoted",
            blocks=sorted(int(b) for b in blocks),
            reason=reason,
            revision=int(active.revision),
            replayed=replayed,
            step=int(completed_step),
            **summary,
        )

    # -- survivor path -------------------------------------------------------
    def _survivor_attest(self, adoption: PendingAdoption) -> None:
        if not self.lockstep.is_leader or self.relay is None:
            return
        attest_id = f"{adoption.prior_digest}:{adoption.checkpoint_slot}:{adoption.new_term}"
        if attest_id in self.state.attested_digests:
            return
        # Only a healthy PRIOR holder attests (never the dead block's or
        # the candidate's composers — the machine refuses those sources).
        my_composers = range(self.composer_base, self.composer_base + self.node_span)
        if not any(int(c) in adoption.prior.holders for c in my_composers):
            return
        if self.node_id in (adoption.holder_node, adoption.adopter_node):
            return
        keys, _ = self.local.block_roster(adoption.prior, adoption.checkpoint_slot)
        record = {
            "schema": ATTEST_SCHEMA,
            "source_composer": int(self.composer_base),
            "pending_digest": adoption.pending_digest,
            "prior_digest": adoption.prior_digest,
            "writer_term": int(adoption.new_term),
            "entries": self.local.bank_tuples(keys),
        }
        ok = self.relay.put_head(attest_head_key(adoption.checkpoint_slot, self.composer_base), record)
        if ok:
            self.state.attested_digests.add(attest_id)
            self._save_state()
        self._emit(
            "promotion_attestation_published",
            slot=adoption.checkpoint_slot,
            composer=int(self.composer_base),
            keys=len(keys),
            standing=bool(ok),
        )


class _TriggerHooks(ProductionPromotionHooks):
    """ProductionPromotionHooks that (a) remembers whether the CAS was
    attempted (the pre/post-commit boundary for exception cleanup), (b)
    keeps the machine's step-2 inputs so the adoption EVIDENCE the relay
    demands before a proposal (MESH_ASSIGNMENT_ADOPTION_EVIDENCE=1, B12)
    can be built from exactly what the machine verified, and (c) spreads
    the pending fence to every relay once the proposal wins."""

    cas_attempted = False
    from_intent = False
    evidence_builder: Callable[[OwnerAssignment], None] | None = None
    # attempt journal / authority verdict / diagnostics (2026-09-23 review P0/P2)
    journal: Callable[[str, str], None] | None = None
    assignment_status: Callable[[str], str] | None = None
    on_activation_error: Callable[[BaseException], None] | None = None
    cas_error: BaseException | None = None
    journal_error = ""
    proposed_digest = ""
    fence_spread_error = ""
    progress: Callable[[str], None] | None = None
    # F4: an abandoned in-flight attempt aborts cleanly BEFORE its CAS once the standing
    # intent moved on (a higher term / another adopter / withdrawn): returns the reason
    pre_cas_guard: Callable[[], str] | None = None
    # ONE cleanup-failure tracker for every pre-commit cleanup path -- the executor's own
    # abort paths (candidate_invalid, PromotionAborted, cas_lost) and the trigger's
    # exception branch alike (Review round 2 #1): a failed DISCARD/UNFREEZE vote anywhere
    # is recorded here, the other cleanup step still runs, the executor still returns
    # its result, and DONE carries the list as the single verdict every rank acts on.
    cleanup_failed: list | None = None

    def discard_staging(self):
        try:
            super().discard_staging()
        except Exception as exc:  # noqa: BLE001 - recorded; release_fences still runs
            if self.cleanup_failed is None:
                raise
            self.cleanup_failed.append(f"discard: {type(exc).__name__}: {str(exc)[:160]}")

    def release_fences(self):
        try:
            super().release_fences()
        except Exception as exc:  # noqa: BLE001 - recorded; the verdict travels in DONE
            if self.cleanup_failed is None:
                raise
            self.cleanup_failed.append(f"release_fences: {type(exc).__name__}: {str(exc)[:160]}")

    def local_bank_states(self):
        self.seen_bank = list(super().local_bank_states())
        return self.seen_bank

    def relay_catalog(self):
        self.seen_catalog = list(super().relay_catalog())
        return self.seen_catalog

    def peer_attestations(self):
        self.seen_attestations = list(super().peer_attestations())
        return self.seen_attestations

    def propose_assignment(self, candidate, intent):
        # Every proposal — the intent path's fresh CAS and the record
        # path's idempotent re-proposal alike — must find the adoption
        # evidence head standing (server.ProposeAssignment verifies it for
        # ANY transition that gives a block a holder).
        if self.evidence_builder is not None:
            self.evidence_builder(candidate)
        self.proposed_digest = str(intent.candidate_digest)
        if self.journal is not None:
            # durable BEFORE the RPC: a crash or a lost reply from here on leaves a
            # journal the next poll resolves at the authority (never a silent retry).
            # A journal that cannot be made durable stops the proposal here.
            try:
                self.journal("cas_sent", self.proposed_digest)
            except JournalWriteError as exc:
                self.journal_error = str(exc)[:200]
                raise
        self.cas_attempted = True
        try:
            decision = super().propose_assignment(candidate, intent)
        except Exception as exc:
            self.cas_error = exc   # the TYPED error (grpc status), not a truncated repr
            raise
        if decision.won:
            if self.journal is not None:
                self.journal("committed", self.proposed_digest)
            try:
                self.verify_fence_after_propose(intent.candidate_digest)
            except Exception as exc:  # noqa: BLE001 - the spread is best-effort; mirrors pull through
                self.fence_spread_error = repr(exc)[:200]
        return decision

    def note_activation_sent(self, digest: str) -> None:
        if self.journal is not None:
            self.journal("activation_sent", str(digest))   # raises JournalWriteError: no activation

    def _guard(self) -> None:
        if self.pre_cas_guard is None:
            return
        reason = self.pre_cas_guard()
        if reason:
            raise PromotionAborted("intent_superseded", str(reason)[:240])

    def escrow_keyframes(self, keyframes, candidate_digest: str):
        self._guard()
        receipts = super().escrow_keyframes(keyframes, candidate_digest)
        if self.progress is not None:
            self.progress("escrowed")
        # the last hook before the CAS: the standing intent is re-read right here
        self._guard()
        return receipts

    def activate_assignment(self, digest: str, completed_step: int) -> None:
        try:
            super().activate_assignment(digest, completed_step)
        except Exception as exc:
            # the ORIGINAL activation error, logged before any recovery (review P2)
            if self.on_activation_error is not None:
                try:
                    self.on_activation_error(exc)
                except Exception:  # noqa: BLE001 - diagnostics never mask the error
                    pass
            raise


def _stale_finality_refusal(exc: BaseException) -> bool:
    """Only the relay's certificate freshness refusal permits re-certification."""
    detail = str(exc.details()) if callable(getattr(exc, "details", None)) else str(exc)
    return "certificate:attestation_lag:" in detail


class _LockstepInstaller:
    """AdoptionInstaller facade that leads followers before the collective
    parts (prepare happens at stage on every rank; commit + all-gather
    agreement here)."""

    def __init__(self, local: LocalAdoptionOps, lockstep: RankLockstep, keys, completed_step: int, on_torn=None) -> None:
        self.local = local
        self.lockstep = lockstep
        self.keys = tuple(keys)
        self.completed_step = int(completed_step)
        self.on_torn = on_torn

    def install_locally(self, keyframes) -> ActivationReport:
        keys = tuple(spec.key for spec in keyframes)
        if keys != self.keys:
            raise PromotionError("install set differs from the staged roster")
        self.lockstep.lead(CMD_INSTALL, {"keys": list(keys), "completed_step": self.completed_step})
        error = None
        report = None
        try:
            report = self.local.install(keys, completed_step=self.completed_step)
        except Exception as exc:  # noqa: BLE001 - reach the sync first, then surface
            error = exc
        all_ok, none_ok = _vote(self.lockstep, error is None)
        mutated = bool(getattr(self.local.installer, "last_commit_may_have_mutated", False))
        none_mutated = self.lockstep.sync(not mutated)
        if all_ok:
            return report
        # post-CAS failure on some or every rank: the executor's post-commit path (burned
        # digest + HigherTermRetry) runs on the leader and DONE carries it to every rank;
        # when ANY rank entered the mutating commit the box may be torn and every rank
        # raises after DONE (coordinated shutdown: the relaunch re-derives roles from the
        # relay). Only failures proven to precede the commit let the box carry on.
        # single-process boxes keep the executor's contract (fences held, retry directive,
        # demotion at the next ACTIVE install): there is no second rank to be torn from
        if self.lockstep.world_size > 1 and not none_mutated and self.on_torn is not None:
            self.on_torn("adoption install failed after owner banks may have changed on some rank" + (f" (leader: {error!r})" if error is not None else ""))
        raise error if error is not None else RuntimeError("adopted owner install failed on another rank of this box")

    def abort(self) -> None:
        self.lockstep.lead(CMD_DISCARD, {})
        error = None
        try:
            self.local.discard()
        except Exception as exc:  # noqa: BLE001 - cleanup: voted, then re-raised
            error = exc
        agreed = self.lockstep.sync(error is None)
        if error is not None:
            raise error
        if not agreed:
            raise LockstepRankError("a follower rank failed to discard its staging")

    def prepare(self, keys):
        return self.local.installer.prepare(keys)


# ---- c_sweep builders -------------------------------------------------------


def relay_stubs_for(connection, env: Mapping[str, str] | None = None) -> dict:
    """{endpoint: BackboneStub} for the pinned relay set (INV-2)."""
    env = os.environ if env is None else env
    endpoints: list[str] = []
    raw = str(env.get(ENV_RELAYS, "")).strip()
    if raw:
        endpoints = [e.strip() for e in raw.split(",") if e.strip()]
    else:
        primary = str(getattr(connection, "endpoint", "") or "")
        if primary:
            endpoints.append(primary)
        for peer in getattr(connection, "peer_backbones", []) or []:
            if str(peer) and str(peer) not in endpoints:
                endpoints.append(str(peer))
    stubs: dict = {}
    if endpoints:
        import grpc

        from mesh.runtime.backbone import backbone_pb2_grpc as pbg

        for endpoint in endpoints:
            host = endpoint.split("=", 1)[-1]
            if host == str(getattr(connection, "endpoint", "")) and getattr(connection, "stub", None) is not None:
                stubs[endpoint] = connection.stub
            else:
                from mesh.runtime.backbone.tls import make_grpc_channel as _make_grpc_channel
                stubs[endpoint] = pbg.BackboneStub(_make_grpc_channel(host))
    elif getattr(connection, "stub", None) is not None:
        stubs["primary"] = connection.stub
    return stubs


def build_fleet_checkpoint_factory(*, connection, env: Mapping[str, str] | None = None, log_dir: Path | None = None, existing=None):
    """A ``factory(slot, assignment) -> FleetCheckpointCoordinator`` the
    adopter's role flip calls, or None when this box cannot speak for a
    checkpoint slot (missing MESH_FLEET_CHECKPOINT_RUN_ID/LAYOUT_ID or the
    px tree). ``existing`` (an owner's live coordinator) is rebuilt with
    the new slot instead of constructing from scratch."""
    env = os.environ if env is None else env
    run_id = env.get("MESH_FLEET_CHECKPOINT_RUN_ID", env.get("MESH_FEDERATED_RELORA_RUN_ID", ""))
    layout_id = env.get("MESH_FLEET_CHECKPOINT_LAYOUT_ID", "")
    if not run_id or not layout_id:
        return None

    def factory(slot: int, assignment):
        if existing is not None:
            return existing.rebuild_with_assignment(assignment, checkpoint_slot=int(slot))
        import sys

        px_dir = env.get("MESH_PX_DIR", "/opt/parallax/px")
        if px_dir not in sys.path:
            sys.path.insert(0, px_dir)
        from fleet_checkpoint import FleetCheckpointCoordinator
        from store import BlockStore

        from mesh.runtime.backbone.client import BackbonePubSub

        root = Path(env.get("MESH_FLEET_CHECKPOINT_ROOT", str((log_dir or Path(".")) / "fleet_checkpoint")))
        return FleetCheckpointCoordinator(
            node_id=int(env["MESH_PX_OUTER_NODE_ID"]),
            node_count=int(env["MESH_PX_OUTER_NODES"]),
            checkpoint_slot=int(slot),
            checkpoint_slot_count=int(env.get("MESH_FLEET_CHECKPOINT_SLOTS", env["MESH_PX_OUTER_NODES"])),
            assignment=assignment,
            root_node=int(env.get("MESH_FLEET_ROOT_NODE", "0")),
            run_id=run_id,
            layout_id=layout_id,
            store=BlockStore(env.get("MESH_PX_ROOT", "/opt/parallax/pxdata/blocks")),
            transport=BackbonePubSub(connection),
            checkpoint_root=root,
            topic=env.get("MESH_FLEET_CHECKPOINT_TOPIC", "px-fleet-checkpoint"),
            deadline_s=float(env.get("MESH_FLEET_CHECKPOINT_DEADLINE_S", "900")),
        )

    return factory


def build_trainer_promotion_site(
    *,
    connection,
    controller,
    coordinator,
    optimizer,
    node_id: int,
    node_count: int,
    composer_base: int,
    node_span: int,
    rank: int,
    world_size: int,
    device,
    log_dir: Path,
    run_id: str,
    generation: str,
    completed_step: Callable[[], int],
    trunk_wiring=None,
    fleet_checkpoint=None,
    process_group=None,
    csrda_role_flip: Callable[[str], None] | None = None,
    env: Mapping[str, str] | None = None,
) -> TrainerPromotionSite:
    """Wire the trigger into a running trainer (called once, pre-loop)."""
    from mesh.control.services import require_static_authority
    require_static_authority(env=env)  # A1 I-05 / AT-21, J §8.8 mount
    env = os.environ if env is None else env
    config = TriggerConfig.from_env(env)
    lock = PromotionCheckpointLock()
    # Arm the contribution ramp floor on the optimizer (inert until an
    # adoption starts a rewarm window; 1.0 when the ramp flag is off).
    if hasattr(optimizer, "owner_contribution_floor"):
        optimizer.owner_contribution_floor = float(config.contribution_floor_effective)
    local = LocalAdoptionOps(
        controller=controller,
        coordinator=coordinator,
        optimizer=optimizer,
        bridge=controller.bridge,
        checkpoint_lock=lock,
        owner_rewarm_steps=config.owner_rewarm_steps,
        process_group=process_group,
        completed_step=completed_step,
    )
    # Every rank keeps a relay client: rank 0 drives the control-plane
    # RPCs, every rank fetches its own warm-state blobs (no NCCL of
    # multi-hundred-MB payloads).
    relay = None
    stubs = relay_stubs_for(connection, env)
    if stubs:
        relay = RelayPromotionClient(run_id=str(run_id), stubs=stubs)
    transport = TorchBroadcast(device, process_group) if int(world_size) > 1 else LocalBroadcast()
    light = None
    if int(world_size) > 1:
        import torch.distributed as _dist

        if _dist.is_available() and _dist.is_initialized():
            # Constructed once, on EVERY rank, pre-loop (new_group is itself collective; a
            # failure raises on every rank alike rather than splitting the box): the per-step
            # urgent-watch decision never touches the CUDA stream (MFU, 2026-09-23)
            _ranks = _dist.get_process_group_ranks(process_group) if process_group is not None else None
            light = TorchBroadcast("cpu", _dist.new_group(ranks=_ranks, backend="gloo"))
    lockstep = RankLockstep(rank=int(rank), world_size=int(world_size), transport=transport,
                            light_transport=light)

    def set_trunk_owner(is_owner: bool) -> None:
        if trunk_wiring is None:
            return
        trunk_wiring.is_owner = bool(is_owner)
        learner = getattr(trunk_wiring, "learner", None)
        setter = getattr(learner, "set_owner_role", None)
        if setter is not None:
            setter(bool(is_owner))

    def set_connection_weight(weight: float) -> None:
        connection.weight = float(weight)
        connection.register()

    def trunk_versions() -> dict:
        learner = getattr(trunk_wiring, "learner", None) if trunk_wiring is not None else None
        if learner is None:
            return {}
        return {int(p): int(learner.version(p)) for p in learner.fragment_ids}

    hooks = RoleFlipHooks(
        set_trunk_owner=set_trunk_owner,
        set_connection_weight=set_connection_weight,
        csrda_role_flip=csrda_role_flip,
        fleet_checkpoint_factory=build_fleet_checkpoint_factory(
            connection=connection, env=env, log_dir=log_dir, existing=fleet_checkpoint
        ),
        trunk_versions=trunk_versions,
    )
    state_dir = Path(env.get(ENV_STATE_DIR, "") or log_dir)
    from mesh.runtime.active_assignment import node_composer_layout_from_env

    site = TrainerPromotionSite(
        config=config,
        controller=controller,
        local=local,
        relay=relay,
        lockstep=lockstep,
        node_id=int(node_id),
        node_count=int(node_count),
        composer_base=int(composer_base),
        node_span=int(node_span),
        run_id=str(run_id),
        generation=str(generation),
        role_hooks=hooks,
        state_path=state_dir / STATE_FILE,
        directive_path=state_dir / RETRY_DIRECTIVE_FILE,
        node_layout=node_composer_layout_from_env(),
    )
    site.checkpoint_dir = Path(str(env.get(ENV_CHECKPOINT_DIR, "") or "").strip() or log_dir)
    return site
