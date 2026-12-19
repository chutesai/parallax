"""Promotion executor: drives one live owner-block adoption end to end.

Track B5 integration (RELIABILITY_CAMPAIGN.md; review arch review steps
1-9). The state machine in mesh/runtime/promotion.py is pure logic; this
module is the orchestration that runs it on the CANDIDATE learner:

    fence -> snapshot -> stage -> escrow -> CAS commit -> activate

against two hook surfaces:

- ``PromotionHooks``: the trainer/relay operations the transaction needs.
  Each method's contract mirrors one machine input; the hooks do I/O and
  GPU work, the machine does verification. Production wiring supplies an
  adapter over the federated_relora controller + backbone connection;
  tests supply fakes.
- ``RelayAssignmentClient``: the REAL assignment authority operations
  (GetAssignment / ProposeAssignment / ActivateAssignment) over a
  backbone gRPC connection — complete here, no stubs.

Failure semantics (frozen contract of the machine):
- any PromotionAborted before the CAS -> staging discarded, fences
  released, old map untouched; the executor returns ``aborted``.
- CAS lost -> same (another candidate won; its map stands).
- failure after the CAS -> ``fail_post_commit`` -> the executor returns
  the HigherTermRetry directive; the NEXT promotion (another verified
  replica) passes its ``term_floor``.

On ACTIVE the executor flips process-wide routing through
``mesh.runtime.active_assignment.install_active_assignment`` (and the
controller setter when one is supplied): every ROUTING/OWNERSHIP site in
federated_relora/http/px resolves the new holder from that instant, and
the coverage/quorum lanes count the new node instead of the dead one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from mesh.runtime.owner_assignment import (
    AssignmentError,
    CasDecision,
    CasIntent,
    OwnerAssignment,
    assignment_digest,
)
from mesh.runtime.promotion import (
    ActivationOutcome,
    ActivationReport,
    BankAttestation,
    BankKeyState,
    CatalogEntry,
    CommitOutcome,
    EscrowReceipt,
    FailureProof,
    FenceReport,
    HigherTermRetry,
    PromotionAborted,
    PromotionContext,
    PromotionError,
    PromotionKeyframeSpec,
    PromotionMachine,
    PromotionPhase,
    StagingBundle,
)


class PromotionHooks(Protocol):
    """Trainer/relay operations, one per machine input. All synchronous;
    the executor is the single coordinator thread the machine requires."""

    # -- step 1: fence the old writer terms fleet-wide ---------------------
    def fence_old_terms(
        self, slots_terms: tuple[tuple[int, int], ...]
    ) -> FenceReport:
        """Fence (slot, old term) on EVERY relay + freeze local capture/
        evidence/fold/activation for the affected slots; take the
        checkpoint mutual-exclusion lock."""
        ...

    # -- step 2 inputs -----------------------------------------------------
    def local_bank_states(self) -> Iterable[BankKeyState]:
        """The candidate's resident consumer-bank tuple per roster key,
        bound to the PRIOR assignment digest + old writer terms."""
        ...

    def relay_catalog(self) -> Iterable[CatalogEntry]:
        """Relay high-water (base, scale, checksum, CID) per roster key."""
        ...

    def peer_attestations(self) -> Iterable[BankAttestation]:
        """>= min_attestations healthy prior-holder views of the roster."""
        ...

    # -- steps 4-6 ---------------------------------------------------------
    def stage_block(
        self, selections: Iterable  # CanonicalSelection per key
    ) -> StagingBundle:
        """Reconstruct masters (codes x alpha + carry, NO requantize),
        cold owner optimizer, forced head reset, local base+scale install
        at the promotion targets under the NEW terms."""
        ...

    # -- step 7 ------------------------------------------------------------
    def escrow_keyframes(
        self,
        keyframes: tuple[PromotionKeyframeSpec, ...],
        candidate_digest: str,
    ) -> Iterable[EscrowReceipt]:
        """Persist every promotion keyframe at the durability quorum and
        return receipts bound to the FULL promotion identity."""
        ...

    # -- step 8 ------------------------------------------------------------
    def propose_assignment(
        self, candidate: OwnerAssignment, intent: CasIntent
    ) -> CasDecision:
        """The single durable first-wins CAS (RelayAssignmentClient)."""
        ...

    def persist_head(self, key: str, record_json: str) -> None:
        """Durable per-key promotion head at the relay authority."""
        ...

    def activate_assignment(self, digest: str, completed_step: int) -> None:
        """Flip the PENDING record ACTIVE at the relay authority."""
        ...

    # Optional (2026-09-23 slot-13 review P0). ``assignment_status(digest)``:
    # the AUTHORITY's digest-specific outcome after an ambiguous activation
    # reply -- "active" (landed: complete the activation), "pending" (still
    # activatable), "abandoned" (burned/withdrawn/superseded without
    # activation: it can never activate) or "unknown" (no answer). Hooks
    # without it are treated as "unknown": the executor then never publishes
    # an abandonment for an activation that may have landed.

    def install_locally(
        self, keyframes: tuple[PromotionKeyframeSpec, ...]
    ) -> ActivationReport:
        """Candidate-local install + owner-buffer bind + all-rank
        agreement at the model-safe boundary."""
        ...

    # -- cleanup -----------------------------------------------------------
    def discard_staging(self) -> None:
        ...

    def release_fences(self) -> None:
        """Release relay fences + local freezes + the checkpoint lock
        after a pre-CAS abort (post-CAS they stay: the map moved)."""
        ...


@dataclass(frozen=True)
class PromotionResult:
    phase: PromotionPhase
    assignment_digest: str = ""
    abort_code: str = ""
    abort_detail: str = ""
    activation: ActivationOutcome | None = None
    commit: CommitOutcome | None = None
    retry: HigherTermRetry | None = None


def run_promotion(
    context: PromotionContext,
    proof: FailureProof,
    hooks: PromotionHooks,
    *,
    activation_step: int,
    nonce: str,
    on_active: Callable[[OwnerAssignment], None] | None = None,
) -> PromotionResult:
    """Execute one block-aligned single promotion on the candidate.

    ``on_active``: called with the new assignment record after BOTH the
    relay activation and the local install succeed — the production
    integration passes ``controller.set_owner_assignment`` here (which
    also flips the process-wide registry). Routing must never expose the
    candidate as writer before the machine reaches ACTIVE, so the flip is
    last.
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    machine = PromotionMachine(context)
    try:
        # ---- step 1: FENCED ---------------------------------------------
        slots_terms = tuple(
            (s, context.prior.term_of(s))
            for s in machine.affected_slots
        )
        machine.fence(proof, hooks.fence_old_terms(slots_terms))
        # ---- steps 2-3: SNAPSHOT ----------------------------------------
        outcome = machine.snapshot(
            hooks.local_bank_states(),
            hooks.relay_catalog(),
            hooks.peer_attestations(),
        )
        # ---- steps 4-6: STAGED ------------------------------------------
        keyframes = machine.stage(hooks.stage_block(outcome.selections))
        # ---- step 7: ESCROWED -------------------------------------------
        # The candidate digest is deterministic before escrow (promote_block
        # is pure); receipts must bind to it.
        preview_digest = assignment_digest(
            _candidate_preview(context, activation_step)
        )
        escrow = machine.escrow(
            hooks.escrow_keyframes(keyframes, preview_digest),
            activation_step=int(activation_step),
            nonce=str(nonce),
        )
    except AssignmentError as exc:
        machine.abort("candidate_invalid", str(exc))
        hooks.discard_staging()
        hooks.release_fences()
        return PromotionResult(
            phase=machine.phase,
            abort_code="candidate_invalid",
            abort_detail=str(exc),
        )
    except PromotionAborted as exc:
        hooks.discard_staging()
        hooks.release_fences()
        return PromotionResult(
            phase=machine.phase,
            abort_code=exc.code,
            abort_detail=exc.detail,
        )

    # ---- step 8a: CAS + COMMITTED ---------------------------------------
    try:
        decision = hooks.propose_assignment(escrow.candidate, escrow.intent)
    except Exception as exc:  # noqa: BLE001 -- RPC failure pre-decision
        # The CAS outcome is UNKNOWN (the proposal may have landed). Do
        # NOT discard staging or release fences: re-query/retry is the
        # only safe move, and the operator drives it. Surface loudly.
        machine.abort("cas_rpc_failed", repr(exc)[:200])
        return PromotionResult(
            phase=machine.phase,
            abort_code="cas_rpc_failed",
            abort_detail=(
                f"{exc!r}; CAS outcome UNKNOWN — re-query GetAssignment "
                "before any retry or cleanup"
            ),
        )
    try:
        commit = machine.commit(decision, durable_put=hooks.persist_head)
    except PromotionAborted as exc:
        # cas_lost: another candidate's map stands. Pre-commit semantics.
        hooks.discard_staging()
        hooks.release_fences()
        return PromotionResult(
            phase=machine.phase,
            abort_code=exc.code,
            abort_detail=exc.detail,
        )
    except PromotionError as exc:
        # durable_put failed AFTER the CAS won: committed, but heads are
        # not durable. Never activate; direct the higher-term retry.
        retry = machine.fail_post_commit(f"durable_head_failure: {exc}")
        return PromotionResult(
            phase=machine.phase,
            assignment_digest=escrow.candidate_digest,
            abort_code="durable_head_failure",
            abort_detail=str(exc),
            retry=retry,
        )

    # ---- steps 8b-9: ACTIVE ---------------------------------------------
    try:
        report = hooks.install_locally(keyframes)
        activation = machine.activate(report)
    except Exception as exc:  # noqa: BLE001
        # the relay activation was never requested: nobody else activates an
        # adoption, so the attempt is PROVEN dead -- the higher-term retry
        retry = machine.fail_post_commit(f"activation_failure: {exc!r}")
        return PromotionResult(
            phase=machine.phase,
            assignment_digest=escrow.candidate_digest,
            abort_code="activation_failure",
            abort_detail=repr(exc)[:300],
            commit=commit,
            retry=retry,
        )
    note = getattr(hooks, "note_activation_sent", None)
    if note is not None:
        # journaled BEFORE the RPC: from here a lost reply is ambiguous. A journal that
        # cannot be made durable means the activation is never requested -- nobody
        # else activates an adoption, so the attempt is PROVEN dead: post-commit path.
        try:
            note(escrow.candidate_digest)
        except Exception as exc:  # noqa: BLE001
            retry = machine.fail_post_commit(f"journal_failure: {exc!r}")
            return PromotionResult(
                phase=machine.phase,
                assignment_digest=escrow.candidate_digest,
                abort_code="journal_failure",
                abort_detail=repr(exc)[:300],
                commit=commit,
                retry=retry,
            )
    try:
        hooks.activate_assignment(
            escrow.candidate_digest, int(report.completed_step)
        )
    except Exception as exc:  # noqa: BLE001
        # The machine is ACTIVE locally, the relay outcome is AMBIGUOUS: the
        # reply may be lost after the flip landed, the refusal may be
        # transient (finality not yet visible), or the digest may be dead.
        # Never publish an abandonment for an activation that may have
        # landed (2026-09-23 slot-13 incident + review P0): resolve it at the
        # authority first.
        outcome = _activation_outcome(hooks, escrow.candidate_digest)
        if outcome == "pending":
            # still activatable: one immediate retry (idempotent at the relay)
            try:
                hooks.activate_assignment(
                    escrow.candidate_digest, int(report.completed_step)
                )
                outcome = "active"
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
                outcome = _activation_outcome(hooks, escrow.candidate_digest)
        if outcome == "abandoned":
            # PROVEN never active and never activatable: the post-commit path
            retry = machine.fail_post_commit(f"activation_refused: {exc!r}")
            return PromotionResult(
                phase=machine.phase,
                assignment_digest=escrow.candidate_digest,
                abort_code="activation_failure",
                abort_detail=repr(exc)[:300],
                commit=commit,
                retry=retry,
            )
        if outcome != "active":
            # pending (refused again) / unknown: retain everything, no directive
            return PromotionResult(
                phase=PromotionPhase.UNRESOLVED,
                assignment_digest=escrow.candidate_digest,
                abort_code="activation_unresolved",
                abort_detail=f"{outcome}: {exc!r}"[:300],
                activation=activation,
                commit=commit,
            )
        # landed (the reply was lost, or the retry flipped it): complete the
        # activation exactly once below
    if on_active is not None:
        on_active(escrow.candidate)
    return PromotionResult(
        phase=machine.phase,
        assignment_digest=escrow.candidate_digest,
        activation=activation,
        commit=commit,
    )


def _activation_outcome(hooks, digest: str) -> str:
    """The authority's verdict on ``digest`` through the optional
    ``hooks.assignment_status`` ("unknown" without it or on any failure)."""
    status = getattr(hooks, "assignment_status", None)
    if status is None:
        return "unknown"
    try:
        verdict = str(status(str(digest)) or "unknown")
    except Exception:  # noqa: BLE001 - no answer is "unknown", never a verdict
        return "unknown"
    return verdict if verdict in ("active", "pending", "abandoned") else "unknown"


def _candidate_preview(
    context: PromotionContext, activation_step: int
) -> OwnerAssignment:
    """The (deterministic) candidate the machine will build at escrow."""
    from mesh.runtime.owner_assignment import promote_block

    return promote_block(
        context.prior,
        checkpoint_slot=context.checkpoint_slot,
        new_physical_node=context.candidate_node,
        activation_step=int(activation_step),
        term_floor=context.term_floor,
        node_layout=(
            dict(context.node_layout)
            if context.node_layout is not None
            else None
        ),
    )


# ---- the real relay authority client -------------------------------------


class RelayAssignmentClient:
    """Assignment authority operations over a backbone connection.

    ``conn`` is a mesh.runtime.backbone.client.BackboneConnection (duck-
    typed: ``.stub`` + ``.run_id``). Any relay accepts these RPCs and
    forwards writes to the single durable authority (backbones[0]), so
    the caller does not need to know which endpoint is authoritative.
    """

    def __init__(self, conn, *, timeout_s: float = 15.0):
        self.conn = conn
        self.timeout_s = float(timeout_s)

    def _pb(self):
        from mesh.runtime.backbone import backbone_pb2 as pb

        return pb

    def get_active(self) -> OwnerAssignment | None:
        pb = self._pb()
        state = self.conn.stub.GetAssignment(
            pb.AssignmentQuery(run_id=self.conn.run_id),
            timeout=self.timeout_s,
        )
        if not state.active_json:
            return None
        return OwnerAssignment.from_json_dict(json.loads(state.active_json))

    def get_pending(self) -> OwnerAssignment | None:
        pb = self._pb()
        state = self.conn.stub.GetAssignment(
            pb.AssignmentQuery(run_id=self.conn.run_id),
            timeout=self.timeout_s,
        )
        if not state.pending_json:
            return None
        return OwnerAssignment.from_json_dict(json.loads(state.pending_json))

    def propose(
        self, candidate: OwnerAssignment, intent: CasIntent
    ) -> CasDecision:
        pb = self._pb()
        decision = self.conn.stub.ProposeAssignment(
            pb.AssignmentPropose(
                run_id=self.conn.run_id,
                candidate_json=json.dumps(candidate.to_json_dict()),
                prev_digest=candidate.prev_digest,
            ),
            timeout=self.timeout_s,
        )
        if decision.won:
            return CasDecision(
                won=True,
                winner_digest=intent.candidate_digest,
                reason="cas_won",
            )
        try:
            standing = OwnerAssignment.from_json_dict(
                json.loads(decision.standing_json)
            )
            winner = assignment_digest(standing)
        except Exception:
            winner = ""
        return CasDecision(
            won=False, winner_digest=winner, reason="lost_first_wins"
        )

    def activate(self, digest: str, completed_step: int) -> None:
        pb = self._pb()
        self.conn.stub.ActivateAssignment(
            pb.AssignmentActivate(
                run_id=self.conn.run_id,
                digest=str(digest),
                at_step=int(completed_step),
            ),
            timeout=self.timeout_s,
        )

    def wait_active(
        self, digest: str, *, timeout_s: float = 120.0
    ) -> OwnerAssignment:
        """Non-candidate nodes: block until the promotion is ACTIVE, then
        return the record to install (poll; the relay is the truth)."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            active = self.get_active()
            if active is not None and active.digest() == str(digest):
                return active
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"assignment {digest} not ACTIVE within {timeout_s}s"
                )
            time.sleep(2.0)


# ---- mid-run resume carryover (assignment chain replay) ------------------


def replay_assignment_chain(
    old_records: list[dict],
    *,
    new_run_id: str,
    new_generation: str,
    propose: Callable[[OwnerAssignment, CasIntent], CasDecision],
    activate: Callable[[str, int], None],
    committed_step: int = 0,
    proposer_node: int = -1,
) -> OwnerAssignment:
    """Re-establish a promoted ownership map under a NEW run/generation.

    Assignment records are run-scoped (run_id is digested), and every
    mid-run resume rolls the generation and run_id: without carryover the
    resumed fleet's authority is empty, every trainer falls back to
    identity ownership, the promoted holder is silently un-promoted and
    the dead owner is expected again. This helper rebuilds the SAME
    ownership content under the new identity: the identity record first,
    then each promotion re-applied in revision order, so the hardened
    per-transition validation (single block per revision, prev == head
    CAS) holds at every hop exactly as it did originally.

    ``old_records``: to_json_dict() forms of the OLD chain, revisions
    0..N in any order (sorted here). Digests WILL differ (run_id is
    bound); revisions, slot->holder maps and terms are preserved exactly
    — asserted against the old head before returning.

    ``propose``/``activate``: the relay authority ops (RelayAssignmentClient
    .propose / .activate). Idempotent: re-running against an already
    carried-over run succeeds via the store's idempotent re-proposal.
    Returns the new ACTIVE head record.
    """
    from mesh.control.services import require_static_authority
    require_static_authority()  # A1 I-05 / AT-21
    if not old_records:
        raise AssignmentError("empty assignment chain")
    chain = sorted(
        (OwnerAssignment.from_json_dict(r) for r in old_records),
        key=lambda r: r.revision,
    )
    if [r.revision for r in chain] != list(range(len(chain))):
        raise AssignmentError(
            "assignment chain revisions are not contiguous from 0: "
            f"{[r.revision for r in chain]}"
        )
    base = chain[0]
    from mesh.runtime.owner_assignment import (
        derive_node_layout,
        identity_assignment,
        promote_block,
    )

    replayed = identity_assignment(
        run_id=new_run_id,
        generation=new_generation,
        owner_modulus=base.owner_modulus,
        node_span=base.node_span,
        activation_step=base.activation_step,
    )
    head = replayed
    from mesh.runtime.owner_assignment import retire_block

    for old_prev, old_next in zip(chain, chain[1:]):
        # Derive the promotion delta: exactly one checkpoint slot moved
        # (the hardened validator guarantees it for a stored chain).
        moved = [
            slot
            for slot, _ in old_next.checkpoint_slot_to_node
            if old_next.node_of(slot) != old_prev.node_of(slot)
        ]
        # B11 retire hop (fleet-assignment write-back, 2026-09-07): the
        # block keeps its dead node, only its terms advance and it leaves
        # the live sets. A chain that fenced a dead owner before the
        # adoption carries one such revision; replaying it as a promotion
        # is impossible (no holder moves), so it is replayed as a retire.
        retired_now = sorted(
            old_next.retired_slot_set
            - getattr(old_prev, "retired_slot_set", frozenset())
        )
        if not moved and len(retired_now) == 1:
            slot = retired_now[0]
            floor = max(
                old_next.term_of(s) for s in old_next.block_slots(slot)
            )
            head = retire_block(
                head,
                checkpoint_slot=slot,
                activation_step=old_next.activation_step,
                term_floor=floor,
            )
        else:
            if len(moved) != 1:
                raise AssignmentError(
                    f"revision {old_next.revision} moves {len(moved)} blocks; "
                    "a stored chain must move exactly one per revision"
                )
            slot = moved[0]
            # Carry the exact terms forward: promote_block bumps +1, but the
            # old chain may have used a higher term_floor (post-commit retry).
            floor = max(
                old_next.term_of(s) for s in old_next.block_slots(slot)
            )
            head = promote_block(
                head,
                checkpoint_slot=slot,
                new_physical_node=old_next.node_of(slot),
                activation_step=old_next.activation_step,
                term_floor=floor,
                # B14: replay must preserve the OLD record's own node ->
                # composer binding (roster-position blocks like node 18 ->
                # 152-159), never re-derive node_id*span.
                node_layout=derive_node_layout(old_next),
            )
        intent = CasIntent(
            run_id=new_run_id,
            generation=new_generation,
            prev_digest=head.prev_digest,
            candidate_digest=assignment_digest(head),
            proposer_node=int(proposer_node),
            nonce=f"carryover-r{head.revision}",
        )
        decision = propose(head, intent)
        if not decision.won and decision.winner_digest != assignment_digest(
            head
        ):
            raise AssignmentError(
                f"carryover CAS lost at revision {head.revision}: standing "
                f"{decision.winner_digest} != replayed "
                f"{assignment_digest(head)} — the new run already has a "
                "DIFFERENT chain; refusing to fork it"
            )
        activate(assignment_digest(head), int(committed_step))
    old_head = chain[-1]
    # The replayed head must be the SAME ownership content: identical
    # revision, slot->holder map and terms (digests differ by design).
    if (
        head.revision != old_head.revision
        or head.slot_to_holder != old_head.slot_to_holder
        or head.slot_terms != old_head.slot_terms
        or head.checkpoint_slot_to_node != old_head.checkpoint_slot_to_node
        or head.retired_slot_set != old_head.retired_slot_set
    ):
        raise AssignmentError(
            "replayed head diverges from the old chain head: "
            f"rev {head.revision} vs {old_head.revision}, "
            f"holders {head.slot_to_holder} vs {old_head.slot_to_holder}, "
            f"terms {head.slot_terms} vs {old_head.slot_terms}"
        )
    return head
