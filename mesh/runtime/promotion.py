"""Owner-failover promotion: the bank-adoption transaction, pure logic.

Track B5 (RELIABILITY_CAMPAIGN.md) / review arch review section 2,
"Promotion transaction" steps 1-9. One ALREADY-RUNNING learner node
adopts one dead owner node's logical block -- no pack, no restart: the
candidate's resident consumer bank (codes x alpha + carry) IS the
promotion source, verified fresh against the relay high-water catalog
plus at least one peer attestation.

This module is a pure-logic state machine:

    FENCED -> SNAPSHOT -> STAGED -> ESCROWED -> COMMITTED -> ACTIVE

It performs NO I/O. Every transition consumes data structures produced by
the integration layers and returns data structures for them to act on:

- trainer/federated_relora side: bank inventory, master staging report,
  head-reset report, cold-optimizer contract, local install report;
- relay/backbone side: fence report, high-water catalog, attestations,
  escrow receipts, the AssignmentStore CAS decision.

Abort semantics (arch review): any failure BEFORE the assignment CAS
discards staging and leaves the old map untouched (state ABORTED,
``staging_discarded``); failure AFTER the CAS cannot roll back -- the
affected slot terms advance again and another verified replica promotes
(state FAILED_POST_COMMIT, ``HigherTermRetry`` directive).

Round-2 B5+ requirements carried here: the durable per-key promotion head
record shape (assignment digest, term, base, scale, checksum, CID) is
emitted at COMMITTED; the single first-wins CAS decision point is the
``owner_assignment.decide_cas`` rule consumed at ``commit()``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Callable, Iterable

from mesh.runtime.owner_assignment import (
    AssignmentError,
    CasDecision,
    CasIntent,
    OwnerAssignment,
    assignment_digest,
    derive_node_layout,
    node_composer_base,
    promote_block,
    validate_assignment,
)


class PromotionPhase(str, Enum):
    INIT = "init"
    FENCED = "fenced"
    SNAPSHOT = "snapshot"
    STAGED = "staged"
    ESCROWED = "escrowed"
    COMMITTED = "committed"
    ACTIVE = "active"
    ABORTED = "aborted"
    FAILED_POST_COMMIT = "failed_post_commit"
    # Executor RESULT only (never a machine phase): the CAS won and the local
    # install completed, but the relay activation outcome is UNKNOWN (the RPC
    # failed and the authority could not say). Resources stay held, no retry
    # directive is published; the caller resolves the attempt authoritatively
    # (2026-09-23 slot-13 review P0).
    UNRESOLVED = "unresolved"


class PromotionError(RuntimeError):
    """Caller/state contract violation (wrong phase, malformed input)."""


class PromotionAborted(PromotionError):
    """A pre-CAS validation failed; the machine is now ABORTED.

    ``code`` is machine-readable; integration keys its cleanup (discard
    staged masters, release fences, unfreeze slots) off the abort itself,
    never off which validation tripped.
    """

    def __init__(self, code: str, detail: str):
        super().__init__(f"promotion aborted [{code}]: {detail}")
        self.code = code
        self.detail = detail


# ---- inputs: step 1 (failure proof + fencing) ----------------------------


PROOF_LEASE_EXPIRED = "lease_expired"
PROOF_POSITIVE = "positive"


@dataclass(frozen=True)
class FailureProof:
    """Positive evidence the owner node is dead (never mere absence --
    the watcher-absence-never-kills rule applies to promotion too)."""

    dead_node: int
    kind: str  # PROOF_LEASE_EXPIRED | PROOF_POSITIVE
    detail: str
    observed_step: int


@dataclass(frozen=True)
class FenceReport:
    """Relay-side confirmation that the old writer terms are fenced.

    Round-2 B5+: fencing must cover ALL ownership-bearing traffic BEFORE
    mailbox/CAS insert, on EVERY relay (``all_relays``), and the
    promotion must be mutually exclusive with checkpoint cut creation
    (``checkpoint_lock``). ``fenced_terms`` names the exact old term per
    affected slot -- fencing a stale lower term would leave the real term
    live for a zombie to publish under.
    """

    fenced_terms: tuple[tuple[int, int], ...]  # (logical slot, old term)
    relay_acks: int
    all_relays: bool
    checkpoint_lock: bool
    slots_frozen: tuple[int, ...]  # capture/evidence/fold/activation freeze


# ---- inputs: steps 2-3 (bank verification + canonical selection) ---------


@dataclass(frozen=True)
class BankKeyState:
    """The candidate's resident consumer-bank state for one expert key.

    ``assignment_digest``/``writer_term`` bind the observation to the
    PRIOR assignment and the slot's old term: wrong/future-term state
    must never establish the canonical old-term tuple (round-2 B5+)."""

    key: str
    base_version: int
    scale_version: int
    checksum: str
    assignment_digest: str = ""
    writer_term: int = -1
    finite: bool = True
    alphas_positive: bool = True
    repair_required: bool = False
    divergent_tail: bool = False


@dataclass(frozen=True)
class CatalogEntry:
    """Relay high-water record for one key (per-key retained catalog).

    Carries the same (assignment_digest, writer_term) binding as
    BankKeyState; the machine verifies both against the prior assignment."""

    key: str
    base_version: int
    scale_version: int
    checksum: str
    cid: str = ""
    assignment_digest: str = ""
    writer_term: int = -1


@dataclass(frozen=True)
class BankAttestation:
    """One healthy peer's (base, scale, checksum) view of the roster."""

    source_composer: int
    entries: tuple[CatalogEntry, ...]


@dataclass(frozen=True)
class CanonicalSelection:
    """Steps 2-3 output: the unique old-term tuple + promotion targets.

    ``target_base = base + 1`` and ``target_scale = scale`` (promotion
    preserves codes/alphas/carry byte-exactly; only a transaction that
    genuinely changed alphas would bump scale). The WRITER TERM, not a
    fake scale increment, fences resurrection.

    Scale floor (arch review risk #7, "base-only promotion floor"): the
    canonical tuple must DOMINATE every accepted source -- max base AND
    max scale in one source's tuple. Promoting base-only while some
    accepted floor holds a higher scale would publish keyframes below a
    consumer's accepted scale floor: refused as stale at best, silent
    alpha regression at worst. No dominating tuple => the content forked
    => abort, never combine independent maxima.
    """

    key: str
    base_version: int
    scale_version: int
    checksum: str
    target_base: int
    target_scale: int


@dataclass(frozen=True)
class SnapshotOutcome:
    selections: tuple[CanonicalSelection, ...]
    attestation_count: int


# ---- inputs: steps 4-6 (staging, cold optimizer, head reset) -------------


@dataclass(frozen=True)
class MasterStagingEntry:
    """Owner master reconstructed from the deployed function for one key.

    ``source_checksum`` must equal the canonical checksum: the staged
    master is codes x alpha + decoded carry of EXACTLY the canonical
    content. ``requantized`` must be False -- requantizing would change
    the deployed function the fleet is already training against.
    """

    key: str
    source_checksum: str
    master_digest: str
    carry_preserved: bool = True
    requantized: bool = False


# The forced head-generation reset must clear ALL owner-private and
# adapter-head state exactly once (arch review step 6 / risk #8: persistent
# heads replaying pre-term evidence). Integration reports what it cleared;
# the machine refuses a partial clear.
REQUIRED_RESET_DOMAINS: frozenset[str] = frozenset(
    {
        "adapter_factors",
        "adapter_optimizer",
        "wire_references",
        "residuals",
        "snapshots",
        "prepared_evidence",
        "refusal_state",
        "consumed_sequences",
        "error_feedback",
        "owner_factor_anchors",
        "pending_full_targets",
        "outer_momentum",
        "gradient_accumulation",
    }
)


@dataclass(frozen=True)
class HeadResetReport:
    """``watermark`` is the enforcement of exactly-once: it must equal the
    bundle's restart_watermark and exceed every pre-promotion watermark
    the context knows (a bare caller boolean proves nothing)."""

    keys: tuple[str, ...]
    reset_once: bool
    cleared_domains: frozenset[str]
    watermark: int = -1


@dataclass(frozen=True)
class ColdOptimizerContract:
    """Step 5: unreplicated owner-private state is cold by CONTRACT.

    The dead owner's FP32 residual beyond canonical carry and its
    optimizer moments are gone; promotion preserves the deployed
    function, not the optimization trajectory. Pretending otherwise
    (nonzero moments, no rewarm) would train the adopted block with
    fabricated curvature state.
    """

    moments_zero: bool
    steps_zero: bool
    rewarm_active: bool
    source: str  # must be "cold"


@dataclass(frozen=True)
class LocalInstallEntry:
    """Locally installed (base, scale) for one key on the candidate.

    Must EQUAL the promotion targets, with the canonical checksum and the
    NEW writer term bound — "greater or equal" would let a local (12,10)
    pass while (7,3) publishes."""

    key: str
    base_version: int
    scale_version: int
    checksum: str = ""
    writer_term: int = -1


@dataclass(frozen=True)
class StagingBundle:
    """Everything the trainer must prove before keyframes may publish."""

    masters: tuple[MasterStagingEntry, ...]
    head_reset: HeadResetReport
    cold_optimizer: ColdOptimizerContract
    # Base AND scale floors installed LOCALLY before publication (risk
    # #7): an outbound-only version jump leaves the candidate's own bank
    # below the versions it publishes, so its next capture emits evidence
    # against content the fleet no longer runs.
    local_install: tuple[LocalInstallEntry, ...]
    source_step: int
    # Strictly above every pre-promotion watermark (trainer computes it);
    # forces every consumer's adapter restart so pre-term heads die.
    restart_watermark: int


@dataclass(frozen=True)
class PromotionKeyframeSpec:
    """One cut-bound promotion keyframe (built at STAGED, escrowed next).

    ``base_from = -1``: a keyframe, not a patch -- consumers at ANY base
    re-root onto it. Carries the NEW writer term and the forced restart
    watermark; content (codes/alphas/carry) is byte-identical to the
    canonical tuple, so ``checksum`` stays the canonical checksum.
    """

    key: str
    logical_slot: int
    base_from: int
    target_base: int
    target_scale: int
    checksum: str
    writer_term: int
    source_composer: int
    source_step: int
    restart_watermark: int
    master_digest: str = ""


# ---- inputs: steps 7-9 (escrow, CAS, activation) -------------------------


@dataclass(frozen=True)
class EscrowReceipt:
    """Durability receipt for one escrowed promotion keyframe.

    CID + content checksum alone cannot distinguish the base-7/term-1
    promotion frame from an old base-6/term-0 keyframe of the same
    content: the receipt must bind the full promotion identity —
    (assignment_digest, writer_term, base, scale, restart watermark,
    master digest) — and the machine verifies every field."""

    key: str
    cid: str
    replicas: int
    checksum: str
    assignment_digest: str = ""
    writer_term: int = -1
    base_version: int = -1
    scale_version: int = -1
    restart_watermark: int = -1
    master_digest: str = ""


@dataclass(frozen=True)
class EscrowOutcome:
    candidate: OwnerAssignment
    candidate_digest: str
    intent: CasIntent


@dataclass(frozen=True)
class PromotionHeadRecord:
    """Durable per-key promotion head (round-2 B5+ amendment).

    Persisted by the relay side at COMMITTED so a late/restarted node can
    always answer "what is the authoritative head of this key and under
    which assignment/term was it established".
    """

    assignment_digest: str
    key: str
    logical_slot: int
    term: int
    base_version: int
    scale_version: int
    checksum: str
    cid: str
    # The SOURCE content this head relabels (the canonical tuple the promotion
    # re-labelled one base higher): a provisional head of a PENDING that never
    # activated is excluded from a retry's evidence check, its source content
    # never is (-1 = unknown: readers derive base_version - 1 / scale_version).
    source_base: int = -1
    source_scale: int = -1


@dataclass(frozen=True)
class CommitOutcome:
    assignment_digest: str
    head_records: tuple[PromotionHeadRecord, ...]


@dataclass(frozen=True)
class ActivationReport:
    """Step 8: candidate-local install + bind at the safe boundary."""

    completed_step: int
    installed_keys: tuple[str, ...]
    owner_buffers_bound: bool
    all_ranks_agree: bool


@dataclass(frozen=True)
class ActivationOutcome:
    """Step 8-9 output. First ordinary artifact per key MUST be a patch
    ``first_patch_from -> first_patch_to`` (the promoted base to its
    successor); role transitions (CSRDA/checkpoint/presave/governor) move
    at round/cut boundaries via APIs, driven by the integration."""

    assignment_digest: str
    activation_step: int
    first_patch_from: tuple[tuple[str, int], ...]  # (key, target_base)
    first_patch_to: tuple[tuple[str, int], ...]  # (key, target_base + 1)


@dataclass(frozen=True)
class HigherTermRetry:
    """Post-CAS failure directive: promote another verified replica with
    terms strictly above everything this attempt burned."""

    against_digest: str
    checkpoint_slot: int
    term_floor: int


# ---- context -------------------------------------------------------------


@dataclass(frozen=True)
class PromotionContext:
    """Immutable inputs fixed for the whole transaction."""

    run_id: str
    generation: str
    prior: OwnerAssignment
    checkpoint_slot: int  # the logical block being adopted
    dead_node: int  # physical node that held it
    candidate_node: int  # physical learner node adopting it
    key_roster: tuple[str, ...]  # exact expert keys of the block
    key_slots: tuple[tuple[str, int], ...]  # key -> logical slot
    durability_quorum: int = 2
    min_attestations: int = 2
    # Higher-term retry floor (see promote_block); 0 = ordinary +1 bump.
    term_floor: int = 0
    # Physical fleet roster size; 0 = unknown (bound not enforced).
    fleet_node_count: int = 0
    # Highest pre-promotion forced-restart watermark the coordinator has
    # ever issued for this run; the staged watermark must exceed it.
    prior_restart_watermark: int = 0
    # Physical node -> first composer id, as sorted pairs (frozen-dataclass
    # hashable). B14: wrapper generators tile composer blocks by ROSTER
    # POSITION, so the integration must supply the roster's map (e.g.
    # active_assignment.node_composer_layout_from_env()); None falls back
    # to node_id*span inside promote_block, with a loud warning.
    node_layout: tuple[tuple[int, int], ...] | None = None


class PromotionMachine:
    """Drives one block-aligned single promotion. Not thread-safe; the
    integration calls it from one coordinator thread."""

    def __init__(self, context: PromotionContext):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        validate_assignment(context.prior)
        if (context.run_id, context.generation) != (
            context.prior.run_id,
            context.prior.generation,
        ):
            raise PromotionError(
                "context run/generation does not match the prior assignment"
            )
        if context.prior.node_of(context.checkpoint_slot) != context.dead_node:
            raise PromotionError(
                f"checkpoint slot {context.checkpoint_slot} is held by "
                f"physical node "
                f"{context.prior.node_of(context.checkpoint_slot)}, not "
                f"the claimed dead node {context.dead_node}"
            )
        if context.candidate_node == context.dead_node:
            raise PromotionError(
                "candidate node equals the dead node: a rebooted owner "
                "re-joins via the join path, never by self-promotion"
            )
        span = context.prior.node_span
        # B14 residual: composer blocks tile by ROSTER POSITION, so a
        # physical node id resolves to its first composer through the
        # explicit layout — the prior assignment's own bindings (it
        # names the dead node), under the fleet-wide env map
        # (MESH_OWNER_NODE_COMPOSER_MAP, now emitted by the wrapper
        # generator — the only source for a pure-learner candidate the
        # prior does not name), under any context-supplied entries
        # (most explicit wins). node_composer_base keeps the historical
        # node_id*span fallback WITH its loud warning.
        from mesh.runtime.active_assignment import (
            node_composer_layout_from_env,
        )

        node_layout: dict[int, int] = derive_node_layout(context.prior)
        env_layout = node_composer_layout_from_env()
        if env_layout:
            node_layout.update(env_layout)
        if context.node_layout is not None:
            node_layout.update(
                {int(n): int(b) for n, b in context.node_layout}
            )
        candidate_base = node_composer_base(
            context.candidate_node, span, node_layout
        )
        candidate_composers = {
            candidate_base + lane for lane in range(span)
        }
        if candidate_composers & context.prior.holders:
            raise PromotionError(
                "candidate node's composers already hold logical slots; "
                "block-aligned single promotion requires a pure learner"
            )
        if (
            context.fleet_node_count > 0
            and not 0 <= context.candidate_node < context.fleet_node_count
        ):
            raise PromotionError(
                f"candidate node {context.candidate_node} outside the "
                f"fleet roster [0, {context.fleet_node_count})"
            )
        roster = tuple(context.key_roster)
        if not roster:
            raise PromotionError("empty key roster")
        if len(set(roster)) != len(roster):
            raise PromotionError("duplicate keys in roster")
        slots = dict(context.key_slots)
        if set(slots) != set(roster):
            raise PromotionError(
                "key_slots must cover exactly the key roster"
            )
        affected = set(context.prior.block_slots(context.checkpoint_slot))
        bad = {k: s for k, s in slots.items() if s not in affected}
        if bad:
            raise PromotionError(
                f"keys mapped outside the adopted block: {sorted(bad)}"
            )
        uncovered = affected - set(slots.values())
        if uncovered:
            # The roster defines what "complete coverage" means for every
            # later gate; a roster that skips slots would let a one-key
            # promotion self-declare completeness.
            raise PromotionError(
                "key roster must cover every logical slot of the adopted "
                f"block; slots with no keys: {sorted(uncovered)}"
            )
        if context.durability_quorum < 1:
            raise PromotionError("durability_quorum must be >= 1")
        if context.min_attestations < 2:
            # "Full residency does not imply freshness", and one attestor
            # plus the candidate itself is a two-party agreement on a
            # possibly-stale bank: require at least two independent peers.
            raise PromotionError("min_attestations must be >= 2")
        self.context = context
        self.phase = PromotionPhase.INIT
        self.abort_code: str | None = None
        self.abort_detail: str | None = None
        self.staging_discarded = False
        self._affected_slots = tuple(sorted(affected))
        self._slot_of = slots
        self._prior_digest = assignment_digest(context.prior)
        self._node_layout = dict(node_layout)
        dead_base = node_composer_base(
            context.dead_node, span, node_layout
        )
        self._dead_composers = frozenset(
            dead_base + lane for lane in range(span)
        )
        self._candidate_composers = frozenset(candidate_composers)
        self._proof: FailureProof | None = None
        self._selections: dict[str, CanonicalSelection] = {}
        self._keyframes: tuple[PromotionKeyframeSpec, ...] = ()
        self._receipts: dict[str, EscrowReceipt] = {}
        self._master_digests: dict[str, str] = {}
        self._reset_watermark: int = 0
        self._candidate: OwnerAssignment | None = None
        self._intent: CasIntent | None = None
        self._head_records: tuple[PromotionHeadRecord, ...] = ()

    # ---- helpers ---------------------------------------------------------

    @property
    def affected_slots(self) -> tuple[int, ...]:
        return self._affected_slots

    @property
    def candidate(self) -> OwnerAssignment | None:
        return self._candidate

    def _new_term(self, slot: int) -> int:
        return max(
            self.context.prior.term_of(slot) + 1, int(self.context.term_floor)
        )

    def _require_phase(self, *phases: PromotionPhase) -> None:
        if self.phase not in phases:
            raise PromotionError(
                f"transition invalid in phase {self.phase.value} "
                f"(expected {'/'.join(p.value for p in phases)})"
            )

    def _mark_aborted(self, code: str, detail: str) -> None:
        # Pre-CAS only: staging (if any was produced) must be discarded
        # by the integration; the old assignment stays untouched.
        self.phase = PromotionPhase.ABORTED
        self.abort_code = code
        self.abort_detail = detail
        self.staging_discarded = bool(self._selections)

    def _abort(self, code: str, detail: str) -> None:
        self._mark_aborted(code, detail)
        raise PromotionAborted(code, detail)

    def _coverage(self, keys: Iterable[str], what: str) -> None:
        got = set(keys)
        want = set(self.context.key_roster)
        if got != want:
            missing = sorted(want - got)
            extra = sorted(got - want)
            self._abort(
                f"{what}_coverage",
                f"missing={missing[:8]} extra={extra[:8]}",
            )

    # ---- step 1: FENCED --------------------------------------------------

    def fence(self, proof: FailureProof, report: FenceReport) -> None:
        self._require_phase(PromotionPhase.INIT)
        if proof.dead_node != self.context.dead_node:
            raise PromotionError(
                f"failure proof names node {proof.dead_node}, context "
                f"promotes over node {self.context.dead_node}"
            )
        if proof.kind not in (PROOF_LEASE_EXPIRED, PROOF_POSITIVE):
            self._abort(
                "proof_kind",
                f"unknown failure proof kind {proof.kind!r}; promotion "
                "requires lease expiry or positive failure proof",
            )
        fenced = dict(report.fenced_terms)
        expected = {
            s: self.context.prior.term_of(s) for s in self._affected_slots
        }
        if fenced != expected:
            # Fencing the wrong (stale) term leaves the REAL term live:
            # a zombie owner keeps publishing under it unfenced.
            self._abort(
                "fence_terms",
                f"fenced {sorted(fenced.items())} != current "
                f"{sorted(expected.items())}",
            )
        if not report.all_relays or report.relay_acks < 1:
            # Round-2 B5+: fencing on ALL ownership-bearing traffic
            # before mailbox/CAS insert -- a single unfenced relay is a
            # zombie-write path.
            self._abort(
                "fence_incomplete",
                f"relay_acks={report.relay_acks} all_relays="
                f"{report.all_relays}",
            )
        if not report.checkpoint_lock:
            # Promotion/checkpoint mutual exclusion: a cut freezing while
            # the map moves produces a mixed-assignment final.
            self._abort(
                "checkpoint_lock", "checkpoint cut creation not locked"
            )
        if set(report.slots_frozen) != set(self._affected_slots):
            self._abort(
                "freeze_scope",
                f"frozen {sorted(report.slots_frozen)} != affected "
                f"{list(self._affected_slots)} (unaffected slots must "
                "keep running; affected ones must all freeze)",
            )
        self._proof = proof
        self.phase = PromotionPhase.FENCED

    # ---- steps 2-3: SNAPSHOT ---------------------------------------------

    def snapshot(
        self,
        local_bank: Iterable[BankKeyState],
        relay_catalog: Iterable[CatalogEntry],
        attestations: Iterable[BankAttestation],
    ) -> SnapshotOutcome:
        self._require_phase(PromotionPhase.FENCED)
        local = {b.key: b for b in local_bank}
        catalog = {c.key: c for c in relay_catalog}
        atts = list(attestations)
        self._coverage(local, "bank")
        self._coverage(catalog, "catalog")
        if len(atts) < self.context.min_attestations:
            self._abort(
                "attestations",
                f"{len(atts)} < required {self.context.min_attestations}",
            )
        # Attestor identity: distinct healthy OLD-term holders only. The
        # candidate attesting itself (or the dead node, or one peer
        # counted twice) would let a stale bank self-certify.
        sources_seen: set[int] = set()
        for att in atts:
            src = int(att.source_composer)
            if src in sources_seen:
                self._abort(
                    "attestation_duplicate", f"composer {src} attested twice"
                )
            sources_seen.add(src)
            if (
                src not in self.context.prior.holders
                or src in self._dead_composers
                or src in self._candidate_composers
            ):
                self._abort(
                    "attestation_source",
                    f"composer {src} is not a healthy prior-assignment "
                    "holder (dead-node and candidate composers cannot "
                    "attest)",
                )
            self._coverage((e.key for e in att.entries), "attestation")

        def _check_binding(kind: str, key: str, digest: str, term: int):
            # Every observation must be bound to the PRIOR assignment and
            # the slot's OLD writer term; wrong/future-term state must
            # never establish the canonical old-term tuple.
            if str(digest) != self._prior_digest:
                self._abort(
                    f"{kind}_assignment_binding",
                    f"key {key}: record bound to assignment "
                    f"{digest!r}, prior is {self._prior_digest}",
                )
            expected_term = self.context.prior.term_of(self._slot_of[key])
            if int(term) != expected_term:
                self._abort(
                    f"{kind}_term_binding",
                    f"key {key}: record carries writer term {term}, "
                    f"slot's old term is {expected_term}",
                )
        selections: dict[str, CanonicalSelection] = {}
        for key in self.context.key_roster:
            b = local[key]
            if not b.finite:
                self._abort("bank_nonfinite", f"key {key}")
            if not b.alphas_positive:
                self._abort("bank_alphas", f"key {key}")
            if b.repair_required:
                self._abort("bank_repair_required", f"key {key}")
            if b.divergent_tail:
                self._abort("bank_divergent_tail", f"key {key}")
            _check_binding("bank", key, b.assignment_digest, b.writer_term)
            c = catalog[key]
            _check_binding("catalog", key, c.assignment_digest, c.writer_term)
            for att in atts:
                for e in att.entries:
                    if e.key == key:
                        _check_binding(
                            "attestation",
                            key,
                            e.assignment_digest,
                            e.writer_term,
                        )
            # Sources: local + relay high-water + every attestation.
            sources: list[tuple[str, int, int, str]] = [
                ("local", b.base_version, b.scale_version, b.checksum),
                (
                    "catalog",
                    catalog[key].base_version,
                    catalog[key].scale_version,
                    catalog[key].checksum,
                ),
            ]
            for att in atts:
                for e in att.entries:
                    if e.key == key:
                        sources.append(
                            (
                                f"peer{att.source_composer}",
                                e.base_version,
                                e.scale_version,
                                e.checksum,
                            )
                        )
            # Same (base, scale) with different checksum = forked content
            # under one version pair; no version arithmetic can pick a
            # side. Abort, never "prefer local".
            by_version: dict[tuple[int, int], set[str]] = {}
            for _, base, scale, checksum in sources:
                by_version.setdefault((base, scale), set()).add(checksum)
            for (base, scale), sums in by_version.items():
                if len(sums) > 1:
                    self._abort(
                        "checksum_conflict",
                        f"key {key} version ({base},{scale}) has "
                        f"{len(sums)} distinct checksums",
                    )
            base_floor = max(base for _, base, _, _ in sources)
            scale_floor = max(scale for _, _, scale, _ in sources)
            dominating = [
                s
                for s in sources
                if s[1] == base_floor and s[2] == scale_floor
            ]
            if not dominating:
                # Independent maxima from different sources (one has the
                # highest base, another the highest scale): combining
                # them would synthesize content nobody holds.
                self._abort(
                    "no_dominating_tuple",
                    f"key {key}: base floor {base_floor} and scale floor "
                    f"{scale_floor} come from conflicting sources",
                )
            checksum = dominating[0][3]
            canonical = (base_floor, scale_floor, checksum)
            if (b.base_version, b.scale_version, b.checksum) != canonical:
                # Residency is not freshness: the candidate must HOLD the
                # unique high-water tuple. Behind => hydrate, then retry.
                self._abort(
                    "stale_candidate_bank",
                    f"key {key}: local ({b.base_version},"
                    f"{b.scale_version},{b.checksum}) != canonical "
                    f"{canonical}",
                )
            selections[key] = CanonicalSelection(
                key=key,
                base_version=base_floor,
                scale_version=scale_floor,
                checksum=checksum,
                target_base=base_floor + 1,
                target_scale=scale_floor,
            )
        self._selections = selections
        self.phase = PromotionPhase.SNAPSHOT
        return SnapshotOutcome(
            selections=tuple(
                selections[k] for k in self.context.key_roster
            ),
            attestation_count=len(atts),
        )

    # ---- steps 4-6: STAGED -----------------------------------------------

    def stage(self, bundle: StagingBundle) -> tuple[PromotionKeyframeSpec, ...]:
        self._require_phase(PromotionPhase.SNAPSHOT)
        masters = {m.key: m for m in bundle.masters}
        self._coverage(masters, "staging")
        self._coverage(bundle.head_reset.keys, "head_reset")
        installs = {i.key: i for i in bundle.local_install}
        self._coverage(installs, "local_install")
        for key in self.context.key_roster:
            sel = self._selections[key]
            m = masters[key]
            if m.requantized:
                self._abort(
                    "requantized",
                    f"key {key}: staged master was requantized; codes/"
                    "alphas/carry must be preserved byte-exactly",
                )
            if not m.carry_preserved:
                self._abort("carry_dropped", f"key {key}")
            if m.source_checksum != sel.checksum:
                self._abort(
                    "staging_checksum",
                    f"key {key}: staged from {m.source_checksum}, "
                    f"canonical is {sel.checksum}",
                )
            if not m.master_digest:
                # The digest is what escrow receipts and the durable head
                # bind to; a blank one makes reconstruction unattestable.
                self._abort("master_digest_missing", f"key {key}")
            inst = installs[key]
            # Risk #7 + P0-5: the local install must EQUAL the promotion
            # targets exactly — ">= floor" would accept a local (12,10)
            # while (7,3) publishes, i.e. publishing content the
            # candidate does not run.
            if (inst.base_version, inst.scale_version) != (
                sel.target_base,
                sel.target_scale,
            ):
                self._abort(
                    "local_floor",
                    f"key {key}: local install ({inst.base_version},"
                    f"{inst.scale_version}) != promotion targets "
                    f"({sel.target_base},{sel.target_scale})",
                )
            if inst.checksum != sel.checksum:
                self._abort(
                    "local_install_checksum",
                    f"key {key}: installed {inst.checksum!r}, canonical "
                    f"{sel.checksum}",
                )
            new_term = self._new_term(self._slot_of[key])
            if int(inst.writer_term) != new_term:
                self._abort(
                    "local_install_term",
                    f"key {key}: installed under term {inst.writer_term}, "
                    f"promotion term is {new_term}",
                )
            self._master_digests[key] = m.master_digest
        if not bundle.head_reset.reset_once:
            self._abort("head_reset_once", "reset must happen exactly once")
        missing = REQUIRED_RESET_DOMAINS - bundle.head_reset.cleared_domains
        if missing:
            # Any surviving owner-private/adapter-head state replays
            # pre-term evidence into the new head generation (risk #8).
            self._abort(
                "head_reset_partial", f"uncleared domains: {sorted(missing)}"
            )
        cold = bundle.cold_optimizer
        if not (
            cold.moments_zero
            and cold.steps_zero
            and cold.rewarm_active
            and cold.source == "cold"
        ):
            self._abort(
                "cold_optimizer",
                "owner optimizer must be cold (zero moments/steps) with "
                "rewarm active and owner_optimizer_source='cold'",
            )
        floor = max(
            int(self.context.prior_restart_watermark),
            int(bundle.source_step),
            0,
        )
        if int(bundle.restart_watermark) <= floor:
            # Monotonic exactly-once enforcement: the watermark must beat
            # every pre-promotion watermark AND the source step, not
            # merely be positive.
            self._abort(
                "restart_watermark",
                f"forced restart watermark {bundle.restart_watermark} not "
                f"strictly above the pre-promotion floor {floor}",
            )
        if int(bundle.head_reset.watermark) != int(bundle.restart_watermark):
            self._abort(
                "head_reset_watermark",
                f"head reset stamped watermark "
                f"{bundle.head_reset.watermark}, bundle restart watermark "
                f"is {bundle.restart_watermark} — the reset must be bound "
                "to THIS promotion's watermark, not a boolean",
            )
        self._reset_watermark = int(bundle.restart_watermark)
        span = self.context.prior.node_span
        # B14 residual: the candidate's first composer comes from the
        # merged layout captured at __init__ (env roster map + prior
        # bindings), never bare node_id*span — on a roster-position-
        # tiled fleet that arithmetic names ANOTHER node's composers.
        candidate_base = node_composer_base(
            self.context.candidate_node, span, self._node_layout
        )
        keyframes = []
        for key in self.context.key_roster:
            sel = self._selections[key]
            slot = self._slot_of[key]
            block_base = self.context.checkpoint_slot * span
            keyframes.append(
                PromotionKeyframeSpec(
                    key=key,
                    logical_slot=slot,
                    base_from=-1,
                    target_base=sel.target_base,
                    target_scale=sel.target_scale,
                    checksum=sel.checksum,
                    writer_term=self._new_term(slot),
                    source_composer=(
                        candidate_base + (slot - block_base)
                    ),
                    source_step=int(bundle.source_step),
                    restart_watermark=int(bundle.restart_watermark),
                    master_digest=self._master_digests[key],
                )
            )
        self._keyframes = tuple(keyframes)
        self.phase = PromotionPhase.STAGED
        return self._keyframes

    # ---- step 7: ESCROWED ------------------------------------------------

    def escrow(
        self,
        receipts: Iterable[EscrowReceipt],
        *,
        activation_step: int,
        nonce: str,
    ) -> EscrowOutcome:
        self._require_phase(PromotionPhase.STAGED)
        assert self._proof is not None
        if int(activation_step) <= self._proof.observed_step:
            self._abort(
                "activation_step",
                f"activation step {activation_step} not beyond the "
                f"failure-proof step {self._proof.observed_step}",
            )
        # Candidate FIRST: receipts must bind to the candidate assignment
        # digest, so it has to exist before receipt verification.
        _layout = (
            dict(self.context.node_layout)
            if self.context.node_layout is not None
            else None
        )
        try:
            candidate = promote_block(
                self.context.prior,
                checkpoint_slot=self.context.checkpoint_slot,
                new_physical_node=self.context.candidate_node,
                activation_step=int(activation_step),
                term_floor=self.context.term_floor,
                node_layout=_layout,
            )
            if self.context.fleet_node_count > 0:
                validate_assignment(
                    candidate,
                    prev=self.context.prior,
                    fleet_node_count=self.context.fleet_node_count,
                    node_layout=_layout,
                )
        except AssignmentError as exc:
            self._abort("candidate_invalid", str(exc))  # raises
        digest = assignment_digest(candidate)
        got = {r.key: r for r in receipts}
        self._coverage(got, "escrow")
        for key in self.context.key_roster:
            r = got[key]
            sel = self._selections[key]
            if not r.cid:
                self._abort("escrow_cid", f"key {key}: empty CID")
            if r.checksum != sel.checksum:
                self._abort(
                    "escrow_checksum",
                    f"key {key}: escrowed {r.checksum}, canonical "
                    f"{sel.checksum}",
                )
            # Full promotion-identity binding: content checksum alone
            # cannot tell this frame from an old-term keyframe of the
            # same bytes.
            if r.assignment_digest != digest:
                self._abort(
                    "escrow_assignment_binding",
                    f"key {key}: receipt bound to "
                    f"{r.assignment_digest!r}, candidate is {digest}",
                )
            new_term = self._new_term(self._slot_of[key])
            if int(r.writer_term) != new_term:
                self._abort(
                    "escrow_term",
                    f"key {key}: receipt term {r.writer_term}, promotion "
                    f"term is {new_term}",
                )
            if (r.base_version, r.scale_version) != (
                sel.target_base,
                sel.target_scale,
            ):
                self._abort(
                    "escrow_version",
                    f"key {key}: receipt ({r.base_version},"
                    f"{r.scale_version}) != targets ({sel.target_base},"
                    f"{sel.target_scale})",
                )
            if int(r.restart_watermark) != self._reset_watermark:
                self._abort(
                    "escrow_watermark",
                    f"key {key}: receipt watermark {r.restart_watermark} "
                    f"!= staged {self._reset_watermark}",
                )
            if r.master_digest != self._master_digests[key]:
                self._abort(
                    "escrow_master_digest",
                    f"key {key}: receipt master digest "
                    f"{r.master_digest!r} != staged "
                    f"{self._master_digests[key]!r}",
                )
            if r.replicas < self.context.durability_quorum:
                # Escrow BEFORE activation: the promotion keyframe set
                # must survive the candidate dying right after CAS; the
                # ordinary repair pump's retry exhaustion/TTL release
                # explicitly does not apply here.
                self._abort(
                    "escrow_quorum",
                    f"key {key}: {r.replicas} replicas < quorum "
                    f"{self.context.durability_quorum}",
                )
        self._receipts = got
        self._candidate = candidate
        self._intent = CasIntent(
            run_id=self.context.run_id,
            generation=self.context.generation,
            prev_digest=assignment_digest(self.context.prior),
            candidate_digest=digest,
            proposer_node=self.context.candidate_node,
            nonce=str(nonce),
        )
        self.phase = PromotionPhase.ESCROWED
        return EscrowOutcome(
            candidate=candidate, candidate_digest=digest, intent=self._intent
        )

    # ---- step 8a: COMMITTED ----------------------------------------------

    def commit(
        self,
        decision: CasDecision,
        durable_put: Callable[[str, str], None] | None = None,
    ) -> CommitOutcome:
        """CAS decision -> COMMITTED, with durable per-key heads.

        ``durable_put(key, record_json)`` persists one PromotionHeadRecord
        on the relay side and is invoked for EVERY key BEFORE this method
        reports COMMITTED: the external CAS has already won by the time
        we are called, so heads existing only in memory would leave a
        crash window with a durable PENDING assignment but no durable
        heads. If durable_put raises, the machine still moves to
        COMMITTED (the CAS is not revocable) and re-raises — the caller
        MUST then journal/replay the head writes or call
        ``fail_post_commit`` to direct a higher-term retry; it must never
        proceed to activation with unpersisted heads."""
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        self._require_phase(PromotionPhase.ESCROWED)
        assert self._intent is not None and self._candidate is not None
        digest = self._intent.candidate_digest
        if not decision.won or decision.winner_digest != digest:
            # Losing the single first-wins CAS is a PRE-commit failure:
            # discard staging, old map (or the winner's) stands.
            self._abort(
                "cas_lost",
                f"winner={decision.winner_digest} reason={decision.reason}",
            )
        records = []
        for spec in self._keyframes:
            records.append(
                PromotionHeadRecord(
                    assignment_digest=digest,
                    key=spec.key,
                    logical_slot=spec.logical_slot,
                    term=spec.writer_term,
                    base_version=spec.target_base,
                    scale_version=spec.target_scale,
                    checksum=spec.checksum,
                    cid=self._receipts[spec.key].cid,
                    source_base=int(self._selections[spec.key].base_version),
                    source_scale=int(self._selections[spec.key].scale_version),
                )
            )
        self._head_records = tuple(records)
        if durable_put is not None:
            try:
                for rec in self._head_records:
                    durable_put(
                        rec.key,
                        json.dumps(asdict(rec), sort_keys=True),
                    )
            except Exception as exc:
                self.phase = PromotionPhase.COMMITTED
                raise PromotionError(
                    "durable head persistence failed AFTER the assignment "
                    f"CAS won ({exc}); journal/replay the head writes or "
                    "call fail_post_commit — never activate with "
                    "unpersisted heads"
                ) from exc
        self.phase = PromotionPhase.COMMITTED
        return CommitOutcome(
            assignment_digest=digest, head_records=self._head_records
        )

    # ---- steps 8b-9: ACTIVE ----------------------------------------------

    def activate(self, report: ActivationReport) -> ActivationOutcome:
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        self._require_phase(PromotionPhase.COMMITTED)
        assert self._candidate is not None and self._intent is not None
        if int(report.completed_step) < self._candidate.activation_step:
            raise PromotionError(
                f"activation at step {report.completed_step} before the "
                f"model-safe boundary {self._candidate.activation_step}"
            )
        # NOT _coverage/_abort: we are past the CAS, so a failure here is
        # a post-commit failure, never an abort — ABORTED would strand
        # the committed assignment with no fail_post_commit path (P0-7).
        got = set(report.installed_keys)
        want = set(self.context.key_roster)
        if got != want:
            raise PromotionError(
                "activation install incomplete: "
                f"missing={sorted(want - got)[:8]} "
                f"extra={sorted(got - want)[:8]}; the machine stays "
                "COMMITTED — retry activation or fail_post_commit"
            )
        if not report.owner_buffers_bound:
            raise PromotionError(
                "owner buffers must be bound before routing exposes the "
                "candidate as writer"
            )
        if not report.all_ranks_agree:
            raise PromotionError(
                "all local ranks must agree on the installed roster "
                "before activation"
            )
        self.phase = PromotionPhase.ACTIVE
        return ActivationOutcome(
            assignment_digest=self._intent.candidate_digest,
            activation_step=self._candidate.activation_step,
            first_patch_from=tuple(
                (s.key, s.target_base) for s in self._keyframes
            ),
            first_patch_to=tuple(
                (s.key, s.target_base + 1) for s in self._keyframes
            ),
        )

    # ---- failure paths ---------------------------------------------------

    def abort(self, code: str, detail: str) -> None:
        """Integration-driven pre-CAS abort (candidate died, operator
        stop, ...). Does not raise -- the caller already knows. Illegal
        at/after COMMITTED: the map already moved."""
        self._require_phase(
            PromotionPhase.INIT,
            PromotionPhase.FENCED,
            PromotionPhase.SNAPSHOT,
            PromotionPhase.STAGED,
            PromotionPhase.ESCROWED,
        )
        self._mark_aborted(code, detail)

    def fail_post_commit(self, detail: str) -> HigherTermRetry:
        """The candidate failed AFTER the assignment CAS. No rollback:
        the next promotion advances the slot terms past everything this
        attempt burned and adopts from another verified replica.

        Also legal from ACTIVE (2026-09-23 slot-13 incident): the machine
        reaches ACTIVE locally BEFORE the relay ActivateAssignment RPC, so a
        relay activation that is PROVEN not to have landed (the authority
        reports the digest burned/withdrawn -- it can never activate) is the
        same post-commit failure. The caller must establish that proof first:
        an activation whose outcome is unknown, or that landed, is never
        failed here (the executor returns UNRESOLVED / completes it)."""
        self._require_phase(PromotionPhase.COMMITTED, PromotionPhase.ACTIVE)
        assert self._candidate is not None
        self.phase = PromotionPhase.FAILED_POST_COMMIT
        self.abort_code = "post_commit_failure"
        self.abort_detail = detail
        burned = max(
            self._candidate.term_of(s) for s in self._affected_slots
        )
        return HigherTermRetry(
            against_digest=assignment_digest(self._candidate),
            checkpoint_slot=self.context.checkpoint_slot,
            term_floor=burned + 1,
        )


# ---- B12: adoption evidence (relaunch flow parity with snapshot()) --------
#
# The relaunch adoption (ops/20260827/adopt_slot.sh) never runs the live
# in-process transaction, so nothing forced its version floors to sit at
# or above the fleet's real high-water: floors below it RELABEL STALE
# STATE AS NEWER (Review final review B12).  These pure functions give the
# relaunch path the SAME evidence algebra ``snapshot()`` enforces — a
# dominating (base, scale, checksum) tuple across the candidate's bank,
# the relay catalog view, and >=2 healthy prior-holder attestations, with
# the candidate REQUIRED to hold the canonical tuple and the floors
# REQUIRED to ratify at/above it.  The proposal ships the evidence as a
# durable promotion-head record (key ``adoption_evidence_key(slot)``)
# BEFORE the assignment CAS; the relay authority re-verifies it against
# the proposed candidate and its own durable per-key promotion heads and
# refuses a stale bank loudly (server.ProposeAssignment).

ADOPTION_EVIDENCE_SCHEMA = "adoption_evidence:1"


def adoption_evidence_key(checkpoint_slot: int) -> str:
    """Promotion-head key carrying one block adoption's evidence record.

    Namespaced so it can never collide with a real expert wire key."""
    return f"adoption_evidence:slot={int(checkpoint_slot)}"


def _evidence_tuple(value, what: str) -> tuple[int, int, str]:
    try:
        base, scale, checksum = value
        return int(base), int(scale), str(checksum)
    except Exception as exc:  # noqa: BLE001
        raise AssignmentError(
            f"adoption evidence {what} tuple malformed: {value!r} ({exc})"
        ) from None


def _require_catalog_entry(catalog: dict, key: str):
    """C5: the relay-catalog tuple for ``key`` — REQUIRED, never
    defaulted to the candidate's own bank tuple (that collapse let a
    missing catalog self-attest the candidate)."""
    entry = catalog.get(key)
    if entry is None:
        raise AssignmentError(
            f"adoption evidence key {key}: no relay catalog entry — the "
            "high-water view must be REAL for every key of the block "
            "(a missing catalog must never collapse to the candidate)"
        )
    return entry


def block_expert_universe(
    candidate: OwnerAssignment,
    checkpoint_slot: int,
    *,
    moe_layers: int,
    n_experts: int,
) -> frozenset[str]:
    """The COMPLETE expert wire-key universe of one adopted block (C5).

    The real mapping (mesh/runtime/owner_modulus.py +
    join_pack.PackGeometry): wire key ``moe{ordinal}.expert{expert_id}``
    with ``ordinal in [0, moe_layers)`` and ``expert_id in [0,
    n_experts)``; the expert's LOGICAL owner slot is ``expert_id %
    owner_modulus`` and a block covers ``node_span`` consecutive slots
    (``candidate.block_slots``).  Evidence for an adoption must cover
    exactly this set — a subset would let a partially-hydrated candidate
    self-certify only the keys it happens to hold.
    """
    if int(moe_layers) < 1 or int(n_experts) < 1:
        raise AssignmentError(
            "adoption evidence geometry must declare moe_layers >= 1 and "
            f"n_experts >= 1 (got {moe_layers!r}/{n_experts!r})"
        )
    slots = set(candidate.block_slots(int(checkpoint_slot)))
    universe = frozenset(
        f"moe{ordinal}.expert{expert_id}"
        for ordinal in range(int(moe_layers))
        for expert_id in range(int(n_experts))
        if (expert_id % candidate.owner_modulus) in slots
    )
    if not universe:
        raise AssignmentError(
            f"block {int(checkpoint_slot)} owns ZERO experts under "
            f"geometry moe_layers={moe_layers} n_experts={n_experts} "
            f"modulus={candidate.owner_modulus} — geometry and assignment "
            "disagree"
        )
    return universe


def build_adoption_evidence(
    *,
    prior: OwnerAssignment,
    candidate: OwnerAssignment,
    checkpoint_slot: int,
    version_floor: int,
    scale_floor: int,
    bank: dict,
    catalog: dict,
    attestations: dict,
    moe_layers: int,
    n_experts: int,
) -> dict:
    """Assemble + self-verify one adoption's evidence record.

    ``bank``/``catalog``: {expert_key: (base, scale, checksum)} — the
    candidate's resident bank tuples and the relay high-water view.  The
    bank may be the FULL adopter bank report; the evidence selects (and
    REQUIRES) exactly the adopted block's complete key universe from it
    (C5: ``moe_layers``/``n_experts`` declare the expert universe — the
    same geometry the join pack enumerates — and a bank missing ANY of
    the block's keys refuses: partial coverage must never self-certify).
    ``attestations``: {source_composer_id: {expert_key: (b, s, c)}} from
    >=2 distinct healthy PRIOR-holder composers.  Raises AssignmentError
    on any inconsistency (the same refusals the relay applies)."""
    universe = block_expert_universe(
        candidate,
        int(checkpoint_slot),
        moe_layers=int(moe_layers),
        n_experts=int(n_experts),
    )
    missing = sorted(universe - set(bank))
    if missing:
        raise AssignmentError(
            f"candidate bank does not cover the adopted block: "
            f"{len(missing)} of {len(universe)} keys missing "
            f"(first: {missing[:6]}) — hydrate the candidate; evidence "
            "must enumerate the COMPLETE block universe"
        )
    keys = sorted(universe)
    evidence = {
        "schema": ADOPTION_EVIDENCE_SCHEMA,
        "geometry": {
            "moe_layers": int(moe_layers),
            "n_experts": int(n_experts),
        },
        "run_id": str(candidate.run_id),
        "generation": str(candidate.generation),
        "candidate_digest": assignment_digest(candidate),
        "prev_digest": str(candidate.prev_digest),
        "checkpoint_slot": int(checkpoint_slot),
        "writer_term": max(
            int(candidate.term_of(s))
            for s in candidate.block_slots(int(checkpoint_slot))
        ),
        "version_floor": int(version_floor),
        "scale_floor": int(scale_floor),
        "keys": {
            str(k): {
                "candidate": list(_evidence_tuple(bank[k], "bank")),
                # C5: a REAL relay-catalog entry per key — a missing one
                # must never silently collapse to the candidate's own
                # tuple (self-attestation).
                "catalog": list(
                    _evidence_tuple(
                        _require_catalog_entry(catalog, k), "catalog"
                    )
                ),
                "attestations": {
                    str(int(src)): list(
                        _evidence_tuple(view[k], f"attestation[{src}]")
                    )
                    for src, view in sorted(attestations.items())
                    if k in view
                },
            }
            for k in keys
        },
    }
    verify_adoption_evidence(
        evidence, prior=prior, candidate=candidate
    )
    return evidence


def verify_adoption_evidence(
    evidence,
    *,
    prior: OwnerAssignment,
    candidate: OwnerAssignment,
    durable_heads: dict | None = None,
    min_attestations: int = 2,
    content_floor: dict | None = None,
) -> None:
    """Refuse (AssignmentError) unless ``evidence`` proves the candidate
    bank holds the canonical high-water for the adopted block and the
    floors ratify AT OR ABOVE it.

    ``durable_heads``: {expert_key: promotion-head record dict} — the
    relay's own durable truth; evidence claiming versions BELOW a durable
    head is refused (stale bank relabeled newer, the exact B12 hazard).

    ``content_floor``: {expert_key: (base, scale, checksum)} — the
    authority's COMMITTED content floor (verified source content of every
    accepted adoption and of every burned provisional head). Consulted as
    one more source per key: a retry whose excluded provisional heads
    relabelled base-2 content can never be satisfied by base-1 evidence,
    and a same-version checksum fork is refused (2026-09-23 review P0).
    """
    if not isinstance(evidence, dict):
        raise AssignmentError("adoption evidence must be a JSON object")
    if str(evidence.get("schema")) != ADOPTION_EVIDENCE_SCHEMA:
        raise AssignmentError(
            f"adoption evidence schema {evidence.get('schema')!r} "
            f"unsupported (want {ADOPTION_EVIDENCE_SCHEMA!r})"
        )
    digest = assignment_digest(candidate)
    if str(evidence.get("candidate_digest")) != digest:
        raise AssignmentError(
            "adoption evidence is bound to candidate "
            f"{str(evidence.get('candidate_digest'))[:16]!r}, proposal is "
            f"{digest[:16]!r} — evidence must be rebuilt per candidate"
        )
    if str(evidence.get("prev_digest")) != str(candidate.prev_digest):
        raise AssignmentError(
            "adoption evidence prev_digest does not match the candidate "
            "chain"
        )
    slot = int(evidence.get("checkpoint_slot", -1))
    block_slots = candidate.block_slots(slot)
    new_term = max(int(candidate.term_of(s)) for s in block_slots)
    if int(evidence.get("writer_term", -1)) != new_term:
        raise AssignmentError(
            f"adoption evidence writer_term {evidence.get('writer_term')} "
            f"!= the candidate's new block term {new_term}"
        )
    version_floor = int(evidence.get("version_floor", -1))
    scale_floor = int(evidence.get("scale_floor", -1))
    keys = evidence.get("keys")
    if not isinstance(keys, dict) or not keys:
        raise AssignmentError(
            "adoption evidence carries no per-key tuples"
        )
    # C5: the evidence must enumerate the COMPLETE expert universe of the
    # adopted block — count AND exact key set, derived from the declared
    # geometry (span x experts-per-slot via expert_id % owner_modulus,
    # the owner_modulus.py mapping). Anything less lets a
    # partially-hydrated candidate certify only the keys it holds.
    geometry = evidence.get("geometry")
    if not isinstance(geometry, dict):
        raise AssignmentError(
            "adoption evidence declares no expert-universe geometry "
            "({'moe_layers': N, 'n_experts': M}); rebuild it with "
            "build_adoption_evidence — partial-coverage evidence is "
            "refused"
        )
    try:
        _geo_layers = int(geometry.get("moe_layers"))
        _geo_experts = int(geometry.get("n_experts"))
    except (TypeError, ValueError):
        raise AssignmentError(
            f"adoption evidence geometry malformed: {geometry!r}"
        ) from None
    universe = block_expert_universe(
        candidate,
        slot,
        moe_layers=_geo_layers,
        n_experts=_geo_experts,
    )
    got_keys = {str(k) for k in keys}
    if got_keys != universe:
        _missing = sorted(universe - got_keys)
        _extra = sorted(got_keys - universe)
        raise AssignmentError(
            "adoption evidence does not cover the block's expert "
            f"universe: {len(got_keys)} keys != expected "
            f"{len(universe)} (missing {len(_missing)}, first "
            f"{_missing[:6]}; foreign {len(_extra)}, first {_extra[:6]})"
        )
    # Attestor identity: distinct healthy PRIOR-holder composers only —
    # never the dead block's composers (a retired prior already excludes
    # them from .holders) and never the candidate's own composers.
    # Provenance is bound to the CURRENT assignment record: ``prior`` IS
    # the standing durable head this candidate chains onto, so
    # ``prior.holders`` is the live-holder set at proposal time.
    candidate_composers = {
        int(candidate.holder_of(s)) for s in block_slots
    }
    attestors_global: set[int] = set()
    heads = durable_heads or {}
    for key, entry in sorted(keys.items()):
        if not isinstance(entry, dict):
            raise AssignmentError(
                f"adoption evidence key {key}: entry malformed"
            )
        cand_t = _evidence_tuple(entry.get("candidate"), f"{key} candidate")
        cat_t = _evidence_tuple(entry.get("catalog"), f"{key} catalog")
        atts = entry.get("attestations")
        if not isinstance(atts, dict):
            raise AssignmentError(
                f"adoption evidence key {key}: attestations malformed"
            )
        att_tuples: list[tuple[int, tuple[int, int, str]]] = []
        for src, val in atts.items():
            src_id = int(src)
            if src_id not in prior.holders:
                raise AssignmentError(
                    f"adoption evidence key {key}: attestor composer "
                    f"{src_id} is not a live prior-assignment holder "
                    "(dead-block composers cannot attest)"
                )
            if src_id in candidate_composers:
                raise AssignmentError(
                    f"adoption evidence key {key}: the candidate's own "
                    f"composer {src_id} cannot attest its bank"
                )
            att_tuples.append(
                (src_id, _evidence_tuple(val, f"{key} attestation"))
            )
        if len(att_tuples) < int(min_attestations):
            raise AssignmentError(
                f"adoption evidence key {key}: "
                f"{len(att_tuples)} attestations < required "
                f"{int(min_attestations)}"
            )
        attestors_global.update(src for src, _ in att_tuples)
        sources = [cand_t, cat_t] + [t for _, t in att_tuples]
        head = heads.get(key)
        if head is not None:
            try:
                head_t = (
                    int(head["base_version"]),
                    int(head["scale_version"]),
                    str(head["checksum"]),
                )
            except Exception as exc:  # noqa: BLE001
                raise AssignmentError(
                    f"durable promotion head for {key} unparseable: {exc}"
                ) from None
            sources.append(head_t)
        floor = (content_floor or {}).get(key)
        if floor is not None:
            try:
                sources.append((int(floor[0]), int(floor[1]), str(floor[2])))
            except (TypeError, ValueError, IndexError):
                raise AssignmentError(
                    f"committed content floor for {key} unparseable: {floor!r}"
                ) from None
        # One content per version pair (snapshot() parity): a fork under
        # one version admits no version arithmetic.
        by_version: dict[tuple[int, int], set[str]] = {}
        for base, scale, checksum in sources:
            by_version.setdefault((base, scale), set()).add(checksum)
        for (base, scale), sums in by_version.items():
            if len(sums) > 1:
                raise AssignmentError(
                    f"adoption evidence key {key}: version ({base},"
                    f"{scale}) has {len(sums)} distinct checksums"
                )
        base_hw = max(base for base, _, _ in sources)
        scale_hw = max(scale for _, scale, _ in sources)
        if not any(
            base == base_hw and scale == scale_hw
            for base, scale, _ in sources
        ):
            raise AssignmentError(
                f"adoption evidence key {key}: base high-water {base_hw} "
                f"and scale high-water {scale_hw} come from conflicting "
                "sources (no dominating tuple)"
            )
        if (cand_t[0], cand_t[1]) != (base_hw, scale_hw):
            # THE B12 refusal: the candidate bank sits below the attested
            # high-water — promoting it (floors or not) relabels stale
            # state as newer.
            raise AssignmentError(
                f"stale_candidate_bank: key {key}: candidate holds "
                f"({cand_t[0]},{cand_t[1]}), attested high-water is "
                f"({base_hw},{scale_hw}) — hydrate the candidate or pick "
                "a fresher one; floors must never paper over this"
            )
        if version_floor <= base_hw:
            raise AssignmentError(
                f"version_floor {version_floor} does not clear the "
                f"attested base high-water {base_hw} for key {key} "
                "(floor must be strictly above every version the dead "
                "owner ever published)"
            )
        if scale_floor < scale_hw:
            raise AssignmentError(
                f"scale_floor {scale_floor} below the attested scale "
                f"high-water {scale_hw} for key {key}"
            )
    if len(attestors_global) < int(min_attestations):
        raise AssignmentError(
            f"adoption evidence names {len(attestors_global)} distinct "
            f"attestors < required {int(min_attestations)}"
        )
