"""Fold ADMIT classification, split into a PURE function and an on-thread apply (r37 A3).

Why
---
Live owner telemetry (r36, per owner step, training thread):

    relora_async_poll_fold_ms 267 = fold_phase_admit 90 + aggregate 61 + tail 68 + apply 7

r34 moved the TAIL into the sidecar process. The AGGREGATE must stay where it is (GPU math
on device-resident anchors; shipping anchors out of process is strictly worse). That leaves
ADMIT -- `FederatedReLoRAAsyncBridge.commit_evidence_cohort`'s two-pass row classification --
as the next job: sequence/anchor/desync checks, box-row coverage ledgers, overlap eviction,
lineage/checksum admission. Almost all of it is Python over `FederatedHeadEvidence`
MANIFESTS (frozen dataclasses of scalars and int tuples). The only device work inside admit
is `artifact.decode_factor_row(device=cuda)` and the anchor add
`stored_anchor_rows[c] + decoded_delta`, which must stay on the device.

The split
---------
``classify_evidence_rows(rows, policy, ledger)`` is PURE: it takes picklable snapshots (the
rows' manifests, a policy snapshot, and the ledger state admission reads), touches no device,
mutates no coordinator state, prints nothing and returns an ``AdmitDecisions`` plan -- an
ordered list of per-row verdicts plus the EFFECTS (stat bumps, log lines, repair requests,
ledger writes) the caller must perform, in order. It is the ``fold_admit`` sidecar job.

``apply_admit_decisions`` (in federated_relora_async.py, where the bridge lives) runs on the
training thread: it performs the effects in order (ACK/refusal ledgers, ``desync_drops``,
``last_desync_rejected_rows``, overlap evictions) and the device-side anchor reconstruction
for admitted rows.

What is NOT pure
----------------
Two admission outcomes depend on the DECODED row and therefore stay on the thread:

  * a stale-slot re-anchor whose decoded factors are non-finite is refused (-2) -- the
    classifier marks the row ``ADMIT_REANCHOR_CANDIDATE`` and the apply decides;
  * consequently the post-pass-B quorum gates (gate 3 "desync drops re-check" and gate 4
    "overlap drops re-check") can move when such a row flips. They are evaluated on the
    thread by ``finalize_admission`` -- a pure helper over the POST-DECODE admitted set, so
    the two halves can never disagree about the cohort.

Bytes on the wire
-----------------
A ticket carries MANIFESTS ONLY, never payloads: classification never decodes, so shipping
the (rank x width, codec-packed) payload bytes to the child would cost far more than the
classification saves. Worst case per ticket is therefore ``world_size`` manifests plus the
ledger snapshot (O(world_size) ints) -- tens of KB, not the hundreds of MB a payload cohort
would be. See docs/ops/R37_OWNER_LANE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AdmitDecisions",
    "AdmitJobInputs",
    "AdmitLedger",
    "AdmitPolicy",
    "FinalizeResult",
    "RowDecision",
    "admit_ledger_snapshot",
    "admit_policy_snapshot",
    "classify_admit_job",
    "classify_evidence_rows",
    "cohort_witness",
    "finalize_admission",
]

WITNESS_VERSION = "r37a3/1"

# --------------------------------------------------------------------------- verdicts
# Pass A (roster filter): the row never reaches the admission order.
DROP_CAPTURE_POLICY = "drop_capture_policy"        # desync identity
DROP_RESTART_FLOOR = "drop_restart_floor"          # desync identity (+ fork checksum reject)
REJECT_RING_CHECKSUM = "reject_ring_checksum"      # checksum reject (in-ring, wrong content)
DROP_BEYOND_RING = "drop_beyond_ring"              # desync identity (lag exclusion)
REJECT_MISSING_CHECKSUM = "reject_missing_checksum"
REJECT_WRONG_BASE = "reject_wrong_base"
PASS_A_ADMIT = "pass_a_admit"                      # entered by_composer at the current base
PASS_A_REANCHORED = "pass_a_reanchored"            # entered by_composer via the lineage ring

# Pass B (admission order): everything below carries a device action or an eviction.
DROP_BOX_COVERED_COHORT = "drop_box_covered_cohort"        # -2, in-cohort box row covers it
DROP_BOX_COVERED_LEDGER = "drop_box_covered_ledger"        # -2, ledger box row covers it
DROP_DUPLICATE_PARTICIPANT = "drop_duplicate_participant"  # silent (folded via an aggregate)
DROP_GENESIS_DESYNC = "drop_genesis_desync"
DROP_DELTA_DESYNC = "drop_delta_desync"
DROP_AGGREGATE_OVERLAP = "drop_aggregate_overlap"
DROP_AGGREGATE_DESYNC = "drop_aggregate_desync"
DROP_REANCHOR_NONFINITE = "drop_reanchor_nonfinite"   # decided by the apply, re-classified
ADMIT_GENESIS_DELTA = "admit_genesis_delta"
ADMIT_DELTA = "admit_delta"
ADMIT_PREREDUCED = "admit_prereduced"
ADMIT_ABSOLUTE = "admit_absolute"
ADMIT_REANCHOR_CANDIDATE = "admit_reanchor_candidate"      # finite check on the thread

ADMIT_VERDICTS = frozenset({
    ADMIT_GENESIS_DELTA, ADMIT_DELTA, ADMIT_PREREDUCED, ADMIT_ABSOLUTE,
    ADMIT_REANCHOR_CANDIDATE,
})

# Refusal reasons (the whole fold is refused; `commit_evidence_cohort` returns None).
REFUSE_COHORT_SHORT = "cohort_short"
REFUSE_OWNER_MISSING = "owner_missing"

# Effect kinds, executed IN ORDER by the apply.
E_PREPARE_STAT = "prepare_stat"      # (name, value) -> bridge._count_stat(name, value)
E_WIRE_STAT = "wire_stat"            # (name, value) -> bridge._wire_stats[name] += value
E_WIRE_MIRROR = "wire_mirror"        # (wire, attr) -> _wire_stats[wire] = LIVE bridge.<attr>
E_ATTR_ADD = "attr_add"              # (name, delta) -> bridge.<name> += delta   (see _bump)
E_ATTR_MAX = "attr_max"              # (name, value) -> bridge.<name> = max(current, value)
E_PRINT = "print"                    # (text,)
E_REPAIR = "repair"                  # (reason,) -> bridge._request_repair(key, reason)
E_LAG_STRIKES = "lag_strikes"        # (value,) -> bridge._lag_repair_strikes[key] = value
E_DEFER_STREAK = "defer_streak"      # (value,) -> bridge._owner_cohort_defer_streaks[key] = value
E_DEFER_SINK = "defer_sink"          # (streak,) -> repair_request_sink(key) + the stuck line


@dataclass(frozen=True)
class AdmitPolicy:
    """Picklable snapshot of the fold-policy state + the env knobs admission reads."""

    has_policy_state: bool = False
    current_policy_version: int = 0
    committed_version: int = 0
    sealed_policy_version: int = 0
    # (activate_at_tokens, policy_version) in FoldPolicyState.policies order
    activations: tuple[tuple[int, int], ...] = ()
    require_checksum: bool = True
    reanchor_limit: int = 0
    owner_control_variate: bool = False
    lag_repair_strikes: int = 3
    owner_cohort_defer_limit: int = 8
    owner_cohort_defer_raises: bool = False

    def policy_version_at(self, tokens: int) -> int:
        for activate_at, version in reversed(self.activations):
            if int(activate_at) <= int(tokens):
                return int(version)
        return int(self.sealed_policy_version)

    def accepts_capture(self, version: int, tokens: int) -> bool:
        """`FoldPolicyState.accepts_capture`, reproduced from the snapshot."""
        return (int(version) == self.policy_version_at(tokens)
                and int(version) <= int(self.committed_version))


@dataclass(frozen=True)
class AdmitLedger:
    """Picklable snapshot of the owner ledger state the classification reads."""

    key: Any
    world_size: int
    owner: int
    quorum: int
    required_ids: frozenset[int]
    previous_base_version: int
    previous_checksum: str
    current_version: int
    factor_width: int
    run_id: str
    membership_epoch: int
    lineage: tuple[tuple[int, str], ...] = ()
    restart_floor: int = 0
    # Consumed sequence per composer (world_size entries), or None when the owner has no
    # ledger for this key yet (an absent ledger reads -1 for every composer).
    consumed: tuple[int, ...] | None = None
    consumed_sparse: tuple[tuple[int, int], ...] = ()
    stale_slots: frozenset[int] = frozenset()
    box_covered: tuple[tuple[int, int], ...] = ()
    reset_zeroed: tuple[tuple[int, int], ...] = ()
    lag_strikes: int = 0
    owner_defer_streak: int = 0
    # Composers whose DECODED factor row is known non-finite. The classification cannot see
    # a payload, so the first pass leaves this empty and marks stale-slot rows
    # ADMIT_REANCHOR_CANDIDATE; the apply decodes them, and if any is non-finite it
    # re-classifies with them listed here. That matters beyond the row itself: a rejected
    # box row must stop covering its members' own flat rows (Review r1 P1 #1).
    nonfinite_slots: frozenset[int] = frozenset()
    # True when the owner already holds a factor-anchor tensor for this (runtime, expert):
    # without one an anchor_reset row has nothing to stage (the inline path's `stored_anchor_rows
    # is not None` guard, which also gated its anchor_reset_slots_cleared counter).
    has_stored_anchors: bool = False
    counters: dict[str, float] = field(default_factory=dict)

    def expected_sequence(self, composer_id: int) -> int:
        cid = int(composer_id)
        if self.consumed is not None and 0 <= cid < len(self.consumed):
            return int(self.consumed[cid])
        if self.consumed_sparse:
            for scid, sseq in self.consumed_sparse:
                if scid == cid:
                    return int(sseq)
        return -1


@dataclass(frozen=True)
class RowDecision:
    """One row's verdict. ``slot`` is its roster index, ``composer_id`` its slot id."""

    slot: int
    composer_id: int
    verdict: str
    identity: str = ""
    anchor_epoch: int = -1
    snapshot_sequence: int = -1
    stage_anchor_reset: bool = False            # ADMIT_ABSOLUTE: stage the slot's anchor zero
    desync_participants: tuple[int, ...] = ()   # DROP_AGGREGATE_DESYNC names participants


@dataclass
class AdmitDecisions:
    """The classification plan for ONE cohort. Pure output: no device, no bridge state."""

    witness: str = ""
    refusal: str | None = None
    fatal: str | None = None                     # raise this RuntimeError after the effects
    effects: tuple[tuple, ...] = ()
    pass_a: tuple[RowDecision, ...] = ()         # roster order
    order: tuple[RowDecision, ...] = ()          # ADMISSION order
    desync_identities: tuple[str, ...] = ()
    desync_drops: tuple[int, ...] = ()
    checksum_rejected_composers: frozenset[int] = frozenset()
    checksum_rejected_participants: frozenset[int] = frozenset()
    checksum_rejects: int = 0
    cohort_incomplete: bool = False
    cohort_checksum_shortfall: bool = False
    missing_required: frozenset[int] = frozenset()
    admitted: tuple[int, ...] = ()               # slots surviving pass B (pre-finite-check)
    prereduced_slots: frozenset[int] = frozenset()
    rows_classified: int = 0
    # Wall milliseconds the classification took WHERE IT RAN (the sidecar sets it; the
    # synchronous path leaves it 0 and times itself on the training thread instead).
    classify_ms: float = 0.0


@dataclass
class FinalizeResult:
    """Gates 3 and 4 (post-pass-B), evaluated over the POST-DECODE admitted set."""

    refusal: str | None = None
    effects: tuple[tuple, ...] = ()
    cohort_incomplete: bool = False
    cohort_checksum_shortfall: bool = False
    missing_required: frozenset[int] = frozenset()
    pending_refusals: tuple[int, ...] = ()


# --------------------------------------------------------------------- snapshot builders
def admit_policy_snapshot(fold_policy, *, policy_version: int, require_checksum: bool,
                          reanchor_limit: int, owner_control_variate: bool,
                          lag_repair_strikes: int, owner_cohort_defer_limit: int,
                          owner_cohort_defer_raises: bool) -> AdmitPolicy:
    """Freeze a live `FoldPolicyState` (an RLock inside: never picklable) into `AdmitPolicy`."""
    activations: tuple[tuple[int, int], ...] = ()
    sealed_version = 0
    committed = 0
    if fold_policy is not None:
        state = fold_policy.state_dict()
        activations = tuple(
            (int(p["activate_at_tokens"]), int(p["policy_version"])) for p in state["policies"]
        )
        sealed_version = int(state["sealed"]["policy_version"])
        committed = int(state["committed_version"])
    return AdmitPolicy(
        has_policy_state=fold_policy is not None,
        current_policy_version=int(policy_version),
        committed_version=committed,
        sealed_policy_version=sealed_version,
        activations=activations,
        require_checksum=bool(require_checksum),
        reanchor_limit=int(reanchor_limit),
        owner_control_variate=bool(owner_control_variate),
        lag_repair_strikes=int(lag_repair_strikes),
        owner_cohort_defer_limit=int(owner_cohort_defer_limit),
        owner_cohort_defer_raises=bool(owner_cohort_defer_raises),
    )


def admit_ledger_snapshot(bridge, *, key, runtime, expert_id, previous, quorum,
                          required_ids, owner: int, has_stored_anchors: bool,
                          nonfinite_slots=frozenset()) -> AdmitLedger:
    """Freeze the owner ledger rows admission reads. O(world_size); no device access."""
    consumed = bridge._consumed_evidence_sequences.get(key)
    sparse_consumed = (getattr(bridge, "_sparse_consumed_sequences", None) or {}).get(key) or {}
    reset_ledger = getattr(bridge, "_reset_zeroed_generations", None) or {}
    counters = {
        name: float(getattr(bridge, name, 0) or 0)
        for name in ("evidence_base_checksum_rejects", "evidence_missing_checksum_rejects",
                     "evidence_lag_rejected", "evidence_reanchored", "evidence_reanchor_max_lag",
                     "evidence_content_identical_admitted", "owner_cohort_deferrals")
    }
    counters["stale_slot_absolute_reanchors"] = float(
        (getattr(bridge, "_wire_stats", None) or {}).get("stale_slot_absolute_reanchors", 0.0))
    return AdmitLedger(
        key=key,
        world_size=int(bridge.world_size),
        owner=int(owner),
        quorum=int(quorum),
        required_ids=frozenset(int(c) for c in (required_ids or ())),
        previous_base_version=int(previous.base_version),
        previous_checksum=str(previous.checksum),
        current_version=int(runtime.base_versions[expert_id]),
        factor_width=int(bridge.coordinator.factor_width),
        run_id=str(bridge.run_id),
        membership_epoch=int(bridge.membership_epoch),
        lineage=tuple((int(v), str(c)) for v, c in bridge._base_lineage.get(key, ())),
        restart_floor=int(bridge._restart_applied_versions.get(key, 0)),
        consumed=None if consumed is None else tuple(int(v) for v in consumed.tolist()),
        consumed_sparse=tuple(sorted((int(c), int(s)) for c, s in sparse_consumed.items())),
        stale_slots=frozenset(int(c) for c in bridge._stale_anchor_slots.get(key, ())),
        box_covered=tuple(
            (int(c), int(s)) for c, s in sorted(bridge._box_covered_steps.get(key, {}).items())
        ),
        reset_zeroed=tuple(sorted(
            (int(entry[1]), int(generation))
            for entry, generation in reset_ledger.items() if entry[0] == key
        )),
        lag_strikes=int((getattr(bridge, "_lag_repair_strikes", None) or {}).get(key, 0)),
        owner_defer_streak=int(
            (getattr(bridge, "_owner_cohort_defer_streaks", None) or {}).get(key, 0)),
        has_stored_anchors=bool(has_stored_anchors),
        nonfinite_slots=frozenset(int(c) for c in nonfinite_slots),
        counters=counters,
    )


def cohort_witness(rows, ledger: AdmitLedger, policy: AdmitPolicy, *, fold_epoch: int,
                   lineage_epoch: int, apply_generation: int) -> str:
    """The STALENESS WITNESS of one classification.

    A ticket's decisions may be applied ONLY to a cohort whose witness still matches. It
    covers every input of `classify_evidence_rows` that can move while a ticket is in
    flight: the exact row set (identity + payload checksum + every manifest field a verdict
    reads), the ledger rows admission reads, the policy epoch, and the key's fold epoch /
    lineage epoch / apply generation (restart, reseed, lineage reset, a fold that moved the
    masters). A mismatch means SYNCHRONOUS re-classification -- never a stale apply.
    """
    import hashlib

    parts: list[str] = [
        WITNESS_VERSION,
        f"key={getattr(ledger.key, 'wire_key', ledger.key)}",
        f"run={ledger.run_id}:{ledger.membership_epoch}",
        f"base={ledger.previous_base_version}:{ledger.previous_checksum}",
        f"cur={ledger.current_version}",
        f"floor={ledger.restart_floor}",
        f"quorum={ledger.quorum}",
        f"req={sorted(ledger.required_ids)}",
        f"owner={ledger.owner}:{ledger.world_size}:{ledger.factor_width}",
        f"lineage={ledger.lineage}",
        f"consumed={ledger.consumed}",
        f"stale={sorted(ledger.stale_slots)}",
        f"covered={ledger.box_covered}",
        f"reset={ledger.reset_zeroed}",
        f"strikes={ledger.lag_strikes}:{ledger.owner_defer_streak}",
        f"anchors={ledger.has_stored_anchors}",
        f"nonfinite={sorted(ledger.nonfinite_slots)}",
        f"pol={policy.has_policy_state}:{policy.current_policy_version}:"
        f"{policy.committed_version}:{policy.sealed_policy_version}:{policy.activations}",
        f"knobs={policy.require_checksum}:{policy.reanchor_limit}:"
        f"{policy.owner_control_variate}:{policy.lag_repair_strikes}:"
        f"{policy.owner_cohort_defer_limit}:{policy.owner_cohort_defer_raises}",
        f"epoch={int(fold_epoch)}:{int(lineage_epoch)}:{int(apply_generation)}",
    ]
    for slot, manifest in enumerate(rows):
        if manifest is None:
            parts.append(f"{slot}=-")
            continue
        parts.append(
            f"{slot}={manifest.idempotency_key}:{manifest.payload_sha256}:{manifest.semantics}:"
            f"{manifest.base_version}:{manifest.base_checksum}:{manifest.anchor_sequence}:"
            f"{manifest.anchor_epoch}:{manifest.anchor_reset}:{manifest.reset_generation}:"
            f"{manifest.source_step}:{manifest.snapshot_sequence}:{manifest.assignment_count}:"
            f"{manifest.fold_policy_version}:{manifest.fleet_capture_tokens}:"
            f"{manifest.participants}:{manifest.participant_anchor_sequences}:"
            f"{manifest.participant_counts}:{manifest.factor_width}:{manifest.key}:"
            f"{manifest.run_id}:{manifest.membership_epoch}:{manifest.composer_id}"
        )
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------- pure helpers
def _lineage_lookup(lineage: tuple[tuple[int, str], ...], version: int,
                    effects: list[tuple]) -> str | None:
    """`FederatedReLoRAAsyncBridge._lineage_lookup`, pure (its ambiguity stat is an effect)."""
    matches = {str(checksum) for held, checksum in lineage if int(held) == int(version)}
    if len(matches) == 1:
        return next(iter(matches))
    if len(matches) > 1:
        effects.append((E_PREPARE_STAT, "lineage_ambiguous_lookups", 1.0))
    return None


def _participants_of(manifest) -> set[int]:
    parts = manifest.participants
    return {int(p) for p in parts} if parts else {int(manifest.composer_id)}


def _cohort_size(by_composer: dict) -> int:
    return sum(max(1, len(m.participants)) for m in by_composer.values())


def _admitted_participants(by_composer: dict) -> set[int]:
    admitted: set[int] = set()
    for slot_id, manifest in by_composer.items():
        parts = manifest.participants
        if parts:
            admitted.update(int(p) for p in parts)
        else:
            admitted.add(int(slot_id))
    return admitted


def _terminally_dropped_participants(rows, desync_identities) -> set[int]:
    dropped: set[int] = set()
    for manifest in rows:
        if manifest is None:
            continue
        if str(manifest.idempotency_key) not in desync_identities:
            continue
        dropped.update(_participants_of(manifest))
    return dropped


def _cohort_short(*, rows, by_composer: dict, ledger: AdmitLedger, desync_identities,
                  checksum_rejects: int, checksum_rejected_participants,
                  state: dict, effects: list[tuple]) -> bool:
    """`_cohort_short` from the inline path, pure. ``state`` carries the mutable flags."""
    short = _cohort_size(by_composer) < int(ledger.quorum)
    required_ids = set(ledger.required_ids)
    if not short and required_ids:
        admitted = _admitted_participants(by_composer)
        missing = required_ids - admitted
        blocking = (missing - _terminally_dropped_participants(rows, desync_identities)) | (
            required_ids & set(checksum_rejected_participants)
        )
        if not (required_ids & admitted):
            blocking = blocking or set(missing)
        if blocking:
            state["missing_required"] = set(blocking)
            short = True
    if short:
        state["cohort_incomplete"] = True
        if checksum_rejects:
            state["cohort_checksum_shortfall"] = True
        effects.append((E_WIRE_STAT, "cohort_refusals", 1.0))
        if state.get("missing_required"):
            effects.append((E_WIRE_STAT, "cohort_refusals_owner_missing", 1.0))
    return short


# ------------------------------------------------------------------- the pure classifier
def classify_evidence_rows(rows, policy: AdmitPolicy, ledger: AdmitLedger) -> AdmitDecisions:
    """PURE two-pass admission classification -- the ``fold_admit`` sidecar job.

    ``rows`` is the roster of `FederatedHeadEvidenceManifest | None`, one slot per composer,
    in the order `commit_evidence_cohort` received it. No device, no bridge state, no
    printing, no clock: every decision is a function of (rows, policy, ledger).
    """
    effects: list[tuple] = []
    pass_a: list[RowDecision] = []
    order: list[RowDecision] = []
    by_composer: dict[int, Any] = {}
    slot_of: dict[int, int] = {}
    prereduced_slots: set[int] = set()
    checksum_rejects = 0
    checksum_rejected_composers: set[int] = set()
    checksum_rejected_participants: set[int] = set()
    desync_identities: set[str] = set()
    desync_drops: list[int] = []
    counters = dict(ledger.counters)
    lag_strikes = int(ledger.lag_strikes)
    state: dict = {"cohort_incomplete": False, "cohort_checksum_shortfall": False,
                   "missing_required": set()}
    box_covered = {int(c): int(s) for c, s in ledger.box_covered}
    reset_zeroed = {int(c): int(g) for c, g in ledger.reset_zeroed}
    key_wire = getattr(ledger.key, "wire_key", ledger.key)
    rows_classified = sum(1 for row in rows if row is not None)

    def _finish(refusal: str | None, fatal: str | None = None) -> AdmitDecisions:
        return AdmitDecisions(
            refusal=refusal,
            fatal=fatal,
            effects=tuple(effects),
            pass_a=tuple(pass_a),
            order=tuple(order),
            desync_identities=tuple(sorted(desync_identities)),
            desync_drops=tuple(desync_drops),
            checksum_rejected_composers=frozenset(checksum_rejected_composers),
            checksum_rejected_participants=frozenset(checksum_rejected_participants),
            checksum_rejects=int(checksum_rejects),
            cohort_incomplete=bool(state["cohort_incomplete"]),
            cohort_checksum_shortfall=bool(state["cohort_checksum_shortfall"]),
            missing_required=frozenset(int(c) for c in state["missing_required"]),
            admitted=tuple(sorted(by_composer)),
            prereduced_slots=frozenset(prereduced_slots),
            rows_classified=rows_classified,
        )

    def _note_checksum_reject(manifest) -> None:
        checksum_rejected_composers.add(int(manifest.composer_id))
        checksum_rejected_participants.update(_participants_of(manifest))

    def _bump(name: str) -> int:
        """Advance a bridge-global counter. The EFFECT is an INCREMENT, never the absolute
        snapshot value: between the snapshot and the apply (a whole poll, when the
        classification ran in the sidecar) another key's fold can advance the same counter,
        and writing the snapshot back would silently lose its counts (Review r1 P2 #3). The
        returned value is the classification's own view, used only for log gating."""
        counters[name] = float(counters.get(name, 0.0)) + 1.0
        value = int(counters[name])
        effects.append((E_ATTR_ADD, name, 1))
        return value

    # ------------------------------------------------------------------ pass A: the roster
    for slot, manifest in enumerate(rows):
        if manifest is None:
            continue
        identity = str(manifest.idempotency_key)
        composer_id = int(manifest.composer_id)
        if policy.has_policy_state:
            capture_policy_ok = (
                int(manifest.fold_policy_version) <= int(policy.current_policy_version)
                and policy.accepts_capture(manifest.fold_policy_version,
                                           manifest.fleet_capture_tokens)
            )
        else:
            capture_policy_ok = int(manifest.fold_policy_version) == 0
        if not capture_policy_ok:
            desync_identities.add(identity)
            pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                      verdict=DROP_CAPTURE_POLICY, identity=identity))
            continue
        if (manifest.run_id != ledger.run_id
                or manifest.membership_epoch != ledger.membership_epoch
                or manifest.key != ledger.key
                or manifest.factor_width != ledger.factor_width):
            return _finish(None, fatal="incompatible or stale federated head evidence")
        floor = int(ledger.restart_floor)
        if floor and int(manifest.base_version) < floor:
            desync_identities.add(identity)
            floor_candidates = {
                str(checksum) for version, checksum in ledger.lineage
                if int(version) == int(manifest.base_version)
            }
            if (policy.require_checksum and floor_candidates
                    and str(manifest.base_checksum) not in floor_candidates):
                checksum_rejects += 1
                _note_checksum_reject(manifest)
                _bump("evidence_base_checksum_rejects")
            effects.append((E_WIRE_STAT, "restart_floor_rows_dropped", 1.0))
            pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                      verdict=DROP_RESTART_FLOOR, identity=identity))
            continue
        row_lag = int(ledger.current_version) - int(manifest.base_version)
        if (row_lag > 0 and manifest.base_checksum
                and str(manifest.base_checksum) == str(ledger.previous_checksum)):
            _bump("evidence_content_identical_admitted")
            effects.append((E_PREPARE_STAT, "evidence_content_identical_admitted", 1.0))
            row_lag = 0
        if row_lag != 0:
            lineage_checksum = _lineage_lookup(ledger.lineage, int(manifest.base_version), effects)
            in_ring = 0 < row_lag <= int(policy.reanchor_limit) and lineage_checksum is not None
            ring_candidates = {
                str(checksum) for version, checksum in ledger.lineage
                if int(version) == int(manifest.base_version)
            }
            if (0 < row_lag <= int(policy.reanchor_limit) and policy.require_checksum
                    and ring_candidates
                    and (not manifest.base_checksum
                         or str(manifest.base_checksum) not in ring_candidates)):
                checksum_rejects += 1
                _note_checksum_reject(manifest)
                count = _bump("evidence_base_checksum_rejects")
                if count <= 8 or count % 100 == 0:
                    effects.append((E_PRINT,
                        "[wrong-base-evidence] rejected contribution "
                        f"from composer {manifest.composer_id} for "
                        f"{key_wire} at v{manifest.base_version} "
                        f"(lag {row_lag}): sender base checksum "
                        f"{str(manifest.base_checksum)[:12] or '<unstamped>'}"
                        " != lineage "
                        f"{'/'.join(c[:12] for c in sorted(ring_candidates))} "
                        f"(total {count})"))
                pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                          verdict=REJECT_RING_CHECKSUM, identity=identity))
                continue
            if not in_ring:
                desync_identities.add(identity)
                count = _bump("evidence_lag_rejected")
                lag_strikes += 1
                threshold = max(1, int(policy.lag_repair_strikes))
                if lag_strikes >= threshold:
                    lag_strikes = 0
                    effects.append((E_LAG_STRIKES, lag_strikes))
                    effects.append((E_REPAIR, "beyond_ring_lag"))
                else:
                    effects.append((E_LAG_STRIKES, lag_strikes))
                if count <= 8 or count % 100 == 0:
                    effects.append((E_PRINT,
                        "[lag-evidence] excluded contribution from "
                        f"composer {manifest.composer_id} for "
                        f"{key_wire}: base v{manifest.base_version} "
                        f"vs current v{ledger.current_version} (lag {row_lag}, "
                        f"ring {len(ledger.lineage)}, limit {policy.reanchor_limit}; "
                        f"total {count})"))
                pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                          verdict=DROP_BEYOND_RING, identity=identity))
                continue
            count = _bump("evidence_reanchored")
            counters["evidence_reanchor_max_lag"] = float(max(
                int(counters.get("evidence_reanchor_max_lag", 0)), int(row_lag)))
            effects.append((E_ATTR_MAX, "evidence_reanchor_max_lag", int(row_lag)))
            if composer_id in by_composer:
                return _finish(None, fatal="duplicate composer in evidence cohort")
            by_composer[composer_id] = manifest
            slot_of[composer_id] = slot
            pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                      verdict=PASS_A_REANCHORED, identity=identity))
            continue
        if not manifest.base_checksum:
            if policy.require_checksum:
                checksum_rejects += 1
                _note_checksum_reject(manifest)
                count = _bump("evidence_missing_checksum_rejects")
                if count <= 8 or count % 100 == 0:
                    effects.append((E_PRINT,
                        "[unstamped-evidence] rejected contribution "
                        f"from composer {manifest.composer_id} for "
                        f"{key_wire} at v{manifest.base_version}: "
                        "no base checksum "
                        "(MESH_FEDERATED_RELORA_REQUIRE_BASE_CHECKSUM=1;"
                        f" total {count})"))
                pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                          verdict=REJECT_MISSING_CHECKSUM, identity=identity))
                continue
        elif manifest.base_checksum != ledger.previous_checksum:
            checksum_rejects += 1
            _note_checksum_reject(manifest)
            count = _bump("evidence_base_checksum_rejects")
            if count <= 8 or count % 100 == 0:
                effects.append((E_PRINT,
                    "[wrong-base-evidence] rejected contribution from "
                    f"composer {manifest.composer_id} for {key_wire} "
                    f"at v{manifest.base_version}: sender base checksum "
                    f"{manifest.base_checksum[:12]} != authoritative "
                    f"{ledger.previous_checksum[:12]} (total {count})"))
            pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                      verdict=REJECT_WRONG_BASE, identity=identity))
            continue
        if composer_id in by_composer:
            return _finish(None, fatal="duplicate composer in evidence cohort")
        by_composer[composer_id] = manifest
        slot_of[composer_id] = slot
        pass_a.append(RowDecision(slot=slot, composer_id=composer_id,
                                  verdict=PASS_A_ADMIT, identity=identity))

    # -------------------------------------------------------- gate 1: numeric + coverage
    if _cohort_short(rows=rows, by_composer=by_composer, ledger=ledger,
                     desync_identities=desync_identities, checksum_rejects=checksum_rejects,
                     checksum_rejected_participants=checksum_rejected_participants,
                     state=state, effects=effects):
        return _finish(REFUSE_COHORT_SHORT)
    # ----------------------------------------------------- gate 2: owner-CV missing owner
    if policy.owner_control_variate and int(ledger.owner) not in by_composer:
        state["cohort_incomplete"] = True
        state["missing_required"] = set(state["missing_required"]) | {int(ledger.owner)}
        effects.append((E_WIRE_STAT, "cohort_refusals", 1.0))
        effects.append((E_WIRE_STAT, "cohort_refusals_owner_missing", 1.0))
        count = _bump("owner_cohort_deferrals")
        # Mirror the LIVE attribute after the increment, never the snapshot (Review round 2,
        # P2 #2): other keys advance this bridge-global counter while a ticket is in flight.
        effects.append((E_WIRE_MIRROR, "owner_cohort_deferrals", "owner_cohort_deferrals"))
        if count <= 8 or count % 100 == 0:
            effects.append((E_PRINT,
                "[owner-cohort-defer] owner row absent for "
                f"{key_wire} (owner={ledger.owner}, deferral {count}); "
                "fold skipped this poll, waiting for owner recapture"))
        streak = int(ledger.owner_defer_streak) + 1
        effects.append((E_DEFER_STREAK, streak))
        if streak == max(1, int(policy.owner_cohort_defer_limit)):
            effects.append((E_DEFER_SINK, streak))
        if policy.owner_cohort_defer_raises:
            return _finish(REFUSE_OWNER_MISSING,
                           fatal="owner-full evidence cohort is missing its owner")
        return _finish(REFUSE_OWNER_MISSING)

    # ------------------------------------------------- pass B: the admission order proper
    admitted_aggregate_participants: set[int] = set()
    admitted_rows: set[int] = set()          # mirrors client_rows_by_composer's key set
    admission_order = sorted(
        tuple(by_composer.items()),
        key=lambda kv: 0 if kv[1].semantics == "delta_prereduced" else (
            1 if kv[1].participants else 2),
    )
    for composer_id, row_manifest in admission_order:
        if composer_id not in by_composer:
            continue
        slot = slot_of[composer_id]
        identity = str(row_manifest.idempotency_key)

        def _decide(verdict: str, **extra) -> RowDecision:
            return RowDecision(slot=slot, composer_id=int(composer_id), verdict=verdict,
                               identity=identity, **extra)

        covered = set(admitted_aggregate_participants)
        for other_id, other in by_composer.items():
            if (int(other_id) in admitted_rows and other.semantics != "delta_prereduced"
                    and other.participants):
                covered.update(int(pp) for pp in other.participants)
        covered_step_now = int(box_covered.get(int(composer_id), -1))
        for other_id, other in by_composer.items():
            if (int(other_id) != int(composer_id) and int(other_id) in admitted_rows
                    and other.semantics != "delta_prereduced"
                    and int(composer_id) in other.participants):
                covered_step_now = max(covered_step_now, int(other.source_step))
        if (row_manifest.semantics != "delta_prereduced" and not row_manifest.participants
                and int(composer_id) != int(ledger.owner) and covered_step_now >= 0
                and int(row_manifest.source_step) <= covered_step_now):
            desync_drops.append(int(composer_id))
            desync_identities.add(identity)
            by_composer.pop(composer_id)
            effects.append((E_WIRE_STAT, "box_covered_rows_refused", 1.0))
            order.append(_decide(DROP_BOX_COVERED_COHORT))
            continue
        if (row_manifest.semantics != "delta_prereduced" and not row_manifest.participants
                and int(composer_id) in covered and int(composer_id) != int(ledger.owner)):
            by_composer.pop(composer_id)
            effects.append((E_WIRE_STAT, "duplicate_participant_rows_dropped", 1.0))
            order.append(_decide(DROP_DUPLICATE_PARTICIPANT))
            continue
        if row_manifest.semantics == "delta":
            row_anchor = int(row_manifest.anchor_sequence)
            if row_anchor == -2:
                if (ledger.expected_sequence(composer_id) != -1
                        or composer_id in ledger.stale_slots):
                    desync_identities.add(identity)
                    desync_drops.append(composer_id)
                    by_composer.pop(composer_id)
                    order.append(_decide(DROP_GENESIS_DESYNC))
                    continue
                effects.append((E_WIRE_STAT, "genesis_anchored_deltas", 1.0))
                admitted_rows.add(int(composer_id))
                order.append(_decide(ADMIT_GENESIS_DELTA,
                                     anchor_epoch=int(row_manifest.anchor_epoch)))
                continue
            if (row_anchor != ledger.expected_sequence(composer_id)
                    or composer_id in ledger.stale_slots):
                desync_identities.add(identity)
                desync_drops.append(composer_id)
                by_composer.pop(composer_id)
                order.append(_decide(DROP_DELTA_DESYNC))
                continue
            admitted_rows.add(int(composer_id))
            order.append(_decide(ADMIT_DELTA))
        elif row_manifest.semantics == "delta_prereduced":
            if any(int(pp) in admitted_aggregate_participants
                   for pp in row_manifest.participants):
                desync_identities.add(identity)
                by_composer.pop(composer_id)
                effects.append((E_WIRE_STAT, "overlapping_aggregates_dropped", 1.0))
                order.append(_decide(DROP_AGGREGATE_OVERLAP))
                continue
            mismatched = [
                int(participant)
                for participant, anchor_sequence in zip(
                    row_manifest.participants,
                    row_manifest.participant_anchor_sequences, strict=True)
                if int(anchor_sequence) != ledger.expected_sequence(participant)
                and not (int(anchor_sequence) == -2
                         and ledger.expected_sequence(participant) == -1)
            ]
            if mismatched:
                desync_drops.extend(mismatched)
                desync_identities.add(identity)
                by_composer.pop(composer_id)
                order.append(_decide(DROP_AGGREGATE_DESYNC,
                                     desync_participants=tuple(mismatched)))
                continue
            admitted_rows.add(int(composer_id))
            prereduced_slots.add(int(composer_id))
            admitted_aggregate_participants.update(int(pp) for pp in row_manifest.participants)
            order.append(_decide(ADMIT_PREREDUCED))
        else:
            covered_step = box_covered.get(int(composer_id))
            if covered_step is not None and int(row_manifest.source_step) <= int(covered_step):
                desync_drops.append(int(composer_id))
                desync_identities.add(identity)
                by_composer.pop(composer_id)
                effects.append((E_WIRE_STAT, "box_covered_rows_refused", 1.0))
                order.append(_decide(DROP_BOX_COVERED_LEDGER))
                continue
            if composer_id in ledger.stale_slots and not row_manifest.anchor_reset:
                if int(composer_id) in ledger.nonfinite_slots:
                    # WIRE-CORRUPT re-anchor (Review b019 round-4 H1): the sender's encoder
                    # refuses non-finite rows, so this one can never be useful. Terminal by
                    # identity, -2 to the sender, and -- crucially -- it stops covering
                    # anything: every later row is classified without it.
                    desync_identities.add(identity)
                    desync_drops.append(int(composer_id))
                    by_composer.pop(composer_id)
                    effects.append(
                        (E_WIRE_STAT, "stale_slot_reanchor_nonfinite_rejected", 1.0))
                    order.append(_decide(DROP_REANCHOR_NONFINITE))
                    continue
                # Consumed as a zero-contribution RE-ANCHOR: excluded from the merge mask,
                # anchor staged to the row, staleness cleared, sender ACKed.
                admitted_rows.add(int(composer_id))
                counters["stale_slot_absolute_reanchors"] = float(
                    counters.get("stale_slot_absolute_reanchors", 0.0)) + 1.0
                n_reanchor = float(counters["stale_slot_absolute_reanchors"])
                effects.append((E_WIRE_STAT, "stale_slot_absolute_reanchors", 1.0))
                if n_reanchor <= 8.0 or n_reanchor % 100.0 == 0.0:
                    effects.append((E_PRINT,
                        "[stale-slot-reanchor] "
                        f"{key_wire} composer {int(composer_id)}: "
                        "plain absolute on a node-row-staled slot "
                        "consumed as a zero-contribution re-anchor "
                        f"(seq {int(row_manifest.snapshot_sequence)}; "
                        f"total {int(n_reanchor)})"))
                order.append(_decide(ADMIT_REANCHOR_CANDIDATE,
                                     snapshot_sequence=int(row_manifest.snapshot_sequence)))
                continue
            already_zeroed = False
            if row_manifest.anchor_reset:
                generation = int(getattr(row_manifest, "reset_generation", -1))
                already_zeroed = (generation >= 0
                                  and reset_zeroed.get(int(composer_id)) == generation)
            stage_reset = bool(row_manifest.anchor_reset and not already_zeroed
                               and ledger.has_stored_anchors)
            if stage_reset:
                effects.append((E_WIRE_STAT, "anchor_reset_slots_cleared", 1.0))
            admitted_rows.add(int(composer_id))
            order.append(_decide(ADMIT_ABSOLUTE, stage_anchor_reset=stage_reset))
    return _finish(None)


def finalize_admission(*, rows, by_composer: dict, ledger: AdmitLedger, policy: AdmitPolicy,
                       desync_identities, desync_drops, checksum_rejects: int,
                       checksum_rejected_participants, desync_print_lines: float,
                       desync_drop_total: float, current_version: int) -> FinalizeResult:
    """Gates 3 and 4 over the POST-DECODE admitted set (pure; run on the training thread).

    Gate 3: a cohort that dropped rows for reference desync queues their -2 refusals, prints
    once (bounded at 50 lines), and refuses when the drops took it below quorum or removed
    the owner. Gate 4: overlap drops shrink the cohort WITHOUT entering ``desync_drops``, so
    the quorum is re-checked unconditionally (Review review 7, G2).
    """
    effects: list[tuple] = []
    state: dict = {"cohort_incomplete": False, "cohort_checksum_shortfall": False,
                   "missing_required": set()}
    pending: tuple[int, ...] = ()
    owner_missing = policy.owner_control_variate and int(ledger.owner) not in by_composer

    def _result(refusal: str | None) -> FinalizeResult:
        return FinalizeResult(
            refusal=refusal,
            effects=tuple(effects),
            cohort_incomplete=bool(state["cohort_incomplete"]) or refusal is not None,
            cohort_checksum_shortfall=bool(state["cohort_checksum_shortfall"]),
            missing_required=frozenset(int(c) for c in state["missing_required"]),
            pending_refusals=pending,
        )

    if desync_drops:
        pending = tuple(int(c) for c in desync_drops)
        total = float(desync_drop_total) + float(len(desync_drops))
        effects.append((E_WIRE_STAT, "evidence_reference_desync_drops", float(len(desync_drops))))
        if float(desync_print_lines) < 50.0:
            effects.append((E_WIRE_STAT, "desync_print_lines", 1.0))
            effects.append((E_PRINT,
                "[federated-relora] dropped desynced delta evidence for "
                f"{getattr(ledger.key, 'wire_key', ledger.key)} v{int(current_version)} "
                f"from composers {list(desync_drops)}; they will resync with "
                f"absolute rows. Total {int(total)}."))
        short = _cohort_short(rows=rows, by_composer=by_composer, ledger=ledger,
                              desync_identities=desync_identities,
                              checksum_rejects=checksum_rejects,
                              checksum_rejected_participants=checksum_rejected_participants,
                              state=state, effects=effects)
        if short or owner_missing:
            return _result(REFUSE_COHORT_SHORT if short else REFUSE_OWNER_MISSING)
    short = _cohort_short(rows=rows, by_composer=by_composer, ledger=ledger,
                          desync_identities=desync_identities,
                          checksum_rejects=checksum_rejects,
                          checksum_rejected_participants=checksum_rejected_participants,
                          state=state, effects=effects)
    if short or owner_missing:
        return _result(REFUSE_COHORT_SHORT if short else REFUSE_OWNER_MISSING)
    return _result(None)


# ------------------------------------------------------------------- the sidecar job
@dataclass(frozen=True)
class AdmitJobInputs:
    """The picklable payload of a ``fold_admit`` ticket (r37 A3).

    MANIFESTS ONLY -- no payload bytes, no tensors, no device handles, nothing holding a
    lock. ``witness`` is echoed back on the decisions so a result can never be applied to a
    cohort it was not computed for (the pipeline already matches the ticket sequence; this
    catches the case where the COHORT moved while the ticket was in flight).

    ``admission_bytes`` is the pipeline's byte budget charge. It is MEASURED, not estimated
    (Review round 2, P2 #1: a structural estimate was not an upper bound and ignored the
    policy history): the snapshot is pickled once on the training thread -- ~50 us at 15 KiB
    -- and a slack allowance is added for the frame the pipeline builds around it.
    """

    rows: tuple
    policy: AdmitPolicy
    ledger: AdmitLedger
    witness: str
    admission_bytes: int = 0

    FRAME_SLACK_BYTES = 4096      # the pipeline's own job frame around these inputs

    @staticmethod
    def estimate_bytes(rows, ledger: AdmitLedger, policy: AdmitPolicy | None = None,
                       witness: str = "") -> int:
        """The ticket's wire size, measured. Falls back to a deliberately generous
        structural bound only if the snapshot cannot be pickled here (it always can -- the
        pipeline would refuse the submit otherwise)."""
        import pickle

        try:
            return int(len(pickle.dumps((rows, policy, ledger, witness),
                                        protocol=pickle.HIGHEST_PROTOCOL))
                       + AdmitJobInputs.FRAME_SLACK_BYTES)
        except Exception:  # noqa: BLE001 - budget accounting must never sink a fold
            per_row = 2048 + 64 * int(ledger.world_size)
            return int(AdmitJobInputs.FRAME_SLACK_BYTES
                       + per_row * max(1, sum(1 for r in rows if r is not None))
                       + 256 * int(ledger.world_size) + 256 * len(ledger.lineage)
                       + 256 * len((policy.activations if policy is not None else ())))


def classify_admit_job(inputs: AdmitJobInputs) -> AdmitDecisions:
    """The registered ``fold_admit`` sidecar entry point: pure classification, witness echoed."""
    import time

    t0 = time.perf_counter()
    decisions = classify_evidence_rows(inputs.rows, inputs.policy, inputs.ledger)
    decisions.witness = str(inputs.witness)
    decisions.classify_ms = (time.perf_counter() - t0) * 1000.0
    return decisions
