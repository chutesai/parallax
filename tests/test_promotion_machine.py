"""Promotion transaction state machine (track B5, arch review steps 1-9).

Drill geometry: C=80/OWNER_MODULUS=80/NODE_SPAN=8; dead physical node 9
(logical slots 72..79, checkpoint slot 9) adopted by learner node 10
(physical composers 80..87). Keys are synthetic wire keys mapped onto the
block's logical slots.
"""

import dataclasses
import json

import pytest

from mesh.runtime.owner_assignment import (
    AssignmentStatus,
    CasDecision,
    activate_record,
    assignment_digest,
    decide_cas,
    identity_assignment,
    pending_record,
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
    EscrowReceipt,
    FailureProof,
    FenceReport,
    HeadResetReport,
    LocalInstallEntry,
    MasterStagingEntry,
    PromotionAborted,
    PromotionContext,
    PromotionError,
    PromotionMachine,
    PromotionPhase,
    StagingBundle,
)

RUN = "p8b-51e920260827b011"
GEN = "b012"
MODULUS = 80
SPAN = 8
DEAD_NODE = 9
CANDIDATE = 10
SLOTS = tuple(range(72, 80))
# Two keys per slot (layers 0 and 1) -- exercises per-slot term fanout.
KEYS = tuple(f"l{layer}.e{slot}" for slot in SLOTS for layer in (0, 1))
KEY_SLOTS = tuple(
    (f"l{layer}.e{slot}", slot) for slot in SLOTS for layer in (0, 1)
)
KEY_SLOT = dict(KEY_SLOTS)
STEP = 2304  # paused-fleet committed step
FLEET_NODES = 20


def _prior():
    return identity_assignment(
        run_id=RUN,
        generation=GEN,
        owner_modulus=MODULUS,
        node_span=SPAN,
        activation_step=0,
    )


def _context(prior=None, **kw):
    args = dict(
        run_id=RUN,
        generation=GEN,
        prior=prior or _prior(),
        checkpoint_slot=DEAD_NODE,
        dead_node=DEAD_NODE,
        candidate_node=CANDIDATE,
        key_roster=KEYS,
        key_slots=KEY_SLOTS,
        durability_quorum=2,
        min_attestations=2,
        fleet_node_count=FLEET_NODES,
    )
    args.update(kw)
    return PromotionContext(**args)


def _proof(step=STEP):
    return FailureProof(
        dead_node=DEAD_NODE,
        kind=PROOF_POSITIVE,
        detail="node 9 SSH dead + relay lease expired",
        observed_step=step,
    )


def _fence(prior=None):
    prior = prior or _prior()
    return FenceReport(
        fenced_terms=tuple((s, prior.term_of(s)) for s in SLOTS),
        relay_acks=2,
        all_relays=True,
        checkpoint_lock=True,
        slots_frozen=SLOTS,
    )


def _bank(base=6, scale=3, prior=None, **kw):
    prior = prior or _prior()
    d = assignment_digest(prior)
    return tuple(
        BankKeyState(
            key=k,
            base_version=base,
            scale_version=scale,
            checksum=f"H:{k}:{base}:{scale}",
            assignment_digest=d,
            writer_term=prior.term_of(KEY_SLOT[k]),
            **kw,
        )
        for k in KEYS
    )


def _catalog(base=6, scale=3, prior=None):
    prior = prior or _prior()
    d = assignment_digest(prior)
    return tuple(
        CatalogEntry(
            key=k,
            base_version=base,
            scale_version=scale,
            checksum=f"H:{k}:{base}:{scale}",
            cid=f"cid:{k}",
            assignment_digest=d,
            writer_term=prior.term_of(KEY_SLOT[k]),
        )
        for k in KEYS
    )


def _attestation(base=6, scale=3, composer=40, prior=None):
    prior = prior or _prior()
    d = assignment_digest(prior)
    return BankAttestation(
        source_composer=composer,
        entries=tuple(
            CatalogEntry(
                key=k,
                base_version=base,
                scale_version=scale,
                checksum=f"H:{k}:{base}:{scale}",
                assignment_digest=d,
                writer_term=prior.term_of(KEY_SLOT[k]),
            )
            for k in KEYS
        ),
    )


def _atts(base=6, scale=3, prior=None):
    # min_attestations=2: two distinct healthy old-term holders.
    return [
        _attestation(base, scale, composer=40, prior=prior),
        _attestation(base, scale, composer=41, prior=prior),
    ]


def _bundle(selections, watermark=STEP + 1, install_bump=(0, 0), term=1):
    by_key = {s.key: s for s in selections}
    return StagingBundle(
        masters=tuple(
            MasterStagingEntry(
                key=k,
                source_checksum=by_key[k].checksum,
                master_digest=f"M:{k}",
            )
            for k in KEYS
        ),
        head_reset=HeadResetReport(
            keys=KEYS,
            reset_once=True,
            cleared_domains=frozenset(REQUIRED_RESET_DOMAINS),
            watermark=watermark,
        ),
        cold_optimizer=ColdOptimizerContract(
            moments_zero=True,
            steps_zero=True,
            rewarm_active=True,
            source="cold",
        ),
        local_install=tuple(
            LocalInstallEntry(
                key=k,
                base_version=by_key[k].target_base + install_bump[0],
                scale_version=by_key[k].target_scale + install_bump[1],
                checksum=by_key[k].checksum,
                writer_term=term,
            )
            for k in KEYS
        ),
        source_step=STEP,
        restart_watermark=watermark,
    )


def _candidate(
    prior=None, node=CANDIDATE, activation_step=STEP + 32, floor=0
):
    return promote_block(
        prior or _prior(),
        checkpoint_slot=DEAD_NODE,
        new_physical_node=node,
        activation_step=activation_step,
        term_floor=floor,
    )


def _receipts(
    selections,
    replicas=2,
    prior=None,
    node=CANDIDATE,
    activation_step=STEP + 32,
    watermark=STEP + 1,
    term=1,
):
    d = assignment_digest(
        _candidate(prior=prior, node=node, activation_step=activation_step)
    )
    return tuple(
        EscrowReceipt(
            key=s.key,
            cid=f"escrow:{s.key}",
            replicas=replicas,
            checksum=s.checksum,
            assignment_digest=d,
            writer_term=term,
            base_version=s.target_base,
            scale_version=s.target_scale,
            restart_watermark=watermark,
            master_digest=f"M:{s.key}",
        )
        for s in selections
    )


def _run_to_escrowed(machine=None):
    m = machine or PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    m.stage(_bundle(snap.selections))
    outcome = m.escrow(
        _receipts(snap.selections), activation_step=STEP + 32, nonce="n0"
    )
    return m, snap, outcome


class _MemoryStore:
    """In-memory AssignmentStore: ONE first-wins authority (round-2 B5+)."""

    def __init__(self, active):
        self._active = active
        self._pending = None

    def load_active(self, run_id, generation):
        return self._active

    def load_pending(self, run_id, generation):
        return self._pending

    def propose(self, assignment, intent):
        if intent.prev_digest != assignment_digest(self._active):
            return CasDecision(
                won=False,
                winner_digest=assignment_digest(self._active),
                reason="stale_predecessor",
            )
        standing = self._pending.intent if self._pending else None
        decision = decide_cas(standing, intent)
        if decision.won and standing is None:
            self._pending = pending_record(assignment, intent)
        return decision

    def activate(self, run_id, generation, digest, completed_step):
        assert self._pending is not None
        assert assignment_digest(self._pending.assignment) == digest
        self._pending = activate_record(
            self._pending, completed_step=completed_step
        )
        self._active = self._pending.assignment
        return self._pending


# ---- happy path ----------------------------------------------------------


def test_happy_path_full_transaction():
    m = PromotionMachine(_context())
    assert m.phase == PromotionPhase.INIT

    m.fence(_proof(), _fence())
    assert m.phase == PromotionPhase.FENCED

    snap = m.snapshot(_bank(), _catalog(), _atts())
    assert m.phase == PromotionPhase.SNAPSHOT
    assert snap.attestation_count == 2
    assert len(snap.selections) == len(KEYS)
    for sel in snap.selections:
        # target base = B+1, target scale = S (promotion never fakes a
        # scale increment; the writer term fences resurrection).
        assert sel.target_base == sel.base_version + 1 == 7
        assert sel.target_scale == sel.scale_version == 3

    frames = m.stage(_bundle(snap.selections))
    assert m.phase == PromotionPhase.STAGED
    assert {f.key for f in frames} == set(KEYS)
    for f in frames:
        assert f.base_from == -1  # keyframe, not a patch
        assert f.target_base == 7 and f.target_scale == 3
        assert f.writer_term == 1  # old term 0, promoted term 1
        assert 72 <= f.logical_slot < 80
        # Physical source composer on node 10, lane preserved.
        assert f.source_composer == 80 + (f.logical_slot - 72)
        assert f.restart_watermark == STEP + 1

    out = m.escrow(
        _receipts(snap.selections), activation_step=STEP + 32, nonce="n0"
    )
    assert m.phase == PromotionPhase.ESCROWED
    assert out.candidate.node_of(9) == CANDIDATE
    assert out.candidate.holder_of(72) == 80
    assert out.candidate_digest == assignment_digest(out.candidate)
    assert out.intent.prev_digest == assignment_digest(_prior())

    commit = m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first")
    )
    assert m.phase == PromotionPhase.COMMITTED
    assert len(commit.head_records) == len(KEYS)
    for rec in commit.head_records:
        # Round-2 B5+ durable per-key promotion head shape.
        assert rec.assignment_digest == out.candidate_digest
        assert rec.term == 1
        assert rec.base_version == 7 and rec.scale_version == 3
        assert rec.cid == f"escrow:{rec.key}"
        assert rec.checksum.startswith("H:")

    act = m.activate(
        ActivationReport(
            completed_step=STEP + 32,
            installed_keys=KEYS,
            owner_buffers_bound=True,
            all_ranks_agree=True,
        )
    )
    assert m.phase == PromotionPhase.ACTIVE
    assert act.activation_step == STEP + 32
    # First ordinary artifact per key: patch B+1 -> B+2.
    assert dict(act.first_patch_from) == {k: 7 for k in KEYS}
    assert dict(act.first_patch_to) == {k: 8 for k in KEYS}
    assert m.staging_discarded is False


def test_out_of_order_transitions_refused():
    m = PromotionMachine(_context())
    with pytest.raises(PromotionError, match="invalid in phase"):
        m.snapshot(_bank(), _catalog(), _atts())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionError, match="invalid in phase"):
        m.escrow((), activation_step=STEP + 32, nonce="n0")
    with pytest.raises(PromotionError, match="invalid in phase"):
        m.fence(_proof(), _fence())  # fence is not repeatable


# ---- fence validation ----------------------------------------------------


def test_fence_rejects_stale_terms():
    prior = _prior()
    m = PromotionMachine(_context(prior))
    bad = FenceReport(
        fenced_terms=tuple((s, 7) for s in SLOTS),  # not the live terms
        relay_acks=2,
        all_relays=True,
        checkpoint_lock=True,
        slots_frozen=SLOTS,
    )
    with pytest.raises(PromotionAborted) as err:
        m.fence(_proof(), bad)
    assert err.value.code == "fence_terms"
    assert m.phase == PromotionPhase.ABORTED


def test_fence_requires_all_relays_and_checkpoint_lock():
    m = PromotionMachine(_context())
    partial = FenceReport(
        fenced_terms=tuple((s, 0) for s in SLOTS),
        relay_acks=1,
        all_relays=False,
        checkpoint_lock=True,
        slots_frozen=SLOTS,
    )
    with pytest.raises(PromotionAborted) as err:
        m.fence(_proof(), partial)
    assert err.value.code == "fence_incomplete"

    m2 = PromotionMachine(_context())
    unlocked = FenceReport(
        fenced_terms=tuple((s, 0) for s in SLOTS),
        relay_acks=2,
        all_relays=True,
        checkpoint_lock=False,  # promotion/checkpoint mutual exclusion
        slots_frozen=SLOTS,
    )
    with pytest.raises(PromotionAborted) as err:
        m2.fence(_proof(), unlocked)
    assert err.value.code == "checkpoint_lock"


def test_fence_requires_positive_proof_kind():
    m = PromotionMachine(_context())
    bad = FailureProof(
        dead_node=DEAD_NODE,
        kind="looks_slow",  # absence is never proof
        detail="",
        observed_step=STEP,
    )
    with pytest.raises(PromotionAborted) as err:
        m.fence(bad, _fence())
    assert err.value.code == "proof_kind"


# ---- canonical tuple selection (steps 2-3) -------------------------------


def test_same_version_different_checksum_conflict_aborts():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    # Attestation agrees on (6,3) for every key but reports a DIFFERENT
    # checksum for one: forked content under one version pair.
    entries = list(_attestation().entries)
    entries[0] = dataclasses.replace(entries[0], checksum="H:FORKED")
    forked = BankAttestation(source_composer=40, entries=tuple(entries))
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank(), _catalog(), [forked, _attestation(composer=41)])
    assert err.value.code == "checksum_conflict"
    assert m.phase == PromotionPhase.ABORTED


def test_stale_candidate_bank_aborts_before_cas():
    # Relay high-water is ahead of the resident bank: full residency does
    # not imply freshness; hydrate first, never promote stale content.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank(base=5), _catalog(base=6), _atts(base=6))
    assert err.value.code == "stale_candidate_bank"


def test_independent_maxima_never_combined():
    # Peer holds (7,3), catalog holds (6,4): no single source dominates
    # both floors -- combining would synthesize content nobody holds.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(
            _bank(base=7, scale=3),
            _catalog(base=6, scale=4),
            _atts(base=7, scale=3),
        )
    assert err.value.code == "no_dominating_tuple"


def test_version_floors_computed_from_all_sources():
    # Everyone agrees on (6,4): base floor 6, scale floor 4; targets are
    # base 7 (B+1) and scale 4 (unchanged -- alphas preserved).
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(
        _bank(base=6, scale=4),
        _catalog(base=6, scale=4),
        _atts(base=6, scale=4),
    )
    for sel in snap.selections:
        assert sel.target_base == 7
        assert sel.target_scale == 4
        assert sel.target_base > sel.base_version  # above every base floor
        assert sel.target_scale >= sel.scale_version  # meets scale floor


def test_bank_hygiene_gates():
    for field, code in (
        ({"repair_required": True}, "bank_repair_required"),
        ({"divergent_tail": True}, "bank_divergent_tail"),
        ({"finite": False}, "bank_nonfinite"),
        ({"alphas_positive": False}, "bank_alphas"),
    ):
        m = PromotionMachine(_context())
        m.fence(_proof(), _fence())
        with pytest.raises(PromotionAborted) as err:
            m.snapshot(_bank(**field), _catalog(), _atts())
        assert err.value.code == code


def test_attestation_required():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank(), _catalog(), [])
    assert err.value.code == "attestations"


def test_bank_coverage_exact():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank()[:-1], _catalog(), _atts())
    assert err.value.code == "bank_coverage"


# ---- staging gates (steps 4-6) -------------------------------------------


def test_local_floor_requires_base_and_scale():
    # Risk #7: outbound-only version jump. Local install below the SCALE
    # target must abort even when the base floor is satisfied.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    with pytest.raises(PromotionAborted) as err:
        m.stage(_bundle(snap.selections, install_bump=(0, -1)))
    assert err.value.code == "local_floor"
    assert m.staging_discarded is True


def test_requantized_master_refused():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    masters = list(bundle.masters)
    masters[0] = MasterStagingEntry(
        key=masters[0].key,
        source_checksum=masters[0].source_checksum,
        master_digest=masters[0].master_digest,
        requantized=True,
    )
    bad = StagingBundle(
        masters=tuple(masters),
        head_reset=bundle.head_reset,
        cold_optimizer=bundle.cold_optimizer,
        local_install=bundle.local_install,
        source_step=bundle.source_step,
        restart_watermark=bundle.restart_watermark,
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "requantized"


def test_partial_head_reset_refused():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    bad = StagingBundle(
        masters=bundle.masters,
        head_reset=HeadResetReport(
            keys=KEYS,
            reset_once=True,
            cleared_domains=frozenset(REQUIRED_RESET_DOMAINS)
            - {"error_feedback"},
        ),
        cold_optimizer=bundle.cold_optimizer,
        local_install=bundle.local_install,
        source_step=bundle.source_step,
        restart_watermark=bundle.restart_watermark,
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "head_reset_partial"


def test_warm_optimizer_refused():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    bad = StagingBundle(
        masters=bundle.masters,
        head_reset=bundle.head_reset,
        cold_optimizer=ColdOptimizerContract(
            moments_zero=False,  # fabricated curvature state
            steps_zero=True,
            rewarm_active=True,
            source="cold",
        ),
        local_install=bundle.local_install,
        source_step=bundle.source_step,
        restart_watermark=bundle.restart_watermark,
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "cold_optimizer"


# ---- escrow gates (step 7) -----------------------------------------------


def test_escrow_quorum_and_checksum_enforced():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    m.stage(_bundle(snap.selections))
    with pytest.raises(PromotionAborted) as err:
        m.escrow(
            _receipts(snap.selections, replicas=1),
            activation_step=STEP + 32,
            nonce="n0",
        )
    assert err.value.code == "escrow_quorum"

    m2 = PromotionMachine(_context())
    m2.fence(_proof(), _fence())
    snap2 = m2.snapshot(_bank(), _catalog(), _atts())
    m2.stage(_bundle(snap2.selections))
    receipts = list(_receipts(snap2.selections))
    receipts[0] = EscrowReceipt(
        key=receipts[0].key,
        cid=receipts[0].cid,
        replicas=2,
        checksum="H:WRONG",
    )
    with pytest.raises(PromotionAborted) as err:
        m2.escrow(
            tuple(receipts), activation_step=STEP + 32, nonce="n0"
        )
    assert err.value.code == "escrow_checksum"


# ---- abort semantics -----------------------------------------------------


def test_pre_cas_abort_discards_staging_and_leaves_old_map():
    store = _MemoryStore(_prior())
    m, _snap, _out = _run_to_escrowed()
    m.abort("candidate_died", "trainer process exited during escrow")
    assert m.phase == PromotionPhase.ABORTED
    assert m.staging_discarded is True
    # The store was never touched: old assignment stands.
    assert store.load_active(RUN, GEN) == _prior()
    assert store.load_pending(RUN, GEN) is None
    # A dead machine accepts no further transitions.
    with pytest.raises(PromotionError):
        m.commit(CasDecision(won=True, winner_digest="x", reason="first"))


def test_abort_refused_after_commit():
    m, _snap, out = _run_to_escrowed()
    m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first")
    )
    with pytest.raises(PromotionError, match="invalid in phase"):
        m.abort("too_late", "map already moved")


def test_post_cas_failure_directs_higher_term_retry():
    m, _snap, out = _run_to_escrowed()
    m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first")
    )
    retry = m.fail_post_commit("candidate node lost power after CAS")
    assert m.phase == PromotionPhase.FAILED_POST_COMMIT
    # Terms this attempt burned (1) must be exceeded by the retry.
    assert retry.term_floor == 2
    assert retry.against_digest == out.candidate_digest
    assert retry.checkpoint_slot == DEAD_NODE
    # The retry context builds against the COMMITTED assignment with the
    # directed floor, fencing the failed candidate like the dead owner.
    ctx = _context(
        prior=out.candidate,
        dead_node=CANDIDATE,
        candidate_node=11,
        term_floor=retry.term_floor,
    )
    m2 = PromotionMachine(ctx)
    assert m2._new_term(72) == 2


# ---- racing candidates (drill assertion 14) ------------------------------


def test_racing_candidates_single_cas_winner():
    prior = _prior()
    store = _MemoryStore(prior)

    m10 = PromotionMachine(_context(prior))
    m11 = PromotionMachine(_context(prior, candidate_node=11))
    for m in (m10, m11):
        m.fence(_proof(), _fence(prior))
        snap = m.snapshot(_bank(), _catalog(), _atts())
        m.stage(_bundle(snap.selections))
    out10 = m10.escrow(
        _receipts(
            [s for s in m10._selections.values()]
        ),
        activation_step=STEP + 32,
        nonce="n10",
    )
    out11 = m11.escrow(
        _receipts(
            [s for s in m11._selections.values()], node=11
        ),
        activation_step=STEP + 32,
        nonce="n11",
    )
    d10 = store.propose(out10.candidate, out10.intent)
    d11 = store.propose(out11.candidate, out11.intent)
    assert d10.won and not d11.won
    assert d11.winner_digest == out10.candidate_digest

    m10.commit(d10)
    assert m10.phase == PromotionPhase.COMMITTED
    with pytest.raises(PromotionAborted) as err:
        m11.commit(d11)
    assert err.value.code == "cas_lost"
    assert m11.phase == PromotionPhase.ABORTED
    assert m11.staging_discarded is True

    # Exactly one pending record; activation flips it ACTIVE at the
    # model-safe boundary and node 10's composers become the holders.
    rec = store.load_pending(RUN, GEN)
    assert rec.status == AssignmentStatus.PENDING
    assert assignment_digest(rec.assignment) == out10.candidate_digest
    live = store.activate(
        RUN, GEN, out10.candidate_digest, completed_step=STEP + 32
    )
    assert live.status == AssignmentStatus.ACTIVE
    assert store.load_active(RUN, GEN).holder_of(79) == 87


def test_stale_predecessor_proposal_loses():
    # A proposal built against a superseded assignment must lose even
    # with no standing pending intent (the store checks the chain).
    prior = _prior()
    store = _MemoryStore(prior)
    m, _snap, out = _run_to_escrowed()
    d = store.propose(out.candidate, out.intent)
    assert d.won
    store.activate(RUN, GEN, out.candidate_digest, completed_step=STEP + 32)
    late = PromotionMachine(_context(prior, candidate_node=11))
    late.fence(_proof(), _fence(prior))
    snap = late.snapshot(_bank(), _catalog(), _atts())
    late.stage(_bundle(snap.selections))
    out_late = late.escrow(
        _receipts(snap.selections, node=11, activation_step=STEP + 64),
        activation_step=STEP + 64,
        nonce="n1",
    )
    stale = store.propose(out_late.candidate, out_late.intent)
    assert not stale.won
    assert stale.reason == "stale_predecessor"


# ---- context validation --------------------------------------------------


def test_context_rejects_wrong_dead_node_and_self_promotion():
    with pytest.raises(PromotionError, match="not the claimed dead node"):
        PromotionMachine(_context(dead_node=8))
    with pytest.raises(PromotionError, match="self-promotion"):
        PromotionMachine(
            _context(dead_node=DEAD_NODE, candidate_node=DEAD_NODE)
        )


def test_context_rejects_non_learner_candidate():
    with pytest.raises(PromotionError, match="pure learner"):
        PromotionMachine(_context(candidate_node=5))


def test_context_rejects_keys_outside_block():
    bad_slots = tuple(
        (k, 0 if k == KEYS[0] else s) for k, s in KEY_SLOTS
    )
    with pytest.raises(PromotionError, match="outside the adopted block"):
        PromotionMachine(_context(key_slots=bad_slots))


def test_activation_gates():
    m, _snap, out = _run_to_escrowed()
    m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first")
    )
    with pytest.raises(PromotionError, match="model-safe boundary"):
        m.activate(
            ActivationReport(
                completed_step=STEP + 1,  # before activation_step
                installed_keys=KEYS,
                owner_buffers_bound=True,
                all_ranks_agree=True,
            )
        )
    with pytest.raises(PromotionError, match="all local ranks"):
        m.activate(
            ActivationReport(
                completed_step=STEP + 32,
                installed_keys=KEYS,
                owner_buffers_bound=True,
                all_ranks_agree=False,
            )
        )
    act = m.activate(
        ActivationReport(
            completed_step=STEP + 32,
            installed_keys=KEYS,
            owner_buffers_bound=True,
            all_ranks_agree=True,
        )
    )
    assert m.phase == PromotionPhase.ACTIVE
    assert dict(act.first_patch_from)[KEYS[0]] == 7


# ---- hardening (review B5 review P0-4/5/6/7 + P1-9/10) --------------------


def _to_staged():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    m.stage(_bundle(snap.selections))
    return m, snap


def test_attestor_identity_enforced():
    # Duplicate attestor: one peer counted twice is not two peers.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(
            _bank(),
            _catalog(),
            [_attestation(composer=40), _attestation(composer=40)],
        )
    assert err.value.code == "attestation_duplicate"
    # Dead node's own composer, the candidate's composer, and a
    # non-holder learner can never attest.
    for composer in (75, 80, 100):
        m = PromotionMachine(_context())
        m.fence(_proof(), _fence())
        with pytest.raises(PromotionAborted) as err:
            m.snapshot(
                _bank(),
                _catalog(),
                [_attestation(composer=40), _attestation(composer=composer)],
            )
        assert err.value.code == "attestation_source", composer


def test_single_attestation_no_longer_sufficient():
    with pytest.raises(PromotionError, match=">= 2"):
        PromotionMachine(_context(min_attestations=1))
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank(), _catalog(), [_attestation(composer=40)])
    assert err.value.code == "attestations"


def test_snapshot_records_must_bind_assignment_and_term():
    # Bank bound to a foreign assignment digest.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    bank = tuple(
        dataclasses.replace(b, assignment_digest="0" * 32) for b in _bank()
    )
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(bank, _catalog(), _atts())
    assert err.value.code == "bank_assignment_binding"
    # Catalog carrying a future writer term: wrong/future-term state must
    # never establish the canonical old-term tuple.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    catalog = tuple(
        dataclasses.replace(c, writer_term=1) for c in _catalog()
    )
    with pytest.raises(PromotionAborted) as err:
        m.snapshot(_bank(), catalog, _atts())
    assert err.value.code == "catalog_term_binding"


def test_roster_must_cover_every_block_slot():
    one_slot = tuple((k, 72) for k in KEYS)
    with pytest.raises(PromotionError, match="cover every logical slot"):
        PromotionMachine(_context(key_slots=one_slot))


def test_candidate_outside_fleet_roster_rejected():
    with pytest.raises(PromotionError, match="outside the fleet roster"):
        PromotionMachine(_context(candidate_node=25))


def test_local_install_must_equal_targets_exactly():
    # ABOVE the target is as wrong as below: local (12,10) publishing
    # (7,3) was the reviewed hole.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    with pytest.raises(PromotionAborted) as err:
        m.stage(_bundle(snap.selections, install_bump=(1, 0)))
    assert err.value.code == "local_floor"

    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    bad = dataclasses.replace(
        bundle,
        local_install=(
            dataclasses.replace(bundle.local_install[0], checksum="H:X"),
        )
        + bundle.local_install[1:],
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "local_install_checksum"

    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    with pytest.raises(PromotionAborted) as err:
        m.stage(_bundle(snap.selections, term=0))
    assert err.value.code == "local_install_term"


def test_head_reset_watermark_binding():
    # Reset stamped with a different watermark than the bundle: the
    # "exactly once" claim is unbound.
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    bad = dataclasses.replace(
        bundle,
        head_reset=dataclasses.replace(
            bundle.head_reset, watermark=STEP + 2
        ),
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "head_reset_watermark"

    # Watermark must beat every PRE-promotion watermark, not just be > 0.
    m = PromotionMachine(_context(prior_restart_watermark=STEP + 50))
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    with pytest.raises(PromotionAborted) as err:
        m.stage(_bundle(snap.selections, watermark=STEP + 1))
    assert err.value.code == "restart_watermark"


def test_missing_master_digest_refused():
    m = PromotionMachine(_context())
    m.fence(_proof(), _fence())
    snap = m.snapshot(_bank(), _catalog(), _atts())
    bundle = _bundle(snap.selections)
    bad = dataclasses.replace(
        bundle,
        masters=(
            dataclasses.replace(bundle.masters[0], master_digest=""),
        )
        + bundle.masters[1:],
    )
    with pytest.raises(PromotionAborted) as err:
        m.stage(bad)
    assert err.value.code == "master_digest_missing"


def test_escrow_receipts_bind_full_promotion_identity():
    # An old base-6/term-0 keyframe of the same content must not pass as
    # the promotion frame: every identity field is verified.
    for field, value, code in (
        ("writer_term", 0, "escrow_term"),
        ("assignment_digest", "0" * 32, "escrow_assignment_binding"),
        ("base_version", 6, "escrow_version"),
        ("restart_watermark", 7, "escrow_watermark"),
        ("master_digest", "M:stale", "escrow_master_digest"),
    ):
        m, snap = _to_staged()
        receipts = list(_receipts(snap.selections))
        receipts[0] = dataclasses.replace(receipts[0], **{field: value})
        with pytest.raises(PromotionAborted) as err:
            m.escrow(
                tuple(receipts), activation_step=STEP + 32, nonce="n0"
            )
        assert err.value.code == code, field


def test_commit_persists_durable_heads_before_reporting():
    m, _snap, out = _run_to_escrowed()
    persisted = []
    commit = m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first"),
        durable_put=lambda key, blob: persisted.append((key, blob)),
    )
    assert m.phase == PromotionPhase.COMMITTED
    assert [k for k, _ in persisted] == [r.key for r in commit.head_records]
    rec = json.loads(persisted[0][1])
    assert rec["assignment_digest"] == out.candidate_digest
    assert rec["term"] == 1 and rec["base_version"] == 7


def test_commit_durable_put_failure_is_post_commit():
    m, _snap, out = _run_to_escrowed()

    def boom(key, blob):
        raise OSError("relay write failed")

    with pytest.raises(PromotionError, match="AFTER the assignment CAS"):
        m.commit(
            CasDecision(won=True, winner_digest=out.candidate_digest,
                        reason="first"),
            durable_put=boom,
        )
    # The CAS is not revocable: COMMITTED, not ABORTED, and the
    # higher-term retry path stays available.
    assert m.phase == PromotionPhase.COMMITTED
    retry = m.fail_post_commit("head persistence failed")
    assert retry.term_floor == 2


def test_incomplete_activation_keeps_committed_state():
    m, _snap, out = _run_to_escrowed()
    m.commit(
        CasDecision(won=True, winner_digest=out.candidate_digest,
                    reason="first")
    )
    with pytest.raises(PromotionError, match="install incomplete"):
        m.activate(
            ActivationReport(
                completed_step=STEP + 32,
                installed_keys=KEYS[:-1],
                owner_buffers_bound=True,
                all_ranks_agree=True,
            )
        )
    # P0-7: never ABORTED after the CAS — fail_post_commit must work.
    assert m.phase == PromotionPhase.COMMITTED
    retry = m.fail_post_commit("candidate could not finish install")
    assert m.phase == PromotionPhase.FAILED_POST_COMMIT
    assert retry.term_floor == 2


# ---- B14 residual: node -> composer resolution follows the layout map ----


def test_candidate_composers_follow_env_layout_map(monkeypatch):
    """Review final review B14: wrapper generators tile composer blocks
    by ROSTER POSITION, so the machine must resolve the candidate's
    block through MESH_OWNER_NODE_COMPOSER_MAP (the generator now emits
    it fleet-wide), not bare node_id*span."""
    monkeypatch.setenv("MESH_OWNER_NODE_COMPOSER_MAP", json.dumps({"10": 88}))
    machine = PromotionMachine(_context())
    assert machine._candidate_composers == frozenset(range(88, 96))
    # The dead node is NAMED by the prior assignment: its block comes
    # from the record's own bindings regardless of the env map.
    assert machine._dead_composers == frozenset(range(72, 80))


def test_candidate_composers_context_layout_beats_env(monkeypatch):
    monkeypatch.setenv("MESH_OWNER_NODE_COMPOSER_MAP", json.dumps({"10": 88}))
    machine = PromotionMachine(_context(node_layout=((10, 96),)))
    assert machine._candidate_composers == frozenset(range(96, 104))


def test_candidate_composers_fallback_warns_without_map(
    monkeypatch, caplog
):
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    import logging

    with caplog.at_level(logging.WARNING, logger="mesh.runtime.owner_assignment"):
        machine = PromotionMachine(_context())
    assert machine._candidate_composers == frozenset(range(80, 88))
    assert any(
        "node_id*span" in record.getMessage() for record in caplog.records
    )


# ---- 2026-09-23 slot-13 incident: failure after LOCAL ACTIVE ----------------


def test_fail_post_commit_from_local_active():
    """The machine reaches ACTIVE locally BEFORE the relay activation RPC. When
    that activation is PROVEN dead (the authority burned the digest), the
    attempt is the same post-commit failure: legal from ACTIVE, the directive
    names the candidate digest and a term strictly above the burned one. Before
    the CAS the transition stays illegal (a pre-CAS failure is an abort)."""
    m, _snap, out = _run_to_escrowed()
    m.commit(CasDecision(won=True, winner_digest=out.candidate_digest, reason="first"))
    m.activate(
        ActivationReport(
            completed_step=STEP + 32, installed_keys=KEYS,
            owner_buffers_bound=True, all_ranks_agree=True,
        )
    )
    assert m.phase == PromotionPhase.ACTIVE
    retry = m.fail_post_commit("activation refused: digest withdrawn at the authority")
    assert m.phase == PromotionPhase.FAILED_POST_COMMIT
    assert retry.against_digest == out.candidate_digest
    assert retry.term_floor == 2 and retry.checkpoint_slot == DEAD_NODE
    # pre-CAS phases still refuse the post-commit transition
    for build in (
        lambda: PromotionMachine(_context()),
        lambda: _run_to_escrowed()[0],
    ):
        early = build()
        with pytest.raises(PromotionError, match="invalid in phase"):
            early.fail_post_commit("too early")
    # and a failed attempt is terminal
    with pytest.raises(PromotionError, match="invalid in phase"):
        m.fail_post_commit("twice")


def test_commit_heads_carry_the_source_tuple():
    """Every durable promotion head names the SOURCE content it relabels, so a
    retry that excludes a failed PENDING's provisional heads keeps the content
    floor (review P0)."""
    m, snap, out = _run_to_escrowed()
    commit = m.commit(CasDecision(won=True, winner_digest=out.candidate_digest, reason="first"))
    sel = {s.key: s for s in snap.selections}
    for rec in commit.head_records:
        assert (rec.source_base, rec.source_scale) == (sel[rec.key].base_version, sel[rec.key].scale_version)
        assert rec.base_version == rec.source_base + 1 and rec.scale_version == rec.source_scale
