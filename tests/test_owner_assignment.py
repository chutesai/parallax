"""Owner assignment records (track B5): digest chain, CAS, validation.

Scope pinned by RELIABILITY_CAMPAIGN.md B5 + review arch review section 2:
C=80 owner slots, OWNER_MODULUS=80, NODE_SPAN=8, 10 logical owner-node
slots, 20 physical nodes; block-aligned single promotion (dead node 9's
logical slots 72..79 adopted by learner node 10 as composers 80..87).
"""

import json

import pytest

from mesh.runtime import owner_modulus as om
from mesh.runtime.owner_assignment import (
    GENESIS_PREV_DIGEST,
    AssignmentError,
    AssignmentStatus,
    CasIntent,
    OwnerAssignment,
    activate_record,
    assignment_digest,
    decide_cas,
    identity_assignment,
    pending_record,
    promote_block,
    validate_assignment,
)

RUN = "p8b-51e920260827b011"
GEN = "b012"
MODULUS = 80
SPAN = 8


def _genesis(**kw):
    args = dict(
        run_id=RUN,
        generation=GEN,
        owner_modulus=MODULUS,
        node_span=SPAN,
        activation_step=0,
    )
    args.update(kw)
    return identity_assignment(**args)


def _promoted(prior=None, activation_step=2400, node=10, slot=9, floor=0):
    prior = prior or _genesis()
    return promote_block(
        prior,
        checkpoint_slot=slot,
        new_physical_node=node,
        activation_step=activation_step,
        term_floor=floor,
    )


# ---- record + digest -----------------------------------------------------


def test_identity_assignment_is_the_launch_conflation():
    a = _genesis()
    assert a.revision == 0
    assert a.prev_digest == GENESIS_PREV_DIGEST
    assert a.owner_node_count() == 10
    for slot in range(MODULUS):
        assert a.holder_of(slot) == slot
        assert a.term_of(slot) == 0
    for block in range(10):
        assert a.node_of(block) == block
    assert a.holders == frozenset(range(MODULUS))


def test_json_round_trip_preserves_digest():
    a = _promoted()
    payload = a.to_json_dict()
    # Must be json-safe as-is (relay stores it verbatim).
    blob = json.dumps(payload)
    back = OwnerAssignment.from_json_dict(json.loads(blob))
    assert back == a
    assert assignment_digest(back) == assignment_digest(a)


def test_digest_commits_to_every_field():
    a = _genesis()
    b = _promoted(a)
    assert assignment_digest(a) != assignment_digest(b)
    # prev_digest is inside the digest: the chain is committed.
    payload = b.to_json_dict()
    payload["prev_digest"] = "0" * 32
    tampered = OwnerAssignment.from_json_dict(payload)
    assert assignment_digest(tampered) != assignment_digest(b)


def test_unknown_schema_refused():
    payload = _genesis().to_json_dict()
    payload["schema"] = "owner_assignment:999"
    with pytest.raises(AssignmentError):
        OwnerAssignment.from_json_dict(payload)


# ---- promotion + chain ---------------------------------------------------


def test_promote_block_remaps_exactly_one_block():
    a = _genesis()
    b = _promoted(a)
    validate_assignment(b, prev=a)
    assert b.revision == 1
    assert b.prev_digest == assignment_digest(a)
    # Logical slots 72..79 -> physical composers 80..87, lane preserved.
    for slot in range(72, 80):
        assert b.holder_of(slot) == slot + 8
        assert b.term_of(slot) == 1
    # Checkpoint slot 9 -> physical node 10; count stays 10.
    assert b.node_of(9) == 10
    assert b.owner_node_count() == 10
    # Every other slot untouched: map AND term (remapping one block must
    # not invalidate unaffected slots).
    for slot in range(72):
        assert b.holder_of(slot) == slot
        assert b.term_of(slot) == 0
    for block in range(9):
        assert b.node_of(block) == block
    # Holder membership: the dead node's composers are out, the learner
    # node's composers are in.
    assert not (b.holders & set(range(72, 80)))
    assert set(range(80, 88)) <= b.holders


def test_second_promotion_chains_and_term_floor():
    a = _genesis()
    b = _promoted(a)
    # Post-CAS failure of the first candidate: promote node 11 with a
    # term floor above everything the failed attempt burned.
    c = promote_block(
        b,
        checkpoint_slot=9,
        new_physical_node=11,
        activation_step=2500,
        term_floor=2,
    )
    validate_assignment(c, prev=b)
    for slot in range(72, 80):
        assert c.holder_of(slot) == 88 + (slot - 72)
        assert c.term_of(slot) == 2
    assert c.revision == 2
    assert c.prev_digest == assignment_digest(b)


def test_chain_validation_rejects_broken_prev_digest():
    a = _genesis()
    b = _promoted(a)
    payload = b.to_json_dict()
    payload["prev_digest"] = "f" * 32
    forged = OwnerAssignment.from_json_dict(payload)
    with pytest.raises(AssignmentError, match="chain broken"):
        validate_assignment(forged, prev=a)


def test_chain_validation_rejects_revision_skip_and_regression():
    a = _genesis()
    b = _promoted(a)
    payload = b.to_json_dict()
    payload["revision"] = 5
    with pytest.raises(AssignmentError, match="revision"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )
    payload["revision"] = 0
    with pytest.raises(AssignmentError, match="revision"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )


def test_chain_validation_rejects_activation_step_rollback():
    a = _genesis(activation_step=2304)
    payload = _promoted(a, activation_step=2400).to_json_dict()
    payload["activation_step"] = 100
    with pytest.raises(AssignmentError, match="regressed"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )


def test_holder_change_requires_term_advance():
    a = _genesis()
    b = _promoted(a)
    payload = b.to_json_dict()
    # Zero out the moved block's terms: an unfenced remap.
    for slot in range(72, 80):
        payload["slot_terms"][str(slot)] = 0
    with pytest.raises(AssignmentError, match="without advancing"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )


def test_term_regression_rejected_even_without_remap():
    a = _promoted()  # slots 72..79 at term 1
    payload = promote_block(
        a, checkpoint_slot=9, new_physical_node=11, activation_step=2500
    ).to_json_dict()
    payload["slot_terms"]["72"] = 0
    with pytest.raises(AssignmentError, match="regressed"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )


def test_modulus_and_span_frozen_within_a_generation():
    a = _genesis()
    # Structurally valid identity record at a DIFFERENT modulus, chained
    # onto `a`: the only illegal thing is the modulus change itself (a
    # remap of every expert -- fresh-generation-only per owner_modulus.py).
    payload = _promoted(a).to_json_dict()
    payload["owner_modulus"] = 88
    payload["slot_to_holder"] = {str(s): s for s in range(88)}
    payload["slot_terms"] = {str(s): 0 for s in range(88)}
    payload["checkpoint_slot_to_node"] = {str(b): b for b in range(11)}
    with pytest.raises(AssignmentError, match="may not change"):
        validate_assignment(
            OwnerAssignment.from_json_dict(payload), prev=a
        )


# ---- structural validation -----------------------------------------------


def _payload_with(**overrides):
    payload = _genesis().to_json_dict()
    payload.update(overrides)
    return payload


def test_injectivity_rejected_for_holders():
    payload = _payload_with()
    payload["slot_to_holder"]["1"] = 0  # composer 0 holds slots 0 and 1
    with pytest.raises(AssignmentError, match="not injective"):
        validate_assignment(OwnerAssignment.from_json_dict(payload))


def test_injectivity_rejected_for_checkpoint_nodes():
    payload = _payload_with()
    # Break checkpoint injectivity while keeping the composer map
    # aligned with node 0 for both blocks is impossible -- so this must
    # trip either injectivity or alignment; assert it is refused.
    payload["checkpoint_slot_to_node"]["1"] = 0
    with pytest.raises(AssignmentError):
        validate_assignment(OwnerAssignment.from_json_dict(payload))


def test_block_alignment_rejects_lane_scramble():
    payload = _payload_with()
    # Swap two lanes within the same physical node: injective, same
    # node, but lane (mod-span) broken -- must be refused.
    payload["slot_to_holder"]["72"] = 73
    payload["slot_to_holder"]["73"] = 72
    with pytest.raises(AssignmentError, match="misalignment"):
        validate_assignment(OwnerAssignment.from_json_dict(payload))


def test_block_alignment_rejects_split_block():
    payload = _payload_with()
    # One slot of block 9 wanders to node 10: block split across nodes.
    payload["slot_to_holder"]["79"] = 87
    with pytest.raises(AssignmentError, match="misalignment"):
        validate_assignment(OwnerAssignment.from_json_dict(payload))


def test_coverage_rejects_missing_and_extra_slots():
    payload = _payload_with()
    del payload["slot_to_holder"]["5"]
    with pytest.raises(AssignmentError, match="cover exactly"):
        validate_assignment(OwnerAssignment.from_json_dict(payload))
    payload = _payload_with()
    payload["slot_to_holder"]["80"] = 90
    with pytest.raises(AssignmentError, match="cover exactly"):
        validate_assignment(OwnerAssignment.from_json_dict(payload))


def test_promote_block_refuses_non_learner_candidate():
    a = _genesis()
    # Node 5's composers already hold slots 40..47: injectivity trips.
    with pytest.raises(AssignmentError):
        promote_block(
            a, checkpoint_slot=9, new_physical_node=5, activation_step=2400
        )


# ---- resolution: logical vs physical -------------------------------------


def test_resolve_physical_holder_identity_without_assignment():
    for slot in (0, 7, 72, 79):
        assert om.resolve_physical_holder(slot, None) == slot
        assert om.resolve_physical_holder(slot) == slot


def test_resolve_physical_holder_with_override():
    b = _promoted()
    for slot in range(72):
        assert om.resolve_physical_holder(slot, b) == slot
    for slot in range(72, 80):
        assert om.resolve_physical_holder(slot, b) == slot + 8
    # Out-of-range slots fail closed with an assignment present.
    with pytest.raises(AssignmentError):
        om.resolve_physical_holder(80, b)


def test_expert_owner_slot_is_logical_and_env_free(monkeypatch):
    monkeypatch.delenv(om.ENV_NAME, raising=False)
    om.reset_cache()
    for eid in (0, 72, 79, 80, 152, 1000):
        assert om.expert_owner_slot(eid, MODULUS) == eid % MODULUS
    # The env modulus must NOT leak into the explicit-modulus resolver.
    monkeypatch.setenv(om.ENV_NAME, "24")
    om.reset_cache()
    assert om.expert_owner_slot(100, MODULUS) == 100 % MODULUS
    om.reset_cache()


def test_is_owner_rank_holder_membership_with_assignment(monkeypatch):
    monkeypatch.delenv(om.ENV_NAME, raising=False)
    om.reset_cache()
    b = _promoted()
    # Without an assignment: historical prefix test, unchanged.
    assert om.is_owner_rank(75, 160)
    # With one: the promoted learner's composers ARE owners, the dead
    # node's composers are NOT.
    for composer in range(80, 88):
        assert om.is_owner_rank(composer, 160, b)
    for composer in range(72, 80):
        assert not om.is_owner_rank(composer, 160, b)
    for composer in range(72):
        assert om.is_owner_rank(composer, 160, b)


# ---- CAS intents + PENDING -> ACTIVE -------------------------------------


def _intent(candidate, node=10, nonce="n0"):
    return CasIntent(
        run_id=RUN,
        generation=GEN,
        prev_digest=candidate.prev_digest,
        candidate_digest=assignment_digest(candidate),
        proposer_node=node,
        nonce=nonce,
    )


def test_cas_first_wins_and_idempotent():
    a = _genesis()
    b = _promoted(a, node=10)
    c = promote_block(
        a, checkpoint_slot=9, new_physical_node=11, activation_step=2400
    )
    i_b = _intent(b, node=10)
    i_c = _intent(c, node=11)
    first = decide_cas(None, i_b)
    assert first.won and first.winner_digest == assignment_digest(b)
    # Second candidate against the same predecessor loses.
    second = decide_cas(i_b, i_c)
    assert not second.won
    assert second.winner_digest == assignment_digest(b)
    assert second.reason == "lost_first_wins"
    # Exact re-proposal (same digest/proposer/nonce) is idempotent.
    again = decide_cas(i_b, i_b)
    assert again.won and again.reason == "idempotent"
    # Same proposer, new nonce = a NEW attempt: still first-wins loses.
    retry = decide_cas(i_b, _intent(b, node=10, nonce="n1"))
    assert not retry.won


def test_cas_mismatched_predecessors_is_a_caller_bug():
    a = _genesis()
    b = _promoted(a)
    c = promote_block(
        b, checkpoint_slot=9, new_physical_node=11, activation_step=2500
    )
    with pytest.raises(AssignmentError, match="different predecessors"):
        decide_cas(_intent(b), _intent(c, node=11))


def test_pending_record_binds_intent_to_candidate():
    a = _genesis()
    b = _promoted(a)
    rec = pending_record(b, _intent(b))
    assert rec.status == AssignmentStatus.PENDING
    wrong = _intent(_promoted(a, node=11))
    with pytest.raises(AssignmentError):
        pending_record(b, wrong)


def test_activation_gated_on_activation_step_and_idempotent():
    a = _genesis()
    b = _promoted(a, activation_step=2400)
    rec = pending_record(b, _intent(b))
    with pytest.raises(AssignmentError, match="activates at"):
        activate_record(rec, completed_step=2399)
    live = activate_record(rec, completed_step=2400)
    assert live.status == AssignmentStatus.ACTIVE
    assert live.activated_step == 2400
    assert activate_record(live, completed_step=9999) is live


# ---- hardening (review B5 review P0-1 / P1-9) -----------------------------


def test_cached_maps_are_read_only():
    a = _genesis()
    d = assignment_digest(a)
    with pytest.raises(TypeError):
        a.holder_by_slot[0] = 99
    with pytest.raises(TypeError):
        a.term_by_slot[0] = 7
    with pytest.raises(TypeError):
        a.node_by_checkpoint_slot[0] = 5
    # Behavior can never drift from the digested record.
    assert assignment_digest(a) == d
    assert a.holder_of(0) == 0


def test_direct_construction_rejects_duplicate_keys():
    import dataclasses

    a = _genesis()
    dup = tuple(a.slot_to_holder[:-1]) + ((0, 99),)
    with pytest.raises(AssignmentError, match="duplicate"):
        dataclasses.replace(a, slot_to_holder=dup)
    with pytest.raises(AssignmentError, match="duplicate"):
        OwnerAssignment(
            run_id=RUN,
            generation=GEN,
            revision=0,
            activation_step=0,
            owner_modulus=2,
            node_span=1,
            slot_to_holder=((0, 0), (0, 1)),
            checkpoint_slot_to_node=((0, 0), (1, 1)),
            slot_terms=((0, 0), (1, 0)),
            prev_digest=GENESIS_PREV_DIGEST,
        )


def test_transition_rejects_multi_block_remap():
    a = _genesis()
    b = _promoted(a)  # block 9 -> node 10
    payload = b.to_json_dict()
    # Also remap block 8 onto node 11 with advanced terms: every per-slot
    # rule is satisfied, only the one-block topology bound trips.
    payload["checkpoint_slot_to_node"]["8"] = 11
    for slot in range(64, 72):
        payload["slot_to_holder"][str(slot)] = 88 + (slot - 64)
        payload["slot_terms"][str(slot)] = 1
    forged = OwnerAssignment.from_json_dict(payload)
    with pytest.raises(AssignmentError, match="exactly one block"):
        validate_assignment(forged, prev=a)


def test_fleet_roster_bound_rejects_out_of_roster_nodes():
    b = _promoted()  # node 10 adopted the block
    validate_assignment(b, fleet_node_count=20)
    validate_assignment(b, fleet_node_count=11)
    with pytest.raises(AssignmentError, match="outside the fleet roster"):
        validate_assignment(b, fleet_node_count=10)


def test_pending_record_requires_run_generation_and_successor():
    a = _genesis()
    b = _promoted(a)
    good = _intent(b)
    # Full successor validation runs when the head is supplied.
    rec = pending_record(b, good, prev=a)
    assert rec.status == AssignmentStatus.PENDING
    bad = CasIntent(
        run_id="p8b-OTHER",
        generation=GEN,
        prev_digest=b.prev_digest,
        candidate_digest=assignment_digest(b),
        proposer_node=10,
        nonce="n0",
    )
    with pytest.raises(AssignmentError, match="run/generation"):
        pending_record(b, bad, prev=a)
    with pytest.raises(AssignmentError, match="outside the fleet roster"):
        pending_record(b, good, prev=a, fleet_node_count=10)
