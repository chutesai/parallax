"""Single-block adoption orchestration over the relay assignment RPCs.

The ops relaunch flow (ops/20260827/adopt_slot.sh) needs a stub-level
read / propose / activate any ops box can drive -- the live in-process
executor (promotion_executor.run_promotion) exists only inside a running
candidate trainer.  These pins cover the new promotion_relay helpers:
the candidate is built by the SAME validated ``promote_block``
constructor, genesis proposals chain onto the identity record, an active
head is chained onto with revision+1, a lost CAS surfaces the standing
record, and activation forwards digest + step.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mesh.runtime.backbone import backbone_pb2 as pb  # noqa: E402
from mesh.runtime.owner_assignment import (  # noqa: E402
    OwnerAssignment,
    assignment_digest,
    identity_assignment,
    promote_block,
    validate_assignment,
)
from mesh.runtime.promotion import (  # noqa: E402
    adoption_evidence_key,
    build_adoption_evidence,
)
from mesh.runtime.promotion_relay import (  # noqa: E402
    PromotionRelayError,
    activate_adoption,
    mirror_assignment_state,
    propose_block_adoption,
    propose_block_retirement,
    read_assignment_state,
)

_RUN = "p10b-adopt"


class _FakeAuthorityStub:
    """First-wins single-pending authority (server semantics, in memory)."""

    def __init__(self, active: OwnerAssignment | None = None) -> None:
        self.active = active
        self.pending: OwnerAssignment | None = None
        self.activations: list[tuple[str, int]] = []
        self.heads: dict[str, str] = {}

    def PutPromotionHeads(self, request, timeout=None):
        for item in request.items:
            self.heads[item.key] = item.record_json
        return pb.PromotionHeadState(
            items=[
                pb.PromotionHeadItem(key=k, record_json=v)
                for k, v in sorted(self.heads.items())
            ]
        )

    @staticmethod
    def _json(record: OwnerAssignment | None) -> str:
        return "" if record is None else json.dumps(record.to_json_dict())

    def GetAssignment(self, request, timeout=None):
        assert request.run_id == _RUN
        return pb.AssignmentState(
            active_json=self._json(self.active),
            pending_json=self._json(self.pending),
        )

    def ProposeAssignment(self, request, timeout=None):
        candidate = OwnerAssignment.from_json_dict(
            json.loads(request.candidate_json)
        )
        assert assignment_digest(candidate) != request.prev_digest
        assert candidate.prev_digest == request.prev_digest
        if self.pending is not None and assignment_digest(
            candidate
        ) == assignment_digest(self.pending):
            # Idempotent re-proposal (the real store's first branch; the
            # mirror verb leans on it).
            return pb.AssignmentDecision(
                won=True, standing_json=request.candidate_json
            )
        if (
            self.pending is not None
            and request.prev_digest == assignment_digest(self.pending)
        ):
            # Higher-term retry: chains onto the standing PENDING (the
            # server additionally enforces same-block; approximated by
            # the transition validation below).
            validate_assignment(candidate, prev=self.pending)
            self.pending = candidate
            return pb.AssignmentDecision(
                won=True, standing_json=request.candidate_json
            )
        prior = self.active or identity_assignment(
            run_id=candidate.run_id,
            generation=candidate.generation,
            owner_modulus=candidate.owner_modulus,
            node_span=candidate.node_span,
        )
        validate_assignment(candidate, prev=prior)
        if self.pending is not None:
            return pb.AssignmentDecision(
                won=False, standing_json=self._json(self.pending)
            )
        self.pending = candidate
        return pb.AssignmentDecision(
            won=True, standing_json=request.candidate_json
        )

    def ActivateAssignment(self, request, timeout=None):
        if self.active is not None and assignment_digest(
            self.active
        ) == request.digest:
            # Idempotent re-activation (real-store semantics; the mirror
            # verb replays a resolved ACTIVE through forwarding relays).
            return pb.AssignmentState(
                active_json=self._json(self.active), pending_json=""
            )
        assert self.pending is not None
        assert assignment_digest(self.pending) == request.digest
        assert int(request.at_step) >= self.pending.activation_step
        self.activations.append((str(request.digest), int(request.at_step)))
        self.active, self.pending = self.pending, None
        return pb.AssignmentState(
            active_json=self._json(self.active), pending_json=""
        )


def test_genesis_proposal_requires_shape():
    with pytest.raises(PromotionRelayError, match="genesis"):
        propose_block_adoption(
            _FakeAuthorityStub(),
            _RUN,
            checkpoint_slot=9,
            new_physical_node=12,
            activation_step=4224,
        )


def test_genesis_adoption_chains_onto_identity():
    stub = _FakeAuthorityStub()
    out = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=9,
        new_physical_node=12,
        activation_step=4224,
        generation="gen-b010",
        owner_modulus=80,
        node_span=8,
    )
    assert out["won"] is True
    assert out["revision"] == 1
    identity = identity_assignment(
        run_id=_RUN, generation="gen-b010", owner_modulus=80, node_span=8
    )
    assert out["prior_digest"] == assignment_digest(identity)
    pending = stub.pending
    assert pending is not None
    assert pending.node_of(9) == 12
    assert pending.activation_step == 4224
    # The remapped block's composer slots moved lane-preserved onto the
    # adopter's composer block, terms advanced (zombie fence).
    assert pending.holder_of(72) == 12 * 8
    assert pending.term_of(72) == 1
    assert out["candidate_digest"] == assignment_digest(pending)


def test_adoption_chains_onto_active_head_and_loses_races():
    active = promote_block(
        identity_assignment(
            run_id=_RUN, generation="gen-b010", owner_modulus=80, node_span=8
        ),
        checkpoint_slot=8,
        new_physical_node=11,
        activation_step=100,
    )
    stub = _FakeAuthorityStub(active=active)
    out = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=9,
        new_physical_node=12,
        activation_step=4224,
    )
    assert out["won"] is True
    assert out["revision"] == 2
    assert out["prior_digest"] == assignment_digest(active)
    # One promotion at a time: a second proposal against the standing
    # PENDING is refused client-side before any RPC.
    with pytest.raises(PromotionRelayError, match="PENDING"):
        propose_block_adoption(
            stub,
            _RUN,
            checkpoint_slot=9,
            new_physical_node=13,
            activation_step=4224,
        )
    # EXCEPT the higher-term retry of that same failed attempt, which
    # chains onto the pending itself (server-supported recovery shape).
    first_pending = stub.pending
    retry = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=9,
        new_physical_node=13,
        activation_step=4224,
        term_floor=5,
        retry_pending=True,
    )
    assert retry["won"] is True
    assert retry["revision"] == 3
    assert retry["prior_digest"] == assignment_digest(first_pending)
    assert stub.pending.node_of(9) == 13
    # term_floor fences the failed candidate like the dead owner.
    assert stub.pending.term_of(72) == 5


def test_retire_then_evidence_adoption_over_the_relay():
    """The ceremony's relay legs through the stub-level helpers:
    propose-retire -> activate -> propose(evidence) -> activate."""
    stub = _FakeAuthorityStub()
    retire = propose_block_retirement(
        stub,
        _RUN,
        checkpoint_slot=4,
        activation_step=512,
        generation="gen-b018",
        owner_modulus=80,
        node_span=8,
    )
    assert retire["won"] is True and retire["retired_slots"] == [4]
    retired = stub.pending
    assert retired.is_retired(4)
    assert retired.node_of(4) == 4  # retire never remaps
    assert retired.term_of(32) == 1
    activate_adoption(
        stub, _RUN, digest=retire["candidate_digest"], at_step=512
    )
    assert stub.active.retired_slot_set == frozenset({4})

    # Adoption with evidence: the helper binds + verifies + persists the
    # evidence head BEFORE the CAS. C5: the COMPLETE block-4 universe
    # (modulus 80, span 8 -> slots 32..39; 1 layer x 160 experts).
    keys = tuple(
        f"moe0.expert{e}" for e in range(160) if 32 <= (e % 80) < 40
    )
    evidence = build_adoption_evidence(
        prior=stub.active,
        candidate=__import__(
            "mesh.runtime.owner_assignment", fromlist=["promote_block"]
        ).promote_block(
            stub.active,
            checkpoint_slot=4,
            new_physical_node=12,
            activation_step=768,
        ),
        checkpoint_slot=4,
        version_floor=8,
        scale_floor=3,
        bank={k: (7, 3, "c7") for k in keys},
        catalog={k: (7, 3, "c7") for k in keys},
        attestations={
            8: {k: (7, 3, "c7") for k in keys},
            16: {k: (7, 3, "c7") for k in keys},
        },
        moe_layers=1,
        n_experts=160,
    )
    out = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=4,
        new_physical_node=12,
        activation_step=768,
        evidence=evidence,
    )
    assert out["won"] is True and out["revision"] == 2
    stored = json.loads(stub.heads[adoption_evidence_key(4)])
    assert stored["candidate_digest"] == out["candidate_digest"]
    assert stored["version_floor"] == 8
    activate_adoption(
        stub, _RUN, digest=out["candidate_digest"], at_step=768
    )
    assert stub.active.node_of(4) == 12
    assert not stub.active.retired_slot_set


def test_stale_evidence_refused_client_side_before_any_rpc():
    stub = _FakeAuthorityStub(
        active=identity_assignment(
            run_id=_RUN, generation="gen-b018", owner_modulus=80, node_span=8
        )
    )
    # C5: a hand-rolled record must still enumerate the complete block
    # universe (and declare geometry) to reach the stale-bank refusal —
    # coverage is checked BEFORE per-key algebra.
    keys = tuple(
        f"moe0.expert{e}" for e in range(160) if 32 <= (e % 80) < 40
    )
    evidence = {
        "schema": "adoption_evidence:1",
        "geometry": {"moe_layers": 1, "n_experts": 160},
        "version_floor": 8,
        "scale_floor": 3,
        "keys": {
            k: {
                "candidate": [6, 3, "c6"],  # behind the high-water
                "catalog": [7, 3, "c7"],
                "attestations": {
                    "8": [7, 3, "c7"],
                    "16": [7, 3, "c7"],
                },
            }
            for k in keys
        },
    }
    with pytest.raises(Exception, match="stale_candidate_bank"):
        propose_block_adoption(
            stub,
            _RUN,
            checkpoint_slot=4,
            new_physical_node=12,
            activation_step=768,
            evidence=evidence,
        )
    assert stub.pending is None and not stub.heads


def test_mirror_replays_standing_state():
    stub = _FakeAuthorityStub()
    out = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=9,
        new_physical_node=12,
        activation_step=4224,
        generation="gen-b010",
        owner_modulus=80,
        node_span=8,
    )
    mirrored = mirror_assignment_state(stub, _RUN)
    assert mirrored["replayed"] == "pending"
    assert mirrored["pending_digest"] == out["candidate_digest"]
    activate_adoption(
        stub, _RUN, digest=out["candidate_digest"], at_step=4224
    )
    mirrored = mirror_assignment_state(stub, _RUN)
    assert mirrored["replayed"] == "active"
    assert mirrored["active_digest"] == out["candidate_digest"]


def test_activate_flips_pending_active():
    stub = _FakeAuthorityStub()
    out = propose_block_adoption(
        stub,
        _RUN,
        checkpoint_slot=9,
        new_physical_node=12,
        activation_step=4224,
        generation="gen-b010",
        owner_modulus=80,
        node_span=8,
    )
    state = activate_adoption(
        stub, _RUN, digest=out["candidate_digest"], at_step=4224
    )
    assert stub.activations == [(out["candidate_digest"], 4224)]
    assert state["pending_json"] == ""
    active, pending = read_assignment_state(stub, _RUN)
    assert pending is None
    assert assignment_digest(active) == out["candidate_digest"]
    assert active.node_of(9) == 12
