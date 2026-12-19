"""Tests for W2 (s56_own) ranked scale limits from RESEARCH_kit_limits_1k_20261214.md.

Covers:
  - Rank 1.9: literal 128 block bounds lifted to geometry.B / MAX_GEOMETRY_BLOCKS
  - Rank 1.10: learner roster drops owner-subset rule when dynamic ownership / learner-only role is active
  - Rank 8.2 / 8.3: fleet_native_host.assigned_owner_blocks validates live ownership epochs and
    allows zero-block learners under dynamic ownership epochs while keeping legacy genesis fail-closed
"""

from __future__ import annotations

import hashlib
import pytest
from nacl.signing import SigningKey

from mesh.control import native_learner_roster as nlr
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    epoch_to_block_assignment,
    sign_ownership_epoch,
    verify_ownership_epoch,
)
from mesh.control.ownership_planner import CandidateNode, plan_ownership_epoch
from mesh.runtime import fleet_native_host as fnh
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _mk_key(seed: int):
    sk = SigningKey(hashlib.sha256(f"w2-val-{seed}".encode()).digest())
    return sk.encode(), sk.verify_key.encode()


def _pid(i: int) -> str:
    return f"{i:064x}"


def _make_run(val_pubs, *, B: int = 4, layers: int = 2, experts: int = 8):
    return {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "geometry": {"B": B, "layers": layers, "experts": experts, "slots": layers * experts},
        "max_nodes": 1000,
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
        "native_initialization": {
            "v": 3,
            "layout": S.NATIVE_OWNER_LAYOUT_V2,
            "owners": [
                {"block": 0, "participant_id": _pid(1), "incarnation": 1},
                {"block": 1, "participant_id": _pid(2), "incarnation": 1},
            ],
        },
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": vid, "pubkey": pub}
                for vid, pub in sorted(val_pubs, key=lambda x: x[0])
            ],
        },
    }


def test_rank_1_9_schema_allows_blocks_above_128():
    cid = ids.CID_PREFIX + b"\x11" * 32
    parent = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "run_object_cid": cid,
        "source_cid": cid,
        "checkpoint_cid": cid,
        "state_digest": b"\x22" * 32,
        "block": 200,
        "holder_pid": _pid(1),
        "holder_inc": 1,
        "term": 1,
        "fold_seq": 0,
        "assigned_unix_ms": 1_700_000_000_000,
    }
    raw = S.NATIVE_INITIAL_PARENT.encode(parent)
    decoded = S.NATIVE_INITIAL_PARENT.decode(raw)
    assert decoded["block"] == 200

    page_v5 = {
        "v": 5,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "block": 200,
        "term": 1,
        "fold_seq": 1,
        "state_cid": cid,
        "index": 0,
        "kind": "data",
        "data": b"abc",
    }
    assert S.BLOCK_STATE_PAGE_V5.decode(S.BLOCK_STATE_PAGE_V5.encode(page_v5))["block"] == 200


def test_rank_1_10_learner_roster_allows_non_owner_learners_when_dynamic_ownership_enabled():
    _, pub0 = _mk_key(1)
    _, pub1 = _mk_key(2)
    run = _make_run([("val-0", pub0), ("val-1", pub1)])
    run["native_numerical_work"] = {"v": 4, "mode": "certified-native-first-install-checkpoint-recompute-v4"}
    p_owner = _pid(1)
    p_learner = _pid(99)
    run["native_learner_roster"] = {
        "v": 1,
        "mode": "native-learners-v1",
        "learners": [
            {"participant_id": p_owner, "incarnation": 1, "capacity_class": "spark-gb10-128"},
            {"participant_id": p_learner, "incarnation": 1, "capacity_class": "m5max-128"},
        ],
    }
    # With validator_quorum sealed, non-owner learner p_learner is admitted.
    learners = nlr.identities(run)
    assert (p_learner, 1) in learners
    assert learners[(p_learner, 1)] == "m5max-128"

    # Without ownership_epochs/validator_quorum/open_admission/reserved_participants, legacy fail-closed subset check remains.
    legacy_run = dict(run)
    legacy_run.pop("validator_quorum", None)
    legacy_run.pop("ownership_epochs", None)
    with pytest.raises(DynError) as exc:
        nlr.identities(legacy_run)
    assert exc.value.status == D.REFUSED_POLICY


def test_rank_8_2_and_8_3_assigned_owner_blocks_live_epoch_and_zero_block_learner():
    s0, pub0 = _mk_key(3)
    s1, pub1 = _mk_key(4)
    # Genesis had only blocks 0 and 1 active; B = 4 so blocks 2 and 3 start frozen at genesis
    # and become active in epoch 0 across 2 multi-block owners plus a 3rd zero-block pure learner.
    run = _make_run([("val-0", pub0), ("val-1", pub1)], B=4, layers=2, experts=8)
    slots = tuple(((l * 8 + e) % 4, l, e) for l in range(2) for e in range(8))
    geom = BlockGeometry(slots, 1, 2)

    n0 = CandidateNode(
        participant_id=_pid(1), incarnation=1, composer_id=0, capacity_class="spark-gb10-128",
        session_age_ms=120_000, completed_grants=10, measured_bytes_per_s=300_000_000.0,
    )
    n1 = CandidateNode(
        participant_id=_pid(2), incarnation=1, composer_id=1, capacity_class="spark-gb10-128",
        session_age_ms=120_000, completed_grants=10, measured_bytes_per_s=300_000_000.0,
    )
    n2_learner = CandidateNode(
        participant_id=_pid(3), incarnation=1, composer_id=2, capacity_class="m5max-128", owner_eligible=False
    )
    body0 = plan_ownership_epoch(run, [n0, n1, n2_learner], effective_head_seq=0, created_unix_ms=1_700_000_000_000)
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", s0), ("val-1", s1)]), run)
    ba0 = epoch_to_block_assignment(ep0, geom, revision=10)

    # All 4 blocks are now active (not just genesis blocks {0, 1}), owned 2 each by n0 and n1.
    b0 = fnh.assigned_owner_blocks(ba0, run=run, participant_id=n0.participant_id, incarnation=1)
    b1 = fnh.assigned_owner_blocks(ba0, run=run, participant_id=n1.participant_id, incarnation=1)
    assert len(b0) == 2 and len(b1) == 2 and set(b0) | set(b1) == {0, 1, 2, 3}

    # Pure learner n2 owns zero blocks and attaches cleanly without REFUSED_CAPACITY!
    b2 = fnh.assigned_owner_blocks(ba0, run=run, participant_id=n2_learner.participant_id, incarnation=1)
    assert b2 == ()

    # Legacy run without ownership_epochs still enforces genesis active_owner_blocks strictly.
    legacy_run = dict(run)
    legacy_run.pop("validator_quorum", None)
    legacy_run.pop("ownership_epochs", None)
    with pytest.raises(DynError) as exc:
        fnh.assigned_owner_blocks(ba0, run=legacy_run, participant_id=n0.participant_id, incarnation=1)
    assert exc.value.status == D.REFUSED_CAPACITY
    with pytest.raises(DynError) as exc2:
        fnh.assigned_owner_blocks(ba0, run=legacy_run, participant_id=n2_learner.participant_id, incarnation=1)
    assert exc2.value.status == D.REFUSED_CAPACITY
