"""Failing-first tests for Item 4: relay-observed promotion policy, non-choosable tie-break,
sealed 1-block default cap (scaling only with observed capacity evidence), and churn damping,
including hostile learner attempts to get promoted and hoard blocks.
"""
from __future__ import annotations

import hashlib
import time

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    sign_ownership_epoch,
    verify_ownership_epoch,
)
from mesh.control.ownership_planner import (
    CandidateNode,
    PromotionPolicy,
    effective_max_blocks,
    is_promotion_eligible,
    plan_ownership_epoch,
)
from mesh.control.ownership_validator import OwnershipValidatorNode
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _mk_key(tag: str) -> tuple[bytes, bytes, str]:
    seed = hashlib.sha256(f"item4-{tag}".encode()).digest()
    pub = bytes(SigningKey(seed).verify_key)
    return seed, pub, ids.participant_id(pub)


class _MemRow:
    def __init__(self, key: str, value: bytes, rev: int):
        self.key = key
        self.value = value
        self.mod_revision = rev
        self.create_revision = rev
        self.version = 1
        self.lease = 0


class _MemStore:
    def __init__(self):
        self._kv: dict[str, _MemRow] = {}
        self._rev = 1

    def get(self, key: str, revision=None):
        return self._kv.get(key), self._rev

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._kv[key] = _MemRow(key, bytes(value), self._rev)
        return self._rev

    def range_prefix(self, prefix: str, revision=None):
        return [r for k, r in sorted(self._kv.items()) if k.startswith(prefix)], self._rev


def _make_run(val_pubs, *, B: int = 4, genesis_id: str | None = None, max_blocks_per_node: int | None = None) -> dict:
    validators = [
        {"validator_id": vid, "pubkey": pub}
        for vid, pub in sorted(val_pubs, key=lambda x: x[0])
    ]
    oe: dict = {"v": 1, "enabled": True}
    if max_blocks_per_node is not None:
        oe["max_blocks_per_node"] = int(max_blocks_per_node)
    return {
        "v": 2,
        "run_genesis_id": genesis_id or ("11" * 16),
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "max_nodes": 1000,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "geometry": {"layers": 2, "experts": 8, "B": B, "slots": 16},
        "validator_quorum": {"v": 1, "threshold": 2, "validators": validators},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "quorum_threshold": 2,
            "validators": validators,
            "default_record_ttl_ms": 300_000,
            "max_record_ttl_ms": 600_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
            "allow_zero_learners": True,
        },
        "ownership_epochs": oe,
    }


def test_hostile_newcomer_with_low_pid_and_large_class_is_not_promoted():
    vs0, vp0, _ = _mk_key("h1-v0")
    vs1, vp1, _ = _mk_key("h1-v1")
    _, pub_honest, pid_honest = _mk_key("h1-honest")
    _, pub_hostile, _ = _mk_key("h1-hostile")
    pid_hostile_low = "0" * 64  # Hostile joiner grinds lowest possible participant_id!

    run = _make_run([("val-0", vp0), ("val-1", vp1)], B=2)
    honest = CandidateNode(
        participant_id=pid_honest,
        incarnation=1,
        composer_id=10,
        capacity_class="m5max-128",  # Smaller self-declared class, but strong relay-observed evidence!
        session_age_ms=120_000,
        completed_grants=8,
        measured_bytes_per_s=250_000_000.0,
    )
    hostile = CandidateNode(
        participant_id=pid_hostile_low,
        incarnation=1,
        composer_id=11,
        capacity_class="spark-gb10-128",  # Self-declares large class!
        session_age_ms=500,  # Brand new session!
        completed_grants=0,
        measured_bytes_per_s=0.0,
    )
    assert is_promotion_eligible(honest) is True
    assert is_promotion_eligible(hostile) is False

    body = plan_ownership_epoch(run, [hostile, honest], effective_head_seq=0, created_unix_ms=1_700_000_000_000)
    writers = {b["writer_pid"] for b in body["blocks"] if b["state"] == "ACTIVE"}
    assert pid_hostile_low not in writers
    assert pid_honest in writers

    # Validator MUST also refuse a rogue proposal that attempts to promote the hostile newcomer!
    store = _MemStore()
    now_ms = int(time.time() * 1000)
    raw_adm = OA.build_admission_record(
        run_object=run,
        participant_id=ids.participant_id(pub_hostile),
        node_pubkey=pub_hostile,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 500,
        expires_at_ms=now_ms + 300_000,
        attestation_digest=b"\x00" * 32,
        validator_seeds={"val-0": vs0, "val-1": vs1},
    )
    hostile_real_pid = ids.participant_id(pub_hostile)
    OA.OpenAdmissionStoreReader(store, run).put_admission_record(raw_adm, hostile_real_pid, now_ms=now_ms)
    hostile_cand = CandidateNode(
        participant_id=hostile_real_pid,
        incarnation=1,
        composer_id=11,
        capacity_class="spark-gb10-128",
        session_age_ms=500,
        completed_grants=0,
        measured_bytes_per_s=0.0,
    )
    rogue_body = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": now_ms,
        "blocks": [
            {"block": 0, "writer_pid": hostile_real_pid, "writer_inc": 1, "writer_composer_id": 11, "term": 1,
             "state": "ACTIVE", "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": "", "writer_inc": 0, "writer_composer_id": 0, "term": 1,
             "state": "FROZEN", "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": [{"participant_id": hostile_real_pid, "incarnation": 1, "composers": [11]}],
    }
    raw_rogue = cbor.encode(rogue_body)
    val = OwnershipValidatorNode(
        validator_id="val-0", seed=vs0, store=store, run_object=run, clock_ms=lambda: now_ms,
    )
    with pytest.raises(DynError) as exc:
        val.verify_proposal(
            {"v": 1, "run_id": run["run_id"], "epoch": 0, "body": raw_rogue,
             "body_digest": hashlib.sha256(raw_rogue).digest(), "fences": []},
            latest_ep=None, live_candidates=[hostile_cand], dead_pids=set(), liveness_info={},
        )
    assert exc.value.status == D.REFUSED_POLICY


def test_hostile_learner_capped_at_one_block_unless_capacity_evidence_proves_more():
    _, vp0, _ = _mk_key("h2-v0")
    _, vp1, _ = _mk_key("h2-v1")
    _, _, pid_weak = _mk_key("h2-weak")
    _, _, pid_strong = _mk_key("h2-strong")

    run = _make_run([("val-0", vp0), ("val-1", vp1)], B=6)
    # Weak learner meets bare minimum eligibility and self-declares "spark-gb10-128",
    # but has low relay-observed transfer rate -> MUST be capped at 1 block!
    weak_hoarder = CandidateNode(
        participant_id=pid_weak,
        incarnation=1,
        composer_id=1,
        capacity_class="spark-gb10-128",
        session_age_ms=60_000,
        completed_grants=1,
        measured_bytes_per_s=2_000_000.0,
    )
    assert effective_max_blocks(run, weak_hoarder) == 1
    body_only_weak = plan_ownership_epoch(run, [weak_hoarder], effective_head_seq=0, created_unix_ms=100)
    active_weak = [b for b in body_only_weak["blocks"] if b["state"] == "ACTIVE"]
    assert len(active_weak) == 1
    assert active_weak[0]["writer_pid"] == pid_weak

    # Strong learner with high relay-observed transfer rate + completed grants + tenure unlocks multi-block cap!
    strong_node = CandidateNode(
        participant_id=pid_strong,
        incarnation=1,
        composer_id=2,
        capacity_class="m5max-128",
        session_age_ms=180_000,
        completed_grants=10,
        measured_bytes_per_s=450_000_000.0,
    )
    assert effective_max_blocks(run, strong_node) >= 4
    # Sealed max_blocks_per_node hard cap still bounds even strong_node!
    run_capped = _make_run([("val-0", vp0), ("val-1", vp1)], B=6, max_blocks_per_node=2)
    assert effective_max_blocks(run_capped, strong_node) == 2


def test_tiebreak_is_not_choosable_by_grinding_low_participant_id():
    _, vp0, _ = _mk_key("tb-v0")
    _, vp1, _ = _mk_key("tb-v1")
    n_low = CandidateNode(
        participant_id="0" * 64,
        incarnation=1,
        composer_id=1,
        capacity_class="spark-gb10-128",
        session_age_ms=120_000,
        completed_grants=5,
        measured_bytes_per_s=50_000_000.0,
    )
    n_high = CandidateNode(
        participant_id="f" * 64,
        incarnation=1,
        composer_id=2,
        capacity_class="spark-gb10-128",
        session_age_ms=120_000,
        completed_grants=5,
        measured_bytes_per_s=50_000_000.0,
    )
    wins_low = 0
    wins_high = 0
    for i in range(32):
        gid = hashlib.sha256(f"run-gen-{i}".encode()).hexdigest()[:32]
        run = _make_run([("val-0", vp0), ("val-1", vp1)], B=1, genesis_id=gid)
        body = plan_ownership_epoch(run, [n_low, n_high], effective_head_seq=0, created_unix_ms=100)
        winner = body["blocks"][0]["writer_pid"]
        if winner == n_low.participant_id:
            wins_low += 1
        elif winner == n_high.participant_id:
            wins_high += 1
    assert wins_low >= 5 and wins_high >= 5, f"tie-break biased toward ground PID: low={wins_low}, high={wins_high}"


def test_churn_damping_flap_exclusion_minimum_tenure_and_hysteresis():
    vs0, vp0, _ = _mk_key("ch-v0")
    vs1, vp1, _ = _mk_key("ch-v1")
    _, _, pid_inc = _mk_key("ch-inc")
    _, _, pid_chal = _mk_key("ch-chal")
    _, _, pid_flap = _mk_key("ch-flap")

    run = _make_run([("val-0", vp0), ("val-1", vp1)], B=2)
    # 1. Flapping node is ineligible despite huge throughput.
    flapper = CandidateNode(
        participant_id=pid_flap,
        incarnation=5,
        composer_id=3,
        capacity_class="spark-gb10-128",
        session_age_ms=180_000,
        completed_grants=20,
        measured_bytes_per_s=900_000_000.0,
        flap_count=3,
    )
    assert is_promotion_eligible(flapper) is False

    # 2. Incumbent owns both blocks at epoch 0.
    incumbent = CandidateNode(
        participant_id=pid_inc,
        incarnation=1,
        composer_id=1,
        capacity_class="m5max-128",
        session_age_ms=180_000,
        completed_grants=10,
        measured_bytes_per_s=250_000_000.0,
        held_since_epoch=0,
    )
    body0 = plan_ownership_epoch(run, [incumbent], effective_head_seq=0, created_unix_ms=100)
    ep0 = verify_ownership_epoch(sign_ownership_epoch(body0, [("val-0", vs0), ("val-1", vs1)]), run)
    assert ep0.blocks_written_by(pid_inc, 1) == (0, 1)

    # 3. Challenger arrives at epoch 1 (< min_incumbent_tenure_epochs=2) with only 1.1x throughput:
    #    rebalance MUST respect minimum tenure and NOT churn incumbent!
    challenger_small = CandidateNode(
        participant_id=pid_chal,
        incarnation=1,
        composer_id=2,
        capacity_class="spark-gb10-128",
        session_age_ms=180_000,
        completed_grants=10,
        measured_bytes_per_s=275_000_000.0,
    )
    body1 = plan_ownership_epoch(
        run,
        [incumbent, challenger_small],
        previous=ep0,
        effective_head_seq=1,
        rebalance=True,
        handoff_digests={0: hashlib.sha256(b"d0").digest(), 1: hashlib.sha256(b"d1").digest()},
    )
    # Minimum tenure holds: incumbent keeps both blocks at epoch 1!
    assert all(b["writer_pid"] == pid_inc and b["handoff_mode"] == "retain" for b in body1["blocks"])

    # 4. Even after incumbent passes minimum tenure (held_since_epoch=0, now at epoch 3),
    #    a challenger with only 1.05x score (< 1.25x hysteresis) does NOT trigger rebalance churn
    #    when incumbent is within its cap, whereas a strong challenger (> 1.25x) does!
    pol = PromotionPolicy(min_incumbent_tenure_epochs=2, hysteresis_score_ratio=1.25)
    incumbent_old = CandidateNode(
        participant_id=pid_inc,
        incarnation=1,
        composer_id=1,
        capacity_class="m5max-128",
        session_age_ms=180_000,
        completed_grants=10,
        measured_bytes_per_s=250_000_000.0,
        held_since_epoch=-3,
    )
    body_hyst_hold = plan_ownership_epoch(
        run,
        [incumbent_old, challenger_small],
        previous=ep0,
        effective_head_seq=2,
        rebalance=True,
        promotion_policy=pol,
        handoff_digests={0: hashlib.sha256(b"d0").digest(), 1: hashlib.sha256(b"d1").digest()},
    )
    assert all(b["writer_pid"] == pid_inc for b in body_hyst_hold["blocks"])

    challenger_strong = CandidateNode(
        participant_id=pid_chal,
        incarnation=1,
        composer_id=2,
        capacity_class="spark-gb10-128",
        session_age_ms=180_000,
        completed_grants=10,
        measured_bytes_per_s=400_000_000.0,  # 1.6x > 1.25x hysteresis margin!
    )
    body_hyst_move = plan_ownership_epoch(
        run,
        [incumbent_old, challenger_strong],
        previous=ep0,
        effective_head_seq=2,
        rebalance=True,
        promotion_policy=pol,
        handoff_digests={0: hashlib.sha256(b"d0").digest(), 1: hashlib.sha256(b"d1").digest()},
    )
    assert any(b["writer_pid"] == pid_chal for b in body_hyst_move["blocks"])
