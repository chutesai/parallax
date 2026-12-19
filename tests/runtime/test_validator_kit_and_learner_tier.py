"""Failing-first tests for Item 3: kit validator command, single-key collaborative admission,
learner-tier visibility, sealed policy checks in verify_proposal, and durable fence ledger.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.control import learner_tier as LT
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    read_verified_epoch_chain,
    sign_ownership_epoch,
    verify_ownership_epoch,
)
from mesh.control.ownership_planner import (
    CandidateNode,
    candidates_from_control_store,
    plan_ownership_epoch,
)
from mesh.control.ownership_validator import OwnershipValidatorNode
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _mk_key(tag: str) -> tuple[bytes, bytes, str]:
    seed = hashlib.sha256(f"item3-{tag}".encode()).digest()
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

    def get_many(self, keys, revision=None):
        return {k: self._kv.get(k) for k in keys}, self._rev

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._kv[key] = _MemRow(key, bytes(value), self._rev)
        return self._rev

    def delete(self, key: str):
        self._rev += 1
        self._kv.pop(key, None)
        return self._rev

    def range_prefix(self, prefix: str, revision=None):
        return [r for k, r in sorted(self._kv.items()) if k.startswith(prefix)], self._rev

    def txn(self, compares, successes, failures=()):
        for cmp_op in compares:
            if isinstance(cmp_op, tuple):
                kind, key = cmp_op[0], cmp_op[1]
                row = self._kv.get(key)
                if kind == "absent" and row is not None:
                    return False, self._rev
                if kind == "value" and (row is None or row.value != cmp_op[2]):
                    return False, self._rev
            else:
                row = self._kv.get(cmp_op.key)
                if cmp_op.target == "CREATE" and cmp_op.result == "EQUAL" and cmp_op.value == 0:
                    if row is not None:
                        return type("R", (), {"succeeded": False, "revision": self._rev})()
                elif cmp_op.target == "MOD" and cmp_op.result == "EQUAL":
                    if row is None or row.mod_revision != cmp_op.value:
                        return type("R", (), {"succeeded": False, "revision": self._rev})()
        self._rev += 1
        is_obj = False
        for op in successes:
            if isinstance(op, tuple):
                if op[0] == "put":
                    self._kv[op[1]] = _MemRow(op[1], bytes(op[2]), self._rev)
                elif op[0] == "delete":
                    self._kv.pop(op[1], None)
            else:
                is_obj = True
                self._kv[op.key] = _MemRow(op.key, bytes(op.value), self._rev)
        if is_obj:
            return type("R", (), {"succeeded": True, "revision": self._rev})()
        return True, self._rev


def _make_two_tier_run(val_pubs, *, B: int = 2, max_blocks_per_node: int | None = None) -> dict:
    validators = [
        {"validator_id": vid, "pubkey": pub}
        for vid, pub in sorted(val_pubs, key=lambda x: x[0])
    ]
    oe: dict = {"v": 1, "enabled": True}
    if max_blocks_per_node is not None:
        oe["max_blocks_per_node"] = int(max_blocks_per_node)
    return {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "max_nodes": 1000,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "geometry": {"layers": 2, "experts": 8, "B": B, "slots": 16},
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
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
        "learner_tier": LT.default_policy(enabled=True, session_lease_ms=20_000, vouch_period_ms=5_000),
        "ownership_epochs": oe,
    }


def test_validators_see_learner_tier_joiners_and_detect_departure_and_vouch_expiry():
    vs0, vp0, _ = _mk_key("lt-v0")
    vs1, vp1, _ = _mk_key("lt-v1")
    r_seed, r_pub, _ = _mk_key("lt-relay0")
    r_peer = ids.peer_id(r_pub)
    _, pub_l0, pid_l0 = _mk_key("lt-l0")

    run = _make_two_tier_run([("val-0", vp0), ("val-1", vp1)], B=2)
    store = _MemStore()
    now_ms = int(time.time() * 1000)

    # Admit learner via open_admission (NO members/0/part/* or sess/* row!).
    raw_adm = OA.build_admission_record(
        run_object=run,
        participant_id=pid_l0,
        node_pubkey=pub_l0,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 5_000,
        expires_at_ms=now_ms + 300_000,
        attestation_digest=b"\x00" * 32,
        validator_seeds={"val-0": vs0, "val-1": vs1},
    )
    OA.OpenAdmissionStoreReader(store, run).put_admission_record(raw_adm, pid_l0, now_ms=now_ms)

    # Write learner-tier session pointer + relay vouch ONLY.
    lstore = LT.LearnerAdmissionStore(store, run)
    lstore.claim_session_pointer(
        pid_l0,
        incarnation=1,
        relay_peer_id=r_peer,
        session_nonce=b"\x01" * 16,
        now_ms=now_ms - 1_000,
        relay_lease_id=77,
    )
    vouch = LT.build_relay_vouch(
        run,
        relay_seed=r_seed,
        vouch_seq=1,
        session_set_root=LT.EMPTY_MERKLE_ROOT,
        session_count=1,
        revocation_epoch=0,
        issued_unix_ms=now_ms - 500,
        expires_unix_ms=now_ms + 15_000,
        relay_lease_id=77,
    )
    lstore.put_vouch(r_peer, vouch, lease_id=77)

    # 1. Planner MUST discover learner-tier joiner as live CandidateNode!
    live, dead, info = candidates_from_control_store(store, run, now_ms=now_ms)
    assert [c.participant_id for c in live] == [pid_l0]
    assert info[pid_l0]["tier"] == "learner"
    assert pid_l0 not in dead

    # 2. If relay vouch expires, learner-tier joiner MUST be marked dead!
    live_exp, dead_exp, info_exp = candidates_from_control_store(store, run, now_ms=now_ms + 25_000)
    assert live_exp == []
    assert pid_l0 in dead_exp
    assert "vouch" in info_exp[pid_l0]["reason"]

    # 3. If learner departs cleanly, learner-tier joiner MUST be marked dead!
    lstore.mark_departed(pid_l0, 1, reason="clean_leave", now_ms=now_ms)
    live_dep, dead_dep, info_dep = candidates_from_control_store(store, run, now_ms=now_ms)
    assert live_dep == []
    assert pid_l0 in dead_dep


def test_validator_enforces_sealed_block_cap_and_eligibility_and_persists_fences(tmp_path):
    vs0, vp0, _ = _mk_key("pol-v0")
    vs1, vp1, _ = _mk_key("pol-v1")
    _, pub0, p0 = _mk_key("pol-n0")
    _, pub1, p1 = _mk_key("pol-n1")

    # Seal max_blocks_per_node = 1 for B = 2!
    run = _make_two_tier_run([("val-0", vp0), ("val-1", vp1)], B=2, max_blocks_per_node=1)
    store = _MemStore()
    now_ms = int(time.time() * 1000)
    for pub, pid in ((pub0, p0), (pub1, p1)):
        raw_adm = OA.build_admission_record(
            run_object=run,
            participant_id=pid,
            node_pubkey=pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms - 5_000,
            expires_at_ms=now_ms + 300_000,
            attestation_digest=b"\x00" * 32,
            validator_seeds={"val-0": vs0, "val-1": vs1},
        )
        OA.OpenAdmissionStoreReader(store, run).put_admission_record(raw_adm, pid, now_ms=now_ms)

    state_file = tmp_path / "val0_state.json"
    val = OwnershipValidatorNode(
        validator_id="val-0",
        seed=vs0,
        store=store,
        run_object=run,
        clock_ms=lambda: now_ms,
        state_path=state_file,
    )
    c0 = CandidateNode(participant_id=p0, incarnation=1, composer_id=10, capacity_class="spark-gb10-128", owner_eligible=True)
    c1_inelig = CandidateNode(participant_id=p1, incarnation=1, composer_id=11, capacity_class="spark-gb10-128", owner_eligible=False)

    # 1. Proposal assigning 2 blocks to p0 violates sealed max_blocks_per_node=1 -> MUST refuse!
    bad_cap_body = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": now_ms,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 10, "term": 1,
             "state": "ACTIVE", "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 10, "term": 1,
             "state": "ACTIVE", "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": [{"participant_id": p0, "incarnation": 1, "composers": [10]}],
    }
    raw_bad_cap = cbor.encode(bad_cap_body)
    with pytest.raises(DynError) as exc_cap:
        val.verify_proposal(
            {"v": 1, "run_id": run["run_id"], "epoch": 0, "body": raw_bad_cap,
             "body_digest": hashlib.sha256(raw_bad_cap).digest(), "fences": []},
            latest_ep=None, live_candidates=[c0], dead_pids=set(), liveness_info={},
        )
    assert exc_cap.value.status in (D.REFUSED_POLICY, D.REFUSED_CAPACITY)

    # 2. Proposal assigning block 1 to ineligible c1_inelig -> MUST refuse!
    bad_elig_body = dict(
        bad_cap_body,
        blocks=[
            bad_cap_body["blocks"][0],
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 11, "term": 1,
             "state": "ACTIVE", "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        composer_map=sorted(
            [
                {"participant_id": p0, "incarnation": 1, "composers": [10]},
                {"participant_id": p1, "incarnation": 1, "composers": [11]},
            ],
            key=lambda r: (r["participant_id"], r["incarnation"]),
        ),
    )
    raw_bad_elig = cbor.encode(bad_elig_body)
    with pytest.raises(DynError) as exc_elig:
        val.verify_proposal(
            {"v": 1, "run_id": run["run_id"], "epoch": 0, "body": raw_bad_elig,
             "body_digest": hashlib.sha256(raw_bad_elig).digest(), "fences": []},
            latest_ep=None, live_candidates=[c0, c1_inelig], dead_pids=set(), liveness_info={},
        )
    assert exc_elig.value.status in (D.REFUSED_POLICY, D.REFUSED_CAPACITY)

    # 3. Fence ledger MUST persist across validator restarts and refuse conflicting fences!
    f1 = {
        "block": 0, "fenced_term": 1, "fenced_pid": p0, "fenced_inc": 1,
        "fence_mode": "lease_expired", "reason": "timeout", "epoch": 1, "lease_expired_at_ms": now_ms,
    }
    val._sign_and_store_fence_vote(f1)
    val_restarted = OwnershipValidatorNode(
        validator_id="val-0",
        seed=vs0,
        store=store,
        run_object=run,
        clock_ms=lambda: now_ms,
        state_path=state_file,
    )
    f_conflict = dict(f1, fenced_pid=p1)
    with pytest.raises(DynError) as exc_fence:
        val_restarted._sign_and_store_fence_vote(f_conflict)
    assert exc_fence.value.status == D.PAYLOAD_FORK


def test_single_key_collaborative_admission_voting_across_independent_validators():
    vs0, vp0, _ = _mk_key("adm-v0")
    vs1, vp1, _ = _mk_key("adm-v1")
    vs2, vp2, _ = _mk_key("adm-v2")
    _, pub_j, pid_j = _mk_key("adm-joiner")

    run = _make_two_tier_run([("val-0", vp0), ("val-1", vp1), ("val-2", vp2)], B=2)
    store = _MemStore()
    now_ms = int(time.time() * 1000)

    # Submit an unsigned admission request to members/0/open-admit-req/<pid>.
    mpart = S.Partition(run["run_id"], "members")
    req = {
        "v": 1,
        "participant_id": pid_j,
        "node_pubkey": pub_j,
        "capacity_class": "spark-gb10-128",
        "incarnation_min": 1,
        "incarnation_max": 16,
        "requested_at_ms": now_ms,
    }
    store.put(mpart.key(S.rest(OA.PREFIX_REQUEST, pid_j)), cbor.encode(req))

    # Three independent validator nodes, EACH holding ONLY its own single seed!
    vals = [
        OwnershipValidatorNode(
            validator_id=f"val-{i}",
            seed=sd,
            store=store,
            run_object=run,
            clock_ms=lambda: now_ms,
            auto_adopt=False,
        )
        for i, sd in enumerate((vs0, vs1, vs2))
    ]
    # After 1 validator ticks: NOT yet admitted (threshold=2).
    vals[0].tick()
    reader = OA.OpenAdmissionStoreReader(store, run)
    with pytest.raises(DynError):
        reader.verify_participant(pid_j, 1, node_pubkey=pub_j, now_ms=now_ms)

    # After 2nd independent validator ticks: quorum 2-of-3 assembled and verified!
    vals[1].tick()
    rec, _rev = reader.verify_participant(pid_j, 1, node_pubkey=pub_j, now_ms=now_ms)
    assert rec["participant_id"] == pid_j
    assert rec["capacity_class"] == "spark-gb10-128"


def test_kit_launch_common_ownership_validator_subcommand_and_single_key_guard(tmp_path):
    from ops.launch.fine3 import launch_common

    parser = launch_common._build_arg_parser()
    ns = parser.parse_args([
        "ownership-validator",
        "--validator-id", "val-00",
        "--validator-dir", str(tmp_path / "val-00"),
        "--run-object", str(tmp_path / "run-object.cbor"),
        "--etcd-endpoints", "http://127.0.0.1:2379",
    ])
    assert ns.cmd == "ownership-validator"
    assert ns.validator_id == "val-00"

    # Guard: a validator host directory with TWO *.seed files MUST be refused fail-closed!
    vdir = tmp_path / "bad-val-dir"
    vdir.mkdir()
    (vdir / "val-00.seed").write_bytes(b"\x01" * 32)
    (vdir / "val-01.seed").write_bytes(b"\x02" * 32)
    with pytest.raises(SystemExit, match="single validator key"):
        launch_common._ensure_single_validator_key_dir(vdir, vdir / "val-00.seed")
