"""Tests for independent 2-of-3 validator signing, anti-equivocation, keyless proposals,
zero-learner start, automatic dead-owner detection/adoption, and frozen-block alarms (items 5 & 6).
"""
from __future__ import annotations

import hashlib
import time

import pytest
from nacl.signing import SigningKey

from mesh.control import members as M
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    publish_handoff_ready,
    read_block_writer_fence,
    read_latest_ownership_epoch,
    read_verified_epoch_chain,
)
from mesh.control.ownership_planner import (
    CandidateNode,
    candidates_from_control_store,
    plan_ownership_epoch,
)
from mesh.control.ownership_validator import (
    OwnershipValidatorNode,
    propose_ownership_epoch,
    read_frozen_blocks_alarm,
)
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _mk_key(seed_byte: int) -> tuple[bytes, bytes, str]:
    seed = bytes([seed_byte]) * 32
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
        self._history: dict[int, dict[str, _MemRow]] = {1: {}}
        self._rev = 1

    def get(self, key: str, revision=None):
        if revision is not None and int(revision) in self._history:
            return self._history[int(revision)].get(key), int(revision)
        return self._kv.get(key), self._rev

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._kv[key] = _MemRow(key, bytes(value), self._rev)
        self._history[self._rev] = dict(self._kv)
        return self._rev

    def delete(self, key: str):
        self._rev += 1
        self._kv.pop(key, None)
        self._history[self._rev] = dict(self._kv)
        return self._rev

    def range_prefix(self, prefix: str, revision=None):
        snap = self._history[int(revision)] if (revision is not None and int(revision) in self._history) else self._kv
        rows = [r for k, r in sorted(snap.items()) if k.startswith(prefix)]
        return rows, (int(revision) if revision is not None else self._rev)

    def txn(self, compares, successes, failures=()):
        for cmp_op in compares:
            kind, key = cmp_op[0], cmp_op[1]
            row = self._kv.get(key)
            if kind == "absent" and row is not None:
                return False, self._rev
            if kind == "value" and (row is None or row.value != cmp_op[2]):
                return False, self._rev
        self._rev += 1
        for op in successes:
            if op[0] == "put":
                self._kv[op[1]] = _MemRow(op[1], bytes(op[2]), self._rev)
        self._history[self._rev] = dict(self._kv)
        return True, self._rev


def _make_run(validators: list[dict], *, B: int = 2, threshold: int = 2) -> dict:
    return {
        "v": 2,
        "run_genesis_id": "c" * 32,
        "run_id": "b" * 32,
        "lineage_id": "a" * 32,
        "rank_count": 1,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "geometry": {"layers": 2, "experts": 8, "B": B, "slots": 16},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": threshold,
            "validators": validators,
        },
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": threshold,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }


def _register_live_member(
    store: _MemStore,
    run: dict,
    *,
    node_pub: bytes,
    node_pid: str,
    composer_id: int,
    v_seeds: dict[str, bytes],
    now_ms: int,
    capacity_class: str = "spark-gb10-128",
    admit: bool = True,
    fresh_until_ms: int | None = None,
    owner_eligible: bool = True,
    incarnation: int = 1,
):
    if admit:
        raw_adm = OA.build_admission_record(
            run_object=run,
            participant_id=node_pid,
            node_pubkey=node_pub,
            capacity_class=capacity_class,
            incarnation_min=1,
            incarnation_max=100,
            admitted_at_ms=now_ms - 1000,
            expires_at_ms=now_ms + 3_600_000,
            attestation_digest=b"\x00" * 32,
            validator_seeds=v_seeds,
        )
        OA.OpenAdmissionStoreReader(store, run).put_admission_record(raw_adm, node_pid, now_ms=now_ms)

    mpart = S.Partition(run["run_id"], "members")
    part_rec = {
        "v": 1,
        "participant_id": node_pid,
        "node_pubkey": node_pub,
        "incarnation": int(incarnation),
        "term": 1,
        "status": "live",
        "launch_generation": 1,
        "launch_nonce_digest": hashlib.sha256(node_pid.encode()).digest(),
        "token_id": hashlib.sha256(f"tok-{node_pid}".encode()).hexdigest(),
        "capacity_class": capacity_class,
        "package_digest": hashlib.sha256(b"pkg").digest(),
        "composer_base": int(composer_id),
        "composer_count": 1,
        "owner_eligibility": bool(owner_eligible),
        "admitted_unix_ms": now_ms - 500,
    }
    store.put(mpart.key(f"part/{node_pid}"), M.PARTICIPANT_RECORD.encode(part_rec))
    sess_rec = {
        "v": 1,
        "participant_id": node_pid,
        "incarnation": int(incarnation),
        "lease_id": str(1000 + composer_id),
        "heartbeat_seq": 5,
        "rank_progress": [1],
        "rank_baseline": [0],
        "rank_progress_at": [now_ms - 100],
        "training_entitled": True,
        "progress_vector_digest": M.digest([1]),
        "progress_observed_at": now_ms - 100,
        "fresh_until": int(fresh_until_ms if fresh_until_ms is not None else now_ms + 60_000),
        "liveness_owner": b"relay-0000",
        "liveness_owner_term": 1,
    }
    store.put(mpart.key(f"sess/{node_pid}"), M.SESSION_RECORD.encode(sess_rec))
    from mesh.control.ownership_planner import publish_relay_observation

    publish_relay_observation(
        store,
        run,
        participant_id=node_pid,
        incarnation=int(incarnation),
        session_opened_ms=now_ms - 120_000,
        completed_grants=10,
        measured_bytes_per_s=6_400_000_000.0 if capacity_class == "spark-gb10-128" else 3_200_000_000.0,
        flap_count=0,
        observed_unix_ms=now_ms,
        relay_id="relay-0",
    )


def test_deterministic_plan_has_no_wall_clock_and_zero_learner_start():
    """Verify Finding 11 (deterministic record bytes) and zero-learner run start."""
    v0_s, v0_p, _ = _mk_key(1)
    v1_s, v1_p, _ = _mk_key(2)
    v2_s, v2_p, _ = _mk_key(3)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_p},
        {"validator_id": "val-1", "pubkey": v1_p},
        {"validator_id": "val-2", "pubkey": v2_p},
    ]
    run = _make_run(validators, B=2, threshold=2)

    # Start with ZERO learners: all blocks FROZEN, deterministic bytes with no wall clock!
    body_a = plan_ownership_epoch(run, [], effective_head_seq=0)
    time.sleep(0.01)
    body_b = plan_ownership_epoch(run, [], effective_head_seq=0)
    assert cbor.encode(body_a) == cbor.encode(body_b)
    assert all(b["state"] == "FROZEN" for b in body_a["blocks"])
    assert body_a["composer_map"] == []


def test_independent_2_of_3_validators_sign_keyless_proposals_and_auto_adopt():
    """Full lifecycle with 3 independent validator processes (threshold 2-of-3):
    1. Start with 0 learners -> Epoch 0 (all FROZEN) proposed keyless, signed by 2 of 3 validators.
    2. 3 open-admission learners join -> validators auto-unfreeze into Epoch 1!
    3. Keyless planned handoff proposal -> validators verify handoff-ready + bundle digest -> Epoch 2!
    4. Active owner dies (session lease expires) -> validators AUTOMATICALLY detect, fence old writer,
       sign & publish Epoch 3 moving block to live standby!
    5. Validator refuses conflicting epoch (anti-equivocation) and refuses unadmitted/dead writers!
    """
    v0_s, v0_p, _ = _mk_key(10)
    v1_s, v1_p, _ = _mk_key(11)
    v2_s, v2_p, _ = _mk_key(12)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_p},
        {"validator_id": "val-1", "pubkey": v1_p},
        {"validator_id": "val-2", "pubkey": v2_p},
    ]
    v_seeds = {"val-0": v0_s, "val-1": v1_s}
    run = _make_run(validators, B=2, threshold=2)
    store = _MemStore()
    now_box = [1_700_000_000_000]
    head_box = [5]

    evl_digs = {
        0: hashlib.sha256(b"evl-snap-b0").digest(),
        1: hashlib.sha256(b"evl-snap-b1").digest(),
    }
    bundle_digs: dict[tuple[int, int], bytes] = {}

    def _mk_val(vid: str, seed: bytes) -> OwnershipValidatorNode:
        return OwnershipValidatorNode(
            validator_id=vid,
            seed=seed,
            store=store,
            run_object=run,
            evl_digest_provider=lambda blk: evl_digs[int(blk)],
            bundle_digest_provider=lambda ep, blk: bundle_digs.get((int(ep), int(blk))),
            head_seq_provider=lambda: head_box[0],
            clock_ms=lambda: now_box[0],
            auto_adopt=True,
        )

    # Three completely independent validator instances, each holding ONLY its own key!
    val0 = _mk_val("val-0", v0_s)
    val1 = _mk_val("val-1", v1_s)
    val2 = _mk_val("val-2", v2_s)

    # 1. Start with ZERO learners: operator proposes Epoch 0 keyless (no seeds!).
    body0 = plan_ownership_epoch(run, [], effective_head_seq=0)
    propose_ownership_epoch(store, run, body=body0, mode="genesis")

    # One validator alone is below threshold=2 -> NOT committed yet.
    r0 = val0.tick()
    assert r0["signed_any"] is True and r0["published_epoch"] is None
    assert read_latest_ownership_epoch(store, run) is None

    # Second independent validator verifies & signs -> quorum 2-of-3 reached -> Epoch 0 commits!
    r1 = val1.tick()
    assert r1["published_epoch"] == 0
    ep0 = read_latest_ownership_epoch(store, run)
    assert ep0 is not None and ep0.epoch == 0 and ep0.signers == ("val-0", "val-1")

    # 2. Admit & register 3 live open-admission learners (ZERO pre-sealed identities!).
    _, pub_n0, p0 = _mk_key(20)
    _, pub_n1, p1 = _mk_key(21)
    _, pub_n2, p2 = _mk_key(22)
    _register_live_member(store, run, node_pub=pub_n0, node_pid=p0, composer_id=0, v_seeds=v_seeds, now_ms=now_box[0])
    _register_live_member(store, run, node_pub=pub_n1, node_pid=p1, composer_id=1, v_seeds=v_seeds, now_ms=now_box[0])
    _register_live_member(store, run, node_pub=pub_n2, node_pid=p2, composer_id=2, v_seeds=v_seeds, now_ms=now_box[0])

    # Validators AUTOMATICALLY detect live admitted candidates and unfreeze blocks 0 & 1 into Epoch 1!
    t0 = val0.tick()
    assert t0["auto_proposed"] is True and t0["published_epoch"] is None
    t2 = val2.tick()
    assert t2["published_epoch"] == 1
    ep1 = read_latest_ownership_epoch(store, run)
    assert ep1 is not None and ep1.epoch == 1 and ep1.signers == ("val-0", "val-2")
    assert all(b["state"] == "ACTIVE" for b in ep1.blocks)

    # Identify current writers and standby in Epoch 1.
    active_writers = {b["writer_pid"] for b in ep1.blocks}
    standby_pid = ({p0, p1, p2} - active_writers).pop()
    b0_writer = ep1.block_entry(0)["writer_pid"]
    b0_writer_cid = ep1.block_entry(0)["writer_composer_id"]
    b0_term = ep1.block_entry(0)["term"]

    # 3. Keyless PLANNED handoff moving block 0 to `standby_pid` in Epoch 2.
    head_box[0] = 15
    live_cands, _, _ = candidates_from_control_store(store, run, now_ms=now_box[0])
    planned_dig = hashlib.sha256(b"planned-bundle-ep2-b0").digest()
    body2 = plan_ownership_epoch(
        run,
        live_cands,
        previous=ep1,
        effective_head_seq=head_box[0],
        promote_pids=[standby_pid],
        planned_blocks=[0, 1],
        handoff_digests={0: planned_dig, 1: planned_dig},
    )
    moved_b = next(b["block"] for b in body2["blocks"] if b["handoff_mode"] == "planned")
    donor_b = ep1.block_entry(moved_b)
    # Without handoff-ready in etcd, validators MUST REFUSE the planned proposal!
    propose_ownership_epoch(store, run, body=body2, mode="planned")
    ref_tick = val0.tick()
    assert ref_tick["signed_any"] is False and ref_tick["refused_proposals"]

    # Record donor's handoff-ready + matching relay bundle digest -> now 2-of-3 validators sign & commit Epoch 2!
    publish_handoff_ready(
        store, run["run_id"], target_epoch=2, block=moved_b,
        donor_composer_id=donor_b["writer_composer_id"], donor_term=donor_b["term"],
        state_digest=planned_dig, nbytes=1024, step=10,
        donor_pid=donor_b["writer_pid"], donor_inc=donor_b["writer_inc"],
    )
    bundle_digs[(2, moved_b)] = planned_dig
    assert val1.tick()["signed_any"] is True
    assert val2.tick()["published_epoch"] == 2
    ep2 = read_latest_ownership_epoch(store, run)
    assert ep2 is not None and ep2.epoch == 2 and ep2.block_entry(moved_b)["writer_pid"] == standby_pid

    # 4. Anti-equivocation check: val1 already signed epoch 2; a conflicting epoch 2 MUST raise PAYLOAD_FORK!
    bad_body2 = dict(body2, effective_head_seq=999)
    bad_bytes = cbor.encode(bad_body2)
    with pytest.raises(DynError) as eq_exc:
        val1.verify_proposal(
            {"v": 1, "run_id": run["run_id"], "epoch": 2, "body": bad_bytes, "body_digest": hashlib.sha256(bad_bytes).digest(), "fences": []},
            latest_ep=ep1, live_candidates=live_cands, dead_pids=set(), liveness_info={},
        )
    assert eq_exc.value.status == D.PAYLOAD_FORK

    # 5. AUTOMATIC FAILOVER: kill active owner of block 0 by expiring/deleting its etcd session lease!
    victim_pid = ep2.block_entry(0)["writer_pid"]
    victim_term = ep2.block_entry(0)["term"]
    mpart = S.Partition(run["run_id"], "members")
    store.delete(mpart.key(f"sess/{victim_pid}"))
    head_box[0] = 25

    # Validators AUTOMATICALLY detect dead owner, sign old-writer fence + failover Epoch 3!
    auto0 = val0.tick()
    assert auto0["auto_proposed"] is True and auto0["published_epoch"] is None
    auto1 = val1.tick()
    assert auto1["published_epoch"] == 3

    # Verify full chain 0->1->2->3 AND old-writer fence record published in etcd!
    chain, _ = read_verified_epoch_chain(store, run)
    assert [e.epoch for e in chain] == [0, 1, 2, 3]
    ep3 = chain[-1]
    assert ep3.block_entry(0)["state"] == "ACTIVE"
    assert ep3.block_entry(0)["writer_pid"] != victim_pid
    assert ep3.block_entry(0)["term"] == victim_term + 1
    assert ep3.block_entry(0)["handoff_mode"] == "failover"
    assert ep3.block_entry(0)["handoff_state_digest"] == evl_digs[0]

    fence = read_block_writer_fence(store, run, 0, victim_term)
    assert fence is not None
    assert fence.fenced_pid == victim_pid
    assert fence.fence_mode == "lease_expired"
    assert len(fence.signers) >= 2


def test_two_nodes_no_adopter_freezes_blocks_and_alarms():
    """With 2 nodes at capacity (or no eligible adopter), dead owner's blocks freeze and emit alarm."""
    v0_s, v0_p, _ = _mk_key(30)
    v1_s, v1_p, _ = _mk_key(31)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_p},
        {"validator_id": "val-1", "pubkey": v1_p},
    ]
    v_seeds = {"val-0": v0_s, "val-1": v1_s}
    # B = 128 with 2 Sparks (each max_blocks = 64 -> 64/64; when 1 dies, survivor is at cap 64 -> 64 blocks FROZEN!).
    run = _make_run(validators, B=128, threshold=2)
    run["geometry"] = {"layers": 20, "experts": 96, "B": 128, "slots": 1920}
    store = _MemStore()
    now_ms = 1_700_000_000_000
    _, pub_n0, p0 = _mk_key(40)
    _, pub_n1, p1 = _mk_key(41)
    _register_live_member(store, run, node_pub=pub_n0, node_pid=p0, composer_id=0, v_seeds=v_seeds, now_ms=now_ms)
    _register_live_member(store, run, node_pub=pub_n1, node_pid=p1, composer_id=1, v_seeds=v_seeds, now_ms=now_ms)

    val0 = OwnershipValidatorNode(
        validator_id="val-0", seed=v0_s, store=store, run_object=run,
        evl_digest_provider=lambda blk: hashlib.sha256(f"b{blk}".encode()).digest(),
        clock_ms=lambda: now_ms,
    )
    val1 = OwnershipValidatorNode(
        validator_id="val-1", seed=v1_s, store=store, run_object=run,
        evl_digest_provider=lambda blk: hashlib.sha256(f"b{blk}".encode()).digest(),
        clock_ms=lambda: now_ms,
    )

    live_cands, _, _ = candidates_from_control_store(store, run, now_ms=now_ms)
    body0 = plan_ownership_epoch(run, live_cands, effective_head_seq=0)
    propose_ownership_epoch(store, run, body=body0, mode="genesis")
    val0.tick()
    assert val1.tick()["published_epoch"] == 0

    # Kill p1 (session vanishes). Survivor p0 is already at max_blocks=64 -> p1's 64 blocks MUST freeze + alarm!
    mpart = S.Partition(run["run_id"], "members")
    store.delete(mpart.key(f"sess/{p1}"))

    val0.tick()
    res1 = val1.tick()
    assert res1["published_epoch"] == 1
    ep1 = read_latest_ownership_epoch(store, run)
    assert ep1 is not None
    frozen = [b["block"] for b in ep1.blocks if b["state"] == "FROZEN"]
    assert len(frozen) == 64
    alarm = read_frozen_blocks_alarm(store, run["run_id"])
    assert alarm is not None
    assert alarm["epoch"] == 1
    assert len(alarm["frozen_blocks"]) == 64
    assert alarm["reason"] == "no_eligible_adopter"


def test_open_admission_eligibility_heartbeat_timeout_and_incarnation_restart():
    """Open-admission joiner with owner_eligibility=False is eligible via capacity class;
    heartbeat silence (T_hb_max) triggers auto-fence + failover before 25-min session_ttl;
    adopter restart (inc=1 -> inc=2) fences inc=1 and lets inc=2 reclaim its block at term+1.
    """
    v0_s, v0_p, _ = _mk_key(50)
    v1_s, v1_p, _ = _mk_key(51)
    v2_s, v2_p, _ = _mk_key(52)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_p},
        {"validator_id": "val-1", "pubkey": v1_p},
        {"validator_id": "val-2", "pubkey": v2_p},
    ]
    v_seeds = {"val-0": v0_s, "val-1": v1_s, "val-2": v2_s}
    run = _make_run(validators, B=2, threshold=2)
    run["timing"] = {"T_hb": 10_000, "T_hb_max": 30_000, "session_ttl": 1_500_000}
    store = _MemStore()
    clock = [1_700_000_000_000]

    _, pub0, p0 = _mk_key(60)
    _, pub1, p1 = _mk_key(61)
    _, pub2, p2 = _mk_key(62)

    # Register p0, p1, p2 with 25-min session_ttl AND p2 with legacy owner_eligibility=False (real open-admission state!).
    _register_live_member(store, run, node_pub=pub0, node_pid=p0, composer_id=0, v_seeds=v_seeds, now_ms=clock[0], fresh_until_ms=clock[0] + 1_500_000)
    _register_live_member(store, run, node_pub=pub1, node_pid=p1, composer_id=1, v_seeds=v_seeds, now_ms=clock[0], fresh_until_ms=clock[0] + 1_500_000)
    _register_live_member(store, run, node_pub=pub2, node_pid=p2, composer_id=2, v_seeds=v_seeds, now_ms=clock[0], fresh_until_ms=clock[0] + 1_500_000, owner_eligible=False)
    mpart = S.Partition(run["run_id"], "members")

    live, dead, _ = candidates_from_control_store(store, run, now_ms=clock[0])
    assert not dead
    cand2 = next(c for c in live if c.participant_id == p2)
    assert cand2.owner_eligible is True, "open-admission joiner must be eligible via capacity class"

    evl_digs = {0: hashlib.sha256(b"hb-b0").digest(), 1: hashlib.sha256(b"hb-b1").digest()}
    vals = [
        OwnershipValidatorNode(
            validator_id=f"val-{i}", seed=s, store=store, run_object=run,
            evl_digest_provider=lambda blk: evl_digs[int(blk)],
            clock_ms=lambda: clock[0],
        )
        for i, s in enumerate((v0_s, v1_s, v2_s))
    ]

    # Epoch 0: p0 owns block 0, p1 owns block 1 (p2 is open-admission standby).
    body0 = plan_ownership_epoch(run, [c for c in live if c.participant_id in (p0, p1)], effective_head_seq=0)
    propose_ownership_epoch(store, run, body=body0, mode="genesis")
    vals[0].tick()
    assert vals[1].tick()["published_epoch"] == 0

    # Advance clock by 45s (> T_hb_max=30s, << session_ttl=1500s): p0 and p2 heartbeat, p1 does NOT (SIGKILLed)!
    clock[0] += 45_000
    for pid in (p0, p2):
        srow, _ = store.get(mpart.key(f"sess/{pid}"))
        sdoc = dict(M.SESSION_RECORD.decode(srow.value), progress_observed_at=clock[0], fresh_until=clock[0] + 1_500_000)
        store.put(mpart.key(f"sess/{pid}"), M.SESSION_RECORD.encode(sdoc))

    vals[0].tick()
    res1 = vals[1].tick()
    assert res1["published_epoch"] == 1
    ep1 = read_latest_ownership_epoch(store, run)
    assert ep1 is not None
    # p1's block moved to open-admission joiner p2!
    p1_block = next(b["block"] for b in body0["blocks"] if b["writer_pid"] == p1)
    assert ep1.block_entry(p1_block)["writer_pid"] == p2
    assert ep1.block_entry(p1_block)["writer_inc"] == 1
    assert ep1.block_entry(p1_block)["term"] == 2
    assert read_block_writer_fence(store, run, p1_block, 1) is not None

    # Now p2 restarts at incarnation=2! (part/p2 and sess/p2 advance to incarnation=2)
    clock[0] += 5_000
    for pid in (p0,):
        srow, _ = store.get(mpart.key(f"sess/{pid}"))
        sdoc = dict(M.SESSION_RECORD.decode(srow.value), progress_observed_at=clock[0], fresh_until=clock[0] + 1_500_000)
        store.put(mpart.key(f"sess/{pid}"), M.SESSION_RECORD.encode(sdoc))
    _register_live_member(store, run, node_pub=pub2, node_pid=p2, composer_id=2, incarnation=2, v_seeds=v_seeds, now_ms=clock[0], fresh_until_ms=clock[0] + 1_500_000, owner_eligible=False)

    # Validators auto-fence (p2, inc=1, term=2) and publish Epoch 2 letting (p2, inc=2) reclaim its block at term=3!
    vals[0].tick()
    res2 = vals[2].tick()
    assert res2["published_epoch"] == 2
    ep2 = read_latest_ownership_epoch(store, run)
    assert ep2 is not None
    assert ep2.block_entry(p1_block)["writer_pid"] == p2
    assert ep2.block_entry(p1_block)["writer_inc"] == 2
    assert ep2.block_entry(p1_block)["term"] == 3
    f_inc1 = read_block_writer_fence(store, run, p1_block, 2)
    assert f_inc1 is not None
    assert f_inc1.fenced_pid == p2 and f_inc1.fenced_inc == 1

    # 3. Verify that mid-restart supersession (members/0/fence/<pid>/2 with reason="supersede"
    #    while inc=3 is completing join within grace) does NOT prematurely fail over the block,
    #    while stalling past grace DOES fail over!
    store.put(
        mpart.key(f"fence/{p2}/2"),
        M.FENCE_RECORD.encode({
            "v": 1,
            "participant_id": p2,
            "incarnation": 2,
            "participant_term": 2,
            "reason": "supersede",
            "revoke_id": "a" * 32,
            "fenced_unix_ms": clock[0],
            "destination_set_cid": ids.cid(b"dest-set"),
            "destination_count": 3,
            "route_generation": 1,
            "source_generation": 1,
            "source_revision": 10,
            "final_heartbeat_seq": 5,
            "term": 1,
        }),
    )
    for v in vals:
        v.tick()
    # Must NOT have prematurely failed over during supersession restart grace!
    ep_mid = read_latest_ownership_epoch(store, run)
    assert ep_mid is not None and ep_mid.epoch == 2

    # Advance clock past heartbeat timeout (with p0 still heartbeating) -> stalled restart IS failed over!
    clock[0] += 60_000
    srow0, _ = store.get(mpart.key(f"sess/{p0}"))
    sdoc0 = dict(M.SESSION_RECORD.decode(srow0.value), progress_observed_at=clock[0], fresh_until=clock[0] + 1_500_000)
    store.put(mpart.key(f"sess/{p0}"), M.SESSION_RECORD.encode(sdoc0))
    for _ in range(3):
        for v in vals:
            v.tick()
    ep3 = read_latest_ownership_epoch(store, run)
    assert ep3 is not None and ep3.epoch == 3
    assert ep3.block_entry(p1_block)["writer_pid"] != p2

