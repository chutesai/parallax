"""Failing-first tests for Item 5 runtime fixes:
1. Exact refusal reason propagated by _accept_evl_publish (e.g. evl_fenced:writer_fenced,
   evl_fenced:missing_writer_auth, evl_fenced:superseded_epoch, evl_fenced:not_key_holder).
2. Fence check actually refuses old incarnation with CURRENT epoch number and valid proof
   (both before epoch commit and after failover epoch commit) with exact reason 'writer_fenced'.
3. Independent recomputation verifier matches folded expert state bit-exactly and catches a 1-element mutation.
"""
from __future__ import annotations

import hashlib
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    ZERO_STATE_DIGEST,
    publish_block_writer_fence,
    publish_ownership_epoch,
    sign_block_writer_fence,
    sign_ownership_epoch,
    sign_writer_publish_auth,
)
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import BackboneServicer
from mesh.runtime.federated_relora_state import encode_federated_expert_state
from mesh.wire import ids


def _mk_key(tag: str) -> tuple[bytes, bytes, str]:
    seed = hashlib.sha256(f"item5-{tag}".encode()).digest()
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
        return True, self._rev


class _StubBackboneStore:
    def load_assignments(self, _run_id):
        return "", ""

    def load_retired_members(self, _run_id):
        return set()


def _make_kf_bytes(run_id: str, key: ExpertStateKey, *, version: int, term: int, epoch: int) -> bytes:
    codes = torch.zeros(16, dtype=torch.int8)
    alphas = torch.tensor([1.0, 1.0], dtype=torch.float32)
    carry = torch.zeros(4, dtype=torch.bfloat16)
    enc = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8),
        codes,
        alphas,
        carry,
        kind="keyframe",
        base_version=-1,
        new_version=version,
        scale_version=version,
        contribution_sequences=torch.full((2,), -1, dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=epoch,
        key=key,
        kind="keyframe",
        codec="federated-relora-state-v2",
        base_version=-1,
        new_version=version,
        update_id=f"u-{epoch}-{term}-{version}",
        source_step=version,
        activation_step=version,
        base_checksum="",
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=term,
    ).to_bytes()


def test_fence_refuses_old_incarnation_at_current_epoch_and_accept_evl_publish_reports_exact_reason():
    vs0, vp0, _ = _mk_key("v0")
    vs1, vp1, _ = _mk_key("v1")
    s0, pub0, p0 = _mk_key("old")
    s1, pub1, p1 = _mk_key("adopter")
    s2, pub2, p2 = _mk_key("other")
    validators = [{"validator_id": "val-0", "pubkey": vp0}, {"validator_id": "val-1", "pubkey": vp1}]
    now_ms = int(time.time() * 1000)

    run = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "rank_count": 1,
        "allowed_capacity_classes": ["spark-gb10-128"],
        "geometry": {"layers": 2, "experts": 4, "B": 2, "slots": 8},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"v": 1, "run_id": "22" * 16, "relays": ["127.0.0.1:1"], "expert_lane": True},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {"v": 1, "threshold": 2, "validators": validators},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 300_000,
            "max_record_ttl_ms": 600_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    store = _MemStore()
    for pub, pid in ((pub0, p0), (pub1, p1), (pub2, p2)):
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

    # Publish Epoch 0: p0 owns block 0 (term=1), p1 owns block 1 (term=1).
    body0 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": 1,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": sorted(
            [
                {"participant_id": p0, "incarnation": 1, "composers": [0]},
                {"participant_id": p1, "incarnation": 1, "composers": [1]},
            ],
            key=lambda r: (r["participant_id"], r["incarnation"]),
        ),
    }
    ep0_signed = sign_ownership_epoch(body0, [("val-0", vs0), ("val-1", vs1)])
    publish_ownership_epoch(store, run, ep0_signed)

    # Fence p0 at (block=0, term=1), then publish Epoch 1 assigning block 0 to p1 (term=2).
    fence0 = sign_block_writer_fence(
        run_object=run,
        block=0,
        fenced_term=1,
        fenced_pid=p0,
        fenced_inc=1,
        fence_mode="lease_expired",
        reason="killed_mid_fold",
        epoch=1,
        lease_expired_at_ms=now_ms,
        validator_signers=[("val-0", vs0), ("val-1", vs1)],
    )
    publish_block_writer_fence(store, run, fence0)

    srv = BackboneServicer.__new__(BackboneServicer)
    srv.store = _StubBackboneStore()
    srv._runs = {run["run_id"]: SimpleNamespace(world_size=3)}
    srv._runs_lock = threading.RLock()
    srv._metrics = {}
    srv._metrics_lock = threading.Lock()
    srv._evl_enabled = lambda: True
    srv._evl_for = lambda _rid: SimpleNamespace()
    srv._holder_composers = lambda _rid: None
    srv._pending_fenced_composers = lambda _rid: set()
    srv._evl_resolve_assignment = lambda _rid: ""
    srv._record = lambda name, delta=1: srv._metrics.__setitem__(name, srv._metrics.get(name, 0) + delta)
    rt = SimpleNamespace(ro=run, store=store, current_head=lambda: SimpleNamespace(head={"seq": 5}))
    srv.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=rt))

    # Window BEFORE Epoch 1 commits: p0 sends CURRENT epoch=0 + valid proof -> MUST return 'evl_fenced:writer_fenced'
    frame_e0 = _make_kf_bytes(run["run_id"], ExpertStateKey(0, 0), version=2, term=1, epoch=0)
    auth_p0_e0 = sign_writer_publish_auth(
        node_seed=s0, run_id=run["run_id"], participant_id=p0, incarnation=1,
        composer_id=0, epoch=0, payload=frame_e0, channel="evl-state",
    )
    hdr0 = pb.Header(run_id=run["run_id"], composer_id=0, kind="state_keyframe", total_bytes=len(frame_e0))
    ack_pre = srv._accept_evl_publish(srv._runs[run["run_id"]], hdr0, frame_e0, relayed=False, auth_raw=auth_p0_e0)
    assert not ack_pre.accepted
    assert "writer_fenced" in ack_pre.error

    # Now commit Epoch 1 (p1 owns block 0 at term=2).
    from mesh.control.ownership_epoch import verify_ownership_epoch

    ep0_ver = verify_ownership_epoch(ep0_signed, run)
    body1 = {
        "v": 1,
        "run_genesis_id": run["run_genesis_id"],
        "run_id": run["run_id"],
        "lineage_id": run["lineage_id"],
        "epoch": 1,
        "prev_epoch_digest": ep0_ver.body_digest,
        "effective_head_seq": 0,
        "created_unix_ms": 2,
        "blocks": [
            {"block": 0, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "failover", "handoff_state_digest": hashlib.sha256(b"snap").digest()},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "retain", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": [{"participant_id": p1, "incarnation": 1, "composers": [1]}],
    }
    publish_ownership_epoch(store, run, sign_ownership_epoch(body1, [("val-0", vs0), ("val-1", vs1)]))

    # AFTER Epoch 1 commits: fenced old incarnation p0 probes with CURRENT epoch=1 and VALID Ed25519 proof!
    # MUST still be refused specifically as 'writer_fenced'!
    frame_e1 = _make_kf_bytes(run["run_id"], ExpertStateKey(0, 0), version=3, term=2, epoch=1)
    auth_p0_e1 = sign_writer_publish_auth(
        node_seed=s0, run_id=run["run_id"], participant_id=p0, incarnation=1,
        composer_id=0, epoch=1, payload=frame_e1, channel="evl-state",
    )
    ack_post = srv._accept_evl_publish(srv._runs[run["run_id"]], hdr0, frame_e1, relayed=False, auth_raw=auth_p0_e1)
    assert not ack_post.accepted
    assert "writer_fenced" in ack_post.error

    # Meanwhile, an unrelated non-holder p2 probing with CURRENT epoch=1 gets 'not_key_holder'!
    auth_p2_e1 = sign_writer_publish_auth(
        node_seed=s2, run_id=run["run_id"], participant_id=p2, incarnation=1,
        composer_id=2, epoch=1, payload=frame_e1, channel="evl-state",
    )
    hdr2 = pb.Header(run_id=run["run_id"], composer_id=2, kind="state_keyframe", total_bytes=len(frame_e1))
    ack_other = srv._accept_evl_publish(srv._runs[run["run_id"]], hdr2, frame_e1, relayed=False, auth_raw=auth_p2_e1)
    assert not ack_other.accepted
    assert "not_key_holder" in ack_other.error

    # Unsigned probe gets 'missing_writer_auth'!
    ack_unsigned = srv._accept_evl_publish(srv._runs[run["run_id"]], hdr2, frame_e1, relayed=False, auth_raw=None)
    assert not ack_unsigned.accepted
    assert "missing_writer_auth" in ack_unsigned.error


def test_independent_recompute_verifier_bit_exact_and_catches_mutation_and_sqlite_audit(tmp_path):
    """Independent recomputation from 16 learners' signed evidence matches folded state bit-exactly,
    catches a 1-element mutation, and SQLite expert_log audit catches a forged two-writer fork.
    """
    import sqlite3
    from mesh.control.ownership_recompute_verifier import (
        audit_sqlite_evl_two_writer_history,
        independent_recompute_expert_fold,
        sign_learner_evidence,
        verify_folded_state_against_recomputation,
        verify_mutation_is_caught,
    )
    from mesh.runtime.backbone.store import _EVL_SCHEMA
    from mesh.runtime.owner_assignment import BlockGeometry

    run_id = "aa" * 16
    torch.manual_seed(123)
    d_in, d_out, rank = 16, 16, 4
    pre_t_up = (torch.randint(0, 3, (d_out, d_in), dtype=torch.int64) - 1).to(torch.int8)
    pre_t_dn = (torch.randint(0, 3, (d_in, d_out), dtype=torch.int64) - 1).to(torch.int8)
    pre_a_up, pre_a_dn = 0.25, 0.25

    pubkeys = {}
    signed_items = []
    for i in range(16):
        seed, pub, pid = _mk_key(f"learner-{i}")
        pubkeys[pid] = pub
        g = torch.Generator().manual_seed(500 + i)
        ev = sign_learner_evidence(
            node_seed=seed,
            run_id=run_id,
            participant_id=pid,
            incarnation=1,
            update_id=f"ev-{i}",
            wire_key="moe0.expert0",
            base_version=0,
            weight=float(1 + (i % 3)),
            lora_scale=0.5,
            up_A=torch.randn((rank, d_in), generator=g) * 0.2,
            up_B=torch.randn((d_out, rank), generator=g) * 0.2,
            dn_A=torch.randn((rank, d_out), generator=g) * 0.2,
            dn_B=torch.randn((d_in, rank), generator=g) * 0.2,
        )
        signed_items.append(ev)

    ref = independent_recompute_expert_fold(
        run_id=run_id,
        pre_t_up=pre_t_up,
        pre_t_dn=pre_t_dn,
        pre_a_up=pre_a_up,
        pre_a_dn=pre_a_dn,
        signed_evidence=signed_items,
        pubkeys_by_pid=pubkeys,
        update_scale=True,
    )
    assert ref["verified_evidence_count"] == 16
    verify_folded_state_against_recomputation(
        observed_t_up=ref["t_up"],
        observed_t_dn=ref["t_dn"],
        observed_a_up=ref["a_up"],
        observed_a_dn=ref["a_dn"],
        recomputed=ref,
    )
    # 1-element mutation MUST be caught!
    mut_res = verify_mutation_is_caught(
        observed_t_up=ref["t_up"],
        observed_t_dn=ref["t_dn"],
        observed_a_up=ref["a_up"],
        observed_a_dn=ref["a_dn"],
        recomputed=ref,
    )
    assert mut_res["mutation_caught"] is True

    # SQLite expert_log two-writer auditor: clean history passes, conflicting checksum at same version fails!
    db0 = tmp_path / "r0.evl.db"
    db1 = tmp_path / "r1.evl.db"
    for db_p in (db0, db1):
        conn = sqlite3.connect(db_p)
        conn.executescript(_EVL_SCHEMA)
        conn.execute(
            "INSERT INTO expert_log (run_id, wire_key, kind, base_version, new_version, base_checksum, "
            "new_checksum, writer_term, membership_epoch, update_id, cid, nbytes, stored_at, applied) "
            "VALUES (?, ?, 'keyframe', -1, 1, '', 'ck-v1', 1, 1, 'u1', 'cid1', 100, 1.0, 1)",
            (run_id, "moe0.expert0"),
        )
        conn.commit()
        conn.close()

    geom = BlockGeometry.create({0: [(0, 0)], 1: [(0, 1)]}, rank_count=1, record_version=2)
    clean_audit = audit_sqlite_evl_two_writer_history([db0, db1], run_id=run_id, verified_epoch_chain=[], geometry=geom)
    assert clean_audit["passed"] is True
    assert clean_audit["two_writer_violations"] == []

    # Inject a conflicting second writer at (moe0.expert0, v1) in relay-1's SQLite DB -> MUST fail!
    conn = sqlite3.connect(db1)
    conn.execute(
        "INSERT INTO expert_log (run_id, wire_key, kind, base_version, new_version, base_checksum, "
        "new_checksum, writer_term, membership_epoch, update_id, cid, nbytes, stored_at, applied) "
        "VALUES (?, ?, 'keyframe', -1, 1, '', 'ck-FORK', 1, 1, 'u1-fork', 'cid1b', 100, 2.0, 1)",
        (run_id, "moe0.expert0"),
    )
    conn.commit()
    conn.close()
    fork_audit = audit_sqlite_evl_two_writer_history([db0, db1], run_id=run_id, verified_epoch_chain=[], geometry=geom)
    assert fork_audit["passed"] is False
    assert any("two-writer fork" in v for v in fork_audit["two_writer_violations"])
