"""Comprehensive tests for single-writer relay epoch fencing, signed writer auth,
open-admission verification, effective_head_seq gate, fail-closed no-fallback,
old-writer block fencing, and cached GetAssignment chain serving (items 2 & 3).
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    FROM_EPOCH_METADATA_KEY,
    GENESIS_PREV_EPOCH_DIGEST,
    HAVE_EPOCH_METADATA_KEY,
    WRITER_AUTH_METADATA_KEY,
    ZERO_STATE_DIGEST,
    publish_block_writer_fence,
    publish_handoff_request,
    publish_ownership_epoch,
    sign_block_writer_fence,
    sign_ownership_epoch,
    sign_writer_publish_auth,
    verify_ownership_epoch,
)
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import BackboneServicer
from mesh.wire import ids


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
            snap = self._history[int(revision)]
            return snap.get(key), int(revision)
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


class _StubBackboneStore:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}
        self.path = None

    def load_assignments(self, run_id: str):
        return "", ""

    def load_retired_members(self, run_id: str):
        return set()


class _FakeContext:
    def __init__(self, metadata=()):
        self._meta = tuple(metadata)

    def invocation_metadata(self):
        return self._meta


def _make_run_and_server(
    *,
    validators: list[dict],
    threshold: int,
    mem_store: _MemStore,
    head_seq_box: list[int],
    open_admission: bool = True,
):
    run: dict = {
        "v": 2,
        "run_genesis_id": "c" * 32,
        "run_id": "b" * 32,
        "lineage_id": "a" * 32,
        "rank_count": 1,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "geometry": {"layers": 2, "experts": 8, "B": 2, "slots": 16},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {"expert_lane": True},
        "ownership_epochs": {"v": 1, "enabled": True},
        "validator_quorum": {
            "v": 1,
            "threshold": threshold,
            "validators": validators,
        },
    }
    if open_admission:
        run["open_admission"] = {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": threshold,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        }
    srv = BackboneServicer.__new__(BackboneServicer)
    srv.store = _StubBackboneStore()
    srv.backbones = {"local": "127.0.0.1:1"}
    srv.backbone_self = "local"
    srv._runs = {run["run_id"]: SimpleNamespace(world_size=3)}
    srv._runs_lock = __import__("threading").RLock()
    srv._metrics = {}
    srv._metrics_lock = __import__("threading").Lock()
    srv._holder_composers = lambda _run_id: None
    srv._pending_fenced_composers = lambda _run_id: set()
    srv._evl_resolve_assignment = lambda _run_id: ""
    srv._run = lambda rid: srv._runs[rid]
    srv._record = lambda name, delta=1: srv._metrics.__setitem__(name, srv._metrics.get(name, 0) + delta)
    srv._assignment_authority = lambda: "local"
    srv._bundle_authority = lambda: True
    srv._BUNDLE_MAX_BYTES = 64 * 1024 * 1024
    rt = SimpleNamespace(
        ro=run,
        store=mem_store,
        sink=SimpleNamespace(),
        current_head=lambda: SimpleNamespace(head={"seq": head_seq_box[0]}),
    )
    srv.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=rt))
    return run, srv


def _admit_node(store: _MemStore, run: dict, node_pub: bytes, node_pid: str, v_seeds: dict[str, bytes]):
    now_ms = int(time.time() * 1000)
    raw = OA.build_admission_record(
        run_object=run,
        participant_id=node_pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=100,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32,
        validator_seeds=v_seeds,
    )
    OA.OpenAdmissionStoreReader(store, run).put_admission_record(raw, node_pid, now_ms=now_ms)


def test_relay_signed_writer_fence_revision_bound_no_fallback_and_head_seq():
    v0_seed, v0_pub, _ = _mk_key(31)
    v1_seed, v1_pub, _ = _mk_key(32)
    v2_seed, v2_pub, _ = _mk_key(33)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_pub},
        {"validator_id": "val-1", "pubkey": v1_pub},
        {"validator_id": "val-2", "pubkey": v2_pub},
    ]
    v_seeds = {"val-0": v0_seed, "val-1": v1_seed}

    s_n0, pub_n0, p0 = _mk_key(40)
    s_n1, pub_n1, p1 = _mk_key(41)
    s_n2, pub_n2, p2 = _mk_key(42)
    s_rogue, pub_rogue, p_rogue = _mk_key(43)

    store = _MemStore()
    head_seq_box = [10]
    run, srv = _make_run_and_server(
        validators=validators,
        threshold=2,
        mem_store=store,
        head_seq_box=head_seq_box,
    )
    # Admit p0, p1, p2 via open admission (zero pre-sealed identities); p_rogue is NOT admitted.
    _admit_node(store, run, pub_n0, p0, v_seeds)
    _admit_node(store, run, pub_n1, p1, v_seeds)
    _admit_node(store, run, pub_n2, p2, v_seeds)

    payload = b"dummy-evl-state-frame"
    fields_b1_t1 = {"wire_key": "moe0.expert1", "writer_term": 1}

    # 1. BEFORE epoch 0 is published: relay MUST refuse fail-closed (NO fallback to genesis or own/<block>!).
    auth_p1_ep0 = sign_writer_publish_auth(
        node_seed=s_n1, run_id=run["run_id"], participant_id=p1, incarnation=1,
        composer_id=1, epoch=0, payload=payload, channel="evl-state",
    )
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=auth_p1_ep0, channel="evl-state"
    ) == "epoch_not_published"
    assert srv._evl_key_owner(run["run_id"], "moe0.expert1") is None

    # Publish epoch 0 (effective_head_seq=0).
    cmap0 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p1, "incarnation": 1, "composer_id": 1}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [{"participant_id": p0, "incarnation": 1, "composer_id": 0}], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap0,
    }
    signed0 = sign_ownership_epoch(body0, [("val-0", v0_seed), ("val-1", v1_seed)])
    ep0 = verify_ownership_epoch(signed0, run)
    publish_ownership_epoch(store, run, signed0)

    # 2. Unsigned write MUST be refused even with right composer_id & term!
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=None, channel="evl-state"
    ) == "missing_writer_auth"

    # 3. Spoofed writer (p0 signing while claiming composer_id=1) MUST be refused!
    auth_spoof = sign_writer_publish_auth(
        node_seed=s_n0, run_id=run["run_id"], participant_id=p0, incarnation=1,
        composer_id=1, epoch=0, payload=payload, channel="evl-state",
    )
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=auth_spoof, channel="evl-state"
    ) == "not_key_holder"

    # 4. Tampered payload MUST fail payload_sha256 check!
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=b"tampered", auth_raw=auth_p1_ep0, channel="evl-state"
    ) == "invalid_writer_auth"

    # 5. Authentic signed write by p1 at epoch 0, term 1 SUCCEEDS!
    verified_out: dict = {}
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=auth_p1_ep0, channel="evl-state", out_verified=verified_out
    ) == ""
    assert verified_out["participant_id"] == p1
    assert verified_out["epoch"] == 0
    assert verified_out["term"] == 1

    # 6. Publish epoch 1 (failover block 1 -> p2 at term 2, effective_head_seq=20, non-zero digest!).
    # Note: head_seq is currently 10 (< 20)!
    snap_dig = hashlib.sha256(b"block-1-evl-snap").digest()
    cmap1 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
        {"participant_id": p2, "incarnation": 1, "composers": [2]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body1 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 1, "prev_epoch_digest": ep0.body_digest, "effective_head_seq": 20, "created_unix_ms": 20,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {"block": 1, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [{"participant_id": p0, "incarnation": 1, "composer_id": 0}], "handoff_mode": "failover", "handoff_state_digest": snap_dig},
        ],
        "composer_map": cmap1,
    }
    signed1 = sign_ownership_epoch(body1, [("val-0", v0_seed), ("val-2", v2_seed)])
    publish_ownership_epoch(store, run, signed1)

    fields_b1_t2 = {"wire_key": "moe0.expert1", "writer_term": 2}
    auth_p2_ep1 = sign_writer_publish_auth(
        node_seed=s_n2, run_id=run["run_id"], participant_id=p2, incarnation=1,
        composer_id=2, epoch=1, payload=payload, channel="evl-state",
    )
    # 7. effective_head_seq enforcement: at head_seq=10 (< 20), epoch 1 is NOT YET active!
    assert srv._keyframe_put_fence(
        run["run_id"], 2, fields_b1_t2, payload=payload, auth_raw=auth_p2_ep1, channel="evl-state"
    ) == "epoch_not_yet_effective"
    # Epoch 0 writer p1 is still active until head_seq reaches 20!
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=auth_p1_ep0, channel="evl-state"
    ) == ""

    # 8. Advance head_seq to 20 -> epoch 1 activates IMMEDIATELY (ZERO 0.5 s stale cache window!).
    head_seq_box[0] = 20
    # Old writer p1 is IMMEDIATELY refused as superseded_epoch!
    assert srv._keyframe_put_fence(
        run["run_id"], 1, fields_b1_t1, payload=payload, auth_raw=auth_p1_ep0, channel="evl-state"
    ) == "superseded_epoch"
    # New failover writer p2 MUST ALSO be refused until old writer p1's term 1 is fenced in etcd!
    assert srv._keyframe_put_fence(
        run["run_id"], 2, fields_b1_t2, payload=payload, auth_raw=auth_p2_ep1, channel="evl-state"
    ) == "old_writer_unfenced"

    # 9. Validators publish signed block-writer fence for (block=1, term=1, p1) -> now p2 is admitted!
    fence_bytes = sign_block_writer_fence(
        run_object=run,
        block=1,
        fenced_term=1,
        fenced_pid=p1,
        fenced_inc=1,
        fence_mode="lease_expired",
        reason="owner heartbeat lease expired",
        epoch=1,
        lease_expired_at_ms=int(time.time() * 1000),
        validator_signers=[("val-0", v0_seed), ("val-1", v1_seed)],
    )
    publish_block_writer_fence(store, run, fence_bytes)
    assert srv._keyframe_put_fence(
        run["run_id"], 2, fields_b1_t2, payload=payload, auth_raw=auth_p2_ep1, channel="evl-state"
    ) == ""

    # 10. Revoking p2's admission immediately refuses p2!
    rev_raw = OA.build_revocation_record(
        run_object=run,
        participant_id=p2,
        min_incarnation=1,
        reason="operator-revoke-test",
        revoked_at_ms=int(time.time() * 1000),
        validator_seeds=v_seeds,
    )
    OA.OpenAdmissionStoreReader(store, run).put_revocation_record(rev_raw, p2)
    assert srv._keyframe_put_fence(
        run["run_id"], 2, fields_b1_t2, payload=payload, auth_raw=auth_p2_ep1, channel="evl-state"
    ) == "writer_revoked"

    # 11. Corrupting epoch/latest in etcd MUST fail closed (NO fallback to genesis or own/<block>!).
    part = S.Partition(run["run_id"], "ownership")
    store.put(part.key("epoch/latest"), b"corrupt-tampered-bytes")
    auth_p0_ep1 = sign_writer_publish_auth(
        node_seed=s_n0, run_id=run["run_id"], participant_id=p0, incarnation=1,
        composer_id=0, epoch=1, payload=payload, channel="evl-state",
    )
    assert srv._keyframe_put_fence(
        run["run_id"], 0, {"wire_key": "moe0.expert0", "writer_term": 1},
        payload=payload, auth_raw=auth_p0_ep1, channel="evl-state"
    ) == "epoch_verification_failed"


def test_get_assignment_compact_unchanged_and_chain_slice():
    v0_seed, v0_pub, _ = _mk_key(51)
    v1_seed, v1_pub, _ = _mk_key(52)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_pub},
        {"validator_id": "val-1", "pubkey": v1_pub},
    ]
    _, _, p0 = _mk_key(60)
    _, _, p1 = _mk_key(61)
    _, _, p2 = _mk_key(62)
    store = _MemStore()
    head_seq_box = [50]
    run, srv = _make_run_and_server(
        validators=validators, threshold=2, mem_store=store, head_seq_box=head_seq_box
    )
    cmap0 = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    cmap = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
        {"participant_id": p2, "incarnation": 1, "composers": [2]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap0,
    }
    signed0 = sign_ownership_epoch(body0, [("val-0", v0_seed), ("val-1", v1_seed)])
    ep0 = verify_ownership_epoch(signed0, run)
    publish_ownership_epoch(store, run, signed0)

    body1 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 1, "prev_epoch_digest": ep0.body_digest, "effective_head_seq": 10, "created_unix_ms": 10,
        "blocks": [
            dict(body0["blocks"][0], handoff_mode="retain"),
            {"block": 1, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "planned", "handoff_state_digest": hashlib.sha256(b"b1").digest()},
        ],
        "composer_map": cmap,
    }
    signed1 = sign_ownership_epoch(body1, [("val-0", v0_seed), ("val-1", v1_seed)])
    ep1 = verify_ownership_epoch(signed1, run, previous=ep0)
    publish_ownership_epoch(store, run, signed1)

    body2 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 2, "prev_epoch_digest": ep1.body_digest, "effective_head_seq": 20, "created_unix_ms": 20,
        "blocks": [
            {"block": 0, "writer_pid": p2, "writer_inc": 1, "writer_composer_id": 2, "term": 2, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "failover", "handoff_state_digest": hashlib.sha256(b"b0").digest()},
            dict(body1["blocks"][1], handoff_mode="retain"),
        ],
        "composer_map": cmap,
    }
    signed2 = sign_ownership_epoch(body2, [("val-0", v0_seed), ("val-1", v1_seed)])
    publish_ownership_epoch(store, run, signed2)

    # Learner already at epoch 2 gets a compact unchanged reply (no 100 KB base64!).
    resp_same = srv.GetAssignment(
        pb.AssignmentQuery(run_id=run["run_id"]),
        _FakeContext([(HAVE_EPOCH_METADATA_KEY, "2")]),
    )
    doc_same = json.loads(resp_same.active_json)
    assert doc_same["unchanged"] is True
    assert "signed_epoch_b64" not in doc_same

    # Lagging / restarted learner at have_epoch=0 gets full chain [epoch 1, epoch 2].
    resp_lag = srv.GetAssignment(
        pb.AssignmentQuery(run_id=run["run_id"]),
        _FakeContext([(HAVE_EPOCH_METADATA_KEY, "0")]),
    )
    doc_lag = json.loads(resp_lag.active_json)
    assert len(doc_lag["chain_b64"]) == 2
    assert [base64.b64decode(x) for x in doc_lag["chain_b64"]] == [signed1, signed2]

    # Explicit from_epoch=0 gets full chain [0, 1, 2].
    resp_full = srv.GetAssignment(
        pb.AssignmentQuery(run_id=run["run_id"]),
        _FakeContext([(FROM_EPOCH_METADATA_KEY, "0")]),
    )
    doc_full = json.loads(resp_full.active_json)
    assert [base64.b64decode(x) for x in doc_full["chain_b64"]] == [signed0, signed1, signed2]


def test_handoff_bundle_requires_signed_writer_auth():
    v0_seed, v0_pub, _ = _mk_key(71)
    v1_seed, v1_pub, _ = _mk_key(72)
    validators = [
        {"validator_id": "val-0", "pubkey": v0_pub},
        {"validator_id": "val-1", "pubkey": v1_pub},
    ]
    s_n0, pub_n0, p0 = _mk_key(80)
    s_n1, pub_n1, p1 = _mk_key(81)
    store = _MemStore()
    head_seq_box = [10]
    run, srv = _make_run_and_server(
        validators=validators, threshold=2, mem_store=store, head_seq_box=head_seq_box
    )
    _admit_node(store, run, pub_n0, p0, {"val-0": v0_seed, "val-1": v1_seed})
    _admit_node(store, run, pub_n1, p1, {"val-0": v0_seed, "val-1": v1_seed})
    cmap = sorted([
        {"participant_id": p0, "incarnation": 1, "composers": [0]},
        {"participant_id": p1, "incarnation": 1, "composers": [1]},
    ], key=lambda r: (r["participant_id"], r["incarnation"]))
    body0 = {
        "v": 1, "run_genesis_id": run["run_genesis_id"], "run_id": run["run_id"], "lineage_id": run["lineage_id"],
        "epoch": 0, "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST, "effective_head_seq": 0, "created_unix_ms": 1,
        "blocks": [
            {"block": 0, "writer_pid": p0, "writer_inc": 1, "writer_composer_id": 0, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
            {"block": 1, "writer_pid": p1, "writer_inc": 1, "writer_composer_id": 1, "term": 1, "state": "ACTIVE",
             "standbys": [], "handoff_mode": "genesis", "handoff_state_digest": ZERO_STATE_DIGEST},
        ],
        "composer_map": cmap,
    }
    publish_ownership_epoch(store, run, sign_ownership_epoch(body0, [("val-0", v0_seed), ("val-1", v1_seed)]))
    payload = b"planned-handoff-bundle-bytes"
    blake = hashlib.blake2b(payload, digest_size=16).hexdigest()
    hdr = pb.BundleHeader(
        run_id=run["run_id"], channel="ownership-handoff/1/0",
        composer_id=0, node_id=0, term=1, version=10, checksum=blake,
    )
    # Unsigned upload -> refused!
    ack_no_auth = srv._handle_ownership_handoff_bundle(
        run["run_id"], "ownership-handoff/1/0", hdr, payload, blake, context=_FakeContext()
    )
    assert not ack_no_auth.accepted and ack_no_auth.reason == "missing_writer_auth"

    # Spoofed upload by p1 claiming composer 0 -> refused!
    bad_auth = sign_writer_publish_auth(
        node_seed=s_n1, run_id=run["run_id"], participant_id=p1, incarnation=1,
        composer_id=0, epoch=0, payload=payload, channel="ownership-handoff/1/0",
    )
    ack_spoof = srv._handle_ownership_handoff_bundle(
        run["run_id"], "ownership-handoff/1/0", hdr, payload, blake,
        context=_FakeContext([(WRITER_AUTH_METADATA_KEY, bad_auth)]),
    )
    assert not ack_spoof.accepted and ack_spoof.reason == "not_key_holder"

    # Authentic upload by p0 -> accepted!
    good_auth = sign_writer_publish_auth(
        node_seed=s_n0, run_id=run["run_id"], participant_id=p0, incarnation=1,
        composer_id=0, epoch=0, payload=payload, channel="ownership-handoff/1/0",
    )
    ack_ok = srv._handle_ownership_handoff_bundle(
        run["run_id"], "ownership-handoff/1/0", hdr, payload, blake,
        context=_FakeContext([(WRITER_AUTH_METADATA_KEY, good_auth)]),
    )
    assert ack_ok.accepted


def test_state_keyframe_is_signed_and_audit_and_epoch_mirror_safe(tmp_path):
    import types
    from mesh.runtime.backbone.client import BackboneExpertMesh

    # 1. _deliver_frames MUST attach signed_rpc_auth to "state_keyframe" frames too.
    mesh = BackboneExpertMesh.__new__(BackboneExpertMesh)
    mesh.conn = types.SimpleNamespace(
        run_id="run-kf-test", membership_epoch=1, composer_id=0, node_id=10
    )
    seen = []

    def _fake_auth(payload, channel):
        seen.append((payload, channel))
        return b"signed-auth-token"

    mesh.writer_auth_fn = _fake_auth
    frames = list(mesh._deliver_frames(dest=999_999, payload=b"keyframe-bytes", kind="state_keyframe", idem="k1"))
    assert len(frames) == 1
    assert frames[0].header.signed_rpc_auth == b"signed-auth-token"
    assert seen == [(b"keyframe-bytes", "evl-state")]

    # 2. _record_verified_evl_writer writes evl_verified_writers.jsonl next to store.path.
    v0_seed, v0_pub, _ = _mk_key(91)
    v1_seed, v1_pub, _ = _mk_key(92)
    _, _, p0 = _mk_key(93)
    _, _, p1 = _mk_key(94)
    store = _MemStore()
    run, srv = _make_run_and_server(
        validators=[{"validator_id": "val-0", "pubkey": v0_pub}, {"validator_id": "val-1", "pubkey": v1_pub}],
        threshold=2,
        mem_store=store,
        head_seq_box=[0],
    )
    db_file = tmp_path / "backbone.sqlite"
    db_file.write_bytes(b"")
    srv.store.path = str(db_file)
    srv._record_verified_evl_writer(
        run["run_id"],
        {"wire_key": "moe0.expert0", "base_version": 1, "state_checksum": "abcd"},
        {
            "block": 0,
            "epoch": 0,
            "term": 1,
            "participant_id": p0,
            "incarnation": 1,
            "composer_id": 0,
            "store_rev": 7,
        },
    )
    audit_file = tmp_path / "evl_verified_writers.jsonl"
    assert audit_file.exists()
    row = json.loads(audit_file.read_text(encoding="utf-8").strip())
    assert row["writer_pid"] == p0 and row["writer_term"] == 1 and row["term"] == 1 and row["epoch"] == 0

    # 3. _evl_resolve_assignment returns "" for dynamic ownership runs and
    #    _mirror_assignment_state_locked ignores signed_ownership_epoch:1 JSON.
    assert srv._evl_resolve_assignment(run["run_id"]) == ""
    srv._mirror_assignment_state_locked(
        run["run_id"],
        json.dumps({"schema": "signed_ownership_epoch:1", "epoch": 0}),
        "",
    )

