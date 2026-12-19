"""Failing-first tests for Syncer Fix #7:
1. NativeGrantExecution._resolve_open_admission releases runtime._head_lock
   (cut._lock) before etcd read_rows / Ed25519 verification, caches verified
   admission records by (mod_revision, sha256) with single-RPC revocation read
   (kill switch MESH_SCALE_CACHE_ADMIT_VERIFY), and exports pinned
   tx._open_admission_admitted_ms so DataAuthority.issue does not require
   projected age-copy rows under light_heads.
2. LivenessAggregator.forget_expired_registration avoids acquiring _tick_lock
   and issuing an etcd get on every heartbeat when the relay lease was recently
   confirmed live (kill switch MESH_SCALE_CACHE_RELAY_REG).
"""
from __future__ import annotations

import threading
import time
import types

import pytest
from nacl.signing import SigningKey

from mesh.control import members as M, open_admission as OA, schema as S, txn as T
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.control.liveness import LivenessAggregator
from mesh.control.services.native_execution import NativeGrantExecution
from mesh.control.client import Row
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class _FakeStore:
    def __init__(self, cluster_id: bytes, rows: dict[bytes, Row], head_lock: threading.Lock):
        self.cluster_id = cluster_id
        self._rows = dict(rows)
        self._head_lock = head_lock
        self.get_many_calls: list[list[bytes]] = []
        self.lock_held_during_read: list[bool] = []
        self.get_calls: int = 0

    def get(self, key: bytes, revision: int = 0):
        self.get_calls += 1
        return self._rows.get(key), 10

    def request_deadline(self, deadline):
        from contextlib import nullcontext
        return nullcontext()

    def get_many(self, keys, revision: int = 0):
        acquired = self._head_lock.acquire(blocking=False)
        if acquired:
            self._head_lock.release()
        self.lock_held_during_read.append(not acquired)
        self.get_many_calls.append(list(keys))
        return {k: self._rows.get(k) for k in keys}, 10


def _make_open_admission_fixture():
    v_seed = b"\x11" * 32
    v_pub = bytes(SigningKey(v_seed).verify_key)
    p_seed = b"\x22" * 32
    p_pub = bytes(SigningKey(p_seed).verify_key)
    pid = ids.participant_id(p_pub)
    inc = 1
    run_id = "1" * 32
    cluster_id = b"\x33" * 16
    now_ms = int(time.time() * 1000)

    cap_class = sorted(S.PRODUCTION_CLASSES)[0]
    cap_limits = {
        "v": 1,
        "classes": {
            cap_class: {
                "measured_tokens_per_s": 1000,
                "grant_token_cap": 10000,
            }
        },
    }
    cap_bytes = cbor.encode(cap_limits)
    cap_cid = ids.cid(cap_bytes)

    cmap_bytes = cbor.encode({"v": 1, "routes": [{"cluster_id": cluster_id}]})
    cmap_cid = ids.cid(cmap_bytes)

    ro = {
        "v": 2,
        "run_id": run_id,
        "run_genesis_id": "4" * 32,
        "lineage_id": "5" * 32,
        "allowed_capacity_classes": sorted(S.PRODUCTION_CLASSES),
        "cluster_map_cid": cmap_cid,
        "capability_limits": cap_cid,
        "validator_quorum": {
            "v": 1,
            "threshold": 1,
            "validators": [{"validator_id": "v0", "pubkey": v_pub}],
        },
        "open_admission": {
            "v": 1,
            "enabled": True,
            "default_record_ttl_ms": 3_600_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
            "max_nodes": 1024,
            "class_limits": {cap_class: 1024},
            "allow_zero_learners": True,
        },
        "limits": {
            "rpc_query_deadline_ms": 5000,
            "grant_target_s": 30,
        },
    }
    raw_ro = cbor.encode(ro)

    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=p_pub,
        capacity_class=cap_class,
        incarnation_min=1,
        incarnation_max=100,
        admitted_at_ms=now_ms - 10_000,
        expires_at_ms=now_ms - 10_000 + 3_600_000,
        validator_seeds={"v0": v_seed},
    )
    admit_body = cbor.decode(admit_raw)["payload"]
    admitted_ms = now_ms - 5_000
    part_val = M.PARTICIPANT_RECORD.encode({
        "v": 1,
        "participant_id": pid,
        "node_pubkey": p_pub,
        "incarnation": inc,
        "term": 1,
        "status": "live",
        "launch_generation": 1,
        "launch_nonce_digest": b"\x01" * 32,
        "token_id": "tok-1",
        "capacity_class": cap_class,
        "package_digest": b"\x02" * 32,
        "composer_base": 1,
        "composer_count": 1,
        "owner_eligibility": True,
        "admitted_unix_ms": admitted_ms,
    })
    sess_val = M.SESSION_RECORD.encode({
        "v": 1,
        "participant_id": pid,
        "incarnation": inc,
        "lease_id": "777",
        "heartbeat_seq": 2,
        "rank_progress": [1],
        "rank_baseline": [0],
        "rank_progress_at": [now_ms - 1000],
        "training_entitled": True,
        "progress_vector_digest": ids.sha256(cbor.encode([1])),
        "progress_observed_at": now_ms - 1000,
        "fresh_until": now_ms + 60_000,
        "liveness_owner": b"\x66" * 32,
        "liveness_owner_term": 1,
    })

    mp = S.Partition(run_id, "members")
    rows = {
        mp.key(OA.admit_key(pid)): Row(mp.key(OA.admit_key(pid)), admit_raw, 1, 5, 1, 0),
        mp.key(S.rest("part", pid)): Row(mp.key(S.rest("part", pid)), part_val, 1, 5, 1, 0),
        mp.key(S.rest("sess", pid)): Row(mp.key(S.rest("sess", pid)), sess_val, 1, 6, 1, 777),
    }
    blobs = {cap_cid: cap_bytes, cmap_cid: cmap_bytes}
    return ro, raw_ro, pid, inc, admitted_ms, now_ms, cluster_id, rows, blobs, admit_body


def test_resolve_open_admission_releases_head_lock_and_caches_verify(monkeypatch):
    ro, raw_ro, pid, inc, admitted_ms, now_ms, cluster_id, rows, blobs, _admit_body = (
        _make_open_admission_fixture()
    )
    head_lock = threading.Lock()
    store = _FakeStore(cluster_id, rows, head_lock)

    policy_bytes = b"policy-bytes"
    policy_row = Row(b"policy", policy_bytes, 1, 1, 1, 0)

    def _make_cut():
        cut = object.__new__(CommittedReadCut)
        cut._run = ro
        cut._lock = head_lock
        # The resolver also checks the cut for a fence of this participant and reads the open-admission log
        # head from the cut's rows: this cut names the participant, has no source partitions and no rows
        # (nobody is fenced; no log head in the signed head).
        cut.participant_id, cut.incarnation = pid, inc
        cut._sources, cut._rows = (), {}
        cut.budget = types.SimpleNamespace(
            locked=lambda lk: lk,
            check=lambda: None,
            remaining=lambda: 5.0,
        )
        cut.blob = lambda cid: blobs[cid]
        cut.policy = lambda: types.SimpleNamespace(raw=policy_bytes)
        return cut

    class _FakeReads:
        def _cut(self, **kwargs):
            return _make_cut()

    class _FakeOwnerPolicy:
        def check(self, run_object, row, fetch):
            return {"run_status": "TRAINING"}

    # Patch S.validate_capability_limits & RUN_OBJECTS.encode for our minimal fixture
    monkeypatch.setattr(S, "validate_capability_limits", lambda raw, r: cbor.decode(raw))
    monkeypatch.setattr(S.RUN_OBJECTS, "encode", lambda obj: raw_ro)

    exe = object.__new__(NativeGrantExecution)
    exe.raw = raw_ro
    exe.owner_policy = _FakeOwnerPolicy()
    exe.store = store
    exe.reads = _FakeReads()
    exe.selection_secret = None
    exe.corpus_source = None
    exe.replay_blob = None
    monkeypatch.setattr(exe, "_head", lambda tx, cut, rev, prefetched_rows=None: None)

    verify_calls = {"n": 0}
    orig_verify = OA.verify_admission_record

    def _counting_verify(*args, **kwargs):
        verify_calls["n"] += 1
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(OA, "verify_admission_record", _counting_verify)
    monkeypatch.setenv("MESH_SCALE_CACHE_ADMIT_VERIFY", "1")

    class _FakeTxReads:
        revision = 10

        def get(self, key):
            if key == "policy":
                return policy_row
            return None

        def decoded(self, key, schema):
            return None

    # 1st call: cold cache -> must NOT hold head_lock during store.get_many, must set admitted_ms
    tx1 = T.Txn(S.Partition(ro["run_id"], "grants"))
    rate1, cap1, _res1 = exe._resolve_open_admission(
        tx1, _FakeTxReads(), ro, pid, inc, now_ms=now_ms, issuing=True
    )
    assert rate1 == 1000 and cap1 == 10000
    assert getattr(tx1, "_open_admission_admitted_ms", None) == admitted_ms
    assert store.lock_held_during_read, "expected store reads"
    assert not any(store.lock_held_during_read), "head_lock must NOT be held during etcd read_rows!"
    assert verify_calls["n"] == 1

    # 2nd call: warm cache -> single get_many RPC (not 2) and zero extra Ed25519 verifications!
    calls_before = len(store.get_many_calls)
    tx2 = T.Txn(S.Partition(ro["run_id"], "grants"))
    exe._resolve_open_admission(
        tx2, _FakeTxReads(), ro, pid, inc, now_ms=now_ms, issuing=True
    )
    assert len(store.get_many_calls) - calls_before == 1, "warm cache should batch all 6 keys into 1 read_rows RPC"
    assert verify_calls["n"] == 1, "warm cache should skip redundant Ed25519 verification"
    assert getattr(tx2, "_open_admission_admitted_ms", None) == admitted_ms

    # Kill switch OFF -> must verify live again
    monkeypatch.setenv("MESH_SCALE_CACHE_ADMIT_VERIFY", "0")
    tx3 = T.Txn(S.Partition(ro["run_id"], "grants"))
    exe._resolve_open_admission(
        tx3, _FakeTxReads(), ro, pid, inc, now_ms=now_ms, issuing=True
    )
    assert verify_calls["n"] == 2


def test_forget_expired_registration_cache_and_kill_switch(monkeypatch):
    ro = {
        "v": 2,
        "run_id": "2" * 32,
        "open_admission": {"v": 1, "validator_pubkeys": [b"\x01" * 32], "quorum": 1},
    }
    store = _FakeStore(b"\x00" * 16, {}, threading.Lock())
    members = types.SimpleNamespace(
        ro=ro,
        store=store,
        p=S.Partition("2" * 32, "members"),
        clock=lambda: int(time.time() * 1000),
    )

    agg = object.__new__(LivenessAggregator)
    agg.members = members
    agg.ro = ro
    agg.peer = b"\xaa" * 32
    agg.lease_id = 12345
    agg.ttl = 20
    agg._stopped = False
    agg._tick_lock = threading.RLock()
    agg._reg_confirmed_until = time.monotonic() + 5.0

    from mesh.control.liveness import relay_reg_cache_enabled
    monkeypatch.setenv("MESH_SCALE_CACHE_RELAY_REG", "1")
    assert relay_reg_cache_enabled(ro) is True

    # Hold _tick_lock in another thread to prove forget_expired_registration does NOT block on it!
    holder_entered = threading.Event()
    release_holder = threading.Event()

    def _hold():
        with agg._tick_lock:
            holder_entered.set()
            release_holder.wait(5.0)

    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    holder_entered.wait(2.0)
    try:
        res = agg.forget_expired_registration(deadline=time.monotonic() + 2.0)
        assert res is False
        assert store.get_calls == 0
    finally:
        release_holder.set()
        t.join(2.0)

    # Kill switch OFF -> must query store
    monkeypatch.setenv("MESH_SCALE_CACHE_RELAY_REG", "0")
    assert relay_reg_cache_enabled(ro) is False
    store._rows[members.p.key(S.rest("liveness-relay", agg.peer))] = Row(b"k", b"v", 1, 1, 1, 12345)
    res2 = agg.forget_expired_registration(deadline=time.monotonic() + 2.0)
    assert res2 is False
    assert store.get_calls == 1
