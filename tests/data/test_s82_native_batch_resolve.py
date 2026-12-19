"""Failing-first tests for S82 Commit 1: hoist NativeGrantExecution learner-tier cut/head/read_rows
per batch and release cut._lock (_head_lock) before synchronous etcd RPCs.
"""
from __future__ import annotations

import hashlib
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT, open_admission as OA, schema as S, txn as T
from mesh.control.services.native_execution import NativeGrantExecution
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class _TrackingRLock:
    def __init__(self):
        self._lock = threading.RLock()
        self.depth = 0

    def acquire(self, blocking=True, timeout=-1):
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            self.depth += 1
        return ok

    def release(self):
        self.depth -= 1
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class _FakeRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 10, lease: int = 0):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = lease


class _FakeStore:
    def __init__(self, rows: dict[str, _FakeRow], head_lock: _TrackingRLock):
        self.cluster_id = 0x1234
        self._rows = dict(rows)
        self._head_lock = head_lock
        self.get_many_calls: list[list[str]] = []
        self.lock_held_during_get_many: list[bool] = []

    def get_many(self, keys, *, revision=None):
        self.get_many_calls.append(list(keys))
        self.lock_held_during_get_many.append(self._head_lock.depth > 0)
        return ({k: self._rows.get(k) for k in keys}, revision or 10)


class _FakeReadsSnap:
    def __init__(self, partition, revision, rows: dict[str, _FakeRow]):
        self.partition = partition
        self.revision = revision
        self._rows = rows

    def get(self, suffix: str):
        return self._rows.get(suffix)

    def decoded(self, suffix: str, schema):
        r = self._rows.get(suffix)
        return None if r is None else schema.decode(r.value)


def _make_native_exec_fixture():
    run_id = "11" * 16
    lineage_id = "22" * 16
    genesis_id = "33" * 16
    cmap_cid = ids.cid(b"cmap")
    cap_cid = ids.cid(b"cap")
    ro = {
        "v": 2,
        "run_genesis_id": genesis_id,
        "run_id": run_id,
        "lineage_id": lineage_id,
        "execution_profile": "production",
        "rank_count": 1,
        "model": {"shape_id": "fine3_f7168_k10"},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": [{"validator_id": "v1", "pubkey": b"\x07" * 32}],
            "quorum_threshold": 1,
            "allow_zero_learners": True,
        },
        "learner_tier": LT.default_policy(enabled=True),
        "cluster_map_cid": cmap_cid,
        "capability_limits": cap_cid,
        "limits": {"rpc_query_deadline_ms": 5000, "grant_target_s": 60, "max_txn_ops": 100},
    }
    raw_ro = cbor.encode(ro)
    head_doc = {
        "v": 1,
        "run_genesis_id": genesis_id,
        "run_id": run_id,
        "lineage_id": lineage_id,
        "seq": 7,
    }
    head_bytes = cbor.encode(head_doc)
    heads_cur = {
        "v": 1,
        "term": 1,
        "lineage_id": lineage_id,
        "seq": 7,
        "body_cid": ids.cid(head_bytes),
        "body_digest": ids.sha256(head_bytes),
    }
    heads_cur_bytes = cbor.encode(heads_cur)
    policy_bytes = cbor.encode({"run_status": "TRAINING"})

    sp = S.Partition(run_id, "services")
    mp = S.Partition(run_id, "members")
    gp = S.Partition(run_id, "grants")

    pids = [hashlib.sha256(f"p-{i}".encode()).hexdigest() for i in range(3)]
    relay_peer = b"\x09" * 32
    rows: dict[str, _FakeRow] = {
        sp.key("heads/7"): _FakeRow(sp.key("heads/7"), head_bytes, mod_revision=7),
        sp.key("heads/current"): _FakeRow(sp.key("heads/current"), heads_cur_bytes, mod_revision=7),
    }
    verified_list = []
    for idx, pid in enumerate(pids):
        tok = hashlib.sha256(f"tok-{idx}".encode()).digest()
        nonce = hashlib.sha256(f"nonce-{idx}".encode()).digest()
        ptr = {
            "v": 1,
            "run_genesis_id": genesis_id,
            "run_id": run_id,
            "lineage_id": lineage_id,
            "participant_id": pid,
            "incarnation": 1,
            "relay_peer_id": relay_peer,
            "session_epoch": 1,
            "session_nonce": nonce,
            "session_token": tok,
            "updated_unix_ms": 1_000_000,
        }
        lsk = mp.key(S.rest(LT.PREFIX_LEARNER_SESSION, pid))
        rows[lsk] = _FakeRow(lsk, cbor.encode(ptr), mod_revision=9)
        verified_list.append(
            LT.VerifiedLearnerSession(
                participant_id=pid,
                incarnation=1,
                node_pubkey=b"\x02" * 32,
                relay_peer_id=relay_peer,
                vouch_seq=1,
                session_expires_ms=2_000_000,
                capacity_class="spark-gb10-128",
                admitted_at_ms=900_000,
                session_epoch=1,
                session_token=tok,
            )
        )

    head_lock = _TrackingRLock()
    store = _FakeStore(rows, head_lock)

    cut = object.__new__(CommittedReadCut)
    cut._run = ro
    cut._head = head_doc
    cut._lock = head_lock
    cut.binding = S.binding_of(ro)
    cut.budget = ReadBudget(time.monotonic() + 5.0)
    cut.policy = lambda: SimpleNamespace(raw=policy_bytes)
    cmap_raw = cbor.encode({"routes": [{"cluster_id": store.cluster_id}]})
    cap_table = {
        "classes": {
            "spark-gb10-128": {"measured_tokens_per_s": 8192, "grant_token_cap": 262144},
        }
    }
    cut.blob = lambda cid: cmap_raw if cid == cmap_cid else b"cap-raw"

    cut_calls = [0]

    def _fake_cut(*, binding, participant_id, incarnation, deadline):
        cut_calls[0] += 1
        return cut

    ex = object.__new__(NativeGrantExecution)
    ex.raw = raw_ro
    ex.store = store
    ex.reads = SimpleNamespace(_cut=_fake_cut)
    ex.owner_policy = SimpleNamespace(check=lambda run_obj, row, blob_fn: {"run_status": "TRAINING"})
    ex._cache_lock = threading.Lock()
    ex._admit_verify_cache = {}
    ex._pid_record_id = {}
    ex._cid_decode_cache = {("cmap", cmap_cid): {"routes": [{"cluster_id": store.cluster_id}]}, ("cap", cap_cid): cap_table}

    reads_snap = _FakeReadsSnap(gp, 10, {"policy": _FakeRow(gp.key("policy"), policy_bytes, mod_revision=7)})
    return ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls


def test_prepare_learner_tier_batch_hoists_cut_head_read_rows_and_releases_head_lock(monkeypatch):
    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _make_native_exec_fixture()
    monkeypatch.setattr(S, "RUN_OBJECTS", SimpleNamespace(encode=lambda obj: cbor.encode(obj)))
    monkeypatch.setattr(S, "CONTROL_HEAD", SimpleNamespace(encode=lambda obj: cbor.encode(obj)))
    monkeypatch.setattr(S, "HEADS_CURRENT", SimpleNamespace(decode=lambda raw: cbor.decode(raw)))
    monkeypatch.setattr(
        LT.LearnerAdmissionStore,
        "_decode_session_pointer",
        lambda self, raw, participant_id=None: cbor.decode(raw),
    )
    monkeypatch.setattr(OA, "check_revocation_row", lambda *a, **k: None)

    assert hasattr(ex, "prepare_learner_tier_batch"), "prepare_learner_tier_batch must exist on NativeGrantExecution"

    # Make learner 1 superseded so we verify per-learner isolation leaves tx untouched for bad learners.
    lsk1 = mp.key(S.rest(LT.PREFIX_LEARNER_SESSION, pids[1]))
    bad_ptr = cbor.decode(store._rows[lsk1].value)
    bad_ptr["session_epoch"] = 99
    store._rows[lsk1] = _FakeRow(lsk1, cbor.encode(bad_ptr), mod_revision=11)

    tx = T.Txn(gp)
    ctx = ex.prepare_learner_tier_batch(
        tx,
        reads_snap,
        ro,
        [(pids[0], 1), (pids[1], 1), (pids[2], 1)],
        now_ms=1_000_000,
        issuing=True,
    )

    # _cut() called ONCE for all 3 learners!
    assert cut_calls[0] == 1
    # store.get_many called ONCE total: combined 3 service keys (head, current, policy) + 3*4=12 member keys = 15 keys!
    assert len(store.get_many_calls) == 1
    assert len(store.get_many_calls[0]) == 15
    # head_lock was NEVER held during any etcd store.get_many RPC!
    assert store.lock_held_during_get_many == [False]

    # Bind learner 0 (valid)
    ops_before_0 = tx.op_count
    rate0, cap0, res0 = ctx.bind_learner(tx, reads_snap, pids[0], 1, verified_learner=verified_list[0], issuing=True)
    assert rate0 == 8192 and cap0 == 262144 and res0.cap == 262144
    # 5 member pins (rk, lfk, pk, lsk) + 1 absent budget pin = 6 ops (0 duplicate _head ops!)
    assert tx.op_count - ops_before_0 == 6

    # Bind learner 1 (superseded) -> must raise REFUSED_TERM with ZERO tx mutations!
    ops_before_1 = tx.op_count
    with pytest.raises(DynError) as exc_info:
        ctx.bind_learner(tx, reads_snap, pids[1], 1, verified_learner=verified_list[1], issuing=True)
    assert exc_info.value.status == D.REFUSED_TERM
    assert tx.op_count == ops_before_1

    # Bind learner 2 (valid)
    ops_before_2 = tx.op_count
    rate2, cap2, _ = ctx.bind_learner(tx, reads_snap, pids[2], 1, verified_learner=verified_list[2], issuing=True)
    assert rate2 == 8192 and cap2 == 262144
    assert tx.op_count - ops_before_2 == 6

    # heads/current was pinned ONCE for the entire batch, not 3 times!
    head_cur_compares = [c for c in tx.compares if c.key == sp.key("heads/current")]
    assert len(head_cur_compares) == 2  # 1 mod_revision + 1 value compare from ONE tx.row()


def test_single_resolve_learner_tier_releases_head_lock_before_etcd_rpc(monkeypatch):
    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _make_native_exec_fixture()
    monkeypatch.setattr(S, "RUN_OBJECTS", SimpleNamespace(encode=lambda obj: cbor.encode(obj)))
    monkeypatch.setattr(S, "CONTROL_HEAD", SimpleNamespace(encode=lambda obj: cbor.encode(obj)))
    monkeypatch.setattr(S, "HEADS_CURRENT", SimpleNamespace(decode=lambda raw: cbor.decode(raw)))
    monkeypatch.setattr(
        LT.LearnerAdmissionStore,
        "_decode_session_pointer",
        lambda self, raw, participant_id=None: cbor.decode(raw),
    )
    monkeypatch.setattr(OA, "check_revocation_row", lambda *a, **k: None)

    tx = T.Txn(gp)
    ex.resolve_learner_tier(tx, reads_snap, ro, pids[0], 1, verified_learner=verified_list[0], now_ms=1_000_000)
    assert store.lock_held_during_get_many == [False]
