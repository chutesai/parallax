"""Failing-first tests for Item 4:
  - Multi-learner atomic DataAuthority.issue_batch (one CAS txn across distinct learners,
    automatic bisection isolating a fenced/invalid learner, exact fleet-wide served counter,
    shard == 0, idempotent replay).
  - Relay IssueBatcher wired in dyn_handlers/g.py (on when open_admission sealed or
    MESH_GRANT_ISSUE_BATCH=1, off at base defaults).
  - Real learner data client TrainerDataClient.issue_many + RankGrantTransport.issue_many.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.data import grants as G
from mesh.data import trainer as TClient
from mesh.runtime import join_provider as JP
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


def test_relay_issue_batcher_exists_and_batches_concurrent_learners():
    assert hasattr(g_handler, "IssueBatcher"), "dyn_handlers/g.py must wire IssueBatcher"
    calls: list[list[tuple[str, int, int]]] = []

    class _FakeAuth:
        ro = {"limits": {"rpc_query_deadline_ms": 5000, "max_txn_ops": 128}, "open_admission": {"v": 1}}
        store = SimpleNamespace()

        def deadline(self, _dl):
            from contextlib import nullcontext
            return nullcontext()

        def issue_batch(self, items):
            calls.append(list(items))
            out = []
            for idx, (pid, inc, seq) in enumerate(items):
                body = {
                    "v": 1,
                    "clock_seq": idx + 1,
                    "served": (idx + 1) * 65536,
                    "range_id": f"{idx:032x}",
                    "issued_clock": (idx + 1) * 65536,
                    "aggregate_seq": idx + 1,
                    "shard": 0,
                }
                out.append(G.GrantResult(G.T.Outcome(D.OK, idx + 1, "OK"), body=body))
            return out

    batcher = g_handler.IssueBatcher(collect_s=0.02, capacity=64, max_batch=8)
    batcher.start()
    try:
        auth = _FakeAuth()
        dl = time.monotonic() + 5.0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(batcher.submit, auth, f"p{i:063d}", 1, 0, dl) for i in range(4)]
            results = [f.result(timeout=5.0) for f in futs]
        assert all(r.ok for r in results)
        # All 4 concurrent learners must coalesce into 1 (or at most 2) issue_batch calls
        assert len(calls) <= 2, f"expected coalesced issue_batch calls, got {len(calls)}: {calls}"
        assert sum(len(c) for c in calls) == 4
    finally:
        batcher.stop()


def test_issue_batch_kill_switch_and_default_selection(monkeypatch):
    assert hasattr(g_handler, "_issue_batch_enabled")
    legacy_ro = {"v": 2}
    open_ro = {"v": 2, "open_admission": {"v": 1}}

    monkeypatch.delenv("MESH_GRANT_ISSUE_BATCH", raising=False)
    assert g_handler._issue_batch_enabled(legacy_ro) is False
    assert g_handler._issue_batch_enabled(open_ro) is True

    monkeypatch.setenv("MESH_GRANT_ISSUE_BATCH", "0")
    assert g_handler._issue_batch_enabled(open_ro) is True

    monkeypatch.setenv("MESH_GRANT_ISSUE_BATCH", "1")
    assert g_handler._issue_batch_enabled(legacy_ro) is False

    assert g_handler._issue_batch_enabled({"v": 2, "open_admission": {"v": 1}, "canon_corpus": {"grant_runtime": {"issue_batch": False}}}) is False
    assert g_handler._issue_batch_enabled({"v": 2, "canon_corpus": {"grant_runtime": {"issue_batch": True}}}) is True


def test_trainer_data_client_and_rank_transport_wire_issue_many(tmp_path):
    assert hasattr(JP.RankGrantTransport, "issue_many")
    assert hasattr(TClient.TrainerDataClient, "issue_many")

    # Build a minimal tile manifest + TrainerDataClient backed by a mock transport with issue_many
    tiles = [
        {"tile_index": i, "cid": bytes([i + 1]) * 32, "token_count": 65536, "part_count": 1, "part_tokens": [65536]}
        for i in range(4)
    ]

    binding = {"run_genesis_id": "g" * 32, "run_id": "r" * 32, "lineage_id": "l" * 32}

    class _FakeManifest:
        cid = b"\xaa" * 32
        body = {"tiles": tiles, **binding}

        def tile(self, idx):
            return tiles[idx]

        def parts(self, interval):
            return [
                {"tile_index": t, "part": 0, "tokens": 65536}
                for t in range(interval["tile_start"], interval["tile_end"])
            ]

    manifest = _FakeManifest()
    ro = {
        "v": 1,
        **binding,
        "max_outstanding_ranges": 2,
        "young_outstanding_ranges": 1,
        "max_range_tokens": 1_000_000,
        "max_parts_per_range": 8,
        "lead_fleet_tokens": 1_000_000,
        "lead_young_tokens": 1_000_000,
        "lead_young_inc_tokens": 1_000_000,
        "limits": {"tile_completion_batch": 8},
    }
    pid = "a" * 64
    inc = 1
    issued_grants: dict[str, dict] = {}
    batch_calls: list[list[dict]] = []

    class _BatchTransport:
        def __call__(self, method, body):
            return self.issue_many([body])[0]

        def issue_many(self, requests):
            batch_calls.append(list(requests))
            replies = []
            for req in requests:
                seq = req["request_seq"]
                rid = f"{seq + 1:032x}"
                iv = {"tile_start": seq, "tile_end": seq + 1}
                parts = manifest.parts(iv)
                from mesh.wire import ids
                grant = {
                    "v": 1,
                    "range_id": rid,
                    "participant_id": pid,
                    "incarnation": inc,
                    "request_seq": seq,
                    "visit_interval": iv,
                    "tile_parts_cid": ids.cid(cbor.encode(parts)),
                    "part_count": 1,
                    "token_count": 65536,
                    "remaining_tokens": 65536,
                    "reserved_completion_slots": 2,
                    "charged_young": False,
                    "quota_generation": 1,
                    "state": "OUTSTANDING",
                    "issued_clock": (seq + 1) * 65536,
                    "clock_seq": seq + 1,
                    "term": 1,
                }
                issued_grants[rid] = grant
                body = {
                    "v": 1,
                    "clock_seq": seq + 1,
                    "served": (seq + 1) * 65536,
                    "range_id": rid,
                    "issued_clock": (seq + 1) * 65536,
                    "aggregate_seq": seq + 1,
                    "shard": 0,
                }
                replies.append(TClient.Reply(D.OK, body))
            return replies

    client = TClient.TrainerDataClient(
        pid,
        inc,
        ro,
        manifest,
        _BatchTransport(),
        lookup_range=lambda rid: issued_grants[rid],
        state_path=tmp_path / "trainer_state.json",
    )
    grants = client.issue_many(2)
    assert len(grants) == 2
    assert len(batch_calls) == 1 and len(batch_calls[0]) == 2
    assert [g["request_seq"] for g in grants] == [0, 1]
    assert client.state["next_sequence"] == 2
    assert len(client.state["ranges"]) == 2


def test_authority_issue_batch_multi_learner_atomic_and_isolates_bad_learner(tmp_path):
    # In-memory KV store implementing EtcdControlStore's txn/get/range_prefix/put API
    # against a real signed CanonManifestStore & valid RunObject, proving multi-learner
    # issue_batch commits in ONE CAS txn and isolates a fenced learner.
    from mesh.control.client import Cmp, Delete, Get, Put, Row, TxnResult
    from mesh.control import members as M, txn as T
    from mesh.wire import envelope, ids
    from tests.data.test_canon_dataserve import (
        _make_v1_canon_run_object,
        _make_val_artifact,
        _write_synthetic_member,
    )
    from mesh.data.canon_authority_state import CanonManifestStore
    from mesh.data.canon_schedule import build_stage_manifest
    from mesh.data.canon_trust import sign_canon_manifest, sign_mix_weights
    from nacl.signing import SigningKey
    import os

    class _MemStore:
        def __init__(self):
            self.rev = 1
            self.rows: dict[str, Row] = {}
            self.txn_count = 0

        def put(self, key: str, value: bytes, lease: int = 0) -> int:
            self.rev += 1
            prev = self.rows.get(key)
            c_rev = prev.create_revision if prev else self.rev
            ver = (prev.version + 1) if prev else 1
            self.rows[key] = Row(key, bytes(value), c_rev, self.rev, ver, lease)
            return self.rev

        def get(self, key: str, *, revision: int = 0):
            return self.rows.get(key), self.rev

        def get_many(self, keys, *, revision: int = 0):
            return {k: self.rows[k] for k in keys if k in self.rows}, self.rev

        def range_prefix(self, prefix: str, *, revision: int = 0, limit: int = 0):
            found = [v for k, v in sorted(self.rows.items()) if k.startswith(prefix)]
            if limit:
                found = found[:limit]
            return found, self.rev

        def txn(self, compares, success, failure=()):
            self.txn_count += 1
            ok = True
            for cmp in compares:
                row = self.rows.get(cmp.key)
                t = cmp.target.upper()
                if t == 'CREATE':
                    actual = 0 if row is None else row.create_revision
                elif t == 'MOD':
                    actual = 0 if row is None else row.mod_revision
                elif t == 'VERSION':
                    actual = 0 if row is None else row.version
                elif t == 'VALUE':
                    actual = b'' if row is None else row.value
                elif t == 'LEASE':
                    actual = 0 if row is None else row.lease
                else:
                    raise AssertionError(f"unsupported compare target {cmp.target}")
                r_op = cmp.result.upper()
                if r_op == 'EQUAL' and not (actual == cmp.value):
                    ok = False
                    break
                if r_op == 'NOT_EQUAL' and not (actual != cmp.value):
                    ok = False
                    break
                if r_op == 'LESS' and not (actual < cmp.value):
                    ok = False
                    break
                if r_op == 'GREATER' and not (actual > cmp.value):
                    ok = False
                    break
            ops = success if ok else failure
            mutated = any(isinstance(op, (Put, Delete)) for op in ops)
            if mutated:
                self.rev += 1
            responses = []
            for op in ops:
                if isinstance(op, Put):
                    prev = self.rows.get(op.key)
                    c_rev = prev.create_revision if prev else self.rev
                    ver = (prev.version + 1) if prev else 1
                    self.rows[op.key] = Row(op.key, bytes(op.value), c_rev, self.rev, ver, op.lease)
                    responses.append(None)
                elif isinstance(op, Delete):
                    self.rows.pop(op.key, None)
                    responses.append(None)
                elif isinstance(op, Get):
                    r_found = self.rows.get(op.key)
                    responses.append([r_found] if r_found is not None else [])
            return TxnResult(ok, self.rev, tuple(responses))

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "m0", n_blocks=32, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "m1", n_blocks=32, tokens_per_block=8192, lane="code", domain="code", seed_offset=2)
    val_c = {"val_s1": _make_val_artifact(val_dir, "val_s1", n_windows=2)}
    ctrl_seed = os.urandom(32)
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    mix_env = sign_mix_weights(
        {"m0": 0.5, "m1": 0.5},
        binding=binding,
        stage="S1",
        stage_tokens=64 * 8192,
        seed=ctrl_seed,
    )
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=64 * 8192,
        val_contracts=val_c,
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
        signed_mix_weights_env=mix_env,
        control_pubkey=ctrl_pub,
        expected_binding=binding,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    ro = _make_v1_canon_run_object(
        binding, ctrl_pub, signed_env, manifest,
        urls=["https://127.0.0.1:9601"], tls_sha256=b"\x01" * 32,
        blocks_per_grant=2,
    )
    ro["lead_fleet_tokens"] = 10_000_000
    ro["lead_young_tokens"] = 10_000_000
    ro["lead_young_inc_tokens"] = 10_000_000
    mstore = CanonManifestStore(signed_env, ctrl_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir)

    store = _MemStore()
    p = S.Partition(binding["run_id"], "grants")
    ro_env = envelope.sign("run-object", ro, ctrl_seed)
    zero_cid = ids.cid(b"")
    policy = {
        "v": 1, "policy_seq": 1, "source_revision": 1,
        "run_object_cid": ids.cid(ro_env), "run_object_digest": ids.sha256(ro_env),
        "run_status": "TRAINING", "protocol_version_min": ro["protocol_version_min"],
        "protocol_version_max": ro["protocol_version_max"], "packages": ro["packages"],
        "packages_revoked": [], "admission_policy": ro["admission_policy"],
        "owner_policy": ro["owner_policy"], "capability_limits": zero_cid,
        "rate_limits": zero_cid, "partition_enablement": zero_cid,
        "source_policy_cid": ids.cid(ro_env), "source_policy_digest": ids.sha256(ro_env),
        "valid_from_tokens": 0, "rank_count": ro["rank_count"],
        "orders_cid": zero_cid, "controls_cid": zero_cid, "term": 1,
    }
    route = {
        "v": 1, "route_generation": 1, "domain": "grants", "partition": "0",
        "ranges": [0, 1], "complete_cover_digest": b"\x00" * 32,
        "run_object_cid": ids.cid(ro_env), "enabled": True, "term": 1,
    }
    store.put(p.key("lineage"), S.LINEAGE_BINDING.encode({"v": 1, **binding}))
    store.put(p.key("policy"), S.POLICY_COPY.encode(policy))
    store.put(p.key("route"), S.ROUTE_RECORD.encode(route))
    for k, v in G.genesis_rows(ro, mstore):
        store.put(p.key(k), v)

    pids = [f"{i:064x}" for i in range(1, 7)]
    for pid in pids:
        store.put(p.key(S.rest("auth", pid, 1)), M.AUTH_KEY.encode({
            "v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1,
            "lease_id": "1", "source_rev": 1,
        }), lease=1)
        store.put(p.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode({
            "v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1,
            "term": 1, "status": "live", "source_generation": 1, "source_revision": 1,
            "source_digest": b"\x00" * 32, "role": "trainer", "effect_scope": "participant",
        }))
        store.put(p.key(S.rest("age-copy", pid, 1)), G.AGE.encode({
            "v": 1, "participant_id": pid, "incarnation": 1, "source_term": 1,
            "admitted_unix_ms": 1000, "age_policy_digest": G.age_policy_digest(ro), "term": 1,
        }))
    store.put(p.key(S.rest("fence", pids[4], 1)), b"fenced")

    leader_rec = S.LEADER_RECORD.encode({
        "v": 1,
        "service": "data",
        "partition": "0",
        "principal_peer_id": b"relay-0",
        "election_generation": 1,
        "lease_id": "1",
        "certificate_digest": b"\x00" * 32,
        "term": 1,
    })
    leader_suffix = S.svc_key("data", p)
    lrev = store.put(p.key(leader_suffix), leader_rec, lease=1)
    leader = T.ElectionGuard(suffix=leader_suffix, leader_revision=lrev, value=leader_rec, lease_id=1)

    auth = G.DataAuthority(
        store, p, {"v": 1, **binding}, leader, ro, mstore,
        throughput=lambda pid, inc: 8192,
        clock=lambda: 5_000_000,
    )

    # 1. Batch 3 distinct valid learners -> MUST commit in 1 single atomic CAS transaction (<=100 ops)!
    store.txn_count = 0
    res3 = auth.issue_batch([(pids[i], 1, 0) for i in range(3)])
    assert len(res3) == 3 and all(r.ok for r in res3), f"failed results: {[r.status for r in res3]}"
    assert store.txn_count == 1, f"expected 1 atomic CAS txn for 3 distinct learners, got {store.txn_count}"
    served_vals = [r.body["served"] for r in res3]
    assert served_vals == sorted(served_vals) and len(set(served_vals)) == 3
    assert all(r.body["shard"] == 0 for r in res3)

    # 2. Batch mixing 1 fenced learner (pids[4]) + 2 valid learners (pids[3], pids[5]) -> bisects & isolates!
    res_mix = auth.issue_batch([(pids[4], 1, 0), (pids[3], 1, 0), (pids[5], 1, 0)])
    assert not res_mix[0].ok and res_mix[0].status == D.REFUSED_AUTH
    assert res_mix[1].ok and res_mix[1].body["served"] > served_vals[-1]
    assert res_mix[2].ok and res_mix[2].body["served"] > res_mix[1].body["served"]

    # 3. Idempotent replay of already-committed batch
    res_rep = auth.issue_batch([(pids[i], 1, 0) for i in range(3)])
    assert all(r.status == D.IDEMPOTENT_REPLAY for r in res_rep)
    assert [r.body["range_id"] for r in res_rep] == [r.body["range_id"] for r in res3]


def test_issue_batcher_no_cross_learner_deadline_contagion() -> None:
    """One nearly-expired caller in IssueBatcher must NOT poison healthy sibling callers with REFUSED_DEADLINE."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from mesh.control import txn as T
    from mesh.data.grants import GrantResult
    from mesh.runtime.backbone.dyn_handlers.g import IssueBatcher
    from mesh.wire.status import DynStatus as D

    seen_deadlines: list[float] = []

    class _FakeAuth:
        ro = {"limits": {"rpc_query_deadline_ms": 5000}}
        store = SimpleNamespace()

        def deadline(self, dl: float):
            seen_deadlines.append(dl)
            return nullcontext()

        def issue_batch(self, reqs):
            time.sleep(0.03)
            return [
                GrantResult(
                    T.Outcome(D.OK),
                    {"v": 1, "clock_seq": i + 1, "served": (i + 1) * 32768, "range_id": f"{i:032x}",
                     "issued_clock": (i + 1) * 32768, "aggregate_seq": i + 1, "shard": 0},
                    {"range_id": f"{i:032x}"},
                )
                for i, _ in enumerate(reqs)
            ]

    ib = IssueBatcher(collect_s=0.02, capacity=64, max_batch=8)
    ib.start()
    try:
        auth = _FakeAuth()
        out = {}
        now = time.monotonic()

        def _call(idx: int, dl: float) -> None:
            out[idx] = ib.submit(auth, f"p{idx}", 1, 0, dl)

        t0 = threading.Thread(target=_call, args=(0, now + 0.005))  # nearly expired!
        t1 = threading.Thread(target=_call, args=(1, now + 10.0))   # healthy caller!
        t2 = threading.Thread(target=_call, args=(2, now + 10.0))   # healthy caller!
        t0.start(); t1.start(); t2.start()
        t0.join(); t1.join(); t2.join()

        assert out[1].ok and out[2].ok, f"healthy siblings poisoned: {out}"
        assert seen_deadlines and seen_deadlines[0] >= now + 9.0
    finally:
        ib.stop()
