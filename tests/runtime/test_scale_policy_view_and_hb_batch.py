"""Failing-first tests for Syncer Fix #9:
1. PolicyView caches decoded PolicyCopy by raw bytes, precomputes
   run_object_digest once instead of re-encoding RunObject on every RPC,
   and caches committed_token_clock for a short bounded window
   (kill switch MESH_SCALE_CACHE_POLICY_VIEW / MESH_SCALE_CLOCK_CACHE_MS).
2. LivenessAggregator._tick_at_cut drops already-expired tickets before
   batching so one expired heartbeat never aborts healthy heartbeats in
   the same micro-batch.
"""
from __future__ import annotations

import threading
import time
import types
from collections import deque

from mesh.control import schema as S, txn as T
from mesh.control.client import Row
from mesh.control.liveness import LivenessAggregator
from mesh.runtime.backbone.dyn_relay.runtime import PolicyView
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def test_policy_view_caches_decode_run_digest_and_clock(monkeypatch):
    ro = {
        "v": 2,
        "run_id": "a" * 32,
        "run_genesis_id": "b" * 32,
        "lineage_id": "c" * 32,
        "open_admission": {"v": 1, "max_nodes": 1024},
    }
    raw_ro = cbor.encode(ro)
    ro_digest = ids.sha256(raw_ro)

    policy_doc = {
        "v": 2,
        "run_object_digest": ro_digest,
        "protocol_version_min": 1,
        "protocol_version_max": 1,
        "packages": [{"digest": b"\x01" * 32, "valid_from_token": 0}],
        "packages_revoked": [],
    }
    raw_policy = cbor.encode(policy_doc)

    counts = {"encode_ro": 0, "decode_policy": 0, "clock": 0}

    def _fake_ro_encode(obj):
        counts["encode_ro"] += 1
        return raw_ro

    def _fake_pol_decode(raw):
        counts["decode_policy"] += 1
        return dict(policy_doc)

    def _fake_clock():
        counts["clock"] += 1
        return 100

    monkeypatch.setattr(S.RUN_OBJECTS, "encode", _fake_ro_encode)
    monkeypatch.setattr(S.POLICY_COPIES, "decode", _fake_pol_decode)
    monkeypatch.setenv("MESH_SCALE_CACHE_POLICY_VIEW", "1")
    monkeypatch.setenv("MESH_SCALE_CLOCK_CACHE_MS", "250")

    cache = types.SimpleNamespace(get=lambda k: Row(b"policy", raw_policy, 1, 1, 1, 0))
    pv = PolicyView(
        cache,
        {"run_id": ro["run_id"], "run_genesis_id": ro["run_genesis_id"], "lineage_id": ro["lineage_id"]},
        clock=_fake_clock,
        implemented_versions=(1,),
        run_object=ro,
    )

    # Call begin_request 50 times in a row (simulating 50 concurrent/sequential RPCs)
    for _ in range(50):
        snap = pv.begin_request()
        assert snap.committed_token_clock == 100

    assert counts["encode_ro"] <= 1, f"RunObject re-encoded {counts['encode_ro']} times!"
    assert counts["decode_policy"] == 1, f"PolicyCopy re-decoded {counts['decode_policy']} times!"
    assert counts["clock"] == 1, f"committed_clock queried {counts['clock']} times within 250ms!"

    # Kill switch OFF -> must decode & query clock live again
    monkeypatch.setenv("MESH_SCALE_CACHE_POLICY_VIEW", "0")
    monkeypatch.setenv("MESH_SCALE_CLOCK_CACHE_MS", "0")
    pv.begin_request()
    assert counts["decode_policy"] == 2
    assert counts["clock"] == 2


def test_liveness_tick_skips_expired_tickets_before_batching():
    ro = {"v": 2, "run_id": "d" * 32, "open_admission": {"v": 1}}
    agg = object.__new__(LivenessAggregator)
    agg.ro = ro
    agg.timing = {"T_hb": 5000}
    agg.limits = {"heartbeat_batch": 9}
    agg.members = types.SimpleNamespace(clock=lambda: int(time.time() * 1000))
    agg._tick_lock = threading.RLock()
    agg._queue_lock = threading.Lock()
    agg._last_tick = None
    agg._claimable = set()
    agg._stopped = False
    agg.selection = None

    expired_ticket = types.SimpleNamespace(
        report={"participant_id": "p_expired"},
        deadline=time.monotonic() - 1.0,
        outcome=None,
        ready=threading.Event(),
    )
    fresh_ticket = types.SimpleNamespace(
        report={"participant_id": "p_fresh"},
        deadline=time.monotonic() + 30.0,
        outcome=None,
        ready=threading.Event(),
    )
    agg._pending = deque([expired_ticket, fresh_ticket])

    seen_batches = []

    def _fake_batch(batch, slot, retained=()):
        seen_batches.append([t.report["participant_id"] for t in batch])
        return {id(t): T.Outcome(D.OK) for t in batch}

    agg._batch = _fake_batch
    agg.renew_relay = lambda slot: T.Outcome(D.OK)

    agg._tick_at_cut(force=True)

    assert expired_ticket.ready.is_set()
    assert expired_ticket.outcome.status == D.REFUSED_DEADLINE
    assert fresh_ticket.ready.is_set()
    assert fresh_ticket.outcome.status == D.OK
    assert seen_batches == [["p_fresh"]], f"expired ticket poisoned batch: {seen_batches}"
