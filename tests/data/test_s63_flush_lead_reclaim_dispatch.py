"""Failing-first tests for Step 3:
  - Item 2: clean stop retries and flushes all pending Completions (never silently drops); immediate flush per block
  - Item 5: lead cap derived from grant size (e.g. 16-block grants) and live fleet size
  - Finding 10: all three reclaim-queue drop paths fail closed with REFUSED_LIMIT
  - Finding 11: cpu_grant_dispatch replay preserves refusal_reason
"""
from __future__ import annotations

import sqlite3
import time
from types import SimpleNamespace

import pytest

from mesh.data import canon_authority_state as cas
from mesh.data import canon_stream as cstr
from mesh.data import grants as G
from mesh.runtime import cpu_grant_dispatch as cgd
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D, RefusalReason


def test_clean_stop_flushes_pending_with_retry_and_reports_unflushed():
    attempts = {"n": 0}
    pending = [{"range_id": "a" * 32, "part": 0, "tokens": 65536}]

    class _FakeClient:
        def __init__(self):
            self.state = {"pending": list(pending), "completed": [], "completed_total": 0}
            self._lock = None

        def flush(self):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise DynError(D.RETRY_UNAVAILABLE, "transient leader switch")
            self.state["pending"].clear()
            self.state["completed_total"] += 1

    stream = object.__new__(cstr.CanonFleetStream)
    stream.client = _FakeClient()
    stream._stop_ev = __import__("threading").Event()
    stream._metrics_lock = __import__("threading").Lock()
    stream.complete_flushes = 0
    stream.complete_parts_batched = 0
    stream._last_complete_flush_mono = 0.0
    stream._unfenced_auth_complete_started_mono = None
    stream._can_retry_unfenced_auth = lambda exc: (False, 0.0)

    out = stream.stop(fence=None, reason="clean_shutdown")
    assert attempts["n"] == 3, f"clean stop must retry transient flush failures, got {attempts['n']}"
    assert out["flushed_ok"] is True
    assert out["pending_remaining"] == 0
    assert len(stream.client.state["pending"]) == 0

    # Now test permanently failing flush -> must report flushed_ok=False and pending_remaining=1
    class _FailingClient:
        def __init__(self):
            self.state = {"pending": list(pending), "completed": [], "completed_total": 0}
            self._lock = None

        def flush(self):
            raise DynError(D.RETRY_UNAVAILABLE, "permanent outage")

    stream2 = object.__new__(cstr.CanonFleetStream)
    stream2.client = _FailingClient()
    stream2._stop_ev = __import__("threading").Event()
    stream2._metrics_lock = __import__("threading").Lock()
    stream2.complete_flushes = 0
    stream2.complete_parts_batched = 0
    stream2._last_complete_flush_mono = 0.0
    stream2._unfenced_auth_complete_started_mono = None
    stream2._can_retry_unfenced_auth = lambda exc: (False, 0.0)

    out2 = stream2.stop(fence=None, reason="clean_shutdown", flush_timeout_s=0.3)
    assert out2["flushed_ok"] is False
    assert out2["pending_remaining"] == 1
    assert out2.get("error")


def test_lead_cap_scales_with_grant_size_and_live_fleet():
    from ops.launch.fine3 import launch_common as lc

    # 16-block grants at N=1000: 16 * 65536 = 1,048,576 tok/grant; 2 ranges/learner = 2.097B min
    lf, ly, lyi = lc.compute_sealed_lead_tokens(
        participant_count=0,
        template={"max_nodes": 1000},
        blocks_per_grant=16,
        open_admission=True,
    )
    assert lf >= 1000 * 2 * 16 * 65536
    assert ly >= 1000 * 1 * 16 * 65536
    assert lyi >= 16 * 65536

    # 16-block grants even at N=2 must not seal 1,000,000 (would immediately REFUSED_LEAD!)
    lf2, ly2, lyi2 = lc.compute_sealed_lead_tokens(
        participant_count=2,
        template={"max_nodes": 1000},
        blocks_per_grant=16,
        open_admission=False,
    )
    assert lf2 >= 2 * 2 * 16 * 65536
    assert lyi2 >= 16 * 65536

    # Live-fleet dynamic lead cap helper in grants.py
    ro_16 = {
        "lead_fleet_tokens": lf,
        "lead_young_tokens": ly,
        "lead_young_inc_tokens": lyi,
        "max_outstanding_ranges": 2,
        "young_outstanding_ranges": 1,
        "canon_corpus": {"blocks_per_grant": 16},
        "open_admission": {"v": 1, "max_nodes": 1000},
    }
    cap_10 = G.effective_live_lead_cap(ro_16, live_learners=10)
    cap_500 = G.effective_live_lead_cap(ro_16, live_learners=500)
    assert 10 * 2 * 16 * 65536 <= cap_10 < cap_500 <= lf
    assert cap_500 >= 500 * 2 * 16 * 65536


def test_reclaim_queue_all_three_drop_paths_fail_closed():
    def _mk_entry(i: int) -> dict:
        return {
            "member": "m0",
            "epoch": 0,
            "rank": i,
            "block_idx": i,
            "tokens": 65536,
            "reclaim_count": 1,
            "owner_pid": "p0",
            "reclaimed_at_ms": 1000,
        }

    # 1. reclaim_canon_parts refuses when full (never silently drops)
    sched_full = {
        "v": 1,
        "revision": 0,
        "manifest_digest": "0" * 64,
        "manifest_merkle_root": "0" * 64,
        "global_step": 0,
        "total_allocated_tokens": 0,
        "stage_exhausted": False,
        "members": {},
        "reclaim_queue": [_mk_entry(i) for i in range(4)],
        "quarantined": [],
        "corrupt_counts": {},
    }
    grant_99 = {
        "visit_interval": {
            "kind": "canon_range",
            "member": "m0",
            "epoch": 0,
            "rank_start": 99,
            "rank_end": 100,
            "block_indices": [99],
            "part_tokens": [65536],
            "manifest_revision": 0,
            "manifest_digest": "0" * 64,
            "manifest_merkle_root": "0" * 64,
        }
    }
    with pytest.raises(DynError) as ei1:
        cas.reclaim_canon_parts(
            sched_full,
            grant_99,
            set(),
            owner_pid="p1",
            reclaimed_at_ms=2000,
            max_reclaim_queue=4,
        )
    assert ei1.value.status == D.REFUSED_LIMIT

    # 2. record_corrupt_report refuses when reclaim queue is full (Finding 10 path 1)
    grant_100 = {
        "visit_interval": {
            "kind": "canon_range",
            "member": "m0",
            "epoch": 0,
            "rank_start": 100,
            "rank_end": 101,
            "block_indices": [100],
            "part_tokens": [65536],
            "manifest_revision": 0,
            "manifest_digest": "0" * 64,
            "manifest_merkle_root": "0" * 64,
        }
    }
    with pytest.raises(DynError) as ei2:
        cas.record_corrupt_report(
            sched_full,
            grant_100,
            0,
            reporter_pid="p2",
            reason="digest_mismatch",
            threshold=3,
            now_ms=2000,
            max_reclaim_queue=4,
        )
    assert ei2.value.status == D.REFUSED_LIMIT

    # 3. prune_canon_sched refuses instead of silently truncating (Finding 10 path 2)
    sched_over = dict(sched_full, reclaim_queue=[_mk_entry(i) for i in range(5)])
    with pytest.raises(DynError) as ei3:
        cas.prune_canon_sched(sched_over, max_reclaim_queue=4)
    assert ei3.value.status == D.REFUSED_LIMIT


def test_cpu_grant_dispatch_replay_preserves_refusal_reason():
    raw = cbor.encode({"range_id": "a" * 32, "part": 0, "tokens": 65536, "payload_hash": b"\x01" * 32})
    end = time.monotonic_ns() + 10_000_000_000

    # Unit check on _previous_outcome with 5-tuple including refusal_reason
    row = (raw, end, int(D.REFUSED_AUTH), None, int(RefusalReason.AUTH_LEASE_ABSENT_UNFENCED))
    out = cgd._previous_outcome(row, raw, end)
    assert out == {
        "status": int(D.REFUSED_AUTH),
        "body": {},
        "refusal_reason": int(RefusalReason.AUTH_LEASE_ABSENT_UNFENCED),
    }

    # Backward compatibility: 4-tuple or NULL refusal_reason still returns {status, body}
    row_old = (raw, end, int(D.REFUSED_AUTH), None)
    assert cgd._previous_outcome(row_old, raw, end) == {"status": int(D.REFUSED_AUTH), "body": {}}
    row_null = (raw, end, int(D.REFUSED_AUTH), None, None)
    assert cgd._previous_outcome(row_null, raw, end) == {"status": int(D.REFUSED_AUTH), "body": {}}
