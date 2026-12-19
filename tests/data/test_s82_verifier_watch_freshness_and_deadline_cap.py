"""Failing-first tests for S82:
1. VerifierWatchCache background freshness loop keeps idle watch streams (revoke/fence/departed)
   fresh via lightweight revision checks without firing 5 serial range_prefix scans every
   max_staleness_ms on hot RPC threads.
2. LearnerAuthVerifier._get_committed_vouch_raw fetches only the single missing vouch_key via
   store.get (0 range_prefix scans, never triggers full sync_delta).
3. DataAuthority._verify_two_tier_proof_cached short-term negative cache avoids stampeding
   verifier.verify() when a killed relay's learners retry with a dead vouch.
4. GrantGroupCommitter clamps queued deadlines below the forwarder RPC query deadline so queued
   items fail fast with definite REFUSED_DEADLINE instead of timing out as UNKNOWN_COMMIT, and
   defaults max_complete_batch <= 4 to avoid 2-txn splits on terminal closes.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT, schema as S
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


def _minimal_ro():
    from mesh.wire import envelope
    seed = b"\x07" * 32
    pub = envelope.pubkey_of_seed(seed)
    return {
        "v": 2,
        "run_id": "11" * 16,
        "run_genesis_id": "22" * 16,
        "lineage_id": "33" * 16,
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": [{"validator_id": "v1", "pubkey": pub}],
            "quorum_threshold": 1,
            "allow_zero_learners": True,
        },
        "learner_tier": LT.default_policy(enabled=True),
        "limits": {"rpc_query_deadline_ms": 5000, "max_txn_ops": 100},
    }


def test_verifier_watch_cache_idle_streams_stay_fresh_without_range_prefix():
    ro = _minimal_ro()

    class _IdleWatch:
        def __init__(self):
            self._ev = threading.Event()

        def __iter__(self):
            self._ev.wait()
            return iter(())

        def close(self):
            self._ev.set()

    class _FakeStore:
        def __init__(self):
            self.range_prefix_calls = 0
            self.revision_calls = 0
            self.rev = 10

        def revision(self):
            self.revision_calls += 1
            return self.rev

        def range_prefix(self, prefix, **kw):
            self.range_prefix_calls += 1
            return [], self.rev

        def watch(self, prefix, start_rev):
            return _IdleWatch()

    store = _FakeStore()
    adm = LT.LearnerAdmissionStore(store, ro)
    vc = LT.VerifierWatchCache(adm, max_staleness_ms=120)
    vc.start()
    try:
        # Initial snapshot uses 5 range_prefix calls.
        snap_calls = store.range_prefix_calls
        assert snap_calls == 5
        # Wait > 2x max_staleness_ms with ZERO watch events on revoke/fence/departed.
        time.sleep(0.28)
        vc.ensure_fresh()
        assert store.range_prefix_calls == snap_calls, (
            f"idle watch streams must stay fresh via revision check without range_prefix scans; "
            f"saw {store.range_prefix_calls - snap_calls} extra range_prefix calls"
        )
        assert store.revision_calls >= 1
    finally:
        vc.stop()


def test_get_committed_vouch_raw_uses_single_point_get_not_sync_delta():
    ro = _minimal_ro()
    peer = b"\xab" * 32
    vouch_body = cbor.encode({"v": 1, "payload": cbor.encode({"vouch_seq": 5}), "sig": b"\x00" * 64})

    class _FakeStore:
        def __init__(self):
            self.get_calls = 0
            self.range_prefix_calls = 0

        def get(self, key, **kw):
            self.get_calls += 1
            return SimpleNamespace(key=key, value=vouch_body, lease=4242, mod_revision=15), 15

        def range_prefix(self, prefix, **kw):
            self.range_prefix_calls += 1
            raise AssertionError("must NOT call range_prefix / sync_delta on single vouch miss")

    store = _FakeStore()
    adm = LT.LearnerAdmissionStore(store, ro)
    verifier = LT.LearnerAuthVerifier(
        store,
        ro,
        active_relays=lambda: {},
        admission_store=adm,
    )
    verifier._cache_started = True
    verifier._cache._revision = 10

    raw, lease = verifier._get_committed_vouch_raw(peer, expected_min_seq=5)
    assert raw == vouch_body
    assert lease == 4242
    assert store.get_calls == 1
    assert store.range_prefix_calls == 0
    # Second lookup MUST hit the cache with 0 additional store.get calls!
    raw2, lease2 = verifier._get_committed_vouch_raw(peer, expected_min_seq=5)
    assert raw2 == vouch_body and lease2 == 4242
    assert store.get_calls == 1


def test_group_committer_clamps_queue_deadline_and_caps_complete_batch():
    gc = g_handler.GrantGroupCommitter(collect_s=0.0, capacity=64)
    assert gc.max_complete_batch <= 4, f"expected max_complete_batch<=4 to avoid 2-txn splits, got {gc.max_complete_batch}"
    gc.stopped = False
    # Simulate a 15s server ctx.deadline against a 5s rpc_query_deadline_ms:
    # the committer must clamp the effective queue deadline below 5s (<= 4.25s).
    fake_auth = SimpleNamespace(ro={"limits": {"rpc_query_deadline_ms": 5000}})
    now = time.monotonic()
    clamped = gc._effective_deadline(fake_auth, now + 15.0, now)
    assert clamped - now <= 4.3, f"queue deadline must stay below 5s forwarder timeout, got {clamped - now:.2f}s"
