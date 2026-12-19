"""Failing-first regression tests for S82:
1. GrantAuthority.__init__ initializes _writer_lock, _archive_empty, and reclaim caches
   (previously stranded inside _forget_range_hint due to indentation bug).
2. _forget_range_hint only removes the range hint without throwing NameError.
3. _issue_multi_txn + NativeGrantExecution.prepare_learner_tier_batch combine grants reads,
   cached active range reads, and native learner-tier head/member reads into ONE store.get_many RTT.
4. reclaim_departed_learners enforces max_budget_s on the stale-pointer reap loop too.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mesh.control import learner_tier as LT, schema as S, txn as T
from mesh.control.services.native_execution import NativeGrantExecution
from mesh.data import grants as G
from mesh.wire import cbor


def test_grant_authority_init_sets_writer_lock_and_archive_empty(monkeypatch):
    """__init__ must initialize _writer_lock and _archive_empty (not strand them in _forget_range_hint)."""
    store = MagicMock()
    store.range_prefix.return_value = ([], 1)

    run_id = "0" * 32
    binding = {"run_id": run_id, "lineage_id": "1" * 32, "run_genesis_id": "2" * 32}
    ro = {
        "v": 1,
        **binding,
        "corpus_manifest_cid": b"\x01" * 32,
        "open_admission": {"enabled": True},
        "max_parts_per_range": 8,
        "archive_reserve_keys": 4,
        "replay_window_keys": 64,
        "limits": {
            "max_txn_ops": 100,
            "max_parts_per_range": 8,
            "archive_reserve_keys": 4,
            "replay_window_keys": 64,
        },
    }
    part = S.Partition(run_id, "grants", "0")
    leader = MagicMock()
    manifest = SimpleNamespace(cid=b"\x01" * 32, body=dict(binding))

    monkeypatch.setattr(T, "require_service", lambda *a, **kw: None)
    monkeypatch.setattr(S.RUN_OBJECTS, "validate", lambda x: x)
    monkeypatch.setattr(T, "seal_limits", lambda *a, **kw: None)
    auth = G.DataAuthority(
        store, part, binding, leader, ro, manifest,
        throughput=lambda pid, inc: 1000, supported_run_versions=(1, 2),
    )

    assert hasattr(auth, "_writer_lock"), "_writer_lock missing from GrantAuthority.__init__"
    assert isinstance(auth._writer_lock, type(threading.RLock()))
    assert getattr(auth, "_archive_empty", None) is True, "_archive_empty must be True when archive is empty"
    assert hasattr(auth, "_verified_vouch_cache")
    assert hasattr(auth, "_departed_cache")
    assert hasattr(auth, "_reclaim_cursor")

    # Calling _forget_range_hint must NOT raise NameError on run_object!
    auth._remember_range_hint("rng-1", 2, 65536)
    auth._forget_range_hint("rng-1")
    assert "rng-1" not in auth._range_hint_cache


def test_prepare_learner_tier_batch_uses_prefetched_phys_zero_extra_rtt():
    """When prefetched_phys contains all required keys at reads.revision, 0 extra store.get_many calls occur."""
    run_id = "a" * 32
    ro = {
        "v": 2,
        "run_id": run_id,
        "lineage_id": "b" * 32,
        "run_genesis_id": "c" * 32,
        "cluster_map_cid": b"\x02" * 32,
        "capability_limits": b"\x03" * 32,
        "learner_tier": LT.default_policy(),
        "limits": {"rpc_query_deadline_ms": 5000, "max_txn_ops": 100},
    }
    ro_raw = cbor.encode(ro)

    store = MagicMock()
    store.cluster_id = "c1"
    store.get_many.side_effect = AssertionError("must NOT call store.get_many when prefetched_phys has all keys")

    cut = SimpleNamespace(
        binding={"run_id": run_id, "lineage_id": "b" * 32, "run_genesis_id": "c" * 32},
        head_cid=b"\xaa" * 32,
        _head={"seq": 7},
        _run=ro,
    )
    keeper = SimpleNamespace(acceptor=SimpleNamespace(adopted=SimpleNamespace(head_cid=b"\xaa" * 32)))
    reads_service = SimpleNamespace(keeper=keeper)

    nge = NativeGrantExecution.__new__(NativeGrantExecution)
    nge.store = store
    nge.reads = reads_service
    nge.raw = ro_raw
    nge._cache_lock = threading.RLock()
    nge._cid_decode_cache = {}
    policy_raw = b"policy-raw-bytes"
    table = {"classes": {"spark-gb10-128": {"grant_token_cap": 1000000}}}
    nge._cached_lt_head_cut = (b"\xaa" * 32, policy_raw, cut, table)
    nge._lt_admission_store = MagicMock()

    head_called = {}

    def fake_head(tx, c, rev, policy_raw=None, *, prefetched_rows=None, budget=None):
        head_called["prefetched_rows"] = prefetched_rows

    nge._head = fake_head
    nge._head_learner_tier = fake_head

    # Must expose prefetch_learner_tier_keys helper
    assert hasattr(nge, "prefetch_learner_tier_keys"), "NativeGrantExecution.prefetch_learner_tier_keys missing"
    # Patch S.RUN_OBJECTS.encode to match ro_raw for this synthetic unit test
    orig_encode = S.RUN_OBJECTS.encode
    S.RUN_OBJECTS.encode = lambda x: ro_raw
    try:
        pkeys = nge.prefetch_learner_tier_keys(ro, [("learner-1", 1), ("learner-2", 1)])
        assert len(pkeys) == 3 + 2 * 4  # heads/seq, heads/current, services/policy + 4 keys per learner

        prefetched_phys = {k: None for k in pkeys}
        part = S.Partition(run_id, "grants", "0")
        tx = SimpleNamespace(p=part)
        policy_row = SimpleNamespace(value=policy_raw)
        reads = SimpleNamespace(
            partition=part,
            revision=42,
            get=lambda k: policy_row if k == "policy" else None,
        )

        ctx = nge.prepare_learner_tier_batch(
            tx,
            reads,
            ro,
            [("learner-1", 1), ("learner-2", 1)],
            now_ms=1000,
            issuing=True,
            prefetched_phys=prefetched_phys,
        )
        assert ctx is not None
        assert head_called["prefetched_rows"] is prefetched_phys
        assert store.get_many.call_count == 0
    finally:
        S.RUN_OBJECTS.encode = orig_encode


def test_reclaim_departed_learners_bounds_stale_pointer_reap_by_budget():
    """Stale pointer reap loop in reclaim_departed_learners must respect max_budget_s and cap <=4."""
    auth = G.DataAuthority.__new__(G.DataAuthority)
    auth.ro = {"learner_tier": LT.default_policy(session_lease_ms=5000, vouch_period_ms=1000)}
    auth.clock = lambda: 100_000
    auth.store = MagicMock()
    auth._learner_ranges_seeded = True
    auth._learner_ranges_by_subject = {("live-1", 1): {"rng-1"}}
    auth._reclaim_cursor = None
    auth._verified_vouch_cache = {}
    auth._relay_lease_first_seen_ms = {}
    auth._last_stale_pointer_reap_ms = 0  # trigger stale pointer reap on this tick!

    # Create 20 stale pointers whose relay is missing from vouches
    stale_sessions = {
        f"stale-{i}": {
            "incarnation": 1,
            "relay_peer_id": b"\x99" * 32,
            "opened_unix_ms": 1000,
            "session_epoch": 1,
        }
        for i in range(20)
    }
    # Plus 1 live learner so _learner_ranges_by_subject is non-empty
    stale_sessions["live-1"] = {
        "incarnation": 1,
        "relay_peer_id": b"\x11" * 32,
        "opened_unix_ms": 99_500,
        "session_epoch": 1,
    }

    del_calls = []

    def slow_delete(pid, **kw):
        del_calls.append(pid)
        time.sleep(0.06)
        return True

    adm = MagicMock()
    adm.delete_session_pointer_if_match.side_effect = slow_delete
    vcache = SimpleNamespace(
        _lock=threading.Lock(),
        _started=True,
        _all_watches_healthy=lambda: True,
        _sessions=stale_sessions,
        _revoked={},
        _fenced=set(),
        _vouches={b"\x11" * 32: (b"vouch", 123)},
        _departed={},
    )
    auth._verified_vouch_cache[b"vouch"] = {"expires_unix_ms": 200_000, "relay_lease_id": 123}
    auth.learner_verifier = SimpleNamespace(admission_store=adm, _cache=vcache, _cache_started=True)

    t0 = time.monotonic()
    auth.reclaim_departed_learners(max_per_tick=4, max_budget_s=0.10)
    dt = time.monotonic() - t0
    # Must stop well under 0.30s and never reap 16 pointers when budget is 0.10s!
    assert len(del_calls) <= 4, f"stale pointer reap ignored cap/budget: reaped {len(del_calls)} in {dt:.2f}s"
    assert dt < 0.35, f"stale pointer reap took {dt:.2f}s > 0.35s budget"
