"""Failing-first tests for S82:
1. DataService avoids co-locating grants leadership on the relay currently holding the
   services/0 'heads' lease when learner_tier/open_admission is enabled (defers briefly so
   another relay wins grants, falling back cleanly if no peer claims it; unchanged at defaults).
2. _complete_multi_txn prefetches canon blocks_per_grant part/completion-index keys even when
   _range_hint_cache is cold (e.g. immediately after grants leader failover), avoiding serial
   per-range _evidence() store.get_many RTTs.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from mesh.control import learner_tier as LT, schema as S, txn as T
from mesh.data.service import DataService
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


def test_data_service_defers_grants_acquire_when_local_relay_holds_heads_leader():
    run_id = "a" * 32
    peer_b = b"\x11" * 32
    ro = {
        "v": 2,
        "run_id": run_id,
        "lineage_id": "b" * 32,
        "run_genesis_id": "c" * 32,
        "learner_tier": LT.default_policy(),
    }
    heads_rec = cbor.encode({"principal_peer_id": peer_b, "service": "heads", "lease_id": "99"})
    sp = S.Partition(run_id, "services")
    heads_key = sp.key(S.svc_key("heads", sp))

    store = MagicMock()
    store.get.side_effect = lambda k, **kw: (SimpleNamespace(value=heads_rec, lease=99), 10) if k == heads_key else (None, 10)

    election = MagicMock()
    election.store = store
    election.p = S.Partition(run_id, "grants", "0")
    election.binding = {"run_id": run_id, "lineage_id": "b" * 32, "run_genesis_id": "c" * 32}
    election.peer_id = peer_b
    election.current.return_value = (None, None)
    election.acquire.return_value = (T.Outcome(D.RETRY_NOT_LEADER), None)

    ds = DataService(election, ro, MagicMock(), throughput=lambda *a: 1000)
    # First tick while local relay holds svc/heads: MUST defer without calling election.acquire!
    out = ds._tick()
    assert election.acquire.call_count == 0, "DataService must defer grants acquire while local relay holds heads leader"
    assert out.status == D.RETRY_NOT_LEADER


def test_data_service_legacy_default_does_not_defer_on_heads_leader():
    run_id = "a" * 32
    peer_b = b"\x11" * 32
    ro = {
        "v": 1,
        "run_id": run_id,
        "lineage_id": "b" * 32,
        "run_genesis_id": "c" * 32,
    }
    store = MagicMock()
    election = MagicMock()
    election.store = store
    election.p = S.Partition(run_id, "grants", "0")
    election.binding = {"run_id": run_id, "lineage_id": "b" * 32, "run_genesis_id": "c" * 32}
    election.peer_id = peer_b
    election.current.return_value = (None, None)
    election.acquire.return_value = (T.Outcome(D.RETRY_NOT_LEADER), None)

    ds = DataService(election, ro, MagicMock(), throughput=lambda *a: 1000)
    ds._tick()
    assert election.acquire.call_count == 1, "Legacy 589306942 defaults must acquire immediately without defer"


def test_complete_multi_txn_prefetches_canon_bpg_parts_when_hint_cache_cold():
    """After leader failover (_range_hint_cache empty), _complete_multi_txn must prefetch 0..bpg-1 parts."""
    from mesh.data import grants as G

    run_id = "d" * 32
    auth = G.DataAuthority.__new__(G.DataAuthority)
    auth.p = S.Partition(run_id, "grants", "0")
    auth._canon_mode = True
    auth.ro = {
        "v": 2,
        "canon_corpus": {"blocks_per_grant": 2},
        "limits": {"max_txn_ops": 100, "cas_retry_min_ms": 5, "cas_retry_max_ms": 20},
    }
    auth._range_hint_cache = {}
    auth.leader = SimpleNamespace(suffix="svc/data")
    auth._archive_empty = True

    captured_keys = []

    def fake_commit_multi(keys, build, **kw):
        captured_keys.extend(keys)
        return T.Outcome(D.RETRY_NOT_LEADER)

    auth._commit_multi = fake_commit_multi

    rid = "e" * 32
    body = {"range_id": rid, "part": 1, "tokens": 32768, "payload_hash": b"\x01" * 32}
    auth._complete_multi_txn([("p1", 1, body, b"proof")], range_hints=None)

    assert S.rest("part", rid, 0) in captured_keys, f"expected part/0 prefetched on cold cache, got {captured_keys}"
    assert S.rest("completion-index", rid, 0) in captured_keys
    assert S.rest("corrupt-part", rid, 0) in captured_keys
