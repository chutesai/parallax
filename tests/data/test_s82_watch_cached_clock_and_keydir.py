"""Failing-first tests for S82: watch-cached ClockReader + ControlKeyDirectory under learner_tier.

Eliminates the two synchronous etcd get_many calls executed inside runtime._head_lock on EVERY
incoming DynGrant RPC at both follower and leader relays:
1. ClockReader.from_store(..., watch_cache=...) reads lineage + counters directly from the live
   grants WatchCache (0 etcd RPCs when ready, fail-closed fallback to store.get_many when unready).
2. ControlKeyDirectory(..., watch_cache=...) reads Tier-2 learner open-admit / open-revoke /
   fence / learner-fence rows from the live members WatchCache and caches verified admission
   records by (pid, inc, raw_bytes), falling back to linearizable T.read on cache miss/unready.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from mesh.control import learner_tier as LT, open_admission as OA, schema as S
from mesh.control.members_service import ControlKeyDirectory
from mesh.data.clock import ClockReader
from mesh.data.grants import COUNTERS
from mesh.wire import cbor, ids


def test_clock_reader_uses_watch_cache_with_zero_etcd_rpcs():
    run_id = "1" * 32
    binding = {"v": 1, "run_id": run_id, "lineage_id": "2" * 32, "run_genesis_id": "3" * 32}
    part = S.Partition(run_id, "grants", "0")

    store = MagicMock()
    store.get_many.side_effect = AssertionError("must NOT call store.get_many when watch_cache is ready")

    lineage_row = SimpleNamespace(value=S.LINEAGE_BINDING.encode(binding), mod_revision=1)
    counters_doc = {
        "v": 1,
        "term": 5,
        "clock_seq": 42,
        "served": 655360,
        "completed": 327680,
        "abandoned": 0,
        "outstanding": 327680,
        "young_outstanding": 327680,
        "quota": 100000000,
        "young_quota": 100000000,
        "allocation_cursor": 0,
        "active_range_counts": 5,
        "index_cid": ids.cid(b"idx"),
    }
    counters_row = SimpleNamespace(value=COUNTERS.encode(counters_doc), mod_revision=99)

    ev = threading.Event()
    ev.set()
    wcache = SimpleNamespace(
        ready=ev,
        _lock=threading.Lock(),
        revision=99,
        rows={
            part.key("lineage"): lineage_row,
            part.key("counters"): counters_row,
        },
    )

    reader = ClockReader.from_store(store, part, binding, watch_cache=wcache)
    sample = reader.sample()
    assert sample["clock_seq"] == 42
    assert sample["served"] == 655360
    assert sample["revision"] == 99
    assert store.get_many.call_count == 0


def test_control_key_directory_uses_watch_cache_for_tier2_learner(monkeypatch):
    run_id = "4" * 32
    binding = {"v": 1, "run_id": run_id, "lineage_id": "5" * 32, "run_genesis_id": "6" * 32}
    part = S.Partition(run_id, "members", "0")
    ro = {**binding, "v": 2, "learner_tier": LT.default_policy()}

    store = MagicMock()
    store.get_many.side_effect = AssertionError("must NOT call store.get_many when members watch_cache has learner")

    pid = "a" * 64
    pub = b"\x22" * 32
    admit_bytes = b"signed-admit-bytes-v1"

    verify_calls = [0]

    def fake_verify_admit(raw, **kw):
        verify_calls[0] += 1
        return {"node_pubkey": pub, "participant_id": pid, "incarnation_min": 1, "incarnation_max": 100}

    monkeypatch.setattr(OA, "verify_admission_record", fake_verify_admit)

    ev = threading.Event()
    ev.set()
    wcache = SimpleNamespace(
        ready=ev,
        _lock=threading.Lock(),
        revision=50,
        rows={
            part.key("lineage"): SimpleNamespace(value=S.LINEAGE_BINDING.encode(binding), mod_revision=1),
            part.key(S.rest(OA.PREFIX_ADMIT, pid)): SimpleNamespace(value=admit_bytes, mod_revision=20),
        },
    )

    kd = ControlKeyDirectory(
        store, part, binding=binding, run_object=ro, watch_cache=wcache,
    )
    e1 = kd.lookup(pid, 1)
    e2 = kd.lookup(pid, 1)
    assert e1 is not None and e1.node_pubkey == pub and not e1.fenced
    assert e2 is not None and e2.node_pubkey == pub and not e2.fenced
    assert store.get_many.call_count == 0
    # Verified admission record must be cached (only 1 Ed25519 quorum verify across repeated lookups!)
    assert verify_calls[0] == 1, f"expected 1 cached verify call, got {verify_calls[0]}"

    # Adding a learner-fence row to watch_cache must be observed IMMEDIATELY (fail-closed!)
    wcache.rows[part.key(S.rest(LT.PREFIX_LEARNER_FENCE, pid, 1))] = SimpleNamespace(value=b"fenced", mod_revision=51)
    e3 = kd.lookup(pid, 1)
    assert e3 is not None and e3.fenced is True
