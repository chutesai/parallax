"""Failing-first tests for S82:
1. VerifierWatchCache unified members/0/ watch: when grants/ commits advance store.revision()
   and a single learner-vouch/ event arrives on the unified members/0/ watch, ALL 5 logical
   streams (vouch, revoke, fence, session, departed) advance freshness with 0 range_prefix scans.
2. GrantGroupCommitter.is_saturated() allows g.py to short-circuit saturated queues BEFORE
   calling pre_verify_learner_proof.
"""
from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace

from mesh.control import learner_tier as LT
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire import cbor, envelope


def _minimal_ro():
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


def test_unified_members_watch_keeps_all_streams_fresh_under_unrelated_grant_commits():
    ro = _minimal_ro()
    watch_prefixes: list[str] = []
    event_q: queue.Queue = queue.Queue()

    class _PushWatch:
        def __init__(self, q):
            self._q = q

        def __iter__(self):
            while True:
                item = self._q.get()
                if item is None:
                    return
                yield item

        def close(self):
            self._q.put(None)

    class _FakeStore:
        def __init__(self):
            self.range_prefix_calls = 0
            self.rev = 10

        def revision(self):
            return self.rev

        def range_prefix(self, prefix, **kw):
            self.range_prefix_calls += 1
            return [], self.rev

        def watch(self, prefix, start_rev):
            watch_prefixes.append(prefix)
            return _PushWatch(event_q if len(watch_prefixes) == 1 else queue.Queue())

    store = _FakeStore()
    adm = LT.LearnerAdmissionStore(store, ro)
    vc = LT.VerifierWatchCache(adm, max_staleness_ms=150)
    vc.start()
    try:
        snap_calls = store.range_prefix_calls
        assert len(watch_prefixes) == 1, f"expected 1 unified members/0/ watch, got {watch_prefixes}"
        assert watch_prefixes[0] == adm.partition.prefix

        # Simulate continuous unrelated grants/ commits advancing global store.revision(),
        # while a vouch event arrives on members/0/ every 60ms (revoke/fence/departed stay quiet).
        peer = b"\xcd" * 32
        vkey = adm.vouch_key(peer)
        vval = cbor.encode({"v": 1, "payload": cbor.encode({"vouch_seq": 1}), "sig": b"\x00" * 64})
        for step in range(4):
            time.sleep(0.06)
            store.rev += 50  # unrelated grants commits
            ev = SimpleNamespace(
                type="PUT",
                row=SimpleNamespace(key=vkey, value=vval, lease=999, mod_revision=store.rev),
            )
            event_q.put(SimpleNamespace(revision=store.rev, events=[ev]))

        time.sleep(0.04)
        vc.ensure_fresh()
        assert store.range_prefix_calls == snap_calls, (
            f"unified watch must keep all 5 logical streams fresh with 0 sync_delta scans; "
            f"saw {store.range_prefix_calls - snap_calls} extra range_prefix calls"
        )
    finally:
        vc.stop()


def test_group_committer_is_saturated_fast_check():
    gc = g_handler.GrantGroupCommitter(collect_s=0.0, capacity=64, issue_backlog_cap=2, complete_backlog_cap=2)
    gc.stopped = False
    auth = SimpleNamespace(ro={"limits": {"rpc_query_deadline_ms": 5000}})
    now = time.monotonic()
    assert not gc.is_saturated("complete", auth, "p1", 1, ("r1", 0))
    # Fill backlog with 2 live items
    for i in range(2):
        gc.pending_completes.append((auth, f"p{i}", 1, {"range_id": f"r{i}", "part": 0}, now + 4.0, None, None, now))
    # Already-queued retry is NOT saturated (coalesces), new item IS saturated!
    assert not gc.is_saturated("complete", auth, "p0", 1, ("r0", 0))
    assert gc.is_saturated("complete", auth, "p9", 1, ("r9", 0))
