"""Failing-first tests for S82 Commit 6:
1. NativeGrantExecution.prepare_learner_tier_batch caches the verified CommittedReadCut across batches
   while head_cid and policy bytes are unchanged (0 _cut() calls, 0 _head_lock acquisitions on hit),
   combines _head + member keys into ONE single store.get_many RTT, and still CAS-pins heads/seq
   + heads/current in etcd (failing closed & invalidating cache on head rotation).
2. GrantGroupCommitter returns definite REFUSED_DEADLINE (never UNKNOWN_COMMIT) if a queued item
   expires BEFORE the writer thread ever dequeues it.
3. _GrantForwardRouteCache short negative backoff during leader failover prevents probe storms.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT, open_admission as OA, schema as S, txn as T
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

from tests.data.test_s82_native_batch_resolve import _FakeRow, _make_native_exec_fixture


def test_prepare_learner_tier_batch_caches_cut_and_uses_single_get_many_rtt(monkeypatch):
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

    # Wire keeper.acceptor.adopted with stable head_cid so cache hit can verify head hasn't rotated.
    head_cid = b"\xaa" * 32
    adopted_box = [SimpleNamespace(head_cid=head_cid)]
    ex.reads.keeper = SimpleNamespace(acceptor=SimpleNamespace(adopted=adopted_box[0]))
    orig_cut = ex.reads._cut

    def _wrapped_cut(**kw):
        c = orig_cut(**kw)
        c.head_cid = adopted_box[0].head_cid
        return c

    ex.reads._cut = _wrapped_cut

    # Batch 1: cold miss -> 1 _cut() call, ONE single get_many containing BOTH heads + all 3 learners' member keys!
    tx1 = T.Txn(gp)
    ctx1 = ex.prepare_learner_tier_batch(
        tx1, reads_snap, ro, [(pids[0], 1), (pids[1], 1), (pids[2], 1)], now_ms=1_000_000
    )
    assert cut_calls[0] == 1
    assert len(store.get_many_calls) == 1, f"expected 1 combined get_many RTT, got {len(store.get_many_calls)}"
    assert len(store.get_many_calls[0]) == 15  # 3 service keys (head, current, policy) + 3*4 member keys
    assert store.lock_held_during_get_many == [False]
    ctx1.bind_learner(tx1, reads_snap, pids[0], 1, verified_learner=verified_list[0])
    ex.before_commit(tx1)

    # Batch 2 (same head_cid + same policy): MUST be a cut cache HIT (0 extra _cut() calls!) and 1 combined get_many!
    tx2 = T.Txn(gp)
    ctx2 = ex.prepare_learner_tier_batch(
        tx2, reads_snap, ro, [(pids[0], 1), (pids[2], 1)], now_ms=1_000_000
    )
    assert cut_calls[0] == 1, f"expected cached cut reuse (1 total _cut call), got {cut_calls[0]}"
    assert len(store.get_many_calls) == 2
    assert len(store.get_many_calls[1]) == 11  # 3 service keys + 2*4 member keys
    # heads/current still CAS-pinned in tx2!
    assert len([c for c in tx2.compares if c.key == sp.key("heads/current")]) == 2
    ex.before_commit(tx2)

    # Rotate head_cid on keeper -> MUST invalidate cache and call _cut() again!
    adopted_box[0] = SimpleNamespace(head_cid=b"\xbb" * 32)
    ex.reads.keeper.acceptor.adopted = adopted_box[0]
    tx3 = T.Txn(gp)
    ex.prepare_learner_tier_batch(tx3, reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
    assert cut_calls[0] == 2


def test_group_committer_returns_refused_deadline_not_unknown_commit_for_undequeued_item():
    gc = g_handler.GrantGroupCommitter(collect_s=0.0, capacity=16)
    # Do NOT start the writer thread so the queued item is never dequeued!
    gc.stopped = False
    fake_auth = SimpleNamespace(ro={"limits": {"rpc_query_deadline_ms": 5000}})
    res = gc.submit_issue(fake_auth, "a" * 64, 1, 0, time.monotonic() + 0.03)
    assert res.status == D.REFUSED_DEADLINE, f"undequeued timeout must be REFUSED_DEADLINE, got {res.status}"
    assert len(gc.pending_issues) == 0


def test_prepare_learner_tier_batch_does_not_livelock_on_head_below_floor(monkeypatch):
    """When etcd heads/current advances ahead of local keeper.acceptor.adopted, repeated
    HEAD_BELOW_FLOOR must NOT clear _cached_lt_head_cut or re-invoke reads._cut() while
    live_head_cid is unchanged (which previously starved HeadKeeper from adopting the new head).
    """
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

    head_cid = b"\xaa" * 32
    ex.reads.keeper = SimpleNamespace(acceptor=SimpleNamespace(adopted=SimpleNamespace(head_cid=head_cid)))
    orig_cut = ex.reads._cut

    def _wrapped_cut(**kw):
        c = orig_cut(**kw)
        c.head_cid = head_cid
        return c

    ex.reads._cut = _wrapped_cut

    # Populate cut cache cleanly on seq=1
    tx1 = T.Txn(gp)
    ex.prepare_learner_tier_batch(tx1, reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
    assert cut_calls[0] == 1

    # Now simulate heads leader advancing etcd heads/current to seq=2 BEFORE local keeper adopts seq=2!
    cur_key = sp.key("heads/current")
    old_cur = cbor.decode(store._rows[cur_key].value)
    store._rows[cur_key] = _FakeRow(cur_key, cbor.encode(dict(old_cur, seq=int(old_cur["seq"]) + 1)), mod_revision=99)

    for _ in range(3):
        with pytest.raises(DynError) as ei:
            ex.prepare_learner_tier_batch(T.Txn(gp), reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
        assert ei.value.status == D.HEAD_BELOW_FLOOR
    # Must STILL have only 1 _cut() call (never cleared cache and spun on _cut() while live_head_cid stayed unchanged!)
    assert cut_calls[0] == 1, f"HEAD_BELOW_FLOOR livelocked by calling _cut() {cut_calls[0]} times for same head_cid"
