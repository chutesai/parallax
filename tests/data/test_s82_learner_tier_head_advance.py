"""Failing-first tests for S82: learner_tier head-advance resilience with live services/policy CAS pin.

Under learner_tier, every learner's revocation/fence/session/part is read and CAS-pinned live
from ``members/`` at ``reads.revision``, and ``run_object``/``cluster_map``/``capability_limits``
are immutable. When ``heads/current`` advances ahead of the local relay's ``HeadKeeper`` adoption
(e.g. every 2-4s from relay heartbeats or unrelated mutations) while ``services/policy`` is STILL
identical to the verified TRAINING ``policy_raw``, ``prepare_learner_tier_batch`` must NOT fail
with ``HEAD_BELOW_FLOOR`` and must CAS-pin ``services/policy`` (not ``heads/current``).
Any policy change, lineage mismatch, term==0, head rollback, or missing ``services/policy`` MUST
still fail closed.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT, open_admission as OA, schema as S, txn as T
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

from tests.data.test_s82_native_batch_resolve import _FakeRow, _make_native_exec_fixture


def _setup_fixture(monkeypatch):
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
    # Populate live services/policy matching grants/0/policy (as in every real cluster).
    policy_raw = reads_snap.get("policy").value
    store._rows[sp.key("policy")] = _FakeRow(sp.key("policy"), policy_raw, 1, 1)
    return ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls


def test_prepare_learner_tier_batch_tolerates_heads_current_advance_when_policy_unchanged(monkeypatch):
    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _setup_fixture(monkeypatch)

    # Batch 1 at seq=1: succeeds and CAS-pins services/policy (not heads/current) so concurrent
    # head publications cannot cause spurious CAS aborts.
    tx1 = T.Txn(gp)
    ctx1 = ex.prepare_learner_tier_batch(
        tx1, reads_snap, ro, [(pids[0], 1), (pids[1], 1)], now_ms=1_000_000
    )
    assert any(c.key == sp.key("policy") for c in tx1.compares), "must CAS-pin services/policy"
    assert not any(c.key == sp.key("heads/current") for c in tx1.compares), (
        "must not CAS-pin heads/current when services/policy is pinned"
    )
    ctx1.bind_learner(tx1, reads_snap, pids[0], 1, verified_learner=verified_list[0])
    ex.before_commit(tx1)

    # Simulate heads leader advancing heads/current to seq=12 (> cut seq=7) while this relay's
    # HeadKeeper is still on seq=7 (services/policy unchanged == TRAINING).
    store._rows[sp.key("heads/current")] = _FakeRow(
        sp.key("heads/current"),
        cbor.encode(
            {
                "term": 1,
                "lineage_id": ro["lineage_id"],
                "seq": 12,
                "body_cid": b"\x99" * 32,
                "body_digest": b"\x88" * 32,
            }
        ),
        1,
        12,
    )

    tx2 = T.Txn(gp)
    ctx2 = ex.prepare_learner_tier_batch(
        tx2, reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000
    )
    assert cut_calls[0] == 1, "must reuse cached cut without re-calling _cut()"
    assert any(c.key == sp.key("policy") for c in tx2.compares), "must CAS-pin services/policy"
    ctx2.bind_learner(tx2, reads_snap, pids[0], 1, verified_learner=verified_list[0])
    ex.before_commit(tx2)

    # Even after HeadKeeper adopts the new head_cid, policy_raw is unchanged -> MUST still
    # reuse cached cut (0 extra _cut() / _head_lock stalls) while pinning live services/policy!
    ex.reads.keeper.acceptor.adopted = SimpleNamespace(head_cid=b"\xbb" * 32)
    pref = ex.prefetch_learner_tier_keys(ro, [(pids[0], 1)])
    assert sp.key("policy") in pref and sp.key("heads/current") in pref
    tx3 = T.Txn(gp)
    ctx3 = ex.prepare_learner_tier_batch(
        tx3, reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000
    )
    assert cut_calls[0] == 1, "head_cid rotation with unchanged policy must NOT re-call _cut()"
    assert any(c.key == sp.key("policy") for c in tx3.compares), "must still CAS-pin services/policy"
    ctx3.bind_learner(tx3, reads_snap, pids[0], 1, verified_learner=verified_list[0])
    ex.before_commit(tx3)


def test_prepare_learner_tier_batch_fails_closed_when_services_policy_changes(monkeypatch):
    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _setup_fixture(monkeypatch)

    # Warm cut cache at seq=1.
    tx1 = T.Txn(gp)
    ex.prepare_learner_tier_batch(tx1, reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)

    # Operator pauses run -> services/policy bytes change AND heads/current advances to seq=8.
    store._rows[sp.key("policy")] = _FakeRow(
        sp.key("policy"), cbor.encode({"run_status": "PAUSED"}), 1, 8
    )
    store._rows[sp.key("heads/current")] = _FakeRow(
        sp.key("heads/current"),
        cbor.encode(
            {
                "term": 1,
                "lineage_id": ro["lineage_id"],
                "seq": 8,
                "body_cid": b"\x77" * 32,
                "body_digest": b"\x66" * 32,
            }
        ),
        1,
        8,
    )
    with pytest.raises(DynError) as ei:
        ex.prepare_learner_tier_batch(T.Txn(gp), reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
    assert ei.value.status in (D.HEAD_BELOW_FLOOR, D.REFUSED_STATE)


def test_prepare_learner_tier_batch_fails_closed_on_head_rollback_or_wrong_lineage(monkeypatch):
    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _setup_fixture(monkeypatch)

    # Warm cut cache at seq=1.
    ex.prepare_learner_tier_batch(T.Txn(gp), reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)

    # Wrong lineage_id MUST fail closed even if services/policy matches.
    store._rows[sp.key("heads/current")] = _FakeRow(
        sp.key("heads/current"),
        cbor.encode(
            {
                "term": 1,
                "lineage_id": "ff" * 16,
                "seq": 2,
                "body_cid": b"\x55" * 32,
                "body_digest": b"\x44" * 32,
            }
        ),
        1,
        2,
    )
    with pytest.raises(DynError) as ei:
        ex.prepare_learner_tier_batch(T.Txn(gp), reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
    assert ei.value.status == D.HEAD_BELOW_FLOOR

    # Seq rollback (cur_seq < cut_seq) MUST fail closed even if services/policy matches.
    store._rows[sp.key("heads/current")] = _FakeRow(
        sp.key("heads/current"),
        cbor.encode(
            {
                "term": 1,
                "lineage_id": ro["lineage_id"],
                "seq": 0,
                "body_cid": b"\x33" * 32,
                "body_digest": b"\x22" * 32,
            }
        ),
        1,
        2,
    )
    with pytest.raises(DynError) as ei2:
        ex.prepare_learner_tier_batch(T.Txn(gp), reads_snap, ro, [(pids[0], 1)], now_ms=1_000_000)
    assert ei2.value.status == D.HEAD_BELOW_FLOOR


def test_resolve_learner_tier_uses_fresh_request_budget_not_cached_cut_budget(monkeypatch):
    """Regression: resolve_learner_tier must NOT overwrite tx._native_grant_source with stale cut.budget."""
    import time
    from mesh.control.services.native_execution import NativeGrantExecution

    ex, ro, gp, mp, sp, reads_snap, pids, verified_list, store, cut_calls = _setup_fixture(monkeypatch)
    # Warm cached cut with a short-lived deadline, then let that cached cut's deadline expire.
    tx0 = T.Txn(gp)
    ex.resolve_learner_tier(
        tx0, reads_snap, ro, pids[0], 1, verified_learner=verified_list[0],
        now_ms=1_000_000, deadline=time.monotonic() + 0.01,
    )
    # Force the cached cut's own budget deadline into the past (simulating head unchanged for >5s).
    from mesh.runtime.committed_reads import ReadBudget
    cached_cut = ex._cached_lt_head_cut[2]
    cached_cut.budget = ReadBudget(time.monotonic() - 1.0, None)

    # A NEW request with a fresh +5s deadline must pass before_commit() without REFUSED_DEADLINE!
    tx1 = T.Txn(gp)
    ex.resolve_learner_tier(
        tx1, reads_snap, ro, pids[0], 1, verified_learner=verified_list[0],
        now_ms=1_000_000, deadline=time.monotonic() + 5.0,
    )
    NativeGrantExecution.before_commit(tx1)
