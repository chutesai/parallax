"""Trunk fetch-path index reads must not queue behind the store writer lock.

51f5 relay_d 2026-09-04: 62 FetchResult handlers parked on `BackboneStore._lock`
behind one ack_mail that was unlinking blobs under the lock; every client
fetch overran its RPC deadline and the fleet trunk applied nothing for
45 minutes after a relay restart. `load_round` / `round_dtype` now read the
index through pooled read-only WAL connections (never the writer lock), and
ack_mail collects blobs in short lock holds.

roreads (2026-09-20): Deliver `_lane_fenced` / `_pending_fenced_composers`
and GetAssignment were the same convoy on assignment + retired-member
SELECTs. Those loaders now use the same RO pool + locked fallback.
"""
from __future__ import annotations

import json
import threading
import time

from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.owner_assignment import (
    assignment_digest,
    identity_assignment,
    promote_block,
)


def _seed(store: BackboneStore) -> None:
    store.put_round(
        run_id="r", round_key="csrda-r-f1b9", dtype="i8", payload=b"x" * 64,
        weight=3.0, contributors=2, committed_at=time.time(),
    )


def test_round_reads_do_not_wait_on_the_writer_lock(tmp_path):
    store = BackboneStore(str(tmp_path / "ro.db"))
    try:
        _seed(store)
        # Hold the writer lock from another thread for a while (an ack_mail
        # unlinking blobs, a put_mail commit, a TTL sweep ...).
        held = threading.Event()
        release = threading.Event()

        def _hog():
            with store._lock:
                held.set()
                release.wait(timeout=10.0)

        hog = threading.Thread(target=_hog, daemon=True)
        hog.start()
        assert held.wait(timeout=5.0)
        try:
            t0 = time.monotonic()
            row = store.load_round(run_id="r", round_key="csrda-r-f1b9")
            dtype = store.round_dtype(run_id="r", round_key="csrda-r-f1b9")
            missing = store.load_round(run_id="r", round_key="csrda-r-f2b9")
            elapsed = time.monotonic() - t0
        finally:
            release.set()
            hog.join(timeout=5.0)
        assert elapsed < 2.0, f"index reads waited on the writer lock ({elapsed:.1f}s)"
        assert row is not None and row["payload"] == b"x" * 64
        assert row["weight"] == 3.0 and row["contributors"] == 2
        assert dtype == "i8"
        assert missing is None
        assert store.metrics.get("store_ro_reads", 0) >= 3
        assert store.metrics.get("store_ro_pool_exhausted", 0) == 0
    finally:
        store.close()


def test_read_only_connection_sees_the_latest_commit(tmp_path):
    store = BackboneStore(str(tmp_path / "fresh.db"))
    try:
        assert store.load_round(run_id="r", round_key="csrda-r-f0b1") is None
        _seed(store)
        assert store.round_dtype(run_id="r", round_key="csrda-r-f1b9") == "i8"
        store.put_round(
            run_id="r", round_key="csrda-r-f0b1", dtype="f32", payload=b"y",
            weight=1.0, contributors=1, committed_at=time.time(),
        )
        # The very next read (a pooled, previously used connection) sees it.
        got = store.load_round(run_id="r", round_key="csrda-r-f0b1")
        assert got is not None and got["dtype"] == "f32" and got["payload"] == b"y"
    finally:
        store.close()


def test_ack_mail_still_collects_orphaned_blobs_in_batches(tmp_path):
    store = BackboneStore(str(tmp_path / "ack.db"))
    try:
        now = time.time()
        cids = []
        for seq in range(1, 150):
            payload = b"m%03d" % seq + b"." * 32
            store.put_mail(
                run_id="r", composer_id=7, sequence=seq, idem_key=f"k{seq}",
                kind="state", header=b"", payload=payload, stored_at=now,
            )
            cids.append(store.blobs.put(payload))
        # A blob that a ROUND still references must survive the collection.
        store.put_round(
            run_id="r", round_key="csrda-r-f3b3", dtype="i8",
            payload=b"m005" + b"." * 32, weight=1.0, contributors=1,
            committed_at=now,
        )
        assert store.ack_mail(run_id="r", composer_id=7, through=149) == 149
        assert store.blobs.has(cids[4]), "round-referenced blob was collected"
        store.drain_blob_collection()
        gone = [c for i, c in enumerate(cids) if i != 4 and not store.blobs.has(c)]
        assert len(gone) == len(cids) - 1, "orphaned mail blobs were not collected"
        assert store.load_round(run_id="r", round_key="csrda-r-f3b3") is not None
    finally:
        store.close()


def _seed_fence_rows(store: BackboneStore, run: str = "r"):
    """Committed assignment / retired / heads / burned rows for fence reads."""
    ident = identity_assignment(
        run_id=run, generation="g", owner_modulus=80, node_span=8,
    )
    cand = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=10,
    )
    active_json = json.dumps(ident.to_json_dict())
    pending_json = json.dumps(cand.to_json_dict())
    now = time.time()
    store.mirror_assignments(run, active_json, pending_json, now)
    store.retire_members(run, [6, 7], "retire_block:3", now)
    head = json.dumps({"writer_term": 4, "pointer": "x"}, sort_keys=True)
    store.put_promotion_heads(
        run, [("k1", head), ("holder_drained:slot=3", head)], now,
    )
    with store._lock:
        store._db.execute(
            "INSERT INTO promotion_burned "
            "(run_id, digest, superseded_by, created_at) VALUES (?,?,?,?)",
            (run, "burned-digest", "other", now),
        )
        store._db.commit()
    return {
        "active": active_json,
        "pending": pending_json,
        "ident_digest": assignment_digest(ident),
        "cand_digest": assignment_digest(cand),
        "head": head,
    }


def _fence_snapshot(store: BackboneStore, run: str, seeded: dict) -> dict:
    return {
        "assignments": store.load_assignments(run),
        "by_digest_ident": store.load_assignment_json_by_digest(
            run, seeded["ident_digest"]
        ),
        "by_digest_cand": store.load_assignment_json_by_digest(
            run, seeded["cand_digest"]
        ),
        "by_digest_missing": store.load_assignment_json_by_digest(run, "nope"),
        "heads_all": store.load_promotion_heads(run),
        "heads_keys": store.load_promotion_heads(run, ["k1"]),
        "heads_dup": store.load_promotion_heads(run, ["k1", "nope", "k1"]),
        "heads_empty_keys": store.load_promotion_heads(run, []),
        "retired": store.load_retired_members(run),
        "reasons": store.load_retired_member_reasons(run),
        "burned": store.load_burned_assignments(run),
        "assignments_missing": store.load_assignments("absent"),
        "retired_missing": store.load_retired_members("absent"),
        "reasons_missing": store.load_retired_member_reasons("absent"),
        "burned_missing": store.load_burned_assignments("absent"),
        "heads_missing": store.load_promotion_heads("absent"),
    }


def _expected_fence_snapshot(seeded: dict) -> dict:
    head = seeded["head"]
    heads_all = [("holder_drained:slot=3", head), ("k1", head)]
    return {
        "assignments": (seeded["active"], seeded["pending"]),
        "by_digest_ident": seeded["active"],
        "by_digest_cand": seeded["pending"],
        "by_digest_missing": "",
        "heads_all": heads_all,
        "heads_keys": [("k1", head)],
        "heads_dup": [("k1", head), ("k1", head)],
        "heads_empty_keys": heads_all,  # empty list is falsy: load ALL
        "retired": {6, 7},
        "reasons": {6: "retire_block:3", 7: "retire_block:3"},
        "burned": {"burned-digest"},
        "assignments_missing": ("", ""),
        "retired_missing": set(),
        "reasons_missing": {},
        "burned_missing": set(),
        "heads_missing": [],
    }


def test_ro_pool_default_size_is_64_and_env_wins(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BACKBONE_STORE_RO_CONNS", raising=False)
    store = BackboneStore(str(tmp_path / "default.db"))
    try:
        assert store._ro_pool_size == 64
    finally:
        store.close()
    monkeypatch.setenv("MESH_BACKBONE_STORE_RO_CONNS", "7")
    store = BackboneStore(str(tmp_path / "env.db"))
    try:
        assert store._ro_pool_size == 7
    finally:
        store.close()


def test_fence_reads_match_locked_path_after_commit(tmp_path, monkeypatch):
    store = BackboneStore(str(tmp_path / "fence.db"))
    try:
        seeded = _seed_fence_rows(store)
        expected = _expected_fence_snapshot(seeded)
        store._assign_cache.clear()
        ro = _fence_snapshot(store, "r", seeded)
        assert ro == expected
        assert store.metrics.get("store_ro_reads", 0) > 0
        assert store.metrics.get("store_ro_pool_exhausted", 0) == 0

        store._assign_cache.clear()
        monkeypatch.setattr(store, "_ro_acquire", lambda timeout=2.0: None)
        locked = _fence_snapshot(store, "r", seeded)
        assert locked == expected
        assert locked == ro
        assert store.metrics.get("store_ro_pool_exhausted", 0) > 0
    finally:
        store.close()


def test_ro_fence_reads_see_commit_on_reused_connection(tmp_path):
    store = BackboneStore(str(tmp_path / "fence-fresh.db"))
    try:
        seeded = _seed_fence_rows(store)
        store._assign_cache.clear()
        assert store.load_assignments("r") == (seeded["active"], seeded["pending"])
        assert store.activate_assignment("r", seeded["cand_digest"])
        store._assign_cache.clear()
        act, pen = store.load_assignments("r")
        assert act == seeded["pending"] and pen == ""
        assert store.load_assignment_json_by_digest(
            "r", seeded["cand_digest"]
        ) == seeded["pending"]
        assert store.load_retired_member_reasons("r")[6] == "retire_block:3"
    finally:
        store.close()


def test_fence_reads_do_not_wait_on_the_writer_lock(tmp_path):
    store = BackboneStore(str(tmp_path / "fence-hog.db"))
    try:
        seeded = _seed_fence_rows(store)
        expected = _expected_fence_snapshot(seeded)
        store._assign_cache.clear()
        held = threading.Event()
        release = threading.Event()

        def _hog():
            with store._lock:
                held.set()
                time.sleep(2.0)
                release.wait(timeout=5.0)

        hog = threading.Thread(target=_hog, daemon=True)
        hog.start()
        assert held.wait(timeout=5.0)
        try:
            t0 = time.monotonic()
            got = _fence_snapshot(store, "r", seeded)
            elapsed = time.monotonic() - t0
        finally:
            release.set()
            hog.join(timeout=5.0)
        assert elapsed < 1.0, (
            f"fence/assignment reads waited on the writer lock ({elapsed:.2f}s)"
        )
        assert got == expected
        assert store.metrics.get("store_ro_reads", 0) > 0
        assert store.metrics.get("store_ro_pool_exhausted", 0) == 0
    finally:
        store.close()


def test_fence_reads_fall_back_when_ro_pool_exhausted(tmp_path, monkeypatch):
    store = BackboneStore(str(tmp_path / "fence-ex.db"))
    try:
        seeded = _seed_fence_rows(store)
        expected = _expected_fence_snapshot(seeded)
        store._assign_cache.clear()
        before = store.metrics.get("store_ro_pool_exhausted", 0)
        monkeypatch.setattr(store, "_ro_acquire", lambda timeout=2.0: None)
        got = _fence_snapshot(store, "r", seeded)
        assert got == expected
        assert store.metrics.get("store_ro_pool_exhausted", 0) > before
    finally:
        store.close()


def test_ro_fence_reads_do_not_see_uncommitted_writes(tmp_path):
    """WAL snapshot: a caller holding self._lock mid-write is invisible.

    Proves these loaders are not using the writer connection (that would
    either block on the lock or see the uncommitted INSERT).
    """
    store = BackboneStore(str(tmp_path / "fence-uncommitted.db"))
    try:
        entered = threading.Event()
        release = threading.Event()

        def _writer():
            with store._lock:
                store._db.execute(
                    "INSERT INTO owner_assignments "
                    "(run_id, digest, prev_digest, revision, status, "
                    "json, created_at) VALUES (?,?,?,?,?,?,?)",
                    ("r", "d1", "p1", 1, "active", '{"x":1}', 1.0),
                )
                store._db.execute(
                    "INSERT INTO retired_members "
                    "(run_id, composer_id, reason, created_at) "
                    "VALUES (?,?,?,?)",
                    ("r", 9, "uncommitted", 1.0),
                )
                store._db.execute(
                    "INSERT INTO promotion_heads "
                    "(run_id, key, writer_term, record_json, updated_at) "
                    "VALUES (?,?,?,?,?)",
                    ("r", "k-uncommitted", 1, "{}", 1.0),
                )
                entered.set()
                assert release.wait(timeout=5.0)
                store._db.rollback()

        thread = threading.Thread(target=_writer, daemon=True)
        thread.start()
        assert entered.wait(timeout=5.0)
        try:
            t0 = time.monotonic()
            assignments = store.load_assignments("r")
            retired = store.load_retired_members("r")
            reasons = store.load_retired_member_reasons("r")
            heads = store.load_promotion_heads("r")
            elapsed = time.monotonic() - t0
        finally:
            release.set()
            thread.join(timeout=5.0)
        assert elapsed < 1.0, f"uncommitted-write read blocked ({elapsed:.2f}s)"
        assert assignments == ("", "")
        assert retired == set()
        assert reasons == {}
        assert heads == []
        assert store.load_assignments("r") == ("", "")
    finally:
        store.close()
