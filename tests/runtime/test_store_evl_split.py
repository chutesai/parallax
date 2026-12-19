"""Expert Version Log index lives in its own sqlite file + connection.

Regression for the 51f5 relay failure (2026-09-03): the log writer's
explicit BEGIN on the SHARED store connection collided with an implicit
transaction another thread had left open ("cannot start a transaction
within a transaction"), dropping publications and then relay->relay
forwards. These tests pin the split: a dangling mailbox transaction can no
longer fail a log commit, legacy rows migrate once and only once, and the
run/purge/size accounting sees both files.
"""
from __future__ import annotations

import os
import sqlite3
import time

import pytest

from mesh.runtime.backbone.store import BackboneStore


def _fields(key: str, version: int, update_id: str) -> dict:
    return {
        "wire_key": key, "kind": "state_patch", "base_version": version - 1,
        "new_version": version, "base_checksum": "b" * 8,
        "new_checksum": "n" * 8, "writer_term": 1, "membership_epoch": 0,
        "update_id": update_id,
    }


def _append(store: BackboneStore, run: str, key: str, version: int, payload: bytes):
    cid = store.blobs.put(payload)
    return store.evl_append_batch(
        run,
        [{
            "fields": _fields(key, version, f"u{version}"), "cid": cid,
            "nbytes": len(payload), "stored_at": time.time(), "payload": payload,
        }],
    ), cid


def test_evl_index_is_a_separate_file(tmp_path):
    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        assert store.evl_path == str(tmp_path / "state.evl.db")
        assert os.path.exists(store.evl_path)
        main_tables = {
            r[0] for r in store._db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert not ({"expert_log", "expert_snapshots", "evl_cache", "evl_cursor"} & main_tables)
        evl_tables = {
            r[0] for r in store._evl_db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"expert_log", "expert_snapshots", "evl_cache", "evl_cursor"} <= evl_tables
    finally:
        store.close()


def test_dangling_index_transaction_cannot_fail_a_log_commit(tmp_path):
    """The exact 51f5 failure: something on the shared connection has an
    implicit transaction open (DML without commit) when the writer BEGINs."""
    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        store._db.execute("CREATE TABLE IF NOT EXISTS _dangling (x INTEGER)")
        store._db.commit()
        store._db.execute("INSERT INTO _dangling VALUES (1)")  # implicit BEGIN, no commit
        assert store._db.in_transaction
        results, cid = _append(store, "r", "moe0.expert1", 1, b"frame-bytes")
        assert results and results[0][0] == "appended"
        assert store._db.in_transaction  # untouched: the log never commits the index
        assert store.evl_last_lsn("r") >= 1
        assert store.metrics.get("evl_orphan_transaction_reset", 0) == 0
        store._db.rollback()
    finally:
        store.close()


def test_legacy_rows_migrate_once_and_legacy_tables_drop(tmp_path):
    path = str(tmp_path / "state.db")
    legacy = sqlite3.connect(path)
    legacy.executescript(
        """
        CREATE TABLE expert_log (
            lsn INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
            wire_key TEXT NOT NULL, kind TEXT NOT NULL, base_version INTEGER NOT NULL,
            new_version INTEGER NOT NULL, base_checksum TEXT NOT NULL,
            new_checksum TEXT NOT NULL, writer_term INTEGER NOT NULL,
            membership_epoch INTEGER NOT NULL, update_id TEXT NOT NULL,
            cid TEXT NOT NULL, nbytes INTEGER NOT NULL, stored_at REAL NOT NULL,
            applied INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE evl_cursor (run_id TEXT NOT NULL, worker INTEGER NOT NULL,
            lsn INTEGER NOT NULL, PRIMARY KEY (run_id, worker));
        """
    )
    for lsn in (5, 9, 12):
        legacy.execute(
            "INSERT INTO expert_log (lsn, run_id, wire_key, kind, base_version, "
            "new_version, base_checksum, new_checksum, writer_term, membership_epoch, "
            "update_id, cid, nbytes, stored_at, applied) VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
            (lsn, "r", "moe0.expert1", "state_patch", lsn - 1, lsn, "b", "n", 1, 0,
             f"u{lsn}", f"b2:{'0' * 64}", 3, 1.0),
        )
    legacy.execute("INSERT INTO evl_cursor VALUES ('r', 0, 9)")
    legacy.commit()
    legacy.close()

    store = BackboneStore(path)
    try:
        assert store.metrics.get("evl_rows_migrated") == 4.0
        assert store.evl_last_lsn("r") == 12  # lsn preserved -> cursors stay valid
        assert store.evl_get_cursor("r", 0) == 9
        main_tables = {
            r[0] for r in store._db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "expert_log" not in main_tables and "evl_cursor" not in main_tables
        # a new append continues the sequence after the migrated rows
        results, _ = _append(store, "r", "moe0.expert1", 13, b"x")
        assert results[0][0] == "appended" and results[0][1] > 12
    finally:
        store.close()
    # second open: nothing to migrate, nothing double-applied
    store = BackboneStore(path)
    try:
        assert "evl_rows_migrated" not in store.metrics
        assert store.evl_last_lsn("r") >= 13
    finally:
        store.close()


def test_runs_purge_and_size_see_the_log_file(tmp_path):
    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        payload = b"p" * 1024
        results, cid = _append(store, "evl-only-run", "moe0.expert2", 1, payload)
        assert results[0][0] == "appended"
        assert "evl-only-run" in store.runs()
        assert store.blobs.has(cid)
        size_before = store.size_bytes()
        assert size_before >= os.path.getsize(store.evl_path)
        store.purge_run("evl-only-run")
        assert "evl-only-run" not in store.runs()
        assert store.evl_last_lsn("evl-only-run") in (None, 0)
        store.drain_blob_collection()
        assert not store.blobs.has(cid)  # log row was the only root
    finally:
        store.close()


def test_two_stores_in_one_directory_do_not_share_a_log(tmp_path):
    a = BackboneStore(str(tmp_path / "relay_d.db"))
    b = BackboneStore(str(tmp_path / "relay_a.db"))
    try:
        assert a.evl_path != b.evl_path
        _append(a, "r", "moe0.expert3", 1, b"only-in-a")
        assert a.evl_last_lsn("r") == 1
        assert b.evl_last_lsn("r") in (None, 0)
    finally:
        a.close()
        b.close()
