"""Failing-first tests for owner-rpc sqlite reclamation and disk-aware local checkpoint retention."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mesh.runtime import async_checkpoint as ac
from mesh.runtime import fleet_provider as fp


def _make_owner_rpc(path: Path, *, anon_rows: int = 10, ref_rows: int = 2, payload_bytes: int = 65536) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE owner_boot (id INTEGER PRIMARY KEY CHECK(id=1), boot BLOB NOT NULL)")
        con.execute("INSERT INTO owner_boot VALUES (1, ?)", (b"boot-bytes",))
        con.execute("CREATE TABLE trainer_state_page (cid BLOB PRIMARY KEY, raw BLOB NOT NULL)")
        con.execute(
            "CREATE TABLE trainer_page_ref (cid BLOB, owner TEXT, model BLOB, PRIMARY KEY(cid,owner,model)) WITHOUT ROWID"
        )
        for i in range(anon_rows):
            cid = f"anon-{i:04d}".encode()
            con.execute("INSERT INTO trainer_state_page VALUES (?, ?)", (cid, bytes([i % 251]) * payload_bytes))
        for i in range(ref_rows):
            cid = f"refd-{i:04d}".encode()
            con.execute("INSERT INTO trainer_state_page VALUES (?, ?)", (cid, bytes([(i + 7) % 251]) * payload_bytes))
            con.execute("INSERT INTO trainer_page_ref VALUES (?, ?, ?)", (cid, "install", b"model-cid"))
        con.commit()
    finally:
        con.close()


def test_reclaim_superseded_owner_rpc_removes_only_older_incarnations(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_OWNER_RPC_RECLAIM", "1")
    dyn = tmp_path / "dyn"
    dyn.mkdir()
    old1 = dyn / "owner-rpc-1.sqlite"
    old1_wal = dyn / "owner-rpc-1.sqlite-wal"
    old2 = dyn / "owner-rpc-2.sqlite"
    cur3 = dyn / "owner-rpc-3.sqlite"
    for p in (old1, old1_wal, old2, cur3):
        p.write_bytes(b"x" * 4096)

    removed = fp.reclaim_superseded_owner_rpc(dyn, current_inc=3)
    assert removed >= 2
    assert not old1.exists()
    assert not old1_wal.exists()
    assert not old2.exists()
    assert cur3.exists()


def test_reclaim_superseded_owner_rpc_respects_kill_switch(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_OWNER_RPC_RECLAIM", "0")
    dyn = tmp_path / "dyn"
    dyn.mkdir()
    old1 = dyn / "owner-rpc-1.sqlite"
    old1.write_bytes(b"x" * 4096)
    assert fp.reclaim_superseded_owner_rpc(dyn, current_inc=2) == 0
    assert old1.exists()


def test_reclaim_anonymous_state_pages_shrinks_db_and_preserves_referenced_rows(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_OWNER_RPC_RECLAIM", "1")
    db_path = tmp_path / "owner-rpc-1.sqlite"
    _make_owner_rpc(db_path, anon_rows=24, ref_rows=2, payload_bytes=65536)
    size_before = db_path.stat().st_size
    assert size_before > 1_000_000

    res = fp.reclaim_anonymous_state_pages(db_path)
    assert res["deleted_rows"] == 24
    size_after = db_path.stat().st_size
    assert size_after < size_before // 4

    con = sqlite3.connect(str(db_path))
    try:
        assert con.execute("SELECT COUNT(*) FROM trainer_state_page").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(*) FROM owner_boot").fetchone()[0] == 1
    finally:
        con.close()


def test_async_checkpoint_writer_honors_keep_count_env_and_prunes_under_disk_pressure(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_LOCAL_CKPT_KEEP_COUNT", "1")
    root = tmp_path / "local_checkpoints"
    root.mkdir()
    # Create 2 older completed checkpoints + latest.json pointing at step_000020_200.
    d1 = root / "step_000010_100"
    d2 = root / "step_000020_200"
    for d in (d1, d2):
        d.mkdir()
        (d / "manifest.cbor").write_bytes(b"m" * 1024)
        (d / "blob.bin").write_bytes(b"b" * 1024)
    (root / "latest.json").write_text(json.dumps({"dir": str(d2), "steps": 20, "tokens": 200}), encoding="utf-8")

    # Simulate low free disk initially, then plenty after d1 is pruned.
    free_state = {"calls": 0}

    writer = ac.AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=100 << 30, keep_count=2)
    try:
        assert writer.keep_count == 1
        # Monkeypatch _free_bytes so first check is below min_free_bytes, second check (after pruning d1) passes.
        def _fake_free():
            free_state["calls"] += 1
            return (10 << 30) if d1.exists() else (120 << 30)

        writer._free_bytes = _fake_free
        started = writer.begin(step=30, tokens=300)
        assert started is True
        assert not d1.exists(), "expected older non-latest checkpoint d1 to be pruned under low disk pressure"
        assert d2.exists(), "latest checkpoint d2 must NEVER be deleted before new checkpoint finishes"
        writer.abort("test_done")
        writer.wait_idle(timeout=5.0)
    finally:
        writer.close()
