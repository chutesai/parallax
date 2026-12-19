"""Failing-first regression test for F3: no in-step journal page reclaim; keep superseded-file reclaim."""
from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

from mesh.runtime import fleet_provider as fp


def test_fleet_native_export_does_not_call_reclaim_anonymous_state_pages():
    """F3: anonymous trainer_state_page rows have valid custody and VACUUM must not run on step thread."""
    src_path = Path("mesh/runtime/fleet_native_export.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    found_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            found_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                found_names.add(alias.name)
    assert "reclaim_anonymous_state_pages" not in found_names


def test_superseded_owner_rpc_reclaim_keeps_current_incarnation_anonymous_pages(
    tmp_path: Path, monkeypatch
):
    """Superseded owner-rpc-<old_inc>.sqlite files are reclaimed while current incarnation pages remain intact."""
    monkeypatch.setenv("MESH_OWNER_RPC_RECLAIM", "1")
    dyn = tmp_path / "dyn"
    dyn.mkdir()
    old_db = dyn / "owner-rpc-1.sqlite"
    old_db.write_bytes(b"old-incarnation-bytes" * 256)
    cur_db = dyn / "owner-rpc-2.sqlite"
    con = sqlite3.connect(str(cur_db))
    try:
        con.execute("CREATE TABLE trainer_state_page (cid BLOB PRIMARY KEY, raw BLOB NOT NULL)")
        con.execute("INSERT INTO trainer_state_page VALUES (?, ?)", (b"anon-page-1", b"payload"))
        con.commit()
    finally:
        con.close()

    removed = fp.reclaim_superseded_owner_rpc(dyn, current_inc=2)
    assert removed == 1
    assert not old_db.exists()
    assert cur_db.exists()
    con = sqlite3.connect(str(cur_db))
    try:
        rows = con.execute("SELECT cid, raw FROM trainer_state_page").fetchall()
        assert rows == [(b"anon-page-1", b"payload")]
    finally:
        con.close()
