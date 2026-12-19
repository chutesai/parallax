"""Regression tests for S44: bounded trainer_cpu_dispatch retention & owner-rpc WAL truncation."""
from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.runtime import cpu_grant_dispatch as cgd
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


class _FakeWire:
    @contextmanager
    def recording_grant_dispatch(self, before_wire, after_reply):
        yield


class _FakeIssuedRanges:
    def _id(self, body):
        return f"issue:{body['request_seq']}"

    def complete_identity(self, body):
        return f"complete:{body['range_id']}:{body['part']}"


def _make_service(tmp_path, *, replay_window_keys: int = 4, monkeypatch):
    from mesh.runtime import fleet_native_grant_reads
    from mesh.control import native_input_policy

    monkeypatch.setattr(native_input_policy, "validate", lambda run: None)
    db_path = tmp_path / "owner-rpc-1.sqlite"
    db = sqlite3.connect(str(db_path), check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS trainer_cpu_dispatch ("
        "method TEXT NOT NULL, identity TEXT NOT NULL, raw BLOB NOT NULL, "
        "end_ns INTEGER NOT NULL, refusal INTEGER, auth BLOB, "
        "PRIMARY KEY(method, identity))"
    )
    db.commit()

    boot = b"boot-id-1"
    journal = SimpleNamespace(
        db=db,
        lock=threading.RLock(),
        same_boot=True,
        _boot_identity=lambda: boot,
    )

    @contextmanager
    def live_journal(allocation):
        yield

    fleet = SimpleNamespace(journal=journal, live_journal=live_journal)
    run_object = {
        "native_input_completion": {"v": 1},
        "replay_window_keys": replay_window_keys,
        "max_parts_per_range": 2,
    }
    learner = SimpleNamespace(closed=False, run_object=run_object, _wire=_FakeWire())

    issued = fleet_native_grant_reads.NativeIssuedRanges.__new__(
        fleet_native_grant_reads.NativeIssuedRanges
    )
    issued._id = lambda body: f"issue:{body['request_seq']}"
    issued.complete_identity = lambda body: f"complete:{body['range_id']}:{body['part']}"

    service = SimpleNamespace(
        fleet=fleet,
        learner=learner,
        cpu_issued_ranges=issued,
        _submit_budget_s=10.0,
        request=lambda method, body, deadline, cancel: {"status": int(D.OK), "body": {}},
    )
    return service, db, db_path, boot


def test_native_grant_dispatch_prunes_expired_rows_past_replay_window(tmp_path, monkeypatch):
    """Without pruning, the 5th grant when replay_window_keys=4 raises D.REFUSED_LIMIT."""
    service, db, db_path, boot = _make_service(tmp_path, replay_window_keys=4, monkeypatch=monkeypatch)
    try:
        # Pre-populate 4 expired Issue rows (simulating 4 historical grants that already finished)
        now_ns = time.monotonic_ns()
        for seq in range(4):
            raw = cbor.encode({"request_seq": seq})
            db.execute(
                "INSERT INTO trainer_cpu_dispatch VALUES (?,?,?,?,NULL,NULL)",
                ("Issue", f"issue:{seq}", raw, now_ns - int(10 * 1e9) - (4 - seq) * int(1e9)),
            )
        db.commit()

        # Dispatching a new Issue (seq=4) must prune expired rows instead of dying with REFUSED_LIMIT
        end_ns = time.monotonic_ns() + int(5 * 1e9)
        ticket = {
            "method": "Issue",
            "raw": cbor.encode({"request_seq": 4}),
            "end_ns": end_ns,
            "boot": boot,
        }
        res = cgd.dispatch(service, ticket, deadline=time.monotonic() + 5.0, cancel=None)
        assert res["status"] == int(D.OK)
        rows = db.execute("SELECT identity FROM trainer_cpu_dispatch WHERE method='Issue'").fetchall()
        assert len(rows) <= 4
        assert ("issue:4",) in rows

        # Repeat across 20 sequential grants with expired predecessors -> never hits REFUSED_LIMIT
        for seq in range(5, 25):
            db.execute(
                "UPDATE trainer_cpu_dispatch SET end_ns=? WHERE method='Issue'",
                (time.monotonic_ns() - int(5 * 1e9),),
            )
            db.commit()
            t = {
                "method": "Issue",
                "raw": cbor.encode({"request_seq": seq}),
                "end_ns": time.monotonic_ns() + int(5 * 1e9),
                "boot": boot,
            }
            r = cgd.dispatch(service, t, deadline=time.monotonic() + 5.0, cancel=None)
            assert r["status"] == int(D.OK)
        final_cnt = db.execute("SELECT COUNT(*) FROM trainer_cpu_dispatch WHERE method='Issue'").fetchone()[0]
        assert final_cnt <= 4
        wal_path = db_path.parent / (db_path.name + "-wal")
        assert not wal_path.exists() or wal_path.stat().st_size <= (2 << 20)
    finally:
        db.close()


def test_native_grant_dispatch_refuses_when_all_rows_live_or_kill_switch_off(tmp_path, monkeypatch):
    """Live unexpired rows are never evicted; kill switch=0 restores legacy refusal."""
    service, db, _, boot = _make_service(tmp_path, replay_window_keys=2, monkeypatch=monkeypatch)
    try:
        future_ns = time.monotonic_ns() + int(5 * 1e9)
        for seq in range(2):
            db.execute(
                "INSERT INTO trainer_cpu_dispatch VALUES (?,?,?,?,NULL,NULL)",
                ("Issue", f"issue:{seq}", cbor.encode({"request_seq": seq}), future_ns),
            )
        db.commit()

        # All 2 rows are still LIVE (end_ns > now) -> must still raise REFUSED_LIMIT
        ticket = {
            "method": "Issue",
            "raw": cbor.encode({"request_seq": 2}),
            "end_ns": time.monotonic_ns() + int(5 * 1e9),
            "boot": boot,
        }
        with pytest.raises(DynError) as exc:
            cgd.dispatch(service, ticket, deadline=time.monotonic() + 5.0, cancel=None)
        assert exc.value.status == D.REFUSED_LIMIT

        # Now age them out, disable kill switch -> must refuse
        monkeypatch.setenv("MESH_GRANT_DISPATCH_PRUNE", "0")
        past_ns = time.monotonic_ns() - int(600 * 1e9)
        db.execute("UPDATE trainer_cpu_dispatch SET end_ns=?", (past_ns,))
        db.commit()
        with pytest.raises(DynError) as exc2:
            cgd.dispatch(service, ticket, deadline=time.monotonic() + 5.0, cancel=None)
        assert exc2.value.status == D.REFUSED_LIMIT
    finally:
        db.close()
