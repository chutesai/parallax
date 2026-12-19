"""Mailbox write coalescer (relaybatch, 2026-09-20).

The relay persisted every Deliver as one index-lock hold + one sqlite
commit; under a fold-window burst the lock HANDOFF rate (~200/s) capped
mailbox throughput regardless of row size. ``put_mail`` now hands rows
to one writer thread that commits many per lock hold, and still returns
only after the row is durable.
"""
from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from mesh.runtime.backbone.store import BackboneStore, MailboxQueueFull, _MailWrite


class _CountingDB:
    """Forwards to the sqlite connection; counts commits."""

    def __init__(self, conn):
        self._conn = conn
        self.commits = 0

    def commit(self):
        self.commits += 1
        return self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _put(store, composer, seq, payload=b"p"):
    store.put_mail(
        run_id="r", composer_id=composer, sequence=seq, idem_key=f"k{composer}:{seq}",
        kind="evidence_batch", header=b"h", payload=payload, stored_at=time.time(),
    )


def _row_visible(store, composer, seq) -> bool:
    with store._mail_lock:
        row = store._mail_db.execute(
            "SELECT 1 FROM mailbox WHERE run_id=? AND composer_id=? AND sequence=?",
            ("r", composer, seq),
        ).fetchone()
    return row is not None


def test_concurrent_put_mail_returns_only_after_row_is_visible(tmp_path):
    store = BackboneStore(str(tmp_path / "index.db"))
    threads, errors, not_visible = [], [], []
    per_thread, nthreads = 4, 50
    try:
        def worker(composer):
            try:
                for seq in range(1, per_thread + 1):
                    _put(store, composer, seq, payload=f"{composer}:{seq}".encode())
                    if not _row_visible(store, composer, seq):
                        not_visible.append((composer, seq))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        for composer in range(nthreads):
            t = threading.Thread(target=worker, args=(composer,))
            threads.append(t)
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors, errors
        assert not not_visible, not_visible
        mail = store.load_mail("r")
        assert len(mail) == nthreads
        assert all(len(rows) == per_thread for rows in mail.values())
        assert mail[7][2]["payload"] == b"7:3"
        assert store.metrics["mail_persisted"] == nthreads * per_thread
        assert store.metrics["mail_persisted_bytes"] > 0
        assert store.metrics["mail_batches"] >= 1
    finally:
        store.close()


def test_batching_coalesces_commits(tmp_path, monkeypatch):
    # A wide window makes the coalescing deterministic: every row queued
    # while a batch is open joins it, one commit per ~50 rows here.
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "300")
    store = BackboneStore(str(tmp_path / "index.db"))
    counting = _CountingDB(store._mail_db)
    store._mail_db = counting
    try:
        nthreads, per_thread = 50, 4
        errors = []

        def worker(composer):
            try:
                for seq in range(1, per_thread + 1):
                    _put(store, composer, seq)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(c,)) for c in range(nthreads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors, errors
        total = nthreads * per_thread
        assert sum(len(v) for v in store.load_mail("r").values()) == total
        assert counting.commits < total / 4, counting.commits
        assert store.metrics["mail_batch_rows"] == total
        assert store.metrics["mail_batch_rows_max"] >= nthreads
        assert store.metrics["mail_batches"] == counting.commits
    finally:
        store._mail_db = counting._conn
        store.close()


def test_disable_knob_restores_per_row_commits(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH", "0")
    store = BackboneStore(str(tmp_path / "index.db"))
    counting = _CountingDB(store._mail_db)
    store._mail_db = counting
    try:
        assert store._mail_batch_rows == 1
        for seq in range(1, 21):
            _put(store, 1, seq)
        assert counting.commits == 20
        assert store._mail_writer is not None
        assert len(store.load_mail("r")[1]) == 20
        assert store.metrics["mail_persisted"] == 20
        assert store.metrics["mail_batches"] == 20
    finally:
        store._mail_db = counting._conn
        store.close()


def test_batch_knobs_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_ROWS", "7")
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "5")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        assert store._mail_batch_rows == 7
        assert store._mail_batch_s == pytest.approx(0.005)
        errors = []

        def worker(composer):
            try:
                _put(store, composer, 1)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(c,)) for c in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors
        assert store.metrics["mail_batch_rows_max"] <= 7
        assert store.metrics["mail_batches"] >= 5
        assert len(store.load_mail("r")) == 30
    finally:
        store.close()


def test_writer_exception_surfaces_and_writer_survives(tmp_path):
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        original = store._mail_commit_rows_locked
        failures = {"left": 1}

        def flaky(rows):
            if failures["left"] > 0:
                failures["left"] -= 1
                raise sqlite3.OperationalError("disk I/O error (simulated)")
            return original(rows)
        store._mail_commit_rows_locked = flaky
        with pytest.raises(sqlite3.OperationalError):
            _put(store, 1, 1)
        writer = store._mail_writer
        assert writer is not None and writer.is_alive()
        assert store.metrics["mail_batch_failures"] == 1
        assert "mail_persisted" not in store.metrics
        # Same writer thread keeps serving.
        _put(store, 1, 2)
        assert store._mail_writer is writer
        assert store.metrics["mail_persisted"] == 1
        assert [r["sequence"] for r in store.load_mail("r")[1]] == [2]

        # A multi-row batch failure retries per row: only the bad row's
        # caller fails.
        bad = {"seq": 5}

        def per_row_bad(rows):
            if len(rows) > 1:
                raise sqlite3.OperationalError("batch failed (simulated)")
            if rows[0].row[2] == bad["seq"]:
                raise sqlite3.OperationalError("row failed (simulated)")
            return original(rows)
        store._mail_commit_rows_locked = per_row_bad
        results = {}

        def worker(seq):
            try:
                _put(store, 1, seq)
                results[seq] = None
            except Exception as exc:  # noqa: BLE001
                results[seq] = exc
        threads = [threading.Thread(target=worker, args=(s,)) for s in range(3, 8)]
        store._mail_batch_s = 0.3
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert isinstance(results[5], sqlite3.OperationalError)
        assert store.metrics["mail_batch_failures"] == 2
        assert all(results[s] is None for s in (3, 4, 6, 7)), results
        assert [r["sequence"] for r in store.load_mail("r")[1]] == [2, 3, 4, 6, 7]
        assert store._mail_writer is writer and writer.is_alive()
    finally:
        store.close()


def test_wait_timeout_cancels_row_the_writer_never_took(tmp_path, monkeypatch):
    """Writer stuck behind the mailbox lock: the caller times out, the row
    is WITHDRAWN (never lands as an orphan without counters/tap), and the
    writer keeps serving."""
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_WAIT_S", "0.2")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        result = {}

        def worker():
            try:
                _put(store, 1, 1)
                result["v"] = None
            except Exception as exc:  # noqa: BLE001
                result["v"] = exc
        t0 = time.monotonic()
        with store._mail_lock:
            t = threading.Thread(target=worker)
            t.start()
            t.join(5)
        assert isinstance(result["v"], TimeoutError)
        assert time.monotonic() - t0 < 3
        assert store.metrics["mail_batch_wait_timeouts"] == 1
        deadline = time.monotonic() + 5
        while "mail_batch_cancelled" not in store.metrics and time.monotonic() < deadline:
            time.sleep(0.005)
        assert store.metrics["mail_batch_cancelled"] == 1
        assert "mail_persisted" not in store.metrics
        assert store.count_mail(run_id="r", composer_id=1) == 0
        _put(store, 1, 2)
        assert [r["sequence"] for r in store.load_mail("r")[1]] == [2]
    finally:
        store.close()


def test_wait_timeout_after_taken_reports_the_real_commit(tmp_path, monkeypatch):
    """Once the writer holds the mailbox lock with the row (TAKEN), a late
    caller waits for that commit instead of raising while it lands."""
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_WAIT_S", "0.2")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        original = store._mail_commit_rows_locked

        def slow(rows):
            time.sleep(0.5)
            return original(rows)
        store._mail_commit_rows_locked = slow
        _put(store, 1, 1)   # no exception: the row was taken, then committed
        assert "mail_batch_wait_timeouts" not in store.metrics
        assert store.metrics["mail_persisted"] == 1
        assert [r["sequence"] for r in store.load_mail("r")[1]] == [1]
    finally:
        store.close()


def test_queue_cap_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_ROWS", "1")
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_QUEUE_MAX", "2")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        results = {}

        def worker(seq):
            try:
                _put(store, 1, seq)
                results[seq] = None
            except Exception as exc:  # noqa: BLE001
                results[seq] = exc
        threads = [threading.Thread(target=worker, args=(s,)) for s in range(1, 7)]
        with store._mail_lock:   # writer wedged: at most 1 taken + 2 queued
            for t in threads:
                t.start()
            deadline = time.monotonic() + 10
            while len(results) < 3 and time.monotonic() < deadline:
                time.sleep(0.005)
        for t in threads:
            t.join(30)
        full = [s for s, v in results.items() if isinstance(v, MailboxQueueFull)]
        ok = [s for s, v in results.items() if v is None]
        assert len(full) + len(ok) == 6, results
        assert 3 <= len(full) <= 5
        assert store.metrics["mail_batch_queue_full"] == len(full)
        assert sorted(r["sequence"] for r in store.load_mail("r")[1]) == sorted(ok)
    finally:
        store.close()


def test_writer_start_failure_strands_nothing(tmp_path, monkeypatch):
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        real_start = threading.Thread.start
        state = {"fail": True}

        def start(self):
            if self.name == "backbone-mail-writer" and state["fail"]:
                state["fail"] = False
                raise RuntimeError("can't start new thread (simulated)")
            return real_start(self)
        monkeypatch.setattr(threading.Thread, "start", start)
        with pytest.raises(RuntimeError):
            _put(store, 1, 1)
        assert store._mail_queue.qsize() == 0
        assert store._mail_writer is None
        _put(store, 1, 2)
        assert [r["sequence"] for r in store.load_mail("r")[1]] == [2]
    finally:
        store.close()


def test_blob_restore_failure_fails_only_its_row(tmp_path, monkeypatch):
    """A failed pre-commit restore rolls back; healthy rows retry and commit."""
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "300")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        blobs = store.blobs
        original_put = blobs.put
        seen = {"bad": 0}

        def racy_put(payload, **kw):
            if payload == b"bad" and seen["bad"]:
                raise OSError(28, "No space left on device (simulated)")
            cid = original_put(payload, **kw)
            if payload == b"bad":
                seen["bad"] += 1
                if seen["bad"] == 1:
                    assert blobs.unlink(cid)
                else:
                    raise OSError(28, "No space left on device (simulated)")
            return cid
        blobs.put = racy_put
        results = {}

        def worker(seq):
            try:
                _put(store, 1, seq, payload=b"bad" if seq == 3 else b"ok%d" % seq)
                results[seq] = None
            except Exception as exc:  # noqa: BLE001
                results[seq] = exc
        threads = [threading.Thread(target=worker, args=(s,)) for s in range(1, 6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert isinstance(results[3], OSError)
        assert all(results[s] is None for s in (1, 2, 4, 5)), results
        assert store.count_mail(run_id="r", composer_id=1) == 4   # failed restore cannot commit a dangling row
        assert store.metrics["mail_blob_restore_failures"] >= 1
        assert store.metrics["mail_batch_failures"] == 1
        assert store.metrics["mail_batch_rows"] == 4
        assert store.metrics["mail_persisted"] == 4
    finally:
        store.close()


def test_writer_errors_are_private_per_caller(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "300")
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        def broken(rows):
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        store._mail_commit_rows_locked = broken
        errors = []

        def worker(seq):
            try:
                _put(store, 1, seq)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(s,)) for s in range(1, 5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert len(errors) == 4
        assert all(isinstance(e, sqlite3.ProgrammingError) for e in errors)
        assert len({id(e) for e in errors}) == 4
    finally:
        store.close()


class _FakeTap:
    def __init__(self):
        self.closed = False
        self.notified = []

    def notify_mail(self, run_id, composer_id, sequence, kind, cid, nbytes, payload):
        self.notified.append((sequence, self.closed))

    def close(self):
        self.closed = True


def test_close_drains_writer_before_sealing_the_tap(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "2000")
    store = BackboneStore(str(tmp_path / "index.db"))
    tap = _FakeTap()
    store.journal_tap = tap
    n = 5
    errors = []

    def worker(seq):
        try:
            _put(store, 1, seq)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(s,)) for s in range(1, n + 1)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 10
    while (
        store._mail_queue.qsize() > 0 or store._mail_writer is None
    ) and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.2)
    assert not tap.notified
    store.close()
    for t in threads:
        t.join(30)
    assert not errors
    assert tap.closed
    assert sorted(seq for seq, _ in tap.notified) == list(range(1, n + 1))
    assert all(closed is False for _, closed in tap.notified), tap.notified


def test_blob_restore_after_collect_race(tmp_path):
    store = BackboneStore(str(tmp_path / "index.db"))
    try:
        blobs = store.blobs
        original_put = blobs.put
        calls = {"n": 0}

        def racy_put(payload, **kw):
            cid = original_put(payload, **kw)
            calls["n"] += 1
            if calls["n"] == 1:
                # A cleanup collected the dedup-hit file between the
                # lockless put and the index commit.
                assert blobs.unlink(cid)
            return cid
        blobs.put = racy_put
        payload = b"racy-payload" * 100
        _put(store, 1, 1, payload=payload)
        assert calls["n"] == 2
        assert store.metrics["mail_blob_restored_after_race"] == 1
        rows = store.load_mail("r")[1]
        assert rows[0]["payload"] == payload
        assert blobs.has(store._mail_db.execute("SELECT cid FROM mailbox").fetchone()[0])
    finally:
        store.close()


def test_close_flushes_queued_rows_and_refuses_new_ones(tmp_path, monkeypatch):
    # A 2 s window keeps the writer holding an OPEN batch of every row
    # below when close() runs: close must flush it (the stop sentinel
    # lands behind the rows), not drop it or touch a closed connection.
    monkeypatch.setenv("MESH_BACKBONE_MAIL_BATCH_MS", "2000")
    path = str(tmp_path / "index.db")
    store = BackboneStore(path)
    results = {}
    n = 10

    def worker(seq):
        try:
            _put(store, 1, seq)
            results[seq] = None
        except Exception as exc:  # noqa: BLE001
            results[seq] = exc
    threads = [threading.Thread(target=worker, args=(s,)) for s in range(1, n + 1)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    deadline = time.monotonic() + 10
    while (
        store._mail_queue.qsize() > 0 or store._mail_writer is None
    ) and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.2)   # every worker is now parked on its event
    assert not results, "nothing may commit before the window closes"
    store.close()
    for t in threads:
        t.join(60)
    assert time.monotonic() - t0 < 1.9, "close must flush without waiting out the window"
    assert all(v is None for v in results.values()), results
    assert store._mail_writer is not None and not store._mail_writer.is_alive()
    with pytest.raises(RuntimeError):
        _put(store, 1, n + 1)
    reopened = BackboneStore(path)
    try:
        assert sorted(r["sequence"] for r in reopened.load_mail("r")[1]) == list(range(1, n + 1))
    finally:
        reopened.close()
    # Idempotent close.
    store.close()


def test_close_fails_rows_the_writer_never_drained(tmp_path):
    """Wedged writer: pending waiters fail with an error instead of hanging
    forever, and the db still closes."""
    store = BackboneStore(str(tmp_path / "index.db"))
    # No writer running yet; enqueue directly so close() must fail it.
    item = _MailWrite(("r", 1, 1, None, "k", b"h", "cid", 1, 0.0), b"p")
    store._mail_queue.put(item)
    store.close()
    assert item.done.is_set()
    assert isinstance(item.error, RuntimeError)
