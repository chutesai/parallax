"""The read-only pool's single-row read closes its cursor before the connection goes back to the pool.

A query that matches several rows leaves its statement open after `fetchone`; the statement of a pooled
connection then pins the WAL read mark until the cursor object is collected. On this interpreter the
cursor is collected the moment `fetchone` returns (reference counting), so the pinned mark itself was NOT
reproduced through the store's function; the second test shows the mechanism with the cursor held (what
any reference to it, a traceback or another interpreter's collector, does) and that a closed cursor frees
the mark. The first test is the one that fails before the fix: the cursor is never closed by the function.
"""
from __future__ import annotations

import sqlite3

from mesh.runtime.backbone.store import BackboneStore


class _SpyCursor:
    def __init__(self, cur, log):
        self._cur, self._log = cur, log

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def close(self):
        self._log.append("closed")
        return self._cur.close()


class _SpyConn:
    def __init__(self, conn, log):
        self._conn, self._log = conn, log

    def execute(self, *a, **kw):
        self._log.append("execute")
        return _SpyCursor(self._conn.execute(*a, **kw), self._log)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _store_with_rows(tmp_path):
    store = BackboneStore(str(tmp_path / "relay.db"))
    for v in (1, 2, 3):
        store.trunk_absolute_put("r" * 32, 0, version=v, digest=f"d{v}", cid=store.blobs.put(b"x" * 8 + bytes([v])),
                                 term=1, nbytes=9, now=float(v))
    return store


def test_the_single_row_read_closes_its_cursor_also_when_the_read_fails(tmp_path, monkeypatch):
    store = _store_with_rows(tmp_path)
    try:
        log: list[str] = []
        real = store._ro_acquire
        monkeypatch.setattr(store, "_ro_acquire", lambda *a, **kw: _SpyConn(real(*a, **kw), log))
        released = []
        monkeypatch.setattr(store, "_ro_release", lambda conn, discard=False: released.append((list(log), discard)))
        ok, row = store._ro_fetchone("SELECT version FROM trunk_absolutes WHERE run_id=? ORDER BY version", ("r" * 32,))
        assert ok and row[0] == 1
        # closed BEFORE the connection went back to the pool
        assert released == [(["execute", "closed"], False)], released

        class _Failing(_SpyCursor):
            def fetchone(self):
                raise sqlite3.OperationalError("disk I/O error")

        log.clear()
        released.clear()
        monkeypatch.setattr(_SpyConn, "execute", lambda self, *a, **kw: _Failing(self._conn.execute(*a, **kw), self._log))
        ok, row = store._ro_fetchone("SELECT version FROM trunk_absolutes WHERE run_id=?", ("r" * 32,))
        assert (ok, row) == (False, None) and released == [(["closed"], True)], released
    finally:
        monkeypatch.undo()
        store.close()


def test_the_mechanism_an_open_statement_of_a_reader_pins_the_wal_and_a_closed_one_does_not(tmp_path):
    path = str(tmp_path / "wal.db")
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE t (k INTEGER)")
    writer.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
    writer.commit()
    reader = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    held = reader.execute("SELECT k FROM t ORDER BY k")
    assert held.fetchone() == (0,)                       # several rows match: the statement stays open
    writer.execute("INSERT INTO t VALUES (100)")
    writer.commit()
    busy, _log, _ckpt = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    assert busy == 1                                     # the reader's mark holds the log
    held.close()
    busy, _log, _ckpt = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    assert busy == 0
    reader.close()
    writer.close()
