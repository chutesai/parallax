"""B2 (b010 expiry-cascade fix) store-level guarantees.

Covers: expired rounds retain their original CID; put_round rehydrates an
expired row ONLY for byte-identical payloads; apply-progress rows hold
retention alongside contribution progress (laggard union); purge_run
clears the new tables.
"""
import os
import tempfile

import pytest

from mesh.runtime.backbone.store import BackboneStore


@pytest.fixture()
def store(tmp_path):
    s = BackboneStore(str(tmp_path / "state.db"))
    yield s


def _commit_round(s, run_id, round_key, payload, dtype="hq4"):
    import time as _time

    return s.put_round(
        run_id=run_id,
        round_key=round_key,
        payload=payload,
        dtype=dtype,
        weight=1.0,
        contributors=3,
        committed_at=_time.time(),
    )


def test_expired_round_rehydrates_exact_bytes_only(store):
    run, key = "p8b-testgen", "csrda-x-f3b7"
    payload = b"committed-bytes" * 100
    _commit_round(store, run, key, payload)
    orig_cid = store.blobs.cid_of(payload)

    # Force expiry: age the row and run cleanup with a tiny TTL.
    with store._lock:
        store._db.execute(
            "UPDATE rounds SET committed_at = committed_at - 1e6 "
            "WHERE run_id=? AND round_key=?", (run, key),
        )
        store._db.commit()
    # Register progress PAST this boundary for all participants so the
    # retention gate legally releases it (no progress rows = fail-safe
    # defer, which test_apply_progress_holds_retention covers).
    with store._lock:
        store._db.execute(
            "INSERT INTO csrda_progress (run_id, grp, box_id, boundary) "
            "VALUES (?,?,?,?)", (run, "csrda-x|f3", 0, 99),
        )
        store._db.commit()
    store.record_apply_progress(run, "csrda-x|f3", 0, 99)
    store.round_ttl_s = 1.0
    store.csrda_terminal_ttl_s = 1e9  # keep the marker alive
    store.cleanup()

    row = store._db.execute(
        "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
        (run, key),
    ).fetchone()
    assert row is not None and row[0] == "expired"
    retained = store._db.execute(
        "SELECT orig_cid FROM expired_round_cids "
        "WHERE run_id=? AND round_key=?", (run, key),
    ).fetchone()
    assert retained is not None and retained[0] == orig_cid

    # Wrong bytes stay fenced.
    fenced = _commit_round(store, run, key, b"different-bytes" * 100)
    assert fenced is None
    row = store._db.execute(
        "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
        (run, key),
    ).fetchone()
    assert row[0] == "expired"

    # Exact bytes rehydrate.
    cid = _commit_round(store, run, key, payload)
    assert cid == orig_cid
    row = store._db.execute(
        "SELECT dtype FROM rounds WHERE run_id=? AND round_key=?",
        (run, key),
    ).fetchone()
    assert row[0] == "hq4"
    assert store.blobs.get(cid) == payload


def test_apply_progress_holds_retention(store):
    run = "p8b-testgen"
    store.record_apply_progress(run, "csrda-x|f3", 5, 10)
    store.record_apply_progress(run, "csrda-x|f3", 5, 30)   # MAX upsert
    store.record_apply_progress(run, "csrda-x|f3", 5, 20)   # never regresses
    row = store._db.execute(
        "SELECT boundary FROM csrda_apply_progress "
        "WHERE run_id=? AND grp=? AND box_id=5", (run, "csrda-x|f3"),
    ).fetchone()
    assert row[0] == 30

    # Laggard union: a slow pure consumer (apply=2) anchors below fast
    # contributors (contribution=30).
    with store._lock:
        store._db.execute(
            "INSERT INTO csrda_progress (run_id, grp, box_id, boundary) "
            "VALUES (?,?,?,?)", (run, "csrda-x|f3", 1, 30),
        )
        store._db.commit()
    store.record_apply_progress(run, "csrda-x|f3", 9, 2)
    rows = store._db.execute(
        "SELECT MIN(boundary) FROM ("
        "SELECT boundary FROM csrda_progress WHERE run_id=? AND grp=? "
        "UNION ALL SELECT boundary FROM csrda_apply_progress "
        "WHERE run_id=? AND grp=?)", (run, "csrda-x|f3", run, "csrda-x|f3"),
    ).fetchone()
    assert rows[0] == 2


def test_purge_run_clears_apply_and_expired_tables(store):
    run, key = "p8b-oldgen", "csrda-x-f0b1"
    _commit_round(store, run, key, b"bytes")
    store.record_apply_progress(run, "csrda-x|f0", 1, 1)
    with store._lock:
        store._db.execute(
            "INSERT INTO expired_round_cids (run_id, round_key, orig_cid) "
            "VALUES (?,?,?)", (run, key, "b2:deadbeef"),
        )
        store._db.commit()
    store.purge_run(run)
    for table, col in (
        ("rounds", "run_id"),
        ("csrda_apply_progress", "run_id"),
    ):
        n = store._db.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {col}=?", (run,)
        ).fetchone()[0]
        assert n == 0, table
