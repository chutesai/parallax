"""A0 passive journal tap (STATELESS_FLEET.md §7, review A0 review #1-#5,
#14, #15; review final B1/B2/B3).

The contract under test: producer notification is lock-free, fs-free,
log-free and bounded-time even against a wedged writer; the commit-site
notify fires strictly AFTER in-memory publication; mail payload bytes
are captured at the hook (copy-before-ACK for real) so an ACK can never
un-capture them; admission is the descriptor-COUNT bound only (B1) with
the byte ceiling guaranteed structurally — oversized payloads fall back
to writer-side cid fetch, MISS-on-race, counted distinctly; round
payloads are fetched by the cid captured at commit and validated
against declared length (a TTL empty-marker swap yields a reasoned
MISS, never a valid-looking DATA record); terminal/poison/expired
events are journaled AFTER their transaction commits — a commit that
raises journals nothing for the rolled-back row (B2); state fanout is
deduplicated writer-side; the tap demands a dedicated volume
(same-device only via explicit override); the watchdog degrades a
stalled writer to tee-off; ENOSPC on the tap volume drops and pages
without touching serving; segment names carry the source-relay
identity and a restarted tap SEALS crash tails (complete record prefix,
torn suffix discarded) and resumes segment sequences (B3); env-off
creates zero tap objects and zero threads; and close() is idempotent
and reached from BackboneStore.close().
"""

import errno
import json
import logging
import os
import sqlite3
import struct
import threading
import time

import numpy as np
import pytest

import mesh.runtime.backbone.journal_tap as journal_tap_module
from mesh.runtime.backbone.journal_tap import (
    RTYPE_CATALOG,
    RTYPE_DATA,
    RTYPE_MISS,
    RTYPE_TERMINAL,
    RTYPE_TREE_RESULT,
    JournalTap,
    encode_record,
    maybe_create,
    parse_segment_name,
    parse_tree_round_key,
    read_segment,
    tap_segments,
)
from mesh.runtime.backbone.store import BackboneStore, BlobStore


def _wait_for(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _serving_paths(tmp_path):
    serving = tmp_path / "serving"
    serving.mkdir(exist_ok=True)
    return str(serving / "index.sqlite"), str(serving / "blobs")


def _tap(tmp_path, **kwargs):
    db_path, blob_root = _serving_paths(tmp_path)
    kwargs.setdefault("tick_s", 0.02)
    kwargs.setdefault("watchdog_tick_s", 0.05)
    kwargs.setdefault("stats_interval_s", 3600.0)
    kwargs.setdefault("catalog_interval_s", 3600.0)
    kwargs.setdefault("allow_same_dev", True)
    kwargs.setdefault("relay_id", "relayA")
    return JournalTap(str(tmp_path / "tapvol"), db_path, blob_root, **kwargs)


def _tap_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MESH_JOURNAL_TAP", "1")
    monkeypatch.setenv("MESH_JOURNAL_TAP_DIR", str(tmp_path / "tapvol"))
    monkeypatch.setenv("MESH_JOURNAL_TAP_ALLOW_SAME_DEV", "1")
    monkeypatch.setenv("MESH_JOURNAL_TAP_RELAY_ID", "relayA")


def _all_records(tap_dir):
    out = []
    for path in tap_segments(tap_dir):
        out.extend(read_segment(path))
    return out


def _cid(payload: bytes) -> str:
    return BlobStore.cid_of(payload)


def _wedge_writer(monkeypatch, tap):
    """Stick the writer thread inside its record processing, simulating
    a SIGSTOP/hung-mount wedge. Returns the release event."""
    stall = threading.Event()

    def wedged(_desc):
        stall.wait(30.0)

    monkeypatch.setattr(tap, "_write_one", wedged)
    return stall


class _CommitBomb:
    """Proxy for the store's sqlite connection whose commit() raises --
    the B2 crash/rollback simulation: the process dies (or the fs
    fails) exactly at the transaction boundary, so every statement
    since the last commit rolls back."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def commit(self):
        raise sqlite3.OperationalError("simulated commit crash (B2)")

    # The store's writer scopes use ``with self._db:`` (commit on success,
    # rollback on error); route the success path through the bomb too.
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self._real.rollback()
        return False


# --------------------------------------------------------- volume refusal --


def test_refuses_serving_store_dirs(tmp_path):
    db_path, blob_root = _serving_paths(tmp_path)
    os.makedirs(blob_root, exist_ok=True)
    for bad in (
        os.path.dirname(db_path),               # the SQLite directory
        blob_root,                              # the blob root
        os.path.join(blob_root, "nested"),      # inside the blob root
        str(tmp_path),                          # serving nested inside tap
    ):
        with pytest.raises(ValueError):
            JournalTap(bad, db_path, blob_root, allow_same_dev=True)
    assert not os.path.exists(str(tmp_path / "tapvol"))


def test_refuses_same_device_without_override(monkeypatch, tmp_path):
    """review A0 #3a: a sibling directory on the SAME filesystem must be
    refused -- journal ENOSPC on the serving device is the coupling the
    volume check exists to prevent. Tests opt in explicitly."""
    monkeypatch.delenv("MESH_JOURNAL_TAP_ALLOW_SAME_DEV", raising=False)
    db_path, blob_root = _serving_paths(tmp_path)
    with pytest.raises(ValueError, match="st_dev"):
        JournalTap(str(tmp_path / "tapvol"), db_path, blob_root)
    assert not os.path.exists(str(tmp_path / "tapvol"))
    # And the env override admits it.
    tap = JournalTap(
        str(tmp_path / "tapvol"), db_path, blob_root, allow_same_dev=True
    )
    tap.close()


def test_maybe_create_never_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("MESH_JOURNAL_TAP", raising=False)
    monkeypatch.delenv("MESH_JOURNAL_TAP_ALLOW_SAME_DEV", raising=False)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        monkeypatch.delenv("MESH_JOURNAL_TAP_DIR", raising=False)
        assert maybe_create(store) is None
        # Misconfigured onto the serving volume: refused, logged, None.
        monkeypatch.setenv("MESH_JOURNAL_TAP_DIR", store.blobs.root)
        assert maybe_create(store) is None
        # Same-device sibling without the override: refused, None.
        monkeypatch.setenv("MESH_JOURNAL_TAP_DIR", str(tmp_path / "tapvol"))
        assert maybe_create(store) is None
    finally:
        store.close()


# ------------------------------------------------------------ env gating --


def test_hooks_are_noops_with_env_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("MESH_JOURNAL_TAP", raising=False)
    monkeypatch.setenv("MESH_JOURNAL_TAP_DIR", str(tmp_path / "tapvol"))
    before_instances = JournalTap.created_instances
    before_threads = {t.ident for t in threading.enumerate()}
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        assert store.journal_tap is None
        # Env-off spawns ZERO new threads (review A0 #14).
        started = [
            t for t in threading.enumerate()
            if t.ident not in before_threads
        ]
        assert started == []
        store.put_mail(
            run_id="r1", composer_id=1, sequence=1, idem_key="i",
            kind="state", header=b"h", payload=b"p" * 64,
            stored_at=time.time(),
        )
        stored = store.put_round(
            run_id="r1", round_key="csrda-t-f0b1", dtype="hq4",
            payload=b"w" * 64, weight=1.0, contributors=1,
            committed_at=time.time(),
        )
        assert stored == b"w" * 64
        assert store.put_tombstone(
            run_id="r1", round_key="csrda-t-f0b2",
            fenced_at=time.time(), reason="empty",
        )
    finally:
        store.close()
    assert JournalTap.created_instances == before_instances
    assert not os.path.exists(str(tmp_path / "tapvol"))


def test_env_gate_creates_tap_and_mail_record_lands(monkeypatch, tmp_path):
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        payload = b"expert-state-mail" * 64
        store.put_mail(
            run_id="r1", composer_id=3, sequence=7, idem_key="i",
            kind="state", header=b"h", payload=payload,
            stored_at=time.time(),
        )
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
        # Per-lane/per-kind byte histogram (review A0 #5d).
        assert (
            tap.counters_snapshot()["mail"].get("bytes.state", 0)
            >= len(payload)
        )
        tap.close()
        records = _all_records(tap.tap_dir)
        assert len(records) == 1
        rtype, header, got = records[0]
        assert rtype == RTYPE_DATA
        assert got == payload
        assert header["lane"] == "mail"
        assert header["key"] == "c3s7"
        assert header["kind"] == "state"
        assert header["cid"] == _cid(payload)
        assert header["declared_nbytes"] == len(payload)
    finally:
        store.close()


# --------------------------------------------- commit-path hook placement --


def test_server_commit_notifies_after_publication(monkeypatch, tmp_path):
    """review A0 #2: the csrda commit-site notify fires strictly AFTER
    the winner's in-memory publication (rnd.committed + ready.set()),
    as the LAST action of the success path -- and carries the
    authoritative cid captured by put_round (review A0 #4b), through the
    REAL BackboneServicer commit function."""
    from mesh.runtime.backbone.aggregate import Accumulator
    from mesh.runtime.backbone.server import (
        BackboneConfig,
        BackboneServicer,
        Member,
        Round,
    )

    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    svc = BackboneServicer(
        BackboneConfig(
            region="solo", self_endpoint="127.0.0.1:1", peers=(),
            store_path=db_path,
        )
    )
    try:
        tap = svc.store.journal_tap
        assert tap is not None
        state = svc._run("run")
        state.members[7] = Member(
            composer_id=7, node_id=0, weight=1.0, region="solo",
            last_seen=time.monotonic(), live=True,
        )
        state.node_count = 1
        state.world_size = 1
        acc = Accumulator.empty(8)
        acc.add(np.ones(8, dtype=np.float32), weight=1.0, composer_id=7)
        now = time.monotonic()
        rnd = Round(
            round_key="csrda-testgen-f0b1", numel=8, dtype="f32",
            created_at=now, deadline=now + 60.0, local=acc, merge="mean",
        )
        state.rounds[rnd.round_key] = rnd

        seen = {}
        orig = tap.notify_round

        def spy(run_id, round_key, nbytes, cid=None, **identity):
            seen["published"] = (
                rnd.committed is not None and rnd.ready.is_set()
            )
            seen["cid"] = cid
            seen["nbytes"] = nbytes
            return orig(run_id, round_key, nbytes, cid, **identity)

        monkeypatch.setattr(tap, "notify_round", spy)
        assert svc._try_commit(state, rnd) is True
        assert seen["published"] is True, (
            "tap notified BEFORE the in-memory publication"
        )
        assert rnd.committed is not None
        assert seen["cid"] == _cid(rnd.committed)
        assert seen["nbytes"] == len(rnd.committed)
        assert _wait_for(
            lambda: tap.counters_snapshot().get("csrda", {}).get("written", 0)
            >= 1
        )
        committed = rnd.committed
        tap_dir = tap.tap_dir
    finally:
        svc.shutdown()  # closes the store, which drains + seals the tap
    records = [
        r for r in _all_records(tap_dir) if r[1].get("lane") == "csrda"
    ]
    assert len(records) == 1
    rtype, header, got = records[0]
    assert rtype == RTYPE_DATA
    assert got == committed
    assert header["cid"] == _cid(committed)


# ----------------------------------------------------- producer latency --


@pytest.mark.parametrize("disable_file_present", [False, True])
def test_notify_latency_bounded_with_wedged_writer(
    monkeypatch, tmp_path, disable_file_present
):
    """review A0 #1: 10k notifies against a WEDGED writer average under
    1 ms each, with the disable FILE present or absent -- producers
    never stat the file, never take a lock, never log."""
    tap = _tap(tmp_path, stall_s=999.0)
    try:
        stall = _wedge_writer(monkeypatch, tap)
        payload = b"x" * 100
        cid = _cid(payload)
        # Stick the writer inside the wedge.
        tap.notify_mail("r1", 1, 999999, "state", cid, len(payload), payload)
        if disable_file_present:
            with open(tap.disable_path, "w") as handle:
                handle.write("halt")
        count = 10_000
        started = time.perf_counter()
        for sequence in range(count):
            tap.notify_mail(
                "r1", 1, sequence, "state", cid, len(payload), payload
            )
        elapsed = time.perf_counter() - started
        assert elapsed / count < 0.001, (
            f"mean notify latency {elapsed / count * 1e6:.1f}us "
            f"(total {elapsed:.3f}s for {count})"
        )
        stall.set()
    finally:
        stall.set()
        tap.close(timeout=1.0)


def test_count_overflow_evicts_oldest_without_blocking(
    monkeypatch, tmp_path
):
    """review final B1: the HARD admission bound is descriptor COUNT
    (the deque maxlen -- wait-free, exact under the GIL). Overflow
    evicts the OLDEST descriptor with a counter bump -- fast, no
    exception, no lock -- and the watchdog (never the producer) pages
    about it."""
    tap = _tap(tmp_path, queue_descs=2, stall_s=999.0)
    try:
        stall = _wedge_writer(monkeypatch, tap)
        payload = b"p" * 64
        started = time.monotonic()
        for sequence in range(9):
            # Nine DISTINCT artifacts (A5 dedups a repeated state cid at
            # notify time; this test is about queue admission).
            cid = _cid(payload + str(sequence).encode())
            tap.notify_mail("r1", 1, sequence, "state", cid, 64, payload)
        elapsed = time.monotonic() - started
        assert elapsed < 0.5
        assert len(tap._queue) <= 2, "deque maxlen is THE hard bound"
        counters = tap.counters_snapshot().get("mail", {})
        assert counters.get("enqueued", 0) == 9
        # 9 notifies against maxlen=2 with at most one descriptor
        # wedged inside the writer: at least 5 evictions.
        assert counters.get("evicted", 0) >= 5
        assert _wait_for(lambda: tap.paged)
        stall.set()
    finally:
        stall.set()
        tap.close(timeout=1.0)


def test_multi_mib_mail_payload_survives_ack(monkeypatch, tmp_path):
    """A0 flip item 3b: an ORDINARY multi-MiB expert state mail rides
    INLINE under the mail lane's byte budget (default 32 MiB cap /
    512 MiB budget), so copy-before-ACK holds for it: an ACK deleting
    the blob before the writer runs still yields a DATA record with the
    exact bytes. The old 64 KiB structural cap sent every such frame to
    writer cid fetch, where the ACK race produced a MISS the old test
    BLESSED as acceptable coverage loss."""
    db_path, blob_root = _serving_paths(tmp_path)
    blobs = BlobStore(blob_root)
    tap = _tap(tmp_path, stall_s=999.0)  # env-default mail caps
    try:
        gate = threading.Event()
        real_write_one = tap._write_one

        def gated_write_one(desc):
            gate.wait(10.0)
            return real_write_one(desc)

        monkeypatch.setattr(tap, "_write_one", gated_write_one)
        frame = b"E" * (4 * 1024 * 1024)  # an ordinary expert state frame
        cid = blobs.put(frame)
        tap.notify_mail("r1", 1, 0, "state", cid, len(frame), frame)
        # Inline, never the cid-fallback lane.
        counters = tap.counters_snapshot()["mail"]
        assert counters.get("oversize_cid_fallback", 0) == 0
        assert counters.get("budget_dropped", 0) == 0
        # The ACK wins the race and collects the blob -- too late.
        blobs.unlink(cid)
        gate.set()
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
        tap.close()
        records = _all_records(tap.tap_dir)
        assert len(records) == 1
        rtype, header, got = records[0]
        assert rtype == RTYPE_DATA, (
            "a 4 MiB expert frame acked immediately must journal as DATA"
        )
        assert got == frame
        assert "miss" not in header
    finally:
        gate.set()
        tap.close(timeout=1.0)


def test_over_cap_payload_falls_back_to_cid_fetch(monkeypatch, tmp_path):
    """Item 3b residual: only a payload above the MAIL cap
    (mail_max_bytes) rides cid-only -- the writer fetches by cid
    (exactly the old mail path). Blob present -> DATA with the exact
    bytes; blob ACK-deleted before the writer runs -> honest MISS (the
    counted race). Both count as oversize_cid_fallback."""
    db_path, blob_root = _serving_paths(tmp_path)
    blobs = BlobStore(blob_root)
    tap = _tap(tmp_path, mail_max_bytes=1024, stall_s=999.0)
    try:
        gate = threading.Event()
        real_write_one = tap._write_one

        def gated_write_one(desc):
            gate.wait(10.0)
            return real_write_one(desc)

        monkeypatch.setattr(tap, "_write_one", gated_write_one)
        big_kept = b"K" * 4096
        big_raced = b"R" * 4096
        cid_kept = blobs.put(big_kept)
        cid_raced = blobs.put(big_raced)
        small = b"s" * 512
        tap.notify_mail("r1", 1, 0, "state", cid_kept, 4096, big_kept)
        tap.notify_mail("r1", 1, 1, "state", cid_raced, 4096, big_raced)
        tap.notify_mail("r1", 1, 2, "state", blobs.put(small), 512, small)
        # No queued descriptor pins an over-cap payload.
        assert all(
            d.payload is None or len(d.payload) <= 1024
            for d in list(tap._queue)
        )
        assert (
            tap.counters_snapshot()["mail"].get("oversize_cid_fallback", 0)
            == 2
        )
        blobs.unlink(cid_raced)  # the ACK wins the race for this one
        gate.set()
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 3
        )
        tap.close()
        by_key = {r[1]["key"]: r for r in _all_records(tap.tap_dir)}
        assert by_key["c1s0"][0] == RTYPE_DATA
        assert by_key["c1s0"][2] == big_kept
        assert by_key["c1s1"][0] == RTYPE_MISS
        assert by_key["c1s1"][1]["miss"] == "blob-missing"
        assert by_key["c1s2"][0] == RTYPE_DATA
        assert by_key["c1s2"][2] == small
    finally:
        gate.set()
        tap.close(timeout=1.0)


def test_mail_budget_overflow_drops_explicitly(monkeypatch, tmp_path):
    """Item 3b: mail admission past the pinned-byte budget is an
    EXPLICIT drop with its own counter (and a page) -- never converted
    into a deferred cid fetch whose MISS would masquerade as coverage.
    Once the writer drains and releases the budget, admission resumes."""
    db_path, blob_root = _serving_paths(tmp_path)
    blobs = BlobStore(blob_root)
    tap = _tap(tmp_path, mail_budget_bytes=2048, stall_s=999.0)
    try:
        gate = threading.Event()
        real_write_one = tap._write_one

        def gated_write_one(desc):
            gate.wait(10.0)
            return real_write_one(desc)

        monkeypatch.setattr(tap, "_write_one", gated_write_one)
        payloads = [bytes([65 + i]) * 1000 for i in range(4)]
        cids = [blobs.put(p) for p in payloads]
        tap.notify_mail("r1", 1, 0, "state", cids[0], 1000, payloads[0])
        tap.notify_mail("r1", 1, 1, "state", cids[1], 1000, payloads[1])
        # 3rd would pin 3000 > 2048: dropped loudly, never queued.
        tap.notify_mail("r1", 1, 2, "state", cids[2], 1000, payloads[2])
        counters = tap.counters_snapshot()["mail"]
        assert counters.get("enqueued", 0) == 2
        assert counters.get("budget_dropped", 0) == 1
        assert counters.get("oversize_cid_fallback", 0) == 0
        assert _wait_for(lambda: tap.paged), "budget drops must page"
        gate.set()
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 2
        )
        # Budget released by the writer: admission resumes.
        tap.notify_mail("r1", 1, 3, "state", cids[3], 1000, payloads[3])
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 3
        )
        tap.close()
        by_key = {r[1]["key"]: r for r in _all_records(tap.tap_dir)}
        assert sorted(by_key) == ["c1s0", "c1s1", "c1s3"]
        assert all(r[0] == RTYPE_DATA for r in by_key.values())
        # The dropped mail left NO record of any kind -- especially not
        # a MISS masquerading as attempted coverage.
        assert not any(r[0] == RTYPE_MISS for r in _all_records(tap.tap_dir))
    finally:
        gate.set()
        tap.close(timeout=1.0)


def test_structural_ceiling_bounds_pinned_payload_bytes(
    monkeypatch, tmp_path
):
    """review final B1: N max-size payloads can never pin more than
    queue_descs x max_desc_bytes of payload memory -- the ceiling is
    STRUCTURAL (count bound x inline cap), never a racy byte-counter
    comparison."""
    tap = _tap(tmp_path, queue_descs=8, max_desc_bytes=1024, stall_s=999.0)
    try:
        stall = _wedge_writer(monkeypatch, tap)
        assert tap.structural_ceiling_bytes == 8 * 1024
        payload = b"m" * 1024  # exactly at the cap: rides inline
        cid = _cid(payload)
        for sequence in range(33):
            tap.notify_mail(
                "r1", 1, sequence, "state", cid, len(payload), payload
            )
        snapshot = list(tap._queue)
        assert len(snapshot) <= 8
        pinned = sum(len(d.payload) for d in snapshot if d.payload)
        assert pinned <= tap.structural_ceiling_bytes
        # At-cap payloads ride inline: the fallback is for OVER-cap only.
        assert (
            tap.counters_snapshot()["mail"].get("oversize_cid_fallback", 0)
            == 0
        )
        stall.set()
    finally:
        stall.set()
        tap.close(timeout=1.0)


def test_admission_never_blocks_under_concurrent_producers(
    monkeypatch, tmp_path
):
    """review final B1: concurrent producers against a WEDGED writer stay
    wait-free -- bounded per-notify latency, no exceptions, and both the
    count bound and the structural byte ceiling hold at the end."""
    tap = _tap(tmp_path, queue_descs=64, max_desc_bytes=1024, stall_s=999.0)
    try:
        stall = _wedge_writer(monkeypatch, tap)
        payload = b"c" * 1024
        cid = _cid(payload)
        tap.notify_mail("r1", 9, 0, "state", cid, 1024, payload)  # wedges
        per_thread = 2000
        elapsed = [0.0] * 4

        def produce(idx):
            started = time.perf_counter()
            for sequence in range(per_thread):
                tap.notify_mail(
                    "r1", idx, sequence, "state", cid, 1024, payload
                )
            elapsed[idx] = time.perf_counter() - started

        threads = [
            threading.Thread(target=produce, args=(idx,)) for idx in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30.0)
        assert not any(thread.is_alive() for thread in threads)
        for idx in range(4):
            assert elapsed[idx] / per_thread < 0.001, (
                f"producer {idx} mean notify latency "
                f"{elapsed[idx] / per_thread * 1e6:.1f}us"
            )
        assert len(tap._queue) <= 64
        pinned = sum(len(d.payload) for d in list(tap._queue) if d.payload)
        assert pinned <= tap.structural_ceiling_bytes
        stall.set()
    finally:
        stall.set()
        tap.close(timeout=1.0)


# ------------------------------------------------------------ kill switch --


def test_kill_switch_polled_by_writer_not_producers(tmp_path):
    """review A0 #1a: the disable FILE is polled by the WRITER, which
    flips the in-memory flag producers read. Removing the file
    re-enables without a restart."""
    tap = _tap(tmp_path, disable_poll_s=0.05)
    try:
        with open(tap.disable_path, "w") as handle:
            handle.write("halt")
        assert _wait_for(lambda: tap._disabled)
        payload = b"k" * 32
        for sequence in range(3):
            tap.notify_mail(
                "r1", 1, sequence, "state", _cid(payload), 32, payload
            )
        counters = tap.counters_snapshot().get("mail", {})
        assert counters.get("disabled", 0) == 3
        assert counters.get("enqueued", 0) == 0
        assert not tap_segments(tap.tap_dir), (
            "kill switch must keep the writer untouched"
        )
        os.unlink(tap.disable_path)
        assert _wait_for(lambda: not tap._disabled)
        tap.notify_mail("r1", 1, 99, "state", _cid(payload), 32, payload)
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
    finally:
        tap.close()


def test_watchdog_degrades_stalled_writer_to_tee_off(monkeypatch, tmp_path):
    """review A0 #3b: a wedged writer (hung mount analogue) flips the
    kill flag via the watchdog -- queue growth stops, producers keep
    sub-millisecond no-op behavior, and recovery clears the flag."""
    tap = _tap(tmp_path, stall_s=0.2, watchdog_tick_s=0.05)
    try:
        stall = _wedge_writer(monkeypatch, tap)
        payload = b"w" * 16
        tap.notify_mail("r1", 1, 0, "state", _cid(payload), 16, payload)
        assert _wait_for(lambda: tap._stalled, timeout=5.0)
        assert tap.paged is True
        tap.notify_mail("r1", 1, 1, "state", _cid(payload), 16, payload)
        assert tap.counters_snapshot()["mail"].get("disabled", 0) >= 1
        stall.set()
        assert _wait_for(lambda: not tap._stalled, timeout=5.0)
    finally:
        stall.set()
        tap.close(timeout=1.0)


# ------------------------------------------------------ capture correctness --


def test_ack_after_insert_still_yields_data_record(monkeypatch, tmp_path):
    """review A0 #4a: copy-before-ACK for REAL. The payload bytes ride
    the descriptor from the put_mail hook, so an ACK that deletes the
    blob before the writer runs yields a DATA record, not a MISS."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        gate = threading.Event()
        real_write_one = tap._write_one

        def gated_write_one(desc):
            gate.wait(10.0)
            return real_write_one(desc)

        monkeypatch.setattr(tap, "_write_one", gated_write_one)
        payload = b"p" * 256
        store.put_mail(
            run_id="r1", composer_id=3, sequence=7, idem_key="i",
            kind="state", header=b"h", payload=payload,
            stored_at=time.time(),
        )
        # The ACK lands (and collects the blob) before the writer runs.
        assert store.ack_mail(run_id="r1", composer_id=3, through=7) == 1
        store.drain_blob_collection()
        assert not store.blobs.has(_cid(payload))
        gate.set()
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
        tap.close()
        records = _all_records(tap.tap_dir)
        assert len(records) == 1
        rtype, header, got = records[0]
        assert rtype == RTYPE_DATA, "ack-after-insert must not cost coverage"
        assert got == payload
        assert "miss" not in header
    finally:
        store.close()


def test_round_fetch_validates_cid_and_length(tmp_path):
    """review A0 #4b: a vanished blob is a reasoned MISS; a swapped/
    truncated payload (the TTL empty-marker swap) fails the declared-
    length validation -- never a valid-looking DATA record."""
    db_path, blob_root = _serving_paths(tmp_path)
    blobs = BlobStore(blob_root)
    tap = _tap(tmp_path)
    try:
        gone = blobs.put(b"x" * 2048)
        blobs.unlink(gone)
        tap.notify_round("run", "csrda-t-f0b1", 2048, gone)
        empty = blobs.put(b"")  # the TTL sweep's marker blob
        tap.notify_round("run", "csrda-t-f0b2", 2048, empty)
        tap.notify_round("run", "csrda-t-f0b3", 2048, None)  # no cid at all
        assert _wait_for(
            lambda: tap.counters_snapshot().get("csrda", {}).get("missed", 0)
            >= 3
        )
        tap.close()
        records = _all_records(tap.tap_dir)
        by_key = {r[1]["key"]: r for r in records}
        assert by_key["csrda-t-f0b1"][0] == RTYPE_MISS
        assert by_key["csrda-t-f0b1"][1]["miss"] == "blob-missing"
        assert by_key["csrda-t-f0b2"][0] == RTYPE_MISS
        assert by_key["csrda-t-f0b2"][1]["miss"] == "length-mismatch"
        assert by_key["csrda-t-f0b3"][0] == RTYPE_MISS
        assert by_key["csrda-t-f0b3"][1]["miss"] == "cid-missing"
        assert all(r[2] == b"" for r in records)
    finally:
        tap.close()


# ------------------------------------------------- lane coverage + dedup --


def test_terminal_poison_expired_events_are_journaled(monkeypatch, tmp_path):
    """review A0 #5a: tombstone (server fence sites via put_tombstone),
    poison (server _poison_csrda_round), and TTL expiry (store cleanup
    marker conversion) each land a typed TERMINAL record."""
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    svc = BackboneServicer(
        BackboneConfig(
            region="solo", self_endpoint="127.0.0.1:1", peers=(),
            store_path=db_path,
        )
    )
    try:
        store = svc.store
        tap = store.journal_tap
        assert tap is not None
        # terminal: the durable fence every server tombstone site uses.
        assert store.put_tombstone(
            run_id="run", round_key="csrda-t-f0b1",
            fenced_at=time.time(), reason="empty",
        )
        # poison: the server's typed-fatal terminal row.
        svc._poison_csrda_round("run", "csrda-t-f0b2", "result encode failed")
        # expired: TTL marker conversion in cleanup (contributors=0 rows
        # skip the min-anchor retention gate).
        store.put_round(
            run_id="run", round_key="csrda-t-f0b3", dtype="hq4",
            payload=b"z" * 64, weight=0.0, contributors=0,
            committed_at=time.time() - store.round_ttl_s - 10.0,
        )
        store.cleanup()
        assert _wait_for(
            lambda: sum(
                v
                for name, v in tap.counters_snapshot()
                .get("csrda", {}).items()
                if name.startswith("terminal.")
            )
            >= 3
        )
        tap_dir = tap.tap_dir
    finally:
        svc.shutdown()
    terminals = {
        r[1]["key"]: r[1]
        for r in _all_records(tap_dir)
        if r[0] == RTYPE_TERMINAL
    }
    assert terminals["csrda-t-f0b1"]["kind"] == "terminal"
    assert terminals["csrda-t-f0b1"]["reason"] == "empty"
    assert terminals["csrda-t-f0b2"]["kind"] == "poison"
    assert "encode" in terminals["csrda-t-f0b2"]["reason"]
    assert terminals["csrda-t-f0b3"]["kind"] == "expired"
    assert terminals["csrda-t-f0b3"]["reason"] == "ttl"


# ------------------------------------------------ tree lane (Track B) --


def test_parse_tree_round_key_classifier():
    """The ONE classifier for tree-plane round keys (px/tree_plane.py:637
    ``{name}{ns}-f{F}r{R}``): v2 launch namespaces, legacy dashed
    namespaces, namespace-less dev keys; never csrda / gdn2c gathers /
    QB rounds."""
    assert parse_tree_round_key("router-51eb20260901b018-f0r173") == {
        "plane": "router", "ns": "51eb20260901b018", "fragment": 0,
        "round": 173,
    }
    assert parse_tree_round_key("norms_residual-g384-51eb2026-f2r1") == {
        "plane": "norms_residual", "ns": "g384-51eb2026", "fragment": 2,
        "round": 1,
    }
    assert parse_tree_round_key("msa_indexer-f0r9") == {
        "plane": "msa_indexer", "ns": "", "fragment": 0, "round": 9,
    }
    for other in (
        "csrda-51eb20260901b018-f0b31",   # csrda boundary key (b, not r)
        "rda-gather-gdn2c-51eb-r7",        # gdn2c gather
        "rda-gather-r7",
        "qb_targets-51eb-r3",              # QB plane: no -f component
        "router-51eb-f0b1",
        "router-f0r",
        "router",
        "",
        None,
    ):
        assert parse_tree_round_key(other) is None, other


def test_tree_result_journaled_after_publication_with_identity(
    monkeypatch, tmp_path
):
    """Track B capture: a tree-plane ``mean`` round committed through the
    REAL BackboneServicer._try_commit lands as an RTYPE_TREE_RESULT record
    on lane "tree" -- notified strictly AFTER in-memory publication, its
    payload the exact committed bytes, its header the apply identity
    (plane / ns / fragment / round / relay dtype / weight / contributors)
    -- and a tree key's tombstone lands as a lane-"tree" TERMINAL with
    the same parsed identity."""
    from mesh.runtime.backbone.aggregate import Accumulator, decode_payload
    from mesh.runtime.backbone.server import (
        BackboneConfig,
        BackboneServicer,
        Member,
        Round,
    )

    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    svc = BackboneServicer(
        BackboneConfig(
            region="solo", self_endpoint="127.0.0.1:1", peers=(),
            store_path=db_path,
        )
    )
    key = "router-51eb20260901b018-f0r173"
    try:
        tap = svc.store.journal_tap
        assert tap is not None
        state = svc._run("p8b-51eb20260901b018")
        state.members[7] = Member(
            composer_id=7, node_id=0, weight=8.0, region="solo",
            last_seen=time.monotonic(), live=True,
        )
        state.node_count = 1
        state.world_size = 1
        acc = Accumulator.empty(16)
        acc.add(
            np.linspace(-1.0, 1.0, 16, dtype=np.float32),
            weight=8.0, composer_id=7,
        )
        now = time.monotonic()
        rnd = Round(
            round_key=key, numel=16, dtype="bf16",
            created_at=now, deadline=now + 60.0, local=acc, merge="mean",
        )
        state.rounds[key] = rnd

        seen = {}
        orig = tap.notify_round

        def spy(run_id, round_key, nbytes, cid=None, **identity):
            seen["published"] = rnd.committed is not None and rnd.ready.is_set()
            seen["identity"] = dict(identity)
            return orig(run_id, round_key, nbytes, cid, **identity)

        monkeypatch.setattr(tap, "notify_round", spy)
        assert svc._try_commit(state, rnd) is True
        assert seen["published"] is True
        assert seen["identity"] == {
            "dtype": "bf16", "weight": 8.0, "contributors": 1,
        }
        # The journaled metadata is the DURABLE row's (Review Track B r1),
        # read from the same locked SELECT as the cid.
        row = svc.store.load_round(run_id="p8b-51eb20260901b018", round_key=key)
        assert (row["dtype"], float(row["weight"]), int(row["contributors"])) == (
            "bf16", 8.0, 1,
        )
        committed = rnd.committed
        # bf16 wire: 16 elements x 2 bytes, decoding to the weighted mean.
        assert len(committed) == 32
        assert np.allclose(
            decode_payload(committed, "bf16"),
            np.linspace(-1.0, 1.0, 16, dtype=np.float32), atol=1e-2,
        )
        # The REAL chain end to end for the durable-winner rule (Review
        # Track B r2): a second, equal-bytes commit of the same key --
        # two composers at weight 2 whose mean is identical -- goes
        # _try_commit -> put_round(meta_out) -> notify_round -> writer,
        # and the journaled header must carry the FIRST row's metadata.
        acc2 = Accumulator.empty(16)
        acc2.add(np.linspace(-1.0, 1.0, 16, dtype=np.float32), weight=2.0,
                 composer_id=7)
        acc2.add(np.linspace(-1.0, 1.0, 16, dtype=np.float32), weight=2.0,
                 composer_id=8)
        rnd2 = Round(
            round_key=key, numel=16, dtype="bf16",
            created_at=now, deadline=now + 60.0, local=acc2, merge="mean",
        )
        state.rounds[key] = rnd2
        assert svc._try_commit(state, rnd2) is True
        assert rnd2.committed == rnd.committed
        # In-memory serving metadata is the recomputation's (unchanged
        # serving behavior); the journal identity is the durable row's.
        assert (rnd2.committed_weight, rnd2.committed_contributors) == (4.0, 2)
        assert seen["identity"] == {
            "dtype": "bf16", "weight": 8.0, "contributors": 1,
        }
        # A tree key's fence: the tombstone site funnels to the tap with
        # the parsed identity on lane "tree".
        assert svc.store.put_tombstone(
            run_id="p8b-51eb20260901b018",
            round_key="router-51eb20260901b018-f0r174",
            fenced_at=time.time(), reason="never_born",
        )
        assert _wait_for(
            lambda: tap.counters_snapshot().get("tree", {}).get("written", 0)
            >= 3
        )
        tap_dir = tap.tap_dir
    finally:
        svc.shutdown()
    segments = [
        parse_segment_name(p) for p in tap_segments(tap_dir, include_open=False)
    ]
    assert {s["lane"] for s in segments} == {"tree"}
    records = _all_records(tap_dir)
    results = [r for r in records if r[0] == RTYPE_TREE_RESULT]
    assert len(results) == 2
    # Both journaled records (first commit, equal-bytes re-commit) carry
    # the durable row's identity, so a replayer dedups them as one.
    assert results[1][2] == results[0][2]
    assert (results[1][1]["weight"], results[1][1]["contributors"]) == (8.0, 1)
    _rtype, header, payload = results[0]
    assert payload == committed
    assert header["lane"] == "tree"
    assert header["run"] == "p8b-51eb20260901b018"
    assert header["key"] == key
    assert header["cid"] == _cid(committed)
    assert header["declared_nbytes"] == len(committed)
    assert (header["plane"], header["ns"], header["fragment"], header["round"]) == (
        "router", "51eb20260901b018", 0, 173,
    )
    assert header["kind"] == "committed"
    assert header["dtype"] == "bf16"
    assert header["weight"] == 8.0
    assert header["contributors"] == 1
    # No lane-"round" DATA shadow of the same commit.
    assert not [r for r in records if r[0] == RTYPE_DATA]
    terminals = [r for r in records if r[0] == RTYPE_TERMINAL]
    assert len(terminals) == 1
    theader = terminals[0][1]
    assert theader["lane"] == "tree"
    assert theader["kind"] == "terminal"
    assert theader["reason"] == "never_born"
    assert (theader["plane"], theader["fragment"], theader["round"]) == (
        "router", 0, 174,
    )


def test_put_round_meta_out_reports_durable_winner(monkeypatch, tmp_path):
    """Review Track B r1: an equal-bytes re-commit keeps the FIRST row's
    metadata durable; ``meta_out`` reports that row, never the
    recomputation's, so the tap journals the promise."""
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    db_path, _ = _serving_paths(tmp_path)
    svc = BackboneServicer(
        BackboneConfig(
            region="solo", self_endpoint="127.0.0.1:1", peers=(),
            store_path=db_path,
        )
    )
    try:
        store = svc.store
        key = "router-51eb-f0r9"
        payload = b"\x00\x3f" * 8
        first: dict = {}
        stored = store.put_round(
            run_id="run", round_key=key, dtype="bf16", payload=payload,
            weight=2.0, contributors=1, committed_at=time.time(),
            meta_out=first,
        )
        assert stored == payload
        assert first == {"dtype": "bf16", "weight": 2.0, "contributors": 1}
        # Equal bytes, different recomputation metadata: the durable row
        # wins and meta_out says so.
        again: dict = {}
        stored = store.put_round(
            run_id="run", round_key=key, dtype="bf16", payload=payload,
            weight=8.0, contributors=3, committed_at=time.time(),
            meta_out=again,
        )
        assert stored == payload
        assert again == first
        # Different bytes: the stored promise and ITS metadata come back.
        other: dict = {}
        stored = store.put_round(
            run_id="run", round_key=key, dtype="f32", payload=b"\x00" * 32,
            weight=5.0, contributors=2, committed_at=time.time(),
            meta_out=other,
        )
        assert stored == payload
        assert other == first
    finally:
        svc.shutdown()


# ------------------------------------------- terminal notify ordering (B2) --


def _seed_budget_eviction_row(store):
    """One committed csrda round over a 1 KiB budget: committed YOUNG
    (so put_round's inline enforcement inside the 60 s floor cannot
    touch it), then aged past the floor so the next cleanup's budget
    pass evicts it."""
    store.put_round(
        run_id="run", round_key="csrda-t-f0b1", dtype="hq4",
        payload=b"z" * 4096, weight=1.0, contributors=1,
        committed_at=time.time(),
    )
    with store._lock:
        store._db.execute(
            "UPDATE rounds SET committed_at=? WHERE round_key=?",
            (time.time() - 120.0, "csrda-t-f0b1"),
        )
        store._db.commit()


def test_budget_eviction_notifies_only_after_commit(monkeypatch, tmp_path):
    """review final B2: the budget-eviction terminal notify fires only
    AFTER the marker-conversion transaction COMMITS (durable first,
    notify last on the success path) -- observed via sqlite's
    in_transaction at notify time."""
    _tap_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_STORE_BUDGET_BYTES", "1024")
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        _seed_budget_eviction_row(store)
        calls = []

        def spy(run_id, round_key, kind, reason=""):
            calls.append((round_key, kind, reason, store._db.in_transaction))

        monkeypatch.setattr(tap, "notify_round_terminal", spy)
        store.cleanup()
        assert calls == [("csrda-t-f0b1", "expired", "budget", False)], (
            "terminal notify must fire exactly once, AFTER the commit "
            "(in_transaction False at notify time)"
        )
        assert store.round_terminal_reason(
            run_id="run", round_key="csrda-t-f0b1"
        ) == "expired"
    finally:
        store.close()


def test_budget_eviction_commit_failure_journals_no_terminal(
    monkeypatch, tmp_path
):
    """review final B2 crash simulation: the eviction transaction's
    commit raises (after the OLD pre-commit notify point) -- NO
    terminal event may reach the journal for the rolled-back row."""
    _tap_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_STORE_BUDGET_BYTES", "1024")
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        _seed_budget_eviction_row(store)
        calls = []
        monkeypatch.setattr(
            tap, "notify_round_terminal",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        real_db = store._db
        monkeypatch.setattr(store, "_db", _CommitBomb(real_db))
        with pytest.raises(sqlite3.OperationalError, match="simulated"):
            store.cleanup()
        assert calls == [], (
            "a terminal was journaled for a row whose transaction "
            "never committed"
        )
        # The crashed process's open transaction dies with it: after
        # rollback the row must still be a live committed round, so a
        # journaled terminal would have been a durable lie.
        monkeypatch.setattr(store, "_db", real_db)
        real_db.rollback()
        assert store.round_terminal_reason(
            run_id="run", round_key="csrda-t-f0b1"
        ) is None
        assert store.round_status(
            run_id="run", round_key="csrda-t-f0b1"
        ) == "committed"
    finally:
        store.close()


def test_ttl_expiry_notifies_only_after_commit(monkeypatch, tmp_path):
    """review final B2: the TTL-expiry terminal notify fires only AFTER
    the marker-conversion transaction COMMITS."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        store.put_round(
            run_id="run", round_key="csrda-t-f0b1", dtype="hq4",
            payload=b"z" * 64, weight=0.0, contributors=0,
            committed_at=time.time() - store.round_ttl_s - 10.0,
        )
        calls = []

        def spy(run_id, round_key, kind, reason=""):
            calls.append((round_key, kind, reason, store._db.in_transaction))

        monkeypatch.setattr(tap, "notify_round_terminal", spy)
        store.cleanup()
        assert calls == [("csrda-t-f0b1", "expired", "ttl", False)], (
            "terminal notify must fire exactly once, AFTER the commit "
            "(in_transaction False at notify time)"
        )
    finally:
        store.close()


def test_ttl_expiry_commit_failure_journals_no_terminal(
    monkeypatch, tmp_path
):
    """review final B2 crash simulation, TTL flavor: commit raises after
    the marker conversion -- nothing journaled, row still committed
    after rollback."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        assert tap is not None
        store.put_round(
            run_id="run", round_key="csrda-t-f0b1", dtype="hq4",
            payload=b"z" * 64, weight=0.0, contributors=0,
            committed_at=time.time() - store.round_ttl_s - 10.0,
        )
        calls = []
        monkeypatch.setattr(
            tap, "notify_round_terminal",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        real_db = store._db
        monkeypatch.setattr(store, "_db", _CommitBomb(real_db))
        with pytest.raises(sqlite3.OperationalError, match="simulated"):
            store.cleanup()
        assert calls == [], (
            "a terminal was journaled for a row whose transaction "
            "never committed"
        )
        monkeypatch.setattr(store, "_db", real_db)
        real_db.rollback()
        assert store.round_terminal_reason(
            run_id="run", round_key="csrda-t-f0b1"
        ) is None
        assert store.round_status(
            run_id="run", round_key="csrda-t-f0b1"
        ) == "committed"
    finally:
        store.close()


def test_state_fanout_deduped_by_content(monkeypatch, tmp_path):
    """review A0 #5b: N per-recipient copies of one artifact are
    journaled ONCE; the extra recipients become a counter. The A5
    notify-time (run, cid) skip (test below) is switched OFF here so the
    writer-side content dedup stays exercised on its own."""
    _tap_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MESH_JOURNAL_TAP_MAIL_DEDUP", "0")
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        payload = b"fanout-artifact" * 32
        for composer in (1, 2, 3):
            store.put_mail(
                run_id="r1", composer_id=composer, sequence=5,
                idem_key=f"i{composer}", kind="state", header=b"h",
                payload=payload, stored_at=time.time(),
            )
        assert _wait_for(
            lambda: tap.counters_snapshot()
            .get("mail", {}).get("dedup_suppressed", 0) >= 2
        )
        tap.close()
        data = [
            r for r in _all_records(tap.tap_dir) if r[0] == RTYPE_DATA
        ]
        assert len(data) == 1
        assert data[0][2] == payload
        counters = tap.counters_snapshot()["mail"]
        assert counters["written"] == 1
        assert counters["dedup_suppressed"] == 2
    finally:
        store.close()


def test_notify_mail_dedups_state_by_run_and_cid(monkeypatch, tmp_path):
    """A5 (EXPERT_VERSION_LOG.md §2): the SAME state artifact fanned to
    different composers lands ONE mail record -- the duplicate is skipped
    at notify time (`dedup_skipped`), before any byte is pinned. Evidence
    is never deduped; a different run's copy of the same bytes is not a
    duplicate; the switch honors MESH_JOURNAL_TAP_MAIL_DEDUP=0."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        state = b"state-artifact" * 32
        evidence = b"evidence-row" * 32
        for composer in (1, 2, 3):
            store.put_mail(
                run_id="r1", composer_id=composer, sequence=5,
                idem_key=f"s{composer}", kind="state", header=b"h",
                payload=state, stored_at=time.time(),
            )
        # state_batch / state_keyframe of the same cid: also skipped.
        store.put_mail(
            run_id="r1", composer_id=4, sequence=5, idem_key="sk",
            kind="state_keyframe", header=b"h", payload=state,
            stored_at=time.time(),
        )
        for composer in (1, 2):
            # Evidence differs per composer in practice; distinct bytes
            # here so the WRITER's content dedup (a separate mechanism)
            # cannot mask what notify-time dedup does or does not skip.
            store.put_mail(
                run_id="r1", composer_id=composer, sequence=6,
                idem_key=f"e{composer}", kind="evidence_batch", header=b"h",
                payload=evidence + bytes([composer]), stored_at=time.time(),
            )
        # Same bytes, other run: its own record.
        store.put_mail(
            run_id="r2", composer_id=1, sequence=1, idem_key="o",
            kind="state", header=b"h", payload=state, stored_at=time.time(),
        )
        # A budget-refused copy never poisons the map: the next copy of
        # that artifact is admitted (not skipped).
        tap.mail_budget_bytes = 0
        store.put_mail(
            run_id="r3", composer_id=1, sequence=1, idem_key="d1",
            kind="state", header=b"h", payload=state, stored_at=time.time(),
        )
        assert tap.counters_snapshot()["mail"]["budget_dropped"] == 1
        assert ("r3", _cid(state)) not in tap._mail_seen
        tap.mail_budget_bytes = 1 << 20
        store.put_mail(
            run_id="r3", composer_id=2, sequence=1, idem_key="d2",
            kind="state", header=b"h", payload=state, stored_at=time.time(),
        )
        assert tap.counters_snapshot()["mail"]["dedup_skipped"] == 3
        assert ("r3", _cid(state)) in tap._mail_seen
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 5
        )
        tap.close()
        data = [r for r in _all_records(tap.tap_dir) if r[0] == RTYPE_DATA]
        keyed = sorted((r[1]["run"], r[1]["kind"], r[1]["key"]) for r in data)
        assert keyed == [
            ("r1", "evidence_batch", "c1s6"),
            ("r1", "evidence_batch", "c2s6"),
            ("r1", "state", "c1s5"),
            ("r2", "state", "c1s1"),
            ("r3", "state", "c2s1"),
        ]
        counters = tap.counters_snapshot()["mail"]
        assert counters["dedup_skipped"] == 3
        assert counters["written"] == 5
        assert counters["budget_dropped"] == 1
        assert counters.get("dedup_suppressed", 0) == 0
    finally:
        store.close()

    # Switch off: every copy is enqueued (the writer-side content dedup
    # then collapses them, as the test above pins).
    monkeypatch.setenv("MESH_JOURNAL_TAP_MAIL_DEDUP", "0")
    (tmp_path / "off").mkdir()
    tap = _tap(tmp_path / "off")
    try:
        assert tap._mail_dedup_enabled is False
        for composer in (1, 2):
            tap.notify_mail("r1", composer, 5, "state", "b2:abc", 4, b"abcd")
        assert tap.counters_snapshot()["mail"].get("dedup_skipped", 0) == 0
        assert tap.counters_snapshot()["mail"].get("enqueued", 0) == 2
    finally:
        tap.close()


def test_notify_mail_dedup_map_is_bounded(tmp_path):
    """The (run, cid) map is an LRU capped at 262144 entries -- a long
    run never grows it without bound, and the oldest entry ages out."""
    tap = _tap(tmp_path)
    try:
        tap._mail_seen_cap = 4
        for n in range(6):
            tap.notify_mail("r1", 1, n, "state", f"b2:{n:064x}", 1, b"x")
        assert len(tap._mail_seen) == 4
        assert ("r1", f"b2:{0:064x}") not in tap._mail_seen
        assert ("r1", f"b2:{5:064x}") in tap._mail_seen
        # Aged-out cid is admitted again (one more record, no skip).
        tap.notify_mail("r1", 1, 9, "state", f"b2:{0:064x}", 1, b"x")
        assert tap.counters_snapshot()["mail"].get("dedup_skipped", 0) == 0
        tap.notify_mail("r1", 2, 9, "state", f"b2:{0:064x}", 1, b"x")
        assert tap.counters_snapshot()["mail"]["dedup_skipped"] == 1
    finally:
        tap.close()


def test_expert_catalog_shadow_persists_heads(monkeypatch, tmp_path):
    """review A0 #5c: the writer lifts (version, checksum, writer_term,
    assignment_revision) from state frames with the store's validated
    manifest reader and periodically persists CATALOG records."""
    from mesh.runtime.async_expert_state import (
        ExpertStateArtifact,
        ExpertStateKey,
    )
    from mesh.runtime.backbone.store import _FRS2_HEADER

    _tap_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MESH_JOURNAL_TAP_CATALOG_S", "0.05")
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap
        body = b"q" * 64
        frs2 = _FRS2_HEADER.pack(
            b"FRS2", 2, 1, 0, len(body), 0, 0, 0, 11
        ) + body
        artifact = ExpertStateArtifact.create(
            run_id="r1", membership_epoch=0,
            key=ExpertStateKey(layer_index=2, expert_id=5),
            # Item 6: the shadow validates the manifest codec id against
            # the known-good set -- this must be the REAL codec now.
            kind="keyframe", codec="federated-relora-state-v2",
            base_version=-1, new_version=7,
            update_id="u1", source_step=41, activation_step=41,
            base_checksum="", new_checksum="c" * 16, payload=frs2,
            writer_term=3, assignment_revision=9,
        )
        store.put_mail(
            run_id="r1", composer_id=1, sequence=1, idem_key="i",
            kind="state", header=b"h", payload=artifact.to_bytes(),
            stored_at=time.time(),
        )
        assert _wait_for(
            lambda: tap.counters_snapshot()
            .get("catalog", {}).get("persisted", 0) >= 1
        )
        tap.close()
        catalogs = [
            r for r in _all_records(tap.tap_dir) if r[0] == RTYPE_CATALOG
        ]
        assert catalogs
        # Item 6: catalog output is labeled as the telemetry SHADOW it is.
        assert all(r[1].get("shadow") is True for r in catalogs)
        heads = json.loads(catalogs[-1][2])
        head = heads["moe2.expert5"]
        assert head["version"] == 7
        assert head["checksum"] == "c" * 16
        assert head["writer_term"] == 3
        assert head["assignment_revision"] == 9
        assert head["membership_epoch"] == 0
        assert head["kind"] == "keyframe"
    finally:
        store.close()


def _catalog_artifact(
    *,
    version,
    checksum,
    term=0,
    revision=0,
    epoch=0,
    codec="federated-relora-state-v2",
    seed=0,
    kind="keyframe",
):
    """Envelope-valid keyframe/patch artifact for shadow-ordering tests
    (the fake-FRS2-body pattern above; the tap's shadow reader skips the
    nested decode by design — patches pass the envelope check too and
    must never equal-version-replace a head, A0 flip 4)."""
    from mesh.runtime.async_expert_state import (
        ExpertStateArtifact,
        ExpertStateKey,
    )
    from mesh.runtime.backbone.store import _FRS2_HEADER

    inner_kind = 1 if kind == "keyframe" else 0
    base_version = -1 if kind == "keyframe" else int(version) - 1
    body = bytes([32 + (seed % 64)]) * 64
    frs2 = _FRS2_HEADER.pack(
        b"FRS2", 2, inner_kind, 0, len(body), 0, 0, 0, 11
    ) + body
    return ExpertStateArtifact.create(
        run_id="r1", membership_epoch=epoch,
        key=ExpertStateKey(layer_index=2, expert_id=5),
        kind=kind, codec=codec, base_version=base_version,
        new_version=version,
        update_id=f"u-{kind}-v{version}-t{term}-r{revision}-e{epoch}-s{seed}",
        source_step=41, activation_step=41,
        base_checksum="" if kind == "keyframe" else "b" * 16,
        new_checksum=checksum, payload=frs2,
        writer_term=term, assignment_revision=revision,
    )


def test_catalog_shadow_mirrors_expert_authority_ordering(tmp_path):
    """A0 flip item 6: the shadow promotes by the expert applier's FULL
    authority ordering -- membership-epoch equal-pin, then the
    (writer_term, assignment_revision) pair lexicographically (never
    regressing), THEN version/checksum (equal-version different-checksum
    = the live repair, last-writer-wins) -- and validates the manifest
    codec id against the known-good set (cheap header check; the full
    nested-decode opt-out stays). Out-of-order term/revision never
    regresses the head; unknown codec is counted + excluded."""
    tap = _tap(tmp_path)
    try:
        def _send(seq, artifact):
            frame = artifact.to_bytes()
            tap.notify_mail(
                "r1", 1, seq, "state", _cid(frame), len(frame), frame
            )

        _send(0, _catalog_artifact(version=5, checksum="A" * 16,
                                   term=3, revision=9, seed=0))
        # Out-of-order authority: none of these may regress the head.
        _send(1, _catalog_artifact(version=6, checksum="B" * 16,
                                   term=2, revision=99, seed=1))  # old term
        _send(2, _catalog_artifact(version=6, checksum="C" * 16,
                                   term=3, revision=8, seed=2))  # old rev
        _send(3, _catalog_artifact(version=4, checksum="D" * 16,
                                   term=4, revision=9, seed=3))  # stale ver
        _send(4, _catalog_artifact(version=7, checksum="E" * 16,
                                   term=3, revision=9, epoch=1,
                                   seed=4))  # epoch pin violation
        _send(5, _catalog_artifact(version=7, checksum="F" * 16,
                                   term=3, revision=9, seed=5,
                                   codec="federated-relora-state-v1"))
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 6
        )
        counters = tap.counters_snapshot()["catalog"]
        assert counters.get("head_updates", 0) == 1
        assert counters.get("authority_regressed", 0) == 2
        assert counters.get("stale_skipped", 0) == 1
        assert counters.get("epoch_excluded", 0) == 1
        assert counters.get("unknown_codec", 0) == 1
        head = tap._catalog["r1"]["moe2.expert5"]
        assert (head["version"], head["checksum"]) == (5, "A" * 16)
        assert (head["writer_term"], head["assignment_revision"]) == (3, 9)

        # Legal moves still advance: the equal-version repair keyframe
        # (different checksum, same authority) then a higher-authority
        # newer version.
        _send(6, _catalog_artifact(version=5, checksum="G" * 16,
                                   term=3, revision=9, seed=6))
        _send(7, _catalog_artifact(version=6, checksum="H" * 16,
                                   term=4, revision=0, seed=7))
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 8
        )
        assert tap.counters_snapshot()["catalog"].get("head_updates") == 3
        head = tap._catalog["r1"]["moe2.expert5"]
        assert (head["version"], head["checksum"]) == (6, "H" * 16)
        assert (head["writer_term"], head["assignment_revision"]) == (4, 0)
        tap.close()
        catalogs = [
            r for r in _all_records(tap.tap_dir) if r[0] == RTYPE_CATALOG
        ]
        assert catalogs and catalogs[-1][1]["shadow"] is True
        persisted = json.loads(catalogs[-1][2])["moe2.expert5"]
        assert (persisted["version"], persisted["checksum"]) == (6, "H" * 16)
    finally:
        tap.close()


# ---------------------------------------------------- failure injection --


def test_enospc_on_tap_volume_drops_pages_serving_unaffected(
    monkeypatch, tmp_path
):
    """review A0 #14: ENOSPC on the TAP volume is a drop + page; the
    serving store keeps accepting mail and commits untouched."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    try:
        tap = store.journal_tap

        class _NoSpaceHandle:
            def write(self, _data):
                raise OSError(errno.ENOSPC, "No space left on device")

            def flush(self):
                return None

            def close(self):
                return None

        def broken_open_segment(desc):
            path = os.path.join(tap.tap_dir, "enospc.seg")
            return journal_tap_module._Segment(
                handle=_NoSpaceHandle(), open_path=path + ".open",
                final_path=path, opened_ts=time.monotonic(),
            )

        monkeypatch.setattr(tap, "_open_segment", broken_open_segment)
        payload = b"e" * 128
        store.put_mail(
            run_id="r1", composer_id=1, sequence=1, idem_key="i",
            kind="state", header=b"h", payload=payload,
            stored_at=time.time(),
        )
        stored = store.put_round(
            run_id="r1", round_key="csrda-t-f0b1", dtype="hq4",
            payload=b"w" * 64, weight=1.0, contributors=1,
            committed_at=time.time(),
        )
        assert stored == b"w" * 64, "serving must be unaffected by tap ENOSPC"
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("dropped", 0)
            >= 1
        )
        assert _wait_for(lambda: tap.paged)
        # Mail still consumable from serving despite the tap's ENOSPC.
        assert store.ack_mail(run_id="r1", composer_id=1, through=1) == 1
    finally:
        store.close()


def test_restart_resumes_segment_sequence_without_collision(tmp_path):
    """review A0 #14 + final B3a: a tap restarted after a crash (no
    close; .open tail left behind) resumes the per-(relay, run, lane)
    segment sequence past everything on disk with no collision. The
    fully-torn tail is SEALED to an empty segment at startup, so its
    sequence number stays claimed rather than merely skipped."""
    payload = b"s" * 32
    cid = _cid(payload)
    tap1 = _tap(tmp_path, segment_bytes=10)  # every record seals its own
    tap1.notify_mail("run-x", 1, 0, "state", cid, 32, payload)
    tap1.notify_mail("run-x", 1, 1, "state", cid + "x", 32, payload)
    assert _wait_for(
        lambda: len(
            [p for p in tap_segments(tap1.tap_dir) if p.endswith(".seg")]
        )
        >= 2
    )
    # Crash: tap1 is never closed. A torn .open tail from an even later
    # incarnation must also advance the resume point.
    torn = os.path.join(
        tap1.tap_dir, "seg__relayA__run-x__mail__000005__c1s9.seg.open"
    )
    with open(torn, "wb") as handle:
        handle.write(b"torn")
    tap2 = JournalTap(
        str(tmp_path / "tapvol"),
        *_serving_paths(tmp_path),
        tick_s=0.02, segment_bytes=10, allow_same_dev=True,
        relay_id="relayA",
    )
    try:
        # B3a: recovery sealed the fully-torn tail to an EMPTY segment.
        assert not os.path.exists(torn)
        assert read_segment(torn[: -len(".open")]) == []
        tap2.notify_mail("run-x", 1, 2, "state", cid + "y", 32, payload)
        assert _wait_for(
            lambda: any(
                (parse_segment_name(p) or {}).get("seq") == 6
                for p in tap_segments(tap2.tap_dir)
                if p.endswith(".seg")
            )
        )
        seqs = sorted(
            (parse_segment_name(p) or {}).get("seq")
            for p in tap_segments(tap2.tap_dir)
            if p.endswith(".seg")
        )
        assert seqs == [0, 1, 5, 6], f"sequence collision/regression: {seqs}"
    finally:
        tap2.close()
        tap1.close()


# --------------------------------------------- crash-tail recovery (B3a) --


def test_crash_tail_recovery_seals_prefix_and_claims_seq(tmp_path):
    """review final B3a: a tap started over ``.seg.open`` crash tails
    SEALS each tail's complete checksummed record prefix into a real
    ``.seg`` (torn suffix DISCARDED) instead of skipping past it; a
    fully-torn tail seals to an EMPTY segment so its sequence stays
    claimed. Recovered segments are plain sealed files (forwardable)
    and the sequence resumes past them."""
    tap_dir = tmp_path / "tapvol"
    tap_dir.mkdir()
    rec1 = encode_record(RTYPE_DATA, {"key": "a"}, b"x" * 100)
    rec2 = encode_record(
        RTYPE_MISS, {"key": "b", "miss": "blob-missing"}, b""
    )
    torn = encode_record(RTYPE_DATA, {"key": "c"}, b"z" * 100)
    tail = tap_dir / "seg__relayA__run-x__mail__000003__c1s0.seg.open"
    tail.write_bytes(rec1 + rec2 + torn[: len(torn) // 2])
    fully_torn = tap_dir / "seg__relayA__run-x__mail__000004__c1s5.seg.open"
    fully_torn.write_bytes(b"garbage-no-complete-record")

    tap = _tap(tmp_path)
    try:
        assert not [
            p for p in tap_segments(tap.tap_dir) if p.endswith(".open")
        ], "recovery must leave no .open tails behind"
        sealed = os.path.join(
            tap.tap_dir, "seg__relayA__run-x__mail__000003__c1s0.seg"
        )
        assert os.path.isfile(sealed)
        # The torn half-record was discarded at the seal point.
        assert os.path.getsize(sealed) == len(rec1) + len(rec2)
        assert [(r[0], r[1]["key"]) for r in read_segment(sealed)] == [
            (RTYPE_DATA, "a"), (RTYPE_MISS, "b"),
        ]
        empty = os.path.join(
            tap.tap_dir, "seg__relayA__run-x__mail__000004__c1s5.seg"
        )
        assert os.path.isfile(empty)
        assert os.path.getsize(empty) == 0
        assert read_segment(empty) == []
        # The sequence resumes PAST the recovered tails.
        payload = b"n" * 16
        tap.notify_mail("run-x", 1, 9, "state", _cid(payload), 16, payload)
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
        tap.close()
        seqs = sorted(
            (parse_segment_name(p) or {}).get("seq")
            for p in tap_segments(tap.tap_dir)
        )
        assert seqs == [3, 4, 5]
    finally:
        tap.close()


def test_kill_mid_segment_then_restart_recovers_records(tmp_path):
    """review final B3a end-to-end: records written into an ACTIVE
    segment by a tap that dies without close() (kill analogue, plus the
    half-record the cut leaves) are sealed by the NEXT incarnation and
    become forwardable -- never merely skipped."""
    payload_a = b"A" * 64
    payload_b = b"B" * 64
    tap1 = _tap(tmp_path, segment_bytes=1 << 30, segment_s=3600.0)
    tap1.notify_mail("run-x", 1, 0, "state", _cid(payload_a), 64, payload_a)
    tap1.notify_mail("run-x", 1, 1, "state", _cid(payload_b), 64, payload_b)
    assert _wait_for(
        lambda: tap1.counters_snapshot().get("mail", {}).get("written", 0)
        >= 2
    )
    opens = [p for p in tap_segments(tap1.tap_dir) if p.endswith(".open")]
    assert len(opens) == 1
    # The kill cuts a record mid-write: append a torn suffix by hand.
    with open(opens[0], "ab") as handle:
        handle.write(
            encode_record(RTYPE_DATA, {"key": "cut"}, b"C" * 64)[:11]
        )
    # tap1 is never closed (the crash). The next incarnation recovers.
    tap2 = _tap(tmp_path)
    try:
        assert not [
            p for p in tap_segments(tap2.tap_dir) if p.endswith(".open")
        ]
        sealed = opens[0][: -len(".open")]
        assert [(r[0], r[2]) for r in read_segment(sealed)] == [
            (RTYPE_DATA, payload_a), (RTYPE_DATA, payload_b),
        ]
    finally:
        tap2.close()
        tap1.close(timeout=1.0)


# ------------------------------------------------------ segment lifecycle --


def test_segment_sealing_by_size_and_naming(tmp_path):
    payloads = [f"payload-{i}".encode() * 10 for i in range(3)]
    # segment_bytes=10: every record overflows the cap and seals its own
    # segment at write time.
    tap = _tap(tmp_path, segment_bytes=10)
    try:
        for sequence, payload in enumerate(payloads):
            tap.notify_mail(
                "run-x", 1, sequence, "state", _cid(payload), len(payload),
                payload,
            )
        assert _wait_for(
            lambda: len(
                [p for p in tap_segments(tap.tap_dir) if p.endswith(".seg")]
            )
            == 3
        )
        sealed = [p for p in tap_segments(tap.tap_dir) if p.endswith(".seg")]
        metas = [parse_segment_name(p) for p in sealed]
        assert [m["seq"] for m in metas] == [0, 1, 2]
        # B3b: every name carries the source-relay identity component.
        assert all(m["relay"] == "relayA" for m in metas)
        assert all(m["generation"] == "run-x" for m in metas)
        assert all(m["lane"] == "mail" for m in metas)
        assert [m["first_key"] for m in metas] == ["c1s0", "c1s1", "c1s2"]
        for path, expected in zip(sealed, payloads):
            records = read_segment(path)
            assert len(records) == 1
            rtype, _header, got = records[0]
            assert rtype == RTYPE_DATA
            assert got == expected
    finally:
        tap.close()


def test_segment_seals_by_age_without_close(tmp_path):
    payload = b"aged-payload"
    tap = _tap(tmp_path, segment_bytes=1 << 30, segment_s=0.15)
    try:
        tap.notify_mail("run-x", 1, 0, "state", _cid(payload), 12, payload)
        assert _wait_for(
            lambda: any(
                p.endswith(".seg") for p in tap_segments(tap.tap_dir)
            ),
            timeout=5.0,
        )
        sealed = [p for p in tap_segments(tap.tap_dir) if p.endswith(".seg")]
        records = read_segment(sealed[0])
        assert [(r[0], r[2]) for r in records] == [(RTYPE_DATA, payload)]
    finally:
        tap.close()


# ----------------------------------------------------- read-back hardness --


def test_checksum_failure_stops_readback(tmp_path):
    rec1 = encode_record(RTYPE_DATA, {"key": "a"}, b"x" * 100)
    rec2 = encode_record(RTYPE_DATA, {"key": "b"}, b"y" * 100)
    path = tmp_path / "seg__g__mail__000000__a.seg"
    corrupted = bytearray(rec1 + rec2)
    flip = len(rec1) + 40  # inside record 2's body
    corrupted[flip] ^= 0xFF
    path.write_bytes(bytes(corrupted))
    records = read_segment(str(path))
    assert [(r[0], r[2]) for r in records] == [(RTYPE_DATA, b"x" * 100)]


def test_crash_mid_segment_recovers_complete_records(tmp_path):
    rec1 = encode_record(RTYPE_DATA, {"key": "a"}, b"x" * 100)
    rec2 = encode_record(RTYPE_MISS, {"key": "b", "miss": "blob-missing"}, b"")
    torn = encode_record(RTYPE_DATA, {"key": "c"}, b"z" * 100)

    # Torn tail: a record cut mid-payload.
    half = tmp_path / "half.seg.open"
    half.write_bytes(rec1 + rec2 + torn[: len(torn) // 2])
    records = read_segment(str(half))
    assert [(r[0], r[1]["key"]) for r in records] == [
        (RTYPE_DATA, "a"), (RTYPE_MISS, "b"),
    ]
    assert records[0][2] == b"x" * 100

    # Torn tail: a length prefix promising bytes that never arrived.
    prefix = tmp_path / "prefix.seg.open"
    prefix.write_bytes(rec1 + struct.pack("<I", 5000) + b"..")
    records = read_segment(str(prefix))
    assert [(r[0], r[1]["key"]) for r in records] == [(RTYPE_DATA, "a")]


# ---------------------------------------------------------------- stats --


def test_stats_line_emits_per_lane_counters(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="mesh.runtime.backbone.journal_tap")
    payload = b"stats-payload"
    tap = _tap(tmp_path, stats_interval_s=0.05)
    try:
        tap.notify_mail("run-x", 1, 0, "state", _cid(payload), 13, payload)
        assert _wait_for(
            lambda: any(
                "journal-tap stats" in r.message for r in caplog.records
            )
        )
        line = next(
            r.message for r in caplog.records if "journal-tap stats" in r.message
        )
        assert '"mail"' in line
        assert '"written"' in line
        counters = tap.counters_snapshot()["mail"]
        assert counters["enqueued"] == 1
        assert counters["written"] == 1
        assert counters["bytes"] > 0
        assert counters["bytes.state"] == 13
    finally:
        tap.close()


# ------------------------------------------------------------- lifecycle --


def test_store_close_closes_tap_idempotently(monkeypatch, tmp_path):
    """review A0 #15: BackboneStore.close() drains and seals the tap;
    JournalTap.close() is idempotent."""
    _tap_env(monkeypatch, tmp_path)
    db_path, _ = _serving_paths(tmp_path)
    store = BackboneStore(db_path)
    tap = store.journal_tap
    assert tap is not None
    payload = b"lifecycle" * 8
    store.put_mail(
        run_id="r1", composer_id=1, sequence=1, idem_key="i",
        kind="state", header=b"h", payload=payload, stored_at=time.time(),
    )
    assert _wait_for(
        lambda: tap.counters_snapshot().get("mail", {}).get("written", 0) >= 1
    )
    store.close()
    assert not tap._writer.is_alive()
    # Drained + SEALED: no .open tail survives an orderly close.
    assert not [
        p for p in tap_segments(tap.tap_dir) if p.endswith(".open")
    ]
    records = _all_records(tap.tap_dir)
    assert [(r[0], r[2]) for r in records if r[0] == RTYPE_DATA] == [
        (RTYPE_DATA, payload)
    ]
    tap.close()  # idempotent
    tap.close()


# ---------------------------------------------------------------------------
# Review r3 A0 flip 4: the catalog shadow's equal-version repair exception is
# KEYFRAME-ONLY, and assignment_revision genuinely participates in the
# ordering tuple.
# ---------------------------------------------------------------------------


def test_catalog_equal_version_repair_is_keyframe_only(tmp_path):
    """A PATCH claiming an installed version with a different checksum is
    never the live owner-repair (async_expert_state permits that
    exception for keyframes alone) and must not replace the head; the
    keyframe repair still lands, and a higher assignment_revision at the
    same writer_term both survives the regress fence and carries the
    repair (revision participates in the ordering tuple)."""
    tap = _tap(tmp_path)
    try:
        def _send(seq, artifact):
            frame = artifact.to_bytes()
            tap.notify_mail(
                "r1", 1, seq, "state", _cid(frame), len(frame), frame
            )

        _send(0, _catalog_artifact(version=5, checksum="A" * 16,
                                   term=3, revision=9, seed=0))
        # Equal-version different-checksum PATCH: same authority — the
        # pre-flip ordering would have replaced the head. Must skip.
        _send(1, _catalog_artifact(version=5, checksum="P" * 16,
                                   term=3, revision=9, seed=1,
                                   kind="patch"))
        # Even HIGHER authority does not make a patch a repair.
        _send(2, _catalog_artifact(version=5, checksum="Q" * 16,
                                   term=3, revision=10, seed=2,
                                   kind="patch"))
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 3
        )
        counters = tap.counters_snapshot()["catalog"]
        assert counters.get("head_updates", 0) == 1
        assert counters.get("stale_skipped", 0) == 2
        head = tap._catalog["r1"]["moe2.expert5"]
        assert (head["version"], head["checksum"]) == (5, "A" * 16)
        assert head["kind"] == "keyframe"

        # The KEYFRAME repair with a higher assignment_revision at the
        # same term: passes the regress fence AND replaces (flip 4's
        # revision-participates check, positive direction).
        _send(3, _catalog_artifact(version=5, checksum="R" * 16,
                                   term=3, revision=10, seed=3))
        # And a lower revision at the same term still regresses.
        _send(4, _catalog_artifact(version=6, checksum="S" * 16,
                                   term=3, revision=9, seed=4))
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 5
        )
        counters = tap.counters_snapshot()["catalog"]
        assert counters.get("head_updates", 0) == 2
        assert counters.get("authority_regressed", 0) == 1
        head = tap._catalog["r1"]["moe2.expert5"]
        assert (head["version"], head["checksum"]) == (5, "R" * 16)
        assert head["assignment_revision"] == 10
    finally:
        tap.close()


# ---------------------------------------------------------------------------
# Review r3 A0 flip 3: .hw durability strictly precedes .seg publication; a
# failed high-water write refuses publication (keeps .open, pages).
# ---------------------------------------------------------------------------


def test_highwater_failure_refuses_segment_publication(tmp_path):
    tap = _tap(tmp_path)
    payload = b"m" * 256
    try:
        # Break the hw persist path physically: a DIRECTORY squatting on
        # the tmp file the persist writes through.
        hw_tmp = tap._highwater_path("r1", "mail") + ".tmp"
        os.mkdir(hw_tmp)
        tap.notify_mail("r1", 1, 0, "state", _cid(payload), len(payload),
                        payload)
        assert _wait_for(
            lambda: tap.counters_snapshot().get("mail", {}).get("written", 0)
            >= 1
        )
        tap.close(timeout=10.0)
        # NO sealed segment published; the record survives as .open only.
        names = os.listdir(tap.tap_dir)
        assert not [n for n in names if n.endswith(".seg")]
        opens = [n for n in names if n.endswith(".seg.open")]
        assert len(opens) == 1
        assert tap.paged  # the refusal paged
        # No high-water file was half-claimed either.
        assert tap._read_seq_highwater("r1", "mail") == -1
    finally:
        tap.close()

    # Operator clears the blockage; the NEXT incarnation's crash-tail
    # recovery re-attempts hw-then-publish and succeeds.
    os.rmdir(hw_tmp)
    tap2 = _tap(tmp_path)
    try:
        segs = [
            n for n in os.listdir(tap2.tap_dir) if n.endswith(".seg")
        ]
        assert len(segs) == 1
        assert not [
            n for n in os.listdir(tap2.tap_dir) if n.endswith(".seg.open")
        ]
        # The recovered seal claimed its sequence durably BEFORE publish.
        assert tap2._read_seq_highwater("r1", "mail") == 0
        records = read_segment(os.path.join(tap2.tap_dir, segs[0]))
        assert [r[0] for r in records] == [RTYPE_DATA]
        assert records[0][2] == payload
    finally:
        tap2.close()
