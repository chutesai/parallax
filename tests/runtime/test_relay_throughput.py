"""Relay-side throughput fixes from the b134 relay_d metastable overload
(EVL applier at 0.65x of arrivals, GIL/futex convoy, ~185 threads parked on
BlobStore._mutation_lock). One regression test per fix:

R1 blob put never takes the mutation lock (link publish, accounting-only lock)
R2 applier bookkeeping batched per applied batch + partitioned reads
R3 mailbox TTL expiry deletes rows outside state.lock, in chunks
R4 blob collector backs off exponentially under lock contention
R5 planner absolute-encode cap, snapshot-first absolutes, settle-wait skip
"""
import os
import threading
import time

import pytest

from mesh.runtime.backbone.store import BlobStore


# ------------------------------------------------------------------ R1 --


def test_r1_put_never_waits_on_the_mutation_lock(tmp_path):
    """The blob collector holds the mutation lock across its sqlite
    reference check; unlink/detach hold it too. A put (the Deliver ->
    put_mail path, EVL append, applier snapshots, planner absolutes) must
    publish new bytes AND dedup-hit without ever queueing behind it."""
    blobs = BlobStore(str(tmp_path / "blobs"))
    existing = blobs.put(b"already here")
    held, release = threading.Event(), threading.Event()

    def holder():
        with blobs._mutation_lock:
            held.set()
            release.wait(10.0)

    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(5.0)
    out = {}
    writer = threading.Thread(target=lambda: out.update(
        fresh=blobs.put(b"fresh bytes", durable=True),
        dup=blobs.put(b"already here"),
    ))
    try:
        writer.start()
        writer.join(2.0)
        finished = not writer.is_alive()
    finally:
        release.set()
        t.join(5.0)
        writer.join(5.0)
    assert finished, "BlobStore.put queued behind the mutation lock"
    assert blobs.get(out["fresh"]) == b"fresh bytes"
    assert out["dup"] == existing
    assert blobs.size_bytes() == len(b"already here") + len(b"fresh bytes")


def test_r1_concurrent_same_content_puts_count_the_bytes_once(tmp_path):
    blobs = BlobStore(str(tmp_path / "blobs"))
    payload = os.urandom(1 << 16)
    barrier = threading.Barrier(16)
    cids = []

    def put():
        barrier.wait()
        cids.append(blobs.put(payload))

    threads = [threading.Thread(target=put) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10.0)
    assert len(set(cids)) == 1
    assert blobs.size_bytes() == len(payload)
    assert blobs.metrics["blob_writes"] == 1
    assert blobs.metrics["blob_dedup_hits"] == 15
    leftovers = [n for _d, _s, fs in os.walk(blobs.root) for n in fs if n.endswith(".tmp")]
    assert not leftovers
    # Detach + dispose still balance the accounting.
    retired = blobs.detach(cids[0])
    assert retired and blobs.dispose(retired)
    assert blobs.size_bytes() == 0
    # A put after the collector retired the path republishes it.
    assert blobs.put(payload) == cids[0] and blobs.size_bytes() == len(payload)


# ------------------------------------------------------------------ R4 --


def test_r4_blob_collector_backs_off_under_lock_contention(tmp_path, monkeypatch):
    """A contended mail lock made the collector re-take the index lock and
    requeue every 1 ms (b134 relay_d: 2% of deferred blobs unlinked). It
    must back off exponentially while locked out, then still collect."""
    import mesh.runtime.backbone.store as store_mod
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        cids = {store.blobs.put(f"orphan-{i}".encode()) for i in range(50)}
        real_sleep = store_mod.time.sleep
        naps = []

        def counting_sleep(seconds):
            if threading.current_thread().name == "backbone-blob-collector":
                naps.append(seconds)
            return real_sleep(seconds)

        monkeypatch.setattr(store_mod.time, "sleep", counting_sleep)
        with store._mail_lock:
            store._defer_collect(cids)
            real_sleep(1.0)
        store.drain_blob_collection()
        # 1 ms doubling to the 1 s cap: ~10 naps in a second, not ~1000.
        assert len(naps) <= 15, f"collector spun {len(naps)} times in 1 s"
        assert not any(store.blobs.has(c) for c in cids)
        assert store.metrics.get("blob_collect_unlinked") == len(cids)
    finally:
        store.close()


# ------------------------------------------------------------------ R3 --


def test_r3_mailbox_ttl_expiry_deletes_outside_the_run_lock_in_batches(monkeypatch):
    """TTL expiry deleted one sqlite row per item while holding state.lock
    (b134 relay_d: Health stalled for seconds). The durable deletes must run
    with the run lock free, one batched call per mailbox."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.server import (
        BackboneConfig, BackboneServicer, Mailbox, MailboxItem,
    )

    svc = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0,
        workers=2, mailbox_ttl_s=60.0,
    ))
    svc._stop.set()
    try:
        state = svc._run("ttl-run")
        old = time.monotonic() - 3600.0
        for composer in (3, 4):
            box = Mailbox(composer_id=composer)
            for seq in range(1, 1201):
                box.items[seq] = MailboxItem(
                    sequence=seq, header=pb.Header(kind="evidence"),
                    payload=b"x" * 10, stored_at=old,
                )
                box.nbytes += 10
            box.items[5000] = MailboxItem(
                sequence=5000, header=pb.Header(kind="evidence"),
                payload=b"fresh", stored_at=time.monotonic(),
            )
            box.nbytes += 5
            state.mailboxes[composer] = box
        calls = []

        held_seen = []

        def run_lock_free():
            if held_seen:
                return False   # one probe proves it; keep the old path fast
            raw = state.lock._lock   # TimedRLock's RLock
            out = []

            def probe():
                got = raw.acquire(timeout=0.5)
                if got:
                    raw.release()
                out.append(got)

            t = threading.Thread(target=probe)
            t.start()
            t.join(2.0)
            if not (out and out[0]):
                held_seen.append(True)
            return bool(out and out[0])

        class FakeStore:
            def delete_mail(self, *, run_id, composer_id, sequence):
                calls.append(("one", composer_id, [sequence], run_lock_free()))

            def delete_mail_many(self, *, run_id, composer_id, sequences):
                calls.append(("many", composer_id, list(sequences), run_lock_free()))
                return len(sequences)

        monkeypatch.setattr(svc, "store", FakeStore())
        svc._expire_mailbox_items(state)
        assert calls, "no durable delete issued"
        deleted = {c: [] for c in (3, 4)}
        for _kind, composer, seqs, free in calls:
            assert free, "durable TTL delete ran while holding state.lock"
            deleted[composer].extend(seqs)
        assert len(calls) <= 2, f"{len(calls)} store calls for 2 mailboxes"
        for composer in (3, 4):
            assert sorted(deleted[composer]) == list(range(1, 1201))
            assert list(state.mailboxes[composer].items) == [5000]
            assert state.mailboxes[composer].nbytes == 5
    finally:
        monkeypatch.undo()
        svc.shutdown()


# ----------------------------------------------------------------- R5c --


@pytest.mark.parametrize("applied, waits", [(10, False), (9990, True)])
def test_r5c_sync_skips_the_settle_wait_when_the_applier_is_far_behind(
    monkeypatch, applied, waits,
):
    """The 1 s settle wait lets a sync racing a publish by milliseconds see
    the post-apply root. With the applier thousands of rows behind it can
    never settle and only adds latency (b134 relay_d)."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    class FakeLog:
        def __init__(self):
            self.waits = []

        def last_lsn(self):
            return 10_000

        def applied_lsn(self):
            return applied

        def wait_applied(self, lsn, timeout_s):
            self.waits.append((lsn, timeout_s))
            return False

        def root(self):
            return "r"

        def keys_known(self):
            return 1

    svc = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0, workers=2,
    ))
    svc._stop.set()
    log = FakeLog()
    try:
        monkeypatch.setattr(svc, "_require_evl_enabled", lambda context: None)
        monkeypatch.setattr(svc, "_evl_for", lambda run_id: log)
        out = list(svc.SyncExperts(pb.SyncExpertsRequest(run_id="sync-run", root="r"), None))
        assert out and out[0].root_match
        assert bool(log.waits) is waits
        if not waits:
            assert svc._metrics.get("evl_sync_settle_skipped") == 1.0
    finally:
        monkeypatch.undo()
        svc.shutdown()


# ------------------------------------------------------------- R5a/R5b --

from tests.runtime.test_expert_log import (  # noqa: E402
    KEY2, RUN, WIRE, _checksum, _decode_item, _feed, _history, _keyframe,
)


@pytest.fixture
def evl_store(tmp_path, monkeypatch):
    from mesh.runtime.backbone.store import BackboneStore

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    store = BackboneStore(str(tmp_path / "state.db"))
    yield store
    store.close()


@pytest.fixture
def evl_log(evl_store):
    from mesh.runtime.backbone.expert_log import ExpertVersionLog

    logs = []

    def make(**kw):
        log = ExpertVersionLog(RUN, evl_store, **kw)
        log.start()
        logs.append(log)
        return log

    yield make
    for log in logs:
        log.close()


def test_r5a_planners_never_run_more_encodes_than_the_relay_cap(
    evl_store, evl_log, monkeypatch,
):
    """Every no-base planner encoded its absolute at once (b134 relay_d GIL
    convoy). With the cap reached a planner serves what it has (here: a
    cheap patch) and truncates instead of queueing on an encode."""
    from mesh.runtime.async_expert_state import ExpertStateKey

    monkeypatch.setenv("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", "2")
    log = evl_log()
    keys = [ExpertStateKey(layer_index=5, expert_id=i) for i in range(4)]
    codes = {}
    for i, key in enumerate(keys):
        codes[key.wire_key], frames = _history(3, key=key, seed=70 + i)
        _feed(log, frames)
    real = log._encode_absolute
    guard = threading.Lock()
    active, peak = [0], [0]
    entered = threading.Semaphore(0)
    gate = threading.Event()

    def slow_encode(view):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        entered.release()
        try:
            gate.wait(3.0)
            return real(view)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(log, "_encode_absolute", slow_encode)
    results = {}

    def plan(i):
        results[i] = log.plan([(keys[i].wire_key, -1, "")])

    busy = [threading.Thread(target=plan, args=(i,)) for i in (0, 1)]
    for t in busy:
        t.start()
    assert entered.acquire(timeout=5.0) and entered.acquire(timeout=5.0)
    started = time.monotonic()
    cheap = keys[3].wire_key
    items, truncated = log.plan([
        (keys[2].wire_key, -1, ""),
        (cheap, 2, _checksum(codes[cheap][2])),
    ])
    elapsed = time.monotonic() - started
    gate.set()
    for t in busy:
        t.join(10.0)
    assert peak[0] <= 2, f"{peak[0]} concurrent absolute encodes"
    assert elapsed < 2.0
    assert truncated
    assert [(i.wire_key, i.kind) for i in items] == [(cheap, "patch")]
    assert log.metrics()["evl_plan_encode_busy"] == 1
    for i in (0, 1):
        served, _ = results[i]
        assert served[0].kind == "keyframe" and served[0].new_version == 3
    # Slots free again: the deferred key is encoded on the next sync.
    items, truncated = log.plan([(keys[2].wire_key, -1, "")])
    assert not truncated and items[0].kind == "keyframe"
    assert _decode_item(items[0]).codes.equal(codes[keys[2].wire_key][3])


def test_r5b_no_base_absolute_after_install_needs_no_sql_and_no_encode(
    evl_store, evl_log, monkeypatch,
):
    """The applier knows the absolute blob of every version it snapshots
    (the owner's keyframe, the relay's cadence snapshot): the first no-base
    request after the install serves it from metadata in memory."""
    log = evl_log()
    codes, frames = _history(8)
    _feed(log, frames[:1])   # owner keyframe v1

    def forbidden(*args, **kwargs):
        raise AssertionError("absolute served via SQL/encode despite a known snapshot")

    with monkeypatch.context() as m:
        m.setattr(evl_store, "evl_snapshots", forbidden)
        m.setattr(evl_store, "evl_cache_get", forbidden)
        m.setattr(log, "_encode_absolute", forbidden)
        items, truncated = log.plan([(WIRE, -1, "")])
    assert not truncated and items[0].new_version == 1
    assert _decode_item(items[0]).codes.equal(codes[1])
    _feed(log, frames[1:8])   # patches to v8 = the relay's cadence snapshot
    with monkeypatch.context() as m:
        m.setattr(evl_store, "evl_snapshots", forbidden)
        m.setattr(evl_store, "evl_cache_get", forbidden)
        m.setattr(log, "_encode_absolute", forbidden)
        items, truncated = log.plan([(WIRE, -1, "")])
    assert not truncated and items[0].new_version == 8
    assert _decode_item(items[0]).codes.equal(codes[8])


# ------------------------------------------------------------------ R2 --


class _CountingRLock:
    """RLock that counts OUTERMOST acquisitions per thread-name prefix."""

    def __init__(self):
        self._lock = threading.RLock()
        self._local = threading.local()
        self.counts = {}

    def acquire(self, blocking=True, timeout=-1):
        got = self._lock.acquire(blocking, timeout)
        if got:
            depth = getattr(self._local, "depth", 0)
            if depth == 0:
                name = threading.current_thread().name
                prefix = "applier" if name.startswith("evl-applier-") else "other"
                self.counts[prefix] = self.counts.get(prefix, 0) + 1
            self._local.depth = depth + 1
        return got

    def release(self):
        self._local.depth -= 1
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()


def _append_paused(log, frames):
    """Append with the applier paused, so it sees one backlog (a burst)."""
    log.pause()
    entries = []
    for frame in frames:
        appended, entry, reason = log.append(frame, composer_id=1)
        assert appended, reason
        entries.append(entry)
    return entries


def test_r2_applier_bookkeeping_is_one_transaction_per_batch(
    evl_store, evl_log, monkeypatch,
):
    """b134 relay_d: ~6 EVL-lock round-trips per applied row (mark, snapshot
    rows, retention reads + prune, cursor) held the applier at 0.65x of the
    arrival rate. A backlog is now bookkept in O(pages) lock holds, and
    the watermark still means "marked applied"."""
    monkeypatch.setenv("MESH_EVL_APPLIER_WORKERS", "1")
    counting = _CountingRLock()
    evl_store._evl_lock = counting
    log = evl_log()
    codes, frames = _history(64)
    entries = _append_paused(log, frames)
    counting.counts.clear()
    log.resume()
    assert log.wait_applied(entries[-1].lsn, 20.0)
    applier_holds = counting.counts.get("applier", 0)
    assert applier_holds <= 16, f"{applier_holds} EVL lock holds for 64 rows"
    # Waking on the watermark means every mark, snapshot and prune landed.
    rows = evl_store.evl_rows(RUN, WIRE)
    assert rows and all(r["applied"] == 1 for r in rows)
    assert [s["version"] for s in evl_store.evl_snapshots(RUN, WIRE)] == [64, 56]
    assert [r["new_version"] for r in rows] == list(range(56, 65))
    items, _ = log.plan([(WIRE, 63, _checksum(codes[63]))])
    assert [(i.kind, i.new_version) for i in items] == [("patch", 64)]


def test_r2_each_applier_worker_reads_only_its_own_rows(
    evl_store, evl_log, monkeypatch,
):
    from mesh.runtime.async_expert_state import ExpertStateKey

    monkeypatch.setenv("MESH_EVL_APPLIER_WORKERS", "4")
    log = evl_log()
    read = []
    real = evl_store.evl_rows_after

    def counting(*args, **kwargs):
        rows = real(*args, **kwargs)
        read.append(len(rows))
        return rows

    monkeypatch.setattr(evl_store, "evl_rows_after", counting)
    frames = []
    for i in range(8):
        frames += _history(4, key=ExpertStateKey(layer_index=9, expert_id=i), seed=90 + i)[1]
    entries = _append_paused(log, frames)
    read.clear()
    log.resume()
    assert log.wait_applied(entries[-1].lsn, 20.0)
    assert sum(read) == len(frames), f"appliers read {sum(read)} rows for {len(frames)}"
    assert log.metrics()["evl_applied"] == len(frames)


class _Kill(BaseException):
    """Process death at an arbitrary point (not an Exception: no fallback)."""


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("kill_at", [1, 2, 18, 20, 30, "last"])
def test_r2_crash_mid_batch_leaves_no_row_marked_applied(
    tmp_path, monkeypatch, kill_at,
):
    """Kill the applier between two steps of its bookkeeping batch, reopen
    the store: none of the batch is durable (no mark, no snapshot row, no
    prune, no cursor), and recovery rebuilds the exact bank and marks only
    rows it installs."""
    import sqlite3

    from mesh.runtime.backbone.expert_log import ExpertVersionLog
    from mesh.runtime.backbone.store import BackboneStore

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_EVL_APPLIER_WORKERS", "1")
    monkeypatch.setenv("MESH_EVL_APPLIER_FLUSH_MS", "600000")
    monkeypatch.setenv("MESH_EVL_APPLIER_FLUSH_OPS", "1000000")
    path = str(tmp_path / "state.db")
    store = BackboneStore(path)
    log = ExpertVersionLog(RUN, store)
    log.start()
    codes, frames = _history(17)
    entries = _append_paused(log, frames)
    real = store._evl_bookkeeping_op_locked
    calls = []

    def dying(run_id, op):
        calls.append(op[0])
        if (kill_at == "last" and op[0] == "cursor") or len(calls) == kill_at:
            raise _Kill()
        return real(run_id, op)

    monkeypatch.setattr(store, "_evl_bookkeeping_op_locked", dying)
    log.resume()
    log._worker_threads[0].join(20.0)
    assert calls and not log._worker_threads[0].is_alive()   # the worker died
    assert not log.wait_applied(entries[-1].lsn, 0.0)
    log.close()
    store.close()

    evl = sqlite3.connect(BackboneStore._evl_db_path(path))
    try:
        assert evl.execute("SELECT COUNT(*) FROM expert_log WHERE applied=1").fetchone()[0] == 0
        assert evl.execute("SELECT COUNT(*) FROM expert_log").fetchone()[0] == 17
        assert evl.execute("SELECT COUNT(*) FROM expert_snapshots").fetchone()[0] == 0
        assert evl.execute("SELECT MAX(lsn) FROM evl_cursor").fetchone()[0] == 0
    finally:
        evl.close()

    monkeypatch.undo()
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    store = BackboneStore(path)
    try:
        log = ExpertVersionLog(RUN, store)
        log.start()
        try:
            assert log.tail() == {WIRE: (17, _checksum(codes[17]))}
            applied = [r for r in store.evl_rows(RUN, WIRE) if r["applied"]]
            assert applied and max(r["new_version"] for r in applied) == 17
            items, _ = log.plan([(WIRE, -1, "")])
            assert _decode_item(items[0]).codes.equal(codes[17])
        finally:
            log.close()
    finally:
        store.close()


def test_r2_duplicate_keyframe_never_moves_the_watermark_past_other_rows(
    evl_store, evl_log, monkeypatch,
):
    """The same-content republish path jumped the applied watermark to its
    own lsn, past rows other workers had not processed yet."""
    log = evl_log()
    codes, frames = _history(2)
    _feed(log, frames[:1])
    codes2, frames2 = _history(2, key=KEY2, seed=7)
    pending = _append_paused(log, frames2[:1])[0]          # unprocessed row
    dup = _append_paused(log, [
        _keyframe(codes[1], version=1, update_id="kf-1-again").to_bytes()
    ])[0]
    assert dup.lsn > pending.lsn
    log._install_entry(dup)
    assert not log.wait_applied(pending.lsn, 0.2)
    log.resume()
    assert log.wait_applied(dup.lsn, 10.0)
    assert log.tail()[KEY2.wire_key][0] == 1


# ------------------------------------------- Review round 1: P1 fixes --


@pytest.mark.parametrize("path", ["bundle", "trunk_blob", "tombstone"])
def test_collect_racing_put_and_reference_commit_never_strands_a_row(
    tmp_path, monkeypatch, path,
):
    """put() dedup-hits bytes nothing references yet; a concurrent collect
    runs before the caller commits the row naming them. The committed row
    must never point at missing bytes (Review r1 P1: put_bundle and
    trunk_put_blob commit the returned cid with no restore check)."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        payload = b"" if path == "tombstone" else b"bundle-bytes" * 100
        cid = store.blobs.put(payload)          # present, unreferenced
        real_put = store.blobs.put

        def put_then_collect(data, **kwargs):
            out = real_put(data, **kwargs)
            if data == payload:
                # The collector runs between the put and the row commit.
                seen = dict(store.metrics)
                store._defer_collect({out})
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if (store.metrics.get("blob_collect_unlinked", 0) > seen.get("blob_collect_unlinked", 0)
                            or store.metrics.get("blob_collect_pinned", 0) > seen.get("blob_collect_pinned", 0)):
                        break
                    time.sleep(0.005)
            return out

        monkeypatch.setattr(store.blobs, "put", put_then_collect)
        if path == "bundle":
            got = store.put_bundle(run_id="r", channel="c", version=1, term=1,
                                   payload=payload, checksum="x", published_at=1.0)
        elif path == "trunk_blob":
            got = store.trunk_put_blob("r", payload, kind="absolute", now=1.0)
        else:
            store.put_tombstone(run_id="r", round_key="round-1", fenced_at=1.0)
            got = cid
        monkeypatch.undo()
        store.drain_blob_collection()
        assert got == cid
        assert store.blobs.has(cid), "committed row references a collected blob"
        assert store.blobs.get(cid) == payload
    finally:
        store.close()


def test_hold_pins_a_cid_against_detach_until_released(tmp_path):
    blobs = BlobStore(str(tmp_path / "blobs"))
    with blobs.hold(b"pinned") as cid:
        assert blobs.detach(cid) == BlobStore.PINNED and blobs.has(cid)
        with blobs.hold(b"pinned"):
            pass
        assert blobs.detach(cid) == BlobStore.PINNED   # outer hold still open
    retired = blobs.detach(cid)
    assert retired not in (None, BlobStore.PINNED) and not blobs.has(cid)
    assert blobs.dispose(retired) and blobs.size_bytes() == 0
    # A hold whose detach ran BEFORE the pin republishes the bytes.
    with blobs.hold(b"pinned") as again:
        assert again == cid and blobs.get(cid) == b"pinned"


def test_failed_bookkeeping_op_holds_the_cursor_and_is_retried(
    evl_store, evl_log, monkeypatch,
):
    """Review r1 P1: in per-op fallback a failed mark/snapshot op was logged
    and dropped while the page's cursor op (last) still committed and the
    watermark passed the row. The cursor and watermark must stay behind
    the first failed op, and that op must be retried."""
    import sqlite3

    monkeypatch.setenv("MESH_EVL_APPLIER_WORKERS", "1")
    log = evl_log()
    codes, frames = _history(6)
    entries = _append_paused(log, frames)
    bad = entries[3].lsn

    def batch_fails(*args, **kwargs):
        raise RuntimeError("checkpoint_hold")

    real_mark = evl_store.evl_mark_applied
    gate = threading.Event()
    attempts = []

    def flaky_mark(lsn):
        if int(lsn) == bad:
            attempts.append(lsn)
            if not gate.is_set():
                raise sqlite3.OperationalError("database is locked")
        return real_mark(lsn)

    monkeypatch.setattr(evl_store, "evl_apply_bookkeeping", batch_fails)
    monkeypatch.setattr(evl_store, "evl_mark_applied", flaky_mark)
    log.resume()
    deadline = time.monotonic() + 10.0
    while len(attempts) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(attempts) >= 3, "the failed op was not retried"
    assert not log.wait_applied(bad, 0.0), "watermark passed a failed mark"
    assert (evl_store.evl_get_cursor(RUN, 0) or 0) < bad, "cursor passed a failed mark"
    applied = {r["lsn"]: r["applied"] for r in evl_store.evl_rows(RUN)}
    assert applied[bad] == 0
    gate.set()
    assert log.wait_applied(entries[-1].lsn, 10.0)
    applied = {r["lsn"]: r["applied"] for r in evl_store.evl_rows(RUN)}
    assert applied[bad] == 1
    assert evl_store.evl_get_cursor(RUN, 0) >= entries[-1].lsn
    assert log.tail()[WIRE][0] == 6


# ------------------------------------------------ stability: S1-S3 --


def test_s1_ingest_is_refused_transiently_while_apply_lags_then_resumes(
    evl_store, evl_log, monkeypatch,
):
    """append had no lag check: a relay whose applier fell behind kept
    accepting and never caught up. Above the bound NEW ingest is refused
    ``ingest_busy`` (transient for owners and relay forwards: they retry),
    whole publications at a time, until the applier is back under half
    the bound -- then ingest resumes."""
    from mesh.runtime.backbone.outage import classify_relay_nack

    monkeypatch.setenv("MESH_BACKBONE_EVL_INGEST_MAX_LAG", "8")
    log = evl_log()
    codes, frames = _history(12)
    entries = _append_paused(log, frames[:9])            # lag 9 > 8
    appended, entry, reason = log.append(frames[9], composer_id=1)
    assert (appended, entry, reason) == (False, None, "ingest_busy")
    assert log.append_many(frames[9:11], composer_id=1) == [(False, None, "ingest_busy")] * 2
    assert classify_relay_nack("evl_refused:ingest_busy") == "transient"
    # Passive mailbox-lane ingest has no retry path: never refused.
    assert log.append_many(frames[9:10], composer_id=1, backpressure=False)[0][0]
    log.resume()
    assert log.wait_applied(log.last_lsn(), 10.0)
    appended, entry, reason = log.append(frames[10], composer_id=1)
    assert appended, reason
    assert log.wait_applied(entry.lsn, 10.0)
    assert log.tail()[WIRE][0] == 11
    m = log.metrics()
    assert m["evl_ingest_shed_started"] == 1 and m["evl_ingest_resumed"] == 1


def test_s1_ingest_hysteresis_holds_until_half_the_bound(evl_store, evl_log, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_EVL_INGEST_MAX_LAG", "8")
    log = evl_log()
    _append_paused(log, _history(9)[1])
    assert log.apply_lagging()                            # lag 9 > 8
    with log._done_cv:
        log._applied_watermark = log._last_lsn - 6       # 6 <= 8 but > 4
    assert log.apply_lagging(), "resumed before the hysteresis floor"
    with log._done_cv:
        log._applied_watermark = log._last_lsn - 4
    assert not log.apply_lagging()


def _fake_servicer(monkeypatch):
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    svc = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0, workers=2,
    ))
    svc._stop.set()
    monkeypatch.setattr(svc, "_require_evl_enabled", lambda context: None)
    return svc


@pytest.mark.parametrize("lagging", [True, False])
def test_s2_anti_entropy_pull_pauses_while_local_apply_lags(monkeypatch, lagging):
    from mesh.runtime.backbone import backbone_pb2 as pb

    class Log:
        def apply_lagging(self):
            return lagging

        def root(self):
            return "mine"

    calls = []

    class Stub:
        def SyncExperts(self, request, timeout=None):
            calls.append(request)
            yield pb.SyncExpertsResponse(header=True, root_match=True, done=True)

    svc = _fake_servicer(monkeypatch)
    try:
        monkeypatch.setattr(svc, "_peer_stub", lambda endpoint, grpc_only=True: Stub())
        svc._evl_pull_from_peer("ae-run", Log(), "peer:1")
        if lagging:
            assert calls == [], "want_all pull ran while local apply lagged"
            assert svc._metrics.get("evl_anti_entropy_paused_apply_lag") == 1.0
        else:
            assert len(calls) == 1   # resumes once caught up
    finally:
        monkeypatch.undo()
        svc.shutdown()


def test_s3_sync_sheds_planning_when_every_plan_slot_is_busy(monkeypatch):
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_EVL_MAX_CONCURRENT_PLANS", "1")
    entered, release = threading.Event(), threading.Event()

    class Log:
        def last_lsn(self):
            return 5

        def applied_lsn(self):
            return 5

        def wait_applied(self, lsn, timeout_s):
            return True

        def root(self):
            return "relay"

        def keys_known(self):
            return 1

        def plan(self, have, **kwargs):
            entered.set()
            release.wait(10.0)
            return [], False

    svc = _fake_servicer(monkeypatch)
    log = Log()
    monkeypatch.setattr(svc, "_evl_for", lambda run_id: log)
    request = pb.SyncExpertsRequest(
        run_id="plan-run", root="consumer",
        have=[pb.StateHave(wire_key="k", version=1, checksum="c")],
    )
    try:
        first = threading.Thread(target=lambda: list(svc.SyncExperts(request, None)))
        first.start()
        assert entered.wait(5.0)
        out = {}
        second = threading.Thread(target=lambda: out.setdefault(
            "msgs", list(svc.SyncExperts(request, None))))
        second.start()
        second.join(2.0)
        shed_fast = not second.is_alive()
        release.set()
        first.join(5.0)
        second.join(5.0)
        assert shed_fast, "a sync queued behind a busy plan instead of shedding"
        trailer = out["msgs"][-1]
        assert trailer.done and trailer.truncated and not trailer.items
        assert svc._metrics.get("evl_sync_plan_shed") == 1.0
        # The slot is free again: the next sync plans normally.
        entered.clear()
        msgs = list(svc.SyncExperts(request, None))
        assert entered.is_set() and msgs[-1].done and not msgs[-1].truncated
    finally:
        release.set()
        monkeypatch.undo()
        svc.shutdown()


# ------------------------------------------- bench follow-up: R5a burst --


def test_r5a_default_encode_cap_does_not_serialize_a_census(monkeypatch):
    """Bench 2026-09-24: a default cap of 2 serialized the startup census
    (lag peak 314 s vs 191 s uncapped). The default scales with cores and
    is never below 8."""
    from mesh.runtime.backbone.expert_log import _encode_slots

    monkeypatch.delenv("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", raising=False)
    slots = _encode_slots()
    expected = max(8, (os.cpu_count() or 2) // 2)
    assert all(slots.acquire(blocking=False) for _ in range(expected))
    assert not slots.acquire(blocking=False)
    monkeypatch.setenv("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", "0")
    assert _encode_slots() is None


def test_budget_cut_names_patch_serving_instead_of_other(
    evl_store, evl_log, monkeypatch,
):
    """truncated_budget_other hid where burst pages spent their budget: the
    slot clone under the bank lock and logged step/chain serving (EVL-lock
    SQL + blob reads) now have their own reasons."""
    from mesh.runtime.async_expert_state import ExpertStateKey

    monkeypatch.setenv("MESH_BACKBONE_EVL_PLAN_BUDGET_S", "0.5")
    log = evl_log()
    have = []
    for i in range(3):
        key = ExpertStateKey(layer_index=11, expert_id=i)
        codes, frames = _history(3, key=key, seed=300 + i)
        _feed(log, frames)
        have.append((key.wire_key, 2, _checksum(codes[2])))
    real = log._logged_step

    def slow_step(*args, **kwargs):
        time.sleep(0.3)
        return real(*args, **kwargs)

    monkeypatch.setattr(log, "_logged_step", slow_step)
    items, truncated = log.plan(have)
    assert truncated and items
    m = log.metrics()
    assert m.get("evl_plan_truncated_budget_patch") == 1
    assert not m.get("evl_plan_truncated_budget_other")
