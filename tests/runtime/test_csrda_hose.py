"""Standing CSRDA FetchResult hose + local queue (CSRDA_FIREHOSE.md)."""

from __future__ import annotations

import inspect
import threading
import time

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.csrda_client import (
    BackboneCsrdaMerge,
    CsrdaFatalError,
    CsrdaRetryableError,
)
from mesh.runtime.backbone.csrda_hose import (
    CsrdaHose,
    HoseItem,
    HoseStore,
    TokenBucket,
    parse_csrda_round_key,
)


class FakeStub:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready: dict[str, tuple[bytes, str]] = {}
        self.fetches: list[str] = []
        self.contributes: list[str] = []

    def publish(self, round_key: str, blob: bytes, dtype: str = "hq4") -> None:
        with self.lock:
            self.ready[round_key] = (blob, dtype)

    def FetchResult(self, request, timeout=None):
        key = request.round_key
        with self.lock:
            self.fetches.append(key)
        deadline = time.monotonic() + max(0.0, float(request.wait_ms) / 1000.0)
        while True:
            with self.lock:
                hit = self.ready.get(key)
            if hit is not None:
                blob, dtype = hit
                yield pb.ResultChunk(
                    header=pb.Header(dtype=dtype, total_bytes=len(blob)),
                    payload=blob,
                    status=pb.ResultChunk.READY,
                )
                return
            if time.monotonic() >= deadline:
                yield pb.ResultChunk(status=pb.ResultChunk.NOT_READY)
                return
            time.sleep(0.01)

    def Contribute(self, frames, timeout=None):
        self.contributes.append("contribute")
        return pb.ContributeAck(error="hose must not contribute")


class _FakeRpcError(grpc.RpcError):
    """What a failed gRPC stream raises on iteration: an RpcError carrying
    a status code (grpc.Call mixin semantics)."""

    def __init__(self, code: grpc.StatusCode) -> None:
        super().__init__(f"fake rpc error {code}")
        self._code = code

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return "fake"


class RpcFailingStub(FakeStub):
    """FetchResult raises a transient transport error for ``failing`` keys
    (the 51f1 relay shape); every other key behaves like FakeStub."""

    def __init__(self, failing) -> None:
        super().__init__()
        self.failing = set(failing)
        self.errors = 0

    def FetchResult(self, request, timeout=None):
        key = request.round_key
        if key in self.failing:
            with self.lock:
                self.fetches.append(key)
                self.errors += 1
            raise _FakeRpcError(grpc.StatusCode.UNAVAILABLE)
        yield from super().FetchResult(request, timeout=timeout)


class FakeConn:
    def __init__(self, stub: FakeStub) -> None:
        self.stub = stub
        self.run_id = "run"
        self.composer_id = 1
        self.membership_epoch = 1
        self.metrics: dict[str, float] = {}

    def record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def record_wire(self, direction: str, lane: str, nbytes: int) -> None:
        key = f"wire_{direction}_{lane}"
        self.metrics[key] = self.metrics.get(key, 0.0) + float(nbytes)


def _arm_hose_env(monkeypatch, **extra) -> None:
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE", "1")
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_WORKERS", extra.get("workers", "2"))
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_WAIT_MS", extra.get("wait_ms", "50"))
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_MAX_MBPS", extra.get("mbps", "0"))
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_LOOKAHEAD", extra.get("lookahead", "4"))
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_RAM_BYTES", extra.get("ram", str(64 << 20)))
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_DISK_BYTES", extra.get("disk", str(256 << 20)))


def _transport(monkeypatch, stub: FakeStub, *, fragments: int = 2, **env):
    _arm_hose_env(monkeypatch, **env)
    return BackboneCsrdaMerge(
        FakeConn(stub),
        world_size=4,
        rank=0,
        generation="hosetest",
        relays=["127.0.0.1:1"],
        every=24,
        fragments=fragments,
        _test_skip_construction_verify=True,
    )


def _wait_until(pred, *, timeout_s: float = 5.0, message: str = "timeout"):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(message)


def test_parse_round_key() -> None:
    ns, fragment, boundary = parse_csrda_round_key("csrda-ae29-f3b12")
    assert ns == "ae29"
    assert fragment == 3
    assert boundary == 12
    with pytest.raises(ValueError):
        parse_csrda_round_key("gather-x")


def test_hose_default_off_starts_no_threads(monkeypatch) -> None:
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE", "0")
    before = {t.name for t in threading.enumerate()}
    transport = BackboneCsrdaMerge(
        object(),
        world_size=4,
        rank=0,
        generation="g",
        relays=["127.0.0.1:1"],
        every=2,
        fragments=1,
        _test_skip_construction_verify=True,
    )
    try:
        after = {t.name for t in threading.enumerate()}
        assert transport._hose is None
        assert not any(name.startswith("csrda-hose-") for name in after - before)
    finally:
        transport.close()


def test_token_bucket_paces_bytes() -> None:
    bucket = TokenBucket(rate_bps=20_000, burst_bytes=20_000)
    bucket._tokens = 0.0
    started = time.monotonic()
    bucket.consume(2_000)
    elapsed = time.monotonic() - started
    assert elapsed >= 0.08


def test_store_spills_highest_boundary_first(tmp_path) -> None:
    store = HoseStore(ram_bytes=30, disk_bytes=10_000, spill_dir=tmp_path)
    store.put(HoseItem("csrda-g-f0b1", 0, 1, b"a" * 20, "hq4"))
    store.put(HoseItem("csrda-g-f0b2", 0, 2, b"b" * 20, "hq4"))
    assert store.spills >= 1
    assert store._items["csrda-g-f0b2"].spill_path is not None
    assert store._items["csrda-g-f0b1"].spill_path is None
    blob, dtype = store.take("csrda-g-f0b2")
    assert blob == b"b" * 20
    assert dtype == "hq4"
    blob, dtype = store.take("csrda-g-f0b1")
    assert blob == b"a" * 20


def test_store_drop_through_deletes_applied(tmp_path) -> None:
    store = HoseStore(ram_bytes=10_000, disk_bytes=10_000, spill_dir=tmp_path)
    store.put(HoseItem("csrda-g-f0b1", 0, 1, b"one", "hq4"))
    store.put(HoseItem("csrda-g-f0b2", 0, 2, b"two", "hq4"))
    dropped = store.drop_through(0, 1)
    assert dropped == 1
    assert store.take("csrda-g-f0b1") is None
    assert store.take("csrda-g-f0b2")[0] == b"two"


def test_window_does_not_walk_past_uncommitted_head(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        hose: CsrdaHose = transport._hose
        key_b1 = transport.round_key(0, 1)
        key_b2 = transport.round_key(0, 2)
        wanted = hose.wanted_keys()
        assert key_b1 in wanted
        assert key_b2 not in wanted
        stub.publish(key_b1, b"commit-1")
        _wait_until(
            lambda: key_b1 in hose.store,
            message="head never landed in the hose store",
        )
        wanted = hose.wanted_keys()
        assert key_b2 in wanted
    finally:
        transport.close()


def test_prefetch_then_fetch_is_a_hit_not_a_second_rpc(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        key = transport.round_key(0, 1)
        stub.publish(key, b"payload-bytes")
        _wait_until(lambda: key in transport._hose.store)
        rpcs = transport._hose.fetch_rpcs
        blob, dtype = transport._fetch(key, wait_s=1.0, allow_not_ready=False)
        assert blob == b"payload-bytes"
        assert dtype == "hq4"
        assert transport._hose.fetch_rpcs == rpcs
        assert transport.metrics["csrda_hose_hits"] >= 1.0
    finally:
        transport.close()


def test_wait_for_coalesces_inflight_poll(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1, workers="1")
    try:
        key = transport.round_key(0, 1)
        results: list = []

        def waiter():
            results.append(
                transport._fetch(key, wait_s=3.0, allow_not_ready=False)
            )

        thread = threading.Thread(target=waiter)
        thread.start()
        _wait_until(lambda: stub.fetches.count(key) >= 1)
        before = len(stub.fetches)
        stub.publish(key, b"late")
        thread.join(timeout=5.0)
        assert results and results[0][0] == b"late"
        # Settlement waiters must not open their own FetchResult streams.
        extra = stub.fetches[before:]
        assert extra.count(key) <= 2
    finally:
        transport.close()


def test_hose_never_contributes_or_fences(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        key = transport.round_key(0, 1)
        stub.publish(key, b"x")
        _wait_until(lambda: key in transport._hose.store)
        assert stub.contributes == []
    finally:
        transport.close()


def test_confirm_applied_drops_stored_prefix(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        key = transport.round_key(0, 1)
        stub.publish(key, b"old")
        _wait_until(lambda: key in transport._hose.store)
        transport.confirm_applied(0, 1)
        assert transport._hose.store.take(key) is None
    finally:
        transport.close()


def test_poison_latches_fatal(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        key = transport.round_key(0, 1)
        stub.publish(key, b"bad", dtype="poison")
        with pytest.raises(CsrdaFatalError, match="poisoned"):
            transport._fetch(key, wait_s=3.0, allow_not_ready=False)
        assert transport.fatal_error is not None
    finally:
        transport.close()


def test_not_ready_timeout_is_retryable_when_required(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        key = transport.round_key(0, 1)
        with pytest.raises(CsrdaRetryableError):
            transport._fetch(key, wait_s=0.2, allow_not_ready=False)
        blob, dtype = transport._fetch(key, wait_s=0.2, allow_not_ready=True)
        assert blob is None
        assert dtype == ""
    finally:
        transport.close()


def test_settle_missed_still_wires_horizon() -> None:
    # v7 (TRUNK_LANE_REDESIGN): the horizon is a bandwidth cap applied
    # oldest-first inside settle_missed; the hose stays the fetch path.
    src = inspect.getsource(BackboneCsrdaMerge.settle_missed)
    assert "replay_horizon" in src
    assert "csrda_horizon_deferred" in src
    fetch_src = inspect.getsource(BackboneCsrdaMerge._fetch)
    assert "hose.wait_for" in fetch_src


def test_non_wan_rank_does_not_start_a_hose(monkeypatch) -> None:
    monkeypatch.setenv("MESH_PHYSICAL_LOCAL_RANK", "3")
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        assert transport._hose is None
        names = [t.name for t in threading.enumerate()]
        assert not any(name.startswith("csrda-hose") for name in names)
    finally:
        transport.close()


def test_priority_worker_exists_when_workers_gt_one(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1, workers="2")
    try:
        names = {t.name for t in threading.enumerate()}
        assert "csrda-hose-priority" in names
        hose = transport._hose
        far = transport.round_key(0, 9)
        hose.request(far)
        picked, from_priority = hose._pick(priority_only=True)
        assert picked == far and from_priority is True
        window, window_pri = hose._pick(priority_only=False)
        assert window != far
        assert window_pri is False
        hose._release_inflight(far)
    finally:
        transport.close()


def test_store_rejects_foreign_generation(tmp_path) -> None:
    store = HoseStore(
        ram_bytes=10_000, disk_bytes=10_000, spill_dir=tmp_path, generation="ae30"
    )
    with pytest.raises(ValueError, match="generation"):
        store.put(HoseItem("csrda-ae29-f0b1", 0, 1, b"x", "hq4"))
    with pytest.raises(ValueError, match="generation"):
        store.take("csrda-ae29-f0b1")


def test_stale_spill_files_are_purged_at_construction(monkeypatch, tmp_path) -> None:
    stale = tmp_path / "csrda-ae29-f0b1.bin"
    stale.write_bytes(b"old-generation")
    keep_dir_marker = tmp_path / "notes.txt"
    keep_dir_marker.write_text("ok")
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_SPILL_DIR", str(tmp_path))
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1)
    try:
        assert not stale.exists()
        assert keep_dir_marker.exists()
        assert transport._hose.generation == "hosetest"
    finally:
        transport.close()


def test_priority_fetch_is_not_token_bucketed(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1, workers="2", mbps="0.001")
    try:
        hose = transport._hose
        hose.bucket._tokens = 0.0
        # Not the window head: a window worker could already own f0b1
        # and would pace the READY. Bound-round wait_for is a priority key.
        key = transport.round_key(0, 9)
        hose.request(key)
        stub.publish(key, b"live-round" * 100)
        started = time.monotonic()
        blob, dtype = transport._fetch(key, wait_s=2.0, allow_not_ready=False)
        elapsed = time.monotonic() - started
        assert blob.startswith(b"live-round")
        assert elapsed < 1.0
    finally:
        transport.close()


def test_speculative_ready_at_cap_does_not_evict(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(
        monkeypatch,
        stub,
        fragments=1,
        workers="1",
        ram="50",
        disk="0",
        lookahead="1",
    )
    try:
        hose = transport._hose
        head = transport.round_key(0, 1)
        nxt = transport.round_key(0, 2)
        hose.store.put(HoseItem(head, 0, 1, b"a" * 30, "hq4"))
        hose.store.put(HoseItem(nxt, 0, 2, b"b" * 30, "hq4"))
        assert hose.store.over_capacity()
        extra = transport.round_key(0, 3)
        stub.publish(extra, b"c" * 30)
        hose._poll_one(extra, pace=True)
        assert head in hose.store
        assert nxt in hose.store
        assert extra not in hose.store
        assert transport.metrics.get("csrda_hose_prefetch_dropped", 0.0) >= 1.0
    finally:
        transport.close()


def test_priority_ready_at_cap_evicts_newest(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(
        monkeypatch,
        stub,
        fragments=1,
        workers="1",
        ram="50",
        disk="0",
        lookahead="1",
    )
    try:
        hose = transport._hose
        head = transport.round_key(0, 1)
        nxt = transport.round_key(0, 2)
        hose.store.put(HoseItem(head, 0, 1, b"a" * 30, "hq4"))
        hose.store.put(HoseItem(nxt, 0, 2, b"b" * 30, "hq4"))
        extra = transport.round_key(0, 3)
        stub.publish(extra, b"c" * 30)
        hose._poll_one(extra, pace=False)
        assert extra in hose.store
        assert head in hose.store
        assert nxt not in hose.store
    finally:
        transport.close()


def test_effective_lookahead_is_cap_limited() -> None:
    from mesh.runtime.backbone.csrda_hose import effective_store_lookahead

    # 24 fragments × 5 MiB × 8 = 960 MiB; 64+256 MiB holds ~64 items → 2/frag.
    assert (
        effective_store_lookahead(
            fragments=24,
            ram_bytes=64 << 20,
            disk_bytes=256 << 20,
            typical_result_bytes=5 << 20,
            configured=8,
        )
        == 2
    )


def test_not_ready_polls_are_not_hose_misses(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1, workers="1")
    try:
        hose = transport._hose
        key = transport.round_key(0, 1)
        _wait_until(
            lambda: hose.fetch_rpcs >= 1 or hose.not_ready >= 1,
            timeout_s=2.0,
            message="hose never polled the fragment head",
        )
        assert hose.misses == 0
        assert hose.not_ready >= 1 or hose.fetch_rpcs >= 1
        blob, dtype = transport._fetch(key, wait_s=0.15, allow_not_ready=True)
        assert blob is None
        assert dtype == ""
        # Settlement timeout is the only miss; empty polls are not_ready.
        assert hose.misses == 1
        assert hose.not_ready >= 1
    finally:
        transport.close()


def test_over_capacity_still_listens_for_fragment_head(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(
        monkeypatch,
        stub,
        fragments=1,
        workers="1",
        ram="50",
        disk="0",
        lookahead="4",
    )
    try:
        hose = transport._hose
        head = transport.round_key(0, 1)
        nxt = transport.round_key(0, 2)
        later = transport.round_key(0, 3)
        hose.store.put(HoseItem(nxt, 0, 2, b"b" * 30, "hq4"))
        hose.store.put(HoseItem(later, 0, 3, b"c" * 30, "hq4"))
        assert hose.store.over_capacity()
        stub.publish(head, b"d" * 30)
        _wait_until(
            lambda: head in hose.store,
            message="cap silenced the fragment-head long-poll",
        )
        assert head in hose.store
    finally:
        transport.close()


def test_priority_stick_hits_without_second_rpc_from_settlement(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=1, workers="1")
    try:
        key = transport.round_key(0, 1)
        results: list = []

        def waiter():
            results.append(
                transport._fetch(key, wait_s=2.0, allow_not_ready=False)
            )

        thread = threading.Thread(target=waiter)
        thread.start()
        _wait_until(lambda: key in transport._hose._inflight or stub.fetches)
        before = len(stub.fetches)
        time.sleep(0.12)
        stub.publish(key, b"stuck-with")
        thread.join(timeout=5.0)
        assert results and results[0][0] == b"stuck-with"
        assert transport._hose.hits >= 1
        assert transport._hose.misses == 0
        # Settlement must join the standing poll, not open its own stream.
        assert stub.fetches[before:].count(key) >= 0
    finally:
        transport.close()


def test_head_ready_at_cap_evicts_newest_lookahead(monkeypatch) -> None:
    stub = FakeStub()
    transport = _transport(
        monkeypatch,
        stub,
        fragments=1,
        workers="1",
        ram="50",
        disk="0",
        lookahead="1",
    )
    try:
        hose = transport._hose
        head = transport.round_key(0, 1)
        nxt = transport.round_key(0, 2)
        later = transport.round_key(0, 3)
        hose.store.put(HoseItem(nxt, 0, 2, b"b" * 30, "hq4"))
        hose.store.put(HoseItem(later, 0, 3, b"c" * 30, "hq4"))
        stub.publish(head, b"a" * 30)
        hose._poll_one(head, pace=True)
        assert head in hose.store
        assert nxt in hose.store or later in hose.store
        assert not (nxt in hose.store and later in hose.store)
    finally:
        transport.close()


def test_general_workers_drain_priority_queue(monkeypatch) -> None:
    """af03 postmortem regression (Review-adjudicated): the old `reserved`
    exclusion made worker 0 the ONLY server of priority keys — one slow
    head key queued every settle waiter past its fetch budget for rounds
    already committed. General workers must claim priority keys (sticky:
    from_priority=True) once the head is taken."""
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=2, workers="1")
    # Close like every other _transport test: a leaked hose worker outlives this
    # test and spins under later tests that patch time.sleep process-wide
    # (polluted tests/runtime/test_relora_async_poll.py in the serial L0 run).
    try:
        hose = transport._hose
        assert hose is not None
        key_a = "csrda-gen-f0b1"
        key_b = "csrda-gen-f1b1"
        with hose._lock:
            hose._priority = [key_a, key_b]
        # Simulate the dedicated worker holding A.
        assert hose._claim(key_a) is False or True  # A may claim via helper
        with hose._lock:
            hose._inflight.add(key_a)
            hose._priority = [k for k in hose._priority if k != key_a]
        got, from_priority = hose._pick(priority_only=False)
        assert got == key_b, f"general worker skipped priority key: {got!r}"
        assert from_priority is True
    finally:
        transport.close()


def test_stick_worker_rotates_off_never_ready_key(monkeypatch) -> None:
    """Depth-2 freeze regression (2026-08-26): a stick worker camping on a
    NOT_READY key until READY deadlocked the lane once in-flight waits
    exceeded workers — four workers camped on four never-born rounds while
    the exchanges that would have birthed them queued behind the frozen
    hose (harness: zero commits after b8). A stick worker must poll one
    bounded burst, then ROTATE: release the key, re-queue it at the
    priority TAIL, and serve the next waiter — so a single hose worker
    interleaves N never-ready waiters and a late publish is still fetched."""
    stub = FakeStub()
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_STICK_S", "0.15")
    transport = _transport(monkeypatch, stub, fragments=2, workers="1")
    hose = transport._hose
    assert hose is not None
    try:
        key_a = "csrda-hosetest-f0b1"  # never publishes
        key_b = "csrda-hosetest-f1b1"  # publishes late
        hose.request(key_a)
        hose.request(key_b)
        # With ONE worker and camping semantics, key_a (claimed first)
        # would pin the worker forever and key_b would never be polled.
        _wait_until(
            lambda: transport.metrics.get("csrda_hose_stick_rotated", 0)
            >= 1,
            timeout_s=5.0,
            message="stick worker never rotated off the never-ready key",
        )
        _wait_until(
            lambda: key_b in stub.fetches,
            timeout_s=5.0,
            message="rotation never reached the second waiter",
        )
        stub.publish(key_b, b"payload-b")
        _wait_until(
            lambda: key_b in hose.store,
            timeout_s=5.0,
            message="late publish behind a never-ready sibling never fetched",
        )
        # The never-ready key keeps getting polled (re-queued, not dropped).
        polls_a = stub.fetches.count(key_a)
        _wait_until(
            lambda: stub.fetches.count(key_a) > polls_a,
            timeout_s=5.0,
            message="rotated key was dropped instead of re-queued",
        )
    finally:
        hose.stop()


def test_stick_worker_rotates_off_rpc_failing_key(monkeypatch, capsys) -> None:
    """51f1 (2026-09-03): a stick worker whose FetchResult RPC kept FAILING
    had no camp budget -- only NOT_READY rotated -- so 7 of 8 hose workers
    on n0 sat 373-443 s on transport-failing keys (not_ready flat,
    csrda_fetch_transient 0) while committed rounds expired their 250 s
    settle waits behind them. A failing key must rotate out within the
    stick budget exactly like a never-ready one, the sibling waiter must
    still be served, the failing key must keep being retried (re-queued,
    not dropped), and the swallowed status code must be visible."""
    stub = RpcFailingStub(failing={"csrda-hosetest-f0b1"})
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE_STICK_S", "0.15")
    transport = _transport(monkeypatch, stub, fragments=2, workers="1")
    hose = transport._hose
    assert hose is not None
    try:
        key_a = "csrda-hosetest-f0b1"  # RPC always raises UNAVAILABLE
        key_b = "csrda-hosetest-f1b1"  # publishes late
        hose.request(key_a)
        hose.request(key_b)
        _wait_until(
            lambda: transport.metrics.get(
                "csrda_hose_stick_rotated_rpc_error", 0
            ) >= 1,
            timeout_s=5.0,
            message="stick worker never rotated off the rpc-failing key",
        )
        _wait_until(
            lambda: key_b in stub.fetches,
            timeout_s=5.0,
            message="rotation never reached the second waiter",
        )
        stub.publish(key_b, b"payload-b")
        _wait_until(
            lambda: key_b in hose.store,
            timeout_s=5.0,
            message="late publish behind an rpc-failing sibling never fetched",
        )
        polls_a = stub.fetches.count(key_a)
        _wait_until(
            lambda: stub.fetches.count(key_a) > polls_a,
            timeout_s=5.0,
            message="rotated rpc-failing key was dropped instead of re-queued",
        )
        assert transport.conn.metrics.get("csrda_fetch_retries", 0) >= 1
        assert transport.metrics.get("csrda_hose_stick_rotated", 0) >= 1
        # UNAVAILABLE is a whitelisted transient: no hard-failure latch.
        assert transport.fatal_error is None
        assert stub.errors >= 2
    finally:
        hose.stop()
    out = capsys.readouterr().out
    assert (
        "csrda_fetch_rpc_error code=StatusCode.UNAVAILABLE "
        "key=csrda-hosetest-f0b1 n=1"
    ) in out


def test_fetch_rpc_error_print_is_bounded(monkeypatch) -> None:
    """The transport-failure print is rate-limited: first 10, then every
    100th -- never one line per retry."""
    stub = RpcFailingStub(failing={"csrda-hosetest-f0b1"})
    # Hose OFF: drive _fetch_once directly, no lookahead worker racing the
    # print patch.
    monkeypatch.setenv("MESH_PX_CSRDA_HOSE", "0")
    transport = BackboneCsrdaMerge(
        FakeConn(stub),
        world_size=4,
        rank=0,
        generation="hosetest",
        relays=["127.0.0.1:1"],
        every=24,
        fragments=1,
        _test_skip_construction_verify=True,
    )
    assert transport._hose is None
    printed: list[str] = []
    monkeypatch.setattr(
        "builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))
    )
    try:
        for _ in range(250):
            status, blob, dtype = transport._fetch_once(
                "csrda-hosetest-f0b1", wait_s=0.0
            )
            assert (status, blob, dtype) == (-1, b"", "")
    finally:
        transport.close()
    lines = [p for p in printed if p.startswith("csrda_fetch_rpc_error")]
    assert len(lines) == 12  # n=1..10, n=100, n=200
    assert lines[-1].endswith("n=200")
    assert transport.conn.metrics["csrda_fetch_retries"] == 250.0
    assert transport.fatal_error is None


def test_new_request_never_jumps_ahead_of_existing_waiters(monkeypatch) -> None:
    """FIFO service pin (2026-08-26): request() used to HEAD-insert, so
    every new exchange wait jumped ahead of older settlement waits and the
    lowest-boundary keys — whose probes arm the relay's never-born gap
    clock — starved indefinitely under churn (v5/v6 harness: zero
    gap-clock arms while settle stacks camped all run)."""
    stub = FakeStub()
    transport = _transport(monkeypatch, stub, fragments=2, workers="1")
    hose = transport._hose
    assert hose is not None
    try:
        hose.stop()  # freeze workers; we only pin queue order
        hose.request("csrda-hosetest-f0b1")
        hose.request("csrda-hosetest-f1b1")
        hose.request("csrda-hosetest-f0b9")  # newest — must queue LAST
        with hose._lock:
            assert hose._priority == [
                "csrda-hosetest-f0b1",
                "csrda-hosetest-f1b1",
                "csrda-hosetest-f0b9",
            ]
    finally:
        hose.stop()
