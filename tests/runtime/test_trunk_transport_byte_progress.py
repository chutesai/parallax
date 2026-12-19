"""In-RPC byte progress for the trunk blob reads (join D5 interface, 2026-09-23).

A single large fragment on a slow-but-steady link must never hit a size-derived
deadline: the stall timer resets on BYTES received inside the fetch RPC, not only
on completed fragments. A stream that delivers nothing for the stall bound is
cancelled (a dead link still fails) and the sharded read falls back to the
rotating path.
"""
from __future__ import annotations

import threading
import time

import grpc
import pytest

from mesh.runtime import join_hydration as jh
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone import trunk_transport as tt


class _Cancelled(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.CANCELLED

    def details(self):
        return "cancelled"


class FakeCall:
    """A server-streaming response: yields ``frames`` ``gap_s`` apart; ``stall_after`` frames
    then blocks until cancelled (like a real gRPC call, cancel() unblocks with CANCELLED)."""

    def __init__(self, frames, *, gap_s=0.0, stall_after=None):
        self.frames = list(frames)
        self.gap_s = float(gap_s)
        self.stall_after = stall_after
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()
        return True

    def __iter__(self):
        for i, frame in enumerate(self.frames):
            if self.stall_after is not None and i >= self.stall_after:
                self.cancelled.wait(30.0)
                raise _Cancelled()
            if i and self.gap_s:
                if self.cancelled.wait(self.gap_s):
                    raise _Cancelled()
            yield frame


def _absolute_frames(blob: bytes, *, chunk: int, version: int = 7):
    cid = th.BlobStore.cid_of(blob)
    out = [pb.TrunkAbsoluteFrame(header=True, found=True, fragment_id=3, version=version, digest="d", cid=cid,
                                 total_bytes=len(blob))]
    out += [pb.TrunkAbsoluteFrame(payload=blob[i:i + chunk]) for i in range(0, len(blob), chunk)]
    return out


class FakeStub:
    def __init__(self, make_call):
        self.make_call = make_call
        self.timeouts = []
        self.calls = []

    def TrunkFetchAbsolute(self, request, timeout=None):
        self.timeouts.append(timeout)
        call = self.make_call()
        self.calls.append(call)
        return call


def _transport(stub, *, stall_s=None, timeout_s=0.2):
    t = tt.RelayLearnerTransport(None, run_id="r", stub=stub, timeout_s=timeout_s, start=False,
                                 backoff_s=0.0, backoff_max_s=0.0)
    t.byte_stall_s = stall_s
    return t


def test_watched_stream_passes_a_slow_but_steady_stream_and_counts_bytes_in_flight():
    progress = tt.ByteProgress()
    frames = [pb.TrunkAbsoluteFrame(payload=b"x" * 100) for _ in range(12)]
    call = FakeCall(frames, gap_s=0.05)                     # 0.55 s total, every gap << the 0.3 s stall bound
    seen = []
    t0 = time.monotonic()
    for frame in tt.watched_stream(call, what="t", stall_s=0.3, progress=progress):
        seen.append(progress.snapshot()["bytes"])           # counted AS each frame arrives, not at the end
    assert time.monotonic() - t0 > 0.5 and not call.cancelled.is_set()
    assert len(seen) == 12 and seen == sorted(seen) and seen[0] > 0 and seen[-1] == progress.snapshot()["bytes"]


def test_watched_stream_cancels_a_stream_that_stops_delivering_bytes():
    progress = tt.ByteProgress()
    frames = [pb.TrunkAbsoluteFrame(payload=b"x" * 10) for _ in range(5)]
    call = FakeCall(frames, stall_after=2)
    t0 = time.monotonic()
    with pytest.raises(tt.ByteStall, match="no bytes for") as info:
        list(tt.watched_stream(call, what="t", stall_s=0.3, progress=progress))
    elapsed = time.monotonic() - t0
    assert call.cancelled.is_set() and 0.25 <= elapsed < 5.0
    assert info.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED     # retryable: the read rotates relays
    assert progress.snapshot()["frames"] == 2


def test_fetch_absolute_outlives_the_fixed_deadline_on_a_steady_link_without_any_rpc_deadline():
    blob = bytes(range(256)) * 40                           # 10 KiB in 20 x 512 B frames
    stub = FakeStub(lambda: FakeCall(_absolute_frames(blob, chunk=512), gap_s=0.04))
    t = _transport(stub, stall_s=0.3, timeout_s=0.2)        # the legacy fixed deadline would be 0.2 s
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.wait(0.05):
            samples.append(t.stream_progress()["bytes"])
    watcher = threading.Thread(target=sample)
    watcher.start()
    t0 = time.monotonic()
    try:
        version, got = t.fetch_absolute(3, 7)
    finally:
        stop.set()
        watcher.join()
    assert got == blob and version == 7 and time.monotonic() - t0 > 0.6   # 3x the old deadline
    assert stub.timeouts == [t.fetch_max_s] and t.fetch_max_s == 21600.0  # no size-derived deadline, a finite cap
    assert any(0 < s < t.stream_progress()["bytes"] for s in samples)     # progress visible mid-fragment


def test_fetch_absolute_on_a_dead_link_fails_after_the_stall_bound_on_every_attempt():
    blob = b"y" * 4096
    stub = FakeStub(lambda: FakeCall(_absolute_frames(blob, chunk=512), stall_after=3))
    t = _transport(stub, stall_s=0.2)
    t0 = time.monotonic()
    with pytest.raises(tt.TrunkTransportError, match="DEADLINE_EXCEEDED:fetch_absolute: no bytes for"):
        t.fetch_absolute(3, 7)
    assert len(stub.calls) == t.max_attempts and all(c.cancelled.is_set() for c in stub.calls)
    assert time.monotonic() - t0 < 0.2 * t.max_attempts + 5.0


def test_legacy_fixed_deadline_without_a_byte_stall_bound(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_FETCH_STALL_S", raising=False)
    blob = b"z" * 2048
    stub = FakeStub(lambda: FakeCall(_absolute_frames(blob, chunk=512)))
    t = tt.RelayLearnerTransport(None, run_id="r", stub=stub, timeout_s=120.0, start=False)
    assert t.byte_stall_s is None
    assert t.fetch_absolute(3, 7) == (7, blob) and stub.timeouts == [120.0]
    assert t.stream_progress()["bytes"] >= len(blob)
    monkeypatch.setenv("MESH_TRUNK_FETCH_STALL_S", "300")
    assert tt.RelayLearnerTransport(None, run_id="r", stub=stub, start=False).byte_stall_s == 300.0


def test_policy_is_per_thread_the_poll_thread_keeps_its_deadline_and_its_bytes_are_not_lane_progress():
    blob = b"p" * 2048
    stub = FakeStub(lambda: FakeCall(_absolute_frames(blob, chunk=512)))
    t = _transport(stub, stall_s=None, timeout_s=120.0)
    lane = tt.ByteProgress()
    other = {}

    def poll_thread():
        other["result"] = t.fetch_absolute(3, 7)
    with t.blob_policy(stall_s=30.0, progress=lane, max_s=lambda: 42.0):
        worker = threading.Thread(target=poll_thread)
        worker.start()
        worker.join()
        assert t.fetch_absolute(3, 7) == (7, blob)
    assert other["result"] == (7, blob)
    assert sorted(stub.timeouts, key=lambda x: (x is None, x)) == [42.0, 120.0]   # policy thread: lane deadline
    assert lane.snapshot()["bytes"] > 0 and lane.snapshot()["bytes"] < t.stream_progress()["bytes"]
    t.fetch_absolute(3, 7)
    assert stub.timeouts[-1] == 120.0                          # the policy is gone after the scope


def test_early_close_cancels_the_call_and_bad_stall_values_are_refused(monkeypatch):
    call = FakeCall([pb.TrunkAbsoluteFrame(payload=b"x")] * 5, gap_s=0.01)
    gen = tt.watched_stream(call, what="t", stall_s=5.0)
    next(gen)
    gen.close()                                                # a parser that returned mid-stream
    assert call.cancelled.is_set()
    done = FakeCall([pb.TrunkAbsoluteFrame(payload=b"x")] * 2)
    list(tt.watched_stream(done, what="t", stall_s=5.0))
    assert not done.cancelled.is_set()                         # a fully consumed stream is not cancelled
    with pytest.raises(ValueError):
        list(tt.watched_stream(FakeCall([]), what="t", stall_s=float("inf")))
    for bad in ("inf", "nan", "-1"):
        monkeypatch.setenv("MESH_TRUNK_FETCH_STALL_S", bad)
        with pytest.raises(ValueError, match="MESH_TRUNK_FETCH_STALL_S"):
            tt.RelayLearnerTransport(None, run_id="r", stub=object(), start=False)
    monkeypatch.delenv("MESH_TRUNK_FETCH_STALL_S")
    t = _transport(FakeStub(lambda: FakeCall([])))
    with pytest.raises(ValueError):
        with t.blob_policy(stall_s=float("nan")):
            pass
    with t.blob_policy(stall_s=5.0, max_s=lambda: float("inf")):
        with pytest.raises(ValueError, match="deadline must be finite"):
            t.fetch_absolute(3, 7)
    monkeypatch.setenv("MESH_TRUNK_FETCH_MAX_S", "inf")
    with pytest.raises(ValueError, match="MESH_TRUNK_FETCH_MAX_S"):
        tt.RelayLearnerTransport(None, run_id="r", stub=object(), start=False)
    for key in ("trunk_timeout_s", "ceiling_safety", "stall_s", "min_rate_mbps"):
        with pytest.raises(ValueError, match="finite"):
            jh.JoinHydrationConfig(fleet_step=1, **{key: float("inf")})


def test_stall_floor_covers_two_relay_frames_at_the_minimum_rate():
    assert tt.MAX_FRAME_BYTES == th._CHUNK
    assert tt.min_stall_for_rate(250_000) == pytest.approx(2 * th._CHUNK / 250_000)   # ~33.6 s at 2 Mbit/s
    cfg = jh.JoinHydrationConfig(fleet_step=1, min_rate_mbps=0.05, stall_s=300.0)       # 50 kbit/s: 4 MiB > 11 min
    assert tt.min_stall_for_rate(cfg.min_rate_bytes_per_s) > 300.0


def test_join_trunk_lane_installs_a_worker_policy_with_its_own_progress_and_restores_it():
    """The joiner's trunk lane hands the HYDRATE workers a per-thread blob policy (byte stall, the lane's
    own progress counter, a deadline following the lane ceiling) and restores the previous one; bytes
    streamed for a fragment still in flight reset the lane's stall timer."""
    seen = []

    class Wire:
        timeout_s = 120.0

        def blob_policy(self, **kw):
            raise AssertionError("the lane never enters the policy itself (workers do)")

    class Learner:
        fragment_ids = [0]

        def __init__(self):
            self.transport = jh.LocalBaseTransport(Wire(), self)
            self.ready = []
            self.passes = 0
            self.policy = "prior"

        def set_hydrate_rpc_policy(self, policy):
            previous, self.policy = self.policy, policy
            return previous

        def metrics(self):
            return {"bytes_received": 0.0, "fragments": {0: {"needs_hydrate": True}}}

        def request_hydrate(self, ids, reason=""):
            pass

        def run_hydrate(self, ids):
            self.passes += 1
            seen.append(dict(self.policy))
            self.policy["progress"].note(1_000_000)          # bytes streamed, the fragment not yet complete
            if self.passes == 4:
                self.ready.append(type("I", (), {"fragment_id": 0, "kind": jh.INSTALL_HYDRATE, "version": 2,
                                                 "digest": "d"})())

        def poll_installs(self):
            out, self.ready = self.ready, []
            return out

        def swap_installs(self, items):
            pass

        def version(self, p):
            return 2

        def digest(self, p):
            return "d"

        def layout(self, p):
            return type("L", (), {"numel": 50_000_000})()

    clock = [0.0]
    cfg = jh.JoinHydrationConfig(fleet_step=1, trunk_timeout_s=900.0, stall_s=300.0, retry_s=250.0,
                                 progress_every_s=1e9)
    learner = Learner()
    # 4 passes x 250 s = 1000 s with no COMPLETED fragment until the last: only in-flight bytes keep it alive
    report = jh.hydrate_trunk(learner, cfg=cfg, clock=lambda: clock[0],
                              sleep=lambda s: clock.__setitem__(0, clock[0] + s), log=lambda *a, **k: None)
    assert report.hydrated == [0] and clock[0] >= 750
    assert seen and all(p["stall_s"] == 300.0 and callable(p["max_s"]) and p["max_s"]() >= 1.0 for p in seen)
    assert learner.policy == "prior"                          # restored after the lane

    class Silent(Learner):
        def run_hydrate(self, ids):
            self.passes += 1
    clock[0] = 0.0
    with pytest.raises(jh.JoinHydrationError, match="no progress for"):
        jh.hydrate_trunk(Silent(), cfg=cfg, clock=lambda: clock[0],
                         sleep=lambda s: clock.__setitem__(0, clock[0] + s), log=lambda *a, **k: None)
