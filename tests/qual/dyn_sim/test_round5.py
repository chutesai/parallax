"""Round 5 acceptance tests for the Stage 1 scale simulator.

Review review stage1_s_review_r4. Contract ids: B3.3.2, B7.4, AT-31.

A second invocation against the same ``--out`` admits trainers again.
An expired heartbeat is replaced. A stopped worker's progress file is a
hole. The sealed 128 watch budget is the etcd watcher gauge.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import grpc
import pytest

from mesh.identity.keys import NodeIdentity
from mesh.identity.signing import RpcSigner
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire import envelope
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim.metrics import BURST_WINDOW_S, MAX_SAMPLE_GAP_S, sustained_peak
from ops.qual.dyn_sim.real_sim import _finish, _gauge_points, read_worker_progress
from ops.qual.dyn_sim.real_worker import Trainer, _Channels, _empty, _progress
from tests.qual.dyn_sim.test_round4 import _Selector, _arm, _trainer


class _Args:
    def __init__(self):
        self.trainers = 1
        self.workers = 1
        self.duration = 60
        self.synthetic_payload_bytes = 0


class _RecordingScript:
    def __init__(self, steps):
        self.steps = list(steps)
        self.payloads: list[bytes] = []

    def __call__(self, channel):
        del channel
        return self

    def Heartbeat(self, message, timeout=None):
        del timeout
        self.payloads.append(message.SerializeToString())
        step = self.steps.pop(0)

        async def go():
            if step == "deadline":
                raise grpc.aio.AioRpcError(
                    grpc.StatusCode.DEADLINE_EXCEEDED, None, None, "deadline", "",
                )
            return step

        return go()


def _signed_trainer(tmp_path: Path, stats: dict) -> Trainer:
    identity = NodeIdentity.start(tmp_path / "volume")
    binding = {
        "run_genesis_id": "aa" * 16,
        "run_id": "bb" * 16,
        "lineage_id": "cc" * 16,
    }
    package = b"\x11" * 32
    trainer = _trainer(stats)
    trainer.identity = identity
    trainer.participant_id = identity.participant_id
    trainer.incarnation = 1
    trainer.signer = RpcSigner(
        identity.seed, **binding, incarnation=1, protocol_version=1, package_digest=package,
    )
    trainer.loaded = {
        "binding": binding,
        "package": package,
        "rank_count": 1,
        "timing": {"T_hb_max": 15000},
    }
    return trainer


def test_second_invocation_admits_against_the_same_out(tmp_path):
    """AT-31: the documented command can run twice in one output directory.

    Each invocation keeps its own identity volumes. Both admissions are
    generation 1. The first run's directory stays on disk.
    """
    from ops.qual.dyn_sim.fleet import etcd_binary

    try:
        etcd_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from ops.qual.dyn_sim.sim import main as sim_main

    out = tmp_path / "twice"
    argv = [
        "--backend", "real",
        "--trainers", "1",
        "--workers", "1",
        "--join-rate", "20/s",
        "--churn-per-hour", "0",
        "--heartbeat-s", "5",
        "--duration", "15",
        "--relay-restart-after", "0",
        "--out", str(out),
    ]

    def once():
        sim_main(list(argv))
        report = json.loads((out / "report.json").read_text())
        detail = {
            "join_ok": report.get("join_ok"),
            "refusals": report.get("refusals"),
            "errors": report.get("errors"),
            "startup_error": report.get("startup_error"),
            "exit_code": report.get("exit_code"),
        }
        assert report["join_ok"] == 1, detail
        assert "34" not in (report.get("refusals") or {}).get("join", {}), detail
        invocation = Path(report["invocation_dir"])
        assert invocation.is_dir()
        assert (invocation / "report.json").is_file()
        assert (invocation / "volumes" / "t0" / "launch_generation").read_bytes() == b"1"
        assert not (out / "volumes").exists()
        assert report["run_nonce"]
        assert str(invocation).startswith(str(out))
        return report, invocation

    first, dir1 = once()
    second, dir2 = once()
    assert dir1 != dir2
    assert first["run_nonce"] != second["run_nonce"]
    retained = json.loads((dir1 / "report.json").read_text())
    assert retained["join_ok"] == 1
    assert retained["run_nonce"] == first["run_nonce"]
    assert (dir1 / "volumes" / "t0" / "launch_generation").read_bytes() == b"1"
    assert (dir2 / "volumes" / "t0" / "launch_generation").read_bytes() == b"1"


def test_heartbeat_retry_expires_then_a_fresh_report_is_accepted(tmp_path, monkeypatch):
    """An established session keeps one signed report through deadlines.

    After T_hb_max the signer slot is released and the next RPC is a new
    sequence. The relay accepting that report is the recovery from a stall.
    """
    stats = {
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "heartbeats_delivered": 0,
        "refusals": {},
    }
    trainer = _signed_trainer(tmp_path, stats)
    script = _RecordingScript([
        pb.StatusReply(status=int(D.OK), body=b""),
        "deadline",
        "deadline",
        pb.StatusReply(status=int(D.OK), body=b""),
    ])
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker.rpc.DynSessionStub", script)
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9")
    trainer.channels.aio["127.0.0.1:9"] = object()
    trainer.selector = _Selector()
    trainer.pending_heartbeat = None

    async def drive():
        assert await trainer._heartbeat() is True
        assert trainer.pending_heartbeat is None
        assert ("Heartbeat", 1) not in trainer.signer._pending
        assert await trainer._heartbeat() is False
        pending = trainer.pending_heartbeat
        assert ("Heartbeat", 2) in trainer.signer._pending
        assert await trainer._heartbeat() is False
        assert trainer.pending_heartbeat is pending
        assert script.payloads[1] == script.payloads[2]
        trainer.pending_born = time.monotonic() - 16
        assert await trainer._heartbeat() is True
        return pending

    pending = asyncio.run(drive())
    assert stats["heartbeats_ok"] == 2
    assert stats["heartbeats_fail"] == 2
    assert stats["heartbeats_delivered"] == 2
    assert trainer.pending_heartbeat is None
    assert trainer.sequence == 3
    assert ("Heartbeat", 2) not in trainer.signer._pending
    assert ("Heartbeat", 3) not in trainer.signer._pending
    assert script.payloads[3] != script.payloads[1]
    assert pending is not trainer.pending_heartbeat


def test_incarnation_stale_releases_the_slot_and_rejoins(tmp_path, monkeypatch):
    """INCARNATION_STALE is a new Join at the generation this volume admitted.

    The abandoned heartbeat is not retried. A PENDING supersession retires
    the trainer. A completed one does not count a second admission.
    """
    stats = {
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "heartbeats_delivered": 0,
        "refusals": {},
        "join_ok": 1,
        "churn_incomplete": 0,
        "join_latencies": [],
        "joins_per_relay": {},
        "errors": {},
    }
    trainer = _signed_trainer(tmp_path, stats)
    reply = pb.StatusReply(status=int(D.INCARNATION_STALE), body=b"")
    script = _RecordingScript([reply])
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker.rpc.DynSessionStub", script)
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9")
    trainer.channels.aio["127.0.0.1:9"] = object()
    trainer.selector = _Selector()
    trainer.pending_heartbeat = None

    async def stale():
        assert await trainer._heartbeat() is False
        return ("Heartbeat", 1) in trainer.signer._pending

    assert asyncio.run(stale()) is False
    assert stats["heartbeats_fail"] == 1
    assert trainer.pending_heartbeat is None
    assert trainer.recover_incarnation is True
    assert str(int(D.INCARNATION_STALE)) in stats["refusals"]["heartbeat"]

    seen = {}

    def join_message(identity, floor):
        seen["generation"] = identity.launch_generation
        seen["floor"] = floor
        return object()

    async def rpc_ok(message, deadline):
        del message, deadline
        return pb.StatusReply(status=int(D.OK), body=b"")

    def adopt(reply_ok):
        del reply_ok
        return True

    trainer._join_message = join_message
    trainer._rpc_join = rpc_ok
    trainer._adopt_session = adopt
    before = trainer.identity.launch_generation

    async def recover():
        await trainer._recover_if_needed()

    asyncio.run(recover())
    assert trainer.recover_incarnation is False
    assert seen["generation"] == before + 1
    assert seen["floor"] == before
    assert trainer.sequence == 0
    assert trainer.heartbeat_blocked is False
    assert stats["join_ok"] == 1
    assert trainer.retired is False

    pending_stats = dict(stats)
    pending_stats["join_ok"] = 1
    pending_stats["churn_incomplete"] = 0
    pending = _signed_trainer(tmp_path / "pending", pending_stats)

    async def rpc_pending(message, deadline):
        del message, deadline
        return pb.StatusReply(status=int(D.PENDING), body=b"")

    pending._join_message = join_message
    pending._rpc_join = rpc_pending
    pending.recover_incarnation = True
    asyncio.run(pending._recover_if_needed())
    assert pending.retired is True
    assert pending_stats["churn_incomplete"] == 1
    assert seen["floor"] == 1


def test_stopped_worker_progress_is_a_hole(tmp_path):
    """A readable progress file left behind by a dead worker is not a sample.

    The same bytes with a stale stamp, a future stamp, or a mismatched nonce
    or PID are missing too. A hole in the middle of a 60s series does not seal.
    """
    proc = subprocess.Popen(["python3", "-c", "import time; time.sleep(60)"])
    path = tmp_path / "progress.json"
    try:
        now = time.time()
        body = {
            "run_nonce": "nonce-a",
            "pid": proc.pid,
            "progress_unix": now,
            "resource_unix": now,
            "fd": 4,
            "rss_bytes": 4096,
            "probe_bytes": 0,
            "trainers": 1,
            "join_ok": 1,
            "assignment": {"0": "127.0.0.1:1"},
        }
        path.write_text(json.dumps(body) + "\n")
        live = read_worker_progress(
            path, run_nonce="nonce-a", pid=proc.pid, alive=True, now=now,
        )
        assert live is not None
        assert read_worker_progress(
            path, run_nonce="other", pid=proc.pid, alive=True, now=now,
        ) is None
        assert read_worker_progress(
            path, run_nonce="nonce-a", pid=proc.pid + 1, alive=True, now=now,
        ) is None
        stale = dict(body, progress_unix=now - (MAX_SAMPLE_GAP_S + 1))
        path.write_text(json.dumps(stale) + "\n")
        assert read_worker_progress(
            path, run_nonce="nonce-a", pid=proc.pid, alive=True, now=now,
        ) is None
        future = dict(body, resource_unix=now + 5)
        path.write_text(json.dumps(future) + "\n")
        assert read_worker_progress(
            path, run_nonce="nonce-a", pid=proc.pid, alive=True, now=now,
        ) is None
        path.write_text(json.dumps(body) + "\n")
        frozen = path.read_bytes()
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        assert path.read_bytes() == frozen
        assert proc.poll() is not None
        assert read_worker_progress(
            path, run_nonce="nonce-a", pid=proc.pid, alive=proc.poll() is None, now=now,
        ) is None
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)

    gauge = {"fd_per_node": 4.0}
    samples = [(float(stamp), None, None, dict(gauge)) for stamp in range(0, 61, 10)]
    assert sustained_peak(
        _gauge_points(samples, "fd_per_node"), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S,
    ) == 4
    samples[3] = (30.0, None, None, None)
    assert sustained_peak(
        _gauge_points(samples, "fd_per_node"), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S,
    ) is None


def test_progress_document_names_the_live_worker(tmp_path):
    """The worker writes the invocation nonce, its PID, and both timestamps."""
    path = tmp_path / "progress.json"
    stats = _empty(1, 0)

    async def sample():
        stop = asyncio.Event()
        task = asyncio.create_task(_progress(
            path, stats, {}, threading.Lock(), _Channels(), stop,
            run_nonce="nonce-live", pid=os.getpid(),
        ))
        deadline = time.time() + 2
        doc = None
        while time.time() < deadline:
            if path.is_file():
                doc = json.loads(path.read_text())
                if doc.get("resource_unix") is not None and doc.get("progress_unix") is not None:
                    break
            await asyncio.sleep(0.02)
        stop.set()
        await task
        return doc

    doc = asyncio.run(sample())
    assert doc["run_nonce"] == "nonce-live"
    assert doc["pid"] == os.getpid()
    assert isinstance(doc["progress_unix"], (int, float)) and not isinstance(doc["progress_unix"], bool)
    assert isinstance(doc["resource_unix"], (int, float)) and not isinstance(doc["resource_unix"], bool)


def test_watch_budget_seals_watchers_not_streams(tmp_path):
    """B7.4: 200 watchers for 60s FAIL the 128 row while 10 streams do not.

    Streams stay on the report. They are not a sealed budget row.
    """
    samples = [
        (float(stamp), None, None, {"watchers": 200, "watches": 10})
        for stamp in range(0, 61, 10)
    ]
    report = _finish(
        _Args(), tmp_path, None, time.time(), [], samples, None, [], None, None, 0, "nonce",
    )
    by = {row["metric"]: row for row in report["budgets"]}
    assert by["watchers"]["status"] == "FAIL"
    assert by["watchers"]["limit"] == 128
    assert by["watchers"]["value"] == 200
    assert "watch_streams" not in by
    assert report["watchers"] == 200
    assert report["watch_streams"] == 10


def test_pull_view_does_not_duplicate_l1_checks(monkeypatch, tmp_path):
    """B3.3.2 body checks belong to mesh.participant. A bad signature still fails first.

    Trust anchors come from the fleet bundle. A missing bundle is one
    RETRY_UNAVAILABLE, not a missing TrustAnchors.load.
    """
    import ops.qual.dyn_sim.views as views

    def boom(*_args, **_kwargs):
        raise AssertionError("duplicate trainer-view check")

    monkeypatch.setattr("mesh.control.controls.verify_view_controls", boom)
    if hasattr(views, "verify_view_controls"):
        monkeypatch.setattr(views, "verify_view_controls", boom)
    signer = b"\x22" * 32
    raw = envelope.sign("trainer-view", {"v": 1}, signer)
    with pytest.raises(DynError) as rejected:
        views.accept_view(raw, envelope.pubkey_of_seed(signer), b"artifact", incarnation=1)
    assert rejected.value.status == D.RECORD_REJECTED
    verifier = views.ViewVerifier(tmp_path, tmp_path / "blobs")
    with pytest.raises(DynError) as missing:
        verifier._ensure()
    assert missing.value.status == D.RETRY_UNAVAILABLE
    assert "trust anchors" in str(missing.value)


def test_unborn_pending_heartbeat_is_not_treated_as_expired(monkeypatch):
    """Round 4: three deadlines keep the same report when it has no birth time."""
    stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "heartbeats_delivered": 0, "refusals": {}}
    trainer = _trainer(stats)
    from tests.qual.dyn_sim.test_round4 import _Script

    script = _Script(["deadline", "deadline", "deadline"])
    _arm(monkeypatch, trainer, script)
    pending = trainer.pending_heartbeat

    async def three():
        for _ in range(3):
            assert await trainer._heartbeat() is False
        return trainer.pending_heartbeat

    assert asyncio.run(three()) is pending
    assert stats["heartbeats_fail"] == 3
