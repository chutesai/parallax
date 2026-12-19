"""Round 3 acceptance tests for the Stage 1 scale simulator.

Covers the sealed-budget, transaction-counter, heartbeat, probe-byte, and
channel-reset rules from the round-1 review. The per-trainer probe allowance
is in test_round4. Contract ids:
B4.7, B5.4.2, B5.5.2, B7.1, B7.4, OPEN-Q2.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from mesh.discovery.selection import ProbeBudget, ProbeSample
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim.metrics import (
    keepalive_rate,
    kv_txn_rate,
    proposal_rate,
    sustained_peak,
    txn_rpc_rate,
)
from ops.qual.dyn_sim.real_worker import Trainer, _Channels


def _trainer(stats: dict | None = None) -> Trainer:
    return Trainer(
        {"index": 0},
        {"health_dir": "/tmp/dyn-sim-no-such-health"},
        {},
        _Channels(),
        ProbeBudget(lambda: 0),
        threading.Lock(),
        asyncio.Event(),
        stats if stats is not None else {"health_accepted": 0, "probe_bytes": 0},
        {},
        threading.Lock(),
    )


class _Cfg:
    retry_after_min_ms = 1000
    retry_after_max_ms = 60000


class _Assignment:
    def __init__(self, primary: bytes):
        self.primary = primary
        self.standbys = (b"\x22" * 32, b"\x33" * 32)


class _Selector:
    def __init__(self):
        self.cfg = _Cfg()
        self.assignment_value = _Assignment(b"\x11" * 32)
        self._records = {b"\x11" * 32: {}}
        self._next_probe = 0
        self.ticks = 0
        self.observed = []
        self.refusals = []

    def is_eligible(self, peer, now):
        return True

    def assignment(self):
        return self.assignment_value

    def observe(self, peer, ok=False, rtt_us=0):
        self.observed.append((peer, ok, rtt_us))

    def note_refusal(self, peer, retry_after_ms, suggestions):
        self.refusals.append((bytes(peer), int(retry_after_ms), list(suggestions)))
        return self.assignment_value

    def tick(self):
        self.ticks += 1
        return self.assignment_value


class _Signer:
    def __init__(self):
        self.forgot = []

    def sign(self, method, payload, sequence=None):
        assert payload == b""
        return b"auth-bytes"

    def forget_reply(self, method, sequence):
        self.forgot.append((method, sequence))


def test_sustained_peak_ignores_a_brief_spike_and_a_short_span():
    """B7.4 gauges use the minimum that held for 60s, then the max of those."""
    spiked = [(0, 1), (10, 1), (20, 100), (30, 1), (40, 1), (50, 1), (60, 1), (70, 1)]
    assert sustained_peak(spiked, 60) == pytest.approx(1.0)
    held = [(0, 5), (30, 9), (60, 8), (90, 7)]
    # 30..90 stays at or above 7. The spike-free window beats the longer one.
    assert sustained_peak(held, 60) == pytest.approx(7.0)
    assert sustained_peak([(0, 10), (59, 10)], 60) is None


def test_member_rewind_hides_neither_proposals_nor_keepalives():
    """A climbing member must not conceal another member's counter reset."""
    before = [
        "etcd_server_proposals_applied_total 100\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"LeaseKeepAlive\",grpc_service=\"etcdserverpb.Lease\",grpc_type=\"bidi_stream\"} 5\n"
        "etcd_mvcc_txn_total 40\n",
        "etcd_server_proposals_applied_total 80\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"LeaseKeepAlive\",grpc_service=\"etcdserverpb.Lease\",grpc_type=\"bidi_stream\"} 6\n"
        "etcd_mvcc_txn_total 10\n",
    ]
    after = [
        "etcd_server_proposals_applied_total 200\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"LeaseKeepAlive\",grpc_service=\"etcdserverpb.Lease\",grpc_type=\"bidi_stream\"} 11\n"
        "etcd_mvcc_txn_total 50\n",
        "etcd_server_proposals_applied_total 5\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"LeaseKeepAlive\",grpc_service=\"etcdserverpb.Lease\",grpc_type=\"bidi_stream\"} 1\n"
        "etcd_mvcc_txn_total 3\n",
    ]
    assert proposal_rate(before, after, 10) is None
    assert keepalive_rate(before, after, 10) is None
    assert kv_txn_rate(before, after, 10) is None


def test_kv_txn_rate_is_committed_mvcc_not_proposals_or_attempts():
    """etcd_mvcc_txn_total is replicated MVCC activity, not the control-transaction rate."""
    before = [
        "etcd_mvcc_txn_total 10\n"
        "etcd_server_proposals_applied_total 1000\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"Txn\",grpc_service=\"etcdserverpb.KV\",grpc_type=\"unary\"} 1\n",
        "etcd_mvcc_txn_total 20\n"
        "etcd_server_proposals_applied_total 1000\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"Txn\",grpc_service=\"etcdserverpb.KV\",grpc_type=\"unary\"} 4\n",
    ]
    after = [
        "etcd_mvcc_txn_total 30\n"
        "etcd_server_proposals_applied_total 5000\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"Txn\",grpc_service=\"etcdserverpb.KV\",grpc_type=\"unary\"} 6\n"
        "grpc_server_handled_total{grpc_code=\"Canceled\",grpc_method=\"Txn\",grpc_service=\"etcdserverpb.KV\",grpc_type=\"unary\"} 2\n",
        "etcd_mvcc_txn_total 50\n"
        "etcd_server_proposals_applied_total 5000\n"
        "grpc_server_handled_total{grpc_code=\"OK\",grpc_method=\"Txn\",grpc_service=\"etcdserverpb.KV\",grpc_type=\"unary\"} 9\n",
    ]
    # Committed deltas (20 + 30) / 10s. Proposal max delta is 4000, not this.
    assert kv_txn_rate(before, after, 10) == pytest.approx(5.0)
    assert proposal_rate(before, after, 10) == pytest.approx(400.0)
    # Attempts: A 1 -> 8, B 4 -> 9. Sum 12 / 10s.
    assert txn_rpc_rate(before, after, 10) == pytest.approx(1.2)
    assert kv_txn_rate(
        ["etcd_server_proposals_applied_total 1\n"],
        ["etcd_server_proposals_applied_total 9\n"],
        10,
    ) is None


def test_seq_regression_is_a_dropped_failure_and_busy_honors_retry_after(monkeypatch):
    """SEQ_REGRESSION is not a successful heartbeat. BUSY waits out the clamped backoff."""
    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9",
    )
    peer = b"\x11" * 32

    async def go(status: int, retry_after_ms: int):
        stats = {
            "heartbeats_ok": 0,
            "heartbeats_fail": 0,
            "refusals": {},
        }
        trainer = _trainer(stats)
        trainer.selector = _Selector()
        trainer.signer = _Signer()
        trainer.pending_heartbeat = object()
        trainer.sequence = 7
        reply = pb.StatusReply(status=status, retry_after_ms=retry_after_ms, body=b"")
        outcome = await trainer._finish_heartbeat_reply(reply, peer, "127.0.0.1:9")
        return trainer, outcome

    regressed, outcome = asyncio.run(go(int(D.SEQ_REGRESSION), 2500))
    assert outcome == "drop"
    assert regressed.stats["heartbeats_ok"] == 0
    assert regressed.stats["heartbeats_fail"] == 1
    assert regressed.pending_heartbeat is None
    # The sequence is abandoned, so its signer slot is released. It is still a failure.
    assert regressed.signer.forgot == [("Heartbeat", 7)]
    assert regressed.selector.refusals
    assert regressed.selector.refusals[0][0] == peer
    assert regressed.selector.refusals[0][1] == 2500
    assert regressed.selector.observed == [(peer, False, 0)]
    assert regressed._refusal_sleep_s >= 2.5

    busy, busy_outcome = asyncio.run(go(int(D.RELAY_BUSY), 100))
    assert busy_outcome == "retry"
    assert busy.stats["heartbeats_ok"] == 0
    assert busy.stats["heartbeats_fail"] == 1
    assert busy.pending_heartbeat is not None
    assert busy.signer.forgot == []
    assert busy.selector.refusals[0][1] == 100
    assert busy._refusal_sleep_s == 0


def test_heartbeat_deadline_does_not_shorten_after_failover():
    trainer = _trainer()
    trainer.failed_over_from = b"\x44" * 32
    trainer.rejoined = False
    began = 10.0
    assert trainer._heartbeat_deadline(began, 5.0) == pytest.approx(15.0)
    trainer._refusal_sleep_s = 8.0
    assert trainer._heartbeat_deadline(began, 5.0) == pytest.approx(18.0)
    # The RPC already ran past the interval. retry_after is measured from now.
    trainer._refusal_sleep_s = 5.0
    assert trainer._heartbeat_deadline(began, 5.0, now=18.0) == pytest.approx(23.0)
    trainer._refusal_sleep_s = 0.0
    assert trainer._heartbeat_deadline(began, 5.0, now=18.0) == pytest.approx(15.0)


def test_note_refusal_error_still_waits_out_retry_after(monkeypatch):
    """A rejected suggestion does not throw away the relay's retry_after."""
    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9",
    )

    async def go():
        trainer = _trainer({"heartbeats_ok": 0, "heartbeats_fail": 0, "refusals": {}})
        selector = _Selector()

        def _refuse(peer, retry_after_ms, suggestions):
            raise DynError(D.RECORD_REJECTED, "suggestion")

        selector.note_refusal = _refuse
        trainer.selector = selector
        reply = pb.StatusReply(status=int(D.RELAY_BUSY), retry_after_ms=5000, body=b"")
        await trainer._honor_refusal(b"\x11" * 32, reply)
        return trainer._refusal_sleep_s

    assert asyncio.run(go()) == pytest.approx(5.0)


def test_down_channel_resets_once_for_the_fault_epoch(tmp_path):
    fault = tmp_path / "fault.json"
    fault.write_text(
        '{"epoch": 1, "phase": "down", "addr": "127.0.0.1:9", "peer_id_hex": "aa"}\n',
    )
    first = _trainer()
    second = _trainer()
    second.channels = first.channels
    first.manifest["fault_path"] = str(fault)
    second.manifest["fault_path"] = str(fault)
    closed: list[str] = []

    async def _reset(target: str) -> None:
        closed.append(target)

    first.channels.reset = _reset

    async def go():
        await first._reset_down_channel("127.0.0.1:9")
        await second._reset_down_channel("127.0.0.1:9")

    asyncio.run(go())
    assert closed == ["127.0.0.1:9"]


def test_channel_reset_is_once_per_target_and_epoch():
    channels = _Channels()
    assert channels.claim_reset("127.0.0.1:1", 1) is True
    assert channels.claim_reset("127.0.0.1:1", 1) is False
    assert channels.claim_reset("127.0.0.1:1", 2) is True
    assert channels.claim_reset("127.0.0.1:2", 1) is True


def test_probe_counts_request_and_response_without_clipping(monkeypatch):
    """B4.7 Probe body is empty. The frame is still counted, and nothing is clipped."""
    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker.grpc_target", lambda endpoint: "127.0.0.1:9",
    )

    class _Runtime:
        def __init__(self, fail: bool):
            self.fail = fail
            self.sent = 0

        def rpc(self, target, request, timeout):
            self.sent = len(request.SerializeToString())
            if self.fail:
                raise OSError("probe deadline")
            return pb.StatusReply(status=int(D.OK), retry_after_ms=0, body=b"probe-reply")

    trainer = _trainer()
    trainer._auth["signer"] = _Signer()
    runtime = _Runtime(False)
    trainer.probe_rt = runtime
    sample = trainer._probe({"ignored": True}, 10)
    assert isinstance(sample, ProbeSample)
    assert sample.bytes_sent == runtime.sent
    assert sample.bytes_sent > 10
    assert sample.ok is True
    received = trainer.channels.bytes_from["127.0.0.1:9"]
    assert received > 0
    assert trainer.channels.bytes_to["127.0.0.1:9"] == runtime.sent
    assert trainer.stats["probe_bytes"] == runtime.sent + received

    failed = _trainer()
    failed._auth["signer"] = _Signer()
    boom = _Runtime(True)
    failed.probe_rt = boom
    assert failed._probe({"ignored": True}, 10) is None
    assert boom.sent > 10
    assert failed.channels.bytes_to["127.0.0.1:9"] == boom.sent
    assert failed.channels.bytes_from.get("127.0.0.1:9", 0) == 0
    assert failed.stats["probe_bytes"] == boom.sent
    assert trainer._auth["signer"].forgot == [("Probe", 1)]
    assert failed._auth["signer"].forgot == [("Probe", 1)]


def test_abandoned_probe_and_view_release_the_signer_budget(monkeypatch):
    """A sequence that will not be retried must not occupy the 256-entry signer budget.

    Heartbeat keeps its slot while the same signed request will be resent.
    """
    from mesh.identity.signing import RpcSigner

    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker.grpc_target", lambda endpoint: "127.0.0.1:9",
    )
    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9",
    )
    signer = RpcSigner(
        b"N" * 32,
        run_genesis_id="a" * 32,
        run_id="b" * 32,
        lineage_id="c" * 32,
        incarnation=1,
        protocol_version=1,
        package_digest=b"p" * 32,
        max_pending=2,
        testing=True,
    )

    class _Down:
        def rpc(self, target, request, timeout):
            raise OSError("probe down")

    trainer = _trainer()
    trainer._auth["signer"] = signer
    trainer.probe_rt = _Down()
    assert trainer._probe({}, 10) is None
    assert trainer._probe({}, 10) is None
    signer.sign("Heartbeat", b"still-room", sequence=1)

    import grpc
    from ops.qual.dyn_sim import real_worker

    class _Stub:
        def PullView(self, message, timeout=None):
            async def _go():
                raise grpc.aio.AioRpcError(
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.aio.Metadata(),
                    grpc.aio.Metadata(),
                    "down",
                )

            return _go()

    monkeypatch.setattr(real_worker.rpc, "DynSessionStub", lambda channel: _Stub())
    view_signer = RpcSigner(
        b"N" * 32,
        run_genesis_id="a" * 32,
        run_id="b" * 32,
        lineage_id="c" * 32,
        incarnation=1,
        protocol_version=1,
        package_digest=b"p" * 32,
        max_pending=1,
        testing=True,
    )
    viewer = _trainer({"views_rejected": 0, "views_ok": 0, "refusals": {}})
    viewer.selector = _Selector()
    viewer.signer = view_signer
    asyncio.run(viewer._pull_view())
    assert viewer.stats["views_rejected"] == 1
    view_signer.sign("Heartbeat", b"after-view", sequence=1)


def test_due_probe_publishes_assignment_without_the_budget_lock(monkeypatch):
    monkeypatch.setattr(
        "ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9",
    )
    trainer = _trainer()
    trainer.selector = _Selector()
    trainer._auth["signer"] = object()
    # The selector lock is an RLock, so another thread has to hold it. The
    # probe driver and the heartbeat tick are different threads.
    held = threading.Event()
    release = threading.Event()

    def _hold() -> None:
        trainer.selector_lock.acquire()
        held.set()
        release.wait(timeout=2)
        trainer.selector_lock.release()

    thread = threading.Thread(target=_hold)
    thread.start()
    assert held.wait(timeout=2)
    try:
        trainer.probe_if_due()
        assert trainer.selector.ticks == 0
    finally:
        release.set()
        thread.join(timeout=2)

    assert trainer.budget_lock.acquire(blocking=False)
    try:
        trainer.probe_if_due()
    finally:
        trainer.budget_lock.release()
    assert trainer.selector.ticks == 1
    assert trainer.assignment["0"] == "127.0.0.1:9"
    assert trainer.primary == b"\x11" * 32


