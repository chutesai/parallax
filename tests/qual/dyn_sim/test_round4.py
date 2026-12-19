"""Round 4 acceptance tests for the Stage 1 scale simulator.

Review review stage1_s_review_r3. Contract ids: B5.4.1, B5.4.2, B5.5.2, B7.4, AT-31.

Control transactions are per-member KV Txn RPC deltas (attempt semantics).
MVCC applies stay on their own name. Each heartbeat RPC is one success or
one failure, paced by the interval, with logical delivery counted apart.
Each trainer has its own probe allowance. A missing sample cannot carry a
sealed 60s row.
"""
from __future__ import annotations

import asyncio
import threading
import time

import grpc
import pytest

from mesh.discovery.selection import ProbeBudget
from mesh.runtime.backbone import dyn_pb2 as pb
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_sim.budgets import check_budgets
from ops.qual.dyn_sim.l1_bridge import RECORDS_REQUEST, install, records_available
from ops.qual.dyn_sim.metrics import (
    MAX_SAMPLE_GAP_S,
    TXN_LABELS,
    TXN_METRIC,
    aligned_member_series,
    control_txn_rate,
    kv_txn_rate,
    member_deltas,
    mvcc_txn_activity_rate,
    population_number,
    series_rate,
    sliding_max_rate,
    sliding_member_rate,
    sustained_peak,
    txn_rpc_rate,
)
from ops.qual.dyn_sim.probe_budget import trainer_budget
from ops.qual.dyn_sim.real_sim import _gauge_points, coverage_sample
from ops.qual.dyn_sim.real_worker import Trainer, _Channels
from ops.qual.dyn_sim.sim import classify_exit


def _trainer(stats: dict | None = None, budget: ProbeBudget | None = None) -> Trainer:
    body = stats if stats is not None else {
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "heartbeats_delivered": 0,
        "refusals": {},
        "probe_bytes": 0,
    }
    return Trainer(
        {"index": 0},
        {"health_dir": "/tmp/dyn-sim-no-such-health", "trainer_count": 4, "fault_path": "/tmp/dyn-sim-no-such-fault"},
        {},
        _Channels(),
        budget if budget is not None else trainer_budget(),
        threading.Lock(),
        asyncio.Event(),
        body,
        {},
        threading.Lock(),
    )


class _Assignment:
    def __init__(self):
        self.primary = b"\x11" * 32
        self.standbys = ()


class _Selector:
    def __init__(self):
        self.assignment_value = _Assignment()
        self.observed = []

    def is_eligible(self, peer, now):
        return True

    def assignment(self):
        return self.assignment_value

    def observe(self, peer, ok=False, rtt_us=0):
        self.observed.append((peer, ok, rtt_us))


def _kv(ok: int, canceled: int = 0, mvcc: int = 0) -> str:
    return (
        "grpc_server_handled_total"
        f'{{grpc_code="OK",grpc_method="Txn",grpc_service="etcdserverpb.KV",grpc_type="unary"}} {ok}\n'
        "grpc_server_handled_total"
        f'{{grpc_code="Canceled",grpc_method="Txn",grpc_service="etcdserverpb.KV",grpc_type="unary"}} {canceled}\n'
        f"etcd_mvcc_txn_total {mvcc}\n"
        "etcd_server_proposals_applied_total 100000\n"
    )


def test_control_txn_rate_sums_attempts_and_keeps_mvcc_separate():
    """AT-31: one client Txn is one attempt on the member that served it.

    Followers apply the write and increment etcd_mvcc_txn_total. They do not
    increment the KV Txn RPC counter. Raft proposals are not the control rate.
    """
    before = [_kv(0, 0, 0), _kv(0, 0, 0), _kv(0, 0, 0)]
    after = [_kv(10, 0, 10), _kv(0, 0, 10), _kv(0, 0, 10)]
    assert control_txn_rate(before, after, 10) == pytest.approx(1.0)
    assert txn_rpc_rate(before, after, 10) == pytest.approx(1.0)
    assert mvcc_txn_activity_rate(before, after, 10) == pytest.approx(3.0)
    assert kv_txn_rate(before, after, 10) == pytest.approx(3.0)
    assert control_txn_rate(before, after, 10) < mvcc_txn_activity_rate(before, after, 10)
    # A missing RPC series is unavailable. MVCC is not a fallback.
    assert control_txn_rate(
        ["etcd_mvcc_txn_total 1\n", "etcd_mvcc_txn_total 1\n", "etcd_mvcc_txn_total 1\n"],
        ["etcd_mvcc_txn_total 9\n", "etcd_mvcc_txn_total 9\n", "etcd_mvcc_txn_total 9\n"],
        1,
    ) is None
    # Every gRPC code counts, including a canceled attempt.
    canceled = [_kv(8, 2, 10), _kv(0, 0, 10), _kv(0, 0, 10)]
    assert control_txn_rate(before, canceled, 10) == pytest.approx(1.0)


def test_aligned_holes_split_the_burst_and_not_the_whole_span():
    """A missing member scrape is a gap. The 60s burst does not cross it.

    The unsealed whole-span rate still uses the first and last complete
    samples. A rewind is compared with the last complete sample.
    """
    before = _kv(0, 0, 0)
    after = _kv(10, 0, 10)
    samples = [
        (0.0, [before, before, before]),
        (10.0, [None, after, after]),
        (20.0, []),
        (80.0, [after, after, after]),
    ]
    rows = aligned_member_series(samples, TXN_METRIC, TXN_LABELS)
    assert rows is not None
    assert rows[1][1] is None and rows[2][1] is None
    assert sliding_member_rate(rows, 60, "sum") is None
    assert sliding_member_rate(rows, 60, "sum", max_gap=MAX_SAMPLE_GAP_S) is None
    assert series_rate(rows, "sum") == pytest.approx(30 / 80)
    rewound = aligned_member_series(
        [
            (0.0, ["etcd_mvcc_txn_total 5\n"]),
            (10.0, [None]),
            (20.0, ["etcd_mvcc_txn_total 4\n"]),
        ],
        "etcd_mvcc_txn_total",
    )
    assert rewound is None
    changed = aligned_member_series(
        [
            (0.0, ["etcd_mvcc_txn_total 1\n"]),
            (10.0, ["etcd_mvcc_txn_total 2\n", "etcd_mvcc_txn_total 2\n"]),
        ],
        "etcd_mvcc_txn_total",
    )
    assert changed is None


def test_live_etcd_txn_rpc_is_not_the_replicated_mvcc_sum(tmp_path):
    """Three voters apply one Put. Only the member that was dialed counts the RPC."""
    from ops.qual.dyn_sim.fleet import RealFleet, etcd_binary

    try:
        etcd_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from mesh.control.client import Cmp, EtcdControlStore, Put

    out = tmp_path / "etcd-r4"
    out.mkdir()
    fleet = RealFleet(out)
    try:
        fleet._start_etcd()
        before = fleet.scrape()
        store = EtcdControlStore([fleet.etcd[0].client_url], timeout=2.0)
        puts = 12
        # etcd increments etcd_mvcc_txn_total only when one MVCC txn contains
        # more than one put/range/delete. Two puts make one replicated apply
        # visible on that counter. A one-put Txn would leave it at zero.
        for index in range(puts):
            result = store.txn([], [
                Put(f"/dyn-sim-r4/{fleet.token}/{index}/a", b"v"),
                Put(f"/dyn-sim-r4/{fleet.token}/{index}/b", b"v"),
            ])
            assert result.succeeded
        failed = store.txn(
            [Cmp(f"/dyn-sim-r4/{fleet.token}/missing", "VERSION", "EQUAL", 1)],
            [Put(f"/dyn-sim-r4/{fleet.token}/missing", b"no")],
        )
        assert failed.succeeded is False
        attempts = puts + 1
        deadline = time.time() + 5
        rpc = mvcc = None
        after = before
        while time.time() < deadline:
            after = fleet.scrape()
            rpc = member_deltas(before, after, TXN_METRIC, TXN_LABELS)
            mvcc = member_deltas(before, after, "etcd_mvcc_txn_total")
            if (
                rpc is not None
                and mvcc is not None
                and sum(rpc) >= attempts
                and sum(mvcc) >= sum(rpc) + puts
            ):
                break
            time.sleep(0.05)
        assert rpc is not None and mvcc is not None
        assert len(rpc) == len(mvcc) == 3
        assert sum(rpc) >= attempts
        assert max(rpc) >= attempts
        assert sum(rpc) - max(rpc) < puts
        assert sum(mvcc) >= sum(rpc) + puts
        assert control_txn_rate(before, after, 1) == pytest.approx(sum(rpc))
        assert mvcc_txn_activity_rate(before, after, 1) == pytest.approx(sum(mvcc))
        assert control_txn_rate(before, after, 1) < mvcc_txn_activity_rate(before, after, 1)
    finally:
        alive = fleet.stop()
    assert alive == []


class _Script:
    def __init__(self, steps):
        self.steps = list(steps)
        self.starts: list[float] = []

    def __call__(self, channel):
        return self

    def Heartbeat(self, message, timeout=None):
        del message, timeout
        self.starts.append(time.monotonic())
        step = self.steps.pop(0)

        async def go():
            if step == "deadline":
                raise grpc.aio.AioRpcError(
                    grpc.StatusCode.DEADLINE_EXCEEDED, None, None, "deadline", "",
                )
            if step == "hang":
                await asyncio.sleep(30)
            return step

        return go()


def _arm(monkeypatch, trainer: Trainer, script: _Script) -> None:
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker.rpc.DynSessionStub", script)
    monkeypatch.setattr("ops.qual.dyn_sim.real_worker._target", lambda selector, peer: "127.0.0.1:9")
    trainer.channels.aio["127.0.0.1:9"] = object()
    trainer.selector = _Selector()
    trainer.pending_heartbeat = pb.Rpc(protocol_version=1, body=b"")


def test_each_heartbeat_attempt_is_counted_and_paced(monkeypatch):
    """One RPC per _heartbeat. A deadline is a failure. Delivery is only an OK."""
    interval = 0.05

    async def deadline_then_ok():
        stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "refusals": {}}
        trainer = _trainer(stats)
        script = _Script(["deadline", pb.StatusReply(status=int(D.OK), body=b"")])
        _arm(monkeypatch, trainer, script)
        began = time.monotonic()
        assert await trainer._heartbeat() is False
        await trainer._after_attempt(began, interval)
        began = time.monotonic()
        assert await trainer._heartbeat() is True
        await trainer._after_attempt(began, interval)
        return stats, script.starts, trainer

    stats, starts, trainer = asyncio.run(deadline_then_ok())
    assert stats["heartbeats_fail"] == 1
    assert stats["heartbeats_ok"] == 1
    assert stats["heartbeats_delivered"] == 1
    assert trainer.pending_heartbeat is None
    assert len(starts) == 2
    assert starts[1] - starts[0] >= interval - 0.01

    async def three_deadlines():
        stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "heartbeats_delivered": 0, "refusals": {}}
        trainer = _trainer(stats)
        script = _Script(["deadline", "deadline", "deadline"])
        _arm(monkeypatch, trainer, script)
        pending = trainer.pending_heartbeat
        for _ in range(3):
            began = time.monotonic()
            assert await trainer._heartbeat() is False
            await trainer._after_attempt(began, interval)
        return stats, script.starts, trainer, pending

    stats, starts, trainer, pending = asyncio.run(three_deadlines())
    assert stats["heartbeats_fail"] == 3
    assert stats["heartbeats_ok"] == 0
    assert stats["heartbeats_delivered"] == 0
    assert trainer.pending_heartbeat is pending
    assert len(starts) == 3
    assert starts[1] - starts[0] >= interval - 0.01
    assert starts[2] - starts[1] >= interval - 0.01


def test_retry_status_counts_once_and_stop_counts_nothing(monkeypatch):
    """RETRY_* is one failed attempt. Shutdown cancel is not an attempt."""
    peer = b"\x11" * 32

    async def statuses():
        outcomes = []
        for status in (
            int(D.RETRY_UNAVAILABLE),
            int(D.RETRY_NOT_LEADER),
            int(D.REFUSED_DEADLINE),
            int(D.UNKNOWN_COMMIT),
        ):
            stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "refusals": {}}
            trainer = _trainer(stats)
            trainer.selector = _Selector()
            reply = pb.StatusReply(status=status, body=b"")
            outcome = await trainer._finish_heartbeat_reply(reply, peer, "127.0.0.1:9")
            outcomes.append((outcome, stats["heartbeats_fail"], stats["heartbeats_ok"]))
        return outcomes

    assert asyncio.run(statuses()) == [("retry", 1, 0)] * 4

    async def once_through_heartbeat():
        stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "heartbeats_delivered": 0, "refusals": {}}
        trainer = _trainer(stats)
        reply = pb.StatusReply(status=int(D.RETRY_UNAVAILABLE), body=b"")
        script = _Script([reply])
        _arm(monkeypatch, trainer, script)
        assert await trainer._heartbeat() is False
        return stats, len(script.starts)

    stats, calls = asyncio.run(once_through_heartbeat())
    assert stats["heartbeats_fail"] == 1
    assert stats["heartbeats_ok"] == 0
    assert stats["heartbeats_delivered"] == 0
    assert calls == 1

    async def shutdown():
        stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "heartbeats_delivered": 0, "refusals": {}}
        trainer = _trainer(stats)
        script = _Script(["hang"])
        _arm(monkeypatch, trainer, script)
        task = asyncio.create_task(trainer._heartbeat())
        await asyncio.sleep(0.02)
        trainer.stop.set()
        assert await asyncio.wait_for(task, 2) is False
        return stats

    stopped = asyncio.run(shutdown())
    assert stopped["heartbeats_fail"] == 0
    assert stopped["heartbeats_ok"] == 0
    assert stopped["heartbeats_delivered"] == 0


def test_refused_replay_blocks_without_inventing_attempts(monkeypatch):
    """REFUSED_REPLAY is one failed RPC. Later blocked ticks send nothing."""

    async def blocked_ticks():
        stats = {"heartbeats_ok": 0, "heartbeats_fail": 0, "heartbeats_delivered": 0, "refusals": {}}
        trainer = _trainer(stats)
        reply = pb.StatusReply(status=int(D.REFUSED_REPLAY), body=b"")
        script = _Script([reply])
        _arm(monkeypatch, trainer, script)
        assert await trainer._heartbeat() is False
        assert trainer.heartbeat_blocked is True
        assert await trainer._heartbeat() is False
        assert await trainer._heartbeat() is False
        return stats, len(script.starts)

    stats, calls = asyncio.run(blocked_ticks())
    assert stats["heartbeats_fail"] == 1
    assert stats["heartbeats_ok"] == 0
    assert stats["heartbeats_delivered"] == 0
    assert calls == 1


def test_each_trainer_keeps_its_own_probe_allowance():
    """B5.4.2 ruling: one allowance per simulated node, across selector rebuilds.

    A retained reservation on trainer A does not shrink trainer B. A published
    fleet address is not a shared budget.
    """
    peer = b"\x11" * 32
    size = 64 * 1024
    first = trainer_budget()
    second = trainer_budget()
    assert isinstance(first, ProbeBudget)
    assert first is not second
    assert first.allowance(1_000_000) == 6_000_000
    expect = 6_000_000 // size
    holds = 0
    while holds < expect + 2:
        hold = first.reserve(peer, size, capacity_bps=1_000_000, now_ms=1_000)
        if hold is None:
            break
        holds += 1
    assert holds == expect
    assert first.reserve(peer, size, capacity_bps=1_000_000, now_ms=1_000) is None
    assert second.reserve(peer, size, capacity_bps=1_000_000, now_ms=1_000) is not None
    again = trainer_budget()
    assert again.reserve(peer, size, capacity_bps=1_000_000, now_ms=1_000) is not None

    trainer = _trainer(budget=first)
    trainer.manifest["trainer_count"] = 4
    trainer._make_selector()
    kept = trainer.selector.budget
    assert kept is first
    trainer._make_selector()
    assert trainer.selector.budget is kept
    assert trainer.budget is first


def test_missing_samples_cannot_pass_a_sealed_window():
    """B7.4: a hole, a 70s jump, or an unread member leaves the sealed row null."""
    samples = [
        (0.0, None, 1, {"leases": 4}),
        (10.0, None, 1, {"leases": None}),
        (80.0, None, 1, {"leases": 4}),
    ]
    points = _gauge_points(samples, "leases")
    assert points[1][1] is None
    assert sustained_peak(points, 60, max_gap=MAX_SAMPLE_GAP_S) is None
    assert sustained_peak([(0, 5), (70, 5)], 60, max_gap=MAX_SAMPLE_GAP_S) is None
    continuous = [(10 * index, 4) for index in range(8)]
    assert sustained_peak(continuous, 60, max_gap=MAX_SAMPLE_GAP_S) == pytest.approx(4.0)
    later = [(0, 9), (10, None)] + [(100 + 10 * index, 3) for index in range(7)]
    assert sustained_peak(later, 60, max_gap=MAX_SAMPLE_GAP_S) == pytest.approx(3.0)
    # Default max_gap does not split a 30s step. A None does, even without max_gap.
    stepped = [(0, 0), (30, 10), (60, 40), (90, 70), (120, 80)]
    assert sliding_max_rate(stepped, 60) == pytest.approx(1.0)
    assert sliding_max_rate(stepped, 60, max_gap=MAX_SAMPLE_GAP_S) == pytest.approx(1.0)
    holed = [(10 * index, index) for index in range(5)]
    holed.append((50, None))
    holed.extend((60 + 10 * index, index) for index in range(4))
    assert sliding_max_rate(holed, 60) is None
    judged = check_budgets(
        {"lease_watch_load": None},
        table=[{"metric": "lease_watch_load", "op": "<=", "limit": 3000, "todo": ""}],
    )
    assert judged[0]["status"] == "FAIL"
    assert judged[0]["value"] is None


def test_population_requires_every_member():
    """An unreadable worker or relay is not dropped out of the average or the max."""
    good = {"fd": 10, "rss_bytes": 2000, "trainers": 2, "probe_bytes": 0, "assignment": {}}
    both = coverage_sample([good, dict(good)], [1, 2], [100, 50])
    assert both["fd_per_node"] == pytest.approx(5.0)
    assert both["rss_per_node"] == pytest.approx(1000.0)
    assert both["probe_bytes"] == 0
    assert both["fd_per_relay"] == 2
    assert both["rss_per_relay"] == 100
    missing = coverage_sample([good, None], [1, 2], [100, 50])
    assert missing["fd_per_node"] is None
    assert missing["rss_per_node"] is None
    assert missing["probe_bytes"] is None
    dead = coverage_sample([good], [1, None], [100, 50])
    assert dead["fd_per_relay"] is None
    assert dead["fd_per_node"] == pytest.approx(5.0)
    unread = coverage_sample([{**good, "fd": 0}], [4], [8])
    assert unread["fd_per_node"] is None
    assert unread["probe_bytes"] is None
    assert population_number([1, None], "max") is None
    assert population_number([2, 4], "mean") == pytest.approx(3.0)
    with pytest.raises(ValueError):
        population_number([1], "sum")


def test_unavailable_with_a_limit_fails_and_plain_unavailable_does_not():
    """A sealed row cannot hide behind unavailable=True. The 64 KiB row has no limit."""
    forced = check_budgets(
        {"sealed": 1, "sample": 1},
        table=[
            {"metric": "sealed", "op": "<=", "limit": 10, "unavailable": True, "todo": ""},
            {"metric": "sample", "op": "<=", "limit": None, "unavailable": True, "todo": ""},
        ],
    )
    assert forced[0]["status"] == "FAIL"
    assert forced[0]["value"] is None
    assert forced[1]["status"] == "UNAVAILABLE"
    assert forced[1]["value"] is None
    base = {"trainers": 4, "join_ok": 4, "heartbeat_success_rate": 1.0}
    assert classify_exit({**base, "budgets": [forced[0]]}) == 2
    assert classify_exit({**base, "budgets": [forced[1]]}) == 0


def test_missing_owner_records_fail_closed_without_a_replacement(tmp_path):
    """OWN/XFER come from mesh.discovery.records. This tree does not invent them."""
    import sys

    from ops.qual.dyn_sim import l1_bridge
    from ops.qual.dyn_sim.views import ViewVerifier

    if records_available():
        install()
        from mesh.discovery.records import OWN, XFER
        assert OWN is not None and XFER is not None
        assert not hasattr(l1_bridge, "_own")
        assert not hasattr(l1_bridge, "_xfer")
        return
    sys.modules.pop("mesh.discovery.records", None)
    discovery = sys.modules.get("mesh.discovery")
    if discovery is not None and hasattr(discovery, "records"):
        delattr(discovery, "records")
    l1_bridge._INSTALLED = False
    with pytest.raises(DynError) as caught:
        install()
    assert caught.value.status == D.RETRY_UNAVAILABLE
    assert RECORDS_REQUEST in str(caught.value)
    assert "mesh.discovery.records" not in sys.modules
    assert l1_bridge._INSTALLED is False
    verifier = ViewVerifier(tmp_path, tmp_path)
    with pytest.raises(DynError) as viewed:
        verifier.verify(b"", b"\x11" * 32, "participant", 1)
    assert viewed.value.status == D.RETRY_UNAVAILABLE
    assert RECORDS_REQUEST in str(viewed.value)
    assert "mesh.discovery.records" not in sys.modules
    assert not hasattr(l1_bridge, "_own")
    assert not hasattr(l1_bridge, "_xfer")
