"""Scale-simulator scaffold: budget math, plus ~50 trainers on a local backend.

The integration test skips when etcd or the stub modules are missing.

Exit status of ``python -m ops.qual.dyn_sim.sim`` is 0 when the report was
written, at least 95% of trainers joined, heartbeat success is at least
0.95, and no sealed budget row is FAIL. It is 2 when a floor is missed or a
sealed row fails, including a sealed measurement that is missing. UNSEALED
rows (no limit) and the UNAVAILABLE 64 KiB sample are not failures. SIGINT
and SIGTERM still write the report and use those codes.
"""
import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ops.qual.dyn_sim.budgets import AT31_BUDGETS, check_budgets, failing_budgets
from ops.qual.dyn_sim.report import gini, percentile
from ops.qual.dyn_sim.sim import (
    classify_exit,
    control_txn_per_s,
    new_run_nonce,
    parse_churn,
    parse_rate,
    relay_delta,
    sim_token_id,
)
from ops.qual.dyn_sim.worker import (
    advertised_load_ratio,
    backoff_delay_s,
    candidate_scores,
    churn_delay_s,
    error_key,
    parent_gone,
    select_primary,
    select_standbys,
    transport_backoff_s,
)
from ops.qual.dyn_soak.local_backend import DEFAULT_ETCD
from ops.qual.dyn_soak.stub_protocol import (
    CONTROL_UNAVAILABLE,
    NOT_MEMBER,
    OVERLOADED,
    STALE_INCARNATION,
    STALE_SEQUENCE,
)

DEFAULT = Path(os.environ.get("DYN_ETCD_BIN", DEFAULT_ETCD))


def test_budgets_and_stats_helpers():
    assert gini([5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0]) == 0.0
    assert gini([0, 10]) == pytest.approx(0.5)
    assert gini([1, 1, 1, 10]) > 0.3
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([], 99) is None
    rows = check_budgets({"selection_gini": 0.2, "heartbeat_success_rate": None})
    assert rows
    unavailable = [row for row in rows if row["metric"] == "probe_sampled_transfer_bytes"]
    assert len(unavailable) == 1 and unavailable[0]["status"] == "UNAVAILABLE"
    assert unavailable[0]["value"] is None
    assert all(
        row["status"] == "UNSEALED" for row in rows if row["limit"] is None and row["status"] != "UNAVAILABLE"
    )
    assert all(row["status"] == "FAIL" for row in rows if row["limit"] is not None)
    assert any(row["limit"] is not None for row in AT31_BUDGETS)
    assert any(row["limit"] is None for row in AT31_BUDGETS)
    sealed = check_budgets(
        {"selection_gini": 0.1, "heartbeat_success_rate": 0.5},
        table=[
            {"metric": "selection_gini", "op": "<=", "limit": 0.5, "todo": ""},
            {"metric": "heartbeat_success_rate", "op": ">=", "limit": 0.9, "todo": ""},
            {"metric": "probe_traffic_bytes", "op": "<=", "limit": 10, "todo": ""},
        ],
    )
    assert [row["status"] for row in sealed] == ["PASS", "FAIL", "FAIL"]
    assert parse_rate("50/s") == 50
    assert parse_churn("10%") == pytest.approx(0.1)
    assert parse_churn("0.1") == pytest.approx(0.1)
    assert churn_delay_s(0) is None
    assert churn_delay_s(1) > 0
    assert failing_budgets(rows)
    assert [row["metric"] for row in failing_budgets(sealed)] == [
        "heartbeat_success_rate", "probe_traffic_bytes",
    ]
    # B5 score: a 90 ms RTT gap beats jitter; sub-50 ms spans tie and spread.
    assert select_primary([("near", 0.010), ("far", 0.100)], __import__("random").Random(0)) == "near"
    assert all(
        select_primary([("near", 0.010), ("far", 0.100)], __import__("random").Random(seed)) == "near"
        for seed in range(20)
    )
    spread = {select_primary([("a", 0.010), ("b", 0.011), ("c", 0.0105)], __import__("random").Random(seed)) for seed in range(80)}
    assert spread == {"a", "b", "c"}
    loaded = [
        {"addr": "empty", "rtt": 0.002, "load": 0.0},
        {"addr": "full", "rtt": 0.002, "load": 0.9},
    ]
    assert {select_primary(loaded, __import__("random").Random(seed)) for seed in range(20)} == {"empty"}
    # load_ppm above 800_000 is past the refusal line even when its RTT would win.
    assert select_primary(
        [{"addr": "room", "rtt": 0.040, "load": 0.5}, {"addr": "hot", "rtt": 0.001, "load": 0.85}],
        __import__("random").Random(1),
    ) == "room"
    scored = candidate_scores(
        [
            {"addr": "a", "rtt": 0.001, "load": 0.0, "down": 0, "up": 0, "loss": 0},
            {"addr": "b", "rtt": 0.001, "load": 1.0, "down": 0, "up": 0, "loss": 0},
        ],
        jitter=False,
    )
    assert [row["base_score"] for row in scored] == [1_000_000, 900_000]
    assert advertised_load_ratio({"load": 0, "capacity": 250}) == 0.0
    assert advertised_load_ratio({"load": 25, "capacity": 100}, {"joins": 9}) == pytest.approx(0.25)
    assert advertised_load_ratio({"load": 0, "capacity": 250}, {"load": 100, "capacity": 250}) == pytest.approx(0.4)
    assert error_key(ConnectionRefusedError(61, "Connection refused")) == "ConnectionRefusedError:61:Connection refused"
    assert error_key(ValueError("x")) == "ValueError"
    nonce_a, nonce_b = new_run_nonce(), new_run_nonce()
    assert nonce_a != nonce_b
    assert sim_token_id("run", "sim", nonce_a, 3) == f"run-sim-{nonce_a}-3"
    assert select_standbys([("slow", 0.05), ("fast", 0.01), ("mid", 0.02), ("far", 0.04)], "fast") == ["mid", "far"]
    early = [backoff_delay_s(0, __import__("random").Random(i)) for i in range(20)]
    late = [backoff_delay_s(12, __import__("random").Random(i)) for i in range(20)]
    assert all(0.05 <= delay <= 0.1 for delay in early)
    assert all(1.0 <= delay <= 2.0 for delay in late)
    assert 1.0 <= backoff_delay_s(1024, __import__("random").Random(0)) <= 2.0
    assert transport_backoff_s(OSError(errno.EADDRNOTAVAIL, "exhausted"), 0) == 2.0
    assert error_key(OSError(errno.EMFILE, "Too many open files")) == "OSError:24:Too many open files"
    assert control_txn_per_s({"a": {"etcd_txns": 2}, "b": {"etcd_txns": 1}}, {"a": {"etcd_txns": 8}, "b": {"etcd_txns": 4}}, ["a", "b"], 2) == 4.5
    assert control_txn_per_s({"a": None, "b": {"etcd_txns": 1}}, {"a": {"etcd_txns": 9}, "b": {"etcd_txns": 1}}, ["a", "b"], 2) is None
    assert control_txn_per_s({}, {}, [], 2) is None
    base = {"trainers": 100, "join_ok": 95, "heartbeat_success_rate": 0.95}
    assert classify_exit(base) == 0
    assert classify_exit({**base, "join_ok": 94}) == 2
    assert classify_exit({**base, "heartbeat_success_rate": 0.949}) == 2
    assert classify_exit({**base, "heartbeat_success_rate": None}) == 2
    assert classify_exit({**base, "budgets": [{"status": "FAIL", "metric": "lease_watch_load"}]}) == 2
    assert classify_exit({
        **base,
        "budgets": [{"status": "UNSEALED"}, {"status": "UNAVAILABLE"}, {"status": "PASS"}],
    }) == 0
    assert relay_delta({"etcd_txns": 2, "refused": 1, "etcd_ops": 5}, {"etcd_txns": 8, "refused": 4, "etcd_ops": 9}) == {
        "etcd_txns": 6, "refused": 3, "etcd_ops": 4,
    }
    assert relay_delta({"etcd_txns": 1, "refused": 0}, {"etcd_txns": 2, "refused": 0}) == {"etcd_txns": 1, "refused": 0}
    assert relay_delta(None, {"etcd_txns": 1}) is None
    assert parent_gone(os.getppid()) is False
    assert parent_gone(os.getpid()) is False


class _Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    async def call(self, op, **fields):
        self.sent.append((op, dict(fields)))
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self):
        return None


class _Pool:
    def __init__(self, clients):
        self.clients = clients

    def get(self, addr):
        return self.clients[addr]


def _no_backoff(attempt, rng=None):
    del attempt, rng
    return 0.0


def test_session_pool_reuses_one_connection_and_retain_drops_the_rest(monkeypatch):
    """A second get() is the same client. retain closes every other address."""
    from ops.qual.dyn_sim import worker as worker_mod

    created = []

    class _Fake:
        def __init__(self, host, port, timeout, bump):
            created.append(port)
            self.port = port
            self._writer = None
            bump()

        async def close(self):
            created.append(("closed", self.port))

    monkeypatch.setattr(worker_mod, "_CountedClient", _Fake)
    stats = {}
    pool = worker_mod._Pool(timeout=1, stats=stats, kind="session")
    first = pool.get("127.0.0.1:1")
    again = pool.get("127.0.0.1:1")
    pool.get("127.0.0.1:2")
    assert first is again
    assert created == [1, 2]
    assert stats["session_connects"] == 2
    asyncio.run(pool.retain("127.0.0.1:1"))
    assert ("closed", 2) in created
    assert "127.0.0.1:2" not in pool.clients
    assert pool.get("127.0.0.1:1") is first


def test_token_ids_differ_across_sim_runs(tmp_path):
    """The relay binds token_id to a pubkey with no lease. A new run needs a new id."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from ops.qual.dyn_sim.sim import mint_sim_keys

    root = Ed25519PrivateKey.generate()
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "root.key").write_bytes(root.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()))
    first = mint_sim_keys(keys, "dynsoak", 2)
    ids_first = [json.loads(Path(item["token"]).read_text())["body"]["token_id"] for item in first]
    second = mint_sim_keys(keys, "dynsoak", 2)
    ids_second = [json.loads(Path(item["token"]).read_text())["body"]["token_id"] for item in second]
    assert len(set(ids_first)) == 2
    assert set(ids_first).isdisjoint(ids_second)
    assert all(item["run_nonce"] in ids_first[item["index"]] for item in first)
    assert first[0]["run_nonce"] == first[1]["run_nonce"]
    assert first[0]["run_nonce"] != second[0]["run_nonce"]


def test_probe_keeps_measured_zero_load(monkeypatch):
    """A hello load of 0 is measured. An older relay-set load must not replace it."""
    from ops.qual.dyn_sim import worker as worker_mod

    async def hello(pool, addr, stop, stats, anchors, peer_id, refusal_op):
        del pool, addr, stop, stats, anchors, peer_id, refusal_op
        return {"rtt": 0.001, "load": 0.0}

    monkeypatch.setattr(worker_mod, "_hello_rtt", hello)

    async def run():
        return await worker_mod._probe(
            None,
            [{"addr": "a", "load": 90, "capacity": 100, "peer_id": "p"}],
            asyncio.Event(),
            worker_mod._empty_stats(),
            {},
            "join",
        )

    measured = asyncio.run(run())
    assert measured == [{"addr": "a", "rtt": 0.001, "load": 0.0}]


def test_not_member_stall_ignores_stale_incarnation():
    """STALE_INCARNATION rejoins. Only NOT_MEMBER feeds the lease-stall numbers."""
    from ops.qual.dyn_sim import worker as worker_mod

    async def once(code):
        stats = worker_mod._empty_stats()
        state = {
            "addr": "a", "pid": "p", "inc": 1, "seq": 0, "progress": 0,
            "standbys": [], "last_ok": time.monotonic() - 10,
        }
        action = await worker_mod._beat_until(
            _Pool({"a": _Scripted([{"ok": False, "code": code}])}),
            state, asyncio.Event(), stats, __import__("random").Random(0), None, {}, 0, "a",
        )
        return action, stats

    stale_action, stale = asyncio.run(once(STALE_INCARNATION))
    missing_action, missing = asyncio.run(once(NOT_MEMBER))
    assert stale_action == "rejoin"
    assert stale["not_member_heartbeat"] == 0
    assert stale["not_member_stall_s"] == []
    assert missing_action == "rejoin"
    assert missing["not_member_heartbeat"] == 1
    assert missing["not_member_stall_s"][0] >= 9


def test_overloaded_join_waits_for_retry_after(monkeypatch):
    """An OVERLOADED relay is not joined again before retry_after_s."""
    from ops.qual.dyn_sim import worker as worker_mod

    pauses = []

    async def pause(stop, seconds):
        del stop
        pauses.append(seconds)
        # Time does not pass, so a real sleep would spin. The long wait is the assertion.
        return seconds < 59

    async def discover(*args, **kwargs):
        del args, kwargs
        return [{"addr": "a", "peer_id": "p", "load": 0, "capacity": 250}]

    async def probe(*args, **kwargs):
        del args, kwargs
        return [{"addr": "a", "rtt": 0.001, "load": 0.0}]

    monkeypatch.setattr(worker_mod, "_pause", pause)
    monkeypatch.setattr(worker_mod, "_discover", discover)
    monkeypatch.setattr(worker_mod, "_probe", probe)
    monkeypatch.setattr(worker_mod, "_pop", lambda *args: {})
    sent = []

    class _Client:
        async def call(self, op, **fields):
            del fields
            sent.append(op)
            if len(sent) >= 3:
                raise worker_mod.Stopped()
            return {"ok": False, "code": OVERLOADED, "retry_after_s": 60, "suggestions": []}

        async def close(self):
            return None

    class _Session:
        def get(self, addr):
            del addr
            return _Client()

        async def retain(self, addr):
            del addr

    async def run():
        try:
            await worker_mod._admit(
                _Session(), None,
                {"key_obj": None, "pub": "ab", "token_doc": {"body": {"token_id": "t"}}},
                {"bootstrap": "a"}, asyncio.Event(), worker_mod._empty_stats(),
                __import__("random").Random(0), [1], {},
            )
        except worker_mod.Stopped:
            return

    asyncio.run(run())
    assert sent == ["join"]
    assert pauses[0] < 1
    assert pauses[-1] >= 59


def test_stale_resync_keeps_the_attempted_sequence(monkeypatch):
    """A lost resync reply must not be sent again. A second stale rejoins."""
    from ops.qual.dyn_sim import worker as worker_mod

    monkeypatch.setattr(worker_mod, "backoff_delay_s", _no_backoff)

    async def lost_reply():
        client = _Scripted([
            asyncio.TimeoutError(),
            {"ok": False, "code": STALE_SEQUENCE},
            asyncio.TimeoutError(),
            {"ok": False, "code": STALE_SEQUENCE},
            {"ok": True},
        ])
        state = {"addr": "relay", "pid": "p", "inc": "i", "standbys": [], "seq": 0, "progress": 0}
        action = await worker_mod._beat_until(
            _Pool({"relay": client}), state, asyncio.Event(), worker_mod._empty_stats(),
            __import__("random").Random(0), None, {}, 0, "boot",
        )
        return action, [fields["seq"] for _op, fields in client.sent], state["seq"]

    async def second_stale_rejoins():
        client = _Scripted([
            {"ok": False, "code": STALE_SEQUENCE},
            {"ok": False, "code": STALE_SEQUENCE},
        ])
        state = {"addr": "relay", "pid": "p", "inc": "i", "standbys": [], "seq": 0, "progress": 0}
        action = await worker_mod._beat_until(
            _Pool({"relay": client}), state, asyncio.Event(), worker_mod._empty_stats(),
            __import__("random").Random(0), None, {}, 0, "boot",
        )
        return action, [fields["seq"] for _op, fields in client.sent]

    action, seqs, final = asyncio.run(lost_reply())
    assert action == "ok"
    assert seqs == [1, 1, 2, 2, 3]
    assert final == 3
    action, seqs = asyncio.run(second_stale_rejoins())
    assert action == "rejoin"
    assert seqs == [1, 2]


def test_failover_tries_the_next_standby(monkeypatch):
    from ops.qual.dyn_sim import worker as worker_mod

    async def hello(_pool, addr, _stop, _stats, _anchors, _peer, _op):
        return {"fast": 0.001, "slow": 0.004}[addr]

    monkeypatch.setattr(worker_mod, "_hello_rtt", hello)

    async def scenario():
        fast = _Scripted([{"ok": False, "code": CONTROL_UNAVAILABLE}])
        slow = _Scripted([{"ok": True}])
        state = {
            "addr": "primary", "pid": "p", "inc": "i",
            "standbys": ["fast", "slow"], "seq": 4, "progress": 4,
        }
        stats = worker_mod._empty_stats()
        assignment = {0: "primary"}
        action = await worker_mod._failover(
            _Pool({"fast": fast, "slow": slow, "primary": _Scripted([])}),
            state, asyncio.Event(), stats, __import__("random").Random(0),
            None, assignment, 0, "boot",
        )
        return action, state, stats["failovers"], assignment, fast.sent, slow.sent

    action, state, failovers, assignment, fast_sent, slow_sent = asyncio.run(scenario())
    assert action == "ok"
    assert state["addr"] == "slow"
    assert state["pid"] == "p" and state["inc"] == "i"
    assert failovers == 1
    assert assignment[0] == "slow"
    assert fast_sent[0][1]["seq"] == 5
    assert slow_sent[0][1]["seq"] == 5


def test_parent_gone_while_parent_is_an_unreaped_zombie(tmp_path):
    """kill(pid, 0) stays true for a zombie. Reparenting is the death signal."""
    script = tmp_path / "watch.py"
    script.write_text(
        "import os, sys, time\n"
        "from ops.qual.dyn_sim.worker import parent_gone\n"
        "parent = int(sys.argv[1])\n"
        "path = sys.argv[2]\n"
        "deadline = time.time() + 2\n"
        "while time.time() < deadline:\n"
        "    if parent_gone(parent):\n"
        "        open(path, 'w').write('gone\\n')\n"
        "        raise SystemExit(0)\n"
        "    time.sleep(0.05)\n"
        "open(path, 'w').write('alive\\n')\n"
        "raise SystemExit(1)\n"
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import os, sys, time\n"
        "script, out = sys.argv[1], sys.argv[2]\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.execv(sys.executable, [sys.executable, script, str(os.getppid()), out])\n"
        "time.sleep(0.15)\n"
        "os.kill(os.getpid(), 9)\n"
    )
    out = tmp_path / "result.txt"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    proc = subprocess.Popen(
        [sys.executable, str(parent), str(script), str(out)],
        env=env, start_new_session=True,
    )
    try:
        deadline = time.time() + 3
        while time.time() < deadline and not out.exists():
            time.sleep(0.05)
        assert out.is_file(), "watcher did not report"
        assert out.read_text().strip() == "gone"
        try:
            os.kill(proc.pid, 0)
        except ProcessLookupError:
            raise AssertionError("parent was reaped before the zombie check") from None
    finally:
        try:
            os.waitpid(proc.pid, 0)
        except ChildProcessError:
            pass


def test_sim_fifty_trainers(tmp_path):
    if not DEFAULT.is_file() or not os.access(DEFAULT, os.X_OK):
        pytest.skip(f"etcd binary absent: {DEFAULT}")
    try:
        import ops.qual.dyn_soak.stub_relay  # noqa: F401
        import ops.qual.dyn_soak.stub_trainer  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"dyn soak stubs not importable: {exc}")
    from ops.qual.dyn_sim.sim import main as sim_main
    from ops.qual.dyn_soak.local_backend import LocalBackend
    from ops.qual.dyn_soak.topology import RelaySpec, Topology

    topology = Topology(
        run_id=f"dynsim{os.getpid()}",
        relays=[RelaySpec(0, "local", 1000, []), RelaySpec(1, "local", 1000, [])],
        trainers=[],
        etcd_voters=3,
        session_ttl_s=30,
        heartbeat_s=1.0,
    )
    backend = LocalBackend(topology, tmp_path / "harness")
    sim_out = tmp_path / "sim"
    try:
        backend.up()
        code = sim_main([
            "--harness-out", str(backend.out),
            "--trainers", "50",
            "--workers", "2",
            "--join-rate", "50/s",
            "--churn-per-hour", "10%",
            "--duration", "20",
            "--synthetic-payload-bytes", "0",
            "--out", str(sim_out),
        ])
        report = json.loads((sim_out / "report.json").read_text())
        # A 20s stub has no 60s series. Sealed rows with null measurements FAIL
        # and the run exits 2. The join and heartbeat floors are still met.
        assert code == 2, report
        assert report["exit_code"] == 2
        assert report["join_ok"] == 50
        assert (sim_out / "summary.md").is_file()
        summary = (sim_out / "summary.md").read_text()
        assert "95%" in summary and "UNSEALED" in summary
        assert report["synthetic_payload_bytes"] == 0
        assert report["synthetic_payload_sent"] is False
        assert report["budgets"]
        statuses = {row["metric"]: row for row in report["budgets"]}
        assert statuses["probe_sampled_transfer_bytes"]["status"] == "UNAVAILABLE"
        assert statuses["probe_sampled_transfer_bytes"]["value"] is None
        for row in report["budgets"]:
            if row["status"] == "UNAVAILABLE":
                continue
            if row["limit"] is None:
                assert row["status"] == "UNSEALED", row
            elif row["value"] is None:
                assert row["status"] == "FAIL", row
        assert "relay_egress_bytes_per_s" in report["budget_failures"]
        assert "relay_ingress_bytes_per_s" in report["budget_failures"]
        assert report["heartbeat_success_rate"] is not None
        assert report["heartbeat_success_rate"] >= 0.95
        assert set(report["refusals"]) >= {"join", "heartbeat"}
        assert isinstance(report["errors"], dict)
        assert sum(report["joins_per_relay"].values()) >= report["join_ok"]
        assert sum(report["trainers_per_relay"].values()) <= report["join_ok"]
        assert "failovers" in report and "rejoins" in report
        assert report["relay_stats"]
        for delta in report["relay_stats"].values():
            assert delta is None or "etcd_txns" in delta and "refused" in delta
    finally:
        backend.down()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_pids(path: Path, proc: subprocess.Popen, timeout: float = 20) -> list[int]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.is_file():
            return list(json.loads(path.read_text())["pids"])
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    raise AssertionError(f"worker pids were not written (sim exit {proc.poll()})")


def test_signal_writes_report_and_reaps_exact_pids(tmp_path):
    """SIGINT/SIGTERM write the report. A killed parent does not leave workers."""
    if not DEFAULT.is_file() or not os.access(DEFAULT, os.X_OK):
        pytest.skip(f"etcd binary absent: {DEFAULT}")
    try:
        import ops.qual.dyn_soak.stub_relay  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"dyn soak stubs not importable: {exc}")
    from ops.qual.dyn_soak.local_backend import LocalBackend
    from ops.qual.dyn_soak.topology import RelaySpec, Topology

    topology = Topology(
        run_id=f"dynsig{os.getpid()}",
        relays=[RelaySpec(0, "local", 1000, []), RelaySpec(1, "local", 1000, [])],
        trainers=[],
        etcd_voters=3,
        session_ttl_s=30,
        heartbeat_s=1.0,
    )
    backend = LocalBackend(topology, tmp_path / "harness")
    python = os.environ.get("MESH_QUAL_PYTHON", sys.executable)
    sim_out = tmp_path / "sim-term"
    kill_out = tmp_path / "sim-kill"
    term = kill = None
    term_pids: list[int] = []
    kill_pids: list[int] = []
    try:
        backend.up()
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
        term = subprocess.Popen(
            [python, "-m", "ops.qual.dyn_sim.sim", "--harness-out", str(backend.out),
             "--trainers", "4", "--workers", "2", "--join-rate", "50/s", "--churn-per-hour", "0",
             "--duration", "30", "--out", str(sim_out)],
            cwd=str(Path(__file__).resolve().parents[3]), env=env, start_new_session=True,
        )
        term_pids = _wait_pids(sim_out / "worker-pids.json", term)
        os.kill(term.pid, signal.SIGINT)
        assert term.wait(timeout=30) in (0, 2)
        report = json.loads((sim_out / "report.json").read_text())
        assert report["interrupted_by"] == signal.SIGINT
        assert "exit_rule" in report
        for pid in term_pids:
            assert not _alive(pid), pid
        kill = subprocess.Popen(
            [python, "-m", "ops.qual.dyn_sim.sim", "--harness-out", str(backend.out),
             "--trainers", "4", "--workers", "2", "--join-rate", "50/s", "--churn-per-hour", "0",
             "--duration", "30", "--out", str(kill_out)],
            cwd=str(Path(__file__).resolve().parents[3]), env=env, start_new_session=True,
        )
        kill_pids = _wait_pids(kill_out / "worker-pids.json", kill)
        os.kill(kill.pid, signal.SIGKILL)
        kill.wait(timeout=5)
        deadline = time.time() + 5
        while time.time() < deadline and any(_alive(pid) for pid in kill_pids):
            time.sleep(0.1)
        for pid in kill_pids:
            assert not _alive(pid), pid
    finally:
        for proc in (term, kill):
            if proc is not None and proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
        for pid in [*term_pids, *kill_pids]:
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
        backend.down()
