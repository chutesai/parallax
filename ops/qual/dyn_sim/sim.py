"""Wave 0 scale simulator, with a Stage 1 real-protocol backend.

``--backend stub`` (the default) drives the Wave 0 stub relays.
``--backend real`` starts a loopback etcd, six R0 relays (three voters), and
trainers that speak Join, Heartbeat, and PullView.

The 500-trainer AT-31 command (loopback only; several minutes)::

    uv run --extra dev python -m ops.qual.dyn_sim.sim \\
        --backend real --trainers 500 --workers 4 --join-rate 20/s \\
        --churn-per-hour 10% --heartbeat-s 5 --duration 180 \\
        --relay-restart-after 90 --relay-down-s 8 \\
        --out /tmp/dyn-sim-at31-500



``python -m ops.qual.dyn_sim.sim`` fans simulated trainers across worker
processes. Each worker is one OS process. The parent records those PIDs and
is the only thing that signals them. A worker also exits if its parent
disappears, so a crashed parent does not leave trainers behind.

Inside a worker every trainer is an asyncio task. It probes the relay set
with ``hello`` and picks a primary by the CONTRACTS Part B B5 score
(weights down/up/rtt/loss/load 35/15/25/15/10). The stub ranks on hello RTT
plus the advertised load ratio, with jitter so equal links spread, and keeps
two standbys. Each trainer reuses one session connection.

``--harness-out`` reads a live dyn soak run (bootstrap, relay advertise
addresses, anchors, keyset, etcd). Trainer keys are minted with that run's
root key; a fresh ``generate_keyset`` would be a different root and could not
join.

``--synthetic-payload-bytes`` is recorded for AT-35 and is not sent.

Signal handlers are installed before key minting and the baseline sample, so
SIGINT or SIGTERM during startup still writes the report. The stub backend
removes previous ``worker-*.json`` files in ``--out``. The real backend
writes each invocation under ``--out/runs/<nonce>/`` and leaves earlier runs
in place. The latest ``report.json`` and ``summary.md`` are also written at
``--out``.

Exit status
    0
        The run finished, or was stopped by SIGINT or SIGTERM, and wrote
        ``report.json``. Joined trainers are at least 95% of ``--trainers``,
        ``heartbeat_success_rate`` is at least 0.95, and no sealed budget row
        is FAIL. UNSEALED rows (no limit) and the UNAVAILABLE 64 KiB sample
        row are not failures.
    2
        ``join_ok`` is under 95% of ``--trainers``,
        ``heartbeat_success_rate`` is missing or under 0.95, or a sealed
        budget row is FAIL. A sealed row with no measurement is FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from ops.qual.dyn_sim.budgets import check_budgets, failing_budgets
from ops.qual.dyn_sim.metrics import rate
from ops.qual.dyn_sim.report import gini, max_min_ratio, percentile, write_report
from ops.qual.dyn_sim.worker import error_key

REPO = Path(__file__).resolve().parents[3]
PYTHON = os.environ.get("MESH_QUAL_PYTHON", sys.executable)
JOIN_OK_PERCENT = 95
HEARTBEAT_OK_MIN = 0.95
EXIT_RULE = (
    "0 when the run finished and wrote this report, join_ok is at least 95% of trainers, "
    "heartbeat_success_rate is at least 0.95, and no sealed budget row is FAIL. "
    "2 when a floor is missed or a sealed row fails, including a sealed measurement "
    "that is unavailable. SIGINT and SIGTERM still write the report and use the same codes. "
    "UNSEALED budget rows are not failures. UNAVAILABLE rows are not failures."
)
SELECTION = (
    "B5 score weights down/up/rtt/loss/load 35/15/25/15/10; "
    "stub ranks on hello RTT and advertised load/capacity "
    "(status file when it publishes both); RTT spans <=50ms tie; "
    "score jitter spreads equal links; one reused session connection"
)


def parse_rate(text: str) -> float:
    raw = str(text).strip().lower().replace("/s", "").replace("per_s", "").strip()
    return float(raw)


def parse_churn(text: str) -> float:
    raw = str(text).strip()
    if raw.endswith("%"):
        return float(raw[:-1]) / 100.0
    return float(raw)


def new_run_nonce() -> str:
    """Unique per sim invocation. Token ids are bound to a pubkey in etcd with no lease."""
    return f"{time.time_ns():x}-{os.getpid():x}-{random.randrange(1 << 32):x}"


def sim_token_id(run_id: str, prefix: str, nonce: str, index: int) -> str:
    """Join token id. The nonce keeps a later sim run from colliding with an earlier key."""
    return f"{run_id}-{prefix}-{nonce}-{index}"


def mint_sim_keys(keys_dir: Path, run_id: str, trainers: int, prefix: str = "sim",
                  nonce: str | None = None) -> list[dict]:
    """Sign join tokens with the existing root. Does not rotate the root.

    ``token_id`` includes ``nonce``. The relay stores ``token/<token_id> -> pubkey``
    without a lease, and refuses the same id presented by a different key
    (``BAD_TOKEN``). A second sim against a live fleet must not reuse ids.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from ops.qual.dyn_soak.keys import TOKEN_DOMAIN, canonical, load_key, public_hex, sign

    root_path = keys_dir / "root.key"
    if not root_path.is_file():
        raise FileNotFoundError(f"no root key at {root_path}; point --keys-dir at the harness keyset")
    root = load_key(root_path)
    expiry = int(time.time()) + 86400
    nonce = nonce or new_run_nonce()
    minted = []
    for index in range(int(trainers)):
        key = Ed25519PrivateKey.generate()
        key_path = keys_dir / f"{prefix}-trainer{index}.key"
        key_path.write_bytes(key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()))
        key_path.chmod(0o600)
        pub = public_hex(key)
        token = sign(root, TOKEN_DOMAIN, {
            "run_id": run_id,
            "token_id": sim_token_id(run_id, prefix, nonce, index),
            "node_pubkey_digest": hashlib.sha256(bytes.fromhex(pub)).hexdigest(),
            "expiry": expiry,
            "capacity_class": "stub",
        })
        token_path = keys_dir / f"{prefix}-token{index}.json"
        token_path.write_bytes(canonical(token))
        minted.append({
            "index": index,
            "key": str(key_path),
            "token": str(token_path),
            "nonce": time.time_ns() + index,
            "run_nonce": nonce,
        })
    return minted


def _cmdline(pid: int) -> str:
    try:
        return subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _is_our_worker(pid: int, marker: str) -> bool:
    cmd = _cmdline(pid)
    return bool(cmd) and marker in cmd and "ops.qual.dyn_sim.worker" in cmd


def _signal_exact(pid: int, marker: str, sig: int) -> None:
    """Signal one worker PID. A reused PID whose command does not match is left alone."""
    if not _is_our_worker(pid, marker):
        return
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return


def _reap(procs, marker: str, grace: float = 8.0) -> list[int]:
    """Stop these worker PIDs. Return any that were still alive after SIGKILL."""
    for proc in procs:
        if proc.poll() is None:
            _signal_exact(proc.pid, marker, signal.SIGTERM)
    deadline = time.time() + grace
    for proc in procs:
        if proc.poll() is not None:
            continue
        remaining = deadline - time.time()
        try:
            proc.wait(timeout=max(0.05, remaining))
        except subprocess.TimeoutExpired:
            pass
    alive = []
    for proc in procs:
        if proc.poll() is None:
            _signal_exact(proc.pid, marker, signal.SIGKILL)
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                alive.append(proc.pid)
    return alive


def classify_exit(report: dict) -> int:
    """0 when both quality floors are met and no sealed budget FAILs, otherwise 2.

    UNSEALED and UNAVAILABLE rows are not failures. A report with no budget
    table is judged on the floors alone.
    ``join_ok * 100 < 95 * trainers`` is the join floor (95% exactly passes).
    A missing heartbeat rate is below the 0.95 floor.
    """
    trainers = int(report.get("trainers") or 0)
    joined = int(report.get("join_ok") or 0)
    if trainers <= 0 or joined * 100 < JOIN_OK_PERCENT * trainers:
        return 2
    rate = report.get("heartbeat_success_rate")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or float(rate) < HEARTBEAT_OK_MIN:
        return 2
    for row in report.get("budgets") or []:
        if isinstance(row, dict) and row.get("status") == "FAIL":
            return 2
    return 0


def control_txn_per_s(before, after, relays, elapsed: float):
    """Stub-relay ``etcd_txns`` rate. This is not the committed control write rate.

    The real backend reports committed writes as ``control_write_txn_per_s``
    from the etcd cluster revision. None when any relay is missing a sample
    or ``elapsed`` is not positive. A missing sample is not a zero.
    """
    if not relays or not elapsed or float(elapsed) <= 0:
        return None
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    total_before = 0
    total_after = 0
    for addr in relays:
        left = before.get(addr)
        right = after.get(addr)
        if not isinstance(left, dict) or not isinstance(right, dict):
            return None
        total_before += int(left.get("etcd_txns") or 0)
        total_after += int(right.get("etcd_txns") or 0)
    return (total_after - total_before) / float(elapsed)


def relay_delta(before, after) -> dict | None:
    """Per-relay counter delta. None when either sample is missing.

    ``etcd_ops`` is included only when a sample actually reported it.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    delta = {
        "etcd_txns": int(after.get("etcd_txns") or 0) - int(before.get("etcd_txns") or 0),
        "refused": int(after.get("refused") or 0) - int(before.get("refused") or 0),
    }
    if "etcd_ops" in after or "etcd_ops" in before:
        delta["etcd_ops"] = int(after.get("etcd_ops") or 0) - int(before.get("etcd_ops") or 0)
    return delta


def _sample_stats(addr: str) -> dict | None:
    from ops.qual.dyn_soak.stub_protocol import StubClient, split_addr
    host, port = split_addr(addr)
    client = StubClient(host, port, timeout=3)
    try:
        reply = client.call("stats")
    except (OSError, ValueError):
        return None
    finally:
        client.close()
    if not reply.get("ok"):
        return None
    return reply


def _sample_etcd(endpoints: list[str], run_id: str) -> dict:
    out = {"revision": None, "value_bytes_max": None}
    if not endpoints:
        return out
    try:
        from ops.qual.dyn_soak.etcd_http import EtcdClient
        client = EtcdClient(list(endpoints), timeout=2.0)
        out["revision"] = client.header_revision()
        if run_id:
            rows = client.range("/" + run_id + "/")
            if rows:
                out["value_bytes_max"] = max(len(value) for _key, value, _rev, _ver in rows)
            else:
                out["value_bytes_max"] = 0
    except Exception:  # noqa: BLE001 - metrics stay null when etcd is unreachable
        return out
    return out


def _child_env() -> dict:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "LANG": os.environ.get("LANG", "C"),
        "PYTHONPATH": str(REPO),
        "PYTHONUNBUFFERED": "1",
    }


def _load_harness(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads((Path(path) / "backend_state.json").read_text())


def _merge_counts(docs: list[dict], key: str) -> dict[str, int]:
    merged: dict[str, int] = {}
    for doc in docs:
        raw = doc.get(key) or {}
        if isinstance(raw, list):
            for item in raw:
                name = str(item).split(":", 1)[0] or "error"
                merged[name] = merged.get(name, 0) + 1
            continue
        if not isinstance(raw, dict):
            continue
        for name, count in raw.items():
            try:
                merged[str(name)] = merged.get(str(name), 0) + int(count)
            except (TypeError, ValueError):
                merged[str(name)] = merged.get(str(name), 0) + 1
    return merged


def _merge_refusals(docs: list[dict]) -> dict:
    """Refusal counts split by RPC. A legacy flat map is treated as join refusals."""
    merged: dict[str, dict[str, int]] = {"join": {}, "heartbeat": {}}
    for doc in docs:
        raw = doc.get("refusals") or {}
        if not isinstance(raw, dict) or not raw:
            continue
        if all(isinstance(value, int) for value in raw.values()):
            bucket = merged["join"]
            for code, count in raw.items():
                bucket[str(code)] = bucket.get(str(code), 0) + int(count)
            continue
        for op, counts in raw.items():
            if not isinstance(counts, dict):
                continue
            bucket = merged.setdefault(str(op), {})
            for code, count in counts.items():
                bucket[str(code)] = bucket.get(str(code), 0) + int(count)
    return merged


def _blank_worker(reason: str) -> dict:
    name = (reason.split(":", 1)[0] or "worker_output").strip()
    return {
        "errors": {name: 1},
        "join_ok": 0,
        "join_latencies": [],
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "refusals": {"join": {}, "heartbeat": {}},
        "joins_per_relay": {},
        "failovers": 0,
        "rejoins": 0,
        "assignment": {},
        "fd": None,
        "rss_bytes": None,
        "trainers": 0,
        "leaves": 0,
        "vanishes": 0,
    }


def _finish_report(args, out, relays, etcd, run_id, bootstrap, trainers, workers,
                   started, stats_before, etcd_before, manifests, interrupted_by, alive, run_error,
                   session_ttl=None, run_nonce=None) -> dict:
    elapsed = max(0.001, time.time() - started)
    stats_after = {addr: _sample_stats(addr) for addr in relays}
    etcd_after = _sample_etcd(etcd, run_id)
    worker_docs = []
    for _path, target in manifests:
        try:
            worker_docs.append(json.loads(target.read_text()))
        except (OSError, ValueError) as exc:
            worker_docs.append(_blank_worker(f"{type(exc).__name__}: {exc}"))
    latencies = [item for doc in worker_docs for item in doc.get("join_latencies") or []]
    refusals = _merge_refusals(worker_docs)
    attached: dict[str, int] = {addr: 0 for addr in relays}
    for doc in worker_docs:
        for addr in (doc.get("assignment") or {}).values():
            if addr:
                attached[str(addr)] = attached.get(str(addr), 0) + 1
    joins: dict[str, int] = {addr: 0 for addr in relays}
    for doc in worker_docs:
        for addr, count in (doc.get("joins_per_relay") or {}).items():
            joins[str(addr)] = joins.get(str(addr), 0) + int(count)
    counts = [attached.get(addr, 0) for addr in relays] or [0]
    hb_ok = sum(int(doc.get("heartbeats_ok") or 0) for doc in worker_docs)
    hb_fail = sum(int(doc.get("heartbeats_fail") or 0) for doc in worker_docs)
    hb_total = hb_ok + hb_fail
    attempts = control_txn_per_s(stats_before, stats_after, relays, elapsed)
    # [DECISION] The stub has no revision series, so the 60s burst is None.
    # The sustained row is the revision delta over the run. A rewind is None,
    # not a negative rate. Stub ``etcd_txns`` stays on ``kv_txn_attempts_per_s``
    # and is not a budget input.
    rev_rate = None
    before_rev = etcd_before.get("revision") if isinstance(etcd_before, dict) else None
    after_rev = etcd_after.get("revision") if isinstance(etcd_after, dict) else None
    if before_rev is not None and after_rev is not None:
        rev_rate = rate(before_rev, after_rev, elapsed)
    if rev_rate is not None:
        write_source = (
            "etcd cluster revision; each committed mutating txn advances it once; "
            "read-only txns do not"
        )
    else:
        write_source = "unavailable"
    if attempts is not None:
        attempt_source = (
            "stub relay etcd_txns counter; diagnostic; "
            "not compared to the 100/300 control budget"
        )
    else:
        attempt_source = "unavailable"
    fd_nodes = []
    rss_nodes = []
    for doc in worker_docs:
        count = int(doc.get("trainers") or 0)
        if count and doc.get("fd") is not None:
            fd_nodes.append(doc["fd"] / count)
        if count and doc.get("rss_bytes"):
            rss_nodes.append(doc["rss_bytes"] / count)
    errors = _merge_counts(worker_docs, "errors")
    if run_error is not None:
        name = error_key(run_error)
        errors[name] = errors.get(name, 0) + 1
    stalls = [float(item) for doc in worker_docs for item in (doc.get("not_member_stall_s") or [])]
    try:
        session_ttl = None if session_ttl is None else float(session_ttl)
    except (TypeError, ValueError):
        session_ttl = None
    relay_stats = {addr: relay_delta(stats_before.get(addr), stats_after.get(addr)) for addr in relays}
    metrics = {
        "control_write_txn_per_s": rev_rate,
        "control_write_txn_per_s_burst_60s": None,
        "etcd_revision_per_s": rev_rate,
        "lease_watch_load": None,
        "value_bytes_max": etcd_after.get("value_bytes_max"),
        "relay_egress_bytes_per_s": None,
        "relay_ingress_bytes_per_s": None,
        "selection_gini": gini(counts),
        "selection_max_min": max_min_ratio(counts),
        "selection_max_mean": None,
        "probe_traffic_bytes_per_s": None,
        "probe_sampled_transfer_bytes": None,
        "value_bytes_p99": None,
        "fd_per_relay": None,
        "rss_bytes_per_relay": None,
        "fd_per_simulated_node": (sum(fd_nodes) / len(fd_nodes)) if fd_nodes else None,
        "rss_bytes_per_simulated_node": (sum(rss_nodes) / len(rss_nodes)) if rss_nodes else None,
        "join_latency_p50_s": percentile(latencies, 50),
        "join_latency_p95_s": percentile(latencies, 95),
        "join_latency_p99_s": percentile(latencies, 99),
        "heartbeat_success_rate": (hb_ok / hb_total) if hb_total else None,
    }
    # [DECISION] Sealed B7.4 rows are 60-second series. A run shorter than that
    # has no such measurement. The stub's point samples are not that series.
    if elapsed < 60:
        for key in (
            "lease_watch_load", "watchers", "value_bytes_max", "value_bytes_p99",
            "relay_egress_bytes_per_s", "relay_ingress_bytes_per_s", "selection_max_mean",
            "probe_traffic_bytes_per_s", "fd_per_simulated_node",
            "rss_bytes_per_simulated_node", "fd_per_relay", "rss_bytes_per_relay",
        ):
            metrics[key] = None
    budgets = check_budgets(metrics)
    report = {
        "wave": "W0.3",
        "stub": True,
        "trainers": trainers,
        "workers": workers,
        "duration_s": float(args.duration),
        "elapsed_s": elapsed,
        "join_ok": sum(int(doc.get("join_ok") or 0) for doc in worker_docs),
        "join_latency_p50_s": metrics["join_latency_p50_s"],
        "join_latency_p95_s": metrics["join_latency_p95_s"],
        "join_latency_p99_s": metrics["join_latency_p99_s"],
        "heartbeat_success_rate": metrics["heartbeat_success_rate"],
        "heartbeats_ok": hb_ok,
        "heartbeats_fail": hb_fail,
        "refusals": refusals,
        "trainers_per_relay": attached,
        "joins_per_relay": joins,
        "failovers": sum(int(doc.get("failovers") or 0) for doc in worker_docs),
        "rejoins": sum(int(doc.get("rejoins") or 0) for doc in worker_docs),
        "selection": SELECTION,
        "selection_gini": metrics["selection_gini"],
        "selection_max_min": metrics["selection_max_min"],
        "control_write_txn_per_s": rev_rate,
        "control_write_txn_per_s_burst_60s": None,
        "control_write_txn_source": write_source,
        "kv_txn_attempts_per_s": attempts,
        "kv_txn_attempts_source": attempt_source,
        "etcd_revision_per_s": rev_rate,
        "value_bytes_max": metrics["value_bytes_max"],
        "relay_stats": relay_stats,
        "fd_per_worker": [doc.get("fd") for doc in worker_docs],
        "rss_bytes_per_worker": [doc.get("rss_bytes") for doc in worker_docs],
        "fd_per_simulated_node": metrics["fd_per_simulated_node"],
        "rss_bytes_per_simulated_node": metrics["rss_bytes_per_simulated_node"],
        "leaves": sum(int(doc.get("leaves") or 0) for doc in worker_docs),
        "vanishes": sum(int(doc.get("vanishes") or 0) for doc in worker_docs),
        "synthetic_payload_bytes": int(args.synthetic_payload_bytes),
        "synthetic_payload_sent": False,
        "bootstrap": bootstrap,
        "relays": relays,
        "run_id": run_id,
        "errors": errors,
        "probe_connects": sum(int(doc.get("probe_connects") or 0) for doc in worker_docs),
        "session_connects": sum(int(doc.get("session_connects") or 0) for doc in worker_docs),
        "not_member_join": sum(int(doc.get("not_member_join") or 0) for doc in worker_docs),
        "not_member_heartbeat": sum(int(doc.get("not_member_heartbeat") or 0) for doc in worker_docs),
        "not_member_stall_p50_s": percentile(stalls, 50),
        "not_member_stall_p99_s": percentile(stalls, 99),
        "not_member_stall_max_s": (max(stalls) if stalls else None),
        "not_member_stall_ge_ttl": (
            sum(1 for item in stalls if session_ttl is not None and item >= float(session_ttl) * 0.8)
            if session_ttl is not None else None
        ),
        "session_ttl_s": session_ttl,
        "run_nonce": run_nonce,
        "interrupted_by": interrupted_by,
        "worker_pids_alive": alive,
        "budgets": budgets,
        "budget_failures": [row["metric"] for row in failing_budgets(budgets)],
        "unmeasured": ["lease_watch_load", "relay_egress_bytes", "relay_ingress_bytes", "probe_traffic_bytes"],
        "exit_rule": EXIT_RULE,
    }
    report["exit_code"] = classify_exit(report)
    write_report(out, report)
    return report


def run(args) -> dict:
    if getattr(args, "backend", "stub") == "real":
        from ops.qual.dyn_sim.real_sim import run_real
        return run_real(args)
    signaled = {"sig": None}
    procs = []
    logs = []
    marker_box = {"path": ""}

    def _on_signal(signum, _frame):
        # Record the signal and wake workers already spawned. The report is
        # written on the main path; the handler does not raise.
        signaled["sig"] = int(signum)
        marker = marker_box["path"]
        if not marker:
            return
        for proc in procs:
            if proc.poll() is None:
                _signal_exact(proc.pid, marker, signal.SIGTERM)

    previous_term = signal.signal(signal.SIGTERM, _on_signal)
    previous_int = signal.signal(signal.SIGINT, _on_signal)
    alive: list[int] = []
    run_error = None
    out = Path(args.out)
    relays: list[str] = []
    etcd: list = []
    run_id = "dynsoak"
    bootstrap = ""
    trainers = int(args.trainers)
    workers = max(1, int(args.workers))
    manifests: list = []
    stats_before: dict = {}
    etcd_before: dict = {}
    started = time.time()
    session_ttl = None
    run_nonce = None
    try:
        try:
            state = _load_harness(args.harness_out)
            relays = [item.strip() for item in (args.relays or "").split(",") if item.strip()]
            if not relays:
                relays = [addr for addr in (state.get("relay_advertise") or {}).values() if addr]
            bootstrap = args.bootstrap or state.get("bootstrap") or ""
            anchors = args.anchors or state.get("anchors")
            keys_dir = args.keys_dir or state.get("keys_dir")
            run_id = state.get("run_id") or run_id
            if anchors and not state.get("run_id"):
                try:
                    run_id = json.loads(Path(anchors).read_text()).get("run_id") or run_id
                except (OSError, ValueError):
                    pass
            etcd = list(state.get("etcd_endpoints") or [])
            heartbeat = args.heartbeat_s
            if heartbeat is None:
                heartbeat = float((state.get("topology") or {}).get("heartbeat_s", 1.0))
            topology = state.get("topology") or {}
            try:
                session_ttl = float(topology.get("session_ttl_s")) if topology.get("session_ttl_s") is not None else None
            except (TypeError, ValueError):
                session_ttl = None
            status_by_addr = {}
            roles = state.get("roles") or {}
            for name, addr in (state.get("relay_advertise") or {}).items():
                role = roles.get(name) or {}
                path = role.get("status_path") or ""
                if addr and path:
                    status_by_addr[str(addr)] = str(path)
            if not relays or not bootstrap or not anchors or not keys_dir:
                raise SystemExit(
                    "need --relays, --bootstrap, --anchors, and --keys-dir, or --harness-out from a live run"
                )
            out.mkdir(parents=True, exist_ok=True)
            marker_box["path"] = str(out)
            rate = parse_rate(args.join_rate)
            churn = parse_churn(args.churn_per_hour)
            minted = mint_sim_keys(Path(keys_dir), run_id, trainers)
            run_nonce = minted[0]["run_nonce"] if minted else None
            for index, item in enumerate(minted):
                item["start_delay"] = 0.0 if rate <= 0 else index / rate
            workers = max(1, min(int(args.workers), trainers or 1))
            chunks = [[] for _ in range(workers)]
            for index, item in enumerate(minted):
                chunks[index % workers].append(item)
            for index, chunk in enumerate(chunks):
                if not chunk:
                    continue
                path = out / f"manifest-{index}.json"
                target = out / f"worker-{index}.json"
                # A reused --out must not aggregate the previous run's attachments.
                target.unlink(missing_ok=True)
                manifest = {
                    "worker_index": index,
                    "trainers": chunk,
                    "bootstrap": bootstrap,
                    "anchors": anchors,
                    "duration": float(args.duration),
                    "heartbeat_s": float(heartbeat),
                    "churn_per_hour": churn,
                    "join_rate": rate,
                    "synthetic_payload_bytes": int(args.synthetic_payload_bytes),
                    "seed": index + 1,
                    "parent_pid": os.getpid(),
                    "out": str(target),
                    "status_by_addr": status_by_addr,
                    "session_ttl_s": session_ttl,
                    "run_nonce": run_nonce,
                }
                path.write_text(json.dumps(manifest))
                manifests.append((path, target))
            stats_before = {addr: _sample_stats(addr) for addr in relays}
            etcd_before = _sample_etcd(etcd, run_id)
            started = time.time()
            if not signaled["sig"]:
                for path, _target in manifests:
                    if signaled["sig"]:
                        break
                    log_path = out / f"{path.stem}.log"
                    handle = log_path.open("ab")
                    logs.append(handle)
                    proc = subprocess.Popen(
                        [PYTHON, "-m", "ops.qual.dyn_sim.worker", "--manifest", str(path)],
                        cwd=str(REPO), env=_child_env(), stdin=subprocess.DEVNULL,
                        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    procs.append(proc)
                    (out / "worker-pids.json").write_text(json.dumps({"pids": [item.pid for item in procs]}) + "\n")
                timeout = float(args.duration) + 60
                deadline = time.time() + timeout
                for proc in procs:
                    while proc.poll() is None and not signaled["sig"]:
                        remaining = deadline - time.time()
                        if remaining <= 0:
                            break
                        try:
                            proc.wait(timeout=min(1.0, remaining))
                        except subprocess.TimeoutExpired:
                            continue
        except Exception as exc:  # noqa: BLE001 - a partial run still writes its report
            run_error = exc
        for handle in logs:
            handle.close()
        logs.clear()
        if marker_box["path"]:
            alive = _reap(procs, marker_box["path"])
        return _finish_report(
            args, out, relays, etcd, run_id, bootstrap, trainers, workers,
            started, stats_before, etcd_before, manifests, signaled["sig"], alive, run_error,
            session_ttl=session_ttl, run_nonce=run_nonce,
        )
    finally:
        for handle in logs:
            handle.close()
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("stub", "real"), default="stub")
    parser.add_argument("--relay-restart-after", type=float, default=0,
                        help="seconds before killing one relay on the real backend; 0 skips it")
    parser.add_argument("--relay-down-s", type=float, default=8)
    parser.add_argument("--etcd-bin", default="")
    parser.add_argument("--relays", default="", help="comma-separated host:port advertise addresses")
    parser.add_argument("--harness-out", default="", help="live harness output directory")
    parser.add_argument("--bootstrap", default="")
    parser.add_argument("--anchors", default="")
    parser.add_argument("--keys-dir", default="")
    parser.add_argument("--trainers", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--join-rate", default="50/s")
    parser.add_argument("--churn-per-hour", default="10%")
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--heartbeat-s", type=float, default=None)
    parser.add_argument("--synthetic-payload-bytes", type=int, default=0)
    parser.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the simulator and return 0 or 2. See the module docstring."""
    args = build_parser().parse_args(argv)
    report = run(args)
    print(
        f"join_ok={report['join_ok']}/{report['trainers']} "
        f"heartbeat_success_rate={report['heartbeat_success_rate']} "
        f"exit={report['exit_code']} out={args.out}"
    )
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
