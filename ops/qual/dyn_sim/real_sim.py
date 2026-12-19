"""Stage 1 parent: real etcd, six R0 relays, simulated trainers.

The parent publishes RelayHealth from worker assignment files, because the R0
runtime does not. It signs those adverts with the node seeds it created and
trainers accept them only through package Y's verifier. A relay join/leave in
this stage is a registered process stopped and started again by exact PID.
"""
from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from ops.qual.dyn_sim.budgets import check_budgets, failing_budgets
from ops.qual.dyn_sim.fleet import DYN_MAX_CONCURRENCY, RELAY_GRPC_WORKERS, RealFleet
from ops.qual.dyn_sim.metrics import (
    BURST_WINDOW_S,
    KEEPALIVE_LABELS,
    KEEPALIVE_METRIC,
    KV_TXN_METRIC,
    MAX_SAMPLE_GAP_S,
    PROPOSAL_METRIC,
    WATCH_STREAM_METRIC,
    WATCHER_METRIC,
    aligned_member_series,
    at31_reference,
    cluster_sum,
    control_measurements,
    per_node_mean,
    population_number,
    series_rate,
    sliding_max_rate,
    sustained_peak,
    value_stats,
)
from ops.qual.dyn_sim.report import gini, max_mean_ratio, max_min_ratio, percentile, qualification, write_report, heartbeat_accounting
from ops.qual.dyn_sim import relay_bytes
from ops.qual.dyn_sim.sim import (
    EXIT_RULE,
    REPO,
    _blank_worker,
    _merge_counts,
    _merge_refusals,
    _reap,
    _signal_exact,
    classify_exit,
    new_run_nonce,
    parse_churn,
    parse_rate,
)
from ops.qual.dyn_sim.worker import error_key, rss_bytes

HEALTH_INTERVAL_S = 0.02
SAMPLE_INTERVAL_S = 10.0
# Judged 60s windows also split on metrics.MAX_SAMPLE_GAP_S. See that constant.
JOIN_GRACE_S = 45.0
# Fixture RelayRecord capacity_slots. A relay at or above this is past the
# B5 slot refusal threshold, so that sample is left out of selection_max_mean.
# [DECISION] No relay egress counter is available, so the 0.8x capacity_bps
# half of the B5 threshold is not applied.
_SLOT_REFUSAL = 500


def choose_restart_index(relays, attached: dict, *, avoid: set | None = None) -> int:
    """Busiest non-voter. If none has trainers, the busiest other relay.

    ``avoid`` is a set of peer ids (the members leader, when known) skipped
    while any other relay still has trainers.
    """
    if not relays:
        raise RuntimeError("no relays")
    blocked = set(avoid or ())

    def count(relay) -> int:
        return int(attached.get(relay.peer_id, 0))

    def pick(pool):
        return max(pool, key=lambda relay: (count(relay), relay.index))

    busy_non = [relay for relay in relays if not relay.voter and count(relay) > 0]
    if busy_non:
        return pick(busy_non).index
    others = [relay for relay in relays if relay.peer_id not in blocked and count(relay) > 0]
    if others:
        return pick(others).index
    return pick(list(relays)).index


def _real_child_env() -> dict:
    env = dict(os.environ)
    prior = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(REPO) if not prior else str(REPO) + os.pathsep + prior
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    return env


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _attached(fleet: RealFleet, progress_paths: list[Path]) -> dict[bytes, int]:
    counts: dict[bytes, int] = {}
    for path in progress_paths:
        doc = _read_json(path)
        if not doc:
            continue
        for addr in (doc.get("assignment") or {}).values():
            relay = fleet.relay_by_addr(str(addr))
            if relay is None:
                continue
            counts[relay.peer_id] = counts.get(relay.peer_id, 0) + 1
    return counts


def _joins_per_s(worker_docs: list[dict]):
    """Initial-admission rate from the first accepted Join to the last.

    Recovery and churn do not move these timestamps or ``join_ok``. None when
    fewer than two Joins succeeded: one timestamp has no span, and dividing by
    the whole run would mix the idle tail into the storm.
    """
    firsts = []
    lasts = []
    joined = 0
    for doc in worker_docs:
        joined += int(doc.get("join_ok") or 0)
        first = doc.get("join_first_unix")
        last = doc.get("join_last_unix")
        if isinstance(first, (int, float)) and isinstance(last, (int, float)):
            firsts.append(float(first))
            lasts.append(float(last))
    if joined < 2 or not firsts or not lasts:
        return None
    span = max(lasts) - min(firsts)
    if span <= 0:
        return None
    return joined / span


def _join_ok(progress_paths: list[Path]) -> int:
    total = 0
    for path in progress_paths:
        doc = _read_json(path)
        if doc:
            total += int(doc.get("join_ok") or 0)
    return total


def _write_traceback(out: Path, exc: BaseException) -> None:
    lines = []
    filename = getattr(exc, "filename", None)
    if filename:
        lines.append(f"filename={filename}")
    for line in traceback.format_exc().splitlines():
        if "seed" in line.lower() or "PRIVATE" in line:
            continue
        lines.append(line)
    try:
        (out / "run-error.txt").write_text("\n".join(lines) + "\n")
    except OSError:
        return


def _write_fault(path: Path, *, epoch: int, phase: str, peer_id: bytes, addr: str) -> None:
    payload = {
        "epoch": epoch,
        "phase": phase,
        "peer_id_hex": peer_id.hex(),
        "addr": addr,
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload) + "\n")
    os.replace(temporary, path)


def _full(texts) -> bool:
    return bool(texts) and all(isinstance(item, str) for item in texts)


def _counter_series(samples, extract):
    points = []
    for item in samples:
        stamp, texts = item[0], item[1]
        if not _full(texts):
            continue
        value = extract(texts)
        if value is None:
            continue
        points.append((stamp, value))
    return points


def _foreign_fds(pid: int) -> int | None:
    try:
        text = subprocess.check_output(
            ["lsof", "-nP", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return sum(1 for line in text.splitlines() if line and not line.startswith("COMMAND"))


# Gauges filled from worker progress and relay lsof/ps. Their stamp is
# resource_unix, taken after that sampling, not the Prometheus scrape time.
_RESOURCE_GAUGES = frozenset({
    "probe_bytes",
    "fd_per_node",
    "rss_per_node",
    "fd_per_relay",
    "rss_per_relay",
    "selection_max_mean",
    "selection_max_min",
    "selection_gini",
})
# Lease count and value sizes are etcd reads. They are not the revision
# and they are not lsof. etcd_gauge_unix is when those reads returned.
_ETCD_GAUGES = frozenset({"leases", "value_max", "value_p99"})


def _point_stamp(item, key: str):
    """Collection time for one gauge.

    Watchers and watch streams come from the Prometheus scrape, so they
    use sample[0]. Resource gauges use ``resource_unix`` and etcd gauges
    use ``etcd_gauge_unix`` when the sample recorded them. A tuple without
    that key keeps sample[0].
    """
    extra = item[3] if item is not None and len(item) > 3 and isinstance(item[3], dict) else None
    if isinstance(extra, dict) and key in _RESOURCE_GAUGES and "resource_unix" in extra:
        return extra["resource_unix"]
    if isinstance(extra, dict) and key in _ETCD_GAUGES and "etcd_gauge_unix" in extra:
        return extra["etcd_gauge_unix"]
    return item[0] if item else None


def _gauge_points(samples, key: str):
    """One point per sample, including missing values.

    Dropping a None would let the samples on either side form a sealed 60s
    window. A sample that is not a gauge dict is a hole at its stamp.
    The stamp is the collection time of that gauge, not a neighbour series.
    """
    points = []
    for item in samples:
        stamp = _point_stamp(item, key)
        if len(item) < 4 or not isinstance(item[3], dict):
            points.append((stamp, None))
            continue
        points.append((stamp, item[3].get(key)))
    return points


def _worker_readable(doc) -> bool:
    """A worker sample covers the population only with trainers, fds, RSS, and probe bytes.

    [DECISION] ``fd <= 0`` and ``rss == 0`` are unreadable. ``fd_count`` returns
    0 on OSError and ``rss_bytes`` returns 0 on failure. A live process has
    nonzero RSS and fds, and a 0 would pass the sealed limits.
    """
    if not isinstance(doc, dict):
        return False
    try:
        trainers = int(doc.get("trainers") or 0)
        fd_n = float(doc["fd"])
        rss_n = float(doc["rss_bytes"])
        float(doc["probe_bytes"])
    except (KeyError, TypeError, ValueError):
        return False
    if isinstance(doc.get("fd"), bool) or isinstance(doc.get("rss_bytes"), bool):
        return False
    if trainers <= 0 or fd_n <= 0 or rss_n <= 0:
        return False
    return True


def coverage_sample(worker_docs, relay_fds, relay_rss) -> dict:
    """Population gauges. Any unreadable member makes that gauge None.

    Worker docs and relay lists are positional: a missing worker is None in
    ``worker_docs``, and a dead relay or a failed lsof/ps is None in the
    relay lists. The readable subset is not averaged or maxed.
    """
    covered = bool(worker_docs) and all(_worker_readable(doc) for doc in worker_docs)
    if not covered:
        fd_node = rss_node = probe = None
    else:
        fd_node = population_number(
            [float(doc["fd"]) / int(doc["trainers"]) for doc in worker_docs], "mean",
        )
        rss_node = population_number(
            [float(doc["rss_bytes"]) / int(doc["trainers"]) for doc in worker_docs], "mean",
        )
        probe = float(sum(int(doc["probe_bytes"]) for doc in worker_docs))
    return {
        "fd_per_node": fd_node,
        "rss_per_node": rss_node,
        "probe_bytes": probe,
        "workers_covered": covered,
        "fd_per_relay": population_number(list(relay_fds or []), "max"),
        "rss_per_relay": population_number(list(relay_rss or []), "max"),
    }


def _fresh_stamp(value, now: float, max_age_s: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    age = float(now) - float(value)
    return 0.0 <= age <= float(max_age_s)


def read_worker_progress(path, *, run_nonce, pid, alive, now=None, max_age_s=MAX_SAMPLE_GAP_S):
    """Progress that belongs to this invocation's live worker.

    [DECISION] A document counts only when its run nonce and PID match the
    process that is still running, and both progress_unix and resource_unix
    are within max_age_s and not in the future. A dead, stale, or mismatched
    document is a missing sample, so it cannot seal a 60s window.
    """
    if not alive or pid is None:
        return None
    doc = _read_json(Path(path))
    if not isinstance(doc, dict):
        return None
    if str(doc.get("run_nonce") or "") != str(run_nonce):
        return None
    try:
        if int(doc.get("pid")) != int(pid):
            return None
    except (TypeError, ValueError):
        return None
    current = time.time() if now is None else float(now)
    if not _fresh_stamp(doc.get("progress_unix"), current, max_age_s):
        return None
    if not _fresh_stamp(doc.get("resource_unix"), current, max_age_s):
        return None
    return doc


def judged_watch_metrics(samples) -> dict:
    """Watcher gauge the 128 budget seals, and the stream gauge kept beside it.

    B7.4 limits etcd_debugging_mvcc_watcher_total. Several watches can share
    one stream, so the stream count is reported and is not a sealed row.
    """
    return {
        "watchers": sustained_peak(
            _gauge_points(samples, "watchers"), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S,
        ),
        "watch_streams": sustained_peak(
            _gauge_points(samples, "watches"), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S,
        ),
    }


def _write_both(invocation: Path, root: Path, report: dict) -> None:
    report["invocation_dir"] = str(invocation)
    write_report(invocation, report)
    if invocation.resolve() != root.resolve():
        write_report(root, report)


def collect_sample(fleet, slots, *, run_nonce: str) -> tuple:
    """One sample. Prometheus and the revision are stamped when each read returns.

    [DECISION] Those stamps are separate series. ``sample[0]`` is the clock
    immediately after ``scrape`` returns. ``revision_unix`` is the clock
    immediately after ``revision`` returns. Worker progress and per-relay
    lsof/ps run only after both reads, so that delay is outside the
    scrape-to-revision span and does not move either counter stamp. Lease
    count and value lengths are etcd gauges stamped at ``etcd_gauge_unix``,
    after the revision and before lsof. fd, RSS, selection, and probe bytes
    use ``resource_unix``, taken after lsof. The periodic sample and the
    final sample both call this function. A tuple that omits the extra
    stamps keeps ``sample[0]`` for every series.
    """
    texts = fleet.scrape()
    scrape_unix = time.time()
    revision = fleet.revision()
    revision_unix = time.time()
    extra = _gauges_after_counters(fleet, slots, run_nonce=run_nonce, texts=texts)
    extra["scrape_unix"] = scrape_unix
    extra["revision_unix"] = revision_unix
    extra["relay_counters"] = {relay.addr: relay_bytes.read_counter(relay) for relay in fleet.relays}
    return (scrape_unix, texts, revision, extra)


def retain_sample(out: Path, sample: tuple) -> None:
    """Retain raw AT-31 evidence, including unavailable members and counters."""
    with (out / "samples.jsonl").open("a") as handle:
        handle.write(json.dumps(sample) + "\n")


def _gauges_after_counters(fleet, slots, *, run_nonce: str, texts) -> dict:
    """Gauges that are not the revision or the Prometheus counters.

    Watchers are derived from the scrape already taken. Lease count and
    value lengths are read next and stamped before any lsof. Resource
    sampling is last.
    """
    watches = None
    watchers = None
    if _full(texts):
        watches = cluster_sum(texts, WATCH_STREAM_METRIC)
        watchers = cluster_sum(texts, WATCHER_METRIC)
    lengths = fleet.value_lengths()
    leases = fleet.lease_count()
    etcd_gauge_unix = time.time()
    sizes = None if lengths is None else value_stats(lengths)
    progress_read = time.time()
    docs = []
    for slot in slots:
        proc = slot.get("proc")
        pid = None if proc is None else proc.pid
        alive = proc is not None and proc.poll() is None
        docs.append(read_worker_progress(
            slot["path"], run_nonce=run_nonce, pid=pid, alive=alive, now=progress_read,
        ))
    relay_fd = []
    relay_rss = []
    for relay in fleet.relays:
        proc = relay.proc
        if proc is None or proc.poll() is not None:
            relay_fd.append(None)
            relay_rss.append(None)
            continue
        fds = _foreign_fds(proc.pid)
        # 0 is an unreadable lsof/ps result, same rule as a worker sample.
        relay_fd.append(fds if fds else None)
        rss = rss_bytes(proc.pid)
        relay_rss.append(rss if rss else None)
    resource_unix = time.time()
    covered = coverage_sample(docs, relay_fd, relay_rss)
    attached: dict[str, int] = {relay.addr: 0 for relay in fleet.relays}
    if covered["workers_covered"]:
        for doc in docs:
            for addr in (doc.get("assignment") or {}).values():
                if addr:
                    attached[str(addr)] = attached.get(str(addr), 0) + 1
        counts = [attached.get(relay.addr, 0) for relay in fleet.relays]
        ratio = max_mean_ratio(counts) if counts and all(count < _SLOT_REFUSAL for count in counts) else None
        span_min = max_min_ratio(counts) if counts else None
        span_gini = gini(counts) if counts else None
    else:
        ratio = span_min = span_gini = None
    return {
        "leases": leases,
        "watches": watches,
        "watchers": watchers,
        "value_max": None if sizes is None else sizes["max"],
        "value_p99": None if sizes is None else sizes["p99"],
        "probe_bytes": covered["probe_bytes"],
        "fd_per_node": covered["fd_per_node"],
        "rss_per_node": covered["rss_per_node"],
        "fd_per_relay": covered["fd_per_relay"],
        "rss_per_relay": covered["rss_per_relay"],
        "selection_max_mean": ratio,
        "selection_max_min": span_min,
        "selection_gini": span_gini,
        "etcd_gauge_unix": etcd_gauge_unix,
        "resource_unix": resource_unix,
        # [DECISION] Preserve the validated cumulative worker counters for
        # heartbeat-window attribution, without changing budget reductions.
        "worker_progress": docs,
        "loadavg": list(os.getloadavg()),
    }


def _last_gauge(samples, name: str):
    for item in reversed(samples):
        texts = item[1]
        if not _full(texts):
            continue
        value = cluster_sum(texts, name)
        if value is not None:
            return value
    return None


class _HealthPublisher:
    def __init__(self, fleet: RealFleet, progress_paths: list[Path], leader_path: Path):
        self.fleet = fleet
        self.progress_paths = progress_paths
        self.leader_path = leader_path
        self.published = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dyn-sim-health", daemon=True)

    def start(self) -> None:
        self.fleet.publish_health({})
        self._write_leader()
        self.published += 1
        self._thread.start()

    def _write_leader(self) -> None:
        peer = self.fleet.members_leader()
        if peer is None:
            return
        payload = {"peer_id_hex": peer.hex()}
        temporary = self.leader_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload) + "\n")
        os.replace(temporary, self.leader_path)

    def _run(self) -> None:
        while not self._stop.wait(HEALTH_INTERVAL_S):
            try:
                self.fleet.publish_health(_attached(self.fleet, self.progress_paths))
                self._write_leader()
                self.published += 1
            except Exception:
                continue

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def _finish(args, out: Path, fleet: RealFleet | None, started: float, manifests, samples,
            interrupted_by, alive, run_error, restart, published, nonce: str,
            fleet_alive: list[int] | None = None, budget_manager_pid: int | None = None,
            publish_root: Path | None = None) -> dict:
    elapsed = max(0.001, time.time() - started)
    worker_docs = []
    for _path, target in manifests:
        try:
            worker_docs.append(json.loads(target.read_text()))
        except (OSError, ValueError) as exc:
            worker_docs.append(_blank_worker(f"{type(exc).__name__}: {exc}"))
    relays = [] if fleet is None else [relay.addr for relay in fleet.relays]
    latencies = [item for doc in worker_docs for item in doc.get("join_latencies") or []]
    attached_addr: dict[str, int] = {addr: 0 for addr in relays}
    for doc in worker_docs:
        for addr in (doc.get("assignment") or {}).values():
            if addr:
                attached_addr[str(addr)] = attached_addr.get(str(addr), 0) + 1
    joins: dict[str, int] = {addr: 0 for addr in relays}
    for doc in worker_docs:
        for addr, count in (doc.get("joins_per_relay") or {}).items():
            joins[str(addr)] = joins.get(str(addr), 0) + int(count)
    counts = [attached_addr.get(addr, 0) for addr in relays] or [0]
    hb_ok = sum(int(doc.get("heartbeats_ok") or 0) for doc in worker_docs)
    hb_fail = sum(int(doc.get("heartbeats_fail") or 0) for doc in worker_docs)
    hb_delivered = sum(int(doc.get("heartbeats_delivered") or 0) for doc in worker_docs)
    hb_total = hb_ok + hb_fail
    to_relay: dict[str, int] = {}
    from_relay: dict[str, int] = {}
    for doc in worker_docs:
        for addr, count in (doc.get("bytes_to_relay") or {}).items():
            to_relay[str(addr)] = to_relay.get(str(addr), 0) + int(count)
        for addr, count in (doc.get("bytes_from_relay") or {}).items():
            from_relay[str(addr)] = from_relay.get(str(addr), 0) + int(count)
    # Committed control writes are the cluster revision. KV Txn RPC attempts,
    # reads included, are a diagnostic and are not compared to 100/300.
    # etcd_mvcc_txn_total counts each voter's local apply of the same write.
    measured_control = control_measurements(samples)
    mvcc_rows = aligned_member_series(samples, KV_TXN_METRIC)
    mvcc_activity = series_rate(mvcc_rows, "sum")
    mvcc_source = "etcd_mvcc_txn_total_summed_member_applies" if mvcc_activity is not None else "unavailable"
    proposal_rows = aligned_member_series(samples, PROPOSAL_METRIC)
    proposals = series_rate(proposal_rows, "max")
    keep_rows = aligned_member_series(samples, KEEPALIVE_METRIC, KEEPALIVE_LABELS)
    keep = series_rate(keep_rows, "sum")
    keep_source = "grpc_server_handled_total_lease_keepalive" if keep is not None else "unavailable"
    fd_pairs = [(doc.get("fd"), doc.get("trainers")) for doc in worker_docs]
    rss_pairs = [(doc.get("rss_bytes"), doc.get("trainers")) for doc in worker_docs]
    errors = _merge_counts(worker_docs, "errors")
    if run_error is not None:
        name = error_key(run_error)
        errors[name] = errors.get(name, 0) + 1
    # Client protobuf bytes, every attempt. These are not relay interface counters.
    client_sent = sum(to_relay.values()) if to_relay else (0 if worker_docs else None)
    client_received = sum(from_relay.values()) if from_relay else (0 if worker_docs else None)
    probe_bytes = sum(int(doc.get("probe_bytes") or 0) for doc in worker_docs)
    probe_points = _gauge_points(samples, "probe_bytes")
    if worker_docs and samples:
        # Same clock as the probe gauge. A scrape stamp here would sit
        # before the resource sample that produced the series.
        probe_points = list(probe_points) + [(_point_stamp(samples[-1], "probe_bytes"), probe_bytes)]
    probe_rate = sliding_max_rate(probe_points, BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S)
    measured_bytes = relay_bytes.measure(samples, relays)
    relay_out_rate = measured_bytes["relay_egress_bytes_per_s"]
    relay_in_rate = measured_bytes["relay_ingress_bytes_per_s"]
    span = elapsed
    if len(samples) >= 2:
        span = max(0.001, samples[-1][0] - samples[0][0])

    def _judged(key: str):
        return sustained_peak(_gauge_points(samples, key), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S)

    leases = _judged("leases")
    watched = judged_watch_metrics(samples)
    watches = watched["watch_streams"]
    watchers = watched["watchers"]
    value_max = _judged("value_max")
    value_p99 = _judged("value_p99")
    selection_ratio = _judged("selection_max_mean")
    fd_node = _judged("fd_per_node")
    rss_node = _judged("rss_per_node")
    fd_relay = _judged("fd_per_relay")
    rss_relay = _judged("rss_per_relay")
    metrics = {
        "control_write_txn_per_s": measured_control["control_write_txn_per_s"],
        "control_write_txn_per_s_burst_60s": measured_control["control_write_txn_per_s_burst_60s"],
        "etcd_revision_per_s": measured_control["etcd_revision_per_s"],
        "lease_keepalive_per_s": keep,
        "lease_watch_load": leases,
        "watchers": watchers,
        "value_bytes_max": value_max,
        "value_bytes_p99": value_p99,
        "relay_egress_bytes_per_s": relay_out_rate,
        "relay_ingress_bytes_per_s": relay_in_rate,
        "selection_gini": gini(counts),
        "selection_max_min": max_min_ratio(counts),
        "selection_max_mean": selection_ratio,
        "probe_traffic_bytes_per_s": probe_rate,
        "probe_sampled_transfer_bytes": None,
        "fd_per_simulated_node": fd_node,
        "rss_bytes_per_simulated_node": rss_node,
        "fd_per_relay": fd_relay,
        "rss_bytes_per_relay": rss_relay,
        "join_latency_p50_s": percentile(latencies, 50),
        "join_latency_p95_s": percentile(latencies, 95),
        "join_latency_p99_s": percentile(latencies, 99),
        "heartbeat_success_rate": (hb_ok / hb_total) if hb_total else None,
    }
    budgets = check_budgets(metrics)
    compare = at31_reference(metrics)
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    detail = None
    if run_error is not None and fleet is not None:
        detail = fleet._failure_text()
        if not detail:
            detail = None
    report = {
        "wave": "S1",
        "stub": False,
        "backend": "real",
        "trainers": int(args.trainers),
        "workers": max(1, int(args.workers)),
        "duration_s": float(args.duration),
        "elapsed_s": elapsed,
        "measured_span_s": span,
        "join_ok": sum(int(doc.get("join_ok") or 0) for doc in worker_docs),
        "join_latency_p50_s": metrics["join_latency_p50_s"],
        "join_latency_p95_s": metrics["join_latency_p95_s"],
        "join_latency_p99_s": metrics["join_latency_p99_s"],
        "heartbeat_success_rate": metrics["heartbeat_success_rate"],
        "heartbeats_ok": hb_ok,
        "heartbeats_fail": hb_fail,
        "heartbeats_delivered": hb_delivered,
        "refusals": _merge_refusals(worker_docs),
        "join_outcomes": {index: rows for doc in worker_docs
                          for index, rows in doc.get("join_outcomes", {}).items()},
        "trainers_per_relay": attached_addr,
        "joins_per_relay": joins,
        "failovers": sum(int(doc.get("failovers") or 0) for doc in worker_docs),
        "rejoins": sum(int(doc.get("rejoins") or 0) for doc in worker_docs),
        "selection": "RelaySelector over verified RelayHealth (package Y); sticky after the first scored pick",
        "selection_gini": metrics["selection_gini"],
        "selection_max_min": metrics["selection_max_min"],
        "selection_max_mean": metrics["selection_max_mean"],
        "control_write_txn_per_s": measured_control["control_write_txn_per_s"],
        "control_write_txn_per_s_burst_60s": measured_control["control_write_txn_per_s_burst_60s"],
        "control_write_txn_source": measured_control["control_write_txn_source"],
        "kv_txn_attempts_per_s": measured_control["kv_txn_attempts_per_s"],
        "kv_txn_attempts_per_s_burst_60s": measured_control["kv_txn_attempts_per_s_burst_60s"],
        "kv_txn_attempts_source": measured_control["kv_txn_attempts_source"],
        "mvcc_txn_activity_per_s": mvcc_activity,
        "mvcc_txn_activity_source": mvcc_source,
        "raft_proposals_per_s": proposals,
        "lease_keepalive_per_s": keep,
        "lease_keepalive_source": keep_source,
        "etcd_revision_per_s": metrics["etcd_revision_per_s"],
        "lease_watch_load": leases,
        "watch_streams": watches,
        "watchers": watchers,
        "value_bytes_max": value_max,
        "value_bytes_p99": value_p99,
        "relay_egress_bytes_per_s": relay_out_rate,
        "relay_ingress_bytes_per_s": relay_in_rate,
        "relay_byte_source": relay_bytes.SOURCE if relay_out_rate is not None and relay_in_rate is not None else "unavailable",
        "relay_byte_rates": measured_bytes,
        "client_bytes_sent": client_sent,
        "client_bytes_received": client_received,
        "relay_bytes_to": to_relay,
        "relay_bytes_from": from_relay,
        "probe_traffic_bytes": probe_bytes if worker_docs else None,
        "probe_traffic_bytes_per_s": probe_rate,
        "probe_sampled_transfer_bytes": None,
        "fd_per_worker": [doc.get("fd") for doc in worker_docs],
        "rss_bytes_per_worker": [doc.get("rss_bytes") for doc in worker_docs],
        "fd_per_simulated_node": fd_node,
        "rss_bytes_per_simulated_node": rss_node,
        "fd_per_simulated_node_shutdown": per_node_mean(fd_pairs),
        "rss_bytes_per_simulated_node_shutdown": per_node_mean(rss_pairs),
        "fd_per_relay": fd_relay,
        "rss_bytes_per_relay": rss_relay,
        "fd_soft_limit": int(soft),
        "leaves": sum(int(doc.get("leaves") or 0) for doc in worker_docs),
        "vanishes": sum(int(doc.get("vanishes") or 0) for doc in worker_docs),
        "views_ok": sum(int(doc.get("views_ok") or 0) for doc in worker_docs),
        "views_verified": sum(int(doc.get("views_ok") or 0) for doc in worker_docs),
        "views_rejected": sum(int(doc.get("views_rejected") or 0) for doc in worker_docs),
        "health_accepted": sum(int(doc.get("health_accepted") or 0) for doc in worker_docs),
        "health_published": published,
        "churn_incomplete": sum(int(doc.get("churn_incomplete") or 0) for doc in worker_docs),
        "churn_ok": sum(int(doc.get("churn_ok") or 0) for doc in worker_docs),
        "recovery_ok": sum(int(doc.get("recovery_ok") or 0) for doc in worker_docs),
        "synthetic_payload_bytes": int(args.synthetic_payload_bytes),
        "synthetic_payload_sent": False,
        "joins_per_s": _joins_per_s(worker_docs),
        "relay_launch": {
            "grpc_workers": RELAY_GRPC_WORKERS,
            "dyn_max_concurrency": DYN_MAX_CONCURRENCY,
            "source": "tests/dyn/r0/test_runtime.py fleet fixture; run_backbone default dyn concurrency",
        },
        "relays": relays,
        "run_id": "" if fleet is None else fleet.run_id,
        "errors": errors,
        "startup_error": detail,
        "probe_connects": sum(int(doc.get("probe_connects") or 0) for doc in worker_docs),
        "session_connects": sum(int(doc.get("session_connects") or 0) for doc in worker_docs),
        "not_member_join": 0,
        "not_member_heartbeat": 0,
        "not_member_stall_p50_s": None,
        "not_member_stall_p99_s": None,
        "not_member_stall_max_s": None,
        "not_member_stall_ge_ttl": None,
        "session_ttl_s": None,
        "run_nonce": nonce,
        "budget_manager_pid": budget_manager_pid,
        "relay_restart": restart,
        "relay_stats": {},
        "interrupted_by": interrupted_by,
        "worker_pids_alive": alive,
        "fleet_pids_alive": list(fleet_alive or []),
        "budgets": budgets,
        "budget_failures": [row["metric"] for row in failing_budgets(budgets)],
        "budget_compare": compare,
        "at31_reference": compare,
        "sample_count": len(samples),
        "exit_rule": EXIT_RULE,
    }
    report["invocation_dir"] = str(Path(out))
    report.update(heartbeat_accounting(out, samples, report['workers'], hb_ok, hb_fail))
    report['budgets'] = check_budgets(report)
    report['budget_failures'] = [row['metric'] for row in failing_budgets(report['budgets'])]
    report["exit_code"] = classify_exit(report)
    offered = [item for path, _ in manifests for item in json.loads(path.read_text())["trainers"]]
    report["c_rc2_28"] = qualification(report, samples, offered)
    if alive or report["fleet_pids_alive"]:
        report["exit_code"] = 2
    _write_both(Path(out), Path(publish_root) if publish_root is not None else Path(out), report)
    return report


def run_real(args) -> dict:
    signaled = {"sig": None}
    procs = []
    logs = []
    root = Path(args.out)
    nonce = new_run_nonce()
    # [DECISION] Etcd, relay volumes, trainer volumes, and progress files for
    # this invocation live under a fresh run-nonce directory. An earlier run
    # stays on disk. The latest report is also published at --out.
    out = root / "runs" / nonce
    marker = str(out) + os.sep
    fleet: RealFleet | None = None
    fleet_stopped = False
    health: _HealthPublisher | None = None
    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)

    def _on_signal(signum, _frame):
        signaled["sig"] = int(signum)
        for proc in procs:
            if proc.poll() is None:
                _signal_exact(proc.pid, marker, signal.SIGTERM)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    started = time.time()
    run_error = None
    manifests = []
    samples = []
    restart = None
    published = 0
    alive: list[int] = []
    # [DECISION] No fleet-wide ProbeBudget process. Each trainer builds its
    # own allowance. budget_manager_pid stays null.
    budget_pid: int | None = None
    try:
        try:
            out.mkdir(parents=True, exist_ok=True)
            trainers = int(args.trainers)
            fleet = RealFleet(out, etcd_bin=getattr(args, "etcd_bin", "") or "")
            fleet.start()
            workers = max(1, min(int(args.workers), trainers or 1))
            rate = parse_rate(args.join_rate)
            churn = parse_churn(args.churn_per_hour)
            heartbeat = 5.0 if args.heartbeat_s is None else float(args.heartbeat_s)
            items = []
            for index in range(trainers):
                items.append({
                    "index": index,
                    "start_delay": 0.0 if rate <= 0 else index / rate,
                    "volume": str(out / "volumes" / f"t{index}"),
                })
            chunks = [[] for _ in range(workers)]
            for index, item in enumerate(items):
                chunks[index % workers].append(item)
            progress_paths = []
            progress_slots = []
            leader_path = out / "members-leader.json"
            for index, chunk in enumerate(chunks):
                if not chunk:
                    continue
                path = out / f"manifest-{index}.json"
                target = out / f"worker-{index}.json"
                progress = out / f"progress-{index}.json"
                target.unlink(missing_ok=True)
                manifest = {
                    "backend": "real",
                    "worker_index": index,
                    "trainers": chunk,
                    "run_dir": str(fleet.run_dir),
                    "blob_dir": str(fleet.blob_dir),
                    "duration": float(args.duration),
                    "heartbeat_s": heartbeat,
                    "churn_per_hour": churn,
                    "health_dir": str(fleet.health_dir),
                    "fault_path": str(out / "fault.json"),
                    "listener_paths": {r.addr: str(r.volume / 'control-state' / 'listener.json')
                                       for r in fleet.relays},
                    "leader_path": str(leader_path),
                    "progress_path": str(progress),
                    "parent_pid": os.getpid(),
                    "seed": index + 1,
                    "run_nonce": nonce,
                    "trainer_count": trainers,
                    "synthetic_payload_bytes": int(args.synthetic_payload_bytes),
                    "out": str(target),
                }
                path.write_text(json.dumps(manifest))
                manifests.append((path, target))
                progress_paths.append(progress)
                progress_slots.append({"path": progress, "proc": None})
            health = _HealthPublisher(fleet, progress_paths, leader_path)
            health.start()
            python = os.environ.get("MESH_QUAL_PYTHON", sys.executable)
            if not signaled["sig"]:
                for slot, (path, _target) in zip(progress_slots, manifests):
                    if signaled["sig"]:
                        break
                    handle = (out / f"{path.stem}.log").open("ab")
                    logs.append(handle)
                    proc = subprocess.Popen(
                        [python, "-m", "ops.qual.dyn_sim.worker", "--manifest", str(path)],
                        cwd=str(REPO), env=_real_child_env(), stdin=subprocess.DEVNULL,
                        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    slot["proc"] = proc
                    procs.append(proc)
                    (out / "worker-pids.json").write_text(json.dumps({"pids": [item.pid for item in procs]}) + "\n")
            restart_after = float(getattr(args, "relay_restart_after", 0) or 0)
            down_s = float(getattr(args, "relay_down_s", 8) or 0)
            restart_done = restart_after <= 0
            deadline = time.time() + float(args.duration) + 90
            next_sample = 0.0
            while time.time() < deadline and not signaled["sig"]:
                now = time.time()
                if now >= next_sample and fleet is not None:
                    samples.append(collect_sample(fleet, progress_slots, run_nonce=nonce))
                    retain_sample(out, samples[-1])
                    next_sample = now + SAMPLE_INTERVAL_S
                if (
                    not restart_done
                    and fleet is not None
                    and health is not None
                    and now >= started + restart_after
                    and (
                        _join_ok(progress_paths) * 100 >= 95 * trainers
                        or now >= started + restart_after + JOIN_GRACE_S
                    )
                ):
                    index = None
                    try:
                        attached = _attached(fleet, progress_paths)
                        leader = fleet.members_leader()
                        # A serving relay leaves. Killing the members leader stalls
                        # every forwarded Join and Heartbeat, which is a different fault.
                        index = choose_restart_index(
                            fleet.relays, attached, avoid={leader} if leader else set(),
                        )
                        victim = fleet.relays[index]
                        down_started_unix = time.time()
                        old_pid = fleet.kill_relay(index)
                        fleet.publish_health(attached, down_peer=victim.peer_id)
                        _write_fault(
                            out / "fault.json", epoch=1, phase="down",
                            peer_id=victim.peer_id, addr=victim.addr,
                        )
                        time.sleep(max(0.0, down_s))
                        new_pid = fleet.restart_relay(index)
                        # R0's generation-bound notice follows its real self-probe.
                        # restart_relay waits for that notice, never a TCP guess.
                        fleet.publish_health(_attached(fleet, progress_paths), down_peer=None)
                        _write_fault(
                            out / "fault.json", epoch=2, phase="back",
                            peer_id=victim.peer_id, addr=victim.addr,
                        )
                        restart = {
                            "down_started_unix": down_started_unix,
                            "back_unix": time.time(),
                            "index": index,
                            "voter": victim.voter,
                            "peer_id": victim.peer_id.hex(),
                            "addr": victim.addr,
                            "old_pid": old_pid,
                            "new_pid": new_pid,
                        }
                    except Exception as exc:  # noqa: BLE001 - keep sampling after a failed restart
                        run_error = exc
                        _write_traceback(out, exc)
                        if index is not None:
                            relay = fleet.relays[index]
                            dead = relay.proc is None or relay.proc.poll() is not None
                            if dead:
                                try:
                                    prior = None if relay.proc is None else relay.proc.pid
                                    new_pid = fleet.restart_relay(index)
                                    fleet.publish_health(
                                        _attached(fleet, progress_paths), down_peer=None,
                                    )
                                    restart = {
                                        "index": index,
                                        "voter": relay.voter,
                                        "peer_id": relay.peer_id.hex(),
                                        "addr": relay.addr,
                                        "old_pid": prior,
                                        "new_pid": new_pid,
                                        "recovered": True,
                                    }
                                except Exception as exc2:  # noqa: BLE001
                                    _write_traceback(out, exc2)
                    restart_done = True
                if procs and all(proc.poll() is not None for proc in procs):
                    break
                time.sleep(0.2)
            if fleet is not None and not signaled["sig"]:
                samples.append(collect_sample(fleet, progress_slots, run_nonce=nonce))
                retain_sample(out, samples[-1])
        except Exception as exc:  # noqa: BLE001 - a partial run still writes its report
            run_error = exc
            _write_traceback(out, exc)
        for handle in logs:
            handle.close()
        logs.clear()
        if health is not None:
            published = health.published
            health.stop()
            health = None
        alive = _reap(procs, marker, grace=20)
        report = _finish(
            args, out, fleet, started, manifests, samples, signaled["sig"], alive, run_error,
            restart, published, nonce, budget_manager_pid=budget_pid, publish_root=root,
        )
        fleet_alive: list[int] = []
        if fleet is not None:
            fleet_alive = fleet.stop()
            fleet_stopped = True
        if fleet_alive or alive:
            report["fleet_pids_alive"] = fleet_alive
            report["worker_pids_alive"] = alive
            report["exit_code"] = 2
            _write_both(out, root, report)
        return report
    finally:
        for handle in logs:
            handle.close()
        if health is not None:
            health.stop()
        if fleet is not None and not fleet_stopped:
            fleet.stop()
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
