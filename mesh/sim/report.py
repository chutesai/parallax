"""Minute-by-minute and final telemetry collector and markdown/JSON reporter for ``sim``."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


def percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    s = sorted(float(v) for v in values)
    n = len(s)

    def _p(q: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
        return round(s[idx], 3)

    return {
        "count": n,
        "p50": _p(0.50),
        "p95": _p(0.95),
        "p99": _p(0.99),
        "max": round(s[-1], 3),
    }


def sample_process_stats(pids: Mapping[str, tuple[int, str]]) -> dict[str, dict[str, Any]]:
    """Sample CPU% and RSS MiB for exact PIDs using ``ps`` (portable Linux & macOS)."""
    if not pids:
        return {}
    pid_list = [str(pid) for pid, _ in pids.values() if pid > 0]
    if not pid_list:
        return {}
    by_pid: dict[int, tuple[float, float]] = {}
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=,pcpu=,rss=", "-p", ",".join(pid_list)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                by_pid[int(parts[0])] = (float(parts[1]), round(int(parts[2]) / 1024.0, 2))
    except Exception:
        pass
    res: dict[str, dict[str, Any]] = {}
    for label, (pid, role) in pids.items():
        cpu, rss_mib = by_pid.get(pid, (0.0, 0.0))
        res[label] = {
            "pid": pid,
            "role": role,
            "alive": pid in by_pid,
            "cpu_pct": cpu,
            "rss_mib": rss_mib,
        }
    return res


def sample_trunk_homes(status_urls: Sequence[str]) -> dict[str, Any]:
    """Query every trunk home's ``/status`` HTTP endpoint and aggregate queue/round/lag metrics."""
    homes: list[dict[str, Any]] = []
    service_s_all: list[float] = []
    versions_by_frag: dict[int, int] = {}
    alarms: list[str] = []
    total_admitted = 0.0
    total_refused = 0.0
    total_records = 0.0
    total_noops = 0.0

    for idx, url in enumerate(status_urls):
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            homes.append({"home_index": idx, "url": url, "error": str(exc)})
            continue
        metrics = doc.get("metrics") or {}
        total_admitted += float(metrics.get("trunk_admitted", 0.0))
        total_refused += float(metrics.get("trunk_refused", 0.0))
        total_records += float(metrics.get("trunk_records", 0.0))
        for k, v in metrics.items():
            if k.startswith("trunk_noop:"):
                total_noops += float(v)
        frags = doc.get("fragments") or {}
        for fid_s, fdoc in frags.items():
            fid = int(fid_s)
            versions_by_frag[fid] = int(fdoc.get("version", 0))
            sv = fdoc.get("service_s") or {}
            if isinstance(sv, dict) and sv.get("p50"):
                service_s_all.append(float(sv["p50"]))
            if isinstance(sv, dict) and sv.get("p99"):
                service_s_all.append(float(sv["p99"]))
        for a in doc.get("alarms") or []:
            alarms.append(f"home-{idx}:{a}")
        homes.append({
            "home_index": idx,
            "url": url,
            "lease_held": bool((doc.get("lease") or {}).get("held", False)),
            "roster_size": int(doc.get("roster_size", len(doc.get("roster") or {}))),
            "fragments": {int(k): int(v.get("version", 0)) for k, v in frags.items()},
            "trunk_admitted": float(metrics.get("trunk_admitted", 0.0)),
            "trunk_refused": float(metrics.get("trunk_refused", 0.0)),
            "trunk_records": float(metrics.get("trunk_records", 0.0)),
            "alarms": list(doc.get("alarms") or []),
        })
    return {
        "homes": homes,
        "versions_by_fragment": versions_by_frag,
        "max_version": max(versions_by_frag.values(), default=0),
        "min_version": min(versions_by_frag.values(), default=0),
        "total_admitted": total_admitted,
        "total_refused": total_refused,
        "total_records": total_records,
        "total_noops": total_noops,
        "round_service_s": percentiles(service_s_all),
        "alarms": alarms[:50],
    }


def sample_etcd_status(etcd_endpoints: Sequence[str], etcd_bin: Path) -> dict[str, Any]:
    """Query etcd dbSize, dbSizeInUse, and current revision via ``etcdctl``."""
    etcdctl = etcd_bin.with_name("etcdctl")
    if not etcdctl.is_file() or not etcd_endpoints:
        return {}
    try:
        out = subprocess.check_output(
            [str(etcdctl), f"--endpoints={etcd_endpoints[0]}", "endpoint", "status", "--write-out=json"],
            env={**os.environ, "ETCDCTL_API": "3"},
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
        rows = json.loads(out)
        if rows and isinstance(rows, list):
            st = rows[0].get("Status") or {}
            hdr = st.get("header") or {}
            return {
                "db_size_bytes": int(st.get("dbSize", 0)),
                "db_in_use_bytes": int(st.get("dbSizeInUse", 0)),
                "revision": int(hdr.get("revision", 0)),
                "raft_term": int(st.get("raftTerm", 0)),
            }
    except Exception:
        pass
    return {}


_HEAD_PUB_LINE_RE = re.compile(r"HEAD_PUBLISH(?:_SLOW|_FAST|_TIMING)?\s+seq=(\d+)([^\n]*)")
_HEAD_KV_RE = re.compile(r"([a-z_]+)_(s|ms)=([0-9.]+)")


def sample_head_publish_logs(log_dir: Path) -> dict[str, Any]:
    """Parse ALL head publish per-phase latencies (in ms) and seq from relay logs
    (streaming full logs so join-burst and steady-state publishes are never truncated)."""
    phases: dict[str, list[float]] = {}
    max_seq = 0
    if not log_dir.is_dir():
        return {"head_publish_ms": percentiles([]), "max_head_seq": 0, "phases_ms": {}}
    for lp in sorted(log_dir.glob("relay-*.log")):
        try:
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    m = _HEAD_PUB_LINE_RE.search(line)
                    if m is None:
                        continue
                    max_seq = max(max_seq, int(m.group(1)))
                    rest = m.group(2)
                    for km in _HEAD_KV_RE.finditer(rest):
                        name, unit, val = km.group(1), km.group(2), float(km.group(3))
                        ms = val * 1000.0 if unit == "s" else val
                        phases.setdefault(name, []).append(ms)
        except Exception:
            pass
    total_ms = phases.get("total", [])
    return {
        "head_publish_ms": percentiles(total_ms),
        "max_head_seq": max_seq,
        "phases_ms": {k: percentiles(v) for k, v in sorted(phases.items())},
    }


_GRANT_WARN_RE = re.compile(
    r"g\.(issue|complete)\s+(?:(local|forward)\s+)?returned\s+([A-Z_]+)(?:\s+stage=([a-z_]+))?\s+elapsed_s=([0-9.]+)"
)
_GRANT_PROF_PREFIX = "GRANT_PROFILE_JSON "


def sample_grant_profile_logs(log_dir: Path) -> dict[str, Any]:
    """Extract server-side grant timing snapshots (GRANT_PROFILE_JSON) and
    g.issue/g.complete warning elapsed_s distributions from relay-*.log."""
    by_relay: dict[str, dict[str, Any]] = {}
    warn_lat_ms: dict[str, list[float]] = {}
    if not log_dir.is_dir():
        return {"server_snapshots": {}, "relay_warnings_ms": {}}
    for lp in sorted(log_dir.glob("relay-*.log")):
        last_doc: dict[str, Any] | None = None
        try:
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    idx = line.find(_GRANT_PROF_PREFIX)
                    if idx >= 0:
                        try:
                            last_doc = json.loads(line[idx + len(_GRANT_PROF_PREFIX):].strip())
                        except Exception:
                            pass
                    m = _GRANT_WARN_RE.search(line)
                    if m is not None:
                        method = m.group(1)
                        stage = m.group(4) or m.group(2) or "local"
                        status = m.group(3)
                        ms = float(m.group(5)) * 1000.0
                        key = f"g.{method}:{stage}:{status}"
                        warn_lat_ms.setdefault(key, []).append(ms)
        except Exception:
            pass
        if last_doc is not None:
            by_relay[lp.stem] = last_doc
    return {
        "server_snapshots": by_relay,
        "relay_warnings_ms": {k: percentiles(v) for k, v in sorted(warn_lat_ms.items())},
    }


def summarize_grant_traces(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize client-side end-to-end grant lifecycle traces."""
    if not traces:
        return {"count": 0, "metrics_ms": {}, "means_ms": {}, "shares_of_e2e_pct": {}}
    keys = (
        "e2e_ms",
        "issue_wall_ms",
        "issue_rpc_ok_ms",
        "issue_rpc_fail_ms",
        "corpus_fetch_verify_ms",
        "complete_wall_ms",
        "complete_rpc_ok_ms",
        "complete_rpc_fail_ms",
        "complete_rpc_unknown_commit_ms",
        "complete_backoff_ms",
        "complete_hb_ms",
        "complete_inter_step_wait_ms",
    )
    metrics_ms: dict[str, dict[str, float]] = {}
    means_ms: dict[str, float] = {}
    for k in keys:
        vals = [float(tr.get(k, 0.0)) for tr in traces]
        metrics_ms[k] = percentiles(vals)
        means_ms[k] = round(sum(vals) / len(vals), 3)
    e2e_mean = max(1e-6, means_ms.get("e2e_ms", 0.0))
    shares = {
        k: round(100.0 * means_ms[k] / e2e_mean, 2)
        for k in keys
        if k != "e2e_ms"
    }
    avg_issue_att = round(sum(float(tr.get("issue_attempts", 1)) for tr in traces) / len(traces), 3)
    avg_comp_att = round(sum(float(tr.get("complete_attempts", 0)) for tr in traces) / len(traces), 3)
    avg_unk = round(sum(float(tr.get("complete_unknown_commits", 0)) for tr in traces) / len(traces), 3)
    return {
        "count": len(traces),
        "avg_issue_attempts": avg_issue_att,
        "avg_complete_attempts": avg_comp_att,
        "avg_complete_unknown_commits": avg_unk,
        "metrics_ms": metrics_ms,
        "means_ms": means_ms,
        "shares_of_e2e_pct": shares,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render human-readable summary markdown for a scenario run."""
    cfg = report.get("config") or {}
    agg = report.get("learner_aggregate") or {}
    trunk = report.get("trunk_homes") or {}
    etcd = report.get("etcd") or {}
    oracle = report.get("oracle") or {}
    procs = report.get("processes") or {}
    owners = report.get("owners") or {}
    gw = report.get("grant_window_coverage") or {}
    pc = report.get("pass_criteria") or {}
    lines = [
        f"# Fleet Simulation Report — N={cfg.get('learners')} ({cfg.get('shape')})",
        "",
        f"- **Verdict**: `{'PASS' if pc.get('passed') else 'FAIL'}` (failed_checks=`{pc.get('failed_checks', [])}`)",
        f"- **Duration**: `{report.get('elapsed_s', 0):.1f}s` (target `{cfg.get('duration_s')}s`, step_s=`{cfg.get('spark_step_s')}/{cfg.get('m5_step_s')}`)",
        f"- **Topology**: `{cfg.get('relays')}` relays, `{cfg.get('homes')}` trunk homes, `{cfg.get('owners', 0)}` dynamic owners, `{cfg.get('fragments')}` fragments, `{cfg.get('corpus_replicas')}` corpus replicas",
        f"- **Mix / Churn / Faults**: mix=`{cfg.get('mix')}`, churn=`{cfg.get('churn')}/min`, faults=`{cfg.get('faults')}`",
        f"- **Independent Pure-NumPy Oracle**: `{'EXACT MATCH' if oracle.get('exact') else 'DIVERGENCE DETECTED'}` "
        f"(advancing={oracle.get('fragments_advancing', 0)}/{oracle.get('fragments_total', 0)}, "
        f"zero_v={oracle.get('fragments_zero_version', [])}, "
        f"replay_verified={oracle.get('replay_verified_fragments', 0)}/{oracle.get('fragments_total', 0)}, "
        f"versions={oracle.get('versions_checked', 0)}, updates={oracle.get('updates_checked', 0)}, "
        f"home_proofs={oracle.get('home_proofs_verified', 0)}, receipts={oracle.get('learner_receipts_checked', 0)}, "
        f"faults_refused={oracle.get('fault_offers_submitted', 0) - oracle.get('fault_offers_accepted', 0)}/{oracle.get('fault_offers_submitted', 0)})",
        f"- **Grant 60s Window Coverage**: min=`{gw.get('min_pct_completed', 0)}%`, all_passed_95pct=`{gw.get('all_windows_passed_95pct', False)}`",
        f"- **Expert Owners**: received=`{owners.get('evidence_received', 0)}`, verified=`{owners.get('evidence_verified', 0)}`, folds=`{owners.get('folds_performed', 0)}`, published=`{owners.get('states_published', 0)}`",
        "",
    ]
    if oracle.get("first_divergence"):
        lines.append(f"> **FIRST DIVERGENCE**: `{json.dumps(oracle['first_divergence'])}`")
        lines.append("")
    lines.extend([
        "## Fleet & Throughput Summary",
        f"- Joined learners: `{agg.get('joined', 0)}/{cfg.get('learners', 0)}` (currently_live={agg.get('currently_live', 0)}, rejoins={agg.get('rejoins', 0)}, left={agg.get('left', 0)}, crashed={agg.get('crashed', 0)}, session_lapses={agg.get('session_lapses', 0)})",
        f"- Total steps: `{agg.get('steps', 0)}`, offers/s: `{agg.get('offers_per_s', 0):.2f}`, installs/s: `{agg.get('installs_per_s', 0):.2f}`, bytes/s: `{agg.get('bytes_per_s', 0):.0f}`",
        f"- Trunk versions: min=`{trunk.get('min_version', 0)}`, max=`{trunk.get('max_version', 0)}`, admitted=`{trunk.get('total_admitted', 0):.0f}`, records=`{trunk.get('total_records', 0):.0f}`, noops=`{trunk.get('total_noops', 0):.0f}`",
        f"- Grants: issued=`{agg.get('grants_issued', 0)}`, completed=`{agg.get('grants_completed', 0)}`, parts=`{agg.get('grant_parts_completed', 0)}`, latency ms: `{agg.get('grant_latency_ms')}`",
        f"- Trunk submit latency ms: `{agg.get('submit_latency_ms')}`; per-learner install lag: `{agg.get('install_lag')}`",
        f"- Corpus blocks verified/fetched: `{agg.get('corpus_blocks_verified', 0)}/{agg.get('corpus_blocks_fetched', 0)}` (`{agg.get('corpus_bytes_fetched', 0)}` B); Expert evidence sent: `{agg.get('expert_evidence_sent', 0)}`, folds verified/installed: `{agg.get('expert_folds_verified', 0)}/{agg.get('expert_folds_installed', 0)}`",
        f"- etcd: dbSize=`{etcd.get('db_size_bytes', 0)}` B, inUse=`{etcd.get('db_in_use_bytes', 0)}` B, rev=`{etcd.get('revision', 0)}`, write_rate=`{etcd.get('writes_per_s', 0):.2f}/s`",
        f"- Head publish: `{report.get('head_publish')}`",
        f"- Refusals by status: `{json.dumps(agg.get('refusals_by_status', {}), sort_keys=True)}`",
        "",
        "## Per-Fragment Status (All Fragments)",
        "| Fragment | Classes | Numel | Max Version | Updates | Noops | Admitted | Replay OK |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for fid_s, fdoc in sorted((oracle.get("per_fragment") or {}).items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"| {fid_s} | `{','.join(fdoc.get('classes') or ())}` | {fdoc.get('numel', 0)} | "
            f"{fdoc.get('max_version', 0)} | {fdoc.get('updates', 0)} | {fdoc.get('noops', 0)} | "
            f"{fdoc.get('admitted_offers', 0)} | {fdoc.get('replay_ok', False)} |"
        )
    lines.extend([
        "",
        "## Syncer Process Resources",
        "| Process | Role | Alive | CPU % | RSS MiB |",
        "|---|---|---|---:|---:|",
    ])
    for label, p in sorted(procs.items()):
        lines.append(f"| `{label}` | {p['role']} | {p['alive']} | {p['cpu_pct']:.1f} | {p['rss_mib']:.1f} |")
    lines.append("")
    return "\n".join(lines)
