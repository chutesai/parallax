"""Compact evidence bundler, etcd prefix counter, log-error scanner, and
strict Item 3 pass-criteria evaluator for scale ladder runs.

Produces a self-contained, compressed evidence bundle (< 20 MB per run)
containing:
  - ``report_final.json``
  - ``REPORT.md``
  - ``pass_criteria.json``
  - ``env_audit.json``
  - ``etcd_prefix_counts.json``
  - ``minute_reports.json.gz``
  - ``learners.jsonl.gz`` (one JSON line per learner)
  - ``process_logs.tar.gz`` (last 2,000 lines of EVERY process log)
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


def sample_etcd_prefix_counts(etcd_endpoints: Sequence[str], etcd_bin: Path) -> dict[str, Any]:
    """Count all keys in etcd grouped by structural prefix BEFORE stopping etcd."""
    etcdctl = etcd_bin.with_name("etcdctl")
    if not etcdctl.is_file() or not etcd_endpoints:
        return {"total_keys": 0, "by_prefix": {}}
    try:
        out = subprocess.check_output(
            [str(etcdctl), f"--endpoints={etcd_endpoints[0]}", "get", "", "--prefix", "--keys-only"],
            env={**os.environ, "ETCDCTL_API": "3"},
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15.0,
        )
    except Exception as exc:
        return {"total_keys": 0, "by_prefix": {}, "error": str(exc)}

    counts: Counter = Counter()
    total = 0
    for line in out.splitlines():
        k = line.strip()
        if not k:
            continue
        total += 1
        parts = [p for p in k.split("/") if p]
        # Group keys as <domain>/<partition>/<prefix> or first 4 segments (dropping run_id)
        if len(parts) >= 4:
            # Typical key: /mesh/<run_id>/<domain>/<partition>/<kind>/...
            if parts[0] == "mesh" and len(parts) >= 5:
                pfx = f"{parts[2]}/{parts[3]}/{parts[4]}"
            else:
                pfx = "/".join(parts[:3])
        else:
            pfx = "/".join(parts)
        counts[pfx] += 1
    return {
        "total_keys": total,
        "by_prefix": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def evaluate_grant_windows(
    learner_rows: Sequence[Mapping[str, Any]],
    *,
    ramp_s: float,
    elapsed_s: float,
    window_s: float = 60.0,
) -> dict[str, Any]:
    """For every full 60 s window after the join ramp, measure the fraction of
    learners live throughout that window who completed at least 1 grant in it."""
    start = float(ramp_s)
    end = float(elapsed_s)
    windows: list[dict[str, Any]] = []
    if end <= start + 10.0:
        # Run shorter than ramp + 10s: inspect the single post-ramp span
        spans = [(start, end)] if end > start else [(0.0, max(1.0, end))]
    else:
        spans = []
        t = start
        while t + window_s <= end + 1e-6:
            spans.append((t, t + window_s))
            t += window_s
        if not spans:
            spans.append((start, end))

    all_pass = True
    min_pct = 100.0
    for w_start, w_end in spans:
        live_count = 0
        completed_count = 0
        for row in learner_rows:
            intervals = row.get("live_intervals_s") or []
            # Consider a learner "live in this window" if it was live for at least 75% of the window
            live_overlap = 0.0
            for iv in intervals:
                if len(iv) >= 2:
                    lo = max(w_start, float(iv[0]))
                    hi = min(w_end, float(iv[1]))
                    if hi > lo:
                        live_overlap += hi - lo
            if live_overlap >= 0.75 * (w_end - w_start):
                live_count += 1
                comp_times = row.get("grant_completion_times_s") or []
                if any(w_start <= float(ct) <= w_end for ct in comp_times):
                    completed_count += 1
        pct = (100.0 * completed_count / live_count) if live_count > 0 else 0.0
        ok = live_count > 0 and pct >= 95.0
        if not ok:
            all_pass = False
        min_pct = min(min_pct, pct)
        windows.append({
            "window_start_s": round(w_start, 2),
            "window_end_s": round(w_end, 2),
            "live_learners": live_count,
            "learners_completed_grant": completed_count,
            "pct_completed_grant": round(pct, 2),
            "passed_95pct": ok,
        })
    return {
        "ramp_s": round(start, 2),
        "window_s": float(window_s),
        "windows": windows,
        "min_pct_completed": round(min_pct if windows else 0.0, 2),
        "all_windows_passed_95pct": bool(windows) and all_pass,
    }


_LOG_ERR_RE = re.compile(
    r"Traceback \(most recent call last\)|OSError: \[Errno 28\]|\b(CRITICAL|FATAL|AssertionError|NameError|AttributeError|TypeError|UnboundLocalError)\b"
)
_LOG_ERROR_LINE_RE = re.compile(r"\bERROR\b")
# Expected, accounted-for fault-injection refusal lines (not syncer crashes)
_EXPECTED_NOISE_SUBSTRS = (
    "malformed_offer",
    "stale_offer",
    "wrong_digest",
    "bad_auth",
    "BADMAGIC",
    "CORRUPT!",
    "refused malformed",
    "g.issue local returned REFUSED_",
    "g.issue forward returned REFUSED_",
    "g.complete returned REFUSED_",
)


def scan_process_logs(log_dir: Path, *, max_samples: int = 30) -> dict[str, Any]:
    """Scan all process logs for tracebacks and unexplained ERROR lines.

    Syncer ``ALARM late_alarm:`` lines (operator pacing alarms when straggler or
    grant-throttled learners miss 10 consecutive fragment versions) are counted
    explicitly in ``late_alarms`` rather than masked or confused with crashes.
    """
    total_tracebacks = 0
    total_error_lines = 0
    total_late_alarms = 0
    per_file: dict[str, dict[str, int]] = {}
    samples: list[dict[str, str]] = []
    if not log_dir.is_dir():
        return {"total_tracebacks": 0, "total_error_lines": 0, "late_alarms": 0, "per_file": {}, "samples": []}

    for lp in sorted(log_dir.glob("*.log")):
        tb = 0
        errs = 0
        lates = 0
        try:
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if any(s in line for s in _EXPECTED_NOISE_SUBSTRS):
                        continue
                    if "ALARM late_alarm:" in line:
                        lates += 1
                        continue
                    if _LOG_ERR_RE.search(line):
                        tb += 1
                        if len(samples) < max_samples:
                            samples.append({"file": lp.name, "kind": "fatal_or_traceback", "line": line.strip()[:240]})
                    elif _LOG_ERROR_LINE_RE.search(line):
                        errs += 1
                        if len(samples) < max_samples:
                            samples.append({"file": lp.name, "kind": "error", "line": line.strip()[:240]})
        except Exception:
            pass
        if tb or errs or lates:
            per_file[lp.name] = {"tracebacks": tb, "error_lines": errs, "late_alarms": lates}
        total_tracebacks += tb
        total_error_lines += errs
        total_late_alarms += lates

    return {
        "total_tracebacks": total_tracebacks,
        "total_error_lines": total_error_lines,
        "late_alarms": total_late_alarms,
        "per_file": per_file,
        "samples": samples,
    }


def evaluate_pass_criteria(report: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate every Item 3 / Item 4 pass criterion from the report."""
    cfg = report.get("config") or {}
    oracle = report.get("oracle") or {}
    agg = report.get("learner_aggregate") or {}
    owners = report.get("owners") or {}
    gw = report.get("grant_window_coverage") or {}
    hp = (report.get("head_publish") or {}).get("head_publish_ms") or {}
    env_audit = report.get("env_audit") or {}
    log_scan = report.get("log_error_scan") or {}
    exit_codes = report.get("worker_exit_codes") or {}
    procs = report.get("processes") or {}

    bad_workers = {k: v for k, v in exit_codes.items() if v not in (0, None)}
    dead_syncers = [
        k for k, v in procs.items()
        if v.get("role") in ("etcd", "relay", "trunk_home", "corpus", "corpus_replica", "validator_signer", "admission_gateway", "sidecar")
        and not v.get("alive", False)
    ]

    hp_p50 = float(hp.get("p50", 0.0))
    hp_max = float(hp.get("max", 0.0))
    hp_count = int(hp.get("count", 0))

    c_oracle = (
        bool(oracle.get("exact", False))
        and int(oracle.get("updates_checked", 0)) > 0
        and int(oracle.get("fault_offers_accepted", 0)) == 0
    )
    c_all_frags = (
        int(oracle.get("fragments_total", 0)) == int(cfg.get("fragments", 24))
        and len(oracle.get("fragments_zero_version") or []) == 0
    )
    c_grants_95 = bool(gw.get("all_windows_passed_95pct", False))
    c_corpus_verified = (
        int(agg.get("corpus_blocks_verified", 0)) > 0
        and int(agg.get("corpus_blocks_verified", 0)) == int(agg.get("corpus_blocks_fetched", 0))
        and int((agg.get("refusals_by_status") or {}).get("canon:tls_pin_mismatch", 0)) == 0
    )
    c_expert_owners = (
        int(owners.get("evidence_received", 0)) > 0
        and int(owners.get("folds_performed", 0)) > 0
        and int(owners.get("states_published", 0)) > 0
        and int((agg.get("refusals_by_status") or {}).get("evl_verify:ValueError", 0)) == 0
    )
    c_head_sla = (hp_count > 0) and (hp_p50 < 2000.0 and hp_max < 10000.0)
    c_no_overrides = not bool(env_audit.get("sealed_overrides_present", True))
    c_tls_all = (
        bool(env_audit.get("grpc_tls_enabled", False))
        and bool(env_audit.get("canon_tls_enabled", False))
        and bool(env_audit.get("admission_tls_enabled", False))
    )
    c_zero_errors = (
        not bad_workers
        and not dead_syncers
        and int(log_scan.get("total_tracebacks", 0)) == 0
        and int(log_scan.get("total_error_lines", 0)) == 0
        and int(agg.get("error_count", 0)) == 0
        and int(owners.get("error_count", 0)) == 0
    )

    checks = {
        "oracle_exact": c_oracle,
        "all_24_fragments_advancing": c_all_frags,
        "grants_95pct_every_60s_window": c_grants_95,
        "corpus_verified_tls_bound": c_corpus_verified,
        "expert_owners_folded": c_expert_owners,
        "head_publish_p50_lt_2s_max_lt_10s": c_head_sla,
        "zero_sealed_overrides": c_no_overrides,
        "tls_enabled_all_channels": c_tls_all,
        "zero_unexplained_errors": c_zero_errors,
    }
    failed = [k for k, v in checks.items() if not v]
    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
        "bad_workers": bad_workers,
        "dead_syncers": dead_syncers,
    }


def _tail_lines(path: Path, max_lines: int = 2000) -> bytes:
    from collections import deque

    dq: deque[str] = deque(maxlen=max_lines)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                dq.append(line)
    except Exception as exc:
        dq.append(f"<error reading {path.name}: {exc}>\n")
    return "".join(dq).encode("utf-8", errors="replace")


def write_evidence_bundle(
    *,
    bundle_dir: Path,
    work_dir: Path,
    report: Mapping[str, Any],
    report_md: str,
    minute_reports: Sequence[Mapping[str, Any]],
    learner_rows: Sequence[Mapping[str, Any]],
    etcd_prefix_counts: Mapping[str, Any],
    env_audit: Mapping[str, Any],
    pass_criteria: Mapping[str, Any],
    grant_profile_raw: Mapping[str, Any] | None = None,
    tail_lines: int = 2000,
) -> dict[str, Any]:
    """Write a compact (< 20 MB), self-contained evidence bundle ready to commit."""
    bdir = Path(bundle_dir).resolve()
    bdir.mkdir(parents=True, exist_ok=True)

    (bdir / "report_final.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (bdir / "REPORT.md").write_text(report_md, encoding="utf-8")
    (bdir / "pass_criteria.json").write_text(json.dumps(pass_criteria, indent=2), encoding="utf-8")
    (bdir / "env_audit.json").write_text(json.dumps(env_audit, indent=2), encoding="utf-8")
    (bdir / "etcd_prefix_counts.json").write_text(json.dumps(etcd_prefix_counts, indent=2), encoding="utf-8")

    with gzip.open(bdir / "minute_reports.json.gz", "wt", encoding="utf-8", compresslevel=6) as gz:
        json.dump(list(minute_reports), gz)

    with gzip.open(bdir / "learners.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as gz:
        for row in learner_rows:
            gz.write(json.dumps(row, sort_keys=True) + "\n")

    if grant_profile_raw is not None:
        with gzip.open(bdir / "grant_profile_raw.json.gz", "wt", encoding="utf-8", compresslevel=6) as gz:
            json.dump(grant_profile_raw, gz)

    # Archive last 2,000 lines of every process log under work_dir/logs/
    log_dir = Path(work_dir) / "logs"
    logs_tar = bdir / "process_logs.tar.gz"
    log_count = 0
    with tarfile.open(logs_tar, "w:gz", compresslevel=6) as tf:
        if log_dir.is_dir():
            for lp in sorted(log_dir.glob("*.log")):
                data = _tail_lines(lp, max_lines=tail_lines)
                ti = tarfile.TarInfo(name=lp.name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                log_count += 1

    total_bytes = sum(p.stat().st_size for p in bdir.iterdir() if p.is_file())
    return {
        "bundle_dir": str(bdir),
        "log_files_archived": log_count,
        "total_bytes": total_bytes,
    }
