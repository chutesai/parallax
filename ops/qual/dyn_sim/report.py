"""Wave 0 simulator report: report.json and summary.md.

Percentiles and Gini are pure. The stub leaves several AT-31 counters
unmeasured; the summary says so instead of inventing a zero.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def heartbeat_key(row):
    """Trainer identity includes incarnation; its signed sequence may reset."""
    return row['trainer'], row.get('incarnation', 0), row['sequence']


def logical_heartbeats(attempts, completions=()):
    """C-RC2-31: group by (trainer index, signed heartbeat sequence).

    The key is scoped to one invocation. Trainer identity is (index, incarnation)
    because adopting a new incarnation resets the signed sequence. The FIRST
    call's budget is binding;
    elapsed_s is measured on the worker's monotonic clock from that call's
    start, even if the same signed sequence is attempted again at a later tick.
    Non-retryable refusals terminate the walk. Completion records also expose
    calls with no eligible candidate. No attempt is removed or reclassified.
    """
    from mesh.wire.status import DynStatus as D
    success = {int(D.OK), int(D.IDEMPOTENT_REPLAY)}
    retryable = {int(D.RELAY_BUSY), int(D.RETRY_NOT_LEADER),
                 int(D.RETRY_UNAVAILABLE), int(D.REFUSED_DEADLINE)}
    grouped, ended = defaultdict(list), {}
    for row in attempts:
        grouped[heartbeat_key(row)].append(row)
    for row in completions:
        key = heartbeat_key(row)
        grouped[key]  # includes a logical call that made zero RPC attempts
        ended.setdefault(key, row)
    result = []
    for (trainer, incarnation, sequence), rows in sorted(grouped.items()):
        terminal = ended.get((trainer, incarnation, sequence), {})
        first = rows[0] if rows else terminal
        budget = first.get('budget_s')
        ok, reason = False, 'all candidates refused or lost'
        if budget is None or budget <= 0:
            reason = 'missing original budget'
        else:
            for row in rows[:terminal.get('attempt_count', len(rows))]:
                elapsed = row.get('elapsed_s')
                if elapsed is None or elapsed < 0:
                    reason = 'missing original budget timing'
                    break
                if elapsed > budget:
                    reason = 'original budget expired'
                    break
                if row['kind'] == 'reply' and row['status'] in success:
                    ok, reason = True, 'success within original budget'
                    break
                if row['kind'] == 'reply' and row['status'] not in retryable:
                    reason = 'non-retryable refusal'
                    break
            else:
                if terminal.get('elapsed_s', 0) >= budget:
                    reason = 'original budget expired'
                elif terminal.get('outcome') == 'stop':
                    reason = 'workload-stop cancellation (unfinished)'
        result.append(dict(trainer=trainer, incarnation=incarnation, sequence=sequence, budget_s=budget,
                           ok=ok, reason=reason, attempts=len(rows),
                           censored=reason == 'workload-stop cancellation (unfinished)'))
    return result


def read_heartbeat_log(run):
    """Read compact S-r13 observations; r12 failure-only logs stay distinct."""
    attempts, completions, legacy = [], [], []
    for path in sorted(Path(run).glob('manifest-*.log')):
        for line in path.read_text().splitlines():
            if not line.startswith('{'):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            row['worker_log'] = path.name
            if row.get('event') == 'S-r13-attempt':
                attempts.append(row)
            elif row.get('event') == 'S-r13-logical':
                completions.append(row)
            elif row.get('event') == 'S-r12-heartbeat':
                legacy.append(row)
    return attempts, completions, legacy


def heartbeat_accounting(run, samples, workers, final_ok, final_fail):
    """Replay logged groups; validate every cumulative worker snapshot.

    Snapshots, never event wall times, own window boundaries. Each worker's
    logical ordinal proves its snapshot is a prefix of the completed groups.
    Missing success logs in r12 are an evidence gap, never assumed successes.
    """
    attempts, completions, legacy = read_heartbeat_log(run)
    if legacy:
        return dict(logical_heartbeats_ok=None, logical_heartbeats_fail=None,
            logical_heartbeat_success_rate=None,
            attempt_failure_rate=final_fail/(final_ok+final_fail) if final_ok+final_fail else None,
            logical_accounting_complete=False,
            logical_accounting_errors=['r12 retained failure-only logs: successful reply timing and logical completions unavailable'],
            logical_failures=[], logical_censored=[])
    reduced = logical_heartbeats(attempts, completions)
    errors = []
    if len(attempts) != final_ok + final_fail:
        errors.append('attempt log does not reconcile to final attempt counters')
    successes = sum(r['kind'] == 'reply' and r['status'] in (0, 33) for r in attempts)
    if successes != final_ok:
        errors.append('successful attempt log does not reconcile')
    terminal_keys = {heartbeat_key(r) for r in completions}
    if any(heartbeat_key(r) not in terminal_keys for r in reduced):
        errors.append('logical group missing terminal observation')
    by_key = {heartbeat_key(r): r for r in reduced}
    ok = fail = 0
    for worker in range(workers):
        name = f'manifest-{worker}.log'
        rows = [r for r in completions if r['worker_log'] == name]
        prefixes = [(0, 0)]
        for row in rows:
            result = by_key[heartbeat_key(row)]
            good, bad = prefixes[-1]
            if not result['censored']:
                good += int(result['ok'])
                bad += int(not result['ok'])
                prefixes.append((good, bad))
            if (result['ok'], result['reason'], good+bad) != (row['ok'], row['reason'], row['ordinal']):
                errors.append(f'worker {worker} logical completion differs from attempt reduction')
        ok += prefixes[-1][0]
        fail += prefixes[-1][1]
        docs = [s[3]['worker_progress'][worker] for s in samples
                if len(s[3].get('worker_progress', [])) == workers and s[3]['worker_progress'][worker] is not None]
        path = Path(run) / f'worker-{worker}.json'
        if path.exists():
            docs.append(json.loads(path.read_text()))
        else:
            errors.append(f'worker {worker} final report missing')
        for doc in docs:
            good, bad = doc.get('logical_heartbeats_ok'), doc.get('logical_heartbeats_fail')
            if good is None or bad is None or good+bad >= len(prefixes) or prefixes[good+bad] != (good, bad):
                errors.append(f'worker {worker} snapshot is not a prefix of logged logical outcomes')
    return dict(logical_heartbeats_ok=ok, logical_heartbeats_fail=fail,
        logical_heartbeat_success_rate=ok/(ok+fail) if ok+fail else None,
        attempt_failure_rate=final_fail/(final_ok+final_fail) if final_ok+final_fail else None,
        logical_accounting_complete=not errors,
        logical_accounting_errors=sorted(set(errors)),
        logical_failures=[r for r in reduced if not r['ok'] and not r['censored']],
        logical_censored=[r for r in reduced if r['censored']])


def heartbeat_windows(samples, *, workers, final_ok, final_fail, counter_prefix='heartbeats'):
    """C-RC2-28: r9 snapshot deltas, including startup and shutdown attempts.

    [DECISION] A window is the delta between complete validated worker
    snapshots, about 10s apart. Missing snapshots remain inside that interval.
    Empty intervals are unjudged; negative deltas fail closed. The suffix uses
    final worker counters so an exited worker cannot hide its last failures.
    """
    origin = samples[0][0] if samples else 0
    previous = (0., 0, 0)
    windows = []

    def append(now, ok, fail, kind):
        nonlocal previous
        good, bad = ok - previous[1], fail - previous[2]
        valid = good >= 0 and bad >= 0 and now >= previous[0]
        total = good + bad
        rate = good / total if valid and total else None
        windows.append(dict(start_s=previous[0], end_s=now, ok=good, fail=bad,
                            rate=rate, kind=kind,
                            **{"pass": (rate >= .995 if rate is not None else None) if valid else False}))
        previous = now, ok, fail

    for sample in samples:
        extra = sample[3]
        docs = extra.get("worker_progress", [])
        if len(docs) != workers or any(doc is None for doc in docs):
            continue
        append(extra.get("resource_unix", sample[0]) - origin,
               sum(doc[counter_prefix + "_ok"] for doc in docs),
               sum(doc[counter_prefix + "_fail"] for doc in docs),
               "snapshot delta" if windows else "startup prefix")
    end = samples[-1][3].get("resource_unix", samples[-1][0]) - origin if samples else 0
    append(end, final_ok, final_fail, "shutdown suffix")
    return windows


def qualification(report, samples, offered):
    """Independent S C-RC2-28 verdict; legacy CLI exit is a separate field.

    Initial Join outcomes, not supersessions, must finish inside the existing
    worker deadline max(50s, duration-start_delay); no traffic deadline changes.
    The sealed admission value is observed on every relay via diagnostics.
    """
    attempt_windows = heartbeat_windows(samples, workers=report["workers"],
        final_ok=report["heartbeats_ok"], final_fail=report["heartbeats_fail"])
    attempt_windows = [{**{k: v for k, v in w.items() if k != 'pass'},
        'attempt_failure_rate': w['fail'] / (w['ok'] + w['fail']) if w['ok'] + w['fail'] > 0 else None,
        'status': 'UNSEALED'} for w in attempt_windows]
    logical = 'logical_heartbeats_ok' in report
    windows = heartbeat_windows(samples, workers=report["workers"],
        final_ok=report['logical_heartbeats_ok'] if logical else report['heartbeats_ok'],
        final_fail=report['logical_heartbeats_fail'] if logical else report['heartbeats_fail'],
        counter_prefix='logical_heartbeats' if logical else 'heartbeats')
    if report.get('backend') == 'real' and not logical:
        # Retained r12 counters prove delivery, but cannot prove when successful
        # standby replies arrived or distinguish terminal logical failures.
        windows = [dict(start_s=w['start_s'], end_s=w['end_s'], kind=w['kind'],
            ok=None, fail=None, rate=None, **{'pass': None},
            recorded_deliveries=w['ok'],
            evidence_gap='successful reply timing and logical terminal outcomes not retained')
            for w in windows]
    delays = {str(item["index"]): float(item["start_delay"]) for item in offered}
    starts = sorted(delays.values())
    rate = ((len(starts) - 1) / (starts[-1] - starts[0])
            if len(starts) > 1 and starts[-1] > starts[0] else None)
    admitted = 0
    for index, rows in report.get("join_outcomes", {}).items():
        if not rows or index not in delays:
            continue
        row = rows[0]
        span = row.get("finished_unix", float("inf")) - row.get("started_unix", 0)
        if row.get("result") in (0, 33) and 0 <= span <= max(50., report["duration_s"] - delays[index]):
            admitted += 1
    bounds = {addr: set() for addr in report["relays"]}
    for sample in samples:
        for addr, row in sample[3].get("relay_counters", {}).items():
            if addr in bounds and row is not None:
                bounds[addr].add(row.get("admission_slots"))
    observed = {addr: sorted(values, key=str) for addr, values in bounds.items()}
    restart = report.get("relay_restart") or {}
    judged = [w for w in windows if w["rate"] is not None]
    origin = samples[0][0] if samples else 0
    down = restart.get("down_started_unix")
    back = restart.get("back_unix")
    fault_windows = [i for i, w in enumerate(windows)
                     if down is not None and back is not None and w["rate"] is not None
                     and w["start_s"] < back - origin and w["end_s"] > down - origin]
    checks = {
        "logical_accounting_complete": report.get('logical_accounting_complete', report.get('backend') != 'real'),
        "500_trainers": report["trainers"] == 500 and len(delays) == 500,
        "475_within_deadline": admitted >= 475 and report["join_ok"] >= 475,
        "20_per_s_offered": rate is not None and rate >= 20,
        "every_heartbeat_window": bool(judged) and all(w["pass"] is not False for w in windows),
        "restart_injected": bool(restart) and restart.get("old_pid") != restart.get("new_pid"),
        "restart_covered": bool(fault_windows) and any(w["end_s"] >= back - origin for w in judged),
        "admission_bound_16": bool(bounds) and all(values == {16} for values in bounds.values()),
        "sealed_budgets": not report.get("budget_failures"),
        "run_complete": not any(report.get(k) for k in
            ("startup_error", "interrupted_by", "worker_pids_alive", "fleet_pids_alive", "errors")),
    }
    return dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks,
                offered_joins_per_s=rate, joined_within_deadline=admitted,
                admission_bounds=observed, heartbeat_windows=windows,
                heartbeat_accounting='logical' if logical else 'legacy (logical evidence unavailable)',
                attempt_windows=attempt_windows,
                restart_window_indices=fault_windows,
                heartbeat_windows_below_threshold=sum(w["pass"] is False for w in windows),
                minimum_heartbeat_window=min((w["rate"] for w in judged), default=None))


def percentile(values, pct: float):
    """Linear percentile. ``pct`` is 0..100. Empty input returns None."""
    if not values:
        return None
    xs = sorted(float(item) for item in values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (float(pct) / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def gini(values) -> float:
    """Gini coefficient of a population. Equal values, including all zeros, are 0."""
    xs = sorted(float(item) for item in values)
    if not xs:
        return 0.0
    total = sum(xs)
    if total <= 0:
        return 0.0
    n = len(xs)
    weighted = sum((index + 1) * value for index, value in enumerate(xs))
    return (2.0 * weighted) / (n * total) - (n + 1) / n


def max_min_ratio(values):
    xs = [float(item) for item in values]
    if not xs:
        return None
    lo, hi = min(xs), max(xs)
    if lo <= 0:
        return None if hi > 0 else 1.0
    return hi / lo


def max_mean_ratio(values):
    """max(attached) / mean(attached). None when the mean is not positive."""
    xs = [float(item) for item in values]
    if not xs:
        return None
    mean = sum(xs) / len(xs)
    if mean <= 0:
        return None
    return max(xs) / mean


def _measurement_note(report: dict) -> str:
    if report.get("stub") is False:
        compare = report.get("budget_compare") or {}
        txn = compare.get("control_write_txn_per_s") or {}
        keep = compare.get("lease_keepalive_per_s") or {}
        return (
            "Stage 1 measured committed control writes/s "
            f"{txn.get('value')} (etcd cluster revision; read-only transactions do not count) "
            f"against the unsealed OPEN-Q2 reference {txn.get('reference', 100)}. "
            f"KV Txn RPC attempts, including reads, are {report.get('kv_txn_attempts_per_s')} "
            "and are not compared to that reference. "
            f"Replicated MVCC activity is {report.get('mvcc_txn_activity_per_s')} and is not the control rate. "
            "Lease KeepAlive/s "
            f"{keep.get('value')} is against the unsealed OPEN-Q2 reference {keep.get('reference', 150)}. "
            "UNSEALED budget rows are not failures. A sealed row with a missing measurement is FAIL. "
            "An unavailable measurement on a row that has a limit is FAIL."
        )
    return (
        "On a stub run shorter than 60s the sealed 60s rows are null and FAIL. "
        "Rows with no limit stay UNSEALED. The 64 KiB sample stays UNAVAILABLE. "
        "A real run fills the gauges the stub cannot see."
    )


def write_report(out, report: dict) -> Path:
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "report.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (target / "summary.md").write_text(_summary(report))
    return path


def _summary(report: dict) -> str:
    budgets = report.get("budgets") or []
    counts = {}
    for row in budgets:
        counts[row.get("status", "?")] = counts.get(row.get("status", "?"), 0) + 1
    real = report.get("stub") is False
    title = "# dyn scale sim (Stage 1 real protocol)" if real else "# dyn soak scale sim (Wave 0 stub)"
    lines = [
        title,
        "",
        f"- Trainers: {report.get('trainers')} across {report.get('workers')} workers",
        f"- Duration: {report.get('duration_s')}s",
        f"- Joined: {report.get('join_ok')} ({report.get('joins_per_s')} joins/s over the join span)",
        f"- Join latency p50/p95/p99 s: {report.get('join_latency_p50_s')} / "
        f"{report.get('join_latency_p95_s')} / {report.get('join_latency_p99_s')}",
        f"- Attempt success: {report.get('heartbeat_success_rate')} "
        f"(ok {report.get('heartbeats_ok')} / fail {report.get('heartbeats_fail')}; "
        f"delivered {report.get('heartbeats_delivered')})",
        f"- Logical heartbeat success: {report.get('logical_heartbeat_success_rate')} "
        f"(ok {report.get('logical_heartbeats_ok')} / fail {report.get('logical_heartbeats_fail')})",
        f"- Refusals by op: {report.get('refusals')}",
        f"- Error histogram: {report.get('errors')}",
        f"- Trainers per relay (attached at end): {report.get('trainers_per_relay')}",
        f"- Joins per relay (cumulative): {report.get('joins_per_relay')}",
        f"- Failovers / rejoins: {report.get('failovers')} / {report.get('rejoins')}",
        f"- NOT_MEMBER join/heartbeat: {report.get('not_member_join')} / {report.get('not_member_heartbeat')} "
        f"(heartbeat stall p50/p99/max s {report.get('not_member_stall_p50_s')} / "
        f"{report.get('not_member_stall_p99_s')} / {report.get('not_member_stall_max_s')}; "
        f"stall >= 0.8 * session_ttl {report.get('session_ttl_s')}s: {report.get('not_member_stall_ge_ttl')})",
        f"- Connects probe/session: {report.get('probe_connects')} / {report.get('session_connects')}",
        f"- Run nonce: {report.get('run_nonce')}",
        f"- Selection: {report.get('selection')} "
        f"(Gini / max-min {report.get('selection_gini')} / {report.get('selection_max_min')})",
        f"- Relay stat deltas: {report.get('relay_stats')}",
        f"- Control write txn/s (committed revision): {report.get('control_write_txn_per_s')} "
        f"(source {report.get('control_write_txn_source')}; "
        f"burst-60s {report.get('control_write_txn_per_s_burst_60s')}; reference 100 sustained / 300 burst)",
        f"- KV Txn attempts/s (diagnostic, reads included, not a control-budget row): "
        f"{report.get('kv_txn_attempts_per_s')} "
        f"(burst-60s {report.get('kv_txn_attempts_per_s_burst_60s')}; "
        f"source {report.get('kv_txn_attempts_source')})",
        f"- MVCC activity/s: {report.get('mvcc_txn_activity_per_s')}",
        f"- Lease KeepAlive/s: {report.get('lease_keepalive_per_s')} (reference 150)",
        f"- etcd revision/s: {report.get('etcd_revision_per_s')}",
        f"- Recovery / churn adopted: {report.get('recovery_ok')} / {report.get('churn_ok')}",
        f"- fd and RSS bytes per simulated node: {report.get('fd_per_simulated_node')} / "
        f"{report.get('rss_bytes_per_simulated_node')}",
        f"- Synthetic payload bytes: {report.get('synthetic_payload_bytes')} "
        "(recorded only; the stub does not send AT-35 payloads)",
        f"- Budgets: {counts} (UNSEALED is not a failure)",
        f"- Exit: {report.get('exit_code')}. {report.get('exit_rule')}",
        f"- C-RC2-28 qualification (500-trainer case): {report.get('c_rc2_28')}",
        "",
        _measurement_note(report),
        "",
        "Exit status: 0 when this report was written, joined trainers are at least "
        "95% of the requested trainers, heartbeat success is at least 0.95, and "
        "no sealed budget row is FAIL. Exit 2 when a floor is missed or a sealed "
        "measurement is missing or over its limit. SIGINT and SIGTERM still write "
        "this report and then use those same codes. UNSEALED budget rows are not "
        "failures. UNAVAILABLE rows are not failures. An unavailable measurement "
        "on a row that has a limit is FAIL.",
        "",
    ]
    return "\n".join(lines)
