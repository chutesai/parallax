"""AT-31 budget table for the scale simulator.

B7.4 rows that name a number are sealed. OPEN-Q2 rows (sustained control
transactions, the 60s burst, and lease KeepAlive) have no sealed limit: they
are recorded and compared informally. A row with no limit is UNSEALED. A
sealed row with no measurement is FAIL. The 64 KiB sampled-transfer row is
UNAVAILABLE: Stage 1 has no sized-sample RPC (B4.7, B7.1).
"""
from __future__ import annotations

# 100 Mbit/s = 100_000_000 bits/s / 8.
RELAY_BYTES_PER_S = 12_500_000
PROBE_BYTES_PER_S = 1_048_576  # 1 MiB/s
VALUE_MAX_BYTES = 262144
VALUE_P99_BYTES = 32768
LEASE_LIMIT = 3000
WATCH_LIMIT = 128
SELECTION_MAX_MEAN = 1.5
FD_PER_TRAINER = 16
RSS_PER_TRAINER = 4 * 1024 * 1024
FD_PER_RELAY = 4096
RSS_PER_RELAY = 1024 * 1024 * 1024

# op is the comparison the measured value must satisfy against limit.
AT31_BUDGETS = [
    {"metric": "control_write_txn_per_s", "op": "<=", "limit": None, "proposed": "100 sustained", "todo": "OPEN-Q2 committed etcd revision rate; not a sealed pass (B7.4)"},
    {"metric": "control_write_txn_per_s_burst_60s", "op": "<=", "limit": None, "proposed": "300", "todo": "OPEN-Q2 60s burst of committed revisions; not a sealed pass (B7.4)"},
    {"metric": "etcd_revision_per_s", "op": "<=", "limit": None, "todo": "same series as control_write_txn_per_s; the 100/300 rows are that field"},
    {"metric": "lease_keepalive_per_s", "op": "<=", "limit": None, "proposed": "150", "todo": "OPEN-Q2; not a sealed pass (B7.4)"},
    {"metric": "lease_watch_load", "op": "<=", "limit": LEASE_LIMIT, "proposed": "3000", "todo": "B7.4 etcd lease gauge"},
    {"metric": "watchers", "op": "<=", "limit": WATCH_LIMIT, "proposed": "128", "todo": "B7.4 etcd watcher gauge"},
    {"metric": "value_bytes_max", "op": "<=", "limit": VALUE_MAX_BYTES, "proposed": "262144", "todo": "B7.4 etcd value max"},
    {"metric": "value_bytes_p99", "op": "<=", "limit": VALUE_P99_BYTES, "proposed": "32768", "todo": "B7.4 etcd value p99"},
    {"metric": "relay_egress_bytes_per_s", "op": "<=", "limit": RELAY_BYTES_PER_S, "proposed": "100 Mbit/s per relay", "todo": "B7.4 relay egress rate, hottest relay, 60s"},
    {"metric": "relay_ingress_bytes_per_s", "op": "<=", "limit": RELAY_BYTES_PER_S, "proposed": "100 Mbit/s per relay", "todo": "B7.4 relay ingress rate, hottest relay, 60s"},
    {"metric": "selection_gini", "op": "<=", "limit": None, "todo": "no sealed numeric limit in B7.4"},
    {"metric": "selection_max_min", "op": "<=", "limit": None, "todo": "recorded; the sealed ratio is selection_max_mean"},
    {"metric": "selection_max_mean", "op": "<=", "limit": SELECTION_MAX_MEAN, "proposed": "1.5", "todo": "B7.4 attachment max <= 1.5 x mean"},
    {"metric": "probe_traffic_bytes_per_s", "op": "<=", "limit": PROBE_BYTES_PER_S, "proposed": "1 MiB/s", "todo": "B7.4 aggregate probe rate of honest RTT bytes"},
    {"metric": "probe_sampled_transfer_bytes", "op": "<=", "limit": None, "unavailable": True, "proposed": "64 KiB", "todo": "B7.3 64 KiB sample is not DynProbe.Probe; no sized-sample RPC in Stage 1"},
    {"metric": "fd_per_simulated_node", "op": "<=", "limit": FD_PER_TRAINER, "proposed": "16", "todo": "B7.4 fds per simulated trainer"},
    {"metric": "rss_bytes_per_simulated_node", "op": "<=", "limit": RSS_PER_TRAINER, "proposed": "4 MiB", "todo": "B7.4 RSS per simulated trainer"},
    {"metric": "fd_per_relay", "op": "<=", "limit": FD_PER_RELAY, "proposed": "4096", "todo": "B7.4 fds per relay process"},
    {"metric": "rss_bytes_per_relay", "op": "<=", "limit": RSS_PER_RELAY, "proposed": "1 GiB", "todo": "B7.4 RSS per relay process"},
    {"metric": "join_latency_p50_s", "op": "<=", "limit": None, "todo": "no sealed limit in B7.4"},
    {"metric": "join_latency_p95_s", "op": "<=", "limit": None, "todo": "no sealed limit in B7.4"},
    {"metric": "join_latency_p99_s", "op": "<=", "limit": None, "todo": "no sealed limit in B7.4"},
    {"metric": "heartbeat_success_rate", "op": ">=", "limit": None, "todo": "exit floor in the simulator, not a sealed B7.4 row"},
    {"metric": "attempt_failure_rate", "op": "<=", "limit": None, "todo": "C-RC2-31 mandatory REPORTED attempt failures; per-window rows have no floor"},
    {"metric": "logical_heartbeat_success_rate", "op": ">=", "limit": None, "todo": "C-RC2-31 aggregate diagnostic; qualification requires >=99.5% in EVERY logical window"},
]


def _compare(value, op: str, limit) -> bool:
    if op == "<=":
        return value <= limit
    if op == ">=":
        return value >= limit
    if op == "<":
        return value < limit
    if op == ">":
        return value > limit
    if op == "==":
        return value == limit
    raise ValueError(f"unknown budget op {op}")


def failing_budgets(rows: list | None) -> list[dict]:
    """Sealed rows that missed their limit or had no measurement.

    UNSEALED and UNAVAILABLE are not failures. ``classify_exit`` returns 2
    when this list is non-empty.
    """
    return [row for row in (rows or []) if row.get("status") == "FAIL"]


def check_budgets(metrics: dict, table: list | None = None) -> list[dict]:
    """Mark each row PASS, FAIL, UNSEALED, or UNAVAILABLE.

    No limit, and not marked unavailable: UNSEALED.
    Marked unavailable with no limit (the 64 KiB sample): UNAVAILABLE.
    Marked unavailable on a row that has a limit: FAIL. The value is null
    either way, so a stale number cannot look measured.
    A limit with no measured value: FAIL. A limit the value misses: FAIL.
    """
    rows = []
    for item in list(table if table is not None else AT31_BUDGETS):
        value = (metrics or {}).get(item["metric"])
        limit = item.get("limit")
        if item.get("unavailable"):
            # A limit means the row is sealed. Missing data on a sealed row
            # is FAIL even when the caller also set unavailable.
            if limit is not None:
                status = "FAIL"
            else:
                status = "UNAVAILABLE"
            value = None
        elif limit is None:
            status = "UNSEALED"
        elif value is None:
            status = "FAIL"
        else:
            status = "PASS" if _compare(value, item.get("op", "<="), limit) else "FAIL"
        rows.append({
            "metric": item["metric"],
            "op": item.get("op", "<="),
            "limit": limit,
            "todo": item.get("todo", ""),
            "proposed": item.get("proposed"),
            "value": value,
            "status": status,
        })
    return rows
