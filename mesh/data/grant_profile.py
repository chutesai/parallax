"""Opt-in grants hot-path profiler (active ONLY when MESH_GRANT_PROFILE=1).

Zero behavior change and near-zero overhead when disabled (default).
Records per-stage timing distributions (queue wait, forwarding, pre-reads,
control-store reads/txns, CAS retries, signature/session verification,
entitlement resolution, index digest, allocation, evidence, reclaim, maintenance)
and periodically emits structured ``GRANT_PROFILE_JSON`` log lines.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import os
import threading
import time
from typing import Any

log = logging.getLogger(__name__)


def is_enabled() -> bool:
    raw = os.environ.get("MESH_GRANT_PROFILE", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


ENABLED: bool = is_enabled()


def _percentiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "sum_ms": 0.0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    s = sorted(vals)
    n = len(s)
    tot = sum(s)
    p50 = s[min(n - 1, int(0.50 * (n - 1)))]
    p95 = s[min(n - 1, int(0.95 * (n - 1)))]
    return {
        "n": n,
        "sum_ms": round(tot, 2),
        "avg_ms": round(tot / n, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(s[-1], 3),
    }


class _GrantProfiler:
    """Thread-safe bounded reservoir profiler for grants authority + relay handlers."""

    def __init__(self, *, max_samples: int = 4096, emit_interval_s: float = 5.0):
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self._emit_interval_s = emit_interval_s
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._total_counts: Counter[str] = Counter()
        self._total_sum_ms: defaultdict[str, float] = defaultdict(float)
        self._counters: Counter[str] = Counter()
        self._started_at = time.monotonic()
        self._last_emit = self._started_at

    def observe(self, metric: str, ms: float) -> None:
        if not ENABLED:
            return
        now = time.monotonic()
        emit_doc: dict[str, Any] | None = None
        with self._lock:
            self._total_counts[metric] += 1
            self._total_sum_ms[metric] += ms
            buf = self._samples[metric]
            if len(buf) < self._max_samples:
                buf.append(ms)
            else:
                idx = self._total_counts[metric] % self._max_samples
                buf[idx] = ms
            if now - self._last_emit >= self._emit_interval_s:
                self._last_emit = now
                emit_doc = self._snapshot_locked(now)
        if emit_doc is not None:
            log.warning("GRANT_PROFILE_JSON %s", json.dumps(emit_doc, sort_keys=True))

    def inc(self, counter: str, n: int = 1) -> None:
        if not ENABLED:
            return
        with self._lock:
            self._counters[counter] += n

    def _snapshot_locked(self, now: float) -> dict[str, Any]:
        metrics = {}
        for k, vals in self._samples.items():
            st = _percentiles(vals)
            st["total_n"] = int(self._total_counts[k])
            st["total_sum_ms"] = round(self._total_sum_ms[k], 2)
            metrics[k] = st
        return {
            "pid": os.getpid(),
            "elapsed_s": round(now - self._started_at, 2),
            "metrics": metrics,
            "counters": dict(self._counters),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(time.monotonic())

    def flush(self) -> None:
        if not ENABLED:
            return
        doc = self.snapshot()
        log.warning("GRANT_PROFILE_JSON %s", json.dumps(doc, sort_keys=True))


PROFILER = _GrantProfiler()


class ProfilingStoreProxy:
    """Transparent EtcdControlStore wrapper active ONLY when MESH_GRANT_PROFILE=1.

    Attributes store RPC latencies and CAS success/failure counts to the current
    grant operation context (issue / complete / reclaim / maintain / other).
    """

    def __init__(self, inner: Any):
        self._inner = inner
        self._op_ctx = threading.local()

    def set_op(self, name: str | None) -> str | None:
        prev = getattr(self._op_ctx, "op", None)
        self._op_ctx.op = name
        return prev

    def _prefix(self) -> str:
        return getattr(self._op_ctx, "op", None) or "other"

    def get(self, key: str, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return self._inner.get(key, *args, **kwargs)
        finally:
            dt = (time.monotonic() - t0) * 1000.0
            PROFILER.observe(f"{self._prefix()}.store_get_ms", dt)

    def get_many(self, keys, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return self._inner.get_many(keys, *args, **kwargs)
        finally:
            dt = (time.monotonic() - t0) * 1000.0
            PROFILER.observe(f"{self._prefix()}.store_get_many_ms", dt)

    def range_prefix(self, prefix: str, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return self._inner.range_prefix(prefix, *args, **kwargs)
        finally:
            dt = (time.monotonic() - t0) * 1000.0
            if "/replay/archive/" in prefix:
                PROFILER.observe(f"{self._prefix()}.store_archive_scan_ms", dt)
            else:
                PROFILER.observe(f"{self._prefix()}.store_range_prefix_ms", dt)

    def txn(self, compares, success, *args, **kwargs):
        t0 = time.monotonic()
        pfx = self._prefix()
        try:
            res = self._inner.txn(compares, success, *args, **kwargs)
            dt = (time.monotonic() - t0) * 1000.0
            PROFILER.observe(f"{pfx}.store_txn_ms", dt)
            if getattr(res, "succeeded", False):
                PROFILER.inc(f"{pfx}.store_txn_ok")
            else:
                PROFILER.inc(f"{pfx}.store_txn_cas_fail")
            return res
        except Exception:
            dt = (time.monotonic() - t0) * 1000.0
            PROFILER.observe(f"{pfx}.store_txn_err_ms", dt)
            PROFILER.inc(f"{pfx}.store_txn_err")
            raise

    def __getattr__(self, name: str):
        return getattr(self._inner, name)
