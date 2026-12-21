"""EVL consumer transport: keep-alive blob connections, RTT-aware
concurrency, adaptive page sizing and download-capacity telemetry.

b129 / start035 RCA (part B, F-B2): learners 200-300 ms from their EVL relay
paid ~80 s per EVL page against 0.4 s on 25 ms boxes. Every blob GET went
through ``urllib``'s opener, which sends ``Connection: close``: each item
paid TCP connect + request + slow-start, several RTTs, on one of only 4-8
workers. Capacity (2.7-5.3 items/s) sat at or under the fleet's publish rate
(~5.7 items/s), so those consumers never reached ``root_match`` and never
finished genesis hydration.

This module holds the transport pieces, stdlib only:

* :class:`KeepAlivePool` -- persistent ``http.client`` connections per
  ``(scheme, host, port)``, shared by every fetch worker and reused across
  pages, one SSL context per pool. Redirects are never followed; a reused
  connection that the server closed while idle is retried ONCE on a fresh
  connection (not counted as a fetch attempt).
* :func:`littles_law_workers` -- fetch concurrency from the measured
  per-item latency (Little's law: in-flight = rate x latency), so a 300 ms
  link runs enough parallel requests to fill its bandwidth-delay product.
* :class:`EvlCapacityMonitor` -- measured page throughput drives the
  requested page size (``max_bytes``) and the stream deadline (no fixed
  192 MiB / 120 s all-or-nothing page); a page lost to its deadline halves
  the next request. It also derives the fleet publish rate from the relay's
  ``relay_lsn`` header and the consumer's install capacity, exports
  ``evl_capacity_ratio`` and raises ``EVL_DOWNLOAD_CAPACITY_ALARM`` when a
  box cannot keep up.

No rate caps anywhere (user rule): every knob here adds throughput; the
opt-in ``MESH_EVL_MAX_MBPS`` pacing target in ``client.py`` is unchanged
and off by default.
"""
from __future__ import annotations

import collections
import http.client
import math
import os
import ssl
import threading
import time
import urllib.request
from typing import Callable
from urllib.parse import urlsplit

__all__ = [
    "KeepAlivePool",
    "littles_law_workers",
    "EvlCapacityMonitor",
    "env_float",
    "env_int",
]


def env_float(name: str, default: float) -> float:
    try:
        raw = os.environ.get(name, "")
        return float(raw) if str(raw).strip() else float(default)
    except ValueError:
        return float(default)


def env_int(name: str, default: int) -> int:
    try:
        raw = os.environ.get(name, "")
        return int(float(raw)) if str(raw).strip() else int(default)
    except ValueError:
        return int(default)


# --------------------------------------------------------------------------
# keep-alive connection pool
# --------------------------------------------------------------------------

# A reused connection the server closed while idle fails on send or on the
# status line; exactly these are retried once on a fresh socket. A timeout
# or a refused fresh connect is a real failure and propagates.
_STALE_ERRORS = (
    ConnectionError,               # reset / aborted / broken pipe / RemoteDisconnected
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
)


class HttpStatusError(OSError):
    """Non-200 answer (403 expired signature, 404, any 3xx redirect)."""

    def __init__(self, status: int, reason: str = "") -> None:
        super().__init__(f"HTTP {status} {reason}".strip())
        self.status = int(status)


class _Lease:
    """One in-flight response on a pooled connection. Exiting returns the
    connection to the pool only when the body was consumed completely and
    the server did not ask to close; anything else closes the socket."""

    def __init__(self, pool: "KeepAlivePool", key, conn, resp) -> None:
        self._pool = pool
        self._key = key
        self._conn = conn
        self.response = resp
        self.headers = resp.headers
        self.status = resp.status

    def read(self, n: int) -> bytes:
        return self.response.read(n)

    def __enter__(self) -> "_Lease":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        resp = self.response
        reusable = (
            exc_type is None
            and resp.isclosed()            # body fully read
            and not resp.will_close        # server keeps the connection
        )
        if reusable:
            self._pool._release(self._key, self._conn)
        else:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass
            self._pool._discard(self._conn)
        return False


class KeepAlivePool:
    """Persistent HTTP/1.1 connections keyed by ``(scheme, host, port)``.

    Thread-safe; a connection is owned by exactly one worker between
    :meth:`open` and the lease's exit. Idle connections older than
    ``idle_s`` are dropped on the next acquire (below nginx's default 75 s
    ``keepalive_timeout``). ``stats()`` counts ``opened`` / ``reused`` /
    ``stale_retries`` for telemetry and tests.
    """

    def __init__(
        self,
        *,
        idle_s: float = 30.0,
        max_idle_per_host: int = 128,
        record: Callable[[str, float], None] | None = None,
        user_agent: str = "mesh-evl",
    ) -> None:
        self.idle_s = float(idle_s)
        self.max_idle_per_host = max(1, int(max_idle_per_host))
        self._record = record
        self._ua = user_agent
        self._lock = threading.Lock()
        self._idle: dict[tuple, list[tuple[object, float]]] = {}
        self._ssl_ctx: ssl.SSLContext | None = None
        self._closed = False
        self._stats = collections.Counter()

    # -- bookkeeping ---------------------------------------------------------
    def _count(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self._stats[name] += value
        if self._record is not None:
            try:
                self._record(f"evl_http_{name}", float(value))
            except Exception:  # noqa: BLE001 - telemetry never fails a fetch
                pass

    def stats(self) -> dict[str, float]:
        with self._lock:
            out = dict(self._stats)
            out["idle"] = float(sum(len(v) for v in self._idle.values()))
        return out

    def _context(self) -> ssl.SSLContext:
        # ONE context per pool: create_default_context() reloads the system
        # certificate store (the 2026-09-05 per-blob opener regression).
        with self._lock:
            if self._ssl_ctx is None:
                from mesh.runtime.backbone import pq_kex
                self._ssl_ctx = pq_kex.apply_to_context(ssl.create_default_context(), what="blob fetch")
            return self._ssl_ctx

    def proxied(self, url: str) -> bool:
        """True when the environment routes ``url`` through an HTTP proxy;
        the caller then keeps the urllib opener path (proxy semantics).
        The proxy table is read once per pool (process environment)."""
        try:
            proxies = getattr(self, "_proxies", None)
            if proxies is None:
                proxies = self._proxies = dict(urllib.request.getproxies())
            parts = urlsplit(url)
            if not proxies.get(parts.scheme):
                return False
            return not urllib.request.proxy_bypass(parts.hostname or "")
        except Exception:  # noqa: BLE001
            return False

    def _new(self, key, timeout: float):
        scheme, host, port = key
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=self._context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        self._count("conn_opened")
        return conn

    def _acquire(self, key, timeout: float):
        now = time.monotonic()
        stale: list = []
        conn = None
        with self._lock:
            idle = self._idle.get(key) or []
            while idle:
                cand, released = idle.pop()          # LIFO: warmest socket
                if now - released <= self.idle_s:
                    conn = cand
                    break
                stale.append(cand)
        for old in stale:
            self._close_quietly(old)
        if conn is None:
            return self._new(key, timeout), False
        self._count("conn_reused")
        return conn, True

    def _release(self, key, conn) -> None:
        with self._lock:
            if not self._closed:
                idle = self._idle.setdefault(key, [])
                if len(idle) < self.max_idle_per_host:
                    idle.append((conn, time.monotonic()))
                    return
        self._close_quietly(conn)

    def _discard(self, conn) -> None:
        self._close_quietly(conn)

    @staticmethod
    def _close_quietly(conn) -> None:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = [c for idle in self._idle.values() for c, _t in idle]
            self._idle.clear()
        for conn in conns:
            self._close_quietly(conn)

    # -- request -------------------------------------------------------------
    def open(self, url: str, *, timeout: float) -> _Lease:
        """GET ``url`` on a pooled connection; returns a lease whose
        ``read`` streams the body. Non-200 raises :class:`HttpStatusError`
        (never follows a redirect)."""
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"unsupported blob url {url[:80]!r}")
        port = parts.port or (443 if scheme == "https" else 80)
        key = (scheme, parts.hostname, int(port))
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        headers = {"User-Agent": self._ua, "Connection": "keep-alive"}
        with self._lock:
            if self._closed:
                raise OSError("EVL http pool closed")
        conn, reused = self._acquire(key, timeout)
        for fresh in (False, True):
            if fresh:
                conn, reused = self._new(key, timeout), False
            try:
                conn.timeout = timeout
                if getattr(conn, "sock", None) is not None:
                    conn.sock.settimeout(timeout)
                conn.request("GET", target, headers=headers)
                resp = conn.getresponse()
            except _STALE_ERRORS:
                self._close_quietly(conn)
                if reused and not fresh:
                    # The relay's nginx closed an idle keep-alive socket:
                    # not a fetch failure, reconnect once.
                    self._count("stale_retries")
                    continue
                raise
            except BaseException:
                self._close_quietly(conn)
                raise
            lease = _Lease(self, key, conn, resp)
            if resp.status != 200:
                # Drain small error bodies so the socket can be reused.
                try:
                    resp.read(65536)
                except Exception:  # noqa: BLE001
                    pass
                lease.__exit__(None, None, None)
                raise HttpStatusError(resp.status, getattr(resp, "reason", ""))
            return lease
        raise OSError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------
# concurrency sizing
# --------------------------------------------------------------------------

def littles_law_workers(
    *,
    remote_items: int,
    item_latency_s: float,
    target_drain_s: float,
    publish_items_per_s: float = 0.0,
    headroom: float = 2.0,
    floor: int = 4,
    cap: int = 64,
) -> int:
    """Fetch workers for one page.

    Little's law: concurrency = throughput x latency. Two throughputs must
    be met: draining this page within ``target_drain_s`` and sustaining
    ``headroom`` x the fleet publish rate. ``item_latency_s`` is the measured
    per-item wall time (request -> verified body), so at a fixed rate a
    300 ms link gets ~10x the workers of a 30 ms one: the bandwidth-delay
    product is filled instead of each worker idling a round trip per item.
    Bounded by ``[floor, cap]`` and never more than the items to fetch.
    """
    n = max(0, int(remote_items))
    if n == 0:
        return 0
    latency = max(1e-3, float(item_latency_s))
    drain = max(0.1, float(target_drain_s))
    need = max(
        n * latency / drain,
        max(0.0, float(publish_items_per_s)) * latency * max(1.0, float(headroom)),
        float(max(1, int(floor))),
    )
    return max(1, min(int(math.ceil(need)), max(1, int(cap)), n))


# --------------------------------------------------------------------------
# throughput / capacity monitor
# --------------------------------------------------------------------------

class EvlCapacityMonitor:
    """Measured EVL consumer throughput and fleet publish rate.

    Thread-safe. Inputs:

    * :meth:`note_item` -- per fetched blob: wall seconds (EWMA latency);
    * :meth:`note_page` -- per SyncExperts page: items, bytes, busy seconds
      (plan stream + fetch + install);
    * :meth:`note_header` -- the relay's ``relay_lsn`` (every publication
      the relay ingests advances it; the fleet publish rate is its slope);
    * :meth:`note_root_match` / :meth:`note_deadline`.

    Outputs: :meth:`page_bytes`, :meth:`deadline_s`, :meth:`item_latency_s`,
    :meth:`publish_rate` and :meth:`evaluate` (capacity ratio + alarm).
    """

    def __init__(
        self,
        *,
        window_s: float = 300.0,
        alarm_ratio: float = 1.2,
        falling_ratio: float = 0.9,
        alarm_after_s: float = 300.0,
        root_match_alarm_s: float = 900.0,
        page_target_s: float = 10.0,
        min_page_bytes: int = 1 << 20,
        initial_latency_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_s = float(window_s)
        self.alarm_ratio = float(alarm_ratio)
        self.falling_ratio = min(float(falling_ratio), float(alarm_ratio))
        self.alarm_after_s = float(alarm_after_s)
        self.root_match_alarm_s = float(root_match_alarm_s)
        self.page_target_s = max(0.5, float(page_target_s))
        self.min_page_bytes = max(64 << 10, int(min_page_bytes))
        self._clock = clock
        self._lock = threading.Lock()
        self._latency = float(initial_latency_s)
        self._latency_n = 0
        self._tput_bps: float | None = None      # bytes/s over busy time
        self._page_scale = 1.0                   # multiplicative decrease
        self._pages: collections.deque = collections.deque()   # (t, items, busy)
        self._lsn: collections.deque = collections.deque()     # (t, lsn)
        self._started = clock()
        self._last_root_match: float | None = None
        self._below_since: float | None = None
        self._alarm = False
        self._alarm_reason = ""
        self._last_alarm_log = 0.0

    # -- inputs --------------------------------------------------------------
    def note_item(self, seconds: float) -> None:
        s = max(0.0, float(seconds))
        with self._lock:
            self._latency_n += 1
            alpha = 0.5 if self._latency_n < 8 else 0.1
            self._latency += alpha * (s - self._latency)

    def note_page(self, *, items: int, nbytes: int, busy_s: float,
                  saturated: bool = True) -> None:
        """``items``: items INSTALLED from the page (not merely served).
        ``saturated``: the page was bandwidth-bound (truncated by the
        relay, or at least half the requested bytes). A small page near
        head is latency-bound and says nothing about the link, so it feeds
        the capacity window but not the throughput estimate."""
        now = self._clock()
        busy = max(1e-3, float(busy_s))
        with self._lock:
            if nbytes > 0 and saturated:
                sample = float(nbytes) / busy
                self._tput_bps = sample if self._tput_bps is None else (
                    0.7 * self._tput_bps + 0.3 * sample
                )
            # Every page counts toward duty; only installs count as capacity.
            self._pages.append((now, max(0, int(items)), busy))
            if items > 0:
                # A page that completed inside its target grows the next
                # request back (x1.5 per page after a deadline halving).
                if busy <= self.page_target_s:
                    self._page_scale = min(1.0, self._page_scale * 1.5)
            self._trim(now)

    def note_header(self, relay_lsn: int) -> None:
        now = self._clock()
        lsn = int(relay_lsn or 0)
        if lsn <= 0:
            return
        with self._lock:
            if self._lsn and lsn < self._lsn[-1][1]:
                # A different relay (re-home) or a relay restart: its log
                # sequence is not comparable; start the slope again.
                self._lsn.clear()
            self._lsn.append((now, lsn))
            self._trim(now)

    def reset_publish_baseline(self) -> None:
        with self._lock:
            self._lsn.clear()

    def note_root_match(self) -> None:
        with self._lock:
            self._last_root_match = self._clock()

    def note_deadline(self) -> None:
        """A page stream died on its deadline: halve the next request."""
        with self._lock:
            self._page_scale = max(1.0 / 64.0, self._page_scale * 0.5)

    def _trim(self, now: float) -> None:
        horizon = now - self.window_s
        while self._pages and self._pages[0][0] < horizon:
            self._pages.popleft()
        # keep one LSN sample older than the horizon as the slope anchor
        while len(self._lsn) > 2 and self._lsn[1][0] < horizon:
            self._lsn.popleft()

    # -- outputs -------------------------------------------------------------
    def item_latency_s(self) -> float:
        with self._lock:
            return self._latency

    def throughput_bps(self) -> float | None:
        with self._lock:
            return self._tput_bps

    def publish_rate(self) -> float:
        with self._lock:
            return self._publish_rate_locked()

    def _publish_rate_locked(self) -> float:
        if len(self._lsn) < 2:
            return 0.0
        (t0, l0), (t1, l1) = self._lsn[0], self._lsn[-1]
        if self._clock() - t1 > self.window_s:
            # No relay header for a whole window (outage): the old slope is
            # not evidence about today's publish rate (Review r3 P2).
            return 0.0
        if t1 - t0 < 1.0:
            return 0.0
        return max(0.0, (l1 - l0) / (t1 - t0))

    def page_bytes(self, configured_max: int) -> int:
        """Bytes to request for the next page: what the measured link moves
        in ``page_target_s`` (x2 headroom), scaled down after deadline
        losses, never above the operator's configured ceiling."""
        cap = max(1, int(configured_max or (192 << 20)))   # operator ceiling wins
        floor = min(self.min_page_bytes, cap)
        with self._lock:
            tput = self._tput_bps
            scale = self._page_scale
        if tput is None:
            want = min(cap, 32 << 20)            # relay page default until measured
        else:
            want = int(tput * self.page_target_s * 2.0)
        want = int(want * scale)
        return max(floor, min(cap, want))

    def deadline_s(self, page_bytes: int, *, floor_s: float, ceiling_s: float,
                   rtt_s: float = 0.0) -> float:
        """Stream deadline for a page of ``page_bytes``: the configured floor
        (relay planning budget + slack) extended to 3x the time the measured
        link needs for the page, so a slow link gets a longer deadline for a
        smaller page instead of a guaranteed timeout."""
        with self._lock:
            tput = self._tput_bps
        need = 0.0
        if tput and tput > 0:
            need = 3.0 * float(page_bytes) / tput
        need += 8.0 * max(0.0, float(rtt_s))
        return max(float(floor_s), min(float(ceiling_s), float(floor_s) + need))

    def evaluate(self) -> dict:
        """Capacity snapshot + alarm state machine. ``transition`` is
        ``"raise"`` / ``"clear"`` / ``"repeat"`` (periodic reminder while
        alarmed, every ``alarm_after_s``) or ``""``."""
        now = self._clock()
        with self._lock:
            self._trim(now)
            items = sum(p[1] for p in self._pages)
            busy = sum(p[2] for p in self._pages)
            span = max(1e-3, min(self.window_s, now - self._started))
            # Achieved rate: INSTALLED items over wall time (sync waits and
            # failed fetches included) -- what the box really sustains.
            # ``peak`` (per busy second) is what the pipe could do.
            capacity = items / span
            peak = items / busy if busy > 0 else 0.0
            publish = self._publish_rate_locked()
            if publish > 0:
                ratio = capacity / publish
            else:
                ratio = float("inf")
            duty = min(1.0, busy / span)
            ref = self._last_root_match if self._last_root_match is not None else self._started
            root_age = now - ref
            # A consumer that reached the relay root recently is keeping up
            # whatever its page-rate estimate says (small pages near head
            # are dominated by fixed per-sync overhead).
            # A consumer that installs as fast as the fleet publishes is at
            # ratio ~1 with idle time to spare; that is not a capacity
            # problem (Review r2 P1). Insufficient capacity needs evidence:
            # the sync thread is saturated (busy >= half the time) while
            # under the ratio, or it installs well under the publish rate.
            # Busy-time capacity (``peak``) must ALSO be short of the
            # headroom target: a half-busy consumer that could do 10/s
            # against 6/s published is fine (Review r7 P2).
            # Falling behind (installs < ``falling_ratio`` x publications
            # with no root match) alarms whatever the duty or busy-time
            # capacity says -- an idle-but-behind consumer is still behind
            # (Review r9 P2).
            below = (
                publish > 0 and ratio < self.alarm_ratio
                and root_age >= min(self.alarm_after_s, 120.0)
                and (ratio < self.falling_ratio
                     or (duty >= 0.5 and peak < self.alarm_ratio * publish))
            )
            if below:
                if self._below_since is None:
                    self._below_since = now
            else:
                self._below_since = None
            reason = ""
            if self._below_since is not None and now - self._below_since >= self.alarm_after_s:
                reason = "capacity_below_publish_rate"
            elif (root_age >= self.root_match_alarm_s and duty >= 0.8
                  and publish > 0 and ratio < self.alarm_ratio
                  and peak < self.alarm_ratio * publish):
                # A long hydration that installs faster than the fleet
                # publishes is converging; only a saturated consumer that
                # is not outrunning the publish rate is stuck (Review r4 P2).
                reason = "no_root_match_while_saturated"
            transition = ""
            if reason and not self._alarm:
                transition = "raise"
                self._last_alarm_log = now
            elif reason and now - self._last_alarm_log >= self.alarm_after_s:
                transition = "repeat"
                self._last_alarm_log = now
            elif not reason and self._alarm:
                transition = "clear"
            self._alarm = bool(reason)
            self._alarm_reason = reason
            return {
                "capacity_items_per_s": capacity,
                "peak_items_per_s": peak,
                "publish_items_per_s": publish,
                "capacity_ratio": ratio,
                "duty": duty,
                "root_match_age_s": root_age,
                "header_age_s": (now - self._lsn[-1][0]) if self._lsn else now - self._started,
                "item_latency_s": self._latency,
                "throughput_bps": self._tput_bps or 0.0,
                "alarm": self._alarm,
                "reason": reason,
                "transition": transition,
            }
