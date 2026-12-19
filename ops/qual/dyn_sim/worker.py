"""Wave 0 simulated-trainer worker.

One process runs many trainers as asyncio tasks. Each trainer keeps one
``AsyncStubClient`` per relay it talks to. There is no thread per trainer.
The protocol is the stub NDJSON join/heartbeat/leave. Stage 1 keeps this
shape and swaps the client for the real participant protocol.

A trainer matches stub_trainer and plan §2.2 / CONTRACTS Part B B5:

- At join it probes the signed relay set with ``hello`` on a worker-wide
  probe connection (one per relay, not one per trainer). The primary is the
  highest B5 score. Weights are down/up/rtt/loss/load = 35/15/25/15/10.
  The stub fills RTT from the hello and the advertised load ratio from the
  hello record's ``load`` / ``capacity``, or from the relay status document
  when that document publishes both. Unmeasured down/up/loss tie. RTT spans
  of 50 ms or less tie, and a small score jitter spreads those equal links.
- Each trainer keeps one session connection and reuses it. A refusal backs
  off on that same connection. The socket is closed only when the trainer
  switches relays, drops a relay it is no longer using, or shuts down.
- ``OVERLOADED`` on join follows the relay's suggestions and does not retry
  that relay before ``retry_after_s``. ``CONTROL_UNAVAILABLE`` and transport
  errors back off with jitter from 100 ms to 2 s.
- Timeouts, ``CONTROL_UNAVAILABLE``, and ``OVERLOADED`` on heartbeat are
  retried. After three consecutive failures the trainer fails over to a
  standby (probed with ``hello``) and keeps the same ``(pid, inc)``.
- Only ``NOT_MEMBER``, ``STALE_INCARNATION``, and ``STALE_SEQUENCE`` after one
  resync (advance the sequence and retry once) start a new incarnation. A
  timed-out resync keeps that attempted sequence so a lost reply is not sent
  again. Failover tries each hello-reachable standby, highest score first.

``synthetic_payload_bytes`` is stored and not put on the wire (AT-35).

The worker exits when its parent dies, and on SIGTERM/SIGINT it stops every
trainer task and writes its result JSON before exiting.
"""
from __future__ import annotations

import argparse
import asyncio
import errno
import json
import os
import random
import signal
import shutil
import subprocess
import time
from pathlib import Path

from ops.qual.dyn_soak.keys import (
    HEAD_DOMAIN,
    POP_DOMAIN,
    load_key,
    public_hex,
    sign,
    verify,
    verify_chain,
)
from ops.qual.dyn_soak.stub_protocol import (
    AsyncStubClient,
    CONTROL_UNAVAILABLE,
    NOT_MEMBER,
    OVERLOADED,
    STALE_INCARNATION,
    STALE_SEQUENCE,
    split_addr,
)

# Membership replies that mean this (pid, inc) is no longer current.
_REJOIN_CODES = frozenset((NOT_MEMBER, STALE_INCARNATION))
_BACKOFF_FLOOR_S = 0.1
_BACKOFF_CAP_S = 2.0
_FAILOVER_AFTER = 3
# CONTRACTS Part B B5.1.1. Norms are integer millionths. Higher score is better.
_SCORE_SCALE = 1_000_000
# Loopback hellos differ by microseconds. Min-max on that span is a full RTT
# gap and every trainer piles onto one socket. Spans inside this window tie.
_RTT_TIE_US = 50_000
# Shuffles an exact tie. Smaller than the load weight (100_000 score units),
# so a real load or RTT gap still wins.
_SCORE_JITTER = 10_000
# B5.5.2: load_ppm above this is past the refusal threshold.
_LOAD_REFUSAL_PPM = 800_000
# These errno values mean the host is out of sockets or ephemeral ports.
# Retrying immediately only burns the rest. Back off at the cap.
_PORT_ERRNOS = frozenset((errno.EADDRNOTAVAIL, errno.EMFILE, errno.ENFILE))


class Stopped(Exception):
    """The worker was asked to shut down mid-call."""


def churn_delay_s(fraction: float, rng=None):
    """Seconds until this trainer leaves or vanishes. ``fraction`` is per hour.

    Zero or negative disables churn. The draw is exponential with mean
    ``3600 / fraction`` seconds.
    """
    if fraction is None or float(fraction) <= 0:
        return None
    rng = rng or random
    return float(rng.expovariate(float(fraction) / 3600.0))


def backoff_delay_s(attempt: int, rng=None) -> float:
    """Jittered delay. Attempt 0 is 50-100 ms; the cap doubles up to 2 s.

    The draw is uniform between half and all of ``min(2 s, 100 ms * 2**attempt)``.
    Join ``CONTROL_UNAVAILABLE`` and heartbeat retries both use this.
    """
    rng = rng or random
    # Cap the shift before the power. 2**1024 cannot be a float, and the
    # delay has already reached the 2 s ceiling by attempt 5.
    shift = min(5, max(0, int(attempt)))
    cap = min(_BACKOFF_CAP_S, _BACKOFF_FLOOR_S * (2 ** shift))
    return float(rng.uniform(cap * 0.5, cap))


def error_key(exc) -> str:
    """Histogram key. ``OSError`` keeps errno and strerror so the cause is visible."""
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}:{exc.errno}:{exc.strerror or ''}"
    return type(exc).__name__


def _port_exhausted(exc) -> bool:
    return isinstance(exc, OSError) and exc.errno in _PORT_ERRNOS


def transport_backoff_s(exc, attempt: int, rng=None) -> float:
    """Refusal and transport delay. Port exhaustion waits the full 2 s cap."""
    if _port_exhausted(exc):
        return _BACKOFF_CAP_S
    return backoff_delay_s(attempt, rng)


async def _hold_exhaustion(stop, exc) -> bool:
    """Pause while the host is out of sockets. False means the worker is stopping.

    Callers that share a probe socket invoke this while holding that socket's
    lock, so the next waiter does not reconnect in the same instant.
    """
    if not _port_exhausted(exc):
        return True
    return await _pause(stop, _BACKOFF_CAP_S)


def _ratio_from(source, *, require_both: bool) -> float | None:
    """``load / capacity`` from a hello body or a status document. None if absent."""
    if not isinstance(source, dict):
        return None
    body = source.get("body") if isinstance(source.get("body"), dict) else source
    has_load = "load" in body
    has_capacity = "capacity" in body
    if require_both and not (has_load and has_capacity):
        return None
    if not has_load and not has_capacity:
        return None
    try:
        load = float(body.get("load") or 0)
    except (TypeError, ValueError):
        return None
    if not has_capacity:
        # RelayHealth load_ppm is 0..1_000_000 when no slot capacity is published.
        if load > 1.0:
            return max(0.0, min(1.0, load / _SCORE_SCALE))
        return max(0.0, min(1.0, load))
    try:
        capacity = float(body.get("capacity") or 0)
    except (TypeError, ValueError):
        return None
    if capacity <= 0:
        return 1.0 if load > 0 else 0.0
    return max(0.0, min(1.0, load / capacity))


def advertised_load_ratio(record, status=None) -> float:
    """Advertised attachment fraction in ``[0, 1]``.

    A relay status document that publishes numeric ``load`` and ``capacity``
    wins. The stub's signed hello record otherwise supplies both; today that
    record keeps ``load`` at 0 until the relay refreshes it.
    """
    status_ratio = _ratio_from(status, require_both=True)
    if status_ratio is not None:
        return status_ratio
    record_ratio = _ratio_from(record, require_both=False)
    if record_ratio is not None:
        return record_ratio
    return 0.0


def _as_measurement(item) -> dict | None:
    """One candidate: ``(addr, rtt)``, ``(addr, rtt, load)``, or a dict."""
    if isinstance(item, dict):
        addr = item.get("addr")
        rtt = item.get("rtt")
        raw_load = item.get("load", 0.0)
        extras = item
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        addr, rtt = item[0], item[1]
        raw_load = item[2] if len(item) >= 3 else 0.0
        extras = {}
    else:
        return None
    if addr is None or rtt is None:
        return None
    try:
        delay = float(rtt)
    except (TypeError, ValueError):
        return None
    if delay < 0 or delay == float("inf"):
        return None
    try:
        load = 0.0 if raw_load is None else float(raw_load)
    except (TypeError, ValueError):
        load = 0.0
    row = {"addr": str(addr), "rtt": delay, "load": max(0.0, min(1.0, load))}
    for name in ("down", "up", "loss"):
        if isinstance(extras, dict) and extras.get(name) is not None:
            try:
                row[name] = float(extras[name])
            except (TypeError, ValueError):
                pass
    return row


def _norm_ints(values: list[int], higher_better: bool, tie_span: int = 0) -> list[int]:
    """B5.1.1 integer norm on ``0..1_000_000``. A span inside ``tie_span`` is a tie."""
    lo = min(values)
    hi = max(values)
    if hi == lo or (tie_span > 0 and hi - lo <= tie_span):
        return [_SCORE_SCALE] * len(values)
    span = hi - lo
    if higher_better:
        return [(value - lo) * _SCORE_SCALE // span for value in values]
    return [(hi - value) * _SCORE_SCALE // span for value in values]


def _metric_norm(rows: list[dict], name: str, higher_better: bool) -> list[int]:
    """Norm one optional metric. A missing sample ties the whole set (max = min)."""
    if any(name not in row for row in rows):
        return [_SCORE_SCALE] * len(rows)
    values = [int(round(float(row[name]) * 1000.0)) for row in rows]
    return _norm_ints(values, higher_better, 0)


def candidate_scores(measurements, rng=None, jitter: bool = False) -> list[dict]:
    """B5.1.1 scores. Unmeasured down/up/loss tie, so the stub ranks on RTT and load.

    ``jitter`` adds ``randrange(0, _SCORE_JITTER)`` so equal links do not all
    pick the same address. The jitter is smaller than one full load-weight gap.
    """
    rows = []
    for item in measurements:
        row = _as_measurement(item)
        if row is not None:
            rows.append(row)
    if not rows:
        return []
    rtt_us = [int(round(row["rtt"] * 1_000_000.0)) for row in rows]
    load_ppm = [int(round(row["load"] * _SCORE_SCALE)) for row in rows]
    n_rtt = _norm_ints(rtt_us, False, _RTT_TIE_US)
    n_load = _norm_ints(load_ppm, False, 0)
    n_down = _metric_norm(rows, "down", True)
    n_up = _metric_norm(rows, "up", True)
    n_loss = _metric_norm(rows, "loss", False)
    scored = []
    for index, row in enumerate(rows):
        base = (
            35 * n_down[index]
            + 15 * n_up[index]
            + 25 * n_rtt[index]
            + 15 * n_loss[index]
            + 10 * n_load[index]
        ) // 100
        extra = int(rng.randrange(0, _SCORE_JITTER)) if jitter and rng is not None else 0
        scored.append({
            **row,
            "score": base + extra,
            "base_score": base,
            "load_ppm": load_ppm[index],
        })
    return scored


def select_primary(measurements, rng) -> str | None:
    """Highest B5 score under the load refusal threshold.

    Equal links (RTT span ≤ 50 ms and the same advertised load) differ only by
    jitter, so they share trainers. A candidate above ``load_ppm`` 800_000 is
    skipped while any other candidate is under that line.
    """
    scored = candidate_scores(measurements, rng, jitter=True)
    if not scored:
        return None
    under = [row for row in scored if row["load_ppm"] <= _LOAD_REFUSAL_PPM]
    pool = under or scored
    best = max(row["score"] for row in pool)
    tied = [row for row in pool if row["score"] == best]
    rng.shuffle(tied)
    return tied[0]["addr"]


def select_standbys(measurements, primary: str, limit: int = 2) -> list[str]:
    """Up to ``limit`` other relays, highest base score first (no jitter)."""
    scored = [row for row in candidate_scores(measurements, jitter=False) if row["addr"] != primary]
    scored.sort(key=lambda row: (-row["base_score"], row["rtt"], row["addr"]))
    return [row["addr"] for row in scored[:limit]]


def parent_gone(parent: int) -> bool:
    """True once ``parent`` has exited, including while it is an unreaped zombie.

    ``kill(pid, 0)`` still succeeds for a zombie. The worker is reparented as
    soon as its parent exits, so a changed ppid is what actually means gone.
    A reused pid fails the same check because this process was reparented.
    """
    parent = int(parent)
    if parent <= 0 or parent == os.getpid():
        return False
    if os.getppid() != parent:
        return True
    try:
        os.kill(parent, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def fd_count() -> int:
    try:
        return len(os.listdir("/dev/fd"))
    except OSError:
        return 0


def rss_bytes(pid: int | None = None) -> int:
    pid = os.getpid() if pid is None else int(pid)
    ps_path = shutil.which("ps")
    if ps_path is None:
        return 0
    try:
        # [DECISION] Absolute executable + close_fds=False lets CPython use
        # posix_spawn on this host, avoiding gRPC's live-process fork hooks.
        # Resource observation has its own bound, never an RPC/TTL extension.
        raw = subprocess.check_output([ps_path, "-o", "rss=", "-p", str(pid)],
            text=True, stderr=subprocess.DEVNULL, close_fds=False, timeout=2)
        return int(raw.split()[0]) * 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def _hist(stats, exc) -> None:
    name = error_key(exc)
    stats["errors"][name] = stats["errors"].get(name, 0) + 1


def _hist_name(stats, name: str) -> None:
    stats["errors"][name] = stats["errors"].get(name, 0) + 1


def _refusal(stats, op: str, code) -> None:
    bucket = stats["refusals"].setdefault(op, {})
    key = str(code or "UNKNOWN")
    bucket[key] = bucket.get(key, 0) + 1


def _note_join(stats, addr: str) -> None:
    stats["joins_per_relay"][addr] = stats["joins_per_relay"].get(addr, 0) + 1


async def _pause(stop: asyncio.Event, seconds: float) -> bool:
    """Sleep up to ``seconds``. Return False when ``stop`` is set."""
    if stop.is_set():
        return False
    if seconds <= 0:
        return True
    try:
        await asyncio.wait_for(stop.wait(), seconds)
    except asyncio.TimeoutError:
        return True
    return False


async def _call(client, stop: asyncio.Event, op: str, **fields):
    """One RPC. Raises ``Stopped`` when the worker is shutting down."""
    if stop.is_set():
        raise Stopped()
    task = asyncio.create_task(client.call(op, **fields))
    waiter = asyncio.create_task(stop.wait())
    try:
        done, _pending = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        waiter.cancel()
        raise
    if task in done:
        waiter.cancel()
        try:
            await waiter
        except (asyncio.CancelledError, Exception):
            pass
        return task.result()
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass
    await client.close()
    raise Stopped()


class _CountedClient(AsyncStubClient):
    """One reused socket. Counts a connect each time the previous one is gone."""

    def __init__(self, host, port, timeout, bump):
        super().__init__(host, port, timeout)
        self._bump = bump

    async def call(self, op, **fields):
        if self._writer is None:
            self._bump()
        return await super().call(op, **fields)


class _Pool:
    """Clients keyed by relay address. ``get`` returns the same object every time.

    A refusal does not close the socket: ``AsyncStubClient.call`` only drops it
    when the RPC itself raises. The next call then reconnects, and that
    reconnect is counted.
    """

    def __init__(self, timeout: float, stats=None, kind: str = "session", status_by_addr=None):
        self.timeout = timeout
        self.clients: dict[str, AsyncStubClient] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.stats = stats
        self.kind = kind
        self.status_by_addr = dict(status_by_addr or {})
        self._status_cache: dict[str, tuple[float, dict | None]] = {}

    def _bump(self) -> None:
        if self.stats is None:
            return
        key = f"{self.kind}_connects"
        self.stats[key] = int(self.stats.get(key) or 0) + 1

    def lock_for(self, addr: str) -> asyncio.Lock:
        lock = self.locks.get(addr)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[addr] = lock
        return lock

    def get(self, addr: str) -> AsyncStubClient:
        client = self.clients.get(addr)
        if client is None:
            host, port = split_addr(addr)
            client = _CountedClient(host, port, self.timeout, self._bump)
            self.clients[addr] = client
        return client

    def status_for(self, addr: str):
        """Cached relay status document, or None when this pool has no path."""
        path = self.status_by_addr.get(addr)
        if not path:
            return None
        now = time.monotonic()
        cached = self._status_cache.get(addr)
        if cached is not None and now - cached[0] < 1.0:
            return cached[1]
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            data = None
        self._status_cache[addr] = (now, data)
        return data

    async def retain(self, addr: str) -> None:
        """Close every socket except ``addr``. Steady state is one connection."""
        for other in list(self.clients):
            if other != addr:
                await self.clients.pop(other).close()

    async def close(self) -> None:
        clients = list(self.clients.values())
        self.clients.clear()
        for client in clients:
            await client.close()


def _records(reply, anchors, now: float) -> list[dict]:
    head = verify(reply["head"], HEAD_DOMAIN)
    verify_chain(reply["head"], reply["role_cert"], reply["operator_cert"], anchors["root_pub"], role="head", now=now)
    found = []
    for signed in head["relay_set"]:
        bundle = reply["certificates"][signed["signer"]]
        record = verify_chain(
            signed, bundle["role_cert"], bundle["operator_cert"], anchors["root_pub"], role="relay", now=now,
        )
        addrs = record.get("public_addrs") or []
        if addrs:
            found.append({
                "addr": addrs[0],
                "peer_id": record.get("peer_id"),
                "load": int(record.get("load") or 0),
                "capacity": int(record.get("capacity") or 0),
            })
    return found


def _pop(key, pub: str, nonce: int, token: dict) -> dict:
    return sign(key, POP_DOMAIN, {
        "node_pub": pub,
        "launch_nonce": nonce,
        "token_id": token["body"]["token_id"],
    })


async def _hello_rtt(pool: _Pool, addr: str, stop, stats, anchors, peer_id, refusal_op: str):
    """Probe ``addr`` with hello.

    Returns ``{"rtt", "load"}`` or None when the relay is down. The timer
    starts after this pool's per-address lock, so a shared probe connection
    does not count another trainer's queue as RTT. A refusal leaves the
    socket up; only a transport error closes it (inside the stub client).
    """
    client = pool.get(addr)
    lock = pool.lock_for(addr) if hasattr(pool, "lock_for") else None

    async def once():
        started = time.monotonic()
        try:
            hello = await _call(client, stop, "hello")
        except Stopped:
            raise
        except (OSError, asyncio.TimeoutError, ValueError) as exc:
            _hist(stats, exc)
            if not await _hold_exhaustion(stop, exc):
                raise Stopped()
            return None
        delay = time.monotonic() - started
        if not hello.get("ok"):
            _refusal(stats, refusal_op, hello.get("code") or "HELLO")
            return None
        try:
            record = verify_chain(
                hello["record"], hello["role_cert"], hello["operator_cert"],
                anchors["root_pub"], role="relay", now=time.time(),
            )
        except ValueError as exc:
            _hist(stats, exc)
            return None
        if peer_id and record.get("peer_id") != peer_id:
            _hist_name(stats, "WRONG_PEER_ID")
            return None
        status = pool.status_for(addr) if hasattr(pool, "status_for") else None
        return {"rtt": delay, "load": advertised_load_ratio(record, status)}

    if lock is None:
        return await once()
    async with lock:
        return await once()


async def _discover(pool, bootstrap: str, stop, stats, anchors, refusal_op: str):
    """Return signed relay records from ``bootstrap``, or None to retry.

    Holds the probe lock for the whole hello + relay_set so a timed hello on
    the same socket does not include this trainer's wait.
    """
    client = pool.get(bootstrap)
    lock = pool.lock_for(bootstrap) if hasattr(pool, "lock_for") else None

    async def once():
        try:
            hello = await _call(client, stop, "hello")
        except Stopped:
            raise
        except (OSError, asyncio.TimeoutError, ValueError) as exc:
            _hist(stats, exc)
            if not await _hold_exhaustion(stop, exc):
                raise Stopped()
            return None
        if not hello.get("ok"):
            _refusal(stats, refusal_op, hello.get("code") or "HELLO")
            return None
        try:
            reply = await _call(client, stop, "relay_set")
        except Stopped:
            raise
        except (OSError, asyncio.TimeoutError, ValueError) as exc:
            _hist(stats, exc)
            if not await _hold_exhaustion(stop, exc):
                raise Stopped()
            return None
        if not reply.get("ok"):
            _refusal(stats, refusal_op, reply.get("code") or "RELAY_SET")
            return None
        try:
            records = _records(reply, anchors, time.time())
        except ValueError as exc:
            _hist(stats, exc)
            return None
        if not records:
            _hist_name(stats, "empty_relay_set")
            return None
        return records

    if lock is None:
        return await once()
    async with lock:
        return await once()


def _measured_row(addr: str, raw) -> dict | None:
    """Normalize a hello result. A bare float is an RTT with unknown load."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        row = dict(raw)
        row["addr"] = addr
        return _as_measurement(row)
    try:
        return _as_measurement({"addr": addr, "rtt": float(raw), "load": 0.0})
    except (TypeError, ValueError):
        return None


async def _probe(pool, records, stop, stats, anchors, refusal_op: str) -> list[dict]:
    async def one(record):
        try:
            measured = await _hello_rtt(
                pool, record["addr"], stop, stats, anchors, record.get("peer_id"), refusal_op,
            )
        except Stopped:
            return None
        row = _measured_row(record["addr"], measured)
        if row is None:
            return None
        # A parsed hello load of 0 is a real measurement. The relay-set copy
        # can be older and must not replace it.
        return row

    measured = await asyncio.gather(*(one(record) for record in records))
    if stop.is_set():
        raise Stopped()
    return [item for item in measured if item]


def _note_not_member(stats, state, op: str) -> None:
    """Record how long this incarnation has gone without an accepted RPC."""
    key = "not_member_join" if op == "join" else "not_member_heartbeat"
    stats[key] = int(stats.get(key) or 0) + 1
    if op != "heartbeat":
        return
    last = state.get("last_ok") if isinstance(state, dict) else None
    stall = 0.0 if last is None else max(0.0, time.monotonic() - float(last))
    stats["not_member_stall_s"].append(stall)


def _cool_measurements(measured, cooling: dict):
    """Drop relays that are still inside an OVERLOADED retry_after window."""
    now = time.monotonic()
    kept = []
    for item in measured:
        row = item if isinstance(item, dict) else None
        addr = row.get("addr") if row else (item[0] if item else None)
        if addr is not None and cooling.get(addr, 0) > now:
            continue
        kept.append(item)
    return kept


async def _admit(session, probe, item, manifest, stop, stats, rng, nonce_box, anchors) -> dict | None:
    """Join one incarnation. None means the worker is stopping.

    Discovery uses the shared probe pool. The join itself uses this trainer's
    session pool, and a refusal does not close that socket: the same client
    retries after a backoff.
    """
    attempt = 0
    bootstrap = manifest["bootstrap"]
    key = item["key_obj"]
    pub = item["pub"]
    token = item["token_doc"]
    cooling: dict[str, float] = {}
    while not stop.is_set():
        try:
            records = await _discover(probe, bootstrap, stop, stats, anchors, "join")
        except Stopped:
            return None
        if not records:
            if not await _pause(stop, backoff_delay_s(attempt, rng)):
                return None
            attempt += 1
            continue
        try:
            measured = await _probe(probe, records, stop, stats, anchors, "join")
        except Stopped:
            return None
        offered = _cool_measurements(measured, cooling) if measured else []
        if not offered:
            # Probes failed, or every measured relay is still inside retry_after.
            # Do not join a cooling relay early.
            if measured and cooling:
                wait = min(deadline - time.monotonic() for deadline in cooling.values())
                wait = backoff_delay_s(attempt, rng) if wait <= 0 else wait
            else:
                wait = backoff_delay_s(attempt, rng)
            if not await _pause(stop, wait):
                return None
            attempt += 1
            continue
        primary = select_primary(offered, rng)
        if primary is None:
            if not await _pause(stop, backoff_delay_s(attempt, rng)):
                return None
            attempt += 1
            continue
        standbys = select_standbys(measured, primary)
        pending = [primary]
        overloaded = set()
        inner = 0
        joined = None
        while pending and not stop.is_set() and inner < 8:
            addr = pending.pop(0)
            if cooling.get(addr, 0) > time.monotonic():
                continue
            inner += 1
            try:
                reply = await _call(
                    session.get(addr), stop, "join",
                    token=token, node_pub=pub, launch_nonce=nonce_box[0],
                    pop=_pop(key, pub, nonce_box[0], token),
                )
            except Stopped:
                return None
            except (OSError, asyncio.TimeoutError, ValueError) as exc:
                _hist(stats, exc)
                if not await _pause(stop, transport_backoff_s(exc, attempt, rng)):
                    return None
                attempt += 1
                pending.append(addr)
                continue
            if reply.get("ok"):
                joined = {
                    "addr": addr,
                    "pid": reply["pid"],
                    "inc": reply["inc"],
                    "standbys": select_standbys(measured, addr) or [item for item in standbys if item != addr],
                }
                break
            code = reply.get("code") or "JOIN"
            _refusal(stats, "join", code)
            # The reply arrived, so the socket is still the one we'll reuse.
            if code == OVERLOADED:
                overloaded.add(addr)
                try:
                    wait = float(reply.get("retry_after_s") or 1.0)
                except (TypeError, ValueError):
                    wait = 1.0
                cooling[addr] = time.monotonic() + max(0.0, wait)
                suggestions = [item for item in (reply.get("suggestions") or []) if item not in overloaded]
                pending = suggestions + [item for item in pending if item not in overloaded]
                continue
            if code == CONTROL_UNAVAILABLE:
                if not await _pause(stop, backoff_delay_s(attempt, rng)):
                    return None
                attempt += 1
                pending.append(addr)
                continue
            if code in _REJOIN_CODES:
                if code == NOT_MEMBER:
                    _note_not_member(stats, {"last_ok": None}, "join")
                nonce_box[0] = max(time.time_ns(), int(nonce_box[0]) + 1)
                if not await _pause(stop, backoff_delay_s(attempt, rng)):
                    return None
                attempt += 1
                pending.append(addr)
                continue
            # BAD_TOKEN and other hard refusals will not succeed by dialing
            # every other relay in a tight loop. Back off and try once more.
            break
        if joined:
            await session.retain(joined["addr"])
            return joined
        if stop.is_set():
            return None
        if not await _pause(stop, backoff_delay_s(attempt, rng)):
            return None
        attempt += 1
    return None


async def _heartbeat(pool, state, stop, seq: int, progress: int):
    client = pool.get(state["addr"])
    return await _call(
        client, stop, "heartbeat",
        pid=state["pid"], inc=state["inc"], seq=seq, progress=progress,
    )


async def _resync(pool, state, stop, stats, seq: int, progress: int):
    """Advance past one ``STALE_SEQUENCE`` and retry the same incarnation.

    A second ``STALE_SEQUENCE``, or a membership refusal, asks for a rejoin.
    Transport errors stay transient, but the sequence that was sent is kept:
    the relay may have stored it before the reply was lost.
    """
    new_seq = int(seq) + 1
    new_progress = int(progress) + 1
    try:
        reply = await _heartbeat(pool, state, stop, new_seq, new_progress)
    except Stopped:
        return "stop", seq, progress
    except (OSError, asyncio.TimeoutError, ValueError) as exc:
        _hist(stats, exc)
        stats["heartbeats_fail"] += 1
        if not await _hold_exhaustion(stop, exc):
            return "stop", new_seq, new_progress
        return "transient", new_seq, new_progress
    if reply.get("ok"):
        stats["heartbeats_ok"] += 1
        state["last_ok"] = time.monotonic()
        return "ok", new_seq, new_progress
    code = reply.get("code") or "HEARTBEAT"
    _refusal(stats, "heartbeat", code)
    stats["heartbeats_fail"] += 1
    if code == STALE_SEQUENCE or code in _REJOIN_CODES:
        if code == NOT_MEMBER:
            _note_not_member(stats, state, "heartbeat")
        return "rejoin", new_seq, new_progress
    return "transient", new_seq, new_progress


async def _failover_attempt(pool, state, stop, stats, assignment, index, target: str):
    """One heartbeat of this incarnation on ``target``. Sequence only moves forward."""
    new_seq = int(state["seq"]) + 1
    new_progress = int(state["progress"]) + 1
    old = state["addr"]
    call_state = dict(state)
    call_state["addr"] = target
    try:
        reply = await _heartbeat(pool, call_state, stop, new_seq, new_progress)
    except Stopped:
        return "stop"
    except (OSError, asyncio.TimeoutError, ValueError) as exc:
        _hist(stats, exc)
        stats["heartbeats_fail"] += 1
        # The relay may have stored this attempt before the reply was lost.
        state["seq"] = new_seq
        state["progress"] = new_progress
        if not await _hold_exhaustion(stop, exc):
            return "stop"
        return "transient"
    if not reply.get("ok"):
        code = reply.get("code") or "HEARTBEAT"
        _refusal(stats, "heartbeat", code)
        stats["heartbeats_fail"] += 1
        if code in _REJOIN_CODES:
            if code == NOT_MEMBER:
                _note_not_member(stats, state, "heartbeat")
            return "rejoin"
        if code == STALE_SEQUENCE:
            state["addr"] = target
            action, seq, progress = await _resync(pool, state, stop, stats, new_seq, new_progress)
            state["seq"] = max(int(state["seq"]), int(seq))
            state["progress"] = max(int(state["progress"]), int(progress))
            if action != "ok":
                state["addr"] = old
                return action
            if target != old:
                stats["failovers"] += 1
                state["standbys"] = [item for item in [old, *state["standbys"]] if item != target][:2]
                assignment[index] = target
            return "ok"
        # CONTROL_UNAVAILABLE / OVERLOADED did not commit. The same sequence
        # can be offered to the next standby.
        return "transient"
    stats["heartbeats_ok"] += 1
    state["seq"] = new_seq
    state["progress"] = new_progress
    state["last_ok"] = time.monotonic()
    state["addr"] = target
    if target != old:
        stats["failovers"] += 1
        state["standbys"] = [item for item in [old, *state["standbys"]] if item != target][:2]
        assignment[index] = target
    return "ok"


async def _failover(pool, state, stop, stats, rng, anchors, assignment, index, bootstrap: str,
                    probe_pool=None):
    """Move the same ``(pid, inc)`` to a live standby after repeated failures.

    Every hello-reachable standby is tried, highest B5 score first. One standby
    that refuses with ``CONTROL_UNAVAILABLE`` or ``OVERLOADED`` does not hide
    the rest. Heartbeats use the trainer's session pool. Hellos use the shared
    probe pool when the caller passed one.
    """
    del rng
    hello_pool = probe_pool or pool
    measured = []
    try:
        for addr in list(state["standbys"]):
            raw = await _hello_rtt(hello_pool, addr, stop, stats, anchors, None, "heartbeat")
            row = _measured_row(addr, raw)
            if row is not None:
                measured.append(row)
        if not measured:
            records = await _discover(hello_pool, bootstrap, stop, stats, anchors, "heartbeat")
            if records:
                probed = await _probe(hello_pool, records, stop, stats, anchors, "heartbeat")
                state["standbys"] = select_standbys(probed, state["addr"])
                measured = [row for row in probed if row["addr"] != state["addr"]]
    except Stopped:
        return "stop"
    measured = [row for row in measured if row.get("addr") != state["addr"]]
    measured = candidate_scores(measured, jitter=False)
    measured.sort(key=lambda row: (-row["base_score"], row["rtt"], row["addr"]))
    if not measured:
        return "transient"
    saw = "transient"
    for row in measured:
        target = row["addr"]
        if stop.is_set():
            return "stop"
        action = await _failover_attempt(pool, state, stop, stats, assignment, index, target)
        if action == "ok":
            retain = getattr(pool, "retain", None)
            if retain is not None:
                await retain(target)
            return action
        if action in ("rejoin", "stop"):
            return action
        saw = action
    return saw


async def _beat_until(pool, state, stop, stats, rng, anchors, assignment, index, bootstrap: str,
                      probe_pool=None):
    """Heartbeat until stop, churn is handled by the caller, or a rejoin is required.

    Returns ``ok`` after one accepted heartbeat, or ``rejoin`` / ``stop`` /
    ``fail`` when this sequence cannot be completed. The caller waits the
    heartbeat interval only after ``ok``.
    """
    attempt = 0
    consecutive = 0
    seq = int(state["seq"]) + 1
    progress = int(state["progress"]) + 1
    while not stop.is_set():
        try:
            reply = await _heartbeat(pool, state, stop, seq, progress)
        except Stopped:
            return "stop"
        except (OSError, asyncio.TimeoutError, ValueError) as exc:
            _hist(stats, exc)
            stats["heartbeats_fail"] += 1
            consecutive += 1
            reply = None
            transport_exc = exc
        else:
            transport_exc = None
        if reply is not None:
            if reply.get("ok"):
                stats["heartbeats_ok"] += 1
                state["seq"] = seq
                state["progress"] = progress
                state["last_ok"] = time.monotonic()
                return "ok"
            code = reply.get("code") or "HEARTBEAT"
            _refusal(stats, "heartbeat", code)
            stats["heartbeats_fail"] += 1
            if code in _REJOIN_CODES:
                if code == NOT_MEMBER:
                    _note_not_member(stats, state, "heartbeat")
                return "rejoin"
            if code == STALE_SEQUENCE:
                action, new_seq, new_progress = await _resync(pool, state, stop, stats, seq, progress)
                if action == "ok":
                    state["seq"] = new_seq
                    state["progress"] = new_progress
                    state["last_ok"] = time.monotonic()
                    return "ok"
                if action == "rejoin":
                    return "rejoin"
                if action == "stop":
                    return "stop"
                seq = int(new_seq)
                progress = int(new_progress)
                state["seq"] = max(int(state["seq"]), seq)
                state["progress"] = max(int(state["progress"]), progress)
                consecutive += 1
            else:
                consecutive += 1
        if consecutive >= _FAILOVER_AFTER:
            action = await _failover(
                pool, state, stop, stats, rng, anchors, assignment, index, bootstrap, probe_pool,
            )
            if action == "ok":
                return "ok"
            if action in ("rejoin", "stop"):
                return action
            consecutive = 0
            seq = int(state["seq"]) + 1
            progress = int(state["progress"]) + 1
        if not await _pause(stop, transport_backoff_s(transport_exc, attempt, rng)):
            return "stop"
        attempt += 1
    return "stop"


async def _churn(pool, state, stop, stats, rng) -> None:
    if rng.random() < 0.5:
        try:
            await _call(pool.get(state["addr"]), stop, "leave", pid=state["pid"], inc=state["inc"])
        except Stopped:
            raise
        except (OSError, asyncio.TimeoutError, ValueError):
            stats["vanishes"] += 1
            return
        stats["leaves"] += 1
        return
    stats["vanishes"] += 1


async def _one(item, manifest, stop, stats, assignment, rng, probe) -> None:
    if not await _pause(stop, float(item.get("start_delay") or 0)):
        return
    anchors = manifest["anchors_doc"]
    key = load_key(item["key"])
    item = dict(item)
    item["key_obj"] = key
    item["pub"] = public_hex(key)
    item["token_doc"] = json.loads(Path(item["token"]).read_text())
    nonce_box = [int(item.get("nonce") or (time.time_ns() + int(item["index"])))]
    heartbeat_s = float(manifest.get("heartbeat_s") or 1.0)
    fraction = float(manifest.get("churn_per_hour") or 0)
    # One session socket per trainer. Probes stay on the shared pool.
    pool = _Pool(timeout=5.0, stats=stats, kind="session")
    joined_once = False
    rejoin_pending = False
    try:
        while not stop.is_set():
            started = time.monotonic()
            try:
                admitted = await _admit(pool, probe, item, manifest, stop, stats, rng, nonce_box, anchors)
            except Stopped:
                return
            if admitted is None:
                return
            _note_join(stats, admitted["addr"])
            if not joined_once:
                stats["join_ok"] += 1
                stats["join_latencies"].append(time.monotonic() - started)
                joined_once = True
            elif rejoin_pending:
                stats["rejoins"] += 1
                rejoin_pending = False
            assignment[item["index"]] = admitted["addr"]
            state = {
                "addr": admitted["addr"],
                "pid": admitted["pid"],
                "inc": admitted["inc"],
                "standbys": list(admitted["standbys"]),
                "seq": 0,
                "progress": 0,
                "last_ok": time.monotonic(),
            }
            delay = churn_delay_s(fraction, rng)
            churn_at = None if delay is None else time.monotonic() + delay
            while not stop.is_set():
                if churn_at is not None and time.monotonic() >= churn_at:
                    try:
                        await _churn(pool, state, stop, stats, rng)
                    except Stopped:
                        return
                    assignment[item["index"]] = None
                    nonce_box[0] = max(time.time_ns(), int(nonce_box[0]) + 1)
                    break
                try:
                    action = await _beat_until(
                        pool, state, stop, stats, rng, anchors, assignment, item["index"],
                        manifest["bootstrap"], probe,
                    )
                except Stopped:
                    return
                if action == "rejoin":
                    assignment[item["index"]] = None
                    rejoin_pending = True
                    nonce_box[0] = max(time.time_ns(), int(nonce_box[0]) + 1)
                    break
                if action == "stop":
                    return
                if action != "ok":
                    if not await _pause(stop, backoff_delay_s(0, rng)):
                        return
                    continue
                if not await _pause(stop, heartbeat_s):
                    return
            else:
                return
    except Stopped:
        return
    except Exception as exc:  # noqa: BLE001 - one trainer must not kill the worker
        _hist(stats, exc)
    finally:
        await pool.close()


def _empty_stats() -> dict:
    return {
        "join_ok": 0,
        "join_latencies": [],
        "heartbeats_ok": 0,
        "heartbeats_fail": 0,
        "refusals": {"join": {}, "heartbeat": {}},
        "joins_per_relay": {},
        "failovers": 0,
        "rejoins": 0,
        "leaves": 0,
        "vanishes": 0,
        "errors": {},
        "probe_connects": 0,
        "session_connects": 0,
        "not_member_stall_s": [],
        "not_member_join": 0,
        "not_member_heartbeat": 0,
    }


async def _watch_parent(parent: int | None, stop: asyncio.Event, sample) -> None:
    if not parent or int(parent) == os.getpid():
        await stop.wait()
        return
    parent = int(parent)
    while not stop.is_set():
        if parent_gone(parent):
            sample()
            stop.set()
            return
        try:
            await asyncio.wait_for(stop.wait(), 0.2)
        except asyncio.TimeoutError:
            pass


async def _run_for(stop: asyncio.Event, seconds: float, sample) -> None:
    try:
        await asyncio.wait_for(stop.wait(), max(0.0, float(seconds)))
    except asyncio.TimeoutError:
        sample()
        stop.set()


async def run_worker(manifest: dict) -> dict:
    anchors = json.loads(Path(manifest["anchors"]).read_text())
    manifest = dict(manifest)
    manifest["anchors_doc"] = anchors
    stop = asyncio.Event()
    stats = _empty_stats()
    assignment: dict = {}
    sample: dict = {}

    def take_sample() -> None:
        if sample.get("taken"):
            return
        sample["taken"] = True
        sample["fd"] = fd_count()
        sample["rss_bytes"] = rss_bytes()
        sample["assignment"] = {str(key): value for key, value in assignment.items()}

    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        take_sample()
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_signum, _frame: _request_stop())
    rng = random.Random(manifest.get("seed"))
    probe = _Pool(
        timeout=3.0, stats=stats, kind="probe",
        status_by_addr=manifest.get("status_by_addr") or {},
    )
    tasks = [
        asyncio.create_task(_one(
            item, manifest, stop, stats, assignment,
            random.Random(rng.randrange(1 << 30)), probe,
        ))
        for item in manifest["trainers"]
    ]
    parent = manifest.get("parent_pid")
    watcher = asyncio.create_task(_watch_parent(int(parent) if parent else None, stop, take_sample))
    duration = asyncio.create_task(_run_for(stop, float(manifest.get("duration") or 0), take_sample))
    try:
        await asyncio.gather(watcher, duration, *tasks)
    except Exception as exc:  # noqa: BLE001 - partial stats still go to the parent
        _hist(stats, exc)
    finally:
        stop.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if not watcher.done():
            watcher.cancel()
        if not duration.done():
            duration.cancel()
        await asyncio.gather(watcher, duration, return_exceptions=True)
        await probe.close()
    if not sample.get("taken"):
        take_sample()
    return {
        "pid": os.getpid(),
        "fd": sample.get("fd", fd_count()),
        "rss_bytes": sample.get("rss_bytes", rss_bytes()),
        "join_ok": stats["join_ok"],
        "join_latencies": stats["join_latencies"],
        "heartbeats_ok": stats["heartbeats_ok"],
        "heartbeats_fail": stats["heartbeats_fail"],
        "refusals": stats["refusals"],
        "joins_per_relay": stats["joins_per_relay"],
        "failovers": stats["failovers"],
        "rejoins": stats["rejoins"],
        "assignment": sample.get("assignment") or {str(key): value for key, value in assignment.items()},
        "leaves": stats["leaves"],
        "vanishes": stats["vanishes"],
        "errors": stats["errors"],
        "probe_connects": int(stats.get("probe_connects") or 0),
        "session_connects": int(stats.get("session_connects") or 0),
        "not_member_stall_s": list(stats.get("not_member_stall_s") or []),
        "not_member_join": int(stats.get("not_member_join") or 0),
        "not_member_heartbeat": int(stats.get("not_member_heartbeat") or 0),
        "trainers": len(manifest["trainers"]),
        "synthetic_payload_bytes": int(manifest.get("synthetic_payload_bytes") or 0),
        "synthetic_payload_sent": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text())
    target = Path(manifest["out"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if manifest.get("backend") == "real":
        from ops.qual.dyn_sim.real_worker import run_real_worker
        runner = run_real_worker
    else:
        runner = run_worker
    try:
        result = asyncio.run(runner(manifest))
    except Exception as exc:  # noqa: BLE001 - the parent report must still see this worker
        result = _empty_stats()
        result.update({
            "pid": os.getpid(),
            "fd": fd_count(),
            "rss_bytes": rss_bytes(),
            "assignment": {},
            "errors": {error_key(exc): 1},
            "trainers": len(manifest.get("trainers") or []),
            "synthetic_payload_bytes": int(manifest.get("synthetic_payload_bytes") or 0),
            "synthetic_payload_sent": False,
        })
    target.write_text(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
