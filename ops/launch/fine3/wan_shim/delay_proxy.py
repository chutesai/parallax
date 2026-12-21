#!/usr/bin/env python3
"""Userspace latency shim: a TCP delay proxy for the simulator's real-process runs. No root.

A BYTE proxy: it never reads, changes or terminates what it carries, so TLS, names and certificates
are exactly those of the two ends. One listener stands for one link (one source site to one
destination endpoint). Every chunk of bytes read on one side is written to the other side after a
fixed delay for that direction plus a uniform jitter; the release times of one direction never go
backwards and one writer writes them in order, so bytes are never reordered.

What a real link does and this proxy models:
  * one-way delay per direction (``fwd_ms`` from the dialling side to the listening side, ``rev_ms``
    back) and per-chunk jitter ``[0, jitter_ms]``;
  * the TCP handshake: the client's connect() to the proxy returns at once, so the FIRST chunk of the
    dialling side waits one more round trip (``fwd_ms + rev_ms``), as its SYN would have;
  * a dead destination: when the upstream refuses a connection the client's connection is reset and the
    listener is CLOSED until the upstream accepts again (probed every ``PROBE_S``), so later dials are
    refused as they are when nothing listens; a listener starts closed for the same reason;
  * an upstream that closes or resets: the same is done to the client after the delay.
  * loss, AS STALLS (``loss_pct``; off when absent). This is a byte proxy over two reliable connections, so
    nothing can be dropped: what a lost packet costs a TCP stream is modelled instead, as a wait of the
    bytes behind it. Every 1,460 bytes of a chunk are one segment, lost with probability loss_pct/100,
    independently. A lost segment inside a run of four or more segments (bytes offered in one direction
    with no gap over 50 ms) waits one round trip (the receiver's duplicate acknowledgements bring a fast
    retransmission); a lost segment of a shorter run waits a retransmission time-out (round trip + 200 ms),
    because too little follows it to be acknowledged; the
    opening packet of a connection (one more draw before the dialling side's first chunk) waits 1 s when lost. A
    retransmission is lost with the same probability, and then waits a time-out that doubles each time.
    Everything behind the chunk in that direction waits with it (in-order delivery). NOT modelled: lost
    acknowledgements, the sender's window shrinking after a loss (so the model allows about
    73 KiB per round trip at 2 percent: 1.9 Mbit/s at 300 ms, where a loss-based sender gets about
    0.4 Mbit/s by the usual formula and a rate-based one nearly the link's rate), connections dropped
    after many losses;
  * a bandwidth limit (``up_kbps`` for the dialling side's bytes, ``down_kbps`` for the bytes back; off when
    absent): a chunk leaves when the link has carried the bytes before it at that rate. Links that name the
    same ``bucket`` share ONE limit per direction (the access link of one site to all its destinations);
    up to ``BURST_BYTES`` pass at once after an idle time;
  * a home router's address translation (``nat_idle_s``; off when absent): a connection whose dialling
    side sent no byte for that long is forgotten by the router (the cautious rule: only outbound bytes keep
    a mapping; bytes from outside do not): from then on every byte of it, in both directions, is DISCARDED
    and nothing is closed or reset (neither end is told);
  * request-response turns are COUNTED, not changed: a turn of a connection is a chunk from the dialling side
    that follows bytes from the other side (or is the first); ``turns_big`` counts those of at least
    ``TURN_BIG_BYTES`` (smaller ones are the transport's own acknowledgements and window updates).
What it does NOT model: reordering, path changes, the delay of the reset or refusal itself (a refusal is
immediate).

Configuration: a JSON file ``{"gen": n, "links": [{"name", "listen": [ip, port], "upstream": [ip, port],
"fwd_ms", "rev_ms", "jitter_ms", and optionally "loss_pct", "up_kbps", "down_kbps", "bucket", "nat_idle_s"}]}``, read again
whenever it changes: links are added, never removed.
After each read ``<config>.ack.<tag>`` is written with the generation that is now in force.
Counters (per link: connections, bytes, and how late each chunk was written against its release time)
go to ``--stats`` every 20 s and at exit. With ``--trace FILE`` every connection that is opened and every big
turn is written as one JSON line ``[wall time, "open" | "turn", link name, connection number]``: with one
learner behind the proxy this is the list of that learner's serial exchanges, in order.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import signal
import socket
import sys
import time
from typing import Any

HIGH_WATER = 4 << 20      # bytes held for one direction before its source stops being read
LOW_WATER = 1 << 20
PROBE_S = 0.15
LATE_BUCKETS_MS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
MSS = 1460                # bytes of one segment in the loss model
RTO_FLOOR_S = 0.2         # a retransmission time-out is the round trip plus this
SYN_RTO_S = 1.0           # the wait for a lost opening packet
FAST_RETRANSMIT_SEGMENTS = 4
RUN_GAP_S = 0.05
BURST_BYTES = 64 << 10    # what a rate limit lets through at once after an idle time
TURN_BIG_BYTES = 128


class Bucket:
    """One direction of one access link: a byte rate shared by every connection that names it."""
    __slots__ = ("rate", "free")

    def __init__(self, kbps: float) -> None:
        self.rate = float(kbps) * 125.0     # bytes a second
        self.free = 0.0

    def leave(self, now: float, n: int) -> float:
        """The time the last of ``n`` bytes offered at ``now`` has left the link."""
        start = max(self.free, now - BURST_BYTES / self.rate)
        self.free = start + n / self.rate
        return max(now, self.free)


class LinkStats:
    __slots__ = ("connections", "refused", "open_now", "bytes_fwd", "bytes_rev", "chunks", "late_sum_ms",
                 "late_max_ms", "late_hist", "listener_closed", "listener_opened", "stalls", "stall_sum_ms",
                 "stall_max_ms", "lost_segments", "shaped_sum_ms", "shaped_max_ms", "turns", "turns_big", "nat_dropped")

    def __init__(self) -> None:
        self.connections = self.refused = self.open_now = self.bytes_fwd = self.bytes_rev = self.chunks = 0
        self.stalls = self.lost_segments = self.turns = self.turns_big = self.nat_dropped = 0
        self.stall_sum_ms = self.stall_max_ms = self.shaped_sum_ms = self.shaped_max_ms = 0.0
        self.late_sum_ms = self.late_max_ms = 0.0
        self.late_hist = [0] * (len(LATE_BUCKETS_MS) + 1)
        self.listener_closed = self.listener_opened = 0

    def late(self, ms: float) -> None:
        self.chunks += 1
        self.late_sum_ms += ms
        if ms > self.late_max_ms:
            self.late_max_ms = ms
        for i, edge in enumerate(LATE_BUCKETS_MS):
            if ms <= edge:
                self.late_hist[i] += 1
                return
        self.late_hist[-1] += 1

    def doc(self) -> dict[str, Any]:
        return {"connections": self.connections, "refused_by_upstream": self.refused, "open_now": self.open_now,
                "bytes_fwd": self.bytes_fwd, "bytes_rev": self.bytes_rev, "chunks": self.chunks,
                "late_mean_ms": round(self.late_sum_ms / self.chunks, 3) if self.chunks else 0.0,
                "late_max_ms": round(self.late_max_ms, 3),
                "late_hist_ms_le": dict(zip([*map(str, LATE_BUCKETS_MS), "inf"], self.late_hist)),
                "listener_opened": self.listener_opened, "listener_closed": self.listener_closed,
                "stalled_chunks": self.stalls, "lost_segments": self.lost_segments,
                "stall_sum_ms": round(self.stall_sum_ms, 1), "stall_max_ms": round(self.stall_max_ms, 1),
                "rate_wait_sum_ms": round(self.shaped_sum_ms, 1), "rate_wait_max_ms": round(self.shaped_max_ms, 1),
                "turns": self.turns, "turns_big": self.turns_big, "connections_forgotten_by_nat": self.nat_dropped}


class _Pipe:
    """One direction of one connection: chunks in, the same chunks out after the delay, in order."""

    def __init__(self, loop, delay_s: float, jitter_s: float, first_extra_s: float, rng: random.Random,
                 stats: LinkStats, fwd: bool, *, loss: float = 0.0, rtt_s: float = 0.0, bucket: Bucket | None = None,
                 conn: "_Conn | None" = None) -> None:
        self.loop, self.delay, self.jitter, self.extra, self.rng = loop, delay_s, jitter_s, first_extra_s, rng
        self.stats, self.fwd = stats, fwd
        self.loss, self.rtt, self.bucket, self.conn = loss, rtt_s, bucket, conn
        self.opening = fwd      # the dialling side's first chunk stands for the opening packet
        self.run_bytes = 0      # bytes offered with no gap over RUN_GAP_S
        self.run_last = -1.0
        self.q: collections.deque = collections.deque()
        self.queued = 0
        self.last_release = 0.0
        self.timer = None
        self.src = None            # transport read from
        self.dst = None            # transport written to
        self.src_paused = False
        self.dst_paused = False
        self.done = False

    def feed(self, data: bytes | None, *, reset: bool = False) -> None:
        if self.done:
            return
        now = self.loop.time()
        if data and self.conn is not None:
            if self.conn.forgotten(now, self.fwd):
                return                      # the router dropped the mapping: the bytes go nowhere
            self.conn.saw(self.fwd, len(data))
        if data and self.bucket is not None:
            left = self.bucket.leave(now, len(data))
            wait = (left - now) * 1000.0
            self.stats.shaped_sum_ms += wait
            if wait > self.stats.shaped_max_ms:
                self.stats.shaped_max_ms = wait
            now = left
        rel = now + self.delay + self.extra + (self.rng.random() * self.jitter if self.jitter else 0.0)
        self.extra = 0.0
        if data and self.loss > 0.0:
            rel += self._stall(len(data))
        self.opening = False
        if rel < self.last_release:
            rel = self.last_release
        self.last_release = rel
        self.q.append((rel, data, reset))
        if data:
            self.queued += len(data)
            if self.queued > HIGH_WATER and not self.src_paused and self.src is not None:
                self.src_paused = True
                try:
                    self.src.pause_reading()
                except Exception:
                    pass
        self.arm()

    def _stall(self, n: int) -> float:
        """Seconds the loss model holds a chunk of ``n`` bytes (see the module text)."""
        segments = (n + MSS - 1) // MSS
        now = self.loop.time()
        self.run_bytes = n if now - self.run_last > RUN_GAP_S else self.run_bytes + n
        self.run_last = now
        in_run = self.run_bytes >= FAST_RETRANSMIT_SEGMENTS * MSS
        rnd, p, total, lost = self.rng.random, self.loss, 0.0, 0
        for i in range(segments + (1 if self.opening else 0)):
            if rnd() >= p:
                continue
            lost += 1
            if self.opening and i == 0:         # one draw more for the opening packet itself
                wait = timeout = SYN_RTO_S
            elif in_run:
                wait, timeout = self.rtt, self.rtt + RTO_FLOOR_S
            else:
                wait = timeout = self.rtt + RTO_FLOOR_S
            while rnd() < p:                    # the retransmission is lost too: a time-out, doubling
                lost += 1
                wait += timeout
                timeout *= 2.0
            total += wait
        if lost:
            st = self.stats
            st.stalls += 1
            st.lost_segments += lost
            st.stall_sum_ms += total * 1000.0
            if total * 1000.0 > st.stall_max_ms:
                st.stall_max_ms = total * 1000.0
        return total

    def arm(self) -> None:
        if self.timer is None and self.q and not self.dst_paused and self.dst is not None and not self.done:
            self.timer = self.loop.call_at(self.q[0][0], self._flush)

    def _flush(self) -> None:
        self.timer = None
        if self.done or self.dst is None:
            return
        now = self.loop.time()
        while self.q and self.q[0][0] <= now and not self.dst_paused:
            rel, data, reset = self.q.popleft()
            if data is None:
                self.done = True
                try:
                    if reset:
                        self.dst.abort()
                    elif self.dst.can_write_eof():
                        self.dst.write_eof()
                    else:
                        self.dst.close()
                except Exception:
                    pass
                return
            self.stats.late((now - rel) * 1000.0)
            self.queued -= len(data)
            if self.fwd:
                self.stats.bytes_fwd += len(data)
            else:
                self.stats.bytes_rev += len(data)
            try:
                self.dst.write(data)
            except Exception:
                self.done = True
                return
        if self.src_paused and self.queued < LOW_WATER and self.src is not None:
            self.src_paused = False
            try:
                self.src.resume_reading()
            except Exception:
                pass
        self.arm()

    def stop(self) -> None:
        self.done = True
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self.q.clear()


class _Side(asyncio.Protocol):
    """One socket of a proxied connection. ``out`` carries what this socket reads; ``inp`` is the pipe
    that writes to this socket (its flow control is driven from here)."""

    def __init__(self, conn: "_Conn", out: _Pipe, inp: _Pipe) -> None:
        self.conn, self.out, self.inp = conn, out, inp
        self.transport = None

    def connection_made(self, transport) -> None:
        self.transport = transport
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        self.out.src = transport
        self.inp.dst = transport
        self.inp.arm()

    def data_received(self, data: bytes) -> None:
        self.out.feed(data)

    def eof_received(self) -> bool:
        self.out.feed(None)
        return True     # keep the other half open: the peer may still be sending

    def pause_writing(self) -> None:
        self.inp.dst_paused = True

    def resume_writing(self) -> None:
        self.inp.dst_paused = False
        self.inp.arm()

    def connection_lost(self, exc) -> None:
        # A reset (or a close with bytes unread) is passed on as a reset after the delay; a clean
        # close after both halves ended needs nothing more.
        self.inp.stop()
        if not self.out.done and not any(d is None for _r, d, _x in self.out.q):
            self.out.feed(None, reset=exc is not None)
        self.conn.side_lost()


class _Conn:
    def __init__(self, link: "Link") -> None:
        self.link = link
        self.lost = 0
        self.last_byte = link.loop.time()
        self.dropped = False
        self.heard = True       # bytes came back since the dialling side last spoke (true before its first)
        self.burst = 0          # bytes of the dialling side's current turn
        link.conn_seq += 1
        self.number = link.conn_seq
        if link.trace is not None:
            link.trace("open", link.name, self.number)

    def forgotten(self, now: float, fwd: bool) -> bool:
        """The address translation model: true from the first byte, in either direction, that comes more
        than ``nat_idle_s`` after the dialling side's last byte."""
        idle = self.link.nat_idle_s
        if idle > 0.0 and not self.dropped and now - self.last_byte > idle:
            self.dropped = True
            self.link.stats.nat_dropped += 1
        if fwd:
            self.last_byte = now
        return self.dropped

    def saw(self, fwd: bool, n: int) -> None:
        """Count request-response turns (see the module text)."""
        st = self.link.stats
        if not fwd:
            self.heard = True
            return
        if self.heard:
            self.heard = False
            self.burst = 0
            st.turns += 1
        if self.burst < TURN_BIG_BYTES <= self.burst + n:
            st.turns_big += 1
            if self.link.trace is not None:
                self.link.trace("turn", self.link.name, self.number)
        self.burst += n

    def side_lost(self) -> None:
        self.lost += 1
        if self.lost == 2:
            self.link.stats.open_now -= 1


class Link:
    """One listener: (listen address) -> (upstream address) with its two delays."""

    def __init__(self, loop, spec: dict[str, Any], seed: int, buckets: dict | None = None, trace=None) -> None:
        self.loop = loop
        self.trace = trace
        self.conn_seq = 0
        self.name = str(spec.get("name") or f"{spec['listen']}->{spec['upstream']}")
        self.listen = (str(spec["listen"][0]), int(spec["listen"][1]))
        self.upstream = (str(spec["upstream"][0]), int(spec["upstream"][1]))
        self.fwd_s = float(spec.get("fwd_ms", 0.0)) / 1000.0
        self.rev_s = float(spec.get("rev_ms", 0.0)) / 1000.0
        self.jitter_s = float(spec.get("jitter_ms", 0.0)) / 1000.0
        self.syn = bool(spec.get("model_handshake", True))
        self.loss = max(0.0, min(0.5, float(spec.get("loss_pct", 0.0)) / 100.0))
        self.up_kbps = float(spec.get("up_kbps", 0.0) or 0.0)
        self.down_kbps = float(spec.get("down_kbps", 0.0) or 0.0)
        self.bucket_name = str(spec.get("bucket") or self.name)
        self.nat_idle_s = float(spec.get("nat_idle_s", 0.0) or 0.0)
        self.up_bucket = self.down_bucket = None
        if buckets is not None:
            if self.up_kbps > 0:
                self.up_bucket = buckets.setdefault(("up", self.bucket_name), Bucket(self.up_kbps))
            if self.down_kbps > 0:
                self.down_bucket = buckets.setdefault(("down", self.bucket_name), Bucket(self.down_kbps))
        self.rng = random.Random(f"{seed}:{self.name}")
        self.stats = LinkStats()
        self.server = None
        self.probe_task = None
        self.closing = False

    def start(self) -> None:
        self.probe_task = self.loop.create_task(self._probe_then_open())

    async def _upstream_accepts(self) -> bool:
        try:
            _r, w = await asyncio.wait_for(asyncio.open_connection(*self.upstream), timeout=1.0)
        except (OSError, asyncio.TimeoutError):
            return False
        w.close()
        return True

    async def _probe_then_open(self) -> None:
        while not self.closing:
            if await self._upstream_accepts():
                break
            await asyncio.sleep(PROBE_S)
        if self.closing:
            return
        try:
            self.server = await self.loop.create_server(lambda: _Client(self), self.listen[0], self.listen[1],
                                                        reuse_address=True, backlog=1024)
            self.stats.listener_opened += 1
        except OSError as exc:
            print(f"[wan] {self.name}: cannot listen on {self.listen}: {exc}", flush=True)
            await asyncio.sleep(1.0)
            self.probe_task = self.loop.create_task(self._probe_then_open())
            return
        self.probe_task = None

    def upstream_refused(self) -> None:
        self.stats.refused += 1
        if self.server is not None:
            self.server.close()
            self.server = None
            self.stats.listener_closed += 1
        if self.probe_task is None and not self.closing:
            self.probe_task = self.loop.create_task(self._probe_then_open())

    def close(self) -> None:
        self.closing = True
        if self.server is not None:
            self.server.close()
            self.server = None


class _Client(_Side):
    """The accepted (dialling) side; it opens the upstream connection."""

    def __init__(self, link: Link) -> None:
        loop = link.loop
        conn = _Conn(link)
        extra = (link.fwd_s + link.rev_s) if link.syn else 0.0
        rtt = link.fwd_s + link.rev_s
        self.c2u = _Pipe(loop, link.fwd_s, link.jitter_s, extra, link.rng, link.stats, True,
                         loss=link.loss, rtt_s=rtt, bucket=link.up_bucket, conn=conn)
        self.u2c = _Pipe(loop, link.rev_s, link.jitter_s, 0.0, link.rng, link.stats, False,
                         loss=link.loss, rtt_s=rtt, bucket=link.down_bucket, conn=conn)
        super().__init__(conn, self.c2u, self.u2c)
        self.link = link
        self.up_task = None

    def connection_made(self, transport) -> None:
        super().connection_made(transport)
        self.link.stats.connections += 1
        self.link.stats.open_now += 1
        self.up_task = self.link.loop.create_task(self._dial())

    async def _dial(self) -> None:
        link = self.link
        try:
            await link.loop.create_connection(lambda: _Side(self.conn, self.u2c, self.c2u), *link.upstream)
        except OSError:
            # nothing listens upstream: reset the client and stop listening until something does
            self.conn.lost += 1
            self.c2u.stop()
            self.u2c.stop()
            if self.transport is not None:
                self.transport.abort()
            link.upstream_refused()

    def connection_lost(self, exc) -> None:
        if self.c2u.dst is None:       # the upstream connection never came to be
            self.c2u.stop()
            self.u2c.stop()
            if self.up_task is not None and not self.up_task.done():
                self.up_task.cancel()
                self.conn.lost += 1
            self.conn.side_lost()
            return
        super().connection_lost(exc)


class Proxy:
    def __init__(self, loop, config: str, tag: str, stats_path: str, seed: int, trace_path: str = "") -> None:
        self.loop, self.config, self.tag, self.stats_path, self.seed = loop, config, tag, stats_path, seed
        self.trace_fh = open(trace_path, "a", encoding="utf-8", buffering=1) if trace_path else None
        self.links: dict[str, Link] = {}
        self.buckets: dict[tuple[str, str], Bucket] = {}
        self.sig = None
        self.gen = -1
        self.loop_lag_max_ms = 0.0
        self.t_start = time.time()

    def trace(self, what: str, link: str, number: int) -> None:
        self.trace_fh.write(json.dumps([round(time.time(), 4), what, link, number]) + "\n")

    def load(self) -> None:
        try:
            st = os.stat(self.config)
            sig = (st.st_mtime_ns, st.st_size)
            if sig == self.sig:
                return
            doc = json.loads(open(self.config, encoding="utf-8").read())
        except (OSError, ValueError):
            return
        self.sig = sig
        for spec in doc.get("links", []):
            if self.tag and str(spec.get("proxy", "")) != self.tag:
                continue
            key = f"{spec['listen'][0]}:{spec['listen'][1]}"
            if key not in self.links:
                link = Link(self.loop, spec, self.seed, self.buckets, self.trace if self.trace_fh is not None else None)
                self.links[key] = link
                link.start()
            else:
                # A listener whose destination MOVED (a later generation names another upstream or other
                # delays for the same listen address: the store restored on another host). Connections opened
                # from now on go there with the new delays; open ones are left to end by themselves.
                link = self.links[key]
                upstream = (str(spec["upstream"][0]), int(spec["upstream"][1]))
                fwd_s, rev_s = float(spec.get("fwd_ms", 0.0)) / 1000.0, float(spec.get("rev_ms", 0.0)) / 1000.0
                if (link.upstream, link.fwd_s, link.rev_s) != (upstream, fwd_s, rev_s):
                    print(f"[wan] {link.name}: moved {link.upstream} -> {upstream}, one way {link.fwd_s * 1000:.0f}/"
                          f"{link.rev_s * 1000:.0f} -> {fwd_s * 1000:.0f}/{rev_s * 1000:.0f} ms", flush=True)
                    link.upstream, link.fwd_s, link.rev_s = upstream, fwd_s, rev_s
        self.gen = int(doc.get("gen", 0))
        tmp = f"{self.config}.ack.{self.tag or 'all'}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"gen": self.gen, "links": len(self.links), "pid": os.getpid()}))
        os.replace(tmp, f"{self.config}.ack.{self.tag or 'all'}")

    def write_stats(self) -> None:
        if not self.stats_path:
            return
        doc = {"tag": self.tag, "pid": os.getpid(), "uptime_s": round(time.time() - self.t_start, 1), "gen": self.gen,
               "event_loop_lag_max_ms": round(self.loop_lag_max_ms, 3),
               "links": {l.name: {"listen": list(l.listen), "upstream": list(l.upstream),
                                  "fwd_ms": l.fwd_s * 1000.0, "rev_ms": l.rev_s * 1000.0,
                                  "jitter_ms": l.jitter_s * 1000.0, "loss_pct": l.loss * 100.0,
                                  "up_kbps": l.up_kbps, "down_kbps": l.down_kbps,
                                  **l.stats.doc()} for l in self.links.values()}}
        tmp = self.stats_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, indent=1, sort_keys=True))
            os.replace(tmp, self.stats_path)
        except OSError:
            pass

    async def run(self, stop: asyncio.Event) -> None:
        next_stats = self.loop.time() + 20.0
        while not stop.is_set():
            self.load()
            t = self.loop.time()
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                pass
            lag = (self.loop.time() - t - 0.2) * 1000.0
            if lag > self.loop_lag_max_ms and not stop.is_set():
                self.loop_lag_max_ms = lag
            if self.loop.time() >= next_stats:
                next_stats = self.loop.time() + 20.0
                self.write_stats()
        for link in self.links.values():
            link.close()
        self.write_stats()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TCP delay proxy (byte proxy; per-direction delay plus jitter)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="", help="serve only the links whose 'proxy' field equals this tag")
    ap.add_argument("--stats", default="")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--trace", default="", help="write one line per opened connection and per big turn to this file")
    args = ap.parse_args(argv)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    proxy = Proxy(loop, args.config, args.tag, args.stats, args.seed, args.trace)
    print(f"[wan] delay proxy tag={args.tag or 'all'} pid={os.getpid()} config={args.config}", flush=True)
    try:
        loop.run_until_complete(proxy.run(stop))
    finally:
        loop.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
