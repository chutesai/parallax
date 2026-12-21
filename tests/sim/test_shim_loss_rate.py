"""The delay proxy's loss model (stalls), its rate limit and its count of request-response turns.

Real sockets, the proxy in its own process. The loss model is NOT packet loss: the proxy carries a byte stream
over two reliable connections, so what a lost packet costs a TCP stream is modelled as a wait of the bytes
behind it (ops/launch/fine3/wan_shim/delay_proxy.py has the rules). These tests pin the rules.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)


class _Echo:
    """A TCP server: mode ``echo`` answers every 4-byte-length frame with a frame of the same size; mode
    ``sink`` reads to the end and answers the SHA-256 of what it read; mode ``source`` sends n bytes."""

    def __init__(self) -> None:
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(64)
        self.port = self.sock.getsockname()[1]
        self.stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self.stop:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    @staticmethod
    def _read(c, n) -> bytes:
        out = bytearray()
        while len(out) < n:
            b = c.recv(n - len(out))
            if not b:
                break
            out += b
        return bytes(out)

    def _serve(self, c) -> None:
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            mode = self._read(c, 1)
            if mode == b"E":
                while True:
                    head = self._read(c, 4)
                    if len(head) < 4:
                        return
                    body = self._read(c, int.from_bytes(head, "big"))
                    c.sendall(head + body)
            elif mode == b"S":
                h = hashlib.sha256()
                while True:
                    b = c.recv(1 << 16)
                    if not b:
                        break
                    h.update(b)
                c.sendall(h.digest())
            elif mode == b"D":
                n = int.from_bytes(self._read(c, 4), "big")
                block = b"\xa5" * (1 << 16)
                while n > 0:
                    c.sendall(block[:min(n, len(block))])
                    n -= min(n, len(block))
        except OSError:
            pass
        finally:
            c.close()

    def close(self) -> None:
        self.stop = True
        self.sock.close()


@pytest.fixture()
def echo():
    e = _Echo()
    yield e
    e.close()


def _proxy(tmp_path, echo, **link):
    port = SUP.free_port()
    spec = {"name": "l", "listen": ["127.0.0.1", port], "upstream": ["127.0.0.1", echo.port],
            "fwd_ms": 0.0, "rev_ms": 0.0, **link}
    proxy = SUP.Proxy(tmp_path, [spec])
    proxy.wait_listening(port)
    return proxy, port


def _exchange(c, n: int) -> float:
    t = time.monotonic()
    c.sendall(n.to_bytes(4, "big") + b"q" * n)
    got = _Echo._read(c, 4 + n)
    assert len(got) == 4 + n
    return time.monotonic() - t


def _upload(port: int, n: int) -> float:
    c = socket.create_connection(("127.0.0.1", port))
    data = os.urandom(1 << 16) * (n >> 16)
    t = time.monotonic()
    c.sendall(b"S" + data)
    c.shutdown(socket.SHUT_WR)
    digest = _Echo._read(c, 32)
    took = time.monotonic() - t
    c.close()
    assert digest == hashlib.sha256(data).digest(), "bytes changed or lost in the proxy"
    return took


def _download(port: int, n: int) -> float:
    c = socket.create_connection(("127.0.0.1", port))
    t = time.monotonic()
    c.sendall(b"D" + n.to_bytes(4, "big"))
    got = 0
    while got < n:
        b = c.recv(1 << 16)
        assert b
        got += len(b)
    took = time.monotonic() - t
    c.close()
    return took


def test_small_exchanges_stall_by_a_retransmission_time_out_at_the_modelled_rate(tmp_path, echo):
    """2 percent, 40 ms round trip, 300 exchanges of one small chunk each way: an exchange is stalled when its
    request or its answer is 'lost' (about 4 percent), by at least round trip + 200 ms; the others are not."""
    proxy, port = _proxy(tmp_path, echo, fwd_ms=20.0, rev_ms=20.0, loss_pct=2.0)
    c = socket.create_connection(("127.0.0.1", port))
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    c.sendall(b"E")
    time.sleep(1.6)       # the mode byte is the "opening packet": let it pass even if it was lost
    times = [_exchange(c, 200) for _ in range(300)]
    c.close()
    stats = proxy.stop()["links"]["l"]
    slow = [t for t in times if t > 0.2]
    fast = [t for t in times if t <= 0.2]
    print(f"300 exchanges at 2 percent: {len(slow)} stalled (shortest {min(slow, default=0):.3f} s, longest "
          f"{max(slow, default=0):.3f} s), median of the others {sorted(fast)[len(fast) // 2]:.3f} s; proxy: "
          f"{stats['stalled_chunks']} stalled chunks, {stats['lost_segments']} lost segments")
    assert 3 <= len(slow) <= 30, len(slow)                       # expected 12
    assert min(slow) >= 0.04 + 0.2 + 0.04 - 0.02                   # a time-out and the round trip itself
    assert sorted(fast)[len(fast) // 2] < 0.06
    assert stats["stalled_chunks"] >= len(slow) - 1 and stats["lost_segments"] >= stats["stalled_chunks"]


def test_a_bulk_stream_stalls_one_round_trip_per_lost_segment_and_no_byte_is_lost(tmp_path, echo):
    proxy, port = _proxy(tmp_path, echo, fwd_ms=20.0, rev_ms=20.0, loss_pct=2.0)
    took = _upload(port, 2 << 20)                                  # 1,437 segments: about 29 lost
    stats = proxy.stop()["links"]["l"]
    print(f"2 MiB at 2 percent and 40 ms: {took:.2f} s, {stats['lost_segments']} lost segments, "
          f"stalls {stats['stall_sum_ms']:.0f} ms in all")
    assert 10 <= stats["lost_segments"] <= 60
    assert stats["stall_sum_ms"] >= stats["lost_segments"] * 40.0 * 0.99
    # nearly every lost segment is inside the run: one round trip each, a time-out only when the
    # retransmission is lost too (2 percent of them) or at the very start
    assert stats["stall_sum_ms"] <= stats["lost_segments"] * 40.0 + 4 * 480.0
    # in-order delivery: one direction's stalls add up for the bytes behind them
    assert took >= stats["stall_sum_ms"] / 1000.0 * 0.5


def test_the_rate_limit_holds_per_direction_and_is_shared_by_a_bucket(tmp_path, echo):
    """20 Mbit/s up and 100 down: 2.5 MiB up takes about 1 s, 6 MiB down about 0.5 s; two links that name
    one bucket share the 20 Mbit/s."""
    p1, p2 = SUP.free_port(), SUP.free_port()
    links = [{"name": n, "listen": ["127.0.0.1", p], "upstream": ["127.0.0.1", echo.port], "fwd_ms": 1.0, "rev_ms": 1.0,
              "up_kbps": 20000, "down_kbps": 100000, "bucket": "site"} for n, p in (("a", p1), ("b", p2))]
    proxy = SUP.Proxy(tmp_path, links)
    proxy.wait_listening(p1)
    proxy.wait_listening(p2)
    n = 5 << 19                                                    # 2.5 MiB
    one = _upload(p1, n)
    time.sleep(0.3)
    down = _download(p1, 6 << 20)
    time.sleep(0.3)
    both: list[float] = []
    threads = [threading.Thread(target=lambda p=p: both.append(_upload(p, n))) for p in (p1, p2)]
    t = time.monotonic()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    two = time.monotonic() - t
    proxy.stop()
    expect = n * 8 / 20e6
    print(f"2.5 MiB up at 20 Mbit/s: {one:.2f} s (expected {expect:.2f}); 6 MiB down at 100 Mbit/s: {down:.2f} s; "
          f"two uploads sharing the bucket: {two:.2f} s")
    assert 0.85 * expect <= one <= 1.25 * expect, one
    assert 0.8 * (6 << 20) * 8 / 100e6 <= down <= 1.5 * (6 << 20) * 8 / 100e6 + 0.1, down
    assert 1.8 * expect <= two <= 2.4 * expect, two


def test_request_response_turns_are_counted(tmp_path, echo):
    proxy, port = _proxy(tmp_path, echo, fwd_ms=2.0, rev_ms=2.0)
    c = socket.create_connection(("127.0.0.1", port))
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    c.sendall(b"E" + (200).to_bytes(4, "big") + b"q" * 200)        # the first turn
    assert len(_Echo._read(c, 204)) == 204
    for _ in range(9):
        _exchange(c, 200)
    for _ in range(5):
        _exchange(c, 8)                                            # 12 bytes: counted as turns, not as big ones
    c.close()
    stats = proxy.stop()["links"]["l"]
    assert (stats["turns"], stats["turns_big"]) == (15, 10), stats


def test_the_trace_lists_every_opened_connection_and_big_turn_in_order(tmp_path, echo):
    import json
    import subprocess

    port = SUP.free_port()
    cfg = tmp_path / "links.json"
    cfg.write_text(json.dumps({"gen": 1, "links": [{"name": "l", "listen": ["127.0.0.1", port],
                                                    "upstream": ["127.0.0.1", echo.port], "fwd_ms": 1.0, "rev_ms": 1.0}]}))
    trace = tmp_path / "trace.jsonl"
    proc = subprocess.Popen([sys.executable, "-u", str(SUP.PROXY), "--config", str(cfg), "--trace", str(trace)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        end = time.monotonic() + 15
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
                break
            except OSError:
                assert time.monotonic() < end and proc.poll() is None
                time.sleep(0.05)
        for _ in range(2):
            c = socket.create_connection(("127.0.0.1", port))
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            c.sendall(b"E" + (200).to_bytes(4, "big") + b"q" * 200)
            assert len(_Echo._read(c, 204)) == 204
            _exchange(c, 300)
            c.close()
        time.sleep(0.3)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    # the wait for the listener opened connections of its own (no turn): the last two connections are the test's
    kinds = [(r[1], r[3]) for r in rows]
    a, b = sorted({n for k, n in kinds if k == "turn"})
    assert [k for k, n in kinds if n == a] == ["open", "turn", "turn"] and [k for k, n in kinds if n == b] == ["open", "turn", "turn"]
    assert all(r[2] == "l" for r in rows) and [r[0] for r in rows] == sorted(r[0] for r in rows)


def test_without_the_new_fields_nothing_is_stalled_or_limited(tmp_path, echo):
    proxy, port = _proxy(tmp_path, echo, fwd_ms=5.0, rev_ms=5.0)
    took = _upload(port, 4 << 20)
    stats = proxy.stop()["links"]["l"]
    assert took < 2.0
    assert stats["stalled_chunks"] == stats["lost_segments"] == 0 and stats["rate_wait_sum_ms"] == 0.0
