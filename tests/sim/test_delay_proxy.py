"""The userspace latency shim's delay proxy, tested alone with real sockets and the proxy in its own process.

Delay accuracy within 10 percent under load, no reordering under jitter, TLS end to end through it with the
server's own name and certificate, a dead destination looks dead, a half-closed connection stays half open.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROXY = REPO / "ops" / "launch" / "fine3" / "wan_shim" / "delay_proxy.py"


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Proxy:
    def __init__(self, tmp: Path, links: list[dict]) -> None:
        self.cfg = tmp / "links.json"
        self.stats = tmp / "stats.json"
        self.cfg.write_text(json.dumps({"gen": 1, "links": links}))
        self.proc = subprocess.Popen([sys.executable, "-u", str(PROXY), "--config", str(self.cfg), "--stats", str(self.stats)],
                                     stdout=(tmp / "proxy.log").open("wb"), stderr=subprocess.STDOUT)

    def wait_listening(self, port: int, timeout: float = 10.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            assert self.proc.poll() is None, "the proxy exited"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError(f"proxy listener {port} never opened")

    def stop(self) -> dict:
        self.proc.terminate()
        self.proc.wait(timeout=10)
        return json.loads(self.stats.read_text())


class _EchoServer(threading.Thread):
    """Length-prefixed echo: 4 bytes of length, then that many bytes, answered with the same frame."""

    def __init__(self, port: int = 0, tls: ssl.SSLContext | None = None) -> None:
        super().__init__(daemon=True)
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(256)
        self.port = self.sock.getsockname()[1]
        self.tls = tls
        self.conns: list[socket.socket] = []
        self.eof_seen = threading.Event()
        self.start()

    def run(self) -> None:
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(c)
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c: socket.socket) -> None:
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self.tls is not None:
                c = self.tls.wrap_socket(c, server_side=True)
            while True:
                head = _recvn(c, 4)
                if head is None:
                    self.eof_seen.set()
                    c.sendall(b"BYE!")
                    return
                (n,) = struct.unpack("!I", head)
                body = _recvn(c, n)
                if body is None:
                    return
                c.sendall(head + body)
        except OSError:
            pass
        finally:
            try:
                c.close()
            except OSError:
                pass

    def kill(self) -> None:
        """What a killed process leaves: the listener gone, every connection reset."""
        self.sock.close()
        for c in self.conns:
            try:
                c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                c.close()
            except OSError:
                pass


def _recvn(c, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = c.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _link(listen: int, upstream: int, fwd: float, rev: float, jitter: float = 0.0, name: str = "l") -> dict:
    return {"name": name, "listen": ["127.0.0.1", listen], "upstream": ["127.0.0.1", upstream],
            "fwd_ms": fwd, "rev_ms": rev, "jitter_ms": jitter}


def test_delay_is_within_ten_percent_under_load(tmp_path):
    """64 connections exchange frames of 1 to 48 KiB through a 40 ms + 60 ms link while two more connections
    push bulk through the same proxy process: every later round trip is 100 ms within 10 percent (median and
    95th percentile), the first one carries one more round trip for the TCP handshake, and the proxy wrote no
    chunk more than 10 ms late."""
    srv = _EchoServer()
    lp, bulk_lp = _free_port(), _free_port()
    px = _Proxy(tmp_path, [_link(lp, srv.port, 40.0, 60.0, name="timed"), _link(bulk_lp, srv.port, 1.0, 1.0, name="bulk")])
    try:
        px.wait_listening(lp)
        px.wait_listening(bulk_lp)
        firsts: list[float] = []
        later: list[float] = []
        bulk_bytes = [0]
        stop_bulk = asyncio.Event()

        async def timed(i: int) -> None:
            rng = random.Random(i)
            r, w = await asyncio.open_connection("127.0.0.1", lp)
            w.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for k in range(25):
                body = os.urandom(rng.randint(1024, 48 * 1024))
                t = time.monotonic()
                w.write(struct.pack("!I", len(body)) + body)
                await w.drain()
                back = await r.readexactly(4 + len(body))
                dt = (time.monotonic() - t) * 1000.0
                assert back[4:] == body
                (firsts if k == 0 else later).append(dt)
                await asyncio.sleep(rng.random() * 0.02)
            w.close()

        async def bulk() -> None:
            r, w = await asyncio.open_connection("127.0.0.1", bulk_lp)
            body = os.urandom(256 * 1024)
            while not stop_bulk.is_set():
                w.write(struct.pack("!I", len(body)) + body)
                await w.drain()
                await r.readexactly(4 + len(body))
                bulk_bytes[0] += len(body)
            w.close()

        async def run() -> None:
            bulks = [asyncio.create_task(bulk()) for _ in range(2)]
            await asyncio.gather(*(timed(i) for i in range(64)))
            stop_bulk.set()
            await asyncio.gather(*bulks)

        t0 = time.monotonic()
        asyncio.run(run())
        elapsed = time.monotonic() - t0
    finally:
        stats = px.stop()
        srv.sock.close()
    later.sort()
    med, p95, worst = statistics.median(later), later[int(0.95 * (len(later) - 1))], later[-1]
    st = stats["links"]["timed"]
    print(f"round trips {len(later)}: median {med:.1f} ms, p95 {p95:.1f} ms, max {worst:.1f} ms; first of a connection "
          f"median {statistics.median(firsts):.1f} ms; bulk beside it {bulk_bytes[0] / elapsed / 1e6:.1f} MB/s; "
          f"proxy chunk lateness mean {st['late_mean_ms']} ms max {st['late_max_ms']} ms; loop lag max {stats['event_loop_lag_max_ms']} ms")
    assert len(later) == 64 * 24
    assert 100.0 <= med <= 110.0, med
    assert 100.0 <= later[0] and p95 <= 110.0, (later[0], p95)
    assert 200.0 <= statistics.median(firsts) <= 220.0, statistics.median(firsts)
    assert st["late_max_ms"] <= 10.0, st
    assert bulk_bytes[0] > 0


def test_bytes_are_never_reordered_under_jitter(tmp_path):
    """A jitter four times the delay, random write sizes, both directions at once: the far side reads exactly the
    bytes that were written, in order."""
    srv = _EchoServer()
    lp = _free_port()
    px = _Proxy(tmp_path, [_link(lp, srv.port, 5.0, 5.0, jitter=20.0)])
    try:
        px.wait_listening(lp)
        rng = random.Random(7)
        c = socket.create_connection(("127.0.0.1", lp))
        sent, got = hashlib.sha256(), hashlib.sha256()
        total = [0]

        def reader() -> None:
            while True:
                head = _recvn(c, 4)
                if head is None:
                    return
                (n,) = struct.unpack("!I", head)
                if n == 0xFFFFFFFF:
                    return
                body = _recvn(c, n) if n < (1 << 20) else None   # the server's last word after our end of stream is no frame
                if body is None:
                    return
                got.update(body)
                total[0] += n

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        counter = 0
        for _ in range(1500):
            n = rng.randint(1, 9000)
            body = b"".join(struct.pack("!I", counter + i) for i in range(n // 4 + 1))[:n]
            counter += n // 4 + 1
            frame = struct.pack("!I", n) + body
            sent.update(body)
            for off in range(0, len(frame), 1777):       # many small writes: many chunks through the proxy
                c.sendall(frame[off:off + 1777])
        c.shutdown(socket.SHUT_WR)
        th.join(timeout=60)
        assert not th.is_alive()
        c.close()
    finally:
        px.stop()
        srv.sock.close()
    assert got.hexdigest() == sent.hexdigest() and total[0] > 1_000_000


def test_tls_names_and_certificates_are_unchanged(tmp_path):
    """A TLS client that verifies the server's certificate and name dials the proxy's port and completes the
    handshake with the SERVER's certificate: the proxy holds no key and changes no byte."""
    crypto = pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import datetime
    import ipaddress

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "relay-0")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("relay-0.example"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), True).sign(key, hashes.SHA256()))
    cp, kp = tmp_path / "c.pem", tmp_path / "k.pem"
    cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    kp.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    sctx.load_cert_chain(str(cp), str(kp))
    srv = _EchoServer(tls=sctx)
    lp = _free_port()
    px = _Proxy(tmp_path, [_link(lp, srv.port, 15.0, 15.0, jitter=2.0)])
    try:
        px.wait_listening(lp)
        cctx = ssl.create_default_context(cafile=str(cp))
        raw = socket.create_connection(("127.0.0.1", lp))
        t = time.monotonic()
        c = cctx.wrap_socket(raw, server_hostname="relay-0.example")
        hs_ms = (time.monotonic() - t) * 1000.0
        assert c.getpeercert(binary_form=True) == cert.public_bytes(serialization.Encoding.DER)
        body = os.urandom(70000)
        c.sendall(struct.pack("!I", len(body)) + body)
        assert _recvn(c, 4 + len(body))[4:] == body
        c.close()
        # one round trip for the TCP handshake that the proxy models, at least one for the TLS handshake
        assert hs_ms >= 60.0, hs_ms
    finally:
        px.stop()
        srv.sock.close()


def test_a_dead_destination_is_refused_and_comes_back(tmp_path):
    up = _free_port()
    lp = _free_port()
    px = _Proxy(tmp_path, [_link(lp, up, 10.0, 10.0)])
    try:
        time.sleep(0.6)
        with pytest.raises(OSError):                 # nothing listens upstream yet: the listener is closed
            socket.create_connection(("127.0.0.1", lp), timeout=1.0)
        srv = _EchoServer(port=up)
        px.wait_listening(lp)
        c = socket.create_connection(("127.0.0.1", lp))
        c.sendall(struct.pack("!I", 3) + b"abc")
        assert _recvn(c, 7) == struct.pack("!I", 3) + b"abc"
        srv.kill()                                   # the destination dies: its connections are reset ...
        c.settimeout(5.0)
        with pytest.raises(OSError):
            c.sendall(struct.pack("!I", 3) + b"abc")
            if not c.recv(7):
                raise ConnectionResetError("closed")
        c.close()
        # ... the next dial is reset and from then on dials are refused, as with nothing listening
        refused = 0
        end = time.monotonic() + 5.0
        while time.monotonic() < end and not refused:
            try:
                socket.create_connection(("127.0.0.1", lp), timeout=1.0).close()
                time.sleep(0.05)
            except OSError:
                refused += 1
        assert refused
        srv2 = _EchoServer(port=up)                  # and it is back when the destination is back
        px.wait_listening(lp)
        c = socket.create_connection(("127.0.0.1", lp))
        c.sendall(struct.pack("!I", 2) + b"ok")
        assert _recvn(c, 6) == struct.pack("!I", 2) + b"ok"
        c.close()
        srv2.sock.close()
    finally:
        stats = px.stop()
    assert stats["links"]["l"]["listener_closed"] >= 1 and stats["links"]["l"]["listener_opened"] >= 2


def test_a_half_closed_connection_stays_half_open(tmp_path):
    srv = _EchoServer()
    lp = _free_port()
    px = _Proxy(tmp_path, [_link(lp, srv.port, 20.0, 20.0)])
    try:
        px.wait_listening(lp)
        c = socket.create_connection(("127.0.0.1", lp))
        c.sendall(struct.pack("!I", 4) + b"data")
        c.shutdown(socket.SHUT_WR)
        assert _recvn(c, 8) == struct.pack("!I", 4) + b"data"
        assert _recvn(c, 4) == b"BYE!"                # written by the server AFTER it saw the end of the stream
        assert srv.eof_seen.is_set()
        c.close()
    finally:
        px.stop()
        srv.sock.close()


def test_links_added_to_the_file_are_served_without_a_restart(tmp_path):
    srv = _EchoServer()
    lp1, lp2 = _free_port(), _free_port()
    px = _Proxy(tmp_path, [_link(lp1, srv.port, 1.0, 1.0, name="a")])
    try:
        px.wait_listening(lp1)
        tmp = tmp_path / "links.tmp"
        tmp.write_text(json.dumps({"gen": 2, "links": [_link(lp1, srv.port, 1.0, 1.0, name="a"), _link(lp2, srv.port, 1.0, 1.0, name="b")]}))
        os.replace(tmp, px.cfg)
        px.wait_listening(lp2)
        assert json.loads((tmp_path / "links.json.ack.all").read_text())["gen"] == 2
    finally:
        px.stop()
        srv.sock.close()
