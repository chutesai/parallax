"""Shared by the latency lane's tests (tests/sim/test_lat_*.py): real processes around a delay proxy.

Run as a program it is a relay stand-in in its own process: a TLS gRPC server with the product's generated
``DynProbe`` and ``Backbone`` services (Probe answers status 0; Ping answers), nothing else:

    python support.py serve <dir>      writes <dir>/server.port, serves until killed

It holds no key of a run and decides nothing: the tests that use it are about connections and time limits.
"""
from __future__ import annotations

import datetime
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROXY = REPO / "ops" / "launch" / "fine3" / "wan_shim" / "delay_proxy.py"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_cert(tmp: Path) -> tuple[Path, Path]:
    """A self-signed certificate for 127.0.0.1 (its own authority): ``(cert.pem, key.pem)``."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "relay")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), True).sign(key, hashes.SHA256()))
    cp, kp = tmp / "cert.pem", tmp / "key.pem"
    cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    kp.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    return cp, kp


class Proxy:
    """The delay proxy in its own process."""

    def __init__(self, tmp: Path, links: list[dict], name: str = "links") -> None:
        self.cfg = tmp / f"{name}.json"
        self.stats = tmp / f"{name}.stats.json"
        self.cfg.write_text(json.dumps({"gen": 1, "links": links}))
        self.log = (tmp / f"{name}.proxy.log").open("wb")
        self.proc = subprocess.Popen([sys.executable, "-u", str(PROXY), "--config", str(self.cfg), "--stats", str(self.stats)],
                                     stdout=self.log, stderr=subprocess.STDOUT)

    def wait_listening(self, port: int, timeout: float = 15.0) -> None:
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
        self.log.close()
        return json.loads(self.stats.read_text())


class RelayStandIn:
    """This file's ``serve`` program in its own process, and delay proxy listeners in front of it."""

    def __init__(self, tmp: Path, rtts_ms=(), *, extra_links=()) -> None:
        self.tmp = tmp
        self.cert, self.key = make_cert(tmp)
        self.log = (tmp / "server.log").open("wb")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
        self.proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "serve", str(tmp)],
                                     stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
        end = time.monotonic() + 30
        while not (tmp / "server.port").exists():
            assert self.proc.poll() is None and time.monotonic() < end, "the relay stand-in did not start"
            time.sleep(0.05)
        self.port = int((tmp / "server.port").read_text())
        self.ports = {rtt: free_port() for rtt in rtts_ms}
        links = [{"name": f"rtt{rtt}", "listen": ["127.0.0.1", p], "upstream": ["127.0.0.1", self.port],
                  "fwd_ms": rtt / 2, "rev_ms": rtt / 2} for rtt, p in self.ports.items()]
        for spec in extra_links:
            spec = dict(spec)
            self.ports[spec["name"]] = port = free_port()
            links.append({**spec, "listen": ["127.0.0.1", port], "upstream": ["127.0.0.1", self.port]})
        self.proxy = Proxy(tmp, links) if links else None
        for p in self.ports.values():
            self.proxy.wait_listening(p)

    def endpoint(self, link) -> str:
        return f"127.0.0.1:{self.ports[link]}"

    def stop(self) -> dict:
        stats = self.proxy.stop() if self.proxy is not None else {}
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.log.close()
        return stats


def _serve(tmp: Path) -> int:
    from concurrent import futures

    import grpc

    from mesh.runtime.backbone import backbone_pb2, backbone_pb2_grpc, dyn_pb2, dyn_pb2_grpc

    class Probe(dyn_pb2_grpc.DynProbeServicer):
        def Probe(self, request, context):
            return dyn_pb2.StatusReply(status=0, retry_after_ms=0, body=b"")

    class Backbone(backbone_pb2_grpc.BackboneServicer):
        def Ping(self, request, context):
            return backbone_pb2.PingResponse(serving_uuid="stand-in", uptime_s=1)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    dyn_pb2_grpc.add_DynProbeServicer_to_server(Probe(), server)
    backbone_pb2_grpc.add_BackboneServicer_to_server(Backbone(), server)
    creds = grpc.ssl_server_credentials([((tmp / "key.pem").read_bytes(), (tmp / "cert.pem").read_bytes())])
    port = server.add_secure_port("127.0.0.1:0", creds)
    server.start()
    (tmp / "server.port.tmp").write_text(str(port))
    os.replace(tmp / "server.port.tmp", tmp / "server.port")
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "serve":
        sys.exit(_serve(Path(sys.argv[2])))
    sys.exit(2)
