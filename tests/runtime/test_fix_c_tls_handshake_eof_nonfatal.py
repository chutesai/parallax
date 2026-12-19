"""Failing-first tests for Fix C: only certificate verification failure and wrong run are fatal
on TLS channel creation; EOF during handshake, non-TLS bytes, stalled peer, and connection
refused all yield a lazy secure channel so retry and failover loops work.
"""
from __future__ import annotations

import asyncio
import hashlib
import socket
import threading
from concurrent import futures
from pathlib import Path

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc, tls as btls


class _PingServicer(pb_grpc.BackboneServicer):
    def Ping(self, request, context):
        return pb.PingResponse(serving_uuid="ok")


def _make_pki(tmp_path: Path, run_id: bytes, tag: str):
    ca = btls.generate_run_ca(tmp_path / f"ca_{tag}", run_genesis_id=run_id)
    srv = btls.issue_run_cert(
        tmp_path / f"srv_{tag}",
        name=f"relay-{tag}",
        role="relay",
        run_genesis_id=run_id,
        ca_cert_path=Path(ca["ca_cert_path"]),
        ca_key_path=Path(ca["ca_key_path"]),
        san_ips=["127.0.0.1"],
    )
    cli = btls.issue_run_cert(
        tmp_path / f"cli_{tag}",
        name=f"client-{tag}",
        role="trunk_home",
        run_genesis_id=run_id,
        ca_cert_path=Path(ca["ca_cert_path"]),
        ca_key_path=Path(ca["ca_key_path"]),
        san_ips=["127.0.0.1"],
        is_server=False,
        is_client=True,
    )
    return ca, srv, cli


class _TcpFaultListener:
    """Real TCP socket listener injecting handshake EOF, plaintext bytes, or stall."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._held: list[socket.socket] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self.mode == "eof":
                try:
                    conn.close()
                except OSError:
                    pass
            elif self.mode == "plaintext":
                try:
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                except OSError:
                    pass
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
            elif self.mode == "stall":
                self._held.append(conn)

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        for c in self._held:
            try:
                c.close()
            except OSError:
                pass
        self._thread.join(timeout=2.0)


@pytest.mark.parametrize("mode", ["eof", "plaintext"])
def test_handshake_eof_and_plaintext_yield_lazy_channel_sync_and_async(tmp_path: Path, mode: str):
    run_id = hashlib.sha256(f"fix-c-{mode}".encode()).digest()
    ca, _srv, cli = _make_pki(tmp_path, run_id, mode)
    listener = _TcpFaultListener(mode)
    target = f"127.0.0.1:{listener.port}"
    try:
        # Sync channel must NOT raise RuntimeError: REFUSED_TLS_RUN_BINDING
        ch = btls.make_grpc_channel(
            target,
            tls_override=True,
            ca_path=ca["ca_cert_path"],
            cert_path=cli["cert_path"],
            key_path=cli["key_path"],
            expected_run_genesis_id=run_id,
        )
        try:
            with pytest.raises(grpc.RpcError):
                pb_grpc.BackboneStub(ch).Ping(pb.PingRequest(), timeout=1.5)
        finally:
            ch.close()

        # Async channel must also NOT raise RuntimeError: REFUSED_TLS_RUN_BINDING
        async def _check_aio():
            ch_aio = btls.make_grpc_aio_channel(
                target,
                tls_override=True,
                ca_path=ca["ca_cert_path"],
                cert_path=cli["cert_path"],
                key_path=cli["key_path"],
                expected_run_genesis_id=run_id,
            )
            try:
                with pytest.raises(grpc.aio.AioRpcError):
                    await pb_grpc.BackboneStub(ch_aio).Ping(pb.PingRequest(), timeout=1.5)
            finally:
                await ch_aio.close()

        asyncio.run(_check_aio())
    finally:
        listener.close()


def test_cert_verification_failure_and_wrong_run_remain_fatal(tmp_path: Path):
    run_a = hashlib.sha256(b"fix-c-run-a").digest()
    run_b = hashlib.sha256(b"fix-c-run-b").digest()
    ca_a, srv_a, cli_a = _make_pki(tmp_path, run_a, "a")
    ca_other, srv_other, _ = _make_pki(tmp_path, run_a, "other")

    srv1 = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_BackboneServicer_to_server(_PingServicer(), srv1)
    port1 = btls.add_grpc_server_port(
        srv1, "127.0.0.1:0", tls_override=True,
        cert_path=srv_a["cert_path"], key_path=srv_a["key_path"], ca_path=ca_a["ca_cert_path"],
        require_client_auth=False,
    )
    srv1.start()

    srv2 = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_BackboneServicer_to_server(_PingServicer(), srv2)
    port2 = btls.add_grpc_server_port(
        srv2, "127.0.0.1:0", tls_override=True,
        cert_path=srv_other["cert_path"], key_path=srv_other["key_path"], ca_path=ca_other["ca_cert_path"],
        require_client_auth=False,
    )
    srv2.start()
    try:
        # Wrong run_genesis_id -> fatal
        with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
            btls.make_grpc_channel(
                f"127.0.0.1:{port1}", tls_override=True,
                ca_path=ca_a["ca_cert_path"], cert_path=cli_a["cert_path"], key_path=cli_a["key_path"],
                expected_run_genesis_id=run_b,
            )
        # Wrong CA -> fatal SSLCertVerificationError -> REFUSED_TLS_RUN_BINDING
        with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
            btls.make_grpc_channel(
                f"127.0.0.1:{port2}", tls_override=True,
                ca_path=ca_a["ca_cert_path"], cert_path=cli_a["cert_path"], key_path=cli_a["key_path"],
                expected_run_genesis_id=run_a,
            )
    finally:
        srv1.stop(0.2).wait(2.0)
        srv2.stop(0.2).wait(2.0)
