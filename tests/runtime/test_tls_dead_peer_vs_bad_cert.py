"""Tests distinguishing dead/unreachable TLS peers from certificate/identity failures.

Verifies:
1. When a real gRPC TLS server is STOPPED (connection refused), both
   ``make_grpc_channel`` and ``make_grpc_aio_channel`` return a lazy secure
   channel instead of raising ``REFUSED_TLS_RUN_BINDING``; subsequent RPCs
   fail with ordinary retryable ``grpc.RpcError`` (``UNAVAILABLE``).
2. A real failover/relay-rotation caller (``RelayChannel`` and
   ``TrunkTransport``-style rotation over ``[stopped_relay, live_relay]``)
   rotates past the dead TLS relay cleanly and succeeds against the live TLS
   relay.
3. When a real TLS server presents a certificate signed by the wrong CA or
   bound to the wrong ``run_genesis_id``, both ``make_grpc_channel`` and
   ``make_grpc_aio_channel`` fail closed with ``REFUSED_TLS_RUN_BINDING``.
"""
from __future__ import annotations

import asyncio
from concurrent import futures
import hashlib
from pathlib import Path

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc, tls as btls
from mesh.runtime.backbone.dyn_relay.failover import RelayChannel


class _PingServicer(pb_grpc.BackboneServicer):
    def Ping(self, request, context):
        return pb.PingResponse(serving_uuid="srv-live-tls")


def _start_tls_server(cert_path: str, key_path: str, ca_path: str, *, require_client_auth: bool = True):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_BackboneServicer_to_server(_PingServicer(), server)
    port = btls.add_grpc_server_port(
        server,
        "127.0.0.1:0",
        tls_override=True,
        cert_path=cert_path,
        key_path=key_path,
        ca_path=ca_path,
        require_client_auth=require_client_auth,
    )
    server.start()
    return server, port


def _make_pki(tmp_path: Path, run_id: bytes, prefix: str = "a"):
    ca = btls.generate_run_ca(tmp_path / f"ca_{prefix}", run_genesis_id=run_id)
    srv = btls.issue_run_cert(
        tmp_path / f"srv_{prefix}",
        name=f"relay-{prefix}",
        role="relay",
        run_genesis_id=run_id,
        ca_cert_path=Path(ca["ca_cert_path"]),
        ca_key_path=Path(ca["ca_key_path"]),
        san_ips=["127.0.0.1"],
    )
    cli = btls.issue_run_cert(
        tmp_path / f"cli_{prefix}",
        name=f"client-{prefix}",
        role="relay",
        run_genesis_id=run_id,
        ca_cert_path=Path(ca["ca_cert_path"]),
        ca_key_path=Path(ca["ca_key_path"]),
        san_ips=["127.0.0.1"],
    )
    return ca, srv, cli


def test_stopped_real_tls_server_yields_retryable_grpc_error_not_fatal_channel_error(tmp_path: Path):
    run_a = hashlib.sha256(b"tls-dead-peer-run-a").digest()
    ca, srv_cert, cli_cert = _make_pki(tmp_path, run_a, "a")

    # 1. Start a real TLS server, verify sync + async RPCs work while it is up.
    server, port = _start_tls_server(srv_cert["cert_path"], srv_cert["key_path"], ca["ca_cert_path"])
    target = f"127.0.0.1:{port}"
    try:
        with btls.make_grpc_channel(
            target,
            tls_override=True,
            ca_path=ca["ca_cert_path"],
            cert_path=cli_cert["cert_path"],
            key_path=cli_cert["key_path"],
            expected_run_genesis_id=run_a,
        ) as ch:
            reply = pb_grpc.BackboneStub(ch).Ping(pb.PingRequest(), timeout=3.0)
            assert reply.serving_uuid == "srv-live-tls"
    finally:
        # 2. Stop the real TLS server completely (port is now closed -> ConnectionRefusedError).
        server.stop(0.2).wait(2.0)

    # 3. Sync channel creation to the stopped server MUST succeed lazily (NOT raise RuntimeError).
    ch_dead = btls.make_grpc_channel(
        target,
        tls_override=True,
        ca_path=ca["ca_cert_path"],
        cert_path=cli_cert["cert_path"],
        key_path=cli_cert["key_path"],
        expected_run_genesis_id=run_a,
    )
    try:
        with pytest.raises(grpc.RpcError) as exc_info:
            pb_grpc.BackboneStub(ch_dead).Ping(pb.PingRequest(), timeout=1.5)
        assert exc_info.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
    finally:
        ch_dead.close()

    # 4. Async channel creation to the stopped server MUST also succeed lazily.
    async def _check_aio_dead():
        ch_aio = btls.make_grpc_aio_channel(
            target,
            tls_override=True,
            ca_path=ca["ca_cert_path"],
            cert_path=cli_cert["cert_path"],
            key_path=cli_cert["key_path"],
            expected_run_genesis_id=run_a,
        )
        try:
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await pb_grpc.BackboneStub(ch_aio).Ping(pb.PingRequest(), timeout=1.5)
            assert exc_info.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
        finally:
            await ch_aio.close()

    asyncio.run(_check_aio_dead())


def test_relay_rotation_and_failover_channel_survive_dead_tls_relay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run_a = hashlib.sha256(b"tls-failover-run-a").digest()
    ca, srv_cert, cli_cert = _make_pki(tmp_path, run_a, "f")

    dead_srv, dead_port = _start_tls_server(srv_cert["cert_path"], srv_cert["key_path"], ca["ca_cert_path"])
    dead_srv.stop(0.2).wait(2.0)
    live_srv, live_port = _start_tls_server(srv_cert["cert_path"], srv_cert["key_path"], ca["ca_cert_path"])

    monkeypatch.setenv(btls.ENV_GRPC_TLS, "1")
    monkeypatch.setenv(btls.ENV_GRPC_TLS_CA, ca["ca_cert_path"])
    monkeypatch.setenv(btls.ENV_GRPC_TLS_CERT, cli_cert["cert_path"])
    monkeypatch.setenv(btls.ENV_GRPC_TLS_KEY, cli_cert["key_path"])
    monkeypatch.setenv(btls.ENV_GRPC_TLS_RUN_GENESIS_ID, run_a.hex())

    try:
        # RelayChannel (used by failover) must instantiate against a dead relay without raising RuntimeError.
        rc = RelayChannel(f"127.0.0.1:{dead_port}")
        try:
            with rc.borrow() as ch:
                with pytest.raises(grpc.RpcError):
                    pb_grpc.BackboneStub(ch).Ping(pb.PingRequest(), timeout=1.5)
        finally:
            rc.close()

        # _Stubs (used by TrunkTransport) must rotate past the dead TLS relay to the live TLS relay.
        from mesh.runtime.backbone.trunk_transport import _Stubs

        stubs = _Stubs([f"127.0.0.1:{dead_port}", f"127.0.0.1:{live_port}"])
        try:
            with pytest.raises(grpc.RpcError):
                stubs.stub().Ping(pb.PingRequest(), timeout=1.5)
            stubs.rotate()
            reply = stubs.stub().Ping(pb.PingRequest(), timeout=2.0)
            assert reply.serving_uuid == "srv-live-tls"
        finally:
            stubs.close()
    finally:
        live_srv.stop(0.2).wait(2.0)


def test_wrong_ca_and_wrong_run_cert_remain_fatal_on_sync_and_async_channels(tmp_path: Path):
    run_a = hashlib.sha256(b"tls-bad-cert-run-a").digest()
    run_b = hashlib.sha256(b"tls-bad-cert-run-b").digest()
    ca_a, srv_a, cli_a = _make_pki(tmp_path, run_a, "good")
    ca_other, srv_other, _cli_other = _make_pki(tmp_path, run_a, "wrongca")

    # Server signed by CA A for run_a
    srv1, port1 = _start_tls_server(srv_a["cert_path"], srv_a["key_path"], ca_a["ca_cert_path"])
    # Server signed by a DIFFERENT CA (wrong cert trust chain)
    srv2, port2 = _start_tls_server(
        srv_other["cert_path"], srv_other["key_path"], ca_other["ca_cert_path"], require_client_auth=False
    )
    try:
        # 1. Wrong run_genesis_id against CA-A server -> fatal REFUSED_TLS_RUN_BINDING (sync & async)
        with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
            btls.make_grpc_channel(
                f"127.0.0.1:{port1}",
                tls_override=True,
                ca_path=ca_a["ca_cert_path"],
                cert_path=cli_a["cert_path"],
                key_path=cli_a["key_path"],
                expected_run_genesis_id=run_b,
            )

        # 2. Wrong CA certificate on server 2 -> fatal REFUSED_TLS_RUN_BINDING (sync & async)
        with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
            btls.make_grpc_channel(
                f"127.0.0.1:{port2}",
                tls_override=True,
                ca_path=ca_a["ca_cert_path"],
                cert_path=cli_a["cert_path"],
                key_path=cli_a["key_path"],
                expected_run_genesis_id=run_a,
            )

        async def _check_aio_fatal():
            with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
                btls.make_grpc_aio_channel(
                    f"127.0.0.1:{port1}",
                    tls_override=True,
                    ca_path=ca_a["ca_cert_path"],
                    cert_path=cli_a["cert_path"],
                    key_path=cli_a["key_path"],
                    expected_run_genesis_id=run_b,
                )
            with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
                btls.make_grpc_aio_channel(
                    f"127.0.0.1:{port2}",
                    tls_override=True,
                    ca_path=ca_a["ca_cert_path"],
                    cert_path=cli_a["cert_path"],
                    key_path=cli_a["key_path"],
                    expected_run_genesis_id=run_a,
                )

        asyncio.run(_check_aio_fatal())
    finally:
        srv1.stop(0.2).wait(2.0)
        srv2.stop(0.2).wait(2.0)
