"""A caller at its START waits for its relay's TLS run-binding check instead of ending.

What happened (store lane, rehearsal ``84a4a8f8b_n32_sr_move_merged``, 2026-12-19): trunk home 1 exited at
start with ``TrunkTransportError ... TLS run binding not verified yet (SSLError)``. Since ``4165ab8fe`` a channel
whose first probe could not reach the peer refuses every request until the peer's certificate has passed the
check (right: before, such a channel was never checked). But the refusal is immediate, and the trunk
transport's three attempts (0.5 s, 1 s apart) are over about 2 s after the home opened its channel: a relay
that listens three seconds later, or whose first handshake failed, ended the home.

Real TLS sockets, the product's channel factory and the product's trunk transport (``RelaySyncerTransport``),
used as the home uses it at its start: ``wait_run_binding`` first, then the first request.
On the tree before the fix the transport has no such wait and the first request is made at once.
"""
from __future__ import annotations

import hashlib
import socket
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc, tls as btls
from mesh.runtime.backbone import trunk_transport as tt

RUN_A = hashlib.sha256(b"test-tlsprobe-run-a").digest()
RUN_B = hashlib.sha256(b"test-tlsprobe-run-b").digest()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Relay(pb_grpc.BackboneServicer):
    """Counts what reaches it: every request of any method (the interceptor) and each Ping."""

    def __init__(self) -> None:
        self.received: list[tuple[str, float]] = []

    def Ping(self, request, context):
        return pb.PingResponse(serving_uuid="answered")


class _Count(grpc.ServerInterceptor):
    def __init__(self, relay: _Relay) -> None:
        self.relay = relay

    def intercept_service(self, continuation, details):
        self.relay.received.append((str(details.method), time.monotonic()))
        return continuation(details)


def _pki(tmp_path: Path):
    ca = btls.generate_run_ca(tmp_path / "ca", run_genesis_id=RUN_A)

    def leaf(name, run):
        return btls.issue_run_cert(tmp_path / name, name=name, role="relay", run_genesis_id=run,
                                   ca_cert_path=Path(ca["ca_cert_path"]), ca_key_path=Path(ca["ca_key_path"]),
                                   san_ips=["127.0.0.1"])
    return ca, leaf("server-a", RUN_A), leaf("server-b", RUN_B), leaf("client-a", RUN_A)


def _serve(cert, ca, port: int):
    relay = _Relay()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), interceptors=[_Count(relay)])
    pb_grpc.add_BackboneServicer_to_server(relay, server)
    btls.add_grpc_server_port(server, f"127.0.0.1:{port}", tls_override=True, cert_path=cert["cert_path"],
                              key_path=cert["key_path"], ca_path=ca["ca_cert_path"], require_client_auth=True)
    server.start()
    return server, relay


class _Later:
    """A relay that starts listening ``after_s`` from now (its own thread)."""

    def __init__(self, cert, ca, port: int, after_s: float) -> None:
        self.server = self.relay = None
        self.listening_at = 0.0

        def run():
            time.sleep(after_s)
            self.server, self.relay = _serve(cert, ca, port)
            self.listening_at = time.monotonic()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.thread.join(timeout=30)
        if self.server is not None:
            self.server.stop(0)


@pytest.fixture()
def tls_lane(tmp_path, monkeypatch):
    """The trunk lane's TLS as a process has it: from the environment its launcher gave it."""
    ca, server_a, server_b, client = _pki(tmp_path)
    monkeypatch.setenv("MESH_GRPC_TLS", "1")
    monkeypatch.setenv("MESH_GRPC_TLS_CA", str(ca["ca_cert_path"]))
    monkeypatch.setenv("MESH_GRPC_TLS_CERT", str(client["cert_path"]))
    monkeypatch.setenv("MESH_GRPC_TLS_KEY", str(client["key_path"]))
    monkeypatch.setenv("MESH_GRPC_TLS_RUN_GENESIS_ID", RUN_A.hex())
    return ca, server_a, server_b


def _transport(port: int) -> tt.RelaySyncerTransport:
    return tt.RelaySyncerTransport([f"127.0.0.1:{port}"], run_id="ab" * 16, holder_id=101, timeout_s=10.0)


def _gate(transport):
    channel = next(iter(transport._stubs._channels.values()))
    return getattr(channel, "_mesh_run_binding_gate", None)


def _start_as_a_home_does(transport, bound_s: float) -> str:
    """What ``Home.__init__`` does with its transport: the wait (where the tree has one), then the first request."""
    wait = getattr(transport, "wait_run_binding", None)
    if wait is not None:
        wait(bound_s)
    return transport._call(lambda stub: stub.Ping(pb.PingRequest(), timeout=5.0), what="first request").serving_uuid


def test_a_relay_that_listens_three_seconds_after_the_first_probe_is_verified_and_the_first_request_waits_for_it(tls_lane):
    ca, server_a, _ = tls_lane
    port = _free_port()
    transport = _transport(port)
    later = _Later(server_a, ca, port, after_s=3.0)
    started = time.monotonic()
    try:
        answer = _start_as_a_home_does(transport, bound_s=30.0)       # before the fix: TrunkTransportError after ~1.5 s
        took = time.monotonic() - started
        gate = _gate(transport)
        assert answer == "answered"
        assert gate is not None and gate.verified and gate.probes >= 2, "the channel was made before the relay listened"
        assert 2.5 < took < 15.0, took
        # one request reached the relay, and only after it listened (the wait itself sends none)
        assert [m.rsplit("/", 1)[-1] for m, _ in later.relay.received] == ["Ping"], later.relay.received
        assert later.relay.received[0][1] >= later.listening_at
        assert transport.metrics.get("run_binding_probes_at_start", 0) >= 1
    finally:
        transport.close()
        later.stop()


def test_a_port_that_accepts_but_does_not_speak_tls_yet_is_waited_for_as_in_the_rehearsal(tls_lane):
    """The rehearsal's error was ``(SSLError)``: the port answered, the handshake failed. Here the port is held
    for 2.5 s by a listener that answers every connection with bytes that are not TLS; then the relay has it."""
    ca, server_a, _ = tls_lane
    port = _free_port()
    stop = threading.Event()
    got: list[bytes] = []
    lsock = socket.socket()
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(("127.0.0.1", port))
    lsock.listen(16)
    lsock.settimeout(0.1)

    def not_tls():
        while not stop.is_set():
            try:
                conn, _ = lsock.accept()
            except OSError:
                continue
            with conn:
                conn.settimeout(1.0)
                try:
                    got.append(conn.recv(4096))
                    conn.sendall(b"not ready\r\n\r\n")
                except OSError:
                    pass
        lsock.close()
    thread = threading.Thread(target=not_tls, daemon=True)
    thread.start()
    transport = _transport(port)
    server = None
    result: dict = {}

    def swap():
        time.sleep(2.5)
        stop.set()
        thread.join(timeout=5)
        result["server"], result["relay"] = _serve(server_a, ca, port)
    swapper = threading.Thread(target=swap, daemon=True)
    swapper.start()
    try:
        answer = _start_as_a_home_does(transport, bound_s=30.0)
        swapper.join(timeout=10)
        server = result.get("server")
        assert answer == "answered"
        assert _gate(transport).verified
        # what the not-yet-relay received: handshake records of the probes only (0x16), never a request
        assert got and all(chunk[:1] in (b"\x16", b"") for chunk in got), [c[:8] for c in got]
        assert [m.rsplit("/", 1)[-1] for m, _ in result["relay"].received] == ["Ping"]
    finally:
        stop.set()
        swapper.join(timeout=10)
        transport.close()
        if result.get("server") is not None:
            result["server"].stop(0)


def test_a_relay_of_another_run_that_comes_up_is_refused_at_once_and_never_tried_again(tls_lane):
    ca, _, server_b = tls_lane
    port = _free_port()
    transport = _transport(port)
    later = _Later(server_b, ca, port, after_s=2.0)          # a certificate bound to ANOTHER run
    started = time.monotonic()
    try:
        with pytest.raises(tt.TrunkTransportError, match="REFUSED_TLS_RUN_BINDING") as caught:
            _start_as_a_home_does(transport, bound_s=30.0)
        took = time.monotonic() - started
        assert took < 10.0, f"refused only after {took:.1f} s: not at once (the bound is 30 s)"
        assert "run_genesis_id" in str(caught.value) or "run" in str(caught.value).lower()
        gate = _gate(transport)
        assert gate.refused is not None and not gate.verified
        probes = gate.probes
        # not retried into use: every later request and every later wait is refused without another probe
        for _ in range(3):
            with pytest.raises(tt.TrunkTransportError, match="REFUSED_TLS_RUN_BINDING"):
                transport._call(lambda stub: stub.Ping(pb.PingRequest(), timeout=5.0), what="later request")
        with pytest.raises(tt.TrunkTransportError, match="REFUSED_TLS_RUN_BINDING"):
            transport.wait_run_binding(5.0)
        assert gate.probes == probes
        assert later.relay.received == [], f"a relay of another run received requests: {later.relay.received}"
    finally:
        transport.close()
        later.stop()


def test_a_relay_that_never_comes_up_ends_the_wait_at_the_bound_with_a_named_refusal_and_nothing_was_sent(tls_lane):
    port = _free_port()
    transport = _transport(port)
    started = time.monotonic()
    try:
        with pytest.raises(tt.TrunkTransportError, match="REFUSED_RELAY_NOT_VERIFIED_AT_START") as caught:
            _start_as_a_home_does(transport, bound_s=3.0)
        took = time.monotonic() - started
        assert 2.8 < took < 6.0, took
        assert f"127.0.0.1:{port}" in str(caught.value) and "within 3 s" in str(caught.value), str(caught.value)
        gate = _gate(transport)
        assert not gate.verified and gate.refused is None and gate.probes >= 3
        # the channel is still unusable: a request is refused, not sent
        with pytest.raises(grpc.RpcError) as later:
            pb_grpc.BackboneStub(next(iter(transport._stubs._channels.values()))).Ping(pb.PingRequest(), timeout=2.0)
        assert later.value.code() == grpc.StatusCode.UNAVAILABLE and "not verified yet" in later.value.details()
    finally:
        transport.close()


def test_a_relay_that_was_up_when_the_channel_was_made_costs_no_wait_and_no_probe(tls_lane):
    ca, server_a, _ = tls_lane
    port = _free_port()
    server, relay = _serve(server_a, ca, port)
    transport = _transport(port)
    try:
        started = time.monotonic()
        assert transport.wait_run_binding(30.0) == 0
        assert time.monotonic() - started < 3.0
        assert _gate(transport) is None, "no gate on a channel that was checked when it was made"
        assert _start_as_a_home_does(transport, 30.0) == "answered"
        assert [m.rsplit("/", 1)[-1] for m, _ in relay.received] == ["Ping"]
    finally:
        transport.close()
        server.stop(0)


def test_without_tls_on_the_lane_the_wait_does_nothing(monkeypatch):
    for key in ("MESH_GRPC_TLS", "MESH_GRPC_TLS_CA", "MESH_GRPC_TLS_CERT", "MESH_GRPC_TLS_KEY", "MESH_GRPC_TLS_RUN_GENESIS_ID"):
        monkeypatch.delenv(key, raising=False)
    transport = _transport(_free_port())
    try:
        started = time.monotonic()
        assert transport.wait_run_binding(30.0) == 0
        assert time.monotonic() - started < 2.0
    finally:
        transport.close()
