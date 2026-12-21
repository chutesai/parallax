"""The TLS run-binding check is never skipped: not for a peer that was down when the channel was made, and
not for a peer on a link so slow that the 3 s probe times out.

The defect (the external review's section 6, mesh/runtime/backbone/tls.py): ``make_grpc_channel`` checks the
peer certificate's run binding with a probe connection of its own before it returns the channel; when the probe
could not reach the peer (refused, or timed out after 3 s) it logged "deferred" and returned a plain channel,
and nothing ever checked that channel again. A learner far away or behind a stalled uplink therefore got
channels whose peer certificate was verified against the run's authority only, not against the run.

Real TLS servers, the delay proxy in its own process, the product's channel factory.
On the tree before the fix the two "refused" tests fail: the request is ANSWERED by a server whose
certificate is bound to another run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from concurrent import futures
from pathlib import Path

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc, tls as btls

_spec = importlib.util.spec_from_file_location(
    "support", Path(__file__).resolve().parents[1] / "sim" / "support.py")
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

RUN_A = hashlib.sha256(b"lat-run-a").digest()
RUN_B = hashlib.sha256(b"lat-run-b").digest()


class _Ping(pb_grpc.BackboneServicer):
    def Ping(self, request, context):
        return pb.PingResponse(serving_uuid="answered")


def _pki(tmp_path: Path):
    """One authority; a server certificate bound to run A, one bound to run B, a client certificate (run A)."""
    ca = btls.generate_run_ca(tmp_path / "ca", run_genesis_id=RUN_A)
    def leaf(name, run):
        return btls.issue_run_cert(tmp_path / name, name=name, role="relay", run_genesis_id=run,
                                   ca_cert_path=Path(ca["ca_cert_path"]), ca_key_path=Path(ca["ca_key_path"]),
                                   san_ips=["127.0.0.1"])
    return ca, leaf("server-a", RUN_A), leaf("server-b", RUN_B), leaf("client-a", RUN_A)


def _serve(cert, ca, port: int = 0):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_BackboneServicer_to_server(_Ping(), server)
    port = btls.add_grpc_server_port(server, f"127.0.0.1:{port}", tls_override=True, cert_path=cert["cert_path"],
                                     key_path=cert["key_path"], ca_path=ca["ca_cert_path"], require_client_auth=True)
    server.start()
    return server, port


def _channel(target, ca, client):
    return btls.make_grpc_channel(target, tls_override=True, ca_path=ca["ca_cert_path"], cert_path=client["cert_path"],
                                  key_path=client["key_path"], expected_run_genesis_id=RUN_A)


def _ping(channel, timeout=8.0) -> str:
    try:
        return pb_grpc.BackboneStub(channel).Ping(pb.PingRequest(), timeout=timeout, wait_for_ready=True).serving_uuid
    except grpc.RpcError as exc:
        return f"{exc.code().name}: {exc.details()}"


def test_a_peer_that_was_down_when_the_channel_was_made_is_still_checked_and_refused(tmp_path):
    ca, _server_a, server_b, client = _pki(tmp_path)
    port = SUP.free_port()
    channel = _channel(f"127.0.0.1:{port}", ca, client)          # nothing listens: the probe is refused
    server, _ = _serve(server_b, ca, port)                        # a server of ANOTHER run comes up there
    try:
        answers = [_ping(channel, timeout=5.0) for _ in range(3)]
    finally:
        channel.close()
        server.stop(0)
    print("answers from a server bound to another run:", answers)
    assert all("REFUSED_TLS_RUN_BINDING" in a and a.startswith("UNAUTHENTICATED") for a in answers), answers


def test_a_peer_that_was_down_and_is_of_this_run_is_checked_once_and_then_answers(tmp_path):
    ca, server_a, _server_b, client = _pki(tmp_path)
    port = SUP.free_port()
    channel = _channel(f"127.0.0.1:{port}", ca, client)
    first = _ping(channel, timeout=1.0)                           # still down: unavailable, as before
    server, _ = _serve(server_a, ca, port)
    try:
        time.sleep(0.3)
        answers = [_ping(channel) for _ in range(3)]
    finally:
        channel.close()
        server.stop(0)
    assert first.startswith(("UNAVAILABLE", "DEADLINE_EXCEEDED")), first
    assert answers == ["answered"] * 3, answers


def test_a_probe_that_timed_out_on_a_slow_link_does_not_leave_the_channel_unchecked(tmp_path):
    """1.8 s round trip: the 3 s probe times out (two round trips), the channel's own connection (given 20 s)
    comes up. The server's certificate is bound to another run: no request may be answered."""
    ca, _server_a, server_b, client = _pki(tmp_path)
    server, port = _serve(server_b, ca)
    listen = SUP.free_port()
    proxy = SUP.Proxy(tmp_path, [{"name": "slow", "listen": ["127.0.0.1", listen], "upstream": ["127.0.0.1", port],
                                  "fwd_ms": 900.0, "rev_ms": 900.0}])
    proxy.wait_listening(listen)
    try:
        t = time.monotonic()
        channel = _channel(f"127.0.0.1:{listen}", ca, client)
        made_after = time.monotonic() - t
        answers = [_ping(channel, timeout=14.0), _ping(channel, timeout=14.0)]
        channel.close()
    finally:
        proxy.stop()
        server.stop(0)
    print(f"channel made after {made_after:.1f} s (the probe's time-out); answers: {answers}")
    assert made_after > 2.5
    assert "answered" not in answers, answers


def test_a_reachable_peer_is_checked_before_the_channel_exists_as_before(tmp_path):
    ca, server_a, server_b, client = _pki(tmp_path)
    good, port_a = _serve(server_a, ca)
    bad, port_b = _serve(server_b, ca)
    try:
        channel = _channel(f"127.0.0.1:{port_a}", ca, client)
        assert type(channel).__module__.startswith("grpc._channel"), "no interceptor on a channel checked at creation"
        assert _ping(channel) == "answered"
        channel.close()
        with pytest.raises(RuntimeError, match="REFUSED_TLS_RUN_BINDING"):
            _channel(f"127.0.0.1:{port_b}", ca, client)
    finally:
        good.stop(0)
        bad.stop(0)
