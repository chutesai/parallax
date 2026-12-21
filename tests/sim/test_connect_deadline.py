"""A learner 300 to 500 ms from its relay, and two relays 250 ms apart, connect: the sealed connection deadline.

Real processes: a relay stand-in (a TLS gRPC server with the product's generated services, its own process),
the delay proxy (its own process), and the product's own clients in this one: ``DynRpcClient`` (the learner's
relay client, mesh/participant/rpc.py) and ``RelayChannel`` (the relays' routes to each other,
mesh/runtime/backbone/dyn_relay/failover.py).

The defect (unpublished engineering notes item 1): both set ``grpc.min_reconnect_backoff_ms`` to 250 to reconnect quickly,
and the library uses that value as the time ONE connection attempt is given; TCP, TLS and the HTTP/2 opening
are three round trips. The fix: ``relay_tier_policy.wide_area.connect_deadline_ms`` (mesh/control/wide_area.py)
replaces that one value and leaves the wait between attempts alone.

On the tree before the fix the helpers below find no way to pass a sealed value, build the clients the old
way, and the first three tests fail for the stated reason (UNAVAILABLE at 300 ms; 2.3 s over 250 ms).
"""
from __future__ import annotations

import importlib.util
import inspect
import socket
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("grpc")
pytest.importorskip("cryptography")

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

SEALED = {"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "connect_deadline_ms": 5000}}}
NOT_SEALED = {"relay_tier_policy": {"v": 1}}


@pytest.fixture(scope="module")
def relay(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("relay")
    mp = pytest.MonkeyPatch()
    stand_in = SUP.RelayStandIn(tmp, (60, 250, 300, 500))
    mp.setenv("MESH_GRPC_TLS", "1")
    mp.setenv("MESH_GRPC_TLS_CA", str(stand_in.cert))
    for name in ("MESH_GRPC_TLS_CERT", "MESH_GRPC_TLS_KEY", "MESH_GRPC_TLS_SERVER_NAME", "MESH_GRPC_TLS_RUN_GENESIS_ID",
                 "MESH_BACKBONE_DIAL_MAP"):
        mp.delenv(name, raising=False)
    yield stand_in
    mp.undo()
    stand_in.stop()


def _learner_client(run_object, endpoint):
    """The learner's relay client for a run, built the way the product builds it for that run."""
    from mesh.participant import rpc as R

    factory = getattr(R, "client_factory", None)
    return (factory(run_object) if factory is not None else R.DynRpcClient)(endpoint)


def _probe_on_a_new_client(run_object, endpoint, timeout_s=8.0) -> str:
    from mesh.participant.rpc import TransportFailure

    client = _learner_client(run_object, endpoint)
    try:
        reply = client.probe(b"auth", timeout_s=timeout_s)
        return "OK" if reply.ok else reply.status.name
    except TransportFailure as exc:
        return str(exc).rsplit(": ", 1)[-1]
    finally:
        client.close()


def _relay_channel(run_object, target):
    from mesh.control import schema  # noqa: F401  (the relay package's import order)
    from mesh.runtime.backbone.dyn_relay import failover as F

    if "connect_deadline_ms" in inspect.signature(F.RelayChannel.__init__).parameters:
        from mesh.control import wide_area
        return F.RelayChannel(target, connect_deadline_ms=wide_area.value(run_object, "connect_deadline_ms"))
    return F.RelayChannel(target)


def test_a_learner_300_ms_from_its_relay_connects_when_the_deadline_is_sealed(relay):
    assert [_probe_on_a_new_client(SEALED, relay.endpoint(300)) for _ in range(3)] == ["OK"] * 3


def test_a_learner_500_ms_from_its_relay_connects_when_the_deadline_is_sealed(relay):
    assert [_probe_on_a_new_client(SEALED, relay.endpoint(500)) for _ in range(2)] == ["OK"] * 2


def test_a_relay_route_over_250_ms_is_ready_after_one_attempt_when_the_deadline_is_sealed(relay):
    """Relay_a to Relay_c is 230 ms. Three round trips and the proxy's opening round trip: 1.0 s; before, the
    first attempts were given up after 250, 250 and about 400 ms and the route was ready after 2.3 s."""
    channel = _relay_channel(SEALED, relay.endpoint(250))
    try:
        t = time.monotonic()
        assert channel.ready(time.monotonic() + 10.0) is True
        waited = time.monotonic() - t
    finally:
        channel.close()
    print(f"relay route over a 250 ms round trip, sealed connection deadline: ready after {waited:.2f} s")
    assert waited < 1.5, waited


def test_without_the_sealed_key_nothing_changes(relay):
    """Default-safe: the same client class, the same three options, and the same defect."""
    from mesh.participant import rpc as R
    from mesh.runtime.backbone.dyn_relay import failover as F

    assert R.client_factory(NOT_SEALED) is R.DynRpcClient and R.client_factory({}) is R.DynRpcClient
    assert F.reconnect_options(None) is F.RECONNECT_OPTIONS
    assert dict(F.RECONNECT_OPTIONS)["grpc.min_reconnect_backoff_ms"] == 250
    assert _probe_on_a_new_client(NOT_SEALED, relay.endpoint(60)) == "OK"
    assert _probe_on_a_new_client(NOT_SEALED, relay.endpoint(300)) == "UNAVAILABLE"


def test_the_wait_between_attempts_is_not_the_connection_deadline(relay):
    """A relay that is down and comes back is reached again within seconds (the reason the 250 was there):
    with 5 s sealed for one attempt, a refused connection is still tried again after a quarter of a second."""
    import grpc

    from mesh.participant import rpc as R
    from mesh.runtime.backbone import dyn_pb2

    port = SUP.free_port()
    client = R.client_factory(SEALED)(f"127.0.0.1:{port}")
    try:
        with pytest.raises(R.TransportFailure):
            client.probe(b"auth", timeout_s=1.0)            # nothing listens: refused, the channel backs off
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(8)
        listener.settimeout(4.0)
        t = time.monotonic()
        # wait_for_ready: the call waits for the channel's own next attempt instead of failing at once
        future = client._probe.Probe.future(dyn_pb2.Rpc(signed_rpc_auth=b"a", protocol_version=1), timeout=4.0,
                                            wait_for_ready=True)
        conn, _ = listener.accept()                         # the channel dialled again
        waited = time.monotonic() - t
        conn.close()
        listener.close()
        future.cancel()
    finally:
        client.close()
    print(f"a refused relay was dialled again after {waited:.2f} s with a 5 s connection deadline")
    assert waited < 2.0, waited
    assert grpc is not None


def test_the_sealed_block_is_closed_and_bounded():
    from mesh.control import wide_area as W
    from mesh.wire.status import DynError

    assert W.settings({}) is None and W.settings(NOT_SEALED) is None
    assert W.value(SEALED, "connect_deadline_ms") == 5000 and W.value(NOT_SEALED, "connect_deadline_ms") is None
    for bad in ({"v": 1}, {"v": 2, "connect_deadline_ms": 5000}, {"v": 1, "connect_deadline_ms": 999},
                {"v": 1, "connect_deadline_ms": 30001}, {"v": 1, "connect_deadline_ms": 5000.0},
                {"v": 1, "connect_deadline_ms": True}, {"v": 1, "connect_deadline_ms": 5000, "other": 1}, [], None):
        with pytest.raises(DynError):
            W.validate(bad)
    with pytest.raises(KeyError):
        W.value(SEALED, "no_such_field")
