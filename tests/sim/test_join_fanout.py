"""A learner 300 ms from six relays opens its connections together, not one after the other.

Real processes: a relay stand-in (the product's generated services over TLS, its own process), the delay
proxy with six listeners of 300 ms round trip (its own process), and the product's own clients here: the trunk
lane's channels (mesh/runtime/backbone/trunk_transport.py) and the relay pool's clients
(mesh/participant/session.py, mesh/participant/rpc.py).

The defect (unpublished engineering notes, the join's round trips): every first use of a relay built its connection
when it got there, one relay after the other: three round trips each plus the proxy's opening round trip,
so first contact with R relays cost about 4 R round trips of waiting. With sealed
``relay_tier_policy.wide_area.join_fanout`` they are opened together.

On the tree before the fix the helpers below find nothing to open connections together with and do what
that tree does (first use, in order): the two timing tests fail for that reason.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("grpc")
pytest.importorskip("cryptography")

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

RELAYS = 6
RTT_MS = 300
SEALED = {"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "connect_deadline_ms": 5000, "join_fanout": 8}}}


@pytest.fixture(scope="module")
def relays(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("relays")
    mp = pytest.MonkeyPatch()
    stand_in = SUP.RelayStandIn(tmp, (), extra_links=[
        {"name": f"relay{i}", "fwd_ms": RTT_MS / 2, "rev_ms": RTT_MS / 2} for i in range(RELAYS)])
    mp.setenv("MESH_GRPC_TLS", "1")
    mp.setenv("MESH_GRPC_TLS_CA", str(stand_in.cert))
    for name in ("MESH_GRPC_TLS_CERT", "MESH_GRPC_TLS_KEY", "MESH_GRPC_TLS_SERVER_NAME", "MESH_GRPC_TLS_RUN_GENESIS_ID",
                 "MESH_BACKBONE_DIAL_MAP"):
        mp.delenv(name, raising=False)
    yield [stand_in.endpoint(f"relay{i}") for i in range(RELAYS)]
    mp.undo()
    stand_in.stop()


def test_the_trunk_lane_reaches_six_relays_in_the_time_of_one(relays):
    """One Ping on each of six relays: 6 x (connect 4 round trips + 1) = 9 s one after the other; opened
    together 1.2 s, then six Pings of one round trip each."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import trunk_transport as TT

    stubs = TT._Stubs(relays)
    try:
        t = time.monotonic()
        opener = getattr(TT, "open_channels", None)
        if opener is not None:
            stubs.adopt(opener(relays, parallel=8))
        opened = time.monotonic() - t
        for i in range(RELAYS):
            stubs.stub_at(i).Ping(pb.PingRequest(), timeout=10.0)
        took = time.monotonic() - t
    finally:
        stubs.close()
    print(f"six relays at {RTT_MS} ms: channels opened in {opened:.2f} s, first Ping on each done after {took:.2f} s")
    assert took < 1.5 + RELAYS * 0.36, took          # 3.66 s; one after the other: 9 s


def test_the_pool_s_clients_are_connected_together_before_the_first_request(relays):
    """Three relay clients (a pool's primary and two standbys) and one Probe on each."""
    from mesh.participant import rpc as R
    from mesh.participant import session as SS

    pool = SS.RelayPool.__new__(SS.RelayPool)       # the part of the pool that holds clients, without a relay set
    pool._lock, pool._clients, pool._closed = threading.RLock(), {}, False
    factory = getattr(R, "client_factory", None)
    pool._rpc_factory = factory(SEALED) if factory is not None else R.DynRpcClient
    three = relays[:3]
    try:
        t = time.monotonic()
        if hasattr(pool, "_open_together"):
            pool._open_together(three, 8, 10.0)
        firsts = []
        for endpoint in three:
            t1 = time.monotonic()
            try:
                assert pool._client(endpoint).probe(b"auth", timeout_s=8.0).ok
            except R.TransportFailure as exc:       # the tree before the sealed connection deadline
                pytest.fail(f"probe failed: {exc}")
            firsts.append(time.monotonic() - t1)
        took = time.monotonic() - t
    finally:
        for client in pool._clients.values():
            client.close()
    print(f"three pool clients at {RTT_MS} ms: one Probe on each done after {took:.2f} s; the Probes took "
          + ", ".join(f"{x:.2f}" for x in firsts) + " s")
    assert took < 1.5 + 3 * 0.36, took               # 2.58 s; one after the other: 4.5 s
    assert max(firsts) < 0.6, firsts                 # every first request found its connection up


def test_without_the_sealed_field_the_pool_builds_its_clients_on_first_use(relays):
    """Default-safe: no thread, no connection before a request needs one."""
    from mesh.control import wide_area as W
    from mesh.participant import session as SS
    import inspect

    assert W.value({"relay_tier_policy": {"v": 1}}, "join_fanout") is None
    assert W.value(SEALED, "join_fanout") == 8
    assert inspect.signature(SS.RelayPool.__init__).parameters["fanout"].default == 0
    for bad in (1, 17, 8.0, True):
        with pytest.raises(Exception):
            W.validate({"v": 1, "join_fanout": bad})
