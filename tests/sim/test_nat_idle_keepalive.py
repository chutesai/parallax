"""A learner behind a home router: a connection the router forgot, and the keepalive that prevents it.

Real processes: a gRPC server in its own process (the product's generated services), the delay proxy in its
own process with its model of a router's address translation (a connection whose dialling side was silent
for 15 s is forgotten: every later byte is discarded, nothing is reset), and the product's relay client here.

What the external review said (section 6): the learner's relay client sets no keepalive, so home routers that
forget idle connections after 30 to 120 s leave it with dead connections. Measured here, scaled to 15 s:
  * against a server that sends no pings, CONFIRMED: after 25 s of silence the next request waits for its whole
    deadline and fails; with sealed ``relay_tier_policy.wide_area.keepalive_s`` it is answered in one round trip;
  * against a server with the RELAY's own options (it pings every client every 20 s: here 10 s, the same two
    thirds of the router's time) NOT confirmed: the client's answers to the relay's pings are outbound bytes
    and keep the mapping. The sealed keepalive is then what protects a learner whose router forgets sooner
    than the relay's 20 s.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("grpc")

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

NAT_IDLE_S = 15.0
SILENCE_S = 25.0
SEALED = {"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "keepalive_s": 10, "keepalive_timeout_s": 60}}}
PLAIN = {"relay_tier_policy": {"v": 1}}

SERVER = r"""
import sys, time
from concurrent import futures
import grpc
from mesh.runtime.backbone import dyn_pb2, dyn_pb2_grpc
class Probe(dyn_pb2_grpc.DynProbeServicer):
    def Probe(self, request, context):
        return dyn_pb2.StatusReply(status=0)
options = [("grpc.http2.min_recv_ping_interval_without_data_ms", 5000), ("grpc.http2.max_ping_strikes", 0),
           ("grpc.keepalive_permit_without_calls", 1)]
if sys.argv[2] == "pings":      # the relay's server options, its 20 s scaled to 10 s
    options += [("grpc.keepalive_time_ms", 10000), ("grpc.http2.min_ping_interval_without_data_ms", 5000),
                ("grpc.http2.max_pings_without_data", 0)]
server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=options)
dyn_pb2_grpc.add_DynProbeServicer_to_server(Probe(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
open(sys.argv[1], "w").write(str(port))
server.wait_for_termination()
"""


def _world(tmp_path, mode: str):
    port_file = tmp_path / f"port_{mode}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(SUP.REPO))
    server = subprocess.Popen([sys.executable, "-c", SERVER, str(port_file), mode], env=env, cwd=str(SUP.REPO),
                              stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    end = time.monotonic() + 30
    while not port_file.exists() or not port_file.read_text():
        assert server.poll() is None and time.monotonic() < end
        time.sleep(0.05)
    listen = SUP.free_port()
    proxy = SUP.Proxy(tmp_path, [{"name": "home", "listen": ["127.0.0.1", listen], "upstream": ["127.0.0.1", int(port_file.read_text())],
                                  "fwd_ms": 20.0, "rev_ms": 20.0, "nat_idle_s": NAT_IDLE_S}], name=f"links_{mode}")
    proxy.wait_listening(listen)
    return server, proxy, f"127.0.0.1:{listen}"


def _after_silence(endpoint: str, run_object) -> tuple[str, float]:
    """One request, SILENCE_S of nothing, one request with a 6 s deadline: its outcome and how long it took."""
    from mesh.participant import rpc as R

    client = R.client_factory(run_object)(endpoint) if hasattr(R, "client_factory") else R.DynRpcClient(endpoint)
    try:
        assert client.probe(b"auth", timeout_s=8.0).ok
        time.sleep(SILENCE_S)
        t = time.monotonic()
        try:
            outcome = "answered" if client.probe(b"auth", timeout_s=6.0).ok else "refused"
        except R.TransportFailure as exc:
            outcome = str(exc).rsplit(": ", 1)[-1]
        return outcome, time.monotonic() - t
    finally:
        client.close()


@pytest.fixture(autouse=True)
def _plain_channels(monkeypatch):
    for name in ("MESH_GRPC_TLS", "MESH_BACKBONE_DIAL_MAP"):
        monkeypatch.delenv(name, raising=False)


def test_with_the_sealed_keepalive_the_router_keeps_the_connection(tmp_path):
    server, proxy, endpoint = _world(tmp_path, "silent")
    try:
        outcome, took = _after_silence(endpoint, SEALED)
    finally:
        stats = proxy.stop()["links"]["home"]
        server.kill()
    print(f"sealed keepalive 10 s, router forgets after {NAT_IDLE_S:.0f} s: after {SILENCE_S:.0f} s of silence the request was "
          f"{outcome} in {took:.2f} s; connections forgotten: {stats['connections_forgotten_by_nat']}")
    assert outcome == "answered" and took < 1.0 and stats["connections_forgotten_by_nat"] == 0


def test_without_it_and_against_a_server_that_sends_no_pings_the_connection_is_dead_and_nobody_knows(tmp_path):
    server, proxy, endpoint = _world(tmp_path, "silent")
    try:
        outcome, took = _after_silence(endpoint, PLAIN)
    finally:
        stats = proxy.stop()["links"]["home"]
        server.kill()
    print(f"no keepalive, silent server: the request after the silence: {outcome} after {took:.2f} s; "
          f"connections forgotten: {stats['connections_forgotten_by_nat']}")
    assert outcome == "DEADLINE_EXCEEDED" and took > 5.5 and stats["connections_forgotten_by_nat"] == 1


def test_without_it_the_relay_s_own_pings_keep_the_connection(tmp_path):
    server, proxy, endpoint = _world(tmp_path, "pings")
    try:
        outcome, took = _after_silence(endpoint, PLAIN)
    finally:
        stats = proxy.stop()["links"]["home"]
        server.kill()
    print(f"no client keepalive, a server that pings as the relay does: {outcome} in {took:.2f} s; "
          f"connections forgotten: {stats['connections_forgotten_by_nat']}")
    assert outcome == "answered" and took < 1.0 and stats["connections_forgotten_by_nat"] == 0


def test_the_options_are_sealed_and_absent_by_default():
    from mesh.control import wide_area as W
    from mesh.participant import rpc as R

    assert W.keepalive_options(PLAIN) == [] and R.client_factory(PLAIN) is R.DynRpcClient
    assert dict(W.keepalive_options(SEALED)) == {"grpc.keepalive_time_ms": 10000, "grpc.keepalive_permit_without_calls": 1,
                                                 "grpc.http2.max_pings_without_data": 0, "grpc.keepalive_timeout_ms": 60000}
    for bad in ({"v": 1, "keepalive_s": 9}, {"v": 1, "keepalive_timeout_s": 301}):
        with pytest.raises(Exception):
            W.validate(bad)
