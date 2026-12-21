"""What the latency shim found about connection set-up over a wide area link.

Two channel option sets of the product set ``grpc.min_reconnect_backoff_ms`` to 250: the learner's relay client
(mesh/participant/rpc.py, DynRpcClient) and the relays' failover routes (mesh/runtime/backbone/dyn_relay/failover.py,
RECONNECT_OPTIONS). In the gRPC core that value is ALSO the time a connection attempt (TCP and TLS handshakes
together) is given on its first try, so two to three round trips must fit in 250 ms; where exactly the limit
lies differs between versions of the library. With gRPC 1.86.1 on the shared Linux host the simulator's learners
93 ms from their relay connected and those at 115 ms and more never did (an unpublished measurement, the first 256 rung with
regions); with gRPC 1.80.0 on the Mac 90 ms already fails. The tests use 60 ms (connects with both) and 130 ms
(connects with neither). The first test states what a public
learner needs and is marked as an expected failure for as long as the product has the value; the others pin the
mechanism: the same link connects with the core's default, and a channel that is KEPT connects on a later attempt
(the core gives each next attempt longer), which is why trusted processes that keep their channels get through.
"""
from __future__ import annotations

import datetime
import inspect
import ipaddress
import json
import re
import socket
import subprocess
import sys
import time
from concurrent import futures
from pathlib import Path

import pytest

grpc = pytest.importorskip("grpc")
pytest.importorskip("cryptography")

REPO = Path(__file__).resolve().parents[2]
PROXY = REPO / "ops" / "launch" / "fine3" / "wan_shim" / "delay_proxy.py"


def _learner_channel_options() -> list[tuple[str, int]]:
    """The reconnect options the learner's relay client is built with, read from its source."""
    from mesh.participant import rpc as R

    src = inspect.getsource(R.DynRpcClient.__init__)
    return [(k, int(v)) for k, v in re.findall(r'\("(grpc\.[a-z_]+_ms)",\s*(\d+)\)', src)]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def link(tmp_path_factory):
    """A TLS gRPC server on 127.0.0.1 and delay proxies in front of it: 60, 130 and 250 ms round trips."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    tmp = tmp_path_factory.mktemp("grpc_link")
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "relay")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), True).sign(key, hashes.SHA256()))
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())

    handler = grpc.method_handlers_generic_handler("t.Echo", {
        "Call": grpc.unary_unary_rpc_method_handler(lambda req, ctx: req)})
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    server.add_generic_rpc_handlers((handler,))
    port = server.add_secure_port("127.0.0.1:0", grpc.ssl_server_credentials([(key_pem, cert_pem)]))
    server.start()
    ports = {rtt: _free_port() for rtt in (60, 130, 250)}
    cfg = tmp / "links.json"
    cfg.write_text(json.dumps({"gen": 1, "links": [
        {"name": f"rtt{rtt}", "listen": ["127.0.0.1", p], "upstream": ["127.0.0.1", port], "fwd_ms": rtt / 2, "rev_ms": rtt / 2}
        for rtt, p in ports.items()]}))
    proxy = subprocess.Popen([sys.executable, "-u", str(PROXY), "--config", str(cfg)], stdout=(tmp / "proxy.log").open("wb"),
                             stderr=subprocess.STDOUT)
    end = time.monotonic() + 15
    for p in ports.values():
        while True:
            try:
                socket.create_connection(("127.0.0.1", p), timeout=0.3).close()
                break
            except OSError:
                assert time.monotonic() < end and proxy.poll() is None
                time.sleep(0.05)
    yield {"ports": ports, "creds": grpc.ssl_channel_credentials(root_certificates=cert_pem)}
    proxy.terminate()
    proxy.wait(timeout=10)
    server.stop(0)


def _fresh_call(link, rtt: int, options, *, timeout: float = 6.0, wait_for_ready: bool = False) -> str:
    """One call on a NEW channel (what a client does that builds its relay client again for every try)."""
    ch = grpc.secure_channel(f"127.0.0.1:{link['ports'][rtt]}", link["creds"], options=list(options) + [("grpc.use_local_subchannel_pool", 1)])
    try:
        ch.unary_unary("/t.Echo/Call")(b"x", timeout=timeout, wait_for_ready=wait_for_ready)
        return "OK"
    except grpc.RpcError as exc:
        return exc.code().name
    finally:
        ch.close()


def test_the_product_still_sets_the_value_this_file_is_about():
    from mesh.runtime.backbone.dyn_relay import failover

    assert ("grpc.min_reconnect_backoff_ms", 250) in _learner_channel_options()
    assert ("grpc.min_reconnect_backoff_ms", 250) in failover.RECONNECT_OPTIONS


def test_a_learner_60_ms_from_its_relay_connects(link):
    assert [_fresh_call(link, 60, _learner_channel_options()) for _ in range(3)] == ["OK"] * 3


@pytest.mark.xfail(strict=True, reason="mesh/participant/rpc.py gives a connection attempt 250 ms (grpc.min_reconnect_backoff_ms): "
                                       "a learner 130 ms from its relay never connects on a new channel; an unpublished measurement, 256 rung")
def test_a_learner_130_ms_from_its_relay_connects(link):
    assert [_fresh_call(link, 130, _learner_channel_options()) for _ in range(3)] == ["OK"] * 3


def test_the_same_link_connects_with_the_core_default(link):
    opts = [(k, v) for k, v in _learner_channel_options() if k != "grpc.min_reconnect_backoff_ms"]
    assert [_fresh_call(link, 130, opts) for _ in range(3)] == ["OK"] * 3
    assert _fresh_call(link, 250, opts) == "OK"


def test_a_kept_channel_gets_through_on_a_later_attempt(link):
    """The relays' failover routes keep their channel: the core gives every next attempt longer, so a 250 ms link
    (Relay_a to Relay_c is 230) connects, late. Measured here: how long the first call waits."""
    from mesh.runtime.backbone.dyn_relay import failover

    t = time.monotonic()
    assert _fresh_call(link, 250, failover.RECONNECT_OPTIONS, timeout=20.0, wait_for_ready=True) == "OK"
    waited = time.monotonic() - t
    print(f"first call on a kept channel over a 250 ms round trip with the relays' reconnect options: {waited:.2f} s")
    assert waited > 0.75      # at least one attempt was given up before one fitted; a direct connect takes 0.75 s
