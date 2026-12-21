"""A relay's first probe of a relay in another region is given the time a new connection needs.

The defect (the relay link sweep): ``peer_alive`` gives its first Ping 0.25 s whenever little more than one
query window is left, and the grant shard balance probes with 0.4 s. A first request on a new connection over a
230 ms link (Relay_a to Relay_c) is answered after about four round trips, 0.92 s: the far relay is skipped as a
candidate and never chosen to take a shard. Sealed ``relay_tier_policy.wide_area.peer_probe_ms`` is the floor.

Real processes: a relay stand-in behind the delay proxy at 230 ms, and the product's ``RelayChannel``.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

grpc = pytest.importorskip("grpc")
pytest.importorskip("cryptography")

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

SEALED = {"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "connect_deadline_ms": 5000, "peer_probe_ms": 2000}}}


@pytest.fixture(scope="module")
def far_relay(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("relay")
    mp = pytest.MonkeyPatch()
    stand_in = SUP.RelayStandIn(tmp, (230,))
    mp.setenv("MESH_GRPC_TLS", "1")
    mp.setenv("MESH_GRPC_TLS_CA", str(stand_in.cert))
    for name in ("MESH_GRPC_TLS_CERT", "MESH_GRPC_TLS_KEY", "MESH_GRPC_TLS_SERVER_NAME", "MESH_GRPC_TLS_RUN_GENESIS_ID",
                 "MESH_BACKBONE_DIAL_MAP"):
        mp.delenv(name, raising=False)
    yield stand_in.endpoint(230)
    mp.undo()
    stand_in.stop()


def _first_probe(endpoint, run_object, usual_s: float) -> tuple[bool, float]:
    """A first probe of a relay on a new channel, given the time the product gives it for this run."""
    from mesh.control import schema  # noqa: F401
    from mesh.runtime.backbone.dyn_relay import failover as F

    runtime = SimpleNamespace(ro=run_object)
    floor = F.probe_floor_s(runtime) if hasattr(F, "probe_floor_s") else 0.0
    channel = F.RelayChannel(endpoint, connect_deadline_ms=5000)
    t = time.monotonic()
    try:
        return bool(channel.probe(time.monotonic() + max(usual_s, floor))), time.monotonic() - t
    except (grpc.RpcError, grpc.FutureTimeoutError):
        return False, time.monotonic() - t
    finally:
        channel.close()


def test_a_relay_230_ms_away_answers_its_first_probe_with_the_sealed_floor(far_relay):
    for usual in (0.25, 0.4):                  # peer_alive's least first Ping; the shard balance's probe
        ok, took = _first_probe(far_relay, SEALED, usual)
        print(f"first probe of a relay 230 ms away, usual time {usual} s, sealed floor 2 s: answered={ok} after {took:.2f} s")
        assert ok and 0.6 < took < 2.0


def test_without_the_sealed_floor_it_is_judged_unreachable(far_relay):
    from mesh.runtime.backbone.dyn_relay import failover as F

    assert F.probe_floor_s(SimpleNamespace(ro={"relay_tier_policy": {"v": 1}})) == .25
    assert _first_probe(far_relay, {"relay_tier_policy": {"v": 1}}, 0.4)[0] is False


def test_the_first_ping_time_is_the_old_formula_with_a_floor():
    from mesh.runtime.backbone.dyn_relay import failover as F

    for remaining, window in ((10.0, 5.0), (5.3, 5.0), (5.0, 5.0), (0.4, 5.0), (30.0, 2.5)):
        old = min(remaining / 2, max(.25, remaining - window - .25))
        assert F.first_ping_timeout(remaining / 2, remaining, window, .25) == old
        assert F.first_ping_timeout(remaining / 2, remaining, window, 2.0) == min(remaining / 2, max(2.0, remaining - window - .25))
