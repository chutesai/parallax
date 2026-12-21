"""A learner measures its round trip to every relay and uses the nearest first.

Real processes: a relay stand-in (the product's generated services over TLS, its own process) behind the delay
proxy (its own process) with one listener per "relay": two near (20 and 24 ms), four far (80, 150, 250,
300 ms), and one whose relay is down. The product's module here: mesh/participant/relay_latency.py.

The defect (unpublished engineering notes item 4): nothing sent a learner to a near relay; a hash of its key chose among all
relays. With relays in four regions most learners then talk to another continent for every exchange.

On the tree before the fix ``first_relay`` below finds no measuring module and does what that tree did (the
rotation by key of the simulator's learner): 18 of 32 learners start on a far relay and the first test fails.
"""
from __future__ import annotations

import hashlib
import importlib.util
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("grpc")
pytest.importorskip("cryptography")

_spec = importlib.util.spec_from_file_location("support", Path(__file__).with_name("support.py"))
SUP = importlib.util.module_from_spec(_spec)
sys.modules["support"] = SUP
_spec.loader.exec_module(SUP)

RTTS = (20, 24, 80, 150, 250, 300)
BAND_MS = 25
SEALED = {"relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "relay_band_ms": BAND_MS}}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("relays")
    mp = pytest.MonkeyPatch()
    stand_in = SUP.RelayStandIn(tmp, RTTS)
    mp.setenv("MESH_GRPC_TLS", "1")
    mp.setenv("MESH_GRPC_TLS_CA", str(stand_in.cert))
    for name in ("MESH_GRPC_TLS_CERT", "MESH_GRPC_TLS_KEY", "MESH_GRPC_TLS_SERVER_NAME", "MESH_GRPC_TLS_RUN_GENESIS_ID",
                 "MESH_BACKBONE_DIAL_MAP"):
        mp.delenv(name, raising=False)
    dead = socket.socket()                      # a relay that is down: nothing accepts on its port
    dead.bind(("127.0.0.1", 0))
    yield {"by_rtt": {rtt: stand_in.endpoint(rtt) for rtt in RTTS}, "dead": f"127.0.0.1:{dead.getsockname()[1]}"}
    dead.close()
    mp.undo()
    stand_in.stop()


def _measured(world, key: bytes, *, with_dead: bool = False, keep=None):
    from mesh.participant import relay_latency as RL

    latency = RL.for_run(SEALED, key=key)
    endpoints = list(world["by_rtt"].values()) + ([world["dead"]] if with_dead else [])
    kept = RL.measure_endpoints(latency, endpoints, parallel=8, keep=keep)
    return latency, endpoints, kept


def first_relay(world, key: bytes) -> str:
    """The relay a learner with this key uses first."""
    endpoints = list(world["by_rtt"].values())
    try:
        from mesh.participant import relay_latency  # noqa: F401
    except ImportError:
        rot = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % len(endpoints)   # the rule before
        return endpoints[rot]
    latency, endpoints, _ = _measured(world, key)
    return latency.order(endpoints)[0]


def test_every_learner_starts_on_one_of_the_two_near_relays_and_they_share_them(world):
    near = {world["by_rtt"][20], world["by_rtt"][24]}
    firsts = [first_relay(world, b"learner-%d" % i) for i in range(32)]
    far = [e for e in firsts if e not in near]
    print(f"32 learners: {len(far)} start on a far relay; the two near relays got "
          f"{firsts.count(world['by_rtt'][20])} and {firsts.count(world['by_rtt'][24])}")
    assert not far, f"{len(far)} of 32 learners start on a relay 80 ms or more away"
    # 20 and 24 ms are one band of 25 ms: the key decides, so neither near relay takes every learner
    assert min(firsts.count(e) for e in near) >= 6


def test_the_measurement_is_the_round_trip_and_the_order_is_by_band(world):
    latency, endpoints, kept = _measured(world, b"k", with_dead=True, keep=lambda order: order[:3])
    got = {rtt: latency.rtt_ms(e) for rtt, e in world["by_rtt"].items()}
    print("measured ms: " + ", ".join(f"{rtt}: {v:.1f}" for rtt, v in got.items()))
    for rtt, v in got.items():
        assert rtt - 3 <= v <= rtt + 25, (rtt, v)
    order = latency.order(endpoints)
    assert set(order[:2]) == {world["by_rtt"][20], world["by_rtt"][24]}
    assert order[2:6] == [world["by_rtt"][r] for r in (80, 150, 250, 300)]
    assert order[6] == world["dead"] and latency.rtt_ms(world["dead"]) is None      # down: last
    assert set(kept) == set(order[:3])                                              # the others were closed
    for channel in kept.values():
        channel.close()


def test_a_failed_relay_goes_last_and_a_whole_band_nearer_one_is_named(world):
    latency, endpoints, _ = _measured(world, b"k2")
    near_a, near_b = latency.order(endpoints)[:2]
    far = world["by_rtt"][150]
    assert latency.nearer_than(near_a, endpoints) is None            # already nearest
    assert latency.nearer_than(near_b, endpoints) is None            # the same band: no move for a few ms
    assert latency.nearer_than(far, endpoints) == near_a             # whole bands farther: move back
    latency.note_failed(near_a)
    order = latency.order(endpoints)
    assert order[0] == near_b and order[-1] == near_a
    assert latency.nearer_than(near_a, endpoints) == near_b          # its own relay failed: the next nearest


def test_without_the_sealed_band_there_is_no_measurement():
    from mesh.participant import relay_latency as RL
    from mesh.control import wide_area as W

    assert RL.for_run({"relay_tier_policy": {"v": 1}}, key=b"k") is None and RL.for_run({}, key=b"k") is None
    for bad in ({"v": 1, "relay_band_ms": 4}, {"v": 1, "relay_probe_s": 9}, {"v": 1, "nearest_relays": 0}):
        with pytest.raises(Exception):
            W.validate(bad)
