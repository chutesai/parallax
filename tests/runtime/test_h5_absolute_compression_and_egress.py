"""Review finding H5: serving an absolute to a caller that asks for the compressed
form, and the per-caller egress meter.

Before the fix:
* every ``TrunkFetchAbsolute`` that asked for zstd compressed the whole absolute
  again (no cache), with whatever library the host has even when the run seals
  ``publication_zstd_library``;
* the meter kept addresses and caller-named node ids in ONE bounded table, so a
  caller naming 65,537 node ids evicted another address's count and alarm;
* a read was checked against the budget before it was served and counted after,
  so reads in flight together all passed the check;
* one IPv6 network is as many addresses as its owner likes.

Real here: the real relay (``serve``) with its durable store and its real trunk
home holding a real absolute; the readers are a SEPARATE process
(tests/runtime/_absolute_reader.py).  One fault is injected in the
concurrent-read test: the home's read of the absolute is slowed by 0.3 s (a slow
disk), which is what makes reads overlap.

NOT changed: trunk reads stay public (no signature on a read); the meter counts
by address.  That is the design the meter's own module states.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mesh.runtime.backbone import trunk_egress as E
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.trunk_syncer import zblob as ZB

REPO = Path(__file__).resolve().parents[2]
RUN = "run-sec-h5"
MIB = 1 << 20


def _reader(endpoint: str, **kw) -> dict:
    argv = [sys.executable, str(REPO / "tests/runtime/_absolute_reader.py"), "--endpoint", endpoint, "--run-id", RUN]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run(argv, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr[-2000:]
    return [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")][-1]


@pytest.fixture()
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))

    def attach(lth):
        ro = {"run_id": RUN, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True, **lth}}
        svc.dyn_dispatcher = SimpleNamespace(
            context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
            close_store_when_idle=lambda store: store.close(),
        )

    def put(raw: bytes, version: int = 7):
        svc._run(RUN)
        ack = svc.trunk_home().put_absolute(
            RUN, 0, version, hashlib.blake2b(raw, digest_size=16).hexdigest(), raw, term=1, replicate=False, from_peer=True)
        assert ack["accepted"], ack

    try:
        yield SimpleNamespace(endpoint=ep, svc=svc, attach=attach, put=put)
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def test_an_absolute_is_compressed_once_and_with_the_sealed_library(relay, monkeypatch):
    rng = np.random.default_rng(2)
    raw = (rng.standard_normal(400_000) * 0.05).astype(np.float32).astype("<f2").tobytes()
    library = ZB.library_identity()
    relay.attach({"publication_zstd_level": 3, "publication_zstd_library": library})
    relay.put(raw)
    calls = []
    real_wrap = ZB.wrap

    def counting_wrap(inner, level, library=""):          # observes the real call, changes nothing
        calls.append((len(inner), int(level), str(library)))
        return real_wrap(inner, level, library)

    monkeypatch.setattr(ZB, "wrap", counting_wrap)
    out = _reader(relay.endpoint, streams=4, rounds=3, accept_zstd=1)
    assert out["served"] == 12 and not out["other"], out
    assert out["bytes"] < 12 * len(raw)                     # the compressed form was served
    assert len(calls) == 1, calls                           # twelve reads, one compression
    assert calls[0] == (len(raw), 3, library), calls        # with the library the run seals


def test_a_newer_absolute_is_compressed_again_and_the_cache_stays_bounded(relay, monkeypatch):
    rng = np.random.default_rng(3)
    relay.attach({"publication_zstd_level": 3})
    calls = []
    real_wrap = ZB.wrap
    monkeypatch.setattr(ZB, "wrap", lambda inner, level, library="": (calls.append(len(inner)), real_wrap(inner, level, library))[1])
    for version in range(7, 13):
        raw = (rng.standard_normal(50_000 + version) * 0.05).astype(np.float32).astype("<f2").tobytes()
        relay.put(raw, version)
        out = _reader(relay.endpoint, streams=2, rounds=1, accept_zstd=1)
        assert out["served"] == 2 and not out["other"], out
    assert len(calls) == 6, calls
    cache_dir = Path(relay.svc.config.store_path).parent / "absolute_zstd_cache"
    assert cache_dir.is_dir() and len(list(cache_dir.iterdir())) <= 4


def test_reads_in_flight_together_are_counted_before_they_are_served(relay):
    raw = os.urandom(900_000)                                # does not compress; 0.86 MiB
    relay.attach({"relay_egress_budget": {"v": 1, "mib_per_learner_hour": 1, "mib_per_address_hour": 1, "refuse": True}})
    relay.put(raw)
    home = relay.svc.trunk_home()
    real_absolute = home.absolute

    def slow_absolute(*a, **kw):                             # injected fault: a slow disk
        if kw.get("want_payload", True):
            time.sleep(0.3)
        return real_absolute(*a, **kw)

    home.absolute = slow_absolute
    out = _reader(relay.endpoint, streams=12, rounds=1)
    assert not out["other"], out
    # budget 1 MiB an hour for the address: the first read is served (0 so far), the second too
    # (0.86 MiB so far), every other one is refused
    assert out["served"] <= 2 and out["refused"] >= 10, out
    assert out["bytes"] <= 2 * len(raw), out


def _meter(**kw):
    now = [1000.0]
    return E.EgressMeter(bytes_per_learner_hour=1 * MIB, bytes_per_address_hour=1 * MIB, refuse=True,
                         clock=lambda: now[0], **kw), now


def test_naming_seventy_thousand_node_ids_cannot_evict_an_address(relay):
    meter, _now = _meter()
    victim = E.caller_keys("ipv4:198.51.100.7:4000", "")
    meter.add(victim, 2 * MIB)
    assert meter.refuse_now(victim) == "egress_budget:addr:ipv4:198.51.100.7"
    for i in range(70_000):
        meter.add(E.caller_keys("ipv4:203.0.113.9:5000", str(i)), 1)
    assert meter.refuse_now(victim) == "egress_budget:addr:ipv4:198.51.100.7"
    snap = meter.snapshot()
    assert snap["callers"] <= 2 * E._MAX_CALLERS


def test_an_address_over_its_budget_is_not_evicted_by_new_addresses(monkeypatch):
    monkeypatch.setattr(E, "_MAX_CALLERS", 64)
    meter, _now = _meter()
    victim = E.caller_keys("ipv4:198.51.100.7:4000", "")
    meter.add(victim, 2 * MIB)
    for i in range(1000):
        meter.add((f"addr:ipv4:10.9.{i // 250}.{i % 250}",), 100)
    assert meter.refuse_now(victim) is not None
    assert meter.snapshot()["callers"] <= 2 * 64


def test_addresses_of_one_ipv6_network_share_one_budget():
    a = E.caller_keys("ipv6:[2001:db8:1:2:aaaa:bbbb:cccc:1]:5000", "")
    b = E.caller_keys("ipv6:[2001:db8:1:2:1111:2222:3333:9]:6000", "")
    c = E.caller_keys("ipv6:[2001:db8:1:3::9]:6000", "")
    assert a == b and a != c
    assert E.caller_keys("ipv6:[::1]:6000", "") == ("addr:ipv6:0:0:0:0",)
    assert E.caller_keys("ipv4:192.0.2.9:4000", "77") == ("node:77@ipv4:192.0.2.9", "addr:ipv4:192.0.2.9")


def test_admit_checks_and_counts_in_one_step():
    meter, _now = _meter()
    keys = E.caller_keys("ipv4:198.51.100.7:4000", "")
    assert meter.admit(keys, 900_000) is None
    assert meter.admit(keys, 900_000) is None                # 0.86 MiB so far: not over
    assert meter.admit(keys, 900_000) == "egress_budget:addr:ipv4:198.51.100.7"
    assert meter.counters["refused"] == 1 and meter.counters["reads"] == 2
