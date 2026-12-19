"""Review finding H1: a relay checks who is calling before it does expensive work
for that caller.

Before the fix:
* ``TrunkSubmitEnvelope`` read the whole upload and, under the sealed compact
  offer coding, expanded it (three decompressions and a rebuild whose temporary
  arrays were many times the expanded size) BEFORE it looked at the caller's
  signed header.  A caller with no key at all could make a relay do that.
* ``TrunkPutAbsolute`` and ``TrunkPutCheckpoint`` took one of the relay's four
  large-payload slots and read (or wrote to disk) the whole body before they
  checked the home's signed header; ``TrunkPublishVersion`` buffered the blob
  first.  A few header-only streams from a caller with no key held every slot.
* expanding a compact frame allocated 64-bit temporaries for every 16-bit position.

Real here: the real relay (``serve``) with its durable store and trunk home, and
the relay's own trunk auth verifier in its required mode with one registered
home key.  The attacker is a SEPARATE process holding no key
(tests/runtime/_trunk_attacker.py).

What is NOT claimed: the learner's signature covers the content ids of the
EXPANDED frames, so the signature itself cannot be checked before the expansion
without a change of what the learner signs.  What is checked before the
expansion is everything in the signed header that needs no packet bytes (see
``trunk_submit_precheck.py``); the signature is checked right after, as before.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control.cache_budget import relay_memory_gate
from mesh.runtime.backbone import csrc_compact as CC
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone.server import BackboneConfig, serve
from tests.runtime._trunk_attacker import big_canonical_frame

REPO = Path(__file__).resolve().parents[2]
RUN = "run-sec-h1"


def _attacker(endpoint: str, mode: str, **kw):
    argv = [sys.executable, str(REPO / "tests/runtime/_trunk_attacker.py"),
            "--endpoint", endpoint, "--run-id", RUN, "--mode", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.Popen(argv, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(proc) -> dict:
    out, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err[-2000:]
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")][-1]


@pytest.fixture()
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    ro = {"run_id": RUN, "trunk_authority": "legacy_home",
          "legacy_trunk_home": {"expert_lane": True, "offer_coding": "compact1"}}
    svc.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
        close_store_when_idle=lambda store: store.close(),
    )
    home_pub = bytes(SigningKey(b"\x07" * 32).verify_key)
    svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(require_auth=True, home_pubkeys={0: home_pub})
    assert svc._trunk_offer_coding_sealed(RUN)
    try:
        yield SimpleNamespace(endpoint=ep, svc=svc)
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def _metric(svc, name: str) -> float:
    with svc._metrics_lock:
        return float(svc._metrics.get(name, 0.0))


@pytest.mark.parametrize("mode", ["put_absolute", "put_checkpoint", "publish_blob"])
def test_home_upload_without_the_homes_signature_is_refused_before_the_body_and_holds_no_slot(relay, mode):
    gate = relay_memory_gate()
    peak = [0]
    stop = threading.Event()

    def watch():
        while not stop.wait(0.05):
            peak[0] = max(peak[0], int(gate._active))

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        out = _result(_attacker(relay.endpoint, mode, streams=6, pause_s=8.0))
    finally:
        stop.set()
        t.join(timeout=2.0)
    calls = out["calls"]
    assert len(calls) == 6
    assert all(c["accepted"] is False and "auth_rejected" in c["reason"] for c in calls), calls
    # every refusal arrived while the attacker was still holding its body back
    assert max(c["elapsed_s"] for c in calls) < 5.0, calls
    # and none of the six streams ever held one of the relay's large-payload slots
    assert peak[0] == 0, peak


def test_compact_offer_from_a_caller_with_no_key_is_refused_without_being_expanded(relay):
    out = _result(_attacker(relay.endpoint, "submit_compact", expand_mib=16, pause_s=0.0))
    (call,) = out["calls"]
    (sizes,) = out["sizes"]
    assert sizes["expanded_bytes"] > 100 * sizes["wire_bytes"]
    assert call["accepted"] is False and "auth_rejected" in call["reason"], call
    assert _metric(relay.svc, "trunk_env_frames_expanded") == 0
    assert _metric(relay.svc, "trunk_env_auth_rejected") == 1


def test_offer_from_a_caller_with_no_key_is_refused_on_its_header_before_the_body_is_read(relay):
    out = _result(_attacker(relay.endpoint, "submit_compact", expand_mib=4, pause_s=8.0))
    (call,) = out["calls"]
    assert call["accepted"] is False and "auth_rejected" in call["reason"], call
    assert call["elapsed_s"] < 5.0, call


def test_expanding_a_compact_frame_allocates_a_small_multiple_of_its_size():
    frame = big_canonical_frame(4000)                      # about 20 MiB, 8.2 million positions
    coded = CC.compact(frame, verify=False)
    assert coded is not None and len(coded) * 100 < len(frame)
    tracemalloc.start()
    try:
        out = CC.expand(coded, max_bytes=len(frame))
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out == frame
    assert peak <= 3.5 * len(frame), f"peak {peak} bytes for a frame of {len(frame)} ({peak / len(frame):.1f}x)"
