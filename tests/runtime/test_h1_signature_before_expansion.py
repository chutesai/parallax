"""Review finding H1, the part the first fix left open: a relay checks the AUTHOR'S
SIGNATURE before it expands a compact offer frame.

The learner's offer signature covers the content ids of the frames it built, which
the relay only has after expansion.  Under the sealed compact coding the learner now
also signs the frames as uploaded, and the relay checks that signature on the bytes
it received before it expands anything.  Before this, a caller whose signed header
passed the checks that need no packet bytes (a learner build that did not sign the
upload, or anyone replaying a header it had seen) still made the relay expand first.

Real here: the real relay (``serve``) with its durable store and trunk home, the
relay's own trunk auth verifier in its required mode with the learner's key
admitted, the kit's signer.  The learner is a SEPARATE process
(tests/runtime/_compact_offer_client.py) holding one key.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import open_admission as OA
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone.server import BackboneConfig, serve

REPO = Path(__file__).resolve().parents[2]
RUN = "run-sec-h1-wire"
SEED = b"\x31" * 32


def _learner(relay, mode: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run(
        [sys.executable, str(REPO / "tests/runtime/_compact_offer_client.py"), "--endpoint", relay.endpoint,
         "--run-id", RUN, "--mode", mode, "--seed-file", str(relay.seed_file)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120,
    )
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
    ro = {"run_id": RUN, "trunk_authority": "legacy_home",
          "legacy_trunk_home": {"expert_lane": True, "offer_coding": "compact1"}}
    svc.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
        close_store_when_idle=lambda store: store.close(),
    )
    pub = OA.public_from_seed(SEED)
    svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(
        require_auth=True, admitted_nodes={TA.node_id_for_pubkey(pub): pub})
    seed_file = tmp_path / "learner.seed"
    seed_file.write_bytes(SEED)
    try:
        yield SimpleNamespace(endpoint=ep, svc=svc, seed_file=seed_file)
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def _metric(svc, name: str) -> float:
    with svc._metrics_lock:
        return float(svc._metrics.get(name, 0.0))


def test_an_honest_compact_offer_is_expanded_and_accepted(relay):
    out = _learner(relay, "honest")
    assert out["built_bytes"] > 20 * out["wire_bytes"]
    assert out["accepted"] is True, out
    assert _metric(relay.svc, "trunk_env_frames_expanded") == 1


def test_a_compact_offer_whose_upload_the_author_did_not_sign_is_not_expanded(relay):
    out = _learner(relay, "no_wire_sig")
    assert out["accepted"] is False and "auth_rejected" in out["reason"], out
    assert _metric(relay.svc, "trunk_env_frames_expanded") == 0


def test_another_body_under_a_real_signed_header_is_not_expanded(relay):
    out = _learner(relay, "swapped_body")
    assert out["accepted"] is False and "auth_rejected" in out["reason"], out
    assert _metric(relay.svc, "trunk_env_frames_expanded") == 0
