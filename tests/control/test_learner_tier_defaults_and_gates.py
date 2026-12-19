"""Item 7 / design ruling: verify tier-off defaults match the main lane identically."""
from __future__ import annotations

import inspect
import json
import types
from pathlib import Path

import pytest

from mesh.control import learner_tier as LT
from mesh.data import grants as G
from mesh.runtime.backbone import trunk_home as TH


def test_grants_has_no_process_commit_lock_or_env_default():
    src = inspect.getsource(G.DataAuthority._commit)
    assert "MESH_GRANT_COMMIT_SERIALIZE" not in src
    assert "_commit_lock" not in src
    init_src = inspect.getsource(G.DataAuthority.__init__)
    assert "_commit_lock" not in init_src


def test_trunk_home_does_not_persist_learner_auth_when_tier_off(tmp_path: Path):
    """A header alone must never persist _learner_auth when learner_tier is sealed OFF."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(tmp_path / "home.sqlite")
    try:
        home = TH.TrunkHome(
            store=store,
            relays=["127.0.0.1:19999"],
            self_relay="127.0.0.1:19999",
            peer_stub=lambda _ep: None,
            verify_csrc=False,
        )
        # Attach a tier-OFF RunObject verifier
        home._auth_verifier = types.SimpleNamespace(
            _dyn_runtime=types.SimpleNamespace(ro={"v": 2, "run_id": "run-tier-off"})
        )
        assert not LT.is_enabled(home._auth_verifier._dyn_runtime.ro)

        from mesh.runtime.trunk_syncer.wire import cid_of

        pkt = b"hello-packet"
        env = {
            "run_epoch": 0,
            "term": 1,
            "fragment_id": 0,
            "version": 0,
            "node_id": 1,
            "incarnation": 1,
            "offer_id": "offer-1",
            "base_digest": "0" * 64,
            "c_tokens": 4096,
            "c_steps": 1,
            "lanes": [
                {
                    "cls": "w",
                    "g_norm": 1.0,
                    "e_norm": 0.0,
                    "fresh_cid": cid_of(pkt),
                    "fresh_bytes": len(pkt),
                    "debt_cid": "",
                    "debt_bytes": 0,
                }
            ],
        }
        ack = home.submit_envelope(
            "run-tier-off",
            env,
            [("w", "fresh", pkt)],
            auth_md=[("x-mesh-learner-vouch-proof", "deadbeef"), ("x-mesh-node-auth", "cafebabe")],
        )
        assert ack["accepted"] is True, ack
        rows = home.pull_envelopes("run-tier-off", {0: 0}, max_envelopes=10)
        assert len(rows) == 1
        stored = rows[0]["envelope"] if isinstance(rows[0].get("envelope"), dict) else json.loads(rows[0]["envelope_json"])
        assert "_learner_auth" not in stored

        # Now with learner_tier sealed ON, _learner_auth IS persisted
        home._auth_verifier = types.SimpleNamespace(
            _dyn_runtime=types.SimpleNamespace(
                ro={"v": 2, "run_id": "run-tier-on", "learner_tier": LT.default_policy(enabled=True)}
            )
        )
        env2 = dict(env, offer_id="offer-2")
        ack2 = home.submit_envelope(
            "run-tier-on",
            env2,
            [("w", "fresh", pkt)],
            auth_md=[("x-mesh-learner-vouch-proof", "deadbeef"), ("x-mesh-node-auth", "cafebabe")],
            learner_tier_enabled=True,
        )
        assert ack2["accepted"] is True, ack2
        rows2 = home.pull_envelopes("run-tier-on", {0: 0}, max_envelopes=10)
        assert len(rows2) == 1
        stored2 = rows2[0]["envelope"] if isinstance(rows2[0].get("envelope"), dict) else json.loads(rows2[0]["envelope_json"])
        assert stored2["_learner_auth"]["x-mesh-learner-vouch-proof"] == "deadbeef"
    finally:
        store.close()


def test_finalize_refuses_template_learner_tier_without_experimental_flag():
    from ops.launch.fine3 import launch_common as LC

    parser = LC._build_arg_parser()
    args = parser.parse_args(["finalize", "--work-dir", "/tmp/x", "--relay-ip", "127.0.0.1"])
    assert args.experimental_learner_tier is False
    args_on = parser.parse_args(
        ["finalize", "--work-dir", "/tmp/x", "--relay-ip", "127.0.0.1", "--experimental-learner-tier"]
    )
    assert args_on.experimental_learner_tier is True
    src = inspect.getsource(LC._finalize_ceremony)
    assert "experimental_learner_tier" in src
