"""Failing-first test for TrunkSubmitEnvelope dropping learner_tier auth_md on real relays.

Bug in mesh/runtime/backbone/server.py:8928:
  BackboneServicer.TrunkSubmitEnvelope checked `getattr(self, "_dyn_runtime", None)` —
  an attribute that is never set on BackboneServicer (the sealed RunObject lives on
  `self._sealed_run_object()`, i.e. `dyn_dispatcher.context.relay_runtime.ro` or
  `self.dyn_run_object`). Consequently `_lt_enabled` evaluated to False on every live
  relay, dropping `auth_md` both on local `home.submit_envelope(...)` (causing trunk
  homes to refuse learner_tier offers) and on `home.forward_submit(...)` (causing
  mirror-forwarded offers to fail with `missing x-mesh-trunk-node-auth header`).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from mesh.control import learner_tier as LT
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import server as bb_server
from mesh.runtime.backbone import trunk_home as th


class _FakeHome:
    def __init__(self, *, is_home: bool) -> None:
        self._is_home = is_home
        self.submit_calls: list[dict] = []
        self.forward_calls: list[dict] = []

    def _maybe_refresh_home_map(self, run_id: str) -> None:
        _ = run_id

    def is_home(self, fragment_id: int) -> bool:
        _ = fragment_id
        return self._is_home

    def submit_envelope(self, run_id, env, pkts, *, auth_md=None, learner_tier_enabled=False):
        self.submit_calls.append(
            {
                "run_id": run_id,
                "auth_md": auth_md,
                "learner_tier_enabled": learner_tier_enabled,
            }
        )
        return {"accepted": True, "reason": "", "duplicate": False, "seq": 1, "home": "r0"}

    def forward_submit(self, run_id, env, pkts, *, metadata=None):
        self.forward_calls.append(
            {
                "run_id": run_id,
                "metadata": metadata,
            }
        )
        return {"accepted": True, "reason": "", "duplicate": False, "seq": 1, "home": "r1"}


class _FakeTrunkAuth:
    def __init__(self, auth_md: list[tuple[str, str]]) -> None:
        self._auth_md = list(auth_md)

    def verify_submit(self, context, *, run_id, env_dict, packets):
        _ = (context, run_id, env_dict, packets)
        return list(self._auth_md)


def _make_servicer(home: _FakeHome, auth_md: list[tuple[str, str]], ro: dict) -> bb_server.BackboneServicer:
    svc = object.__new__(bb_server.BackboneServicer)
    svc.config = SimpleNamespace(csrda_max_contrib_bytes=64 * 1024 * 1024)
    svc.dyn_run_object = ro
    svc._run = lambda run_id: SimpleNamespace(run_id=run_id)
    svc._require_trunk_home = lambda ctx: home
    svc._lane_fence_node = lambda run_id, nid: ""
    svc._trunk_auth = lambda: _FakeTrunkAuth(auth_md)
    svc._record = lambda *a, **kw: None
    svc._note_progress = lambda *a, **kw: None
    return svc


def _sample_frames(run_id: str) -> list[pb.TrunkEnvelopeFrame]:
    env = {
        "run_epoch": 0,
        "term": 1,
        "fragment_id": 5,
        "version": 0,
        "node_id": 101,
        "incarnation": 1,
        "offer_id": "offer-test-1",
        "c_tokens": 4096,
        "c_steps": 1,
        "base_digest": "a" * 64,
        "lanes": [
            {
                "cls": "avg",
                "g_norm": 1.0,
                "e_norm": 0.0,
                "fresh_cid": "b" * 64,
                "debt_cid": "",
                "fresh_bytes": 4,
                "debt_bytes": 0,
            }
        ],
    }
    return list(th.envelope_frames(run_id, env, [("avg", "fresh", b"1234")]))


def test_trunk_submit_preserves_learner_tier_auth_on_local_home_and_mirror_forward():
    run_id = "11" * 16
    ro = {"v": 2, "run_id": run_id, "learner_tier": LT.default_policy(enabled=True)}
    auth_md = [
        ("x-mesh-trunk-node-auth", json.dumps({"v": 1})),
        ("x-mesh-learner-vouch-proof", "cHJvb2Y="),
    ]

    # 1. Local home relay: MUST receive learner_tier_enabled=True and non-empty auth_md.
    local_home = _FakeHome(is_home=True)
    svc_local = _make_servicer(local_home, auth_md, ro)
    ack_local = svc_local.TrunkSubmitEnvelope(iter(_sample_frames(run_id)), context=SimpleNamespace())
    assert ack_local.accepted is True
    assert len(local_home.submit_calls) == 1
    assert local_home.submit_calls[0]["learner_tier_enabled"] is True
    assert local_home.submit_calls[0]["auth_md"] == auth_md

    # 2. Mirror relay forwarding to home relay: MUST forward auth_md in metadata!
    mirror_home = _FakeHome(is_home=False)
    svc_mirror = _make_servicer(mirror_home, auth_md, ro)
    ack_mirror = svc_mirror.TrunkSubmitEnvelope(iter(_sample_frames(run_id)), context=SimpleNamespace())
    assert ack_mirror.accepted is True
    assert len(mirror_home.forward_calls) == 1
    assert mirror_home.forward_calls[0]["metadata"] == auth_md
