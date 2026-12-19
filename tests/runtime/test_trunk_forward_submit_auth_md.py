"""Regression test: BackboneServicer.TrunkSubmitEnvelope must forward auth_md on mirror->home forward_submit even when learner_tier is disabled.

Commit ab69f8b77b accidentally gated `home.forward_submit(..., metadata=auth_md)` on
`_lt_enabled`, stripping `x-mesh-trunk-node-auth` headers whenever a learner submitted an
offer for fragment F to a mirror relay instead of F's home relay on non-learner_tier runs.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.server import BackboneServicer


def test_trunk_forward_submit_preserves_auth_metadata_when_learner_tier_disabled(monkeypatch):
    captured: dict = {}

    class _FakeHome:
        def _maybe_refresh_home_map(self, run_id: str) -> None:
            pass

        def is_home(self, fid: int) -> bool:
            return False

        def forward_submit(self, run_id, env, packets, *, metadata=None):
            captured["metadata"] = metadata
            return {"accepted": True, "reason": "ok", "duplicate": False, "seq": 1}

    class _FakeAuth:
        def verify_submit(self, context, *, run_id, env_dict, packets):
            return [("x-mesh-trunk-node-auth", '{"signed":"proof"}')]

    servicer = object.__new__(BackboneServicer)
    servicer.config = SimpleNamespace(csrda_max_contrib_bytes=16 * 1024 * 1024)
    servicer._dyn_runtime = SimpleNamespace(ro={"v": 3, "run_id": "r1"})
    servicer._record = lambda *a, **kw: None
    servicer._run = lambda *a, **kw: None
    servicer._require_trunk_home = lambda ctx: _FakeHome()
    servicer._lane_fence_node = lambda run_id, nid: ""
    servicer._trunk_auth = lambda: _FakeAuth()
    servicer._note_progress = lambda *a, **kw: None

    pkt_bytes = b"dummy-packet-bytes"
    cid = th.BlobStore.cid_of(pkt_bytes)
    env = {
        "run_epoch": 0,
        "term": 0,
        "fragment_id": 1,
        "version": 0,
        "node_id": 42,
        "incarnation": 1,
        "offer_id": "offer-test-1",
        "c_tokens": 4096,
        "c_steps": 1,
        "base_digest": "0" * 32,
        "lanes": [
            {
                "cls": "avg",
                "g_norm": 1.0,
                "e_norm": 0.1,
                "fresh_cid": cid,
                "debt_cid": "",
                "fresh_bytes": len(pkt_bytes),
                "debt_bytes": 0,
            }
        ],
    }
    frames = list(th.envelope_frames("r1", env, [("avg", "fresh", pkt_bytes)]))
    ack = servicer.TrunkSubmitEnvelope(iter(frames), SimpleNamespace())
    assert ack.accepted is True
    assert captured.get("metadata") == [("x-mesh-trunk-node-auth", '{"signed":"proof"}')]
