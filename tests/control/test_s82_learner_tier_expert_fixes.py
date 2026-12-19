"""Regression tests for learner_tier expert lane fixes:
1. Relay _accept_mailbox allows Tier-1 founding owners' evidence_batch without
   signed_rpc_auth while failing closed for Tier-2 learners (composer_id >= 16384)
   or missing composer_id.
2. SparkLegacyExpertAdapter enables allow_variable_contributor_count and sets
   MESH_FEDERATED_RELORA_OWNER_MODULUS to owner count under learner_tier, while
   leaving tier-off runs untouched.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

from mesh.control import learner_tier as LT
from mesh.runtime.backbone import server as bb_server
from mesh.runtime.owner_modulus import owner_modulus


def _fake_ro(*, enabled: bool, n_owners: int) -> dict:
    ro: dict = {
        "run_id": "run-test",
        "native_initialization": {
            "owners": [f"owner-{i}" for i in range(n_owners)],
        },
    }
    if enabled:
        ro["learner_tier"] = LT.default_policy(enabled=True, allow_zero_learners=True)
    return ro


def test_server_accept_mailbox_refuses_evidence_without_auth_from_tier1_owner_and_tier2():
    """Tier-1 founding owner (composer_id < len(owners)) passes; Tier-2 (>= 16384) fails closed."""
    ro = _fake_ro(enabled=True, n_owners=4)
    dummy_verifier = SimpleNamespace(ro=ro, policy=ro["learner_tier"])

    servicer = object.__new__(bb_server.BackboneServicer)
    servicer._metrics = {}
    servicer._metrics_lock = __import__("threading").Lock()
    servicer._record = lambda name, delta=1.0: servicer._metrics.__setitem__(
        name, servicer._metrics.get(name, 0.0) + delta
    )
    servicer._evidence_guard = lambda: __import__(
        "mesh.runtime.legacy_expert_binding", fromlist=["LearnerEvidenceGuard"]
    ).LearnerEvidenceGuard(dummy_verifier)
    servicer._run = lambda rid: SimpleNamespace(run_id=rid)

    # Tier-2 learner (composer_id = 16448) without auth MUST be refused!
    t2_frame = SimpleNamespace(
        HasField=lambda f: f == "header",
        header=SimpleNamespace(
            run_id="run-test",
            kind="evidence_batch",
            composer_id=16448,
            dest_composer=0,
            idempotency_key="ev-t2",
            total_bytes=0,
            signed_rpc_auth=b"",
        ),
        payload=b"",
    )
    ack_t2 = servicer._accept_mailbox([t2_frame], relayed=False, context=SimpleNamespace(invocation_metadata=lambda: []))
    assert ack_t2.accepted is False
    assert "missing_signed_rpc_auth" in ack_t2.error

    # A founding owner's composer id (0) without a signature is refused as well: a relay with a
    # learner verifier accepts no evidence without its author's signature (the unsigned exception
    # for founding owners let any caller that named such an id deliver evidence;
    # tests/runtime/test_c1_evidence_author_signature.py).  A member of the existing tier
    # signs with its node key.
    reached_post_guard = []

    def _sentinel_dyn(rid):
        reached_post_guard.append(rid)
        raise RuntimeError("PASSED_EVIDENCE_GUARD")

    servicer._dyn_relay_runtime_for_run = _sentinel_dyn
    t1_frame = SimpleNamespace(
        HasField=lambda f: f == "header",
        header=SimpleNamespace(
            run_id="run-test",
            kind="evidence_batch",
            composer_id=0,
            dest_composer=1,
            idempotency_key="ev-t1",
            total_bytes=0,
            signed_rpc_auth=b"",
        ),
        payload=b"",
    )
    ack_t1 = servicer._accept_mailbox([t1_frame], relayed=False, context=SimpleNamespace(invocation_metadata=lambda: []))
    assert ack_t1.accepted is False
    assert "missing_signed_rpc_auth" in ack_t1.error
    assert reached_post_guard == []


def test_configure_learner_tier_expert_bridge_sets_var_contrib_and_modulus(monkeypatch):
    """Helper sets allow_variable_contributor_count and owner modulus only when learner_tier is on."""
    from mesh.runtime.legacy_expert_binding import _configure_learner_tier_expert_bridge

    monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", raising=False)
    monkeypatch.delenv("MESH_EVL", raising=False)
    owner_modulus.cache_clear()

    # Tier-OFF: must leave bridge & env untouched
    bridge_off = SimpleNamespace(allow_variable_contributor_count=False)
    _configure_learner_tier_expert_bridge(bridge_off, run_object=_fake_ro(enabled=False, n_owners=4), world_size=4, owner_count=4)
    assert bridge_off.allow_variable_contributor_count is False
    assert "MESH_FEDERATED_RELORA_OWNER_MODULUS" not in os.environ

    # Tier-ON: sets allow_variable_contributor_count and owner modulus = 4 for Tier-2 world_size=16449
    bridge_on = SimpleNamespace(allow_variable_contributor_count=False)
    _configure_learner_tier_expert_bridge(bridge_on, run_object=_fake_ro(enabled=True, n_owners=4), world_size=16449, owner_count=4)
    assert bridge_on.allow_variable_contributor_count is True
    assert os.environ.get("MESH_FEDERATED_RELORA_OWNER_MODULUS") == "4"
    assert owner_modulus(16449) == 4


def test_deliver_frames_signs_evidence_batch_for_windowed_outbox():
    """Windowed evidence outbox calls _deliver_frames directly and must attach signed_rpc_auth."""
    from mesh.runtime.backbone.client import BackboneExpertMesh

    mesh = object.__new__(BackboneExpertMesh)
    mesh.conn = SimpleNamespace(run_id="run-test", membership_epoch=0, composer_id=16448, node_id=42)
    mesh.learner_seed = b"\x11" * 32
    mesh.learner_participant_id = ""
    mesh.learner_incarnation = 2
    mesh.learner_proof_provider = lambda: b"dummy-proof-bytes"

    frames = list(mesh._deliver_frames(dest=0, payload=b"hello-evidence", kind="evidence_batch", idem="idem-1"))
    assert len(frames) == 1
    assert frames[0].header.signed_rpc_auth, "_deliver_frames must sign evidence_batch when learner_proof_provider is set"

