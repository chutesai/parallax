"""Failing-first tests for Item 2: sealed RunObject expert profile read by relays,
owners, and learners alike — no launch-host env var decides the profile."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_lambda_profile_policy_ignores_launch_host_env_var(monkeypatch):
    """No environment variable on a launch host may select the 1k profile."""
    from mesh.control.trunk_authority import lambda_profile_policy

    monkeypatch.setenv("MESH_EXPERT_LANE_PROFILE", "scale_1k")
    pol = lambda_profile_policy(run_id="r-env-ignored", relays=["127.0.0.1:9500"])
    assert pol["expert_lane_config"]["profile"] == "prior-run-expert-v1"
    assert "MESH_EVL_ROUTED_SYNC" not in pol["expert_lane_config"]["env"]

    # Explicit parameter selects scale_1k cleanly.
    pol_1k = lambda_profile_policy(
        run_id="r-explicit-1k", relays=["127.0.0.1:9500"], expert_profile="scale_1k",
    )
    assert pol_1k["expert_lane_config"]["profile"] == "scale-1k-expert-v1"


def test_relay_opens_evl_with_sealed_run_object_switches_ignoring_relay_env(tmp_path, monkeypatch):
    """Relay _evl_for reads bounded slots, consolidation preference, cache, and staleness
    from the sealed RunObject even when relay process env vars are unset or 0."""
    from mesh.control.trunk_authority import lambda_profile_policy
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    # Explicitly force all relay process env switches OFF.
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_EVL_BOUNDED_SLOTS", "0")
    monkeypatch.setenv("MESH_EVL_PREFER_CONSOLIDATED_DELTA", "0")
    monkeypatch.setenv("MESH_EVL_FRAME_CACHE_BYTES", "0")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE", "0")

    lth_1k = lambda_profile_policy(
        run_id="run-sealed-1k",
        relays=["127.0.0.1:9500"],
        expert_profile="scale_1k",
        auth_mode="none",
    )
    sealed_ro_1k = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": lth_1k,
    }

    cfg = BackboneConfig(
        region="r0",
        self_endpoint="127.0.0.1:19500",
        peers=(),
        port=19500,
        store_path=str(tmp_path / "relay_1k.sqlite"),
        dyn_enable=True,
    )
    disp = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=sealed_ro_1k)),
        discover=lambda: None,
        start=lambda: None,
        stop=lambda: None,
        close_store_when_idle=lambda st: st.close(),
        max_concurrency=16,
        total_admission_slots=16,
    )
    servicer = BackboneServicer(cfg, dyn_enable=True, dyn_dispatcher=disp)
    try:
        log = servicer._evl_for("run-sealed-1k")
        assert log is not None
        assert log._slot_tensor_budget == 256 * 1024 * 1024
        assert log._prefer_consolidated_delta is True
        assert log._frame_cache.max_bytes == 256 * 1024 * 1024
        assert log._sealed_max_staleness_versions == 4
        assert log._sealed_max_staleness_seconds == pytest.approx(1800.0)
        assert log._sealed_sample_k == 16
    finally:
        for l in list(servicer._evl.values()):
            l.close()
        servicer.shutdown()


def test_relay_opens_evl_with_default_sealed_profile_keeps_switches_off(tmp_path, monkeypatch):
    """Default sealed profile keeps bounded slots and consolidation preference OFF."""
    from mesh.control.trunk_authority import lambda_profile_policy
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_EVL_BOUNDED_SLOTS", "1")
    monkeypatch.setenv("MESH_EVL_PREFER_CONSOLIDATED_DELTA", "1")

    lth_def = lambda_profile_policy(
        run_id="run-sealed-def",
        relays=["127.0.0.1:9500"],
        expert_profile="default",
        auth_mode="none",
    )
    sealed_ro_def = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": lth_def,
    }

    cfg = BackboneConfig(
        region="r0",
        self_endpoint="127.0.0.1:19501",
        peers=(),
        port=19501,
        store_path=str(tmp_path / "relay_def.sqlite"),
        dyn_enable=True,
    )
    disp = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=sealed_ro_def)),
        discover=lambda: None,
        start=lambda: None,
        stop=lambda: None,
        close_store_when_idle=lambda st: st.close(),
        max_concurrency=16,
        total_admission_slots=16,
    )
    servicer = BackboneServicer(cfg, dyn_enable=True, dyn_dispatcher=disp)
    try:
        log = servicer._evl_for("run-sealed-def")
        assert log is not None
        assert log._slot_tensor_budget is None
        assert log._prefer_consolidated_delta is False
    finally:
        for l in list(servicer._evl.values()):
            l.close()
        servicer.shutdown()


def test_extract_sealed_expert_lane_config_supports_top_level_profile_field():
    """Supports future s62_main top-level RunObject.expert_lane_profile field too."""
    from mesh.runtime.legacy_expert_profile import (
        extract_relay_evl_policy,
        extract_sealed_expert_lane_config,
    )

    ro = {"expert_lane_profile": "scale_1k"}
    elc = extract_sealed_expert_lane_config(ro)
    assert elc is not None
    assert elc["profile"] == "scale-1k-expert-v1"
    pol = extract_relay_evl_policy(elc)
    assert pol["bounded_slots"] is True
    assert pol["slot_tensor_budget_bytes"] == 256 * 1024 * 1024
    assert pol["prefer_consolidated_delta"] is True
    assert pol["max_staleness_versions"] == 4
    assert pol["max_staleness_seconds"] == pytest.approx(1800.0)
    assert pol["sample_k"] == 16


def test_sync_experts_rpc_with_routed_metadata_runs_cleanly(tmp_path, monkeypatch):
    """Regression test: BackboneServicer.SyncExperts with routed/staleness metadata must not
    fail looking up RunState (caught by real-process ds ladder)."""
    from mesh.control.trunk_authority import lambda_profile_policy
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
    from mesh.runtime.expert_sync_scale import encode_sync_metadata

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    lth_1k = lambda_profile_policy(
        run_id="run-sync-rpc", relays=["127.0.0.1:9500"], expert_profile="scale_1k", auth_mode="none",
    )
    sealed_ro = {"trunk_authority": "legacy_home", "legacy_trunk_home": lth_1k}
    cfg = BackboneConfig(
        region="r0", self_endpoint="127.0.0.1:19520", peers=(), port=19520,
        store_path=str(tmp_path / "sync_rpc.sqlite"), dyn_enable=True,
    )
    disp = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=sealed_ro)),
        discover=lambda: None,
        start=lambda: None,
        stop=lambda: None,
        close_store_when_idle=lambda st: st.close(),
        max_concurrency=16,
        total_admission_slots=16,
    )
    servicer = BackboneServicer(cfg, dyn_enable=True, dyn_dispatcher=disp)
    try:
        import torch
        from mesh.model.federated_relora_async import (
            ExpertStateArtifact,
            ExpertStateKey,
            encode_federated_expert_state,
        )

        # Ingest a real non-priority key so SyncExperts actually evaluates owner_of & cohort promotion.
        codes = torch.zeros(128, dtype=torch.int8)
        enc = encode_federated_expert_state(
            torch.empty(0, dtype=torch.int8),
            codes,
            torch.tensor([0.05, 0.05], dtype=torch.float32),
            torch.zeros(4, dtype=torch.float32),
            kind="keyframe",
            base_version=-1,
            new_version=1,
            scale_version=1,
            contribution_sequences=torch.tensor([1], dtype=torch.int64),
        )
        art = ExpertStateArtifact.create(
            run_id="run-sync-rpc",
            membership_epoch=0,
            key=ExpertStateKey(0, 1),
            kind="keyframe",
            codec="federated-relora-state-v2",
            base_version=-1,
            new_version=1,
            update_id="kf-0-1-v1",
            source_step=1,
            activation_step=2,
            base_checksum="",
            new_checksum=enc.state_checksum,
            payload=enc.payload,
            writer_term=0,
            assignment_revision=1,
        )
        log = servicer._evl_for("run-sync-rpc")
        res = log.append_many([art.to_bytes()], composer_id=1, backpressure=False)
        assert res and log.wait_applied(int(res[0][1].lsn), 5.0)

        md = encode_sync_metadata(
            max_staleness_versions=4, max_staleness_seconds=1800.0, priority_keys={"moe0.expert0"},
        )
        ctx = SimpleNamespace(
            invocation_metadata=lambda: md,
            abort=lambda code, msg: (_ for _ in ()).throw(RuntimeError(f"{code}: {msg}")),
        )
        req = pb.SyncExpertsRequest(
            run_id="run-sync-rpc", composer_id=1, root="", want_all=True,
            max_bytes=1024 * 1024, accept_jump_patches=True,
        )
        replies = list(servicer.SyncExperts(req, ctx))
        assert replies and replies[-1].done is True
        served_keys = [it.wire_key for r in replies for it in r.items]
        assert "moe0.expert1" in served_keys
    finally:
        for l in list(servicer._evl.values()):
            l.close()
        servicer.shutdown()
