"""Failing-first tests for Item 2: sealed RunObject profile only (zero env reads).

Proves that:
  1. Setting scale-1k profile environment variables in os.environ has ZERO effect
     on expert_sync_scale, ExpertVersionLog, BackboneServicer, BackboneExpertMesh,
     FederatedReLoRAAsyncController, or legacy_expert_profile.
  2. apply_expert_lane_env(scale_1k_expert_lane_config()) never leaks scale-1k
     profile keys into os.environ.
  3. Passing a sealed scale_1k RunObject / SealedExpertLanePolicy activates every
     1k setting deterministically with a clean os.environ, and fleet_size comes
     from ONE shared source (resolve_sampling_fleet_size).
"""
from __future__ import annotations

import os
import types

import pytest
import torch

from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from mesh.runtime.expert_sync_scale import (
    configured_download_bytes_per_hour,
    configured_evidence_sample_k,
    configured_max_staleness_seconds,
    configured_max_staleness_versions,
    owner_max_contributors,
    prefer_consolidated_delta_enabled,
    routed_sync_enabled,
    stale_lag_alpha,
)
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import (
    apply_expert_lane_env,
    scale_1k_expert_lane_config,
    signed_expert_lane_config,
)

_SCALE_ENV_POLLUTION = {
    "MESH_EVL_BOUNDED_SLOTS": "1",
    "MESH_EVL_SLOT_TENSOR_BUDGET_BYTES": "1024",
    "MESH_EVL_FRAME_CACHE_BYTES": "0",
    "MESH_EVL_PREFER_CONSOLIDATED_DELTA": "1",
    "MESH_EVL_ROUTED_SYNC": "1",
    "MESH_EVL_ROUTED_TOP_FRACTION": "0.10",
    "MESH_EVL_MAX_STALENESS_VERSIONS": "4",
    "MESH_EVL_MAX_STALENESS_SECONDS": "999.0",
    "MESH_EVL_DOWNLOAD_BYTES_PER_HOUR": "1000",
    "MESH_EVL_DEFER_EVIDENCE_ACK": "1",
    "MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER": "1",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE": "16",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_MODE": "hash_prob",
    "MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE": "512",
    "MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT": "1",
    "MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS": "4",
    "MESH_FEDERATED_RELORA_STALE_LAG_ALPHA": "0.5",
}


class _FakeConn:
    def __init__(self, composer_id: int = 0) -> None:
        self.composer_id = composer_id
        self.node_id = composer_id
        self.run_id = "run-no-env"
        self.membership_epoch = 0
        self.endpoint = "127.0.0.1:0"
        self.region = "r0"
        self.metrics: dict[str, float] = {}
        self.stub = None

    def record(self, name: str, delta: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(delta)


def test_env_pollution_has_zero_effect_on_expert_scale_path(tmp_path, monkeypatch):
    for k, v in _SCALE_ENV_POLLUTION.items():
        monkeypatch.setenv(k, v)

    # 1. expert_sync_scale defaults must ignore polluted os.environ
    assert routed_sync_enabled() is False
    assert configured_max_staleness_versions() == 0
    assert configured_max_staleness_seconds() == 0.0
    assert configured_download_bytes_per_hour() == 0
    assert prefer_consolidated_delta_enabled() is False
    assert stale_lag_alpha() == 0.0
    assert configured_evidence_sample_k() == 0
    assert owner_max_contributors() == 0

    # 2. BackboneExpertMesh without sealed policy must ignore polluted os.environ
    mesh = BackboneExpertMesh(_FakeConn(), world_size=64)
    assert mesh._defer_evidence_ack is False
    assert mesh._evl_download_budget().enabled is False

    # 3. BackboneServicer without sealed RunObject must ignore MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER
    cfg = BackboneConfig(
        region="r0",
        self_endpoint="127.0.0.1:0",
        peers=(),
        port=0,
        store_path=str(tmp_path / "relay.sqlite"),
        dyn_enable=False,
    )
    servicer = BackboneServicer(cfg, dyn_enable=False)
    try:
        assert servicer._evl_migrate_evidence_enabled("run-no-env") is False
    finally:
        servicer.shutdown()

    # 4. ExpertVersionLog without sealed expert_lane_config must stay at defaults
    evl = ExpertVersionLog("run-no-env", str(tmp_path / "evl"))
    try:
        assert evl._slot_tensor_budget is None
        assert evl._frame_cache.max_bytes == 256 * 1024 * 1024
        assert not bool(evl._prefer_consolidated_delta)
    finally:
        evl.close()

    # 5. Controller roster filter without sealed policy must NOT apply owner cap or cohort reject
    key = ExpertStateKey(0, 0)
    roster = []
    for cid in range(12):
        vec = torch.full((64,), 0.05, dtype=torch.float32)
        enc = encode_federated_head_evidence(
            vec,
            run_id="run-no-env",
            membership_epoch=0,
            key=key,
            composer_id=cid,
            base_version=0,
            snapshot_sequence=1,
            source_step=32,
            assignment_count=100,
            total_assignment_count=100,
            codec="bf16",
        )
        roster.append(enc.artifact)
    ctrl_stub = types.SimpleNamespace(
        composer_id=0,
        world_size=64,
        _metrics={},
    )
    kept, unselected, rejected = FederatedReLoRAAsyncController._filter_and_subsample_owner_roster(
        ctrl_stub, key, 0, roster
    )
    assert len(kept) == 12
    assert len(unselected) == 0
    assert len(rejected) == 0


def test_apply_expert_lane_env_never_leaks_scale_1k_keys_into_os_environ(monkeypatch):
    for k in _SCALE_ENV_POLLUTION:
        monkeypatch.delenv(k, raising=False)

    apply_expert_lane_env(scale_1k_expert_lane_config())
    leaked = [k for k in _SCALE_ENV_POLLUTION if k in os.environ]
    assert leaked == [], f"scale_1k keys leaked into os.environ: {leaked}"


def test_sealed_scale_1k_policy_works_with_clean_environment(tmp_path, monkeypatch):
    for k in _SCALE_ENV_POLLUTION:
        monkeypatch.delenv(k, raising=False)

    from mesh.runtime.expert_sync_scale import resolve_sampling_fleet_size
    from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

    cfg_1k = scale_1k_expert_lane_config(
        sample_k=16,
        owner_max_contributors=6,
        sample_fleet_size=512,
    )
    pol = extract_expert_lane_policy(cfg_1k)
    assert pol.sample_k == 16
    assert pol.owner_max_contributors == 6
    assert pol.sample_fleet_size == 512
    assert pol.bounded_slots is True
    assert pol.routed_sync is True
    assert pol.prefer_consolidated_delta is True
    assert pol.stale_lag_alpha == pytest.approx(0.5)
    assert pol.defer_evidence_ack is True
    assert resolve_sampling_fleet_size(pol, fallback_world_size=8) == 512

    pol_def = extract_expert_lane_policy(signed_expert_lane_config())
    assert pol_def.sample_k == 0
    assert pol_def.owner_max_contributors == 0
    assert pol_def.bounded_slots is False
    assert pol_def.routed_sync is False
    assert pol_def.defer_evidence_ack is False
    assert resolve_sampling_fleet_size(pol_def, fallback_world_size=8) == 8

    # BackboneExpertMesh with sealed policy enables defer_ack + download budget from policy
    mesh = BackboneExpertMesh(_FakeConn(), world_size=512, expert_lane_policy=pol)
    assert mesh._defer_evidence_ack is True
    assert mesh._evl_download_budget().enabled is True
    assert mesh._evl_download_budget().max_bytes_per_hour == pol.download_bytes_per_hour

    # ExpertVersionLog with sealed config enables bounded slots & consolidated delta from policy
    evl = ExpertVersionLog("run-1k", str(tmp_path / "evl1k"), expert_lane_config=cfg_1k)
    try:
        assert evl._slot_tensor_budget == pol.slot_tensor_budget_bytes
        assert evl._prefer_consolidated_delta is True
        assert evl._sealed_sample_k == 16
        assert evl._sealed_fleet_size == 512
    finally:
        evl.close()
