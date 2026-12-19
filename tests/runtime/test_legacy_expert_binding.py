"""Item 5 CPU verification: native Spark expert sharing over the real legacy backbone relay."""
from __future__ import annotations

import socket
import time
from types import SimpleNamespace

import pytest
import torch

from mesh.model.federated_relora import (
    FederatedReLoRAConfig,
    FederatedReLoRAAdamW,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
)
from mesh.model.moe_offload import OffloadedExpertState
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.model.federated_relora_controller import FederatedReLoRAControllerConfig
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.legacy_expert_binding import (
    SparkLegacyExpertAdapter,
    attach_legacy_expert_adapter,
    decode_expert_artifact_for_mlx,
)
from mesh.wire.status import DynError, DynStatus as D


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_native_expert_target(
    *,
    composer_id: int,
    world_size: int,
    run_id: str,
    n_experts: int = 2,
    d_in: int = 16,
    d_out: int = 16,
    seed: int = 42,
):
    torch.manual_seed(seed)
    t_up = (torch.randint(0, 3, (n_experts, d_out, d_in), dtype=torch.int64) - 1).to(torch.int8)
    t_dn = (torch.randint(0, 3, (n_experts, d_in, d_out), dtype=torch.int64) - 1).to(torch.int8)
    a_up = torch.full((n_experts,), 0.25, dtype=torch.float32)
    a_dn = torch.full((n_experts,), 0.25, dtype=torch.float32)

    owned_lids = {eid for eid in range(n_experts) if eid % world_size == composer_id}
    masters_up = {
        eid: t_up[eid].float() * a_up[eid]
        for eid in sorted(owned_lids)
    }
    masters_dn = {
        eid: t_dn[eid].float() * a_dn[eid]
        for eid in sorted(owned_lids)
    }
    state = OffloadedExpertState(
        layer_key="layers.0",
        expert_ids=list(range(n_experts)),
        n_routed_experts=n_experts,
        t_up=t_up.clone(),
        t_dn=t_dn.clone(),
        a_up=a_up.clone(),
        a_dn=a_dn.clone(),
        masters_up=masters_up,
        masters_dn=masters_dn,
        train_wgrads=False,
        owned_lids=owned_lids,
        need_step_buffers=False,
    )
    cfg = FederatedReLoRAConfig(
        rank=4,
        alpha=4.0,
        fold_start_step=1,
        fold_every=2,
    )
    runtime = FederatedReLoRALayerRuntime(
        state=state,
        layer_ordinal=0,
        composer_id=composer_id,
        world_size=world_size,
        config=cfg,
    )
    opt = FederatedReLoRAAdamW([runtime], cfg)
    coord = FederatedReLoRACoordinator([runtime], opt, composer_id=composer_id, world_size=world_size)
    bridge = FederatedReLoRAAsyncBridge(coord, run_id=run_id, membership_epoch=0)

    refreshed: list[tuple[int, int]] = []

    def _refresh_synced(r_idx: int, eid: int) -> None:
        refreshed.append((int(r_idx), int(eid)))

    target = SimpleNamespace(
        coordinator=coord,
        bridge=bridge,
        refresh_synced=_refresh_synced,
        refreshed=refreshed,
        optimized_recipe=True,
    )
    target.bindings = target
    target.native = target
    return target, runtime, state, opt


def test_legacy_expert_adapter_fails_closed_without_policy(tmp_path):
    target, _rt, _st, _opt = _make_native_expert_target(
        composer_id=0, world_size=2, run_id="deny-test"
    )
    with pytest.raises(DynError) as exc:
        attach_legacy_expert_adapter(
            target,
            run_object={"trunk_authority": "legacy_home", "legacy_trunk_home": {
                "v": 1, "run_id": "deny-test", "relays": ["127.0.0.1:9500"],
            }},
            composer_id=0, node_id=0, world_size=2, start=False,
        )
    assert exc.value.status == D.REFUSED_POLICY


def test_two_native_learners_share_experts_over_real_legacy_backbone(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_STORE", str(tmp_path / "backbone.db"))
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_EVL", "1")
    monkeypatch.setenv("MESH_EVL_SYNC_S", "0.1")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", "2")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_QUORUM_POLICY", "owner_coverage")

    port = _free_port()
    ep = f"127.0.0.1:{port}"
    run_id = "legacy-expert-cpu-test"
    server, _servicer = serve(
        BackboneConfig(
            region="local",
            self_endpoint=ep,
            peers=(),
            port=port,
            region_endpoints={"local": ep},
            workers=16,
            store_path=str(tmp_path / "backbone.db"),
        )
    )
    ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": run_id,
            "relays": [ep],
            "expert_lane": True,
        },
    }
    t0, rt0, st0, _opt0 = _make_native_expert_target(composer_id=0, world_size=2, run_id=run_id)
    t1, rt1, st1, _opt1 = _make_native_expert_target(composer_id=1, world_size=2, run_id=run_id)

    ctrl_cfg = FederatedReLoRAControllerConfig(
        evidence_bytes_per_step=16 * 1024 * 1024,
        state_bytes_per_step=16 * 1024 * 1024,
        activation_delay_steps=1,
        max_publish_workers=2,
    )
    a0 = attach_legacy_expert_adapter(
        t0, run_object=ro, composer_id=0, node_id=0, world_size=2,
        controller_config=ctrl_cfg, start=True,
    )
    a1 = attach_legacy_expert_adapter(
        t1, run_object=ro, composer_id=1, node_id=1, world_size=2,
        controller_config=ctrl_cfg, start=True,
    )
    try:
        # Simulate local adapter training on both nodes for both experts (0 owned by node 0, 1 owned by node 1)
        for step in range(1, 30):
            if step <= 6:
                with torch.no_grad():
                    for rt, scale in ((rt0, 0.35), (rt1, 0.45)):
                        for p in rt.parameters:
                            p.add_(scale * 0.15)
                        rt.assignment_counts.add_(8)
                        rt.total_assignment_counts.add_(8)
            a0.after_optimizer_step(step)
            a1.after_optimizer_step(step)
            time.sleep(0.15)
            if (
                int(rt0.base_versions[0]) >= 1
                and int(rt1.base_versions[0]) == int(rt0.base_versions[0])
                and int(rt1.base_versions[1]) >= 1
                and int(rt0.base_versions[1]) == int(rt1.base_versions[1])
            ):
                break

        # Verify both experts folded by their respective owners and synced identically to the peer
        assert int(rt0.base_versions[0]) >= 1, (rt0.base_versions, rt1.base_versions)
        assert int(rt1.base_versions[1]) >= 1, (rt0.base_versions, rt1.base_versions)
        assert int(rt0.base_versions[0]) == int(rt1.base_versions[0])
        assert int(rt0.base_versions[1]) == int(rt1.base_versions[1])
        assert torch.equal(st0.t_up, st1.t_up)
        assert torch.equal(st0.t_dn, st1.t_dn)
        assert torch.allclose(st0.a_up, st1.a_up, atol=0.0, rtol=0.0)
        assert torch.allclose(st0.a_dn, st1.a_dn, atol=0.0, rtol=0.0)
        # Verify refresh_synced (grouped-bank refresh hook) fired on both nodes
        assert (0, 1) in t0.refreshed
        assert (0, 0) in t1.refreshed

        # Also verify MLX artifact decode helper works cleanly on a real FRS2 artifact
        art = t0.bridge.encode_keyframe("moe0.expert0", force=True)
        old_codes = torch.cat([st0.t_up[0].reshape(-1), st0.t_dn[0].reshape(-1)])
        decoded_mlx = decode_expert_artifact_for_mlx(art, old_codes)
        assert decoded_mlx["layer_ordinal"] == 0 and decoded_mlx["expert_id"] == 0
        assert decoded_mlx["new_version"] == int(rt0.base_versions[0])
        assert torch.equal(decoded_mlx["decoded"].codes, old_codes)
    finally:
        a0.stop()
        a1.stop()
        server.stop(grace=2.0)
