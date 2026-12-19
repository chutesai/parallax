"""Failing-first tests for Item 3: real kit owner fold (FederatedReLoRAAsyncBridge
+ FederatedReLoRACoordinator + FederatedReLoRAAsyncController) with open-fleet
sparse contributors keyed by dynamic 31-bit identity behind the sealed scale_1k profile.

Proves:
  1. At default policy (open_fleet_sparse_fold=False), behavior is unchanged:
     dense world_size=2 works, and dynamic cid >= world_size is refused by inbox.
  2. Under sealed scale_1k policy (open_fleet_sparse_fold=True):
     - Owner with world_size=2 accepts and folds evidence from dynamic 31-bit
       composer IDs (e.g. 100_000..300_000) bounded by owner_max_contributors.
     - Trits actually change in the real 2:4 ternary requantizer (non-vacuous fold).
     - FRS2 contribution_sequences stays O(world_size) (constant size in fleet N).
     - Lag-1 re-anchored evidence is accepted (evidence_reanchored > 0) and
       lag-weighted via stale_lag_alpha (stale_lag_weighted_rows > 0).
"""
from __future__ import annotations

import pytest
import torch

from mesh.model.federated_relora import (
    FederatedReLoRAAdamW,
    FederatedReLoRAConfig,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
)
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.model.federated_relora_controller import (
    EvidenceDisposition,
    FederatedReLoRAAsyncController,
    FederatedReLoRAControllerConfig,
)
from mesh.model.moe_offload import OffloadedExpertState
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.expert_sync_scale import hash_sample_cohort_member
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import decode_federated_expert_state
from mesh.runtime.legacy_expert_profile import (
    extract_expert_lane_policy,
    scale_1k_expert_lane_config,
)

RUN_ID = "run-open-fleet-kit-fold"


def _build_real_owner(
    *,
    composer_id: int = 0,
    world_size: int = 2,
    n_experts: int = 4,
    dim: int = 32,
    rank: int = 4,
    merge_rule: str = "fleet_average",
    expert_lane_policy=None,
):
    torch.manual_seed(4242)
    up = torch.zeros(n_experts, dim, dim, dtype=torch.int8)
    dn = torch.zeros(n_experts, dim, dim, dtype=torch.int8)
    # Valid 2:4 sparse ternary codes (2 nonzeros per group of 4)
    up[:, :, 0::4] = 1
    up[:, :, 1::4] = -1
    dn[:, :, 2::4] = -1
    dn[:, :, 3::4] = 1
    a_up = torch.full((n_experts,), 0.125, dtype=torch.float32)
    a_dn = torch.full((n_experts,), 0.125, dtype=torch.float32)

    owned = {e for e in range(n_experts) if (e % world_size) == composer_id}
    masters_up = {e: up[e].float() * a_up[e] for e in owned}
    masters_dn = {e: dn[e].float() * a_dn[e] for e in owned}

    bank = OffloadedExpertState(
        layer_key="moe0",
        expert_ids=list(range(n_experts)),
        n_routed_experts=n_experts,
        t_up=up,
        t_dn=dn,
        a_up=a_up,
        a_dn=a_dn,
        masters_up=masters_up,
        masters_dn=masters_dn,
        train_wgrads=False,
        owned_lids=owned,
        need_step_buffers=False,
    )
    config = FederatedReLoRAConfig(
        rank=rank,
        alpha=float(rank),
        fold_every=1,
        late_fold_every=1,
        merge_rule=merge_rule,
        merge_weighting="sqrt_assignment",
        adapter_scaling="rslora",
        persistent_heads=True,
        factor_wire_format="hq4",
        factor_wire_semantics="absolute",
    )
    runtime = FederatedReLoRALayerRuntime(
        state=bank,
        layer_ordinal=0,
        composer_id=composer_id,
        world_size=world_size,
        config=config,
    )
    coordinator = FederatedReLoRACoordinator(
        [runtime],
        FederatedReLoRAAdamW([runtime], config),
        composer_id=composer_id,
        world_size=world_size,
    )
    bridge = FederatedReLoRAAsyncBridge(
        coordinator,
        run_id=RUN_ID,
        membership_epoch=0,
        expert_lane_policy=expert_lane_policy,
    )
    published: list = []
    ctrl_cfg = FederatedReLoRAControllerConfig(
        evidence_bytes_per_step=16 * 1024 * 1024,
        state_bytes_per_step=32 * 1024 * 1024,
        activation_delay_steps=1,
        evidence_quorum=1,
    )
    controller = FederatedReLoRAAsyncController(
        bridge,
        config=ctrl_cfg,
        send_evidence=lambda _ev: None,
        send_state=lambda art: published.append(art),
        expert_lane_policy=expert_lane_policy,
    )
    return runtime, coordinator, bridge, controller, published


def _make_strong_factor_row(
    runtime: FederatedReLoRALayerRuntime,
    *,
    seed: int,
    magnitude: float = 0.6,
) -> torch.Tensor:
    """Create a packed (A_up, B_up, A_dn, B_dn) factor row whose B @ A product
    flips real trits in the 2:4 ternary requantizer."""
    g = torch.Generator().manual_seed(seed)
    width = int(runtime.packed_factor_width())
    # Build coherent non-zero A and B factors so B @ A has magnitude ~0.3-0.8
    # (easily crossing the 0.125/2 ternary quantization boundary and hysteresis).
    vec = torch.randn(width, generator=g, dtype=torch.float32) * float(magnitude)
    return vec.to(torch.bfloat16)


def test_default_policy_keeps_dense_world_size_guard_unchanged():
    """At default policy (open_fleet_sparse_fold=False), cid >= world_size is still refused."""
    runtime, _coord, bridge, controller, _published = _build_real_owner(
        composer_id=0, world_size=2, expert_lane_policy=None
    )
    try:
        key = ExpertStateKey(0, 0)
        st0 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        row = _make_strong_factor_row(runtime, seed=101, magnitude=0.6)
        ev = encode_federated_head_evidence(
            row,
            run_id=RUN_ID,
            membership_epoch=0,
            key=key,
            composer_id=100_007,
            base_version=0,
            base_checksum=st0.checksum,
            snapshot_sequence=1,
            source_step=1,
            assignment_count=100,
            total_assignment_count=100,
            codec="hq4",
            semantics="absolute",
            adapter_scaling="rslora",
        ).artifact
        disp = controller.receive_evidence(100_007, ev)
        assert disp == EvidenceDisposition.DUPLICATE
        assert getattr(controller.evidence_inbox, "evidence_foreign_roster_drops", 0) == 1
    finally:
        controller.close()


def test_open_fleet_real_kit_owner_folds_dynamic_31bit_learners_flips_trits_and_reanchors():
    """Under sealed scale_1k policy, the real kit owner (world_size=2) folds
    dynamic 31-bit learner IDs, caps cohort size, flips real trits, keeps FRS2
    contribution_sequences O(world_size), and folds lag-1 re-anchored evidence."""
    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(
            sample_k=16,
            sample_fleet_size=256,
            owner_max_contributors=6,
            stale_lag_alpha=0.5,
            reanchor_lag=2,
            open_fleet_sparse_fold=True,
        )
    )
    runtime, _coord, bridge, controller, published = _build_real_owner(
        composer_id=0, world_size=2, expert_lane_policy=pol
    )
    try:
        key = ExpertStateKey(0, 0)
        st0 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        codes_v0 = st0.codes.clone()

        # Find 10 dynamic 31-bit composer IDs in cohort for (moe0.expert0, base_version=0)
        # and 2 more to arrive late at lag-1 in round 2!
        cohort_v0: list[int] = []
        for idx in range(1, 5000):
            cid = 100_000 + idx * 7919
            if hash_sample_cohort_member(
                layer_ordinal=0,
                expert_id=0,
                base_version=0,
                composer_id=cid,
                owner_id=0,
                sample_k=16,
                fleet_size=256,
            ):
                cohort_v0.append(cid)
                if len(cohort_v0) >= 12:
                    break
        assert len(cohort_v0) == 12
        round1_cids = cohort_v0[:10]
        lag1_cids = cohort_v0[10:12]

        # Owner + 10 dynamic cohort learners submit strong evidence on base_version=0
        # (use same direction seed so coherent average flips plenty of trits!)
        base_dir = _make_strong_factor_row(runtime, seed=777, magnitude=0.8)
        for cid in [0, *round1_cids]:
            ev = encode_federated_head_evidence(
                base_dir,
                run_id=RUN_ID,
                membership_epoch=0,
                key=key,
                composer_id=cid,
                base_version=0,
                base_checksum=st0.checksum,
                snapshot_sequence=1,
                source_step=1,
                assignment_count=100,
                total_assignment_count=100,
                codec="hq4",
                semantics="absolute",
                adapter_scaling="rslora",
            ).artifact
            disp = controller.receive_evidence(cid, ev)
            assert disp == EvidenceDisposition.ADMITTED

        # Run real kit controller fold + activation for Round 1 (v0 -> v1)
        controller._fold_ready_owner_evidence(completed_step=1)
        controller._flush_state_batches(completed_step=1)
        # Wait for state_publisher to publish v1 and activate it on owner
        import time

        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and not published:
            controller.poll(completed_step=2)
            time.sleep(0.02)
        assert len(published) >= 1, "real kit owner did not publish v1"
        art1 = published[0]
        assert art1.manifest.new_version == 1

        # Decode v1 artifact and verify trits ACTUALLY CHANGED and contribution_sequences is O(world_size)!
        dec1 = decode_federated_expert_state(
            art1.payload,
            codes_v0,
            expected_kind=art1.manifest.kind,
            expected_base_version=art1.manifest.base_version,
            expected_new_version=1,
            expected_state_checksum=art1.manifest.new_checksum,
        )
        flips_v1 = int((dec1.codes != codes_v0).sum().item())
        assert flips_v1 > 0, f"real kit owner fold flipped 0 trits!"
        assert dec1.contribution_sequences.shape == (2,)
        # Verify owner_max_contributors=6 capped the 10 peers down to 6 (4 retired)
        assert controller._metrics.get("owner_evidence_subsampled_dropped", 0.0) >= 4.0

        # Ensure v1 is activated on the owner runtime
        controller.poll(completed_step=3)
        st1 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        assert st1.base_version == 1

        # Round 2: submit 2 lag-1 (base_version=0) dynamic learners + fresh v1 cohort learners!
        cohort_v1: list[int] = []
        for idx in range(1, 5000):
            cid = 200_000 + idx * 7919
            if hash_sample_cohort_member(
                layer_ordinal=0,
                expert_id=0,
                base_version=1,
                composer_id=cid,
                owner_id=0,
                sample_k=16,
                fleet_size=256,
            ):
                cohort_v1.append(cid)
                if len(cohort_v1) >= 4:
                    break

        dir2 = _make_strong_factor_row(runtime, seed=888, magnitude=0.9)
        for cid in [0, *cohort_v1]:
            ev = encode_federated_head_evidence(
                dir2,
                run_id=RUN_ID,
                membership_epoch=0,
                key=key,
                composer_id=cid,
                base_version=1,
                base_checksum=st1.checksum,
                snapshot_sequence=2,
                source_step=4,
                assignment_count=100,
                total_assignment_count=100,
                codec="hq4",
                semantics="absolute",
                adapter_scaling="rslora",
            ).artifact
            assert controller.receive_evidence(cid, ev) == EvidenceDisposition.ADMITTED

        for cid in lag1_cids:
            ev_lag = encode_federated_head_evidence(
                dir2,
                run_id=RUN_ID,
                membership_epoch=0,
                key=key,
                composer_id=cid,
                base_version=0,
                base_checksum=st0.checksum,
                snapshot_sequence=1,
                source_step=4,
                assignment_count=100,
                total_assignment_count=100,
                codec="hq4",
                semantics="absolute",
                adapter_scaling="rslora",
            ).artifact
            assert controller.receive_evidence(cid, ev_lag) == EvidenceDisposition.ADMITTED

        controller._fold_ready_owner_evidence(completed_step=4)
        controller._flush_state_batches(completed_step=4)
        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and len(published) < 2:
            controller.poll(completed_step=5)
            time.sleep(0.02)
        assert len(published) >= 2, "real kit owner did not publish v2"
        art2 = published[1]
        assert art2.manifest.new_version == 2
        assert getattr(bridge, "evidence_reanchored", 0) >= 2, (
            f"expected >= 2 re-anchored rows, got {getattr(bridge, 'evidence_reanchored', 0)}"
        )
        assert (getattr(bridge, "_wire_stats", None) or {}).get("stale_lag_weighted_rows", 0.0) >= 2.0
    finally:
        controller.close()


def test_open_fleet_real_kit_owner_supports_owner_full_control_variate_and_norm_clip(monkeypatch):
    """Exact live-run merge_rule='owner_full_control_variate' + norm_clip works with
    dynamic 31-bit learners and clips an outlier contributor."""
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE", "norm_clip")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3.0")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4")
    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(
            sample_k=0,
            owner_max_contributors=16,
            stale_lag_alpha=0.5,
            reanchor_lag=2,
            open_fleet_sparse_fold=True,
        )
    )
    runtime, coord, bridge, controller, published = _build_real_owner(
        composer_id=0,
        world_size=2,
        merge_rule="owner_full_control_variate",
        expert_lane_policy=pol,
    )
    try:
        key = ExpertStateKey(0, 0)
        st0 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        codes_v0 = st0.codes.clone()
        base_dir = _make_strong_factor_row(runtime, seed=999, magnitude=0.8)
        outlier_dir = _make_strong_factor_row(runtime, seed=999, magnitude=80.0)
        cids = [0, 500_001, 500_002, 500_003, 500_004, 500_005]
        for idx, cid in enumerate(cids):
            vec = outlier_dir if idx == 5 else base_dir
            ev = encode_federated_head_evidence(
                vec,
                run_id=RUN_ID,
                membership_epoch=0,
                key=key,
                composer_id=cid,
                base_version=0,
                base_checksum=st0.checksum,
                snapshot_sequence=1,
                source_step=1,
                assignment_count=100,
                total_assignment_count=100,
                codec="hq4",
                semantics="absolute",
                adapter_scaling="rslora",
            ).artifact
            assert controller.receive_evidence(cid, ev) == EvidenceDisposition.ADMITTED

        controller._fold_ready_owner_evidence(completed_step=1)
        controller._flush_state_batches(completed_step=1)
        import time

        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and not published:
            controller.poll(completed_step=2)
            time.sleep(0.02)
        assert len(published) >= 1
        dec1 = decode_federated_expert_state(
            published[0].payload,
            codes_v0,
            expected_kind=published[0].manifest.kind,
            expected_base_version=published[0].manifest.base_version,
            expected_new_version=1,
            expected_state_checksum=published[0].manifest.new_checksum,
        )
        assert int((dec1.codes != codes_v0).sum().item()) > 0
        assert coord.robust_merge_clipped >= 1, "outlier dynamic learner was not norm-clipped!"
    finally:
        controller.close()


def test_open_fleet_controller_allows_quorum_above_owner_world_size():
    """Under sealed open_fleet_sparse_fold, evidence_quorum may exceed owner world_size
    (e.g., 8 learners with 1-4 owners); default static-fleet profile still refuses it."""
    policy_1k = extract_expert_lane_policy(scale_1k_expert_lane_config())
    _rt, _coord, bridge, prev_ctrl, _pub = _build_real_owner(world_size=2, expert_lane_policy=policy_1k)
    prev_ctrl.close()
    ctrl_cfg = FederatedReLoRAControllerConfig(
        evidence_bytes_per_step=1_000_000,
        state_bytes_per_step=1_000_000,
        evidence_quorum=8,
    )
    ctrl = FederatedReLoRAAsyncController(
        bridge,
        config=ctrl_cfg,
        send_evidence=lambda _a: None,
        send_state=lambda _a: None,
        expert_lane_policy=policy_1k,
    )
    try:
        assert ctrl.evidence_quorum == 8
    finally:
        ctrl.close()

    # Default static-fleet policy MUST still fail closed when evidence_quorum > world_size.
    _rt_d, _coord_d, bridge_d, prev_ctrl_d, _pub_d = _build_real_owner(world_size=2, expert_lane_policy=None)
    prev_ctrl_d.close()
    with pytest.raises(ValueError, match="exceeds the fleet"):
        FederatedReLoRAAsyncController(
            bridge_d,
            config=ctrl_cfg,
            send_evidence=lambda _a: None,
            send_state=lambda _a: None,
            expert_lane_policy=None,
        )
