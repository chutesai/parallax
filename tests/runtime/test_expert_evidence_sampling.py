"""Failing-first tests for dynamic-ID contributor sampling, owner-side O(k) cap, clipping, and hq4 (W8 row 8.7)."""
from __future__ import annotations

import types

import pytest
import torch

from mesh.model.federated_relora import FederatedReLoRAConfig, FederatedReLoRACoordinator
from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.expert_sync_scale import sampling_variance_summary
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence


def test_dynamic_composer_ids_in_evidence_cohort():
    """Dynamic 31-bit composer IDs (>= world_size) must be sampled uniformly in O(1), rotating per version."""
    from mesh.runtime.legacy_expert_profile import (
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(sample_k=32, sample_fleet_size=1000)
    )

    # 1,000 arbitrary dynamic 31-bit composer IDs (zero pre-sealed dense 0..N-1 IDs)
    dynamic_ids = [1_000_000 + i * 7919 for i in range(1000)]
    owner_id = 0  # physical owner for expert 0
    selected_v1 = []
    selected_v2 = []
    for cid in dynamic_ids:
        stub = types.SimpleNamespace(composer_id=cid, world_size=1000, _expert_policy=pol)
        if FederatedReLoRAAsyncController._in_evidence_cohort(stub, 0, 0, 1):
            selected_v1.append(cid)
        if FederatedReLoRAAsyncController._in_evidence_cohort(stub, 0, 0, 2):
            selected_v2.append(cid)

    # Owner is ALWAYS included
    owner_stub = types.SimpleNamespace(composer_id=owner_id, world_size=1000, _expert_policy=pol)
    assert FederatedReLoRAAsyncController._in_evidence_cohort(owner_stub, 0, 0, 1)

    # Expected ~32 out of 1,000 (wide 5-sigma band: 10..70)
    assert 10 <= len(selected_v1) <= 70, f"unexpected sample count: {len(selected_v1)}"
    assert 10 <= len(selected_v2) <= 70, f"unexpected sample count: {len(selected_v2)}"
    # Cohort rotates across versions (not identical)
    assert set(selected_v1) != set(selected_v2)


def test_owner_subsample_caps_1000_evidence_rows_and_preserves_clipping():
    """Owner-side subsampling bounds fold cost to O(k), is order-invariant, and keeps 3x-median clipping active."""
    from mesh.runtime.legacy_expert_profile import (
        DEFAULT_EXPERT_LANE_POLICY,
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    pol_cap = extract_expert_lane_policy(
        scale_1k_expert_lane_config(sample_k=0, owner_max_contributors=16)
    )

    # Build 1,000 synthetic evidence artifacts (owner=0 + 999 dynamic learners)
    key = ExpertStateKey(0, 0)
    dummy_row = torch.zeros(512, dtype=torch.bfloat16)
    roster = []
    for idx in range(1000):
        cid = 0 if idx == 0 else 2_000_000 + idx
        ev = encode_federated_head_evidence(
            dummy_row,
            run_id="r1",
            membership_epoch=0,
            key=key,
            composer_id=cid,
            base_version=1,
            snapshot_sequence=1,
            source_step=32,
            assignment_count=10,
            total_assignment_count=10,
            codec="hq4",
            semantics="absolute",
        ).artifact
        roster.append(ev)

    ctrl = types.SimpleNamespace(composer_id=0, _metrics={}, _expert_policy=pol_cap)
    kept_a = FederatedReLoRAAsyncController._subsample_owner_roster(ctrl, key, 1, tuple(roster))
    kept_b = FederatedReLoRAAsyncController._subsample_owner_roster(ctrl, key, 1, tuple(reversed(roster)))

    assert len(kept_a) == 17  # owner + 16 peers
    assert [e.manifest.composer_id for e in kept_a] == [e.manifest.composer_id for e in kept_b]
    assert 0 in {e.manifest.composer_id for e in kept_a}
    assert ctrl._metrics["owner_evidence_subsampled_dropped"] >= 983

    # Kill switch = default policy (owner_max_contributors=0) keeps all 1,000 rows
    ctrl._expert_policy = DEFAULT_EXPERT_LANE_POLICY
    kept_all = FederatedReLoRAAsyncController._subsample_owner_roster(ctrl, key, 1, tuple(roster))
    assert len(kept_all) == 1000

    # Verify 3x-median norm clipping stays active on the sampled cohort (k+1 = 17 >= min_clients=4)
    rt = types.SimpleNamespace(
        _robust_merge_min_clients=4,
        _robust_merge_multiplier=3.0,
        robust_merge_clipped=0,
        robust_merge_considered=0,
    )
    norms = torch.ones(17, dtype=torch.float32)
    norms[5] = 100.0  # 100x outlier
    participating = torch.ones(17, dtype=torch.bool)
    scales = FederatedReLoRACoordinator._clip_client_scales(rt, [norms], participating)
    assert scales[0] is not None
    assert float(scales[0][5].item()) == pytest.approx(3.0 / 100.0, rel=1e-5)
    assert float(scales[0][0].item()) == pytest.approx(1.0, rel=1e-5)
    assert rt.robust_merge_clipped == 1


def test_sampling_statistical_effect_and_hq4_env_override(monkeypatch):
    """Empirical sampling variance matches analytical finite-population formula, and hq4 env override works."""
    g = torch.Generator().manual_seed(12345)
    N = 1000
    k = 16
    pop = torch.randn(N, 64, generator=g)
    pop_mean = pop.mean(dim=0)
    pop_var = pop.var(dim=0, unbiased=True).mean().item()

    trials = 400
    errs = []
    for _ in range(trials):
        idx = torch.randperm(N, generator=g)[:k]
        sample_mean = pop[idx].mean(dim=0)
        errs.append(float(((sample_mean - pop_mean) ** 2).mean().item()))
    empirical_var = sum(errs) / len(errs)
    theory = sampling_variance_summary(fleet_size=N, sample_k=k, adapter_rank=32)
    expected_var = pop_var * theory["variance_ratio_vs_single_node"]
    assert empirical_var == pytest.approx(expected_var, rel=0.20)
    assert theory["combined_adapter_rank"] == 17 * 32

    # Env override for factor_wire_format
    monkeypatch.setenv("MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT", "hq4")
    cfg = FederatedReLoRAConfig(rank=32)
    assert cfg.factor_wire_format == "hq4"

    # Validated 1k profile
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

    prof = scale_1k_expert_lane_config(sample_k=16, max_staleness_versions=4)
    assert prof["env"]["MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT"] == "hq4"
    assert prof["env"]["MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE"] == "16"
    assert prof["env"]["MESH_EVL_MAX_STALENESS_VERSIONS"] == "4"


def test_owner_rejects_non_cohort_evidence_and_preserves_unselected_rows():
    """Owner must verify cohort membership (rejecting spoofed non-cohort submissions)
    and return unselected valid rows explicitly rather than silently destroying them."""
    from mesh.runtime.expert_sync_scale import hash_sample_cohort_member
    from mesh.runtime.legacy_expert_profile import (
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(
            sample_k=16,
            sample_fleet_size=1000,
            owner_max_contributors=8,
        )
    )

    key = ExpertStateKey(0, 0)
    dummy_row = torch.zeros(512, dtype=torch.bfloat16)

    def _mk_ev(cid: int, base_ver: int = 1):
        return encode_federated_head_evidence(
            dummy_row,
            run_id="r1",
            membership_epoch=0,
            key=key,
            composer_id=cid,
            base_version=base_ver,
            snapshot_sequence=1,
            source_step=32,
            assignment_count=10,
            total_assignment_count=10,
            codec="hq4",
            semantics="absolute",
        ).artifact

    # Find 12 valid cohort members and 20 non-cohort spoofers at base_version=1
    cohort_ids = []
    non_cohort_ids = []
    for cid in range(1, 5000):
        in_c = hash_sample_cohort_member(
            layer_ordinal=0, expert_id=0, base_version=1,
            composer_id=cid, owner_id=0, sample_k=16, fleet_size=1000,
        )
        if in_c and len(cohort_ids) < 12:
            cohort_ids.append(cid)
        elif not in_c and len(non_cohort_ids) < 20:
            non_cohort_ids.append(cid)
        if len(cohort_ids) == 12 and len(non_cohort_ids) == 20:
            break

    roster = [_mk_ev(0)] + [_mk_ev(c) for c in cohort_ids] + [_mk_ev(c) for c in non_cohort_ids]
    ctrl = types.SimpleNamespace(composer_id=0, world_size=1000, _metrics={}, _expert_policy=pol)

    kept, unselected, rejected = FederatedReLoRAAsyncController._filter_and_subsample_owner_roster(
        ctrl, key, 1, tuple(roster),
    )
    kept_ids = {int(e.manifest.composer_id) for e in kept}
    unselected_ids = {int(e.manifest.composer_id) for e in unselected}
    rejected_ids = {int(e.manifest.composer_id) for e in rejected}

    assert rejected_ids == set(non_cohort_ids), "non-cohort learners were not rejected by owner"
    assert kept_ids.isdisjoint(non_cohort_ids)
    assert 0 in kept_ids
    assert len(kept) == 9  # owner + 8 capped cohort peers
    assert len(unselected) == 4  # remaining 4 valid cohort peers preserved, not destroyed
    assert unselected_ids == set(cohort_ids) - (kept_ids - {0})
    assert ctrl._metrics["owner_evidence_non_cohort_rejected"] == 20.0


def test_scale_1k_profile_wired_into_run_object_policy(monkeypatch):
    """lambda_profile_policy wires scale_1k_expert_lane_config when expert_profile='scale_1k' and preserves default otherwise."""
    from mesh.control.trunk_authority import lambda_profile_policy

    monkeypatch.delenv("MESH_EXPERT_LANE_PROFILE", raising=False)
    default_pol = lambda_profile_policy(run_id="r-def", relays=["127.0.0.1:9500"])
    assert default_pol["expert_lane_config"]["profile"] == "prior-run-expert-v1"
    assert "MESH_EVL_ROUTED_SYNC" not in default_pol["expert_lane_config"]["env"]

    scale_pol = lambda_profile_policy(
        run_id="r-1k", relays=["127.0.0.1:9500"], expert_profile="scale_1k",
    )
    cfg = scale_pol["expert_lane_config"]
    assert cfg["profile"] == "scale-1k-expert-v1"
    assert cfg["env"]["MESH_EVL_ROUTED_SYNC"] == "1"
    assert cfg["env"]["MESH_EVL_BOUNDED_SLOTS"] == "1"
    assert cfg["env"]["MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT"] == "1"
    assert cfg["env"]["MESH_FEDERATED_RELORA_FACTOR_WIRE_FORMAT"] == "hq4"
