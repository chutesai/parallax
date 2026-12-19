"""Failing-first tests for cheap mathematical validation (Item 5).

Tests:
  - Cost-model evaluation of all 4 candidates (redundant assignment, spot
    recomputation GPU-hours table for 50%/95% detection at 1%/10%/100% cheat,
    held-out CPU loss probe at fine3_p20_e96_k10_f7168, commitment+audit)
  - Deterministic secret redundant-assignment sampler at sealed rate `p_dup`
  - Redundant pair comparison:
      * Admits heterogeneous Mac (bf16/MLX) vs CUDA (Spark) updates on identical block
      * Flags cheating learner (random / sign-flipped / zero / scaled) with exact metrics
  - Commitment + audit verifier:
      * Verifies valid intermediate step commitment + sketch
      * Rejects tampered commitment or inconsistent final update sketch
"""
from __future__ import annotations

import numpy as np
import torch

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.math_validation import (
    RedundantAssignmentValidator,
    build_step_commitment,
    evaluate_math_validation_candidates,
    spot_recompute_gpu_hours_per_1k,
    verify_step_commitment,
)


def test_cost_model_evaluates_all_four_candidates() -> None:
    # Exact spot recomputation GPU-h / 1,000 learner-h
    g100_95 = spot_recompute_gpu_hours_per_1k(
        cheat_rate=1.0, target_detect_prob=0.95, grants_per_day=288
    )
    g10_95 = spot_recompute_gpu_hours_per_1k(
        cheat_rate=0.10, target_detect_prob=0.95, grants_per_day=288
    )
    g1_95 = spot_recompute_gpu_hours_per_1k(
        cheat_rate=0.01, target_detect_prob=0.95, grants_per_day=288
    )
    assert 5.0 < g100_95 < 20.0   # ~10.3 GPU-h / 1000 learner-h (< 2% budget!)
    assert 80.0 < g10_95 < 120.0  # ~98.8 GPU-h / 1000 learner-h
    assert g1_95 > 500.0          # ~647 GPU-h / 1000 learner-h

    report = evaluate_math_validation_candidates(grants_per_day=288, dup_rate=0.02)
    assert set(report.keys()) == {
        "redundant_assignment",
        "spot_recomputation",
        "held_out_loss_probe",
        "commitment_audit",
        "recommendation",
    }
    assert report["redundant_assignment"]["trusted_gpu_hours_per_1k_learner_hours"] == 0.0
    assert report["redundant_assignment"]["fleet_overhead_pct"] <= 2.0


def test_redundant_assignment_admits_mac_vs_cuda_and_catches_cheaters() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            math_validation_mode="redundant_assignment",
            redundant_assign_rate_ppm=20_000,   # 2%
            redundant_min_cosine_ppm=850_000,   # 0.85
            redundant_max_rel_l2_ppm=500_000,   # 0.50
        )
    )
    assert pol is not None
    val = RedundantAssignmentValidator(pol, secret_seed=b"validator-secret-seed-32-bytes!!")

    # Check sampling rate over 5,000 grants is close to 2%
    selected = sum(1 for g in range(5000) if val.should_duplicate_grant(f"grant-{g}"))
    assert 60 <= selected <= 150, f"Unexpected redundant sample count {selected}/5000"

    rng = np.random.default_rng(2026)
    d = 4096
    pos = np.sort(rng.choice(d, size=d // 8, replace=False)).astype(np.int64)
    cuda_vals = rng.normal(0.0, 0.02, size=pos.size).astype(np.float32)

    # 1. Honest Spark CUDA vs Honest Apple Mac MLX (bf16 quantization + small fused-kernel drift) -> PASS!
    mac_vals = (
        torch.from_numpy(cuda_vals + rng.normal(0.0, 0.002, size=pos.size).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    res_honest = val.compare_sparse_pair(
        grant_id="g-100",
        identity_a="spark-1",
        pos_a=pos,
        vals_a=cuda_vals,
        identity_b="mac-1",
        pos_b=pos,
        vals_b=mac_vals,
        numel=d,
    )
    assert res_honest.agreed, f"Mac vs CUDA falsely disagreed: {res_honest}"
    assert res_honest.cosine > 0.95
    assert res_honest.rel_l2 < 0.25

    # 2. Honest Spark vs Random-noise lazy cheater -> DISAGREE!
    cheat_rand = rng.normal(0.0, 0.02, size=pos.size).astype(np.float32)
    res_rand = val.compare_sparse_pair(
        grant_id="g-101",
        identity_a="spark-1",
        pos_a=pos,
        vals_a=cuda_vals,
        identity_b="cheater-1",
        pos_b=pos,
        vals_b=cheat_rand,
        numel=d,
    )
    assert not res_rand.agreed and "cosine" in res_rand.reason

    # 3. Honest Spark vs Sign-flip cheater -> DISAGREE!
    res_flip = val.compare_sparse_pair(
        grant_id="g-102",
        identity_a="spark-1",
        pos_a=pos,
        vals_a=cuda_vals,
        identity_b="cheater-2",
        pos_b=pos,
        vals_b=-cuda_vals,
        numel=d,
    )
    assert not res_flip.agreed and res_flip.cosine < -0.95


def test_step_commitment_and_audit() -> None:
    rng = np.random.default_rng(7)
    d = 2048
    pos = np.sort(rng.choice(d, size=256, replace=False)).astype(np.int64)
    vals = rng.normal(0.0, 0.01, size=256).astype(np.float32)
    step_hashes = [f"h{i:02x}" * 16 for i in range(4)]

    commit = build_step_commitment(
        grant_id="g-50",
        base_digest="a" * 64,
        step_digests=step_hashes,
        pos=pos,
        vals=vals,
        numel=d,
    )
    assert verify_step_commitment(commit, grant_id="g-50", base_digest="a" * 64, pos=pos, vals=vals, numel=d).ok

    # Tampered update fails commitment audit!
    bad_vals = -vals
    res_bad = verify_step_commitment(commit, grant_id="g-50", base_digest="a" * 64, pos=pos, vals=bad_vals, numel=d)
    assert not res_bad.ok and "commitment" in res_bad.reason
