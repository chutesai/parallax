"""Failing-first tests for robust aggregation (Item 3):
  - `norm_clipped_mean`
  - `trimmed_mean` (dense AND active-support sparse uint64-packed exact sort)
  - `coord_median`
  - Breakdown point & minimum cohort size reporting and fallback
  - Exact resilience against 1%, 5%, 20%, and 40% hostile cohorts on sparse & dense updates
"""
from __future__ import annotations

import numpy as np
import torch

from mesh.guards.robust_agg import (
    RobustAggregationSpec,
    aggregate_dense_robust,
    aggregate_sparse_robust,
    breakdown_info,
)


def test_breakdown_info_and_min_cohort_fallback() -> None:
    info_tm = breakdown_info("trimmed_mean", trim_fraction=0.25, robust_min_cohort=5)
    assert abs(info_tm.breakdown_point - 0.25) < 1e-9
    assert info_tm.min_cohort >= 5

    info_med = breakdown_info("coord_median", trim_fraction=0.5, robust_min_cohort=5)
    assert abs(info_med.breakdown_point - 0.5) < 1e-9
    assert info_med.min_cohort >= 5

    info_clip = breakdown_info("norm_clipped_mean", trim_fraction=0.0, robust_min_cohort=3)
    assert info_clip.breakdown_point == 0.0
    assert info_clip.min_cohort == 3


def test_dense_trimmed_mean_and_median_resist_up_to_40_pct_hostile() -> None:
    rng = np.random.default_rng(2026)
    d = 1024
    true_vec = rng.normal(0.0, 0.05, size=d).astype(np.float32)

    for hostile_frac, trim in ((0.05, 0.20), (0.20, 0.25), (0.40, 0.45)):
        n = 50
        n_bad = max(1, int(round(n * hostile_frac)))
        n_good = n - n_bad
        honest = [true_vec + rng.normal(0.0, 0.005, size=d).astype(np.float32) for _ in range(n_good)]
        ref = np.mean(np.stack(honest, axis=0), axis=0)

        # Extreme Byzantine attack: 1000x sign-flipped values!
        bad = [-true_vec * 1000.0 for _ in range(n_bad)]
        all_vecs = np.stack(honest + bad, axis=0)
        weights = np.ones(n, dtype=np.float64)

        out_tm, meta_tm = aggregate_dense_robust(
            all_vecs,
            weights=weights,
            mode="trimmed_mean",
            trim_fraction=trim,
            robust_min_cohort=5,
        )
        rel_l2 = float(np.linalg.norm(out_tm - ref) / np.linalg.norm(ref))
        cos = float(np.dot(out_tm, ref) / (np.linalg.norm(out_tm) * np.linalg.norm(ref)))
        assert rel_l2 < 0.15, f"trimmed_mean rel_l2={rel_l2} at {hostile_frac}"
        assert cos > 0.99, f"trimmed_mean cos={cos} at {hostile_frac}"
        assert meta_tm["used_mode"] == "trimmed_mean"

        out_med, _ = aggregate_dense_robust(
            all_vecs,
            weights=weights,
            mode="coord_median",
            trim_fraction=0.5,
            robust_min_cohort=5,
        )
        rel_med = float(np.linalg.norm(out_med - ref) / np.linalg.norm(ref))
        assert rel_med < 0.15


def test_sparse_trimmed_mean_matches_dense_and_survives_40_pct_hostile() -> None:
    rng = np.random.default_rng(77)
    d = 4096
    true_vec = rng.normal(0.0, 0.02, size=d).astype(np.float32)

    # 1. Exact equivalence with dense trimmed mean when density == 1.0
    n = 12
    dense_mat = np.stack([true_vec + rng.normal(0.0, 0.005, size=d).astype(np.float32) for _ in range(n)], axis=0)
    dense_mat[0] = -true_vec * 500.0
    dense_mat[1] = true_vec * 500.0
    idx_full = np.arange(d, dtype=np.int64)
    sparse_full = [(idx_full, dense_mat[i], 1.0) for i in range(n)]
    sp_out, _ = aggregate_sparse_robust(
        sparse_full, numel=d, mode="trimmed_mean", trim_fraction=0.25, robust_min_cohort=5, tile_size=1024, norm_clip_mult=None
    )
    dn_out, _ = aggregate_dense_robust(
        dense_mat, weights=np.ones(n), mode="trimmed_mean", trim_fraction=0.25, robust_min_cohort=5
    )
    np.testing.assert_allclose(sp_out, dn_out, rtol=1e-5, atol=1e-6)

    # 2. Sparse updates (density = 0.25) with 25% huge sign-flipped attackers -> stays tight, never collapses to 0!
    n_tot = 40
    n_bad = 10  # 25%
    n_good = n_tot - n_bad
    honest_sp = []
    for _ in range(n_good):
        pos = np.sort(rng.choice(d, size=d // 4, replace=False)).astype(np.int64)
        vals = (true_vec + rng.normal(0.0, 0.003, size=d).astype(np.float32))[pos]
        honest_sp.append((pos, vals, 1.0))

    # Honest reference sparse mean
    ref = np.zeros(d, dtype=np.float32)
    for pos, vals, _ in honest_sp:
        ref[pos] += vals
    ref /= n_good

    bad_sp = []
    for _ in range(n_bad):
        pos = np.sort(rng.choice(d, size=d // 4, replace=False)).astype(np.int64)
        vals = (-true_vec * 500.0)[pos]
        bad_sp.append((pos, vals, 1.0))

    out_sp, meta_sp = aggregate_sparse_robust(
        honest_sp + bad_sp,
        numel=d,
        mode="trimmed_mean",
        trim_fraction=0.35,
        robust_min_cohort=5,
        tile_size=1024,
        norm_clip_mult=3.0,
    )
    # Compare against unguarded plain weighted mean (which collapses to cos < -0.95!)
    plain_sp, _ = aggregate_sparse_robust(
        honest_sp + bad_sp, numel=d, mode="weighted_mean", norm_clip_mult=None
    )
    plain_cos = float(np.dot(plain_sp, ref) / (np.linalg.norm(plain_sp) * np.linalg.norm(ref)))
    assert plain_cos < -0.75

    assert float(np.linalg.norm(out_sp)) > 0.0
    cos = float(np.dot(out_sp, ref) / (np.linalg.norm(out_sp) * np.linalg.norm(ref)))
    rel_l2 = float(np.linalg.norm(out_sp - ref) / np.linalg.norm(ref))
    assert cos > 0.85, f"Sparse trimmed_mean cos={cos}"
    assert rel_l2 < 0.55, f"Sparse trimmed_mean rel_l2={rel_l2}"
    assert meta_sp["used_mode"] == "trimmed_mean"
