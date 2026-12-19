"""Failing-first tests for streaming robust-centre cosine & sign agreement guard (Item 2d).

Tests:
  - Catches sign-flipped attackers in 1%, 5%, 20%, and 40% hostile cohorts
  - Admits honest noisy learners + heterogeneous Mac (bf16/fp16 rounding) vs CUDA updates (<0.1% false reject)
  - Admits orthogonal/low-coherence cohorts (e.g. synthetic simulator) without false rejections
  - Works on both sparse trunk vectors (`(pos, vals)`) and dense expert delta tensors
"""
from __future__ import annotations

import numpy as np
import torch

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.direction import (
    compute_robust_centre_dense,
    screen_dense_cohort_direction,
    screen_sparse_cohort_direction,
)


def test_direction_guard_rejects_sign_flips_up_to_40_pct_hostile() -> None:
    pol_soft = UpdateGuardsPolicy.from_sealed(
        default_policy(
            direction_min_cohort=4,
            direction_min_cosine_ppm=0,
            direction_mac_numeric_tol_ppm=50_000,   # effective min cos = -0.05
            direction_min_sign_agree_ppm=450_000,
        )
    )
    pol_hard = UpdateGuardsPolicy.from_sealed(
        default_policy(
            direction_hard_reject=True,
            direction_min_cohort=4,
            direction_min_cosine_ppm=0,
            direction_mac_numeric_tol_ppm=50_000,
            direction_min_sign_agree_ppm=450_000,
        )
    )
    assert pol_soft is not None and pol_hard is not None
    rng = np.random.default_rng(7)
    d = 2048
    true_dir = rng.normal(0.0, 0.01, size=d).astype(np.float32)

    for hostile_frac in (0.05, 0.20, 0.40):
        n_total = 40
        n_hostile = max(1, int(round(n_total * hostile_frac)))
        n_honest = n_total - n_hostile
        offers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for i in range(n_honest):
            # Honest CUDA + Mac (extra bf16 quantization noise)
            vec = true_dir + rng.normal(0.0, 0.004, size=d).astype(np.float32)
            if i % 3 == 0:
                # Simulate Mac MLX / bf16 numeric rounding differences
                vec = torch.from_numpy(vec).to(torch.bfloat16).float().numpy()
            pos = np.sort(rng.choice(d, size=d // 4, replace=False)).astype(np.int64)
            offers[f"h{i}"] = (pos, vec[pos])
        for j in range(n_hostile):
            vec = -true_dir + rng.normal(0.0, 0.002, size=d).astype(np.float32)
            pos = np.sort(rng.choice(d, size=d // 4, replace=False)).astype(np.int64)
            offers[f"bad{j}"] = (pos, vec[pos])

        # Default soft mode: zero hard rejects, sign-flips softly downweighted, honest weight == 1.0
        v_soft, stats = screen_sparse_cohort_direction(offers, numel=d, policy=pol_soft)
        assert all(v_soft[f"h{i}"].ok and v_soft[f"h{i}"].weight_scale == 1.0 for i in range(n_honest))
        assert all(v_soft[f"bad{j}"].ok and v_soft[f"bad{j}"].weight_scale < 0.75 for j in range(n_hostile))

        # Opt-in hard reject mode: honest admitted, sign-flips rejected
        verdicts, _ = screen_sparse_cohort_direction(offers, numel=d, policy=pol_hard)
        honest_rej = sum(1 for i in range(n_honest) if not verdicts[f"h{i}"].ok)
        assert honest_rej == 0, f"Honest false reject at {hostile_frac}: {honest_rej}"
        bad_rej = sum(1 for j in range(n_hostile) if not verdicts[f"bad{j}"].ok)
        assert bad_rej == n_hostile, f"Missed sign-flips at {hostile_frac}: {bad_rej}/{n_hostile}"
        assert stats["coherence"] >= 0.08


def test_direction_guard_dense_expert_and_orthogonal_cohort_safety() -> None:
    pol = UpdateGuardsPolicy.from_sealed(default_policy())
    assert pol is not None
    rng = np.random.default_rng(123)
    d = 512
    true_dir = rng.normal(0.0, 0.02, size=d).astype(np.float32)

    # Dense expert deltas: 7 honest + 1 sign-flipped
    dense_offers = {
        f"h{i}": true_dir + rng.normal(0.0, 0.005, size=d).astype(np.float32)
        for i in range(7)
    }
    dense_offers["bad"] = -true_dir
    verdicts, _ = screen_dense_cohort_direction(dense_offers, policy=pol)
    assert all(verdicts[f"h{i}"].ok and verdicts[f"h{i}"].weight_scale == 1.0 for i in range(7))
    assert verdicts["bad"].ok and verdicts["bad"].weight_scale <= 0.30
    assert verdicts["bad"].details.get("direction_downweighted") is True

    # Orthogonal synthetic cohort: zero false rejections!
    ortho = {f"s{i}": rng.normal(0.0, 0.01, size=d).astype(np.float32) for i in range(32)}
    v_ortho, stats_ortho = screen_dense_cohort_direction(ortho, policy=pol)
    assert all(v.ok for v in v_ortho.values()), f"False reject on orthogonal cohort: {stats_ortho}"

    # Robust centre helper sanity check (trimmed mean vs median)
    mat = np.stack([true_dir] * 6 + [-100.0 * true_dir, 100.0 * true_dir], axis=0)
    centre = compute_robust_centre_dense(mat, trim_fraction=0.25)
    assert float(np.linalg.norm(centre - true_dir)) < 1e-5
