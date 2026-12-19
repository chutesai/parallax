"""Failing-first tests for duplicate & near-duplicate cross-identity detector (Item 2e).

Tests:
  - Catches exact content duplicates sent by different identities (Sybils/free-riders)
    even when envelope headers (`node_id`, `offer_id`) differ
  - Catches cross-round replay/free-riding from a previous round
  - Catches perturbed near-duplicate colluder clusters (`cosine >= 0.995`) under
    both `reject_cluster` and `downweight_cluster` actions
  - Zero false positives on honest learners sharing a true gradient + mini-batch noise
"""
from __future__ import annotations

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.dedup import DuplicateDetector


def test_dedup_catches_exact_and_near_duplicate_colluders_without_honest_fp() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            near_dup_cosine_ppm=995_000,
            near_dup_max_cluster_size=2,
            near_dup_action="reject_cluster",
            exact_dup_action="reject_later",
            duplicate_window_rounds=4,
        )
    )
    assert pol is not None
    det = DuplicateDetector(pol)
    rng = np.random.default_rng(99)
    d = 4096
    true_grad = rng.normal(0.0, 0.01, size=d).astype(np.float32)

    # 16 honest learners with realistic independent mini-batch noise
    offers: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for i in range(16):
        vec = true_grad + rng.normal(0.0, 0.01, size=d).astype(np.float32)
        pos = np.sort(rng.choice(d, size=d // 8, replace=False)).astype(np.int64)
        offers[f"o_h{i}"] = (f"honest-{i}", pos, vec[pos])

    # 5 Sybil colluders sending perturbed copies of the same poisoned vector (cos > 0.998)
    poison = -true_grad
    p_pos = np.sort(rng.choice(d, size=d // 8, replace=False)).astype(np.int64)
    p_vals = poison[p_pos]
    for j in range(5):
        jitter = rng.normal(0.0, 1e-4, size=p_vals.size).astype(np.float32)
        offers[f"o_c{j}"] = (f"colluder-{j}", p_pos, p_vals + jitter)

    # 1 exact free-rider copying honest-0's exact (pos, vals)
    h0_pos, h0_vals = offers["o_h0"][1], offers["o_h0"][2]
    offers["o_fr"] = ("freerider-1", h0_pos.copy(), h0_vals.copy())

    verdicts, stats = det.screen_sparse_round("trunk:0:rda", round_id=1, offers=offers, numel=d)
    # Honest learners 1..15 all pass (0 false positives)
    for i in range(1, 16):
        assert verdicts[f"o_h{i}"].ok, f"Honest {i} falsely rejected: {verdicts[f'o_h{i}']}"
    # All 5 colluders rejected!
    for j in range(5):
        assert not verdicts[f"o_c{j}"].ok and "near_dup" in verdicts[f"o_c{j}"].reason
    # Exact free-rider rejected!
    assert not verdicts["o_fr"].ok and "exact_dup" in verdicts["o_fr"].reason
    assert stats["colluder_clusters"] >= 1

    # Round 2: another free-rider replays honest-1's round-1 update -> rejected cross-round!
    h1_pos, h1_vals = offers["o_h1"][1], offers["o_h1"][2]
    r2_offers = {
        "r2_h1": ("honest-1", np.sort(rng.choice(d, size=d // 8, replace=False)).astype(np.int64), rng.normal(0.0, 0.01, size=d // 8).astype(np.float32)),
        "r2_replay": ("freerider-2", h1_pos.copy(), h1_vals.copy()),
    }
    v2, _ = det.screen_sparse_round("trunk:0:rda", round_id=2, offers=r2_offers, numel=d)
    assert v2["r2_h1"].ok
    assert not v2["r2_replay"].ok and "replay" in v2["r2_replay"].reason


def test_dedup_downweight_cluster_mode() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            near_dup_cosine_ppm=995_000,
            near_dup_max_cluster_size=2,
            near_dup_action="downweight_cluster",
        )
    )
    assert pol is not None
    det = DuplicateDetector(pol)
    rng = np.random.default_rng(7)
    d = 1024
    vec = rng.normal(0.0, 0.01, size=d).astype(np.float32)
    offers = {
        f"c{j}": (f"sybil-{j}", vec + rng.normal(0.0, 1e-5, size=d).astype(np.float32))
        for j in range(4)
    }
    verdicts, _ = det.screen_dense_round("expert:0:0", round_id=1, offers=offers)
    # In downweight_cluster mode, 4 Sybils are each scaled by 1/4 = 0.25 (total weight == 1 honest node)
    for j in range(4):
        assert verdicts[f"c{j}"].ok
        assert abs(verdicts[f"c{j}"].weight_scale - 0.25) < 1e-6
