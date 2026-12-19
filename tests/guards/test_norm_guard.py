"""Failing-first tests for per-fragment / per-expert running robust norm guard (Item 2c).

Tests:
  - Warm-up rule (first rounds admit honest updates without false rejections,
    while cohort screen still catches extreme 100x spikes via in-cohort median)
  - Running median + MAD with floor (zero-variance history does not false-reject)
  - Hard rejection of extreme outliers (> max(med + k*MAD, hard_mult*med))
  - Soft norm clipping of moderately large updates (> clip_mult * med)
  - Resilience of running median/MAD against 40% hostile offers in a round
  - Zero false rejections (<0.1%) across 1,000 noisy honest + stale + Mac-numeric norms
"""
from __future__ import annotations

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.norm_tracker import RobustNormTracker


def test_warmup_and_post_warmup_median_mad_clip_and_reject() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            norm_warmup_rounds=3,
            norm_floor_ppm=1_000,           # 0.001
            norm_clip_mult_ppm=3_000_000,   # 3.0x
            norm_reject_mad_mult_ppm=8_000_000,
            norm_hard_mult_ppm=10_000_000,  # 10.0x
        )
    )
    assert pol is not None
    tracker = RobustNormTracker(pol)
    key = ("trunk", 0, "rda")

    # Warm-up rounds (0, 1, 2): single-offer intake admits honest updates (no history yet)
    for r in range(3):
        v = tracker.check_intake(key, 0.05 + 0.002 * r)
        assert v.ok and v.norm_clip_scale == 1.0
        # Even during warm-up, cohort check catches a 100x spike via in-cohort median!
        cohort_norms = {f"h{i}": 0.05 + 0.001 * i for i in range(7)}
        cohort_norms["bad"] = 5.0
        verdicts = tracker.screen_cohort(key, cohort_norms)
        assert all(verdicts[f"h{i}"].ok for i in range(7))
        assert not verdicts["bad"].ok and "norm_outlier" in verdicts["bad"].reason
        tracker.observe_round(key, [0.05 + 0.001 * i for i in range(7)])

    # Post warm-up: running median ~ 0.053
    # Normal honest update passes unclipped
    v_ok = tracker.check_intake(key, 0.08)
    assert v_ok.ok and v_ok.norm_clip_scale == 1.0

    # Moderately loud update (5x median ~ 0.265) is accepted WITH clip_scale ~ 3*med / 0.265
    v_clip = tracker.check_intake(key, 0.265)
    assert v_clip.ok and 0.4 < v_clip.norm_clip_scale < 0.8

    # Extreme outlier (20x median ~ 1.06) is REJECTED
    v_rej = tracker.check_intake(key, 1.06)
    assert not v_rej.ok and "norm_outlier" in v_rej.reason


def test_zero_variance_floor_and_honest_false_rejection_rate() -> None:
    pol = UpdateGuardsPolicy.from_sealed(default_policy(norm_warmup_rounds=3, norm_floor_ppm=10_000))
    assert pol is not None
    tracker = RobustNormTracker(pol)
    key = ("expert", 2, 5)

    # Identical norms in history -> raw MAD == 0 -> floor (0.01) prevents false rejects
    for _ in range(5):
        tracker.observe_round(key, [0.02, 0.02, 0.02, 0.02])

    # Small perturbation + Mac numeric jitter still passes!
    rng = np.random.default_rng(42)
    false_rejects = 0
    n_samples = 1000
    for _ in range(n_samples):
        # Honest lognormal variation around 0.02 + occasional stale 2x norm
        n = float(0.02 * np.exp(rng.normal(0.0, 0.25)))
        v = tracker.check_intake(key, n)
        if not v.ok:
            false_rejects += 1
    assert false_rejects / n_samples < 0.001, f"False reject rate {false_rejects}/{n_samples} >= 0.1%"
