"""A sealed norm prior bounds the baseline from above; it must not hold it far above honest norms.

The hostile matrix showed the sealed `public_v1` profile blind to a random update at many times the
honest norm on a shape whose honest norms sit far below the profile's priors: the baseline was
held within 4x of the prior on BOTH sides, so it could never come down to what honest learners
send. The prior now caps the baseline only from above; downward it follows the honest cohorts.
"""
from __future__ import annotations

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy
from mesh.guards.norm_tracker import RobustNormTracker

KEY = ("trunk", 0, "rda")


def _tracker() -> RobustNormTracker:
    pol = UpdateGuardsPolicy.from_sealed(public_v1_policy())
    assert pol is not None and pol.norm_prior_rda == 1.80
    return RobustNormTracker(pol)


def _honest_round(tr: RobustNormTracker, rng, round_id: int, centre: float = 0.05, k: int = 8):
    norms = {f"h{i}": float(centre * (1.0 + 0.1 * rng.standard_normal())) for i in range(k)}
    verdicts = tr.screen_cohort(KEY, norms, round_id=round_id)
    assert all(v.ok for v in verdicts.values()), "an honest cohort far below the prior must never be rejected"
    tr.observe_round(KEY, [norms[k_] * verdicts[k_].norm_clip_scale for k_ in norms], round_id=round_id)
    return norms


def test_baseline_comes_down_to_honest_norms_far_below_the_prior() -> None:
    tr = _tracker()
    rng = np.random.default_rng(7)
    for r in range(1, 17):
        _honest_round(tr, rng, r)
    snap = tr.snapshot(KEY, round_id=17)
    assert snap.median <= 0.10, f"baseline still {snap.median:.3f} against honest 0.05 after 16 rounds"
    # A lone offer at 15 times the honest norm (far below the old floor of prior/4 = 0.45) is now stopped.
    norms = {f"h{i}": 0.05 for i in range(7)}
    norms["attacker"] = 0.75
    verdicts = tr.screen_cohort(KEY, norms, round_id=17)
    assert not verdicts["attacker"].ok and verdicts["attacker"].reason.startswith("guard_norm_outlier")
    assert all(verdicts[f"h{i}"].ok and verdicts[f"h{i}"].norm_clip_scale == 1.0 for i in range(7))
    # And one at 2.9 times honest is clipped to nothing more than three times the honest median.
    norms["attacker"] = 0.30
    v = tr.screen_cohort(KEY, norms, round_id=17)["attacker"]
    assert v.ok and v.norm_clip_scale < 1.0 and 0.30 * v.norm_clip_scale <= 3.0 * snap.median + 1e-9


def test_prior_still_caps_the_baseline_from_above() -> None:
    tr = _tracker()
    # A Sybil majority pushing upward for 60 rounds: 5 of 8 at the edge of what is accepted.
    for r in range(1, 61):
        snap = tr.snapshot(KEY, round_id=r)
        edge = 0.99 * snap.clip_bound
        norms = {f"s{i}": edge for i in range(5)}
        norms.update({f"h{i}": 1.8 for i in range(3)})
        verdicts = tr.screen_cohort(KEY, norms, round_id=r)
        tr.observe_round(KEY, [norms[k] * verdicts[k].norm_clip_scale for k in norms if verdicts[k].ok], round_id=r)
    assert tr.snapshot(KEY, round_id=61).median <= 1.80 * 4.0 + 1e-9


def test_one_low_round_does_not_drag_the_baseline_down() -> None:
    tr = _tracker()
    rng = np.random.default_rng(11)
    for r in range(1, 9):
        _honest_round(tr, rng, r, centre=1.8)
    before = tr.snapshot(KEY, round_id=9).median
    tr.observe_round(KEY, [1e-7] * 8, round_id=9)   # one cohort of near-zero updates
    after = tr.snapshot(KEY, round_id=10).median
    assert after >= 0.9 * before
    norms = {f"h{i}": 1.8 for i in range(8)}
    assert all(v.ok and v.norm_clip_scale == 1.0 for v in tr.screen_cohort(KEY, norms, round_id=10).values())
