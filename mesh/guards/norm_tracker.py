"""Running robust per-fragment / per-expert norm tracker (Item 2c).

Maintains a bounded rolling window of per-round accepted norm medians, computing
median + scaled MAD (`1.4826 * median(|x - med|)`) with a sealed floor and a
warm-up rule for the first `norm_warmup_rounds` rounds.

- During warm-up: single-offer intake admits finite norms (delegating hard
  ceilings to `intake.py`), while cohort screening still catches extreme spikes
  using the in-cohort median/MAD (when cohort size >= 3).
- Post warm-up: rejects extreme norm outliers (`> max(med + k*MAD, hard_mult*med)`)
  and returns a deterministic `norm_clip_scale = clip_bound / norm` for offers
  exceeding `clip_mult * med`.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Sequence

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict

_MAD_TO_STD = 1.4826


# Largest factor by which one round may lower the per-round baseline entry.
_MAX_DOWN_STEP_RATIO = 2.0

@dataclass(frozen=True)
class NormSnapshot:
    rounds_observed: int
    warmed_up: bool
    median: float
    mad: float
    clip_bound: float
    reject_bound: float


class RobustNormTracker:
    """Tracks running median & MAD of update norms per fragment/class or expert key."""

    def __init__(self, policy: UpdateGuardsPolicy) -> None:
        self.policy = policy
        self._history: dict[Hashable, deque[float]] = {}
        self._consec_all_reject: dict[Hashable, int] = {}
        self._stage_for_key: dict[Hashable, int] = {}
        self._stage_anchor: dict[Hashable, float] = {}
        # First shift committed in a key's current stage after a sealed boundary: (stage, median).
        self._stage_base: dict[Hashable, tuple[int, float]] = {}

    def stage_for_round(self, round_id: int | None) -> int:
        if round_id is None:
            return 0
        r = int(round_id)
        bounds = getattr(self.policy, "norm_stage_boundaries", ()) or ()
        stage = 0
        for b in bounds:
            if r >= int(b):
                stage += 1
            else:
                break
        return stage

    def _resolve_key(self, key: Hashable, round_id: int | None = None) -> Hashable:
        """Key baselines to sealed schedule stage boundaries (C4 fix)."""
        if round_id is None:
            return key
        bounds = getattr(self.policy, "norm_stage_boundaries", ()) or ()
        if not bounds:
            return key
        st = self.stage_for_round(round_id)
        prev = self._stage_for_key.get(key)
        if prev is not None and st != prev:
            # Crossed a sealed schedule stage boundary: cleanly reset stage history
            self._history.pop(key, None)
            self._consec_all_reject.pop(key, None)
        self._stage_for_key[key] = st
        return key

    def _prior_for_key(self, key: Hashable) -> float:
        if isinstance(key, tuple) and len(key) == 3:
            kind, _fid, sub = key
            if kind == "trunk":
                if str(sub) == "rda":
                    return float(self.policy.norm_prior_rda)
                if str(sub) == "avg":
                    return float(self.policy.norm_prior_avg)
                if str(sub) == "router_avg":
                    return float(self.policy.norm_prior_router)
            elif kind == "expert":
                return float(self.policy.norm_prior_expert)
        return 0.0

    def _stats_from_values(self, vals: Sequence[float]) -> tuple[float, float]:
        arr = np.asarray([v for v in vals if math.isfinite(v) and v >= 0.0], dtype=np.float64)
        if arr.size == 0:
            return self.policy.norm_floor, self.policy.norm_floor
        med = float(np.median(arr))
        raw_mad = float(np.median(np.abs(arr - med))) * _MAD_TO_STD
        return max(med, self.policy.norm_floor), max(raw_mad, self.policy.norm_floor)

    def _effective_prior(self, key: Hashable) -> float:
        anchor = self._stage_anchor.get(key)
        if anchor is not None and anchor > 0.0:
            return float(anchor)
        return self._prior_for_key(key)

    def _ceiling_base(self, key: Hashable, stage: int) -> float:
        """What the sealed drift is measured from. In the first stage: the sealed prior. After a
        sealed stage boundary: the first shift committed in that stage (0.0 until there is one;
        the sealed prior describes the first stage only)."""
        if int(stage) <= 0:
            return self._prior_for_key(key)
        base = self._stage_base.get(key)
        return float(base[1]) if (base is not None and int(base[0]) == int(stage)) else 0.0

    def _baseline_cap(self, key: Hashable, prior: float) -> float:
        """Highest baseline allowed: the sealed drift above the prior in force, and never above
        the sealed drift over the stage's fixed base (a committed shift cannot move that)."""
        max_d = max(1.0, float(self.policy.norm_prior_max_drift))
        cap = float(prior) * max_d
        base = self._ceiling_base(key, int(self._stage_for_key.get(key, 0)))
        if base > 0.0:
            cap = min(cap, base * max_d)
        return cap

    def _shift_cap(self, key: Hashable, round_id: int | None = None) -> float:
        """Highest median a fleet-wide shift may move the baseline to."""
        bounds = getattr(self.policy, "norm_stage_boundaries", ()) or ()
        stage = self.stage_for_round(round_id) if (round_id is not None and bounds) else int(self._stage_for_key.get(key, 0))
        cap = float(self.policy.max_g_norm)
        base = self._ceiling_base(key, stage)
        if base > 0.0:
            cap = min(cap, base * max(1.0, float(self.policy.norm_prior_max_drift)))
        return cap

    def snapshot(self, key: Hashable, *, round_id: int | None = None) -> NormSnapshot:
        # Check whether round_id crossed a sealed schedule stage boundary (pure read)
        stage_changed = False
        if round_id is not None and (getattr(self.policy, "norm_stage_boundaries", ()) or ()):
            st = self.stage_for_round(round_id)
            prev = self._stage_for_key.get(key)
            if prev is not None and st != prev:
                stage_changed = True
        hist = None if stage_changed else self._history.get(key)
        n = len(hist) if hist is not None else 0
        prior = 0.0 if stage_changed else self._effective_prior(key)
        warmed = (prior > 0.0) or (n >= int(self.policy.norm_warmup_rounds) and n > 0)
        if not warmed:
            return NormSnapshot(
                rounds_observed=n,
                warmed_up=False,
                median=0.0,
                mad=0.0,
                clip_bound=float("inf"),
                reject_bound=float("inf"),
            )
        if n == 0 and prior > 0.0:
            med = max(prior, self.policy.norm_floor)
            mad = max(0.25 * med, self.policy.norm_floor)
        else:
            vals = list(hist) if hist is not None else []
            if prior > 0.0 and n < int(self.policy.norm_warmup_rounds):
                # Anchor early rounds with the sealed prior so a majority Sybil burst cannot move it
                # upward; a history already below the prior is not pulled back up.
                anchor = [prior] * max(1, int(self.policy.norm_warmup_rounds) - n)
                if not vals or float(np.median(np.asarray(vals, dtype=np.float64))) >= prior:
                    vals = anchor + vals
            med, mad = self._stats_from_values(vals)
            if prior > 0.0:
                # The sealed prior bounds the baseline from ABOVE only. Honest norms may sit far
                # below it (they fall as the learning rate decays, and the prior of a named profile
                # is not measured per shape); a floor at prior / drift left the screen blind there.
                med = min(med, self._baseline_cap(key, prior))
        clip_b = self.policy.norm_clip_mult * med
        reject_b = max(med + self.policy.norm_reject_mad_mult * mad, self.policy.norm_hard_mult * med)
        return NormSnapshot(
            rounds_observed=n,
            warmed_up=True,
            median=med,
            mad=mad,
            clip_bound=clip_b,
            reject_bound=reject_b,
        )

    def _small_cohort_reference(self, key: Hashable, n_offers: int, round_id: int | None) -> tuple[float, float] | None:
        """(median, mad) a round of fewer than three offers is screened against when the run sealed
        norm_small_cohort_prior, the class has a sealed prior in force and the history's baseline is
        BELOW that prior; None = the rule before the key (the history). The pair is the one a fresh
        history gives (`snapshot` with no round observed). The key never tightens a screen: where the
        history stands at or above the prior, the history is used as before."""
        if not bool(getattr(self.policy, "norm_small_cohort_prior", False)) or n_offers >= 3:
            return None
        bounds = getattr(self.policy, "norm_stage_boundaries", ()) or ()
        if bounds and round_id is not None and self.stage_for_round(round_id) > 0:
            return None      # the sealed prior describes the first stage only
        prior = self._prior_for_key(key)
        if not prior > 0.0:
            return None
        med = max(prior, self.policy.norm_floor)
        snap = self.snapshot(key, round_id=round_id)
        if snap.warmed_up and snap.median >= med:
            return None
        return med, max(0.25 * med, self.policy.norm_floor)

    def _evaluate(self, norm: float, med: float, mad: float) -> GuardVerdict:
        if not (math.isfinite(norm) and norm >= 0.0):
            return GuardVerdict.reject("guard_nonfinite:norm")
        clip_b = self.policy.norm_clip_mult * med
        reject_b = max(med + self.policy.norm_reject_mad_mult * mad, self.policy.norm_hard_mult * med)
        if norm > reject_b:
            return GuardVerdict.reject(
                f"guard_norm_outlier:{norm:.4g}>{reject_b:.4g}",
                details={"norm": norm, "median": med, "mad": mad, "reject_bound": reject_b},
            )
        if norm > clip_b and norm > 0.0:
            return GuardVerdict.allow(
                norm_clip_scale=clip_b / norm,
                effective_norm=norm,
                details={"norm": norm, "median": med, "clip_bound": clip_b, "clipped": True},
            )
        return GuardVerdict.allow(
            norm_clip_scale=1.0,
            effective_norm=norm,
            details={"norm": norm, "median": med, "clipped": False},
        )

    def apply_fleet_shift(self, key: Hashable, new_median: float, *, round_id: int | None = None) -> None:
        """Commit a verified fleet-wide norm regime shift (called ONLY on round commit)."""
        # Never above the sealed prior times the sealed drift: a handful of colluders under the
        # hard ceiling must not be able to replace the sealed prior for the rest of the stage.
        nm = min(max(float(new_median), self.policy.norm_floor), self._shift_cap(key, round_id))
        bounds = getattr(self.policy, "norm_stage_boundaries", ()) or ()
        stage = self.stage_for_round(round_id) if (round_id is not None and bounds) else int(self._stage_for_key.get(key, 0))
        if stage > 0:
            held = self._stage_base.get(key)
            if held is None or int(held[0]) != stage:
                self._stage_base[key] = (stage, nm)
        maxlen = max(4, int(self.policy.norm_mad_window))
        seed_n = max(3, int(self.policy.norm_warmup_rounds))
        self._history[key] = deque([nm] * seed_n, maxlen=maxlen)
        self._stage_anchor[key] = nm
        self._consec_all_reject[key] = 0
        if round_id is not None:
            self._stage_for_key[key] = self.stage_for_round(round_id)

    def check_intake(self, key: Hashable, norm: float, *, round_id: int | None = None) -> GuardVerdict:
        """Check a single offer norm against running history (warm-up safe)."""
        if not self.policy.norm_guard_enabled:
            return GuardVerdict.allow(effective_norm=norm)
        if not (math.isfinite(norm) and norm >= 0.0):
            return GuardVerdict.reject("guard_nonfinite:norm")
        snap = self.snapshot(key, round_id=round_id)
        if not snap.warmed_up:
            return GuardVerdict.allow(effective_norm=norm, details={"warmup": True})
        return self._evaluate(norm, snap.median, snap.mad)

    def screen_cohort(
        self,
        key: Hashable,
        norms: Mapping[str, float],
        *,
        round_id: int | None = None,
    ) -> dict[str, GuardVerdict]:
        """Pure cohort norm screen against sealed-prior / running robust history.

        - Pure (does NOT mutate tracker state until `observe_round` / `apply_fleet_shift` on commit).
        - Detects a FLEET-WIDE regime shift (>= 4 offers, >= 75% norm-rejected with tight
          internal scale coherence IQR/median <= 1.5 and median <= max_g_norm): re-screens
          against the shifted cohort median and flags `fleet_shift_detected=True` with zero strikes.
        """
        if not self.policy.norm_guard_enabled:
            return {k: GuardVerdict.allow(effective_norm=v) for k, v in norms.items()}

        finite_vals = [float(v) for v in norms.values() if math.isfinite(float(v)) and float(v) >= 0.0]
        snap = self.snapshot(key, round_id=round_id)
        small = self._small_cohort_reference(key, len(finite_vals), round_id)
        if small is not None:
            # Sealed norm_small_cohort_prior: one or two offers are held to the sealed prior alone.
            med, mad = small
            return {k: self._evaluate(float(v), med, mad) for k, v in norms.items()}
        if snap.warmed_up:
            med, mad = snap.median, snap.mad
        elif len(finite_vals) >= 3:
            med, mad = self._stats_from_values(finite_vals)
        else:
            return {
                k: (
                    GuardVerdict.allow(effective_norm=float(v), details={"warmup": True})
                    if (math.isfinite(float(v)) and float(v) >= 0.0)
                    else GuardVerdict.reject("guard_nonfinite:norm")
                )
                for k, v in norms.items()
            }

        verdicts = {k: self._evaluate(float(v), med, mad) for k, v in norms.items()}

        # Fleet-wide shift detector: if >= 4 offers AND >= 75% fail the old norm bound
        # while tightly clustered below the hard absolute ceiling `max_g_norm`, it is a
        # global regime shift (e.g. LR stage jump), NOT 1,000 simultaneous attackers!
        if snap.warmed_up and len(finite_vals) >= 4:
            rej_vals = [
                float(v) for k, v in norms.items()
                if (not verdicts[k].ok)
                and str(verdicts[k].reason).startswith("guard_norm_outlier")
                and math.isfinite(float(v))
                and float(v) <= float(self.policy.max_g_norm)
            ]
            if len(rej_vals) >= 4 and (len(rej_vals) / float(len(finite_vals))) >= 0.75:
                arr = np.asarray(rej_vals, dtype=np.float64)
                cand_med = float(np.median(arr))
                q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
                iqr_ratio = (q75 - q25) / max(cand_med, 1e-12)
                # A shift above the sealed prior times the sealed drift is not a regime change the
                # run was sealed for: the rejections stand.
                if iqr_ratio <= 1.5 and 0.0 < cand_med <= self._shift_cap(key, round_id):
                    new_med, new_mad = self._stats_from_values(rej_vals)
                    shifted_verdicts: dict[str, GuardVerdict] = {}
                    for k, v in norms.items():
                        sv = self._evaluate(float(v), new_med, new_mad)
                        det = dict(sv.details)
                        det["fleet_shift_detected"] = True
                        det["shifted_median"] = new_med
                        shifted_verdicts[k] = GuardVerdict(
                            ok=sv.ok,
                            reason=sv.reason,
                            weight_scale=sv.weight_scale,
                            norm_clip_scale=sv.norm_clip_scale,
                            effective_norm=sv.effective_norm,
                            details=det,
                        )
                    return shifted_verdicts

        return verdicts

    def observe_round(
        self,
        key: Hashable,
        accepted_norms: Sequence[float],
        *,
        round_id: int | None = None,
    ) -> float | None:
        """Record a slow, step-clamped robust update to the per-round median history."""
        vals = [float(v) for v in accepted_norms if math.isfinite(float(v)) and float(v) > 0.0]
        if not vals:
            return None
        if round_id is not None and (getattr(self.policy, "norm_stage_boundaries", ()) or ()):
            st = self.stage_for_round(round_id)
            prev = self._stage_for_key.get(key)
            if prev is not None and st != prev:
                self._history.pop(key, None)
                self._stage_anchor.pop(key, None)
            self._stage_for_key[key] = st
        self._consec_all_reject[key] = 0
        raw_med = float(np.median(np.asarray(vals, dtype=np.float64)))
        snap = self.snapshot(key)
        prior = self._effective_prior(key)
        step_r = max(1.0, float(self.policy.norm_max_step_ratio))

        # Upward the baseline moves at most `norm_max_step_ratio` per round (no ratchet). Downward
        # it may halve per round: fast enough to reach honest norms far below a prior within a
        # dozen rounds, slow enough that one cohort of near-zero updates changes little (the
        # baseline is the median of the round history).
        down_r = max(step_r, _MAX_DOWN_STEP_RATIO)
        if (snap.warmed_up and snap.median > 0.0 and len(vals) < 3
                and bool(getattr(self.policy, "norm_small_cohort_prior", False))):
            # Sealed norm_small_cohort_prior: a round of one or two leaves the history as it is. Without
            # the key it appends a copy of the current baseline, and in a fleet whose rounds are often
            # that small those copies hold the baseline back while the learning rate rises.
            return None
        if snap.warmed_up and snap.median > 0.0:
            if len(vals) < 3:
                # Cohorts of 1..2 cannot move the baseline in either direction
                round_med = snap.median
            else:
                # The downward step is taken from the latest entry (the window median lags it).
                hist_now = self._history.get(key)
                last = float(hist_now[-1]) if hist_now else snap.median
                # Sealed norm_step_from_latest: the upward step too is taken from the latest entry.
                up_from = max(last, snap.median) if bool(getattr(self.policy, "norm_step_from_latest", False)) else snap.median
                round_med = min(max(raw_med, min(last, snap.median) / down_r), up_from * step_r)
        elif prior > 0.0:
            round_med = min(max(raw_med, prior / down_r), prior * step_r) if len(vals) >= 3 else prior
        else:
            dq_existing = self._history.get(key)
            if dq_existing:
                prev_med, _ = self._stats_from_values(list(dq_existing))
                if len(vals) < 3:
                    round_med = min(raw_med, prev_med)
                else:
                    round_med = min(max(raw_med, prev_med / step_r), prev_med * step_r)
            else:
                round_med = raw_med

        if prior > 0.0:
            round_med = min(round_med, self._baseline_cap(key, prior))

        dq = self._history.get(key)
        if dq is None:
            dq = deque(maxlen=max(4, int(self.policy.norm_mad_window)))
            self._history[key] = dq
        dq.append(round_med)
        return round_med

    def record_all_rejected(self, key: Hashable, candidate_norms: Sequence[float]) -> bool:
        """Organic regime-shift recovery (fixes H6 deadlock): if every offer is norm-rejected
        for `norm_all_reject_recovery_rounds` consecutive rounds with >= 2 participants,
        softly step the baseline toward the cohort median (still bounded by prior max_drift & max_g_norm)."""
        vals = [float(v) for v in candidate_norms if math.isfinite(float(v)) and float(v) > 0.0]
        if len(vals) < 2:
            return False
        cnt = self._consec_all_reject.get(key, 0) + 1
        self._consec_all_reject[key] = cnt
        if cnt < max(1, int(self.policy.norm_all_reject_recovery_rounds)):
            return False
        self._consec_all_reject[key] = 0
        cand_med = float(np.median(np.asarray(vals, dtype=np.float64)))
        cand_med = min(cand_med, float(self.policy.max_g_norm))
        prior = self._prior_for_key(key)
        if prior > 0.0:
            max_d = max(1.0, float(self.policy.norm_prior_max_drift))
            cand_med = min(cand_med, prior * max_d)
        maxlen = max(4, int(self.policy.norm_mad_window))
        seed_n = max(3, int(self.policy.norm_warmup_rounds))
        self._history[key] = deque([cand_med] * seed_n, maxlen=maxlen)
        return True

    def to_state_dict(self, *, fragment_id: int | None = None) -> dict[str, Any]:
        out: dict[str, list[float]] = {}
        rej_out: dict[str, int] = {}
        for k, dq in self._history.items():
            if not isinstance(k, tuple) or len(k) != 3:
                continue
            kind, fid, sub = k
            if fragment_id is not None and kind == "trunk" and int(fid) != int(fragment_id):
                continue
            out[f"{kind}:{int(fid)}:{sub}"] = [float(x) for x in dq]
        for k, cnt in self._consec_all_reject.items():
            if not isinstance(k, tuple) or len(k) != 3 or cnt <= 0:
                continue
            kind, fid, sub = k
            if fragment_id is not None and kind == "trunk" and int(fid) != int(fragment_id):
                continue
            rej_out[f"{kind}:{int(fid)}:{sub}"] = int(cnt)
        return {
            "history": dict(sorted(out.items())),
            "consec_all_reject": dict(sorted(rej_out.items())),
            "stage_for_key": {
                f"{k[0]}:{int(k[1])}:{k[2]}": int(v)
                for k, v in sorted(self._stage_for_key.items())
                if isinstance(k, tuple) and len(k) == 3
                and (fragment_id is None or k[0] != "trunk" or int(k[1]) == int(fragment_id))
            },
            "stage_anchor": {
                f"{k[0]}:{int(k[1])}:{k[2]}": float(v)
                for k, v in sorted(self._stage_anchor.items())
                if isinstance(k, tuple) and len(k) == 3
                and (fragment_id is None or k[0] != "trunk" or int(k[1]) == int(fragment_id))
            },
        }

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        hist = data.get("history")
        if not isinstance(hist, Mapping):
            return
        if not merge:
            self._history.clear()
            self._consec_all_reject.clear()
            self._stage_for_key.clear()
            self._stage_anchor.clear()
        maxlen = max(4, int(self.policy.norm_mad_window))
        for skey, vals in hist.items():
            parts = str(skey).split(":", 2)
            if len(parts) != 3:
                continue
            kind, fid_s, sub = parts
            try:
                fid = int(fid_s)
            except ValueError:
                continue
            sub_k: Any = int(sub) if kind == "expert" and sub.lstrip("-").isdigit() else sub
            key = (kind, fid, sub_k)
            clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0]
            if not clean:
                continue
            if merge and key in self._history and len(self._history[key]) >= len(clean):
                continue
            self._history[key] = deque(clean[-maxlen:], maxlen=maxlen)
        for skey, cnt in (data.get("consec_all_reject") or {}).items():
            parts = str(skey).split(":", 2)
            if len(parts) != 3:
                continue
            kind, fid_s, sub = parts
            try:
                fid = int(fid_s)
            except ValueError:
                continue
            sub_k = int(sub) if kind == "expert" and sub.lstrip("-").isdigit() else sub
            self._consec_all_reject[(kind, fid, sub_k)] = max(0, int(cnt))
        for skey, st_val in (data.get("stage_for_key") or {}).items():
            parts = str(skey).split(":", 2)
            if len(parts) == 3 and parts[1].lstrip("-").isdigit():
                sub_k = int(parts[2]) if parts[0] == "expert" and parts[2].lstrip("-").isdigit() else parts[2]
                self._stage_for_key[(parts[0], int(parts[1]), sub_k)] = int(st_val)
        for skey, anc_val in (data.get("stage_anchor") or {}).items():
            parts = str(skey).split(":", 2)
            if len(parts) == 3 and parts[1].lstrip("-").isdigit() and float(anc_val) > 0.0:
                sub_k = int(parts[2]) if parts[0] == "expert" and parts[2].lstrip("-").isdigit() else parts[2]
                self._stage_anchor[(parts[0], int(parts[1]), sub_k)] = float(anc_val)
