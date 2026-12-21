"""Spot validation: the statistic that compares a learner's offer with a trusted replay of the same work.

Both sides are DECODED offers, never bytes: the trunk offer encoder writes its top-k positions in the
tensor library's order (`mesh/runtime/coupled_sparse_rda.py`, `topk(sorted=False)`), so two machines that
computed identical values send different bytes (`results/determinism/cross/learner_bytes.txt`). A decoded
lane is (positions, dequantised values) over a fragment class of `numel` parameters; the `rda` class is
sent as a unit direction with its norm beside it, and is compared here multiplied by that norm.

Per class the comparison gives integers in parts per million (so that the signed verdict has no float and
anybody recomputes the decision from the verdict's own numbers and the sealed thresholds):

  exact        1 when both sides hold the same positions with the same dequantised values (bit for bit)
  jaccard      |support of the learner AND of the replay| / |support of either|
  sign         share of the common support on which the two values have the same sign
  cosine       cosine of the two sparse vectors (clamped to [-1, 1], shifted: stored as ppm of (cos+1)/2
               would hide the sign, so it is stored as `cosine_ppm` in [-1e6, 1e6])
  norm_ratio   |learner| / |replay| (ppm; 0 when the replay is zero and the learner is not: `ref_zero` 1)
  rel_l2       |learner - replay| / max(|learner|, |replay|)

`judge` turns the numbers into "match" or "mismatch" under the sealed thresholds, naming every check that
failed. Nothing here reads a clock, a file or a random number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

PPM = 1_000_000
STAT_FIELDS = ("exact", "jaccard_ppm", "sign_ppm", "cosine_ppm", "norm_ratio_ppm", "rel_l2_ppm",
               "nnz_learner", "nnz_replay", "ref_zero", "control_cosine_ppm", "paired_ppm", "probe_gain_ppm")
NO_CONTROL = -2 * PPM                    # `control_cosine_ppm` and `paired_ppm` when no control replay was made
NO_PROBE = -2 * PPM                      # `probe_gain_ppm` when no loss probe was made
_NORM_RATIO_CAP_PPM = 1_000 * PPM       # a ratio above 1000 is stored as 1000


@dataclass(frozen=True)
class SparseLane:
    """One decoded class lane: ascending unique positions and their dequantised values."""

    pos: np.ndarray       # int64, ascending, unique
    vals: np.ndarray      # float32, same length, no zeros
    numel: int

    @classmethod
    def make(cls, pos: Any, vals: Any, numel: int) -> "SparseLane":
        p = np.asarray(pos, dtype=np.int64).reshape(-1)
        v = np.asarray(vals, dtype=np.float32).reshape(-1)
        if p.shape != v.shape:
            raise ValueError("positions and values differ in length")
        keep = v != 0.0
        p, v = p[keep], v[keep]
        order = np.argsort(p, kind="stable")
        p, v = p[order], v[order]
        if p.size and (int(p[0]) < 0 or int(p[-1]) >= int(numel)):
            raise ValueError("position outside the class")
        if p.size > 1 and bool(np.any(p[1:] == p[:-1])):
            raise ValueError("a position appears twice")
        return cls(p, v, int(numel))


def _ppm(x: float, lo: int = 0, hi: int = PPM) -> int:
    if not math.isfinite(x):
        return lo
    return int(max(lo, min(hi, round(x * PPM))))


def _cosine(a: SparseLane, b: SparseLane) -> float:
    av, bv = a.vals.astype(np.float64), b.vals.astype(np.float64)
    na, nb = math.sqrt(float(np.dot(av, av))), math.sqrt(float(np.dot(bv, bv)))
    if not (na > 0.0 and nb > 0.0 and math.isfinite(na) and math.isfinite(nb)):
        return 0.0
    _c, ia, ib = np.intersect1d(a.pos, b.pos, assume_unique=True, return_indices=True)
    return max(-1.0, min(1.0, float(np.dot(av[ia], bv[ib])) / (na * nb)))


def compare_lanes(learner: SparseLane, replay: SparseLane, control: SparseLane | None = None) -> dict[str, int]:
    """The statistic of one class (module docstring). All values are integers.

    `control`: a replay of the SAME work on tokens that were NOT granted to the learner. Then
    `control_cosine_ppm` is the learner's cosine with it and `paired_ppm` = cosine - control cosine: what
    any training at this base has in common cancels, and what is left says whether the GRANTED tokens
    were used (measured: an unpublished measurement, "THE PAIRED COSINE")."""
    out = _compare(learner, replay)
    out["probe_gain_ppm"] = NO_PROBE
    if control is None:
        out["control_cosine_ppm"] = NO_CONTROL
        out["paired_ppm"] = NO_CONTROL
    else:
        cc = _ppm(_cosine(learner, control), -PPM, PPM)
        out["control_cosine_ppm"] = cc
        out["paired_ppm"] = int(out["cosine_ppm"]) - cc
    return out


def _compare(learner: SparseLane, replay: SparseLane) -> dict[str, int]:
    if int(learner.numel) != int(replay.numel):
        raise ValueError("the two lanes are of different classes")
    lp, lv, rp, rv = learner.pos, learner.vals.astype(np.float64), replay.pos, replay.vals.astype(np.float64)
    exact = int(lp.shape == rp.shape and bool(np.array_equal(lp, rp))
                and bool(np.array_equal(learner.vals.view(np.uint32), replay.vals.view(np.uint32))))
    common, li, ri = np.intersect1d(lp, rp, assume_unique=True, return_indices=True)
    union = int(lp.size + rp.size - common.size)
    nl = float(math.sqrt(float(np.dot(lv, lv))))
    nr = float(math.sqrt(float(np.dot(rv, rv))))
    dot = float(np.dot(lv[li], rv[ri])) if common.size else 0.0
    if not (math.isfinite(nl) and math.isfinite(nr) and math.isfinite(dot)):
        return {"exact": 0, "jaccard_ppm": 0, "sign_ppm": 0, "cosine_ppm": -PPM, "norm_ratio_ppm": _NORM_RATIO_CAP_PPM,
                "rel_l2_ppm": _NORM_RATIO_CAP_PPM, "nnz_learner": int(lp.size), "nnz_replay": int(rp.size), "ref_zero": 0}
    if union == 0:                       # both zero: the same (empty) update
        return {"exact": 1, "jaccard_ppm": PPM, "sign_ppm": PPM, "cosine_ppm": PPM, "norm_ratio_ppm": PPM,
                "rel_l2_ppm": 0, "nnz_learner": 0, "nnz_replay": 0, "ref_zero": 0}
    jaccard = common.size / union
    sign = float(np.mean(np.sign(lv[li]) == np.sign(rv[ri]))) if common.size else 0.0
    cos = dot / (nl * nr) if nl > 0.0 and nr > 0.0 else 0.0
    diff_sq = max(0.0, nl * nl + nr * nr - 2.0 * dot)
    rel = math.sqrt(diff_sq) / max(nl, nr)
    ratio = (nl / nr) if nr > 0.0 else float("inf")
    return {
        "exact": exact,
        "jaccard_ppm": _ppm(jaccard),
        "sign_ppm": _ppm(sign),
        "cosine_ppm": _ppm(max(-1.0, min(1.0, cos)), -PPM, PPM),
        "norm_ratio_ppm": (_NORM_RATIO_CAP_PPM if not math.isfinite(ratio) else _ppm(ratio, 0, _NORM_RATIO_CAP_PPM)),
        "rel_l2_ppm": _ppm(rel, 0, _NORM_RATIO_CAP_PPM),
        "nnz_learner": int(lp.size),
        "nnz_replay": int(rp.size),
        "ref_zero": int(nr == 0.0 and nl > 0.0),
    }


@dataclass(frozen=True)
class SpotThresholds:
    """The sealed test (`update_guards.spot_*`), as integers in ppm; None = that check is not sealed."""

    exact: bool = False
    min_cosine_ppm: int | None = None
    min_jaccard_ppm: int | None = None
    max_norm_ratio_ppm: int | None = None
    min_sign_ppm: int | None = None
    min_paired_cosine_ppm: int | None = None
    min_probe_gain_ppm: int | None = None

    _TOLERANCES = ("min_cosine_ppm", "min_jaccard_ppm", "max_norm_ratio_ppm", "min_sign_ppm", "min_paired_cosine_ppm",
                   "min_probe_gain_ppm")

    @classmethod
    def from_policy(cls, policy: Any) -> "SpotThresholds":
        def ppm(x):
            return None if x is None else int(round(float(x) * PPM))
        return cls(
            exact=bool(getattr(policy, "spot_exact", False)),
            min_cosine_ppm=ppm(getattr(policy, "spot_min_cosine", None)),
            min_jaccard_ppm=ppm(getattr(policy, "spot_min_jaccard", None)),
            max_norm_ratio_ppm=ppm(getattr(policy, "spot_max_norm_ratio", None)),
            min_sign_ppm=ppm(getattr(policy, "spot_min_sign", None)),
            min_paired_cosine_ppm=ppm(getattr(policy, "spot_min_paired_cosine", None)),
            min_probe_gain_ppm=ppm(getattr(policy, "spot_min_probe_gain", None)),
        )

    @classmethod
    def from_sealed(cls, raw: Mapping[str, Any]) -> "SpotThresholds":
        return cls(exact=bool(raw.get("spot_exact", False)),
                   **{n: (None if f"spot_{n}" not in raw else int(raw[f"spot_{n}"])) for n in cls._TOLERANCES})

    @classmethod
    def from_doc(cls, doc: Mapping[str, Any]) -> "SpotThresholds":
        return cls(exact=bool(doc.get("exact", 0)), **{n: doc.get(n) for n in cls._TOLERANCES})

    def to_doc(self) -> dict[str, int]:
        out: dict[str, int] = {"exact": int(self.exact)}
        for name in self._TOLERANCES:
            if getattr(self, name) is not None:
                out[name] = int(getattr(self, name))
        return out

    def is_a_test(self) -> bool:
        return bool(self.exact) or any(getattr(self, n) is not None for n in self._TOLERANCES)


def judge(stats_by_class: Mapping[str, Mapping[str, int]], thresholds: SpotThresholds) -> tuple[str, list[str]]:
    """("match" | "mismatch", the checks that failed as `<class>:<check>`), from the verdict's own numbers.

    With `exact` sealed a class matches only when it is exact. Otherwise every sealed tolerance must hold
    in every class; a class whose replay is zero while the learner's is not fails `ref_zero`."""
    failed: list[str] = []
    if not thresholds.is_a_test():
        return "match", failed          # nothing sealed to judge by (mode "record"): the numbers are kept, that is all
    for cls_name in sorted(stats_by_class):
        st = stats_by_class[cls_name]
        if thresholds.exact:
            if int(st.get("exact", 0)) != 1:
                failed.append(f"{cls_name}:exact")
            continue
        if int(st.get("ref_zero", 0)) == 1:
            failed.append(f"{cls_name}:ref_zero")
        if thresholds.min_cosine_ppm is not None and int(st["cosine_ppm"]) < thresholds.min_cosine_ppm:
            failed.append(f"{cls_name}:cosine")
        if thresholds.min_jaccard_ppm is not None and int(st["jaccard_ppm"]) < thresholds.min_jaccard_ppm:
            failed.append(f"{cls_name}:jaccard")
        if thresholds.max_norm_ratio_ppm is not None:
            hi = int(thresholds.max_norm_ratio_ppm)
            lo = (PPM * PPM) // hi           # the same band below 1 as above it
            if not (lo <= int(st["norm_ratio_ppm"]) <= hi):
                failed.append(f"{cls_name}:norm_ratio")
        if thresholds.min_sign_ppm is not None and int(st["sign_ppm"]) < thresholds.min_sign_ppm:
            failed.append(f"{cls_name}:sign")
        if thresholds.min_paired_cosine_ppm is not None and not cls_name.endswith(".debt"):
            # no control replay in the numbers: the check cannot be made, and a check that was sealed and
            # not made is a failure of the verdict, never a pass (the validator answers could_not_replay
            # before it would sign such numbers)
            if int(st.get("paired_ppm", NO_CONTROL)) == NO_CONTROL or int(st["paired_ppm"]) < thresholds.min_paired_cosine_ppm:
                failed.append(f"{cls_name}:paired_cosine")
        if thresholds.min_probe_gain_ppm is not None and not cls_name.endswith(".debt"):
            # the loss on held-out granted tokens at Pub(base) minus the loss after the learner's WHOLE offer is
            # applied, relative to the first (the same number in every class of the offer); no probe = fail
            if int(st.get("probe_gain_ppm", NO_PROBE)) == NO_PROBE or int(st["probe_gain_ppm"]) < thresholds.min_probe_gain_ppm:
                failed.append(f"{cls_name}:probe_gain")
    return ("mismatch" if failed else "match"), failed


def stats_are_well_formed(stats_by_class: Any, classes: Sequence[str] | None = None) -> bool:
    if not isinstance(stats_by_class, Mapping) or not stats_by_class:
        return False
    for cls_name, st in stats_by_class.items():
        if not isinstance(cls_name, str) or not isinstance(st, Mapping):
            return False
        if set(st) != set(STAT_FIELDS) or any(type(st[k]) is not int for k in STAT_FIELDS):
            return False
    return classes is None or set(stats_by_class) == set(classes)
