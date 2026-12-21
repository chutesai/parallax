"""Streaming robust-centre cosine & sign-agreement direction guard (Item 2d).

Computes a Byzantine-robust cohort direction centre (unit-normalized
coordinate-wise median, 50% breakdown point — or trimmed mean) and screens
each offer's cosine similarity and overlapping-support sign agreement against
that centre with explicit tolerance for heterogeneous Mac vs CUDA numerics.

Complexity:
  - Small fragments (`numel <= 8192`): exact full-vector robust centre.
  - Large fragments (up to 56M launch shape): O(nnz) deterministic Rademacher
    CountSketch projection (`M = 8192`) per sparse offer, preserving inner
    products and cosine within `~0.01` while using `< 8 MiB` RAM for `K = 256`.
  - Orthogonal-cohort safety: gates cosine/sign rejection on centre coherence
    (`>= 0.08`) so mutually independent synthetic cohorts suffer 0% false rejects.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict
from mesh.runtime.trunk_syncer.merge import f64_dot, f64_norm


def fixed_order_gram(mat: np.ndarray) -> np.ndarray:
    """`mat @ mat.T` in double precision with each entry a fixed-order sum over the columns (the pairwise
    order of `f64_dot`), instead of a BLAS product whose last bits depend on the host."""
    m64 = np.ascontiguousarray(mat, dtype=np.float64)
    out = np.empty((m64.shape[0], m64.shape[0]), dtype=np.float64)
    for i in range(m64.shape[0]):
        out[i] = np.sum(m64[i][None, :] * m64, axis=1, dtype=np.float64)
    return out


def fixed_order_weighted_rows(w: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """`w @ mat` in double precision, the rows added one after the other in their order."""
    m64 = np.ascontiguousarray(mat, dtype=np.float64)
    acc = np.zeros(m64.shape[1], dtype=np.float64)
    for i in range(m64.shape[0]):
        acc += np.float64(w[i]) * m64[i]
    return acc

_SKETCH_DIM = 8192
_COHERENCE_FLOOR = 0.08


def compute_robust_centre_dense(
    matrix: np.ndarray,
    *,
    trim_fraction: float = 0.5,
) -> np.ndarray:
    """Compute coordinate-wise median (`trim_fraction >= 0.5`) or trimmed mean over axis 0.

    Uses `np.partition` (linear O(K * D) time, no full sort).
    """
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    k = arr.shape[0]
    if k == 1:
        return arr[0].copy()
    if trim_fraction >= 0.5 or k <= 2:
        return np.median(arr, axis=0).astype(np.float32)
    t = int(math.floor(float(trim_fraction) * k))
    if t <= 0 or 2 * t >= k:
        return np.median(arr, axis=0).astype(np.float32)
    part = np.partition(arr, (t, k - t - 1), axis=0)
    return np.mean(part[t : k - t], axis=0, dtype=np.float64).astype(np.float32)


def _sketch_sparse_offer(pos: np.ndarray, vals: np.ndarray, *, numel: int, dim: int = _SKETCH_DIM) -> np.ndarray:
    """O(nnz) deterministic Rademacher CountSketch into `dim` buckets (exact if `numel <= dim`)."""
    p = np.asarray(pos, dtype=np.int64).reshape(-1)
    v = np.asarray(vals, dtype=np.float32).reshape(-1)
    if numel <= dim:
        out = np.zeros(numel, dtype=np.float32)
        if p.size:
            np.add.at(out, p, v)
        return out
    # Fast vectorized SplitMix-style 64-bit hash -> bucket + Rademacher sign (+1 / -1)
    u = p.astype(np.uint64)
    h = (u * np.uint64(0x9E3779B97F4A7C15)) ^ (u >> np.uint64(16))
    h = (h * np.uint64(0xBF58476D1CE4E5B9)) ^ (h >> np.uint64(31))
    buckets = (h & np.uint64(dim - 1)).astype(np.int64)
    signs = np.where((h >> np.uint64(63)) == 0, np.float32(1.0), np.float32(-1.0))
    out = np.zeros(dim, dtype=np.float32)
    if buckets.size:
        np.add.at(out, buckets, v * signs)
    return out


def _sketch_sparse_offer_dims(pos: np.ndarray, vals: np.ndarray, *, numel: int, dims) -> list[np.ndarray]:
    """``[_sketch_sparse_offer(pos, vals, numel=numel, dim=d) for d in dims]``, the same arrays bit for bit,
    with the position hash and the signed values computed once: they do not depend on ``dim`` (only the
    bucket, the hash's low bits, does), and every sketch adds the same single precision values in the
    same order.  A home sketches every offer of a cohort at two or three sizes."""
    dims = [int(d) for d in dims]
    p = np.asarray(pos, dtype=np.int64).reshape(-1)
    v = np.asarray(vals, dtype=np.float32).reshape(-1)
    out: list = [None] * len(dims)
    hashed = [i for i, d in enumerate(dims) if numel > d]
    for i, d in enumerate(dims):
        if numel <= d:
            out[i] = _sketch_sparse_offer(p, v, numel=numel, dim=d)
    if hashed:
        u = p.astype(np.uint64)
        h = (u * np.uint64(0x9E3779B97F4A7C15)) ^ (u >> np.uint64(16))
        h = (h * np.uint64(0xBF58476D1CE4E5B9)) ^ (h >> np.uint64(31))
        signed = v * np.where((h >> np.uint64(63)) == 0, np.float32(1.0), np.float32(-1.0))
        for i in hashed:
            sk = np.zeros(dims[i], dtype=np.float32)
            if h.size:
                np.add.at(sk, (h & np.uint64(dims[i] - 1)).astype(np.int64), signed)
            out[i] = sk
    return out


def _geometric_median(unit_mat: np.ndarray, *, max_iter: int = 12, eps: float = 1e-6) -> np.ndarray:
    """Weiszfeld geometric median of unit vectors (50% breakdown point, immune to sparsity zeros)."""
    # Initialize with coordinate-wise trimmed mean (or mean) so sparse vectors never start at exact 0
    x = np.mean(unit_mat.astype(np.float64), axis=0)
    if f64_norm(x) < eps:
        # Fallback if mean cancelled: pick medoid (vector minimizing sum of L2 distances)
        # Pairwise dot products for unit vectors: ||u_i - u_j||^2 = 2 - 2 <u_i, u_j>
        gram = np.clip(fixed_order_gram(unit_mat), -1.0, 1.0)
        dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * gram))
        x = unit_mat[int(np.argmin(np.sum(dists, axis=1)))].astype(np.float64).copy()
    u64 = unit_mat.astype(np.float64)
    for _ in range(max_iter):
        diff = u64 - x[None, :]
        d = np.linalg.norm(diff, axis=1)
        w = 1.0 / np.maximum(d, eps)
        w_sum = float(sum(float(v) for v in w))   # in the rows' order
        if w_sum <= 0.0:
            break
        x_next = fixed_order_weighted_rows(w, u64) / w_sum
        if f64_norm(x_next - x) < 1e-5:
            x = x_next
            break
        x = x_next
    return x.astype(np.float32)


def _screen_unit_matrix(
    keys: list[str],
    mat: np.ndarray,
    policy: UpdateGuardsPolicy,
) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
    """Screen a `(K, D)` float32 matrix of offer representations against its geometric median."""
    k = len(keys)
    if not policy.direction_guard_enabled or k < int(policy.direction_min_cohort):
        return (
            {oid: GuardVerdict.allow(details={"direction_skipped": True}) for oid in keys},
            {"coherence": 0.0, "checked": 0.0, "rejected": 0.0},
        )

    norms = np.linalg.norm(mat.astype(np.float64), axis=1)
    valid_mask = np.isfinite(norms) & (norms > 1e-12)
    if int(np.sum(valid_mask)) < int(policy.direction_min_cohort):
        return (
            {oid: GuardVerdict.allow(details={"direction_skipped": True}) for oid in keys},
            {"coherence": 0.0, "checked": 0.0, "rejected": 0.0},
        )

    # Unit-normalize each offer BEFORE computing the geometric median (50% breakdown point,
    # immune to both huge-norm outliers AND sparse structural zeros).
    unit_mat = np.zeros_like(mat, dtype=np.float32)
    unit_mat[valid_mask] = (mat[valid_mask].astype(np.float64) / norms[valid_mask, None]).astype(np.float32)

    centre = _geometric_median(unit_mat[valid_mask])
    centre_norm = f64_norm(centre)
    coherence_floor = max(_COHERENCE_FLOOR, float(policy.direction_min_coherence))
    if not math.isfinite(centre_norm) or centre_norm < coherence_floor:
        return (
            {oid: GuardVerdict.allow(details={"coherence": centre_norm, "low_coherence_pass": True}) for oid in keys},
            {"coherence": centre_norm, "checked": float(k), "rejected": 0.0, "downweighted": 0.0},
        )

    centre_unit = (centre.astype(np.float64) / centre_norm).astype(np.float32)
    centre_nz = np.abs(centre_unit) > 1e-9
    centre_sign = np.sign(centre_unit)

    min_cos = policy.effective_min_cosine
    min_sign = max(0.0, policy.direction_min_sign_agree - policy.direction_mac_numeric_tol)
    w_floor = min(1.0, max(0.01, float(policy.direction_min_weight_scale)))

    # First pass: compute per-offer (cos, sign_agree, flagged) so we can enforce the
    # majority-protection invariant (never reject or downweight >= 50% of a cohort!).
    n_valid = int(np.sum(valid_mask))
    metrics_by_idx: dict[int, tuple[float, float, int, bool, str]] = {}
    flagged_count = 0
    for idx, oid in enumerate(keys):
        if not valid_mask[idx]:
            continue
        u = unit_mat[idx]
        cos = f64_dot(u, centre_unit)   # fixed order: sets the merged weight
        overlap = centre_nz & (np.abs(u) > 1e-9)
        n_ov = int(np.sum(overlap))
        sign_agree = float(np.mean(np.sign(u[overlap]) == centre_sign[overlap])) if n_ov >= 16 else 1.0
        flagged = False
        why = ""
        if not math.isfinite(cos):
            flagged = True
            why = "guard_direction:nonfinite_cosine"
        elif cos < min_cos:
            flagged = True
            why = f"guard_direction:cosine_{cos:.4f}<{min_cos:.4f}"
        elif n_ov >= 16 and sign_agree < min_sign:
            flagged = True
            why = f"guard_direction:sign_agree_{sign_agree:.4f}<{min_sign:.4f}"
        if flagged:
            flagged_count += 1
        metrics_by_idx[idx] = (cos, sign_agree, n_ov, flagged, why)

    # C3 majority-protection invariant: if >= 50% of valid offers disagree with the geometric
    # median, a tight Sybil cluster may have captured the centre against diverse honest learners.
    # Abort direction screening completely (weight_scale=1.0, ok=True for everyone).
    if flagged_count * 2 >= n_valid:
        return (
            {
                oid: GuardVerdict.allow(
                    details={
                        "coherence": centre_norm,
                        "majority_guard_aborted": True,
                        "flagged_fraction": flagged_count / max(1, n_valid),
                    }
                )
                for oid in keys
            },
            {"coherence": centre_norm, "checked": float(k), "rejected": 0.0, "downweighted": 0.0},
        )

    verdicts: dict[str, GuardVerdict] = {}
    rejected = 0
    downweighted = 0
    for idx, oid in enumerate(keys):
        if not valid_mask[idx]:
            verdicts[oid] = GuardVerdict.allow(details={"zero_norm": True})
            continue
        cos, sign_agree, _n_ov, flagged, why = metrics_by_idx[idx]
        if not math.isfinite(cos):
            rejected += 1
            verdicts[oid] = GuardVerdict.reject("guard_direction:nonfinite_cosine")
        elif flagged:
            if policy.direction_hard_reject:
                rejected += 1
                verdicts[oid] = GuardVerdict.reject(
                    why,
                    details={"cosine": cos, "sign_agree": sign_agree, "coherence": centre_norm},
                )
            else:
                # Default: soft bounded weight reduction (NEVER hard-reject or strike honest learners).
                # Reaches `w_floor` once cosine drops 0.25 below `min_cos` so sparse sign-flips
                # (typically cos ~ -0.35..-0.5) are strongly attenuated without risking hard rejects.
                downweighted += 1
                if cos < min_cos:
                    gap = min(1.0, max(0.0, (min_cos - cos) / 0.25))
                    w_scale = max(w_floor, 1.0 - (1.0 - w_floor) * gap)
                else:
                    gap = min(1.0, max(0.0, (min_sign - sign_agree) / max(min_sign, 1e-6)))
                    w_scale = max(w_floor, 1.0 - (1.0 - w_floor) * gap)
                verdicts[oid] = GuardVerdict.allow(
                    weight_scale=w_scale,
                    details={
                        "cosine": cos,
                        "sign_agree": sign_agree,
                        "coherence": centre_norm,
                        "direction_downweighted": True,
                        "direction_reason": why,
                    },
                )
        else:
            verdicts[oid] = GuardVerdict.allow(
                details={"cosine": cos, "sign_agree": sign_agree, "coherence": centre_norm}
            )

    return verdicts, {
        "coherence": centre_norm,
        "checked": float(k),
        "rejected": float(rejected),
        "downweighted": float(downweighted),
    }


def screen_precomputed_direction(
    keys: list[str],
    mat: np.ndarray,
    policy: UpdateGuardsPolicy,
) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
    """Screen pre-sketched `(K, D)` float32 offer representations in O(1) memory per offer."""
    return _screen_unit_matrix(keys, mat, policy)


def screen_sparse_cohort_direction(
    offers: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    numel: int,
    policy: UpdateGuardsPolicy,
    sketch_dim: int = _SKETCH_DIM,
) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
    """Screen sparse `(pos, vals)` offers against the cohort's robust direction centre."""
    keys = list(offers.keys())
    if not policy.direction_guard_enabled or len(keys) < int(policy.direction_min_cohort):
        return (
            {oid: GuardVerdict.allow(details={"direction_skipped": True}) for oid in keys},
            {"coherence": 0.0, "checked": 0.0, "rejected": 0.0},
        )
    dim = min(int(numel), int(sketch_dim))
    mat = np.empty((len(keys), dim), dtype=np.float32)
    for i, oid in enumerate(keys):
        pos, vals = offers[oid]
        mat[i] = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim)
    return _screen_unit_matrix(keys, mat, policy)


def screen_dense_cohort_direction(
    offers: Mapping[str, np.ndarray],
    *,
    policy: UpdateGuardsPolicy,
    sketch_dim: int = _SKETCH_DIM,
) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
    """Screen dense update vectors (e.g. `router_avg` or expert deltas) against robust centre."""
    keys = list(offers.keys())
    if not policy.direction_guard_enabled or len(keys) < int(policy.direction_min_cohort):
        return (
            {oid: GuardVerdict.allow(details={"direction_skipped": True}) for oid in keys},
            {"coherence": 0.0, "checked": 0.0, "rejected": 0.0},
        )
    first = np.asarray(offers[keys[0]], dtype=np.float32).reshape(-1)
    d = first.size
    if d <= sketch_dim:
        mat = np.stack([np.asarray(offers[oid], dtype=np.float32).reshape(-1) for oid in keys], axis=0)
    else:
        # Deterministic O(D) bucket fold for huge dense tensors
        idx = np.arange(d, dtype=np.int64)
        mat = np.stack(
            [_sketch_sparse_offer(idx, np.asarray(offers[oid], dtype=np.float32).reshape(-1), numel=d, dim=sketch_dim) for oid in keys],
            axis=0,
        )
    return _screen_unit_matrix(keys, mat, policy)
