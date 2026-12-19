"""Robust cohort aggregation for sparse trunk updates and dense expert/router updates (Item 3).

Modes (all gated behind sealed `update_guards.aggregation_mode`):
  - `weighted_mean`: standard weighted linear mean (breakdown point 0).
  - `norm_clipped_mean`: L2 norm clipping to `clip_mult * median_norm` before
    weighted averaging (O(nnz), minimal RAM; combined with direction + dedup
    guards, handles up to <50% hostile sign-flip/huge-norm cohorts).
  - `trimmed_mean`: coordinate-wise trimmed mean with trim fraction `beta`
    (formal Byzantine breakdown point `beta` on dense coordinates; active-support
    scaled trimmed mean on sparse coordinates so low-density DiLoCo updates
    never collapse to zero).
  - `coord_median`: coordinate-wise median (formal breakdown point 0.50;
    active-support scaled median on sparse coordinates).

Sparse scalability (56M-parameter fragments, cohorts of 8, 64, 256):
  - Processes coordinates in disjoint tiles `[lo, hi)` of size `tile_size`.
  - Within each tile, packs `(local_pos << 32) | ieee754_order_bits(val)` into
    `uint64` and executes ONE in-place C sort, grouping and trimming all active
    coordinates with zero Python loops over coordinates and strictly bounded RAM.
  - Disjoint tiles execute in parallel across up to `workers` threads (NumPy
    sort/bincount release the GIL).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from mesh.guards.direction import fixed_order_weighted_rows
from mesh.runtime.trunk_syncer.merge import f64_dot, f64_norm


@dataclass(frozen=True)
class RobustAggregationSpec:
    mode: str
    trim_fraction: float
    breakdown_point: float
    min_cohort: int
    description: str


def breakdown_info(
    mode: str,
    *,
    trim_fraction: float = 0.20,
    robust_min_cohort: int = 5,
) -> RobustAggregationSpec:
    """Return formal Byzantine breakdown point and minimum cohort size for `mode`."""
    m = str(mode)
    if m == "trimmed_mean":
        beta = min(0.49, max(0.0, float(trim_fraction)))
        # Need K - 2*floor(beta*K) >= 1 and at least 3 offers for any trimming
        min_k = max(int(robust_min_cohort), 3)
        return RobustAggregationSpec(
            mode=m,
            trim_fraction=beta,
            breakdown_point=beta,
            min_cohort=min_k,
            description=f"Coordinate-wise trimmed mean (beta={beta:.2f}): tolerates <{100*beta:.1f}% arbitrary Byzantine coordinates",
        )
    if m == "coord_median":
        min_k = max(int(robust_min_cohort), 3)
        return RobustAggregationSpec(
            mode=m,
            trim_fraction=0.5,
            breakdown_point=0.5,
            min_cohort=min_k,
            description="Coordinate-wise median: tolerates <50.0% arbitrary Byzantine coordinates",
        )
    if m == "norm_clipped_mean":
        return RobustAggregationSpec(
            mode=m,
            trim_fraction=0.0,
            breakdown_point=0.0,
            min_cohort=max(1, min(3, int(robust_min_cohort))),
            description="Norm-clipped weighted mean: bounds L2 influence per offer; relies on direction/dedup guards for direction breakdown",
        )
    return RobustAggregationSpec(
        mode="weighted_mean",
        trim_fraction=0.0,
        breakdown_point=0.0,
        min_cohort=1,
        description="Plain weighted mean (breakdown point 0)",
    )


def _float32_to_ordered_u32(vals: np.ndarray) -> np.ndarray:
    """Bijective IEEE-754 float32 -> uint32 preserving total numeric order."""
    v = np.ascontiguousarray(vals, dtype=np.float32)
    bits = v.view(np.uint32)
    sign_bit = np.uint32(0x80000000)
    mask = np.where((bits & sign_bit) != 0, np.uint32(0xFFFFFFFF), sign_bit)
    return bits ^ mask


def _ordered_u32_to_float32(u32: np.ndarray) -> np.ndarray:
    """Inverse of `_float32_to_ordered_u32`."""
    sign_bit = np.uint32(0x80000000)
    mask = np.where((u32 & sign_bit) != 0, sign_bit, np.uint32(0xFFFFFFFF))
    bits = (u32 ^ mask).astype(np.uint32)
    return bits.view(np.float32)


def _clip_scales_from_norms(
    norms: np.ndarray,
    *,
    norm_clip_mult: float | None,
    norm_floor: float = 1e-6,
) -> np.ndarray:
    if norm_clip_mult is None or not math.isfinite(float(norm_clip_mult)) or norms.size < 3:
        return np.ones_like(norms, dtype=np.float64)
    pos = norms[(np.isfinite(norms)) & (norms > 0.0)]
    if pos.size < 3:
        return np.ones_like(norms, dtype=np.float64)
    med = max(float(np.median(pos)), float(norm_floor))
    cap = float(norm_clip_mult) * med
    return np.where(norms > cap, cap / np.maximum(norms, 1e-12), 1.0)


def aggregate_dense_robust(
    matrix: np.ndarray,
    *,
    weights: np.ndarray | Sequence[float] | None = None,
    mode: str = "norm_clipped_mean",
    trim_fraction: float = 0.20,
    robust_min_cohort: int = 5,
    norm_clip_mult: float | None = 3.0,
    norm_floor: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Aggregate a `(K, D)` dense float32 cohort matrix robustly."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), {"used_mode": mode, "k": 0}
    k, d = arr.shape
    w = (
        np.ones(k, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return np.zeros(d, dtype=np.float32), {"used_mode": mode, "k": k, "clipped": 0}

    spec = breakdown_info(mode, trim_fraction=trim_fraction, robust_min_cohort=robust_min_cohort)
    eff_mode = mode
    if mode in ("trimmed_mean", "coord_median") and k < spec.min_cohort:
        eff_mode = "norm_clipped_mean"

    if eff_mode == "coord_median":
        out = np.median(arr, axis=0).astype(np.float32)
        return out, {"used_mode": "coord_median", "k": k, "breakdown_point": 0.5}

    if eff_mode == "trimmed_mean":
        t = int(math.floor(spec.trim_fraction * k))
        if t <= 0 or 2 * t >= k:
            out = np.median(arr, axis=0).astype(np.float32)
            return out, {"used_mode": "coord_median", "k": k, "breakdown_point": 0.5}
        part = np.partition(arr, (t, k - t - 1), axis=0)
        out = np.mean(part[t : k - t], axis=0, dtype=np.float64).astype(np.float32)
        return out, {
            "used_mode": "trimmed_mean",
            "k": k,
            "trimmed_each_tail": t,
            "breakdown_point": spec.breakdown_point,
        }

    # norm_clipped_mean or weighted_mean
    norms = np.linalg.norm(arr.astype(np.float64), axis=1)
    scales = (
        _clip_scales_from_norms(norms, norm_clip_mult=norm_clip_mult, norm_floor=norm_floor)
        if eff_mode == "norm_clipped_mean"
        else np.ones(k, dtype=np.float64)
    )
    eff_w = (w * scales) / w_sum
    out = fixed_order_weighted_rows(eff_w, arr).astype(np.float32)   # fixed order: these are published bytes
    return out, {
        "used_mode": eff_mode,
        "k": k,
        "clipped": int(np.sum(scales < 1.0 - 1e-9)),
        "breakdown_point": 0.0,
        # the weight each row entered the sum with: what a replay needs to rebuild `out` without the guards
        "effective_weights": [float(x) for x in eff_w],
    }


def _trimmed_tile_worker(
    lo: int,
    hi: int,
    tile_pos_chunks: list[np.ndarray],
    tile_val_chunks: list[np.ndarray],
    *,
    k_offers: int,
    mode: str,
    trim_fraction: float,
) -> tuple[int, int, np.ndarray]:
    """Exact active-support coordinate-wise trimmed mean / median for one coordinate tile `[lo, hi)`."""
    tile_len = hi - lo
    out = np.zeros(tile_len, dtype=np.float32)
    if not tile_pos_chunks:
        return lo, hi, out

    pos_all = np.concatenate(tile_pos_chunks)
    val_all = np.concatenate(tile_val_chunks)
    if pos_all.size == 0:
        return lo, hi, out

    local_pos = (pos_all - lo).astype(np.uint64)
    ord_u32 = _float32_to_ordered_u32(val_all).astype(np.uint64)
    packed = (local_pos << np.uint64(32)) | ord_u32
    packed.sort()

    pos_sorted = (packed >> np.uint64(32)).astype(np.int64)
    val_sorted = _ordered_u32_to_float32((packed & np.uint64(0xFFFFFFFF)).astype(np.uint32))

    # Group boundaries for contiguous identical coordinates
    m_total = pos_sorted.size
    if m_total == 1:
        out[pos_sorted[0]] = np.float32(float(val_sorted[0]) / float(k_offers))
        return lo, hi, out

    breaks = np.flatnonzero(pos_sorted[1:] != pos_sorted[:-1]) + 1
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends[:-1] = breaks
    ends[-1] = m_total
    counts = ends - starts
    uniq_pos = pos_sorted[starts]

    if mode == "coord_median":
        # Exact median of each group's sorted values, scaled by (m_j / K) to preserve sparse expectation
        mid_lo = starts + (counts - 1) // 2
        mid_hi = starts + counts // 2
        med = 0.5 * (val_sorted[mid_lo].astype(np.float64) + val_sorted[mid_hi].astype(np.float64))
        out[uniq_pos] = (med * (counts.astype(np.float64) / float(k_offers))).astype(np.float32)
        return lo, hi, out

    # Trimmed mean: per coordinate group of size m_j, trim t_j = min(floor(beta * m_j), (m_j - 1) // 2)
    t_per_group = np.minimum(
        np.floor(float(trim_fraction) * counts).astype(np.int64),
        (counts - 1) // 2,
    )
    kept_counts = counts - 2 * t_per_group  # always >= 1

    # Expand per-element group start/end/t via np.repeat (pure C, O(M))
    elem_start = np.repeat(starts, counts)
    elem_end = np.repeat(ends, counts)
    elem_t = np.repeat(t_per_group, counts)
    idx = np.arange(m_total, dtype=np.int64)
    keep = (idx >= (elem_start + elem_t)) & (idx < (elem_end - elem_t))

    kept_pos = pos_sorted[keep]
    kept_val = val_sorted[keep].astype(np.float64)
    sums = np.bincount(kept_pos, weights=kept_val, minlength=tile_len)
    # Active-support trimmed mean scaled by (m_j / K):
    # - When dense (m_j == K): (m_j / K) == 1.0 -> exact textbook trimmed mean!
    # - When sparse (m_j < K): preserves exact unbiased sparse scale E[m_j/K * avg_nz_j] = E[mean_j]!
    scale = counts.astype(np.float64) / (kept_counts.astype(np.float64) * float(k_offers))
    out[uniq_pos] = (sums[uniq_pos] * scale).astype(np.float32)
    return lo, hi, out


def aggregate_sparse_robust(
    offers: Sequence[tuple[np.ndarray, np.ndarray, float]],
    *,
    numel: int,
    mode: str = "norm_clipped_mean",
    trim_fraction: float = 0.20,
    robust_min_cohort: int = 5,
    norm_clip_mult: float | None = 3.0,
    norm_floor: float = 1e-6,
    tile_size: int = 1_048_576,
    workers: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Robustly aggregate sparse offers `[(pos, vals, weight), ...]` into a `float32[numel]` vector."""
    k = len(offers)
    n = int(numel)
    if k == 0 or n <= 0:
        return np.zeros(max(0, n), dtype=np.float32), {"used_mode": mode, "k": 0}

    spec = breakdown_info(mode, trim_fraction=trim_fraction, robust_min_cohort=robust_min_cohort)
    eff_mode = mode
    if mode in ("trimmed_mean", "coord_median") and k < spec.min_cohort:
        eff_mode = "norm_clipped_mean"

    # Compute offer L2 norms once (O(nnz)) for norm clipping
    norms = np.empty(k, dtype=np.float64)
    weights = np.empty(k, dtype=np.float64)
    for i, (_pos, vals, w) in enumerate(offers):
        v64 = np.asarray(vals, dtype=np.float64)
        norms[i] = f64_norm(v64) if v64.size else 0.0
        weights[i] = float(w) if (math.isfinite(float(w)) and float(w) > 0.0) else 0.0

    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return np.zeros(n, dtype=np.float32), {"used_mode": eff_mode, "k": k, "clipped": 0}

    scales = (
        _clip_scales_from_norms(norms, norm_clip_mult=norm_clip_mult, norm_floor=norm_floor)
        if eff_mode != "weighted_mean"
        else np.ones(k, dtype=np.float64)
    )
    clipped_cnt = int(np.sum(scales < 1.0 - 1e-9))

    if eff_mode in ("weighted_mean", "norm_clipped_mean"):
        acc = np.zeros(n, dtype=np.float32)
        for i, (pos, vals, _w) in enumerate(offers):
            if weights[i] <= 0.0 or pos.size == 0:
                continue
            s = np.float32((weights[i] * scales[i]) / w_sum)
            np.add.at(acc, pos, vals.astype(np.float32) * s)
        return acc, {
            "used_mode": eff_mode,
            "k": k,
            "clipped": clipped_cnt,
            "breakdown_point": 0.0,
        }

    # Tile-partitioned active-support trimmed_mean / coord_median (bounded memory, GIL-free C sort)
    ts = max(1024, int(tile_size))
    n_tiles = (n + ts - 1) // ts
    tile_pos: list[list[np.ndarray]] = [[] for _ in range(n_tiles)]
    tile_val: list[list[np.ndarray]] = [[] for _ in range(n_tiles)]

    for i, (pos, vals, _w) in enumerate(offers):
        if weights[i] <= 0.0 or pos.size == 0:
            continue
        p_arr = np.asarray(pos, dtype=np.int64)
        v_arr = np.asarray(vals, dtype=np.float32)
        if scales[i] < 1.0 - 1e-9:
            v_arr = (v_arr * np.float32(scales[i])).astype(np.float32)
        if n_tiles == 1:
            tile_pos[0].append(p_arr)
            tile_val[0].append(v_arr)
        else:
            # Fast O(nnz) searchsorted if sorted (true for CSRC packets), else tile bucket index
            if p_arr.size >= 2 and bool(np.all(p_arr[:-1] <= p_arr[1:])):
                bounds = np.arange(0, n_tiles + 1, dtype=np.int64) * ts
                cuts = np.searchsorted(p_arr, bounds, side="left")
                for ti in range(n_tiles):
                    a, b = int(cuts[ti]), int(cuts[ti + 1])
                    if b > a:
                        tile_pos[ti].append(p_arr[a:b])
                        tile_val[ti].append(v_arr[a:b])
            else:
                t_idx = p_arr // ts
                for ti in range(n_tiles):
                    mask = t_idx == ti
                    if bool(np.any(mask)):
                        tile_pos[ti].append(p_arr[mask])
                        tile_val[ti].append(v_arr[mask])

    out = np.zeros(n, dtype=np.float32)
    eff_workers = max(1, min(int(workers), n_tiles))
    if eff_workers == 1:
        for ti in range(n_tiles):
            lo = ti * ts
            hi = min(n, lo + ts)
            _, _, chunk = _trimmed_tile_worker(
                lo, hi, tile_pos[ti], tile_val[ti],
                k_offers=k, mode=eff_mode, trim_fraction=spec.trim_fraction,
            )
            out[lo:hi] = chunk
            # Free tile chunk references immediately to bound peak memory
            tile_pos[ti].clear()
            tile_val[ti].clear()
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(
                    _trimmed_tile_worker,
                    ti * ts,
                    min(n, (ti + 1) * ts),
                    tile_pos[ti],
                    tile_val[ti],
                    k_offers=k,
                    mode=eff_mode,
                    trim_fraction=spec.trim_fraction,
                )
                for ti in range(n_tiles)
            ]
            for ti, fut in enumerate(futs):
                lo, hi, chunk = fut.result()
                out[lo:hi] = chunk
                tile_pos[ti].clear()
                tile_val[ti].clear()

    return out, {
        "used_mode": eff_mode,
        "k": k,
        "clipped": clipped_cnt,
        "tiles": n_tiles,
        "breakdown_point": spec.breakdown_point,
    }
