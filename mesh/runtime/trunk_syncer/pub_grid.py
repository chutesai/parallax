"""Coarse publication grid (sealed ``legacy_trunk_home.publication_grid``; home side only).

The home's exact state of a fragment is ``fp32(Pub) + R`` (the bf16 published master plus the fp32
publication residual). Without this key a version publishes the bf16 value nearest to the exact one,
so nearly every update that moves a value by a bf16 step travels to every learner. With the key the
PUBLISHED value is restricted to a coarser set of bf16 values and changes only when the exact state
has moved by a meaningful step; what is held back stays in ``R`` (``publish.py`` computes
``R' = (D + R) - (fp32(Pub') - fp32(Pub))`` exactly as before), so nothing is dropped.

The grid: bf16 values that keep ``b`` significand bits (``significand_bits``, 3..8; bf16 has 8), that
is, whose low ``8 - b`` mantissa bits are zero. It is a relative grid: the step is ``2^(e - (b - 1))``
for a value in ``[2^e, 2^(e+1))``. With the optional ``floor_from_median: k`` (-24..8) the step stops
shrinking below ``2^F``, ``F = (binary exponent of the tensor's median magnitude) + k``: values
smaller than ``2^F`` sit on an absolute grid of step ``2^(F - (b - 1))`` (the same arithmetic as the
subnormal range of a floating-point format with ``b`` significand bits and least exponent ``F``).
The median is taken on the published state the version starts from, per tensor, with integer
operations on the bit patterns.

The rule, per value, with ``x = fp32(Pub) + (D + R)`` (one IEEE fp32 addition per value) and ``p`` the
value published now:

    keep p                               if |ord(x) - ord(p)| < G/2 + h * G
    else publish the grid value nearest to x (ties to the even grid index), with the sign of x

``ord`` is the value's position in units of a 2^-23 of its binade (the fp32 bit pattern read as a
sign-magnitude integer, shifted so the floor binade is the lowest; linear below the floor), ``G =
2^(24 - b)`` is one grid step in those units and ``h = hysteresis_64 / 64`` (sealed as an integer 0..32:
a run object carries no floating point).
With ``h = 0`` this is plain rounding to the grid for a value that is on the grid, and a value that
is not on it yet (a bf16 genesis) stays where it is until the exact state has moved half a step away:
a run that starts from a bf16 state does not republish every value at its first version. With ``b =
8``, ``h = 0`` and no floor it is ``bf16(x)``, the arithmetic of ``publication_direct``.

Everything here is integer arithmetic on bit patterns, comparisons, and multiplications of a
float64 by a power of two followed by ``floor`` (exact). There is no sum over values, no logarithm
and no library rounding mode: two homes on different processors and builds compute the same bytes
(``scripts/publication_grid_vectors.py`` writes a digest of fixed vectors to compare across hosts).

What a learner trains on: ``Pub``, every value within ``(0.5 + h)`` of a grid step of the home's exact
state: a relative error of at most ``(0.5 + h) * 2^-(b - 1)`` (b = 5, h = 0.25: 4.7 percent of the
value; with a floor, an absolute error of at most ``(0.5 + h) * 2^(F - b + 1)`` for the values below
``2^F``). What the home merges into: its exact state. A learner's offer is a difference from the
published value it installed; the home adds the merged update to ``D`` and so to ``fp32(Pub) + R``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["PublicationGrid", "GridError", "parse_mode", "validate_sealed", "from_sealed", "grid_publish",
           "median_exponent", "MODE_PREFIX"]

MODE_PREFIX = "grid:"
_CHUNK = 1 << 21
_HYST_DEN = 64


class GridError(ValueError):
    pass


@dataclass(frozen=True)
class PublicationGrid:
    significand_bits: int            # 3..8
    hysteresis_64: int = 0           # h * 64, 0..32
    floor_from_median: int | None = None   # None: no floor (purely relative); -24..8: F = median exponent + k, per tensor

    def __post_init__(self) -> None:
        if isinstance(self.significand_bits, bool) or not isinstance(self.significand_bits, int) \
                or not 3 <= self.significand_bits <= 8:
            raise GridError("publication_grid.significand_bits must be an integer 3..8")
        if isinstance(self.hysteresis_64, bool) or not isinstance(self.hysteresis_64, int) \
                or not 0 <= self.hysteresis_64 <= 32:
            raise GridError("publication_grid.hysteresis_64 must be an integer 0..32 (64ths of a grid step)")
        f = self.floor_from_median
        if f is not None and (isinstance(f, bool) or not isinstance(f, int) or not -24 <= f <= 8):
            raise GridError("publication_grid.floor_from_median must be an integer -24..8")

    @property
    def hysteresis(self) -> float:
        return self.hysteresis_64 / _HYST_DEN

    @property
    def mode(self) -> str:
        """The string the engine and a replay pass to ``publish(exact_delta=...)``."""
        f = "n" if self.floor_from_median is None else str(self.floor_from_median)
        return f"{MODE_PREFIX}{self.significand_bits}:{self.hysteresis_64}:{f}"

    def stats(self) -> dict[str, float]:
        """What the committed record says, so a replay and the independent checker follow it."""
        out = {"xgrid": 1.0, "xgrid_bits": float(self.significand_bits), "xgrid_hyst64": float(self.hysteresis_64)}
        if self.floor_from_median is not None:
            out["xgrid_floor"] = float(self.floor_from_median)
        return out

    def to_sealed(self) -> dict:
        out: dict[str, Any] = {"v": 1, "significand_bits": self.significand_bits, "hysteresis_64": self.hysteresis_64}
        if self.floor_from_median is not None:
            out["floor_from_median"] = self.floor_from_median
        return out


def is_mode(mode: Any) -> bool:
    return isinstance(mode, str) and mode.startswith(MODE_PREFIX)


def parse_mode(mode: str) -> PublicationGrid:
    parts = str(mode)[len(MODE_PREFIX):].split(":") if is_mode(mode) else []
    if len(parts) != 3:
        raise GridError(f"not a publication grid mode: {mode!r}")
    try:
        b, h = int(parts[0]), int(parts[1])
        f = None if parts[2] == "n" else int(parts[2])
    except ValueError as exc:
        raise GridError(f"not a publication grid mode: {mode!r}") from exc
    return PublicationGrid(b, h, f)


def mode_of_record_stats(stats: Mapping[str, Any], prefix: str = "pub.") -> str:
    """The mode a committed record names, or "" when it was not published on a grid."""
    if float(stats.get(f"{prefix}xgrid", 0.0) or 0.0) != 1.0:
        return ""
    floor = stats.get(f"{prefix}xgrid_floor")
    return PublicationGrid(int(stats[f"{prefix}xgrid_bits"]), int(stats[f"{prefix}xgrid_hyst64"]),
                           None if floor is None else int(floor)).mode


def validate_sealed(value: Any) -> PublicationGrid:
    """The sealed map ``{v: 1, significand_bits: 3..8, hysteresis_64: 0..32[, floor_from_median: -24..8]}``.
    Integers only (a run object carries no floating point): ``hysteresis_64`` is the hysteresis in 64ths of
    a grid step, 16 for a quarter."""
    if not isinstance(value, Mapping):
        raise GridError("publication_grid must be a map")
    unknown = sorted(set(value) - {"v", "significand_bits", "hysteresis_64", "floor_from_median"})
    if unknown:
        raise GridError(f"publication_grid has unknown keys {unknown}")
    if value.get("v") != 1 or isinstance(value.get("v"), bool):
        raise GridError("publication_grid.v must be 1")
    if "significand_bits" not in value or "hysteresis_64" not in value:
        raise GridError("publication_grid needs significand_bits and hysteresis_64")
    h = value["hysteresis_64"]
    f = value.get("floor_from_median")
    if "floor_from_median" in value and (isinstance(f, bool) or not isinstance(f, int)):
        raise GridError("publication_grid.floor_from_median must be an integer -24..8")
    return PublicationGrid(value["significand_bits"], h, f)


def from_sealed(run_or_policy: Any) -> PublicationGrid | None:
    """The grid a sealed run object (or its ``legacy_trunk_home`` map) selects; None when the key is absent."""
    if not isinstance(run_or_policy, Mapping):
        return None
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, Mapping) or pol.get("publication_grid") is None:
        return None
    return validate_sealed(pol["publication_grid"])


def median_exponent(pub_bits: np.ndarray) -> int:
    """Binary exponent of the lower median magnitude of a tensor given as bf16 bit patterns. Integer only:
    the magnitude patterns order like the magnitudes, so the median pattern is found by selection."""
    mag = (np.ascontiguousarray(pub_bits).view(np.uint16) & np.uint16(0x7FFF))
    if mag.size == 0:
        return -126
    k = (mag.size - 1) // 2
    med = int(np.partition(mag, k)[k])
    return max(-126, min(127, (med >> 7) - 127))


def _ordinal(f32: np.ndarray, floor_exp: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(position in grid units of 2^-23 of a binade as a non-negative int64, sign bit as bool)."""
    u = f32.view(np.uint32)
    neg = (u >> np.uint32(31)).astype(bool)
    mag = (u & np.uint32(0x7FFFFFFF)).astype(np.int64)
    if floor_exp is None:
        return mag, neg
    c = (int(floor_exp) + 126) << 23
    lin = mag < ((int(floor_exp) + 127) << 23)
    out = mag - c
    if lin.any():
        # |x| * 2^(23 - F): a float64 times a power of two is exact; floor drops what is below one unit
        a = np.abs(f32[lin].astype(np.float64)) * (2.0 ** (23 - int(floor_exp)))
        out[lin] = np.floor(a).astype(np.int64)
    return out, neg


def _from_ordinal(q: np.ndarray, neg: np.ndarray, floor_exp: int | None) -> np.ndarray:
    """bf16 bit patterns (uint16) of grid positions ``q`` (multiples of the grid step) with the given signs."""
    if floor_exp is None:
        mag16 = (q >> 16).astype(np.uint16)
    else:
        c = (int(floor_exp) + 126) << 23
        hi = q >= (1 << 23)
        mag32 = (q + c).astype(np.uint32)
        if not hi.all():
            lo = ~hi
            v = (q[lo].astype(np.float64) * (2.0 ** (int(floor_exp) - 23))).astype(np.float32)   # exact: <= 8 significant bits
            mag32[lo] = v.view(np.uint32)
        mag16 = (mag32 >> np.uint32(16)).astype(np.uint16)
    return mag16 | (neg.astype(np.uint16) << np.uint16(15))


def _grid_chunk(x: np.ndarray, old_bits: np.ndarray, grid: PublicationGrid, floor_exp: int | None) -> np.ndarray:
    g = 24 - grid.significand_bits
    G = 1 << g
    half = G >> 1
    thr = half + (grid.hysteresis_64 * G) // _HYST_DEN          # G >= 2^16: exact
    old_f32 = (old_bits.view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
    ox, nx = _ordinal(x, floor_exp)
    op, np_ = _ordinal(old_f32, floor_exp)
    dist = np.abs(np.where(nx, -ox, ox) - np.where(np_, -op, op))
    keep = dist < thr
    r = ox & (G - 1)
    base = ox - r
    up = (r > half) | ((r == half) & (((base >> g) & 1) == 1))
    q = base + (up.astype(np.int64) << g)
    new_bits = _from_ordinal(q, nx, floor_exp)
    return np.where(keep, old_bits.view(np.uint16), new_bits)


def grid_publish(x_fp32: np.ndarray, old_bits: np.ndarray, grid: PublicationGrid,
                 key_spans: Sequence[tuple[int, int]] | None = None) -> np.ndarray:
    """The bf16 bit patterns (int16) to publish. ``x_fp32``: the exact target per value (float32, finite);
    ``old_bits``: the published bf16 state as int16 or uint16; ``key_spans``: (offset, numel) of every
    tensor, used for the floor only (None: the whole vector is one tensor)."""
    x = np.ascontiguousarray(x_fp32, dtype=np.float32).reshape(-1)
    old = np.ascontiguousarray(old_bits).reshape(-1)
    if old.dtype not in (np.int16, np.uint16) or old.size != x.size:
        raise GridError("old_bits must be the bf16 bit patterns of the same number of values")
    old = old.view(np.uint16)
    out = np.empty(x.size, dtype=np.uint16)
    spans = [(0, int(x.size))] if (key_spans is None or grid.floor_from_median is None) else [(int(o), int(n)) for o, n in key_spans]
    for off, n in spans:
        floor_exp = None
        if grid.floor_from_median is not None:
            # least floor: a linear step of 2^(F - b + 1) must stay a normal fp32 number
            floor_exp = max(-100, min(100, median_exponent(old[off:off + n]) + grid.floor_from_median))
        for s in range(off, off + n, _CHUNK):
            e = min(off + n, s + _CHUNK)
            out[s:e] = _grid_chunk(x[s:e], old[s:e], grid, floor_exp)
    return out.view(np.int16)
