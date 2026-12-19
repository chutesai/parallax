"""Direction-persistence telemetry of the published trunk update (theta).

Per class, on every UPDATE version v the home syncer records how much the
update it publishes, D_v = eta (F + Dd' + M) (`StepResult.D`, fragment-flat),
keeps pointing the same way:

  persist_cos_prev   cos(D_v, D_{v-1})       lag-1 persistence (previous UPDATE of
                                             this class on this fragment)
  persist_cos_ema    cos(D_v, E_{v-1})       persistence against the EMA of past
                                             updates, E_v = a E_{v-1} + (1 - a) D_v,
                                             a = 0.5 ** (1 / half_life) (default
                                             half-life 5 updates)
  persist_coherence  ||E_v|| / N_v           N_v = a N_{v-1} + (1 - a) ||D_v||: 1 when
                                             every update points the same way, ~
                                             sqrt((1 - a) / (1 + a)) (0.26 at h = 5)
                                             for independent directions
  persist_n          updates folded into E before this one (0 = the cosines are
                     undefined and recorded as 0.0)

Pure telemetry: computed from tensors the syncer already has (the step's D),
zero extra network, never an input to the math. The state is a candidate
plan (`SyncerEngine.compute` only READS the committed state, chunkwise, and
keeps a reference to the published D; `apply_candidate` folds it in IN
PLACE on commit), so replay rebuilds it from the records it applies;
it is NOT checkpointed (a restart starts from persist_n = 0) and is not part
of any digest. Memory: D_{v-1} and E in bf16 over the class's own support
(the fragment's class view) -- together half the size of the class's fp32
velocity; working memory is bounded by CHUNK-element temporaries. `MESH_TRUNK_PERSIST_HALF_LIFE` sets the half-life in updates;
0 disables (no state, all keys 0.0).

Telemetry never takes the syncer down: the engine calls `safe_step`, which
turns any exception into "no stats, state unchanged" (logged); an invalid
env value disables the telemetry with an error log instead of refusing to
start. Every emitted value is finite and clamped (cosines to [-1, 1],
coherence to [0, 1]: the bf16 EMA can overshoot 1 by ~0.4%). A class whose
view does not match the step's geometry is skipped (never measured over
coordinates outside its support). Candidates that halt are not measured.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

import torch

logger = logging.getLogger(__name__)

ENV_HALF_LIFE = "MESH_TRUNK_PERSIST_HALF_LIFE"
DEFAULT_HALF_LIFE = 5.0
STAT_KEYS = ("persist_cos_prev", "persist_cos_ema", "persist_coherence", "persist_n")
_STORE = torch.bfloat16


def half_life(env: Mapping[str, str] | None = None, *, strict: bool = True) -> float:
    """The EMA half-life in updates (0 = disabled). `strict=False` (the engine)
    logs an invalid value and disables the telemetry instead of raising."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_HALF_LIFE, "") or "").strip()
    if not raw:
        return DEFAULT_HALF_LIFE
    try:
        value = float(raw)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(raw)
    except ValueError:
        msg = f"{ENV_HALF_LIFE} must be a finite number >= 0 (0 disables), got {raw!r}"
        if strict:
            raise ValueError(msg) from None
        logger.error("%s: persistence telemetry DISABLED", msg)
        return 0.0
    return value


@dataclass
class ClassPersistence:
    prev: torch.Tensor      # D_{v-1} on the class support, bf16 (updated IN PLACE at commit)
    ema: torch.Tensor       # E_{v-1} on the class support, bf16 (updated IN PLACE at commit)
    norm_ema: float         # N_{v-1}
    n: int                  # updates folded in


@dataclass(frozen=True)
class _Planned:
    """What a committed UPDATE folds into one class's state (references, no copies)."""
    d: torch.Tensor                          # the PUBLISHED fragment-flat D (the step's own tensor)
    segments: tuple[tuple[int, int], ...]    # (fragment offset, length) of the class support
    norm_ema: float
    n: int


CHUNK = 1 << 20   # elements per working chunk: bounded temporaries whatever the fragment size


def _segments(view: Any, numel: int) -> tuple[tuple[int, int], ...] | None:
    """The class support as (offset, length) slices of the fragment-flat vector; the whole vector when there is
    no view (the class is zero elsewhere); None when the view does not describe this vector (skip the class)."""
    if view is None:
        return ((0, int(numel)),)
    offsets = getattr(view, "offsets", None)
    numels = getattr(view, "numels", None)
    if not offsets or not numels or int(getattr(view, "numel", -1)) != int(numel):
        return None
    return tuple((int(o), int(k)) for o, k in zip(offsets, numels))


def class_support(d: torch.Tensor, view: Any) -> torch.Tensor | None:
    """The class's own slices of a fragment-flat vector (fp32, flat; tests / inspection)."""
    flat = d.detach().reshape(-1)
    segs = _segments(view, flat.numel())
    if segs is None:
        return None
    return torch.cat([flat[o:o + k].float() for o, k in segs])


def _chunks(segments):
    """(fragment offset, support offset, length) chunks of at most CHUNK elements."""
    pos = 0
    for off, length in segments:
        for s in range(0, length, CHUNK):
            k = min(CHUNK, length - s)
            yield off + s, pos + s, k
        pos += length


def step(
    state: Mapping[str, ClassPersistence], steps: Mapping[str, Any], views: Mapping[str, Any] | None,
    *, half_life_updates: float, fixed_order: bool = False,
) -> tuple[dict[str, _Planned], dict[str, float]]:
    """(commit plan, `{cls}.persist_*` stats) for one UPDATE: READS the committed state chunkwise (fp64
    accumulation: no overflow, no full-size temporaries) and allocates nothing persistent. `commit` folds the plan
    in. A class absent from `steps` (or skipped) keeps its state and reports nothing."""
    plan: dict[str, _Planned] = {}
    stats: dict[str, float] = {}
    if half_life_updates <= 0.0:
        return plan, stats
    if fixed_order:
        # sealed outer_arithmetic = 1: each chunk's sum in fixed order (the statistics go into the record)
        from mesh.runtime.trunk_syncer.merge import f64_dot as _dot
    else:
        _dot = torch.dot
    a = 0.5 ** (1.0 / float(half_life_updates))
    for cls in sorted(steps):
        d_full = getattr(steps[cls], "D", None)
        if not isinstance(d_full, torch.Tensor):
            continue
        flat = d_full.detach().reshape(-1)
        segs = _segments((views or {}).get(cls), flat.numel())
        if segs is None:
            continue    # geometry mismatch: never measured over coordinates outside the class support
        support = sum(k for _o, k in segs)
        prev = state.get(cls)
        if prev is not None and prev.prev.numel() != support:
            prev = None     # geometry changed: restart
        dd = dp = de = pp = ee = new_ee = 0.0
        for off, pos, k in _chunks(segs):
            d = flat[off:off + k].double()
            dd += float(_dot(d, d))
            if prev is not None:
                p_ = prev.prev[pos:pos + k].double()
                e_ = prev.ema[pos:pos + k].double()
                dp += float(_dot(d, p_))
                de += float(_dot(d, e_))
                pp += float(_dot(p_, p_))
                ee += float(_dot(e_, e_))
                ne = e_.mul_(a).add_(d, alpha=1.0 - a)
                new_ee += float(_dot(ne, ne))
            else:
                new_ee += (1.0 - a) ** 2 * float(_dot(d, d))
        if not all(math.isfinite(x) for x in (dd, dp, de, pp, ee, new_ee)):
            continue    # a non-finite step halts the version anyway: never poison the state
        d_norm = math.sqrt(dd)
        if prev is None:
            cos_prev = cos_ema = 0.0
            norm_ema, n = (1.0 - a) * d_norm, 0
        else:
            cos_prev = _cos(dp, d_norm, pp)
            cos_ema = _cos(de, d_norm, ee)
            norm_ema, n = a * prev.norm_ema + (1.0 - a) * d_norm, prev.n
        coherence = (math.sqrt(new_ee) / norm_ema) if norm_ema > 0.0 else 0.0
        if not (math.isfinite(coherence) and math.isfinite(norm_ema)):
            continue
        stats[f"{cls}.persist_cos_prev"] = cos_prev
        stats[f"{cls}.persist_cos_ema"] = cos_ema
        stats[f"{cls}.persist_coherence"] = max(0.0, min(1.0, coherence))
        stats[f"{cls}.persist_n"] = float(n)
        plan[cls] = _Planned(d=flat, segments=segs, norm_ema=norm_ema, n=n + 1)
    return plan, stats


def _cos(dot: float, a_norm: float, b_sq: float) -> float:
    b_norm = math.sqrt(b_sq) if b_sq > 0.0 else 0.0
    if not (a_norm > 0.0 and b_norm > 0.0):
        return 0.0
    c = dot / (a_norm * b_norm)
    return max(-1.0, min(1.0, c)) if math.isfinite(c) else 0.0


@torch.no_grad()
def commit(state: dict[str, ClassPersistence], plan: Mapping[str, _Planned], *, half_life_updates: float) -> None:
    """Fold a committed UPDATE's plan into `state` IN PLACE (the caller holds the fragment lock; this IS the
    commit): E <- a E + (1 - a) D, D_prev <- D, chunkwise, in bf16. A new / re-shaped class is allocated once."""
    if half_life_updates <= 0.0 or not plan:
        return
    a = 0.5 ** (1.0 / float(half_life_updates))
    for cls, pl in plan.items():
        support = sum(k for _o, k in pl.segments)
        cur = state.get(cls)
        fresh = cur is None or cur.prev.numel() != support
        if fresh:
            cur = ClassPersistence(prev=torch.empty(support, dtype=_STORE), ema=torch.empty(support, dtype=_STORE),
                                   norm_ema=0.0, n=0)
        for off, pos, k in _chunks(pl.segments):
            d = pl.d[off:off + k].float()
            if fresh:
                cur.ema[pos:pos + k].copy_(d * (1.0 - a))
            else:
                cur.ema[pos:pos + k].copy_(cur.ema[pos:pos + k].float().mul_(a).add_(d, alpha=1.0 - a))
            cur.prev[pos:pos + k].copy_(d)
        cur.norm_ema, cur.n = pl.norm_ema, pl.n
        state[cls] = cur


def safe_step(
    state: Mapping[str, ClassPersistence], steps: Mapping[str, Any], views: Mapping[str, Any] | None,
    *, half_life_updates: float, where: str = "", fixed_order: bool = False,
) -> tuple[dict[str, _Planned] | None, dict[str, float]]:
    """`step` behind an exception boundary: telemetry never fails a version.
    On error: (None, {}) -- no stats, nothing to commit."""
    try:
        return step(state, steps, views, half_life_updates=half_life_updates, fixed_order=fixed_order)
    except Exception as exc:  # noqa: BLE001 -- telemetry only; the sync must go on
        logger.error("persistence telemetry failed%s: %s: %s (skipped; state kept)",
                     f" ({where})" if where else "", type(exc).__name__, exc)
        return None, {}


def safe_commit(state: dict[str, ClassPersistence], plan: Mapping[str, _Planned] | None, *,
                half_life_updates: float) -> None:
    """`commit` behind an exception boundary. A failure mid-fold leaves a class half-updated, so every planned
    class is dropped (its next update restarts at persist_n 0) -- telemetry must never fail the commit."""
    if not plan:
        return
    try:
        commit(state, plan, half_life_updates=half_life_updates)
    except Exception as exc:  # noqa: BLE001
        logger.error("persistence telemetry commit failed: %s: %s (classes %s reset)",
                     type(exc).__name__, exc, sorted(plan))
        for cls in plan:
            state.pop(cls, None)
