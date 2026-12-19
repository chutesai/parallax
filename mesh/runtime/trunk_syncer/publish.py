"""Syncer publication (design v7 section 4.3): the WHOLE outer update is
encoded DENSELY in hq4, ONE blob per fragment version covering both classes,
and `Pub' = install(Pub, blob)`.

    D    = sum over classes of  eta * (F + Dd' + M)          (fragment-flat fp32)
    blob = CSRR_hq4(D)   block-absmax quantizer (scale = absmax / 7, the
                         validated uplink rule), one ResultKey per fragment
                         tensor in canonical key order, EVERY position touched
                         (the codec then always picks the dense layout)
    Pub' = install(Pub, blob)      the SAME contract the boxes run

There is no separate momentum wire lane. With publication_residual enabled,
encode D + R and retain R' = D + R - (Pub' - Pub), accounting for both hq4
and bf16 rounding. R changes only with a committed UPDATE and is checkpointed.
Without that option, the legacy master remains Pub' with no numerical carry.
Call shape (S1a's engine): `publish(pub, steps, cfg, views=views)`.

SIGN: displacement convention (`outer.py`): the blob is ADDED to Pub.

Contract checks (all fail CLOSED with `verdict = "noop:halt:<why>"`, an
EMPTY blob and `pub_new` = the untouched `pub_old`; S1a treats a non-update
verdict as a halt with every disposition rejected = full re-credit):
  * every class the views declare must have a step (`missing_class:<cls>`);
  * a merge that failed to bind a packet (`packet_binding:<detail>`);
  * non-finite update / installed state (`nonfinite`, `encode:<detail>`);
  * offline bounds on the REALIZED displacement `fp32(Pub') - fp32(Pub)`
    (Review math r1 #3: the installed bf16 step, not the decoded hq4 values),
    rms / max_abs / cumulative window (`rms_history` = the last per-version
    rms values; the window statistic is their sum plus this version's rms)
    against `cfg.max_aggregate_*` / `cfg.max_cumulative_rms` or an explicit
    `canonical_root.Bounds`.
An update whose realized displacement is exactly zero (exact cancellation,
or hq4/bf16 rounding the whole update away) is flagged `stats["zero_update"]
= 1` (and `stats["cancelled"]`): S1a's engine records it as NOOP reason
cohort with every disposition rejected in legacy mode. Numerical-carry mode
commits it as UPDATE: accepted work is retained in R, so receivers must not
re-credit it. Nonfinite or bounded-out candidates still reject transactionally.

Header: `boundary_index` = the produced version, `box_ids` = the admitted
contributors (sorted node ids) with their `g_norm` as `raw_norms`,
`geometry_hash` over the fragment's keys, `semantic_hash` fingerprinting the
publication recipe. The digest is `trunk_client.fragment_digest_of` over the
per-key slices of the flat bf16 vector (S2's `FragmentLayout.digest`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.trunk_client import fragment_digest_of
from mesh.runtime.trunk_syncer.install import decode_blob, install_decoded
from mesh.runtime.trunk_syncer.merge import (
    CLS_RDA,
    WIRE_LANE_OF_CLASS,
    FragmentClassView,
    SyncerConfig,
    all_keys_of,
    f64_dot,
    f64_norm,
)

__all__ = ["Publication", "hq4_step_bound", "publication_digest", "publish"]

_HQ4_QMAX = 7.0
_HQ4_SCALE_FLOOR = 1e-12
VERDICT_UPDATE = "update"


@dataclass
class Publication:
    blob: bytes
    pub_new: torch.Tensor
    digest: str
    stats: dict = field(default_factory=dict)
    verdict: str = VERDICT_UPDATE
    # retained only with publish(..., keep_buffers=True) (tests/telemetry)
    values: torch.Tensor | None = None      # the pre-encode dense update D
    d_exact: torch.Tensor | None = None
    displacement: torch.Tensor | None = None   # fp32(Pub') - fp32(Pub)
    residual_new: torch.Tensor | None = None

    @property
    def is_update(self) -> bool:
        return self.verdict == VERDICT_UPDATE


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _key_rows(views: Any, numel: int) -> list[tuple[str, int, int, tuple[int, ...], str]]:
    """(key, offset, numel, shape, cls) rows from S1a's `views[p]` mapping,
    a `FragmentClassView`, or S2's `FragmentLayout`; a single anonymous key
    when nothing is known."""
    if views is None:
        rows: list[tuple[str, int, int, tuple[int, ...], str]] = []
    elif isinstance(views, FragmentClassView):
        rows = all_keys_of({views.cls: views})
    elif isinstance(views, Mapping):
        rows = all_keys_of(views)
    elif hasattr(views, "key_order") and hasattr(views, "offsets"):
        rows = []
        class_of = getattr(views, "class_of", None)
        for key, off, n, shape in zip(views.key_order, views.offsets, views.numels, views.shapes):
            cls_name = class_of(key) if callable(class_of) else CLS_RDA
            rows.append((str(key), int(off), int(n), tuple(int(s) for s in shape), str(cls_name)))
        rows.sort(key=lambda r: r[1])
    else:
        raise TypeError(f"unsupported views {type(views).__name__}")
    if not rows:
        return [("pub", 0, int(numel), (int(numel),), CLS_RDA)]
    covered = sum(r[2] for r in rows)
    if covered != int(numel) or rows[0][1] != 0:
        raise ValueError(f"class views cover {covered} of {numel} elements")
    return rows


def publication_digest(pub_flat: torch.Tensor, views: Any) -> str:
    """The digest every box verifies: `fragment_digest_of` over the per-key
    slice views of the flat vector (== S2's `FragmentLayout.digest`); with no
    views it is the digest of the whole vector under the name "pub" (S1a's
    genesis default)."""
    flat = pub_flat.detach().reshape(-1)
    rows = _key_rows(views, int(flat.numel()))
    if len(rows) == 1 and rows[0][0] == "pub" and views is None:
        return fragment_digest_of({"pub": flat})
    return fragment_digest_of({key: flat[off:off + n].view(shape) for key, off, n, shape, _cls in rows})


def hq4_step_bound(values: torch.Tensor, rows: Sequence[tuple[str, int, int, tuple[int, ...], str]], block_size: int) -> torch.Tensor:
    """Per-coordinate bound on the hq4 re-quantization error: half the
    block's step `0.5 * max(absmax_block / 7, 1e-12)` (the codec floors its
    scale at 1e-12; blocks are per key, like the codec)."""
    out = torch.zeros(values.numel(), dtype=torch.float32)
    bs = int(block_size)
    for _key, off, n, _shape, _cls in rows:
        seg = values[off:off + n].abs()
        for b in range(0, n, bs):
            step = max(float(seg[b:b + bs].max().item()) / _HQ4_QMAX, _HQ4_SCALE_FLOOR)
            out[off + b:off + min(n, b + bs)] = 0.5 * step
    return out


# --------------------------------------------------------------------------
# publish
# --------------------------------------------------------------------------

def _contributors(steps: Mapping[str, Any]) -> tuple[list[int], list[float]]:
    """Sorted unique node ids with their g_norm (rda lane preferred)."""
    by_node: dict[int, float] = {}
    for cls_name in sorted(steps):
        merge = getattr(steps[cls_name], "merge", None)
        for row in getattr(merge, "rows", ()) or ():
            if row.get("guard_rejected"):
                continue   # rejected by the update guards: not in the record's accepted rows, so not in a replay
            node = int(row.get("node_id", 0))
            if cls_name == CLS_RDA or node not in by_node:
                by_node[node] = float(row.get("g_norm", 0.0))
    nodes = sorted(by_node)
    return nodes, [by_node[n] for n in nodes]


def _fragment_id(views: Any) -> int:
    if isinstance(views, Mapping):
        for v in views.values():
            if v is not None:
                return int(v.fragment_id)
    elif views is not None and hasattr(views, "fragment_id"):
        return int(views.fragment_id)
    return 0


def _expected_classes(views: Any) -> set[str]:
    if isinstance(views, Mapping):
        return {str(c) for c, v in views.items() if v is not None and getattr(v, "keys", ())}
    if isinstance(views, FragmentClassView):
        return {views.cls}
    if views is not None and hasattr(views, "key_order") and hasattr(views, "class_of"):
        return {str(views.class_of(k)) for k in views.key_order}
    return set()


# The remainder budget of the additive publication (see publish): shift 17 = no part of the carried
# remainder is released in this version.
REMAINDER_SHIFT_HELD = 17
_REMAINDER_SHIFT_MARK = "+r"


def split_remainder_shift(mode: str) -> tuple[str, int | None]:
    """("add:<...>", shift or None) of a mode string a replay passes: the record's mode with "+r<shift>"
    appended when the record names how much of the remainder its version released."""
    text = str(mode)
    if _REMAINDER_SHIFT_MARK in text:
        head, _, tail = text.rpartition(_REMAINDER_SHIFT_MARK)
        if tail.isdigit() and 0 <= int(tail) <= REMAINDER_SHIFT_HELD:
            return head, int(tail)
        raise ValueError(f"not a publication mode: {mode!r}")
    return text, None


def remainder_release_reserve(max_aggregate_rms: float, max_cumulative_rms: float) -> float:
    """What a version that releases only a PART of a carried remainder leaves free under the cumulative
    bound: the size of one full step (max_aggregate_rms), and never more than half the cumulative bound.
    A remainder that drains right at the cumulative bound would fill the window, and the next honest
    step, small enough by itself, would halt the round (and a halt changes nothing, so the one after it
    too). With the reserve the window of a draining remainder stays at most max_cumulative_rms minus the
    reserve, so a step of at most the reserve still publishes. 0 when the cumulative bound is unbounded."""
    max_cum = float(max_cumulative_rms)
    if not math.isfinite(max_cum):
        return 0.0
    return min(float(max_aggregate_rms), max_cum / 2.0)


def _breaches_bounds(pub_new: torch.Tensor, flat_old: torch.Tensor, cfg: SyncerConfig, bounds: Any,
                     rms_history: Sequence[float], numel: int, rms_of: Any, reserve: float = 0.0) -> bool:
    """Whether a candidate published state trips an aggregate bound, by exactly the arithmetic and the
    comparisons of the checks at the end of publish (root mean square by the caller's own function, largest
    value, the window's sum). ``reserve``: what the candidate must leave free under the cumulative bound
    (``remainder_release_reserve``, for a candidate that releases a part of the remainder; 0: the bound)."""
    disp = pub_new.detach().reshape(-1).float() - flat_old.float()
    if not bool(torch.isfinite(disp).all().item()):
        return True
    rms = float(rms_of(disp))
    max_abs = float(disp.abs().max().item()) if numel else 0.0
    keep = max(0, int(cfg.cumulative_window) - 1)
    history = [float(x) for x in rms_history][-keep:] if keep else []
    return (rms > float(getattr(bounds, "max_aggregate_rms", cfg.max_aggregate_rms))
            or max_abs > float(getattr(bounds, "max_aggregate_abs", cfg.max_aggregate_abs))
            or float(sum(history)) + rms > float(getattr(bounds, "max_cumulative_rms", cfg.max_cumulative_rms)) - float(reserve))


def _noop(pub_old: torch.Tensor, views: Any, stats: dict, why: str) -> Publication:
    stats = dict(stats)
    stats["halt"] = why
    return Publication(
        blob=b"", pub_new=pub_old, digest=publication_digest(pub_old, views), stats=stats, verdict=f"noop:halt:{why}",
    )


def publish(
    pub_old: torch.Tensor, steps: Mapping[str, Any], cfg: SyncerConfig, *, views: Any = None,
    version: int | None = None, bounds: Any = None, rms_history: Sequence[float] = (), keep_buffers: bool = False,
    residual: torch.Tensor | None = None, exact_delta: str = "", zstd_level: int = 0,
    zstd_library: str = "",
) -> Publication:
    """Section 4.3. `steps[cls]` are `outer.StepResult`s (fragment-flat
    `D` = eta * (F + Dd' + M), or `D_exact` + `M`), `views` S1a's `views[p]`
    mapping (cls -> `FragmentClassView`) or S2's `FragmentLayout`. Nothing
    passed in is mutated."""
    if not isinstance(cfg, SyncerConfig):
        raise TypeError(f"publish(pub, steps, cfg, ...): cfg must be a SyncerConfig, got {type(cfg).__name__}")
    cfg.validate()
    # a replay of an additive version names how much of the carried remainder the record released
    # ("+r<shift>" after the mode, see the remainder budget below); taken off before anything reads the mode
    additive_forced_shift = None
    if isinstance(exact_delta, str) and exact_delta.startswith("add:"):
        exact_delta, additive_forced_shift = split_remainder_shift(exact_delta)
    if exact_delta == "direct_fb":
        # Sealed publication_direct_fallback: direct rounding always publishes an exact delta, which for
        # an update that moves most values (a large cohort) is larger than the standard blob (4 bits per
        # value). When the exact delta is larger than half the standard blob's size before compression,
        # the standard version (the 4-bit quantised update, its own Pub' and remainder) is built too and
        # the SMALLER of the two is this version. The record says which (pub.xdirect or not), so a replay
        # and the independent checker follow the record.
        kw = dict(views=views, version=version, bounds=bounds, rms_history=rms_history, keep_buffers=keep_buffers,
                  residual=residual, zstd_level=zstd_level, zstd_library=zstd_library)
        first = publish(pub_old, steps, cfg, exact_delta="direct", **kw)
        if not first.is_update or float(first.stats.get("bytes", 0.0)) * 4.0 <= float(pub_old.numel()):
            return first
        second = publish(pub_old, steps, cfg, exact_delta="", **kw)
        if second.is_update and float(second.stats["bytes"]) < float(first.stats["bytes"]):
            second.stats["xfallback"] = 1.0
            second.stats["xfallback_direct_bytes"] = float(first.stats["bytes"])
            return second
        return first
    if pub_old.dtype != torch.bfloat16:
        raise TypeError(f"Pub must be bf16, got {pub_old.dtype}")
    flat_old = pub_old.detach().reshape(-1)
    numel = int(flat_old.numel())
    rows = _key_rows(views, numel)
    eta = float(cfg.outer_lr)
    stats: dict[str, float] = {}

    expected = _expected_classes(views)
    missing = sorted(expected - set(steps))
    if missing:
        return _noop(pub_old, views, stats, f"missing_class:{','.join(missing)}")
    for cls_name in sorted(steps):
        merge = getattr(steps[cls_name], "merge", None)
        why = str(getattr(merge, "binding_error", "") or "")
        if why:
            return _noop(pub_old, views, stats, f"packet_binding:{cls_name}:{why}")

    d_exact = torch.zeros(numel, dtype=torch.float32)
    values = torch.zeros(numel, dtype=torch.float32)
    support = torch.zeros(numel, dtype=torch.bool)
    cancelled = 0
    if version is None:
        version = 0
        for s in steps.values():
            merge = getattr(s, "merge", None)
            if merge is not None:
                version = max(version, int(getattr(merge, "version", 0)))
    for cls_name in sorted(steps):
        step = steps[cls_name]
        de = step.D_exact.detach().float().reshape(-1)
        d_cls = getattr(step, "D", None)
        if d_cls is None:
            d_cls = de + step.M.detach().float().reshape(-1) * np.float32(eta)
        d_cls = d_cls.detach().float().reshape(-1)
        if de.numel() != numel or d_cls.numel() != numel:
            raise ValueError(f"class {cls_name!r} step vectors are not fragment-flat ({numel})")
        d_exact.add_(de)      # in place on publish's own buffers (one IEEE add each)
        values.add_(d_cls)
        merge = getattr(step, "merge", None)
        if merge is not None and getattr(merge, "support", None) is not None:
            support |= merge.support.to(torch.bool)
        if merge is not None and bool(getattr(merge, "cancelled", False)):
            cancelled += 1
    # Sealed publication_additive with a remainder cap (pub_additive.py "THE BOUND"): the norms of the outer
    # step and of the remainder carried in, each by itself, before they are added (fixed-order sums).
    _cap_rule = None
    if isinstance(exact_delta, str) and exact_delta.startswith("add:") and exact_delta.count(":") > 2:
        from mesh.runtime.trunk_syncer import pub_additive as _pa_cap
        _cap_rule = _pa_cap.parse_mode(exact_delta)
        _cap_rule = _cap_rule if _cap_rule.remainder_cap_x8 else None
    _cap_step_norm = f64_norm(values) if _cap_rule is not None else 0.0
    _cap_prev_norm = 0.0
    if cfg.publication_residual and residual is not None:
        if residual.numel() != numel:
            raise ValueError('publication residual has wrong geometry')
        if _cap_rule is not None:
            _cap_prev_norm = f64_norm(residual.detach().float().reshape(-1))
        values.add_(residual.detach().float().reshape(-1))
    if not bool(torch.isfinite(values).all().item()):
        return _noop(pub_old, views, stats, "nonfinite")

    # Sealed publication_direct (exact_delta "direct"): the published value is the bf16 value nearest to
    # the exact one, fp32(Pub) + D + R, without the 4-bit quantiser in between. The quantiser's error
    # (up to a fourteenth of a block's largest entry) otherwise decides the rounding of every parameter
    # whose exact value sits near a rounding boundary, anew each version: parameters flip back and
    # forth and every flip travels to every learner. The version is always published as an exact delta.
    # Sealed publication_grid (exact_delta "grid:<bits>:<hysteresis in 64ths>:<floor>", pub_grid.py): as
    # direct, but the published value stays on a coarser set of bf16 values and changes only when the
    # exact value has moved more than (0.5 + hysteresis) of a grid step away from it. What is held back
    # is in the residual computed below, as for every other mode.
    grid = None
    if isinstance(exact_delta, str) and exact_delta.startswith("grid:"):
        from mesh.runtime.trunk_syncer import pub_grid as _pg
        grid = _pg.parse_mode(exact_delta)
    # Sealed publication_additive (exact_delta "add:<values per block>:<form>", pub_additive.py): at most
    # that many values of each block of 4,096 are published, as a low-bit additive value with one scale
    # per block; the published state is the pure function pub_additive.apply of the previous state and the
    # blob. Everything not published stays in the residual computed below, as for every other mode.
    additive = None
    if isinstance(exact_delta, str) and exact_delta.startswith("add:"):
        from mesh.runtime.trunk_syncer import pub_additive as _pa
        additive = _pa.parse_mode(exact_delta)
        if not cfg.publication_residual:
            return _noop(pub_old, views, stats, "additive_needs_publication_residual")
    direct = exact_delta == "direct" or grid is not None or additive is not None
    nodes, raw_norms = _contributors(steps)
    if not nodes:
        nodes, raw_norms = [0], [0.0]
    values_np = values.numpy()
    touched_np = np.ones(numel, dtype=bool)   # dense: every position carried
    keys = []
    for key, off, n, _shape, cls_name in rows:
        keys.append(
            wire.ResultKey(
                numel=int(n), lane=WIRE_LANE_OF_CLASS.get(cls_name, wire.LANE_NORMAL),
                fresh=wire.ResultTensor(values=values_np[off:off + n], touched=touched_np[off:off + n]), debt=None,
            )
        )
    geometry = wire.geometry_hash(
        [(key, int(n), WIRE_LANE_OF_CLASS.get(cls_name, wire.LANE_NORMAL)) for key, _off, n, _shape, cls_name in rows],
        block_size=int(cfg.block_size), value_bits=int(cfg.value_bits),
    )
    semantic = wire.semantic_hash({
        "publisher": "trunk-syncer-v7", "memory_mode": cfg.memory_mode, "outer_lr": cfg.outer_lr,
        "radial_target": cfg.effective_radial_target(), "rda_cap_ref": cfg.rda_cap_ref,
    })
    result = wire.MergedResult(
        fragment_id=_fragment_id(views), boundary_index=int(version), semantic_hash=semantic,
        geometry_hash=geometry, topology_digest=0, n_contrib=len(nodes), n_nz=len(nodes),
        box_ids=np.asarray(nodes, dtype=np.uint32), raw_norms=np.asarray(raw_norms, dtype=np.float32),
        ref_hashes=np.zeros(len(nodes), dtype=np.uint64), sum_raw_norms=float(sum(raw_norms)),
        cos_stats=np.zeros((6, 3), dtype=np.float64), block_size=int(cfg.block_size),
        result_dtype=wire.RESULT_HQ4, keys=keys, applied_seqs=np.zeros(len(nodes), dtype=np.uint64),
    )
    # Sealed outer_arithmetic = 1: the statistics below from fixed-order double precision sums (the same
    # bytes on every host). rms and the cumulative rms are compared with the publication bounds further
    # down, so with the library reductions a bound can fall on either side on two hosts.
    fixed_order = int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1
    if fixed_order:
        def _l2(t: torch.Tensor) -> float:
            return f64_norm(t)

        def _rms(t: torch.Tensor) -> float:
            return math.sqrt(f64_dot(t, t) / float(numel)) if numel else 0.0
    else:
        def _l2(t: torch.Tensor) -> float:
            return math.sqrt(float(t.double().square().sum().item()))

        def _rms(t: torch.Tensor) -> float:
            return math.sqrt(float(t.double().square().mean().item())) if numel else 0.0
    if direct:
        blob = b""                                           # the exact delta is built below
        idx = torch.arange(numel, dtype=torch.int64)
        deq = values
        requant = torch.zeros(numel, dtype=torch.float32)
        # one IEEE add, then round to nearest even: the arithmetic of install_decoded on the exact values
        additive_shift = 0
        if additive is not None:
            # THE REMAINDER BUDGET (review F1.3). The version's intended change is V = D + R: this round's outer
            # step plus the remainder carried from earlier versions. The aggregate bounds below judge what a
            # version DISPLACES. A remainder large enough to trip one used to halt the round; a halt leaves
            # the remainder as it is, so the next round halted again, for ever. Now, when V trips a bound and
            # a remainder was carried, the version releases only a part of it: D + R / 2^j for a j in 1..16,
            # else D alone (shift 17). The step D is never scaled: a step that is out of bounds by itself
            # halts the round exactly as before, and no version displaces more than the bounds allow. What is
            # not released stays in the remainder (computed below from the FULL V as always) and drains over
            # the next versions. R / 2^j is exact in fp32 and D + R / 2^j is one fp32 addition per value.
            #
            # WHICH j (the rule a checker reproduces; at most five builds after the first). A candidate is
            # ADMISSIBLE when its displacement is inside the per-version bounds and leaves
            # ``remainder_release_reserve`` free under the cumulative bound (so a remainder that is being
            # released never fills the window an honest step needs). V itself admissible: everything is
            # released (shift 0, as before). Else j = 16 is tried first: not admissible, D alone (17).
            # Otherwise a bisection between 0 (not admissible) and 16 (admissible): the middle is tried, an admissible
            # middle becomes the upper end, another the lower end, until they are neighbours; the upper end
            # is the shift. Where admissibility grows with j (the usual case: a smaller part of the remainder
            # displaces less) that is the SMALLEST admissible j, the one a search through 1, 2, 3, ... finds.
            # It is NOT always so (D and R can cancel: D + R/2 can be inside a bound that D + R/4 trips), and
            # then the rule above still gives one definite j, admissible, with a neighbour below it that is
            # not: every home, replay and checker computes the same one.
            old_bits_np = flat_old.contiguous().view(torch.int16).numpy()
            add_blob, add_bits, add_info = _pa.build(old_bits_np, values_np, additive)
            pub_new = torch.from_numpy(add_bits).view(torch.bfloat16).reshape(pub_old.shape)
            carried_in = (cfg.publication_residual and residual is not None
                          and bool(residual.detach().reshape(-1).any().item()))
            search = False
            _reserve = remainder_release_reserve(
                float(getattr(bounds, "max_aggregate_rms", cfg.max_aggregate_rms)),
                float(getattr(bounds, "max_cumulative_rms", cfg.max_cumulative_rms)))
            if additive_forced_shift is not None:
                search = int(additive_forced_shift) > 0
            elif carried_in and _breaches_bounds(pub_new, flat_old, cfg, bounds, rms_history, numel, _rms, _reserve):
                # also when D + R is inside every bound but would use the reserve: a version that releases
                # ANY carried remainder leaves the reserve free (else D alone, judged by the bounds below)
                search = True
            if search and carried_in:
                step_only = torch.zeros(numel, dtype=torch.float32)
                for cls_name in sorted(steps):                      # the same additions as above, in the same order
                    _st = steps[cls_name]
                    _d = getattr(_st, "D", None)
                    if _d is None:
                        _d = _st.D_exact.detach().float().reshape(-1) + _st.M.detach().float().reshape(-1) * np.float32(eta)
                    step_only.add_(_d.detach().float().reshape(-1))
                res_flat = residual.detach().float().reshape(-1)

                def _candidate(j: int):
                    part = step_only if j >= REMAINDER_SHIFT_HELD else step_only + res_flat * np.float32(2.0 ** -j)
                    blob_j, bits_j, info_j = _pa.build(old_bits_np, part.numpy(), additive)
                    return blob_j, bits_j, info_j, torch.from_numpy(bits_j).view(torch.bfloat16).reshape(pub_old.shape)

                if additive_forced_shift is not None:
                    additive_shift, chosen = int(additive_forced_shift), _candidate(int(additive_forced_shift))
                else:
                    def _admissible(cand) -> bool:
                        return not _breaches_bounds(cand[3], flat_old, cfg, bounds, rms_history, numel, _rms, _reserve)

                    chosen = _candidate(REMAINDER_SHIFT_HELD - 1)
                    if not _admissible(chosen):
                        additive_shift, chosen = REMAINDER_SHIFT_HELD, _candidate(REMAINDER_SHIFT_HELD)
                    else:
                        _lo, additive_shift = 0, REMAINDER_SHIFT_HELD - 1
                        while additive_shift - _lo > 1:
                            _mid = (_lo + additive_shift) // 2
                            _cand = _candidate(_mid)
                            if _admissible(_cand):
                                additive_shift, chosen = _mid, _cand
                            else:
                                _lo = _mid
                add_blob, add_bits, add_info, pub_new = chosen
        elif grid is None:
            pub_new = (flat_old.to(torch.float32) + values).to(torch.bfloat16).reshape(pub_old.shape)
        else:
            # the same one IEEE add; the choice of the published value is integer arithmetic on bit patterns
            target = (flat_old.to(torch.float32) + values).numpy()
            new_bits = _pg.grid_publish(target, flat_old.contiguous().view(torch.int16).numpy(), grid,
                                        key_spans=[(int(off), int(n)) for _k, off, n, _s, _c in rows])
            pub_new = torch.from_numpy(new_bits).view(torch.bfloat16).reshape(pub_old.shape)
    else:
        try:
            blob = wire.encode_result(result)
        except wire.CsrdaWireError as exc:
            return _noop(pub_old, views, stats, f"encode:{exc}")

        # shadow install FIRST; every bound is judged on the realized bf16 step
        idx, vals = decode_blob(blob)
        deq = torch.zeros(numel, dtype=torch.float32)
        deq.index_copy_(0, idx, vals)
        requant = (values - deq).abs()
        pub_new = install_decoded(flat_old, idx, vals).reshape(pub_old.shape)
    new_fp32 = pub_new.detach().reshape(-1).float()
    if not bool(torch.isfinite(new_fp32).all().item()):
        return _noop(pub_old, views, stats, "nonfinite")
    disp = new_fp32 - flat_old.float()
    rms = _rms(disp)
    max_abs = float(disp.abs().max().item()) if numel else 0.0
    keep = max(0, int(cfg.cumulative_window) - 1)
    history = [float(x) for x in rms_history][-keep:] if keep else []
    cumulative = float(sum(history)) + rms
    zero_update = not bool(disp.any().item())
    stats.update({
        "version": float(version), "bytes": float(len(blob)), "touched": float(numel),
        "support_nnz": float(int(support.sum().item())), "carried": float(int(idx.numel())),
        "dense": 1.0 if int(idx.numel()) == numel else 0.0, "rms": rms, "max_abs": max_abs,
        "cumulative_rms": cumulative, "deq_rms": _rms(deq),
        "deq_max_abs": float(deq.abs().max().item()) if numel else 0.0,
        "D_exact_norm": _l2(d_exact),
        "update_norm": _l2(values),
        "requant_max_abs": float(requant.max().item()) if numel else 0.0,
        "requant_norm": _l2(requant),
        "zero_update": 1.0 if zero_update else 0.0, "cancelled": float(cancelled),
    })

    max_rms = float(getattr(bounds, "max_aggregate_rms", cfg.max_aggregate_rms))
    max_abs_bound = float(getattr(bounds, "max_aggregate_abs", cfg.max_aggregate_abs))
    max_cum = float(getattr(bounds, "max_cumulative_rms", cfg.max_cumulative_rms))
    if rms > max_rms:
        return _noop(pub_old, views, stats, "aggregate_rms_bound")
    if max_abs > max_abs_bound:
        return _noop(pub_old, views, stats, "aggregate_abs_bound")
    if cumulative > max_cum:
        return _noop(pub_old, views, stats, "cumulative_rms_bound")

    if additive is not None:
        blob = add_blob
        stats.update(additive.stats())
        stats["xadd_carried"] = float(add_info["carried"])
        stats["xadd_side"] = float(add_info["side"])
        stats["xadd_eligible"] = float(add_info["eligible"])
        if additive_shift:
            stats["xadd_remainder_shift"] = float(additive_shift)
        stats["xdelta_changed"] = float(add_info["changed"])
        if "outliers" in add_info:
            stats["xadd_outliers"] = float(add_info["outliers"])
        if "hot_blocks" in add_info:
            stats["xadd_hot_blocks"] = float(add_info["hot_blocks"])
        # the share of the intended change's energy this version publishes (fixed-order sums)
        _vv = f64_dot(values, values)
        stats["xadd_energy_share"] = (1.0 - f64_dot(values - disp, values - disp) / _vv) if _vv > 0.0 else 0.0
        stats["bytes"] = float(len(blob))
    elif direct:
        from mesh.runtime.trunk_syncer import exact_delta as _xd
        blob = _xd.encode(flat_old, pub_new)
        stats["xdelta_changed"] = float(_xd.changed_count(blob))
        stats["xdelta"] = 1.0
        stats["xdirect"] = 1.0
        if grid is not None:
            stats.update(grid.stats())
        stats["bytes"] = float(len(blob))
    elif exact_delta in ("auto", "force"):
        # Sealed exact_publication: publish what this install changes instead of 4 bits for every
        # parameter, when that is smaller ("auto"; "force" is the replay of a record that did).
        # Pub' and its digest are the ones computed above either way: only the blob differs.
        from mesh.runtime.trunk_syncer import exact_delta as _xd
        xblob = _xd.encode(flat_old, pub_new, max_bytes=(None if exact_delta == "force" else len(blob)))
        # how many parameters changed their bf16 value: recorded for every version under the key, also
        # when the standard blob is kept (it is the number that decides what a learner downloads)
        stats["xdelta_changed"] = float(int(
            (pub_new.detach().reshape(-1).view(torch.int16) != flat_old.view(torch.int16)).sum().item()))
        if xblob is not None:
            stats["hq4_bytes"] = float(len(blob))
            stats["xdelta"] = 1.0
            blob = xblob
            stats["bytes"] = float(len(blob))
    if int(zstd_level) > 0:
        # Sealed publication_zstd_level: the blob built above (standard or exact) through zstd, when
        # that is smaller. The container is what is published and content-addressed; the record
        # carries the content id of the blob inside so a replay, which does not compress, can check
        # the blob it rebuilds (zblob.py). Pub' and its digest are the ones computed above.
        from mesh.runtime.trunk_syncer import zblob as _zb
        zb = _zb.wrap(blob, int(zstd_level), library=str(zstd_library or ""))   # sealed publication_zstd_library
        if len(zb) < len(blob):
            stats["z"] = float(int(zstd_level))
            stats["z_raw_bytes"] = float(len(blob))
            stats.update(_zb.inner_cid_words(blob))
            blob = zb
            stats["bytes"] = float(len(blob))
    digest = publication_digest(pub_new, views)
    out = Publication(blob=blob, pub_new=pub_new, digest=digest, stats=stats, verdict=VERDICT_UPDATE)
    if cfg.publication_residual:
        out.residual_new = (values - disp).reshape(pub_old.shape)
        if _cap_rule is not None:
            # THE BOUND: |R| <= max(keep * |R_prev|, cap * |D|); what the scale drops is in the record
            _capped, _cap_stats = _pa_cap.cap_remainder(out.residual_new.reshape(-1).numpy(), _cap_prev_norm,
                                                        _cap_step_norm, _cap_rule)
            out.stats.update(_cap_stats)
            out.stats["xadd_step_norm"] = _cap_step_norm
            if _cap_stats["xadd_cap_scale"] != 1.0:
                out.residual_new = torch.from_numpy(_capped).reshape(pub_old.shape)
        out.stats['residual_norm'] = f64_norm(out.residual_new) if fixed_order else float(out.residual_new.double().norm())
        out.stats['residual_max_abs'] = float(out.residual_new.abs().max()) if numel else 0.
        out.stats['numerical_carry'] = 1.
    if keep_buffers:
        out.values, out.d_exact, out.displacement = values, d_exact, disp
    return out
