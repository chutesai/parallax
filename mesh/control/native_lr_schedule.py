"""Signed RunObject learning-rate schedule policy.

Replaces hardcoded token-ladder constants with authenticated RunObject data
(warm-up length, ladder boundaries, rung LRs, and peak LR per parameter group),
validated at ceremony finalize and enforced by NativeSchedule.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

_REQUIRED_KEYS = frozenset({"v", "warmup_tokens", "ladder_boundaries", "rung_lrs", "group_peak_lrs"})
_ANNEAL_KEYS = frozenset({"anneal_shape", "anneal_start_tokens", "anneal_end_tokens", "anneal_min_ratio"})
_OPTIONAL_KEYS = frozenset({"join_ramp_steps"}) | _ANNEAL_KEYS
_ALL_KEYS = _REQUIRED_KEYS | _OPTIONAL_KEYS
_VALID_ANNEAL_SHAPES = frozenset({"1-sqrt", "linear", "cosine"})
_UINT64_MAX = (1 << 64) - 1

# Fine-3 production LR plan:
#   - Stage shares 60/30/7/3 and multipliers:
#       reports/next_model/DATA_MIX_PLAN.md:22-32, 614-623
#       reports/next_model/FINE3_PLAN_2026-10-16.md:191
#       reports/next_model/FINE3_CHANGES_LEDGER.md:136-138, 143 (OP-1, OP-2, OP-3, OP-8)
#     * S1  [0.00T, 0.60T): linear warmup then 1.0x peak
#     * S2  [0.60T, 0.90T): step x0.7 (0.70x peak)
#     * S3a [0.90T, 0.97T): step x0.7 (0.49x peak), then 1-sqrt decay toward floor (0.07x)
#                           across the 10% terminal decay window [0.90T, 1.00T]
#                           (reaches 0.07 + 0.42 * (1 - sqrt(0.7)) ~= 0.1386x at 0.97T)
#     * S3b [0.97T, 1.00T]: step x0.7 (~0.14 -> ~0.10x peak; OP-3 default), then remaining
#                           1-sqrt decay rescaled to end at floor (0.07x, plan range 0.05-0.1) at T
#   - Peak LR (OWNER DECISION OP-16):
#       reports/next_model/FINE3_PLAN_2026-10-16.md:332, 341, 409
#       reports/next_model/FINE3_CHANGES_LEDGER.md:354
#     The plan leaves peak LR open ("to be derived from the lambda schedule at the new active size;
#     4e-4 only with a stated reason"). Default here keeps today's sealed value (6e-4) until the
#     owner sets a derived peak LR in the explicit production schedule file.
FINE3_PEAK_LR = 6e-4
FINE3_STAGE_FRACTIONS: tuple[float, ...] = (0.60, 0.90, 0.97)
FINE3_STAGE_SHARES: dict[str, float] = {
    "S1": 0.60,
    "S2": 0.30,
    "S3a": 0.07,
    "S3b": 0.03,
}
FINE3_STAGE_MULTIPLIERS: tuple[float, ...] = (1.0, 0.7, 0.49)
FINE3_S3B_STEP_FACTOR = 0.7
FINE3_DEFAULT_MIN_RATIO = 0.07
FINE3_DEFAULT_RUN_DAYS = 28.0
FINE3_DEFAULT_WARMUP_HOURS = 12.0
FINE3_WSD_1SQRT_SPEC = "fine3_wsd_1sqrt_v1"

# Legacy 900B lambda placeholder marks (must never be used for a 2-Spark production start).
LEGACY_UNSCALED_WARMUP_TOKENS = 19_660_800_000
LEGACY_UNSCALED_BOUNDARIES: tuple[int, ...] = (400_000_000_000, 700_000_000_000)


def format_lr_decimal(value: float) -> str:
    """Format a positive LR float as a canonical non-scientific decimal string."""
    val = float(value)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise _reject(f"LR value must be finite in (0, 1], got {value!r}")
    text = f"{val:.12f}".rstrip("0").rstrip(".")
    return text or "0"


def schedule_digest(cfg: dict) -> str:
    """Return the canonical SHA-256 hex digest of a validated ``native_lr_schedule`` policy map."""
    validated = validate_config(cfg)
    return hashlib.sha256(cbor.encode(validated)).hexdigest()


def build_fine3_production_schedule(
    *,
    measured_fleet_tok_s: float,
    run_days: float = FINE3_DEFAULT_RUN_DAYS,
    warmup_hours: float = FINE3_DEFAULT_WARMUP_HOURS,
    peak_lr: float = FINE3_PEAK_LR,
    min_ratio: float = FINE3_DEFAULT_MIN_RATIO,
    s3b_step_factor: float = FINE3_S3B_STEP_FACTOR,
    group_peak_lrs: dict[str, float | str] | None = None,
    join_ramp_steps: int = 0,
    total_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a signed-ready fine-3 production LR schedule from measured fleet tokens/sec.

    Implements the fine-3 plan token-keyed stage ladder with 1-sqrt terminal anneal
    (reports/next_model/DATA_MIX_PLAN.md:22-32, 614-623; FINE3_CHANGES_LEDGER.md:136-138):
      - Warm-up: ``measured_fleet_tok_s * warmup_hours * 3600``
      - S1  0..60%T:   1.0x peak
      - S2  60..90%T:  step to 0.7x peak
      - S3a 90..97%T:  step to 0.49x peak, then 1-sqrt decay toward ``min_ratio`` over [0.90T, 1.00T]
      - S3b 97..100%T: step x``s3b_step_factor`` (default 0.7), then remaining 1-sqrt decay rescaled
                       to finish at ``min_ratio`` (default 0.07) at T.

    Peak LR defaults to today's value (6e-4) because OP-16 leaves fine-3 peak LR as an open owner
    decision (FINE3_PLAN_2026-10-16.md:332,341,409; FINE3_CHANGES_LEDGER.md:354).
    """
    tok_s = float(measured_fleet_tok_s)
    days = float(run_days)
    w_hours = float(warmup_hours)
    peak = float(peak_lr)
    floor_ratio = float(min_ratio)
    s3b_factor = float(s3b_step_factor)
    if not math.isfinite(tok_s) or tok_s <= 0.0:
        raise _reject(f"measured_fleet_tok_s must be finite > 0, got {measured_fleet_tok_s!r}")
    if not math.isfinite(days) or days <= 0.0:
        raise _reject(f"run_days must be finite > 0, got {run_days!r}")
    if not math.isfinite(w_hours) or w_hours <= 0.0:
        raise _reject(f"warmup_hours must be finite > 0, got {warmup_hours!r}")
    if not math.isfinite(peak) or not (0.0 < peak <= 1.0):
        raise _reject(f"peak_lr must be finite in (0, 1], got {peak_lr!r}")
    if not math.isfinite(floor_ratio) or not (0.0 < floor_ratio < 0.49):
        raise _reject(f"min_ratio must be finite in (0, 0.49), got {min_ratio!r}")
    if not math.isfinite(s3b_factor) or not (0.0 < s3b_factor <= 1.0):
        raise _reject(f"s3b_step_factor must be finite in (0, 1], got {s3b_step_factor!r}")

    if total_tokens is not None:
        resolved_total_tokens = int(total_tokens)
        if resolved_total_tokens < 100:
            raise _reject(f"total_tokens must be >= 100, got {total_tokens!r}")
    else:
        resolved_total_tokens = max(100, int(round(tok_s * days * 86400.0)))
    total_tokens = resolved_total_tokens
    warmup_tokens = max(1, int(round(tok_s * w_hours * 3600.0)))
    boundaries = [int(round(total_tokens * frac)) for frac in FINE3_STAGE_FRACTIONS]
    s2_tok, s3a_tok, s3b_tok = boundaries
    if warmup_tokens >= s2_tok:
        raise _reject(
            f"warmup_tokens ({warmup_tokens}) must be < S2 boundary ({s2_tok}); "
            f"reduce warmup_hours ({w_hours}) or increase run_days ({days})"
        )
    if not (s2_tok < s3a_tok < s3b_tok < total_tokens):
        raise _reject(
            f"total_tokens ({total_tokens}) too small to keep distinct fine-3 stage boundaries {boundaries}"
        )
    # Exact S3a level at S3b boundary under 1-sqrt over [s3a, total_tokens], then x s3b_step_factor.
    p_split = (s3b_tok - s3a_tok) / float(total_tokens - s3a_tok)
    s3a_at_split = floor_ratio + (0.49 - floor_ratio) * (1.0 - math.sqrt(p_split))
    s3b_entry_mult = max(floor_ratio, s3b_factor * s3a_at_split)
    rung_mults = (*FINE3_STAGE_MULTIPLIERS, s3b_entry_mult)
    rung_lrs = [format_lr_decimal(peak * mult) for mult in rung_mults]
    if group_peak_lrs is None:
        groups = {"base": format_lr_decimal(peak)}
    else:
        groups = {
            str(k): (v if isinstance(v, str) else format_lr_decimal(float(v)))
            for k, v in group_peak_lrs.items()
        }
    cfg = {
        "v": 1,
        "warmup_tokens": warmup_tokens,
        "ladder_boundaries": boundaries,
        "rung_lrs": rung_lrs,
        "group_peak_lrs": groups,
        "join_ramp_steps": int(join_ramp_steps),
        "anneal_shape": "1-sqrt",
        "anneal_start_tokens": s3a_tok,
        "anneal_end_tokens": total_tokens,
        "anneal_min_ratio": format_lr_decimal(floor_ratio),
    }
    return validate_config(cfg)


def eval_schedule(cfg: dict, global_tokens: int, *, live_multiplier: float = 1.0) -> float:
    """Reference evaluator matching NativeSchedule / main_schedule._token_schedule_decay_mult."""
    params = to_runtime_params(cfg)
    tokens = max(0, int(global_tokens))
    peak = float(params["peak_lr"])
    live = float(live_multiplier)
    warmup = float(params["warmup_tokens"])
    anneal_shape = params["anneal_shape"]
    if not anneal_shape:
        rung = 1.0
        for threshold, ratio in params["stepdowns"]:
            if tokens >= threshold:
                rung = ratio
        warmup_frac = min(1.0, tokens / warmup)
        return peak * live * float(rung) * float(warmup_frac)

    if tokens < params["warmup_tokens"]:
        return peak * live * (tokens / warmup)

    anneal_start = int(params["anneal_start_tokens"])
    anneal_end = int(params["anneal_end_tokens"])
    floor = float(params["anneal_min_ratio"])

    if tokens < anneal_start:
        rung = 1.0
        for threshold, ratio in params["stepdowns"]:
            if threshold <= tokens and threshold < anneal_start:
                rung = ratio
        return peak * live * float(rung)

    if tokens >= anneal_end:
        mult = min(live * floor, floor) if live != 1.0 else floor
        return peak * mult

    span = float(anneal_end - anneal_start)
    progress = min(1.0, max(0.0, (tokens - anneal_start) / span))
    seg_t = anneal_start
    seg_r = 1.0
    for threshold, ratio in params["stepdowns"]:
        if threshold <= tokens:
            seg_r = ratio
            if threshold >= anneal_start:
                seg_t = threshold
    p_seg = (seg_t - anneal_start) / span
    if anneal_shape == "linear":
        rem = (1.0 - progress) / max(1e-12, 1.0 - p_seg)
    elif anneal_shape == "cosine":
        rem = (0.5 * (1.0 + math.cos(math.pi * progress))) / max(1e-12, 0.5 * (1.0 + math.cos(math.pi * p_seg)))
    else:  # "1-sqrt"
        rem = (1.0 - math.sqrt(progress)) / max(1e-12, 1.0 - math.sqrt(p_seg))
    scaled = live * seg_r
    mult = min(scaled, floor + (max(scaled, floor) - floor) * rem)
    return peak * mult


def is_unscaled_lambda_placeholder(cfg: dict | None) -> bool:
    """Return True if ``cfg`` is missing or matches the unscaled 900B lambda placeholder."""
    if not isinstance(cfg, dict):
        return True
    return (
        cfg.get("warmup_tokens") == LEGACY_UNSCALED_WARMUP_TOKENS
        and tuple(cfg.get("ladder_boundaries") or ()) == LEGACY_UNSCALED_BOUNDARIES
    )


def is_fine3_production_schedule(cfg: dict | None, *, rel_tol: float = 0.02) -> bool:
    """Return True iff ``cfg`` is a valid signed fine-3 production WSD + 1-sqrt schedule."""
    if not isinstance(cfg, dict) or is_unscaled_lambda_placeholder(cfg):
        return False
    try:
        params = to_runtime_params(cfg)
    except DynError:
        return False
    if params["anneal_shape"] != "1-sqrt":
        return False
    boundaries = params["ladder_boundaries"]
    rungs = params["rung_lrs"]
    if len(boundaries) != len(FINE3_STAGE_FRACTIONS) or len(rungs) != len(FINE3_STAGE_FRACTIONS) + 1:
        return False
    peak = params["peak_lr"]
    if peak <= 0.0:
        return False
    s2, s3a, s3b = (float(b) for b in boundaries)
    total = float(params["anneal_end_tokens"])
    if total <= s3b or int(params["anneal_start_tokens"]) != int(boundaries[1]):
        return False
    if abs((s2 / total) - 0.60) > rel_tol or abs((s3a / total) - 0.90) > rel_tol or abs((s3b / total) - 0.97) > rel_tol:
        return False
    ratios = [r / peak for r in rungs]
    for idx, expected in enumerate(FINE3_STAGE_MULTIPLIERS):
        if abs(ratios[idx] - expected) > rel_tol * expected:
            return False
    floor_ratio = float(params["anneal_min_ratio"])
    if not (0.04 <= floor_ratio <= 0.12):
        return False
    p_split = (s3b - s3a) / (total - s3a)
    s3a_at_split = floor_ratio + (ratios[2] - floor_ratio) * (1.0 - math.sqrt(p_split))
    # Allow OP-3 default (x0.7 step at S3b) or D4 owner-granted exception (no step, x1.0).
    exp_default = max(floor_ratio, FINE3_S3B_STEP_FACTOR * s3a_at_split)
    exp_nostep = max(floor_ratio, s3a_at_split)
    if (
        abs(ratios[3] - exp_default) > rel_tol * exp_default
        and abs(ratios[3] - exp_nostep) > rel_tol * exp_nostep
    ):
        return False
    return True


def _reject(msg: str) -> DynError:
    return DynError(D.REFUSED_POLICY, msg)


def _parse_pos_decimal(value: Any, name: str, *, max_lr: float = 1.0) -> float:
    if type(value) is not str or not value or len(value) > 32:
        raise _reject(f"native_lr_schedule.{name} must be a non-empty decimal string")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise _reject(f"native_lr_schedule.{name} is not a valid decimal string") from exc
    if not math.isfinite(parsed) or not (0.0 < parsed <= max_lr):
        raise _reject(f"native_lr_schedule.{name} must be in (0, {max_lr}]")
    return parsed


def strip_template_comments(block: dict) -> dict:
    """Return a copy of a JSON template LR schedule block with ``_``-prefixed comment keys removed."""
    if type(block) is not dict:
        raise _reject("native_lr_schedule template block must be a mapping")
    return {k: v for k, v in block.items() if not (isinstance(k, str) and k.startswith("_"))}


def validate_config(cfg: dict) -> dict:
    """Validate a standalone ``native_lr_schedule`` policy map."""
    if type(cfg) is not dict:
        raise _reject("native_lr_schedule must be a mapping")
    unknown = set(cfg) - _ALL_KEYS
    if unknown:
        raise _reject(f"unknown native_lr_schedule fields: {sorted(unknown)}")
    missing = _REQUIRED_KEYS - set(cfg)
    if missing:
        raise _reject(f"missing native_lr_schedule fields: {sorted(missing)}")
    if type(cfg["v"]) is not int or cfg["v"] != 1:
        raise _reject("native_lr_schedule.v must be 1")

    warmup = cfg["warmup_tokens"]
    if type(warmup) is not int or not (1 <= warmup <= _UINT64_MAX):
        raise _reject("native_lr_schedule.warmup_tokens must be a positive uint64")

    boundaries = cfg["ladder_boundaries"]
    if type(boundaries) is not list or len(boundaries) > 16:
        raise _reject("native_lr_schedule.ladder_boundaries must be a list of <= 16 uint64 marks")
    prev = warmup
    for idx, mark in enumerate(boundaries):
        if type(mark) is not int or not (1 <= mark <= _UINT64_MAX):
            raise _reject(f"native_lr_schedule.ladder_boundaries[{idx}] must be a positive uint64")
        if mark <= prev:
            raise _reject(
                "native_lr_schedule.ladder_boundaries must be strictly increasing and > warmup_tokens"
            )
        prev = mark

    rungs = cfg["rung_lrs"]
    if type(rungs) is not list or len(rungs) != len(boundaries) + 1:
        raise _reject("native_lr_schedule.rung_lrs must have len(ladder_boundaries) + 1 entries")
    parsed_rungs = [_parse_pos_decimal(val, f"rung_lrs[{idx}]") for idx, val in enumerate(rungs)]
    for a, b in zip(parsed_rungs, parsed_rungs[1:]):
        if b > a:
            raise _reject("native_lr_schedule.rung_lrs must be non-increasing")

    groups = cfg["group_peak_lrs"]
    if type(groups) is not dict or not groups or len(groups) > 32:
        raise _reject("native_lr_schedule.group_peak_lrs must be a non-empty map of <= 32 groups")
    for gname, glr in groups.items():
        if type(gname) is not str or not gname.strip() or len(gname) > 64:
            raise _reject("native_lr_schedule.group_peak_lrs keys must be non-empty strings")
        _parse_pos_decimal(glr, f"group_peak_lrs[{gname!r}]")

    if "join_ramp_steps" in cfg:
        jrs = cfg["join_ramp_steps"]
        if type(jrs) is not int or not (0 <= jrs <= 100_000):
            raise _reject("native_lr_schedule.join_ramp_steps must be an int in 0..100000")

    present_anneal = _ANNEAL_KEYS & set(cfg)
    if present_anneal:
        if present_anneal != _ANNEAL_KEYS:
            raise _reject(
                f"native_lr_schedule anneal fields must all be present together: missing {sorted(_ANNEAL_KEYS - present_anneal)}"
            )
        ashape = cfg["anneal_shape"]
        if type(ashape) is not str or ashape not in _VALID_ANNEAL_SHAPES:
            raise _reject(f"native_lr_schedule.anneal_shape must be one of {sorted(_VALID_ANNEAL_SHAPES)}")
        astart = cfg["anneal_start_tokens"]
        aend = cfg["anneal_end_tokens"]
        if type(astart) is not int or not (warmup < astart <= _UINT64_MAX):
            raise _reject("native_lr_schedule.anneal_start_tokens must be a uint64 > warmup_tokens")
        if type(aend) is not int or not (astart < aend <= _UINT64_MAX):
            raise _reject("native_lr_schedule.anneal_end_tokens must be a uint64 > anneal_start_tokens")
        if boundaries and aend <= boundaries[-1]:
            raise _reject("native_lr_schedule.anneal_end_tokens must be > last ladder_boundary")
        amin = _parse_pos_decimal(cfg["anneal_min_ratio"], "anneal_min_ratio")
        last_ratio = parsed_rungs[-1] / parsed_rungs[0]
        if amin > last_ratio + 1e-12:
            raise _reject("native_lr_schedule.anneal_min_ratio must be <= final rung ratio")

    return cfg


def validate(run: dict) -> dict:
    """Validate ``run['native_lr_schedule']`` on an authenticated RunObject or PolicyCopy."""
    if not isinstance(run, dict):
        raise _reject("run object must be a mapping")
    if "native_lr_schedule" not in run:
        raise _reject("native_lr_schedule missing from run object")
    return validate_config(run["native_lr_schedule"])


def optional(run: dict) -> dict | None:
    """Validate ``run['native_lr_schedule']`` when present, returning None if absent."""
    if not isinstance(run, dict) or "native_lr_schedule" not in run or run["native_lr_schedule"] is None:
        return None
    return validate_config(run["native_lr_schedule"])


def to_runtime_params(cfg: dict) -> dict[str, Any]:
    """Convert a validated ``native_lr_schedule`` policy map into runtime float/tuple parameters."""
    validated = validate_config(cfg)
    rung_vals = tuple(float(v) for v in validated["rung_lrs"])
    peak_lr = rung_vals[0]
    warmup_tokens = int(validated["warmup_tokens"])
    boundaries = tuple(int(m) for m in validated["ladder_boundaries"])
    stepdowns = tuple(zip(boundaries, (r / peak_lr for r in rung_vals[1:])))
    group_peak_lrs = {str(k): float(v) for k, v in validated["group_peak_lrs"].items()}
    multipliers = {k: v / peak_lr for k, v in group_peak_lrs.items()}
    anneal_shape = str(validated["anneal_shape"]) if "anneal_shape" in validated else ""
    anneal_start_tokens = int(validated.get("anneal_start_tokens", 0))
    anneal_end_tokens = int(validated.get("anneal_end_tokens", 0))
    anneal_min_ratio = float(validated["anneal_min_ratio"]) if "anneal_min_ratio" in validated else 0.0
    return {
        "peak_lr": peak_lr,
        "warmup_tokens": warmup_tokens,
        "ladder_boundaries": boundaries,
        "rung_lrs": rung_vals,
        "stepdowns": stepdowns,
        "group_peak_lrs": group_peak_lrs,
        "multipliers": multipliers,
        "join_ramp_steps": int(validated.get("join_ramp_steps", 0)),
        "marks": (warmup_tokens, *boundaries),
        "anneal_shape": anneal_shape,
        "anneal_start_tokens": anneal_start_tokens,
        "anneal_end_tokens": anneal_end_tokens,
        "anneal_min_ratio": anneal_min_ratio,
    }


def extract_from_template(template: dict) -> dict | None:
    """Extract and validate ``native_lr_schedule`` or ``production_lr_schedule`` from a shape template."""
    raw = template.get("native_lr_schedule")
    if raw is None:
        raw = template.get("production_lr_schedule")
    if raw is None:
        return None
    return validate_config(strip_template_comments(raw))
