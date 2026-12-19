"""Lambda v2's sealed token LR contract; trainer uses the shared token path.

Consuming grants use the existing authority served_tokens cursor when present.
Equal T gives equal sched(T), but asynchronous grant replies are not a wall-time
barrier: clocks can still straddle a mark until the next consuming grant. With
older responses lacking served_tokens, the local allocation cursor can lag by
up to two outstanding grant windows per box. Join cuts restore the maximum real
max_seen across contributors; neither path gates the schedule on local steps.
"""
from __future__ import annotations

import math
import os

from mesh.runtime.lambda_seal import LambdaSealRefusal, lambda_seal_active

SPEC = "lambda_v2"
PEAK = 6e-4
WARMUP_END = 19_660_800_000
LADDER = (400_000_000_000, 700_000_000_000)
RUNG_VALUES = (6e-4, 3e-4, 1.5e-4)
MARKS = (WARMUP_END, *LADDER)


def mark_scale() -> float:
    """Validate launch-only scratch compression, including key presence."""
    lambda_seal_active()
    key = "MESH_LR_SCHEDULE_MARK_SCALE"
    if key not in os.environ:
        return 1.0
    if os.environ.get("MESH_PREFLIGHT_SCRATCH") != "1":
        raise LambdaSealRefusal(f"{key} requires MESH_PREFLIGHT_SCRATCH=1")
    try:
        scale = float(os.environ[key])
    except ValueError as exc:
        raise LambdaSealRefusal(f"{key} must be a finite float in (0, 1]") from exc
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise LambdaSealRefusal(f"{key} must be a finite float in (0, 1]")
    return scale


def effective_marks() -> tuple[int, ...]:
    """All marks rounded to nearest integer, ties to even (Python round).

    The float product is rounded identically for every consumer. Refuse any
    zero mark or collapsed ordering instead of repairing the schedule.
    """
    scale = mark_scale()
    marks = MARKS if scale == 1.0 else tuple(round(mark * scale) for mark in MARKS)
    if marks[0] < 1 or any(a >= b for a, b in zip(marks, marks[1:])):
        raise LambdaSealRefusal("MESH_LR_SCHEDULE_MARK_SCALE makes marks < 1 or collapses their strict ordering")
    return marks


def startup_marks_line() -> str:
    prefix = "PREFLIGHT_SCRATCH " if os.environ.get("MESH_PREFLIGHT_SCRATCH") == "1" else ""
    return (prefix + "[lambda_lr] marks=" + ",".join(map(str, effective_marks())) +
            f" scale={mark_scale()!r} scratch={int(os.environ.get('MESH_PREFLIGHT_SCRATCH') == '1')}")


def active() -> bool:
    effective_marks()  # Refuse invalid compression before schedule selection.
    raw = os.environ.get("MESH_LR_SCHEDULE_SPEC", "").strip()
    if lambda_seal_active() and raw != SPEC:
        raise LambdaSealRefusal("MESH_LAMBDA_SEAL=1 requires MESH_LR_SCHEDULE_SPEC=lambda_v2; lambda_v1 is retired")
    if raw not in ("", SPEC):
        raise LambdaSealRefusal(f"unknown MESH_LR_SCHEDULE_SPEC={raw!r}")
    return raw == SPEC


def validate_args(args) -> None:
    """Refuse conflicting flags; --warmup is explicitly neutralised by v2.

    The parser's historical min-ratio sentinel is 0.0. Explicit 0.0 is
    distinguished from an omitted flag by the startup parser.
    """
    bad = []
    if float(args.lr) != PEAK:
        bad.append("--lr must equal 6e-4")
    for key in ("lr_stepdowns", "lr_anneal_start_tokens", "lr_anneal_end_tokens"):
        if getattr(args, key, ""):
            bad.append("--" + key.replace("_", "-"))
    if (getattr(args, "lr_anneal_shape", "1-sqrt") != "1-sqrt"
            or getattr(args, "_lr_anneal_shape_explicit", False)):
        bad.append("--lr-anneal-shape")
    ratio = getattr(args, "lr_min_ratio", None)
    if ratio is not None and not (ratio == 0.0 and not getattr(args, "_lr_min_ratio_explicit", False)):
        bad.append("--lr-min-ratio must be unset")
    if getattr(args, "lr_plateau_steps", 0) or getattr(args, "lr_decay_steps", 0):
        bad.append("--lr-plateau-steps/--lr-decay-steps")
    if bad:
        raise LambdaSealRefusal("lambda_v2 conflicting LR flags: " + ", ".join(bad))


def validate_expert_multipliers(args) -> None:
    """Launch-only check; legacy/off-seal family ratios remain supported."""
    if not lambda_seal_active():
        return
    keys = ("routed_expert_lr_mult", "shared_expert_lr_mult", "muon_routed_expert_lr_mult")
    for key in keys:
        if float(getattr(args, key, 1.0)) != 1.0:
            raise LambdaSealRefusal("lambda seal requires --" + key.replace("_", "-") + "=1.0")
    # ReLoRA has separate adapter and owner family ratios (environment only).
    for key in ("MESH_FEDERATED_RELORA_LR_MULT", "MESH_FEDERATED_RELORA_OWNER_LR_MULT"):
        if float(os.environ.get(key, "1.0")) != 1.0:
            raise LambdaSealRefusal(f"lambda seal requires {key}=1.0")


def refuse_live_override(spec) -> None:
    if lambda_seal_active() and spec.get("expert_multiplier") is not None and spec["expert_multiplier"] != 1.0:
        raise LambdaSealRefusal("lambda seal refuses lr expert_multiplier other than 1.0")
    if lambda_seal_active() and any(spec.get(k) is not None for k in ("shape", "horizon_tokens", "min_ratio")):
        raise LambdaSealRefusal("lambda seal refuses lr shape/horizon_tokens/min_ratio; only the lr multiplier may change")


def sched(tokens: int) -> float:
    """Reference only: exact token thresholds, independent of local step."""
    warmup_end, first_rung, second_rung = effective_marks()
    t = max(0, int(tokens))
    if t < warmup_end:
        return PEAK * (t / warmup_end)
    if t < first_rung:
        return RUNG_VALUES[0]
    if t < second_rung:
        return RUNG_VALUES[1]
    return RUNG_VALUES[2]


def validate_echo(state, thresholds) -> None:
    """Validate the additive trainer/authority echo against B18 identity."""
    marks = effective_marks()
    if state["spec"] != SPEC or tuple(thresholds) != marks:
        raise LambdaSealRefusal("lambda_v2 LR threshold/spec mismatch")
    m = float(state["multiplier"])
    if not math.isfinite(m) or m <= 0:
        raise LambdaSealRefusal("lambda_v2 invalid live multiplier")
    sequence = state.get("controls_sequence", 0)
    if type(sequence) is not int or sequence < 0:
        raise LambdaSealRefusal("lambda_v2 invalid controls sequence")
    t = int(state["tokens"])
    pairs = state["epoch_latch"]
    if any(int(mark) not in marks or int(mark) > t or int(step) < 0 for mark, step in pairs):
        raise LambdaSealRefusal("lambda_v2 invalid fired marks")


def echo_identity(state) -> tuple:
    """Spec and versioned live control; fired marks are checked per report.

    Sequences may differ during document installation. Only equal sequences
    require equal multipliers; the authority records the highest accepted one.
    """
    return (state["spec"], state.get("controls_sequence", 0), float(state["multiplier"]))


def flag_metrics_row(row: dict) -> None:
    """Mark every scratch metrics row without changing ordinary rows."""
    if os.environ.get("MESH_PREFLIGHT_SCRATCH") == "1":
        row["preflight_scratch"] = 1.0
