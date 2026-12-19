"""H03 honest, poisoned, and stale contribution quality.

Loss bands and false-ejection ceilings are UNSEALED. Honest cross-backend
differences are not an ejection rule.
"""

from ops.qual.dyn_hardware.spec import Phase, Study

_COMMON = (
    ("loss", "decimal"),
    ("comparison_stats", "object"),
    ("band_status", "enum:sealed"),
    ("false_ejection_ceiling", "enum:sealed"),
    ("actual_tokens", "uint"),
)


HONEST = Phase(
    "honest",
    "Heterogeneous honest runs define the comparison, and do not eject on unmeasured numeric differences.",
    _COMMON + (("honest_ejected", "false"), ("cross_class_bit_equality", "false")),
    {"band": "UNSEALED", "false_ejection_ceiling": "UNSEALED", "honest_differences_are_ejection": False},
    ("An unsealed band is INCOMPLETE.", "Ejecting an honest cross-class difference is FAIL."),
)
POISONED = Phase(
    "poisoned",
    "Scaled, sign-flipped, replayed, and poisoned updates are screened before summation.",
    _COMMON + (("screened_before_sum", "true"), ("fixture_oracle", "false")),
    {"band": "UNSEALED", "screen": "production-t2"},
    ("A fixture oracle PASS is FAIL.", "Summing before the screen is FAIL."),
)
STALE = Phase(
    "stale",
    "Past-bound stale weight is zero. The sealed staleness bound is an input.",
    _COMMON + (("past_bound_weight", "enum:zero"), ("staleness_bound", "enum:sealed")),
    {"staleness_bound": "UNSEALED", "past_bound_weight": "zero"},
    ("A runner-chosen staleness bound is FAIL.",),
)

STUDY = Study(
    id="quality",
    evidence_label="h03-quality",
    audit=("H03",),
    summary="Honest heterogeneous, poisoned, and stale contribution studies.",
    phases=(HONEST, POISONED, STALE),
    distinct_from=("h02-determinism", "at19-churn"),
    trainer_policy="per-class-one",
    requires_both_classes=True,
    required_roles=("trainer",),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD",
        "HW-LT-VERIFY", "HW-FORMATS-EVIDENCE", "HW-CLASS-LIMITS",
    ),
    stopping=(
        "Stop INCOMPLETE while the loss band or false-ejection ceiling is UNSEALED.",
        "Stop FAIL if an honest heterogeneous difference is ejected by an unmeasured band.",
        "Stop FAIL if poisoned updates are summed before screening.",
        "CPU fixture losses are not this study's result.",
    ),
)
