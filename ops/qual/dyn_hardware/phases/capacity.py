"""H06 larger mixed-fleet capacity and stage seal. Distinct from AT-20 and the smoke."""

from ops.qual.dyn_hardware.spec import Phase, Study

_COMMON = (
    ("actual_tokens", "uint"),
    ("tokens_per_s", "uint"),
    ("loss", "decimal"),
    ("comparison_stats", "object"),
    ("trainer_nodes", "uint"),
    ("sealed_min_trainers", "uint"),
    ("evidence_label", "enum:h06-mixed-capacity"),
)


MIXED = Phase(
    "mixed-capacity",
    "Both production classes carry the full replica under a signed node count.",
    _COMMON + (("both_classes", "true"), ("smoke_relabel", "false")),
    {"node_count_seal": "UNSEALED", "historical_pro_wording": "superseded"},
    ("A three-node result cannot use this label.", "An unsealed minimum is INCOMPLETE."),
)
FAILURE = Phase(
    "failure-load",
    "Owner capacity under the declared failure load, from the sealed class row.",
    _COMMON + (("failure_load", "enum:sealed"), ("owner_eligibility_defaulted", "false")),
    {"failure_load": "UNSEALED", "owner_eligibility_default": False},
    ("A default owner-eligible row is FAIL.",),
)
STAGE = Phase(
    "stage-seal",
    "Stage 2/3 capacity seal scope is a signed artifact, not the AT-20 label.",
    _COMMON + (("stage_scope", "enum:sealed"), ("at20_label", "false")),
    {"stage_scope": "UNSEALED", "distinct_from": "at20-capacity"},
    ("Reusing at20-capacity evidence as this seal is FAIL.",),
)

STUDY = Study(
    id="capacity",
    evidence_label="h06-mixed-capacity",
    audit=("H06",),
    summary="Larger mixed two-class capacity and stage seal, parameterized and distinct from AT-20.",
    phases=(MIXED, FAILURE, STAGE),
    distinct_from=("h05-first-smoke", "at19-churn", "at20-capacity"),
    trainer_policy="larger-than-smoke",
    requires_both_classes=True,
    required_roles=("trainer", "owner", "relay", "voter"),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-CLASS-LIMITS", "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD", "HW-FORMATS-EVIDENCE",
    ),
    stopping=(
        "Trainer count must be greater than the three-node smoke and at least the signed minimum.",
        "The signed minimum is UNSEALED in this wave.",
        "This label does not satisfy at20-capacity or h05-first-smoke.",
        "Old eight-node PRO capacity wording does not apply.",
    ),
)
