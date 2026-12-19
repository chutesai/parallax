"""AT-20 mixed capacity runner.

The historical eight-node PRO wording is superseded. A three-node run is the
H05 smoke, not this seal. The authorized node count is an unsealed input.
"""

from ops.qual.dyn_hardware.spec import Phase, Study

_COMMON = (
    ("actual_tokens", "uint"),
    ("tokens_per_s", "uint"),
    ("loss", "decimal"),
    ("comparison_stats", "object"),
    ("peak_shared_bytes", "bytes"),
    ("reserve_bytes", "bytes"),
    ("evidence_label", "enum:at20-capacity"),
    ("smoke_relabel", "false"),
    ("trainer_nodes", "uint"),
    ("sealed_min_trainers", "uint"),
)

SUSTAINED = Phase(
    "sustained-mixed",
    "Both classes train the full replica together at the signed fleet size.",
    _COMMON + (("both_classes", "true"), ("uma_counted_once", "true")),
    {"historical_requirement": "8-node PRO 6000 superseded", "node_count_seal": "UNSEALED"},
    ("A smoke-sized or single-class run is FAIL for this label.",),
)
NORMAL = Phase(
    "owner-capacity-normal",
    "Owner capacity at normal load comes from the sealed class row.",
    _COMMON + (("load", "enum:normal"), ("owner_eligibility_defaulted", "false")),
    {"owner_eligibility_default": False, "block_cap": "UNSEALED"},
    ("A default owner-eligible cap is FAIL.",),
)
FAILURE = Phase(
    "owner-capacity-failure",
    "Owner capacity at the sealed failure load.",
    _COMMON + (("load", "enum:failure"), ("failure_load", "enum:sealed")),
    {"failure_load": "UNSEALED"},
    ("An unsealed failure load is INCOMPLETE.",),
)
GRANT = Phase(
    "grant-cap",
    "Grant token cap is the sealed class cap, alongside the measured rate.",
    _COMMON + (("grant_cap_source", "enum:sealed-class-policy"), ("rate_source", "enum:measured")),
    {"grant_cap": "UNSEALED", "tokens_per_s": "UNSEALED"},
    ("A runner-chosen grant cap is FAIL.",),
)

STUDY = Study(
    id="at20",
    evidence_label="at20-capacity",
    audit=("AT-20",),
    summary="Parameterized mixed two-class capacity. Not the three-node smoke and not the old PRO wording.",
    phases=(SUSTAINED, NORMAL, FAILURE, GRANT),
    distinct_from=("h05-first-smoke", "at19-churn", "h06-mixed-capacity"),
    trainer_policy="larger-than-smoke",
    requires_both_classes=True,
    required_roles=("trainer", "owner"),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-CLASS-LIMITS", "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD", "HW-FORMATS-EVIDENCE",
        "HW-LR-ACCUM", "HW-AT-REGISTRY",
    ),
    stopping=(
        "Trainer count must exceed the three-node smoke and meet the signed minimum.",
        "Rates, reserve, grant cap, and failure load stay UNSEALED until measured and signed.",
        "This label does not satisfy h06-mixed-capacity.",
        "Do not treat a plan-only manifest as capacity evidence.",
    ),
)

DRILL = {
    "at": "AT-20",
    "module": "ops.qual.dyn_hardware.at20",
    "evidence_label": "at20-capacity",
    "registry_owner": "stage3sim",
    "registry_file": "ops/qual/dyn_drills/model.py",
    "registry_symbol": "load_drill",
    "registry_line": 28,
    "not_fixture_common": True,
    "smoke_satisfies": False,
    "supersedes": "8-node PRO 6000",
}


def plan(job):
    from ops.qual.dyn_hardware.engine import build_study
    return build_study(STUDY, job)


def execute(job, *, execution=None, cancel=None):
    from ops.qual.dyn_hardware.engine import execute_study
    return execute_study(STUDY, job, execution=execution, cancel=cancel)
