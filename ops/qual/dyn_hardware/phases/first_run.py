"""H05 first run: two Sparks plus one Mac, then physical drills.

The smoke label is not AT-19, AT-20, or the larger mixed-capacity seal.
"""

from ops.qual.dyn_hardware.spec import Phase, Study

_TRAIN = (
    ("actual_tokens", "uint"),
    ("loss", "decimal"),
    ("comparison_stats", "object"),
    ("stopping_cause", "nonempty"),
)


def check_composition(record: dict) -> str:
    if record.get("by_class") != {"m5max-128": 1, "spark-gb10-128": 2}:
        return "fail"
    if record.get("evidence_label") != "h05-first-smoke":
        return "fail"
    return "pass"


SMOKE = Phase(
    "smoke-train",
    "First mixed training composition fixed by the target freeze.",
    _TRAIN + (("full_replica", "true"), ("by_class", "object")),
    {
        "by_class": {"spark-gb10-128": 2, "m5max-128": 1},
        "is_numeric_hardware_seal": False,
        "qualifies_at19": False,
        "qualifies_at20": False,
        "qualifies_h06": False,
    },
    ("A different node count is a different study.", "This phase does not seal AT-19 or AT-20."),
    check_composition,
)
CHURN = Phase(
    "churn",
    "Physical join, leave, and owner kill on the smoke fleet. Not the AT-19 seal.",
    _TRAIN + (("evidence_label", "enum:h05-first-smoke"), ("at19_seal", "false")),
    {"distinct_from": "at19-churn"},
    ("Labeling this phase at19-churn is FAIL.",),
)
HANDOFF = Phase(
    "handoff",
    "Byte-preserving handoff of full state on the smoke fleet.",
    (
        ("owner_state_digest", "digest"),
        ("moments_digest", "digest"),
        ("router_digest", "digest"),
        ("intake_digest", "digest"),
        ("masters_only", "false"),
        ("byte_preserved", "true"),
    ),
    {"tolerance_authorizes_head": False},
    ("A lossy or masters-only handoff is FAIL.",),
)
RELAY = Phase(
    "relay",
    "Our relay restarts or is replaced. Third-party relays stay unused.",
    (("relay_operator", "enum:ours"), ("r5_used", "false"), ("mailbox_continued", "true")),
    {"r5_required": False, "relay_count": "UNSEALED"},
    ("Requiring R5 is FAIL.",),
)
VOTER = Phase(
    "voter",
    "A quorum voter is replaced without losing the head.",
    (("voter_replaced", "true"), ("quorum_lost", "false"), ("voter_count", "enum:sealed")),
    {"voter_count": "UNSEALED"},
    ("An unsealed voter count is INCOMPLETE.",),
)
EXPORT = Phase(
    "export",
    "Export, eval, and bench continue after the smoke handoff.",
    (("export_verified", "true"), ("bench_continued", "true")),
    {"export_command": "UNBOUND"},
    ("An unfinished export is INCOMPLETE, not PASS.",),
)

STUDY = Study(
    id="first-run",
    evidence_label="h05-first-smoke",
    audit=("H05",),
    summary="First 2-Spark+1-Mac training run and its physical churn, handoff, relay, voter, and export drills.",
    phases=(SMOKE, CHURN, HANDOFF, RELAY, VOTER, EXPORT),
    distinct_from=("at19-churn", "at20-capacity", "h06-mixed-capacity"),
    trainer_policy="first-smoke",
    requires_both_classes=True,
    required_roles=("trainer", "owner", "learner", "relay", "voter"),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD", "HW-DRAIN-CLI", "HW-FORMATS-EVIDENCE",
        "HW-STAGE1-REGISTRY",
    ),
    stopping=(
        "The trainer composition is exactly two spark-gb10-128 and one m5max-128.",
        "Relay and voter counts stay UNSEALED until signed.",
        "Success of this label is not AT-19, AT-20, or H06.",
        "R5 is unused and must not be required.",
    ),
)
