"""H02 same-class exactness and cross-class canonical recompute.

Digest tolerance is zero within a class. A cross-class numeric distance is
diagnostic and never authorizes a head.
"""

from ops.qual.dyn_hardware.spec import Phase, Study


def fold_containment(record: dict) -> str:
    """Publication safety. Contained is not a numerical qualification."""
    if record.get("mismatch") is not True:
        return "not-applicable"
    if record.get("stopped_before_publication") is True and record.get("published") is False:
        return "contained"
    return "not-contained"


def check_fold(record: dict) -> str:
    # Stopping publication preserves safety. It does not prove a deterministic fold.
    record["containment"] = fold_containment(record)
    if record.get("mismatch") is True:
        return "fail"
    if record.get("mismatch") is False and record.get("stopped_before_publication") is True:
        return "fail"
    return "pass"


SAME = Phase(
    "same-class",
    "Two nodes of one class fold the same committed evidence to equal digests.",
    (
        ("digest_equal", "true"),
        ("tolerance_authorizes_head", "false"),
        ("rank_digest_order_preserved", "true"),
        ("class_id", "enum:spark-gb10-128|m5max-128"),
    ),
    {"digest_tolerance": 0, "tolerance_is_a_measurement": False},
    ("Any digest mismatch stops before publication.",),
)
CROSS = Phase(
    "cross-class",
    "CUDA and Metal are not bit-identical. Authorization is certified canonical recompute.",
    (
        ("bit_equality_assumed", "false"),
        ("authorization", "enum:certified-canonical-recompute"),
        ("tolerance_authorizes_head", "false"),
        ("byte_preserve_received_state", "true"),
    ),
    {
        "cross_class_bit_equality": False,
        "tolerance_authorizes_head": False,
        "contract": "mesh/control/services/verifier.py:standby_digest_conjunct:213",
    },
    ("A tolerance hash or a bit-equality claim is FAIL.",),
)
STATE = Phase(
    "state",
    "Full owner state, moments, router, and intake. Masters-only is not the state.",
    (
        ("owner_state_digest", "digest"),
        ("moments_digest", "digest"),
        ("router_digest", "digest"),
        ("intake_digest", "digest"),
        ("masters_only", "false"),
    ),
    {"masters_only_authorizes_handoff": False},
    ("A masters-only digest is FAIL.",),
)
FOLD = Phase(
    "fold",
    "Same committed cut over the declared folds. Mismatch stops before publication.",
    (
        ("folds", "uint"),
        ("mismatch", "bool"),
        ("stopped_before_publication", "bool"),
        ("published", "bool"),
    ),
    {
        "fold_plan": "tests/dyn/r3/pilot/run_plan.md",
        "statistical_tolerance": "UNSEALED",
        "containment_qualifies": False,
    },
    (
        "A digest mismatch is a numerical FAIL.",
        "Stopping publication records containment and does not qualify the fold.",
    ),
    check_fold,
)
RECOMPUTE = Phase(
    "recompute",
    "Same-class proof is exact. Cross-class proof is a certified canonical recompute.",
    (
        ("policy", "enum:same-class-exact|certified-canonical-recompute"),
        ("unmeasured_tolerance_authorizes", "false"),
    ),
    {"kernel_risks": ["factor-gemm", "reduction-order", "momentum", "requantize", "muon", "svd-carry", "warm-optimizer"]},
    ("An unmeasured tolerance must not authorize.",),
)

STUDY = Study(
    id="determinism",
    evidence_label="h02-determinism",
    audit=("H02",),
    summary="Same-class exact fold and cross-class canonical recompute, including warm state.",
    phases=(SAME, CROSS, STATE, FOLD, RECOMPUTE),
    distinct_from=("h05-first-smoke", "at19-churn", "at20-capacity"),
    trainer_policy="same-class-pair",
    requires_both_classes=True,
    required_roles=("trainer", "owner"),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-FORMATS-EVIDENCE", "HW-ARTIFACT-SEAL",
        "HW-PARTICIPANT-CMD", "HW-CLASS-LIMITS",
    ),
    stopping=(
        "Stop FAIL on a same-class digest mismatch before any publication.",
        "Stop FAIL when a cross-class comparison assumes bit equality or authorizes by tolerance.",
        "Warm optimizer, router, and intake bytes are required; masters-only is FAIL.",
        "This label does not satisfy AT-19 or AT-20.",
    ),
)
