"""AT-19 churn runner.

Node count is a parameter. A three-node smoke is a different evidence label
and cannot satisfy this study. Command adapters stay late-bound.
"""

from ops.qual.dyn_hardware.spec import Phase, Study

_COMMON = (
    ("actual_tokens", "uint"),
    ("loss", "decimal"),
    ("comparison_stats", "object"),
    ("stopping_cause", "nonempty"),
    ("evidence_label", "enum:at19-churn"),
    ("smoke_relabel", "false"),
)

JOIN = Phase(
    "join-mid-run",
    "A fresh node of a declared production class joins and receives blocks by handoff.",
    _COMMON + (("fresh_join", "true"), ("handoff_received", "true"), ("class_id", "enum:spark-gb10-128|m5max-128")),
    {"container_command": "UNBOUND", "historical_minimum_nodes": "superseded-by-signed-seal"},
    ("A missing handoff is FAIL.", "The h05-first-smoke label is not this phase."),
)
LEAVE = Phase(
    "graceful-leave",
    "Drain only held blocks, then leave. A timeout is not a clean leave.",
    _COMMON + (("drain_exact", "true"), ("forced_release", "false"), ("heartbeat_stopped_after_handoff", "true")),
    {"drain_command": "UNBOUND"},
    ("Forced release on timeout is FAIL.",),
)
KILL = Phase(
    "sigkill-owner",
    "SIGKILL of an owner leaves one active holder and no version regression.",
    _COMMON + (("single_holder", "true"), ("version_regression", "false"), ("evidence_applied_twice", "false")),
    {"kill_command": "local-exact-pid-on-eligible-host"},
    ("Two holders or a second application is FAIL.",),
)
RELAY = Phase(
    "relay-restart",
    "Our relay restarts and mailbox sequences continue.",
    _COMMON + (("relay_operator", "enum:ours"), ("mailbox_continued", "true"), ("r5_used", "false")),
    {"r5_required": False},
    ("A third-party relay requirement is FAIL.",),
)
LOSS = Phase(
    "loss-band",
    "Loss stays inside the sealed band. The band is not invented here.",
    _COMMON + (("band_status", "enum:sealed"), ("tolerance_authorizes_head", "false")),
    {"band": "UNSEALED"},
    ("An unsealed loss band is INCOMPLETE.",),
)

STUDY = Study(
    id="at19",
    evidence_label="at19-churn",
    audit=("AT-19",),
    summary="Parameterized mixed-class churn: join, leave, owner SIGKILL, relay restart, sealed loss band.",
    phases=(JOIN, LEAVE, KILL, RELAY, LOSS),
    distinct_from=("h05-first-smoke", "at20-capacity", "h06-mixed-capacity"),
    trainer_policy="larger-than-smoke",
    requires_both_classes=True,
    required_roles=("trainer", "owner", "learner", "relay"),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD", "HW-DRAIN-CLI", "HW-FORMATS-EVIDENCE",
        "HW-CLASS-LIMITS", "HW-AT-REGISTRY",
    ),
    stopping=(
        "Trainer count must exceed the three-node smoke and meet the signed minimum.",
        "The signed minimum and the loss band are UNSEALED.",
        "Stop FAIL on dual holders, forced release, or a second evidence application.",
        "Do not execute ssh, a container build, or a device probe from this planner.",
    ),
)

DRILL = {
    "at": "AT-19",
    "module": "ops.qual.dyn_hardware.at19",
    "evidence_label": "at19-churn",
    "registry_owner": "stage3sim",
    "registry_file": "ops/qual/dyn_drills/model.py",
    "registry_symbol": "load_drill",
    "registry_line": 28,
    "not_fixture_common": True,
    "smoke_satisfies": False,
}


def plan(job):
    from ops.qual.dyn_hardware.engine import build_study
    return build_study(STUDY, job)


def execute(job, *, execution=None, cancel=None):
    from ops.qual.dyn_hardware.engine import execute_study
    return execute_study(STUDY, job, execution=execution, cancel=cancel)
