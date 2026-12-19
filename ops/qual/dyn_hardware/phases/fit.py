"""H01 fit: residency, UMA, reserve, accumulation, and throughput.

Measured bytes and rates are evidence inputs. This module does not estimate them.
"""

from ops.qual.dyn_hardware.evidence import value_ok
from ops.qual.dyn_hardware.spec import Phase, Study

_UMA = ("os", "workspace", "staging", "replica", "learner", "owner", "reserve")


def check_uma(record: dict) -> str:
    components = record.get("components")
    if not isinstance(components, dict) or set(components) != set(_UMA):
        return "fail" if record.get("verdict") == "pass" else "incomplete"
    if any(not value_ok("bytes", components[key]) for key in _UMA):
        return "fail"
    if record.get("counted_once") is not True or record.get("summed_host_and_device") is not False:
        return "fail"
    if sum(components.values()) != record.get("peak_shared_bytes"):
        return "fail"
    return "pass"


def check_eligibility(record: dict) -> str:
    if record.get("owner_eligibility_defaulted") is not False:
        return "fail"
    if record.get("owner_eligibility") is True and record.get("owner_eligibility_source") != "sealed-capability":
        return "fail"
    return "pass"


RESIDENCY = Phase(
    "residency",
    "Full-replica footprint on one accelerator, shared memory counted once.",
    (
        ("peak_shared_bytes", "bytes"),
        ("replica_bytes", "bytes"),
        ("learner_bytes", "bytes"),
        ("owner_bytes", "bytes"),
        ("workspace_bytes", "bytes"),
        ("full_replica", "true"),
        ("owner_eligibility_defaulted", "false"),
    ),
    {"owner_eligibility_default": False, "numeric_seal": "UNSEALED"},
    ("A missing peak measurement is INCOMPLETE.", "full_replica false is FAIL."),
    check_eligibility,
)
UMA = Phase(
    "uma",
    "OS, workspace, staging, replica, learner, owner, and reserve are one physical pool.",
    (
        ("peak_shared_bytes", "bytes"),
        ("counted_once", "true"),
        ("summed_host_and_device", "false"),
        ("components", "object"),
    ),
    {"host_plus_device_sum_authorizes_fit": False, "numeric_seal": "UNSEALED"},
    ("Summing host RAM and VRAM is FAIL.", "Component sum must equal the measured peak."),
    check_uma,
)
RESERVE = Phase(
    "reserve",
    "Safety reserve is a sealed measurement, not a default fraction.",
    (("reserve_bytes", "bytes"), ("reserve_source", "enum:sealed-measurement")),
    {"reserve_bytes": "UNSEALED", "default_fraction": None},
    ("An unsealed reserve is INCOMPLETE.",),
)
ACCUMULATION = Phase(
    "accumulation",
    "Accumulation comes from the sealed class policy.",
    (
        ("accumulation", "uint"),
        ("accumulation_source", "enum:sealed-class-policy"),
        ("actual_tokens", "uint"),
    ),
    {"accumulation": "UNSEALED", "default_accumulation": None},
    ("A runner-chosen accumulation is FAIL.",),
)
THROUGHPUT = Phase(
    "throughput",
    "Sustained tokens are the run's actual count and measured rate.",
    (("actual_tokens", "uint"), ("tokens_per_s", "uint")),
    {"tokens_per_s": "UNSEALED", "rate_floor": "UNSEALED"},
    ("A missing rate is INCOMPLETE and is not a class floor.",),
)

STUDY = Study(
    id="fit",
    evidence_label="h01-fit",
    audit=("H01",),
    summary="Per-class full-shape residency, UMA, reserve, accumulation, and throughput.",
    phases=(RESIDENCY, UMA, RESERVE, ACCUMULATION, THROUGHPUT),
    distinct_from=("h05-first-smoke", "at19-churn", "at20-capacity", "h06-mixed-capacity"),
    trainer_policy="per-class-one",
    requires_both_classes=False,
    required_roles=("trainer",),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-CLASS-LIMITS", "HW-FORMATS-EVIDENCE", "HW-ARTIFACT-SEAL", "HW-PARTICIPANT-CMD",
        "HW-LR-ACCUM",
    ),
    stopping=(
        "Stop INCOMPLETE when any measured byte, rate, token, or accumulation field is UNSEALED.",
        "Stop FAIL when UMA is summed as host RAM plus device memory.",
        "Owner eligibility stays false unless a sealed capability artifact says otherwise.",
        "A fit plan is not an H05, AT-19, AT-20, or H06 result.",
    ),
)
