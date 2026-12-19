"""Serializable study and phase records. Callables stay off the manifest."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Phase:
    id: str
    summary: str
    requires: tuple[tuple[str, str], ...]
    criteria: dict
    stopping: tuple[str, ...]
    check: Callable[[dict], str] | None = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "summary": self.summary,
            "requires": [{"field": key, "kind": kind} for key, kind in self.requires],
            "criteria": self.criteria,
            "stopping": list(self.stopping),
            "measured": "UNSEALED",
        }


@dataclass(frozen=True)
class Study:
    id: str
    evidence_label: str
    audit: tuple[str, ...]
    summary: str
    phases: tuple[Phase, ...]
    distinct_from: tuple[str, ...]
    trainer_policy: str
    requires_both_classes: bool
    required_roles: tuple[str, ...]
    adapter_ids: tuple[str, ...]
    stopping: tuple[str, ...]


# Fields a hardware PASS evidence record must carry. Values are not invented here.
EVIDENCE_SCHEMA = {
    "schema": "dyn-hardware-evidence-v1",
    "verdicts": ["PASS", "FAIL", "INCOMPLETE"],
    "phase_verdicts": ["pass", "fail", "incomplete"],
    "host_labels": ["hardware"],
    "rejected_host_labels": ["fixture", "sim", "cpu", "plan"],
    "identities": [
        "raw_tensor_id", "canonical_tensor_id", "owner_state_digest",
        "moments_digest", "router_digest", "intake_digest",
    ],
    "memory": ["peak_shared_bytes", "reserve_bytes"],
    "rates": ["tokens_per_s", "actual_tokens"],
    "comparison": ["loss", "comparison_stats"],
    "provenance": ["source_sha256", "package_sha256", "run_object_sha256", "head"],
    "per_phase": ["verdict", "stopping_cause"],
    "missing_limit": "UNSEALED",
    "owner_eligibility_default": False,
    "notes": [
        "UMA shared memory is counted once.",
        "Same-class authorization is exact state and ordered rank digests.",
        "Cross-class authorization is certified canonical recompute.",
        "A numeric tolerance never authorizes a head.",
        "Trusted ownership is an explicit policy binding.",
        "Verified untrusted ownership needs a distinct operator and ASN.",
    ],
}

NUMERICS = {
    "same_class_authorization": "exact-state-and-ordered-rank-digests",
    "cross_class_authorization": "certified-canonical-recompute",
    "cross_class_bit_equality": False,
    "tolerance_authorizes_head": False,
    "byte_preserve_received_state": True,
    "cuda_metal_agreement_measured": False,
    "contract": "mesh/control/services/verifier.py:standby_digest_conjunct:213",
    "kernel_risks": [
        "factor-gemm", "reduction-order", "momentum", "requantize",
        "muon", "svd-carry", "warm-optimizer",
    ],
    "kernel_inventory": "tests/dyn/t3/pilot/kernel_inventory.md",
    "fold_plan": "tests/dyn/r3/pilot/run_plan.md",
}

# Flags that must all be true before a study verdict may be hardware PASS.
PASS_FLAGS = (
    "mode_execute",
    "seal_verified",
    "host_eligible",
    "adapters_bound",
    "packages_bound",
    "run_object_bound",
    "source_fresh",
    "evidence_pass",
    "cleanup_ok",
    "trust_ok",
    "roles_ok",
    "label_distinct",
    "owner_eligibility_not_defaulted",
    "no_remote",
)
