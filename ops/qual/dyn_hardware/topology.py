"""Participant topology. Trust is never inferred from relays or class names."""

from ops.qual.dyn_hardware.errors import PlanRejection
from ops.qual.dyn_hardware.shape import (
    CLASS_BACKEND,
    PRODUCTION_CLASSES,
    SMOKE_COMPOSITION,
    SMOKE_TRAINERS,
)
from ops.qual.dyn_hardware.spec import NUMERICS


def _split(count: int, classes: tuple[str, ...]) -> dict:
    base, extra = divmod(count, len(classes))
    return {
        name: base + (1 if index < extra else 0)
        for index, name in enumerate(classes)
    }


def trainer_topology(study, classes: tuple[str, ...], nodes: int | None) -> dict:
    """Node counts are parameters. Owner eligibility stays false."""
    if study.requires_both_classes and classes != PRODUCTION_CLASSES:
        raise PlanRejection("malformed", f"{study.id} requires both production classes")
    common = {
        "rank_count": 1,
        "accelerator_count": 1,
        "owner_eligible": False,
        "owner_eligibility_source": "UNSEALED",
        "owner_eligibility_default": False,
        "backend_by_class": {name: CLASS_BACKEND[name] for name in classes},
        "relays": {
            "operator": "ours",
            "count": "UNSEALED",
            "third_party_r5": "unused",
            "r5_required": False,
        },
        "voters": {"count": "UNSEALED"},
        "numerics": NUMERICS,
    }
    if study.trainer_policy == "first-smoke":
        composition = {name: count for name, count in SMOKE_COMPOSITION}
        return dict(common, policy="first-smoke", trainer_nodes=SMOKE_TRAINERS,
                    by_class=composition, node_count_seal="UNSEALED",
                    is_numeric_hardware_seal=False,
                    qualifies_at19=False, qualifies_at20=False, qualifies_h06=False,
                    evidence_note="two Sparks plus one Mac; not an AT-19/20/H06 seal")
    if study.trainer_policy == "per-class-one":
        composition = {name: 1 for name in classes}
        return dict(common, policy="per-class-one", trainer_nodes=len(classes),
                    by_class=composition, node_count_seal="UNSEALED",
                    is_numeric_hardware_seal=False)
    if study.trainer_policy == "same-class-pair":
        cross = len(classes) == 2
        return dict(common, policy="same-class-pair",
                    same_class={"class_id": classes[0], "count": 2},
                    cross_class={
                        "runnable": cross,
                        "left": classes[0],
                        "right": classes[1] if cross else None,
                        "authorization": NUMERICS["cross_class_authorization"],
                    },
                    trainer_nodes=(2 + 1) if cross else 2,
                    node_count_seal="UNSEALED",
                    is_numeric_hardware_seal=False,
                    qualifies_at19=False, qualifies_at20=False)
    if study.trainer_policy == "larger-than-smoke":
        if nodes is None:
            composition = None
            distinct = False
            reason = "trainer node count UNSEALED"
        else:
            composition = _split(nodes, classes)
            if any(value < 1 for value in composition.values()):
                distinct = False
                reason = "mixed topology needs one node of each class"
            elif nodes <= SMOKE_TRAINERS:
                distinct = False
                reason = "smoke-sized run cannot seal AT-19, AT-20, or H06"
            else:
                distinct = False
                reason = "signed minimum node count UNSEALED"
        return dict(common, policy="larger-than-smoke", trainer_nodes=nodes,
                    by_class=composition, structural_floor_exclusive_of_smoke=SMOKE_TRAINERS,
                    structural_floor_is_hardware_measurement=False,
                    node_count_seal="UNSEALED", label_distinct=distinct,
                    label_distinct_reason=reason, is_numeric_hardware_seal=False)
    raise PlanRejection("unsupported", f"trainer policy {study.trainer_policy}")


def trust_document(mode: str | None, operators: tuple[str, ...], asns: tuple[str, ...]) -> dict:
    if mode is not None and mode not in ("trusted-policy", "verified-untrusted"):
        raise PlanRejection("malformed", "owner trust must be trusted-policy or verified-untrusted")
    for value in (*operators, *asns):
        if not isinstance(value, str) or not value or value != value.strip():
            raise PlanRejection("malformed", "operator and ASN tokens must be non-empty")
    verified_ok = False
    verified_reason = "mode not selected"
    if mode == "verified-untrusted":
        if len(operators) < 2 or len(asns) < 2:
            verified_ok = False
            verified_reason = "PX-17 needs two operators and two ASNs"
        elif len(set(operators)) != len(operators) or len(set(asns)) != len(asns):
            verified_ok = False
            verified_reason = "PX-17 requires distinct operator and distinct ASN"
        elif len(operators) != len(asns):
            verified_ok = False
            verified_reason = "operator and ASN lists differ in length"
        else:
            verified_ok = True
            verified_reason = "declaration matches distinct operator and ASN"
    trusted_ok = False
    trusted_reason = "signed trusted-owner policy is unbound"
    return {
        "allowed_modes": ["trusted-policy", "verified-untrusted"],
        "selected": mode,
        "inferred_from_topology": False,
        "inferred_from_relays": False,
        "default_owner_eligibility": False,
        "contract": "mesh/control/services/verifier.py:standby_digest_conjunct:185",
        "eligibility_record": "mesh/control/members.py:OWNER_ELIGIBILITY:183",
        "verified_untrusted": {
            "requires_distinct_operator": True,
            "requires_distinct_asn": True,
            "operators": list(operators),
            "asns": list(asns),
            "declaration_ok": verified_ok,
            "reason": verified_reason,
        },
        "trusted_policy": {
            "requires_signed_policy_binding": True,
            "policy_bound": False,
            "declaration_ok": trusted_ok,
            "reason": trusted_reason,
        },
        "satisfied": verified_ok if mode == "verified-untrusted" else trusted_ok,
    }


def roles_document(required: tuple[str, ...], claimed: tuple[str, ...] | None) -> dict:
    missing = list(required) if claimed is None else [role for role in required if role not in claimed]
    return {
        "required": list(required),
        "claimed": None if claimed is None else list(claimed),
        "missing": missing,
        "satisfied": claimed is not None and not missing,
        "inferred_owner": False,
    }
