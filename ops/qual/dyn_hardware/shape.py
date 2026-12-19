"""Frozen target identity. These constants are not measured hardware seals."""

from ops.qual.dyn_hardware.errors import PlanRejection

SHAPE_ID = "fine3_f7168_k10"
# Identity from TARGET_FREEZE_2026-11-12.md. Not a residency, rate, or loss seal.
SHAPE = {
    "id": SHAPE_ID,
    "source": "docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md",
    "d_model": 2048,
    "pairs": 22,
    "pattern": "WEREREREWE*EREREWERERE*EREWERERE*EREWE*EREWE",
    "routed_experts": 96,
    "top_k": 10,
    "expert_hidden": 7168,
    "moe_latent": 2048,
    "shared_expert": 4096,
    "adapter_rank": 32,
    "tokenizer": "o200k-d1",
    "vocab_padded": 201216,
    "sequence": 4096,
    "eda_e": 1,
    "msa_latent": 512,
    "msa_top": 16,
    "msa_dim": 128,
    "optimizer_codec_sync": "main-trainer-recipe",
    "is_numeric_hardware_seal": False,
}

PRODUCTION_CLASSES = ("spark-gb10-128", "m5max-128")
# cpu/sim are test execution profiles. Old GPU classes are superseded.
FORBIDDEN_CLASSES = frozenset({
    "cpu", "sim", "pro6000", "fine3-pro6000", "5090", "fine3-5090",
    "b200", "fine3-b200", "m5-max-128",
})
CLASS_BACKEND = {
    "spark-gb10-128": {
        "accelerator": "cuda",
        "memory_class": "uma-128gb",
        "advertised_unified_memory": "128GB",
        "measured_bytes": "UNSEALED",
    },
    "m5max-128": {
        "accelerator": "mlx-metal",
        "memory_class": "uma-128gb",
        "advertised_unified_memory": "128GB",
        "measured_bytes": "UNSEALED",
    },
}
RANK_PER_NODE = 1
ACCELERATORS_PER_NODE = 1
# R-SEAL: the first real run is two Sparks plus one Mac, and that smoke is not
# an AT-19, AT-20, or larger-capacity seal. The count is the frozen target
# composition, not a measured capacity limit.
SMOKE_COMPOSITION = (("spark-gb10-128", 2), ("m5max-128", 1))
SMOKE_TRAINERS = 3
# Planner argument bound so a typo cannot build a multi-gigabyte topology.
# It is not a fleet capacity seal.
PLANNER_NODE_LIMIT = 4096
ALLOWED_ROLES = ("trainer", "owner", "learner", "relay", "voter")
TRUST_MODES = ("trusted-policy", "verified-untrusted")


def require_shape(shape: str) -> None:
    if shape != SHAPE_ID:
        raise PlanRejection("malformed", f"shape must be {SHAPE_ID}")


def parse_classes(text: str) -> tuple[str, ...]:
    if not isinstance(text, str) or not text or text != text.strip():
        raise PlanRejection("malformed", "classes must be a comma-separated list")
    raw = text.split(",")
    if any(part.strip() == "" or part != part.strip() for part in raw):
        raise PlanRejection("malformed", "empty or padded class token")
    classes = tuple(raw)
    if len(set(classes)) != len(classes):
        raise PlanRejection("malformed", "duplicate class")
    for name in classes:
        if name in FORBIDDEN_CLASSES:
            raise PlanRejection("malformed", f"{name} is not a production capacity class")
        if name not in PRODUCTION_CLASSES:
            raise PlanRejection("malformed", f"unknown class {name}")
    return tuple(name for name in PRODUCTION_CLASSES if name in classes)


def require_rank(rank) -> None:
    if type(rank) is not int or rank != RANK_PER_NODE:
        raise PlanRejection("malformed", "production rank count is 1 per node")


def require_accelerators(count) -> None:
    if type(count) is not int or count != ACCELERATORS_PER_NODE:
        raise PlanRejection("malformed", "one accelerator per production node")


def parse_roles(text: str | None) -> tuple[str, ...] | None:
    if text is None:
        return None
    if not isinstance(text, str) or not text or text != text.strip():
        raise PlanRejection("malformed", "roles must be a comma-separated list")
    raw = text.split(",")
    if any(part.strip() == "" or part != part.strip() for part in raw):
        raise PlanRejection("malformed", "empty or padded role token")
    if len(set(raw)) != len(raw):
        raise PlanRejection("malformed", "duplicate role")
    for name in raw:
        if name in FORBIDDEN_CLASSES or name in PRODUCTION_CLASSES:
            raise PlanRejection("malformed", f"role {name} is a class, not a role")
        if name not in ALLOWED_ROLES:
            raise PlanRejection("malformed", f"unknown role {name}")
    return tuple(raw)


def parse_nodes(text: str | None):
    if text is None:
        return None
    if not isinstance(text, str) or not text.isdigit() or str(int(text)) != text:
        raise PlanRejection("malformed", "nodes must be a canonical positive integer")
    value = int(text)
    if value < 1 or value > PLANNER_NODE_LIMIT:
        raise PlanRejection("malformed", "nodes outside planner argument bound")
    return value
