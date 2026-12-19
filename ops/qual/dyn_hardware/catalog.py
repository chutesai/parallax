"""Study index. Order is the public `--study all` order."""

from ops.qual.dyn_hardware.at19 import STUDY as AT19
from ops.qual.dyn_hardware.at20 import STUDY as AT20
from ops.qual.dyn_hardware.errors import PlanRejection
from ops.qual.dyn_hardware.phases.capacity import STUDY as CAPACITY
from ops.qual.dyn_hardware.phases.determinism import STUDY as DETERMINISM
from ops.qual.dyn_hardware.phases.first_run import STUDY as FIRST
from ops.qual.dyn_hardware.phases.fit import STUDY as FIT
from ops.qual.dyn_hardware.phases.install import STUDY as INSTALL
from ops.qual.dyn_hardware.phases.quality import STUDY as QUALITY

STUDIES = (FIT, DETERMINISM, QUALITY, INSTALL, FIRST, AT19, AT20, CAPACITY)
BY_ID = {study.id: study for study in STUDIES}
ALIASES = {"all": tuple(study.id for study in STUDIES), "at-19": "at19", "at-20": "at20"}


def phase_ids(study_id: str) -> tuple[str, ...]:
    """Exact ordered released operations; no smoke or omitted-phase alias."""
    return tuple(phase.id for phase in get(study_id).phases)


def parse_studies(text: str) -> tuple[str, ...]:
    if not isinstance(text, str) or not text or text != text.strip():
        raise PlanRejection("unsupported", "study is required")
    raw = text.split(",")
    if any(part.strip() == "" or part != part.strip() for part in raw):
        raise PlanRejection("unsupported", "empty study token")
    chosen = []
    for name in raw:
        key = name.lower()
        if key in ALIASES and key == "all":
            if len(raw) != 1:
                raise PlanRejection("unsupported", "all cannot be combined")
            return ALIASES["all"]
        mapped = ALIASES.get(key, key)
        if mapped not in BY_ID:
            raise PlanRejection("unsupported", f"unsupported study {name}")
        if mapped not in chosen:
            chosen.append(mapped)
    return tuple(chosen)


def get(study_id: str):
    try:
        return BY_ID[study_id]
    except KeyError as exc:
        raise PlanRejection("unsupported", f"unsupported study {study_id}") from exc
