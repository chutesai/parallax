"""Per-box phase acknowledgements at the coordinator (PHASE_TRANSITION.md
2.12; WP F).

The coordinator persists each box's phase record -- which phase it is in,
whether it is mid-transition (and until when), and the acknowledgement it
gave the authority -- as ONE plan-bound document, ``phase_acks.json``
(schema ``phase_acks:1``), delivered through the restricted transport like
``joiner_receipts.json``. Replay is monotone and idempotent: a coordinator
restart re-reads the document and resumes every in-flight transition
instead of repeating or forgetting it; a stale row (lower phase index or
older stamp) never overwrites a newer one.

``admitted_phase`` is the phase a late joiner enters: the highest phase of
the sealed table that at least one box has acknowledged ``ready`` in (the
fleet has proven the phase live); the first phase before anyone has. An
adoption across a boundary installs the block in the ADOPTER's phase
(``adoption_phase``): heads and versions are context-agnostic, so the
holder's phase is recorded, never enforced.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mesh.data.phase_table import PhaseTable, PhaseTableError

__all__ = ["DOCUMENT_NAME", "PHASE_ACKS_SCHEMA", "PhaseAck", "PhaseCensus", "adoption_phase", "validate_document"]

DOCUMENT_NAME = "phase_acks.json"
PHASE_ACKS_SCHEMA = "phase_acks:1"
OUTCOMES = ("ready", "transitioning", "advanced", "finishing", "failed")


@dataclass(frozen=True)
class PhaseAck:
    node: int
    phase_id: str                 # the phase the box is IN (or entering, while transitioning)
    outcome: str                  # ready | transitioning | advanced | finishing | failed
    at: float                     # sender wall clock
    step: int = -1
    transition_id: str = ""
    src_phase: str = ""
    deadline_at: float = 0.0      # transitioning only
    incarnation: int = -1

    def __post_init__(self) -> None:
        if type(self.node) is not int or self.node < 0:
            raise ValueError("phase ack node must be a non-negative int")
        if not str(self.phase_id).strip():
            raise ValueError("phase ack needs a phase_id")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"phase ack outcome must be one of {OUTCOMES}")
        if self.outcome == "transitioning" and not (self.deadline_at > self.at):
            raise ValueError("a transitioning ack needs a deadline after its stamp")

    def to_payload(self) -> dict[str, Any]:
        return {
            "node": int(self.node), "phase_id": self.phase_id, "outcome": self.outcome, "at": float(self.at),
            "step": int(self.step), "transition_id": self.transition_id, "src_phase": self.src_phase,
            "deadline_at": float(self.deadline_at), "incarnation": int(self.incarnation),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PhaseAck":
        return cls(
            node=int(payload["node"]), phase_id=str(payload["phase_id"]), outcome=str(payload["outcome"]),
            at=float(payload["at"]), step=int(payload.get("step", -1)), transition_id=str(payload.get("transition_id", "") or ""),
            src_phase=str(payload.get("src_phase", "") or ""), deadline_at=float(payload.get("deadline_at", 0.0) or 0.0),
            incarnation=int(payload.get("incarnation", -1)),
        )

    def transitioning(self, now: float) -> bool:
        return self.outcome == "transitioning" and float(now) < self.deadline_at

    def expired(self, now: float) -> bool:
        return self.outcome == "transitioning" and float(now) >= self.deadline_at


@dataclass
class PhaseCensus:
    table: PhaseTable
    plan_sha256: str
    acks: dict[int, PhaseAck] = field(default_factory=dict)
    sequence: int = 0
    highest_admitted: int = 0      # index of the highest phase ever proven READY (monotone; persisted)

    # -- mutation (monotone) -----------------------------------------------------
    def note(self, ack: PhaseAck) -> bool:
        """Install ``ack`` unless a newer record for the box exists. Newer =
        a later phase index, or the same phase with a later stamp. Returns
        whether the census changed."""
        index = self.table.index_of(ack.phase_id)
        if ack.src_phase:
            self.table.index_of(ack.src_phase)
        current = self.acks.get(ack.node)
        if current is not None:
            cur_index = self.table.index_of(current.phase_id)
            if index < cur_index or (index == cur_index and ack.at < current.at):
                return False
            if current == ack:
                return False
        self.acks[ack.node] = ack
        if ack.outcome == "ready":
            self.highest_admitted = max(self.highest_admitted, index)
        self.sequence += 1
        return True

    def replay(self, rows) -> int:
        """Merge many acks (a persisted document, another census): the
        number installed. Idempotent."""
        return sum(1 for row in rows if self.note(row if isinstance(row, PhaseAck) else PhaseAck.from_payload(row)))

    # -- views ------------------------------------------------------------------------
    def phase_of(self, node: int) -> str | None:
        ack = self.acks.get(int(node))
        return ack.phase_id if ack is not None else None

    def admitted_phase(self) -> str:
        """The phase a joiner enters: the highest phase EVER proven ready
        (monotone -- a box later failing or starting its next transition
        cannot move admission backwards; Review WP F P2)."""
        return self.table.ids[self.highest_admitted]

    def transitioning(self, now: float | None = None) -> dict[int, PhaseAck]:
        now = time.time() if now is None else float(now)
        return {n: a for n, a in self.acks.items() if a.transitioning(now)}

    def expired(self, now: float | None = None) -> dict[int, PhaseAck]:
        now = time.time() if now is None else float(now)
        return {n: a for n, a in self.acks.items() if a.expired(now)}

    def census(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {pid: [] for pid in self.table.ids}
        for n, a in sorted(self.acks.items()):
            out.setdefault(a.phase_id, []).append(n)
        return out

    # -- document -----------------------------------------------------------------------
    def to_document(self) -> dict[str, Any]:
        return {
            "schema": PHASE_ACKS_SCHEMA, "plan_sha256": self.plan_sha256, "sequence": int(self.sequence),
            "phase_table_sha256": self.table.digest(), "admitted_phase": self.admitted_phase(),
            "acks": {str(n): a.to_payload() for n, a in sorted(self.acks.items())},
        }

    @classmethod
    def from_document(cls, table: PhaseTable, document: Mapping[str, Any], *, plan_sha256: str) -> "PhaseCensus":
        validate_document(document, plan_sha256=plan_sha256, table=table)
        census = cls(table=table, plan_sha256=plan_sha256)
        census.replay(document["acks"].values())
        census.sequence = max(int(document.get("sequence", 0) or 0), census.sequence)
        admitted = str(document.get("admitted_phase", "") or "")
        if admitted:
            census.highest_admitted = max(census.highest_admitted, table.index_of(admitted))
        return census

    # -- coordinator collection ------------------------------------------------------------
    def collect_heartbeats(self, directory) -> int:
        """Merge the phase acknowledgements the boxes publish in their
        heartbeat files (``heartbeat-r*.json`` under the launch directory;
        the trainer writes its PhaseAck payload under the ``phase_ack`` key
        -- WP D's side of the contract). Returns the number installed. A
        malformed row is skipped, never a raise: the coordinator's sweep
        must not die on one box's heartbeat."""
        installed = 0
        for path in sorted(Path(directory).glob("heartbeat-r*.json")):
            if path.is_symlink():
                continue
            try:
                row = json.loads(path.read_text())
                raw = row.get("phase_ack") if isinstance(row, Mapping) else None
                if not isinstance(raw, Mapping):
                    continue
                ack = PhaseAck.from_payload(raw)
                if self.note(ack):
                    installed += 1
            except (OSError, ValueError, TypeError, KeyError, PhaseTableError):
                continue
        return installed


def collect_and_persist(directory, *, table: PhaseTable, plan_sha256: str) -> dict[str, Any]:
    """One coordinator sweep: replay the persisted census (restart-safe),
    merge the boxes' heartbeat acknowledgements, write the document back
    atomically. Returns the document. The integration into the coordinator
    loop (ops/fleet/start_line.py collect) is the remaining wiring."""
    from mesh.runtime.start_line import atomic_json

    directory = Path(directory)
    path = directory / DOCUMENT_NAME
    if path.exists() and not path.is_symlink():
        census = PhaseCensus.from_document(table, json.loads(path.read_text()), plan_sha256=plan_sha256)
    else:
        census = PhaseCensus(table=table, plan_sha256=plan_sha256)
    before = census.sequence
    census.collect_heartbeats(directory)
    doc = census.to_document()
    if census.sequence != before or not path.exists():
        atomic_json(path, doc)
    return doc


def validate_document(document: Mapping[str, Any], *, plan_sha256: str | None = None, table: PhaseTable | None = None) -> None:
    """Structural validation (the coordinator dispatcher's rule, torch- and
    plan-free when ``table`` is None): schema, plan binding, a mapping of
    node -> ack rows whose node key matches the row, outcomes in the
    vocabulary; with ``table``, phase ids in the sealed table and the
    table digest bound."""
    if not isinstance(document, Mapping) or document.get("schema") != PHASE_ACKS_SCHEMA:
        raise ValueError("phase acks schema refused")
    if plan_sha256 is not None and document.get("plan_sha256") != plan_sha256:
        raise ValueError("phase acks plan refused")
    if type(document.get("sequence")) is not int or document["sequence"] < 0:
        raise ValueError("phase acks sequence refused")
    acks = document.get("acks")
    if not isinstance(acks, Mapping):
        raise ValueError("phase acks rows refused")
    for key, row in acks.items():
        if not str(key).isdigit() or not isinstance(row, Mapping):
            raise ValueError("phase acks row refused")
        ack = PhaseAck.from_payload(row)
        if ack.node != int(key):
            raise ValueError("phase acks row node refused")
        if table is not None:
            try:
                table.index_of(ack.phase_id)
                if ack.src_phase:
                    table.index_of(ack.src_phase)
            except PhaseTableError as exc:
                raise ValueError(f"phase acks row names an unknown phase: {exc}") from exc
    if table is not None and document.get("phase_table_sha256") not in (None, table.digest()):
        raise ValueError("phase acks table digest refused")


def adoption_phase(*, holder_phase: str | None, adopter_phase: str, table: PhaseTable | None = None) -> dict[str, Any]:
    """The phase an adoption installs a block in: the ADOPTER's (2.12).
    The holder's phase is recorded for the receipt; with a table both must
    be sealed phases and the record notes whether the adoption crosses a
    boundary (an informational flag: heads and versions are context-
    agnostic, the install proceeds either way)."""
    adopter_phase = str(adopter_phase)
    holder_phase = str(holder_phase) if holder_phase else ""
    if not adopter_phase.strip():
        raise ValueError("adoption needs the adopter's phase")
    crosses = bool(holder_phase) and holder_phase != adopter_phase
    if table is not None:
        table.index_of(adopter_phase)
        if holder_phase:
            table.index_of(holder_phase)
    return {"install_phase": adopter_phase, "holder_phase": holder_phase, "crosses_boundary": crosses}
