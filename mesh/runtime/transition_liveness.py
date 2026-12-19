"""The bounded ``transitioning`` liveness state (PHASE_TRANSITION.md 2.6; WP F).

A box rebuilding its sampler / graphs / kernels for the next phase is silent
for minutes. Five mechanisms read silence as death (owner lease + fenced
trigger, orphan-freeze, the relay's never-born envelope + commit grace, the
step-skew governor, the coordinator's degraded alarms). The heartbeat
therefore carries a ``transitioning`` record; every consumer treats the
node as ALIVE BUT EXCUSED from timing expectations until the record's
deadline (default ``MESH_TRANSITION_DEADLINE_S`` = 900 s), and as FAILED
past it. Excused means: not a pacing reference, not a late/silent member,
not a round-holding live member, and its step-period samples are skipped
by every estimator (2.7). It is immunity from TIMING expectations, never
from failure detection: a record past its deadline is exactly a dead box.

Torch-free; consumed by mesh/runtime/backbone/cadence.py, the trunk
syncer's admission clock, the step-skew governor and (through the same
records) the failover / fleet-watch readers.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = [
    "DEFAULT_DEADLINE_S",
    "TransitionLedger",
    "TransitionRecord",
    "default_deadline_s",
    "heartbeat_fields",
    "transition_from_heartbeat",
]

DEFAULT_DEADLINE_S = 900.0
MAX_DEADLINE_S = 3600.0


def default_deadline_s(env: Mapping[str, str] | None = None) -> float:
    env = os.environ if env is None else env
    raw = str(env.get("MESH_TRANSITION_DEADLINE_S", "") or "").strip()
    if not raw:
        return DEFAULT_DEADLINE_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_DEADLINE_S
    if not (0.0 < value <= MAX_DEADLINE_S):
        return DEFAULT_DEADLINE_S
    return value


@dataclass(frozen=True)
class TransitionRecord:
    """One box's transition announcement (rides on its heartbeat)."""

    transition_id: str
    src_phase: str
    dst_phase: str
    started_at: float          # sender wall clock (epoch seconds)
    deadline_at: float         # sender wall clock; failure outcome past it
    progress: str = ""         # free-form marker (drain / reconfigure / warm / release)
    ranks_ok: int = -1         # per-rank process health (-1 = unreported)
    ranks: int = -1

    def __post_init__(self) -> None:
        if not str(self.transition_id).strip():
            raise ValueError("transition_id is required")
        if not (self.deadline_at > self.started_at):
            raise ValueError("transition deadline must be after its start")

    @property
    def ranks_failed(self) -> bool:
        """Affirmative process-failure evidence: fewer healthy ranks than
        the box reports having. Revokes the excuse (immunity is from
        timing expectations, never from failure detection)."""
        return int(self.ranks) > 0 and 0 <= int(self.ranks_ok) < int(self.ranks)

    def excused(self, now: float) -> bool:
        if self.ranks_failed:
            return False
        return float(self.started_at) <= float(now) < float(self.deadline_at)

    def expired(self, now: float) -> bool:
        return self.ranks_failed or float(now) >= float(self.deadline_at)

    def remaining_s(self, now: float) -> float:
        return max(0.0, float(self.deadline_at) - float(now))

    def to_payload(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id, "src_phase": self.src_phase, "dst_phase": self.dst_phase,
            "started_at": float(self.started_at), "deadline_at": float(self.deadline_at),
            "progress": self.progress, "ranks_ok": int(self.ranks_ok), "ranks": int(self.ranks),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TransitionRecord":
        return cls(
            transition_id=str(payload["transition_id"]), src_phase=str(payload.get("src_phase", "")),
            dst_phase=str(payload.get("dst_phase", "")), started_at=float(payload["started_at"]),
            deadline_at=float(payload["deadline_at"]), progress=str(payload.get("progress", "") or ""),
            ranks_ok=int(payload.get("ranks_ok", -1)), ranks=int(payload.get("ranks", -1)),
        )

    @classmethod
    def begin(cls, *, transition_id: str, src_phase: str, dst_phase: str, now: float | None = None,
              deadline_s: float | None = None, ranks: int = -1) -> "TransitionRecord":
        now = time.time() if now is None else float(now)
        deadline_s = default_deadline_s() if deadline_s is None else float(deadline_s)
        return cls(transition_id=transition_id, src_phase=src_phase, dst_phase=dst_phase,
                   started_at=now, deadline_at=now + deadline_s, ranks=ranks, ranks_ok=ranks)


def heartbeat_fields(record: TransitionRecord | None, *, step_s: float | None = None) -> dict[str, Any]:
    """The additive heartbeat fields (mesh/runtime/backbone/client.py):
    ``step_s`` = the box's measured complete-iteration period (the relay's
    cadence feed, 2.8), ``transitioning`` = the record or absent."""
    out: dict[str, Any] = {}
    if step_s is not None and float(step_s) > 0.0:
        out["step_s"] = float(step_s)
    if record is not None:
        out["transitioning"] = record.to_payload()
    return out


def transition_from_heartbeat(row: Mapping[str, Any]) -> TransitionRecord | None:
    """The transition record of a heartbeat row, or None (absent or
    malformed rows are 'not transitioning', never a raise)."""
    raw = row.get("transitioning") if isinstance(row, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    try:
        return TransitionRecord.from_payload(raw)
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class TransitionLedger:
    """Per-node transition records with the excuse / failure decision.

    ``note(node, record)`` installs or refreshes a record; ``clear(node)``
    (a heartbeat without the record, or a step report) ends it.
    ``excused(node, now)`` is the one question every consumer asks.
    ``expired(now)`` lists nodes whose deadline passed without a clear:
    the failure outcome (learners dropped, owners through failover)."""

    records: dict[int, TransitionRecord] = field(default_factory=dict)
    ended: dict[int, float] = field(default_factory=dict)      # node -> when its last transition ended
    max_deadline_s: float = MAX_DEADLINE_S

    def note(self, node: int, record: TransitionRecord | None, now: float | None = None) -> None:
        node = int(node)
        if record is None:
            self.clear(node, now)
            return
        # A sender cannot buy itself more than the ceiling: clamp the
        # deadline against ITS OWN start stamp (sender clock), never ours.
        if record.deadline_at - record.started_at > self.max_deadline_s:
            record = TransitionRecord(**{**record.to_payload(), "deadline_at": record.started_at + self.max_deadline_s})
        self.records[node] = record

    def clear(self, node: int, now: float | None = None) -> None:
        node = int(node)
        if node in self.records:
            self.records.pop(node, None)
            self.ended[node] = time.time() if now is None else float(now)

    def get(self, node: int) -> TransitionRecord | None:
        return self.records.get(int(node))

    def excused(self, node: int, now: float | None = None) -> bool:
        rec = self.records.get(int(node))
        if rec is None:
            return False
        return rec.excused(time.time() if now is None else float(now))

    def excused_nodes(self, now: float | None = None) -> set[int]:
        now = time.time() if now is None else float(now)
        return {n for n, r in self.records.items() if r.excused(now)}

    def expired(self, now: float | None = None) -> dict[int, TransitionRecord]:
        now = time.time() if now is None else float(now)
        return {n: r for n, r in self.records.items() if r.expired(now)}

    def recently_ended(self, node: int, within_s: float, now: float | None = None) -> bool:
        """The node's transition ended less than ``within_s`` ago: its first
        post-transition samples are still warm-up (estimators re-init from
        the phase estimate instead, 2.7)."""
        at = self.ended.get(int(node))
        if at is None:
            return False
        now = time.time() if now is None else float(now)
        return 0.0 <= now - at < float(within_s)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        return {
            str(n): {**r.to_payload(), "excused": r.excused(now), "expired": r.expired(now),
                     "remaining_s": r.remaining_s(now)}
            for n, r in sorted(self.records.items())
        }
