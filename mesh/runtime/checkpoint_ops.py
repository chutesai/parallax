"""Local checkpointing that is off is counted, said and shown (operations lane).

The writer's alert line (``LEGACY_TRUNK_CHECKPOINT_ALERT``) is kept.  Beside it, for every alert that
means "no checkpoint is being written":

* ``OPS_SAID role=learner kind=degraded place=local_checkpoint reason=<reason>`` (counted; said once
  and then at most once a minute);
* ``LEARNER_OPS {"checkpointing": {"on": false, "reason": ..., "free_gib": ..., "floor_gib": ...,
  "refused": n, "last_written_unix": ...}}`` for the supervisor's status page;
* the plain line for the person who runs the machine, at most every ten minutes.

A saved checkpoint turns the field back to ``on``.  Nothing here changes whether a checkpoint is
written.
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from mesh.runtime.said import Said

PLAIN_EVERY_S = 600.0
# alerts that are a busy writer, not a writer that is off
_NOT_OFF = frozenset({"previous_checkpoint_in_progress"})


def _emit(line: str) -> None:
    print(line, flush=True)


class CheckpointOps:
    def __init__(self, *, floor_bytes: int, where: str = "") -> None:
        self.floor_gib = round(max(0, int(floor_bytes)) / float(1 << 30), 2)
        self.where = str(where)
        self.said = Said("learner", emit=_emit)
        self.on = True
        self.reason = ""
        self.refused = 0
        self.free_gib: Optional[float] = None
        self.last_written_unix: Optional[float] = None
        self.last_refused_step: Optional[int] = None
        self._plain_at: Optional[float] = None

    def status(self) -> dict[str, Any]:
        return {"on": self.on, "reason": self.reason, "refused": self.refused, "floor_gib": self.floor_gib,
                "free_gib": self.free_gib, "last_written_unix": self.last_written_unix,
                "last_refused_step": self.last_refused_step}

    def _status_line(self) -> None:
        _emit("LEARNER_OPS " + json.dumps({"checkpointing": self.status()}, sort_keys=True))

    def note_alert(self, payload: dict) -> None:
        try:
            reason = str(payload.get("reason") or "other")
            if reason in _NOT_OFF:
                return
            was_on = self.on
            self.on = False
            self.reason = reason
            self.refused += 1
            if isinstance(payload.get("free_gib"), (int, float)):
                self.free_gib = float(payload["free_gib"])
            if isinstance(payload.get("step"), int):
                self.last_refused_step = int(payload["step"])
            detail = " ".join(f"{k}={payload[k]}" for k in ("step", "free_gib", "min_free_gib", "checkpoint_gib", "error")
                              if k in payload)
            self.said.say("local_checkpoint", reason, kind="degraded", who=self.where or "local_disk", detail=detail)
            now = time.monotonic()
            if was_on or self._plain_at is None or now - self._plain_at >= PLAIN_EVERY_S:
                self._status_line()
            if self._plain_at is None or now - self._plain_at >= PLAIN_EVERY_S:
                self._plain_at = now
                from mesh.node_supervisor import volunteer_says as says

                need = float(payload.get("checkpoint_gib") or 0.0)
                free = self.free_gib if self.free_gib is not None else 0.0
                _emit(says.line("checkpoint.off", free_gib=free, floor_gib=self.floor_gib, reason=reason,
                                need_gib=max(1.0, self.floor_gib + need - free), where=self.where or "the learner's disk"))
        except Exception:  # noqa: BLE001 - a line and a counter, never a changed checkpoint
            pass

    def note_saved(self, free_gib: Optional[float] = None) -> None:
        try:
            was_off = not self.on
            self.on = True
            self.reason = ""
            self.last_written_unix = time.time()
            if free_gib is not None:
                self.free_gib = float(free_gib)
            self._status_line()
            if was_off:
                self._plain_at = None
                from mesh.node_supervisor import volunteer_says as says

                _emit(says.line("checkpoint.on", free_gib=self.free_gib if self.free_gib is not None else 0.0))
        except Exception:  # noqa: BLE001
            pass
