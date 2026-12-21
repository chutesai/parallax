"""What became of this learner's trunk offers, counted and said (operations lane).

The learner's health (``TrunkLearner.evaluate_health``) judges the trunk; whether THIS learner's
offers are merged it knows only under sealed keys.  This ledger is independent of every sealed key
and of the health state machine: it reads the same signed records and send verdicts the learner
already handles and

* counts own rows by outcome: ``merged``; ``refused`` by reason (the home's ``rejected:<reason>``),
  by fragment; ``late``; offers a relay or the transport refused at send;
* says each refusal once and then at most once a minute (``OPS_SAID role=learner kind=refused
  place=trunk_offer reason=<reason> who=node=<n>,fragment=<f> ...``);
* says ``kind=stalled reason=no_offer_merged`` when the learner has sent offers and none was merged
  for ``stall_after_s`` (the sealed ``unmerged_alarm_s`` when the run seals one, else 900 s: fifteen
  one-minute rounds; a first round after a join closes within that);
* prints ``LEARNER_OPS {"offers": {...}}`` when the counters changed, at most every 30 s: the
  supervisor's status page keeps the last one (``learner_ops``), the fleet status command reads it.

Nothing here changes what the learner does with a record or an offer; every entry point swallows
its own errors.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Callable, Optional

from mesh.runtime.said import Said

logger = logging.getLogger(__name__)

OPS_PREFIX = "LEARNER_OPS "
DEFAULT_STALL_AFTER_S = 900.0
REPORT_EVERY_S = 30.0
_ACCEPTED = "accepted"
_LATE = "late"


def _emit(line: str) -> None:
    print(line, flush=True)
    logger.warning(line)


def ops_line(section: str, body: dict) -> str:
    """The line a rank prints for the supervisor's status page (``learner_ops.<section>``)."""
    return OPS_PREFIX + json.dumps({str(section): body}, sort_keys=True, default=str)


class OfferOps:
    def __init__(self, *, node, clock: Callable[[], float], unmerged_alarm_s: float = 0.0,
                 emit: Callable[[str], None] = _emit) -> None:
        self.node = node
        self._clock = clock
        self._emit = emit
        self.said = Said("learner", emit=emit, clock=clock)
        sealed = float(unmerged_alarm_s or 0.0)
        self.stall_after_s = sealed if sealed > 0 else DEFAULT_STALL_AFTER_S
        self._lock = threading.Lock()
        self.sent = 0
        self.merged = 0
        self.late = 0
        self.refused = 0
        self.send_refused = 0
        self.refused_by_reason: dict[str, int] = {}
        self.refused_by_fragment: dict[str, int] = {}
        self.send_refused_by_reason: dict[str, int] = {}
        self.last_refused_reason = ""
        self.first_sent_at: Optional[float] = None
        self.last_sent_at: Optional[float] = None
        self.last_merge_at: Optional[float] = None
        self.stalled = False
        self._reported: Optional[str] = None
        self._reported_at: Optional[float] = None

    # ---- hooks (each one line in the learner) -------------------------------------------------
    def note_sent(self) -> None:
        try:
            now = float(self._clock())
            with self._lock:
                self.sent += 1
                self.last_sent_at = now
                if self.first_sent_at is None:
                    self.first_sent_at = now
        except Exception:  # noqa: BLE001
            pass

    def note_record(self, fragment_id, record, node_id, incarnation) -> None:
        """Every verified record the learner applies: its own rows, by disposition."""
        try:
            now = float(self._clock())
            for row in getattr(record, "contributors", ()) or ():
                if int(row.node_id) != int(node_id) or int(row.incarnation) != int(incarnation):
                    continue
                disposition = str(row.disposition)
                if disposition == _ACCEPTED:
                    with self._lock:
                        self.merged += 1
                        self.last_merge_at = now
                        self.stalled = False
                elif disposition == _LATE:
                    with self._lock:
                        self.late += 1
                    self.said.say("trunk_offer", "late", kind="dropped",
                                  who=f"node={self.node},fragment={int(fragment_id)}",
                                  detail=f"version={int(getattr(record, 'version', -1))}")
                else:
                    reason = disposition.partition(":")[2] or disposition or "other"
                    with self._lock:
                        self.refused += 1
                        self.refused_by_reason[reason] = self.refused_by_reason.get(reason, 0) + 1
                        key = str(int(fragment_id))
                        self.refused_by_fragment[key] = self.refused_by_fragment.get(key, 0) + 1
                        self.last_refused_reason = reason
                    self.said.say("trunk_offer", reason, kind="refused",
                                  who=f"node={self.node},fragment={int(fragment_id)}",
                                  detail=f"version={int(getattr(record, 'version', -1))} "
                                         f"generation={int(getattr(row, 'fragment_generation', 0) or 0)} "
                                         f"by=home_record")
        except Exception:  # noqa: BLE001
            pass

    def note_send_refused(self, fragment_id, reason) -> None:
        """An offer the relay or the transport definitely did not take."""
        try:
            reason = str(reason or "transport")
            with self._lock:
                self.send_refused += 1
                self.send_refused_by_reason[reason] = self.send_refused_by_reason.get(reason, 0) + 1
            self.said.say("trunk_offer_send", reason, kind="refused",
                          who=f"node={self.node},fragment={int(fragment_id)}", detail="by=relay_or_transport")
        except Exception:  # noqa: BLE001
            pass

    def tick(self) -> None:
        """Trainer thread, once a step: the stall judgement and the status line."""
        try:
            now = float(self._clock())
            with self._lock:
                ref = self.last_merge_at if self.last_merge_at is not None else self.first_sent_at
                sending = self.last_sent_at is not None and (now - self.last_sent_at) <= self.stall_after_s
                age = None if ref is None else max(0.0, now - ref)
                stalled = bool(sending and age is not None and age > self.stall_after_s)
                self.stalled = stalled
            if stalled:
                self.said.say("trunk_offer", "no_offer_merged", kind="stalled", who=f"node={self.node}",
                              detail=f"last_merge_age_s={age:.0f} bound_s={self.stall_after_s:.0f} "
                                     f"sent={self.sent} merged={self.merged} refused={self.refused} late={self.late}")
            snap = self.snapshot(now=now)
            key = json.dumps({k: v for k, v in snap.items() if k != "last_merge_age_s"}, sort_keys=True)
            if key != self._reported and (self._reported_at is None or now - self._reported_at >= REPORT_EVERY_S
                                          or self._reported is None):
                first = self._reported is None
                self._reported = key
                self._reported_at = now
                if not first or snap["refused"] or snap["send_refused"] or snap["merged"] or snap["stalled"]:
                    self._emit(ops_line("offers", snap))
        except Exception:  # noqa: BLE001
            pass

    def snapshot(self, *, now: Optional[float] = None) -> dict:
        now = float(self._clock()) if now is None else now
        with self._lock:
            return {
                "sent": self.sent, "merged": self.merged, "late": self.late,
                "refused": self.refused, "refused_by_reason": dict(self.refused_by_reason),
                "refused_by_fragment": dict(self.refused_by_fragment),
                "last_refused_reason": self.last_refused_reason,
                "send_refused": self.send_refused, "send_refused_by_reason": dict(self.send_refused_by_reason),
                "last_merge_age_s": None if self.last_merge_at is None else round(max(0.0, now - self.last_merge_at), 1),
                "stalled": bool(self.stalled), "stall_after_s": self.stall_after_s,
            }
