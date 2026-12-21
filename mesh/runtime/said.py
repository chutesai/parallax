"""A refusal, a drop or a stall is COUNTED by reason and SAID in the log, at a bounded rate.

This fleet was bitten by silence: relays alive and refusing every caller, a learner refused for an
hour with its health ``ok``, rows dropped without a count, a stall with no line.  Every place that
turns a caller away, discards its item, or waits without progress calls :meth:`Said.say` once: the
call adds one to a counter keyed by ``(place, reason)`` and writes ONE line the first time a reason
is seen at a place and afterwards at most one line per ``interval_s`` for that place and reason,
carrying the running count, how many were not said since the last line, and the identity of the
last caller concerned.

It changes no answer: ``say`` never raises, holds no reference to the caller's objects, and bounds
its own memory (at most ``max_reasons`` reasons a place, the rest counted under ``other``).  Text
that a caller supplied is cut to printable ASCII of bounded length, so a caller cannot write a
second line into the log of a trusted role.

The line (one grep for every role)::

    OPS_SAID role=<role> kind=<refused|dropped|stalled|degraded> place=<place> reason=<reason> \
        who=<identity> count=<n> unsaid=<k> [detail]

``snapshot()`` returns the counters for a status page or a status file.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Callable, Dict, Optional, Tuple

TOKEN = "OPS_SAID"
KINDS = ("refused", "dropped", "stalled", "degraded")

_REASON_OK = re.compile(r"[^A-Za-z0-9_.:\-]")
_TEXT_BAD = re.compile(r"[^\x21-\x7e]")


def clean_reason(reason: object, limit: int = 64) -> str:
    """A reason as one token: letters, digits and ``_ . : -`` only; empty becomes ``other``."""
    text = _REASON_OK.sub("_", str(reason if reason is not None else "").strip())[:limit]
    return text or "other"


def clean_text(text: object, limit: int = 96) -> str:
    """Caller-supplied text as one printable token of bounded length (``-`` when empty)."""
    out = _TEXT_BAD.sub("_", str(text if text is not None else "").strip())[:limit]
    return out or "-"


def clean_detail(text: object, limit: int = 200) -> str:
    """A detail: printable ASCII and single spaces, one line, bounded."""
    raw = str(text if text is not None else "")
    raw = re.sub(r"[^\x20-\x7e]", "_", raw)
    return re.sub(r" +", " ", raw).strip()[:limit]


class Said:
    """Counters by (place, reason) and a rate-limited log line.  Thread-safe."""

    def __init__(
        self,
        role: str,
        *,
        emit: Optional[Callable[[str], None]] = None,
        interval_s: float = 60.0,
        max_reasons: int = 64,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.role = clean_reason(role)
        self._emit = emit
        self.interval_s = float(interval_s)
        self.max_reasons = int(max_reasons)
        self._clock = clock
        self._lock = threading.Lock()
        # (place, reason) -> [count, unsaid_since_last_line, last_line_time or None]
        self._table: Dict[Tuple[str, str], list] = {}
        self._per_place: Dict[str, int] = {}
        self.lines_written = 0

    def _write(self, line: str) -> None:
        emit = self._emit
        if emit is None:
            logging.getLogger("mesh.said").warning("%s", line)
        else:
            emit(line)

    def say(
        self,
        place: str,
        reason: object,
        *,
        who: object = None,
        kind: str = "refused",
        detail: object = None,
        n: int = 1,
    ) -> int:
        """Count one refusal/drop/stall at ``place`` for ``reason``; write the line when due.

        Returns the running count for (place, reason), or 0 if anything went wrong inside (the
        caller's answer must never depend on this call)."""
        try:
            place_t = clean_reason(place)
            reason_t = clean_reason(reason)
            kind_t = kind if kind in KINDS else "refused"
            now = float(self._clock())
            with self._lock:
                key = (place_t, reason_t)
                row = self._table.get(key)
                if row is None:
                    if self._per_place.get(place_t, 0) >= self.max_reasons:
                        key = (place_t, "other")
                        row = self._table.get(key)
                    if row is None:
                        row = self._table[key] = [0, 0, None]
                        self._per_place[place_t] = self._per_place.get(place_t, 0) + 1
                row[0] += max(1, int(n))
                count = row[0]
                due = row[2] is None or (now - row[2]) >= self.interval_s
                if due:
                    unsaid = row[1]
                    row[1] = 0
                    row[2] = now
                else:
                    row[1] += max(1, int(n))
            if due:
                line = (
                    f"{TOKEN} role={self.role} kind={kind_t} place={key[0]} reason={key[1]} "
                    f"who={clean_text(who)} count={count} unsaid={unsaid}"
                )
                extra = clean_detail(detail) if detail is not None else ""
                if extra:
                    line += " " + extra
                self.lines_written += 1
                self._write(line)
            return count
        except Exception:  # noqa: BLE001 - a counter and a line, never a changed answer
            return 0

    def count(self, place: str, reason: object) -> int:
        with self._lock:
            row = self._table.get((clean_reason(place), clean_reason(reason)))
            return int(row[0]) if row else 0

    def total(self, place: Optional[str] = None) -> int:
        with self._lock:
            return sum(
                int(row[0]) for (p, _r), row in self._table.items()
                if place is None or p == clean_reason(place)
            )

    def snapshot(self) -> Dict[str, Dict[str, int]]:
        """``{place: {reason: count}}`` for a status page or file."""
        out: Dict[str, Dict[str, int]] = {}
        with self._lock:
            for (place, reason), row in self._table.items():
                out.setdefault(place, {})[reason] = int(row[0])
        return out

    def flat(self, prefix: str = "said") -> Dict[str, float]:
        """``{"said.<place>.<reason>": count}`` for a flat metrics table."""
        with self._lock:
            return {f"{prefix}.{p}.{r}": float(row[0]) for (p, r), row in self._table.items()}


_PROCESS: Dict[str, Said] = {}
_PROCESS_LOCK = threading.Lock()


def for_role(role: str, *, emit: Optional[Callable[[str], None]] = None) -> Said:
    """The one :class:`Said` of ``role`` in this process (created on first use)."""
    key = clean_reason(role)
    with _PROCESS_LOCK:
        got = _PROCESS.get(key)
        if got is None:
            got = _PROCESS[key] = Said(key, emit=emit)
        return got


def parse_line(line: str) -> Optional[Dict[str, object]]:
    """The fields of an ``OPS_SAID`` line anywhere in ``line`` (a watcher reads logs with this)."""
    at = line.find(TOKEN + " ")
    if at < 0:
        return None
    out: Dict[str, object] = {}
    rest = line[at + len(TOKEN) + 1:].split(" ")
    detail = []
    for i, part in enumerate(rest):
        if "=" in part and not detail and part.split("=", 1)[0] in (
            "role", "kind", "place", "reason", "who", "count", "unsaid"
        ):
            k, v = part.split("=", 1)
            out[k] = int(v) if k in ("count", "unsaid") and v.lstrip("-").isdigit() else v
        else:
            detail = rest[i:]
            break
    out["detail"] = " ".join(detail).strip()
    if "place" not in out or "reason" not in out:
        return None
    return out
