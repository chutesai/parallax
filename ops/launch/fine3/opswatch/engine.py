"""The alarm engine: de-bounce, raise, clear, no-data notices, outputs.

An alarm is a pure judgement over a *snapshot* (what the read-only collectors saw at one moment, plus the
log lines appended since the last look).  ``Alarm.evaluate`` returns, for each subject it looked at
(a relay, a fragment, a volume...), a :class:`Finding` saying the condition is bad, good, or could not be
judged.  The engine turns findings into events:

* RAISE   when a subject has been bad for the alarm's ``hold_s`` (the de-bounce; 0 = at the first sight);
* CLEAR   when a raised subject has been good for the alarm's ``clear_s``;
* NO_DATA one notice when a source becomes unreadable, DATA_BACK when it is readable again.

A subject that cannot be judged keeps its state: absence of data never raises a failure and never clears
one.  The engine only produces events: it holds no handle to any process and cannot signal, stop or
restart anything.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

BAD, GOOD, NODATA = "bad", "good", "nodata"


@dataclass
class Finding:
    subject: str            # what is judged: "relay-1", "fragment 7", "disk /work" ...
    verdict: str            # BAD, GOOD or NODATA
    message: str = ""       # plain words: what, where; the engine adds since-when
    look_at: str = ""       # what the operator looks at next
    facts: dict = field(default_factory=dict)
    severity: str = "page"  # "page" or "warn"
    hold_s: Optional[float] = None   # this subject's own de-bounce; None = the alarm's


class Alarm:
    """One alarm.  Subclasses set the class attributes and implement ``evaluate``."""

    number = 0
    name = ""
    condition = ""          # the exact condition, in words, with the thresholds in force
    hold_s = 0.0            # bad for this long before RAISE (de-bounce)
    clear_s = 0.0           # good for this long before CLEAR
    params: dict = {}       # default thresholds; ``configure`` overrides them by name

    def __init__(self, **overrides: Any) -> None:
        self.p = dict(self.params)
        for k, v in overrides.items():
            if k == "hold_s":
                self.hold_s = float(v)
            elif k == "clear_s":
                self.clear_s = float(v)
            elif k in self.p:
                self.p[k] = type(self.p[k])(v) if self.p[k] is not None else v
            else:
                raise KeyError(f"alarm {self.name}: no parameter {k!r} (has: hold_s, clear_s, {', '.join(sorted(self.p))})")

    def evaluate(self, snap: dict) -> list[Finding]:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict:
        return {"number": self.number, "name": self.name, "condition": self.condition.format(**self.p),
                "hold_s": self.hold_s, "clear_s": self.clear_s, "params": dict(self.p)}


@dataclass
class _Subject:
    bad_since: Optional[float] = None
    good_since: Optional[float] = None
    raised_at: Optional[float] = None
    nodata: bool = False
    last_message: str = ""


class Engine:
    def __init__(self, alarms: list, *, emit: Optional[Callable[[dict], None]] = None) -> None:
        self.alarms = list(alarms)
        self._emit = emit or (lambda ev: None)
        self._state: dict[tuple[str, str], _Subject] = {}
        self._nodata_sources: set[str] = set()
        self.events: list[dict] = []
        self.no_hold = False     # one-shot use: every de-bounce taken as passed

    def _event(self, kind: str, alarm: Optional[Alarm], subject: str, now: float, message: str, **extra: Any) -> None:
        ev = {"ts": now, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "event": kind,
              "alarm": alarm.name if alarm else "", "number": alarm.number if alarm else 0, "subject": subject,
              "message": message, **extra}
        self.events.append(ev)
        try:
            self._emit(ev)
        except Exception:  # noqa: BLE001 - an output that fails never stops the watcher
            pass

    def raised(self) -> list[tuple[str, str]]:
        return sorted(k for k, s in self._state.items() if s.raised_at is not None)

    def step(self, snap: dict) -> list[dict]:
        """Evaluate every alarm on one snapshot; returns the events of this step."""
        now = float(snap.get("now") or time.time())
        before = len(self.events)
        # sources that could not be read: one notice each, and one when they come back
        missing = {str(n.get("source")): str(n.get("why", "")) for n in (snap.get("nodata") or [])}
        for source, why in sorted(missing.items()):
            if source not in self._nodata_sources:
                self._nodata_sources.add(source)
                self._event("NO_DATA", None, source, now,
                            f"NO DATA from {source}: {why}. Nothing is concluded from this; the alarms that read it hold their state.")
        for source in sorted(self._nodata_sources - set(missing)):
            self._nodata_sources.discard(source)
            self._event("DATA_BACK", None, source, now, f"data again from {source}")
        for alarm in self.alarms:
            try:
                findings = alarm.evaluate(snap) or []
            except Exception as exc:  # noqa: BLE001 - a broken judgement is said once per step, never fatal
                self._event("ALARM_ERROR", alarm, "-", now, f"alarm {alarm.name} could not be evaluated: {type(exc).__name__}: {exc}")
                continue
            for f in findings:
                key = (alarm.name, f.subject)
                st = self._state.setdefault(key, _Subject())
                if f.verdict == NODATA:
                    st.nodata = True
                    continue            # state held: neither raised nor cleared
                st.nodata = False
                if f.verdict == BAD:
                    st.good_since = None
                    if st.bad_since is None:
                        st.bad_since = now
                    st.last_message = f.message
                    hold = 0.0 if self.no_hold else (alarm.hold_s if f.hold_s is None else f.hold_s)
                    if st.raised_at is None and now - st.bad_since >= hold:
                        st.raised_at = now
                        since = time.strftime("%H:%M:%SZ", time.gmtime(st.bad_since))
                        self._event("RAISE", alarm, f.subject, now,
                                    f"ALARM {alarm.number} {alarm.name}: {f.message} (since {since})."
                                    + (f" Look at: {f.look_at}" if f.look_at else ""),
                                    severity=f.severity, since=st.bad_since, facts=f.facts)
                else:
                    st.bad_since = None
                    if st.raised_at is not None:
                        if st.good_since is None:
                            st.good_since = now
                        if now - st.good_since >= alarm.clear_s:
                            lasted = now - st.raised_at
                            st.raised_at = None
                            st.good_since = None
                            self._event("CLEAR", alarm, f.subject, now,
                                        f"CLEARED {alarm.number} {alarm.name}: {f.subject} is good again"
                                        + (f" ({f.message})" if f.message else "") + f"; it was raised for {lasted:.0f} s.",
                                        facts=f.facts)
        return self.events[before:]


# ------------------------------------------------------------------------------------------- outputs
class Outputs:
    """A log file (one JSON line per event), the terminal, and an optional webhook.  Any failure of an
    output is recorded in ``errors`` (and printed once per kind) and never stops the watcher."""

    def __init__(self, *, log_path: Optional[str] = None, webhook: Optional[str] = None, quiet: bool = False,
                 webhook_timeout_s: float = 5.0) -> None:
        self.log_path, self.webhook, self.quiet = log_path, webhook, quiet
        self.webhook_timeout_s = webhook_timeout_s
        self.errors: list[str] = []
        self.webhook_failures = 0

    def __call__(self, ev: dict) -> None:
        line = json.dumps(ev, sort_keys=True, default=str)
        if not self.quiet:
            print(f"{ev['utc']} {ev['event']:<9} {ev['message']}", flush=True)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                self._err(f"log {self.log_path}: {exc}")
        if self.webhook:
            try:
                req = urllib.request.Request(self.webhook, data=line.encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=self.webhook_timeout_s) as r:
                    r.read(64)
            except Exception as exc:  # noqa: BLE001
                self.webhook_failures += 1
                self._err(f"webhook: {type(exc).__name__}: {str(exc)[:120]}")

    def heartbeat(self, doc: dict) -> None:
        """To the log file only (never the webhook, never the terminal)."""
        if self.log_path and doc:
            try:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(doc, sort_keys=True, default=str) + "\n")
            except OSError as exc:
                self._err(f"log {self.log_path}: {exc}")

    def _err(self, text: str) -> None:
        if text not in self.errors:
            self.errors.append(text)
            if not self.quiet:
                print(f"OUTPUT_ERROR {text} (the watcher goes on)", flush=True)
            if self.log_path and not text.startswith("log "):
                try:
                    with open(self.log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"event": "OUTPUT_ERROR", "message": text, "ts": time.time()}) + "\n")
                except OSError:
                    pass
