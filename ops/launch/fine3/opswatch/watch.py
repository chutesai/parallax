#!/usr/bin/env python3
"""The operator's alarm watcher: the ten alarms of the pilot, from status endpoints, status files and logs.

    python -m ops.launch.fine3.opswatch.watch --work-dir W [--pin-dir P] [--learner-work L ...]
    python -m ops.launch.fine3.opswatch.watch --sources FILE.json
        [--log alarms.jsonl] [--webhook URL] [--interval 15] [--once] [--set <alarm>.<param>=<value> ...]
        [--list] [--no-verify-data]

It READS and it SAYS.  It never signals, stops, restarts or writes into a run (the only files it writes are
its own log and, on request, nothing else); it holds no pid and no handle of any role.  It can be started
anywhere the signals can be read, left running after the run has ended, and ended at any time with no
effect on the run.  Absence of data never raises a failure: a source that cannot be read gives ONE
``NO_DATA`` notice (and one ``DATA_BACK`` when it returns), and the alarms that read it hold their state.

Outputs: the terminal, a log file (one JSON line per RAISE / CLEAR / NO_DATA / DATA_BACK) and an optional
webhook (the same JSON by POST; a webhook that fails is said once and never stops the watcher).  After every
evaluation the log also gets one ``HEARTBEAT`` line (fields: ts, utc, event, evaluations, sources_read,
sources_no_data, alarms_raised): a log whose newest heartbeat is older than a few intervals is a dead watcher.

``--list`` prints each alarm's exact condition, de-bounce and parameters as they are in force.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import alarms as A
from . import collect, sources
from .common import UNKNOWN, LogFollower
from .engine import Engine, Outputs


class Watcher:
    def __init__(self, src: dict, *, overrides: Optional[dict] = None, emit=None, verify_data: bool = True) -> None:
        self.src = src
        self.alarms = A.build(overrides)
        self.engine = Engine(self.alarms, emit=emit)
        self.verify_data = verify_data
        self._verify_at = 0.0
        self._verify: Optional[dict] = None
        self._followers: dict[str, LogFollower] = {}
        self.evaluations = 0
        self.last: dict = {}
        self._verify_every = next(a.p["verify_every_s"] for a in self.alarms if isinstance(a, A.CorpusServing))
        self._follow_setup()

    def _follow(self, name: str, path: Any) -> None:
        if path and name not in self._followers:
            self._followers[name] = LogFollower(path)

    def _follow_setup(self) -> None:
        s = self.src
        rel = s.get("relays") or {}
        for r in rel.get("relays") or []:
            self._follow(r["name"], r.get("log"))
        self._follow("relays_launcher", rel.get("launcher_log"))
        hm = s.get("homes") or {}
        for h in hm.get("homes") or []:
            self._follow(h["name"], h.get("log"))
        self._follow("homes_launcher", hm.get("launcher_log"))
        for sl in (s.get("owner") or {}).get("slots") or []:
            self._follow("slot:" + sl["name"], sl.get("log"))
        for d in (s.get("data") or {}).get("servers") or []:
            self._follow(d["name"], d.get("log"))
        for l in s.get("learners") or []:
            self._follow("learner:" + l["name"], str(Path(l["work_dir"]) / "volume" / "logs" / "rank0.log"))

    def snapshot(self, now: Optional[float] = None) -> dict:
        given = now is not None
        now = time.time() if now is None else now
        roles: dict[str, Any] = {}
        nodata: list[dict] = []
        for role in ("relay", "store", "home", "owner", "validator", "data", "learner", "disk"):
            if not self.src.get({"relay": "relays", "home": "homes", "learner": "learners", "disk": "disks"}.get(role, role)):
                continue   # not in the sources: not looked at, and no notice (the operator chose what this host sees)
            try:
                doc = collect.COLLECTORS[role](self.src)
            except Exception as exc:  # noqa: BLE001 - a collector that breaks is a source without data
                nodata.append({"source": f"{role} collector", "why": f"{type(exc).__name__}: {str(exc)[:160]}"})
                continue
            roles[role] = doc
            for it in doc.get("items") or []:
                if it["state"] == UNKNOWN:
                    nodata.append({"source": f"{role}: {it['name']}", "why": "; ".join(it["why"])[:240]})
        if self.verify_data and "data" in roles and now - self._verify_at >= self._verify_every:
            part = self.src.get("data") or {}
            urls = list(part.get("sealed_urls") or [d["url"] for d in part.get("servers") or []])
            ok, tail = collect.verify_canon_servers(part.get("verify") or {}, urls, timeout_s=25.0)   # a hung server must not hold the other alarms long
            self._verify, self._verify_at = {"ok": ok, "tail": tail, "urls": urls, "at": now}, now
        if "data" in roles and self._verify is not None:
            roles["data"]["verify"] = self._verify
        lines: dict[str, list] = {}
        for name, fol in self._followers.items():
            got = fol.new_lines()
            if fol.error:
                nodata.append({"source": f"log {name}", "why": f"{fol.path}: {fol.error}"})
            if got:
                lines[name] = got
        # the moment of judgement is when the reading ENDED (a look that waited on a hung endpoint took seconds)
        return {"now": now if given else time.time(), "roles": roles, "lines": lines, "nodata": nodata,
                "sealed": self.src.get("sealed") or {}}

    def step(self, now: Optional[float] = None) -> list[dict]:
        snap = self.snapshot(now)
        events = self.engine.step(snap)
        self.evaluations += 1
        self.last = {"ts": snap["now"], "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(snap["now"])),
                     "event": "HEARTBEAT", "evaluations": self.evaluations,
                     "sources_read": sorted(snap["roles"]) + sorted("log " + n for n in self._followers if not self._followers[n].error),
                     "sources_no_data": sorted(n["source"] for n in snap["nodata"]),
                     "alarms_raised": [f"{a}: {s}" for a, s in self.engine.raised()]}
        return events

    def heartbeat(self) -> dict:
        """The line that tells a quiet watcher from a dead one: written to the log after every evaluation."""
        return dict(self.last)


def _parse_sets(pairs: list) -> dict:
    out = {}
    for raw in pairs or []:
        k, sep, v = str(raw).partition("=")
        if not sep or "." not in k:
            raise SystemExit(f"--set wants <alarm>.<param>=<value>, got {raw!r}")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir")
    ap.add_argument("--pin-dir")
    ap.add_argument("--learner-work", action="append", default=[])
    ap.add_argument("--sources")
    ap.add_argument("--floor", action="append", default=[], type=lambda s: tuple(s.split("=", 1)), metavar="ROLE=GIB")
    ap.add_argument("--log", help="append one JSON line per event to this file")
    ap.add_argument("--webhook", help="POST each event as JSON to this URL")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--once", action="store_true", help="one evaluation, print what is bad now, exit 2 if anything is")
    ap.add_argument("--set", action="append", default=[], metavar="ALARM.PARAM=VALUE")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-verify-data", action="store_true", help="do not run verify-canon-servers (alarm 8 then judges logs and /healthz only)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dump-snapshot", metavar="FILE", help="write the snapshot of one look (what the alarms judge) and stop")
    a = ap.parse_args(argv)
    overrides = _parse_sets(a.set)
    if a.list:
        for al in A.build(overrides):
            d = al.describe()
            print(f"{d['number']:>2}. {d['name']}\n    condition: {d['condition']}\n    de-bounce: raised after {d['hold_s']:g} s bad "
                  f"(per-subject holds are in the condition), cleared after {d['clear_s']:g} s good\n    parameters: {json.dumps(d['params'], sort_keys=True)}")
        return 0
    src = sources.resolve(a)
    out = Outputs(log_path=a.log, webhook=a.webhook, quiet=a.quiet)
    w = Watcher(src, overrides=overrides, emit=out, verify_data=not a.no_verify_data)
    if a.dump_snapshot:
        Path(a.dump_snapshot).write_text(json.dumps(w.snapshot(), indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
        return 0
    if a.once:
        # one look cannot de-bounce: every hold is taken as passed, and what is bad now is printed
        w.engine.no_hold = True
        snap = w.snapshot()
        w.engine.step(snap)
        raised = w.engine.raised()
        if not a.quiet:
            print(f"ONCE raised={len(raised)} nodata={len(snap['nodata'])} " + " ".join(f"{n}:{s}" for n, s in raised))
        return 2 if raised else (3 if snap["nodata"] else 0)
    if not a.quiet:
        print(f"WATCH started interval={a.interval:g}s alarms={len(w.alarms)} log={a.log or '-'} webhook={'yes' if a.webhook else 'no'} "
              "(reads only; ends with Ctrl-C; ending it changes nothing in the run)", flush=True)
    try:
        while True:
            t0 = time.time()
            try:
                w.step()
                out.heartbeat(w.heartbeat())
            except Exception as exc:  # noqa: BLE001 - the watcher outlives its own mistakes
                out({"ts": t0, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "event": "WATCH_ERROR",
                     "alarm": "", "number": 0, "subject": "-", "message": f"one evaluation failed: {type(exc).__name__}: {exc}"})
            time.sleep(max(1.0, a.interval - (time.time() - t0)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
