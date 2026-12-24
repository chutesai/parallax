"""The ten alarms of the pilot (the operations audit of 2026-12-18, section 3.3), each from signals that
exist today.  Every alarm is a judgement over one snapshot::

    snap = {"now": unix seconds,
            "roles": {"relay": <role document>, "store": ..., "home": ..., "owner": ..., "validator": ...,
                      "data": ..., "learner": ..., "disk": ...},          # ops.launch.fine3.opswatch.collect
            "lines": {"relay-0": [log lines appended since the last look], "relays_launcher": [...],
                      "home-0": [...], "canon-replica": [...], "learner:<name>": [...], "slot:<name>": [...]},
            "nodata": [{"source": ..., "why": ...}]}

Where the audit's condition names a signal that does not exist at this head, the alarm says so in its
``condition`` text and uses the nearest signal that does.  Thresholds are parameters (``watch --set
<alarm>.<param>=<value>``); the defaults are the audit's, or the sealed value where the audit's was wrong.

No alarm acts: each only returns findings.  A subject whose signal was not read is NODATA: it neither
raises nor clears.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from .common import FAILING, UNKNOWN
from .engine import BAD, GOOD, NODATA, Alarm, Finding


def _items(snap: dict, role: str) -> list[dict]:
    return list(((snap.get("roles") or {}).get(role) or {}).get("items") or [])


def _lines(snap: dict, prefix: str) -> list[tuple[str, str]]:
    out = []
    for name, lines in (snap.get("lines") or {}).items():
        if name == prefix or name.startswith(prefix):
            out.extend((name, ln) for ln in lines)
    return out


class _Events:
    """Remembers when a kind of line was last seen per subject: the subject is bad until ``quiet_s`` passed
    without another such line (a line is an edge; an alarm needs a level)."""

    def __init__(self) -> None:
        self.last: dict[str, tuple[float, str]] = {}

    def see(self, subject: str, now: float, text: str) -> None:
        self.last[subject] = (now, text.strip()[:220])

    def active(self, subject: str, now: float, quiet_s: float) -> Optional[str]:
        got = self.last.get(subject)
        if got and now - got[0] < quiet_s:
            return got[1]
        return None


def _f(subject: str, bad: bool, message: str = "", look_at: str = "", **kw: Any) -> Finding:
    return Finding(subject=subject, verdict=BAD if bad else GOOD, message=message if bad else kw.pop("good", ""),
                   look_at=look_at, **{k: v for k, v in kw.items() if k in ("facts", "severity", "hold_s")})


# ------------------------------------------------------------------------------------------- 1
class ControlHead(Alarm):
    number, name = 1, "control_head_stale_or_slow"
    condition = ("any HEAD_STALE line in a relay log; OR a HEAD_PUBLISH_SLOW line with total_s > {slow_s:g} s (a quarter of "
                 "T_stale); OR the control store's revision has not advanced for {stall_s:g} s while its quorum answers "
                 "(the audit's 'no HEAD_PUBLISH line for 30 s' cannot be used: HEAD_PUBLISH_TIMING is written only "
                 "with an environment switch, runtime.py:7814; a head is a commit to the store, so a store whose "
                 "revision stands still is publishing no head; {stall_s:g} s is below T_stale = 60 s)")
    params = {"slow_s": 15.0, "stall_s": 45.0, "quiet_s": 120.0}
    hold_s, clear_s = 0.0, 0.0
    _SLOW = re.compile(r"HEAD_PUBLISH_SLOW .*?total_s=([0-9.]+)")

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ev = _Events()
        self.rev: Optional[int] = None
        self.rev_at: Optional[float] = None

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        for name, ln in _lines(snap, "relay-"):
            if "HEAD_STALE" in ln:
                self.ev.see("head stale", now, f"{name}: {ln}")
            m = self._SLOW.search(ln)
            if m and float(m.group(1)) > self.p["slow_s"]:
                self.ev.see("head slow", now, f"{name}: head publication took {m.group(1)} s")
        out = []
        for subj, what in (("head stale", "a relay refuses callers with HEAD_STALE: the signed control head has lapsed"),
                           ("head slow", f"a head publication took longer than {self.p['slow_s']:g} s")):
            act = self.ev.active(subj, now, self.p["quiet_s"])
            out.append(_f(subj, act is not None, f"{what} [{act}]",
                          "relay-*.log (HEAD_STALE, HEAD_PUBLISH_SLOW); the control store status; after a lapse past "
                          "T_stale + max_skew only the root-signed authorize-blackout-resume re-enters"))
        q = next((it for it in _items(snap, "store") if it["name"] == "quorum"), None)
        rev = ((q or {}).get("facts") or {}).get("revision")
        if q is None or rev is None:
            out.append(Finding("head publication", NODATA))
        else:
            if self.rev is None or int(rev) != self.rev:
                self.rev, self.rev_at = int(rev), now
            stalled = now - (self.rev_at or now)
            out.append(_f("head publication", stalled >= self.p["stall_s"],
                          f"the control store's revision has stood at {self.rev} for {stalled:.0f} s: no head is being published "
                          "(heads expire after 60 s; then every relay refuses every caller)",
                          "status store; status relay; relay-*.log of the heads leader"))
        return out


# ------------------------------------------------------------------------------------------- 2
class RelayAuthority(Alarm):
    number, name = 2, "relay_authority_lost_or_restart_loop"
    condition = ("a relay's last authority line is RELAY_AUTHORITY_LOST / RELAY_AUTHORITY_LOST_EXIT, or a new 'dyn retiring "
                 "... REFUSED_AUTH' line (raised at once); OR its Health call does not answer for {serving_hold_s:g} s; OR "
                 "more than {max_exits} EXITED lines in the relays launcher's log within {exit_window_s:g} s")
    params = {"serving_hold_s": 30.0, "max_exits": 2, "exit_window_s": 600.0, "quiet_s": 90.0}
    hold_s, clear_s = 0.0, 20.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ev = _Events()
        self.exits: list[float] = []

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        look = "relay-<i>.log (RELAY_AUTHORITY_*), relays_launcher.log, status store (is the control store reachable from that relay?)"
        for name, ln in _lines(snap, "relay-"):
            if "RELAY_AUTHORITY_LOST" in ln or ("dyn retiring" in ln and "REFUSED_AUTH" in ln):
                self.ev.see(name, now, ln[ln.find("RELAY_AUTHORITY") if "RELAY_AUTHORITY" in ln else ln.find("dyn retiring"):])
            elif "RELAY_AUTHORITY_REGAINED" in ln:
                self.ev.last.pop(name, None)
        for _name, ln in _lines(snap, "relays_launcher"):
            if re.search(r"\bEXITED\b", ln):
                self.exits.append(now)
        self.exits = [t for t in self.exits if now - t <= self.p["exit_window_s"]]
        out = []
        for it in _items(snap, "relay"):
            f = it.get("facts") or {}
            if "endpoint" not in f:
                continue
            name = it["name"]
            act = self.ev.active(name, now, self.p["quiet_s"])
            if f.get("authority") == "unknown" and act is None:
                out.append(Finding(f"{name} authority", NODATA))
            else:
                lost = f.get("authority") == "lost" or act is not None
                out.append(_f(f"{name} authority", lost,
                              f"{name} is ALIVE WITHOUT ITS AUTHORITY and refuses every caller"
                              + (f" for {f.get('lost_for_s'):.0f} s, cause {f.get('cause') or '?'}" if f.get("authority") == "lost" else "")
                              + (f" [{act}]" if act else ""), look, facts={"authority": f.get("authority")}))
            if f.get("serving") is None:
                out.append(Finding(f"{name} serving", NODATA))
            else:
                out.append(_f(f"{name} serving", f.get("serving") is False,
                              f"{name} ({f.get('endpoint')}) does not answer its Health call: {f.get('health_error', '')}", look,
                              hold_s=self.p["serving_hold_s"]))
        n = len(self.exits)
        out.append(_f("relays launcher", n > int(self.p["max_exits"]),
                      f"{n} relay exits in the last {self.p['exit_window_s']:.0f} s: a relay is in a restart loop",
                      "relays_launcher.log (which relay, which exit code), then that relay's log"))
        return out


# ------------------------------------------------------------------------------------------- 3
class ControlStore(Alarm):
    number, name = 3, "control_store_unhealthy_or_quota"
    condition = ("fewer than all voters healthy (warn), fewer than a quorum (page); OR a voter's database above "
                 "{quota_fraction:.0%} of its quota (the quota is read from the run: 8 GiB by default); OR the store's "
                 "alarm list is not empty; OR a voter sees no leader")
    params = {"quota_fraction": 0.60}
    hold_s, clear_s = 30.0, 30.0

    def evaluate(self, snap: dict) -> list[Finding]:
        items = _items(snap, "store")
        q = next((it for it in items if it["name"] == "quorum"), None)
        if q is None:
            return [Finding("control store", NODATA)]
        f = q["facts"]
        look = "status store; etcd/v*.log; `etcdctl endpoint status` and `alarm list` with the run's client certificate"
        out = []
        healthy, voters, need = int(f.get("healthy") or 0), int(f.get("voters") or 0), int(f.get("quorum") or 0)
        if healthy < need:
            out.append(_f("quorum", True, f"CONTROL STORE QUORUM LOST: {healthy} of {voters} voters healthy ({need} needed): heads lapse "
                                         "within 60 s and then every relay refuses every caller", look))
        else:
            out.append(_f("quorum", healthy < voters, f"{healthy} of {voters} control store voters healthy: no redundancy left, "
                                                      "one more loss halts the fleet", look,
                          severity="warn"))
        al = f.get("alarms") or []
        out.append(_f("store alarms", bool(al), f"the control store raised {al}: with NOSPACE it refuses every write", look))
        worst_frac, where = 0.0, ""
        for it in items:
            fr = (it.get("facts") or {}).get("db_quota_fraction")
            if isinstance(fr, (int, float)) and fr > worst_frac:
                worst_frac, where = float(fr), it["name"]
        sized = [it for it in items if "db_size_bytes" in (it.get("facts") or {})]
        if not sized:
            out.append(Finding("database size", NODATA))
        else:
            out.append(_f("database size", worst_frac > self.p["quota_fraction"],
                          f"the control store database of {where} is at {worst_frac:.0%} of its quota: defragment the voters one "
                          "at a time before it reaches 100% (then all writes are refused)", look))
        return out


# ------------------------------------------------------------------------------------------- 4
class DiskFree(Alarm):
    number, name = 4, "host_disk_free_below_floor"
    condition = ("free space of a role's volume below its floor (trusted hosts: 120 GiB at launch shape unless the "
                 "sources say otherwise; a learner: its sealed checkpoint floor + 20 GiB); OR free space falling faster "
                 "than {loss_gib_per_h:g} GiB an hour over {loss_window_s:g} s")
    params = {"loss_gib_per_h": 2.0, "loss_window_s": 7200.0}
    hold_s, clear_s = 60.0, 60.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.hist: dict[str, list[tuple[float, float]]] = {}

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        out = []
        for it in _items(snap, "disk"):
            f = it.get("facts") or {}
            free, floor = f.get("free_gib"), f.get("floor_gib")
            if free is None:
                out.append(Finding(f"disk {it['name']}", NODATA))
                continue
            h = self.hist.setdefault(it["name"], [])
            h.append((now, float(free)))
            while h and now - h[0][0] > self.p["loss_window_s"] * 1.05:
                h.pop(0)
            look = f"df on {f.get('path')}; what grows: relay stores (mirrored blobs), the control store, owner journals, checkpoints"
            if floor is None:
                out.append(Finding(f"disk {it['name']}", NODATA))
            else:
                out.append(_f(f"disk {it['name']}", float(free) < float(floor),
                              f"{it['name']}: {float(free):.2f} GiB free at {f.get('path')}, below its floor of {float(floor):g} GiB", look,
                              facts={"free_gib": free, "floor_gib": floor}))
            span = now - h[0][0]
            if span >= self.p["loss_window_s"] * 0.95:
                rate = (h[0][1] - float(free)) / (span / 3600.0)
                out.append(_f(f"disk loss rate {it['name']}", rate > self.p["loss_gib_per_h"],
                              f"{it['name']}: losing {rate:.1f} GiB an hour over the last {span / 3600:.1f} h "
                              f"({float(free):.0f} GiB left: full in {float(free) / rate:.0f} h)" if rate > 0 else "", look))
        return out or [Finding("disks", NODATA)]


# ------------------------------------------------------------------------------------------- 5
class FragmentHalted(Alarm):
    number, name = 5, "trunk_fragment_halted_or_home_unhealthy"
    condition = ("a home's /healthz not 200 for {healthz_hold_s:g} s; OR a fragment stopped, or its last round halted "
                 "(raised at once); OR a 'circuit breaker tripped', 'HALT (' or 'ReplayError' line in a home's log")
    params = {"healthz_hold_s": 60.0, "quiet_s": 300.0}
    hold_s, clear_s = 0.0, 0.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ev = _Events()

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        for name, ln in _lines(snap, "home-"):
            if "circuit breaker tripped" in ln or "HALT (" in ln or "ReplayError" in ln:
                self.ev.see(name, now, ln[-200:])
        out = []
        look = ("the home's log for the cause of the HALT; a stopped fragment is reopened only by a person with the operator key "
                "(resume_halted_fragment.py) after the cause is understood")
        for it in _items(snap, "home"):
            f = it.get("facts") or {}
            if "status_url" not in f:
                continue
            name = it["name"]
            if f.get("healthz") is None and "started" not in f:
                if it["state"] == FAILING:      # on the homes' own host and the port does not answer
                    out.append(_f(f"{name} health", True, f"{name}: {'; '.join(it['why'])}",
                                  "trunk-home log, trunk_homes_launcher.log", hold_s=self.p["healthz_hold_s"]))
                else:
                    out.append(Finding(f"{name} health", NODATA))
                continue
            bad = f.get("healthz") != 200 or f.get("lease_held") is False
            out.append(_f(f"{name} health", bad, f"{name}: /healthz answers {f.get('healthz')} (lease held: {f.get('lease_held')}): "
                                                 "its fragments publish nothing", "trunk-home log, trunk_homes_launcher.log; the home's relay",
                          hold_s=self.p["healthz_hold_s"]))
            # a fragment stopped by the operator's signed pause is the operator's own act, not a safety halt
            stopped = [x["fragment"] for x in f.get("fragments") or [] if x.get("stopped") and not x.get("paused")]
            halting = [x["fragment"] for x in f.get("fragments") or [] if not x.get("stopped") and (x.get("halt_consecutive") or 0) >= 1]
            act = self.ev.active(name, now, self.p["quiet_s"])
            msg = ""
            if stopped:
                msg = f"{name}: fragment(s) {stopped} STOPPED on a safety bound; learners' offers to them are refused as 'stopped'"
            elif halting:
                msg = f"{name}: fragment(s) {halting} halted their last round (three in a row stop a fragment)"
            elif act:
                msg = f"{name}: {act}"
            out.append(_f(f"{name} fragments", bool(msg), msg, look, facts={"stopped": stopped, "halting": halting}))
        return out or [Finding("homes", NODATA)]


# ------------------------------------------------------------------------------------------- 6
class TrunkProgress(Alarm):
    number, name = 6, "trunk_version_progress_stalled"
    condition = ("a fragment (not sealed, not stopped) without a new UPDATE version for {stall_s:g} s, or {cadence_factor:g} "
                 "of the home's own round periods if that is longer, while at least one "
                 "learner is active (timed by this watcher from when it first saw the fragment: the home's page carries no "
                 "time of its newest version); OR the homes refused more than {refused_delta} offers in {refused_window_s:g} s "
                 "while admitting none")
    params = {"stall_s": 1800.0, "cadence_factor": 3.0, "refused_delta": 10, "refused_window_s": 900.0}
    hold_s, clear_s = 0.0, 0.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.upd: dict[int, tuple[int, float]] = {}
        self.hist: dict[str, list[tuple[float, float, float]]] = {}

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        out = []
        learners_active = any((it.get("facts") or {}).get("steps_in_tail") for it in _items(snap, "learner"))
        for it in _items(snap, "home"):
            f = it.get("facts") or {}
            if "fragments" not in f or "started" not in f:
                if "status_url" in f:
                    out.append(Finding(f"{it['name']} progress", NODATA))
                continue
            name = it["name"]
            active = learners_active or bool(f.get("roster_members"))
            stalled = []
            for x in f["fragments"]:
                fid = int(x["fragment"])
                prev = self.upd.get(fid)
                if prev is None or int(x["updates"]) != prev[0]:
                    self.upd[fid] = (int(x["updates"]), now)
                    continue
                if x.get("sealed") or x.get("stopped"):
                    continue
                # never tighter than three of the home's own round periods (a slow fleet has long rounds)
                window = max(float(self.p["stall_s"]), float(self.p["cadence_factor"]) * float(f.get("cadence_s") or 0.0))
                if now - prev[1] >= window:
                    stalled.append((fid, now - prev[1]))
            bad = bool(stalled) and active
            out.append(_f(f"{name} progress", bad,
                          f"{name}: {len(stalled)} fragment(s) without an UPDATE for {max([s for _f2, s in stalled], default=0):.0f} s: "
                          f"{[fid for fid, _s in stalled][:12]} (learners are active)",
                          "status home (refused by reason, lease), status learner (are offers refused?), the home's log"))
            admitted = float(f.get("offers_admitted") or 0.0)
            refused = float(sum((f.get("offers_refused_by_reason") or {}).values()))
            h = self.hist.setdefault(name, [])
            h.append((now, admitted, refused))
            while h and now - h[0][0] > self.p["refused_window_s"]:
                h.pop(0)
            d_ref, d_adm = refused - h[0][2], admitted - h[0][1]
            reasons = json.dumps(f.get("offers_refused_by_reason") or {}, sort_keys=True)
            out.append(_f(f"{name} refusing", d_ref > self.p["refused_delta"] and d_adm <= 0,
                          f"{name} refused {d_ref:.0f} offers and admitted none in the last {now - h[0][0]:.0f} s; refused by reason so far: {reasons}",
                          "the reason: stale_generation = a learner restarted behind a home takeover; stopped = a halted fragment; "
                          "learner_auth_timestamp_skew = a learner's clock"))
        return out or [Finding("homes", NODATA)]


# ------------------------------------------------------------------------------------------- 7
class ExpertLane(Alarm):
    number, name = 7, "expert_lane_zero_folds_or_slot_unhealthy"
    condition = ("an owner slot whose status file is older than {stale_s:g} s, or fenced, or not in phase 'serving' (for "
                 "{phase_hold_s:g} s); OR no new fold on a slot for {zero_fold_s:g} s while a learner of the operator's is past "
                 "step {min_step}; OR verified evidence frames arrived with zero admitted evidence (owner_guard_verified >= "
                 "{min_verified_zero_admit} with evidence_admitted == 0 and folds_since_this_start == 0, or evidence_batch_zero_admit "
                 "lines); OR versions minted with unchanged digests (unchanged_digest_versions or keyframe_version_steps > "
                 "{max_unchanged_digest_versions}); OR a RELORA_KEY_QUARANTINED line in a slot's log with a reason other than "
                 "no_evidence_window (that reason is written for every expert a small fleet does not reach and is judged by the fold condition)")
    params = {"stale_s": 120.0, "phase_hold_s": 60.0, "zero_fold_s": 3600.0, "min_step": 40, "quiet_s": 600.0,
              "min_verified_zero_admit": 1, "max_unchanged_digest_versions": 0}
    hold_s, clear_s = 0.0, 0.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.folds: dict[str, tuple[int, float]] = {}
        self.ev = _Events()
        self.zero_admit_ev = _Events()

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        for name, ln in _lines(snap, "slot:"):
            # reason=no_evidence_window is an expert that got no evidence in its window (a small fleet reaches few
            # experts: 88 such lines a slot in 37 minutes of a healthy two-learner run); the fold condition below
            # judges that. Any OTHER quarantine reason is raised.
            if "RELORA_KEY_QUARANTINED" in ln and "reason=no_evidence_window" not in ln:
                self.ev.see(name[5:], now, ln[-200:])
            if "evidence_batch_zero_admit" in ln:
                self.zero_admit_ev.see(name[5:], now, ln[-200:])
        steps = [(it.get("facts") or {}).get("step") for it in _items(snap, "learner")]
        steps = [int(s) for s in steps if isinstance(s, (int, float))]
        learner_past = bool(steps) and max(steps) > int(self.p["min_step"])
        out = []
        look = ("owner_host_*/work/slot_*.log and .status.json (check owner_guard_verified, evidence_admitted, "
                "quarantine_evidence_fenced, unchanged_digest_versions, keyframe_version_steps); status relay; "
                "REAL_HOSTS_DAY1.md Alarm 7 response")
        for it in _items(snap, "owner"):
            f = it.get("facts") or {}
            name = it["name"]
            if "phase" not in f:
                if it["state"] == UNKNOWN:
                    out.append(Finding(f"{name}", NODATA))
                elif it["state"] == FAILING:
                    out.append(_f(name, True, f"{name}: {'; '.join(it['why'])}", look))
                continue
            age = float(f.get("status_age_s") or 0.0)
            if age > self.p["stale_s"]:
                out.append(_f(name, True, f"{name}: its status file is {age:.0f} s old: the slot is stalled or dead and folds nothing", look))
            elif f.get("fenced"):
                out.append(_f(name, True, f"{name} is FENCED: another host holds the slot; this one folds nothing", look))
            elif f.get("phase") != "serving":
                out.append(_f(name, True, f"{name} is in phase {f.get('phase')!r}, not 'serving'", look, hold_s=self.p["phase_hold_s"]))
            else:
                out.append(_f(name, False))
            total = int(f.get("folds_all") or 0)
            folds_now = int(f.get("folds_since_this_start") or 0)
            prev = self.folds.get(name)
            if prev is None or total != prev[0]:
                self.folds[name] = (total, now)
                prev = self.folds[name]
            idle = now - prev[1]
            if not steps:
                out.append(Finding(f"{name} folds", NODATA))
            else:
                out.append(_f(f"{name} folds", learner_past and idle >= self.p["zero_fold_s"],
                              f"{name}: no new fold for {idle:.0f} s (total {total}) while a learner is at step {max(steps)}: "
                              "the expert lane is not training these experts", look))
            verified = int(f.get("owner_guard_verified") or 0)
            admitted_raw = f.get("evidence_admitted")
            admitted = int(admitted_raw) if admitted_raw is not None else folds_now
            fenced = float(f.get("quarantine_evidence_fenced") or (f.get("refusals") or {}).get("quarantine_evidence_fenced") or 0.0)
            zero_log = self.zero_admit_ev.active(name, now, self.p["quiet_s"])
            zero_admit_bad = (
                (verified >= int(self.p["min_verified_zero_admit"]) and admitted == 0 and folds_now == 0)
                or (zero_log is not None and admitted == 0 and folds_now == 0)
            )
            out.append(_f(f"{name} zero_admit", zero_admit_bad,
                          f"{name}: ZERO ADMITTED EVIDENCE WITH VERIFIED FRAMES (owner_guard_verified={verified}, "
                          f"evidence_admitted=0, quarantine_evidence_fenced={fenced:.0f}"
                          + (f", log=[{zero_log}]" if zero_log else "")
                          + "): verified learner evidence is being rejected or fenced before fold",
                          look, facts={"owner_guard_verified": verified, "evidence_admitted": admitted,
                                       "quarantine_evidence_fenced": fenced}))
            rekeys = int(f.get("keyframe_version_steps") or 0)
            unchanged = int(f.get("unchanged_digest_versions") if f.get("unchanged_digest_versions") is not None else rekeys)
            max_unch = int(self.p["max_unchanged_digest_versions"])
            unch_bad = unchanged > max_unch or rekeys > max_unch
            out.append(_f(f"{name} unchanged_digest", unch_bad,
                          f"{name}: VERSIONS MINTED WITH UNCHANGED DIGESTS (unchanged_digest_versions={unchanged}, "
                          f"keyframe_version_steps={rekeys}, quarantine_evidence_fenced={fenced:.0f}): "
                          "slot is minting no-op/fence keyframes instead of folding learner evidence",
                          look, facts={"unchanged_digest_versions": unchanged, "keyframe_version_steps": rekeys,
                                       "quarantine_evidence_fenced": fenced}))
            act = self.ev.active(name, now, self.p["quiet_s"])
            out.append(_f(f"{name} quarantine", act is not None, f"{name}: an expert key was quarantined [{act}]", look))
        return out or [Finding("owner slots", NODATA)]


# ------------------------------------------------------------------------------------------- 8
class CorpusServing(Alarm):
    number, name = 8, "corpus_serving_failure"
    condition = ("the launcher's verify-canon-servers (run by the watcher every {verify_every_s:g} s: a signed fetch of real "
                 "blocks from every sealed URL) fails; OR a new CANON_REPLICA_UPSTREAM_ERROR line in a server's log; OR a "
                 "server's /healthz does not answer for {healthz_hold_s:g} s (its /healthz is 200 whenever the process lives, "
                 "so a 200 alone proves nothing)")
    params = {"verify_every_s": 300.0, "healthz_hold_s": 30.0, "quiet_s": 300.0}
    hold_s, clear_s = 0.0, 0.0

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.ev = _Events()

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        for name, ln in _lines(snap, "canon-"):
            if "CANON_REPLICA_UPSTREAM_ERROR" in ln:
                self.ev.see(name, now, ln[-200:])
        out = []
        look = "canon_origin.log / canon_replica.log; `launch_common.py verify-canon-servers`; learners fail over between the sealed URLs"
        doc = (snap.get("roles") or {}).get("data") or {}
        for it in doc.get("items") or []:
            f = it.get("facts") or {}
            if "url" not in f:
                continue
            name = it["name"]
            out.append(_f(f"{name} answering", f.get("healthz") != 200, f"{name} ({f.get('url')}) does not answer /healthz ({f.get('healthz')})",
                          look, hold_s=self.p["healthz_hold_s"]))
            act = self.ev.active(name, now, self.p["quiet_s"])
            out.append(_f(f"{name} upstream", act is not None, f"{name} cannot reach its upstream [{act}]", look))
        v = doc.get("verify")
        if not v or v.get("ok") is None:
            out.append(Finding("verify-canon-servers", NODATA))
        else:
            out.append(_f("verify-canon-servers", v["ok"] is False,
                          f"a signed fetch of real blocks FAILED: {v.get('tail', '')[:240]}", look))
        return out or [Finding("corpus servers", NODATA)]


# ------------------------------------------------------------------------------------------- 9
class AdmissionQuorum(Alarm):
    number, name = 9, "admission_validator_quorum_degraded"
    condition = ("fewer than all admission signers answering /healthz (warn), fewer than the threshold (page); OR the "
                 "coordinator's /healthz not 200; OR an owner assigner's status file older than {stale_s:g} s; OR an ownership "
                 "validator's process gone")
    params = {"stale_s": 120.0}
    hold_s, clear_s = 30.0, 30.0

    def evaluate(self, snap: dict) -> list[Finding]:
        items = _items(snap, "validator")
        out = []
        look = "admission_signer_*.log, admission_coordinator.log, owner_assigner_*.log; restart the role (stateless but for its key)"
        q = next((it for it in items if it["name"] == "admission quorum"), None)
        if q is not None:
            f = q["facts"]
            up, n, need = int(f["answering"]), int(f["signers"]), int(f["needed"])
            down = [it["name"] for it in items if it["name"].startswith("signer:") and (it.get("facts") or {}).get("healthz") != 200]
            if up < need:
                out.append(_f("admission quorum", True, f"ADMISSION QUORUM LOST: {up} of {n} signers answer ({need} needed): nobody "
                                                        f"can be admitted; down: {down}", look))
            else:
                out.append(_f("admission quorum", up < n, f"{up} of {n} admission signers answer (down: {down}): admissions pass "
                                                          "with no signer to spare", look, severity="warn"))
        for it in items:
            f = it.get("facts") or {}
            if it["name"] == "admission coordinator":
                out.append(_f("admission coordinator", f.get("healthz") != 200,
                              f"the admission coordinator ({f.get('url')}) does not answer /healthz ({f.get('healthz')}): no learner can join", look))
            elif it["name"].startswith("assigner:"):
                if it["state"] == UNKNOWN or f.get("status_age_s") is None:
                    out.append(Finding(it["name"], NODATA))
                else:
                    out.append(_f(it["name"], float(f["status_age_s"]) > self.p["stale_s"],
                                  f"{it['name']}: its status file is {float(f['status_age_s']):.0f} s old: owner slots are not moved "
                                  "when an owner host dies", look))
            elif it["name"].startswith("ownership:"):
                if f.get("alive") is None:
                    out.append(Finding(it["name"], NODATA))
                else:
                    out.append(_f(it["name"], f.get("alive") is False, f"{it['name']}: its process is gone", look))
        return out or [Finding("validators", NODATA)]


# ------------------------------------------------------------------------------------------- 10
class CanaryLearner(Alarm):
    number, name = 10, "canary_learner_no_step_bad_loss_or_checkpoint_alert"
    condition = ("for each learner of the operator's own: no new training step for {no_step_s:g} s (timed by this watcher); "
                 "OR its trunk health is offers_refused (but not when only the round cohort left it out on a minority of its "
                 "fragments) / offers_unmerged / trunk_stalled, or its control health is not ok; "
                 "OR a LEGACY_TRUNK_CHECKPOINT_ALERT, digest_mismatch, install_failed or NaN-loss line; OR its supervisor "
                 "ended; OR a validation loss more than {val_spike:g} above the median of its previous evaluations")
    params = {"no_step_s": 600.0, "val_spike": 0.5, "quiet_s": 900.0}
    hold_s, clear_s = 0.0, 0.0
    _VAL = re.compile(r'CANON_VAL_EVAL.*?"(?:val_loss|loss|mean_loss)": ([0-9.]+)')
    _BAD_LINE = re.compile(r"LEGACY_TRUNK_CHECKPOINT_ALERT|digest_mismatch|install_failed|\"loss\": (?:NaN|nan|Infinity|inf)")

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.steps: dict[str, tuple[Any, float]] = {}
        self.ev = _Events()
        self.vals: dict[str, list[float]] = {}
        self.spike: dict[str, tuple[float, str]] = {}

    def evaluate(self, snap: dict) -> list[Finding]:
        now = snap["now"]
        stepped: set[str] = set()
        for src, ln in _lines(snap, "learner:"):
            name = src[len("learner:"):]
            if "NATIVE_TRAIN_STEP" in ln:
                stepped.add(name)
            if self._BAD_LINE.search(ln):
                self.ev.see(name, now, ln[:200])
            m = self._VAL.search(ln)
            if m:
                v = float(m.group(1))
                prev = self.vals.setdefault(name, [])
                if len(prev) >= 2:
                    base = sorted(prev[-8:])[len(prev[-8:]) // 2]
                    if v > base + self.p["val_spike"]:
                        self.spike[name] = (now, f"validation loss {v:.3f} against a median of {base:.3f} over its last {len(prev[-8:])} evaluations")
                prev.append(v)
        out = []
        look = "that learner's volume/logs/rank0.log and supervisor.log; status home (refused by reason); status relay"
        for it in _items(snap, "learner"):
            f = it.get("facts") or {}
            name = it["name"]
            if "steps_in_tail" not in f:
                out.append(Finding(f"learner {name}", NODATA))
                continue
            key = (f.get("step"), f.get("steps_in_tail"), f.get("status_steps"))
            prev = self.steps.get(name)
            if prev is None or prev[0] != key or name in stepped:
                self.steps[name] = (key, now)
            idle = now - self.steps[name][1]
            if f.get("supervisor_exit"):
                out.append(_f(f"learner {name} stepping", True, f"learner {name}: its supervisor ENDED: {str(f['supervisor_exit'])[:160]}", look))
            else:
                out.append(_f(f"learner {name} stepping", idle >= self.p["no_step_s"],
                              f"learner {name}: no training step for {idle:.0f} s (last step {f.get('step')})", look))
            ts = f.get("trunk_state")
            cs = (f.get("control_health") or {}).get("state")
            # refused ONLY by the round cohort on a minority of fragments is by design (collect.cohort_only_refusal)
            bad_ts = ts in ("offers_refused", "offers_unmerged", "trunk_stalled") and not f.get("refusal_is_cohort_only")
            bad_cs = bool(cs) and cs not in ("ok", "operator_pause")     # a paused run holds its learners by design
            bad_ts = bad_ts or bool(f.get("offers_stalled"))
            out.append(_f(f"learner {name} health", bad_ts or bad_cs,
                          f"learner {name}: " + (f"its offers are NOT being merged (trunk health {ts!r}, refused: "
                                                  f"{','.join(f.get('refused_reasons') or []) or '-'}, last merge "
                                                  f"{f.get('last_merge_age_s')} s ago)" if bad_ts else f"its control health is {cs!r}"),
                          look, facts={"trunk_state": ts, "control_state": cs}))
            act = self.ev.active(name, now, self.p["quiet_s"])
            out.append(_f(f"learner {name} lines", act is not None, f"learner {name}: {act}", look))
            sp = self.spike.get(name)
            out.append(_f(f"learner {name} validation loss", sp is not None and now - sp[0] < self.p["quiet_s"],
                          f"learner {name}: {sp[1] if sp else ''}", "the fleet's loss: compare with another learner before pausing the run"))
        return out or [Finding("canary learner", NODATA)]


ALL = (ControlHead, RelayAuthority, ControlStore, DiskFree, FragmentHalted, TrunkProgress, ExpertLane, CorpusServing,
       AdmissionQuorum, CanaryLearner)


def build(overrides: Optional[dict] = None) -> list[Alarm]:
    """The ten alarms; ``overrides`` = {"<alarm name or number>.<param>": value}."""
    per: dict[str, dict] = {}
    for k, v in (overrides or {}).items():
        a, _, p = str(k).partition(".")
        per.setdefault(a, {})[p] = v
    out = []
    used = set()
    for cls in ALL:
        kw = {}
        for key in (cls.name, str(cls.number)):
            if key in per:
                kw.update(per[key])
                used.add(key)
        out.append(cls(**kw))
    unknown = set(per) - used
    if unknown:
        raise KeyError(f"no alarm named {sorted(unknown)} (alarms: {[c.name for c in ALL]})")
    return out
