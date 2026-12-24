#!/usr/bin/env python3
"""One status command per role, and one for the fleet.  Read-only.

    python -m ops.launch.fine3.opswatch.status <role> --work-dir W [--pin-dir P] [--learner-work L ...] [--json]
    python -m ops.launch.fine3.opswatch.status <role> --sources FILE.json [--json]
    python -m ops.launch.fine3.opswatch.status fleet  --work-dir W ... | --sources F | --from-json a.json b.json ...

roles: relay, store, home, owner, validator, data, learner, disk, memory, fleet.

Exit codes (for scripts): 0 healthy, 1 degraded, 2 failing, 3 unknown (a signal could not be read; absence
of data is never reported as healthy and is never a failure by itself).

``fleet`` answers seven questions from signals that exist today: is every fragment publishing; is every owner
slot folding; is every relay holding its authority and serving; are learners' offers being MERGED; is the
control store healthy; disk and memory headroom per role; when does the first certificate or key expire.

Roles on several hosts: run ``status <role> --sources <that host's file> --json`` on each host and hand the
documents to ``status fleet --from-json``; a role nobody reported is shown as NOT LOOKED AT.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Optional

from . import collect, sources
from .common import DEGRADED, EXIT, FAILING, HEALTHY, UNKNOWN, fmt_age, item, role_doc, worst

ROLES = ("relay", "store", "home", "owner", "validator", "data", "learner", "disk", "memory")
MARK = {HEALTHY: "ok", DEGRADED: "DEGRADED", FAILING: "FAILING", UNKNOWN: "UNKNOWN"}


def _gib(n: Any) -> str:
    return "?" if not isinstance(n, (int, float)) else f"{n / float(1 << 30):.2f}GiB"


def _facts_line(role: str, it: dict) -> str:
    f = it.get("facts") or {}
    if role == "relay":
        if "endpoint" not in f:
            return ""
        rc = f.get("refusal_counters") or {}
        top = ", ".join(f"{k}={v:.0f}" for k, v in sorted(rc.items(), key=lambda kv: -kv[1])[:4])
        return (f"endpoint={f.get('endpoint')} serving={f.get('serving')} authority={f.get('authority')} "
                f"peers={f.get('connected_peers')} open_rounds={f.get('open_rounds')} head_stale_lines={f.get('head_stale_lines')}"
                + (f" refused[{top}]" if top else ""))
    if role == "store":
        if it["name"] == "quorum":
            return (f"voters={f.get('healthy')}/{f.get('voters')} (quorum {f.get('quorum')}) leader={f.get('leader')} "
                    f"revision={f.get('revision')} db={_gib(f.get('db_size_bytes_max'))} of quota {_gib(f.get('quota_bytes'))} "
                    f"alarms={f.get('alarms') or 'none'} compacted={f.get('compacted')} compact_revision={f.get('compact_revision', '?')} "
                    f"auto_compaction={f.get('auto_compaction')} replay_archive_keys={f.get('replay_archive_keys', '?')} keys={f.get('keys_total', '?')}")
        return (f"health={f.get('health')} leader={f.get('is_leader')} db={_gib(f.get('db_size_bytes'))} "
                f"in_use={_gib(f.get('db_in_use_bytes'))} revision={f.get('revision')}")
    if role == "home":
        if "fragments" not in f:
            return ""
        frs = f["fragments"]
        ages = [x["age_s"] for x in frs if x.get("age_s") is not None]
        stopped = [x["fragment"] for x in frs if x.get("stopped")]
        ref = f.get("offers_refused_by_reason") or {}
        return (f"started={f.get('started')} lease_held={f.get('lease_held')} term={f.get('term')} fragments={len(frs)} "
                f"versions={min([x['version'] for x in frs], default='?')}..{max([x['version'] for x in frs], default='?')} "
                f"updates={sum(x['updates'] for x in frs)} stopped={stopped or 'none'} "
                f"oldest_newest_version={fmt_age(max(ages)) if ages else '?'} cadence={f.get('cadence_s')}s "
                f"rss={_gib(f.get('rss_bytes'))} refused={json.dumps(ref, sort_keys=True) if ref else 'none'}")
    if role == "owner":
        if "phase" not in f:
            return ""
        fenced_n = float(f.get("quarantine_evidence_fenced") or 0.0)
        return (f"phase={f.get('phase')} fenced={f.get('fenced')} term={f.get('term')} status_age={fmt_age(f.get('status_age_s'))} "
                f"folds_since_this_start={f.get('folds_since_this_start')} folds_replayed_at_start={f.get('folds_replayed_at_start')} "
                f"folds_all={f.get('folds_all')} evidence_received={f.get('evidence_received')} "
                f"verified={f.get('owner_guard_verified', 0)} admitted={f.get('evidence_admitted', 0)} "
                f"quarantine_evidence_fenced={fenced_n:.0f} unchanged_digest={f.get('unchanged_digest_versions', 0)} "
                f"rekeys={f.get('keyframe_version_steps', 0)} rss={_gib(f.get('rss_bytes'))} "
                f"dropped={json.dumps(f.get('rows_dropped_by_reason')) if f.get('rows_dropped_by_reason') else 'none'}")
    if role == "learner":
        if "step" not in f:
            return ""
        return (f"step={f.get('step')} loss={f.get('loss')} trunk={f.get('trunk_state')} "
                f"offers_merged={f.get('offers_merged', '?')} last_merge_age={fmt_age(f.get('last_merge_age_s'))} "
                f"refused_by_reason={f.get('offers_refused_by_reason') or f.get('refused_reasons') or 'none'} installs={f.get('trunk_installs_update')} "
                f"last_step_age={fmt_age(f.get('last_step_age_s', f.get('rank_log_age_s')))} free={f.get('free_gib') and round(f['free_gib'], 1)}GiB")
    if role == "disk":
        return f"free={f.get('free_gib')}GiB floor={f.get('floor_gib')}GiB path={f.get('path')}"
    if role == "memory":
        return f"pid={f.get('pid')} rss_with_children={_gib(f.get('rss_bytes_with_children'))}"
    keep = {k: v for k, v in f.items() if isinstance(v, (int, float, str, bool)) or v is None}
    return " ".join(f"{k}={v}" for k, v in list(keep.items())[:8])


def render_role(doc: dict) -> str:
    out = [f"{doc['role'].upper():<10} {MARK[doc['state']]}"]
    for it in doc["items"]:
        line = f"  {MARK[it['state']]:<9} {it['name']}"
        facts = _facts_line(doc["role"], it)
        if facts:
            line += "  " + facts
        out.append(line)
        for w in it["why"]:
            out.append(f"            - {w}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------- fleet
def fleet_answers(docs: dict, inv: Optional[dict]) -> list[dict]:
    """The seven answers, each {question, state, answer, why[]} from the role documents."""
    ans = []

    def add(q: str, state: str, answer: str, why: list) -> None:
        ans.append({"question": q, "state": state, "answer": answer, "why": why})

    # 1 fragments publishing
    d = docs.get("home")
    if d is None:
        add("every fragment publishing", UNKNOWN, "not looked at (no home status given)", [])
    else:
        frs = [f for it in d["items"] for f in (it.get("facts") or {}).get("fragments") or []]
        expected = d.get("fragments_expected")
        stopped = [f["fragment"] for f in frs if f["stopped"]]
        ages = [f["age_s"] for f in frs if f.get("age_s") is not None]
        cad = next((it["facts"].get("cadence_s") for it in d["items"] if (it.get("facts") or {}).get("cadence_s")), None)
        never = [f["fragment"] for f in frs if not f["updates"] and not f["sealed"]]
        why = [w for it in d["items"] for w in it["why"]]
        state = d["state"]
        text = (f"{len(frs)} of {expected if expected is not None else '?'} fragments answer; stopped: {stopped or 'none'}; "
                f"without an UPDATE so far: {never or 'none'}; newest version age: "
                + (f"oldest {fmt_age(max(ages))}, youngest {fmt_age(min(ages))}" if ages else
                   "not on the status page (the watcher times version changes itself)")
                + f"; sealed cadence: {str(cad) + ' s' if cad else 'not found'}")
        add("every fragment publishing", state, text, why)
    # 2 owner slots folding
    d = docs.get("owner")
    if d is None:
        add("every owner slot folding", UNKNOWN, "not looked at", [])
    else:
        slots = [it for it in d["items"] if "phase" in (it.get("facts") or {})]
        zero = [it["name"] for it in slots if not it["facts"].get("folds_all")]
        text = "; ".join(f"{it['name'].split('/')[-1]}: {it['facts']['folds_since_this_start']} since start + "
                         f"{it['facts']['folds_replayed_at_start']} replayed, status {fmt_age(it['facts']['status_age_s'])} old"
                         for it in slots) or "no slot status read"
        state = d["state"]
        why = [w for it in d["items"] for w in it["why"]]
        if zero and state == HEALTHY:
            state = DEGRADED
            why.append(f"no fold at all yet on {zero} (a learner's first evidence leaves at its step 36 or later; "
                       "still zero after an hour of stepping learners is the silent expert-lane failure)")
        add("every owner slot folding", state, text, why)
    # 3 relays
    d = docs.get("relay")
    if d is None:
        add("every relay holding authority and serving", UNKNOWN, "not looked at", [])
    else:
        rs = [it for it in d["items"] if "endpoint" in (it.get("facts") or {})]
        text = "; ".join(f"{it['name']}: serving={it['facts'].get('serving')} authority={it['facts'].get('authority')}" for it in rs)
        add("every relay holding authority and serving", d["state"], text or "no relay read", [w for it in d["items"] for w in it["why"]])
    # 4 offers merged
    d, dh = docs.get("learner"), docs.get("home")
    refused = (dh or {}).get("offers_refused_by_reason") or {}
    if d is None or all("step" not in (it.get("facts") or {}) for it in d["items"]):
        text = ("no learner of the operator's own was read (per-learner merges are only in a learner's own files: the homes' "
                "page has no per-learner field); fleet-wide refusals at the homes by reason: "
                + (json.dumps(refused, sort_keys=True) if refused else ("none" if dh else "not read")))
        add("learners' offers being merged", UNKNOWN, text, [])
    else:
        rows, why = [], []
        for it in d["items"]:
            f = it.get("facts") or {}
            if "step" not in f:
                continue
            rows.append(f"{it['name']}: merged={f.get('offers_merged', 'not counted in its log')} "
                        f"refused_by_reason={f.get('offers_refused_by_reason') or f.get('refused_reasons') or 'none'} "
                        f"last_merge={fmt_age(f.get('last_merge_age_s'))} ago "
                        f"trunk={f.get('trunk_state')}")
            why.extend(it["why"])
        text = "; ".join(rows) + "; at the homes, refused by reason (all learners): " + (json.dumps(refused, sort_keys=True) if refused else "none")
        add("learners' offers being merged", d["state"], text, why)
    # 5 control store
    d = docs.get("store")
    if d is None:
        add("control store healthy", UNKNOWN, "not looked at", [])
    else:
        q = next((it for it in d["items"] if it["name"] == "quorum"), None)
        f = (q or {}).get("facts") or {}
        text = (f"{f.get('healthy')} of {f.get('voters')} voters healthy (quorum {f.get('quorum')}); leader {f.get('leader')}; "
                f"database {_gib(f.get('db_size_bytes_max'))} of quota {_gib(f.get('quota_bytes'))}; alarms {f.get('alarms') or 'none'}; "
                f"revision {f.get('revision')}; compacted {f.get('compacted')} (compact revision {f.get('compact_revision', '?')}, "
                f"auto compaction {f.get('auto_compaction')})") if q else "no voter read"
        add("control store healthy", d["state"], text, [w for it in d["items"] for w in it["why"]])
    # 6 headroom
    dd, dm = docs.get("disk"), docs.get("memory")
    if dd is None and dm is None:
        add("disk and memory headroom", UNKNOWN, "not looked at", [])
    else:
        parts = [f"{it['name']}: {it['facts'].get('free_gib')} GiB free (floor {it['facts'].get('floor_gib')})"
                 for it in (dd or {}).get("items", []) if "path" in (it.get("facts") or {})]
        mem = [f"{it['name']} {_gib(it['facts'].get('rss_bytes_with_children'))}" for it in (dm or {}).get("items", [])
               if (it.get("facts") or {}).get("rss_bytes_with_children") is not None]
        add("disk and memory headroom", (dd or {}).get("state", UNKNOWN), "; ".join(parts) + " | resident memory: " + (", ".join(mem) or "not read"),
            [w for it in (dd or {}).get("items", []) for w in it["why"]])
    # 7 expiry
    if inv is None:
        add("certificate and key expiry", UNKNOWN, "not looked at (give --work-dir, or run the inventory command)", [])
    else:
        s = inv.get("soonest")
        state = {0: HEALTHY, 1: DEGRADED, 2: FAILING, 3: UNKNOWN}[int(inv["exit_code"])]
        bad = [f"{r['state']}: {r['kind']} {r['name']} [{r['path']}]" for r in inv["rows"] if r["state"] in ("EXPIRED", "EXPIRES-SOON")][:8]
        text = (f"{len(inv['rows'])} credentials; soonest: {s['kind']} {s['name']} in {fmt_age(s['left_s'])}" if s else
                f"{len(inv['rows'])} credentials, none with an expiry")
        add("certificate and key expiry", state, text, bad + [f"not read: {u}" for u in inv.get("unreadable", [])][:4])
    return ans


def collect_fleet(src: dict, *, verify_data: bool = False, warn_days: float = 7.0) -> dict:
    docs = {}
    for role in ROLES:
        if role == "data":
            docs[role] = collect.collect_data(src, verify=verify_data)
        elif role == "home":
            docs[role] = collect.collect_homes(src)
        else:
            docs[role] = collect.COLLECTORS[role](src)
    inv = None
    run = src.get("run") or {}
    if run.get("work_dir"):
        try:
            from .inventory import inventory

            inv = inventory(run["work_dir"], pin_dir=run.get("pin_dir"),
                            learner_works=[l["work_dir"] for l in src.get("learners") or []], warn_days=warn_days)
        except Exception as exc:  # noqa: BLE001
            inv = None
            docs["inventory_error"] = role_doc("inventory", [item("inventory", UNKNOWN, [f"not read: {type(exc).__name__}: {exc}"])])
    return fleet_doc(docs, inv, sealed=src.get("sealed") or {})


def fleet_doc(docs: dict, inv: Optional[dict], *, sealed: Optional[dict] = None) -> dict:
    answers = fleet_answers(docs, inv)
    states = [a["state"] for a in answers]
    return {"schema": "opswatch-fleet-status-v1", "checked_at": time.time(), "state": worst(states), "answers": answers,
            "roles": docs, "sealed": sealed or {},
            "inventory": None if inv is None else {k: inv[k] for k in ("exit_code", "soonest", "counts", "unreadable")}}


def render_fleet(doc: dict) -> str:
    out = [f"FLEET {MARK[doc['state']]}  ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(doc['checked_at']))})", ""]
    for i, a in enumerate(doc["answers"], 1):
        out.append(f"{i}. {a['question']}: {MARK[a['state']]}")
        out.append(f"     {a['answer']}")
        for w in a["why"][:12]:
            out.append(f"     - {w}")
    out.append("")
    for role, d in doc["roles"].items():
        if isinstance(d, dict) and "items" in d:
            out.append(render_role(d))
    out.append("")
    out.append(f"RESULT fleet={MARK[doc['state']]} exit={EXIT[doc['state']]} "
               + " ".join(f"{a['question'].split()[0]}..={MARK[a['state']]}" for a in doc["answers"]))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("role", choices=ROLES + ("fleet",))
    ap.add_argument("--work-dir")
    ap.add_argument("--pin-dir")
    ap.add_argument("--learner-work", action="append", default=[])
    ap.add_argument("--sources")
    ap.add_argument("--from-json", nargs="+", default=[], help="fleet: role documents written by `status <role> --json` on each host")
    ap.add_argument("--floor", action="append", default=[], type=lambda s: tuple(s.split("=", 1)), metavar="ROLE=GIB",
                    help="free-space floor of a volume whose role name contains ROLE (or 'all')")
    ap.add_argument("--verify-data", action="store_true", help="data/fleet: also run the launcher's verify-canon-servers")
    ap.add_argument("--warn-days", type=float, default=7.0)
    ap.add_argument("--print-sources", action="store_true", help="print the sources document that would be read, and stop")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.role == "fleet" and a.from_json:
        docs: dict[str, Any] = {}
        inv = None
        for p in a.from_json:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("schema") == "opswatch-inventory-v1":
                inv = d
            elif d.get("schema") == "opswatch-role-status-v1":
                if d["role"] in docs:    # the same role reported by several hosts: one document, all items
                    docs[d["role"]]["items"].extend(d["items"])
                    docs[d["role"]]["state"] = worst(i["state"] for i in docs[d["role"]]["items"])
                    for k in ("offers_refused_by_reason",):
                        if isinstance(d.get(k), dict):
                            merged = dict(docs[d["role"]].get(k) or {})
                            for rk, rv in d[k].items():
                                merged[rk] = merged.get(rk, 0) + rv
                            docs[d["role"]][k] = merged
                else:
                    docs[d["role"]] = d
            else:
                raise SystemExit(f"{p}: neither a role status nor an inventory document")
        doc = fleet_doc(docs, inv)
    else:
        src = sources.resolve(a)
        if a.print_sources:
            print(json.dumps(src, indent=1, sort_keys=True))
            return 0
        if a.role == "fleet":
            doc = collect_fleet(src, verify_data=a.verify_data, warn_days=a.warn_days)
        elif a.role == "data":
            doc = collect.collect_data(src, verify=a.verify_data)
        else:
            doc = collect.COLLECTORS[a.role](src)
    if a.json:
        print(json.dumps(doc, indent=1, sort_keys=True, default=str))
    else:
        print(render_fleet(doc) if a.role == "fleet" else render_role(doc) + f"\nRESULT {doc['role']}={MARK[doc['state']]} exit={EXIT[doc['state']]}")
    return EXIT[doc["state"]]


if __name__ == "__main__":
    sys.exit(main())
