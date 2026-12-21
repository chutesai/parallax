#!/usr/bin/env python3
"""Read-only extraction of the guard-relevant records of an ended run (one core, no GPU, nothing written
on the host: the result goes to stdout as one JSON document).

Usage on the control host:  nice python3 extract_run_records.py <ended run dir> <trunk check dir> <learner log dir>
"""
import glob
import json
import os
import re
import sys


def main() -> int:
    run_dir, check_dir, learner_dir = sys.argv[1:4]
    out = {"run_dir": run_dir, "homes": {}, "offers": [], "learner_steps": [], "home_refusal_lines": []}
    for h in (0, 1, 2):
        sdir = os.path.join(run_dir, "trunk_home_state", f"home-{h}")
        gs = json.load(open(os.path.join(sdir, "guard_state.json")))
        ledger = []
        with open(os.path.join(sdir, "guard_ledger.jsonl")) as fh:
            for ln in fh:
                r = json.loads(ln)
                for e in r["entries"]:
                    ledger.append({"fragment_id": r["fragment_id"], "version": r["version"], "cls": r["cls"],
                                   "offer_id": e["offer_id"], "clip_scale": e["clip_scale"], "weight": e["weight"],
                                   "identity": e["identity"]})
        out["homes"][str(h)] = {
            "norm_tracker": gs.get("norm_tracker"),
            "reputation": gs.get("reputation"),
            "young_ramp": gs.get("young_ramp"),
            "observed_upto": gs.get("observed_upto"),
            "guard_state_mtime": os.path.getmtime(os.path.join(sdir, "guard_state.json")),
            "ledger_entries": ledger,
        }
        with open(os.path.join(run_dir, f"trunk-home-{h}.log"), errors="replace") as fh:
            for ln in fh:
                if "TRUNK_GUARD_REFUSED" in ln or "guard_" in ln and "ALARM" in ln:
                    out["home_refusal_lines"].append({"home": h, "line": ln.rstrip()[:400]})
    for p in sorted(glob.glob(os.path.join(check_dir, "offer_store", "offers", "f*", "*.json"))):
        d = json.load(open(p))
        e = json.loads(d["envelope_json"])
        out["offers"].append({
            "offer_id": e["offer_id"], "fragment_id": e["fragment_id"], "version": e["version"],
            "node_id": e["node_id"], "incarnation": e["incarnation"], "term": e.get("term"),
            "c_steps": e["c_steps"], "c_tokens": e["c_tokens"], "step_s": e.get("step_s"),
            "density": e.get("density"), "nominal_sequence": e.get("nominal_sequence"),
            "nominal_tokens_per_step": e.get("nominal_tokens_per_step"),
            "stored_mtime": os.path.getmtime(p),
            "lanes": [{k: l.get(k) for k in ("cls", "g_norm", "e_norm", "fresh_bytes", "debt_bytes", "density")}
                      for l in e["lanes"]],
        })
    step_re = re.compile(r"^NATIVE_TRAIN_STEP (\{.*\})\s*$")
    with open(os.path.join(learner_dir, "volume", "logs", "rank0.log"), errors="replace") as fh:
        for ln in fh:
            m = step_re.match(ln)
            if m:
                try:
                    s = json.loads(m.group(1))
                except ValueError:
                    continue
                out["learner_steps"].append({"step": s.get("step"), "lr": s.get("lr"), "loss": s.get("loss"),
                                             "tokens": s.get("window_tokens"), "step_s": s.get("step_s"),
                                             "rewarm": s.get("trunk_rewarm_scale")})
    json.dump(out, sys.stdout, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
