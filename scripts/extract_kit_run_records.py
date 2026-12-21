#!/usr/bin/env python3
"""Read-only extraction of the guard-relevant records of an ended ONE-MACHINE document run (the CPU kit):
the signed offer headers kept by the trunk check's offer store, the relays' committed version records (the
norm each accepted lane was screened with, `n_used`, and its clip scale), the homes' guard refusal lines and
each learner's learning rate per step. The result goes to stdout as one JSON document.

usage: extract_kit_run_records.py <work dir> <offer store dir> <learner work dir> [<learner work dir> ...]

The relays must have stopped (their stores are copied to a temporary directory and read there).
"""
import glob
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile


def main() -> int:
    work, store, learners = sys.argv[1], sys.argv[2], sys.argv[3:]
    out = {"run_dir": os.path.basename(work.rstrip("/")), "offers": [], "learners": {}, "accepted_rows": [],
           "home_refusal_lines": [], "homes_history_keys": {}}
    for p in sorted(glob.glob(os.path.join(store, "offers", "f*", "*.json"))):
        e = json.loads(json.load(open(p))["envelope_json"])
        auth = json.loads((e.get("_learner_auth") or {}).get("x-mesh-trunk-node-auth") or "{}")
        out["offers"].append({
            "offer_id": e["offer_id"], "fragment_id": e["fragment_id"], "version": e["version"], "node_id": e["node_id"],
            "c_steps": e["c_steps"], "c_tokens": e["c_tokens"], "nominal_sequence": e.get("nominal_sequence"),
            "signed": bool(auth.get("sig_hex")) and bool(auth.get("scalars_bound")),
            "lanes": [{k: l.get(k) for k in ("cls", "g_norm", "e_norm", "fresh_bytes", "debt_bytes")} for l in e["lanes"]],
        })
    tmp = tempfile.mkdtemp()
    try:
        seen = set()
        for rd in sorted(glob.glob(os.path.join(work, "volumes", "relay-*"))):
            for name in ("backbone.sqlite", "backbone.sqlite-wal", "backbone.sqlite-shm"):
                if os.path.exists(os.path.join(rd, name)):
                    shutil.copy(os.path.join(rd, name), os.path.join(tmp, name))
            db = sqlite3.connect(os.path.join(tmp, "backbone.sqlite"))
            for f, v, text in db.execute("SELECT fragment_id, version, record_json FROM trunk_versions WHERE committed=1"):
                rec = json.loads(text)
                for c in rec.get("contributors") or ():
                    for cls, pc in (c.get("per_class") or {}).items():
                        key = (int(f), int(v), str(c.get("offer_id")), str(cls))
                        if key in seen:
                            continue
                        seen.add(key)
                        out["accepted_rows"].append({
                            "fragment_id": int(f), "version": int(v), "offer_id": str(c.get("offer_id")),
                            "disposition": str(c.get("disposition")), "cls": str(cls),
                            "n_used": (pc or {}).get("n_used"), "clip_scale": (pc or {}).get("clip_scale"),
                            "reason": str(c.get("reason") or "")})
            db.close()
            for name in os.listdir(tmp):
                os.remove(os.path.join(tmp, name))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for p in sorted(glob.glob(os.path.join(work, "trunk-home-*.log"))):
        with open(p, errors="replace") as fh:
            for ln in fh:
                if "TRUNK_GUARD_REFUSED" in ln:
                    out["home_refusal_lines"].append({"home": os.path.basename(p), "line": ln.rstrip()[:400]})
    for p in sorted(glob.glob(os.path.join(work, "trunk_home_state", "home-*", "guard_state.json"))):
        gs = json.load(open(p))
        out["homes_history_keys"][os.path.basename(os.path.dirname(p))] = len((gs.get("norm_tracker") or {}).get("history") or {})
    step_re = re.compile(r"^NATIVE_TRAIN_STEP (\{.*\})\s*$")
    for lw in learners:
        steps = []
        with open(os.path.join(lw, "volume", "logs", "rank0.log"), errors="replace") as fh:
            for ln in fh:
                m = step_re.match(ln)
                if m:
                    try:
                        s = json.loads(m.group(1))
                    except ValueError:
                        continue
                    steps.append({"step": s.get("step", s.get("batch_id")), "lr": s.get("lr"), "loss": s.get("loss"),
                                  "tokens": (s.get("data_pos") or {}).get("tokens")})
        out["learners"][os.path.basename(lw.rstrip("/"))] = steps
    json.dump(out, sys.stdout, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
