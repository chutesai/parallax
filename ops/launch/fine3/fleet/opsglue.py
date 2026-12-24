#!/usr/bin/env python3
"""The deployment kit's side of the operations lane (`ops/launch/fine3/opswatch/`, `go_no_go.py`, `pause_run.py`).

On a host (run by the kit through its transport, or by a unit; the release's interpreter):

    python -m ops.launch.fine3.fleet.opsglue host-status --plan PLAN --host H     the operations lane's status
        commands for the roles of THIS host, one JSON line
    python -m ops.launch.fine3.fleet.opsglue pause-here  --plan PLAN --pages F pause|resume|status [--seed-file S]
        the tree's pause tool on the host where the operator key is, with every home's status page handed to it
        (a home's page answers on loopback of its own host only)

On the operator's machine (registered in `fleetctl`): `status` (the unit table beside the seven answers of the
operations lane), `pause`, `resume`, `gate`.

What the operations lane reads is LOCAL to a host: log files, status files, loopback pages. So nothing here opens
a port: each host looks at itself (the watcher is a unit of every host, `ops-watch`), and the operator's
machine collects what the hosts say through the same transport as everything else.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ops.launch.fine3.fleet import plan as PL  # noqa: E402

WATCH_INTERVAL_S = 30
HOST_ROLES = ("relay", "store", "home", "owner", "validator", "data", "disk")
MARK = {"healthy": "ok", "degraded": "DEGRADED", "failing": "FAILING", "unknown": "UNKNOWN"}


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- paths on a host
def ops_dir(plan: dict) -> str:
    return plan["paths"]["var"] + "/opswatch"


def sources_path(plan: dict) -> str:
    return ops_dir(plan) + "/sources.json"


def alarms_log(plan: dict) -> str:
    """Where the watcher of a host writes its events (one JSON line each) and a HEARTBEAT line a look."""
    return plan["paths"]["log"] + "/opswatch_alarms.log"


def unit_log_path(plan: dict, unit: str) -> str:
    """The file that holds what a unit wrote: the shim's own log under a prefix; on a real host the journal is not
    a file, so `fleetctl status` writes the unit's last lines here before the status commands read them."""
    base = unit[:-len(".service")] if unit.endswith(".service") else unit
    p = plan["paths"]
    return f"{p['log']}/{base}.log" if p["prefix"] else f"{ops_dir(plan)}/{base}.log"


# ------------------------------------------------------------------------------------------- sources of ONE host
def host_sources(plan: dict, host: str) -> dict:
    """The operations lane's "sources" document (opswatch-sources-v1) for the roles the plan puts on this host.
    Built ON the host: it looks for the files that are there (owner slot status files, the roles' own logs)."""
    from ops.launch.fine3.opswatch import sources as S  # noqa: PLC0415

    p, P = plan["paths"], plan["ports"]
    work, state = Path(p["work"]), Path(p["state"])
    info = _json(work / "cluster_info.json") or {}
    einfo = _json(work / "etcd_info.json") or {}
    ro = S.sealed_run_object(work / "run" / "run-object.cbor")
    ca = str(work / "pki" / "tls_ca.crt")
    cc_dir = work / "pki" / "control_client"
    cc_cert = next(iter(sorted(cc_dir.glob("*.crt"))), None) if cc_dir.is_dir() else None
    cc_key = next(iter(sorted(cc_dir.glob("*.key"))), None) if cc_dir.is_dir() else None
    ulog = lambda inst: unit_log_path(plan, PL.unit_name(plan, inst))  # noqa: E731

    def first(*cands) -> str:
        return next((str(c) for c in cands if Path(c).is_file()), str(cands[-1]))

    src: dict = {"schema": S.SCHEMA, "layout": "fleet-kit-host", "host": host,
                 "run": {"work_dir": str(work), "pin_dir": p["pin_dir"], "run_object": str(work / "run" / "run-object.cbor"),
                         "run_id": info.get("run_id") or (ro or {}).get("run_id")},
                 "sealed": S.sealed_values(ro)}
    mine = [r for r in plan["relays"] if r["host"] == host]
    if mine:
        src["relays"] = {"launcher_log": ulog(f"relay:{mine[0]['index']}"), "ca": ca,
                         "cert": str(cc_cert) if cc_cert else None, "key": str(cc_key) if cc_key else None,
                         "relays": [{"name": f"relay-{r['index']}", "endpoint": f"{r['trusted_ip']}:{r['backbone_port']}",
                                     "log": first(work / f"relay-{r['index']}.log", work / "logs" / f"relay-{r['index']}.log", ulog(f"relay:{r['index']}")),
                                     "volume": str(work / "volumes" / f"relay-{r['index']}")} for r in mine]}
    voters = [v for v in plan["voters"] if v["host"] == host]
    if voters:
        src["store"] = {"endpoints": [v["client_url"] for v in plan["voters"]], "ca": ca,
                        "cert": str(cc_cert) if cc_cert else None, "key": str(cc_key) if cc_key else None,
                        "cluster_id_hex": einfo.get("cluster_id_hex"), "quota_bytes": einfo.get("quota_backend_bytes"),
                        "data_dirs": [str(state / "voter" / "etcd" / v["name"]) for v in voters],
                        "metrics_urls": [v["metrics_url"] for v in voters], "logs": [ulog(f"voter:{v['index']}") for v in voters]}
    homes = [h for h in plan["homes"] if h["host"] == host]
    if homes:
        hcfg = {int(h.get("home_index", -1)): h for h in (_json(work / "trunk_home_config.json") or {}).get("homes") or []}
        src["homes"] = {"launcher_log": ulog(f"home:{homes[0]['home_index']}"),
                        "n_fragments": (_json(work / "trunk_home_config.json") or {}).get("n_fragments"),
                        "homes": [{"name": f"home-{h['home_index']}", "status_url": f"http://127.0.0.1:{h['status_port']}", "local": True,
                                   "log": first(work / f"trunk-home-{h['home_index']}.log", work / f"home-{h['home_index']}.log", ulog(f"home:{h['home_index']}")),
                                   "state_dir": (hcfg.get(h["home_index"]) or {}).get("state_dir"),
                                   "fragments": list((hcfg.get(h["home_index"]) or {}).get("fragments") or [])} for h in homes]}
    own = [o for o in plan["owners"] if o["host"] == host]
    if own:
        wd = state / "owner_host" / "work"
        slots = [{"name": f"{host}/{st.name[:-len('.status.json')]}", "status_file": str(st),
                  "log": str(st.with_name(st.name[:-len('.status.json')] + ".log"))} for st in sorted(wd.glob("slot_*.status.json"))]
        src["owner"] = {"log": ulog(f"owner-host:{own[0]['index']}"), "slots": slots, "state_dir": p.get("owner_state") or str(state / "owner_state")}
    vals = [v for v in plan["validators"] if v["host"] == host]
    gw = any(g["host"] == host for g in plan["gateways"])
    if vals or gw:
        v: dict = {"threshold": int(plan["validator_quorum"]), "ca": ca, "signers": [], "assigners": [], "ownership": []}
        adm_cli_crt = work / "pki" / "admission" / "admission-coordinator-client.crt"
        adm_cli_key = work / "pki" / "admission" / "admission-coordinator-client.key"
        if gw and adm_cli_crt.is_file() and adm_cli_key.is_file():
            v["cert"], v["key"] = str(adm_cli_crt), str(adm_cli_key)
        for x in vals:
            v["signers"].append({"name": f"signer:{x['id']}", "url": x["signer_url"], "log": ulog(f"admission-signer:{x['id']}")})
            if not x.get("rotated_in"):
                v["assigners"].append({"name": f"assigner:{x['id']}", "status_file": str(state / f"owner_assigner_{x['id']}.status.json"),
                                       "log": ulog(f"owner-assigner:{x['id']}")})
                v["ownership"].append({"name": f"ownership:{x['id']}", "log": ulog(f"ownership-validator:{x['id']}")})
        if gw:
            coord_scheme = "https" if any(str(g.get("admission_url", "")).startswith("https://") for g in plan.get("gateways") or []) else "http"
            v["coordinator"] = {"url": f"{coord_scheme}://127.0.0.1:{P['admission_coordinator']}", "log": ulog("admission-coordinator")}
        v["ca"] = ca
        if ((work / "pki" / "admission" / "admission-coordinator-client.crt").is_file()
                and (work / "pki" / "admission" / "admission-coordinator-client.key").is_file()):
            v["client_cert"] = str(work / "pki" / "admission" / "admission-coordinator-client.crt")
            v["client_key"] = str(work / "pki" / "admission" / "admission-coordinator-client.key")
        elif ((work / "pki" / "control_client" / "control-client.crt").is_file()
              and (work / "pki" / "control_client" / "control-client.key").is_file()):
            v["client_cert"] = str(work / "pki" / "control_client" / "control-client.crt")
            v["client_key"] = str(work / "pki" / "control_client" / "control-client.key")
        src["validator"] = v
    dist = [d for d in plan["dist"] if d["host"] == host]
    if dist:
        src["data"] = {"ca": ca, "sealed_urls": list(plan["sealed"]["block_server_urls"]),
                       "servers": [{"name": f"{host}/canon-{d['kind']}", "url": f"https://127.0.0.1:{d['canon_port']}",
                                    "log": ulog("canon-origin" if d["kind"] == "origin" else f"canon-replica:{d['index']}")} for d in dist],
                       "verify": {"work_dir": str(work), "root_pub": p["root_pin"]}}
    src["disks"] = [{"role": f"{host} data volume", "path": p["var"], "floor_gib": S.DEFAULT_TRUSTED_FLOOR_GIB}]
    return src


def roles_of_sources(src: dict) -> list[str]:
    part = {"relay": "relays", "store": "store", "home": "homes", "owner": "owner", "validator": "validator", "data": "data", "disk": "disks"}
    return [r for r in HOST_ROLES if src.get(part[r])]


def write_sources(plan: dict, host: str) -> str:
    path = Path(sources_path(plan))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(host_sources(plan, host), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return str(path)


def open_alarms(plan: dict) -> dict:
    """What this host's watcher said last: the alarms raised at its newest HEARTBEAT, and how old that line is."""
    log = Path(alarms_log(plan))
    try:
        with log.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - (1 << 20)))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError as exc:
        return {"watcher": "no log", "why": f"{log}: {type(exc).__name__}", "raised": None}
    for ln in reversed(lines):
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("event") == "HEARTBEAT":
            return {"watcher": "running" if time.time() - float(ev.get("ts") or 0) < 4 * WATCH_INTERVAL_S + 60 else "STALE",
                    "heartbeat_age_s": round(time.time() - float(ev.get("ts") or 0), 1), "raised": list(ev.get("alarms_raised") or []),
                    "no_data": list(ev.get("sources_no_data") or [])}
    return {"watcher": "no heartbeat yet", "raised": None}


def cmd_host_status(a) -> int:
    """ON a host: the operations lane's per-role status commands, with this host's interpreter and release."""
    plan = json.loads(Path(a.plan).read_text())
    src_file = write_sources(plan, a.host)
    src = json.loads(Path(src_file).read_text())
    docs, codes = [], {}
    env = dict(os.environ, PYTHONPATH=plan["paths"]["release"], PYTHONDONTWRITEBYTECODE="1")
    cwd = plan["paths"]["release"] if Path(plan["paths"]["release"]).is_dir() else str(_REPO)
    if not Path(plan["paths"]["release"]).is_dir():
        env["PYTHONPATH"] = str(_REPO)
    for role in roles_of_sources(src):
        argv = [sys.executable, "-m", "ops.launch.fine3.opswatch.status", role, "--sources", src_file, "--json"]
        try:
            cp = subprocess.run(argv, capture_output=True, text=True, timeout=float(a.timeout_s), cwd=cwd, env=env)
            at = cp.stdout.find("{")
            doc = json.loads(cp.stdout[at:]) if at >= 0 else None
            codes[role] = cp.returncode
            err = (cp.stderr or cp.stdout).strip()[-200:]
        except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
            doc, err, codes[role] = None, f"{type(exc).__name__}: {exc}", None
        if not (isinstance(doc, dict) and doc.get("schema") == "opswatch-role-status-v1"):
            doc = {"schema": "opswatch-role-status-v1", "role": role, "state": "unknown", "checked_at": time.time(),
                   "items": [{"name": f"{a.host}: status {role}", "state": "unknown", "facts": {},
                              "why": [f"the status command gave no document on {a.host}: {err}"]}]}
        docs.append(doc)
    inv = None
    if a.inventory:
        argv = [sys.executable, "-m", "ops.launch.fine3.opswatch.inventory", "--work-dir", plan["paths"]["work"],
                "--pin-dir", plan["paths"]["pin_dir"], "--also", plan["paths"]["keys"], "--json"]
        try:
            cp = subprocess.run(argv, capture_output=True, text=True, timeout=float(a.timeout_s), cwd=cwd, env=env)
            at = cp.stdout.find("{")
            inv = json.loads(cp.stdout[at:]) if at >= 0 else None
        except (subprocess.TimeoutExpired, ValueError, OSError):
            inv = None
    print("OPS_HOST_STATUS " + json.dumps({"host": a.host, "docs": docs, "exit": codes, "inventory": inv, "sources": src_file,
                                           "alarms": open_alarms(plan)}, sort_keys=True, default=str), flush=True)
    return 0


# ------------------------------------------------------------------------------------------- the watcher unit
def watch_argv(plan: dict, host: str, py: str) -> list[str]:
    """What the unit `ops-watch` of a host runs: the operations lane's watcher on THIS host's sources (written by
    `role_exec` at every start of the unit, `write_sources`), its events in this host's alarm log and, when the inventory names one, posted to a webhook."""
    argv = [py, "-u", "-m", "ops.launch.fine3.opswatch.watch", "--sources", sources_path(plan), "--log", alarms_log(plan),
            "--interval", str(int((plan.get("alarms") or {}).get("interval_s") or WATCH_INTERVAL_S)), "--quiet"]
    hook = str((plan.get("alarms") or {}).get("webhook_url") or "")
    if hook:
        argv += ["--webhook", hook]
    # The watcher's own signed fetch of real blocks at every look is off unless the inventory asks for it
    # (`alarms: {"verify_data": true}`), and then only on a replica host (the fetch signs with the replicas' key):
    # the corpus servers' health pages, deep health and logs are judged either way.
    replica = any(d["host"] == host and d["kind"] == "replica" for d in plan["dist"])
    if not (replica and (plan.get("alarms") or {}).get("verify_data")):
        argv.append("--no-verify-data")
    return argv


WATCH_UNIT_LINES = (
    # the watcher reads every role's logs and status files of its host and writes one file: it runs as its own user
    # with the one capability that lets it READ what other users own, and nothing of the system is writable to it
    "AmbientCapabilities=CAP_DAC_READ_SEARCH",
    "CapabilityBoundingSet=CAP_DAC_READ_SEARCH",
    "ProtectSystem=strict",
    "ProtectHome=yes",
)


def watch_unit_lines(plan: dict) -> list[str]:
    return [*WATCH_UNIT_LINES, f"ReadWritePaths=-{plan['paths']['log']} -{ops_dir(plan)}"]


# ------------------------------------------------------------------------------------------- fleetctl status
def _host_script(plan: dict, host: str, *, real: bool, inventory: bool, timeout_s: float = 60.0) -> str:
    p = plan["paths"]
    lines = [f"mkdir -p {shlex.quote(ops_dir(plan))}; chmod 2775 {shlex.quote(ops_dir(plan))} 2>/dev/null || true"]
    if real:
        # the journal is not a file: the units' last lines, where the status commands look for them
        for u in plan["hosts"][host]["units"]:
            f = shlex.quote(unit_log_path(plan, u["unit"]))
            lines.append(f"journalctl -u {shlex.quote(u['unit'])} -o cat --no-pager -n 5000 > {f}.part 2>/dev/null && mv -f {f}.part {f} || true")
    lines.append(f"\"$PY\" -m ops.launch.fine3.fleet.opsglue host-status --plan {shlex.quote(p['plan'])} --host {shlex.quote(host)} "
                 f"--timeout-s {timeout_s:g}" + (" --inventory" if inventory else ""))
    return "\n".join(lines) + "\n"


def collect(F, ctx, *, inventory: bool = True) -> dict:
    """Every host's role documents (the operations lane's status commands run THERE) and its watcher's word."""
    plan = ctx.plan
    hosts = [h for h in plan["hosts"] if plan["hosts"][h]["units"]]
    cer = plan["ceremony"]

    def one(h: str) -> dict:
        try:
            rc, out = F.rsh(ctx, h, _host_script(plan, h, real=ctx.real(), inventory=inventory and h == cer), timeout=300, check=False, root=True)
        except Exception as exc:  # noqa: BLE001
            rc, out = 255, f"{type(exc).__name__}: {exc}"
        if "OPS_HOST_STATUS " not in out:
            return {"host": h, "error": out.strip()[-240:], "docs": [], "alarms": {"watcher": "not asked", "raised": None}}
        return json.loads(out[out.index("OPS_HOST_STATUS ") + 16:].splitlines()[0])

    with ThreadPoolExecutor(max_workers=6) as ex:
        return {r["host"]: r for r in ex.map(one, hosts)}


def merge(per_host: dict, *, python: str = sys.executable, repo: Path = _REPO) -> dict:
    """The fleet document: `python -m ops.launch.fine3.opswatch.status fleet --from-json <every host's documents>`."""
    with tempfile.TemporaryDirectory(prefix="fleet_status_") as td:
        files = []
        for h, r in sorted(per_host.items()):
            for d in r.get("docs") or []:
                f = Path(td) / f"{h}.{d['role']}.json"
                f.write_text(json.dumps(d))
                files.append(str(f))
            if r.get("inventory"):
                f = Path(td) / f"{h}.inventory.json"
                f.write_text(json.dumps(r["inventory"]))
                files.append(str(f))
        if not files:
            return {"state": "unknown", "answers": [], "roles": {}, "error": "no host gave a status document"}
        cp = subprocess.run([python, "-m", "ops.launch.fine3.opswatch.status", "fleet", "--from-json", *files, "--json"],
                            capture_output=True, text=True, timeout=180, cwd=str(repo),
                            env=dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1"))
        at = cp.stdout.find("{")
        if at < 0:
            return {"state": "unknown", "answers": [], "roles": {}, "error": (cp.stderr or cp.stdout).strip()[-300:]}
        doc = json.loads(cp.stdout[at:])
        doc["exit_code"] = cp.returncode
        return doc


def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def render(plan: dict, rows_by_host: list, per_host: dict, fleet: dict, *, supervisor: str, width: int = 150) -> tuple[list[str], int]:
    """One screen: the seven answers of the operations lane, then the kit's own units by host (every unit that is
    not ok on its own line), the watchers' alarms, and the two result lines. Returns (lines, exit code)."""
    out = [f"FLEET {MARK.get(fleet.get('state'), 'UNKNOWN')}   run {plan['run_name']}   (operations lane's status, run on each host; `--units` lists every unit)"]
    for i, a in enumerate(fleet.get("answers") or [], 1):
        out.append(f"{i}. {MARK.get(a['state'], a['state']):<8} {a['question']}: {_short(a['answer'], width - 50)}")
    # what is not ok, by name (an answer above is cut to one line; the reason of each item is here)
    notok = [(role, it) for role, d in sorted((fleet.get("roles") or {}).items()) if isinstance(d, dict)
             for it in d.get("items") or [] if it.get("state") != "healthy"]
    for role, it in notok[:12]:
        out.append(f"   {MARK.get(it['state'], it['state']):<8} {role} {it['name']}: {_short('; '.join(it.get('why') or []) or 'no reason given', width - 40)}")
    if len(notok) > 12:
        out.append(f"   and {len(notok) - 12} more items not ok (`fleetctl status --json`)")
    if fleet.get("error"):
        out.append(f"   NOT MERGED: {_short(fleet['error'], width)}")
    out.append(f"{'host':<10} {'units ok':<9} {'restarts':<9} {'watcher':<16} alarms (the kit's log tokens; the watcher's raised alarms)")
    bad = 0
    for rows in rows_by_host:
        if not rows:
            continue
        h = rows[0]["host"]
        ok = [r for r in rows if r["state"] == "active" and not r["alarms"]]
        bad += len(rows) - len(ok)
        al = (per_host.get(h) or {}).get("alarms") or {}
        raised = al.get("raised")
        toks = sorted({t for r in rows for t in r["alarms"]})
        out.append(f"{h:<10} {f'{len(ok)}/{len(rows)}':<9} {sum(r['restarts'] or 0 for r in rows if isinstance(r.get('restarts'), int)):<9} "
                   f"{al.get('watcher', '?'):<16} {','.join(toks) or '-'}; "
                   + ("watcher: not known" if raised is None else ("watcher: none raised" if not raised else "RAISED " + _short("; ".join(raised), width - 60))))
        for r in rows:
            if r not in ok:
                out.append(f"  NOT OK   {r['unit']:<50} {str(r['state']):<14} restarts={r['restarts']} {','.join(r['alarms']) or '-'}")
        if (per_host.get(h) or {}).get("error"):
            out.append(f"  STATUS COMMANDS NOT RUN on {h}: {_short(per_host[h]['error'], width - 30)}")
    for w in PL.plan_warnings(plan):
        out.append(f"WARNING {w}")
    n_units = sum(len(r) for r in rows_by_host)
    out.append(f"STATUS units={n_units} not_ok={bad} supervisor={supervisor}")
    raised_any = sum(len((r.get("alarms") or {}).get("raised") or []) for r in per_host.values())
    state = fleet.get("state") or "unknown"
    code = 2 if (bad or state == "failing") else (1 if state in ("degraded", "unknown") or raised_any else 0)
    out.append(f"RESULT fleet={MARK.get(state, 'UNKNOWN')} units_not_ok={bad} alarms_raised={raised_any} exit={code}")
    return out, code


def cmd_status(a) -> int:
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    ctx = F.Ctx(a)
    if a.units_only:
        return F.status(ctx)
    plan = ctx.plan
    with ThreadPoolExecutor(max_workers=6) as ex:
        allrows = list(ex.map(lambda h: F.host_status(ctx, h), [h for h in plan["hosts"] if plan["hosts"][h]["units"]]))
    F.restart_loops(ctx.plan_dir / "status_restarts.json", [r for rows in allrows for r in rows])
    per_host = collect(F, ctx)
    fleet = merge(per_host)
    supervisor = "systemd" if ctx.real() else "the kit shim (no systemd on these hosts)"
    lines, code = render(plan, allrows, per_host, fleet, supervisor=supervisor)
    if a.json:
        F.say(json.dumps({"fleet": fleet, "units": [r for rows in allrows for r in rows],
                          "hosts": {h: {"alarms": r.get("alarms"), "exit": r.get("exit"), "error": r.get("error")} for h, r in per_host.items()},
                          "exit_code": code}, indent=1, sort_keys=True, default=str))
        return code
    if a.units:
        F.say(f"{'host':<10} {'unit':<52} {'state':<16} restarts alarms")
        for rows in allrows:
            for r in rows:
                F.say(f"{r['host']:<10} {r['unit']:<52} {str(r['state']):<16} {str(r['restarts']):<8} {','.join(r['alarms']) or '-'}")
    for ln in lines:
        F.say(ln)
    return code


# ------------------------------------------------------------------------------------------- corpus servers: deep health
DEEP_GATE = r'''
import json, os, ssl, sys, urllib.request, urllib.error
url = os.environ["URL"]; kind = os.environ["KIND"]
ctx = ssl.create_default_context(cafile=os.environ["CA"]) if url.startswith("https") else None
try:
    with urllib.request.urlopen(url, timeout=5, context=ctx) as r:
        code, body = r.status, r.read(1 << 20)
except urllib.error.HTTPError as exc:
    code, body = exc.code, exc.read(1 << 20)
except Exception as exc:
    print(f"/healthz/deep of the corpus {kind} did not answer: {type(exc).__name__}: {exc}"); sys.exit(1)
try: page = json.loads(body.decode("utf-8", "replace"))
except ValueError: page = None
if code == 404 or not isinstance(page, dict) or "failing" not in page:
    print(f"/healthz/deep answers {code} and no health page: this corpus server's release has no deep health"); sys.exit(1)
ms = (page.get("member_store") or {}).get("state"); up = (page.get("upstream") or {}).get("state")
said = f"role={page.get('role')} member_store={ms} " + (f"upstream={up} " if kind == "replica" else "") + f"authentication={page.get('authentication')} refused={json.dumps(page.get('refused') or {}, sort_keys=True)[:120]}"
if code != 200 or page.get("failing"):
    print(f"/healthz/deep {code}: the server's LAST look at {page.get('failing')} FAILED ({said}); /healthz answers 200 all the same"); sys.exit(1)
if kind == "replica" and os.environ.get("NEED_UPSTREAM") == "1" and up != "answering":
    print(f"/healthz/deep 200 but the replica has not seen its origin answer yet (upstream={up}) after a block was fetched through it ({said})"); sys.exit(1)
print(f"deep health 200: {said}" + ("  (member_store=not_seen: no learner has asked yet; nothing is known of that path)" if ms == "not_seen" else ""))
'''


def gate_deep(F, ctx, *, only_host=None, after_fetch: bool = False) -> None:
    """`/healthz` says the process answers. `/healthz/deep` says what the server last SAW of what it depends on: the
    member store it checks learners against and, for a replica, its origin; 503 when the newest look failed. It is
    passive (it starts no probe), so the kit asks it AFTER a real block was fetched from every server, and then a
    replica must have seen its origin answer."""
    plan = ctx.plan
    for d in plan["dist"]:
        if only_host not in (None, d["host"]):
            continue
        F.wait_gate(ctx, d["host"], f"corpus {d['kind']} deep health",
                    F._env_py({"URL": f"https://127.0.0.1:{d['canon_port']}/healthz/deep", "CA": F._ca(plan), "KIND": d["kind"],
                               "NEED_UPSTREAM": "1" if after_fetch else "0"}, DEEP_GATE), timeout_s=60)


def gate_watch(F, ctx, *, only_host=None) -> None:
    plan = ctx.plan
    for h in plan["hosts"]:
        if only_host not in (None, h):
            continue
        for u in F.units_of(plan, h, "watch"):
            F.wait_gate(ctx, h, "alarms watcher", f"{F._unit_active(plan, u['unit'])}\n"
                        f"grep -q '\"HEARTBEAT\"' {shlex.quote(alarms_log(plan))} || {{ echo 'no HEARTBEAT line in {alarms_log(plan)} yet'; exit 1; }}\n"
                        f"echo 'watching; events in {alarms_log(plan)}'", timeout_s=300)


# ------------------------------------------------------------------------------------------- pause and resume
SEALED_PAUSE = r'''
import json, os
from pathlib import Path
from ops.launch.fine3.prodshape_ctl import _sealed_run_object
lth = (_sealed_run_object(Path(os.environ["WORK"])).get("legacy_trunk_home") or {})
pol = lth.get("policy") if isinstance(lth.get("policy"), dict) else {}
print("SEALED_PAUSE " + json.dumps({"operator_pause": bool(lth.get("operator_pause") or pol.get("operator_pause")),
                                    "halt_resume_pubkey": str(lth.get("halt_resume_pubkey") or "")}))
'''

HOME_PAGE = r'''
import base64, json, os, urllib.request
out = {}
for name, url in json.loads(os.environ["HOMES"]).items():
    try:
        with urllib.request.urlopen(url, timeout=8) as r:
            out[name] = json.loads(r.read(8 << 20).decode("utf-8"))
    except Exception as exc:
        out[name] = {"__not_reached__": f"{type(exc).__name__}: {exc}"}
print("PAGES " + base64.b64encode(json.dumps(out).encode()).decode())
'''


def tree_seals_pause(repo: Path) -> bool:
    """Does this tree's `finalize` know the operator pause (`--trunk-home-flag operator_pause`)?"""
    try:
        return "'operator_pause': bool" in (Path(repo) / "ops/launch/fine3/launch_common.py").read_text(encoding="utf-8") \
            and (Path(repo) / "ops/launch/fine3/pause_run.py").is_file()
    except OSError:
        return False


def sheet_pause_lines(plan: dict, repo: Path, *, halt_key_sealed: bool) -> list[str]:
    """The line of the second ceremony sheet that seals the operator pause: only together with the halt-resume
    operator key (the same key pauses and resumes the run) and only when this tree has the pause."""
    if halt_key_sealed and tree_seals_pause(repo) and plan.get("operator_pause", True):
        return ["  --trunk-home-flag operator_pause \\"]
    return []


def home_pages(F, ctx) -> dict:
    """Every home's status page, read on the home's own host (the page answers on loopback only)."""
    plan = ctx.plan
    pages: dict = {}
    for host in sorted({h["host"] for h in plan["homes"]}):
        homes = {f"home-{h['home_index']}": f"http://127.0.0.1:{h['status_port']}/status" for h in plan["homes"] if h["host"] == host}
        rc, out = F.rsh(ctx, host, F._env_py({"HOMES": json.dumps(homes)}, HOME_PAGE), check=False, timeout=60)
        if "PAGES " in out:
            pages.update(json.loads(base64.b64decode(out[out.index("PAGES ") + 6:].split()[0])))
        else:
            pages.update({n: {"__not_reached__": f"host {host} did not answer: {out.strip()[-120:]}"} for n in homes})
    return pages


def cmd_pause_here(a) -> int:
    """ON the host where the operator key is: the tree's own pause tool, given the homes' pages over loopback."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    plan = json.loads(Path(a.plan).read_text())
    pages = json.loads(Path(a.pages).read_text())
    work = plan["paths"]["work"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D401 - quiet
            pass

        def do_GET(self):  # noqa: N802
            name = self.path.strip("/").split("/")[0]
            page = pages.get(name)
            if not isinstance(page, dict) or "__not_reached__" in page:
                self.send_response(503)
                self.end_headers()
                return
            body = json.dumps(page).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        from ops.launch.fine3 import pause_run as PR  # noqa: PLC0415
        if plan.get("store_role_auth"):
            admin_crt = Path(work) / "pki" / "control_client" / "store-admin.crt"
            admin_key = Path(work) / "pki" / "control_client" / "store-admin.key"
            ca_crt = Path(work) / "pki" / "tls_ca.crt"
            if admin_crt.is_file() and admin_key.is_file() and ca_crt.is_file():
                os.environ["MESH_ETCD_TLS_CA"] = str(ca_crt)
                os.environ["MESH_ETCD_TLS_CERT"] = str(admin_crt)
                os.environ["MESH_ETCD_TLS_KEY"] = str(admin_key)
        argv = [a.command, "--work-dir", work]
        for name in sorted(pages):
            argv += ["--home-status-url", f"http://127.0.0.1:{srv.server_address[1]}/{name}/status"]
        if a.command != "status":
            argv += ["--seed-file", a.seed_file]
            if a.expect_pubkey:
                argv += ["--expect-pubkey", a.expect_pubkey]
            if a.yes:
                argv.append("--yes")
        down = sorted(n for n, p in pages.items() if "__not_reached__" in p)
        age = time.time() - Path(a.pages).stat().st_mtime
        print(f"PAUSE_HERE {a.command}: {len(pages) - len(down)} home page(s) read {age:.0f} s ago by the kit" +
              (f"; NOT reached: {down}" if down else ""), flush=True)
        if age > 900 and a.command != "status":
            print("REFUSED_PAGES_OLD: the homes' pages were read more than 15 minutes ago: run the fleetctl command again for fresh ones", flush=True)
            return 1
        return int(PR.main(argv))
    finally:
        srv.shutdown()


def _pause_cmd(a, command: str) -> int:
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    ctx = F.Ctx(a)
    plan = ctx.plan
    cer, p = plan["ceremony"], plan["paths"]
    key_pub = str((plan.get("operator_keys") or {}).get("halt_resume_operator_pub") or "")
    _, out = F.rsh(ctx, cer, F._env_py({}, SEALED_PAUSE), timeout=120, check=False)
    sealed = json.loads(out[out.index("SEALED_PAUSE ") + 13:].splitlines()[0]) if "SEALED_PAUSE " in out else None
    if sealed is None:
        F.say(f"REFUSED_NO_RUN_OBJECT: the sealed run object could not be read on {cer}: {out.strip()[-200:]}")
        return 1
    if not sealed["operator_pause"]:
        F.say("REFUSED_PAUSE_NOT_SEALED: this run does not seal legacy_trunk_home.operator_pause: no pause exists in it (the homes "
              "obey no pause statement). The kit's second ceremony sheet seals it (`--trunk-home-flag operator_pause`) when the tree "
              "has the pause and the halt-resume operator key is sealed: it is decided at the ceremony, not afterwards")
        return 1
    if not sealed["halt_resume_pubkey"]:
        F.say("REFUSED_NO_OPERATOR_KEY_SEALED: the run seals no legacy_trunk_home.halt_resume_pubkey: nobody can sign a pause")
        return 1
    status = bool(getattr(a, "status", False))
    pages = home_pages(F, ctx)
    down = sorted(n for n, pg in pages.items() if "__not_reached__" in pg)
    pf = f"{ops_dir(plan)}/pause_pages.json"
    b64 = base64.b64encode(json.dumps(pages).encode()).decode()
    F.rsh(ctx, cer, f"mkdir -p {shlex.quote(ops_dir(plan))}; echo {b64} | base64 -d > {shlex.quote(pf)}.part && mv -f {shlex.quote(pf)}.part {shlex.quote(pf)}",
          root=True, pre=False)
    F.say(f"HOME_PAGES read={len(pages) - len(down)} of {len(pages)} (each on its own host, loopback)" + (f" NOT REACHED: {down}" if down else "")
          + f"; placed on {cer}: {pf}")
    base = (f"\"$PY\" -m ops.launch.fine3.fleet.opsglue pause-here --plan {shlex.quote(p['plan'])} --pages {shlex.quote(pf)} "
            + ("status" if status else command))
    if status:
        rc, out = F.rsh(ctx, cer, base, timeout=120, check=False)
        for ln in out.strip().splitlines()[-40:]:
            F.say(ln)
        return rc
    sealed_key = sealed["halt_resume_pubkey"]
    key_arg = f" --expect-pubkey {sealed_key}" if len(sealed_key) == 64 else ""
    theirs = (f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}): cd \"$REL\" && PYTHONPATH=\"$REL\" {base}{key_arg} "
              f"--seed-file <the seed of operator_keys.halt_resume_operator_pub{' ' + key_pub[:16] if key_pub else ''}>")
    what = ("every home pauses each fragment at its next round boundary; learners hold their step; `fleetctl pause --status` shows it"
            if command == "pause" else
            "nothing further pauses and every fragment paused by that pause is reopened; a fragment stopped on a safety bound is "
            "left alone; run `fleetctl resume` again if a home was not reached")
    if plan["production"] or not a.execute:
        F.say(F._real_line(plan, theirs))
        F.say(f"KEY the HALT-RESUME OPERATOR key signs a {command} (never the root key); the command prints what it signs and asks for "
              f"the word `{command}`. Then: {what}")
        if a.execute:
            F.say("REFUSED_EXECUTE_ON_PRODUCTION: the operator's key stays in the vault: the kit signs nothing in a production run; "
                  "run the line above yourself")
            return 1
        F.say(f"{command.upper()}_NOT_EXECUTED (the line above is yours to run within 15 minutes: the homes' pages it reads were taken now)")
        return 0
    if not a.operator_seed_file:
        F.say("REFUSED_NO_OPERATOR_SEED: --execute needs --operator-seed-file (the path, ON the ceremony host, of the seed of "
              "operator_keys.halt_resume_operator_pub)")
        return 1
    rc, out = F.rsh(ctx, cer, f"{base}{key_arg} --seed-file {shlex.quote(a.operator_seed_file)} --yes", timeout=300, check=False)
    for ln in out.strip().splitlines()[-30:]:
        F.say(ln)
    done = "PAUSE_WRITTEN" if command == "pause" else "RESUME_"
    F.say(f"{command.upper()}_{'DONE' if rc == 0 and done in out else 'FAILED'} exit={rc} ({what})")
    return rc


def cmd_pause(a) -> int:
    return _pause_cmd(a, "pause")


def cmd_resume(a) -> int:
    return _pause_cmd(a, "resume")


# ------------------------------------------------------------------------------------------- the launch gate
def gate(F, ctx, stage: str, *, as_json: bool = False, only: str = "") -> tuple[int, dict]:
    """The launch checklist (`ops/launch/fine3/go_no_go.py`) for this fleet. It runs ON THE CEREMONY HOST, with that
    host's interpreter and release: the checklist judges the tree it runs in (the release every role runs) and reads
    the ceremony's work tree (the sealed run object, the policy read-back's inputs, the control store record). What it
    needs of the other hosts it is given: the fleet status the kit just merged from every host, and the ceremony
    host's own watcher log. Returns (the checklist's exit code: 0 GO, 1 NO-GO, 2 not all checked; its document)."""
    plan = ctx.plan
    cer, p = plan["ceremony"], plan["paths"]
    per_host = collect(F, ctx)
    fleet = merge(per_host)
    d = ops_dir(plan)
    src = {"fleet_status_json": f"{d}/fleet_status.json", "alarms_log": alarms_log(plan)}
    blob = "".join(f"echo {base64.b64encode(json.dumps(doc, default=str).encode()).decode()} | base64 -d > {shlex.quote(path)}\n"
                   for path, doc in ((f"{d}/fleet_status.json", fleet), (f"{d}/gate_sources.json", src)))
    F.rsh(ctx, cer, f"mkdir -p {shlex.quote(d)}\n" + blob, root=True, pre=False)
    rc, out = F.rsh(ctx, cer, f"\"$PY\" -u \"$REL/ops/launch/fine3/go_no_go.py\" --stage {shlex.quote(stage)} --work-dir \"$WORK\" "
                              f"--pin-dir {shlex.quote(p['pin_dir'])} --sources {shlex.quote(d + '/gate_sources.json')} --python-bin \"$PY\" "
                              + (f"--only {shlex.quote(only)} " if only else "") + "--json", timeout=600, check=False)
    at = out.find("{")
    try:
        doc = json.loads(out[at:]) if at >= 0 else None
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or "gates" not in doc:
        F.say(f"GATE_NOT_RUN stage={stage} host={cer} exit={rc}: {out.strip()[-300:]}")
        return 3, {}
    if as_json:
        F.say(json.dumps(doc, indent=1, sort_keys=True))
        return int(doc["exit_code"]), doc
    n = {v: sum(1 for g in doc["gates"] if g["verdict"] == v) for v in ("DONE", "NOT DONE", "UNKNOWN")}
    F.say(f"GATE stage={stage} run on {cer} (its release, the ceremony's work tree, the fleet status of {len(per_host)} hosts): "
          f"GO={n['DONE']} NO-GO={n['NOT DONE']} not checked={n['UNKNOWN']}")
    for g in doc["gates"]:
        if g["verdict"] == "NOT DONE":
            F.say(f"  NO-GO [{g['stage']} {g['n']:>2}] {g['title']}")
            for part in g["parts"]:
                if part["verdict"] == "NOT DONE":
                    F.say(f"        {_short(part['name'], 90)}: {_short(part['evidence'], 200)}")
    unk = [f"{g['n']}" for g in doc["gates"] if g["verdict"] == "UNKNOWN"]
    if unk:
        F.say(f"  not checked: items {', '.join(unk)} (a run on hardware, a test run with --run-tests, or a person: `fleetctl gate --stage {stage} --json`)")
    F.say(doc["summary"])
    return int(doc["exit_code"]), doc


def cmd_gate(a) -> int:
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    return gate(F, F.Ctx(a), a.stage, as_json=bool(a.json), only=a.only)[0]


# ------------------------------------------------------------------------------------------- registration
def register(sub) -> None:
    """The subcommands of this file, for `fleetctl`."""
    def common(name, **kw):
        q = sub.add_parser(name, **kw)
        q.add_argument("--plan-dir", required=True)
        q.add_argument("--inventory", default=None)
        return q

    q = common("status", help="one screen: the operations lane's seven answers, the units of every host, the watchers' alarms")
    q.add_argument("--units", action="store_true", help="also every unit on its own line")
    q.add_argument("--units-only", action="store_true", help="the kit's unit table alone (no status command is run on the hosts)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(run=cmd_status)
    for name, fn, text in (("pause", cmd_pause, "pause the trunk of the whole run (the halt-resume operator key)"),
                           ("resume", cmd_resume, "resume the run after `fleetctl pause` (the halt-resume operator key)")):
        q = common(name, help=text)
        q.add_argument("--execute", action="store_true", help="proof runs only: sign with the seed named by --operator-seed-file")
        q.add_argument("--operator-seed-file", default="", help="proof runs with --execute: the seed ON the ceremony host")
        if name == "pause":
            q.add_argument("--status", action="store_true", help="what is paused now (no key)")
        q.set_defaults(run=fn)
    q = common("gate", help="the launch checklist for this fleet (go_no_go.py), run on the ceremony host")
    q.add_argument("--stage", required=True, choices=("internal", "invited", "public"))
    q.add_argument("--only", default="")
    q.add_argument("--json", action="store_true")
    q.set_defaults(run=cmd_gate)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("host-status")
    q.add_argument("--plan", required=True)
    q.add_argument("--host", required=True)
    q.add_argument("--inventory", action="store_true")
    q.add_argument("--timeout-s", type=float, default=60.0)
    q.set_defaults(fn=cmd_host_status)
    q = sub.add_parser("pause-here")
    q.add_argument("--plan", required=True)
    q.add_argument("--pages", required=True)
    q.add_argument("command", choices=("pause", "resume", "status"))
    q.add_argument("--seed-file", default="")
    q.add_argument("--expect-pubkey", default="")
    q.add_argument("--yes", action="store_true")
    q.set_defaults(fn=cmd_pause_here)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
