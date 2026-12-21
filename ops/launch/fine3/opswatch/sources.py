"""Where the signals of a run are: one JSON document ("sources") that names every endpoint, status file,
log and volume the status commands and the alarm watcher read.

Two ways to get one:

* ``from_work_dir(work, pin_dir=..., learner_works=[...])``: a production-shape run started with
  ``prodshape_ctl.py`` (everything on this host: reads cluster_info.json, etcd_info.json,
  trunk_home_config.json, the owner host's status files, the pid files and logs).
* a file written by the operator or by a deployment kit (``--sources FILE.json``): each role's part names
  what is on THIS host; a role that is absent from the file is not looked at (and is reported as not looked
  at, never as healthy).  ``SOURCES_SHAPE.json`` beside this module is an annotated example.

The document, by role (every path and URL optional; what is missing is reported UNKNOWN)::

    {"schema": "opswatch-sources-v1",
     "run":      {"work_dir", "pin_dir", "run_object", "run_id"},
     "sealed":   {...values read from the run object: cadence, floors, budgets...},
     "relays":   {"launcher_log", "launcher_pid_file", "ca", "cert", "key",
                  "relays": [{"name", "endpoint", "log", "volume"}]},
     "store":    {"endpoints": [...], "ca", "cert", "key", "quota_bytes", "data_dirs": [...], "logs": [...]},
     "homes":    {"launcher_log", "launcher_pid_file",
                  "homes": [{"name", "status_url", "log", "state_dir", "fragments": [...]}]},
     "owner":    {"pid_file", "slots": [{"name", "status_file", "log"}], "state_dir"},
     "validator":{"signers": [{"name", "url", "log"}], "coordinator": {"url", "log"},
                  "assigners": [{"name", "status_file", "log"}], "ownership": [{"name", "log", "pid_file"}]},
     "data":     {"servers": [{"name", "url", "log", "pid_file"}], "ca", "verify": {...}},
     "learners": [{"name", "work_dir"}],          # the operator's OWN learners (canaries); never volunteers'
     "disks":    [{"role", "path", "floor_gib"}]}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

SCHEMA = "opswatch-sources-v1"

# Free-space floors when the sources name none.  The audit's alarm 4: 120 GiB on a relay / control-store
# host at launch shape; a learner needs its sealed checkpoint floor plus 20 GiB.
DEFAULT_TRUSTED_FLOOR_GIB = 120.0
LEARNER_FLOOR_MARGIN_GIB = 20.0


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sealed_run_object(run_object_path: Any) -> Optional[dict]:
    """The sealed run object as a dict (None when unreadable or when the project's codec is not importable)."""
    try:
        from mesh.wire import cbor, envelope

        body = envelope.open_envelope(Path(run_object_path).read_bytes())["body"]
        return cbor.decode(body) if isinstance(body, (bytes, bytearray)) else body
    except Exception:  # noqa: BLE001 - the caller reports "unknown"
        return None


def sealed_values(ro: Optional[dict]) -> dict:
    """The sealed values the judgements use, by name; absent keys are left out (the judgement then says so)."""
    out: dict[str, Any] = {}
    if not isinstance(ro, dict):
        return out
    lth = ro.get("legacy_trunk_home") or {}
    pol = lth.get("policy") if isinstance(lth.get("policy"), dict) else {}
    for src, names in ((lth, ("relay_egress_budget", "checkpoint_min_free_gib", "generation_from_records",
                              "halt_resume_pubkey", "relays", "relay_keep_blobs", "relay_mirror_evict",
                              "max_pending_bytes", "max_pending_envelopes")),
                       (pol, ("round_s", "round_period_s", "w_full_s", "deadline_s", "tick_s", "max_consecutive_halts",
                              "checkpoint_every", "keep_blobs"))):
        for n in names:
            if isinstance(src, dict) and n in src:
                out[n] = src[n]
    outage = lth.get("outage") if isinstance(lth.get("outage"), dict) else (ro.get("outage") or {})
    if isinstance(outage, dict):
        for n in ("stall_alarm_s", "unmerged_alarm_s", "max_local_steps", "relay_loss_wait_s", "start_relay_majority"):
            if n in outage:
                out["outage." + n] = outage[n]
    rtp = ro.get("relay_tier_policy") or {}
    for n in ("relay_session_recovery", "authority_loss_exit_s", "services_archive_prune_retain_revs"):
        if isinstance(rtp, dict) and n in rtp:
            out["relay_tier_policy." + n] = rtp[n]
    timing = ro.get("timing") or {}
    for n in ("T_stale", "max_skew", "T_rank"):
        if isinstance(timing, dict) and n in timing:
            out["timing." + n] = timing[n]
    run = ro.get("run") or {}
    if isinstance(run, dict):
        for n in ("learner_tier", "mode"):
            if n in run:
                out["run." + n] = run[n]
    for n in ("run_id", "status"):
        if n in ro:
            out[n] = ro[n]
    return out


def from_work_dir(work: Any, *, pin_dir: Any = None, learner_works: Optional[list] = None) -> dict:
    """The sources of a production-shape run whose roles all run on this host from ``work``."""
    work = Path(work).resolve()
    src: dict[str, Any] = {"schema": SCHEMA, "layout": "prodshape-work-dir",
                           "run": {"work_dir": str(work), "pin_dir": str(pin_dir) if pin_dir else None,
                                   "run_object": str(work / "run" / "run-object.cbor")}}
    ro = sealed_run_object(work / "run" / "run-object.cbor")
    src["sealed"] = sealed_values(ro)
    info = _json(work / "cluster_info.json") or {}
    einfo = _json(work / "etcd_info.json") or {}
    prep = _json(work / "prep_info.json") or {}
    src["run"]["run_id"] = info.get("run_id") or (ro or {}).get("run_id")
    ca = None
    for cand in (work / "pki" / "tls_ca.crt", work / "trust" / "tls_ca.crt"):
        if cand.is_file():
            ca = str(cand)
            break
    tls_pki = info.get("tls_pki") or prep.get("tls_pki") or {}
    if isinstance(tls_pki, dict) and tls_pki.get("ca_cert_path"):
        ca = str(tls_pki["ca_cert_path"])
    cc_dir = work / "pki" / "control_client"
    cc_cert = next(iter(sorted(cc_dir.glob("*.crt"))), None) if cc_dir.is_dir() else None
    cc_key = next(iter(sorted(cc_dir.glob("*.key"))), None) if cc_dir.is_dir() else None

    # relays
    relays = []
    metas = info.get("relays_meta") or []
    hosts = info.get("relay_hosts") or []
    ports = info.get("backbone_ports") or []
    for i in range(int(info.get("relay_count") or len(metas) or 0)):
        meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
        host = (hosts[i] if i < len(hosts) else None) or meta.get("host") or info.get("relay_ip") or "127.0.0.1"
        port = meta.get("backbone_port") or (ports[i] if i < len(ports) else None)
        endpoint = meta.get("backbone_endpoint") or meta.get("endpoint") or (f"{host}:{port}" if port else None)
        vol = None
        for cand in (work / f"relay-{i}", work / "relays" / f"relay-{i}", work / f"relay_{i}"):
            if cand.is_dir():
                vol = str(cand)
                break
        relays.append({"name": f"relay-{i}", "endpoint": endpoint, "log": str(work / f"relay-{i}.log"), "volume": vol})
    if relays or (work / "relays_launcher.log").exists():
        src["relays"] = {"launcher_log": str(work / "relays_launcher.log"), "launcher_pid_file": str(work / "relays.pid"),
                         "ca": ca, "cert": str(cc_cert) if cc_cert else None, "key": str(cc_key) if cc_key else None,
                         "relays": relays}

    # control store
    if einfo:
        nodes = einfo.get("nodes") or []
        data_dirs, logs, metrics_urls = [], [], []
        for n in nodes:
            if isinstance(n, dict):
                if n.get("data") or n.get("data_dir"):
                    data_dirs.append(str(n.get("data") or n.get("data_dir")))
                if n.get("log"):
                    logs.append(str(n["log"]))
                if n.get("metrics"):
                    metrics_urls.append(str(n["metrics"]))
        if not data_dirs and (work / "etcd").is_dir():
            data_dirs = [str(p) for p in sorted((work / "etcd").iterdir()) if p.is_dir()]
        if not logs and (work / "etcd").is_dir():
            logs = [str(p) for p in sorted((work / "etcd").glob("*.log"))]
        src["store"] = {"endpoints": list(einfo.get("endpoints") or []), "ca": ca,
                        "cert": str(cc_cert) if cc_cert else None, "key": str(cc_key) if cc_key else None,
                        "cluster_id_hex": einfo.get("cluster_id_hex"),
                        "quota_bytes": einfo.get("quota_backend_bytes"), "data_dirs": data_dirs, "logs": logs,
                        "metrics_urls": metrics_urls,
                        "launcher_log": str(work / "etcd_launcher.log"), "launcher_pid_file": str(work / "etcd.pid"),
                        "auto_compaction": f"{einfo.get('auto_compaction_mode')}:{einfo.get('auto_compaction_retention')}"}

    # trunk homes
    hcfg = _json(work / "trunk_home_config.json") or {}
    homes = []
    for h in hcfg.get("homes") or []:
        i = int(h.get("home_index", len(homes)))
        log = None
        for cand in (work / f"trunk-home-{i}.log", work / f"home-{i}.log"):
            if cand.exists():
                log = str(cand)
                break
        homes.append({"name": f"home-{i}", "status_url": f"http://127.0.0.1:{int(h['status_port'])}",
                      "log": log or str(work / f"trunk-home-{i}.log"), "state_dir": h.get("state_dir"),
                      "fragments": list(h.get("fragments") or [])})
    if homes:
        src["homes"] = {"launcher_log": str(work / "trunk_homes_launcher.log"),
                        "launcher_pid_file": str(work / "trunk_homes.pid"), "homes": homes,
                        "n_fragments": hcfg.get("n_fragments")}

    # expert owner host
    slots = []
    for oh in sorted(work.glob("owner_host_*")):
        for st in sorted((oh / "work").glob("slot_*.status.json")):
            base = st.name[: -len(".status.json")]
            slots.append({"name": f"{oh.name}/{base}", "status_file": str(st), "log": str(st.with_name(base + ".log"))})
    if slots or (work / "owner_host_0").is_dir():
        src["owner"] = {"pid_file": str(work / "owner_host_0.pid"), "log": str(work / "owner_host_0.log"),
                        "slots": slots, "state_dir": str(work / "owner_state_shared")}

    # validators (admission signers and coordinator, owner assigners, ownership validators)
    try:
        from ops.launch.fine3.prodshape_ctl import ports_for

        ports_fixed = ports_for(work)
    except BaseException:  # noqa: BLE001 - SystemExit from a bad port file included
        ports_fixed = None
    vals = sorted(p.name for p in (work / "validator_keys").iterdir() if p.is_dir()) if (work / "validator_keys").is_dir() else []
    if vals or ports_fixed:
        v: dict[str, Any] = {"signers": [], "assigners": [], "ownership": []}
        for vid in vals:
            try:
                idx = int(vid.split("-")[-1])
            except ValueError:
                continue
            if ports_fixed:
                v["signers"].append({"name": f"signer:{vid}", "url": f"http://127.0.0.1:{ports_fixed['signer_base'] + idx}",
                                     "log": str(work / f"admission_signer_{vid}.log"),
                                     "pid_file": str(work / f"admission_signer_{vid}.pid")})
            v["assigners"].append({"name": f"assigner:{vid}", "status_file": str(work / f"owner_assigner_{vid}.status.json"),
                                   "log": str(work / f"owner_assigner_{vid}.log"),
                                   "pid_file": str(work / f"owner_assigner_{vid}.pid")})
            v["ownership"].append({"name": f"ownership:{vid}", "log": str(work / f"ownership_validator_{vid}.log"),
                                   "pid_file": str(work / f"ownership_validator_{vid}.pid")})
        if ports_fixed:
            v["coordinator"] = {"url": f"http://127.0.0.1:{ports_fixed['coordinator']}",
                                "log": str(work / "admission_coordinator.log"),
                                "pid_file": str(work / "admission_coordinator.pid")}
        src["validator"] = v

    # corpus servers
    if ports_fixed and (info.get("canon_corpus") or (work / "canon_origin.pid").exists()):
        servers = [{"name": "canon-origin", "url": f"https://127.0.0.1:{ports_fixed['canon_origin']}",
                    "log": str(work / "canon_origin.log"), "pid_file": str(work / "canon_origin.pid")},
                   {"name": "canon-replica", "url": f"https://127.0.0.1:{ports_fixed['canon_replica']}",
                    "log": str(work / "canon_replica.log"), "pid_file": str(work / "canon_replica.pid")}]
        src["data"] = {"servers": servers, "ca": ca,
                       "sealed_urls": list(((info.get("canon_corpus") or {}).get("block_server_urls")) or []),
                       "verify": {"work_dir": str(work), "root_pub": str(Path(pin_dir) / "root.pub") if pin_dir else None}}

    # the operator's own learners
    ls = []
    for lw in learner_works or []:
        lw = Path(lw).resolve()
        ls.append({"name": lw.name, "work_dir": str(lw)})
    if ls:
        src["learners"] = ls

    # volumes, with the floor each must keep
    ckpt_floor = src["sealed"].get("checkpoint_min_free_gib")
    disks = [{"role": "relays+store+homes (work directory)", "path": str(work), "floor_gib": DEFAULT_TRUSTED_FLOOR_GIB}]
    for l in ls:
        disks.append({"role": f"learner {l['name']}", "path": l["work_dir"],
                      "floor_gib": (float(ckpt_floor) + LEARNER_FLOOR_MARGIN_GIB) if ckpt_floor is not None else None})
    src["disks"] = disks
    return src


def load(path: Any) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not an {SCHEMA} document")
    return doc


def resolve(a: Any) -> dict:
    """Sources from parsed arguments: ``--sources FILE`` wins; else ``--work-dir`` (with ``--pin-dir``, ``--learner-work``)."""
    if getattr(a, "sources", None):
        src = load(a.sources)
    elif getattr(a, "work_dir", None):
        src = from_work_dir(a.work_dir, pin_dir=getattr(a, "pin_dir", None),
                            learner_works=list(getattr(a, "learner_work", None) or []))
    else:
        raise SystemExit("give --work-dir (a production-shape run on this host) or --sources FILE.json")
    for name, val in (getattr(a, "floor", None) or []):
        for d in src.get("disks", []):
            if name in d["role"] or name == "all":
                d["floor_gib"] = float(val)
    return src
