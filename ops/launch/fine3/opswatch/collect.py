"""Read-only collectors: one per role.  Each returns a role document (``common.role_doc``) whose items
carry a state (healthy / degraded / failing / unknown), the reasons, and the facts the alarms judge.

Signals used (all exist in the tree today; file:line at commit 620c98cb9):

* relay: the ``Backbone/Health`` gRPC call (mesh/runtime/backbone/server.py:17023) for "is it serving" and
  its counters; the relay's log for its authority (``RELAY_AUTHORITY_LOST`` / ``_REGAINED`` /
  ``RELAY_SESSION_RECOVERED``: mesh/runtime/backbone/dyn_relay/runtime.py:6461-6522), ``HEAD_STALE`` and
  ``HEAD_PUBLISH_SLOW`` (runtime.py:7820); the launcher's log for ``EXITED`` / ``STARTED``.
* control store: every voter's ``/health``, ``/v3/maintenance/status``, ``/v3/maintenance/alarm`` and
  ``/v3/cluster/member/list`` over the run's mutual TLS (files named by etcd_info.json / the sources).
* trunk home: ``GET /healthz`` and ``GET /status`` (ops/a1/run_syncer_home.py:3204, document built at 3013).
* expert owner slot: ``slot_NNNN.status.json`` (mesh/runtime/expert_owner_host.py:2175).
* validators: the admission signers' and coordinator's ``/healthz`` and ``/stats``
  (mesh/control/validator_admission_service.py), the assigners' status files
  (mesh/runtime/expert_owner_hosts.py), the ownership validators' pid and log.
* corpus servers: ``/healthz`` (always 200 while the process lives: mesh/data/canon_server.py:2362, so it
  is NOT taken as "serving"), ``CANON_REPLICA_UPSTREAM_ERROR`` in the replica's log, and on request the
  launcher's ``verify-canon-servers`` (a signed fetch of real blocks).
* learner (the operator's own): ``logs/rank0.log`` (``NATIVE_TRAIN_STEP``, ``LEARNER_HEALTH``, alarms),
  ``trunk_install_journal.jsonl``, ``supervisor_exit.json``.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .common import (DEGRADED, FAILING, HEALTHY, UNKNOWN, Judge, disk_free_gib, file_age_s, fmt_age, http_get,
                     http_json, item, pid_alive, pid_rss_bytes, read_json, read_tail, role_doc)

REPO = Path(__file__).resolve().parents[4]


# =========================================================================================== relay
def relay_health(endpoint: str, *, ca: Optional[str], cert: Optional[str] = None, key: Optional[str] = None,
                 run_id: str = "", timeout: float = 8.0) -> tuple[Optional[dict], str]:
    """The relay's own Health answer: ({"healthy", "region", "open_rounds", "connected_peers", "metrics"}, "")
    or (None, error).  Read only."""
    try:
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
        from mesh.runtime.backbone.tls import make_grpc_channel
    except Exception as exc:  # noqa: BLE001
        return None, f"the project's gRPC modules are not importable here: {type(exc).__name__}: {exc}"
    try:
        kw: dict[str, Any] = {"options": [("grpc.max_receive_message_length", 64 << 20)]}
        if ca:
            kw.update(tls_override=True, ca_path=str(ca), verify_run_binding=False)
            if cert and key:
                kw.update(cert_path=str(cert), key_path=str(key))
        else:
            kw.update(tls_override=False)
        ch = make_grpc_channel(endpoint, **kw)
        try:
            resp = pb_grpc.BackboneStub(ch).Health(pb.HealthRequest(run_id=run_id or ""), timeout=timeout)
            return {"healthy": bool(resp.healthy), "region": str(resp.region), "open_rounds": int(resp.open_rounds),
                    "mailbox_items": int(resp.mailbox_items), "mailbox_bytes": int(resp.mailbox_bytes),
                    "connected_peers": int(resp.connected_peers),
                    "metrics": {str(k): float(v) for k, v in resp.metrics.items()}}, ""
        finally:
            ch.close()
    except Exception as exc:  # noqa: BLE001
        text = str(getattr(exc, "details", lambda: "")() or exc)
        code = getattr(exc, "code", lambda: None)()
        return None, f"{getattr(code, 'name', type(exc).__name__)}: {text[:160]}"


_AUTH_LOST = re.compile(r"RELAY_AUTHORITY_LOST(?!_EXIT) .*?for_s=([0-9.]+).*?cause=(\S+)")
_REFUSAL_METRIC = re.compile(r"refus|reject|denied|said\.|dropped|overload|exhaust")


def relay_authority_from_log(text: str) -> dict:
    """The relay's authority as its own log tells it: the LAST of the authority lines decides.

    held: no loss line, or a regained/recovered line (or a fresh start of the process) after the last loss;
    lost: the last authority line is a loss (the relay is alive and refuses callers until it regains or exits)."""
    state, cause, for_s, exits, refused_auth = "held", "", 0.0, 0, 0
    seen_any = False
    for ln in text.splitlines():
        if "RELAY_AUTHORITY_LOST_EXIT" in ln:
            state, seen_any = "lost", True
            exits += 1
        elif "RELAY_AUTHORITY_LOST" in ln:
            m = _AUTH_LOST.search(ln)
            state, seen_any = "lost", True
            if m:
                for_s, cause = float(m.group(1)), m.group(2)
        elif "RELAY_AUTHORITY_REGAINED" in ln:
            state, seen_any = "held", True
        elif "REFUSED_AUTH" in ln and "dyn retiring" in ln:
            refused_auth += 1
    return {"authority": state, "lost_for_s": for_s if state == "lost" else 0.0, "cause": cause if state == "lost" else "",
            "authority_exits_in_log": exits, "refused_auth_retire_lines": refused_auth, "authority_lines_seen": seen_any}


def collect_relays(src: dict) -> dict:
    part = src.get("relays")
    if not part:
        return role_doc("relay", [item("relays", UNKNOWN, ["no relay is named in the sources"])])
    run_id = str((src.get("run") or {}).get("run_id") or "")
    items = []
    for r in part.get("relays") or []:
        j = Judge()
        facts: dict[str, Any] = {"endpoint": r.get("endpoint")}
        # serving?
        if r.get("endpoint"):
            h, err = relay_health(r["endpoint"], ca=part.get("ca"), cert=part.get("cert"), key=part.get("key"), run_id=run_id)
            if h is None:
                facts["serving"] = False
                facts["health_error"] = err
                if err.startswith("the project's"):
                    facts["serving"] = None
                    j.unknown(err)
                else:
                    j.fail(f"its Health call did not answer ({err})")
            else:
                facts["serving"] = bool(h["healthy"])
                facts.update(open_rounds=h["open_rounds"], connected_peers=h["connected_peers"], mailbox_items=h["mailbox_items"])
                m = h["metrics"]
                facts["refusal_counters"] = {k: v for k, v in sorted(m.items()) if v and _REFUSAL_METRIC.search(k)}
                # a relay's counter appears in its Health answer at its first increment: absent means zero so far
                facts["trunk_egress_budget_refused"] = m.get("trunk_egress_budget_refused", 0.0)
                facts["blob_store"] = {k: v for k, v in sorted(m.items()) if k.startswith("blob_store_")}
                for k in ("store_bytes", "trunk_egress_bytes_hour", "mirror_blob_bytes",
                          "trunk_blob_bytes", "head_seq", "head_age_s"):
                    if k in m:
                        facts[k] = m[k]
                if not h["healthy"]:
                    j.fail("its Health call answers healthy=false")
        else:
            facts["serving"] = None
            j.unknown("no endpoint for this relay in the sources")
        # authority?
        text, err = read_tail(r.get("log"), 8 << 20) if r.get("log") else (None, "no log path in the sources")
        if text is None:
            facts["authority"] = "unknown"
            j.unknown(f"its log ({err}): its authority is read from RELAY_AUTHORITY_* lines")
        else:
            auth = relay_authority_from_log(text)
            facts.update(auth)
            facts["head_stale_lines"] = text.count("HEAD_STALE")
            facts["head_publish_slow_lines"] = text.count("HEAD_PUBLISH_SLOW")
            if auth["authority"] == "lost":
                j.fail(f"it is ALIVE WITHOUT ITS AUTHORITY for {auth['lost_for_s']:.0f} s (cause {auth['cause'] or '?'}): "
                       "it refuses every caller until it regains it or ends itself")
            elif auth["authority_exits_in_log"]:
                j.degrade(f"it ended itself {auth['authority_exits_in_log']} time(s) after losing its authority (restarted by its launcher)")
        if r.get("volume"):
            facts["volume_free_gib"] = disk_free_gib(r["volume"])
        items.append(item(r.get("name", "relay"), j.state, j.why, **facts))
    extra: dict[str, Any] = {}
    ltext, _ = read_tail(part.get("launcher_log"), 2 << 20) if part.get("launcher_log") else (None, "")
    if ltext is not None:
        extra["launcher"] = {"exited_lines": len(re.findall(r"\bEXITED\b", ltext)), "started_lines": len(re.findall(r"\bSTARTED\b", ltext)),
                             "ready": "RELAYS_READY" in ltext}
    alive = pid_alive(part["launcher_pid_file"]) if part.get("launcher_pid_file") else None
    extra.setdefault("launcher", {})["alive"] = alive
    if alive is False:
        items.append(item("relays launcher", FAILING, ["the launcher that supervises the relays is not running: a relay that ends is not started again"]))
    return role_doc("relay", items, **extra)


# =========================================================================================== control store
def _b64(s: bytes) -> str:
    return base64.b64encode(s).decode("ascii")


def _etcd_v3_post(ep: str, path: str, payload: dict[str, Any], *, timeout: float,
                  tls: dict[str, Any]) -> tuple[Optional[int], Any, str]:
    """Call an etcd v3 RPC over HTTP JSON, falling back to native gRPC when mTLS client-cert CN RBAC
    (`store_role_auth`) refuses the unauthenticated grpc-gateway HTTP hop."""
    st, doc, err = http_json(ep.rstrip("/") + path, timeout=timeout, data=json.dumps(payload).encode("utf-8"), **tls)
    if st == 200 and isinstance(doc, dict):
        return st, doc, err
    if not tls.get("cert") or not tls.get("key") or not tls.get("ca"):
        return st, doc, err
    try:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from mesh.control.client import EtcdControlStore, EtcdError  # noqa: PLC0415
        from mesh.runtime.backbone import tls as _btls  # noqa: PLC0415
        ctx = _btls.make_etcd_ssl_context(ca_path=tls["ca"], cert_path=tls["cert"], key_path=tls["key"])
        store = EtcdControlStore([ep], timeout=timeout, ssl_context=ctx)
        try:
            gdoc = store._post(path, payload, mutating=False)
            return 200, gdoc, ""
        except EtcdError as exc:
            return 400, {"error": str(exc)}, str(exc)
        finally:
            store.close()
    except Exception:  # noqa: BLE001
        return st, doc, err


def collect_store(src: dict) -> dict:
    part = src.get("store")
    if not part or not part.get("endpoints"):
        return role_doc("store", [item("control store", UNKNOWN, ["no control store endpoint in the sources"])])
    tls = {"ca": part.get("ca"), "cert": part.get("cert"), "key": part.get("key")}
    quota = part.get("quota_bytes")
    members_expected = len(part["endpoints"])
    items, healthy_n, leaders, revisions, sizes = [], 0, set(), [], []
    alarms_seen: list = []
    members_listed: Optional[int] = None
    cluster_ids = set()
    for ep in part["endpoints"]:
        j = Judge()
        facts: dict[str, Any] = {"endpoint": ep}
        st, doc, err = http_json(ep.rstrip("/") + "/health", timeout=4.0, **tls)
        ok = st == 200 and isinstance(doc, dict) and str(doc.get("health")).lower() == "true"
        facts["health"] = ok
        if st is None:
            j.fail(f"it does not answer ({err})")
            items.append(item(ep, j.state, j.why, **facts))
            continue                       # a voter that does not answer is not asked three more times
        elif not ok:
            j.fail(f"/health says {str(doc)[:80]} (HTTP {st})")
        else:
            healthy_n += 1
        st2, sdoc, err2 = _etcd_v3_post(ep, "/v3/maintenance/status", {}, timeout=4.0, tls=tls)
        if st2 == 200 and isinstance(sdoc, dict):
            hdr = sdoc.get("header") or {}
            db, inuse = int(sdoc.get("dbSize") or 0), int(sdoc.get("dbSizeInUse") or 0)
            facts.update(db_size_bytes=db, db_in_use_bytes=inuse, leader=str(sdoc.get("leader") or "0"),
                         member_id=str(hdr.get("member_id") or ""), revision=int(hdr.get("revision") or 0),
                         raft_term=int(sdoc.get("raftTerm") or 0), version=sdoc.get("version"),
                         is_leader=str(sdoc.get("leader") or "") == str(hdr.get("member_id") or "x"),
                         errors=list(sdoc.get("errors") or []))
            cluster_ids.add(str(hdr.get("cluster_id") or ""))
            leaders.add(facts["leader"])
            revisions.append(facts["revision"])
            sizes.append(db)
            if facts["leader"] in ("0", ""):
                j.fail("it sees NO LEADER (the store cannot commit)")
            if facts["errors"]:
                j.fail(f"it reports errors: {facts['errors']}")
            if quota:
                frac = db / float(quota)
                facts["db_quota_fraction"] = round(frac, 4)
                if frac >= 0.85:
                    j.fail(f"its database is at {frac:.0%} of the quota ({db >> 20} MiB of {int(quota) >> 20} MiB): at 100% every write is refused")
                elif frac >= 0.60:
                    j.degrade(f"its database is at {frac:.0%} of the quota: defragment the voters one at a time")
            if db and inuse and db > 4 * inuse and db > (256 << 20):
                j.degrade(f"its database file is {db >> 20} MiB with {inuse >> 20} MiB in use: it needs a defragmentation")
        elif st is not None:
            j.unknown(f"its maintenance status ({err2 or 'HTTP ' + str(st2)})")
        st3, adoc, _ = http_json(ep.rstrip("/") + "/v3/maintenance/alarm", timeout=4.0, data=b'{"action":"GET"}', **tls)
        if st3 == 200 and isinstance(adoc, dict):
            al = [str(a.get("alarm")) for a in (adoc.get("alarms") or [])]
            facts["alarms"] = al
            if al:
                alarms_seen.extend(al)
                j.fail(f"the store has raised {sorted(set(al))}: with NOSPACE it refuses every write until defragmented and disarmed")
        if members_listed is None:
            st4, mdoc, _ = _etcd_v3_post(ep, "/v3/cluster/member/list", {}, timeout=4.0, tls=tls)
            if st4 == 200 and isinstance(mdoc, dict):
                members_listed = len(mdoc.get("members") or [])
        items.append(item(ep, j.state, j.why, **facts))
    # the quorum, judged over all voters
    jq = Judge()
    n = members_listed or members_expected
    need = n // 2 + 1
    if healthy_n < need:
        jq.fail(f"QUORUM LOST: {healthy_n} of {n} voters healthy, {need} needed: no head, grant, lease or admission can be committed")
    elif healthy_n < n:
        jq.degrade(f"{healthy_n} of {n} voters healthy: the store works with NO redundancy left; one more loss halts the fleet")
    real_leaders = {l for l in leaders if l not in ("0", "")}
    if len(real_leaders) > 1:
        jq.degrade(f"the voters name different leaders {sorted(real_leaders)} (an election is in progress)")
    want_cid = str(part.get("cluster_id_hex") or "").lower()
    if want_cid and cluster_ids:
        got = {format(int(c), "x") for c in cluster_ids if c.isdigit()}
        if got and got != {want_cid}:
            jq.fail(f"the store answers with cluster id {sorted(got)}; the run was sealed on {want_cid}")
    qfacts = {"voters": n, "healthy": healthy_n, "quorum": need, "leader": sorted(real_leaders)[0] if len(real_leaders) == 1 else None,
              "revision": max(revisions) if revisions else None, "db_size_bytes_max": max(sizes) if sizes else None,
              "quota_bytes": quota, "alarms": sorted(set(alarms_seen)), "auto_compaction": part.get("auto_compaction")}
    # the compaction floor: a read at revision 1 is refused once anything was compacted
    answering = [it["name"] for it in items if (it.get("facts") or {}).get("revision") is not None]
    for ep in answering[:1]:
        body = {"key": _b64(b"\x00"), "revision": 1, "limit": 1, "keys_only": True, "serializable": True}
        st5, cdoc, _ = _etcd_v3_post(ep, "/v3/kv/range", body, timeout=4.0, tls=tls)
        if st5 is not None:
            msg = json.dumps(cdoc)[:200] if cdoc is not None else ""
            qfacts["compacted"] = "compacted" in msg
            break
    # the replay archive of the control services (it grew by about 1,000 keys an hour on the hardware until the
    # sealed pruning): a count-only read, no value leaves the store
    run_id = str((src.get("run") or {}).get("run_id") or "")
    if run_id and answering:
        total = 0
        counted = False
        for domain in ("services", "members", "grants", "ownership"):
            pre = f"/{run_id}/{domain}/0/replay/archive/".encode()
            end = pre[:-1] + bytes([pre[-1] + 1])
            body = {"key": _b64(pre), "range_end": _b64(end), "count_only": True, "serializable": True}
            st7, adoc2, _ = _etcd_v3_post(answering[0], "/v3/kv/range", body, timeout=4.0, tls=tls)
            if st7 == 200 and isinstance(adoc2, dict):
                counted = True
                total += int(adoc2.get("count") or 0)
        if counted:
            qfacts["replay_archive_keys"] = total
    for mu in part.get("metrics_urls") or []:
        st6, mbody, _ = http_get(mu.rstrip("/") + "/metrics", timeout=4.0)
        if st6 == 200:
            for name, key in (("etcd_debugging_mvcc_compact_revision", "compact_revision"),
                              ("etcd_debugging_mvcc_keys_total", "keys_total"),
                              ("etcd_server_proposals_failed_total", "proposals_failed_total")):
                m = re.search(rb"^" + name.encode() + rb" (-?[0-9.e+]+)", mbody, re.M)
                if m:
                    qfacts[key] = int(float(m.group(1)))
            break
    items.insert(0, item("quorum", jq.state, jq.why, **qfacts))
    return role_doc("store", items)


# =========================================================================================== trunk homes
def _newest_record_age(frag: dict, now: float) -> Optional[float]:
    """Age of the fragment's newest record when the status page carries a time for it."""
    clock = frag.get("clock") if isinstance(frag.get("clock"), dict) else {}
    last = frag.get("last") if isinstance(frag.get("last"), dict) else {}
    for d in (last, clock):
        for k in ("committed_at", "closed_at", "ts", "last_close_at", "last_commit_at", "last_record_at", "wall"):
            v = d.get(k)
            if isinstance(v, (int, float)) and v > 1e9:
                return max(0.0, now - float(v))
    return None


def collect_homes(src: dict, *, cadence_s: Optional[float] = None) -> dict:
    part = src.get("homes")
    if not part or not part.get("homes"):
        return role_doc("home", [item("trunk homes", UNKNOWN, ["no trunk home is named in the sources"])])
    now = time.time()
    items = []
    seen_fragments: set[int] = set()
    refused_total: dict[str, float] = {}
    for h in part["homes"]:
        j = Judge()
        url = str(h.get("status_url") or "").rstrip("/")
        facts: dict[str, Any] = {"status_url": url}
        st, body, err = http_get(url + "/healthz", timeout=4.0)
        facts["healthz"] = st
        st2, doc, err2 = http_json(url + "/status", timeout=6.0)
        if st is None and st2 is None:
            # The page is loopback-only.  On the homes' own host (their launcher's pid file is readable here) a
            # port that does not answer is a home that is down or hung; anywhere else it is only "not read".
            here = pid_alive(part["launcher_pid_file"]) is not None if part.get("launcher_pid_file") else bool(h.get("local"))
            facts["on_this_host"] = here
            if here:
                j.fail(f"its status port does not answer ({err}) on its own host: the home is down or hung; its fragments publish nothing")
            else:
                j.unknown(f"its status port does not answer ({err}); the page is loopback-only: run this on the home's host")
            items.append(item(h.get("name", url), j.state, j.why, **facts))
            continue
        if st is not None and st != 200:
            j.fail(f"/healthz answers {st}: its loop is not running or its lease is not held")
        frs: list[dict] = []
        if st2 == 200 and isinstance(doc, dict):
            lease = doc.get("lease") or {}
            metrics = doc.get("metrics") or {}
            refused = {k.split(":", 1)[1]: float(v) for k, v in metrics.items() if k.startswith("trunk_refused:") and v}
            for k, v in refused.items():
                refused_total[k] = refused_total.get(k, 0.0) + v
            facts.update(started=bool(doc.get("started")), lease_held=bool(lease.get("held")), lease_lost=bool(lease.get("lost")),
                         term=doc.get("term"), uptime_s=doc.get("uptime_s"), roster_members=doc.get("roster_members"),
                         last_error=doc.get("last_error") or "", alarms=list(doc.get("alarms") or [])[-5:],
                         offers_refused_by_reason=refused, pid=doc.get("pid"),
                         offers_admitted=metrics.get("trunk_admitted"), records=metrics.get("trunk_records"),
                         round_period=(doc.get("home_round_periods") or None),
                         said=doc.get("said") or (doc.get("ops_said") or None))
            if doc.get("pid"):
                facts["rss_bytes"] = pid_rss_bytes(int(doc["pid"]))
            if not doc.get("started"):
                j.fail("its page says started=false")
            if lease.get("lost") or not lease.get("held"):
                j.fail("it does NOT hold its lease: it publishes nothing")
            if doc.get("last_error"):
                j.degrade(f"last error: {str(doc['last_error'])[:120]}")
            loop_cfg = doc.get("loop_cfg") or {}
            cad = cadence_s
            # the cadence: the round period each fragment's clock runs to (the sealed pacing: H learner steps a
            # round at the paced step time; the home recomputes it and shows it per fragment as clock.period_s)
            periods = [float((fr.get("clock") or {}).get("period_s")) for fr in (doc.get("fragments") or {}).values()
                       if isinstance((fr.get("clock") or {}).get("period_s"), (int, float))]
            if cad is None and periods:
                cad = max(periods)
                facts["cadence_source"] = f"the fragments' clock.period_s (H={loop_cfg.get('H')} steps a round)"
            facts["cadence_s"] = cad
            for fid, fr in sorted((doc.get("fragments") or {}).items(), key=lambda kv: int(kv[0])):
                seen_fragments.add(int(fid))
                last = fr.get("last") or {}
                learning = fr.get("learning") or {}
                reasons = fr.get("close_reasons") or {}
                updates = int(sum(v for k, v in reasons.items() if str(k).startswith("UPDATE")))
                halts = int(sum(v for k, v in reasons.items() if str(k).startswith("HALT")))
                f = {"fragment": int(fid), "home": h.get("name"), "version": fr.get("version"), "stopped": bool(fr.get("stopped")),
                     "sealed": bool(fr.get("sealed")), "records": fr.get("records"), "last_kind": last.get("kind"),
                     "last_reason": last.get("reason"), "updates": updates, "halts": halts,
                     "halt_consecutive": last.get("halt_consecutive"), "noops_since_update": learning.get("noops_since_update"),
                     "n_admitted_last": last.get("n_admitted"), "age_s": _newest_record_age(fr, now),
                     "close_reasons": {str(k): int(v) for k, v in reasons.items()},
                     # sealed operator pause: the home's page names the pause when the stop record is the operator's
                     "paused": (fr.get("paused") or None)}
                frs.append(f)
                if f["stopped"] and f["paused"]:
                    j.degrade(f"fragment {fid} is PAUSED by the operator (pause seq {f['paused'].get('seq')}): it publishes "
                              "nothing until the operator's resume (pause_run.py resume)")
                elif f["stopped"]:
                    j.fail(f"fragment {fid} is STOPPED (halted on a safety bound at version {f['version']}): it publishes nothing "
                           "until a person resumes it")
                elif halts and (last.get("halt_consecutive") or 0) >= 1:
                    j.degrade(f"fragment {fid} halted its last round ({last.get('halt_consecutive'):.0f} in a row)")
                if cad and f["age_s"] is not None and not f["stopped"] and not f["sealed"] and f["age_s"] > 4 * cad + 60:
                    j.degrade(f"fragment {fid}: newest version is {fmt_age(f['age_s'])} old against a cadence of {cad:.0f} s")
        else:
            j.unknown(f"its /status page ({err2 or 'HTTP ' + str(st2)})")
        facts["fragments"] = frs
        items.append(item(h.get("name", url), j.state, j.why, **facts))
    want = part.get("n_fragments")
    extra: dict[str, Any] = {"fragments_seen": len(seen_fragments), "fragments_expected": want,
                             "offers_refused_by_reason": refused_total}
    if want and seen_fragments and len(seen_fragments) < int(want):
        missing = sorted(set(range(int(want))) - seen_fragments)
        items.append(item("fragments without a home", FAILING,
                          [f"fragments {missing} are served by no home that answers: they publish nothing"], missing=missing))
    alive = pid_alive(part["launcher_pid_file"]) if part.get("launcher_pid_file") else None
    extra["launcher_alive"] = alive
    if alive is False:
        items.append(item("homes launcher", FAILING, ["the launcher that supervises the homes is not running"]))
    return role_doc("home", items, **extra)


# =========================================================================================== owner slots
def collect_owner(src: dict, *, stale_s: float = 120.0) -> dict:
    part = src.get("owner")
    if not part or not part.get("slots"):
        return role_doc("owner", [item("owner slots", UNKNOWN, ["no owner slot status file is named in the sources"])])
    now = time.time()
    items = []
    for s in part["slots"]:
        j = Judge()
        doc, err = read_json(s["status_file"])
        if not isinstance(doc, dict):
            j.unknown(f"{s['status_file']} ({err})")
            items.append(item(s.get("name", "slot"), j.state, j.why))
            continue
        age = max(0.0, now - float(doc.get("ts") or 0.0))
        folds_now, replayed = int(doc.get("folds_total") or 0), int(doc.get("replayed_folds") or 0)
        refusals = {k: v for k, v in (doc.get("refusals") or {}).items() if v}
        verified = int(doc.get("owner_guard_verified") or 0)
        admitted_raw = doc.get("evidence_admitted")
        admitted = int(admitted_raw) if admitted_raw is not None else folds_now
        fenced = float(doc.get("quarantine_evidence_fenced") or refusals.get("quarantine_evidence_fenced") or 0.0)
        rekeys = int(doc.get("keyframe_version_steps") or 0)
        unchanged = int(doc.get("unchanged_digest_versions") if doc.get("unchanged_digest_versions") is not None else rekeys)
        facts = {"slot": doc.get("slot"), "term": doc.get("term"), "phase": doc.get("phase"), "fenced": bool(doc.get("fenced")),
                 "status_age_s": round(age, 1), "folds_since_this_start": folds_now, "folds_replayed_at_start": replayed,
                 "folds_all": folds_now + replayed, "uptime_s": round(now - float(doc.get("started_ts") or now), 1),
                 "evidence_received": doc.get("evidence_received"), "cursor": doc.get("cursor"),
                 "owner_guard_verified": verified, "owner_guard_rejected": int(doc.get("owner_guard_rejected") or 0),
                 "evidence_admitted": admitted, "quarantine_evidence_fenced": fenced,
                 "keyframe_version_steps": rekeys, "unchanged_digest_versions": unchanged,
                 "pending_ack_rows": doc.get("pending_ack_rows"), "rss_bytes": doc.get("vm_rss_bytes"),
                 "checkpoints_written": doc.get("checkpoints_written"), "refusals": refusals,
                 "non_cohort_refused": doc.get("non_cohort_refused"),
                 "rows_dropped_by_reason": doc.get("rows_dropped_by_reason") or doc.get("said"),
                 "duplicates_of_folded_rows": doc.get("duplicates_of_folded_rows"), "relay_endpoint": doc.get("relay_endpoint"),
                 "pid": doc.get("pid"), "final": bool(doc.get("final"))}
        if doc.get("fenced"):
            j.fail("it is FENCED (another host holds this slot at a higher term): it folds nothing")
        if doc.get("final") or doc.get("phase") == "stopped":
            j.fail("it has stopped")
        elif age > stale_s:
            j.fail(f"its status file is {fmt_age(age)} old (written every few seconds while it lives): the slot is stalled or dead")
        elif doc.get("phase") != "serving":
            j.degrade(f"its phase is {doc.get('phase')!r}, not 'serving'")
        if verified > 0 and admitted == 0 and folds_now == 0:
            j.fail(f"ZERO ADMITTED EVIDENCE WITH VERIFIED FRAMES: owner_guard_verified={verified} evidence_admitted=0 "
                   f"quarantine_evidence_fenced={fenced:.0f} (check slot log for evidence_batch_zero_admit / quarantine fencing)")
        if unchanged > 0 or rekeys > 0:
            j.fail(f"VERSIONS MINTED WITH UNCHANGED DIGESTS: unchanged_digest_versions={unchanged} "
                   f"keyframe_version_steps={rekeys} quarantine_evidence_fenced={fenced:.0f}")
        elif fenced > 0:
            j.degrade(f"quarantine_evidence_fenced={fenced:.0f}: learner evidence was fenced by a quarantined expert")
        log = s.get("log")
        if log:
            text, _ = read_tail(log, 2 << 20)
            if text is not None:
                q_all = text.count("RELORA_KEY_QUARANTINED")
                q_idle = text.count("reason=no_evidence_window")
                facts["quarantine_lines"] = q_all
                facts["quarantine_lines_no_evidence_window"] = q_idle
                facts["outage_lines"] = text.count("backbone_outage")
                if q_all - q_idle > 0:
                    j.degrade(f"{q_all - q_idle} expert key quarantine line(s) with a reason other than no_evidence_window in its log")
        items.append(item(s.get("name", "slot"), j.state, j.why, **facts))
    alive = pid_alive(part["pid_file"]) if part.get("pid_file") else None
    if alive is False:
        items.append(item("owner host process", FAILING, ["the owner host is not running: its slots fold nothing"]))
    return role_doc("owner", items, host_alive=alive)


# =========================================================================================== validators
def collect_validators(src: dict, *, stale_s: float = 120.0) -> dict:
    part = src.get("validator")
    if not part:
        return role_doc("validator", [item("validators", UNKNOWN, ["no validator is named in the sources"])])
    now = time.time()
    items = []
    up = 0
    v_ca = part.get("ca")
    v_cert = part.get("client_cert") or part.get("cert")
    v_key = part.get("client_key") or part.get("key")
    signers = part.get("signers") or []
    for s in signers:
        j = Judge()
        st, _body, err = http_get(str(s["url"]).rstrip("/") + "/healthz", ca=v_ca, cert=v_cert, key=v_key, timeout=4.0)
        facts: dict[str, Any] = {"url": s["url"], "healthz": st}
        if st == 200:
            up += 1
            st2, stats, _ = http_json(str(s["url"]).rstrip("/") + "/stats", ca=v_ca, cert=v_cert, key=v_key, timeout=4.0)
            if st2 == 200 and isinstance(stats, dict):
                facts["stats"] = {k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool))}
                if stats.get("said"):
                    facts["refused_by_reason"] = stats["said"]
        elif st is None:
            alive = pid_alive(s["pid_file"]) if s.get("pid_file") else None
            if alive is None and not s.get("pid_file"):
                j.fail(f"it does not answer ({err})")
            else:
                j.fail(f"it does not answer ({err}); its process is {'running' if alive else 'NOT running' if alive is False else 'unknown'}")
        else:
            j.fail(f"/healthz answers {st}")
        items.append(item(s.get("name", s["url"]), j.state, j.why, **facts))
    if signers:
        jq = Judge()
        n = len(signers)
        need = int(part.get("threshold") or 0)
        if not need and (part.get("coordinator") or {}).get("url"):   # the coordinator's own page names the sealed threshold
            stc, cstats, _ = http_json(str(part["coordinator"]["url"]).rstrip("/") + "/stats", ca=v_ca, cert=v_cert, key=v_key, timeout=4.0)
            if stc == 200 and isinstance(cstats, dict) and type(cstats.get("threshold")) is int:
                need = int(cstats["threshold"])
        need = need or (n // 2 + 1)
        if up < need:
            jq.fail(f"ADMISSION QUORUM LOST: {up} of {n} signers answer, {need} needed: no learner or relay can be admitted")
        elif up < n:
            jq.degrade(f"{up} of {n} signers answer: admissions still pass ({need} needed) with no signer to spare")
        items.insert(0, item("admission quorum", jq.state, jq.why, signers=n, answering=up, needed=need))
    c = part.get("coordinator")
    if c:
        j = Judge()
        st, _b, err = http_get(str(c["url"]).rstrip("/") + "/healthz", ca=v_ca, cert=v_cert, key=v_key, timeout=4.0)
        facts = {"url": c["url"], "healthz": st}
        if st == 200:
            st2, stats, _ = http_json(str(c["url"]).rstrip("/") + "/stats", ca=v_ca, cert=v_cert, key=v_key, timeout=4.0)
            if st2 == 200 and isinstance(stats, dict):
                facts["stats"] = {k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool))}
                if stats.get("said"):
                    facts["refused_by_reason"] = stats["said"]
        elif st is None:
            j.fail(f"the admission coordinator does not answer ({err}): no learner can join")
        else:
            j.fail(f"the admission coordinator's /healthz answers {st}")
        items.append(item("admission coordinator", j.state, j.why, **facts))
    for a in part.get("assigners") or []:
        j = Judge()
        doc, err = read_json(a["status_file"])
        if not isinstance(doc, dict):
            j.unknown(f"{a['status_file']} ({err})")
            items.append(item(a.get("name", "assigner"), j.state, j.why))
            continue
        ts = doc.get("ts") or doc.get("time") or doc.get("updated_at")
        age = (now - float(ts)) if isinstance(ts, (int, float)) and ts > 1e9 else file_age_s(a["status_file"], now)
        facts = {"status_age_s": None if age is None else round(age, 1), "maps_published": doc.get("maps_published"),
                 **{k: v for k, v in doc.items() if k in ("epoch", "map_epoch", "hosts_live", "live_hosts", "leader", "validator_id")}}
        if age is not None and age > stale_s:
            j.fail(f"its status file is {fmt_age(age)} old: the assigner is stalled or dead (owner slots are not reassigned when a host dies)")
        items.append(item(a.get("name", "assigner"), j.state, j.why, **facts))
    for o in part.get("ownership") or []:
        j = Judge()
        alive = pid_alive(o["pid_file"]) if o.get("pid_file") else None
        facts = {"alive": alive}
        if alive is False:
            j.fail("its process is not running")
        elif alive is None:
            j.unknown("its pid file (an ownership validator has no status page: its liveness is its process and its log)")
        text, _ = read_tail(o.get("log"), 1 << 20) if o.get("log") else (None, "")
        if text is not None:
            facts["frozen_alarm_lines"] = text.count("OWNERSHIP_BLOCKS_FROZEN_ALARM")
            facts["log_age_s"] = file_age_s(o["log"], now)
        items.append(item(o.get("name", "ownership"), j.state, j.why, **facts))
    return role_doc("validator", items)


# =========================================================================================== corpus servers
def verify_canon_servers(verify: dict, urls: list, *, timeout_s: float = 60.0) -> tuple[Optional[bool], str]:
    """The launcher's own end-to-end check (a signed fetch of real blocks from every URL).  (ok, last lines);
    ok None when it could not be run."""
    if not verify or not verify.get("work_dir") or not verify.get("root_pub") or not urls:
        return None, "the sources name no work directory, pinned root key or URL for verify-canon-servers"
    argv = [sys.executable, "-u", str(REPO / "ops/launch/fine3/launch_common.py"), "verify-canon-servers",
            "--work-dir", str(verify["work_dir"]), "--root-pub", str(verify["root_pub"]), "--urls", ",".join(urls),
            "--timeout-s", str(max(5.0, min(30.0, timeout_s - 5.0)))]
    try:
        out = subprocess.run(argv, cwd=str(REPO), capture_output=True, text=True, timeout=timeout_s,
                             env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1"))
    except subprocess.TimeoutExpired:
        return False, f"verify-canon-servers did not finish in {timeout_s:.0f} s"
    except OSError as exc:
        return None, f"verify-canon-servers could not be started: {exc}"
    tail = " | ".join((out.stdout + out.stderr).strip().splitlines()[-3:])[:400]
    return out.returncode == 0, tail


def collect_data(src: dict, *, verify: bool = False, recent_s: float = 900.0) -> dict:
    part = src.get("data")
    if not part or not part.get("servers"):
        return role_doc("data", [item("corpus servers", UNKNOWN, ["no corpus server is named in the sources"])])
    now = time.time()
    items = []
    for s in part["servers"]:
        j = Judge()
        url = str(s["url"]).rstrip("/")
        st, _b, err = http_get(url + "/healthz", ca=part.get("ca"), timeout=5.0)
        facts: dict[str, Any] = {"url": url, "healthz": st}
        if st is None:
            alive = pid_alive(s["pid_file"]) if s.get("pid_file") else None
            j.fail(f"it does not answer ({err}); its process is {'running' if alive else 'NOT running' if alive is False else 'unknown'}")
        elif st != 200:
            j.fail(f"/healthz answers {st}")
        # /healthz/deep (when this tree has it): what the server last saw of its member store and its origin
        if st == 200:
            std, deep, _e = http_json(url + "/healthz/deep", ca=part.get("ca"), timeout=5.0)
            if std in (200, 503) and isinstance(deep, dict) and "failing" in deep:
                facts["deep"] = {"ok": deep.get("ok"), "failing": deep.get("failing"), "role": deep.get("role"),
                                 "refused": deep.get("refused"), "member_store": (deep.get("member_store") or {}).get("state"),
                                 "upstream": (deep.get("upstream") or {}).get("state")}
                if deep.get("failing"):
                    j.fail(f"/healthz/deep: its last look at {deep['failing']} FAILED (it answers /healthz 200 all the same)")
        text, _ = read_tail(s.get("log"), 1 << 20) if s.get("log") else (None, "")
        if text is not None:
            n = text.count("CANON_REPLICA_UPSTREAM_ERROR")
            facts["upstream_error_lines"] = n
            facts["log_age_s"] = file_age_s(s["log"], now)
            facts["said_lines"] = text.count("OPS_SAID")
            last = [ln for ln in text.splitlines() if "CANON_REPLICA_UPSTREAM_ERROR" in ln][-1:]
            if n and facts["log_age_s"] is not None and facts["log_age_s"] < recent_s:
                j.degrade(f"{n} CANON_REPLICA_UPSTREAM_ERROR line(s) in its log, the log written {fmt_age(facts['log_age_s'])} ago: "
                          f"it cannot reach its upstream ({last[0][-140:] if last else ''})")
        items.append(item(s.get("name", url), j.state, j.why, **facts))
    extra: dict[str, Any] = {"healthz_note": "/healthz is 200 whenever the process lives; only verify-canon-servers shows that blocks are served"}
    if verify:
        urls = list(part.get("sealed_urls") or [s["url"] for s in part["servers"]])
        ok, tail = verify_canon_servers(part.get("verify") or {}, urls)
        extra["verify"] = {"ok": ok, "tail": tail, "urls": urls}
        if ok is False:
            items.append(item("verify-canon-servers", FAILING, [f"a signed fetch of real blocks FAILED: {tail}"]))
        elif ok is None:
            items.append(item("verify-canon-servers", UNKNOWN, [tail]))
        else:
            items.append(item("verify-canon-servers", HEALTHY, [], tail=tail))
    return role_doc("data", items, **extra)


# =========================================================================================== learner
_STEP = re.compile(r'NATIVE_TRAIN_STEP (\{.*\})')
_HEALTH = re.compile(r'LEARNER_HEALTH (\{.*\})')


def learner_facts(work_dir: Any, *, now: Optional[float] = None) -> tuple[Optional[dict], str]:
    """What the operator's own learner says about itself, from its files (None, why) when unreadable."""
    now = time.time() if now is None else now
    lw = Path(work_dir)
    rank = lw / "volume" / "logs" / "rank0.log"
    text, err = read_tail(rank, 6 << 20)
    if text is None:
        return None, f"{rank} ({err})"
    facts: dict[str, Any] = {"work_dir": str(lw), "rank_log_age_s": file_age_s(rank, now)}
    steps = _STEP.findall(text)
    facts["steps_in_tail"] = len(steps)
    last_step: dict = {}
    if steps:
        try:
            last_step = json.loads(steps[-1])
        except ValueError:
            last_step = {}
    facts["step"] = last_step.get("step", last_step.get("batch_id"))
    facts["loss"] = last_step.get("loss")
    for k in ("ts", "time", "wall", "t"):
        if isinstance(last_step.get(k), (int, float)) and last_step[k] > 1e9:
            facts["last_step_age_s"] = max(0.0, now - float(last_step[k]))
            break
    losses = []
    for raw in steps[-40:]:
        try:
            v = json.loads(raw).get("loss")
        except ValueError:
            continue
        if isinstance(v, (int, float)):
            losses.append(float(v))
    facts["losses_recent"] = losses[-40:]
    facts["loss_nan"] = bool(re.search(r'"loss": (NaN|nan|Infinity|inf)', text[-200000:]))
    trunk: dict = {}
    control: dict = {}
    checkpoint_mode: Optional[str] = None
    for raw in _HEALTH.findall(text):
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        if isinstance(d.get("trunk"), dict):
            trunk = d["trunk"]
        if isinstance(d.get("control"), dict):
            control = d["control"]
        if isinstance(d.get("checkpoint_mode"), str):
            checkpoint_mode = d["checkpoint_mode"]
    if checkpoint_mode is None and isinstance(trunk.get("checkpoint_mode"), str):
        checkpoint_mode = trunk["checkpoint_mode"]
    facts["trunk_health"] = trunk
    facts["control_health"] = control
    facts["checkpoint_mode"] = checkpoint_mode
    facts["trunk_state"] = trunk.get("state")
    facts["last_merge_age_s"] = trunk.get("last_accept_age_s")
    facts["refused_reasons"] = trunk.get("refused_reasons") or []
    facts["fragments_refused"] = trunk.get("fragments_refused")
    tail = text[-400000:]
    facts["counts"] = {name: tail.count(name) for name in (
        "trunk_OUTAGE_ALARM", "relay_loss_ALARM", "relay_loss_CLEARED", "CANON_GRANT_PERSISTENT_ERROR_ALARM",
        "LEGACY_TRUNK_CHECKPOINT_ALERT", "digest_mismatch", "install_failed", "RANK_FAILED", "Traceback",
        "CANON_COMPLETION_ABANDONED", "OPS_SAID", "LEARNER_SAYS")}
    # merged / refused offers of THIS learner, when its log says so
    merged = re.findall(r'"offers_accepted": (\d+)', tail)
    if merged:
        facts["offers_merged"] = int(merged[-1])
    refused = re.findall(r'"offers_refused_in_records": (\d+)', tail)
    if refused:
        facts["offers_refused_in_records"] = int(refused[-1])
    # the learner's own counted offers (a LEARNER_OPS line, when this tree's learner prints one)
    ops_lines = re.findall(r"LEARNER_OPS (\{.*\})", tail)
    if ops_lines:
        try:
            _apply_learner_ops(facts, (json.loads(ops_lines[-1]) or {}), None, now)
        except ValueError:
            pass
    ups = noops = 0
    journal = lw / "volume" / "trunk_install_journal.jsonl"
    try:
        with open(journal, "rb") as fh:
            for ln in fh:
                if b'"kind": "update"' in ln or b'"kind":"update"' in ln:
                    ups += 1
                else:
                    noops += 1
        facts["trunk_installs_update"], facts["trunk_installs_noop"] = ups, noops
        facts["last_install_age_s"] = file_age_s(journal, now)
    except OSError:
        facts["trunk_installs_update"] = None
    exit_file = lw / "volume" / "supervisor_exit.json"
    if exit_file.exists():
        try:
            facts["supervisor_exit"] = exit_file.read_text()[:300]
        except OSError:
            facts["supervisor_exit"] = "(unreadable)"
    facts["alive"] = pid_alive(lw / "learner.pid")
    # the supervisor's own loopback status page (its port is in volume/status.port)
    try:
        port = int((lw / "volume" / "status.port").read_text().strip())
        st, page, _err = http_json(f"http://127.0.0.1:{port}/status", timeout=3.0)
        if st == 200 and isinstance(page, dict):
            ranks = page.get("ranks") or []
            native = (ranks[0].get("native") or {}) if ranks else {}
            facts.update(status_phase=page.get("phase"), status_steps=native.get("steps"), status_errors=list(page.get("errors") or [])[-3:],
                         clock_offset_ms=page.get("clock_offset_ms"), clock_source=page.get("clock_source"),
                         head_seq=page.get("head_seq"))
            hb = (page.get("last_heartbeat") or {}).get("time_unix_ms")
            if isinstance(hb, (int, float)):
                facts["last_heartbeat_age_s"] = max(0.0, now - hb / 1000.0)
            lo = page.get("learner_ops") or {}
            for body in lo.values() if isinstance(lo, dict) else []:
                if isinstance(body, dict):
                    _apply_learner_ops(facts, body, (body.get("_at") or {}), now)
                    break
            lh = page.get("learner_health") or {}
            for body in lh.values() if isinstance(lh, dict) else []:
                if isinstance(body, dict) and isinstance(body.get("trunk"), dict) and not trunk:
                    facts["trunk_health"] = body["trunk"]
                    facts["trunk_state"] = body["trunk"].get("state")
                    facts["last_merge_age_s"] = body["trunk"].get("last_accept_age_s")
    except (OSError, ValueError):
        pass
    facts["free_gib"] = disk_free_gib(lw)
    return facts, ""


def _apply_learner_ops(facts: dict, body: dict, at: Any, now: float) -> None:
    """The learner's own account of its offers: merged, refused by reason, age of the last merge (the age is
    as of the moment the line was printed; with the status page's print time it is brought to now)."""
    offers = body.get("offers") if isinstance(body.get("offers"), dict) else None
    if offers:
        facts["offers_sent"] = offers.get("sent")
        facts["offers_merged"] = offers.get("merged")
        facts["offers_late"] = offers.get("late")
        facts["offers_refused"] = offers.get("refused")
        facts["offers_refused_by_reason"] = offers.get("refused_by_reason") or {}
        facts["offers_stalled"] = bool(offers.get("stalled"))
        age = offers.get("last_merge_age_s")
        printed = (at or {}).get("offers") if isinstance(at, dict) else None
        if isinstance(age, (int, float)):
            facts["last_merge_age_s"] = round(float(age) + (max(0.0, now - float(printed)) if isinstance(printed, (int, float)) else 0.0), 1)
            facts["last_merge_age_is"] = "as of now" if isinstance(printed, (int, float)) else "as of the learner's last LEARNER_OPS line"
        facts["merge_source_ops"] = True
    ck = body.get("checkpointing") if isinstance(body.get("checkpointing"), dict) else None
    if ck:
        facts["checkpointing"] = {k: ck.get(k) for k in ("on", "reason", "refused", "floor_gib", "free_gib")}


def cohort_only_refusal(trunk_health: dict) -> bool:
    """True when the learner's "offers_refused" is ONLY the round cohort leaving it out, on a minority of its
    fragments: a home that samples a cohort refuses the offers outside it with the reason ``cohort``
    (mesh/runtime/trunk_syncer/wire.py REASON_COHORT), and three such rounds in a row on one fragment turn the
    learner's health to offers_refused although its offers are merged elsewhere (seen on a healthy two-learner
    run: 1 of 23 fragments, last merge 33 s before).  Any other reason, or half of the fragments, is a refusal."""
    if trunk_health.get("state") != "offers_refused":
        return False
    reasons = [r for r in (trunk_health.get("refused_reasons") or []) if r]
    refused, total = trunk_health.get("fragments_refused"), trunk_health.get("fragments")
    if reasons != ["cohort"] or not isinstance(refused, int) or not isinstance(total, int) or total <= 0:
        return False
    return refused * 2 < total


def collect_learners(src: dict, *, no_step_s: float = 600.0) -> dict:
    ls = src.get("learners") or []
    if not ls:
        return role_doc("learner", [item("learners", UNKNOWN, ["no learner of the operator's own is named in the sources "
                                                                 "(a volunteer's machine is never read)"])])
    items = []
    for l in ls:
        j = Judge()
        facts, err = learner_facts(l["work_dir"])
        if facts is None:
            j.unknown(err)
            items.append(item(l.get("name", "learner"), j.state, j.why))
            continue
        if facts.get("supervisor_exit"):
            j.fail(f"its supervisor ended: {facts['supervisor_exit'][:120]}")
        elif facts.get("alive") is False:
            j.fail("its process is not running")
        age = facts.get("last_step_age_s", facts.get("rank_log_age_s"))
        if facts["steps_in_tail"] == 0:
            j.degrade("no training step in its log yet")
        elif age is not None and age > no_step_s:
            j.fail(f"no training step for {fmt_age(age)}")
        ts = facts.get("trunk_state")
        facts["refusal_is_cohort_only"] = cohort_only_refusal(facts.get("trunk_health") or {})
        if ts and ts != "ok":
            reasons = ",".join(facts.get("refused_reasons") or [])
            msg = f"its trunk health is {ts!r}" + (f" (refused: {reasons})" if reasons else "")
            if facts["refusal_is_cohort_only"]:
                th = facts.get("trunk_health") or {}
                j.degrade(msg + f": {th.get('fragments_refused')} of {th.get('fragments')} fragments left its offers out of "
                                "their cohort three rounds in a row while the others merge them (by design with a sampled cohort)")
            else:
                (j.fail if ts in ("offers_refused", "offers_unmerged", "trunk_stalled") else j.degrade)(msg)
        cs = (facts.get("control_health") or {}).get("state")
        if cs == "operator_pause":
            j.degrade("it is HOLDING: the operators paused the whole run (by design; it resumes with the run)")
        elif cs and cs != "ok":
            j.fail(f"its control plane health is {cs!r}")
        if facts.get("offers_stalled"):
            j.fail(f"its own count says no offer of it has been merged for too long (merged {facts.get('offers_merged')}, "
                   f"refused by reason {facts.get('offers_refused_by_reason')})")
        if (facts.get("checkpointing") or {}).get("on") is False:
            j.degrade(f"it is NOT writing local checkpoints ({(facts.get('checkpointing') or {}).get('reason')})")
        if facts.get("loss_nan"):
            j.fail("a NaN or infinite loss in its log")
        c = facts["counts"]
        if c["LEGACY_TRUNK_CHECKPOINT_ALERT"]:
            j.degrade(f"{c['LEGACY_TRUNK_CHECKPOINT_ALERT']} checkpoint alert line(s): it is NOT writing local checkpoints (low disk?)")
        if c["digest_mismatch"] or c["install_failed"]:
            j.fail(f"digest_mismatch={c['digest_mismatch']} install_failed={c['install_failed']} in its log")
        facts["merge_source"] = (("the learner's own LEARNER_OPS count (merged, refused by reason, age of the last merge)"
                                  if facts.get("merge_source_ops") else
                                  "the learner's own LEARNER_HEALTH line (trunk.last_accept_age_s, refused_reasons)")
                                 + "; the homes' status page has no per-learner field")
        items.append(item(l.get("name", "learner"), j.state, j.why, **facts))
    return role_doc("learner", items)


# =========================================================================================== disks and memory
def collect_disks(src: dict) -> dict:
    disks = src.get("disks") or []
    if not disks:
        return role_doc("disk", [item("volumes", UNKNOWN, ["no volume is named in the sources"])])
    items = []
    for d in disks:
        j = Judge()
        free = disk_free_gib(d["path"])
        floor = d.get("floor_gib")
        facts = {"path": d["path"], "free_gib": None if free is None else round(free, 2), "floor_gib": floor}
        if free is None:
            j.unknown(f"{d['path']} (statvfs failed)")
        elif floor is None:
            j.unknown(f"no floor is known for {d['role']} (the sealed checkpoint floor was not read)")
        elif free < float(floor):
            j.fail(f"{free:.1f} GiB free, below its floor of {float(floor):.0f} GiB")
        elif free < float(floor) * 1.25:
            j.degrade(f"{free:.1f} GiB free, within a quarter of its floor of {float(floor):.0f} GiB")
        items.append(item(d["role"], j.state, j.why, **facts))
    return role_doc("disk", items)


def collect_memory(src: dict) -> dict:
    """Resident memory of each role's processes on this host, from their pid files (a fact, not a judgement:
    no memory ceiling is sealed; the deployment kit's unit files carry the ceilings)."""
    rows = []
    cands: list[tuple[str, Any]] = []
    for part, key in (("relays", "launcher_pid_file"), ("store", "launcher_pid_file"), ("homes", "launcher_pid_file"),
                      ("owner", "pid_file")):
        p = (src.get(part) or {}).get(key)
        if p:
            cands.append((part, p))
    v = src.get("validator") or {}
    for group in ("signers", "assigners", "ownership"):
        for e in v.get(group) or []:
            if e.get("pid_file"):
                cands.append((e.get("name", group), e["pid_file"]))
    if (v.get("coordinator") or {}).get("pid_file"):
        cands.append(("admission coordinator", v["coordinator"]["pid_file"]))
    for s in (src.get("data") or {}).get("servers") or []:
        if s.get("pid_file"):
            cands.append((s.get("name", "data"), s["pid_file"]))
    for l in src.get("learners") or []:
        cands.append((f"learner {l.get('name')}", str(Path(l["work_dir"]) / "learner.pid")))
    for name, pf in cands:
        try:
            pid = int(Path(pf).read_text().strip())
        except (OSError, ValueError):
            rows.append(item(name, UNKNOWN, [f"not read: {pf}"]))
            continue
        tree = _tree_rss(pid)
        rows.append(item(name, HEALTHY if tree is not None else UNKNOWN, [] if tree is not None else ["not read: process table"],
                         pid=pid, rss_bytes_with_children=tree))
    if not rows:
        rows = [item("memory", UNKNOWN, ["no pid file is named in the sources"])]
    return role_doc("memory", rows)


def _tree_rss(top: int) -> Optional[int]:
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return None
    kids: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, r = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = r * 1024
    if top not in rss:
        return None
    total, stack, seen = 0, [top], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss.get(p, 0)
        stack.extend(kids.get(p, []))
    return total


COLLECTORS = {
    "relay": collect_relays, "store": collect_store, "home": collect_homes, "owner": collect_owner,
    "validator": collect_validators, "data": collect_data, "learner": collect_learners, "disk": collect_disks,
    "memory": collect_memory,
}
