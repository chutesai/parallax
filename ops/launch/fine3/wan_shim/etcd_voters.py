#!/usr/bin/env python3
"""Simulator fixture: the control store voters of a run with regions (3 or 5 voters).

Does what ``launch_common.py etcd`` does for the simulator (the same binary, the same flags and sizes,
the same ``etcd_info.json``), with two differences that the regions need:
  * any number of voters the plan names, not three;
  * each voter runs in its own mount namespace (``unshare -Urm``: a user namespace, no root) whose
    /etc/hosts is the voter's own file, and the voters name each other ``v<i>.wan``: a peer on another
    site resolves to this voter's site address, where the delay proxy listens on the peer's port.
Stays alive until SIGTERM, then ends every voter by exact pid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _post(url: str, body: dict, timeout: float = 10.0) -> dict:
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def _hand_leadership_to(endpoints: list[str], want: int, names: list[str]) -> dict:
    """What an operator does with `etcdctl move-leader`: ask the present leader to hand leadership to the named
    voter, once. Returns who led before and after (asked of every voter)."""
    members = {m["name"]: m["ID"] for m in _post(endpoints[0] + "/v3/cluster/member/list", {})["members"]}
    target = members[names[want]]
    out: dict = {"wanted": names[want]}
    for attempt in range(5):
        status = [_post(ep + "/v3/maintenance/status", {}) for ep in endpoints]
        leader = status[0].get("leader")
        out.setdefault("leader_before", next((n for n, i in members.items() if i == leader), leader))
        if leader == target:
            break
        lead_ep = next((ep for ep, st in zip(endpoints, status) if st.get("header", {}).get("member_id") == leader), None)
        if lead_ep is None:
            time.sleep(1.0)
            continue
        try:
            _post(lead_ep + "/v3/maintenance/transfer-leadership", {"targetID": target})
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        time.sleep(1.5)
    leader = _post(endpoints[0] + "/v3/maintenance/status", {}).get("leader")
    out["leader_after"] = next((n for n, i in members.items() if i == leader), leader)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--etcd", required=True)
    ap.add_argument("--voter-plan", required=True)
    ap.add_argument("--heartbeat-interval", type=int, default=50)
    ap.add_argument("--election-timeout", type=int, default=500)
    args = ap.parse_args(argv)
    from ops.launch.fine3 import launch_common as LC
    from mesh.control.client import EtcdControlStore

    work = Path(args.work_dir).resolve()
    etcd_dir = work / "etcd"
    etcd_dir.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(args.voter_plan).read_text())
    voters = plan["voters"]
    token = "wan-" + hashlib.sha256(os.urandom(16)).hexdigest()[:16]
    initial = ",".join(f"{v['name']}={v['peer']}" for v in voters)
    stop = {"stop": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("stop", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("stop", True))
    procs: list[subprocess.Popen] = []
    nodes = []
    try:
        for v in voters:
            data = etcd_dir / v["name"]
            etcd_argv = [
                str(Path(args.etcd).resolve()), "--name", v["name"], "--data-dir", str(data),
                "--listen-client-urls", v["client"], "--advertise-client-urls", v["client"],
                "--listen-peer-urls", v["listen_peer"], "--initial-advertise-peer-urls", v["peer"],
                "--initial-cluster", initial, "--initial-cluster-token", token, "--initial-cluster-state", "new",
                "--listen-metrics-urls", v["metrics"], "--log-level", "error",
                "--heartbeat-interval", str(int(args.heartbeat_interval)),
                "--election-timeout", str(int(args.election_timeout)),
                "--auto-compaction-mode", str(LC.DEFAULT_ETCD_COMPACTION_MODE),
                "--auto-compaction-retention", str(LC.DEFAULT_ETCD_COMPACTION_RETENTION),
                "--quota-backend-bytes", str(int(LC.DEFAULT_ETCD_QUOTA_BACKEND_BYTES)),
                "--snapshot-count", str(int(LC.DEFAULT_ETCD_SNAPSHOT_COUNT)),
                "--max-wals", str(int(LC.DEFAULT_ETCD_MAX_WALS)), "--max-snapshots", str(int(LC.DEFAULT_ETCD_MAX_SNAPSHOTS)),
            ]
            wrapped = ["unshare", "-Urm", "sh", "-c", 'mount --bind "$0" /etc/hosts && exec "$@"', v["hosts_file"], *etcd_argv]
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": str(etcd_dir), "HOME": str(etcd_dir)}
            for go_var in ("GOMEMLIMIT", "GOGC"):
                if os.environ.get(go_var):
                    env[go_var] = os.environ[go_var]
            cores = v.get("cores")
            pre = (lambda _c=tuple(cores): os.sched_setaffinity(0, _c)) if cores else None
            log = (etcd_dir / f"{v['name']}.log").open("ab")
            proc = subprocess.Popen(wrapped, env=env, cwd=str(etcd_dir), stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, preexec_fn=pre)
            procs.append(proc)
            nodes.append({"index": v["index"], "name": v["name"], "client": v["client"], "peer": v["peer"],
                          "metrics": v["metrics"], "data": str(data), "pid": proc.pid, "site": v["site"]})
        endpoints = [n["client"] for n in nodes]
        deadline = time.monotonic() + 90.0
        cluster_id = None
        last = "not ready"
        while not stop["stop"]:
            if any(p.poll() is not None for p in procs):
                raise RuntimeError("a control store voter exited before readiness: "
                                   + "; ".join((etcd_dir / f"{v['name']}.log").read_text(errors="replace")[-600:] for v in voters))
            try:
                store = EtcdControlStore(endpoints, timeout=5.0)
                if store.revision() >= 1 and isinstance(store.cluster_id, int) and store.cluster_id > 0:
                    cluster_id = store.cluster_id
                    break
            except Exception as exc:
                last = str(exc)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"control store readiness timed out ({last})")
            time.sleep(0.1)
        leader_note = None
        if plan.get("leader") is not None:
            leader_note = _hand_leadership_to(endpoints, int(plan["leader"]), [v["name"] for v in voters])
            print(f"[etcd] leadership: {leader_note}", flush=True)
        info = {
            "leadership": leader_note,
            "cluster_id_hex": format(cluster_id, "x"), "endpoints": endpoints, "nodes": nodes,
            "client_ports": [int(n["client"].rsplit(":", 1)[1]) for n in nodes], "etcd_bin": str(args.etcd),
            "auto_compaction_mode": LC.DEFAULT_ETCD_COMPACTION_MODE,
            "auto_compaction_retention": LC.DEFAULT_ETCD_COMPACTION_RETENTION,
            "quota_backend_bytes": LC.DEFAULT_ETCD_QUOTA_BACKEND_BYTES, "snapshot_count": LC.DEFAULT_ETCD_SNAPSHOT_COUNT,
            "max_wals": LC.DEFAULT_ETCD_MAX_WALS, "max_snapshots": LC.DEFAULT_ETCD_MAX_SNAPSHOTS,
            "host": socket.gethostname(), "pid": os.getpid(), "wan_regions": True,
            "heartbeat_interval_ms": int(args.heartbeat_interval), "election_timeout_ms": int(args.election_timeout),
        }
        tmp = work / "etcd_info.json.tmp"
        tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
        os.replace(tmp, work / "etcd_info.json")
        print(f"[etcd] ETCD_READY cluster_id={info['cluster_id_hex']} endpoints={endpoints} voters={len(nodes)} regions=true", flush=True)
        while not stop["stop"]:
            time.sleep(0.25)
        print("[etcd] shutting down cleanly ...", flush=True)
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    os.kill(p.pid, signal.SIGTERM)
                except OSError:
                    pass
        t_end = time.monotonic() + 8.0
        for p in procs:
            try:
                p.wait(timeout=max(0.1, t_end - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.kill(p.pid, signal.SIGKILL)
                except OSError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
