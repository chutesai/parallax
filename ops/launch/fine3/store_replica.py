#!/usr/bin/env python3
"""A non-voting replica of the control store on another host, and the restore of the voters from it.

Why. With all three control store voters on one host (the only placement measured to hold across four
regions: unpublished engineering notes) the loss of that host stops the control plane. This file is the operator's way back:
a live copy of the store on another host that costs the voters nothing, and a restore of three voters from that
copy that the relays accept as THE SAME store.

What was found with the real binaries (v3.5.17; tests/control/test_store_replica_restore.py):
  * a non-voting member ("learner" in the store's own words; "replica" here, because this project's learners
    are something else) receives every committed entry and takes no part in a commit: the voters do not wait
    for it;
  * this version of the store allows ONE such member per cluster ("too many learner members"): a second
    live copy is not possible; a second host can only hold periodic snapshots (``snapshot`` below);
  * a replica cannot be turned into the cluster by the store's own "force new cluster" start: it stops
    with "removed all voters";
  * **the control plane itself refuses a replica**: as soon as the store lists a member that is not one of
    its certified voters the heads leader stops publishing ("etcd member ... maps to 0 certified
    identities", mesh/control/quorum.py), heads go stale after 60 s and the fleet stops. Seen in the 256
    rung `567efd0de_n256_store_restore_10s` (unpublished engineering notes). A live replica therefore needs the
    system's own membership ceremony, which this file does not do. What remains without it is a SNAPSHOT
    taken over the store's client port every so often from another host (``snapshot``; nothing in the
    store's membership changes) and ``restore --from-snapshot``: everything committed after the snapshot
    is lost;
  * what works at the store: stop the replica, and build three NEW voter data directories from its database file with
    the store's snapshot restore, giving them the ORIGINAL member names, peer addresses and cluster token.
    The cluster id and the member ids are derived from exactly these, so the restored cluster has the
    SAME cluster id (the relays pin it: a store with another id is refused as foreign) and the same
    revisions. It follows that the voters' peer addresses must be NAMES that can be pointed at another
    host (a hosts file entry or DNS), not addresses of the lost host.

What is NOT guaranteed: the replica is behind the voters by whatever was committed and not yet delivered
to it when the voters died. Those changes are lost, although the voters had acknowledged them. The test
measures it (a writer that stops at the kill).

Commands (the same functions are used by the test and by the simulator's driver):
  add      --endpoints URL[,URL] --peer-url URL         register the replica (retries while the cluster
                                                        says it is not healthy yet); prints the member id
  argv     --voter-argv-json FILE --name r0 --data-dir D --client-url URL --peer-url URL
                                                        the command line to start the replica with (a
                                                        voter's own command line with its identity replaced)
  status   --endpoints URL[,URL] --replica-url URL      revisions of the voters and of the replica
  restore  --etcdctl BIN (--from REPLICA_DATA_DIR | --from-snapshot FILE) --token T --voter name=peer_url=data_dir (three times)
                                                        new voter data directories; an existing directory
                                                        is moved aside, never deleted
  snapshot --etcdctl BIN --endpoint URL --out FILE      one snapshot file (for a second host)
TLS: the store client's usual environment (MESH_ETCD_TLS_CA / _CERT / _KEY).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

IDENTITY_FLAGS = ("--name", "--data-dir", "--listen-client-urls", "--advertise-client-urls", "--listen-peer-urls",
                  "--initial-advertise-peer-urls", "--initial-cluster", "--initial-cluster-state",
                  "--listen-metrics-urls")


def flag(argv: Sequence[str], name: str) -> str | None:
    """The value of ``--name value`` or ``--name=value`` in a command line."""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return str(argv[i + 1])
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def with_flags(argv: Sequence[str], changes: dict[str, str | None]) -> list[str]:
    """``argv`` with the named flags set to the given values (None: the flag is dropped)."""
    out: list[str] = []
    i = 0
    seen: set[str] = set()
    argv = list(argv)
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if name in changes:
            seen.add(name)
            if changes[name] is not None:
                out += [name, str(changes[name])]
            i += 1 if "=" in a else 2
            continue
        out.append(a)
        i += 1
    for name, value in changes.items():
        if name not in seen and value is not None:
            out += [name, str(value)]
    return out


def replica_argv(voter_argv: Sequence[str], *, name: str, data_dir: str, client_url: str, peer_url: str,
                 metrics_url: str | None = None) -> list[str]:
    """The replica's command line: a voter's own, with its identity replaced and the cluster it joins named."""
    cluster = flag(voter_argv, "--initial-cluster")
    if not cluster:
        raise ValueError("the voter's command line names no --initial-cluster")
    return with_flags(voter_argv, {
        "--name": name, "--data-dir": data_dir, "--listen-client-urls": client_url, "--advertise-client-urls": client_url,
        "--listen-peer-urls": peer_url, "--initial-advertise-peer-urls": peer_url,
        "--initial-cluster": f"{cluster},{name}={peer_url}", "--initial-cluster-state": "existing",
        "--listen-metrics-urls": metrics_url,
    })


def _store(endpoints: Sequence[str], **kw):
    from mesh.control.client import EtcdControlStore

    return EtcdControlStore(list(endpoints), **kw)


def add_replica(endpoints: Sequence[str], peer_url: str, *, wait_s: float = 60.0) -> int:
    """Register a non-voting member. The store refuses while it does not consider itself healthy (the first
    seconds after its start): asked again until ``wait_s`` has passed."""
    from mesh.control.client import AmbiguousCommit, StoreError

    store = _store(endpoints)
    end = time.monotonic() + wait_s
    while True:
        try:
            for m in store.member_list():
                if list(getattr(m, "peer_urls", ()) or ()) == [peer_url]:
                    return int(m.id)                      # registered by an earlier call
            return int(store.member_add([peer_url], is_learner=True).id)
        except (StoreError, AmbiguousCommit) as exc:
            # "unhealthy cluster" is the store's refusal BEFORE it proposes the change; the list read at the
            # top of the loop finds a registration that did happen
            if "unhealthy" not in str(exc) or time.monotonic() >= end:
                raise
            time.sleep(0.5)


def status(endpoints: Sequence[str], replica_url: str) -> dict[str, Any]:
    """The voters' revision (a linearizable read) and the replica's own (a local read of the replica)."""
    voters_rev = _store(endpoints).revision()
    replica = _store([replica_url])
    _rows, replica_rev, _more, _count = replica.range("\x00", count_only=True, serializable=True)
    return {"voters_revision": int(voters_rev), "replica_revision": int(replica_rev),
            "replica_behind_by_revisions": int(voters_rev) - int(replica_rev)}


def restore(etcdctl: str, replica_data_dir: str, voters: Sequence[dict[str, str]], token: str, *,
            snapshot_file: str | None = None, bump_revision: int = 0) -> dict[str, Any]:
    """Three (or as many as given) NEW voter data directories from the stopped replica's database, or from a
    snapshot file (``snapshot_file``: made by ``snapshot``; its integrity hash is checked), with the original
    names, peer addresses and token: the same cluster id. ``voters``: ``{name, peer, data}`` each.

    ``bump_revision`` (> 0): the restored store's revision is raised by this much and that point is marked
    compacted (the store's own restore options). What was committed after the copy is lost; without the
    bump the restored store would give the SAME revision numbers again to different changes, and a client
    that follows the store from the revision it saw last would silently miss them. With it no revision is
    used twice, and a follower that asks for a revision inside the bump is told "compacted" and reads the
    store again from the start. Give at least the number of revisions that may have been lost; the
    default of the ``restore`` command is 1,000,000."""
    db = Path(snapshot_file) if snapshot_file else Path(replica_data_dir) / "member" / "snap" / "db"
    if not db.is_file():
        raise SystemExit(f"no database file at {db} (is this a replica's data directory, and is the replica stopped?)")
    bump = ["--bump-revision", str(int(bump_revision)), "--mark-compacted"] if int(bump_revision) > 0 else []
    initial = ",".join(f"{v['name']}={v['peer']}" for v in voters)
    t0 = time.monotonic()
    moved: dict[str, str] = {}
    for v in voters:
        data = Path(v["data"])
        if data.exists():
            aside = data.with_name(f"{data.name}.before-restore-{int(time.time())}")
            data.rename(aside)                            # never deleted here
            moved[v["name"]] = str(aside)
        out = subprocess.run(
            [str(etcdctl), "snapshot", "restore", str(db), *([] if snapshot_file else ["--skip-hash-check"]), *bump,
             "--data-dir", str(data), "--name", v["name"],
             "--initial-cluster", initial, "--initial-cluster-token", str(token),
             "--initial-advertise-peer-urls", v["peer"]],
            capture_output=True, text=True, env={**os.environ, "ETCDCTL_API": "3"})
        if out.returncode != 0:
            raise SystemExit(f"restore of {v['name']} failed: {(out.stderr or out.stdout)[-600:]}")
    return {"restored_voters": [v["name"] for v in voters], "from": str(db), "database_bytes": db.stat().st_size,
            "moved_aside": moved, "seconds": round(time.monotonic() - t0, 3), "bump_revision": int(bump_revision)}


def snapshot(etcdctl: str, endpoint: str, out_path: str) -> dict[str, Any]:
    t0 = time.monotonic()
    env = {**os.environ, "ETCDCTL_API": "3"}
    args = [str(etcdctl), "--endpoints", endpoint]
    for var, opt in (("MESH_ETCD_TLS_CA", "--cacert"), ("MESH_ETCD_TLS_CERT", "--cert"), ("MESH_ETCD_TLS_KEY", "--key")):
        if os.environ.get(var):
            args += [opt, os.environ[var]]
    out = subprocess.run([*args, "snapshot", "save", str(out_path)], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise SystemExit(f"snapshot failed: {(out.stderr or out.stdout)[-600:]}")
    return {"file": str(out_path), "bytes": Path(out_path).stat().st_size, "seconds": round(time.monotonic() - t0, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--endpoints", required=True)
    a.add_argument("--peer-url", required=True)
    g = sub.add_parser("argv")
    g.add_argument("--voter-argv-json", required=True)
    for name in ("--name", "--data-dir", "--client-url", "--peer-url"):
        g.add_argument(name, required=True)
    s = sub.add_parser("status")
    s.add_argument("--endpoints", required=True)
    s.add_argument("--replica-url", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--etcdctl", required=True)
    r.add_argument("--from", dest="src", default="")
    r.add_argument("--from-snapshot", dest="snap", default="")
    r.add_argument("--token", required=True)
    r.add_argument("--voter", action="append", required=True, metavar="name=peer_url=data_dir")
    r.add_argument("--bump-revision", type=int, default=1_000_000,
                   help="raise the restored store's revision by this much and mark it compacted (0: not at all)")
    n = sub.add_parser("snapshot")
    n.add_argument("--etcdctl", required=True)
    n.add_argument("--endpoint", required=True)
    n.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "add":
        doc: Any = {"member_id": add_replica(args.endpoints.split(","), args.peer_url)}
    elif args.cmd == "argv":
        doc = replica_argv(json.loads(Path(args.voter_argv_json).read_text()), name=args.name, data_dir=args.data_dir,
                           client_url=args.client_url, peer_url=args.peer_url)
    elif args.cmd == "status":
        doc = status(args.endpoints.split(","), args.replica_url)
    elif args.cmd == "restore":
        voters = []
        for item in args.voter:
            name, peer, data = item.split("=", 2)
            voters.append({"name": name, "peer": peer, "data": data})
        doc = restore(args.etcdctl, args.src, voters, args.token, snapshot_file=args.snap or None,
                      bump_revision=args.bump_revision)
    else:
        doc = snapshot(args.etcdctl, args.endpoint, args.out)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
