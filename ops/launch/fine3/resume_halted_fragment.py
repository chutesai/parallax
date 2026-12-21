#!/usr/bin/env python
"""Resume a halted trunk fragment: sign the operator's statement and hand it to the run.

A run that seals ``legacy_trunk_home.halt_resume_pubkey`` holds a fragment stopped once its home's circuit
breaker tripped (three consecutive halts): over every restart and every takeover, until the holder of the
operator key says otherwise. This tool is how that person says it. It

1. reads the halt: from the status page of the home that holds the fragment (``--home-status-url``), or
   from the values given (``--halt-version``, ``--halt-digest``, ``--run-epoch``) when no home is up;
2. prints exactly what it is about to sign (run, run epoch, fragment, halted version, digest) and the
   public key of the seed it was given, and asks for the word ``resume`` (``--yes`` skips the question);
3. signs the statement with the operator seed (``--seed-file``: 32 raw bytes or 64 hex characters);
4. delivers it: ``--work-dir`` (the run's work directory: the control store's endpoints, cluster id and
   client certificate are read from it) or ``--etcd-endpoints`` writes it to the fragment's row in the
   control store, where the home that holds the fragment finds it within seconds and where a home that
   starts LATER (a restart, a takeover) finds it too; ``--home-url`` with ``--control-token-file`` posts it
   to one home's control endpoint (loopback); ``--out`` only writes the statement to a file.

The statement names one halt of one fragment of one run. It cannot resume a later halt, another fragment
or another run, and a home refuses (counts, logs) any statement that does not fit the halt it holds. Fix
what made the rounds halt BEFORE resuming: the home opens the next round at once.

    python ops/launch/fine3/resume_halted_fragment.py --seed-file /secure/halt-resume-operator.seed \\
        --fragment 7 --home-status-url http://127.0.0.1:9700/status --work-dir $WORK
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mesh.runtime.trunk_syncer import halt_resume as HR  # noqa: E402


class ResumeToolError(RuntimeError):
    pass


def read_seed(path: str | Path) -> bytes:
    raw = Path(path).read_bytes()
    if len(raw) == 32:
        return raw
    text = raw.decode("utf-8", errors="replace").strip()
    try:
        seed = bytes.fromhex(text)
    except ValueError:
        seed = b""
    if len(seed) != 32:
        raise ResumeToolError(f"{path}: an operator seed is 32 raw bytes or 64 hex characters")
    return seed


def halt_from_status(doc: Mapping[str, Any], fragment_id: int) -> dict:
    """The halt a home's status page shows for the fragment (``fragments.<p>.halted``)."""
    row = (doc.get("fragments") or {}).get(str(int(fragment_id)))
    if not isinstance(row, Mapping):
        raise ResumeToolError(f"the home's status has no fragment {fragment_id} (it serves {sorted(doc.get('fragments') or {})})")
    if "halted" not in row:
        raise ResumeToolError("the home's status names no halt: this run does not seal legacy_trunk_home.halt_resume_pubkey")
    info = row["halted"]
    if not isinstance(info, Mapping):
        raise ResumeToolError(f"fragment {fragment_id} is not halted on this home (version {row.get('version')}, "
                              f"stopped={row.get('stopped')})")
    return {"fragment_id": int(info["fragment_id"]), "run_epoch": int(info["run_epoch"]),
            "halt_version": int(info["halt_version"]), "halt_digest": str(info["halt_digest"])}


def fetch_status(url: str, timeout_s: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def store_of_work_dir(work_dir: str | Path) -> tuple[list[str], str]:
    """(endpoints, cluster id hex) of the run's control store from ``<work>/etcd_info.json``; the client
    certificate of a store with TLS is taken from the work directory as every launch command takes it."""
    work = Path(work_dir).resolve()
    try:
        info = json.loads((work / "etcd_info.json").read_text(encoding="utf-8"))
        endpoints = [str(e) for e in info["endpoints"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ResumeToolError(f"{work}/etcd_info.json does not name the control store: {exc}") from None
    from ops.launch.fine3 import launch_common as _LC

    _LC._propagate_etcd_tls_env_from_work(work)
    return endpoints, str(info.get("cluster_id_hex") or "")


def deliver_to_store(endpoints: Sequence[str], statement: Mapping[str, Any], *, cluster_id_hex: str = "") -> str:
    """Write the statement to the fragment's row of the control store. Returns the key written. A store
    at another host is spoken to over https only and only with its cluster id given."""
    from mesh.control.client import EtcdControlStore, Put

    eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in endpoints) if e]
    for ep in eps:
        host = ep.split("://", 1)[1].rsplit(":", 1)[0].strip("[]")
        if host in ("127.0.0.1", "localhost", "::1"):
            continue
        if not ep.lower().startswith("https://"):
            raise ResumeToolError(f"the control store endpoint {ep} is not on this host and is not https://")
        if not cluster_id_hex:
            raise ResumeToolError(f"the control store endpoint {ep} is not on this host: give --etcd-cluster-id "
                                  "(or --work-dir), or the statement goes to whatever store answers there")
    store = EtcdControlStore(eps, timeout=5.0, expected_cluster_id=(int(cluster_id_hex, 16) if cluster_id_hex else None))
    try:
        key = HR.store_key(str(statement["run_id"]), int(statement["fragment_id"]))
        store.txn([], [Put(key, json.dumps(dict(statement), sort_keys=True).encode("utf-8"))])
        return key
    finally:
        store.close()


def deliver_to_home(url: str, token: str, statement: Mapping[str, Any], timeout_s: float = 30.0) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/resume", data=json.dumps(dict(statement)).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "X-Mesh-Control-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ResumeToolError(f"the home refused: HTTP {exc.code} {exc.read().decode('utf-8', errors='replace')[:400]}") from None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-file", required=True, help="the operator seed (32 raw bytes or 64 hex characters); never the root seed")
    ap.add_argument("--run-id", default="", help="the run id (default: the one the home's status page names)")
    ap.add_argument("--fragment", type=int, required=True)
    ap.add_argument("--home-status-url", default="", help="status page of the home that holds the fragment: the halt is read from it")
    ap.add_argument("--halt-version", type=int, default=None, help="the halted version, when no home is up to read it from")
    ap.add_argument("--halt-digest", default="", help="the digest at the halt, when no home is up to read it from")
    ap.add_argument("--run-epoch", type=int, default=0, help="the run epoch (with --halt-version; default 0)")
    ap.add_argument("--expect-pubkey", default="", help="the sealed operator public key (hex): refuse a seed of another key")
    ap.add_argument("--work-dir", default="", help="the run's work directory: write the statement to the control store it names (etcd_info.json)")
    ap.add_argument("--etcd-endpoints", default="", help="comma separated control store endpoints: write the statement to the fragment's row")
    ap.add_argument("--etcd-cluster-id", default="", help="the control store's cluster id (hex), when the endpoints are to be checked against it")
    ap.add_argument("--home-url", default="", help="base URL of one home's control endpoint (loopback): post the statement to it")
    ap.add_argument("--control-token-file", default="", help="the home's control token file (with --home-url)")
    ap.add_argument("--out", default="", help="write the signed statement to this file")
    ap.add_argument("--yes", action="store_true", help="do not ask before signing")
    return ap


def main(argv: Sequence[str] | None = None, *, stdin=None, stdout=None) -> int:
    out = stdout or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        if not (args.work_dir or args.etcd_endpoints or args.home_url or args.out):
            raise ResumeToolError("nowhere to deliver the statement: give --work-dir, --etcd-endpoints, --home-url or --out")
        if args.work_dir and args.etcd_endpoints:
            raise ResumeToolError("give --work-dir or --etcd-endpoints, not both")
        run_id = str(args.run_id).strip()
        if args.home_url and not args.control_token_file:
            raise ResumeToolError("--home-url needs --control-token-file")
        if args.home_status_url:
            status = fetch_status(args.home_status_url)
            info = halt_from_status(status, args.fragment)
            if run_id and status.get("run_id") not in (None, run_id):
                raise ResumeToolError(f"--run-id {run_id!r} is not the run of that home ({status.get('run_id')!r})")
            run_id = run_id or str(status.get("run_id") or "")
            if args.halt_version is not None and int(args.halt_version) != info["halt_version"]:
                raise ResumeToolError(f"--halt-version {args.halt_version} is not the halt the home shows (version {info['halt_version']})")
            if args.halt_digest and args.halt_digest != info["halt_digest"]:
                raise ResumeToolError("--halt-digest is not the digest the home shows for the halt")
        elif args.halt_version is not None and args.halt_digest:
            info = {"fragment_id": int(args.fragment), "run_epoch": int(args.run_epoch),
                    "halt_version": int(args.halt_version), "halt_digest": str(args.halt_digest)}
        else:
            raise ResumeToolError("the halt is not named: give --home-status-url, or --halt-version and --halt-digest")
        if not run_id:
            raise ResumeToolError("the run is not named: give --run-id")
        seed = read_seed(args.seed_file)
        statement = HR.sign_statement(seed, run_id=run_id, **info)
        if args.expect_pubkey and statement["pubkey_hex"] != args.expect_pubkey.strip().lower():
            raise ResumeToolError(f"the seed's public key is {statement['pubkey_hex']}, not the expected {args.expect_pubkey}")
        print("ABOUT TO SIGN the resume of a halted trunk fragment:", file=out)
        for key in ("run_id", "run_epoch", "fragment_id", "halt_version", "halt_digest"):
            print(f"  {key:13s} {statement[key]}", file=out)
        print(f"  operator key  {statement['pubkey_hex']}", file=out)
        print("  the home opens the fragment's next round as soon as it has the statement", file=out, flush=True)
        if not args.yes:
            print("type 'resume' to sign and deliver: ", end="", file=out, flush=True)
            if (stdin or sys.stdin).readline().strip() != "resume":
                print("not confirmed: nothing signed was delivered", file=out)
                return 2
        if args.out:
            Path(args.out).write_text(json.dumps(statement, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"statement written: {args.out}", file=out)
        if args.work_dir or args.etcd_endpoints:
            if args.work_dir:
                endpoints, cluster_id = store_of_work_dir(args.work_dir)
            else:
                endpoints, cluster_id = args.etcd_endpoints.split(","), args.etcd_cluster_id.strip()
            key = deliver_to_store(endpoints, statement, cluster_id_hex=cluster_id)
            print(f"statement written to the control store: {key}", file=out)
        if args.home_url:
            token = Path(args.control_token_file).read_text(encoding="utf-8").strip()
            print(f"home answered: {json.dumps(deliver_to_home(args.home_url, token, statement), sort_keys=True)}", file=out)
        return 0
    except ResumeToolError as exc:
        print(f"REFUSED: {exc}", file=out)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
