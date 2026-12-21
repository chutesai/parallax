#!/usr/bin/env python
"""Pause and resume the trunk of a whole run: the operator's tool (sealed ``legacy_trunk_home.operator_pause``).

Design: ops/launch/fine3/OPERATOR_PAUSE.md. The key is the operator key that resumes a halted fragment
(``legacy_trunk_home.halt_resume_pubkey``); the seed is read from a file and never leaves this process.

    pause_run.py status --work-dir $WORK
        prints the run's pause row and, per home, each fragment: open, paused (seq), halted (not paused).
        Exit 0: no pause in force; 10: a pause is in force (the row says pause, or a fragment is paused).

    pause_run.py pause  --work-dir $WORK --seed-file /secure/halt-resume-operator.seed
        prints the statement (run, seq, time), asks for the word ``pause``, signs, writes the run's row.
        Every home then pauses each fragment at its next round boundary (a record in the fragment's chain);
        learners that install the record hold their training step.

    pause_run.py resume --work-dir $WORK --seed-file /secure/halt-resume-operator.seed
        asks for the word ``resume``; (1) replaces the row by the signed resume of that pause, so nothing
        further pauses; (2) for every fragment a home shows paused BY THAT PAUSE, signs the resume statement
        for its pause record (resume_halted_fragment.py's statement) into the fragment's row. A fragment
        stopped by its circuit breaker is listed and left alone. A home that is down keeps its fragments
        paused: run ``resume`` again when it is back (the command is idempotent). Exit 0 when every paused
        fragment it could see was given its statement and no home was unreachable, else 3.

The homes' status pages come from ``<work>/trunk_home_config.json`` (loopback ports: run this on the host
of the homes) or from ``--home-status-url`` (repeatable). The control store comes from ``--work-dir`` or
``--etcd-endpoints`` [``--etcd-cluster-id``].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mesh.runtime.trunk_syncer import halt_resume as HR  # noqa: E402
from mesh.runtime.trunk_syncer import operator_pause as OP  # noqa: E402
from ops.launch.fine3 import resume_halted_fragment as RT  # noqa: E402

EXIT_OK, EXIT_REFUSED, EXIT_NOT_CONFIRMED, EXIT_INCOMPLETE, EXIT_PAUSED = 0, 1, 2, 3, 10


class PauseToolError(RuntimeError):
    pass


def open_store(args):
    """The run's control store (the same care as resume_halted_fragment.deliver_to_store: a store on
    another host only over https and only with its cluster id)."""
    from mesh.control.client import EtcdControlStore

    if args.work_dir and args.etcd_endpoints:
        raise PauseToolError("give --work-dir or --etcd-endpoints, not both")
    if args.work_dir:
        try:
            endpoints, cluster_id = RT.store_of_work_dir(args.work_dir)
        except RT.ResumeToolError as exc:
            raise PauseToolError(str(exc)) from None
    elif args.etcd_endpoints:
        endpoints, cluster_id = args.etcd_endpoints.split(","), args.etcd_cluster_id.strip()
    else:
        raise PauseToolError("the control store is not named: give --work-dir or --etcd-endpoints")
    eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in endpoints) if e]
    for ep in eps:
        host = ep.split("://", 1)[1].rsplit(":", 1)[0].strip("[]")
        if host in ("127.0.0.1", "localhost", "::1"):
            continue
        if not ep.lower().startswith("https://"):
            raise PauseToolError(f"the control store endpoint {ep} is not on this host and is not https://")
        if not cluster_id:
            raise PauseToolError(f"the control store endpoint {ep} is not on this host: give --etcd-cluster-id (or --work-dir)")
    return EtcdControlStore(eps, timeout=5.0, expected_cluster_id=(int(cluster_id, 16) if cluster_id else None))


def read_row(store, run_id: str) -> dict | None:
    row, _rev = store.get(OP.store_key(run_id))
    if row is None:
        return None
    try:
        doc = json.loads(bytes(row.value).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {"unreadable": True}
    return doc if isinstance(doc, dict) else {"unreadable": True}


def verified_row(row: Mapping[str, Any] | None, run_id: str, pubkey_hex: str) -> "OP.Statement | None":
    """The row's statement when it is signed by this operator key for this run, else None (no row, an
    unreadable one, another key's: such a row is in force nowhere, the homes refuse it)."""
    if not isinstance(row, Mapping) or not pubkey_hex:
        return None
    try:
        return OP.OperatorPauseAuthority(run_id=run_id, pubkey=bytes.fromhex(pubkey_hex)).check_statement(row)
    except (OP.OperatorPauseError, ValueError):
        return None


def pause_in_force(ours: "OP.Statement | None", frags: Sequence[Mapping[str, Any]]) -> bool:
    """A fragment is paused, or the operator's pause statement is in the row and some open fragment has
    not recorded its seq yet (it will pause at its next round boundary)."""
    if any(f["state"] == "paused" for f in frags):
        return True
    if ours is None or ours.action != OP.ACTION_PAUSE:
        return False
    return (not frags) or any(f["state"] == "open" and int(f["pause_seq_recorded"]) < int(ours.seq) for f in frags)


def write_row(store, key: str, statement: Mapping[str, Any]) -> None:
    from mesh.control.client import Put

    store.txn([], [Put(key, json.dumps(dict(statement), sort_keys=True).encode("utf-8"))])


def status_urls(args) -> list[str]:
    urls = [str(u) for u in (args.home_status_url or [])]
    if not urls and args.work_dir:
        cfg = Path(args.work_dir) / "trunk_home_config.json"
        try:
            homes = json.loads(cfg.read_text(encoding="utf-8")).get("homes") or []
            urls = [f"http://127.0.0.1:{int(h['status_port'])}/status" for h in homes]
        except (OSError, ValueError, KeyError, TypeError):
            urls = []
    return urls


def read_homes(urls: Sequence[str]) -> tuple[list[dict], list[str]]:
    """(status documents, URLs that did not answer)."""
    docs, down = [], []
    for url in urls:
        try:
            doc = RT.fetch_status(url, timeout_s=8.0)
            if not isinstance(doc, dict):
                raise ValueError("not a JSON object")
            docs.append(dict(doc, _url=url))
        except Exception as exc:  # noqa: BLE001 - a home that is down is named, not fatal
            down.append(f"{url} ({type(exc).__name__}: {exc})")
    return docs, down


def fragment_states(docs: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = []
    for doc in docs:
        for fid, row in sorted((doc.get("fragments") or {}).items(), key=lambda kv: int(kv[0])):
            paused, halted = row.get("paused"), row.get("halted")
            if isinstance(paused, Mapping):
                state = "paused"
            elif isinstance(halted, Mapping):
                state = "halted"
            elif row.get("sealed"):
                state = "sealed"
            elif row.get("stopped"):
                state = "stopped"
            else:
                state = "open"
            out.append({"fragment": int(fid), "home": str(doc.get("self_relay") or doc.get("_url")), "state": state,
                        "version": row.get("version"), "pause_seq": (int(paused["seq"]) if isinstance(paused, Mapping) else None),
                        "pause_seq_recorded": int(row.get("pause_seq_recorded") or 0),
                        "info": (dict(paused) if isinstance(paused, Mapping) else dict(halted) if isinstance(halted, Mapping) else None),
                        "sealed_operator_pause": "paused" in row})
    return out


def highest_seq(row: Mapping[str, Any] | None, docs: Sequence[Mapping[str, Any]], frags: Sequence[Mapping[str, Any]]) -> int:
    seqs = [0]
    if isinstance(row, Mapping) and type(row.get("seq")) is int:
        seqs.append(int(row["seq"]))
    for doc in docs:
        op = doc.get("operator_pause") or {}
        seqs += [int(op.get("armed_seq") or 0), int(op.get("resumed_seq") or 0)]
    seqs += [int(f["pause_seq_recorded"]) for f in frags]
    return max(seqs)


def run_id_of(args, docs: Sequence[Mapping[str, Any]]) -> str:
    named = str(args.run_id or "").strip()
    seen = sorted({str(d.get("run_id")) for d in docs if d.get("run_id")})
    if len(seen) > 1:
        raise PauseToolError(f"the homes name more than one run: {seen}")
    if named and seen and seen[0] != named:
        raise PauseToolError(f"--run-id {named!r} is not the run of the homes ({seen[0]!r})")
    run_id = named or (seen[0] if seen else "")
    if not run_id and args.work_dir:
        try:
            run_id = str(json.loads((Path(args.work_dir) / "trunk_home_config.json").read_text(encoding="utf-8")).get("run_id") or "")
        except (OSError, ValueError):
            run_id = ""
    if not run_id:
        raise PauseToolError("the run is not named: give --run-id (no home answered to name it)")
    return run_id


def _confirm(word: str, args, stdin, out) -> bool:
    if args.yes:
        return True
    print(f"type '{word}' to sign and deliver: ", end="", file=out, flush=True)
    if (stdin or sys.stdin).readline().strip() != word:
        print("not confirmed: nothing signed was delivered", file=out)
        return False
    return True


def _print_fragments(frags: Sequence[Mapping[str, Any]], down: Sequence[str], out) -> None:
    for f in frags:
        extra = f" seq={f['pause_seq']}" if f["state"] == "paused" else ""
        print(f"  fragment {f['fragment']:>3}  {f['state']:<7}{extra}  version={f['version']}  home={f['home']}", file=out)
    for d in down:
        print(f"  HOME NOT REACHED: {d}", file=out)


def cmd_status(args, stdin, out) -> int:
    docs, down = read_homes(status_urls(args))
    frags = fragment_states(docs)
    run_id = run_id_of(args, docs)
    store = open_store(args)
    try:
        row = read_row(store, run_id)
    finally:
        store.close()
    action = (row or {}).get("action")
    expect = str(args.expect_pubkey or "").strip().lower() or str((row or {}).get("pubkey_hex") or "")
    ours = verified_row(row, run_id, expect)
    signer = ("signed by the key given with --expect-pubkey" if (ours is not None and args.expect_pubkey) else
              "signature consistent with the key it names (give --expect-pubkey to check it is the sealed operator key)" if ours is not None
              else "NOT a valid statement of the expected key: the homes refuse it")
    print(f"run {run_id}: pause row: " + ("none" if row is None else f"{action} seq={row.get('seq')} issued_at_ms={row.get('issued_at_ms')} ({signer})"), file=out)
    if frags and not any(f["sealed_operator_pause"] for f in frags):
        print("  the homes' status pages name no pause: this run does not seal legacy_trunk_home.operator_pause", file=out)
    _print_fragments(frags, down, out)
    n_paused = sum(1 for f in frags if f["state"] == "paused")
    in_force = pause_in_force(ours, frags)
    print(f"PAUSE_STATUS in_force={str(in_force).lower()} paused={n_paused} halted={sum(1 for f in frags if f['state'] == 'halted')} "
          f"open={sum(1 for f in frags if f['state'] == 'open')} fragments_seen={len(frags)} homes_not_reached={len(down)}", file=out)
    return EXIT_PAUSED if in_force else EXIT_OK


def cmd_pause(args, stdin, out) -> int:
    docs, down = read_homes(status_urls(args))
    frags = fragment_states(docs)
    run_id = run_id_of(args, docs)
    if frags and not any(f["sealed_operator_pause"] for f in frags):
        raise PauseToolError("the homes' status pages name no pause: this run does not seal legacy_trunk_home.operator_pause")
    seed = RT.read_seed(args.seed_file)
    store = open_store(args)
    try:
        from nacl.signing import SigningKey

        my_pub = bytes(SigningKey(seed).verify_key).hex()
        row = read_row(store, run_id)
        ours = verified_row(row, run_id, my_pub)          # a row of another key counts for nothing (the homes refuse it)
        if pause_in_force(ours, frags) and (ours is not None and ours.action == OP.ACTION_PAUSE or frags) and not args.seq:
            raise PauseToolError(f"a pause is already in force (seq {ours.seq if ours is not None else '?'}): resume it first, "
                                 "or give --seq to sign a new one")
        top = highest_seq((row if ours is not None else None), docs, frags)
        seq = int(args.seq) if args.seq else top + 1
        if seq <= top:
            raise PauseToolError(f"--seq {seq} is not above the highest seq in use ({top}): the homes would ignore it")
        statement = OP.sign_statement(seed, run_id=run_id, action=OP.ACTION_PAUSE, seq=seq, issued_at_ms=int(time.time() * 1000))
        if args.expect_pubkey and statement["pubkey_hex"] != args.expect_pubkey.strip().lower():
            raise PauseToolError(f"the seed's public key is {statement['pubkey_hex']}, not the expected {args.expect_pubkey}")
        print("ABOUT TO SIGN a PAUSE of the trunk of the whole run:", file=out)
        for key in ("run_id", "action", "seq", "issued_at_ms"):
            print(f"  {key:13s} {statement[key]}", file=out)
        print(f"  operator key  {statement['pubkey_hex']}", file=out)
        print(f"  homes seen: {len(docs)}, not reached: {len(down)}; every home pauses each of its fragments at the next round "
              "boundary; learners hold their step when they install the pause record", file=out, flush=True)
        if not _confirm("pause", args, stdin, out):
            return EXIT_NOT_CONFIRMED
        if args.out:
            Path(args.out).write_text(json.dumps(statement, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_row(store, OP.store_key(run_id), statement)
        print(f"PAUSE_WRITTEN seq={seq} key={OP.store_key(run_id)}", file=out)
        return EXIT_OK
    finally:
        store.close()


def cmd_resume(args, stdin, out) -> int:
    docs, down = read_homes(status_urls(args))
    frags = fragment_states(docs)
    run_id = run_id_of(args, docs)
    seed = RT.read_seed(args.seed_file)
    store = open_store(args)
    try:
        from nacl.signing import SigningKey

        row = read_row(store, run_id)
        ours = verified_row(row, run_id, bytes(SigningKey(seed).verify_key).hex())
        row_seq = int(ours.seq) if ours is not None else 0      # a row of another key counts for nothing
        seq = int(args.seq) if args.seq else max([row_seq] + [int(f["pause_seq"]) for f in frags if f["state"] == "paused"])
        if seq < 1:
            raise PauseToolError("nothing to resume: the run's row names no pause and no home shows a paused fragment")
        mine = [f for f in frags if f["state"] == "paused" and f["pause_seq"] == seq]
        other = [f for f in frags if f["state"] == "paused" and f["pause_seq"] != seq]
        halted = [f for f in frags if f["state"] == "halted"]
        resume_statement = OP.sign_statement(seed, run_id=run_id, action=OP.ACTION_RESUME, seq=seq, issued_at_ms=int(time.time() * 1000))
        if args.expect_pubkey and resume_statement["pubkey_hex"] != args.expect_pubkey.strip().lower():
            raise PauseToolError(f"the seed's public key is {resume_statement['pubkey_hex']}, not the expected {args.expect_pubkey}")
        print("ABOUT TO SIGN the RESUME of the operator's pause of the whole run:", file=out)
        for key in ("run_id", "action", "seq"):
            print(f"  {key:13s} {resume_statement[key]}", file=out)
        print(f"  operator key  {resume_statement['pubkey_hex']}", file=out)
        print(f"  and the resume of the pause record of {len(mine)} paused fragment(s): {[f['fragment'] for f in mine]}", file=out)
        for f in halted:
            print(f"  fragment {f['fragment']} is HALTED, NOT PAUSED (its circuit breaker): left alone; look at the cause, then "
                  "resume_halted_fragment.py", file=out)
        for f in other:
            print(f"  fragment {f['fragment']} is paused by seq {f['pause_seq']}, not {seq}: left alone", file=out)
        for d in down:
            print(f"  HOME NOT REACHED: {d}: its fragments stay as they are; run resume again when it is back", file=out)
        if not _confirm("resume", args, stdin, out):
            return EXIT_NOT_CONFIRMED
        if not (ours is not None and ours.action == OP.ACTION_RESUME and row_seq >= seq):
            write_row(store, OP.store_key(run_id), resume_statement)
            print(f"RESUME_WRITTEN seq={seq} key={OP.store_key(run_id)}", file=out)
        for f in mine:
            info = f["info"]
            statement = HR.sign_statement(seed, run_id=run_id, run_epoch=int(info["run_epoch"]), fragment_id=int(f["fragment"]),
                                          halt_version=int(info["halt_version"]), halt_digest=str(info["halt_digest"]))
            write_row(store, HR.store_key(run_id, int(f["fragment"])), statement)
            print(f"FRAGMENT_RESUME_WRITTEN fragment={f['fragment']} pause_record_version={info['halt_version']}", file=out)
        complete = not down and not other
        print(f"RESUME_DONE seq={seq} fragments_resumed={len(mine)} halted_left_alone={len(halted)} homes_not_reached={len(down)} "
              f"complete={str(complete).lower()}", file=out)
        return EXIT_OK if complete else EXIT_INCOMPLETE
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("status", "pause", "resume"))
    ap.add_argument("--seed-file", default="", help="the operator seed (32 raw bytes or 64 hex characters); never the root seed")
    ap.add_argument("--run-id", default="", help="the run id (default: the one the homes' status pages name)")
    ap.add_argument("--work-dir", default="", help="the run's work directory: the control store (etcd_info.json) and the homes' status ports")
    ap.add_argument("--etcd-endpoints", default="", help="comma separated control store endpoints")
    ap.add_argument("--etcd-cluster-id", default="", help="the control store's cluster id (hex)")
    ap.add_argument("--home-status-url", action="append", default=None, help="status page of a home (repeatable; default: from the work directory)")
    ap.add_argument("--seq", type=int, default=0, help="the pause seq (default: pause = highest in use + 1; resume = the one in force)")
    ap.add_argument("--expect-pubkey", default="", help="the sealed operator public key (hex): refuse a seed of another key")
    ap.add_argument("--out", default="", help="pause only: also write the signed statement to this file")
    ap.add_argument("--yes", action="store_true", help="do not ask before signing")
    return ap


def main(argv: Sequence[str] | None = None, *, stdin=None, stdout=None) -> int:
    out = stdout or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        if args.command != "status" and not args.seed_file:
            raise PauseToolError(f"{args.command} needs --seed-file")
        return {"status": cmd_status, "pause": cmd_pause, "resume": cmd_resume}[args.command](args, stdin, out)
    except (PauseToolError, RT.ResumeToolError) as exc:
        print(f"REFUSED: {exc}", file=out)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
