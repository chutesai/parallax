"""The swarm seed beside one relay (sealed ``legacy_trunk_home.trunk_swarm``; TRUNK_SWARM.md).

    python -m mesh.runtime.trunk_syncer.swarm_seed init-key --key-file K
        writes a new Ed25519 key (0600) and prints its public key in hex: the value to seal

    python -m mesh.runtime.trunk_syncer.swarm_seed serve --relay HOST:PORT --run-id R --fragments N
        --key-file K --sealed-json F [--bind-host H] [--port P] [--port-file F] [--status-out F]
        [--run-object F --etcd-endpoints E [--hwm-path F]]    (needed when the sealed value has auth: 1,
        [--admitted-nodes-file F]                              or the relay's own file of admitted node keys)

``serve`` follows every fragment's committed records on ITS relay (the public read RPC, over the
relay host's own loopback), holds the published blobs of the newest versions, signs their chunk
lists, and answers learners: who holds a blob, the signed chunk list, and chunks inside the sealed
egress budget. It refuses to start when the sealed value does not list its own public key.
``--sealed-json`` is the ``trunk_swarm`` value of the run object, written by the launcher.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path


def _init_key(path: Path) -> int:
    from nacl.signing import SigningKey

    if path.exists():
        print(f"refusing to overwrite {path}", file=sys.stderr)
        return 2
    key = SigningKey.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(bytes(key))
    print(bytes(key.verify_key).hex())
    return 0


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _admission_check(run_object_path: str, etcd_endpoints: str, hwm_path: str):
    """``admitted(participant id, incarnation, node key) -> bool`` against the run's control store; None
    when the run object does not enable open admission. Answers are kept for 20 s."""
    from mesh.control import schema as S
    from mesh.runtime.backbone.trunk_auth import open_admission_reader_from_env
    from mesh.wire import envelope as _env

    ro = S.RUN_OBJECTS.decode(_env.open_envelope(Path(run_object_path).read_bytes())["body"])
    reader = open_admission_reader_from_env(
        ro, env={"MESH_OPEN_ADMISSION_ETCD_ENDPOINTS": str(etcd_endpoints)}, hwm_path=(Path(hwm_path) if hwm_path else None))
    if reader is None:
        return None
    return admission_check_of(reader)


def admission_check_of_file(path: str):
    """``admitted(participant id, incarnation, node key)`` over the relay's file of admitted nodes
    (``{"admitted_nodes": {node id: {"participant_id", "pubkey_hex"}}}``, the file
    ``RelayTrunkAuthVerifier`` reads): the key must be listed under the id derived from it, with its
    participant id. The file is read again when it changes."""
    from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey

    state = {"mtime": -1.0, "nodes": {}}
    lock = threading.Lock()

    def admitted(participant_id: str, incarnation: int, pubkey: bytes) -> bool:
        with lock:
            try:
                mtime = os.stat(path).st_mtime
                if mtime != state["mtime"]:
                    doc = json.loads(Path(path).read_text(encoding="utf-8"))
                    state["nodes"] = dict(doc.get("admitted_nodes") or {})
                    state["mtime"] = mtime
            except (OSError, ValueError):
                return False
            row = state["nodes"].get(str(node_id_for_pubkey(bytes(pubkey))))
        return bool(isinstance(row, dict) and str(row.get("pubkey_hex", "")).lower() == bytes(pubkey).hex()
                    and str(row.get("participant_id", "")) == str(participant_id))

    return admitted


def admission_check_of(reader, *, ttl_s: float = 20.0):
    """``admitted(participant id, incarnation, node key)`` over an open-admission reader: the participant id
    must be the id of the key, and the reader must verify that participant, incarnation and key now
    (admitted by the validators, not revoked). Any failure of the reader admits nobody."""
    from mesh.wire import ids

    lock = threading.Lock()
    cache: dict[tuple[str, int, bytes], tuple[float, bool]] = {}

    def admitted(participant_id: str, incarnation: int, pubkey: bytes) -> bool:
        key = (str(participant_id), int(incarnation), bytes(pubkey))
        now = time.monotonic()
        with lock:
            hit = cache.get(key)
            if hit is not None and hit[0] > now:
                return hit[1]
            ok = False
            if ids.participant_id(bytes(pubkey)) == str(participant_id):
                try:
                    reader.verify_participant(str(participant_id), int(incarnation), node_pubkey=bytes(pubkey))
                    ok = True
                except Exception:  # noqa: BLE001 - not admitted, revoked, or the store cannot say: no ticket
                    ok = False
            if len(cache) > 8192:
                cache.clear()
            cache[key] = (now + float(ttl_s), ok)
            return ok

    return admitted


def _serve(args: argparse.Namespace) -> int:
    from nacl.signing import SigningKey

    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
    from mesh.runtime.trunk_syncer import swarm
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

    cfg = swarm.config_from_sealed(json.loads(Path(args.sealed_json).read_text(encoding="utf-8")))
    if cfg is None:
        print("trunk_swarm is not sealed: nothing to serve", file=sys.stderr)
        return 2
    key = SigningKey(Path(args.key_file).read_bytes())
    if bytes(key.verify_key) not in cfg.seed_keys:
        print("this seed's public key is not among the sealed seed_keys", file=sys.stderr)
        return 2
    admitted = None
    if cfg.auth:
        # Sealed auth: a ticket goes only to a learner key the run admits now. The seed asks the control
        # store with the reader its relay and every learner use for the same question (validator-signed
        # admission and revocation records, checked against the signed log).
        if args.admitted_nodes_file:
            # a run whose relays admit learners from a fixed file of node keys (MESH_TRUNK_AUTH_FILE): the
            # seed reads the same file
            admitted = admission_check_of_file(args.admitted_nodes_file)
        elif not args.run_object or not args.etcd_endpoints:
            print("trunk_swarm.auth is sealed: --run-object and --etcd-endpoints (or --admitted-nodes-file) are required", file=sys.stderr)
            return 2
        else:
            admitted = _admission_check(args.run_object, args.etcd_endpoints, args.hwm_path)
        if admitted is None:
            print("trunk_swarm.auth is sealed and the run has no open admission to check learners against", file=sys.stderr)
            return 2
    seed = swarm.seed_class(cfg)(cfg, key, bind_host=args.bind_host, port=int(args.port), run_id=str(args.run_id), admitted=admitted)
    addr = seed.start()
    if args.port_file:
        _write_json(Path(args.port_file), {"addr": addr, "pid": os.getpid()})
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    # one relay, or several separated by commas: the seed then takes a new blob from whichever of them shows
    # it first (a learner reads its record from ANY relay, and a seed that follows one relay is behind the
    # others by what the copy between relays takes)
    relays = [r.strip() for r in str(args.relay).split(",") if r.strip()]

    def new_transport(relay: str):
        return RelayLearnerTransport([relay], run_id=str(args.run_id), node_id=0, timeout_s=30.0, max_attempts=2,
                                     backoff_s=0.2, backoff_max_s=1.0, blocking=True, shard_reads=False, prefer_local=False)

    transports = [new_transport(r) for r in relays]
    fragments = list(range(int(args.fragments)))
    since = {p: 0 for p in fragments}
    since_lock = threading.Lock()
    counters = {"relay_blobs_read": 0, "relay_bytes_read_loopback": 0, "relay_read_errors": 0, "cid_mismatch": 0}
    last_error = {"text": ""}
    started = time.time()
    last_status = 0.0

    def status() -> dict:
        return {"addr": addr, "relay": args.relay, "pid": os.getpid(), "started_unix": started, "now_unix": time.time(),
                "versions": {str(p): int(v) for p, v in since.items()}, "follower": dict(counters),
                "last_relay_read_error": last_error["text"],
                "counters": {k: int(v) for k, v in sorted(seed.counters.items())},
                "stats": seed.stats.snapshot()}

    def take(transport, p: int) -> None:
        """One fragment's records beyond what this seed holds, with their blobs, from one relay."""
        with since_lock:
            start = since[p]
        t0 = time.monotonic()
        try:
            items = transport.poll_records(p, start, include_blobs=True)
        except Exception as exc:  # noqa: BLE001
            counters["relay_read_errors"] += 1
            last_error["text"] = f"records: {type(exc).__name__}: {str(exc)[:200]}"
            return
        seed.stats.t("follower_records_read", time.monotonic() - t0)
        for rec, blob in items:
            if rec.kind == KIND_UPDATE and rec.blob_cid and blob:
                if swarm.cid_of(blob) != str(rec.blob_cid):
                    counters["cid_mismatch"] += 1
                    break
                if seed._store.get(str(rec.blob_cid)) is None:
                    seed.add_blob(bytes(blob), cid=str(rec.blob_cid))
                    counters["relay_blobs_read"] += 1
                    counters["relay_bytes_read_loopback"] += len(blob)
            with since_lock:
                since[p] = max(since[p], int(rec.version))

    def moved(transport) -> list[int]:
        """The fragments whose head at this relay is past what this seed holds."""
        t0 = time.monotonic()
        try:
            heads = transport.batch_heads(fragments)
        except Exception as exc:  # noqa: BLE001 - the relay is restarting or busy: try again
            counters["relay_read_errors"] += 1
            last_error["text"] = f"heads: {type(exc).__name__}: {str(exc)[:200]}"
            return []
        seed.stats.t("follower_heads_read", time.monotonic() - t0)
        out = []
        with since_lock:
            for p in fragments:
                head = heads.get(p)
                if head is None or int(head[0]) <= since[p]:
                    continue
                if int(head[0]) - since[p] > cfg.hold_blobs:
                    since[p] = int(head[0]) - cfg.hold_blobs        # older blobs are not worth holding
                out.append(p)
        return out

    n_threads = max(1, int(args.fetch_threads))
    if n_threads <= 1:
        # one relay after the other, one fragment after the other (as the first wire's tiers were measured)
        while not stop.is_set():
            for transport in transports:
                for p in moved(transport):
                    take(transport, p)
            if args.status_out and time.monotonic() - last_status >= 1.0:
                _write_json(Path(args.status_out), status())
                last_status = time.monotonic()
            stop.wait(float(args.poll_s))
    else:
        # One thread per relay looks at that relay's heads; the fragments that moved are read by a pool, each
        # at most once at a time. What a seed is behind its relays is then one head read and one record read,
        # not the sum of the reads of every fragment that moved.
        from concurrent.futures import ThreadPoolExecutor

        local = threading.local()
        busy: set[int] = set()
        pool = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="seed-follow")

        def job(relay: str, p: int) -> None:
            try:
                cache = getattr(local, "transports", None)
                if cache is None:
                    cache = local.transports = {}
                if relay not in cache:
                    cache[relay] = new_transport(relay)
                take(cache[relay], p)
            finally:
                with since_lock:
                    busy.discard(p)

        def watch(relay: str, transport) -> None:
            while not stop.is_set():
                for p in moved(transport):
                    with since_lock:
                        if p in busy:
                            continue
                        busy.add(p)
                    pool.submit(job, relay, p)
                stop.wait(float(args.poll_s))

        for relay, transport in zip(relays, transports):
            threading.Thread(target=watch, args=(relay, transport), name="seed-watch", daemon=True).start()
        while not stop.is_set():
            if args.status_out and time.monotonic() - last_status >= 1.0:
                _write_json(Path(args.status_out), status())
                last_status = time.monotonic()
            stop.wait(0.5)
        pool.shutdown(wait=False)
    if args.status_out:
        _write_json(Path(args.status_out), status())
    seed.stop()
    for transport in transports:
        try:
            transport.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("init-key")
    k.add_argument("--key-file", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--relay", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--fragments", type=int, required=True)
    s.add_argument("--key-file", required=True)
    s.add_argument("--sealed-json", required=True)
    s.add_argument("--bind-host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--port-file", default="")
    s.add_argument("--status-out", default="")
    s.add_argument("--poll-s", type=float, default=0.2)
    s.add_argument("--fetch-threads", type=int, default=1,
                   help="how many fragments' new blobs are read from the relays at once (1: one after the other)")
    s.add_argument("--run-object", default="")
    s.add_argument("--etcd-endpoints", default="")
    s.add_argument("--hwm-path", default="")
    s.add_argument("--admitted-nodes-file", default="")
    args = ap.parse_args(argv)
    if args.cmd == "init-key":
        return _init_key(Path(args.key_file))
    return _serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
