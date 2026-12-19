"""A learner's swarm peer as a process of its own, and the learner's side of it (sealed
``legacy_trunk_home.trunk_swarm``; TRUNK_SWARM.md section 16).

The training process never listens and dials only its relays (INV-2). Under the sealed key a learner
host runs this process beside the training process:

    python -m mesh.runtime.trunk_syncer.swarm_peer serve --run-id R --node-key-file K --sealed-json F
        --seeds HOST:PORT[,HOST:PORT...] --control-file C [--incarnation N] [--bind-host H]
        [--advertise-host H] [--status-out F]

It is the swarm node of ``swarm.py``: it listens for other learners, serves the chunks it holds, and
fetches blobs from peers and seeds. It signs with the learner's own node key when the sealed value has
``auth: 1``. For the training process it opens ONE more listener, on loopback only, and writes its
address and a random token into ``--control-file`` (mode 0600): ``fetch`` a blob by content id, with
the token. The training process reads that file and uses ``SwarmBlobTransport`` around its relay
transport: records come from the relay without their blobs, each blob through the local peer by the
content id of its home-signed record, the relay itself for whatever the peer does not deliver.

What is checked where: the peer checks every chunk against the seed-signed list and the blob against
its content id; the training process checks the blob against the content id of the signed record
again (it does not trust the peer process for that), installs it into a shadow and compares the digest
of the state with the signed record, as for every blob from a relay.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

__all__ = ["LocalSwarmPeer", "SwarmBlobTransport", "main"]


# --------------------------------------------------------------------------
# the learner's side: a client of its own peer process, and the transport around the relay transport
# --------------------------------------------------------------------------

class LocalSwarmPeer:
    """The training process's handle on the peer process of its own host (loopback, token)."""

    def __init__(self, control_file: str | os.PathLike, *, timeout_s: float = 60.0) -> None:
        doc = json.loads(Path(control_file).read_text(encoding="utf-8"))
        self.addr, self._token = str(doc["addr"]), str(doc["token"])
        host = self.addr.rpartition(":")[0]
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the swarm peer's control address must be loopback")
        self.timeout_s = float(timeout_s)

    def fetch(self, cid: str) -> tuple[bytes | None, dict]:
        """(blob or None, what the peer reports about the fetch). Never raises for a peer that is down."""
        from mesh.runtime.trunk_syncer import swarm

        try:
            head, body, _n = swarm.request(self.addr, {"op": "fetch", "cid": str(cid), "token": self._token},
                                           timeout_s=self.timeout_s)
        except (OSError, swarm.SwarmError, ValueError) as exc:
            return None, {"why": f"peer_unreachable:{type(exc).__name__}"}
        if not head.get("ok") or not body:
            return None, dict(head)
        return bytes(body), dict(head)


class SwarmBlobTransport:
    """A learner transport whose published blobs come through the swarm. Everything but the two record
    reads goes to the wrapped relay transport unchanged (heads, offers, absolutes, proofs)."""

    def __init__(self, inner: Any, fetch: Callable[[str], tuple[bytes | None, dict]]) -> None:
        self._inner = inner
        self._fetch = fetch
        self.swarm_counters: dict[str, int] = {
            "blobs_from_swarm": 0, "blobs_from_relay": 0, "bytes_from_swarm": 0, "bytes_from_relay": 0,
            "bytes_peer": 0, "bytes_seed": 0, "bytes_seed_forced": 0, "swarm_failed": 0, "swarm_wrong_blob": 0,
        }
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _count(self, **inc: int) -> None:
        with self._lock:
            for key, value in inc.items():
                self.swarm_counters[key] = self.swarm_counters.get(key, 0) + int(value)

    def poll_records(self, fragment_id: int, since_version: int, *, max_records: int = 0, include_blobs: bool = True):
        if not include_blobs:
            return self._inner.poll_records(fragment_id, since_version, max_records=max_records, include_blobs=False)
        from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of

        records = self._inner.poll_records(fragment_id, since_version, max_records=max_records, include_blobs=False)
        out = []
        for record, _none in records:
            if str(record.kind) != KIND_UPDATE or not record.blob_cid:
                out.append((record, None))
                continue
            blob, info = self._fetch(str(record.blob_cid))
            if blob is not None and cid_of(blob) != str(record.blob_cid):
                self._count(swarm_wrong_blob=1)           # the peer process is not trusted for this
                blob = None
            if blob is None:
                self._count(swarm_failed=1)
                page = self._inner.poll_records(fragment_id, int(record.version) - 1, max_records=1, include_blobs=True)
                blob = next((b for r, b in page if int(r.version) == int(record.version) and b), None)
                if blob is None:
                    break                                 # the relay does not hold it either: stop the page here
                self._count(blobs_from_relay=1, bytes_from_relay=len(blob))
            else:
                self._count(blobs_from_swarm=1, bytes_from_swarm=len(blob), bytes_peer=int(info.get("bytes_peer", 0) or 0),
                            bytes_seed=int(info.get("bytes_seed", 0) or 0),
                            bytes_seed_forced=int(info.get("bytes_seed_forced", 0) or 0))
            out.append((record, blob))
        return out

    def poll_next_record(self, fragment_id: int, since_version: int):
        return self.poll_records(fragment_id, since_version, max_records=1)


# --------------------------------------------------------------------------
# the peer process
# --------------------------------------------------------------------------

class _ControlHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        from mesh.runtime.trunk_syncer import swarm

        srv = self.server
        try:
            self.request.settimeout(30.0)
            header, _payload = swarm._recv_msg(self.request)
            if not secrets.compare_digest(str(header.get("token", "")), srv.token):      # type: ignore[attr-defined]
                swarm._send_msg(self.request, {"ok": False, "why": "token"})
                return
            if header.get("op") == "fetch":
                res = srv.node.fetch(str(header.get("cid", "")))                          # type: ignore[attr-defined]
                info = {"ok": res.blob is not None, "why": res.why, "seconds": round(res.seconds, 4),
                        "bytes_peer": res.bytes_peer, "bytes_seed": res.bytes_seed, "bytes_seed_forced": res.bytes_seed_forced,
                        "bytes_wasted": res.bytes_wasted, "used_deadline": bool(res.used_deadline)}
                swarm._send_msg(self.request, info, res.blob or b"")
                return
            if header.get("op") == "status":
                swarm._send_msg(self.request, {"ok": True, "counters": {k: int(v) for k, v in srv.node.counters.items()}})  # type: ignore[attr-defined]
                return
            swarm._send_msg(self.request, {"ok": False, "why": "unknown_op"})
        except Exception:  # noqa: BLE001 - a broken local request costs nothing more
            return


class _ControlServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _write_private(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, sort_keys=True))
    os.replace(tmp, path)


def _serve(args: argparse.Namespace) -> int:
    from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair
    from mesh.runtime.trunk_syncer import swarm
    from mesh.wire import ids

    cfg = swarm.config_from_sealed(json.loads(Path(args.sealed_json).read_text(encoding="utf-8")))
    if cfg is None:
        print("trunk_swarm is not sealed: no peer is started", file=sys.stderr)
        return 2
    key_seed, pubkey = load_ed25519_keypair(args.node_key_file)
    identity = swarm.SwarmIdentity(run_id=str(args.run_id), seed=bytes(key_seed), participant_id=ids.participant_id(pubkey),
                                   incarnation=int(args.incarnation))
    seeds = [s.strip() for s in str(args.seeds).split(",") if s.strip()]
    node = swarm.node_class(cfg)(identity.node_id, cfg, seeds, bind_host=args.bind_host,
                           advertise_host=(args.advertise_host or None), identity=identity)
    addr = node.start()
    control = _ControlServer(("127.0.0.1", 0), _ControlHandler)
    control.node, control.token = node, secrets.token_hex(32)      # type: ignore[attr-defined]
    threading.Thread(target=control.serve_forever, kwargs={"poll_interval": 0.2}, name="swarm-peer-control", daemon=True).start()
    _write_private(Path(args.control_file), {"addr": f"127.0.0.1:{control.server_address[1]}", "token": control.token,
                                             "pid": os.getpid(), "peer_addr": addr, "node_id": identity.node_id})
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    while not stop.is_set():
        if args.status_out:
            _write_private(Path(args.status_out), {"peer_addr": addr, "node_id": identity.node_id, "now_unix": time.time(),
                                                   "counters": {k: int(v) for k, v in sorted(node.counters.items())}})
        stop.wait(1.0)
    control.shutdown()
    control.server_close()
    node.stop()
    try:
        Path(args.control_file).unlink()
    except OSError:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--run-id", required=True)
    s.add_argument("--node-key-file", required=True)
    s.add_argument("--sealed-json", required=True)
    s.add_argument("--seeds", required=True)
    s.add_argument("--control-file", required=True)
    s.add_argument("--incarnation", type=int, default=1)
    s.add_argument("--bind-host", default="127.0.0.1")
    s.add_argument("--advertise-host", default="")
    s.add_argument("--status-out", default="")
    return _serve(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
