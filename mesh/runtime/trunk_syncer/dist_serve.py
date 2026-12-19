"""A learner that OPTS IN to serve blobs: the one thing on a learner that listens (DIST_TIER.md section 5a).

Off unless a participant starts it. A process of its own beside the learner, never inside the training
process:

    python -m mesh.runtime.trunk_syncer.dist_serve volunteer --run-id R --node-key-file K --incarnation N
        --directory D --bind HOST:PORT --public-url http://HOST:PORT --registrar URL
        [--max-transfers 16] [--max-kbps 0]

    PRIVACY: the address given as --public-url is published to every learner of the fleet, and every
    learner that fetches from this process sees its address as this process sees theirs. A learner that
    wants neither does not run this command.

``volunteer`` reads the learner's node key ONCE to sign a certificate for an EPHEMERAL serve key
(run, the learner's identity, the announced address, the serve key, an expiry), then forgets it, starts
the server and announces the certificate to the operator's registrar over a connection it opens, again
every ``--announce-s``. The server:

* ``GET /b/<name>`` (with ``Range``): a file of ``--directory`` whose name has the blob-name form. The
  directory is where the learner's own fetcher writes blobs it has verified. Read only;
* ``GET /probe/<nonce hex>``: the certificate and the nonce signed with the serve key (the trusted
  side's dial-back: only the machine the learner set up can answer it);
* nothing else: no other method, no other path, a bounded request line, at most ``--max-transfers`` blobs
  being sent at once (a request beyond that is answered "busy" at once) on at most four times as many open
  connections, at most ``--max-kbps`` of upload, and an idle connection is closed after 20 s.

It shares no memory, socket or key with the training process. Whatever it sends is checked by the
reader against the content id of a signed record, so it is trusted for nothing.
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

__all__ = ["make_cert", "verify_cert", "probe_answer", "verify_probe_answer", "public_address_refusal", "serve", "main"]

_CERT_KIND = "mesh-dist-serve-cert"
_PROBE_KIND = "mesh-dist-serve-probe"
_HEX = frozenset("0123456789abcdef")
MAX_CERT_BYTES = 4096


def _is_name(name: str) -> bool:
    return isinstance(name, str) and len(name) == 67 and name.startswith("b2-") and set(name[3:]) <= _HEX


def make_cert(node_seed: bytes, *, run_id: str, participant_id: str, incarnation: int, url: str, serve_pub: bytes,
              ttl_s: int = 3600, claimed_kbps: int = 0, now: float | None = None) -> bytes:
    """The learner's statement that the serve key speaks for it at ``url`` until the expiry. Signed with the
    learner's admitted node key."""
    from nacl.signing import SigningKey

    key = SigningKey(bytes(node_seed))
    issued = int(time.time() if now is None else now)
    body = json.dumps({"v": 1, "kind": _CERT_KIND, "run_id": str(run_id), "participant_id": str(participant_id),
                       "incarnation": int(incarnation), "node_key": bytes(key.verify_key).hex(), "url": str(url).rstrip("/"),
                       "serve_key": bytes(serve_pub).hex(), "issued": issued, "expires": issued + int(ttl_s),
                       "claimed_kbps": int(claimed_kbps)}, sort_keys=True, separators=(",", ":"))
    sig = key.sign(_CERT_KIND.encode() + b"\n" + body.encode()).signature
    return json.dumps({"body": body, "sig": sig.hex()}, sort_keys=True).encode()


def verify_cert(cert: bytes, *, run_id: str, now: float | None = None) -> dict:
    """The certificate's fields if its signature is the node key's it names, it is for this run and it has
    not expired. WHO that node key is (an admitted learner or not) is the caller's check."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if not isinstance(cert, (bytes, bytearray)) or not 0 < len(cert) <= MAX_CERT_BYTES:
        raise ValueError("serve certificate empty or oversized")
    try:
        outer = json.loads(bytes(cert).decode("utf-8"))
        body_s, sig = outer["body"], bytes.fromhex(outer["sig"])
        body = json.loads(body_s)
        node_key, serve_key = bytes.fromhex(body["node_key"]), bytes.fromhex(body["serve_key"])
        url, expires = str(body["url"]), int(body["expires"])
        fields = {"run_id": str(body["run_id"]), "participant_id": str(body["participant_id"]), "incarnation": int(body["incarnation"]),
                  "node_key": node_key, "serve_key": serve_key, "url": url, "expires": expires,
                  "claimed_kbps": int(body.get("claimed_kbps", 0))}
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("serve certificate is not well formed") from exc
    if body.get("v") != 1 or body.get("kind") != _CERT_KIND or len(node_key) != 32 or len(serve_key) != 32:
        raise ValueError("serve certificate is not well formed")
    try:
        VerifyKey(node_key).verify(_CERT_KIND.encode() + b"\n" + body_s.encode(), sig)
    except (BadSignatureError, ValueError) as exc:
        raise ValueError("serve certificate signature does not verify") from exc
    if fields["run_id"] != str(run_id):
        raise ValueError("serve certificate is for another run")
    if expires <= (time.time() if now is None else now):
        raise ValueError("serve certificate has expired")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or len(url) > 256:
        raise ValueError("serve certificate names no address")
    return fields


def public_address_refusal(url: str, *, allow_loopback: bool = False) -> str:
    """Why this address may not be listed, or "" when it may: a volunteer's address must be a literal
    public IP address (a name could be pointed anywhere after the test). Loopback only for proof runs."""
    host = urlsplit(url).hostname or ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "not a literal IP address"
    if ip.is_loopback:
        return "" if allow_loopback else "loopback"
    if ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified or not ip.is_global:
        return "private or reserved"
    return ""


def probe_answer(serve_key: Any, cert: bytes, nonce_hex: str) -> bytes:
    sig = serve_key.sign(_PROBE_KIND.encode() + b"\n" + str(nonce_hex).encode() + b"\n" + bytes(cert)).signature
    return json.dumps({"cert": bytes(cert).decode("utf-8"), "sig": sig.hex()}).encode()


def verify_probe_answer(answer: bytes, nonce_hex: str, *, run_id: str, now: float | None = None) -> dict:
    """The certificate's fields if the answer carries a valid certificate and the nonce signed by its serve key."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    try:
        doc = json.loads(bytes(answer).decode("utf-8"))
        cert, sig = str(doc["cert"]).encode("utf-8"), bytes.fromhex(doc["sig"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("probe answer is not well formed") from exc
    fields = verify_cert(cert, run_id=run_id, now=now)
    try:
        VerifyKey(fields["serve_key"]).verify(_PROBE_KIND.encode() + b"\n" + str(nonce_hex).encode() + b"\n" + cert, sig)
    except (BadSignatureError, ValueError) as exc:
        raise ValueError("probe answer is not signed by the certificate's serve key") from exc
    fields["cert"] = cert
    return fields


# --------------------------------------------------------------------------
# the server
# --------------------------------------------------------------------------

class _Rate:
    """At most ``kbps`` kilobits a second over the whole process (0: no cap)."""

    def __init__(self, kbps: int) -> None:
        self.bytes_s = int(kbps) * 125
        self._lock = threading.Lock()
        self._t = time.monotonic()
        self._allow = 0.0

    def take(self, n: int) -> None:
        if self.bytes_s <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                self._allow = min(float(self.bytes_s), self._allow + (now - self._t) * self.bytes_s)
                self._t = now
                if self._allow >= n or self._allow >= self.bytes_s:
                    self._allow -= n
                    return
                wait = (min(n, self.bytes_s) - self._allow) / self.bytes_s
            time.sleep(min(0.25, max(0.005, wait)))


class ServeState:
    def __init__(self, directory: str | os.PathLike, *, cert: bytes, serve_key: Any, max_transfers: int = 16, max_kbps: int = 0) -> None:
        self.dir = Path(directory)
        self.cert, self.serve_key = bytes(cert), serve_key
        self.transfers = threading.BoundedSemaphore(max(1, int(max_transfers)))   # blobs being sent at once
        self.slots = threading.BoundedSemaphore(4 * max(1, int(max_transfers)))    # open connections
        self.rate = _Rate(max_kbps)
        self.lock = threading.Lock()
        self.counters: dict[str, int] = {}

    def count(self, what: str, n: int = 1) -> None:
        with self.lock:
            self.counters[what] = self.counters.get(what, 0) + n


class ServeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 20                             # an idle or stalled reader does not hold a connection for ever
    state: ServeState

    def log_message(self, *_args: Any) -> None:
        return

    def _answer(self, code: int, body: bytes = b"") -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def handle(self) -> None:
        st = self.state
        if not st.slots.acquire(blocking=False):          # over the cap on open connections: refused at once
            st.count("refused_connections")
            try:
                self.request.sendall(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            return
        try:
            super().handle()
        except OSError:
            pass
        finally:
            st.slots.release()

    def do_GET(self) -> None:  # noqa: N802 - the only method this process answers
        st = self.state
        path = self.path
        if len(path) > 200:
            self.close_connection = True
            return self._answer(414)
        if path.startswith("/probe/"):
            nonce = path[7:]
            if not 16 <= len(nonce) <= 64 or not set(nonce) <= _HEX:
                return self._answer(404)
            st.count("probes")
            return self._answer(200, probe_answer(st.serve_key, st.cert, nonce))
        name = path[3:] if path.startswith("/b/") else ""
        if not _is_name(name):                            # checked before any file system call
            return self._answer(404)
        self.send_blob(name)

    def send_blob(self, name: str) -> None:
        st = self.state
        try:
            fd = os.open(st.dir / name, os.O_RDONLY)
        except OSError:
            st.count("misses")
            return self._answer(404)
        if not st.transfers.acquire(blocking=False):      # the participant's cap on transfers at once: "busy", at once
            os.close(fd)
            st.count("busy")
            return self._answer(503)
        try:
            size = os.fstat(fd).st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and "," not in rng:
                a, _, b = rng[6:].partition("-")
                try:
                    start, end, code = int(a), (min(size - 1, int(b)) if b else size - 1), 206
                except ValueError:
                    start, end, code = 0, size - 1, 200
                if code == 206 and not 0 <= start <= end:
                    return self._answer(416)
            self.send_response(code)
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            pos = start
            while pos <= end:
                buf = os.pread(fd, min(65536, end - pos + 1), pos)
                if not buf:
                    self.close_connection = True
                    break
                st.rate.take(len(buf))
                self.wfile.write(buf)
                pos += len(buf)
            st.count("gets")
            st.count("bytes_served", pos - start)
        except OSError:
            self.close_connection = True
        finally:
            st.transfers.release()
            os.close(fd)

    def _refuse_method(self) -> None:
        self.close_connection = True
        self._answer(405)

    do_PUT = do_POST = do_DELETE = do_HEAD = do_PATCH = do_OPTIONS = _refuse_method  # noqa: N815


class _Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True
    allow_reuse_address = True


def serve(state: ServeState, host: str, port: int, *, handler: type = ServeHandler) -> ThreadingHTTPServer:
    return _Server((host, int(port)), type("BoundServeHandler", (handler,), {"state": state}))


def announce(registrar: str, cert: bytes, *, timeout_s: float = 5.0) -> int:
    """Hand the certificate to the operator's registrar over a connection opened here. Returns the status."""
    parts = urlsplit(registrar)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.netloc, timeout=timeout_s)
    try:
        conn.request("POST", parts.path.rstrip("/") + "/volunteer", body=cert)
        resp = conn.getresponse()
        resp.read()
        return int(resp.status)
    except (OSError, http.client.HTTPException):
        return 0
    finally:
        conn.close()


def run_volunteer(args: argparse.Namespace, *, handler: type = ServeHandler, on_started: Callable[[ServeState], None] | None = None) -> int:
    from nacl.signing import SigningKey

    from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair
    from mesh.wire import ids

    host, _, port = str(args.bind).rpartition(":")
    serve_key = SigningKey.generate()
    node_seed, node_pub = load_ed25519_keypair(args.node_key_file)
    url = str(args.public_url).rstrip("/")

    def cert_now() -> bytes:
        return make_cert(node_seed, run_id=args.run_id, participant_id=ids.participant_id(node_pub), incarnation=int(args.incarnation),
                         url=url, serve_pub=bytes(serve_key.verify_key), ttl_s=int(args.cert_ttl_s), claimed_kbps=int(args.claimed_kbps))

    # The node key signs one certificate per lifetime of a certificate and nothing else here; the server's
    # threads are handed the certificate and the serve key only.
    state = ServeState(args.directory, cert=cert_now(), serve_key=serve_key, max_transfers=int(args.max_transfers),
                       max_kbps=int(args.max_kbps))
    Path(args.directory).mkdir(parents=True, exist_ok=True)
    server = serve(state, host or "0.0.0.0", int(port), handler=handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="dist-serve", daemon=True).start()
    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")
    print(f"DIST_SERVE_READY bind={args.bind} public_url={url}", flush=True)
    if on_started is not None:
        on_started(state)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    t_cert = time.monotonic()
    parent = os.getppid()
    while not stop.is_set():
        if time.monotonic() - t_cert > int(args.cert_ttl_s) / 2.0:
            state.cert, t_cert = cert_now(), time.monotonic()
        status = announce(args.registrar, state.cert) if args.registrar else 0
        state.count("announces")
        state.count("announces_accepted" if status == 200 else "announces_not_accepted")
        if args.status_out:
            tmp = Path(str(args.status_out) + ".tmp")
            tmp.write_text(json.dumps(dict(state.counters, pid=os.getpid(), url=url, now_unix=time.time()), sort_keys=True), encoding="utf-8")
            os.replace(tmp, args.status_out)
        if args.with_parent and os.getppid() != parent:
            break                                         # the learner that started it is gone: so is its volunteer
        stop.wait(float(args.announce_s))
    server.shutdown()
    server.server_close()
    return 0


def volunteer_arguments(v: argparse.ArgumentParser) -> None:
    v.add_argument("--run-id", required=True)
    v.add_argument("--node-key-file", required=True, help="the learner's node key: read to sign the serve certificate, used for nothing else")
    v.add_argument("--incarnation", type=int, default=1)
    v.add_argument("--directory", required=True, help="where the learner's fetcher writes verified blobs; served read only")
    v.add_argument("--bind", required=True, help="HOST:PORT to listen on")
    v.add_argument("--public-url", required=True,
                   help="the address other learners reach this process at. PRIVACY: it is published to every learner of the fleet, "
                        "and learners that fetch from it see it as it sees them")
    v.add_argument("--registrar", default="", help="the operator's registrar (announced to over a connection opened here)")
    v.add_argument("--max-transfers", type=int, default=16, help="blobs sent at once (more are answered busy); four times as many connections may be open")
    v.add_argument("--max-kbps", type=int, default=0, help="upload cap in kilobits a second (0: none)")
    v.add_argument("--claimed-kbps", type=int, default=0, help="what the participant says it can serve (the operator measures; this is not believed)")
    v.add_argument("--cert-ttl-s", type=int, default=3600)
    v.add_argument("--announce-s", type=float, default=20.0)
    v.add_argument("--status-out", default="")
    v.add_argument("--pid-file", default="")
    v.add_argument("--with-parent", action="store_true", help="end when the process that started this one ends")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    volunteer_arguments(sub.add_parser("volunteer", description="Serve the blobs this learner holds to other learners (opt-in)."))
    return run_volunteer(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
