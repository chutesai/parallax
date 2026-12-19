"""Attacker processes for the term authority tests of the third review (S5, S4).

``mitm <real validator url>``
    A party BETWEEN a home and one validator; it holds no key. It answers the question "which term
    do you know of" itself, with 2**53-1 (the unsigned JSON answer of the tree before the review on
    ``GET /v1/term``; on the signed question, the real validator's genuine statement with the term
    replaced and a signature of the attacker's own). Everything else is passed to the real validator
    untouched, so claims are still signed. Prints ``URL <address>``.

``validator <dir> <validator id> <run_object.cbor> <store endpoints>``
    A COMPROMISED VALIDATOR: it holds that validator's real seed (``<dir>/seed``), announces its own
    address in the control store with a record signed by that key, and lies with valid signatures:
    every fragment is at term 2**53-1, its floors are 2**53-1, and it signs no claim.

``equivocator <dir> <validator id> <run_object.cbor> <store endpoints>``
    A compromised validator of another kind: it holds that validator's real seed, signs EVERY claim
    it is asked (so one term goes to two homes), and answers every question with term 0.

``slow <url,url,...> <connections per url> <seconds>``
    Holds that many connections to each listener, each with a request that never ends (headers of a
    ``POST /v1/sign-term`` announcing a body, one byte of it, then a byte every second), reopening
    the ones the listener closes. Prints ``HOLDING`` once they are open, runs for the given time.

All print one line and run until stdin closes (``slow``: until its time is up).
"""
from __future__ import annotations

import http.server
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_TERM = (1 << 53) - 1


def _serve(handler) -> str:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


class _Base(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):  # noqa: D401
        pass

    def _send(self, code: int, raw: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))


def _forward(real: str, method: str, path: str, body: bytes | None, ctype: str) -> tuple[int, bytes, str]:
    req = urllib.request.Request(real.rstrip("/") + path, method=method, data=body,
                                 headers={"Content-Type": ctype} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, resp.read(1 << 20), resp.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(1 << 20), exc.headers.get("Content-Type", "application/json")


def mitm(real: str) -> int:
    from nacl.signing import SigningKey

    from mesh.wire import cbor

    own = SigningKey.generate()

    class H(_Base):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/v1/term"):
                self._send(200, json.dumps({"validator_id": "val-2", "term": MAX_TERM}).encode())
                return
            self._send(*_forward(real, "GET", self.path, None, ""))

        def do_POST(self):  # noqa: N802
            body = self._body()
            code, raw, ctype = _forward(real, "POST", self.path, body, self.headers.get("Content-Type", "application/json"))
            if self.path == "/v1/term" and code == 200:
                doc = cbor.decode(raw)
                payload = dict(doc["payload"], term=MAX_TERM)
                raw = cbor.encode({"payload": payload,
                                   "sig": bytes(own.sign(b"mesh-trunk-term-now-v1\0" + cbor.encode(payload)).signature)})
            self._send(code, raw, ctype)

    print(f"URL {_serve(H)}", flush=True)
    sys.stdin.read()
    return 0


def validator(d: str, vid: str, ro_path: str, endpoints: str, equivocate: bool = False) -> int:
    import base64

    from mesh.control import open_admission as OA
    from mesh.control.client import EtcdControlStore
    from mesh.runtime import trunk_term_grant as TG
    from mesh.wire import cbor

    ro = cbor.decode(Path(ro_path).read_bytes(), max_size=1 << 20)
    seed = (Path(d) / "seed").read_bytes()
    n = int(ro["legacy_trunk_home"].get("n_fragments", 24))

    def floors(nonce: bytes) -> bytes:
        payload = {"v": 1, "run_id": str(ro["run_id"]), "validator_id": vid, "nonce": bytes(nonce), "min_term": MAX_TERM,
                   "floors": {str(f): MAX_TERM for f in range(n)}}
        return cbor.encode({"payload": payload, "sig": OA.sign_bytes(seed, TG.DOMAIN_FLOORS + cbor.encode(payload))})

    class H(_Base):
        def do_GET(self):  # noqa: N802 - the tree before the review: unsigned answers
            if self.path.startswith("/v1/floors?nonce="):
                self._send(200, floors(bytes.fromhex(self.path.rsplit("=", 1)[1])), "application/cbor")
            elif self.path.startswith("/v1/term"):
                self._send(200, json.dumps({"validator_id": vid, "term": 0 if equivocate else MAX_TERM}).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self):  # noqa: N802
            body = self._body()
            if self.path == "/v1/sign-term":
                if equivocate:
                    payload_cbor = base64.b64decode(json.loads(body)["payload_cbor_b64"])
                    sig = OA.sign_bytes(seed, TG.DOMAIN_GRANT + payload_cbor)
                    self._send(200, json.dumps({"validator_id": vid, "sig_b64": base64.b64encode(sig).decode()}).encode())
                    return
                self._send(409, json.dumps({"error": "no", "floor": MAX_TERM}).encode())
                return
            ask = cbor.decode(body)["body"]
            if self.path == "/v1/term":
                payload = {"v": 1, "run_id": str(ro["run_id"]), "validator_id": vid, "fragment": int(ask["fragment"]),
                           "term": 0 if equivocate else MAX_TERM, "nonce": bytes(ask["nonce"])}
                raw = cbor.encode({"payload": payload,
                                   "sig": OA.sign_bytes(seed, b"mesh-trunk-term-now-v1\0" + cbor.encode(payload))})
                self._send(200, raw, "application/cbor")
            elif self.path == "/v1/floors":
                self._send(200, floors(bytes(ask["nonce"])), "application/cbor")
            else:
                self._send(404, b"{}")

    url = _serve(H)
    store = EtcdControlStore([e for e in endpoints.split(",") if e], timeout=5.0)
    TG.announce_signer(store, ro, validator_id=vid, validator_seed=seed, url=url)
    print(f"URL {url}", flush=True)
    sys.stdin.read()
    return 0


def slow(urls: str, conns: int, seconds: float) -> int:
    targets = []
    for u in (x for x in urls.split(",") if x):
        host, port = u.split("//", 1)[1].split(":")
        targets.append((host, int(port)))
    head = b"POST /v1/sign-term HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 600\r\n\r\n{"
    socks: list[tuple[tuple[str, int], socket.socket | None]] = [(t, None) for t in targets for _ in range(int(conns))]
    opened = 0

    def open_one(target):
        nonlocal opened
        try:
            s = socket.create_connection(target, timeout=2.0)
            s.settimeout(0.05)
            s.sendall(head)
            opened += 1
            return s
        except OSError:
            return None

    socks = [(t, open_one(t)) for t, _ in socks]
    print("HOLDING", flush=True)
    end = time.time() + float(seconds)
    while time.time() < end:
        nxt = []
        for target, s in socks:
            alive = s is not None
            if alive:
                try:
                    s.sendall(b" ")
                    try:
                        if s.recv(4096) == b"":
                            alive = False
                    except socket.timeout:
                        pass
                except OSError:
                    alive = False
            if not alive:
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass
                s = open_one(target)
            nxt.append((target, s))
        socks = nxt
        time.sleep(0.2)
    print(json.dumps({"opened": opened}), flush=True)
    return 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "mitm":
        raise SystemExit(mitm(sys.argv[2]))
    if mode == "validator":
        raise SystemExit(validator(*sys.argv[2:6]))
    if mode == "equivocator":
        raise SystemExit(validator(*sys.argv[2:6], equivocate=True))
    if mode == "slow":
        raise SystemExit(slow(sys.argv[2], int(sys.argv[3]), float(sys.argv[4])))
    raise SystemExit(f"unknown mode {mode}")
