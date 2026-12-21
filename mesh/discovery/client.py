"""Local discovery client for one Parallax sidecar (INV-2).

The sidecar listens on 127.0.0.1 only. This client refuses any other address
before it connects. Every non-success response is one ``DynError``.
"""

from __future__ import annotations

import json
import select
import time
from dataclasses import dataclass
import threading
from http.client import HTTPConnection, HTTPException, IncompleteRead
from typing import Callable
from urllib.parse import quote

from mesh.wire import cbor, ids
from mesh.discovery.records import PARALLAX_PEER_RECORD, RELAY_HEALTH
from mesh.wire.status import SUCCESS, DynError, DynStatus, parse_status


@dataclass(frozen=True)
class ControlHeadView:
    head: bytes
    pointer: bytes
    served_by: frozenset[bytes] = frozenset()


@dataclass(frozen=True)
class RelayInfo:
    peer_id: str
    peer_id_hex: str
    addrs: tuple[str, ...]
    health_seq: int
    health: bytes
    autonat: str


class DiscoveryClient:
    """Talks to the sidecar HTTP API. ``api`` is ``127.0.0.1:<port>``."""

    # Idle connections kept for the next call, for the whole client (any thread). Calls in flight at one
    # moment each have a connection of their own, as always; when they end at most this many stay open.
    KEPT_IDLE_MAX = 4
    # A WRITE is never sent on a connection that has been idle for longer than this: it gets a new one, as
    # every write did before connections were kept. A write is not sent twice, so it must not meet a
    # connection the server is closing for idleness while the request is on its way. The sidecar's API
    # (axum 0.7.9 ``serve``, hyper 1.11.0) closes no idle connection by itself today: hyper's 30 s header
    # read timeout needs a timer and axum sets none (axum-0.7.9/src/serve.rs:254, hyper-1.11.0
    # src/server/conn/http1.rs:250 and src/common/time.rs:70); this bound is well under that default should
    # a later build set the timer. Reads use any kept connection and are asked once more on a new one.
    WRITE_IDLE_MAX_S = 10.0

    def __init__(self, api: str, *, timeout: float = 15.0):
        host, port = _loopback(api)
        self._host = host
        self._port = port
        self._timeout = timeout
        # Kept connections belong to the client, not to a thread: the participant runs every call on a
        # thread of its own (``session.run_bounded``), so a connection kept per thread was never used
        # twice there, and a learner in a hold opened some 250 connections a second to its own sidecar
        # (an unpublished measurement). A connection is used by one call at a time: a call takes one out of
        # ``_idle`` (or opens one) and puts it back when its answer has been read in full.
        self._idle: list[HTTPConnection] = []
        self._idle_lock = threading.Lock()

    def _take_idle(self, *, for_write: bool = False) -> HTTPConnection | None:
        """An idle kept connection that is still open, or None. One the sidecar has closed (it ended or
        closed an idle connection) is readable at once (end of stream): it is dropped here, BEFORE anything
        is sent on it, so a request is not lost to a connection that was already dead."""
        while True:
            with self._idle_lock:
                if not self._idle:
                    return None
                conn = self._idle.pop()
            sock = conn.sock
            try:
                if sock is None or (for_write and time.monotonic() - getattr(conn, "_idle_since", 0.0)
                                    > self.WRITE_IDLE_MAX_S):
                    dead = True
                else:
                    look = select.poll()        # not select(): a relay holds descriptors above its limit
                    look.register(sock, select.POLLIN)
                    dead = bool(look.poll(0))   # readable, closed or in error: nothing is expected on it
            except (OSError, ValueError):
                dead = True
            if not dead:
                return conn
            conn.close()

    def _give_back(self, conn: HTTPConnection) -> None:
        conn._idle_since = time.monotonic()
        with self._idle_lock:
            if len(self._idle) < self.KEPT_IDLE_MAX:
                self._idle.append(conn)
                return
        conn.close()

    def status(self) -> dict:
        return self._call("GET", "/v1/status")

    def fetch_control_head(self) -> ControlHeadView:
        body = self._call("GET", "/v1/head")
        try:
            return ControlHeadView(bytes.fromhex(body["head_hex"]), bytes.fromhex(body["pointer_hex"]),
                                   frozenset(bytes.fromhex(p) for p in body["served_by"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None

    def fetch_trust_anchors(self) -> dict:
        """Adopted B7 signed envelopes, checked against their advertised CIDs."""
        body = self._call("GET", "/v1/trust-anchors")
        def checked(row):
            raw = bytes.fromhex(row["bytes_hex"])
            if ids.cid(raw) != bytes.fromhex(row["cid_hex"]):
                raise DynError(DynStatus.RECORD_REJECTED, "trust anchor CID mismatch")
            return raw
        try:
            return {"cluster_genesis": checked(body["cluster_genesis"]),
                    "control_service_cert": checked(body["control_service_cert"]),
                    "successions": tuple(checked(row) for row in body["successions"])}
        except (KeyError, TypeError, ValueError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None

    def fetch_blob(self, cid: bytes, *, deadline=None) -> bytes:
        bounds = {} if deadline is None else {"deadline": deadline}
        body = self._call("GET", "/v1/blob/" + quote(cid.hex(), safe=""), accept_cbor=True, **bounds)
        try:
            raw = body["bytes"] if "bytes" in body else bytes.fromhex(body["bytes_hex"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None
        if type(raw) is not bytes or ids.cid(raw) != cid:
            raise DynError(DynStatus.REFUSED_DIGEST, "native blob CID mismatch")
        return raw

    def head_fetcher(self) -> Callable[[bytes], bytes | None]:
        """``cid -> bytes`` for ``HeadAcceptor.offer``. Unknown CIDs return None."""

        def fetch(cid: bytes) -> bytes | None:
            try:
                return self.fetch_blob(cid)
            except DynError:
                return None

        return fetch

    def relays(self) -> list[RelayInfo]:
        body = self._call("GET", "/v1/relays")
        try:
            rows = body["relays"]
            out = []
            for row in rows:
                hx = row.get("health_hex") or ""
                out.append(RelayInfo(
                    peer_id=row["peer_id"],
                    peer_id_hex=row["peer_id_hex"],
                    addrs=tuple(row["addrs"]),
                    health_seq=int(row["health_seq"]),
                    health=bytes.fromhex(hx) if hx else b"",
                    autonat=row["autonat"],
                ))
        except (KeyError, TypeError, ValueError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None
        return out

    def probe_service(self, peer_id: str, *, incarnation: int, sequence: int) -> list[dict]:
        """Test-only B4.7 hook (requires sidecar --test-probe).

        Returns local endpoint measurements only (C-RC2-14).
        Explicit test counters do not share a production runtime sequence authority.
        """
        return self._call("POST", "/v1/probe", {"peer_id": peer_id, "incarnation": incarnation, "sequence": sequence})["observations"]

    def publish_peer_record(self, body: dict) -> int:
        """Relay only. The sidecar overwrites identity, seq, and expiry, then signs."""
        raw = PARALLAX_PEER_RECORD.encode(body)
        reply = self._call("POST", "/v1/publish/peer-record", {"body_hex": raw.hex()})
        try:
            return int(reply["seq"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None

    def publish_relay_health(self, body: dict) -> None:
        """Relay only. The sidecar overwrites time, expiry, seq, and peer id, then signs."""
        raw = RELAY_HEALTH.encode(body)
        self._call("POST", "/v1/publish/relay-health", {"body_hex": raw.hex()})

    def publish_head(self, pointer: bytes, head: bytes,
                     blobs: list[tuple[bytes, bytes]] | None = None, *, base_head_cid: bytes | None = None) -> None:
        """Publish an already-signed head pointer, head, and closure blobs."""
        payload = cbor.encode({
            "pointer": pointer, "head": head, "blobs": [list(row) for row in (blobs or [])],
        })
        condition = {'if_match': '"' + base_head_cid.hex() + '"'} if base_head_cid is not None else {}
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                self._call('POST', '/v1/publish/head', payload, deadline=deadline, **condition)
                return
            except DynError as exc:
                # A busy validator has not admitted this request. Retain exact
                # signed bytes and the original budget; transport ambiguity,
                # forks, stale floors and all other refusals remain failures.
                if exc.status != DynStatus.RETRY_UNAVAILABLE or str(exc) != 'RETRY_UNAVAILABLE: validation busy':
                    raise
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(.05, remaining))

    def _call(self, method: str, path: str, payload: dict | bytes | None = None, *, deadline=None, accept_cbor=False, if_match=None) -> dict:
        data = payload if isinstance(payload, bytes) else (b"" if payload is None else json.dumps(payload).encode("utf-8"))
        timeout = self._timeout if deadline is None else min(self._timeout, deadline-time.monotonic())
        if timeout <= 0:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, 'original head publication deadline expired')
        headers = {
            "Content-Type": "application/cbor" if isinstance(payload, bytes) else "application/json",
            "Content-Length": str(len(data)),
            "Connection": "keep-alive",
        }
        if accept_cbor:
            headers["Accept"] = "application/cbor"
        if if_match is not None:
            headers['If-Match'] = if_match
        conn = self._take_idle(for_write=method != "GET")
        for attempt in (0, 1):
            reused = conn is not None
            if conn is None:
                conn = HTTPConnection(self._host, self._port, timeout=timeout)
            elif conn.sock is not None:
                conn.sock.settimeout(timeout)
            try:
                conn.request(method, path, body=data, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
            except (OSError, IncompleteRead, HTTPException) as exc:
                conn.close()
                conn = None
                if reused and attempt == 0 and method == "GET":
                    continue    # the kept connection was closed by the sidecar: once more on a new one
                # A write is never sent a second time: one that failed after it was sent cannot be told
                # from one the sidecar never saw, on a kept connection as on a new one. The caller gets
                # the same refusal as before and decides (the next call opens a new connection).
                if isinstance(exc, HTTPException) and not isinstance(exc, IncompleteRead):
                    raise
                raise DynError(DynStatus.RETRY_UNAVAILABLE, str(exc)) from None
            break
        # (a response that does not say it stays open is not kept: as a write's connection never was)
        if getattr(resp, "will_close", True) is False:
            self._give_back(conn)
        else:
            conn.close()
        if deadline is not None and time.monotonic() >= deadline:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, 'original head publication deadline expired')
        if resp.status != 200:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, f"http {resp.status}")
        try:
            if accept_cbor and resp.getheader("Content-Type") == "application/cbor":
                body = cbor.decode(raw)
            else:
                body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, cbor.CanonicalError) as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None
        if not isinstance(body, dict):
            raise DynError(DynStatus.REFUSED_STATE, "response")
        code = body.get("code")
        try:
            status = parse_status(code)
        except ValueError as exc:
            raise DynError(DynStatus.REFUSED_STATE, str(exc)) from None
        if status not in SUCCESS:
            err = DynError(status, str(body.get("detail") or ""))
            err.body = body
            raise err
        return body


def _loopback(api: str) -> tuple[str, int]:
    # [DECISION] Unix sockets are refused here, matching the sidecar this slice.
    if api.startswith("/") or api.startswith("unix:"):
        raise DynError(DynStatus.ROLE_DENIED, "api bind must be loopback")
    host, sep, port_s = api.rpartition(":")
    if not sep:
        raise DynError(DynStatus.ROLE_DENIED, "api bind must be loopback")
    host = host.strip("[]")
    if host != "127.0.0.1":
        raise DynError(DynStatus.ROLE_DENIED, "api bind must be 127.0.0.1")
    try:
        port = int(port_s)
    except ValueError:
        raise DynError(DynStatus.ROLE_DENIED, "api bind must be loopback") from None
    if not (0 <= port <= 65535):
        raise DynError(DynStatus.ROLE_DENIED, "api bind must be loopback")
    return host, port
