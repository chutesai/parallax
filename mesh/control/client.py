"""etcd v3 ControlStore client (JSON gateway) with explicit commit-ambiguity classification.

CONTRACTS.md A0-16/A0-17/A7-04: a mutating request that may have reached the server
and whose reply was lost is UNKNOWN_COMMIT, never a rejection. This client therefore
separates three failure classes:

* ``StoreUnavailable`` — no endpoint accepted a connection; the request was provably
  not sent (safe to report RETRY_UNAVAILABLE).
* ``AmbiguousCommit`` — a mutating request was (or may have been) sent and no
  definite reply arrived; the caller must resolve it by querying the operation's
  receipt (``txn.commit`` does this) and must never treat it as an abort.
* ``StoreError`` — the server definitely refused the request (bad argument, unknown
  lease, compacted revision, too many operations); nothing was applied.

Reads are idempotent and fail over across endpoints. Linearizable reads are the
default (``serializable=False``); watches are hints only (A7-01).
"""

from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import socket
import threading
import codecs
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Sequence
from urllib.parse import urlsplit


WATCH_FRAME_MAX_BYTES = 4 << 20

log = logging.getLogger(__name__)


class StoreUnavailable(RuntimeError):
    """No endpoint could be reached; nothing was sent."""


class AmbiguousCommit(RuntimeError):
    """A mutating request may have reached the server; its outcome is unknown."""


#: The place mark of a read that could not be sent before its own deadline (sealed
#: relay_tier_policy.request_line reads it; see ``mark_read_deadline``).
PLACE_READ_DEADLINE = "store_read_deadline"


def mark_read_deadline(exc, *, mutating: bool, errors) -> BaseException:
    """Mark a ``StoreUnavailable`` raised for a READ whose deadline passed before it was sent (nothing went
    to the server, nothing can have changed). A mutation, or a read that failed for another reason, is not
    marked. The mark is read by the place that logs an elected service's failed turn."""
    if not mutating and errors and all("deadline reached before" in str(e) for e in errors):
        exc.request_line_place = PLACE_READ_DEADLINE
    return exc


class StoreError(RuntimeError):
    """The server definitely rejected the request; nothing was applied."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class Compacted(StoreError):
    def __init__(self, compact_revision: int):
        super().__init__(f"revision compacted (compact_revision={compact_revision})", 11)
        self.compact_revision = compact_revision


# gRPC status codes that are definite (the request was not applied).
_DEFINITE_CODES = {3, 5, 7, 9, 11, 16}   # INVALID_ARGUMENT, NOT_FOUND, PERMISSION_DENIED,
#                                          FAILED_PRECONDITION, OUT_OF_RANGE, UNAUTHENTICATED.
# RESOURCE_EXHAUSTED (8, e.g. NOSPACE) is NOT definite for mutations: etcd documents that a write can succeed while
# NOSPACE is returned, so a mutating request with code 8 is AmbiguousCommit (resolved by the receipt protocol).


def _b64(b: bytes | str) -> str:
    return base64.b64encode(b.encode() if isinstance(b, str) else bytes(b)).decode()


def _unb64(s: str | None) -> bytes:
    return base64.b64decode(s) if s else b""


def prefix_end(prefix: bytes) -> bytes:
    end = bytearray(prefix)
    while end and end[-1] == 0xFF:
        end.pop()
    if not end:
        return b"\x00"
    end[-1] += 1
    return bytes(end)


@dataclass(frozen=True)
class Row:
    key: str
    value: bytes
    mod_revision: int
    create_revision: int
    version: int
    lease: int


def _row(kv: dict) -> Row:
    return Row(key=_unb64(kv["key"]).decode(), value=_unb64(kv.get("value")),
               mod_revision=int(kv.get("mod_revision", 0)), create_revision=int(kv.get("create_revision", 0)),
               version=int(kv.get("version", 0)), lease=int(kv.get("lease", 0)))


# ---------------------------------------------------------------------------
# Transaction operations (one etcd Txn; A0-08 conjunction only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Cmp:
    key: str
    target: str          # VERSION | MOD | VALUE | LEASE | CREATE
    result: str          # EQUAL | NOT_EQUAL | GREATER | LESS
    value: int | bytes
    range_end: str | None = None

    def to_json(self) -> dict:
        out = {"key": _b64(self.key), "target": self.target, "result": self.result}
        if self.range_end is not None:
            out["range_end"] = _b64(self.range_end)
        if self.target == "VALUE":
            out["value"] = _b64(self.value)  # type: ignore[arg-type]
        else:
            name = {"VERSION": "version", "MOD": "mod_revision", "CREATE": "create_revision", "LEASE": "lease"}[self.target]
            out[name] = str(int(self.value))  # type: ignore[arg-type]
        return out


@dataclass(frozen=True)
class Put:
    key: str
    value: bytes
    lease: int = 0

    def to_json(self) -> dict:
        body = {"key": _b64(self.key), "value": _b64(self.value)}
        if self.lease:
            body["lease"] = str(self.lease)
        return {"request_put": body}


@dataclass(frozen=True)
class Delete:
    key: str
    range_end: str | None = None

    def to_json(self) -> dict:
        body = {"key": _b64(self.key)}
        if self.range_end is not None:
            body["range_end"] = _b64(self.range_end)
        return {"request_delete_range": body}


@dataclass(frozen=True)
class Get:
    key: str
    range_end: str | None = None

    def to_json(self) -> dict:
        body = {"key": _b64(self.key)}
        if self.range_end is not None:
            body["range_end"] = _b64(self.range_end)
        return {"request_range": body}


Op = Put | Delete | Get


@dataclass
class TxnResult:
    succeeded: bool
    revision: int
    responses: list = field(default_factory=list)

    def ranges(self) -> list[list[Row]]:
        out = []
        for r in self.responses:
            rr = r.get("response_range")
            if rr is not None:
                out.append([_row(kv) for kv in rr.get("kvs", [])])
        return out


@dataclass
class WatchEvent:
    type: str            # PUT | DELETE
    row: Row
    prev: Row | None


@dataclass
class WatchBatch:
    revision: int
    events: list[WatchEvent]


@dataclass
class Member:
    id: int
    name: str
    peer_urls: list[str]
    client_urls: list[str]
    is_learner: bool


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class EtcdControlStore:
    """One etcd cluster. Thread-safe: one HTTP connection per (thread, endpoint)."""

    # What builds the object that closes a socket at a deadline: (delay seconds, function) -> something with
    # daemon, start() and cancel(). A thread per deadline in the base; the sealed
    # relay_tier_policy.relay_capacity.store_deadline_watch replaces it in a relay process
    # (mesh/control/deadline_watch.py: one thread for all of them).
    _deadline_timer = staticmethod(lambda delay, fn: threading.Timer(delay, fn))    # the module's Timer, looked up per call

    def __init__(self, endpoints: Sequence[str], *, timeout: float = 5.0, member_api_timeout: float = 60.0,
                 expected_cluster_id: int | None = None, ssl_context: Any | None = None):
        if not endpoints:
            raise ValueError("no etcd endpoints")
        self.endpoints = list(endpoints)
        self.timeout = timeout
        # Sealed relay_tier_policy.wide_area.store_attempt_ms (set by the relay runtime; None: as before): the
        # longest ONE endpoint may take to connect, and to answer a READ, before the next endpoint is tried.
        # Without it a voter that answers nothing takes the call's whole deadline (or ``timeout``) alone.
        self.attempt_timeout: float | None = None
        self.member_api_timeout = member_api_timeout
        from mesh.runtime.backbone.tls import enforce_etcd_tls_endpoints, make_etcd_ssl_context
        enforce_etcd_tls_endpoints(self.endpoints)
        self._ssl_context = ssl_context
        if self._ssl_context is None and any(str(ep).startswith("https://") for ep in self.endpoints):
            self._ssl_context = make_etcd_ssl_context()
        elif self._ssl_context is not None:
            # a context the caller built: it is put under the sealed transport_security.pq_kex here
            # too (a no-op without the key, and for a context that is already under it)
            from mesh.runtime.backbone import pq_kex
            pq_kex.apply_to_context(self._ssl_context, what="control store client")
        self._local = threading.local()
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {}
        self.cluster_id: int | None = expected_cluster_id
        self._verified: set[str] = set()
        self._verified_at: dict[str, float] = {}
        self._quarantined: set[str] = set()
        self._active_sockets = {}
        # Native etcd v3 gRPC mTLS pool (activated automatically when etcd RBAC rejects HTTP gateway CN certs).
        self._use_grpc: bool = False
        self._grpc_pool = None
        self._tls_paths: tuple[str, str, str] | None = getattr(self._ssl_context, "_mesh_tls_paths", None)
        if self._tls_paths is None and any(str(ep).startswith("https://") for ep in self.endpoints):
            self._tls_paths = (
                os.environ.get("MESH_ETCD_TLS_CA", "").strip(),
                os.environ.get("MESH_ETCD_TLS_CERT", "").strip(),
                os.environ.get("MESH_ETCD_TLS_KEY", "").strip(),
            )
        # The endpoint the last watch of this store was opened on (None: none yet, the first of the list).
        self._watch_endpoint: str | None = None

    @property
    def request_context(self):
        return getattr(self._local, 'deadline', None), getattr(self._local, 'cancelled', None)

    @contextmanager
    def read_only_request(self):
        """Fence control writes from this request, including leases and failed mutations."""
        previous = getattr(self._local, 'read_only', False)
        self._local.read_only = True
        try:
            yield
        finally:
            self._local.read_only = previous

    @contextmanager
    def request_cancellation(self, cancelled):
        """A private caller may cancel its own in-flight transport on teardown."""
        previous = getattr(self._local, 'cancelled', None)
        self._local.cancelled = cancelled
        try:
            yield
        finally:
            self._local.cancelled = previous

    def cancel_requests(self, thread_id):
        with self._lock:
            sock = self._active_sockets.get(thread_id)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    # -- transport --------------------------------------------------------
    @contextmanager
    def request_deadline(self, deadline: float):
        """Bound nested calls on this thread by one absolute monotonic deadline.

        A nested query may shorten the phase budget; it can never extend it.
        Other callers sharing this store keep their own deadlines.
        """
        previous = getattr(self._local, "deadline", None)
        self._local.deadline = deadline if previous is None else min(previous, deadline)
        try:
            yield
        finally:
            self._local.deadline = previous

    def set_endpoints(self, endpoints: Sequence[str]) -> None:
        with self._lock:
            self.endpoints = list(endpoints)

    def follow_members(self, *, deadline: float | None = None) -> list[str]:
        """Replace the endpoint list by the client URLs the store's own members advertise.

        The list a process is started with is only where it first finds the store. Members can be
        replaced (added as learner, promoted, removed) at other addresses; a client that keeps its
        first list loses the store, one replaced voter at a time, while the store stays healthy.

        The member list is read linearizably through the store itself, on an endpoint whose
        cluster id was accepted; every new endpoint is still verified against the pinned cluster
        id before it is sent a mutation, and a foreign one is quarantined, exactly as for a
        configured endpoint. Endpoints that are still members keep their order (so a working
        connection and the watch endpoint stay). On any failure the list is left as it is.
        Nothing calls this unless a caller selects it. Returns the list in use afterwards.
        """
        try:
            members = self.member_list(linearizable=True, deadline=deadline)
        except (StoreUnavailable, StoreError, KeyError, ValueError, TypeError):
            return list(self.endpoints)
        urls: list[str] = []
        for m in members:
            if m.is_learner:
                continue
            for u in m.client_urls:
                u = str(u).rstrip("/")
                parts = urlsplit(u)
                if parts.scheme in ("http", "https") and parts.hostname and parts.port and u not in urls:
                    urls.append(u)
        if not urls:
            return list(self.endpoints)
        try:
            from mesh.runtime.backbone.tls import enforce_etcd_tls_endpoints
            enforce_etcd_tls_endpoints(urls)
        except Exception:
            return list(self.endpoints)
        with self._lock:
            kept = [e for e in self.endpoints if e in urls]
            new = kept + [u for u in urls if u not in kept]
            if new != self.endpoints:
                self.stats["follow_members_changed"] = self.stats.get("follow_members_changed", 0) + 1
                self.endpoints = new
            return list(self.endpoints)

    def start_member_follower(self, stop, *, interval_s: float = 10.0):
        """A daemon thread that calls ``follow_members`` every ``interval_s`` until ``stop`` is set."""
        def _loop():
            while not stop.wait(max(1.0, float(interval_s))):
                try:
                    self.follow_members(deadline=time.monotonic() + min(5.0, float(self.timeout)))
                except Exception:      # never let the refresh end the process that owns the store
                    pass
        t = threading.Thread(target=_loop, name="store-member-follower", daemon=True)
        t.start()
        return t

    def _conns(self) -> dict:
        c = getattr(self._local, "conns", None)
        if c is None:
            c = self._local.conns = {}
        return c

    def _count(self, path: str) -> None:
        with self._lock:
            self.stats[path] = self.stats.get(path, 0) + 1

    def _cluster_of(self, result: dict) -> int | None:
        try:
            value = result.get('result', result)
            hdr = value.get("header")
            raw = hdr["cluster_id"]
            if type(raw) not in (int, str) or isinstance(raw, str) and not raw.isdecimal():
                return None
            cid = int(raw)
            return cid if 0 < cid < 1 << 64 else None
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def _accept_cluster(self, ep: str, cid: int | None) -> bool:
        """Bind this store to ONE etcd cluster (A7-01). A mismatching endpoint is quarantined."""
        if cid is None:
            with self._lock:
                self._verified.discard(ep)
            return False
        with self._lock:
            if self.cluster_id is None:
                self.cluster_id = cid
            if cid != self.cluster_id:
                self._quarantined.add(ep)
                return False
            self._verified.add(ep)
            self._verified_at[ep] = time.monotonic()
            return True

    def _verify_endpoint(self, ep: str, conns: dict, timeout: float | None, deadline: float | None = None) -> bool:
        """Learn an endpoint's cluster id with a read BEFORE sending it any mutation."""
        import os as _os
        cache_on = _os.environ.get("MESH_SCALE_CACHE_ENDPOINT_VERIFY", "1").strip().lower() not in {"0", "false", "no", "off"}
        if cache_on and ep in conns:
            with self._lock:
                ts = self._verified_at.get(ep)
                if ep in self._verified and ts is not None and (time.monotonic() - ts) < 30.0:
                    return True
        # Refresh before every mutation/reconnect when cache is off or stale.
        with self._lock:
            self._verified.discard(ep)
            self._verified_at.pop(ep, None)
        try:
            self._post("/v3/kv/range", {"key": _b64("\x00"), "count_only": True}, mutating=False,
                       endpoints=[ep], timeout=timeout, deadline=deadline)
        except StoreError as exc:
            if exc.code == 7:
                # Under role-based etcd RBAC, roles hold exact-key read on "__probe__" instead of "\x00".
                try:
                    self._post("/v3/kv/range", {"key": _b64("__probe__"), "count_only": True}, mutating=False,
                               endpoints=[ep], timeout=timeout, deadline=deadline)
                except (StoreUnavailable, StoreError):
                    return False
            else:
                return False
        except StoreUnavailable:
            return False
        return ep in self._verified

    def _get_grpc_pool(self):
        with self._lock:
            if self._grpc_pool is None:
                from mesh.control.etcd_grpc import GrpcPool
                self._grpc_pool = GrpcPool(self._tls_paths)
            return self._grpc_pool

    def _post_grpc(self, path: str, body: dict, *, mutating: bool, endpoints: Sequence[str] | None = None,
                   timeout: float | None = None, deadline: float | None = None) -> dict:
        import grpc

        scoped = getattr(self._local, "deadline", None)
        cancelled = getattr(self._local, 'cancelled', None)
        if cancelled is not None and cancelled.is_set():
            raise StoreUnavailable('request cancelled before dispatch')
        if scoped is not None:
            deadline = scoped if deadline is None else min(scoped, deadline)
        pool = self._get_grpc_pool()
        errors: list[str] = []
        conns = self._conns()
        for ep in list(endpoints if endpoints is not None else self.endpoints):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(f"{ep}: deadline reached before send")
                    break
                timeout = remaining
            if ep in self._quarantined:
                errors.append(f"{ep}: quarantined (foreign cluster)")
                continue
            if mutating and not self._verify_endpoint(ep, conns, timeout, deadline):
                if deadline is not None:
                    timeout = max(0.001, deadline - time.monotonic())
                errors.append(f"{ep}: cluster identity not verified")
                continue
            call_to = timeout or self.timeout
            if self.attempt_timeout is not None and not mutating:
                call_to = min(call_to, self.attempt_timeout)
            try:
                self._count(path)
                result = pool.call(ep, path, body, timeout=max(0.05, float(call_to)))
            except grpc.RpcError as exc:
                code_obj = exc.code()
                code_num = int(code_obj.value[0]) if hasattr(code_obj, "value") and isinstance(code_obj.value, tuple) else None
                detail = exc.details() or str(exc)
                if code_num in _DEFINITE_CODES:
                    if code_num == 11 and "compacted" in detail.lower():
                        raise Compacted(0) from None
                    raise StoreError(f"{path}: {detail}", code_num) from None
                pool.drop(ep)
                if mutating:
                    raise AmbiguousCommit(f"{ep}{path}: gRPC {code_obj}: {detail}") from None
                errors.append(f"{ep}: gRPC {code_obj}: {detail}")
                continue
            except Exception as exc:
                pool.drop(ep)
                if mutating:
                    raise AmbiguousCommit(f"{ep}{path}: {exc}") from None
                errors.append(f"{ep}: {exc}")
                continue
            cid = self._cluster_of(result)
            if not self._accept_cluster(ep, cid):
                pool.drop(ep)
                if mutating:
                    raise AmbiguousCommit(f"{ep}{path}: reply from a foreign or unidentified etcd cluster")
                errors.append(f"{ep}: foreign or unidentified cluster")
                continue
            try:
                self._validate_reply(path, body, result)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                pool.drop(ep)
                if mutating:
                    raise AmbiguousCommit(f'{ep}{path}: malformed reply: {exc}') from None
                errors.append(f'{ep}: malformed reply')
                continue
            self.last_reply_monotonic = time.monotonic()
            return result
        raise mark_read_deadline(StoreUnavailable("; ".join(errors) or "no endpoints"),
                                 mutating=mutating, errors=errors)

    def _post(self, path: str, body: dict, *, mutating: bool, endpoints: Sequence[str] | None = None,
              timeout: float | None = None, deadline: float | None = None) -> dict:
        """``deadline`` (monotonic seconds) bounds the WHOLE call: verification, connect, send and reply."""
        if mutating and getattr(self._local, 'read_only', False):
            raise StoreError('control mutation attempted by a read-only request')
        if self._use_grpc:
            return self._post_grpc(path, body, mutating=mutating, endpoints=endpoints, timeout=timeout, deadline=deadline)
        scoped = getattr(self._local, "deadline", None)
        cancelled = getattr(self._local, 'cancelled', None)
        if cancelled is not None and cancelled.is_set():
            raise StoreUnavailable('request cancelled before dispatch')
        if scoped is not None:
            deadline = scoped if deadline is None else min(scoped, deadline)
        payload = json.dumps(body).encode()
        errors: list[str] = []
        conns = self._conns()
        for ep in list(endpoints if endpoints is not None else self.endpoints):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(f"{ep}: deadline reached before send")
                    break
                timeout = remaining
            if ep in self._quarantined:
                errors.append(f"{ep}: quarantined (foreign cluster)")
                continue
            if mutating and not self._verify_endpoint(ep, conns, timeout, deadline):
                if deadline is not None:
                    timeout = max(0.001, deadline - time.monotonic())
                errors.append(f"{ep}: cluster identity not verified")
                continue
            url = urlsplit(ep)
            conn = conns.get(ep)
            try:
                if conn is None:
                    if deadline is not None:
                        timeout = deadline - time.monotonic()
                        if timeout <= 0:
                            errors.append(f"{ep}: deadline reached before connect")
                            break
                    _connect_s = timeout or self.timeout
                    if self.attempt_timeout is not None:
                        _connect_s = min(_connect_s, self.attempt_timeout)
                    if url.scheme == "https":
                        conn = http.client.HTTPSConnection(
                            url.hostname, url.port, timeout=_connect_s, context=self._ssl_context
                        )
                    else:
                        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=_connect_s)
                    conn.connect()   # failure here: provably not sent
                    conns[ep] = conn
                # Every request runs under its own deadline, also on a pooled connection.
                conn.timeout = timeout or self.timeout
                if self.attempt_timeout is not None and not mutating:
                    conn.timeout = min(conn.timeout, self.attempt_timeout)     # a read: the next endpoint can answer it
                if conn.sock is not None:
                    conn.sock.settimeout(conn.timeout)
            except OSError as exc:
                conns.pop(ep, None)
                errors.append(f"{ep}: connect {exc}")
                continue
            if deadline is not None:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    errors.append(f"{ep}: deadline reached before send")
                    break
            watchdog = None
            if deadline is not None and conn.sock is None:
                # A pooled connection closed by the previous response: reconnect explicitly so the watchdog
                # captures the socket this request really uses (connect failure = not sent).
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(f"{ep}: deadline reached before reconnect")
                    break
                conn.timeout = remaining if self.attempt_timeout is None else min(remaining, self.attempt_timeout)
                try:
                    conn.connect()
                except OSError as exc:
                    conns.pop(ep, None)
                    errors.append(f"{ep}: reconnect {exc}")
                    continue
                _left = max(0.001, deadline - time.monotonic())
                conn.sock.settimeout(_left if self.attempt_timeout is None or mutating else min(_left, self.attempt_timeout))
            if deadline is not None:
                # One absolute deadline across send, headers and body: a timer closes the socket at the
                # deadline, so the call fails (AmbiguousCommit for mutations) instead of overrunning.
                live_sock = conn.sock    # captured: HTTPResponse keeps reading it even after conn detaches it

                def _expire(sk=live_sock):
                    try:
                        if sk is not None:
                            sk.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                watchdog = self._deadline_timer(max(0.0, deadline - time.monotonic()), _expire)
                watchdog.daemon = True
                watchdog.start()
            try:
                # Cancellation observed before request() proves no dispatch.
                if cancelled is not None and cancelled.is_set():
                    raise StoreUnavailable('request cancelled before dispatch')
                with self._lock:
                    self._active_sockets[threading.get_ident()] = conn.sock
                self._count(path)
                # Local lock waits can exhaust the budget before the socket
                # timer runs. No HTTP bytes for this request have been sent.
                if deadline is not None and time.monotonic() >= deadline:
                    conn.close()
                    conns.pop(ep, None)
                    raise mark_read_deadline(StoreUnavailable(f"{ep}: deadline reached before send"),
                                             mutating=mutating,
                                             errors=errors + [f"{ep}: deadline reached before send"])
                conn.request("POST", url.path.rstrip("/") + path, payload, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("member-API deadline elapsed during the call")
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                conns.pop(ep, None)
                if mutating:
                    # Bytes may have reached the server (including a stale pooled socket).
                    raise AmbiguousCommit(f"{ep}{path}: {exc}") from None
                errors.append(f"{ep}: {exc}")
                continue
            finally:
                with self._lock:
                    self._active_sockets.pop(threading.get_ident(), None)
                if watchdog is not None:
                    watchdog.cancel()
            if resp.status == 400 and b"CommonName of client" in data:
                conn.close()
                conns.pop(ep, None)
                self._use_grpc = True
                return self._post_grpc(path, body, mutating=mutating, endpoints=endpoints, timeout=timeout, deadline=deadline)
            try:
                result = json.loads(data) if data else {}
                if not isinstance(result, dict) or ('result' in result and not isinstance(result['result'], dict)):
                    raise ValueError('reply is not a map')
            except (ValueError, TypeError):
                if mutating:
                    raise AmbiguousCommit(f"{ep}{path}: undecodable reply") from None
                errors.append(f"{ep}: undecodable reply")
                continue
            # Error-only gateway responses may omit a header; they never
            # establish identity and still take the typed error path below.
            error_only = resp.status >= 400 or 'error' in result and 'header' not in result
            cid = self._cluster_of(result)
            if not self._accept_cluster(ep, cid) and not (error_only and cid is None):
                conn.close()
                conns.pop(ep, None)
                if mutating:
                    # Never claim "nothing applied" for a reply we cannot attribute (A7-01).
                    raise AmbiguousCommit(f"{ep}{path}: reply from a foreign or unidentified etcd cluster")
                errors.append(f"{ep}: foreign or unidentified cluster")
                continue
            if resp.status >= 400 or "error" in result and "header" not in result:
                code = result.get("code")
                if type(code) is not int:
                    code = None
                msg = result.get("message") or result.get("error") or f"HTTP {resp.status}"
                if code in _DEFINITE_CODES:
                    if code == 11 and "compacted" in str(msg):
                        raise Compacted(int(result.get("compact_revision", 0) or 0))
                    raise StoreError(f"{path}: {msg}", code)
                if mutating:
                    raise AmbiguousCommit(f"{ep}{path}: server error code={code} {msg}")
                errors.append(f"{ep}: code={code} {msg}")
                continue
            try:
                self._validate_reply(path, body, result)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                conn.close()
                conns.pop(ep, None)
                if mutating:
                    raise AmbiguousCommit(f'{ep}{path}: malformed reply: {exc}') from None
                errors.append(f'{ep}: malformed reply')
                continue
            self.last_reply_monotonic = time.monotonic()    # read by request_line.StoreTrouble
            return result
        raise mark_read_deadline(StoreUnavailable("; ".join(errors) or "no endpoints"),
                                 mutating=mutating, errors=errors)

    @staticmethod
    def _validate_reply(path, request, result):
        value = result.get('result', result)
        def number(raw):
            if type(raw) not in (int, str) or isinstance(raw, str) and not raw.lstrip('-').isdecimal():
                raise ValueError('integer reply field required')
            return int(raw)
        # Membership/lease gateway replies omit the protobuf zero revision.
        number(value['header'].get('revision', 0))
        if path == '/v3/kv/range':
            if not isinstance(value.get('kvs', []), list):
                raise ValueError('range rows must be an array')
            for kv in value.get('kvs', []):
                _row(kv)
        elif path == '/v3/kv/txn':
            if type(value.get('succeeded', False)) is not bool or not isinstance(value.get('responses', []), list):
                raise ValueError('transaction result shape')
            # A read-only exact-key transaction must answer every requested key.
            if request['success'] and not request['compare'] and all('request_range' in op for op in request['success']):
                responses = value.get('responses', [])
                if len(responses) != len(request['success']):
                    raise ValueError('partial read transaction')
                for response in responses:
                    for kv in response['response_range'].get('kvs', []):
                        _row(kv)
        elif path == '/v3/cluster/member/add':
            number(value['member']['ID'])
        elif path == '/v3/cluster/member/list':
            for member in value.get('members', []):
                number(member['ID'])
        elif path == '/v3/lease/grant':
            number(value['ID'])
            number(value['TTL'])
        elif path == '/v3/lease/keepalive':
            number(value.get('TTL', 0))

    # -- kv --------------------------------------------------------------
    def range(self, key: str, range_end: str | bytes | None = None, *, revision: int = 0, limit: int = 0,
              serializable: bool = False, keys_only: bool = False, count_only: bool = False,
              min_mod_revision: int = 0) -> tuple[list[Row], int, bool, int]:
        body: dict = {"key": _b64(key)}
        if range_end is not None:
            body["range_end"] = _b64(range_end)
        if revision:
            body["revision"] = str(revision)
        if limit:
            body["limit"] = str(limit)
        if serializable:
            body["serializable"] = True
        if keys_only:
            body["keys_only"] = True
        if count_only:
            body["count_only"] = True
        if min_mod_revision:
            body["min_mod_revision"] = str(min_mod_revision)
        r = self._post("/v3/kv/range", body, mutating=False)
        rows = [_row(kv) for kv in r.get("kvs", [])]
        return rows, int(r["header"]["revision"]), bool(r.get("more", False)), int(r.get("count", 0))

    def get(self, key: str, *, revision: int = 0) -> tuple[Row | None, int]:
        rows, rev, _, _ = self.range(key, revision=revision)
        return (rows[0] if rows else None), rev

    def get_many(self, keys: Sequence[str], *, revision: int = 0) -> tuple[dict[str, Row | None], int]:
        """Exact keys at ONE actual revision (read-only txn: safe to retry).

        Historical ranges all name the SAME revision. Return that selected
        cut rather than the later transaction header; rows keep etcd's actual
        MOD/create/version/lease fields. Compacted/future revisions refuse.
        """
        if type(revision) is not int or revision < 0:
            raise ValueError('nonnegative exact revision required')
        if not keys:
            if revision:
                self.range(chr(0),revision=revision,count_only=True)
                return {}, revision
            return {}, self.revision()
        import os as _os
        chunked = _os.environ.get("MESH_SCALE_CHUNKED_GET_MANY", "1").strip().lower() not in {"0", "false", "no", "off"}
        if chunked and len(keys) > 100:
            unique_keys = list(dict.fromkeys(keys))
            out_all: dict[str, Row | None] = {}
            pinned_rev = revision
            for i in range(0, len(unique_keys), 100):
                chunk = unique_keys[i : i + 100]
                part_rows, part_rev = self.get_many(chunk, revision=pinned_rev)
                if not pinned_rev:
                    pinned_rev = part_rev
                out_all.update(part_rows)
            return out_all, pinned_rev
        requests=[Get(k).to_json() for k in keys]
        if revision:
            for request in requests:request['request_range']['revision']=str(revision)
        r = self._post("/v3/kv/txn", {"compare": [], "success": requests}, mutating=False)
        out: dict[str, Row | None] = {}
        responses = r.get("responses", [])
        if len(responses) != len(keys):
            raise StoreError("incomplete batch of exact key ranges")
        for k, response in zip(keys, responses):
            rr = response.get("response_range")
            if not isinstance(rr, dict) or rr.get("more"):
                raise StoreError("incomplete exact key range")
            kvs = rr.get("kvs", [])
            if len(kvs) > 1 or int(rr.get("count", 0)) != len(kvs):
                raise StoreError("inconsistent exact key count")
            row = _row(kvs[0]) if kvs else None
            if row is not None and row.key != k:
                raise StoreError("mismatched exact key range")
            out[k] = row
        return out, revision or int(r["header"]["revision"])

    def range_bounded(self, start: str | bytes, end: str | bytes, *, revision: int = 0, page: int = 500,
                      keys_only: bool = False, min_mod_revision: int = 0) -> tuple[list[Row], int]:
        """Complete [start, end) range at one revision, paginated at that same revision."""
        cur = start.encode() if isinstance(start, str) else bytes(start)
        end_b = end.encode() if isinstance(end, str) else bytes(end)
        if cur >= end_b:
            return [], revision or self.revision()
        out: list[Row] = []
        rev = revision
        options: dict = {}
        if keys_only:
            options["keys_only"] = True
        if min_mod_revision:
            options["min_mod_revision"] = min_mod_revision
        while True:
            rows, hdr_rev, more, _ = self.range(cur.decode(), end_b, revision=rev, limit=page, **options)
            if more and not rows:
                raise StoreError("empty page in an unfinished prefix range")
            if not rev:
                rev = hdr_rev
            out.extend(rows)
            if not more or not rows:
                return out, rev
            cur = rows[-1].key.encode() + b"\x00"

    def range_prefix(self, prefix: str, *, revision: int = 0, page: int = 500, keys_only: bool = False,
                     min_mod_revision: int = 0) -> tuple[list[Row], int]:
        """Complete prefix at one revision, paginated at that same revision (A7-03)."""
        return self.range_bounded(
            prefix.encode(),
            prefix_end(prefix.encode()),
            revision=revision,
            page=page,
            keys_only=keys_only,
            min_mod_revision=min_mod_revision,
        )

    def ranges_bounded(self, spans: Sequence[tuple[bytes, bytes]], *, revision: int, page: int = 500,
                       keys_only: bool = False, max_ops: int = 64) -> list[list[Row]]:
        """Several complete ``[start, end)`` ranges at ONE fixed revision.

        One read-only transaction per ``max_ops`` spans instead of one request per span. The rows of
        span ``i`` are exactly ``range_bounded(start, end, revision=revision, ...)[0]``: a span with more
        than ``page`` rows is completed with range_bounded at the same revision.
        """
        if type(revision) is not int or revision < 1 or page < 1 or max_ops < 1:
            raise ValueError("positive exact revision, page and operation limit required")
        out: list[list[Row]] = [[] for _ in spans]
        live = [(i, bytes(s), bytes(e)) for i, (s, e) in enumerate(spans) if bytes(s) < bytes(e)]
        for offset in range(0, len(live), max_ops):
            group = live[offset:offset + max_ops]
            if len(group) == 1:
                i, start, end = group[0]
                out[i], _ = self.range_bounded(start, end, revision=revision, page=page, keys_only=keys_only)
                continue
            requests = []
            for _, start, end in group:
                body = {"key": _b64(start), "range_end": _b64(end), "revision": str(revision), "limit": str(page)}
                if keys_only:
                    body["keys_only"] = True
                requests.append({"request_range": body})
            reply = self._post("/v3/kv/txn", {"compare": [], "success": requests}, mutating=False)
            responses = reply.get("responses", ())
            if len(responses) != len(group):
                raise StoreError("incomplete batch of bounded ranges")
            for (i, _, end), response in zip(group, responses):
                rr = response.get("response_range")
                if not isinstance(rr, dict):
                    raise StoreError("incomplete bounded range in a batch")
                rows = [_row(kv) for kv in rr.get("kvs", [])]
                if rr.get("more"):
                    if not rows:
                        raise StoreError("empty page in an unfinished bounded range")
                    rest, _ = self.range_bounded(rows[-1].key.encode() + b"\x00", end, revision=revision,
                                                 page=page, keys_only=keys_only)
                    rows.extend(rest)
                out[i] = rows
        return out

    def prefix_key_revisions(self, prefixes: Sequence[str], *, revision: int, page: int,
                             max_ops: int, max_request_bytes: int) -> list[tuple[str, int]]:
        """Read bounded keys-only pages from one partition at a fixed revision."""
        if min(revision, page, max_ops, max_request_bytes) < 1:
            raise ValueError("positive revision and read limits required")
        pending = [(prefix, prefix_end(prefix.encode())) for prefix in prefixes]
        found = []
        while pending:
            group = pending[:max_ops]
            requests = [{"request_range": {"key": _b64(start), "range_end": _b64(end),
                         "revision": str(revision), "limit": str(page), "keys_only": True}}
                        for start, end in group]
            body = {"compare": [], "success": requests}
            # The gateway JSON bounds the size of these base64 key-only protobuf requests.
            # On a tight byte budget use the original individual range, then try the rest.
            if len(group) == 1 or len(json.dumps(body).encode()) > max_request_bytes:
                start, end = pending.pop(0)
                rows, _, more, _ = self.range(start, end, revision=revision, keys_only=True, limit=page)
                pages = [(rows, more, end)]
            else:
                reply = self._post("/v3/kv/txn", body, mutating=False)
                del pending[:len(group)]
                pages = []
                responses = reply.get("responses", ())
                if len(responses) != len(group):
                    raise StoreError("incomplete batch of historical prefix ranges")
                for (_, end), response in zip(group, responses):
                    rr = response["response_range"]
                    pages.append(([_row(kv) for kv in rr.get("kvs", [])], rr.get("more", False), end))
            for rows, more, end in pages:
                found.extend((r.key, r.mod_revision) for r in rows)
                if more:
                    if not rows:
                        raise StoreError("empty page in an unfinished prefix range")
                    pending.append((rows[-1].key + "\x00", end))
        return found

    def revision(self) -> int:
        _, rev, _, _ = self.range("\x00", count_only=True)
        return rev

    def txn(self, compares: Sequence[Cmp], success: Sequence[Op], failure: Sequence[Op] = ()) -> TxnResult:
        body = {"compare": [c.to_json() for c in compares], "success": [o.to_json() for o in success],
                "failure": [o.to_json() for o in failure]}
        mutating = any(not isinstance(o, Get) for o in list(success) + list(failure))
        r = self._post("/v3/kv/txn", body, mutating=mutating)
        return TxnResult(bool(r.get("succeeded", False)), int(r["header"]["revision"]), r.get("responses", []))

    # -- leases ------------------------------------------------------------
    def lease_grant(self, ttl_s: int) -> tuple[int, int]:
        """Grant a lease. A lost reply leaves an orphan lease that simply expires (never reused)."""
        r = self._post("/v3/lease/grant", {"TTL": str(int(ttl_s))}, mutating=True)
        if r.get("error"):
            raise StoreError(f"lease grant: {r['error']}")
        return int(r["ID"]), int(r["TTL"])

    def lease_keepalive_once(self, lease_id: int) -> int:
        """One KeepAlive. Returns the new TTL in seconds, 0 if the lease no longer exists.

        KeepAlive is never a compare (A0-25); callers gate it on committed state.
        """
        r = self._post("/v3/lease/keepalive", {"ID": str(lease_id)}, mutating=True)
        res = r.get("result", r)
        return int(res.get("TTL", 0) or 0)

    def lease_revoke(self, lease_id: int) -> None:
        try:
            self._post("/v3/lease/revoke", {"ID": str(lease_id)}, mutating=True)
        except StoreError as exc:
            if exc.code != 5:   # NOT_FOUND: already gone
                raise

    def lease_ttl(self, lease_id: int) -> int:
        r = self._post("/v3/lease/timetolive", {"ID": str(lease_id)}, mutating=False)
        return int(r.get("TTL", -1))

    # -- watch -------------------------------------------------------------
    def watch(self, prefix: str, start_revision: int, *, prev_kv: bool = False,
              endpoint: str | None = None) -> "Watch":
        """A watch stream. With ``endpoint`` named: that endpoint alone, as ever.

        Without: the stream is opened on the endpoint this store's last watch was opened on (the first of
        the list until one had to move); an endpoint that refuses the connection, or accepts it and gives
        no first frame within ``timeout`` (a dead peer that looks alive), is passed over for the next of
        the list, before anything is given to the caller. While the first endpoint answers nothing differs
        from a watch on the first endpoint. A stream that ends later ends as ever (``error`` set): the
        caller opens the watch again from the revision after the last one it was given, and that opening
        finds a live endpoint the same way. The watch does not go back to an earlier endpoint by itself.
        """
        if endpoint is not None:
            if endpoint not in self.endpoints or endpoint in self._quarantined:
                raise StoreUnavailable('watch endpoint outside pinned cluster hints')
            return Watch(self, prefix, start_revision, prev_kv=prev_kv, endpoint=endpoint)
        with self._lock:
            usable = [e for e in self.endpoints if e not in self._quarantined]
            last = getattr(self, "_watch_endpoint", None)
        if not usable:
            raise StoreUnavailable('watch endpoint outside pinned cluster hints')
        at = usable.index(last) if last in usable else 0
        order = usable[at:] + usable[:at]
        return Watch(self, prefix, start_revision, prev_kv=prev_kv, endpoint=order[0], candidates=order)

    def _watch_opened(self, endpoint: str, prefix: str, passed_over: Sequence[str]) -> None:
        """A watch's first frame arrived from ``endpoint``: the next watch starts there."""
        with self._lock:
            moved = getattr(self, "_watch_endpoint", None) not in (None, endpoint) or bool(passed_over)
            self._watch_endpoint = endpoint
            if moved:
                self.stats["watch_moved"] = self.stats.get("watch_moved", 0) + 1
        if moved:
            log.warning("control store watch %s opened on %s; did not open on: %s", prefix, endpoint,
                        "; ".join(passed_over) or "(the endpoint of the watch before it)")

    # -- cluster membership ---------------------------------------------------
    def member_list(self, *, linearizable: bool = True, deadline: float | None = None) -> list[Member]:
        r = self._post("/v3/cluster/member/list", {"linearizable": linearizable}, mutating=False,
                       timeout=self.member_api_timeout, deadline=deadline)
        out = []
        for m in r.get("members", []):
            out.append(Member(id=int(m["ID"]), name=m.get("name", ""), peer_urls=list(m.get("peerURLs", [])),
                              client_urls=list(m.get("clientURLs", [])), is_learner=bool(m.get("isLearner", False))))
        return out

    def member_add(self, peer_urls: Sequence[str], *, is_learner: bool = True,
                   deadline: float | None = None) -> Member:
        """No readback here: callers read the authoritative list separately (A7-10)."""
        r = self._post("/v3/cluster/member/add", {"peerURLs": list(peer_urls), "isLearner": is_learner},
                       mutating=True, timeout=self.member_api_timeout, deadline=deadline)
        m = r["member"]
        return Member(int(m["ID"]), m.get("name", ""), list(m.get("peerURLs", [])), list(m.get("clientURLs", [])),
                      bool(m.get("isLearner", False)))

    def member_promote(self, member_id: int, *, deadline: float | None = None) -> None:
        self._post("/v3/cluster/member/promote", {"ID": str(member_id)}, mutating=True,
                   timeout=self.member_api_timeout, deadline=deadline)

    def member_remove(self, member_id: int, *, deadline: float | None = None) -> None:
        self._post("/v3/cluster/member/remove", {"ID": str(member_id)}, mutating=True,
                   timeout=self.member_api_timeout, deadline=deadline)

    def status(self, endpoint: str) -> dict:
        return self._post("/v3/maintenance/status", {}, mutating=False, endpoints=[endpoint])

    def close(self) -> None:
        for conn in self._conns().values():
            conn.close()
        self._conns().clear()
        pool = self._grpc_pool
        if pool is not None:
            pool.close_all()


def follow_members_if_sealed(store, run_object, *, interval_s: float = 10.0):
    """Start ``store``'s member follower only when the run seals
    ``relay_tier_policy.follow_store_members`` (absent: nothing is started and the store keeps
    the endpoint list it was given, as before). Returns the follower thread or None."""
    if store is not None and isinstance(run_object, dict) and "rotation" in (run_object.get("validator_quorum") or {}):
        # sealed validator rotation: this process also follows the signed validator set (same call sites)
        from mesh.control import validator_set as _vs
        _vs.follow_if_sealed(store, run_object)
    policy = run_object.get("relay_tier_policy") if isinstance(run_object, dict) else None
    if store is None or not isinstance(policy, dict) or policy.get("follow_store_members") is not True:
        return None
    store.follow_members()
    return store.start_member_follower(threading.Event(), interval_s=interval_s)


class Watch:
    """Revision-batched watch stream over the JSON gateway (one HTTP stream).

    Iterating yields ``WatchBatch`` per revision. Raises ``Compacted`` when the start
    revision was compacted; the caller then re-snapshots (A7-03). A broken stream ends
    the iterator with ``self.error`` set; the caller treats the cache as unready.

    ``candidates`` (given by ``EtcdControlStore.watch`` when the caller named no endpoint): the endpoints to
    try in order. One that does not give a first frame is passed over; ``endpoint`` is then the one the
    stream is on. Once a frame has arrived the stream is on that endpoint until it ends.
    """

    def __init__(self, store: EtcdControlStore, prefix: str, start_revision: int, *, prev_kv: bool, endpoint: str,
                 candidates: Sequence[str] | None = None):
        self.store = store
        self.prefix = prefix
        self.start_revision = start_revision
        self.prev_kv = prev_kv
        self.endpoint = endpoint
        self.candidates = list(candidates) if candidates else [endpoint]
        self.error: BaseException | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._closed = False
        self._sock = None
        self._grpc_stop = threading.Event()
        self._grpc_call = None

    def close(self) -> None:
        self._closed = True
        self._grpc_stop.set()
        if self._grpc_call is not None:
            try:
                self._grpc_call.cancel()
            except Exception:
                pass
        self._close_stream()

    def _close_stream(self) -> None:
        if self._conn is not None:
            try:
                if self._sock is not None:
                    self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._conn.close()

    def _iter_grpc(self, req: dict) -> Iterator[WatchBatch]:
        import grpc

        pool = self.store._get_grpc_pool()
        passed_over: list[str] = []
        try:
            for attempt, endpoint in enumerate(self.candidates):
                if self._closed:
                    break
                self.endpoint = endpoint
                frames = 0
                try:
                    self.store._verified.discard(self.endpoint)
                    self._grpc_stop.clear()
                    call_obj, resp_iter = pool.watch_stream(endpoint, req, stop_event=self._grpc_stop)
                    self._grpc_call = call_obj
                    for res in resp_iter:
                        if self._closed:
                            break
                        if not self.store._accept_cluster(self.endpoint, self.store._cluster_of(res)):
                            raise StoreUnavailable('watch reply from a foreign or unidentified cluster')
                        frames += 1
                        if frames == 1 and len(self.candidates) > 1:
                            self.store._watch_opened(self.endpoint, self.prefix, passed_over)
                        if int(res.get("compact_revision", 0) or 0):
                            raise Compacted(int(res["compact_revision"]))
                        if res.get("canceled"):
                            raise StoreError(f"watch canceled: {res.get('cancel_reason', '')}")
                        events = res.get("events") or []
                        if not events:
                            continue
                        by_rev: dict[int, list[WatchEvent]] = {}
                        for ev in events:
                            row = _row(ev["kv"])
                            prev = _row(ev["prev_kv"]) if ev.get("prev_kv") else None
                            by_rev.setdefault(row.mod_revision, []).append(
                                WatchEvent(ev.get("type", "PUT"), row, prev))
                        for rev in sorted(by_rev):
                            yield WatchBatch(rev, by_rev[rev])
                except (Compacted, StoreError):
                    raise
                except grpc.RpcError as exc:
                    pool.drop(endpoint)
                    if not self._closed:
                        code_obj = exc.code()
                        code_num = int(code_obj.value[0]) if hasattr(code_obj, "value") and isinstance(code_obj.value, tuple) else None
                        detail = exc.details() or str(exc)
                        if code_num in _DEFINITE_CODES:
                            raise StoreError(f"/v3/watch: {detail}", code_num) from None
                        if frames == 0 and attempt + 1 < len(self.candidates):
                            passed_over.append(endpoint)
                            continue
                        self.error = StoreUnavailable(f"gRPC watch {code_obj}: {detail}")
                except Exception as exc:
                    if not self._closed:
                        if frames == 0 and attempt + 1 < len(self.candidates):
                            passed_over.append(endpoint)
                            continue
                        self.error = exc
                finally:
                    self._grpc_stop.set()
                    if self._grpc_call is not None:
                        try:
                            self._grpc_call.cancel()
                        except Exception:
                            pass
                        self._grpc_call = None
                break
        except BaseException as exc:
            self.error = exc
            raise

    def __iter__(self) -> Iterator[WatchBatch]:
        req = {"create_request": {"key": _b64(self.prefix), "range_end": _b64(prefix_end(self.prefix.encode())),
                                  "start_revision": str(self.start_revision), "prev_kv": self.prev_kv,
                                  "progress_notify": True}}
        if self.store._use_grpc:
            yield from self._iter_grpc(req)
            return
        passed_over: list[str] = []
        try:
            for attempt, endpoint in enumerate(self.candidates):
                if self._closed:
                    break
                self.endpoint = endpoint
                url = urlsplit(self.endpoint)
                frames = 0
                watchdog = None
                try:
                    if url.scheme == 'https':
                        self._conn = http.client.HTTPSConnection(
                            url.hostname, url.port, timeout=self.store.timeout, context=self.store._ssl_context
                        )
                    else:
                        self._conn = http.client.HTTPConnection(url.hostname, url.port, timeout=self.store.timeout)
                    # Refresh identity for this connection, independently of all prior
                    # streams and KV requests. Each frame must also identify itself.
                    self.store._verified.discard(self.endpoint)
                    self._conn.connect()
                    self._sock = self._conn.sock
                    def expire(sock=self._sock):
                        try:
                            if sock is not None:
                                sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    watchdog = self.store._deadline_timer(self.store.timeout, expire)
                    watchdog.daemon = True
                    watchdog.start()
                    self._conn.request("POST", url.path.rstrip("/") + "/v3/watch", json.dumps(req).encode(),
                                       {"Content-Type": "application/json"})
                    resp = self._conn.getresponse()
                    if resp.status == 400 and b"CommonName of client" in resp.read():
                        self._close_stream()
                        self.store._use_grpc = True
                        yield from self._iter_grpc(req)
                        return
                    if resp.status != 200:
                        raise StoreError('watch HTTP status '+str(resp.status))
                    decoder = json.JSONDecoder()
                    utf8 = codecs.getincrementaldecoder('utf-8')()
                    buf = ""
                    while not self._closed:
                        # Read at most one byte beyond the cap to distinguish a full
                        # bounded frame from an oversized one, including split UTF-8.
                        # A 1 MiB head_delivery txn base64-encodes to ~1.4 MiB in etcd JSON.
                        remaining = WATCH_FRAME_MAX_BYTES - len(buf.encode()) - len(utf8.getstate()[0])
                        chunk = resp.read1(min(65536, remaining+1)) if hasattr(resp, "read1") else resp.read(1)
                        if not chunk:
                            if not self._closed:
                                raise _WatchStreamEnded('watch stream ended before cancellation')
                            break
                        buf += utf8.decode(chunk)
                        if len(buf.encode()) + len(utf8.getstate()[0]) > WATCH_FRAME_MAX_BYTES:
                            raise StoreError('watch frame exceeds 4 MiB')
                        while True:
                            buf = buf.lstrip()
                            if not buf:
                                break
                            try:
                                obj, end = decoder.raw_decode(buf)
                            except ValueError:
                                break
                            buf = buf[end:]
                            if not isinstance(obj, dict) or not isinstance(obj.get('result', obj), dict):
                                self.store._accept_cluster(self.endpoint, None)
                                raise StoreError('watch frame must be a result map')
                            res = obj.get("result", obj)
                            if not self.store._accept_cluster(self.endpoint, self.store._cluster_of(res)):
                                raise StoreUnavailable('watch reply from a foreign or unidentified cluster')
                            frames += 1
                            if frames == 1 and len(self.candidates) > 1:
                                self.store._watch_opened(self.endpoint, self.prefix, passed_over)
                            watchdog.cancel()
                            watchdog = self.store._deadline_timer(self.store.timeout, expire)
                            watchdog.daemon = True
                            watchdog.start()
                            if "error" in obj:
                                raise StoreError(str(obj["error"]))
                            if int(res.get("compact_revision", 0) or 0):
                                raise Compacted(int(res["compact_revision"]))
                            if res.get("canceled"):
                                raise StoreError(f"watch canceled: {res.get('cancel_reason', '')}")
                            events = res.get("events") or []
                            if not events:
                                continue
                            by_rev: dict[int, list[WatchEvent]] = {}
                            for ev in events:
                                row = _row(ev["kv"])
                                prev = _row(ev["prev_kv"]) if ev.get("prev_kv") else None
                                by_rev.setdefault(row.mod_revision, []).append(
                                    WatchEvent(ev.get("type", "PUT"), row, prev))
                            for rev in sorted(by_rev):
                                # Idle/partial-frame deadlines bound network reads,
                                # without charging time spent in the watch consumer.
                                watchdog.cancel()
                                yield WatchBatch(rev, by_rev[rev])
                                watchdog = self.store._deadline_timer(self.store.timeout, expire)
                                watchdog.daemon = True
                                watchdog.start()
                except (Compacted, StoreError):
                    raise
                except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, KeyError) as exc:
                    # AttributeError: http.client after a concurrent close() of the connection.
                    if not self._closed:
                        if frames == 0 and attempt + 1 < len(self.candidates):
                            # This endpoint gave no frame at all (connection refused, or accepted and silent for
                            # the whole bound): nothing was given to the caller, the next endpoint is asked.
                            passed_over.append(f"{self.endpoint} ({type(exc).__name__}: {exc})")
                            continue
                        self.error = (StoreUnavailable(str(exc)) if isinstance(exc, _WatchStreamEnded) else exc)
                finally:
                    if watchdog is not None:
                        watchdog.cancel()
                    self._close_stream()
                break
        finally:
            self._closed = True


class _WatchStreamEnded(OSError):
    """The server ended the stream (reported to the caller as ``StoreUnavailable``, as ever)."""


def now_ms() -> int:
    return int(time.time() * 1000)
