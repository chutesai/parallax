"""Distributed validator admission service for dynamic open admission (M3).

Architecture:
- Each validator runs an independent ``ValidatorSignerHTTPServer`` process holding
  ONLY its own 32-byte Ed25519 seed (never any other validator's key).
- Every admission request MUST be signed by the joiner's Ed25519 key (proof of
  possession verified via ``mesh.control.open_admission.verify_admission_request``).
- Both the validator signers and the stateless quorum coordinator enforce per-source
  rate limits, allow/deny lists, revocation, sealed ``max_nodes``, and sealed
  ``class_limits``.
- ``DistributedAdmissionCoordinator`` holds ZERO validator private keys. It fans out
  signing requests to all validator endpoints in parallel, assembles canonical CBOR
  quorum envelopes once ``>= quorum_threshold`` valid distinct validator signatures
  arrive (e.g. 2 of 3 succeeds with 1 validator down; 1 of 3 fails closed), and
  publishes the record, capability pages, and tamper-evident hash-chained log entry
  + signed log head to the control store.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.server
import json
import logging
import os
import queue
import selectors
import socket
import socketserver
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.control import capability_pages as CP, open_admission as OA, schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


from mesh.runtime import said_hooks as _said_hooks
logger = logging.getLogger(__name__)


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


def _attest_service():
    from mesh.control import attestation_service
    return attestation_service


def _require_majority_quorum(vmap: Mapping[str, Any], threshold: int) -> None:
    """The signed log is only safe when any two signing quorums share a signer.

    With a threshold of half the validators or fewer, two disjoint groups could each sign a
    different head at one sequence. The signer and the coordinator refuse to run in that case.
    """
    _require(
        2 * int(threshold) > len(vmap),
        D.REFUSED_POLICY,
        f"admission log needs a majority quorum: threshold {threshold} of {len(vmap)} validators "
        "lets two disjoint groups sign different heads at one sequence",
    )


class TokenBucketRateLimiter:
    """Thread-safe per-key token bucket rate limiter."""

    def __init__(self, *, rate_per_s: float = 5.0, burst: int = 10, max_buckets: int = 4096) -> None:
        self.rate_per_s = max(0.01, float(rate_per_s))
        self.burst = max(1, int(burst))
        self.max_buckets = max(64, int(max_buckets))
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self.max_buckets:
                oldest = min(self._buckets.items(), key=lambda kv: kv[1][1])[0]
                del self._buckets[oldest]
            tokens, last = self._buckets.get(key, (float(self.burst), t))
            tokens = min(float(self.burst), tokens + max(0.0, t - last) * self.rate_per_s)
            if tokens < 1.0:
                self._buckets[key] = (tokens, t)
                return False
            self._buckets[key] = (tokens - 1.0, t)
            return True


class _NonceReplayCache:
    """Thread-safe bounded anti-replay cache keyed by opaque tuple with TTL expiry."""

    def __init__(self, *, ttl_ms: int = OA.REQUEST_MAX_AGE_MS + OA.REQUEST_MAX_FUTURE_MS + 60_000, max_entries: int = 65_536) -> None:
        self.ttl_ms = max(1_000, int(ttl_ms))
        self.max_entries = max(128, int(max_entries))
        self._lock = threading.Lock()
        self._seen: dict[Any, int] = {}

    def check_and_record(self, key: Any, now_ms: int) -> bool:
        """Return True and record key if unseen (or expired); return False on replay."""
        exp = int(now_ms) + self.ttl_ms
        with self._lock:
            prev_exp = self._seen.get(key)
            if prev_exp is not None and prev_exp > now_ms:
                return False
            if len(self._seen) >= self.max_entries:
                expired = [k for k, v in self._seen.items() if v <= now_ms]
                for k in expired:
                    del self._seen[k]
                if len(self._seen) >= self.max_entries:
                    oldest = min(self._seen.items(), key=lambda kv: kv[1])[0]
                    del self._seen[oldest]
            self._seen[key] = exp
            return True


class _PriorityLock:
    """Mutex where urgent callers (revocations) always preempt normal callers (admissions)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._held = False
        self._urgent_waiters = 0

    def acquire(self, *, urgent: bool = False) -> None:
        with self._cond:
            if urgent:
                self._urgent_waiters += 1
                try:
                    while self._held:
                        self._cond.wait()
                    self._held = True
                finally:
                    self._urgent_waiters -= 1
            else:
                while self._held or self._urgent_waiters > 0:
                    self._cond.wait()
                self._held = True

    def release(self) -> None:
        with self._cond:
            self._held = False
            self._cond.notify_all()

    class _Guard:
        def __init__(self, lock: "_PriorityLock", urgent: bool) -> None:
            self._lock = lock
            self._urgent = urgent

        def __enter__(self) -> None:
            self._lock.acquire(urgent=self._urgent)

        def __exit__(self, *args: Any) -> None:
            self._lock.release()

    def hold(self, *, urgent: bool = False) -> "_PriorityLock._Guard":
        return self._Guard(self, urgent=urgent)


class _IndexedCapacityTracker:
    """O(1) capacity tracker counting live sessions + bounded pending-join holds with automatic reclaim on lapse (M1/M2)."""

    def __init__(
        self,
        *,
        store: Any,
        run_object: Mapping[str, Any],
        partition: Any,
        pending_join_ttl_ms: int = 60_000,
        live_refresh_interval_s: float = 2.0,
    ) -> None:
        self.store = store
        self.ro = dict(run_object)
        self.partition = partition
        self.pending_join_ttl_ms = max(1_000, int(pending_join_ttl_ms))
        self.live_refresh_interval_s = max(0.0, float(live_refresh_interval_s))
        self._lock = threading.Lock()
        self._pending_holds: dict[str, tuple[str, int]] = {}
        self._live_sessions: dict[str, str] = {}
        self._live_tier_sessions: dict[str, str] = {}
        self._last_live_refresh: float = 0.0
        self._live_scanned_once: bool = False

    def _refresh_live_sessions_locked(self) -> None:
        if self.store is None:
            return
        now_mono = time.monotonic()
        if self._live_scanned_once and (now_mono - self._last_live_refresh) < self.live_refresh_interval_s:
            return
        from mesh.control import members as _M
        try:
            rows, _rev = OA.store_prefix(self.store, self.partition.key("part/"))
        except Exception:
            return
        live: dict[str, str] = {}
        for row in rows:
            try:
                pdoc = _M.PARTICIPANT_RECORD.decode(row.value)
            except Exception:
                continue
            if pdoc.get("status") == "live":
                live[str(pdoc["participant_id"])] = str(pdoc.get("capacity_class", ""))
        # Learners that entered through the two-tier learner entry have no part/ row at all: their
        # live session is one learner-session row at a relay, removed on departure or lapse.
        tier: dict[str, str] = {}
        try:
            tier_pids = [t[0] for t in OA.live_tier_sessions(self.store, self.partition)]
            if tier_pids:
                classes = OA._CLASS_OF.lookup(self.store, self.ro, self.partition, tier_pids)
                tier = {pid: classes.get(pid, "") for pid in tier_pids}
        except Exception:
            return
        self._live_tier_sessions = tier
        self._live_sessions = live
        self._last_live_refresh = now_mono
        self._live_scanned_once = True

    def check_capacity(
        self,
        *,
        participant_id: str,
        capacity_class: str,
        now_ms: int,
        log_state: Mapping[str, Mapping[str, Any]] | None = None,
        released_pids: set[str] | frozenset[str] = frozenset(),
        extra_active: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        max_nodes = OA.effective_max_nodes(self.ro)
        oa_cfg = self.ro.get("open_admission") or {}
        class_limits = oa_cfg.get("class_limits")
        with self._lock:
            self._refresh_live_sessions_locked()
            revoked_pids = {
                pid for pid, st in (log_state or {}).items()
                if bytes(st.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST
            }
            for pid in [p for p, (_c, exp) in self._pending_holds.items() if exp <= now_ms or p in revoked_pids or p in released_pids]:
                del self._pending_holds[pid]
            active: dict[str, str] = {}
            # A live relay session keeps its place until the relay removes its row; a release
            # request signed by the participant does not free it (a learner could otherwise
            # release its place and keep training).
            for pid, cls in self._live_tier_sessions.items():
                active[pid] = cls
            for pid, cls in self._live_sessions.items():
                if pid not in revoked_pids and pid not in released_pids:
                    active.setdefault(pid, cls)
            for pid, (cls, exp) in self._pending_holds.items():
                if exp > now_ms and pid not in revoked_pids and pid not in released_pids:
                    active.setdefault(pid, cls)
            if extra_active:
                for pid, cls in extra_active.items():
                    if pid not in revoked_pids and pid not in released_pids:
                        active.setdefault(pid, cls)

            total_active = len(active)
            if participant_id not in active:
                _require(
                    total_active < max_nodes,
                    D.REFUSED_CAPACITY,
                    f"fleet max_nodes capacity reached ({total_active}/{max_nodes})",
                )
            if isinstance(class_limits, Mapping):
                cls_limit = int(class_limits.get(capacity_class, 0))
                cls_count = sum(1 for p, c in active.items() if c == capacity_class and p != participant_id)
                _require(
                    cls_count < cls_limit,
                    D.REFUSED_CAPACITY,
                    f"class limit reached for {capacity_class!r} ({cls_count}/{cls_limit})",
                )
            return {"active_nodes": total_active, "max_nodes": max_nodes}

    def record_admit(self, participant_id: str, capacity_class: str, *, now_ms: int) -> None:
        with self._lock:
            self._pending_holds[str(participant_id)] = (str(capacity_class), int(now_ms) + self.pending_join_ttl_ms)

    def holds_slot(self, participant_id: str) -> bool:
        with self._lock:
            pid = str(participant_id)
            return pid in self._pending_holds or pid in self._live_sessions or pid in self._live_tier_sessions

    def release_slot(self, participant_id: str) -> None:
        with self._lock:
            self._pending_holds.pop(str(participant_id), None)
            self._live_sessions.pop(str(participant_id), None)

    def active_count(self, *, now_ms: int) -> int:
        with self._lock:
            expired = [p for p, (_c, exp) in self._pending_holds.items() if exp <= now_ms]
            for p in expired:
                self._pending_holds.pop(p, None)
            return len(set(self._live_sessions) | set(self._live_tier_sessions) | set(self._pending_holds))


class _BoundedIdSet:
    """A set of ids with a fixed capacity: the oldest id leaves when a new one would exceed it.
    Safe to use from several threads without another lock."""

    def __init__(self, capacity: int) -> None:
        self._capacity = max(1, int(capacity))
        self._ids: dict[str, None] = {}
        self._lock = threading.Lock()

    def add(self, pid: str) -> None:
        with self._lock:
            self._ids.pop(pid, None)
            self._ids[pid] = None
            while len(self._ids) > self._capacity:
                self._ids.pop(next(iter(self._ids)))

    def discard(self, pid: str) -> None:
        with self._lock:
            self._ids.pop(pid, None)

    def __contains__(self, pid: object) -> bool:
        return pid in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    def __iter__(self):
        with self._lock:
            return iter(list(self._ids))


def admission_server_tls_context(
    *, ca_path: Path | str, cert_path: Path | str, key_path: Path | str, role: str,
    require_client_cert: bool, run_object: Mapping[str, Any] | None = None, what: str = "admission",
) -> ssl.SSLContext:
    """TLS for an admission listener: a leaf of the run CA with the listener's role; with
    ``require_client_cert`` the handshake itself refuses a caller without a run CA certificate."""
    from mesh.runtime.backbone import pq_kex, tls as btls

    for label, path in (("CA", ca_path), ("certificate", cert_path), ("key", key_path)):
        if not path or not Path(path).is_file():
            raise RuntimeError(f"REFUSED_TLS_CONFIG: {what}: unreadable TLS {label} file {str(path)!r}")
    ca_pem = Path(ca_path).read_bytes()
    btls.verify_ca_pin(ca_pem, btls.get_sealed_run_ca_sha256(run_object))
    cert_pem = Path(cert_path).read_bytes()
    try:
        rg = btls.get_sealed_run_genesis_id(run_object)
        if rg is not None:
            btls.verify_cert_run_binding(cert_pem, expected_run_genesis_id=rg, ca_cert_pem=ca_pem)
    except ValueError as exc:
        raise RuntimeError(f"REFUSED_TLS_CONFIG: {what}: own certificate refused: {exc}") from None
    own_role = btls.cert_role(cert_pem)
    if own_role != role:
        raise RuntimeError(f"REFUSED_TLS_CONFIG: {what}: own certificate role {own_role!r} is not {role!r}")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    if require_client_cert:
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cadata=ca_pem.decode("utf-8"))
    return pq_kex.apply_to_context(ctx, what=what)


def admission_client_tls_context(
    *, ca_path: Path | str, cert_path: Path | str | None = None, key_path: Path | str | None = None,
    run_object: Mapping[str, Any] | None = None, what: str = "admission client",
) -> ssl.SSLContext:
    """TLS for a caller of an admission listener: only the run CA (pinned by the sealed digest) is
    trusted, the name is checked, and the caller's own certificate is presented when given."""
    from mesh.runtime.backbone import pq_kex, tls as btls

    if not ca_path or not Path(ca_path).is_file():
        raise RuntimeError(f"REFUSED_TLS_CONFIG: {what}: unreadable TLS CA file {str(ca_path)!r}")
    ca_pem = Path(ca_path).read_bytes()
    btls.verify_ca_pin(ca_pem, btls.get_sealed_run_ca_sha256(run_object))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cadata=ca_pem.decode("utf-8"))
    if cert_path or key_path:
        if not cert_path or not key_path or not Path(cert_path).is_file() or not Path(key_path).is_file():
            raise RuntimeError(f"REFUSED_TLS_CONFIG: {what}: partial client credentials ({str(cert_path)!r}, {str(key_path)!r})")
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return pq_kex.apply_to_context(ctx, what=what)


class _SignerTLS:
    """What a caller of the validator signers needs: the client context and the checks of the
    signer's certificate (run binding, role, and its name against the validator that answered)."""

    def __init__(self, ctx: ssl.SSLContext, ca_pem: bytes, run_genesis_id: bytes | None) -> None:
        self.ctx, self.ca_pem, self.run_genesis_id = ctx, ca_pem, run_genesis_id

    @classmethod
    def build(cls, *, ca_path: Path | str, cert_path: Path | str | None, key_path: Path | str | None,
              run_object: Mapping[str, Any] | None) -> "_SignerTLS":
        from mesh.runtime.backbone import tls as btls

        ctx = admission_client_tls_context(ca_path=ca_path, cert_path=cert_path, key_path=key_path,
                                           run_object=run_object, what="validator signer client")
        return cls(ctx, Path(ca_path).read_bytes(), btls.get_sealed_run_genesis_id(run_object))

    def connect(self, host: str, port: int, timeout: float) -> Any:
        import http.client
        from mesh.runtime.backbone import tls as btls

        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=self.ctx)
        conn.connect()
        try:
            der = conn.sock.getpeercert(binary_form=True)
            pem = ssl.DER_cert_to_PEM_cert(der).encode("ascii")
            if self.run_genesis_id is not None:
                btls.verify_cert_run_binding(pem, expected_run_genesis_id=self.run_genesis_id, ca_cert_pem=self.ca_pem)
            role = btls.cert_role(pem)
            if role != btls.ROLE_ADMISSION_SIGNER:
                raise ValueError(f"certificate role {role!r} is not {btls.ROLE_ADMISSION_SIGNER!r}")
            from cryptography import x509 as _x509
            from cryptography.x509.oid import NameOID as _NameOID
            cns = _x509.load_pem_x509_certificate(pem).subject.get_attributes_for_oid(_NameOID.COMMON_NAME)
            conn.mesh_peer_cn = str(cns[0].value) if cns else ""  # type: ignore[attr-defined]
        except Exception as exc:
            conn.close()
            raise ConnectionError(f"REFUSED_TLS_PEER: validator signer {host}:{port}: {exc}") from None
        return conn

    @staticmethod
    def name_mismatch(conn: Any, validator_id: str) -> str:
        """'' when the signer's certificate was issued for the validator that signed the answer."""
        cn = getattr(conn, "mesh_peer_cn", None)
        if cn is None or cn == signer_cert_name(validator_id):
            return ""
        return f"REFUSED_TLS_PEER: signer certificate {cn!r} does not belong to validator {validator_id!r}"


def signer_cert_name(validator_id: str) -> str:
    return f"admission-signer-{validator_id}"


def signer_listener_tls(
    run_object: Mapping[str, Any] | None, *, ca_path: Any, cert_path: Any, key_path: Any, where: str,
) -> dict[str, Any] | None:
    """The ``enable_tls`` arguments of a validator signer listener, or None for plain HTTP.

    A run that seals ``tls_required`` gets no plain HTTP listener: without the three files this
    raises by name. With ``mtls_control`` in force the listener demands a run CA client certificate
    and accepts the admission coordinator's role only."""
    from mesh.runtime.backbone import tls as btls

    given = [p for p in (ca_path, cert_path, key_path) if p]
    if btls.is_sealed_tls_required(run_object) and len(given) != 3:
        raise RuntimeError(
            f"REFUSED_TLS_REQUIRED: {where}: the sealed RunObject requires TLS on this listener; the run CA "
            "and the listener's certificate and key are required (plaintext HTTP is refused)"
        )
    if not given:
        return None
    if len(given) != 3:
        raise RuntimeError(f"REFUSED_TLS_CONFIG: {where}: the run CA, the certificate and the key go together")
    mtls = btls.is_mtls_control_enforced(run_object)
    return {
        "context": admission_server_tls_context(
            ca_path=ca_path, cert_path=cert_path, key_path=key_path, role=btls.ROLE_ADMISSION_SIGNER,
            require_client_cert=mtls, run_object=run_object, what="validator signer"),
        "client_roles": ((btls.ROLE_ADMISSION_COORDINATOR,) if mtls else None),
        "ca_pem": Path(ca_path).read_bytes(), "run_genesis_id": btls.get_sealed_run_genesis_id(run_object),
        "what": "validator signer",
    }


def _signer_connection(url_scheme: str, host: str, port: int, timeout: float, signer_tls: "_SignerTLS | None") -> Any:
    """A connected HTTP(S) connection to a validator signer. ``http``: as before."""
    import http.client

    if url_scheme == "https":
        if signer_tls is None:
            raise ConnectionError("REFUSED_TLS_CONFIG: an https validator signer URL needs the run CA (--tls-ca)")
        return signer_tls.connect(host, port, timeout)
    from mesh.runtime.backbone import tls as btls
    if btls.is_sealed_tls_required():
        raise ConnectionError(f"REFUSED_TLS_REQUIRED: sealed RunObject forbids plaintext validator signer {host}:{port}")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.connect()
    return conn


class _FrontConn:
    __slots__ = ("sock", "addr", "host", "buf", "deadline", "reading", "opened", "authed", "early", "hs")

    def __init__(self, sock: Any, addr: Any, buf: bytearray, deadline: float, reading: bool, opened: float,
                 authed: bool = False) -> None:
        self.sock, self.addr, self.buf, self.deadline, self.reading, self.opened = sock, addr, buf, deadline, reading, opened
        self.host = _peer_host(addr)
        self.authed = authed          # a request on this connection was authenticated by its handler
        self.early = False            # the request's class and limits were already checked at its headers
        self.hs = False               # a TLS handshake is still to be completed by the front thread


def _peer_host(addr: Any) -> str:
    host = addr[0] if isinstance(addr, tuple) and addr else addr
    return str(host)


class _RequestClass:
    """One class of requests: its own worker pool, the most requests waiting or running, and the most of
    those one address may hold. Counted by the front thread before a worker is used."""

    __slots__ = ("name", "pool", "limit", "per_addr", "max_body", "count", "by_addr", "served", "refused")

    def __init__(self, name: str, pool: Any, limit: int, per_addr: int, max_body: int) -> None:
        self.name, self.pool = name, pool
        self.limit, self.per_addr, self.max_body = max(1, int(limit)), max(1, int(per_addr)), int(max_body)
        self.count = 0
        self.by_addr: dict[str, int] = {}
        self.served = 0
        self.refused = 0


class _OneRequestReader:
    """The read side a request handler gets: the one request that already arrived in full, then end of
    input. A handler that comes back for another request line means the connection is to be kept."""

    def __init__(self, owner: "_BufferedRequest", data: bytes) -> None:
        import io
        self._owner = owner
        self._io = io.BytesIO(data)

    def readline(self, limit: int = -1) -> bytes:
        line = self._io.readline(limit)
        if not line:
            self._owner.wants_more = True
        return line

    def read(self, n: int = -1) -> bytes:
        return self._io.read(n)

    def flush(self) -> None:
        return

    def close(self) -> None:
        self._io.close()

    @property
    def closed(self) -> bool:
        return self._io.closed


class _BufferedRequest:
    """What a request handler is constructed with instead of the socket: writes go to the socket, reads
    come from memory, so a worker thread never waits for a client to send."""

    def __init__(self, sock: Any, data: bytes) -> None:
        self._sock = sock
        self._data = data
        self.wants_more = False
        self.authenticated = False       # set by a handler once it has verified the caller's signature

    def makefile(self, mode: str = "r", buffering: int | None = None, **kwargs: Any) -> Any:
        if "r" in mode:
            return _OneRequestReader(self, self._data)
        return self._sock.makefile(mode, buffering, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


class _BoundedThreadingHTTPServer(http.server.HTTPServer):
    """HTTP server whose worker threads only ever see COMPLETE requests.

    Before, a worker thread read the request from the socket, with no time limit: as many clients as
    there are workers, each sending a request that never ends (or nothing), stopped the service for
    everyone, a revocation included. Now one front thread reads every connection without blocking
    (``selectors``), bounded per connection in bytes and in time, and a request reaches a worker pool
    only when all of it has arrived.

    Nothing here is something a caller with no key can keep full for everyone else:

      classes       a request is classed by method and exact path (a path with a query string, or one
                    the service does not have, is answered 404 by the front thread: no worker). Each
                    class has its own pool, its own bound on requests waiting or running, and a bound
                    on how many of those ONE ADDRESS may hold; both are checked when the headers have
                    arrived, before the body is read, and again when a worker is taken. Revocation has
                    a class of its own on both servers.
      connections   at most max_front_conns being read or kept, at most max_front_conns_per_addr of
                    them from one address. An address at its bound loses ITS OWN oldest connection
                    (an idle kept one first) for a new one, never another address's. When the table
                    is full the victim is an idle kept connection (one that never carried an
                    authenticated request first), else the oldest unfinished connection of the
                    address that holds the most.
      bytes         request bytes held (being read, waiting for a worker, or in a worker) are counted
                    per address and in total; a connection that takes its address over
                    max_buffered_bytes_per_addr is refused, and over max_buffered_bytes the address
                    holding the most loses its largest.
      time          read_deadline_s for a whole request, idle_keepalive_s for a kept connection.
    """

    allow_reuse_address = True
    request_queue_size = 2048
    read_deadline_s = 5.0
    idle_keepalive_s = 120.0
    write_timeout_s = 10.0
    max_header_bytes = 16 * 1024
    max_body_bytes = 8 * 1024 * 1024
    max_front_conns = 1024
    max_front_conns_per_addr = 64
    max_buffered_bytes = 128 * 1024 * 1024
    max_buffered_bytes_per_addr = 32 * 1024 * 1024
    max_pending_accepts = 1024
    backlog_per_worker = 4
    # Descriptors the process needs besides the connections above: the listeners, the control store, the
    # calls to validators that a revocation or an admission makes, state files, the pools' own pipes.
    descriptor_reserve = 256

    def _fit_descriptor_limit(self) -> None:
        """The connection table must be full BEFORE the process is out of descriptors.

        Linux gives a process 1,024 descriptors unless told otherwise, which is exactly max_front_conns:
        callers with no key, from sixteen addresses at 64 connections each, then held every descriptor of
        the service. Nothing was evicted (the table was not full yet), accept failed, and a worker could
        not open a connection to a validator: an honest revocation already being read was answered
        "insufficient validator signatures: 0 < 2". The soft limit is raised to what the table, the accept
        queue and the reserve need; where the hard limit does not allow that, the table and the accept
        queue of THIS server are made to fit, so its own eviction rules act first."""
        want = int(self.max_front_conns) + int(self.max_pending_accepts) + int(self.descriptor_reserve)
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            unlimited = resource.RLIM_INFINITY
            if soft != unlimited and soft < want:
                for target in (want if hard == unlimited else min(want, hard),):
                    if target > soft:
                        try:
                            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                        except (ValueError, OSError):
                            pass
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        except (ImportError, ValueError, OSError):
            return
        if soft == unlimited or soft >= want:
            return
        room = max(16, int(soft) - min(int(self.descriptor_reserve), int(soft) // 2))
        self.max_front_conns = max(8, min(int(self.max_front_conns), room // 2))
        self.max_pending_accepts = max(8, min(int(self.max_pending_accepts), room - self.max_front_conns))
        self.max_front_conns_per_addr = max(1, min(int(self.max_front_conns_per_addr), self.max_front_conns // 2))

    # TLS (off unless ``enable_tls`` is called before serving): the front thread completes every
    # handshake without blocking, inside the same per-connection deadline as a request.
    _tls_context: ssl.SSLContext | None = None
    _tls_client_roles: frozenset | None = None
    _tls_ca_pem: bytes = b""
    _tls_run_genesis_id: bytes | None = None
    _tls_what: str = "admission"

    def enable_tls(self, context: ssl.SSLContext, *, client_roles: Sequence[str] | None = None,
                   ca_pem: bytes = b"", run_genesis_id: bytes | None = None, what: str = "admission") -> None:
        """Serve TLS on this listener. With ``client_roles`` the context must already require a client
        certificate; its role (and run binding) is then checked after the handshake."""
        if client_roles is not None and context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError("client_roles needs a context that requires client certificates")
        self._tls_context = context
        self._tls_client_roles = frozenset(client_roles) if client_roles is not None else None
        self._tls_ca_pem, self._tls_run_genesis_id, self._tls_what = bytes(ca_pem), run_genesis_id, str(what)
        self._front_stats.setdefault("tls_refused", 0)

    def get_request(self) -> tuple[Any, Any]:
        sock, addr = super().get_request()
        ctx = self._tls_context
        if ctx is not None:
            try:
                sock.setblocking(False)
                sock = ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
            except (OSError, ValueError):
                try:
                    sock.close()
                except OSError:
                    pass
                raise OSError("tls wrap failed") from None
        return sock, addr

    def _front_handshake(self, conn: _FrontConn) -> bool:
        """One non-blocking step of the TLS handshake. True when it is complete and the caller's
        certificate (where one is required) is of an allowed role."""
        try:
            conn.sock.do_handshake()
        except (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError, InterruptedError):
            return False
        except (OSError, ValueError):
            # plain HTTP on a TLS listener, no client certificate, or one the run CA did not issue
            self._front_stats["tls_refused"] += 1
            self._front_drop(conn)
            return False
        conn.hs = False
        roles = self._tls_client_roles
        if roles is not None:
            from mesh.runtime.backbone import tls as btls
            try:
                der = conn.sock.getpeercert(binary_form=True)
                btls.check_control_peer_cert(
                    ssl.DER_cert_to_PEM_cert(der).encode("ascii") if der else None,
                    allowed_roles=roles, ca_cert_pem=self._tls_ca_pem,
                    expected_run_genesis_id=self._tls_run_genesis_id, what=self._tls_what,
                )
            except Exception as exc:  # noqa: BLE001 - any failure to prove the role refuses the caller
                self._front_stats["tls_refused"] += 1
                self._front_reply(conn, 403, {"ok": False, "status": "REFUSED_MTLS_CONTROL", "error": str(exc)})
                return False
        return True

    def __init__(self, server_address: tuple[str, int], handler_cls: type, *, max_workers: int = 64) -> None:
        self._fit_descriptor_limit()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(8, int(max_workers)))
        self._conn_set_lock = threading.Lock()
        self._active_conns: set[Any] = set()
        self._closing = False
        workers = max(8, int(max_workers))
        self._classes: dict[str, _RequestClass] = {
            "default": _RequestClass("default", self._pool, self.backlog_per_worker * workers,
                                     max(8, self.backlog_per_worker * workers // 4), self.max_body_bytes),
        }
        self._class_lock = threading.Lock()
        self._front_stats = {"deadline_closed": 0, "evicted": 0, "refused_busy": 0, "bad_request": 0,
                             "refused_addr_busy": 0, "refused_bytes": 0, "refused_accept": 0, "not_found": 0}
        self._front_new: "queue.SimpleQueue[_FrontConn]" = queue.SimpleQueue()
        self._front_conns: dict[Any, _FrontConn] = {}
        self._front_idle: dict[Any, _FrontConn] = {}          # kept connections with no request, oldest first
        self._addr_conns: dict[str, int] = {}
        self._bytes_lock = threading.Lock()
        self._bytes_by_addr: dict[str, int] = {}
        self._bytes_total = 0
        self._front_sel = selectors.DefaultSelector()
        self._front_wake_r, self._front_wake_w = socket.socketpair()
        self._front_wake_r.setblocking(False)
        self._front_wake_w.setblocking(False)
        self._front_sel.register(self._front_wake_r, selectors.EVENT_READ, None)
        super().__init__(server_address, handler_cls)
        self._front_thread = threading.Thread(target=self._front_loop, name="http-front", daemon=True)
        self._front_thread.start()

    # ---- classification (overridden by the two services)

    def _request_class(self, method: str, path: str, headers: Sequence[bytes] = ()) -> str | None:
        """The class of a request, or None for a request this service does not have (answered 404 by the
        front thread). ``path`` is exactly what the request line carried."""
        return "default"

    def _busy_reply(self, cls: str) -> tuple[int, dict[str, Any]]:
        return 503, {"ok": False, "error": "server busy"}

    def _address_bound_reply(self) -> tuple[int, dict[str, Any], int] | None:
        """What the unfinished request that an address gives up at its connection bound is told: (status,
        answer, seconds to wait), or None to close it without an answer (as before; the admission coordinator
        overrides this)."""
        return None

    # ---- bytes held per address

    def _charge(self, host: str, delta: int) -> tuple[int, int]:
        with self._bytes_lock:
            n = self._bytes_by_addr.get(host, 0) + int(delta)
            if n > 0:
                self._bytes_by_addr[host] = n
            else:
                self._bytes_by_addr.pop(host, None)
                n = 0
            self._bytes_total = max(0, self._bytes_total + int(delta))
            return n, self._bytes_total

    # ---- accept side (the serve_forever thread)

    def process_request(self, request: Any, client_address: Any) -> None:
        if self._closing:
            self.shutdown_request(request)
            return
        if self._front_new.qsize() >= self.max_pending_accepts:
            # the front thread is behind: a connection it has not looked at yet is not kept waiting in a
            # queue without a bound
            self._front_stats["refused_accept"] += 1
            self.shutdown_request(request)
            return
        with self._conn_set_lock:
            self._active_conns.add(request)
        now = time.monotonic()
        fresh = _FrontConn(request, client_address, bytearray(), now + self.read_deadline_s, True, now)
        fresh.hs = self._tls_context is not None
        self._front_hand_over(fresh)

    def _front_hand_over(self, conn: _FrontConn) -> None:
        self._front_new.put(conn)
        try:
            self._front_wake_w.send(b"\x00")
        except (BlockingIOError, OSError):
            pass

    # ---- the front thread

    def _front_loop(self) -> None:
        last_sweep = 0.0
        while not self._closing:
            try:
                events = self._front_sel.select(0.2)
            except OSError:
                events = []
            if self._closing:
                break
            now = time.monotonic()
            for key, _mask in events:
                if key.data is None:
                    try:
                        while self._front_wake_r.recv(4096):
                            pass
                    except (BlockingIOError, OSError):
                        pass
                    continue
                self._front_read(key.data, now)
            while True:
                try:
                    conn = self._front_new.get_nowait()
                except queue.Empty:
                    break
                self._front_adopt(conn, now)
            if now - last_sweep >= 0.2:
                last_sweep = now
                for conn in [c for c in self._front_conns.values() if c.deadline <= now]:
                    self._front_stats["deadline_closed"] += 1
                    self._front_drop(conn)

    def _front_oldest_idle(self, host: str | None) -> _FrontConn | None:
        """The idle kept connection to close first: of ``host`` only when given; one that never carried an
        authenticated request before one that did; the oldest of those."""
        fallback = None
        for c in self._front_idle.values():
            if host is not None and c.host != host:
                continue
            if not c.authed:
                return c
            if fallback is None:
                fallback = c
        return fallback

    def _front_oldest_unfinished(self, host: str) -> _FrontConn | None:
        best = None
        for c in self._front_conns.values():
            if c.host == host and (best is None or c.opened < best.opened):
                best = c
        return best

    def _front_adopt(self, conn: _FrontConn, now: float) -> None:
        if self._closing:
            self._front_close(conn.sock)
            return
        host = conn.host
        victim: _FrontConn | None = None
        answer: tuple[int, dict[str, Any], int] | None = None
        if self._addr_conns.get(host, 0) >= self.max_front_conns_per_addr:
            # this address is at its bound: it gives up one of its own, never someone else's
            victim = self._front_oldest_idle(host)
            if victim is None:
                victim = self._front_oldest_unfinished(host)
                # an unfinished REQUEST is given up: a service may answer it instead of closing it without a
                # word (an idle kept connection has no request to answer; a handshake still open cannot carry one)
                if victim is not None and not victim.hs:
                    answer = self._address_bound_reply()
        elif len(self._front_conns) >= self.max_front_conns:
            victim = self._front_oldest_idle(None)
            if victim is None:
                heaviest = max(self._addr_conns.items(), key=lambda kv: kv[1])[0]
                victim = self._front_oldest_unfinished(heaviest)
        if victim is not None:
            self._front_stats["evicted"] += 1
            if answer is not None:
                self._front_reply(victim, answer[0], answer[1], retry_after_s=answer[2])
            else:
                self._front_drop(victim)
        try:
            conn.sock.setblocking(False)
            self._front_sel.register(conn.sock, selectors.EVENT_READ, conn)
        except (OSError, ValueError, KeyError):
            self._front_close(conn.sock)
            return
        self._front_conns[conn.sock] = conn
        self._addr_conns[host] = self._addr_conns.get(host, 0) + 1
        if not conn.reading:
            self._front_idle[conn.sock] = conn
        if conn.buf:
            conn.reading = True
            self._front_idle.pop(conn.sock, None)
            conn.deadline = now + self.read_deadline_s
            if self._front_account(conn, len(conn.buf)):
                self._front_try_dispatch(conn, now)

    def _front_forget(self, conn: _FrontConn) -> bool:
        """Takes the connection out of the front thread's tables (not closing it). False if it was not there."""
        if self._front_conns.pop(conn.sock, None) is None:
            return False
        self._front_idle.pop(conn.sock, None)
        n = self._addr_conns.get(conn.host, 0) - 1
        if n > 0:
            self._addr_conns[conn.host] = n
        else:
            self._addr_conns.pop(conn.host, None)
        try:
            self._front_sel.unregister(conn.sock)
        except (KeyError, ValueError, OSError):
            pass
        return True

    def _front_drop(self, conn: _FrontConn) -> None:
        if self._front_forget(conn) and conn.buf:
            self._charge(conn.host, -len(conn.buf))
        self._front_close(conn.sock)

    def _front_close(self, sock: Any) -> None:
        with self._conn_set_lock:
            self._active_conns.discard(sock)
        self.shutdown_request(sock)

    def _front_account(self, conn: _FrontConn, added: int) -> bool:
        """Counts ``added`` new bytes of this connection. False when the connection was closed for it."""
        mine, total = self._charge(conn.host, added)
        if mine > self.max_buffered_bytes_per_addr:
            self._front_stats["refused_bytes"] += 1
            self._front_reply(conn, 503, {"ok": False, "error": "too many request bytes held for this address"})
            return False
        if total > self.max_buffered_bytes:
            self._front_stats["refused_bytes"] += 1
            with self._bytes_lock:
                heaviest = max(self._bytes_by_addr.items(), key=lambda kv: kv[1])[0]
            largest = None
            for c in self._front_conns.values():
                if c.host == heaviest and (largest is None or len(c.buf) > len(largest.buf)):
                    largest = c
            victim = largest if largest is not None and largest.buf else conn
            self._front_reply(victim, 503, {"ok": False, "error": "too many request bytes held"})
            return victim is not conn
        return True

    def _front_read(self, conn: _FrontConn, now: float) -> None:
        if conn.sock not in self._front_conns:
            return
        if conn.hs and not self._front_handshake(conn):
            return
        try:
            data = conn.sock.recv(65536)
        except (BlockingIOError, InterruptedError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            return
        except OSError:
            data = b""
        if not data:
            self._front_drop(conn)
            return
        if not conn.reading:
            conn.reading = True
            self._front_idle.pop(conn.sock, None)
            conn.deadline = now + self.read_deadline_s
        conn.buf += data
        if self._front_account(conn, len(data)):
            self._front_try_dispatch(conn, now)

    def _front_reply(self, conn: _FrontConn, code: int, obj: Mapping[str, Any], *, retry_after_s: int | None = None) -> None:
        """A short answer from the front thread itself (no worker), then the connection is closed."""
        _said_hooks.http_refused(self, code, obj, conn.host)
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        phrase = {400: "Bad Request", 403: "Forbidden", 404: "Not Found", 429: "Too Many Requests",
                  431: "Request Header Fields Too Large", 503: "Service Unavailable"}.get(code, "Error")
        wait = f"Retry-After: {int(retry_after_s)}\r\n" if retry_after_s is not None else ""
        head = (f"HTTP/1.1 {code} {phrase}\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
                f"{wait}Connection: close\r\n\r\n").encode("ascii")
        try:
            conn.sock.send(head + raw)
        except OSError:
            pass
        self._front_drop(conn)

    def _front_class_refusal(self, entry: _RequestClass, host: str, *, take: bool) -> str:
        """'' when ``host`` may hold one more request of this class ('take' counts it), else why not."""
        with self._class_lock:
            if entry.count >= entry.limit:
                entry.refused += 1
                return "busy"
            if entry.by_addr.get(host, 0) >= entry.per_addr:
                entry.refused += 1
                return "addr"
            if take:
                entry.count += 1
                entry.by_addr[host] = entry.by_addr.get(host, 0) + 1
        return ""

    def _front_class_release(self, entry: _RequestClass, host: str) -> None:
        with self._class_lock:
            entry.count -= 1
            entry.served += 1
            n = entry.by_addr.get(host, 0) - 1
            if n > 0:
                entry.by_addr[host] = n
            else:
                entry.by_addr.pop(host, None)

    def _front_refuse_class(self, conn: _FrontConn, entry: _RequestClass, why: str) -> None:
        if why == "addr":
            self._front_stats["refused_addr_busy"] += 1
            _code, obj = self._busy_reply(entry.name)
            self._front_reply(conn, 429, {**obj, "ok": False, "status": D.RATE_LIMITED.name, "scope": "address"})
            return
        self._front_stats["refused_busy"] += 1
        code, obj = self._busy_reply(entry.name)
        self._front_reply(conn, code, obj)

    def _front_try_dispatch(self, conn: _FrontConn, now: float) -> None:
        buf = conn.buf
        end = buf.find(b"\r\n\r\n")
        if end < 0:
            if len(buf) > self.max_header_bytes:
                self._front_stats["bad_request"] += 1
                self._front_reply(conn, 431, {"ok": False, "error": "header_too_large"})
            return
        if end > self.max_header_bytes:
            self._front_stats["bad_request"] += 1
            self._front_reply(conn, 431, {"ok": False, "error": "header_too_large"})
            return
        lines = bytes(buf[:end]).split(b"\r\n")
        parts = lines[0].split()
        if len(parts) != 3 or not parts[2].startswith(b"HTTP/1."):
            self._front_stats["bad_request"] += 1
            self._front_reply(conn, 400, {"ok": False, "error": "bad_request_line"})
            return
        method = parts[0].decode("latin-1")
        path = parts[1].decode("latin-1")
        cls = self._request_class(method, path, lines[1:])
        entry = self._classes.get(cls) if cls is not None else None
        if entry is None:
            self._front_stats["not_found"] += 1
            self._front_reply(conn, 404, {"ok": False, "error": "not_found"})
            return
        length = 0
        seen_length = False
        for line in lines[1:]:
            name, sep, value = line.partition(b":")
            lname = name.strip().lower()
            if lname == b"transfer-encoding" or (lname == b"content-length" and seen_length):
                self._front_stats["bad_request"] += 1
                self._front_reply(conn, 400, {"ok": False, "error": "invalid_content_length"})
                return
            if lname == b"content-length":
                seen_length = True
                value = value.strip()
                if (not sep or not value.isdigit() or len(value) > 12
                        or int(value) > min(self.max_body_bytes, entry.max_body)):
                    self._front_stats["bad_request"] += 1
                    self._front_reply(conn, 400, {"ok": False, "error": "invalid_content_length"})
                    return
                length = int(value)
        total = end + 4 + length
        if not conn.early:
            # the first time the headers are whole: a request whose class is full, or whose address
            # already holds its share of the class, is refused now, before its body is read
            conn.early = True
            why = self._front_class_refusal(entry, conn.host, take=False)
            if why:
                self._front_refuse_class(conn, entry, why)
                return
        if len(buf) < total:
            return
        why = self._front_class_refusal(entry, conn.host, take=True)
        if why:
            self._front_refuse_class(conn, entry, why)
            return
        request_bytes = bytes(buf[:total])
        leftover = bytearray(buf[total:])
        self._front_forget(conn)
        held = len(request_bytes) + len(leftover)
        self._charge(conn.host, held - len(buf))           # still held, now for the worker
        try:
            entry.pool.submit(self._process_request_thread, conn.sock, conn.addr, request_bytes, leftover, entry,
                              conn.opened, held, conn.authed)
        except RuntimeError:                       # the pool is shut down
            self._front_class_release(entry, conn.host)
            self._charge(conn.host, -held)
            self._front_close(conn.sock)

    # ---- worker side

    def _process_request_thread(self, request: Any, client_address: Any, request_bytes: bytes = b"",
                                leftover: bytearray | None = None, entry: _RequestClass | None = None,
                                opened: float = 0.0, held: int = 0, authed: bool = False) -> None:
        keep = False
        host = _peer_host(client_address)
        try:
            request.setblocking(True)
            request.settimeout(self.write_timeout_s)
            shim = _BufferedRequest(request, request_bytes)
            self.finish_request(shim, client_address)
            keep = bool(shim.wants_more) and not self._closing
            authed = authed or bool(shim.authenticated)
        except Exception:
            if not self._closing:
                self.handle_error(request, client_address)
        finally:
            if entry is not None:
                self._front_class_release(entry, host)
            if held:
                self._charge(host, -held)
            if keep:
                now = time.monotonic()
                self._front_hand_over(_FrontConn(request, client_address, leftover or bytearray(),
                                                 now + self.idle_keepalive_s, False, now, authed))
            else:
                with self._conn_set_lock:
                    self._active_conns.discard(request)
                self.shutdown_request(request)

    def front_stats(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self._front_stats)
        out["front_connections"] = len(self._front_conns)
        out["front_addresses"] = len(self._addr_conns)
        out["held_request_bytes"] = self._bytes_total
        with self._class_lock:
            out["classes"] = {name: {"now": e.count, "served": e.served, "refused": e.refused}
                              for name, e in self._classes.items()}
        return out

    def _close_active_connections(self) -> None:
        self._closing = True
        try:
            self._front_wake_w.send(b"\x00")
        except (BlockingIOError, OSError):
            pass
        front = getattr(self, "_front_thread", None)
        if front is not None and front is not threading.current_thread():
            front.join(timeout=2.0)
        with self._conn_set_lock:
            conns = list(self._active_conns)
            self._active_conns.clear()
        for sock in conns:
            try:
                sock.shutdown(2)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass

    # A service may be given a SECOND listener for revocation (``revocation_server``): another instance
    # of the same class on its own socket, with its own accepting thread, front thread, connection
    # table, byte counts and worker pools. Nothing bounded is shared with this one, so nothing sent to
    # this listener can keep a revocation out. It is stopped with this server.
    revocation_server: "_BoundedThreadingHTTPServer | None" = None
    LISTENER_ROLES = ("all", "public", "revocation")

    def shutdown(self) -> None:
        companion = self.revocation_server
        if companion is not None:
            companion.shutdown()
        self._close_active_connections()
        super().shutdown()

    def server_close(self) -> None:
        companion = self.revocation_server
        if companion is not None:
            companion.server_close()
        self._close_active_connections()
        super().server_close()
        self._pool.shutdown(wait=False)
        for entry in self._classes.values():
            if entry.pool is not self._pool:
                entry.pool.shutdown(wait=False)
        for obj in (self._front_sel, self._front_wake_r, self._front_wake_w):
            try:
                obj.close()
            except Exception:
                pass


class ValidatorSigner:
    """Single-validator signing authority holding ONLY one validator's Ed25519 seed."""

    def __init__(
        self,
        *,
        validator_id: str,
        validator_seed: bytes,
        run_object: Mapping[str, Any],
        store: Any = None,
        partition: Any | None = None,
        allow_list: Sequence[str] = (),
        deny_list: Sequence[str] = (),
        rate_limit_per_source_s: float = 200.0,
        rate_limit_burst: int = 400,
        admit_rate_per_source_s: float | None = None,
        admit_rate_burst: int | None = None,
        revoke_rate_per_source_s: float = 100.0,
        revoke_rate_burst: int = 200,
        joiner_rate_per_s: float = 10.0,
        joiner_rate_burst: int = 20,
        pending_join_ttl_ms: int = 60_000,
        clock: Any = None,
        state_path: Path | str | None = None,
    ) -> None:
        self.ro = dict(run_object)
        vmap, self.threshold, self.policy = OA.validator_map(self.ro)
        _require_majority_quorum(vmap, self.threshold)
        self.validator_id = str(validator_id)
        self._seed = bytes(validator_seed)
        self.pubkey = OA.public_from_seed(self._seed)
        _require(
            self.validator_id in vmap and vmap[self.validator_id] == self.pubkey,
            D.REFUSED_SIGNATURE,
            f"validator {self.validator_id!r} seed does not match sealed RunObject validator key",
        )
        self.store = store
        self.partition = partition if partition is not None else S.Partition(str(self.ro["run_id"]), "members")
        self.reader = OA.OpenAdmissionStoreReader(store, self.ro, partition=self.partition) if store is not None else None
        self.allow_list = set(allow_list)
        self.deny_list = set(deny_list)
        eff_admit_rate = float(rate_limit_per_source_s if admit_rate_per_source_s is None else admit_rate_per_source_s)
        eff_admit_burst = int(rate_limit_burst if admit_rate_burst is None else admit_rate_burst)
        self.admit_limiter = TokenBucketRateLimiter(rate_per_s=eff_admit_rate, burst=eff_admit_burst)
        self.revoke_limiter = TokenBucketRateLimiter(rate_per_s=revoke_rate_per_source_s, burst=revoke_rate_burst)
        self.joiner_limiter = TokenBucketRateLimiter(rate_per_s=joiner_rate_per_s, burst=joiner_rate_burst)
        self.limiter = self.admit_limiter
        self.capacity = _IndexedCapacityTracker(
            store=store, run_object=self.ro, partition=self.partition, pending_join_ttl_ms=pending_join_ttl_ms,
        )
        self._replay = _NonceReplayCache()
        self._rpc_replay = _NonceReplayCache()
        self.clock = clock or (lambda: int(time.time_ns() // 1_000_000))
        self.state_path: Path | None = Path(state_path) if state_path is not None else None
        self._lock = threading.Lock()
        self._signed_admits = 0
        self._signed_revokes = 0
        self._refused = 0
        # Two-phase recoverable anti-equivocation state persisted across signer restarts (H2 / N1)
        self._committed_head_seq: int = 0
        self._committed_head_digest: bytes = OA.ZERO_DIGEST
        self._max_signed_entry_seq: int = 0
        self._signed_entries_by_seq: dict[int, bytes] = {}
        self._last_signed_head_seq: int = 0
        self._last_signed_head_digest: bytes = OA.ZERO_DIGEST
        self._signed_heads_by_seq: dict[int, bytes] = {}
        self._prepared: dict[str, Any] | None = None
        self._superseded_total = 0
        self._aborted_entries: list[tuple[int, str]] = []
        self._last_signed_home_map_epoch: int = 0
        self._last_signed_home_map_digest: bytes = OA.ZERO_DIGEST
        self._load_signer_state()

    def _load_signer_state(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        doc = json.loads(self.state_path.read_text(encoding="utf-8"))
        if str(doc.get("run_id")) != str(self.ro["run_id"]) or str(doc.get("validator_id")) != self.validator_id:
            raise DynError(D.REFUSED_BINDING, "signer state_path binding/validator_id mismatch")
        self._max_signed_entry_seq = int(doc.get("max_signed_entry_seq", 0))
        self._signed_entries_by_seq = {
            int(k): bytes.fromhex(v) for k, v in (doc.get("signed_entries_by_seq") or {}).items()
        }
        self._committed_head_seq = int(doc.get("committed_head_seq", doc.get("last_signed_head_seq", 0)))
        self._committed_head_digest = bytes.fromhex(
            str(doc.get("committed_head_digest_hex") or doc.get("last_signed_head_digest_hex") or OA.ZERO_DIGEST.hex())
        )
        self._last_signed_head_seq = self._committed_head_seq
        self._last_signed_head_digest = self._committed_head_digest
        self._signed_heads_by_seq = {
            int(k): bytes.fromhex(v) for k, v in (doc.get("signed_heads_by_seq") or {}).items()
        }
        raw_prep = doc.get("prepared")
        self._prepared = dict(raw_prep) if isinstance(raw_prep, dict) else None
        raw_aborted = doc.get("aborted_entries") or []
        self._aborted_entries = [
            (int(item[0]), str(item[1]))
            for item in raw_aborted
            if isinstance(item, (list, tuple)) and len(item) == 2
        ]
        self._last_signed_home_map_epoch = int(doc.get("last_signed_home_map_epoch", 0))
        self._last_signed_home_map_digest = bytes.fromhex(
            str(doc.get("last_signed_home_map_digest_hex") or OA.ZERO_DIGEST.hex())
        )

    def _remember_abort_locked(self, seq: int, entry_digest_hex: str) -> None:
        """Record an abort vote. Votes for a sequence that is not yet committed are never dropped."""
        key = (int(seq), str(entry_digest_hex))
        self._aborted_entries = [e for e in self._aborted_entries if e[0] > self._committed_head_seq]
        if key in self._aborted_entries:
            return
        if len(self._aborted_entries) >= 1024:
            raise DynError(
                D.REFUSED_LIMIT,
                f"too many abort votes held for uncommitted sequence {seq}; refusing rather than forgetting one",
            )
        self._aborted_entries.append(key)

    def _persist_signer_state_locked(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep bounded recent window of per-seq digests + always retain the tip
        def _trim(d: dict[int, bytes], keep: int = 256) -> dict[str, str]:
            keys = sorted(d)[-keep:]
            return {str(k): d[k].hex() for k in keys}

        self._last_signed_head_seq = self._committed_head_seq
        self._last_signed_head_digest = self._committed_head_digest
        doc = {
            "v": 2,
            "run_id": str(self.ro["run_id"]),
            "validator_id": self.validator_id,
            "committed_head_seq": self._committed_head_seq,
            "committed_head_digest_hex": self._committed_head_digest.hex(),
            "max_signed_entry_seq": self._max_signed_entry_seq,
            "signed_entries_by_seq": _trim(self._signed_entries_by_seq),
            "last_signed_head_seq": self._committed_head_seq,
            "last_signed_head_digest_hex": self._committed_head_digest.hex(),
            "signed_heads_by_seq": _trim(self._signed_heads_by_seq),
            "prepared": self._prepared,
            "aborted_entries": [[s, d] for s, d in self._aborted_entries],
            "last_signed_home_map_epoch": self._last_signed_home_map_epoch,
            "last_signed_home_map_digest_hex": self._last_signed_home_map_digest.hex(),
        }
        tmp = self.state_path.with_suffix(self.state_path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
        raw = json.dumps(doc, sort_keys=True).encode("utf-8")
        with open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.state_path)
        try:
            dir_fd = os.open(str(self.state_path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    def _verified_store_log_state(self) -> tuple[int, bytes, dict[str, dict[str, Any]], bool]:
        """Return ``(store_seq, store_head_digest, participants_copy, head_present)`` verified from store."""
        if self.reader is None:
            with self._lock:
                return self._committed_head_seq, self._committed_head_digest, {}, (self._committed_head_seq > 0)
        head_doc, participants = self.reader.verify_log_integrity()
        if head_doc is None:
            store_seq = 0
            store_digest = OA.ZERO_DIGEST
            working: dict[str, dict[str, Any]] = {}
            head_present = False
        else:
            store_seq = int(head_doc["seq"])
            store_digest = bytes(head_doc["head_digest"])
            working = {} if participants is None else dict(participants)
            head_present = True
        with self._lock:
            if store_seq < self._committed_head_seq:
                raise DynError(
                    D.REFUSED_DIGEST,
                    f"store log head seq {store_seq} rolled back behind signer committed seq {self._committed_head_seq}",
                )
            if store_seq == self._committed_head_seq and store_seq > 0 and store_digest != self._committed_head_digest:
                raise DynError(
                    D.REFUSED_DIGEST,
                    f"store log head digest at seq {store_seq} equivocates against signer committed head",
                )
            changed = False
            if self._prepared is not None:
                pseq = int(self._prepared["seq"])
                if store_seq >= pseq:
                    # The store holds a quorum-signed head at or past the prepared sequence (the
                    # reader verified its signatures and the chain up to it). That is proof of
                    # what was committed at pseq. If it is the head this signer commit-signed,
                    # the prepared state is promoted. If it is a DIFFERENT entry, a quorum signed
                    # that one, and since any two quorums share a signer and no signer signs two
                    # heads at one sequence, the head this signer holds can never reach a quorum:
                    # it is abandoned against that proof (and said so), not kept as a reason to
                    # refuse every later call.
                    own_head_hex = self._prepared.get("head_digest_hex")
                    same_head = bool(
                        own_head_hex and store_seq == pseq and store_digest.hex() == str(own_head_hex)
                    )
                    if same_head:
                        ep_hex = self._prepared.get("entry_payload_digest_hex")
                        if ep_hex:
                            self._signed_entries_by_seq[pseq] = bytes.fromhex(str(ep_hex))
                        hp_hex = self._prepared.get("head_payload_digest_hex")
                        if hp_hex:
                            self._signed_heads_by_seq[pseq] = bytes.fromhex(str(hp_hex))
                    else:
                        logger.warning(
                            "signer %s abandons its uncommitted %s entry at seq %d: the store holds a "
                            "quorum-signed head at seq %d that this signer verified",
                            self.validator_id, self._prepared.get("state"), pseq, store_seq,
                        )
                        self._superseded_total += 1
                    if pseq > self._max_signed_entry_seq:
                        self._max_signed_entry_seq = pseq
                    self._prepared = None
                    changed = True
            if store_seq > self._committed_head_seq:
                self._committed_head_seq = store_seq
                self._committed_head_digest = store_digest
                if store_seq > self._max_signed_entry_seq:
                    self._max_signed_entry_seq = store_seq
                changed = True
            if changed:
                self._persist_signer_state_locked()
        return store_seq, store_digest, working, head_present

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "validator_id": self.validator_id,
                "pubkey_hex": self.pubkey.hex(),
                "run_id": self.ro["run_id"],
                "signed_admits": self._signed_admits,
                "signed_revokes": self._signed_revokes,
                "refused": self._refused,
                "superseded_prepared_total": self._superseded_total,
                "said": _said_hooks.said_snapshot(self),
            }

    def sign_admit_request(
        self,
        *,
        source_key: str,
        admission_request_raw: bytes,
        record_payload_cbor: bytes,
        page_payloads_cbor: Mapping[str, bytes] | None = None,
        log_entry_payload_cbor: bytes | None = None,
        log_head_payload_cbor: bytes | None = None,
    ) -> dict[str, Any]:
        if not self.admit_limiter.allow(source_key):
            with self._lock:
                self._refused += 1
            raise DynError(D.RATE_LIMITED, "validator signer per-source admit rate limit exceeded")
        try:
            now_ms = int(self.clock())
            req_doc = OA.verify_admission_request(
                admission_request_raw,
                run_object=self.ro,
                now_ms=now_ms,
                max_age_ms=OA.REQUEST_MAX_AGE_MS,
                max_future_ms=OA.REQUEST_MAX_FUTURE_MS,
                require_nonce=True,
            )
            pid = str(req_doc["participant_id"])
            pub = bytes(req_doc["node_pubkey"])
            cclass = str(req_doc["capacity_class"])
            req_nonce = bytes(req_doc["nonce"])
            if not self.joiner_limiter.allow(f"joiner:{pid}"):
                raise DynError(D.RATE_LIMITED, "validator signer per-joiner admit rate limit exceeded")
            phase = "admit_log" if log_entry_payload_cbor is not None else "admit_rec"
            _require(
                self._replay.check_and_record((phase, pid, req_nonce), now_ms),
                D.REFUSED_AUTH,
                "replayed admission request refused by validator signer",
            )

            _require(
                pid not in self.deny_list and pub.hex() not in self.deny_list,
                D.REVOKED,
                "participant denied by validator policy",
            )
            if self.allow_list:
                _require(
                    pid in self.allow_list or pub.hex() in self.allow_list,
                    D.REFUSED_AUTH,
                    "participant not in validator allow_list",
                )

            rec_payload = cbor.decode(record_payload_cbor)
            _require(type(rec_payload) is dict, D.REFUSED_BINDING, "record_payload must be CBOR map")
            req_keys = {
                "v", "binding", "record_id", "participant_id", "node_pubkey", "capacity_class",
                "incarnation_min", "incarnation_max", "admitted_at_ms", "expires_at_ms",
            }
            opt_keys = {"attestation_digest", "attestation_ref", "record_seq"}
            _require(
                req_keys <= set(rec_payload) <= (req_keys | opt_keys),
                D.REFUSED_BINDING,
                "unexpected record_payload fields",
            )
            _require(type(rec_payload["v"]) is int and rec_payload["v"] == 1, D.REFUSED_BINDING, "record v must be 1")
            _require(rec_payload.get("binding") == S.binding_of(self.ro), D.REFUSED_BINDING, "binding mismatch")
            _require(rec_payload.get("participant_id") == pid, D.REFUSED_BINDING, "record participant_id mismatch")
            _require(rec_payload.get("node_pubkey") == pub, D.REFUSED_BINDING, "record node_pubkey mismatch")
            _require(rec_payload.get("capacity_class") == cclass, D.REFUSED_BINDING, "record capacity_class mismatch")
            _require(
                rec_payload.get("attestation_digest") == req_doc.get("attestation_digest"),
                D.REFUSED_BINDING,
                "record attestation_digest mismatch with request",
            )
            _attest_service().signer_gate(self, req_doc, rec_payload, now_ms)
            inc_min, inc_max = OA.validate_incarnation_range(
                rec_payload.get("incarnation_min"), rec_payload.get("incarnation_max"),
            )
            t_adm = rec_payload.get("admitted_at_ms")
            t_exp = rec_payload.get("expires_at_ms")
            _require(
                type(t_adm) is int and type(t_exp) is int and 0 < t_adm < t_exp,
                D.REFUSED_BINDING,
                "invalid admission record timestamps",
            )
            _require(
                abs(t_adm - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "record admitted_at_ms outside signer clock skew window",
            )
            ttl = t_exp - t_adm
            max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
            _require(1 <= ttl <= max_ttl, D.REFUSED_POLICY, "record TTL outside sealed policy bounds")

            _store_seq, _store_digest, working_log, _head_present = self._verified_store_log_state()
            prev_rseq = int((working_log.get(pid) or {}).get("record_seq", 0))
            rec_rseq = rec_payload.get("record_seq")
            if rec_rseq is not None:
                _require(
                    type(rec_rseq) is int and rec_rseq == prev_rseq + 1,
                    D.REFUSED_BINDING,
                    f"record_seq must be strictly next ({prev_rseq + 1}), got {rec_rseq!r}",
                )
            elif prev_rseq > 0:
                raise DynError(D.REFUSED_BINDING, f"record_seq required for renewal (expected {prev_rseq + 1})")

            if self.reader is not None:
                st_pid = working_log.get(pid)
                if st_pid is not None and bytes(st_pid.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST:
                    raise DynError(D.REVOKED, "participant is revoked")
                if not _head_present and self.reader.is_revoked(pid):
                    raise DynError(D.REVOKED, "participant is revoked")
                self.capacity.check_capacity(
                    participant_id=pid,
                    capacity_class=cclass,
                    now_ms=now_ms,
                    log_state=working_log,
                )
            self.capacity.record_admit(pid, cclass, now_ms=now_ms)

            rec_sig = OA.sign_partial(OA.DOMAIN_ADMISSION_RECORD, rec_payload, validator_seed=self._seed)
            page_sigs: dict[str, str] = {}
            for p_idx_str, p_raw in (page_payloads_cbor or {}).items():
                p_payload = cbor.decode(p_raw)
                _require(
                    type(p_payload) is dict
                    and p_payload.get("participant_id") == pid
                    and p_payload.get("capacity_class") == cclass
                    and p_payload.get("binding") == S.binding_of(self.ro)
                    and p_payload.get("admitted_at_ms") == t_adm
                    and p_payload.get("expires_at_ms") == t_exp,
                    D.REFUSED_BINDING,
                    "capability page payload mismatch",
                )
                p_sig = OA.sign_partial(OA.DOMAIN_CAPABILITY_PAGE, p_payload, validator_seed=self._seed)
                page_sigs[str(p_idx_str)] = base64.b64encode(p_sig).decode("ascii")

            out: dict[str, Any] = {
                "ok": True,
                "validator_id": self.validator_id,
                "record_sig_b64": base64.b64encode(rec_sig).decode("ascii"),
                "page_sigs_b64": page_sigs,
            }
            _require(
                log_entry_payload_cbor is None and log_head_payload_cbor is None,
                D.REFUSED_BINDING,
                "blind log signing via /sign-admit is forbidden; use /sign-log-entry and /sign-log-head",
            )

            with self._lock:
                self._signed_admits += 1
            return out
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def sign_admit_batch_request(
        self,
        *,
        source_key: str,
        items: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Independently verify and sign a batch of admission requests in one round trip (N5)."""
        _require(
            isinstance(items, (list, tuple)) and 1 <= len(items) <= OA.MAX_ADMIT_BATCH_SIZE,
            D.REFUSED_BINDING,
            f"admit batch size must be in 1..{OA.MAX_ADMIT_BATCH_SIZE}",
        )
        now_ms = int(self.clock())
        _store_seq, _store_digest, working_log, _head_present = self._verified_store_log_state()
        binding = S.binding_of(self.ro)
        max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
        req_keys = {
            "v", "binding", "record_id", "participant_id", "node_pubkey", "capacity_class",
            "incarnation_min", "incarnation_max", "admitted_at_ms", "expires_at_ms",
        }
        opt_keys = {"attestation_digest", "attestation_ref", "record_seq"}

        results: list[dict[str, Any]] = []
        batch_active: dict[str, str] = {}
        seen_pids: set[str] = set()
        signed_count = 0
        refused_count = 0

        for item in items:
            try:
                if not self.admit_limiter.allow(source_key):
                    raise DynError(D.RATE_LIMITED, "validator signer per-source admit rate limit exceeded")
                admission_request_raw = base64.b64decode(item["admission_request_b64"])
                record_payload_cbor = base64.b64decode(item["record_payload_b64"])
                page_payloads_cbor = {
                    str(k): base64.b64decode(v)
                    for k, v in (item.get("page_payloads_b64") or {}).items()
                }
                req_doc = OA.verify_admission_request(
                    admission_request_raw,
                    run_object=self.ro,
                    now_ms=now_ms,
                    max_age_ms=OA.REQUEST_MAX_AGE_MS,
                    max_future_ms=OA.REQUEST_MAX_FUTURE_MS,
                    require_nonce=True,
                )
                pid = str(req_doc["participant_id"])
                pub = bytes(req_doc["node_pubkey"])
                cclass = str(req_doc["capacity_class"])
                req_nonce = bytes(req_doc["nonce"])
                _require(pid not in seen_pids, D.REFUSED_BINDING, "duplicate participant_id in admit batch")
                if not self.joiner_limiter.allow(f"joiner:{pid}"):
                    raise DynError(D.RATE_LIMITED, "validator signer per-joiner admit rate limit exceeded")
                _require(
                    self._replay.check_and_record(("admit_rec", pid, req_nonce), now_ms),
                    D.REFUSED_AUTH,
                    "replayed admission request refused by validator signer",
                )
                _require(
                    pid not in self.deny_list and pub.hex() not in self.deny_list,
                    D.REVOKED,
                    "participant denied by validator policy",
                )
                if self.allow_list:
                    _require(
                        pid in self.allow_list or pub.hex() in self.allow_list,
                        D.REFUSED_AUTH,
                        "participant not in validator allow_list",
                    )

                rec_payload = cbor.decode(record_payload_cbor)
                _require(type(rec_payload) is dict, D.REFUSED_BINDING, "record_payload must be CBOR map")
                _require(
                    req_keys <= set(rec_payload) <= (req_keys | opt_keys),
                    D.REFUSED_BINDING,
                    "unexpected record_payload fields",
                )
                _require(type(rec_payload["v"]) is int and rec_payload["v"] == 1, D.REFUSED_BINDING, "record v must be 1")
                _require(rec_payload.get("binding") == binding, D.REFUSED_BINDING, "binding mismatch")
                _require(rec_payload.get("participant_id") == pid, D.REFUSED_BINDING, "record participant_id mismatch")
                _require(rec_payload.get("node_pubkey") == pub, D.REFUSED_BINDING, "record node_pubkey mismatch")
                _require(rec_payload.get("capacity_class") == cclass, D.REFUSED_BINDING, "record capacity_class mismatch")
                _require(
                    rec_payload.get("attestation_digest") == req_doc.get("attestation_digest"),
                    D.REFUSED_BINDING,
                    "record attestation_digest mismatch with request",
                )
                _attest_service().signer_gate(self, req_doc, rec_payload, now_ms)
                OA.validate_incarnation_range(
                    rec_payload.get("incarnation_min"), rec_payload.get("incarnation_max"),
                )
                t_adm = rec_payload.get("admitted_at_ms")
                t_exp = rec_payload.get("expires_at_ms")
                _require(
                    type(t_adm) is int and type(t_exp) is int and 0 < t_adm < t_exp,
                    D.REFUSED_BINDING,
                    "invalid admission record timestamps",
                )
                _require(
                    abs(t_adm - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                    D.REFUSED_BINDING,
                    "record admitted_at_ms outside signer clock skew window",
                )
                ttl = t_exp - t_adm
                _require(1 <= ttl <= max_ttl, D.REFUSED_POLICY, "record TTL outside sealed policy bounds")

                prev_rseq = int((working_log.get(pid) or {}).get("record_seq", 0))
                rec_rseq = rec_payload.get("record_seq")
                if rec_rseq is not None:
                    _require(
                        type(rec_rseq) is int and rec_rseq == prev_rseq + 1,
                        D.REFUSED_BINDING,
                        f"record_seq must be strictly next ({prev_rseq + 1}), got {rec_rseq!r}",
                    )
                elif prev_rseq > 0:
                    raise DynError(D.REFUSED_BINDING, f"record_seq required for renewal (expected {prev_rseq + 1})")

                if self.reader is not None:
                    st_pid = working_log.get(pid)
                    if st_pid is not None and bytes(st_pid.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST:
                        raise DynError(D.REVOKED, "participant is revoked")
                    if not _head_present and self.reader.is_revoked(pid):
                        raise DynError(D.REVOKED, "participant is revoked")
                    self.capacity.check_capacity(
                        participant_id=pid,
                        capacity_class=cclass,
                        now_ms=now_ms,
                        log_state=working_log,
                        extra_active=batch_active,
                    )

                rec_sig = OA.sign_partial(OA.DOMAIN_ADMISSION_RECORD, rec_payload, validator_seed=self._seed)
                page_sigs: dict[str, str] = {}
                for p_idx_str, p_raw in page_payloads_cbor.items():
                    p_payload = cbor.decode(p_raw)
                    _require(
                        type(p_payload) is dict
                        and p_payload.get("participant_id") == pid
                        and p_payload.get("capacity_class") == cclass
                        and p_payload.get("binding") == binding
                        and p_payload.get("admitted_at_ms") == t_adm
                        and p_payload.get("expires_at_ms") == t_exp,
                        D.REFUSED_BINDING,
                        "capability page payload mismatch",
                    )
                    p_sig = OA.sign_partial(OA.DOMAIN_CAPABILITY_PAGE, p_payload, validator_seed=self._seed)
                    page_sigs[str(p_idx_str)] = base64.b64encode(p_sig).decode("ascii")

                seen_pids.add(pid)
                batch_active[pid] = cclass
                self.capacity.record_admit(pid, cclass, now_ms=now_ms)
                signed_count += 1
                results.append(
                    {
                        "ok": True,
                        "record_sig_b64": base64.b64encode(rec_sig).decode("ascii"),
                        "page_sigs_b64": page_sigs,
                    }
                )
            except DynError as exc:
                refused_count += 1
                results.append({"ok": False, "status": exc.status.name, "error": str(exc)})
            except Exception as exc:
                refused_count += 1
                results.append({"ok": False, "status": D.REFUSED_BINDING.name, "error": str(exc)})

        with self._lock:
            self._signed_admits += signed_count
            self._refused += refused_count
        return {
            "ok": True,
            "validator_id": self.validator_id,
            "results": results,
        }

    def sign_revoke_request(
        self,
        *,
        source_key: str,
        revoke_request_raw: bytes,
        revoke_payload_cbor: bytes,
        log_entry_payload_cbor: bytes | None = None,
        log_head_payload_cbor: bytes | None = None,
    ) -> dict[str, Any]:
        if not self.revoke_limiter.allow(source_key):
            with self._lock:
                self._refused += 1
            raise DynError(D.RATE_LIMITED, "validator signer revocation rate limit exceeded")
        try:
            now_ms = int(self.clock())
            _require(
                isinstance(revoke_request_raw, (bytes, bytearray)) and bool(revoke_request_raw),
                D.REFUSED_AUTH,
                "signed revoke_request_raw required by validator signer",
            )
            req_doc = OA.verify_revocation_request(
                bytes(revoke_request_raw),
                run_object=self.ro,
                now_ms=now_ms,
            )
            pid = str(req_doc["participant_id"])
            req_nonce = bytes(req_doc["nonce"])
            phase = "revoke_log" if log_entry_payload_cbor is not None else "revoke_rec"
            _require(
                self._replay.check_and_record((phase, pid, req_nonce), now_ms),
                D.REFUSED_AUTH,
                "replayed revocation request refused by validator signer",
            )
            rev_payload = cbor.decode(revoke_payload_cbor)
            _require(
                type(rev_payload) is dict
                and rev_payload.get("binding") == S.binding_of(self.ro)
                and rev_payload.get("participant_id") == pid
                and rev_payload.get("min_incarnation") == int(req_doc["min_incarnation"])
                and rev_payload.get("reason") == str(req_doc["reason"]),
                D.REFUSED_BINDING,
                "revocation payload does not match authenticated revocation request",
            )
            rev_ts = rev_payload.get("revoked_at_ms")
            _require(
                type(rev_ts) is int and abs(rev_ts - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "revoked_at_ms outside signer clock skew window",
            )
            rev_sig = OA.sign_partial(OA.DOMAIN_REVOCATION_RECORD, rev_payload, validator_seed=self._seed)
            out: dict[str, Any] = {
                "ok": True,
                "validator_id": self.validator_id,
                "revoke_sig_b64": base64.b64encode(rev_sig).decode("ascii"),
            }
            _require(
                log_entry_payload_cbor is None and log_head_payload_cbor is None,
                D.REFUSED_BINDING,
                "blind log signing via /sign-revoke is forbidden; use /sign-log-entry and /sign-log-head",
            )
            with self._lock:
                self._signed_revokes += 1
            self.capacity.release_slot(pid)
            return out
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def _validate_commit_puts(
        self,
        *,
        kind: str,
        pid: str,
        signed_record_raw: bytes,
        commit_puts_b64: Sequence[Sequence[str]] | None,
    ) -> list[list[str]]:
        """Validate optional roll-forward commit puts against the verified signed record."""
        rec_suffix = (
            S.rest(OA.PREFIX_ADMIT, pid) if kind == "admit" else S.rest(OA.PREFIX_REVOKE, pid)
        )
        default_puts = [[rec_suffix, base64.b64encode(signed_record_raw).decode("ascii")]]
        if not commit_puts_b64:
            return default_puts
        _require(len(commit_puts_b64) <= 64, D.REFUSED_BINDING, "too many commit_puts")
        out: list[list[str]] = []
        saw_rec = False
        cap_prefix = f"{OA.PREFIX_CAP_PAGE}/{pid}/"
        for item in commit_puts_b64:
            _require(
                isinstance(item, (list, tuple)) and len(item) == 2
                and isinstance(item[0], str) and isinstance(item[1], str),
                D.REFUSED_BINDING,
                "malformed commit_puts entry",
            )
            suf, val_b64 = str(item[0]), str(item[1])
            raw_val = base64.b64decode(val_b64)
            if suf == rec_suffix:
                _require(raw_val == signed_record_raw, D.REFUSED_DIGEST, "commit_puts record bytes mismatch")
                saw_rec = True
            elif kind == "admit" and suf.startswith(cap_prefix):
                OA.verify_validator_quorum(self.ro, OA.DOMAIN_CAPABILITY_PAGE, cbor.decode(raw_val))
            else:
                raise DynError(D.REFUSED_BINDING, f"unexpected commit_puts suffix {suf!r}")
            out.append([suf, val_b64])
        if not saw_rec:
            out.append(default_puts[0])
        return out

    def _validate_batch_commit_puts(
        self,
        *,
        items_records: Sequence[tuple[str, bytes]],
        commit_puts_b64: Sequence[Sequence[str]] | None,
    ) -> list[list[str]]:
        """Validate roll-forward commit puts for an ``admit_batch`` log entry."""
        expected_by_suffix: dict[str, bytes] = {
            S.rest(OA.PREFIX_ADMIT, pid): raw for pid, raw in items_records
        }
        allowed_cap_prefixes = tuple(f"{OA.PREFIX_CAP_PAGE}/{pid}/" for pid, _ in items_records)
        if not commit_puts_b64:
            return [[suf, base64.b64encode(raw).decode("ascii")] for suf, raw in expected_by_suffix.items()]
        _require(len(commit_puts_b64) <= 64 * len(items_records), D.REFUSED_BINDING, "too many batch commit_puts")
        out: list[list[str]] = []
        seen_recs: set[str] = set()
        for item in commit_puts_b64:
            _require(
                isinstance(item, (list, tuple)) and len(item) == 2
                and isinstance(item[0], str) and isinstance(item[1], str),
                D.REFUSED_BINDING,
                "malformed commit_puts entry",
            )
            suf, val_b64 = str(item[0]), str(item[1])
            raw_val = base64.b64decode(val_b64)
            if suf in expected_by_suffix:
                _require(raw_val == expected_by_suffix[suf], D.REFUSED_DIGEST, "batch commit_puts record mismatch")
                seen_recs.add(suf)
            elif any(suf.startswith(pref) for pref in allowed_cap_prefixes):
                OA.verify_validator_quorum(self.ro, OA.DOMAIN_CAPABILITY_PAGE, cbor.decode(raw_val))
            else:
                raise DynError(D.REFUSED_BINDING, f"unexpected batch commit_puts suffix {suf!r}")
            out.append([suf, val_b64])
        for suf, raw in expected_by_suffix.items():
            if suf not in seen_recs:
                out.append([suf, base64.b64encode(raw).decode("ascii")])
        return out

    def sign_log_entry_request(
        self,
        *,
        source_key: str,
        signed_record_raw: bytes | None = None,
        log_entry_payload_cbor: bytes = b"",
        commit_puts_b64: Sequence[Sequence[str]] | None = None,
        signed_records_raw: Sequence[bytes] | None = None,
    ) -> dict[str, Any]:
        """Phase 1 (PREPARE): independently verify record(s) + log chain and persist prepared entry (H2/N1/N5)."""
        try:
            now_ms = int(self.clock())
            le_payload = cbor.decode(log_entry_payload_cbor)
            _require(type(le_payload) is dict, D.REFUSED_BINDING, "malformed log entry payload")
            kind = le_payload.get("entry_kind")
            _require(kind in ("admit", "revoke", "admit_batch"), D.REFUSED_BINDING, "invalid entry_kind")
            if kind == "admit_batch":
                expected_keys = {"v", "binding", "seq", "prev_digest", "entry_kind", "items", "timestamp_ms"}
            else:
                expected_keys = {
                    "v", "binding", "seq", "prev_digest", "entry_kind",
                    "participant_id", "record_digest", "min_incarnation", "record_seq", "timestamp_ms",
                }
            _require(set(le_payload) == expected_keys, D.REFUSED_BINDING, "malformed log entry payload")
            if kind == "revoke":
                if not self.revoke_limiter.allow(f"le:{source_key}"):
                    raise DynError(D.RATE_LIMITED, "validator signer revoke log-entry rate limit exceeded")
            _require(type(le_payload["v"]) is int and le_payload["v"] == 1, D.REFUSED_BINDING, "log entry v must be 1")
            _require(le_payload["binding"] == S.binding_of(self.ro), D.REFUSED_BINDING, "log entry binding mismatch")
            le_ts = le_payload["timestamp_ms"]
            _require(
                type(le_ts) is int and abs(le_ts - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "log entry timestamp_ms outside signer clock skew window",
            )

            store_seq, store_digest, working_log, _head_present = self._verified_store_log_state()
            expected_seq = store_seq + 1
            _require(
                type(le_payload["seq"]) is int and le_payload["seq"] == expected_seq,
                D.REFUSED_DIGEST,
                f"log entry seq {le_payload['seq']!r} != expected next seq {expected_seq}",
            )
            _require(
                le_payload["prev_digest"] == store_digest,
                D.REFUSED_DIGEST,
                "log entry prev_digest disagrees with signer's verified head digest",
            )

            if kind == "admit_batch":
                items = le_payload["items"]
                _require(
                    type(items) is list and 1 <= len(items) <= OA.MAX_ADMIT_BATCH_SIZE,
                    D.REFUSED_BINDING,
                    "invalid admit_batch items",
                )
                _require(
                    signed_records_raw is not None and len(signed_records_raw) == len(items),
                    D.REFUSED_BINDING,
                    "signed_records_raw must match admit_batch items length",
                )
                seen_pids: set[str] = set()
                items_records: list[tuple[str, bytes]] = []
                for it, rec_raw_item in zip(items, signed_records_raw):
                    _require(
                        type(it) is dict and set(it) == {"participant_id", "record_digest", "record_seq"},
                        D.REFUSED_BINDING,
                        "malformed admit_batch item",
                    )
                    pid = str(it["participant_id"])
                    _require(ids.is_hex64(pid) and pid not in seen_pids, D.REFUSED_BINDING, "invalid/duplicate batch pid")
                    seen_pids.add(pid)
                    rec_bytes = bytes(rec_raw_item)
                    _require(
                        it["record_digest"] == ids.sha256(rec_bytes),
                        D.REFUSED_DIGEST,
                        "admit_batch item record_digest mismatch",
                    )
                    rec_doc = OA.verify_admission_record(
                        rec_bytes, run_object=self.ro, participant_id=pid, now_ms=now_ms, check_expiry=True,
                    )
                    prev_rseq = int((working_log.get(pid) or {}).get("record_seq", 0))
                    rec_rseq = rec_doc.get("record_seq")
                    _require(
                        type(rec_rseq) is int and rec_rseq == prev_rseq + 1 and it["record_seq"] == rec_rseq,
                        D.REFUSED_BINDING,
                        f"admit_batch record_seq {rec_rseq!r} != expected {prev_rseq + 1}",
                    )
                    items_records.append((pid, rec_bytes))
                validated_puts = self._validate_batch_commit_puts(
                    items_records=items_records, commit_puts_b64=commit_puts_b64,
                )
            else:
                _require(
                    isinstance(signed_record_raw, (bytes, bytearray)) and bool(signed_record_raw),
                    D.REFUSED_BINDING,
                    "signed_record_raw required for log entry signing",
                )
                pid = str(le_payload["participant_id"])
                _require(ids.is_hex64(pid), D.REFUSED_BINDING, "invalid participant_id")
                rec_bytes = bytes(signed_record_raw)
                actual_digest = ids.sha256(rec_bytes)
                _require(
                    le_payload["record_digest"] == actual_digest,
                    D.REFUSED_DIGEST,
                    "log entry record_digest does not match signed_record_raw",
                )
                if kind == "admit":
                    rec_doc = OA.verify_admission_record(
                        rec_bytes, run_object=self.ro, participant_id=pid, now_ms=now_ms, check_expiry=True,
                    )
                    prev_rseq = int((working_log.get(pid) or {}).get("record_seq", 0))
                    rec_rseq = rec_doc.get("record_seq")
                    _require(
                        type(rec_rseq) is int and rec_rseq == prev_rseq + 1,
                        D.REFUSED_BINDING,
                        f"admit record_seq {rec_rseq!r} != expected {prev_rseq + 1}",
                    )
                    _require(le_payload["record_seq"] == rec_rseq, D.REFUSED_BINDING, "log entry record_seq mismatch")
                    _require(le_payload["min_incarnation"] == 0, D.REFUSED_BINDING, "admit log entry min_incarnation must be 0")
                else:
                    rev_doc = OA.verify_revocation_record(rec_bytes, run_object=self.ro, participant_id=pid)
                    _require(
                        le_payload["min_incarnation"] == int(rev_doc["min_incarnation"]),
                        D.REFUSED_BINDING,
                        "revoke log entry min_incarnation mismatch",
                    )
                    _require(le_payload["record_seq"] == 0, D.REFUSED_BINDING, "revoke log entry record_seq must be 0")

                validated_puts = self._validate_commit_puts(
                    kind=kind, pid=pid, signed_record_raw=rec_bytes, commit_puts_b64=commit_puts_b64,
                )
            canon_le_cbor = cbor.encode(le_payload)
            payload_digest = ids.sha256(canon_le_cbor)
            payload_digest_hex = payload_digest.hex()

            with self._lock:
                prev_committed = self._signed_entries_by_seq.get(expected_seq)
                if prev_committed is not None and prev_committed != payload_digest:
                    raise DynError(D.REFUSED_DIGEST, f"equivocation: already signed different log entry at seq {expected_seq}")
                if (expected_seq, payload_digest_hex) in self._aborted_entries:
                    raise DynError(D.REFUSED_DIGEST, f"entry at seq {expected_seq} was aborted by quorum")
                if self._prepared is not None:
                    pseq = int(self._prepared["seq"])
                    if pseq != expected_seq:
                        raise DynError(
                            D.REFUSED_DIGEST,
                            f"PREPARED_CONFLICT: signer holds prepared seq {pseq} != requested seq {expected_seq}",
                        )
                    if str(self._prepared["entry_payload_digest_hex"]) != payload_digest_hex:
                        raise DynError(
                            D.REFUSED_DIGEST,
                            f"PREPARED_CONFLICT: already prepared different log entry at seq {expected_seq} "
                            f"(state={self._prepared['state']})",
                        )
                    if bool(self._prepared.get("abort_voted", False)):
                        raise DynError(D.REFUSED_DIGEST, f"prepared entry at seq {expected_seq} is abort-voted")
                    # Idempotent re-sign of the EXACT SAME entry digest at seq N!
                    if not self._prepared.get("commit_puts_b64"):
                        self._prepared["commit_puts_b64"] = validated_puts
                        self._persist_signer_state_locked()
                    return {
                        "ok": True,
                        "validator_id": self.validator_id,
                        "log_entry_sig_b64": str(self._prepared["entry_sig_b64"]),
                        "idempotent_replay": True,
                    }

                le_sig = OA.sign_partial(OA.DOMAIN_LOG_ENTRY, le_payload, validator_seed=self._seed)
                le_sig_b64 = base64.b64encode(le_sig).decode("ascii")
                self._prepared = {
                    "seq": expected_seq,
                    "state": "prepared",
                    "prev_digest_hex": store_digest.hex(),
                    "entry_payload_digest_hex": payload_digest_hex,
                    "entry_payload_cbor_b64": base64.b64encode(canon_le_cbor).decode("ascii"),
                    "entry_sig_b64": le_sig_b64,
                    "commit_puts_b64": validated_puts,
                    "signed_log_entry_b64": None,
                    "head_payload_digest_hex": None,
                    "head_digest_hex": None,
                    "head_payload_cbor_b64": None,
                    "head_sig_b64": None,
                    "abort_voted": False,
                    "abort_digest_hex": None,
                    "prepared_at_ms": now_ms,
                }
                self._persist_signer_state_locked()

            return {
                "ok": True,
                "validator_id": self.validator_id,
                "log_entry_sig_b64": le_sig_b64,
            }
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def sign_log_head_request(
        self,
        *,
        source_key: str,
        log_head_payload_cbor: bytes,
        signed_log_entry_raw: bytes | None = None,
        commit_puts_b64: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Phase 2 (COMMIT-SIGN): verify log entry + recompute head/root/counts and persist commit_signed (H2/N1)."""
        try:
            now_ms = int(self.clock())
            lh_payload = cbor.decode(log_head_payload_cbor)
            expected_keys = {
                "v", "binding", "seq", "head_digest", "state_root",
                "admitted_count", "revoked_count", "updated_at_ms",
            }
            _require(
                type(lh_payload) is dict and set(lh_payload) == expected_keys,
                D.REFUSED_BINDING,
                "malformed log head payload",
            )
            _require(type(lh_payload["v"]) is int and lh_payload["v"] == 1, D.REFUSED_BINDING, "log head v must be 1")
            _require(lh_payload["binding"] == S.binding_of(self.ro), D.REFUSED_BINDING, "log head binding mismatch")
            upd_ts = lh_payload["updated_at_ms"]
            _require(
                type(upd_ts) is int and abs(upd_ts - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "log head updated_at_ms outside signer clock skew window",
            )
            target_seq = lh_payload["seq"]
            _require(type(target_seq) is int and target_seq >= 0, D.REFUSED_BINDING, "invalid log head seq")

            store_seq, store_digest, working_log, head_present = self._verified_store_log_state()
            entry_payload_digest_hex: str | None = None
            le_bytes: bytes | None = None
            entry_doc: dict[str, Any] | None = None
            if target_seq == 0:
                _require(not head_present and store_seq == 0, D.REFUSED_DIGEST, "cannot sign seq=0 log head when log exists")
                if self.reader is not None:
                    _require(not self.reader._has_any_log_entry(), D.REFUSED_DIGEST, "cannot sign seq=0 head when log entries exist")
                expected_head_digest = OA.ZERO_DIGEST
                expected_root = OA.compute_log_state_root({})
                expected_adm, expected_rev = 0, 0
            else:
                _require(
                    target_seq == store_seq + 1,
                    D.REFUSED_DIGEST,
                    f"log head seq {target_seq} != expected next seq {store_seq + 1}",
                )
                _require(
                    isinstance(signed_log_entry_raw, (bytes, bytearray)) and bool(signed_log_entry_raw),
                    D.REFUSED_BINDING,
                    "signed_log_entry_raw required for non-zero log head signing",
                )
                le_bytes = bytes(signed_log_entry_raw)
                entry_doc = OA.verify_log_entry(
                    le_bytes,
                    run_object=self.ro,
                    expected_seq=target_seq,
                    expected_prev_digest=store_digest,
                )
                entry_payload_digest_hex = ids.sha256(cbor.encode(entry_doc)).hex()
                OA._apply_log_entry_to_state(working_log, entry_doc)
                expected_head_digest = ids.sha256(le_bytes)
                expected_root = OA.compute_log_state_root(working_log)
                expected_adm, expected_rev = OA._state_counts(working_log)

            _require(
                lh_payload["head_digest"] == expected_head_digest,
                D.REFUSED_DIGEST,
                "log head head_digest disagrees with signer's recomputed digest",
            )
            _require(
                lh_payload["state_root"] == expected_root,
                D.REFUSED_DIGEST,
                "log head state_root disagrees with signer's recomputed state_root",
            )
            _require(
                lh_payload["admitted_count"] == expected_adm and lh_payload["revoked_count"] == expected_rev,
                D.REFUSED_DIGEST,
                "log head counts disagree with signer's recomputed counts",
            )

            canon_lh_cbor = cbor.encode(lh_payload)
            lh_payload_digest = ids.sha256(canon_lh_cbor)
            lh_payload_digest_hex = lh_payload_digest.hex()

            validated_puts: list[list[str]] | None = None
            if target_seq > 0 and commit_puts_b64 and entry_doc is not None:
                # Re-validate commit_puts against the quorum-signed log entry's record_digest(s)
                kind = str(entry_doc["entry_kind"])
                checked_puts: list[list[str]] = []
                if kind == "admit_batch":
                    exp_by_suf = {
                        S.rest(OA.PREFIX_ADMIT, str(it["participant_id"])): bytes(it["record_digest"])
                        for it in entry_doc["items"]
                    }
                    cap_prefixes = tuple(f"{OA.PREFIX_CAP_PAGE}/{str(it['participant_id'])}/" for it in entry_doc["items"])
                    for item in commit_puts_b64:
                        _require(isinstance(item, (list, tuple)) and len(item) == 2, D.REFUSED_BINDING, "malformed commit_puts")
                        suf, val_b64 = str(item[0]), str(item[1])
                        raw_val = base64.b64decode(val_b64)
                        if suf in exp_by_suf:
                            _require(ids.sha256(raw_val) == exp_by_suf[suf], D.REFUSED_DIGEST, "commit_puts record_digest mismatch")
                        elif any(suf.startswith(cp) for cp in cap_prefixes):
                            OA.verify_validator_quorum(self.ro, OA.DOMAIN_CAPABILITY_PAGE, cbor.decode(raw_val))
                        else:
                            raise DynError(D.REFUSED_BINDING, f"unexpected commit_puts suffix {suf!r}")
                        checked_puts.append([suf, val_b64])
                else:
                    pid = str(entry_doc["participant_id"])
                    exp_rec_dig = bytes(entry_doc["record_digest"])
                    rec_suffix = S.rest(OA.PREFIX_ADMIT, pid) if kind == "admit" else S.rest(OA.PREFIX_REVOKE, pid)
                    cap_prefix = f"{OA.PREFIX_CAP_PAGE}/{pid}/"
                    for item in commit_puts_b64:
                        _require(isinstance(item, (list, tuple)) and len(item) == 2, D.REFUSED_BINDING, "malformed commit_puts")
                        suf, val_b64 = str(item[0]), str(item[1])
                        raw_val = base64.b64decode(val_b64)
                        if suf == rec_suffix:
                            _require(ids.sha256(raw_val) == exp_rec_dig, D.REFUSED_DIGEST, "commit_puts record_digest mismatch")
                        elif kind == "admit" and suf.startswith(cap_prefix):
                            OA.verify_validator_quorum(self.ro, OA.DOMAIN_CAPABILITY_PAGE, cbor.decode(raw_val))
                        else:
                            raise DynError(D.REFUSED_BINDING, f"unexpected commit_puts suffix {suf!r}")
                        checked_puts.append([suf, val_b64])
                validated_puts = checked_puts

            with self._lock:
                prev_committed = self._signed_heads_by_seq.get(target_seq)
                if prev_committed is not None and prev_committed != lh_payload_digest:
                    raise DynError(D.REFUSED_DIGEST, f"equivocation: already signed different log head at seq {target_seq}")
                if target_seq < self._committed_head_seq:
                    raise DynError(D.REFUSED_DIGEST, f"cannot sign log head seq {target_seq} < committed {self._committed_head_seq}")
                if target_seq == 0:
                    lh_sig = OA.sign_partial(OA.DOMAIN_LOG_HEAD, lh_payload, validator_seed=self._seed)
                    self._signed_heads_by_seq[0] = lh_payload_digest
                    self._persist_signer_state_locked()
                    return {
                        "ok": True,
                        "validator_id": self.validator_id,
                        "log_head_sig_b64": base64.b64encode(lh_sig).decode("ascii"),
                    }

                assert entry_payload_digest_hex is not None and le_bytes is not None
                if (target_seq, entry_payload_digest_hex) in self._aborted_entries:
                    raise DynError(D.REFUSED_DIGEST, f"cannot commit-sign seq {target_seq}: entry was abort-voted/aborted")

                if self._prepared is not None:
                    pseq = int(self._prepared["seq"])
                    if pseq != target_seq:
                        raise DynError(
                            D.REFUSED_DIGEST,
                            f"PREPARED_CONFLICT: signer holds prepared seq {pseq} != head seq {target_seq}",
                        )
                    if str(self._prepared["entry_payload_digest_hex"]) != entry_payload_digest_hex:
                        raise DynError(
                            D.REFUSED_DIGEST,
                            f"PREPARED_CONFLICT: log head entry digest disagrees with prepared seq {target_seq}",
                        )
                    if bool(self._prepared.get("abort_voted", False)):
                        raise DynError(D.REFUSED_DIGEST, f"cannot commit-sign seq {target_seq}: abort already voted")
                    if self._prepared.get("state") == "commit_signed":
                        if (
                            str(self._prepared.get("head_payload_digest_hex")) == lh_payload_digest_hex
                            and str(self._prepared.get("head_digest_hex")) == expected_head_digest.hex()
                        ):
                            # Idempotent re-sign of the EXACT SAME head digest at seq N!
                            if validated_puts and not self._prepared.get("commit_puts_b64"):
                                self._prepared["commit_puts_b64"] = validated_puts
                                self._persist_signer_state_locked()
                            return {
                                "ok": True,
                                "validator_id": self.validator_id,
                                "log_head_sig_b64": str(self._prepared["head_sig_b64"]),
                                "idempotent_replay": True,
                            }
                        raise DynError(D.REFUSED_DIGEST, f"equivocation: already commit-signed different log head at seq {target_seq}")

                lh_sig = OA.sign_partial(OA.DOMAIN_LOG_HEAD, lh_payload, validator_seed=self._seed)
                lh_sig_b64 = base64.b64encode(lh_sig).decode("ascii")
                base_prep = dict(self._prepared) if self._prepared is not None else {
                    "seq": target_seq,
                    "prev_digest_hex": store_digest.hex(),
                    "entry_payload_digest_hex": entry_payload_digest_hex,
                    "entry_payload_cbor_b64": base64.b64encode(cbor.encode(entry_doc)).decode("ascii"),
                    "entry_sig_b64": None,
                    "commit_puts_b64": validated_puts or [],
                    "abort_voted": False,
                    "abort_digest_hex": None,
                    "prepared_at_ms": now_ms,
                }
                base_prep["state"] = "commit_signed"
                base_prep["signed_log_entry_b64"] = base64.b64encode(le_bytes).decode("ascii")
                base_prep["head_payload_digest_hex"] = lh_payload_digest_hex
                base_prep["head_digest_hex"] = expected_head_digest.hex()
                base_prep["head_payload_cbor_b64"] = base64.b64encode(canon_lh_cbor).decode("ascii")
                base_prep["head_sig_b64"] = lh_sig_b64
                if validated_puts:
                    base_prep["commit_puts_b64"] = validated_puts
                self._prepared = base_prep
                self._persist_signer_state_locked()

            return {
                "ok": True,
                "validator_id": self.validator_id,
                "log_head_sig_b64": lh_sig_b64,
            }
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def get_prepared_state(self) -> dict[str, Any]:
        """Return signer's verified committed head + any uncommitted prepared state (N1 recovery)."""
        store_seq, store_digest, _working, _present = self._verified_store_log_state()
        with self._lock:
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "store_seq": store_seq,
                "store_digest_hex": store_digest.hex(),
                "committed_head_seq": self._committed_head_seq,
                "committed_head_digest_hex": self._committed_head_digest.hex(),
                "prepared": (dict(self._prepared) if self._prepared is not None else None),
            }

    def sign_abort_request(self, *, abort_payload_cbor: bytes) -> dict[str, Any]:
        """Vote to abort an uncommitted Phase-1 prepared seq N (NEVER allowed after commit_signed)."""
        try:
            now_ms = int(self.clock())
            payload = cbor.decode(abort_payload_cbor)
            expected_keys = {
                "v", "binding", "seq", "prev_digest", "prepared_entry_digest", "reason", "aborted_at_ms",
            }
            _require(type(payload) is dict and set(payload) == expected_keys, D.REFUSED_BINDING, "malformed abort payload")
            _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "abort v must be 1")
            _require(payload["binding"] == S.binding_of(self.ro), D.REFUSED_BINDING, "abort binding mismatch")
            ab_ts = payload["aborted_at_ms"]
            _require(
                type(ab_ts) is int and abs(ab_ts - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "abort aborted_at_ms outside signer clock skew window",
            )
            target_seq = payload["seq"]
            _require(type(target_seq) is int and target_seq >= 1, D.REFUSED_BINDING, "invalid abort seq")
            prep_dig = payload["prepared_entry_digest"]
            _require(type(prep_dig) is bytes and len(prep_dig) == 32, D.REFUSED_BINDING, "invalid prepared_entry_digest")

            store_seq, store_digest, _working, _present = self._verified_store_log_state()
            _require(
                target_seq == store_seq + 1,
                D.REFUSED_DIGEST,
                f"cannot abort seq {target_seq}: committed store head is at seq {store_seq} (expected {target_seq - 1})",
            )
            _require(
                payload["prev_digest"] == store_digest,
                D.REFUSED_DIGEST,
                "abort prev_digest does not match current committed store head",
            )

            prep_dig_hex = prep_dig.hex()
            abort_dig_hex = ids.sha256(cbor.encode(payload)).hex()
            with self._lock:
                if self._prepared is not None and int(self._prepared["seq"]) == target_seq:
                    if self._prepared.get("state") == "commit_signed":
                        raise DynError(
                            D.REFUSED_DIGEST,
                            f"cannot abort seq {target_seq}: signer already commit-signed log head (must roll forward)",
                        )
                    if str(self._prepared["entry_payload_digest_hex"]) == prep_dig_hex:
                        self._prepared["abort_voted"] = True
                        self._prepared["abort_digest_hex"] = abort_dig_hex
                self._remember_abort_locked(target_seq, prep_dig_hex)
                self._persist_signer_state_locked()

            abort_sig = OA.sign_partial(OA.DOMAIN_LOG_ABORT, payload, validator_seed=self._seed)
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "abort_sig_b64": base64.b64encode(abort_sig).decode("ascii"),
            }
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def apply_abort_request(self, *, signed_abort_raw: bytes) -> dict[str, Any]:
        """Abandon uncommitted prepared seq N ONLY against verified proof (store at N-1 + quorum-signed abort)."""
        try:
            store_seq, store_digest, _working, _present = self._verified_store_log_state()
            abort_doc, signers = OA.verify_log_abort(
                bytes(signed_abort_raw),
                run_object=self.ro,
                expected_seq=store_seq + 1,
                expected_prev_digest=store_digest,
            )
            ab_seq = int(abort_doc["seq"])
            prep_dig_hex = bytes(abort_doc["prepared_entry_digest"]).hex()
            with self._lock:
                if self._prepared is not None and int(self._prepared["seq"]) == ab_seq:
                    # A quorum-signed abort record for this exact entry is proof that a quorum of
                    # signers will never commit-sign it, so its head can never reach a quorum.
                    # That holds whether this signer only prepared the entry or also commit-signed
                    # its head, so both states may be abandoned against the record. This signer
                    # still never VOTES to abort what it commit-signed (sign_abort_request).
                    if str(self._prepared["entry_payload_digest_hex"]) == prep_dig_hex:
                        self._prepared = None
                self._remember_abort_locked(ab_seq, prep_dig_hex)
                self._persist_signer_state_locked()
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "aborted_seq": ab_seq,
                "quorum_signers": list(signers),
            }
        except DynError:
            with self._lock:
                self._refused += 1
            raise

    def confirm_commit(self) -> dict[str, Any]:
        """Verify committed store head and promote any matching prepared state to committed (N1/H3)."""
        store_seq, store_digest, _working, _present = self._verified_store_log_state()
        with self._lock:
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "committed_head_seq": self._committed_head_seq,
                "committed_head_digest_hex": self._committed_head_digest.hex(),
                "store_seq": store_seq,
                "store_digest_hex": store_digest.hex(),
            }

    def _active_relay_ids_for_seats(self) -> list[str]:
        """Relay ids ACTIVE and PROVEN in the committed relay set, read from this validator's own control store client."""
        from mesh.runtime import trunk_seats as _seats

        store = getattr(self, "store", None) or getattr(self, "_store", None)
        _require(store is not None, D.RETRY_UNAVAILABLE, "this signer has no control store to check trunk seats against")
        # only relays whose row is PROVEN (probe receipts of a validator quorum, or the address the
        # run seals for the key): a row any holder of the store's credentials wrote is not "active"
        return sorted(_seats.endpoints_of(_seats.read_verified_relays(store, self.ro)))

    def sign_home_map_request(self, *, source_key: str, home_map_payload_cbor: bytes) -> dict[str, Any]:
        """Verify and partially sign a dynamic trunk home-map update using ONLY this validator's seed (Item 7)."""
        from mesh.runtime.trunk_home_map import DOMAIN_TRUNK_HOME_MAP

        if not self.revoke_limiter.allow(f"hm:{source_key}"):
            with self._lock:
                self._refused += 1
            raise DynError(D.RATE_LIMITED, "validator signer home-map rate limit exceeded")
        try:
            now_ms = int(self.clock())
            payload = cbor.decode(home_map_payload_cbor)
            req_keys = {"v", "run_id", "run_genesis_id", "lineage_id", "epoch", "home_map", "issued_at_ms"}
            opt_keys = {"active_homes"}
            from mesh.runtime import trunk_seats as _seats
            if _seats.enabled(self.ro):
                # sealed relay_ids: the record must also say which relay key holds each trunk seat, and
                # this validator signs a seat over only to a relay ACTIVE in the committed relay set
                opt_keys = opt_keys | {"seats"}
                _require("seats" in payload if type(payload) is dict else False, D.REFUSED_BINDING,
                         "home_map payload must carry seats (sealed relay_ids)")
                _seats.check_seats(self.ro, payload["seats"], active_ids=self._active_relay_ids_for_seats())
            _require(
                type(payload) is dict and req_keys <= set(payload) <= (req_keys | opt_keys),
                D.REFUSED_BINDING,
                "malformed home_map payload",
            )
            _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "home_map v must be 1")
            for k in ("run_id", "run_genesis_id", "lineage_id"):
                _require(str(payload[k]) == str(self.ro[k]), D.REFUSED_BINDING, f"home_map {k} mismatch")
            ep = payload["epoch"]
            _require(type(ep) is int and ep >= 1, D.REFUSED_BINDING, "invalid home_map epoch")
            ts = payload["issued_at_ms"]
            _require(
                type(ts) is int and abs(ts - now_ms) <= OA.MAX_CLOCK_SKEW_MS,
                D.REFUSED_BINDING,
                "home_map issued_at_ms outside signer clock skew window",
            )
            raw_map = payload["home_map"]
            _require(isinstance(raw_map, dict) and bool(raw_map), D.REFUSED_BINDING, "empty home_map")
            parsed_ids: set[int] = set()
            for fk, fv in raw_map.items():
                fid = int(fk)
                _require(str(fid) == str(fk) and fid not in parsed_ids, D.REFUSED_BINDING, f"invalid fragment key {fk!r}")
                _require(isinstance(fv, str) and bool(fv.strip()), D.REFUSED_BINDING, f"invalid endpoint for fragment {fk!r}")
                parsed_ids.add(fid)
            _require(parsed_ids == set(range(len(parsed_ids))), D.REFUSED_BINDING, "home_map must cover 0..n_fragments-1")
            if "active_homes" in payload:
                ah = payload["active_homes"]
                _require(
                    isinstance(ah, list) and all(isinstance(x, str) and bool(x.strip()) for x in ah),
                    D.REFUSED_BINDING,
                    "invalid active_homes",
                )
            # A validator signs a home only at a relay the run seals (the standalone signer of
            # mesh/runtime/trunk_home_map.py has always refused others; verifiers refuse them too).
            _lth = self.ro.get("legacy_trunk_home")
            _sealed_relays = _lth.get("relays") if isinstance(_lth, dict) else None
            if isinstance(_sealed_relays, list) and _sealed_relays:
                _allowed = {str(x).strip() for x in _sealed_relays if str(x).strip()}
                _require(all(str(v).strip() in _allowed for v in raw_map.values()), D.REFUSED_BINDING,
                         "home_map endpoint outside the sealed relay set")
                _require(all(str(x).strip() in _allowed for x in payload.get("active_homes", [])), D.REFUSED_BINDING,
                         "active_homes endpoint outside the sealed relay set")

            payload_digest = ids.sha256(cbor.encode(payload))
            with self._lock:
                if ep < self._last_signed_home_map_epoch:
                    raise DynError(
                        D.REFUSED_DIGEST,
                        f"home_map epoch {ep} < last signed epoch {self._last_signed_home_map_epoch}",
                    )
                if ep == self._last_signed_home_map_epoch and self._last_signed_home_map_digest != payload_digest:
                    raise DynError(
                        D.REFUSED_DIGEST,
                        f"equivocation: already signed different home_map at epoch {ep}",
                    )
                sig = OA.sign_partial(DOMAIN_TRUNK_HOME_MAP, payload, validator_seed=self._seed)
                self._last_signed_home_map_epoch = ep
                self._last_signed_home_map_digest = payload_digest
                self._persist_signer_state_locked()
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "epoch": ep,
                "home_map_sig_b64": base64.b64encode(sig).decode("ascii"),
            }
        except DynError:
            with self._lock:
                self._refused += 1
            raise


SIGNER_LANE_HEADER = "X-Mesh-Signer-Lane"


class ValidatorSignerHTTPServer(_BoundedThreadingHTTPServer):
    """Classes: "revoke" (the revocation signature, and the log signatures the coordinator sends on its
    revocation lane), "sign" (every other signed request), "other" (/healthz, /stats). The lane header
    is the caller's word and needs no trust: a request nobody signed is refused in whichever class it
    names, and one address holds at most REVOKE_PER_ADDR places of the revocation class, so callers
    with no key cannot fill it against the coordinator, which calls from its own address."""

    REVOKE_WORKERS = 8
    REVOKE_PER_ADDR = 8
    OTHER_WORKERS = 4
    POST_PATHS = frozenset((
        "/sign-admit", "/sign-admit-batch", "/sign-revoke", "/sign-log-entry", "/sign-log-head",
        "/prepared-state", "/sign-abort", "/apply-abort", "/confirm-commit", "/sign-home-map",
        "/attest-challenge", "/attest-evidence"))

    def __init__(self, server_address: tuple[str, int], signer: ValidatorSigner, *, max_workers: int = 64,
                 role: str = "all") -> None:
        # role "all": one listener for everything (as before). With a revocation listener configured the
        # service runs two instances: "public" (never classes anything as revocation: /sign-revoke is
        # answered 404 at the headers and the lane header is not believed) and "revocation" (takes the
        # revocation signature and the coordinator's revocation lane, and nothing else).
        if role not in self.LISTENER_ROLES:
            raise ValueError(f"unknown listener role {role!r}")
        self.role = role
        self.signer = signer
        super().__init__(server_address, _ValidatorSignerHandler, max_workers=max_workers)
        self._revoke_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.REVOKE_WORKERS, thread_name_prefix="sign-revoke")
        self._other_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.OTHER_WORKERS, thread_name_prefix="sign-other")
        default = self._classes["default"]
        with self._class_lock:
            self._classes = {
                "sign": default,
                "revoke": _RequestClass("revoke", self._revoke_pool, 32 * self.REVOKE_WORKERS,
                                        self.REVOKE_PER_ADDR, self.max_body_bytes),
                "other": _RequestClass("other", self._other_pool, 16 * self.OTHER_WORKERS, 8, 0),
            }
            default.name = "sign"

    def _request_class(self, method: str, path: str, headers: Sequence[bytes] = ()) -> str | None:
        if method == "GET":
            return "other" if path in ("/healthz", "/stats") else None
        if method == "POST" and path == VALIDATOR_SET_PATH:
            # Only in a run that seals validator rotation (the signer then holds a link signer), and never
            # on the revocation listener; otherwise the path does not exist: 404 at the headers, no body read.
            return "sign" if (getattr(self.signer, "link_signer", None) is not None and self.role != "revocation") else None
        if method == "POST" and path == HEAD_SIGNER_PATH:
            from mesh.control import head_signer_order as _HSO
            return "sign" if (_HSO.gate(getattr(self.signer, "ro", None)) and self.role != "revocation") else None
        if method == "POST" and path.startswith("/v1/content-key/"):
            # sealed transport_security.content_keys only (signer.content_keys is None without it: 404 as before)
            _ck = getattr(self.signer, "content_keys", None)
            return "sign" if (_ck is not None and path in _ck.PATHS and self.role != "revocation") else None
        if method != "POST" or path not in self.POST_PATHS:
            return None
        lane = "sign"
        if path == "/sign-revoke":
            lane = "revoke"
        else:
            want = SIGNER_LANE_HEADER.lower().encode("ascii")
            for line in headers:
                name, _sep, value = line.partition(b":")
                if name.strip().lower() == want:
                    lane = "revoke" if value.strip() == b"revoke" else "sign"
                    break
        if self.role == "public":
            # revocation has its own listener: nothing sent here reaches revocation code or its class
            return None if path == "/sign-revoke" else "sign"
        if self.role == "revocation":
            return "revoke" if lane == "revoke" else None
        return lane


# Sealed validator_quorum.rotation only: the next link of the validator set, asked by the operator's command
# (mesh.control.validator_set rotate). The caller's proof is the OPERATOR KEY's signature over exactly the
# link asked for (the run's operator key, legacy_trunk_home.halt_resume_pubkey), checked before anything
# else the caller brought is read; it is not a coordinator call and carries no coordinator signature.
VALIDATOR_SET_PATH = "/sign-validator-set"
VALIDATOR_SET_MAX_BODY = 4 * 1024 * 1024
HEAD_SIGNER_PATH = "/sign-head-signer"


class _ValidatorSignerHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Mapping[str, Any], *, req_nonce: bytes | None = None) -> None:
        _said_hooks.http_refused(self.server, code, obj, self.client_address[0])
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        auth_headers: dict[str, str] = {}
        if req_nonce is not None:
            signer: ValidatorSigner = self.server.signer  # type: ignore[attr-defined]
            auth_headers = OA.sign_signer_rpc_response(
                run_object=signer.ro,
                validator_id=signer.validator_id,
                validator_seed=signer._seed,
                path=self.path,
                status_code=code,
                req_nonce=req_nonce,
                body_bytes=raw,
            )
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for relay_b, hv in auth_headers.items():
                self.send_header(relay_b, hv)
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/healthz", "/stats"):
            self._send_json(200, {"ok": True, **self.server.signer.stats()})  # type: ignore[attr-defined]
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if getattr(self.server, "_closing", False):
            self.close_connection = True
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = -1
        if length <= 0 or length > 8 * 1024 * 1024:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"})
            return
        raw_body = self.rfile.read(length)
        signer: ValidatorSigner = self.server.signer  # type: ignore[attr-defined]
        req_nonce: bytes | None = None
        if self.path == VALIDATOR_SET_PATH:
            link_signer = getattr(signer, "link_signer", None)
            if link_signer is None or length > VALIDATOR_SET_MAX_BODY:
                self._send_json(404 if link_signer is None else 400, {"ok": False, "error": "not_found" if link_signer is None else "too_large"})
                return
            try:
                answer = link_signer.handle_http(json.loads(raw_body.decode("utf-8")))
            except DynError as exc:
                with signer._lock:
                    signer._refused += 1
                self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 - not a request of this endpoint
                self._send_json(400, {"ok": False, "error": f"bad_request: {type(exc).__name__}"})
                return
            self._send_json(200, answer)
            return
        if self.path == HEAD_SIGNER_PATH:
            from mesh.control import head_signer_order as _HSO
            if not _HSO.gate(signer.ro) or length > VALIDATOR_SET_MAX_BODY:
                self._send_json(404 if not _HSO.gate(signer.ro) else 400, {"ok": False, "error": "not_found"})
                return
            try:
                doc = json.loads(raw_body.decode("utf-8"))
                body_bytes = base64.b64decode(str(doc["order_body_cbor_b64"]))
                order_body = _HSO.HEAD_SIGNER_ORDER_SCHEMA.decode(body_bytes)
                op_raw = doc.get("operator") or {}
                op_sig = {
                    "pubkey": bytes.fromhex(str(op_raw["pubkey_hex"])),
                    "sig": bytes.fromhex(str(op_raw["sig_hex"])),
                }
                root_pub = bytes(getattr(signer, "root_pubkey", b"") or b"")
                _HSO.verify_order_operator_sig(order_body, op_sig, run_object=signer.ro, root_pubkey=root_pub)
                sig = _HSO.sign_order_validator(order_body, signer._seed)
            except DynError as exc:
                with signer._lock:
                    signer._refused += 1
                self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"ok": False, "error": f"bad_request: {type(exc).__name__}"})
                return
            self._send_json(200, {"ok": True, "validator_id": signer.validator_id, "sig_hex": sig.hex()})
            return
        try:
            now_ms = int(signer.clock())
            peer_pub, req_nonce = OA.verify_signer_rpc_request(
                run_object=signer.ro,
                headers=self.headers,
                method="POST",
                path=self.path,
                body_bytes=raw_body,
                now_ms=now_ms,
                allow_operator_keys=(self.path == "/sign-home-map"),
            )
            _require(
                signer._rpc_replay.check_and_record((peer_pub, req_nonce), now_ms),
                D.REFUSED_AUTH,
                "replayed coordinator rpc request refused",
            )
            if hasattr(self.request, "authenticated"):
                self.request.authenticated = True     # this connection's idle time is the last to be reclaimed
        except DynError as exc:
            with signer._lock:
                signer._refused += 1
            self._send_json(
                403,
                {"ok": False, "status": exc.status.name, "error": str(exc)},
                req_nonce=req_nonce,
            )
            return
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "invalid_json"}, req_nonce=req_nonce)
            return
        # Rate-limit strictly by the cryptographically authenticated peer key (NEVER caller-supplied body keys).
        peer_key = f"peer:{peer_pub.hex()[:24]}"
        try:
            if self.path.startswith("/attest-"):     # sealed attestation only (mesh.control.attestation_service)
                return self._send_json(200, _attest_service().signer_http(signer, self.path, req), req_nonce=req_nonce)
            _ck = getattr(signer, "content_keys", None)
            if _ck is not None and self.path in _ck.PATHS:
                # epoch content keys: this validator's share holder (the caller is the coordinator, verified above)
                _code, _res = _ck.handle_json(self.path, req)
                self._send_json(_code, _res, req_nonce=req_nonce)
                return
            if self.path == "/sign-admit":
                page_map = {
                    str(k): base64.b64decode(v)
                    for k, v in (req.get("page_payloads_b64") or {}).items()
                }
                res = signer.sign_admit_request(
                    source_key=peer_key,
                    admission_request_raw=base64.b64decode(req["admission_request_b64"]),
                    record_payload_cbor=base64.b64decode(req["record_payload_b64"]),
                    page_payloads_cbor=page_map,
                    log_entry_payload_cbor=(
                        base64.b64decode(req["log_entry_payload_b64"])
                        if req.get("log_entry_payload_b64")
                        else None
                    ),
                    log_head_payload_cbor=(
                        base64.b64decode(req["log_head_payload_b64"])
                        if req.get("log_head_payload_b64")
                        else None
                    ),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-admit-batch":
                res = signer.sign_admit_batch_request(
                    source_key=peer_key,
                    items=req.get("items") or [],
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-revoke":
                rev_req_b64 = req.get("revoke_request_b64")
                if not rev_req_b64:
                    raise DynError(D.REFUSED_AUTH, "signed revoke_request_b64 required")
                res = signer.sign_revoke_request(
                    source_key=peer_key,
                    revoke_request_raw=base64.b64decode(rev_req_b64),
                    revoke_payload_cbor=base64.b64decode(req["revoke_payload_b64"]),
                    log_entry_payload_cbor=(
                        base64.b64decode(req["log_entry_payload_b64"])
                        if req.get("log_entry_payload_b64")
                        else None
                    ),
                    log_head_payload_cbor=(
                        base64.b64decode(req["log_head_payload_b64"])
                        if req.get("log_head_payload_b64")
                        else None
                    ),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-log-entry":
                res = signer.sign_log_entry_request(
                    source_key=peer_key,
                    signed_record_raw=(
                        base64.b64decode(req["signed_record_b64"])
                        if req.get("signed_record_b64")
                        else None
                    ),
                    signed_records_raw=(
                        [base64.b64decode(x) for x in req["signed_records_b64"]]
                        if req.get("signed_records_b64") is not None
                        else None
                    ),
                    log_entry_payload_cbor=base64.b64decode(req["log_entry_payload_b64"]),
                    commit_puts_b64=req.get("commit_puts_b64"),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-log-head":
                res = signer.sign_log_head_request(
                    source_key=peer_key,
                    log_head_payload_cbor=base64.b64decode(req["log_head_payload_b64"]),
                    signed_log_entry_raw=(
                        base64.b64decode(req["signed_log_entry_b64"])
                        if req.get("signed_log_entry_b64")
                        else None
                    ),
                    commit_puts_b64=req.get("commit_puts_b64"),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/prepared-state":
                res = signer.get_prepared_state()
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-abort":
                res = signer.sign_abort_request(
                    abort_payload_cbor=base64.b64decode(req["abort_payload_b64"]),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/apply-abort":
                res = signer.apply_abort_request(
                    signed_abort_raw=base64.b64decode(req["signed_abort_b64"]),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/confirm-commit":
                res = signer.confirm_commit()
                self._send_json(200, res, req_nonce=req_nonce)
                return
            if self.path == "/sign-home-map":
                res = signer.sign_home_map_request(
                    source_key=peer_key,
                    home_map_payload_cbor=base64.b64decode(req["home_map_payload_b64"]),
                )
                self._send_json(200, res, req_nonce=req_nonce)
                return
            self._send_json(404, {"ok": False, "error": "not_found"}, req_nonce=req_nonce)
        except DynError as exc:
            code = 429 if exc.status == D.RATE_LIMITED else 403
            self._send_json(code, {"ok": False, "status": exc.status.name, "error": str(exc)}, req_nonce=req_nonce)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)}, req_nonce=req_nonce)


def collect_quorum_home_map_signature(
    *,
    run_object: Mapping[str, Any],
    home_map_payload: Mapping[str, Any],
    validator_urls: Sequence[str],
    caller_seed: bytes,
    rpc_timeout_s: float = 2.0,
    signer_tls: "_SignerTLS | None" = None,
) -> bytes:
    """Collect per-validator signatures over authenticated ``/sign-home-map`` and assemble a quorum CBOR envelope (Item 7)."""
    import http.client
    from urllib.parse import urlparse
    from mesh.runtime.backbone import tls as _btls
    from mesh.runtime.trunk_home_map import DOMAIN_TRUNK_HOME_MAP

    ro = dict(run_object)
    _btls.enforce_admission_tls_urls(list(validator_urls), what="validator signer", run_object=ro)
    vmap, threshold, _policy = OA.validator_map(ro)
    payload_cbor = cbor.encode(dict(home_map_payload))
    body_bytes = json.dumps({"home_map_payload_b64": base64.b64encode(payload_cbor).decode("ascii")}).encode("utf-8")
    eff_timeout = max(0.2, float(rpc_timeout_s))

    def _call_one(url: str) -> tuple[str | None, bytes | None, str | None]:
        parsed = urlparse(str(url).rstrip("/"))
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        req_nonce = os.urandom(16)
        auth_hdrs = OA.sign_signer_rpc_request(
            run_object=ro,
            coordinator_seed=bytes(caller_seed),
            method="POST",
            path="/sign-home-map",
            body_bytes=body_bytes,
            ts_ms=int(time.time_ns() // 1_000_000),
            nonce=req_nonce,
        )
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            **auth_hdrs,
        }
        conn = None
        try:
            conn = _signer_connection(parsed.scheme, host, port, eff_timeout, signer_tls)
            conn.request("POST", "/sign-home-map", body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
            verified_vid = OA.verify_signer_rpc_response(
                run_object=ro,
                headers=resp.headers,
                path="/sign-home-map",
                status_code=resp.status,
                expected_req_nonce=req_nonce,
                body_bytes=raw_bytes,
            )
            if resp.status != 200:
                return None, None, f"{url}: HTTP {resp.status} {raw_bytes.decode('utf-8', errors='replace')}"
            doc = json.loads(raw_bytes.decode("utf-8"))
            if not doc.get("ok") or not doc.get("home_map_sig_b64"):
                return None, None, f"{url}: {doc}"
            if str(doc.get("validator_id") or "") != verified_vid or verified_vid not in vmap:
                return None, None, f"{url}: validator_id mismatch"
            _bad_name = _SignerTLS.name_mismatch(conn, verified_vid)
            if _bad_name:
                return None, None, f"{url}: {_bad_name}"
            return verified_vid, base64.b64decode(doc["home_map_sig_b64"]), None
        except Exception as exc:
            return None, None, f"{url}: {exc}"
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass

    sigs: dict[str, bytes] = {}
    errors: list[str] = []
    cond = threading.Condition()
    done = 0
    urls = [str(u).rstrip("/") for u in validator_urls if str(u).strip()]
    if not urls:
        raise DynError(D.REFUSED_SIGNATURE, "no validator signer URLs provided for home-map signing")

    def _run(u: str) -> None:
        nonlocal done
        vid, sig, err = _call_one(u)
        with cond:
            done += 1
            if vid and sig:
                sigs[vid] = sig
            elif err:
                errors.append(err)
            cond.notify_all()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, len(urls))) as pool:
        for u in urls:
            pool.submit(_run, u)
        deadline = time.monotonic() + eff_timeout
        with cond:
            while len(sigs) < threshold and done < len(urls):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                cond.wait(timeout=rem)

    _require(
        len(sigs) >= threshold,
        D.REFUSED_SIGNATURE,
        f"insufficient validator signatures for home_map: got {len(sigs)} < {threshold} (errors={errors})",
    )
    chosen = sorted(sigs)[:threshold]
    return OA.assemble_quorum_envelope(ro, DOMAIN_TRUNK_HOME_MAP, dict(home_map_payload), {v: sigs[v] for v in chosen})


def start_validator_signer_server(
    *,
    host: str,
    port: int,
    validator_id: str,
    validator_seed: bytes,
    run_object: Mapping[str, Any],
    store: Any = None,
    partition: Any | None = None,
    allow_list: Sequence[str] = (),
    deny_list: Sequence[str] = (),
    state_path: Path | str | None = None,
    clock: Any = None,
    admit_rate_per_source_s: float | None = None,
    admit_rate_burst: int | None = None,
    revoke_rate_per_source_s: float = 100.0,
    revoke_rate_burst: int = 200,
    joiner_rate_per_s: float = 10.0,
    joiner_rate_burst: int = 20,
    pending_join_ttl_ms: int = 60_000,
    revoke_host: str | None = None,
    revoke_port: int | None = None,
    attestation_release_dir: Path | str | None = None,
) -> ValidatorSignerHTTPServer:
    signer = ValidatorSigner(
        validator_id=validator_id,
        validator_seed=validator_seed,
        run_object=run_object,
        store=store,
        partition=partition,
        allow_list=allow_list,
        deny_list=deny_list,
        state_path=state_path,
        clock=clock,
        admit_rate_per_source_s=admit_rate_per_source_s,
        admit_rate_burst=admit_rate_burst,
        revoke_rate_per_source_s=revoke_rate_per_source_s,
        revoke_rate_burst=revoke_rate_burst,
        joiner_rate_per_s=joiner_rate_per_s,
        joiner_rate_burst=joiner_rate_burst,
        pending_join_ttl_ms=pending_join_ttl_ms,
    )
    if attestation_release_dir is not None:
        # sealed attestation / learner_protection: where this validator reads signed releases (and its own
        # platform's verify library of the protection library) from, beside the control store's rows
        signer.attestation_release_dir = Path(attestation_release_dir)
    srv = make_signer_servers(host=host, port=port, signer=signer, revoke_host=revoke_host, revoke_port=revoke_port)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    return srv


class _PendingAdmit:
    """In-flight admission request queued for concurrent coordinator batching (N5)."""

    __slots__ = (
        "req_doc", "admission_request_raw", "source_key",
        "incarnation_min", "incarnation_max", "ttl_ms", "page_size",
        "done", "result", "exc",
    )

    def __init__(
        self,
        *,
        req_doc: dict[str, Any],
        admission_request_raw: bytes,
        source_key: str,
        incarnation_min: int,
        incarnation_max: int,
        ttl_ms: int | None,
        page_size: int,
    ) -> None:
        self.req_doc = req_doc
        self.admission_request_raw = admission_request_raw
        self.source_key = source_key
        self.incarnation_min = incarnation_min
        self.incarnation_max = incarnation_max
        self.ttl_ms = ttl_ms
        self.page_size = page_size
        self.done = threading.Event()
        self.result: dict[str, Any] | None = None
        self.exc: BaseException | None = None

    def resolve(self, res: dict[str, Any]) -> None:
        self.result = res
        self.done.set()

    def reject(self, exc: BaseException) -> None:
        self.exc = exc
        self.done.set()


class DistributedAdmissionCoordinator:
    """Stateless quorum coordinator holding ZERO validator private keys.

    Coordinates admission and revocation across independent ``ValidatorSigner``
    endpoints, enforces proof-of-possession, rate limits, ``max_nodes``, and
    ``class_limits``, assembles quorum signatures, and publishes canonical records,
    capability pages, and tamper-evident log entries/heads to the control store.
    """

    # The signers keep an idle connection for _BoundedThreadingHTTPServer.idle_keepalive_s (120 s).
    KEPT_CONN_MAX_IDLE_S = 30.0
    DIAL_FLOOR_S = 2.0

    def __init__(
        self,
        *,
        run_object: Mapping[str, Any],
        capability_table: Mapping[str, Any] | None,
        store: Any,
        validator_urls: Sequence[str],
        revoke_validator_urls: Sequence[str] | None = None,
        partition: Any | None = None,
        rpc_timeout_s: float = 2.0,
        rate_limit_per_source_s: float = 50.0,
        rate_limit_burst: int = 100,
        revoke_rate_limit_per_source_s: float = 100.0,
        revoke_rate_limit_burst: int = 200,
        pending_join_ttl_ms: int = 60_000,
        clock: Any = None,
        coordinator_seed: bytes | None = None,
        max_batch_size: int | None = None,
        batch_coalesce_s: float = 0.004,
        signer_tls: "_SignerTLS | None" = None,
    ) -> None:
        self.ro = dict(run_object)
        self._signer_tls = signer_tls
        from mesh.runtime.backbone import tls as _btls
        _btls.enforce_admission_tls_urls(
            [*validator_urls, *(revoke_validator_urls or ())], what="validator signer", run_object=self.ro)
        self.vmap, self.threshold, self.policy = OA.validator_map(self.ro)
        _require_majority_quorum(self.vmap, self.threshold)
        sealed_coord_pubs = set(self.policy.get("coordinator_pubkeys") or ())
        _require(
            bool(sealed_coord_pubs),
            D.REFUSED_AUTH,
            "RunObject open_admission.coordinator_pubkeys must be sealed for mutual coordinator-signer auth",
        )
        _require(
            isinstance(coordinator_seed, (bytes, bytearray)) and len(coordinator_seed) == 32,
            D.REFUSED_AUTH,
            "coordinator_seed (32-byte Ed25519 seed) required for mutual coordinator-signer auth",
        )
        self._coordinator_seed = bytes(coordinator_seed)
        self.coordinator_pubkey = OA.public_from_seed(self._coordinator_seed)
        _require(
            self.coordinator_pubkey in sealed_coord_pubs,
            D.REFUSED_AUTH,
            "coordinator_seed pubkey is not sealed in RunObject open_admission.coordinator_pubkeys",
        )
        self.capability_table = dict(capability_table) if capability_table is not None else None
        self.store = store
        self.partition = partition if partition is not None else S.Partition(str(self.ro["run_id"]), "members")
        self.reader = OA.OpenAdmissionStoreReader(store, self.ro, partition=self.partition)
        self.validator_urls = [str(u).rstrip("/") for u in validator_urls]
        # Each signer's revocation listener, in the order of validator_urls (empty: signers have one
        # listener). The revocation lane dials these, so a flood of a signer's public listener cannot
        # delay or back off the revocation lane.
        rv = [str(u).rstrip("/") for u in (revoke_validator_urls or ())]
        if rv and len(rv) != len(self.validator_urls):
            raise ValueError("revoke_validator_urls must name one revocation listener per validator url, in order")
        self._revoke_dial: dict[str, str] = dict(zip(self.validator_urls, rv))
        self.rpc_timeout_s = max(0.2, float(rpc_timeout_s))
        eff_batch = int(32 if max_batch_size is None else max_batch_size)
        self.max_batch_size = max(1, min(OA.MAX_ADMIT_BATCH_SIZE, eff_batch))
        self.batch_coalesce_s = max(0.0, float(batch_coalesce_s))
        self.admit_limiter = TokenBucketRateLimiter(rate_per_s=rate_limit_per_source_s, burst=rate_limit_burst)
        self.revoke_limiter = TokenBucketRateLimiter(rate_per_s=revoke_rate_limit_per_source_s, burst=revoke_rate_limit_burst)
        # Its own rate per address, same numbers as admission. Sharing admission's, release requests
        # nobody signed from an address used up the rate of every learner joining from that address.
        self.release_limiter = TokenBucketRateLimiter(rate_per_s=rate_limit_per_source_s, burst=rate_limit_burst)
        self.limiter = self.admit_limiter
        self.capacity = _IndexedCapacityTracker(
            store=store, run_object=self.ro, partition=self.partition, pending_join_ttl_ms=pending_join_ttl_ms,
        )
        self._replay = _NonceReplayCache()
        self.clock = clock or (lambda: int(time.time_ns() // 1_000_000))
        self._revoke_lock = threading.Lock()
        self._op_lock = _PriorityLock()
        self._batch_cond = threading.Condition()
        self._pending_admits: list[_PendingAdmit] = []
        self._batch_running = False
        self._admit_queue_sem = threading.Semaphore(256)
        self._fanout_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(24, len(self.validator_urls) * 8)
        )
        self._conn_locks: dict[tuple[str, str], threading.Lock] = {}
        self._conns: dict[tuple[str, str], Any] = {}
        self._conn_busy_since: dict[tuple[str, str], float] = {}
        self._conn_used_at: dict[tuple[str, str], float] = {}
        for lane in ("admit", "revoke"):
            for u in self.validator_urls:
                self._conn_locks[(lane, u)] = threading.Lock()
        self._backoff_lock = threading.Lock()
        self._signer_backoff_until: dict[str, float] = {}
        # what the signer calls that got NO answer ended with (reason text, bounded), for /stats
        self._signer_calls_failed: dict[str, int] = {}
        self._signer_connections_replaced = 0
        self._released = _BoundedIdSet(max(4096, 4 * int(OA.effective_max_nodes(self.ro))))
        self._admitted_total = 0
        self._revoked_total = 0
        self._refused_total = 0
        self._batches_committed = 0
        self._store_keys_written_total = 0
        self._store_bytes_written_total = 0
        self._needs_recovery = False

    def _dial_url(self, lane: str, url: str) -> str:
        return self._revoke_dial.get(url, url) if lane == "revoke" else url

    @_said_hooks.says_signer_errors
    def _call_validator(
        self,
        url: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
        nonblocking_lock: bool = False,
        lane: str = "admit",
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        import http.client
        import socket as _sock
        from urllib.parse import urlparse

        eff_timeout = max(0.15, float(self.rpc_timeout_s if timeout_s is None else timeout_s))
        deadline = time.monotonic() + eff_timeout
        body_bytes = json.dumps(payload).encode("utf-8")
        ckey = (lane, url)
        lock = self._conn_locks.setdefault(ckey, threading.Lock())
        dial = self._dial_url(lane, url)      # also the key of this lane's backoff for this signer
        parsed = urlparse(dial)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if nonblocking_lock:
            busy_since = self._conn_busy_since.get(ckey)
            if busy_since is not None and (time.monotonic() - busy_since) >= 0.25:
                return url, None, "signer_busy"
            if not lock.acquire(timeout=min(0.25, eff_timeout)):
                return url, None, "signer_busy"
        else:
            if not lock.acquire(timeout=eff_timeout):
                return url, None, "signer_lock_timeout"
        self._conn_busy_since[ckey] = time.monotonic()
        try:
            for attempt in range(2):
                rem = deadline - time.monotonic()
                if rem <= 0.05:
                    with self._backoff_lock:
                        self._signer_backoff_until[dial] = time.monotonic() + 3.0
                    return url, None, "timeout"
                conn = self._conns.get(ckey)
                if conn is not None and (time.monotonic() - self._conn_used_at.get(ckey, 0.0)) >= self.KEPT_CONN_MAX_IDLE_S:
                    # a signer closes a kept connection it has not heard on for its idle bound: one that
                    # has been quiet for a good part of that is not used again
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._conns.pop(ckey, None)
                    self._signer_connections_replaced += 1
                    conn = None
                reused_conn = conn is not None
                req_nonce = os.urandom(16)
                auth_hdrs = OA.sign_signer_rpc_request(
                    run_object=self.ro,
                    coordinator_seed=self._coordinator_seed,
                    method="POST",
                    path=path,
                    body_bytes=body_bytes,
                    ts_ms=int(self.clock()),
                    nonce=req_nonce,
                )
                headers = {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body_bytes)),
                    "Connection": "keep-alive",
                    SIGNER_LANE_HEADER: ("revoke" if lane == "revoke" else "sign"),
                    **auth_hdrs,
                }
                try:
                    if conn is None:
                        # A NEW connection (with mutual TLS: a handshake with two certificate checks) is
                        # not held to what is left of a call's short wait: it gets DIAL_FLOOR_S at least,
                        # and when it is ready too late for this call it is KEPT for the next one (the
                        # caller's own wait has ended meanwhile; it is told "timeout" and asks again).
                        conn = _signer_connection(parsed.scheme, host, port, max(rem, self.DIAL_FLOOR_S), self._signer_tls)
                        if conn.sock is not None:
                            conn.sock.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                        self._conns[ckey] = conn
                        self._conn_used_at[ckey] = time.monotonic()
                        rem = deadline - time.monotonic()
                        if rem <= 0.05:
                            return url, None, "timeout: the connection was ready after the call's wait"
                        conn.timeout = rem
                        if conn.sock is not None:
                            conn.sock.settimeout(rem)
                    else:
                        conn.timeout = rem
                        if conn.sock is not None:
                            conn.sock.settimeout(rem)
                    conn.request("POST", path, body=body_bytes, headers=headers)
                    resp = conn.getresponse()
                    raw_bytes = resp.read()
                    self._conn_used_at[ckey] = time.monotonic()
                    with self._backoff_lock:
                        self._signer_backoff_until.pop(dial, None)
                    try:
                        verified_vid = OA.verify_signer_rpc_response(
                            run_object=self.ro,
                            headers=resp.headers,
                            path=path,
                            status_code=resp.status,
                            expected_req_nonce=req_nonce,
                            body_bytes=raw_bytes,
                        )
                    except DynError as exc:
                        return url, None, f"signer_response_auth_failed: {exc}"
                    raw = raw_bytes.decode("utf-8", errors="replace")
                    if resp.status == 200:
                        parsed_body = json.loads(raw)
                        claimed_vid = parsed_body.get("validator_id")
                        if claimed_vid is not None and str(claimed_vid) != verified_vid:
                            return url, None, f"signer_response_auth_failed: validator_id mismatch ({claimed_vid!r} != {verified_vid!r})"
                        _bad_name = _SignerTLS.name_mismatch(conn, verified_vid)
                        if _bad_name:
                            return url, None, f"signer_response_auth_failed: {_bad_name}"
                        return url, parsed_body, None
                    try:
                        err_body = json.loads(raw)
                        return url, err_body, err_body.get("error") or f"HTTP {resp.status}"
                    except Exception:
                        return url, None, f"HTTP {resp.status}"
                except (TimeoutError, _sock.timeout) as exc:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    self._conns.pop(ckey, None)
                    with self._backoff_lock:
                        self._signer_backoff_until[dial] = time.monotonic() + 3.0
                    return url, None, f"timeout: {exc}"
                except (http.client.HTTPException, OSError) as exc:
                    # Any failure of the connection itself that is not a timeout. On a KEPT connection the
                    # usual cause is that the signer closed it meanwhile; what that looks like depends on
                    # the transport: RemoteDisconnected or a broken pipe over plain HTTP, and over TLS
                    # ssl.SSLEOFError ("EOF occurred in violation of protocol"), which was not in the
                    # list here and so was counted as a failed signer. The call is made once more on a
                    # new connection.
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    self._conns.pop(ckey, None)
                    if reused_conn and attempt == 0 and (deadline - time.monotonic()) > 0.1:
                        self._signer_connections_replaced += 1
                        continue
                    with self._backoff_lock:
                        self._signer_backoff_until[dial] = time.monotonic() + 2.0
                    return url, None, str(exc)
                except Exception as exc:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    self._conns.pop(ckey, None)
                    with self._backoff_lock:
                        self._signer_backoff_until[dial] = time.monotonic() + 2.0
                    return url, None, str(exc)
            return url, None, "connection_failed"
        finally:
            self._conn_busy_since.pop(ckey, None)
            lock.release()

    def _fanout(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        min_ok: int | None = None,
        ok_field: str | None = None,
        timeout_s: float | None = None,
        force_all: bool = False,
        lane: str = "admit",
    ) -> list[tuple[str, dict[str, Any] | None, str | None]]:
        """Parallel signer fan-out with per-signer deadline and immediate return at quorum (N5)."""
        if not self.validator_urls:
            return []
        eff_timeout = max(0.15, float(self.rpc_timeout_s if timeout_s is None else timeout_s))
        now_m = time.monotonic()
        if force_all:
            urls = list(self.validator_urls)
        else:
            with self._backoff_lock:
                healthy = [u for u in self.validator_urls
                           if self._signer_backoff_until.get(self._dial_url(lane, u), 0.0) <= now_m]
            need = max(1, int(min_ok if min_ok is not None else self.threshold))
            urls = healthy if len(healthy) >= need else list(self.validator_urls)

        nonblocking = (not force_all) and (min_ok is not None) and (len(urls) > int(min_ok))
        cond = threading.Condition()
        results: list[tuple[str, dict[str, Any] | None, str | None]] = []
        ok_vids: set[str] = set()
        done_count = 0

        def _worker(u: str) -> None:
            nonlocal done_count
            try:
                res = self._call_validator(
                    u, path, payload, timeout_s=eff_timeout, nonblocking_lock=nonblocking, lane=lane,
                )
            except Exception as exc:
                res = (u, None, str(exc))
            if res[1] is None and res[2] and res[2] != "signer_busy":
                why = str(res[2])[:80]
                with self._backoff_lock:
                    if why in self._signer_calls_failed or len(self._signer_calls_failed) < 64:
                        self._signer_calls_failed[why] = self._signer_calls_failed.get(why, 0) + 1
            with cond:
                results.append(res)
                done_count += 1
                rb = res[1]
                if rb and rb.get("ok"):
                    vid = str(rb.get("validator_id") or "")
                    if vid in self.vmap and (ok_field is None or bool(rb.get(ok_field))):
                        ok_vids.add(vid)
                cond.notify_all()

        for u in urls:
            self._fanout_pool.submit(_worker, u)

        deadline = time.monotonic() + eff_timeout
        with cond:
            while True:
                if min_ok is not None and len(ok_vids) >= int(min_ok):
                    return list(results)
                if done_count >= len(urls):
                    return list(results)
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return list(results)
                cond.wait(timeout=rem)

    @staticmethod
    def _signer_gave_no_verdict(rb: Mapping[str, Any] | None) -> bool:
        """True for a signer call that did not judge the request: no answer at all (the call failed or was
        late), or the signer's own "not processed" answer (busy, over its rate)."""
        if rb is None:
            return True
        if rb.get("ok"):
            return False
        return (str(rb.get("status") or "") in ("RETRY_UNAVAILABLE", "RATE_LIMITED")
                or str(rb.get("error") or "").startswith(("server busy", "too many request bytes")))

    def _short_of_signatures(self, responses: Sequence[tuple[str, dict[str, Any] | None, str | None]], got: int,
                             what: str) -> DynError:
        """The error for a quorum that was not collected. Two different things were one answer
        (``REFUSED_SIGNATURE``): validators that JUDGED the request and did not sign, and validators the
        coordinator could not reach in its wait (a dead connection, a late or busy signer). When the signers
        that gave no verdict could still have completed the quorum the request was not judged:
        ``RETRY_UNAVAILABLE`` (HTTP 503: a join client asks again). Otherwise ``REFUSED_SIGNATURE``."""
        need = int(self.threshold)
        no_verdict = sum(1 for _u, rb, _e in responses if self._signer_gave_no_verdict(rb))
        no_verdict += max(0, len(self.validator_urls) - len(responses))     # not asked (backing off) or not back yet
        if int(got) + no_verdict >= need:
            return DynError(
                D.RETRY_UNAVAILABLE,
                f"{what}: {int(got)} of {need} validator signatures; {no_verdict} validator signer(s) gave no "
                "verdict (not reached, late or busy): the request was not judged; retry")
        return DynError(D.REFUSED_SIGNATURE, f"insufficient validator signatures for {what}: {int(got)} < {need}")

    def bootstrap_log_head(self) -> dict[str, Any]:
        """Bootstrap seq=0 validator-signed open-admit-log-head via distributed signers (no multi-seed process)."""
        with self._op_lock.hold(urgent=True):
            existing, _ = self.reader._get(OA.KEY_LOG_HEAD)
            if existing is not None:
                doc = OA.verify_log_head(existing.value, run_object=self.ro)
                return {"ok": True, "already_bootstrapped": True, "seq": int(doc["seq"])}
            ts = int(self.clock())
            lh_payload = {
                "v": 1,
                "binding": S.binding_of(self.ro),
                "seq": 0,
                "head_digest": OA.ZERO_DIGEST,
                "state_root": OA.compute_log_state_root({}),
                "admitted_count": 0,
                "revoked_count": 0,
                "updated_at_ms": ts,
            }
            lh_responses = self._fanout(
                "/sign-log-head",
                {"log_head_payload_b64": base64.b64encode(cbor.encode(lh_payload)).decode("ascii")},
                min_ok=self.threshold,
                ok_field="log_head_sig_b64",
            )
            lh_sigs = {
                str(rb["validator_id"]): base64.b64decode(rb["log_head_sig_b64"])
                for _, rb, _ in lh_responses
                if rb and rb.get("ok") and rb.get("log_head_sig_b64")
            }
            if len(lh_sigs) < self.threshold:
                raise self._short_of_signatures(lh_responses, len(lh_sigs), "seq=0 log head bootstrap")
            lh_vids = sorted(lh_sigs)[: self.threshold]
            lh_raw = OA.assemble_quorum_envelope(
                self.ro, OA.DOMAIN_LOG_HEAD, lh_payload, {v: lh_sigs[v] for v in lh_vids}
            )
            self.reader.put_many_atomic([(OA.KEY_LOG_HEAD, lh_raw)], expect_head_raw=None)
            self.reader.verify_log_integrity()
            self._fanout("/confirm-commit", {}, min_ok=self.threshold, timeout_s=0.5)
            return {"ok": True, "already_bootstrapped": False, "seq": 0, "quorum_signers": lh_vids}

    def _built_on_head_raw(self, head_doc: Mapping[str, Any] | None) -> bytes | None:
        """Bytes of the head row a commit was built on (None: no head yet), for the commit fence."""
        if head_doc is None:
            return None
        raw = self.reader.verified_head_raw()
        _require(
            raw is not None and int(OA.verify_log_head(raw, run_object=self.ro)["seq"]) == int(head_doc["seq"]),
            D.RETRY_UNAVAILABLE,
            "admission log head changed while this commit was being built; retry",
        )
        return raw

    def recover_pending(self) -> dict[str, Any]:
        """Recover any uncommitted prepared log entry/head across signers (N1 two-phase recovery)."""
        with self._op_lock.hold(urgent=True):
            return self._recover_pending_locked()

    def _recover_pending_locked(self) -> dict[str, Any]:
        head_doc, _participants = self.reader.verify_log_integrity()
        store_seq = 0 if head_doc is None else int(head_doc["seq"])
        store_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
        target_seq = store_seq + 1

        states = self._fanout("/prepared-state", {}, min_ok=None, timeout_s=min(1.0, self.rpc_timeout_s), force_all=True)
        pending_commit_signed: list[tuple[str, dict[str, Any]]] = []
        pending_prepared: list[tuple[str, dict[str, Any]]] = []
        for _url, rb, _err in states:
            if not (rb and rb.get("ok")):
                continue
            vid = str(rb.get("validator_id") or "")
            prep = rb.get("prepared")
            if not isinstance(prep, dict):
                continue
            if int(prep.get("seq", -1)) != target_seq:
                continue
            if prep.get("state") == "commit_signed":
                pending_commit_signed.append((vid, prep))
            elif prep.get("state") == "prepared":
                pending_prepared.append((vid, prep))

        if pending_commit_signed:
            # Roll forward the exact commit_signed head at target_seq (idempotent re-sign; never forks).
            ref_prep = next(
                (p for _v, p in pending_commit_signed if p.get("signed_log_entry_b64") and p.get("head_payload_cbor_b64")),
                pending_commit_signed[0][1],
            )
            le_raw = base64.b64decode(str(ref_prep["signed_log_entry_b64"]))
            OA.verify_log_entry(
                le_raw, run_object=self.ro, expected_seq=target_seq, expected_prev_digest=store_digest,
            )
            lh_payload_cbor = base64.b64decode(str(ref_prep["head_payload_cbor_b64"]))
            lh_payload = cbor.decode(lh_payload_cbor)
            ref_hp_dig = str(ref_prep["head_payload_digest_hex"])

            # Collect any commit_puts from signers holding this prepared state.
            commit_puts_b64 = ref_prep.get("commit_puts_b64") or []
            if not commit_puts_b64:
                for _v, p in pending_commit_signed + pending_prepared:
                    if p.get("commit_puts_b64"):
                        commit_puts_b64 = p["commit_puts_b64"]
                        break

            lh_sigs: dict[str, bytes] = {}
            for vid, p in pending_commit_signed:
                if (
                    vid in self.vmap
                    and str(p.get("head_payload_digest_hex")) == ref_hp_dig
                    and p.get("head_sig_b64")
                ):
                    lh_sigs[vid] = base64.b64decode(str(p["head_sig_b64"]))

            if len(lh_sigs) < self.threshold:
                lh_responses = self._fanout(
                    "/sign-log-head",
                    {
                        "log_head_payload_b64": base64.b64encode(lh_payload_cbor).decode("ascii"),
                        "signed_log_entry_b64": base64.b64encode(le_raw).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    },
                    min_ok=self.threshold,
                    ok_field="log_head_sig_b64",
                    force_all=True,
                )
                for _, rb, _ in lh_responses:
                    if rb and rb.get("ok") and rb.get("log_head_sig_b64"):
                        vid = str(rb["validator_id"])
                        if vid in self.vmap:
                            lh_sigs[vid] = base64.b64decode(rb["log_head_sig_b64"])

            _require(
                len(lh_sigs) >= self.threshold,
                D.REFUSED_SIGNATURE,
                f"roll-forward recovery could not collect head quorum at seq {target_seq}: {len(lh_sigs)} < {self.threshold}",
            )
            lh_vids = sorted(lh_sigs)[: self.threshold]
            lh_raw = OA.assemble_quorum_envelope(
                self.ro, OA.DOMAIN_LOG_HEAD, lh_payload, {v: lh_sigs[v] for v in lh_vids}
            )
            atomic_puts: list[tuple[str, bytes]] = [
                (str(suf), base64.b64decode(str(vb64))) for suf, vb64 in commit_puts_b64
            ]
            # sealed attestation only: the device rows of the rolled-forward records, in the same transaction
            attest_guard = _attest_service().recovery_guard(self, list(atomic_puts))
            atomic_puts.extend(
                [
                    (OA.log_entry_suffix(target_seq), le_raw),
                    (OA.KEY_LOG_HEAD, lh_raw),
                ]
            )
            self.reader.put_many_atomic(
                atomic_puts, expect_head_raw=self._built_on_head_raw(head_doc), **attest_guard)
            self.reader.verify_log_integrity()
            self._fanout("/confirm-commit", {}, min_ok=self.threshold, timeout_s=0.5)
            self._needs_recovery = False
            return {"recovered": True, "action": "roll_forward", "seq": target_seq, "quorum_signers": lh_vids}

        if pending_prepared:
            # No signer commit-signed a head at target_seq -> abandon ONLY against quorum-signed abort proof.
            distinct_digests = sorted({str(p["entry_payload_digest_hex"]) for _v, p in pending_prepared})
            abort_thresh = OA.abort_quorum_threshold(self.ro)
            aborted_vids: list[str] = []
            for dig_hex in distinct_digests:
                ts = int(self.clock())
                abort_payload = OA.build_log_abort_payload(
                    run_object=self.ro,
                    seq=target_seq,
                    prev_digest=store_digest,
                    prepared_entry_digest=bytes.fromhex(dig_hex),
                    reason="coordinator-recovery-uncommitted-prepare",
                    aborted_at_ms=ts,
                )
                ab_resps = self._fanout(
                    "/sign-abort",
                    {"abort_payload_b64": base64.b64encode(cbor.encode(abort_payload)).decode("ascii")},
                    min_ok=abort_thresh,
                    ok_field="abort_sig_b64",
                    force_all=True,
                )
                ab_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["abort_sig_b64"])
                    for _, rb, _ in ab_resps
                    if rb and rb.get("ok") and rb.get("abort_sig_b64") and str(rb["validator_id"]) in self.vmap
                }
                _require(
                    len(ab_sigs) >= abort_thresh,
                    D.REFUSED_SIGNATURE,
                    f"insufficient validator signatures for quorum abort at seq {target_seq}: {len(ab_sigs)} < {abort_thresh}",
                )
                chosen = sorted(ab_sigs)[:abort_thresh]
                abort_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_ABORT, abort_payload, {v: ab_sigs[v] for v in chosen}
                )
                OA.verify_log_abort(
                    abort_raw, run_object=self.ro, expected_seq=target_seq, expected_prev_digest=store_digest,
                )
                self._fanout(
                    "/apply-abort",
                    {"signed_abort_b64": base64.b64encode(abort_raw).decode("ascii")},
                    min_ok=abort_thresh,
                    timeout_s=min(1.0, self.rpc_timeout_s),
                    force_all=True,
                )
                aborted_vids = chosen
            self._needs_recovery = False
            return {"recovered": True, "action": "quorum_abort", "seq": target_seq, "quorum_signers": aborted_vids}

        self._needs_recovery = False
        return {"recovered": False, "action": "none", "seq": store_seq}

    def stats(self) -> dict[str, Any]:
        ts = int(self.clock())
        return {
            "run_id": self.ro["run_id"],
            "threshold": self.threshold,
            "validators": len(self.validator_urls),
            "max_nodes": OA.effective_max_nodes(self.ro),
            "active_nodes": self.capacity.active_count(now_ms=ts),
            "released_tracked": len(self._released),
            "admitted_total": self._admitted_total,
            "revoked_total": self._revoked_total,
            "refused_total": self._refused_total,
            "batches_committed": self._batches_committed,
            "store_keys_written_total": self._store_keys_written_total,
            "store_bytes_written_total": self._store_bytes_written_total,
            "said": _said_hooks.said_snapshot(self),
            "signer_calls_failed": dict(self._signer_calls_failed),
            "signer_connections_replaced": self._signer_connections_replaced,
        }

    def release(self, *, release_request_raw: bytes, source_key: str = "local") -> dict[str, Any]:
        if not self.release_limiter.allow(source_key):
            self._refused_total += 1
            raise DynError(D.RATE_LIMITED, "admission coordinator per-source release rate limit exceeded")
        ts = int(self.clock())
        rel_doc = OA.verify_release_request(release_request_raw, run_object=self.ro, now_ms=ts)
        pid = str(rel_doc["participant_id"])
        nonce = bytes(rel_doc["nonce"])
        _require(
            self._replay.check_and_record(("release", pid, nonce), ts),
            D.REFUSED_AUTH,
            "replayed self-release request refused",
        )
        # Remembered only for a participant that holds a place (anyone can sign a release for a key made
        # a moment ago: those must leave nothing behind), in a bounded set. Not under the operation lock:
        # an admission batch holds that lock while it waits for signers, and a release, which needs no
        # signer, waited behind every batch of a join flood. The set and the capacity tracker lock
        # themselves.
        if self.capacity.holds_slot(pid):
            self._released.add(pid)
        self.capacity.release_slot(pid)
        return {"ok": True, "participant_id": pid}

    def admit(
        self,
        *,
        admission_request_raw: bytes,
        source_key: str = "local",
        incarnation_min: int = 1,
        incarnation_max: int = 200,
        ttl_ms: int | None = None,
        page_size: int = CP.DEFAULT_PAGE_SIZE,
    ) -> dict[str, Any]:
        if not self.admit_limiter.allow(source_key):
            self._refused_total += 1
            raise DynError(D.RATE_LIMITED, "admission coordinator per-source rate limit exceeded")
        # Verify Ed25519 PoP and incarnation bounds OUTSIDE _op_lock and _admit_queue_sem so
        # malformed/forged junk floods are rejected in <0.2ms without consuming queue slots.
        try:
            ts = int(self.clock())
            req_doc = OA.verify_admission_request(
                admission_request_raw,
                run_object=self.ro,
                now_ms=ts,
                max_age_ms=OA.REQUEST_MAX_AGE_MS,
                max_future_ms=OA.REQUEST_MAX_FUTURE_MS,
                require_nonce=True,
            )
            OA.validate_incarnation_range(int(incarnation_min), int(incarnation_max))
        except DynError:
            self._refused_total += 1
            raise
        if not self._admit_queue_sem.acquire(timeout=1.5):
            self._refused_total += 1
            raise DynError(D.RATE_LIMITED, "admission concurrency queue busy; retry")
        try:
            if self.max_batch_size <= 1:
                return self._admit_under_lock(
                    req_doc=req_doc,
                    admission_request_raw=admission_request_raw,
                    source_key=source_key,
                    incarnation_min=incarnation_min,
                    incarnation_max=incarnation_max,
                    ttl_ms=ttl_ms,
                    page_size=page_size,
                )
            item = _PendingAdmit(
                req_doc=req_doc,
                admission_request_raw=admission_request_raw,
                source_key=source_key,
                incarnation_min=incarnation_min,
                incarnation_max=incarnation_max,
                ttl_ms=ttl_ms,
                page_size=page_size,
            )
            with self._batch_cond:
                self._pending_admits.append(item)
                self._batch_cond.notify_all()

            # Whoever finds no batch running leads the next one. A thread keeps taking turns
            # until its OWN request is answered: its request may be left out of the batch it
            # leads (a batch takes one request per participant and at most max_batch_size), and
            # then nobody else may be left to lead a batch for it.
            while not item.done.is_set():
                with self._batch_cond:
                    while self._batch_running and not item.done.is_set():
                        self._batch_cond.wait(timeout=0.05)
                    if item.done.is_set():
                        break
                    self._batch_running = True
                batch: list[_PendingAdmit] = []
                try:
                    # Short coalesce window only when queue has < max_batch_size items and no urgent revoke is waiting
                    if self.batch_coalesce_s > 0.0:
                        coalesce_until = time.monotonic() + self.batch_coalesce_s
                        with self._batch_cond:
                            while (
                                len(self._pending_admits) < self.max_batch_size
                                and self._op_lock._urgent_waiters == 0
                            ):
                                rem = coalesce_until - time.monotonic()
                                if rem <= 0:
                                    break
                                self._batch_cond.wait(timeout=rem)

                    with self._batch_cond:
                        remaining: list[_PendingAdmit] = []
                        seen_pids: set[str] = set()
                        for cand in self._pending_admits:
                            cpid = str(cand.req_doc["participant_id"])
                            if len(batch) < self.max_batch_size and cpid not in seen_pids:
                                batch.append(cand)
                                seen_pids.add(cpid)
                            else:
                                remaining.append(cand)
                        self._pending_admits = remaining

                    if batch:
                        self._execute_admit_batch(batch)
                except BaseException as exc:
                    for cand in batch:
                        if not cand.done.is_set():
                            cand.reject(exc)
                finally:
                    with self._batch_cond:
                        self._batch_running = False
                        self._batch_cond.notify_all()

            item.done.wait()
            if item.exc is not None:
                raise item.exc
            assert item.result is not None
            return item.result
        finally:
            self._admit_queue_sem.release()

    def _execute_admit_batch(self, batch: list[_PendingAdmit]) -> None:
        if len(batch) == 1:
            it = batch[0]
            try:
                res = self._admit_under_lock(
                    req_doc=it.req_doc,
                    admission_request_raw=it.admission_request_raw,
                    source_key=it.source_key,
                    incarnation_min=it.incarnation_min,
                    incarnation_max=it.incarnation_max,
                    ttl_ms=it.ttl_ms,
                    page_size=it.page_size,
                )
                it.resolve(res)
            except BaseException as exc:
                it.reject(exc)
            return

        with self._op_lock.hold(urgent=False):
            ts = int(self.clock())
            if self._needs_recovery:
                try:
                    self._recover_pending_locked()
                except BaseException as exc:
                    for it in batch:
                        it.reject(exc)
                    return
            try:
                head_doc, participants = self.reader.verify_log_integrity()
            except BaseException as exc:
                for it in batch:
                    it.reject(exc)
                return

            cur_seq = 0 if head_doc is None else int(head_doc["seq"])
            prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
            working = {} if participants is None else dict(participants)
            def_ttl = int(self.policy.get("default_record_ttl_ms", OA.DEFAULT_RECORD_TTL_MS))
            max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))

            # Pre-validate each item in the batch, capping total etcd txn puts <= 120 (etcd max-txn-ops=128).
            prepared_items: list[dict[str, Any]] = []
            overflow_items: list[_PendingAdmit] = []
            batch_active: dict[str, str] = {}
            # sealed attestation only: the device rows this batch's commit transaction will compare and write
            attest_plan: dict[str, Any] = {}
            planned_puts = 2  # log entry + log head
            for it in batch:
                try:
                    pid = str(it.req_doc["participant_id"])
                    pub = bytes(it.req_doc["node_pubkey"])
                    cclass = str(it.req_doc["capacity_class"])
                    req_nonce = bytes(it.req_doc["nonce"])
                    _require(
                        self._replay.check_and_record(("admit", pid, req_nonce), ts),
                        D.REFUSED_AUTH,
                        "replayed admission request refused",
                    )
                    st_pid = working.get(pid)
                    if (st_pid is not None and bytes(st_pid.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST) or (
                        head_doc is None and self.reader.is_revoked(pid)
                    ):
                        raise DynError(D.REVOKED, f"participant {pid[:12]} is revoked")
                    self._released.discard(pid)
                    self.capacity.check_capacity(
                        participant_id=pid,
                        capacity_class=cclass,
                        now_ms=ts,
                        log_state=working,
                        released_pids=self._released,
                        extra_active=batch_active,
                    )
                    eff_ttl = int(def_ttl if it.ttl_ms is None else it.ttl_ms)
                    _require(1 <= eff_ttl <= max_ttl, D.REFUSED_POLICY, f"ttl_ms {eff_ttl} outside 1..{max_ttl}")
                    expires_at_ms = ts + eff_ttl
                    prev_rseq = int((working.get(pid) or {}).get("record_seq", 0))
                    next_rseq = prev_rseq + 1
                    device_rows_before = len(attest_plan.get("devices") or ())
                    rec_payload = OA.build_admission_record_payload(
                        run_object=self.ro,
                        participant_id=pid,
                        node_pubkey=pub,
                        capacity_class=cclass,
                        incarnation_min=int(it.incarnation_min),
                        incarnation_max=int(it.incarnation_max),
                        admitted_at_ms=ts,
                        expires_at_ms=expires_at_ms,
                        attestation_digest=it.req_doc.get("attestation_digest"),
                        attestation_ref=_attest_service().record_ref(self, it.req_doc, attest_plan),
                        record_seq=next_rseq,
                    )
                    page_payloads: list[tuple[int, dict[str, Any]]] = []
                    if self.capability_table is not None:
                        base_row = CP.non_owner_class_row(self.capability_table, cclass)
                        page_payloads = CP.build_subject_page_payloads(
                            run_object=self.ro,
                            table=self.capability_table,
                            participant_id=pid,
                            capacity_class=cclass,
                            base_class_row=base_row,
                            incarnation_min=int(it.incarnation_min),
                            incarnation_max=int(it.incarnation_max),
                            admitted_at_ms=ts,
                            expires_at_ms=expires_at_ms,
                            page_size=int(it.page_size),
                        )
                    item_puts = 1 + len(page_payloads) + (len(attest_plan.get("devices") or ()) - device_rows_before)
                    if prepared_items and (planned_puts + item_puts) > 120:
                        overflow_items.append(it)
                        continue
                    planned_puts += item_puts
                    batch_active[pid] = cclass
                    prepared_items.append(
                        {
                            "item": it,
                            "pid": pid,
                            "pub": pub,
                            "cclass": cclass,
                            "expires_at_ms": expires_at_ms,
                            "next_rseq": next_rseq,
                            "rec_payload": rec_payload,
                            "page_payloads": page_payloads,
                        }
                    )
                except DynError as exc:
                    self._refused_total += 1
                    it.reject(exc)
                except BaseException as exc:
                    it.reject(exc)

            if overflow_items:
                with self._batch_cond:
                    self._pending_admits = overflow_items + self._pending_admits
                    self._batch_cond.notify_all()

            if not prepared_items:
                return

            # Phase 1: ONE batched round trip to sign all records + capability pages
            fan_items = [
                {
                    "admission_request_b64": base64.b64encode(p["item"].admission_request_raw).decode("ascii"),
                    "record_payload_b64": base64.b64encode(cbor.encode(p["rec_payload"])).decode("ascii"),
                    "page_payloads_b64": {
                        str(idx): base64.b64encode(cbor.encode(pp)).decode("ascii")
                        for idx, pp in p["page_payloads"]
                    },
                }
                for p in prepared_items
            ]
            responses = self._fanout(
                "/sign-admit-batch",
                {"items": fan_items},
                min_ok=self.threshold,
                ok_field="results",
            )
            approved: list[dict[str, Any]] = []
            for idx_item, p in enumerate(prepared_items):
                rec_sigs: dict[str, bytes] = {}
                page_sigs: dict[int, dict[str, bytes]] = {pidx: {} for pidx, _ in p["page_payloads"]}
                refusal_statuses: list[str] = []
                for _url, rbody, _rerr in responses:
                    if not (rbody and rbody.get("ok")):
                        if rbody and rbody.get("status"):
                            refusal_statuses.append(str(rbody["status"]))
                        continue
                    vid = str(rbody.get("validator_id") or "")
                    if vid not in self.vmap:
                        continue
                    res_list = rbody.get("results") or []
                    if idx_item >= len(res_list):
                        continue
                    ires = res_list[idx_item]
                    if ires and ires.get("ok"):
                        rec_sigs[vid] = base64.b64decode(ires["record_sig_b64"])
                        for pidx, _ in p["page_payloads"]:
                            ps_b64 = (ires.get("page_sigs_b64") or {}).get(str(pidx))
                            if ps_b64:
                                page_sigs[pidx][vid] = base64.b64decode(ps_b64)
                    elif ires and ires.get("status"):
                        refusal_statuses.append(str(ires["status"]))

                if len(rec_sigs) < self.threshold:
                    self._refused_total += 1
                    if "RATE_LIMITED" in refusal_statuses:
                        p["item"].reject(DynError(D.RATE_LIMITED, "validators rate-limited admission request"))
                    elif "REFUSED_CAPACITY" in refusal_statuses:
                        p["item"].reject(DynError(D.REFUSED_CAPACITY, "validators refused admission due to capacity limits"))
                    elif "REVOKED" in refusal_statuses:
                        p["item"].reject(DynError(D.REVOKED, "validators refused admission: revoked/denied"))
                    else:
                        p["item"].reject(
                            self._short_of_signatures(responses, len(rec_sigs), "the admission record")
                        )
                    continue

                try:
                    chosen_vids = sorted(rec_sigs)[: self.threshold]
                    rec_raw = OA.assemble_quorum_envelope(
                        self.ro,
                        OA.DOMAIN_ADMISSION_RECORD,
                        p["rec_payload"],
                        {v: rec_sigs[v] for v in chosen_vids},
                    )
                    OA.verify_admission_record(
                        rec_raw,
                        run_object=self.ro,
                        participant_id=p["pid"],
                        node_pubkey=p["pub"],
                        capacity_class=p["cclass"],
                        now_ms=ts,
                    )
                    assembled_pages: list[tuple[int, bytes]] = []
                    for pidx, pp in p["page_payloads"]:
                        p_raw = OA.assemble_quorum_envelope(
                            self.ro,
                            OA.DOMAIN_CAPABILITY_PAGE,
                            pp,
                            {v: page_sigs[pidx][v] for v in chosen_vids},
                        )
                        assembled_pages.append((pidx, p_raw))
                    p["chosen_vids"] = chosen_vids
                    p["rec_raw"] = rec_raw
                    p["assembled_pages"] = assembled_pages
                    approved.append(p)
                except DynError as exc:
                    self._refused_total += 1
                    p["item"].reject(exc)
                except BaseException as exc:
                    p["item"].reject(exc)

            if not approved:
                return

            # Phase 2: ONE log entry (single 'admit' if 1 survived, else 'admit_batch') + ONE log head + ONE etcd txn
            try:
                commit_puts_b64: list[list[str]] = []
                for p in approved:
                    for pidx, p_raw in p["assembled_pages"]:
                        commit_puts_b64.append(
                            [self.reader.cap_page_suffix(p["pid"], pidx), base64.b64encode(p_raw).decode("ascii")]
                        )
                    commit_puts_b64.append(
                        [self.reader.admit_suffix(p["pid"]), base64.b64encode(p["rec_raw"]).decode("ascii")]
                    )

                next_seq = cur_seq + 1
                if len(approved) == 1:
                    p0 = approved[0]
                    le_payload: dict[str, Any] = {
                        "v": 1,
                        "binding": S.binding_of(self.ro),
                        "seq": next_seq,
                        "prev_digest": prev_digest,
                        "entry_kind": "admit",
                        "participant_id": p0["pid"],
                        "record_digest": ids.sha256(p0["rec_raw"]),
                        "min_incarnation": 0,
                        "record_seq": p0["next_rseq"],
                        "timestamp_ms": ts,
                    }
                    le_req_body: dict[str, Any] = {
                        "signed_record_b64": base64.b64encode(p0["rec_raw"]).decode("ascii"),
                        "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    }
                else:
                    le_payload = {
                        "v": 1,
                        "binding": S.binding_of(self.ro),
                        "seq": next_seq,
                        "prev_digest": prev_digest,
                        "entry_kind": "admit_batch",
                        "items": [
                            {
                                "participant_id": p["pid"],
                                "record_digest": ids.sha256(p["rec_raw"]),
                                "record_seq": p["next_rseq"],
                            }
                            for p in approved
                        ],
                        "timestamp_ms": ts,
                    }
                    le_req_body = {
                        "signed_records_b64": [base64.b64encode(p["rec_raw"]).decode("ascii") for p in approved],
                        "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    }

                le_responses = self._fanout(
                    "/sign-log-entry",
                    le_req_body,
                    min_ok=self.threshold,
                    ok_field="log_entry_sig_b64",
                )
                le_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                    for _, rb, _ in le_responses
                    if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                }
                if len(le_sigs) < self.threshold:
                    if any("PREPARED_CONFLICT" in str((rb or {}).get("error", "")) for _, rb, _ in le_responses):
                        self._recover_pending_locked()
                        head_doc, participants = self.reader.verify_log_integrity()
                        cur_seq = 0 if head_doc is None else int(head_doc["seq"])
                        prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
                        working = {} if participants is None else dict(participants)
                        next_seq = cur_seq + 1
                        # sealed attestation only: the commit rolled forward just now may have given a
                        # device of this batch to its own participant
                        attest_taken = _attest_service().recheck_plan(self, attest_plan, [p["pid"] for p in approved])
                        if attest_taken:
                            for p in approved:
                                if p["pid"] in attest_taken:
                                    self._refused_total += 1
                                    p["item"].reject(attest_taken[p["pid"]])
                            approved = [p for p in approved if p["pid"] not in attest_taken]
                            raise DynError(
                                D.RETRY_UNAVAILABLE,
                                "a device of this batch was taken while the admission log recovered; ask again",
                            )
                        le_payload["seq"] = next_seq
                        le_payload["prev_digest"] = prev_digest
                        le_req_body["log_entry_payload_b64"] = base64.b64encode(cbor.encode(le_payload)).decode("ascii")
                        le_responses = self._fanout(
                            "/sign-log-entry",
                            le_req_body,
                            min_ok=self.threshold,
                            ok_field="log_entry_sig_b64",
                        )
                        le_sigs = {
                            str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                            for _, rb, _ in le_responses
                            if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                        }
                if len(le_sigs) > 0 and len(le_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(le_sigs) < self.threshold:
                    raise self._short_of_signatures(le_responses, len(le_sigs), "batch log entry")
                le_vids = sorted(le_sigs)[: self.threshold]
                le_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_ENTRY, le_payload, {v: le_sigs[v] for v in le_vids}
                )
                OA._apply_log_entry_to_state(working, le_payload)
                new_digest = ids.sha256(le_raw)
                new_root = OA.compute_log_state_root(working)
                adm_cnt, rev_cnt = OA._state_counts(working)
                lh_payload = {
                    "v": 1,
                    "binding": S.binding_of(self.ro),
                    "seq": next_seq,
                    "head_digest": new_digest,
                    "state_root": new_root,
                    "admitted_count": adm_cnt,
                    "revoked_count": rev_cnt,
                    "updated_at_ms": ts,
                }
                lh_responses = self._fanout(
                    "/sign-log-head",
                    {
                        "log_head_payload_b64": base64.b64encode(cbor.encode(lh_payload)).decode("ascii"),
                        "signed_log_entry_b64": base64.b64encode(le_raw).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    },
                    min_ok=self.threshold,
                    ok_field="log_head_sig_b64",
                )
                lh_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_head_sig_b64"])
                    for _, rb, _ in lh_responses
                    if rb and rb.get("ok") and rb.get("log_head_sig_b64")
                }
                if len(lh_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(lh_sigs) < self.threshold:
                    raise self._short_of_signatures(lh_responses, len(lh_sigs), "batch log head")
                lh_vids = sorted(lh_sigs)[: self.threshold]
                lh_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_HEAD, lh_payload, {v: lh_sigs[v] for v in lh_vids}
                )

                atomic_puts: list[tuple[str, bytes]] = []
                for p in approved:
                    for pidx, p_raw in p["assembled_pages"]:
                        atomic_puts.append((self.reader.cap_page_suffix(p["pid"], pidx), p_raw))
                    atomic_puts.append((self.reader.admit_suffix(p["pid"]), p["rec_raw"]))
                atomic_puts.extend(
                    [
                        (OA.log_entry_suffix(next_seq), le_raw),
                        (OA.KEY_LOG_HEAD, lh_raw),
                    ]
                )
                try:
                    self.reader.put_many_atomic(
                        atomic_puts,
                        expect_head_raw=self._built_on_head_raw(head_doc),
                        **_attest_service().commit_guard(self, attest_plan, [p["pid"] for p in approved]),
                    )
                except Exception:
                    self._needs_recovery = True
                    raise
                self.reader.verify_log_integrity()

                store_bytes = sum(len(v) for _, v in atomic_puts)
                self._store_keys_written_total += len(atomic_puts)
                self._store_bytes_written_total += store_bytes
                self._batches_committed += 1
                self._admitted_total += len(approved)
                for p in approved:
                    self.capacity.record_admit(p["pid"], p["cclass"], now_ms=ts)
                    p["item"].resolve(
                        {
                            "ok": True,
                            "participant_id": p["pid"],
                            "record_id": p["rec_payload"]["record_id"],
                            "record_seq": p["next_rseq"],
                            "log_seq": next_seq,
                            "batch_size": len(approved),
                            "capacity_class": p["cclass"],
                            "record_b64": base64.b64encode(p["rec_raw"]).decode("ascii"),
                            "join_token_b64": base64.b64encode(OA.OPEN_ADMIT_TOKEN).decode("ascii"),
                            "expiry_unix_ms": p["expires_at_ms"],
                            "quorum_signers": p["chosen_vids"],
                            "pages_written": len(p["assembled_pages"]),
                            "store_keys_written": len(atomic_puts),
                            "store_bytes_written": store_bytes,
                        }
                    )
            except DynError as exc:
                self._refused_total += len(approved)
                for p in approved:
                    if not p["item"].done.is_set():
                        p["item"].reject(exc)
            except BaseException as exc:
                for p in approved:
                    if not p["item"].done.is_set():
                        p["item"].reject(exc)

    def _admit_under_lock(
        self,
        *,
        req_doc: dict[str, Any],
        admission_request_raw: bytes,
        source_key: str,
        incarnation_min: int,
        incarnation_max: int,
        ttl_ms: int | None,
        page_size: int,
    ) -> dict[str, Any]:
        with self._op_lock.hold(urgent=False):
            try:
                ts = int(self.clock())
                pid = str(req_doc["participant_id"])
                pub = bytes(req_doc["node_pubkey"])
                cclass = str(req_doc["capacity_class"])
                req_nonce = bytes(req_doc["nonce"])
                _require(
                    self._replay.check_and_record(("admit", pid, req_nonce), ts),
                    D.REFUSED_AUTH,
                    "replayed admission request refused",
                )

                # Recover any uncommitted prepared sequence from a prior crash/store failure before proceeding (N1).
                if self._needs_recovery:
                    self._recover_pending_locked()

                # Read current verified log state ONCE (O(1) hot path) for revocation, capacity, record_seq, and hash chain
                head_doc, participants = self.reader.verify_log_integrity()
                cur_seq = 0 if head_doc is None else int(head_doc["seq"])
                prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
                working = {} if participants is None else dict(participants)
                st_pid = working.get(pid)
                if (st_pid is not None and bytes(st_pid.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST) or (
                    head_doc is None and self.reader.is_revoked(pid)
                ):
                    raise DynError(D.REVOKED, f"participant {pid[:12]} is revoked")
                self._released.discard(pid)
                self.capacity.check_capacity(
                    participant_id=pid,
                    capacity_class=cclass,
                    now_ms=ts,
                    log_state=working,
                    released_pids=self._released,
                )

                def_ttl = int(self.policy.get("default_record_ttl_ms", OA.DEFAULT_RECORD_TTL_MS))
                max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
                eff_ttl = int(def_ttl if ttl_ms is None else ttl_ms)
                _require(1 <= eff_ttl <= max_ttl, D.REFUSED_POLICY, f"ttl_ms {eff_ttl} outside 1..{max_ttl}")
                expires_at_ms = ts + eff_ttl

                prev_rseq = int((working.get(pid) or {}).get("record_seq", 0))
                next_rseq = prev_rseq + 1

                # sealed attestation only: the device row this commit's transaction will compare and write
                attest_plan: dict[str, Any] = {}
                rec_payload = OA.build_admission_record_payload(
                    run_object=self.ro,
                    participant_id=pid,
                    node_pubkey=pub,
                    capacity_class=cclass,
                    incarnation_min=int(incarnation_min),
                    incarnation_max=int(incarnation_max),
                    admitted_at_ms=ts,
                    expires_at_ms=expires_at_ms,
                    attestation_digest=req_doc.get("attestation_digest"),
                    attestation_ref=_attest_service().record_ref(self, req_doc, attest_plan),
                    record_seq=next_rseq,
                )

                page_payloads: list[tuple[int, dict[str, Any]]] = []
                if self.capability_table is not None:
                    base_row = CP.non_owner_class_row(self.capability_table, cclass)
                    page_payloads = CP.build_subject_page_payloads(
                        run_object=self.ro,
                        table=self.capability_table,
                        participant_id=pid,
                        capacity_class=cclass,
                        base_class_row=base_row,
                        incarnation_min=int(incarnation_min),
                        incarnation_max=int(incarnation_max),
                        admitted_at_ms=ts,
                        expires_at_ms=expires_at_ms,
                        page_size=int(page_size),
                    )

                # Phase 1: collect quorum partial signatures for record + capability pages
                fan_req: dict[str, Any] = {
                    "admission_request_b64": base64.b64encode(admission_request_raw).decode("ascii"),
                    "record_payload_b64": base64.b64encode(cbor.encode(rec_payload)).decode("ascii"),
                    "page_payloads_b64": {
                        str(idx): base64.b64encode(cbor.encode(pp)).decode("ascii")
                        for idx, pp in page_payloads
                    },
                }
                responses = self._fanout("/sign-admit", fan_req, min_ok=self.threshold, ok_field="record_sig_b64")
                rec_sigs: dict[str, bytes] = {}
                page_sigs: dict[int, dict[str, bytes]] = {idx: {} for idx, _ in page_payloads}
                refusal_statuses: list[str] = []
                for _url, rbody, rerr in responses:
                    if rbody and rbody.get("ok"):
                        vid = str(rbody["validator_id"])
                        if vid not in self.vmap:
                            continue
                        rec_sigs[vid] = base64.b64decode(rbody["record_sig_b64"])
                        for idx, _ in page_payloads:
                            ps_b64 = (rbody.get("page_sigs_b64") or {}).get(str(idx))
                            if ps_b64:
                                page_sigs[idx][vid] = base64.b64decode(ps_b64)
                    elif rbody and rbody.get("status"):
                        refusal_statuses.append(str(rbody["status"]))

                if len(rec_sigs) < self.threshold:
                    if "RATE_LIMITED" in refusal_statuses:
                        raise DynError(D.RATE_LIMITED, "validators rate-limited admission request")
                    if "REFUSED_CAPACITY" in refusal_statuses:
                        raise DynError(D.REFUSED_CAPACITY, "validators refused admission due to capacity limits")
                    if "REVOKED" in refusal_statuses:
                        raise DynError(D.REVOKED, "validators refused admission: revoked/denied")
                    raise self._short_of_signatures(responses, len(rec_sigs), "the admission record")

                # Keep deterministic exact quorum (or all collected sorted)
                chosen_vids = sorted(rec_sigs)[: self.threshold]
                rec_raw = OA.assemble_quorum_envelope(
                    self.ro,
                    OA.DOMAIN_ADMISSION_RECORD,
                    rec_payload,
                    {v: rec_sigs[v] for v in chosen_vids},
                )
                OA.verify_admission_record(
                    rec_raw,
                    run_object=self.ro,
                    participant_id=pid,
                    node_pubkey=pub,
                    capacity_class=cclass,
                    now_ms=ts,
                )

                assembled_pages: list[tuple[int, bytes]] = []
                for idx, pp in page_payloads:
                    p_raw = OA.assemble_quorum_envelope(
                        self.ro,
                        OA.DOMAIN_CAPABILITY_PAGE,
                        pp,
                        {v: page_sigs[idx][v] for v in chosen_vids},
                    )
                    assembled_pages.append((idx, p_raw))

                # Phase 2: sign hash-chained log entry (PREPARE) + log head (COMMIT-SIGN) with roll-forward puts
                commit_puts_b64: list[list[str]] = [
                    [self.reader.cap_page_suffix(pid, idx), base64.b64encode(p_raw).decode("ascii")]
                    for idx, p_raw in assembled_pages
                ]
                commit_puts_b64.append([self.reader.admit_suffix(pid), base64.b64encode(rec_raw).decode("ascii")])

                next_seq = cur_seq + 1
                le_payload = {
                    "v": 1,
                    "binding": S.binding_of(self.ro),
                    "seq": next_seq,
                    "prev_digest": prev_digest,
                    "entry_kind": "admit",
                    "participant_id": pid,
                    "record_digest": ids.sha256(rec_raw),
                    "min_incarnation": 0,
                    "record_seq": next_rseq,
                    "timestamp_ms": ts,
                }
                le_responses = self._fanout(
                    "/sign-log-entry",
                    {
                        "signed_record_b64": base64.b64encode(rec_raw).decode("ascii"),
                        "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    },
                    min_ok=self.threshold,
                    ok_field="log_entry_sig_b64",
                )
                le_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                    for _, rb, _ in le_responses
                    if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                }
                if len(le_sigs) < self.threshold:
                    if any("PREPARED_CONFLICT" in str((rb or {}).get("error", "")) for _, rb, _ in le_responses):
                        self._recover_pending_locked()
                        head_doc, participants = self.reader.verify_log_integrity()
                        cur_seq = 0 if head_doc is None else int(head_doc["seq"])
                        prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
                        working = {} if participants is None else dict(participants)
                        next_seq = cur_seq + 1
                        # sealed attestation only: the commit rolled forward just now may have given this
                        # record's device to its own participant
                        attest_taken = _attest_service().recheck_plan(self, attest_plan, [pid])
                        if attest_taken:
                            raise attest_taken[pid]
                        le_payload["seq"] = next_seq
                        le_payload["prev_digest"] = prev_digest
                        le_responses = self._fanout(
                            "/sign-log-entry",
                            {
                                "signed_record_b64": base64.b64encode(rec_raw).decode("ascii"),
                                "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                                "commit_puts_b64": commit_puts_b64,
                            },
                            min_ok=self.threshold,
                            ok_field="log_entry_sig_b64",
                        )
                        le_sigs = {
                            str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                            for _, rb, _ in le_responses
                            if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                        }
                if len(le_sigs) > 0 and len(le_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(le_sigs) < self.threshold:
                    raise self._short_of_signatures(le_responses, len(le_sigs), "log entry")
                le_vids = sorted(le_sigs)[: self.threshold]
                le_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_ENTRY, le_payload, {v: le_sigs[v] for v in le_vids}
                )
                OA._apply_log_entry_to_state(working, le_payload)
                new_digest = ids.sha256(le_raw)
                new_root = OA.compute_log_state_root(working)
                adm_cnt, rev_cnt = OA._state_counts(working)
                lh_payload = {
                    "v": 1,
                    "binding": S.binding_of(self.ro),
                    "seq": next_seq,
                    "head_digest": new_digest,
                    "state_root": new_root,
                    "admitted_count": adm_cnt,
                    "revoked_count": rev_cnt,
                    "updated_at_ms": ts,
                }
                lh_responses = self._fanout(
                    "/sign-log-head",
                    {
                        "log_head_payload_b64": base64.b64encode(cbor.encode(lh_payload)).decode("ascii"),
                        "signed_log_entry_b64": base64.b64encode(le_raw).decode("ascii"),
                        "commit_puts_b64": commit_puts_b64,
                    },
                    min_ok=self.threshold,
                    ok_field="log_head_sig_b64",
                )
                lh_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_head_sig_b64"])
                    for _, rb, _ in lh_responses
                    if rb and rb.get("ok") and rb.get("log_head_sig_b64")
                }
                if len(lh_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(lh_sigs) < self.threshold:
                    raise self._short_of_signatures(lh_responses, len(lh_sigs), "log head")
                lh_vids = sorted(lh_sigs)[: self.threshold]
                lh_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_HEAD, lh_payload, {v: lh_sigs[v] for v in lh_vids}
                )

                # Atomically publish pages, admission record, log entry, and log head in one txn revision
                atomic_puts: list[tuple[str, bytes]] = [
                    (self.reader.cap_page_suffix(pid, idx), p_raw) for idx, p_raw in assembled_pages
                ]
                atomic_puts.extend(
                    [
                        (self.reader.admit_suffix(pid), rec_raw),
                        (OA.log_entry_suffix(next_seq), le_raw),
                        (OA.KEY_LOG_HEAD, lh_raw),
                    ]
                )
                try:
                    self.reader.put_many_atomic(
                        atomic_puts,
                        expect_head_raw=self._built_on_head_raw(head_doc),
                        **_attest_service().commit_guard(self, attest_plan, [pid]),
                    )
                except Exception:
                    self._needs_recovery = True
                    raise
                self.reader.verify_log_integrity()
                self.capacity.record_admit(pid, cclass, now_ms=ts)

                self._admitted_total += 1
                store_bytes = sum(len(v) for _, v in atomic_puts)
                self._store_keys_written_total += len(atomic_puts)
                self._store_bytes_written_total += store_bytes
                return {
                    "ok": True,
                    "participant_id": pid,
                    "record_id": rec_payload["record_id"],
                    "record_seq": next_rseq,
                    "log_seq": next_seq,
                    "capacity_class": cclass,
                    "record_b64": base64.b64encode(rec_raw).decode("ascii"),
                    "join_token_b64": base64.b64encode(OA.OPEN_ADMIT_TOKEN).decode("ascii"),
                    "expiry_unix_ms": expires_at_ms,
                    "quorum_signers": chosen_vids,
                    "pages_written": len(assembled_pages),
                    "store_keys_written": len(atomic_puts),
                    "store_bytes_written": store_bytes,
                }
            except DynError:
                self._refused_total += 1
                raise

    def revoke(
        self,
        *,
        revoke_request_raw: bytes,
        source_key: str = "local",
    ) -> dict[str, Any]:
        # The operator's signature is checked FIRST, outside every lock, and only a request an operator
        # signed is counted against the address's revocation rate. Counted before the check, requests
        # nobody signed from the address an operator calls from used the rate up, and the operator's
        # revocations were answered 429 for as long as such a flood lasted. A request nobody signed
        # costs one signature check and never waits on the revocation lock.
        try:
            _require(
                isinstance(revoke_request_raw, (bytes, bytearray)) and bool(revoke_request_raw),
                D.REFUSED_AUTH,
                "signed revoke_request_raw required",
            )
            ts = int(self.clock())
            req_doc = OA.verify_revocation_request(bytes(revoke_request_raw), run_object=self.ro, now_ms=ts)
        except DynError:
            self._refused_total += 1
            raise
        if not self.revoke_limiter.allow(source_key):
            self._refused_total += 1
            raise DynError(D.RATE_LIMITED, "admission coordinator revocation rate limit exceeded")
        # Revocation runs on its own dedicated lock (_revoke_lock) for the replay check and
        # quorum record signing so it never queues behind admission batches, then preempts
        # admission batches with urgent=True on _op_lock for the atomic log append (N5).
        with self._revoke_lock:
            ts = int(self.clock())
            pid = str(req_doc["participant_id"])
            reason = str(req_doc["reason"])
            min_incarnation = int(req_doc["min_incarnation"])
            req_nonce = bytes(req_doc["nonce"])
            _require(
                self._replay.check_and_record(("revoke", pid, req_nonce), ts),
                D.REFUSED_AUTH,
                "replayed revocation request refused",
            )
            binding = S.binding_of(self.ro)
            rid_hash = ids.sha256(cbor.encode({"b": binding, "p": pid, "m": min_incarnation, "t": ts})).hex()[:32]
            rev_payload = {
                "v": 1,
                "binding": binding,
                "revoke_id": f"revoke-{rid_hash}",
                "participant_id": pid,
                "min_incarnation": min_incarnation,
                "revoked_at_ms": ts,
                "reason": reason,
            }
            rev_req_b64 = base64.b64encode(bytes(revoke_request_raw)).decode("ascii")
            r_responses = self._fanout(
                "/sign-revoke",
                {
                    "revoke_request_b64": rev_req_b64,
                    "revoke_payload_b64": base64.b64encode(cbor.encode(rev_payload)).decode("ascii"),
                },
                min_ok=self.threshold,
                ok_field="revoke_sig_b64",
                lane="revoke",
            )
            rev_sigs = {
                str(rb["validator_id"]): base64.b64decode(rb["revoke_sig_b64"])
                for _, rb, _ in r_responses
                if rb and rb.get("ok") and rb.get("revoke_sig_b64")
            }
            if len(rev_sigs) < self.threshold:
                raise self._short_of_signatures(r_responses, len(rev_sigs), "revocation")
            rev_vids = sorted(rev_sigs)[: self.threshold]
            rev_raw = OA.assemble_quorum_envelope(
                self.ro, OA.DOMAIN_REVOCATION_RECORD, rev_payload, {v: rev_sigs[v] for v in rev_vids}
            )

            with self._op_lock.hold(urgent=True):
                if self._needs_recovery:
                    self._recover_pending_locked()
                head_doc, participants = self.reader.verify_log_integrity()
                cur_seq = 0 if head_doc is None else int(head_doc["seq"])
                prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
                working = {} if participants is None else {k: dict(v) for k, v in participants.items()}

                next_seq = cur_seq + 1
                le_payload = {
                    "v": 1,
                    "binding": binding,
                    "seq": next_seq,
                    "prev_digest": prev_digest,
                    "entry_kind": "revoke",
                    "participant_id": pid,
                    "record_digest": ids.sha256(rev_raw),
                    "min_incarnation": int(min_incarnation),
                    "record_seq": 0,
                    "timestamp_ms": ts,
                }
                rev_commit_puts = [[self.reader.revoke_suffix(pid), base64.b64encode(rev_raw).decode("ascii")]]
                le_responses = self._fanout(
                    "/sign-log-entry",
                    {
                        "signed_record_b64": base64.b64encode(rev_raw).decode("ascii"),
                        "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                        "commit_puts_b64": rev_commit_puts,
                    },
                    min_ok=self.threshold,
                    ok_field="log_entry_sig_b64",
                    lane="revoke",
                )
                le_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                    for _, rb, _ in le_responses
                    if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                }
                if len(le_sigs) < self.threshold:
                    if any("PREPARED_CONFLICT" in str((rb or {}).get("error", "")) for _, rb, _ in le_responses):
                        self._recover_pending_locked()
                        head_doc, participants = self.reader.verify_log_integrity()
                        cur_seq = 0 if head_doc is None else int(head_doc["seq"])
                        prev_digest = OA.ZERO_DIGEST if head_doc is None else bytes(head_doc["head_digest"])
                        working = {} if participants is None else {k: dict(v) for k, v in participants.items()}
                        next_seq = cur_seq + 1
                        le_payload["seq"] = next_seq
                        le_payload["prev_digest"] = prev_digest
                        le_responses = self._fanout(
                            "/sign-log-entry",
                            {
                                "signed_record_b64": base64.b64encode(rev_raw).decode("ascii"),
                                "log_entry_payload_b64": base64.b64encode(cbor.encode(le_payload)).decode("ascii"),
                                "commit_puts_b64": rev_commit_puts,
                            },
                            min_ok=self.threshold,
                            ok_field="log_entry_sig_b64",
                            lane="revoke",
                        )
                        le_sigs = {
                            str(rb["validator_id"]): base64.b64decode(rb["log_entry_sig_b64"])
                            for _, rb, _ in le_responses
                            if rb and rb.get("ok") and rb.get("log_entry_sig_b64")
                        }
                if len(le_sigs) > 0 and len(le_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(le_sigs) < self.threshold:
                    raise self._short_of_signatures(le_responses, len(le_sigs), "revoke log entry")
                le_vids = sorted(le_sigs)[: self.threshold]
                le_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_ENTRY, le_payload, {v: le_sigs[v] for v in le_vids}
                )
                OA._apply_log_entry_to_state(working, le_payload)
                new_digest = ids.sha256(le_raw)
                new_root = OA.compute_log_state_root(working)
                adm_cnt, rev_cnt = OA._state_counts(working)
                lh_payload = {
                    "v": 1,
                    "binding": binding,
                    "seq": next_seq,
                    "head_digest": new_digest,
                    "state_root": new_root,
                    "admitted_count": adm_cnt,
                    "revoked_count": rev_cnt,
                    "updated_at_ms": ts,
                }
                lh_responses = self._fanout(
                    "/sign-log-head",
                    {
                        "log_head_payload_b64": base64.b64encode(cbor.encode(lh_payload)).decode("ascii"),
                        "signed_log_entry_b64": base64.b64encode(le_raw).decode("ascii"),
                        "commit_puts_b64": rev_commit_puts,
                    },
                    min_ok=self.threshold,
                    ok_field="log_head_sig_b64",
                    lane="revoke",
                )
                lh_sigs = {
                    str(rb["validator_id"]): base64.b64decode(rb["log_head_sig_b64"])
                    for _, rb, _ in lh_responses
                    if rb and rb.get("ok") and rb.get("log_head_sig_b64")
                }
                if len(lh_sigs) < self.threshold:
                    self._needs_recovery = True
                if len(lh_sigs) < self.threshold:
                    raise self._short_of_signatures(lh_responses, len(lh_sigs), "revoke log head")
                lh_vids = sorted(lh_sigs)[: self.threshold]
                lh_raw = OA.assemble_quorum_envelope(
                    self.ro, OA.DOMAIN_LOG_HEAD, lh_payload, {v: lh_sigs[v] for v in lh_vids}
                )

                try:
                    self.reader.put_many_atomic(
                        [
                            (self.reader.revoke_suffix(pid), rev_raw),
                            (OA.log_entry_suffix(next_seq), le_raw),
                            (OA.KEY_LOG_HEAD, lh_raw),
                        ],
                        expect_head_raw=self._built_on_head_raw(head_doc),
                    )
                except Exception:
                    self._needs_recovery = True
                    raise
                self.reader.verify_log_integrity()
                self._fanout("/confirm-commit", {}, min_ok=self.threshold, timeout_s=0.5)
                self.capacity.release_slot(pid)
                self._revoked_total += 1

                return {
                    "ok": True,
                    "participant_id": pid,
                    "revoke_id": rev_payload["revoke_id"],
                    "log_seq": next_seq,
                    "min_incarnation": int(min_incarnation),
                    "quorum_signers": rev_vids,
                }


class CoordinatorHTTPServer(_BoundedThreadingHTTPServer):
    """Classes, each with its own worker threads and its own bounds: "revoke" (POST /revoke and nothing
    else), "admit" (POST /admit), "release" (POST /release), "other" (/healthz, /stats). Everything else,
    a known path with a query string included, is answered 404 by the front thread. So nothing a caller
    with no key can send takes a thread or a waiting place a revocation needs, and of the revocation
    class itself one address holds at most REVOKE_PER_ADDR places (a request nobody signed leaves a
    worker in well under a millisecond: its signature is checked before anything else is done)."""

    max_body_bytes = 256 * 1024
    max_buffered_bytes = 64 * 1024 * 1024
    max_buffered_bytes_per_addr = 8 * 1024 * 1024
    CONTROL_WORKERS = 64
    REVOKE_WORKERS = 16
    REVOKE_PER_ADDR = 8
    RELEASE_WORKERS = 32
    OTHER_WORKERS = 16
    SMALL_BODY_BYTES = 32 * 1024

    def __init__(self, server_address: tuple[str, int], coordinator: DistributedAdmissionCoordinator, *,
                 max_workers: int = 256, role: str = "all") -> None:
        # role "all": one listener for everything (as before). With a revocation listener configured:
        # "public" answers POST /revoke 404 at the headers, before any body (the public port cannot reach
        # revocation code at all); "revocation" takes POST /revoke and /healthz and nothing else.
        if role not in self.LISTENER_ROLES:
            raise ValueError(f"unknown listener role {role!r}")
        self.role = role
        self.coordinator = coordinator
        super().__init__(server_address, _CoordinatorHandler, max_workers=max_workers)
        admit_workers = max(16, int(max_workers) - self.CONTROL_WORKERS)
        self._admit_pool = concurrent.futures.ThreadPoolExecutor(max_workers=admit_workers, thread_name_prefix="admit")
        self._revoke_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.REVOKE_WORKERS, thread_name_prefix="revoke")
        self._release_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.RELEASE_WORKERS, thread_name_prefix="release")
        self._other_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.OTHER_WORKERS, thread_name_prefix="other")
        self._control_pool = self._revoke_pool
        admit_limit = self.backlog_per_worker * admit_workers
        with self._class_lock:
            self._classes = {
                # many honest learners may share one address (and a whole test fleet one host): half of the
                # class, not a handful
                "admit": _RequestClass("admit", self._admit_pool, admit_limit, max(16, admit_limit // 2),
                                       self.max_body_bytes),
                "revoke": _RequestClass("revoke", self._revoke_pool, 16 * self.REVOKE_WORKERS,
                                        self.REVOKE_PER_ADDR, self.SMALL_BODY_BYTES),
                "release": _RequestClass("release", self._release_pool, 16 * self.RELEASE_WORKERS,
                                         4 * self.RELEASE_WORKERS, self.SMALL_BODY_BYTES),
                "other": _RequestClass("other", self._other_pool, 16 * self.OTHER_WORKERS,
                                       2 * self.OTHER_WORKERS, 0),
            }
            if getattr(coordinator, "content_key_gateway", None) is not None:
                # epoch content keys (sealed): a class of its own, so key requests never take a place
                # an admission or a revocation needs; bodies are bounded (a request is about 3 KiB)
                self._content_key_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.RELEASE_WORKERS, thread_name_prefix="content-key")
                self._classes["content_key"] = _RequestClass(
                    "content_key", self._content_key_pool, 16 * self.RELEASE_WORKERS, 4 * self.RELEASE_WORKERS, 128 * 1024)

    _ROUTES = {("POST", "/admit"): "admit", ("POST", "/revoke"): "revoke", ("POST", "/release"): "release",
               ("POST", "/attest-challenge"): "admit", ("POST", "/attest-evidence"): "admit",
               ("GET", "/healthz"): "other", ("GET", "/stats"): "other"}

    def _request_class(self, method: str, path: str, headers: Sequence[bytes] = ()) -> str | None:
        cls = self._ROUTES.get((method, path))
        if cls is None and "content_key" in self._classes and self.role != "revocation":
            # sealed transport_security.content_keys only: the gateway's own exact paths
            _gw = getattr(self.coordinator, "content_key_gateway", None)
            return "content_key" if (_gw is not None and _gw.route(method, path)) else None
        if self.role == "public" and cls == "revoke":
            return None
        if self.role == "revocation" and not (cls == "revoke" or (method, path) == ("GET", "/healthz")):
            return None
        return cls

    def _busy_reply(self, cls: str) -> tuple[int, dict[str, Any]]:
        if cls == "admit":
            return 429, {"ok": False, "status": D.RATE_LIMITED.name, "error": "admission workers busy; retry"}
        return 503, {"ok": False, "error": "server busy"}

    # Ruling 3 with the latency lane's approval (shared public addresses): the request an address gives up at
    # its connection bound is answered 429, which both join clients wait out and repeat; it was closed without
    # an answer, and a join client does not ask again after that. Which connection is given up is unchanged.
    ADDRESS_BOUND_RETRY_AFTER_S = 1

    def _address_bound_reply(self) -> tuple[int, dict[str, Any], int] | None:
        return 429, {"ok": False, "status": D.RATE_LIMITED.name, "scope": "address",
                     "error": "too many connections from this address; retry",
                     "retry_after_s": self.ADDRESS_BOUND_RETRY_AFTER_S}, self.ADDRESS_BOUND_RETRY_AFTER_S


class _CoordinatorHandler(http.server.BaseHTTPRequestHandler):
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
        _said_hooks.http_refused(self.server, code, obj, self.client_address[0])
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/healthz", "/stats"):
            self._send_json(200, {"ok": True, **self.server.coordinator.stats()})  # type: ignore[attr-defined]
            return
        _gw = getattr(self.server.coordinator, "content_key_gateway", None)  # type: ignore[attr-defined]
        if _gw is not None and _gw.route("GET", self.path):
            self._send_json(*_gw.handle("GET", self.path, None))
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if getattr(self.server, "_closing", False):
            self.close_connection = True
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = -1
        if length <= 0 or length > 256 * 1024:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"})
            return
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return
        coord: DistributedAdmissionCoordinator = self.server.coordinator  # type: ignore[attr-defined]
        src_ip = str(self.client_address[0]) if self.client_address else "unknown"
        try:
            if self.path.startswith("/attest-"):     # sealed attestation only (mesh.control.attestation_service)
                if not coord.admit_limiter.allow(src_ip):
                    raise DynError(D.RATE_LIMITED, "admission coordinator per-source rate limit exceeded")
                return self._send_json(200, _attest_service().coordinator_http(coord, self.path, req))
            _gw = getattr(coord, "content_key_gateway", None)
            if _gw is not None and _gw.route("POST", self.path):
                self._send_json(*_gw.handle("POST", self.path, req))
                return
            if self.path == "/admit":
                req_b64 = req.get("admission_request_b64")
                if not req_b64:
                    raise DynError(D.REFUSED_SIGNATURE, "signed admission_request_b64 proof of possession required")
                res = coord.admit(
                    admission_request_raw=base64.b64decode(req_b64),
                    source_key=src_ip,
                    incarnation_min=int(req.get("incarnation_min", 1)),
                    incarnation_max=int(req.get("incarnation_max", 200)),
                    ttl_ms=(int(req["ttl_ms"]) if req.get("ttl_ms") is not None else None),
                )
                from mesh.control import validator_set as _VS
                _links = _VS.links_b64(coord.ro)
                if _links:
                    # sealed validator rotation only: the signed links from the sealed validator set to the set
                    # that signed this record (a joining learner has no control store; it verifies each link)
                    res = dict(res, validator_set_links_b64=_links)
                self._send_json(200, res)
                return
            if self.path == "/revoke":
                rev_req_b64 = req.get("revoke_request_b64")
                if not rev_req_b64:
                    raise DynError(D.REFUSED_AUTH, "signed revoke_request_b64 required")
                res = coord.revoke(revoke_request_raw=base64.b64decode(rev_req_b64), source_key=src_ip)
                self._send_json(200, res)
                return
            if self.path == "/release":
                rel_req_b64 = req.get("release_request_b64")
                if not rel_req_b64:
                    raise DynError(D.REFUSED_AUTH, "signed participant release_request_b64 required")
                res = coord.release(release_request_raw=base64.b64decode(rel_req_b64), source_key=src_ip)
                self._send_json(200, res)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})
        except DynError as exc:
            # 429 and 503: the request was NOT judged and a join client asks again; 403: an answer
            code = 429 if exc.status == D.RATE_LIMITED else (503 if exc.status == D.RETRY_UNAVAILABLE else 403)
            self._send_json(code, {"ok": False, "status": exc.status.name, "error": str(exc)})
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})


def start_coordinator_server(
    *,
    host: str,
    port: int,
    coordinator: DistributedAdmissionCoordinator,
    revoke_host: str | None = None,
    revoke_port: int | None = None,
) -> CoordinatorHTTPServer:
    srv = make_coordinator_servers(host=host, port=port, coordinator=coordinator,
                                   revoke_host=revoke_host, revoke_port=revoke_port)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    return srv


def _serve_revocation_listener(srv: _BoundedThreadingHTTPServer) -> None:
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, name="revocation-accept",
                     daemon=True).start()


def make_coordinator_servers(
    *, host: str, port: int, coordinator: DistributedAdmissionCoordinator,
    revoke_host: str | None = None, revoke_port: int | None = None,
    tls: Mapping[str, Any] | None = None,
) -> CoordinatorHTTPServer:
    """The coordinator's listener(s). With ``revoke_port`` given, revocation has its own listener
    (``srv.revocation_server``, already serving) and the returned public one refuses /revoke.
    ``tls`` (keyword arguments of ``enable_tls``): every listener serves TLS."""
    if revoke_port is None:
        srv = CoordinatorHTTPServer((host, int(port)), coordinator)
        if tls:
            srv.enable_tls(**tls)
        return srv
    rev = CoordinatorHTTPServer((revoke_host or host, int(revoke_port)), coordinator, max_workers=16,
                                role="revocation")
    try:
        srv = CoordinatorHTTPServer((host, int(port)), coordinator, role="public")
    except BaseException:
        rev.server_close()
        raise
    if tls:
        rev.enable_tls(**tls)
        srv.enable_tls(**tls)
    srv.revocation_server = rev
    _serve_revocation_listener(rev)
    return srv


def make_signer_servers(
    *, host: str, port: int, signer: ValidatorSigner,
    revoke_host: str | None = None, revoke_port: int | None = None,
    tls: Mapping[str, Any] | None = None,
) -> ValidatorSignerHTTPServer:
    """The signer's listener(s), as ``make_coordinator_servers``."""
    if revoke_port is None:
        srv = ValidatorSignerHTTPServer((host, int(port)), signer)
        if tls:
            srv.enable_tls(**tls)
        return srv
    rev = ValidatorSignerHTTPServer((revoke_host or host, int(revoke_port)), signer, max_workers=8,
                                    role="revocation")
    try:
        srv = ValidatorSignerHTTPServer((host, int(port)), signer, role="public")
    except BaseException:
        rev.server_close()
        raise
    if tls:
        rev.enable_tls(**tls)
        srv.enable_tls(**tls)
    srv.revocation_server = rev
    _serve_revocation_listener(rev)
    return srv


def _ensure_single_seed_dir(vdir: Path, seed_path: Path) -> None:
    """Refuse to start a signer if its host directory holds more than one validator seed (Item 6)."""
    if not seed_path.is_file():
        raise SystemExit(f"validator seed file does not exist: {seed_path}")
    seed_files = [p.resolve() for p in sorted(vdir.glob("*.seed"))]
    if len(seed_files) > 1:
        raise SystemExit(
            f"REFUSED_MULTI_KEY_DIR: validator directory {vdir} contains {len(seed_files)} .seed files "
            f"({[p.name for p in seed_files]}); each validator host directory may hold ONLY its own seed"
        )
    if seed_files and seed_path.resolve() not in seed_files:
        raise SystemExit(f"REFUSED_MULTI_KEY_DIR: seed {seed_path} is not the sole seed in {vdir}")


def main(argv: Sequence[str] | None = None) -> int:
    from mesh.control import open_admission_cli as OAC
    from mesh.wire import envelope as _env

    ap = argparse.ArgumentParser(description="Distributed validator open-admission service")
    sub = ap.add_subparsers(dest="role", required=True)

    p_s = sub.add_parser("signer", help="Run ONE isolated validator signer process (holds only its own seed)")
    p_s.add_argument("--work-dir", type=Path, default=None)
    p_s.add_argument("--run-object", type=Path, default=None)
    p_s.add_argument("--etcd-endpoints", default="")
    p_s.add_argument("--etcd-cluster-id", default="")
    p_s.add_argument("--validator-id", required=True)
    p_s.add_argument("--validator-dir", type=Path, default=None, help="Host dir holding ONLY this validator's seed")
    p_s.add_argument("--seed-file", type=Path, default=None)
    p_s.add_argument("--bind", default="127.0.0.1")
    p_s.add_argument("--port", required=True, type=int)
    p_s.add_argument("--revoke-port", type=int, default=None,
                     help="Own listener for revocation signing (keep it off the public network); with it the "
                          "main port refuses /sign-revoke")
    p_s.add_argument("--revoke-bind", default=None, help="Address of the revocation listener (default: --bind)")
    p_s.add_argument("--state-file", type=Path, default=None)
    p_s.add_argument("--admit-rate", type=float, default=200.0)
    p_s.add_argument("--admit-burst", type=int, default=400)
    p_s.add_argument("--revoke-rate", type=float, default=100.0)
    p_s.add_argument("--revoke-burst", type=int, default=200)
    p_s.add_argument("--joiner-rate", type=float, default=10.0)
    p_s.add_argument("--joiner-burst", type=int, default=20)
    p_s.add_argument("--pending-join-ttl-ms", type=int, default=60_000)
    p_s.add_argument("--production", action="store_true")
    p_s.add_argument("--allow-legacy-unmarked-run-object", action="store_true")
    p_s.add_argument("--tls-ca", type=Path, default=None, help="Run CA (required when the run seals tls_required)")
    p_s.add_argument("--tls-cert", type=Path, default=None, help="This signer's run CA leaf (role admission_signer)")
    p_s.add_argument("--tls-key", type=Path, default=None)
    p_s.add_argument("--attestation-release-dir", type=Path, default=None,
                     help="Directory of signed releases (sealed attestation / learner_protection): golden measurements, "
                          "code identities and this host's verify library of the protection library are read from it")

    p_c = sub.add_parser("coordinator", help="Run stateless quorum coordinator (holds zero validator seeds)")
    p_c.add_argument("--work-dir", type=Path, default=None)
    p_c.add_argument("--run-object", type=Path, default=None)
    p_c.add_argument("--capability-table", type=Path, default=None)
    p_c.add_argument("--etcd-endpoints", default="")
    p_c.add_argument("--etcd-cluster-id", default="")
    p_c.add_argument("--state-dir", type=Path, default=None)
    p_c.add_argument("--coordinator-seed-file", type=Path, default=None, help="32-byte Ed25519 coordinator seed sealed in RunObject coordinator_pubkeys")
    p_c.add_argument("--validator-url", action="append", required=True)
    p_c.add_argument("--validator-revoke-url", action="append", default=None,
                     help="Each signer's revocation listener, one per --validator-url, in the same order")
    p_c.add_argument("--revoke-port", type=int, default=None,
                     help="Own listener for POST /revoke (keep it off the public network); with it the main "
                          "port refuses /revoke before the body")
    p_c.add_argument("--revoke-bind", default=None, help="Address of the revocation listener (default: --bind)")
    p_c.add_argument("--bind", default="127.0.0.1")
    p_c.add_argument("--port", required=True, type=int)
    p_c.add_argument("--admit-rate", type=float, default=50.0)
    p_c.add_argument("--admit-burst", type=int, default=100)
    p_c.add_argument("--revoke-rate", type=float, default=100.0)
    p_c.add_argument("--revoke-burst", type=int, default=200)
    p_c.add_argument("--pending-join-ttl-ms", type=int, default=60_000)
    p_c.add_argument("--rpc-timeout-s", type=float, default=2.0)
    p_c.add_argument("--max-batch-size", type=int, default=32)
    p_c.add_argument("--no-bootstrap-head", action="store_true")
    p_c.add_argument("--production", action="store_true")
    p_c.add_argument("--allow-legacy-unmarked-run-object", action="store_true")
    p_c.add_argument("--tls-ca", type=Path, default=None, help="Run CA (required when the run seals tls_required)")
    p_c.add_argument("--tls-cert", type=Path, default=None, help="The coordinator's server leaf (role admission_coordinator)")
    p_c.add_argument("--tls-key", type=Path, default=None)
    p_c.add_argument("--tls-client-cert", type=Path, default=None,
                     help="The coordinator's client leaf presented to the validator signers (role admission_coordinator)")
    p_c.add_argument("--tls-client-key", type=Path, default=None)

    from mesh.control import production_policy as _PP

    args = ap.parse_args(argv)
    if args.production and args.allow_legacy_unmarked_run_object:
        raise SystemExit(
            "REFUSED_CONFLICTING_FLAGS: validator_admission_service: --allow-legacy-unmarked-run-object "
            "cannot be combined with --production"
        )
    work = args.work_dir.resolve() if args.work_dir is not None else None
    if args.run_object is not None:
        ro = _PP.verify_and_enforce_run_object_file(
            args.run_object.resolve(),
            env=os.environ,
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            where="validator_admission_service",
            as_system_exit=True,
        )
        table = None
        if getattr(args, "capability_table", None) is not None:
            table = S.validate_capability_limits(args.capability_table.resolve().read_bytes(), ro)
        elif work is not None:
            try:
                _, table = OAC.load_run_and_capability_table(work)
            except Exception:
                table = None
    elif work is not None:
        try:
            ro, table = OAC.load_run_and_capability_table(
                work,
                require_production=bool(args.production),
                allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            )
        except _PP.ProductionPolicyError as exc:
            raise SystemExit(str(exc)) from None
    else:
        raise SystemExit("either --work-dir or --run-object is required")

    from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls
    _set_sealed_tls(ro)
    from mesh.runtime.backbone import tls as _btls
    _tls_sealed = _btls.is_sealed_tls_required(ro)
    _mtls_sealed = _btls.is_mtls_control_enforced(ro)
    _tls_given = [a for a in (args.tls_ca, args.tls_cert, args.tls_key) if a is not None]
    if _tls_sealed and len(_tls_given) != 3:
        raise SystemExit(
            f"REFUSED_TLS_REQUIRED: validator_admission_service:{args.role}: the sealed RunObject requires TLS on "
            "this listener; --tls-ca, --tls-cert and --tls-key are required (plaintext HTTP is refused)"
        )
    if _tls_given and len(_tls_given) != 3:
        raise SystemExit(f"REFUSED_TLS_CONFIG: validator_admission_service:{args.role}: --tls-ca, --tls-cert and --tls-key go together")
    _listener_tls: dict[str, Any] | None = None
    _signer_tls: _SignerTLS | None = None
    try:
        if len(_tls_given) == 3:
            if args.role == "signer":
                # mutual TLS: only the coordinator's certificate role may call a signer
                _listener_tls = signer_listener_tls(
                    ro, ca_path=args.tls_ca, cert_path=args.tls_cert, key_path=args.tls_key,
                    where="validator_admission_service:signer")
            else:
                _listener_tls = {
                    "context": admission_server_tls_context(
                        ca_path=args.tls_ca, cert_path=args.tls_cert, key_path=args.tls_key,
                        role=_btls.ROLE_ADMISSION_COORDINATOR, require_client_cert=False, run_object=ro,
                        what="admission coordinator"),
                    "what": "admission coordinator",
                }
        if args.role == "coordinator":
            _btls.enforce_admission_tls_urls(
                [*args.validator_url, *(args.validator_revoke_url or ())], what="validator signer", run_object=ro)
            _cli_given = [a for a in (args.tls_client_cert, args.tls_client_key) if a is not None]
            if _tls_sealed and _mtls_sealed and len(_cli_given) != 2:
                raise SystemExit(
                    "REFUSED_MTLS_CONTROL: validator_admission_service:coordinator: sealed mtls_control requires "
                    "--tls-client-cert and --tls-client-key (the certificate the validator signers demand)"
                )
            if args.tls_ca is not None:
                _signer_tls = _SignerTLS.build(ca_path=args.tls_ca, cert_path=args.tls_client_cert,
                                               key_path=args.tls_client_key, run_object=ro)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    # production runs only (launch policy, security lane row G6): refuse to start with too few descriptors
    _PP.enforce_admission_open_file_limit(ro, where=f"validator_admission_service:{args.role}")

    eps = [e.strip() for e in str(args.etcd_endpoints or "").split(",") if e.strip()]
    store = OAC.open_etcd_store(
        work_dir=(None if eps else work),
        etcd_endpoints=(eps or None),
        cluster_id_hex=(args.etcd_cluster_id or None),
    )
    from mesh.control.client import follow_members_if_sealed
    follow_members_if_sealed(store, ro)

    if args.role == "signer":
        if args.validator_dir is not None:
            vdir = args.validator_dir.resolve()
            seed_path = (
                args.seed_file.resolve()
                if args.seed_file is not None
                else (
                    (vdir / f"{args.validator_id}.seed")
                    if (vdir / f"{args.validator_id}.seed").is_file()
                    else (vdir / "validator.seed")
                )
            )
            _ensure_single_seed_dir(vdir, seed_path)
        elif args.seed_file is not None:
            seed_path = args.seed_file.resolve()
            vdir = seed_path.parent
            _ensure_single_seed_dir(vdir, seed_path)
        else:
            raise SystemExit("signer requires --validator-dir (or --seed-file)")
        seed = seed_path.read_bytes()
        state_path = args.state_file if args.state_file is not None else (vdir / f"{args.validator_id}.signer_state.json")
        hwm_path = vdir / f"{args.validator_id}.open-admit-hwm.json"
        signer = ValidatorSigner(
            validator_id=args.validator_id,
            validator_seed=seed,
            run_object=ro,
            store=store,
            state_path=state_path,
            admit_rate_per_source_s=args.admit_rate,
            admit_rate_burst=args.admit_burst,
            revoke_rate_per_source_s=args.revoke_rate,
            revoke_rate_burst=args.revoke_burst,
            joiner_rate_per_s=args.joiner_rate,
            joiner_rate_burst=args.joiner_burst,
            pending_join_ttl_ms=args.pending_join_ttl_ms,
        )
        if args.attestation_release_dir is not None:
            signer.attestation_release_dir = args.attestation_release_dir.resolve()
        if signer.reader is not None:
            signer.reader = OA.OpenAdmissionStoreReader(
                store, ro, partition=signer.partition, hwm_path=hwm_path,
            )
        __import__("mesh.control.blackout_quorum", fromlist=["x"]).start_witness_for_signer(ro, store, validator_id=args.validator_id, seed=seed, state_dir=vdir, work_dir=work)  # sealed relay_tier_policy.blackout_reentry only
        from mesh.control import validator_set as _VS
        # sealed validator rotation only: this validator signs the next link of the validator set with its one
        # key, for an order the run's operator key signed, and keeps what it signed at each sequence on disk
        signer.link_signer = (_VS.LinkSigner(ro, args.validator_id, seed, state_path=vdir / f"{args.validator_id}.validator_set_links.json")
                              if _VS.enabled(ro) else None)
        from mesh.control import content_keys as _CK
        if _CK.policy_from_run_object(ro)["mode"] == "required":
            # sealed transport_security.content_keys: this validator's share holder lives here
            from mesh.control import content_key_service as _CKS

            def _ck_revocation_lookup(pid: str, _reader=signer.reader):
                if _reader is None or _reader.is_revoked(pid):
                    raise DynError(D.REVOKED, "validator-signed open admission revocation")
                return None

            def _ck_attestation_revocations(_store=store):
                row, _rev = _store.get("admission-attest-revocation")
                return None if row is None else bytes(row.value)

            try:
                signer.content_keys = _CKS.SignerContentKeys(
                    ro, validator_id=args.validator_id, validator_seed=seed, key_dir=vdir,
                    revocation_lookup=_ck_revocation_lookup,
                    attestation_revocation_lookup=(_ck_attestation_revocations if store is not None else None))
            except _CK.ContentKeyError as exc:
                raise SystemExit(str(exc)) from None
            print(f"[validator-signer] CONTENT_KEYS holder ready validator_id={args.validator_id} "
                  f"epochs={signer.content_keys.holder.epochs()}", flush=True)
        srv = make_signer_servers(host=args.bind, port=int(args.port), signer=signer,
                                  revoke_host=args.revoke_bind, revoke_port=args.revoke_port, tls=_listener_tls)
        _rev = srv.revocation_server
        print(f"[validator-signer] READY validator_id={args.validator_id} bind={args.bind}:{srv.server_port}"
              + (f" revoke_bind={_rev.server_address[0]}:{_rev.server_port}" if _rev is not None else "")
              + ((" tls=mutual" if _listener_tls.get("client_roles") else " tls=server") if _listener_tls else ""),
              flush=True)
        try:
            srv.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    coord_seed_path = args.coordinator_seed_file
    if coord_seed_path is None and work is not None:
        cand = work / "keys" / "admission-coordinator.seed"
        if cand.is_file():
            coord_seed_path = cand
    if coord_seed_path is None or not Path(coord_seed_path).is_file():
        raise SystemExit(
            "coordinator requires --coordinator-seed-file (or <work-dir>/keys/admission-coordinator.seed) "
            "matching sealed RunObject open_admission.coordinator_pubkeys"
        )
    coord_seed = Path(coord_seed_path).resolve().read_bytes()
    coord = DistributedAdmissionCoordinator(
        run_object=ro,
        capability_table=table,
        store=store,
        validator_urls=args.validator_url,
        revoke_validator_urls=args.validator_revoke_url,
        rpc_timeout_s=args.rpc_timeout_s,
        rate_limit_per_source_s=args.admit_rate,
        rate_limit_burst=args.admit_burst,
        revoke_rate_limit_per_source_s=args.revoke_rate,
        revoke_rate_limit_burst=args.revoke_burst,
        pending_join_ttl_ms=args.pending_join_ttl_ms,
        coordinator_seed=coord_seed,
        max_batch_size=args.max_batch_size,
        signer_tls=_signer_tls,
    )
    if args.state_dir is not None:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        coord.reader = OA.OpenAdmissionStoreReader(
            store, ro, partition=coord.partition, hwm_path=(args.state_dir / "coordinator-open-admit-hwm.json"),
        )
    if not args.no_bootstrap_head:
        try:
            boot = coord.bootstrap_log_head()
            print(f"[admission-coordinator] LOG_HEAD_READY {json.dumps(boot, sort_keys=True)}", flush=True)
        except Exception as exc:
            print(f"[admission-coordinator] WARN log head bootstrap deferred: {exc}", flush=True)
    try:
        recov = coord.recover_pending()
        if recov.get("recovered"):
            print(f"[admission-coordinator] RECOVERED_PENDING {json.dumps(recov, sort_keys=True)}", flush=True)
    except Exception as exc:
        coord._needs_recovery = True
        print(f"[admission-coordinator] WARN pending recovery deferred: {exc}", flush=True)
    from mesh.control import content_keys as _CK
    if _CK.policy_from_run_object(ro)["mode"] == "required":
        # sealed transport_security.content_keys: this listener is the gateway to the validators' share holders
        from mesh.control import content_key_service as _CKS
        coord.content_key_gateway = _CKS.Gateway(
            ro, validator_urls=args.validator_url,
            call_validator=lambda url, path, payload: coord._call_validator(url, path, payload, timeout_s=10.0, lane="content-key"))
        print("[admission-coordinator] CONTENT_KEYS gateway ready", flush=True)
    srv = make_coordinator_servers(host=args.bind, port=int(args.port), coordinator=coord,
                                   revoke_host=args.revoke_bind, revoke_port=args.revoke_port, tls=_listener_tls)
    _rev = srv.revocation_server
    print(f"[admission-coordinator] READY bind={args.bind}:{srv.server_port} validators={len(args.validator_url)}"
          + (f" revoke_bind={_rev.server_address[0]}:{_rev.server_port}" if _rev is not None else "")
          + (" tls=server" if _listener_tls else ""), flush=True)
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
