"""Unified production canon streaming reader backed by etcd ``DataAuthority``.

ONE production path (fixes P0-1, P0-2, P0-3, P1-1, P1-2, P1-6):
- Grant authority: fleet etcd ``DataAuthority`` via ``TrainerDataClient`` (``DynGrant`` gRPC).
- Byte transport: authenticated TLS HTTP/1.1 keep-alive pool against pinned
  ``RunObject['canon_corpus']['block_server_urls']`` with automatic replica failover.
- Integrity: client recomputes ``seam_safe_epoch_block``, verifies decompressed SHA-256,
  and verifies Mode-1 Merkle inclusion proof against ``RunObject['canon_corpus']['manifest_merkle_root']``.
- Outage resilience (P0-2): transient network/5xx errors retry in background with backoff
  WITHOUT dropping held grants or fencing the node; ``pull()`` returns ``None`` so the
  trainer waits cleanly while supervisor membership heartbeats remain live.
- Exact-token checkpoint resume (P0-3): tracks exact ``(range_id, part_idx, member, epoch,
  rank, block_idx, doc_idx, token_offset)`` cursor and resumes at the exact next token with
  no duplicate and no gap on both same-incarnation and superseding-incarnation restarts.
- Corrupt-block isolation (P1-6): loud digest refusal, immediate replica failover, and
  signed ``report_corrupt`` to ``DataAuthority`` for quarantine without cascading fences.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import queue
import socket
import ssl
import struct
import threading
import time
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mesh.runtime.backbone import pq_kex as _pq_kex
from mesh.control import schema as S
from mesh.data.canon_authority_state import CanonManifestStore, canon_parts_from_interval
from mesh.data.canon_schedule import (
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    in_block_doc_rotation,
    seam_safe_epoch_block,
)
from mesh.data.canon_server import parse_block_frame
from mesh.data.canon_trust import (
    verify_block_commitment,
    verify_canon_manifest,
    verify_canon_revision,
)
from mesh.data.canon_zstd import decompress as zstd_decompress
from mesh.data.completed_tokens import CompletedTokens
from mesh.data.fleet_stream import CorpusIdentity, TokenBatch, _BASE_ISSUE_TRANSIENT, _ISSUE_TRANSIENT
from mesh.data.trainer import TrainerDataClient
from mesh.wire import cbor, ids
from mesh.wire.stability_switches import (
    canon_sign_serialize_enabled,
    transient_refusal_retry_enabled,
    unfenced_auth_retry_s,
)
from mesh.wire.status import DynError, DynStatus as D, RefusalReason

# Grant issue statuses retried in CanonFleetStream producer loops (must cover every
# status in fleet_stream._ISSUE_TRANSIENT, plus RATE_LIMITED / REFUSED_STATE).
_BASE_CANON_GRANT_RETRYABLE: frozenset[D] = _BASE_ISSUE_TRANSIENT | frozenset({
    D.RATE_LIMITED,
    D.REFUSED_STATE,
})
_CANON_GRANT_RETRYABLE: frozenset[D] = _ISSUE_TRANSIENT | frozenset({
    D.RATE_LIMITED,
    D.REFUSED_STATE,
    D.REFUSED_PREDECESSOR,
})


# Exit code of a training process that ends itself under sealed outage.no_progress_exit_s.
NO_PROGRESS_EXIT_CODE = 86


def _effective_canon_grant_retryable() -> frozenset[D]:
    return _CANON_GRANT_RETRYABLE if transient_refusal_retry_enabled() else _BASE_CANON_GRANT_RETRYABLE
_DEFAULT_GRANT_PREDECESSOR_MAX_STALL_S = 600.0


def _grant_predecessor_max_stall_s() -> float:
    raw = os.environ.get("MESH_GRANT_PREDECESSOR_MAX_STALL_S", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return _DEFAULT_GRANT_PREDECESSOR_MAX_STALL_S


__all__ = [
    "CanonBlockHttpError",
    "CanonManifestRefreshError",
    "CanonBlockIntegrityError",
    "CanonTlsPinError",
    "CanonBlockContentCorruptionError",
    "CanonHttpClient",
    "CanonFleetStream",
    "CanonStreamingReader",
    "verify_and_fetch_val_artifacts",
]

log = logging.getLogger(__name__)


def _ensure_canon_logger(logger: logging.Logger) -> None:
    if not logging.getLogger().handlers and not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False


class CanonBlockHttpError(RuntimeError):
    """Transient transport, auth-outage, or HTTP 5xx/unreachable error talking to a block server."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        backpressure: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.backpressure = bool(backpressure)


def _health_routing_enabled() -> bool:
    return os.environ.get("MESH_CANON_HEALTH_ROUTING", "0").strip().lower() in ("1", "true", "yes", "on")


def _replica_spread_mode() -> str:
    return os.environ.get("MESH_CANON_REPLICA_SPREAD", "off").strip().lower()


class CanonManifestRefreshError(CanonBlockHttpError):
    """Retriable manifest revision refresh failure (stale server, HTTP error, or verification refusal)."""


class CanonBlockIntegrityError(RuntimeError):
    """Base error for integrity or TLS pin failures on canon HTTP responses."""


class CanonTlsPinError(CanonBlockIntegrityError):
    """Systemic TLS certificate pin mismatch (NEVER block corruption or quarantine)."""


class CanonBlockContentCorruptionError(CanonBlockIntegrityError):
    """Verified cryptographic content-hash/Merkle mismatch on fully read block bytes."""


class CanonHttpClient:
    """Thread-safe authenticated TLS HTTP/1.1 keep-alive client with health-based failover & backpressure."""

    def __init__(
        self,
        server_urls: Sequence[str],
        *,
        auth_signer: Callable[[str, str], dict[str, str]] | None = None,
        tls_cert_sha256: bytes | None = None,
        timeout_s: float = 15.0,
        preferred_replica: int | str | None = None,
        failover_cooldown_s: float = 15.0,
        max_failover_cooldown_s: float = 120.0,
        spread_key: str | None = None,
        health_routing: bool | None = None,
        replica_spread: bool | None = None,
        tls_ca_path: str | Path | None = None,
    ) -> None:
        if not server_urls:
            raise ValueError("at least one canon block server URL is required")
        self.urls = [str(u).rstrip("/") for u in server_urls]
        from mesh.runtime.backbone.tls import enforce_canon_tls_urls
        enforce_canon_tls_urls(self.urls)
        self._parsed = [urllib.parse.urlsplit(u) for u in self.urls]
        self._auth_signer = auth_signer
        self._auth_sign_lock = threading.Lock()
        self._tls_sha256 = bytes(tls_cert_sha256) if tls_cert_sha256 else None
        self._tls_ca_path = str(tls_ca_path).strip() if tls_ca_path else ""
        self.timeout_s = float(timeout_s)
        self._failover_cooldown_s = max(0.5, float(failover_cooldown_s))
        self._max_failover_cooldown_s = max(self._failover_cooldown_s, float(max_failover_cooldown_s))
        self._health_routing = _health_routing_enabled() if health_routing is None else bool(health_routing)
        self._tls = threading.local()
        self._preferred_idx = 0
        self._unhealthy_until: dict[int, float] = {}
        self._consecutive_failures: dict[int, int] = {}
        self._throughput_ewma: dict[int, float] = {}  # bytes/sec EWMA (alpha=0.3)
        self.failover_events: int = 0
        self.backpressure_events: int = 0
        self.requests_by_url: dict[str, int] = {u: 0 for u in self.urls}
        self._pref_lock = threading.Lock()
        self._closed = False
        if preferred_replica is not None and str(preferred_replica).strip() != "":
            self.select_replica(preferred_replica)
        elif spread_key and len(self.urls) > 1:
            if replica_spread is not None:
                do_spread = bool(replica_spread)
            else:
                mode = _replica_spread_mode()
                do_spread = (mode in ("1", "true", "yes", "on")) or (mode == "auto" and len(self.urls) >= 3)
            if do_spread:
                digest = hashlib.blake2b(str(spread_key).encode("utf-8"), digest_size=8).digest()
                self._preferred_idx = int.from_bytes(digest, "little") % len(self.urls)

    @property
    def preferred_url(self) -> str:
        with self._pref_lock:
            return self.urls[self._preferred_idx]

    def select_replica(self, selector: int | str) -> str:
        """Select a preferred replica strictly from the signed ``self.urls`` allow-list."""
        idx: int | None = None
        if isinstance(selector, int) and not isinstance(selector, bool):
            if 0 <= selector < len(self.urls):
                idx = selector
            else:
                raise DynError(
                    D.REFUSED_POLICY,
                    f"replica index {selector} out of range for signed urls (count={len(self.urls)})",
                )
        elif isinstance(selector, str):
            raw = selector.strip().rstrip("/")
            if raw.isdigit():
                i = int(raw)
                if 0 <= i < len(self.urls):
                    idx = i
                else:
                    raise DynError(
                        D.REFUSED_POLICY,
                        f"replica index {i} out of range for signed urls (count={len(self.urls)})",
                    )
            else:
                for i, u in enumerate(self.urls):
                    if u == raw:
                        idx = i
                        break
                if idx is None:
                    raise DynError(
                        D.REFUSED_POLICY,
                        f"selected replica URL {raw!r} is not in signed RunObject block_server_urls",
                    )
        else:
            raise DynError(D.REFUSED_POLICY, f"unsupported replica selector type: {type(selector).__name__}")
        with self._pref_lock:
            self._preferred_idx = idx
            self._unhealthy_until.pop(idx, None)
            self._consecutive_failures.pop(idx, None)
        return self.urls[idx]

    def mark_healthy(self, url_idx: int, *, nbytes: int = 0, elapsed_s: float = 0.0) -> None:
        with self._pref_lock:
            self._unhealthy_until.pop(url_idx, None)
            self._consecutive_failures.pop(url_idx, None)
            self.requests_by_url[self.urls[url_idx]] = self.requests_by_url.get(self.urls[url_idx], 0) + 1
            if self._health_routing and nbytes > 0 and elapsed_s > 0.0:
                bps = float(nbytes) / max(1e-4, float(elapsed_s))
                prev = self._throughput_ewma.get(url_idx)
                self._throughput_ewma[url_idx] = bps if prev is None else (0.3 * bps + 0.7 * prev)
            if self._preferred_idx != url_idx:
                now = time.monotonic()
                if self._unhealthy_until.get(self._preferred_idx, 0.0) > now:
                    self._preferred_idx = url_idx

    def _pick_failover_target_locked(self, failed_idx: int, now: float) -> int | None:
        n = len(self.urls)
        if n <= 1:
            return None
        healthy = [
            (failed_idx + off) % n
            for off in range(1, n)
            if self._unhealthy_until.get((failed_idx + off) % n, 0.0) <= now
        ]
        if not healthy:
            return None
        if self._health_routing and len(healthy) > 1:
            # Prefer unmeasured candidates to discover fast replicas, otherwise highest throughput EWMA.
            healthy.sort(key=lambda i: (0 if i not in self._throughput_ewma else 1, -self._throughput_ewma.get(i, 0.0)))
        return healthy[0]

    def mark_backpressure(self, url_idx: int, *, retry_after_s: float = 2.0, reason: str = "") -> None:
        now = time.monotonic()
        cooldown = max(1.0, min(self._max_failover_cooldown_s, float(retry_after_s)))
        switched_from = None
        switched_to = None
        with self._pref_lock:
            self.backpressure_events += 1
            self._unhealthy_until[url_idx] = max(self._unhealthy_until.get(url_idx, 0.0), now + cooldown)
            if len(self.urls) > 1 and self._preferred_idx == url_idx:
                cand = self._pick_failover_target_locked(url_idx, now)
                if cand is not None:
                    switched_from = self.urls[url_idx]
                    switched_to = self.urls[cand]
                    self._preferred_idx = cand
                    self.failover_events += 1
        log.warning(
            "CANON_REPLICA_BACKPRESSURE url=%s cooldown_s=%.1f backpressure_events=%d reason=%s",
            self.urls[url_idx],
            cooldown,
            self.backpressure_events,
            reason[:160],
        )
        if switched_from is not None and switched_to is not None:
            log.warning(
                "CANON_REPLICA_FAILOVER from_url=%s to_url=%s failover_events=%d reason=%s",
                switched_from,
                switched_to,
                self.failover_events,
                reason[:160],
            )

    def mark_failed(self, url_idx: int, *, reason: str = "") -> None:
        now = time.monotonic()
        switched_from = None
        switched_to = None
        with self._pref_lock:
            fails = self._consecutive_failures.get(url_idx, 0) + 1
            self._consecutive_failures[url_idx] = fails
            if self._health_routing:
                cooldown = min(self._max_failover_cooldown_s, self._failover_cooldown_s * (2 ** min(fails - 1, 4)))
            else:
                cooldown = self._failover_cooldown_s
            self._unhealthy_until[url_idx] = now + cooldown
            if len(self.urls) > 1 and self._preferred_idx == url_idx:
                cand = self._pick_failover_target_locked(url_idx, now)
                if cand is not None:
                    switched_from = self.urls[url_idx]
                    switched_to = self.urls[cand]
                    self._preferred_idx = cand
                    self.failover_events += 1
        if switched_from is not None and switched_to is not None:
            log.warning(
                "CANON_REPLICA_FAILOVER from_url=%s to_url=%s failover_events=%d reason=%s",
                switched_from,
                switched_to,
                self.failover_events,
                reason[:160],
            )

    def _get_conn(self, url_idx: int) -> http.client.HTTPConnection:
        conns: dict[int, http.client.HTTPConnection] = getattr(self._tls, "conns", None)
        if conns is None:
            conns = {}
            self._tls.conns = conns
        conn = conns.get(url_idx)
        if conn is None:
            p = self._parsed[url_idx]
            host = p.hostname or "127.0.0.1"
            port = p.port or (443 if p.scheme == "https" else 80)
            if p.scheme == "https":
                ca_file = (self._tls_ca_path or os.environ.get("MESH_CANON_TLS_CA") or "").strip()
                if ca_file and Path(ca_file).is_file():
                    from mesh.runtime.backbone.tls import cert_der_sha256
                    ca_pem = Path(ca_file).read_bytes()
                    if self._tls_sha256 is not None and cert_der_sha256(ca_pem) != self._tls_sha256:
                        raise CanonTlsPinError(
                            f"Run CA pin mismatch for {self.urls[url_idx]}"
                        )
                    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=ca_file)
                    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                    ctx.verify_mode = ssl.CERT_REQUIRED
                    ctx.check_hostname = True
                    self._using_run_ca = True
                else:
                    ctx = ssl.create_default_context()
                    if self._tls_sha256 is not None:
                        ctx.check_hostname = False
                        ctx.verify_mode = ssl.CERT_NONE
                    self._using_run_ca = False
                conn = http.client.HTTPSConnection(host, port, timeout=self.timeout_s, context=_pq_kex.apply_to_context(ctx))
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
            conns[url_idx] = conn
        return conn

    def _drop_conn(self, url_idx: int) -> None:
        conns = getattr(self._tls, "conns", None)
        if conns and url_idx in conns:
            try:
                conns[url_idx].close()
            except Exception:
                pass
            conns.pop(url_idx, None)

    def close(self) -> None:
        self._closed = True
        conns = getattr(self._tls, "conns", None)
        if conns:
            for c in list(conns.values()):
                try:
                    c.close()
                except Exception:
                    pass
            conns.clear()

    def _request_one_url(self, url_idx: int, path: str, *, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn(url_idx)
            headers = {"Connection": "keep-alive"}
            if self._auth_signer is not None:
                if canon_sign_serialize_enabled():
                    with self._auth_sign_lock:
                        headers.update(self._auth_signer(method, path))
                else:
                    headers.update(self._auth_signer(method, path))
            try:
                # Verify pinned TLS certificate BEFORE transmitting signed auth headers (M10 + B5)
                if (
                    self._parsed[url_idx].scheme == "https"
                    and self._tls_sha256 is not None
                    and not getattr(self, "_using_run_ca", False)
                ):
                    if conn.sock is None:
                        conn.connect()
                    if conn.sock is not None:
                        der = conn.sock.getpeercert(binary_form=True)
                        if not der or hashlib.sha256(der).digest() != self._tls_sha256:
                            raise CanonTlsPinError(
                                f"TLS certificate pin mismatch for {self.urls[url_idx]}"
                            )
                conn.request(method, path, headers=headers)
                if conn.sock is not None:
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                resp = conn.getresponse()
                body = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                cl_hdr = hdrs.get("content-length")
                if method != "HEAD" and cl_hdr is not None:
                    try:
                        expected_cl = int(cl_hdr)
                    except ValueError:
                        expected_cl = -1
                    if expected_cl >= 0 and len(body) != expected_cl:
                        self._drop_conn(url_idx)
                        raise CanonBlockHttpError(
                            f"short HTTP read from {self.urls[url_idx]}{path}: got={len(body)} want={expected_cl}"
                        )
                if resp.status == 429 or resp.status >= 500:
                    self._drop_conn(url_idx)
                    ra_s: float | None = None
                    if "retry-after" in hdrs:
                        try:
                            ra_s = max(0.5, float(hdrs["retry-after"]))
                        except ValueError:
                            ra_s = None
                    is_bp = (resp.status == 429) or (hdrs.get("x-mesh-backpressure") == "1") or (resp.status == 503 and ra_s is not None)
                    raise CanonBlockHttpError(
                        f"HTTP {resp.status} from {self.urls[url_idx]}{path}",
                        status_code=int(resp.status),
                        retry_after_s=ra_s,
                        backpressure=is_bp,
                    )
                return int(resp.status), hdrs, body
            except CanonBlockIntegrityError:
                self._drop_conn(url_idx)
                raise
            except (http.client.HTTPException, OSError, TimeoutError, CanonBlockHttpError) as exc:
                self._drop_conn(url_idx)
                last_exc = exc
                if self._health_routing and isinstance(exc, CanonBlockHttpError) and exc.backpressure:
                    raise
                if attempt == 0:
                    continue
                sc = exc.status_code if isinstance(exc, CanonBlockHttpError) else None
                ra = exc.retry_after_s if isinstance(exc, CanonBlockHttpError) else None
                bp = exc.backpressure if isinstance(exc, CanonBlockHttpError) else False
                raise CanonBlockHttpError(
                    f"{self.urls[url_idx]}{path}: {exc}",
                    status_code=sc,
                    retry_after_s=ra,
                    backpressure=bp,
                ) from exc
        raise CanonBlockHttpError(f"{self.urls[url_idx]}{path}: {last_exc}")

    def ordered_indices(self) -> list[int]:
        now = time.monotonic()
        with self._pref_lock:
            start = self._preferred_idx
            n = len(self.urls)
            base = [(start + i) % n for i in range(n)]
            healthy = [i for i in base if self._unhealthy_until.get(i, 0.0) <= now]
            cooled = [i for i in base if self._unhealthy_until.get(i, 0.0) > now]
            if self._health_routing:
                if len(healthy) > 2:
                    # Keep sticky preferred healthy URL first, rank remaining healthy by EWMA throughput.
                    head = healthy[0]
                    rest = healthy[1:]
                    rest.sort(key=lambda i: (0 if i not in self._throughput_ewma else 1, -self._throughput_ewma.get(i, 0.0)))
                    healthy = [head, *rest]
                cooled.sort(key=lambda i: self._unhealthy_until.get(i, 0.0))
        return healthy + cooled

    def get(self, path: str) -> tuple[int, dict[str, str], bytes, str]:
        """Try URLs in failover order; returns ``(status, headers, body, url_used)``.

        Any per-URL failure (including 401/403 from a replica that cannot reach etcd, 429/503
        backpressure, timeouts, connection resets, or 5xx) fails over to the next URL before raising.
        """
        last_exc: Exception | None = None
        auth_exc: DynError | None = None
        all_auth_refused = True
        tried = 0
        for idx in self.ordered_indices():
            tried += 1
            t0 = time.monotonic()
            try:
                status, hdrs, body = self._request_one_url(idx, path)
                if status == 200:
                    self.mark_healthy(idx, nbytes=len(body), elapsed_s=time.monotonic() - t0)
                    return status, hdrs, body, self.urls[idx]
                if status in (401, 403):
                    auth_exc = DynError(D.REFUSED_AUTH, f"block server auth refused ({status}) on {self.urls[idx]}{path}")
                    last_exc = CanonBlockHttpError(f"HTTP {status} on {self.urls[idx]}{path}", status_code=status)
                    self.mark_failed(idx, reason=f"HTTP {status}")
                    continue
                all_auth_refused = False
                last_exc = CanonBlockHttpError(f"HTTP {status} on {self.urls[idx]}{path}", status_code=status)
                self.mark_failed(idx, reason=f"HTTP {status}")
            except CanonBlockHttpError as exc:
                all_auth_refused = False
                last_exc = exc
                if self._health_routing and exc.backpressure:
                    self.mark_backpressure(idx, retry_after_s=exc.retry_after_s or 2.0, reason=str(exc))
                else:
                    self.mark_failed(idx, reason=str(exc))
                continue
            except CanonBlockIntegrityError as exc:
                all_auth_refused = False
                last_exc = exc
                self.mark_failed(idx, reason=str(exc))
                continue
        if tried > 0 and all_auth_refused and auth_exc is not None:
            raise auth_exc
        if isinstance(last_exc, CanonBlockIntegrityError):
            raise last_exc
        raise CanonBlockHttpError(f"all block servers failed for {path}: {last_exc}")


def verify_and_fetch_val_artifacts(
    http_client: CanonHttpClient,
    run_object: Mapping[str, Any],
    cache_dir: str | Path,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Fetch and fail-closed verify every hold-out validation artifact pinned in ``RunObject`` (P1-5)."""
    from mesh.data.canon_trust import verify_run_val_artifact
    policy = run_object.get("canon_corpus")
    if not policy:
        return {}
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, tuple[Path, dict[str, Any]]] = {}
    for row in policy["val_digests"]:
        name = str(row["name"])
        bin_name = f"{name}.u32.bin"
        side_name = f"{name}.u32.bin.json"
        bp = out_dir / bin_name
        sp = out_dir / side_name
        # Fetch if missing or digest doesn't already match cached copy
        need_fetch = True
        if bp.is_file() and sp.is_file():
            try:
                side_doc = verify_run_val_artifact(run_object, name, bp, sp)
                verified[name] = (bp, side_doc)
                need_fetch = False
            except DynError:
                need_fetch = True
        if need_fetch:
            st_b, _hb, raw_b, url_b = http_client.get(f"/val/{urllib.parse.quote(bin_name)}")
            if st_b != 200:
                raise DynError(D.REFUSED_DIGEST, f"failed fetching val binary {bin_name} from {url_b}: HTTP {st_b}")
            st_s, _hs, raw_s, url_s = http_client.get(f"/val/{urllib.parse.quote(side_name)}")
            if st_s != 200:
                raise DynError(D.REFUSED_DIGEST, f"failed fetching val sidecar {side_name} from {url_s}: HTTP {st_s}")
            tmp_b = bp.with_suffix(".bin.tmp")
            tmp_s = sp.with_suffix(".json.tmp")
            tmp_b.write_bytes(raw_b)
            tmp_s.write_bytes(raw_s)
            tmp_b.replace(bp)
            tmp_s.replace(sp)
            side_doc = verify_run_val_artifact(run_object, name, bp, sp)
            verified[name] = (bp, side_doc)
            log.info(
                "CANON_VAL_VERIFIED name=%s windows=%d seq_len=%d sha256=%s url=%s",
                name,
                int(row["n_windows"]),
                int(row["seq_len"]),
                row["sha256"].hex()[:16],
                url_b,
            )
    return verified


@dataclass
class _FetchedBlock:
    range_id: str
    part_idx: int
    part_tokens: int
    member: str
    plan_domain: str
    epoch: int
    rank: int
    block_idx: int
    tokens: np.ndarray        # uint32 1D array of exact rotated document tokens
    doc_boundaries: list[int] # token lengths of each doc segment inside ``tokens``
    fetch_s: float
    wire_bytes: int
    url_used: str
    is_replay_only: bool = False  # True if resuming from a checkpoint cursor whose part was already retired
    manifest_revision: int = 0


@dataclass
class _PreparedBatch:
    batch: TokenBatch
    doc_lengths: tuple[tuple[int, ...], ...]
    # (range_id, part_idx, part_tokens, is_replay_only, member, epoch, rank, block_idx, manifest_revision)
    part_completions: list[tuple[str, int, int, bool, str, int, int, int, int]]
    cursor_after: dict[str, Any]
    member_tokens: dict[str, int]
    domain_tokens: dict[str, int]
    primary_member: str = ""
    primary_domain: str = ""
    primary_block_idx: int = -1
    primary_tok_start: int = 0
    primary_tok_end: int = 0
    primary_range_id: str = ""
    primary_part_idx: int = 0
    primary_epoch: int = 0
    primary_rank: int = 0
    token_pos_start: int = 0
    token_pos_end: int = 0
    served_tokens: int = 0
    row_origins: tuple[dict[str, Any], ...] = ()


from mesh.guards.spot_span import note_trained as _span_note_trained  # noqa: E402  (no torch, no stream import at module level there)

ENV_ALLOW_LEGACY_CANON_CURSOR = "MESH_ALLOW_LEGACY_CANON_CURSOR"


def allow_legacy_canon_cursor_from_env() -> bool:
    return os.environ.get(ENV_ALLOW_LEGACY_CANON_CURSOR, "").strip().lower() in ("1", "true", "yes")


def validate_canon_resume_cursor(
    cursor: Mapping[str, Any] | None,
    *,
    allow_legacy_canon_cursor: bool | None = None,
) -> None:
    """Refuse pre-98b838993 canon checkpoint cursors lacking 'completed_units' unless opted in."""
    if cursor is None:
        return
    if isinstance(cursor, Mapping) and isinstance(cursor.get("completed_units"), list):
        return
    allow = (
        bool(allow_legacy_canon_cursor)
        if allow_legacy_canon_cursor is not None
        else allow_legacy_canon_cursor_from_env()
    )
    if not allow:
        raise DynError(
            D.REFUSED_STATE,
            "REFUSED_LEGACY_CANON_CURSOR: canon checkpoint cursor lacks required 'completed_units' "
            "field introduced in commit 98b838993; resuming a pre-98b838993 checkpoint uses a fallback "
            "skip rule that can drop an untrained block on multi-learner runs. Start fresh or pass "
            "--allow-legacy-canon-cursor to explicitly override.",
        )
    log.warning(
        "CANON_LEGACY_CURSOR_ALLOWED cursor missing 'completed_units' (pre-98b838993); "
        "proceeding because --allow-legacy-canon-cursor was explicitly set"
    )


class CanonFleetStream:
    """Unified production canon data stream backed by etcd ``DataAuthority`` + authenticated TLS block server."""

    # The values of a run that seals neither outage.refused_completion_abandon_s nor
    # outage.no_progress_exit_s (as the base commit). The constructor always sets both from the sealed
    # run object; these stand only for a stream that was built without its constructor.
    _abandon_refused_sealed = False
    _no_progress_exit_s = None

    def __init__(
        self,
        *,
        participant_id: str,
        incarnation: int,
        run_object: Mapping[str, Any],
        manifest_store: CanonManifestStore,
        client: TrainerDataClient,
        http_client: CanonHttpClient,
        control_pubkey: bytes,
        batch_rows: int = 1,
        seq_len: int = PRODUCTION_SEQ_LEN,
        prefetch_blocks: int = 4,
        prefetch_batches: int = 4,
        cursor_path: str | Path | None = None,
        initial_cursor: Mapping[str, Any] | None = None,
        allow_cursor_file_fallback: bool = False,
        completed_journal_path: str | Path | None = None,
        telemetry_every_batches: int = 10,
        start_immediately: bool = True,
        permission_source: Callable[[], Any] | None = None,
        fence_source: Callable[[], Any] | None = None,
        max_resume_gap_tokens: int | None = None,
        persistent_http_alarm_s: float = 30.0,
        persistent_http_alarm_attempts: int = 5,
        unreachable_alarm_s: float = 60.0,
        http_retry_initial_backoff_s: float = 0.5,
        http_retry_max_backoff_s: float = 5.0,
        persistent_grant_alarm_s: float = 30.0,
        persistent_grant_alarm_attempts: int = 5,
        grant_retry_initial_backoff_s: float = 0.25,
        grant_retry_max_backoff_s: float = 5.0,
        resume_settle_timeout_s: float = 120.0,
        allow_legacy_canon_cursor: bool | None = None,
    ) -> None:
        self.pid = str(participant_id)
        _ensure_canon_logger(log)
        self.inc = int(incarnation)
        self.run_object = dict(run_object)
        self.manifest_store = manifest_store
        self.client = client
        self.http = http_client
        self.control_pubkey = bytes(control_pubkey)
        self.batch_rows = int(batch_rows)
        self.seq_len = int(seq_len)
        self.run_genesis_id = str(self.run_object["run_genesis_id"])
        self.identity = CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, self.seq_len)

        self.consumed = CompletedTokens()
        self.input_journal = None
        self.numerical_journal = None
        self._cursor_path = Path(cursor_path) if cursor_path else None
        if completed_journal_path is not None:
            self._completed_journal_path: Path | None = Path(completed_journal_path)
        elif self._cursor_path is not None:
            self._completed_journal_path = self._cursor_path.parent / "canon-completed-journal.json"
        elif getattr(client, "path", None) is not None:
            self._completed_journal_path = Path(client.path).parent / "canon-completed-journal.json"
        else:
            self._completed_journal_path = None
        self._completed_journal_lock = threading.Lock()
        self._completed_journal: list[dict[str, Any]] = self._load_completed_journal()
        self._telemetry_every = max(1, int(telemetry_every_batches))

        self._stop_ev = threading.Event()
        self._fault_lock = threading.Lock()
        self._fault: BaseException | None = None

        # Active manifest state (upgrades seamlessly on revision change)
        self._manifest_lock = threading.RLock()
        self._manifest: dict[str, Any] = dict(manifest_store.manifest)
        self._members_by_name: dict[str, dict[str, Any]] = {
            str(m["member"]): dict(m) for m in self._manifest["members"]
        }

        # Producer state (owned by background producer thread after start)
        self._part_queue: deque[dict[str, Any]] = deque()
        self._prefetch_futures: deque[tuple[dict[str, Any], Future[_FetchedBlock]]] = deque()
        self._cur_block: _FetchedBlock | None = None
        self._cur_tok_off: int = 0
        self._cur_doc_idx: int = 0
        self._cur_doc_tok_off: int = 0
        self._batch_seq: int = 0
        self._token_pos: int = 0
        self._served_tokens: int = 0
        self._trained_batches: int = 0
        self._last_cursor: dict[str, Any] = {}
        self._cursor_lock = threading.Lock()
        self._max_resume_gap_tokens: int | None = (
            int(max_resume_gap_tokens) if max_resume_gap_tokens is not None else None
        )
        self.last_resume_data_gap: dict[str, Any] | None = None

        # In-flight batch metadata (keyed by batch_id)
        self._inflight: dict[bytes, _PreparedBatch] = {}
        self._last_pulled: _PreparedBatch | None = None
        self._outstanding: TokenBatch | None = None
        self._abandoned_fatal: bool = False
        self._input_batch: tuple[TokenBatch, tuple[dict[str, Any], ...]] | None = None

        # Honest background fetch & training metrics
        self._metrics_lock = threading.Lock()
        self.fetched_blocks = 0
        self.fetched_tokens = 0
        self.fetched_bytes = 0
        self.fetch_active_s = 0.0
        self.integrity_failures = 0
        self.outage_retries = 0
        self.corrupt_reports = 0
        self.manifest_refresh_errors = 0
        self.persistent_http_alarms = 0
        self.unreachable_alarms = 0
        self.grant_retries = 0
        self.persistent_grant_alarms = 0
        self._persistent_http_alarm_s = max(0.05, float(persistent_http_alarm_s))
        self._persistent_http_alarm_attempts = max(1, int(persistent_http_alarm_attempts))
        self._unreachable_alarm_s = max(0.05, float(unreachable_alarm_s))
        self._http_retry_initial_backoff_s = max(0.01, float(http_retry_initial_backoff_s))
        self._http_retry_max_backoff_s = max(self._http_retry_initial_backoff_s, float(http_retry_max_backoff_s))
        self._persistent_grant_alarm_s = max(0.05, float(persistent_grant_alarm_s))
        self._persistent_grant_alarm_attempts = max(1, int(persistent_grant_alarm_attempts))
        self._grant_retry_initial_backoff_s = max(0.01, float(grant_retry_initial_backoff_s))
        self._grant_retry_max_backoff_s = max(self._grant_retry_initial_backoff_s, float(grant_retry_max_backoff_s))
        self._grant_predecessor_max_stall_s = _grant_predecessor_max_stall_s()
        # Sealed grant retry rule; None (the block is not sealed) keeps the earlier waits.
        from mesh.participant import grant_retry as _grant_retry
        import random as _random
        self._issue_retry = _grant_retry.IssueRetry(_random.Random()) if _grant_retry.enabled(self.run_object) else None
        self._resume_settle_timeout_s = max(0.01, float(resume_settle_timeout_s))
        self._allow_legacy_canon_cursor = (
            bool(allow_legacy_canon_cursor)
            if allow_legacy_canon_cursor is not None
            else allow_legacy_canon_cursor_from_env()
        )
        self._pending_resume_mid: tuple[tuple[str, int, int, int], int] | None = None
        self._pre_ckpt_trained_keys: set[tuple[str, int, int, int]] = set()
        self._cursor_completed_units: list[list[Any]] = []
        self._cursor_completed_set: set[tuple[str, int, int, int]] = set()
        self.trained_tokens_total = 0
        self.member_tokens_trained: dict[str, int] = {}
        self.domain_tokens_trained: dict[str, int] = {}
        self._t_start = time.monotonic()
        self._last_complete_flush_mono = self._t_start
        self.complete_flushes = 0
        self.complete_parts_batched = 0

        # Load checkpoint cursor if present (P0-3 exact-token resume).
        # H2: NEVER silently fall back to the live crash-time cursor file when
        # initial_cursor is absent; that file reflects the crash step rather than
        # the restored model weights and would silently skip up to a full
        # checkpoint interval of tokens. Only an explicit same-incarnation opt-in
        # (allow_cursor_file_fallback=True) may read cursor_path directly.
        self._resume_cursor: dict[str, Any] | None = None
        if initial_cursor is not None:
            self._resume_cursor = dict(initial_cursor)
        elif self._cursor_path is not None and self._cursor_path.is_file():
            try:
                disk_cur = json.loads(self._cursor_path.read_text(encoding="utf-8"))
            except Exception as exc:
                disk_cur = None
                log.warning("ignoring unreadable cursor file %s: %s", self._cursor_path, exc)
            if isinstance(disk_cur, dict):
                same_owner = (
                    str(disk_cur.get("participant_id") or "") == self.pid
                    and int(disk_cur.get("incarnation", -1)) == self.inc
                )
                if allow_cursor_file_fallback and same_owner:
                    self._resume_cursor = disk_cur
                else:
                    log.warning(
                        "CANON_STALE_CURSOR_FILE_IGNORED path=%s pid=%s current_inc=%d "
                        "cursor_inc=%s cursor_batch_seq=%s cursor_tok_off=%s",
                        self._cursor_path,
                        self.pid[:12],
                        self.inc,
                        disk_cur.get("incarnation"),
                        disk_cur.get("batch_seq"),
                        disk_cur.get("token_offset"),
                    )

        if self._resume_cursor is not None:
            validate_canon_resume_cursor(
                self._resume_cursor,
                allow_legacy_canon_cursor=self._allow_legacy_canon_cursor,
            )
        if self._resume_cursor:
            self._batch_seq = int(self._resume_cursor.get("batch_seq", 0))
            self._token_pos = int(self._resume_cursor.get("token_pos", 0) or 0)
            self._served_tokens = int(self._resume_cursor.get("served_tokens", 0) or 0)
            raw_cu = self._resume_cursor.get("completed_units")
            if isinstance(raw_cu, list):
                for row in raw_cu:
                    if isinstance(row, (list, tuple)) and len(row) == 4:
                        k = (str(row[0]), int(row[1]), int(row[2]), int(row[3]))
                        if k not in self._cursor_completed_set:
                            self._cursor_completed_set.add(k)
                            self._cursor_completed_units.append([k[0], k[1], k[2], k[3]])
            restored_consumed = self._resume_cursor.get("consumed")
            if isinstance(restored_consumed, dict):
                self.consumed.input = int(restored_consumed.get("input", 0) or 0)
                self.consumed.unmasked = int(restored_consumed.get("unmasked", 0) or 0)
                self.consumed.abandoned = int(restored_consumed.get("abandoned", 0) or 0)
            self._last_cursor = dict(self._resume_cursor)
            log.info(
                "CANON_CURSOR_RESTORE pid=%s inc=%d member=%s epoch=%s rank=%s block_idx=%s tok_off=%s batch_seq=%d",
                self.pid[:12],
                self.inc,
                self._resume_cursor.get("member"),
                self._resume_cursor.get("epoch"),
                self._resume_cursor.get("rank"),
                self._resume_cursor.get("block_idx"),
                self._resume_cursor.get("token_offset"),
                self._batch_seq,
            )

        self._permission_source = permission_source
        self._fence_source = fence_source
        self._unfenced_auth_complete_started_mono: float | None = None
        self._start_lock = threading.Lock()
        self._started = False
        # Sealed legacy_trunk_home.outage keys of an internal work item (absent: as the base commit).
        from mesh.control import trunk_outage as _trunk_outage
        self._abandon_refused_sealed = _trunk_outage.sealed_int(run_object, "refused_completion_abandon_s") is not None
        self._no_progress_exit_s = _trunk_outage.sealed_int(run_object, "no_progress_exit_s")
        self._no_progress_poll_s = 1.0
        self._no_progress_exit = os._exit
        self._progress_mono = time.monotonic()
        self._prefetch_blocks = max(1, int(prefetch_blocks))
        self._ready_q: queue.Queue[_PreparedBatch] = queue.Queue(maxsize=max(1, int(prefetch_batches)))
        self._fetch_pool = ThreadPoolExecutor(max_workers=max(2, self._prefetch_blocks), thread_name_prefix="canon-fetch")
        self._producer_th = threading.Thread(target=self._producer_loop, name="canon-producer", daemon=True)
        if start_immediately:
            self._ensure_started()

    def _ensure_started(self) -> None:
        with self._start_lock:
            if not self._started and not self._stop_ev.is_set():
                self._started = True
                self._producer_th.start()
                if self._no_progress_exit_s is not None:
                    self._progress_mono = time.monotonic()
                    threading.Thread(target=self._no_progress_loop, name="canon-no-progress", daemon=True).start()

    def _no_progress_loop(self) -> None:
        """Sealed ``outage.no_progress_exit_s``: the process ends itself when its data stream has started
        and no training step has completed for the sealed time, whatever holds it (a grant that is
        refused for good, a read that never returns, a pause). A stream that was stopped is not judged."""
        bound = float(self._no_progress_exit_s)
        while not self._stop_ev.wait(self._no_progress_poll_s):
            idle_s = time.monotonic() - self._progress_mono
            if idle_s < bound:
                continue
            # No lock is waited for here: whatever stalls the process may hold it.
            trained, retries = int(self._trained_batches), int(self.grant_retries)
            pending = len(self.client.state.get("pending") or [])
            line = (f"LEARNER_NO_PROGRESS_EXIT pid={self.pid[:12]} inc={self.inc} idle_s={idle_s:.1f} "
                    f"bound_s={int(bound)} trained_batches={trained} grant_retries={retries} "
                    f"pending_completions={pending} exit_code={NO_PROGRESS_EXIT_CODE}")
            try:
                print(line, flush=True)
                log.error("%s", line)
                for handler in logging.getLogger().handlers + log.handlers:
                    handler.flush()
            finally:
                self._no_progress_exit(NO_PROGRESS_EXIT_CODE)
            return

    def _wait_training_permitted(self) -> bool:
        if self._permission_source is None:
            return not self._stop_ev.is_set()
        while not self._stop_ev.is_set():
            if self._permission_source() is None:
                return True
            self._stop_ev.wait(0.2)
        return False

    @property
    def served_tokens(self) -> int:
        with self._metrics_lock:
            return int(self._served_tokens)

    @property
    def token_pos(self) -> int:
        with self._metrics_lock:
            return int(self._token_pos)

    def _note_served_clock(self, clk: int) -> None:
        clk_i = int(clk or 0)
        if clk_i > 0:
            with self._metrics_lock:
                if clk_i > self._served_tokens:
                    self._served_tokens = clk_i

    def _note_grant_served(self, grant: Mapping[str, Any]) -> None:
        self._note_served_clock(int(grant.get("issued_clock", 0) or 0))

    @classmethod
    def from_rank(
        cls,
        inputs: Any,
        *,
        state_path: str | Path,
        batch_rows: int = 1,
        completion_source: Any = None,
        initial_cursor: Mapping[str, Any] | None = None,
        max_resume_gap_tokens: int | None = None,
        allow_legacy_canon_cursor: bool | None = None,
    ) -> "CanonFleetStream":
        """Production mount entry called by ``InstalledNativeSources.mount`` and ``stream_for_inputs``."""
        ro = dict(inputs.run_object)
        policy = ro.get("canon_corpus")
        if policy is None:
            raise DynError(D.MISSING_FIELD, "CanonFleetStream requires RunObject.canon_corpus")
        urls = list(policy.get("block_server_urls") or [])
        if not urls:
            raise DynError(D.MISSING_FIELD, "RunObject.canon_corpus.block_server_urls is required in production")
        tls_pin = bytes(policy["server_tls_sha256"]) if "server_tls_sha256" in policy else None
        sign_fn = getattr(inputs, "sign_canon_http", None)
        control_pub = getattr(inputs, "control_pubkey", None)
        if control_pub is None and isinstance(inputs.manifest, CanonManifestStore):
            control_pub = inputs.manifest.control_pubkey
        if control_pub is None:
            raise DynError(D.REFUSED_AUTH, "control_pubkey missing for canon manifest verification")
        if not isinstance(inputs.manifest, CanonManifestStore):
            raise DynError(D.REFUSED_BINDING, "CanonFleetStream requires CanonManifestStore manifest")

        sp = Path(state_path)
        client = TrainerDataClient(
            inputs.participant_id,
            inputs.incarnation,
            ro,
            inputs.manifest,
            inputs.transport,
            lookup_range=inputs.lookup_range,
            state_path=sp,
            completion_source=completion_source,
        )
        preferred_replica = (
            os.environ.get("MESH_CANON_PREFERRED_REPLICA")
            or os.environ.get("MESH_CANON_PREFERRED_URL")
            or None
        )
        sealed_dynamic = bool(ro.get("open_admission") or ro.get("learner_tier"))
        http_client = CanonHttpClient(
            urls,
            auth_signer=sign_fn,
            tls_cert_sha256=tls_pin,
            timeout_s=15.0,
            preferred_replica=preferred_replica,
            spread_key=inputs.participant_id,
            health_routing=True if sealed_dynamic else None,
            replica_spread=(len(urls) >= 3) if sealed_dynamic else None,
        )
        vol_dir = sp.parent.parent if (sp.parent.name == "dyn" and (sp.parent.parent / "node.key").is_file()) else sp.parent
        cursor_path = vol_dir / "canon-cursor.json"
        return cls(
            participant_id=inputs.participant_id,
            incarnation=inputs.incarnation,
            run_object=ro,
            manifest_store=inputs.manifest,
            client=client,
            http_client=http_client,
            control_pubkey=control_pub,
            batch_rows=int(batch_rows),
            seq_len=int(ro.get("model", {}).get("sequence_length", PRODUCTION_SEQ_LEN)),
            cursor_path=cursor_path,
            initial_cursor=initial_cursor,
            start_immediately=False,
            permission_source=getattr(inputs, "permission_source", None),
            fence_source=getattr(inputs, "fence_source", None),
            max_resume_gap_tokens=max_resume_gap_tokens,
            allow_legacy_canon_cursor=allow_legacy_canon_cursor,
        )

    def bind_input_journal(self, journal: Any) -> None:
        self.input_journal = journal

    def bind_numerical_journal(self, journal: Any) -> None:
        self.numerical_journal = journal

    def _refresh_manifest_for_revision(self, target_rev: int) -> None:
        """Fetch and verify signed manifest >= target_rev across all servers; raise retriable alarm on failure (N2)."""
        with self._manifest_lock:
            current_rev = int(self._manifest["revision"])
            if current_rev >= target_rev:
                return
        errors: list[str] = []
        last_status: int | None = None
        for idx in self.http.ordered_indices():
            url = self.http.urls[idx]
            try:
                st, _hdrs, sraw = self.http._request_one_url(idx, "/v1/manifest.cbor")
            except (CanonBlockHttpError, CanonTlsPinError, DynError, OSError, TimeoutError, ConnectionError, ValueError) as exc:
                errors.append(f"{url}: {exc}")
                self.http.mark_failed(idx, reason=f"manifest_refresh:{exc}")
                continue
            if st != 200 or not sraw:
                last_status = st
                errors.append(f"{url}: HTTP {st}")
                self.http.mark_failed(idx, reason=f"manifest_http:{st}")
                continue
            with self._manifest_lock:
                current_rev = int(self._manifest["revision"])
                if current_rev >= target_rev:
                    return
                try:
                    new_m, _ver = verify_canon_revision(
                        self._manifest,
                        sraw,
                        control_pubkey=self.control_pubkey,
                        run_object=self.run_object,
                    )
                except (DynError, ValueError, KeyError, TypeError) as ver_exc:
                    errors.append(f"{url}: verify_revision: {ver_exc}")
                    continue
                if int(new_m["revision"]) < target_rev:
                    errors.append(f"{url}: manifest rev {new_m['revision']} < target {target_rev}")
                    continue
                self._manifest = new_m
                self._members_by_name = {str(m["member"]): dict(m) for m in new_m["members"]}
                log.info(
                    "CANON_MANIFEST_UPGRADED rev=%d members=%d url=%s digest=%s",
                    new_m["revision"],
                    len(self._members_by_name),
                    url,
                    new_m["manifest_sha256"][:16],
                )
                return

        with self._metrics_lock:
            self.manifest_refresh_errors += 1
            err_count = self.manifest_refresh_errors
        detail = "; ".join(errors) if errors else "no servers configured"
        if err_count == 1 or err_count % 5 == 0:
            log.error(
                "CANON_MANIFEST_REFRESH_ALARM pid=%s inc=%d target_rev=%d current_rev=%d errors=%d detail=%s",
                self.pid[:12],
                self.inc,
                target_rev,
                current_rev,
                err_count,
                detail,
            )
        raise CanonManifestRefreshError(
            f"failed refreshing manifest to rev {target_rev} (current={current_rev}): {detail}",
            status_code=last_status,
        )

    def _fetch_and_verify_block(self, unit: dict[str, Any]) -> _FetchedBlock:
        """Fetch one block over authenticated TLS with replica failover, coordinate & Merkle verification."""
        member = str(unit["member"])
        epoch = int(unit["epoch"])
        rank = int(unit["rank"])
        block_idx = int(unit["block_idx"])
        rev = int(unit["manifest_revision"])
        self._refresh_manifest_for_revision(rev)

        with self._manifest_lock:
            m_meta = self._members_by_name.get(member)
            if m_meta is None:
                log.error("CANON_SYSTEMIC_FETCH_ERROR reason=member_absent member=%s rev=%d", member, rev)
                raise CanonBlockHttpError(f"systemic: member {member!r} absent from verified manifest rev={rev}")
            train_blocks = int(m_meta["train_blocks"])
            plan_domain = str(m_meta.get("plan_domain", "unknown"))

        # P1-2: Never blindly trust block_idx from grant; recompute seam-safe coordinate client-side!
        # A coordinate mismatch is a systemic protocol/authority mismatch, NEVER block corruption (B5).
        expected_bidx = seam_safe_epoch_block(self.run_genesis_id, member, train_blocks, epoch, rank)
        if expected_bidx != block_idx:
            log.error(
                "CANON_SYSTEMIC_FETCH_ERROR reason=block_idx_mismatch member=%s epoch=%d rank=%d grant=%d expected=%d",
                member,
                epoch,
                rank,
                block_idx,
                expected_bidx,
            )
            raise CanonBlockHttpError(
                f"systemic: grant block_idx mismatch for {member} ep={epoch} rank={rank}: "
                f"grant={block_idx} expected={expected_bidx}"
            )

        path = f"/v1/block/{urllib.parse.quote(member)}/{block_idx}"
        content_corruption_errors: list[str] = []
        http_errors: list[str] = []
        last_http_status: int | None = None
        all_auth_errors = True
        tried_urls = 0

        for idx in self.http.ordered_indices():
            tried_urls += 1
            url = self.http.urls[idx]
            t0 = time.monotonic()
            try:
                status, _hdrs, raw_frame = self.http._request_one_url(idx, path)
                if status in (401, 403):
                    last_http_status = int(status)
                    log.warning(
                        "CANON_SERVER_AUTH_FAILOVER url=%s status=%d member=%s block_idx=%d",
                        url,
                        status,
                        member,
                        block_idx,
                    )
                    http_errors.append(f"{url}: HTTP {status}")
                    self.http.mark_failed(idx, reason=f"HTTP {status}")
                    continue
                if status != 200:
                    all_auth_errors = False
                    last_http_status = int(status)
                    http_errors.append(f"{url}: HTTP {status}")
                    self.http.mark_failed(idx, reason=f"HTTP {status}")
                    continue
                all_auth_errors = False
                # Step 1: Parse framing and decompress fully read bytes.
                # Parse errors, truncated frames, or zstd stream errors are systemic/transport faults,
                # NEVER block corruption (B5).
                try:
                    blk_ntok, blk_sha256, blk_class, entries, entries_wire, zstd_view, proof_obj, end = parse_block_frame(raw_frame, 0)
                    if end != len(raw_frame):
                        raise ValueError(f"trailing bytes in CNBK frame ({len(raw_frame) - end})")
                    raw_tokens = zstd_decompress(bytes(zstd_view), expected_size=blk_ntok * 4)
                    if len(raw_tokens) != int(blk_ntok) * 4:
                        raise ValueError(f"short decompressed block: got={len(raw_tokens)} want={int(blk_ntok) * 4}")
                except Exception as parse_exc:
                    with self._metrics_lock:
                        self.integrity_failures += 1
                    log.error(
                        "CANON_SYSTEMIC_FETCH_ERROR reason=frame_parse_or_decompress member=%s epoch=%d rank=%d block_idx=%d url=%s error=%s",
                        member,
                        epoch,
                        rank,
                        block_idx,
                        url,
                        parse_exc,
                    )
                    http_errors.append(f"{url}: parse/decompress: {parse_exc}")
                    self.http.mark_failed(idx, reason=f"parse:{parse_exc}")
                    continue

                # Step 2: Cryptographic content verification on fully read & decompressed bytes.
                # ONLY a content-hash / Merkle commitment mismatch counts as block corruption (B5)!
                try:
                    verify_block_commitment(
                        member_row=m_meta,
                        block_idx=block_idx,
                        blk_ntok=blk_ntok,
                        blk_sha256=blk_sha256,
                        blk_class=blk_class,
                        entries_wire=entries_wire,
                        raw_tokens=raw_tokens,
                        proof_obj=proof_obj,
                        control_pubkey=self.control_pubkey,
                        run_object=self.run_object,
                    )
                except DynError as ver_exc:
                    if ver_exc.status == D.REFUSED_DIGEST:
                        raise CanonBlockContentCorruptionError(f"content hash/Merkle mismatch: {ver_exc}") from ver_exc
                    raise CanonBlockHttpError(f"systemic verify error ({ver_exc.status.name}): {ver_exc}") from ver_exc
                elapsed = max(1e-6, time.monotonic() - t0)
                tok_arr = np.frombuffer(raw_tokens, dtype="<u4").copy()
                # Apply deterministic per-(epoch, block) document rotation matching assembler.py
                n_ent = int(entries.shape[0])
                if n_ent > 0:
                    rot = in_block_doc_rotation(self.run_genesis_id, member, epoch, block_idx, n_ent)
                    order = list(range(rot, n_ent)) + list(range(0, rot))
                    slices: list[np.ndarray] = []
                    doc_lens: list[int] = []
                    for ei in order:
                        off = int(entries["off"][ei])
                        ln = int(entries["len"][ei]) + int(entries["eos"][ei])
                        if ln > 0:
                            slices.append(tok_arr[off : off + ln])
                            doc_lens.append(ln)
                    final_tokens = np.concatenate(slices) if slices else tok_arr
                else:
                    final_tokens = tok_arr
                    doc_lens = [int(tok_arr.size)]

                with self._metrics_lock:
                    self.fetched_blocks += 1
                    self.fetched_tokens += int(final_tokens.size)
                    self.fetched_bytes += len(raw_frame)
                    self.fetch_active_s += elapsed
                    cum_fetch_tok_s = self.fetched_tokens / max(1e-6, self.fetch_active_s)
                self.http.mark_healthy(idx, nbytes=len(raw_frame), elapsed_s=elapsed)

                log.info(
                    "CANON_BLOCK_FETCHED pid=%s inc=%d range=%s member=%s domain=%s epoch=%d rank=%d "
                    "block_idx=%d ntok=%d wire_bytes=%d fetch_ms=%.1f blk_tok_s=%.1f cum_bg_fetch_tok_s=%.1f url=%s",
                    self.pid[:12],
                    self.inc,
                    str(unit["range_id"])[:12],
                    member,
                    plan_domain,
                    epoch,
                    rank,
                    block_idx,
                    int(final_tokens.size),
                    len(raw_frame),
                    elapsed * 1000.0,
                    float(final_tokens.size) / elapsed,
                    cum_fetch_tok_s,
                    url,
                )

                return _FetchedBlock(
                    range_id=str(unit["range_id"]),
                    part_idx=int(unit["part"]),
                    part_tokens=int(unit["tokens"]),
                    member=member,
                    plan_domain=plan_domain,
                    epoch=epoch,
                    rank=rank,
                    block_idx=block_idx,
                    tokens=final_tokens,
                    doc_boundaries=doc_lens,
                    fetch_s=elapsed,
                    wire_bytes=len(raw_frame),
                    url_used=url,
                    is_replay_only=bool(unit.get("is_replay_only", False)),
                    manifest_revision=rev,
                )
            except CanonBlockContentCorruptionError as exc:
                with self._metrics_lock:
                    self.integrity_failures += 1
                msg = f"{url}: {exc}"
                content_corruption_errors.append(msg)
                log.error(
                    "CANON_BLOCK_CONTENT_HASH_MISMATCH member=%s epoch=%d rank=%d block_idx=%d url=%s error=%s",
                    member,
                    epoch,
                    rank,
                    block_idx,
                    url,
                    exc,
                )
                self.http.mark_failed(idx, reason=f"content_hash_mismatch:{exc}")
                continue
            except CanonTlsPinError as exc:
                # TLS pin mismatch is a systemic cert/config fault, NEVER block corruption (B5)!
                log.error(
                    "CANON_SYSTEMIC_FETCH_ERROR reason=tls_pin_mismatch member=%s epoch=%d rank=%d block_idx=%d url=%s error=%s",
                    member,
                    epoch,
                    rank,
                    block_idx,
                    url,
                    exc,
                )
                http_errors.append(f"{url}: {exc}")
                self.http.mark_failed(idx, reason=f"tls_pin:{exc}")
                continue
            except (CanonBlockHttpError, http.client.HTTPException, OSError, TimeoutError, ValueError, DynError) as exc:
                all_auth_errors = False
                if isinstance(exc, CanonBlockHttpError) and exc.status_code is not None:
                    last_http_status = int(exc.status_code)
                http_errors.append(str(exc))
                if isinstance(exc, CanonBlockHttpError) and exc.backpressure:
                    self.http.mark_backpressure(idx, retry_after_s=exc.retry_after_s or 2.0, reason=str(exc))
                else:
                    self.http.mark_failed(idx, reason=str(exc))
                continue

        if content_corruption_errors and not http_errors:
            raise CanonBlockContentCorruptionError("; ".join(content_corruption_errors))
        if tried_urls > 0 and all_auth_errors and last_http_status in (401, 403):
            raise CanonBlockHttpError(
                "; ".join(http_errors + content_corruption_errors),
                status_code=last_http_status,
            )
        raise CanonBlockHttpError(
            "; ".join(http_errors + content_corruption_errors),
            status_code=last_http_status,
        )

    def _cursor_is_past_unit(self, ukey: tuple[str, int, int, int]) -> bool:
        """Return True iff the restored checkpointed cursor is strictly past ``ukey``'s end (A-F7/N5).

        Decided strictly from the restored checkpoint's cursor ONLY (never from dead-timeline
        entries in canon-completed-journal.json).
        """
        if ukey in self._pre_ckpt_trained_keys:
            return True
        resume = self._resume_cursor
        if not isinstance(resume, Mapping):
            return False
        if "completed_units" in resume:
            return False
        r_mem = resume.get("member")
        r_bidx = resume.get("block_idx")
        if r_mem is not None and r_bidx is not None and str(r_mem) == ukey[0]:
            r_ep = int(resume.get("epoch", 0))
            r_rk = int(resume.get("rank", 0))
            if (r_ep, r_rk) > (ukey[1], ukey[2]):
                return True
            r_tok_off = int(resume.get("token_offset", 0))
            r_part_tok = int(resume.get("part_tokens", 0))
            if (r_ep, r_rk) == (ukey[1], ukey[2]) and r_part_tok > 0 and r_tok_off >= r_part_tok:
                return True
        return False

    def _enqueue_grant_parts(self, grant: dict[str, Any], *, allow_resume_started: bool = False) -> None:
        grant_issued_clock = int(grant.get("issued_clock", 0) or 0)
        skipped_parts: list[tuple[str, int, int]] = []
        for part_idx, item, p_toks in self.client.parts(grant, allow_resume_started=allow_resume_started):
            ukey = (str(item["member"]), int(item["epoch"]), int(item["rank"]), int(item["block_idx"]))
            resume_off = 0
            if self._pending_resume_mid is not None and ukey == self._pending_resume_mid[0]:
                resume_off = int(self._pending_resume_mid[1])
                self._pending_resume_mid = None
                log.info(
                    "CANON_RESUME_DEFERRED_MID_BLOCK_APPLIED pid=%s inc=%d member=%s epoch=%d rank=%d block_idx=%d tok_off=%d range_id=%s",
                    self.pid[:12],
                    self.inc,
                    ukey[0],
                    ukey[1],
                    ukey[2],
                    ukey[3],
                    resume_off,
                    str(grant["range_id"])[:12],
                )
            elif self._cursor_is_past_unit(ukey):
                skipped_parts.append((str(grant["range_id"]), int(part_idx), int(p_toks)))
                log.info(
                    "CANON_RESUME_SKIP_ALREADY_CHECKPOINTED pid=%s inc=%d member=%s epoch=%d rank=%d block_idx=%d range_id=%s",
                    self.pid[:12],
                    self.inc,
                    ukey[0],
                    ukey[1],
                    ukey[2],
                    ukey[3],
                    str(grant["range_id"])[:12],
                )
                continue
            self._part_queue.append(
                {
                    "range_id": grant["range_id"],
                    "part": int(part_idx),
                    "tokens": int(p_toks),
                    "member": ukey[0],
                    "epoch": ukey[1],
                    "rank": ukey[2],
                    "block_idx": ukey[3],
                    "manifest_revision": int(item["manifest_revision"]),
                    "resume_tok_off": resume_off,
                    "is_replay_only": False,
                    "issued_clock": grant_issued_clock,
                }
            )
        if skipped_parts:
            self._note_served_clock(grant_issued_clock)
            for rid, p_idx, p_toks in skipped_parts:
                self.client.record_completed(rid, p_idx, p_toks)
            try:
                self.client.flush()
            except Exception as exc:
                log.warning("CANON_RESUME_SKIP_COMPLETE_DEFERRED err=%s", exc)

    def _load_completed_journal(self) -> list[dict[str, Any]]:
        p = self._completed_journal_path
        if p is None or not p.is_file():
            return []
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("ignoring unreadable completed journal %s: %s", p, exc)
            return []
        if not isinstance(doc, dict):
            return []
        if (
            str(doc.get("participant_id") or "") != self.pid
            or str(doc.get("run_genesis_id") or "") != self.run_genesis_id
        ):
            return []
        entries = doc.get("entries")
        return [dict(e) for e in entries] if isinstance(entries, list) else []

    def _record_completed_journal(self, entries: list[dict[str, Any]]) -> None:
        p = self._completed_journal_path
        if not entries:
            return
        with self._completed_journal_lock:
            existing_keys = {
                (str(e["member"]), int(e["epoch"]), int(e["rank"]), int(e["block_idx"]))
                for e in self._completed_journal
            }
            changed = False
            for e in entries:
                k = (str(e["member"]), int(e["epoch"]), int(e["rank"]), int(e["block_idx"]))
                if k not in existing_keys:
                    self._completed_journal.append(dict(e))
                    existing_keys.add(k)
                    changed = True
            if not changed:
                return
            if len(self._completed_journal) > 2048:
                self._completed_journal = self._completed_journal[-2048:]
            if p is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "v": 1,
                    "participant_id": self.pid,
                    "run_genesis_id": self.run_genesis_id,
                    "entries": self._completed_journal,
                }
                tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
                data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
                with open(tmp, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                tmp.replace(p)

    def _bootstrap_resume_and_held_ranges(self) -> None:
        """Restore exact checkpoint cursor, post-checkpoint completed blocks, and held/reclaimed ranges."""
        resume = self._resume_cursor
        held_ranges = sorted(self.client.state["ranges"].values(), key=lambda g: g["request_seq"])

        if resume is None:
            with self._completed_journal_lock:
                pre_ckpt_completed = [
                    dict(e)
                    for e in self._completed_journal
                    if int(e.get("completed_at_batch_seq", 0)) > 0
                ]
            if not pre_ckpt_completed:
                for g in held_ranges:
                    self._enqueue_grant_parts(g, allow_resume_started=True)
                return
            resume = {
                "batch_seq": 0,
                "range_id": "",
                "part_idx": 0,
                "member": None,
                "epoch": 0,
                "rank": 0,
                "block_idx": None,
                "token_offset": 0,
                "completed_units": [],
            }
        else:
            validate_canon_resume_cursor(
                resume,
                allow_legacy_canon_cursor=getattr(self, "_allow_legacy_canon_cursor", None),
            )

        ckpt_seq = int(resume.get("batch_seq", 0))
        r_rid = str(resume.get("range_id") or "")
        r_part = int(resume.get("part_idx", 0))
        r_member = resume.get("member")
        r_epoch = int(resume.get("epoch", 0))
        r_rank = int(resume.get("rank", 0))
        r_bidx = resume.get("block_idx")
        r_tok_off = int(resume.get("token_offset", 0))
        has_mid_block = (r_member is not None and r_bidx is not None and r_tok_off > 0)
        mid_key = (str(r_member), r_epoch, r_rank, int(r_bidx)) if has_mid_block else None

        # A-F7/N5: Derive already-checkpointed skip set STRICTLY from the restored checkpointed cursor
        # (never from dead-timeline batch_seq entries in canon-completed-journal.json).
        has_cursor_completed = isinstance(resume, Mapping) and ("completed_units" in resume)
        cursor_completed_keys: set[tuple[str, int, int, int]] = set()
        if has_cursor_completed:
            for row in (resume.get("completed_units") or []):
                if isinstance(row, (list, tuple)) and len(row) == 4:
                    cursor_completed_keys.add((str(row[0]), int(row[1]), int(row[2]), int(row[3])))
        if mid_key is not None:
            cursor_completed_keys.discard(mid_key)
        self._pre_ckpt_trained_keys = cursor_completed_keys

        with self._completed_journal_lock:
            if has_cursor_completed:
                post_ckpt_completed = [
                    dict(e)
                    for e in self._completed_journal
                    if (str(e["member"]), int(e["epoch"]), int(e["rank"]), int(e["block_idx"]))
                    not in self._pre_ckpt_trained_keys
                ]
            else:
                post_ckpt_completed = [
                    dict(e)
                    for e in self._completed_journal
                    if int(e.get("completed_at_batch_seq", 0)) > ckpt_seq
                ]
        post_ckpt_completed.sort(key=lambda e: int(e.get("completed_at_batch_seq", 0)))

        # Step 1: Collect real etcd-backed grant units (either already held on this incarnation,
        # or newly issued on cross-incarnation rejoin after prior incarnation ranges settle).
        real_units: list[dict[str, Any]] = []
        matched_in_held = False
        if held_ranges:
            all_held_units: list[dict[str, Any]] = []
            matched_held_units: list[dict[str, Any]] = []
            for g in held_ranges:
                g_clk = int(g.get("issued_clock", 0) or 0)
                for p_idx, item, p_toks in self.client.parts(g, allow_resume_started=True):
                    unit = {
                        "range_id": g["range_id"],
                        "part": int(p_idx),
                        "tokens": int(p_toks),
                        "member": str(item["member"]),
                        "epoch": int(item["epoch"]),
                        "rank": int(item["rank"]),
                        "block_idx": int(item["block_idx"]),
                        "manifest_revision": int(item["manifest_revision"]),
                        "resume_tok_off": 0,
                        "is_replay_only": False,
                        "issued_clock": g_clk,
                    }
                    all_held_units.append(unit)
                    is_match = has_mid_block and (
                        (g["range_id"] == r_rid and int(p_idx) == r_part)
                        or (unit["member"], unit["epoch"], unit["rank"], unit["block_idx"]) == mid_key
                    )
                    if is_match:
                        matched_in_held = True
                        unit["resume_tok_off"] = r_tok_off
                        matched_held_units.append(unit)
                    elif matched_in_held:
                        matched_held_units.append(unit)
            real_units = matched_held_units if matched_in_held else all_held_units
        else:
            # Cross-incarnation rejoin: issue a grant from DataAuthority, waiting cleanly while
            # prior incarnation uncommitted ranges settle into reclaim_queue (zero 1-block duplicate!).
            _resume_backoff = min(0.2, self._resume_settle_timeout_s)
            _resume_deadline = time.monotonic() + self._resume_settle_timeout_s
            _resume_attempts = 0
            _resume_started_mono: float | None = None
            _resume_alarm_active = False
            _resume_last_alarm_mono = 0.0
            while not self._stop_ev.is_set():
                if not self._wait_training_permitted():
                    break
                try:
                    g_new = self.client.issue()
                    if _resume_alarm_active:
                        outage_s = max(0.0, time.monotonic() - (_resume_started_mono or time.monotonic()))
                        clear_line = (
                            f"CANON_GRANT_PERSISTENT_ERROR_CLEARED pid={self.pid[:12]} inc={self.inc} "
                            f"phase=resume attempts={_resume_attempts} outage_s={outage_s:.1f} "
                            f"range_id={g_new.get('range_id', '')}"
                        )
                        print(clear_line, flush=True)
                        log.info("%s", clear_line)
                    g_new_clk = int(g_new.get("issued_clock", 0) or 0)
                    for p_idx, item, p_toks in self.client.parts(g_new, allow_resume_started=True):
                        unit = {
                            "range_id": g_new["range_id"],
                            "part": int(p_idx),
                            "tokens": int(p_toks),
                            "member": str(item["member"]),
                            "epoch": int(item["epoch"]),
                            "rank": int(item["rank"]),
                            "block_idx": int(item["block_idx"]),
                            "manifest_revision": int(item["manifest_revision"]),
                            "resume_tok_off": 0,
                            "is_replay_only": False,
                            "issued_clock": g_new_clk,
                        }
                        if has_mid_block and (unit["member"], unit["epoch"], unit["rank"], unit["block_idx"]) == mid_key:
                            matched_in_held = True
                            unit["resume_tok_off"] = r_tok_off
                        real_units.append(unit)
                    break
                except (OSError, TimeoutError, ConnectionError) as exc:
                    now_mono = time.monotonic()
                    if _resume_started_mono is None:
                        _resume_started_mono = now_mono
                    outage_s = max(0.0, now_mono - _resume_started_mono)
                    _resume_attempts += 1
                    with self._metrics_lock:
                        self.grant_retries += 1
                        total_g_retries = self.grant_retries
                    log.warning("CANON_RESUME_ISSUE_RETRY transport_err=%s backoff=%.2fs", exc, _resume_backoff)
                    if (
                        _resume_attempts >= self._persistent_grant_alarm_attempts
                        or outage_s >= self._persistent_grant_alarm_s
                    ) and (
                        not _resume_alarm_active
                        or (now_mono - _resume_last_alarm_mono) >= max(30.0, self._persistent_grant_alarm_s)
                    ):
                        _resume_alarm_active = True
                        _resume_last_alarm_mono = now_mono
                        with self._metrics_lock:
                            self.persistent_grant_alarms += 1
                            g_alarms = self.persistent_grant_alarms
                        alarm_line = (
                            f"CANON_GRANT_PERSISTENT_ERROR_ALARM pid={self.pid[:12]} inc={self.inc} "
                            f"phase=resume category=transport status=TRANSPORT outage_s={outage_s:.1f} "
                            f"attempts={_resume_attempts} total_retries={total_g_retries} "
                            f"alarms={g_alarms} err={str(exc)[:160]}"
                        )
                        print(alarm_line, flush=True)
                        log.error("%s", alarm_line)
                    if now_mono < _resume_deadline:
                        self._stop_ev.wait(_resume_backoff)
                        _resume_backoff = min(3.0, _resume_backoff * 1.5)
                        continue
                    break
                except DynError as exc:
                    if exc.status in _effective_canon_grant_retryable() and time.monotonic() < _resume_deadline:
                        now_mono = time.monotonic()
                        if _resume_started_mono is None:
                            _resume_started_mono = now_mono
                        outage_s = max(0.0, now_mono - _resume_started_mono)
                        _resume_attempts += 1
                        with self._metrics_lock:
                            self.grant_retries += 1
                            total_g_retries = self.grant_retries
                        log.warning("CANON_RESUME_ISSUE_RETRY status=%s backoff=%.2fs", exc.status.name, _resume_backoff)
                        if (
                            _resume_attempts >= self._persistent_grant_alarm_attempts
                            or outage_s >= self._persistent_grant_alarm_s
                        ) and (
                            not _resume_alarm_active
                            or (now_mono - _resume_last_alarm_mono) >= max(30.0, self._persistent_grant_alarm_s)
                        ):
                            _resume_alarm_active = True
                            _resume_last_alarm_mono = now_mono
                            with self._metrics_lock:
                                self.persistent_grant_alarms += 1
                                g_alarms = self.persistent_grant_alarms
                            alarm_line = (
                                f"CANON_GRANT_PERSISTENT_ERROR_ALARM pid={self.pid[:12]} inc={self.inc} "
                                f"phase=resume category=grant_refusal status={exc.status.name} outage_s={outage_s:.1f} "
                                f"attempts={_resume_attempts} total_retries={total_g_retries} "
                                f"alarms={g_alarms} err={str(exc)[:160]}"
                            )
                            print(alarm_line, flush=True)
                            log.error("%s", alarm_line)
                        self._stop_ev.wait(_resume_backoff)
                        _resume_backoff = min(3.0, _resume_backoff * 1.5)
                        continue
                    break

        real_keys = {
            (str(u["member"]), int(u["epoch"]), int(u["rank"]), int(u["block_idx"]))
            for u in real_units
        }

        # Step 2: Replay every block completed in etcd AFTER checkpoint ckpt_seq that is NOT in real_keys.
        # This guarantees zero lost blocks between checkpoint and crash while never duplicating a reclaimed block.
        replayed_keys: set[tuple[str, int, int, int]] = set()
        for entry in post_ckpt_completed:
            ekey = (str(entry["member"]), int(entry["epoch"]), int(entry["rank"]), int(entry["block_idx"]))
            if ekey in real_keys or ekey in replayed_keys:
                continue
            replayed_keys.add(ekey)
            tok_off = r_tok_off if (mid_key is not None and ekey == mid_key) else 0
            self._part_queue.append(
                {
                    "range_id": str(entry["range_id"]),
                    "part": int(entry["part"]),
                    "tokens": int(entry["tokens"]),
                    "member": str(entry["member"]),
                    "epoch": int(entry["epoch"]),
                    "rank": int(entry["rank"]),
                    "block_idx": int(entry["block_idx"]),
                    "manifest_revision": int(entry.get("manifest_revision", self._manifest["revision"])),
                    "resume_tok_off": tok_off,
                    "is_replay_only": True,
                }
            )
            log.info(
                "CANON_RESUME_POST_CKPT_REPLAY pid=%s inc=%d ckpt_seq=%d completed_seq=%d member=%s epoch=%d rank=%d block_idx=%d tok_off=%d",
                self.pid[:12],
                self.inc,
                ckpt_seq,
                int(entry["completed_at_batch_seq"]),
                entry["member"],
                int(entry["epoch"]),
                int(entry["rank"]),
                int(entry["block_idx"]),
                tok_off,
            )

        # Legacy fallback only when an explicitly retired range predates the local completed journal.
        if (
            has_mid_block
            and mid_key is not None
            and not matched_in_held
            and mid_key not in replayed_keys
            and mid_key not in real_keys
            and r_rid in (self.client.state.get("retired_ranges") or [])
        ):
            self._part_queue.appendleft(
                {
                    "range_id": r_rid,
                    "part": r_part,
                    "tokens": int(resume.get("part_tokens", 1)),
                    "member": str(r_member),
                    "epoch": r_epoch,
                    "rank": r_rank,
                    "block_idx": int(r_bidx),
                    "manifest_revision": int(resume.get("manifest_revision", self._manifest["revision"])),
                    "resume_tok_off": r_tok_off,
                    "is_replay_only": True,
                }
            )

        # Step 3: Enqueue real etcd-backed grant units immediately after any post-checkpoint replays,
        # skipping any block already contained in the restored checkpoint whose completion was deferred (F7).
        skipped_boot_parts: list[tuple[str, int, int]] = []
        for u in real_units:
            ukey = (str(u["member"]), int(u["epoch"]), int(u["rank"]), int(u["block_idx"]))
            if self._cursor_is_past_unit(ukey):
                skipped_boot_parts.append((str(u["range_id"]), int(u["part"]), int(u["tokens"])))
                log.info(
                    "CANON_RESUME_SKIP_ALREADY_CHECKPOINTED pid=%s inc=%d member=%s epoch=%d rank=%d block_idx=%d range_id=%s",
                    self.pid[:12],
                    self.inc,
                    ukey[0],
                    ukey[1],
                    ukey[2],
                    ukey[3],
                    str(u["range_id"])[:12],
                )
                continue
            self._part_queue.append(u)
        if skipped_boot_parts:
            for rid, p_idx, p_toks in skipped_boot_parts:
                self.client.record_completed(rid, p_idx, p_toks)
            try:
                self.client.flush()
            except Exception as exc:
                log.warning("CANON_RESUME_SKIP_COMPLETE_DEFERRED err=%s", exc)

        # Review A F7: If the checkpoint's mid-block has not yet returned (e.g. slow settlement
        # exceeded _resume_settle_timeout_s), carry pending resume_tok_off forward so _enqueue_grant_parts
        # applies it cleanly whenever the block arrives in Step 4 or a later grant.
        if (
            has_mid_block
            and mid_key is not None
            and not matched_in_held
            and mid_key not in replayed_keys
            and mid_key not in real_keys
        ):
            self._pending_resume_mid = (mid_key, r_tok_off)

        # Step 4: Emit RESUME_DATA_GAP observability & abandoned-token accounting when resuming from a checkpoint.
        if self._resume_cursor is not None:
            first_u = self._part_queue[0] if self._part_queue else None
            if first_u is None:
                if self._ensure_part_queue() and self._part_queue:
                    first_u = self._part_queue[0]
            if first_u is not None:
                first_key = (
                    str(first_u["member"]),
                    int(first_u["epoch"]),
                    int(first_u["rank"]),
                    int(first_u["block_idx"]),
                )
                first_off = int(first_u.get("resume_tok_off", 0))
                if has_mid_block and mid_key is not None:
                    if first_key == mid_key:
                        if first_off < r_tok_off:
                            raise DynError(
                                D.REFUSED_STATE,
                                f"RESUME_DATA_GAP_NEGATIVE: canon resume offset {first_off} behind checkpoint {r_tok_off} "
                                f"on {r_member}[{r_bidx}]",
                            )
                        gap_tokens = first_off - r_tok_off
                    else:
                        part_toks_saved = int(resume.get("part_tokens", 0) or 0)
                        gap_tokens = max(0, part_toks_saved - r_tok_off)
                else:
                    gap_tokens = 0
                gap_rows = gap_tokens // self.seq_len
                exceeded_soft_bound = bool(
                    self._max_resume_gap_tokens is not None and gap_tokens > self._max_resume_gap_tokens
                )
                if gap_tokens > 0:
                    self.consumed.add(gap_tokens, 0, accepted=False)
                    with self._metrics_lock:
                        self._token_pos += gap_tokens
                served_tok = self.served_tokens
                from_member = str(r_member) if r_member is not None else "none"
                from_block = int(r_bidx) if r_bidx is not None else -1
                to_member = str(first_u["member"])
                to_block = int(first_u["block_idx"])
                rid_str = str(first_u["range_id"])
                self.last_resume_data_gap = {
                    "rows": int(gap_rows),
                    "tokens": int(gap_tokens),
                    "from_member": from_member,
                    "from_block": from_block,
                    "from_tok_off": int(r_tok_off),
                    "to_member": to_member,
                    "to_block": to_block,
                    "to_tok_off": int(first_off),
                    "served_tokens": int(served_tok),
                    "max_gap_tokens": self._max_resume_gap_tokens,
                    "exceeded_soft_bound": exceeded_soft_bound,
                    "range_id": rid_str,
                }
                max_gap_str = str(self._max_resume_gap_tokens) if self._max_resume_gap_tokens is not None else "none"
                exceeded_int = 1 if exceeded_soft_bound else 0
                gap_line = (
                    f"RESUME_DATA_GAP rows={gap_rows} tokens={gap_tokens} "
                    f"exceeded_soft_bound={exceeded_int} "
                    f"from_member={from_member} from_block={from_block} from_tok_off={r_tok_off} "
                    f"to_member={to_member} to_block={to_block} to_tok_off={first_off} "
                    f"served_tokens={served_tok} max_gap_tokens={max_gap_str} "
                    f"range_id={rid_str}"
                )
                print(gap_line, flush=True)
                log.info("%s", gap_line)

    def _can_retry_unfenced_auth(self, exc: DynError) -> tuple[bool, float]:
        """Allow bounded retry ONLY for remote REFUSED_AUTH carrying the machine-readable
        wire reason AUTH_LEASE_ABSENT_UNFENCED, and still fail fast if local authenticated
        fence_source or permission_source proves we are fenced/revoked/withdrawn.
        """
        if not transient_refusal_retry_enabled():
            return False, 0.0
        auth_budget = getattr(self, "_unfenced_auth_max_stall_s", None)
        if auth_budget is None:
            auth_budget = unfenced_auth_retry_s()
        if auth_budget <= 0.0:
            return False, 0.0
        if (
            exc.status != D.REFUSED_AUTH
            or getattr(exc, "origin", "local") != "remote"
            or getattr(exc, "refusal_reason", RefusalReason.UNSPECIFIED)
            != RefusalReason.AUTH_LEASE_ABSENT_UNFENCED
        ):
            return False, 0.0
        # Defense-in-depth: fail fast if local fence_source or permission_source reports fenced/withdrawn.
        fsrc = getattr(self, "_fence_source", None)
        if callable(fsrc):
            try:
                if fsrc() is not None:
                    return False, 0.0
            except DynError as fexc:
                if fexc.status not in (
                    D.HEAD_STALE,
                    D.HEAD_BELOW_FLOOR,
                    D.RETRY_UNAVAILABLE,
                    D.RETRY_NOT_LEADER,
                ):
                    return False, 0.0
        psrc = getattr(self, "_permission_source", None)
        if callable(psrc):
            try:
                reason = psrc()
            except DynError as pexc:
                if pexc.status not in (
                    D.HEAD_STALE,
                    D.HEAD_BELOW_FLOOR,
                    D.RETRY_UNAVAILABLE,
                    D.RETRY_NOT_LEADER,
                ):
                    return False, 0.0
            else:
                if reason is not None and not (isinstance(reason, tuple) and reason[0] == "hold"):
                    return False, 0.0
        return True, float(auth_budget)

    # Seconds between two asks of a grant request refused for an expired session proof (sealed wait only).
    _STALE_PROOF_PAUSE_S = 2.0

    def _stale_proof_wait_s(self) -> float:
        """The run's sealed ``legacy_trunk_home.outage.relay_loss_wait_s`` in seconds; 0.0 when not sealed."""
        run = getattr(self, "run_object", None)
        home = run.get("legacy_trunk_home") if isinstance(run, Mapping) else None
        outage = home.get("outage") if isinstance(home, Mapping) else None
        value = outage.get("relay_loss_wait_s") if isinstance(outage, Mapping) else None
        return float(value) if type(value) is int and value > 0 else 0.0

    def _can_wait_out_stale_proof(self, exc: DynError) -> float:
        """Seconds a refused grant request may be asked again under the sealed relay-loss wait; 0.0: not at all.

        Sealed ``outage.relay_loss_wait_s`` only. Relays that stood still, or were away, for longer than
        the learner's session lease leave the learner's session proof expired until one of its
        supervisor's heartbeats is accepted again. A new grant request asked in that gap is refused by the
        grants authority with ``REFUSED_AUTH`` (``learner session or vouch expired``) and nothing is
        applied. Before, that one refusal ended this producer thread, the next ``pull`` raised it inside
        the training step, the rank reported itself unhealthy and its supervisor ended with
        ``RANK_FAILED`` (the transport's own wait for such a refusal covers a request sent through
        ``RankGrantTransport.__call__``; a native learner's request goes through the dispatch ticket
        and never reached it). Here the request is asked again inside the same sealed wait. A fence,
        revocation or withdrawal that the authenticated fence and permission sources report ends it
        at once, as does a refusal raised locally (``trainer fenced``).
        """
        wait_s = self._stale_proof_wait_s()
        if wait_s <= 0.0 or exc.status != D.REFUSED_AUTH or getattr(exc, "origin", "local") != "remote":
            return 0.0
        transient = (D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.REFUSED_AUTH)
        fsrc = getattr(self, "_fence_source", None)
        if callable(fsrc):
            try:
                if fsrc() is not None:
                    return 0.0
            except DynError as fexc:
                # The fence question refused by relays that do not know the session yet is the state waited for.
                if fexc.status not in transient:
                    return 0.0
        psrc = getattr(self, "_permission_source", None)
        if callable(psrc):
            try:
                reason = psrc()
            except DynError as pexc:
                if pexc.status not in transient:
                    return 0.0
            else:
                if reason is not None and not (isinstance(reason, tuple) and reason[0] == "hold"):
                    return 0.0
        return wait_s

    def _grant_issue_wait(self, backoff: float, status, hint_ms: int = 0) -> float:
        """Wait before asking for a grant again and return the next plain backoff.

        Under the sealed grant retry rule (``mesh.participant.grant_retry``, the same rule the
        simulator's learner follows) a refusal that rule names waits a jittered, bounded time and
        counts against its per-minute cap (the rule's own delays, not the configured maximum);
        every other refusal, and every run without the sealed block, keeps the earlier wait
        (``backoff``, growing by half up to the configured maximum).
        """
        rule = getattr(self, "_issue_retry", None)
        if rule is not None:
            from mesh.participant import grant_retry as _GR
            if _GR.is_retryable(status):
                wait = rule.note_refusal(time.monotonic(), status, hint_ms)
                self._stop_ev.wait(float(wait))
                return backoff
        self._stop_ev.wait(backoff)
        return min(self._grant_retry_max_backoff_s, backoff * 1.5)

    def _ensure_part_queue(self) -> bool:
        if self._part_queue:
            return True
        if self._stop_ev.is_set():
            return False
        backoff = self._grant_retry_initial_backoff_s
        stall_attempts = 0
        stall_started_mono: float | None = None
        predecessor_started_mono: float | None = None
        unfenced_auth_started_mono: float | None = None
        stale_proof_started_mono: float | None = None
        stale_proof_alarm_mono: float | None = None
        grant_alarm_active = False
        last_grant_alarm_mono = 0.0
        while not self._part_queue and not self._stop_ev.is_set():
            if not self._wait_training_permitted():
                return False
            try:
                from mesh.control import canon_corpus_policy as _CCP_cs
                _use_issue_batch = bool(_CCP_cs.grant_runtime_config(self.run_object)["issue_batch"])
                _max_out = int(self.run_object.get("max_outstanding_ranges", 1) or 1)
                if getattr(self, "_issue_retry", None) is not None:
                    self._issue_retry.note_attempt(time.monotonic())
                if _use_issue_batch and _max_out >= 2 and not self.client.state.get("ranges") and hasattr(self.client, "issue_many"):
                    grants_issued = self.client.issue_many(min(2, _max_out))
                else:
                    grants_issued = [self.client.issue()]
                grant = grants_issued[-1]
                if getattr(self, "_issue_retry", None) is not None:
                    self._issue_retry.note_success()
                if stale_proof_started_mono is not None:
                    print(f"relay_loss_CLEARED waited_s={time.monotonic() - stale_proof_started_mono:.0f} "
                          f"last_status=REFUSED_AUTH waiting_for='grant Issue'", flush=True)
                    stale_proof_started_mono = stale_proof_alarm_mono = None
                if grant_alarm_active:
                    outage_s = max(0.0, time.monotonic() - (stall_started_mono or time.monotonic()))
                    clear_line = (
                        f"CANON_GRANT_PERSISTENT_ERROR_CLEARED pid={self.pid[:12]} inc={self.inc} "
                        f"phase=issue attempts={stall_attempts} outage_s={outage_s:.1f} "
                        f"range_id={grant.get('range_id', '')}"
                    )
                    print(clear_line, flush=True)
                    log.info("%s", clear_line)
                for _g in grants_issued:
                    self._enqueue_grant_parts(_g, allow_resume_started=False)
                if self._part_queue:
                    return True
                continue
            except (OSError, TimeoutError, ConnectionError) as exc:
                now_mono = time.monotonic()
                if stall_started_mono is None:
                    stall_started_mono = now_mono
                outage_s = max(0.0, now_mono - stall_started_mono)
                stall_attempts += 1
                with self._metrics_lock:
                    self.grant_retries += 1
                    total_g_retries = self.grant_retries
                log.warning("CANON_GRANT_RETRY transport_err=%s backoff=%.2fs", exc, backoff)
                if (
                    stall_attempts >= self._persistent_grant_alarm_attempts
                    or outage_s >= self._persistent_grant_alarm_s
                ) and (
                    not grant_alarm_active
                    or (now_mono - last_grant_alarm_mono) >= max(30.0, self._persistent_grant_alarm_s)
                ):
                    grant_alarm_active = True
                    last_grant_alarm_mono = now_mono
                    with self._metrics_lock:
                        self.persistent_grant_alarms += 1
                        g_alarms = self.persistent_grant_alarms
                    alarm_line = (
                        f"CANON_GRANT_PERSISTENT_ERROR_ALARM pid={self.pid[:12]} inc={self.inc} "
                        f"phase=issue category=transport status=TRANSPORT outage_s={outage_s:.1f} "
                        f"attempts={stall_attempts} total_retries={total_g_retries} "
                        f"alarms={g_alarms} err={str(exc)[:160]}"
                    )
                    print(alarm_line, flush=True)
                    log.error("%s", alarm_line)
                backoff = self._grant_issue_wait(backoff, D.RETRY_UNAVAILABLE)
                continue
            except DynError as exc:
                expired_dispatch_completion = (
                    exc.status == D.REFUSED_DEADLINE
                    and (
                        "original CPU completion remains unresolved" in str(exc)
                        or "original unsent CPU dispatch expired" in str(exc)
                    )
                )
                if expired_dispatch_completion:
                    raise
                retry_bridge_limit = (
                    transient_refusal_retry_enabled()
                    and exc.status == D.REFUSED_LIMIT
                    and (
                        getattr(exc, "origin", "local") == "bridge_limit"
                        or "rank bridge" in str(exc)
                    )
                )
                retry_unfenced_auth, auth_budget = self._can_retry_unfenced_auth(exc)
                if not retry_unfenced_auth and exc.status == D.REFUSED_AUTH:
                    stale_wait_s = self._can_wait_out_stale_proof(exc)
                    if stale_wait_s > 0.0:
                        now_mono = time.monotonic()
                        if stale_proof_started_mono is None:
                            stale_proof_started_mono = now_mono
                        waited_s = now_mono - stale_proof_started_mono
                        if waited_s >= stale_wait_s:
                            print(f"relay_loss_GAVE_UP waited_s={waited_s:.0f} bound_s={stale_wait_s:.0f} "
                                  f"status=REFUSED_AUTH waiting_for='grant Issue'", flush=True)
                            raise
                        if stale_proof_alarm_mono is None or now_mono - stale_proof_alarm_mono >= 60.0:
                            stale_proof_alarm_mono = now_mono
                            print(f"relay_loss_ALARM the relays refuse this learner for_s={waited_s:.0f} "
                                  f"status=REFUSED_AUTH waiting_for='grant Issue' asking again every "
                                  f"{self._STALE_PROOF_PAUSE_S:.0f} s for up to {stale_wait_s:.0f} s", flush=True)
                        with self._metrics_lock:
                            self.grant_retries += 1
                        self._stop_ev.wait(self._STALE_PROOF_PAUSE_S)
                        continue
                if exc.status in _effective_canon_grant_retryable() or retry_bridge_limit or retry_unfenced_auth:
                    now_mono = time.monotonic()
                    if stall_started_mono is None:
                        stall_started_mono = now_mono
                    outage_s = max(0.0, now_mono - stall_started_mono)
                    stall_attempts += 1
                    with self._metrics_lock:
                        self.grant_retries += 1
                        total_g_retries = self.grant_retries
                    is_qhalt = exc.status == D.REFUSED_STATE and "quarantine circuit breaker" in str(exc)
                    if retry_unfenced_auth:
                        if unfenced_auth_started_mono is None:
                            unfenced_auth_started_mono = now_mono
                        auth_outage_s = max(0.0, now_mono - unfenced_auth_started_mono)
                        log.warning(
                            "CANON_GRANT_UNFENCED_AUTH_RETRY pid=%s inc=%d status=%s reason=%s origin=%s "
                            "attempt=%d outage_s=%.2f budget_s=%.1f backoff=%.2fs err=%s",
                            self.pid[:12],
                            self.inc,
                            exc.status.name,
                            exc.refusal_reason.name,
                            getattr(exc, "origin", "local"),
                            stall_attempts,
                            auth_outage_s,
                            auth_budget,
                            backoff,
                            str(exc)[:160],
                        )
                    elif is_qhalt:
                        log.error(
                            "CANON_GRANTS_HALTED_BY_QUARANTINE_BREAKER pid=%s inc=%d backoff=%.2fs detail=%s",
                            self.pid[:12],
                            self.inc,
                            backoff,
                            exc,
                        )
                    else:
                        log.warning(
                            "CANON_GRANT_RETRY status=%s backoff=%.2fs err=%s",
                            exc.status.name,
                            backoff,
                            str(exc)[:160],
                        )
                    if (
                        stall_attempts >= self._persistent_grant_alarm_attempts
                        or outage_s >= self._persistent_grant_alarm_s
                    ) and (
                        not grant_alarm_active
                        or (now_mono - last_grant_alarm_mono) >= max(30.0, self._persistent_grant_alarm_s)
                    ):
                        grant_alarm_active = True
                        last_grant_alarm_mono = now_mono
                        with self._metrics_lock:
                            self.persistent_grant_alarms += 1
                            g_alarms = self.persistent_grant_alarms
                        cat = "quarantine_halt" if is_qhalt else "grant_refusal"
                        alarm_line = (
                            f"CANON_GRANT_PERSISTENT_ERROR_ALARM pid={self.pid[:12]} inc={self.inc} "
                            f"phase=issue category={cat} status={exc.status.name} outage_s={outage_s:.1f} "
                            f"attempts={stall_attempts} total_retries={total_g_retries} "
                            f"alarms={g_alarms} err={str(exc)[:160]}"
                        )
                        print(alarm_line, flush=True)
                        log.error("%s", alarm_line)
                    if retry_unfenced_auth:
                        auth_outage_s = max(0.0, now_mono - unfenced_auth_started_mono)
                        if auth_outage_s >= auth_budget:
                            exhaust_line = (
                                f"CANON_GRANT_RETRY_BUDGET_EXHAUSTED pid={self.pid[:12]} inc={self.inc} "
                                f"phase=issue status={exc.status.name} reason={exc.refusal_reason.name} "
                                f"outage_s={auth_outage_s:.1f} budget_s={auth_budget:.1f} "
                                f"attempts={stall_attempts} err={str(exc)[:160]}"
                            )
                            print(exhaust_line, flush=True)
                            log.error("%s", exhaust_line)
                            # Raise with origin='local' and UNSPECIFIED reason so NativeRankHost
                            # exits immediately on true REFUSED_AUTH with zero nested retry loop.
                            raise DynError(
                                D.REFUSED_AUTH,
                                f"unfenced auth lease retry budget exhausted ({auth_outage_s:.1f}s >= {auth_budget:.1f}s)",
                                origin="local",
                                refusal_reason=RefusalReason.UNSPECIFIED,
                            ) from exc
                    if exc.status == D.REFUSED_PREDECESSOR:
                        if predecessor_started_mono is None:
                            predecessor_started_mono = now_mono
                        pred_outage_s = max(0.0, now_mono - predecessor_started_mono)
                        max_pred_stall_s = getattr(self, "_grant_predecessor_max_stall_s", None)
                        if max_pred_stall_s is None:
                            max_pred_stall_s = _grant_predecessor_max_stall_s()
                        if pred_outage_s >= max_pred_stall_s:
                            exhaust_line = (
                                f"CANON_GRANT_RETRY_BUDGET_EXHAUSTED pid={self.pid[:12]} inc={self.inc} "
                                f"phase=issue status={exc.status.name} outage_s={pred_outage_s:.1f} "
                                f"budget_s={max_pred_stall_s:.1f} attempts={stall_attempts} err={str(exc)[:160]}"
                            )
                            print(exhaust_line, flush=True)
                            log.error("%s", exhaust_line)
                            # Re-raise with origin='local' so NativeRankHost exits immediately
                            # instead of retrying a dead producer thread's exhausted predecessor error.
                            raise DynError(
                                D.REFUSED_PREDECESSOR,
                                f"grant predecessor retry budget exhausted ({pred_outage_s:.1f}s >= {max_pred_stall_s:.1f}s)",
                                origin="local",
                            ) from exc
                    backoff = self._grant_issue_wait(backoff, exc.status, getattr(exc, "retry_after_ms", 0))
                    continue
                raise
        return False

    def _maybe_submit_prefetch(self) -> None:
        """Schedule bounded FIFO lookahead block fetches without ever reordering or skipping units."""
        if self._prefetch_blocks <= 1 or self._stop_ev.is_set():
            return
        with self._manifest_lock:
            cur_rev = int(self._manifest["revision"])
        scheduled_ids = {id(u) for u, _ in self._prefetch_futures}
        limit = min(self._prefetch_blocks, len(self._part_queue))
        for i in range(limit):
            if len(self._prefetch_futures) >= self._prefetch_blocks:
                break
            u = self._part_queue[i]
            if id(u) in scheduled_ids:
                continue
            # Only prefetch units whose manifest revision is already loaded to avoid concurrent upgrades.
            if int(u.get("manifest_revision", 0)) > cur_rev:
                break
            fut = self._fetch_pool.submit(self._fetch_and_verify_block, u)
            self._prefetch_futures.append((u, fut))
            scheduled_ids.add(id(u))

    def _cancel_prefetch_futures(self) -> None:
        while self._prefetch_futures:
            _, fut = self._prefetch_futures.popleft()
            fut.cancel()

    def _next_verified_block(self, *, required_range_id: str | None = None) -> tuple[_FetchedBlock, int] | None:
        """Pop the next unit from ``_part_queue`` and fetch/verify it, retrying forever on outages (P0-2).

        When ``required_range_id`` is set (packing a mid-batch continuation), never call
        ``_ensure_part_queue()`` or cross into a different grant; return ``None`` instead so the
        caller flushes the already-packed partial batch without deadlocking on ``REFUSED_LEAD``.
        """
        while not self._stop_ev.is_set():
            if required_range_id is not None:
                if not self._part_queue or self._part_queue[0]["range_id"] != required_range_id:
                    return None
            elif not self._ensure_part_queue():
                return None
            unit = self._part_queue[0]  # P0-2: PEEK, NEVER pop until verified or reported corrupt!
            if self._abandon_refused_sealed and self.client.range_abandoned(unit["range_id"]):
                # Sealed outage.refused_completion_abandon_s: the grant client gave this range up (the
                # authority took it back); its remaining parts are not trained.
                self._part_queue.popleft()
                if self._prefetch_futures and self._prefetch_futures[0][0] is unit:
                    self._prefetch_futures.popleft()[1].cancel()
                log.warning("CANON_ABANDONED_RANGE_PART_SKIPPED pid=%s inc=%d range=%s part=%d", self.pid[:12],
                            self.inc, str(unit["range_id"])[:12], int(unit["part"]))
                continue
            self._maybe_submit_prefetch()
            resume_off = int(unit.get("resume_tok_off", 0))
            backoff = self._http_retry_initial_backoff_s
            unit_outage_attempts = 0
            outage_started_mono: float | None = None
            http_alarm_active = False
            last_http_alarm_mono = 0.0
            unreachable_alarm_active = False
            last_unreachable_alarm_mono = 0.0
            while not self._stop_ev.is_set():
                try:
                    if self._prefetch_futures and self._prefetch_futures[0][0] is unit:
                        _, fut = self._prefetch_futures.popleft()
                        blk = fut.result()
                    else:
                        blk = self._fetch_and_verify_block(unit)
                    self._part_queue.popleft()
                    # Only advance stream served_tokens once a block passes content verification
                    # (a corrupt, untrained block must never advance served_tokens).
                    if int(unit.get("issued_clock", 0) or 0) > 0:
                        self._note_served_clock(int(unit["issued_clock"]))
                    self._maybe_submit_prefetch()
                    if unit_outage_attempts > 0:
                        log.info(
                            "CANON_SERVER_RECOVERED attempts=%d member=%s block_idx=%d url=%s",
                            unit_outage_attempts,
                            unit["member"],
                            unit["block_idx"],
                            blk.url_used,
                        )
                    if http_alarm_active:
                        outage_s = max(0.0, time.monotonic() - (outage_started_mono or time.monotonic()))
                        clear_line = (
                            f"CANON_HTTP_ERROR_ALARM_CLEARED pid={self.pid[:12]} inc={self.inc} "
                            f"attempts={unit_outage_attempts} outage_s={outage_s:.1f} "
                            f"member={unit['member']} block_idx={unit['block_idx']} url={blk.url_used}"
                        )
                        print(clear_line, flush=True)
                        log.info("%s", clear_line)
                    if unreachable_alarm_active:
                        outage_s = max(0.0, time.monotonic() - (outage_started_mono or time.monotonic()))
                        u_clear = (
                            f"CANON_DATA_SERVER_UNREACHABLE_CLEARED pid={self.pid[:12]} inc={self.inc} "
                            f"attempts={unit_outage_attempts} outage_s={outage_s:.1f} "
                            f"member={unit['member']} block_idx={unit['block_idx']} url={blk.url_used}"
                        )
                        print(u_clear, flush=True)
                        log.info("%s", u_clear)
                    return blk, resume_off
                except CanonBlockContentCorruptionError as exc:
                    # B5/M7: ONLY verified content-hash mismatch of fully read bytes reports corruption.
                    # Never pop the unit before report_corrupt succeeds (prevents leaking the range slot!).
                    log.error(
                        "CANON_BLOCK_ALL_REPLICAS_CORRUPT range=%s part=%d member=%s block_idx=%d err=%s",
                        unit["range_id"],
                        unit["part"],
                        unit["member"],
                        unit["block_idx"],
                        exc,
                    )
                    if not unit.get("is_replay_only", False):
                        try:
                            self.client.report_corrupt(
                                unit["range_id"],
                                int(unit["part"]),
                                reason=f"content_hash_mismatch:{unit['member']}:{unit['block_idx']}",
                            )
                        except (OSError, TimeoutError, ConnectionError) as rep_exc:
                            log.warning("CANON_CORRUPT_REPORT_DEFERRED transport_err=%s backoff=%.1fs", rep_exc, backoff)
                            self._stop_ev.wait(backoff)
                            backoff = min(5.0, backoff * 1.5)
                            continue
                        except DynError as rep_exc:
                            if rep_exc.status in (
                                D.RETRY_NOT_LEADER,
                                D.RETRY_UNAVAILABLE,
                                D.UNKNOWN_COMMIT,
                                D.PENDING,
                                D.RATE_LIMITED,
                                D.REFUSED_STATE,
                                D.REFUSED_DEADLINE,
                            ):
                                log.error(
                                    "CANON_CORRUPT_REPORT_DEFERRED status=%s backoff=%.1fs member=%s block_idx=%d",
                                    rep_exc.status.name,
                                    backoff,
                                    unit["member"],
                                    unit["block_idx"],
                                )
                                self._stop_ev.wait(backoff)
                                backoff = min(5.0, backoff * 1.5)
                                continue
                            log.warning("report_corrupt returned %s", rep_exc.status.name)
                    self._part_queue.popleft()
                    with self._metrics_lock:
                        self.corrupt_reports += 1
                    break  # Move to next unit cleanly!
                except CanonManifestRefreshError as exc:
                    # N2: Stale server or transient manifest refresh error -> KEEP unit & grant held,
                    # alarm, back off, and retry without killing the producer thread!
                    unit_outage_attempts += 1
                    with self._metrics_lock:
                        self.outage_retries += 1
                        total_retries = self.outage_retries
                    if unit_outage_attempts == 1 or unit_outage_attempts % 5 == 0:
                        log.error(
                            "CANON_MANIFEST_REFRESH_RETRY_ALARM retries=%d unit_attempts=%d backoff=%.1fs "
                            "member=%s target_rev=%d err=%s",
                            total_retries,
                            unit_outage_attempts,
                            backoff,
                            unit["member"],
                            int(unit["manifest_revision"]),
                            exc,
                        )
                    self._stop_ev.wait(backoff)
                    backoff = min(10.0, backoff * 1.5)
                    continue
                except CanonBlockHttpError as exc:
                    # P0-2 + H3: Server down / network / auth-backend outage -> KEEP unit & grant held,
                    # wait with backoff, and emit loud CANON_HTTP_PERSISTENT_ERROR_ALARM on persistent failure!
                    now_mono = time.monotonic()
                    if outage_started_mono is None:
                        outage_started_mono = now_mono
                    outage_s = max(0.0, now_mono - outage_started_mono)
                    unit_outage_attempts += 1
                    with self._metrics_lock:
                        self.outage_retries += 1
                        total_retries = self.outage_retries
                    if unit_outage_attempts == 1 or total_retries % 10 == 0:
                        log.warning(
                            "CANON_SERVER_UNAVAILABLE retries=%d unit_attempts=%d backoff=%.1fs member=%s block_idx=%d err=%s",
                            total_retries,
                            unit_outage_attempts,
                            backoff,
                            unit["member"],
                            unit["block_idx"],
                            exc,
                        )
                    alarm_threshold_hit = (
                        unit_outage_attempts >= self._persistent_http_alarm_attempts
                        or outage_s >= self._persistent_http_alarm_s
                    )
                    alarm_repeat_due = (
                        not http_alarm_active
                        or (now_mono - last_http_alarm_mono) >= max(30.0, self._persistent_http_alarm_s)
                    )
                    if alarm_threshold_hit and alarm_repeat_due:
                        http_alarm_active = True
                        last_http_alarm_mono = now_mono
                        with self._metrics_lock:
                            self.persistent_http_alarms += 1
                            alarm_count = self.persistent_http_alarms
                        sc = exc.status_code
                        category = "auth_refused" if sc in (401, 403) else "http_error"
                        sc_str = str(sc) if sc is not None else "none"
                        alarm_line = (
                            f"CANON_HTTP_PERSISTENT_ERROR_ALARM pid={self.pid[:12]} inc={self.inc} "
                            f"category={category} status_code={sc_str} outage_s={outage_s:.1f} "
                            f"unit_attempts={unit_outage_attempts} total_retries={total_retries} "
                            f"alarms={alarm_count} member={unit['member']} block_idx={unit['block_idx']} "
                            f"err={str(exc)[:160]}"
                        )
                        print(alarm_line, flush=True)
                        log.error("%s", alarm_line)
                    if outage_s >= self._unreachable_alarm_s and (
                        not unreachable_alarm_active
                        or (now_mono - last_unreachable_alarm_mono) >= max(30.0, self._unreachable_alarm_s)
                    ):
                        unreachable_alarm_active = True
                        last_unreachable_alarm_mono = now_mono
                        with self._metrics_lock:
                            self.unreachable_alarms += 1
                            u_count = self.unreachable_alarms
                        u_line = (
                            f"CANON_DATA_SERVER_UNREACHABLE_ALARM pid={self.pid[:12]} inc={self.inc} "
                            f"outage_s={outage_s:.1f} threshold_s={self._unreachable_alarm_s:.1f} "
                            f"unit_attempts={unit_outage_attempts} total_retries={total_retries} "
                            f"alarms={u_count} member={unit['member']} block_idx={unit['block_idx']} "
                            f"err={str(exc)[:160]}"
                        )
                        print(u_line, flush=True)
                        log.error("%s", u_line)
                    self._stop_ev.wait(backoff)
                    backoff = min(self._http_retry_max_backoff_s, backoff * 1.5)
                    continue
        return None

    def _pack_one_batch(self) -> _PreparedBatch | None:
        """Pack ``batch_rows`` sequences of length ``seq_len`` strictly within a single ``range_id``."""
        rows = self.batch_rows
        seq_len = self.seq_len
        inp_rows = np.full((rows, seq_len), PRODUCTION_EOS, dtype="<u4")
        tgt_rows = np.full((rows, seq_len), PRODUCTION_EOS, dtype="<u4")
        msk_rows = np.zeros((rows, seq_len), dtype=np.uint8)
        row_doc_lengths: list[tuple[int, ...]] = []
        part_completions: list[tuple[str, int, int, bool, str, int, int, int, int]] = []
        batch_parts_samples: dict[tuple[str, int, int], int] = {}
        member_toks: dict[str, int] = {}
        domain_toks: dict[str, int] = {}
        batch_range_id: str | None = None
        primary_member = ""
        primary_domain = ""
        primary_block_idx = -1
        primary_part_idx = 0
        primary_epoch = 0
        primary_rank = 0
        primary_tok_start = 0
        primary_tok_end = 0
        row_origins_list: list[dict[str, Any]] = []
        filled_rows = 0

        for r_idx in range(rows):
            pos = 0
            r_lens: list[int] = []
            row_touched_parts: set[tuple[str, int, int]] = set()
            row_first_member = ""
            row_first_part = 0
            row_first_epoch = 0
            row_first_rank = 0
            row_first_bidx = -1
            row_first_tok_start = 0
            row_last_tok_end = 0
            while pos < seq_len:
                if self._cur_block is None:
                    # Keep all rows of one batch bound to ONE range_id (productive-work authoring invariant!)
                    # AND never call client.issue() mid-batch after exhausting the current grant's parts
                    # (otherwise a young node with young_outstanding_ranges=1 deadlocks waiting on REFUSED_LEAD).
                    if batch_range_id is not None and (
                        not self._part_queue or self._part_queue[0]["range_id"] != batch_range_id
                    ):
                        break
                    nxt = self._next_verified_block(required_range_id=batch_range_id)
                    if nxt is None:
                        if batch_range_id is not None:
                            break
                        return None
                    blk, resume_off = nxt
                    if batch_range_id is not None and blk.range_id != batch_range_id:
                        # Put back for next batch
                        self._cur_block = blk
                        self._cur_tok_off = resume_off
                        break
                    self._cur_block = blk
                    self._cur_tok_off = min(resume_off, int(blk.tokens.size))
                blk = self._cur_block
                if batch_range_id is None:
                    batch_range_id = blk.range_id
                elif blk.range_id != batch_range_id:
                    break

                total_toks = int(blk.tokens.size)
                avail = total_toks - self._cur_tok_off
                if avail <= 1:
                    # Block exhausted
                    part_completions.append((
                        blk.range_id, blk.part_idx, blk.part_tokens, blk.is_replay_only,
                        blk.member, blk.epoch, blk.rank, blk.block_idx, blk.manifest_revision,
                    ))
                    row_touched_parts.add((blk.range_id, blk.part_idx, blk.part_tokens))
                    self._cur_block = None
                    self._cur_tok_off = 0
                    continue

                # Copy up to (seq_len - pos) tokens. When reaching the end of the block, include
                # the terminal boundary token with target=EOS and mask=0 so DocumentLayout.validate
                # always sees mask[start - 1] == 0 before the next block or row-end padding.
                take = min(seq_len - pos, avail)
                seg_in = blk.tokens[self._cur_tok_off : self._cur_tok_off + take]
                at_block_end = (self._cur_tok_off + take) >= total_toks
                if at_block_end:
                    seg_tg = np.empty(take, dtype="<u4")
                    if take > 1:
                        seg_tg[:-1] = blk.tokens[self._cur_tok_off + 1 : total_toks]
                    seg_tg[-1] = PRODUCTION_EOS
                else:
                    seg_tg = blk.tokens[self._cur_tok_off + 1 : self._cur_tok_off + take + 1]
                inp_rows[r_idx, pos : pos + take] = seg_in
                tgt_rows[r_idx, pos : pos + take] = seg_tg
                # Mask out cross-document EOS prediction and any terminal block-boundary position.
                valid_mask = (seg_in != PRODUCTION_EOS).astype(np.uint8)
                if at_block_end:
                    valid_mask[-1] = 0
                msk_rows[r_idx, pos : pos + take] = valid_mask
                # Record document segment lengths inside this row for flash-attention doc masking
                eos_positions = np.flatnonzero(seg_in == PRODUCTION_EOS)
                seg_start = 0
                for ep in eos_positions:
                    ln = int(ep) - seg_start + 1
                    if ln > 0:
                        r_lens.append(ln)
                    seg_start = int(ep) + 1
                if seg_start < take:
                    r_lens.append(take - seg_start)

                if not row_first_member:
                    row_first_member = blk.member
                    row_first_part = blk.part_idx
                    row_first_epoch = blk.epoch
                    row_first_rank = blk.rank
                    row_first_bidx = blk.block_idx
                    row_first_tok_start = self._cur_tok_off
                pos += take
                if not primary_member:
                    primary_member = blk.member
                    primary_domain = blk.plan_domain
                    primary_block_idx = blk.block_idx
                    primary_part_idx = blk.part_idx
                    primary_epoch = blk.epoch
                    primary_rank = blk.rank
                    primary_tok_start = self._cur_tok_off
                self._cur_tok_off += take
                if blk.member == row_first_member and blk.block_idx == row_first_bidx:
                    row_last_tok_end = self._cur_tok_off
                if blk.member == primary_member and blk.block_idx == primary_block_idx:
                    primary_tok_end = self._cur_tok_off
                member_toks[blk.member] = member_toks.get(blk.member, 0) + take
                domain_toks[blk.plan_domain] = domain_toks.get(blk.plan_domain, 0) + take
                row_touched_parts.add((blk.range_id, blk.part_idx, blk.part_tokens))

                if at_block_end or self._cur_tok_off >= total_toks - 1:
                    part_completions.append((
                        blk.range_id, blk.part_idx, blk.part_tokens, blk.is_replay_only,
                        blk.member, blk.epoch, blk.rank, blk.block_idx, blk.manifest_revision,
                    ))
                    self._cur_block = None
                    self._cur_tok_off = 0

            if pos == 0:
                # Current grant exhausted before starting this row; emit exact short tail batch without empty zero rows.
                break
            filled_rows += 1
            for pk in row_touched_parts:
                batch_parts_samples[pk] = batch_parts_samples.get(pk, 0) + 1
            if pos < seq_len:
                r_lens.append(seq_len - pos)
            row_doc_lengths.append(tuple(r_lens))
            row_origins_list.append(
                {
                    "range_id": str(batch_range_id or ""),
                    "part": int(row_first_part),
                    "member": row_first_member,
                    "epoch": int(row_first_epoch),
                    "rank": int(row_first_rank),
                    "block_idx": int(row_first_bidx),
                    "tok_start": int(row_first_tok_start),
                    "tok_end": int(row_last_tok_end),
                }
            )

        if batch_range_id is None or filled_rows == 0:
            return None

        self._batch_seq += 1
        actual_rows = filled_rows
        if actual_rows < rows:
            inp_rows = np.ascontiguousarray(inp_rows[:actual_rows])
            tgt_rows = np.ascontiguousarray(tgt_rows[:actual_rows])
            msk_rows = np.ascontiguousarray(msk_rows[:actual_rows])
        inp_bytes = inp_rows.tobytes()
        tgt_bytes = tgt_rows.tobytes()
        msk_bytes = msk_rows.tobytes()
        if not batch_parts_samples and self._cur_block is not None:
            batch_parts_samples[(self._cur_block.range_id, self._cur_block.part_idx, self._cur_block.part_tokens)] = actual_rows
        parts_tuple = tuple(
            (rid, p_idx, p_toks, samples)
            for (rid, p_idx, p_toks), samples in batch_parts_samples.items()
        )
        actual_tokens = int(msk_rows.sum())
        slot_capacity = actual_rows * seq_len
        with self._metrics_lock:
            token_pos_start = int(self._token_pos)
            token_pos_end = token_pos_start + slot_capacity
            self._token_pos = token_pos_end
            served_now = int(self._served_tokens)
        for r_i, orig in enumerate(row_origins_list):
            orig["rows"] = actual_rows
            orig["tokens"] = actual_tokens
            orig["token_pos"] = token_pos_start + r_i * seq_len
            orig["token_pos_end"] = token_pos_end if r_i == 0 else (token_pos_start + (r_i + 1) * seq_len)
            orig["served_tokens"] = served_now
        batch = TokenBatch(
            batch_id=self._batch_seq,
            inputs=inp_bytes,
            targets=tgt_bytes,
            mask=msk_bytes,
            rows=actual_rows,
            seq_len=seq_len,
            input_tokens=slot_capacity,
            actual_tokens=actual_tokens,
            slot_capacity=slot_capacity,
            parts=parts_tuple,
            tokenizer=self.identity.tokenizer,
            vocab=self.identity.vocab,
        )
        # Exact cursor immediately AFTER this batch
        if self._cur_block is not None:
            cur_snap = {
                "v": 2,
                "participant_id": self.pid,
                "incarnation": self.inc,
                "batch_seq": self._batch_seq,
                "batch_rows": self.batch_rows,
                "token_pos": token_pos_end,
                "served_tokens": served_now,
                "range_id": self._cur_block.range_id,
                "part_idx": self._cur_block.part_idx,
                "part_tokens": self._cur_block.part_tokens,
                "member": self._cur_block.member,
                "epoch": self._cur_block.epoch,
                "rank": self._cur_block.rank,
                "block_idx": self._cur_block.block_idx,
                "token_offset": self._cur_tok_off,
                "manifest_revision": int(self._manifest["revision"]),
            }
        else:
            cur_snap = {
                "v": 2,
                "participant_id": self.pid,
                "incarnation": self.inc,
                "batch_seq": self._batch_seq,
                "batch_rows": self.batch_rows,
                "token_pos": token_pos_end,
                "served_tokens": served_now,
                "range_id": batch_range_id,
                "part_idx": 0,
                "part_tokens": 0,
                "member": None,
                "epoch": 0,
                "rank": 0,
                "block_idx": None,
                "token_offset": 0,
                "manifest_revision": int(self._manifest["revision"]),
            }
        return _PreparedBatch(
            batch=batch,
            doc_lengths=tuple(row_doc_lengths),
            part_completions=part_completions,
            cursor_after=cur_snap,
            member_tokens=member_toks,
            domain_tokens=domain_toks,
            primary_member=primary_member,
            primary_domain=primary_domain,
            primary_block_idx=primary_block_idx,
            primary_tok_start=primary_tok_start,
            primary_tok_end=primary_tok_end,
            primary_range_id=batch_range_id,
            primary_part_idx=primary_part_idx,
            primary_epoch=primary_epoch,
            primary_rank=primary_rank,
            token_pos_start=token_pos_start,
            token_pos_end=token_pos_end,
            served_tokens=served_now,
            row_origins=tuple(row_origins_list),
        )

    def _producer_loop(self) -> None:
        try:
            self._bootstrap_resume_and_held_ranges()
            while not self._stop_ev.is_set():
                prep = self._pack_one_batch()
                if prep is None:
                    if self._stop_ev.is_set():
                        return
                    self._stop_ev.wait(0.1)
                    continue
                while not self._stop_ev.is_set():
                    try:
                        self._ready_q.put(prep, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            # Never store a transient DynError as the dead-producer fault: the backend treats
            # _ISSUE_TRANSIENT as "waiting" and would spin forever with a dead producer thread.
            stored_exc: BaseException = exc
            if isinstance(exc, DynError) and exc.status in _ISSUE_TRANSIENT:
                stored_exc = DynError(
                    D.REFUSED_STATE,
                    f"canon producer terminated on {exc.status.name}: {exc}",
                )
            with self._fault_lock:
                self._fault = stored_exc
            log.error("CANON_PRODUCER_FAULT pid=%s inc=%d err=%s", self.pid[:12], self.inc, stored_exc)

    def pull(self, *, timeout_s: float = 0.5) -> TokenBatch | None:
        """Non-blocking-safe pull (P1-6): never hangs indefinitely; returns None while waiting on outage."""
        with self._fault_lock:
            if self._fault is not None:
                raise self._fault
        if self._abandoned_fatal:
            raise DynError(D.REFUSED_STATE, "canon stream abandoned after incomplete step")
        if self._outstanding is not None:
            raise DynError(D.REFUSED_STATE, "previous batch was not trained")
        if self._stop_ev.is_set():
            return None
        self._ensure_started()
        try:
            prep = self._ready_q.get(timeout=float(timeout_s))
        except queue.Empty:
            with self._fault_lock:
                if self._fault is not None:
                    raise self._fault
            return None
        self._inflight[prep.batch.batch_id] = prep
        self._last_pulled = prep
        self._outstanding = prep.batch
        self._input_batch = (prep.batch, prep.row_origins)
        return prep.batch

    def documents(self, batch: TokenBatch):
        from mesh.participant.backends.mlx_native.batches import DocumentMetadata
        prep = self._inflight.get(batch.batch_id) or self._last_pulled
        if prep is None or prep.batch.batch_id != batch.batch_id:
            raise DynError(D.REFUSED_BINDING, "unknown batch for document metadata")
        meta = DocumentMetadata(DocumentMetadata.batch_digest_for(batch), prep.doc_lengths)
        return meta, ids.sha256(meta.to_bytes())

    def spark_documents(self, batch: TokenBatch):
        from mesh.backends.spark_gb10.documents import DocumentLayout
        meta, _ = self.documents(batch)
        return DocumentLayout.from_lengths(batch, meta.lengths)

    def mlx_documents(self, batch: TokenBatch):
        return self.documents(batch)

    def note_trained(self, batch: TokenBatch) -> None:
        if self._outstanding is not None and batch is not self._outstanding:
            raise DynError(D.REFUSED_STATE, "batch is not the outstanding batch")
        prep = self._inflight.pop(batch.batch_id, None)
        if prep is None:
            raise DynError(D.REFUSED_BINDING, "note_trained for unknown/duplicate batch")
        self._outstanding = None
        _span_note_trained(self, prep)  # sealed spot_data_span hook (mesh/guards/spot_span.py): one dictionary read when the key is absent
        self._progress_mono = time.monotonic()
        self.consumed.add(batch.input_tokens, batch.actual_tokens, accepted=True)
        with self._metrics_lock:
            self._trained_batches += 1
            self.trained_tokens_total += batch.actual_tokens
            served_now = max(int(self._served_tokens), int(prep.served_tokens))
            for m, t in prep.member_tokens.items():
                self.member_tokens_trained[m] = self.member_tokens_trained.get(m, 0) + t
            for d, t in prep.domain_tokens.items():
                self.domain_tokens_trained[d] = self.domain_tokens_trained.get(d, 0) + t

        with self._cursor_lock:
            for _rid, _pidx, _ptoks, _replay_only, member, epoch, rank, block_idx, _mrev in prep.part_completions:
                ck = (str(member), int(epoch), int(rank), int(block_idx))
                if ck not in self._cursor_completed_set:
                    self._cursor_completed_set.add(ck)
                    self._cursor_completed_units.append([ck[0], ck[1], ck[2], ck[3]])
            if len(self._cursor_completed_units) > 4096:
                dropped = self._cursor_completed_units[:-4096]
                self._cursor_completed_units = self._cursor_completed_units[-4096:]
                for d_row in dropped:
                    self._cursor_completed_set.discard((str(d_row[0]), int(d_row[1]), int(d_row[2]), int(d_row[3])))
            cur_after = dict(prep.cursor_after)
            cur_after["consumed"] = self.consumed.payload()
            cur_after["served_tokens"] = served_now
            cur_after["completed_units"] = [list(r) for r in self._cursor_completed_units]
            self._last_cursor = cur_after

        # Persist exact cursor atomically BEFORE flushing completions (P0-3: crash between flush & cursor is safe!)
        if self._cursor_path is not None:
            self.save_cursor(self._cursor_path)

        log.info(
            "CANON_BATCH_TRAINED pid=%s inc=%d batch_seq=%d rows=%d range=%s member=%s domain=%s "
            "block_idx=%d tok_start=%d tok_end=%d actual_tok=%d token_pos=%d served_tokens=%d sha256=%s",
            self.pid[:12],
            self.inc,
            int(batch.batch_id),
            int(batch.rows),
            prep.primary_range_id[:12],
            prep.primary_member,
            prep.primary_domain,
            prep.primary_block_idx,
            prep.primary_tok_start,
            prep.primary_tok_end,
            int(batch.actual_tokens),
            int(prep.token_pos_end),
            served_now,
            hashlib.sha256(batch.inputs).hexdigest()[:16],
        )

        # Persist completed blocks to local journal BEFORE reporting to DataAuthority so any crash
        # between checkpoint and SIGKILL replays every completed post-checkpoint block with zero loss.
        journal_entries = [
            {
                "completed_at_batch_seq": int(batch.batch_id),
                "range_id": str(rid),
                "part": int(pidx),
                "tokens": int(ptoks),
                "member": str(member),
                "epoch": int(epoch),
                "rank": int(rank),
                "block_idx": int(block_idx),
                "manifest_revision": int(mrev),
            }
            for rid, pidx, ptoks, replay_only, member, epoch, rank, block_idx, mrev in prep.part_completions
            if not replay_only
        ]
        if journal_entries:
            self._record_completed_journal(journal_entries)

        # Report completed canon range parts to etcd DataAuthority immediately after training.
        # Learner-side completion delay is dropped: it widened the crash trained-twice window
        # and saved zero transactions on the sequential ticketed dispatch path (cross-learner
        # batching is handled in the relay CompletionBatcher instead).
        any_real_completion = False
        for rid, pidx, ptoks, replay_only, *_rest in prep.part_completions:
            if replay_only:
                continue
            any_real_completion = True
            self.client.record_completed(rid, pidx, ptoks)
        if any_real_completion:
            self._flush_completions_safe()

        if self._trained_batches % self._telemetry_every == 0:
            self.log_telemetry()

    def _flush_completions_safe(self, *, best_effort: bool = False) -> None:
        lock = getattr(self.client, "_lock", None)
        if lock is not None:
            with lock:
                n_pending = len(self.client.state.get("pending") or [])
        else:
            n_pending = len(self.client.state.get("pending") or [])
        if n_pending <= 0:
            return
        try:
            self.client.flush()
            self._last_complete_flush_mono = time.monotonic()
            self._unfenced_auth_complete_started_mono = None
            with self._metrics_lock:
                self.complete_flushes += 1
                self.complete_parts_batched += n_pending
        except (OSError, TimeoutError, ConnectionError) as exc:
            log.warning("CANON_COMPLETE_DEFERRED transport_err=%s", exc)
        except DynError as exc:
            if best_effort:
                log.warning("CANON_COMPLETE_DEFERRED best_effort status=%s err=%s", exc.status.name, str(exc)[:160])
                return
            widened = transient_refusal_retry_enabled()
            retry_bridge_limit = (
                widened
                and exc.status == D.REFUSED_LIMIT
                and (
                    getattr(exc, "origin", "local") == "bridge_limit"
                    or "rank bridge" in str(exc)
                )
            )
            deferrable = (
                D.RETRY_NOT_LEADER,
                D.RETRY_UNAVAILABLE,
                D.UNKNOWN_COMMIT,
                D.PENDING,
                D.HEAD_BELOW_FLOOR,
                D.REFUSED_DEADLINE,
            ) + (
                (
                    D.HEAD_STALE,
                    D.REFUSED_PREDECESSOR,
                    D.RELAY_BUSY,
                    D.RATE_LIMITED,
                    D.REPLAY,
                )
                if widened
                else ()
            )
            defer_unfenced_auth = False
            if widened and exc.status == D.REFUSED_AUTH:
                can_defer, auth_budget = self._can_retry_unfenced_auth(exc)
                if can_defer:
                    now_mono = time.monotonic()
                    started = getattr(self, "_unfenced_auth_complete_started_mono", None)
                    if started is None:
                        started = now_mono
                        self._unfenced_auth_complete_started_mono = started
                    if (now_mono - started) < auth_budget:
                        defer_unfenced_auth = True
            if exc.status not in deferrable and not retry_bridge_limit and not defer_unfenced_auth:
                raise
            log.warning("CANON_COMPLETE_DEFERRED status=%s err=%s", exc.status.name, str(exc)[:160])

    def retry_completions(self) -> None:
        self.client.flush()

    def cursor_snapshot(self) -> dict[str, Any]:
        with self._cursor_lock:
            return dict(self._last_cursor)

    def snapshot_cursor(self) -> dict[str, Any]:
        """Alias used by AsyncLocalCheckpointWriter / fleet_native_export."""
        return self.cursor_snapshot()

    def save_cursor(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        snap = self.cursor_snapshot()
        tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(snap, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(p)

    def telemetry_dict(self) -> dict[str, Any]:
        elapsed = max(1e-3, time.monotonic() - self._t_start)
        with self._metrics_lock:
            fetch_tok_s = self.fetched_tokens / max(1e-6, self.fetch_active_s)
            train_tok_s = self.trained_tokens_total / elapsed
            return {
                "participant_id": self.pid,
                "incarnation": self.inc,
                "batches_trained": self._trained_batches,
                "trained_tokens": self.trained_tokens_total,
                "fetched_blocks": self.fetched_blocks,
                "fetched_tokens": self.fetched_tokens,
                "fetched_bytes": self.fetched_bytes,
                "fetch_active_s": round(self.fetch_active_s, 4),
                "bg_fetch_tok_s": round(fetch_tok_s, 1),
                "train_tok_s": round(train_tok_s, 1),
                "fetch_to_train_ratio": round(fetch_tok_s / max(1.0, train_tok_s), 2),
                "distinct_members_seen": len(self.member_tokens_trained),
                "domain_tokens": dict(sorted(self.domain_tokens_trained.items())),
                "integrity_failures": self.integrity_failures,
                "outage_retries": self.outage_retries,
                "corrupt_reports": self.corrupt_reports,
                "manifest_refresh_errors": self.manifest_refresh_errors,
                "persistent_http_alarms": self.persistent_http_alarms,
            }

    def log_telemetry(self) -> None:
        t = self.telemetry_dict()
        log.info(
            "CANON_STREAM_TELEMETRY pid=%s batches=%d trained_tok=%d bg_fetch_tok_s=%.1f "
            "train_tok_s=%.1f ratio=%.2fx members=%d integrity_fail=%d outage_retries=%d domains=%s",
            t["participant_id"][:12],
            t["batches_trained"],
            t["trained_tokens"],
            t["bg_fetch_tok_s"],
            t["train_tok_s"],
            t["fetch_to_train_ratio"],
            t["distinct_members_seen"],
            t["integrity_failures"],
            t["outage_retries"],
            json.dumps(t["domain_tokens"], sort_keys=True),
        )

    def note_abandoned(self, batch: TokenBatch) -> None:
        self._inflight.pop(batch.batch_id, None)
        if self._outstanding is batch:
            self._outstanding = None
        self._abandoned_fatal = True
        self._stop_ev.set()
        self.consumed.add(batch.input_tokens, batch.actual_tokens, accepted=False)

    def diagnostics(self) -> dict[str, Any]:
        t = self.telemetry_dict()
        t["consumed"] = self.consumed.payload()
        lock = getattr(self.client, "_lock", None)
        if lock is not None:
            with lock:
                t["pending"] = len(self.client.state["pending"])
                t["completed_parts"] = self.client.state["completed_total"]
        else:
            t["pending"] = len(self.client.state["pending"])
            t["completed_parts"] = self.client.state["completed_total"]
        return t

    def _pending_count(self) -> int:
        lock = getattr(self.client, "_lock", None)
        if lock is not None:
            with lock:
                return len(self.client.state.get("pending") or [])
        return len(self.client.state.get("pending") or [])

    def _flush_completions_for_clean_stop(self, *, timeout_s: float = 15.0) -> tuple[bool, int, str | None]:
        """Flush every pending Complete with bounded retries before clean shutdown.

        Never silently swallows transient errors on the first try: retries until
        ``pending == 0`` or ``timeout_s`` expires, and explicitly reports any
        remaining unflushed completions so clean stop cannot hide trained-twice drift.
        """
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        backoff = 0.05
        last_err: str | None = None
        while True:
            rem = self._pending_count()
            if rem <= 0:
                return True, 0, None
            try:
                self.client.flush()
                self._last_complete_flush_mono = time.monotonic()
                self._unfenced_auth_complete_started_mono = None
                with self._metrics_lock:
                    self.complete_flushes += 1
                    self.complete_parts_batched += rem
            except (OSError, TimeoutError, ConnectionError) as exc:
                last_err = str(exc)
            except DynError as exc:
                last_err = f"{exc.status.name}: {exc}"
                if exc.status not in (
                    D.RETRY_NOT_LEADER,
                    D.RETRY_UNAVAILABLE,
                    D.UNKNOWN_COMMIT,
                    D.PENDING,
                    D.HEAD_BELOW_FLOOR,
                    D.HEAD_STALE,
                    D.REFUSED_DEADLINE,
                    D.REFUSED_PREDECESSOR,
                    D.RELAY_BUSY,
                    D.RATE_LIMITED,
                    D.REPLAY,
                    D.REFUSED_LIMIT,
                ):
                    break
            rem = self._pending_count()
            if rem <= 0:
                return True, 0, None
            now = time.monotonic()
            if now >= deadline:
                break
            time.sleep(min(backoff, max(0.01, deadline - now)))
            backoff = min(0.5, backoff * 2.0)
        rem = self._pending_count()
        if rem > 0:
            log.error("CANON_CLEAN_STOP_UNFLUSHED_COMPLETIONS pending=%d err=%s", rem, last_err)
        return rem == 0, rem, last_err

    def stop(self, fence: str | None = None, *, reason: str | None = None, flush_timeout_s: float = 15.0) -> dict[str, Any]:
        self._stop_ev.set()
        out: dict[str, Any] = {"reason": reason, "fence": fence, "abandoned": False}
        if fence is None:
            ro_s = getattr(self, "run_object", None)
            is_dyn_stop = True if ro_s is None else bool(ro_s.get("open_admission") or ro_s.get("learner_tier"))
            # Dynamic fleets flush pending completions on a clean stop. On the default path the
            # stream stops without any completion RPC, exactly as at 589306942.
            if is_dyn_stop:
                flushed_ok, rem, err = self._flush_completions_for_clean_stop(timeout_s=flush_timeout_s)
                out["flushed_ok"] = flushed_ok
                out["pending_remaining"] = rem
                if err and not flushed_ok:
                    out["error"] = err
        if fence is not None:
            try:
                res = self.client.on_fence(fence)
                out["abandoned"] = True
                out["result"] = res
            except Exception as exc:
                out["error"] = str(exc)
        return out

    def drain(self, fence_id: str) -> dict[str, Any]:
        return self.stop(fence_id, reason="drain")

    def fence(self, fence_id: str) -> dict[str, Any]:
        return self.stop(fence_id, reason="fence")

    def close(self) -> None:
        self._stop_ev.set()
        ro_c = getattr(self, "run_object", None)
        is_dyn_close = True if ro_c is None else bool(ro_c.get("open_admission") or ro_c.get("learner_tier"))
        # Only dynamic fleets flush on close; the default path closes as at 589306942.
        if is_dyn_close and self._pending_count() > 0:
            fence_id = None
            lock = getattr(self.client, "_lock", None)
            if lock is not None:
                with lock:
                    fence_id = self.client.state.get("fence_id")
            else:
                fence_id = self.client.state.get("fence_id")
            if fence_id is None:
                self._flush_completions_for_clean_stop(timeout_s=10.0)
        self._cancel_prefetch_futures()
        if self._producer_th.is_alive():
            self._producer_th.join(timeout=3.0)
        self._fetch_pool.shutdown(wait=False, cancel_futures=True)
        self.http.close()


# Backward-compatible alias
CanonStreamingReader = CanonFleetStream
