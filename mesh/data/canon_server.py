"""High-concurrency async TLS streaming server & replica cache for ``canon_blocks:1``.

Production architecture (fixes P0-4, P1-1, P1-2, P1-6):
- ``asyncio`` HTTP/1.1 + TLS server supporting thousands of concurrent keep-alive
  clients with bounded idle timeouts and a dedicated disk I/O thread pool for
  lock-free ``os.pread`` (no thread-per-connection semaphore bottleneck).
- Zero whole-sidecar reloads and zero Python Merkle rebuilds: uses zero-copy
  mmap'd ``CIDX`` v1 files (``mesh.data.canon_index.MmapCidx``) cached on local
  storage (read-only on NAS).
- Mode 1 pre-sealed ``blocks_merkle_root`` requires ZERO online signing keys on
  the block server (no ``control_seed`` on the data plane).
- Fleet-identity Ed25519 request authentication on every block, manifest, and
  validation read, backed by live etcd ``members/0`` membership & fence checks
  with timestamp skew bounds and nonce replay protection.
- Built-in replica/relay cache mode (``--upstream-url``) with bounded local disk
  LRU cache and single-flight request coalescing for manifests, validation sets,
  and blocks.
- Grants are NEVER served here; all grant authority lives in the fleet's etcd
  ``DataAuthority`` over ``DynGrant`` gRPC.
"""
from __future__ import annotations

import argparse
import asyncio
import bisect
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import re
import resource
import signal
import socket
import ssl
import struct
import subprocess
import threading
import time
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mesh.control import schema as S
from mesh.runtime.backbone import pq_kex as _pq_kex
from mesh.data.canon_index import (
    CidxDiskCache,
    DEFAULT_CIDX_MAX_BYTES,
    ENTRY_WIRE_V2_DTYPE,
    MmapCidx,
    build_cidx,
    cidx_path_for_file,
    read_cidx_file_root,
    resolve_cidx_max_bytes,
)
from mesh.data.canon_schedule import (
    compute_member_file_merkle,
    seam_safe_epoch_block,
    verify_manifest,
)
from mesh.data.canon_trust import (
    MerkleTree,
    sign_block_http_request,
    verify_block_commitment,
    verify_block_http_request,
    verify_canon_manifest,
    verify_canon_record,
)
from mesh.data.canon_zstd import decompress as zstd_decompress
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

__all__ = [
    "BLOCK_FRAME_MAGIC",
    "BLOCK_FRAME_V2_HEADER",
    "BLOCK_META_V2_HEADER",
    "ENTRY_WIRE_DTYPE",
    "ENTRY_WIRE_V2_DTYPE",
    "FleetMemberAuthenticator",
    "CanonCorpusStore",
    "CanonUpstreamHttpError",
    "CanonReplicaVerifyError",
    "CanonReplicaStore",
    "CanonAsyncServer",
    "generate_self_signed_tls",
    "make_upstream_auth_lookup",
    "parse_block_frame",
    "serve_canon",
    "serve_canon_replica",
]

from mesh.runtime import said_hooks as _said_hooks
log = logging.getLogger(__name__)


def _replica_verify_enabled() -> bool:
    return os.environ.get("MESH_CANON_REPLICA_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")


def _auth_cache_scale_enabled() -> bool:
    return os.environ.get("MESH_CANON_AUTH_CACHE_SCALE", "0").strip().lower() in ("1", "true", "yes", "on")

BLOCK_FRAME_MAGIC = b"CNBK"
BLOCK_FRAME_V1_HEADER = struct.Struct("<4sHHII")
BLOCK_META_V1_HEADER = struct.Struct("<I32sI")
# v2 authenticated header: magic, version=2, flags, meta_len, proof_len, zstd_len
BLOCK_FRAME_V2_HEADER = struct.Struct("<4sHHIII")
# v2 meta header: blk_ntok, blk_sha256, blk_class, n_entries
BLOCK_META_V2_HEADER = struct.Struct("<I32sII")

ENTRY_WIRE_DTYPE = ENTRY_WIRE_V2_DTYPE

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_MAX_BATCH_BLOCKS = 32
_MAX_HEADER_BYTES = 16384


def parse_block_frame(
    data: bytes | memoryview,
    offset: int = 0,
) -> tuple[int, bytes, int, np.ndarray, bytes, memoryview, dict[str, Any], int]:
    """Parse one ``CNBK`` v2 frame starting at ``offset``.

    Returns ``(blk_ntok, blk_sha256, blk_class, entries_np, entries_wire_bytes,
               zstd_view, proof_dict, next_offset)``.
    """
    view = memoryview(data)
    if len(view) - offset < BLOCK_FRAME_V2_HEADER.size:
        raise ValueError("truncated CNBK v2 frame header")
    magic, version, _flags, meta_len, proof_len, zstd_len = BLOCK_FRAME_V2_HEADER.unpack_from(view, offset)
    if magic != BLOCK_FRAME_MAGIC or version != 2:
        raise ValueError(f"invalid CNBK frame magic/version: {magic!r} v={version}")
    pos = offset + BLOCK_FRAME_V2_HEADER.size
    end = pos + meta_len + proof_len + zstd_len
    if end > len(view):
        raise ValueError(f"truncated CNBK v2 frame body: need {end}, have {len(view)}")
    if meta_len < BLOCK_META_V2_HEADER.size:
        raise ValueError("truncated CNBK v2 metadata header")
    blk_ntok, blk_sha256, blk_class, n_entries = BLOCK_META_V2_HEADER.unpack_from(view, pos)
    expected_meta = BLOCK_META_V2_HEADER.size + n_entries * ENTRY_WIRE_V2_DTYPE.itemsize
    if meta_len != expected_meta:
        raise ValueError(f"CNBK v2 meta_len {meta_len} != expected {expected_meta}")
    entries_start = pos + BLOCK_META_V2_HEADER.size
    entries_end = entries_start + n_entries * ENTRY_WIRE_V2_DTYPE.itemsize
    entries_wire = bytes(view[entries_start:entries_end])
    entries = np.frombuffer(entries_wire, dtype=ENTRY_WIRE_V2_DTYPE).copy()
    proof_end = entries_end + proof_len
    proof_obj = cbor.decode(bytes(view[entries_end:proof_end])) if proof_len else {}
    zstd_view = view[proof_end:end]
    return int(blk_ntok), bytes(blk_sha256), int(blk_class), entries, entries_wire, zstd_view, proof_obj, end


def generate_self_signed_tls(
    out_dir: str | Path,
    *,
    san_ips: Sequence[str] = ("127.0.0.1",),
    san_dns: Sequence[str] = ("localhost",),
    days: int = 30,
) -> tuple[Path, Path, bytes]:
    """Generate a self-signed TLS cert/key pair and return ``(cert_path, key_path, cert_der_sha256)``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cert_path = out / "canon_server.crt"
    key_path = out / "canon_server.key"
    san_parts = [f"IP:{ip}" for ip in san_ips if ip] + [f"DNS:{d}" for d in san_dns if d]
    san_ext = ",".join(dict.fromkeys(san_parts))
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:prime256v1",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        str(int(days)),
        "-nodes",
        "-subj",
        "/CN=parallax-canon-server",
        "-addext",
        f"subjectAltName={san_ext}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.chmod(key_path, 0o600)
    pem = cert_path.read_text(encoding="ascii")
    der = ssl.PEM_cert_to_DER_cert(pem)
    return cert_path, key_path, hashlib.sha256(der).digest()


# ---------------------------------------------------------------------------
# Fleet-identity request authentication (P1-1)
# ---------------------------------------------------------------------------

class _RowsOfOneCheck:
    """The control store, with the rows of ONE member check read in one request.

    Sealed ``relay_tier_policy.wide_area.member_reads_together``. ``read_together(keys)`` reads the keys in one
    read-only transaction (one revision) and keeps the rows for the calling thread; a later ``get`` of one
    of those keys AT THAT REVISION, by the same thread, is answered from them; ``done()`` drops them.
    Any other read, and every other call, goes to the store. Nothing is kept from one check to the next.
    """

    def __init__(self, store) -> None:
        self._store = store
        self._mine = threading.local()

    def __getattr__(self, name):
        return getattr(self._store, name)

    def read_together(self, keys):
        rows, rev = self._store.get_many(list(keys))
        self._mine.rows, self._mine.rev = rows, rev
        return rows, rev

    def done(self) -> None:
        self._mine.rows = None

    def get(self, key, *, revision: int = 0):
        rows = getattr(self._mine, "rows", None)
        if rows is not None and revision and revision == self._mine.rev and key in rows:
            return rows[key], revision
        return self._store.get(key, revision=revision)


class FleetMemberAuthenticator:
    """Authenticates canon HTTP reads against fleet membership (etcd ``members/0``, upstream origin, or explicit table).

    Enforces Ed25519 signature over ``(method, path, participant_id, incarnation, timestamp_ms,
    nonce, binding)``, timestamp skew bounds, live non-fenced membership, and nonce replay checks.
    Backend outages (etcd timeout/disconnect, upstream 5xx/disconnect) raise ``DynError(D.RETRY_UNAVAILABLE)``
    so callers receive HTTP 503 and retry safely instead of treating outages as HTTP 401.
    """

    def __init__(
        self,
        *,
        binding: Mapping[str, Any],
        pubkey_lookup: Callable[[str, int], bytes | None] | None = None,
        upstream_auth_lookup: Callable[[str, int], bytes | None] | None = None,
        etcd_endpoints: Sequence[str] | None = None,
        etcd_cluster_id: str | None = None,
        etcd_timeout_s: float = 2.0,
        run_id: str | None = None,
        extra_allowed: Mapping[tuple[str, int], bytes] | None = None,
        cache_ttl_s: float | None = None,
        stale_grace_s: float | None = None,
        max_skew_ms: int = 120_000,
        run_object: Mapping[str, Any] | None = None,
        hwm_path: Path | str | None = None,
        head_log_head_provider: Callable[[], bytes | None] | None = None,
        control_pubkey: bytes | None = None,
        require_production: bool = False,
        allow_legacy_unmarked: bool = False,
    ) -> None:
        self.binding = {
            "run_genesis_id": str(binding["run_genesis_id"]),
            "run_id": str(binding["run_id"]),
            "lineage_id": str(binding["lineage_id"]),
        }
        self._run_object = dict(run_object) if isinstance(run_object, Mapping) else None
        if self._run_object is None:
            ro_path = os.environ.get("MESH_CANON_RUN_OBJECT", "").strip()
            if ro_path:
                if not Path(ro_path).is_file():
                    raise RuntimeError(f"MESH_CANON_RUN_OBJECT={ro_path!r} does not exist (fail-closed)")
                try:
                    from mesh.control import production_policy as _PP

                    self._run_object = _PP.verify_and_enforce_run_object_file(
                        ro_path,
                        control_pubkey=(bytes(control_pubkey) if control_pubkey is not None else None),
                        env=os.environ,
                        require_production=require_production,
                        allow_legacy_unmarked=allow_legacy_unmarked,
                        where="canon_server",
                        as_system_exit=False,
                    )
                except Exception as exc:
                    log.error("ALARM failed loading MESH_CANON_RUN_OBJECT=%s (fail-closed): %s", ro_path, exc)
                    raise RuntimeError(f"failed loading MESH_CANON_RUN_OBJECT={ro_path!r}: {exc}") from exc
        if self._run_object is not None:
            from mesh.control import production_policy as _PP
            from mesh.runtime.backbone.tls import set_sealed_transport_security
            _PP.enforce_trusted_process_run_object_policy(
                self._run_object,
                require_production=require_production,
                allow_legacy_unmarked=allow_legacy_unmarked,
                where="canon_server",
            )
            set_sealed_transport_security(self._run_object)
        self._hwm_path: Path | None = Path(hwm_path) if hwm_path is not None else None
        if self._hwm_path is None:
            state_dir = os.environ.get("MESH_CANON_STATE_DIR", "").strip()
            if state_dir:
                self._hwm_path = Path(state_dir) / "open-admit-hwm.json"
        self._head_log_head_provider = head_log_head_provider
        self._control_pubkey = bytes(control_pubkey) if control_pubkey is not None else None
        self._pubkey_lookup = pubkey_lookup
        self._upstream_auth_lookup = upstream_auth_lookup
        self._extra_allowed: dict[tuple[str, int], bytes] = {
            (str(pid), int(inc)): bytes(pub) for (pid, inc), pub in (extra_allowed or {}).items()
        }
        scale_on = _auth_cache_scale_enabled()
        if cache_ttl_s is None:
            self._cache_ttl_s = 5.0
        else:
            self._cache_ttl_s = max(0.05, float(cache_ttl_s))
        if stale_grace_s is None:
            self._stale_grace_s = 0.0
        else:
            self._stale_grace_s = max(0.0, float(stale_grace_s))
        self._member_cache_max = 32768 if scale_on else 8192
        self._nonces_max = 262144 if scale_on else 65536
        self._max_skew_ms = int(max_skew_ms)
        self._lock = threading.Lock()
        # key -> (fresh_until_mono, stale_until_mono, pubkey_or_None)
        self._member_cache: dict[tuple[str, int], tuple[float, float, bytes | None]] = {}
        self._nonces: OrderedDict[str, float] = OrderedDict()
        self._etcd_store = None
        self._members_part = None
        self._etcd_unhealthy_until = 0.0
        if etcd_endpoints:
            from mesh.control.client import EtcdControlStore
            cid_int = (
                int(etcd_cluster_id, 16)
                if isinstance(etcd_cluster_id, str)
                else etcd_cluster_id
            )
            self._etcd_store = EtcdControlStore(
                list(etcd_endpoints),
                timeout=float(etcd_timeout_s),
                expected_cluster_id=cid_int,
            )
            from mesh.control.client import follow_members_if_sealed
            follow_members_if_sealed(self._etcd_store, self._run_object)
            self._members_part = S.Partition(str(run_id or self.binding["run_id"]), "members")
            if self._head_log_head_provider is None and self._run_object is not None:
                from mesh.control import open_admission as _OA_hp
                if _OA_hp.is_enabled(self._run_object):
                    self._head_log_head_provider = _OA_hp.make_store_head_log_head_provider(
                        self._etcd_store,
                        self._run_object,
                        control_pubkey=self._control_pubkey,
                    )

            self._oa_reader = None

    def _get_oa_reader(self):
        if getattr(self, "_oa_reader", None) is None and self._run_object is not None and self._etcd_store is not None:
            from mesh.control import open_admission as OA
            self._oa_reader = OA.OpenAdmissionStoreReader(
                self._etcd_store,
                self._run_object,
                partition=self._members_part,
                hwm_path=self._hwm_path,
                head_log_head_provider=self._head_log_head_provider,
            )
        return getattr(self, "_oa_reader", None)

    def is_extra_allowed(self, pid: str, inc: int) -> bool:
        return (str(pid), int(inc)) in self._extra_allowed

    def _lookup_etcd(self, pid: str, inc: int) -> bytes | None:
        if self._etcd_store is None or self._members_part is None:
            return None
        from mesh.control import members as M
        p = self._members_part
        together = self._rows_of_one_check()
        if together is None:
            return self._lookup_etcd_rows(pid, inc, None)
        try:
            return self._lookup_etcd_rows(pid, inc, together)
        finally:
            together.done()

    def _rows_of_one_check(self):
        """The store that reads one check's rows in one request, when that is sealed; else None."""
        from mesh.control import wide_area as _WA
        if self._run_object is None or not _WA.value(self._run_object, "member_reads_together"):
            return None
        store = self._etcd_store
        if not isinstance(store, _RowsOfOneCheck):
            store = self._etcd_store = _RowsOfOneCheck(store)
            self._oa_reader = None          # the admission reader is rebuilt on this store
        return store

    def _lookup_etcd_rows(self, pid: str, inc: int, together) -> bytes | None:
        from mesh.control import members as M
        p = self._members_part
        try:
            if together is not None:
                from mesh.control import learner_tier as _LT, open_admission as _OA
                part_key = p.key(S.rest("part", pid))
                rows, rev = together.read_together((
                    part_key,
                    p.key(S.rest(_LT.PREFIX_LEARNER_FENCE, pid, inc)),
                    p.key(S.rest(_LT.PREFIX_LEARNER_SESSION, pid)),
                    p.key(S.rest("fence", pid, inc)),
                    p.key(S.rest("pterm", pid)),
                    p.key(_OA.KEY_LOG_HEAD),
                    p.key(S.rest(_OA.PREFIX_REVOKE, pid)),
                    p.key(S.rest(_OA.PREFIX_ADMIT, pid)),
                    # (store lane) the first admission log entry: a run without a log head asks for it on every check
                    p.key(_OA.log_entry_suffix(1)),
                ))
                part_row = rows[part_key]
            else:
                part_row, rev = self._etcd_store.get(p.key(S.rest("part", pid)))
            if part_row is None:
                if self._run_object is None:
                    return None
                from mesh.control import learner_tier as LT
                if not LT.is_enabled(self._run_object):
                    return None
                oa_reader = self._get_oa_reader()
                if oa_reader is None:
                    return None
                lf_row, _ = self._etcd_store.get(p.key(S.rest(LT.PREFIX_LEARNER_FENCE, pid, inc)), revision=rev)
                if lf_row is not None:
                    return None
                sess_row, _ = self._etcd_store.get(p.key(S.rest(LT.PREFIX_LEARNER_SESSION, pid)), revision=rev)
                if sess_row is None:
                    return None
                try:
                    ptr = cbor.decode(sess_row.value)
                    if not isinstance(ptr, dict) or int(ptr.get("incarnation", -1)) != inc:
                        return None
                    admit, _ = oa_reader.verify_participant(pid, inc, revision=rev)
                except DynError as exc:
                    if exc.status == D.RETRY_UNAVAILABLE:
                        raise
                    return None
                except Exception:
                    return None
                pub_raw = admit.get("node_pubkey")
                return bytes(pub_raw) if isinstance(pub_raw, (bytes, bytearray)) and len(pub_raw) == 32 else None
            part = M.PARTICIPANT_RECORD.decode(part_row.value)
            if part.get("status") != "live" or int(part.get("incarnation", 0)) != inc:
                return None
            fence_row, _ = self._etcd_store.get(p.key(S.rest("fence", pid, inc)), revision=rev)
            if fence_row is not None:
                return None
            pterm_row, _ = self._etcd_store.get(p.key(S.rest("pterm", pid)), revision=rev)
            if pterm_row is not None:
                pterm = M.PARTICIPANT_TERM.decode(pterm_row.value)
                if (
                    pterm.get("status") != "live"
                    or int(pterm.get("incarnation", 0)) != inc
                    or int(pterm.get("participant_term", 0)) != int(part.get("term", 0))
                ):
                    return None
            pub = part.get("node_pubkey")
            if not (isinstance(pub, (bytes, bytearray)) and len(pub) == 32):
                return None
            pub_bytes = bytes(pub)
            if self._run_object is not None:
                from mesh.control import open_admission as OA
                if OA.is_enabled(self._run_object):
                    oa_reader = self._get_oa_reader()
                    if oa_reader is None:
                        return None
                    try:
                        oa_reader.verify_participant(
                            pid,
                            inc,
                            node_pubkey=pub_bytes,
                            capacity_class=part.get("capacity_class"),
                            revision=rev,
                        )
                    except DynError as exc:
                        if exc.status == D.RETRY_UNAVAILABLE:
                            raise
                        return None
            return pub_bytes
        except DynError:
            raise
        except Exception as exc:
            log.warning("etcd member auth lookup unavailable for %s/%d: %s", pid[:12], inc, exc)
            raise DynError(D.RETRY_UNAVAILABLE, f"etcd auth lookup unavailable: {exc}") from exc

    def lookup_pubkey(self, pid: str, inc: int) -> bytes | None:
        key = (str(pid), int(inc))
        if key in self._extra_allowed:
            return self._extra_allowed[key]
        now = time.monotonic()
        stale_pub: bytes | None = None
        with self._lock:
            cached = self._member_cache.get(key)
            if cached is not None:
                fresh_until, stale_until, cached_pub = cached
                if fresh_until > now:
                    return cached_pub
                if cached_pub is not None and stale_until > now:
                    stale_pub = cached_pub
            etcd_skip = self._upstream_auth_lookup is not None and now < self._etcd_unhealthy_until

        pub: bytes | None = None
        try:
            if self._pubkey_lookup is not None:
                pub = self._pubkey_lookup(pid, inc)
            elif self._etcd_store is not None and not etcd_skip:
                try:
                    pub = self._lookup_etcd(pid, inc)
                except DynError as exc:
                    if exc.status == D.RETRY_UNAVAILABLE and self._upstream_auth_lookup is not None:
                        with self._lock:
                            self._etcd_unhealthy_until = time.monotonic() + 10.0
                        pub = self._upstream_auth_lookup(pid, inc)
                    else:
                        raise
            elif self._upstream_auth_lookup is not None:
                pub = self._upstream_auth_lookup(pid, inc)
        except DynError as exc:
            # Origin/etcd outage resilience: serve previously verified live pubkey within stale_grace_s
            # ONLY on transient RETRY_UNAVAILABLE. Authoritative misses (pub=None / 404 / fenced) NEVER
            # raise RETRY_UNAVAILABLE and are refused immediately.
            if exc.status == D.RETRY_UNAVAILABLE and stale_pub is not None:
                log.warning(
                    "CANON_AUTH_STALE_GRACE_USED pid=%s inc=%d err=%s",
                    str(pid)[:12],
                    int(inc),
                    str(exc)[:120],
                )
                return stale_pub
            raise

        now2 = time.monotonic()
        with self._lock:
            # Cache positive lookups for cache_ttl_s (+ stale_grace_s on backend outage);
            # brief 0.5s negative cache only on authoritative misses (zero stale grace).
            ttl = self._cache_ttl_s if pub is not None else min(0.5, self._cache_ttl_s)
            stale_until = (now2 + ttl + self._stale_grace_s) if pub is not None else 0.0
            self._member_cache[key] = (now2 + ttl, stale_until, pub)
            if len(self._member_cache) > self._member_cache_max:
                self._member_cache.pop(next(iter(self._member_cache)))
        return pub

    def active_ownership_epoch(self):
        """Read and verify the latest ownership epoch from etcd when dynamic ownership epochs are sealed."""
        if self._etcd_store is None or self._run_object is None:
            return None
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled, read_verified_epoch_chain

        if not dynamic_ownership_epochs_enabled(self._run_object):
            return None
        chain, _rev = read_verified_epoch_chain(self._etcd_store, self._run_object)
        return chain[-1] if chain else None

    def active_owner_blocks(self, pid: str, inc: int) -> tuple[int, ...] | None:
        """Return active block IDs owned by ``(pid, inc)`` from the verified ownership epoch."""
        ep = self.active_ownership_epoch()
        if ep is None:
            return None
        return ep.blocks_written_by(str(pid), int(inc))

    def authenticate(self, method: str, path: str, headers: Mapping[str, str]) -> tuple[str, int]:
        now_ms = int(time.time() * 1000)
        pid, inc, nonce = verify_block_http_request(
            method=method,
            path=path,
            headers=headers,
            pubkey_for_member=self.lookup_pubkey,
            binding=self.binding,
            now_ms=now_ms,
            max_skew_ms=self._max_skew_ms,
        )
        now_mono = time.monotonic()
        nonce_key = f"{pid}:{inc}:{nonce}"
        with self._lock:
            if nonce_key in self._nonces:
                raise DynError(D.REFUSED_REPLAY, "replayed block read nonce")
            self._nonces[nonce_key] = now_mono + 240.0
            while len(self._nonces) > self._nonces_max:
                self._nonces.popitem(last=False)
            # Opportunistically evict expired nonces from front
            while self._nonces:
                first_k, exp = next(iter(self._nonces.items()))
                if exp > now_mono:
                    break
                self._nonces.popitem(last=False)
        return pid, inc


# ---------------------------------------------------------------------------
# Zero-reload mmap'd CIDX Corpus Store (P0-4, P1-2)
# ---------------------------------------------------------------------------

class _RefCountedFd:
    __slots__ = ("fd", "refs", "evicted")

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.refs = 0
        self.evicted = False


class _RefCountedCidx:
    __slots__ = ("mm", "refs", "evicted")

    def __init__(self, mm: MmapCidx) -> None:
        self.mm = mm
        self.refs = 0
        self.evicted = False


class _MemberMeta:
    __slots__ = (
        "name",
        "gen_dir",
        "files",
        "file_ends",
        "n_blocks",
        "train_blocks",
        "files_merkle_root",
        "blocks_merkle_root",
        "files_tree",
        "blocks_file_tree",
    )

    def __init__(
        self,
        name: str,
        gen_dir: Path,
        index_meta: dict[str, Any],
        manifest_row: dict[str, Any],
        *,
        cidx_cache_dir: Path,
    ) -> None:
        self.name = name
        self.gen_dir = gen_dir
        self.files = list(index_meta["files"])
        ends: list[int] = []
        cur = 0
        for f in self.files:
            cur += int(f["n_blocks"])
            ends.append(cur)
        self.file_ends = ends
        self.n_blocks = cur
        self.train_blocks = int(manifest_row["train_blocks"])
        self.files_merkle_root = bytes.fromhex(str(manifest_row["files_merkle_root"]))
        bmr_hex = str(manifest_row.get("blocks_merkle_root") or "")
        self.blocks_merkle_root = bytes.fromhex(bmr_hex) if len(bmr_hex) == 64 else b""
        froot, fleaves = compute_member_file_merkle(index_meta)
        if froot != self.files_merkle_root:
            raise ValueError(f"member {name!r} files_merkle_root mismatch against manifest")
        self.files_tree = MerkleTree(fleaves)
        self.blocks_file_tree: MerkleTree | None = None
        if self.blocks_merkle_root:
            roots: list[bytes] = []
            # Check file_roots.json first, then individual .cidx headers
            fr_map: dict[str, str] = {}
            fr_path = cidx_cache_dir / f"{name}.file_roots.json"
            if fr_path.is_file():
                try:
                    fr_map = json.loads(fr_path.read_text(encoding="utf-8"))
                except Exception:
                    fr_map = {}
            ok = True
            for f in self.files:
                s_sha = str(f["sidecar_sha256"])
                hx = fr_map.get(s_sha)
                if hx and len(hx) == 64:
                    roots.append(bytes.fromhex(hx))
                else:
                    cpath = cidx_path_for_file(cidx_cache_dir, name, s_sha)
                    r = read_cidx_file_root(cpath, expected_sidecar_sha256=s_sha)
                    if r is not None:
                        roots.append(r)
                    else:
                        ok = False
                        break
            if ok and len(roots) == len(self.files):
                t = MerkleTree(roots)
                if t.root == self.blocks_merkle_root:
                    self.blocks_file_tree = t
            if self.blocks_file_tree is None:
                # Build missing .cidx files lazily on startup for this member so Mode 1 ALWAYS works without keys
                from mesh.data.canon_index import preseal_member_cidx
                root, f_roots = preseal_member_cidx(gen_dir, index_meta, cidx_cache_dir, workers=4)
                if root != self.blocks_merkle_root:
                    raise ValueError(f"member {name!r} blocks_merkle_root mismatch against sealed manifest")
                self.blocks_file_tree = MerkleTree(f_roots)

    def locate(self, block_idx: int) -> tuple[int, int]:
        if block_idx < 0 or block_idx >= self.n_blocks:
            raise IndexError(f"block_idx {block_idx} out of range [0, {self.n_blocks}) for {self.name}")
        f_idx = bisect.bisect_right(self.file_ends, block_idx)
        start = 0 if f_idx == 0 else self.file_ends[f_idx - 1]
        return f_idx, block_idx - start


class CanonCorpusStore:
    """Thread-safe read-only corpus store backed by mmap'd ``.cidx`` files and lock-free ``os.pread``."""

    def __init__(
        self,
        canon_root: str | Path,
        manifest_path: str | Path,
        *,
        signed_manifest_path: str | Path | None = None,
        control_pubkey: bytes | None = None,
        val_dir: str | Path | None = None,
        cidx_cache_dir: str | Path | None = None,
        cidx_max_bytes: int | None = None,
        max_cidx: int = 2048,
        max_blk_fds: int = 1024,
        origin_replica: bool = False,
        etcd_endpoints: Sequence[str] | None = None,
        etcd_cluster_id: str | None = None,
        run_object: Mapping[str, Any] | None = None,
    ) -> None:
        self.canon_root = Path(canon_root)
        self._origin_replica = bool(origin_replica)
        self._run_object = dict(run_object) if run_object is not None else None
        self._cursor_provider: Callable[[], dict[str, list[int]]] | None = None
        self._cursor_cache_lock = threading.Lock()
        self._cursor_cache: tuple[float, dict[str, list[int]]] = (0.0, {})
        self._etcd_store = None
        self._grants_part = None
        if etcd_endpoints and self._run_object is not None:
            from mesh.control.client import EtcdControlStore
            cid_int = (
                int(etcd_cluster_id, 16)
                if isinstance(etcd_cluster_id, str)
                else etcd_cluster_id
            )
            self._etcd_store = EtcdControlStore(
                list(etcd_endpoints),
                timeout=2.0,
                expected_cluster_id=cid_int,
            )
            from mesh.control.client import follow_members_if_sealed
            follow_members_if_sealed(self._etcd_store, self._run_object)
            self._grants_part = S.Partition(str(self._run_object["run_id"]), "grants")
        self.manifest_path = Path(manifest_path)
        self.signed_manifest_path = Path(signed_manifest_path) if signed_manifest_path else None
        self.control_pubkey = bytes(control_pubkey) if control_pubkey else None
        self.val_dir = Path(val_dir) if val_dir else None
        self.cidx_cache_dir = Path(cidx_cache_dir) if cidx_cache_dir else (self.manifest_path.parent / "cidx_cache")
        self.cidx_cache_dir.mkdir(parents=True, exist_ok=True)
        self._cidx_disk = CidxDiskCache(self.cidx_cache_dir, max_bytes=cidx_max_bytes)
        self.max_cidx = max(16, int(max_cidx))
        self.max_blk_fds = max(16, int(max_blk_fds))
        try:
            soft_nofile, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        except (ValueError, OSError):
            soft_nofile = 0
        if soft_nofile > 0:
            # Reserve at least 256 FDs (or 25% of soft limit) for sockets, etcd, and temp files.
            fd_budget = max(32, soft_nofile - max(256, soft_nofile // 4))
            if self.max_cidx + self.max_blk_fds > fd_budget:
                half = max(16, fd_budget // 2)
                self.max_cidx = min(self.max_cidx, half)
                self.max_blk_fds = min(self.max_blk_fds, max(16, fd_budget - self.max_cidx))

        self._lock = threading.RLock()
        self._manifest_mtime_ns: int = -1
        self._manifest: dict[str, Any] = {}
        self._manifest_bytes: bytes = b""
        self._signed_manifest_bytes: bytes | None = None
        self._members: dict[str, _MemberMeta] = {}

        self._cidx_lock = threading.Lock()
        self._cidx_cache: OrderedDict[tuple[str, int], _RefCountedCidx] = OrderedDict()
        self._cidx_build_locks: dict[tuple[str, int], threading.Lock] = {}

        self._fd_lock = threading.Lock()
        self._fd_cache: OrderedDict[Path, _RefCountedFd] = OrderedDict()

        # Metrics
        self._metrics_lock = threading.Lock()
        self.blocks_served = 0
        self.bytes_served = 0
        self.tokens_served = 0
        self.cidx_hits = 0
        self.cidx_misses = 0
        self.cidx_builds = 0

        self.reload_manifest(force=True)

    def _resolve_gen_dir(self, member_name: str, gen_dir_rel: str) -> Path:
        p = self.canon_root / gen_dir_rel
        if (p / "index.json").is_file():
            return p
        p2 = self.canon_root / "blocks" / member_name
        if p2.exists() and (p2.resolve() / "index.json").is_file():
            return p2.resolve()
        raise FileNotFoundError(f"cannot locate canon_blocks:1 generation for {member_name!r} ({gen_dir_rel})")

    def reload_manifest(self, *, force: bool = False) -> bool:
        src = self.signed_manifest_path if (self.signed_manifest_path and self.signed_manifest_path.is_file()) else self.manifest_path
        st = src.stat()
        with self._lock:
            if not force and st.st_mtime_ns == self._manifest_mtime_ns:
                return False
            if self.signed_manifest_path and self.signed_manifest_path.is_file():
                signed_raw = self.signed_manifest_path.read_bytes()
                if self.control_pubkey is not None:
                    v = verify_canon_record("canon-manifest", signed_raw, self.control_pubkey)
                    manifest = json.loads(v.body["manifest_json"].decode("utf-8"))
                else:
                    env = cbor.decode(signed_raw)
                    body = cbor.decode(env["body"])
                    manifest = json.loads(body["manifest_json"].decode("utf-8"))
                verify_manifest(manifest)
                raw_json = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            else:
                signed_raw = None
                raw_json = self.manifest_path.read_bytes()
                manifest = json.loads(raw_json)
                verify_manifest(manifest)

            new_members: dict[str, _MemberMeta] = {}
            for row in manifest["members"]:
                name = str(row["member"])
                existing = self._members.get(name)
                if (
                    existing is not None
                    and existing.files_merkle_root.hex() == str(row["files_merkle_root"])
                    and existing.blocks_merkle_root.hex() == str(row.get("blocks_merkle_root") or "")
                ):
                    new_members[name] = existing
                    continue
                gdir = self._resolve_gen_dir(name, str(row["gen_dir"]))
                idx_raw = (gdir / "index.json").read_bytes()
                actual_sha = hashlib.sha256(idx_raw).hexdigest()
                if actual_sha != row["index_sha256"]:
                    raise ValueError(f"{name}: index.json sha256 mismatch against manifest")
                idx_meta = json.loads(idx_raw)
                new_members[name] = _MemberMeta(
                    name, gdir, idx_meta, row, cidx_cache_dir=self.cidx_cache_dir
                )

            self._manifest = manifest
            self._manifest_bytes = raw_json
            self._signed_manifest_bytes = signed_raw
            self._members = new_members
            self._manifest_mtime_ns = st.st_mtime_ns
            return True

    def get_manifest_bytes(self) -> tuple[bytes, int, str]:
        self.reload_manifest(force=False)
        with self._lock:
            return self._manifest_bytes, int(self._manifest["revision"]), str(self._manifest["manifest_sha256"])

    def get_signed_manifest_bytes(self) -> tuple[bytes | None, int, str]:
        self.reload_manifest(force=False)
        with self._lock:
            return self._signed_manifest_bytes, int(self._manifest["revision"]), str(self._manifest["manifest_sha256"])

    def _acquire_cidx(self, member: _MemberMeta, file_idx: int) -> _RefCountedCidx:
        key = (member.name, file_idx)
        with self._cidx_lock:
            entry = self._cidx_cache.get(key)
            if entry is not None:
                self._cidx_cache.move_to_end(key)
                entry.refs += 1
                cpath_hit = entry.mm.path
                with self._metrics_lock:
                    self.cidx_hits += 1
                hit = True
            else:
                hit = False
                block_lock = self._cidx_build_locks.setdefault(key, threading.Lock())
        if hit:
            self._cidx_disk.touch(cpath_hit)
            return entry

        with block_lock:
            with self._cidx_lock:
                entry = self._cidx_cache.get(key)
                if entry is not None:
                    self._cidx_cache.move_to_end(key)
                    entry.refs += 1
                    cpath_hit = entry.mm.path
                    with self._metrics_lock:
                        self.cidx_hits += 1
                    hit = True
            if hit:
                self._cidx_disk.touch(cpath_hit)
                return entry

            with self._metrics_lock:
                self.cidx_misses += 1
            fmeta = member.files[file_idx]
            s_sha = str(fmeta["sidecar_sha256"])
            cpath = cidx_path_for_file(self.cidx_cache_dir, member.name, s_sha)
            evicted_paths: list[Path] = []
            if read_cidx_file_root(cpath, expected_sidecar_sha256=s_sha) is None:
                with self._metrics_lock:
                    self.cidx_builds += 1
                build_cidx(member.gen_dir / str(fmeta["sidecar"]), cpath, expected_sidecar_sha256=s_sha)
                evicted_paths = self._cidx_disk.record_written(cpath, protect={cpath})
            else:
                self._cidx_disk.touch(cpath)
            mm = MmapCidx(cpath, expected_sidecar_sha256=s_sha)
            entry = _RefCountedCidx(mm)
            entry.refs = 1
            to_close: list[MmapCidx] = []
            evicted_set = set(evicted_paths)
            with self._cidx_lock:
                if evicted_set:
                    for ek in list(self._cidx_cache.keys()):
                        ent = self._cidx_cache[ek]
                        if ent.mm.path in evicted_set or ent.mm.is_unlinked():
                            self._cidx_cache.pop(ek)
                            ent.evicted = True
                            if ent.refs == 0:
                                to_close.append(ent.mm)
                else:
                    for ek in list(self._cidx_cache.keys()):
                        ent = self._cidx_cache[ek]
                        if ent.mm.is_unlinked():
                            self._cidx_cache.pop(ek)
                            ent.evicted = True
                            if ent.refs == 0:
                                to_close.append(ent.mm)
                self._cidx_cache[key] = entry
                while len(self._cidx_cache) > self.max_cidx:
                    _, old = self._cidx_cache.popitem(last=False)
                    old.evicted = True
                    if old.refs == 0:
                        to_close.append(old.mm)
            for old_mm in to_close:
                try:
                    old_mm.close()
                except Exception:
                    pass
            return entry

    def prune_unlinked_cidx(self) -> int:
        """Close and evict any cached ``MmapCidx`` whose backing file was unlinked on disk (N6)."""
        to_close: list[MmapCidx] = []
        pruned = 0
        with self._cidx_lock:
            for ek in list(self._cidx_cache.keys()):
                ent = self._cidx_cache[ek]
                if ent.mm.is_unlinked():
                    self._cidx_cache.pop(ek)
                    ent.evicted = True
                    pruned += 1
                    if ent.refs == 0:
                        to_close.append(ent.mm)
        for old_mm in to_close:
            try:
                old_mm.close()
            except Exception:
                pass
        return pruned

    def _release_cidx(self, entry: _RefCountedCidx) -> None:
        close_mm: MmapCidx | None = None
        with self._cidx_lock:
            entry.refs -= 1
            if entry.evicted and entry.refs == 0:
                close_mm = entry.mm
        if close_mm is not None:
            try:
                close_mm.close()
            except Exception:
                pass

    def _acquire_blk_fd(self, path: Path) -> _RefCountedFd:
        with self._fd_lock:
            entry = self._fd_cache.get(path)
            if entry is not None:
                self._fd_cache.move_to_end(path)
                entry.refs += 1
                return entry
        fd = os.open(path, os.O_RDONLY)
        with self._fd_lock:
            existing = self._fd_cache.get(path)
            if existing is not None:
                os.close(fd)
                self._fd_cache.move_to_end(path)
                existing.refs += 1
                return existing
            entry = _RefCountedFd(fd)
            entry.refs = 1
            self._fd_cache[path] = entry
            while len(self._fd_cache) > self.max_blk_fds:
                _, evicted = self._fd_cache.popitem(last=False)
                evicted.evicted = True
                if evicted.refs == 0:
                    try:
                        os.close(evicted.fd)
                    except OSError:
                        pass
            return entry

    def _release_blk_fd(self, entry: _RefCountedFd) -> None:
        close_fd: int | None = None
        with self._fd_lock:
            entry.refs -= 1
            if entry.evicted and entry.refs == 0:
                close_fd = entry.fd
        if close_fd is not None:
            try:
                os.close(close_fd)
            except OSError:
                pass

    def get_block_frame(self, member_name: str, block_idx: int) -> bytes:
        with self._lock:
            member = self._members.get(member_name)
        if member is None:
            raise KeyError(f"unknown member {member_name!r}")
        if member.blocks_file_tree is None:
            raise RuntimeError(
                f"member {member_name!r} has no pre-sealed Mode-1 blocks_merkle_root; "
                f"production block server requires offline Mode-1 sealing (no online keys)"
            )
        file_idx, local_blk = member.locate(block_idx)
        cidx_entry = self._acquire_cidx(member, file_idx)
        try:
            cidx = cidx_entry.mm
            byte_off, byte_len, ntok, blk_class, blk_sha, entries_wire, file_proof = cidx.get_block(local_blk)
            n_file_blocks = cidx.n_blocks
            file_root = cidx.file_root
        finally:
            self._release_cidx(cidx_entry)

        fmeta = member.files[file_idx]
        blk_path = member.gen_dir / str(fmeta["blocks"])
        fd_entry = self._acquire_blk_fd(blk_path)
        try:
            zstd_raw = os.pread(fd_entry.fd, byte_len, byte_off)
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd_entry.fd, byte_off, byte_len, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        finally:
            self._release_blk_fd(fd_entry)
        if len(zstd_raw) != byte_len:
            raise OSError(f"short pread on {blk_path} off={byte_off} want={byte_len} got={len(zstd_raw)}")

        proof_obj = {
            "v": 2,
            "mode": 1,
            "file_idx": file_idx,
            "local_blk": local_blk,
            "n_file_blocks": n_file_blocks,
            "file_root": file_root,
            "file_proof": file_proof,
            "member_proof": member.blocks_file_tree.proof(file_idx),
        }
        proof_bytes = cbor.encode(proof_obj)
        n_entries = len(entries_wire) // ENTRY_WIRE_V2_DTYPE.itemsize
        meta_hdr = BLOCK_META_V2_HEADER.pack(ntok, blk_sha, blk_class, n_entries)
        meta_len = len(meta_hdr) + len(entries_wire)
        frame_hdr = BLOCK_FRAME_V2_HEADER.pack(BLOCK_FRAME_MAGIC, 2, 0, meta_len, len(proof_bytes), len(zstd_raw))
        frame = frame_hdr + meta_hdr + entries_wire + proof_bytes + zstd_raw

        with self._metrics_lock:
            self.blocks_served += 1
            self.bytes_served += len(frame)
            self.tokens_served += ntok
        return frame

    def set_cursor_provider(self, fn: Callable[[], dict[str, list[int]]]) -> None:
        self._cursor_provider = fn

    def get_hot_cursors(self) -> dict[str, list[int]]:
        """Return live ``{member: [epoch, perm_pos]}`` cursors for remote replicas (cached 2s)."""
        if self._cursor_provider is not None:
            raw = self._cursor_provider()
            return {str(k): [int(v[0]), int(v[1])] for k, v in raw.items()}
        now = time.monotonic()
        with self._cursor_cache_lock:
            ts, cached = self._cursor_cache
            if cached and (now - ts) < 2.0:
                return dict(cached)
        if self._etcd_store is None or self._grants_part is None:
            return {}
        try:
            from mesh.data.canon_authority_state import CANON_SCHED_KEY, CANON_SCHED_CHUNK_PREFIX, decode_canon_sched_rows
            row, rev = self._etcd_store.get(self._grants_part.key(CANON_SCHED_KEY))
            if row is None:
                return {}
            def _load_chunk(idx: int) -> bytes:
                crow, _ = self._etcd_store.get(self._grants_part.key(f"{CANON_SCHED_CHUNK_PREFIX}{idx}"), revision=rev)
                if crow is None:
                    raise RuntimeError("missing sched chunk")
                return crow.value
            sched, _ = decode_canon_sched_rows(row.value, _load_chunk)
            out = {
                str(m): [int(st.get("epoch", 0)), int(st.get("perm_pos", 0))]
                for m, st in (sched.get("members") or {}).items()
            }
            with self._cursor_cache_lock:
                self._cursor_cache = (time.monotonic(), dict(out))
            return out
        except Exception:
            return {}

    def get_blocks_batch(self, member_name: str, block_indices: Sequence[int], *, cache_only: bool = False) -> bytes:
        _ = cache_only
        if not block_indices or len(block_indices) > _MAX_BATCH_BLOCKS:
            raise ValueError(f"batch size must be in 1..{_MAX_BATCH_BLOCKS}")
        return b"".join(self.get_block_frame(member_name, int(b)) for b in block_indices)

    def resolve_val_path(self, filename: str) -> Path | None:
        if self.val_dir is None:
            return None
        if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
            return None
        p = (self.val_dir / filename).resolve()
        try:
            p.relative_to(self.val_dir.resolve())
        except ValueError:
            return None
        return p if p.is_file() else None

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            rev = int(self._manifest.get("revision", 0))
            msha = str(self._manifest.get("manifest_sha256", ""))
            n_members = len(self._members)
            stage_tok = int(self._manifest.get("stage_tokens", 0))
            signed = self._signed_manifest_bytes is not None
            mode1 = all(bool(m.blocks_merkle_root) for m in self._members.values())
        with self._cidx_lock:
            cidx_open = len(self._cidx_cache)
        with self._fd_lock:
            fds_open = len(self._fd_cache)
        disk_stats = self._cidx_disk.stats()
        with self._metrics_lock:
            return {
                "role": "origin_replica" if self._origin_replica else "origin",
                "revision": rev,
                "manifest_sha256": msha,
                "signed": signed,
                "mode1_sealed": mode1,
                "active_members": n_members,
                "stage_tokens": stage_tok,
                "blocks_served": self.blocks_served,
                "tokens_served": self.tokens_served,
                "bytes_served": self.bytes_served,
                "cidx_open": cidx_open,
                "cidx_hits": self.cidx_hits,
                "cidx_misses": self.cidx_misses,
                "cidx_builds": self.cidx_builds,
                "open_blk_fds": fds_open,
                **disk_stats,
            }

    def close(self) -> None:
        with self._cidx_lock:
            for entry in self._cidx_cache.values():
                entry.evicted = True
                if entry.refs == 0:
                    entry.mm.close()
            self._cidx_cache.clear()
        with self._fd_lock:
            for entry in self._fd_cache.values():
                entry.evicted = True
                if entry.refs == 0:
                    try:
                        os.close(entry.fd)
                    except OSError:
                        pass
            self._fd_cache.clear()


# ---------------------------------------------------------------------------
# Replica / Relay Cache Tier (P0-4)
# ---------------------------------------------------------------------------

class CanonUpstreamHttpError(RuntimeError):
    """Non-200 HTTP response from upstream origin when proxied by CanonReplicaStore."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)


class CanonReplicaVerifyError(CanonUpstreamHttpError):
    """Block/manifest cryptographic verification failure on a replica (never cached/served)."""

    def __init__(self, message: str) -> None:
        super().__init__(502, message)


def make_upstream_auth_lookup(
    upstream_url: str | Sequence[str],
    *,
    auth_signer: Callable[[str, str], dict[str, str]] | None = None,
    upstream_tls_sha256: bytes | None = None,
    upstream_tls_ca: str | Path | None = None,
    timeout_s: float = 15.0,
) -> Callable[[str, int], bytes | None]:
    """Create a thread-safe ``(pid, inc) -> pubkey_bytes | None`` lookup against an origin's ``/v1/auth/member/``."""
    urls = (
        [u.strip().rstrip("/") for u in upstream_url.split(",") if u.strip()]
        if isinstance(upstream_url, str)
        else [str(u).strip().rstrip("/") for u in upstream_url if str(u).strip()]
    )
    if not urls:
        raise ValueError("make_upstream_auth_lookup requires at least one upstream URL")
    parsed = [urllib.parse.urlsplit(u) for u in urls]
    sign_lock = threading.Lock()
    pin = bytes(upstream_tls_sha256) if upstream_tls_sha256 else None
    ca_path_explicit = str(upstream_tls_ca).strip() if upstream_tls_ca else ""

    def _lookup(pid: str, inc: int) -> bytes | None:
        path = f"/v1/auth/member/{urllib.parse.quote(str(pid))}/{int(inc)}"
        last_exc: Exception | None = None
        last_status: int | None = None
        for p in parsed:
            scheme = p.scheme or "http"
            host = p.hostname or "127.0.0.1"
            port = p.port or (443 if scheme == "https" else 80)
            headers = {"Connection": "close"}
            if auth_signer is not None:
                with sign_lock:
                    headers.update(auth_signer("GET", path))
            conn: http.client.HTTPConnection | None = None
            try:
                if scheme == "https":
                    ca_file = (ca_path_explicit or os.environ.get("MESH_CANON_TLS_CA") or "").strip()
                    using_run_ca = False
                    if ca_file and Path(ca_file).is_file():
                        from mesh.runtime.backbone.tls import cert_der_sha256
                        ca_pem = Path(ca_file).read_bytes()
                        if pin is not None and cert_der_sha256(ca_pem) != pin:
                            raise ssl.SSLError("upstream auth Run CA digest mismatch")
                        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=ca_file)
                        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                        ctx.verify_mode = ssl.CERT_REQUIRED
                        ctx.check_hostname = True
                        using_run_ca = True
                    else:
                        ctx = ssl.create_default_context()
                        if pin is not None:
                            ctx.check_hostname = False
                            ctx.verify_mode = ssl.CERT_NONE
                    conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=_pq_kex.apply_to_context(ctx))
                    if pin is not None and not using_run_ca:
                        conn.connect()
                        if conn.sock is not None:
                            der = conn.sock.getpeercert(binary_form=True)
                            if not der or hashlib.sha256(der).digest() != pin:
                                raise ssl.SSLError("upstream auth TLS certificate digest mismatch")
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                status = int(resp.status)
                if status == 200:
                    doc = json.loads(body.decode("utf-8"))
                    pub = bytes.fromhex(str(doc["pubkey_hex"]))
                    if len(pub) == 32:
                        return pub
                    raise DynError(D.RETRY_UNAVAILABLE, "invalid upstream pubkey length")
                if status == 404:
                    return None
                last_status = status
            except DynError:
                raise
            except Exception as exc:
                last_exc = exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        if last_status is not None:
            raise DynError(D.RETRY_UNAVAILABLE, f"upstream auth lookup returned HTTP {last_status}")
        raise DynError(D.RETRY_UNAVAILABLE, f"upstream auth lookup failed: {last_exc}")

    return _lookup


class CanonReplicaStore:
    """Bounded local NVMe verified cache & relay tier proxying one or more upstream servers.

    - Verifies every block frame against the sealed manifest's Mode-1 Merkle roots before
      caching or serving (when ``control_pubkey`` + ``run_object`` are provided and
      ``MESH_CANON_REPLICA_VERIFY=1``; default ON).
    - Supports bounded, resumable hot-window background fill driven by the deterministic
      ``seam_safe_epoch_block`` schedule permutation so the origin is needed only to fill
      replicas and replicas continue serving across origin outages.
    - Keeps persistent per-thread TLS keep-alive connections to upstream with failover,
      authenticating via its own fleet Ed25519 key + pinned TLS cert digest.
    - Coalesces concurrent requests for the same path (single-flight).
    """

    def __init__(
        self,
        upstream_url: str | Sequence[str],
        cache_dir: str | Path,
        *,
        max_cache_bytes: int = 8 * 1024 * 1024 * 1024,
        auth_signer: Callable[[str, str], dict[str, str]] | None = None,
        upstream_tls_sha256: bytes | None = None,
        timeout_s: float = 30.0,
        control_pubkey: bytes | None = None,
        run_object: Mapping[str, Any] | None = None,
        signed_manifest_path: str | Path | None = None,
        hot_window_blocks: int = 0,
        fill_batch_blocks: int = 8,
        fill_rate_bps: int = 10 * 1024 * 1024,
        fill_poll_s: float = 2.0,
        etcd_endpoints: Sequence[str] | None = None,
        etcd_cluster_id: str | None = None,
        replica_index: int = 0,
        replica_count: int = 1,
        peer_urls: Sequence[str] | str | None = None,
        require_verify: bool = False,
        upstream_tls_ca: str | Path | None = None,
    ) -> None:
        if isinstance(upstream_url, str):
            urls = [u.strip().rstrip("/") for u in upstream_url.split(",") if u.strip()]
        else:
            urls = [str(u).strip().rstrip("/") for u in upstream_url if str(u).strip()]
        if not urls:
            raise ValueError("at least one upstream URL is required for CanonReplicaStore")
        from mesh.runtime.backbone.tls import enforce_canon_tls_urls
        enforce_canon_tls_urls(urls)
        self.upstream_urls: list[str] = urls
        self.upstream_url: str = urls[0]
        self._parsed_upstreams = [urllib.parse.urlsplit(u) for u in self.upstream_urls]
        self._up_tls = threading.local()
        self.cache_dir = Path(cache_dir)
        (self.cache_dir / "blocks").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "val").mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = max(16 << 20, int(max_cache_bytes))
        self._auth_signer = auth_signer
        self._auth_sign_lock = threading.Lock()
        self._upstream_tls_sha256 = bytes(upstream_tls_sha256) if upstream_tls_sha256 else None
        self._upstream_tls_ca = str(upstream_tls_ca).strip() if upstream_tls_ca else ""
        self._timeout_s = float(timeout_s)

        self._control_pubkey = bytes(control_pubkey) if control_pubkey else None
        self._run_object = dict(run_object) if run_object is not None else None
        self._signed_manifest_path = Path(signed_manifest_path) if signed_manifest_path else None
        must_verify = bool(
            require_verify
            or int(hot_window_blocks or 0) > 0
            or self._run_object is not None
            or self._signed_manifest_path is not None
        )
        if must_verify and _replica_verify_enabled():
            if self._control_pubkey is None or self._run_object is None:
                raise ValueError(
                    "REFUSED_REPLICA_UNVERIFIED: CanonReplicaStore requires both control_pubkey and run_object "
                    "for cryptographic block verification (refusing to fail open)"
                )
        self._verify_enabled = _replica_verify_enabled() and self._control_pubkey is not None and self._run_object is not None
        self._manifest_lock = threading.RLock()
        self._manifest: dict[str, Any] | None = None
        self._manifest_bytes: bytes | None = None
        self._signed_manifest_bytes: bytes | None = None
        self._members_by_name: dict[str, dict[str, Any]] = {}

        # Hot-window bounded resumable cooperative fill configuration
        self.hot_window_blocks = max(0, int(hot_window_blocks))
        self.fill_batch_blocks = max(1, min(_MAX_BATCH_BLOCKS, int(fill_batch_blocks)))
        self.fill_rate_bps = max(0, int(fill_rate_bps))
        self.fill_poll_s = max(0.1, float(fill_poll_s))
        self.replica_count = max(1, int(replica_count))
        self.replica_index = int(replica_index) % self.replica_count
        self._peer_urls: list[str] = []
        if peer_urls:
            self.set_peer_urls(peer_urls)
        self._hot_state_path = self.cache_dir / "hot_window_state.json"
        self._fill_stop = threading.Event()
        self._fill_thread: threading.Thread | None = None
        self._fill_lock = threading.Lock()
        self._member_cursor_floor: dict[str, tuple[int, int]] = {}  # member -> (epoch, rank)
        self._etcd_store = None
        self._grants_part = None
        if etcd_endpoints and self._run_object is not None:
            from mesh.control.client import EtcdControlStore
            cid_int = (
                int(etcd_cluster_id, 16)
                if isinstance(etcd_cluster_id, str)
                else etcd_cluster_id
            )
            self._etcd_store = EtcdControlStore(
                list(etcd_endpoints),
                timeout=2.0,
                expected_cluster_id=cid_int,
            )
            from mesh.control.client import follow_members_if_sealed
            follow_members_if_sealed(self._etcd_store, self._run_object)
            self._grants_part = S.Partition(str(self._run_object["run_id"]), "grants")

        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self._lru: OrderedDict[Path, int] = OrderedDict()
        self._total_bytes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.upstream_fetches = 0
        self.bytes_served = 0
        self.blocks_verified = 0
        self.verify_failures = 0
        self.hot_window_filled = 0
        self.hot_window_peer_filled = 0
        self.hot_window_evicted = 0
        self.hot_window_skipped_cached = 0

        # Scan existing cached block files into LRU on startup
        for p in sorted((self.cache_dir / "blocks").rglob("*.cnbk"), key=lambda x: x.stat().st_mtime):
            try:
                sz = p.stat().st_size
                self._lru[p] = sz
                self._total_bytes += sz
            except OSError:
                pass

        # Load verified manifest from local file or cache if available
        self._load_local_manifest()
        self._load_hot_state()

    def _load_local_manifest(self) -> None:
        candidates: list[Path] = []
        if self._signed_manifest_path is not None and self._signed_manifest_path.is_file():
            candidates.append(self._signed_manifest_path)
        cached_signed = self.cache_dir / "manifest.cbor"
        if cached_signed.is_file():
            candidates.append(cached_signed)
        for cand in candidates:
            try:
                raw = cand.read_bytes()
                self._install_signed_manifest(raw, persist=(cand != cached_signed))
                return
            except Exception as exc:
                log.warning("CANON_REPLICA_MANIFEST_LOAD_SKIP path=%s err=%s", cand, exc)

    def _install_signed_manifest(self, raw: bytes, *, persist: bool = True) -> dict[str, Any]:
        if self._control_pubkey is not None and self._run_object is not None:
            manifest, _ver = verify_canon_manifest(
                raw,
                control_pubkey=self._control_pubkey,
                run_object=self._run_object,
                require_initial_pin=False,
            )
        else:
            env = cbor.decode(raw)
            body = cbor.decode(env["body"])
            manifest = json.loads(body["manifest_json"].decode("utf-8"))
            verify_manifest(manifest)
        raw_json = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with self._manifest_lock:
            if self._manifest is not None and int(manifest["revision"]) < int(self._manifest["revision"]):
                return self._manifest
            self._manifest = manifest
            self._manifest_bytes = raw_json
            self._signed_manifest_bytes = bytes(raw)
            self._members_by_name = {str(m["member"]): dict(m) for m in manifest["members"]}
        if persist:
            cpath = self.cache_dir / "manifest.cbor"
            tmp = cpath.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(raw)
            tmp.replace(cpath)
            jpath = self.cache_dir / "manifest.json"
            tmpj = jpath.with_suffix(f".{os.getpid()}.tmp")
            tmpj.write_bytes(raw_json)
            tmpj.replace(jpath)
        return manifest

    def _ensure_manifest(self) -> dict[str, Any] | None:
        with self._manifest_lock:
            if self._manifest is not None:
                return self._manifest
        if self._control_pubkey is None or self._run_object is None:
            return None
        try:
            status, _hdrs, body = self._fetch_upstream("/v1/manifest.cbor")
            if status == 200 and body:
                return self._install_signed_manifest(body, persist=True)
        except Exception as exc:
            log.warning("CANON_REPLICA_MANIFEST_FETCH_FAILED err=%s", exc)
        return None

    def _verify_block_frame(self, member_name: str, block_idx: int, raw_frame: bytes) -> None:
        if not self._verify_enabled:
            return
        manifest = self._ensure_manifest()
        if manifest is None:
            with self._lock:
                self.verify_failures += 1
            raise CanonReplicaVerifyError(
                f"replica cannot verify {member_name}[{block_idx}]: verified manifest unavailable"
            )
        with self._manifest_lock:
            m_row = self._members_by_name.get(member_name)
        if m_row is None:
            # Manifest may have upgraded to a newer revision on origin; refresh once.
            try:
                status, _hdrs, body = self._fetch_upstream("/v1/manifest.cbor")
                if status == 200 and body:
                    self._install_signed_manifest(body, persist=True)
            except Exception:
                pass
            with self._manifest_lock:
                m_row = self._members_by_name.get(member_name)
        if m_row is None:
            with self._lock:
                self.verify_failures += 1
            raise CanonReplicaVerifyError(f"replica unknown member {member_name!r} in sealed manifest")
        try:
            blk_ntok, blk_sha256, blk_class, _entries, entries_wire, zstd_view, proof_obj, end = parse_block_frame(raw_frame, 0)
            if end != len(raw_frame):
                raise ValueError(f"trailing bytes in CNBK frame ({len(raw_frame) - end})")
            raw_tokens = zstd_decompress(bytes(zstd_view), expected_size=blk_ntok * 4)
            verify_block_commitment(
                member_row=m_row,
                block_idx=int(block_idx),
                blk_ntok=blk_ntok,
                blk_sha256=blk_sha256,
                blk_class=blk_class,
                entries_wire=entries_wire,
                raw_tokens=raw_tokens,
                proof_obj=proof_obj,
                control_pubkey=self._control_pubkey,
                run_object=self._run_object,
            )
        except Exception as exc:
            with self._lock:
                self.verify_failures += 1
            log.error(
                "CANON_REPLICA_BLOCK_VERIFY_FAILED member=%s block_idx=%d err=%s",
                member_name,
                int(block_idx),
                exc,
            )
            raise CanonReplicaVerifyError(
                f"replica block verification failed for {member_name}[{block_idx}]: {exc}"
            ) from exc
        with self._lock:
            self.blocks_verified += 1

    def _get_up_conn(self, idx: int) -> http.client.HTTPConnection:
        conns: dict[int, http.client.HTTPConnection] = getattr(self._up_tls, "conns", None)
        if conns is None:
            conns = {}
            self._up_tls.conns = conns
        conn = conns.get(idx)
        if conn is None:
            p = self._parsed_upstreams[idx]
            scheme = p.scheme or "http"
            host = p.hostname or "127.0.0.1"
            port = p.port or (443 if scheme == "https" else 80)
            using_run_ca = False
            if scheme == "https":
                ca_file = (self._upstream_tls_ca or os.environ.get("MESH_CANON_TLS_CA") or "").strip()
                if ca_file and Path(ca_file).is_file():
                    from mesh.runtime.backbone.tls import cert_der_sha256
                    ca_pem = Path(ca_file).read_bytes()
                    if self._upstream_tls_sha256 is not None and cert_der_sha256(ca_pem) != self._upstream_tls_sha256:
                        raise ssl.SSLError("upstream Run CA digest mismatch")
                    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=ca_file)
                    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                    ctx.verify_mode = ssl.CERT_REQUIRED
                    ctx.check_hostname = True
                    using_run_ca = True
                else:
                    ctx = ssl.create_default_context()
                    if self._upstream_tls_sha256 is not None:
                        ctx.check_hostname = False
                        ctx.verify_mode = ssl.CERT_NONE
                conn = http.client.HTTPSConnection(host, port, timeout=self._timeout_s, context=_pq_kex.apply_to_context(ctx))
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self._timeout_s)
            conn._using_run_ca = using_run_ca
            conns[idx] = conn
        return conn

    def _drop_up_conn(self, idx: int) -> None:
        conns = getattr(self._up_tls, "conns", None)
        if conns and idx in conns:
            try:
                conns[idx].close()
            except Exception:
                pass
            conns.pop(idx, None)

    def _fetch_upstream(self, path: str) -> tuple[int, dict[str, str], bytes]:
        last_exc: Exception | None = None
        last_resp: tuple[int, dict[str, str], bytes] | None = None
        for idx in range(len(self.upstream_urls)):
            p = self._parsed_upstreams[idx]
            scheme = p.scheme or "http"
            for attempt in range(2):
                conn = self._get_up_conn(idx)
                headers = {"Connection": "keep-alive"}
                if self._auth_signer is not None:
                    with self._auth_sign_lock:
                        headers.update(self._auth_signer("GET", path))
                try:
                    if scheme == "https" and self._upstream_tls_sha256 is not None and not getattr(conn, "_using_run_ca", False):
                        if conn.sock is None:
                            conn.connect()
                        if conn.sock is not None:
                            der = conn.sock.getpeercert(binary_form=True)
                            if not der or hashlib.sha256(der).digest() != self._upstream_tls_sha256:
                                raise ssl.SSLError("upstream TLS certificate digest mismatch")
                    conn.request("GET", path, headers=headers)
                    resp = conn.getresponse()
                    body = resp.read()
                    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                    with self._lock:
                        self.upstream_fetches += 1
                    status = int(resp.status)
                    _said_hooks.canon_note(self, "upstream", status < 500, f"HTTP {status}")
                    if status == 200 or status == 404:
                        return status, resp_headers, body
                    last_resp = (status, resp_headers, body)
                    if status >= 500:
                        self._drop_up_conn(idx)
                        if attempt == 0:
                            continue
                    break
                except Exception as exc:
                    self._drop_up_conn(idx)
                    last_exc = exc
                    _said_hooks.canon_note(self, "upstream", False, exc)
                    log.warning(
                        "CANON_REPLICA_UPSTREAM_ERROR url=%s path=%s attempt=%d err=%s",
                        self.upstream_urls[idx], path, attempt + 1, exc,
                    )
                    if attempt == 0:
                        continue
                    break
        if last_resp is not None:
            return last_resp
        raise last_exc if last_exc is not None else OSError(f"all upstreams failed for {path}")

    def _record_cache_write(self, path: Path, size: int) -> None:
        with self._lock:
            old = self._lru.pop(path, 0)
            self._total_bytes += size - old
            self._lru[path] = size
            while self._total_bytes > self.max_cache_bytes and len(self._lru) > 1:
                ev_p, ev_sz = self._lru.popitem(last=False)
                self._total_bytes -= ev_sz
                try:
                    ev_p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _write_cache_atomic(self, cache_path: Path, body: bytes, *, track_lru: bool = True) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        with tmp.open("wb") as fh:
            fh.write(body)
            fh.flush()
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        tmp.replace(cache_path)
        if track_lru:
            self._record_cache_write(cache_path, len(body))

    def _read_and_evict_page_cache(self, path: Path) -> bytes:
        with path.open("rb") as fh:
            data = fh.read()
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        return data

    def _get_or_fetch_file(
        self,
        cache_path: Path,
        upstream_path: str,
        *,
        track_lru: bool = True,
        validator: Callable[[bytes], None] | None = None,
    ) -> bytes:
        if cache_path.is_file():
            data = self._read_and_evict_page_cache(cache_path)
            if validator is not None:
                try:
                    validator(data)
                except Exception:
                    # Cached file corrupted on local disk: evict and re-fetch from upstream.
                    try:
                        cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    with self._lock:
                        ev_sz = self._lru.pop(cache_path, 0)
                        self._total_bytes = max(0, self._total_bytes - ev_sz)
                    data = b""
            if data:
                with self._lock:
                    self.cache_hits += 1
                    self.bytes_served += len(data)
                    if track_lru and cache_path in self._lru:
                        self._lru.move_to_end(cache_path)
                return data

        # Single-flight coalescing per upstream_path
        while True:
            with self._lock:
                ev = self._inflight.get(upstream_path)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[upstream_path] = ev
                    leader = True
                else:
                    leader = False
            if not leader:
                ev.wait(timeout=self._timeout_s)
                if cache_path.is_file():
                    data = self._read_and_evict_page_cache(cache_path)
                    if validator is not None:
                        validator(data)
                    with self._lock:
                        self.cache_hits += 1
                        self.bytes_served += len(data)
                    return data
                continue
            try:
                with self._lock:
                    self.cache_misses += 1
                status, _hdrs, body = self._fetch_upstream(upstream_path)
                if status != 200:
                    raise CanonUpstreamHttpError(status, f"upstream {upstream_path} returned HTTP {status}")
                if validator is not None:
                    validator(body)
                self._write_cache_atomic(cache_path, body, track_lru=track_lru)
                with self._lock:
                    self.bytes_served += len(body)
                return body
            finally:
                with self._lock:
                    self._inflight.pop(upstream_path, None)
                    ev.set()

    # --- Bounded, resumable hot-window background fill ---

    def _load_hot_state(self) -> None:
        if not self._hot_state_path.is_file():
            return
        try:
            doc = json.loads(self._hot_state_path.read_text(encoding="utf-8"))
            members = doc.get("members") or {}
            for m, st in members.items():
                self._member_cursor_floor[str(m)] = (int(st.get("epoch", 0)), int(st.get("floor_rank", 0)))
        except Exception:
            pass

    def _save_hot_state(self, member_progress: Mapping[str, Mapping[str, int]], manifest_rev: int) -> None:
        payload = {
            "v": 1,
            "manifest_revision": int(manifest_rev),
            "hot_window_blocks": int(self.hot_window_blocks),
            "updated_ts": time.time(),
            "members": {str(k): dict(v) for k, v in sorted(member_progress.items())},
        }
        tmp = self._hot_state_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self._hot_state_path)

    def set_peer_urls(self, peer_urls: Sequence[str] | str) -> None:
        if isinstance(peer_urls, str):
            urls = [u.strip().rstrip("/") for u in peer_urls.split(",") if u.strip()]
        else:
            urls = [str(u).strip().rstrip("/") for u in peer_urls if str(u).strip()]
        self._peer_urls = urls

    def _fetch_single_url(self, base_url: str, path: str) -> tuple[int, dict[str, str], bytes]:
        p = urllib.parse.urlsplit(base_url)
        scheme = p.scheme or "http"
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if scheme == "https" else 80)
        headers = {"Connection": "close"}
        if self._auth_signer is not None:
            with self._auth_sign_lock:
                headers.update(self._auth_signer("GET", path))
        conn: http.client.HTTPConnection | None = None
        try:
            if scheme == "https":
                ctx = ssl.create_default_context()
                if self._upstream_tls_sha256 is not None:
                    ctx.check_hostname = False
                    ctx.verify_mode = ssl.CERT_NONE
                conn = http.client.HTTPSConnection(host, port, timeout=self._timeout_s, context=_pq_kex.apply_to_context(ctx))
                if self._upstream_tls_sha256 is not None:
                    conn.connect()
                    if conn.sock is not None:
                        der = conn.sock.getpeercert(binary_form=True)
                        if not der or hashlib.sha256(der).digest() != self._upstream_tls_sha256:
                            raise ssl.SSLError("peer TLS certificate digest mismatch")
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self._timeout_s)
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return int(resp.status), resp_headers, body
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _poll_etcd_cursors(self) -> dict[str, tuple[int, int]]:
        if self._etcd_store is not None and self._grants_part is not None:
            try:
                from mesh.data.canon_authority_state import CANON_SCHED_KEY, CANON_SCHED_CHUNK_PREFIX, decode_canon_sched_rows
                row, rev = self._etcd_store.get(self._grants_part.key(CANON_SCHED_KEY))
                if row is not None:
                    def _load_chunk(idx: int) -> bytes:
                        crow, _ = self._etcd_store.get(self._grants_part.key(f"{CANON_SCHED_CHUNK_PREFIX}{idx}"), revision=rev)
                        if crow is None:
                            raise RuntimeError("missing sched chunk")
                        return crow.value
                    sched, _ = decode_canon_sched_rows(row.value, _load_chunk)
                    out: dict[str, tuple[int, int]] = {}
                    for m, st in (sched.get("members") or {}).items():
                        out[str(m)] = (int(st.get("epoch", 0)), int(st.get("perm_pos", 0)))
                    if out:
                        return out
            except Exception:
                pass
        # Remote replicas without direct etcd access poll the origin's authenticated /v1/hot-cursors endpoint.
        try:
            status, _hdrs, body = self._fetch_upstream("/v1/hot-cursors")
            if status == 200 and body:
                doc = json.loads(body.decode("utf-8"))
                cursors = doc.get("cursors") or {}
                return {str(m): (int(pos[0]), int(pos[1])) for m, pos in cursors.items() if len(pos) >= 2}
        except Exception:
            pass
        return {}

    def _evict_behind_cursor(self, active_paths: set[Path], *, target_ratio: float = 0.75) -> int:
        """Evict cached blocks outside the active hot window so the moving window never stalls at 90%."""
        evicted = 0
        target_bytes = int(self.max_cache_bytes * target_ratio)
        with self._lock:
            if self._total_bytes <= target_bytes:
                return 0
            stale = [p for p in list(self._lru.keys()) if p not in active_paths]
            for p in stale:
                if self._total_bytes <= target_bytes:
                    break
                sz = self._lru.pop(p, 0)
                self._total_bytes = max(0, self._total_bytes - sz)
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                evicted += 1
        return evicted

    def fill_hot_window_once(self, *, max_blocks: int | None = None) -> dict[str, int]:
        """Fill up to ``hot_window_blocks`` per active member ahead of the schedule cursor.

        - Cooperative single-origin fill: when ``replica_count > 1``, each replica fetches ONLY
          its assigned rank stripes (``(rank // fill_batch_blocks) % replica_count == replica_index``)
          from the origin, and fetches non-owned stripes from peer replicas with ``?cache_only=1``
          so the origin serves each block ONCE fleet-wide instead of R times.
        - Moving-window eviction: evicts cached blocks behind the advancing cursor before checking
          cache capacity so fill continues indefinitely without stalling at 90%.
        - Verified: every fetched frame (origin or peer) is verified against the sealed manifest's
          Mode-1 Merkle roots before caching.
        """
        if self.hot_window_blocks <= 0:
            return {"filled": 0, "peer_filled": 0, "evicted": 0, "skipped_cached": 0, "errors": 0}
        with self._fill_lock:
            manifest = self._ensure_manifest()
            if manifest is None:
                return {"filled": 0, "peer_filled": 0, "evicted": 0, "skipped_cached": 0, "errors": 1}
            run_genesis_id = str(
                (self._run_object or {}).get("run_genesis_id")
                or manifest.get("run_genesis_id")
                or ""
            )
            if not run_genesis_id:
                return {"filled": 0, "peer_filled": 0, "evicted": 0, "skipped_cached": 0, "errors": 1}
            etcd_cursors = self._poll_etcd_cursors()
            for m, pos in etcd_cursors.items():
                prev = self._member_cursor_floor.get(m, (0, 0))
                if pos > prev:
                    self._member_cursor_floor[m] = pos

            # Build active hot-window path set across all members first so stale blocks behind
            # the advancing cursor can be evicted before fetching new blocks.
            active_paths: set[Path] = set()
            member_plans: list[tuple[str, int, int, int, list[tuple[int, int]]]] = []
            skipped_cached = 0
            for row in manifest["members"]:
                mname = str(row["member"])
                tb = int(row["train_blocks"])
                if tb <= 0:
                    continue
                floor_ep, floor_rk = self._member_cursor_floor.get(mname, (0, 0))
                target = min(self.hot_window_blocks, tb)
                to_fetch: list[tuple[int, int]] = []  # (rank, block_idx)
                cur_ep, cur_rk = floor_ep, floor_rk
                for _ in range(target):
                    bidx = seam_safe_epoch_block(run_genesis_id, mname, tb, cur_ep, cur_rk)
                    cpath = self.cache_dir / "blocks" / mname / f"{bidx}.cnbk"
                    active_paths.add(cpath)
                    if cpath.is_file():
                        skipped_cached += 1
                    else:
                        to_fetch.append((cur_rk, bidx))
                    cur_rk += 1
                    if cur_rk >= tb:
                        cur_ep += 1
                        cur_rk = 0
                member_plans.append((mname, floor_ep, floor_rk, target, to_fetch))

            evicted = self._evict_behind_cursor(active_paths, target_ratio=0.75)

            filled = 0
            peer_filled = 0
            errors = 0
            bytes_this_round = 0
            t_round = time.monotonic()
            budget_blocks = int(max_blocks) if max_blocks is not None else None
            member_progress: dict[str, dict[str, int]] = {}
            peers_snapshot = list(self._peer_urls)

            for mname, floor_ep, floor_rk, target, to_fetch in member_plans:
                if self._fill_stop.is_set():
                    break
                # Group to_fetch by stripe bucket so owned chunks fetch from origin and non-owned
                # chunks fetch from their owning peer replica via ?cache_only=1.
                buckets: dict[int, list[int]] = {}
                for rk, bidx in to_fetch:
                    bucket_id = rk // self.fill_batch_blocks
                    buckets.setdefault(bucket_id, []).append(bidx)

                fetched_m = 0
                for bucket_id in sorted(buckets.keys()):
                    if self._fill_stop.is_set():
                        break
                    if budget_blocks is not None and filled >= budget_blocks:
                        break
                    with self._lock:
                        over_cap = self._total_bytes >= int(self.max_cache_bytes * 0.90)
                    if over_cap:
                        ev_more = self._evict_behind_cursor(active_paths, target_ratio=0.75)
                        evicted += ev_more
                        with self._lock:
                            if self._total_bytes >= int(self.max_cache_bytes * 0.90):
                                break

                    chunk = buckets[bucket_id]
                    if budget_blocks is not None:
                        chunk = chunk[: max(0, budget_blocks - filled)]
                    if not chunk:
                        break

                    owner_idx = bucket_id % self.replica_count
                    ids_q = ",".join(str(b) for b in chunk)
                    from_peer = False
                    try:
                        if self.replica_count == 1 or owner_idx == self.replica_index:
                            status, _hdrs, batch_raw = self._fetch_upstream(
                                f"/v1/blocks/{urllib.parse.quote(mname)}?ids={ids_q}"
                            )
                        elif peers_snapshot:
                            peer_path = f"/v1/blocks/{urllib.parse.quote(mname)}?ids={ids_q}&cache_only=1"
                            # Try stripe-owner peer first, then any other peer; if all peers are
                            # unreachable (e.g. a peer replica was killed), fall back to origin so
                            # surviving replicas never suffer a permanent 1/R hot-window hole.
                            owner_peer = peers_snapshot[owner_idx % len(peers_snapshot)]
                            ordered_peers = [owner_peer] + [pu for pu in peers_snapshot if pu != owner_peer]
                            status = 0
                            batch_raw = b""
                            owner_peer_reachable = False
                            for pu in ordered_peers:
                                try:
                                    st_p, _hdrs_p, raw_p = self._fetch_single_url(pu, peer_path)
                                    if pu == owner_peer:
                                        owner_peer_reachable = True
                                    if st_p == 200:
                                        status, batch_raw = st_p, raw_p
                                        from_peer = True
                                        break
                                    if st_p == 404:
                                        status = 404
                                except Exception:
                                    continue
                            if from_peer:
                                pass
                            elif status == 404 and owner_peer_reachable:
                                # Live owner peer has not yet cached this stripe; wait for next poll pass (zero origin amp).
                                continue
                            else:
                                # Owner peer is dead/unreachable and no peer has it -> fall back cleanly to origin!
                                status, _hdrs, batch_raw = self._fetch_upstream(
                                    f"/v1/blocks/{urllib.parse.quote(mname)}?ids={ids_q}"
                                )
                        else:
                            # Multi-replica configured without peer URLs: only fill owned stripes from origin.
                            continue

                        if status != 200:
                            errors += 1
                            continue
                        pos_off = 0
                        for bidx in chunk:
                            _ntok, _sha, _cls, _ents, _ewire, _zv, _pr, end = parse_block_frame(batch_raw, pos_off)
                            frame = batch_raw[pos_off:end]
                            pos_off = end
                            self._verify_block_frame(mname, bidx, frame)
                            cpath = self.cache_dir / "blocks" / mname / f"{bidx}.cnbk"
                            self._write_cache_atomic(cpath, frame, track_lru=True)
                            filled += 1
                            if from_peer:
                                peer_filled += 1
                            fetched_m += 1
                            bytes_this_round += len(frame)
                        if self.fill_rate_bps > 0 and bytes_this_round > 0:
                            want_s = bytes_this_round / float(self.fill_rate_bps)
                            elapsed_s = time.monotonic() - t_round
                            if want_s > elapsed_s:
                                self._fill_stop.wait(min(2.0, want_s - elapsed_s))
                    except Exception as exc:
                        errors += 1
                        log.warning(
                            "CANON_REPLICA_HOT_FILL_ERROR member=%s chunk=%s peer=%s err=%s",
                            mname,
                            chunk[:4],
                            from_peer,
                            exc,
                        )
                member_progress[mname] = {
                    "epoch": floor_ep,
                    "floor_rank": floor_rk,
                    "window_target": target,
                    "fetched": fetched_m,
                }

            with self._lock:
                self.hot_window_filled += filled
                self.hot_window_peer_filled += peer_filled
                self.hot_window_evicted += evicted
                self.hot_window_skipped_cached += skipped_cached
            if member_progress:
                try:
                    self._save_hot_state(member_progress, int(manifest.get("revision", 0)))
                except OSError:
                    pass
            return {
                "filled": filled,
                "peer_filled": peer_filled,
                "evicted": evicted,
                "skipped_cached": skipped_cached,
                "errors": errors,
            }

    def start_hot_window_fill(self) -> None:
        if self.hot_window_blocks <= 0:
            return
        if self._fill_thread is not None and self._fill_thread.is_alive():
            return
        self._fill_stop.clear()

        def _loop() -> None:
            while not self._fill_stop.is_set():
                try:
                    self.fill_hot_window_once()
                except Exception as exc:
                    log.warning("CANON_REPLICA_HOT_FILL_LOOP_ERR err=%s", exc)
                self._fill_stop.wait(self.fill_poll_s)

        self._fill_thread = threading.Thread(target=_loop, name="canon-hot-fill", daemon=True)
        self._fill_thread.start()

    def stop_hot_window_fill(self) -> None:
        self._fill_stop.set()
        if self._fill_thread is not None and self._fill_thread.is_alive():
            self._fill_thread.join(timeout=3.0)

    def lookup_member_pubkey(self, pid: str, inc: int) -> bytes | None:
        """Query the origin server's authenticated ``/v1/auth/member/<pid>/<inc>`` endpoint.

        Allows a remote replica (e.g. where etcd is not directly reachable) to authenticate
        incoming fleet learners over its pinned Ed25519+TLS link to the origin.
        Returns the 32-byte pubkey if live, ``None`` if authoritatively unknown/fenced (HTTP 404),
        or raises ``DynError(D.RETRY_UNAVAILABLE)`` on any transport/5xx/outage condition.
        """
        path = f"/v1/auth/member/{urllib.parse.quote(str(pid))}/{int(inc)}"
        try:
            status, _hdrs, body = self._fetch_upstream(path)
        except Exception as exc:
            log.warning("upstream auth lookup failed for %s/%d: %s", str(pid)[:12], int(inc), exc)
            raise DynError(D.RETRY_UNAVAILABLE, f"upstream auth lookup failed: {exc}") from exc
        if status == 200:
            try:
                doc = json.loads(body.decode("utf-8"))
                pub = bytes.fromhex(str(doc["pubkey_hex"]))
                if len(pub) == 32:
                    return pub
            except Exception as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"malformed upstream auth response: {exc}") from exc
            raise DynError(D.RETRY_UNAVAILABLE, "invalid upstream pubkey length")
        if status == 404:
            return None
        raise DynError(D.RETRY_UNAVAILABLE, f"upstream auth lookup returned HTTP {status}")

    def get_block_frame(self, member_name: str, block_idx: int) -> bytes:
        cpath = self.cache_dir / "blocks" / member_name / f"{int(block_idx)}.cnbk"
        return self._get_or_fetch_file(
            cpath,
            f"/v1/block/{urllib.parse.quote(member_name)}/{int(block_idx)}",
            validator=(lambda raw: self._verify_block_frame(member_name, int(block_idx), raw))
            if self._verify_enabled
            else None,
        )

    def get_hot_cursors(self) -> dict[str, list[int]]:
        """Return known ``{member: [epoch, perm_pos]}`` cursors for downstream peer replicas."""
        return {str(m): [int(ep), int(rk)] for m, (ep, rk) in self._member_cursor_floor.items()}

    def get_blocks_batch(self, member_name: str, block_indices: Sequence[int], *, cache_only: bool = False) -> bytes:
        if not block_indices or len(block_indices) > _MAX_BATCH_BLOCKS:
            raise ValueError(f"batch size must be in 1..{_MAX_BATCH_BLOCKS}")
        if cache_only:
            frames: list[bytes] = []
            for b in block_indices:
                cpath = self.cache_dir / "blocks" / member_name / f"{int(b)}.cnbk"
                if not cpath.is_file():
                    raise CanonUpstreamHttpError(404, f"block {member_name}[{int(b)}] not cached locally")
                data = self._read_and_evict_page_cache(cpath)
                if self._verify_enabled:
                    self._verify_block_frame(member_name, int(b), data)
                with self._lock:
                    self.cache_hits += 1
                    self.bytes_served += len(data)
                frames.append(data)
            return b"".join(frames)
        return b"".join(self.get_block_frame(member_name, int(b)) for b in block_indices)

    def get_signed_manifest_bytes(self) -> tuple[bytes | None, int, str]:
        try:
            status, _hdrs, body = self._fetch_upstream("/v1/manifest.cbor")
            if status == 200 and body:
                m = self._install_signed_manifest(body, persist=True)
                return body, int(m.get("revision", 0)), str(m.get("manifest_sha256", ""))
        except Exception as exc:
            log.warning("CANON_REPLICA_MANIFEST_UPSTREAM_FALLBACK err=%s", exc)
        with self._manifest_lock:
            if self._signed_manifest_bytes is not None and self._manifest is not None:
                return (
                    self._signed_manifest_bytes,
                    int(self._manifest.get("revision", 0)),
                    str(self._manifest.get("manifest_sha256", "")),
                )
        cpath = self.cache_dir / "manifest.cbor"
        if cpath.is_file():
            raw = cpath.read_bytes()
            m = self._install_signed_manifest(raw, persist=False)
            return raw, int(m.get("revision", 0)), str(m.get("manifest_sha256", ""))
        return None, 0, ""

    def get_manifest_bytes(self) -> tuple[bytes, int, str]:
        try:
            status, _hdrs, body = self._fetch_upstream("/v1/manifest")
            if status == 200 and body:
                m = json.loads(body)
                return body, int(m.get("revision", 0)), str(m.get("manifest_sha256", ""))
        except Exception as exc:
            log.warning("CANON_REPLICA_MANIFEST_JSON_UPSTREAM_FALLBACK err=%s", exc)
        with self._manifest_lock:
            if self._manifest_bytes is not None and self._manifest is not None:
                return (
                    self._manifest_bytes,
                    int(self._manifest.get("revision", 0)),
                    str(self._manifest.get("manifest_sha256", "")),
                )
        jpath = self.cache_dir / "manifest.json"
        if jpath.is_file():
            raw = jpath.read_bytes()
            m = json.loads(raw)
            return raw, int(m.get("revision", 0)), str(m.get("manifest_sha256", ""))
        raise RuntimeError("upstream /v1/manifest unavailable and no cached manifest")

    def resolve_val_path(self, filename: str) -> Path | None:
        if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
            return None
        cpath = self.cache_dir / "val" / filename
        try:
            self._get_or_fetch_file(cpath, f"/val/{urllib.parse.quote(filename)}", track_lru=False)
            return cpath
        except Exception:
            return None

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "role": "replica",
                "upstream_url": self.upstream_url,
                "upstream_urls": list(self.upstream_urls),
                "verify_enabled": self._verify_enabled,
                "blocks_verified": self.blocks_verified,
                "verify_failures": self.verify_failures,
                "hot_window_blocks": self.hot_window_blocks,
                "hot_window_filled": self.hot_window_filled,
                "hot_window_peer_filled": self.hot_window_peer_filled,
                "hot_window_evicted": self.hot_window_evicted,
                "hot_window_skipped_cached": self.hot_window_skipped_cached,
                "replica_index": self.replica_index,
                "replica_count": self.replica_count,
                "fill_rate_bps": self.fill_rate_bps,
                "cache_bytes": self._total_bytes,
                "cache_max_bytes": self.max_cache_bytes,
                "cache_entries": len(self._lru),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "upstream_fetches": self.upstream_fetches,
                "bytes_served": self.bytes_served,
            }

    def close(self) -> None:
        self.stop_hot_window_fill()
        conns = getattr(self._up_tls, "conns", None)
        if conns:
            for c in list(conns.values()):
                try:
                    c.close()
                except Exception:
                    pass
            conns.clear()


# ---------------------------------------------------------------------------
# High-Concurrency Async HTTP/1.1 + TLS Server (P0-4, P1-1)
# ---------------------------------------------------------------------------

class CanonAsyncServer:
    """Asyncio HTTP/1.1 (+ optional TLS) server handling 2,000+ keep-alive clients cleanly."""

    def __init__(
        self,
        host: str,
        port: int,
        store: CanonCorpusStore | CanonReplicaStore,
        *,
        authenticator: FleetMemberAuthenticator | None = None,
        ssl_context: ssl.SSLContext | None = None,
        io_workers: int = 32,
        auth_workers: int = 8,
        idle_timeout_s: float = 60.0,
        max_connections: int = 4096,
        max_inflight_requests: int = 0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.store = store
        self.authenticator = authenticator
        self.ssl_context = ssl_context
        self.idle_timeout_s = float(idle_timeout_s)
        self.max_connections = int(max_connections)
        self.max_inflight_requests = max(0, int(max_inflight_requests))
        self._io_pool = ThreadPoolExecutor(max_workers=max(4, int(io_workers)), thread_name_prefix="canon-io")
        self._auth_pool = ThreadPoolExecutor(max_workers=max(4, int(auth_workers)), thread_name_prefix="canon-auth")

        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_err: BaseException | None = None
        self._active_conns = 0
        self._inflight_requests = 0
        self.backpressure_rejects = 0
        self.server_address: tuple[str, int] = (host, int(port))

    def start_background(self) -> tuple[str, int]:
        """Start the asyncio server loop on a dedicated thread and block until listening."""
        self._thread = threading.Thread(target=self._run_loop, name="canon-async-srv", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=30.0)
        if self._start_err is not None:
            raise self._start_err
        if hasattr(self.store, "start_hot_window_fill"):
            self.store.start_hot_window_fill()
        return self.server_address

    def serve_forever(self) -> None:
        self._run_loop()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_server())
            self._ready.set()
            loop.run_forever()
        except BaseException as exc:
            self._start_err = exc
            self._ready.set()
        finally:
            try:
                if self._server is not None:
                    self._server.close()
                    loop.run_until_complete(self._server.wait_closed())
            except Exception:
                pass
            loop.close()

    async def _start_server(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
            ssl=self.ssl_context,
            backlog=1024,
            reuse_address=True,
        )
        sock = self._server.sockets[0]
        addr = sock.getsockname()
        self.server_address = (str(addr[0]), int(addr[1]))

    def shutdown(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            async def _async_stop() -> None:
                if self._server is not None:
                    self._server.close()
                cur = asyncio.current_task()
                tasks = [t for t in asyncio.all_tasks() if t is not cur and not t.done()]
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                loop.stop()
            asyncio.run_coroutine_threadsafe(_async_stop(), loop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def server_close(self) -> None:
        self.shutdown()
        self._io_pool.shutdown(wait=False, cancel_futures=True)
        self._auth_pool.shutdown(wait=False, cancel_futures=True)
        self.store.close()

    async def _write_response(
        self,
        writer: asyncio.StreamWriter,
        code: int,
        reason: str,
        body: bytes,
        content_type: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        head_only: bool = False,
        keep_alive: bool = True,
    ) -> None:
        _said_hooks.canon_answered(self, writer, code, body)
        lines = [
            f"HTTP/1.1 {code} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            f"Connection: {'keep-alive' if keep_alive else 'close'}",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        hdr = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        writer.write(hdr)
        if not head_only and body:
            writer.write(body)
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._active_conns >= self.max_connections:
            _said_hooks.canon_dropped(self, writer, "max_connections")
            writer.close()
            return
        self._active_conns += 1
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=self.idle_timeout_s)
                except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                if len(raw_hdr) > _MAX_HEADER_BYTES:
                    await self._write_response(writer, 431, "Headers Too Large", b"headers too large", "text/plain", keep_alive=False)
                    break
                header_lines = raw_hdr[:-4].decode("iso-8859-1").split("\r\n")
                if not header_lines or not header_lines[0]:
                    break
                parts = header_lines[0].split(" ")
                if len(parts) < 3:
                    await self._write_response(writer, 400, "Bad Request", b"bad request line", "text/plain", keep_alive=False)
                    break
                method, target, _proto = parts[0].upper(), parts[1], parts[2]
                headers: dict[str, str] = {}
                for line in header_lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                keep_alive = headers.get("connection", "").lower() != "close"

                # Consume any request body if present (GET/HEAD have 0)
                cl = int(headers.get("content-length", "0") or "0")
                if cl > 0:
                    if cl > 1024 * 1024:
                        await self._write_response(writer, 413, "Payload Too Large", b"", "text/plain", keep_alive=False)
                        break
                    await asyncio.wait_for(reader.readexactly(cl), timeout=15.0)

                if method not in ("GET", "HEAD"):
                    await self._write_response(writer, 405, "Method Not Allowed", b'{"error":"method not allowed"}', "application/json", keep_alive=keep_alive)
                    if not keep_alive:
                        break
                    continue

                head_only = method == "HEAD"
                parsed = urllib.parse.urlsplit(target)
                path = parsed.path

                if path == "/healthz":
                    await self._write_response(
                        writer, 200, "OK", b'{"ok":true}', "application/json", head_only=head_only, keep_alive=keep_alive
                    )
                    if not keep_alive:
                        break
                    continue

                if path == "/healthz/deep":  # what the server last saw of its member store and its origin; no signature, no probe
                    await self._write_response(writer, *_said_hooks.canon_deep_health(self), "application/json", head_only=head_only, keep_alive=keep_alive)
                    if not keep_alive:
                        break
                    continue

                if self.max_inflight_requests > 0 and self._inflight_requests >= self.max_inflight_requests:
                    self.backpressure_rejects += 1
                    await self._write_response(
                        writer,
                        503,
                        "Service Unavailable",
                        b'{"error":"server busy","backpressure":true}',
                        "application/json",
                        extra_headers={"Retry-After": "1", "X-Mesh-Backpressure": "1"},
                        head_only=head_only,
                        keep_alive=keep_alive,
                    )
                    if not keep_alive:
                        break
                    continue

                self._inflight_requests += 1
                try:
                    # P1-1: Fleet Ed25519 authentication on every data/manifest/val/status read
                    auth_identity: tuple[str, int] | None = None
                    if self.authenticator is not None:
                        try:
                            auth_identity = await loop.run_in_executor(
                                self._auth_pool, self.authenticator.authenticate, method, target, headers
                            )
                            _said_hooks.canon_note(self, "member_store", True)
                        except DynError as exc:
                            _said_hooks.canon_note(self, "member_store", exc.status != D.RETRY_UNAVAILABLE, exc)
                            err_body = json.dumps({"error": str(exc), "dyn_status": exc.status.name}).encode("utf-8")
                            if exc.status == D.RETRY_UNAVAILABLE:
                                await self._write_response(
                                    writer, 503, "Service Unavailable", err_body, "application/json",
                                    extra_headers={"Retry-After": "2"},
                                    head_only=head_only, keep_alive=keep_alive,
                                )
                            else:
                                code = 401 if exc.status in (D.REFUSED_AUTH, D.REFUSED_REPLAY) else 403
                                reason = "Unauthorized" if code == 401 else "Forbidden"
                                await self._write_response(
                                    writer, code, reason, err_body, "application/json",
                                    head_only=head_only, keep_alive=keep_alive,
                                )
                            if not keep_alive:
                                break
                            continue

                    try:
                        if path == "/status":
                            st = await loop.run_in_executor(self._io_pool, self.store.status_dict)
                            st["active_connections"] = self._active_conns
                            st["inflight_requests"] = self._inflight_requests
                            st["backpressure_rejects"] = self.backpressure_rejects
                            body = json.dumps(st, sort_keys=True).encode("utf-8")
                            await self._write_response(writer, 200, "OK", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                        elif path.startswith("/v1/auth/member/"):
                            if (
                                self.authenticator is None
                                or auth_identity is None
                                or not self.authenticator.is_extra_allowed(*auth_identity)
                            ):
                                await self._write_response(
                                    writer, 403, "Forbidden",
                                    b'{"error":"auth lookup restricted to authorized replicas"}',
                                    "application/json", head_only=head_only, keep_alive=keep_alive,
                                )
                            else:
                                rest = path[len("/v1/auth/member/") :].split("/")
                                if len(rest) != 2:
                                    await self._write_response(
                                        writer, 400, "Bad Request", b'{"error":"bad auth member path"}',
                                        "application/json", head_only=head_only, keep_alive=keep_alive,
                                    )
                                else:
                                    m_pid = urllib.parse.unquote(rest[0])
                                    m_inc = int(rest[1])
                                    try:
                                        pub = await loop.run_in_executor(
                                            self._auth_pool, self.authenticator.lookup_pubkey, m_pid, m_inc
                                        )
                                    except DynError as exc:
                                        if exc.status == D.RETRY_UNAVAILABLE:
                                            err_body = json.dumps({"error": str(exc), "dyn_status": exc.status.name}).encode("utf-8")
                                            await self._write_response(
                                                writer, 503, "Service Unavailable", err_body, "application/json",
                                                extra_headers={"Retry-After": "2"},
                                                head_only=head_only, keep_alive=keep_alive,
                                            )
                                        else:
                                            raise
                                    else:
                                        if pub is None:
                                            await self._write_response(
                                                writer, 404, "Not Found", b'{"error":"not a live member"}',
                                                "application/json", head_only=head_only, keep_alive=keep_alive,
                                            )
                                        else:
                                            body = json.dumps(
                                                {"pubkey_hex": pub.hex(), "ttl_s": self.authenticator._cache_ttl_s},
                                                sort_keys=True,
                                            ).encode("utf-8")
                                            await self._write_response(
                                                writer, 200, "OK", body, "application/json",
                                                head_only=head_only, keep_alive=keep_alive,
                                            )
                        elif path == "/v1/hot-cursors":
                            if (
                                self.authenticator is not None
                                and (auth_identity is None or not self.authenticator.is_extra_allowed(*auth_identity))
                            ):
                                await self._write_response(
                                    writer, 403, "Forbidden",
                                    b'{"error":"hot-cursors restricted to authorized replicas"}',
                                    "application/json", head_only=head_only, keep_alive=keep_alive,
                                )
                            else:
                                get_c = getattr(self.store, "get_hot_cursors", None)
                                cursors = await loop.run_in_executor(self._io_pool, get_c) if callable(get_c) else {}
                                body = json.dumps({"cursors": cursors}, sort_keys=True).encode("utf-8")
                                await self._write_response(
                                    writer, 200, "OK", body, "application/json",
                                    head_only=head_only, keep_alive=keep_alive,
                                )
                        elif path == "/v1/manifest.cbor":
                            sraw, rev, msha = await loop.run_in_executor(self._io_pool, self.store.get_signed_manifest_bytes)
                            if sraw is None:
                                await self._write_response(writer, 404, "Not Found", b'{"error":"signed manifest unavailable"}', "application/json", head_only=head_only, keep_alive=keep_alive)
                            else:
                                await self._write_response(
                                    writer, 200, "OK", sraw, "application/cbor",
                                    extra_headers={"X-Canon-Revision": str(rev), "X-Canon-Manifest-SHA256": msha},
                                    head_only=head_only, keep_alive=keep_alive,
                                )
                        elif path == "/v1/manifest":
                            mraw, rev, msha = await loop.run_in_executor(self._io_pool, self.store.get_manifest_bytes)
                            await self._write_response(
                                writer, 200, "OK", mraw, "application/json",
                                extra_headers={"X-Canon-Revision": str(rev), "X-Canon-Manifest-SHA256": msha},
                                head_only=head_only, keep_alive=keep_alive,
                            )
                        elif path.startswith("/v1/block/"):
                            rest = path[len("/v1/block/") :].split("/")
                            if len(rest) != 2:
                                await self._write_response(writer, 400, "Bad Request", b'{"error":"bad block path"}', "application/json", head_only=head_only, keep_alive=keep_alive)
                            else:
                                mname = urllib.parse.unquote(rest[0])
                                bidx = int(rest[1])
                                frame = await loop.run_in_executor(self._io_pool, self.store.get_block_frame, mname, bidx)
                                await self._write_response(
                                    writer, 200, "OK", frame, "application/octet-stream",
                                    extra_headers={"Cache-Control": "public, max-age=31536000, immutable"},
                                    head_only=head_only, keep_alive=keep_alive,
                                )
                        elif path.startswith("/v1/blocks/"):
                            mname = urllib.parse.unquote(path[len("/v1/blocks/") :])
                            qs = urllib.parse.parse_qs(parsed.query)
                            ids_str = (qs.get("ids") or [""])[0]
                            bidxs = [int(x) for x in ids_str.split(",") if x.strip()]
                            cache_only = ((qs.get("cache_only") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
                            batch = await loop.run_in_executor(
                                self._io_pool,
                                lambda: self.store.get_blocks_batch(mname, bidxs, cache_only=cache_only),
                            )
                            await self._write_response(
                                writer, 200, "OK", batch, "application/octet-stream",
                                extra_headers={"Cache-Control": "public, max-age=31536000, immutable"},
                                head_only=head_only, keep_alive=keep_alive,
                            )
                        elif path.startswith("/val/"):
                            fname = urllib.parse.unquote(path[len("/val/") :])
                            vpath = await loop.run_in_executor(self._io_pool, self.store.resolve_val_path, fname)
                            if vpath is None:
                                await self._write_response(writer, 404, "Not Found", b'{"error":"val file not found"}', "application/json", head_only=head_only, keep_alive=keep_alive)
                            else:
                                await self._serve_val_file(writer, vpath, headers, head_only=head_only, keep_alive=keep_alive)
                        else:
                            await self._write_response(writer, 404, "Not Found", b'{"error":"unknown endpoint"}', "application/json", head_only=head_only, keep_alive=keep_alive)
                    except CanonReplicaVerifyError as exc:
                        body = json.dumps({"error": str(exc), "verify_failed": True}).encode("utf-8")
                        await self._write_response(writer, 502, "Bad Gateway", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                    except CanonUpstreamHttpError as exc:
                        body = json.dumps({"error": str(exc), "upstream_status": exc.status}).encode("utf-8")
                        if exc.status == 404:
                            await self._write_response(writer, 404, "Not Found", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                        elif exc.status in (401, 403, 429, 502, 503, 504):
                            await self._write_response(
                                writer, 503, "Service Unavailable", body, "application/json",
                                extra_headers={"Retry-After": "2"},
                                head_only=head_only, keep_alive=keep_alive,
                            )
                        else:
                            await self._write_response(writer, 502, "Bad Gateway", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                    except (KeyError, IndexError, ValueError) as exc:
                        body = json.dumps({"error": str(exc)}).encode("utf-8")
                        code = 404 if isinstance(exc, (KeyError, IndexError)) else 400
                        await self._write_response(writer, code, "Error", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                    except Exception as exc:
                        body = json.dumps({"error": str(exc)}).encode("utf-8")
                        await self._write_response(writer, 500, "Internal Server Error", body, "application/json", head_only=head_only, keep_alive=keep_alive)
                finally:
                    self._inflight_requests -= 1

                if not keep_alive:
                    break
        except (ConnectionError, OSError):
            pass
        finally:
            self._active_conns -= 1
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _serve_val_file(
        self,
        writer: asyncio.StreamWriter,
        vpath: Path,
        headers: Mapping[str, str],
        *,
        head_only: bool,
        keep_alive: bool,
    ) -> None:
        loop = asyncio.get_running_loop()
        size = vpath.stat().st_size
        ctype = "application/json" if vpath.suffix == ".json" else "application/octet-stream"
        rng = headers.get("range", "")
        start, end = 0, size - 1
        partial = False
        if rng:
            m = _RANGE_RE.match(rng.strip())
            if m:
                s_str, e_str = m.group(1), m.group(2)
                if s_str and e_str:
                    start, end = int(s_str), min(size - 1, int(e_str))
                elif s_str:
                    start = int(s_str)
                elif e_str:
                    start = max(0, size - int(e_str))
                partial = True
        length = max(0, end - start + 1)

        def _read_slice() -> bytes:
            with vpath.open("rb") as fh:
                fh.seek(start)
                return fh.read(length)

        data = b"" if head_only else await loop.run_in_executor(self._io_pool, _read_slice)
        extra = {"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=31536000, immutable"}
        if partial:
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            code, reason = 206, "Partial Content"
        else:
            code, reason = 200, "OK"
        lines = [
            f"HTTP/1.1 {code} {reason}",
            f"Content-Type: {ctype}",
            f"Content-Length: {length}",
            f"Connection: {'keep-alive' if keep_alive else 'close'}",
        ]
        for k, v in extra.items():
            lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        if not head_only and data:
            writer.write(data)
        await writer.drain()


def _build_ssl_context(cert_file: str | Path | None, key_file: str | Path | None) -> ssl.SSLContext | None:
    if not cert_file or not key_file:
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    return _pq_kex.apply_to_context(ctx, what="data server")


def serve_canon(
    canon_root: str | Path,
    manifest_path: str | Path,
    *,
    signed_manifest_path: str | Path | None = None,
    control_pubkey: bytes | None = None,
    host: str = "127.0.0.1",
    port: int = 9600,
    val_dir: str | Path | None = None,
    cidx_cache_dir: str | Path | None = None,
    cidx_max_bytes: int | None = None,
    authenticator: FleetMemberAuthenticator | None = None,
    tls_cert: str | Path | None = None,
    tls_key: str | Path | None = None,
    max_cidx: int = 2048,
    max_blk_fds: int = 1024,
    io_workers: int = 32,
    auth_workers: int = 8,
    idle_timeout_s: float = 60.0,
    max_connections: int = 4096,
    max_inflight_requests: int = 0,
    origin_replica: bool = False,
    etcd_endpoints: Sequence[str] | None = None,
    etcd_cluster_id: str | None = None,
    run_object: Mapping[str, Any] | None = None,
) -> CanonAsyncServer:
    store = CanonCorpusStore(
        canon_root,
        manifest_path,
        signed_manifest_path=signed_manifest_path,
        control_pubkey=control_pubkey,
        val_dir=val_dir,
        cidx_cache_dir=cidx_cache_dir,
        cidx_max_bytes=cidx_max_bytes,
        max_cidx=max_cidx,
        max_blk_fds=max_blk_fds,
        origin_replica=origin_replica,
        etcd_endpoints=etcd_endpoints,
        etcd_cluster_id=etcd_cluster_id,
        run_object=run_object,
    )
    return CanonAsyncServer(
        host,
        int(port),
        store,
        authenticator=authenticator,
        ssl_context=_build_ssl_context(tls_cert, tls_key),
        io_workers=io_workers,
        auth_workers=auth_workers,
        idle_timeout_s=idle_timeout_s,
        max_connections=max_connections,
        max_inflight_requests=max_inflight_requests,
    )


def serve_canon_replica(
    upstream_url: str | Sequence[str],
    cache_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 9601,
    max_cache_bytes: int = 8 * 1024 * 1024 * 1024,
    authenticator: FleetMemberAuthenticator | None = None,
    upstream_auth_signer: Callable[[str, str], dict[str, str]] | None = None,
    upstream_tls_sha256: bytes | None = None,
    control_pubkey: bytes | None = None,
    run_object: Mapping[str, Any] | None = None,
    signed_manifest_path: str | Path | None = None,
    hot_window_blocks: int = 0,
    fill_batch_blocks: int = 8,
    fill_rate_bps: int = 10 * 1024 * 1024,
    fill_poll_s: float = 2.0,
    etcd_endpoints: Sequence[str] | None = None,
    etcd_cluster_id: str | None = None,
    replica_index: int = 0,
    replica_count: int = 1,
    peer_urls: Sequence[str] | str | None = None,
    require_verify: bool = False,
    tls_cert: str | Path | None = None,
    tls_key: str | Path | None = None,
    io_workers: int = 32,
    auth_workers: int = 8,
    idle_timeout_s: float = 60.0,
    max_connections: int = 4096,
    max_inflight_requests: int = 0,
) -> CanonAsyncServer:
    store = CanonReplicaStore(
        upstream_url,
        cache_dir,
        max_cache_bytes=max_cache_bytes,
        auth_signer=upstream_auth_signer,
        upstream_tls_sha256=upstream_tls_sha256,
        control_pubkey=control_pubkey,
        run_object=run_object,
        signed_manifest_path=signed_manifest_path,
        hot_window_blocks=hot_window_blocks,
        fill_batch_blocks=fill_batch_blocks,
        fill_rate_bps=fill_rate_bps,
        fill_poll_s=fill_poll_s,
        etcd_endpoints=etcd_endpoints,
        etcd_cluster_id=etcd_cluster_id,
        replica_index=replica_index,
        replica_count=replica_count,
        peer_urls=peer_urls,
        require_verify=require_verify,
    )
    return CanonAsyncServer(
        host,
        int(port),
        store,
        authenticator=authenticator,
        ssl_context=_build_ssl_context(tls_cert, tls_key),
        io_workers=io_workers,
        auth_workers=auth_workers,
        idle_timeout_s=idle_timeout_s,
        max_connections=max_connections,
        max_inflight_requests=max_inflight_requests,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="High-scale async TLS canon block server and replica cache")
    ap.add_argument("--canon-root", default=None, help="Read-only canon_blocks:1 root (origin mode)")
    ap.add_argument("--manifest", default=None, help="Manifest JSON path (origin mode)")
    ap.add_argument("--signed-manifest", default=None, help="Signed canon-manifest.cbor path")
    ap.add_argument("--control-pubkey-file", default=None, help="32-byte control-service Ed25519 pubkey file")
    ap.add_argument("--val-dir", default=None, help="Directory holding sealed T5 validation files")
    ap.add_argument("--cidx-cache-dir", default=None, help="Local NVMe cache directory for .cidx mmap indexes")
    ap.add_argument("--cidx-max-bytes", type=int, default=None, help="Max on-disk .cidx cache bytes (default 40 GiB)")
    # Replica / relay cache mode
    ap.add_argument("--upstream-url", default=None, help="Upstream origin/replica URL(s), comma-separated (enables replica mode)")
    ap.add_argument("--cache-dir", default=None, help="Local disk cache dir for replica mode")
    ap.add_argument("--cache-max-bytes", type=int, default=8 * 1024 * 1024 * 1024)
    ap.add_argument("--upstream-tls-sha256", default=None, help="Hex SHA-256 of upstream TLS cert")
    ap.add_argument("--replica-node-seed-file", default=None, help="32-byte Ed25519 seed for replica->origin auth")
    ap.add_argument("--hot-window-blocks", type=int, default=0, help="Bounded hot-window blocks per member to pre-fill on replica")
    ap.add_argument("--fill-batch-blocks", type=int, default=8, help="Blocks per upstream batch during replica hot-window fill")
    ap.add_argument("--fill-rate-bps", type=int, default=10 * 1024 * 1024, help="Max bytes/sec for background replica hot-window fill (0=unlimited)")
    ap.add_argument("--fill-poll-s", type=float, default=2.0, help="Seconds between hot-window fill passes")
    ap.add_argument("--replica-index", type=int, default=0, help="0-based index of this replica in cooperative fill ring")
    ap.add_argument("--replica-count", type=int, default=1, help="Total number of cooperative replicas (each block fetched once from origin)")
    ap.add_argument("--peer-urls", default=None, help="Comma-separated peer replica URLs (indexed by replica_index) for peer-to-peer fill")
    ap.add_argument("--origin-replica", action="store_true", help="Serve as an origin-mode replica from a local/shared --canon-root mount")
    ap.add_argument("--upstream-auth-url", default=None, help="Primary origin URL for /v1/auth/member/ auth lookup on an origin-mode replica")
    # Network / TLS / Fleet Auth
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9600)
    ap.add_argument("--tls-cert", default=None)
    ap.add_argument("--tls-key", default=None)
    ap.add_argument("--etcd-endpoints", default=None, help="Comma-separated etcd client URLs for live fleet auth")
    ap.add_argument("--etcd-cluster-id", default=None)
    ap.add_argument("--run-dir", default=None, help="Run directory containing run-object.cbor (extracts binding)")
    ap.add_argument("--allow-pubkey-file", action="append", default=[], help="Extra allowed pubkey file (e.g. replica)")
    ap.add_argument("--auth-cache-ttl-s", type=float, default=None, help="Membership auth cache TTL seconds")
    ap.add_argument("--auth-stale-grace-s", type=float, default=None, help="Stale auth grace seconds on backend outage")
    ap.add_argument("--io-workers", type=int, default=32)
    ap.add_argument("--auth-workers", type=int, default=8)
    ap.add_argument("--max-cidx", type=int, default=2048)
    ap.add_argument("--max-blk-fds", type=int, default=1024)
    ap.add_argument("--max-connections", type=int, default=4096)
    ap.add_argument("--max-inflight", type=int, default=0)
    ap.add_argument("--idle-timeout-s", type=float, default=60.0)
    ap.add_argument("--state-dir", default="", help="Persistent state directory for open-admission HWM (H3)")
    ap.add_argument("--upstream-tls-ca", default="", help="Path to Run CA PEM file for verifying HTTPS upstream origin")
    ap.add_argument("--production", action="store_true", help="Enforce full production launch policy on the verified RunObject")
    ap.add_argument("--allow-legacy-unmarked-run-object", action="store_true",
                    help="Operator-only switch to start from an older unmarked RunObject carrying proof-only keys (logged loudly on every start; refused with --production)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    if args.production and args.allow_legacy_unmarked_run_object:
        raise SystemExit(
            "REFUSED_CONFLICTING_FLAGS: canon_server: --allow-legacy-unmarked-run-object "
            "cannot be combined with --production"
        )

    authenticator = None
    binding = None
    ro_loaded: dict[str, Any] | None = None
    extra_allowed: dict[tuple[str, int], bytes] = {}
    etcd_eps: list[str] | None = None
    ctrl_pub = Path(args.control_pubkey_file).read_bytes() if args.control_pubkey_file else None
    if args.run_dir:
        from mesh.control import production_policy as _PP
        from mesh.wire import ids as _ids

        ro_loaded = _PP.verify_and_enforce_run_object_file(
            Path(args.run_dir) / "run-object.cbor",
            control_pubkey=ctrl_pub,
            env=os.environ,
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            where="canon_server:main",
            as_system_exit=True,
        )
        binding = S.binding_of(ro_loaded)
        for pf in args.allow_pubkey_file:
            pub = Path(pf).read_bytes()
            extra_allowed[(_ids.participant_id(pub), 1)] = pub
        if args.etcd_endpoints:
            etcd_eps = [e.strip() for e in args.etcd_endpoints.split(",") if e.strip()]
    hwm_path: Path | None = None
    if args.state_dir:
        hwm_path = Path(args.state_dir) / "open-admit-hwm.json"
    elif args.cache_dir:
        hwm_path = Path(args.cache_dir) / "open-admit-hwm.json"
    elif args.run_dir:
        hwm_path = Path(args.run_dir) / "canon-open-admit-hwm.json"

    pubkey = Path(args.control_pubkey_file).read_bytes() if args.control_pubkey_file else None
    auth_mode = "none"
    if args.upstream_url:
        if not args.cache_dir:
            raise SystemExit("--upstream-url requires --cache-dir")
        if _replica_verify_enabled() and (pubkey is None or ro_loaded is None):
            raise SystemExit(
                "REFUSED_REPLICA_UNVERIFIED: replica mode requires --control-pubkey-file and --run-dir "
                "(refusing to start unverified)"
            )
        signer = None
        if args.replica_node_seed_file and binding is not None:
            rseed = Path(args.replica_node_seed_file).read_bytes()
            def _sign_up(method: str, path: str) -> dict[str, str]:
                return sign_block_http_request(
                    method=method,
                    path=path,
                    node_seed=rseed,
                    incarnation=1,
                    binding=binding,
                    timestamp_ms=int(time.time() * 1000),
                    nonce=os.urandom(12).hex(),
                )
            signer = _sign_up
        store = CanonReplicaStore(
            args.upstream_url,
            args.cache_dir,
            max_cache_bytes=args.cache_max_bytes,
            auth_signer=signer,
            upstream_tls_sha256=bytes.fromhex(args.upstream_tls_sha256) if args.upstream_tls_sha256 else None,
            control_pubkey=pubkey,
            run_object=ro_loaded,
            signed_manifest_path=args.signed_manifest,
            hot_window_blocks=args.hot_window_blocks,
            fill_batch_blocks=args.fill_batch_blocks,
            fill_rate_bps=args.fill_rate_bps,
            fill_poll_s=args.fill_poll_s,
            etcd_endpoints=etcd_eps,
            etcd_cluster_id=args.etcd_cluster_id,
            replica_index=args.replica_index,
            replica_count=args.replica_count,
            peer_urls=args.peer_urls,
            require_verify=True,
            upstream_tls_ca=args.upstream_tls_ca or None,
        )
        if binding is not None:
            authenticator = FleetMemberAuthenticator(
                binding=binding,
                etcd_endpoints=etcd_eps,
                etcd_cluster_id=args.etcd_cluster_id,
                run_id=binding["run_id"],
                extra_allowed=extra_allowed,
                upstream_auth_lookup=store.lookup_member_pubkey,
                cache_ttl_s=args.auth_cache_ttl_s,
                stale_grace_s=args.auth_stale_grace_s,
                run_object=ro_loaded,
                hwm_path=hwm_path,
                control_pubkey=ctrl_pub,
                require_production=bool(args.production),
                allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            )
            auth_mode = "etcd+upstream" if etcd_eps else "upstream"
        server = CanonAsyncServer(
            args.host,
            args.port,
            store,
            authenticator=authenticator,
            ssl_context=_build_ssl_context(args.tls_cert, args.tls_key),
            io_workers=args.io_workers,
            auth_workers=args.auth_workers,
            idle_timeout_s=args.idle_timeout_s,
            max_connections=args.max_connections,
            max_inflight_requests=args.max_inflight,
        )
    else:
        if not args.canon_root or not args.manifest:
            raise SystemExit("origin mode requires --canon-root and --manifest")
        if args.origin_replica and _replica_verify_enabled() and (pubkey is None or ro_loaded is None):
            raise SystemExit(
                "REFUSED_REPLICA_UNVERIFIED: --origin-replica requires --control-pubkey-file and --run-dir"
            )
        up_auth_fn = None
        if args.upstream_auth_url and binding is not None:
            ori_signer = None
            if args.replica_node_seed_file:
                rseed = Path(args.replica_node_seed_file).read_bytes()
                def _sign_ori(method: str, path: str) -> dict[str, str]:
                    return sign_block_http_request(
                        method=method,
                        path=path,
                        node_seed=rseed,
                        incarnation=1,
                        binding=binding,
                        timestamp_ms=int(time.time() * 1000),
                        nonce=os.urandom(12).hex(),
                    )
                ori_signer = _sign_ori
            up_auth_fn = make_upstream_auth_lookup(
                args.upstream_auth_url,
                auth_signer=ori_signer,
                upstream_tls_sha256=bytes.fromhex(args.upstream_tls_sha256) if args.upstream_tls_sha256 else None,
                upstream_tls_ca=args.upstream_tls_ca or None,
            )
        if binding is not None and (etcd_eps or up_auth_fn is not None):
            authenticator = FleetMemberAuthenticator(
                binding=binding,
                etcd_endpoints=etcd_eps,
                etcd_cluster_id=args.etcd_cluster_id,
                run_id=binding["run_id"],
                extra_allowed=extra_allowed,
                upstream_auth_lookup=up_auth_fn,
                cache_ttl_s=args.auth_cache_ttl_s,
                stale_grace_s=args.auth_stale_grace_s,
                run_object=ro_loaded,
                hwm_path=hwm_path,
                control_pubkey=ctrl_pub,
                require_production=bool(args.production),
                allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            )
            auth_mode = "etcd+upstream" if (etcd_eps and up_auth_fn) else ("etcd" if etcd_eps else "upstream")
        server = serve_canon(
            args.canon_root,
            args.manifest,
            signed_manifest_path=args.signed_manifest,
            control_pubkey=pubkey,
            host=args.host,
            port=args.port,
            val_dir=args.val_dir,
            cidx_cache_dir=args.cidx_cache_dir,
            cidx_max_bytes=args.cidx_max_bytes,
            authenticator=authenticator,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            max_cidx=args.max_cidx,
            max_blk_fds=args.max_blk_fds,
            io_workers=args.io_workers,
            auth_workers=args.auth_workers,
            idle_timeout_s=args.idle_timeout_s,
            max_connections=args.max_connections,
            max_inflight_requests=args.max_inflight,
            origin_replica=bool(args.origin_replica),
            etcd_endpoints=etcd_eps,
            etcd_cluster_id=args.etcd_cluster_id,
            run_object=ro_loaded,
        )

    def _on_sighup(_sig: int, _frame: Any) -> None:
        if hasattr(server.store, "reload_manifest"):
            try:
                server.store.reload_manifest(force=True)
            except Exception:
                pass

    def _on_term(_sig: int, _frame: Any) -> None:
        server.shutdown()

    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_sighup)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    scheme = "https" if args.tls_cert else "http"
    server.start_background()
    bhost, bport = server.server_address
    st = server.store.status_dict()
    print(
        f"canon_server READY url={scheme}://{bhost}:{bport} role={st['role']} "
        f"auth={auth_mode} tls={bool(args.tls_cert)} "
        f"status={json.dumps(st, sort_keys=True)}",
        flush=True,
    )
    try:
        while server._thread is not None and server._thread.is_alive():
            server._thread.join(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
