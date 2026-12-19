"""Canonical trunk STATE holder + content-addressed static data plane (M0, track C).

NEXT_RUN_CONTRACT_20260904.md section 10 as corrected by section 11 and the
track-C re-specification (2026-09-04): catch-up NEVER sums csrda packets.
The box-side apply is nonlinear (unit-domain top-k, block-absmax hq4,
alignment-gated momentum, error feedback, per-round contributor divisor),
so the only O(1) catch-up that is bit-exact is an ABSOLUTE of a dense
canonical replica maintained with the SAME algebra the boxes run, plus
suffix replay.  This module provides exactly that:

``TrunkStateHolder`` (tracker-side; needs torch)
    keeps a DENSE canonical replica per fragment -- track B's
    ``trunk_client.FragmentState`` (ref at the live ref dtype, bf16 in
    production; fp32 outer momentum) -- and advances it record by record
    with ``trunk_client.apply_csrda_delta`` (the ONE implementation of the
    transition math, ``CSRDA_APPLY_ABI``; nothing here re-derives it).
    Every record's ``post_digest`` is the replica's
    ``FragmentState.digest()`` == ``trunk_client.fragment_digest_of`` ==
    ``canonical_root.fragment_state_digest``.  The holder REQUIRES the
    pinned numeric ABI (1 intra-op / 1 inter-op thread, same torch build:
    ``mesh.tracker.roots.require_pinned_abi``) -- fp32 reductions in the
    apply are thread-count dependent -- re-checks the ambient ABI before
    every transition, and runs in the tracker process (relay_a has torch),
    never inside the torch-free relay.  Importing this module does NOT
    import torch; only constructing a holder does.

    Refusals (nothing changes, ``TrunkStateError``): unknown fragment,
    malformed CSRR, CSRR ``fragment_id`` != fragment, CSRR
    ``boundary_index`` != the record ``seq`` it fills (NOOPs consume seqs,
    so the boundary that maps to seq N is N), quorum below
    ``Bounds.min_quorum_owners``, non-finite aggregate, aggregate mean or
    applied ref change outside ``Bounds.max_aggregate_rms/abs``, cumulative
    applied RMS over ``Bounds.cumulative_window`` records above
    ``max_cumulative_rms``, caller metadata trying to override holder-owned
    record fields, a contributor set that is not the CSRR's.  HALTS (one
    path, ``_halt``: alarm + ``halted`` + ``TrunkForkError``, nothing more is
    ever published): the replica's digest is off its own chain head (bit
    rot / mutation), the ambient numeric ABI drifted, or -- ``apply_record``
    -- the replica's post digest != an external record's ``post_digest``
    (a fork).  A halted holder never publishes a snapshot whose digest is
    not on the chain; a new holder must be built from certified state.

Static data plane (``StaticPlane``; torch-free, usable on relays)
    Per run: ``MESH_TRUNK_STATIC_DIR/<run_id>/by-cid/<hex>`` (content
    address ``b2:<blake2b-256>`` of the bytes == ``BlobStore.cid_of``
    scheme; per-run namespace so one run's retention can never unlink a
    file another run names) and ``<run_id>/latest.json``, the ONLY mutable
    pointer.  Files are written tmp + fsync + rename + directory fsync,
    mode 0644, BEFORE any manifest names them; a dedup hit re-verifies the
    existing bytes.  Payloads:
      * absolute  = track B's ``encode_state_blob`` (magic ``MTS1``: header
                    with fragment id, digest and entries + raw tensor bytes
                    in sorted-name order, refs AND momentum);
      * delta     = the record's CSRR bytes (named by ``delta_cid``);
      * manifest  = canonical JSON ``{format, run_id, run_epoch,
                    config_digest, roster_epoch, term, planes, indexer_cid,
                    root_hash, fragments: [{fragment_id, seq, digest,
                    record_hash, absolute: {seq, digest, cid, record_hash},
                    suffix: [ChainRecord dicts absolute.seq+1 .. seq]}],
                    apply: {csrda_apply_abi, numeric_abi, force_fresh_only}}``
                    -- itself content-addressed, and self-sufficient for a
                    hydration: install the absolute, replay the suffix.
    Clients fetch by CID only: a moved head means the manifest they hold
    names an older root and they retry from ``latest`` -- never an ACK of a
    moving pointer.  ``prepare_catchup`` is the one locked call that binds
    ``(have_seq, have_digest, want_seq, want_digest)`` to a manifest cid,
    an absolute triple and the record suffix.

    The holder materializes an absolute per fragment every K records
    (``RetentionPolicy.absolute_every``, default 1 = every boundary) and on
    demand (``ensure_absolute``).  Retention keeps every file named by the
    newest ``keep_manifests`` manifests plus the deltas newer than each
    fragment's oldest retained absolute (identical states dedup by content:
    a NOOP republishes no absolute).

    Sizes at the production geometry (24 fragments x ~22M params): one
    absolute = bf16 ref 44 MB + fp32 momentum 88 MB = ~132 MB per fragment,
    ~3.2 GB for the whole trunk; with K=1 that is written once per boundary
    (~3.7 min) on the holder's disk, so the tracker host needs ~15 MB/s of
    sustained write and ``keep_manifests`` x 3.2 GB of space.

Not in this module (design items, see the track-C report): a fenced
``latest`` flip as the single commit point with WAL recovery of a
half-published record; interprocess CAS on ``latest`` against a competing
authority; per-fragment locks (one holder lock serializes apply, encode,
fsync and GC today); replication of the static plane to every relay.

Serving (deploy item; NOT yet in ops/a0/nginx): absolutes are static files
behind nginx on every relay (materialized once by the holder, replicated),
signed with the Expert Version Log ``secure_link`` recipe
(``blob_url.secure_link_md5``, secret ``MESH_TRUNK_BLOB_SECRET`` or
``MESH_EVL_BLOB_SECRET``, base ``MESH_TRUNK_BLOB_BASE_URL`` or
``MESH_EVL_BLOB_BASE_URL``).  A partition heal is N simultaneous ~3 GB
hydrations: bound CONCURRENCY per relay (``limit_conn``), not bandwidth
(bandwidth is a target, never a cap)::

    # http {} context
    limit_conn_zone $server_addr zone=trunk_hydrate:1m;
    # inside the :9602 server block
    location ~ "^/trunk/([A-Za-z0-9._-]+)/by-cid/([0-9a-f]{64})$" {
        set $evl_secret "__EVL_BLOB_SECRET__";
        secure_link $arg_md5,$arg_expires;
        secure_link_md5 "$secure_link_expires$uri$evl_secret";
        if ($secure_link = "") { return 403; }
        if ($secure_link = "0") { return 410; }
        limit_except GET HEAD { deny all; }
        limit_conn trunk_hydrate 8;          # concurrent hydrations per relay
        alias __MESH_TRUNK_STATIC_DIR__/$1/by-cid/$2;
        default_type application/octet-stream;
        add_header Cache-Control "public, max-age=31536000, immutable";
    }
    location ~ "^/trunk/([A-Za-z0-9._-]+)/latest\\.json$" {
        ... same secure_link block ...
        alias __MESH_TRUNK_STATIC_DIR__/$1/latest.json;
        add_header Cache-Control "no-cache";
    }
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.runtime.backbone import csrda_wire
from mesh.runtime.backbone.blob_url import blob_base_url as _evl_blob_base_url
from mesh.runtime.backbone.blob_url import secure_link_md5
from mesh.runtime.canonical_root import (
    GENESIS_PREV,
    NOOP,
    UPDATE,
    Bounds,
    ChainRecord,
    GlobalRoot,
    blake,
    canonical_json,
    verify_chain,
)

__all__ = [
    "MANIFEST_FORMAT",
    "TRUNK_URI_PREFIX",
    "BY_CID_DIR",
    "LATEST_FILENAME",
    "HOLDER_OWNED_AGGREGATION_KEYS",
    "TrunkStateError",
    "TrunkForkError",
    "content_id",
    "cid_hex",
    "trunk_cid_uri",
    "trunk_latest_uri",
    "sign_trunk_url",
    "trunk_base_url",
    "default_static_dir",
    "aggregate_stats",
    "StaticPlane",
    "RetentionPolicy",
    "AbsoluteSnapshot",
    "CatchupPlan",
    "TrunkStateHolder",
]

log = logging.getLogger("mesh.trunk_state")

MANIFEST_FORMAT = "trunk-manifest-v1"
TRUNK_URI_PREFIX = "/trunk"
BY_CID_DIR = "by-cid"
LATEST_FILENAME = "latest.json"
HOLDER_OWNED_AGGREGATION_KEYS = frozenset({
    "codec", "csrda_apply_abi", "n_contrib", "result_dtype", "force_fresh_only",
    "aggregate_rms", "aggregate_max_abs", "applied_rms", "applied_max_abs", "bounds_id",
})
_HEX64 = re.compile(r"^(?:b2:)?([0-9a-f]{64})$")
_RUN_ID = re.compile(r"^(?!\.+$)[A-Za-z0-9._-]{1,64}$")   # never '.', '..', '...'


class TrunkStateError(RuntimeError):
    """A record/payload was refused. Nothing was applied or written."""


class TrunkForkError(TrunkStateError):
    """The holder halted: replica off its chain, ABI drift, or a forked record."""


# --------------------------------------------------------------------------
# content ids, URIs, signing (torch-free)
# --------------------------------------------------------------------------

def content_id(data: bytes) -> str:
    """``b2:<blake2b-256 hex>`` -- the same scheme as ``BlobStore.cid_of``."""
    return "b2:" + hashlib.blake2b(bytes(data), digest_size=32).hexdigest()


def cid_hex(cid: str) -> str:
    match = _HEX64.match(str(cid or "").strip())
    if not match:
        raise TrunkStateError(f"not a content id: {cid!r}")
    return match.group(1)


def _check_run_id(run_id: str) -> str:
    if not _RUN_ID.match(str(run_id)):
        raise TrunkStateError(f"bad run id {run_id!r}")
    return str(run_id)


def trunk_cid_uri(run_id: str, cid: str) -> str:
    return f"{TRUNK_URI_PREFIX}/{_check_run_id(run_id)}/{BY_CID_DIR}/{cid_hex(cid)}"


def trunk_latest_uri(run_id: str) -> str:
    return f"{TRUNK_URI_PREFIX}/{_check_run_id(run_id)}/{LATEST_FILENAME}"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _trunk_secret() -> str:
    return (os.environ.get("MESH_TRUNK_BLOB_SECRET", "")
            or os.environ.get("MESH_EVL_BLOB_SECRET", ""))


def trunk_base_url() -> str:
    return os.environ.get("MESH_TRUNK_BLOB_BASE_URL", "").strip().rstrip("/") or _evl_blob_base_url()


def sign_trunk_url(base_url: str, uri: str, *, secret: str | None = None,
                   ttl_s: int | None = None, now: float | None = None) -> str:
    """``<base><uri>?md5=<sig>&expires=<unix>`` with the EVL nginx
    ``secure_link_md5`` recipe, or '' when unsignable (no base / no secret)."""
    if secret is None:
        secret = _trunk_secret()
    if not base_url or not secret or not uri.startswith(TRUNK_URI_PREFIX + "/"):
        return ""
    if ttl_s is None:
        ttl_s = _env_int("MESH_EVL_BLOB_URL_TTL_S", 3600)
    expires = int(time.time() if now is None else now) + max(1, int(ttl_s))
    return f"{base_url.rstrip('/')}{uri}?md5={secure_link_md5(expires, uri, secret)}&expires={expires}"


def default_static_dir() -> str:
    return os.environ.get("MESH_TRUNK_STATIC_DIR", "").strip() or os.path.join(
        os.getcwd(), "trunk_static"
    )


# --------------------------------------------------------------------------
# aggregate statistics of a CSRR frame (torch-free; contract 1.8 bounds)
# --------------------------------------------------------------------------

def aggregate_stats(delta_bytes: bytes) -> dict:
    """Header facts + the statistics of the MEAN contribution (fresh sums /
    n_contrib, fp64): ``rms``, ``max_abs``, ``finite``.  This is the
    pre-apply firewall on the published aggregate; the applied ref change
    is measured separately by the holder after staging.  Raises
    ``TrunkStateError`` on a malformed frame."""
    try:
        result = csrda_wire.decode_result(bytes(delta_bytes))
    except csrda_wire.CsrdaWireError as exc:
        raise TrunkStateError(f"malformed delta: {exc}") from exc
    n_contrib = max(1, int(result.n_contrib))
    sq = 0.0
    count = 0
    max_abs = 0.0
    finite = bool(math.isfinite(result.sum_raw_norms))
    for key in result.keys:
        values = key.fresh.values.astype(np.float64) / n_contrib
        if not np.all(np.isfinite(values)):
            finite = False
            continue
        sq += float(np.sum(np.square(values)))
        count += int(values.size)
        max_abs = max(max_abs, float(np.max(np.abs(values))) if values.size else 0.0)
    return {
        "fragment_id": int(result.fragment_id),
        "boundary_index": int(result.boundary_index),
        "n_contrib": int(result.n_contrib),
        "contributors": tuple(int(b) for b in result.box_ids),
        "result_dtype": int(result.result_dtype),
        "sum_raw_norms": float(result.sum_raw_norms),
        "rms": math.sqrt(sq / count) if (finite and count) else float("inf"),
        "max_abs": max_abs if finite else float("inf"),
        "finite": finite,
    }


# --------------------------------------------------------------------------
# static plane (torch-free)
# --------------------------------------------------------------------------

def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_atomic(path: str, data: bytes) -> None:
    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(parent)   # the rename itself must be durable before anything names the file


class StaticPlane:
    """Per-run content-addressed static files + the ``latest.json`` pointer.
    Every payload is on disk (durably) under its cid before anything names it."""

    def __init__(self, root: str | None = None, run_id: str = "run") -> None:
        self.root = os.path.abspath(root or default_static_dir())
        self.run_id = _check_run_id(run_id)
        self.run_dir = os.path.join(self.root, self.run_id)
        self.cid_dir = os.path.join(self.run_dir, BY_CID_DIR)
        if os.path.commonpath([self.root, os.path.abspath(self.cid_dir)]) != self.root:
            raise TrunkStateError("static plane path escapes its root")
        os.makedirs(self.cid_dir, mode=0o755, exist_ok=True)
        self.metrics: dict[str, float] = {}

    def path_for(self, cid: str) -> str:
        return os.path.join(self.cid_dir, cid_hex(cid))

    def has(self, cid: str) -> bool:
        return os.path.exists(self.path_for(cid))

    def put(self, data: bytes) -> str:
        data = bytes(data)
        cid = content_id(data)
        path = self.path_for(cid)
        if os.path.exists(path):
            # A dedup hit is only a hit when the bytes on disk ARE the bytes:
            # a corrupt or torn file under the right name is rewritten.
            try:
                with open(path, "rb") as handle:
                    existing = handle.read()
            except OSError:
                existing = b""
            if existing == data:
                self.metrics["dedup_hits"] = self.metrics.get("dedup_hits", 0.0) + 1.0
                return cid
            self.metrics["dedup_rewrites"] = self.metrics.get("dedup_rewrites", 0.0) + 1.0
        _write_atomic(path, data)
        self.metrics["files"] = self.metrics.get("files", 0.0) + 1.0
        self.metrics["bytes"] = self.metrics.get("bytes", 0.0) + float(len(data))
        return cid

    def get(self, cid: str) -> bytes:
        with open(self.path_for(cid), "rb") as handle:
            data = handle.read()
        if content_id(data) != f"b2:{cid_hex(cid)}":
            raise TrunkStateError(f"static file {cid} failed content verification")
        return data

    def unlink(self, cid: str) -> bool:
        try:
            os.unlink(self.path_for(cid))
            self.metrics["unlinks"] = self.metrics.get("unlinks", 0.0) + 1.0
            return True
        except FileNotFoundError:
            return False

    @property
    def latest_path(self) -> str:
        return os.path.join(self.run_dir, LATEST_FILENAME)

    def write_latest(self, payload: Mapping[str, object]) -> None:
        _write_atomic(self.latest_path, json.dumps(dict(payload), sort_keys=True, indent=1).encode("utf-8"))

    def read_latest(self) -> dict | None:
        try:
            with open(self.latest_path, "rb") as handle:
                return json.loads(handle.read().decode("utf-8"))
        except FileNotFoundError:
            return None

    def uri_for(self, cid: str) -> str:
        return trunk_cid_uri(self.run_id, cid)

    def url_for(self, cid: str, *, base_url: str | None = None, secret: str | None = None,
                ttl_s: int | None = None, now: float | None = None) -> str:
        """Signed URL for one published payload; '' when unsignable; raises
        when the file is not on disk (never hand out a URL that 404s)."""
        if not self.has(cid):
            raise TrunkStateError(f"{cid} is not published")
        return sign_trunk_url(base_url if base_url is not None else trunk_base_url(),
                              self.uri_for(cid), secret=secret, ttl_s=ttl_s, now=now)

    def url_for_latest(self, *, base_url: str | None = None, secret: str | None = None,
                       ttl_s: int | None = None, now: float | None = None) -> str:
        return sign_trunk_url(base_url if base_url is not None else trunk_base_url(),
                              trunk_latest_uri(self.run_id), secret=secret, ttl_s=ttl_s, now=now)


@dataclass(frozen=True)
class RetentionPolicy:
    absolute_every: int = 1     # K: absolute per fragment every K records (0 = genesis + on demand)
    keep_manifests: int = 2     # files named by the newest N manifests survive

    def __post_init__(self) -> None:
        if int(self.absolute_every) < 0:
            raise TrunkStateError("absolute_every must be non-negative")
        if int(self.keep_manifests) < 1:
            raise TrunkStateError("keep_manifests must be >= 1")

    @classmethod
    def from_env(cls) -> "RetentionPolicy":
        return cls(
            absolute_every=_env_int("MESH_TRUNK_ABSOLUTE_EVERY", 1),
            keep_manifests=_env_int("MESH_TRUNK_KEEP_MANIFESTS", 2),
        )

    def is_absolute_seq(self, seq: int) -> bool:
        return seq == 0 or (self.absolute_every > 0 and seq % self.absolute_every == 0)


# --------------------------------------------------------------------------
# holder (tracker-side; torch imported at construction only)
# --------------------------------------------------------------------------

def _scalar(value) -> float | None:
    """A metric value as a float (0-dim tensors included); None otherwise."""
    if isinstance(value, (bool, int, float)):
        return float(value)
    numel = getattr(value, "numel", None)
    item = getattr(value, "item", None)
    if callable(numel) and callable(item) and numel() == 1:
        try:
            return float(item())
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


def _detached(record: ChainRecord) -> ChainRecord:
    """A copy whose nested ``aggregation`` cannot alias the stored record."""
    return ChainRecord.from_dict(json.loads(canonical_json(record.to_dict())))


@dataclass(frozen=True)
class AbsoluteSnapshot:
    fragment_id: int
    seq: int
    digest: str
    cid: str
    record_hash: str        # hash of the record that produced it ('' at genesis)
    blob: bytes             # MTS1 state blob (refs + momentum)
    root_hash: str = ""     # the GlobalRoot hash when seq is the fragment head, else ''


@dataclass(frozen=True)
class CatchupPlan:
    """One locked answer to ``(have_seq, have_digest, want_seq, want_digest)``:
    the manifest that binds it, the newest retained absolute at or below
    ``want_seq`` (install it when ``records`` is long, or when ``have``
    is behind it), and the exact record suffix ``have_seq+1 .. want_seq``
    with the delta cids to fetch."""

    fragment_id: int
    have_seq: int
    want_seq: int
    want_digest: str
    head_seq: int
    root_hash: str
    manifest_cid: str
    absolute_seq: int
    absolute_digest: str
    absolute_cid: str
    absolute_record_hash: str
    records: tuple[ChainRecord, ...]
    delta_cids: tuple[str, ...]

    @property
    def head_moved(self) -> bool:
        return self.want_seq != self.head_seq


@dataclass
class _Fragment:
    state: Any                              # trunk_client.FragmentState (head replica, owned)
    head: int
    genesis_digest: str
    chain: list = field(default_factory=list)          # ChainRecord, index seq-1
    absolutes: dict = field(default_factory=dict)      # seq -> cid (on disk)
    deltas: dict = field(default_factory=dict)         # seq -> cid (on disk)
    applied_rms: deque = field(default_factory=deque)  # last cumulative_window applied rms

    def digest_at(self, seq: int) -> str:
        return self.genesis_digest if seq == 0 else self.chain[seq - 1].post_digest

    def record_hash_at(self, seq: int) -> str:
        return "" if seq == 0 else self.chain[seq - 1].hash

    @property
    def head_digest(self) -> str:
        return self.digest_at(self.head)


class TrunkStateHolder:
    """Dense canonical replica per fragment + GlobalRoot + chain + static
    publication.  All public methods serialize on one re-entrant lock."""

    def __init__(
        self,
        run_id: str,
        states: Mapping[int, Any],
        config: Any,
        *,
        static_plane: StaticPlane | None = None,
        static_dir: str | None = None,
        run_epoch: int = 0,
        config_digest: str = "",
        roster_epoch: int = 0,
        planes: Sequence[tuple[str, int, str]] = (),
        indexer_cid: str = "",
        term: int = 0,
        bounds: Bounds | None = None,
        retention: RetentionPolicy | None = None,
        force_fresh_only: bool = False,
        allow_existing_run: bool = False,
        require_pinned_numeric_abi: bool = True,
    ) -> None:
        import torch  # noqa: F401  (the holder is the torch side; the module is not)
        from mesh.runtime import trunk_client as tc
        from mesh.runtime.coupled_sparse_rda import CSRDA_APPLY_ABI
        from mesh.tracker import roots

        run_id = _check_run_id(run_id)
        if not states or sorted(int(f) for f in states) != list(range(len(states))):
            raise TrunkStateError("states must cover dense fragment ids 0..F-1")
        self._tc = tc
        self._torch = torch
        self._roots = roots
        if require_pinned_numeric_abi or os.environ.get("MESH_TRUNK_ALLOW_UNPINNED_ABI", "0") != "1":
            self.abi = roots.require_pinned_abi()
        else:
            self.abi = roots.capture_numeric_abi()   # tests only; production never sets the env
        self.csrda_apply_abi = int(CSRDA_APPLY_ABI)
        self.run_id = run_id
        self.config = config
        self.force_fresh_only = bool(force_fresh_only)
        self.plane = static_plane or StaticPlane(static_dir, run_id)
        if self.plane.run_id != run_id:
            raise TrunkStateError("static plane belongs to another run")
        if self.plane.read_latest() is not None and not allow_existing_run:
            raise TrunkStateError(
                f"run {run_id!r} already has a published latest.json: a fresh holder would rewind it "
                "(build from certified state, or pass allow_existing_run=True deliberately)"
            )
        self.bounds = bounds
        self.retention = retention or RetentionPolicy.from_env()
        self.term = int(term)
        self.metrics: dict[str, float] = {}
        self.alarms: list[dict] = []
        self._halted: str | None = None
        self._lock = threading.RLock()
        self._frags: list[_Fragment] = []
        for fid in range(len(states)):
            st = states[fid]
            if int(st.fragment_id) != fid:
                raise TrunkStateError(f"state for slot {fid} carries fragment_id {st.fragment_id}")
            for key in st.key_order:
                ref, mom = st.references[key], st.momentum[key]
                if ref.device.type != "cpu" or mom.device.type != "cpu":
                    raise TrunkStateError(f"fragment {fid} {key!r}: replica must be CPU-resident")
                if ref.dtype not in (torch.bfloat16, torch.float32, torch.float16) or mom.dtype != torch.float32:
                    raise TrunkStateError(f"fragment {fid} {key!r}: ref {ref.dtype} / momentum {mom.dtype}")
            owned = st.clone()   # the holder OWNS its replica; callers' tensors are never aliased
            self._frags.append(_Fragment(state=owned, head=0, genesis_digest=owned.digest()))
        self._root = GlobalRoot(
            run_epoch=int(run_epoch), config_digest=str(config_digest), roster_epoch=int(roster_epoch),
            fragments=tuple((0, f.genesis_digest) for f in self._frags),
            planes=tuple(sorted((str(p), int(v), str(c)) for p, v, c in planes)),
            indexer_cid=str(indexer_cid),
        )
        self._manifests: list[tuple[str, set[str]]] = []   # (manifest cid, cids it names), oldest first
        self._manifest_cid = ""
        self._manifest: dict = {}
        for frag in self._frags:
            self._publish_absolute(frag, 0)
        self._publish_manifest()

    @classmethod
    def from_views(
        cls, run_id: str, fragment_views, references: Mapping[str, Any], momentum: Mapping[str, Any],
        config: Any, *, sensitive_names=(), **kwargs,
    ) -> "TrunkStateHolder":
        """Build the replica from host tensors the way the trainer/tracker
        slices them (``FragmentState.from_views``; ``fragment_views`` is a
        mapping or a sequence indexed by fragment id); the holder clones."""
        from mesh.runtime import trunk_client as tc
        items = fragment_views.items() if hasattr(fragment_views, "items") else enumerate(fragment_views)
        states = {
            int(fid): tc.FragmentState.from_views(
                int(fid), views, references=references, momentum=momentum, sensitive_names=sensitive_names,
            )
            for fid, views in items
        }
        return cls(run_id, states, config, **kwargs)

    # ---- introspection -------------------------------------------------

    @property
    def root(self) -> GlobalRoot:
        with self._lock:
            return self._root

    @property
    def halted(self) -> str | None:
        return self._halted

    @property
    def fragment_count(self) -> int:
        return len(self._frags)

    def head(self, fragment_id: int) -> tuple[int, str]:
        with self._lock:
            frag = self._frag(fragment_id)
            return frag.head, frag.head_digest

    def digest_at(self, fragment_id: int, seq: int) -> str:
        with self._lock:
            frag = self._frag(fragment_id)
            if not 0 <= int(seq) <= frag.head:
                raise TrunkStateError(f"seq {seq} not in [0, {frag.head}]")
            return frag.digest_at(int(seq))

    def chain(self, fragment_id: int) -> tuple[ChainRecord, ...]:
        """Detached copies: mutating a returned record cannot touch history."""
        with self._lock:
            return tuple(_detached(r) for r in self._frag(fragment_id).chain)

    def verify(self, fragment_id: int) -> None:
        """Raise unless the fragment's chain is one valid hash chain AND the
        live replica's digest is its head digest."""
        with self._lock:
            frag = self._frag(fragment_id)
            verify_chain(frag.chain)
            if frag.state.digest() != frag.head_digest:
                raise TrunkStateError(f"fragment {fragment_id}: replica digest is off the chain head")

    def state(self, fragment_id: int) -> Any:
        """A CLONE of the head replica (``FragmentState``): the canonical
        tensors never leave the holder."""
        with self._lock:
            return self._frag(fragment_id).state.clone()

    def manifest(self) -> tuple[str, dict]:
        with self._lock:
            return self._manifest_cid, json.loads(json.dumps(self._manifest))

    def report(self) -> dict:
        with self._lock:
            return {
                "run_id": self.run_id, "root_hash": self._root.hash, "halted": self._halted,
                "manifest_cid": self._manifest_cid, "numeric_abi": dict(self.abi),
                "csrda_apply_abi": self.csrda_apply_abi, "term": self.term,
                "fragments": {f.state.fragment_id: {"seq": f.head, "digest": f.head_digest,
                                                    "absolute_seqs": sorted(f.absolutes),
                                                    "delta_seqs": sorted(f.deltas)} for f in self._frags},
                "metrics": dict(self.metrics), "alarms": list(self.alarms),
            }

    def _frag(self, fragment_id: int) -> _Fragment:
        fid = int(fragment_id)
        if not 0 <= fid < len(self._frags):
            raise TrunkStateError(f"unknown fragment {fragment_id}")
        return self._frags[fid]

    def _alarm(self, kind: str, **detail) -> None:
        entry = {"kind": kind, "at": time.time(), **detail}
        self.alarms.append(entry)
        self._bump("alarms")
        log.error("trunk_state alarm %s %s", kind, json.dumps(detail, sort_keys=True, default=str))

    def _halt(self, reason: str, **detail) -> None:
        """The ONE halt path: alarm, latch, raise. Nothing is published after."""
        self._halted = reason
        self._alarm(reason, **detail)
        raise TrunkForkError(f"holder halted: {reason} {json.dumps(detail, sort_keys=True, default=str)}")

    def _bump(self, key: str, by: float = 1.0) -> None:
        self.metrics[key] = self.metrics.get(key, 0.0) + float(by)

    def _check_open(self) -> None:
        if self._halted is not None:
            raise TrunkStateError(f"holder halted: {self._halted}")

    def _check_invariants(self, frag: _Fragment) -> None:
        """Before any transition or publication: the ambient numeric ABI is
        the pinned one and the replica is exactly its chain head."""
        ambient = self._roots.capture_numeric_abi()
        if ambient != self.abi:
            self._halt("abi_drift", pinned=dict(self.abi), ambient=ambient)
        digest = frag.state.digest()
        if digest != frag.head_digest:
            self._halt("replica_off_chain", fragment_id=frag.state.fragment_id, seq=frag.head,
                       replica_digest=digest, chain_digest=frag.head_digest)

    # ---- staging: decode, verify, apply on a clone, bound ----------------

    def _stage(self, frag: _Fragment, delta_bytes: bytes) -> tuple[Any, dict]:
        """Apply ``delta_bytes`` to a CLONE of the head replica. Returns the
        clone and the aggregate/applied statistics. Refusals raise."""
        fid = frag.state.fragment_id
        seq = frag.head + 1
        stats = aggregate_stats(delta_bytes)
        if stats["fragment_id"] != fid:
            raise TrunkStateError(f"delta carries fragment {stats['fragment_id']}, expected {fid}")
        if stats["boundary_index"] != seq:
            self._alarm("boundary_seq_mismatch", fragment_id=fid, boundary_index=stats["boundary_index"], seq=seq)
            raise TrunkStateError(
                f"fragment {fid}: CSRR boundary_index {stats['boundary_index']} != record seq {seq}"
            )
        if not stats["finite"]:
            raise TrunkStateError("nonfinite aggregate")
        b = self.bounds
        if b is not None:
            if stats["n_contrib"] < b.min_quorum_owners:
                raise TrunkStateError(f"quorum: {stats['n_contrib']} contributors < {b.min_quorum_owners}")
            if stats["rms"] > b.max_aggregate_rms:
                raise TrunkStateError(f"rms_bound: aggregate {stats['rms']:.4g} > {b.max_aggregate_rms:.4g}")
            if stats["max_abs"] > b.max_aggregate_abs:
                raise TrunkStateError(f"abs_bound: aggregate {stats['max_abs']:.4g} > {b.max_aggregate_abs:.4g}")
        self._check_invariants(frag)
        staged = frag.state.clone()
        try:
            metrics = self._tc.apply_csrda_delta(
                staged, delta_bytes, config=self.config, force_fresh_only=self.force_fresh_only,
            )
        except self._tc.TrunkError as exc:
            raise TrunkStateError(f"apply refused: {exc}") from exc
        torch = self._torch
        sq = 0.0
        count = 0
        max_abs = 0.0
        finite = True
        with torch.no_grad():
            for key in staged.key_order:
                for post_t in (staged.references[key], staged.momentum[key]):
                    if not bool(torch.isfinite(post_t.float()).all()):
                        finite = False
                change = staged.references[key].double() - frag.state.references[key].double()
                sq += float(change.square().sum())
                count += int(change.numel())
                if change.numel():
                    max_abs = max(max_abs, float(change.abs().max()))
        if not finite:
            raise TrunkStateError("post-state is not finite (refused, nothing applied)")
        stats["applied_rms"] = math.sqrt(sq / count) if count else 0.0
        stats["applied_max_abs"] = max_abs
        if b is not None:
            if stats["applied_rms"] > b.max_aggregate_rms:
                raise TrunkStateError(f"rms_bound: applied {stats['applied_rms']:.4g} > {b.max_aggregate_rms:.4g}")
            if stats["applied_max_abs"] > b.max_aggregate_abs:
                raise TrunkStateError(f"abs_bound: applied {stats['applied_max_abs']:.4g} > {b.max_aggregate_abs:.4g}")
            window = list(frag.applied_rms)[-(max(1, b.cumulative_window) - 1):] + [stats["applied_rms"]]
            cumulative = math.sqrt(sum(r * r for r in window))
            if cumulative > b.max_cumulative_rms:
                raise TrunkStateError(
                    f"cumulative_bound: {cumulative:.4g} over {len(window)} records > {b.max_cumulative_rms:.4g}"
                )
        stats["apply_metrics"] = {k: s for k, v in metrics.items() if (s := _scalar(v)) is not None}
        stats["post_digest"] = staged.digest()      # hashed once; _commit reuses it
        return staged, stats

    # ---- records ---------------------------------------------------------

    def record_update(
        self, fragment_id: int, delta_bytes: bytes, *, term: int | None = None,
        contributors: Sequence[int] | None = None, offer_ids: Sequence[str] = (),
        aggregation: Mapping[str, object] | None = None,
    ) -> ChainRecord:
        """Mint and commit the next UPDATE of ``fragment_id`` from ``delta_bytes``
        (the authority path: the replica's post digest IS the record's).
        The delta is published under its cid before the record names it."""
        with self._lock:
            self._check_open()
            frag = self._frag(fragment_id)
            delta_bytes = bytes(delta_bytes)
            extra = {str(k): v for k, v in dict(aggregation or {}).items()}
            clash = sorted(set(extra) & HOLDER_OWNED_AGGREGATION_KEYS)
            if clash:
                raise TrunkStateError(f"aggregation keys are holder-owned: {clash}")
            staged, stats = self._stage(frag, delta_bytes)
            wire_contributors = tuple(sorted(set(stats["contributors"])))
            if contributors is not None and tuple(sorted(set(int(c) for c in contributors))) != wire_contributors:
                raise TrunkStateError("contributors do not match the CSRR box_ids")
            # Deterministic metadata only; holder-owned fields are bound to
            # the transition and cannot be overridden by the caller
            # (the committed round's norms feed the watchers, contract 1.9).
            agg = dict(extra)
            agg.update({
                "codec": "csrr", "csrda_apply_abi": self.csrda_apply_abi,
                "n_contrib": stats["n_contrib"], "result_dtype": stats["result_dtype"],
                "force_fresh_only": self.force_fresh_only,
                "aggregate_rms": stats["rms"], "aggregate_max_abs": stats["max_abs"],
                "applied_rms": stats["applied_rms"], "applied_max_abs": stats["applied_max_abs"],
            })
            if self.bounds is not None:
                agg["bounds_id"] = self.bounds.bounds_id
            record = ChainRecord(
                run_epoch=self._root.run_epoch, fragment_id=frag.state.fragment_id, seq=frag.head + 1,
                kind=UPDATE, term=self.term if term is None else int(term),
                prev_hash=frag.chain[-1].hash if frag.chain else GENESIS_PREV,
                base_root_hash=self._root.hash, pre_digest=frag.head_digest, post_digest=stats["post_digest"],
                delta_cid=content_id(delta_bytes), delta_digest=blake(delta_bytes),
                contributors=wire_contributors,
                offer_ids=tuple(sorted(str(o) for o in set(offer_ids))),
                aggregation=agg,
            )
            record.hash   # canonical bytes must serialize (NaN/odd values refuse HERE, before any change)
            if record.term < self.term:
                raise TrunkStateError(f"record term {record.term} < holder term {self.term}")
            self._commit(frag, record, staged, stats["post_digest"], delta_bytes)
            return _detached(record)

    def apply_record(self, record: ChainRecord, delta_bytes: bytes | None = None) -> ChainRecord:
        """Replay an externally minted record (the verifier/tracker path).
        The record must be the fragment's next, pinned to the holder's
        current root and term; the replica's post digest MUST equal
        ``record.post_digest`` -- otherwise the chain and the replica forked:
        alarm, halt, ``TrunkForkError``."""
        with self._lock:
            self._check_open()
            frag = self._frag(record.fragment_id)
            self._check_link(frag, record)
            if record.kind == NOOP:
                if delta_bytes:
                    raise TrunkStateError("a NOOP carries no delta")
                self._check_invariants(frag)
                self._commit(frag, record, frag.state, frag.head_digest, None)
                return _detached(record)
            if delta_bytes is None:
                raise TrunkStateError("an UPDATE needs its delta bytes")
            delta_bytes = bytes(delta_bytes)
            if blake(delta_bytes) != record.delta_digest:
                raise TrunkStateError("delta bytes do not match record.delta_digest")
            if record.delta_cid != content_id(delta_bytes):
                raise TrunkStateError("record.delta_cid is not the content id of the delta bytes")
            agg = dict(record.aggregation)
            if int(agg.get("csrda_apply_abi", self.csrda_apply_abi)) != self.csrda_apply_abi:
                raise TrunkStateError("record was minted under another csrda apply ABI")
            if bool(agg.get("force_fresh_only", self.force_fresh_only)) != self.force_fresh_only:
                raise TrunkStateError("record force_fresh_only differs from the holder's algebra")
            staged, stats = self._stage(frag, delta_bytes)
            if tuple(record.contributors) != tuple(sorted(set(stats["contributors"]))):
                raise TrunkStateError("record contributors are not the CSRR box_ids")
            if "n_contrib" in agg and int(agg["n_contrib"]) != stats["n_contrib"]:
                raise TrunkStateError("record n_contrib is not the CSRR's")
            post = stats["post_digest"]
            if post != record.post_digest:
                self._halt("fork", fragment_id=record.fragment_id, seq=record.seq,
                           replica_digest=post, record_digest=record.post_digest, record_hash=record.hash)
            self._commit(frag, record, staged, post, delta_bytes)
            return _detached(record)

    def record_noop(self, fragment_id: int, *, term: int | None = None, reason: str = "abandoned") -> ChainRecord:
        """An explicit NOOP consumes a seq without a transition (contract 1.1)."""
        with self._lock:
            self._check_open()
            frag = self._frag(fragment_id)
            self._check_invariants(frag)
            digest = frag.head_digest
            record = ChainRecord(
                run_epoch=self._root.run_epoch, fragment_id=frag.state.fragment_id, seq=frag.head + 1,
                kind=NOOP, term=self.term if term is None else int(term),
                prev_hash=frag.chain[-1].hash if frag.chain else GENESIS_PREV,
                base_root_hash=self._root.hash, pre_digest=digest, post_digest=digest, reason=str(reason),
            )
            if record.term < self.term:
                raise TrunkStateError(f"record term {record.term} < holder term {self.term}")
            self._commit(frag, record, frag.state, digest, None)
            return _detached(record)

    def _check_link(self, frag: _Fragment, record: ChainRecord) -> None:
        prev_hash = frag.chain[-1].hash if frag.chain else GENESIS_PREV
        if record.run_epoch != self._root.run_epoch:
            raise TrunkStateError("record run_epoch differs from the holder's")
        if record.seq != frag.head + 1:
            raise TrunkStateError(f"record seq {record.seq} is not head+1 ({frag.head + 1})")
        if record.prev_hash != prev_hash:
            raise TrunkStateError("record prev_hash does not link to the fragment head")
        if record.pre_digest != frag.head_digest:
            raise TrunkStateError("record pre_digest != replica head digest")
        if record.base_root_hash != self._root.hash:
            raise TrunkStateError("record base_root_hash is not the holder's current root")
        if record.term < self.term:
            raise TrunkStateError(f"record term {record.term} < holder term {self.term} (stale authority)")
        if record.kind == NOOP and record.post_digest != record.pre_digest:
            raise TrunkStateError("NOOP changes the digest")

    def _commit(self, frag: _Fragment, record: ChainRecord, staged: Any, staged_digest: str,
                delta_bytes: bytes | None) -> None:
        """Order: publish the delta under its cid -> advance chain/replica/
        root in memory -> publish absolute (policy) -> publish manifest ->
        flip latest -> retention.  A failure after the in-memory advance
        raises to the caller with the chain ahead of the plane; the next
        publication re-derives the plane from the chain (the chain is the
        truth, the plane is derived).  Making the latest flip the single
        transactional commit point (WAL) is a listed design item."""
        self._check_link(frag, record)
        if record.post_digest != staged_digest:
            raise TrunkStateError("post_digest is not the staged replica's digest")
        if delta_bytes is not None:
            cid = self.plane.put(delta_bytes)     # published BEFORE the log names it
            if cid != record.delta_cid:
                raise TrunkStateError("delta cid changed between record and publication")
        frag.chain.append(record)
        frag.head = record.seq
        frag.state = staged
        if delta_bytes is not None:
            frag.deltas[record.seq] = record.delta_cid
            frag.applied_rms.append(float(record.aggregation.get("applied_rms", 0.0)))
            while len(frag.applied_rms) > 1024:
                frag.applied_rms.popleft()
        self.term = max(self.term, int(record.term))
        self._root = self._root.advanced(frag.state.fragment_id, seq=record.seq, digest=record.post_digest)
        self._bump("records")
        self._bump("noops" if record.kind == NOOP else "updates")
        if self.retention.is_absolute_seq(frag.head):
            self._publish_absolute(frag, frag.head)
        self._publish_manifest()

    # ---- publication -----------------------------------------------------

    def _publish_absolute(self, frag: _Fragment, seq: int) -> str:
        if seq != frag.head:
            raise TrunkStateError("only the head replica can be encoded")
        blob = self._tc.encode_state_blob(frag.state.fragment_id, frag.state.tensors())
        cid = self.plane.put(blob)          # on disk under its cid BEFORE any manifest names it
        frag.absolutes[seq] = cid
        self._bump("absolute_bytes", len(blob))
        return cid

    def _manifest_dict(self) -> dict:
        fragments = []
        for frag in self._frags:
            abs_seq = max(s for s in frag.absolutes if s <= frag.head)
            fragments.append({
                "fragment_id": frag.state.fragment_id, "seq": frag.head, "digest": frag.head_digest,
                "record_hash": frag.record_hash_at(frag.head),
                "absolute": {"seq": abs_seq, "digest": frag.digest_at(abs_seq), "cid": frag.absolutes[abs_seq],
                             "record_hash": frag.record_hash_at(abs_seq)},
                "suffix": [r.to_dict() for r in frag.chain[abs_seq:frag.head]],
            })
        return {
            "format": MANIFEST_FORMAT, "run_id": self.run_id,
            "run_epoch": self._root.run_epoch, "config_digest": self._root.config_digest,
            "roster_epoch": self._root.roster_epoch, "term": self.term,
            "planes": [[p, v, c] for p, v, c in self._root.planes], "indexer_cid": self._root.indexer_cid,
            "root_hash": self._root.hash, "fragments": fragments,
            "apply": {"csrda_apply_abi": self.csrda_apply_abi, "numeric_abi": dict(self.abi),
                      "force_fresh_only": self.force_fresh_only},
        }

    def _publish_manifest(self) -> str:
        manifest = self._manifest_dict()
        cid = self.plane.put(canonical_json(manifest))
        named = {cid}
        for entry in manifest["fragments"]:
            named.add(entry["absolute"]["cid"])
            named |= {r["delta_cid"] for r in entry["suffix"] if r.get("delta_cid")}
        self._manifests.append((cid, named))
        self._manifests = self._manifests[-self.retention.keep_manifests:]
        self.plane.write_latest({
            "run_id": self.run_id, "manifest_cid": cid, "root_hash": self._root.hash,
            "term": self.term, "updated_at": time.time(),
        })
        self._manifest_cid, self._manifest = cid, manifest   # in-memory view follows the durable flip
        self._bump("manifests")
        self._retain()
        return cid

    def _retain(self) -> None:
        live: set[str] = set()
        for _cid, named in self._manifests:
            live |= named
        for frag in self._frags:
            retained_abs = [s for s, c in frag.absolutes.items() if c in live]
            oldest = min(retained_abs) if retained_abs else frag.head
            for seq, cid in list(frag.absolutes.items()):
                if cid not in live:
                    self.plane.unlink(cid)
                    del frag.absolutes[seq]
            for seq, cid in list(frag.deltas.items()):
                if seq > oldest or cid in live:
                    live.add(cid)
                else:
                    self.plane.unlink(cid)
                    del frag.deltas[seq]
        # stale manifests are unlinked lazily: they are the only files not in
        # `live` left under by-cid, and they are small.
        for name in os.listdir(self.plane.cid_dir):
            if len(name) == 64 and f"b2:{name}" not in live and not name.endswith(".tmp"):
                self.plane.unlink(f"b2:{name}")

    # ---- hydration inputs + URLs ----------------------------------------

    def ensure_absolute(self, fragment_id: int) -> str:
        """Publish the head replica of ``fragment_id`` now (on-demand
        absolute when K > 1); returns its cid.  Halted holders publish
        nothing."""
        with self._lock:
            self._check_open()
            frag = self._frag(fragment_id)
            if frag.head in frag.absolutes and self.plane.has(frag.absolutes[frag.head]):
                return frag.absolutes[frag.head]
            self._check_invariants(frag)
            cid = self._publish_absolute(frag, frag.head)
            self._publish_manifest()
            return cid

    def absolute_snapshot(self, fragment_id: int, seq: int | None = None) -> AbsoluteSnapshot:
        """Hydration input: the MTS1 blob (refs + momentum), its digest and
        cid.  The head is encoded (and published) on demand; older seqs
        must still be retained on disk."""
        with self._lock:
            frag = self._frag(fragment_id)
            seq = frag.head if seq is None else int(seq)
            if seq == frag.head and self._halted is None:
                cid = self.ensure_absolute(fragment_id)
            elif seq in frag.absolutes and self.plane.has(frag.absolutes[seq]):
                cid = frag.absolutes[seq]
            else:
                raise TrunkStateError(f"fragment {fragment_id}: no retained absolute at seq {seq}")
            return AbsoluteSnapshot(
                fragment_id=frag.state.fragment_id, seq=seq, digest=frag.digest_at(seq), cid=cid,
                record_hash=frag.record_hash_at(seq), blob=self.plane.get(cid),
                root_hash=self._root.hash if seq == frag.head else "",
            )

    def prepare_catchup(
        self, fragment_id: int, have_seq: int, have_digest: str, *,
        want_seq: int | None = None, want_digest: str | None = None,
    ) -> CatchupPlan:
        """Bind a catch-up request (section 11): ``have`` must be exactly on
        the chain, ``want`` (default: head) too.  Returns, under one lock,
        the manifest cid, the newest retained absolute at or below
        ``want_seq`` and the record suffix with its delta cids.  A client
        whose ``want`` is no longer the head sees ``head_moved`` and retries."""
        with self._lock:
            frag = self._frag(fragment_id)
            have_seq = int(have_seq)
            want_seq = frag.head if want_seq is None else int(want_seq)
            if not 0 <= have_seq <= want_seq <= frag.head:
                raise TrunkStateError(f"catch-up {have_seq}->{want_seq} outside [0, {frag.head}]")
            if str(have_digest) != frag.digest_at(have_seq):
                raise TrunkStateError(f"have_digest is not the chain digest at seq {have_seq} (hydrate)")
            if want_digest is not None and str(want_digest) != frag.digest_at(want_seq):
                raise TrunkStateError(f"want_digest is not the chain digest at seq {want_seq}")
            candidates = [s for s, c in frag.absolutes.items() if s <= want_seq and self.plane.has(c)]
            if not candidates:
                raise TrunkStateError("no retained absolute at or below want_seq")
            abs_seq = max(candidates)
            records = tuple(_detached(r) for r in frag.chain[have_seq:want_seq])
            return CatchupPlan(
                fragment_id=frag.state.fragment_id, have_seq=have_seq, want_seq=want_seq,
                want_digest=frag.digest_at(want_seq), head_seq=frag.head, root_hash=self._root.hash,
                manifest_cid=self._manifest_cid, absolute_seq=abs_seq, absolute_digest=frag.digest_at(abs_seq),
                absolute_cid=frag.absolutes[abs_seq], absolute_record_hash=frag.record_hash_at(abs_seq),
                records=records,
                delta_cids=tuple(r.delta_cid for r in records if r.kind == UPDATE),
            )

    def delta_bytes(self, cid: str) -> bytes:
        """A published delta by cid (verified)."""
        return self.plane.get(cid)

    def url_for_cid(self, cid: str, **kw) -> str:
        return self.plane.url_for(cid, **kw)

    def url_for_manifest(self, **kw) -> str:
        with self._lock:
            return self.plane.url_for(self._manifest_cid, **kw)

    def url_for_latest(self, **kw) -> str:
        return self.plane.url_for_latest(**kw)

    def url_for_absolute(self, fragment_id: int, seq: int | None = None, **kw) -> str:
        with self._lock:
            return self.plane.url_for(self.absolute_snapshot(fragment_id, seq).cid, **kw)
