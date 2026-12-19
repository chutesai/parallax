"""Etcd-backed canon schedule state machine for ``DataAuthority`` (grants/0).

Replaces flat tile lists with constant-size RunObject bindings (revision id + Merkle root)
and stores the entire cap-enforcing SWRR scheduler, reclaim queue, quarantine list, and
staged revision state inside etcd ``grants/0`` so leader failover and restarts preserve
exact conservation, exact revision state, and remaining-mix weights (P0-1, P1-4, P1-6).
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import resource
import threading
import time
from typing import Any, Mapping, Sequence

from mesh.control import schema as S
from mesh.data.canon_index import MmapCidx, cidx_path_for_file, read_cidx_file_root
from mesh.data.canon_schedule import (
    WEIGHT_SCALE,
    _discover_index_files,
    replan_remaining_weights,
    seam_safe_epoch_block,
    verify_manifest,
)
from mesh.data.canon_trust import (
    verify_canon_manifest,
    verify_canon_revision,
)
from mesh.data.canon_zstd import compress as zstd_compress, decompress as zstd_decompress
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

__all__ = [
    "CANON_SCHED_KEY",
    "CANON_SCHED_CHUNK_PREFIX",
    "CANON_SCHED_MAX_ROW_BYTES",
    "CANON_ACTIVE_MANIFEST_KEY",
    "CANON_PENDING_REV_KEY",
    "CanonManifestStore",
    "validate_canon_visit_interval",
    "canon_parts_from_interval",
    "compress_manifest_env",
    "decompress_manifest_env",
    "prune_canon_sched",
    "encode_canon_sched_rows",
    "decode_canon_sched_rows",
    "init_canon_sched",
    "activate_canon_revision",
    "allocate_canon_range",
    "reclaim_canon_parts",
    "record_corrupt_report",
    "quarantine_quiet_window_elapsed",
    "reset_quarantine_halt",
    "maybe_auto_reset_quarantine_halt",
]

log = logging.getLogger(__name__)

CANON_SCHED_KEY = "canon-sched"
CANON_SCHED_CHUNK_PREFIX = "canon-sched/c/"
CANON_SCHED_MAX_ROW_BYTES = 48 * 1024  # Strictly under etcd's 64 KiB txn.MAX_VALUE_BYTES
CANON_ACTIVE_MANIFEST_KEY = "canon-manifest-active"
CANON_PENDING_REV_KEY = "canon-pending-rev"

_VT_SCALE = 10**9
_VT_REBASE_THRESHOLD = 1 << 60
_MAX_RECLAIM_QUEUE = 2048
_MAX_QUARANTINED = 128
_MAX_CORRUPT_TRACKED = 64
_DEFAULT_MAX_RECLAIMS = 4

# B5 quarantine rate limiting & circuit breaker defaults:
# More than N quarantines in a rolling window HALTS grants instead of burning the corpus.
DEFAULT_QUARANTINE_WINDOW_MS = 3_600_000
DEFAULT_MAX_QUARANTINES_IN_WINDOW = 5
DEFAULT_CORRUPT_REPORT_MIN_INTERVAL_MS = 10_000
# A learner's corrupt-block report is never evidence. Only a check by the trusted side
# (the authority reading its own copy of the block against the sealed digest) quarantines a
# block or counts toward the fleet-wide halt. A report the trusted check contradicts is a
# false report: after this many the reporter's reports are refused.
DEFAULT_MAX_FALSE_CORRUPT_REPORTS = 3
# (The strikes are kept by the caller, mesh/data/grants.py report_corrupt_block: at most 4096 reporters,
# the one with the fewest strikes leaves first, so a barred reporter is not pushed out by newcomers.)
TRUSTED_BLOCK_CORRUPT = "corrupt"
TRUSTED_BLOCK_HEALTHY = "healthy"


def _require(ok: bool, status: D = D.RECORD_REJECTED, msg: str = "") -> None:
    if not ok:
        raise DynError(status, msg)


def compress_manifest_env(raw_env: bytes) -> bytes:
    """Compress a signed canon-manifest CBOR envelope for compact etcd storage (<=64 KiB)."""
    comp = zstd_compress(bytes(raw_env), level=3)
    return cbor.encode({"v": 1, "codec": "zstd", "raw_len": len(raw_env), "data": comp})


def decompress_manifest_env(blob: bytes) -> bytes:
    obj = cbor.decode(blob)
    _require(isinstance(obj, dict) and obj.get("v") == 1 and obj.get("codec") == "zstd", D.RECORD_REJECTED)
    raw = zstd_decompress(bytes(obj["data"]), expected_size=int(obj["raw_len"]))
    _require(len(raw) == int(obj["raw_len"]), D.REFUSED_DIGEST)
    return raw


def prune_canon_sched(
    sched: dict[str, Any],
    *,
    max_reclaim_queue: int | None = None,
    fail_on_overflow: bool = True,
) -> dict[str, Any]:
    """Prune unbounded/historical metadata from ``canon-sched`` in place (B4).

    - Removes quarantined units and reclaim-only (zero-reporter) entries from ``corrupt_counts``.
    - Bounds ``corrupt_counts`` to ``_MAX_CORRUPT_TRACKED`` most-recent active entries.
    - Deduplicates ``reclaim_queue`` by unit key and drops redundant ``from_range_id`` metadata.
    - Fails closed with ``REFUSED_LIMIT`` if ``reclaim_queue`` exceeds ``max_reclaim_queue``
      (never silently drops corpus blocks).
    - Caps ``quarantined`` to ``_MAX_QUARANTINED``.
    """
    rq_cap = _MAX_RECLAIM_QUEUE if max_reclaim_queue is None else max(1, int(max_reclaim_queue))
    q_list = list(sched.get("quarantined") or [])
    if len(q_list) > _MAX_QUARANTINED:
        q_list = q_list[-_MAX_QUARANTINED:]
    sched["quarantined"] = q_list
    q_set = {
        _unit_key(q["member"], q["epoch"], q["rank"], q["block_idx"])
        for q in q_list
    }

    cc_in = sched.get("corrupt_counts") or {}
    cc_clean: dict[str, dict[str, Any]] = {}
    for ukey, rec in cc_in.items():
        if ukey in q_set:
            continue
        reporters = list(rec.get("reporters") or [])
        if not reporters:
            continue
        cc_clean[ukey] = {
            "reporters": reporters[:16],
            "last_reason": str(rec.get("last_reason", ""))[:128],
            "last_ts_ms": int(rec.get("last_ts_ms", 0)),
        }
    if len(cc_clean) > _MAX_CORRUPT_TRACKED:
        ordered_cc = sorted(cc_clean.items(), key=lambda kv: (int(kv[1].get("last_ts_ms", 0)), kv[0]))
        cc_clean = dict(ordered_cc[-_MAX_CORRUPT_TRACKED:])
    sched["corrupt_counts"] = cc_clean

    rq_in = sched.get("reclaim_queue") or []
    rq_dedup: list[dict[str, Any]] = []
    seen_rq: set[str] = set()
    for u in rq_in:
        uk = _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"])
        if uk in q_set or uk in seen_rq:
            continue
        seen_rq.add(uk)
        entry = {
            "member": str(u["member"]),
            "epoch": int(u["epoch"]),
            "rank": int(u["rank"]),
            "block_idx": int(u["block_idx"]),
            "tokens": int(u["tokens"]),
            "reclaim_count": int(u.get("reclaim_count", 1)),
            "owner_pid": str(u.get("owner_pid") or ""),
            "reclaimed_at_ms": int(u.get("reclaimed_at_ms", 0)),
        }
        excl = [str(p) for p in (u.get("excluded_pids") or []) if p]
        if excl:
            entry["excluded_pids"] = excl[:16]
        rq_dedup.append(entry)
    if len(rq_dedup) > rq_cap:
        if fail_on_overflow:
            raise DynError(
                D.REFUSED_LIMIT,
                f"canon reclaim queue exceeds cap ({len(rq_dedup)}/{rq_cap}); refusing to drop corpus blocks",
            )
        rq_dedup = rq_dedup[-rq_cap:]
    sched["reclaim_queue"] = rq_dedup

    q_ts = [int(t) for t in (sched.get("quarantine_timestamps_ms") or [])]
    if len(q_ts) > 64:
        q_ts = q_ts[-64:]
    if q_ts:
        sched["quarantine_timestamps_ms"] = q_ts

    rep_ts = dict(sched.get("corrupt_report_ts_by_pid") or {})
    if len(rep_ts) > 64:
        ordered_rep = sorted(rep_ts.items(), key=lambda kv: (int(kv[1]), kv[0]))
        rep_ts = dict(ordered_rep[-64:])
    if rep_ts:
        sched["corrupt_report_ts_by_pid"] = rep_ts
    return sched


def encode_canon_sched_rows(
    sched: Mapping[str, Any],
    *,
    prev_chunks: int = 0,
    max_row_bytes: int = CANON_SCHED_MAX_ROW_BYTES,
    max_reclaim_queue: int | None = None,
    fail_on_overflow: bool = True,
    chunk_prefix: str = CANON_SCHED_CHUNK_PREFIX,
) -> tuple[bytes, dict[str, bytes], list[str]]:
    """Prune and encode ``canon-sched`` so every etcd row is strictly <= ``max_row_bytes`` (< 64 KiB).

    Returns ``(main_row_bytes, chunk_puts, chunk_deletes)``:
    - If raw CBOR <= ``max_row_bytes``: single v1 CBOR row (zero overhead, backward compatible).
    - Else zstd-compresses; if compressed fits in one row: single v2 zstd row.
    - Else splits compressed payload into ``<chunk_prefix>0..k-1`` rows each <= ``max_row_bytes``,
      storing a small v2 manifest pointer in ``canon-sched``.
    """
    cap = max(1024, min(int(max_row_bytes), 56 * 1024))
    work = cbor.decode(cbor.encode(dict(sched)))
    prune_canon_sched(work, max_reclaim_queue=max_reclaim_queue, fail_on_overflow=fail_on_overflow)
    raw = cbor.encode(work)
    if len(raw) <= cap:
        deletes = [f"{chunk_prefix}{i}" for i in range(int(prev_chunks))]
        return raw, {}, deletes

    comp = zstd_compress(raw, level=3)
    digest = hashlib.sha256(raw).digest()
    if len(comp) + 128 <= cap:
        env = cbor.encode({
            "v": 2,
            "codec": "zstd",
            "raw_len": len(raw),
            "sha256": digest,
            "data": comp,
        })
        if len(env) <= cap:
            deletes = [f"{chunk_prefix}{i}" for i in range(int(prev_chunks))]
            return env, {}, deletes

    # Multi-row zstd-chunked encoding for extreme bursts (every row <= cap < 64 KiB)
    chunk_puts: dict[str, bytes] = {}
    n_chunks = 0
    for off in range(0, len(comp), cap):
        chunk_puts[f"{chunk_prefix}{n_chunks}"] = comp[off : off + cap]
        n_chunks += 1
    meta = cbor.encode({
        "v": 2,
        "codec": "zstd-chunked",
        "raw_len": len(raw),
        "sha256": digest,
        "n_chunks": n_chunks,
    })
    deletes = [f"{chunk_prefix}{i}" for i in range(n_chunks, int(prev_chunks))]
    return meta, chunk_puts, deletes


def decode_canon_sched_rows(
    main_raw: bytes,
    chunk_loader: Any = None,
) -> tuple[dict[str, Any], int]:
    """Decode v1 raw CBOR, v2 single-row zstd, or v2 chunked ``canon-sched``.

    Returns ``(sched_dict, n_chunks)``.
    """
    obj = cbor.decode(main_raw)
    _require(isinstance(obj, dict), D.RECORD_REJECTED, "malformed canon-sched")
    codec = obj.get("codec")
    if obj.get("v") == 2 and codec == "zstd":
        raw_len = int(obj["raw_len"])
        raw = zstd_decompress(bytes(obj["data"]), expected_size=raw_len)
        _require(len(raw) == raw_len and hashlib.sha256(raw).digest() == bytes(obj["sha256"]), D.REFUSED_DIGEST)
        return cbor.decode(raw), 0
    if obj.get("v") == 2 and codec == "zstd-chunked":
        n_chunks = int(obj["n_chunks"])
        _require(n_chunks > 0 and chunk_loader is not None, D.RECORD_REJECTED, "missing canon-sched chunks")
        comp = b"".join(bytes(chunk_loader(i)) for i in range(n_chunks))
        raw_len = int(obj["raw_len"])
        raw = zstd_decompress(comp, expected_size=raw_len)
        _require(len(raw) == raw_len and hashlib.sha256(raw).digest() == bytes(obj["sha256"]), D.REFUSED_DIGEST)
        return cbor.decode(raw), n_chunks
    return obj, 0


def _unit_key(member: str, epoch: int, rank: int, block_idx: int) -> str:
    return f"{member}:{int(epoch)}:{int(rank)}:{int(block_idx)}"


def validate_canon_visit_interval(interval: Mapping[str, Any]) -> None:
    """Strictly validate a canon schedule ``visit_interval`` map inside a ``RANGE`` record."""
    _require(isinstance(interval, dict) and interval.get("kind") == "canon_range", D.RECORD_REJECTED, "not canon_range")
    req_keys = {
        "kind",
        "manifest_revision",
        "manifest_digest",
        "manifest_merkle_root",
        "member",
        "epoch",
        "rank_start",
        "rank_end",
        "block_indices",
        "part_tokens",
    }
    _require(set(interval) == req_keys, D.RECORD_REJECTED, "canon_range fields mismatch")
    S._check_scalar("manifest_revision", S.UINT, interval["manifest_revision"])
    _require(
        isinstance(interval["manifest_digest"], str) and len(interval["manifest_digest"]) == 64,
        D.RECORD_REJECTED,
        "canon_range manifest_digest",
    )
    _require(
        isinstance(interval["manifest_merkle_root"], str) and len(interval["manifest_merkle_root"]) == 64,
        D.RECORD_REJECTED,
        "canon_range manifest_merkle_root",
    )
    _require(
        isinstance(interval["member"], str) and 0 < len(interval["member"]) <= 128,
        D.RECORD_REJECTED,
        "canon_range member",
    )
    S._check_scalar("epoch", S.UINT, interval["epoch"])
    S._check_scalar("rank_start", S.UINT, interval["rank_start"])
    S._check_scalar("rank_end", S.UINT, interval["rank_end"])
    _require(interval["rank_start"] < interval["rank_end"], D.RECORD_REJECTED, "canon_range rank extent")
    bidx = interval["block_indices"]
    ptok = interval["part_tokens"]
    n = interval["rank_end"] - interval["rank_start"]
    _require(
        isinstance(bidx, list) and isinstance(ptok, list) and len(bidx) == n and len(ptok) == n,
        D.RECORD_REJECTED,
        "canon_range block_indices/part_tokens length",
    )
    for b in bidx:
        S._check_scalar("block_idx", S.UINT, b)
    for t in ptok:
        S._check_scalar("tokens", S.UINT, t)
        _require(t > 0, D.RECORD_REJECTED, "canon_range part tokens must be positive")


def canon_parts_from_interval(interval: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Deterministic part descriptors hashed into ``RANGE.tile_parts_cid``."""
    validate_canon_visit_interval(interval)
    member = str(interval["member"])
    epoch = int(interval["epoch"])
    r0 = int(interval["rank_start"])
    rev = int(interval["manifest_revision"])
    mr = str(interval["manifest_merkle_root"])
    out: list[dict[str, Any]] = []
    for i, (bidx, toks) in enumerate(zip(interval["block_indices"], interval["part_tokens"])):
        out.append(
            {
                "part": i,
                "member": member,
                "epoch": epoch,
                "rank": r0 + i,
                "block_idx": int(bidx),
                "tokens": int(toks),
                "manifest_revision": rev,
                "manifest_merkle_root": mr,
            }
        )
    return out


class _ExactBlockSizeLookup:
    """Optional read-only lookup for exact per-block ``ntok`` via ``.cidx`` mmap or sidecar."""

    def __init__(
        self,
        canon_root: Path | None,
        cidx_cache_dir: Path | None,
        *,
        max_cidx: int = 64,
        cidx_max_bytes: int | None = None,
    ):
        self.canon_root = Path(canon_root) if canon_root else None
        self.cidx_cache_dir = Path(cidx_cache_dir) if cidx_cache_dir else None
        # N1: Relays NEVER write, rebuild, or evict .cidx files inside grant RPCs; they only
        # mmap pre-existing .cidx files managed by canon-server. Keep cidx_max_bytes for compat.
        _ = cidx_max_bytes
        self._lock = threading.RLock()
        self._members: dict[str, tuple[Path, list[int], list[dict[str, Any]]]] = {}
        self._cidx: OrderedDict[tuple[str, int], MmapCidx] = OrderedDict()
        self._last_utime: dict[Path, float] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        try:
            soft_nofile, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        except (ValueError, OSError):
            soft_nofile = 1024
        if soft_nofile > 0:
            self._max_cidx = max(8, min(int(max_cidx), soft_nofile // 16))
        else:
            self._max_cidx = max(8, int(max_cidx))
        self._discovered: dict[str, tuple[str, Path, bytes, dict[str, Any]]] | None = None

    def _ensure_member(self, member: str, gen_dir_rel: str) -> tuple[Path, list[int], list[dict[str, Any]]] | None:
        if self.canon_root is None:
            return None
        with self._lock:
            hit = self._members.get(member)
            if hit is not None:
                return hit
            gdir = self.canon_root / gen_dir_rel
            if not (gdir / "index.json").is_file():
                if self._discovered is None:
                    try:
                        self._discovered = _discover_index_files(self.canon_root)
                    except Exception:
                        self._discovered = {}
                ent = self._discovered.get(member)
                if ent is None:
                    return None
                gdir = ent[1].parent
            idx = json.loads((gdir / "index.json").read_text(encoding="utf-8"))
            files = list(idx.get("files") or [])
            ends: list[int] = []
            cur = 0
            for f in files:
                cur += int(f["n_blocks"])
                ends.append(cur)
            val = (gdir, ends, files)
            self._members[member] = val
            return val

    def block_tokens(self, member: str, gen_dir_rel: str, block_idx: int) -> int | None:
        info = self._ensure_member(member, gen_dir_rel)
        if info is None:
            return None
        gdir, ends, files = info
        f_idx = bisect_right(ends, block_idx)
        if f_idx >= len(files):
            return None
        local_blk = block_idx if f_idx == 0 else block_idx - ends[f_idx - 1]
        fmeta = files[f_idx]
        s_sha = str(fmeta["sidecar_sha256"])
        key = (member, f_idx)
        touch_path: Path | None = None
        with self._lock:
            mm = self._cidx.get(key)
            if mm is not None and mm.is_unlinked():
                self._cidx.pop(key, None)
                try:
                    mm.close()
                except Exception:
                    pass
                mm = None
            if mm is not None:
                self._cidx.move_to_end(key)
                self.cache_hits += 1
                touch_path = mm.path
            elif self.cidx_cache_dir is not None:
                cpath = cidx_path_for_file(self.cidx_cache_dir, member, s_sha)
                # N1: NEVER rebuild .cidx inside a grant RPC! Only mmap an already-built
                # .cidx file managed by canon-server; on miss return None immediately so
                # grant RPCs never block on NAS reads or trigger NVMe eviction churn.
                if read_cidx_file_root(cpath, expected_sidecar_sha256=s_sha) is not None:
                    try:
                        mm = MmapCidx(cpath, expected_sidecar_sha256=s_sha)
                        self._cidx[key] = mm
                        while len(self._cidx) > self._max_cidx:
                            _, old_mm = self._cidx.popitem(last=False)
                            old_mm.close()
                        self.cache_hits += 1
                        touch_path = cpath
                    except OSError as exc:
                        self.cache_misses += 1
                        log.debug("cidx open miss in grant lookup %s: %s", cpath, exc)
                        return None
                else:
                    self.cache_misses += 1
                    if self.cache_misses % 32 == 0:
                        for ek in list(self._cidx.keys()):
                            if self._cidx[ek].is_unlinked():
                                old_mm = self._cidx.pop(ek)
                                try:
                                    old_mm.close()
                                except Exception:
                                    pass
                    return None
        if touch_path is not None:
            now_mono = time.monotonic()
            if now_mono - self._last_utime.get(touch_path, 0.0) >= 5.0:
                self._last_utime[touch_path] = now_mono
                try:
                    os.utime(touch_path, None)
                except OSError:
                    pass
        if mm is not None:
            try:
                return mm.block_ntok(local_blk)
            except Exception as exc:
                log.debug("cidx block_ntok error for %s[%d]: %s", member, block_idx, exc)
                return None
        return None

    def verify_block(self, member: str, gen_dir_rel: str, block_idx: int) -> str | None:
        """Trusted-side check of one block of the local corpus copy against its sealed digest.

        Returns ``TRUSTED_BLOCK_HEALTHY``, ``TRUSTED_BLOCK_CORRUPT``, or ``None`` when this
        host cannot check (no corpus copy, no compiled index for the file). Reads one block.
        """
        info = self._ensure_member(member, gen_dir_rel)
        if info is None:
            return None
        gdir, ends, files = info
        f_idx = bisect_right(ends, int(block_idx))
        if int(block_idx) < 0 or f_idx >= len(files):
            return None
        local_blk = int(block_idx) if f_idx == 0 else int(block_idx) - ends[f_idx - 1]
        fmeta = files[f_idx]
        s_sha = str(fmeta["sidecar_sha256"])
        located = None
        if self.cidx_cache_dir is not None:
            cpath = cidx_path_for_file(self.cidx_cache_dir, member, s_sha)
            try:
                if read_cidx_file_root(cpath, expected_sidecar_sha256=s_sha) is not None:
                    mm = MmapCidx(cpath, expected_sidecar_sha256=s_sha)
                    try:
                        byte_off, byte_len, ntok, _cls, blk_sha, _wire, _proof = mm.get_block(local_blk)
                        located = (byte_off, byte_len, ntok, bytes(blk_sha))
                    finally:
                        mm.close()
            except Exception:
                located = None
        if located is None:
            # No compiled index for this file: read the sidecar itself, after checking it
            # against the digest the member index commits to.
            try:
                side_raw = (gdir / str(fmeta["sidecar"])).read_bytes()
                if not hmac.compare_digest(hashlib.sha256(side_raw).hexdigest(), s_sha):
                    return None
                import io
                import numpy as np
                with np.load(io.BytesIO(side_raw), allow_pickle=False) as side:
                    located = (
                        int(side["blk_byte_off"][local_blk]), int(side["blk_byte_len"][local_blk]),
                        int(side["blk_ntok"][local_blk]), bytes(side["blk_sha256"][local_blk].tobytes()),
                    )
            except Exception:
                return None
        byte_off, byte_len, ntok, blk_sha = located
        try:
            fd = os.open(gdir / str(fmeta["blocks"]), os.O_RDONLY)
        except OSError:
            return None
        try:
            zraw = os.pread(fd, int(byte_len), int(byte_off))
        except OSError:
            return None
        finally:
            os.close(fd)
        if len(zraw) != int(byte_len):
            return TRUSTED_BLOCK_CORRUPT
        try:
            raw = zstd_decompress(zraw, expected_size=int(ntok) * 4)
        except Exception:
            return TRUSTED_BLOCK_CORRUPT
        if len(raw) != int(ntok) * 4 or not hmac.compare_digest(hashlib.sha256(raw).digest(), bytes(blk_sha)):
            return TRUSTED_BLOCK_CORRUPT
        return TRUSTED_BLOCK_HEALTHY

    def prune_unlinked_cidx(self) -> int:
        """Close any cached ``MmapCidx`` whose backing ``.cidx`` file was unlinked externally (N6)."""
        closed = 0
        with self._lock:
            for ek in list(self._cidx.keys()):
                if self._cidx[ek].is_unlinked():
                    old_mm = self._cidx.pop(ek)
                    try:
                        old_mm.close()
                    except Exception:
                        pass
                    closed += 1
        return closed

    def close(self) -> None:
        with self._lock:
            for mm in self._cidx.values():
                mm.close()
            self._cidx.clear()


class CanonManifestStore:
    """Verified signed canon manifest adapter compatible with ``DataAuthority`` and ``TrainerDataClient``."""

    def __init__(
        self,
        signed_manifest_env: bytes,
        control_pubkey: bytes,
        run_object: Mapping[str, Any],
        *,
        require_initial_pin: bool = True,
        canon_root: str | Path | None = None,
        cidx_cache_dir: str | Path | None = None,
    ):
        self.control_pubkey = bytes(control_pubkey)
        self.run_object = dict(run_object)
        self.raw = bytes(signed_manifest_env)
        self.cid = ids.cid(self.raw)
        self.manifest, self.verified = verify_canon_manifest(
            self.raw,
            control_pubkey=self.control_pubkey,
            run_object=self.run_object,
            require_initial_pin=require_initial_pin,
        )
        verify_manifest(self.manifest)
        self.body = dict(S.binding_of(self.run_object))
        self.revision = int(self.manifest["revision"])
        self.manifest_digest = str(self.manifest["manifest_sha256"])
        self.manifest_merkle_root = str(self.manifest["manifest_merkle_root"])
        self.members_by_name: dict[str, dict[str, Any]] = {
            str(m["member"]): dict(m) for m in self.manifest["members"]
        }
        self._size_lookup = _ExactBlockSizeLookup(
            Path(canon_root) if canon_root else None,
            Path(cidx_cache_dir) if cidx_cache_dir else None,
        )
        self.mean_fallback_count = 0

    def upgrade(self, new_signed_env: bytes) -> "CanonManifestStore":
        verify_canon_revision(
            self.manifest,
            new_signed_env,
            control_pubkey=self.control_pubkey,
            run_object=self.run_object,
        )
        return CanonManifestStore(
            new_signed_env,
            self.control_pubkey,
            self.run_object,
            require_initial_pin=False,
            canon_root=self._size_lookup.canon_root,
            cidx_cache_dir=self._size_lookup.cidx_cache_dir,
        )

    def parts(self, visit_interval: Mapping[str, Any]) -> list[dict[str, Any]]:
        return canon_parts_from_interval(visit_interval)

    def block_tokens(self, member: str, block_idx: int) -> int:
        meta = self.members_by_name[member]
        exact = self._size_lookup.block_tokens(member, str(meta["gen_dir"]), int(block_idx))
        if exact is not None and exact > 0:
            return int(exact)
        mean_tok = max(1, int(meta["tokens"]) // max(1, int(meta["train_blocks"])))
        self.mean_fallback_count += 1
        cnt = self.mean_fallback_count
        if cnt in (1, 10, 100) or cnt % 500 == 0:
            log.info(
                "CANON_BLOCK_TOKENS_MEAN_FALLBACK member=%s block_idx=%d mean_tokens=%d total_fallbacks=%d",
                member,
                int(block_idx),
                mean_tok,
                cnt,
            )
        return mean_tok

    def verify_block_trusted(self, member: str, block_idx: int) -> str | None:
        """Check one block of this host's corpus copy against the sealed digest (None: cannot check)."""
        meta = self.members_by_name.get(member)
        if meta is None:
            return None
        return self._size_lookup.verify_block(member, str(meta["gen_dir"]), int(block_idx))

    def prune_unlinked_cidx(self) -> int:
        """Close any cached ``MmapCidx`` whose backing ``.cidx`` file was unlinked externally (N6)."""
        return self._size_lookup.prune_unlinked_cidx()

    def close(self) -> None:
        self._size_lookup.close()


def _phase_vt(run_genesis_id: str, member: str, weight_int: int) -> int:
    h = hashlib.blake2b(f"{run_genesis_id}:vt:{member}".encode("utf-8"), digest_size=8).digest()
    frac = int.from_bytes(h, "little") / float(1 << 64)
    return int(frac * (_VT_SCALE // max(1, int(weight_int))))


def init_canon_sched(
    manifest: Mapping[str, Any],
    run_genesis_id: str,
    *,
    shard_id: int = 0,
    shard_count: int = 1,
) -> dict[str, Any]:
    """Initialize compact etcd ``canon-sched`` state from revision-0 signed manifest.

    When ``shard_count == 1`` (default), returns the exact legacy single-shard structure.
    When ``shard_count > 1``, assigns shard ``shard_id`` the exact disjoint rank slice
    ``[tb * shard_id // shard_count, tb * (shard_id + 1) // shard_count)`` of every
    member and an exact quota share whose sum across shards equals ``stage_quota_tokens``.
    """
    k = int(shard_count)
    s = int(shard_id)
    _require(1 <= k <= 16 and 0 <= s < k, D.RECORD_REJECTED, f"invalid grant shard {s}/{k}")
    members_state: dict[str, dict[str, Any]] = {}
    for row in manifest["members"]:
        m = str(row["member"])
        wi = int(row["weight_int"])
        quota = int(row["stage_quota_tokens"])
        tb = int(row["train_blocks"])
        pv = _phase_vt(run_genesis_id, m, wi)
        if k > 1:
            p_start = (tb * s) // k
            p_end = (tb * (s + 1)) // k
            q_s = (quota // k) + (1 if s < (quota % k) else 0)
            st: dict[str, Any] = {
                "vt": pv,
                "weight_int": wi,
                "quota_tokens": q_s,
                "allocated_tokens": 0,
                "epoch": 0,
                "perm_pos": p_start,
                "perm_start": p_start,
                "perm_end": p_end,
                "train_blocks": tb,
                "exhausted": p_start >= p_end,
            }
        else:
            st = {
                "vt": pv,
                "weight_int": wi,
                "quota_tokens": quota,
                "allocated_tokens": 0,
                "epoch": 0,
                "perm_pos": 0,
                "train_blocks": tb,
                "exhausted": False,
            }
        members_state[m] = st
    return {
        "v": 1,
        "revision": int(manifest["revision"]),
        "manifest_digest": str(manifest["manifest_sha256"]),
        "manifest_merkle_root": str(manifest["manifest_merkle_root"]),
        "global_step": 0,
        "total_allocated_tokens": 0,
        "stage_exhausted": False,
        "members": members_state,
        "reclaim_queue": [],
        "quarantined": [],
        "corrupt_counts": {},
    }


def activate_canon_revision(
    sched: Mapping[str, Any],
    new_manifest: Mapping[str, Any],
    run_genesis_id: str,
) -> dict[str, Any]:
    """Activate signed revision ``r+1`` in-place with P1-4 remaining-mix weights across ALL members.

    Computes ``remaining_quota = max(0, new_quota - current_allocated_tokens)`` and re-plans
    SWRR weights strictly proportional to remaining quotas so newly admitted members finish
    synchronously with existing members (no single-member tail).
    """
    old_members = sched["members"]
    consumed = {m: int(st["allocated_tokens"]) for m, st in old_members.items()}
    new_quotas: dict[str, int] = {}
    for row in new_manifest["members"]:
        m = str(row["member"])
        q = int(row["stage_quota_tokens"])
        # Never drop quota below what was already allocated in this stage
        new_quotas[m] = max(q, consumed.get(m, 0))
    rem_quotas, rem_weights = replan_remaining_weights(new_quotas, consumed)

    active_vts = [
        int(st["vt"])
        for m, st in old_members.items()
        if not st["exhausted"] and rem_quotas.get(m, 0) > 0
    ]
    min_vt = min(active_vts) if active_vts else 0

    new_members: dict[str, dict[str, Any]] = {}
    for row in new_manifest["members"]:
        m = str(row["member"])
        wi = int(rem_weights[m])
        quota = int(new_quotas[m])
        tb = int(row["train_blocks"])
        if m in old_members:
            prev = old_members[m]
            alloc = int(prev["allocated_tokens"])
            exhausted = alloc >= quota or rem_quotas.get(m, 0) <= 0
            # Re-anchor active VT to min_vt + deterministic phase for the new remaining-mix weights
            new_vt = min_vt + _phase_vt(run_genesis_id, f"{m}:r{new_manifest['revision']}", wi)
            new_members[m] = {
                "vt": int(new_vt),
                "weight_int": wi,
                "quota_tokens": quota,
                "allocated_tokens": alloc,
                "epoch": int(prev["epoch"]),
                "perm_pos": int(prev["perm_pos"]),
                "train_blocks": tb,
                "exhausted": bool(exhausted),
            }
        else:
            new_vt = min_vt + _phase_vt(run_genesis_id, f"{m}:r{new_manifest['revision']}", wi)
            new_members[m] = {
                "vt": int(new_vt),
                "weight_int": wi,
                "quota_tokens": quota,
                "allocated_tokens": 0,
                "epoch": 0,
                "perm_pos": 0,
                "train_blocks": tb,
                "exhausted": quota <= 0,
            }

    all_exhausted = all(st["exhausted"] for st in new_members.values())
    return {
        "v": 1,
        "revision": int(new_manifest["revision"]),
        "manifest_digest": str(new_manifest["manifest_sha256"]),
        "manifest_merkle_root": str(new_manifest["manifest_merkle_root"]),
        "global_step": int(sched["global_step"]),
        "total_allocated_tokens": int(sched["total_allocated_tokens"]),
        "stage_exhausted": bool(all_exhausted),
        "members": new_members,
        "reclaim_queue": list(sched.get("reclaim_queue") or []),
        "quarantined": list(sched.get("quarantined") or []),
        "corrupt_counts": dict(sched.get("corrupt_counts") or {}),
        **({"quarantine_timestamps_ms": list(sched["quarantine_timestamps_ms"])} if sched.get("quarantine_timestamps_ms") else {}),
        **({"quarantine_halted": bool(sched["quarantine_halted"])} if sched.get("quarantine_halted") else {}),
        **({"quarantine_halt_reason": str(sched["quarantine_halt_reason"])} if sched.get("quarantine_halt_reason") else {}),
        **({"quarantine_halted_at_ms": int(sched["quarantine_halted_at_ms"])} if sched.get("quarantine_halted_at_ms") else {}),
        **({"last_quarantine_reset": dict(sched["last_quarantine_reset"])} if sched.get("last_quarantine_reset") else {}),
        **({"corrupt_report_ts_by_pid": dict(sched["corrupt_report_ts_by_pid"])} if sched.get("corrupt_report_ts_by_pid") else {}),
    }


def _quarantined_set(sched: Mapping[str, Any]) -> set[str]:
    return {
        _unit_key(q["member"], q["epoch"], q["rank"], q["block_idx"])
        for q in (sched.get("quarantined") or [])
    }


def allocate_canon_range(
    sched: Mapping[str, Any],
    manifest_store: CanonManifestStore,
    *,
    pid: str,
    run_genesis_id: str,
    target_tokens: int,
    max_parts: int,
    max_range_tokens: int,
    max_part_tokens: int,
    lead_tokens: int,
    blocks_per_grant: int = 4,
    now_ms: int = 0,
    owner_hold_ms: int = 120_000,
    duplicate: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], int]:
    """Pure transition: allocate next canon schedule range ``(member, block_range)``.

    ``duplicate`` (sealed duplicate assignment; ``None`` = exactly as before): see
    `_duplicate_take` and `_duplicate_offer`. The same block window is then handed to a second
    learner; neither reply says so.

    Returns ``(new_sched, visit_interval, parts, total_tokens)``.
    Prefers reclaimed units owned by ``pid`` first (for exact checkpoint resume across
    incarnation supersession). Units owned by another recovering participant are held
    exclusively for ``owner_hold_ms`` before another node may take them, eliminating
    reclaim steals and 1-block duplicates during crash recovery.
    """
    new_sched = cbor.decode(cbor.encode(dict(sched)))  # deep immutable copy
    if new_sched.get("quarantine_halted"):
        reason = str(new_sched.get("quarantine_halt_reason") or "quarantine circuit breaker tripped")
        log.error("CANON_GRANTS_HALTED_QUARANTINE_BREAKER pid=%s reason=%s", pid[:12], reason)
        raise DynError(D.REFUSED_STATE, f"grants halted by quarantine circuit breaker: {reason}")
    q_set = _quarantined_set(new_sched)
    hard_cap = min(int(lead_tokens), int(max_range_tokens))
    part_limit = max(1, min(int(max_parts), int(blocks_per_grant)))

    cc = new_sched.get("corrupt_counts") or {}

    def _reclaim_eligible(u: Mapping[str, Any]) -> bool:
        ukey = _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"])
        cc_rec = cc.get(ukey)
        cc_reporters = cc_rec.get("reporters") if isinstance(cc_rec, Mapping) else (cc_rec or ())
        prior_reporters = set(cc_reporters or ()) | set(u.get("excluded_pids") or ())
        if pid in prior_reporters:
            return False
        owner = str(u.get("owner_pid") or "")
        if not owner or owner == pid:
            return True
        reclaimed_at = int(u.get("reclaimed_at_ms", 0))
        if now_ms <= 0 or reclaimed_at <= 0 or owner_hold_ms <= 0:
            return True
        return int(now_ms) >= reclaimed_at + int(owner_hold_ms)

    # 0. Sealed duplicate assignment: a window waiting for its second learner goes to this
    #    requester when it is eligible (never the first holder; see `_duplicate_take`).
    if duplicate is not None:
        took = _duplicate_take(new_sched, duplicate, pid=pid, now_ms=int(now_ms),
                               hard_cap=hard_cap, max_part_tokens=int(max_part_tokens))
        if took is not None:
            interval, total_tok = took
            return new_sched, interval, canon_parts_from_interval(interval), total_tok

    # 1. Reclaim queue first (zero lost corpus blocks on node crash/fence; exclusive owner_pid hold during recovery!)
    rq: list[dict[str, Any]] = new_sched["reclaim_queue"]
    if rq:
        # Filter out any newly quarantined units
        rq[:] = [u for u in rq if _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"]) not in q_set]
    pick_idx = None
    if rq:
        pick_idx = next((i for i, u in enumerate(rq) if u.get("owner_pid") == pid and _reclaim_eligible(u)), None)
        if pick_idx is None:
            pick_idx = next((i for i, u in enumerate(rq) if _reclaim_eligible(u)), None)
    if pick_idx is not None:
        first = rq[pick_idx]
        # Only pull contiguous ranks from the same (member, epoch) into one canon_range
        member = str(first["member"])
        epoch = int(first["epoch"])
        tok0 = int(first["tokens"])
        if tok0 <= hard_cap and tok0 <= max_part_tokens:
            chosen = [rq.pop(pick_idx)]
            total_tok = tok0
            # Greedily attach immediate next contiguous rank from reclaim_queue if present and eligible
            while len(chosen) < part_limit:
                next_rank = int(chosen[-1]["rank"]) + 1
                nxt_i = next(
                    (
                        i
                        for i, u in enumerate(rq)
                        if u["member"] == member
                        and int(u["epoch"]) == epoch
                        and int(u["rank"]) == next_rank
                        and _reclaim_eligible(u)
                        and (u.get("owner_pid") == pid or first.get("owner_pid") != pid)
                    ),
                    None,
                )
                if nxt_i is None:
                    break
                nxt_tok = int(rq[nxt_i]["tokens"])
                if nxt_tok > max_part_tokens or total_tok + nxt_tok > hard_cap or total_tok + nxt_tok > target_tokens:
                    break
                chosen.append(rq.pop(nxt_i))
                total_tok += nxt_tok

            interval = {
                "kind": "canon_range",
                "manifest_revision": int(new_sched["revision"]),
                "manifest_digest": str(new_sched["manifest_digest"]),
                "manifest_merkle_root": str(new_sched["manifest_merkle_root"]),
                "member": member,
                "epoch": epoch,
                "rank_start": int(chosen[0]["rank"]),
                "rank_end": int(chosen[-1]["rank"]) + 1,
                "block_indices": [int(u["block_idx"]) for u in chosen],
                "part_tokens": [int(u["tokens"]) for u in chosen],
            }
            parts = canon_parts_from_interval(interval)
            return new_sched, interval, parts, total_tok

    # 2. Fresh allocation via cap-enforcing SWRR
    members: dict[str, dict[str, Any]] = new_sched["members"]
    candidates = [
        (int(st["vt"]), m)
        for m, st in members.items()
        if not st["exhausted"] and int(st["allocated_tokens"]) < int(st["quota_tokens"])
    ]
    if not candidates:
        new_sched["stage_exhausted"] = True
        raise DynError(D.REFUSED_CAPACITY, "canon stage schedule exhausted")

    candidates.sort()
    _, member = candidates[0]
    st = members[member]
    tb = int(st["train_blocks"])
    perm_start = int(st.get("perm_start", 0))
    perm_end = int(st.get("perm_end", tb))
    span = max(1, perm_end - perm_start)

    epoch = int(st["epoch"])
    perm_pos = int(st["perm_pos"])
    if perm_pos < perm_start or perm_pos >= perm_end:
        perm_pos = perm_start
    # Skip any quarantined ranks at the head of this member's shard slice
    skipped = 0
    while skipped < min(span, 64):
        bidx = seam_safe_epoch_block(run_genesis_id, member, tb, epoch, perm_pos)
        if _unit_key(member, epoch, perm_pos, bidx) not in q_set:
            break
        perm_pos += 1
        if perm_pos >= perm_end:
            epoch += 1
            perm_pos = perm_start
        skipped += 1

    rank_start = perm_pos
    block_indices: list[int] = []
    part_tokens: list[int] = []
    total_tok = 0
    rem_quota = max(1, int(st["quota_tokens"]) - int(st["allocated_tokens"]))

    while len(block_indices) < part_limit and perm_pos < perm_end:
        bidx = seam_safe_epoch_block(run_genesis_id, member, tb, epoch, perm_pos)
        if _unit_key(member, epoch, perm_pos, bidx) in q_set:
            break
        tok = manifest_store.block_tokens(member, bidx)
        _require(tok <= max_part_tokens, D.REFUSED_LIMIT, f"canon block {member}[{bidx}] exceeds max_part_tokens")
        if total_tok == 0:
            # A5-08: minimum one block can exceed target_tokens, never hard_cap
            if tok > hard_cap:
                raise DynError(D.REFUSED_LEAD, f"canon block {tok} exceeds lead/range cap {hard_cap}")
        else:
            if total_tok + tok > hard_cap or total_tok + tok > target_tokens:
                break
            if total_tok >= rem_quota:
                break
        block_indices.append(int(bidx))
        part_tokens.append(int(tok))
        total_tok += int(tok)
        perm_pos += 1

    _require(bool(block_indices), D.REFUSED_LEAD, "no canon block fits lead cap")
    rank_end = perm_pos
    if perm_pos >= perm_end:
        st["epoch"] = epoch + 1
        st["perm_pos"] = perm_start
    else:
        st["epoch"] = epoch
        st["perm_pos"] = perm_pos

    st["allocated_tokens"] = int(st["allocated_tokens"]) + total_tok
    # Token-weighted virtual time advance: vt += total_tok * (VT_SCALE / weight_int).
    # With _VT_SCALE == WEIGHT_SCALE (1e9), vt is in stage-equivalent tokens (~2.5e12 at
    # end of S1, >7e6x below CBOR uint64 max even for tiny 1e-7 S1 members).
    wi = max(1, int(st["weight_int"]))
    st["vt"] = int(st["vt"]) + max(1, (total_tok * _VT_SCALE) // wi)
    if int(st["vt"]) > _VT_REBASE_THRESHOLD:
        min_vt = min(int(x["vt"]) for x in members.values())
        if min_vt > 0:
            for x in members.values():
                x["vt"] = max(0, int(x["vt"]) - min_vt)
    if int(st["allocated_tokens"]) >= int(st["quota_tokens"]):
        st["exhausted"] = True

    new_sched["global_step"] = int(new_sched["global_step"]) + 1
    new_sched["total_allocated_tokens"] = int(new_sched["total_allocated_tokens"]) + total_tok
    if all(x["exhausted"] for x in members.values()):
        new_sched["stage_exhausted"] = True

    interval = {
        "kind": "canon_range",
        "manifest_revision": int(new_sched["revision"]),
        "manifest_digest": str(new_sched["manifest_digest"]),
        "manifest_merkle_root": str(new_sched["manifest_merkle_root"]),
        "member": member,
        "epoch": epoch,
        "rank_start": int(rank_start),
        "rank_end": int(rank_end),
        "block_indices": block_indices,
        "part_tokens": part_tokens,
    }
    parts = canon_parts_from_interval(interval)
    if duplicate is not None:
        _duplicate_offer(new_sched, duplicate, interval, pid=pid, now_ms=int(now_ms), total_tok=total_tok)
    return new_sched, interval, parts, total_tok


# ---------------------------------------------------------------------------------------------
# Sealed duplicate assignment (update guards layer 4). State lives in the schedule row, which only
# the data authority and trusted hosts read:
#   dup_queue   windows drawn for a second learner and not yet handed out
#   dup_recent  the last windows that were handed out twice: [window digest, first pid, second pid, ms]
# ---------------------------------------------------------------------------------------------
_DUP_QUEUE_MAX = 16
_DUP_RECENT_MAX = 32


def duplicate_window_digest(interval: Mapping[str, Any]) -> str:
    """Digest of a block window, equal for every grant issued over the same blocks."""
    return hashlib.sha256(cbor.encode([dict(interval)])).hexdigest()[:32]


def _duplicate_draw(secret: bytes, interval: Mapping[str, Any]) -> float:
    mac = hmac.new(bytes(secret), cbor.encode(dict(interval)), hashlib.blake2b).digest()
    return (int.from_bytes(mac[:8], "little") >> 11) / float(1 << 53)


def _duplicate_offer(new_sched: dict, dup: Mapping[str, Any], interval: Mapping[str, Any], *, pid: str,
                     now_ms: int, total_tok: int) -> None:
    """After a fresh allocation: with the sealed probability, queue the window for a second learner.

    The draw is a keyed hash of the window under a secret only the authority holds, so the first
    learner cannot tell (and a retried transaction draws the same). ``rate_ppm`` is the sealed
    probability that any one grant is checked by a duplicate; a pair covers two grants, so a
    fraction q / (2 - q) of fresh windows is drawn.
    """
    q = max(0.0, min(1.0, int(dup.get("rate_ppm", 0)) / 1_000_000.0))
    if q <= 0.0:
        return
    if _duplicate_draw(bytes(dup.get("secret") or b""), interval) >= q / (2.0 - q):
        return
    dq: list = new_sched.setdefault("dup_queue", [])
    if len(dq) >= int(dup.get("max_queue", _DUP_QUEUE_MAX)):
        new_sched["dup_dropped"] = int(new_sched.get("dup_dropped", 0)) + 1
        return
    dq.append({
        "interval": dict(interval), "tokens": int(total_tok), "owner_pid": str(pid),
        "relay": str(dup.get("relay") or ""), "admitted_ms": int(dup.get("admitted_ms") or 0),
        "queued_ms": int(now_ms),
    })
    new_sched["dup_drawn"] = int(new_sched.get("dup_drawn", 0)) + 1


def _duplicate_take(new_sched: dict, dup: Mapping[str, Any], *, pid: str, now_ms: int, hard_cap: int,
                    max_part_tokens: int) -> tuple[dict[str, Any], int] | None:
    """Hand a queued window to this requester if it may be the second learner.

    The pair cannot choose each other: the second learner is whoever asks next and is eligible,
    and it is never the first holder. Where the relay that vouches a learner's session is known
    for both, the two must be vouched by different relays (the only origin the authority knows;
    no network address reaches it); when every waiting requester shares the first holder's relay
    that rule lapses after ``relay_wait_ms`` so a one-relay fleet is still checked. Among eligible
    windows the one whose first holder's admission time is farthest from the requester's is
    taken. A window nobody eligible asked for within ``hold_ms`` is dropped (counted).
    """
    dq: list = new_sched.get("dup_queue") or []
    if not dq:
        return None
    hold = int(dup.get("hold_ms", 30_000))
    relay_wait = int(dup.get("relay_wait_ms", 2_000))
    rev = int(new_sched["revision"])
    keep = []
    for u in dq:
        if (now_ms > 0 and now_ms - int(u["queued_ms"]) > hold) or int(u["interval"].get("manifest_revision", rev)) != rev:
            new_sched["dup_dropped"] = int(new_sched.get("dup_dropped", 0)) + 1
            continue
        keep.append(u)
    dq[:] = keep
    my_relay = str(dup.get("relay") or "")
    my_age = int(dup.get("admitted_ms") or 0)
    best_i, best_gap = None, -1
    for i, u in enumerate(dq):
        if str(u["owner_pid"]) == str(pid):
            continue
        if int(u["tokens"]) > hard_cap or any(int(t) > max_part_tokens for t in u["interval"]["part_tokens"]):
            continue
        same_relay = bool(my_relay) and my_relay == str(u.get("relay") or "")
        if same_relay and now_ms - int(u["queued_ms"]) < relay_wait:
            continue
        gap = abs(my_age - int(u.get("admitted_ms") or 0)) if (my_age and int(u.get("admitted_ms") or 0)) else 0
        if gap > best_gap:
            best_i, best_gap = i, gap
    if best_i is None:
        return None
    u = dq.pop(best_i)
    if not dq:
        new_sched.pop("dup_queue", None)
    interval = dict(u["interval"])
    recent: list = new_sched.setdefault("dup_recent", [])
    recent.append([duplicate_window_digest(interval), str(u["owner_pid"]), str(pid), int(now_ms)])
    del recent[:-int(dup.get("recent_max", _DUP_RECENT_MAX))]
    new_sched["dup_issued"] = int(new_sched.get("dup_issued", 0)) + 1
    # A duplicate is new work for the learner: it counts on the token clock like a fresh window
    # (it is NOT a reclaim of abandoned work). The members' corpus quotas are not charged again.
    new_sched["total_allocated_tokens"] = int(new_sched["total_allocated_tokens"]) + int(u["tokens"])
    return interval, int(u["tokens"])


def reclaim_canon_parts(
    sched: Mapping[str, Any],
    grant: Mapping[str, Any],
    completed_part_indices: set[int],
    *,
    owner_pid: str,
    max_reclaims: int = _DEFAULT_MAX_RECLAIMS,
    reclaimed_at_ms: int = 0,
    max_reclaim_queue: int | None = None,
) -> dict[str, Any]:
    """Return uncommitted parts of a fenced canon range to ``reclaim_queue``.

    Node crashes/fences are NOT block corruption (B4/B5/M3): reclaimed blocks are never
    inserted into ``corrupt_counts`` and never quarantined on reclaim count. Duplicate
    reclaims of the same unit update the existing queue entry in place. Fails closed with
    ``REFUSED_LIMIT`` if the queue is full (never silently drops corpus blocks).
    """
    _ = max_reclaims  # Kept for signature compatibility; crashes never quarantine blocks.
    rq_cap = _MAX_RECLAIM_QUEUE if max_reclaim_queue is None else max(1, int(max_reclaim_queue))
    new_sched = cbor.decode(cbor.encode(dict(sched)))
    iv = grant["visit_interval"]
    if not (isinstance(iv, dict) and iv.get("kind") == "canon_range"):
        return new_sched
    parts = canon_parts_from_interval(iv)
    rq: list[dict[str, Any]] = new_sched["reclaim_queue"]
    q_set = _quarantined_set(new_sched)
    by_ukey = {
        _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"]): idx
        for idx, u in enumerate(rq)
    }

    for p in parts:
        if p["part"] in completed_part_indices:
            continue
        ukey = _unit_key(p["member"], p["epoch"], p["rank"], p["block_idx"])
        if ukey in q_set:
            continue
        existing_idx = by_ukey.get(ukey)
        cc_rec = (new_sched.get("corrupt_counts") or {}).get(ukey)
        cc_reporters = list(cc_rec.get("reporters") or []) if isinstance(cc_rec, Mapping) else []
        if existing_idx is not None:
            rq[existing_idx]["reclaim_count"] = int(rq[existing_idx].get("reclaim_count", 1)) + 1
            rq[existing_idx]["owner_pid"] = str(owner_pid)
            rq[existing_idx]["reclaimed_at_ms"] = int(reclaimed_at_ms)
            merged_excl = list(dict.fromkeys([*(rq[existing_idx].get("excluded_pids") or []), *cc_reporters]))
            if merged_excl:
                rq[existing_idx]["excluded_pids"] = merged_excl[:16]
            continue
        if len(rq) >= rq_cap:
            raise DynError(
                D.REFUSED_LIMIT,
                f"canon reclaim queue full ({len(rq)}/{rq_cap}); refusing to drop corpus blocks",
            )
        by_ukey[ukey] = len(rq)
        entry = {
            "member": p["member"],
            "epoch": int(p["epoch"]),
            "rank": int(p["rank"]),
            "block_idx": int(p["block_idx"]),
            "tokens": int(p["tokens"]),
            "reclaim_count": 1,
            "owner_pid": str(owner_pid),
            "reclaimed_at_ms": int(reclaimed_at_ms),
        }
        if cc_reporters:
            entry["excluded_pids"] = cc_reporters[:16]
        rq.append(entry)
    return new_sched


def record_corrupt_report(
    sched: Mapping[str, Any],
    grant: Mapping[str, Any],
    part_idx: int,
    *,
    reporter_pid: str,
    reason: str,
    threshold: int = 2,
    now_ms: int = 0,
    quarantine_window_ms: int = DEFAULT_QUARANTINE_WINDOW_MS,
    max_quarantines_in_window: int = DEFAULT_MAX_QUARANTINES_IN_WINDOW,
    min_report_interval_ms: int = 0,
    max_reclaim_queue: int | None = None,
    trusted_verify: Any = None,
    false_reports: Mapping[str, int] | None = None,
    max_false_reports: int = DEFAULT_MAX_FALSE_CORRUPT_REPORTS,
) -> tuple[dict[str, Any], bool, str]:
    """Record a learner's corrupt-block report. A learner report is never evidence.

    - A reporter with ``max_false_reports`` strikes in ``false_reports`` (kept by the caller:
      the schedule row itself carries no strike state) is refused (``REFUSED_POLICY``).
    - Rate-limits per reporter when ``min_report_interval_ms > 0`` and ``now_ms > 0``.
    - The report always moves the block away from the reporter (reclaim queue, reporter
      excluded). Reports from learners, however many, never quarantine a block and never
      count toward the fleet-wide halt: ``threshold`` distinct reporters only raise the
      ``CANON_BLOCK_SUSPECT_UNVERIFIED`` operator alarm.
    - ``trusted_verify(member, block_idx)`` is the trusted side's own check of the block
      against the sealed digest. ``"corrupt"`` quarantines the block at once (loud
      ``CANON_CORRUPTION_ALARM_QUARANTINED``) and counts toward the circuit breaker;
      ``"healthy"`` makes the report false (the caller counts the strike); ``None`` (or no
      verifier) means the trusted side cannot check.
    - If more than ``max_quarantines_in_window`` trusted quarantines occur within
      ``quarantine_window_ms``, trips ``quarantine_halted = True`` (emitting
      ``CANON_QUARANTINE_CIRCUIT_BREAKER_TRIPPED``) and halts all further grants instead of
      burning the corpus.
    """
    new_sched = cbor.decode(cbor.encode(dict(sched)))
    iv = grant["visit_interval"]
    parts = canon_parts_from_interval(iv)
    _require(0 <= int(part_idx) < len(parts), D.REFUSED_BINDING, "corrupt part index out of range")
    strikes = int((false_reports or {}).get(str(reporter_pid), 0))
    if strikes >= max(1, int(max_false_reports)):
        raise DynError(
            D.REFUSED_POLICY,
            f"corrupt reports refused for {str(reporter_pid)[:12]}: {strikes} false reports",
        )

    if int(min_report_interval_ms) > 0 and int(now_ms) > 0:
        rep_ts = dict(new_sched.get("corrupt_report_ts_by_pid") or {})
        prev_ts = int(rep_ts.get(reporter_pid, 0))
        if prev_ts > 0 and (int(now_ms) - prev_ts) < int(min_report_interval_ms):
            raise DynError(
                D.RATE_LIMITED,
                f"corrupt report rate limited for {reporter_pid[:12]} ({int(now_ms) - prev_ts}ms < {int(min_report_interval_ms)}ms)",
            )
        rep_ts[str(reporter_pid)] = int(now_ms)
        new_sched["corrupt_report_ts_by_pid"] = rep_ts

    p = parts[int(part_idx)]
    ukey = _unit_key(p["member"], p["epoch"], p["rank"], p["block_idx"])
    verdict = trusted_verify(str(p["member"]), int(p["block_idx"])) if callable(trusted_verify) else None
    if verdict == TRUSTED_BLOCK_HEALTHY:
        log.error(
            "CANON_FALSE_CORRUPT_REPORT reporter=%s member=%s block_idx=%d strikes=%d/%d reason=%s",
            str(reporter_pid)[:12], p["member"], p["block_idx"],
            strikes + 1, max(1, int(max_false_reports)), str(reason)[:128],
        )
    cc: dict[str, dict[str, Any]] = new_sched["corrupt_counts"]
    rec = dict(cc.get(ukey) or {"reporters": []})
    reporters = list(rec.get("reporters") or [])
    if reporter_pid not in reporters:
        reporters.append(reporter_pid)
    rec["reporters"] = reporters[-16:]
    rec["last_reason"] = str(reason)[:128]
    rec["last_ts_ms"] = int(now_ms)
    cc[ukey] = rec

    quarantined_now = False
    q_set = _quarantined_set(new_sched)
    if verdict == TRUSTED_BLOCK_CORRUPT:
        quarantined_now = True
        newly_added = ukey not in q_set
        if newly_added and len(new_sched["quarantined"]) < _MAX_QUARANTINED:
            new_sched["quarantined"].append(
                {
                    "member": p["member"],
                    "epoch": int(p["epoch"]),
                    "rank": int(p["rank"]),
                    "block_idx": int(p["block_idx"]),
                    "reason": str(reason)[:128],
                    "reports": len(reporters),
                }
            )
        # Remove from corrupt_counts (B4 pruning) and purge from reclaim_queue
        cc.pop(ukey, None)
        new_sched["reclaim_queue"] = [
            u
            for u in new_sched["reclaim_queue"]
            if _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"]) != ukey
        ]

        # Rolling window quarantine circuit breaker (B5)
        q_ts = [int(t) for t in (new_sched.get("quarantine_timestamps_ms") or [])]
        ts_val = int(now_ms) if int(now_ms) > 0 else (q_ts[-1] + 1 if q_ts else 1)
        if newly_added:
            q_ts.append(ts_val)
        win_ms = max(1, int(quarantine_window_ms))
        if int(now_ms) > 0:
            cutoff = ts_val - win_ms
            q_ts = [t for t in q_ts if t >= cutoff]
        new_sched["quarantine_timestamps_ms"] = q_ts

        max_q = max(1, int(max_quarantines_in_window))
        log.error(
            "CANON_CORRUPTION_ALARM_QUARANTINED member=%s epoch=%d rank=%d block_idx=%d "
            "reporters=%d window_count=%d/%d reason=%s",
            p["member"],
            p["epoch"],
            p["rank"],
            p["block_idx"],
            len(reporters),
            len(q_ts),
            max_q,
            reason,
        )
        if len(q_ts) > max_q:
            halt_reason = (
                f"quarantine circuit breaker tripped: {len(q_ts)} > {max_q} quarantines in {win_ms}ms"
            )
            new_sched["quarantine_halted"] = True
            new_sched["quarantine_halt_reason"] = halt_reason
            new_sched["quarantine_halted_at_ms"] = int(ts_val)
            log.critical(
                "CANON_QUARANTINE_CIRCUIT_BREAKER_TRIPPED count=%d limit=%d window_ms=%d action=HALT_GRANTS",
                len(q_ts),
                max_q,
                win_ms,
            )
    else:
        # Not yet quarantined: return to reclaim queue for retry on another node/replica
        rq = new_sched["reclaim_queue"]
        existing_rq = next(
            (
                u
                for u in rq
                if _unit_key(u["member"], u["epoch"], u["rank"], u["block_idx"]) == ukey
            ),
            None,
        )
        rq_cap = _MAX_RECLAIM_QUEUE if max_reclaim_queue is None else max(1, int(max_reclaim_queue))
        if existing_rq is not None:
            existing_rq["owner_pid"] = ""
            existing_rq["reclaimed_at_ms"] = int(now_ms)
            existing_rq["excluded_pids"] = list(
                dict.fromkeys([*(existing_rq.get("excluded_pids") or []), *reporters])
            )[-16:]
        else:
            if len(rq) >= rq_cap:
                raise DynError(
                    D.REFUSED_LIMIT,
                    f"canon reclaim queue full ({len(rq)}/{rq_cap}) during corrupt report; refusing to drop corpus block",
                )
            rq.append(
                {
                    "member": p["member"],
                    "epoch": int(p["epoch"]),
                    "rank": int(p["rank"]),
                    "block_idx": int(p["block_idx"]),
                    "tokens": int(p["tokens"]),
                    "reclaim_count": 1,
                    "owner_pid": "",
                    "reclaimed_at_ms": int(now_ms),
                    "excluded_pids": list(reporters)[-16:],
                }
            )
        if verdict is None and len(reporters) >= max(1, int(threshold)):
            log.error(
                "CANON_BLOCK_SUSPECT_UNVERIFIED member=%s epoch=%d rank=%d block_idx=%d reporters=%d "
                "action=NONE (learner reports are not evidence; check the block on a trusted host)",
                p["member"], p["epoch"], p["rank"], p["block_idx"], len(reporters),
            )
        log.warning(
            "CANON_BLOCK_CORRUPT_REPORTED member=%s epoch=%d rank=%d block_idx=%d reporters=%d/%d reason=%s",
            p["member"],
            p["epoch"],
            p["rank"],
            p["block_idx"],
            len(reporters),
            threshold,
            reason,
        )
    return new_sched, quarantined_now, ukey


def quarantine_quiet_window_elapsed(
    sched: Mapping[str, Any],
    *,
    now_ms: int,
    quarantine_window_ms: int = DEFAULT_QUARANTINE_WINDOW_MS,
) -> tuple[bool, int]:
    """Return ``(elapsed, quiet_ms)``: True iff ``now_ms`` is strictly past the rolling window
    since both the halt timestamp and the latest recorded quarantine timestamp.
    """
    if int(now_ms) <= 0:
        return False, 0
    win_ms = max(1, int(quarantine_window_ms))
    q_ts = [int(t) for t in (sched.get("quarantine_timestamps_ms") or []) if int(t) > 0]
    halted_at = int(sched.get("quarantine_halted_at_ms") or 0)
    latest_ms = max([halted_at, *q_ts]) if (halted_at or q_ts) else 0
    if latest_ms <= 0:
        return False, 0
    quiet_ms = int(now_ms) - latest_ms
    return quiet_ms >= win_ms, max(0, quiet_ms)


def reset_quarantine_halt(
    sched: Mapping[str, Any],
    *,
    operator: str,
    reason: str,
    now_ms: int = 0,
    clear_quarantined: bool = False,
) -> dict[str, Any]:
    """Explicit logged operator reset for a tripped quarantine circuit breaker (N3).

    Clears ``quarantine_halted`` and resets the rolling window timestamps so grants resume.
    Known-bad blocks stay in ``quarantined`` unless ``clear_quarantined=True``.
    """
    op = str(operator or "").strip()
    rsn = str(reason or "").strip()
    _require(bool(op), D.REFUSED_BINDING, "operator identifier is required to reset quarantine halt")
    _require(bool(rsn), D.REFUSED_BINDING, "reason is required to reset quarantine halt")

    new_sched = cbor.decode(cbor.encode(dict(sched)))
    prev_reason = str(new_sched.get("quarantine_halt_reason") or "")
    prev_window_count = len(new_sched.get("quarantine_timestamps_ms") or [])
    new_sched["quarantine_halted"] = False
    new_sched.pop("quarantine_halt_reason", None)
    new_sched.pop("quarantine_halted_at_ms", None)
    new_sched["quarantine_timestamps_ms"] = []
    if clear_quarantined:
        new_sched["quarantined"] = []
        new_sched["corrupt_counts"] = {}
    new_sched["last_quarantine_reset"] = {
        "mode": "operator",
        "operator": op[:64],
        "reason": rsn[:128],
        "ts_ms": int(now_ms),
        "cleared_quarantined": bool(clear_quarantined),
        "prev_reason": prev_reason[:128],
    }
    log.warning(
        "CANON_QUARANTINE_HALT_OPERATOR_RESET operator=%s reason=%s clear_quarantined=%s "
        "prev_reason=%s prev_window_count=%d",
        op[:64],
        rsn[:128],
        bool(clear_quarantined),
        prev_reason[:128],
        prev_window_count,
    )
    return new_sched


def maybe_auto_reset_quarantine_halt(
    sched: Mapping[str, Any],
    *,
    now_ms: int,
    quarantine_window_ms: int = DEFAULT_QUARANTINE_WINDOW_MS,
    probe_verified: bool = False,
    probe_detail: str = "",
) -> tuple[dict[str, Any], bool]:
    """Automatic quarantine halt reset ONLY when the cause is proven cleared (N3).

    Requires BOTH:
    1. The entire rolling quarantine window has elapsed with zero new quarantines; AND
    2. An active end-to-end cryptographic verification probe passed (``probe_verified=True``).
    Never resets on elapsed time alone. Always preserves known-bad blocks in ``quarantined``.
    """
    if not sched.get("quarantine_halted"):
        return dict(sched), False
    elapsed, quiet_ms = quarantine_quiet_window_elapsed(
        sched,
        now_ms=now_ms,
        quarantine_window_ms=quarantine_window_ms,
    )
    if not elapsed or not probe_verified:
        return dict(sched), False

    detail = str(probe_detail or "verified_integrity_probe_ok").strip()[:128]
    new_sched = cbor.decode(cbor.encode(dict(sched)))
    prev_reason = str(new_sched.get("quarantine_halt_reason") or "")
    new_sched["quarantine_halted"] = False
    new_sched.pop("quarantine_halt_reason", None)
    new_sched.pop("quarantine_halted_at_ms", None)
    new_sched["quarantine_timestamps_ms"] = []
    new_sched["last_quarantine_reset"] = {
        "mode": "auto_proven_cleared",
        "operator": "auto",
        "reason": detail,
        "ts_ms": int(now_ms),
        "cleared_quarantined": False,
        "prev_reason": prev_reason[:128],
    }
    log.warning(
        "CANON_QUARANTINE_HALT_AUTO_RESET reason=%s prev_reason=%s quiet_ms=%d",
        detail,
        prev_reason[:128],
        quiet_ms,
    )
    return new_sched, True
