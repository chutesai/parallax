"""Compact mmap-backed binary sidecar index and precomputed Merkle tree (CIDX v1).

Eliminates per-block whole-sidecar reloads and Python Merkle tree rebuilds on the
canon block server (P0-4) and enables offline Mode-1 block Merkle sealing with no
online signing keys (P1-2). Never writes to the read-only NAS; all ``.cidx`` files
live in a local cache directory.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import logging
import mmap
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from mesh.data.canon_trust import (
    MerkleTree,
    block_leaf_hash,
    merkle_node,
)

log = logging.getLogger(__name__)

__all__ = [
    "CIDX_MAGIC",
    "CIDX_CACHE_STATS_FILE",
    "DEFAULT_CIDX_MAX_BYTES",
    "FULL_S1_CIDX_EST_BYTES",
    "DEFAULT_CIDX_PROTECT_WINDOW_S",
    "BLK_META_DTYPE",
    "ENTRY_WIRE_V2_DTYPE",
    "CidxDiskCache",
    "resolve_cidx_max_bytes",
    "build_cidx",
    "read_cidx_file_root",
    "MmapCidx",
    "preseal_member_cidx",
]

# S1 measurement on spark-0 (/mnt/nas/canon/.gen, 85 members, 7,897 .side.npz files,
# 69.93M blocks, 2.86B docs): full zero-rebuild .cidx set ~= 155.83 GiB (~19.7 MiB/file;
# single-file rebuild = 0.362 s for 12.66 MiB .side.npz -> 13.29 MiB .cidx).
# Full zero-rebuild budget (recommended when placed on a dedicated second volume):
FULL_S1_CIDX_EST_BYTES = 160 * (1 << 30)
# Single-volume spark-0 NVMe default (64 GiB holds ~3,250 active files / ~41% of S1 while
# leaving >= 100 GiB free on spark-0's 164 GiB available root NVMe for etcd/relays/ckpts).
DEFAULT_CIDX_MAX_BYTES = 64 * (1 << 30)
# Grant-window recency protection: avoid evicting entries touched within the active grant window.
DEFAULT_CIDX_PROTECT_WINDOW_S = 300.0
CIDX_CACHE_STATS_FILE = ".cidx_cache_stats.json"

CIDX_MAGIC = b"CIDX\x01\x00\x00\x00"
# Header (96 bytes):
#   8s  magic
#   I   n_blocks
#   Q   n_entries
#   I   merkle_nodes
#   I   n_levels
#   32s sidecar_sha256
#   32s file_root
#   I   reserved0
_HEADER_STRUCT = struct.Struct("<8sIQII32s32sI")
assert _HEADER_STRUCT.size == 96

BLK_META_DTYPE = np.dtype(
    [
        ("byte_off", "<u8"),
        ("byte_len", "<u8"),
        ("ntok", "<u4"),
        ("blk_class", "<u4"),
        ("sha256", "u1", (32,)),
        ("entry_start", "<u8"),
        ("entry_end", "<u8"),
    ]
)
assert BLK_META_DTYPE.itemsize == 72

ENTRY_WIRE_V2_DTYPE = np.dtype(
    [
        ("gid", "<u8"),
        ("family", "<u8"),
        ("off", "<u4"),
        ("len", "<u4"),
        ("chunk", "<u4"),
        ("nchunks", "<u4"),
        ("mult", "<u4"),
        ("label", "<u4"),
        ("eos", "u1"),
        ("pad0", "u1"),
        ("flags", "<u2"),
        ("reserved", "<u4"),
    ]
)
assert ENTRY_WIRE_V2_DTYPE.itemsize == 48


def _level_sizes(n_blocks: int) -> list[int]:
    if n_blocks <= 0:
        return []
    sizes = [n_blocks]
    cur = n_blocks
    while cur > 1:
        cur = (cur + 1) // 2
        sizes.append(cur)
    return sizes


def build_cidx(
    sidecar_path: str | Path,
    out_cidx_path: str | Path,
    *,
    expected_sidecar_sha256: str | None = None,
) -> bytes:
    """Compile one read-only ``.side.npz`` into an atomic mmap-ready ``.cidx`` file.

    Returns the 32-byte ``file_root`` (identical to ``compute_sidecar_block_merkle``).
    """
    sc_path = Path(sidecar_path)
    out_path = Path(out_cidx_path)

    # Single-pass NAS read: read .side.npz once, drop page cache, verify SHA-256, and load from memory
    # (cuts NAS read traffic in half vs hash+reopen and eliminates TOCTOU).
    with sc_path.open("rb") as fh:
        raw_sidecar = fh.read()
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    actual_sha = hashlib.sha256(raw_sidecar).digest()
    if expected_sidecar_sha256 and actual_sha.hex() != expected_sidecar_sha256:
        raise ValueError(
            f"sidecar sha256 mismatch for {sc_path}: "
            f"{actual_sha.hex()[:16]} != {expected_sidecar_sha256[:16]}"
        )

    with np.load(io.BytesIO(raw_sidecar), allow_pickle=False) as z:
        blk_byte_off = np.ascontiguousarray(z["blk_byte_off"], dtype=np.uint64)
        blk_byte_len = np.ascontiguousarray(z["blk_byte_len"], dtype=np.uint64)
        blk_ntok = np.ascontiguousarray(z["blk_ntok"], dtype=np.uint32)
        blk_sha = np.ascontiguousarray(z["blk_sha256"], dtype=np.uint8)
        blk_class = (
            np.ascontiguousarray(z["blk_class"], dtype=np.uint32)
            if "blk_class" in z
            else np.zeros(blk_ntok.size, dtype=np.uint32)
        )
        blk_entry = np.ascontiguousarray(z["blk_entry"], dtype=np.uint64)
        n_blocks = int(blk_ntok.size)
        n_entries = int(blk_entry[-1]) if blk_entry.size else 0

        blk_meta = np.zeros(n_blocks, dtype=BLK_META_DTYPE)
        if n_blocks:
            blk_meta["byte_off"] = blk_byte_off
            blk_meta["byte_len"] = blk_byte_len
            blk_meta["ntok"] = blk_ntok
            blk_meta["blk_class"] = blk_class
            blk_meta["sha256"] = blk_sha
            blk_meta["entry_start"] = blk_entry[:-1]
            blk_meta["entry_end"] = blk_entry[1:]

        wire = np.zeros(n_entries, dtype=ENTRY_WIRE_V2_DTYPE)
        if n_entries:
            wire["gid"] = z["e_gid"]
            wire["family"] = z["e_family"] if "e_family" in z else z["e_gid"]
            wire["off"] = z["e_off"]
            wire["len"] = z["e_len"]
            wire["chunk"] = z["e_chunk"]
            wire["nchunks"] = z["e_nchunks"]
            wire["mult"] = z["e_mult"] if "e_mult" in z else 1
            wire["label"] = z["e_label"] if "e_label" in z else 0
            wire["eos"] = z["e_eos"]
            wire["flags"] = z["e_flags"] if "e_flags" in z else 0

    if n_blocks <= 0:
        raise ValueError(f"sidecar {sc_path} has 0 blocks")

    wire_mv = memoryview(wire.view(np.uint8))
    esize = ENTRY_WIRE_V2_DTYPE.itemsize
    leaves: list[bytes] = []
    for b in range(n_blocks):
        e0 = int(blk_entry[b])
        e1 = int(blk_entry[b + 1])
        leaves.append(
            block_leaf_hash(
                int(blk_ntok[b]),
                bytes(blk_sha[b].tobytes()),
                int(blk_class[b]),
                wire_mv[e0 * esize : e1 * esize],
            )
        )

    levels: list[list[bytes]] = [leaves]
    cur = leaves
    while len(cur) > 1:
        nxt: list[bytes] = []
        n_cur = len(cur)
        for i in range(0, n_cur, 2):
            left = cur[i]
            right = cur[i + 1] if i + 1 < n_cur else left
            nxt.append(merkle_node(left, right))
        levels.append(nxt)
        cur = nxt

    file_root = cur[0]
    merkle_nodes = sum(len(lvl) for lvl in levels)
    merkle_blob = b"".join(b"".join(lvl) for lvl in levels)

    header = _HEADER_STRUCT.pack(
        CIDX_MAGIC,
        n_blocks,
        n_entries,
        merkle_nodes,
        len(levels),
        actual_sha,
        file_root,
        0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(blk_meta.tobytes())
        fh.write(merkle_blob)
        fh.write(wire.tobytes())
        fh.flush()
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    tmp.replace(out_path)
    return file_root


def read_cidx_file_root(
    cidx_path: str | Path,
    *,
    expected_sidecar_sha256: str | None = None,
) -> bytes | None:
    """Fast 96-byte header check returning ``file_root`` if valid and matching ``sidecar_sha256``."""
    p = Path(cidx_path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            hdr = fh.read(_HEADER_STRUCT.size)
        if len(hdr) != _HEADER_STRUCT.size:
            return None
        magic, n_blocks, n_entries, merkle_nodes, n_levels, sc_sha, file_root, _ = _HEADER_STRUCT.unpack(hdr)
        if magic != CIDX_MAGIC or n_blocks <= 0:
            return None
        if expected_sidecar_sha256 and sc_sha.hex() != expected_sidecar_sha256:
            return None
        expected_size = (
            _HEADER_STRUCT.size
            + n_blocks * BLK_META_DTYPE.itemsize
            + merkle_nodes * 32
            + n_entries * ENTRY_WIRE_V2_DTYPE.itemsize
        )
        if p.stat().st_size != expected_size:
            return None
        return file_root
    except OSError:
        return None


class MmapCidx:
    """Zero-copy read-only mmap view over a compiled ``.cidx`` file.

    Thread-safe for concurrent ``get_block(local_blk)`` calls across worker threads/coroutines.
    """

    def __init__(self, cidx_path: str | Path, *, expected_sidecar_sha256: str | None = None):
        self.path = Path(cidx_path)
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._inode: tuple[int, int] | None = None
        fd = os.open(self.path, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            if st.st_size < _HEADER_STRUCT.size:
                raise ValueError(f"truncated cidx file: {self.path}")
            self._inode = (int(st.st_dev), int(st.st_ino))
            self._mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            self.close()
            raise
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            magic, n_blocks, n_entries, merkle_nodes, n_levels, sc_sha, file_root, _ = _HEADER_STRUCT.unpack_from(
                self._mm, 0
            )
            if magic != CIDX_MAGIC:
                raise ValueError(f"bad cidx magic in {self.path}")
            if expected_sidecar_sha256 and sc_sha.hex() != expected_sidecar_sha256:
                raise ValueError(f"cidx sidecar_sha256 mismatch in {self.path}")
            self.n_blocks = int(n_blocks)
            self.n_entries = int(n_entries)
            self.sidecar_sha256 = sc_sha
            self.file_root = file_root

            meta_off = _HEADER_STRUCT.size
            meta_bytes = self.n_blocks * BLK_META_DTYPE.itemsize
            merkle_off = meta_off + meta_bytes
            merkle_bytes = int(merkle_nodes) * 32
            wire_off = merkle_off + merkle_bytes
            wire_bytes = self.n_entries * ENTRY_WIRE_V2_DTYPE.itemsize
            if wire_off + wire_bytes != st.st_size:
                raise ValueError(f"cidx size mismatch in {self.path}: {st.st_size} != {wire_off + wire_bytes}")

            self._meta_off = meta_off
            self._merkle_off = merkle_off
            self._wire_off = wire_off
            self._level_sizes = _level_sizes(self.n_blocks)
            if len(self._level_sizes) != n_levels or sum(self._level_sizes) != merkle_nodes:
                raise ValueError(f"corrupt merkle level layout in {self.path}")
            self._level_offsets: list[int] = []
            off = merkle_off
            for sz in self._level_sizes:
                self._level_offsets.append(off)
                off += sz * 32
        except Exception:
            self.close()
            raise

    def is_unlinked(self) -> bool:
        """Return True if the backing ``.cidx`` file was unlinked or replaced by another inode."""
        if self._mm is None:
            return True
        try:
            st = self.path.stat()
            return self._inode is not None and (int(st.st_dev), int(st.st_ino)) != self._inode
        except OSError:
            return True

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._fd = None

    def get_block(self, local_blk: int) -> tuple[int, int, int, int, bytes, bytes, list[bytes]]:
        """Return ``(byte_off, byte_len, ntok, blk_class, blk_sha256, entries_wire, file_proof)``."""
        if not (0 <= local_blk < self.n_blocks):
            raise IndexError(f"local_blk {local_blk} out of range [0, {self.n_blocks})")
        mm = self._mm
        if mm is None:
            raise RuntimeError("MmapCidx is closed")
        off = self._meta_off + local_blk * 72
        byte_off, byte_len, ntok, blk_class, blk_sha, e0, e1 = struct.unpack_from("<QQII32sQQ", mm, off)
        w0 = self._wire_off + e0 * 48
        w1 = self._wire_off + e1 * 48
        entries_wire = bytes(mm[w0:w1])

        proof: list[bytes] = []
        idx = local_blk
        for lvl_i in range(len(self._level_sizes) - 1):
            lvl_sz = self._level_sizes[lvl_i]
            sib = idx ^ 1
            if sib >= lvl_sz:
                sib = idx
            poff = self._level_offsets[lvl_i] + sib * 32
            proof.append(bytes(mm[poff : poff + 32]))
            idx >>= 1
        return int(byte_off), int(byte_len), int(ntok), int(blk_class), blk_sha, entries_wire, proof

    def block_ntok(self, local_blk: int) -> int:
        if not (0 <= local_blk < self.n_blocks):
            raise IndexError(f"local_blk {local_blk} out of range [0, {self.n_blocks})")
        mm = self._mm
        if mm is None:
            raise RuntimeError("MmapCidx is closed")
        off = self._meta_off + local_blk * 72 + 16
        return int(struct.unpack_from("<I", mm, off)[0])


def cidx_path_for_file(cache_dir: Path, member: str, sidecar_sha256: str) -> Path:
    return cache_dir / "cidx" / member / f"{sidecar_sha256}.cidx"


def preseal_member_cidx(
    gen_dir: Path,
    index_meta: Mapping[str, Any],
    cache_dir: Path,
    *,
    workers: int = 8,
) -> tuple[bytes, list[bytes]]:
    """Build (or reuse) ``.cidx`` files for every file in a member in parallel.

    Returns ``(blocks_merkle_root, file_roots)``. Read-only on ``gen_dir``.
    """
    member = str(index_meta["member"])
    files = index_meta.get("files") or []
    if not files:
        raise ValueError(f"member {member!r} has no files")

    file_roots: list[bytes | None] = [None] * len(files)
    todo: list[tuple[int, Path, Path, str]] = []
    for idx, f in enumerate(files):
        s_sha = str(f["sidecar_sha256"])
        cpath = cidx_path_for_file(cache_dir, member, s_sha)
        existing = read_cidx_file_root(cpath, expected_sidecar_sha256=s_sha)
        if existing is not None:
            file_roots[idx] = existing
        else:
            todo.append((idx, gen_dir / str(f["sidecar"]), cpath, s_sha))

    if todo:
        n_workers = max(1, min(int(workers), len(todo)))
        if n_workers == 1:
            for idx, sc_p, c_p, s_sha in todo:
                file_roots[idx] = build_cidx(sc_p, c_p, expected_sidecar_sha256=s_sha)
        else:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="cidx-seal") as pool:
                futs = {
                    pool.submit(build_cidx, sc_p, c_p, expected_sidecar_sha256=s_sha): idx
                    for idx, sc_p, c_p, s_sha in todo
                }
                for fut in as_completed(futs):
                    file_roots[futs[fut]] = fut.result()

    roots_bytes = [r for r in file_roots if r is not None]
    assert len(roots_bytes) == len(files)
    return MerkleTree(roots_bytes).root, roots_bytes


def resolve_cidx_max_bytes(cidx_max_bytes: int | None = None) -> int:
    """Resolve the on-disk ``.cidx`` cache byte cap (explicit arg > env > 40 GiB default)."""
    if cidx_max_bytes is not None:
        return max(1, int(cidx_max_bytes))
    raw_env = os.environ.get("MESH_CANON_CIDX_MAX_BYTES") or os.environ.get("CANON_CIDX_MAX_BYTES")
    if raw_env:
        try:
            val = int(raw_env.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_CIDX_MAX_BYTES


class CidxDiskCache:
    """Thread-safe, multi-process-aware bounded on-disk LRU manager for ``*.cidx`` files.

    - Bounds total ``*.cidx`` bytes under ``cache_dir`` to ``max_bytes`` (default 40 GiB).
    - Never touches ``*.file_roots.json`` Mode-1 seal caches (~1.1 MiB total for S1).
    - Uses in-process nanosecond recency combined with file ``st_mtime_ns`` (updated via
      ``os.utime``) so LRU eviction is accurate both within one process and across
      sibling origin/relay processes sharing the same cache directory.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        max_bytes: int | None = None,
        utime_min_interval_s: float = 1.0,
        min_protect_age_s: float = DEFAULT_CIDX_PROTECT_WINDOW_S,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = resolve_cidx_max_bytes(max_bytes)
        self._utime_min_interval_s = float(utime_min_interval_s)
        self._min_protect_age_s = max(0.0, float(min_protect_age_s))
        self._lock = threading.Lock()
        self._entries: OrderedDict[Path, tuple[int, int]] = OrderedDict()  # path -> (size, touch_ns)
        self._last_utime: dict[Path, float] = {}
        self._total_bytes = 0
        self.evictions = 0
        self.thrash_evictions = 0
        self._rescan_locked()
        self._evict_locked(protect=set())
        self._write_stats_locked()

    def _write_stats_locked(self) -> None:
        """Atomically persist current cache size so external watchers read it in O(1) without walking."""
        stats_path = self.cache_dir / CIDX_CACHE_STATS_FILE
        tmp_path = self.cache_dir / f".cidx_cache_stats.{os.getpid()}.{threading.get_ident()}.tmp"
        payload = {
            "cidx_disk_bytes": int(self._total_bytes),
            "cidx_disk_max_bytes": int(self.max_bytes),
            "cidx_disk_files": len(self._entries),
            "cidx_disk_evictions": int(self.evictions),
            "cidx_disk_thrash_evictions": int(self.thrash_evictions),
            "updated_s": round(time.time(), 3),
        }
        try:
            tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_path, stats_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _rescan_locked(self) -> None:
        found: list[tuple[int, Path, int]] = []
        for p in self.cache_dir.rglob("*.cidx"):
            try:
                st = p.stat()
            except OSError:
                continue
            prev = self._entries.get(p)
            touch_ns = max(st.st_mtime_ns, prev[1] if prev is not None else 0)
            found.append((touch_ns, p, int(st.st_size)))
        found.sort(key=lambda item: (item[0], str(item[1])))
        self._entries.clear()
        total = 0
        for touch_ns, p, sz in found:
            self._entries[p] = (sz, touch_ns)
            total += sz
        self._total_bytes = total

    def touch(self, path: str | Path) -> None:
        p = Path(path)
        now_ns = time.time_ns()
        now_mono = time.monotonic()
        need_utime = False
        with self._lock:
            cur = self._entries.get(p)
            if cur is None:
                try:
                    sz = int(p.stat().st_size)
                except OSError:
                    return
                self._entries[p] = (sz, now_ns)
                self._total_bytes += sz
            else:
                self._entries[p] = (cur[0], max(cur[1] + 1, now_ns))
                self._entries.move_to_end(p)
            last_u = self._last_utime.get(p, 0.0)
            if now_mono - last_u >= self._utime_min_interval_s:
                self._last_utime[p] = now_mono
                need_utime = True
        if need_utime:
            try:
                os.utime(p, None)
            except OSError:
                pass

    def _evict_locked(self, *, protect: set[Path], force_rescan: bool = False) -> list[Path]:
        evicted: list[Path] = []
        if not force_rescan and self._total_bytes <= self.max_bytes:
            return evicted
        lock_path = self.cache_dir / ".cidx_cache.lock"
        lock_fh = None
        try:
            lock_fh = open(lock_path, "a+b")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            if lock_fh is not None:
                try:
                    lock_fh.close()
                except OSError:
                    pass
                lock_fh = None
        try:
            # Always rescan under the directory lock so multi-process writers see the true directory total (N5).
            self._rescan_locked()
            if self._total_bytes <= self.max_bytes:
                return evicted
            cutoff_ns = (
                time.time_ns() - int(self._min_protect_age_s * 1_000_000_000)
                if self._min_protect_age_s > 0.0
                else (1 << 63)
            )
            # Sort candidates by touch_ns ascending (oldest first).
            # Pass 1: evict ONLY entries outside the grant-window protection age so active
            # grant-window working sets never thrash.
            ordered = sorted(self._entries.items(), key=lambda kv: (kv[1][1], str(kv[0])))
            hot_candidates: list[tuple[Path, int, int]] = []
            for p, (sz, tns) in ordered:
                if self._total_bytes <= self.max_bytes:
                    break
                if p in protect:
                    continue
                if len(self._entries) <= 1:
                    break
                if tns >= cutoff_ns:
                    hot_candidates.append((p, sz, tns))
                    continue
                self._entries.pop(p, None)
                self._last_utime.pop(p, None)
                self._total_bytes = max(0, self._total_bytes - sz)
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                evicted.append(p)
                self.evictions += 1

            # Pass 2: if still above the hard disk ceiling after evicting all stale entries,
            # evict oldest hot entries to honor max_bytes and emit a loud thrash warning so
            # operators know to size --cidx-max-bytes for the active grant window.
            thrash_this_pass = 0
            if self._total_bytes > self.max_bytes and hot_candidates:
                for p, sz, _tns in hot_candidates:
                    if self._total_bytes <= self.max_bytes:
                        break
                    if p in protect or len(self._entries) <= 1:
                        break
                    self._entries.pop(p, None)
                    self._last_utime.pop(p, None)
                    self._total_bytes = max(0, self._total_bytes - sz)
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    evicted.append(p)
                    self.evictions += 1
                    self.thrash_evictions += 1
                    thrash_this_pass += 1
                if thrash_this_pass > 0:
                    log.warning(
                        "CIDX_CACHE_THRASH_WARNING evicted_hot=%d protect_window_s=%.0f "
                        "disk_bytes=%d max_bytes=%d total_thrash_evictions=%d "
                        "hint=raise_cidx_max_bytes_for_active_grant_window",
                        thrash_this_pass,
                        self._min_protect_age_s,
                        self._total_bytes,
                        self.max_bytes,
                        self.thrash_evictions,
                    )
            if evicted:
                log.info(
                    "CIDX_CACHE_EVICT count=%d thrash=%d remaining_files=%d disk_bytes=%d max_bytes=%d total_evictions=%d",
                    len(evicted),
                    thrash_this_pass,
                    len(self._entries),
                    self._total_bytes,
                    self.max_bytes,
                    self.evictions,
                )
            return evicted
        finally:
            if lock_fh is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    lock_fh.close()
                except OSError:
                    pass

    def record_written(self, path: str | Path, *, protect: Iterable[Path] = ()) -> list[Path]:
        p = Path(path)
        prot = {Path(x) for x in protect}
        prot.add(p)
        try:
            sz = int(p.stat().st_size)
        except OSError:
            return []
        now_ns = time.time_ns()
        with self._lock:
            old = self._entries.pop(p, None)
            if old is not None:
                self._total_bytes = max(0, self._total_bytes - old[0])
            self._entries[p] = (sz, now_ns)
            self._total_bytes += sz
            self._last_utime[p] = time.monotonic()
            evicted = self._evict_locked(protect=prot, force_rescan=True)
            self._write_stats_locked()
            return evicted

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "cidx_disk_bytes": int(self._total_bytes),
                "cidx_disk_max_bytes": int(self.max_bytes),
                "cidx_disk_files": len(self._entries),
                "cidx_disk_evictions": int(self.evictions),
                "cidx_disk_thrash_evictions": int(self.thrash_evictions),
                "cidx_protect_window_s": float(self._min_protect_age_s),
            }
