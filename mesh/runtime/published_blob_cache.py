"""Content-addressed cache of verified published blobs for checkpoint-free learners.

This cache holds ONLY immutable, content-addressed published artifacts (genesis export blobs,
published trunk absolutes and update deltas, and published expert version payloads). It NEVER
stores private learner training state (no optimizer moments, no error-feedback residuals, no
adapters, no data cursors, no pending offers, no step counters).

Every read re-verifies the cryptographic content digest before returning bytes:
- genesis export blobs: SHA-256 CID (``mesh.wire.ids.cid(raw) == cid``)
- trunk / expert blobs: BLAKE2b-256 CID (``"b2:" + blake2b(raw, digest_size=32).hexdigest() == cid``)

A missing or corrupted file is unlinked and treated as a cache miss; the caller fetches the
authoritative bytes from the mirrors or relays and repairs the cache atomically.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

from mesh.wire import ids

_B2_PREFIX = "b2:"


def b2_cid_of(raw: bytes) -> str:
    return _B2_PREFIX + hashlib.blake2b(raw, digest_size=32).hexdigest()


def _normalize_b2_hex(cid: str) -> str | None:
    if not isinstance(cid, str):
        return None
    s = cid.strip().lower()
    if s.startswith(_B2_PREFIX):
        s = s[len(_B2_PREFIX):]
    if len(s) != 64:
        return None
    try:
        bytes.fromhex(s)
    except ValueError:
        return None
    return s


def _atomic_write_file(path: Path, raw: bytes) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never skip overwriting solely on byte length (a same-length poisoned file or symlink
        # must be replaced atomically so put_cid / put_b2 always repairs the cache).
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "wb") as fh:
            fh.write(raw)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def _read_bounded_file(path: Path, max_bytes: int | None = None) -> bytes | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if max_bytes is not None and st.st_size > max_bytes:
            return None
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read()
        if max_bytes is not None and len(raw) > max_bytes:
            return None
        return raw
    except OSError:
        return None
    finally:
        os.close(fd)


class PublishedBlobCache:
    """Content-addressed local cache of verified published blobs, re-verified by digest on every read."""

    def __init__(self, root_dir: str | os.PathLike[str]) -> None:
        self.root = Path(root_dir).resolve()
        self.trunk_dir = self.root / "trunk"
        self.expert_dir = self.root / "expert"
        self._lock = threading.Lock()
        self._housekeeping_refusal: dict[str, Any] | None = None
        self._stats: dict[str, int] = {
            "hits": 0,
            "hit_bytes": 0,
            "misses": 0,
            "writes": 0,
            "write_bytes": 0,
            "corrupt_evictions": 0,
        }

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def housekeeping_refusals(self) -> list[dict[str, Any]]:
        """Current unresolved cache housekeeping refusals (e.g. disk full / read-only cache write refusal)."""
        with self._lock:
            return [dict(self._housekeeping_refusal)] if self._housekeeping_refusal is not None else []

    def _note_write_refusal(self, exc: BaseException) -> None:
        with self._lock:
            self._housekeeping_refusal = {
                "kind": "published_blob_cache",
                "reason": "blob_cache_write_refused",
                "error": str(exc),
            }

    def _clear_write_refusal(self) -> None:
        with self._lock:
            self._housekeeping_refusal = None

    def _bump(self, **inc: int) -> None:
        with self._lock:
            for k, v in inc.items():
                self._stats[k] = self._stats.get(k, 0) + int(v)

    # -- SHA-256 CID blobs (genesis export chunks / objects; interoperable with ParticipantReads) --

    def cid_path(self, cid: bytes) -> Path:
        return self.root / bytes(cid).hex()

    def get_cid(self, cid: bytes, *, max_bytes: int | None = None) -> bytes | None:
        if not ids.is_cid(cid):
            return None
        path = self.cid_path(cid)
        raw = _read_bounded_file(path, max_bytes=max_bytes)
        if raw is None:
            self._bump(misses=1)
            return None
        if ids.cid(raw) != cid:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            self._bump(misses=1, corrupt_evictions=1)
            return None
        self._bump(hits=1, hit_bytes=len(raw))
        return raw

    def put_cid(self, cid: bytes, raw: bytes) -> bool:
        if not ids.is_cid(cid) or type(raw) is not bytes or ids.cid(raw) != cid:
            return False
        try:
            wrote = _atomic_write_file(self.cid_path(cid), raw)
        except OSError as exc:
            self._note_write_refusal(exc)
            return False
        self._clear_write_refusal()
        if wrote:
            self._bump(writes=1, write_bytes=len(raw))
        return True

    # -- BLAKE2b-256 CID blobs (published trunk updates, trunk absolutes, expert EVL frames) --

    def b2_path(self, cid: str, *, namespace: str = "trunk") -> Path:
        hx = _normalize_b2_hex(cid)
        if hx is None:
            raise ValueError(f"invalid b2 cid: {cid!r}")
        base = self.expert_dir if namespace == "expert" else self.trunk_dir
        return base / hx[:2] / hx

    def get_b2(self, cid: str, *, namespace: str = "trunk", max_bytes: int | None = None) -> bytes | None:
        hx = _normalize_b2_hex(cid)
        if hx is None:
            return None
        path = self.b2_path(hx, namespace=namespace)
        raw = _read_bounded_file(path, max_bytes=max_bytes)
        if raw is None:
            self._bump(misses=1)
            return None
        actual = hashlib.blake2b(raw, digest_size=32).hexdigest()
        if actual != hx:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            self._bump(misses=1, corrupt_evictions=1)
            return None
        self._bump(hits=1, hit_bytes=len(raw))
        return raw

    def put_b2(self, cid: str, raw: bytes, *, namespace: str = "trunk") -> bool:
        hx = _normalize_b2_hex(cid)
        if hx is None or type(raw) is not bytes:
            return False
        if hashlib.blake2b(raw, digest_size=32).hexdigest() != hx:
            return False
        try:
            wrote = _atomic_write_file(self.b2_path(hx, namespace=namespace), raw)
        except OSError as exc:
            self._note_write_refusal(exc)
            return False
        self._clear_write_refusal()
        if wrote:
            self._bump(writes=1, write_bytes=len(raw))
        return True


class CachedTrunkBlobTransport:
    """Wrap a learner trunk transport with a digest-verified local cache of published trunk blobs.

    - ``poll_records(..., include_blobs=True)`` fetches record metadata first (``include_blobs=False``),
      serves any UPDATE blob whose ``blob_cid`` verifies in the local cache (0 network blob bytes),
      and fetches only missing blobs from the wrapped transport, caching them after digest check.
    - ``fetch_absolute(fragment_id, version)`` queries ``fetch_absolute_meta`` first when supported;
      if the absolute's ``cid`` verifies in the local cache, returns it with 0 network payload bytes;
      otherwise fetches from the wrapped transport and caches the verified payload.
    """

    def __init__(self, inner: Any, cache: PublishedBlobCache) -> None:
        self._inner = inner
        self._cache = cache
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {
            "trunk_cache_hits": 0,
            "trunk_cache_hit_bytes": 0,
            "trunk_network_fetches": 0,
            "trunk_network_bytes": 0,
            "absolute_cache_hits": 0,
            "absolute_cache_hit_bytes": 0,
            "absolute_network_fetches": 0,
            "absolute_network_bytes": 0,
        }
        self._last_report_at = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "_cache", "_lock", "_counts", "_last_report_at"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def _bump(self, **inc: int) -> None:
        with self._lock:
            for k, v in inc.items():
                self._counts[k] = self._counts.get(k, 0) + int(v)

    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            out = dict(self._counts)
        out["corrupt_evictions"] = int(self._cache.stats().get("corrupt_evictions", 0))
        return out

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_report_at < 2.0:
            return
        self._last_report_at = now
        print("PUBLISHED_BLOB_CACHE_STATS " + json.dumps(self.cache_stats(), sort_keys=True), flush=True)

    def poll_records(
        self,
        fragment_id: int,
        since_version: int,
        *,
        max_records: int = 0,
        include_blobs: bool = True,
    ):
        if not include_blobs:
            return self._inner.poll_records(
                fragment_id, since_version, max_records=max_records, include_blobs=False
            )
        records = self._inner.poll_records(
            fragment_id, since_version, max_records=max_records, include_blobs=False
        )
        out = []
        touched = False
        for record, _none in records:
            if str(getattr(record, "kind", "")) != "UPDATE" or not getattr(record, "blob_cid", ""):
                out.append((record, None))
                continue
            cid = str(record.blob_cid)
            cached = self._cache.get_b2(cid, namespace="trunk")
            if cached is not None:
                self._bump(trunk_cache_hits=1, trunk_cache_hit_bytes=len(cached))
                touched = True
                out.append((record, cached))
                continue
            page = self._inner.poll_records(
                fragment_id, int(record.version) - 1, max_records=1, include_blobs=True
            )
            blob = next((b for r, b in page if int(r.version) == int(record.version) and b), None)
            if blob is None:
                break
            if getattr(self._inner, "content_keys", None) is None:
                if b2_cid_of(blob).lower() != cid.lower():
                    break
                self._cache.put_b2(cid, blob, namespace="trunk")
            self._bump(trunk_network_fetches=1, trunk_network_bytes=len(blob))
            touched = True
            out.append((record, blob))
        if touched:
            self._maybe_log_stats()
        return out

    def poll_next_record(self, fragment_id: int, since_version: int):
        return self.poll_records(fragment_id, since_version, max_records=1)

    def fetch_absolute(self, fragment_id: int, version: int) -> tuple[int, bytes]:
        if getattr(self._inner, "content_keys", None) is not None:
            ver, blob = self._inner.fetch_absolute(int(fragment_id), int(version))
            self._bump(absolute_network_fetches=1, absolute_network_bytes=len(blob))
            self._maybe_log_stats(force=True)
            return int(ver), blob
        meta_fn = getattr(self._inner, "fetch_absolute_meta", None)
        meta = None
        if callable(meta_fn):
            try:
                meta = meta_fn(int(fragment_id), int(version))
            except Exception:
                meta = None
        if isinstance(meta, dict):
            cid = str(meta.get("cid") or "")
            if cid:
                cached = self._cache.get_b2(cid, namespace="trunk")
                if cached is not None:
                    self._bump(absolute_cache_hits=1, absolute_cache_hit_bytes=len(cached))
                    self._maybe_log_stats(force=True)
                    return int(meta["version"]), cached
        ver, blob = self._inner.fetch_absolute(int(fragment_id), int(version))
        self._bump(absolute_network_fetches=1, absolute_network_bytes=len(blob))
        actual_cid = b2_cid_of(blob)
        if isinstance(meta, dict) and meta.get("cid") and str(meta["cid"]).lower() == actual_cid.lower():
            self._cache.put_b2(str(meta["cid"]), blob, namespace="trunk")
        else:
            self._cache.put_b2(actual_cid, blob, namespace="trunk")
        self._maybe_log_stats(force=True)
        return int(ver), blob

    def close(self) -> None:
        self._maybe_log_stats(force=True)
        self._inner.close()
