"""Unified byte-bounded relay cache budget, LRU container, and telemetry.

Every in-memory relay cache draws its byte limit from one master budget
(``MESH_RELAY_CACHE_BUDGET_BYTES``, default 256 MiB; ``0`` disables all caching
so head bytes can be verified bit-identical with zero cache).

``ByteBoundedOrderedDict`` subclasses ``collections.OrderedDict`` so existing
callers and tests that inspect caches as dicts/OrderedDicts remain compatible
while enforcing strict byte eviction on every insert.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import contextlib
import gc
import hashlib
import logging
import os
import sys
import threading
import time
import weakref
from typing import Any, Callable, Iterable

log = logging.getLogger(__name__)

DEFAULT_RELAY_CACHE_BUDGET_BYTES = 256 << 20  # 256 MiB total across all relay caches
DEFAULT_RELAY_MEMORY_BUDGET_BYTES = 4 << 30   # 4 GiB per-relay process memory budget
DEFAULT_RELAY_CACHE_LOG_INTERVAL_S = 60.0
UNBOUNDED_BYTES = 1 << 60                     # Sentinel when MESH_RELAY_CACHE_BOUNDS=0

# Fractional split of the single relay memory budget across every relay cache.
# Sum MUST equal 1.0.
CACHE_SHARES: dict[str, float] = {
    "archive_cache": 0.16,
    "archive_cursors": 0.08,
    "v5_descriptors": 0.14,
    "v5_head_cache": 0.08,
    "export_provenance": 0.03,
    "policy_closures": 0.02,
    "singleton_projections": 0.05,
    "head_dependency_edges": 0.08,
    "head_last_prepared": 0.08,
    "gc_content_refs": 0.04,
    "head_root_rows": 0.02,
    "head_root_meta": 0.01,
    "state_page_index": 0.02,
    "native_export_index": 0.15,
    "trunk_proofs": 0.02,
    "trunk_repl_state": 0.02,
}

assert abs(sum(CACHE_SHARES.values()) - 1.0) < 1e-9, "CACHE_SHARES must sum to 1.0"


def relay_cache_bounds_enabled() -> bool:
    """Kill switch for byte-bounded relay caches (default ON).

    Setting ``MESH_RELAY_CACHE_BOUNDS=0`` restores exact pre-change behaviour of
    every relay cache (entry-only caps, 32 MiB dependency edges, unbounded archive
    cursors / gc_content_refs / trunk_repl_state, and preloaded trunk proofs)
    even if ``MESH_RELAY_CACHE_BUDGET_BYTES`` is set to 0.
    """
    raw = os.environ.get("MESH_RELAY_CACHE_BOUNDS", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def trunk_proofs_lazy_enabled() -> bool:
    """Switch for lazy SQLite-backed byte-bounded trunk proofs (default OFF = preloaded)."""
    raw = os.environ.get("MESH_TRUNK_PROOFS_LAZY", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def relay_cache_budget_bytes() -> int:
    """Return the single master byte budget across all relay caches (0 = caching off)."""
    raw = os.environ.get("MESH_RELAY_CACHE_BUDGET_BYTES")
    if raw is None or not str(raw).strip():
        return DEFAULT_RELAY_CACHE_BUDGET_BYTES
    try:
        val = int(str(raw).strip())
    except ValueError:
        return DEFAULT_RELAY_CACHE_BUDGET_BYTES
    return max(0, val)


def cache_budget_bytes(name: str, *, total_budget: int | None = None) -> int:
    """Return the byte budget allocated to a named relay cache."""
    if name not in CACHE_SHARES:
        raise KeyError(f"unknown relay cache name: {name!r}")
    if total_budget is None and not relay_cache_bounds_enabled():
        return UNBOUNDED_BYTES
    total = relay_cache_budget_bytes() if total_budget is None else max(0, int(total_budget))
    if total <= 0:
        return 0
    return int(total * CACHE_SHARES[name])


def relay_cache_log_interval_s() -> float:
    raw = os.environ.get("MESH_RELAY_CACHE_LOG_INTERVAL_S")
    if raw is None or not str(raw).strip():
        return DEFAULT_RELAY_CACHE_LOG_INTERVAL_S
    try:
        val = float(str(raw).strip())
    except ValueError:
        return DEFAULT_RELAY_CACHE_LOG_INTERVAL_S
    return max(1.0, val)


def relay_memory_budget_bytes() -> int:
    """Return the per-relay resident/dirty memory budget in bytes (0 = enforcement off)."""
    raw = os.environ.get("MESH_RELAY_MEMORY_BUDGET_BYTES")
    if raw is None or not str(raw).strip():
        return DEFAULT_RELAY_MEMORY_BUDGET_BYTES
    try:
        val = int(str(raw).strip())
    except ValueError:
        return DEFAULT_RELAY_MEMORY_BUDGET_BYTES
    return max(0, val)


def relay_large_payload_concurrency(*, budget_bytes: int | None = None) -> int:
    """Concurrency cap for large relay payload RPCs, sized from the relay memory budget."""
    raw = os.environ.get("MESH_RELAY_LARGE_PAYLOAD_CONCURRENCY")
    if raw is not None and str(raw).strip():
        try:
            return max(1, int(str(raw).strip()))
        except ValueError:
            pass
    budget = relay_memory_budget_bytes() if budget_bytes is None else max(0, int(budget_bytes))
    if budget <= 0:
        return 4
    return max(1, min(4, int(budget // (1 << 30))))


# ---------------------------------------------------------------------------
# ExpertVersionLog live slot registry (measurement/reporting only)
# ---------------------------------------------------------------------------

_EVL_LOCK = threading.Lock()
_REGISTERED_EVLS: dict[int, weakref.ref] = {}


def _unregister_evl(evl_id: int) -> None:
    with _EVL_LOCK:
        _REGISTERED_EVLS.pop(evl_id, None)


def register_evl(evl: Any) -> None:
    """Register an ExpertVersionLog instance weakly for 1-minute slot-byte reporting."""
    eid = id(evl)
    ref = weakref.ref(evl, lambda _r, _eid=eid: _unregister_evl(_eid))
    with _EVL_LOCK:
        _REGISTERED_EVLS[eid] = ref


def _tensor_nbytes(obj: Any) -> int:
    if obj is None:
        return 0
    numel = getattr(obj, "numel", None)
    elem_size = getattr(obj, "element_size", None)
    if callable(numel) and callable(elem_size):
        try:
            return int(numel()) * int(elem_size())
        except Exception:
            return 0
    nbytes = getattr(obj, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    return 0


def measure_evl_slots_bytes() -> tuple[int, int]:
    """Return ``(total_slots, total_tensor_bytes)`` across all live ExpertVersionLog banks."""
    with _EVL_LOCK:
        evls = [e for ref in list(_REGISTERED_EVLS.values()) if (e := ref()) is not None]
    total_keys = 0
    total_bytes = 0
    for evl in evls:
        slots = getattr(evl, "_slots", None)
        if not isinstance(slots, dict):
            continue
        try:
            snapshot = list(slots.values())
        except Exception:
            continue
        total_keys += len(snapshot)
        for slot in snapshot:
            total_bytes += (
                _tensor_nbytes(getattr(slot, "codes", None))
                + _tensor_nbytes(getattr(slot, "alphas", None))
                + _tensor_nbytes(getattr(slot, "carry", None))
                + _tensor_nbytes(getattr(slot, "contribution_sequences", None))
            )
    return total_keys, total_bytes


# ---------------------------------------------------------------------------
# Relay-wide memory-budget admission gate for large payload RPCs
# ---------------------------------------------------------------------------

def _process_enforced_memory_bytes(mem: dict[str, int] | None = None) -> int:
    info = read_process_memory_bytes() if mem is None else mem
    pss_dirty = int(info.get("pss_dirty_bytes", 0))
    if pss_dirty > 0:
        return pss_dirty
    return int(info.get("rss_bytes", 0))


class RelayMemoryGate:
    """Enforces ``MESH_RELAY_MEMORY_BUDGET_BYTES`` and large-payload concurrency.

    Admission of large requests waits when the relay's resident dirty memory is
    at or above ``MESH_RELAY_MEMORY_BUDGET_BYTES`` or when the concurrency cap
    is saturated, triggering a GC + heap trim while waiting so freed arenas
    return promptly.
    """

    def __init__(self, *, poll_interval_s: float = 0.25) -> None:
        self._cond = threading.Condition()
        self._active = 0
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self.waits = 0
        self.over_budget_hits = 0
        self.over_budget_timeouts = 0
        self._last_reclaim_mono = 0.0

    @property
    def active(self) -> int:
        with self._cond:
            return self._active

    def max_concurrency(self) -> int:
        return relay_large_payload_concurrency()

    def _maybe_reclaim(self) -> None:
        now = time.monotonic()
        if now - self._last_reclaim_mono < 1.0:
            return
        self._last_reclaim_mono = now
        try:
            gc.collect()
        except Exception:
            pass
        try:
            from mesh.runtime.host_memory_reclaim import trim_process_heap
            trim_process_heap()
        except Exception:
            pass

    @contextlib.contextmanager
    def admit_large_payload(self, op: str, *, timeout_s: float = 30.0):
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        waited = False
        admitted = False
        try:
            while True:
                budget = relay_memory_budget_bytes()
                cap = self.max_concurrency()
                used = _process_enforced_memory_bytes() if budget > 0 else 0
                over_budget = budget > 0 and used >= budget
                with self._cond:
                    if not over_budget and self._active < cap:
                        self._active += 1
                        admitted = True
                        if waited:
                            self.waits += 1
                        break
                    if over_budget:
                        self.over_budget_hits += 1
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if over_budget:
                            self.over_budget_timeouts += 1
                            log.warning(
                                "RELAY_MEM_GATE_TIMEOUT op=%s used_bytes=%d budget_bytes=%d active=%d/%d",
                                op, used, budget, self._active, cap,
                            )
                        self._active += 1
                        admitted = True
                        if waited:
                            self.waits += 1
                        break
                    waited = True
                    wait_slice = min(self._poll_interval_s, remaining)
                    self._cond.wait(timeout=wait_slice)
                if over_budget:
                    self._maybe_reclaim()
            yield
        finally:
            if admitted:
                with self._cond:
                    self._active = max(0, self._active - 1)
                    self._cond.notify_all()


_RELAY_MEMORY_GATE = RelayMemoryGate()


def relay_memory_gate() -> RelayMemoryGate:
    return _RELAY_MEMORY_GATE


# ---------------------------------------------------------------------------
# Fast conservative Python object byte estimators
# ---------------------------------------------------------------------------

def estimate_row_bytes(row: Any) -> int:
    """Estimate resident Python bytes for a control-store Row (key + value + attrs)."""
    if row is None:
        return 0
    key = getattr(row, "key", None)
    val = getattr(row, "value", None)
    k_len = len(key) + 56 if isinstance(key, (str, bytes, bytearray)) else 0
    v_len = len(val) + 40 if isinstance(val, (bytes, bytearray, str)) else 0
    return 192 + k_len + v_len


V5_DIGEST_ENTRY_BYTES = 384
_DISK_V5_LOCKS_GUARD = threading.Lock()


def v5_fingerprint_digest(fingerprint: Iterable[tuple[Any, ...]]) -> bytes:
    """Compute a compact 32-byte blake2b digest for a v5 descriptor fingerprint.

    Storing the 32-byte digest instead of a 6,000-7,800 element path tuple cuts
    per-entry memory from ~3.5 MiB down to ~384 B (9,500x smaller) while keeping
    identical path/storage_cid/size verification semantics.
    """
    h = hashlib.blake2b(digest_size=32)
    for item in fingerprint:
        if isinstance(item, tuple) and len(item) >= 4:
            c, p, s, n = item[0], item[1], item[2], item[3]
            cb = bytes(c) if isinstance(c, (bytes, bytearray, memoryview)) else str(c).encode("utf-8")
            pb = p.encode("utf-8") if isinstance(p, str) else bytes(p)
            sb = s.encode("utf-8") if isinstance(s, str) else bytes(s)
            nb = str(int(n)).encode("ascii")
            h.update(len(cb).to_bytes(4, "big"))
            h.update(cb)
            h.update(len(pb).to_bytes(4, "big"))
            h.update(pb)
            h.update(len(sb).to_bytes(4, "big"))
            h.update(sb)
            h.update(len(nb).to_bytes(4, "big"))
            h.update(nb)
        else:
            raw = repr(item).encode("utf-8")
            h.update(len(raw).to_bytes(4, "big"))
            h.update(raw)
    return h.digest()


def disk_v5_cache_lock(disk: Any) -> threading.RLock:
    """Return a per-disk RLock guarding `_verified_v5_descriptors` and `_verified_v5_head_cache`."""
    lock = getattr(disk, "_v5_cache_lock", None)
    if lock is not None:
        return lock
    with _DISK_V5_LOCKS_GUARD:
        lock = getattr(disk, "_v5_cache_lock", None)
        if lock is None:
            lock = threading.RLock()
            try:
                disk._v5_cache_lock = lock
            except Exception:
                pass
        return lock


def estimate_v5_fingerprint_bytes(fingerprint: Iterable[tuple[Any, ...]]) -> int:
    """Estimate bytes of a v5 descriptor fingerprint tuple of (cid, path, storage_cid, nbytes)."""
    total = 128
    count = 0
    for item in fingerprint:
        count += 1
        if isinstance(item, tuple) and len(item) >= 3:
            c, p, s = item[0], item[1], item[2]
            total += (
                (len(c) + 40 if isinstance(c, (bytes, bytearray, str)) else 40)
                + (len(p) + 56 if isinstance(p, (str, bytes)) else 56)
                + (len(s) + 56 if isinstance(s, (str, bytes)) else 56)
                + 104  # tuple + nbytes int + pointer overhead
            )
        else:
            total += 256
    return total + 8 * count


def estimate_bytes(obj: Any, *, _depth: int = 0, _max_depth: int = 5) -> int:
    """Conservative, crash-free resident byte estimator for cache keys/values."""
    if obj is None or isinstance(obj, bool):
        return 16
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return 40 + len(obj)
    if isinstance(obj, str):
        return 56 + len(obj)
    if isinstance(obj, (int, float)):
        return 32
    if _depth >= _max_depth:
        return 64
    if isinstance(obj, dict):
        total = 240 + 24 * len(obj)
        for k, v in obj.items():
            total += estimate_bytes(k, _depth=_depth + 1, _max_depth=_max_depth)
            total += estimate_bytes(v, _depth=_depth + 1, _max_depth=_max_depth)
        return total
    if isinstance(obj, (list, tuple)):
        total = 64 + 8 * len(obj)
        for item in obj:
            total += estimate_bytes(item, _depth=_depth + 1, _max_depth=_max_depth)
        return total
    if isinstance(obj, (set, frozenset)):
        total = 224 + 16 * len(obj)
        for item in obj:
            total += estimate_bytes(item, _depth=_depth + 1, _max_depth=_max_depth)
        return total
    if hasattr(obj, "key") and hasattr(obj, "value") and hasattr(obj, "mod_revision"):
        return estimate_row_bytes(obj)
    try:
        return max(64, sys.getsizeof(obj))
    except TypeError:
        return 64


# ---------------------------------------------------------------------------
# Process-wide registry of byte-bounded caches for 1-minute telemetry
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.Lock()
_REGISTERED_CACHES: dict[int, weakref.ref] = {}


def _unregister_cache(cache_id: int) -> None:
    with _REGISTRY_LOCK:
        _REGISTERED_CACHES.pop(cache_id, None)


def register_cache(cache: "ByteBoundedOrderedDict") -> None:
    cid = id(cache)
    ref = weakref.ref(cache, lambda _r, _cid=cid: _unregister_cache(_cid))
    with _REGISTRY_LOCK:
        _REGISTERED_CACHES[cid] = ref


class ByteBoundedOrderedDict(OrderedDict):
    """LRU OrderedDict strictly bounded by tracked bytes (and optional entry cap).

    Subclasses ``OrderedDict`` so callers inspecting ``len(cache)``,
    ``key in cache``, ``cache.keys()``, ``cache.get(k)``, ``cache.pop(k, None)``,
    or ``cache.clear()`` continue to work identically while maintaining exact
    ``bytes_used`` accounting.
    """

    def __init__(self, name: str, *, register: bool = True) -> None:
        super().__init__()
        self.name = str(name)
        self._sizes: dict[Any, int] = {}
        self.bytes_used: int = 0
        self.evictions: int = 0
        self.refused: int = 0
        if register:
            register_cache(self)

    def touch(self, key: Any) -> bool:
        """Move ``key`` to the MRU end if present; never raises KeyError."""
        if key in self:
            try:
                self.move_to_end(key)
                return True
            except KeyError:
                return False
        return False

    def entry_bytes(self, key: Any) -> int:
        return self._sizes.get(key, 0)

    def put_sized(
        self,
        key: Any,
        value: Any,
        size_bytes: int,
        *,
        max_bytes: int | None = None,
        max_entries: int | None = None,
        pin_keys: set[Any] | frozenset[Any] | None = None,
        _evict_candidates: deque | None = None,
    ) -> bool:
        """Insert or update ``key`` while enforcing ``max_bytes`` and ``max_entries``.

        Returns True if the entry was stored, False if skipped (e.g. budget == 0,
        single entry exceeds ``max_bytes``, or all resident entries are pinned).
        Every False return increments ``self.refused``.
        """
        budget = cache_budget_bytes(self.name) if max_bytes is None else max(0, int(max_bytes))
        cost = max(1, int(size_bytes))

        if budget <= 0:
            if len(self) > 0:
                self.evictions += len(self)
                self.clear()
            self.refused += 1
            return False

        if cost > budget:
            # Remove stale version of this key if present, and enforce budget on existing items.
            if key in self:
                self.pop(key, None)
            self.trim_to(budget, max_entries=max_entries)
            self.refused += 1
            return False

        # If replacing an existing key, subtract its old size first.
        if key in self:
            old_cost = self._sizes.pop(key, 0)
            self.bytes_used = max(0, self.bytes_used - old_cost)
            super().__setitem__(key, value)
            self._sizes[key] = cost
            self.bytes_used += cost
            self.move_to_end(key)
            self.trim_to(budget, max_entries=max_entries, keep_key=key)
            return True

        # New key: check entry cap & byte cap before inserting.
        entry_cap = None if max_entries is None else max(0, int(max_entries))
        if entry_cap == 0:
            if len(self) > 0:
                self.evictions += len(self)
                self.clear()
            self.refused += 1
            return False

        # If pin_keys is supplied, avoid thrashing pinned live keys on sequential scans
        # when we are already at capacity — evict non-pinned keys first.
        if pin_keys is not None and (
            (entry_cap is not None and len(self) >= entry_cap)
            or (self.bytes_used + cost > budget)
        ):
            if _evict_candidates is not None:
                while _evict_candidates and (
                    (entry_cap is not None and len(self) >= entry_cap)
                    or (self.bytes_used + cost > budget)
                ):
                    k = _evict_candidates.popleft()
                    if k in self and k not in pin_keys:
                        self.pop(k, None)
                        self.evictions += 1
            else:
                for k in list(self.keys()):
                    if k not in pin_keys:
                        self.pop(k, None)
                        self.evictions += 1
                        if (entry_cap is None or len(self) < entry_cap) and (
                            self.bytes_used + cost <= budget
                        ):
                            break
            if (entry_cap is not None and len(self) >= entry_cap) or (
                self.bytes_used + cost > budget
            ):
                # All remaining entries are pinned live keys.
                # If we are already within budget, skip inserting this new key rather than
                # thrashing pinned entries; if budget shrunk below current bytes_used, trim!
                if self.bytes_used > budget or (entry_cap is not None and len(self) > entry_cap):
                    self.trim_to(budget, max_entries=entry_cap)
                if (entry_cap is not None and len(self) >= entry_cap) or (
                    self.bytes_used + cost > budget
                ):
                    self.refused += 1
                    return False

        # Standard LRU eviction until room exists for `cost` and 1 more entry.
        while len(self) > 0 and (
            (self.bytes_used + cost > budget)
            or (entry_cap is not None and len(self) >= entry_cap)
        ):
            self.popitem(last=False)
            self.evictions += 1

        super().__setitem__(key, value)
        self._sizes[key] = cost
        self.bytes_used += cost
        self.move_to_end(key)
        return True

    def put_sized_batch(
        self,
        items: Iterable[tuple[Any, Any, int]],
        *,
        max_bytes: int | None = None,
        max_entries: int | None = None,
        pin_keys: set[Any] | frozenset[Any] | None = None,
    ) -> tuple[int, int]:
        """Insert a batch of ``(key, value, size_bytes)`` in O(cache_size + batch_size)
        time even when the cache is saturated with ``pin_keys``.

        Returns ``(stored_count, refused_count)``.
        """
        budget = cache_budget_bytes(self.name) if max_bytes is None else max(0, int(max_bytes))
        entry_cap = None if max_entries is None else max(0, int(max_entries))
        evict_candidates: deque | None = None
        if pin_keys is not None:
            evict_candidates = deque(k for k in self if k not in pin_keys)
        stored = 0
        refused = 0
        for key, value, size_bytes in items:
            ok = self.put_sized(
                key,
                value,
                size_bytes,
                max_bytes=budget,
                max_entries=entry_cap,
                pin_keys=pin_keys,
                _evict_candidates=evict_candidates,
            )
            if ok:
                stored += 1
                if evict_candidates is not None and pin_keys is not None and key not in pin_keys:
                    evict_candidates.append(key)
            else:
                refused += 1
        return stored, refused

    def trim_to(
        self,
        max_bytes: int,
        *,
        max_entries: int | None = None,
        keep_key: Any = None,
    ) -> int:
        """Evict LRU entries until ``bytes_used <= max_bytes`` and ``len <= max_entries``."""
        budget = max(0, int(max_bytes))
        entry_cap = None if max_entries is None else max(0, int(max_entries))
        if budget == 0 or entry_cap == 0:
            n = len(self)
            if n:
                self.evictions += n
                self.clear()
            return n
        removed = 0
        while len(self) > 0 and (
            self.bytes_used > budget
            or (entry_cap is not None and len(self) > entry_cap)
        ):
            oldest = next(iter(self))
            if oldest == keep_key and len(self) > 1:
                # Skip keep_key once by moving it to the MRU end.
                self.move_to_end(oldest)
                oldest = next(iter(self))
            self.pop(oldest, None)
            self.evictions += 1
            removed += 1
        return removed

    def pop(self, key: Any, default: Any = ...):
        if key in self:
            val = super().pop(key)
            cost = self._sizes.pop(key, 0)
            self.bytes_used = max(0, self.bytes_used - cost)
            return val
        if default is ...:
            raise KeyError(key)
        return default

    def popitem(self, last: bool = True):
        key, val = super().popitem(last=last)
        cost = self._sizes.pop(key, 0)
        self.bytes_used = max(0, self.bytes_used - cost)
        return key, val

    def clear(self) -> None:
        super().clear()
        self._sizes.clear()
        self.bytes_used = 0

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        cost = self._sizes.pop(key, 0)
        self.bytes_used = max(0, self.bytes_used - cost)

    def __setitem__(self, key: Any, value: Any) -> None:
        # Fallback if a direct dict assignment happens outside put_sized.
        old_cost = self._sizes.pop(key, 0)
        self.bytes_used = max(0, self.bytes_used - old_cost)
        super().__setitem__(key, value)
        cost = max(1, estimate_bytes(key, _max_depth=2) + estimate_bytes(value, _max_depth=2))
        self._sizes[key] = cost
        self.bytes_used += cost


# ---------------------------------------------------------------------------
# Process RSS / smaps_rollup sampling + RELAY_CACHE_SIZES formatter
# ---------------------------------------------------------------------------

def read_process_memory_bytes() -> dict[str, int]:
    """Read current process RSS / Pss_Dirty / LazyFree in bytes (Linux /proc, portable fallback)."""
    out = {"rss_bytes": 0, "pss_dirty_bytes": 0, "lazy_free_bytes": 0}
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("Rss:"):
                    out["rss_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("Pss_Dirty:"):
                    out["pss_dirty_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("LazyFree:"):
                    out["lazy_free_bytes"] = int(line.split()[1]) * 1024
        if out["rss_bytes"] > 0:
            return out
    except OSError:
        pass
    try:
        with open("/proc/self/status", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["rss_bytes"] = int(line.split()[1]) * 1024
                    return out
    except OSError:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB
        out["rss_bytes"] = int(ru if sys.platform == "darwin" else ru * 1024)
    except Exception:
        pass
    return out


def snapshot_cache_sizes(runtime: Any = None) -> dict[str, dict[str, int]]:
    """Aggregate entries, bytes, budget_bytes, and evictions across all registered caches."""
    total_budget = relay_cache_budget_bytes()
    agg: dict[str, dict[str, int]] = {
        name: {
            "entries": 0,
            "bytes": 0,
            "budget_bytes": cache_budget_bytes(name, total_budget=total_budget),
            "evictions": 0,
            "refused": 0,
        }
        for name in CACHE_SHARES
    }
    with _REGISTRY_LOCK:
        caches = [c for ref in list(_REGISTERED_CACHES.values()) if (c := ref()) is not None]
    for c in caches:
        slot = agg.get(c.name)
        if slot is None:
            slot = agg[c.name] = {
                "entries": 0,
                "bytes": 0,
                "budget_bytes": 0,
                "evictions": 0,
                "refused": 0,
            }
        try:
            slot["entries"] += len(c)
            slot["bytes"] += int(c.bytes_used)
            slot["evictions"] += int(c.evictions)
            slot["refused"] += int(c.refused)
        except Exception:
            pass

    # Include non-ByteBoundedOrderedDict structures from RelayRuntime when provided.
    if runtime is not None:
        # CurrentHead._last_prepared and _dependency_edges
        cs = getattr(runtime, "current_sources", None)
        if cs is not None:
            edges = getattr(cs, "_dependency_edges", None)
            if isinstance(edges, dict) and not isinstance(edges, ByteBoundedOrderedDict):
                agg["head_dependency_edges"]["entries"] += len(edges)
                agg["head_dependency_edges"]["bytes"] += int(getattr(cs, "_dependency_edges_bytes", 0))
            lp_bytes = int(getattr(cs, "_last_prepared_bytes", 0))
            if getattr(cs, "_last_prepared", None) is not None:
                agg["head_last_prepared"]["entries"] += 1
                agg["head_last_prepared"]["bytes"] += lp_bytes

        # WatchCache.rows across all domains
        wc_entries = 0
        wc_bytes = 0
        wc_map = getattr(runtime, "caches", None)
        if isinstance(wc_map, dict):
            for wc in wc_map.values():
                rows = getattr(wc, "rows", None)
                if isinstance(rows, dict):
                    wc_entries += len(rows)
                    for r in list(rows.values()):
                        val = getattr(r, "value", b"")
                        k = getattr(r, "key", "")
                        wc_bytes += 192 + len(k) + len(val)
        agg["watch_cache"] = {"entries": wc_entries, "bytes": wc_bytes, "budget_bytes": 0, "evictions": 0}

        # MemoryReplyCache
        rc = getattr(runtime, "reply_cache", None)
        if rc is not None:
            agg["reply_cache"] = {
                "entries": len(getattr(rc, "_replies", ())),
                "bytes": int(getattr(rc, "_bytes", 0)),
                "budget_bytes": int(getattr(rc, "max_bytes", 0)),
                "evictions": 0,
            }

        # CIDStore sets
        sink = getattr(runtime, "sink", None)
        if sink is not None:
            n_cid = (
                len(getattr(sink, "_verified_local", ()))
                + len(getattr(sink, "_bridged", ()))
                + len(getattr(sink, "_control_value_cids", ()))
            )
            agg["cidstore_sets"] = {"entries": n_cid, "bytes": n_cid * 88, "budget_bytes": 0, "evictions": 0}

    return agg


def format_relay_cache_sizes(runtime: Any = None) -> str:
    """Format the 1-minute ``RELAY_CACHE_SIZES ...`` log line."""
    total_budget = relay_cache_budget_bytes()
    mem_budget = relay_memory_budget_bytes()
    snap = snapshot_cache_sizes(runtime=runtime)
    mem = read_process_memory_bytes()
    enforced_mem = _process_enforced_memory_bytes(mem)
    over_budget = 1 if (mem_budget > 0 and enforced_mem >= mem_budget) else 0
    gate = relay_memory_gate()
    evl_keys, evl_bytes = measure_evl_slots_bytes()
    total_bounded_bytes = sum(
        snap[k]["bytes"] for k in CACHE_SHARES if k in snap
    )
    parts = [
        f"RELAY_CACHE_SIZES cache_bounds={int(relay_cache_bounds_enabled())}",
        f"budget_bytes={total_budget}",
        f"mem_budget_bytes={mem_budget}",
        f"mem_over_budget={over_budget}",
        f"mem_gate_active={gate.active}/{gate.max_concurrency()}",
        f"mem_gate_waits={gate.waits}",
        f"evl_slots={evl_keys}:{evl_bytes}",
        f"total_cache_bytes={total_bounded_bytes}",
        f"rss_bytes={mem['rss_bytes']}",
        f"pss_dirty_bytes={mem['pss_dirty_bytes']}",
        f"lazy_free_bytes={mem['lazy_free_bytes']}",
    ]
    for name in sorted(snap):
        st = snap[name]
        parts.append(
            f"{name}={st['entries']}:{st['bytes']}/{st['budget_bytes']}:ev={st['evictions']}:ref={st.get('refused', 0)}"
        )
    return " ".join(parts)
