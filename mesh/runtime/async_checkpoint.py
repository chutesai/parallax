"""Off-thread local checkpoint writer for large UMA Spark models (P1-1).

Streams chunks, manifest, trunk learner state, data cursor, fsyncs, atomic
latest.json promotion, and old-checkpoint pruning on a dedicated background
thread with bounded queue depth so the training thread never blocks on disk
flush/fsync and disk errors become alerts rather than step failures.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import errno
import fcntl
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import stat
import threading
import time
from typing import Any, Callable

_LOG = logging.getLogger(__name__)
_PRESSURE_PRUNE_LOGGED = False


def checkpoint_pin_path(step_dir: Path) -> Path:
    """Return the advisory pin lock path placed beside ``step_dir`` (never inside it)."""
    p = Path(step_dir)
    return p.parent / f".pin_{p.name}.lock"


@contextlib.contextmanager
def pin_checkpoint_dir(step_dir: Path):
    """Hold a crash-safe shared flock pinning ``step_dir`` against checkpoint pruning."""
    lock_path = checkpoint_pin_path(step_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def is_checkpoint_dir_pinned(step_dir: Path) -> bool:
    """Return True if any live offloader or restore process holds a pin lock on ``step_dir``."""
    p = Path(step_dir)
    for lock_path in (checkpoint_pin_path(p), p / ".ckpt_in_use.lock"):
        if not lock_path.exists():
            continue
        fd = -1
        try:
            fd = os.open(str(lock_path), os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            continue
        finally:
            if fd >= 0:
                os.close(fd)
    return False


DEFAULT_LOCAL_CKPT_KEEP_COUNT = 2


def keep_count_from_policy(policy: dict) -> int:
    """How many completed local checkpoints a learner of this run keeps: the sealed
    ``legacy_trunk_home.checkpoint_keep_count``, or two when the run does not seal it."""
    return max(1, int(policy.get("checkpoint_keep_count", DEFAULT_LOCAL_CKPT_KEEP_COUNT)))


def local_ckpt_pressure_prune_enabled() -> bool:
    """Kill switch for disk-pressure pruning of older local checkpoints (default 1)."""
    global _PRESSURE_PRUNE_LOGGED
    raw = os.environ.get("MESH_LOCAL_CKPT_PRESSURE_PRUNE", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _PRESSURE_PRUNE_LOGGED:
        _PRESSURE_PRUNE_LOGGED = True
        _LOG.info("LOCAL_CKPT_PRESSURE_PRUNE enabled=%d", int(enabled))
    return enabled


def _advise_dontneed(fd: int, size: int) -> None:
    if size >= 65536 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _step_sort_key(path: Path) -> tuple[int, str]:
    """Numeric sort key for ``step_<N>_<tokens>`` directories (correct past step 999,999)."""
    parts = path.name.split("_")
    if len(parts) >= 2 and parts[0] == "step" and parts[1].isdigit():
        return (int(parts[1]), path.name)
    return (-1, path.name)


class _BeginJob:
    __slots__ = ("step", "tokens", "step_dir")

    def __init__(self, step: int, tokens: int, step_dir: Path) -> None:
        self.step = int(step)
        self.tokens = int(tokens)
        self.step_dir = step_dir


class _ChunkItem:
    __slots__ = ("digest", "raw")

    def __init__(self, digest: str, raw: bytes) -> None:
        self.digest = digest
        self.raw = raw


class _LinkItem:
    """A chunk that is not carried in memory: its bytes are a file of an earlier local checkpoint."""
    __slots__ = ("digest", "nbytes", "source")

    def __init__(self, digest: str, nbytes: int, source: Path) -> None:
        self.digest = digest
        self.nbytes = int(nbytes)
        self.source = Path(source)


def _local_option(name: str):
    """A learner-local option of this process (mesh/participant/local_options.py); never the environment."""
    from mesh.participant import local_options
    return local_options.get(name)


class _SnapshotJob:
    __slots__ = (
        "snapshot",
        "meta_payload",
        "data_cursor",
        "trunk_state_bytes",
        "trunk_state_dict",
        "trunk_state_path",
    )

    def __init__(
        self,
        *,
        snapshot: Any,
        meta_payload: dict[str, Any],
        data_cursor: dict[str, Any],
        trunk_state_bytes: bytes | None = None,
        trunk_state_dict: dict[str, Any] | None = None,
        trunk_state_path: Path | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.meta_payload = meta_payload
        self.data_cursor = data_cursor
        self.trunk_state_bytes = trunk_state_bytes
        self.trunk_state_dict = trunk_state_dict
        self.trunk_state_path = trunk_state_path


class _FinishJob:
    __slots__ = (
        "manifest_bytes",
        "digest_hex",
        "meta_payload",
        "data_cursor",
        "trunk_state_bytes",
        "trunk_state_dict",
        "trunk_state_path",
        "held_s",
    )

    def __init__(
        self,
        *,
        manifest_bytes: bytes,
        digest_hex: str,
        meta_payload: dict[str, Any],
        data_cursor: dict[str, Any],
        trunk_state_bytes: bytes | None,
        trunk_state_dict: dict[str, Any] | None,
        trunk_state_path: Path | None = None,
    ) -> None:
        self.manifest_bytes = manifest_bytes
        self.digest_hex = digest_hex
        self.meta_payload = meta_payload
        self.data_cursor = data_cursor
        self.trunk_state_bytes = trunk_state_bytes
        self.trunk_state_dict = trunk_state_dict
        self.trunk_state_path = trunk_state_path
        self.held_s = None


def _unlink_quietly(path: Path | None) -> None:
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


class _AbortJob:
    __slots__ = ("reason", "trunk_state_path")

    def __init__(self, reason: str, trunk_state_path: Path | None = None) -> None:
        self.reason = reason
        self.trunk_state_path = trunk_state_path


class _StopSentinel:
    pass


class AsyncLocalCheckpointWriter:
    """Single-worker background disk writer for local checkpoints."""

    def __init__(
        self,
        *,
        root_dir: Path,
        min_free_bytes: int = 60 << 30,
        keep_count: int = DEFAULT_LOCAL_CKPT_KEEP_COUNT,
        max_queue_items: int = 64,
        max_queue_bytes: int = 256 << 20,
        io_workers: int = 4,
        fsync_fn: Callable[[int], None] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.min_free_bytes = max(0, int(min_free_bytes))
        _env_keep = os.environ.get("MESH_LOCAL_CKPT_KEEP_COUNT")
        if _env_keep is not None and _env_keep.strip():
            try:
                keep_count = max(1, int(_env_keep.strip()))
            except ValueError:
                _LOG.warning(
                    "Ignoring invalid MESH_LOCAL_CKPT_KEEP_COUNT; using default=%d",
                    keep_count,
                )
        self.keep_count = max(1, int(keep_count))
        self.max_queue_bytes = max(1, int(max_queue_bytes))
        _env_io = os.environ.get("MESH_CKPT_IO_WORKERS")
        if _env_io is not None and _env_io.strip():
            io_workers = max(1, int(_env_io.strip()))
        self.io_workers = max(1, int(io_workers))
        _env_q = os.environ.get("MESH_CKPT_MAX_QUEUE_ITEMS")
        if _env_q is not None and _env_q.strip():
            max_queue_items = max(2, int(_env_q.strip()))
        elif _env_io is not None and self.io_workers <= 1:
            max_queue_items = 2
        self._custom_fsync = fsync_fn is not None
        self._fsync = fsync_fn or os.fsync
        # Learner-local write queue budget (ckpt_write_queue_mib).  0 = the base behaviour above.
        # With a budget the capture is held only while more than that many bytes of chunks wait
        # for the disk, so the bound is in bytes alone and the item bound is lifted.
        self._queue_budget_bytes = max(0, int(_local_option("ckpt_write_queue_mib"))) << 20
        self._link_unchanged = bool(_local_option("ckpt_link_unchanged_banks"))
        self._report_hold = self._queue_budget_bytes > 0 or self._link_unchanged
        if self._queue_budget_bytes > 0:
            self.max_queue_bytes = self._queue_budget_bytes
        self._q: queue.Queue[Any] = queue.Queue(
            maxsize=0 if self._queue_budget_bytes > 0 else max(2, int(max_queue_items)))
        self._peak_queued_bytes = 0
        self._enqueue_blocked_s = 0.0
        self._begin_mono = 0.0
        self._current_step_dir: Path | None = None
        self._lock = threading.Lock()
        self._bytes_cond = threading.Condition(self._lock)
        self._queued_bytes = 0
        self._idle = threading.Event()
        self._idle.set()
        self._active = False
        self._closed = False
        self._last_error: str | None = None
        self._refusal_lock = threading.Lock()
        self._housekeeping_refusal: dict[str, Any] | None = None
        # Size of the last checkpoint that had to be stopped because writing it
        # would have taken free space below the floor.  begin() refuses up front
        # until the disk has room for that many bytes above the floor.
        self._low_disk_needed_bytes = 0
        self._incremental_hardlink = self._incremental_hardlink_enabled()
        print(
            "CHECKPOINT_INCREMENTAL_CONFIG "
            + json.dumps(
                {
                    "incremental_hardlink": self._incremental_hardlink,
                    "nonblocking_write": self._nonblocking_mode(),
                    "io_workers": self.io_workers,
                    "max_queue_bytes": self.max_queue_bytes,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        self._thread = threading.Thread(
            target=self._run,
            name="async-local-checkpoint",
            daemon=True,
        )
        self._thread.start()

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def _alert(self, payload: dict[str, Any]) -> None:
        refusal = {
            "kind": "local_checkpoint",
            "reason": str(payload.get("reason") or "checkpoint_alert"),
            **{k: v for k, v in payload.items() if k != "reason"},
        }
        with self._refusal_lock:
            self._housekeeping_refusal = refusal
        print(f"LEGACY_TRUNK_CHECKPOINT_ALERT {json.dumps(payload, sort_keys=True)}", flush=True)
        self._ops().note_alert(payload)   # operations lane: counted, said, shown; changes nothing

    def housekeeping_refusals(self) -> list[dict[str, Any]]:
        """Current unresolved housekeeping refusals (e.g. skipped checkpoint due to low disk or write error)."""
        with self._refusal_lock:
            return [dict(self._housekeeping_refusal)] if self._housekeeping_refusal is not None else []

    def _ops(self):
        ops = self.__dict__.get("_ckpt_ops")
        if ops is None:
            from mesh.runtime.checkpoint_ops import CheckpointOps
            ops = self.__dict__["_ckpt_ops"] = CheckpointOps(floor_bytes=self.min_free_bytes, where=str(self.root_dir))
        return ops

    def ops_status(self) -> dict[str, Any]:
        """Whether local checkpoints are being written (``on``), and why not: see ``checkpoint_ops``."""
        return self._ops().status()

    def _free_bytes(self) -> int:
        probe = self.root_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return shutil.disk_usage(probe).free

    def _prune_non_latest_under_pressure(self) -> int:
        """Delete strictly older backup checkpoints (never the ``latest.json`` target or pinned dirs) under low disk."""
        if not local_ckpt_pressure_prune_enabled():
            return 0
        if not self.root_dir.is_dir():
            return 0
        latest_json = self.root_dir / "latest.json"
        if not latest_json.is_file():
            return 0
        try:
            meta = json.loads(latest_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return 0
        raw_dir = meta.get("dir") if isinstance(meta, dict) else None
        if not raw_dir or not isinstance(raw_dir, str):
            return 0
        protected_name = Path(raw_dir).name
        if not protected_name:
            return 0
        saved = sorted(
            [d for d in self.root_dir.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=_step_sort_key,
        )
        if len(saved) <= 1:
            return 0
        protected_dir = next((d for d in saved if d.name == protected_name), None)
        if protected_dir is None or not (protected_dir / "manifest.cbor").is_file():
            return 0
        pruned = 0
        for cand in saved:
            if cand.name == protected_name:
                continue
            if is_checkpoint_dir_pinned(cand):
                continue
            shutil.rmtree(cand, ignore_errors=True)
            pruned += 1
        return pruned

    def begin(self, *, step: int, tokens: int, expected_bytes: int = 0) -> bool:
        """Start an async checkpoint job; returns False (with alert) if busy or low on disk.

        ``expected_bytes`` is the caller's estimate of the checkpoint size, when it
        has one.  The floor is also enforced while writing (see ``_run``).
        """
        with self._lock:
            if self._closed:
                return False
            if self._active:
                self._alert({"reason": "previous_checkpoint_in_progress", "step": int(step), "tokens": int(tokens)})
                return False
            try:
                free = self._free_bytes()
            except OSError as exc:
                self._last_error = str(exc)
                self._alert({"reason": "disk_usage_check_failed", "step": int(step), "error": str(exc)})
                return False
            if self.min_free_bytes > 0 and free < self.min_free_bytes:
                pruned = self._prune_non_latest_under_pressure()
                if pruned > 0:
                    try:
                        free = self._free_bytes()
                    except OSError:
                        pass
            if self.min_free_bytes > 0 and free < self.min_free_bytes:
                self._alert({
                    "reason": "low_disk_space",
                    "step": int(step),
                    "free_gib": round(free / float(1 << 30), 2),
                    "min_free_gib": round(self.min_free_bytes / float(1 << 30), 2),
                })
                return False
            need = max(0, int(expected_bytes), int(self._low_disk_needed_bytes))
            if self.min_free_bytes > 0 and need > 0 and free < need + self.min_free_bytes:
                self._alert({
                    "reason": "low_disk_space_for_checkpoint",
                    "step": int(step),
                    "free_gib": round(free / float(1 << 30), 2),
                    "min_free_gib": round(self.min_free_bytes / float(1 << 30), 2),
                    "checkpoint_gib": round(need / float(1 << 30), 2),
                    "checkpoint_bytes": int(need),
                })
                return False
            self._active = True
            self._idle.clear()
            self._peak_queued_bytes = 0
            self._enqueue_blocked_s = 0.0
            self._begin_mono = time.monotonic()
            self._current_step_dir = self.root_dir / f"step_{int(step):06d}_{int(tokens)}"
        step_dir = self.root_dir / f"step_{int(step):06d}_{int(tokens)}"
        self._q.put(_BeginJob(step=step, tokens=tokens, step_dir=step_dir))
        return True

    def enqueue_chunk(self, digest: str, raw: bytes) -> None:
        """Submit one chunk payload to the background disk writer with bounded RAM."""
        nbytes = len(raw)
        with self._bytes_cond:
            waited_from = None
            while self._active and not self._closed and self._queued_bytes > 0 and (
                self._queued_bytes + nbytes > self.max_queue_bytes
            ):
                if waited_from is None:
                    waited_from = time.monotonic()
                self._bytes_cond.wait(timeout=0.5)
            if waited_from is not None:
                self._enqueue_blocked_s += time.monotonic() - waited_from
            if not self._active or self._closed:
                return
            self._queued_bytes += nbytes
            if self._queued_bytes > self._peak_queued_bytes:
                self._peak_queued_bytes = self._queued_bytes
        self._q.put(_ChunkItem(digest, raw))

    def link_unchanged_enabled(self) -> bool:
        """True when this learner chose to link, not re-read, chunks proven unchanged."""
        return self._link_unchanged

    def plan_links(self, chunks, directories) -> list | None:
        """Find, for every (digest, size) of ``chunks``, a file of that name and exactly that size
        in one of ``directories`` (earlier local checkpoints, never the one being written).

        Returns one source path per chunk, or None when any chunk has no such file: the caller
        then derives the object again, so a manifest never names a chunk that is not on disk.
        Runs on the capturing thread; nothing prunes a checkpoint directory while a capture is open.
        """
        with self._lock:
            current = self._current_step_dir if self._active else None
        if current is None:
            return None
        try:
            current_real = current.resolve()
        except OSError:
            return None
        candidates = []
        for directory in directories:
            try:
                d = Path(directory)
                if d.is_dir() and d.resolve() != current_real:
                    candidates.append(d)
            except OSError:
                continue
        sources = []
        for digest, nbytes in chunks:
            found = None
            if type(digest) is str and len(digest) == 64:
                for d in candidates:
                    try:
                        st = os.stat(d / digest, follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISREG(st.st_mode) and st.st_size == int(nbytes):
                        found = d / digest
                        break
            if found is None:
                return None
            sources.append(found)
        return sources

    def enqueue_links(self, chunks, sources) -> None:
        """Queue chunks whose bytes are the files ``sources`` (from ``plan_links``); no payload in memory."""
        with self._lock:
            if not self._active or self._closed:
                return
        for (digest, nbytes), source in zip(chunks, sources, strict=True):
            self._q.put(_LinkItem(digest, nbytes, source))

    def submit_snapshot(
        self,
        snapshot: Any,
        *,
        meta_payload: dict[str, Any],
        data_cursor: dict[str, Any],
        trunk_state_bytes: bytes | None = None,
        trunk_state_dict: dict[str, Any] | None = None,
        trunk_state_path: Path | None = None,
    ) -> None:
        """Hand a bounded copy-only CPU snapshot to the writer thread for background hashing & IO."""
        with self._lock:
            if not self._active or self._closed:
                _unlink_quietly(trunk_state_path)
                return
        self._q.put(
            _SnapshotJob(
                snapshot=snapshot,
                meta_payload=dict(meta_payload),
                data_cursor=dict(data_cursor) if isinstance(data_cursor, dict) else {},
                trunk_state_bytes=trunk_state_bytes,
                trunk_state_dict=trunk_state_dict,
                trunk_state_path=trunk_state_path,
            )
        )

    def abort(self, reason: str = "capture_error", *, trunk_state_path: Path | None = None) -> None:
        with self._lock:
            if not self._active or self._closed:
                _unlink_quietly(trunk_state_path)
                return
        self._q.put(_AbortJob(reason, trunk_state_path=trunk_state_path))

    def finish(
        self,
        *,
        manifest_bytes: bytes,
        digest_hex: str,
        meta_payload: dict[str, Any],
        data_cursor: dict[str, Any],
        trunk_state_bytes: bytes | None = None,
        trunk_state_dict: dict[str, Any] | None = None,
        trunk_state_path: Path | None = None,
        held_s: float | None = None,
    ) -> None:
        """Hand finalization, fsync, atomic latest.json promotion, and pruning to the writer thread."""
        with self._lock:
            if not self._active or self._closed:
                _unlink_quietly(trunk_state_path)
                return
        job = _FinishJob(
            manifest_bytes=manifest_bytes,
            digest_hex=digest_hex,
            meta_payload=dict(meta_payload),
            data_cursor=dict(data_cursor) if isinstance(data_cursor, dict) else {},
            trunk_state_bytes=trunk_state_bytes,
            trunk_state_dict=trunk_state_dict,
            trunk_state_path=trunk_state_path,
        )
        # From begin() to this call the capturing (training) thread was held by the checkpoint.
        job.held_s = (time.monotonic() - self._begin_mono) if held_s is None else float(held_s)
        self._q.put(job)

    def finish_pending(self, pending, *, meta_payload: dict[str, Any], data_cursor: dict[str, Any],
                       trunk_state_dict: dict[str, Any] | None = None, trunk_state_path: Path | None = None) -> None:
        """Learner-local ckpt_deferred_hash_mib: the capture returned while its chunks are still packed and
        hashed (``PendingBundle``). The capturing thread goes on from here; a thread of this writer waits for
        the capture to complete and then hands the finalization over as ``finish`` does. A failure of the
        background work abandons the checkpoint (the step directory is removed, ``latest.json`` stays)."""
        held = time.monotonic() - self._begin_mono

        def _complete() -> None:
            try:
                bundle = pending.resolve()
            except BaseException as exc:  # noqa: BLE001 - the checkpoint is abandoned, with its reason
                self.abort(f"deferred_hash_error:{type(exc).__name__}:{exc}", trunk_state_path=trunk_state_path)
                return
            self.finish(manifest_bytes=bundle.manifest, digest_hex=bundle.digest.hex(), meta_payload=meta_payload,
                        data_cursor=data_cursor, trunk_state_dict=trunk_state_dict, trunk_state_path=trunk_state_path,
                        held_s=held)
        threading.Thread(target=_complete, name="ckpt-deferred-finish", daemon=True).start()

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout=timeout)

    def close(self, timeout_s: float = 30.0) -> None:
        with self._bytes_cond:
            if self._closed:
                return
            self._closed = True
            self._bytes_cond.notify_all()
        self._q.put(_StopSentinel())
        self._thread.join(timeout=timeout_s)

    @staticmethod
    def _nonblocking_mode() -> bool:
        raw = os.environ.get("MESH_CKPT_NONBLOCKING_WRITE", "0").strip().lower()
        return raw not in ("0", "false", "no", "off", "")

    @staticmethod
    def _incremental_hardlink_enabled() -> bool:
        raw = os.environ.get("MESH_CKPT_INCREMENTAL_HARDLINK", "0").strip().lower()
        return raw not in ("0", "false", "no", "off", "")

    def _scan_prev_chunks(self, current_step_dir: Path) -> dict[str, Path]:
        """Return {64-hex-digest: Path} from the currently promoted latest.json checkpoint."""
        latest_path = self.root_dir / "latest.json"
        if not latest_path.is_file():
            return {}
        try:
            meta = json.loads(latest_path.read_text(encoding="utf-8"))
            prev_dir_raw = meta.get("dir")
            if not prev_dir_raw:
                return {}
            prev_dir = Path(prev_dir_raw)
            if not prev_dir.is_dir() or prev_dir.resolve() == current_step_dir.resolve():
                return {}
            chunks: dict[str, Path] = {}
            with os.scandir(prev_dir) as it:
                for entry in it:
                    name = entry.name
                    if len(name) == 64 and entry.is_file(follow_symlinks=False):
                        chunks[name] = Path(entry.path)
            return chunks
        except Exception:
            return {}

    def _write_and_advise(self, path: Path, raw: bytes, *, do_fsync: bool = False) -> None:
        defer_sync = (not do_fsync) and self._nonblocking_mode()
        with open(path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            if do_fsync:
                self._fsync(fh.fileno())
            elif not defer_sync and len(raw) >= 262144:
                # On Linux POSIX_FADV_DONTNEED is a no-op on dirty pages; flush
                # large checkpoint chunks before advising so UMA page cache does
                # not balloon by 15+ GiB during local checkpointing.
                fdatasync = self._fsync if self._custom_fsync else getattr(os, "fdatasync", self._fsync)
                fdatasync(fh.fileno())
            if not defer_sync:
                _advise_dontneed(fh.fileno(), len(raw))

    def _sync_and_advise_paths(self, paths: list[Path]) -> None:
        fdatasync = self._fsync if self._custom_fsync else getattr(os, "fdatasync", self._fsync)
        for p in paths:
            fd = os.open(p, os.O_RDONLY)
            try:
                fdatasync(fd)
                _advise_dontneed(fd, 1 << 20)
            finally:
                os.close(fd)

    def _fsync_dir(self, path: Path) -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            self._fsync(fd)
        finally:
            os.close(fd)

    def _run(self) -> None:
        current: _BeginJob | None = None
        job_failed = False
        started_s = 0.0
        io_pool = (
            ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="async-ckpt-io")
            if self.io_workers > 1
            else None
        )
        in_flight: list[Any] = []
        seen_digests: set[str] = set()
        prev_chunks: dict[str, Path] = {}
        stats = {"chunks_hardlinked": 0, "chunks_written": 0, "bytes_hardlinked": 0, "bytes_written": 0}
        # Chunks taken by reference (no payload passed through memory); reported only in the hold line.
        ref_stats = {"chunks": 0, "bytes": 0}
        stats_lock = threading.Lock()
        unsynced_paths: list[Path] = []
        unsynced_lock = threading.Lock()
        defer_chunk_sync = self._nonblocking_mode()
        # Floor enforcement while writing: "hit" is set by the first chunk whose
        # write would take free space below min_free_bytes; "offered" counts the
        # bytes of every distinct chunk of this job, written or not, so the full
        # checkpoint size is known when the job is abandoned.
        low_disk = {"hit": False, "offered": 0}

        def _release_memory_after_abandon(step: int) -> None:
            # Same release the saved path does: a capture that streamed tens of GB through
            # this process leaves that much free heap resident unless it is trimmed.
            try:
                import gc as _gc
                import mesh.runtime.host_memory_reclaim as _hmr
                _gc.collect()
                _hmr.trim_process_heap()
                _hmr.reclaim_host_memory(reason=f"abandoned_checkpoint_step_{int(step)}")
            except Exception:
                pass

        def _note_low_disk_abort(step: int) -> None:
            _release_memory_after_abandon(step)
            if not low_disk["hit"]:
                return
            offered = int(low_disk["offered"])
            try:
                free = self._free_bytes()
            except OSError:
                free = -1
            with self._lock:
                self._low_disk_needed_bytes = max(self._low_disk_needed_bytes, offered)
                self._last_error = "low_disk_space_mid_checkpoint"
            self._alert({
                "reason": "low_disk_space_mid_checkpoint",
                "step": int(step),
                "checkpoint_bytes": offered,
                "checkpoint_gib": round(offered / float(1 << 30), 2),
                "free_gib": round(free / float(1 << 30), 2),
                "min_free_gib": round(self.min_free_bytes / float(1 << 30), 2),
            })

        def _release_bytes(nbytes: int) -> None:
            with self._bytes_cond:
                self._queued_bytes = max(0, self._queued_bytes - nbytes)
                self._bytes_cond.notify_all()

        def _flush_unsynced_batch(*, force: bool = False, step: int | None = None) -> bool:
            nonlocal job_failed
            batch: list[Path] = []
            with unsynced_lock:
                if force or len(unsynced_paths) >= 32:
                    batch = list(unsynced_paths)
                    unsynced_paths.clear()
            if batch:
                try:
                    self._sync_and_advise_paths(batch)
                except OSError as exc:
                    job_failed = True
                    with self._lock:
                        self._last_error = f"chunk_sync_failed:{exc}"
                    self._alert({
                        "reason": "chunk_sync_failed",
                        "step": int(step) if step is not None else -1,
                        "error": str(exc),
                    })
                    return False
            return not job_failed

        def _write_one_chunk(step_dir: Path, step: int, digest: str, raw: bytes) -> None:
            nbytes = len(raw)
            try:
                cpath = step_dir / digest
                if not cpath.exists():
                    prev_path = prev_chunks.get(digest)
                    linked = False
                    if prev_path is not None:
                        try:
                            if prev_path.stat().st_size == nbytes:
                                os.link(prev_path, cpath)
                                linked = True
                        except OSError:
                            linked = False
                    if linked:
                        with stats_lock:
                            stats["chunks_hardlinked"] += 1
                            stats["bytes_hardlinked"] += nbytes
                    else:
                        if self.min_free_bytes > 0:
                            if low_disk["hit"] or self._free_bytes() - nbytes < self.min_free_bytes:
                                low_disk["hit"] = True
                                raise OSError(errno.ENOSPC, "low_disk_space_mid_checkpoint")
                        self._write_and_advise(cpath, raw, do_fsync=False)
                        with stats_lock:
                            stats["chunks_written"] += 1
                            stats["bytes_written"] += nbytes
                        if defer_chunk_sync:
                            with unsynced_lock:
                                unsynced_paths.append(cpath)
            finally:
                raw = b""
                _release_bytes(nbytes)

        def _link_one_chunk(step_dir: Path, step: int, digest: str, nbytes: int, source: Path) -> None:
            """Place an earlier checkpoint's file as this checkpoint's chunk, or fail the whole job."""
            cpath = step_dir / digest
            if cpath.exists():
                return
            if source.stat().st_size != nbytes:
                raise OSError(errno.EIO, f"chunk_link_source_size_differs:{digest}")
            try:
                os.link(source, cpath)
            except OSError:
                # A volume without hard links: copy the file instead (space is checked like a write).
                if self.min_free_bytes > 0:
                    if low_disk["hit"] or self._free_bytes() - nbytes < self.min_free_bytes:
                        low_disk["hit"] = True
                        raise OSError(errno.ENOSPC, "low_disk_space_mid_checkpoint")
                shutil.copyfile(source, cpath)
                if cpath.stat().st_size != nbytes:
                    raise OSError(errno.EIO, f"chunk_copy_size_differs:{digest}")
                with stats_lock:
                    stats["chunks_written"] += 1
                    stats["bytes_written"] += nbytes
                if defer_chunk_sync:
                    with unsynced_lock:
                        unsynced_paths.append(cpath)
                else:
                    self._sync_and_advise_paths([cpath])
                return
            with stats_lock:
                stats["chunks_hardlinked"] += 1
                stats["bytes_hardlinked"] += nbytes
                ref_stats["chunks"] += 1
                ref_stats["bytes"] += nbytes

        def _drain_in_flight(*, step: int | None = None) -> bool:
            nonlocal job_failed
            if not in_flight:
                return not job_failed
            pending = list(in_flight)
            in_flight.clear()
            for fut in pending:
                try:
                    fut.result()
                except Exception as exc:
                    job_failed = True
                    with self._lock:
                        self._last_error = str(exc)
                    self._alert({
                        "reason": "chunk_write_failed",
                        "step": int(step) if step is not None else -1,
                        "error": str(exc),
                    })
            return not job_failed

        try:
            while True:
                item = self._q.get()
                if isinstance(item, _StopSentinel):
                    _drain_in_flight(step=current.step if current is not None else None)
                    seen_digests.clear()
                    with unsynced_lock:
                        unsynced_paths.clear()
                    if current is not None:
                        shutil.rmtree(current.step_dir, ignore_errors=True)
                    with self._bytes_cond:
                        self._active = False
                        self._queued_bytes = 0
                        self._bytes_cond.notify_all()
                        self._idle.set()
                    return
                if isinstance(item, _BeginJob):
                    _drain_in_flight(step=current.step if current is not None else None)
                    seen_digests.clear()
                    with unsynced_lock:
                        unsynced_paths.clear()
                    current = item
                    job_failed = False
                    low_disk["hit"] = False
                    low_disk["offered"] = 0
                    started_s = time.monotonic()
                    with stats_lock:
                        stats["chunks_hardlinked"] = 0
                        stats["chunks_written"] = 0
                        stats["bytes_hardlinked"] = 0
                        stats["bytes_written"] = 0
                        ref_stats["chunks"] = 0
                        ref_stats["bytes"] = 0
                    prev_chunks = (
                        self._scan_prev_chunks(current.step_dir)
                        if self._incremental_hardlink
                        else {}
                    )
                    try:
                        self.root_dir.mkdir(parents=True, exist_ok=True)
                        if current.step_dir.exists():
                            shutil.rmtree(current.step_dir)
                        current.step_dir.mkdir(parents=True, exist_ok=True)
                    except Exception as exc:
                        job_failed = True
                        with self._lock:
                            self._last_error = str(exc)
                        self._alert({"reason": "begin_failed", "step": current.step, "error": str(exc)})
                    continue
                if isinstance(item, _LinkItem):
                    if current is not None and item.digest not in seen_digests:
                        low_disk["offered"] += item.nbytes
                    if current is None or job_failed or item.digest in seen_digests:
                        continue
                    seen_digests.add(item.digest)
                    try:
                        # On the writer thread itself: a link is one system call, and a failure
                        # stops the job before anything else of it is queued behind.
                        _link_one_chunk(current.step_dir, current.step, item.digest, item.nbytes, item.source)
                    except Exception as exc:
                        job_failed = True
                        with self._lock:
                            self._last_error = str(exc)
                        self._alert({"reason": "chunk_link_failed", "step": current.step, "error": str(exc)})
                    continue
                if isinstance(item, _ChunkItem):
                    nbytes = len(item.raw)
                    if current is not None and item.digest not in seen_digests:
                        low_disk["offered"] += nbytes
                        if low_disk["hit"]:
                            seen_digests.add(item.digest)
                    if current is None or job_failed or item.digest in seen_digests:
                        item = None
                        _release_bytes(nbytes)
                        continue
                    seen_digests.add(item.digest)
                    if io_pool is not None:
                        # Reap completed futures to keep list bounded and surface errors early.
                        if len(in_flight) >= self.io_workers * 4:
                            still = []
                            for fut in in_flight:
                                if fut.done():
                                    try:
                                        fut.result()
                                    except Exception as exc:
                                        job_failed = True
                                        with self._lock:
                                            self._last_error = str(exc)
                                        self._alert({"reason": "chunk_write_failed", "step": current.step, "error": str(exc)})
                                else:
                                    still.append(fut)
                            in_flight[:] = still
                            if defer_chunk_sync:
                                _flush_unsynced_batch(force=False, step=current.step)
                        if job_failed:
                            item = None
                            _release_bytes(nbytes)
                            continue
                        try:
                            fut = io_pool.submit(_write_one_chunk, current.step_dir, current.step, item.digest, item.raw)
                            in_flight.append(fut)
                        except Exception as exc:
                            job_failed = True
                            with self._lock:
                                self._last_error = str(exc)
                            self._alert({"reason": "chunk_submit_failed", "step": current.step, "error": str(exc)})
                            _release_bytes(nbytes)
                        finally:
                            item = None
                    else:
                        try:
                            _write_one_chunk(current.step_dir, current.step, item.digest, item.raw)
                            if defer_chunk_sync:
                                _flush_unsynced_batch(force=False, step=current.step)
                        except Exception as exc:
                            job_failed = True
                            with self._lock:
                                self._last_error = str(exc)
                            self._alert({"reason": "chunk_write_failed", "step": current.step, "error": str(exc)})
                        finally:
                            item = None
                    continue
                if isinstance(item, _SnapshotJob):
                    if current is None or job_failed:
                        _unlink_quietly(item.trunk_state_path)
                        item = None
                        continue
                    try:
                        from mesh.backends.spark_gb10.checkpoint import serialize_bounded_snapshot

                        def _bg_put(digest: str, raw: bytes) -> None:
                            if digest in seen_digests:
                                return
                            seen_digests.add(digest)
                            low_disk["offered"] += len(raw)
                            if low_disk["hit"]:
                                return
                            if io_pool is not None:
                                fut = io_pool.submit(_write_one_chunk, current.step_dir, current.step, digest, raw)
                                in_flight.append(fut)
                            else:
                                _write_one_chunk(current.step_dir, current.step, digest, raw)

                        bundle = serialize_bounded_snapshot(
                            item.snapshot,
                            directory=current.step_dir,
                            put_chunk=_bg_put,
                            write_manifest=False,
                        )
                        item = _FinishJob(
                            manifest_bytes=bundle.manifest,
                            digest_hex=bundle.digest.hex(),
                            meta_payload=item.meta_payload,
                            data_cursor=item.data_cursor,
                            trunk_state_bytes=item.trunk_state_bytes,
                            trunk_state_dict=item.trunk_state_dict,
                            trunk_state_path=item.trunk_state_path,
                        )
                    except Exception as exc:
                        job_failed = True
                        _unlink_quietly(item.trunk_state_path)
                        with self._lock:
                            self._last_error = str(exc)
                        self._alert({"reason": "snapshot_serialize_failed", "step": current.step, "error": str(exc)})
                        item = _FinishJob(
                            manifest_bytes=b"",
                            digest_hex="",
                            meta_payload=item.meta_payload,
                            data_cursor=item.data_cursor,
                            trunk_state_bytes=None,
                            trunk_state_dict=None,
                            trunk_state_path=None,
                        )
                    # Fall through directly into _FinishJob handling below!
                if isinstance(item, _AbortJob):
                    _drain_in_flight(step=current.step if current is not None else None)
                    seen_digests.clear()
                    with unsynced_lock:
                        unsynced_paths.clear()
                    _unlink_quietly(item.trunk_state_path)
                    if current is not None:
                        shutil.rmtree(current.step_dir, ignore_errors=True)
                        self._alert({"reason": item.reason, "step": current.step})
                        _note_low_disk_abort(current.step)
                    current = None
                    job_failed = False
                    with self._bytes_cond:
                        self._active = False
                        self._queued_bytes = 0
                        self._bytes_cond.notify_all()
                        self._idle.set()
                    continue
                if isinstance(item, _FinishJob):
                    _drain_in_flight(step=current.step if current is not None else None)
                    if defer_chunk_sync:
                        _flush_unsynced_batch(force=True, step=current.step if current is not None else None)
                    seen_digests.clear()
                    with unsynced_lock:
                        unsynced_paths.clear()
                    if current is None:
                        _unlink_quietly(item.trunk_state_path)
                        with self._lock:
                            self._active = False
                            self._idle.set()
                        continue
                    if job_failed:
                        _unlink_quietly(item.trunk_state_path)
                        shutil.rmtree(current.step_dir, ignore_errors=True)
                        _note_low_disk_abort(current.step)
                        current = None
                        job_failed = False
                        with self._lock:
                            self._active = False
                            self._idle.set()
                        continue
                    try:
                        self._write_and_advise(current.step_dir / "manifest.cbor", item.manifest_bytes, do_fsync=True)
                        cursor_bytes = json.dumps(item.data_cursor, sort_keys=True).encode("utf-8")
                        self._write_and_advise(current.step_dir / "data_cursor.json", cursor_bytes, do_fsync=True)
                        if isinstance(item.data_cursor, dict) and "member" in item.data_cursor:
                            self._write_and_advise(current.step_dir / "canon_cursor.json", cursor_bytes, do_fsync=True)
                        if item.trunk_state_path is not None and Path(item.trunk_state_path).is_file():
                            tpath = current.step_dir / "trunk_learner_state.pt"
                            if Path(item.trunk_state_path).resolve() != tpath.resolve():
                                os.replace(item.trunk_state_path, tpath)
                            with open(tpath, "rb") as fh:
                                self._fsync(fh.fileno())
                                _advise_dontneed(fh.fileno(), os.fstat(fh.fileno()).st_size)
                            item.trunk_state_path = None
                        elif item.trunk_state_bytes is not None:
                            self._write_and_advise(
                                current.step_dir / "trunk_learner_state.pt",
                                item.trunk_state_bytes,
                                do_fsync=True,
                            )
                            item.trunk_state_bytes = None
                        elif item.trunk_state_dict is not None:
                            import torch
                            tpath = current.step_dir / "trunk_learner_state.pt"
                            with open(tpath, "wb") as fh:
                                torch.save(item.trunk_state_dict, fh)
                                fh.flush()
                                self._fsync(fh.fileno())
                                _advise_dontneed(fh.fileno(), fh.tell())
                            item.trunk_state_dict = None
                        self._fsync_dir(current.step_dir)

                        meta = dict(item.meta_payload)
                        meta["dir"] = str(current.step_dir)
                        meta["digest_hex"] = item.digest_hex
                        meta["data_cursor"] = item.data_cursor
                        from mesh.runtime import local_checkpoint_fallback as _fallback
                        if _fallback.enabled():
                            # learner-local ckpt_fallback_previous: the directory's own copy of its description,
                            # so that a start can select it when a newer checkpoint is refused
                            _fallback.write_dir_meta(
                                current.step_dir, meta,
                                lambda path, raw: self._write_and_advise(path, raw, do_fsync=True))
                            self._fsync_dir(current.step_dir)
                        tmp = self.root_dir / f".latest.{os.getpid()}.{threading.get_ident()}.tmp"
                        self._write_and_advise(
                            tmp,
                            json.dumps(meta, sort_keys=True).encode("utf-8"),
                            do_fsync=True,
                        )
                        os.replace(tmp, self.root_dir / "latest.json")
                        self._fsync_dir(self.root_dir)

                        saved = sorted(
                            [d for d in self.root_dir.iterdir() if d.is_dir() and d.name.startswith("step_")],
                            key=_step_sort_key,
                        )
                        for old in saved[:-self.keep_count]:
                            if is_checkpoint_dir_pinned(old):
                                continue
                            shutil.rmtree(old, ignore_errors=True)

                        dt_s = round(time.monotonic() - started_s, 3)
                        with stats_lock:
                            saved_stats = dict(stats)
                        print(
                            f"LEGACY_TRUNK_CHECKPOINT_SAVED {json.dumps({'step': current.step, 'tokens': current.tokens, 'dir': str(current.step_dir), 'digest': item.digest_hex[:16], 'next_data_pos': item.data_cursor.get('next_data_pos'), 'trunk_versions': meta.get('trunk_versions', {}), 'async_write_s': dt_s, **saved_stats}, sort_keys=True)}",
                            flush=True,
                        )
                        with self._refusal_lock:
                            self._housekeeping_refusal = None
                        self._ops().note_saved()
                        if self._report_hold:
                            with self._lock:
                                hold = {
                                    "step": current.step,
                                    "trainer_held_s": round(float(item.held_s), 3) if item.held_s is not None else None,
                                    "enqueue_blocked_s": round(self._enqueue_blocked_s, 3),
                                    "peak_queued_bytes": int(self._peak_queued_bytes),
                                    "queue_budget_bytes": int(self.max_queue_bytes),
                                    "background_write_s": dt_s,
                                    "chunks_linked_by_reference": int(ref_stats["chunks"]),
                                    "bytes_linked_by_reference": int(ref_stats["bytes"]),
                                }
                            print(f"CHECKPOINT_WRITER_HOLD {json.dumps(hold, sort_keys=True)}", flush=True)
                        item = None
                        try:
                            import gc as _gc
                            from mesh.runtime.host_memory_reclaim import reclaim_host_memory, trim_process_heap
                            _gc.collect()
                            trim_process_heap()
                            reclaim_host_memory(
                                reason=f"post_checkpoint_step_{current.step}",
                                fadvise_paths=(current.step_dir,),
                            )
                        except Exception:
                            pass
                    except Exception as exc:
                        _unlink_quietly(getattr(item, "trunk_state_path", None))
                        with self._lock:
                            self._last_error = str(exc)
                        self._alert({"reason": "write_error", "step": current.step, "error": str(exc)})
                        shutil.rmtree(current.step_dir, ignore_errors=True)
                    finally:
                        item = None
                        current = None
                        job_failed = False
                        with self._bytes_cond:
                            self._active = False
                            self._queued_bytes = 0
                            self._bytes_cond.notify_all()
                            self._idle.set()
        finally:
            if io_pool is not None:
                io_pool.shutdown(wait=True)
