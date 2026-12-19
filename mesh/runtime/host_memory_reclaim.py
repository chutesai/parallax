"""Host memory diagnostics and shrinker/page-cache reclaim for UMA hosts.

On unified-memory GB10 hosts, freed GPU page-pool allocations retained by the
kernel driver are not counted in ``/proc/meminfo`` ``Cached`` or ``Slab`` and
therefore understate ``MemAvailable`` until the kernel shrinkers run
(``drop_caches`` 2/3).  This module records full ``/proc/meminfo`` snapshots,
runs ``sync`` + ``drop_caches=3`` (with ``torch.cuda.empty_cache()`` when a
CUDA context is active), and falls back to ``POSIX_FADV_DONTNEED`` when
passwordless sudo is unavailable.
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterable

GIB = 1 << 30
MEMINFO_PATH = Path("/proc/meminfo")
DROP_CACHES_PATH = Path("/proc/sys/vm/drop_caches")
COMPACT_MEMORY_PATH = Path("/proc/sys/vm/compact_memory")

DEFAULT_RECLAIM_TIMEOUT_S = 25.0
DEFAULT_TIMEOUT_KILL_AFTER_S = 5.0
DEFAULT_LOCK_STALE_AFTER_S = 120.0
DEFAULT_LOCK_PATH = (
    Path("/tmp/mesh_host_memory_reclaim.lock")
    if Path("/tmp").is_dir()
    else Path(tempfile.gettempdir()) / "mesh_host_memory_reclaim.lock"
)

DEFAULT_DROP_CACHES_SCRIPT = (
    "echo 3 > /proc/sys/vm/drop_caches; "
    "[ -e /proc/sys/vm/compact_memory ] && echo 1 > /proc/sys/vm/compact_memory || true"
)
DROP_CACHES_ONLY_SCRIPT = "echo 3 > /proc/sys/vm/drop_caches"

_LIBC: Any = None
_LIBC_TRIED = False
_MODE_LOG_LOCK = threading.Lock()
_MODE_LOGGED = False


def _parse_env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def host_memory_reclaim_enabled() -> bool:
    """Return False when MESH_HOST_MEMORY_RECLAIM disables host-level cache/compaction reclaim."""
    return _parse_env_flag("MESH_HOST_MEMORY_RECLAIM", default=True)


def host_memory_compact_enabled() -> bool:
    """Return False when MESH_HOST_MEMORY_COMPACT disables /proc/sys/vm/compact_memory writes."""
    return _parse_env_flag("MESH_HOST_MEMORY_COMPACT", default=True)


def _log_reclaim_mode_once() -> None:
    global _MODE_LOGGED
    with _MODE_LOG_LOCK:
        if _MODE_LOGGED:
            return
        _MODE_LOGGED = True
    reclaim_on = host_memory_reclaim_enabled()
    compact_on = host_memory_compact_enabled() if reclaim_on else False
    print(
        f"HOST_MEMORY_RECLAIM_MODE mode={'enabled' if reclaim_on else 'disabled'} "
        f"reclaim={int(reclaim_on)} compact={int(compact_on)}",
        flush=True,
    )


def trim_process_heap() -> bool:
    """Collect cyclic Python garbage and ask glibc to return free heap arenas to the OS."""
    global _LIBC, _LIBC_TRIED
    try:
        gc.collect()
    except Exception:
        pass
    if not sys.platform.startswith("linux"):
        return False
    if not _LIBC_TRIED:
        _LIBC_TRIED = True
        try:
            lib = ctypes.CDLL("libc.so.6")
            lib.malloc_trim.argtypes = [ctypes.c_size_t]
            lib.malloc_trim.restype = ctypes.c_int
            _LIBC = lib
        except Exception:
            _LIBC = None
    if _LIBC is None:
        return False
    try:
        return bool(_LIBC.malloc_trim(0))
    except Exception:
        return False


def read_meminfo_full(path: Path = MEMINFO_PATH) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def parse_meminfo(text: str) -> dict[str, int]:
    """Parse ``/proc/meminfo`` into bytes keyed by field name."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.split()
        if not parts or not parts[0].isdigit():
            continue
        val = int(parts[0])
        unit = parts[1].lower() if len(parts) > 1 else ""
        out[key.strip()] = val * 1024 if unit == "kb" else val
    return out


def host_meminfo_summary(path: Path = MEMINFO_PATH) -> dict[str, int]:
    fields = parse_meminfo(read_meminfo_full(path))
    total = fields.get("MemTotal", 0)
    free = fields.get("MemFree", 0)
    avail = fields.get("MemAvailable", 0)
    cached = fields.get("Cached", 0)
    buffers = fields.get("Buffers", 0)
    slab = fields.get("Slab", 0)
    anon = fields.get("AnonPages", 0)
    swap_total = fields.get("SwapTotal", 0)
    swap_free = fields.get("SwapFree", 0)
    unaccounted = max(0, total - free - cached - buffers - slab - anon)
    return {
        "mem_total_bytes": total,
        "mem_free_bytes": free,
        "mem_available_bytes": avail,
        "cached_bytes": cached,
        "buffers_bytes": buffers,
        "slab_bytes": slab,
        "anon_bytes": anon,
        "swap_used_bytes": max(0, swap_total - swap_free),
        "unaccounted_bytes": unaccounted,
    }


def advise_dontneed_fd(fd: int, offset: int = 0, length: int = 0) -> bool:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
            return True
        except OSError:
            return False
    return False


def advise_dontneed_path(path: Path, *, min_bytes: int = 65536, max_files: int = 4096) -> int:
    """Advise POSIX_FADV_DONTNEED on a file or directory tree; returns files advised."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return 0
    root = Path(path)
    if not root.exists():
        return 0
    advised = 0

    def _one(fp: Path) -> None:
        nonlocal advised
        if advised >= max_files:
            return
        try:
            fd = os.open(fp, os.O_RDONLY)
        except OSError:
            return
        try:
            st = os.fstat(fd)
            if st.st_size >= min_bytes:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                advised += 1
        except OSError:
            pass
        finally:
            os.close(fd)

    if root.is_file():
        _one(root)
        return advised
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if advised >= max_files:
                return advised
            _one(Path(dirpath) / name)
    return advised


def _drop_caches_shell_script(*, compact: bool | None = None) -> str:
    """Return the shell snippet executed under ``sh -c`` for host reclaim."""
    if compact is None:
        compact = host_memory_compact_enabled()
    return DEFAULT_DROP_CACHES_SCRIPT if compact else DROP_CACHES_ONLY_SCRIPT


def _build_sudo_drop_caches_cmd(
    *,
    compact: bool | None = None,
    timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S,
    kill_after_s: float = DEFAULT_TIMEOUT_KILL_AFTER_S,
    use_timeout_wrapper: bool | None = None,
) -> list[str]:
    """Build the argv used for non-root host reclaim.

    When ``timeout`` is available (Linux), wraps ``sh -c <script>`` as
    ``sudo -n -- timeout -k <kill_after> <timeout> sh -c <script>`` so the
    timeout applies directly to the root child and prevents orphaned root shells.
    The inner ``sh -c`` command is byte-identical to the legacy command when
    ``compact`` is enabled (the default).
    """
    script = _drop_caches_shell_script(compact=compact)
    if use_timeout_wrapper is None:
        use_timeout_wrapper = shutil.which("timeout") is not None
    if use_timeout_wrapper:
        return [
            "sudo",
            "-n",
            "--",
            "timeout",
            "-k",
            f"{kill_after_s:g}",
            f"{timeout_s:g}",
            "sh",
            "-c",
            script,
        ]
    return [
        "sudo",
        "-n",
        "sh",
        "-c",
        script,
    ]


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    try:
        if proc_stat.is_file():
            stat_text = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
    except OSError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_lock_info(lock_path: Path) -> tuple[int | None, float | None, float | None]:
    try:
        st = os.stat(lock_path)
    except OSError:
        return None, None, None
    mtime = float(st.st_mtime)
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None, None, mtime
    if not raw:
        return None, None, mtime
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            pid_val = data.get("pid")
            started_val = data.get("started_at")
            pid = int(pid_val) if pid_val is not None else None
            started = float(started_val) if started_val is not None else None
            return pid, started, mtime
    except (ValueError, TypeError):
        pass
    first = raw.split()[0]
    try:
        return int(first), None, mtime
    except ValueError:
        return None, None, mtime


def _is_lock_stale(lock_path: Path, *, stale_after_s: float) -> tuple[bool, int | None]:
    pid, started_at, mtime = _read_lock_info(lock_path)
    if mtime is None:
        return True, None
    age = time.time() - (started_at if started_at is not None else mtime)
    if pid is None:
        # Fresh empty lock file may still be mid-write by an active acquirer.
        return age >= 2.0, None
    if not _pid_is_alive(pid):
        return True, pid
    if age > stale_after_s:
        return True, pid
    return False, pid


class _ReclaimLockHandle:
    def __init__(self, path: Path, inode: int) -> None:
        self.path = path
        self.inode = inode
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            st = os.stat(self.path)
            if st.st_ino == self.inode:
                os.unlink(self.path)
        except OSError:
            pass


def _try_remove_stale_lock(lock_path: Path, *, stale_after_s: float) -> bool:
    """Safely remove a stale lock file without unlinking a newly created successor."""
    try:
        import fcntl
    except ImportError:
        fcntl = None
    try:
        with open(lock_path, "rb") as stale_f:
            if fcntl is not None:
                try:
                    fcntl.flock(stale_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return False
            fd_ino = os.fstat(stale_f.fileno()).st_ino
            try:
                cur_ino = os.stat(lock_path).st_ino
            except FileNotFoundError:
                return True
            if cur_ino != fd_ino:
                return False
            stale, _ = _is_lock_stale(lock_path, stale_after_s=stale_after_s)
            if not stale:
                return False
            try:
                os.unlink(lock_path)
                return True
            except FileNotFoundError:
                return True
            except OSError:
                return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _acquire_reclaim_lock(
    lock_path: Path,
    *,
    reason: str,
    stale_after_s: float = DEFAULT_LOCK_STALE_AFTER_S,
) -> tuple[_ReclaimLockHandle | None, int | None]:
    """Acquire the host-wide reclaim lock atomically; return ``(handle, holder_pid)``."""
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None, None
    for attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            stale, holder_pid = _is_lock_stale(lock_path, stale_after_s=stale_after_s)
            if not stale or attempt > 0:
                return None, holder_pid
            if not _try_remove_stale_lock(lock_path, stale_after_s=stale_after_s):
                _, holder_pid = _is_lock_stale(lock_path, stale_after_s=stale_after_s)
                return None, holder_pid
            continue
        except OSError:
            return None, None
        try:
            ino = os.fstat(fd).st_ino
            payload = (
                json.dumps(
                    {"pid": os.getpid(), "started_at": time.time(), "reason": reason},
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            os.write(fd, payload)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(lock_path)
            except OSError:
                pass
            raise
        os.close(fd)
        return _ReclaimLockHandle(lock_path, ino), None
    return None, None


def _kill_process_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run_reclaim_subprocess(
    cmd: list[str],
    *,
    timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S,
    grace_s: float = 2.0,
    timeout_wrapped: bool = False,
) -> tuple[int, bool]:
    """Execute ``cmd`` in its own session and kill the entire process group on timeout."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pgid = proc.pid
    try:
        proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode if proc.returncode is not None else 1)
        timed_out = timeout_wrapped and rc in (124, 137)
        if timed_out:
            _kill_process_group(pgid, signal.SIGKILL)
        return rc, timed_out
    except subprocess.TimeoutExpired:
        _kill_process_group(pgid, signal.SIGTERM)
        wait_grace = min(grace_s, max(0.1, float(timeout_s)))
        try:
            proc.wait(timeout=wait_grace)
        except subprocess.TimeoutExpired:
            pass
        _kill_process_group(pgid, signal.SIGKILL)
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.communicate(timeout=5.0)
        except Exception:
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        return 124, True
    except BaseException:
        _kill_process_group(pgid, signal.SIGKILL)
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass
        raise


def _drop_caches_cmd(
    *,
    timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S,
    kill_after_s: float = DEFAULT_TIMEOUT_KILL_AFTER_S,
    lock_path: Path | None = None,
    lock_stale_after_s: float = DEFAULT_LOCK_STALE_AFTER_S,
    drop_path: Path | None = None,
    compact_path: Path | None = None,
    use_timeout_wrapper: bool | None = None,
    _lock_held: bool = False,
) -> tuple[int, str]:
    """Run ``sync``, write ``3`` to ``/proc/sys/vm/drop_caches``, and compact RAM.

    On GB10 UMA hosts, ``expandable_segments:True`` (``cuMemCreate``) allocates
    contiguous 2 MiB (order-9+) physical blocks. After bulk checkpoint/export I/O,
    free 4 KiB pages can be heavily fragmented so high-order GPU allocations
    trigger direct compaction + anon swap even with 25-30 GiB free. Writing ``1``
    to ``/proc/sys/vm/compact_memory`` after ``drop_caches`` restores contiguous
    high-order blocks (measured 11.5 GiB -> 93.8 GiB >=2 MiB on spark-0).
    """
    _log_reclaim_mode_once()
    if not host_memory_reclaim_enabled():
        return 0, "disabled"

    lock_handle: _ReclaimLockHandle | None = None
    if not _lock_held:
        resolved_lock = lock_path if lock_path is not None else DEFAULT_LOCK_PATH
        lock_handle, holder_pid = _acquire_reclaim_lock(
            resolved_lock,
            reason="drop_caches_cmd",
            stale_after_s=lock_stale_after_s,
        )
        if lock_handle is None:
            print(
                f"HOST_MEMORY_RECLAIM_SKIPPED reason=drop_caches_cmd holder_pid={holder_pid} lock={resolved_lock}",
                flush=True,
            )
            return 0, "skipped_locked"

    try:
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
        resolved_drop = DROP_CACHES_PATH if drop_path is None else Path(drop_path)
        resolved_compact = COMPACT_MEMORY_PATH if compact_path is None else Path(compact_path)
        if not resolved_drop.exists():
            return 1, "unsupported_os"
        compact = host_memory_compact_enabled()
        if os.geteuid() == 0:
            try:
                resolved_drop.write_text("3\n", encoding="utf-8")
                if compact and resolved_compact.exists():
                    try:
                        resolved_compact.write_text("1\n", encoding="utf-8")
                    except OSError:
                        pass
                return 0, "direct_drop_caches"
            except OSError:
                return 1, "direct_drop_caches_failed"
        try:
            wrapped = (
                (shutil.which("timeout") is not None)
                if use_timeout_wrapper is None
                else bool(use_timeout_wrapper)
            )
            cmd = _build_sudo_drop_caches_cmd(
                compact=compact,
                timeout_s=timeout_s,
                kill_after_s=kill_after_s,
                use_timeout_wrapper=wrapped,
            )
            outer_timeout = (timeout_s + kill_after_s + 1.0) if wrapped else timeout_s
            rc, timed_out = _run_reclaim_subprocess(
                cmd,
                timeout_s=outer_timeout,
                timeout_wrapped=wrapped,
            )
            if timed_out:
                return int(rc), "sudo_drop_caches_timeout"
            return int(rc), "sudo_drop_caches"
        except (OSError, subprocess.SubprocessError):
            return 1, "sudo_drop_caches_error"
    finally:
        if lock_handle is not None:
            lock_handle.release()


def reclaim_host_memory(
    *,
    reason: str,
    torch_mod: Any = None,
    fadvise_paths: Iterable[Path | str] = (),
    log_full_meminfo: bool = False,
    meminfo_path: Path = MEMINFO_PATH,
    drop_fn=_drop_caches_cmd,
    lock_path: Path | None = None,
    lock_stale_after_s: float = DEFAULT_LOCK_STALE_AFTER_S,
) -> dict[str, Any]:
    """Reclaim droppable kernel shrinker pools and page cache, logging before/after MemAvailable."""
    _log_reclaim_mode_once()
    started = time.monotonic()
    raw_before = read_meminfo_full(meminfo_path)
    before = host_meminfo_summary(meminfo_path) if raw_before else {}
    if log_full_meminfo and raw_before:
        compact = {
            k: v
            for k, v in parse_meminfo(raw_before).items()
            if v > 0
        }
        print(
            f"HOST_MEMINFO_SNAPSHOT reason={reason} "
            f"{json.dumps(compact, sort_keys=True)}",
            flush=True,
        )

    cuda_emptied = False
    if torch_mod is None:
        torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_initialized():
                torch_mod.cuda.empty_cache()
                cuda_emptied = True
        except Exception:
            pass

    heap_trimmed = trim_process_heap()
    fadvise_count = 0
    if not host_memory_reclaim_enabled():
        rc = 0
        method = "disabled"
    else:
        resolved_lock = lock_path if lock_path is not None else DEFAULT_LOCK_PATH
        lock_handle, holder_pid = _acquire_reclaim_lock(
            resolved_lock,
            reason=reason,
            stale_after_s=lock_stale_after_s,
        )
        if lock_handle is None:
            print(
                f"HOST_MEMORY_RECLAIM_SKIPPED reason={reason} holder_pid={holder_pid} lock={resolved_lock}",
                flush=True,
            )
            rc = 0
            method = "skipped_locked"
        else:
            try:
                if drop_fn is _drop_caches_cmd:
                    rc, method = _drop_caches_cmd(_lock_held=True)
                else:
                    rc, method = drop_fn()
            finally:
                lock_handle.release()
            if rc != 0:
                paths = list(fadvise_paths)
                blob_env = os.environ.get("PARALLAX_BLOB_CACHE_DIR", "").strip()
                if blob_env:
                    for item in blob_env.split(os.pathsep):
                        if item.strip():
                            paths.append(item.strip())
                for p in paths:
                    fadvise_count += advise_dontneed_path(Path(p))
                if fadvise_count > 0:
                    method = f"{method}+posix_fadvise({fadvise_count})"

    after = host_meminfo_summary(meminfo_path) if raw_before else {}
    avail_before = before.get("mem_available_bytes", 0)
    avail_after = after.get("mem_available_bytes", 0)
    reclaimed = avail_after - avail_before
    dt_ms = round((time.monotonic() - started) * 1000.0, 1)
    result = {
        "reason": reason,
        "method": method,
        "rc": int(rc),
        "disabled": method == "disabled",
        "skipped": method == "skipped_locked",
        "cuda_emptied": cuda_emptied,
        "heap_trimmed": heap_trimmed,
        "fadvise_files": fadvise_count,
        "avail_before_bytes": avail_before,
        "avail_after_bytes": avail_after,
        "reclaimed_bytes": reclaimed,
        "unaccounted_before_bytes": before.get("unaccounted_bytes", 0),
        "unaccounted_after_bytes": after.get("unaccounted_bytes", 0),
        "cached_before_bytes": before.get("cached_bytes", 0),
        "cached_after_bytes": after.get("cached_bytes", 0),
        "elapsed_ms": dt_ms,
    }
    print(
        f"HOST_MEMORY_RECLAIM reason={reason} method={method} rc={rc} "
        f"cuda_empty={int(cuda_emptied)} "
        f"avail_before={avail_before / GIB:.2f}GiB avail_after={avail_after / GIB:.2f}GiB "
        f"reclaimed={reclaimed / GIB:+.2f}GiB "
        f"unaccounted_before={result['unaccounted_before_bytes'] / GIB:.2f}GiB "
        f"unaccounted_after={result['unaccounted_after_bytes'] / GIB:.2f}GiB "
        f"dt_ms={dt_ms}",
        flush=True,
    )
    return result
