"""Host memory diagnostics and shrinker/page-cache reclaim for UMA hosts.

WITHOUT sudo (a packaged learner; any process under no-new-privileges, which is what the protection library's
system-call filter sets and what the Spark image's service sets): measured on a GB10 on 2026-12-19
(an unpublished measurement): the memory "held by no process" after GPU use is the GPU driver's system
memory pool. GPU allocations are served from it and go back into it; the process cannot give it to the
system with its own allocator or GPU cache release; the KERNEL takes it back under memory pressure, about
4 GiB at a time, without swapping; ``MemAvailable`` does not count it, and this learner refuses to attach
below a floor of ``MemAvailable``. So, in this order:

1. the package's HELPER, when the package installed one (``HELPER_SOCKET``: a root service with ONE fixed
   action, sync + drop_caches + compact_memory, reached over a local socket; no argument is read from the
   caller): method ``helper_drop_caches``;
2. under no-new-privileges and without a helper: this process releases what is its own (its GPU cache,
   its heap) and NOTHING ELSE is done: method ``unprivileged_own_caches_only``. ``sudo`` is not started: it
   cannot gain root there and only costs a failing program. The pool stays where it is; the kernel takes
   it back when memory is asked for.
   ONE EXCEPTION, the attach floor (reason ``cuda_guard_init``: the learner has found less ``MemAvailable``
   than it must have to attach, and nothing of it is training yet): SELF PRESSURE
   (``self_pressure_reclaim``): a short-lived child takes anonymous memory until the kernel has taken the
   pool back, and exits. It marks itself as the first process to end if the machine runs out, stops at the
   first sign of swapping or when neither the pool nor the file cache shrinks any more, and never holds
   more than ``SELF_PRESSURE_MAX_FRACTION`` of the machine's memory: method ``self_pressure``.
   It is NOT used while a learner trains: on spark-1 (2026-12-19, the bundle's second run) a self pressure
   before a checkpoint took ``MemAvailable`` under the learner's own guard floor for some seconds and the
   guard ended the learner (``REFUSED_CAPACITY``, after 26 steps);
3. otherwise (a developer's or operator's machine, as before): ``sudo -n``.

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

# The package's fixed-action helper (the Spark image: mesh-reclaim.socket; ops/release/spark-image/rootfs).
HELPER_SOCKET = Path("/run/mesh/reclaim.sock")
HELPER_TIMEOUT_S = 40.0
SELF_PRESSURE_MAX_FRACTION = 0.70       # of MemTotal: the most the pressure child ever holds
SELF_PRESSURE_MIN_POOL_BYTES = 4 * GIB  # a smaller pool is not worth filling the free memory for
SELF_PRESSURE_SWAP_STOP_BYTES = 128 << 20
SELF_PRESSURE_TIMEOUT_S = 90.0
SELF_PRESSURE_REASON = "cuda_guard_init"   # the attach floor: the one caller that may use self pressure
SELF_PRESSURE_STALL_BYTES = 6 * GIB        # taken at the low-memory mark with nothing given back: stop
PR_GET_NO_NEW_PRIVS = 39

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


def no_new_privileges() -> bool:
    """True when this process can no longer gain privileges through a setuid program (``sudo`` cannot work)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NoNewPrivs:"):
                return line.split()[1] == "1"
    except (OSError, IndexError):
        pass
    try:
        return ctypes.CDLL(None, use_errno=True).prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 1
    except Exception:
        return False


def helper_request(socket_path: Path = HELPER_SOCKET, *, timeout_s: float = HELPER_TIMEOUT_S) -> int | None:
    """Ask the package's helper for its one action. None: no helper is installed (no socket). Otherwise its
    status (0 done; non-zero: it could not). Nothing is sent; the helper reads nothing."""
    import socket
    path = Path(socket_path)
    try:
        if not path.is_socket():
            return None
    except OSError:
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(float(timeout_s))
            conn.connect(str(path))
            # NOTHING is sent: the helper reads nothing, and bytes it leaves unread make the kernel reset the
            # connection when it closes, before its answer is read (seen on spark-1: the action was done and
            # the answer lost).
            conn.shutdown(socket.SHUT_WR)
            data = b""
            while len(data) < 64:
                chunk = conn.recv(64)
                if not chunk:
                    break
                data += chunk
        return int(data.split()[0]) if data.split() else 1
    except (OSError, ValueError):
        return 1


def driver_pool_estimate(path: Path = MEMINFO_PATH, *, own_gpu_bytes: int = 0) -> int:
    """Memory no process holds and no kernel counter names, less this process's own GPU memory (on a
    unified-memory machine GPU allocations are not in any counter either): what a reclaim could return."""
    fields = parse_meminfo(read_meminfo_full(path))
    held = (fields.get("MemTotal", 0) - fields.get("MemFree", 0) - fields.get("Buffers", 0) - fields.get("Cached", 0)
            - fields.get("Slab", 0) - fields.get("AnonPages", 0) - fields.get("PageTables", 0) - fields.get("KernelStack", 0))
    return max(0, held - max(0, int(own_gpu_bytes)))


_PRESSURE_CHILD = r"""
import json, mmap, sys, time
target, cap, swap_stop, deadline = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), time.monotonic() + float(sys.argv[4])
stall = int(sys.argv[5])
STEP = 256 << 20
def mem():
    d = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':', 1); d[k] = int(v.split()[0]) * 1024
    d['held'] = (d['MemTotal'] - d['MemFree'] - d['Buffers'] - d['Cached'] - d['Slab'] - d['AnonPages']
                 - d['PageTables'] - d['KernelStack'])
    d['swap'] = d['SwapTotal'] - d['SwapFree']
    return d
try:
    open('/proc/self/oom_score_adj', 'w').write('1000')     # if the machine runs out, this process ends first
except OSError:
    pass
fill = b'' * STEP
m0 = mem(); maps = []; why = 'target'; peak = 0
best = m0['held'] + m0['Cached']; mark = None
while True:
    cur = mem()
    if m0['held'] - cur['held'] >= target: break
    if cur['held'] + cur['Cached'] <= best - (512 << 20):
        best = cur['held'] + cur['Cached']; mark = None            # the kernel gave something back
    if cur['MemFree'] < (2 << 30):
        # counted only from the moment free memory is used up: until then nothing CAN be given back (the first
        # run of this on a GB10 stopped here at once: the count ran from the child's start)
        if mark is None: mark = len(maps)
        if (len(maps) - mark) * STEP >= stall: why = 'nothing_given_back'; break
    if cur['swap'] - m0['swap'] > swap_stop: why = 'swap'; break
    if (len(maps) + 2) * STEP > cap: why = 'cap'; break
    if time.monotonic() > deadline: why = 'time'; break
    m = mmap.mmap(-1, STEP, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    m[:] = fill
    maps.append(m); peak = (len(maps) + 1) * STEP
end = mem()
print(json.dumps({'stopped': why, 'held_before': m0['held'], 'held_after': end['held'], 'peak_bytes': peak,
                  'swap_delta': end['swap'] - m0['swap'], 'free_before': m0['MemFree']}), flush=True)
"""


def self_pressure_reclaim(*, own_gpu_bytes: int = 0, meminfo_path: Path = MEMINFO_PATH,
                          timeout_s: float = SELF_PRESSURE_TIMEOUT_S) -> tuple[int, dict[str, Any]]:
    """The unprivileged reclaim (module text, point 2). Returns (status, what happened). Status 0 also when
    there was nothing worth reclaiming."""
    fields = parse_meminfo(read_meminfo_full(meminfo_path))
    pool = driver_pool_estimate(meminfo_path, own_gpu_bytes=own_gpu_bytes)
    if pool < SELF_PRESSURE_MIN_POOL_BYTES:
        return 0, {"skipped": "small_pool", "pool_bytes": pool}
    target = pool - GIB
    cap = int(fields.get("MemTotal", 0) * SELF_PRESSURE_MAX_FRACTION)
    try:
        proc = subprocess.run([sys.executable, "-c", _PRESSURE_CHILD, str(target), str(cap),
                               str(SELF_PRESSURE_SWAP_STOP_BYTES), f"{timeout_s:g}", str(SELF_PRESSURE_STALL_BYTES)],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout_s + 30.0)
        stats = json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except Exception as exc:  # the child was ended by the kernel (it is the designated first victim), or could not start
        return 1, {"error": type(exc).__name__, "pool_bytes": pool}
    stats["pool_bytes"] = pool
    return 0, stats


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
    helper_socket: Path | None = None,
    unprivileged: bool | None = None,
    own_gpu_bytes: int = 0,
    allow_self_pressure: bool = False,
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
        helper_rc = helper_request(HELPER_SOCKET if helper_socket is None else helper_socket)
        if helper_rc is not None:
            return int(helper_rc), "helper_drop_caches"
        if no_new_privileges() if unprivileged is None else bool(unprivileged):
            if not allow_self_pressure:
                return 0, "unprivileged_own_caches_only"
            rc, stats = self_pressure_reclaim(own_gpu_bytes=own_gpu_bytes)
            print("HOST_MEMORY_SELF_PRESSURE " + json.dumps(stats, sort_keys=True), flush=True)
            return int(rc), "self_pressure"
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
                    own_gpu = 0
                    try:
                        if cuda_emptied:
                            own_gpu = int(torch_mod.cuda.memory_reserved())
                    except Exception:
                        own_gpu = 0
                    rc, method = _drop_caches_cmd(_lock_held=True, own_gpu_bytes=own_gpu,
                                                  allow_self_pressure=(reason == SELF_PRESSURE_REASON))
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
