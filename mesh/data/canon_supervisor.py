"""Restarting process supervisor with exponential backoff for canon-server and canon-replica (H5).

Keeps origin and replica servers alive across unexpected crashes or cgroup OOM kills (exit 137)
while cleanly forwarding SIGTERM/SIGINT on intentional shutdown.
"""
from __future__ import annotations

import argparse
from collections import deque
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence

log = logging.getLogger(__name__)

__all__ = ["parse_memory_limit_bytes", "run_supervised_process", "main"]

_MEM_SUFFIX_MULT = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024 ** 2,
    "mb": 1024 ** 2,
    "mib": 1024 ** 2,
    "g": 1024 ** 3,
    "gb": 1024 ** 3,
    "gib": 1024 ** 3,
}


def parse_memory_limit_bytes(spec: str | int | None) -> int | None:
    """Parse a human-readable memory limit (e.g. '1G', '512M', '1073741824') into bytes."""
    if spec is None:
        return None
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"memory limit must be > 0, got {spec}")
        return int(spec)
    s = str(spec).strip()
    if not s or s.lower() in ("0", "none", "off", "unlimited"):
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", s)
    if not m:
        raise ValueError(f"invalid memory limit specification: {spec!r}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _MEM_SUFFIX_MULT:
        raise ValueError(f"unsupported memory limit unit {unit!r} in {spec!r}")
    out = int(val * _MEM_SUFFIX_MULT[unit])
    if out <= 0:
        raise ValueError(f"memory limit must be > 0, got {spec!r}")
    return out


_SYSTEMD_MEM_AVAILABLE: bool | None = None


def _systemd_user_memory_max_available() -> bool:
    """Return True if Linux systemd-run --user --scope -p MemoryMax=... works on this host."""
    global _SYSTEMD_MEM_AVAILABLE
    if _SYSTEMD_MEM_AVAILABLE is not None:
        return _SYSTEMD_MEM_AVAILABLE
    if sys.platform != "linux" or shutil.which("systemd-run") is None:
        _SYSTEMD_MEM_AVAILABLE = False
        return False
    try:
        cp = subprocess.run(
            ["systemd-run", "--user", "--scope", "-p", "MemoryMax=64M", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        _SYSTEMD_MEM_AVAILABLE = cp.returncode == 0
    except Exception:
        _SYSTEMD_MEM_AVAILABLE = False
    return _SYSTEMD_MEM_AVAILABLE


def _child_rss_bytes(pid: int) -> int | None:
    """Return resident RSS in bytes for ``pid``, or None if unavailable."""
    if pid <= 0:
        return None
    # Fast path on Linux: /proc/<pid>/status VmRSS
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            return None
    # Portable POSIX fallback (macOS / BSD / Linux without /proc)
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            return int(out.splitlines()[0].strip()) * 1024
    except Exception:
        return None
    return None


def _ensure_logger() -> None:
    if not logging.getLogger().handlers and not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False


def _format_exit_reason(rc: int, *, killed_by_rss_limit: bool = False) -> str:
    if killed_by_rss_limit:
        return "memory_limit_exceeded"
    if rc < 0:
        sig_num = -int(rc)
        try:
            sig_name = signal.Signals(sig_num).name
            return f"signal_{sig_name}"
        except ValueError:
            return f"signal_{sig_num}"
    return f"exit_{int(rc)}"


def run_supervised_process(
    argv: Sequence[str],
    *,
    name: str = "canon-server",
    initial_backoff_s: float = 1.0,
    max_backoff_s: float = 30.0,
    reset_backoff_after_s: float = 60.0,
    max_restarts: int = 0,
    pid_file: str | Path | None = None,
    stop_event: threading.Event | None = None,
    on_restart: Callable[[int, int, float], None] | None = None,
    memory_max_bytes: int | None = None,
    rss_poll_s: float = 2.0,
    rss_log_interval_s: float = 60.0,
    memory_enforce: str = "auto",
    alarm_restarts_threshold: int = 3,
    alarm_window_s: float = 600.0,
    long_alarm_restarts_threshold: int = 6,
    long_alarm_window_s: float = 21600.0,
) -> int:
    """Supervise ``argv`` and restart it with exponential backoff on any unexpected exit.

    When ``memory_max_bytes`` is set, enforces a kernel cgroup v2 cap via ``systemd-run --user``
    when available (Linux) AND monitors resident RSS on ``rss_poll_s`` intervals, killing and
    restarting the child if RSS exceeds the cap. Cleanly terminates the active child on
    ``SIGTERM``/``SIGINT`` or ``stop_event`` and returns 0.
    """
    _ensure_logger()
    cmd = [str(x) for x in argv]
    if not cmd:
        raise ValueError("supervisor command argv must be non-empty")
    mem_limit = int(memory_max_bytes) if memory_max_bytes is not None else None
    if mem_limit is not None and mem_limit <= 0:
        raise ValueError(f"memory_max_bytes must be > 0, got {mem_limit}")
    poll_s = max(0.05, float(rss_poll_s))
    enforce_mode = str(memory_enforce or "auto").strip().lower()
    use_systemd = (
        mem_limit is not None
        and enforce_mode in ("auto", "systemd", "both")
        and _systemd_user_memory_max_available()
    )
    use_rss_watchdog = (
        mem_limit is not None
        and enforce_mode in ("auto", "rss", "both")
    )
    enforcer_label = (
        "systemd+rss" if (use_systemd and use_rss_watchdog)
        else "systemd" if use_systemd
        else "rss" if use_rss_watchdog
        else "none"
    )
    launch_cmd = (
        ["systemd-run", "--user", "--scope", "-p", f"MemoryMax={mem_limit}", "--", *cmd]
        if use_systemd
        else cmd
    )

    stop = stop_event if stop_event is not None else threading.Event()
    child_holder: list[subprocess.Popen | None] = [None]
    install_signals = threading.current_thread() is threading.main_thread()
    prev_term = prev_int = None

    def _request_stop(_sig: int, _frame: object) -> None:
        stop.set()
        proc = child_holder[0]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    if install_signals:
        prev_term = signal.signal(signal.SIGTERM, _request_stop)
        prev_int = signal.signal(signal.SIGINT, _request_stop)

    backoff_s = max(0.05, float(initial_backoff_s))
    max_bo = max(backoff_s, float(max_backoff_s))
    reset_after = max(1.0, float(reset_backoff_after_s))
    rss_log_every = max(0.05, float(rss_log_interval_s)) if rss_log_interval_s and rss_log_interval_s > 0 else 0.0
    alarm_thresh = max(1, int(alarm_restarts_threshold))
    alarm_win = max(1.0, float(alarm_window_s))
    long_alarm_thresh = max(1, int(long_alarm_restarts_threshold))
    long_alarm_win = max(alarm_win, float(long_alarm_window_s))
    restart_times: deque[float] = deque()
    long_restart_times: deque[float] = deque()
    restart_alarm_active = False
    restarts = 0
    pid_path = Path(pid_file) if pid_file else None

    try:
        while not stop.is_set():
            t_start = time.monotonic()
            proc = subprocess.Popen(launch_cmd)
            child_holder[0] = proc
            if pid_path is not None:
                try:
                    pid_path.parent.mkdir(parents=True, exist_ok=True)
                    pid_path.write_text(f"{os.getpid()} {proc.pid}\n", encoding="utf-8")
                except OSError:
                    pass
            log.info(
                "CANON_SUPERVISOR_STARTED name=%s supervisor_pid=%d child_pid=%d restart_count=%d memory_max_bytes=%s memory_enforcer=%s",
                name,
                os.getpid(),
                proc.pid,
                restarts,
                str(mem_limit) if mem_limit is not None else "none",
                enforcer_label,
            )

            next_rss_check = time.monotonic() + poll_s
            next_rss_log = (time.monotonic() + rss_log_every) if rss_log_every > 0 else float("inf")
            killed_by_rss_limit = False
            while not stop.is_set():
                rc = proc.poll()
                if rc is not None:
                    break
                now_m = time.monotonic()
                if restart_alarm_active and (now_m - t_start) >= alarm_win:
                    while restart_times and restart_times[0] < (now_m - alarm_win):
                        restart_times.popleft()
                    while long_restart_times and long_restart_times[0] < (now_m - long_alarm_win):
                        long_restart_times.popleft()
                    if len(restart_times) < alarm_thresh and len(long_restart_times) < long_alarm_thresh:
                        restart_alarm_active = False
                        log.info(
                            "CANON_SERVER_RESTART_LOOP_CLEARED name=%s stable_s=%.1f",
                            name,
                            now_m - t_start,
                        )
                cached_rss: int | None = None
                if use_rss_watchdog and mem_limit is not None and now_m >= next_rss_check:
                    next_rss_check = now_m + poll_s
                    cached_rss = _child_rss_bytes(proc.pid)
                    if cached_rss is not None and cached_rss > mem_limit:
                        killed_by_rss_limit = True
                        log.error(
                            "CANON_SUPERVISOR_MEMORY_LIMIT_EXCEEDED name=%s pid=%d rss_bytes=%d limit_bytes=%d",
                            name,
                            proc.pid,
                            cached_rss,
                            mem_limit,
                        )
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            try:
                                proc.kill()
                                proc.wait(timeout=2.0)
                            except OSError:
                                pass
                        break
                if rss_log_every > 0 and now_m >= next_rss_log:
                    next_rss_log = now_m + rss_log_every
                    rss_val = cached_rss if cached_rss is not None else _child_rss_bytes(proc.pid)
                    if rss_val is not None:
                        log.info(
                            "CANON_SERVER_RSS name=%s pid=%d rss_bytes=%d rss_mib=%.1f limit_bytes=%s",
                            name,
                            proc.pid,
                            rss_val,
                            rss_val / float(1 << 20),
                            str(mem_limit) if mem_limit is not None else "none",
                        )
                stop.wait(0.1)

            if stop.is_set():
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except OSError:
                            pass
                log.info("CANON_SUPERVISOR_STOPPED name=%s restart_count=%d", name, restarts)
                return 0

            rc = int(proc.returncode if proc.returncode is not None else -1)
            uptime_s = max(0.0, time.monotonic() - t_start)
            if uptime_s >= reset_after:
                backoff_s = max(0.05, float(initial_backoff_s))

            restarts += 1
            reason_str = _format_exit_reason(rc, killed_by_rss_limit=killed_by_rss_limit)
            now_exit = time.monotonic()
            restart_times.append(now_exit)
            cutoff = now_exit - alarm_win
            while restart_times and restart_times[0] < cutoff:
                restart_times.popleft()
            long_restart_times.append(now_exit)
            long_cutoff = now_exit - long_alarm_win
            while long_restart_times and long_restart_times[0] < long_cutoff:
                long_restart_times.popleft()

            if max_restarts > 0 and restarts > max_restarts:
                log.error(
                    "CANON_SUPERVISOR_EXHAUSTED name=%s last_exit=%d reason=%s max_restarts=%d",
                    name,
                    rc,
                    reason_str,
                    max_restarts,
                )
                return rc if rc != 0 else 1

            sleep_s = backoff_s
            log.warning(
                "CANON_SERVER_RESTART n=%d reason=%s name=%s pid=%d exit_code=%d uptime_s=%.1f backoff_s=%.2f",
                restarts,
                reason_str,
                name,
                proc.pid,
                rc,
                uptime_s,
                sleep_s,
            )
            if len(restart_times) >= alarm_thresh:
                restart_alarm_active = True
                log.error(
                    "CANON_SERVER_RESTART_LOOP_ALARM name=%s restarts_in_window=%d window_s=%.0f total_restarts=%d last_reason=%s",
                    name,
                    len(restart_times),
                    alarm_win,
                    restarts,
                    reason_str,
                )
            elif len(long_restart_times) >= long_alarm_thresh:
                restart_alarm_active = True
                log.error(
                    "CANON_SERVER_RESTART_LOOP_ALARM name=%s restarts_in_window=%d window_s=%.0f total_restarts=%d last_reason=%s",
                    name,
                    len(long_restart_times),
                    long_alarm_win,
                    restarts,
                    reason_str,
                )
            if on_restart is not None:
                on_restart(restarts, rc, sleep_s)
            if stop.wait(sleep_s):
                log.info("CANON_SUPERVISOR_STOPPED name=%s restart_count=%d", name, restarts)
                return 0
            log.info(
                "CANON_SUPERVISOR_RESTARTING name=%s restart_count=%d backoff_s=%.2f",
                name,
                restarts,
                sleep_s,
            )
            backoff_s = min(max_bo, backoff_s * 2.0)
        return 0
    finally:
        proc = child_holder[0]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if install_signals:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Restarting process supervisor for canon-server and canon-replica")
    ap.add_argument("--name", default="canon-server")
    ap.add_argument("--initial-backoff-s", type=float, default=1.0)
    ap.add_argument("--max-backoff-s", type=float, default=30.0)
    ap.add_argument("--reset-backoff-after-s", type=float, default=60.0)
    ap.add_argument("--max-restarts", type=int, default=0)
    ap.add_argument("--pid-file", default=None)
    ap.add_argument("--memory-max", default=None, help="Child memory limit (e.g. 1G, 512M, or bytes)")
    ap.add_argument("--rss-poll-s", type=float, default=2.0)
    ap.add_argument("--rss-log-interval-s", type=float, default=60.0)
    ap.add_argument("--alarm-restarts", type=int, default=3)
    ap.add_argument("--alarm-window-s", type=float, default=600.0)
    ap.add_argument("--long-alarm-restarts", type=int, default=6)
    ap.add_argument("--long-alarm-window-s", type=float, default=21600.0)
    ap.add_argument("--memory-enforce", default="auto", choices=("auto", "systemd", "rss", "both"))
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("usage: python -m mesh.data.canon_supervisor [opts] -- <command...>")
    return run_supervised_process(
        cmd,
        name=args.name,
        initial_backoff_s=args.initial_backoff_s,
        max_backoff_s=args.max_backoff_s,
        reset_backoff_after_s=args.reset_backoff_after_s,
        max_restarts=args.max_restarts,
        pid_file=args.pid_file,
        memory_max_bytes=parse_memory_limit_bytes(args.memory_max),
        rss_poll_s=args.rss_poll_s,
        rss_log_interval_s=args.rss_log_interval_s,
        memory_enforce=args.memory_enforce,
        alarm_restarts_threshold=args.alarm_restarts,
        alarm_window_s=args.alarm_window_s,
        long_alarm_restarts_threshold=args.long_alarm_restarts,
        long_alarm_window_s=args.long_alarm_window_s,
    )


if __name__ == "__main__":
    raise SystemExit(main())
