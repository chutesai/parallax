"""Where a long head publication spends its time (measurement only: log lines, no behaviour).

A head publication of the elected heads leader normally takes a few seconds. At 1,024 learners single
publications of 20 to 50 s were seen with no record of where the time went (unpublished engineering notes section
1.5 c). ``PublishWatch`` is entered around every publication. While one has been running longer than
``after_s`` a daemon thread logs, once a second and at most ``max_lines`` times per publication, the
call stack of the publishing thread (``HEAD_PUBLISH_LONG``). When a publication that ran that long ends
it logs one ``HEAD_PUBLISH_COST`` line: wall seconds, processor seconds of the publishing thread, and
processor seconds of the whole process over the same interval (a thread that got little processor time
of a process that used a full core was waiting for the interpreter lock; one in a process that used
little was waiting for the control store, a disk or a lock).
"""
from __future__ import annotations

import logging
import sys
import threading
import time

log = logging.getLogger(__name__)


def _thread_cpu_s(ident) -> float | None:
    try:
        return time.clock_gettime(time.pthread_getcpuclockid(ident))
    except (AttributeError, OSError, ValueError, OverflowError):
        return None            # a platform without per-thread processor clocks


def format_stack(frame, depth: int = 14) -> str:
    """Innermost ``depth`` frames, outermost first: ``file:function:line`` joined by `` > ``."""
    out = []
    while frame is not None and len(out) < depth:
        code = frame.f_code
        name = code.co_filename.rsplit("/", 1)[-1]
        out.append(f"{name}:{code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return " > ".join(reversed(out))


class PublishWatch:
    def __init__(self, *, after_s: float = 5.0, every_s: float = 1.0, max_lines: int = 90):
        self.after_s, self.every_s, self.max_lines = float(after_s), float(every_s), int(max_lines)
        self._lock = threading.Lock()
        self._current = None           # (thread ident, started monotonic, thread cpu, process cpu, serial)
        self._serial = 0
        self._thread = None
        self._wake = threading.Event()

    def __enter__(self):
        ident = threading.get_ident()
        with self._lock:
            self._serial += 1
            self._current = (ident, time.monotonic(), _thread_cpu_s(ident), time.process_time(), self._serial)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="head-publish-watch", daemon=True)
                self._thread.start()
        self._wake.set()
        return self

    def __exit__(self, *exc):
        with self._lock:
            cur, self._current = self._current, None
        if cur is None:
            return False
        ident, started, cpu0, proc0, serial = cur
        wall = time.monotonic() - started
        if wall >= self.after_s:
            cpu1 = _thread_cpu_s(ident)
            log.info("HEAD_PUBLISH_COST publication=%d wall_s=%.2f thread_cpu_s=%s process_cpu_s=%.2f outcome=%s",
                     serial, wall, "na" if cpu0 is None or cpu1 is None else f"{cpu1 - cpu0:.2f}",
                     time.process_time() - proc0, "ok" if exc[0] is None else getattr(exc[0], "__name__", "error"))
        return False

    def _run(self):
        lines, last_serial = 0, None
        while True:
            with self._lock:
                cur = self._current
            if cur is None:
                self._wake.clear()
                if not self._wake.wait(30.0):
                    with self._lock:
                        if self._current is None:
                            self._thread = None
                            return
                continue
            ident, started, _cpu0, _proc0, serial = cur
            if serial != last_serial:
                lines, last_serial = 0, serial
            elapsed = time.monotonic() - started
            if elapsed >= self.after_s and lines < self.max_lines:
                frame = sys._current_frames().get(ident)
                if frame is not None:
                    lines += 1
                    log.info("HEAD_PUBLISH_LONG publication=%d elapsed_s=%.1f stack=%s", serial, elapsed,
                             format_stack(frame))
            time.sleep(self.every_s if elapsed >= self.after_s else min(self.every_s, self.after_s - elapsed))
