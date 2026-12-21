"""Shared pieces of the operations watch: states, read-only probes, log reading.

Everything here READS. Nothing in this package signals, stops, restarts or writes into a run.
A signal that cannot be read is UNKNOWN: never healthy, and never a failure by itself.
"""
from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

HEALTHY, DEGRADED, FAILING, UNKNOWN = "healthy", "degraded", "failing", "unknown"
EXIT = {HEALTHY: 0, DEGRADED: 1, FAILING: 2, UNKNOWN: 3}


def worst(states: Iterable[str]) -> str:
    """failing > degraded > unknown > healthy (an empty set is unknown: nothing was looked at)."""
    got = list(states)
    if not got:
        return UNKNOWN
    for s in (FAILING, DEGRADED, UNKNOWN):
        if s in got:
            return s
    return HEALTHY


def item(name: str, state: str, why: Optional[list] = None, **facts: Any) -> dict:
    return {"name": str(name), "state": state, "why": [str(w) for w in (why or [])], "facts": facts}


def role_doc(role: str, items: list, **extra: Any) -> dict:
    return {"schema": "opswatch-role-status-v1", "role": role, "state": worst(i["state"] for i in items),
            "checked_at": time.time(), "items": items, **extra}


class Judge:
    """Collects reasons for one item; the state is the worst reason given."""

    def __init__(self) -> None:
        self.state = HEALTHY
        self.why: list[str] = []
        self._unknown = False

    def _raise(self, state: str) -> None:
        order = {HEALTHY: 0, UNKNOWN: 1, DEGRADED: 2, FAILING: 3}
        if order[state] > order[self.state]:
            self.state = state

    def fail(self, why: str) -> None:
        self._raise(FAILING)
        self.why.append(why)

    def degrade(self, why: str) -> None:
        self._raise(DEGRADED)
        self.why.append(why)

    def unknown(self, why: str) -> None:
        self._raise(UNKNOWN)
        self.why.append("not read: " + why)


# ------------------------------------------------------------------------------------------- probes
def http_get(url: str, *, ca: Optional[str] = None, cert: Optional[str] = None, key: Optional[str] = None,
             timeout: float = 5.0, data: Optional[bytes] = None) -> tuple[Optional[int], bytes, str]:
    """(status, body, error). status None when nothing answered. A 4xx/5xx answer is returned, not raised."""
    try:
        ctx = None
        if url.startswith("https://"):
            ctx = ssl.create_default_context(cafile=str(ca)) if ca else ssl.create_default_context()
            if cert and key:
                ctx.load_cert_chain(str(cert), str(key))
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data is not None else {})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return int(r.status), r.read(), ""
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:  # noqa: BLE001
            body = b""
        return int(exc.code), body, ""
    except Exception as exc:  # noqa: BLE001 - a probe reports, it never raises
        return None, b"", f"{type(exc).__name__}: {str(exc)[:160]}"


def http_json(url: str, **kw: Any) -> tuple[Optional[int], Any, str]:
    status, body, err = http_get(url, **kw)
    if status is None:
        return None, None, err
    try:
        return status, json.loads(body.decode("utf-8", "replace") or "null"), ""
    except ValueError as exc:
        return status, None, f"not JSON: {exc}"


def read_json(path: Any) -> tuple[Any, str]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace")), ""
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc.strerror or exc}"
    except ValueError as exc:
        return None, f"not JSON: {exc}"


def file_age_s(path: Any, now: Optional[float] = None) -> Optional[float]:
    try:
        return max(0.0, (now if now is not None else time.time()) - os.stat(path).st_mtime)
    except OSError:
        return None


def disk_free_gib(path: Any) -> Optional[float]:
    """Free GiB of the volume holding ``path`` (the nearest existing parent); None when unreadable."""
    p = Path(path)
    for cand in [p, *p.parents]:
        try:
            st = os.statvfs(cand)
            return st.f_bavail * st.f_frsize / float(1 << 30)
        except OSError:
            continue
    return None


def pid_rss_bytes(pid: int) -> Optional[int]:
    try:
        for ln in Path(f"/proc/{int(pid)}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import subprocess

        out = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) * 1024 if out.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None


def pid_alive(pid_file: Any) -> Optional[bool]:
    """True/False for the pid in the file; None when the file cannot be read (unknown, not dead)."""
    try:
        pid = int(Path(pid_file).read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)   # signal 0: an existence check, delivers nothing
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_tail(path: Any, max_bytes: int = 4 << 20) -> tuple[Optional[str], str]:
    """The last ``max_bytes`` of a log as text (whole lines); (None, error) when unreadable."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - int(max_bytes))
            fh.seek(start)
            data = fh.read()
        text = data.decode("utf-8", "replace")
        if start > 0 and "\n" in text:
            text = text.split("\n", 1)[1]
        return text, ""
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc.strerror or exc}"


class LogFollower:
    """Reads the lines APPENDED to a file since the last call (a watcher's view of a log).

    The first call starts at the end of the file unless ``from_start``: an old line never raises a new
    alarm.  A file that shrank or was replaced (a restarted role truncates its log) is read from its start.
    A file that is absent yields nothing and says so through ``error``."""

    def __init__(self, path: Any, *, from_start: bool = False) -> None:
        self.path = str(path)
        self._pos: Optional[int] = 0 if from_start else None
        self._ino: Optional[int] = None
        self._rest = b""
        self.error = ""

    def new_lines(self, max_bytes: int = 8 << 20) -> list[str]:
        try:
            st = os.stat(self.path)
        except OSError as exc:
            self.error = f"{type(exc).__name__}: {exc.strerror or exc}"
            return []
        self.error = ""
        if self._pos is None:
            self._pos, self._ino = st.st_size, st.st_ino
            return []
        if self._ino is not None and (st.st_ino != self._ino or st.st_size < self._pos):
            self._pos, self._rest = 0, b""
        self._ino = st.st_ino
        if st.st_size <= self._pos:
            return []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self._pos)
                data = fh.read(int(max_bytes))
        except OSError as exc:
            self.error = f"{type(exc).__name__}: {exc.strerror or exc}"
            return []
        self._pos += len(data)
        data = self._rest + data
        lines = data.split(b"\n")
        self._rest = lines.pop()
        return [ln.decode("utf-8", "replace") for ln in lines]


_TS = re.compile(r"(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d)")


def line_time(line: str) -> Optional[float]:
    """The UTC timestamp at the start of a log line, when it has one."""
    m = _TS.search(line[:40])
    if not m:
        return None
    try:
        import calendar

        return float(calendar.timegm(time.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S")))
    except ValueError:
        return None


def fmt_age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    s = float(seconds)
    if s < 120:
        return f"{s:.0f}s"
    if s < 7200:
        return f"{s / 60:.0f}m"
    if s < 172800:
        return f"{s / 3600:.1f}h"
    return f"{s / 86400:.1f}d"
