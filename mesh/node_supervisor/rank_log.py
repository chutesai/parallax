"""Supervisor-owned redacting pipe for one rank's stdout and stderr.

The rank inherits the write end. A supervisor thread reads the other end
and appends only redacted bytes to ``rankN.log``. The match is on raw
secret bytes and on the text forms from ``secret_byte_forms``. A secret
that crosses two ``read`` calls is still removed.

[DECISION] Patterns shorter than ``REDACTION_MIN_BYTES`` (8) are not
matched. 8 <= 32, the same floor as the UTF-8 form of the handoff key.
The only handoff secret passed here is that 32-byte key. A frame is not a
pattern. A shorter needle would blank the log. Replacement is the ASCII
token ``[redacted]``. A redaction failure writes that failure once and
does not write the unread bytes.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Callable

from mesh.node_supervisor.seams import REDACTION_MIN_BYTES, secret_byte_forms
from mesh.node_supervisor.status_codes import ConfigError

_REPLACEMENT = b"[redacted]"
_FAILURE = b"rank log redaction failed\n"


def secret_patterns(blobs: tuple[bytes, ...]) -> tuple[bytes, ...]:
    """Byte patterns to strip from a rank log. Longest first. Not a log line."""
    found: list[bytes] = []

    def add(value: bytes) -> None:
        if len(value) >= REDACTION_MIN_BYTES and value not in found:
            found.append(value)

    for blob in blobs:
        if isinstance(blob, bool) or not isinstance(blob, (bytes, bytearray)) or not blob:
            continue
        raw = bytes(blob)
        add(raw)
        for form in secret_byte_forms(raw):
            add(form.encode("utf-8"))
    found.sort(key=len, reverse=True)
    return tuple(found)


def redact_bounded(data: bytes, patterns: tuple[bytes, ...], *, final: bool) -> tuple[bytes, bytes]:
    """Return ``(emit, keep)``.

    ``keep`` is a suffix that may be the start of a pattern finished by a
    later read. ``final`` emits that suffix after one last scan, which is
    what EOF does. Patterns must be non-empty. The longest pattern that
    starts at the leftmost offset wins.
    """
    if not data:
        return b"", b""
    usable = tuple(pattern for pattern in patterns if pattern)
    if not usable:
        return data, b""
    longest = max(len(pattern) for pattern in usable)
    if final:
        end = len(data)
    else:
        # Hold back only the longest suffix that is a proper prefix of at least
        # one secret pattern. Any tail that cannot begin a secret is flushed
        # immediately so progress lines appear in real time even when patterns
        # are kilobytes long, without weakening split-read redaction.
        window_start = max(0, len(data) - (longest - 1))
        first_bytes = {pattern[0] for pattern in usable}
        end = len(data)
        for pos in range(window_start, len(data)):
            if data[pos] not in first_bytes:
                continue
            tail = data[pos:]
            if any(pattern.startswith(tail) for pattern in usable):
                end = pos
                break
    out = bytearray()
    index = 0
    while index < end:
        best_at = -1
        best_len = 0
        for pattern in usable:
            found = data.find(pattern, index)
            if found < 0 or found >= end:
                continue
            if best_at < 0 or found < best_at or (found == best_at and len(pattern) > best_len):
                best_at = found
                best_len = len(pattern)
        if best_at < 0:
            out.extend(data[index:end])
            index = end
            break
        out.extend(data[index:best_at])
        out.extend(_REPLACEMENT)
        index = best_at + best_len
    return bytes(out), data[index:]


_HEALTH_PREFIX = b"LEARNER_HEALTH "
_OPS_PREFIX = b"LEARNER_OPS "
_SAYS_PREFIX = b"LEARNER: "
_PROGRESS_MARK = b'"checkpoint_restore_progress"'


class RankLog:
    """Read a rank's combined stdout/stderr and append redacted bytes to a file."""

    def __init__(
        self,
        path: Path,
        secrets: Callable[[], tuple[bytes, ...]],
        *,
        read_size: int = 65536,
        on_health: Callable[[dict], None] | None = None,
        on_ops: Callable[[dict], None] | None = None,
        on_says: Callable[[str], None] | None = None,
        on_state: Callable[[dict], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> None:
        if isinstance(read_size, bool) or not isinstance(read_size, int) or read_size < 1:
            raise ConfigError("rank log read size must be positive")
        # Called with the parsed body of every complete ``LEARNER_HEALTH {...}`` line the rank prints
        # (after redaction). A line split across two reads is missed; the rank prints the next one at
        # its next change of state.
        self._on_health = on_health
        # Operations lane (both optional; absent: nothing differs). ``on_ops``: the parsed body of every
        # ``LEARNER_OPS {...}`` line; ``on_says``: every ``LEARNER: ...`` line (what the rank says to the
        # person who runs the machine). A line split across two reads is put together for these two.
        self._on_ops = on_ops
        self._on_says = on_says
        self._on_state = on_state        # every LEARNER_HEALTH body, for the plain holding lines
        self._on_progress = on_progress  # every restore progress event (a JSON line) of the first join
        self._ops_tail = b""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._secrets = secrets
        self._read_size = read_size
        _env_max = os.environ.get("MESH_RANK_LOG_MAX_BYTES", str(64 << 20)).strip()
        self._max_bytes = max(0, int(_env_max)) if _env_max else (64 << 20)
        _env_bak = os.environ.get("MESH_RANK_LOG_BACKUPS", "3").strip()
        self._backups = max(1, int(_env_bak)) if _env_bak else 3
        read_fd, write_fd = os.pipe()
        os.set_inheritable(read_fd, False)
        os.set_inheritable(write_fd, False)
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._write_open = True
        self._thread = threading.Thread(target=self._run, name="parallax-rank-log", daemon=True)
        self._thread.start()

    @property
    def write_fd(self) -> int:
        """Write end the rank inherits as stdout and stderr."""
        return self._write_fd

    def release_parent(self) -> None:
        """Close the supervisor's copy of the write end. The child's copy stays."""
        if self._write_open:
            self._write_open = False
            _close_quiet(self._write_fd)

    def close(self) -> None:
        """Close the write end and wait until the reader has flushed EOF."""
        self.release_parent()
        self._thread.join(timeout=5)

    def _rotate_file(self, handle):
        try:
            handle.flush()
            handle.close()
        except OSError:
            pass
        for idx in range(self._backups, 0, -1):
            src = self.path if idx == 1 else self.path.with_name(f"{self.path.name}.{idx - 1}")
            dst = self.path.with_name(f"{self.path.name}.{idx}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
        return self.path.open("ab", buffering=0)

    def _scan_ops(self, emit: bytes) -> None:
        try:
            data = self._ops_tail + emit
            lines = data.split(b"\n")
            self._ops_tail = lines.pop()[-65536:]          # the unfinished last line, bounded
            for line in lines:
                if self._on_ops is not None and line.startswith(_OPS_PREFIX):
                    try:
                        self._on_ops(json.loads(line[len(_OPS_PREFIX):]))
                    except Exception:
                        pass
                elif self._on_state is not None and line.startswith(_HEALTH_PREFIX):
                    try:
                        self._on_state(json.loads(line[len(_HEALTH_PREFIX):]))
                    except Exception:
                        pass
                elif self._on_progress is not None and line.startswith(b"{") and _PROGRESS_MARK in line:
                    try:
                        self._on_progress(json.loads(line))
                    except Exception:
                        pass
                elif self._on_says is not None and line.startswith(_SAYS_PREFIX):
                    try:
                        self._on_says(line[:1000].decode("utf-8", "replace"))
                    except Exception:
                        pass
        except Exception:
            self._ops_tail = b""                           # an observer never stops the log

    def _run(self) -> None:
        pending = b""
        failed = False
        try:
            handle = self.path.open("ab", buffering=0)
            written = self.path.stat().st_size if self.path.exists() else 0
        except OSError:
            _close_quiet(self._read_fd)
            return
        try:
            while True:
                try:
                    chunk = os.read(self._read_fd, self._read_size)
                except InterruptedError:
                    continue
                except OSError:
                    chunk = b""
                final = chunk == b""
                try:
                    patterns = secret_patterns(tuple(self._secrets()))
                    emit, pending = redact_bounded(pending + chunk, patterns, final=final)
                except Exception:
                    # [DECISION] The unread bytes are dropped. The log records
                    # the failure and not the bytes that could not be scanned.
                    pending = b""
                    emit = b"" if failed else _FAILURE
                    failed = True
                if emit and self._on_health is not None and _HEALTH_PREFIX in emit:
                    for line in emit.split(b"\n"):
                        if line.startswith(_HEALTH_PREFIX):
                            try:
                                self._on_health(json.loads(line[len(_HEALTH_PREFIX):]))
                            except Exception:
                                pass        # a malformed line or a failing observer never stops the log
                if emit and (self._on_ops is not None or self._on_says is not None or self._on_state is not None
                             or self._on_progress is not None):
                    self._scan_ops(emit)
                if emit:
                    try:
                        if self._max_bytes > 0 and written + len(emit) > self._max_bytes:
                            pos = 0
                            n = len(emit)
                            while pos < n:
                                if written >= self._max_bytes:
                                    handle = self._rotate_file(handle)
                                    written = 0
                                room = max(1, self._max_bytes - written)
                                end = min(n, pos + room)
                                if end < n:
                                    nl = emit.rfind(b"\n", pos, end)
                                    if nl >= pos:
                                        end = nl + 1
                                piece = emit[pos:end]
                                handle.write(piece)
                                handle.flush()
                                written += len(piece)
                                pos = end
                        else:
                            handle.write(emit)
                            handle.flush()
                            written += len(emit)
                    except OSError:
                        break
                if final:
                    break
        finally:
            try:
                handle.close()
            except OSError:
                pass
            _close_quiet(self._read_fd)


def _close_quiet(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        return
