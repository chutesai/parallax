"""Per-boot rank handoff pipes.

The supervisor keeps the write end of one pipe per rank. The rank inherits
the read end. Frame bytes are ``u32`` big-endian length followed by the
payload. The first frame on every pipe is the 32-byte boot key. Later frames
come from ``send``. A rank started or restarted after a send receives the key
and then the last frame only. Replay is that one frame.

[DECISION] A frame is a MAC-authenticated delivery record. The relay already
holds the signed view inside it. Only the 32-byte handoff key is confidential.
``send`` does not retain frames for redaction and does not refuse after any
frame count or payload total. The last accepted frame is kept only so a later
rank can be primed. It is replaced by the next accepted frame. It is not a
secret. ``send`` after ``close`` returns without changing that frame.

[DECISION] One ``send`` waits at most ``HANDOFF_WRITE_BUDGET_S`` for every
live pipe together. A rank that does not accept the whole frame in that
budget, or whose pipe is broken, is failed. Successful short writes count
against the same budget. ``select`` raising ``ValueError`` (an fd at or
above ``FD_SETSIZE``) fails those ranks too. The supervisor's watchdog
treats that the same as a dead rank: ``RANK_FAILED``. The write end is
closed, so the rank observes EOF or a short frame and fails closed.

[DECISION] Frames longer than 2 MiB are refused before any byte is written.
That is the rank reader's cap. ``send`` of a non-``bytes`` value is refused
the same way. Nothing is stored on disk.

[DECISION] Frames shorter than 32 bytes, including the empty frame, are
refused the same way: ``ConfigError``, nothing stored, nothing written,
including after ``close``. The check is a cheap sanity bound. It is not a
confidentiality rule. The handoff key is exactly 32 bytes. Redaction keeps
its 8-byte floor (8 <= 32) for the key's encodings. A 1-byte needle would
blank ordinary logs.

[DECISION] ``SIGPIPE`` is blocked on the writing thread for the duration of
each ``write`` and any pending ``SIGPIPE`` is consumed before the mask is
restored. A rank that has already exited cannot kill the supervisor.
``EPIPE`` fails that rank.

[DECISION] The sealed run parameter ``legacy_trunk_home.view_handoff_budget_s``
(``set_view_budget``, whole seconds, 1 to 600) changes what happens to a rank
that is slow to read. Without it nothing above changes. With it a rank that
has not taken a whole frame is not failed: the rest of the frame, and every
later frame for that rank in order, is kept and written by one background
thread as the rank reads. The rank is failed only when a frame has waited
that many seconds, when its pipe breaks, or when more than
``HANDOFF_BACKLOG_MAX_FRAMES`` frames wait for it. ``send`` then never waits:
the caller is held for less time than before, and a rank that is not reading
costs the other ranks nothing. A frame does not have to fit the pipe in
either mode. The 2 MiB frame cap is the reader's and stays. A rank keeps its
previous view until the delayed one arrives; that view carries its own
expiry, so a rank that stays busy past it stops on its own.
"""

from __future__ import annotations

import errno
import os
import select
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from mesh.node_supervisor.seams import secret_byte_forms
from mesh.node_supervisor.status_codes import ConfigError

HANDOFF_FD_ENV = "PARALLAX_DYN_HANDOFF_FD"
HANDOFF_KEY_LEN = 32
# [DECISION] Same length as the key. send refuses anything shorter. The check
# is a cheap sanity bound, not a confidentiality rule.
HANDOFF_MIN_FRAME = HANDOFF_KEY_LEN
# L1's rank reader rejects a longer length. Do not write one.
HANDOFF_MAX_FRAME = 2 * 1024 * 1024
# [DECISION] Local pipes drain a rank view (at most 64 KiB) well inside this.
# A rank that is not reading cannot hold the caller longer than this.
HANDOFF_WRITE_BUDGET_S = 0.25
# Sealed ``view_handoff_budget_s`` range, in whole seconds.
HANDOFF_VIEW_BUDGET_MIN_S = 1
HANDOFF_VIEW_BUDGET_MAX_S = 600
# With the sealed budget: frames that may wait for one rank. More fails that rank.
HANDOFF_BACKLOG_MAX_FRAMES = 64
# With the sealed budget: longest single wait of the background writer, so it
# notices a closed channel or a new waiting rank without a wake-up pipe.
_BACKLOG_POLL_S = 0.5


@dataclass(frozen=True)
class HandoffAttach:
    """One ``read_fd_for`` result. Completion must present this same value.

    ``generation`` identifies the attachment. A later ``read_fd_for`` for the
    same rank retires this one. A completion whose generation is not the
    pending attachment is stale: it must not pop, prime, or close the
    replacement, including when the kernel reused ``read_fd``.
    """

    rank: int
    generation: int
    read_fd: int


class _Waiting:
    """What is left of one frame for one rank, and when the frame was sent."""

    __slots__ = ("view", "size", "since")

    def __init__(self, view: memoryview, size: int, since: float) -> None:
        self.view = view
        self.size = size
        self.since = since


def encode_frame(payload: bytes) -> bytes:
    """``u32be(len) || payload``."""
    return len(payload).to_bytes(4, "big") + payload


def _close_quiet(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        return


def _nonblocking(fd: int) -> None:
    flags = fcntl_getfl(fd)
    fcntl_setfl(fd, flags | os.O_NONBLOCK)


def fcntl_getfl(fd: int) -> int:
    import fcntl

    return fcntl.fcntl(fd, fcntl.F_GETFL)


def fcntl_setfl(fd: int, flags: int) -> None:
    import fcntl

    fcntl.fcntl(fd, fcntl.F_SETFL, flags)


def _write_some(fd: int, data: memoryview) -> int | None:
    """Write what the pipe will take.

    ``0`` means the call would block. ``None`` means the read end is gone.
    A pending ``SIGPIPE`` is consumed so the process is not killed.
    """
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPIPE})
    try:
        try:
            return os.write(fd, data)
        except InterruptedError:
            return 0
        except BlockingIOError:
            return 0
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                return 0
            if exc.errno == errno.EPIPE:
                return None
            return None
    finally:
        while signal.SIGPIPE in signal.sigpending():
            signal.sigwait({signal.SIGPIPE})
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _drain(fd: int, view: memoryview, deadline: float) -> memoryview | None:
    """Write until the frame is done, the pipe would block, or the deadline passes.

    ``None`` means the pipe is broken. An empty view means the frame fit.
    A non-empty view means the budget ran out or the next write would block.
    """
    while view:
        if _now() >= deadline:
            return view
        count = _write_some(fd, view)
        if count is None:
            return None
        if count == 0:
            return view
        view = view[count:]
    return view


def _as_frame(frame: bytes) -> bytes:
    if isinstance(frame, bool) or not isinstance(frame, (bytes, bytearray)):
        raise ConfigError("handoff frame must be bytes")
    raw = bytes(frame)
    # [DECISION] Shorter than 32 bytes is refused. Checked before the
    # closed-channel return and before any write, so a short frame changes
    # nothing and is not echoed. The frame is not a secret either way.
    if len(raw) < HANDOFF_MIN_FRAME:
        raise ConfigError(f"handoff frame must be at least {HANDOFF_MIN_FRAME} bytes")
    if len(raw) > HANDOFF_MAX_FRAME:
        raise ConfigError("handoff frame exceeds 2 MiB")
    return raw


class RankChannel:
    """Write end of the per-boot rank handoff.

    ``read_fd_for`` opens a pipe and returns a ``HandoffAttach``. The caller
    passes ``read_fd`` to the rank (``pass_fds``) and then calls ``started``
    or, if the spawn failed, ``failed_spawn``, with that same attachment.
    ``started`` closes the parent's read end and writes the key, then the
    last frame if ``send`` has been called. Calling ``read_fd_for`` again for
    the same rank closes the previous write end (EOF to that process) and is
    how a restarted rank is attached. A completion for an older generation
    does not touch the replacement.
    """

    def __init__(
        self,
        key: bytes,
        *,
        on_failed: Callable[[int], None] | None = None,
        write_budget_s: float = HANDOFF_WRITE_BUDGET_S,
    ) -> None:
        if isinstance(key, bool) or not isinstance(key, (bytes, bytearray)) or len(key) != HANDOFF_KEY_LEN:
            raise ConfigError("handoff key must be 32 bytes")
        if isinstance(write_budget_s, bool) or not isinstance(write_budget_s, (int, float)) or write_budget_s <= 0:
            raise ConfigError("handoff write budget must be positive")
        self._key = bytes(key)
        self._budget = float(write_budget_s)
        self._on_failed = on_failed
        self._lock = threading.Lock()
        self._live: dict[int, int] = {}
        self._pending: dict[int, int] = {}
        self._pending_read: dict[int, int] = {}
        self._pending_gen: dict[int, int] = {}
        self._gen = 0
        self._last: bytes | None = None
        self._forms_cache = secret_byte_forms(self._key)
        self._failed: list[int] = []
        self._closed = False
        # Sealed view budget. None keeps every rule of the default mode.
        self._view_budget: int | None = None
        self._event_log: Callable[[str], None] | None = None
        self._backlog: dict[int, deque[_Waiting]] = {}
        self._wake = threading.Condition(self._lock)
        self._writer: threading.Thread | None = None

    def __repr__(self) -> str:
        with self._lock:
            live = len(self._live)
            failed = len(self._failed)
        return f"RankChannel(live={live}, failed={failed})"

    def secret_blobs(self) -> tuple[bytes, ...]:
        """The handoff key. Frames are not secrets. Not a log line."""
        return (self._key,)

    def secret_forms(self) -> tuple[str, ...]:
        """Text forms of the handoff key. Frames are not included."""
        return self._forms_cache

    def failed_ranks(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._failed)

    def set_view_budget(self, seconds: int, *, log: Callable[[str], None] | None = None) -> None:
        """Select the sealed ``view_handoff_budget_s``. See the module docstring.

        ``log`` receives one line when a frame took longer than the default
        budget to reach a rank and one line when a rank is failed. It is
        called from the background writer, outside the channel lock.
        """
        if (type(seconds) is not int or seconds < HANDOFF_VIEW_BUDGET_MIN_S
                or seconds > HANDOFF_VIEW_BUDGET_MAX_S):
            raise ConfigError("view handoff budget must be a whole number of seconds from 1 to 600")
        if log is not None and not callable(log):
            raise ConfigError("view handoff log must be callable")
        with self._lock:
            self._view_budget = seconds
            self._event_log = log

    def send(self, frame: bytes) -> None:
        """Write ``frame`` to every live rank. Remember it as the last frame.

        A frame shorter than 32 bytes raises ``ConfigError`` before the
        closed-channel return and before any write. There is no frame-count
        or payload-size refusal. The frame is not added to the secret set.
        Ranks that are not live yet receive the last accepted frame from
        ``started``. A rank whose pipe does not accept the frame within
        the budget is failed. ``send`` after ``close`` returns and leaves
        the last frame unchanged.
        """
        raw = _as_frame(frame)
        payload = encode_frame(raw)
        notify: list[int] = []
        events: list[str] = []
        with self._lock:
            if self._closed:
                return
            self._last = raw
            if not self._live:
                return
            if self._view_budget is None:
                notify = self._fanout_locked(payload, time_deadline(self._budget))
            else:
                notify, events = self._fanout_waiting_locked(payload)
        self._notify(notify)
        self._report(events)

    def read_fd_for(self, rank: int) -> HandoffAttach:
        """Open the rank's pipe. The returned read end is not inheritable yet.

        A previous pipe for this rank is closed. That process sees EOF.
        ``pass_fds`` makes this fd inheritable for the one spawn that follows.
        The returned generation is the only completion that owns the pipe.
        """
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ConfigError("handoff rank is not an index")
        with self._lock:
            if self._closed:
                raise ConfigError("handoff channel is closed")
            self._retire_locked(rank)
            read_fd, write_fd = os.pipe()
            try:
                _nonblocking(write_fd)
                os.set_inheritable(read_fd, False)
                os.set_inheritable(write_fd, False)
            except Exception:
                _close_quiet(read_fd)
                _close_quiet(write_fd)
                raise
            self._gen += 1
            generation = self._gen
            self._pending[rank] = write_fd
            self._pending_read[rank] = read_fd
            self._pending_gen[rank] = generation
            return HandoffAttach(rank, generation, read_fd)

    def started(self, attach: HandoffAttach) -> None:
        """Close the parent's read end. Write the key, then the last frame.

        A stale attachment returns without closing or writing. The replacement
        pipe stays as it is, including when ``read_fd`` was reused.
        """
        notify: list[int] = []
        with self._lock:
            kind = self._attachment_kind_locked(attach)
            if kind == "stale":
                return
            if kind != "owned":
                raise ConfigError("handoff rank was not opened")
            write_fd = self._pending.pop(attach.rank)
            owned_read = self._pending_read.pop(attach.rank)
            self._pending_gen.pop(attach.rank, None)
            _close_quiet(owned_read)
            if self._closed:
                _close_quiet(write_fd)
                return
            self._live[attach.rank] = write_fd
            parts = [encode_frame(self._key)]
            if self._last is not None:
                parts.append(encode_frame(self._last))
            # One buffer so a partial write cannot drop the last frame or
            # interleave it with a later send. ``send`` waits on this lock.
            # One budget covers the non-blocking fill and the poll after it.
            deadline = time_deadline(self._budget)
            first = b"".join(parts)
            left = _drain(write_fd, memoryview(first), deadline)
            if left is not None and len(left) and self._view_budget is not None:
                # Sealed budget: the new process takes the rest when it reads.
                size = len(self._last) if self._last is not None else HANDOFF_KEY_LEN
                self._backlog[attach.rank] = deque([_Waiting(left, size, _now())])
                self._start_writer_locked()
            elif left is None or len(left):
                notify = self._finish_one_locked(attach.rank, left, deadline)
        self._notify(notify)

    def failed_spawn(self, attach: HandoffAttach) -> None:
        """The process was not created. Close both ends. This is not a rank failure.

        A stale attachment is ignored. It does not close the replacement's
        descriptors.
        """
        with self._lock:
            kind = self._attachment_kind_locked(attach)
            if kind == "stale":
                return
            if kind != "owned":
                raise ConfigError("handoff rank was not opened")
            write_fd = self._pending.pop(attach.rank)
            owned_read = self._pending_read.pop(attach.rank)
            self._pending_gen.pop(attach.rank, None)
            _close_quiet(owned_read)
            _close_quiet(write_fd)

    def close(self) -> None:
        """Close every write end. Live ranks observe EOF."""
        with self._lock:
            self._closed = True
            for fd in self._live.values():
                _close_quiet(fd)
            self._live.clear()
            for fd in self._pending.values():
                _close_quiet(fd)
            self._pending.clear()
            for fd in self._pending_read.values():
                _close_quiet(fd)
            self._pending_read.clear()
            self._pending_gen.clear()
            self._backlog.clear()
            self._wake.notify_all()

    def _attachment_kind_locked(self, attach: HandoffAttach) -> str:
        """``owned``, ``stale``, or ``invalid``. Does not close anything.

        [DECISION] A completion is stale when its generation was issued and
        is not the pending attachment for that rank. Stale is a no-op.
        Matching the generation with a different read fd is invalid and
        raises, without popping the pending pipe. An unknown generation
        raises as well.
        """
        if not isinstance(attach, HandoffAttach):
            return "invalid"
        rank = attach.rank
        generation = attach.generation
        read_fd = attach.read_fd
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            return "invalid"
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            return "invalid"
        if isinstance(read_fd, bool) or not isinstance(read_fd, int) or read_fd < 0:
            return "invalid"
        if generation > self._gen:
            return "invalid"
        if self._pending_gen.get(rank) == generation:
            if self._pending_read.get(rank) == read_fd and rank in self._pending:
                return "owned"
            return "invalid"
        return "stale"

    def _retire_locked(self, rank: int) -> None:
        self._backlog.pop(rank, None)
        write_fd = self._live.pop(rank, None)
        if write_fd is not None:
            _close_quiet(write_fd)
        pending = self._pending.pop(rank, None)
        if pending is not None:
            _close_quiet(pending)
        old_read = self._pending_read.pop(rank, None)
        if old_read is not None:
            _close_quiet(old_read)
        self._pending_gen.pop(rank, None)

    def _finish_one_locked(
        self,
        rank: int,
        view: memoryview | None,
        deadline: float,
    ) -> list[int]:
        """Poll one live fd until the bytes land or the budget runs out."""
        fd = self._live.get(rank)
        while view is not None and len(view) and fd is not None:
            if _now() >= deadline:
                break
            try:
                _readable, writable, _errors = select.select([], [fd], [], max(0.0, deadline - _now()))
            except InterruptedError:
                continue
            except (OSError, ValueError):
                # ValueError: fd is at or above FD_SETSIZE. That rank cannot be waited on.
                view = None
                break
            if not writable:
                break
            view = _drain(fd, view, deadline)
            fd = self._live.get(rank)
        if view is None or len(view):
            if self._mark_failed_locked(rank):
                return [rank]
        return []

    def _fanout_locked(self, payload: bytes, deadline: float) -> list[int]:
        pending: dict[int, memoryview | None] = {}
        for rank, fd in self._live.items():
            left = _drain(fd, memoryview(payload), deadline)
            if left is None or len(left):
                pending[rank] = left
        while pending:
            waiting = [rank for rank, left in pending.items() if left is not None and len(left)]
            broken = [rank for rank, left in pending.items() if left is None]
            if not waiting:
                return self._take_failed_locked(broken)
            if _now() >= deadline:
                return self._take_failed_locked(broken + waiting)
            fds: list[int] = []
            by_fd: dict[int, int] = {}
            for rank in waiting:
                fd = self._live.get(rank)
                if fd is None:
                    pending[rank] = None
                    continue
                fds.append(fd)
                by_fd[fd] = rank
            if not fds:
                continue
            timeout = max(0.0, deadline - _now())
            try:
                _readable, writable, _errors = select.select([], fds, [], timeout)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                # ValueError: an fd is at or above FD_SETSIZE. Fail the ranks still waiting.
                return self._take_failed_locked(list(pending))
            if not writable:
                continue
            for fd in writable:
                rank = by_fd[fd]
                left = pending.get(rank)
                if left is None or len(left) == 0:
                    continue
                nxt = _drain(fd, left, deadline)
                if nxt is None:
                    pending[rank] = None
                elif len(nxt) == 0:
                    pending.pop(rank, None)
                else:
                    pending[rank] = nxt
        return []

    def _take_failed_locked(self, ranks: list[int]) -> list[int]:
        notify: list[int] = []
        for rank in ranks:
            if rank in self._live and self._mark_failed_locked(rank):
                notify.append(rank)
        return notify

    def _mark_failed_locked(self, rank: int) -> bool:
        self._backlog.pop(rank, None)
        write_fd = self._live.pop(rank, None)
        if write_fd is None:
            return False
        _close_quiet(write_fd)
        if rank in self._failed:
            return False
        self._failed.append(rank)
        return True

    # The methods from here to ``_report`` run only with the sealed view budget.

    def _fanout_waiting_locked(self, payload: bytes) -> tuple[list[int], list[str]]:
        """Give every live rank what its pipe takes now. Keep the rest. Never wait."""
        now = _now()
        size = len(payload) - 4
        notify: list[int] = []
        events: list[str] = []
        for rank, fd in list(self._live.items()):
            queue = self._backlog.get(rank)
            if queue:
                # Bytes of an earlier frame are still waiting. This one goes behind them.
                if len(queue) >= HANDOFF_BACKLOG_MAX_FRAMES:
                    self._fail_waiting_locked(rank, "backlog", now, notify, events)
                else:
                    queue.append(_Waiting(memoryview(payload), size, now))
                continue
            left = _drain(fd, memoryview(payload), now + self._budget)
            if left is None:
                if self._mark_failed_locked(rank):
                    notify.append(rank)
                    events.append(f"HANDOFF_VIEW_FAILED rank={rank} bytes={size} waited_s=0.00 "
                                  f"bound_s={self._view_budget} reason=closed")
            elif len(left):
                self._backlog[rank] = deque([_Waiting(left, size, now)])
        if self._backlog:
            self._start_writer_locked()
        return notify, events

    def _fail_waiting_locked(self, rank: int, reason: str, now: float,
                             notify: list[int], events: list[str]) -> None:
        queue = self._backlog.get(rank)
        head = queue[0] if queue else None
        if not self._mark_failed_locked(rank):
            return
        notify.append(rank)
        size = head.size if head is not None else 0
        waited = now - head.since if head is not None else 0.0
        events.append(f"HANDOFF_VIEW_FAILED rank={rank} bytes={size} waited_s={waited:.2f} "
                      f"bound_s={self._view_budget} reason={reason}")

    def _start_writer_locked(self) -> None:
        if self._writer is None or not self._writer.is_alive():
            self._writer = threading.Thread(target=self._write_waiting, name="parallax-handoff-writer", daemon=True)
            self._writer.start()
        self._wake.notify_all()

    def _write_waiting(self) -> None:
        """Background writer: finish waiting frames as ranks read. Fail a rank at the bound."""
        while True:
            notify: list[int] = []
            events: list[str] = []
            waiting: dict[int, int] = {}
            nearest = None
            with self._lock:
                while not self._backlog and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                now = _now()
                bound = float(self._view_budget or 0)
                for rank in list(self._backlog):
                    fd = self._live.get(rank)
                    queue = self._backlog.get(rank)
                    if fd is None or not queue:
                        self._backlog.pop(rank, None)
                        continue
                    deadline = queue[0].since + bound
                    if now >= deadline:
                        self._fail_waiting_locked(rank, "bound", now, notify, events)
                        continue
                    waiting[fd] = rank
                    nearest = deadline if nearest is None else min(nearest, deadline)
            self._notify(notify)
            self._report(events)
            if not waiting:
                continue
            timeout = min(_BACKLOG_POLL_S, max(0.0, nearest - _now()))
            unusable: list[int] = []
            try:
                _readable, writable, _errors = select.select([], list(waiting), [], timeout)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                # A pipe was closed while waiting, or an fd is at or above FD_SETSIZE.
                # Find which. A rank whose current pipe cannot be waited on is failed.
                writable = []
                for fd in waiting:
                    try:
                        select.select([], [fd], [], 0)
                    except (OSError, ValueError):
                        unusable.append(fd)
            notify = []
            events = []
            moved = False
            with self._lock:
                if self._closed:
                    return
                now = _now()
                for fd in unusable:
                    rank = waiting[fd]
                    if self._live.get(rank) == fd and self._backlog.get(rank):
                        self._fail_waiting_locked(rank, "closed", now, notify, events)
                for fd in writable:
                    rank = waiting[fd]
                    # The rank may have been restarted or failed while this thread waited.
                    if self._live.get(rank) != fd:
                        continue
                    queue = self._backlog.get(rank)
                    while queue:
                        head = queue[0]
                        left = _drain(fd, head.view, _now() + self._budget)
                        if left is None:
                            self._fail_waiting_locked(rank, "closed", _now(), notify, events)
                            queue = None
                            break
                        if len(left) < len(head.view):
                            moved = True
                        if len(left):
                            head.view = left
                            break
                        queue.popleft()
                        waited = _now() - head.since
                        if waited > self._budget:
                            events.append(f"HANDOFF_VIEW_DELAYED rank={rank} bytes={head.size} waited_s={waited:.2f}")
                    if queue is not None and not queue:
                        self._backlog.pop(rank, None)
            self._notify(notify)
            self._report(events)
            if writable and not moved and not notify:
                # A pipe reported ready and took nothing. Do not spin on it.
                time.sleep(0.005)

    def _report(self, lines: list[str]) -> None:
        log = self._event_log
        if log is None:
            return
        for line in lines:
            try:
                log(line)
            except Exception:
                continue

    def _notify(self, ranks: list[int]) -> None:
        # [DECISION] The failed set is already recorded. A callback error must
        # not drop the remaining ranks. The supervisor loop reads
        # ``failed_ranks`` and exits RANK_FAILED even if this callback raises.
        callback = self._on_failed
        if callback is None:
            return
        for rank in ranks:
            try:
                callback(rank)
            except Exception:
                continue


def _now() -> float:
    return time.monotonic()


def time_deadline(budget_s: float) -> float:
    return _now() + budget_s
