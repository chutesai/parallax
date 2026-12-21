"""Owner of the launcher's child processes: exact identities, descendants, ordered teardown.

A child is identified by pid and native start token, never by pid alone; cleanup that cannot
prove every owned process gone raises ``CleanupIncomplete``.
"""
from __future__ import annotations

import ctypes
import errno
import os
import select
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path


class CleanupIncomplete(RuntimeError):
    """A failed identity probe or surviving child cannot qualify as cleanup."""


def _process_alive(pid: int) -> bool:
    try:
        return _process_identity(pid)[3] != 'Z'
    except ProcessLookupError:
        return False


@cache
def _darwin_pidinfo():
    """Bind the libproc ABI once. Each caller supplies a new kernel output buffer."""
    class BsdInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint32) for name in
            ('flags', 'status', 'xstatus', 'pid', 'ppid', 'uid', 'gid', 'ruid',
             'rgid', 'svuid', 'svgid', 'reserved')] + [
            ('comm', ctypes.c_char * 16), ('name', ctypes.c_char * 32)] + [
            (name, ctypes.c_uint32) for name in ('nfiles', 'pgid', 'pjobc', 'tdev', 'tpgid')] + [
            ('nice', ctypes.c_int32), ('start_sec', ctypes.c_uint64),
            ('start_usec', ctypes.c_uint64)]
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                 ctypes.c_void_p, ctypes.c_int]
    lib.proc_pidinfo.restype = ctypes.c_int
    return BsdInfo, lib.proc_pidinfo


def _process_identity(pid: int) -> tuple[int, int, tuple[int, ...], str]:
    """PPID, PGID, native start token, state; no one-second ps timestamp.

    Darwin layout: SDK sys/proc_info.h struct proc_bsdinfo, PROC_PIDTBSDINFO.
    Linux token: /proc/PID/stat starttime, scoped to this kernel boot.
    Unsupported platforms/probe errors fail closed before signalling.
    """
    if sys.platform == 'darwin':
        info_type, pidinfo = _darwin_pidinfo()
        row = info_type()
        # Setuid helpers such as /bin/ps deny BSDINFO while they run. Allow a
        # bounded observation window for their exit, then require ESRCH or a
        # complete identity. Persistent denial still fails closed; no denied
        # identity is ever used to signal or certify cleanup.
        for attempt in range(20):
            ctypes.set_errno(0)
            count = pidinfo(pid, 3, 0, ctypes.byref(row), ctypes.sizeof(row))
            if count == 0 and ctypes.get_errno() == errno.EPERM and attempt < 19:
                time.sleep(.01)
                continue
            break
        if count == 0 and ctypes.get_errno() in (0, errno.ESRCH, errno.ENOENT):
            raise ProcessLookupError(pid)
        if count != ctypes.sizeof(row) or row.pid != pid:
            raise CleanupIncomplete('native process identity probe failed')
        # SDK sys/proc.h: SSTOP=4, SZOMB=5. Preserve the real suspension
        # state for stopped-rank observations; it still denotes a live owned
        # process for cleanup and never supplies training authority.
        return row.ppid, row.pgid, (row.start_sec, row.start_usec), {4:'T',5:'Z'}.get(row.status,'live')
    if sys.platform.startswith('linux'):
        try:
            raw = Path(f'/proc/{pid}/stat').read_text()
        except FileNotFoundError as exc:
            raise ProcessLookupError(pid) from exc
        fields = raw[raw.rindex(')') + 2:].split()
        return int(fields[1]), int(fields[2]), (int(fields[19]),), fields[0]
    raise CleanupIncomplete('native process identity unsupported on this platform')


@cache
def _darwin_listpids():
    listpids = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True).proc_listpids
    listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    listpids.restype = ctypes.c_int
    return listpids


def _darwin_child_pids(parent):
    # libproc's PROC_PPID_ONLY returns bytes. A full buffer may have
    # omitted a child, so grow and query again before returning candidates.
    capacity = 16
    while capacity <= 1 << 20:
        buffer = (ctypes.c_int * capacity)()
        size = ctypes.sizeof(buffer)
        ctypes.set_errno(0)
        used = _darwin_listpids()(6, parent, buffer, size)
        if (used < 0 or used > size or used % ctypes.sizeof(ctypes.c_int)
                or (used == 0 and ctypes.get_errno())):
            raise CleanupIncomplete('native child process enumeration failed')
        if used < size:
            candidates = tuple(buffer[:used // ctypes.sizeof(ctypes.c_int)])
            if any(pid <= 0 for pid in candidates):
                raise CleanupIncomplete('invalid native child process identifier')
            return candidates
        capacity *= 2
    raise CleanupIncomplete('native child process enumeration exceeded its bound')


def _process_ancestry():
    """Return a child lookup shared only within one forest observation."""
    if sys.platform == 'darwin':
        return cache(_darwin_child_pids)
    # Keep this read-only probe on posix_spawn with live gRPC threads.
    out = subprocess.check_output(['/bin/ps', '-ax', '-o', 'pid=,ppid='],
                                  text=True, timeout=2, close_fds=False)
    by_parent = {}
    for line in out.splitlines():
        pid, parent = map(int, line.split())
        by_parent.setdefault(parent, []).append(pid)
    return lambda parent: by_parent.get(parent, ())


def _signal_unreaped_child(proc, pid, sig):
    # A timed Popen.wait polls briefly under this lock. A blocking wait can
    # hold it until the child exits, including when it needs our signal to exit.
    if not proc._waitpid_lock.acquire(timeout=.05):
        return False
    try:
        if proc.returncode is not None or proc.pid != pid:
            return False
        os.kill(pid, sig)
        return True
    finally:
        proc._waitpid_lock.release()


class _ProcessHandle:
    """Creation token is captured once and compared immediately before kill."""
    def __init__(self, pid, *, child=None):
        self.pid = pid
        self.child = child
        # The ancestry watcher and the causal reader can hold this same
        # handle. Keep its exit event and descriptor lifetime together.
        self._handle_lock = threading.RLock()
        self.pidfd = None
        self.exit_queue = None
        self.exited = False
        try:
            # Open the kernel handle first. Even if a PID is reused during
            # the following metadata read, the old pidfd cannot signal it.
            if sys.platform.startswith('linux') and hasattr(os, 'pidfd_open'):
                self.pidfd = os.pidfd_open(pid)
            self.parent_pid, _, self.started, _ = _process_identity(pid)
            if sys.platform == 'darwin':
                import select
                self.exit_queue = select.kqueue()
                event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT)
                try:
                    self.exit_queue.control([event], 0, 0)
                except OSError as exc:
                    if exc.errno == errno.ESRCH:
                        raise ProcessLookupError(pid) from exc
                    raise
            # A pidfd can already report its original process dead while the
            # numeric PID lookup above reports the next child's birth. Such a
            # handle must never occupy that next child's cleanup entry.
            if self._exit_observed():
                raise ProcessLookupError(pid)
            # Darwin sampled birth before registering the exit observer.
            if self.exit_queue is not None and _process_identity(pid)[2] != self.started:
                raise ProcessLookupError(pid)
        except BaseException:
            self.close()
            raise

    def _exit_observed(self):
        if self.exited:
            return True
        if self.pidfd is not None:
            poller = select.poll()
            poller.register(self.pidfd, select.POLLIN)
            if poller.poll(0):
                self.exited = True
                self.close()
                return True
        if self.exit_queue is not None:
            for event in self.exit_queue.control(None, 1, 0):
                if event.flags & select.KQ_EV_ERROR:
                    raise CleanupIncomplete('Darwin exit observation failed')
                if event.ident != self.pid or not event.fflags & select.KQ_NOTE_EXIT:
                    raise CleanupIncomplete('unexpected Darwin exit event')
                self.exited = True
                self.exit_queue.close()
                self.exit_queue = None
        return self.exited

    def close(self):
        with self._handle_lock:
            if self.exit_queue is not None:
                self.exit_queue.close()
                self.exit_queue = None
            if self.pidfd is not None:
                os.close(self.pidfd)
                self.pidfd = None

    def is_running(self):
        with self._handle_lock:
            if self._exit_observed():
                return False
            if self.child is not None and self.child.returncode is not None:
                self.exited = True
                self.close()
                return False
            try:
                same_process = _process_identity(self.pid)[2] == self.started
                if not same_process:
                    self.exited = True
                    self.close()
                return same_process
            except ProcessLookupError:
                self.exited = True
                self.close()
                return False

    def status(self):
        row = _process_identity(self.pid)
        if row[2] != self.started:
            raise ProcessLookupError(self.pid)
        return row[3]

    def send_signal(self, sig):
        with self._handle_lock:
            if not self.is_running():
                return False
            if self.pidfd is not None:
                signal.pidfd_send_signal(self.pidfd, sig)
                return True
            if self.child is not None:
                return _signal_unreaped_child(self.child, self.pid, sig)
            # Darwin has no pidfd. Descendant discovery is diagnostic there;
            # production parents must reap their children through owned handles.
            raise CleanupIncomplete('stable descendant signal handle unavailable')

    def children(self, *, children_of=None):
        children = []

        def remember(handle):
            children.append(handle)
            return handle

        try:
            self.observe_children(remember, children_of=children_of)
        except BaseException:
            # A one-shot caller receives no result after a failed scan.
            for handle in children:
                handle.close()
            raise
        return children

    def observe_children(self, remember, *, children_of=None):
        """Transfer each verified handle and traverse the handle its owner retained."""
        if children_of is None:
            children_of = _process_ancestry()
        parents = {self.pid: self}
        while parents:
            next_parents = {}
            for parent, owner in parents.items():
                for pid in children_of(parent):
                    if not owner.is_running():
                        break
                    handle = None
                    try:
                        handle = _ProcessHandle(pid)
                        parent_pid, _, started, _ = _process_identity(pid)
                        if parent_pid == parent and owner.is_running():
                            if handle.started != started:
                                # The ancestry observation belongs to a later
                                # birth. Acquire its kernel handle even if the
                                # verified parent exits after that observation.
                                handle.close()
                                handle = _ProcessHandle(pid)
                                if handle.started != started:
                                    raise CleanupIncomplete('descendant changed again during birth verification')
                            next_parents[pid] = remember(handle)
                            handle = None
                    except ProcessLookupError:
                        continue
                    finally:
                        if handle is not None:
                            handle.close()
            parents = next_parents


def _observe_direct_child(proc):
    """Return (observation complete, kernel handle) for the original Popen."""
    if proc.returncode is not None:
        return True, None
    # waitpid can reap a child before its waiter publishes returncode. During
    # that interval even another direct child can have the same numeric PID.
    if proc._waitpid_lock.locked():
        return False, None
    try:
        handle = _ProcessHandle(proc.pid, child=proc)
    except ProcessLookupError:
        handle = None
        proc.poll()
    # Lookup above can overlap a wait. Commit this observation only while
    # the same Popen is still unreaped. A busy waiter is retried on a scan.
    if not proc._waitpid_lock.acquire(blocking=False):
        if handle is not None:
            handle.close()
        return False, None
    try:
        if proc.returncode is not None:
            if handle is not None:
                handle.close()
            return True, None
        if handle is None:
            raise CleanupIncomplete('cannot record owned process identity')
        if handle.parent_pid != os.getpid():
            handle.close()
            raise CleanupIncomplete('observed process is not the original direct child')
        return True, handle
    finally:
        proc._waitpid_lock.release()


class OwnedProcesses:
    """Graceful production TERM, followed by identity-checked exact-PID cleanup.

    Native process handles retain creation time and check PID reuse when
    sending signals. No PGID is signalled, including after a leader exits.
    Snapshot descendants while parents are alive, across setsid boundaries.
    The production supervisor/relay TERM handler must stop and join its own
    children; forced cleanup is recorded separately from graceful shutdown.
    This tracker cannot certify a daemon forked and reparented between scans.
    """

    def __init__(self) -> None:
        self._procs: dict[int, subprocess.Popen] = {}
        self._pending_roots: set[subprocess.Popen] = set()
        self._identities: dict = {}
        # Keep the actor attribution even after a sampled child detaches or exits.
        self._descendant_roots: dict[tuple[int, tuple[int, ...]], set[subprocess.Popen]] = {}
        self._snapshot_lock = threading.Lock()
        self._lock = threading.RLock()
        self._registration_lock = threading.RLock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._probe_error: BaseException | None = None
        self.forced_pids: list[int] = []

    def __enter__(self) -> OwnedProcesses:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()

    def start(self, argv: list[str], *, cwd: Path, env: dict[str, str],
              stdout=subprocess.DEVNULL) -> subprocess.Popen:
        # The independent control client may already own live gRPC threads.
        # Popen(cwd=..., start_new_session=True) takes the parent's fork path,
        # which can block in gRPC before any Popen timeout is available. A
        # fresh stdlib-only interpreter performs the SAME setsid/chdir/FD
        # isolation, then execs the exact target in the SAME actual Popen PID.
        # Its close-on-exec error pipe preserves real launch-error semantics.
        entry = '''import errno,os,signal,sys
fd=int(sys.argv[2])
try:
    os.set_inheritable(fd,False)
    os.setsid()
    os.chdir(sys.argv[1])
    for name in os.listdir('/dev/fd'):
        other=int(name)
        if other>2 and other!=fd:
            try:os.close(other)
            except OSError as exc:
                if exc.errno!=errno.EBADF:raise
    for name in ('SIGPIPE','SIGXFZ','SIGXFSZ'):
        sig=getattr(signal,name,None)
        if sig is not None:signal.signal(sig,signal.SIG_DFL)
    os.execvpe(sys.argv[3],sys.argv[3:],os.environ)
except BaseException as exc:
    try:os.write(fd,str(exc.errno if isinstance(exc,OSError) else errno.EIO).encode('ascii'))
    finally:os._exit(127)
'''
        rfd, wfd = os.pipe()
        with ExitStack() as launch:
            launch.callback(os.close, rfd)
            try:
                os.set_inheritable(wfd, True)
                proc = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', entry,
                    str(cwd), str(wfd), *argv], env=env, stdout=stdout,
                    stderr=subprocess.STDOUT, close_fds=False)
                # The target can already be running when the error pipe is
                # read. Retain its birth throughout the exec handshake.
                launch.enter_context(self._registration(proc))
            finally:
                os.close(wfd)
            # Local launcher resource bound only. No signed operation or
            # numeric/session watchdog receives another deadline here.
            if not select.select([rfd], [], [], 5)[0]:
                raise subprocess.TimeoutExpired(argv, 5)
            error = os.read(rfd, 64)
            if error:
                number = int(error)
                raise OSError(number, os.strerror(number), argv[0])
            return proc

    def _abort_launch(self, proc):
        # Terminate only this unreaped direct child, including when native
        # handle allocation failed. A concurrent wait owns its numeric PID
        # until it has published the status or returned without reaping it.
        if proc.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not proc._waitpid_lock.acquire(timeout=5):
                raise CleanupIncomplete('concurrent wait prevented direct-child rollback')
            try:
                if proc.returncode is not None:
                    return
                try:
                    os.kill(proc.pid, sig)
                except ProcessLookupError:
                    pass
                else:
                    if sig == signal.SIGTERM:
                        self.forced_pids.append(proc.pid)
            finally:
                proc._waitpid_lock.release()
            try:
                proc.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                if sig == signal.SIGKILL:
                    raise CleanupIncomplete('direct child survived launch rollback')

    def register(self, proc: subprocess.Popen) -> subprocess.Popen:
        with self._registration(proc):
            return proc

    @contextmanager
    def _registration(self, proc):
        # Serialize publication and rollback of a new original Popen. The
        # descendant watcher keeps its separate snapshot lock and can still
        # observe other registered actors during an aborted child teardown.
        with self._registration_lock:
            try:
                with self._lock:
                    previous = self._procs.get(proc.pid)
                    if previous is not None and previous is not proc:
                        raise CleanupIncomplete('owned process identity already registered')
                if previous is None:
                    self._register(proc)
                yield
            except BaseException:
                try:
                    self._abort_launch(proc)
                except BaseException:
                    # Preserve the original Popen and any acquired birth on
                    # an inconclusive rollback. The next cleanup can retry.
                    with self._lock:
                        if self._watcher is not None and self._watcher.ident is None:
                            self._watcher = None
                    raise
                with self._lock:
                    if self._procs.get(proc.pid) is proc:
                        self._procs.pop(proc.pid)
                        self._pending_roots.discard(proc)
                        handle = self.direct_handle(proc)
                        if handle is not None:
                            del self._identities[handle.pid, handle.started]
                            handle.close()
                    worker = self._watcher
                    if worker is not None and worker.ident is None:
                        self._watcher = None
                    elif not self._procs:
                        self._stop.set()
                        self._watcher = None
                    else:
                        worker = None  # Other original actors retain their watcher.
                if worker is not None and worker.ident is not None:
                    worker.join(timeout=2)
                    if worker.is_alive():
                        self._watcher = worker
                        raise CleanupIncomplete('registration rollback watcher did not stop')
                raise

    def direct_handle(self, proc):
        with self._lock:
            return next((handle for handle in self._identities.values() if handle.child is proc), None)

    def _observe_root(self, proc):
        complete, handle = _observe_direct_child(proc)
        if not complete:
            return
        self._pending_roots.discard(proc)
        if handle is not None:
            key = handle.pid, handle.started
            previous = self._identities.get(key)
            self._identities[key] = handle
            if previous is not None:
                previous.close()

    def _register(self, proc: subprocess.Popen) -> subprocess.Popen:
        with self._snapshot_lock, self._lock:
            self._procs[int(proc.pid)] = proc
            # Keep the original child eligible for a fresh birth observation
            # if both handle allocation and launch rollback are interrupted.
            self._pending_roots.add(proc)
            self._observe_root(proc)
        if self._watcher is None:
            self._stop.clear()
            self._watcher = threading.Thread(target=self._watch, daemon=True,
                                             name='m1-owned-processes')
            self._watcher.start()
        return proc

    def snapshot(self) -> None:
        with self._snapshot_lock:
            try:
                self._snapshot()
            except Exception as exc:
                self._probe_error = exc
                raise

    def _snapshot(self) -> None:
        with self._lock:
            for proc in tuple(self._pending_roots):
                self._observe_root(proc)
            handles = list(self._identities.values())
        children_of = None
        for handle in handles:
            try:
                if not handle.is_running():
                    continue
                roots = ((handle.child,) if handle.child is not None
                         else self._descendant_roots[handle.pid, handle.started])
                if children_of is None: children_of = _process_ancestry()
                def remember(child):
                    key = child.pid, child.started
                    with self._lock:
                        self._descendant_roots.setdefault(key, set()).update(roots)
                        retained = self._identities.setdefault(key, child)
                        if retained is not child:
                            child.close()
                        return retained

                handle.observe_children(remember, children_of=children_of)
            except ProcessLookupError:
                continue

    def _watch(self) -> None:
        while not self._stop.wait(.05):
            try:
                self.snapshot()
            except Exception as exc:
                self._probe_error = exc
                return

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(sorted(self._procs))

    def cleanup(self, grace_s: float = 5.0, *, drain_groups=()) -> list[int]:
        if self._watcher is None:
            # A retry after the watcher stopped must establish fresh liveness;
            # an old failure is not evidence that a now-reaped child is live.
            self._probe_error = None
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=2)
            if self._watcher.is_alive():
                self._probe_error = CleanupIncomplete('descendant identity watcher did not stop')
            else:
                self._watcher = None
        def snapshot():
            try:
                self.snapshot()
            except Exception as exc:
                self._probe_error = exc

        def handles():
            with self._lock:
                return list(self._identities.values())

        def live(handle):
            try:
                return handle.is_running() and handle.status() != 'Z'
            except ProcessLookupError:
                return False
            except Exception as exc:
                self._probe_error = exc
                return True  # Unknown liveness must not short circuit escalation.

        def send(handle, sig):
            if not live(handle):
                return
            try:
                # send_signal independently checks the recorded creation time.
                handle.send_signal(sig)
            except ProcessLookupError:
                return
            except Exception as exc:
                self._probe_error = exc
                # A failed OS probe cannot prevent exact direct-child cleanup.
                proc = handle.child
                if proc is not None and self._procs.get(handle.pid) is proc:
                    try:
                        _signal_unreaped_child(proc, handle.pid, sig)
                    except ProcessLookupError:
                        pass
                    except Exception as fallback_error:
                        self._probe_error = fallback_error

        def terminate_roots(procs):
            for proc in procs:
                handle = self.direct_handle(proc)
                if handle is not None:
                    send(handle, signal.SIGCONT)
                    send(handle, signal.SIGTERM)

        snapshot()
        draining = set()
        for group, grace in drain_groups:
            terminate_roots(group)
            draining.update(group)
            deadline = time.monotonic() + grace
            while any(proc.poll() is None for proc in group) and time.monotonic() < deadline:
                # These original roots can spawn or reap children during drain.
                # Keep observing while their dependencies still serve requests.
                snapshot()
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
        terminate_roots(proc for proc in self._procs.values() if proc not in draining)
        deadline = time.monotonic() + max(0, grace_s)
        while time.monotonic() < deadline:
            snapshot()
            for proc in self._procs.values():
                proc.poll()
            if not any(live(h) for h in handles()):
                break
            time.sleep(min(.02, max(0, deadline - time.monotonic())))
        # Production shutdown had its full grace period. Independently owned
        # child sessions still present are now cleanup failures, never Leave.
        snapshot()
        remaining = [h for h in handles() if live(h)]
        for handle in remaining:
            self.forced_pids.append(handle.pid)
            send(handle, signal.SIGCONT)
            send(handle, signal.SIGTERM)
        end = time.monotonic() + .2
        while remaining and time.monotonic() < end:
            remaining = [h for h in remaining if live(h)]
            time.sleep(.01)
        snapshot()
        unstable_descendants = [h for h in handles() if h.child is None
                                and h.pidfd is None and live(h)]
        for handle in handles():
            if unstable_descendants and handle.child is not None and live(handle):
                # Never orphan children for which Darwin has no stable signal
                # handle. Keep this exact Popen for a subsequent parent-owned
                # shutdown/retry; report cleanup incomplete and retain scratch.
                self._probe_error = CleanupIncomplete('unmanaged descendant prevents parent reap')
                continue
            send(handle, signal.SIGKILL)
        for proc in self._procs.values():
            if unstable_descendants and proc.returncode is None:
                continue
            try:
                proc.wait(timeout=2)
            except Exception as exc:
                self._probe_error = exc
        if any(live(h) for h in handles()) or any(p.returncode is None for p in self._procs.values()):
            raise CleanupIncomplete('owned child identity changed or process survived shutdown') from self._probe_error
        probe_error = self._probe_error
        reaped = [int(p.pid) for p in self._procs.values() if p.poll() is not None]
        self._procs.clear()
        self._pending_roots.clear()
        for handle in handles():
            handle.close()
        self._identities.clear()
        with self._snapshot_lock:
            self._descendant_roots.clear()
        self._probe_error = None
        if probe_error is not None:
            raise CleanupIncomplete('descendant identity probe failed') from probe_error
        return reaped
