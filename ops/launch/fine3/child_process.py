"""Logged, isolated child processes of the launcher (the qualification drills use the same module).

On macOS CPython 3.12, start_new_session disables Popen's posix_spawn path.
A tiny, freshly exec'd interpreter performs setsid/chdir/descriptor cleanup
before exec'ing the target with the same PID. No Python callback runs between
fork and exec in the multithreaded pytest/gRPC parent.
"""
from __future__ import annotations

import os
from pathlib import Path
import select
import stat
import subprocess
import sys
import time

PORT_ATTEMPTS = 3


def bind_failure(text):
    return any(marker in text.lower() for marker in (
        'address already in use', 'eaddrinuse', 'os error 48', 'os error 98',
        'failed to bind', 'could not bind',
    ))


class StartupError(AssertionError):
    """A fixture process exited or missed its readiness deadline."""

    @property
    def port_conflict(self) -> bool:
        return bind_failure(str(self))


def log_tail(path: Path, limit: int = 6000, *, start: int = 0) -> str:
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(start, stream.tell() - limit))
            return stream.read(limit).decode(errors='replace')
    except OSError as exc:
        return f'<log unavailable: {exc}>'


def diagnostic(proc) -> str:
    path = getattr(proc, 'harness_log', getattr(proc, 'attachment_log', None))
    tail = log_tail(path, start=getattr(proc, 'harness_log_start', 0)) if path is not None else '<no process log>'
    return f'pid={proc.pid} exit={proc.poll()} stderr/log={path}; tail:\n{tail}'


def check_processes(processes) -> None:
    for proc in processes:
        if proc.poll() is not None:
            raise StartupError('process exited before readiness: ' + diagnostic(proc))


def wait_ready(predicate, processes, *, timeout=15.0, interval=0.05):
    """Probe within the existing budget; an exited child fails immediately."""
    deadline = time.monotonic() + timeout
    last = None
    while True:
        current = list(processes() if callable(processes) else processes)
        if not current:
            raise StartupError('readiness requires at least one process')
        check_processes(current)
        try:
            result = predicate()
        except StartupError:
            raise
        except Exception as exc:  # startup services can refuse connections
            last = exc
        else:
            check_processes(current)
            if result:
                return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise StartupError(
                f'readiness timed out after {timeout}s (last error: {last})\n'
                + '\n'.join(diagnostic(proc) for proc in current)
            )
        time.sleep(min(interval, remaining))


def stop_process(proc, timeout=5.0) -> None:
    """Terminate and reap this exact child, including already-exited children."""
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


def trampoline_command(argv, cwd=None, *, ready_fd=-1):
    bootstrap = Path(__file__).with_name('_exec.py')
    return [sys.executable, '-I', '-S', str(bootstrap), str(ready_fd),
            os.fspath(cwd) if cwd is not None else '', *map(os.fspath, argv)]


def spawn_trampoline(argv, *, on_spawn=None, **options):
    """Use posix_spawn and return only after the child's session is established.

    pass_fds/start_new_session would force macOS's threaded parent through
    fork_exec. Pass the ready writer by inheritance; the clean trampoline closes
    every extra descriptor before acknowledging readiness and target exec.
    """
    if options.get('pass_fds') or options.get('preexec_fn') or options.get('shell'):
        raise ValueError('fixture exec does not support inherited FDs, preexec_fn or shell')
    cwd = options.pop('cwd', None)
    options.pop('start_new_session', None)
    options['close_fds'] = False
    reader, writer = os.pipe()
    proc = None
    registered = False
    try:
        try:
            os.set_inheritable(writer, True)
            proc = subprocess.Popen(trampoline_command(argv, cwd, ready_fd=writer), **options)
            if on_spawn is not None:
                on_spawn(proc)
                registered = True
        finally:
            os.close(writer)
        readable, _, _ = select.select([reader], [], [], 10.0)
        if not readable or os.read(reader, 1) != b'1':
            raise StartupError(f'fixture session setup failed: pid={proc.pid} exit={proc.poll()}')
        return proc
    except BaseException:
        if proc is not None and not registered:
            stop_process(proc)
        raise
    finally:
        os.close(reader)


def spawn_logged(argv, *, log, cwd=None, env=None, stdout=None, on_spawn=None):
    """Launch with DEVNULL stdin, regular-file output and a private session.

    restore_signals restores SIGPIPE in native children. The macOS exec helper
    repeats that reset after Python initialization and closes inherited FDs.
    A separate regular stdout file is supported for existing fixture APIs.
    on_spawn records the original child before the session handshake or log
    annotation. Caller-supplied file handles remain owned by the caller.
    """
    owned = not hasattr(log, 'fileno')
    stream = Path(log).open('ab') if owned else log
    proc = None
    registered = False
    try:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('fixture output must be a regular process log file')
        output = stream if stdout is None else stdout
        if not stat.S_ISREG(os.fstat(output.fileno()).st_mode):
            raise ValueError('fixture output must be a regular process log file')
        output.flush()
        stream.flush()
        log_start = os.fstat(stream.fileno()).st_size
        command = [os.fspath(arg) for arg in argv]
        if sys.platform == 'darwin':
            proc = spawn_trampoline(
                command, cwd=cwd, on_spawn=on_spawn,
                stdin=subprocess.DEVNULL, stdout=output, stderr=stream, env=env,
                # Absolute executable, no cwd/preexec/session options: this is
                # CPython 3.12's posix_spawn path. _exec.py creates the session.
                close_fds=False, restore_signals=True,
            )
            registered = on_spawn is not None
        else:
            proc = subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=output, stderr=stream, start_new_session=True,
                close_fds=True, restore_signals=True,
            )
            if on_spawn is not None:
                on_spawn(proc)
                registered = True
        proc.harness_log = Path(stream.name)
        proc.harness_log_start = log_start
        return proc
    except BaseException:
        if proc is not None and not registered:
            stop_process(proc)
        raise
    finally:
        if owned:
            stream.close()


def start_ready(argv, predicate, *, log, cwd=None, env=None, timeout=20.0, before_start=None):
    """Retry only diagnosed bind collisions; protocol/crash failures stay red.

    Reuse signed sidecar addresses. A retry can recover a transient listener
    conflict; it must never rewrite an address inside a signed peer record.
    """
    for attempt in range(PORT_ATTEMPTS):
        if before_start is not None:
            before_start()
        proc = spawn_logged(argv, log=log, cwd=cwd, env=env)
        try:
            wait_ready(lambda: predicate(proc), [proc], timeout=timeout)
            return proc
        except BaseException as exc:
            stop_process(proc)
            if not isinstance(exc, StartupError) or not exc.port_conflict or attempt + 1 == PORT_ATTEMPTS:
                raise
            time.sleep(0.1 * (attempt + 1))
