"""Single-threaded exec trampoline for macOS qualification children.

Invoked by the shared fixture helpers using posix_spawn. Keep this standalone:
-I -S intentionally avoids repository imports and Python startup hooks.
"""
import os
import signal
import sys

ready_fd = int(sys.argv[1])
os.setsid()
if sys.argv[2]:
    os.chdir(sys.argv[2])
# Popen(close_fds=False) enables posix_spawn in CPython 3.12. Close every
# inherited descriptor here, in the clean interpreter, before target exec.
for entry in os.listdir('/dev/fd'):
    descriptor = int(entry)
    if descriptor > 2 and descriptor != ready_fd:
        try:
            os.close(descriptor)
        except OSError:
            pass  # the descriptor used to list /dev/fd is already closed
for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
    sig = getattr(signal, name, None)
    if sig is not None:
        signal.signal(sig, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPIPE})
if ready_fd >= 0:
    os.write(ready_fd, b'1')
    os.close(ready_fd)
os.execvpe(sys.argv[3], sys.argv[3:], os.environ)
