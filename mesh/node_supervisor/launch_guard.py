"""The launch guard: a small process beside the supervisor, from the accepted boot until every rank exists.

The supervisor bounds its own launch (``rank_launch_deadline_s``) on a thread of its own. That thread
needs the interpreter lock. A thread that is stuck while it HOLDS that lock stops every other thread of
the supervisor, the bounding one included: the supervisor is then alive, silent, and cannot end itself.
(A fork made while other threads are inside the RPC library can do exactly that: the library's fork
handler waits for its threads inside ``fork``, and ``fork`` is called with the lock held.)

This process is outside. It is started with ``posix_spawn`` (never ``fork``), runs only the standard
library, holds no key, and does one thing: when its time is over and the supervisor is still there and
has not ended it, it asks the supervisor for its stacks (SIGUSR2, written by the fault handler without
the interpreter lock), writes the named reason to ``logs/supervisor.log`` and ``supervisor_exit.json``,
ends the process groups it was given (the sidecar's) and the supervisor's remaining children, and ends
the supervisor. The supervisor ends the guard as soon as its ranks exist or it leaves by itself.

usage: launch_guard.py <supervisor pid> <volume> <seconds> <exit code> <group pid>...
"""
import json
import os
import signal
import subprocess
import sys
import time


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _children(parent: int) -> list:
    try:
        out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [line.split() for line in out.splitlines()]
    return [int(r[0]) for r in rows if len(r) == 2 and r[1] == str(parent) and int(r[0]) != os.getpid()]


def main(argv: list) -> int:
    supervisor, volume, seconds, code = int(argv[0]), argv[1], float(argv[2]), int(argv[3])
    groups = [int(x) for x in argv[4:]]
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(0.5)
        if os.getppid() != supervisor or not _alive(supervisor):
            return 0        # the supervisor is gone: nothing to guard
    reason = (f"no rank launched: the supervisor did not launch its ranks, did not exit and did not answer "
              f"within {seconds:.0f}s of the accepted boot; ended from outside by its launch guard "
              f"(stacks in logs/supervisor_stacks.log)")
    try:
        os.kill(supervisor, signal.SIGUSR2)
    except OSError:
        return 0
    time.sleep(1.5)
    try:
        with open(os.path.join(volume, "logs", "supervisor.log"), "a", encoding="utf-8") as log:
            log.write(f"RANK_FAILED: {reason}\n")
            log.write(f"parallax-supervisor-exit class=rank status=RANK_FAILED code={code} reason={reason}\n")
    except OSError:
        pass
    try:
        tmp = os.path.join(volume, "supervisor_exit.json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"exit_class": "rank", "status_name": "RANK_FAILED", "code": code, "phase": "stopping",
                       "reason": reason}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, os.path.join(volume, "supervisor_exit.json"))
    except OSError:
        pass
    sys.stderr.write(f"RANK_FAILED: {reason}\n")
    sys.stderr.flush()
    others = _children(supervisor)
    for sig, wait_s in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 0.0)):
        for group in groups:
            try:
                os.killpg(group, sig)
            except OSError:
                pass
        time.sleep(wait_s)
    for pid in others:      # a rank, or a child that never reached its own command: the supervisor's, on no list here
        for end_it in (os.killpg, os.kill):     # a rank leads its own group; a child that never got that far does not
            try:
                end_it(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        os.kill(supervisor, signal.SIGKILL)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
