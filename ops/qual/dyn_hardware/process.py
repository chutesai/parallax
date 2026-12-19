"""Exact-PID supervision for local CPU processes.

Signals only a PID whose start identity was observed under the child.
Never uses a name pattern, and refuses ssh, cloud, container, and device tools.
"""

import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import threading
import time

FORBIDDEN = frozenset({
    "ssh", "scp", "sftp", "gcloud", "gsutil", "nvidia-smi", "docker",
    "podman", "launchctl", "systemctl", "mlx",
})


class SpawnRefusal(PermissionError):
    pass


def refuse_argv(argv) -> None:
    if not isinstance(argv, (list, tuple)) or not argv:
        raise SpawnRefusal("empty argv")
    if any(not isinstance(arg, str) or not arg for arg in argv):
        raise SpawnRefusal("argv entries must be non-empty strings")
    for arg in argv:
        base = Path(arg).name
        if base in FORBIDDEN or arg in FORBIDDEN or arg.startswith("ssh://"):
            raise SpawnRefusal(f"refusing {arg}")
        lowered = arg.lower()
        if (
            "token=" in lowered
            or lowered.startswith("sk-")
            or "begin private" in lowered
            or "begin openssh" in lowered
        ):
            raise SpawnRefusal("refusing secret material")
    if Path(argv[0]).name in ("nvidia-smi", "docker", "ssh"):
        raise SpawnRefusal(argv[0])


def process_table() -> dict:
    output = subprocess.run(
        [shutil.which("ps") or "/bin/ps", "-axo", "pid=,ppid=,lstart=,command="],
        capture_output=True, text=True, timeout=5, check=True, close_fds=False,
    ).stdout
    rows = {}
    for line in output.splitlines():
        fields = line.strip().split(None, 7)
        if len(fields) != 8:
            continue
        pid, ppid = map(int, fields[:2])
        try:
            argv = shlex.split(fields[7])
        except ValueError:
            argv = [fields[7]]
        rows[pid] = {
            "pid": pid,
            "ppid": ppid,
            "identity": " ".join(fields[2:7]),
            "command": fields[7],
            "argv": argv,
        }
    return rows


class ProcessTree:
    """Descendants of one child, remembered with their start identity."""

    def __init__(self, root: int):
        self.root = root
        self.rows = {}
        self.errors = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        table = process_table()
        owned = {self.root}
        owned.update(
            pid for pid, row in self.rows.items()
            if pid in table and table[pid]["identity"] == row["identity"]
        )
        while True:
            new = {pid for pid, row in table.items() if row["ppid"] in owned}
            if new <= owned:
                break
            owned |= new
        now = time.monotonic()
        for pid in owned:
            if pid in table and pid != os.getpid():
                row = self.rows.setdefault(pid, dict(table[pid], first_seen=now))
                row["last_seen"] = now
        return table

    def _run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
            self.stop.wait(0.05)

    def start(self):
        self.sample()
        self.thread.start()
        return self

    def finish(self, worker, *, term_wait_s: float = 0.3) -> dict:
        self.stop.set()
        self.thread.join(2)
        try:
            table = self.sample()
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            table = {}
        alive = [
            pid for pid, row in self.rows.items()
            if pid in table and table[pid]["identity"] == row["identity"] and pid != os.getpid()
        ]
        reaped = []
        for sig in (signal.SIGTERM, signal.SIGKILL):
            current = process_table()
            for pid in reversed(alive):
                row = current.get(pid)
                if row and row["identity"] == self.rows[pid]["identity"]:
                    try:
                        os.kill(pid, sig)
                        reaped.append(pid)
                    except ProcessLookupError:
                        pass
            if worker.poll() is None:
                if sig == signal.SIGTERM:
                    worker.terminate()
                else:
                    worker.kill()
            try:
                worker.wait(timeout=term_wait_s)
            except subprocess.TimeoutExpired:
                pass
            if sig == signal.SIGTERM and alive:
                time.sleep(term_wait_s)
        table = process_table()
        remaining = [
            pid for pid, row in self.rows.items()
            if pid in table and table[pid]["identity"] == row["identity"]
        ]
        descendants = [pid for pid in alive if pid != self.root]
        return {
            "ok": not remaining and not self.errors,
            "reaped_pids": reaped,
            "remaining_pids": remaining,
            "descendant_pids": descendants,
            "inspection_errors": list(self.errors),
        }


def supervise(argv, *, timeout_s: float, cancel=None, ceiling_s: float = 30) -> dict:
    """Run a local argv and always reap the exact PIDs we observed."""
    refuse_argv(argv)
    if type(timeout_s) is not int and type(timeout_s) is not float:
        raise ValueError("timeout must be a number")
    if not 0 < float(timeout_s) <= ceiling_s:
        raise ValueError("timeout outside supervise ceiling")
    worker = subprocess.Popen(
        list(argv), start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    tree = ProcessTree(worker.pid)
    tree.start()
    error = None
    try:
        deadline = time.monotonic() + float(timeout_s)
        while worker.poll() is None:
            if cancel is not None and cancel.is_set():
                error = "cancelled"
                break
            if time.monotonic() >= deadline:
                error = "timeout"
                break
            time.sleep(0.05)
    finally:
        cleanup = tree.finish(worker)
    return {
        "spawned": True,
        "pid": worker.pid,
        "returncode": worker.returncode,
        "error": error,
        "cleanup": cleanup,
        "hardware_pass": False,
    }


def spawn_if_released(argv, *, released: bool, timeout_s: float, cancel=None) -> dict:
    """Spawn only a released local command. Release is not a hardware PASS."""
    refuse_argv(argv)
    if released is not True:
        return {
            "spawned": False,
            "hardware_pass": False,
            "reason": "execute gates closed",
            "cleanup": {"ok": True, "remaining_pids": [], "reaped_pids": [], "inspection_errors": []},
        }
    result = supervise(argv, timeout_s=timeout_s, cancel=cancel)
    result["hardware_pass"] = False
    return result
