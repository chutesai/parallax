#!/usr/bin/env python3
"""A small supervisor for hosts WITHOUT systemd (a rehearsal on a machine with no user service manager).

It runs the SAME unit files the deployment kit writes for systemd, from the plan's unit directory, and
honours the part of them the kit relies on: ``ExecStartPre`` (a non-zero exit fails the start with that
code), ``ExecStart``, ``Environment``, ``EnvironmentFile`` (with the ``-`` prefix), ``WorkingDirectory``,
``Restart=always|on-failure|no``, ``RestartSec``, ``RestartPreventExitStatus``, ``LimitNOFILE``,
``KillSignal``, ``TimeoutStopSec``, ``CPUAffinity`` (``sched_setaffinity``, Linux only). ``User``, ``Group``,
``CPUQuota``, ``MemoryMax``, ``MemoryHigh`` and ``TasksMax`` are recorded and NOT applied (the shim runs as the
user that started it and has no control groups; ``status`` says so). Everything else in a unit file is ignored.

    meshd daemon --plan <plan.json> --host <name> [--detach] [--start-enabled]
    meshd ctl --plan <plan.json> start|stop|restart|enable|disable|is-active|status|show <unit>
    meshd ctl --plan <plan.json> list
    meshd ctl --plan <plan.json> logs <unit> [--lines N]

State is under ``<var>/meshd/``: the daemon's pid file, its socket, one JSON status file a unit, the set of
enabled units. A unit's output is appended to ``<log>/<unit without .service>.log``.

``ctl_command`` and ``log_command`` give the shell line the kit runs on a host for a unit verb or a log
tail: ``systemctl`` and ``journalctl`` on a real host (the plan's prefix is empty), this shim otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

CLEAN_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGPIPE)
PRE_TIMEOUT_S = 90.0


# ------------------------------------------------------------------------------------------- the kit's helpers
def ctl_command(plan: dict, verb: str, unit: str) -> str:
    """The shell line that applies a unit verb on a host of this plan."""
    p = plan["paths"]
    if not p["prefix"]:
        return f"sudo -n systemctl {verb} {shlex.quote(unit)}"
    return (f"PYTHONPATH={shlex.quote(p['release'])} PYTHONDONTWRITEBYTECODE=1 {shlex.quote(p['python'])} "
            f"-m ops.launch.fine3.fleet.meshd ctl --plan {shlex.quote(p['plan'])} {verb} {shlex.quote(unit)}")


def log_command(plan: dict, unit: str, lines: int = 200) -> str:
    """The shell line that prints the last ``lines`` lines a unit wrote."""
    p = plan["paths"]
    if not p["prefix"]:
        return f"sudo -n journalctl -u {shlex.quote(unit)} -o cat --no-pager -n {int(lines)}"
    return (f"PYTHONPATH={shlex.quote(p['release'])} PYTHONDONTWRITEBYTECODE=1 {shlex.quote(p['python'])} "
            f"-m ops.launch.fine3.fleet.meshd ctl --plan {shlex.quote(p['plan'])} logs {shlex.quote(unit)} --lines {int(lines)}")


# ------------------------------------------------------------------------------------------- unit files
def parse_unit(text: str) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            out.setdefault(section, {})
            continue
        key, sep, value = line.partition("=")
        if sep:
            out.setdefault(section, {}).setdefault(key.strip(), []).append(value.strip())
    return out


def _last(svc: dict[str, list[str]], key: str, default: str = "") -> str:
    v = svc.get(key)
    return v[-1] if v else default


NOT_APPLIED = ("User", "Group", "CPUQuota", "MemoryMax", "MemoryHigh", "TasksMax")


def parse_cpu_list(value: str) -> set[int]:
    """``CPUAffinity=0-3 8,9`` as a set of cpu numbers."""
    out: set[int] = set()
    for tok in value.replace(",", " ").split():
        lo, sep, hi = tok.partition("-")
        if sep:
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(lo))
    return out


def _exec_argv(value: str) -> list[str]:
    v = value.strip()
    while v[:1] in "-@+!:":
        v = v[1:]
    return shlex.split(v)


def unit_environment(svc: dict[str, list[str]]) -> dict[str, str]:
    """What systemd would hand the process: a small base, then EnvironmentFile, then Environment."""
    env = {"PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
           "LANG": os.environ.get("LANG", "C.UTF-8")}
    for k in ("HOME", "TMPDIR"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    for item in svc.get("EnvironmentFile", []):
        optional = item.startswith("-")
        path = Path(item[1:] if optional else item)
        try:
            body = path.read_text(encoding="utf-8")
        except OSError:
            if optional:
                continue
            raise
        for ln in body.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, _, v = ln.partition("=")
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            env[k.strip()] = v
    for item in svc.get("Environment", []):
        for tok in shlex.split(item):
            k, sep, v = tok.partition("=")
            if sep:
                env[k] = v
    return env


def _descendants(top: int) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids: dict[int, list[int]] = {}
    for ln in out.splitlines():
        try:
            pid, ppid = (int(x) for x in ln.split())
        except ValueError:
            continue
        kids.setdefault(ppid, []).append(pid)
    allp, frontier = [top], [top]
    while frontier:
        nxt = [k for p in frontier for k in kids.get(p, [])]
        allp += nxt
        frontier = nxt
    return allp


def _proc_start(pid: int) -> int | None:
    """Start time of a process in clock ticks (Linux); None where /proc is absent."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(errors="replace")
        return int(stat.rsplit(")", 1)[-1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


class Layout:
    def __init__(self, plan: dict):
        p = plan["paths"]
        self.units = Path(p["units"])
        self.log = Path(p["log"])
        self.base = Path(p["var"]) / "meshd"
        self.status = self.base / "units"
        self.enabled = self.base / "enabled"
        self.pid_file = self.base / "meshd.pid"
        self.sock = self.base / "sock"

    def make(self):
        for d in (self.base, self.status, self.enabled, self.log):
            d.mkdir(parents=True, exist_ok=True)

    def unit_file(self, unit: str) -> Path:
        return self.units / unit

    def log_file(self, unit: str) -> Path:
        return self.log / (unit[:-len(".service")] + ".log" if unit.endswith(".service") else unit + ".log")

    def daemon_pid(self) -> int | None:
        try:
            pid = int(self.pid_file.read_text().strip())
        except (OSError, ValueError):
            return None
        return pid if _alive(pid) else None


class _Unit:
    def __init__(self, name: str):
        self.name = name
        self.state = "inactive"
        self.proc: subprocess.Popen | None = None
        self.want = False
        self.busy = False
        self.restarts = 0
        self.last_exit: int | None = None
        self.started_at: float | None = None
        self.starts: list[float] = []
        self.next_at: float | None = None
        self.detail = ""
        self.user = ""
        self.not_applied: dict[str, str] = {}
        self.affinity = ""
        self.known: dict[int, int | None] = {}
        self.known_at = 0.0
        self.lock = threading.RLock()


class Daemon:
    def __init__(self, plan: dict, host: str):
        self.plan, self.host = plan, host
        self.lay = Layout(plan)
        self.lay.make()
        self.units: dict[str, _Unit] = {}
        self.table = threading.Lock()
        self.stopping = False

    # -- bookkeeping
    def unit(self, name: str) -> _Unit:
        with self.table:
            if name not in self.units:
                self.units[name] = _Unit(name)
            return self.units[name]

    def write_status(self, u: _Unit):
        doc = {"unit": u.name, "state": u.state, "main_pid": u.proc.pid if (u.proc and u.state == "active") else None,
               "restarts": u.restarts, "last_exit_code": u.last_exit, "started_at": u.started_at,
               "start_times": u.starts[-20:], "detail": u.detail,
               "user_recorded_not_applied": u.user, "recorded_not_applied": u.not_applied,
               "cpu_affinity": u.affinity, "running_as_uid": os.getuid(), "host": self.host,
               "next_restart_at": u.next_at}
        tmp = self.lay.status / (u.name + ".json.tmp")
        tmp.write_text(json.dumps(doc, sort_keys=True) + "\n")
        os.replace(tmp, self.lay.status / (u.name + ".json"))

    def note(self, u: _Unit, text: str):
        with self.lay.log_file(u.name).open("ab") as fh:
            fh.write(f"[meshd {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {text}\n".encode())

    # -- start
    def launch(self, u: _Unit) -> tuple[int, str]:
        """Run the pre-start commands and start the main process. (0, text) when the unit is active."""
        with u.lock:
            if u.proc is not None and u.proc.poll() is None:
                return 0, f"{u.name} already active pid={u.proc.pid}"
            u.busy = True
            try:
                return self._launch(u)
            finally:
                u.busy = False
                self.write_status(u)

    def _launch(self, u: _Unit) -> tuple[int, str]:
        try:
            svc = parse_unit(self.lay.unit_file(u.name).read_text(encoding="utf-8")).get("Service", {})
            argv = _exec_argv(_last(svc, "ExecStart"))
            env = unit_environment(svc)
        except (OSError, ValueError) as exc:
            u.state, u.want, u.detail = "failed", False, f"unit file: {exc}"
            return 1, f"{u.name}: {u.detail}"
        if not argv:
            u.state, u.want, u.detail = "failed", False, "no ExecStart"
            return 1, f"{u.name}: no ExecStart"
        u.user = _last(svc, "User")
        u.not_applied = {k: _last(svc, k) for k in NOT_APPLIED if _last(svc, k)}
        try:
            cpus = parse_cpu_list(" ".join(svc.get("CPUAffinity", [])))
        except ValueError:
            cpus = set()
        u.affinity = ""
        cwd = _last(svc, "WorkingDirectory") or None
        prevent = {int(x) for x in " ".join(svc.get("RestartPreventExitStatus", [])).split() if x.isdigit()}
        policy = _last(svc, "Restart", "no")
        sec = float(_last(svc, "RestartSec", "0.1").rstrip("s") or 0.1)
        nofile = _last(svc, "LimitNOFILE")
        log = self.lay.log_file(u.name)
        u.next_at = None
        for pre in svc.get("ExecStartPre", []):
            pargv = _exec_argv(pre)
            self.note(u, f"pre-start: {' '.join(pargv)}")
            try:
                with log.open("ab") as fh:
                    rc = subprocess.run(pargv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh,
                                        stderr=subprocess.STDOUT, timeout=PRE_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                rc = 124
            except OSError as exc:
                self.note(u, f"pre-start could not run: {exc}")
                rc = 203
            if rc != 0:
                u.last_exit = rc
                if rc in prevent:
                    u.state, u.want, u.detail = "refused", False, f"ExecStartPre exited {rc} (RestartPreventExitStatus): not retried"
                elif policy in ("always", "on-failure") and u.want and not self.stopping:
                    u.state, u.detail = "failed", f"ExecStartPre exited {rc}; retry in {sec:g}s"
                    u.next_at = time.monotonic() + sec
                else:
                    u.state, u.want, u.detail = "failed", False, f"ExecStartPre exited {rc}"
                self.note(u, u.detail)
                return rc, f"{u.name}: {u.detail}"

        def limits():
            if nofile.isdigit():
                want = int(nofile)
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                if hard != resource.RLIM_INFINITY:
                    want = min(want, hard)
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
                except (ValueError, OSError):
                    pass
            if cpus and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, cpus)
                except (ValueError, OSError):
                    pass
        if cpus:
            if hasattr(os, "sched_setaffinity"):
                usable = cpus & os.sched_getaffinity(0)
                u.affinity = (f"applied: {sorted(usable)}" if usable == cpus else
                              f"NOT applied as written: wanted {sorted(cpus)}, this process may use {sorted(os.sched_getaffinity(0))}")
                if usable != cpus:
                    cpus = usable     # the part that can be honoured; an empty set leaves the inherited affinity
            else:
                u.affinity = f"NOT applied (no sched_setaffinity on this system): wanted {sorted(cpus)}"
        try:
            with log.open("ab") as fh:
                u.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh,
                                          stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limits)
        except OSError as exc:
            u.last_exit, u.state, u.detail = 203, "failed", f"ExecStart could not run: {exc}"
            if policy in ("always", "on-failure") and u.want and not self.stopping:
                u.next_at = time.monotonic() + sec
            else:
                u.want = False
            self.note(u, u.detail)
            return 203, f"{u.name}: {u.detail}"
        u.state, u.started_at, u.detail = "active", time.time(), ""
        u.starts.append(u.started_at)
        self.note(u, f"started pid={u.proc.pid}: {' '.join(argv)}")
        return 0, f"{u.name} active pid={u.proc.pid}"

    # -- exit of the main process
    def reap(self, u: _Unit):
        with u.lock:
            if u.proc is None or u.busy:
                return
            rc = u.proc.poll()
            if rc is None:
                return
            top = u.proc.pid
            u.proc = None
            clean = rc == 0 or (rc < 0 and -rc in CLEAN_SIGNALS)
            code = rc if rc >= 0 else 128 - rc
            u.last_exit = code
            try:
                svc = parse_unit(self.lay.unit_file(u.name).read_text(encoding="utf-8")).get("Service", {})
            except OSError:
                svc = {}
            # what the main process left behind is ended with it (KillMode=control-group)
            self.kill_tree(top, svc, main_gone=True, known=u.known)
            u.known = {}
            prevent = {int(x) for x in " ".join(svc.get("RestartPreventExitStatus", [])).split() if x.isdigit()}
            policy = _last(svc, "Restart", "no")
            sec = float(_last(svc, "RestartSec", "0.1").rstrip("s") or 0.1)
            again = u.want and not self.stopping and code not in prevent and (
                policy == "always" or (policy == "on-failure" and not clean))
            if again:
                u.restarts += 1
                u.state, u.detail = "activating", f"exited {code}; restart {u.restarts} in {sec:g}s"
                u.next_at = time.monotonic() + sec
            else:
                u.state = "inactive" if (clean or not u.want) else "failed"
                u.detail = f"exited {code}" + (" (RestartPreventExitStatus: not restarted)" if code in prevent else "")
                u.want = False
            self.note(u, u.detail if u.detail else f"exited {code}")
            self.write_status(u)

    def kill_tree(self, top: int, svc: dict, *, main_gone: bool = False, known: dict | None = None):
        sig = getattr(signal, _last(svc, "KillSignal", "SIGTERM"), signal.SIGTERM)
        wait_s = float(_last(svc, "TimeoutStopSec", "30").rstrip("s") or 30)
        pids = _descendants(top)
        if main_gone:
            pids = [p for p in pids if p != top]
        # the unit's own process group too: a child that was re-parented is no longer a descendant
        try:
            out = subprocess.run(["ps", "-axo", "pid=,pgid="], capture_output=True, text=True).stdout
            for ln in out.splitlines():
                f = ln.split()
                if len(f) == 2 and f[1] == str(top) and f[0].isdigit() and int(f[0]) not in pids and int(f[0]) != top:
                    pids.append(int(f[0]))
        except OSError:
            pass
        # and what the monitor saw under the unit a few seconds ago (a child in its own session whose parent
        # died is found by neither rule above); the same process only: same pid AND same start time
        for p, started in (known or {}).items():
            if p not in pids and p != top and _alive(p) and _proc_start(p) == started:
                pids.append(p)
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        dl = time.monotonic() + wait_s
        while time.monotonic() < dl and any(_alive(p) and not _zombie(p) for p in pids):
            time.sleep(0.1)
        for p in pids:
            if _alive(p):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
        return pids

    def stop(self, u: _Unit) -> tuple[int, str]:
        with u.lock:
            u.want, u.next_at = False, None
            proc = u.proc
            if proc is None or proc.poll() is not None:
                if proc is not None:
                    u.last_exit = proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
                u.proc = None
                u.state, u.detail = "inactive", "stopped"
                self.write_status(u)
                return 0, f"{u.name} inactive"
            try:
                svc = parse_unit(self.lay.unit_file(u.name).read_text(encoding="utf-8")).get("Service", {})
            except OSError:
                svc = {}
            pids = self.kill_tree(proc.pid, svc, known=u.known)
            u.known = {}
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = -9
            u.proc = None
            u.last_exit = rc if rc >= 0 else 128 - rc
            u.state, u.detail = "inactive", "stopped"
            self.note(u, f"stopped pids={pids}")
            self.write_status(u)
            return 0, f"{u.name} inactive (ended pids {pids})"

    # -- control socket
    def handle(self, req: dict) -> dict:
        verb, name = str(req.get("verb")), str(req.get("unit") or "")
        if verb == "ping":
            return {"rc": 0, "out": "pong"}
        if not self.lay.unit_file(name).is_file():
            return {"rc": 4, "out": f"Unit {name} not found in {self.lay.units}"}
        u = self.unit(name)
        if verb == "start":
            u.want = True
            rc, out = self.launch(u)
            return {"rc": 0 if rc == 0 else 1, "out": out}
        if verb == "stop":
            rc, out = self.stop(u)
            return {"rc": rc, "out": out}
        if verb == "restart":
            self.stop(u)
            u.want = True
            rc, out = self.launch(u)
            return {"rc": 0 if rc == 0 else 1, "out": out}
        return {"rc": 2, "out": f"unknown verb {verb}"}

    def serve_client(self, conn: socket.socket):
        try:
            with conn:
                conn.settimeout(10)
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                conn.settimeout(None)
                try:
                    ans = self.handle(json.loads(buf.decode("utf-8")))
                except Exception as exc:  # noqa: BLE001 - reported to the caller
                    ans = {"rc": 1, "out": f"meshd: {type(exc).__name__}: {exc}"}
                conn.sendall((json.dumps(ans) + "\n").encode("utf-8"))
        except OSError:
            pass

    def run(self, *, start_enabled: bool = False, ready_fd: int | None = None) -> int:
        other = self.lay.daemon_pid()
        if other and other != os.getpid():
            print(f"meshd: a daemon already runs for {self.lay.base} as pid {other}", flush=True)
            return 1
        self.lay.pid_file.write_text(f"{os.getpid()}\n")
        try:
            self.lay.sock.unlink()
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        here = os.getcwd()
        os.chdir(self.lay.base)          # a relative name: the full path can exceed the limit of a socket address
        try:
            srv.bind("sock")
        finally:
            os.chdir(here)
        srv.listen(32)
        srv.settimeout(0.2)

        def on_term(_s, _f):
            self.stopping = True
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        # status files of an earlier daemon describe processes that are gone
        for f in self.lay.status.glob("*.json"):
            try:
                d = json.loads(f.read_text())
                if d.get("state") in ("active", "activating"):
                    d.update(state="inactive", main_pid=None, detail="the daemon was restarted")
                    f.write_text(json.dumps(d, sort_keys=True) + "\n")
            except (OSError, ValueError):
                pass
        if start_enabled:
            for f in sorted(self.lay.enabled.iterdir()):
                u = self.unit(f.name)
                u.want = True
                threading.Thread(target=self.launch, args=(u,), daemon=True).start()
        print(f"MESHD_READY host={self.host} pid={os.getpid()} units={self.lay.units} state={self.lay.base}", flush=True)
        if ready_fd is not None:
            os.write(ready_fd, b"1")
            os.close(ready_fd)
        while not self.stopping:
            try:
                conn, _ = srv.accept()
                threading.Thread(target=self.serve_client, args=(conn,), daemon=True).start()
            except socket.timeout:
                pass
            except OSError:
                if self.stopping:
                    break
            with self.table:
                units = list(self.units.values())
            now = time.monotonic()
            for u in units:
                if u.busy:
                    continue
                if u.proc is not None:
                    if u.proc.poll() is None and now - u.known_at > 5.0:
                        u.known_at = now
                        u.known = {p: _proc_start(p) for p in _descendants(u.proc.pid)[1:]}
                    self.reap(u)
                elif u.want and u.next_at is not None and now >= u.next_at:
                    u.next_at = None
                    threading.Thread(target=self.launch, args=(u,), daemon=True).start()
        srv.close()
        with self.table:
            units = list(self.units.values())
        threads = [threading.Thread(target=self.stop, args=(u,)) for u in units]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for f in (self.lay.sock, self.lay.pid_file):
            try:
                f.unlink()
            except OSError:
                pass
        print("MESHD_STOPPED", flush=True)
        return 0


def _zombie(pid: int) -> bool:
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    except OSError:
        return False
    return out.startswith("Z") or out == ""


# ------------------------------------------------------------------------------------------- ctl
def _ask(lay: Layout, req: dict, timeout: float = 150.0) -> dict:
    if lay.daemon_pid() is None:
        return {"rc": 5, "out": f"meshd: no daemon runs for {lay.base} (start it: meshd daemon --plan <plan> --host <name>)"}
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    here = os.getcwd()
    try:
        os.chdir(lay.base)
        try:
            s.connect("sock")
        finally:
            os.chdir(here)
        s.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8"))
    except (OSError, ValueError) as exc:
        return {"rc": 5, "out": f"meshd: no answer from the daemon: {type(exc).__name__}: {exc}"}
    finally:
        s.close()


def unit_status(lay: Layout, unit: str) -> dict:
    """The unit's status as the daemon last wrote it; a unit of a daemon that is gone is not active."""
    try:
        d = json.loads((lay.status / (unit + ".json")).read_text())
    except (OSError, ValueError):
        d = {"unit": unit, "state": "inactive", "main_pid": None, "restarts": 0, "last_exit_code": None, "detail": "never started"}
    d["enabled"] = (lay.enabled / unit).exists()
    d["daemon_pid"] = lay.daemon_pid()
    if d["daemon_pid"] is None and d.get("state") in ("active", "activating"):
        d.update(state="inactive", main_pid=None, detail="the daemon is not running")
    return d


def tail(path: Path, lines: int) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max(65536, lines * 400)))
            body = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(body.splitlines()[-lines:])


def ctl(plan: dict, verb: str, unit: str = "", lines: int = 200) -> tuple[int, str]:
    lay = Layout(plan)
    if verb == "list":
        names = sorted(p.name for p in lay.units.glob("*.service")) if lay.units.is_dir() else []
        rows = []
        for n in names:
            st = unit_status(lay, n)
            rows.append(f"{n} {'enabled' if st['enabled'] else 'disabled'} {st['state']} restarts={st.get('restarts', 0)} "
                        f"last_exit={st.get('last_exit_code')}")
        return 0, "\n".join(rows)
    if not unit:
        return 2, "a unit name is required"
    if verb == "logs":
        return 0, tail(lay.log_file(unit), int(lines))
    if not lay.unit_file(unit).is_file():
        return 4, f"Unit {unit} not found in {lay.units}"
    if verb in ("enable", "disable"):
        lay.make()
        mark = lay.enabled / unit
        if verb == "enable":
            mark.write_text("")
        else:
            mark.unlink(missing_ok=True)
        return 0, f"{unit} {verb}d"
    if verb == "is-enabled":
        on = (lay.enabled / unit).exists()
        return (0 if on else 1), ("enabled" if on else "disabled")
    if verb == "is-active":
        st = unit_status(lay, unit)
        return (0 if st["state"] == "active" else 3), st["state"]
    if verb == "show":
        return 0, json.dumps(unit_status(lay, unit), sort_keys=True)
    if verb == "status":
        st = unit_status(lay, unit)
        text = (f"{unit}: {st['state']} main_pid={st.get('main_pid')} restarts={st.get('restarts')} "
                f"last_exit={st.get('last_exit_code')} enabled={st['enabled']} {st.get('detail') or ''}\n"
                f"  supervised by meshd pid={st['daemon_pid']} (not systemd); User={st.get('user_recorded_not_applied') or '-'} "
                f"is recorded, NOT applied: the process runs as uid {st.get('running_as_uid', os.getuid())}\n"
                f"  recorded, NOT applied by the shim: {json.dumps(st.get('recorded_not_applied') or {}, sort_keys=True)}; "
                f"CPUAffinity: {st.get('cpu_affinity') or 'none in the unit'}\n"
                + tail(lay.log_file(unit), 10))
        return (0 if st["state"] == "active" else 3), text
    if verb in ("start", "stop", "restart"):
        ans = _ask(lay, {"verb": verb, "unit": unit})
        return int(ans.get("rc", 1)), str(ans.get("out", ""))
    return 2, f"unknown verb {verb!r}"


def _detach_and_run(plan: dict, host: str, start_enabled: bool) -> int:
    """Start the daemon in its own session and return when it serves."""
    lay = Layout(plan)
    lay.make()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        os.setsid()
        if os.fork() != 0:
            os._exit(0)
        out = os.open(str(lay.base / "meshd.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        nul = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nul, 0)
        os.dup2(out, 1)
        os.dup2(out, 2)
        try:
            rc = Daemon(plan, host).run(start_enabled=start_enabled, ready_fd=w)
        except BaseException as exc:  # noqa: BLE001
            print(f"meshd: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        os._exit(rc)
    os.close(w)
    os.waitpid(pid, 0)
    ok = False
    dl = time.monotonic() + 20
    while time.monotonic() < dl:
        import select
        if select.select([r], [], [], 0.5)[0]:
            ok = os.read(r, 1) == b"1"
            break
    os.close(r)
    if not ok:
        print(f"meshd: the daemon did not come up; see {lay.base / 'meshd.log'}", flush=True)
        return 1
    print(f"MESHD_STARTED host={host} pid={lay.daemon_pid()} state={lay.base}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("daemon")
    d.add_argument("--plan", required=True)
    d.add_argument("--host", required=True)
    d.add_argument("--detach", action="store_true", help="run in its own session in the background; return when it serves")
    d.add_argument("--start-enabled", action="store_true", help="start every enabled unit (what a boot does)")
    c = sub.add_parser("ctl")
    c.add_argument("--plan", required=True)
    c.add_argument("verb")
    c.add_argument("unit", nargs="?", default="")
    c.add_argument("--lines", "-n", type=int, default=200)
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if a.cmd == "daemon":
        if a.detach:
            return _detach_and_run(plan, a.host, a.start_enabled)
        return Daemon(plan, a.host).run(start_enabled=a.start_enabled)
    rc, out = ctl(plan, a.verb, a.unit, a.lines)
    if out:
        print(out, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
