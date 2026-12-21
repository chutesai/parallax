"""Three real control store voters on this machine (the pilot's layout of record: three voter processes on one
host, different ports), for tests about what a client does when ONE of them dies, stands still or comes back.

Every process is ended by its exact pid. A voter is killed with SIGKILL, stopped with SIGSTOP (its port still
accepts connections: a dead peer that looks alive), continued, or started again with the same command line and
data directory (the killed voter comes back)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mesh.control.client import EtcdControlStore
from tests.control._real_etcd import _free_ports, etcd_binary

NAMES = ("v0", "v1", "v2")


class ThreeVoters:
    def __init__(self, work_dir: Path):
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        ports = _free_ports(6)
        self.client = {n: f"http://127.0.0.1:{ports[i]}" for i, n in enumerate(NAMES)}
        self.peer = {n: f"http://127.0.0.1:{ports[3 + i]}" for i, n in enumerate(NAMES)}
        initial = ",".join(f"{n}={self.peer[n]}" for n in NAMES)
        token = f"test-watch-{os.getpid()}-{ports[0]}"
        self.argv = {n: [str(etcd_binary()), "--name", n, "--data-dir", str(self.work / f"data-{n}"),
                         "--listen-client-urls", self.client[n], "--advertise-client-urls", self.client[n],
                         "--listen-peer-urls", self.peer[n], "--initial-advertise-peer-urls", self.peer[n],
                         "--initial-cluster", initial, "--initial-cluster-token", token,
                         "--initial-cluster-state", "new", "--log-level", "error",
                         "--heartbeat-interval", "50", "--election-timeout", "500"] for n in NAMES}
        self.procs: dict[str, subprocess.Popen] = {}
        self._logs: dict[str, object] = {}
        self.stopped: set[str] = set()

    # ---- processes ---------------------------------------------------------------------------------
    def start(self, name: str) -> None:
        fh = open(self.work / f"etcd-{name}.log", "ab")
        self._logs[name] = fh
        self.procs[name] = subprocess.Popen(self.argv[name], stdout=fh, stderr=subprocess.STDOUT)

    def start_all(self) -> None:
        for n in NAMES:
            self.start(n)
        admin = self.store(timeout=2.0)
        deadline = time.monotonic() + 30.0
        try:
            while True:
                try:
                    if len(admin.member_list(deadline=time.monotonic() + 2.0)) == 3 and admin.revision() >= 1 \
                            and all(self.answers(n) for n in NAMES):
                        return
                except Exception as exc:  # noqa: BLE001 - not up yet
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"three voters not ready: {exc}") from None
                if time.monotonic() > deadline:
                    raise RuntimeError("three voters not ready in 30 s")
                time.sleep(0.1)
        finally:
            admin.close()

    def kill(self, name: str) -> int:
        proc = self.procs[name]
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10.0)
        return proc.pid

    def stand_still(self, name: str) -> None:
        os.kill(self.procs[name].pid, signal.SIGSTOP)
        self.stopped.add(name)

    def go_on(self, name: str) -> None:
        os.kill(self.procs[name].pid, signal.SIGCONT)
        self.stopped.discard(name)

    def start_again(self, name: str, *, wait_s: float = 30.0) -> None:
        """The killed voter comes back: the same command line, the same data directory."""
        assert self.procs[name].poll() is not None, "the voter is still running"
        self.start(name)
        deadline = time.monotonic() + wait_s
        while not self.answers(name):
            if time.monotonic() > deadline:
                raise RuntimeError(f"{name} did not answer {wait_s} s after its start")
            time.sleep(0.1)

    def answers(self, name: str) -> bool:
        try:
            req = urllib.request.Request(self.client[name] + "/v3/kv/range", method="POST",
                                         data=json.dumps({"key": "AA==", "count_only": True}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return "header" in json.loads(resp.read())
        except Exception:  # noqa: BLE001
            return False

    def close(self) -> None:
        for name in list(self.stopped):
            try:
                self.go_on(name)
            except OSError:
                pass
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in self.procs.values():
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        for fh in self._logs.values():
            fh.close()
        for n in NAMES:
            shutil.rmtree(self.work / f"data-{n}", ignore_errors=True)

    # ---- clients and what the voters themselves count ----------------------------------------------
    def endpoints(self, first: str = "v0") -> list[str]:
        return [self.client[first]] + [self.client[n] for n in NAMES if n != first]

    def store(self, *, first: str = "v0", timeout: float = 2.0) -> EtcdControlStore:
        return EtcdControlStore(self.endpoints(first), timeout=timeout)

    def compact(self, revision: int, *, through: str = "v1") -> None:
        req = urllib.request.Request(self.client[through] + "/v3/kv/compaction", method="POST",
                                     data=json.dumps({"revision": str(int(revision)), "physical": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            resp.read()

    def _post(self, name: str, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.client[name] + path, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read())

    def leader(self) -> str:
        ids = {n: str(self._post(n, "/v3/maintenance/status", {})["header"]["member_id"]) for n in NAMES
               if self.procs[n].poll() is None and n not in self.stopped}
        lead = str(self._post(next(iter(ids)), "/v3/maintenance/status", {})["leader"])
        return next(n for n, i in ids.items() if i == lead)

    def move_leader_off(self, name: str) -> None:
        """Make another voter the leader (so stopping ``name`` costs no election)."""
        deadline = time.monotonic() + 20.0
        while self.leader() == name:
            target = next(n for n in NAMES if n != name)
            tid = str(self._post(target, "/v3/maintenance/status", {})["header"]["member_id"])
            try:
                self._post(name, "/v3/maintenance/transfer-leadership", {"targetID": tid})
            except Exception:  # noqa: BLE001
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"the leader did not move off {name}")
            time.sleep(0.3)

    def watch_streams_opened(self, name: str) -> int:
        """How many watch streams this voter has been asked to open since its start (its own counter)."""
        with urllib.request.urlopen(self.client[name] + "/metrics", timeout=5.0) as resp:
            for line in resp.read().decode("utf-8", "replace").splitlines():
                if line.startswith("grpc_server_started_total") and 'grpc_method="Watch"' in line \
                        and 'grpc_service="etcdserverpb.Watch"' in line:
                    return int(float(line.rsplit(" ", 1)[1]))
        return 0


@contextmanager
def three_voters(work_dir: Path) -> Iterator[ThreeVoters]:
    world = ThreeVoters(work_dir)
    try:
        world.start_all()
        yield world
    finally:
        world.close()
