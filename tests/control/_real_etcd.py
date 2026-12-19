"""Minimal single-node real etcd fixture for control-plane tests (exact-PID cleanup)."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mesh.control.client import EtcdControlStore

DEFAULT_ETCD_BIN = "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"


def etcd_binary() -> Path:
    path = Path(os.environ.get("DYN_ETCD_BIN", DEFAULT_ETCD_BIN))
    if not path.is_file():
        raise RuntimeError(f"real etcd binary not found at {path}")
    return path


def _free_ports(n: int) -> list[int]:
    socks = []
    try:
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


@contextmanager
def running_etcd(work_dir: Path, *, name: str = "e0") -> Iterator[tuple[EtcdControlStore, str, subprocess.Popen]]:
    """Start a real single-node etcd on ephemeral loopback ports and stop it by exact PID."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = work_dir / f"etcd-data-{name}"
    log_path = work_dir / f"etcd-{name}.log"
    cport, pport = _free_ports(2)
    curl = f"http://127.0.0.1:{cport}"
    purl = f"http://127.0.0.1:{pport}"
    cmd = [
        str(etcd_binary()),
        "--name", name,
        "--data-dir", str(data_dir),
        "--listen-client-urls", curl,
        "--advertise-client-urls", curl,
        "--listen-peer-urls", purl,
        "--initial-advertise-peer-urls", purl,
        "--initial-cluster", f"{name}={purl}",
        "--initial-cluster-token", f"t-{os.getpid()}-{cport}",
        "--initial-cluster-state", "new",
        "--log-level", "error",
        "--heartbeat-interval", "50",
        "--election-timeout", "500",
    ]
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    store = EtcdControlStore([curl], timeout=5.0)
    try:
        deadline = time.monotonic() + 15.0
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.flush()
                raise RuntimeError(f"etcd exited early ({proc.returncode}): {log_path.read_text(errors='replace')}")
            try:
                store.revision()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(0.05)
        else:
            raise RuntimeError(f"etcd did not become ready within 15s: {last_err}")
        yield store, curl, proc
    finally:
        store.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        log_f.close()
        shutil.rmtree(data_dir, ignore_errors=True)
