"""INV-2: trainers never accept WAN connections.

The architectural enforcement is stronger than a probe: pxp2p does not
call listen_on when MESH_NODE_ROLE=trainer, InProcessFabric refuses
listen() on a trainer endpoint, and a sidecar /id with a non-empty
listen list is a failed assertion. Loopback control ports (the sidecar
HTTP API, torchrun rendezvous) are not WAN listeners.
"""

from __future__ import annotations

import os
import socket
from typing import Iterable


class ListenViolation(RuntimeError):
    """A trainer process is accepting inbound WAN connections."""


def assert_trainer_has_no_listeners(
    listen_addrs: Iterable[str] | None = None,
    *,
    role: str | None = None,
    sidecar_id: dict | None = None,
) -> None:
    """Fail if this trainer has any advertised libp2p listen address.

    ``listen_addrs`` is the sidecar's /id.addrs. Empty is the only legal
    value for a trainer. A syncer is allowed to listen; this function
    is a no-op unless the role is trainer.
    """
    resolved = (role or os.environ.get("MESH_NODE_ROLE", "")).strip().lower()
    if resolved and resolved != "trainer":
        return
    addrs = list(listen_addrs or ())
    if sidecar_id is not None:
        addrs.extend(sidecar_id.get("addrs") or ())
    offenders = [a for a in addrs if a]
    if offenders:
        raise ListenViolation(
            "trainer must not listen (INV-2); sidecar advertised "
            + ", ".join(offenders[:4])
        )


def wan_listen_ports(pid: int | None = None) -> list[int]:
    """Process-scoped WAN listen ports (not loopback).

    Linux uses /proc/self/net/tcp so sshd on the box is invisible.
    macOS falls back to lsof scoped to this pid. Returns [] when the
    platform cannot answer -- callers treat that as "unknown", not
    "clean".
    """
    if pid is None:
        pid = os.getpid()
    ports = _linux_self_listen_ports()
    if ports is not None:
        return ports
    return _lsof_listen_ports(pid)


def _linux_self_listen_ports() -> list[int] | None:
    try:
        with open("/proc/self/net/tcp", "r") as handle:
            lines = handle.readlines()[1:]
    except OSError:
        return None
    ports: list[int] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 4 or parts[3] != "0A":
            continue
        addr_hex, port_hex = parts[1].split(":")
        if addr_hex.upper() == "0100007F":
            continue
        ports.append(int(port_hex, 16))
    return ports


def _lsof_listen_ports(pid: int) -> list[int]:
    import subprocess

    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-p{pid}", "-iTCP", "-sTCP:LISTEN"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    ports: list[int] = []
    for line in out.splitlines()[1:]:
        # COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME
        # ... TCP *:4001 (LISTEN)   or TCP 127.0.0.1:9500 (LISTEN)
        if "(LISTEN)" not in line:
            continue
        if "127.0.0.1:" in line or "[::1]:" in line:
            continue
        name = line.split()[-2] if line.split()[-1] == "(LISTEN)" else line
        hostport = name.split()[-1] if "TCP" in line else ""
        # lsof NAME column is like *:4001 or 10.0.0.1:4001
        pieces = line.split()
        for piece in pieces:
            if ":" in piece and not piece.startswith("["):
                try:
                    ports.append(int(piece.rsplit(":", 1)[-1]))
                    break
                except ValueError:
                    continue
    return ports


def bind_wan_probe(host: str = "0.0.0.0") -> int:
    """Used by tests to create a real WAN listen and prove we detect it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    sock.listen(1)
    return sock  # type: ignore[return-value]
