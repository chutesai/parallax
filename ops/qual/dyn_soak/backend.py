"""Wave 0 backend and fault-injector interfaces.

The harness drives roles through these methods so Stage 1 can swap the stub
relay for ``run_backbone`` + pxp2p and the stub trainer for the participant
container without rewriting scenarios. This module does not start processes
and does not talk to remote hosts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class NotSupported(RuntimeError):
    """The backend recorded the injection and cannot perform it."""

    def __init__(self, op: str, reason: str):
        self.op = op
        self.reason = reason
        super().__init__(f"{op}: {reason}")


class EventLog:
    """Append-only injection record. Checkers correlate on ``t`` / ``wall``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, op: str, **fields) -> dict:
        record = {
            "t": time.time(),
            "wall": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "op": op,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            handle.flush()
        return record


class Backend:
    """Lifecycle of one soak run. Concrete backends fill every method."""

    kind = "abstract"

    def up(self) -> None:
        raise NotImplementedError

    def down(self) -> None:
        raise NotImplementedError

    def start_role(self, name: str) -> None:
        raise NotImplementedError

    def stop_role(self, name: str) -> None:
        raise NotImplementedError

    def endpoints(self) -> dict:
        """Public and private addresses the run is actually using."""
        raise NotImplementedError

    def socket_census(self) -> dict:
        """``{role: [{host, port, proto}]}`` of LISTEN sockets. Loopback is allowed."""
        raise NotImplementedError

    def launch_specs(self) -> dict:
        """``{role: {argv, env, ...}}``. Trainer specs are fed to ``bootstrap_only``."""
        raise NotImplementedError

    def logs(self) -> dict:
        """``{role: path}``."""
        raise NotImplementedError

    def status_files(self) -> dict:
        """``{role: path}`` of the JSON status files the role processes write."""
        raise NotImplementedError

    def events_path(self) -> Path:
        raise NotImplementedError


class FaultInjector:
    """Socket- and process-level faults. Every call is appended to ``events.jsonl``."""

    def kill(self, name: str) -> None:
        """SIGKILL ``name``."""
        raise NotImplementedError

    def term(self, name: str) -> None:
        """SIGTERM ``name``."""
        raise NotImplementedError

    def pause(self, name: str) -> None:
        """SIGSTOP ``name``."""
        raise NotImplementedError

    def resume(self, name: str) -> None:
        """SIGCONT ``name``."""
        raise NotImplementedError

    def partition(self, a: str, b: str) -> None:
        """Blackhole the a↔b path (no RST)."""
        raise NotImplementedError

    def heal(self, a: str, b: str) -> None:
        """Restore the a↔b path. ``b == 'all'`` reverses ``isolate(a)``."""
        raise NotImplementedError

    def isolate(self, name: str) -> None:
        """Cut ``name`` off from everything except localhost."""
        raise NotImplementedError

    def delay(self, a: str, b: str, ms: float, jitter_ms: float = 0) -> None:
        """Delay chunks on the a↔b path. ``a == '*'`` delays every peer of ``b``."""
        raise NotImplementedError

    def loss(self, a: str, b: str, pct: float) -> None:
        """Close-on-chunk loss percentage on the a↔b path."""
        raise NotImplementedError

    def disk_full(self, name: str) -> None:
        raise NotImplementedError

    def disk_ok(self, name: str) -> None:
        raise NotImplementedError

    def relay_join(self) -> str:
        """Start one more relay. Returns its role name."""
        raise NotImplementedError

    def relay_leave(self, name: str) -> None:
        raise NotImplementedError

    def voter_replace(self, name: str) -> str:
        """etcd learner-add, promote, remove ``name``. Returns the new voter name.

        Wave 0 performs the etcd membership change only. Discovery does not yet
        republish the member list in a control head.
        """
        raise NotImplementedError
