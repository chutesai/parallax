"""Stopped-rank control epochs without a GPU collective spanning WAN work.

The caller supplies a fresh, node-shared attempt directory after all local
training has stopped. This is a control protocol, not a replacement for a
distributed tensor collective. A restarted rank cannot reuse an old attempt.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid


class TerminalEpochError(RuntimeError):
    pass


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _put(path: Path, value) -> None:
    """Publish complete bytes once; readers never see a partially written JSON."""
    data = _encode(value)
    while True:
        try:
            _put_once(path, data)
            return
        except OSError as exc:
            # Disk exhaustion must not advance one rank to another command
            # while its peers still wait for this receipt. Keep this exact
            # nonce/command in RAM and retry after external cleanup/recovery.
            print(f"[terminal-epoch] storage retry {path}: {exc}", file=sys.stderr, flush=True)
            time.sleep(5.0)


def _put_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise TerminalEpochError(f"terminal immutable record conflict: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_bytes())


class FilesystemBroadcast:
    """RankLockstep transport for one stopped-rank epoch.

    Every message has an all-rank readiness barrier. The leader may do WAN
    work between messages while followers wait on files, with no NCCL work
    outstanding. ``terminal_stopped`` is accepted only by explicit terminal
    promotion, never by the regular training-step path.
    """

    terminal_stopped = True

    def __init__(self, directory, rank, world_size, *, timeout_s=600.0,
                 poll_s=0.02, abort_directory=None):
        self.directory = Path(directory)
        self.rank, self.world_size = int(rank), int(world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError("invalid terminal rank")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self.abort_directory = Path(abort_directory) if abort_directory else self.directory
        self.sequence = 0

    def _wait(self, predicate):
        start = time.monotonic()
        while not predicate():
            failures = list(self.abort_directory.glob("failed-*.json"))
            if failures:
                raise TerminalEpochError(f"terminal peer failed: {_read(failures[0])}")
            if self.timeout_s > 0 and time.monotonic() - start >= self.timeout_s:
                raise TerminalEpochError("terminal local-rank rendezvous timed out")
            time.sleep(self.poll_s)

    def broadcast_bytes(self, data):
        sequence = self.sequence
        self.sequence += 1
        message = self.directory / f"message-{sequence:08d}"
        _put(message / f"ready-{self.rank}.json", {"rank": self.rank, "sequence": sequence})
        self._wait(lambda: all((message / f"ready-{rank}.json").is_file()
                               for rank in range(self.world_size)))
        payload_path = message / "payload.json"
        if self.rank == 0:
            if data is None:
                raise TerminalEpochError("terminal broadcast leader supplied no data")
            raw = bytes(data)
            _put(payload_path, {"sequence": sequence,
                               "sha256": hashlib.sha256(raw).hexdigest(),
                               "data": base64.b64encode(raw).decode()})
        elif data is not None:
            raise TerminalEpochError("terminal broadcast follower supplied data")
        self._wait(payload_path.is_file)
        payload = _read(payload_path)
        raw = base64.b64decode(payload["data"], validate=True)
        if payload["sequence"] != sequence or hashlib.sha256(raw).hexdigest() != payload["sha256"]:
            raise TerminalEpochError("terminal broadcast payload identity mismatch")
        _put(message / f"read-{self.rank}.json", {"rank": self.rank})
        self._wait(lambda: all((message / f"read-{rank}.json").is_file()
                               for rank in range(self.world_size)))
        return raw

    def all_ok(self, ok):
        """Rank agreement (RankLockstep.sync) over the filesystem: every rank writes its
        flag for this sequence; the verdict is the AND over all ranks."""
        sequence = self.sequence
        self.sequence += 1
        vote = self.directory / f"vote-{sequence:08d}"
        _put(vote / f"ok-{self.rank}.json", {"rank": self.rank, "ok": bool(ok)})
        self._wait(lambda: all((vote / f"ok-{rank}.json").is_file()
                               for rank in range(self.world_size)))
        return all(bool(_read(vote / f"ok-{rank}.json")["ok"]) for rank in range(self.world_size))


class TerminalEpochPump:
    """All ranks execute one common command, collecting small JSON results.

    ``leader_command`` is called only on rank zero, after every local rank is
    stopped and ready. WAN polling belongs there or in a command handler using
    ``promote``. Handlers are synchronous node-local safe-boundary operations.
    Do not put an unbounded, assignment-blind ACK loop inside a handler.
    """

    def __init__(self, directory, rank, world_size, *, timeout_s=600.0, poll_s=0.02):
        self.directory = Path(directory)
        self.rank, self.world_size = int(rank), int(world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError("invalid terminal rank")
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self.epoch = 0
        self.active_epoch = None
        self.nonce = uuid.uuid4().hex
        _put(self.directory / f"rank-{self.rank}.json",
             {"rank": self.rank, "world_size": self.world_size,
              "pid": os.getpid(), "nonce": self.nonce})

    def cycle(self, leader_command, handlers):
        epoch = self.epoch
        self.epoch += 1
        directory = self.directory / f"epoch-{epoch:08d}"
        transport = FilesystemBroadcast(directory / "control", self.rank, self.world_size,
                                        timeout_s=self.timeout_s, poll_s=self.poll_s,
                                        abort_directory=directory)
        _put(directory / f"ready-{self.rank}.json", {"nonce": self.nonce, "epoch": epoch})
        transport._wait(lambda: all((directory / f"ready-{r}.json").is_file()
                                   for r in range(self.world_size)))
        for rank in range(self.world_size):
            member = _read(self.directory / f"rank-{rank}.json")
            ready = _read(directory / f"ready-{rank}.json")
            if member["world_size"] != self.world_size or ready != {"nonce": member["nonce"], "epoch": epoch}:
                raise TerminalEpochError("terminal rank incarnation/readiness mismatch")
        command_path = directory / "command.json"
        if self.rank == 0:
            # All ranks have consumed epoch N-2 before they can be ready for N.
            if epoch >= 2:
                shutil.rmtree(self.directory / f"epoch-{epoch-2:08d}", ignore_errors=True)
            try:
                command = dict(leader_command())
                if command.get("action") not in handlers:
                    raise TerminalEpochError("unknown terminal action")
                command.setdefault("payload", {})
                _put(command_path, {"epoch": epoch, "command": command,
                                    "sha256": hashlib.sha256(_encode(command)).hexdigest()})
            except Exception as exc:
                command = {"action": "__error__", "payload": {"error": repr(exc)}}
                _put(command_path, {"epoch": epoch, "command": command,
                                    "sha256": hashlib.sha256(_encode(command)).hexdigest()})
        transport._wait(command_path.is_file)
        envelope = _read(command_path)
        command = envelope["command"]
        digest = hashlib.sha256(_encode(command)).hexdigest()
        if envelope["epoch"] != epoch or envelope["sha256"] != digest:
            raise TerminalEpochError("terminal command identity mismatch")
        self.active_epoch = directory
        try:
            if command["action"] == "__error__":
                raise TerminalEpochError(command["payload"]["error"])
            result = handlers[command["action"]](command["payload"])
            _put(directory / f"result-{self.rank}.json", {"ok": True, "result": result,
                                                        "command_sha256": digest})
        except Exception as exc:
            failure = {"rank": self.rank, "error": repr(exc)}
            _put(directory / f"failed-{self.rank}.json", failure)
            _put(directory / f"result-{self.rank}.json", {"ok": False, **failure,
                                                        "command_sha256": digest})
        finally:
            self.active_epoch = None
        # Collect failures too: an exception releases peers waiting in a
        # filesystem promotion broadcast, then every rank observes the error.
        start = time.monotonic()
        while not all((directory / f"result-{r}.json").is_file() for r in range(self.world_size)):
            if self.timeout_s > 0 and time.monotonic() - start >= self.timeout_s:
                raise TerminalEpochError("terminal completion timed out; rank state retained")
            time.sleep(self.poll_s)
        rows = [_read(directory / f"result-{r}.json") for r in range(self.world_size)]
        if any(row.get("command_sha256") != digest for row in rows):
            raise TerminalEpochError("terminal completion belongs to another command")
        if any(not row["ok"] for row in rows):
            raise TerminalEpochError(f"terminal epoch {epoch} failed: {rows}")
        return command, [row["result"] for row in rows]

    def promote(self, site, completed_step):
        """Run the real promotion machine on every stopped local rank."""
        if self.active_epoch is None:
            raise TerminalEpochError("terminal promotion requires an active common epoch")
        if site is None:
            return None
        if site.lockstep.rank != self.rank or site.lockstep.world_size != self.world_size:
            raise TerminalEpochError("terminal promotion rank layout mismatch")
        original = site.lockstep.transport
        site.lockstep.transport = FilesystemBroadcast(
            self.active_epoch / "promotion", self.rank, self.world_size,
            timeout_s=self.timeout_s, poll_s=self.poll_s, abort_directory=self.active_epoch)
        try:
            site.service(int(completed_step), held=True, terminal=True)
            return {"revision": getattr(getattr(site, "_active", None), "revision", None)}
        finally:
            site.lockstep.transport = original
