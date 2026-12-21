"""How the deployment kit reaches a host: a shell on the host fed over one pipe, nothing installed first.

Three ways, chosen by the host's ``ssh`` string in the plan:

``ubuntu@203.0.113.10``                         plain OpenSSH by key (``ssh ... <target> bash -s``)
``ubuntu@10.0.0.10 -J ubuntu@203.0.113.10``    the same through a jump host (private-only hosts); every token
                                                after the first is handed to ``ssh`` as an option
``sim:<simroot>:<name>``                        a rehearsal host: ``nsenter`` into the namespaces of the process
                                                whose pid is in ``<simroot>/hosts/<name>/init.pid``
``local:``                                      this machine (tests)

The program is always a bash script on standard input (or ``bash -c`` when standard input carries bytes);
files travel as bytes or as a tar stream over the same pipe. No cloud CLI wrapper, no agent on the host.
"""
from __future__ import annotations

import io
import os
import shlex
import subprocess
import tarfile
from pathlib import Path

SSH_BASE = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=15"]


class TransportError(RuntimeError):
    pass


def check_tar_members(tf: tarfile.TarFile) -> int:
    """Refuse a tar that could write outside the directory it is unpacked in; returns the member count."""
    n = 0
    for m in tf:
        name = m.name
        if name.startswith("/") or ".." in Path(name).parts:
            raise TransportError(f"REFUSED_UNSAFE_TAR_MEMBER: {name!r}")
        if m.issym() or m.islnk():
            target = m.linkname
            if target.startswith("/") or ".." in Path(target).parts:
                raise TransportError(f"REFUSED_UNSAFE_TAR_LINK: {name!r} -> {target!r}")
        if m.isdev():
            raise TransportError(f"REFUSED_UNSAFE_TAR_MEMBER: device {name!r}")
        n += 1
    return n


class Transport:
    """One host. ``remote`` says whether the shell command is one string for a remote shell (ssh) or an argv."""

    name = "?"
    remote = False

    def argv_prefix(self) -> list[str]:
        raise NotImplementedError

    def _argv(self, script: str, with_stdin: bool) -> list[str]:
        pre = self.argv_prefix()
        if self.remote:
            return pre + (["bash -c " + shlex.quote(script)] if with_stdin else ["bash -s"])
        return pre + (["bash", "-c", script] if with_stdin else ["bash", "-s"])

    def exec(self, script: str, *, stdin=None, timeout: float = 55.0) -> tuple[int, bytes, bytes]:
        """(exit code, stdout, stderr). ``stdin``: None (the script itself is the input), bytes, or an open
        binary file that is streamed."""
        with_stdin = stdin is not None
        argv = self._argv(script, with_stdin)
        kw: dict = {}
        if not with_stdin:
            kw["input"] = script.encode("utf-8")
        elif isinstance(stdin, (bytes, bytearray)):
            kw["input"] = bytes(stdin)
        else:
            kw["stdin"] = stdin
        try:
            cp = subprocess.run(argv, capture_output=True, timeout=timeout, **kw)
        except subprocess.TimeoutExpired as exc:
            return 124, exc.stdout or b"", (exc.stderr or b"") + f"\nTRANSPORT_TIMEOUT after {timeout:.0f}s".encode()
        except FileNotFoundError as exc:
            return 127, b"", f"TRANSPORT_MISSING_PROGRAM {exc}".encode()
        return cp.returncode, cp.stdout, cp.stderr

    def run(self, script: str, *, stdin: bytes | None = None, timeout: float = 55.0, check: bool = False) -> tuple[int, str]:
        rc, out, err = self.exec(script, stdin=stdin, timeout=timeout)
        text = (out + err).decode("utf-8", "replace")
        if check and rc != 0:
            raise TransportError(f"{self.name}: exit {rc}: {text[-800:]}")
        return rc, text

    def put_bytes(self, data: bytes, remote_path: str, mode: int = 0o644) -> None:
        q, tmp = shlex.quote(remote_path), shlex.quote(remote_path + ".part")
        script = (f"set -e; umask 077; mkdir -p \"$(dirname {q})\"; cat > {tmp}; chmod {mode:o} {tmp}; mv -f {tmp} {q}")
        rc, out, err = self.exec(script, stdin=bytes(data))
        if rc != 0:
            raise TransportError(f"{self.name}: put {remote_path}: exit {rc}: {(out + err).decode('utf-8', 'replace')[-400:]}")

    def put_tar(self, tar_bytes_or_path, remote_dir: str, *, timeout: float = 900.0) -> int:
        """Unpack a tar (plain or gzip) into ``remote_dir``; returns the member count. The members are checked
        HERE, before a byte is sent: no absolute path, no ``..``, no link out of the tree, no device."""
        q = shlex.quote(remote_dir)
        if isinstance(tar_bytes_or_path, (bytes, bytearray)):
            data = bytes(tar_bytes_or_path)
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                n = check_tar_members(tf)
            gz = data[:2] == b"\x1f\x8b"
            rc, out, err = self.exec(f"set -e; mkdir -p {q}; tar -x{'z' if gz else ''}f - -C {q}", stdin=data, timeout=timeout)
        else:
            path = Path(tar_bytes_or_path)
            with tarfile.open(str(path), mode="r:*") as tf:
                n = check_tar_members(tf)
            with path.open("rb") as fh:
                gz = fh.read(2) == b"\x1f\x8b"
                fh.seek(0)
                rc, out, err = self.exec(f"set -e; mkdir -p {q}; tar -x{'z' if gz else ''}f - -C {q}", stdin=fh, timeout=timeout)
        if rc != 0:
            raise TransportError(f"{self.name}: unpack into {remote_dir}: exit {rc}: {(out + err).decode('utf-8', 'replace')[-400:]}")
        return n

    def put_file(self, local_path, remote_path: str, mode: int = 0o644, *, timeout: float = 900.0) -> None:
        """Stream one (large) file."""
        q, tmp = shlex.quote(remote_path), shlex.quote(remote_path + ".part")
        with Path(local_path).open("rb") as fh:
            rc, out, err = self.exec(f"set -e; umask 077; mkdir -p \"$(dirname {q})\"; cat > {tmp}; chmod {mode:o} {tmp}; mv -f {tmp} {q}",
                                     stdin=fh, timeout=timeout)
        if rc != 0:
            raise TransportError(f"{self.name}: put {remote_path}: exit {rc}: {(out + err).decode('utf-8', 'replace')[-400:]}")

    def get_bytes(self, remote_path: str) -> bytes:
        rc, out, err = self.exec(f"cat {shlex.quote(remote_path)}", stdin=b"")
        if rc != 0:
            raise TransportError(f"{self.name}: get {remote_path}: exit {rc}: {err.decode('utf-8', 'replace')[-400:]}")
        return out


class LocalTransport(Transport):
    def __init__(self, name: str = "local"):
        self.name = name

    def argv_prefix(self) -> list[str]:
        return []


class SshTransport(Transport):
    remote = True

    def __init__(self, target: str, *, port: int = 22, options: list[str] | None = None, name: str = ""):
        if not target or target.startswith("-"):
            raise TransportError(f"not an ssh target: {target!r}")
        self.target, self.port, self.options = target, int(port or 22), list(options or [])
        self.name = name or target

    def argv_prefix(self) -> list[str]:
        argv = list(SSH_BASE)
        if self.port != 22:
            argv += ["-p", str(self.port)]
        return argv + self.options + [self.target]


class SimTransport(Transport):
    """A rehearsal host: the namespaces (user, mount, network, pid) of its init process."""

    def __init__(self, simroot: str, host: str):
        self.simroot, self.host, self.name = simroot, host, f"sim:{host}"

    def pid(self) -> int:
        f = Path(self.simroot) / "hosts" / self.host / "init.pid"
        try:
            pid = int(f.read_text().strip())
        except (OSError, ValueError):
            raise TransportError(f"{self.name}: no init pid in {f}: the rehearsal host is not up") from None
        try:
            os.kill(pid, 0)
        except OSError:
            raise TransportError(f"{self.name}: the init process {pid} of the rehearsal host is gone") from None
        return pid

    def argv_prefix(self) -> list[str]:
        return ["nsenter", "--preserve-credentials", "-U", "-m", "-n", "-p", "-t", str(self.pid())]


def transport_for(host: dict, *, ssh_options: list[str] | None = None) -> Transport:
    """The transport of one host entry of the plan (``plan['hosts'][name]``)."""
    spec = str(host.get("ssh") or "").strip()
    name = str(host.get("name") or spec)
    if spec == "local:" or spec.startswith("local:"):
        return LocalTransport(name)
    if spec.startswith("sim:"):
        simroot, _, hname = spec[4:].rpartition(":")
        if not simroot or not hname:
            raise TransportError(f"host {name}: a rehearsal host is written sim:<simroot>:<name>, got {spec!r}")
        return SimTransport(simroot, hname)
    if not spec:
        raise TransportError(f"host {name}: no ssh target in the plan")
    tokens = spec.split()
    return SshTransport(tokens[0], port=int(host.get("ssh_port") or 22),
                        options=list(ssh_options or []) + tokens[1:], name=name)
