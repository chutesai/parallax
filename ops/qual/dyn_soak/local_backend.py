"""Wave 0 local backend: etcd, stub relays and stub trainers on this host.

Stage 1 swaps the role commands for ``run_backbone`` + pxp2p and the participant
container; the fault API stays. Every trainer→relay and relay→etcd TCP connection
goes through ``fault_proxy`` so partition, delay, loss and isolate are real
socket faults. Relay↔relay traffic uses the same public advertise proxy when a
peer dials ``public_addrs``.

Limits, on purpose:
- SNAT groups are labels. All processes share the host stack, so AT-3's shared
  translated address is not reproduced here (the compose backend's natgw is).
- ``disk_full`` has no per-role disk image and raises ``NotSupported``.
- The stub binds ``--backend-addr`` itself, so a private backend listen cannot
  sit behind the proxy. The topology still records which pairs are private.
- Teardown signals only PIDs this process started (and their children), after
  checking the command line still belongs to this run. No pattern kills.

No ssh, no gcloud, no remote host.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from ops.qual.dyn_sim.process import spawn_logged

from .backend import Backend, EventLog, FaultInjector, NotSupported
from .fault_proxy import call as proxy_call
from .topology import RelaySpec, Topology

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ETCD = (
    "/tmp/parallax/"
    "scratchpad/etcd/etcd-v3.5.17-darwin-arm64/etcd"
)
PYTHON = os.environ.get("MESH_QUAL_PYTHON", sys.executable)

SNAT_LIMIT = (
    "local backend labels NAT groups only; processes share the host stack and do not "
    "share a translated egress address. Compose natgw MASQUERADE is what AT-3 runs."
)


def etcd_bin() -> str:
    path = os.environ.get("DYN_ETCD_BIN", DEFAULT_ETCD)
    if not Path(path).is_file():
        raise FileNotFoundError(f"etcd binary not found at {path} (set DYN_ETCD_BIN)")
    return path


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cmdline(pid: int) -> str:
    try:
        return subprocess.check_output(
            ["ps", "-p", str(int(pid)), "-o", "command="], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, OSError, ValueError):
        return ""


def _descendants(pid: int) -> list[int]:
    try:
        text = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid="], text=True, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        return []
    children: dict[int, list[int]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                children.setdefault(int(parts[1]), []).append(int(parts[0]))
            except ValueError:
                continue
    found: list[int] = []
    stack = [pid]
    seen = {pid}
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if child not in seen:
                seen.add(child)
                found.append(child)
                stack.append(child)
    return found


def _tail(path: Path, n: int = 40) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def _proxied_pair(a: str, b: str) -> bool:
    """True when at least one direction is a fault-proxy link.

    etcd raft (voter to voter) is direct loopback. Recording that partition
    as applied would hide a live peer connection.
    """

    def one(src: str, dst: str) -> bool:
        if src == "*" and (dst.startswith("relay") or dst.startswith("etcd")):
            return True
        if dst.startswith("relay"):
            return True
        if src.startswith("relay") and dst.startswith(("etcd", "relay")):
            return True
        return False

    return one(str(a), str(b)) or one(str(b), str(a))


def _child_env() -> dict[str, str]:
    """Minimal environment. Trainer specs are checked for a single bootstrap host,
    so this must not carry proxy URLs, etcd endpoints, or other host:port values."""
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "LANG": os.environ.get("LANG", "C"),
        "PYTHONPATH": str(REPO),
        "PYTHONUNBUFFERED": "1",
    }


class Proc:
    """One child. Signals go to this exact PID, never to a name pattern."""

    def __init__(self, name: str, argv: list[str], *, env: dict, cwd: str, log_path: Path):
        self.name = name
        self.argv = list(argv)
        self.env = dict(env)
        self.cwd = cwd
        self.log_path = Path(log_path)
        self.proc: subprocess.Popen | None = None

    def start(self) -> Proc:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            log.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {self.name}\n".encode())
            log.flush()
            self.proc = spawn_logged(self.argv, env=self.env, cwd=self.cwd, log=log)
        return self

    @property
    def pid(self) -> int | None:
        return None if self.proc is None else self.proc.pid

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait(self, timeout: float) -> int | None:
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None


@dataclass
class Role:
    name: str
    kind: str
    argv: list[str] = field(default_factory=list)
    env: dict = field(default_factory=dict)
    log_path: str = ""
    status_path: str = ""
    meta: dict = field(default_factory=dict)
    proc: Proc | None = None
    pid: int | None = None

    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.alive()
        if not self.pid:
            return False
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


class LocalBackend(Backend, FaultInjector):
    kind = "local"

    def __init__(self, topology: Topology | dict, out: str | Path, *, detach_on_success: bool = False):
        self.topology = topology if isinstance(topology, Topology) else Topology.from_dict(topology)
        self.out = Path(out)
        self.detach_on_success = bool(detach_on_success)
        self.events = EventLog(self.out / "events.jsonl")
        self.roles: dict[str, Role] = {}
        self.control_sock = ""
        self.bootstrap_addr = ""
        self.key_paths: dict[str, str] = {}
        self.keys_dir = self.out / "keys"
        self.cluster_token = f"dynsoak-{self.topology.run_id}"
        self._key_for: dict[str, dict[str, str]] = {}
        self._up = False
        self._stopped = False
        self._detach = False
        self._armed = False
        self._prev_signals: dict = {}
        self._isolated: set[str] = set()

    # ---------------------------------------------------------------- lifecycle
    def up(self) -> None:
        if self._up:
            raise RuntimeError("local backend is already up")
        self.out.mkdir(parents=True, exist_ok=True)
        self._arm()
        try:
            self._bring_up()
            self._up = True
            self._save_state()
            self.events.append("up", result="ok", kind="local", run_id=self.topology.run_id)
            if self.detach_on_success:
                self._disarm()
        except Exception:
            self.events.append("up", result="error", kind="local")
            self.down()
            raise

    def down(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        pids = self._owned_pids()
        for pid in pids:
            self._signal_pid(pid, signal.SIGTERM)
        deadline = time.time() + 3.0
        while time.time() < deadline and any(self._pid_alive(pid) for pid in pids):
            time.sleep(0.05)
        for pid in pids:
            if self._pid_alive(pid):
                self._signal_pid(pid, signal.SIGKILL)
        for role in self.roles.values():
            if role.proc is not None and role.proc.proc is not None:
                with contextlib.suppress(Exception):
                    role.proc.proc.wait(timeout=2)
        if self.control_sock:
            with contextlib.suppress(OSError):
                os.unlink(self.control_sock)
        self._up = False
        self.events.append("down", result="ok", pids=pids)
        self._save_state()
        self._disarm()

    def start_role(self, name: str) -> None:
        role = self._role(name)
        if role.alive():
            self.events.append("start_role", name=name, result="already-running", pid=role.pid)
            return
        if role.kind == "etcd":
            self._spawn(role, self._etcd_argv(role, state="existing" if Path(role.meta["data_dir"]).exists() else "new"))
        elif role.kind == "relay":
            self._spawn(role, role.argv)
        elif role.kind == "trainer":
            self._spawn(role, role.argv)
        else:
            raise NotSupported("start_role", f"cannot restart {role.kind}")
        self._push_pids()
        self._save_state()
        self.events.append("start_role", name=name, result="ok", pid=role.pid)

    def stop_role(self, name: str) -> None:
        self.term(name)

    # ---------------------------------------------------------------- views
    def endpoints(self) -> dict:
        relays = {}
        trainers = {}
        etcd = {}
        for role in self.roles.values():
            if role.kind == "relay":
                relays[role.name] = {
                    "advertise": role.meta.get("advertise"),
                    "listen": role.meta.get("listen"),
                    "backend_addrs": list(role.meta.get("backend_addrs", [])),
                    "backend_networks": list(role.meta.get("backend_networks", [])),
                    "region": role.meta.get("region"),
                }
            elif role.kind == "trainer":
                trainers[role.name] = {
                    "bootstrap": role.meta.get("bootstrap"),
                    "nat_group": role.meta.get("nat_group"),
                    "snat_egress": role.meta.get("snat_egress"),
                    "snat_real": False,
                }
            elif role.kind == "etcd" and not role.meta.get("removed"):
                etcd[role.name] = role.meta.get("client_url")
        links = []
        relays_by_index = {r.index: r for r in self.topology.relays}
        indexes = sorted(relays_by_index)
        for i, left in enumerate(indexes):
            for right in indexes[i + 1:]:
                shared = self.topology.shared_backends(left, right)
                links.append({
                    "a": f"relay{left}",
                    "b": f"relay{right}",
                    "kind": "private" if shared else "public",
                    "backend_network_id": shared[0] if shared else None,
                })
        return {
            "bootstrap": self.bootstrap_addr,
            "relays": relays,
            "trainers": trainers,
            "etcd": etcd,
            "links": links,
            "snat": SNAT_LIMIT,
        }

    def socket_census(self) -> dict:
        census = {}
        for role in self.roles.values():
            if role.pid:
                census[role.name] = _listen_sockets(role.pid)
        return census

    def launch_specs(self) -> dict:
        specs = {}
        for role in self.roles.values():
            if role.kind not in ("relay", "trainer", "etcd"):
                continue
            spec = {"argv": list(role.argv), "env": dict(role.env)}
            if role.kind == "trainer":
                spec.update({
                    "nat_group": role.meta.get("nat_group"),
                    "snat_egress": role.meta.get("snat_egress"),
                    "snat_real": False,
                    "snat_limit": SNAT_LIMIT,
                })
            specs[role.name] = spec
        return specs

    def logs(self) -> dict:
        return {role.name: role.log_path for role in self.roles.values() if role.log_path}

    def status_files(self) -> dict:
        return {role.name: role.status_path for role in self.roles.values() if role.status_path}

    def events_path(self) -> Path:
        return self.events.path

    def etcd_client(self):
        from .etcd_http import EtcdClient
        urls = [role.meta["client_url"] for role in self.roles.values()
                if role.kind == "etcd" and not role.meta.get("removed")]
        return EtcdClient(urls, timeout=2.0)

    def read_status(self, name: str) -> dict | None:
        path = self.roles.get(name).status_path if name in self.roles else ""
        if not path:
            return None
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None

    def read_statuses(self) -> dict:
        return {name: status for name, status in
                ((role.name, self.read_status(role.name)) for role in self.roles.values()) if status}

    # ---------------------------------------------------------------- faults
    def kill(self, name: str) -> None:
        self._signal_role(name, signal.SIGKILL, "kill")

    def term(self, name: str) -> None:
        self._signal_role(name, signal.SIGTERM, "term")

    def pause(self, name: str) -> None:
        self._signal_role(name, signal.SIGSTOP, "pause", wait=False)

    def resume(self, name: str) -> None:
        self._signal_role(name, signal.SIGCONT, "resume", wait=False)

    def partition(self, a: str, b: str) -> None:
        if not _proxied_pair(a, b):
            self.events.append(
                "partition", a=a, b=b, result="skipped",
                reason="no proxied path; etcd raft links are direct loopback and are not faulted here",
            )
            raise NotSupported("partition", f"{a}<->{b} is not a proxied link")
        self._apply(a, b, "blackhole")
        if a != "*" and b != "*":
            self._apply(b, a, "blackhole")
        self.events.append("partition", a=a, b=b, result="ok", mode="blackhole")

    def heal(self, a: str, b: str) -> None:
        if b in ("all", "*") or a == b:
            self._clear_role(a)
            self._isolated.discard(a)
            self.events.append("heal", a=a, b=b, result="ok", mode="unisolate")
            return
        self._apply(a, b, "pass")
        if a != "*" and b != "*":
            self._apply(b, a, "pass")
        self.events.append("heal", a=a, b=b, result="ok", mode="pass")

    def isolate(self, name: str) -> None:
        note = ""
        if name.startswith("relay"):
            self._apply("*", name, "drop")
            for other in self._names("relay"):
                if other != name:
                    self._apply(name, other, "drop")
            for etcd in self._names("etcd"):
                self._apply(name, etcd, "drop")
            note = "private backend listens are not behind the proxy"
        elif name.startswith("trainer"):
            for relay in self._names("relay"):
                self._apply(name, relay, "drop")
        elif name.startswith("etcd"):
            # Raft peer sockets are direct loopback, not proxied. This cuts
            # the relay client paths and says so.
            for relay in self._names("relay"):
                self._apply(relay, name, "drop")
            self._isolated.add(name)
            self._push_pids()
            self.events.append(
                "isolate", name=name, result="partial",
                note="etcd raft peer links stay up; relay client paths are dropped",
            )
            return
        else:
            raise NotSupported("isolate", f"unknown role {name}")
        self._isolated.add(name)
        self._push_pids()
        self.events.append("isolate", name=name, result="ok", note=note)

    def delay(self, a: str, b: str, ms: float, jitter_ms: float = 0) -> None:
        if not _proxied_pair(a, b):
            self.events.append("delay", a=a, b=b, ms=ms, result="skipped",
                               reason="no proxied path; etcd raft links are direct loopback")
            raise NotSupported("delay", f"{a}<->{b} is not a proxied link")
        fields = {"delay_ms": float(ms), "jitter_ms": float(jitter_ms)}
        self._apply(a, b, "delay", **fields)
        if a != "*" and b != "*":
            self._apply(b, a, "delay", **fields)
        self.events.append("delay", a=a, b=b, ms=ms, jitter_ms=jitter_ms, result="ok")

    def loss(self, a: str, b: str, pct: float) -> None:
        if not _proxied_pair(a, b):
            self.events.append("loss", a=a, b=b, pct=pct, result="skipped",
                               reason="no proxied path; etcd raft links are direct loopback")
            raise NotSupported("loss", f"{a}<->{b} is not a proxied link")
        self._apply(a, b, "loss", loss_pct=float(pct))
        if a != "*" and b != "*":
            self._apply(b, a, "loss", loss_pct=float(pct))
        self.events.append("loss", a=a, b=b, pct=pct, result="ok")

    def disk_full(self, name: str) -> None:
        self.events.append("disk_full", name=name, result="skipped",
                           reason="local backend has no per-role disk image")
        raise NotSupported("disk_full", "not supported on the local backend; the compose backend fills a size-limited tmpfs")

    def disk_ok(self, name: str) -> None:
        self.events.append("disk_ok", name=name, result="skipped",
                           reason="local backend has no per-role disk image")
        raise NotSupported("disk_ok", "not supported on the local backend")

    def relay_join(self) -> str:
        from .keys import ROLE_DOMAIN, canonical, load_key, public_hex, sign
        index = 0
        for role in self.roles.values():
            if role.kind == "relay":
                index = max(index, int(role.meta.get("index", -1)) + 1)
        name = f"relay{index}"
        spec = RelaySpec(index, "joined", 64, [])
        # Topology.validate() rejects a duplicate index; appending a fresh one is safe.
        self.topology.relays.append(spec)
        operator = load_key(self.key_paths["operator0.key"])
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        key = Ed25519PrivateKey.generate()
        key_path = self.keys_dir / f"{name}.key"
        key_path.write_bytes(key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()))
        key_path.chmod(0o600)
        cert = sign(operator, ROLE_DOMAIN, {
            "subject": public_hex(key), "role": "relay",
            "expiry": int(time.time()) + 86400, "run_id": self.topology.run_id,
        })
        cert_path = self.keys_dir / f"{name}.cert"
        cert_path.write_bytes(canonical(cert))
        self.key_paths[f"{name}.key"] = str(key_path)
        self.key_paths[f"{name}.cert"] = str(cert_path)
        self._key_for[name] = {"key": str(key_path), "cert": str(cert_path)}
        role = self._prepare_relay(spec, head=False)
        self._spawn(role, role.argv)
        self._push_pids()
        self._wait_advertise(role.meta["advertise"], timeout=15)
        self._save_state()
        self.events.append("relay_join", name=name, result="ok", advertise=role.meta["advertise"])
        return name

    def relay_leave(self, name: str) -> None:
        if not name.startswith("relay"):
            raise NotSupported("relay_leave", f"{name} is not a relay")
        self._signal_role(name, signal.SIGTERM, "relay_leave")

    def voter_replace(self, name: str) -> str:
        """Learner-add, wait until the process is a member, promote, remove ``name``.

        Wave 0 does the etcd membership change only. Relays keep the endpoints
        they were started with; a removed member fails fast and the survivors
        still form a quorum. Control heads do not yet copy the member list.
        """
        target = self._role(name)
        if target.kind != "etcd":
            raise NotSupported("voter_replace", f"{name} is not an etcd voter")
        listed = self._member_by_name(name)
        old_id = str(listed["ID"])
        new_index = 1 + max(int(role.name.removeprefix("etcd")) for role in self.roles.values() if role.kind == "etcd")
        new_name = f"etcd{new_index}"
        client_port, peer_port = free_port(), free_port()
        data_dir = self.out / "etcd" / new_name
        data_dir.mkdir(parents=True, exist_ok=True)
        peer_url = f"http://127.0.0.1:{peer_port}"
        client_url = f"http://127.0.0.1:{client_port}"
        # etcd 3.5 refuses MemberAdd until this member has been connected to every
        # peer for the health interval (~5s). A cluster that is already serving
        # reads still returns "unhealthy cluster" inside that window.
        added = self._reconfig("/v3/cluster/member/add", {"peerURLs": [peer_url], "isLearner": True})
        new_id = str((added.get("member") or {}).get("ID", ""))
        role = Role(new_name, "etcd", log_path=str(self.out / "logs" / f"{new_name}.log"), meta={
            "client_port": client_port, "peer_port": peer_port, "data_dir": str(data_dir),
            "peer_url": peer_url, "client_url": client_url, "member_id": new_id, "learner": True,
        })
        self.roles[new_name] = role
        self._spawn(role, self._etcd_argv(role, state="existing"))
        joined = self._wait_member_name(new_name, timeout=20)
        member_id = str(joined.get("ID") or new_id)
        self._promote(member_id)
        role.meta["learner"] = False
        role.meta["member_id"] = member_id
        # Remove has the same connectivity gate toward the member that just promoted.
        self._reconfig("/v3/cluster/member/remove", {"ID": old_id})
        target.meta["removed"] = True
        if target.alive():
            self._signal_role(name, signal.SIGTERM, "voter_remove")
        self._save_state()
        self.events.append("voter_replace", name=name, new=new_name, old_id=old_id,
                           new_id=member_id, result="ok")
        return new_name

    # ---------------------------------------------------------------- construction
    def _bring_up(self) -> None:
        self._stopped = False
        self.keys_dir.mkdir(parents=True, exist_ok=True)
        from .keys import generate_keyset
        self.key_paths = generate_keyset(
            self.keys_dir, relays=len(self.topology.relays), trainers=len(self.topology.trainers),
            operators=1, run_id=self.topology.run_id,
        )
        # generate_keyset numbers files in list order, which is not always the role index.
        for position, spec in enumerate(self.topology.relays):
            self._key_for[spec.name] = {
                "key": self.key_paths[f"relay{position}.key"],
                "cert": self.key_paths[f"relay{position}.cert"],
            }
        for position, spec in enumerate(self.topology.trainers):
            self._key_for[spec.name] = {
                "key": self.key_paths[f"trainer{position}.key"],
                "token": self.key_paths[f"token{position}.json"],
            }
        for index in range(self.topology.etcd_voters):
            self._add_etcd_member(f"etcd{index}")
        self._start_etcd_cluster()
        self._start_proxy()
        for spec in self.topology.relays:
            role = self._prepare_relay(spec, head=True)
            self._spawn(role, role.argv)
        self._push_pids()
        self.bootstrap_addr = self.roles[self.topology.bootstrap().name].meta["advertise"]
        self._wait_relay_set(timeout=20)
        for spec in self.topology.trainers:
            role = self._prepare_trainer(spec)
            self._spawn(role, role.argv)
        self._push_pids()
        if self.topology.trainers:
            self._wait_trainers(timeout=25)
        self._save_state()

    def _add_etcd_member(self, name: str) -> Role:
        client_port, peer_port = free_port(), free_port()
        data_dir = self.out / "etcd" / name
        if data_dir.exists():
            raise RuntimeError(f"{data_dir} already exists; refusing to reuse etcd data")
        data_dir.mkdir(parents=True)
        role = Role(name, "etcd", log_path=str(self.out / "logs" / f"{name}.log"), meta={
            "client_port": client_port,
            "peer_port": peer_port,
            "data_dir": str(data_dir),
            "peer_url": f"http://127.0.0.1:{peer_port}",
            "client_url": f"http://127.0.0.1:{client_port}",
        })
        self.roles[name] = role
        return role

    def _start_etcd_cluster(self) -> None:
        for role in list(self.roles.values()):
            if role.kind == "etcd" and role.proc is None:
                self._spawn(role, self._etcd_argv(role, state="new"))
        self._wait_etcd(timeout=25)

    def _etcd_argv(self, role: Role, *, state: str) -> list[str]:
        meta = role.meta
        return [
            etcd_bin(),
            "--name", role.name,
            "--data-dir", meta["data_dir"],
            "--listen-client-urls", meta["client_url"],
            "--advertise-client-urls", meta["client_url"],
            "--listen-peer-urls", meta["peer_url"],
            "--initial-advertise-peer-urls", meta["peer_url"],
            "--initial-cluster", self._initial_cluster(),
            "--initial-cluster-token", self.cluster_token,
            "--initial-cluster-state", state,
        ]

    def _initial_cluster(self) -> str:
        parts = []
        for role in self.roles.values():
            if role.kind == "etcd" and not role.meta.get("removed"):
                parts.append(f"{role.name}={role.meta['peer_url']}")
        return ",".join(parts)

    def _start_proxy(self) -> None:
        token = os.urandom(4).hex()
        self.control_sock = f"/tmp/dynfp-{token}.sock"
        argv = [PYTHON, "-m", "ops.qual.dyn_soak.fault_proxy", "--control", self.control_sock]
        role = Role("proxy", "proxy", argv=argv, env=_child_env(), log_path=str(self.out / "logs" / "proxy.log"))
        role.env["PYTHONPATH"] = str(REPO)
        self.roles["proxy"] = role
        self._spawn(role, argv)
        deadline = time.time() + 10
        while not os.path.exists(self.control_sock):
            if not role.alive():
                raise RuntimeError(f"fault proxy exited\n{_tail(Path(role.log_path))}")
            if time.time() > deadline:
                raise TimeoutError("fault proxy control socket did not appear")
            time.sleep(0.05)

    def _add_public_proxy(self, relay: str, upstream_port: int) -> str:
        reply = self._proxy({
            "op": "add_listen", "name": relay,
            "upstream_host": "127.0.0.1", "upstream_port": upstream_port,
        })
        host, port = reply["listen"]
        return f"{host}:{port}"

    def _add_etcd_proxy(self, relay: str, etcd: str) -> str:
        upstream = self.roles[etcd].meta["client_port"]
        link = f"{relay}->{etcd}"
        reply = self._proxy({
            "op": "add_listen", "name": link, "link": link,
            "upstream_host": "127.0.0.1", "upstream_port": upstream,
        })
        host, port = reply["listen"]
        return f"http://{host}:{port}"

    def _prepare_relay(self, spec: RelaySpec, *, head: bool) -> Role:
        name = spec.name
        listen_port = free_port()
        advertise = self._add_public_proxy(name, listen_port)
        etcd_urls = []
        for etcd_name in self._names("etcd"):
            link = f"{name}->{etcd_name}"
            if self._proxy_has(link):
                etcd_urls.append(self._proxy_listen_url(link))
            else:
                etcd_urls.append(self._add_etcd_proxy(name, etcd_name))
        material = self._key_for[name]
        backend_addrs = []
        for net in spec.backend_networks:
            backend_addrs.append(f"127.0.0.1:{free_port()}")
        status = self.out / "status" / f"{name}.json"
        argv = [
            PYTHON, "-m", "ops.qual.dyn_soak.stub_relay",
            "--relay-id", name,
            "--key", material["key"],
            "--cert", material["cert"],
            "--operator-cert", self.key_paths["operator0.cert"],
            "--anchors", self.key_paths["anchors.json"],
            "--listen", f"127.0.0.1:{listen_port}",
            "--advertise", advertise,
            "--run-id", self.topology.run_id,
            "--region", spec.region,
            "--capacity", str(spec.capacity),
            "--status-file", str(status),
            "--session-ttl", str(int(self.topology.session_ttl_s)),
        ]
        for url in etcd_urls:
            argv.extend(["--etcd", url])
        # The stub keeps a single --backend-network-id (the last flag). The
        # topology still records every id; compose passes one flag per network
        # the same way. Each addr is a real extra listen on loopback.
        for addr, net in zip(backend_addrs, spec.backend_networks):
            argv.extend(["--backend-addr", addr, "--backend-network-id", net])
        if head:
            argv.extend(["--head-key", self.key_paths["head.key"], "--head-cert", self.key_paths["head.cert"]])
        role = Role(name, "relay", argv=argv, env=_child_env(), log_path=str(self.out / "logs" / f"{name}.log"),
                    status_path=str(status), meta={
                        "index": spec.index, "region": spec.region, "capacity": spec.capacity,
                        "listen": f"127.0.0.1:{listen_port}", "advertise": advertise,
                        "backend_addrs": backend_addrs, "backend_networks": list(spec.backend_networks),
                        "etcd": etcd_urls,
                    })
        self.roles[name] = role
        return role

    def _prepare_trainer(self, spec) -> Role:
        name = spec.name
        status = self.out / "status" / f"{name}.json"
        state_dir = self.out / "trainer" / name
        state_dir.mkdir(parents=True, exist_ok=True)
        bootstrap = self.bootstrap_addr
        argv = [
            PYTHON, "-m", "ops.qual.dyn_soak.stub_trainer",
            "--bootstrap", bootstrap,
            "--anchors", self.key_paths["anchors.json"],
            "--key", self._key_for[name]["key"],
            "--token", self._key_for[name]["token"],
            "--status-file", str(status),
            "--heartbeat-s", str(self.topology.heartbeat_s),
            "--state-dir", str(state_dir),
        ]
        role = Role(name, "trainer", argv=argv, env=_child_env(), log_path=str(self.out / "logs" / f"{name}.log"),
                    status_path=str(status), meta={
                        "index": spec.index, "nat_group": spec.nat_group, "bootstrap": bootstrap,
                        "snat_egress": f"emulated:{spec.nat_group}",
                    })
        self.roles[name] = role
        return role

    def _spawn(self, role: Role, argv: list[str]) -> None:
        role.argv = list(argv)
        env = role.env or _child_env()
        role.env = env
        role.proc = Proc(role.name, argv, env=env, cwd=str(REPO), log_path=Path(role.log_path)).start()
        role.pid = role.proc.pid

    # ---------------------------------------------------------------- waits
    def _wait_etcd(self, timeout: float) -> None:
        from .etcd_http import EtcdClient
        deadline = time.time() + timeout
        last = ""
        members = [role for role in self.roles.values() if role.kind == "etcd" and not role.meta.get("removed") and role.proc]
        while time.time() < deadline:
            ready = 0
            for role in members:
                if not role.alive():
                    raise RuntimeError(f"{role.name} exited\n{_tail(Path(role.log_path))}")
                try:
                    EtcdClient([role.meta["client_url"]], timeout=0.4).member_list()
                    ready += 1
                except Exception as exc:  # noqa: BLE001 - still electing
                    last = str(exc)
            if ready == len(members) and members:
                return
            time.sleep(0.15)
        tails = {role.name: _tail(Path(role.log_path), 15) for role in members}
        raise TimeoutError(f"etcd not ready ({last}) tails={tails}")

    def _wait_relay_set(self, timeout: float) -> dict:
        from .stub_protocol import StubClient, split_addr
        host, port = split_addr(self.bootstrap_addr)
        want = len(self._names("relay"))
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            try:
                client = StubClient(host, port, timeout=2)
                try:
                    reply = client.call("relay_set")
                finally:
                    client.close()
                if reply.get("ok"):
                    count = len(reply["head"]["body"]["relay_set"])
                    if count >= want:
                        return reply
                    last = f"relay_set size {count} < {want}"
                else:
                    last = str(reply.get("code"))
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.2)
        logs = {name: _tail(Path(self.roles[name].log_path), 20) for name in self._names("relay")}
        raise TimeoutError(f"signed relay set not published ({last}) logs={logs}")

    def _wait_advertise(self, addr: str, timeout: float) -> None:
        from .stub_protocol import StubClient, split_addr
        host, port = split_addr(addr)
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            try:
                client = StubClient(host, port, timeout=2)
                try:
                    reply = client.call("hello")
                finally:
                    client.close()
                if reply.get("ok"):
                    return
                last = str(reply.get("code"))
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.2)
        raise TimeoutError(f"{addr} did not answer hello ({last})")

    def _wait_trainers(self, timeout: float) -> None:
        names = self._names("trainer")
        want = len(self._names("relay"))
        deadline = time.time() + timeout
        while time.time() < deadline:
            dead = [name for name in names if not self.roles[name].alive()]
            if dead:
                detail = {name: {"code": self.roles[name].proc.proc.returncode if self.roles[name].proc and self.roles[name].proc.proc else None,
                                 "status": self.read_status(name), "log": _tail(Path(self.roles[name].log_path), 30)}
                          for name in dead}
                raise RuntimeError(f"trainers exited before join: {detail}")
            statuses = [self.read_status(name) or {} for name in names]
            if statuses and all(item.get("joined") and int(item.get("relays_known") or 0) >= want for item in statuses):
                return
            time.sleep(0.2)
        detail = {name: self.read_status(name) for name in names}
        logs = {name: _tail(Path(self.roles[name].log_path), 25) for name in names}
        raise TimeoutError(f"trainers did not join: status={detail} logs={logs}")

    def _wait_member_name(self, name: str, timeout: float) -> dict:
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            role = self.roles[name]
            if not role.alive():
                raise RuntimeError(f"{name} exited before joining\n{_tail(Path(role.log_path))}")
            try:
                for member in self._etcd_post("/v3/cluster/member/list", {}).get("members", []):
                    if member.get("name") == name:
                        return member
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.3)
        raise TimeoutError(f"{name} did not appear in the etcd member list ({last})")

    def _promote(self, member_id: str) -> None:
        self._reconfig("/v3/cluster/member/promote", {"ID": str(member_id)}, timeout=20)

    def _reconfig(self, path: str, body: dict, *, timeout: float = 20) -> dict:
        """Retry an etcd membership RPC through the strict-reconfig window."""
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            try:
                return self._etcd_post(path, body)
            except RuntimeError as exc:
                last = str(exc)
                transient = (
                    "unhealthy cluster" in last
                    or "not enough started" in last
                    or "leader changed" in last
                    or "learner not ready" in last
                    or "can only promote a learner" in last
                )
                if path.endswith("/remove") and "member not found" in last:
                    return {}
                if path.endswith("/add") and "peerURL exists" in last:
                    return {}
                if not transient:
                    raise
            time.sleep(0.4)
        raise TimeoutError(f"{path} refused: {last}")

    def _member_by_name(self, name: str) -> dict:
        for member in self._etcd_post("/v3/cluster/member/list", {}).get("members", []):
            if member.get("name") == name:
                return member
        raise RuntimeError(f"{name} is not in the etcd member list")

    def _etcd_post(self, path: str, body: dict, endpoint: str | None = None) -> dict:
        errors = []
        urls = [endpoint] if endpoint else [
            role.meta["client_url"] for role in self.roles.values()
            if role.kind == "etcd" and not role.meta.get("removed") and role.alive()
        ]
        data = json.dumps(body).encode()
        for url in urls:
            request = urllib.request.Request(url.rstrip("/") + path, data=data,
                                              headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=3) as response:
                    payload = json.loads(response.read() or b"{}")
                if isinstance(payload, dict) and payload.get("error"):
                    raise RuntimeError(payload["error"])
                return payload
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                errors.append(f"{url}: HTTP {exc.code} {detail}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url}: {exc}")
        raise RuntimeError("; ".join(errors) or "no etcd endpoint")

    # ---------------------------------------------------------------- faults plumbing
    def _apply(self, src: str, dst: str, mode: str, **fields) -> None:
        if src == "*":
            if dst.startswith("relay"):
                self._proxy_set(f"*->{dst}", mode, **fields)
            elif dst.startswith("etcd"):
                for relay in self._names("relay"):
                    self._proxy_set(f"{relay}->{dst}", mode, **fields)
            return
        if src.startswith("relay") and dst.startswith("etcd"):
            self._proxy_set(f"{src}->{dst}", mode, **fields)
            return
        if dst.startswith("relay"):
            self._proxy_set(f"{src}->{dst}", mode, **fields)
            return
        if src.startswith("relay") and dst.startswith("relay"):
            self._proxy_set(f"{src}->{dst}", mode, **fields)

    def _clear_role(self, name: str) -> None:
        """Drop every proxy policy that names ``name`` by setting it back to pass."""
        try:
            listing = self._proxy({"op": "list"})
        except OSError:
            return
        for link in list(listing.get("policies", {})):
            left, _, right = link.partition("->")
            if name in (left, right) or right == name or left == "*":
                if name in (left, right) or (left == "*" and right == name):
                    self._proxy_set(link, "pass")

    def _proxy_set(self, link: str, mode: str, **fields) -> None:
        self._proxy({
            "op": "set", "link": link, "mode": mode,
            "delay_ms": fields.get("delay_ms", 0),
            "jitter_ms": fields.get("jitter_ms", 0),
            "loss_pct": fields.get("loss_pct", 0),
        })

    def _proxy(self, payload: dict) -> dict:
        if not self.control_sock:
            raise RuntimeError("fault proxy is not up")
        reply = proxy_call(self.control_sock, payload)
        if not reply.get("ok"):
            raise RuntimeError(f"fault proxy rejected {payload.get('op')}: {reply}")
        return reply

    def _proxy_has(self, name: str) -> bool:
        try:
            listing = self._proxy({"op": "list"})
        except OSError:
            return False
        return name in listing.get("listens", {})

    def _proxy_listen_url(self, name: str) -> str:
        listing = self._proxy({"op": "list"})
        host, port = listing["listens"][name]["listen"]
        return f"http://{host}:{port}"

    def _push_pids(self) -> None:
        if not self.control_sock or not os.path.exists(self.control_sock):
            return
        pids = {role.name: role.pid for role in self.roles.values() if role.pid and role.kind != "proxy"}
        with contextlib.suppress(OSError, RuntimeError):
            self._proxy({"op": "set_pids", "pids": pids})

    def _signal_role(self, name: str, sig: int, op: str, *, wait: bool = True) -> None:
        role = self._role(name)
        pid = role.pid
        if not pid or not self._pid_alive(pid):
            self.events.append(op, name=name, result="absent", pid=pid)
            return
        if not self._signal_pid(pid, sig):
            self.events.append(op, name=name, result="refused", pid=pid, reason="cmdline does not belong to this run")
            return
        if wait and sig in (signal.SIGKILL, signal.SIGTERM):
            deadline = time.time() + (2.0 if sig == signal.SIGKILL else 5.0)
            while time.time() < deadline and self._pid_alive(pid):
                time.sleep(0.05)
            if self._pid_alive(pid) and sig == signal.SIGTERM:
                self._signal_pid(pid, signal.SIGKILL)
        self._push_pids()
        self._save_state()
        self.events.append(op, name=name, result="ok", pid=pid, signal=int(sig))

    def _signal_pid(self, pid: int, sig: int) -> bool:
        if not self._owns(pid):
            return False
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return False
        return True

    def _owns(self, pid: int) -> bool:
        cmd = _cmdline(pid)
        if not cmd:
            return False
        markers = [str(self.out)]
        if self.control_sock:
            markers.append(self.control_sock)
        return any(marker and marker in cmd for marker in markers)

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _owned_pids(self) -> list[int]:
        roots = []
        for role in self.roles.values():
            if role.pid and self._pid_alive(role.pid) and self._owns(role.pid):
                roots.append(role.pid)
        extras = []
        for pid in roots:
            for child in _descendants(pid):
                if self._owns(child) or self._cmdline_child(pid, child):
                    extras.append(child)
        # Children of our processes are ours even if their short cmdline omits the
        # out dir. Only PIDs discovered as descendants of an owned root are included.
        ordered = []
        seen = set()
        for pid in extras + roots:
            if pid not in seen:
                seen.add(pid)
                ordered.append(pid)
        return ordered

    def _cmdline_child(self, parent: int, child: int) -> bool:
        # Descendants of a PID we started are in scope. Still refuse a cmdline that
        # is clearly some other user's long-lived daemon if we can see one.
        cmd = _cmdline(child)
        if not cmd:
            return False
        if "etcd" in cmd or "dyn_soak" in cmd or str(self.out) in cmd:
            return True
        # A python child of our python is still ours (multiprocessing in the sim
        # is not parented here). Require the parent cmdline to be ours, which it is.
        return self._owns(parent) and ("python" in cmd or "etcd" in cmd)

    def _role(self, name: str) -> Role:
        if name not in self.roles:
            raise KeyError(name)
        return self.roles[name]

    def _names(self, kind: str) -> list[str]:
        return [role.name for role in self.roles.values() if role.kind == kind and not role.meta.get("removed")]

    # ---------------------------------------------------------------- state / signals
    def _save_state(self) -> None:
        payload = {
            "kind": "local",
            "out": str(self.out),
            "run_id": self.topology.run_id,
            "control_sock": self.control_sock,
            "bootstrap": self.bootstrap_addr,
            "anchors": self.key_paths.get("anchors.json", ""),
            "keys_dir": str(self.keys_dir),
            "key_paths": self.key_paths,
            "cluster_token": self.cluster_token,
            "etcd_endpoints": [role.meta.get("client_url") for role in self.roles.values()
                               if role.kind == "etcd" and not role.meta.get("removed")],
            "relay_advertise": {role.name: role.meta.get("advertise") for role in self.roles.values() if role.kind == "relay"},
            "pids": {role.name: role.pid for role in self.roles.values() if role.pid},
            "topology": self.topology.to_dict(),
            "roles": {
                role.name: {
                    "kind": role.kind, "argv": role.argv, "env": role.env,
                    "log_path": role.log_path, "status_path": role.status_path,
                    "pid": role.pid, "meta": role.meta,
                } for role in self.roles.values()
            },
            "key_for": self._key_for,
            "snat": SNAT_LIMIT,
        }
        target = self.out / "backend_state.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n")
        temporary.replace(target)

    @classmethod
    def attach(cls, out: str | Path) -> LocalBackend:
        path = Path(out) / "backend_state.json"
        state = json.loads(path.read_text())
        if state.get("kind") != "local":
            raise RuntimeError(f"{path} is not a local backend ({state.get('kind')})")
        backend = cls(Topology.from_dict(state["topology"]), out)
        backend.control_sock = state.get("control_sock", "")
        backend.bootstrap_addr = state.get("bootstrap", "")
        backend.key_paths = dict(state.get("key_paths") or {})
        backend.keys_dir = Path(state.get("keys_dir") or backend.keys_dir)
        backend.cluster_token = state.get("cluster_token") or backend.cluster_token
        backend._key_for = {name: dict(item) for name, item in (state.get("key_for") or {}).items()}
        for name, raw in (state.get("roles") or {}).items():
            role = Role(
                name, raw["kind"], argv=list(raw.get("argv") or []), env=dict(raw.get("env") or {}),
                log_path=raw.get("log_path") or "", status_path=raw.get("status_path") or "",
                meta=dict(raw.get("meta") or {}), pid=raw.get("pid"),
            )
            backend.roles[name] = role
        backend._up = any(role.alive() for role in backend.roles.values())
        backend._stopped = False
        return backend

    def _arm(self) -> None:
        if self._armed:
            return
        self._armed = True

        def handler(signum, _frame):
            self.down()
            raise SystemExit(128 + int(signum))

        for sig in (signal.SIGINT, signal.SIGTERM):
            self._prev_signals[sig] = signal.getsignal(sig)
            signal.signal(sig, handler)
        atexit.register(self._on_exit)

    def _on_exit(self) -> None:
        if not self._detach:
            self.down()

    def _disarm(self) -> None:
        self._detach = True
        with contextlib.suppress(Exception):
            atexit.unregister(self._on_exit)
        for sig, prev in list(self._prev_signals.items()):
            with contextlib.suppress(Exception):
                signal.signal(sig, prev)
        self._prev_signals.clear()
        self._armed = False


def _listen_sockets(pid: int) -> list[dict]:
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN", "-F", "n"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.splitlines():
        if not line.startswith("n"):
            continue
        addr = line[1:]
        host, _, port = addr.rpartition(":")
        try:
            rows.append({"host": host, "port": int(port), "proto": "tcp", "addr": addr})
        except ValueError:
            continue
    return rows
