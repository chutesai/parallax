"""Local pieces of a launch: owned child processes, free ports, the three-voter control store on
loopback, node and control keys on a volume, the returned signatures of the ceremony, the trust directory.

The sealed test environment (``ops.fleet.test_environment``) uses the same names from here.
"""
from __future__ import annotations

import hashlib
import os
import socket
import time
from pathlib import Path

from mesh.identity.keys import NodeIdentity, guard_fixture_key
from mesh.node_supervisor.node_key import open_node_key
from mesh.wire import envelope, ids
from ops.fleet.artifacts.ceremony import accept_signature, load_work_spec, pending_requests, prepare
from ops.fleet.local_etcd import etcd_path
from ops.launch.fine3.addresses import lab_address_class
from ops.launch.fine3.child_process import spawn_logged, stop_process

_FORBIDDEN_ARGV = ("sudo", "ssh", "scp", "sftp", "gcloud", "--token", "--relay", "--corpus")


class TestEnvError(Exception):
    def __init__(self, message: str, *, code: str = "refused", incomplete: bool = False):
        super().__init__(message)
        self.code = code
        self.incomplete = incomplete


class TestEnvReuse(TestEnvError):
    def __init__(self, message: str):
        super().__init__(message, code="reuse", incomplete=False)


class TestEnvIncomplete(TestEnvError):
    def __init__(self, message: str):
        super().__init__(message, code="incomplete", incomplete=True)


class ProcessTable:
    """Exact owned children. close() is idempotent and does not signal other PIDs."""

    def __init__(self, *, track_descendants=False):
        self.records: list[dict] = []
        self.cancelled = False
        self.closes = 0
        self.cleanup_complete = False
        self.tracker = None
        if track_descendants:
            from ops.launch.fine3.owned_processes import OwnedProcesses
            self.tracker = OwnedProcesses()

    def add(self, proc, argv: list[str], role: str) -> None:
        self.records.append({
            "proc": proc,
            "pid": proc.pid,
            "argv0": argv[0],
            "role": role,
            "done": False,
        })
        if self.tracker is not None:
            self.tracker.register(proc)

    def close(self) -> list[int]:
        self.cancelled = True
        self.closes += 1
        self.cleanup_complete = False
        if self.tracker is not None:
            try:
                try:
                    # add() records the original Popen before registering its
                    # birth. A signal can interrupt between those operations.
                    for rec in self.records:
                        if rec['proc'].returncode is None:
                            self.tracker.register(rec['proc'])
                finally:
                    # Even a failed registration must unwind the other roots.
                    with self.tracker._lock:
                        launch_order = {rec['proc']: index for index, rec in enumerate(self.records)}
                        self.tracker._procs = dict(sorted(self.tracker._procs.items(),
                            key=lambda item: launch_order.get(item[1], -1), reverse=True))
                    from mesh.runtime.backbone.dyn_relay.lifecycle import LISTENER_DRAIN_SECONDS
                    # The relay closes its listener before releasing its elections
                    # and reaping pxp2p. Voters must serve that entire sequence.
                    participants = [rec['proc'] for rec in reversed(self.records) if rec['role'].startswith('participant-')]
                    relays = [rec['proc'] for rec in reversed(self.records) if rec['role'].startswith('relay-')]
                    self.tracker.cleanup(drain_groups=((participants, 5.), (relays, LISTENER_DRAIN_SECONDS + 5.)))
            except Exception as exc:
                raise TestEnvIncomplete('production descendant teardown incomplete') from exc
            finally:
                for rec in self.records:
                    rec['done'] = rec['proc'].returncode is not None
            if not all(rec['done'] for rec in self.records):
                raise TestEnvIncomplete('recorded child survived descendant teardown')
            self.cleanup_complete = True
            return [rec['pid'] for rec in self.records if rec['done']]
        stopped = []
        errors = []
        for rec in reversed(self.records):
            if rec["done"]:
                stopped.append(rec["pid"])
                continue
            proc = rec["proc"]
            try:
                if proc.poll() is None and proc.pid == rec["pid"]:
                    stop_process(proc)
                else:
                    proc.wait(timeout=1)
                rec['done'] = proc.returncode is not None
                if not rec['done']:
                    raise TestEnvIncomplete('child survived teardown')
                stopped.append(rec["pid"])
            except Exception as exc:
                errors.append(f"{rec['role']}:{rec['pid']}:{type(exc).__name__}")
        if errors:
            raise TestEnvIncomplete('teardown incomplete: ' + ','.join(errors))
        self.cleanup_complete = True
        return [rec['pid'] for rec in self.records if rec['done']]

    def alive(self) -> list[int]:
        found = []
        for rec in self.records:
            if rec["proc"].poll() is None:
                found.append(rec["pid"])
        return found


def _write_secret(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def _scan_argv(argv: list[str]) -> None:
    for token in argv:
        if token in _FORBIDDEN_ARGV or token.startswith("--token=") or token.startswith("--relay="):
            raise TestEnvError(f"forbidden command token {token}")
        if lab_address_class(token) in {"wildcard", "global"}:
            raise TestEnvError(f"forbidden command token {token}")


def _etcd_binary() -> Path:
    path = etcd_path(os.environ)
    if not path.is_file():
        raise TestEnvIncomplete(f"etcd binary absent: {path}")
    return path


def _require_free(host: str, port: int) -> None:
    sock = socket.socket()
    try:
        sock.bind((host, port))
    except OSError as exc:
        raise TestEnvError(f"port {port} on {host} is already in use", code="port-reuse") from exc
    finally:
        sock.close()


def _allocate(host: str, count: int) -> list[int]:
    socks = []
    ports = []
    try:
        for _ in range(count):
            sock = socket.socket()
            sock.bind((host, 0))
            ports.append(sock.getsockname()[1])
            socks.append(sock)
    finally:
        for sock in socks:
            sock.close()
    if len(set(ports)) != count:
        raise TestEnvError("port allocation collided")
    return ports


def _child_env(run_dir: str, volume: str, blob: str, endpoints: str, listen: str,
               control_key: str | None, *, public_ip: str, pxp2p_port: int, pxp2p_bin: str) -> dict:
    """Relay env for run_backbone. That process owns the sidecar listener."""
    if not public_ip or type(pxp2p_port) is not int or not pxp2p_bin:
        raise TestEnvError("relay discovery endpoint")
    env = {
        "MESH_DYN_ENABLE": "1",
        "MESH_DYN_RUN_DIR": run_dir,
        "MESH_DYN_NODE_VOLUME": volume,
        "MESH_DYN_BLOB_DIR": blob,
        "MESH_DYN_ETCD_ENDPOINTS": endpoints,
        "MESH_BACKBONE_STORE": f"{volume}/backbone.db",
        "MESH_DYN_LISTEN_HOST": listen,
        "MESH_DYN_PUBLIC_IP": public_ip,
        "MESH_DYN_PXP2P_PORT": str(pxp2p_port),
        "MESH_DYN_PXP2P": pxp2p_bin,
        "MESH_DYN_PROVIDER_STRICT": "1",
        "MESH_DYN_WRITE_EVIDENCE": "0",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    if control_key:
        env["MESH_DYN_CONTROL_KEY"] = control_key
    return env


def start_local_etcd(directory: Path, table: ProcessTable, *, deadline_s: float,
                     ready=None, client_ports: list[int] | None = None, reservations=None,
                     auto_compaction_mode: str | None = None,
                     auto_compaction_retention: str | None = None,
                     quota_backend_bytes: int | None = None,
                     snapshot_count: int | None = None,
                     max_wals: int | None = None,
                     max_snapshots: int | None = None,
                     heartbeat_interval_ms: int = 50,
                     election_timeout_ms: int = 500,
                     hosts: list[str] | None = None) -> dict:
    """Start three loopback etcd members. Caller closes ``table``.

    ``hosts`` (test fixture; default None keeps every member on 127.0.0.1): one loopback
    address per member, so that three addresses can stand for three hosts."""
    if table.cancelled:
        raise TestEnvIncomplete("cancelled")
    directory = Path(directory)
    if directory.exists():
        raise TestEnvReuse(f"refusing to reuse existing etcd directory: {directory}")
    binary = _etcd_binary()
    host = "127.0.0.1"
    if hosts is not None and (len(hosts) != 3 or any(not str(h).startswith("127.") for h in hosts)):
        raise TestEnvError("etcd hosts must be three loopback addresses")
    member_host = [host] * 3 if hosts is None else [str(h) for h in hosts]
    if client_ports is None:
        client_ports = _allocate(host, 3)
    elif len(client_ports) != 3 or len(set(client_ports)) != 3:
        raise TestEnvError("etcd client ports")
    for port in client_ports:
        if reservations is None or port not in reservations.sockets:
            _require_free(host, port)
    allocate = reservations.allocate if reservations is not None else lambda n: _allocate(host, n)
    peer_ports = allocate(3)
    metric_ports = allocate(3)
    directory.mkdir()
    token = "testenv-" + hashlib.sha256(os.urandom(16)).hexdigest()[:16]
    initial = ",".join(f"n{i}=http://{member_host[i]}:{peer_ports[i]}" for i in range(3))
    nodes = []
    try:
        for index in range(3):
            if table.cancelled:
                raise TestEnvIncomplete("cancelled")
            client = f"http://{member_host[index]}:{client_ports[index]}"
            peer = f"http://{member_host[index]}:{peer_ports[index]}"
            metrics = f"http://{host}:{metric_ports[index]}"
            data = directory / f"n{index}"
            log = directory / f"n{index}.log"
            argv = [
                str(binary),
                "--name", f"n{index}",
                "--data-dir", str(data),
                "--listen-client-urls", client,
                "--advertise-client-urls", client,
                "--listen-peer-urls", peer,
                "--initial-advertise-peer-urls", peer,
                "--initial-cluster", initial,
                "--initial-cluster-token", token,
                "--initial-cluster-state", "new",
                "--listen-metrics-urls", metrics,
                "--log-level", "error",
                "--heartbeat-interval", str(int(heartbeat_interval_ms)),
                "--election-timeout", str(int(election_timeout_ms)),
            ]
            if auto_compaction_mode:
                argv.extend(["--auto-compaction-mode", str(auto_compaction_mode)])
            if auto_compaction_retention:
                argv.extend(["--auto-compaction-retention", str(auto_compaction_retention)])
            if quota_backend_bytes is not None and int(quota_backend_bytes) > 0:
                argv.extend(["--quota-backend-bytes", str(int(quota_backend_bytes))])
            if snapshot_count is not None and int(snapshot_count) > 0:
                argv.extend(["--snapshot-count", str(int(snapshot_count))])
            if max_wals is not None and int(max_wals) > 0:
                argv.extend(["--max-wals", str(int(max_wals))])
            if max_snapshots is not None and int(max_snapshots) > 0:
                argv.extend(["--max-snapshots", str(int(max_snapshots))])
            _scan_argv(argv)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "TMPDIR": os.environ.get("TMPDIR", str(directory)),
                "HOME": os.environ.get("HOME", str(directory)),
            }
            for _go_var in ("GOMEMLIMIT", "GOGC"):
                if os.environ.get(_go_var):
                    env[_go_var] = os.environ[_go_var]
            if reservations is not None:
                reservations.release(client_ports[index], peer_ports[index], metric_ports[index])
            proc = spawn_logged(argv, log=log, cwd=directory, env=env,
                                on_spawn=lambda child: table.add(child, argv, "etcd"))
            nodes.append({"index": index, "client": client, "peer": peer, "metrics": metrics,
                          "data": str(data), "pid": proc.pid, "argv": argv})
        from mesh.control.client import EtcdControlStore

        deadline = time.monotonic() + float(deadline_s)
        last = "not ready"
        endpoints = [node["client"] for node in nodes]
        while True:
            if table.cancelled:
                raise TestEnvIncomplete("cancelled")
            if any(rec["proc"].poll() is not None for rec in table.records):
                raise TestEnvIncomplete("etcd exited before readiness")
            try:
                if ready is not None:
                    done = bool(ready(endpoints))
                    revision, cluster_id = 0, None
                else:
                    store = EtcdControlStore(endpoints, timeout=0.5)
                    revision = store.revision()
                    cluster_id = store.cluster_id
                    done = revision >= 1 and isinstance(cluster_id, int) and cluster_id > 0
                if done and ready is None:
                    return {
                        "endpoints": endpoints,
                        "nodes": nodes,
                        "revision": revision,
                        "cluster_id_hex": format(cluster_id, "x"),
                        "token": token,
                        "running": True,
                    }
                if done:
                    return {"endpoints": endpoints, "nodes": nodes, "revision": None,
                            "cluster_id_hex": None, "token": token, "running": True}
            except TestEnvIncomplete:
                raise
            except Exception as exc:
                last = str(exc)
            if time.monotonic() >= deadline:
                raise TestEnvIncomplete(f"etcd readiness timed out ({last})")
            time.sleep(0.05)
    except BaseException:
        table.close()
        raise


def _fresh_ids() -> dict[str, str]:
    return {name: os.urandom(16).hex() for name in ("run_genesis_id", "run_id", "lineage_id", "cluster_id")}


def _privileged_keys(out: Path) -> dict[str, bytes]:
    key_dir = out / "keys"
    seeds = {}
    for label in ("root", "operator", "control-service"):
        seed = os.urandom(32)
        pub = envelope.pubkey_of_seed(seed)
        guard_fixture_key(pub, label)
        _write_secret(key_dir / f"{label}.seed", seed)
        (key_dir / f"{label}.pub").write_bytes(pub)
        seeds[label] = seed
    return seeds


def _provision_identity(volume: Path, *, label: str, key_dir: Path) -> bytes:
    """Create the production volume identity before any certificate is signed."""
    if volume.exists() or volume.is_symlink():
        raise TestEnvReuse(f"refusing to reuse existing identity volume: {volume}")
    identity = NodeIdentity.start(volume)
    public = bytes(identity.node_pubkey)
    if envelope.pubkey_of_seed(identity.seed) != public or len(public) != 32:
        raise TestEnvError("provisioned identity does not match its node key")
    guard_fixture_key(public, "node")
    _write_secret(key_dir / f"{label}.seed", identity.seed)
    (key_dir / f"{label}.pub").write_bytes(public)
    opened = open_node_key(volume)
    if opened.public_key != public or opened.peer_id != identity.peer_id:
        raise TestEnvError("volume node.key does not match the provisioned identity")
    return bytes(identity.seed)


def _install_control_key(volume: Path, seed: bytes) -> None:
    path = volume / "control.key"
    if path.exists() or path.is_symlink():
        raise TestEnvReuse(f"refusing to reuse existing control key: {path}")
    if len(seed) != 32:
        raise TestEnvError("control key")
    _write_secret(path, seed)


def _sign_returned(work: Path, seeds: dict[str, bytes]) -> None:
    """Validate envelopes returned for this scratch's ephemeral keys."""
    spec = load_work_spec(work)
    node_seeds = {}
    for key_name, seed in seeds.items():
        if key_name.startswith("node-"):
            pub = envelope.pubkey_of_seed(seed)
            node_seeds[ids.peer_id(pub).hex()] = seed
    for _ in range(8):
        pending = pending_requests(work)
        if not pending:
            prepare(spec, work)
            pending = pending_requests(work)
        if not pending:
            return
        for req in pending:
            role = req["signer_role"]
            signer = bytes(req["signer_pubkey"])
            try:
                if role == "node":
                    seed = node_seeds[ids.peer_id(signer).hex()]
                elif role in seeds:
                    seed = seeds[role]
                else:
                    raise TestEnvError(f"unexpected signer role {role}")
            except KeyError as exc:
                raise TestEnvError("returned signer does not match the prepared request") from exc
            if envelope.pubkey_of_seed(seed) != signer:
                raise TestEnvError("returned signer does not match the prepared request")
            accept_signature(work, req["id"], envelope.sign(req["record"], req["body"], seed))
        prepare(spec, work)
    if pending_requests(work):
        raise TestEnvIncomplete("unsigned ceremony requests remain")


def _install_trust(out: Path, run: Path, root_seed: bytes) -> Path:
    trust = out / "trust"
    if trust.exists() or trust.is_symlink():
        raise TestEnvReuse(f"refusing to reuse existing trust dir: {trust}")
    root = (run / "root.pub").read_bytes()
    if root != envelope.pubkey_of_seed(root_seed) or len(root) != 32:
        raise TestEnvError("sealed root public key")
    trust.mkdir(mode=0o700)
    os.chmod(trust, 0o700)
    _write_secret(trust / "root.pub", root)
    return trust
