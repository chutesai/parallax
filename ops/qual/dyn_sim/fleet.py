"""Loopback etcd and R0 relay processes for the Stage 1 scale simulator.

Six relays, three of them voters, from the C-RC2-12 initial RelaySet. Every
process is started with ``start_new_session`` and stopped by the exact PID
recorded here, after the command line is checked. Nothing is killed by pattern.
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ops.qual.dyn_soak.local_backend import DEFAULT_ETCD
from ops.qual.dyn_sim.process import (
    PORT_ATTEMPTS, StartupError, spawn_logged, stop_process, wait_ready,
)

REPO = Path(__file__).resolve().parents[3]
_FIXTURES = None
RELAY_COUNT = 6
VOTER_COUNT = 3
ETCD_COUNT = 3
# Same argv as tests/dyn/r0/test_runtime.py's fleet fixture. ``--workers 4``
# is that launch, not a scale knob. run_backbone's dyn concurrency stays the
# runtime default (16) because this process does not export
# MESH_DYN_MAX_CONCURRENCY. Widening either one would hide the AT-31 limit.
RELAY_GRPC_WORKERS = 4
# run_backbone.main uses this when --dyn-max-concurrency and the env var are absent.
DYN_MAX_CONCURRENCY = 16
_KEEP_DOWN = object()


def relay_argv(port: int, addr: str, index: int) -> list[str]:
    """Command for one loopback relay. Identical flags to the R0 fleet fixture."""
    return [
        os.environ.get("MESH_QUAL_PYTHON", sys.executable),
        "-m", "mesh.runtime.backbone.run_backbone",
        "--dyn-enable",
        "--region", f"r{index}",
        "--port", str(port),
        "--self", addr,
        "--workers", str(RELAY_GRPC_WORKERS),
    ]


def load_fixtures():
    """Load the R0 fixture module by path. ``tests`` is not a package."""
    global _FIXTURES
    if _FIXTURES is not None:
        return _FIXTURES
    path = REPO / "tests" / "dyn" / "r0" / "fixtures.py"
    spec = importlib.util.spec_from_file_location("dyn_sim_r0_fixtures", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load relay fixtures from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _FIXTURES = module
    return module


def etcd_binary(explicit: str = "") -> Path:
    path = Path(explicit or os.environ.get("DYN_ETCD_BIN", DEFAULT_ETCD))
    if not path.is_file():
        raise FileNotFoundError(f"etcd binary absent: {path}")
    return path


def free_ports(count: int) -> list[int]:
    socks = []
    for _ in range(count):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        socks.append(sock)
    ports = [sock.getsockname()[1] for sock in socks]
    for sock in socks:
        sock.close()
    return ports


def loopback_host(target: str) -> str:
    host = target.rsplit(":", 1)[0].strip("[]")
    if host != "127.0.0.1":
        raise RuntimeError(f"refusing non-loopback address {target}")
    return target


def _cmdline(pid: int) -> str:
    try:
        return subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _signal_pid(pid: int, marker: str, sig: int) -> None:
    if marker not in _cmdline(pid):
        return
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return


def _wait_proc(proc: subprocess.Popen, timeout: float) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def port_accepts(port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def wait_port(port: int, timeout: float, *, open_state: bool) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_accepts(port) == open_state:
            return True
        time.sleep(0.1)
    return port_accepts(port) == open_state


def listener_notice(relay) -> dict | None:
    """Relay-owned notice, bound to the current PID and diagnostic generation.

    [DECISION] This local discovery adapter never creates listener readiness.
    Startup has no diagnostics until the self-probe succeeds; a starting notice
    is therefore unavailable, and cannot publish healthy RelayHealth.
    """
    try:
        notice = json.loads((relay.volume / 'control-state' / 'listener.json').read_text())
        if notice['pid'] != relay.pid or not notice['process_generation']:
            return None
        if notice['phase'] == 'starting':
            return notice if notice.get('self_probe_unix_ns') is None else None
        diagnostic = json.loads((relay.volume / 'control-state' / 'diagnostics.json').read_text())
        if diagnostic['pid'] != relay.pid:
            return None
        if notice['process_generation'] != diagnostic['process_generation']:
            return None
        if notice['phase'] not in ('starting', 'down', 'back'):
            return None
        if notice['phase'] == 'back':
            probe = notice.get('self_probe_unix_ns')
            if not isinstance(probe, int) or not 0 < probe <= notice['published_unix_ns']:
                return None
        return notice
    except (OSError, ValueError, KeyError, TypeError):
        return None


@dataclass
class EtcdNode:
    name: str
    client_url: str
    peer_url: str
    metrics_url: str
    proc: subprocess.Popen
    log: object
    data_dir: Path


@dataclass
class RelayProc:
    index: int
    voter: bool
    peer_id: bytes
    addr: str
    port: int
    volume: Path
    seed: bytes = field(repr=False)
    discovery_port: int = 0
    capacity_slots: int = 500
    capacity_bps: int = 1_000_000
    proc: subprocess.Popen | None = None
    log: object = None

    @property
    def pid(self) -> int | None:
        return None if self.proc is None else self.proc.pid


class RealFleet:
    """Three-member etcd plus six R0 relays on 127.0.0.1."""

    def __init__(self, out: Path, *, etcd_bin: str = ""):
        self.out = Path(out)
        self.etcd_bin = etcd_binary(etcd_bin)
        self.token = f"s1-{os.getpid()}-{time.time_ns()}"
        self.run_dir = self.out / "run"
        self.blob_dir = self.out / "blobs"
        self.health_dir = self.out / "health"
        self.etcd: list[EtcdNode] = []
        self.relays: list[RelayProc] = []
        self._health_seq: dict[bytes, int] = {}
        self._health_lock = threading.Lock()
        self._down_peer: bytes | None = None
        self._store = None
        self.fixtures = None
        self.run_id = ""
        self.binding: dict = {}
        self._listener_seen: dict = {}

    def observe_listener(self, relay) -> dict | None:
        notice = listener_notice(relay)
        if notice is not None:
            key = (notice['pid'], notice['process_generation'], notice['phase'])
            if self._listener_seen.get(relay.index) != key:
                self._listener_seen[relay.index] = key
                with (self.out / 'listener-events.jsonl').open('a') as handle:
                    handle.write(json.dumps(dict(notice, observed_unix=time.time(),
                        index=relay.index, addr=relay.addr, peer_id_hex=relay.peer_id.hex())) + '\n')
        return notice

    def pids(self) -> dict:
        return {
            "token": self.token,
            "etcd": [node.proc.pid for node in self.etcd],
            "relays": [
                {"index": relay.index, "pid": relay.pid, "port": relay.port, "voter": relay.voter}
                for relay in self.relays
            ],
        }

    def write_pids(self) -> None:
        (self.out / "real-pids.json").write_text(json.dumps(self.pids()) + "\n")

    def start(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self.health_dir.mkdir(parents=True, exist_ok=True)
        self._start_etcd()
        self._write_artifacts()
        self._start_relays()
        self._wait_ready()
        self.write_pids()

    def _start_etcd(self) -> None:
        for attempt in range(PORT_ATTEMPTS):
            try:
                self._start_etcd_attempt(attempt)
                return
            except BaseException as exc:
                for node in self.etcd:
                    stop_process(node.proc)
                    node.log.close()
                self.etcd.clear()
                self.write_pids()
                if not isinstance(exc, StartupError) or not exc.port_conflict or attempt + 1 == PORT_ATTEMPTS:
                    raise
                time.sleep(0.1 * (attempt + 1))

    def _start_etcd_attempt(self, attempt: int) -> None:
        ports = free_ports(ETCD_COUNT * 3)
        clients, peers, metrics = ports[:ETCD_COUNT], ports[ETCD_COUNT:ETCD_COUNT * 2], ports[ETCD_COUNT * 2:]
        initial = ",".join(f"n{i}=http://127.0.0.1:{peers[i]}" for i in range(ETCD_COUNT))
        for index in range(ETCD_COUNT):
            client_url = f"http://127.0.0.1:{clients[index]}"
            peer_url = f"http://127.0.0.1:{peers[index]}"
            metrics_url = f"http://127.0.0.1:{metrics[index]}"
            data = self.out / f"etcd-{self.token}-attempt{attempt}-n{index}"
            suffix = f"-retry{attempt}" if attempt else ""
            log = open(self.out / f"etcd-n{index}{suffix}.log", "ab")
            cmd = [
                str(self.etcd_bin),
                "--name", f"n{index}",
                "--data-dir", str(data),
                "--listen-client-urls", client_url,
                "--advertise-client-urls", client_url,
                "--listen-peer-urls", peer_url,
                "--initial-advertise-peer-urls", peer_url,
                "--initial-cluster", initial,
                "--initial-cluster-token", self.token,
                "--initial-cluster-state", "new",
                "--listen-metrics-urls", metrics_url,
                "--log-level", "error",
                "--heartbeat-interval", "50",
                "--election-timeout", "500",
            ]
            try:
                proc = spawn_logged(cmd, log=log)
            except BaseException:
                log.close()
                raise
            self.etcd.append(EtcdNode(f"n{index}", client_url, peer_url, metrics_url, proc, log, data))
            self.write_pids()
        self._wait_etcd()

    def _wait_etcd(self) -> None:
        from mesh.control.client import EtcdControlStore

        wait_ready(
            lambda: all(
                EtcdControlStore([node.client_url], timeout=0.5).revision() >= 1
                for node in self.etcd
            ),
            lambda: [node.proc for node in self.etcd], timeout=20,
        )
        self._store = EtcdControlStore(self.endpoints, timeout=2.0)
        self._store.revision()

    @property
    def endpoints(self) -> list[str]:
        return [node.client_url for node in self.etcd if node.proc.poll() is None]

    def _write_artifacts(self) -> None:
        import hashlib

        from mesh.control import schema as S
        from mesh.identity import certificates as C
        from mesh.identity.keys import NodeIdentity
        from mesh.wire import cbor, envelope, ids

        fixtures = load_fixtures()
        self.fixtures = fixtures
        self.run_id = fixtures.RUN_ID
        now = time.time_ns() // 1_000_000
        ro_env = fixtures.run_object_env()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        all_ports = free_ports(RELAY_COUNT * 2)
        ports, discovery_ports = all_ports[:RELAY_COUNT], all_ports[RELAY_COUNT:]
        nodes = [NodeIdentity.start(self.out / f"relay-{index}") for index in range(RELAY_COUNT)]
        operator_seed = hashlib.sha256(b"r0-test-operator").digest()
        operator_pub = envelope.pubkey_of_seed(operator_seed)
        operator = C.OperatorCert(
            2, "test", operator_pub, tuple(cbor.sorted_set(["issue-role"])), now - 1000, now + 86400000,
        ).sign(fixtures.ROOT_SEED)
        control_cert = C.ControlServiceCert(
            1, fixtures.LINEAGE_ID, fixtures.CONTROL_PUB,
            tuple(cbor.sorted_set(["sign-head", "issue-token", "issue-join-cert"])),
            now - 1000, now + 86400000,
        ).sign(fixtures.ROOT_SEED)
        package = fixtures.run_object_body()["packages"][0]["digest"]
        rows = []
        for index, node in enumerate(nodes):

            def cert(role, serial, node=node):
                return C.RoleCert(
                    serial, "test", node.node_pubkey, node.peer_id, role, fixtures.RUN_ID,
                    now - 1000, now + 86400000,
                ).sign(operator_seed)

            endpoint = self.etcd[index % ETCD_COUNT]
            port_text = endpoint.client_url.rsplit(":", 1)[1]
            rows.append({
                "peer_id": node.peer_id,
                "node_pubkey": node.node_pubkey,
                "operator_cert": operator,
                "relay_cert": cert("relay", index * 3 + 1),
                "control_member_cert": cert("control-member", index * 3 + 2),
                "head_signer_certs": [cert("head-signer", index * 3 + 3)],
                "peer_urls": [endpoint.peer_url],
                "client_urls": [endpoint.client_url],
                "etcd_endpoints": [{
                    "family": "public",
                    "service": "etcd",
                    "transport": "tcp",
                    "multiaddr": f"/ip4/127.0.0.1/tcp/{port_text}".encode(),
                }],
            })
        for index, node in enumerate(nodes):
            peer = {
                "v": 1,
                "peer_id": node.peer_id,
                "node_pubkey": node.node_pubkey,
                "seq": 1,
                "expiry_unix_ms": now + 600_000,
                "time_unix_ms": now,
                "roles": ["relay"],
                "role_cert_cids": [ids.cid(rows[index]["relay_cert"])],
                "multiaddrs": [bytes([4, 127, 0, 0, 1, 6]) + port.to_bytes(2, "big")
                               for port in (ports[index], discovery_ports[index])],
                "protocol_version": 1,
                "package_digest": package,
                "run_ids": [fixtures.RUN_ID],
                "region": "test",
                "capacity_class": "cpu",
                "load_ppm": 0,
            }
            rows[index]["public_endpoints"] = [
                dict(family="public", service=service, transport="tcp", multiaddr=addr)
                for service, addr in zip(("bulk", "discovery"), peer["multiaddrs"])
            ]
            rows[index]["peer_record"] = envelope.sign("peer-record", peer, node.seed)
            key = node.volume / "control.key"
            key.write_bytes(fixtures.CONTROL_SEED)
            key.chmod(0o600)
        store = self._store
        genesis = dict(
            fixtures.CLUSTER_GENESIS_BODY,
            initial_voters=cbor.sorted_set([node.peer_id for node in nodes[:VOTER_COUNT]]),
            etcd_cluster_id=format(store.cluster_id, "x"),
            control_service_cert_cid=ids.cid(control_cert),
        )
        files = {
            "root.pub": fixtures.ROOT_PUB,
            "run-object.cbor": ro_env,
            "cluster-genesis.cbor": envelope.sign(
                "cluster-genesis", S.CLUSTER_GENESIS.encode(genesis), fixtures.ROOT_SEED,
            ),
            "control-service-cert.cbor": control_cert,
            "route-spec.cbor": cbor.encode(fixtures.route_spec()),
            "voters.cbor": cbor.encode(cbor.sorted_iarray(rows[:VOTER_COUNT], ("peer_id",))),
            "relays.cbor": cbor.encode(cbor.sorted_iarray(rows, ("peer_id",))),
            "initial-relay-set.cbor": fixtures.initial_relay_set(rows),
        }
        for name, data in files.items():
            (self.run_dir / name).write_bytes(data)
        self.binding = {
            "run_genesis_id": fixtures.RUN_GENESIS_ID,
            "run_id": fixtures.RUN_ID,
            "lineage_id": fixtures.LINEAGE_ID,
        }
        for index, node in enumerate(nodes):
            self.relays.append(RelayProc(
                index=index,
                voter=index < VOTER_COUNT,
                peer_id=node.peer_id,
                addr=f"127.0.0.1:{ports[index]}",
                port=ports[index],
                discovery_port=discovery_ports[index],
                volume=node.volume,
                seed=node.seed,
            ))

    def _relay_env(self, relay: RelayProc) -> dict:
        from tests.dyn.fin_relay.support import pxp2p_bin
        binary = pxp2p_bin().resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError("real pxp2p executable required for simulator relay")
        if not 1 <= relay.discovery_port <= 65535 or relay.discovery_port == relay.port:
            raise ValueError("distinct certified discovery port required")
        env = dict(os.environ)
        prior = env.get("PYTHONPATH")
        env.update({
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(REPO) if not prior else str(REPO) + os.pathsep + prior,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "MESH_DYN_ENABLE": "1",
            "MESH_DYN_PUBLIC_IP": "127.0.0.1",
            "MESH_DYN_PXP2P_PORT": str(relay.discovery_port),
            "MESH_DYN_PXP2P": str(binary),
            "MESH_DYN_RUN_DIR": str(self.run_dir),
            "MESH_DYN_ETCD_ENDPOINTS": ",".join(self.endpoints),
            "MESH_DYN_NODE_VOLUME": str(relay.volume),
            "MESH_DYN_BLOB_DIR": str(self.blob_dir),
            # E r2 (F-1): the relay fails closed without a BackboneStore; one per relay volume.
            "MESH_BACKBONE_STORE": str(relay.volume / "backbone.db"),
        })
        # [DECISION] Drop an inherited MESH_DYN_MAX_CONCURRENCY. The runtime
        # default is 16; a simulator parent must not widen the handler cap.
        env.pop("MESH_DYN_MAX_CONCURRENCY", None)
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
            env.pop(key, None)
        if relay.voter:
            env["MESH_DYN_CONTROL_KEY"] = str(relay.volume / "control.key")
        else:
            env.pop("MESH_DYN_CONTROL_KEY", None)
        return env

    def _spawn_relay(self, relay: RelayProc, log_name: str) -> None:
        if relay.log is not None:
            relay.log.close()
            relay.log = None
        log = open(self.out / log_name, "ab")
        cmd = relay_argv(relay.port, relay.addr, relay.index)
        relay.log = log
        relay.proc = spawn_logged(
            cmd, env=self._relay_env(relay), cwd=str(REPO), log=log,
        )
        self.write_pids()

    def _start_relays(self) -> None:
        for relay in self.relays:
            self._spawn_relay(relay, f"relay-{relay.index}.log")

    def _relay_marker(self, relay: RelayProc) -> str:
        return f"--port {relay.port}"

    def _owns(self, pid: int, marker: str) -> bool:
        cmd = _cmdline(pid)
        if marker == self.token:
            return self.token in cmd and "etcd" in cmd
        return marker in cmd and "mesh.runtime.backbone.run_backbone" in cmd and "127.0.0.1:" in cmd

    def _wait_ready(self) -> None:
        from mesh.control import schema as S
        from mesh.runtime.backbone.dyn_relay.runtime import CIDStore

        sink = CIDStore(self.blob_dir)
        part = S.Partition(self.run_id, "members")
        key = part.key(S.svc_key("members", part))
        wait_ready(
            lambda: sink.pointer() and self._store.get(key)[0] is not None,
            lambda: [relay.proc for relay in self.relays if relay.proc is not None],
            timeout=45, interval=0.2,
        )

    def _failure_text(self, indexes: list[int] | None = None) -> str:
        wanted = set(indexes or [relay.index for relay in self.relays])
        lines = []
        for index in sorted(wanted):
            for name in (f"relay-{index}.log", f"relay-{index}-b.log"):
                path = self.out / name
                if not path.is_file():
                    continue
                for line in path.read_text(errors="replace").splitlines():
                    if any(word in line for word in ("Error", "Traceback", "refused", "exited", "DynError")):
                        if "seed" in line.lower() or "PRIVATE" in line:
                            continue
                        lines.append(f"r{index}: {line[:240]}")
        return " | ".join(lines[-12:]) or "no Error lines in relay logs"

    def publish_health(self, attached: dict[bytes, int], *, down_peer=_KEEP_DOWN) -> int:
        """Sign RelayHealth from measured attachments. Returns how many files were written.

        The health thread and a relay restart both call this. Sequence numbers and
        the down-peer flag are taken under one lock, and each write uses its own
        temporary name: a shared ``.tmp`` is removed by the other writer's replace.
        """
        from ops.qual.dyn_sim.views import sign_relay_health

        now = time.time_ns() // 1_000_000
        written = 0
        with self._health_lock:
            if down_peer is not _KEEP_DOWN:
                self._down_peer = down_peer
            down = self._down_peer
            for relay in self.relays:
                notice = self.observe_listener(relay)
                self._health_seq[relay.peer_id] = self._health_seq.get(relay.peer_id, 0) + 1
                count = 0 if relay.peer_id == down else int(attached.get(relay.peer_id, 0))
                if relay.peer_id == down or notice is None or notice['phase'] != 'back':
                    count = relay.capacity_slots
                raw = sign_relay_health(
                    seed=relay.seed,
                    peer_id=relay.peer_id,
                    run_genesis_id=self.binding["run_genesis_id"],
                    run_id=self.binding["run_id"],
                    lineage_id=self.binding["lineage_id"],
                    seq=self._health_seq[relay.peer_id],
                    time_unix_ms=now,
                    attached=count,
                    capacity_slots=relay.capacity_slots,
                    capacity_bps=relay.capacity_bps,
                )
                target = self.health_dir / f"{relay.peer_id.hex()}.cbor"
                temporary = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
                temporary.write_bytes(raw)
                os.replace(temporary, target)
                written += 1
        return written

    def members_leader(self) -> bytes | None:
        """Peer id of the current members leader, or None if the key is unreadable."""
        from mesh.control import schema as S

        if self._store is None or not self.run_id:
            return None
        part = S.Partition(self.run_id, "members")
        try:
            row, _revision = self._store.get(part.key(S.svc_key("members", part)))
        except Exception:
            return None
        if row is None:
            return None
        try:
            record = S.LEADER_RECORD.decode(row.value)
        except Exception:
            return None
        peer = record.get("principal_peer_id")
        return peer if isinstance(peer, bytes) else None

    def relay_by_addr(self, addr: str) -> RelayProc | None:
        for relay in self.relays:
            if relay.addr == addr:
                return relay
        return None

    def kill_relay(self, index: int) -> int:
        relay = self.relays[index]
        proc = relay.proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError(f"relay {index} is not running")
        pid = proc.pid
        marker = self._relay_marker(relay)
        if not self._owns(pid, marker):
            raise RuntimeError(f"relay {index} pid {pid} command line does not match")
        _signal_pid(pid, marker, 15)
        _wait_proc(proc, 8)
        if proc.poll() is None:
            _signal_pid(pid, marker, 9)
            _wait_proc(proc, 5)
        if proc.poll() is None:
            raise RuntimeError(f"relay {index} pid {pid} still alive after SIGKILL")
        if not wait_port(relay.port, 10, open_state=False):
            raise RuntimeError(f"relay {index} port {relay.port} still accepts after stop")
        self.write_pids()
        return pid

    def restart_relay(self, index: int) -> int:
        relay = self.relays[index]
        self._spawn_relay(relay, f"relay-{index}-b.log")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            notice = self.observe_listener(relay)
            if notice is not None and notice['phase'] == 'back':
                break
            time.sleep(.02)
        else:
            raise RuntimeError(f"relay {index} did not publish probed readiness: " + self._failure_text([index]))
        if relay.proc is None or relay.proc.poll() is not None:
            raise RuntimeError(f"relay {index} exited after restart: " + self._failure_text([index]))
        self.write_pids()
        return relay.proc.pid

    def scrape(self) -> list[str | None]:
        texts = []
        for node in self.etcd:
            if node.proc.poll() is not None:
                texts.append(None)
                continue
            try:
                with urllib.request.urlopen(node.metrics_url + "/metrics", timeout=2) as reply:
                    texts.append(reply.read().decode())
            except (OSError, ValueError):
                texts.append(None)
        return texts

    def lease_count(self) -> int | None:
        counts = []
        for node in self.etcd:
            if node.proc.poll() is not None:
                continue
            request = urllib.request.Request(
                node.client_url + "/v3/lease/leases",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=2) as reply:
                    body = json.loads(reply.read().decode())
            except (OSError, ValueError):
                continue
            counts.append(len(body.get("leases") or []))
        if not counts:
            return None
        return max(counts)

    def value_lengths(self) -> list[int] | None:
        if self._store is None or not self.run_id:
            return None
        try:
            rows, _revision = self._store.range_prefix(f"/{self.run_id}/")
        except Exception:
            return None
        return [len(row.value) for row in rows]

    def revision(self):
        if self._store is None:
            return None
        try:
            return int(self._store.revision())
        except Exception:
            return None

    def stop(self) -> list[int]:
        """Stop relays, then etcd, by exact PID. Returns PIDs still alive."""
        alive = []
        for relay in self.relays:
            proc = relay.proc
            if proc is None or proc.poll() is not None:
                continue
            marker = self._relay_marker(relay)
            if self._owns(proc.pid, marker):
                _signal_pid(proc.pid, marker, 15)
        for relay in self.relays:
            if relay.proc is not None and relay.proc.poll() is None:
                _wait_proc(relay.proc, 8)
        for relay in self.relays:
            proc = relay.proc
            if proc is None or proc.poll() is not None:
                continue
            marker = self._relay_marker(relay)
            if self._owns(proc.pid, marker):
                _signal_pid(proc.pid, marker, 9)
                _wait_proc(proc, 3)
            if proc.poll() is None:
                alive.append(proc.pid)
        for node in self.etcd:
            if node.proc.poll() is None and self._owns(node.proc.pid, self.token):
                _signal_pid(node.proc.pid, self.token, 15)
        for node in self.etcd:
            if node.proc.poll() is None:
                _wait_proc(node.proc, 5)
        for node in self.etcd:
            if node.proc.poll() is None and self._owns(node.proc.pid, self.token):
                _signal_pid(node.proc.pid, self.token, 9)
                _wait_proc(node.proc, 3)
            if node.proc.poll() is None:
                alive.append(node.proc.pid)
        for relay in self.relays:
            if relay.log is not None:
                relay.log.close()
                relay.log = None
        for node in self.etcd:
            node.log.close()
        self.write_pids()
        return alive
