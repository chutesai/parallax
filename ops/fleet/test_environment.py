"""Sealed own-relay test environment.

``sealed_namespace`` plans a closed lab and does not create namespaces, open
SSH, or dispatch. ``local_cpu`` is the loopback seal: production ceremony,
returned ephemeral signatures, streamed corpus tiles, and a real etcd that is
stopped by exact PID before return. cpu and sim are execution profiles on
spark-gb10-128 and m5max-128. They are not a third production class. Loopback
is not a SNAT or scale result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from mesh.discovery.bootstrap import DEFAULT_DEADLINE_MS, pinned, production_recipe
from mesh.identity.keys import NodeIdentity, guard_fixture_key
from mesh.node_supervisor.node_key import open_node_key
from mesh.node_supervisor.seams import parse_bootstrap
from mesh.runtime.capability import TARGET_ARCHITECTURES
from mesh.wire import cbor, envelope, ids
from ops.fleet.artifacts.ceremony import (
    accept_signature,
    assemble,
    load_spec,
    load_work_spec,
    mint_token,
    pending_requests,
    prepare,
    validate_run_dir,
)
from ops.fleet.artifacts.layout import (
    CPU_GEOMETRY,
    CPU_SEQ_LEN,
    CPU_SHAPE_ID,
    PRODUCTION_CLASSES,
    ArtifactError,
)
from ops.fleet.local_etcd import etcd_path
from ops.qual.dyn_netqual.commands import binary_multiaddr, textual_multiaddr
from ops.qual.dyn_netqual.errors import PlanRejection
from ops.qual.dyn_netqual.jsonio import canonical, forbid_pass
from ops.qual.dyn_netqual.topology import validate as validate_lab
from ops.qual.relay_authority import loopback_host
from ops.qual.dyn_sim.process import spawn_logged, stop_process

_PXP2P_TOOL = "/opt/parallax/mesh/pxp2p/target/debug/pxp2p"
_C40_TOPOLOGY = Path(__file__).resolve().parents[2] / "ops/qual/dyn_fin/topologies/c40-isolated.json"
_WILDCARDS = ("::/0", "*")
_FORBIDDEN_ARGV = ("sudo", "ssh", "scp", "sftp", "gcloud", "--token", "--relay", "--corpus")
_UNSEALED = {
    "status": "needs seal",
    "host_cpu": "UNSEALED",
    "host_memory": "UNSEALED",
    "host_disk": "UNSEALED",
    "txn_budget": "UNSEALED",
    "recovery_budget": "UNSEALED",
}
_CLASSES = sorted(PRODUCTION_CLASSES)
# Request only. Join and the accepted RunObject remain the authority.
_V2_CLASS = "spark-gb10-128"
_V2_BACKEND = TARGET_ARCHITECTURES[_V2_CLASS][0]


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
            from ops.qual.dyn_fin.m1 import OwnedProcesses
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


def _sha(data: bytes) -> str:
    return ids.sha256(data).hex()


def _write_json(path: Path, document: dict) -> None:
    path.write_text(canonical(document), encoding="utf-8")


def _write_secret(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def _walk(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def _reject_text(value, *, urls: bool) -> None:
    from ops.qual.relay_authority import lab_address_class

    for text in _walk(value):
        if any(mark in text for mark in _WILDCARDS) or text == "::":
            raise TestEnvError("wildcard bind")
        kind = lab_address_class(text)
        if kind == "wildcard":
            raise TestEnvError("wildcard bind")
        if kind == "global":
            raise TestEnvError("production endpoint")
        if urls and (text.startswith("http://") or text.startswith("https://")):
            raise TestEnvError("production endpoint")


def _scan_argv(argv: list[str]) -> None:
    from ops.qual.relay_authority import lab_address_class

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


class PortReservations:
    """Keep one allocation pool across all local roles until launch handoff.

    Existing production CLIs bind by number and do not accept inherited
    listeners. release is immediately before Popen, not proof of owned bind;
    the remaining FD-handoff gap is explicit in session evidence.
    """
    def __init__(self):
        self.sockets = {}

    def allocate(self, count):
        ports = []
        try:
            for _ in range(count):
                sock = socket.socket()
                try:
                    sock.bind(('127.0.0.1', 0))
                    port = sock.getsockname()[1]
                    self.sockets[port] = sock
                    ports.append(port)
                except BaseException:
                    sock.close()
                    raise
            return ports
        except BaseException:
            self.close()
            raise

    def release(self, *ports):
        for port in ports:
            sock = self.sockets.pop(port, None)
            if sock is not None:
                sock.close()

    def close(self):
        self.release(*list(self.sockets))


def _load_topology(topology):
    if isinstance(topology, (str, Path)):
        path = Path(topology)
        if not path.is_file():
            raise TestEnvIncomplete(f"topology file absent: {path}")
        raw = path.read_bytes()
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TestEnvError("topology is not JSON") from exc
        if isinstance(doc, dict) and doc.get("schema") == "dyn-netqual-topology-v1":
            from ops.qual.dyn_netqual.topology import materialize_topology
            materialize_topology(doc)
        return doc, _sha(raw)
    if isinstance(topology, dict):
        doc = json.loads(json.dumps(topology))
        if doc.get("schema") == "dyn-netqual-topology-v1":
            from ops.qual.dyn_netqual.topology import materialize_topology
            materialize_topology(doc)
        return doc, None
    raise TestEnvError("topology must be a path or object")


def _require_certs(doc: dict) -> None:
    rows = list(doc.get("relays") or []) + list(doc.get("participants") or [])
    if not rows:
        raise TestEnvError("missing cert")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("cert"), str) or not row["cert"].endswith(".cbor"):
            raise TestEnvError("missing cert")
        if row["cert"].startswith("/") or ".." in row["cert"].split("/"):
            raise TestEnvError("missing cert")


def _namespace_ids(doc: dict) -> list[str]:
    rows = doc.get("namespaces")
    if not isinstance(rows, list) or not rows:
        raise TestEnvError("namespace id")
    found = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise TestEnvError("namespace id")
        if row["id"] in found:
            raise TestEnvError("namespace id collision")
        found.append(row["id"])
    return found


def _backend_meta(profile: str | None) -> dict:
    return {
        "execution_profile": profile,
        "production_classes": list(_CLASSES),
        "cpu_is_production_class": False,
        "sim_is_production_class": False,
        "loopback_is_snat": False,
        "loopback_is_scale": False,
        "r5_required": False,
        "third_party_relays": False,
        "owner_trust": "policy-bound",
    }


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


def _digest_hex(value: str | None) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise TestEnvError("package digest")
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[7:]
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise TestEnvError("package digest")
    return text


def _participant_argv(python: str, bootstrap: str, volume: str, status_port: int, pxp2p: str,
                      token_file: str, package_digest: str | None, *,
                      capacity_class: str = _V2_CLASS, backend: str = _V2_BACKEND) -> list[str]:
    argv = [
        python, "-m", "mesh.node_supervisor",
        "--bootstrap", bootstrap,
        "--volume", volume,
        "--ranks", "1",
        "--status-port", str(status_port),
        "--policy-version", "2",
        "--capacity-class", capacity_class,
        "--backend", backend,
        "--image-class", "sim",
        "--cpu",
        "--pxp2p", pxp2p,
        "--token-file", token_file,
    ]
    if package_digest is not None:
        argv.extend(("--package-digest", package_digest))
    _scan_argv(argv)
    return argv


def _participant_env(trust_dir: str, package_digest: str | None, *, backend: str = _V2_BACKEND) -> dict:
    """Scratch trust for the sealed root. The class request stays off this env."""
    env = {
        "PARALLAX_TRUST_DIR": trust_dir,
        "PARALLAX_POLICY_VERSION": "2",
        "PARALLAX_BACKEND": backend,
        "PARALLAX_IMAGE_CLASS": "sim",
    }
    if package_digest is not None:
        env["PARALLAX_PACKAGE_DIGEST"] = package_digest
    if "PARALLAX_JOIN_TOKEN" in env or "PARALLAX_CAPACITY_CLASS" in env:
        raise TestEnvError("participant env")
    return env


def _handoff() -> dict:
    return {
        "consumers": ["netfinish", "scale", "m1", "stage1"],
        "executed_here": False,
        "ssh": False,
        "sudo": False,
        "dispatch": False,
        "namespaces_changed": False,
        "prerequisites": [
            "eligible CPU Linux host supplied by the owner",
            "sealed resource budget (needs seal; not invented here)",
            "signed run directory, CRL, source pin, and package pin",
            "pxp2p binary staged by the host job",
            "production Q movers from services",
        ],
        "loopback_does_not_qualify": ["snat", "autonat", "scale"],
    }


def _reserve_lab_ports(doc: dict) -> dict:
    """Occupy relay, API, etcd, and backbone ports before a dial is authorized.

    A repeated socket is a collision. This does not authorize the relay listen;
    ``validate_lab`` still requires the sealed projection.
    """
    relays = list(doc["relays"])
    voters = relays[:3]
    etcd_client = 2379
    etcd_peer = 2380
    etcd_metrics = 2381
    taken = set()

    def take(ip: str, port: int, label: str) -> None:
        key = (ip, int(port))
        if key in taken or int(port) <= 0:
            raise TestEnvError(f"port collision {label}")
        taken.add(key)

    for row in relays:
        take(row["listen"], row["port"], "relay")
        take(row["listen"], row["api_port"], "relay-api")
    for row in doc["participants"]:
        take(row["inside"], row["status_port"], "status")
        take(row["inside"], row["api_port"], "participant-api")
    for row in voters:
        take(row["listen"], etcd_client, "etcd-client")
        take(row["listen"], etcd_peer, "etcd-peer")
        take(row["listen"], etcd_metrics, "etcd-metrics")
    backbone_ports = {}
    for index, row in enumerate(relays):
        port = 9501 + index
        take(row["listen"], port, "backbone")
        backbone_ports[row["id"]] = port
    return backbone_ports


def _linux_commands(doc: dict, *, package_digest: str | None, authority, run_binding) -> dict:
    from ops.qual.relay_authority import ProjectionRefusal, require_relay_peers

    relays = list(doc["relays"])
    voters = relays[:3]
    etcd_client = 2379
    etcd_peer = 2380
    etcd_metrics = 2381
    backbone_ports = _reserve_lab_ports(doc)
    try:
        require_relay_peers(authority, doc["relays"], run_binding, backbone_ports)
    except ProjectionRefusal as exc:
        raise TestEnvError(f"relay authority {exc.code}") from exc

    candidate = next(row for row in relays if row["id"] == doc["autonat"]["candidate"])
    peer = bytes.fromhex(candidate["peer_id_hex"])
    if len(peer) != 38:
        raise TestEnvError("relay peer id")
    binary = binary_multiaddr(candidate["listen"], candidate["port"], peer)
    if not pinned(binary, peer):
        raise TestEnvError("relay multiaddr is not pinned")
    bootstrap = textual_multiaddr(candidate["listen"], candidate["port"], peer)
    parse_bootstrap(bootstrap)
    recipe = production_recipe(
        source="seal/run/bootstrap-source.cbor",
        cache="seal/cache.json",
        deadline_ms=DEFAULT_DEADLINE_MS,
    )
    if recipe["d8"] is not False or "--bootstrap" in recipe["flags"]:
        raise TestEnvError("bootstrap recipe")

    endpoints = ",".join(f"http://{row['listen']}:{etcd_client}" for row in voters)
    initial = ",".join(
        f"n{index}=http://{row['listen']}:{etcd_peer}" for index, row in enumerate(voters)
    )
    etcd = []
    for index, row in enumerate(voters):
        argv = [
            "etcd",
            "--name", f"n{index}",
            "--data-dir", f"seal/etcd/n{index}",
            "--listen-client-urls", f"http://{row['listen']}:{etcd_client}",
            "--advertise-client-urls", f"http://{row['listen']}:{etcd_client}",
            "--listen-peer-urls", f"http://{row['listen']}:{etcd_peer}",
            "--initial-advertise-peer-urls", f"http://{row['listen']}:{etcd_peer}",
            "--initial-cluster", initial,
            "--initial-cluster-token", doc["id"],
            "--initial-cluster-state", "new",
            "--listen-metrics-urls", f"http://{row['listen']}:{etcd_metrics}",
            "--log-level", "error",
            "--heartbeat-interval", "50",
            "--election-timeout", "500",
        ]
        _scan_argv(argv)
        etcd.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": argv,
            "executed": False,
            "cleanup_id": f"proc:etcd:{row['id']}",
        })

    regions = {row["id"]: f"lab-{row['id']}" for row in relays}
    backbone = []
    relay_pxp = []
    for row in relays:
        self_ep = f"{row['listen']}:{backbone_ports[row['id']]}"
        argv = [
            "python", "-m", "mesh.runtime.backbone.run_backbone",
            "--dyn-enable", "--region", regions[row["id"]],
            "--port", str(backbone_ports[row["id"]]), "--self", self_ep, "--workers", "4",
        ]
        for other in relays:
            if other["id"] == row["id"]:
                continue
            argv.extend((
                "--peer",
                f"{other['listen']}:{backbone_ports[other['id']]}={regions[other['id']]}",
            ))
        _scan_argv(argv)
        backbone.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": argv,
            "env": _child_env(
                "seal/run", f"seal/relays/{row['id']}", "seal/blobs", endpoints,
                row["listen"], f"seal/relays/{row['id']}/control.key",
                public_ip=row["listen"], pxp2p_port=int(row["port"]),
                pxp2p_bin="seal/bin/pxp2p",
            ),
            "executed": False,
            "cleanup_id": f"proc:backbone:{row['id']}",
        })
        native = [
            "seal/bin/pxp2p",
            "--parallax-role", "relay",
            "--volume", f"seal/relays/{row['id']}",
            "--listen", f"/ip4/{row['listen']}/tcp/{row['port']}",
            "--api", "127.0.0.1:0",
            "--ready-file", f"seal/relays/{row['id']}/ready.json",
            *list(recipe["flags"]),
        ]
        if native.count("--bootstrap") or native.count("--bootstrap-source") != 1:
            raise TestEnvError("pxp2p bootstrap flags")
        _scan_argv(native)
        relay_pxp.append({
            "id": row["id"],
            "argv": native,
            "public_listen": f"{row['listen']}:{row['port']}",
            "api_nat_evidence": False,
            "launch_owner": "run_backbone",
            "start_separately": False,
            "executed": False,
            "cleanup_id": f"proc:pxp2p:{row['id']}",
        })

    participants = []
    participant_pxp = []
    for row in doc["participants"]:
        volume = f"seal/participants/{row['id']}"
        argv = _participant_argv(
            "python", bootstrap, volume, int(row["status_port"]), "seal/bin/pxp2p",
            f"{volume}/join.token", package_digest,
        )
        participants.append({
            "id": row["id"],
            "namespace": row["namespace"],
            "argv": argv,
            "env": _participant_env("seal/trust", package_digest),
            "trust_root_source": "seal/run/root.pub",
            "execution_profile": "cpu",
            "policy_version": 2,
            "capacity_class": _V2_CLASS,
            "backend": _V2_BACKEND,
            "capacity_class_on_argv": True,
            "target_request_authority": False,
            "token_on_argv": False,
            "rank_command": "selected-at-boot-by-mounted-backend",
            "executed": False,
            "cleanup_id": f"proc:supervisor:{row['id']}",
        })
        pxp = [
            "seal/bin/pxp2p",
            "--parallax-role", "participant",
            "--volume", f"seal/participants/{row['id']}",
            "--api", f"127.0.0.1:{row['api_port']}",
            "--bootstrap", bootstrap,
        ]
        _scan_argv(pxp)
        participant_pxp.append({
            "id": row["id"], "argv": pxp, "executed": False,
            "listen": False, "api_nat_evidence": False,
            "launch_owner": "mesh.node_supervisor",
            "start_separately": False,
            "cleanup_id": f"proc:pxp2p:{row['id']}",
        })

    corpus = [
        ["python", "-m", "ops.fleet.artifacts", "prepare", "--spec", "seal/spec.json", "--work", "seal/ceremony"],
        ["python", "-m", "ops.fleet.artifacts", "assemble", "--work", "seal/ceremony", "--out", "seal/run"],
    ]
    for argv in corpus:
        _scan_argv(argv)
    return {
        "executed": False,
        "interpreter": "python -m",
        "etcd": etcd,
        "relay": backbone,
        "relay_sidecar": {
            "launch_owner": "run_backbone",
            "start_separately": False,
            "executed": False,
        },
        "pxp2p": relay_pxp,
        "participant": participants,
        "participant_pxp2p": participant_pxp,
        "corpus": corpus,
        "corpus_url": None,
        "direct_authority_writes": False,
        "bootstrap_multiaddr": bootstrap,
        "etcd_endpoints": endpoints,
        "env_must_not_set": ["PARALLAX_JOIN_TOKEN", "PARALLAX_CAPACITY_CLASS"],
        "pxp2p_control_api": "127.0.0.1:0 inside the relay namespace; not NAT evidence",
    }


def _linux_seal(doc: dict, file_sha: str | None, *, package_digest: str | None,
                authority=None, run_binding=None) -> dict:
    # Collision is a structural refusal. The verified closure is checked after
    # it, so a relay port that lands on etcd is still reported as a collision.
    _reserve_lab_ports(doc)
    try:
        validate_lab(doc, authority, run_binding=run_binding)
    except PlanRejection as exc:
        raise TestEnvError(str(exc), code=exc.code) from exc
    commands = _linux_commands(doc, package_digest=package_digest, authority=authority, run_binding=run_binding)
    _reject_text(commands, urls=False)
    document = {
        "schema": "dyn-fin-testenv-namespace-v1",
        "audit": "C40",
        "topology_id": doc["id"],
        "topology_sha256": file_sha or _sha(canonical(doc).encode()),
        "executed": False,
        "namespaces_changed": False,
        "ssh": False,
        "sudo": False,
        "dispatch": False,
        "namespaces": list(doc["namespaces"]),
        "ports": {
            "relays": [
                {"id": row["id"], "listen": row["listen"], "port": row["port"],
                 "api_port": row["api_port"], "namespace": row["namespace"]}
                for row in doc["relays"]
            ],
            "participants": [
                {"id": row["id"], "inside": row["inside"], "status_port": row["status_port"],
                 "api_port": row["api_port"], "namespace": row["namespace"]}
                for row in doc["participants"]
            ],
            "distinct": True,
        },
        "run": {"run_id": None, "status": "ABSENT"},
        "bundle": {
            "package": "ABSENT",
            "run_object": "ABSENT",
            "source": "ABSENT",
            "crl": "ABSENT",
            "certs_named": True,
            "cert_files": "ABSENT",
        },
        "bounds": dict(doc["bounds"]),
        "backend": _backend_meta(None),
        "commands": commands,
        "handoff": _handoff(),
        "blockers": [
            "artifact-files-absent",
            "linux-host-absent",
            "live-processes-not-started",
            "resource-budget-needs-seal",
            *([] if package_digest else ["package-digest-absent"]),
        ],
        "t06_pass": False,
        "linux_execution": False,
    }
    forbid_pass(document)
    return document


def _local_plan(doc: dict, file_sha: str | None) -> dict:
    if doc.get("purpose") != "test-only" or doc.get("bind") != "127.0.0.1":
        raise TestEnvError("local topology bind")
    if doc.get("execution_profile") not in ("cpu", "sim"):
        raise TestEnvError("local execution profile")
    if doc.get("cpu_is_production_class") is not False or doc.get("loopback_is_snat") is not False:
        raise TestEnvError("local topology claims a result it cannot own")
    if doc.get("bounds") != _UNSEALED:
        raise TestEnvError("invented resource seal")
    _namespace_ids(doc)
    document = {
        "schema": "dyn-fin-testenv-namespace-v1",
        "audit": "C40",
        "topology_id": doc["id"],
        "topology_sha256": file_sha or _sha(canonical(doc).encode()),
        "executed": False,
        "namespaces_changed": False,
        "ssh": False,
        "dispatch": False,
        "namespaces": list(doc["namespaces"]),
        "ports": {"status": "allocated-at-start", "bind": "127.0.0.1"},
        "run": {"run_id": None, "status": "allocated-at-start"},
        "bundle": {"status": "produced-by-local_cpu"},
        "bounds": dict(_UNSEALED),
        "backend": _backend_meta(doc["execution_profile"]),
        "commands": {
            "executed": False,
            "entrypoint": "python -m ops.fleet.test_environment --local --cpu --out FRESH",
            "corpus_url": None,
            "direct_authority_writes": False,
        },
        "handoff": _handoff(),
        "blockers": ["linux-host-absent", "resource-budget-needs-seal"],
        "t06_pass": False,
        "linux_execution": False,
        "loopback_is_snat": False,
    }
    forbid_pass(document)
    return document


def sealed_namespace(topology, *, package_digest: str | None = None,
                     authority=None, run_binding=None) -> dict:
    """Return the sealed lab plan. Does not spawn, bind, or change a namespace.

    A ``dyn-netqual-topology-v1`` document needs the caller's verified closure.
    The local CPU schema has no relay dial and does not.
    """
    doc, file_sha = _load_topology(topology)
    if not isinstance(doc, dict):
        raise TestEnvError("topology must be an object")
    _reject_text(doc, urls=True)
    schema = doc.get("schema")
    if schema == "dyn-fin-testenv-local-topology-v1":
        return _local_plan(doc, file_sha)
    if schema != "dyn-netqual-topology-v1":
        raise TestEnvError("unknown topology schema")
    _require_certs(doc)
    _namespace_ids(doc)
    return _linux_seal(
        doc, file_sha, package_digest=_digest_hex(package_digest),
        authority=authority, run_binding=run_binding,
    )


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


def _provision_local_identities(out: Path, seeds: dict[str, bytes]) -> None:
    key_dir = out / "keys"
    for index in range(3):
        volume = out / "volumes" / f"relay-{index}"
        seeds[f"node-{index}"] = _provision_identity(volume, label=f"node-{index}", key_dir=key_dir)
        _install_control_key(volume, seeds["control-service"])
    seeds["participant"] = _provision_identity(out / "participant", label="participant", key_dir=key_dir)
    seeds["participant-1"] = _provision_identity(out / "participant-1", label="participant-1", key_dir=key_dir)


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


def _local_spec(out: Path, seeds: dict[str, bytes], etcd: dict, ports: dict, profile: str, now_ms: int,
                *, package: dict | None = None, pxp2p_bin: Path | None = None,
                bootstrap_contributors: bool = False, state_paging_version: int = 2, cpu_steps: int = 3, cpu_hidden: int = 8) -> dict:
    if type(cpu_hidden) is not int or cpu_hidden not in (2, 8) or (cpu_hidden == 2 and not bootstrap_contributors):
        raise TestEnvError('width-2 CPU shape requires an explicit founding-cohort ceremony')
    if type(cpu_steps) is not int or cpu_steps not in (3, 4) or (cpu_steps == 4 and not bootstrap_contributors):
        raise TestEnvError('four CPU steps require an explicit founding-cohort ceremony')
    if type(bootstrap_contributors) is not bool or (bootstrap_contributors and profile not in ('cpu', 'sim')):
        raise TestEnvError('bootstrap contributors require explicit cpu/sim opt-in')
    if type(state_paging_version) is not int or state_paging_version not in (2,3):
        raise TestEnvError('explicit CPU/sim state paging version must be 2 or 3')
    from mesh.control import schema as S
    member = out / "members" / "a.bin"
    member.parent.mkdir()
    tokens = list(range(70000, 70000 + CPU_SEQ_LEN))
    member.write_bytes(struct.pack(f"<{CPU_SEQ_LEN}I", *tokens))
    package_meta = package if package is not None else {
        "v": 1,
        "kind": "testenv-package-metadata",
        "execution_profile": profile,
        "production_classes": list(_CLASSES),
        "cpu_is_production_class": False,
        "native_image": "unbound",
    }
    package_path = out / "package-metadata.json"
    package_path.write_text(canonical(package_meta), encoding="utf-8")
    package_digest = (bytes.fromhex(_digest_hex(package['sha256'])) if package is not None else
                      hashlib.sha256(package_path.read_bytes()).digest())
    source_digest = hashlib.sha256(member.read_bytes()).digest()
    relays = []
    for index in range(3):
        node_pub = envelope.pubkey_of_seed(seeds[f"node-{index}"])
        relays.append({
            "node_pubkey": node_pub.hex(),
            "region": f"r{index}",
            "capacity_class": "spark-gb10-128" if index < 2 else "m5max-128",
            "voter": True,
            "capacity_slots": 1,
            "capacity_bps": 1000,
            "multiaddrs": [f"/ip4/{loopback_host()}/tcp/{ports[service][index]}"
                for service in ('discovery', 'bulk')],
            "public_endpoints": [dict(family='public', service=service, transport='tcp',
                multiaddr=f"/ip4/{loopback_host()}/tcp/{ports[service][index]}")
                for service in ('discovery', 'bulk')],
            "discovery_port": ports["discovery"][index],
            "node_volume": str(out / "volumes" / f"relay-{index}"),
            "package_digest": package_digest.hex(),
            "peer_urls": [etcd["nodes"][index]["peer"]],
            "client_urls": [etcd["nodes"][index]["client"]],
            "etcd_endpoints": [{
                "family": "public",
                "service": "etcd",
                "transport": "tcp",
                "multiaddr": f"/ip4/{loopback_host()}/tcp/{ports['client'][index]}",
            }],
        })
    pxp = str(pxp2p_bin) if pxp2p_bin is not None else (
        _PXP2P_TOOL if Path(_PXP2P_TOOL).is_file() else str(out / "bin" / "pxp2p-absent"))
    ident = _fresh_ids()
    spec = {
        **ident,
        "etcd_cluster_id": etcd["cluster_id_hex"],
        "created_unix_ms": 1,
        "now_ms": now_ms,
        "root_pubkey": envelope.pubkey_of_seed(seeds["root"]).hex(),
        "control_service_pubkey": envelope.pubkey_of_seed(seeds["control-service"]).hex(),
        "operator_pubkey": envelope.pubkey_of_seed(seeds["operator"]).hex(),
        "operator_id": "testenv",
        # Signed local CPU/sim policy, not a public ASN measurement or hardware
        # qualification. The normal operator signing ceremony binds its bytes.
        "admission_source": dict(prefixes=[dict(prefix='127.0.0.1/32', asn='64512'),
            dict(prefix='::1/128', asn='64512')], prefix_bound=2, cache_bound=16,
            rate_per_s=8, burst=8, max_buckets=16, queue_bound=8, capacity=2, service_time_ms=100),
        "allowed_capacity_classes": list(_CLASSES),
        "rank_count": 1,
        "reserve": 1,
        "execution_profile": profile,
        "shape": CPU_SHAPE_ID,
        "state_paging": dict(S.CPU_SHARED_STATE_PAGING if state_paging_version == 2 else S.CPU_BULK_STATE_PAGING),
        "geometry": dict(CPU_GEOMETRY),
        "packages": [{"digest": package_digest.hex(), "valid_from_token": 0}],
        "source_digest": source_digest.hex(),
        "genesis_seed": os.urandom(32).hex(),
        "cert_not_before_unix_ms": now_ms - 1000,
        "cert_not_after_unix_ms": now_ms + 86_400_000,
        "role_not_before_unix_ms": now_ms - 1000,
        "role_not_after_unix_ms": now_ms + 86_400_000,
        "peer_time_unix_ms": now_ms,
        "peer_expiry_unix_ms": now_ms + 600_000,
        "relays": relays,
        "corpus": {
            "seq_len": CPU_SEQ_LEN,
            "tile_tokens": CPU_SEQ_LEN,
            "part_tokens": CPU_SEQ_LEN,
            "members": [{"name": "a", "path": str(member), "n_tokens": CPU_SEQ_LEN}],
        },
        "attachment": {"blob_dir": str(out / "blobs"), "pxp2p_bin": pxp},
    }
    # Actual bounded CPU benchmark, before the offline control signature. The
    # resulting node-signed evidence is explicitly authorized by that signature;
    # it is neither a native hardware report nor productive G work.
    from mesh.participant.backends.cpu import CpuEmbedding
    from ops.fleet.artifacts.v2 import cpu_safe_point_recipe, cpu_three_step_recipe
    author = cpu_safe_point_recipe if cpu_steps == 4 else cpu_three_step_recipe
    if cpu_hidden != 8:
        spec['cpu_qualification_hidden'] = cpu_hidden
    recipe, raw = author(ident, profile, hidden=cpu_hidden)
    subjects = []
    for label in ('participant', 'participant-1'):
        measured = CpuEmbedding.measure_recipe(raw)
        pub = envelope.pubkey_of_seed(seeds[label])
        body = dict(v=2, **S.binding_of(ident), participant_id=ids.participant_id(pub), incarnation=1,
            capacity_class=_V2_CLASS if package is None else package['class_id'],
            package_digest=package_digest, execution_profile=profile,
            shape_cid=recipe['shape_cid'], recipe_cid=ids.cid(raw), input_tokens=measured.input_tokens,
            productive_tokens=measured.actual_tokens, optimizer_steps=measured.step,
            elapsed_ns=measured.elapsed_ns, before_digest=measured.before_digest,
            after_digest=measured.after_digest, hardware_owner_eligible=False,
            not_before_unix_ms=now_ms, expiry_unix_ms=now_ms+600000)
        S.CPU_EXECUTION_MEASUREMENT.validate(body)
        subjects.append(dict(participant_id=ids.participant_id(pub), node_pubkey=pub.hex(),
            measurement=envelope.sign('cpu-execution-measurement', body, seeds[label]).hex(),
            owner_blocks=1, grant_token_cap=8))
    spec['cpu_execution'] = dict(v=2, mode='trusted-local-cpu-v2', work_verifier='bit-exact-cpu-replay-v1', subjects=sorted(subjects,
        key=lambda s: s['participant_id']))
    if cpu_steps == 4:
        spec['cpu_execution']['lifetime_input_tokens'] = recipe['lifetime_input_tokens']
    spec['cpu_ownership'] = dict(v=1, mode='signed-local-cpu-owners-v1',
        initial_holder=ids.participant_id(envelope.pubkey_of_seed(seeds['participant'])), max_blocks_per_subject=1)
    from mesh.runtime.cpu_lifecycle import POLICY as CPU_LIFECYCLE
    spec['cpu_lifecycle'] = dict(CPU_LIFECYCLE)
    if bootstrap_contributors:
        from mesh.identity.bootstrap_contributors import QUALIFICATION_PROFILE
        spec['bootstrap_contributors'] = dict(v=1, **S.binding_of(ident), trust_basis='genesis',
            profiles=[QUALIFICATION_PROFILE], status='active', not_before_unix_ms=now_ms,
            expiry_unix_ms=now_ms+600000,
            subjects=sorted([dict(participant_id=ids.participant_id(envelope.pubkey_of_seed(seeds[label])), incarnation=1)
                for label in ('participant', 'participant-1')],
                key=lambda s: s['participant_id']))
    from mesh.control import production_policy as _PP
    _PP.mark_proof_run(spec)
    return spec


def _file_hash(path: Path) -> str:
    return _sha(path.read_bytes())


def _require_signed_identities(out: Path, seeds: dict[str, bytes]) -> None:
    """Volume keys must be the keys named by the signed relay set and token."""
    from mesh.control import schema as S

    run = out / "run"
    control_pub = envelope.pubkey_of_seed(seeds["control-service"])
    if control_pub != (out / "keys" / "control-service.pub").read_bytes():
        raise TestEnvError("control-service public key")
    root = (run / "root.pub").read_bytes()
    if root != envelope.pubkey_of_seed(seeds["root"]):
        raise TestEnvError("sealed root differs from the ceremony root")
    certificate = envelope.verify(
        "control-service-cert", (run / "control-service-cert.cbor").read_bytes(), root,
    )
    if certificate.body["subject_pubkey"] != control_pub:
        raise TestEnvError("control key does not match the control-service certificate")
    rows = cbor.decode((run / "relays.cbor").read_bytes())
    peers = {bytes(row["peer_id"]) for row in rows}
    initial = S.RELAY_SET.decode(envelope.verify(
        "relay-set", (run / "initial-relay-set.cbor").read_bytes(), control_pub,
    ).body_bytes)
    initial_peers = {bytes(row["peer_id"]) for row in initial["entries"]}
    if peers != initial_peers:
        raise TestEnvError("signed relays differ from the initial RelaySet")
    for index in range(3):
        volume = out / "volumes" / f"relay-{index}"
        material = open_node_key(volume)
        published = (out / "keys" / f"node-{index}.pub").read_bytes()
        if material.public_key != published or material.peer_id not in initial_peers:
            raise TestEnvError("relay volume identity is outside the initial RelaySet")
        stored = (volume / "control.key").read_bytes()
        if stored != seeds["control-service"] or envelope.pubkey_of_seed(stored) != control_pub:
            raise TestEnvError("control key does not match the control-service certificate")
    participant = open_node_key(out / "participant")
    if participant.public_key != (out / "keys" / "participant.pub").read_bytes():
        raise TestEnvError("participant volume identity differs from the token key")


def _sealed_package_digest(run: Path) -> str:
    root = (run / "root.pub").read_bytes()
    certificate = envelope.verify(
        "control-service-cert", (run / "control-service-cert.cbor").read_bytes(), root,
    )
    run_object = envelope.verify(
        "run-object", (run / "run-object.cbor").read_bytes(), certificate.body["subject_pubkey"],
    )
    found = [
        bytes(row["digest"]) for row in run_object.body["packages"]
        if row.get("valid_from_token") == 0
    ]
    if len(found) != 1 or len(found[0]) != 32:
        raise TestEnvError("sealed package digest")
    return found[0].hex()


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


def local_cpu(out: Path, *, authority, run_binding, profile: str = "cpu", deadline_s: float = 20,
              bootstrap_contributors: bool = False, state_paging_version: int = 2, cpu_steps: int = 3,
              pxp2p_bin: Path | None = None) -> dict:
    """Seal a fresh loopback cpu/sim environment and stop etcd before returning.

    ``authority`` authorizes the Linux handoff relays. This function does not
    seal those endpoints itself.
    """
    out = Path(out)
    if profile not in ("cpu", "sim"):
        raise TestEnvError("execution profile must be cpu or sim, never a capacity class")
    if type(deadline_s) is bool or not isinstance(deadline_s, (int, float)) or deadline_s <= 0:
        raise TestEnvError("deadline_s must be positive")
    if out.exists():
        raise TestEnvReuse(f"refusing to reuse existing output: {out}")
    try:
        out.mkdir()
    except FileExistsError as exc:
        raise TestEnvReuse(f"refusing to reuse existing output: {out}") from exc
    table = ProcessTable()
    reservations = PortReservations()
    document = None
    try:
        document = _seal_local(
            out, table, profile=profile, deadline_s=deadline_s, reservations=reservations,
            authority=authority, run_binding=run_binding, bootstrap_contributors=bootstrap_contributors,
            state_paging_version=state_paging_version, cpu_steps=cpu_steps, pxp2p_bin=pxp2p_bin,
        )
        return document
    finally:
        try:
            table.close()
            if document is not None:
                document['etcd']['running'] = False
                document['owned_pids_stopped'] = [rec['pid'] for rec in table.records if rec['done']]
                _write_json(out/'manifest.json', document)
        finally:
            reservations.close()


def _seal_local(out: Path, table: ProcessTable, *, profile: str, deadline_s: float,
                reservations=None, authority=None, run_binding=None,
                package: dict | None = None, pxp2p_bin: Path | None = None,
                bootstrap_contributors: bool = False, state_paging_version: int = 2, cpu_steps: int = 3, cpu_hidden: int = 8) -> dict:
    host = loopback_host()
    allocate = reservations.allocate if reservations is not None else lambda n: _allocate(host, n)
    client_ports = allocate(3)
    discovery = allocate(3)
    backbone = allocate(3)
    status_port = allocate(1)[0]
    etcd = start_local_etcd(out / "etcd", table, deadline_s=deadline_s,
                           client_ports=client_ports, reservations=reservations)
    now_ms = time.time_ns() // 1_000_000
    seeds = _privileged_keys(out)
    _provision_local_identities(out, seeds)
    spec = _local_spec(out, seeds, etcd, {
        "client": client_ports, "discovery": discovery, "bulk": backbone,
    }, profile, now_ms, package=package, pxp2p_bin=pxp2p_bin, bootstrap_contributors=bootstrap_contributors,
        state_paging_version=state_paging_version, cpu_steps=cpu_steps, cpu_hidden=cpu_hidden)
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    work = out / "ceremony"
    try:
        prepare(load_spec(spec_path), work)
        _sign_returned(work, seeds)
        report = assemble(work, out / "run")
        validated = validate_run_dir(out / "run", now_ms=now_ms, seq_len=CPU_SEQ_LEN)
    except ArtifactError as exc:
        if exc.incomplete:
            raise TestEnvIncomplete(str(exc)) from exc
        raise TestEnvError(str(exc)) from exc
    if not validated.get("ok") or validated.get("v2_acceptance") != "verified":
        raise TestEnvIncomplete("run directory did not verify")
    if validated.get("native_package_digest") != "unbound":
        raise TestEnvError("cpu seal must not claim a native package digest")
    if validated.get("recipe_binding") != "fleet-cpu-seal":
        raise TestEnvError("cpu seal is not the fleet CPU seal")
    _require_signed_identities(out, seeds)
    from mesh.runtime.cpu_drain_order import authorize, FILENAME as DRAIN_INTENT
    from mesh.runtime.cpu_lifecycle import POLICY as CPU_WORK_LIFECYCLE
    from mesh.control import schema as S
    # The actual offline operator authorizes exactly this run's donor. The
    # live certified supervisor waits for real E2 and executes original T45.
    run_env=(out/'run/run-object.cbor').read_bytes()
    sealed=S.RUN_OBJECTS.decode(envelope.open_envelope(run_env)['body'])
    if sealed.get('cpu_lifecycle') == CPU_WORK_LIFECYCLE:
        _write_secret(out/'run'/DRAIN_INTENT,authorize(run_env,
            root_seed=seeds['root'],expiry_unix_ms=now_ms+600_000))
    participant_pub = out / "keys" / "participant.pub"
    token_out = out / "participant" / "join.token"
    token_out.parent.mkdir(exist_ok=True)
    capacity_class = _V2_CLASS if package is None else package['class_id']
    backend = _V2_BACKEND if package is None else package['backend']
    minted = mint_token(
        run_dir=out / "run",
        node_pubkey=participant_pub.read_bytes(),
        issuer_seed=(out / "keys" / "control-service.seed").read_bytes(),
        capacity_class=capacity_class,
        token_id=os.urandom(16).hex(),
        not_before_unix_ms=now_ms,
        expiry_unix_ms=now_ms + 60_000,
        out=token_out,
        now_ms=now_ms,
    )
    if minted["node_pubkey_digest"] != ids.sha256(participant_pub.read_bytes()).hex():
        raise TestEnvError("participant token was not bound to the volume identity")
    run = out / "run"
    tile_dir = run / "tiles"
    tiles = {path.name: _file_hash(path) for path in sorted(tile_dir.glob("*.bin"))}
    if not tiles:
        raise TestEnvIncomplete("streamed corpus tile absent")
    for path in tile_dir.glob("*.bin"):
        raw = path.read_bytes()
        if len(raw) != CPU_SEQ_LEN * 4:
            raise TestEnvError("streamed tile is not the sealed token width")
        if raw != (out / "members" / "a.bin").read_bytes():
            raise TestEnvError("streamed tile bytes differ from the member")
    node_pub = open_node_key(out / "volumes" / "relay-0").public_key
    bootstrap = textual_multiaddr(host, discovery[0], ids.peer_id(node_pub))
    parse_bootstrap(bootstrap)
    pxp = spec["attachment"]["pxp2p_bin"]
    package_digest = _sealed_package_digest(run)
    trust_dir = _install_trust(out, run, seeds["root"])
    endpoints = ",".join(etcd["endpoints"])
    relay_argv = []
    for index in range(3):
        argv = [
            sys.executable, "-m", "mesh.runtime.backbone.run_backbone",
            "--dyn-enable", "--region", f"r{index}",
            "--port", str(backbone[index]),
            "--self", f"{host}:{backbone[index]}",
            "--workers", "2",
        ]
        for other in range(3):
            if other == index:
                continue
            argv.extend(("--peer", f"{host}:{backbone[other]}=r{other}"))
        _scan_argv(argv)
        relay_argv.append({
            "id": f"r{index}",
            "argv": argv,
            "env": _child_env(
                str(run), str(out / "volumes" / f"relay-{index}"),
                str(out / "volumes" / f"relay-{index}" / "blobs"),
                endpoints, host, str(out / "volumes" / f"relay-{index}" / "control.key"),
                public_ip=host, pxp2p_port=discovery[index], pxp2p_bin=pxp,
            ),
            "executed": False,
        })
    participant_argv = _participant_argv(
        sys.executable, bootstrap, str(out / "participant"), status_port, pxp,
        str(token_out), package_digest, capacity_class=capacity_class, backend=backend,
    )
    participant_env = _participant_env(str(trust_dir), package_digest, backend=backend)
    pxp_argv = [
        pxp, "--parallax-role", "relay",
        "--volume", str(out / "volumes" / "relay-0"),
        "--listen", f"/ip4/{host}/tcp/{discovery[0]}",
        "--api", "127.0.0.1:0",
        "--ready-file", str(out / "volumes" / "relay-0" / "ready.json"),
        "--bootstrap-source", str(run / "bootstrap-source.cbor"),
        "--bootstrap-cache", str(out / "cache.json"),
        "--bootstrap-deadline-ms", str(DEFAULT_DEADLINE_MS),
    ]
    _scan_argv(pxp_argv)
    if package_digest != _sealed_package_digest(run):
        raise TestEnvError("participant package digest differs from the sealed run")
    corpus_argv = [
        [sys.executable, "-m", "ops.fleet.artifacts", "prepare", "--spec", str(spec_path), "--work", str(work)],
        [sys.executable, "-m", "ops.fleet.artifacts", "assemble", "--work", str(work), "--out", str(run)],
    ]
    document = {
        "schema": "dyn-fin-testenv-local-v1",
        "audit": "C40",
        "verdict": "LOCAL_SEALED",
        "t06_pass": False,
        "linux_execution": False,
        "loopback_is_snat": False,
        "loopback_is_scale": False,
        "execution_profile": profile,
        "cpu_is_production_class": False,
        "sim_is_production_class": False,
        "capacity_classes": list(_CLASSES),
        "run_id": spec["run_id"],
        "run_genesis_id": spec["run_genesis_id"],
        "lineage_id": spec["lineage_id"],
        "namespaces": [{"id": "local", "role": "loopback", "cleanup_id": "ns:local"}],
        "ports": {
            "bind": host,
            "etcd_client": client_ports,
            "discovery": discovery,
            "backbone": backbone,
            "participant_status": status_port,
            "distinct": True,
        },
        "backend": _backend_meta(profile),
        "bounds": dict(_UNSEALED),
        "etcd": {
            "endpoints": etcd["endpoints"],
            "cluster_id_hex": etcd["cluster_id_hex"],
            "revision_at_seal": etcd["revision"],
            "pids": [node["pid"] for node in etcd["nodes"]],
            "running": True,
            "data_dirs_preserved": True,
            "authority_writes": 0,
            "restart_state": "existing",
        },
        "commands": {
            "etcd": [node["argv"] for node in etcd["nodes"]],
            "relay": relay_argv,
            "pxp2p": {
                "argv": pxp_argv,
                "executed": False,
                "api_nat_evidence": False,
                "launch_owner": "run_backbone",
                "start_separately": False,
            },
            "relay_sidecar": {
                "launch_owner": "run_backbone",
                "start_separately": False,
                "executed": False,
            },
            "participant": {
                "argv": participant_argv,
                "env": participant_env,
                "policy_version": 2,
                "capacity_class": capacity_class,
                "backend": backend,
                "target_request_authority": False,
                "token_on_argv": False,
                "rank_command": "selected-at-boot-by-mounted-backend",
                "executed": False,
            },
            "corpus": corpus_argv,
            "corpus_url": None,
            "direct_authority_writes": False,
            "env_must_not_set": ["PARALLAX_JOIN_TOKEN", "PARALLAX_CAPACITY_CLASS"],
        },
        "bundle": {
            "run_dir": str(run),
            "v2_acceptance": validated["v2_acceptance"],
            "recipe_binding": validated["recipe_binding"],
            "native_package_digest": validated["native_package_digest"],
            "head_status": validated.get("head_status"),
            "run_object_sha256": _file_hash(run / "run-object.cbor"),
            "corpus_manifest_sha256": _file_hash(run / "corpus-manifest.cbor"),
            "corpus_member_table_sha256": _file_hash(run / "corpus-member-table.cbor"),
            "crl_sha256": _file_hash(run / "crl.cbor"),
            "bootstrap_source_sha256": _file_hash(run / "bootstrap-source.cbor"),
            "member_sha256": _file_hash(out / "members" / "a.bin"),
            "package_metadata_sha256": _file_hash(out / "package-metadata.json"),
            "package_digest": package_digest,
            "tiles": tiles,
            "token_id": minted["token_id"],
            "token_sha256": minted["sha256"],
            "token_capacity_class": minted["capacity_class"],
            "ceremony_ok": report.get("ok", True),
        },
        "corpus_stream": {
            "producer": "ops.fleet.artifacts.corpus.unsigned_corpus",
            "tile_bytes_match_member": True,
            "live_grant_pull": False,
            "corpus_url": None,
        },
        "pxp2p_bin": pxp,
        "pxp2p_executed": False,
        "relay_processes_executed": False,
        "handoff": _handoff(),
        "blockers": [
            "linux-host-absent",
            "relay-processes-not-started",
            "live-grant-stream-not-started",
            "resource-budget-needs-seal",
        ],
        "owned_pids_stopped": [],
    }
    _reject_text({"urls": []}, urls=False)
    from ops.qual.relay_authority import lab_address_class

    text = canonical(document)
    if lab_address_class(text) in {"wildcard", "global"}:
        raise TestEnvError("local manifest contains a production or wildcard address")
    for label in ("root", "operator", "control-service", "node-0", "node-1", "node-2", "participant"):
        if (out / "keys" / f"{label}.seed").read_bytes().hex() in text:
            raise TestEnvError("secret seed leaked into the manifest")
    if token_out.read_bytes().hex() in text:
        raise TestEnvError("join token leaked into the manifest")
    forbid_pass(document)
    _write_json(out / "manifest.json", document)
    # An isolated local ceremony does not authorize unrelated Linux endpoints.
    # A Linux handoff is optional and requires the caller's independent closure.
    if authority is not None or run_binding is not None:
        linux = sealed_namespace(
            _C40_TOPOLOGY, package_digest=package_digest,
            authority=authority, run_binding=run_binding,
        )
        linux["local_run_id"] = spec["run_id"]
        linux["local_is_snat"] = False
        forbid_pass(linux)
        _write_json(out / "linux-handoff.json", linux)
    return document


def _cert_files_present(topology: Path) -> None:
    doc, _sha_ignored = _load_topology(topology)
    if doc.get("schema") != "dyn-netqual-topology-v1":
        raise TestEnvIncomplete("production session requires a dyn-netqual topology")
    root = Path(topology).parent
    missing = []
    for row in list(doc.get("relays") or []) + list(doc.get("participants") or []):
        cert = root / row["cert"]
        if not cert.is_file():
            missing.append(row["cert"])
    artifacts = doc.get("artifacts") or {}
    for name in ("package", "run_object", "testenv"):
        if artifacts.get(name) == "ABSENT":
            missing.append(name)
    if missing:
        raise TestEnvIncomplete("missing cert or seal: " + ",".join(missing))


def _wait_listener(proc, port, deadline):
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise TestEnvIncomplete('production child exited before readiness')
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with socket.create_connection(('127.0.0.1', port), timeout=min(.1, remaining)):
                return
        except OSError:
            time.sleep(.02)
    raise TestEnvIncomplete('production listener readiness deadline')


def _installed_cpu_package(prefix):
    """Use the package owner's actual installed-byte verifier before any child.

    A source hash or testenv metadata document is not an installed artifact.
    CPU execution can use the sim image without initializing the MLX backend.
    """
    if prefix is None:
        raise TestEnvIncomplete('verified installed CPU/sim package required')
    from ops.build.participant_macos import verify_prefix, PackageError
    prefix = Path(prefix).absolute()
    if any(p.is_symlink() for p in (prefix, *prefix.parents)):
        raise TestEnvError('installed package path contains a symlink')
    try:
        document = verify_prefix(prefix)
    except (OSError, ValueError, PackageError) as exc:
        raise TestEnvError('installed package verification failed') from exc
    name, backend = document.get('class_id'), document.get('backend')
    if (document.get('image_class') != 'sim' or name not in TARGET_ARCHITECTURES
            or backend != TARGET_ARCHITECTURES[name][0]):
        raise TestEnvError('installed package is not a target sim image')
    binary = prefix / 'bin' / 'pxp2p'
    trainer = prefix / 'src/scripts/experiment_local_parallax_c_sweep.py'
    if not binary.is_file() or not os.access(binary, os.X_OK) or not trainer.is_file():
        raise TestEnvIncomplete('installed CPU trainer or native transport absent')
    manifest_digest = hashlib.sha256(cbor.encode(document)).hexdigest()
    if _file_hash(prefix/'package-manifest.cbor') != manifest_digest:
        raise TestEnvError('installed package manifest changed after verification')
    transport = next((row['sha256'] for row in document['files'] if row['path'] == 'bin/pxp2p'), None)
    if transport is None:
        raise TestEnvIncomplete('installed native transport missing from the verified manifest')
    return prefix, dict(kind='installed-package', image_class='sim',
        class_id=name, backend=backend, sha256=manifest_digest, pxp2p_sha256=transport.hex())


def _launch_join_token(out: Path, volume: Path, capacity_class: str, *, session_expiry_ms=None):
    """Issue an unused launch credential; never replace a submitted Join.

    The seal's token can age while real voters/relays start. Keep those exact
    bytes and their expiry. As with the second participant, the certified
    issuer supplies a separate token immediately before the first launch.
    """
    from mesh.identity.keys import _join_state,_locked
    node=open_node_key(volume)  # Reopen the already sealed subject; never provision another key.
    with _locked(volume):
        # Provisioning creates an EMPTY journal. Use its original strict
        # decoder; even a reserved, unsent sequence makes renewal unsafe.
        if (volume/'join.seq').is_symlink() or _join_state(volume,node.peer_id):
            raise TestEnvError('launch token cannot replace a potentially submitted Join')
        now_ms=time.time_ns()//1_000_000
        target=volume/'launch.join.token'
        minted=mint_token(run_dir=out/'run',node_pubkey=node.public_key,
            issuer_seed=(out/'keys/control-service.seed').read_bytes(),capacity_class=capacity_class,
            token_id=os.urandom(16).hex(),not_before_unix_ms=now_ms,
            expiry_unix_ms=now_ms+60_000 if session_expiry_ms is None else session_expiry_ms,
            bound_to_cpu_measurement=session_expiry_ms is not None,out=target,now_ms=now_ms)
    if minted['node_pubkey_digest']!=ids.sha256(node.public_key).hex():
        raise TestEnvError('launch token differs from the sealed participant identity')
    return target,minted


def _installed_runtime_environment(prefix,python):
    source=Path(prefix)/'src'
    return dict(PYTHONPATH=str(source),PARALLAX_SCHEMA_PYTHONPATH=str(source),
        PARALLAX_SCHEMA_PYTHON=str(python),
        PARALLAX_RUNTIME_BINDING=str(Path(prefix)/'runtime-binding.json'))


def _spawn_installed_role(argv,*,prefix,log,env,stdout=None,on_spawn=None):
    """Run code and native math from the already verified package closure."""
    return spawn_logged(argv,log=log,stdout=stdout,cwd=Path(prefix)/'src',on_spawn=on_spawn,
        env=dict(env)|_installed_runtime_environment(prefix,argv[0]))


def _stopped_trainer_command(argv, *, root, prefix, run_dir, peer_source=False, receipt_stdout=False):
    """Wrap only the original CPU supervisor; keep its exact argument tail."""
    if (type(peer_source) is not bool or type(argv) is not list or len(argv) < 3
            or argv[1:3] != ['-m', 'mesh.node_supervisor']):
        raise TestEnvError('stopped-trainer control requires the original supervisor command')
    from ops.qual.dyn_fin.causal_runtime import installed_command
    return installed_command(root=root, prefix=prefix,
        module=('ops.qual.dyn_fin.control_peer_native' if peer_source
            else 'ops.qual.dyn_fin.control_stopped_trainer'),
        args=['--prefix', str(Path(prefix).absolute()), '--run-dir', str(Path(run_dir).absolute()),
              *(['--receipt-stdout'] if receipt_stdout else []), '--', *argv[3:]])


@contextmanager
def production_session(*, sealed_topology: Path, out: Path, deadline_s: int, process_limit: int,
                       authority=None, run_binding=None, installed_package: Path | None = None,
                       diagnostic_trace: bool = False,
                       bootstrap_contributors: bool = False, state_paging_version: int = 2,
                       cpu_steps: int = 3, cpu_hidden: int = 8, stopped_trainer_control_root: Path | None = None,
                       stopped_receipt_stdout=None,
                       measured_session_join: bool = False):
    """Launch the real local CPU commands; Linux applies its own namespace seal.

    Gate alone schedules this heavy lifecycle. A live socket is readiness only;
    consumers must verify signed committed evidence before qualifying a run.
    The sealed recipe still controls training; no unsigned step override is used.
    """
    table = ProcessTable(track_descendants=True)
    reservations = PortReservations()
    manifest = None
    try:
        if type(deadline_s) is not int or deadline_s < 1:
            raise TestEnvError("deadline_s must be a positive int")
        if type(process_limit) is not int or process_limit < 1:
            raise TestEnvError("process_limit must be a positive int")
        if type(diagnostic_trace) is not bool:
            raise TestEnvError("diagnostic_trace must be a boolean")
        if type(bootstrap_contributors) is not bool:
            raise TestEnvError("bootstrap_contributors must be a boolean")
        if type(measured_session_join) is not bool:
            raise TestEnvError("measured_session_join must be a boolean")
        if stopped_receipt_stdout is not None and stopped_trainer_control_root is None:
            raise TestEnvError('stopped receipt requires the installed stopped-trainer control')
        if stopped_trainer_control_root is not None:
            if not isinstance(stopped_trainer_control_root, Path):
                raise TestEnvError('stopped_trainer_control_root must be an explicit source Path')
            stopped_trainer_control_root = stopped_trainer_control_root.absolute()
            controls = [stopped_trainer_control_root/'ops/qual/dyn_fin'/name
                for name in ('control_stopped_trainer.py', 'control_peer_native.py')]
            if (any(p.is_symlink() for p in (stopped_trainer_control_root, *stopped_trainer_control_root.parents))
                    or any(control.is_symlink() or not control.is_file() for control in controls)):
                raise TestEnvError('stopped_trainer_control_root is not a local control source')
        # Participants execute from the verified package source directory.
        # Pin every volume, token, trust and TMP path before changing cwd.
        out = Path(out).absolute()
        if out.exists():
            raise TestEnvReuse(f"refusing to reuse existing output: {out}")
        topology, _ = _load_topology(sealed_topology)
        if topology.get('schema') != 'dyn-fin-testenv-local-topology-v1':
            _cert_files_present(Path(sealed_topology))
            raise TestEnvIncomplete('Linux namespace execution requires owner host and Q movers')
        seal = sealed_namespace(sealed_topology)
        from ops.qual.dyn_drills.support import campaign_deadline
        deadline = campaign_deadline(deadline_s)
        # Convert the original monotonic session allocation once, before the
        # ceremony. Voter startup and both launches spend this same horizon.
        session_expiry_ms = (time.time_ns()//1_000_000 + int((deadline-time.monotonic())*1000)
            if measured_session_join else None)
        # The caller's running interpreter is hashed below; participant code
        # and transport come from the verified installed package only.
        prefix, package = _installed_cpu_package(installed_package)
        python = Path(sys.executable)
        pxp2p = prefix / 'bin' / 'pxp2p'
        if process_limit < 16:
            raise TestEnvError('local lifecycle needs a process budget of at least 16')
        out.mkdir(parents=True)
        manifest = _seal_local(out, table, profile=topology['execution_profile'],
                               deadline_s=max(.01, deadline - time.monotonic()), reservations=reservations,
                               authority=authority, run_binding=run_binding, package=package, pxp2p_bin=pxp2p,
                               bootstrap_contributors=bootstrap_contributors,
                               state_paging_version=state_paging_version, cpu_steps=cpu_steps, cpu_hidden=cpu_hidden)
        participant = manifest['commands']['participant']
        for command in [participant,*manifest['commands']['relay']]:
            command['env'].update(_installed_runtime_environment(prefix,python))
        manifest['session_state'] = 'starting'
        manifest['session_processes'] = [dict(pid=r['pid'], role=r['role'], state='running')
                                         for r in table.records]
        if _file_hash(pxp2p) != package['pxp2p_sha256']:
            raise TestEnvError('installed native transport changed before launch')
        manifest['installed_package'] = dict(package, prefix=str(prefix), interpreter=str(python),
            interpreter_sha256=_file_hash(python))
        manifest['commands']['pxp2p']['executed'] = None
        manifest['commands']['relay_sidecar']['executed'] = None
        manifest['pxp2p_executed'] = None
        _write_json(out/'manifest.json', manifest)
        handles = {'voters': [r['proc'] for r in table.records], 'relays': [], 'participants': []}
        base = dict(PATH=os.environ.get('PATH', os.defpath), TMPDIR=str(out), TMP=str(out), TEMP=str(out),
            PYTHONDONTWRITEBYTECODE='1', MESH_DYN_WRITE_EVIDENCE='0', MESH_DYN_PROVIDER_STRICT='1',
            CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        if diagnostic_trace:
            base['MESH_DYN_TRACE']='1'  # Existing timing-only writer; no inherited provider/configuration.
            base['PARALLAX_SCHEMA_TIMING']='1'  # Native phase/schema metadata only.
        def launch(argv, env, role):
            if time.monotonic() >= deadline or len(table.records) >= process_limit:
                raise TestEnvIncomplete('session deadline or process budget')
            command = [str(python), *argv[1:]]
            receipt = stopped_receipt_stdout if role == 'participant-0' else None
            if role in ('participant-0', 'participant-1') and stopped_trainer_control_root is not None:
                original = command
                command = _stopped_trainer_command(original, root=stopped_trainer_control_root,
                    prefix=prefix, run_dir=out/'run', peer_source=role == 'participant-1',
                    receipt_stdout=receipt is not None)
                manifest['stopped_trainer_peer_source' if role == 'participant-1'
                    else 'stopped_trainer_control'] = dict(original_argv=original, argv=command,
                    participant_role=role, whole_process_control_qualified=False)
            log = out / (role + '.log')
            proc = _spawn_installed_role(command,log=log,prefix=prefix,env=base|env,stdout=receipt,
                on_spawn=lambda child: table.add(child, command, role))
            manifest['session_processes'].append(dict(pid=proc.pid, role=role, state='running'))
            _write_json(out/'manifest.json', manifest)
            return proc
        for index, row in enumerate(manifest['commands']['relay']):
            reservations.release(manifest['ports']['backbone'][index], manifest['ports']['discovery'][index])
            proc = launch(row['argv'], row['env'], f'relay-{index}')
            handles['relays'].append(proc)
            row.update(executed=True, pid=proc.pid)
            manifest['relay_processes_executed'] = True
            _write_json(out/'manifest.json', manifest)
        for proc, port in zip(handles['relays'], manifest['ports']['backbone']):
            _wait_listener(proc, port, deadline)
        row = manifest['commands']['participant']
        token,minted=_launch_join_token(out,out/'participant',package['class_id'],session_expiry_ms=session_expiry_ms)
        row['argv'][row['argv'].index('--token-file')+1]=str(token)
        row['join_token']=minted
        reservations.release(manifest['ports']['participant_status'])
        handles['participants'].append(launch(row['argv'], row['env'], 'participant-0'))
        row.update(executed=True, pid=handles['participants'][0].pid)
        manifest['commands']['participants'] = [row]
        _write_json(out/'manifest.json', manifest)
        _wait_listener(handles['participants'][0], manifest['ports']['participant_status'], deadline)
        volume = out/'participant-1'
        # The test policy's second subject was provisioned before RunObject
        # signing; never substitute a new key after authorization.
        token,minted=_launch_join_token(out,volume,package['class_id'],session_expiry_ms=session_expiry_ms)
        status = reservations.allocate(1)[0]
        bootstrap = row['argv'][row['argv'].index('--bootstrap')+1]
        second = _participant_argv(str(python), bootstrap, str(volume), status,
            manifest['pxp2p_bin'], str(token), manifest['bundle']['package_digest'],
            capacity_class=package['class_id'], backend=package['backend'])
        reservations.release(status)
        handles['participants'].append(launch(second, row['env'], 'participant-1'))
        manifest['commands']['participants'].append(dict(argv=second, env=row['env'],join_token=minted,
            executed=True, pid=handles['participants'][1].pid))
        _wait_listener(handles['participants'][1], status, deadline)
        manifest['etcd']['running'] = True
        manifest['owned_pids_stopped'] = []
        manifest['session_state'] = 'ready'
        _write_json(out/'manifest.json', manifest)
        yield dict(seal=seal, manifest=manifest, processes=table, handles=handles,
            spawned=True, deadline=deadline, acceptance_pass=False,
            # Child-owned pxp2p/trainer handles and signed cut observation need
            # their producer APIs; never manufacture Popen handles from PIDs.
            missing=['child-handle-export', 'signed-committed-cut-observer', 'listener-fd-handoff'])
    finally:
        try:
            table.close()
        finally:
            try:
                if manifest is not None:
                    alive = table.alive()
                    manifest['session_state'] = 'closed' if table.cleanup_complete and not alive else 'cleanup-incomplete'
                    manifest['cleanup_complete'] = table.cleanup_complete
                    manifest['etcd']['running'] = any(r['role'] == 'etcd' and r['pid'] in alive
                                                       for r in table.records)
                    manifest['owned_pids_stopped'] = [r['pid'] for r in table.records if r['done']]
                    codes = {(r['role'], r['pid']): r['proc'].returncode for r in table.records}
                    for row in manifest['session_processes']:
                        code = codes[row['role'], row['pid']]
                        row.update(state='running' if code is None else 'reaped', returncode=code)
                    _write_json(out/'manifest.json', manifest)
            finally:
                reservations.close()


def _cli_authority(args):
    """Load a caller-supplied closure. Missing flags are not the fixture seal."""
    from ops.qual.relay_authority import ProjectionRefusal, authority_from_closure

    supplied = (
        args.run_object, args.relay_set, args.trust_pub,
        args.run_genesis_id, args.run_id, args.lineage_id,
    )
    if all(item is None for item in supplied):
        return None, None
    if any(item is None for item in supplied):
        raise TestEnvError("relay closure is incomplete")
    try:
        trust = args.trust_pub.read_bytes()
        run_env = args.run_object.read_bytes()
        relay_env = args.relay_set.read_bytes()
    except OSError as exc:
        raise TestEnvError("relay closure unreadable") from exc
    binding = {
        "run_genesis_id": args.run_genesis_id,
        "run_id": args.run_id,
        "lineage_id": args.lineage_id,
    }
    try:
        authority = authority_from_closure(
            run_env, relay_env, trust=trust, run_binding=binding,
        )
    except ProjectionRefusal as exc:
        raise TestEnvError(f"relay authority {exc.code}", code=exc.code) from exc
    return authority, binding


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ops.fleet.test_environment")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--bootstrap-contributors", action="store_true",
        help="UNADOPTED: explicitly root-authorize only the two founding CPU/sim incarnations")
    parser.add_argument("--state-paging-version",type=int,choices=(2,3),default=2,
        help="explicit signed CPU/sim lossless state page layout")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--topology", type=Path)
    parser.add_argument("--deadline-s", type=float, default=20)
    parser.add_argument("--run-object", type=Path)
    parser.add_argument("--relay-set", type=Path)
    parser.add_argument("--trust-pub", type=Path)
    parser.add_argument("--run-genesis-id")
    parser.add_argument("--run-id")
    parser.add_argument("--lineage-id")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if args.cpu and args.sim:
        print("choose one execution profile", file=sys.stderr)
        return 1
    if args.bootstrap_contributors and not (args.local and (args.cpu or args.sim)):
        print('--bootstrap-contributors requires --local and --cpu or --sim', file=sys.stderr)
        return 1
    if args.state_paging_version != 2 and not (args.local and (args.cpu or args.sim)):
        print('--state-paging-version requires --local and --cpu or --sim',file=sys.stderr)
        return 1
    try:
        authority, binding = _cli_authority(args)
        seal = (
            sealed_namespace(args.topology, authority=authority, run_binding=binding)
            if args.topology else None
        )
        if args.local:
            if args.out is None or not (args.cpu or args.sim):
                print("--local requires --cpu or --sim and --out", file=sys.stderr)
                return 1
            if authority is None:
                print("relay authority source-only", file=sys.stderr)
                return 1
            profile = "cpu" if args.cpu else "sim"
            document = local_cpu(
                args.out, authority=authority, run_binding=binding,
                profile=profile, deadline_s=args.deadline_s,
                bootstrap_contributors=args.bootstrap_contributors,state_paging_version=args.state_paging_version,
            )
            if seal is not None:
                _write_json(args.out / "namespace-seal.json", seal)
            print(f"verdict={document['verdict']}")
            print(f"run_id={document['run_id']}")
            print(f"etcd_running={str(document['etcd']['running']).lower()}")
            print(f"linux_execution={str(document['linux_execution']).lower()}")
            print(f"loopback_is_snat={str(document['loopback_is_snat']).lower()}")
            print(f"run_object_sha256={document['bundle']['run_object_sha256']}")
            return 0
        if seal is None or args.out is None:
            parser.print_help()
            return 2
        if args.out.exists():
            raise TestEnvReuse(f"refusing to reuse existing output: {args.out}")
        args.out.mkdir()
        _write_json(args.out / "namespace-seal.json", seal)
        print("verdict=NAMESPACE_SEALED")
        print("executed=false")
        print(f"topology_id={seal['topology_id']}")
        return 0
    except TestEnvIncomplete as exc:
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        return 2
    except TestEnvError as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
