"""R0/X2 fixture attachment and the immutable bootstrap exporter.

The run directory supplies signed authority. attachment.json only maps local
process volumes and binaries for the fixture fleet. ``Session`` and
``Attachment.open(fleet)`` remain that fixture adapter, including its
multi-relay process map.

Production per-relay launch is ``dyn_relay.sidecar.launch_relay``. That path
does not take a fleet, does not read attachment.json, and does not guess
descendant PIDs. ``bootstrap_bundle`` is the shared closure packer both paths
publish.
"""

from __future__ import annotations

import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path

from mesh.control import schema as S
from mesh.discovery import DiscoveryClient
from mesh.identity.keys import _decode_node_key
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

from .runtime import CIDStore

REPO = Path(__file__).resolve().parents[4]


def _listen_host():
    host = os.environ.get("MESH_DYN_LISTEN_HOST", "127.0.0.1").strip('[]')
    # [DECISION] One host supplies both listen and dial multiaddrs. Fail before
    # allocating resources rather than advertise a wildcard or invent ip6zone.
    if '%' in host:
        raise ValueError('attachment listen host cannot contain an IPv6 zone id')
    try:
        wildcard = ipaddress.ip_address(host).is_unspecified
    except ValueError:
        wildcard = False  # Leave other host/bind validation to the existing path.
    if wildcard:
        raise ValueError('attachment listen host cannot be a wildcard')
    return host


def _port(host=None):
    host = _listen_host() if host is None else host
    with socket.socket(socket.AF_INET6 if ':' in host else socket.AF_INET) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def _b58(raw):
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n, out = int.from_bytes(raw, "big"), ""
    while n:
        n, rem = divmod(n, 58)
        out = alphabet[rem] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\0"))) + out


def _multiaddr(port, peer):
    return (
        bytes([4, 127, 0, 0, 1, 6])
        + port.to_bytes(2, "big")
        + bytes([165, 3, len(peer)])
        + peer
    )


def _private(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(raw)


def _wait(predicate, timeout=30, processes=()):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        for proc in processes:
            if proc.poll() is not None:
                for line in reversed(
                    proc.attachment_log.read_text(errors="replace").splitlines()
                ):
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("event") == "parallax_exit":
                        raise DynError(
                            D(event["code"]), "X2 sidecar: " + event.get("detail", "")
                        )
                raise DynError(
                    D.REFUSED_STATE, "attachment child exited without a DynStatus"
                )
        try:
            result = predicate()
            if result:
                return result
        except (OSError, DynError, json.JSONDecodeError) as exc:
            last = exc
        time.sleep(0.05)
    raise DynError(D.RETRY_UNAVAILABLE, f"attachment deadline ({last})")


def bootstrap_bundle(run_dir, sink, peer_records, *, followups=False):
    """Package the exact committed pointer/head and CID-checked B4.5 closure."""
    packed, _ = bootstrap_material(run_dir, sink, peer_records, followups=followups)
    return packed


def bootstrap_material(run_dir, sink, peer_records, *, followups):
    """Return the inline bundle and the original local bytes selected for follow-up."""
    run_dir = Path(run_dir)
    pointer = sink.pointer()
    if pointer is None:
        raise DynError(D.RETRY_UNAVAILABLE, "R0 has not published a head")
    cert = (run_dir / "control-service-cert.cbor").read_bytes()
    root = (run_dir / "root.pub").read_bytes()
    key = envelope.verify("control-service-cert", cert, root).body["subject_pubkey"]
    ptr = envelope.verify("head-pointer", pointer, key).body
    head = sink.required_get(ptr["head_cid"])
    if head is None:
        raise DynError(D.RETRY_UNAVAILABLE, "committed head unavailable")
    if ids.cid(head) != ptr["head_cid"]:
        raise DynError(D.REFUSED_DIGEST, "committed head CID")
    body = S.CONTROL_HEAD.decode(envelope.verify("control-head", head, key).body_bytes)
    if ptr["seq"] != body["seq"]:
        raise DynError(D.RECORD_REJECTED, "pointer/head sequence mismatch")
    blobs, names, lengths = {}, {}, {}

    def remember(record, digest, raw):
        blobs[digest] = raw
        names.setdefault(digest, record)
        lengths[digest] = len(raw)
        return raw

    def add(record, raw):
        return remember(record, ids.cid(raw), raw)

    def need(record, digest):
        raw = sink.required_get(digest)
        if raw is None:
            size = getattr(sink, 'missing_page_sizes', {}).get(digest)
            if followups and record == 'block-state-page' and type(size) is int and 0 < size <= 1024*1024:
                # This is an inventory, never an accepted source. The native
                # cold contact must fetch and validate the original full head.
                names[digest], lengths[digest] = record, size
                return None
            raise DynError(D.RETRY_UNAVAILABLE, f"missing {record} closure member")
        if ids.cid(raw) != digest:
            raise DynError(D.REFUSED_DIGEST, f"{record} closure CID")
        return remember(record, digest, raw)

    add("control-head", head)
    add("head-pointer", pointer)
    add("control-service-cert", cert)
    genesis = add("cluster-genesis", (run_dir / "cluster-genesis.cbor").read_bytes())
    signed = {}
    for field, record in (
        ("relay_set_cid", "relay-set"),
        ("run_object_cid", "run-object"),
        ("crl_cid", "crl"),
        ("voter_list_cid", "voter-list"),
        ("policy_cid", "policy-copy"),
        ("head_bundle_cid", "head-bundle"),
    ):
        signed[record] = need(record, body[field])
    for field in S.SNAPSHOT_FIELDS[5:]:
        need("snapshot", body[field])
    hb = S.HEAD_BUNDLE.decode(signed["head-bundle"])
    for field, record in (
        ("snapshot_cid", "snapshot"),
        ("source_vector_cid", "source-vector"),
        ("dependency_vector_cid", "dependency-vector"),
    ):
        need(record, hb[field])
    for dep in cbor.decode(blobs[hb["dependency_vector_cid"]]):
        need(dep["record"], dep["cid"])
    policy = S.POLICY_COPIES.decode(signed["policy-copy"])
    need("orders", policy["orders_cid"])
    # X2 r7 has no nonempty controls-array/value closure schema. Refuse it
    # explicitly rather than dropping a head dependency during packaging.
    if policy["controls_cid"] != ids.cid(cbor.encode([])):
        raise DynError(
            D.RECORD_REJECTED, "X2 r7 lacks nonempty controls closure schemas"
        )
    artifacts = cbor.decode((run_dir / "relays.cbor").read_bytes())
    chains = []
    seen_chain_peers = set()
    included_peer_records = []
    seen_pr_peers = set()
    # Sealed relay_tier_policy.genesis_relays_ordinary: the static genesis file is no authority for a
    # relay the signed relay set no longer lists (retired) or lists with another role certificate
    # (the same key admitted again, at another address). Such a row contributes only its control
    # material; its chain and peer record come from the relay set entry below, as for a relay
    # admitted after genesis. Absent: every row of the file is packed, as before.
    _tier = envelope.open_envelope(signed["run-object"])["_body"].get("relay_tier_policy")
    _ordinary = isinstance(_tier, dict) and (
        _tier.get("genesis_relays_ordinary") is True
        or _tier.get("control_member_cert_renewal") is True
        or _tier.get("head_signer_replacement") is True
    )
    _set_roles = ({e["peer_id"]: e["role_cert_cid"]
                   for e in envelope.open_envelope(signed["relay-set"])["_body"].get("entries", ())}
                  if _ordinary else {})
    for row in artifacts:
        pid = row["peer_id"]
        if _ordinary and _set_roles.get(pid) != ids.cid(row["relay_cert"]):
            for raw in row.get("head_signer_certs", []):
                add("role-cert", raw)
            if "control_member_cert" in row:
                add("role-cert", row["control_member_cert"])
            continue
        seen_chain_peers.add(pid)
        chains.append(
            {
                "peer_id": pid,
                "operator_cert": row["operator_cert"],
                "role_cert": row["relay_cert"],
            }
        )
        add("operator-cert", row["operator_cert"])
        add("role-cert", row["relay_cert"])
        for raw in row.get("head_signer_certs", []):
            add("role-cert", raw)
        if "control_member_cert" in row:
            add("role-cert", row["control_member_cert"])
        add("peer-record", peer_records[pid])
        if pid not in seen_pr_peers:
            seen_pr_peers.add(pid)
            included_peer_records.append(peer_records[pid])
    # F12 / N2: when set_seq > 1 (runtime relay join/leave has occurred) or entries
    # exist beyond static genesis relays.cbor, stage runtime-admitted relay certs AND
    # attach the root-pinned signed set_seq==1 initial-relay-set.cbor so restarting or
    # late-joining sidecars verify non-voter genesis relays strictly from signed data.
    # At set_seq == 1 with no runtime additions, skip extra work (base 589306942 path).
    rs_body = envelope.open_envelope(signed["relay-set"])["_body"]
    rs_entries = rs_body.get("entries", ())
    rs_set_seq = int(rs_body.get("set_seq", 1))
    has_runtime_entries = any(e["peer_id"] not in seen_chain_peers for e in rs_entries)
    if rs_set_seq > 1 or has_runtime_entries:
        initial_rs_path = run_dir / "initial-relay-set.cbor"
        if initial_rs_path.is_file():
            initial_rs_raw = initial_rs_path.read_bytes()
            if ids.cid(initial_rs_raw) != ids.cid(signed["relay-set"]):
                add("relay-set", initial_rs_raw)
        for entry in rs_entries:
            pid = entry["peer_id"]
            if pid in seen_chain_peers and pid in seen_pr_peers:
                continue
            role_cid = entry["role_cert_cid"]
            role_raw = blobs.get(role_cid) or need("role-cert", role_cid)
            issuer_kid = envelope.open_envelope(role_raw)["signer_key_id"]
            op_raw = None
            for cert_cid in entry.get("certificates", ()):
                if cert_cid == role_cid:
                    continue
                raw = blobs.get(cert_cid) or need("operator-cert", cert_cid)
                if op_raw is None:
                    try:
                        op_doc = envelope.verify("operator-cert", raw, root)
                        if ids.kid(op_doc.body["subject_pubkey"]) == issuer_kid:
                            op_raw = raw
                    except DynError:
                        pass
            if pid not in seen_chain_peers and op_raw is not None:
                seen_chain_peers.add(pid)
                chains.append(
                    {
                        "peer_id": pid,
                        "operator_cert": op_raw,
                        "role_cert": role_raw,
                    }
                )
            if pid in peer_records and pid not in seen_pr_peers:
                seen_pr_peers.add(pid)
                add("peer-record", peer_records[pid])
                included_peer_records.append(peer_records[pid])
    document = {
            "v": 1,
            "head_pointer": pointer,
            "control_head": head,
            "relay_set": signed["relay-set"],
            "run_object": signed["run-object"],
            "crl": signed["crl"],
            "control_service_cert": cert,
            "cluster_genesis": genesis,
            "successions": [],
            "peer_records": included_peer_records,
            "cert_chains": cbor.sorted_iarray(chains, ("peer_id",)),
            "dependencies": cbor.sorted_iarray(
                [
                    {
                        "cid": digest,
                        "record": names[digest],
                        "byte_len": lengths[digest],
                    }
                    for digest in names
                ],
                ("cid",),
            ),
        }
    dependencies = document['dependencies']
    omitted = set()
    if followups:
        # B4.5.3 already defines this complete inventory and omitted-body
        # transport. Local provisioning restores those exact bodies from the
        # native volume; network receivers use the original blob protocol.
        # Neither the wire cap nor the follow-up/aggregate caps are enlarged.
        available = [row for row in dependencies if row['cid'] in blobs]
        missing = len(dependencies) - len(available)
        if (any(row['byte_len'] > 1024 * 1024 for row in dependencies)
                or sum(row['byte_len'] for row in dependencies) > 65 * 1024 * 1024
                or missing > 64):
            raise DynError(D.SIZE_LIMIT, 'bootstrap dependency body/aggregate limit')
        # Each three-field dependency remains a one-byte CBOR map header
        # when its bytes field is added. The byte string's length header
        # has exactly the width of the unsigned integer of that length.
        # Size the original document before copying any page into it.
        key_size = len(cbor.encode('bytes'))
        def field_size(row):
            length = row['byte_len']
            return key_size + len(cbor.encode(length)) + length

        inline_size = len(cbor.encode(document)) + sum(map(field_size, available))
        for row in sorted(available, key=lambda r: (-r['byte_len'], r['cid']))[:64-missing]:
            if inline_size <= 1024 * 1024:
                break
            omitted.add(row['cid'])
            inline_size -= field_size(row)
        if inline_size > 1024 * 1024:
            raise DynError(D.SIZE_LIMIT, "attachment inline bootstrap exceeds 1 MiB")
    for row in dependencies:
        cid = row['cid']
        if cid in blobs and cid not in omitted:
            row['bytes'] = blobs[cid]
    result = cbor.encode(document)
    if len(result) > 1024 * 1024:
        raise DynError(D.SIZE_LIMIT, "attachment inline bootstrap exceeds 1 MiB")
    return result, {row['cid']: blobs[row['cid']] for row in document['dependencies']
                    if 'bytes' not in row and row['cid'] in blobs}


@dataclass
class Relay:
    index: int
    peer_id: bytes
    directory: Path
    port: int
    proc: subprocess.Popen | None = None
    client: DiscoveryClient | None = None
    host: str = dataclass_field(default_factory=_listen_host)

    @property
    def listen(self):
        family = 'ip6' if ':' in self.host else 'ip4'
        return f"/{family}/{self.host}/tcp/{self.port}"

    @property
    def api_listen(self):
        # X2's local control API requires IPv4 loopback (parallax_node::run).
        # MESH_DYN_LISTEN_HOST configures the peer transport, as for E0 RPCs;
        # it must not expose the sidecar's unauthenticated local control API.
        return '127.0.0.1:0'

    @property
    def dial(self):
        return f"{self.listen}/p2p/{_b58(self.peer_id)}"


def _descendants(pids, timeout=1):
    result = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid="],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    links = [
        tuple(map(int, row.split()))
        for row in result.stdout.splitlines()
        if len(row.split()) == 2
    ]
    found = set(pids)
    while True:
        children = {pid for pid, parent in links if parent in found}
        if children.issubset(found):
            return found - set(pids)
        found.update(children)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class Session:
    def __init__(self, fleet):
        self.fleet = dict(fleet)
        self.listen_host = _listen_host()
        self.run_dir = Path(fleet["run_dir"]) if fleet.get("run_dir") else None
        self.blob_dir = Path(fleet["blob_dir"]) if fleet.get("blob_dir") else None
        self.relays, self.processes = [], []
        self.peer_records = {}
        self.publication_stop = threading.Event()
        self.publication_thread = None
        self.publication_error = None
        self.closed = False
        self.root = None
        self.manifest = {}
        if self.run_dir and (self.run_dir / "attachment.json").is_file():
            self.manifest = json.loads((self.run_dir / "attachment.json").read_text())
            self.blob_dir = self.blob_dir or Path(self.manifest["blob_dir"])

    @property
    def pids(self):
        if self.root is None:
            return []
        path = self.root / "pids.jsonl"
        return (
            list(dict.fromkeys(int(row) for row in path.read_text().splitlines()))
            if path.exists()
            else []
        )

    def require_runtime(self):
        if not self.manifest or self.run_dir is None or self.blob_dir is None:
            raise DynError(
                D.REFUSED_STATE,
                "attachment requires run_dir/blob_dir and R0 attachment.json with node volumes",
            )

    def spawn(self, argv, directory, *, env=None):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (directory / "process.log").open("ab") as log:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                cwd=REPO,
                env=env,
                start_new_session=True,
            )
        proc.attachment_log = directory / "process.log"
        self.processes.append(proc)
        with (self.root / "pids.jsonl").open("a") as stream:
            stream.write(str(proc.pid) + "\n")
            stream.flush()
        return proc

    def start(self):
        self.require_runtime()
        if self.root is None:
            self.root = self.run_dir.parent / ("attachment-" + uuid.uuid4().hex)
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.sink = CIDStore(self.blob_dir)
        self.binary = Path(self.manifest["pxp2p_bin"])
        if not self.binary.is_file():
            raise DynError(D.REFUSED_STATE, "build pxp2p before opening attachment")
        from .sidecar import check_sidecar_binary_for_run_dir
        check_sidecar_binary_for_run_dir(self.binary, self.run_dir)
        self.artifacts = {
            r["peer_id"]: r
            for r in cbor.decode((self.run_dir / "relays.cbor").read_bytes())
        }
        expected = {row["index"]: row["peer_id"] for row in self.manifest["relays"]}
        for row in self.fleet.get("relays", []):
            if expected.get(row["index"]) != row["peer_id"]:
                raise DynError(
                    D.CERT_INVALID,
                    "attachment relay descriptor differs from process map",
                )
        for row in self.manifest["relays"]:
            peer = bytes.fromhex(row["peer_id"])
            seed = _decode_node_key(
                (Path(row["node_volume"]) / "node.key").read_bytes()
            )
            if (
                ids.peer_id(envelope.pubkey_of_seed(seed)) != peer
                or peer not in self.artifacts
            ):
                raise DynError(
                    D.CERT_INVALID,
                    "attachment node volume identity differs from signed relay",
                )
            relay = Relay(
                row["index"],
                peer,
                self.root / f"relay-{row['index']}",
                row.get("discovery_port") or _port(self.listen_host),
                host=self.listen_host,
            )
            body = dict(
                envelope.open_envelope(self.artifacts[peer]["peer_record"])["_body"]
            )
            self.peer_records[peer] = self.artifacts[peer]["peer_record"]
            _private(relay.directory / "node.key", seed)
            _private(relay.directory / "peer.seq", str(body["seq"]).encode())
            _private(relay.directory / "peer-record.cbor", self.peer_records[peer])
            _private(
                relay.directory / "root.pub", (self.run_dir / "root.pub").read_bytes()
            )
            _private(
                relay.directory / "capacity-class", body["capacity_class"].encode()
            )
            self.relays.append(relay)
        raw = bootstrap_bundle(self.run_dir, self.sink, self.peer_records)
        for relay in self.relays:
            if relay.index == self.fleet.get("defer_index"):
                continue
            _private(relay.directory / "world.cbor", raw)
            ready = relay.directory / "ready.json"
            relay.proc = self.spawn(
                [
                    str(self.binary),
                    "--parallax-role",
                    "relay",
                    "--volume",
                    str(relay.directory),
                    "--listen",
                    relay.listen,
                    "--api",
                    relay.api_listen,
                    "--ready-file",
                    str(ready),
                ],
                relay.directory,
                env=self.schema_env(),
            )
        for relay in self.relays:
            if relay.proc is None:
                continue
            ready = relay.directory / "ready.json"
            info = _wait(
                lambda: json.loads(ready.read_text()) if ready.exists() else None,
                processes=[relay.proc],
            )
            relay.client = DiscoveryClient(info["api"], timeout=0.5)
            _wait(lambda: relay.client.status()["adopted"], processes=[relay.proc])

        self.publication_thread = threading.Thread(
            target=self.publish_loop, daemon=True, name="r0-x2-publisher"
        )
        self.publication_thread.start()

    def publish_loop(self):
        previous = None
        health_at = 0
        while not self.publication_stop.is_set():
            errors = []
            attempted = False
            try:
                pointer = self.sink.pointer()
                if pointer != previous:
                    attempted = True
                    doc = cbor.decode(
                        bootstrap_bundle(self.run_dir, self.sink, self.peer_records)
                    )
                    blobs = [(row["cid"], row["bytes"]) for row in doc["dependencies"]]
                    for relay in self.relays:
                        if relay.proc is None or relay.proc.poll() is not None:
                            continue
                        try:
                            relay.client.publish_head(
                                doc["head_pointer"], doc["control_head"], blobs
                            )
                        except (DynError, OSError) as exc:
                            errors.append(exc)
                    if not errors:
                        previous = pointer
                now = time.time_ns() // 1_000_000
                if now - health_at >= 5000:
                    attempted = True
                    binding = S.binding_of(
                        envelope.open_envelope(
                            (self.run_dir / "run-object.cbor").read_bytes()
                        )["_body"]
                    )
                    for relay in self.relays:
                        if relay.proc is None or relay.proc.poll() is not None:
                            continue
                        try:
                            relay.client.publish_relay_health(
                                dict(
                                    v=1,
                                    **binding,
                                    peer_id=relay.peer_id,
                                    seq=1,
                                    time_unix_ms=now,
                                    expiry_unix_ms=now + 15000,
                                    load_ppm=0,
                                    attached=0,
                                    capacity_slots=500,
                                    capacity_bps=1000000,
                                    mesh_rtt_us=1,
                                    autonat="public",
                                )
                            )
                        except (DynError, OSError) as exc:
                            errors.append(exc)
                    if not errors:
                        health_at = now
                if attempted:
                    self.publication_error = errors[0] if errors else None
            except (DynError, OSError) as exc:
                self.publication_error = exc
            self.publication_stop.wait(0.25)

    def schema_env(self):
        return dict(
            os.environ,
            PARALLAX_SCHEMA_PYTHON=sys.executable,
            PARALLAX_SCHEMA_PYTHONPATH=str(REPO),
            RUST_LOG="off",
        )


class Attachment:
    _sessions = set()

    @staticmethod
    def open(fleet):
        session = Session(fleet)
        Attachment._sessions.add(session)
        try:
            session.start()
        except BaseException:
            Attachment.close(session, 15)
            raise
        return session

    @staticmethod
    def close(session, timeout_s):
        if session.closed:
            error = getattr(session, "publication_error", None)
            return {
                "closed": True,
                "killed_pids": [],
                "publication_error": None if error is None else str(error),
            }
        end = time.monotonic() + max(0, timeout_s)
        session.publication_stop.set()
        if session.publication_thread is not None:
            session.publication_thread.join(
                timeout=min(1, max(0, end - time.monotonic()))
            )
        pids = session.pids
        if pids and end > time.monotonic():
            try:
                pids += sorted(
                    _descendants(pids, timeout=min(1, end - time.monotonic()))
                )
            except subprocess.TimeoutExpired:
                pass
        killed = []
        children = {proc.pid: proc for proc in session.processes}
        for pid in dict.fromkeys(reversed(pids)):
            child = children.get(pid)
            if (child is not None and child.poll() is not None) or not _alive(pid):
                continue
            try:
                os.kill(pid, signal.SIGCONT)
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except ProcessLookupError:
                pass
        while time.monotonic() < end - 0.25:
            for proc in session.processes:
                proc.poll()
            if not any(_alive(pid) for pid in killed):
                break
            time.sleep(min(0.05, max(0, end - time.monotonic())))
        for pid in killed:
            child = children.get(pid)
            if child is not None:
                if child.poll() is None:
                    child.kill()
                continue
            if not _alive(pid):
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in session.processes:
            try:
                proc.wait(timeout=max(0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        session.closed = True
        Attachment._sessions.discard(session)
        dispose = getattr(session, "dispose_fixtures", None)
        if dispose is not None:
            dispose()
        error = getattr(session, "publication_error", None)
        return {
            "closed": True,
            "killed_pids": killed,
            "publication_error": None if error is None else str(error),
        }

    @staticmethod
    def close_for_run(run_dir):
        for session in list(Attachment._sessions):
            if session.run_dir == Path(run_dir):
                Attachment.close(session, 15)
