"""Production per-relay pxp2p lifecycle.

One ``launch_relay`` call owns one child. The public dial is the caller-supplied
listener only when that exact address is in the signed peer record. ``listener.json``
is not read. An ephemeral port is not durable configuration. AutoNAT is not claimed.

The live head source is any object with ``pointer() -> bytes | None`` and
``required_get(cid) -> bytes | None`` (the relay ``CIDStore`` shape). Publication
stops before the child is signaled. Restart keeps the node key and the newest
signed peer record, and refuses a head below the persisted floor. The local
peer record is renewed at least every five minutes (B2.3.4).
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import ipaddress
import json
import logging
import os
import select
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from mesh.control import schema as S
from mesh.discovery import DiscoveryClient
from mesh.discovery.admitted import AdmittedPusher
from mesh.discovery.bootstrap import (
    BootstrapError, DEFAULT_DEADLINE_MS, DocCheck, PeerCache,
    sidecar_flags, validate_source_doc,
)
from mesh.discovery.records import PARALLAX_PEER_RECORD
from mesh.identity.certificates import TrustStore
from mesh.identity.keys import _decode_node_key
from mesh.runtime.backbone.dyn_relay.attachment import REPO, _b58, bootstrap_bundle, bootstrap_material
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

_log = logging.getLogger(__name__)

# Standalone posix_spawn trampoline. It ships inside this module so a mesh
# wheel does not import ops. -I -S keeps the interpreter off repo startup hooks.
_TRAMPOLINE = """\
import os
import signal
import sys
ready_fd = int(sys.argv[1])
os.setsid()
if sys.argv[2]:
    os.chdir(sys.argv[2])
for entry in os.listdir("/dev/fd"):
    descriptor = int(entry)
    if descriptor > 2 and descriptor != ready_fd:
        try:
            os.close(descriptor)
        except OSError:
            pass
for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
    sig = getattr(signal, name, None)
    if sig is not None:
        signal.signal(sig, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPIPE})
if ready_fd >= 0:
    os.write(ready_fd, b"1")
    os.close(ready_fd)
os.execvpe(sys.argv[3], sys.argv[3:], os.environ)
"""

MAX_SKEW_MS = 5000
# B2.3.4: republish at least every 300s. The loop wakes every 0.25s, so the
# due threshold sits one second inside that bound.
_RENEW_MS = 299_000
_P2P = 421
_IP4 = 4
_IP6 = 41
_TCP = 6


@dataclass(frozen=True)
class PublicListener:
    """Explicit public address plus optional private local bind address (NAT separation)."""

    host: str
    port: int
    bind_host: str | None = None


@dataclass(frozen=True)
class LocalIdentity:
    """Durable sidecar volume plus the read-only node key it must keep."""

    state_dir: Path
    node_key_path: Path


@dataclass
class _Spec:
    run_dir: Path
    state_dir: Path
    seed: bytes
    peer_id: bytes
    node_pubkey: bytes
    control_pubkey: bytes
    listen_host: str
    listen_port: int
    listen: str
    bind_listen: str
    dial: str
    binding: dict
    peer_records: dict
    capacity_class: str
    head_source: object
    pxp2p_bin: Path
    floor_seq: int
    floor_cid: bytes | None
    cancel: threading.Event | None
    bootstrap_source: bytes | None = None
    bootstrap_cache: Path | None = None
    bootstrap_deadline_ms: int = DEFAULT_DEADLINE_MS
    sync_peers: object = None


def _now_ms(now_ms):
    if now_ms is None:
        return time.time_ns() // 1_000_000
    if type(now_ms) is not int or now_ms < 0:
        raise DynError(D.RECORD_REJECTED, "now_ms")
    return now_ms


def _uvar(buf, index):
    n = 0
    shift = 0
    while True:
        if index >= len(buf) or shift > 28:
            raise DynError(D.RECORD_REJECTED, "multiaddr")
        b = buf[index]
        index += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, index
        shift += 7


def _parse_tcp(raw):
    """Return (host, port, peer id or None) for an ip4/ip6 + tcp multiaddr."""
    if not isinstance(raw, (bytes, bytearray)):
        raise DynError(D.RECORD_REJECTED, "multiaddr")
    data = bytes(raw)
    index = 0
    host = None
    port = None
    peer = None
    while index < len(data):
        code, index = _uvar(data, index)
        if code == _IP4 and host is None and port is None:
            if index + 4 > len(data):
                raise DynError(D.RECORD_REJECTED, "multiaddr")
            host = str(ipaddress.IPv4Address(data[index:index + 4]))
            index += 4
        elif code == _IP6 and host is None and port is None:
            if index + 16 > len(data):
                raise DynError(D.RECORD_REJECTED, "multiaddr")
            host = str(ipaddress.IPv6Address(data[index:index + 16]))
            index += 16
        elif code == _TCP and host is not None and port is None:
            if index + 2 > len(data):
                raise DynError(D.RECORD_REJECTED, "multiaddr")
            port = int.from_bytes(data[index:index + 2], "big")
            index += 2
        elif code == _P2P and port is not None and peer is None:
            length, index = _uvar(data, index)
            if index + length > len(data):
                raise DynError(D.RECORD_REJECTED, "multiaddr")
            peer = data[index:index + length]
            index += length
            if index != len(data):
                raise DynError(D.RECORD_REJECTED, "multiaddr suffix")
        else:
            raise DynError(D.RECORD_REJECTED, "multiaddr protocol")
    if host is None or port is None or port == 0:
        raise DynError(D.RECORD_REJECTED, "listen multiaddr")
    return host, port, peer


def _require_listener(listener):
    if not isinstance(listener, PublicListener):
        raise DynError(D.REFUSED_STATE, "public listener is required")
    host = str(listener.host or "").strip().strip("[]")
    # A zone id is not a certified public address we can advertise.
    if not host or "%" in host:
        raise DynError(D.REFUSED_STATE, "public listen host is not a literal IP")
    try:
        parsed = ipaddress.ip_address(host)
    except ValueError as exc:
        raise DynError(D.REFUSED_STATE, "public listen host is not a literal IP") from exc
    if parsed.is_unspecified or parsed.is_multicast:
        raise DynError(D.REFUSED_STATE, "public listen host cannot be a wildcard")
    # bool is an int. Port 0 is an ephemeral bind, not durable configuration.
    if type(listener.port) is not int or not 1 <= listener.port <= 65535:
        raise DynError(
            D.REFUSED_STATE,
            "ephemeral or invalid listen port is not durable production configuration",
        )
    text = str(parsed)
    family = "ip6" if parsed.version == 6 else "ip4"
    adv_multiaddr = f"/{family}/{text}/tcp/{listener.port}"
    raw_bind = getattr(listener, "bind_host", None)
    if raw_bind is not None and str(raw_bind).strip():
        bhost = str(raw_bind).strip().strip("[]")
        if "%" in bhost:
            raise DynError(D.REFUSED_STATE, "bind listen host is not a literal IP")
        try:
            bparsed = ipaddress.ip_address(bhost)
        except ValueError as exc:
            raise DynError(D.REFUSED_STATE, "bind listen host is not a literal IP") from exc
        if bparsed.is_unspecified or bparsed.is_multicast:
            raise DynError(D.REFUSED_STATE, "bind listen host cannot be a wildcard")
        bfamily = "ip6" if bparsed.version == 6 else "ip4"
        bind_multiaddr = f"/{bfamily}/{bparsed}/tcp/{listener.port}"
    else:
        bind_multiaddr = adv_multiaddr
    return text, listener.port, adv_multiaddr, bind_multiaddr


def _read_nofollow(path, cap=None):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise DynError(D.REFUSED_STATE, "unreadable " + path.name) from exc
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise DynError(D.REFUSED_STATE, "not a regular " + path.name)
        if cap is not None and info.st_size > cap:
            raise DynError(D.SIZE_LIMIT, path.name)
        if cap is not None:
            raw = stream.read(cap + 1)
            if len(raw) > cap:
                raise DynError(D.SIZE_LIMIT, path.name)
            return raw
        return stream.read()


def _private(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    directory = os.open(path.parent, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _load_seed(identity):
    if not isinstance(identity, LocalIdentity):
        raise DynError(D.REFUSED_STATE, "local identity is required")
    state = Path(identity.state_dir).resolve()
    source_path = Path(identity.node_key_path).absolute()
    if not source_path.is_file():
        raise DynError(D.REFUSED_STATE, "local relay identity missing")
    raw = _read_nofollow(source_path)
    if len(raw) == 32:
        seed = raw
    else:
        try:
            seed = _decode_node_key(raw)
        except Exception as exc:
            raise DynError(D.REFUSED_STATE, "local relay identity is unreadable") from exc
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(state, 0o700)
    installed = state / "node.key"
    if installed.exists():
        current = _read_nofollow(installed)
        if current != seed:
            raise DynError(
                D.CERT_INVALID, "persisted relay identity differs from node key"
            )
    else:
        _private(installed, seed)
    return state, seed


def _cbor_file(path):
    try:
        return cbor.decode(path.read_bytes())
    except cbor.CanonicalError as exc:
        raise DynError(D[exc.status], path.name) from exc
    except OSError as exc:
        raise DynError(D.REFUSED_STATE, "missing " + path.name) from exc


def _floor_from(path):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        seq = data["seq"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DynError(D.REFUSED_STATE, "unreadable " + path.name) from exc
    if type(seq) is not int or seq < 0:
        raise DynError(D.REFUSED_STATE, "unreadable " + path.name)
    cid = None
    if data.get("head_cid_hex"):
        try:
            cid = bytes.fromhex(data["head_cid_hex"])
        except ValueError as exc:
            raise DynError(D.REFUSED_STATE, "unreadable " + path.name) from exc
    return seq, cid


def _read_floor(state):
    best_seq = 0
    best_cid = None
    seen = False
    for name in ("publication-floor.json", "floor.json"):
        row = _floor_from(state / name)
        if row is None:
            continue
        seen = True
        seq, cid = row
        if seq > best_seq:
            best_seq, best_cid = seq, cid
        elif seq == best_seq and cid is not None and best_cid is not None and cid != best_cid:
            raise DynError(D.REFUSED_DIGEST, "head floor conflict")
        elif best_cid is None:
            best_cid = cid
    return (best_seq if seen else 0), best_cid


def _rows(run_dir):
    rows = _cbor_file(run_dir / "relays.cbor")
    if not isinstance(rows, list) or not rows:
        raise DynError(D.RECORD_REJECTED, "relays.cbor")
    required = ("peer_id", "node_pubkey", "operator_cert", "relay_cert", "peer_record")
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(name), (bytes, bytearray)) for name in required
        ):
            raise DynError(D.RECORD_REJECTED, "relay artifact row")
    peers = [bytes(row["peer_id"]) for row in rows]
    if len(set(peers)) != len(peers):
        raise DynError(D.RECORD_REJECTED, "duplicate relay peer id")
    return rows


def _match_listen(records, host, port, peer_id):
    for raw in records:
        try:
            seen_host, seen_port, seen_peer = _parse_tcp(raw)
        except DynError:
            # A signed record may also advertise transports we do not serve.
            # Only an exact, eligible TCP entry authorizes this listener.
            continue
        if seen_host == host and seen_port == port and (
            seen_peer is None or seen_peer == peer_id
        ):
            return
    raise DynError(
        D.CERT_INVALID, "listener is not a certified public endpoint"
    )


def _load_persisted_peer(state, node_pubkey):
    """Return ``(seq, record bytes or None)`` from this volume.

    A signed record ahead of a stale ``peer.seq`` is kept. A seq file ahead of
    the record is lost sequence state: the higher bytes are gone.
    """
    seq = None
    seq_path = state / "peer.seq"
    if seq_path.exists():
        try:
            seq = int(seq_path.read_text().strip())
        except (OSError, ValueError) as exc:
            raise DynError(D.REFUSED_STATE, "unreadable peer.seq") from exc
        if seq < 0:
            raise DynError(D.REFUSED_STATE, "unreadable peer.seq")
    record_path = state / "peer-record.cbor"
    if not record_path.exists():
        return seq, None
    try:
        raw = _read_nofollow(record_path)
        disk = envelope.verify("peer-record", raw, node_pubkey)
        PARALLAX_PEER_RECORD.validate(disk.body)
        disk_seq = disk.body["seq"]
    except (OSError, DynError) as exc:
        raise DynError(D.REFUSED_STATE, "unreadable persisted peer record") from exc
    if type(disk_seq) is not int:
        raise DynError(D.REFUSED_STATE, "unreadable persisted peer record")
    if seq is not None and seq > disk_seq:
        raise DynError(D.REFUSED_STATE, "peer seq mismatch")
    return disk_seq, raw


def _check_peer_record(raw, node_pubkey, peer_id, binding, host, port):
    peer = envelope.verify("peer-record", raw, node_pubkey)
    PARALLAX_PEER_RECORD.validate(peer.body)
    if peer.body["peer_id"] != peer_id or peer.body["node_pubkey"] != node_pubkey:
        raise DynError(D.CERT_INVALID, "peer record identity")
    if type(peer.body["seq"]) is not int:
        raise DynError(D.RECORD_REJECTED, "peer seq")
    if binding["run_id"] not in peer.body["run_ids"]:
        raise DynError(D.WRONG_RUN, "peer record run")
    _match_listen(peer.body["multiaddrs"], host, port, peer_id)
    return peer


def _check_peer_time(peer, clock):
    if clock > peer.body["expiry_unix_ms"] + MAX_SKEW_MS:
        raise DynError(D.EXPIRED, "peer record expired")
    if clock < peer.body["time_unix_ms"] - MAX_SKEW_MS:
        raise DynError(D.NOT_YET_VALID, "peer record")


def _select_peer_record(state, node_pubkey, artifact_raw, identity_existed, peer_id, binding, host, port):
    """Keep a newer persisted record. A marker with no sequence is lost state."""
    artifact = _check_peer_record(artifact_raw, node_pubkey, peer_id, binding, host, port)
    persisted_seq, persisted_raw = _load_persisted_peer(state, node_pubkey)
    if identity_existed and persisted_seq is None and persisted_raw is None:
        raise DynError(D.REFUSED_STATE, "incomplete peer sequence")
    if (persisted_raw is not None and persisted_seq == artifact.body["seq"]
            and persisted_raw != artifact_raw):
        raise DynError(D.PAYLOAD_FORK, "artifact conflicts with persisted peer record")
    if persisted_raw is not None and persisted_seq > artifact.body["seq"]:
        return _check_peer_record(persisted_raw, node_pubkey, peer_id, binding, host, port)
    if persisted_seq is not None and artifact.body["seq"] < persisted_seq:
        raise DynError(D.SEQ_REGRESSION, "signed peer record regressed")
    return artifact


def _peer_renew_due(raw, now_ms):
    body = envelope.open_envelope(raw)["_body"]
    published = body.get("time_unix_ms")
    expiry = body.get("expiry_unix_ms")
    if type(published) is not int or type(expiry) is not int:
        return True
    if now_ms >= published + _RENEW_MS:
        return True
    return now_ms + _RENEW_MS >= expiry


def _peer_live(raw, now_ms):
    body = envelope.open_envelope(raw)["_body"]
    expiry = body.get("expiry_unix_ms")
    published = body.get("time_unix_ms")
    if type(expiry) is not int or type(published) is not int:
        return False
    if now_ms > expiry + MAX_SKEW_MS:
        return False
    return now_ms >= published - MAX_SKEW_MS


def _adopt_published_peer(spec, seq, now_ms, *, check_time=True):
    """Read the child's sequence authority without writing its live volume.

    ``seq=None`` reconciles an ambiguous publication reply. An incomplete commit
    remains unavailable; only the child may sign or complete it.
    """
    raw = _read_nofollow(spec.state_dir / "peer-record.cbor")
    doc = _check_peer_record(
        raw, spec.node_pubkey, spec.peer_id, spec.binding,
        spec.listen_host, spec.listen_port,
    )
    disk_seq = doc.body["seq"]
    if seq is not None and (type(seq) is not int or disk_seq < seq):
        raise DynError(D.REFUSED_STATE, "renewed peer seq")
    previous = envelope.open_envelope(spec.peer_records[spec.peer_id])["_body"]["seq"]
    if type(previous) is not int or disk_seq < previous:
        raise DynError(D.SEQ_REGRESSION, "renewed peer record")
    if disk_seq == previous and raw != spec.peer_records[spec.peer_id]:
        raise DynError(D.REFUSED_STATE, "renewed peer record")
    try:
        got = int(_read_nofollow(spec.state_dir / "peer.seq").strip())
    except (OSError, ValueError) as exc:
        raise DynError(D.REFUSED_STATE, "unreadable peer.seq") from exc
    if got != disk_seq:
        raise DynError(D.RETRY_UNAVAILABLE, "peer commit in progress")
    if check_time:
        _check_peer_time(doc, now_ms)
    spec.peer_records[spec.peer_id] = raw
    return raw


def _renew_our_peer(spec, client, now_ms):
    """The running child alone signs, including before diversity adoption."""
    current = spec.peer_records[spec.peer_id]
    if not _peer_renew_due(current, now_ms):
        return False
    # A previous request may have committed after its transport timed out.
    current = _adopt_published_peer(spec, None, now_ms, check_time=False)
    if not _peer_renew_due(current, now_ms):
        return True
    body = dict(envelope.open_envelope(current)["_body"])
    try:
        seq = client.publish_peer_record(body)
    except DynError as exc:
        if exc.status != D.RETRY_UNAVAILABLE:
            raise
        # A lost response cannot transfer signing authority to Python. Retain
        # the exact committed bytes, or leave this publication unavailable.
        renewed = _adopt_published_peer(spec, None, now_ms)
        if _peer_renew_due(renewed, now_ms):
            raise
        return True
    else:
        _adopt_published_peer(spec, seq, now_ms)
        return True


def check_sidecar_binary_for_run_dir(binary: Path | str, run_dir: Path | str) -> None:
    """Refuse to start a sidecar binary that is too old for the run directory's ClusterGenesis version."""
    from mesh.control import production_policy as _PP

    compat_err = _PP.check_pxp2p_genesis_compatibility(binary, trust_or_run_dir=run_dir)
    if compat_err:
        raise DynError(D.REFUSED_POLICY, f"REFUSED_BINARY_TOO_OLD: {compat_err}")


def _prepare(run_dir, identity, listener, head_source, pxp2p_bin, now_ms,
             bootstrap_source=None, bootstrap_cache=None,
             bootstrap_deadline_ms=DEFAULT_DEADLINE_MS):
    if head_source is None or not hasattr(head_source, "pointer") or not hasattr(
        head_source, "required_get"
    ):
        raise DynError(D.REFUSED_STATE, "live signed head source is required")
    host, port, listen, bind_listen = _require_listener(listener)
    state, seed = _load_seed(identity)
    run_dir = Path(run_dir).resolve()
    node_pubkey = envelope.pubkey_of_seed(seed)
    peer_id = ids.peer_id(node_pubkey)
    ident_path = state / "peer-identity.json"
    identity_existed = ident_path.exists()
    if identity_existed:
        try:
            recorded = json.loads(ident_path.read_text())["peer_id"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise DynError(D.REFUSED_STATE, "unreadable peer identity") from exc
        if recorded != peer_id.hex():
            raise DynError(D.CERT_INVALID, "persisted peer identity differs")
    for name in (
        "root.pub",
        "control-service-cert.cbor",
        "cluster-genesis.cbor",
        "run-object.cbor",
        "relays.cbor",
    ):
        if not (run_dir / name).is_file():
            raise DynError(D.REFUSED_STATE, "missing " + name)
    root = (run_dir / "root.pub").read_bytes()
    if len(root) != 32:
        raise DynError(D.CERT_INVALID, "root.pub")
    from mesh.control import production_policy as _PP
    _cg_ver = _PP.peek_cluster_genesis_version(run_dir)
    try:
        _pinned_root = _PP.resolve_pinned_root_pubkey(run_dir, env=os.environ)
    except _PP.ProductionPolicyError as exc:
        raise DynError(D.REFUSED_POLICY, str(exc)) from None
    if _pinned_root is not None:
        if root != _pinned_root:
            raise DynError(D.CERT_INVALID, "REFUSED_UNTRUSTED_RUN_OBJECT: run_dir/root.pub disagrees with pinned root")
        root = _pinned_root
    elif _cg_ver is not None and (_cg_ver >= 3 or _cg_ver < 0):
        raise DynError(
            D.REFUSED_POLICY,
            "REFUSED_MISSING_PINNED_ROOT_KEY: sidecar refuses version 3 genesis without pinned root outside run_dir",
        )
    try:
        control = envelope.verify(
            "control-service-cert",
            (run_dir / "control-service-cert.cbor").read_bytes(),
            root,
        )
        run_object = envelope.verify(
            "run-object", (run_dir / "run-object.cbor").read_bytes(),
            control.body["subject_pubkey"],
        )
        genesis = envelope.verify(
            "cluster-genesis", (run_dir / "cluster-genesis.cbor").read_bytes(), root
        )
    except DynError:
        raise
    binding = S.binding_of(run_object.body)
    if S.binding_of(genesis.body) != binding or control.body.get("lineage_id") != binding["lineage_id"]:
        raise DynError(D.WRONG_RUN, "run directory binding")
    from mesh.control import production_policy as _PP
    try:
        gen_decoded = S.CLUSTER_GENESIS.decode(genesis.body_bytes)
        _PP.enforce_genesis_run_mode_binding(gen_decoded, run_object.body, where="sidecar")
    except _PP.ProductionPolicyError as exc:
        raise DynError(D.REFUSED_POLICY, str(exc)) from None
    rows = _rows(run_dir)
    ours = next((row for row in rows if bytes(row["peer_id"]) == peer_id), None)
    _tier = run_object.body.get("relay_tier_policy")
    if (ours is not None and "control_member_cert" not in ours and isinstance(_tier, dict)
            and _tier.get("genesis_relays_ordinary") is True):
        # Sealed: a genesis relay (not a voter) started with a runtime relay document for its own key
        # is certified by that document (its current certificate, peer record and addresses), as the
        # relay runtime does (runtime.py, the same key), not by the static genesis file.
        for rt_relay_path in (Path(identity.node_key_path).parent / "runtime-relay.cbor",
                              state / "runtime-relay.cbor", state.parent / "runtime-relay.cbor"):
            if rt_relay_path.is_file():
                cand = cbor.decode(rt_relay_path.read_bytes())
                if isinstance(cand, dict) and bytes(cand.get("peer_id", b"")) == peer_id:
                    ours = cand
                    break
    if ours is None:
        if isinstance(run_object.body.get("relay_tier_policy"), dict):
            for rt_relay_path in (
                Path(identity.node_key_path).parent / "runtime-relay.cbor",
                state / "runtime-relay.cbor",
                state.parent / "runtime-relay.cbor",
            ):
                if rt_relay_path.is_file():
                    cand = cbor.decode(rt_relay_path.read_bytes())
                    if isinstance(cand, dict) and bytes(cand.get("peer_id", b"")) == peer_id:
                        ours = cand
                        break
    if ours is None:
        raise DynError(D.CERT_INVALID, "local identity is not a signed relay")
    if bytes(ours["node_pubkey"]) != node_pubkey:
        raise DynError(D.CERT_INVALID, "relay node key")
    clock = _now_ms(now_ms)
    trust = TrustStore([root], binding=binding, clock=lambda: clock, max_skew_ms=MAX_SKEW_MS)
    trust.add_control_service((run_dir / "control-service-cert.cbor").read_bytes())
    trust.add_operator(bytes(ours["operator_cert"]))
    pointer = head_source.pointer()
    if not pointer:
        raise DynError(D.RETRY_UNAVAILABLE, "R0 has not published a head")
    try:
        pointed = envelope.verify("head-pointer", pointer, control.body["subject_pubkey"])
    except DynError:
        raise
    if S.binding_of(pointed.body) != binding:
        raise DynError(D.WRONG_RUN, "head pointer binding")
    head = head_source.required_get(pointed.body["head_cid"])
    if head is None:
        raise DynError(D.RETRY_UNAVAILABLE, "committed head unavailable")
    verified_head = envelope.verify(
        "control-head", head, control.body["subject_pubkey"]
    )
    head_body = S.CONTROL_HEAD.decode(verified_head.body_bytes)
    if S.binding_of(head_body) != binding or head_body["seq"] != pointed.body["seq"]:
        raise DynError(
            D.WRONG_RUN if S.binding_of(head_body) != binding else D.RECORD_REJECTED,
            "head binding" if S.binding_of(head_body) != binding else "pointer/head sequence",
        )
    if ids.cid(head) != pointed.body["head_cid"]:
        raise DynError(D.REFUSED_DIGEST, "committed head CID")
    if head_body["time_unix_ms"] > clock + MAX_SKEW_MS:
        raise DynError(D.NOT_YET_VALID, "control head")
    if head_body["time_unix_ms"] < clock - 60_000 - MAX_SKEW_MS:
        raise DynError(D.EXPIRED, "control head")
    crl = head_source.required_get(head_body["crl_cid"])
    if crl is None:
        raise DynError(D.RETRY_UNAVAILABLE, "missing crl closure member")
    trust.install_crl(crl, head_time_unix_ms=head_body["time_unix_ms"])
    trust.verify_role(
        bytes(ours["relay_cert"]),
        node_pubkey=node_pubkey,
        handshake_peer_id=peer_id,
        role="relay",
    )
    peer = _select_peer_record(
        state,
        node_pubkey,
        bytes(ours["peer_record"]),
        identity_existed,
        peer_id,
        binding,
        host,
        port,
    )
    _check_peer_time(peer, clock)
    floor_seq, floor_cid = _read_floor(state)
    if head_body["seq"] < floor_seq:
        raise DynError(D.HEAD_BELOW_FLOOR, "signed head is below the persisted floor")
    if (
        head_body["seq"] == floor_seq
        and floor_cid is not None
        and ids.cid(head) != floor_cid
    ):
        raise DynError(D.REFUSED_DIGEST, "persisted head floor")
    peer_records = {bytes(row["peer_id"]): bytes(row["peer_record"]) for row in rows}
    peer_records[peer_id] = peer.envelope_bytes
    rs_raw = head_source.required_get(head_body["relay_set_cid"])
    if rs_raw is None:
        raise DynError(D.RETRY_UNAVAILABLE, "missing relay-set closure member")
    rs_body = S.RELAY_SET.decode(envelope.open_envelope(rs_raw)["body"])
    if peer_id not in {bytes(e["peer_id"]) for e in rs_body.get("entries", ())}:
        raise DynError(D.RETRY_UNAVAILABLE, "waiting for runtime relay admission in RelaySet")
    # Pack before spawn so a missing closure member never leaves a child.
    packed = bootstrap_bundle(run_dir, head_source, peer_records, followups=True)
    # Sealed relay tier policy with a sealed validator quorum: an expired root-signed source
    # document is carried by a fresh quorum of validator re-issues (mesh.discovery.source_reissue).
    from mesh.discovery import source_reissue
    source_raw, cache = _bootstrap_inputs(
        run_dir, state, root, binding, clock,
        bootstrap_source, bootstrap_cache, bootstrap_deadline_ms,
        reissue=(run_object.body, peer_records, peer_id) if source_reissue.gate(run_object.body) else None,
    )
    if (any('bytes' not in row and head_source.required_get(row['cid']) is None
            for row in cbor.decode(packed)['dependencies']) and source_raw is None):
        raise DynError(D.RETRY_UNAVAILABLE, 'missing pages require original signed native bootstrap source')
    binary = Path(pxp2p_bin)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise DynError(D.REFUSED_STATE, "pxp2p binary missing")
    check_sidecar_binary_for_run_dir(binary, run_dir)
    return _Spec(
        run_dir=run_dir,
        state_dir=state,
        seed=seed,
        peer_id=peer_id,
        node_pubkey=node_pubkey,
        control_pubkey=control.body["subject_pubkey"],
        listen_host=host,
        listen_port=port,
        listen=listen,
        bind_listen=bind_listen,
        dial=f"{listen}/p2p/{_b58(peer_id)}",
        binding=binding,
        peer_records=peer_records,
        capacity_class=peer.body["capacity_class"],
        head_source=head_source,
        pxp2p_bin=binary.resolve(),
        floor_seq=floor_seq,
        floor_cid=floor_cid,
        cancel=None,
        bootstrap_source=source_raw,
        bootstrap_cache=cache,
        bootstrap_deadline_ms=bootstrap_deadline_ms,
    )


def _bootstrap_inputs(run_dir, state, root, binding, clock, source, cache, deadline_ms, reissue=None):
    # Use the shared T6 flag validator; never accept arbitrary native argv.
    try:
        sidecar_flags(source=None, cache=None, deadline_ms=deadline_ms)
    except BootstrapError as exc:
        raise DynError(D.CERT_INVALID, "bootstrap deadline") from exc
    if deadline_ms > (1 << 64) - 1:
        raise DynError(D.CERT_INVALID, "bootstrap deadline")
    if source is None and ((run_dir / "bootstrap-source.cbor").exists()
                           or (run_dir / "bootstrap-source.cbor").is_symlink()):
        source = run_dir / "bootstrap-source.cbor"
    raw = None
    if source is not None:
        raw = _read_nofollow(Path(source).absolute(), 65536)
        stored = None
        floor = state / "bootstrap-source.cbor"
        if floor.exists():
            previous = _read_nofollow(floor, 65536)
            doc = envelope.verify("bootstrap-source", previous, root)
            stored = (doc.body["seq"], previous)
        try:
            document = validate_source_doc(raw, DocCheck(root, clock, stored, binding["run_id"]))
        except DynError as exc:
            from mesh.discovery import source_reissue
            if (reissue is None or exc.status != D.CERT_INVALID
                    or not source_reissue.expired_only(raw, root, clock, binding["run_id"])):
                raise
            # Only the root document's lifetime ended. It is not used and not given to the child.
            # Without a fresh validator quorum this raises RETRY_UNAVAILABLE (alarm, retried).
            reissued = source_reissue.relay_inputs(
                run_dir=run_dir, state=state, root=root, run_object=reissue[0], original_raw=raw,
                now=clock, run_id=binding["run_id"], peer_records=reissue[1], own_peer=reissue[2])
            raw = None
            if cache is None:
                cache = reissued
        else:
            if any(row.role != "relay" for row in document.sources):
                raise DynError(D.ROLE_DENIED, "D8_DISABLED")
            if cache is None:
                cache = state / "bootstrap-cache.json"
    cache = None if cache is None else Path(cache).absolute()
    if cache is not None and (cache.exists() or cache.is_symlink() or raw is None):
        try:
            checked = PeerCache()
            checked.load_peerstore_json(_read_nofollow(cache, 1024 * 1024).decode(), clock)
            for entry in checked.entries():
                if entry.role != "relay":
                    raise DynError(D.ROLE_DENIED, "D8_DISABLED")
                body = envelope.open_envelope(entry.envelope)["_body"]
                if binding["run_id"] not in body.get("run_ids", []):
                    raise DynError(D.WRONG_RUN, "bootstrap cache run")
        except UnicodeError as exc:
            raise DynError(D.REFUSED_STATE, "bootstrap cache encoding") from exc
    return raw, cache


def _same_path(left, right):
    try:
        return os.path.realpath(left) == os.path.realpath(right)
    except OSError:
        return os.fspath(left) == os.fspath(right)


def _process_argv(pid):
    """Read kernel-delimited argv. `ps args` loses boundaries around spaces."""
    if sys.platform.startswith("linux"):
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return os.readlink(f"/proc/{pid}/exe"), [os.fsdecode(v) for v in raw.rstrip(b"\0").split(b"\0")]
    if sys.platform == "darwin":
        # Darwin KERN_PROCARGS2: argc, executable path, padding, NUL argv.
        mib = (ctypes.c_int * 3)(1, 49, pid)
        size = ctypes.c_size_t(1024 * 1024)
        buf = ctypes.create_string_buffer(size.value)
        if ctypes.CDLL(None, use_errno=True).sysctl(mib, 3, buf, ctypes.byref(size), None, 0):
            raise OSError(ctypes.get_errno(), "process argv unavailable")
        raw = buf.raw[:size.value]
        argc = int.from_bytes(raw[:4], sys.byteorder)
        executable, rest = raw[4:].split(b"\0", 1)
        args = rest.lstrip(b"\0").split(b"\0", argc)
        if not 0 < argc <= 4096 or len(args) <= argc:
            raise ValueError("process argv unavailable")
        return os.fsdecode(executable), [os.fsdecode(arg) for arg in args[:argc]]
    raise OSError("kernel argv unavailable on this platform")


def _argv_matches(pid, binary, volume):
    """True only when this PID's executable and --volume token are exact."""
    try:
        executable, args = _process_argv(pid)
    except (OSError, ValueError):
        return False
    try:
        slot = args.index("--volume")
    except ValueError:
        return False
    if slot + 1 >= len(args) or not args or args.count("--volume") != 1:
        return False
    return (_same_path(executable, binary) and _same_path(args[0], binary)
            and _same_path(args[slot + 1], volume))


def _process_birth(pid):
    """Kernel start identity prevents a reused PID from passing stale cleanup."""
    if sys.platform.startswith("linux"):
        raw = Path(f"/proc/{pid}/stat").read_text()
        return raw.rsplit(") ", 1)[1].split()[19]
    if sys.platform == "darwin":
        # libproc PROC_PIDTBSDINFO ends with pbi_start_tvsec / tvusec.
        buf = ctypes.create_string_buffer(136)
        count = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo(
            pid, 3, 0, buf, len(buf)
        )
        if count != len(buf):
            raise OSError("process start identity unavailable")
        return buf.raw[120:136].hex()
    raise OSError("process start identity unavailable on this platform")


def _volume_lock(identity):
    if not isinstance(identity, LocalIdentity):
        raise DynError(D.REFUSED_STATE, "local identity is required")
    state = Path(identity.state_dir).resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(state / "sidecar.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    stream = os.fdopen(fd, "rb")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise DynError(D.REFUSED_STATE, "relay sidecar already running") from exc
    return stream


def _stop_child(proc, timeout):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


def _spawn_child(argv, *, log, cwd, env):
    """One child, new session, log on a regular file. No ops import."""
    stream = Path(log).open("ab")
    try:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise DynError(D.REFUSED_STATE, "process log is not a regular file")
        stream.flush()
        command = [os.fspath(arg) for arg in argv]
        if sys.platform == "darwin":
            return _spawn_darwin(command, stream, cwd, env)
        return subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
            close_fds=True,
            restore_signals=True,
        )
    finally:
        stream.close()


def _spawn_darwin(command, stream, cwd, env):
    reader, writer = os.pipe()
    os.set_inheritable(writer, True)
    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _TRAMPOLINE, str(writer), os.fspath(cwd or ""), *command],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            env=env,
            close_fds=False,
            restore_signals=True,
        )
        os.close(writer)
        writer = -1
        # The helper is an interpreter start: ten seconds of wall clock were not enough on a busy
        # host. Liveness only: a helper that has exited closes the pipe and ends the wait at once.
        end = time.monotonic() + SIDECAR_READY_WAIT_S
        readable = []
        while not readable and time.monotonic() < end:
            readable, _, _ = select.select([reader], [], [], 0.5)
        if not readable:
            raise DynError(D.RETRY_UNAVAILABLE, "pxp2p session setup: no answer from the helper")
        if os.read(reader, 1) != b"1":
            raise DynError(D.REFUSED_STATE, "pxp2p session setup failed")
        return proc
    except BaseException:
        if proc is not None:
            _stop_child(proc, 2)
        raise
    finally:
        if writer >= 0:
            os.close(writer)
        os.close(reader)


def _alive(pid):
    try:
        if sys.platform.startswith("linux"):
            if Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] == "Z":
                return False
        elif sys.platform == "darwin":
            info = ctypes.create_string_buffer(136)
            count = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo(pid, 3, 0, info, len(info))
            if count == len(info) and int.from_bytes(info.raw[4:8], sys.byteorder) == 5:
                return False
            if count == 0:
                # Darwin no longer exposes PROC_PIDTBSDINFO for a zombie.
                # kill(pid, 0) still succeeds until its parent wait()s.
                state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                                       capture_output=True, text=True, timeout=1)
                if state.stdout.strip().startswith("Z"):
                    return False
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# How long a started sidecar may take to write its ready file, and then to serve its first checked
# head. Liveness bounds only: a child that exits is seen at once (its own named status is raised),
# and cancellation ends the wait. They were 20 s and 25 s of wall clock, which a busy host exceeds
# while the sidecar's schema adapter is still starting; they now match that adapter's own bound.
SIDECAR_READY_WAIT_S = 300.0
SIDECAR_SERVING_WAIT_S = 300.0


class _VolumeHead:
    """Checked head persisted by the sidecar before diversity adoption."""

    def __init__(self, head, pointer):
        self.head = head
        self.pointer = pointer


class RelaySidecar:
    """One live pxp2p child and its publication loop."""

    def __init__(self, spec, cancel):
        self.spec = spec
        self.run_dir = spec.run_dir
        self.state_dir = spec.state_dir
        self.peer_id = spec.peer_id
        self.listen = spec.listen
        self.bind_listen = spec.bind_listen
        self.dial = spec.dial
        self.binding = spec.binding
        self.floor_seq = spec.floor_seq
        self.floor_cid = spec.floor_cid
        self._cancel = cancel
        self.proc = None
        self.client = None
        self.api = None
        self.failure = None
        self.publication_error = None
        self.crashed = False
        self.closed = False
        self._published_pointer = None
        self._publication_base_match = False
        self._published_pages = frozenset()
        self._stop_event = threading.Event()
        self._publication_changed = threading.Event()
        self._publish_lock = threading.Lock()
        self._thread = None
        self._result = None
        self._lock = threading.Lock()
        self.publication_stopped_mono = None
        self.signaled_mono = None
        self._volume_lock = None
        # Sealed relay tier policy only (set by launch_relay): a head below the floor
        # means this relay's reader is behind. The publisher then waits for the reader
        # instead of recording a terminal failure. False keeps the base behaviour.
        self.behind_floor_retry = False
        self.on_behind = None
        self.behind_since_mono = None
        self.behind_waits = 0
        self._behind_logged_mono = None
        # Sealed relay_tier_policy.sidecar_admission_gate only: the child is started with
        # `--admission-gate on` and this relay pushes it the verified admitted node keys
        # (`admitted_source`, set by launch_relay). Key absent: no flag, no push, base behaviour.
        self.admission_gate = False
        self.admitted_source = None
        self.admitted_pusher = None

    @property
    def pid(self):
        return None if self.proc is None else self.proc.pid

    def _cancelled(self):
        return self._stop_event.is_set() or (
            self._cancel is not None and self._cancel.is_set()
        )

    def _exit_error(self):
        log = self.state_dir / "process.log"
        if log.exists():
            for line in reversed(log.read_text(errors="replace").splitlines()):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "parallax_exit":
                    try:
                        status = D(event["code"])
                    except (KeyError, TypeError, ValueError):
                        status = D.REFUSED_STATE
                    return DynError(status, "pxp2p: " + str(event.get("detail", "")))
        return DynError(D.REFUSED_STATE, "pxp2p exited without a DynStatus")

    def _note_crash(self):
        if self.crashed or self._stop_event.is_set():
            return
        self.crashed = True
        self.failure = self._exit_error()
        # A refused head stays visible after the child dies.
        if self.publication_error is None:
            self.publication_error = self.failure

    def _wait_file(self, predicate, timeout):
        end = time.monotonic() + timeout
        last = None
        while time.monotonic() < end:
            if self._cancelled():
                raise DynError(D.RETRY_UNAVAILABLE, "cancelled")
            if self.proc.poll() is not None:
                raise self._exit_error()
            try:
                found = predicate()
            except DynError as exc:
                if exc.status != D.RETRY_UNAVAILABLE:
                    raise
                last = exc
                found = None
            except (OSError, json.JSONDecodeError) as exc:
                last = exc
                found = None
            if found:
                return found
            time.sleep(0.05)
        detail = "sidecar deadline" if last is None else f"sidecar deadline ({last})"
        raise DynError(D.RETRY_UNAVAILABLE, detail)

    def _install_volume(self):
        # Identity is last so a failed start cannot look like a lost sequence.
        raw = self.spec.peer_records[self.peer_id]
        peer = envelope.verify("peer-record", raw, self.spec.node_pubkey)
        _private(self.state_dir / "peer-record.cbor", raw)
        _private(self.state_dir / "peer.seq", str(peer.body["seq"]).encode())
        _private(
            self.state_dir / "peer-identity.json",
            json.dumps({"v": 1, "peer_id": self.peer_id.hex()}).encode(),
        )
        from mesh.control import production_policy as _PP
        _inst_root = _PP.resolve_pinned_root_pubkey(self.run_dir, env=os.environ)
        _private(self.state_dir / "root.pub", _inst_root if _inst_root is not None else (self.run_dir / "root.pub").read_bytes())
        _private(
            self.state_dir / "capacity-class", self.spec.capacity_class.encode()
        )
        raw, bodies = bootstrap_material(self.run_dir, self.spec.head_source, self.spec.peer_records, followups=True)
        for row in cbor.decode(raw)['dependencies']:
            if 'bytes' not in row:
                body = bodies.get(row['cid'])
                if body is None:
                    body = self.spec.head_source.required_get(row['cid'])
                if body is None:
                    if (self.spec.bootstrap_source is not None and row['record'] == 'block-state-page'
                            and getattr(self.spec.head_source, 'missing_page_sizes', {}).get(row['cid']) == row['byte_len']):
                        continue  # The native cold B4.5 contact owns this fetch.
                    raise DynError(D.RETRY_UNAVAILABLE, 'bootstrap body unavailable')
                if len(body) != row['byte_len'] or ids.cid(body) != row['cid']:
                    raise DynError(D.REFUSED_DIGEST, 'bootstrap body differs')
                _private(self.state_dir / 'blobs' / row['cid'].hex(), body)
        _private(self.state_dir / "world.cbor", raw)
        (self.state_dir / "ready.json").unlink(missing_ok=True)

    def _reap_stale(self):
        """Reap a previous child of this volume only when the exact PID's argv matches."""
        path = self.state_dir / "sidecar.pid"
        if not path.exists():
            return
        try:
            saved = json.loads(path.read_text())
            pid = saved if type(saved) is int else saved["pid"]
            if type(pid) is not int or pid <= 0 or pid == os.getpid():
                raise ValueError("invalid pid")
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise DynError(D.REFUSED_STATE, "unreadable sidecar.pid") from exc
        if not _alive(pid):
            path.unlink(missing_ok=True)
            return
        if type(saved) is int:
            raise DynError(D.REFUSED_STATE, "live legacy sidecar.pid has no process birth")
        if not _argv_matches(pid, self.spec.pxp2p_bin, self.state_dir):
            raise DynError(D.REFUSED_STATE, "sidecar.pid is not this relay's child")
        birth = _process_birth(pid)
        if isinstance(saved, dict) and saved.get("birth") != birth:
            raise DynError(D.REFUSED_STATE, "sidecar.pid process identity changed")
        os.kill(pid, 15)
        end = time.monotonic() + 2
        while _alive(pid) and time.monotonic() < end:
            time.sleep(0.05)
        if _alive(pid):
            try:
                same = (_argv_matches(pid, self.spec.pxp2p_bin, self.state_dir)
                        and _process_birth(pid) == birth)
            except OSError:
                same = False
            # A zombie, vanished process or reused PID is never signaled again.
            if not same:
                raise DynError(D.REFUSED_STATE, "live sidecar process identity unavailable")
            os.kill(pid, 9)
            end = time.monotonic() + 2
            while _alive(pid) and time.monotonic() < end:
                time.sleep(0.05)
            if _alive(pid):
                raise DynError(D.REFUSED_STATE, "sidecar still alive after SIGKILL")
        path.unlink(missing_ok=True)

    def _write_pid(self):
        _private(self.state_dir / "sidecar.pid", json.dumps({
            "v": 1, "pid": self.proc.pid, "birth": _process_birth(self.proc.pid),
        }).encode())

    def _start(self):
        if self._cancelled():
            raise DynError(D.RETRY_UNAVAILABLE, "cancelled")
        self._reap_stale()
        self._install_volume()
        env = dict(
            os.environ,
            PARALLAX_SCHEMA_PYTHON=sys.executable,
            PARALLAX_SCHEMA_PYTHONPATH=str(REPO),
            RUST_LOG="off",
        )
        max_conns = None
        admission_gate = False
        ro_path = self.spec.run_dir / "run-object.cbor"
        if ro_path.is_file():
            try:
                ro_body = S.RUN_OBJECTS.decode(envelope.open_envelope(ro_path.read_bytes())["body"])
                pol = ro_body.get("relay_tier_policy") if isinstance(ro_body, dict) else None
                if isinstance(pol, dict):
                    if isinstance(pol.get("sidecar_max_connections"), int) and pol["sidecar_max_connections"] >= 64:
                        max_conns = int(pol["sidecar_max_connections"])
                    elif pol.get("classed_admission") is True:
                        max_conns = 4096
                    admission_gate = pol.get("sidecar_admission_gate") is True
            except Exception:
                max_conns = None
        self.admission_gate = admission_gate
        if max_conns is not None:
            env["PARALLAX_P2P_MAX_CONNECTIONS"] = str(max_conns)
            try:
                import resource as _resource
                _soft, _hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
                _want = min(65536, _hard if _hard > 0 else 65536)
                if _soft < _want:
                    _resource.setrlimit(_resource.RLIMIT_NOFILE, (_want, _hard))
            except (OSError, ValueError):
                pass
        else:
            # Base 589306942 parity: do not override sidecar's default 256 connection cap via env.
            env.pop("PARALLAX_P2P_MAX_CONNECTIONS", None)
        source_path = None
        if self.spec.bootstrap_source is not None:
            source_path = self.state_dir / "bootstrap-input.cbor"
            _private(source_path, self.spec.bootstrap_source)
        flags = sidecar_flags(
            source=None if source_path is None else str(source_path),
            cache=None if self.spec.bootstrap_cache is None else str(self.spec.bootstrap_cache),
            deadline_ms=self.spec.bootstrap_deadline_ms,
        )
        self.proc = _spawn_child(
            [
                str(self.spec.pxp2p_bin),
                "--parallax-role",
                "relay",
                "--volume",
                str(self.state_dir),
                "--listen",
                self.bind_listen,
                "--api",
                "127.0.0.1:0",
                "--ready-file",
                str(self.state_dir / "ready.json"),
                *flags,
                "--bootstrap-run-id", self.binding["run_id"],
                # Only from the sealed run object, never from the environment.
                *(("--admission-gate", "on") if admission_gate else ()),
            ],
            log=self.state_dir / "process.log",
            cwd=REPO,
            env=env,
        )
        self.proc.attachment_log = self.state_dir / "process.log"
        self._write_pid()
        try:
            ready = self._wait_file(self._ready, SIDECAR_READY_WAIT_S)
            api = str(ready.get("api", ""))
            if (ready.get("listen") != self.bind_listen
                    or ready.get("peer_id") != _b58(self.peer_id)):
                raise DynError(D.CERT_INVALID, "sidecar listen differs from the certified endpoint")
            try:
                api_host, api_port = api.rsplit(":", 1)
                if api_host != "127.0.0.1" or not 1 <= int(api_port) <= 65535:
                    raise ValueError("non-loopback API")
            except ValueError as exc:
                raise DynError(D.CERT_INVALID, "sidecar API is not loopback") from exc
            self.client = DiscoveryClient(api, timeout=2)
            self.api = api
            # One relay is serving before other operators exist. Diversity adoption
            # can stay false until those relays dial; the signed head is still published.
            served = self._wait_file(self._serving, SIDECAR_SERVING_WAIT_S)
            self._published_pointer = served.pointer
            body = S.CONTROL_HEAD.decode(envelope.open_envelope(served.head)["body"])
            self._commit_floor(body["seq"], ids.cid(served.head))
            self._thread = threading.Thread(
                target=self._publish_loop, name="relay-sidecar-publisher", daemon=True
            )
            self._thread.start()
            if self.admission_gate and callable(self.admitted_source):
                # Without a source nothing is pushed and the child serves only first contact.
                self.admitted_pusher = AdmittedPusher(
                    DiscoveryClient(api, timeout=2), self.admitted_source, stop=self._stop_event).start()
        except BaseException:
            self._note_crash_if_exited()
            raise

    def _note_crash_if_exited(self):
        if self.proc is not None and self.proc.poll() is not None:
            self._note_crash()

    def _ready(self):
        path = self.state_dir / "ready.json"
        if not path.exists() or not path.stat().st_size:
            return None
        return json.loads(path.read_text())

    def _serving(self):
        """Ready when the sidecar has a signature-checked head in its volume.

        The local HTTP head fetch stays ``DIVERSITY_UNMET`` until other
        operators dial. That is not a failed launch: ``published`` means the
        checked candidate is loaded, and ``publish_head`` accepts the next
        signed head. Once ``adopted`` is true the fetched head must match.
        """
        status = self.client.status()
        self._publication_base_match = status.get("publication_base_match") is True
        if not status.get("published"):
            return None
        installed = cbor.decode((self.state_dir / "world.cbor").read_bytes())
        head = installed.get("control_head")
        pointer = installed.get("head_pointer")
        if not isinstance(head, (bytes, bytearray)) or not isinstance(pointer, (bytes, bytearray)):
            return None
        body = S.CONTROL_HEAD.decode(envelope.verify(
            "control-head", head, self.spec.control_pubkey).body_bytes)
        pointed = envelope.verify("head-pointer", pointer, self.spec.control_pubkey).body
        if S.binding_of(body) != self.binding or S.binding_of(pointed) != self.binding:
            raise DynError(D.WRONG_RUN, "served head binding")
        if pointed["head_cid"] != ids.cid(head) or pointed["seq"] != body["seq"]:
            raise DynError(D.REFUSED_DIGEST, "served head/pointer mismatch")
        if status.get("adopted"):
            view = self.client.fetch_control_head()
            if view.head != head or view.pointer != pointer:
                return None
            return view
        return _VolumeHead(bytes(head), bytes(pointer))

    def _commit_floor(self, seq, head_cid):
        if seq < self.floor_seq:
            raise DynError(D.HEAD_BELOW_FLOOR, "refusing to lower the head floor")
        if seq == self.floor_seq and self.floor_cid not in (None, head_cid):
            raise DynError(D.REFUSED_DIGEST, "persisted head floor")
        document = json.dumps(
            {
                "v": 1,
                "seq": seq,
                "head_cid_hex": head_cid.hex(),
                "run_genesis_id": self.binding["run_genesis_id"],
                "lineage_id": self.binding["lineage_id"],
            }
        ).encode()
        _private(self.state_dir / "publication-floor.json", document)
        self.floor_seq = seq
        self.floor_cid = head_cid

    def _behind(self, seq, detail):
        """The reader names a head below the floor: wait for it to catch up.

        Nothing is published and the floor is not touched, so the rollback protection
        stands: no head below the persisted floor is ever handed to the native child by
        this path, and the native child keeps its own floor. The relay's reader is asked
        to fetch and adopt the committed head now; publication resumes when it has.
        """
        now = time.monotonic()
        if self.behind_since_mono is None:
            self.behind_since_mono = now
        self.behind_waits += 1
        self.publication_error = DynError(D.HEAD_BELOW_FLOOR, detail)
        waited = now - self.behind_since_mono
        if self._behind_logged_mono is None or now - self._behind_logged_mono >= 30.0:
            self._behind_logged_mono = now
            if waited >= 30.0:
                _log.error(
                    "SIDECAR_PUBLISH_BEHIND_FLOOR_ALARM head_seq=%s floor_seq=%s waited_s=%.1f "
                    "(reader has not caught up: possible rollback of the head source; "
                    "nothing below the floor is published; still waiting)",
                    seq, self.floor_seq, waited)
            else:
                _log.warning(
                    "SIDECAR_PUBLISH_BEHIND_FLOOR head_seq=%s floor_seq=%s detail=%s "
                    "(waiting for the reader to adopt the committed head)",
                    seq, self.floor_seq, detail)
        nudge = self.on_behind
        if callable(nudge):
            try:
                nudge()
            except Exception:
                pass

    def _publish_once(self):
        # Disk read, bootstrap packing and native submission each compare
        # the CID of the same immutable pages. Share digest arithmetic for
        # this attempt only. The next publication reads the disk again.
        with self._publish_lock, ids.digesting_scope():
            return self._publish_locked()

    def _publish_locked(self):
        if self._cancelled() or self.proc.poll() is not None:
            return
        now = _now_ms(None)
        pending_own = getattr(self, "_pending_own_peer_body", None)
        if isinstance(pending_own, dict):
            try:
                new_seq = self.client.publish_peer_record(pending_own)
                _adopt_published_peer(self.spec, new_seq, now)
                self._pending_own_peer_body = None
                sync0 = getattr(self, "on_peer_sync", None)
                if callable(sync0):
                    sync0(self.spec.peer_records, now, renewed=True)
            except Exception:
                pass
        renewed = bool(_renew_our_peer(self.spec, self.client, now))
        sync = getattr(self, "on_peer_sync", None)
        if callable(sync):
            sync(self.spec.peer_records, now, renewed=renewed)
        if callable(self.spec.sync_peers):
            self.spec.sync_peers(self.spec.peer_records)
        if getattr(self.spec.head_source, 'publishable', True) is False:
            return  # An incoming inventory is not a Python accepted publisher.
        pointer = self.spec.head_source.pointer()
        if not pointer or pointer == self._published_pointer:
            return
        if not _peer_live(self.spec.peer_records[self.peer_id], now):
            raise DynError(D.EXPIRED, "peer record expired")
        if self.behind_floor_retry:
            # Cheap look at the signed pointer before packing a closure that cannot be published.
            try:
                named = envelope.open_envelope(pointer)["_body"]["seq"]
            except (DynError, KeyError, TypeError):
                named = None
            if type(named) is int and named < self.floor_seq:
                self._behind(named, "signed head is below the persisted floor")
                return
        pub_peers = dict(self.spec.peer_records)
        overlay_fn = getattr(self, "peer_record_overlay", None)
        if callable(overlay_fn):
            try:
                ov_peers = overlay_fn() or {}
            except Exception:
                ov_peers = {}
            if ov_peers:
                # Only apply an overlaid peer_record when its role_cert_cids matches the
                # head's committed RelaySet entry for that peer (never mismatch old heads).
                rs_roles = {}
                try:
                    ptr_body = S.HEAD_POINTER.decode(envelope.open_envelope(pointer)["body"])
                    h_raw = self.spec.head_source.required_get(ptr_body["head_cid"])
                    if h_raw is not None:
                        h_body = S.CONTROL_HEAD.decode(envelope.open_envelope(h_raw)["body"])
                        rs_raw = self.spec.head_source.required_get(h_body["relay_set_cid"])
                        if rs_raw is not None:
                            rs_body = envelope.open_envelope(rs_raw)["_body"]
                            rs_roles = {bytes(e["peer_id"]): bytes(e["role_cert_cid"]) for e in rs_body.get("entries", ())}
                except Exception:
                    rs_roles = {}
                for ov_pid, ov_raw in ov_peers.items():
                    if not isinstance(ov_raw, (bytes, bytearray)):
                        continue
                    try:
                        ov_body = envelope.open_envelope(bytes(ov_raw))["_body"]
                    except Exception:
                        continue
                    want_role = rs_roles.get(ov_pid)
                    if want_role is not None and want_role not in ov_body.get("role_cert_cids", ()):
                        continue
                    cur_raw = pub_peers.get(ov_pid)
                    cur_seq = 0
                    cur_matches = False
                    if isinstance(cur_raw, (bytes, bytearray)):
                        try:
                            cur_body = envelope.open_envelope(bytes(cur_raw))["_body"]
                            cur_seq = int(cur_body.get("seq", 0))
                            cur_matches = want_role is None or want_role in cur_body.get("role_cert_cids", ())
                        except Exception:
                            cur_seq = 0
                    if int(ov_body.get("seq", 0)) > cur_seq or not cur_matches:
                        pub_peers[ov_pid] = bytes(ov_raw)
        packed, bodies = bootstrap_material(self.run_dir, self.spec.head_source, pub_peers, followups=True)
        doc = cbor.decode(packed)
        head_body = S.CONTROL_HEAD.decode(
            envelope.open_envelope(doc["control_head"])["body"]
        )
        if S.binding_of(head_body) != self.binding:
            raise DynError(D.WRONG_RUN, "head binding")
        seq = head_body["seq"]
        head_cid = ids.cid(doc["control_head"])
        blobs = []
        pages = set()
        for row in doc['dependencies']:
            raw = row.get('bytes')
            if raw is None:
                raw = bodies.get(row['cid'])
            if raw is None:
                raw = self.spec.head_source.required_get(row['cid'])
            if raw is None:
                raise DynError(D.RETRY_UNAVAILABLE, 'publication body unavailable')
            if ids.cid(raw) != row['cid'] or len(raw) != row['byte_len']:
                raise DynError(D.REFUSED_DIGEST, 'publication body differs')
            if row['record'] == 'block-state-page':
                pages.add(row['cid'])
                if row['cid'] in self._published_pages:
                    continue
            blobs.append((row['cid'], raw))
        if self._cancelled() or self.proc.poll() is not None:
            return
        if seq < self.floor_seq:
            if self.behind_floor_retry:
                self._behind(seq, "signed head is below the persisted floor")
                return
            raise DynError(D.HEAD_BELOW_FLOOR, "signed head is below the persisted floor")
        if seq == self.floor_seq and self.floor_cid not in (None, head_cid):
            raise DynError(D.REFUSED_DIGEST, "persisted head floor")
        # Native validates the full closure from its adopted world plus these
        # bytes. If that world moved or the acknowledgement is lost, the next
        # publication sends all pages until an exact native success is known.
        condition = {'base_head_cid': self.floor_cid} if pages & self._published_pages else {}
        self._published_pages = frozenset()
        try:
            self.client.publish_head(doc["head_pointer"], doc["control_head"], blobs, **condition)
        except (DynError,OSError) as exc:
            if isinstance(exc,DynError) and exc.status == D.HEAD_BELOW_FLOOR:
                # Discovery can adopt a newer complete certified head while
                # this older publication is in flight. Confirm that exact
                # situation through the native adopted API and the same
                # signature/binding checks as startup. A rejection alone is
                # never evidence of succession or a publication acknowledgement.
                if self.client.status().get('adopted'):
                    served = self._serving()
                    if served is not None:
                        current = S.CONTROL_HEAD.decode(envelope.verify(
                            'control-head',served.head,self.spec.control_pubkey).body_bytes)
                        if current['seq'] > seq:
                            self.publication_error = exc
                            # Keep BOTH Python publication markers unchanged.
                            # The runtime's original quorum delivery/acceptor
                            # must catch up before a later publication can ack.
                            return
                if self.behind_floor_retry:
                    # The native child refused this head as below ITS floor and the newer
                    # adoption could not be confirmed at this instant (not yet adopted by
                    # diverse peers during a start, or the served head moved again). The
                    # child served nothing older; the reader has to catch up.
                    self._behind(seq, str(exc))
                    return
                raise
            if isinstance(exc,DynError) and exc.status not in (D.RETRY_UNAVAILABLE,D.UNKNOWN_COMMIT):
                raise
            # A transport timeout can lose the acknowledgement AFTER the
            # original native validator installed this exact signed input.
            # Reconcile with a read; never retry/re-sign/rebudget publication
            # or substitute a different/newer head for the original operation.
            if self._cancelled() or self.proc.poll() is not None:
                raise
            try:
                served = self._serving()
            except Exception:
                raise exc
            if served is None or (served.head,served.pointer) != (doc['control_head'],doc['head_pointer']):
                raise exc
        if self._cancelled():
            return
        self._commit_floor(seq, head_cid)
        if self.peer_id in pub_peers and pub_peers[self.peer_id] != self.spec.peer_records.get(self.peer_id):
            # Our own control-member/relay role_cert_cid just rotated into the published head;
            # sync disk peer-record.cbor + peer.seq as soon as pxp2p promotes candidate -> world.
            ov_body = dict(envelope.open_envelope(pub_peers[self.peer_id])["_body"])
            self._pending_own_peer_body = ov_body
            try:
                new_seq = self.client.publish_peer_record(ov_body)
                _adopt_published_peer(self.spec, new_seq, now)
                self._pending_own_peer_body = None
                if callable(sync):
                    sync(self.spec.peer_records, now, renewed=True)
            except Exception:
                # Candidate head may still be collecting diverse provenance; retried on next tick.
                pass
        self._published_pages = frozenset(pages) if self._publication_base_match else frozenset()
        self._published_pointer = doc['head_pointer']
        self.behind_since_mono = None
        self._behind_logged_mono = None
        return True

    def request_publication(self):
        """Wake the verifier after a durable local head has changed."""
        self._publication_changed.set()

    def _publish_loop(self):
        try:
            while not self._cancelled():
                self._publication_changed.clear()
                if self.proc.poll() is not None:
                    self._note_crash()
                    return
                if self.failure is None:
                    try:
                        if self._publish_once():
                            self.publication_error = None
                    except (DynError, OSError) as exc:
                        self.publication_error = exc
                        # A local delivery timeout/uncertain reply is not a
                        # failed native child. Keep the original signed input
                        # unacknowledged and retry delivery; only actual native
                        # confirmation can advance the publication floor above.
                        # Individual HTTP budgets, signatures and every native
                        # authority/floor check remain unchanged. Credential,
                        # fence, digest and disk-durability refusals stay fatal.
                        if not (isinstance(exc,DynError) and exc.status in
                                (D.RETRY_UNAVAILABLE,D.UNKNOWN_COMMIT)):
                            self.failure = exc
                # A terminal refusal stops publication, while this exact child
                # remains monitored until its owner reaps it or it exits.
                if not self._cancelled():
                    self._publication_changed.wait(0.25)
        finally:
            self.publication_stopped_mono = time.monotonic()

    def _reap_proc(self, timeout_s):
        """Reap this exact child. A stuck wait still ends in SIGKILL of this PID."""
        try:
            _stop_child(self.proc, max(0.1, timeout_s))
        except subprocess.TimeoutExpired:
            if self.proc.poll() is None:
                self.proc.kill()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass

    def stop(self, timeout_s=15, *, propagate_cancel: bool = True):
        """Stop publication, then signal this exact child. A second call is a no-op."""
        with self._lock:
            if self.closed:
                return {
                    "closed": True,
                    "killed_pids": [],
                    "publication_error": None
                    if self.publication_error is None
                    else str(self.publication_error),
                }
            self._stop_event.set()
            self._publication_changed.set()
            if propagate_cancel and self._cancel is not None:
                self._cancel.set()
        # A blocked transport cannot hold shutdown indefinitely. Cancellation
        # prevents its eventual reply from committing a publication floor.
        end = time.monotonic() + max(0.1, timeout_s)
        acquired = self._publish_lock.acquire(timeout=max(0, end - time.monotonic()))
        if acquired:
            self._publish_lock.release()
        if self._thread is not None:
            self._thread.join(timeout=max(0, min(1, end - time.monotonic())))
        else:
            self.publication_stopped_mono = time.monotonic()
        if self.admitted_pusher is not None:
            self.admitted_pusher.join(timeout=max(0, min(1, end - time.monotonic())))
        killed = []
        with self._lock:
            if self.closed:
                return {
                    "closed": True,
                    "killed_pids": [],
                    "publication_error": None
                    if self.publication_error is None
                    else str(self.publication_error),
                }
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.signaled_mono = time.monotonic()
                    killed.append(self.proc.pid)
                self._reap_proc(timeout_s)
            pid_path = self.state_dir / "sidecar.pid"
            if pid_path.exists() and self.proc is not None and not _alive(self.proc.pid):
                # A failed stale-child check owns no new process. Its marker
                # must survive cleanup so a later launch still refuses it.
                saved = json.loads(pid_path.read_text())
                saved_pid = saved if type(saved) is int else saved.get("pid")
                if saved_pid == self.proc.pid:
                    pid_path.unlink()
            publisher_alive = self._thread is not None and self._thread.is_alive()
            self.closed = not publisher_alive
            if self._volume_lock is not None and not publisher_alive:
                self._volume_lock.close()
                self._volume_lock = None
            self._result = {
                "closed": self.closed,
                "killed_pids": killed,
                "publication_error": None
                if self.publication_error is None
                else str(self.publication_error),
            }
            return dict(self._result)


def launch_relay(
    *,
    run_dir,
    identity,
    listener,
    head_source,
    pxp2p_bin,
    cancel=None,
    now_ms=None,
    bootstrap_source=None,
    bootstrap_cache=None,
    bootstrap_deadline_ms=DEFAULT_DEADLINE_MS,
    on_peer_sync=None,
    propagate_cancel_on_error: bool = True,
    behind_floor_retry: bool = False,
    on_behind=None,
    admitted_source=None,
):
    """Start one child, using the run's signed source when present.

    Source/cache paths and the original T6 deadline are passed once to that
    child. A live volume lock refuses duplicate launches. A failed start reaps
    its child and releases the volume; it never switches signing authority.
    """
    _require_listener(listener)
    lock = _volume_lock(identity)
    sidecar = None
    try:
        spec = _prepare(run_dir, identity, listener, head_source, pxp2p_bin, now_ms,
                        bootstrap_source, bootstrap_cache, bootstrap_deadline_ms)
        if cancel is not None and cancel.is_set():
            # Cancellation does not hide a refused artifact.
            raise DynError(D.RETRY_UNAVAILABLE, "cancelled")
        sidecar = RelaySidecar(spec, cancel)
        sidecar.on_peer_sync = on_peer_sync
        sidecar.behind_floor_retry = bool(behind_floor_retry)
        sidecar.on_behind = on_behind
        # Read only when the run seals relay_tier_policy.sidecar_admission_gate: a callable
        # returning the verified admitted rows `(node_pubkey, expires_unix_ms)`.
        sidecar.admitted_source = admitted_source
        sidecar._volume_lock = lock
        sidecar._start()
    except BaseException:
        if sidecar is not None:
            # Default propagate_cancel_on_error=True matches 589306942 parity (T5).
            # Only bounded sealed-policy observer retries pass propagate_cancel_on_error=False.
            sidecar.stop(5, propagate_cancel=bool(propagate_cancel_on_error))
        else:
            lock.close()
        raise
    return sidecar


class _BlobHead:
    """CLI adapter over the existing blob-dir pointer. In-process callers pass the runtime sink."""

    def __init__(self, path):
        self.path = Path(path)
        self._store = None

    def _open(self):
        if self._store is None:
            from mesh.runtime.backbone.dyn_relay.runtime import CIDStore

            self._store = CIDStore(self.path)
        return self._store

    def pointer(self):
        return self._open().pointer()

    def required_get(self, cid):
        return self._open().required_get(cid)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m mesh.runtime.backbone.dyn_relay.sidecar",
        description="Run one production pxp2p sidecar for one relay.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--node-key", type=Path, required=True)
    parser.add_argument("--listen-host", required=True)
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--pxp2p", type=Path, required=True)
    parser.add_argument("--blob-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-source", type=Path)
    parser.add_argument("--bootstrap-cache", type=Path)
    parser.add_argument("--bootstrap-deadline-ms", type=int, default=DEFAULT_DEADLINE_MS)
    args = parser.parse_args(argv)
    side = None
    cancel = threading.Event()

    def _on_term(signum, _frame):
        # SIGTERM does not raise, and the child is in its own session.
        cancel.set()
        raise SystemExit(128 + int(signum))

    previous = signal.signal(signal.SIGTERM, _on_term)
    try:
        side = launch_relay(
            run_dir=args.run_dir,
            identity=LocalIdentity(args.state_dir, args.node_key),
            listener=PublicListener(args.listen_host, args.listen_port),
            head_source=_BlobHead(args.blob_dir),
            pxp2p_bin=args.pxp2p,
            cancel=cancel,
            bootstrap_source=args.bootstrap_source,
            bootstrap_cache=args.bootstrap_cache,
            bootstrap_deadline_ms=args.bootstrap_deadline_ms,
        )
        while side.proc.poll() is None and side.failure is None:
            time.sleep(0.5)
        if side.failure is not None:
            raise side.failure
        # poll() can win the race with the publisher's crash notification.
        # Even exit 0 is unexpected for a long-running relay child.
        raise side._exit_error()
    except DynError as exc:
        print(str(exc), file=sys.stderr)
        return int(exc.status) or 1
    finally:
        signal.signal(signal.SIGTERM, previous)
        if side is not None:
            side.stop(10)


if __name__ == "__main__":
    sys.exit(main())
