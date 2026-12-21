"""Prepare unsigned sign requests, assemble signed envelopes, validate, mint tokens."""
from __future__ import annotations

import ipaddress
import json
import os
import shutil
import stat
import time
from pathlib import Path

from mesh.control import genesis as G
from mesh.control import schema as S
from mesh.data.tiles import CorpusManifest, CorpusMember, CorpusMemberTable
from mesh.discovery.bootstrap import SOURCE_RECORD
from mesh.discovery.records import PARALLAX_PEER_RECORD, _check_multiaddr
from mesh.identity.certificates import (
    ControlServiceCert,
    OperatorCert,
    RoleCert,
    TrustStore,
    _validate_body,
)
from mesh.identity.credentials import JoinToken
from mesh.identity.keys import guard_fixture_key
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError

from .corpus import unsigned_corpus
from .layout import (
    CLASS_ALIASES,
    PRODUCTION_CLASSES,
    TEST_PROFILES,
    ArtifactError,
    RECEIPT_FILE,
    RUN_DIR_FILES,
    STAGE1_LIMITS,
    STAGE1_TIMING,
    TILE_DIR,
)
from . import v2
from .policy import (
    PEER_LIFETIME_MS,
    check_class_policies,
    check_classes,
    check_genesis_model,
    check_hwfirst,
    check_rank,
    check_shape,
    profile_of,
    schema_v2,
    validate_run_object_body,
)

CONTROL_CAPS = ("sign-head", "issue-token", "issue-join-cert")
OPERATOR_CAPS = ("issue-role", "issue-token", "change-membership")
SECRET_FLAGS = (
    "--token",
    "--seed",
    "--root-seed",
    "--root-key",
    "--private-key",
    "--signing-key",
    "--control-seed",
    "--operator-seed",
    "--issuer-seed",
)


def refuse_secret_argv(argv) -> None:
    for arg in argv:
        name = arg.split("=", 1)[0]
        if name in SECRET_FLAGS:
            raise ArtifactError(
                f"refusing secret-bearing argv {name}; pass paths to files, never token/seed bytes"
            )


def _b32(value, name: str) -> bytes:
    if isinstance(value, bytes):
        if len(value) != 32:
            raise ArtifactError(f"{name} must be 32 bytes")
        return value
    if not isinstance(value, str):
        raise ArtifactError(f"{name} must be 32-byte hex")
    raw = value.strip()
    if raw.startswith("0x"):
        raw = raw[2:]
    try:
        out = bytes.fromhex(raw)
    except ValueError as exc:
        raise ArtifactError(f"{name} is not hex") from exc
    if len(out) != 32:
        raise ArtifactError(f"{name} must be 32 bytes")
    return out


def _hex32(value, name: str) -> str:
    if not ids.is_hex32(value):
        raise ArtifactError(f"{name} must be 32 lowercase hex characters")
    return value


_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
# libp2p multiaddr protocol codes accepted by PARALLAX_PEER_RECORD (B3.1.2).
_MA_PROTO = {
    "ip4": (4, "ip4"),
    "ip6": (41, "ip6"),
    "tcp": (6, "port"),
    "udp": (273, "port"),
    "quic": (460, "empty"),
    "quic-v1": (461, "empty"),
    "p2p": (421, "p2p"),
}


def _uvarint(value: int) -> bytes:
    if type(value) is not int or value < 0:
        raise ArtifactError("multiaddr protocol code")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _b58decode(text: str) -> bytes:
    if not text or any(ch not in _B58 for ch in text):
        raise ArtifactError("multiaddr p2p peer id is not base58")
    number = 0
    for ch in text:
        number = number * 58 + _B58.index(ch)
    raw = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    pad = 0
    for ch in text:
        if ch != "1":
            break
        pad += 1
    return b"\x00" * pad + raw


def _as_multiaddr(value, name: str) -> bytes:
    """Binary multiaddr. Text ``/ip4/.../tcp/<port>`` is parsed, never UTF-8 stored."""
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    elif isinstance(value, str):
        if not value.startswith("/") or value.endswith("/") or "//" in value:
            raise ArtifactError(f"{name} must be a binary multiaddr or /protocol text")
        parts = value.split("/")
        index = 1
        raw_out = bytearray()
        while index < len(parts):
            proto = parts[index]
            index += 1
            if proto == "p2p-circuit":
                raise ArtifactError("p2p-circuit is not a Stage 1 multiaddr")
            spec = _MA_PROTO.get(proto)
            if spec is None:
                raise ArtifactError(f"{name} unsupported multiaddr protocol {proto!r}")
            code, kind = spec
            raw_out += _uvarint(code)
            if kind == "empty":
                continue
            if index >= len(parts):
                raise ArtifactError(f"{name} multiaddr truncated")
            arg = parts[index]
            index += 1
            if kind == "ip4":
                try:
                    addr = ipaddress.IPv4Address(arg)
                except ValueError as exc:
                    raise ArtifactError(f"{name} ip4 address") from exc
                raw_out += addr.packed
            elif kind == "ip6":
                if "%" in arg:
                    raise ArtifactError(f"{name} ipv6 zone is not a Stage 1 multiaddr")
                try:
                    addr = ipaddress.IPv6Address(arg)
                except ValueError as exc:
                    raise ArtifactError(f"{name} ip6 address") from exc
                raw_out += addr.packed
            elif kind == "port":
                if not arg.isdigit():
                    raise ArtifactError(f"{name} port")
                port = int(arg)
                if str(port) != arg or not 0 <= port <= 65535:
                    raise ArtifactError(f"{name} port")
                raw_out += port.to_bytes(2, "big")
            else:
                peer = _b58decode(arg)
                if len(peer) != 38:
                    raise ArtifactError(f"{name} p2p peer id")
                raw_out += _uvarint(len(peer))
                raw_out += peer
        raw = bytes(raw_out)
    else:
        raise ArtifactError(f"{name} must be a binary multiaddr or /protocol text")
    try:
        _check_multiaddr(raw)
    except DynError as exc:
        raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
    return raw


def _endpoint_list(values, name: str) -> list[dict]:
    if not isinstance(values, list) or not values:
        raise ArtifactError(f"{name} required")
    converted = []
    for ep in values:
        if not isinstance(ep, dict) or "multiaddr" not in ep:
            raise ArtifactError(f"{name} multiaddr required")
        item = dict(ep)
        item["multiaddr"] = _as_multiaddr(item["multiaddr"], f"{name} multiaddr")
        converted.append(item)
    return converted


def _eligible_genesis_digests(packages) -> list[bytes]:
    eligible = [p["digest"] for p in packages if p.get("valid_from_token") == 0]
    if not eligible:
        raise ArtifactError("no relay package is valid at genesis (valid_from_token == 0)")
    return eligible


def _relay_package_digest(spec: dict, relay: dict) -> bytes:
    """Package advertised at genesis. Future valid_from_token values are ineligible."""
    eligible = _eligible_genesis_digests(spec["packages"])
    chosen = relay.get("package_digest")
    if chosen is None:
        if len(eligible) != 1:
            raise ArtifactError(
                "multiple packages are valid at genesis; set relays[].package_digest "
                "to one with valid_from_token == 0"
            )
        return eligible[0]
    if chosen not in eligible:
        raise ArtifactError(
            "relay package_digest is not valid at genesis (valid_from_token == 0)",
            status="REFUSED_POLICY",
        )
    return chosen


def _refuse_unvalidated_policy(ro: dict) -> dict:
    """Do not mint against a RunObject the installed schema has not accepted."""
    versioned = schema_v2()
    try:
        if versioned is not None:
            return versioned(ro)
        return S.RUN_OBJECT.validate(ro)
    except DynError as exc:
        pending = versioned is None and ro.get("rank_count") == 1
        raise ArtifactError(
            "refusing token: versioned RunObject policy is not accepted",
            incomplete=pending,
            status=getattr(exc.status, "name", None),
        ) from exc
    except ArtifactError:
        raise


def _write_excl(path: Path, data: bytes, mode: int = 0o644) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, mode)
    except FileExistsError as exc:
        raise ArtifactError(f"refusing to overwrite existing path: {path}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _write_if_absent(path: Path, data: bytes, mode: int = 0o644) -> None:
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ArtifactError(f"existing {path.name} differs from newly prepared bytes")
        return
    _write_excl(path, data, mode)


def read_pubkey(path: Path) -> bytes:
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ArtifactError(f"node public key unreadable: {path.name}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactError("node public key must be a regular file")
        data = os.read(fd, 33)
    finally:
        os.close(fd)
    if len(data) != 32:
        raise ArtifactError("node public key must be exactly 32 raw bytes (not node.key)")
    return data


def read_seed(path: Path) -> bytes:
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ArtifactError("issuer key cannot be opened") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ArtifactError("issuer key must be a private regular file (mode 0600)")
        data = os.read(fd, 33)
    finally:
        os.close(fd)
    if len(data) != 32:
        raise ArtifactError("issuer key must be 32 raw seed bytes")
    return data


def load_spec(path: Path) -> dict:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ArtifactError("spec must be a JSON object")
    return normalize_spec(raw)


def hwfirst_template_path() -> Path:
    return Path(__file__).resolve().with_name("hwfirst-spec.json")


def load_hwfirst_template(path: Path | None = None) -> dict:
    path = Path(path) if path is not None else hwfirst_template_path()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or raw.get("kind") != "hwfirst-spec" or raw.get("hwfirst") is not True:
        raise ArtifactError("hwfirst template must be kind=hwfirst-spec with hwfirst=true")
    if raw.get("execution_profile") != "production" or raw.get("shape") != "fine3_f7168_k10":
        raise ArtifactError("hwfirst template must bind production fine3_f7168_k10")
    return raw


def _copy_json(value):
    return json.loads(json.dumps(value))


def _fill_hex_id(spec: dict, key: str) -> None:
    current = spec.get(key)
    if current in (None, "", "UNBOUND"):
        spec[key] = os.urandom(16).hex()


def author_hwfirst(
    *,
    template: dict | None = None,
    identities: dict,
    overlay: dict | None = None,
    now_ms: int | None = None,
) -> dict:
    """Materialize the production first-run spec. No root seed is used or stored."""
    spec = _copy_json(template if template is not None else load_hwfirst_template())
    overlay = dict(overlay or {})
    if not isinstance(identities, dict):
        raise ArtifactError("hwfirst identities must be a JSON object")
    clock = now_ms if now_ms is not None else overlay.get("now_ms")
    if type(clock) is not int or clock < 0:
        raise ArtifactError("now_ms must be a uint")
    for key in ("root_pubkey", "operator_pubkey", "control_service_pubkey"):
        if identities.get(key) in (None, "", "UNBOUND"):
            raise ArtifactError(f"hwfirst identities.{key} is required")
        spec[key] = identities[key]
    spec["operator_id"] = identities.get("operator_id") or spec.get("operator_id") or "parallax"
    nodes = identities.get("nodes") or identities.get("relays")
    if not isinstance(nodes, list) or len(nodes) != 3:
        raise ArtifactError("hwfirst identities must include three node public keys")
    relays = spec.get("relays")
    if not isinstance(relays, list) or len(relays) != 3:
        raise ArtifactError("hwfirst template must list three relays")
    for relay, node in zip(relays, nodes):
        if not isinstance(node, dict):
            raise ArtifactError("hwfirst node identity must be a map")
        pubkey = node.get("pubkey", node.get("node_pubkey"))
        if pubkey in (None, "", "UNBOUND"):
            raise ArtifactError("hwfirst node public key is required")
        relay["node_pubkey"] = pubkey
        if node.get("node_volume"):
            relay["node_volume"] = node["node_volume"]
        elif not relay.get("node_volume"):
            relay["node_volume"] = ""
    for key, value in overlay.items():
        if key in ("class_policies", "relays", "corpus", "genesis_model", "now_ms"):
            continue
        spec[key] = value
    if "relays" in overlay:
        spec["relays"] = overlay["relays"]
        for relay, node in zip(spec["relays"], nodes):
            if not relay.get("node_pubkey"):
                relay["node_pubkey"] = node.get("pubkey", node.get("node_pubkey"))
            if node.get("node_volume") and not relay.get("node_volume"):
                relay["node_volume"] = node["node_volume"]
    if "class_policies" in overlay:
        policies = dict(spec.get("class_policies") or {})
        for name, row in overlay["class_policies"].items():
            if not isinstance(row, dict):
                raise ArtifactError(f"overlay class_policies.{name} must be a map")
            base = dict(policies.get(name) or {})
            if row.get("status") != "UNBOUND":
                base.pop("status", None)
            merged = dict(base)
            merged.update(row)
            for key, value in list(merged.items()):
                if value == "UNBOUND" and key != "status":
                    raise ArtifactError(f"hwfirst class_policies.{name}.{key} is UNBOUND", incomplete=True)
            merged.pop("status", None)
            policies[name] = merged
        spec["class_policies"] = policies
    if "corpus" in overlay:
        corpus = dict(spec.get("corpus") or {})
        corpus.update(overlay["corpus"])
        if corpus.get("members"):
            corpus.pop("status", None)
        spec["corpus"] = corpus
    if "genesis_model" in overlay:
        spec["genesis_model"] = overlay["genesis_model"]
    if spec.get("packages") in (None, "UNBOUND", []):
        raise ArtifactError("hwfirst packages digest is UNBOUND", incomplete=True)
    if spec.get("source_digest") in (None, "", "UNBOUND"):
        raise ArtifactError("hwfirst source_digest is UNBOUND", incomplete=True)
    if spec.get("attachment") in (None, "UNBOUND") or not isinstance(spec.get("attachment"), dict):
        raise ArtifactError("hwfirst attachment.blob_dir and attachment.pxp2p_bin are required")
    if spec.get("genesis_seed") in (None, "", "UNBOUND"):
        raise ArtifactError("hwfirst genesis_seed is required")
    _fill_hex_id(spec, "run_genesis_id")
    _fill_hex_id(spec, "run_id")
    _fill_hex_id(spec, "lineage_id")
    _fill_hex_id(spec, "cluster_id")
    spec["created_unix_ms"] = spec.get("created_unix_ms") if type(spec.get("created_unix_ms")) is int else clock
    spec["now_ms"] = clock
    spec["peer_time_unix_ms"] = clock
    spec["peer_expiry_unix_ms"] = clock + PEER_LIFETIME_MS
    spec["source_expiry_unix_ms"] = clock + 24 * 60 * 60 * 1000
    spec["cert_not_before_unix_ms"] = clock - 1000
    spec["cert_not_after_unix_ms"] = clock + 7 * 86_400_000
    spec["role_not_before_unix_ms"] = spec["cert_not_before_unix_ms"]
    spec["role_not_after_unix_ms"] = spec["cert_not_after_unix_ms"]
    if spec.get("execution_profile") not in (None, "production"):
        raise ArtifactError("hwfirst execution_profile must be production")
    spec["hwfirst"] = True
    spec["execution_profile"] = "production"
    spec["rank_count"] = 1
    spec["allowed_capacity_classes"] = ["spark-gb10-128", "m5max-128"]
    spec["shape"] = "fine3_f7168_k10"
    spec.setdefault("owner_capacity", {"status": "UNBOUND", "owner_eligible": False})
    normalized = normalize_spec(_copy_json(spec))
    spec["etcd_cluster_id"] = normalized["etcd_cluster_id"]
    spec["etcd_bootstrap"] = normalized["etcd_bootstrap"]
    return spec


def write_hwfirst_spec(spec: dict, out: Path) -> Path:
    """Write the JSON spec. No private keys. Refuses to overwrite."""
    out = Path(out)
    _write_excl(out, (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode())
    return out


def normalize_spec(raw: dict) -> dict:
    spec = dict(raw)
    for key in ("run_genesis_id", "run_id", "lineage_id", "cluster_id"):
        spec[key] = _hex32(spec.get(key), key)
    if spec.get("genesis_nonce") is not None:
        spec["genesis_nonce"] = _hex32(spec.get("genesis_nonce"), "genesis_nonce")
    if spec.get("run_mode") is not None:
        rm = str(spec["run_mode"])
        if rm not in S.GENESIS_RUN_MODES:
            raise ArtifactError(f"run_mode must be one of {S.GENESIS_RUN_MODES}, got {rm!r}")
        spec["run_mode"] = rm
    if spec.get("production_launch") is True:
        if spec.get("run_mode") not in (None, "production"):
            raise ArtifactError("production_launch=True conflicts with run_mode != 'production'")
        spec["run_mode"] = "production"
        if not spec.get("genesis_nonce"):
            spec["genesis_nonce"] = os.urandom(16).hex()
            spec["run_genesis_id"] = S.compute_bound_run_genesis_id(
                run_mode="production",
                genesis_nonce=spec["genesis_nonce"],
                run_id=spec["run_id"],
                lineage_id=spec["lineage_id"],
            )
    elif spec.get("genesis_nonce") is not None:
        spec["run_mode"] = spec.get("run_mode") or "proof"
    if spec.get("genesis_nonce") is not None:
        expected_rgid = S.compute_bound_run_genesis_id(
            run_mode=spec["run_mode"],
            genesis_nonce=spec["genesis_nonce"],
            run_id=spec["run_id"],
            lineage_id=spec["lineage_id"],
        )
        if spec["run_genesis_id"] != expected_rgid:
            raise ArtifactError(
                f"run_genesis_id {spec['run_genesis_id']!r} does not match genesis_nonce/run_mode={spec['run_mode']!r} binding"
            )
    etcd_id = spec.get("etcd_cluster_id")
    if spec.get("hwfirst") is True and etcd_id in (None, "", "UNBOUND"):
        spec["etcd_cluster_id"] = "UNBOUND"
    elif not isinstance(etcd_id, str) or not etcd_id:
        raise ArtifactError("etcd_cluster_id is required")
    for key in ("created_unix_ms", "now_ms", "cert_not_before_unix_ms", "cert_not_after_unix_ms",
                "role_not_before_unix_ms", "role_not_after_unix_ms", "peer_time_unix_ms",
                "peer_expiry_unix_ms"):
        if type(spec.get(key)) is not int or spec[key] < 0:
            raise ArtifactError(f"{key} must be a uint")
    for key in ("root_pubkey", "control_service_pubkey", "operator_pubkey", "genesis_seed"):
        spec[key] = _b32(spec.get(key), key)
    if spec.get("source_digest") is not None:
        spec["source_digest"] = _b32(spec["source_digest"], "source_digest")
    spec["operator_id"] = spec.get("operator_id")
    if not isinstance(spec["operator_id"], str):
        raise ArtifactError("operator_id is required")
    classes = check_classes(spec.get("allowed_capacity_classes") or [])
    spec["allowed_capacity_classes"] = classes
    profile = profile_of(classes)
    spec["profile"] = profile
    if type(spec.get("rank_count")) is not int:
        raise ArtifactError("rank_count is required")
    check_rank(profile, spec["rank_count"])
    execution = spec.get("execution_profile")
    if profile == "production":
        if execution is None:
            execution = "production"
        if execution not in ("production", "cpu", "sim"):
            raise ArtifactError(f"unknown execution_profile {execution!r}")
        spec["execution_profile"] = execution
    elif execution is not None:
        raise ArtifactError(
            "execution_profile belongs on the two production classes, not a cpu/sim class set"
        )
    check_shape(profile, spec)
    geo = spec.get("geometry")
    if not isinstance(geo, dict):
        raise ArtifactError("geometry is required")
    packages = []
    for entry in spec.get("packages") or []:
        if not isinstance(entry, dict):
            raise ArtifactError("packages[] must be maps")
        packages.append(
            {"digest": _b32(entry.get("digest"), "packages[].digest"),
             "valid_from_token": int(entry.get("valid_from_token", 0))}
        )
    if not packages:
        raise ArtifactError("packages must contain at least one digest")
    spec["packages"] = cbor.sorted_iarray(packages, ("digest",))
    relays = spec.get("relays")
    if not isinstance(relays, list) or len(relays) < 3:
        raise ArtifactError("at least three relays are required")
    out_relays = []
    for i, row in enumerate(relays):
        if not isinstance(row, dict):
            raise ArtifactError("relay entries must be maps")
        relay = dict(row)
        relay["node_pubkey"] = _b32(relay.get("node_pubkey"), f"relays[{i}].node_pubkey")
        if relay.get("capacity_class") not in classes:
            raise ArtifactError("relay capacity_class is not in allowed_capacity_classes")
        if not isinstance(relay.get("region"), str) or not relay["region"]:
            raise ArtifactError("relay region is required")
        if type(relay.get("voter")) is not bool:
            raise ArtifactError("relay voter flag is required")
        if type(relay.get("capacity_slots")) is not int or type(relay.get("capacity_bps")) is not int:
            raise ArtifactError("relay capacity_slots and capacity_bps are required")
        addrs = relay.get("multiaddrs")
        if not isinstance(addrs, list) or not addrs:
            raise ArtifactError("relay multiaddrs are required")
        relay["multiaddrs"] = [_as_multiaddr(a, f"relays[{i}].multiaddrs") for a in addrs]
        if "package_digest" in relay and relay["package_digest"] is not None:
            relay["package_digest"] = _b32(relay["package_digest"], f"relays[{i}].package_digest")
        if "public_endpoints" in relay:
            relay["public_endpoints"] = _endpoint_list(
                relay["public_endpoints"], f"relays[{i}].public_endpoints"
            )
        if relay.get("failure_domain") is not None:
            domain = relay["failure_domain"]
            if not isinstance(domain, str) or not domain:
                raise ArtifactError(f"relays[{i}].failure_domain must be a nonempty label")
            relay["failure_domain"] = domain
        if relay["voter"]:
            for field in ("peer_urls", "client_urls"):
                if not isinstance(relay.get(field), list) or not relay[field]:
                    raise ArtifactError(f"voter {field} required")
            ets = relay.get("etcd_endpoints")
            if not ets:
                raise ArtifactError("voter etcd_endpoints required")
            relay["etcd_endpoints"] = _endpoint_list(ets, f"relays[{i}].etcd_endpoints")
        out_relays.append(relay)
    spec["relays"] = out_relays
    voters = [r for r in out_relays if r["voter"]]
    if not (3 <= len(voters) <= 6):
        raise ArtifactError("initial voters must be 3..6")
    if profile == "production" and set(classes) != set(PRODUCTION_CLASSES):
        raise ArtifactError(
            "v2 allowed_capacity_classes must be exactly spark-gb10-128 and m5max-128"
        )
    if spec.get("source_expiry_unix_ms") is not None and (
        type(spec["source_expiry_unix_ms"]) is not int or spec["source_expiry_unix_ms"] < 0
    ):
        raise ArtifactError("source_expiry_unix_ms must be a uint")
    corpus = spec.get("corpus")
    if "canon_corpus" in spec and spec["canon_corpus"] is not None:
        if not isinstance(corpus, dict):
            corpus = {"seq_len": 4096, "tile_tokens": 65536, "part_tokens": 65536, "members": []}
        else:
            corpus = {
                "seq_len": int(corpus.get("seq_len", 4096)),
                "tile_tokens": int(corpus.get("tile_tokens", 65536)),
                "part_tokens": int(corpus.get("part_tokens", 65536)),
                "members": [],
            }
        spec["corpus"] = corpus
    else:
        if not isinstance(corpus, dict):
            raise ArtifactError("corpus is required")
        for key in ("seq_len", "tile_tokens", "part_tokens"):
            if type(corpus.get(key)) is not int or corpus[key] < 1:
                raise ArtifactError(f"corpus.{key} must be a positive uint")
        members = corpus.get("members")
        if not isinstance(members, list) or not members:
            raise ArtifactError("corpus.members is required")
        cleaned = []
        for m in members:
            cleaned.append(
                {"name": m["name"], "path": str(m["path"]), "n_tokens": int(m["n_tokens"])}
            )
        spec["corpus"] = dict(corpus, members=cleaned)
    att = spec.get("attachment")
    if not isinstance(att, dict) or not att.get("blob_dir") or not att.get("pxp2p_bin"):
        raise ArtifactError("attachment.blob_dir and attachment.pxp2p_bin are required")
    spec["attachment"] = {"blob_dir": str(att["blob_dir"]), "pxp2p_bin": str(att["pxp2p_bin"])}
    spec.setdefault("norm_max", 100.0)
    spec.setdefault("timing", dict(STAGE1_TIMING))
    spec.setdefault("limits", dict(STAGE1_LIMITS))
    spec["token_issuer_kids"] = cbor.sorted_set([ids.kid(spec["control_service_pubkey"])])
    spec["operator_caps"] = cbor.sorted_set(list(spec.get("operator_caps") or OPERATOR_CAPS))
    spec["control_caps"] = cbor.sorted_set(list(spec.get("control_caps") or CONTROL_CAPS))
    if 'bootstrap_contributors' in spec:
        try:
            auth = S.BOOTSTRAP_CONTRIBUTORS.validate(spec['bootstrap_contributors'])
            if not v2.is_v2_spec(spec) or S.binding_of(auth) != S.binding_of(spec):
                raise ArtifactError('bootstrap authorization requires exact v2 run/lineage')
        except DynError as exc:
            raise ArtifactError(str(exc)) from exc
    if spec.get("hwfirst") is True:
        spec["hwfirst"] = True
        spec["class_policies"] = check_class_policies(spec)
        spec["genesis_model"] = check_genesis_model(spec.get("genesis_model"))
        if spec.get("network_policy") is not None and not isinstance(spec.get("network_policy"), dict):
            raise ArtifactError("network_policy must be a map")
        trainers = spec.get("trainers")
        if trainers is not None:
            if not isinstance(trainers, list):
                raise ArtifactError("trainers must be a list")
            spec["trainers"] = trainers
        check_hwfirst(spec)
    return spec


def spec_bytes(spec: dict) -> bytes:
    return cbor.encode(_spec_for_cbor(spec))


def _spec_for_cbor(spec: dict) -> dict:
    relays = []
    for row in spec["relays"]:
        item = {
            "node_pubkey": row["node_pubkey"],
            "region": row["region"],
            "capacity_class": row["capacity_class"],
            "voter": row["voter"],
            "capacity_slots": row["capacity_slots"],
            "capacity_bps": row["capacity_bps"],
            "multiaddrs": row["multiaddrs"],
            "discovery_port": int(row.get("discovery_port", 0)),
            "node_volume": str(row.get("node_volume", "")),
        }
        if row.get("package_digest") is not None:
            item["package_digest"] = row["package_digest"]
        if "public_endpoints" in row:
            item["public_endpoints"] = row["public_endpoints"]
        if row.get("failure_domain") is not None:
            item["failure_domain"] = row["failure_domain"]
        if row["voter"]:
            item["peer_urls"] = list(row["peer_urls"])
            item["client_urls"] = list(row["client_urls"])
            item["etcd_endpoints"] = row["etcd_endpoints"]
        relays.append(item)
    out = {
        "v": 1,
        "profile": spec["profile"],
        "run_genesis_id": spec["run_genesis_id"],
        "run_id": spec["run_id"],
        "lineage_id": spec["lineage_id"],
        "cluster_id": spec["cluster_id"],
        "etcd_cluster_id": spec["etcd_cluster_id"],
        "created_unix_ms": spec["created_unix_ms"],
        "now_ms": spec["now_ms"],
        "root_pubkey": spec["root_pubkey"],
        "control_service_pubkey": spec["control_service_pubkey"],
        "operator_pubkey": spec["operator_pubkey"],
        "operator_id": spec["operator_id"],
        "operator_caps": spec["operator_caps"],
        "control_caps": spec["control_caps"],
        "allowed_capacity_classes": cbor.sorted_set(list(spec["allowed_capacity_classes"])),
        "rank_count": spec["rank_count"],
        "geometry": dict(spec["geometry"]),
        "packages": spec["packages"],
        "genesis_seed": spec["genesis_seed"],
        "timing": dict(spec["timing"]),
        "limits": dict(spec["limits"]),
        "token_issuer_kids": spec["token_issuer_kids"],
        "cert_not_before_unix_ms": spec["cert_not_before_unix_ms"],
        "cert_not_after_unix_ms": spec["cert_not_after_unix_ms"],
        "role_not_before_unix_ms": spec["role_not_before_unix_ms"],
        "role_not_after_unix_ms": spec["role_not_after_unix_ms"],
        "peer_time_unix_ms": spec["peer_time_unix_ms"],
        "peer_expiry_unix_ms": spec["peer_expiry_unix_ms"],
        "relays": relays,
        "corpus": {
            "seq_len": spec["corpus"]["seq_len"],
            "tile_tokens": spec["corpus"]["tile_tokens"],
            "part_tokens": spec["corpus"]["part_tokens"],
            "members": [
                {"name": m["name"], "path": m["path"], "n_tokens": m["n_tokens"]}
                for m in spec["corpus"]["members"]
            ],
        },
        "attachment": dict(spec["attachment"]),
    }
    nm = spec["norm_max"]
    out["norm_max"] = bytes(nm) if isinstance(nm, (bytes, bytearray)) else cbor.f64be(float(nm))
    if spec.get("shape"):
        out["shape"] = spec["shape"]
    if spec.get("execution_profile"):
        out["execution_profile"] = spec["execution_profile"]
    if spec.get("source_digest"):
        out["source_digest"] = spec["source_digest"]
    if spec.get("source_expiry_unix_ms") is not None:
        out["source_expiry_unix_ms"] = spec["source_expiry_unix_ms"]
    if spec.get("hwfirst") is True:
        out["hwfirst"] = True
    if spec.get("class_policies") is not None:
        out["class_policies"] = spec["class_policies"]
    if spec.get("genesis_model") is not None:
        out["genesis_model"] = spec["genesis_model"]
    if spec.get("network_policy") is not None:
        out["network_policy"] = spec["network_policy"]
    if spec.get("trainers") is not None:
        out["trainers"] = spec["trainers"]
    if spec.get("owner_capacity") is not None:
        out["owner_capacity"] = spec["owner_capacity"]
    for optional in ("etcd_bootstrap", "class_evidence", "recipe_components"):
        if spec.get(optional) is not None:
            out[optional] = spec[optional]
    for optional in ("m_min", "reserve", "residency_caps", "lead_fleet_tokens",
                     "lead_young_tokens", "lead_young_inc_tokens", "admission_source", "cpu_qualification_hidden",
                     "state_paging", "cpu_execution", "cpu_ownership", "cpu_lifecycle", "bootstrap_contributors",
                     "optimized_recipe", "ordered_reductions", "join_transport", "native_owner_layout", "max_nodes",
                     "native_exports_cid", "native_export_inventory_path", "native_export_objects_dir", "native_capability_v4", "native_training_recipe_raw",
                     "native_initialization", "native_input_completion", "native_faa_paging", "native_faa_seed", "native_departure",
                     "canon_corpus", "data_source", "trunk_authority", "legacy_trunk_home", "native_lr_schedule",
                     "credential_validity", "validator_quorum", "open_admission",
                     "learner_tier", "ownership_epochs", "relay_tier_policy", "attestation", "release_pins", "learner_protection",
                     "transport_security", "update_guards", "scale_profile", "native_kernels", "production_launch", "proof_run", "join_cert_max_lifetime_ms", "genesis_nonce", "run_mode"):
        if optional in spec:
            out[optional] = spec[optional]
    return out


def _file_id(req_id: str) -> str:
    return req_id.replace(":", "--")


def _request_path(work: Path, req_id: str) -> Path:
    return work / "pending" / f"{_file_id(req_id)}.request.cbor"


def _signed_path(work: Path, req_id: str) -> Path:
    return work / "signed" / f"{_file_id(req_id)}.cbor"


def _emit_request(work: Path, *, req_id: str, record: str, signer_role: str, signer_pubkey: bytes, body) -> dict:
    body_bytes = body if isinstance(body, (bytes, bytearray)) else cbor.encode(body)
    body_bytes = bytes(body_bytes)
    cbor.check(body_bytes)
    req = {
        "v": 1,
        "id": req_id,
        "record": record,
        "signer_role": signer_role,
        "signer_pubkey": bytes(signer_pubkey),
        "signer_key_id": ids.kid(signer_pubkey),
        "body": body_bytes,
        "body_sha256": ids.sha256(body_bytes),
        "preimage_sha256": ids.sha256(envelope.preimage(record, body_bytes)),
    }
    data = cbor.encode(req)
    pending, signed = _request_path(work, req_id), _signed_path(work, req_id)
    if signed.exists():
        env = signed.read_bytes()
        ver = envelope.verify(record, env, signer_pubkey)
        if ver.body_bytes != body_bytes:
            raise ArtifactError(f"signed {req_id} does not match newly prepared body")
        return req
    _write_if_absent(pending, data)
    return req


def _load_request(path: Path) -> dict:
    return cbor.decode(path.read_bytes())


def pending_requests(work: Path) -> list[dict]:
    work = Path(work)
    rows = []
    pending = work / "pending"
    if pending.is_dir():
        for path in sorted(pending.glob("*.request.cbor")):
            rows.append(_load_request(path))
    return rows


def ingest_signed(work: Path) -> None:
    """Treat operator-placed signed/<id>.cbor files as completed requests."""
    for req in pending_requests(work):
        path = _signed_path(work, req["id"])
        if path.is_file():
            accept_signature(work, req["id"], path.read_bytes())


def _catalog_path(work: Path) -> Path:
    return work / "requests.cbor"


def _save_catalog(work: Path, requests: list[dict]) -> None:
    rows = [
        {k: r[k] for k in ("v", "id", "record", "signer_role", "signer_key_id", "body_sha256", "preimage_sha256")}
        for r in sorted(requests, key=lambda r: r["id"])
    ]
    data = cbor.encode(rows)
    path = _catalog_path(work)
    if path.exists():
        path.write_bytes(data)
    else:
        _write_excl(path, data)


def _signed(work: Path, req_id: str) -> bytes | None:
    path = _signed_path(work, req_id)
    return path.read_bytes() if path.is_file() else None


def _binding(spec: dict) -> dict:
    return {
        "run_genesis_id": spec["run_genesis_id"],
        "run_id": spec["run_id"],
        "lineage_id": spec["lineage_id"],
    }


def _peer_hex(pubkey: bytes) -> str:
    return ids.peer_id(pubkey).hex()


def _role_ids(spec: dict) -> list[tuple[str, dict, str]]:
    rows = []
    for relay in spec["relays"]:
        peer = _peer_hex(relay["node_pubkey"])
        rows.append((f"role-cert:{peer}:relay", relay, "relay"))
        if relay["voter"]:
            rows.append((f"role-cert:{peer}:control-member", relay, "control-member"))
            rows.append((f"role-cert:{peer}:head-signer", relay, "head-signer"))
    return rows


def _assign_serials(spec: dict) -> dict[tuple[str, str], int]:
    serials = {}
    n = 1
    for req_id, relay, role in _role_ids(spec):
        serials[( _peer_hex(relay["node_pubkey"]), role)] = n
        n += 1
    return serials


def _members(spec: dict) -> list[CorpusMember]:
    return [
        CorpusMember(m["name"], Path(m["path"]), m["n_tokens"])
        for m in spec["corpus"]["members"]
    ]


def _route(spec: dict) -> list[dict]:
    return S.route_spec(1, [(d, "0", [0]) for d in S.DOMAINS])


def _run_object_map(spec: dict, route: list[dict], corpus_cid: bytes | None) -> dict:
    rcid, rdig = S.route_map_commitments(route)
    body = {
        "v": 1,
        **_binding(spec),
        "protocol_version_min": 1,
        "protocol_version_max": 1,
        "domain_version": 1,
        "geometry": dict(spec["geometry"]),
        "packages": spec["packages"],
        "norm_max": cbor.f64be(float(spec["norm_max"])) if not isinstance(spec["norm_max"], (bytes, bytearray)) else spec["norm_max"],
        "admission_policy": "token-v1",
        "allowed_capacity_classes": cbor.sorted_set(list(spec["allowed_capacity_classes"])),
        "token_issuer_kids": spec["token_issuer_kids"],
        "rank_count": spec["rank_count"],
        "weight_mode": "equal-node",
        "quorum_f_num": 1,
        "quorum_f_den": 2,
        "w_min": 1,
        "max_outstanding_ranges": 2,
        "young_outstanding_ranges": 1,
        "probation_windows": 1800,
        "abandon_budget_ppm": 5000,
        "max_range_tokens": 64000000,
        "max_part_tokens": 1000000,
        "replay_window_keys": 256,
        "max_parts_per_range": 60,
        "archive_reserve_keys": 8,
        "retained_head_window": 64,
        "route_generation": 1,
        "route_map_cid": rcid,
        "route_map_digest": rdig,
        "owner_policy": "ss-10",
        "capability_policy": "class-caps",
        "durability_mode": "two-copy",
        "diversity_mode": "operator",
        "timing": dict(spec["timing"]),
        "limits": dict(spec["limits"]),
        "selection": {},
        "rendezvous_enabled": False,
        "failpoints": False,
        "genesis_seed": spec["genesis_seed"],
    }
    if corpus_cid is not None:
        body["corpus_manifest_cid"] = corpus_cid
    for optional in ("m_min", "reserve", "residency_caps", "lead_fleet_tokens",
                     "lead_young_tokens", "lead_young_inc_tokens"):
        if optional in spec:
            body[optional] = spec[optional]
    return body


def prepare(spec: dict, work: Path) -> list[dict]:
    """Emit the next unsigned sign-request wave. Returns currently pending requests."""
    work = Path(work)
    spec = normalize_spec(spec)
    work.mkdir(parents=True, exist_ok=True)
    _write_if_absent(work / "spec.cbor", spec_bytes(spec))
    ingest_signed(work)
    guard_fixture_key(spec["root_pubkey"], "root")
    guard_fixture_key(spec["operator_pubkey"], "operator")
    guard_fixture_key(spec["control_service_pubkey"], "control-service")
    _write_if_absent(work / "public" / "root.pub", spec["root_pubkey"])
    _write_if_absent(work / "public" / "operator.pub", spec["operator_pubkey"])
    _write_if_absent(work / "public" / "control.pub", spec["control_service_pubkey"])

    is_canon = bool(spec.get("canon_corpus"))
    unsigned = None
    if not is_canon:
        corpus = spec["corpus"]
        unsigned = unsigned_corpus(
            _members(spec),
            _binding(spec),
            seq_len=corpus["seq_len"],
            tile_tokens=corpus["tile_tokens"],
            part_tokens=corpus["part_tokens"],
            output_dir=work,
        )
        tiles = unsigned.manifest_body["tiles"]
        entries = unsigned.member_entries
        _write_if_absent(work / "tiles-index.cbor", cbor.encode({"tiles": tiles, "members": entries}))

    emitted: list[dict] = []
    op_body = dict(
        OperatorCert(
            1,
            spec["operator_id"],
            spec["operator_pubkey"],
            tuple(spec["operator_caps"]),
            spec["cert_not_before_unix_ms"],
            spec["cert_not_after_unix_ms"],
        ).body()
    )
    op_body["caps"] = cbor.sorted_set(list(op_body["caps"]))
    _validate_body("operator-cert", op_body)
    emitted.append(_emit_request(
        work, req_id="operator-cert", record="operator-cert", signer_role="root",
        signer_pubkey=spec["root_pubkey"], body=op_body,
    ))
    cs_body = dict(
        ControlServiceCert(
            2,
            spec["lineage_id"],
            spec["control_service_pubkey"],
            tuple(spec["control_caps"]),
            spec["cert_not_before_unix_ms"],
            spec["cert_not_after_unix_ms"],
        ).body()
    )
    cs_body["caps"] = cbor.sorted_set(list(cs_body["caps"]))
    _validate_body("control-service-cert", cs_body)
    emitted.append(_emit_request(
        work, req_id="control-service-cert", record="control-service-cert", signer_role="root",
        signer_pubkey=spec["root_pubkey"], body=cs_body,
    ))
    serials = _assign_serials(spec)
    for req_id, relay, role in _role_ids(spec):
        body = dict(
            RoleCert(
                serials[(_peer_hex(relay["node_pubkey"]), role)],
                spec["operator_id"],
                relay["node_pubkey"],
                ids.peer_id(relay["node_pubkey"]),
                role,
                spec["run_id"],
                spec["role_not_before_unix_ms"],
                spec["role_not_after_unix_ms"],
            ).body()
        )
        _validate_body("role-cert", body)
        emitted.append(_emit_request(
            work, req_id=req_id, record="role-cert", signer_role="operator",
            signer_pubkey=spec["operator_pubkey"], body=body,
        ))
    if v2.is_v2_spec(spec):
        emitted.append(_emit_request(
            work, req_id="bootstrap-source", record=SOURCE_RECORD, signer_role="root",
            signer_pubkey=spec["root_pubkey"], body=v2.source_recipe(spec)["body"],
        ))
    if 'bootstrap_contributors' in spec:
        emitted.append(_emit_request(work, req_id='bootstrap-contributors', record='bootstrap-contributors',
            signer_role='root', signer_pubkey=spec['root_pubkey'],
            body=S.BOOTSTRAP_CONTRIBUTORS.encode(spec['bootstrap_contributors'])))
    _save_catalog(work, emitted)

    cs_env = _signed(work, "control-service-cert")
    op_env = _signed(work, "operator-cert")
    if cs_env is None or op_env is None or any(
        _signed(work, req_id) is None for req_id, _, _ in _role_ids(spec)
    ) or ('bootstrap_contributors' in spec and _signed(work, 'bootstrap-contributors') is None):
        return pending_requests(work)

    # Wave 2
    if v2.is_v2_spec(spec) and 'admission_source' in spec:
        emitted.append(_emit_request(work, req_id='admission-asn', record='admission-asn',
            signer_role='operator', signer_pubkey=spec['operator_pubkey'],
            body=v2.admission_asn_body(spec, op_env)))
    use_v3_genesis = bool(spec.get("genesis_nonce") or spec.get("production_launch") is True)
    cg_payload: dict = {
        "v": 3 if use_v3_genesis else (2 if 'bootstrap_contributors' in spec else 1),
        "run_genesis_id": spec["run_genesis_id"],
        "run_id": spec["run_id"],
        "cluster_id": spec["cluster_id"],
        "lineage_id": spec["lineage_id"],
        "etcd_cluster_id": spec["etcd_cluster_id"],
        "initial_voters": cbor.sorted_set(
            [ids.peer_id(r["node_pubkey"]) for r in spec["relays"] if r["voter"]]
        ),
        "control_service_cert_cid": ids.cid(cs_env),
        "created_unix_ms": spec["created_unix_ms"],
        **(dict(bootstrap_contributors_cid=ids.cid(_signed(work, 'bootstrap-contributors')))
            if 'bootstrap_contributors' in spec else {}),
    }
    if use_v3_genesis:
        cg_payload["run_mode"] = str(spec["run_mode"])
        cg_payload["genesis_nonce"] = str(spec["genesis_nonce"])
    cg = S.CLUSTER_GENESIS.validate(cg_payload)
    emitted.append(_emit_request(
        work, req_id="cluster-genesis", record="cluster-genesis", signer_role="root",
        signer_pubkey=spec["root_pubkey"], body=S.CLUSTER_GENESIS.encode(cg),
    ))
    for relay in spec["relays"]:
        peer = ids.peer_id(relay["node_pubkey"])
        relay_cert = _signed(work, f"role-cert:{peer.hex()}:relay")
        peer_body = {
            "v": 1,
            "peer_id": peer,
            "node_pubkey": relay["node_pubkey"],
            "seq": 1,
            "expiry_unix_ms": spec["peer_expiry_unix_ms"],
            "time_unix_ms": spec["peer_time_unix_ms"],
            "roles": cbor.sorted_set(["relay"]),
            "role_cert_cids": [ids.cid(relay_cert)],
            "multiaddrs": relay["multiaddrs"],
            "protocol_version": 1,
            "package_digest": _relay_package_digest(spec, relay),
            "run_ids": cbor.sorted_set([spec["run_id"]]),
            "region": relay["region"],
            "capacity_class": relay["capacity_class"],
            "load_ppm": 0,
        }
        if set(peer_body["roles"]) != {"relay"}:
            raise ArtifactError("relay peer-record roles")
        try:
            PARALLAX_PEER_RECORD.validate(peer_body)
        except DynError as exc:
            raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
        emitted.append(_emit_request(
            work, req_id=f"peer-record:{peer.hex()}", record="peer-record", signer_role="node",
            signer_pubkey=relay["node_pubkey"], body=peer_body,
        ))
    if not is_canon:
        emitted.append(_emit_request(
            work, req_id="corpus-manifest", record="corpus-manifest", signer_role="control-service",
            signer_pubkey=spec["control_service_pubkey"], body=unsigned.manifest_body,
        ))
    if v2.is_v2_spec(spec):
        emitted.append(_emit_request(
            work, req_id="crl", record="crl", signer_role="control-service",
            signer_pubkey=spec["control_service_pubkey"], body=v2.crl_body(spec),
        ))
    _save_catalog(work, emitted)

    cg_env = _signed(work, "cluster-genesis")
    man_env = None if is_canon else _signed(work, "corpus-manifest")
    peer_ok = all(_signed(work, f"peer-record:{ids.peer_id(r['node_pubkey']).hex()}") for r in spec["relays"])
    asn_env = _signed(work, 'admission-asn') if 'admission_source' in spec else None
    if cg_env is None or (not is_canon and man_env is None) or not peer_ok or ('admission_source' in spec and asn_env is None):
        return pending_requests(work)

    if not is_canon:
        manifest = CorpusManifest(man_env, spec["control_service_pubkey"])
        try:
            table_body = unsigned.member_table_body(manifest)
        except DynError as exc:
            raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
        emitted.append(_emit_request(
            work, req_id="corpus-member-table", record="corpus-member-table",
            signer_role="control-service", signer_pubkey=spec["control_service_pubkey"], body=table_body,
        ))
    route = _route(spec)
    _write_if_absent(work / "route-spec.cbor", cbor.encode(route))
    if v2.is_v2_spec(spec):
        ro, extras = v2.build_run_object(spec, route, None if is_canon else ids.cid(man_env),
            admission_asn_env=asn_env, operator_certificate=op_env,
            bootstrap_contributors_env=_signed(work, 'bootstrap-contributors') if 'bootstrap_contributors' in spec else None)
        for name, data in extras.items():
            _write_if_absent(work / name, data)
    else:
        ro = _run_object_map(spec, route, None if is_canon else ids.cid(man_env))
    try:
        ro = validate_run_object_body(ro, profile=spec["profile"])
        body_for_sign = ro
    except ArtifactError as exc:
        if not exc.incomplete:
            raise
        body_for_sign = ro
        _write_if_absent(work / "v2-pending.txt", b"v2 RunObject validation pending schema\n")
    emitted.append(_emit_request(
        work, req_id="run-object", record="run-object", signer_role="control-service",
        signer_pubkey=spec["control_service_pubkey"], body=body_for_sign,
    ))
    # Relay-set after peer records and certs.
    rs_entries = []
    for relay in spec["relays"]:
        peer = ids.peer_id(relay["node_pubkey"])
        peer_env = _signed(work, f"peer-record:{peer.hex()}")
        relay_cert = _signed(work, f"role-cert:{peer.hex()}:relay")
        peer_open = envelope.open_envelope(peer_env)["_body"]
        op_open = envelope.open_envelope(op_env)["_body"]
        endpoints = relay.get("public_endpoints")
        if not endpoints:
            endpoints = [
                dict(family="public", service="bulk", transport="tcp", multiaddr=a)
                for a in peer_open["multiaddrs"]
            ]
        entry = dict(
            v=1,
            relay_id=peer.hex(),
            peer_id=peer,
            role_cert_cid=ids.cid(relay_cert),
            certificates=cbor.sorted_set([ids.cid(relay_cert), ids.cid(op_env)]),
            operator_id=op_open["operator_id"],
            region=peer_open["region"],
            failure_domain=str(relay.get("failure_domain") or peer.hex()),
            public_endpoints=endpoints,
            configured_backend_network_ids=cbor.sorted_set([]),
            capacity_slots=relay["capacity_slots"],
            capacity_bps=relay["capacity_bps"],
            package_digest=peer_open["package_digest"],
            protocols=cbor.sorted_set(["/parallax/kad/1.0.0"]),
            status="active",
            term=1,
            peer_seq=peer_open["seq"],
        )
        rs_entries.append(entry)
    rs_body = S.RELAY_SET.encode({
        "v": 1,
        **S.binding_of(_binding(spec)),
        "set_seq": 1,
        "entries": cbor.sorted_iarray(rs_entries, ("peer_id",)),
    })
    emitted.append(_emit_request(
        work, req_id="relay-set", record="relay-set", signer_role="control-service",
        signer_pubkey=spec["control_service_pubkey"], body=rs_body,
    ))
    _save_catalog(work, emitted)
    return pending_requests(work)


def load_work_spec(work: Path) -> dict:
    work = Path(work)
    raw = cbor.decode((work / "spec.cbor").read_bytes())
    # Reconstruct a spec dict with the fields prepare expects.
    return raw


def accept_signature(work: Path, req_id: str, data: bytes) -> bytes:
    work = Path(work)
    req_path = _request_path(work, req_id)
    if not req_path.is_file():
        raise ArtifactError(f"no pending request {req_id}")
    req = _load_request(req_path)
    payload = bytes(data)
    if len(payload) == 64:
        env = cbor.encode({
            "v": envelope.ENVELOPE_V,
            "alg": envelope.ALG,
            "signer_key_id": req["signer_key_id"],
            "body": req["body"],
            "sig": payload,
        })
    else:
        env = payload
    ver = envelope.verify(req["record"], env, req["signer_pubkey"])
    if ver.body_bytes != req["body"]:
        raise ArtifactError("signed body does not match prepared canonical bytes")
    if ver.signer_pubkey != req["signer_pubkey"]:
        raise ArtifactError("signer public key does not match the prepared request")
    if req["record"] == SOURCE_RECORD:
        _accept_bootstrap_source(work, req, env)
    _write_if_absent(_signed_path(work, req_id), env)
    req_path.unlink()
    return env


def _accept_bootstrap_source(work: Path, req: dict, env: bytes) -> None:
    """Offline image-root check. A refresh work dir carries source-check.cbor instead of spec.cbor."""
    signature = cbor.decode(env)["sig"]
    check_path = work / "source-check.cbor"
    if check_path.is_file():
        meta = cbor.decode(check_path.read_bytes())
        spec = {
            "root_pubkey": meta["root_pubkey"],
            "now_ms": meta["now_ms"],
            "run_id": meta["run_id"],
        }
        stored = (meta["stored_seq"], meta["stored_env"])
        v2.accept_prepared_source(spec, req["body"], signature, stored=stored, now_ms=meta["now_ms"])
        return
    spec = load_work_spec(work)
    v2.accept_prepared_source(spec, req["body"], signature, stored=None)


def _check_role_cert(cert_env: bytes, *, operator, row: dict, role: str, run_id: str, now_ms: int):
    cert = envelope.verify("role-cert", cert_env, operator.body["subject_pubkey"])
    _validate_body("role-cert", cert.body)
    body = cert.body
    if body["role"] != role:
        raise ArtifactError(f"{role} cert role mismatch")
    if body["subject_pubkey"] != row["node_pubkey"] or body["subject_peer_id"] != row["peer_id"]:
        raise ArtifactError(f"{role} cert subject mismatch")
    if body["operator_id"] != operator.body["operator_id"]:
        raise ArtifactError(f"{role} cert operator_id mismatch")
    if body["run_id"] not in ("*", run_id):
        raise ArtifactError(f"{role} cert run_id does not bind this run")
    if not (body["not_before_unix_ms"] <= now_ms <= body["not_after_unix_ms"]):
        raise ArtifactError(f"{role} cert outside validity window", status="EXPIRED")
    return cert


def _relay_rows(spec: dict, work: Path) -> list[dict]:
    op_env = _signed(work, "operator-cert")
    rows = []
    for relay in spec["relays"]:
        peer = ids.peer_id(relay["node_pubkey"])
        row = {
            "peer_id": peer,
            "node_pubkey": relay["node_pubkey"],
            "operator_cert": op_env,
            "relay_cert": _signed(work, f"role-cert:{peer.hex()}:relay"),
            "peer_record": _signed(work, f"peer-record:{peer.hex()}"),
        }
        if relay["voter"]:
            row["control_member_cert"] = _signed(work, f"role-cert:{peer.hex()}:control-member")
            row["head_signer_certs"] = [_signed(work, f"role-cert:{peer.hex()}:head-signer")]
            row["peer_urls"] = list(relay["peer_urls"])
            row["client_urls"] = list(relay["client_urls"])
            row["etcd_endpoints"] = relay["etcd_endpoints"]
        else:
            row["head_signer_certs"] = []
        rows.append(row)
    return cbor.sorted_iarray(rows, ("peer_id",))


def assemble(work: Path, out: Path) -> dict:
    work, out = Path(work), Path(out)
    ingest_signed(work)
    pending = pending_requests(work)
    if pending:
        raise ArtifactError(
            "unsigned requests remain: " + ",".join(r["id"] for r in pending)
        )
    spec = load_work_spec(work)
    if out.exists():
        raise ArtifactError(f"refusing to overwrite existing path: {out}")
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        raise ArtifactError(f"refusing to overwrite existing path: {staging}")
    staging.mkdir(parents=True)

    def put(name: str, data: bytes):
        (staging / name).write_bytes(data)

    put("root.pub", spec["root_pubkey"])
    put("control-service-cert.cbor", _signed(work, "control-service-cert"))
    put("cluster-genesis.cbor", _signed(work, "cluster-genesis"))
    put("run-object.cbor", _signed(work, "run-object"))
    put("route-spec.cbor", (work / "route-spec.cbor").read_bytes())
    put("initial-relay-set.cbor", _signed(work, "relay-set"))
    is_canon = bool(spec.get("canon_corpus"))
    if is_canon:
        cc_spec = spec["canon_corpus"]
        if isinstance(cc_spec, dict) and cc_spec.get("signed_manifest_path"):
            cm_bytes = Path(cc_spec["signed_manifest_path"]).read_bytes()
        elif isinstance(cc_spec, dict) and cc_spec.get("signed_manifest_hex"):
            cm_bytes = bytes.fromhex(cc_spec["signed_manifest_hex"])
        else:
            raise ArtifactError("canon_corpus spec requires signed_manifest_path or signed_manifest_hex")
        put("canon-manifest.cbor", cm_bytes)
    else:
        put("corpus-manifest.cbor", _signed(work, "corpus-manifest"))
        put("corpus-member-table.cbor", _signed(work, "corpus-member-table"))
    if v2.is_v2_spec(spec):
        for name in v2.PREPARED_V2_FILES:
            put(name, (work / name).read_bytes())
        put("bootstrap-source.cbor", _signed(work, "bootstrap-source"))
        put("crl.cbor", _signed(work, "crl"))
        if 'admission_source' in spec:
            put('admission-asn.cbor', _signed(work, 'admission-asn'))
        if 'bootstrap_contributors' in spec:
            put('bootstrap-contributors.cbor', _signed(work, 'bootstrap-contributors'))
        if spec.get('native_export_inventory_path'):
            inv_bytes = Path(spec['native_export_inventory_path']).read_bytes()
            if 'native_exports_cid' in spec:
                expected_inv = spec['native_exports_cid']
                if isinstance(expected_inv, str):
                    expected_inv = bytes.fromhex(expected_inv)
                if ids.cid(inv_bytes) != expected_inv:
                    raise ArtifactError('native_export_inventory_path CID differs from native_exports_cid')
            put('native-export-inventory.cbor', inv_bytes)
            if spec.get('native_export_objects_dir'):
                obj_src = Path(spec['native_export_objects_dir'])
                exp_dst = staging / 'native-exports'
                exp_dst.mkdir(exist_ok=True)
                inv_doc = cbor.decode(inv_bytes)
                for entry in list(inv_doc.get('exports', ())) + list(inv_doc.get('class_templates', ())):
                    rcid = entry['cid']
                    raw_root = (obj_src / rcid.hex()).read_bytes()
                    if ids.cid(raw_root) != rcid:
                        raise ArtifactError('native export root CID mismatch during ceremony assembly')
                    (exp_dst / rcid.hex()).write_bytes(raw_root)
    rows = _relay_rows(spec, work)
    put("relays.cbor", cbor.encode(rows))
    voters = [r for r in rows if "control_member_cert" in r]
    put("voters.cbor", cbor.encode(cbor.sorted_iarray(voters, ("peer_id",))))
    if not is_canon:
        tile_src = work / TILE_DIR
        tile_dst = staging / TILE_DIR
        tile_dst.mkdir()
        if tile_src.is_dir():
            for path in tile_src.glob("*.bin"):
                (tile_dst / path.name).write_bytes(path.read_bytes())
    attachment = {
        "blob_dir": spec["attachment"]["blob_dir"],
        "pxp2p_bin": spec["attachment"]["pxp2p_bin"],
        "relays": [
            {
                "index": i,
                "peer_id": ids.peer_id(r["node_pubkey"]).hex(),
                "node_volume": str(r.get("node_volume", "")),
                "discovery_port": int(r.get("discovery_port", 0)),
            }
            for i, r in enumerate(spec["relays"])
        ],
    }
    (staging / "attachment.json").write_text(json.dumps(attachment, sort_keys=True, indent=2) + "\n")
    hashes = _hash_bundle(staging, spec)
    (staging / RECEIPT_FILE).write_bytes(cbor.encode(hashes))
    try:
        if v2.is_v2_spec(spec):
            root = spec["root_pubkey"]
            route = cbor.decode((staging / "route-spec.cbor").read_bytes())
            plan = v2.open_plan(
                staging, root, (staging / "run-object.cbor").read_bytes(), route,
                (staging / "cluster-genesis.cbor").read_bytes(),
                (staging / "control-service-cert.cbor").read_bytes(),
                spec["now_ms"],
            )
            if is_canon:
                from mesh.data.canon_authority_state import CanonManifestStore
                manifest = CanonManifestStore(
                    (staging / "canon-manifest.cbor").read_bytes(),
                    plan.control_service_pubkey,
                    plan.run_object,
                    require_initial_pin=True,
                )
                table_bytes = None
            else:
                manifest = CorpusManifest(
                    (staging / "corpus-manifest.cbor").read_bytes(), plan.control_service_pubkey,
                )
                table_bytes = (staging / "corpus-member-table.cbor").read_bytes()
            for name, data in v2.policy_and_closure(
                staging, plan, manifest, table_bytes,
            ).items():
                (staging / name).write_bytes(data)
            (staging / RECEIPT_FILE).write_bytes(cbor.encode(_hash_bundle(staging, spec)))
        report = validate_run_dir(staging, now_ms=spec["now_ms"], seq_len=spec["corpus"]["seq_len"])
        os.replace(staging, out)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    report["run_dir"] = str(out)
    return report


def _hash_bundle(run: Path, spec: dict | None = None) -> dict:
    files = {}
    for name in RUN_DIR_FILES + v2.V2_FILES + ('admission-asn.cbor', 'canon-manifest.cbor'):
        path = run / name
        if path.is_file():
            files[name] = ids.sha256(path.read_bytes())
    tiles = {}
    tile_dir = run / TILE_DIR
    if tile_dir.is_dir():
        for path in sorted(tile_dir.glob("*.bin")):
            tiles[path.name] = ids.sha256(path.read_bytes())
    out = {"v": 1, "files": files, "tiles": tiles}
    if spec:
        if spec.get("source_digest"):
            out["source_digest"] = spec["source_digest"]
        out["package_digests"] = [p["digest"] for p in spec["packages"]]
        if spec.get("shape"):
            out["shape"] = spec["shape"]
        out["profile"] = spec.get("profile", "")
    return out


def validate_run_dir(run_dir: Path, *, now_ms: int, seq_len: int | None = None, check_genesis_peers: bool = True) -> dict:
    run = Path(run_dir)
    is_canon_dir = (run / "canon-manifest.cbor").is_file() and not (run / "corpus-manifest.cbor").is_file()
    required_files = [
        name for name in RUN_DIR_FILES
        if not (is_canon_dir and name in ("corpus-manifest.cbor", "corpus-member-table.cbor"))
    ]
    missing = [name for name in required_files if not (run / name).is_file()]
    if missing:
        raise ArtifactError("absent required artifact: " + ",".join(missing))
    root = (run / "root.pub").read_bytes()
    if len(root) != 32:
        raise ArtifactError("root.pub must be 32 raw bytes")
    guard_fixture_key(root, "root")
    ro_env = (run / "run-object.cbor").read_bytes()
    route = cbor.decode((run / "route-spec.cbor").read_bytes())
    cg_env = (run / "cluster-genesis.cbor").read_bytes()
    cs_env = (run / "control-service-cert.cbor").read_bytes()
    version = _peek_run_version(root, ro_env, cs_env)
    if version == 2:
        missing_v2 = [name for name in v2.V2_FILES if not (run / name).is_file()]
        if missing_v2:
            raise ArtifactError("absent required artifact: " + ",".join(missing_v2))
    v2_pending = False
    plan = None
    try:
        if version == 2:
            plan = v2.open_plan(run, root, ro_env, route, cg_env, cs_env, now_ms)
        else:
            plan = G.verify_plan(
                ro_env, route, root_pubkey=root, cluster_genesis_env=cg_env,
                control_service_cert_env=cs_env, now_ms=now_ms,
            )
        ro = plan.run_object
        control_pub = plan.control_service_pubkey
        cg = plan.cluster_genesis
    except ArtifactError:
        raise
    except Exception as exc:
        if version == 2:
            status = getattr(getattr(exc, "status", None), "name", None)
            raise ArtifactError(str(exc), status=status) from exc
        cs = envelope.verify("control-service-cert", cs_env, root)
        opened = envelope.verify("run-object", ro_env, cs.body["subject_pubkey"])
        ro = opened.body
        if ro.get("rank_count") == 1 and schema_v2() is None:
            v2_pending = True
            control_pub = cs.body["subject_pubkey"]
            cg = S.CLUSTER_GENESIS.decode(
                envelope.verify("cluster-genesis", cg_env, root).body_bytes
            )
        else:
            status = getattr(getattr(exc, "status", None), "name", None)
            raise ArtifactError(str(exc), status=status) from exc

    classes = check_classes(ro["allowed_capacity_classes"])
    profile = profile_of(classes)
    check_rank(profile, ro["rank_count"])

    # Chain / caps / expiry already enforced for genesis/control by verify_plan when not pending.
    op_rows = cbor.decode((run / "relays.cbor").read_bytes())
    cbor.check_iarray(op_rows, ("peer_id",))
    rs_env = (run / "initial-relay-set.cbor").read_bytes()
    initial = S.RELAY_SET.decode(envelope.verify("relay-set", rs_env, control_pub).body_bytes)
    if any(initial[k] != ro[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
        raise ArtifactError("RelaySet binding does not match RunObject", status="WRONG_RUN")
    if initial["set_seq"] != 1:
        raise ArtifactError("initial RelaySet set_seq must be 1")
    entry_ids = [e["peer_id"] for e in initial["entries"]]
    if set(r["peer_id"] for r in op_rows) != set(entry_ids):
        raise ArtifactError("relays.cbor peer ids do not match RelaySet entries")
    voters = cbor.decode((run / "voters.cbor").read_bytes())
    cbor.check_iarray(voters, ("peer_id",))
    voter_ids = [v["peer_id"] for v in voters]
    if set(voter_ids) != set(cg["initial_voters"]):
        raise ArtifactError("voters.cbor differs from ClusterGenesis.initial_voters")
    if not set(voter_ids).issubset(set(entry_ids)):
        raise ArtifactError("voters are not a subset of RelaySet entries")
    now = now_ms
    by_peer = {r["peer_id"]: r for r in op_rows}
    for entry in initial["entries"]:
        row = by_peer[entry["peer_id"]]
        if ids.cid(row["relay_cert"]) != entry["role_cert_cid"]:
            raise ArtifactError("RelaySet role_cert_cid does not match relays.cbor")
        closed = {ids.cid(row["relay_cert"]), ids.cid(row["operator_cert"])}
        if not closed.issubset(set(entry["certificates"])):
            raise ArtifactError("RelaySet certificates do not close on relay/operator certs")
    for row in op_rows:
        if row["peer_id"] != ids.peer_id(row["node_pubkey"]):
            raise ArtifactError("relay peer_id does not match node public key")
        op = envelope.verify("operator-cert", row["operator_cert"], root)
        _validate_body("operator-cert", op.body)
        if "issue-role" not in op.body["caps"]:
            raise ArtifactError("operator cert lacks issue-role")
        if not (op.body["not_before_unix_ms"] <= now <= op.body["not_after_unix_ms"]):
            raise ArtifactError("operator cert outside validity window", status="EXPIRED")
        _check_role_cert(
            row["relay_cert"], operator=op, row=row, role="relay",
            run_id=ro["run_id"], now_ms=now,
        )
        peer = envelope.verify("peer-record", row["peer_record"], row["node_pubkey"])
        try:
            PARALLAX_PEER_RECORD.validate(peer.body)
        except DynError as exc:
            raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
        if peer.body["peer_id"] != row["peer_id"]:
            raise ArtifactError("peer-record identity mismatch")
        eligible = {p["digest"] for p in ro["packages"] if p.get("valid_from_token") == 0}
        if peer.body["package_digest"] not in eligible:
            raise ArtifactError(
                "peer-record package is not valid at genesis (valid_from_token == 0)",
                status="REFUSED_POLICY",
            )
        if peer.body["capacity_class"] not in classes:
            raise ArtifactError("peer-record class is not allowed by run")
        if ro["run_id"] not in peer.body["run_ids"]:
            raise ArtifactError("peer-record run_ids does not include this run")
        if ids.cid(row["relay_cert"]) not in peer.body["role_cert_cids"]:
            raise ArtifactError("peer-record role_cert_cids does not include relay cert")
    for v in voters:
        op = envelope.verify("operator-cert", v["operator_cert"], root)
        _check_role_cert(
            v["control_member_cert"], operator=op, row=v, role="control-member",
            run_id=ro["run_id"], now_ms=now,
        )
        for hs in v.get("head_signer_certs", []):
            _check_role_cert(
                hs, operator=op, row=v, role="head-signer",
                run_id=ro["run_id"], now_ms=now,
            )

    if "canon_corpus" in ro:
        from mesh.data.canon_authority_state import CanonManifestStore
        cm_env = (run / "canon-manifest.cbor").read_bytes()
        manifest = CanonManifestStore(cm_env, control_pub, ro, require_initial_pin=True)
        table_env = None
    else:
        man_env = (run / "corpus-manifest.cbor").read_bytes()
        table_env = (run / "corpus-member-table.cbor").read_bytes()
        manifest = CorpusManifest(man_env, control_pub)
        table = CorpusMemberTable(table_env, control_pub)
        if seq_len is None and ro.get("v") == 2:
            seq_len = ro["model"]["sequence_length"]
        bind = dict(S.binding_of(ro), corpus_manifest_cid=manifest.cid)
        table.bind(manifest, bind, seq_len=seq_len)
        if ro.get("corpus_manifest_cid") != manifest.cid:
            raise ArtifactError("RunObject corpus_manifest_cid does not close on the sealed manifest")
        tile_dir = run / TILE_DIR
        for tile in manifest.body["tiles"]:
            path = tile_dir / f"{tile['cid'].hex()}.bin"
            if not path.is_file():
                raise ArtifactError(f"absent referenced CID {tile['cid'].hex()}")
            raw = path.read_bytes()
            if ids.cid(raw) != tile["cid"]:
                raise ArtifactError("tile bytes do not match sealed CID")

    hashes = _hash_bundle(run)
    hashes["run_object_cid"] = ids.cid(ro_env)
    hashes["cluster_genesis_cid"] = ids.cid(cg_env)
    hashes["control_service_cert_cid"] = ids.cid(cs_env)
    hashes["relay_set_cid"] = ids.cid(rs_env)
    hashes["corpus_manifest_cid"] = manifest.cid
    if table_env is not None:
        hashes["corpus_member_table_cid"] = ids.cid(table_env)
    hashes["route_map_cid"] = ro["route_map_cid"]
    hashes["route_map_digest"] = ro["route_map_digest"]
    if plan is not None and check_genesis_peers:
        # Peer expiry is reported before source or CRL lifetime so a stale
        # peer record stays EXPIRED.
        _assert_genesis_relays(plan, op_rows, rs_env, root, now)
    if ro.get("v") == 2:
        v2.assert_v2(
            run,
            plan,
            manifest,
            table_env,
            now,
            check_genesis_peers=check_genesis_peers,
        )
        hashes["v2_acceptance"] = "verified"
        hashes["native_package_digest"] = "unbound"
        hashes["recipe_binding"] = v2._recipe_binding(ro, run)
        hashes["evidence_binding"] = v2._evidence_binding(run)
        hashes["native_closure"] = v2._native_closure(ro, run)
        hashes["needs_seal"] = v2._needs_seal(ro, run)
        hashes["head_status"] = "unminted"
        hashes["single_operator"] = v2._single_operator(run)
        domain = v2._failure_domain(run)
        if domain is not None:
            hashes["failure_domain"] = domain
    else:
        hashes["v2_acceptance"] = "pending" if schema_v2() is None else "schema"
    if v2_pending:
        raise ArtifactError(
            "v2 artifact bundle validation pending schema",
            incomplete=True,
        )
    hashes["ok"] = True
    return hashes


def _peek_run_version(root: bytes, ro_env: bytes, cs_env: bytes):
    try:
        cs = envelope.verify("control-service-cert", cs_env, root)
        opened = envelope.verify("run-object", ro_env, cs.body["subject_pubkey"])
    except Exception:
        return None
    version = opened.body.get("v")
    return version if type(version) is int else None


def _assert_genesis_relays(plan, rows, relay_set_env: bytes, root: bytes, now_ms: int) -> None:
    from mesh.control.relays import genesis_rows

    skew = plan.run_object["timing"]["max_skew"]
    if type(skew) is not int or skew < 0:
        raise ArtifactError("run timing.max_skew is not a uint")
    trust = TrustStore(
        [root],
        binding=plan.binding,
        clock=lambda: now_ms,
        max_skew_ms=skew,
    )
    try:
        genesis_rows(plan, rows, trust, initial_relay_set_env=relay_set_env)
    except DynError as exc:
        raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc


def mint_token(
    *,
    run_dir: Path,
    node_pubkey: bytes,
    issuer_seed: bytes,
    capacity_class: str,
    token_id: str,
    not_before_unix_ms: int,
    expiry_unix_ms: int,
    out: Path,
    now_ms: int | None = None,
    bound_to_cpu_measurement: bool = False,
    check_genesis_peers: bool = True,
) -> dict:
    run_dir, out = Path(run_dir), Path(out)
    if out.exists():
        raise ArtifactError(f"refusing to overwrite existing path: {out}")
    if len(node_pubkey) != 32:
        raise ArtifactError("real 32-byte node public key is required before minting")
    if not ids.is_hex32(token_id):
        raise ArtifactError("token_id must be 32 lowercase hex")
    if capacity_class in CLASS_ALIASES:
        raise ArtifactError(
            f"class alias {capacity_class!r} is rejected; use {CLASS_ALIASES[capacity_class]}"
        )
    if capacity_class not in PRODUCTION_CLASSES and capacity_class not in TEST_PROFILES:
        raise ArtifactError(f"unknown capacity class {capacity_class!r}")
    if now_ms is None:
        now_ms = time.time_ns() // 1_000_000
    if type(now_ms) is not int or now_ms < 0:
        raise ArtifactError("now_ms must be a uint")
    validated = validate_run_dir(run_dir, now_ms=now_ms, check_genesis_peers=check_genesis_peers)
    if not validated.get("ok"):
        raise ArtifactError("refusing token for a run that did not validate", incomplete=True)
    root = (run_dir / "root.pub").read_bytes()
    cs_env = (run_dir / "control-service-cert.cbor").read_bytes()
    ro_env = (run_dir / "run-object.cbor").read_bytes()
    cg_env = (run_dir / "cluster-genesis.cbor").read_bytes()
    cs = envelope.verify("control-service-cert", cs_env, root)
    _validate_body("control-service-cert", cs.body)
    if "issue-token" not in cs.body["caps"]:
        raise ArtifactError("issuer lacks issue-token", status="ROLE_DENIED")
    if not (cs.body["not_before_unix_ms"] <= now_ms <= cs.body["not_after_unix_ms"]):
        raise ArtifactError("issuer certificate outside validity window", status="EXPIRED")
    ro = envelope.verify("run-object", ro_env, cs.body["subject_pubkey"]).body
    _refuse_unvalidated_policy(ro)
    cg = S.CLUSTER_GENESIS.decode(envelope.verify("cluster-genesis", cg_env, root).body_bytes)
    if (
        cs.body["lineage_id"] != ro["lineage_id"]
        or cg["lineage_id"] != ro["lineage_id"]
        or cg["run_id"] != ro["run_id"]
    ):
        raise ArtifactError("issuer certificate scope does not match the run")
    allowed = set(ro["allowed_capacity_classes"])
    if capacity_class not in allowed:
        raise ArtifactError(f"capacity class {capacity_class!r} is not allowed by run")
    issuer_pub = envelope.pubkey_of_seed(issuer_seed)
    if issuer_pub != cs.body["subject_pubkey"]:
        raise ArtifactError("issuer key is not the live control-service certificate subject")
    if ids.kid(issuer_pub) not in set(ro["token_issuer_kids"]):
        raise ArtifactError("issuer key is not a RunObject token_issuer_kid")
    if bound_to_cpu_measurement:
        # The original Join reply inherits this token's expiry. Issue it
        # once, before Join, for the measured subject of this signed run.
        # The session's pre-existing absolute end is a separate upper bound.
        if ro.get("execution_profile") not in ("cpu", "sim") or ro.get("cpu_execution", {}).get("v") != 2:
            raise ArtifactError("session credential requires a measured CPU run")
        pid = ids.participant_id(node_pubkey)
        subject = next((s for s in ro["cpu_execution"]["subjects"] if s["participant_id"] == pid), None)
        if subject is None or subject["node_pubkey"] != node_pubkey:
            raise ArtifactError("session credential requires the sealed CPU subject", status="REFUSED_AUTH")
        measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify(
            "cpu-execution-measurement", subject["measurement"], node_pubkey).body_bytes)
        if (S.binding_of(measurement) != S.binding_of(ro) or measurement["participant_id"] != pid
                or measurement["incarnation"] != 1 or measurement["capacity_class"] != capacity_class):
            raise ArtifactError("session credential differs from the signed CPU measurement", status="REFUSED_BINDING")
        expiry_unix_ms = min(expiry_unix_ms, measurement["expiry_unix_ms"], cs.body["not_after_unix_ms"])
        if now_ms != not_before_unix_ms or not measurement["not_before_unix_ms"] <= now_ms < expiry_unix_ms:
            raise ArtifactError("CPU session credential has no live measured window", status="EXPIRED")
    token = JoinToken(
        ro["run_id"],
        token_id,
        ids.sha256(node_pubkey),
        not_before_unix_ms,
        expiry_unix_ms,
        capacity_class,
    )
    env = token.sign(issuer_seed)
    _write_excl(out, env, 0o600)
    os.chmod(out, 0o600)
    return {
        "token_id": token_id,
        "out": str(out),
        "sha256": ids.sha256(env).hex(),
        "capacity_class": capacity_class,
        "node_pubkey_digest": ids.sha256(node_pubkey).hex(),
    }


def prepare_peer_refresh(run_dir: Path, work: Path, now_ms: int) -> list[dict]:
    """Emit unsigned peer, relay-set, and bootstrap-source requests. No root seed is used."""
    run_dir, work = Path(run_dir), Path(work)
    if work.exists():
        raise ArtifactError(f"refusing to overwrite existing path: {work}")
    refreshed = v2.refresh_unsigned(run_dir, now_ms)
    work.mkdir(parents=True)
    _write_excl(work / "source-check.cbor", cbor.encode(refreshed["source_check"]))
    emitted = []
    for req in refreshed["requests"]:
        emitted.append(_emit_request(
            work,
            req_id=req["id"],
            record=req["record"],
            signer_role=req["signer_role"],
            signer_pubkey=req["signer_pubkey"],
            body=req["body"],
        ))
    _save_catalog(work, emitted)
    return pending_requests(work)


def install_peer_refresh(run_dir: Path, work: Path, now_ms: int) -> dict:
    """Install a fully signed refresh. A failed install leaves the original run directory in place."""
    run_dir, work = Path(run_dir), Path(work)
    ingest_signed(work)
    pending = pending_requests(work)
    if pending:
        raise ArtifactError("unsigned requests remain: " + ",".join(r["id"] for r in pending))
    staging = run_dir.with_name(run_dir.name + ".refresh")
    bak = run_dir.with_name(run_dir.name + ".refresh-bak")
    if staging.exists() or bak.exists():
        raise ArtifactError("refusing to overwrite existing refresh path")
    def _link_or_copy(src: str, dst: str) -> str:
        # Hardlink immutable content-addressed blobs under native-exports to avoid multi-GB copy;
        # copy small mutable metadata files so staging edits never mutate the live run_dir.
        if "/native-exports/" in src.replace("\\", "/"):
            try:
                os.link(src, dst)
                return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    shutil.copytree(run_dir, staging, copy_function=_link_or_copy)
    try:
        _apply_peer_refresh(staging, work)
        report = validate_run_dir(staging, now_ms=now_ms)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        os.replace(run_dir, bak)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        os.replace(staging, run_dir)
    except Exception:
        os.replace(bak, run_dir)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(bak)
    report["run_dir"] = str(run_dir)
    return report


def _sequence_floor(incoming: int, installed: int, incoming_raw: bytes, installed_raw: bytes, label: str) -> None:
    if type(incoming) is not int or type(installed) is not int:
        raise ArtifactError(f"{label} sequence is not a uint")
    if incoming < installed:
        raise ArtifactError(f"{label} sequence is below the installed floor", status="SEQ_REGRESSION")
    if incoming == installed and incoming_raw != installed_raw:
        raise ArtifactError(f"{label} sequence payload fork", status="CERT_INVALID")


def _apply_peer_refresh(staging: Path, work: Path) -> None:
    rows = cbor.decode((staging / "relays.cbor").read_bytes())
    cbor.check_iarray(rows, ("peer_id",))
    voters = cbor.decode((staging / "voters.cbor").read_bytes())
    voter_by_peer = {voter["peer_id"]: voter for voter in voters}
    refreshed: dict[bytes, bytes] = {}
    for row in rows:
        env = _signed(work, f"peer-record:{row['peer_id'].hex()}")
        if env is None:
            raise ArtifactError("absent refreshed peer-record")
        try:
            incoming = envelope.verify("peer-record", env, row["node_pubkey"])
            installed = envelope.verify("peer-record", row["peer_record"], row["node_pubkey"])
        except DynError as exc:
            raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
        _sequence_floor(incoming.body["seq"], installed.body["seq"], env, row["peer_record"], "peer-record")
        voter = voter_by_peer.get(row["peer_id"])
        if voter is not None and voter.get("peer_record") != row["peer_record"]:
            try:
                voter_peer = envelope.verify("peer-record", voter["peer_record"], row["node_pubkey"])
            except DynError as exc:
                raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
            _sequence_floor(
                incoming.body["seq"], voter_peer.body["seq"], env, voter["peer_record"], "voter peer-record",
            )
        row["peer_record"] = env
        refreshed[row["peer_id"]] = env
    relay_set = _signed(work, "relay-set")
    source = _signed(work, "bootstrap-source")
    if relay_set is None or source is None:
        raise ArtifactError("absent refreshed relay-set or bootstrap-source")
    root = (staging / "root.pub").read_bytes()
    try:
        control = envelope.verify(
            "control-service-cert", (staging / "control-service-cert.cbor").read_bytes(), root,
        )
        control_pub = control.body["subject_pubkey"]
        installed_set_env = (staging / "initial-relay-set.cbor").read_bytes()
        installed_set = S.RELAY_SET.decode(
            envelope.verify("relay-set", installed_set_env, control_pub).body_bytes
        )
        incoming_set = S.RELAY_SET.decode(envelope.verify("relay-set", relay_set, control_pub).body_bytes)
        installed_source_env = (staging / "bootstrap-source.cbor").read_bytes()
        installed_source = envelope.verify(SOURCE_RECORD, installed_source_env, root)
        incoming_source = envelope.verify(SOURCE_RECORD, source, root)
    except DynError as exc:
        raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
    floors = {entry["peer_id"]: entry["peer_seq"] for entry in installed_set["entries"]}
    for entry in incoming_set["entries"]:
        floor = floors.get(entry["peer_id"])
        if floor is None or entry["peer_seq"] < floor:
            raise ArtifactError("relay-set peer sequence is below the installed floor", status="SEQ_REGRESSION")
    _sequence_floor(
        incoming_source.body["seq"], installed_source.body["seq"], source, installed_source_env, "bootstrap-source",
    )
    (staging / "relays.cbor").write_bytes(cbor.encode(cbor.sorted_iarray(rows, ("peer_id",))))
    for voter in voters:
        env = refreshed.get(voter["peer_id"])
        if env is None:
            raise ArtifactError("voter peer-record was not refreshed")
        voter["peer_record"] = env
    (staging / "voters.cbor").write_bytes(cbor.encode(cbor.sorted_iarray(voters, ("peer_id",))))
    (staging / "initial-relay-set.cbor").write_bytes(relay_set)
    (staging / "bootstrap-source.cbor").write_bytes(source)
    root = (staging / "root.pub").read_bytes()
    route = cbor.decode((staging / "route-spec.cbor").read_bytes())
    plan = v2.open_plan(
        staging, root, (staging / "run-object.cbor").read_bytes(), route,
        (staging / "cluster-genesis.cbor").read_bytes(),
        (staging / "control-service-cert.cbor").read_bytes(),
        cbor.decode((work / "source-check.cbor").read_bytes())["now_ms"],
    )
    if "canon_corpus" in plan.run_object:
        from mesh.data.canon_authority_state import CanonManifestStore

        manifest = CanonManifestStore(
            (staging / "canon-manifest.cbor").read_bytes(),
            plan.control_service_pubkey,
            plan.run_object,
            require_initial_pin=True,
        )
        member_table_bytes = None
    else:
        manifest = CorpusManifest(
            (staging / "corpus-manifest.cbor").read_bytes(), plan.control_service_pubkey,
        )
        member_table_bytes = (staging / "corpus-member-table.cbor").read_bytes()
    for name, data in v2.policy_and_closure(
        staging, plan, manifest, member_table_bytes,
    ).items():
        (staging / name).write_bytes(data)
    old = cbor.decode((staging / RECEIPT_FILE).read_bytes())
    fresh = _hash_bundle(staging)
    for key in ("source_digest", "package_digests", "shape", "profile"):
        if key in old:
            fresh[key] = old[key]
    (staging / RECEIPT_FILE).write_bytes(cbor.encode(fresh))
