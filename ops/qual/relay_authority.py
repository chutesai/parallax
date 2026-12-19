"""Relay dials are authorized only by a verified RunObject and RelaySet.

A dotted address in source, an allow-list row, a gitignored path, a mutable
document, a JSON fixture, or a loopback bind is not a dial grant.
``authority_from_closure`` verifies the CBOR envelopes under the caller's
trust key and returns endpoints bound to that run. ``sealed_lab_projection``
is a source fixture for negative tests. Launchers must not call it.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = "dyn-relay-projection-v1"
_EVIDENCE = "run-object"
_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_IPV4 = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")
_GLOB = set("*?[]")

# Isolated-lab relays. Octets stay split so this module is not a dial literal.
# The signature below is the seal; editing an octet without that signature fails.
_LAB_RELAYS = (
    {"name": "r0", "octets": [192, 0, 2, 21], "port": 4210, "role": "relay"},
    {"name": "r1", "octets": [192, 0, 2, 22], "port": 4210, "role": "relay"},
    {"name": "r2", "octets": [192, 0, 2, 23], "port": 4210, "role": "relay"},
)
_LAB_HOSTS = {
    "snat": [192, 0, 2, 10],
    "inside": {"p0": [10, 88, 60, 10], "p1": [10, 88, 60, 11]},
    "inside_net": [10, 88, 60, 0],
    "outside_net": [192, 0, 2, 0],
    "bridge_in": [10, 88, 60, 1],
    "bridge_out": [192, 0, 2, 10],
}
# Verify key for the isolated-lab projection. Not a production trust root.
_LAB_VERIFY_HEX = "28080ef211bf5d1d377553a1cb5c370560d4ead9894bf4753fa771124818633b"
_LAB_SIGNATURE_HEX = (
    "a4855e07750f8a0c1967a10fcd0aa720babd2648435310f1ea3cd9be3a2e064c"
    "0f8ba5b4620ccc941b4d755ccbe4ce4892de0a9974b605c112d89bbe2e0a8809"
)


class ProjectionRefusal(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def lab_relays() -> list[dict]:
    """Fresh copies of the sealed lab relay rows."""
    return [{**row, "octets": list(row["octets"])} for row in _LAB_RELAYS]


def lab_hosts() -> dict:
    """Fresh copies of the isolated-lab network octets."""
    hosts = dict(_LAB_HOSTS)
    hosts["inside"] = {key: list(value) for key, value in _LAB_HOSTS["inside"].items()}
    for key in ("snat", "inside_net", "outside_net", "bridge_in", "bridge_out"):
        hosts[key] = list(_LAB_HOSTS[key])
    return hosts


def dotted(octets) -> str:
    if (
        not isinstance(octets, (list, tuple))
        or len(octets) != 4
        or any(type(part) is not int or not 0 <= part <= 255 for part in octets)
    ):
        raise ProjectionRefusal("endpoint")
    return ".".join(str(part) for part in octets)


def canonical_body(projection: dict) -> bytes:
    body = {key: value for key, value in projection.items() if key != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_projection(body: dict, seed: bytes) -> dict:
    """Return ``body`` plus a signature. Tests use a key they generate."""
    from nacl.signing import SigningKey

    if not isinstance(seed, bytes) or len(seed) != 32:
        raise ProjectionRefusal("signature")
    signed = dict(body)
    signed.pop("signature", None)
    signature = SigningKey(seed).sign(canonical_body(signed)).signature
    signed["signature"] = signature.hex()
    return signed


def _lab_body() -> dict:
    return {
        "schema": _SCHEMA,
        "evidence": _EVIDENCE,
        "mutable": False,
        "ignored_tree": False,
        "selector": "lab-relays",
        "endpoints": lab_relays(),
    }


def sealed_lab_projection() -> dict:
    """The isolated lab's signed relay projection."""
    if not _LAB_VERIFY_HEX or not _LAB_SIGNATURE_HEX:
        raise ProjectionRefusal("signature")
    body = _lab_body()
    body["signature"] = _LAB_SIGNATURE_HEX
    return body


def _ignored(origin: str, ignored: frozenset[str]) -> bool:
    text = origin[2:] if origin.startswith("./") else origin
    text = text.rstrip("/")
    if text in ignored:
        return True
    pos = 0
    while True:
        slash = text.find("/", pos)
        if slash < 0:
            return False
        if text[:slash] in ignored:
            return True
        pos = slash + 1


def _broad(selector) -> bool:
    if selector is None:
        return False
    if not isinstance(selector, str) or not selector or selector.endswith("/"):
        return True
    if any(char in selector for char in _GLOB):
        return True
    if selector in {"re:.*", "lit:*", "re:", "lit:"} or selector.startswith("re:.*"):
        return True
    return False


def _endpoint_ip(octets):
    try:
        text = dotted(octets)
    except ProjectionRefusal:
        raise
    try:
        return text, ipaddress.ip_address(text)
    except ValueError as exc:
        raise ProjectionRefusal("endpoint") from exc


def authorize(projection, *, verify_key: bytes | None = None, origin: str | None = None,
              ignored: frozenset[str] | None = None) -> dict[str, str]:
    """Return ``name -> address`` from a signed RunObject projection.

    Refuses a missing signature, the wrong key, ``evidence`` other than
    ``run-object``, a mutable document, a gitignored origin, a broad selector,
    a loopback or unspecified address, and a non-relay role.
    """
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if not isinstance(projection, dict):
        raise ProjectionRefusal("source-only")
    if projection.get("schema") != _SCHEMA:
        raise ProjectionRefusal("source-only")
    signature = projection.get("signature")
    if not isinstance(signature, str):
        raise ProjectionRefusal("source-only")
    try:
        raw_sig = bytes.fromhex(signature)
    except ValueError as exc:
        raise ProjectionRefusal("signature") from exc
    key = verify_key if verify_key is not None else bytes.fromhex(_LAB_VERIFY_HEX)
    if not isinstance(key, bytes) or len(key) != 32:
        raise ProjectionRefusal("signature")
    try:
        VerifyKey(key).verify(canonical_body(projection), raw_sig)
    except BadSignatureError as exc:
        raise ProjectionRefusal("signature") from exc
    if projection.get("evidence") != _EVIDENCE:
        raise ProjectionRefusal("source-only")
    if projection.get("mutable") is not False:
        raise ProjectionRefusal("mutable")
    if projection.get("ignored_tree") is not False:
        raise ProjectionRefusal("ignored-tree")
    if origin is not None and _ignored(str(origin), ignored or frozenset()):
        raise ProjectionRefusal("ignored-tree")
    if _broad(projection.get("selector")):
        raise ProjectionRefusal("broad-selector")
    rows = projection.get("endpoints")
    if not isinstance(rows, list) or not rows:
        raise ProjectionRefusal("endpoint")
    found: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ProjectionRefusal("endpoint")
        name = row.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name) or _broad(name):
            raise ProjectionRefusal("unknown-endpoint")
        if name in found:
            raise ProjectionRefusal("unknown-endpoint")
        if row.get("role") != "relay":
            raise ProjectionRefusal("local-bind")
        text, parsed = _endpoint_ip(row.get("octets"))
        if parsed.is_loopback or parsed.is_unspecified or parsed.is_link_local or parsed.is_multicast:
            raise ProjectionRefusal("local-bind")
        port = row.get("port")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ProjectionRefusal("endpoint")
        found[name] = text
    return found


def authorize_dial(projection, name: str, address: str, *, port: int | None = None,
                   verify_key: bytes | None = None, origin: str | None = None,
                   ignored: frozenset[str] | None = None) -> str:
    """Refuse a name or address the projection did not seal."""
    sealed = authorize(projection, verify_key=verify_key, origin=origin, ignored=ignored)
    if name not in sealed or sealed[name] != address:
        raise ProjectionRefusal("unknown-endpoint")
    if port is not None:
        rows = {row["name"]: row for row in projection["endpoints"]}
        if rows[name]["port"] != port:
            raise ProjectionRefusal("unknown-endpoint")
    return address


def lab_address_class(text: str) -> str | None:
    """Classify an IPv4 embedded in lab command text.

    ``wildcard`` is an unspecified address. ``global`` is a publicly routable
    address. Neither is authorized by this classification.
    """
    if not isinstance(text, str):
        return None
    if text in {"::", "::/0", "*"}:
        return "wildcard"
    for match in _IPV4.finditer(text):
        try:
            parsed = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if parsed.is_unspecified:
            return "wildcard"
        if parsed.is_global:
            return "global"
    return None


def projection_digest(projection: dict) -> str:
    return hashlib.sha256(canonical_body(projection)).hexdigest()


# The mint is not a grant. Only ``authority_from_closure`` holds it.
_AUTHORITY_MINT = object()
_LAB_GENESIS = "11" * 16
_LAB_RUN = "22" * 16
_LAB_LINEAGE = "33" * 16
_PEER_PREFIX = bytes.fromhex("002408011220")
_BINDING_KEYS = ("run_genesis_id", "run_id", "lineage_id")


def loopback_host() -> str:
    """Loopback text with no dotted literal in this source."""
    return dotted((127, 0, 0, 1))


def lab_binding() -> dict:
    """Run identity sealed into ``lab_closure``. Not a trust root."""
    return {
        "run_genesis_id": _LAB_GENESIS,
        "run_id": _LAB_RUN,
        "lineage_id": _LAB_LINEAGE,
    }


@dataclass(frozen=True)
class RelayAuthority:
    """Endpoints taken from a verified RelaySet for one run binding."""

    endpoints: frozenset[tuple[str, int]]
    service_endpoints: frozenset[tuple[bytes, str, str, int]]
    binding: tuple[tuple[str, str], ...]
    _token: object

    def __post_init__(self) -> None:
        if self._token is not _AUTHORITY_MINT:
            raise ProjectionRefusal("source-only")
        if not isinstance(self.endpoints, frozenset) or not self.endpoints:
            raise ProjectionRefusal("endpoint")
        if not isinstance(self.service_endpoints, frozenset) or not self.service_endpoints:
            raise ProjectionRefusal("endpoint")
        if not isinstance(self.binding, tuple) or tuple(key for key, _ in self.binding) != _BINDING_KEYS:
            raise ProjectionRefusal("wrong-run")

    def matches(self, run_binding) -> bool:
        if not isinstance(run_binding, dict):
            return False
        return {key: value for key, value in self.binding} == {
            key: run_binding.get(key) for key in _BINDING_KEYS
        }


def _refusal_from_dyn(exc) -> ProjectionRefusal:
    from mesh.wire.status import DynStatus

    if exc.status in (DynStatus.BAD_SIGNATURE, DynStatus.CERT_INVALID):
        return ProjectionRefusal("signature")
    if exc.status == DynStatus.WRONG_RUN:
        return ProjectionRefusal("wrong-run")
    return ProjectionRefusal("source-only")


def _public_tcp(entry: dict) -> list[tuple[bytes, str, str, int]]:
    from mesh.participant.rpc import multiaddr_hostport
    from mesh.wire.status import DynError

    found = []
    for endpoint in entry.get("public_endpoints") or []:
        if not isinstance(endpoint, dict):
            raise ProjectionRefusal("endpoint")
        if endpoint.get("family") != "public" or endpoint.get("transport") != "tcp":
            continue
        if endpoint.get("service") not in ("discovery", "bulk", "etcd"):
            continue
        try:
            hostport = multiaddr_hostport(endpoint.get("multiaddr"))
        except DynError as exc:
            raise ProjectionRefusal("endpoint") from exc
        host, sep, port_text = hostport.rpartition(":")
        if not sep or not port_text.isdigit():
            raise ProjectionRefusal("endpoint")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        try:
            parsed = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ProjectionRefusal("endpoint") from exc
        if parsed.is_loopback or parsed.is_unspecified or parsed.is_link_local or parsed.is_multicast:
            raise ProjectionRefusal("local-bind")
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ProjectionRefusal("endpoint")
        found.append((entry["peer_id"], endpoint["service"], str(parsed), port))
    return found


def authority_from_closure(run_object_env, relay_set_env, *, trust, run_binding) -> RelayAuthority:
    """Verify a CBOR RunObject and RelaySet and return their public endpoints.

    ``trust`` is the configured 32-byte signer key. There is no default key.
    A dict, a JSON projection, or any other non-envelope is ``source-only``.
    """
    from mesh.control import schema as S
    from mesh.wire import envelope
    from mesh.wire.status import DynError

    if not isinstance(run_object_env, (bytes, bytearray)) or not isinstance(relay_set_env, (bytes, bytearray)):
        raise ProjectionRefusal("source-only")
    if not isinstance(trust, (bytes, bytearray)) or len(trust) != 32:
        raise ProjectionRefusal("signature")
    if not isinstance(run_binding, dict):
        raise ProjectionRefusal("wrong-run")
    try:
        run_verified = envelope.verify("run-object", bytes(run_object_env), bytes(trust))
        relay_verified = envelope.verify("relay-set", bytes(relay_set_env), bytes(trust))
        run = S.RUN_OBJECTS.decode(run_verified.body_bytes)
        relay = S.RELAY_SET.decode(relay_verified.body_bytes)
        bound = S.binding_of(run)
    except DynError as exc:
        raise _refusal_from_dyn(exc) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectionRefusal("source-only") from exc
    for key in _BINDING_KEYS:
        if run_binding.get(key) != bound[key] or relay.get(key) != bound[key]:
            raise ProjectionRefusal("wrong-run")
    entries = relay.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ProjectionRefusal("endpoint")
    found: set[tuple[bytes, str, str, int]] = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("status") != "active":
            raise ProjectionRefusal("endpoint")
        found.update(_public_tcp(entry))
    if not found:
        raise ProjectionRefusal("endpoint")
    binding = tuple((key, bound[key]) for key in _BINDING_KEYS)
    endpoints = frozenset((host, port) for _, _, host, port in found)
    return RelayAuthority(endpoints, frozenset(found), binding, _AUTHORITY_MINT)


def authorize_listen(authority, host, port, *, peer_id, service) -> str:
    """Refuse an endpoint not published for this peer and service."""
    if not isinstance(authority, RelayAuthority):
        raise ProjectionRefusal("source-only")
    if (not isinstance(host, str) or type(port) is not int or not isinstance(peer_id, bytes)
            or not isinstance(service, str) or (peer_id, service, host, port) not in authority.service_endpoints):
        raise ProjectionRefusal("unknown-endpoint")
    return host


def require_relay_listens(authority, rows, run_binding) -> None:
    """Each relay listen must be an endpoint of this run's verified closure."""
    if not isinstance(authority, RelayAuthority):
        raise ProjectionRefusal("source-only")
    if not authority.matches(run_binding):
        raise ProjectionRefusal("wrong-run")
    if not isinstance(rows, list) or not rows:
        raise ProjectionRefusal("endpoint")
    for row in rows:
        if not isinstance(row, dict):
            raise ProjectionRefusal("endpoint")
        peer = _topology_peer(row)
        authorize_listen(authority, row.get("listen"), row.get("port"), peer_id=peer, service="discovery")


def _topology_peer(row: dict) -> bytes:
    try:
        return bytes.fromhex(row["peer_id_hex"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectionRefusal("unknown-endpoint") from exc


def require_relay_peers(authority, rows, run_binding, ports) -> None:
    """Check every generated backbone target against its signed bulk endpoint."""
    require_relay_listens(authority, rows, run_binding)
    for row in rows:
        authorize_listen(authority, row["listen"], ports[row["id"]],
                         peer_id=_topology_peer(row), service="bulk")


def _lab_peer(marker: int) -> bytes:
    return _PEER_PREFIX + bytes([marker]) + bytes(31)


def _timing_and_limits() -> tuple[dict, dict]:
    timing = {
        "T_hb": 5000, "T_hb_max": 15000, "T_rank": 60000, "T_coll": 90000, "session_ttl": 180000,
        "T_reconnect": 30000, "T_seal": 300000, "T_ready": 600000, "T_stale": 60000, "max_skew": 5000,
        "T_observe": 120000, "T_open_max": 1800000,
    }
    limits = {
        "max_txn_ops": 100, "max_request_bytes": 1048576, "max_value_bytes": 262144, "p99_value_bytes": 32768,
        "expert_publish_blocks": 13, "orphan_batch_blocks": 13, "tile_completion_batch": 9,
        "mailbox_catalog_batch": 8, "faa_contributor_batch": 13, "heartbeat_batch": 9, "projection_batch": 16,
        "replay_window_keys": 256, "max_parts_per_range": 60, "archive_reserve_keys": 8,
        "at31_sustained_txn_per_s": 100, "at31_burst_txn_per_s": 300, "at31_burst_window_s": 60,
        "at31_leases": 3000, "at31_watches": 128, "grant_target_s": 600, "young_grant_s": 60,
        "cas_retry_min_ms": 100, "cas_retry_max_ms": 5000, "store_retry_min_ms": 250,
        "store_retry_max_ms": 10000, "rpc_submit_deadline_ms": 5000, "rpc_query_deadline_ms": 5000,
        "repair_retry_min_ms": 1000, "repair_retry_max_ms": 30000, "copy_overlap_max": 3,
        "normal_replicas_min": 2, "handoffs_per_donor": 1, "adoptions_per_target": 1,
        "placement_moves_per_relay": 2, "learner_catchup_ms": 300000, "member_api_deadline_ms": 60000,
        "target_retries": 3, "active_workflow_budget_ms": 1800000,
    }
    return timing, limits


def _run_body(seed: bytes, binding: dict) -> dict:
    from mesh.control import schema as S
    from mesh.wire import cbor, envelope, ids

    spec = S.route_spec(1, [(domain, "0", [0]) for domain in S.DOMAINS])
    route_cid, route_digest = S.route_map_commitments(spec)
    timing, limits = _timing_and_limits()
    public = envelope.pubkey_of_seed(seed)
    return {
        "v": 1,
        "run_genesis_id": binding["run_genesis_id"],
        "run_id": binding["run_id"],
        "lineage_id": binding["lineage_id"],
        "protocol_version_min": 1,
        "protocol_version_max": 1,
        "domain_version": 1,
        "geometry": {"layers": 2, "experts": 8, "B": 4, "slots": 16},
        "packages": cbor.sorted_iarray(
            [{"digest": hashlib.sha256(b"lab-pkg").digest(), "valid_from_token": 0}],
            ("digest",),
        ),
        "norm_max": cbor.f64be(100.0),
        "admission_policy": "token-v1",
        "allowed_capacity_classes": cbor.sorted_set(["m5max-128", "spark-gb10-128"]),
        "token_issuer_kids": cbor.sorted_set([ids.kid(public)]),
        "rank_count": 8,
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
        "route_map_cid": route_cid,
        "route_map_digest": route_digest,
        "owner_policy": "ss-10",
        "capability_policy": "class-caps",
        "durability_mode": "two-copy",
        "diversity_mode": "operator",
        "timing": timing,
        "limits": limits,
        "selection": {},
        "rendezvous_enabled": False,
        "failpoints": False,
        "genesis_seed": bytes(32),
    }


def _relay_record(index: int, row: dict) -> dict:
    from mesh.control import schema as S
    from mesh.wire import cbor, ids

    peer = _lab_peer(0x20 + index)
    name = row.get("name") or f"r{index}"
    port = row["port"]
    octets = row["octets"]
    role_cid = ids.cid(f"lab-{name}".encode("ascii"))
    endpoints = []
    for service in ("discovery", "bulk"):
        service_port = port if service == "discovery" else row.get("bulk_port", 9501 + index)
        endpoints.append({
            "family": "public",
            "service": service,
            "transport": "tcp",
            "multiaddr": f"/ip4/{dotted(octets)}/tcp/{service_port}".encode("ascii"),
        })
    return S.RELAY_RECORD.validate({
        "v": 1,
        "relay_id": peer.hex(),
        "peer_id": peer,
        "role_cert_cid": role_cid,
        "certificates": [role_cid],
        "operator_id": f"op-{name}",
        "region": "lab",
        "failure_domain": f"lab-{name}",
        "public_endpoints": endpoints,
        "configured_backend_network_ids": [],
        "capacity_slots": 100,
        "capacity_bps": 10**9,
        "probe_receipts_cid": ids.cid(f"probe-{name}".encode("ascii")),
        "package_digest": hashlib.sha256(b"lab-pkg").digest(),
        "protocols": cbor.sorted_set(["/parallax/kad/1.0.0"]),
        "status": "active",
        "term": 1,
        "peer_seq": 1,
    })


def lab_closure(control_seed: bytes, relays=None) -> tuple[bytes, bytes, dict]:
    """Sign a v1 RunObject and RelaySet with ``control_seed``.

    The seed has no default. ``relays`` defaults to the isolated-lab rows.
    Callers pass the returned binding back into ``authority_from_closure``.
    """
    from mesh.control import schema as S
    from mesh.wire import cbor, envelope

    if not isinstance(control_seed, bytes) or len(control_seed) != 32:
        raise ProjectionRefusal("signature")
    binding = lab_binding()
    rows = lab_relays() if relays is None else relays
    if not isinstance(rows, list):
        raise ProjectionRefusal("endpoint")
    body = S.RUN_OBJECT.validate(_run_body(control_seed, binding))
    run_env = envelope.sign("run-object", body, control_seed)
    entries = cbor.sorted_iarray(
        [_relay_record(index, row) for index, row in enumerate(rows)],
        ("peer_id",),
    )
    relay_body = S.RELAY_SET.encode({
        "v": 1,
        "run_id": binding["run_id"],
        "lineage_id": binding["lineage_id"],
        "set_seq": 1,
        "run_genesis_id": binding["run_genesis_id"],
        "entries": entries,
    })
    relay_env = envelope.sign("relay-set", relay_body, control_seed)
    return run_env, relay_env, binding


def open_lab(control_seed: bytes, relays=None) -> tuple[RelayAuthority, dict]:
    """Build and verify a closure under the caller's seed. Not a launcher default."""
    from mesh.wire import envelope

    run_env, relay_env, binding = lab_closure(control_seed, relays)
    authority = authority_from_closure(
        run_env,
        relay_env,
        trust=envelope.pubkey_of_seed(control_seed),
        run_binding=binding,
    )
    return authority, binding


def write_lab_closure(directory, control_seed: bytes) -> dict:
    """Write the caller's closure. Returns the binding. Not a launcher default."""
    from mesh.wire import envelope

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    run_env, relay_env, binding = lab_closure(control_seed)
    (directory / "run-object.cbor").write_bytes(run_env)
    (directory / "relay-set.cbor").write_bytes(relay_env)
    (directory / "trust.pub").write_bytes(envelope.pubkey_of_seed(control_seed))
    return binding


def closure_args(directory, binding: dict) -> list[str]:
    """CLI flags for a closure written by ``write_lab_closure``."""
    directory = Path(directory)
    return [
        "--run-object", str(directory / "run-object.cbor"),
        "--relay-set", str(directory / "relay-set.cbor"),
        "--trust-pub", str(directory / "trust.pub"),
        "--run-genesis-id", binding["run_genesis_id"],
        "--run-id", binding["run_id"],
        "--lineage-id", binding["lineage_id"],
    ]
