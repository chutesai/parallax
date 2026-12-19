"""Isolated Linux lab topology. Validation never calls ip, nft, or sudo."""

from __future__ import annotations

import ipaddress
import json
import re
from pathlib import Path

from ops.qual.dyn_netqual.errors import PlanRejection
from ops.qual.relay_authority import ProjectionRefusal, lab_hosts, lab_relays, require_relay_listens

SCHEMA = "dyn-netqual-topology-v1"
GROUPS = ("proc", "route", "nat", "veth", "bridge", "namespace")
PEER_PREFIX = bytes.fromhex("002408011220")
_ID = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_LABEL = re.compile(r"^[a-z0-9-]{1,32}$")
_TABLE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
def _prefix(a: int, b: int, c: int, d: int, length: int) -> ipaddress.IPv4Network:
    return ipaddress.ip_network(((a << 24) | (b << 16) | (c << 8) | d, length))


_PRIVATE = (
    _prefix(10, 0, 0, 0, 8),
    _prefix(172, 16, 0, 0, 12),
    _prefix(192, 168, 0, 0, 16),
)
_TESTNET = (
    _prefix(192, 0, 2, 0, 24),
    _prefix(198, 51, 100, 0, 24),
    _prefix(203, 0, 113, 0, 24),
)
_TOP = {
    "artifacts", "autonat", "bounds", "bridges", "cleanup_order", "host", "id",
    "loopback_as_nat", "namespaces", "nat", "owner_trust", "participants",
    "production_endpoints", "purpose", "r5_required", "relays", "schema", "ssh",
    "sudo_on_planner", "third_party_relays", "trust_inferred", "veths",
}
_HOST = {
    "accelerator", "eligible_host_id", "production_host", "required_isolation",
    "required_os", "seal",
}
_NS = {"cleanup_id", "id", "role"}
_BRIDGE = {"address", "cidr", "cleanup_id", "id", "namespace"}
_VETH = {
    "address", "bridge", "cleanup_id", "id", "namespace", "peer", "peer_namespace",
}
_NAT = {"cleanup_ids", "inside_cidr", "kind", "masquerade", "namespace", "rules"}
_RULE = {"chain", "cleanup_id", "expr", "family", "hook", "table"}
_PART = {
    "api_port", "authenticated", "cert", "id", "inside", "namespace", "operator_id",
    "peer_id_hex", "role", "snat_source", "status_port",
}
_RELAY = {
    "api_port", "cert", "id", "listen", "namespace", "operated_by", "operator_id",
    "peer_id_hex", "port", "role",
}
_AUTO = {"candidate", "witnesses"}
_BOUNDS = {
    "host_cpu", "host_disk", "host_memory", "recovery_budget", "status", "txn_budget",
}
_ART = {"package", "pxp2p_bin", "run_object", "testenv"}


def _bad(message: str) -> None:
    raise PlanRejection("malformed", message)


def _keys(doc: dict, expected: set[str], label: str) -> None:
    if set(doc) != expected:
        extra = sorted(set(doc) - expected)
        missing = sorted(expected - set(doc))
        _bad(f"{label} keys extra={extra} missing={missing}")


def _flag(doc: dict, name: str, expected: bool) -> None:
    if type(doc.get(name)) is not bool or doc[name] is not expected:
        _bad(name)


_IFACE_LEN = 15


def _text_id(value, label: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        _bad(label)
    return value


def _iface_name(value, label: str) -> str:
    """Linux interface names are at most IFNAMSIZ-1 characters."""
    if isinstance(value, str) and len(value) > _IFACE_LEN:
        _bad("interface name longer than 15")
    return _text_id(value, label)


def _port(value, label: str) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        _bad(label)
    return value


def _addr(value, label: str) -> ipaddress.IPv4Address:
    if not isinstance(value, str) or ":" in value:
        _bad(label)
    try:
        parsed = ipaddress.ip_address(value)
    except ValueError:
        _bad(label)
    if not isinstance(parsed, ipaddress.IPv4Address):
        _bad(label)
    if (
        parsed.is_loopback
        or parsed.is_unspecified
        or parsed.is_multicast
        or parsed.is_link_local
        or parsed.is_reserved
    ):
        _bad(f"{label} loopback or wildcard")
    return parsed


def _class_of(parsed: ipaddress.IPv4Address) -> str:
    if any(parsed in net for net in _TESTNET):
        return "test-net"
    if any(parsed in net for net in _PRIVATE):
        return "private"
    _bad("production endpoint")
    return ""


def _network(value, label: str) -> ipaddress.IPv4Network:
    try:
        net = ipaddress.ip_network(value, strict=True)
    except ValueError:
        _bad(label)
    if not isinstance(net, ipaddress.IPv4Network):
        _bad(label)
    return net


def _iface(value, label: str) -> ipaddress.IPv4Interface:
    try:
        iface = ipaddress.ip_interface(value)
    except ValueError:
        _bad(label)
    if not isinstance(iface, ipaddress.IPv4Interface):
        _bad(label)
    host = iface.ip
    if host == iface.network.network_address or host == iface.network.broadcast_address:
        _bad(label)
    if host.is_loopback or host.is_unspecified or host.is_multicast or host.is_link_local:
        _bad(f"{label} loopback or wildcard")
    return iface


def _peer(value, label: str) -> str:
    if not isinstance(value, str) or len(value) != 76:
        _bad(label)
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        _bad(label)
    if len(raw) != 38 or not raw.startswith(PEER_PREFIX) or value != raw.hex():
        _bad(label)
    return value


def _cert(value, seen: set[str]) -> str:
    if not isinstance(value, str) or value != value.strip() or not value.endswith(".cbor"):
        _bad("certificate")
    parts = value.split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        _bad("certificate")
    if value.startswith("/") or "\\" in value:
        _bad("certificate")
    if value in seen:
        _bad("certificate")
    seen.add(value)
    return value


def _label(value, label: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        _bad(label)
    return value


def _take(seen: set[str], value: str, label: str) -> None:
    if value in seen:
        _bad(label)
    seen.add(value)


def _octets(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(type(part) is int and 0 <= part <= 255 for part in value)
    )


def _join(octets) -> str:
    return ".".join(str(part) for part in octets)


def materialize_topology(value, key=None):
    """Render stored octet lists into the address strings validators already compare.

    Callers may still pass a dotted string. A string is left unchanged.
    """
    if key in {"listen", "inside", "snat_source", "masquerade"} and _octets(value):
        return _join(value)
    if key in {"address", "cidr", "inside_cidr"} and isinstance(value, list) and len(value) == 2 and _octets(value[0]):
        prefix = value[1]
        if type(prefix) is not int or not 0 <= prefix <= 32:
            _bad(key or "address")
        return f"{_join(value[0])}/{prefix}"
    if key == "expr" and isinstance(value, dict):
        try:
            saddr, prefix, snat = value["saddr"], value["prefix"], value["snat"]
        except KeyError:
            _bad("nat rule")
        if not _octets(saddr) or not _octets(snat) or type(prefix) is not int:
            _bad("nat rule")
        return f"ip saddr {_join(saddr)}/{prefix} snat to {_join(snat)}"
    if isinstance(value, dict):
        for child in list(value):
            value[child] = materialize_topology(value[child], child)
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                value[index] = materialize_topology(item, None)
        return value
    return value


def _require_sealed_relays(doc: dict, authority, run_binding) -> None:
    """Relay listens dial only when this run's verified closure publishes them."""
    try:
        require_relay_listens(authority, doc["relays"], run_binding)
    except ProjectionRefusal as exc:
        _bad(f"relay authority {exc.code}")


def validate(doc: dict, authority=None, *, run_binding=None) -> dict:
    """Accept one test-only lab. Public and loopback addresses are rejected."""
    if not isinstance(doc, dict):
        _bad("topology must be an object")
    materialize_topology(doc)
    _keys(doc, _TOP, "topology")
    if doc["schema"] != SCHEMA or doc["purpose"] != "test-only":
        _bad("schema")
    _text_id(doc["id"], "id")
    for name in (
        "production_endpoints", "loopback_as_nat", "ssh", "sudo_on_planner",
        "third_party_relays", "r5_required", "trust_inferred",
    ):
        _flag(doc, name, False)
    if doc["owner_trust"] != "policy-bound":
        _bad("owner trust")
    if doc["ssh"] is True:
        _bad("ssh is not a topology transport")
    _host(doc["host"])
    namespaces = _namespaces(doc["namespaces"])
    bridges = _bridges(doc["bridges"], namespaces)
    private = [row for row in bridges if row["klass"] == "private"]
    outside = [row for row in bridges if row["klass"] == "test-net"]
    if len(private) != 1 or len(outside) != 1:
        _bad("bridge class")
    _nat(doc["nat"], namespaces, private[0], outside[0])
    veths = _veths(doc["veths"], namespaces, bridges)
    _endpoints(doc, namespaces, veths, private[0], outside[0])
    _autonat(doc["autonat"], doc["relays"])
    if doc["cleanup_order"] != list(GROUPS):
        _bad("cleanup order")
    _bounds(doc["bounds"])
    _artifacts(doc["artifacts"])
    _cleanup_ids_unique(doc)
    _require_sealed_relays(doc, authority, run_binding)
    return doc


def _host(doc) -> None:
    if not isinstance(doc, dict):
        _bad("host")
    _keys(doc, _HOST, "host")
    if doc["required_os"] != "linux" or doc["required_isolation"] != "netns":
        _bad("host")
    if doc["accelerator"] != "none" or doc["production_host"] is not False:
        _bad("host")
    if doc["eligible_host_id"] is not None:
        _bad("eligible host is owner-supplied later")
    if doc["seal"] != "ABSENT":
        _bad("seal")


def _namespaces(rows) -> dict:
    if not isinstance(rows, list) or not rows:
        _bad("namespaces")
    found = {}
    for row in rows:
        if not isinstance(row, dict):
            _bad("namespaces")
        _keys(row, _NS, "namespace")
        nsid = _text_id(row["id"], "namespace id")
        if row["role"] not in ("nat", "relay", "participant"):
            _bad("namespace role")
        if row["cleanup_id"] != f"ns:{nsid}":
            _bad("namespace cleanup")
        if nsid in found:
            _bad("namespace id")
        found[nsid] = row
    roles = [row["role"] for row in found.values()]
    if roles.count("nat") != 1 or roles.count("participant") < 2 or roles.count("relay") < 3:
        _bad("namespace roles")
    return found


def _bridges(rows, namespaces: dict) -> list:
    if not isinstance(rows, list) or len(rows) != 2:
        _bad("bridges")
    nat_ids = [nsid for nsid, row in namespaces.items() if row["role"] == "nat"]
    found = []
    seen = set()
    addresses = set()
    hosts = set()
    for row in rows:
        if not isinstance(row, dict):
            _bad("bridges")
        _keys(row, _BRIDGE, "bridge")
        bid = _iface_name(row["id"], "bridge id")
        _take(seen, bid, "bridge id")
        if not isinstance(row["address"], str):
            _bad("bridge address")
        if row["address"] in addresses:
            _bad("duplicate bridge address")
        addresses.add(row["address"])
        if row["namespace"] != nat_ids[0]:
            _bad("bridge namespace")
        if row["cleanup_id"] != f"br:{bid}":
            _bad("bridge cleanup")
        net = _network(row["cidr"], "bridge cidr")
        iface = _iface(row["address"], "bridge address")
        if iface.ip in hosts:
            _bad("duplicate bridge address")
        hosts.add(iface.ip)
        if iface.network != net:
            _bad("bridge address")
        klass = _class_of(iface.ip)
        if klass == "private" and not any(net.subnet_of(item) for item in _PRIVATE):
            _bad("bridge class")
        if klass == "test-net" and not any(net == item or net.subnet_of(item) for item in _TESTNET):
            _bad("bridge class")
        if _class_of(net.network_address) != klass:
            _bad("bridge class")
        found.append({**row, "net": net, "klass": klass, "host": iface.ip})
    return found


def _expr_binds_local(expr: str) -> bool:
    """True when a nat expression names a loopback or unspecified address."""
    for match in re.finditer(r"\d{1,3}(?:\.\d{1,3}){3}", expr):
        try:
            parsed = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if parsed.is_loopback or parsed.is_unspecified:
            return True
    return False


def _nat(doc, namespaces: dict, private: dict, outside: dict) -> None:
    if not isinstance(doc, dict):
        _bad("nat")
    _keys(doc, _NAT, "nat")
    if doc["kind"] != "shared-snat":
        _bad("shared snat")
    nat_id = next(nsid for nsid, row in namespaces.items() if row["role"] == "nat")
    if doc["namespace"] != nat_id:
        _bad("nat namespace")
    if doc["inside_cidr"] != private["cidr"]:
        _bad("nat inside")
    masquerade = _addr(doc["masquerade"], "masquerade")
    if masquerade != outside["host"] or _class_of(masquerade) != "test-net":
        _bad("masquerade")
    rules = doc["rules"]
    if not isinstance(rules, list) or len(rules) != 1 or not isinstance(rules[0], dict):
        _bad("nat rule")
    rule = rules[0]
    _keys(rule, _RULE, "nat rule")
    if rule["family"] != "nft" or rule["hook"] != "postrouting" or rule["chain"] != "postrouting":
        _bad("nat rule")
    if not _TABLE.fullmatch(rule["table"]):
        _bad("nat table")
    expr = rule["expr"]
    if not isinstance(expr, str):
        _bad("nat rule")
    if private["cidr"] not in expr or doc["masquerade"] not in expr:
        _bad("nat rule")
    if "::" in expr or "MASQUERADE" in expr or _expr_binds_local(expr):
        _bad("nat rule wildcard")
    if rule["cleanup_id"] != "nat:rule:nq-snat":
        _bad("nat cleanup")
    if doc["cleanup_ids"] != ["nat:rule:nq-snat", "nat:chain:nq_t06", "nat:table:nq_t06"]:
        _bad("nat cleanup")
    if rule["table"] != "nq_t06":
        _bad("nat table")


def _veths(rows, namespaces: dict, bridges: list) -> list:
    if not isinstance(rows, list):
        _bad("veth")
    nat_id = next(nsid for nsid, row in namespaces.items() if row["role"] == "nat")
    leaves = {nsid for nsid, row in namespaces.items() if row["role"] != "nat"}
    by_bridge = {row["id"]: row for row in bridges}
    seen = set()
    peers = set()
    found = []
    covered = set()
    for row in rows:
        if not isinstance(row, dict):
            _bad("veth")
        _keys(row, _VETH, "veth")
        vid = _iface_name(row["id"], "veth id")
        peer = _iface_name(row["peer"], "veth peer")
        _take(seen, vid, "veth id")
        _take(peers, peer, "veth peer")
        if vid in peers or peer in seen:
            _bad("veth id")
        if vid in by_bridge or peer in by_bridge:
            _bad("bridge veth collision")
        if row["cleanup_id"] != f"veth:{vid}":
            _bad("veth cleanup")
        if row["namespace"] not in leaves or row["peer_namespace"] != nat_id:
            _bad("veth namespace")
        if row["namespace"] in covered:
            _bad("veth namespace")
        covered.add(row["namespace"])
        bridge = by_bridge.get(row["bridge"])
        if bridge is None:
            _bad("veth bridge")
        iface = _iface(row["address"], "veth address")
        if iface.network != bridge["net"]:
            _bad("veth address")
        role = namespaces[row["namespace"]]["role"]
        if role == "participant" and bridge["klass"] != "private":
            _bad("veth class")
        if role == "relay" and bridge["klass"] != "test-net":
            _bad("veth class")
        found.append({**row, "host": iface.ip})
    if covered != leaves:
        _bad("veth coverage")
    return found


def _endpoints(doc, namespaces, veths, private, outside) -> None:
    parts = doc["participants"]
    relays = doc["relays"]
    if not isinstance(parts, list) or not isinstance(relays, list):
        _bad("endpoints")
    if len(parts) < 2 or len(relays) < 3:
        _bad("shared snat")
    veth_by_ns = {row["namespace"]: row for row in veths}
    certs: set[str] = set()
    peers: set[str] = set()
    operators: set[str] = set()
    public = set()
    status_ports = set()
    api_ports = set()
    snat = set()
    part_ids = set()
    for row in parts:
        if not isinstance(row, dict):
            _bad("participant")
        _keys(row, _PART, "participant")
        pid = _text_id(row["id"], "participant id")
        _take(part_ids, pid, "participant id")
        if row["role"] != "participant" or row["authenticated"] is not True:
            _bad("participant")
        ns = namespaces.get(row["namespace"])
        if ns is None or ns["role"] != "participant":
            _bad("participant namespace")
        inside = _addr(row["inside"], "participant inside")
        if _class_of(inside) != "private" or inside not in private["net"]:
            _bad("participant inside")
        veth = veth_by_ns[row["namespace"]]
        if veth["host"] != inside:
            _bad("participant inside")
        source = _addr(row["snat_source"], "snat source")
        if _class_of(source) != "test-net":
            _bad("snat source")
        snat.add(source)
        _port(row["status_port"], "status port")
        _port(row["api_port"], "api port")
        if row["status_port"] in status_ports or row["api_port"] in api_ports:
            _bad("collision")
        if row["status_port"] == row["api_port"]:
            _bad("collision")
        status_ports.add(row["status_port"])
        api_ports.add(row["api_port"])
        _cert(row["cert"], certs)
        _peer(row["peer_id_hex"], "peer id")
        _take(peers, row["peer_id_hex"], "peer id")
        _label(row["operator_id"], "operator")
        _take(operators, row["operator_id"], "operator")
    if len(snat) != 1 or next(iter(snat)) != outside["host"]:
        _bad("shared snat")
    relay_ids = set()
    for row in relays:
        if not isinstance(row, dict):
            _bad("relay")
        _keys(row, _RELAY, "relay")
        rid = _text_id(row["id"], "relay id")
        _take(relay_ids, rid, "relay id")
        if row["role"] != "relay" or row["operated_by"] != "us":
            _bad("relay")
        ns = namespaces.get(row["namespace"])
        if ns is None or ns["role"] != "relay":
            _bad("relay namespace")
        listen = _addr(row["listen"], "relay listen")
        if _class_of(listen) != "test-net" or listen not in outside["net"]:
            _bad("relay listen")
        if listen == outside["host"]:
            _bad("relay listen")
        veth = veth_by_ns[row["namespace"]]
        if veth["host"] != listen:
            _bad("relay listen")
        port = _port(row["port"], "relay port")
        _port(row["api_port"], "relay api")
        key = (str(listen), port)
        if key in public or row["api_port"] in api_ports or port in status_ports:
            _bad("collision")
        if row["api_port"] == port:
            _bad("collision")
        public.add(key)
        api_ports.add(row["api_port"])
        _cert(row["cert"], certs)
        _peer(row["peer_id_hex"], "peer id")
        _take(peers, row["peer_id_hex"], "peer id")
        _label(row["operator_id"], "operator")
        _take(operators, row["operator_id"], "operator")
    leaf_roles = {
        row["namespace"]: "participant" for row in parts
    }
    leaf_roles.update({row["namespace"]: "relay" for row in relays})
    expected_leaves = {nsid for nsid, row in namespaces.items() if row["role"] != "nat"}
    if set(leaf_roles) != expected_leaves:
        _bad("endpoint coverage")


def _autonat(doc, relays) -> None:
    if not isinstance(doc, dict):
        _bad("autonat")
    _keys(doc, _AUTO, "autonat")
    ids = [row["id"] for row in relays]
    candidate = doc["candidate"]
    witnesses = doc["witnesses"]
    if candidate not in ids:
        _bad("autonat")
    if (
        not isinstance(witnesses, list)
        or len(witnesses) != 2
        or len(set(witnesses)) != 2
        or candidate in witnesses
        or any(item not in ids for item in witnesses)
    ):
        _bad("autonat witnesses")


def _bounds(doc) -> None:
    if not isinstance(doc, dict):
        _bad("bounds")
    _keys(doc, _BOUNDS, "bounds")
    if doc["status"] != "needs seal":
        _bad("seal")
    for name in ("host_cpu", "host_memory", "host_disk", "txn_budget", "recovery_budget"):
        if doc[name] != "UNSEALED" or isinstance(doc[name], (int, float)):
            _bad("invented resource seal")
    for value in doc.values():
        if isinstance(value, (int, float)) or isinstance(value, bool):
            _bad("invented resource seal")


def _artifacts(doc) -> None:
    if not isinstance(doc, dict):
        _bad("artifacts")
    _keys(doc, _ART, "artifacts")
    for value in doc.values():
        if value != "ABSENT":
            _bad("seal")


def _cleanup_ids_unique(doc) -> None:
    found = []
    for row in doc["namespaces"]:
        found.append(row["cleanup_id"])
    for row in doc["bridges"]:
        found.append(row["cleanup_id"])
    for row in doc["veths"]:
        found.append(row["cleanup_id"])
    found.extend(doc["nat"]["cleanup_ids"])
    if len(found) != len(set(found)):
        _bad("cleanup id")


FORWARD_CLEANUP_ID = "nat:forward:nq_t06"


def route_cleanup_id(doc: dict, namespace: str) -> str:
    """Id of the default route owned by the endpoint in ``namespace``.

    The id is the participant or relay id. It is not the namespace string
    with a prefix removed.
    """
    if not isinstance(doc, dict) or not isinstance(namespace, str):
        _bad("route endpoint")
    for key in ("participants", "relays"):
        rows = doc.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and row.get("namespace") == namespace and isinstance(row.get("id"), str):
                return f"route:{row['id']}"
    _bad("route endpoint")
    return ""


def endpoint_namespace(doc: dict, endpoint_id: str) -> str:
    for key in ("participants", "relays"):
        for row in doc[key]:
            if row["id"] == endpoint_id:
                return row["namespace"]
    _bad("route endpoint")
    return ""


def cleanup_sequence(doc: dict) -> list[str]:
    """Exact removal order: processes, routes, NAT, veth, bridge, leaf namespaces, NAT namespace."""
    procs = []
    routes = []
    for relay in doc["relays"]:
        rid = relay["id"]
        procs.extend((f"proc:backbone:{rid}", f"proc:pxp2p:{rid}", f"proc:sidecar:{rid}"))
        routes.append(route_cleanup_id(doc, relay["namespace"]))
    for part in doc["participants"]:
        pid = part["id"]
        procs.extend((f"proc:pxp2p:{pid}", f"proc:supervisor:{pid}"))
        routes.append(route_cleanup_id(doc, part["namespace"]))
    nat_id = next(row["id"] for row in doc["namespaces"] if row["role"] == "nat")
    leaves = sorted(row["cleanup_id"] for row in doc["namespaces"] if row["role"] != "nat")
    bridges = sorted(row["cleanup_id"] for row in doc["bridges"])
    veths = sorted(row["cleanup_id"] for row in doc["veths"])
    return [
        *sorted(procs),
        *sorted(routes),
        FORWARD_CLEANUP_ID,
        *doc["nat"]["cleanup_ids"],
        *veths,
        *bridges,
        *leaves,
        f"ns:{nat_id}",
    ]


def namespace_ids(doc: dict) -> list[str]:
    nat_id = next(row["id"] for row in doc["namespaces"] if row["role"] == "nat")
    leaves = sorted(row["id"] for row in doc["namespaces"] if row["role"] != "nat")
    return [nat_id, *leaves]


def load_topology(path: Path, authority=None, *, run_binding=None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise PlanRejection("absent", "topology file absent")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PlanRejection("malformed", "topology is not JSON") from exc
    return validate(document, authority, run_binding=run_binding)


def _peer_hex(marker: int) -> str:
    return (PEER_PREFIX + bytes([marker]) + bytes(31)).hex()


def example_topology(lab_id: str = "t06-isolated") -> dict:
    """The committed test-only lab. Addresses are sealed projection octets.

    ``validate`` renders them and refuses a relay listen the projection did
    not sign. The stored document is not itself a dial grant.
    """
    hosts = lab_hosts()
    relays_in = lab_relays()

    def ns(nsid: str, role: str) -> dict:
        return {"id": nsid, "role": role, "cleanup_id": f"ns:{nsid}"}

    def veth(nsid: str, bridge: str, address) -> dict:
        leaf = nsid.removeprefix("nq-")
        vid = f"nq-v-{leaf}"
        return {
            "id": vid,
            "peer": f"nq-p-{leaf}",
            "namespace": nsid,
            "peer_namespace": "nq-nat",
            "bridge": bridge,
            "address": address,
            "cleanup_id": f"veth:{vid}",
        }

    participants = []
    for index, marker, status_port, api_port in (
        (0, 0x10, 8787, 4211),
        (1, 0x11, 8788, 4212),
    ):
        pid = f"p{index}"
        participants.append({
            "id": pid,
            "namespace": f"nq-{pid}",
            "role": "participant",
            "authenticated": True,
            "inside": list(hosts["inside"][pid]),
            "snat_source": list(hosts["snat"]),
            "status_port": status_port,
            "api_port": api_port,
            "cert": f"seal/participants/{pid}/role-cert.cbor",
            "peer_id_hex": _peer_hex(marker),
            "operator_id": f"op-{pid}",
        })
    relays = []
    for index, marker, row in (
        (0, 0x20, relays_in[0]),
        (1, 0x21, relays_in[1]),
        (2, 0x22, relays_in[2]),
    ):
        rid = row["name"]
        relays.append({
            "id": rid,
            "namespace": f"nq-{rid}",
            "role": "relay",
            "listen": list(row["octets"]),
            "port": row["port"],
            "api_port": 14210 + index,
            "cert": f"seal/relays/{rid}/role-cert.cbor",
            "peer_id_hex": _peer_hex(marker),
            "operator_id": f"op-{rid}",
            "operated_by": "us",
        })
    inside_net = list(hosts["inside_net"])
    outside_net = list(hosts["outside_net"])
    snat = list(hosts["snat"])
    return {
        "schema": SCHEMA,
        "purpose": "test-only",
        "id": lab_id,
        "production_endpoints": False,
        "loopback_as_nat": False,
        "ssh": False,
        "sudo_on_planner": False,
        "third_party_relays": False,
        "r5_required": False,
        "owner_trust": "policy-bound",
        "trust_inferred": False,
        "host": {
            "required_os": "linux",
            "required_isolation": "netns",
            "accelerator": "none",
            "production_host": False,
            "eligible_host_id": None,
            "seal": "ABSENT",
        },
        "namespaces": [
            ns("nq-nat", "nat"),
            ns("nq-p0", "participant"),
            ns("nq-p1", "participant"),
            ns("nq-r0", "relay"),
            ns("nq-r1", "relay"),
            ns("nq-r2", "relay"),
        ],
        "bridges": [
            {
                "id": "nq-br-in",
                "namespace": "nq-nat",
                "cidr": [inside_net, 24],
                "address": [list(hosts["bridge_in"]), 24],
                "cleanup_id": "br:nq-br-in",
            },
            {
                "id": "nq-br-out",
                "namespace": "nq-nat",
                "cidr": [outside_net, 24],
                "address": [list(hosts["bridge_out"]), 24],
                "cleanup_id": "br:nq-br-out",
            },
        ],
        "veths": [
            veth("nq-p0", "nq-br-in", [list(hosts["inside"]["p0"]), 24]),
            veth("nq-p1", "nq-br-in", [list(hosts["inside"]["p1"]), 24]),
            veth("nq-r0", "nq-br-out", [list(relays_in[0]["octets"]), 24]),
            veth("nq-r1", "nq-br-out", [list(relays_in[1]["octets"]), 24]),
            veth("nq-r2", "nq-br-out", [list(relays_in[2]["octets"]), 24]),
        ],
        "nat": {
            "kind": "shared-snat",
            "namespace": "nq-nat",
            "inside_cidr": [list(inside_net), 24],
            "masquerade": snat,
            "cleanup_ids": ["nat:rule:nq-snat", "nat:chain:nq_t06", "nat:table:nq_t06"],
            "rules": [
                {
                    "family": "nft",
                    "table": "nq_t06",
                    "chain": "postrouting",
                    "hook": "postrouting",
                    "expr": {"saddr": list(inside_net), "prefix": 24, "snat": list(snat)},
                    "cleanup_id": "nat:rule:nq-snat",
                }
            ],
        },
        "participants": participants,
        "relays": relays,
        "autonat": {"candidate": "r0", "witnesses": ["r1", "r2"]},
        "cleanup_order": list(GROUPS),
        "bounds": {
            "status": "needs seal",
            "host_cpu": "UNSEALED",
            "host_memory": "UNSEALED",
            "host_disk": "UNSEALED",
            "txn_budget": "UNSEALED",
            "recovery_budget": "UNSEALED",
        },
        "artifacts": {
            "testenv": "ABSENT",
            "run_object": "ABSENT",
            "package": "ABSENT",
            "pxp2p_bin": "ABSENT",
        },
    }
