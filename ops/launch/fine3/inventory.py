"""Inventory schema and deterministic topology planner for N-host fine-3 deployments.

Schema ``fine3-inventory:1`` decouples every role (``validator``, ``store_voter``,
``relay``, ``trunk_home``, ``corpus_origin``, ``corpus_replica``, ``learner``) from
fixed host counts, fixed host names, and single-LAN colocation.

The existing two-Spark (``spark-0`` / ``spark-1``) deployment is represented as one
valid inventory via ``two_spark_inventory()`` while remaining 100% backward compatible.
"""
from __future__ import annotations

import ipaddress
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


INVENTORY_SCHEMA = "fine3-inventory:1"

ROLE_VALIDATOR = "validator"
ROLE_STORE_VOTER = "store_voter"
ROLE_RELAY = "relay"
ROLE_TRUNK_HOME = "trunk_home"
ROLE_CORPUS_ORIGIN = "corpus_origin"
ROLE_CORPUS_REPLICA = "corpus_replica"
ROLE_LEARNER = "learner"

CONTROL_ROLES = frozenset({
    ROLE_VALIDATOR,
    ROLE_STORE_VOTER,
    ROLE_RELAY,
    ROLE_TRUNK_HOME,
    ROLE_CORPUS_ORIGIN,
    ROLE_CORPUS_REPLICA,
})
VALID_ROLES = CONTROL_ROLES | frozenset({ROLE_LEARNER})


class InventoryError(ValueError):
    """Fail-closed validation error for a fleet inventory."""


_PRIVATE_CONTROL_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)


def is_private_or_loopback_ip(addr: str) -> bool:
    """Return True iff ``addr`` is an explicit RFC1918/CGNAT/ULA private or loopback IP literal."""
    text = str(addr or "").strip().strip("[]")
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    return any(ip in net for net in _PRIVATE_CONTROL_NETS)


def _require_ip_literal(addr: str, field_name: str) -> str:
    text = str(addr or "").strip().strip("[]")
    try:
        ip = ipaddress.ip_address(text)
    except ValueError as exc:
        raise InventoryError(f"{field_name} must be a literal IP address, got {addr!r}") from exc
    if ip.is_unspecified or ip.is_multicast:
        raise InventoryError(f"{field_name} cannot be unspecified or multicast: {addr!r}")
    return str(ip)


@dataclass(frozen=True)
class HostSpec:
    name: str
    roles: tuple[str, ...]
    public_addr: str
    private_addr: str
    capacity_class: str
    work_dir: str
    region: str = "default"
    ssh_host: str = ""
    ssh_user: str = ""
    ssh_port: int = 22
    ssh_key: str = ""
    home_dir: str = ""
    port_base: int = 20000
    relay_slots: int = 0
    trunk_home_slots: int = 0
    store_voter_slots: int = 0
    validator_id: str = ""
    python_bin: str = ""
    repo_root: str = ""

    def has_role(self, role: str) -> bool:
        return role in self.roles

    def is_control_host(self) -> bool:
        return any(r in CONTROL_ROLES for r in self.roles)

    def effective_ssh_host(self) -> str:
        return self.ssh_host or self.public_addr


@dataclass(frozen=True)
class FleetInventory:
    schema: str
    run_name: str
    shape: str
    hosts: tuple[HostSpec, ...]
    trunk_authority: str = "legacy_home"
    vpc_only_control: bool = True
    tls_enabled: bool = True
    strict_role_isolation: bool = True
    release_stamp: str = ""
    relay_count: int | None = None
    trunk_home_count: int | None = None
    n_fragments: int = 24
    validator_threshold: int = 1
    allow_single_voter: bool = False
    allow_few_relays: bool = False
    etcd_heartbeat_ms: int = 100
    etcd_election_timeout_ms: int = 1000
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StoreVoterPlan:
    index: int
    voter_name: str
    host_name: str
    region: str
    private_addr: str
    client_port: int
    peer_port: int
    metrics_port: int
    client_url: str
    peer_url: str
    work_dir: str


@dataclass(frozen=True)
class RelayPlan:
    index: int
    region: str
    host_name: str
    public_addr: str
    private_addr: str
    discovery_port: int
    backbone_port: int
    public_params_port: int
    is_voter: bool
    work_dir: str
    cloud_region: str = ""

    @property
    def public_backbone(self) -> str:
        return f"{self.public_addr}:{self.backbone_port}"

    @property
    def private_backbone(self) -> str:
        return f"{self.private_addr}:{self.backbone_port}"


@dataclass(frozen=True)
class TrunkHomePlan:
    index: int
    holder_id: int
    host_name: str
    region: str
    private_addr: str
    dial_relay_index: int
    dial_endpoint: str
    status_port: int
    fragments: tuple[int, ...]
    work_dir: str


@dataclass(frozen=True)
class ValidatorPlan:
    validator_id: str
    host_name: str
    region: str
    private_addr: str
    port: int
    url: str
    work_dir: str


@dataclass(frozen=True)
class CorpusServerPlan:
    name: str
    role: str
    host_name: str
    region: str
    public_addr: str
    private_addr: str
    port: int
    public_url: str
    private_url: str
    upstream_url: str
    work_dir: str


@dataclass(frozen=True)
class LearnerPlan:
    name: str
    host_name: str
    region: str
    capacity_class: str
    work_dir: str
    relay_indices: tuple[int, ...]
    corpus_urls: tuple[str, ...]


@dataclass(frozen=True)
class TopologyPlan:
    inventory: FleetInventory
    store_voters: tuple[StoreVoterPlan, ...]
    relays: tuple[RelayPlan, ...]
    trunk_homes: tuple[TrunkHomePlan, ...]
    validators: tuple[ValidatorPlan, ...]
    corpus_origin: CorpusServerPlan | None
    corpus_replicas: tuple[CorpusServerPlan, ...]
    learners: tuple[LearnerPlan, ...]
    etcd_initial_cluster: str
    etcd_endpoints: tuple[str, ...]
    trunk_home_map: str
    trunk_relays_env: str
    control_dial_map: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema": self.inventory.schema,
            "run_name": self.inventory.run_name,
            "shape": self.inventory.shape,
            "release_stamp": self.inventory.release_stamp,
            "tls_enabled": self.inventory.tls_enabled,
            "vpc_only_control": self.inventory.vpc_only_control,
            "store_voters": [asdict(v) for v in self.store_voters],
            "relays": [asdict(r) for r in self.relays],
            "trunk_homes": [asdict(h) for h in self.trunk_homes],
            "validators": [asdict(v) for v in self.validators],
            "corpus_origin": asdict(self.corpus_origin) if self.corpus_origin else None,
            "corpus_replicas": [asdict(c) for c in self.corpus_replicas],
            "learners": [asdict(l) for l in self.learners],
            "etcd_initial_cluster": self.etcd_initial_cluster,
            "etcd_endpoints": list(self.etcd_endpoints),
            "trunk_home_map": self.trunk_home_map,
            "trunk_relays_env": self.trunk_relays_env,
            "control_dial_map": self.control_dial_map,
        }


def validate_inventory(doc: Mapping[str, Any]) -> FleetInventory:
    """Validate a raw inventory dict fail-closed and return ``FleetInventory``."""
    if not isinstance(doc, Mapping):
        raise InventoryError("inventory must be a JSON object")
    schema = str(doc.get("schema") or "")
    if schema != INVENTORY_SCHEMA:
        raise InventoryError(f"unsupported inventory schema {schema!r} (expected {INVENTORY_SCHEMA!r})")
    run_name = str(doc.get("run_name") or "").strip()
    if not run_name:
        raise InventoryError("inventory.run_name is required")
    shape = str(doc.get("shape") or "").strip()
    if not shape:
        raise InventoryError("inventory.shape is required")

    vpc_only = bool(doc.get("vpc_only_control", True))
    tls_enabled = bool(doc.get("tls_enabled", True))
    strict_isolation = bool(doc.get("strict_role_isolation", True))
    allow_single_voter = bool(doc.get("allow_single_voter", False))
    allow_few_relays = bool(doc.get("allow_few_relays", False))

    raw_hosts = doc.get("hosts")
    if not isinstance(raw_hosts, list) or not raw_hosts:
        raise InventoryError("inventory.hosts must be a non-empty list")

    seen_names: set[str] = set()
    seen_validator_ids: set[str] = set()
    hosts: list[HostSpec] = []
    total_voters = 0
    total_relays = 0
    total_homes = 0
    total_validators = 0
    total_origins = 0

    for idx, row in enumerate(raw_hosts):
        if not isinstance(row, Mapping):
            raise InventoryError(f"hosts[{idx}] must be an object")
        name = str(row.get("name") or "").strip()
        if not name or not name.isascii():
            raise InventoryError(f"hosts[{idx}].name must be non-empty ASCII")
        if name in seen_names:
            raise InventoryError(f"duplicate host name: {name!r}")
        seen_names.add(name)

        raw_roles = row.get("roles")
        if not isinstance(raw_roles, list) or not raw_roles:
            raise InventoryError(f"host {name!r}: roles must be a non-empty list")
        roles_norm: list[str] = []
        for r in raw_roles:
            rs = str(r).strip()
            if rs not in VALID_ROLES:
                raise InventoryError(f"host {name!r}: unknown role {rs!r} (valid: {sorted(VALID_ROLES)})")
            if rs not in roles_norm:
                roles_norm.append(rs)
        roles_t = tuple(roles_norm)

        has_learner = ROLE_LEARNER in roles_t
        has_control = any(r in CONTROL_ROLES for r in roles_t)
        if strict_isolation and has_learner and has_control:
            raise InventoryError(
                f"host {name!r}: learner role cannot be combined with control roles {sorted(set(roles_t) & CONTROL_ROLES)} "
                f"when strict_role_isolation=true"
            )

        pub_addr = _require_ip_literal(str(row.get("public_addr") or ""), f"host {name!r}.public_addr")
        priv_addr = _require_ip_literal(str(row.get("private_addr") or pub_addr), f"host {name!r}.private_addr")
        if vpc_only and has_control and not is_private_or_loopback_ip(priv_addr):
            raise InventoryError(
                f"host {name!r}: control host private_addr={priv_addr!r} must be RFC1918/loopback when vpc_only_control=true"
            )

        cap_class = str(row.get("capacity_class") or ("control-cpu" if has_control and not has_learner else "")).strip()
        if not cap_class:
            raise InventoryError(f"host {name!r}: capacity_class is required")
        work_dir = str(row.get("work_dir") or "").strip()
        if not work_dir:
            raise InventoryError(f"host {name!r}: work_dir is required")

        r_slots = int(row.get("relay_slots", 1 if ROLE_RELAY in roles_t else 0))
        h_slots = int(row.get("trunk_home_slots", 1 if ROLE_TRUNK_HOME in roles_t else 0))
        v_slots = int(row.get("store_voter_slots", 1 if ROLE_STORE_VOTER in roles_t else 0))
        if (ROLE_RELAY in roles_t and r_slots < 1) or (ROLE_RELAY not in roles_t and r_slots != 0):
            raise InventoryError(f"host {name!r}: relay_slots={r_slots} inconsistent with roles={roles_t}")
        if (ROLE_TRUNK_HOME in roles_t and h_slots < 1) or (ROLE_TRUNK_HOME not in roles_t and h_slots != 0):
            raise InventoryError(f"host {name!r}: trunk_home_slots={h_slots} inconsistent with roles={roles_t}")
        if (ROLE_STORE_VOTER in roles_t and v_slots < 1) or (ROLE_STORE_VOTER not in roles_t and v_slots != 0):
            raise InventoryError(f"host {name!r}: store_voter_slots={v_slots} inconsistent with roles={roles_t}")

        val_id = str(row.get("validator_id") or "").strip()
        if ROLE_VALIDATOR in roles_t:
            if not val_id:
                val_id = f"val-{name}"
            if val_id in seen_validator_ids:
                raise InventoryError(f"duplicate validator_id: {val_id!r}")
            seen_validator_ids.add(val_id)
            total_validators += 1

        if ROLE_CORPUS_ORIGIN in roles_t:
            total_origins += 1

        total_voters += v_slots
        total_relays += r_slots
        total_homes += h_slots

        hosts.append(
            HostSpec(
                name=name,
                roles=roles_t,
                public_addr=pub_addr,
                private_addr=priv_addr,
                capacity_class=cap_class,
                work_dir=work_dir,
                region=str(row.get("region") or "default").strip(),
                ssh_host=str(row.get("ssh_host") or "").strip(),
                ssh_user=str(row.get("ssh_user") or "").strip(),
                ssh_port=int(row.get("ssh_port", 22)),
                ssh_key=str(row.get("ssh_key") or "").strip(),
                home_dir=str(row.get("home_dir") or "").strip(),
                port_base=int(row.get("port_base", 20000 + idx * 100)),
                relay_slots=r_slots,
                trunk_home_slots=h_slots,
                store_voter_slots=v_slots,
                validator_id=val_id,
                python_bin=str(row.get("python_bin") or "").strip(),
                repo_root=str(row.get("repo_root") or "").strip(),
            )
        )

    if total_origins > 1:
        raise InventoryError(f"at most 1 corpus_origin host allowed, got {total_origins}")
    valid_voter_counts = (1, 3, 5) if allow_single_voter else (3, 5)
    if total_voters not in valid_voter_counts:
        raise InventoryError(f"store_voter total count must be in {valid_voter_counts}, got {total_voters}")
    min_relays = 1 if allow_few_relays else 3
    if total_relays < min_relays:
        raise InventoryError(f"relay total count must be >= {min_relays}, got {total_relays}")

    declared_r = doc.get("relay_count")
    if declared_r is not None and int(declared_r) != total_relays:
        raise InventoryError(f"inventory.relay_count={declared_r} != total relay slots {total_relays}")
    declared_h = doc.get("trunk_home_count")
    if declared_h is not None and int(declared_h) != total_homes:
        raise InventoryError(f"inventory.trunk_home_count={declared_h} != total trunk_home slots {total_homes}")

    val_threshold = int(doc.get("validator_threshold", max(1, (total_validators // 2) + 1) if total_validators else 1))
    if total_validators > 0 and not (1 <= val_threshold <= total_validators):
        raise InventoryError(
            f"validator_threshold={val_threshold} must be in 1..{total_validators}"
        )

    n_fragments = int(doc.get("n_fragments", 24))
    if n_fragments < 1:
        raise InventoryError(f"n_fragments must be >= 1, got {n_fragments}")

    return FleetInventory(
        schema=schema,
        run_name=run_name,
        shape=shape,
        hosts=tuple(hosts),
        trunk_authority=str(doc.get("trunk_authority") or "legacy_home"),
        vpc_only_control=vpc_only,
        tls_enabled=tls_enabled,
        strict_role_isolation=strict_isolation,
        release_stamp=str(doc.get("release_stamp") or ""),
        relay_count=total_relays,
        trunk_home_count=total_homes,
        n_fragments=n_fragments,
        validator_threshold=val_threshold,
        allow_single_voter=allow_single_voter,
        allow_few_relays=allow_few_relays,
        etcd_heartbeat_ms=int(doc.get("etcd_heartbeat_ms", 100)),
        etcd_election_timeout_ms=int(doc.get("etcd_election_timeout_ms", 1000)),
        extra={k: v for k, v in doc.items() if k not in {
            "schema", "run_name", "shape", "hosts", "trunk_authority", "vpc_only_control",
            "tls_enabled", "strict_role_isolation", "release_stamp", "relay_count",
            "trunk_home_count", "n_fragments", "validator_threshold", "allow_single_voter",
            "allow_few_relays", "etcd_heartbeat_ms", "etcd_election_timeout_ms",
        }},
    )


def load_inventory(path: Path | str) -> FleetInventory:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_inventory(raw)


def plan_topology(inv: FleetInventory) -> TopologyPlan:
    """Deterministically assign ports, endpoints, shards, and dial maps for ``inv``."""
    etcd_scheme = "https" if inv.tls_enabled else "http"
    http_scheme = "https" if inv.tls_enabled else "http"

    # Per-host deterministic port cursor starting from host.port_base
    host_ports: dict[str, int] = {h.name: int(h.port_base) for h in inv.hosts}

    def _next_port(host_name: str) -> int:
        p = host_ports[host_name]
        host_ports[host_name] = p + 1
        return p

    store_voters: list[StoreVoterPlan] = []
    v_idx = 0
    for h in inv.hosts:
        for _ in range(h.store_voter_slots):
            vname = f"v{v_idx}"
            cport = _next_port(h.name)
            pport = _next_port(h.name)
            mport = _next_port(h.name)
            store_voters.append(
                StoreVoterPlan(
                    index=v_idx,
                    voter_name=vname,
                    host_name=h.name,
                    region=h.region,
                    private_addr=h.private_addr,
                    client_port=cport,
                    peer_port=pport,
                    metrics_port=mport,
                    client_url=f"{etcd_scheme}://{h.private_addr}:{cport}",
                    peer_url=f"{etcd_scheme}://{h.private_addr}:{pport}",
                    work_dir=h.work_dir,
                )
            )
            v_idx += 1

    etcd_initial_cluster = ",".join(f"{v.voter_name}={v.peer_url}" for v in store_voters)
    etcd_endpoints = tuple(v.client_url for v in store_voters)

    # Spread voter relays across distinct host regions (round-robin by region)
    # so loss of any single region never removes all voter relays.
    relay_hosts_seq: list[HostSpec] = []
    for h in inv.hosts:
        for _ in range(h.relay_slots):
            relay_hosts_seq.append(h)
    by_region: dict[str, list[int]] = {}
    region_order: list[str] = []
    for idx_r, h in enumerate(relay_hosts_seq):
        reg = h.region or "default"
        if reg not in by_region:
            by_region[reg] = []
            region_order.append(reg)
        by_region[reg].append(idx_r)
    voter_relay_indices: set[int] = set()
    needed_voters = min(len(store_voters), len(relay_hosts_seq))
    while len(voter_relay_indices) < needed_voters:
        progressed = False
        for reg in region_order:
            if len(voter_relay_indices) >= needed_voters:
                break
            bucket = by_region[reg]
            if bucket:
                voter_relay_indices.add(bucket.pop(0))
                progressed = True
        if not progressed:
            break

    relays: list[RelayPlan] = []
    for r_idx, h in enumerate(relay_hosts_seq):
        dport = _next_port(h.name)
        bport = _next_port(h.name)
        pp_port = _next_port(h.name)
        relays.append(
            RelayPlan(
                index=r_idx,
                region=f"r{r_idx}",
                host_name=h.name,
                public_addr=h.public_addr,
                private_addr=h.private_addr,
                discovery_port=dport,
                backbone_port=bport,
                public_params_port=pp_port,
                is_voter=(r_idx in voter_relay_indices),
                work_dir=h.work_dir,
                cloud_region=h.region,
            )
        )

    # Control-to-control dial map: logical public_addr:port -> private_addr:port when distinct
    dial_map_entries: list[str] = []
    for r in relays:
        if r.public_addr != r.private_addr:
            dial_map_entries.append(f"{r.public_backbone}={r.private_backbone}")
    control_dial_map = ",".join(dial_map_entries)

    # Trunk homes: assign fragments round-robin across H homes and dial local/co-regional relay
    trunk_homes: list[TrunkHomePlan] = []
    h_hosts: list[HostSpec] = []
    for h in inv.hosts:
        for _ in range(h.trunk_home_slots):
            h_hosts.append(h)
    n_homes = len(h_hosts)
    for h_idx, h in enumerate(h_hosts):
        # Prefer a relay on the same host, else same region, else h_idx % len(relays)
        same_host = [r for r in relays if r.host_name == h.name]
        same_region = [r for r in relays if (r.cloud_region or r.region) == h.region]
        if same_host:
            chosen_r = same_host[h_idx % len(same_host)]
        elif same_region:
            chosen_r = same_region[h_idx % len(same_region)]
        else:
            chosen_r = relays[h_idx % len(relays)]
        sport = _next_port(h.name)
        frags = tuple(p for p in range(inv.n_fragments) if p % n_homes == h_idx)
        trunk_homes.append(
            TrunkHomePlan(
                index=h_idx,
                holder_id=100 + h_idx,
                host_name=h.name,
                region=h.region,
                private_addr=h.private_addr,
                dial_relay_index=chosen_r.index,
                dial_endpoint=chosen_r.public_backbone,
                status_port=sport,
                fragments=frags,
                work_dir=h.work_dir,
            )
        )

    trunk_relays_env = ",".join(f"r{r.index}={r.public_backbone}" for r in relays)
    if trunk_homes:
        frag_to_ep: dict[int, str] = {}
        for th in trunk_homes:
            for f in th.fragments:
                frag_to_ep[f] = th.dial_endpoint
        trunk_home_map = ",".join(f"{p}={frag_to_ep[p]}" for p in range(inv.n_fragments))
    else:
        trunk_home_map = ""

    # Validators (private VPC mTLS only)
    validators: list[ValidatorPlan] = []
    for h in inv.hosts:
        if h.has_role(ROLE_VALIDATOR):
            vport = _next_port(h.name)
            validators.append(
                ValidatorPlan(
                    validator_id=h.validator_id,
                    host_name=h.name,
                    region=h.region,
                    private_addr=h.private_addr,
                    port=vport,
                    url=f"https://{h.private_addr}:{vport}",
                    work_dir=h.work_dir,
                )
            )
    validators.sort(key=lambda v: v.validator_id)

    # Corpus origin + replicas
    corpus_origin: CorpusServerPlan | None = None
    for h in inv.hosts:
        if h.has_role(ROLE_CORPUS_ORIGIN):
            cport = _next_port(h.name)
            corpus_origin = CorpusServerPlan(
                name=f"origin-{h.name}",
                role=ROLE_CORPUS_ORIGIN,
                host_name=h.name,
                region=h.region,
                public_addr=h.public_addr,
                private_addr=h.private_addr,
                port=cport,
                public_url=f"{http_scheme}://{h.public_addr}:{cport}",
                private_url=f"{http_scheme}://{h.private_addr}:{cport}",
                upstream_url="",
                work_dir=h.work_dir,
            )
            break

    corpus_replicas: list[CorpusServerPlan] = []
    rep_idx = 0
    for h in inv.hosts:
        if h.has_role(ROLE_CORPUS_REPLICA):
            rport = _next_port(h.name)
            upstream = corpus_origin.private_url if corpus_origin is not None else ""
            corpus_replicas.append(
                CorpusServerPlan(
                    name=f"replica-{rep_idx}-{h.name}",
                    role=ROLE_CORPUS_REPLICA,
                    host_name=h.name,
                    region=h.region,
                    public_addr=h.public_addr,
                    private_addr=h.private_addr,
                    port=rport,
                    public_url=f"{http_scheme}://{h.public_addr}:{rport}",
                    private_url=f"{http_scheme}://{h.private_addr}:{rport}",
                    upstream_url=upstream,
                    work_dir=h.work_dir,
                )
            )
            rep_idx += 1

    # Learners: rotated relay list for balanced load & failover; corpus URLs prefer replicas then origin
    all_corpus_urls: list[str] = [c.public_url for c in corpus_replicas]
    if corpus_origin is not None:
        all_corpus_urls.append(corpus_origin.public_url)

    learners: list[LearnerPlan] = []
    l_idx = 0
    n_relays = len(relays)
    for h in inv.hosts:
        if h.has_role(ROLE_LEARNER):
            rotated = tuple((l_idx + offset) % n_relays for offset in range(n_relays))
            # Rotate replicas per learner while keeping origin as final fallback
            if corpus_replicas:
                r_urls = [
                    corpus_replicas[(l_idx + k) % len(corpus_replicas)].public_url
                    for k in range(len(corpus_replicas))
                ]
                if corpus_origin is not None:
                    r_urls.append(corpus_origin.public_url)
                l_corpus = tuple(r_urls)
            else:
                l_corpus = tuple(all_corpus_urls)
            learners.append(
                LearnerPlan(
                    name=h.name,
                    host_name=h.name,
                    region=h.region,
                    capacity_class=h.capacity_class,
                    work_dir=h.work_dir,
                    relay_indices=rotated,
                    corpus_urls=l_corpus,
                )
            )
            l_idx += 1

    return TopologyPlan(
        inventory=inv,
        store_voters=tuple(store_voters),
        relays=tuple(relays),
        trunk_homes=tuple(trunk_homes),
        validators=tuple(validators),
        corpus_origin=corpus_origin,
        corpus_replicas=tuple(corpus_replicas),
        learners=tuple(learners),
        etcd_initial_cluster=etcd_initial_cluster,
        etcd_endpoints=etcd_endpoints,
        trunk_home_map=trunk_home_map,
        trunk_relays_env=trunk_relays_env,
        control_dial_map=control_dial_map,
    )


def two_spark_inventory(
    *,
    spark0_ip: str = "10.0.2.1",
    spark1_ip: str = "10.0.2.2",
    spark1_ssh_host: str = "host-1",
    work_dir: str = "/opt/parallax/work/fine3_run",
    shape: str = "fine3_p20_e96_k10_f7168",
    release_stamp: str = "",
) -> FleetInventory:
    """Represent the existing two-Spark LAN layout as a valid ``fine3-inventory:1``."""
    doc = {
        "schema": INVENTORY_SCHEMA,
        "run_name": "fine3-two-spark",
        "shape": shape,
        "trunk_authority": "legacy_home",
        "vpc_only_control": True,
        "tls_enabled": False,
        "strict_role_isolation": False,  # Two-Spark colocates control + learners on 2 hosts
        "release_stamp": release_stamp,
        "relay_count": 3,
        "trunk_home_count": 3,
        "hosts": [
            {
                "name": "spark-0",
                "region": "lan",
                "roles": ["store_voter", "relay", "corpus_origin", "learner"],
                "public_addr": spark0_ip,
                "private_addr": spark0_ip,
                "capacity_class": "spark-gb10-128",
                "work_dir": work_dir,
                "store_voter_slots": 3,
                "relay_slots": 3,
                "port_base": 20000,
            },
            {
                "name": "spark-1",
                "region": "lan",
                "roles": ["trunk_home", "corpus_replica", "learner"],
                "public_addr": spark1_ip,
                "private_addr": spark1_ip,
                "ssh_host": spark1_ssh_host,
                "capacity_class": "spark-gb10-128",
                "work_dir": work_dir,
                "trunk_home_slots": 3,
                "port_base": 20100,
            },
        ],
    }
    return validate_inventory(doc)


def save_inventory(inv: FleetInventory, path: Path | str) -> None:
    doc = {
        "schema": inv.schema,
        "run_name": inv.run_name,
        "shape": inv.shape,
        "trunk_authority": inv.trunk_authority,
        "vpc_only_control": inv.vpc_only_control,
        "tls_enabled": inv.tls_enabled,
        "strict_role_isolation": inv.strict_role_isolation,
        "release_stamp": inv.release_stamp,
        "relay_count": inv.relay_count,
        "trunk_home_count": inv.trunk_home_count,
        "n_fragments": inv.n_fragments,
        "validator_threshold": inv.validator_threshold,
        "etcd_heartbeat_ms": inv.etcd_heartbeat_ms,
        "etcd_election_timeout_ms": inv.etcd_election_timeout_ms,
        "hosts": [asdict(h) for h in inv.hosts],
        **inv.extra,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
