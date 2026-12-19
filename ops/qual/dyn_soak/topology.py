"""Wave 0 topology for the dyn soak harness.

Real Stage 1 discovery does not exist yet. This module only describes the fleet
the harness brings up: etcd voters, stub relays (later ``run_backbone`` + pxp2p),
and stub trainers (later the participant container). A private backend network
is a property of a link, per the 2026-10-01 design ruling: relays that share a
backend-network id talk on that private path; every other pair uses the public
path. Nothing here hardcodes a backend address.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class TopologyError(ValueError):
    """The topology document is not a legal Wave 0 fleet."""


def _nonempty(value, what: str) -> str:
    text = str(value).strip()
    if not text or any(ch.isspace() for ch in text):
        raise TopologyError(f"{what} must be a non-empty token without spaces")
    return text


@dataclass
class RelaySpec:
    """One relay-role peer. ``backend_networks`` are ids, not addresses."""

    index: int
    region: str
    capacity: int
    backend_networks: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"relay{self.index}"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "region": self.region,
            "capacity": self.capacity,
            "backend_networks": list(self.backend_networks),
        }


@dataclass
class TrainerSpec:
    """One trainer. Trainers that share ``nat_group`` share one SNAT egress."""

    index: int
    nat_group: str

    @property
    def name(self) -> str:
        return f"trainer{self.index}"

    def to_dict(self) -> dict:
        return {"index": self.index, "nat_group": self.nat_group}


@dataclass
class Topology:
    run_id: str
    relays: list[RelaySpec]
    trainers: list[TrainerSpec]
    etcd_voters: int = 3
    bootstrap_relay: int = 0
    session_ttl_s: float = 15.0
    heartbeat_s: float = 1.0

    def __post_init__(self) -> None:
        self.relays = list(self.relays)
        self.trainers = list(self.trainers)
        self.validate()

    def validate(self) -> None:
        self.run_id = _nonempty(self.run_id, "run_id")
        if self.etcd_voters not in (3, 5):
            raise TopologyError(f"etcd_voters must be 3 or 5, got {self.etcd_voters}")
        if not self.relays:
            raise TopologyError("at least one relay is required")
        seen: set[int] = set()
        for relay in self.relays:
            if relay.index < 0 or relay.index in seen:
                raise TopologyError(f"relay index {relay.index} is duplicate or negative")
            seen.add(relay.index)
            relay.region = _nonempty(relay.region, f"{relay.name} region")
            if int(relay.capacity) < 1:
                raise TopologyError(f"{relay.name} capacity must be >= 1")
            relay.capacity = int(relay.capacity)
            cleaned = []
            for net in relay.backend_networks:
                ident = _nonempty(net, f"{relay.name} backend network")
                if ident in ("public", "backend-control"):
                    raise TopologyError(f"{relay.name} backend id {ident!r} is reserved")
                cleaned.append(ident)
            relay.backend_networks = cleaned
        if self.bootstrap_relay not in seen:
            raise TopologyError(f"bootstrap relay {self.bootstrap_relay} is not in the relay set")
        trainers: set[int] = set()
        for trainer in self.trainers:
            if trainer.index < 0 or trainer.index in trainers:
                raise TopologyError(f"trainer index {trainer.index} is duplicate or negative")
            trainers.add(trainer.index)
            trainer.nat_group = _nonempty(trainer.nat_group, f"{trainer.name} nat_group")
        try:
            self.session_ttl_s = float(self.session_ttl_s)
            self.heartbeat_s = float(self.heartbeat_s)
        except (TypeError, ValueError) as exc:
            raise TopologyError("session_ttl_s and heartbeat_s must be numbers") from exc
        if self.heartbeat_s <= 0 or self.session_ttl_s <= self.heartbeat_s:
            raise TopologyError("require session_ttl_s > heartbeat_s > 0")
        # The stub relay CLI takes an integer second TTL. Keep a whole second of slack.
        if int(self.session_ttl_s) < 1:
            raise TopologyError("session_ttl_s must be at least 1 second")

    def relay(self, index: int) -> RelaySpec:
        for item in self.relays:
            if item.index == index:
                return item
        raise TopologyError(f"no relay {index}")

    def relay_by_name(self, name: str) -> RelaySpec:
        if not name.startswith("relay"):
            raise TopologyError(f"{name} is not a relay")
        return self.relay(int(name.removeprefix("relay")))

    def bootstrap(self) -> RelaySpec:
        return self.relay(self.bootstrap_relay)

    def nat_groups(self) -> dict[str, list[TrainerSpec]]:
        groups: dict[str, list[TrainerSpec]] = {}
        for trainer in self.trainers:
            groups.setdefault(trainer.nat_group, []).append(trainer)
        return groups

    def backend_network_ids(self) -> list[str]:
        found: list[str] = []
        for relay in self.relays:
            for ident in relay.backend_networks:
                if ident not in found:
                    found.append(ident)
        return found

    def shared_backends(self, a: int, b: int) -> list[str]:
        """Backend-network ids the two relays both sit on (link property)."""
        left = set(self.relay(a).backend_networks)
        right = set(self.relay(b).backend_networks)
        return sorted(left & right)

    def link_kind(self, a: int, b: int) -> str:
        """``private`` when the relays share a backend-network id, else ``public``."""
        if a == b:
            raise TopologyError("a relay has no link to itself")
        return "private" if self.shared_backends(a, b) else "public"

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "etcd_voters": self.etcd_voters,
            "bootstrap_relay": self.bootstrap_relay,
            "session_ttl_s": self.session_ttl_s,
            "heartbeat_s": self.heartbeat_s,
            "relays": [item.to_dict() for item in self.relays],
            "trainers": [item.to_dict() for item in self.trainers],
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = _dump(self.to_dict(), target.suffix)
        target.write_text(text)

    @classmethod
    def load(cls, path: str | Path) -> Topology:
        target = Path(path)
        return cls.from_dict(_load(target.read_text(), target.suffix))

    @classmethod
    def from_dict(cls, raw: dict) -> Topology:
        if not isinstance(raw, dict):
            raise TopologyError("topology must be a mapping")
        return cls(
            run_id=raw.get("run_id", "dynsoak"),
            relays=_relays(raw.get("relays")),
            trainers=_trainers(raw.get("trainers", [])),
            etcd_voters=int(raw.get("etcd_voters", raw.get("etcd", {}).get("voters", 3) if isinstance(raw.get("etcd"), dict) else raw.get("etcd_voters", 3))),
            bootstrap_relay=int(raw.get("bootstrap_relay", raw.get("bootstrap", 0))),
            session_ttl_s=raw.get("session_ttl_s", raw.get("session_ttl", 15)),
            heartbeat_s=raw.get("heartbeat_s", raw.get("heartbeat", 1)),
        )


def _relays(raw) -> list[RelaySpec]:
    if raw is None:
        raise TopologyError("relays are required")
    if isinstance(raw, dict):
        count = int(raw["count"])
        regions = raw.get("regions", raw.get("region", "local"))
        if isinstance(regions, str):
            regions = [regions] * count
        if len(regions) != count:
            raise TopologyError("relays.regions length must equal relays.count")
        capacity = raw.get("capacity", 64)
        if isinstance(capacity, int):
            capacity = [capacity] * count
        if len(capacity) != count:
            raise TopologyError("relays.capacity length must equal relays.count")
        backs = raw.get("backend_networks", [[] for _ in range(count)])
        if len(backs) != count:
            raise TopologyError("relays.backend_networks length must equal relays.count")
        specs = []
        for i in range(count):
            specs.append(RelaySpec(i, str(regions[i]), int(capacity[i]), _net_list(backs[i])))
        return specs
    if isinstance(raw, list):
        specs = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                raise TopologyError("each relay must be a mapping")
            specs.append(RelaySpec(
                int(item.get("index", i)),
                str(item.get("region", "local")),
                int(item.get("capacity", 64)),
                _net_list(item.get("backend_networks", [])),
            ))
        return specs
    raise TopologyError("relays must be a list or a {count, regions, capacity, backend_networks} mapping")


def _net_list(raw) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        return [raw]
    return [str(item) for item in raw if str(item).strip()]


def _trainers(raw) -> list[TrainerSpec]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        count = int(raw.get("count", 0))
        groups = raw.get("nat_groups", raw.get("nat_group", "nat0"))
        if isinstance(groups, str):
            groups = [groups] * count
        if len(groups) != count:
            raise TopologyError("trainers.nat_groups length must equal trainers.count")
        return [TrainerSpec(i, str(groups[i])) for i in range(count)]
    if isinstance(raw, list):
        specs = []
        for i, item in enumerate(raw):
            if isinstance(item, str):
                specs.append(TrainerSpec(i, item))
            else:
                specs.append(TrainerSpec(int(item.get("index", i)), str(item.get("nat_group", "nat0"))))
        return specs
    raise TopologyError("trainers must be a list or a {count, nat_groups} mapping")


def _load(text: str, suffix: str) -> dict:
    if suffix.lower() in {".yaml", ".yml"}:
        import yaml
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise TopologyError("topology root must be a mapping")
    return data


def _dump(data: dict, suffix: str) -> str:
    if suffix.lower() in {".yaml", ".yml"}:
        import yaml

        class _Dumper(yaml.SafeDumper):
            def ignore_aliases(self, _data):
                return True

        return yaml.dump(data, Dumper=_Dumper, sort_keys=False)
    return json.dumps(data, indent=2, sort_keys=False) + "\n"
