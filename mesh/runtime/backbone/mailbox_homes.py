"""Owner-region mailbox homes: the evidence plane split by OWNER region.

Production 2026-09-20: every relay ran ``MESH_BACKBONE_PLANE_HOME=1`` and every
trainer dialed ONE canonical relay (the wrapper seals
``MESH_BACKBONE_REGION=relay_d`` on every box, so
``_backbone_endpoint_for_this_node()`` picked relay_d everywhere), so all
``evidence_batch`` mail for all owner composers landed on relay_d's sqlite
mailbox (125k rows / 19.8 GB) while the other three relays held none.

This module is the ONE parser both sides share:

* ``MESH_BACKBONE_OWNER_REGION_MAP="node:region,..."`` (or a JSON object
  ``{"node": "region"}``) -- which relay REGION homes the mailboxes of the
  composers on ``node``. Rendered by ``ops/a1/gen_prod_wrappers.py`` from the
  roster's region column for every OWNER node, on every wrapper (learners
  need it to route their Delivers, owners to know where to Poll).
* composer -> node through ``MESH_OWNER_NODE_COMPOSER_MAP`` (the sealed
  node -> composer-base layout) with ``MESH_FEDERATED_RELORA_NODE_SPAN``;
  ``composer_id // span`` when no layout is sealed (identity layout).
* region -> canonical endpoint through ``MESH_BACKBONE_CSRDA_RELAYS``
  (fallback ``MESH_BACKBONE_ENDPOINTS``), the same ``region=host:port`` pin
  every trainer already carries. The client dials the canonical endpoint
  through ``client._channel`` so ``MESH_BACKBONE_DIAL_MAP`` (NAT'd boxes via
  their regional mux) applies unchanged.

A composer whose node is NOT in the map keeps the legacy home: the relay its
connection dialed. An empty / absent map is byte-for-byte the old behaviour
(rollback = drop the env key).
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping

OWNER_REGION_MAP_ENV = "MESH_BACKBONE_OWNER_REGION_MAP"
NODE_LAYOUT_ENV = "MESH_OWNER_NODE_COMPOSER_MAP"
NODE_SPAN_ENV = "MESH_FEDERATED_RELORA_NODE_SPAN"


def parse_owner_region_map(raw: str | None) -> dict[int, str]:
    """``"3:relay_a,4:relay_a,10:relay_c"`` (``=`` accepted as the separator) or a
    JSON object -> ``{node_id: region}``. Duplicate nodes with different
    regions and empty regions are refused: a wrong map silently strands
    evidence, so it fails at boot instead."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        loaded = json.loads(raw)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{OWNER_REGION_MAP_ENV}: JSON form must be an object")
        pairs = list(loaded.items())
    else:
        pairs = []
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            sep = ":" if ":" in chunk else "="
            if sep not in chunk:
                raise ValueError(
                    f"{OWNER_REGION_MAP_ENV}: entry {chunk!r} must be node:region"
                )
            pairs.append(tuple(chunk.split(sep, 1)))
    out: dict[int, str] = {}
    for key, value in pairs:
        node = int(str(key).strip())
        region = str(value).strip()
        if not region:
            raise ValueError(f"{OWNER_REGION_MAP_ENV}: node {node} has an empty region")
        if node in out and out[node] != region:
            raise ValueError(
                f"{OWNER_REGION_MAP_ENV}: node {node} mapped to both "
                f"{out[node]!r} and {region!r}"
            )
        out[node] = region
    return out


def _regions_from_pin(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        region, endpoint = chunk.split("=", 1)
        if region.strip() and endpoint.strip():
            out[region.strip()] = endpoint.strip()
    return out


def _id_pin_rows(env: Mapping[str, str]) -> list[dict[str, str]]:
    id_raw = (env.get("MESH_BACKBONE_RELAY_IDS") or "").strip()
    if not id_raw:
        return []
    from mesh.runtime.trunk_home_map import parse_relay_id_pin

    try:
        return parse_relay_id_pin(id_raw)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def ambiguous_relay_regions(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Region names carried by more than one relay id.

    [DECISION] Such a name is not a dial alias. It is omitted from the
    region map and refused only when an owner map selects it.
    """
    env = os.environ if env is None else env
    grouped: dict[str, set[str]] = {}
    for row in _id_pin_rows(env):
        region = row["region"]
        if region:
            grouped.setdefault(region, set()).add(row["relay_id"])
    return frozenset(region for region, ids in grouped.items() if len(ids) > 1)


def parse_relay_regions(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """``region -> canonical endpoint`` from ``MESH_BACKBONE_CSRDA_RELAYS``
    (fallback ``MESH_BACKBONE_ENDPOINTS``): everything after the FIRST ``=``
    is the endpoint, exactly the trainer's parse.

    ``MESH_BACKBONE_RELAY_IDS`` (``relay_id=region@endpoint``) contributes
    the same region map when the region names exactly one relay id. When
    both forms name that region, the endpoint hints must agree. A region
    shared by two relay ids is omitted (it is not an alias).
    """
    env = os.environ if env is None else env
    raw = (
        (env.get("MESH_BACKBONE_CSRDA_RELAYS") or "").strip()
        or (env.get("MESH_BACKBONE_ENDPOINTS") or "").strip()
    )
    out = _regions_from_pin(raw)
    rows = _id_pin_rows(env)
    if not rows:
        return out
    ambiguous = ambiguous_relay_regions(env)
    for region in ambiguous:
        # [DECISION] Drop a CSRDA endpoint for a shared region too. The
        # name must not silently pick one relay.
        out.pop(region, None)
    for row in rows:
        region = row["region"]
        if not region or region in ambiguous:
            continue
        previous = out.get(region)
        if previous is not None and previous != row["endpoint"]:
            raise ValueError(f"inconsistent relay endpoint for {region}")
        out[region] = row["endpoint"]
    return out


def parse_relay_identities(env: Mapping[str, str] | None = None) -> dict[str, dict[str, str]]:
    """``relay_id -> {region, endpoint}`` from ``MESH_BACKBONE_RELAY_IDS``.

    Empty when the id pin is unset (legacy launches keep endpoint identity).
    """
    env = os.environ if env is None else env
    raw = (env.get("MESH_BACKBONE_RELAY_IDS") or "").strip()
    if not raw:
        return {}
    from mesh.runtime.trunk_home_map import parse_relay_id_pin

    return {
        row["relay_id"]: {"region": row["region"], "endpoint": row["endpoint"]}
        for row in parse_relay_id_pin(raw)
    }


def parse_node_layout(raw: str | None) -> dict[int, int]:
    """``MESH_OWNER_NODE_COMPOSER_MAP`` -> ``{node_id: composer_base}``."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    loaded = json.loads(raw)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{NODE_LAYOUT_ENV} must be a JSON object")
    return {int(k): int(v) for k, v in loaded.items()}


SPARE_HOME_IDS_ENV = "MESH_BACKBONE_SPARE_HOME_IDS"


def parse_id_set(raw: str | None) -> frozenset[int]:
    """``"25-39"`` / ``"25,26,30-32"`` -> the sealed spare node ids."""
    out: set[int] = set()
    for chunk in (raw or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            lo_i, hi_i = int(lo), int(hi)
            if hi_i < lo_i:
                raise ValueError(f"{SPARE_HOME_IDS_ENV}: bad range {chunk!r}")
            out.update(range(lo_i, hi_i + 1))
        else:
            out.add(int(chunk))
    return frozenset(out)


class MailboxHomes:
    """Resolve which relay region / endpoint homes a composer's mailbox.

    Homes are STATIC for a generation: every input is sealed at render time
    and read once at boot, identically by every sender (trainer) and
    receiver (relay). A mailbox home never moves at runtime -- a Poll
    cursor and its acks are sequences of ONE relay's mailbox, so moving a
    live composer's home would skip or ack away unread rows.

    * ``MESH_BACKBONE_OWNER_REGION_MAP``: ``node:region`` measured at render
      time (``ops/fleet/measure_relay_homes.py``). A node that may hold an
      owner slot later (an adopter) must be in it FROM LAUNCH -- its home
      is then the same before and after promotion.
    * ``MESH_BACKBONE_SPARE_HOME_IDS``: the sealed spare ids (fresh joiner
      identities, position == id). A spare id not in the map is homed by
      :func:`deterministic_region` over the map's sealed region set, which
      every party computes identically; a joiner on that id is homed there
      from its first Poll.
    * composer -> node: the sealed layout for launch bases; a base outside
      the layout is the spare identity ``base // span`` only when that id is
      a sealed spare (anything else -> legacy home, never a guess).

    Unmapped, non-spare nodes keep the legacy home (the relay they dial);
    an absent map is byte-for-byte the legacy behaviour.
    """

    def __init__(
        self,
        owner_regions: Mapping[int, str],
        *,
        relay_regions: Mapping[str, str] | None = None,
        span: int = 8,
        layout: Mapping[int, int] | None = None,
        spare_ids=(),
        ambiguous_regions=(),
    ) -> None:
        self.owner_regions = {int(k): str(v) for k, v in dict(owner_regions).items()}
        self.relay_regions = dict(relay_regions or {})
        self.ambiguous_regions = frozenset(str(region) for region in ambiguous_regions)
        self.span = max(1, int(span))
        self.layout = {int(k): int(v) for k, v in dict(layout or {}).items()}
        self._base_to_node = {base: node for node, base in self.layout.items()}
        self.spare_ids = frozenset(int(n) for n in spare_ids)
        clash = sorted(self.spare_ids & set(self.layout))
        if clash:
            raise ValueError(f"{SPARE_HOME_IDS_ENV}: spare id(s) {clash} are launch nodes")
        # The spare rule's region set is the SEALED map's (identical on
        # every wrapper and relay), never a party's local relay pin table.
        self._sealed_regions = sorted(set(self.owner_regions.values()))

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None, *, strict: bool = True
    ) -> "MailboxHomes":
        """``strict``: every mapped region must be a pinned relay (the client
        must be able to dial it); relays pass ``strict=False`` because their
        region -> endpoint table is the ``--peer`` map, not the trainer pin."""
        env = os.environ if env is None else env
        owner_regions = parse_owner_region_map(env.get(OWNER_REGION_MAP_ENV))
        relay_regions = parse_relay_regions(env)
        ambiguous = ambiguous_relay_regions(env)
        span = int((env.get(NODE_SPAN_ENV) or "8").strip() or 8)
        layout = parse_node_layout(env.get(NODE_LAYOUT_ENV))
        spare_ids = parse_id_set(env.get(SPARE_HOME_IDS_ENV)) if owner_regions else frozenset()
        homes = cls(
            owner_regions, relay_regions=relay_regions, span=span, layout=layout,
            spare_ids=spare_ids, ambiguous_regions=ambiguous,
        )
        if strict and owner_regions:
            selected = sorted({r for r in owner_regions.values() if r in ambiguous})
            if selected:
                raise ValueError(f"ambiguous region alias {selected[0]}")
            missing = sorted(
                {r for r in owner_regions.values() if r not in relay_regions}
            )
            if missing:
                raise ValueError(
                    f"{OWNER_REGION_MAP_ENV} names region(s) {missing} that are "
                    "not in MESH_BACKBONE_CSRDA_RELAYS / MESH_BACKBONE_ENDPOINTS"
                )
        return homes

    def __bool__(self) -> bool:
        return bool(self.owner_regions)

    def digest(self) -> str:
        """sha256 of every resolution input: equal digests on two parties
        => identical homes for every composer (a pre-flight check)."""
        import hashlib

        canon = json.dumps({
            "span": self.span,
            "layout": sorted(self.layout.items()),
            "map": sorted(self.owner_regions.items()),
            "spares": sorted(self.spare_ids),
        }, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()

    def node_of(self, composer_id: int) -> int | None:
        """The fleet node holding ``composer_id``: the sealed layout's node
        for a launch base; for a base outside the layout, the SEALED spare
        identity ``base // span`` (position == id), else ``None`` = legacy
        home (spare ids never overlap launch nodes: checked at init)."""
        cid = int(composer_id)
        if cid < 0:
            return None
        base = cid - cid % self.span
        if self.layout:
            node = self._base_to_node.get(base)
            if node is not None:
                return node
            spare = base // self.span
            # Only a SEALED spare id resolves outside the layout (never a
            # guess; an unsealed base keeps the legacy home as before).
            return spare if spare in self.spare_ids else None
        return base // self.span

    def region_of(self, composer_id: int, *, node_id: int | None = None) -> str | None:
        """Home region for the composer (``node_id`` when the caller knows
        it, e.g. a relay's membership row), else ``None`` = legacy home."""
        if not self.owner_regions:
            return None
        node = int(node_id) if node_id is not None else self.node_of(composer_id)
        if node is None:
            return None
        region = self.owner_regions.get(int(node))
        if region is None and int(node) in self.spare_ids:
            region = deterministic_region(int(node), self._sealed_regions)
        return region

    def endpoint_of(self, composer_id: int) -> str | None:
        region = self.region_of(composer_id)
        if region is None:
            return None
        if region in self.ambiguous_regions:
            raise ValueError(f"ambiguous region alias {region}")
        return self.relay_regions.get(region)

    def regions(self) -> set[str]:
        return set(self.owner_regions.values())


def deterministic_region(node_id: int, regions) -> str | None:
    """Fixed home for a sealed spare id: sha256 of the id over the SORTED
    region set (identical on every party holding the same sealed map).
    ``None`` when there are no regions."""
    import hashlib

    ordered = sorted({str(r) for r in regions if str(r)})
    if not ordered:
        return None
    h = int.from_bytes(
        hashlib.sha256(f"mesh-home:{int(node_id)}".encode()).digest()[:8], "big"
    )
    return ordered[h % len(ordered)]


# --------------------------------------------------------------------------
# Home relay by measured RTT (b129 RCA part B, F-B3)
# --------------------------------------------------------------------------
#
# The roster's region column is a provider label, not a network position:
# in start035 three learners sat 200-300 ms from their roster relay while a
# different relay was 48-91 ms away, and their EVL consumers never caught
# up. Every home -- the owner mailbox map, each box's physical ingress and
# EVL relay -- is chosen by measured RTT ONCE, at render time
# (``ops/fleet/measure_relay_homes.py`` probes every box -> every relay)
# and sealed for the generation. Nothing moves at runtime: a Poll cursor
# and its acks are sequences of one relay's mailbox.
#
# Determinism: the pick depends only on the measured table and the hint
# (the roster region): lowest RTT wins; the hint is kept unless a
# candidate beats it by ``max(margin_ms, margin_frac * hint_rtt)``
# (hysteresis: measurement noise never flaps a home between renders);
# exact ties break by region name. Unreachable relays (``None``) are never
# picked.

HOME_MARGIN_MS = 15.0
HOME_MARGIN_FRAC = 0.2


def pick_home_by_rtt(
    measured: Mapping[str, float | None],
    *,
    hint: str | None = None,
    margin_ms: float = HOME_MARGIN_MS,
    margin_frac: float = HOME_MARGIN_FRAC,
) -> str | None:
    """Deterministic home region from ``{region: rtt_ms or None}``.

    Returns ``None`` when nothing is reachable (caller keeps its current
    home). ``hint`` (the configured/roster home) is kept while no reachable
    candidate is better by the hysteresis margin.
    """
    reachable = {
        str(r): float(v) for r, v in dict(measured).items()
        if v is not None and math.isfinite(float(v)) and float(v) >= 0.0
    }
    if not reachable:
        return None
    best = min(sorted(reachable), key=lambda r: reachable[r])
    if hint is not None and str(hint) in reachable:
        hint_rtt = reachable[str(hint)]
        margin = max(float(margin_ms), float(margin_frac) * hint_rtt)
        if reachable[best] + margin > hint_rtt:
            return str(hint)
    return best
