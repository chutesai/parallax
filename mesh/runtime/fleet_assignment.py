"""Derived fleet-assignment state: what every node IS right now, from the LIVE sources.

Launch is file-driven (the roster TSV that ``ops/a1/gen_prod_wrappers.py`` tiles into
composer blocks, the sealed ``WRAPPERS.json`` env, the start-line ``plan.json``, the
syncer homes' ``roster.json``, the relay ``fabric_syncer.env``), but ownership MOVES
while a generation runs: the relay AssignmentStore's ACTIVE/PENDING ``OwnerAssignment``
records are the live truth of which physical node holds which checkpoint block, the
start-line coordinator (``ops/fleet/owner_failover.py``) records every transition it
observes under ``<launch>/failover/<slot>/``, and the operator CLI
(``ops/fleet/fleet_assignment.py``) records evictions/joins/demotions under
``<launch>/fleet_assignment/``. Nothing wrote that live truth back into the launch
files, so every roll started from a stale roster. This module is the single derived
document (``fleet_state.json``) and the renderer of the NEXT roll's static inputs.

Pure functions (no I/O, no env): ``compute_fleet_state``, ``render_generation``,
``verify_rendered``. Loaders: ``load_wrappers`` / ``load_plan`` / ``load_receipts`` /
``load_assignment_document`` (files) and ``FleetInputs.from_relay`` (any relay client
exposing ``read()`` -> (active, pending) and optionally ``members()``/``heads()``).

fleet_state.json (schema ``fleet_state:1``)
------------------------------------------
``nodes[]``: ``node_id``, ``name``, ``ssh_target``, ``ssh_identity``, ``region``,
``launch_role`` (the sealed role), ``role`` in owner|learner|standby|joiner|retired|
departed, ``checkpoint_slots`` (a LIST: the record algebra allows one block per node
today -- see ``multi_block_holders`` -- but the document is ready for more),
``pending_checkpoint_slots``, ``composer_start``/``composer_end``, ``data_slot``,
``data_slot_released``, ``trunk_node_id``, ``liveness`` in live|degraded|dead|departed|
unknown, ``present_ranks``, ``step``, ``transition`` (the slot machine's latest phase
for a block this node is party to). ``slots[]``: one row per checkpoint block with its
holder, composers, writer term, retired flag, pending holder and transition phase.
``digest`` is blake2b-16 over the canonical body (``version``/``derived_at`` excluded),
so two computations from the same sources are byte-identical; ``write_fleet_state``
bumps ``version`` only when the digest changes (idempotent write-back).

Render (``render_generation``) -> the NEXT roll's inputs
--------------------------------------------------------
The next generation is a FRESH identity layout: ``gen_prod_wrappers.py`` tiles
composer blocks by roster POSITION with owners first, and ``identity_assignment``
binds checkpoint slot ``b`` to physical node ``b``, so a live holder of block ``b``
whose id is not ``b`` (an adopter) is RENUMBERED to ``b`` (its ssh target, name,
identity, region and grad_accum carry over; a displaced node takes the freed id).
Rendered files (all deterministic, digest-stamped in ``RENDER_MANIFEST.json``):
``roster.tsv``, ``roster.json``, ``plan_members.json``, ``node_env_overrides.json``,
``fabric_syncer.env.delta``, ``assignment_seed.json`` (the identity map the new
generation starts from, the previous chain head, the node renumbering, and whether
``scripts/assignment_carryover.py`` must run: it must NOT -- identity equals live).
A retired block with no adopter is a BLOCKER (the modulus would shrink and every
expert would remap); the roster is then written as ``roster.BLOCKED.tsv``.

Flags (read by the hook/CLI, never by the pure functions):
  MESH_FLEET_ASSIGNMENT_WRITEBACK=1|0   (1: the coordinator hook renders after every
                                         tick whose state digest changed; 0 disables)
  MESH_FLEET_ASSIGNMENT_RENDER_DIR      (override the render directory; default
                                         ``<release>_live/assignment`` -- the sealed
                                         release tree must not gain files:
                                         release_bundle.verify refuses it)
  MESH_FLEET_ASSIGNMENT_RELEASE_DIR     (the sealed release directory when the launch
                                         directory is not ``<release>/start_line``)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from mesh.runtime.owner_assignment import (
    OwnerAssignment,
    assignment_digest,
    derive_node_layout,
    identity_assignment,
)

FLEET_STATE_SCHEMA = "fleet_state:1"
RENDER_SCHEMA = "fleet_assignment_render:1"
RECEIPT_SCHEMA = "fleet_assignment_receipt:1"
SEED_SCHEMA = "assignment_seed:1"
ROLES = ("owner", "learner", "standby", "joiner", "retired", "departed")
LIVENESS = ("live", "degraded", "dead", "departed", "unknown")
# Coordinator slot-machine phases, latest first (ops/fleet/owner_failover.py PHASES).
SLOT_PHASES = ("done", "aborted", "active", "proposed", "ceremony", "adopter", "retired",
               "fenced", "drained", "handoff_intent", "evidence", "suspect")
STATE_DIR = "fleet_assignment"
STATE_FILE = "fleet_state.json"
MANIFEST_FILE = "RENDER_MANIFEST.json"
NODE_SPAN_DEFAULT = 8
DEFAULT_GRAD_ACCUM = 24
# gen_prod_wrappers.py: max_tokens_per_step = grad_accum x 8 x 4096 x 2.5
SEQ_LEN = 4096
THROUGHPUT_MARGIN = 2.5
OWNER_ROLE_ENV = {
    "MESH_PX_NODE_WEIGHT": ("1", "0"),
    "MESH_FLEET_CHECKPOINT": ("1", "0"),
    "MESH_SAVE_EVERY": ("1536", "0"),
    "MESH_FEDERATED_RELORA_GENESIS_CENSUS": ("1", "0"),
    "MESH_PX_CSRDA_OPPORTUNISTIC": ("0", "1"),
    "MESH_PX_CSRDA_DEPTH2": ("1", "0"),
    "MESH_CHECKPOINT_SAFE_RECLAIM": ("1", "0"),
}
MULTI_BLOCK_BLOCKER = (
    "mesh.runtime.owner_assignment.validate_assignment refuses a non-injective "
    "checkpoint_slot_to_node ('a physical node holds two logical checkpoint slots') and a "
    "non-injective slot_to_holder; promote_block maps a block onto node_composer_base(node)+lane, "
    "so two blocks on one node collide composer-for-composer. Supporting a multi-block holder "
    "needs per-(node, block) composer sub-blocks (or 2x composer ids per node), one "
    "FleetCheckpointCoordinator per held slot, and per-block presave/holds_any classification; "
    "the record digest algebra is fleet-wide, so this is a new generation's contract, not a patch."
)


class FleetAssignmentError(ValueError):
    """A structurally invalid input or a refused operation (fail closed)."""


# ---------------------------------------------------------------- digests / io ----


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_of(value: Any) -> str:
    return hashlib.blake2b(canonical_json(value).encode("utf-8"), digest_size=16).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


# --------------------------------------------------------------------- inputs ----


@dataclass
class FleetInputs:
    """Everything ``compute_fleet_state`` consumes. Every field is optional; the
    document says which sources it saw (``sources``)."""

    wrappers: dict | None = None            # WRAPPERS.json
    plan: dict | None = None                # start-line plan.json
    roster_json: dict | None = None         # syncer homes' roster.json (grad_accum, weights, spares)
    active: OwnerAssignment | None = None   # relay ACTIVE record
    pending: OwnerAssignment | None = None  # relay PENDING record
    receipts: dict = field(default_factory=dict)   # load_receipts(launch_dir)
    presence: dict = field(default_factory=dict)   # node -> {present, ranks, step, last_seen}
    members: list = field(default_factory=list)    # relay members rows (composer_id, node_id, ...)
    retired_composers: set = field(default_factory=set)
    heads: dict = field(default_factory=dict)      # promotion heads {key: record}
    run_id: str = ""
    generation: str = ""
    launch_id: str = ""

    @classmethod
    def from_relay(cls, client, **kwargs) -> "FleetInputs":
        """``client.read()`` -> (active, pending); optional ``members()`` and
        ``heads(keys=None)``; optional ``retired_composers()``."""
        active, pending = client.read()
        extra: dict = {}
        for name in ("members", "retired_composers"):
            take = getattr(client, name, None)
            if callable(take):
                extra[name] = take()
        take = getattr(client, "heads", None)
        if callable(take):
            extra["heads"] = dict(take())
        if "retired_composers" in extra:
            extra["retired_composers"] = set(int(c) for c in extra["retired_composers"])
        return cls(active=active, pending=pending, **extra, **kwargs)


def load_wrappers(path: Path) -> dict:
    doc = _read_json(path)
    if not isinstance(doc, dict) or "wrappers" not in doc or "topology" not in doc:
        raise FleetAssignmentError(f"{path} is not a WRAPPERS.json document")
    return doc


def load_plan(path: Path) -> dict:
    doc = _read_json(path)
    if not isinstance(doc, dict) or "members" not in doc:
        raise FleetAssignmentError(f"{path} is not a start-line plan")
    return doc


def load_assignment_document(path: Path) -> tuple[OwnerAssignment | None, OwnerAssignment | None]:
    """The coordinator-delivered ``owner_assignment.json`` (active + pending records)
    or ``assignment_last_good.json``; a bare record JSON is accepted as ACTIVE."""
    doc = _read_json(path)
    if not isinstance(doc, dict):
        raise FleetAssignmentError(f"{path} is not an assignment document")
    if "slot_to_holder" in doc:
        return OwnerAssignment.from_json_dict(doc), None
    active = OwnerAssignment.from_json_dict(doc["active"]) if doc.get("active") else None
    pending = OwnerAssignment.from_json_dict(doc["pending"]) if doc.get("pending") else None
    return active, pending


def load_receipts(launch_dir: Path) -> dict:
    """Every durable receipt the coordinator and the CLI wrote under the launch dir."""
    launch_dir = Path(launch_dir)
    out: dict = {"slots": {}, "adopter_receipts": {}, "evicted": {}, "demoted": {}, "joined": {},
                 "purged": {}, "handoff_request": None, "cli": []}
    failover = launch_dir / "failover"
    if failover.is_dir():
        for path in sorted(failover.iterdir()):
            if path.is_dir() and path.name.isdigit():
                phases = {}
                for phase in SLOT_PHASES + ("intent", "adopter_hold", "retries"):
                    file = path / f"{phase}.json"
                    if file.exists():
                        phases[phase] = _read_json(file)
                out["slots"][int(path.name)] = phases
            elif path.name.startswith("adopter_receipts_n") and path.suffix == ".json":
                doc = _read_json(path)
                out["adopter_receipts"][int(doc["node"])] = doc
            elif path.name == "handoff_request.json":
                out["handoff_request"] = _read_json(path)
    state_dir = launch_dir / STATE_DIR
    if state_dir.is_dir():
        for kind in ("evicted", "demoted", "joined", "purged"):
            for path in sorted(state_dir.glob(f"{kind}_n*.json")):
                doc = _read_json(path)
                out[kind][int(doc["node"])] = doc
        receipts = state_dir / "receipts"
        if receipts.is_dir():
            out["cli"] = [_read_json(p) for p in sorted(receipts.glob("*.json"))]
    return out


def presence_from_rows(rows: Iterable[Mapping], plan: Mapping | None = None) -> dict:
    """Coordinator heartbeat rows -> node presence (all ranks seen => present)."""
    ranks: dict[int, set] = {}
    steps: dict[int, int] = {}
    for row in rows:
        node = int(row.get("node", -1))
        if node < 0:
            continue
        ranks.setdefault(node, set()).add(int(row.get("rank", 0)))
        if row.get("step") is not None:
            steps[node] = max(steps.get(node, 0), int(row["step"]))
    out = {}
    members = (plan or {}).get("members", {}) if plan else {}
    for node, seen in ranks.items():
        expected = int(members.get(str(node), {}).get("ranks", len(seen)) or len(seen))
        out[node] = {"present": len(seen) >= expected, "ranks": len(seen), "step": steps.get(node)}
    return out


def presence_from_status(status: Mapping) -> dict:
    """The coordinator's tick status: required owners minus ``missing`` are live."""
    out = {}
    missing = {int(n) for n in status.get("missing", [])}
    for node in status.get("required_owners", []):
        out[int(node)] = {"present": int(node) not in missing, "ranks": None, "step": None}
    for node in status.get("degraded_owners", []):
        out[int(node)] = {"present": False, "ranks": None, "step": None}
    for node in missing:
        out.setdefault(int(node), {"present": False, "ranks": None, "step": None})
    return out


# ----------------------------------------------------------- launch rows ---------


def launch_rows(wrappers: Mapping | None, plan: Mapping | None) -> dict[int, dict]:
    """Per-node static launch row from WRAPPERS.json (preferred) and/or the plan."""
    rows: dict[int, dict] = {}
    topo = (wrappers or {}).get("topology", {}) if wrappers else {}
    composer_map = {int(k): int(v) for k, v in (topo.get("composer_map") or {}).items()}
    if wrappers:
        for name, row in wrappers["wrappers"].items():
            env = row.get("env", {}) or {}
            node = int(row["node_id"])
            env_map = env.get("MESH_OWNER_NODE_COMPOSER_MAP")
            if env_map and not composer_map:
                composer_map = {int(k): int(v) for k, v in json.loads(env_map).items()}
            rows[node] = {
                "node_id": node, "name": str(row.get("name", "")), "ssh_target": str(row.get("ssh_target", "")),
                "ssh_identity": str(row.get("ssh_identity", "") or ""), "region": str(row.get("region", "") or ""),
                "launch_role": str(row["role"]), "position": _int_or_none(row.get("position")), "wrapper": str(name),
                "composer_start": _int_or_none(env.get("C24_COMPOSER_START", composer_map.get(node))),
                "data_slot": _int_or_none(env.get("MESH_DATA_SLOT")),
                "trunk_node_id": _int_or_none(env.get("MESH_TRUNK_NODE_ID")) if env.get("MESH_TRUNK_NODE_ID") else node,
                "standby": False, "cold": False, "env": env,
            }
    if plan:
        for node_str, member in plan.get("members", {}).items():
            node = int(node_str)
            env = member.get("required_env", {}) or {}
            row = rows.get(node)
            if row is None:
                env_map = env.get("MESH_OWNER_NODE_COMPOSER_MAP")
                if env_map and not composer_map:
                    composer_map = {int(k): int(v) for k, v in json.loads(env_map).items()}
                row = rows[node] = {
                    "node_id": node, "name": str(member.get("name", "")), "ssh_target": str(member.get("ssh_target", "")),
                    "ssh_identity": str(member.get("ssh_identity", "") or ""), "region": str(env.get("MESH_BACKBONE_REGION", "") or ""),
                    "launch_role": str(member["role"]), "position": None, "wrapper": "",
                    "composer_start": _int_or_none(env.get("C24_COMPOSER_START", composer_map.get(node))),
                    "data_slot": _int_or_none(env.get("MESH_DATA_SLOT")),
                    "trunk_node_id": _int_or_none(env.get("MESH_TRUNK_NODE_ID")) if env.get("MESH_TRUNK_NODE_ID") else node,
                    "standby": False, "cold": False, "env": env,
                }
            row["ranks"] = int(member.get("ranks", NODE_SPAN_DEFAULT))
            row["standby"] = bool(member.get("standby"))
            row["directory"] = str(member.get("directory", "") or "")
        for node_str, member in (plan.get("standby") or {}).items():
            node = int(node_str)
            if node in rows:
                raise FleetAssignmentError(f"plan standby host {node} duplicates a launch member")
            rows[node] = {
                "node_id": node, "name": str(member.get("name", "")), "ssh_target": str(member.get("ssh_target", "")),
                "ssh_identity": str(member.get("ssh_identity", "") or ""), "region": "", "launch_role": "learner",
                "position": None, "wrapper": "", "composer_start": _int_or_none(member.get("composer_start", composer_map.get(node))),
                "data_slot": _int_or_none(member.get("data_slot")), "trunk_node_id": node,
                "standby": True, "cold": True, "env": {}, "ranks": int(member.get("ranks", NODE_SPAN_DEFAULT)),
            }
    return rows


def topology_of(inputs: FleetInputs, rows: Mapping[int, dict]) -> dict:
    """owner_modulus / node_span / total_composers / data_slots from the sources."""
    topo = dict((inputs.wrappers or {}).get("topology", {}) or {})
    span = int(inputs.active.node_span) if inputs.active is not None else (
        int(inputs.pending.node_span) if inputs.pending is not None else NODE_SPAN_DEFAULT)
    if inputs.active is None and inputs.pending is None and rows:
        ranks = {int(r.get("ranks", span)) for r in rows.values() if r.get("ranks")}
        if len(ranks) == 1:
            span = ranks.pop()
    owners = sorted(n for n, r in rows.items() if r["launch_role"] == "owner" and not r.get("standby"))
    modulus = int(inputs.active.owner_modulus) if inputs.active is not None else (
        int(inputs.pending.owner_modulus) if inputs.pending is not None else int(topo.get("owner_modulus") or len(owners) * span))
    env_any = next((r["env"] for r in rows.values() if r.get("env")), {})
    total = int(topo.get("total_composers") or env_any.get("C24_TOTAL_COMPOSERS") or 0)
    data_slots = int(topo.get("data_slots") or env_any.get("MESH_DATA_SLOTS") or 0)
    return {"owner_modulus": modulus, "node_span": span, "total_composers": total, "data_slots": data_slots,
            "launch_owners": owners, "blocks": (modulus + span - 1) // span if span else 0}


# ------------------------------------------------------------- compute --------


def _base_record(inputs: FleetInputs, topo: Mapping) -> OwnerAssignment | None:
    if inputs.active is not None:
        return inputs.active
    if inputs.pending is not None:
        shape = inputs.pending
        return identity_assignment(run_id=shape.run_id, generation=shape.generation,
                                   owner_modulus=shape.owner_modulus, node_span=shape.node_span)
    if topo["owner_modulus"] and topo["node_span"] and inputs.run_id:
        return identity_assignment(run_id=inputs.run_id, generation=inputs.generation or "",
                                   owner_modulus=int(topo["owner_modulus"]), node_span=int(topo["node_span"]))
    return None


def _slot_transition(phases: Mapping) -> dict | None:
    for phase in SLOT_PHASES:
        if phase in phases:
            doc = phases[phase] or {}
            return {"phase": phase, "mode": str(doc.get("mode", "failover")),
                    "from_node": _int_or_none(doc.get("from_node", doc.get("node"))),
                    "adopter": _int_or_none(doc.get("adopter", doc.get("to_node")))}
    return None


def compute_fleet_state(inputs: FleetInputs) -> dict:
    """The derived document (without ``version``/``derived_at``); deterministic."""
    rows = launch_rows(inputs.wrappers, inputs.plan)
    topo = topology_of(inputs, rows)
    base = _base_record(inputs, topo)
    span = int(topo["node_span"])
    blocks = int(base.owner_node_count()) if base is not None else int(topo["blocks"])
    pending = inputs.pending
    receipts = inputs.receipts or {}
    slot_receipts = {int(k): v for k, v in (receipts.get("slots") or {}).items()}
    evicted = {int(k): v for k, v in (receipts.get("evicted") or {}).items()}
    demoted = {int(k): v for k, v in (receipts.get("demoted") or {}).items()}
    joined = {int(k): v for k, v in (receipts.get("joined") or {}).items()}
    # Joiners known only from receipts or relay membership.
    for node, doc in joined.items():
        if node not in rows:
            rows[node] = {"node_id": node, "name": str(doc.get("name", "")), "ssh_target": str(doc.get("ssh_target", "")),
                          "ssh_identity": str(doc.get("ssh_identity", "") or ""), "region": str(doc.get("region", "") or ""),
                          "launch_role": "learner", "position": None, "wrapper": "", "joined": True,
                          "composer_start": _int_or_none(doc.get("composer_start")), "data_slot": _int_or_none(doc.get("data_slot")),
                          "trunk_node_id": int(doc.get("trunk_node_id", node)), "standby": False, "cold": False, "env": {},
                          "ranks": int(doc.get("ranks", span)), "grad_accum": _int_or_none(doc.get("grad_accum"))}
    member_nodes: dict[int, list[int]] = {}
    for m in inputs.members or []:
        member_nodes.setdefault(int(m["node_id"]), []).append(int(m["composer_id"]))
    for node, composers in member_nodes.items():
        if node not in rows:
            rows[node] = {"node_id": node, "name": "", "ssh_target": "", "ssh_identity": "", "region": "",
                          "launch_role": "learner", "position": None, "wrapper": "", "joined": True,
                          "composer_start": min(composers), "data_slot": None, "trunk_node_id": node,
                          "standby": False, "cold": False, "env": {}, "ranks": span}
    # Composer layout: the record binds every node it names; the launch files bind the rest.
    layout: dict[int, int] = {}
    if base is not None:
        layout.update(derive_node_layout(base))
    if pending is not None:
        layout.update(derive_node_layout(pending))
    for node, row in rows.items():
        if row.get("composer_start") is None and node in layout:
            row["composer_start"] = int(layout[node])
    # Live holders per block.
    holder_of: dict[int, int] = {}
    retired_blocks: dict[int, int] = {}
    term_of: dict[int, int] = {}
    if base is not None:
        for b in range(blocks):
            node = int(base.node_of(b))
            term_of[b] = max(int(base.term_of(s)) for s in base.block_slots(b))
            if base.is_retired(b):
                retired_blocks[b] = node
            else:
                holder_of[b] = node
    pending_holder: dict[int, int] = {}
    pending_retire: dict[int, int] = {}
    if pending is not None and base is not None:
        for b in range(blocks):
            if pending.is_retired(b) and not base.is_retired(b):
                pending_retire[b] = int(base.node_of(b))
            elif int(pending.node_of(b)) != int(base.node_of(b)) or (base.is_retired(b) and not pending.is_retired(b)):
                pending_holder[b] = int(pending.node_of(b))
    dead_nodes: dict[int, int] = dict((n, b) for b, n in retired_blocks.items())
    for slot, phases in slot_receipts.items():
        evidence = phases.get("evidence")
        if evidence and evidence.get("node") is not None:
            dead_nodes.setdefault(int(evidence["node"]), int(slot))
    nodes_out = []
    all_nodes = set(rows) | set(holder_of.values()) | set(retired_blocks.values()) | set(pending_holder.values())
    for node in sorted(all_nodes):
        row = rows.get(node) or {"node_id": node, "name": "", "ssh_target": "", "ssh_identity": "", "region": "",
                                 "launch_role": "learner", "position": None, "wrapper": "", "composer_start": layout.get(node),
                                 "data_slot": None, "trunk_node_id": node, "standby": False, "cold": False, "env": {}, "ranks": span}
        slots = sorted(b for b, n in holder_of.items() if n == node)
        pend = sorted(b for b, n in pending_holder.items() if n == node)
        fenced = sorted(b for b, n in pending_retire.items() if n == node)
        retired_here = sorted(b for b, n in retired_blocks.items() if n == node)
        if node in evicted:
            role = "departed"
        elif slots:
            role = "owner"
        elif node in dead_nodes and row["launch_role"] == "owner":
            role = "retired"
        elif node in dead_nodes:
            role = "departed"
        elif row.get("joined"):
            role = "joiner"
        elif row.get("standby") or row.get("cold"):
            role = "standby"
        else:
            role = "learner"
        presence = (inputs.presence or {}).get(node)
        if node in evicted:
            liveness = "departed"
        elif node in dead_nodes:
            # positive death evidence (coordinator/operator) or a retired block: dead even
            # while the record still names it (the fence has not landed yet)
            liveness = "dead"
        elif fenced:
            liveness = "degraded"
        elif presence is None:
            liveness = "unknown"
        elif presence.get("present"):
            liveness = "live"
        else:
            liveness = "degraded"
        transition = None
        for slot in slots + pend + fenced + retired_here + [b for b in slot_receipts if _party(slot_receipts[b], node)]:
            phases = slot_receipts.get(int(slot))
            if phases:
                candidate = _slot_transition(phases)
                if candidate is not None:
                    transition = dict(candidate, slot=int(slot))
                    break
        composer_start = row.get("composer_start")
        composers = None if composer_start is None else [int(composer_start), int(composer_start) + span - 1]
        entry = {
            "node_id": node, "name": row.get("name", ""), "ssh_target": row.get("ssh_target", ""),
            "ssh_identity": row.get("ssh_identity", ""), "region": row.get("region", ""),
            "launch_role": row.get("launch_role", "learner"), "role": role,
            "checkpoint_slots": slots, "pending_checkpoint_slots": pend, "fenced_checkpoint_slots": fenced,
            "retired_checkpoint_slots": retired_here,
            "composer_start": composer_start, "composer_end": None if composers is None else composers[1],
            "data_slot": row.get("data_slot"), "data_slot_released": node in evicted,
            "trunk_node_id": int(row.get("trunk_node_id", node) or node),
            "liveness": liveness, "present_ranks": None if presence is None else presence.get("ranks"),
            "step": None if presence is None else presence.get("step"),
            "standby": bool(row.get("standby")), "cold": bool(row.get("cold")),
            "demoted_from_slot": _int_or_none((demoted.get(node) or {}).get("slot")),
            "transition": transition,
            "position": row.get("position"), "ranks": int(row.get("ranks", span) or span),
            "grad_accum": _grad_accum(inputs, node, row),
        }
        nodes_out.append(entry)
    slots_out = []
    for b in range(blocks):
        holder = holder_of.get(b)
        node_for_layout = holder if holder is not None else retired_blocks.get(b)
        start = layout.get(node_for_layout) if node_for_layout is not None else None
        phases = slot_receipts.get(b) or {}
        slots_out.append({
            "checkpoint_slot": b, "holder_node": holder, "retired": b in retired_blocks,
            "retired_holder_node": retired_blocks.get(b), "composers": None if start is None else [int(start), int(start) + span - 1],
            "term": term_of.get(b), "pending_holder_node": pending_holder.get(b), "pending_retire": b in pending_retire,
            "transition": _slot_transition(phases), "adopter_hold": bool(phases.get("adopter_hold")),
        })
    run_id = inputs.run_id or (base.run_id if base is not None else str((inputs.wrappers or {}).get("run_id", "")))
    generation = inputs.generation or (base.generation if base is not None else str((inputs.wrappers or {}).get("generation", "")))
    body = {
        "schema": FLEET_STATE_SCHEMA, "run_id": run_id, "generation": generation,
        "launch_id": inputs.launch_id or str((inputs.plan or {}).get("launch_id", "")),
        "owner_modulus": int(topo["owner_modulus"]), "node_span": span, "blocks": blocks,
        "total_composers": int(topo["total_composers"]), "data_slots": int(topo["data_slots"]),
        "assignment": {
            "active_digest": "" if inputs.active is None else assignment_digest(inputs.active),
            "active_revision": 0 if inputs.active is None else int(inputs.active.revision),
            "pending_digest": "" if pending is None else assignment_digest(pending),
            "pending_revision": None if pending is None else int(pending.revision),
            "retired_slots": sorted(retired_blocks), "identity_era": inputs.active is None,
        },
        "nodes": nodes_out, "slots": slots_out,
        "retired_composers": sorted(int(c) for c in (inputs.retired_composers or ())),
        "handoff_request": receipts.get("handoff_request"),
        "multi_block_holders": {"supported": False, "blocker": MULTI_BLOCK_BLOCKER},
        "sources": {
            # provenance flags (which sources this computation saw) are NOT structural;
            # the content digests are (a different release or receipt set is a change)
            "seen": {"wrappers": bool(inputs.wrappers), "plan": bool(inputs.plan), "roster_json": bool(inputs.roster_json),
                     "active": inputs.active is not None, "pending": pending is not None, "receipts": bool(receipts),
                     "presence": bool(inputs.presence), "members": bool(inputs.members), "heads": bool(inputs.heads)},
            "digests": {"wrappers": digest_of(inputs.wrappers) if inputs.wrappers else "",
                        "plan": digest_of(inputs.plan) if inputs.plan else "",
                        "receipts": digest_of(receipts) if receipts else ""},
        },
    }
    body["digest"] = digest_of(structural_body(body))
    body["liveness_digest"] = digest_of(liveness_body(body))
    return body


# The digest that versions the document and triggers a render is STRUCTURAL:
# roles, slots, layout, receipts. Liveness (heartbeat presence, step) is carried
# in the document but digested separately, so a box flapping between live and
# degraded never bumps the version or re-renders the next roll's inputs.
LIVENESS_FIELDS = ("liveness", "present_ranks", "step")


def structural_body(state: Mapping) -> dict:
    body = {k: v for k, v in state.items() if k not in ("version", "derived_at", "liveness_at", "digest", "liveness_digest")}
    body["nodes"] = [{k: v for k, v in n.items() if k not in LIVENESS_FIELDS} for n in body.get("nodes", [])]
    body["sources"] = {"digests": dict((state.get("sources") or {}).get("digests") or {})}
    return body


def liveness_body(state: Mapping) -> dict:
    return {str(n["node_id"]): {k: n.get(k) for k in LIVENESS_FIELDS} for n in state.get("nodes", [])}


def _party(phases: Mapping, node: int) -> bool:
    for doc in phases.values():
        if not isinstance(doc, Mapping):
            continue
        for key in ("node", "from_node", "adopter", "to_node", "adopter_node", "holder_node"):
            if doc.get(key) is not None and int(doc[key]) == int(node):
                return True
    return False


def _grad_accum(inputs: FleetInputs, node: int, row: Mapping) -> int | None:
    if row.get("grad_accum"):
        return int(row["grad_accum"])
    members = ((inputs.roster_json or {}).get("members") or {})
    member = members.get(str(node))
    if member and member.get("grad_accum"):
        return int(member["grad_accum"])
    return None


def verify_state_digest(state: Mapping) -> bool:
    return (digest_of(structural_body(state)) == state.get("digest")
            and digest_of(liveness_body(state)) == state.get("liveness_digest"))


def write_fleet_state(path: Path, state: Mapping, *, now: float) -> tuple[dict, bool]:
    """Idempotent, versioned write. Returns (stored, structural_changed): the version
    bumps only on a structural change (roles/slots/layout/receipts); a liveness-only
    change refreshes the file in place without a version bump or a render."""
    path = Path(path)
    current = None
    if path.exists():
        try:
            current = _read_json(path)
        except ValueError:
            current = None
    if current and current.get("digest") == state.get("digest"):
        if current.get("liveness_digest") == state.get("liveness_digest"):
            return dict(current), False
        out = dict(state, version=int(current.get("version", 1)), derived_at=float(current.get("derived_at", now)),
                   liveness_at=float(now))
        atomic_write_text(path, json.dumps(out, indent=1, sort_keys=True) + "\n")
        return out, False
    version = int(current.get("version", 0)) + 1 if current else 1
    out = dict(state, version=version, derived_at=float(now))
    atomic_write_text(path, json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out, True


# --------------------------------------------------------------- queries --------


def node_entry(state: Mapping, node: int) -> dict:
    for entry in state.get("nodes", []):
        if int(entry["node_id"]) == int(node):
            return entry
    raise FleetAssignmentError(f"node {node} is not in the fleet state")


def slot_entry(state: Mapping, slot: int) -> dict:
    for entry in state.get("slots", []):
        if int(entry["checkpoint_slot"]) == int(slot):
            return entry
    raise FleetAssignmentError(f"checkpoint slot {slot} is not in the fleet state")


def node_composers(state: Mapping, node: int) -> list[int]:
    entry = node_entry(state, node)
    if entry.get("composer_start") is None:
        return []
    return list(range(int(entry["composer_start"]), int(entry["composer_end"]) + 1))


def purge_allowed(state: Mapping, node: int) -> tuple[bool, str]:
    """Purge is legal only for a node that is retired or departed in the LIVE state."""
    entry = node_entry(state, node)
    if entry["checkpoint_slots"] or entry["pending_checkpoint_slots"]:
        return False, f"node {node} holds checkpoint slots {entry['checkpoint_slots']} / pending {entry['pending_checkpoint_slots']}"
    if entry["role"] not in ("retired", "departed"):
        return False, f"node {node} role={entry['role']} liveness={entry['liveness']}: purge needs retired|departed"
    return True, entry["role"]


# ---------------------------------------------------------------- render --------


def _renumber(state: Mapping) -> tuple[dict[int, int], list[dict]]:
    """Owners take their checkpoint-slot id; displaced nodes take freed ids.
    Returns (old -> new, ordered rows for the roster: owners by slot, then the rest)."""
    nodes = {int(n["node_id"]): n for n in state["nodes"]}
    live = {n for n, e in nodes.items() if e["role"] in ("owner", "learner", "standby", "joiner")}
    mapping: dict[int, int] = {}
    owner_rows = []
    for slot in state["slots"]:
        holder = slot["holder_node"]
        if holder is None:
            continue
        mapping[int(holder)] = int(slot["checkpoint_slot"])
        owner_rows.append(nodes[int(holder)])
    taken = set(mapping.values())
    others = sorted(n for n in live if n not in mapping)
    free_pool = []
    for node in others:
        if node in taken:
            free_pool.append(node)
    # A displaced node takes the smallest freed id (an adopter's old id, or a
    # departed node's id) that is >= the block count; else a fresh id above the max.
    freed = sorted((n for n in nodes if n not in live and n not in taken and n >= int(state["blocks"])) )
    freed += sorted(n for n in mapping if n not in taken and n >= int(state["blocks"]))
    freed = sorted(set(freed))
    next_fresh = max(list(nodes) + [int(state["blocks"]) - 1]) + 1
    other_rows = []
    for node in others:
        if node in taken:
            if freed:
                mapping[node] = freed.pop(0)
            else:
                mapping[node] = next_fresh
                next_fresh += 1
        else:
            mapping[node] = node
        other_rows.append(nodes[node])
    return mapping, owner_rows + other_rows


def render_generation(state: Mapping, *, sealed_wrappers: Mapping | None = None,
                      sealed_roster_json: Mapping | None = None, learner_weight: float = 1.0,
                      spare_slots: int | None = None) -> dict:
    """Render the NEXT roll's static inputs from the live state. Returns
    ``{"files": {name: text}, "manifest": {...}, "blockers": [...], "warnings": [...]}``;
    the caller writes them (``write_render``). Deterministic: no clocks."""
    blockers: list[dict] = []
    warnings: list[str] = []
    span = int(state["node_span"])
    retired_no_adopter = [s["checkpoint_slot"] for s in state["slots"] if s["retired"] and s["pending_holder_node"] is None]
    if retired_no_adopter:
        blockers.append({"code": "retired_slot_without_adopter", "slots": retired_no_adopter,
                         "detail": "a fresh identity layout would shrink owner_modulus and remap every expert; "
                                   "adopt the block (fleet_assignment.py adopt) or keep the generation running. "
                                   + MULTI_BLOCK_BLOCKER})
    pending_moves = [s["checkpoint_slot"] for s in state["slots"] if s["pending_holder_node"] is not None or s["pending_retire"]]
    if pending_moves:
        blockers.append({"code": "transition_in_flight", "slots": pending_moves,
                         "detail": "a PENDING record stands; render after it is ACTIVE"})
    mapping, ordered = _renumber(state)
    sealed_members = ((sealed_roster_json or {}).get("members") or {})
    sealed_rows = {int(r["node_id"]): r for r in (sealed_wrappers or {}).get("wrappers", {}).values()} if sealed_wrappers else {}
    owners = [n for n in ordered if n["role"] == "owner"]
    modulus = len(owners) * span
    if int(state["owner_modulus"]) and modulus != int(state["owner_modulus"]) and not blockers:
        blockers.append({"code": "owner_modulus_mismatch", "detail": f"live modulus {state['owner_modulus']} vs rendered {modulus}"})
    if spare_slots is None:
        spare_ids = sorted(int(k) for k, m in sealed_members.items() if m.get("spare"))
        spare_slots = len(spare_ids) if spare_ids else 4
    total_nodes = len(ordered)
    total_composers = (total_nodes + int(spare_slots)) * span
    data_slots = total_nodes + int(spare_slots)
    # --- roster.tsv --------------------------------------------------------
    lines = ["# rendered by mesh.runtime.fleet_assignment from the LIVE assignment (never hand-edit the sealed release)",
             f"# source run_id={state['run_id']} generation={state['generation']} active_revision={state['assignment']['active_revision']} "
             f"active_digest={state['assignment']['active_digest'] or 'genesis'} fleet_state_digest={state['digest']}",
             "# columns: node_id  name  ssh_target[:port]  role  grad_accum  region  ssh_identity   (owners FIRST in checkpoint-slot order; role standby = learner flagged as first adopter choice)",
             "# previous ids: " + ", ".join(f"{old}->{new}" for old, new in sorted(mapping.items()) if old != new) or "# previous ids: unchanged"]
    tsv_rows = []
    plan_members: dict[str, dict] = {}
    plan_standby: dict[str, dict] = {}
    roster_members: dict[str, dict] = {}
    env_overrides: dict[str, dict] = {}
    composer_map: dict[str, int] = {}
    positions: dict[int, int] = {}
    for position, entry in enumerate(ordered):
        new_id = mapping[int(entry["node_id"])]
        positions[new_id] = position
        composer_map[str(new_id)] = position * span
    owner_ids = [mapping[int(n["node_id"])] for n in owners]
    for position, entry in enumerate(ordered):
        old_id = int(entry["node_id"])
        new_id = mapping[old_id]
        role = "owner" if entry["role"] == "owner" else "learner"
        grad_accum = entry.get("grad_accum") or (sealed_members.get(str(old_id)) or {}).get("grad_accum") or DEFAULT_GRAD_ACCUM
        if not entry.get("grad_accum") and str(old_id) not in sealed_members:
            warnings.append(f"node {old_id}: grad_accum unknown, rendered default {DEFAULT_GRAD_ACCUM}")
        if not entry.get("ssh_target"):
            blockers.append({"code": "missing_ssh_target", "node": old_id, "detail": "a joiner without a launch row needs a joined_n<N>.json receipt with ssh_target"})
        # roster role: a live standby learner renders as `standby` (the generator's
        # Node reads it back as a learner flagged standby; plan_members carries the flag)
        tsv_rows.append([str(new_id), entry.get("name") or f"node-{old_id}", entry.get("ssh_target") or "UNKNOWN",
                         "standby" if entry["role"] == "standby" else role,
                         str(int(grad_accum)), entry.get("region") or "", entry.get("ssh_identity") or ""])
        plan_members[str(new_id)] = {"role": role, "ranks": int(entry.get("ranks") or span), "ssh_target": entry.get("ssh_target") or "",
                                     **({"ssh_identity": entry["ssh_identity"]} if entry.get("ssh_identity") else {}),
                                     "name": entry.get("name") or "", "previous_node_id": old_id,
                                     "previous_role": entry["launch_role"], **({"standby": True} if entry["role"] == "standby" else {})}
        roster_members[str(new_id)] = {
            "name": entry.get("name") or f"node-{old_id}", "owner": role == "owner",
            "weight": 1.0 if role == "owner" else float((sealed_members.get(str(old_id)) or {}).get("weight", learner_weight)),
            "incarnation": 0, "grad_accum": int(grad_accum),
            "max_tokens_per_step": int(int(grad_accum) * span * SEQ_LEN * THROUGHPUT_MARGIN),
            "nominal_tokens_per_step": int(grad_accum) * span * SEQ_LEN, "active_for_mass": True,
        }
        sealed_env = (sealed_rows.get(old_id) or {}).get("env", {}) or {}
        override = {
            "C24_NODE_ID": str(new_id), "C24_NODE_COUNT": str(len(owners)), "C24_COMPOSER_START": str(position * span),
            "C24_TOTAL_COMPOSERS": str(total_composers), "MESH_FEDERATED_RELORA_OWNER_MODULUS": str(modulus),
            "MESH_OWNER_NODE_COMPOSER_MAP": json.dumps(composer_map, separators=(",", ":"), sort_keys=False),
            "MESH_LEARNER_START_GATE_OWNERS": ",".join(str(i) for i in owner_ids),
            "MESH_DATA_BOX_ID": str(new_id), "MESH_DATA_SLOT": str(position), "MESH_DATA_SLOTS": str(data_slots),
            "MESH_TRUNK_NODE_ID": str(new_id),
        }
        for key, (owner_value, learner_value) in OWNER_ROLE_ENV.items():
            sealed_value = sealed_env.get(key)
            wanted = owner_value if role == "owner" else learner_value
            if key == "MESH_SAVE_EVERY" and role == "owner":
                # Existing owners retain their cadence. Lambda also disables
                # automatic waves for learners promoted into owner slots.
                if entry["launch_role"] == "owner" or (sealed_env.get("MESH_LAMBDA_SEAL") == "1" and sealed_value == "0"):
                    wanted = sealed_value if sealed_value is not None else owner_value
            override[key] = wanted
        env_overrides[str(new_id)] = {"previous_node_id": old_id, "role": role, "env": override,
                                      "changed": {k: v for k, v in override.items() if sealed_env.get(k) != v}}
    # freed / spare ids: departed + retired nodes' ids become spares (active_for_mass False)
    used = set(int(k) for k in roster_members)
    spare_ids = []
    candidate = max(used | {int(state["blocks"]) - 1}) + 1
    for m in sorted(int(k) for k, v in sealed_members.items() if v.get("spare")):
        if m not in used and len(spare_ids) < int(spare_slots):
            spare_ids.append(m)
    while len(spare_ids) < int(spare_slots):
        if candidate not in used and candidate not in spare_ids:
            spare_ids.append(candidate)
        candidate += 1
    for nid in spare_ids:
        roster_members[str(nid)] = {"name": f"spare-{nid}", "owner": False, "weight": float(learner_weight), "incarnation": 0,
                                    "max_tokens_per_step": int(DEFAULT_GRAD_ACCUM * span * SEQ_LEN * THROUGHPUT_MARGIN), "spare": True,
                                    "nominal_tokens_per_step": DEFAULT_GRAD_ACCUM * span * SEQ_LEN, "active_for_mass": False}
    for entry in state["nodes"]:
        if entry["role"] in ("retired", "departed"):
            plan_standby.setdefault("excluded", {})[str(entry["node_id"])] = {
                "reason": entry["role"], "ssh_target": entry.get("ssh_target", ""), "name": entry.get("name", "")}
    roster_tsv = "\n".join(lines + ["\t".join(r) for r in tsv_rows]) + "\n"
    roster_doc = {"roster_epoch": 0, "members": roster_members}
    identity_map = {str(slot): mapping[int(s["holder_node"])] for slot, s in enumerate(state["slots"]) if s["holder_node"] is not None}
    seed = {
        "schema": SEED_SCHEMA, "previous": {
            "run_id": state["run_id"], "generation": state["generation"],
            "active_digest": state["assignment"]["active_digest"], "active_revision": state["assignment"]["active_revision"],
            "retired_slots": state["assignment"]["retired_slots"],
        },
        "identity": {"owner_modulus": modulus, "node_span": span, "checkpoint_slot_to_node": identity_map,
                     "node_composer_map": composer_map},
        "node_renumbering": {str(k): v for k, v in sorted(mapping.items()) if k != v},
        "carryover_required": False,
        "carryover_note": ("the rendered roster IS the live ownership at revision 0 of the next generation; running "
                           "scripts/assignment_carryover.py would replay holder composers of the OLD tiling onto a "
                           "re-tiled fleet -- do not run it against a generation launched from these files"),
        "by_box": {(n.get("ssh_target") or n.get("name") or str(n["node_id"])): {
            "previous_node_id": int(n["node_id"]), "node_id": mapping.get(int(n["node_id"])),
            "checkpoint_slots": n["checkpoint_slots"], "role": n["role"]} for n in state["nodes"] if n["role"] not in ("retired", "departed")},
    }
    fs_delta = "\n".join([
        "# fabric_syncer.env delta rendered from the live assignment (apply to every relay's overlay at the roll)",
        f"# fleet_state_digest={state['digest']}",
        f"MESH_BACKBONE_WORLD_SIZE={total_composers}",
        f"MESH_FEDERATED_RELORA_OWNER_MODULUS={modulus}",
    ]) + "\n"
    files = {
        ("roster.BLOCKED.tsv" if blockers else "roster.tsv"): roster_tsv,
        "roster.json": json.dumps(roster_doc, indent=1, sort_keys=True) + "\n",
        "plan_members.json": json.dumps({"schema": RENDER_SCHEMA, "members": plan_members, "excluded": plan_standby.get("excluded", {}),
                                         "note": "proposal: the real plan is created by ops/fleet/start_line.py create from the NEW WRAPPERS.json"},
                                        indent=1, sort_keys=True) + "\n",
        "node_env_overrides.json": json.dumps({"schema": RENDER_SCHEMA, "nodes": env_overrides}, indent=1, sort_keys=True) + "\n",
        "fabric_syncer.env.delta": fs_delta,
        "assignment_seed.json": json.dumps(seed, indent=1, sort_keys=True) + "\n",
    }
    manifest = {
        "schema": RENDER_SCHEMA, "fleet_state_digest": state["digest"], "fleet_state_version": state.get("version"),
        "run_id": state["run_id"], "generation": state["generation"],
        "source_digests": dict((state.get("sources") or {}).get("digests") or {},
                               **{"sealed_wrappers": digest_of(sealed_wrappers) if sealed_wrappers else "",
                                  "sealed_roster_json": digest_of(sealed_roster_json) if sealed_roster_json else ""}),
        "files": {name: sha256_text(text) for name, text in files.items()},
        "topology": {"owners": len(owners), "owner_modulus": modulus, "node_span": span, "total_composers": total_composers,
                     "data_slots": data_slots, "nodes": total_nodes, "spare_slots": int(spare_slots)},
        "node_renumbering": seed["node_renumbering"], "blockers": blockers, "warnings": sorted(set(warnings)),
        "renderable": not blockers,
    }
    return {"files": files, "manifest": manifest, "blockers": blockers, "warnings": manifest["warnings"]}


def write_render(out_dir: Path, rendered: Mapping) -> list[str]:
    """Write the rendered files + manifest; unchanged files are not rewritten."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in rendered["files"].items():
        path = out_dir / name
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        atomic_write_text(path, text)
        written.append(name)
    # a previously rendered roster of the other name is stale: remove it
    for stale in ("roster.tsv", "roster.BLOCKED.tsv"):
        if stale not in rendered["files"] and (out_dir / stale).exists():
            (out_dir / stale).unlink()
            written.append("-" + stale)
    manifest_text = json.dumps(rendered["manifest"], indent=1, sort_keys=True) + "\n"
    path = out_dir / MANIFEST_FILE
    if not path.exists() or path.read_text(encoding="utf-8") != manifest_text:
        atomic_write_text(path, manifest_text)
        written.append(MANIFEST_FILE)
    return written


def verify_rendered(out_dir: Path, rendered: Mapping) -> list[str]:
    """Drift between what stands in ``out_dir`` and a fresh render: [] when clean."""
    out_dir = Path(out_dir)
    problems = []
    manifest_path = out_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return ["render_missing:" + str(manifest_path)]
    manifest = _read_json(manifest_path)
    for name, sha in manifest.get("files", {}).items():
        path = out_dir / name
        if not path.exists():
            problems.append(f"file_missing:{name}")
        elif sha256_text(path.read_text(encoding="utf-8")) != sha:
            problems.append(f"file_tampered:{name}")
    for name, text in rendered["files"].items():
        path = out_dir / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            problems.append(f"render_stale:{name}")
    if manifest.get("fleet_state_digest") != rendered["manifest"]["fleet_state_digest"]:
        problems.append("render_stale:fleet_state_digest")
    return problems


def sealed_vs_live(state: Mapping, sealed_wrappers: Mapping) -> list[dict]:
    """Per-box drift between the sealed release and the live state (a roll is pending
    while this is non-empty)."""
    drift = []
    rows = {str(r.get("ssh_target") or r.get("name")): r for r in sealed_wrappers.get("wrappers", {}).values()}
    for entry in state["nodes"]:
        key = str(entry.get("ssh_target") or entry.get("name"))
        sealed = rows.get(key)
        if sealed is None:
            if entry["role"] not in ("retired", "departed"):
                drift.append({"box": key, "kind": "unsealed_node", "role": entry["role"], "node_id": entry["node_id"]})
            continue
        sealed_role = str(sealed["role"])
        live_role = "owner" if entry["role"] == "owner" else ("learner" if entry["role"] in ("learner", "standby", "joiner") else entry["role"])
        if sealed_role != live_role:
            drift.append({"box": key, "kind": "role", "sealed": sealed_role, "live": live_role, "node_id": entry["node_id"],
                          "checkpoint_slots": entry["checkpoint_slots"]})
        elif live_role == "owner" and entry["checkpoint_slots"] != [int(sealed["node_id"])] and entry["checkpoint_slots"]:
            drift.append({"box": key, "kind": "slot", "sealed": [int(sealed["node_id"])], "live": entry["checkpoint_slots"],
                          "node_id": entry["node_id"]})
    return drift


# ------------------------------------------------------------ carryover ----------


def assignment_chain_from_records(records: Iterable[Mapping]) -> list[dict]:
    """Revision-ordered chain (to_json_dict forms) for assignment_carryover's replay."""
    chain = sorted((OwnerAssignment.from_json_dict(r) for r in records), key=lambda r: r.revision)
    return [r.to_json_dict() for r in chain]


def expected_identity_after_roll(state: Mapping, *, new_run_id: str, new_generation: str) -> OwnerAssignment:
    """The identity record a generation launched from the rendered inputs starts with."""
    rendered = render_generation(state)
    topo = rendered["manifest"]["topology"]
    return identity_assignment(run_id=new_run_id, generation=new_generation,
                               owner_modulus=int(topo["owner_modulus"]), node_span=int(topo["node_span"]))


# ----------------------------------------------------------------- receipts -------


def receipt(kind: str, *, now: float, **fields) -> dict:
    return {"schema": RECEIPT_SCHEMA, "kind": str(kind), "at": float(now), **fields}


def receipt_name(kind: str, *, now: float, node: int | None = None, slot: int | None = None) -> str:
    stamp = re.sub(r"[^0-9]", "", f"{now:.3f}")
    tail = "".join([f"_n{int(node)}" if node is not None else "", f"_s{int(slot)}" if slot is not None else ""])
    return f"{stamp}_{kind}{tail}.json"
