"""Late join admission: any node enters a RELEASED launch at the fleet's step.

Why (user requirement, 2026-09-07): a cold or hot node must be able to join
the run at virtually any step -- without a tracker, a join pack, a fleet
checkpoint or a new launch plan -- and be useful almost immediately. The
start line's launch plan is immutable (its digest binds every receipt, the
release, the lease), so joiners live NEXT TO the plan:

  join host row      <launch>/joiners/<node>.json on the COORDINATOR host,
                     written by ops/fleet/join_node.py (schema JOIN_HOST_SCHEMA):
                     where the joiner is, its rank count and the env its
                     generated wrapper sealed. The coordinator delivers the
                     decided launch documents to the joiner from this row and
                     polls its presence exactly like a member's.
  join receipt       <start_line_dir>/join-r<rank>.json on the joiner, written
                     by ``wait_after_join_warmup`` after the SAME two counted
                     warmup steps every member runs (eager + captured graph),
                     bound to the process incarnation, the attested runtime,
                     the plan digest and the fleet step it hydrated to; its
                     presence heartbeat carries the receipt with phase 'join'.
  joiner receipts    <launch>/joiner_receipts.json (schema JOINER_RECEIPTS_SCHEMA),
                     sealed by the coordinator (ops/fleet/join_admission.py) once
                     EVERY rank of the node presented a valid receipt, delivered
                     to every member, service and joiner alongside the lease.
                     Cumulative and sequence-monotone; a node that re-joins
                     with a new incarnation replaces its entry.

A joiner is always a LEARNER (or a cold standby): it is never in the plan's
owner cohort, so ``owner_lease`` never lists it and the lease never depends on
it; it becomes required only if a later promotion makes it an owner (lease
schema 3, ``adopter_receipts``). Plan OWNERS never join through this door
(they resume, or the failover coordinator retires/adopts their block); a plan
LEARNER that crashed may re-enter as a joiner (its old release receipt is dead
with its old incarnation).

Fail-closed rules (all tested): wrong plan digest, wrong runtime attestation,
incomplete warmup, missing graph, missing incarnation, a rank outside the host
row, a fleet step below the plan's resume step or outside the coordinator's
tolerance of its own fleet-step view, a coordinator WITHOUT a fleet-step view
(old heartbeats), a partial rank set, an aborted or undecided launch -- every
one refuses the join; nothing is admitted on elapsed time.

Fresh join step (D4, b129 2026-09-23): the step a joiner TRAINS at and the
fleet step its receipt reports are no longer the render-time constant. The
rendered ``MESH_JOIN_FLEET_STEP`` is a FLOOR; the coordinator re-issues the
host row with the step keys (``JOIN_STEP_KEYS``) lifted to its fleet-step view
(``issued_row``) and delivers it as ``join_host.json``; the JOIN wrapper reads
the delivered row at launch, trains from its step and snapshots it as
``join_host.launched.json`` -- the row the process validates itself against and
binds into its receipt, whatever the coordinator re-issues later. The receipt's
``fleet_step`` is the fleet step the joiner OBSERVES (the newest delivered row,
refreshed on every heartbeat) and ``start_step`` its own clock; the tolerance
therefore measures skew between two fresh views, never render-to-boot latency.

Registration lifecycle: a row carries ``expires_at`` (join_node ``--ttl-s``);
the admitter retires an expired, never-sealed, silent row to
``joiners/retired/``. A position once allocated to a node id is that id's for
the life of the launch (retired rows and sealed entries keep it): composer
blocks are never recycled to another id.

Env (joiner side, all read by the trainer's join contract; see
mesh/runtime/join_hydration.py for the hydration knobs):
  MESH_JOIN_ANY_STEP=1        enable the pack-free join boot (default 0 = off)
  MESH_JOIN_FLEET_STEP=S      the join step (== --start-step; the delivered row's
                              value, at or above the rendered floor)
Env (coordinator side, ops/fleet/join_admission.py):
  MESH_JOIN_STEP_TOLERANCE    max |receipt.fleet_step - fleet_step view| (512)
  MESH_JOIN_ROW_TTL_S         default row lifetime when a row has no expires_at (43200)
"""
from __future__ import annotations

from mesh.runtime.join_control_admission import ready_for_install  # noqa: F401

from mesh.runtime import threads as _mesh_threads

import json
import os
from pathlib import Path
import re
import secrets
import threading
import time

from .boot_identity import boot_id
from .start_line import (
    SCHEMA,
    LaunchGate,
    _PRESENCE_STOPS,
    presence_extras,
    atomic_json,
    digest,
    phase_document,
    process_incarnation,
    hold_of,
    progress_of,
    runtime_versions,
    validate_environment,
    validate_plan, graphs_required)

JOIN_RECEIPT_SCHEMA = "join_receipt:1"
JOIN_HOST_SCHEMA = "join_host:1"
# The coordinator delivers the joiner's OWN host row to its start-line
# directory under this name; the joiner validates its environment against
# the row's sealed env and binds the row's digest into its receipt, so the
# coordinator admits exactly the configuration it registered (Review #4).
JOIN_HOST_NAME = "join_host.json"
# The row the JOIN wrapper actually launched from (it reads the delivered
# ``join_host.json`` and copies it here byte-for-byte before starting the
# trainer): the process validates itself against THIS row and binds its digest,
# so a coordinator re-issue after launch never invalidates a running joiner.
JOIN_HOST_LAUNCHED_NAME = "join_host.launched.json"
# The step-bound keys of the JOIN form (all derived from the join step S):
# the coordinator lifts them together (``issued_row``); S >= the rendered floor.
JOIN_STEP_KEYS = ("MESH_JOIN_FLEET_STEP", "MESH_MICROBATCH_CUDAGRAPH_CAPTURE_COMPLETED", "MESH_START_LINE_RESUME_STEP")
DEFAULT_ROW_TTL_S = 43200.0
# The live fleet-step channel (design section 9 item 4): coordinator-written,
# plan-bound, sequence-monotone, delivered to every joiner host on EVERY pass;
# ADVISORY (never read by LaunchGate) -- the joiner reports it as the fresh step
# of its receipt and the coordinator's |fresh - view| tolerance validates it.
FLEET_STEP_NAME = "fleet_step.json"
FLEET_STEP_SCHEMA = "fleet_step:1"
JOINER_RECEIPTS_SCHEMA = "joiner_receipts:1"
JOINER_RECEIPTS_NAME = "joiner_receipts.json"
JOINERS_DIR = "joiners"
JOIN_PHASE = "join"
JOINED_PHASE = "joined"
JOIN_ROLES = ("learner", "standby")
DEFAULT_STEP_TOLERANCE = 512
_SSH_TARGET = re.compile(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+(?::[0-9]+)?")

# The keys the JOIN form (ops/a1/gen_prod_wrappers.render(..., join_fleet_step=))
# sets DIFFERENTLY from a plan member's sealed wrapper, by design: the join
# anchor (fleet step, capture step, resume-step binding), the pack-free
# join contract and the lane re-anchoring flags. Every other key of a
# re-joining plan learner's env must reproduce its sealed member row
# byte-for-byte (ops/fleet/join_node.py refuses drift; the box-side
# preflight re-checks it against the delivered plan). ONE definition, used
# by the generator, the join tool and ops/fleet/launch_preflight.py.
JOIN_FORM_KEYS = frozenset({
    "MESH_JOIN_ANY_STEP", "MESH_JOIN_FLEET_STEP", "MESH_JOIN_LR_RAMP_STEPS",
    "MESH_LEARNER_JOIN", "MESH_OWNER_PROMOTE", "MESH_JOIN_PACK_V2",
    "MESH_MICROBATCH_CUDAGRAPH_CAPTURE_COMPLETED", "MESH_START_LINE_RESUME_STEP",
    "MESH_LEARNER_START_GATE", "MESH_CSRDA_RESUME_FRESH", "MESH_PX_CSRDA_JOINER",
})

# EXPORT-START keys (continued pretraining from a compact export, 2026-09-12):
# every member of an export-started fleet seals the cold-init bundle identity
# and the export genesis identity. A JOINER never cold-inits (it hydrates the
# live fleet's trunk + expert heads) and never claims the export genesis, so
# the JOIN form carries every one of these keys PRESENT and EMPTY (mode off for
# the trainer/preflight; an absent key would be silent). The preflight and
# join_node.sealed_drift enforce exactly that: on an export-started plan all
# six must be present and empty, on a seed-started plan none may be set.
EXPORT_START_KEYS = frozenset({
    "MESH_INIT_FROM_EXPORT", "MESH_INIT_FROM_EXPORT_SHA256", "MESH_INIT_FROM_EXPORT_MODEL_CONFIG_SHA256",
    "MESH_INIT_FROM_EXPORT_FP32_LATENT", "MESH_TRUNK_GENESIS_ORIGIN", "MESH_TRUNK_GENESIS_SHA256",
})


def export_started(env) -> bool:
    """True when a sealed env belongs to an export-started fleet."""
    return bool(str((env or {}).get("MESH_INIT_FROM_EXPORT", "") or "").strip())


def join_export_start_env(sealed_env) -> dict:
    """The JOIN form's values for the export-start keys given a sealed member
    (or any sealed learner) env: all six present and empty on an export-started
    fleet, nothing otherwise."""
    return {k: "" for k in sorted(EXPORT_START_KEYS)} if export_started(sealed_env) else {}


def export_start_join_problems(required, base_envs) -> list[str]:
    """Why a join row's export-start keys are wrong against the sealed base
    envs (empty = fine): on an export-started base every key must be present
    and empty; on a seed-started base no key may carry a value."""
    problems: list[str] = []
    started = any(export_started(b) for b in base_envs)
    for key in sorted(EXPORT_START_KEYS):
        value = str(required.get(key, "") or "").strip() if key in required else None
        if started and value is None:
            problems.append(f"{key} absent (a joiner of an export-started fleet carries it empty)")
        elif value:
            problems.append(f"{key} set (a joiner never cold-inits from the export)")
    return problems


# Keys the generator derives from the NODE (id, composer position, region,
# measured expert route, checkpoint budget, genesis export) rather than from
# the release: a NEW node id legitimately differs from every sealed learner
# on these and on nothing else (the preflight's base-drift check for a
# joiner outside the plan skips exactly this set). Covered by
# tests/ops/test_join_node.py against the real generator.
NODE_SPECIFIC_KEYS = frozenset({
    "MESH_TRUNK_NODE_ID", "MESH_DATA_BOX_ID", "MESH_DATA_SLOT", "MESH_DATA_SLOTS",
    "C24_COMPOSER_START", "C24_TOTAL_COMPOSERS", "MESH_OWNER_NODE_COMPOSER_MAP",
    "MESH_TRUNK_RELAYS", "MESH_PROMOTION_RELAYS",
    "MESH_BACKBONE_REGION", "MESH_EVL_RELAY", "MESH_EVL_DIAL_ADDRESS", "MESH_BACKBONE_DIAL_MAP",
    "MESH_TRUNK_GENESIS_EXPORT_DIR",
    "MESH_CHECKPOINT_INITIAL_WAVE_BYTES", "MESH_CHECKPOINT_RESERVE_BYTES", "MESH_CHECKPOINT_GROWTH_FACTOR",
})

# The learner-role values every join row must carry (gen_prod_wrappers
# role_entries for a learner + the pack-free contract): an owner-shaped row
# is refused by the preflight before any GPU is touched.
LEARNER_ROLE_ENV = (
    ("MESH_PX_NODE_WEIGHT", "0"), ("MESH_FLEET_CHECKPOINT", "0"), ("MESH_SAVE_EVERY", "0"),
    ("MESH_FEDERATED_RELORA_GENESIS_CENSUS", "0"), ("MESH_PX_CSRDA_OPPORTUNISTIC", "1"),
    ("MESH_PX_CSRDA_DEPTH2", "0"), ("MESH_CHECKPOINT_SAFE_RECLAIM", "0"),
)


def row_ttl_s(env=None) -> float:
    env = os.environ if env is None else env
    raw = str(env.get("MESH_JOIN_ROW_TTL_S", "") or "").strip()
    value = float(raw) if raw else DEFAULT_ROW_TTL_S
    if value <= 0:
        raise ValueError("MESH_JOIN_ROW_TTL_S must be > 0")
    return value


def step_tolerance(env=None) -> int:
    env = os.environ if env is None else env
    raw = str(env.get("MESH_JOIN_STEP_TOLERANCE", "") or "").strip()
    value = int(raw) if raw else DEFAULT_STEP_TOLERANCE
    if value < 0:
        raise ValueError("MESH_JOIN_STEP_TOLERANCE must be >= 0")
    return value


# --------------------------------------------------------------------------- join context (joiner)


def validate_join_context(plan, join):
    """``{'fleet_step': S}``: S is an int at or beyond the plan's resume step."""
    if not isinstance(join, dict):
        raise ValueError("start-line join context must be a mapping")
    fleet_step = join.get("fleet_step")
    if type(fleet_step) is not int or fleet_step < 0:
        raise ValueError("start-line join context needs a non-negative integer fleet_step")
    if fleet_step < int(plan.get("resume_step", 0)):
        raise ValueError("start-line join fleet_step is below the plan's resume step")
    return {"fleet_step": int(fleet_step)}


# --------------------------------------------------------------------------- join host rows (coordinator)


def join_host_row(*, node, ssh_target, directory, ranks, required_env, composer_start,
                  position, name="", ssh_identity="", role="learner", allocated_at=None, replaces_node=None,
                  vacated_owner=False, expires_at=None, replaced_kind=None):
    """The coordinator-side record of one joiner host (ops/fleet/join_node.py).

    ``replaces_node`` (same box, NEW node id; 2026-09-12): the plan member
    whose box this joiner runs on. Both identities share the launch
    directory (``MESH_START_LINE_DIR`` is per launch), so the coordinator's
    member lane would otherwise see the joiner's heartbeats under the old
    member and refuse the whole sweep (``Wrong node identity in receipts``);
    with the declaration the departed member's directory is treated as
    free for this joiner (ops/fleet/start_line.collect ``reused``).

    ``vacated_owner`` (WP E, 2026-09-12): the row belongs to a plan OWNER
    whose block a planned handoff moved to another node; it re-enters the
    join door as a LEARNER on its original composer position. Every reader
    (admitter, box dispatcher, box preflight) additionally requires the
    live assignment to prove the node holds -- and is pending to hold --
    no checkpoint slot; unknown ownership refuses.

    ``replaced_kind`` (D1, 2026-09-23): ``"member"`` (default: ``replaces_node``
    is a plan member) or ``"joiner"`` (the box previously ran as a JOINER id
    that is now tombstoned; the member sweep is not involved). ``expires_at``:
    the registration's wall-clock expiry; an expired row that was never sealed
    and shows no presence is retired by the admitter."""
    row = {
        "schema": JOIN_HOST_SCHEMA, "node": int(node), "ssh_target": str(ssh_target),
        "directory": str(directory), "ranks": int(ranks), "required_env": dict(required_env or {}),
        "composer_start": int(composer_start), "position": int(position), "name": str(name or ""),
        "role": str(role), "allocated_at": float(time.time() if allocated_at is None else allocated_at),
    }
    if ssh_identity:
        row["ssh_identity"] = str(ssh_identity)
    if replaces_node is not None:
        row["replaces_node"] = int(replaces_node)
    if vacated_owner:
        row["vacated_owner"] = True
    if expires_at is not None:
        row["expires_at"] = float(expires_at)
    if replaced_kind is not None:
        row["replaced_kind"] = str(replaced_kind)
    return row


def join_step_of(row) -> int | None:
    """The row's join step (``MESH_JOIN_FLEET_STEP``), None when absent/garbled."""
    raw = str(((row or {}).get("required_env") or {}).get("MESH_JOIN_FLEET_STEP", "") or "").strip()
    return int(raw) if raw.isdigit() else None


def join_step_floor(row) -> int | None:
    """The rendered floor: ``issued_floor`` on a coordinator-issued row, else the row's own step."""
    if isinstance(row, dict) and type(row.get("issued_floor")) is int:
        return int(row["issued_floor"])
    return join_step_of(row)


def issued_row(base, step):
    """The coordinator-issued host row: ``base`` (the join_node registration)
    with every JOIN_STEP_KEYS entry lifted to ``step`` (>= the rendered floor).
    Deterministic in (base, step): the digest is reproducible after a coordinator
    restart. ``step`` equal to the floor returns ``base`` unchanged."""
    floor = join_step_of(base)
    if floor is None:
        raise ValueError("join host row carries no MESH_JOIN_FLEET_STEP")
    step = int(step)
    if step < floor:
        raise ValueError(f"issued join step {step} is below the rendered floor {floor}")
    if step == floor:
        return dict(base)
    env = dict(base.get("required_env") or {})
    env.update({"MESH_JOIN_FLEET_STEP": str(step), "MESH_MICROBATCH_CUDAGRAPH_CAPTURE_COMPLETED": str(step + 2),
                "MESH_START_LINE_RESUME_STEP": str(step)})
    return dict(base, required_env=env, issued_floor=int(floor), issued_step=step)


def join_step_keys_consistent(row) -> bool:
    step = join_step_of(row)
    env = (row or {}).get("required_env") or {}
    return (step is not None and str(env.get("MESH_MICROBATCH_CUDAGRAPH_CAPTURE_COMPLETED")) == str(step + 2)
            and str(env.get("MESH_START_LINE_RESUME_STEP")) == str(step))


def uses_join_pack(row) -> bool:
    """True when the row's joiner consumes a published join pack (D4): the pack
    gate judges only such rows; a pack-free row hydrates from the relays."""
    env = (row or {}).get("required_env") or {}
    return bool(str(env.get("MESH_JOIN_PACK_URL", "") or "").strip()) or str(env.get("MESH_JOIN_PACK_V2", "0")).strip() == "1"


def row_expires_at(row, *, ttl_s=None) -> float:
    """``expires_at`` when the row carries one, else allocated_at + the default TTL."""
    if isinstance(row.get("expires_at"), (int, float)):
        return float(row["expires_at"])
    return float(row.get("allocated_at") or 0.0) + float(row_ttl_s() if ttl_s is None else ttl_s)


def vacated_owner_row(plan, row) -> bool:
    """True when ``row`` is a plan OWNER's vacated-owner join row (validated
    shape); False for every ordinary joiner row."""
    member = plan["members"].get(str(row.get("node")))
    return bool(member is not None and member.get("role") == "owner" and row.get("vacated_owner") is True)


def validate_join_host(plan, row, *, amendments=None):
    """A joiner host: never a plan OWNER (unless a VACATED one, below), ranks
    >= 1, a real ssh target, the plan's launch directory, a learner/standby
    role, and a sealed source hash that is the plan's or one an active
    amendment authorizes for this node and role (``amendments`` = a verified
    source_amendment.Ledger or None). A plan LEARNER (standby flag or not)
    re-joining under its own id, or re-joining as a declared ``standby``, is
    accepted: the role change learner <-> standby is a join-row property,
    never an ownership one. ``replaces_node`` must name a plan member other
    than the joiner itself (the admitter additionally refuses it while that
    member still holds or is pending to hold a checkpoint slot in the live
    assignment).

    A plan OWNER row is accepted only with ``vacated_owner: true`` (its block
    was handed off; it returns as a learner): the shape check here, the
    live-ownership proof at every consumer (``delivered_assignment_holders``)."""
    validate_plan(plan)
    if not isinstance(row, dict) or row.get("schema") != JOIN_HOST_SCHEMA:
        raise ValueError("join host row schema mismatch")
    node = row.get("node")
    if type(node) is not int or node < 0:
        raise ValueError("join host row needs a non-negative integer node")
    member = plan["members"].get(str(node))
    if "vacated_owner" in row and row["vacated_owner"] is not True:
        raise ValueError("join host row vacated_owner must be true when present")
    if member is not None and member.get("role") == "owner" and row.get("vacated_owner") is not True:
        raise ValueError(f"node {node} is a plan OWNER: owners resume or fail over, they never join "
                         "(a handed-off owner re-enters with vacated_owner)")
    if row.get("vacated_owner") is True and (member is None or member.get("role") != "owner"):
        raise ValueError(f"join host row marks node {node} as a vacated owner but it is not a plan owner")
    replaces = row.get("replaces_node")
    if replaces is not None:
        if type(replaces) is not int or replaces < 0 or replaces == node:
            raise ValueError("join host row replaces_node must be another node's non-negative integer id")
        kind = row.get("replaced_kind", "member")
        if kind not in ("member", "joiner"):
            raise ValueError("join host row replaced_kind must be member or joiner")
        if kind == "member" and str(replaces) not in plan["members"]:
            raise ValueError(f"join host row replaces_node {replaces} is not a plan member")
        if kind == "joiner" and str(replaces) in plan["members"]:
            raise ValueError(f"join host row replaces_node {replaces} is a plan member, not a joiner")
    if type(row.get("ranks")) is not int or row["ranks"] < 1:
        raise ValueError("join host row needs ranks >= 1")
    if not isinstance(row.get("ssh_target"), str) or not _SSH_TARGET.fullmatch(row["ssh_target"]):
        raise ValueError("join host row has an invalid ssh target")
    directory = str(row.get("directory") or "")
    if not directory.startswith("/") or Path(directory).name != plan["launch_id"]:
        raise ValueError("join host row directory must be the plan's launch directory (…/<launch_id>)")
    if row.get("role", "learner") not in JOIN_ROLES:
        raise ValueError("join host row role must be learner or standby")
    if type(row.get("composer_start")) is not int or row["composer_start"] < 0:
        raise ValueError("join host row needs a non-negative composer_start")
    if not isinstance(row.get("required_env", {}), dict):
        raise ValueError("join host row required_env must be a mapping")
    if "issued_step" in row:
        # a coordinator-issued row (fresh join step): consistent step keys at or above the floor
        if type(row.get("issued_step")) is not int or type(row.get("issued_floor")) is not int \
                or row["issued_step"] < row["issued_floor"] or join_step_of(row) != row["issued_step"] \
                or not join_step_keys_consistent(row):
            raise ValueError("join host row issued step keys are inconsistent")
    sha = row.get("required_env", {}).get("MESH_START_LINE_SOURCE_SHA256", plan["source_sha256"])
    if sha != plan["source_sha256"]:
        from mesh.runtime.source_amendment import authorized_source
        if not authorized_source(plan, amendments, node, row.get("role", "learner"), sha):
            raise ValueError(f"join host row source hash {sha[:12]} is not the plan's and no active amendment authorizes it for node {node}")
    return row


def load_join_hosts(output_dir):
    """Every ``<output>/joiners/*.json`` row (unvalidated: the caller validates
    against its plan and reports bad rows instead of dying on one)."""
    rows = {}
    directory = Path(output_dir) / JOINERS_DIR
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.json")):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            rows[path.stem] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        if not isinstance(row, dict):
            rows[path.stem] = {"error": "join host row is not a JSON object"}
            continue
        rows[path.stem] = row
    return rows


RETIRED_DIR = "retired"
ISSUED_DIR = "issued"


def load_retired_join_hosts(output_dir) -> list[dict]:
    """Every parsable row under ``<output>/joiners/retired/`` (tombstones:
    replaced, expired, departed registrations)."""
    out = []
    directory = Path(output_dir) / JOINERS_DIR / RETIRED_DIR
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("*.json")):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(row, dict) and type(row.get("node")) is int:
            out.append(row)
    return out


def position_owners(output_dir, document=None, rows=None) -> dict[int, int]:
    """``{composer position: node id}`` for every position a JOIN registration
    ever claimed in this launch: live rows, retired rows (tombstones) and
    sealed joiner entries. A position belongs to its first node id for the
    life of the launch (I2: composer blocks are never recycled to another id;
    only the SAME id may re-register on it). Conflicting claims keep the
    sealed entry's node (then the live row's)."""
    owners: dict[int, int] = {}
    for row in load_retired_join_hosts(output_dir):
        if type(row.get("position")) is int:
            owners.setdefault(int(row["position"]), int(row["node"]))
    for row in (rows if rows is not None else load_join_hosts(output_dir)).values():
        if isinstance(row, dict) and type(row.get("position")) is int and type(row.get("node")) is int:
            owners[int(row["position"])] = int(row["node"])
    for node, entry in admitted_joiners(document).items():
        if type(entry.get("position")) is int:
            owners[int(entry["position"])] = int(node)
    return owners


def canonical_ssh_target(target) -> str:
    """``user@host[:port]`` with the default port made explicit (``root@h`` and
    ``root@h:22`` are one endpoint; the transport connects identically)."""
    target = str(target or "").strip()
    if not target:
        return ""
    user, _, hostport = target.rpartition("@")
    host, sep, port = hostport.rpartition(":")
    if not sep or not port.isdigit():
        host, port = hostport, "22"
    return f"{user}@{host.lower()}:{int(port)}"


def replaced_member(plan, row) -> int | None:
    """The plan member this join row replaces (same box, new node id): the declared
    ``replaces_node``, or the member whose ssh endpoint the row names under another
    id. A declaration that CONTRADICTS the endpoint (declares learner 1 while the
    endpoint belongs to member 0) raises: one box is never two members (Review round 2
    #2). None when the row replaces nobody."""
    members = plan.get("members", {})
    joiner = int(row["node"])
    endpoints = {}
    for node, member in members.items():
        endpoint = canonical_ssh_target(member.get("ssh_target"))
        if endpoint:
            endpoints.setdefault(endpoint, int(node))
    inferred = endpoints.get(canonical_ssh_target(row.get("ssh_target")))
    if inferred == joiner:
        inferred = None                       # the member's own endpoint under its own id (a same-id re-join)
    declared = row.get("replaces_node")
    declared = int(declared) if type(declared) is int and declared != joiner and str(declared) in members else None
    if declared is not None and inferred is not None and declared != inferred:
        raise ValueError(f"join host row declares replaces_node {declared} but its ssh endpoint belongs to plan member {inferred}")
    return declared if declared is not None else inferred


def reused_member_dirs(plan, rows) -> dict[int, int]:
    """``{plan member node: joiner node}`` for every join host row that replaces a
    plan member (``replaced_member``: declared, or inferred from the endpoint).
    The coordinator's member sweep drops that member's heartbeats when they
    carry the joiner's identity instead of refusing the whole sweep. Only
    parsable, non-contradictory rows count; the ADMITTER is what refuses a
    replacement of a live owner or a blind one."""
    out: dict[int, int] = {}
    for row in (rows or {}).values():
        if not isinstance(row, dict) or "error" in row or type(row.get("node")) is not int:
            continue
        try:
            member = replaced_member(plan, row)
        except ValueError:
            continue
        if member is not None:
            out[member] = int(row["node"])
    return out


def load_join_host(directory, *, node, ranks, launched=True):
    """The joiner reads the host row the coordinator delivered for it (fail
    closed: absent or foreign rows refuse the join). ``launched`` (default):
    the row the wrapper LAUNCHED from (``join_host.launched.json``) when it
    names this node; the delivered ``join_host.json`` otherwise (an older
    wrapper, or a direct call)."""
    from mesh.runtime.join_legacy import require_legacy
    require_legacy()
    snapshot = Path(directory) / JOIN_HOST_LAUNCHED_NAME
    if launched and snapshot.exists():
        try:
            row = json.loads(snapshot.read_text())
        except (OSError, ValueError):
            row = None
        if isinstance(row, dict) and row.get("schema") == JOIN_HOST_SCHEMA and row.get("node") == int(node) \
                and row.get("ranks") == int(ranks):
            return row
    path = Path(directory) / JOIN_HOST_NAME
    if not path.exists():
        raise RuntimeError(f"start-line join: {JOIN_HOST_NAME} absent -- register the host with ops/fleet/join_node.py "
                           "and wait one coordinator tick before launching")
    row = json.loads(path.read_text())
    if not isinstance(row, dict) or row.get("schema") != JOIN_HOST_SCHEMA:
        raise RuntimeError("start-line join: delivered host row schema mismatch")
    if row.get("node") != int(node) or row.get("ranks") != int(ranks):
        raise RuntimeError(f"start-line join: delivered host row names node {row.get('node')} x{row.get('ranks')} "
                           f"ranks, this process is node {int(node)} x{int(ranks)}")
    return row


# --------------------------------------------------------------------------- receipts


def join_receipt(plan, *, node, rank, ranks, completed, graph_count, fleet_step, hydration=None,
                 role="learner", pid=None, host_sha256="", amendments_sequence=0, vacated_owner=False,
                 start_step=None):
    """One rank's proof that it ran the two counted warmup steps against the
    current generation. ``start_step``: the step the process trained from (its
    delivered row's join step; None = ``fleet_step``, the legacy receipt);
    ``fleet_step``: the fleet step it OBSERVED (the newest delivered row) --
    the admitter's tolerance compares that with its own view. ``host_sha256``
    binds the coordinator-delivered host row the environment was validated
    against (``load_join_host``). ``vacated_owner``: the delivered row is a
    handed-off plan owner's learner re-entry (the preflight proved it holds
    no slot before any GPU was touched)."""
    validate_plan(plan)
    join = validate_join_context(plan, {"fleet_step": fleet_step})
    start = join["fleet_step"] if start_step is None else validate_join_context(plan, {"fleet_step": start_step})["fleet_step"]
    if type(ranks) is not int or ranks < 1 or not 0 <= int(rank) < ranks:
        raise ValueError("join receipt rank is outside the joiner's ranks")
    if completed != plan["warmup_steps"] or (graph_count < 1 and graphs_required(plan)):
        raise ValueError("join receipt requires completed warmup and a captured graph")
    if role not in JOIN_ROLES:
        raise ValueError("join receipt role must be learner or standby")
    member = plan["members"].get(str(node))
    if member is not None and member.get("role") == "owner" and not vacated_owner:
        raise ValueError("a plan owner never joins as a learner through the join door (a handed-off owner needs a vacated_owner row)")
    versions = runtime_versions()
    for key, version in plan.get("required_runtime", {}).items():
        if versions.get(key) != version:
            raise ValueError(f"join receipt runtime mismatch: {key}")
    summary = dict(hydration or {})
    return {
        "schema": JOIN_RECEIPT_SCHEMA, "plan_sha256": digest(plan), "node": int(node), "rank": int(rank),
        "ranks": int(ranks), "completed": int(completed), "fleet_step": join["fleet_step"], "start_step": start,
        "global_completed": start + int(completed), "graph_count": int(graph_count),
        "gpu_synchronized": True, "receipt_id": secrets.token_hex(16), "pid": pid or os.getpid(),
        "incarnation": process_incarnation(pid), "runtime": versions, "role": str(role),
        "hydration": summary, "host_sha256": str(host_sha256 or ""),
        # The source hash THIS process runs (amendment receipts: the
        # coordinator checks it against the host row it authorized) and the
        # ledger head the process verified at boot (fresh authorization: an
        # amended hash needs a head at or past its authorizing entry).
        "source_sha256": os.environ.get("MESH_START_LINE_SOURCE_SHA256", plan["source_sha256"]),
        "amendments_sequence": int(amendments_sequence),
    }


def validate_join_receipt(plan, receipt, *, host, fleet_step=None, tolerance=DEFAULT_STEP_TOLERANCE, amendments=None):
    """Validated exactly like a readiness receipt, minus the plan-member roster
    (the host row is the roster) and plus the fleet-step binding.

    ``fleet_step``: the coordinator's own view (max owner heartbeat step);
    None = no view -> REFUSED (never admit on the joiner's word alone).
    ``amendments``: the verified ledger; the receipt's ``source_sha256`` must
    be the hash the host row was authorized for.
    """
    plan_hash = digest(plan)
    host = validate_join_host(plan, host, amendments=amendments)
    host_sha = host.get("required_env", {}).get("MESH_START_LINE_SOURCE_SHA256", plan["source_sha256"])
    if receipt.get("source_sha256", plan["source_sha256"]) != host_sha:
        raise ValueError("join receipt source hash does not match the authorized host row")
    if host_sha != plan["source_sha256"]:
        # Fresh coordinator authorization at admission: the CURRENT ledger
        # must still authorize the hash (a revocation after boot refuses
        # here) and the joiner must have verified a head that already held
        # the authorizing entry (an older, replayed ledger cannot admit).
        entry = amendments.entry_for_hash(host_sha) if amendments is not None else None
        if entry is None or int(receipt.get("amendments_sequence", 0) or 0) < int(entry["sequence"]):
            raise ValueError("join receipt was produced against an amendment ledger older than the entry authorizing its hash")
    if not isinstance(receipt, dict) or receipt.get("schema") != JOIN_RECEIPT_SCHEMA:
        raise ValueError("join receipt schema mismatch")
    if receipt.get("plan_sha256") != plan_hash:
        raise ValueError("join receipt belongs to another launch plan")
    if receipt.get("node") != host["node"]:
        raise ValueError("join receipt node does not match the join host")
    if type(receipt.get("rank")) is not int or not 0 <= receipt["rank"] < host["ranks"]:
        raise ValueError("join receipt rank is outside the join host's ranks")
    if receipt.get("ranks") != host["ranks"]:
        raise ValueError("join receipt rank count disagrees with the join host")
    required = plan.get("required_runtime", {})
    if any(receipt.get("runtime", {}).get(name) != value for name, value in required.items()):
        raise ValueError("join receipt runtime mismatch")
    step = receipt.get("fleet_step")
    if type(step) is not int or step < int(plan.get("resume_step", 0)):
        raise ValueError("join receipt fleet step is invalid or below the plan's resume step")
    start = receipt.get("start_step", step)
    if type(start) is not int or start < int(plan.get("resume_step", 0)):
        raise ValueError("join receipt start step is invalid or below the plan's resume step")
    if step < start:
        raise ValueError("join receipt observed fleet step is below its own start step")
    host_step = join_step_of(host)
    if host_step is not None and start != host_step:
        raise ValueError(f"join receipt start step {start} is not its host row's join step {host_step}")
    if (receipt.get("completed") != plan["warmup_steps"]
            or receipt.get("global_completed") != start + plan["warmup_steps"]
            or (receipt.get("graph_count", 0) < 1 and graphs_required(plan))
            or receipt.get("gpu_synchronized") is not True or not receipt.get("receipt_id")
            or not receipt.get("incarnation") or receipt.get("role", "learner") not in JOIN_ROLES):
        raise ValueError("start-line invalid join receipt")
    if receipt.get("role", "learner") != host.get("role", "learner"):
        raise ValueError("join receipt role disagrees with the join host row")
    if receipt.get("host_sha256") != digest(host):
        raise ValueError("join receipt was not validated against this coordinator's host row (host digest mismatch)")
    if fleet_step is None:
        raise ValueError("join refused: the coordinator has no fleet-step view (no owner heartbeat carries completed_step)")
    if abs(int(step) - int(fleet_step)) > int(tolerance):
        raise ValueError(f"join receipt fleet step {step} is outside tolerance {tolerance} of the fleet step {fleet_step}")
    return receipt


def fleet_step_view(plan, rows, holders=None):
    """The coordinator's fleet step: the max ``completed_step`` over the presence
    rows of the ACTIVE assignment's ``holders`` (RC11: plan owners, adopters and
    admitted joiner holders alike); the plan's owners when ``holders`` is None
    (ownership unknown). None when no holder reports one."""
    owners = ({int(n) for n in holders} if holders is not None
              else {int(n) for n, m in plan["members"].items() if m["role"] == "owner"})
    steps = []
    for row in rows or ():
        try:
            if int(row.get("node")) in owners and row.get("completed_step") is not None:
                steps.append(int(row["completed_step"]))
        except (TypeError, ValueError):
            continue
    return max(steps) if steps else None


# --------------------------------------------------------------------------- joiner receipts document


ADMISSION_VERDICTS = ("pending", "admitted", "refused", "departed")


def joiner_receipts_document(plan, previous, admissions, *, sequence, amendments=None, verdicts=None, now=None):
    """Seal ``admissions`` = [(host_row, [receipt per rank]), ...] on top of the
    previous document (or None). Every rank of a node must be present with a
    valid receipt (validated by the caller); a node already sealed is replaced
    only when ALL its ranks present NEW incarnations (a re-join).

    ``verdicts`` = {node: (state, step)}: the box's quarantine verdict for an
    ALREADY sealed node (``admitted`` once every rank's heartbeat reports it with
    the sealed incarnations, ``refused``, or ``departed`` when an admitted joiner
    went silent past the admitter's horizon). Sealed per entry under
    ``admission`` so the ownership side (D3 join-world: an adopter candidate
    must be ``admitted``) reads ONE digest-bound roster. Entry schema (every
    field is written by this function; D3 consumers rely on them):

      node, ranks, role, position, composer_start (== composer_base), composer_span, region,
      start_step, fleet_step, receipts {"N:r": receipt_id},
      incarnations {"r": incarnation}, host_sha256, source_sha256,
      admitted_sequence, admission {state, step, sequence, at},
      [vacated_owner], [replaces_node, replaced_kind]
    """
    validate_plan(plan)
    plan_hash = digest(plan)
    joiners = {}
    if previous is not None:
        previous = validate_joiner_receipts(plan, previous)
        if int(sequence) <= int(previous["sequence"]):
            raise ValueError("joiner receipts sequence must advance")
        joiners = {k: dict(v) for k, v in previous["joiners"].items()}
    for host, rows in admissions:
        host = validate_join_host(plan, host, amendments=amendments)
        expected = {r for r in range(host["ranks"])}
        by_rank = {}
        incarnations = {}
        steps = set()
        observed = []
        for receipt in rows:
            rank = int(receipt["rank"])
            if rank in by_rank or rank not in expected:
                raise ValueError("duplicate or out-of-range join receipt rank")
            by_rank[rank] = str(receipt["receipt_id"])
            incarnations[str(rank)] = str(receipt["incarnation"])
            steps.add(int(receipt.get("start_step", receipt["fleet_step"])))
            observed.append(int(receipt["fleet_step"]))
        if set(by_rank) != expected:
            raise ValueError(f"join receipts missing {len(expected - set(by_rank))} ranks for node {host['node']}")
        if len(steps) != 1:
            raise ValueError(f"join receipts of node {host['node']} disagree on the start step")
        key = str(host["node"])
        old = joiners.get(key)
        if old is not None and any(old["incarnations"].get(r) == i for r, i in incarnations.items()):
            raise ValueError(f"node {host['node']} is already admitted with one of these incarnations")
        start = steps.pop()
        joiners[key] = {
            "node": int(host["node"]), "ranks": host["ranks"], "fleet_step": max(observed), "start_step": start,
            "role": host.get("role", "learner"),
            "composer_start": host["composer_start"], "composer_base": host["composer_start"],
            "position": host["position"], "composer_span": int(host["ranks"]),
            "region": str((host.get("required_env") or {}).get("MESH_BACKBONE_REGION", "") or ""),
            "receipts": {f"{host['node']}:{r}": by_rank[r] for r in sorted(by_rank)},
            "incarnations": incarnations, "admitted_sequence": int(sequence),
            # the exact host row this admission validated and the source hash it authorized
            # (WP E: a rolling amendment verifies ITS row was the one sealed, never "some row")
            "host_sha256": digest(host),
            "source_sha256": host.get("required_env", {}).get("MESH_START_LINE_SOURCE_SHA256", plan["source_sha256"]),
            # quarantine verdict: sealing the receipt is the start-line admission; the box's own coverage
            # gate decides ``admitted`` later (sealed by a verdict update, below)
            "admission": {"state": "pending", "step": None, "sequence": int(sequence),
                          "at": float(time.time() if now is None else now)},
        }
        if vacated_owner_row(plan, host):
            joiners[key]["vacated_owner"] = True
        if host.get("replaces_node") is not None:
            joiners[key]["replaces_node"] = int(host["replaces_node"])
            joiners[key]["replaced_kind"] = str(host.get("replaced_kind", "member"))
    for node, (state, step) in dict(verdicts or {}).items():
        key = str(int(node))
        if key not in joiners:
            raise ValueError(f"verdict for node {key} which is not sealed")
        if state not in ADMISSION_VERDICTS:
            raise ValueError(f"invalid admission verdict {state!r}")
        joiners[key] = dict(joiners[key], admission={"state": str(state), "step": None if step is None else int(step),
                                                     "sequence": int(sequence),
                                                     "at": float(time.time() if now is None else now)})
    return {"schema": JOINER_RECEIPTS_SCHEMA, "plan_sha256": plan_hash, "sequence": int(sequence),
            "joiners": dict(sorted(joiners.items(), key=lambda kv: int(kv[0])))}


def validate_joiner_receipts(plan, document):
    if not isinstance(document, dict) or document.get("schema") != JOINER_RECEIPTS_SCHEMA:
        raise ValueError("joiner receipts schema mismatch")
    if document.get("plan_sha256") != digest(plan):
        raise ValueError("joiner receipts belong to another launch plan")
    if type(document.get("sequence")) is not int or document["sequence"] < 1:
        raise ValueError("joiner receipts need a positive sequence")
    joiners = document.get("joiners")
    if not isinstance(joiners, dict):
        raise ValueError("joiner receipts need a joiners mapping")
    for key, entry in joiners.items():
        node = int(key)
        member = plan["members"].get(str(node))
        if member is not None and member.get("role") == "owner" and entry.get("vacated_owner") is not True:
            raise ValueError("joiner receipts name a plan owner")
        if entry.get("vacated_owner") is True and (member is None or member.get("role") != "owner"):
            raise ValueError("joiner receipts mark a non-owner as a vacated owner")
        if type(entry.get("ranks")) is not int or entry["ranks"] < 1 or entry.get("role") not in JOIN_ROLES:
            raise ValueError("joiner receipts entry invalid")
        expected = {f"{node}:{r}" for r in range(entry["ranks"])}
        if set(entry.get("receipts", {})) != expected or not all(entry["receipts"].values()):
            raise ValueError("joiner receipts entry does not cover every rank")
        if type(entry.get("fleet_step")) is not int or entry["fleet_step"] < int(plan.get("resume_step", 0)):
            raise ValueError("joiner receipts entry has an invalid fleet step")
        admission = entry.get("admission")
        if admission is not None and (not isinstance(admission, dict) or admission.get("state") not in ADMISSION_VERDICTS):
            raise ValueError("joiner receipts entry has an invalid admission verdict")
    return document


def joiner_admission_state(entry) -> str:
    """The sealed quarantine verdict of a joiner entry (``pending`` for entries
    sealed before verdicts existed)."""
    admission = (entry or {}).get("admission")
    return str(admission.get("state")) if isinstance(admission, dict) else "pending"


def joiner_admitted(document, receipt):
    """True when ``document`` seals exactly this receipt (id + node + rank)."""
    entry = (document or {}).get("joiners", {}).get(str(receipt.get("node")))
    if not entry:
        return False
    return entry.get("receipts", {}).get(f"{receipt['node']}:{receipt['rank']}") == receipt.get("receipt_id")


def admitted_joiners(document):
    """{node: entry} of the sealed joiners (empty for None)."""
    if not document:
        return {}
    return {int(k): v for k, v in document.get("joiners", {}).items()}


# --------------------------------------------------------------------------- the joiner's wait


def delivered_fleet_step(directory, plan, *, now=None) -> int | None:
    """The fresh step from the delivered ``fleet_step.json``: schema, plan digest
    and a delivery age (the file's LOCAL mtime, no cross-host clock) within
    2 x the owner lease TTL; None otherwise."""
    path = Path(directory) / FLEET_STEP_NAME
    try:
        document = json.loads(path.read_text())
        age = (time.time() if now is None else float(now)) - path.stat().st_mtime
    except (OSError, ValueError):
        return None
    if (not isinstance(document, dict) or document.get("schema") != FLEET_STEP_SCHEMA
            or document.get("plan_sha256") != digest(plan) or type(document.get("fleet_step")) is not int
            or type(document.get("sequence")) is not int or age > 2.0 * float(plan.get("owner_lease_s", 90))):
        return None
    return int(document["fleet_step"])


def observed_fleet_step(directory, host, start_step, plan=None) -> int:
    """The fleet step this joiner observes NOW: the delivered ``fleet_step.json``
    (every coordinator pass) when fresh, else the join step of the newest
    delivered ``join_host.json`` (the coordinator re-issues it at its view) of the
    same registration as the launched row; never below ``start_step``."""
    step = int(start_step)
    if plan is not None:
        live = delivered_fleet_step(directory, plan)
        if live is not None:
            step = max(step, live)
    try:
        latest = json.loads((Path(directory) / JOIN_HOST_NAME).read_text())
    except (OSError, ValueError):
        return step
    if not isinstance(latest, dict) or any(latest.get(k) != host.get(k)
                                           for k in ("node", "position", "composer_start", "allocated_at")):
        return step
    latest_step = join_step_of(latest)
    return max(step, int(latest_step)) if latest_step is not None else step


JOIN_PROGRESS_SCHEMA = "join_progress:1"
_PROGRESS_STOPS: dict = {}


def start_join_progress_presence(directory, *, node, rank, admission_of=None, poll_s: float = 2.0):
    """Pre-warmup presence (D4/D5, Review r1): from the first pull on, the joiner
    heartbeats ``heartbeat-r<rank>.json`` in the coordinator's READ format (pid,
    incarnation, boot id, monotonic stamp) with schema ``join_progress:1`` and its
    admission phase, so a slow cold hydration is VISIBLE -- the admitter's reaper
    never retires a registration that is making progress, and status shows
    ``hydrating``. Never a receipt: the admitter seals only ``join_receipt:1`` rows.
    ``wait_after_join_warmup`` stops it before presenting the receipt."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    stop = threading.Event()
    key = (str(directory), int(rank))
    previous = _PROGRESS_STOPS.pop(key, None)
    if previous is not None:
        previous.set()
    _PROGRESS_STOPS[key] = stop
    pid = os.getpid()

    def beat():
        while not stop.is_set():
            try:
                phase = "hydrating"
                if admission_of is not None:
                    try:
                        phase = str(admission_of())
                    except Exception:  # noqa: BLE001 - the heartbeat never dies on a probe
                        phase = "unknown"
                atomic_json(directory / f"heartbeat-r{int(rank)}.json", {
                    "schema": JOIN_PROGRESS_SCHEMA, "node": int(node), "rank": int(rank), "pid": pid,
                    "incarnation": process_incarnation(pid), "boot_id": boot_id(), "phase": "hydrating",
                    "admission": phase, "heartbeat_monotonic": time.monotonic()}, durable=False)
            except OSError:
                return
            stop.wait(poll_s)
    _mesh_threads.Thread(target=beat, daemon=True, name="join-progress-presence").start()
    return stop


def stop_join_progress_presence(directory, rank) -> None:
    stop = _PROGRESS_STOPS.pop((str(Path(directory)), int(rank)), None)
    if stop is not None:
        stop.set()


def join_wait_timeout_s(plan, hydration=None, env=None) -> float:
    """The joiner's bound on waiting for its sealed receipt (D5): at least the
    plan's ``participant_timeout_s``, and at least the hydration time the box
    actually needed plus MESH_JOIN_RECEIPT_MARGIN_S (600) -- a slow cold joiner
    is never refused by a bound sized for a warm member."""
    env = os.environ if env is None else env
    margin = float(str(env.get("MESH_JOIN_RECEIPT_MARGIN_S", "") or "600"))
    spent = 0.0
    for lane in ("trunk", "experts"):
        try:
            spent += float(((hydration or {}).get(lane) or {}).get("seconds", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
    ceiling = float(((hydration or {}).get("ceiling_s") or 0.0) or 0.0)
    return max(float(plan.get("participant_timeout_s", 2400)), spent + margin, ceiling + margin)


def wait_after_join_warmup(*, directory, node, rank, ranks, completed, graph_count, fleet_step,
                           synchronize, hydration=None, role="learner", required_env=None, log=print,
                           poll_s=0.25, admission_of=None):
    """The joiner's counterpart of ``wait_after_warmup``: prove the warmup,
    present the join receipt, wait for the coordinator to seal it, then require
    a fresh owner lease. Returns the sealing document.

    ``fleet_step`` is the process's START step (``--start-step``, the launched
    row's join step); the receipt's ``fleet_step`` is the fleet step observed
    from the newest delivered row, refreshed on every heartbeat (D4).

    ``admission_of`` (mesh/runtime/join_gating.py): a callable returning the
    box's admission phase (``hydrating`` / ``quarantine`` / ``admitted`` /
    ``refused``); every presence heartbeat carries it as ``admission`` so the
    coordinator can tell a sealed-but-quarantined joiner from an admitted
    one. None = the field is absent (today's heartbeat)."""
    from mesh.runtime.join_legacy import require_legacy
    require_legacy()
    directory = Path(directory)
    plan = validate_plan(json.loads((directory / "plan.json").read_text()))
    # Source amendments: the delivered, verified, replay-protected ledger is
    # the authorization context for BOTH validations below (a patched joiner
    # runs a hash the plan does not name). A broken ledger raises here.
    from mesh.runtime.source_amendment import Ledger
    amendments = Ledger.load_delivered(directory, plan)
    # The coordinator-delivered host row is the sealed configuration this
    # process must match (its wrapper env); ``required_env`` adds keys on top.
    host = validate_join_host(plan, load_join_host(directory, node=node, ranks=ranks), amendments=amendments)
    sealed_env = dict(host.get("required_env", {}))
    sealed_env.update(dict(required_env or {}))
    validate_environment(plan, node, phase="post-warmup", member={"required_env": sealed_env, "role": host.get("role", role)},
                         amendments=amendments)
    release_path, run_path = directory / "release.json", directory / "run.json"
    if not release_path.exists() or not run_path.exists():
        raise RuntimeError("start-line join needs a released, running launch (release.json/run.json absent)")
    release = json.loads(release_path.read_text())
    if release.get("plan_sha256") != digest(plan):
        raise RuntimeError("start-line release belongs to another plan")
    if json.loads(run_path.read_text()) != phase_document(release, "run"):
        raise RuntimeError("start-line run decision mismatch")
    synchronize()
    stop_join_progress_presence(directory, rank)
    receipt = join_receipt(plan, node=node, rank=rank, ranks=ranks, completed=completed,
                           graph_count=graph_count, fleet_step=observed_fleet_step(directory, host, fleet_step, plan),
                           start_step=int(fleet_step), hydration=hydration,
                           role=host.get("role", role), host_sha256=digest(host),
                           amendments_sequence=(amendments.next_sequence - 1) if amendments is not None else 0,
                           vacated_owner=vacated_owner_row(plan, host))
    atomic_json(directory / f"join-r{rank}.json", receipt)
    state = {"phase": JOIN_PHASE, "release_sha256": digest(release)}
    stop = threading.Event()
    _PRESENCE_STOPS.setdefault(str(directory), []).append(stop)

    def heartbeat():
        while not stop.is_set():
            try:
                progress = progress_of(directory)
                hold = hold_of(directory)
                admission = None
                if admission_of is not None:
                    try:
                        admission = str(admission_of())
                    except Exception:  # noqa: BLE001 - the heartbeat never dies on a probe
                        admission = "unknown"
                atomic_json(directory / f"heartbeat-r{rank}.json", dict(
                    receipt, **state, fleet_step=observed_fleet_step(directory, host, receipt["fleet_step"], plan),
                    heartbeat_monotonic=time.monotonic(), boot_id=boot_id(),
                    **({"completed_step": int(progress)} if progress is not None else {}),
                    **({"hold": hold} if hold is not None else {}),
                    **({"admission": admission} if admission is not None else {}),
                    **presence_extras()), durable=False)
            except OSError:
                return
            stop.wait(2)
    _mesh_threads.Thread(target=heartbeat, daemon=True, name="start-line-join-presence").start()
    started, logged = time.monotonic(), -60.0
    timeout_s = join_wait_timeout_s(plan, hydration)
    while True:
        if time.monotonic() - started > timeout_s:
            raise TimeoutError(f"start-line join timed out after {timeout_s:.0f}s; no optimizer steps permitted")
        if (directory / "abort.json").exists():
            abort = json.loads((directory / "abort.json").read_text())
            if abort.get("plan_sha256") == digest(plan):
                raise RuntimeError("start-line aborted by launch coordinator")
        path = directory / JOINER_RECEIPTS_NAME
        if path.exists():
            document = validate_joiner_receipts(plan, json.loads(path.read_text()))
            if joiner_admitted(document, receipt):
                state["phase"] = JOINED_PHASE
                if LaunchGate(directory).check():
                    log(f"start_line=joined node={node} rank={rank} launch={plan['launch_id']} "
                        f"fleet_step={int(fleet_step)} sequence={document['sequence']}", flush=True)
                    return document
        if time.monotonic() - started - logged >= 60:
            logged = time.monotonic() - started
            log(f"start_line={state['phase']} node={node} rank={rank} graphs={graph_count} "
                f"fleet_step={int(fleet_step)} waited_s={logged:.0f}", flush=True)
        time.sleep(poll_s)
