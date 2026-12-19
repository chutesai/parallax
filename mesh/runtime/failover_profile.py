"""The sealed automatic-failover profile of the next generation (R3, 2026-09-07).

Review finding R3 (docs/ops/POST_START012_IMPLEMENTATION_REVIEW_20260907.md):
the coordinator defaulted to ``failover`` while the trainer built its promotion
site only under ``MESH_PROMOTION_TRIGGER=1`` (default 0), which the generator
never emitted -- the coordinator alone is not automatic failover. This module is
the ONE definition every party shares:

  * ``BOX``       -- the keys every generated box wrapper seals (owners, learners,
                     standby learners; the JOIN form overrides ``MESH_JOIN_ANY_STEP``
                     to 1 for the joining process only, see below). The generator
                     adds two per-box pins next to it: ``MESH_PROMOTION_RELAYS``
                     (the box's rotated relay list, INV-2: the promotion client
                     dials relays only) and ``MESH_BACKBONE_CSRDA_RELAYS`` (the
                     relay assignment-authority pin the COORDINATOR reads from the
                     plan via ops/fleet/owner_failover.relays_from_members -- the
                     template's env_tail already carries it, but only a SEALED key
                     reaches the plan; unsealed, the supervisor silently ran the
                     legacy schema-2 loop).
  * ``HOME``      -- the keys the four syncer homes' ``home.<relay>.env`` carry.
  * ``RELAY``     -- the keys the four relays' ``fabric_syncer.env.vpc.<relay>`` carry.
  * ``PLAN``      -- what ``ops/fleet/start_line.py create`` seals into the plan
                     (``owner_loss`` policy / lease schema / stall stop, the adopter
                     pool minimum, the required capabilities).
  * ``fingerprint()`` -- sha256 over all of the above; written to SUCCESSOR.json,
                     FAILOVER_PROFILE.json, WRAPPERS.json, the relay/home env and the
                     plan, so a mixed generation is detectable everywhere.

User decisions applied (the review's "Decisions supported" section):
  MESH_OWNER_LOSS_POLICY=failover        production profile default
  MESH_GDN2_OWNERSHIP=trunk              trunk owns the GDN2 matrices; the canonical
                                         hold-out lane's launch arguments are RETIRED
                                         (``retired_launch_args``): every
                                         ``--pre-step-lowrank-gradient-*`` token of the
                                         sealed base args (selectors, canonical-accum
                                         and their companions) is dropped from the
                                         effective argv by the generated wrapper.
  MESH_TRUNK_INSTALL_SURVIVAL=strict     end-of-step install survival, fail closed
  forced outer momentum                  stays disabled: no runtime-controls file is
                                         generated (``qualify_successor.py profile``
                                         refuses one), push_runtime_controls.py is
                                         operator-only
  one lease/wire/config generation       MESH_START_LINE_LEASE_SCHEMA=3 on boxes,
                                         homes, relays and in the plan; ``create``
                                         refuses a plan whose boxes/services declare
                                         another schema or leave some parties undeclared

MESH_JOIN_ANY_STEP -- why members seal ``0``
--------------------------------------------
``MESH_JOIN_ANY_STEP=1`` is the trainer's PER-PROCESS "I am a pack-free joiner"
switch: at entry (scripts/experiment_local_parallax_c_sweep.py
``_validate_start_line_entry_environment``) it demands the coordinator-delivered
``join_host.json`` (mesh/runtime/join_boot.join_member_for_entry, absent = refused)
and later the full join contract (``MESH_JOIN_FLEET_STEP``, no init checkpoint,
LR ramp, mesh/runtime/join_hydration.join_any_step_contract). A launch PARTICIPANT
carrying ``1`` refuses to boot. The generation's join-at-any-step capability is
therefore sealed as: the JOIN wrapper form (ops/fleet/join_node.py, which sets
``MESH_JOIN_ANY_STEP=1`` on the joining process), the coordinator's always-on
join admitter, ``spare_slots >= 1`` reserved composer/data slots (the join
capacity, checked by ``qualify_successor.py profile``) and every receipt's
``join_hydration.available`` attestation; members seal ``MESH_JOIN_ANY_STEP=0``
explicitly so the sealed env documents the mode. Universe growth beyond the spare
slots (``MESH_BACKBONE_WORLD_SIZE_GROWABLE`` on relays, ``MESH_TRUNK_AUTO_LEARNERS``
on homes) stays at its pinned default (off) and is emitted explicitly as ``0``
(the home pin lives in mesh/runtime/trunk_syncer/successor.py; see the report).

Receipt attestation (``attest_capabilities`` / ``trainer_capabilities``)
----------------------------------------------------------------------
Every readiness receipt of a profile launch carries ``capabilities``::

    {"schema": "failover_capabilities:1", "profile": ..., "profile_sha256": ...,
     "role": "owner"|"learner",
     "promotion_trigger": {"constructed": bool, "hooks_digest": sha256,
                           "hooks": [wired RoleFlipHooks names], "relays": [...],
                           "holder_role": bool|None, "checkpoint_factory": bool,
                           "bank": bool, "survivor_install": bool,
                           "adopter_eligible": bool},
     "install_survival": {"mode": "strict"|"observe"|"off"|"unbuilt"},
     "gdn2_ownership": {"policy": ..., "source": ..., "removed_keys_digest": ...,
                        "removed_view_keys": n, "overlap_params": n,
                        "trunk_owned_params": n, "canonical_lane_active": bool},
     "join_hydration": {"available": bool, "keyframe_relay": str},
     "lease_schema": 3}

``survivor_install`` (owners): the site exists, has a relay client and the
trunk-owner + connection-weight hooks (the path a surviving owner's role flip
uses). ``adopter_eligible`` (learners): the site exists, has a relay client, a
fleet-checkpoint factory (the fleet-checkpoint env is sealed) and a bank
(routed-expert runtimes). ``release_document`` REQUIRES what the plan demands
(``PLAN['required_capabilities']``) and an eligible adopter pool of at least
``plan['min_adopter_pool']`` (default 2); otherwise the launch is refused with
``automatic failover launch refused: <reason>``.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence

PROFILE = "auto-failover-v1"
CAPABILITIES_SCHEMA = "failover_capabilities:1"
LEASE_SCHEMA = 3
MIN_ADOPTER_POOL_DEFAULT = 2
RETIRED_ARG_PREFIX = "--pre-step-lowrank-gradient"

# Every box wrapper (owners and learners). Order is stable for digests.
BOX: dict[str, str] = {
    "MESH_FAILOVER_PROFILE": PROFILE,
    "MESH_PROMOTION_TRIGGER": "1",
    "MESH_OWNER_LOSS_POLICY": "failover",
    "MESH_OWNER_STALL_STOP": "1",
    "MESH_TRUNK_INSTALL_SURVIVAL": "strict",
    "MESH_GDN2_OWNERSHIP": "trunk",
    "MESH_FLEET_ASSIGNMENT_WRITEBACK": "1",
    "MESH_START_LINE_LEASE_SCHEMA": str(LEASE_SCHEMA),
    # members are launch participants; the JOIN form sets 1 (module docstring)
    "MESH_JOIN_ANY_STEP": "0",
    # I8 (rca_join RC10): an adopter proves a POSITIVE owner-checkpoint capacity before its
    # CAS and again at activation; an unknown verdict (no sealed owner wave, no checkpoint
    # dir) refuses. The generator must seal MESH_CHECKPOINT_OWNER_WAVE_BYTES (the measured
    # owner wave) on every box, else no box of the generation can adopt (loud, fail closed).
    "MESH_PROMOTION_REQUIRE_OWNER_CAPACITY": "1",
}
# Join-any-box bounds (2026-09-23 join fix set: D4/D5 progress-based hydration, quarantine exit,
# follower barrier, receipt wait). Read on the JOINER box (mesh/runtime/join_hydration.py,
# join_gating.py, join_boot.py, join_admission.join_wait_timeout_s); a join render carries the
# sealed learner consensus, so sealing them on every member seals them on every joiner. Values
# are the reviewed code defaults, pinned so an ambient box env (c32*.env is sourced before the
# sealed block: epsilon r17) can never change a join bound, and so the box preflight sees drift.
JOIN_BOUNDS: dict[str, str] = {
    "MESH_JOIN_STEP_TOLERANCE": "512",           # |fresh fleet step - coordinator view| (the admitter's own default)
    "MESH_JOIN_HYDRATION_TIMEOUT_S": "1800",     # legacy floor; the ceiling scales with bytes / rate (D5)
    "MESH_JOIN_TRUNK_TIMEOUT_S": "900",
    "MESH_JOIN_PROGRESS_S": "10",
    "MESH_JOIN_STALL_S": "300",                  # no byte for 300 s fails a lane (slow-but-steady never does)
    "MESH_JOIN_MIN_RATE_MBPS": "2.0",
    "MESH_JOIN_CEILING_SAFETY": "3.0",
    "MESH_JOIN_TRUNK_UNPACED": "1",
    "MESH_JOIN_EXPERT_MAX_LAG_STEPS": "512",
    "MESH_JOIN_QUARANTINE_MAX_STEPS": "0",       # 0 = no step ceiling: the stall rule decides
    "MESH_JOIN_QUARANTINE_STALL_EVALS": "64",
    "MESH_JOIN_FOLLOWER_WAIT_S": "0",            # 0 = no absolute bound: the leader-heartbeat stall decides
    "MESH_JOIN_FOLLOWER_STALL_S": "900",
    "MESH_JOIN_RECEIPT_MARGIN_S": "600",
}
BOX.update(JOIN_BOUNDS)
# v13 design rule (2026-09-23): joiners never adopt (plan owner_loss.joiner_ownership=false); the
# box seal makes the decision visible and validated on every wrapper (create() / box_env refuse a
# drift) and a JOIN render carries it through the learner consensus.
BOX["MESH_JOINER_ADOPTION"] = "0"
# The four syncer homes (home.<relay>.env): declarative + the coordinator-side
# policy keys the homes' operators read; the trunk auto-admission pin stays at
# the successor default and is emitted explicitly.
HOME: dict[str, str] = {
    "MESH_FAILOVER_PROFILE": PROFILE,
    "MESH_START_LINE_LEASE_SCHEMA": str(LEASE_SCHEMA),
    "MESH_OWNER_LOSS_POLICY": "failover",
    "MESH_OWNER_STALL_STOP": "1",
    "MESH_FLEET_ASSIGNMENT_WRITEBACK": "1",
    # I10 (2026-09-23 rca_join section 7): trunk homes FOLLOW the relay's ACTIVE owner
    # assignment (ops/a1/run_syncer_home.py poll_assignment -> promotion_trigger.
    # roster_with_assignment): the holder of every block is an owner on every home. Unset
    # (the code default 0 = off) on all four b129 homes, adopter n16 stayed owner=false and
    # its envelopes never counted toward the owner quorum. Sealed on, never an opt-in.
    "MESH_TRUNK_ASSIGNMENT_POLL_S": "15",
}
# The four relays (fabric_syncer.env.vpc.<relay>).
RELAY: dict[str, str] = {
    "MESH_FAILOVER_PROFILE": PROFILE,
    "MESH_START_LINE_LEASE_SCHEMA": str(LEASE_SCHEMA),
    "MESH_BACKBONE_WORLD_SIZE_GROWABLE": "0",
}
# The coordinator's adopter-selection policy (ops/fleet/owner_failover.FailoverConfig: F1/F2/F3/F4),
# sealed into plan['owner_loss'] so the policy a launch ran under is part of plan_sha256. Values are
# the reviewed code defaults; the coordinator's MESH_OWNER_ADOPTER_* env still overrides (the
# operator's emergency knob, the same precedence as every other owner_loss setting).
# ``adopter_install_timeout_s`` is deliberately NOT pinned: its default is DERIVED
# (max(900, 5 x owner_loss.phase_timeout_s)) and a fixed seal would drop that scaling.
ADOPTER_POLICY: dict = {
    "adopter_max_quarantined_keys": 0,
    "adopter_max_evl_lag_s": 600.0,
    "adopter_max_step_lag": 256,
    "adopter_measure_wait_s": 300.0,
    "adopter_retry_attempts": 3,
    "adopter_max_reselections": 8,
}
# Sealed into plan.json by ops/fleet/start_line.py create.
PLAN: dict = {
    "owner_loss": {"policy": "failover", "lease_schema": LEASE_SCHEMA, "stall_stop": True,
                   "require_owner_capacity": True, **ADOPTER_POLICY,
                   # v13 design rule (2026-09-23): adoption is plan-learner promotion only; an
                   # admitted joiner trains as a learner and is never an adopter candidate, its
                   # rows never ride the lease (schema 3). Pairs with BOX MESH_JOINER_ADOPTION=0.
                   "joiner_ownership": False},
    "min_adopter_pool": MIN_ADOPTER_POOL_DEFAULT,
    "required_capabilities": {
        "owner": ["promotion_trigger.constructed", "promotion_trigger.survivor_install"],
        "learner": [],
        "standby": ["promotion_trigger.constructed", "promotion_trigger.adopter_eligible"],
        "all": ["install_survival.mode=strict", "gdn2_ownership.policy=trunk",
                "join_hydration.available", "lease_schema=3"],
    },
}
_DECLARATION_KEY = "MESH_START_LINE_LEASE_SCHEMA"


def fingerprint() -> str:
    return hashlib.sha256(json.dumps(
        {"profile": PROFILE, "box": BOX, "home": HOME, "relay": RELAY, "plan": PLAN},
        sort_keys=True).encode()).hexdigest()


def document(*, retired_launch_args: Mapping[str, Sequence[str]] | None = None,
             join_capacity: int | None = None) -> dict:
    """The sealed FAILOVER_PROFILE.json body."""
    body = {"schema": "failover_profile:1", "profile": PROFILE, "sha256": fingerprint(),
            "box": dict(BOX), "home": dict(HOME), "relay": dict(RELAY), "plan": json.loads(json.dumps(PLAN)),
            "runtime_controls": "disabled: no runtime_controls.json is generated; push_runtime_controls.py is operator-only",
            "join_any_step": {"members": "MESH_JOIN_ANY_STEP=0 (launch participants)",
                              "joiners": "ops/fleet/join_node.py JOIN form seals MESH_JOIN_ANY_STEP=1",
                              "capacity_spare_slots": join_capacity,
                              "growable_universe": RELAY["MESH_BACKBONE_WORLD_SIZE_GROWABLE"] == "1"}}
    if retired_launch_args is not None:
        body["retired_launch_args"] = {k: list(v) for k, v in retired_launch_args.items()}
        body["retired_launch_args_sha256"] = retired_args_digest(retired_launch_args)
    return body


# --------------------------------------------------------------------------- retired launch args
def retired_launch_args(base_args: Sequence[str], *, prefix: str = RETIRED_ARG_PREFIX) -> dict[str, list[str]]:
    """Split the retired (canonical hold-out lane) tokens of a sealed base argv
    into ``pairs`` (flag + value) and ``flags`` (bare), decided from the ACTUAL
    positions: a retired token followed by another ``--`` token (or the end) is
    bare. Only tokens with ``prefix`` are retired; nothing is guessed."""
    pairs: list[str] = []
    flags: list[str] = []
    tokens = [str(t) for t in base_args]
    for index, token in enumerate(tokens):
        if not token.startswith(prefix):
            continue
        following = tokens[index + 1] if index + 1 < len(tokens) else "--"
        (flags if following.startswith("--") else pairs).append(token)
    return {"pairs": sorted(set(pairs)), "flags": sorted(set(flags))}


def retired_args_digest(retired: Mapping[str, Sequence[str]]) -> str:
    return hashlib.sha256(json.dumps({k: sorted(retired[k]) for k in sorted(retired)}, sort_keys=True).encode()).hexdigest()


def retired_tokens_present(argv: Iterable[str], retired: Mapping[str, Sequence[str]]) -> list[str]:
    banned = set(retired.get("pairs", ())) | set(retired.get("flags", ()))
    return sorted(t for t in argv if t in banned)


# --------------------------------------------------------------------------- env validation
def missing_or_wrong(expected: Mapping[str, str], env: Mapping[str, str]) -> dict[str, dict]:
    """{key: {'expected', 'actual'}} for every profile key the env lacks or contradicts."""
    return {k: {"expected": v, "actual": env.get(k)} for k, v in expected.items() if env.get(k) != v}


def box_env(env: Mapping[str, str]) -> dict[str, dict]:
    return missing_or_wrong(BOX, env)


def declared_lease_schema(env: Mapping[str, str]) -> int | None:
    raw = env.get(_DECLARATION_KEY)
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{_DECLARATION_KEY}={raw!r} is not an integer") from exc


def check_lease_schema_coherence(boxes: Mapping[str, Mapping[str, str]], services: Mapping[str, Mapping] | None = None,
                                 *, expected: int = LEASE_SCHEMA) -> int | None:
    """One coherent generation: either NO party declares a lease schema (a legacy
    plan) or EVERY box and EVERY service declares the same one, and it is
    ``expected``. Returns the declared schema (None = legacy). Raises ValueError
    naming the offending parties otherwise."""
    declared: dict[str, int | None] = {}
    for node, env in boxes.items():
        declared[f"box:{node}"] = declared_lease_schema(env)
    for name, service in (services or {}).items():
        raw = service.get("lease_schema")
        declared[f"service:{name}"] = None if raw in (None, "") else int(raw)
    values = {v for v in declared.values() if v is not None}
    if not values:
        return None
    undeclared = sorted(k for k, v in declared.items() if v is None)
    if undeclared:
        raise ValueError("mixed lease schema generation: undeclared parties "
                         + ", ".join(undeclared) + f" while others declare {sorted(values)}")
    if len(values) > 1:
        raise ValueError("mixed lease schema generation: "
                         + ", ".join(f"{k}={v}" for k, v in sorted(declared.items())))
    (value,) = values
    if int(value) != int(expected):
        raise ValueError(f"lease schema {value} declared but this generation runs schema {expected}")
    return int(value)


# --------------------------------------------------------------------------- attestation
_HOOK_NAMES = ("set_trunk_owner", "set_connection_weight", "csrda_role_flip",
               "fleet_checkpoint_factory", "release_fleet_checkpoint")


def hooks_digest(site) -> tuple[str, list[str]]:
    """sha256 over the wired RoleFlipHooks names, the trigger cadence/budgets and
    the relay endpoints of a TrainerPromotionSite (which hooks the site CAN pull)."""
    hooks = getattr(site, "hooks", None)
    wired = [name for name in _HOOK_NAMES if getattr(hooks, name, None) is not None]
    config = getattr(site, "config", None)
    relay = getattr(site, "relay", None)
    relays = sorted(str(k) for k in getattr(relay, "stubs", {}) or {}) if relay is not None else []
    payload = {
        "hooks": wired, "relays": relays,
        "config": {name: getattr(config, name, None) for name in (
            "poll_steps", "hold_poll_s", "phase_budget_s", "attest_wait_s", "min_attestations",
            "escrow_quorum", "activate_at", "handoff_drain_budget_s", "owner_rewarm_steps",
            "contribution_ramp", "contribution_floor")},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest(), wired


def attest_capabilities(*, role: str, promotion_site=None, has_bank: bool | None = None,
                        install_survival_mode: str = "unbuilt", gdn2_resolution=None,
                        canonical_lane_active: bool = False, join_available: bool = False,
                        keyframe_relay: str = "", lease_schema: int | None = LEASE_SCHEMA) -> dict:
    """Build the receipt's ``capabilities`` block from LIVE trainer objects (never
    from env alone: the site must actually have been constructed)."""
    if role not in ("owner", "learner"):
        raise ValueError("capabilities role must be owner or learner")
    constructed = promotion_site is not None
    digest_value, wired = hooks_digest(promotion_site) if constructed else ("", [])
    relay = getattr(promotion_site, "relay", None) if constructed else None
    relays = sorted(str(k) for k in getattr(relay, "stubs", {}) or {}) if relay is not None else []
    factory = constructed and getattr(getattr(promotion_site, "hooks", None), "fleet_checkpoint_factory", None) is not None
    if has_bank is None and constructed:
        try:
            runtimes = list(getattr(getattr(promotion_site, "local", None), "coordinator", None).runtimes)
        except Exception:  # noqa: BLE001 - absent coordinator = no bank
            runtimes = []
        has_bank = bool(runtimes)
    has_bank = bool(has_bank)
    survivor_install = bool(constructed and relay is not None
                            and "set_trunk_owner" in wired and "set_connection_weight" in wired)
    adopter_eligible = bool(role == "learner" and constructed and relay is not None and factory and has_bank)
    gdn2 = {"policy": "unresolved", "source": "", "removed_keys_digest": "", "removed_view_keys": 0,
            "overlap_params": 0, "trunk_owned_params": 0, "canonical_lane_active": bool(canonical_lane_active)}
    if gdn2_resolution is not None:
        described = gdn2_resolution.describe() if hasattr(gdn2_resolution, "describe") else dict(gdn2_resolution)
        gdn2.update({"policy": str(described.get("policy", "")), "source": str(described.get("source", "")),
                     "removed_keys_digest": str(described.get("removed_digest", "")),
                     "removed_view_keys": int(described.get("removed_view_keys", 0)),
                     "overlap_params": int(described.get("overlap_params", 0)),
                     "trunk_owned_params": int(described.get("trunk_owned_params", 0))})
    return {
        "schema": CAPABILITIES_SCHEMA, "profile": PROFILE, "profile_sha256": fingerprint(), "role": role,
        "promotion_trigger": {
            "constructed": constructed, "hooks_digest": digest_value, "hooks": wired, "relays": relays,
            "holder_role": getattr(promotion_site, "holder_role", None) if constructed else None,
            "checkpoint_factory": bool(factory), "bank": has_bank,
            "survivor_install": survivor_install, "adopter_eligible": adopter_eligible,
        },
        "install_survival": {"mode": str(install_survival_mode or "unbuilt")},
        "gdn2_ownership": gdn2,
        "join_hydration": {"available": bool(join_available), "keyframe_relay": str(keyframe_relay or "")},
        "lease_schema": None if lease_schema is None else int(lease_schema),
    }


def join_hydration_available(env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """Can this process serve as / be relaunched as a pack-free joiner: the
    hydration module imports and a keyframe head relay endpoint is sealed."""
    env = os.environ if env is None else env
    try:
        from mesh.runtime import join_hydration  # noqa: F401
        from mesh.runtime.join_hydration import join_any_step_contract  # noqa: F401
    except Exception:  # noqa: BLE001 - reported as unavailable
        return False, ""
    endpoint = (str(env.get("MESH_JOIN_KEYFRAME_RELAY", "") or "").strip()
                or str(env.get("MESH_EVL_RELAY", "") or "").strip())
    return bool(endpoint), endpoint


def trainer_capabilities(*, env: Mapping[str, str] | None = None, promotion_site=None, trunk_wiring=None,
                         gdn2_resolution=None, canonical_lane_active: bool = False, coordinator=None) -> dict:
    """The trainer's one call at the readiness-receipt site."""
    env = os.environ if env is None else env
    role = "owner" if str(env.get("MESH_FLEET_CHECKPOINT", "0")) == "1" else "learner"
    gate = getattr(trunk_wiring, "survival", None) if trunk_wiring is not None else None
    mode = str(getattr(gate, "mode", "")) if gate is not None else "unbuilt"
    if gate is None and trunk_wiring is not None:
        # a wiring without a gate means MESH_TRUNK_INSTALL_SURVIVAL=off (nothing built)
        mode = "off" if str(env.get("MESH_TRUNK_INSTALL_SURVIVAL", "strict")).strip().lower() == "off" else "unbuilt"
    has_bank = None
    if coordinator is not None:
        try:
            has_bank = bool(list(coordinator.runtimes))
        except Exception:  # noqa: BLE001
            has_bank = False
    available, endpoint = join_hydration_available(env)
    return attest_capabilities(role=role, promotion_site=promotion_site, has_bank=has_bank, install_survival_mode=mode,
                               gdn2_resolution=gdn2_resolution, canonical_lane_active=canonical_lane_active,
                               join_available=available, keyframe_relay=endpoint,
                               lease_schema=declared_lease_schema(env))


# --------------------------------------------------------------------------- release requirement
def _check(capabilities: Mapping, requirement: str) -> bool:
    key, _, wanted = requirement.partition("=")
    section, _, field = key.partition(".")
    value = capabilities.get(section)
    if field:
        value = value.get(field) if isinstance(value, Mapping) else None
    if wanted:
        return str(value) == wanted
    return value is True


def require_capabilities(plan: Mapping, receipts_by_node: Mapping[int, Sequence[Mapping]]) -> dict:
    """Refuse (ValueError 'automatic failover launch refused: ...') unless every
    plan member attests what the plan demands and the eligible adopter pool
    (learners attesting adopter_eligible on EVERY rank + cold standby hosts) is
    at least ``plan['min_adopter_pool']``. Returns the ``adopter_pool`` block."""
    required = plan.get("required_capabilities")
    if not required:
        return {}
    problems: list[str] = []
    eligible: list[int] = []
    ineligible: dict[str, str] = {}
    profile = plan.get("failover_profile") or {}
    for node_str, member in plan["members"].items():
        node = int(node_str)
        rows = list(receipts_by_node.get(node, ()))
        role = member["role"]
        demanded = list(required.get("all", [])) + list(required.get(role, []))
        if member.get("standby"):
            demanded += list(required.get("standby", []))
        node_eligible = bool(rows)
        for row in rows:
            capabilities = row.get("capabilities")
            if not isinstance(capabilities, Mapping) or capabilities.get("schema") != CAPABILITIES_SCHEMA:
                problems.append(f"node {node} rank {row.get('rank')}: receipt carries no capabilities attestation")
                node_eligible = False
                continue
            if profile.get("sha256") and capabilities.get("profile_sha256") != profile["sha256"]:
                problems.append(f"node {node} rank {row.get('rank')}: attests profile {capabilities.get('profile_sha256')!r}, "
                                f"plan seals {profile['sha256']!r}")
            if capabilities.get("role") != role:
                problems.append(f"node {node} rank {row.get('rank')}: attests role {capabilities.get('role')!r}, plan role {role!r}")
            for requirement in demanded:
                if not _check(capabilities, requirement):
                    problems.append(f"node {node} rank {row.get('rank')} ({role}): {requirement} not attested")
            if role == "learner" and not _check(capabilities, "promotion_trigger.adopter_eligible"):
                node_eligible = False
        if role == "learner":
            if node_eligible:
                eligible.append(node)
            else:
                ineligible[str(node)] = "adopter_eligible not attested on every rank"
    cold = sorted(int(n) for n in (plan.get("standby") or {}))
    minimum = int(plan.get("min_adopter_pool", MIN_ADOPTER_POOL_DEFAULT))
    pool = {"eligible": sorted(eligible), "standby_cold": cold, "ineligible": ineligible,
            "size": len(eligible) + len(cold), "min": minimum}
    if pool["size"] < minimum:
        problems.append(f"eligible adopter pool {pool['size']} (learners {sorted(eligible)} + cold standby {cold}) "
                        f"< min_adopter_pool {minimum}; ineligible learners: {ineligible or 'none'}")
    if problems:
        raise ValueError("automatic failover launch refused: " + "; ".join(problems))
    return pool


# --------------------------------------------------------------------------- adopter readiness (F1, 2026-09-23)
# The trainer's expert-sync attestation (mesh/runtime/promotion_trigger.py
# TrainerPromotionSite.expert_sync_attestation), merged into every presence
# heartbeat row as ``expert_sync`` (start_line.register_presence_extra):
#   {"schema": "expert_sync:1", "step": S, "quarantined_total": n,
#    "quarantined_by_block": {block: n}, "keys_behind_head": {block: n} (the blocks
#    the trainer measured against the relay heads, usually the retired ones),
#    "evl_lag_s": float|None, "bookkeeping_errors_recent": n,
#    "last_reconcile_ok_step": S|None, "poll_steps": n, "step_s": float|None,
#    "adopter_eligible": bool (the live promotion site's eligibility; joiners carry
#    no readiness capabilities), "awaiting": {slot: writer_term} (intents naming it)}
# Slot 14 on 2026-09-23 (RCA part C): every learner tied on the (absent) ``step``
# key, the lowest node id won, and the three least-synced learners rotated as
# adopters. Eligibility and ranking now follow real readiness.
EXPERT_SYNC_SCHEMA = "expert_sync:1"
ADOPTER_LIMIT_DEFAULTS = {
    # non-fleet-wide quarantined keys (of the retired block when known, else in total)
    "max_quarantined_keys": 0,
    # EVL consumer lag (unknown = not gated)
    "max_evl_lag_s": 600.0,
    # completed_step behind the median of the fresh learner candidates
    "max_step_lag": 256,
}
_UNKNOWN = float(10 ** 12)


def _int_or_none(value):
    try:
        return None if value is None or isinstance(value, bool) else int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value):
    try:
        return None if value is None or isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return None


def node_expert_sync(rows: Sequence[Mapping]) -> dict | None:
    """One node's expert-sync view over its ranks' heartbeat rows: the WORST rank
    wins (max keys behind / quarantined / lag / errors, min last reconcile step).
    None when no rank publishes the attestation."""
    blocks = [r.get("expert_sync") for r in rows]
    blocks = [b for b in blocks if isinstance(b, Mapping) and b.get("schema") == EXPERT_SYNC_SCHEMA]
    if not blocks:
        return None
    out: dict = {"ranks": len(blocks), "quarantined_by_block": {}, "keys_behind_head": {}, "awaiting": {},
                 "quarantined_keys": {}}
    totals = [_int_or_none(b.get("quarantined_total")) for b in blocks]
    out["quarantined_total"] = max((t for t in totals if t is not None), default=None)
    # keys behind per block are KNOWN only when every attesting rank measured that block
    # (a rank that did not measure it may be the one far behind)
    measured = [set(str(k) for k in dict(b.get("keys_behind_head") or {})) for b in blocks]
    complete = set.intersection(*measured) if measured else set()
    out["keys_behind_partial"] = sorted(set.union(*measured) - complete) if measured else []
    for b in blocks:
        for field in ("quarantined_by_block", "keys_behind_head"):
            for block, count in dict(b.get(field) or {}).items():
                count = _int_or_none(count)
                if field == "keys_behind_head" and str(block) not in complete:
                    continue
                if count is not None:
                    out[field][str(block)] = max(count, int(out[field].get(str(block), 0)))
        for block, keys in dict(b.get("quarantined_keys") or {}).items():
            if isinstance(keys, (list, tuple)):
                out["quarantined_keys"].setdefault(str(block), set()).update(str(k) for k in keys)
        for slot, term in dict(b.get("awaiting") or {}).items():
            term = _int_or_none(term)
            if term is not None:
                out["awaiting"][str(slot)] = max(term, int(out["awaiting"].get(str(slot), -1)))
    lags = [_float_or_none(b.get("evl_lag_s")) for b in blocks]
    out["evl_lag_s"] = max((v for v in lags if v is not None), default=None)
    errors = [_int_or_none(b.get("bookkeeping_errors_recent")) for b in blocks]
    out["bookkeeping_errors_recent"] = max((v for v in errors if v is not None), default=None)
    reconciled = [_int_or_none(b.get("last_reconcile_ok_step")) for b in blocks]
    out["last_reconcile_ok_step"] = min((v for v in reconciled if v is not None), default=None)
    polls = [_int_or_none(b.get("poll_steps")) for b in blocks]
    out["poll_steps"] = max((v for v in polls if v is not None), default=None)
    step_s = [_float_or_none(b.get("step_s")) for b in blocks]
    out["step_s"] = max((v for v in step_s if v is not None), default=None)
    flags = [b.get("adopter_eligible") for b in blocks if "adopter_eligible" in b]
    out["adopter_eligible"] = (all(bool(f) for f in flags) if flags else None)
    # EVERY attesting rank must prove it (a rank without a verdict is unknown, never ok)
    capacity = [(b.get("capacity") or {}).get("ok") if isinstance(b.get("capacity"), Mapping) else None for b in blocks]
    out["capacity_ok"] = False if any(c is False for c in capacity) else (True if capacity and all(c is True for c in capacity) else None)
    reasons = [str((b.get("capacity") or {}).get("reason", "")) for b in blocks
               if isinstance(b.get("capacity"), Mapping) and (b.get("capacity") or {}).get("ok") is False]
    out["capacity_reason"] = reasons[0] if reasons else ""
    return out


def _rows_attest_adopter_eligible(rows: Sequence[Mapping], ranks: int, *, joiner: bool) -> bool:
    """Every present rank attests the live promotion site is adopter-eligible: the
    readiness capabilities (plan members) or, for a joiner (its join receipt carries
    no capabilities), the expert-sync attestation's flag."""
    if not rows or len(rows) < int(ranks):
        return False
    for row in rows:
        caps = row.get("capabilities")
        if isinstance(caps, Mapping) and caps.get("schema") == CAPABILITIES_SCHEMA:
            if not _check(caps, "promotion_trigger.adopter_eligible"):
                return False
            continue
        sync = row.get("expert_sync")
        if not (joiner and isinstance(sync, Mapping) and sync.get("adopter_eligible") is True):
            return False
    return True


def adopter_candidates(roster: Mapping[str, Mapping], rows: Sequence[Mapping], *, owners: Iterable[int],
                       fresh=None, slot: int | None = None, keys_behind: Mapping[int, int | None] | None = None,
                       limits: Mapping | None = None, require_capability: bool = True,
                       require_owner_capacity: bool = False) -> list[dict]:
    """Every warm learner candidate of ``roster`` (plan learners, flagged standby
    learners and ADMITTED joiners -- never an owner, never a cold host) with its
    readiness verdict, ranked best first by
    ``(every rank measured the slot, standby first, keys_behind_head, evl_lag_s, -completed_step, step_s, preference, node)``
    (preference: plan learner before joiner). Each item:
    {node, eligible, reason, standby, joiner, keys_behind_head, evl_lag_s,
     quarantined, completed_step, rank}. ``fresh(node)`` decides presence;
    ``keys_behind`` ({node: n}) is the coordinator's own per-slot measurement and wins
    over the trainer's heartbeat value; ``slot`` scopes quarantine/behind counts to
    the retired block. Unknown signals never gate (they rank last)."""
    limits = dict(ADOPTER_LIMIT_DEFAULTS, **dict(limits or {}))
    excluded = {int(n) for n in owners}
    base: list[dict] = []
    for node_str, member in roster.items():
        node = int(node_str)
        if member.get("role") != "learner" or member.get("cold") or node in excluded:
            continue
        joiner = bool(member.get("joiner"))
        item = {"node": node, "standby": bool(member.get("standby")), "joiner": joiner, "eligible": False, "reason": ""}
        if fresh is not None and not fresh(node):
            item["reason"] = "no fresh presence"
            base.append(item)
            continue
        mine = [r for r in rows if _int_or_none(r.get("node")) == node]
        if joiner and any(str(r.get("admission", "")) != "admitted" for r in mine):
            # I6: a joiner is never an owner before its quarantine verdict is admitted
            states = sorted({str(r.get("admission", "absent")) for r in mine})
            item["reason"] = "joiner not admitted: " + ",".join(states)
            base.append(item)
            continue
        if require_capability and not _rows_attest_adopter_eligible(mine, int(member.get("ranks", 0) or 0), joiner=joiner):
            item["reason"] = "adopter_eligible not attested on every present rank"
            base.append(item)
            continue
        steps = [_int_or_none(r.get("completed_step")) for r in mine]
        if not any(s is not None for s in steps):
            steps = [_int_or_none(r.get("step")) for r in mine]   # legacy fixtures only
        known = [s for s in steps if s is not None]
        item["completed_step"] = min(known) if known else None
        sync = node_expert_sync(mine) or {}
        item["sync"] = bool(sync)
        capacity_proven = sync.get("capacity_ok") is True and int(sync.get("ranks", 0)) >= int(member.get("ranks", 0) or 0)
        if sync.get("capacity_ok") is False or ((require_owner_capacity or joiner) and not capacity_proven):
            # I8: a box that cannot hold an owner checkpoint wave -- or, where a positive proof
            # is required (a sealed owner wave; always for a joiner), has none -- is never
            # named (not even as the "best degraded" fallback)
            item["reason"] = "capacity: " + (sync.get("capacity_reason") or
                                             ("owner wave does not fit" if sync.get("capacity_ok") is False
                                              else "no positive owner-capacity attestation"))
            base.append(item)
            continue
        # the WORST view wins: the coordinator's attested frontier (the leader's bank) and
        # every rank's own measurement against the relay heads
        # keys behind come ONLY from the box's own per-rank measurement against the relay
        # heads: the coordinator's leader-attested frontier (``keys_behind``) is telemetry,
        # never a ranking input (it cannot vouch for unmeasured followers)
        known = []
        item["attested_keys_behind"] = None if keys_behind is None else keys_behind.get(node)
        all_ranks = int(sync.get("ranks", 0)) >= int(member.get("ranks", 0) or 0)
        if slot is not None and str(int(slot)) in (sync.get("keys_behind_head") or {}) and all_ranks:
            known.append(int(sync["keys_behind_head"][str(int(slot))]))
        partial = slot is not None and (str(int(slot)) in (sync.get("keys_behind_head") or {}) and not all_ranks
                                        or str(int(slot)) in (sync.get("keys_behind_partial") or []))
        # SOME ranks measured the block but not all (or not every rank attests), or nobody
        # did: UNKNOWN -- ranked below every fully measured candidate
        item["keys_behind_head"] = None if partial or not known else max(known)
        # FULLY rank-measured (every rank of the box measured the block against the relay
        # heads) ranks ABOVE anything vouched for by the leader-only attested frontier or
        # unknown: a box whose followers were never measured is never named ahead of one
        # whose every rank was (b129 n18: rank 0 125 keys behind, ranks 2..7 189)
        item["rank_measured"] = bool(slot is not None and all_ranks and not partial
                                     and str(int(slot)) in (sync.get("keys_behind_head") or {}))
        if slot is not None and sync:
            item["quarantined"] = int((sync.get("quarantined_by_block") or {}).get(str(int(slot)), 0))
            identities = (sync.get("quarantined_keys") or {}).get(str(int(slot)))
            item["quarantined_ids"] = set(identities) if identities is not None else None
        else:
            item["quarantined"] = sync.get("quarantined_total")
            item["quarantined_ids"] = None
        item["evl_lag_s"] = sync.get("evl_lag_s")
        item["step_s"] = sync.get("step_s")
        item["bookkeeping_errors_recent"] = sync.get("bookkeeping_errors_recent")
        item["last_reconcile_ok_step"] = sync.get("last_reconcile_ok_step")
        item["eligible"] = True
        base.append(item)
    warm = [i for i in base if i["eligible"]]
    # Fleet-wide quarantines (a key EVERY candidate quarantined, e.g. a poisoned head) never
    # disqualify anyone: only the keys outside the intersection of the candidates' published
    # identities count. Equal COUNTS are never taken for shared keys -- a candidate without
    # identities counts every quarantined key.
    id_sets = [i["quarantined_ids"] for i in warm if i.get("quarantined_ids") is not None]
    shared = set.intersection(*id_sets) if id_sets and len(id_sets) == len(warm) else set()
    known_steps = sorted(int(i["completed_step"]) for i in warm if i.get("completed_step") is not None)
    median = known_steps[len(known_steps) // 2] if known_steps else None
    for item in warm:
        if item.get("quarantined_ids") is not None:
            excess = len(item["quarantined_ids"] - shared)
        else:
            excess = None if item.get("quarantined") is None else int(item["quarantined"])
        item["quarantined_excess"] = excess
        problems = []
        if excess is not None and excess > int(limits["max_quarantined_keys"]):
            problems.append(f"quarantined_keys={excess}>{int(limits['max_quarantined_keys'])}")
        lag = item.get("evl_lag_s")
        if lag is not None and float(lag) > float(limits["max_evl_lag_s"]):
            problems.append(f"evl_lag_s={float(lag):.0f}>{float(limits['max_evl_lag_s']):.0f}")
        if median is not None and item.get("completed_step") is not None \
                and median - int(item["completed_step"]) > int(limits["max_step_lag"]):
            problems.append(f"step_lag={median - int(item['completed_step'])}>{int(limits['max_step_lag'])}")
        if problems:
            item["eligible"] = False
            item["reason"] = "expert_sync: " + "; ".join(problems)
    for item in base:
        item.pop("quarantined_ids", None)
        behind = item.get("keys_behind_head")
        lag = item.get("evl_lag_s")
        step = item.get("completed_step")
        step_s = _float_or_none(item.get("step_s"))
        # every unknown signal ranks BELOW any known value (never as 0). The measured step
        # time follows -completed_step: an owner-death hold converges every box's step, so
        # the box's own pace is what tells a slow learner from a fast one (soak ready2)
        item["rank"] = [0 if item.get("rank_measured") else 1,
                        0 if item["standby"] else 1,
                        _UNKNOWN if behind is None else int(behind),
                        _UNKNOWN if lag is None else float(lag),
                        _UNKNOWN if step is None else -int(step),
                        _UNKNOWN if step_s is None or step_s <= 0 else round(step_s, 3),
                        1 if item["joiner"] else 0, item["node"]]
    base.sort(key=lambda i: (0 if i["eligible"] else 1, i["rank"]))
    return base


def live_adopter_pool(plan: Mapping, rows: Sequence[Mapping], *, owners: Iterable[int], errors: Mapping[str, str],
                      fresh=None, roster: Mapping[str, Mapping] | None = None, limits: Mapping | None = None) -> dict:
    """The coordinator's LIVE pool view from presence rows: learners not holding
    a block whose every rank heartbeats ``adopter_eligible`` (``fresh(node)``
    decides presence) AND whose expert-sync attestation passes the readiness gates
    (``adopter_candidates``), plus reachable cold standby hosts. ``roster``: the
    live roster (start_line.live_roster: plan members + admitted joiners); default
    the plan members. ``ranked`` lists the eligible learners best first when any
    learner publishes an expert-sync attestation."""
    if roster is None:
        roster = {str(n): m for n, m in plan["members"].items()}
    candidates = adopter_candidates(roster, rows, owners=owners, fresh=fresh, limits=limits)
    eligible = sorted(i["node"] for i in candidates if i["eligible"])
    ineligible = {str(i["node"]): i["reason"] for i in candidates if not i["eligible"]}
    cold = sorted(int(n) for n in (plan.get("standby") or {}) if str(n) not in errors)
    minimum = int(plan.get("min_adopter_pool", MIN_ADOPTER_POOL_DEFAULT))
    pool = {"eligible": eligible, "standby_cold": cold, "ineligible": ineligible,
            "size": len(eligible) + len(cold), "min": minimum, "exhausted": len(eligible) + len(cold) < minimum}
    if any(i.get("sync") for i in candidates):
        pool["ranked"] = [i["node"] for i in candidates if i["eligible"]]
    return pool
