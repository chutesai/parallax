"""Process-global ACTIVE owner assignment: the routing truth.

Track B5 integration (RELIABILITY_CAMPAIGN.md; review arch review P0-3).
The frozen record layer (owner_assignment.py) and resolvers
(owner_modulus.py) are pure; SOMETHING must hold "which assignment is
active in this trainer process right now" for the dozens of
ROUTING/OWNERSHIP call sites audited in owner_modulus.py's docstring —
federated_relora controller/coordinator, the HTTP and px transports, and
the backbone client all resolve owners from their own objects with no
shared parent. This registry is that single truth: installed by the
trainer (assignment refresh / promotion executor), read everywhere.

Identity era: nothing installed -> every helper reduces BYTE-IDENTICALLY
to the historical env-modulus arithmetic (the safety bar for landing this
wiring before the first promotion ever runs).

Thread-safety: installs are rare (activation boundaries) and take the
lock; reads are hot and lock-free (CPython attribute assignment is
atomic; readers see either the old or the new record, never a torn one).
Revision is monotonic — a late installer cannot roll routing back.
"""

from __future__ import annotations

import json
import os
import threading

from mesh.runtime.owner_assignment import (
    AssignmentError,
    BlockAssignment,
    OwnerAssignment,
    validate_assignment,
)
from mesh.runtime.owner_modulus import (
    expert_owner,
    expert_owner_slot,
    is_owner_rank,
    owner_modulus,
    resolve_physical_holder,
)

_LOCK = threading.Lock()
_ACTIVE: OwnerAssignment | BlockAssignment | None = None

# Physical node id -> first composer id of its block, as a JSON object
# (e.g. '{"18": 152}'). The wrapper generator tiles composer blocks by
# ROSTER POSITION, not node id (B14), so any fleet whose roster has gaps
# or reordered positions must export the mapping for promotion/adoption
# and assignment validation to name the right composers.
LAYOUT_ENV_NAME = "MESH_OWNER_NODE_COMPOSER_MAP"


def node_composer_layout_from_env() -> dict[int, int] | None:
    """The roster's node -> first-composer map from the env, or None.

    Fails LOUD on a malformed value: silently ignoring a typo'd map
    would reintroduce exactly the B14 mis-tiling this exists to fix.
    """
    raw = os.environ.get(LAYOUT_ENV_NAME, "").strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("must be a JSON object of node -> composer")
        return {int(k): int(v) for k, v in payload.items()}
    except (ValueError, TypeError) as exc:
        raise AssignmentError(
            f"{LAYOUT_ENV_NAME} is not a node->first-composer JSON "
            f"object: {exc}"
        ) from exc


def install_active_assignment(record: OwnerAssignment | BlockAssignment) -> None:
    """Make ``record`` the process-wide routing truth.

    Validates structurally and enforces monotonic revision: promotion
    activations only ever move the map forward, so a delayed installer
    (an old refresh thread) must never regress routing under a newer map.
    Idempotent re-install of the same digest is a no-op.
    """
    global _ACTIVE
    if record is None:  # explicit None is clear_active_assignment's job
        raise AssignmentError("install_active_assignment requires a record")
    if isinstance(record, BlockAssignment):
        from mesh.wire.status import DynError, DynStatus

        with _LOCK:
            current = _ACTIVE
            if current is not None:
                if not isinstance(current, BlockAssignment):
                    raise DynError(DynStatus.REFUSED_BINDING, "cannot mix legacy and block routing")
                if record.digest() == current.digest():
                    return
                record.validate_successor(current)
            _ACTIVE = record
        return
    # B14: a roster-position-tiled record (node 18 -> composers 152-159)
    # only block-aligns under the roster's node->composer map; without
    # the env mapping the structural check fails CLOSED here rather than
    # installing routing that names another node's composers.
    validate_assignment(
        record, node_layout=node_composer_layout_from_env()
    )
    with _LOCK:
        current = _ACTIVE
        if current is not None:
            if isinstance(current, BlockAssignment):
                from mesh.wire.status import DynError, DynStatus
                raise DynError(DynStatus.REFUSED_BINDING, "cannot downgrade block routing to legacy")
            if record.digest() == current.digest():
                return
            if record.revision <= current.revision:
                raise AssignmentError(
                    f"active assignment revision would regress: "
                    f"{current.revision} -> {record.revision}"
                )
            if (record.run_id, record.generation) != (
                current.run_id,
                current.generation,
            ):
                raise AssignmentError(
                    "active assignment run/generation changed without a "
                    "process restart"
                )
        _ACTIVE = record


def active_assignment() -> OwnerAssignment | BlockAssignment | None:
    return _ACTIVE


def clear_active_assignment() -> None:
    """Test hook (and generation teardown). Never used mid-run."""
    global _ACTIVE
    with _LOCK:
        _ACTIVE = None


# ---- trusted owner hosts (expert lane hook) --------------------------------
# When the sealed expert profile selects trusted owner hosts, expert ``e`` of
# every layer is written by owner slot ``e % slots`` and by nobody else; the
# real learner entry (legacy_expert_binding.attach_legacy_expert_adapter)
# installs the sealed slot count here.  0 = not selected: nothing changes.
_OWNER_HOST_SLOTS = 0


def install_owner_host_slots(slots: int) -> None:
    global _OWNER_HOST_SLOTS
    _OWNER_HOST_SLOTS = max(0, int(slots))


def owner_host_slots() -> int:
    return _OWNER_HOST_SLOTS


# ---- hot-path resolvers (identity era == historical arithmetic) ----------


def physical_owner(expert_id: int, world_size: int, *, layer_index: int | None = None) -> int:
    """Physical composer that OWNS ``expert_id`` right now.

    Identity era: exactly ``expert_owner(expert_id, world_size)``. With an
    active assignment: the holder of the expert's logical slot (which is
    computed from the RECORD's modulus — env-free, so routing can never
    split-brain against the digested map).
    """
    if _OWNER_HOST_SLOTS:
        return int(expert_id) % _OWNER_HOST_SLOTS
    record = _ACTIVE
    if isinstance(record, BlockAssignment):
        return record.physical_owner(expert_id, layer_index=layer_index)
    if record is None:
        return expert_owner(expert_id, world_size)
    return resolve_physical_holder(
        expert_owner_slot(expert_id, record.owner_modulus), record
    )


def publishing_owner(expert_id: int, world_size: int, *, layer_index: int | None = None) -> int:
    """Membership/scheduling query: -1 when a block has no ACTIVE publisher.

    Routing uses physical_owner and fails closed. Passive owner-lane scans
    must be able to skip an orphan/frozen block without holding other blocks
    or withdrawing the trainer (A2-03/10, C-RC2-26/27).
    """
    if _OWNER_HOST_SLOTS:
        return int(expert_id) % _OWNER_HOST_SLOTS
    record = _ACTIVE
    if isinstance(record, BlockAssignment):
        block = record.geometry.block_of(expert_id, layer_index)
        if record.own(block)["state"] != "ACTIVE":
            return -1
        return record.physical_owner(expert_id, layer_index=layer_index)
    return physical_owner(expert_id, world_size, layer_index=layer_index)


def expert_block(expert_id: int, record=None, *, layer_index: int | None = None) -> int:
    """Checkpoint-slot (owner block) index of an expert's logical owner slot
    under ``record`` (default: the installed record; identity geometry needs
    a record, so None without one)."""
    record = _ACTIVE if record is None else record
    if record is None:
        return -1
    if isinstance(record, BlockAssignment):
        return record.geometry.block_of(expert_id, layer_index)
    return int(expert_owner_slot(int(expert_id), int(record.owner_modulus))) // int(record.node_span)


def orphan_blocks(record=None, *, pending=None, silent_blocks=()) -> dict[int, str]:
    """Owner blocks whose experts have NO publishing owner, with the reason:
    ``retired`` (active record, no adopter yet), ``fenced`` (a PENDING
    retirement the coordinator has proposed: the owner is dead or fenced
    while ownership is still formally active), ``silent`` (caller-detected:
    no publication installed for any key of the block for longer than the
    silence bound -- covers a dead owner under a paused coordinator, a
    failed failover, a stalled owner). Empty without an installed record."""
    record = _ACTIVE if record is None else record
    if record is None:
        return {}
    if isinstance(record, BlockAssignment):
        return {b: record.own(b)["state"].lower() for b in record.geometry.blocks
                if record.own(b)["state"] != "ACTIVE"}
    blocks: dict[int, str] = {}
    for block in sorted(int(b) for b in getattr(record, "retired_slot_set", frozenset())):
        blocks[block] = "retired"
    if pending is not None:
        active_retired = set(int(b) for b in getattr(record, "retired_slot_set", frozenset()))
        for block in sorted(int(b) for b in getattr(pending, "retired_slot_set", frozenset())):
            if block not in active_retired:
                blocks.setdefault(block, "fenced")
    for block in sorted(int(b) for b in silent_blocks):
        blocks.setdefault(block, "silent")
    return blocks


def orphaned_expert_ids(n_experts: int, *, pending=None, silent_blocks=(), layer_index=None) -> frozenset[int]:
    """Experts whose logical owner block has no publishing owner (see
    ``orphan_blocks``; USER 2026-09-12: after an owner death nobody folds,
    publishes or restarts those experts, so every box would keep training
    its local head in isolation, unbounded). Empty without an installed
    record or without orphan blocks."""
    record = _ACTIVE
    if record is None:
        return frozenset()
    blocks = orphan_blocks(record, pending=pending, silent_blocks=silent_blocks)
    if not blocks:
        return frozenset()
    return frozenset(
        expert_id for expert_id in range(int(n_experts))
        if expert_block(expert_id, record, layer_index=layer_index) in blocks
    )


def orphaned_keys(*, pending=None, silent_blocks=()):
    """Layer-qualified orphan set for sealed block geometry (A2-03).

    Legacy expert-only geometry uses orphaned_expert_ids instead.
    """
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.wire.status import DynError, DynStatus

    record = _ACTIVE
    if record is None:
        return frozenset()
    if not isinstance(record, BlockAssignment):
        raise DynError(DynStatus.REFUSED_BINDING, "orphaned_keys requires sealed block geometry")
    blocks = orphan_blocks(record, pending=pending, silent_blocks=silent_blocks)
    return frozenset(ExpertStateKey(layer, expert) for block, layer, expert in record.geometry.slots
                     if block in blocks)


def is_owner_composer(composer_id: int, world_size: int) -> bool:
    """Whether ``composer_id`` physically holds any expert shard now."""
    record = _ACTIVE
    if isinstance(record, BlockAssignment):
        return record.is_holder(composer_id)
    return is_owner_rank(composer_id, world_size, assignment=record)


def owner_node_ids() -> frozenset[int] | None:
    """Physical node ids hosting owner composers, or None in identity era.

    None tells callers (fold quorum, step-skew governor) to keep their
    historical numeric-prefix arithmetic; a set replaces the
    ``node < owner_nodes`` test with membership — the promoted holder's
    node counts toward quorum, the dead node stops being expected.
    """
    record = _ACTIVE
    if record is None:
        return None
    if isinstance(record, BlockAssignment):
        # This legacy API names numeric node ids, not participant identities.
        # Never infer a node from monotonic composer ids in dynamic mode.
        from mesh.wire.status import DynError, DynStatus
        raise DynError(DynStatus.REFUSED_BINDING, "dynamic quorum requires participant identities")
    # B11: a RETIRED slot's node is dead — fold quorum and the step-skew
    # governor must stop expecting it the moment the retire activates
    # (the relay side drops its composers via _retire_outgoing_holders).
    return frozenset(
        node
        for slot, node in record.checkpoint_slot_to_node
        if slot not in record.retired_slot_set
    )


def writer_term_for_expert(expert_id: int, world_size: int, *, layer_index: int | None = None) -> int:
    """Current writer term of the expert's logical slot (0 pre-promotion).

    Trusted owner hosts: the expert's writer is an owner slot, and no block of the
    ownership-epoch record.  A slot's term is assigned by the validators in the signed owner
    host map and is carried, signed, in the holder's statement of every version; the learner
    checks it there (``backbone/client.py``, ``_expert_state_author_refusal``: the signer must
    be the map's holder of the slot at the statement's term, and never a term below one already
    verified for the expert).  The kit manifest of a slot's version carries term 0, so the kit
    term of such an expert is 0, as in a run without an assignment record.  Without this the
    learner compared a slot's version with the term of a block of the epoch record that the
    slot does not hold and nobody writes (FROZEN, term 1), and dropped every version."""
    if _OWNER_HOST_SLOTS:
        return 0
    record = _ACTIVE
    if record is None:
        return 0
    if isinstance(record, BlockAssignment):
        return record.own(record.geometry.block_of(expert_id, layer_index))["term"]
    return record.term_of(
        expert_owner_slot(expert_id, record.owner_modulus)
    )


def assignment_revision() -> int:
    record = _ACTIVE
    return 0 if record is None else int(record.revision)


def expected_owner_modulus(world_size: int) -> int:
    """The modulus routing actually uses (record's when installed)."""
    record = _ACTIVE
    if record is None:
        return owner_modulus(world_size)
    if isinstance(record, BlockAssignment):
        from mesh.wire.status import DynError, DynStatus
        raise DynError(DynStatus.REFUSED_BINDING, "block routing has no owner modulus")
    return int(record.owner_modulus)


def select_promotion_keyframe_keys(keys, *, composer_id: int, world_size: int):
    """Keys ``composer_id`` must re-root with promotion repair keyframes.

    THE owner-promote selection path (Review final review B10): resolves
    PHYSICAL holders through the installed active assignment; identity
    era reduces to the historical logical-modulus arithmetic. Callers
    MUST install the boot assignment BEFORE selecting — an adopter's
    composer ids sit at/above the logical modulus, so under the identity
    fallback it matches nothing and queues ZERO repair keyframes, leaving
    every adopted slot permanently fenced.

    ``keys``: iterable of ExpertStateKey-shaped objects (``.expert_id``).
    Order is preserved.
    """
    cid = int(composer_id)
    world = int(world_size)
    return [
        key
        for key in keys
        if physical_owner(int(key.expert_id), world, layer_index=getattr(key, "layer_index", None)) == cid
    ]
