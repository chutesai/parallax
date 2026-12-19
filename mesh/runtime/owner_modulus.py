"""Owner modulus: decouple expert ownership from the roster size.

Historically ``owner(expert) = expert_id % world_size`` with world_size ==
the logical composer roster, so every valid composer id owned experts and
the roster could not grow without resharding every owner's masters.

``MESH_FEDERATED_RELORA_OWNER_MODULUS`` (default: world_size — bit-identical
to the historical behavior) fixes the ownership map independently of the
roster: composer ids in ``[0, modulus)`` are owners exactly as before; ids in
``[modulus, world_size)`` are LEARNERS — full training peers that own no
master shard, sync the trunk, and emit rank-16 evidence (the px/shards.py
Role.LEARNER concept). See GLOBAL_FLEET_PLAN.md.

The modulus is launch-static (env), like the roster itself: changing it
remaps every expert and is only legal at a fresh generation.

Track B5 split (RELIABILITY_CAMPAIGN.md / review arch review section 2)
----------------------------------------------------------------------
``expert_id % modulus`` is the LOGICAL owner slot and stays stable for the
generation. WHICH physical composer holds a slot is a separate, mutable
fact: an owner promotion remaps one node-aligned block of logical slots
onto a learner node's composers (mesh/runtime/owner_assignment.py). Two
resolvers therefore exist:

- ``expert_owner_slot(expert_id, modulus)``: the logical slot. Phase
  walks, lane partitions, quorum counts, checkpoint slots.
- ``resolve_physical_holder(slot, assignment)``: the physical composer
  currently holding the slot. Evidence/state routing, "do I own this"
  gates, publisher-identity validation. With ``assignment=None`` this is
  the identity map -- every existing caller is unchanged until the
  promotion integration threads an assignment through.

``expert_owner(expert_id, world_size)`` keeps its historical meaning: the
LOGICAL slot under the env modulus (identical to the physical holder
until the first promotion commits).

CALLER AUDIT (2026-08-29, gates the B5 integration; line numbers at audit
time). Classification: ROUTING/OWNERSHIP = must resolve the PHYSICAL
holder through the active assignment once promotion lands; SCHEDULING =
phase/lane/modulo arithmetic that must STAY logical; IDENTITY = records
or compares the modulus constant itself (logical, no holder involved).

mesh/runtime/federated_relora_http.py
  :285  _receive_evidence owner gate ............... ROUTING/OWNERSHIP
  :303  _receive_state publisher-identity gate ...... ROUTING/OWNERSHIP
        (post-B5 also validates the slot's writer term)
  :415  send_evidence destination pick .............. ROUTING/OWNERSHIP
  :445  send_evidence_batch owner grouping .......... ROUTING/OWNERSHIP
  :482  send_state owner-only publication gate ...... ROUTING/OWNERSHIP
mesh/runtime/federated_relora_px.py
  :392  send_evidence_batch owner grouping .......... ROUTING/OWNERSHIP
  :468  send_state owner-only publication gate ...... ROUTING/OWNERSHIP
  :642  repair keyframe request target .............. ROUTING/OWNERSHIP
mesh/runtime/backbone/client.py
  :1507 send_evidence_batch owner destination +
        owner==self local-fold shortcut ............. ROUTING/OWNERSHIP
  :1958 epoch-NACK origin inference (state's
        publisher is its owner) ..................... ROUTING/OWNERSHIP
mesh/model/federated_relora.py
  :763  owner_expert_ids (owner-full CV: what do I
        own) ........................................ ROUTING/OWNERSHIP
  :5830 stage_owner_full_target owner guard ......... ROUTING/OWNERSHIP
  :5876 _owner(fold item) resolution ................ ROUTING/OWNERSHIP
  :9160 seed-digest owner_modulus field ............. IDENTITY
  :10240 checkpoint schema owner_modulus field ...... IDENTITY
  :10342 load-gate modulus comparison ............... IDENTITY
mesh/model/federated_relora_async.py
  :761  _prereduce offload for non-owned keys ....... ROUTING/OWNERSHIP
mesh/model/federated_relora_controller.py
  :511  owner_phase_id (step % modulus) ............. SCHEDULING
  :517  expert_in_owner_phase ....................... SCHEDULING
  :1482,:1631,:1675,:1765 owned-age telemetry/pump
        ("which experts are mine to fold") .......... ROUTING/OWNERSHIP
  :2056 lane_cap = global_cap // modulus ............ SCHEDULING
  :2060,:2084 pending-lane partition key ............ SCHEDULING
        (logical slot as a fairness lane; 1:1 under block
        promotion so semantics are preserved)
  :2071 owner-phase capture filter .................. SCHEDULING
        (MUST stay logical: phase id cycles over the modulus)
  :2161,:2175 owned-due promotion + capture xray .... ROUTING/OWNERSHIP
  :2187 capture batch grouping by owner ............. SCHEDULING
        (rendezvous grouping/rotation; transport resolves the
        physical holder at send time)
  :2192 capture rotation order (% modulus) .......... SCHEDULING
  :2311 evidence cohort: owner==me short-circuit .... ROUTING/OWNERSHIP
        (hash ranking of NON-owners stays logical)
  :2805 _maybe_drop_delta non-owned check ........... ROUTING/OWNERSHIP
  :3024 _local_floor_owner (is the owner on this
        box: owner // span co-residency) ............ ROUTING/OWNERSHIP
  :3137 _maybe_spool_for_prereduce owner==me ........ ROUTING/OWNERSHIP
  :3237 _prereduce_expected (exclude the owner
        composer from the leader's wait set) ........ ROUTING/OWNERSHIP
  :4036 _fold_ready_owner_evidence owner gate ....... ROUTING/OWNERSHIP
  :4283 owner_node_count for fold quorum ............ SCHEDULING
        (count of logical owner nodes; NOTE the coverage fn
        derives have_nodes from composer_id // span < owner_nodes,
        which is a PHYSICAL test -- integration must feed it the
        holder set, not the numeric prefix)
  :4986 _escalate_state_failure owner gate .......... ROUTING/OWNERSHIP
  :5979 resume-keyframe owned-key selection ......... ROUTING/OWNERSHIP
scripts/experiment_local_parallax_c_sweep.py
  :20874-79 owned-expert set at model build ......... ROUTING/OWNERSHIP
  :21448 owned_lids for offload buffers ............. ROUTING/OWNERSHIP
  :21926 mixed-exact ring distance anchored at
        owner ....................................... SCHEDULING
  :22568 legacy _owner_promote keyframe queueing .... ROUTING/OWNERSHIP
        (whole path replaced by mesh/runtime/promotion.py)
  :30455,:30560 resume-manifest modulus field/check . IDENTITY
  :34785 owner_node_count for step-skew governor .... SCHEDULING
        (same physical-prefix caveat as controller:4283)
  :37350-78 presave barrier expect=modulus and
        is_learner = composer_id >= modulus ......... ROUTING/OWNERSHIP
        (B6: the checkpoint cohort follows the CURRENT
        assignment -- must become holder-membership, not a
        numeric prefix test)
ops/20260827/gen_global_wrappers.py
  :1077 ROSTER.txt owner_modulus stamp .............. IDENTITY
mesh/model/parallax_ownership_audit.py
  :89,:90,:147,:148 loop variable named expert_owner
        (shadows nothing; not a caller) ............. n/a
"""

from __future__ import annotations

import os
from functools import lru_cache

ENV_NAME = "MESH_FEDERATED_RELORA_OWNER_MODULUS"


@lru_cache(maxsize=16)
def owner_modulus(world_size: int) -> int:
    """The ownership modulus for a roster of ``world_size`` composers."""
    world = max(1, int(world_size))
    raw = os.environ.get(ENV_NAME, "").strip()
    if not raw:
        return world
    value = int(raw)
    if not 1 <= value <= world:
        raise ValueError(
            f"{ENV_NAME}={value} must be in [1, world_size={world}]"
        )
    return value


def expert_owner(expert_id: int, world_size: int) -> int:
    """Owning composer id for ``expert_id`` under the active modulus.

    Historically both the logical slot AND the physical holder; post-B5
    it remains the LOGICAL slot (identical to the physical holder until a
    promotion commits). ROUTING/OWNERSHIP callers (see the module audit)
    additionally resolve ``resolve_physical_holder`` once the promotion
    integration threads the active assignment through.
    """
    return int(expert_id) % owner_modulus(world_size)


def expert_owner_slot(expert_id: int, modulus: int) -> int:
    """LOGICAL owner slot for ``expert_id`` under an explicit modulus.

    Env-free by design: assignment records carry their modulus as
    immutable launch identity (owner_assignment.py), and phase/lane math
    derived from a record must never diverge from it via the env.
    """
    return int(expert_id) % max(1, int(modulus))


def resolve_physical_holder(slot: int, assignment=None) -> int:
    """Physical composer currently holding logical ``slot``.

    ``assignment`` is an owner_assignment.OwnerAssignment (duck-typed via
    ``holder_of`` to keep this module import-free) or None. None means no
    override exists -- the launch-static identity map -- so every caller
    that has not yet been promoted-integration-aware behaves bit-
    identically. With an assignment present an unknown slot FAILS CLOSED
    (holder_of raises): resolving an out-of-range slot to itself would
    misroute authoritative state.
    """
    if assignment is None:
        return int(slot)
    return int(assignment.holder_of(int(slot)))


def is_owner_rank(composer_id: int, world_size: int, assignment=None) -> bool:
    """True when ``composer_id`` physically holds any expert shard.

    Without an assignment: the historical prefix test (id < modulus).
    With one: holder-membership (arch review: a promoted learner's
    composers 80..87 ARE owners; the numeric prefix test would deny them
    and keep counting the dead node).
    """
    if assignment is not None:
        return bool(assignment.is_holder(int(composer_id)))
    return 0 <= int(composer_id) < owner_modulus(world_size)


def owner_node_count(world_size: int, node_span: int) -> int:
    """Number of NODES hosting owner ranks (modulus / span, ceiling)."""
    span = max(1, int(node_span))
    return (owner_modulus(world_size) + span - 1) // span


def reset_cache() -> None:
    """Test hook: re-read the env on the next call."""
    owner_modulus.cache_clear()
