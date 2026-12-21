"""Views of an owner assignment: the slots a node holds, and the trunk home's roster and
throughput classes under an active assignment."""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping

from mesh.runtime.owner_assignment import OwnerAssignment


def node_holds(record: OwnerAssignment, node_id: int) -> tuple[int, ...]:
    """Checkpoint slots ``node_id`` holds under ``record`` (retired excluded)."""
    return tuple(
        sorted(
            int(slot)
            for slot, node in record.checkpoint_slot_to_node
            if int(node) == int(node_id) and int(slot) not in record.retired_slot_set
        )
    )


def roster_with_assignment(roster: Mapping[int, Any], active: OwnerAssignment, *, learner_weight: float = 0.0):
    """The trunk syncer roster under an ACTIVE owner assignment.

    Owners are exactly the nodes that hold a non-retired checkpoint slot
    (any roster member: a plan learner, a spare id -- I10 holder-following);
    a former owner that no longer holds a block becomes a learner at
    ``learner_weight``; every other non-holder KEEPS its own weight (a plan
    learner's mass is never cleared by an assignment change: a roster with a
    zero-weight spare entry used to drag ``learner_weight`` -- the caller's min
    over non-owners -- down to 0 for every learner). Incarnations and
    throughput are untouched. Returns a NEW dict (Member objects rebuilt with
    the same type) — the caller hands it to TrunkSyncer.update_roster, which
    takes effect for offers admitted after the call (the next window boundary)."""
    holders = {
        int(node)
        for slot, node in active.checkpoint_slot_to_node
        if int(slot) not in active.retired_slot_set
    }
    out = {}
    for node, member in dict(roster).items():
        node = int(node)
        is_owner = node in holders
        if is_owner:
            weight = 1.0
        elif bool(getattr(member, "owner", False)):
            weight = float(learner_weight)
        else:
            weight = float(member.weight)
        out[node] = type(member)(
            incarnation=int(member.incarnation), weight=weight, owner=bool(is_owner)
        )
    return out


def throughput_with_assignment(throughput: Mapping[int, Any], active: OwnerAssignment, *, spares=(),
                               admitted=()) -> dict:
    """I10 companion of ``roster_with_assignment`` for the trunk homes: every HOLDER of a
    live block counts toward mass (``ThroughputClass.active_for_mass=True``) -- a promoted
    spare-id joiner included -- while a SPARE that no longer holds a block keeps mass only
    while it is still an admitted joiner (``admitted``); plan learners' flags are never
    cleared. Returns a NEW dict (dataclasses.replace), untouched entries shared."""
    holders = {int(node) for slot, node in active.checkpoint_slot_to_node if int(slot) not in active.retired_slot_set}
    spares = {int(n) for n in spares}
    admitted = {int(n) for n in admitted}
    out = {}
    for node, klass in dict(throughput).items():
        node = int(node)
        wanted = klass.active_for_mass
        if node in holders:
            wanted = True
        elif node in spares:
            wanted = node in admitted
        out[node] = klass if wanted == klass.active_for_mass else dataclasses.replace(klass, active_for_mass=bool(wanted))
    return out
