"""Immutable owner-assignment records: logical slots -> physical holders.

Track B5 (RELIABILITY_CAMPAIGN.md) / review arch review section 2. Expert
ownership carries TWO identities that launch has always conflated:

- the LOGICAL owner slot ``expert_id % owner_modulus`` -- stable for the
  life of a generation. Every phase walk, lane partition, quorum count and
  checkpoint slot is keyed by it and MUST stay keyed by it.
- the PHYSICAL holder -- which live composer currently holds the slot's
  masters. At launch this is the identity map; an owner promotion remaps
  ONE node-aligned block of logical slots onto a learner node's composers
  (e.g. logical slots 72..79 -> physical composers 80..87 on node 10,
  logical checkpoint slot 9 -> physical node 10).

This module is the pure record + validation + CAS-intent layer. It does
NO I/O and reads NO environment: storage/transport belong to the backbone
(``AssignmentStore`` protocol below), and trainers consume records through
``mesh.runtime.owner_modulus.resolve_physical_holder`` and
``mesh.runtime.promotion.PromotionMachine``.

Invariants enforced by ``validate_assignment`` (each is load-bearing --
see review_arch_review.md section 2):

- INJECTIVE. Two logical slots must never resolve to one physical
  composer, and two checkpoint slots must never resolve to one physical
  node: a collision silently merges two masters' write streams.
- BLOCK-ALIGNED. A logical node block maps onto exactly ONE physical node
  block with the lane (mod node_span) preserved. Node-local prereduce,
  local-floor and collective paths all assume composer ``c`` lives on
  node ``c // span``; a lane-scrambling map would break co-residency
  tests silently, so it is refused structurally.
- MONOTONIC REVISION + PRIOR-DIGEST CHAIN. Revision r+1 must name the
  canonical digest of revision r. CAS-creating against the prior digest
  makes two concurrent promotions collide (one loses) instead of forking
  the ownership map -- the "two same-term holders" hazard from the
  round-2 B5+ amendment.
- PER-SLOT WRITER TERMS. The zombie-owner fencing token. Any slot whose
  holder changes MUST advance its term (a resurrected old holder still
  publishes under the old term and is refused at relays AND trainers);
  a term never decreases; and UNAFFECTED slots may keep their terms --
  remapping one block must not invalidate the other nine. The term, not
  a fake scale increment, is what fences resurrection.

The PENDING -> ACTIVE life cycle is explicit: an assignment is CAS-created
PENDING (promotion keyframes may be escrowed under its terms but nothing
activates), and flips ACTIVE only at its model-safe ``activation_step``.
Exactly ONE durable first-wins CAS authority decides PENDING creation
(``decide_cas``); independent relay CASes are forbidden because they can
elect two same-term holders (round-2 B5+).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import Iterable, Mapping, Protocol

from mesh.control.schema import (
    ARRAY, TSTR, UINT, F, LINEAGE_BINDING, Schema, binding_of,
)
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus

logger = logging.getLogger(__name__)

# B3.4 fixes Stage 1 N; runtime consumers use the sealed geometry value.
STAGE1_RANK_COUNT = 8


# B3.6. OwnRow is a quorum value, not an AssignmentStore record. These
# readers deliberately have no ownership writer; A owns the A2 transactions.
def _own_validate(row):
    # Stage 1 has no standby generation (B3.6); accepting a replica here
    # would create an undeclared second placement authority.
    if row["replicas"]:
        raise DynError(DynStatus.RECORD_REJECTED, "Stage 1 replicas must be empty")
    if row["state"] == "FROZEN":
        if "reason" not in row:
            raise DynError(DynStatus.RECORD_REJECTED, "FROZEN requires reason")
    elif "reason" in row:
        raise DynError(DynStatus.RECORD_REJECTED, "reason on non-FROZEN OwnRow")


OWN_ROW = Schema("own-row", (
    F("v", UINT), F("block", UINT), F("holder_pid", TSTR), F("holder_inc", UINT),
    F("term", UINT), F("state", TSTR, choices=(
        "ACTIVE", "HANDOFF", "SEALED", "ORPHANED", "ADOPTING", "FROZEN")),
    F("replicas", ARRAY, max_len=0), F("xfer_attempt", "hex32", required=False),
    F("reason", TSTR, required=False,
      choices=("no-capacity", "durability-gap", "verify-mismatch")),
    F("retained_manifest_cid", "cid", required=False),
), validator=_own_validate)


def _uint(value, what):
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise DynError(DynStatus.RECORD_REJECTED, f"{what} must be uint")
    return value


@dataclass(frozen=True)
class BlockGeometry:
    """Sealed, explicit (block, layer, expert) geometry; never a holder hash.

    [DECISION] Local slicing walks the sealed geometry and assigns ordinal
    % N, then filters by the complete held block list. Per-block digests thus
    remain independent of the destination's other blocks (B3.6.1).
    Review ratified this profile in I r1. Exact per-block balance requires
    each block slot count divisible by N; otherwise rank skew is at most one.
    L3 must state that geometry choice in its seal.
    """

    slots: tuple[tuple[int, int, int], ...]
    rank_count: int
    record_version: int = 1

    def __post_init__(self):
        if (type(self.record_version) is not int or self.record_version not in (1, 2)
                or type(self.rank_count) is not int
                or self.rank_count != {1: STAGE1_RANK_COUNT, 2: 1}[self.record_version]):
            raise DynError(DynStatus.RECORD_REJECTED, "geometry version/rank seal differs")
        slots = tuple(sorted(tuple(entry) for entry in self.slots))
        for entry in slots:
            if len(entry) != 3:
                raise DynError(DynStatus.RECORD_REJECTED, "geometry entry needs block/layer/expert")
            for value in entry:
                _uint(value, "geometry index")
        blocks = sorted({b for b, _, _ in slots})
        if not blocks or blocks != list(range(len(blocks))):
            raise DynError(DynStatus.RECORD_REJECTED, "geometry needs contiguous nonempty blocks")
        if len({(l, e) for _, l, e in slots}) != len(slots):
            raise DynError(DynStatus.RECORD_REJECTED, "slot belongs to more than one block")
        object.__setattr__(self, "slots", slots)

    @classmethod
    def create(cls, blocks, *, rank_count, record_version=1):
        if any(not entries for entries in blocks.values()):
            raise DynError(DynStatus.RECORD_REJECTED, "empty geometry block")
        return cls(tuple((b, l, e) for b, entries in blocks.items() for l, e in entries), rank_count, record_version)

    @classmethod
    def from_plan(cls, plan):
        """Full replica geometry from an already authenticated signed genesis plan."""
        from mesh.control.genesis import GenesisPlan
        from mesh.control.schema import RUN_OBJECTS
        from mesh.wire import envelope
        if type(plan) is not GenesisPlan:
            raise DynError(DynStatus.REFUSED_POLICY, "authenticated genesis plan required")
        run = RUN_OBJECTS.validate(plan.run_object)
        verified = envelope.verify("run-object", plan.run_object_env, plan.control_service_pubkey)
        if verified.body_bytes != RUN_OBJECTS.encode(run):
            raise DynError(DynStatus.REFUSED_BINDING, "geometry plan changed after verification")
        g = run["geometry"]
        if g['B'] > g['slots']:
            raise DynError(DynStatus.REFUSED_BINDING, 'geometry has unoccupied signed blocks')
        slots = tuple((ordinal % g["B"], layer, expert)
                      for ordinal, (layer, expert) in enumerate(
                          (l, e) for l in range(g["layers"]) for e in range(g["experts"])))
        if len(slots) != g["slots"] or len({b for b, _, _ in slots}) != g['B']:
            raise DynError(DynStatus.REFUSED_BINDING, "geometry slot coverage differs")
        return cls(slots, run["rank_count"], run["v"])

    @cached_property
    def blocks(self):
        return tuple(sorted({b for b, _, _ in self.slots}))

    @cached_property
    def _block_by_slot(self):
        return MappingProxyType({(l, e): b for b, l, e in self.slots})

    @cached_property
    def _blocks_by_expert(self):
        result = {}
        for b, _, e in self.slots:
            result.setdefault(e, set()).add(b)
        return MappingProxyType({e: frozenset(bs) for e, bs in result.items()})

    def block_of(self, expert_id, layer_index=None):
        if layer_index is not None:
            try:
                return self._block_by_slot[(layer_index, expert_id)]
            except KeyError:
                raise DynError(DynStatus.REFUSED_BINDING, "unknown geometry slot") from None
        matches = self._blocks_by_expert.get(expert_id, ())
        if len(matches) != 1:
            raise DynError(DynStatus.REFUSED_BINDING,
                           "unknown or layer-ambiguous expert in block geometry")
        return next(iter(matches))

    def rank_slices(self, blocks, rank_count=None):
        rank_count = self.rank_count if rank_count is None else rank_count
        if type(rank_count) is not int or rank_count != self.rank_count:
            raise DynError(DynStatus.RECORD_REJECTED, "slicing N differs from sealed geometry")
        blocks = tuple(sorted(blocks))
        if len(set(blocks)) != len(blocks) or not set(blocks) <= set(self.blocks):
            raise DynError(DynStatus.REFUSED_BINDING, "invalid held block list")
        return tuple(tuple(slot for slot in self.slots[i::rank_count] if slot[0] in blocks)
                     for i in range(rank_count))


@dataclass(frozen=True)
class BlockAssignment:
    """One coherent read of authoritative own rows plus sealed geometry/layout.

    The immutable bytes are safe to broadcast to all ranks. This is a local
    routing snapshot, never permission to publish: E still compares ACTIVE,
    exact own/head/auth at its effect boundary (A2-03 / A3).
    """

    binding_bytes: bytes
    revision: int
    geometry: BlockGeometry
    own_bytes: tuple[bytes, ...]
    composer_layout: tuple[tuple[str, int, tuple[int, ...]], ...]

    def __post_init__(self):
        if not isinstance(self.binding_bytes, bytes) or any(not isinstance(raw, bytes) for raw in self.own_bytes):
            raise DynError(DynStatus.RECORD_REJECTED, "routing rows must be immutable bytes")
        LINEAGE_BINDING.decode(self.binding_bytes)
        _uint(self.revision, "control revision")
        if self.revision == 0:
            raise DynError(DynStatus.RECORD_REJECTED, "uncommitted routing revision")
        rows = [OWN_ROW.decode(raw) for raw in self.own_bytes]
        if [r["block"] for r in rows] != list(self.geometry.blocks):
            raise DynError(DynStatus.RECORD_REJECTED, "own rows must cover the sealed geometry exactly")
        layout = tuple(sorted((p, i, tuple(cs)) for p, i, cs in self.composer_layout))
        seen, composers = set(), set()
        for pid, inc, ids_ in layout:
            if not isinstance(pid, str) or not pid or (pid, inc) in seen:
                raise DynError(DynStatus.RECORD_REJECTED, "invalid participant layout")
            _uint(inc, "incarnation")
            if len(ids_) != self.geometry.rank_count:
                raise DynError(DynStatus.RECORD_REJECTED, "Stage 1 composer layout needs eight ranks")
            for cid in ids_:
                _uint(cid, "composer id")
                if cid in composers:
                    raise DynError(DynStatus.RECORD_REJECTED, "composer id reused")
                composers.add(cid)
            seen.add((pid, inc))
        if any((r["holder_pid"], r["holder_inc"]) not in seen for r in rows
               if not (r["state"] == "FROZEN" and r.get("reason") == "no-capacity"
                       and r["holder_pid"] == "" and r["holder_inc"] == 0)):
            raise DynError(DynStatus.REFUSED_BINDING, "holder missing incarnation composer allocation")
        object.__setattr__(self, "own_bytes", tuple(bytes(raw) for raw in self.own_bytes))
        object.__setattr__(self, "composer_layout", layout)

    @classmethod
    def create(cls, *, binding, revision, geometry, own_rows, composers):
        return cls(cbor.encode({"v": 1, **binding}), revision, geometry,
                   tuple(OWN_ROW.encode(r) for r in sorted(own_rows, key=lambda r: r["block"])),
                   tuple((pid, inc, tuple(cs)) for (pid, inc), cs in composers.items()))

    @classmethod
    def read(cls, store, partition, *, geometry, binding, composers, run_object=None):
        """A1 ControlStore read; all pages and lineage pinned to one revision.

        When ``run_object`` has validator-signed dynamic ownership epochs sealed and at
        least one epoch is published, reads authoritative ownership from the verified
        epoch chain instead of legacy ``own/<block>`` rows.
        """
        if partition.domain != "ownership" or partition.run_id != binding["run_id"]:
            raise DynError(DynStatus.REFUSED_BINDING, "wrong ownership partition")
        if run_object is not None:
            from mesh.control.ownership_epoch import epoch_to_block_assignment, read_live_own_rows

            live = read_live_own_rows(store, run_object)
            if live is not None:
                _rows, ep, rev = live
                return epoch_to_block_assignment(
                    ep,
                    geometry,
                    revision=max(int(rev), int(ep.epoch) + 1),
                    extra_composers=composers,
                )
        rows, rev = store.range_prefix(partition.key("own/"))
        lineage, _ = store.get(partition.key("lineage"), revision=rev)
        if lineage is None or binding_of(LINEAGE_BINDING.decode(lineage.value)) != binding:
            raise DynError(DynStatus.REFUSED_BINDING, "ownership lineage mismatch")
        decoded = []
        for row in rows:
            value = OWN_ROW.decode(row.value)
            if row.key != partition.key(f"own/{value['block']}"):
                raise DynError(DynStatus.RECORD_REJECTED, "OwnRow block/path mismatch")
            decoded.append(value)
        return cls.create(binding=binding, revision=rev, geometry=geometry,
                          own_rows=decoded, composers=composers)

    @property
    def binding(self):
        return binding_of(LINEAGE_BINDING.decode(self.binding_bytes))

    @property
    def run_id(self):
        return self.binding["run_id"]

    @cached_property
    def composer_map(self):
        return MappingProxyType({(p, i): cs for p, i, cs in self.composer_layout})

    @cached_property
    def _own_index(self):
        return tuple(MappingProxyType(dict(OWN_ROW.decode(raw), replicas=())) for raw in self.own_bytes)

    @cached_property
    def _active_blocks(self):
        result = {}
        for r in self._own_index:
            if r["state"] == "ACTIVE":
                result.setdefault((r["holder_pid"], r["holder_inc"]), []).append(r["block"])
        return MappingProxyType({identity: tuple(bs) for identity, bs in result.items()})

    @cached_property
    def _rank_by_slot(self):
        return MappingProxyType({(l, e): ordinal % self.geometry.rank_count for ordinal, (_, l, e) in enumerate(self.geometry.slots)})

    def own(self, block):
        if type(block) is not int or block not in self.geometry.blocks:
            raise DynError(DynStatus.REFUSED_BINDING, "unknown ownership block")
        return dict(self._own_index[block], replicas=[])

    def blocks_for(self, pid, inc, *, active_only=True):
        if active_only:
            return self._active_blocks.get((pid, inc), ())
        return tuple(r["block"] for raw in self.own_bytes for r in [OWN_ROW.decode(raw)]
                     if (r["holder_pid"], r["holder_inc"]) == (pid, inc)
                     and (not active_only or r["state"] == "ACTIVE"))

    def rank_slices(self, blocks):
        return self.geometry.rank_slices(blocks)

    @cached_property
    def holders(self):
        return frozenset(self.composer_map[(row["holder_pid"], row["holder_inc"])][ordinal % self.geometry.rank_count]
                         for ordinal, (block, _, _) in enumerate(self.geometry.slots)
                         for row in [self._own_index[block]] if row["state"] == "ACTIVE")

    def is_holder(self, composer_id):
        return composer_id in self.holders

    def physical_owner(self, expert_id, *, layer_index=None):
        block = self.geometry.block_of(expert_id, layer_index)
        row = self._own_index[block]
        if row["state"] != "ACTIVE":
            raise DynError(DynStatus.REFUSED_STATE, f"block {block} is {row['state']}")
        identity = row["holder_pid"], row["holder_inc"]
        if layer_index is not None:
            return self.composer_map[identity][self._rank_by_slot[(layer_index, expert_id)]]
        ranks = {r for (l, e), r in self._rank_by_slot.items() if e == expert_id}
        if len(ranks) != 1:
            raise DynError(DynStatus.REFUSED_BINDING, "layer required for rank routing")
        return self.composer_map[identity][next(iter(ranks))]

    def validate_evidence_route(self, *, layer_index, expert_id, composer_id, context):
        """AT-22: the original destination tuple must match current placement.

        This checks routing, not authorization. The E effect guard must also
        compare locally committed auth/own/head before applying the evidence.
        Rerouting retains the original stream/contribution id (A4-04).
        """
        block = self.geometry.block_of(expert_id, layer_index)
        row = self.own(block)
        if row["state"] == "FROZEN" and row.get("reason") == "no-capacity":
            return "dropped"
        if row["state"] != "ACTIVE":
            raise DynError(DynStatus.REFUSED_STATE, "non-ACTIVE block cannot receive evidence")
        expected = dict(self.binding, block=block, holder_pid=row["holder_pid"],
                        holder_inc=row["holder_inc"], term=row["term"])
        if not isinstance(context, Mapping) or any(context.get(k) != v for k, v in expected.items()):
            raise DynError(DynStatus.REFUSED_TERM, "evidence names an old holder map")
        if self.physical_owner(expert_id, layer_index=layer_index) != composer_id:
            raise DynError(DynStatus.REFUSED_AUTH, "this composer is not the current holder rank")
        return "intake"

    def to_bytes(self):
        value = {"binding": self.binding_bytes, "revision": self.revision,
                            "slots": [list(s) for s in self.geometry.slots], "rank_count": self.geometry.rank_count,
                            "own": list(self.own_bytes),
                            "composers": [[p, i, list(cs)] for p, i, cs in self.composer_layout]}
        if self.geometry.record_version != 1:
            value['geometry_version'] = self.geometry.record_version
        return cbor.encode(value)

    @classmethod
    def from_bytes(cls, raw):
        value = cbor.decode(raw)
        keys = {"binding", "revision", "slots", "rank_count", "own", "composers"}
        if not isinstance(value, dict) or set(value) not in (keys,keys | {'geometry_version'}):
            raise DynError(DynStatus.RECORD_REJECTED, "invalid local ownership snapshot")
        if 'geometry_version' in value and (type(value['geometry_version']) is not int or value['geometry_version'] != 2):
            raise DynError(DynStatus.RECORD_REJECTED, "invalid local ownership geometry version")
        return cls(value["binding"], value["revision"], BlockGeometry(tuple(map(tuple, value["slots"])),
                       value["rank_count"],value.get('geometry_version',1)),
                   tuple(value["own"]), tuple((p, i, tuple(cs)) for p, i, cs in value["composers"]))

    def digest(self):
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def validate_successor(self, previous):
        if self.binding != previous.binding or self.geometry != previous.geometry:
            raise DynError(DynStatus.REFUSED_BINDING, "run/lineage/geometry changed")
        if self.revision <= previous.revision:
            raise DynError(DynStatus.REFUSED_FLOOR, "routing revision did not advance")
        for block in self.geometry.blocks:
            old, new = previous.own(block), self.own(block)
            if new["term"] < old["term"] or (new["term"] == old["term"] and new != old):
                raise DynError(DynStatus.REFUSED_TERM, "OwnRow term regressed or forked")
        referenced = {(row["holder_pid"], row["holder_inc"]) for row in self._own_index}
        for identity, ids_ in previous.composer_map.items():
            if identity in self.composer_map:
                if self.composer_map[identity] != ids_:
                    raise DynError(DynStatus.REFUSED_BINDING, "composer allocation changed")
            elif identity in referenced:
                raise DynError(DynStatus.REFUSED_BINDING, "referenced composer allocation disappeared")

SCHEMA = "owner_assignment:1"

# Schema 2 (B11, owner-death ceremony): identical to schema 1 plus a
# non-empty ``retired_slots`` list.  Emitted ONLY when a record actually
# retires a block, so every pre-retirement record serializes (and
# digests) byte-identically to schema 1 — and old code, whose
# from_json_dict knows only schema 1, refuses a retirement record LOUDLY
# instead of silently treating the dead slot as live and wedging every
# commit barrier on it.
SCHEMA_RETIRE = "owner_assignment:2"

# The genesis record has no predecessor; its prev_digest is this sentinel
# (never a digest of anything) so a chain can be validated back to launch.
GENESIS_PREV_DIGEST = "genesis"


class AssignmentError(ValueError):
    """A structurally or transitionally invalid owner assignment."""


def _freeze_map(entries: Mapping[int, int] | Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if isinstance(entries, Mapping):
        pairs = entries.items()
    else:
        pairs = entries
    out = tuple(sorted((int(k), int(v)) for k, v in pairs))
    keys = [k for k, _ in out]
    if len(set(keys)) != len(keys):
        raise AssignmentError(f"duplicate keys in assignment map: {keys}")
    return out


@dataclass(frozen=True)
class OwnerAssignment:
    """One immutable revision of the ownership map.

    Maps are stored as sorted (key, value) tuples so the record is fully
    immutable and hashable; use the accessors, not the raw tuples.
    """

    run_id: str
    generation: str
    revision: int
    activation_step: int
    owner_modulus: int
    node_span: int
    # logical composer slot [0, owner_modulus) -> physical composer id
    slot_to_holder: tuple[tuple[int, int], ...]
    # logical checkpoint (owner-node) slot -> physical node id
    checkpoint_slot_to_node: tuple[tuple[int, int], ...]
    # logical composer slot -> writer term (zombie fence token)
    slot_terms: tuple[tuple[int, int], ...]
    prev_digest: str
    # Checkpoint (owner-node block) slots with NO live holder (B11, the
    # owner-death ceremony).  A retired slot keeps its stale holder/node
    # entries — the chain must stay readable and the maps exhaustive —
    # but it is excluded from ``holders`` (the dead composers are fenced,
    # not holders), from the commit barrier's expected slot set
    # (px/fleet_checkpoint.assignment_active_slots) and from the
    # supervisor roster (px/fleet_supervisor.assignment_node_roster).
    # Empty on every pre-retirement record; serialization then remains
    # byte-identical to schema 1 (digest stability across the fleet).
    retired_slots: tuple[int, ...] = ()

    def __post_init__(self):
        # Review r2 P1-11: serialization int-casts scalar fields, so a
        # non-int numeric (activation_step=1.9) would DIGEST as 1 while
        # BEHAVING as 1.9 at the activation fence. Digest/behavior must
        # be one value: exact ints only.
        for _field in (
            "revision", "activation_step", "owner_modulus", "node_span"
        ):
            _v = getattr(self, _field)
            if not isinstance(_v, int) or isinstance(_v, bool):
                raise AssignmentError(
                    f"{_field} must be an exact int, got {_v!r}"
                )
        # Direct construction must be as safe as create(): re-freeze every
        # map field so unsorted/duplicate-key tuples can never make the
        # digest (computed over the stored tuples) diverge from behavior
        # (computed over the derived maps) — a duplicate key would create
        # an undigested "ghost" holder.
        object.__setattr__(
            self, "slot_to_holder", _freeze_map(self.slot_to_holder)
        )
        object.__setattr__(
            self,
            "checkpoint_slot_to_node",
            _freeze_map(self.checkpoint_slot_to_node),
        )
        object.__setattr__(self, "slot_terms", _freeze_map(self.slot_terms))
        object.__setattr__(
            self,
            "retired_slots",
            tuple(sorted({int(s) for s in self.retired_slots})),
        )

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        generation: str,
        revision: int,
        activation_step: int,
        owner_modulus: int,
        node_span: int,
        slot_to_holder: Mapping[int, int] | Iterable[tuple[int, int]],
        checkpoint_slot_to_node: Mapping[int, int] | Iterable[tuple[int, int]],
        slot_terms: Mapping[int, int] | Iterable[tuple[int, int]],
        prev_digest: str,
        retired_slots: Iterable[int] = (),
    ) -> "OwnerAssignment":
        return cls(
            run_id=str(run_id),
            generation=str(generation),
            revision=int(revision),
            activation_step=int(activation_step),
            owner_modulus=int(owner_modulus),
            node_span=int(node_span),
            slot_to_holder=_freeze_map(slot_to_holder),
            checkpoint_slot_to_node=_freeze_map(checkpoint_slot_to_node),
            slot_terms=_freeze_map(slot_terms),
            prev_digest=str(prev_digest),
            retired_slots=tuple(int(s) for s in retired_slots),
        )

    # ---- accessors -------------------------------------------------------

    # Read-only views: the digest hashes the tuples, so a mutable cached
    # dict would let holders/terms drift from the digested record.
    @cached_property
    def holder_by_slot(self) -> Mapping[int, int]:
        return MappingProxyType(dict(self.slot_to_holder))

    @cached_property
    def node_by_checkpoint_slot(self) -> Mapping[int, int]:
        return MappingProxyType(dict(self.checkpoint_slot_to_node))

    @cached_property
    def term_by_slot(self) -> Mapping[int, int]:
        return MappingProxyType(dict(self.slot_terms))

    @cached_property
    def retired_slot_set(self) -> frozenset[int]:
        """Checkpoint slots with no live holder (empty pre-retirement)."""
        return frozenset(self.retired_slots)

    def is_retired(self, checkpoint_slot: int) -> bool:
        return int(checkpoint_slot) in self.retired_slot_set

    @cached_property
    def _retired_composer_slots(self) -> frozenset[int]:
        """LOGICAL composer slots that belong to retired blocks."""
        out: set[int] = set()
        for block in self.retired_slots:
            start = int(block) * self.node_span
            out.update(
                range(start, min(start + self.node_span, self.owner_modulus))
            )
        return frozenset(out)

    @cached_property
    def holders(self) -> frozenset[int]:
        """LIVE physical holder composers.  A retired block's stale
        holder entries are excluded: its dead composers are fenced, and a
        resurrected old owner must classify as a NON-holder everywhere
        (Deliver-side ownership fences, presave holder classification)."""
        dead = self._retired_composer_slots
        return frozenset(
            h for s, h in self.slot_to_holder if s not in dead
        )

    def holder_of(self, slot: int) -> int:
        """Physical composer currently holding logical ``slot``.

        Fails closed on an unknown slot: a slot outside [0, modulus) has
        no owner and resolving it to anything would misroute state.
        """
        try:
            return self.holder_by_slot[int(slot)]
        except KeyError:
            raise AssignmentError(
                f"logical slot {slot} is not in assignment "
                f"(modulus {self.owner_modulus})"
            ) from None

    def node_of(self, checkpoint_slot: int) -> int:
        try:
            return self.node_by_checkpoint_slot[int(checkpoint_slot)]
        except KeyError:
            raise AssignmentError(
                f"checkpoint slot {checkpoint_slot} is not in assignment"
            ) from None

    def term_of(self, slot: int) -> int:
        try:
            return self.term_by_slot[int(slot)]
        except KeyError:
            raise AssignmentError(
                f"logical slot {slot} has no writer term"
            ) from None

    def is_holder(self, composer_id: int) -> bool:
        """Whether ``composer_id`` physically holds any logical slot."""
        return int(composer_id) in self.holders

    def holds_any(self, composer_ids: Iterable[int]) -> bool:
        """True when ANY of ``composer_ids`` physically holds a slot.

        THE presave/holder-classification primitive (Review final review
        B15): callers must pass the node's OWN COMPOSER ids (its wrapper
        block start + span), NEVER its node id. Node ids 0..19 collide
        numerically with holder composer ids in the 80-owner topology,
        so a bare ``node_id in record.holders`` silently classified
        learner NODES as holders and admitted them into the owner-only
        presave barrier/checkpoint path.
        """
        holders = self.holders
        return any(int(c) in holders for c in composer_ids)

    def owner_node_count(self) -> int:
        return (self.owner_modulus + self.node_span - 1) // self.node_span

    def block_slots(self, checkpoint_slot: int) -> tuple[int, ...]:
        """Logical composer slots of one logical owner-node block."""
        start = int(checkpoint_slot) * self.node_span
        stop = min(start + self.node_span, self.owner_modulus)
        if start < 0 or start >= self.owner_modulus:
            raise AssignmentError(
                f"checkpoint slot {checkpoint_slot} out of range "
                f"(owner nodes {self.owner_node_count()})"
            )
        return tuple(range(start, stop))

    # ---- serialization ---------------------------------------------------

    def to_json_dict(self) -> dict:
        """JSON-safe dict (string map keys; ints/strs only).

        Retirement-free records serialize byte-identically to the
        historical schema-1 form (digest stability); a record that
        retires any block serializes as schema 2 with ``retired_slots``,
        so pre-retirement code fails CLOSED on it (unsupported schema)
        instead of silently treating the dead slot as live."""
        out = {
            "schema": SCHEMA_RETIRE if self.retired_slots else SCHEMA,
            "run_id": self.run_id,
            "generation": self.generation,
            "revision": int(self.revision),
            "activation_step": int(self.activation_step),
            "owner_modulus": int(self.owner_modulus),
            "node_span": int(self.node_span),
            "slot_to_holder": {str(k): int(v) for k, v in self.slot_to_holder},
            "checkpoint_slot_to_node": {
                str(k): int(v) for k, v in self.checkpoint_slot_to_node
            },
            "slot_terms": {str(k): int(v) for k, v in self.slot_terms},
            "prev_digest": self.prev_digest,
        }
        if self.retired_slots:
            out["retired_slots"] = [int(s) for s in self.retired_slots]
        return out

    @classmethod
    def from_json_dict(cls, payload: Mapping) -> "OwnerAssignment":
        schema = str(payload.get("schema", ""))
        if schema not in (SCHEMA, SCHEMA_RETIRE):
            raise AssignmentError(
                f"unsupported owner-assignment schema {schema!r}"
            )
        retired = [int(s) for s in (payload.get("retired_slots") or ())]
        if schema == SCHEMA and retired:
            # A schema-1 payload carrying retirements is ambiguous: old
            # digest algebra would drop the field silently. Refuse.
            raise AssignmentError(
                "schema-1 owner assignment carries retired_slots; "
                "retirement records must declare schema "
                f"{SCHEMA_RETIRE!r}"
            )
        if schema == SCHEMA_RETIRE and not retired:
            raise AssignmentError(
                f"schema {SCHEMA_RETIRE!r} requires a non-empty "
                "retired_slots list"
            )
        return cls.create(
            run_id=payload["run_id"],
            generation=payload["generation"],
            revision=payload["revision"],
            activation_step=payload["activation_step"],
            owner_modulus=payload["owner_modulus"],
            node_span=payload["node_span"],
            slot_to_holder={
                int(k): int(v)
                for k, v in dict(payload["slot_to_holder"]).items()
            },
            checkpoint_slot_to_node={
                int(k): int(v)
                for k, v in dict(payload["checkpoint_slot_to_node"]).items()
            },
            slot_terms={
                int(k): int(v)
                for k, v in dict(payload["slot_terms"]).items()
            },
            prev_digest=payload["prev_digest"],
            retired_slots=retired,
        )

    def digest(self) -> str:
        return assignment_digest(self)


def assignment_digest(assignment: OwnerAssignment) -> str:
    """Canonical digest: blake2b-16 over the sorted-key compact JSON form.

    The digest covers EVERY field including prev_digest, so the digest of
    revision r+1 commits to the whole chain back to genesis.
    """
    blob = json.dumps(
        assignment.to_json_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.blake2b(blob, digest_size=16).hexdigest()


# ---- physical node -> composer-block layout ------------------------------
#
# Review final review B14: launch wrappers tile composer blocks by ROSTER
# POSITION, not node id (ops/20260827/gen_global_wrappers.py replaces
# __COMPOSER_START__ with ``pos * NODE_SPAN``). On a roster with gaps or
# reordered positions the two diverge: prod80_plus2 seats node 18 at
# position 19, so its wrapper advertises composers 152-159 while the
# historical ``node_id * span`` arithmetic names 144-151 -- node 17's
# actual block. Any code that turns a physical NODE id into its composer
# block must therefore consult an explicit node -> first-composer map
# built from the same roster the wrappers embed.


def node_composer_base(
    node_id: int,
    node_span: int,
    node_layout: Mapping[int, int] | None = None,
    *,
    warn_on_fallback: bool = True,
) -> int:
    """First physical composer id of ``node_id``'s block.

    ``node_layout`` maps physical node id -> first composer id (span-
    aligned). Without an entry the historical ``node_id * node_span``
    tiling is assumed -- WRONG on any roster-position-tiled fleet, where
    it silently targets ANOTHER node's composers -- so the fallback
    warns loudly (B14). Pass the layout wherever the roster is known
    (env surface: ``mesh.runtime.active_assignment
    .node_composer_layout_from_env``).
    """
    node = int(node_id)
    span = max(1, int(node_span))
    if node < 0:
        raise AssignmentError(f"physical node id {node} < 0")
    if node_layout is not None and node in node_layout:
        base = int(node_layout[node])
        if base < 0 or base % span:
            raise AssignmentError(
                f"node layout base {base} for node {node} is not a "
                f"span-aligned composer id (span {span})"
            )
        return base
    if warn_on_fallback:
        logger.warning(
            "no node->composer layout entry for physical node %d: falling "
            "back to node_id*span=%d. RISK (Review B14): wrapper generators "
            "tile composer blocks by ROSTER POSITION, not node id "
            "(prod80_plus2 seats node 18 at position 19 -> composers "
            "152-159), so on such a fleet this fallback names ANOTHER "
            "node's composers. Pass an explicit mapping "
            "(MESH_OWNER_NODE_COMPOSER_MAP or node_layout=) on any roster "
            "with gaps or reordered positions.",
            node,
            node * span,
        )
    return node * span


def derive_node_layout(assignment: OwnerAssignment) -> dict[int, int]:
    """node -> first composer id, exactly as ``assignment`` binds them.

    A validated record is self-describing for every node it NAMES: block
    ``b`` on node ``n`` holds the span-aligned composer block starting at
    ``holder_of(b * span)``. Deriving from an already-trusted record lets
    chained validation and carryover replay preserve roster-position
    blocks without re-supplying the roster (B14)."""
    layout: dict[int, int] = {}
    span = assignment.node_span
    for block, node in assignment.checkpoint_slot_to_node:
        layout[int(node)] = int(assignment.holder_of(block * span))
    return layout


# ---- validation ----------------------------------------------------------


def validate_assignment(
    assignment: OwnerAssignment,
    prev: OwnerAssignment | None = None,
    *,
    fleet_node_count: int | None = None,
    node_layout: Mapping[int, int] | None = None,
) -> None:
    """Raise AssignmentError unless ``assignment`` is structurally valid
    (and, when ``prev`` is given, a legal successor of it).

    ``fleet_node_count``: when known, every physical node named by the
    record must sit inside the fleet roster [0, fleet_node_count) — a
    fabricated out-of-roster holder (node 999) is refused.

    ``node_layout``: physical node -> first composer id, from the launch
    roster (B14). Blocks whose node has an entry validate against it;
    blocks already bound by ``prev`` validate against prev's own binding
    (``derive_node_layout``); anything else falls back to the historical
    ``node_id * span`` tiling — which REFUSES a roster-position record,
    failing closed rather than admitting a map that names another node's
    composers."""
    a = assignment
    if a.owner_modulus < 1:
        raise AssignmentError(f"owner_modulus {a.owner_modulus} < 1")
    if a.node_span < 1:
        raise AssignmentError(f"node_span {a.node_span} < 1")
    if a.revision < 0:
        raise AssignmentError(f"revision {a.revision} < 0")
    if a.activation_step < 0:
        raise AssignmentError(f"activation_step {a.activation_step} < 0")
    expected_slots = set(range(a.owner_modulus))
    if set(a.holder_by_slot) != expected_slots:
        raise AssignmentError(
            "slot_to_holder must cover exactly slots "
            f"[0, {a.owner_modulus}); got {sorted(a.holder_by_slot)}"
        )
    if set(a.term_by_slot) != expected_slots:
        raise AssignmentError(
            "slot_terms must cover exactly slots "
            f"[0, {a.owner_modulus}); got {sorted(a.term_by_slot)}"
        )
    if any(t < 0 for t in a.term_by_slot.values()):
        raise AssignmentError("writer terms must be >= 0")
    blocks = a.owner_node_count()
    if set(a.node_by_checkpoint_slot) != set(range(blocks)):
        raise AssignmentError(
            f"checkpoint_slot_to_node must cover exactly slots [0, {blocks})"
            f"; got {sorted(a.node_by_checkpoint_slot)}"
        )
    retired = a.retired_slot_set
    if retired - set(range(blocks)):
        raise AssignmentError(
            f"retired_slots {sorted(retired)} outside the checkpoint slot "
            f"range [0, {blocks})"
        )
    if retired and len(retired) >= blocks:
        raise AssignmentError(
            "assignment retires every checkpoint slot; nothing could ever "
            "commit"
        )
    holders = [h for _, h in a.slot_to_holder]
    if any(h < 0 for h in holders):
        raise AssignmentError("physical composer ids must be >= 0")
    if len(set(holders)) != len(holders):
        raise AssignmentError(
            "slot_to_holder is not injective: a physical composer holds "
            "two logical slots (would merge two masters' write streams)"
        )
    nodes = [n for _, n in a.checkpoint_slot_to_node]
    if any(n < 0 for n in nodes):
        raise AssignmentError("physical node ids must be >= 0")
    if len(set(nodes)) != len(nodes):
        raise AssignmentError(
            "checkpoint_slot_to_node is not injective: a physical node "
            "holds two logical checkpoint slots"
        )
    # Block alignment ties BOTH maps together: for block b hosted on
    # physical node n, slot s must map to composer base(n) + (s - b*span),
    # preserving the mod-span lane (node-local co-residency contract).
    # base(n) comes from node_layout / prev's own binding, falling back to
    # n*span (B14 -- see node_composer_base).
    eff_layout: dict[int, int] = {}
    if prev is not None:
        eff_layout.update(derive_node_layout(prev))
    if node_layout:
        eff_layout.update(
            {int(k): int(v) for k, v in dict(node_layout).items()}
        )
    for block in range(blocks):
        node = a.node_of(block)
        node_base = node_composer_base(
            node, a.node_span, eff_layout or None, warn_on_fallback=False
        )
        for slot in a.block_slots(block):
            expected = node_base + (slot - block * a.node_span)
            actual = a.holder_of(slot)
            if actual != expected:
                raise AssignmentError(
                    f"block misalignment: logical slot {slot} (block "
                    f"{block} on physical node {node}) maps to composer "
                    f"{actual}, expected {expected} -- a block must map "
                    "onto one physical node block, lane preserved (is a "
                    "roster-position node->composer layout missing? B14)"
                )
    if fleet_node_count is not None:
        bound = int(fleet_node_count)
        # Holder -> node derivation honors the layout: a roster-position
        # block's composers belong to the node the layout names, not to
        # composer//span (that quotient is the roster POSITION).
        base_to_node = {
            int(b): int(n) for n, b in eff_layout.items()
        }

        def _holder_node(h: int) -> int:
            block_base = h - (h % a.node_span)
            return base_to_node.get(block_base, h // a.node_span)

        bad_nodes = sorted(
            {n for n in nodes if n >= bound}
            | {_holder_node(h) for h in holders if _holder_node(h) >= bound}
        )
        if bad_nodes:
            raise AssignmentError(
                f"assignment names physical nodes {bad_nodes[:8]} outside "
                f"the fleet roster [0, {bound})"
            )
    if prev is None:
        return
    # ---- successor checks (the CAS chain) --------------------------------
    if (a.run_id, a.generation) != (prev.run_id, prev.generation):
        raise AssignmentError(
            "assignment run/generation changed mid-chain: "
            f"{(a.run_id, a.generation)} != {(prev.run_id, prev.generation)}"
        )
    if (a.owner_modulus, a.node_span) != (prev.owner_modulus, prev.node_span):
        # A modulus/span change remaps every expert -- only legal at a
        # fresh generation (owner_modulus.py contract), never via CAS.
        raise AssignmentError(
            "owner_modulus/node_span may not change within a generation"
        )
    if a.revision != prev.revision + 1:
        raise AssignmentError(
            f"revision must advance by exactly 1: {prev.revision} -> "
            f"{a.revision}"
        )
    prev_digest = assignment_digest(prev)
    if a.prev_digest != prev_digest:
        raise AssignmentError(
            f"prior-digest chain broken: record names {a.prev_digest}, "
            f"predecessor is {prev_digest}"
        )
    if a.activation_step < prev.activation_step:
        raise AssignmentError(
            f"activation_step regressed: {prev.activation_step} -> "
            f"{a.activation_step} (rollback refused)"
        )
    # A "moved" block is one whose holder node changed OR whose
    # retired status changed (B11): RETIRE (dead owner fenced out of the
    # commit barrier), ADOPT (retired/dead block remapped onto a new
    # node, clearing retirement), and RESTORE (un-retire back onto the
    # same node under a new term) are all single-block moves.
    changed_blocks = [
        b
        for b in range(blocks)
        if a.node_of(b) != prev.node_of(b)
        or (b in a.retired_slot_set) != (b in prev.retired_slot_set)
    ]
    if len(changed_blocks) > 1:
        # The scoped topology is block-aligned SINGLE promotion: only one
        # block was fenced/staged/escrowed, so a successor remapping more
        # than one moves unfenced state.
        raise AssignmentError(
            f"transition remaps {len(changed_blocks)} blocks "
            f"({changed_blocks[:8]}); exactly one block may move per "
            "revision"
        )
    if not changed_blocks:
        # Review r2 P1-12: a zero-remap successor has no legitimate
        # purpose — it could only bump terms on blocks nobody fenced or
        # staged, fencing live writers fleet-wide for free.
        raise AssignmentError(
            "transition remaps no block: every revision must move exactly "
            "one block (holder change or retire/un-retire)"
        )
    _moved = changed_blocks[0]
    if _moved in a.retired_slot_set and a.node_of(_moved) != prev.node_of(
        _moved
    ):
        # Retirement marks a DEAD holder; remapping the block in the same
        # breath would smuggle an adoption past the retire-only fences.
        raise AssignmentError(
            f"block {_moved} is retired AND remapped in one revision; "
            "retire first, adopt in a later revision"
        )
    _span_slots = a.owner_modulus // blocks
    _moved_slots = set(
        range(_moved * _span_slots, (_moved + 1) * _span_slots)
    )
    for slot in range(a.owner_modulus):
        old_term = prev.term_of(slot)
        new_term = a.term_of(slot)
        if slot in _moved_slots:
            if new_term < old_term:
                raise AssignmentError(
                    f"writer term regressed for slot {slot}: {old_term} "
                    f"-> {new_term}"
                )
            if new_term == old_term:
                raise AssignmentError(
                    f"slot {slot} moved (holder/retire change) without "
                    f"advancing its writer term (term {old_term}): a "
                    "resurrected old holder would not be fenced"
                )
        elif new_term != old_term:
            # Terms outside the moved block must be untouched (r2 P1-12):
            # a term bump fences that slot's live writer, and nothing was
            # staged for it.
            raise AssignmentError(
                f"slot {slot} term changed ({old_term} -> {new_term}) "
                "outside the remapped block"
            )


# ---- constructors --------------------------------------------------------


def identity_assignment(
    *,
    run_id: str,
    generation: str,
    owner_modulus: int,
    node_span: int,
    activation_step: int = 0,
) -> OwnerAssignment:
    """The genesis record: logical == physical, all terms zero.

    This is the launch-static conflation made explicit; with only this
    record present every resolver is the historical identity mapping.
    """
    modulus = int(owner_modulus)
    span = int(node_span)
    blocks = (modulus + span - 1) // span
    record = OwnerAssignment.create(
        run_id=run_id,
        generation=generation,
        revision=0,
        activation_step=activation_step,
        owner_modulus=modulus,
        node_span=span,
        slot_to_holder={s: s for s in range(modulus)},
        checkpoint_slot_to_node={b: b for b in range(blocks)},
        slot_terms={s: 0 for s in range(modulus)},
        prev_digest=GENESIS_PREV_DIGEST,
    )
    validate_assignment(record)
    return record


def promote_block(
    prior: OwnerAssignment,
    *,
    checkpoint_slot: int,
    new_physical_node: int,
    activation_step: int,
    term_floor: int = 0,
    node_layout: Mapping[int, int] | None = None,
) -> OwnerAssignment:
    """Candidate successor: one logical node block adopted by one node.

    Block-aligned single promotion (the 20-node scope): the logical
    composer slots of ``checkpoint_slot`` remap onto ``new_physical_node``'s
    composer block, lane preserved; every other slot is untouched.

    ``term_floor``: higher-term retry support. A promotion that failed
    AFTER its CAS committed burned the terms it advanced; the follow-up
    promotion passes ``term_floor`` above the burned terms so the failed
    candidate is fenced exactly like the original dead owner.

    ``node_layout``: physical node -> first composer id from the launch
    roster (B14). REQUIRED on roster-position-tiled fleets: without it
    the adopter's composer block is assumed to be ``node_id * span``,
    which on prod80_plus2 aims node 18's adoption at node 17's actual
    composers 144-151 (a loud warning fires on the fallback).
    """
    slots = prior.block_slots(int(checkpoint_slot))
    holder = dict(prior.holder_by_slot)
    terms = dict(prior.term_by_slot)
    nodes = dict(prior.node_by_checkpoint_slot)
    base = int(checkpoint_slot) * prior.node_span
    new_base = node_composer_base(
        int(new_physical_node), prior.node_span, node_layout
    )
    for slot in slots:
        holder[slot] = new_base + (slot - base)
        terms[slot] = max(terms[slot] + 1, int(term_floor))
    nodes[int(checkpoint_slot)] = int(new_physical_node)
    candidate = OwnerAssignment.create(
        run_id=prior.run_id,
        generation=prior.generation,
        revision=prior.revision + 1,
        activation_step=activation_step,
        owner_modulus=prior.owner_modulus,
        node_span=prior.node_span,
        slot_to_holder=holder,
        checkpoint_slot_to_node=nodes,
        slot_terms=terms,
        prev_digest=assignment_digest(prior),
        # Adoption of a RETIRED block clears its retirement (the ceremony
        # step 3-4: retire first, adopt in a later revision); every other
        # retired block carries over untouched.
        retired_slots=prior.retired_slot_set - {int(checkpoint_slot)},
    )
    validate_assignment(candidate, prev=prior, node_layout=node_layout)
    return candidate


def retire_block(
    prior: OwnerAssignment,
    *,
    checkpoint_slot: int,
    activation_step: int,
    term_floor: int = 0,
) -> OwnerAssignment:
    """Candidate successor: one dead owner's block RETIRED (B11 step 1).

    The ceremony's first CAS after an owner death: the block keeps its
    stale holder/node entries (the chain stays readable) but leaves the
    live sets — ``holders`` excludes its composers, the commit barrier
    stops waiting for it (9-slot survivor commits finalize), and the
    supervisor roster drops the dead node.  Terms advance so the dead
    owner, resurrected, is fenced exactly like a superseded holder.

    Adoption later un-retires the block via ``promote_block`` (a retire
    and a remap never share one revision — validate_assignment refuses).
    """
    slot = int(checkpoint_slot)
    slots = prior.block_slots(slot)
    if prior.is_retired(slot):
        raise AssignmentError(
            f"checkpoint slot {slot} is already retired"
        )
    terms = dict(prior.term_by_slot)
    for s in slots:
        terms[s] = max(terms[s] + 1, int(term_floor))
    candidate = OwnerAssignment.create(
        run_id=prior.run_id,
        generation=prior.generation,
        revision=prior.revision + 1,
        activation_step=activation_step,
        owner_modulus=prior.owner_modulus,
        node_span=prior.node_span,
        slot_to_holder=dict(prior.holder_by_slot),
        checkpoint_slot_to_node=dict(prior.node_by_checkpoint_slot),
        slot_terms=terms,
        prev_digest=assignment_digest(prior),
        retired_slots=prior.retired_slot_set | {slot},
    )
    validate_assignment(candidate, prev=prior)
    return candidate


# ---- CAS intents and the PENDING -> ACTIVE state machine -----------------


@dataclass(frozen=True)
class CasIntent:
    """One promotion's claim on the single PENDING slot for a prior digest.

    ``nonce`` distinguishes retries by the same proposer; an identical
    (candidate_digest, proposer_node, nonce) re-proposal is idempotent
    success, anything else against the same prev_digest loses first-wins.
    """

    run_id: str
    generation: str
    prev_digest: str
    candidate_digest: str
    proposer_node: int
    nonce: str

    def to_json_dict(self) -> dict:
        return {
            "schema": "assignment_cas_intent:1",
            "run_id": self.run_id,
            "generation": self.generation,
            "prev_digest": self.prev_digest,
            "candidate_digest": self.candidate_digest,
            "proposer_node": int(self.proposer_node),
            "nonce": self.nonce,
        }


@dataclass(frozen=True)
class CasDecision:
    won: bool
    winner_digest: str
    reason: str


def decide_cas(standing: CasIntent | None, intent: CasIntent) -> CasDecision:
    """The single first-wins decision rule (round-2 B5+).

    MUST be evaluated by exactly ONE durable authority per
    (run, generation, prev_digest): independent relay CASes each running
    this rule can elect two same-term holders. The AssignmentStore
    implementation owns durability; this is only the rule.
    """
    if standing is not None and standing.prev_digest != intent.prev_digest:
        raise AssignmentError(
            "decide_cas compared intents for different predecessors: "
            f"{standing.prev_digest} vs {intent.prev_digest}"
        )
    if standing is None:
        return CasDecision(
            won=True, winner_digest=intent.candidate_digest, reason="first"
        )
    if (
        standing.candidate_digest == intent.candidate_digest
        and standing.proposer_node == intent.proposer_node
        and standing.nonce == intent.nonce
    ):
        return CasDecision(
            won=True,
            winner_digest=intent.candidate_digest,
            reason="idempotent",
        )
    return CasDecision(
        won=False,
        winner_digest=standing.candidate_digest,
        reason="lost_first_wins",
    )


class AssignmentStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"


@dataclass(frozen=True)
class AssignmentStateRecord:
    """PENDING/ACTIVE life-cycle record for one CAS-created assignment."""

    assignment: OwnerAssignment
    intent: CasIntent
    status: AssignmentStatus
    activated_step: int | None = None


def pending_record(
    assignment: OwnerAssignment,
    intent: CasIntent,
    *,
    prev: OwnerAssignment | None = None,
    fleet_node_count: int | None = None,
    node_layout: Mapping[int, int] | None = None,
) -> AssignmentStateRecord:
    """Bind one CAS intent to its candidate, fully validated.

    Not just self-consistency: the intent must name the candidate's run
    and generation, and when the store knows its current head (``prev``)
    the candidate must be a legal successor of it — a record that merely
    hashes right is not a record that may stand PENDING."""
    if intent.candidate_digest != assignment_digest(assignment):
        raise AssignmentError(
            "CAS intent names a different candidate digest than the "
            "assignment it accompanies"
        )
    if intent.prev_digest != assignment.prev_digest:
        raise AssignmentError(
            "CAS intent predecessor does not match the assignment chain"
        )
    if (intent.run_id, intent.generation) != (
        assignment.run_id,
        assignment.generation,
    ):
        raise AssignmentError(
            "CAS intent run/generation does not match the assignment: "
            f"{(intent.run_id, intent.generation)} != "
            f"{(assignment.run_id, assignment.generation)}"
        )
    validate_assignment(
        assignment,
        prev=prev,
        fleet_node_count=fleet_node_count,
        node_layout=node_layout,
    )
    return AssignmentStateRecord(
        assignment=assignment,
        intent=intent,
        status=AssignmentStatus.PENDING,
    )


def activate_record(
    record: AssignmentStateRecord, *, completed_step: int
) -> AssignmentStateRecord:
    """PENDING -> ACTIVE, only at/after the model-safe activation step.

    Activating early exposes the new writer mid-fold; the boundary is the
    whole point of carrying activation_step in the record.
    """
    if record.status == AssignmentStatus.ACTIVE:
        return record  # idempotent
    if int(completed_step) < record.assignment.activation_step:
        raise AssignmentError(
            f"cannot activate at step {completed_step}: assignment "
            f"activates at {record.assignment.activation_step}"
        )
    return AssignmentStateRecord(
        assignment=record.assignment,
        intent=record.intent,
        status=AssignmentStatus.ACTIVE,
        activated_step=int(completed_step),
    )


class AssignmentStore(Protocol):
    """What the backbone must implement (relay side; owned elsewhere).

    Durability contract (round-2 B5+): ``propose`` is the ONE first-wins
    CAS authority for a given (run_id, generation, prev_digest) -- it must
    persist the standing intent before answering, evaluate ``decide_cas``
    against it atomically, and survive relay restart. Term fencing of
    ownership-bearing traffic keys off the union of the ACTIVE record and
    any PENDING record's terms (a pending term may escrow keyframes but
    never activates state).
    """

    def load_active(
        self, run_id: str, generation: str
    ) -> OwnerAssignment | None:
        """Currently ACTIVE assignment, or None before genesis install."""
        ...

    def load_pending(
        self, run_id: str, generation: str
    ) -> AssignmentStateRecord | None:
        """The standing PENDING record (at most one per prior digest)."""
        ...

    def propose(
        self, assignment: OwnerAssignment, intent: CasIntent
    ) -> CasDecision:
        """Durable first-wins CAS of a PENDING assignment (decide_cas)."""
        ...

    def activate(
        self, run_id: str, generation: str, digest: str, completed_step: int
    ) -> AssignmentStateRecord:
        """Flip the PENDING record with ``digest`` to ACTIVE."""
        ...
