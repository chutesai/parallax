"""Owner caste: O is not C_fleet.

Raising the trainer count must not raise the number of ternary masters.
Ownership is a lease over a slice of experts; extra GPUs are rank-16
evidence contributors. There is no live multi-owner trit-flip -- a
handoff seals, cuts, then activates at fence F, the same coordinate
membership uses.

Static assignment is the default: rotation looks fair and measured
worse (every fold paid a new owner, every LoRA basis restarted).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

from mesh.runtime.fabric.identity import NodeIdentity, Role
from mesh.runtime.fabric.membership import View


class OwnerRole(str, Enum):
    OWNER = "owner"
    CONTRIBUTOR = "contributor"


class HandoffPhase(str, Enum):
    PREPARED = "prepared"
    SEALED = "sealed"
    CUT = "cut"
    READY = "ready"
    ABORTED = "aborted"


class OwnershipError(RuntimeError):
    """Illegal caste or handoff transition."""


@dataclass(frozen=True)
class OwnerLease:
    family: str
    shard: int
    owner_peer: str
    lease_epoch: int
    not_before: int
    not_after: int | None = None

    def active_at(self, round_id: int) -> bool:
        if round_id < self.not_before:
            return False
        if self.not_after is not None and round_id >= self.not_after:
            return False
        return True


@dataclass
class HandoffPlan:
    plan_id: str
    family: str
    shard: int
    from_peer: str
    to_peer: str
    fence: int
    phase: HandoffPhase = HandoffPhase.PREPARED
    generation: int = 1


def _stable_owners(candidates: list[NodeIdentity], cap: int) -> tuple[NodeIdentity, ...]:
    """Deterministic first-O: sort by (node_id, peer_id), take cap.

    Stability is the point. Hashing the peer set and taking a sliding
    window would reshuffle every join. The oldest enrolled trainers keep
    the masters; newcomers contribute evidence until an explicit handoff.
    """
    trainers = [c for c in candidates if c.role is Role.TRAINER]
    trainers.sort(key=lambda c: (c.node_id, c.peer_id))
    if cap < 1:
        raise OwnershipError("owner cap O must be >= 1")
    if not trainers:
        raise OwnershipError("owner caste needs at least one trainer")
    return tuple(trainers[: min(cap, len(trainers))])


def _shard_owner(shard: int, owners: tuple[NodeIdentity, ...], family: str) -> NodeIdentity:
    digest = hashlib.blake2b(
        f"{family}|{shard}".encode(), digest_size=8
    ).digest()
    idx = int.from_bytes(digest, "little") % len(owners)
    return owners[idx]


class OwnerCaste:
    """Lease table for one family. Extra trainers are contributors only."""

    def __init__(
        self,
        *,
        family: str,
        n_shards: int,
        cap: int,
    ) -> None:
        if n_shards < 1:
            raise OwnershipError("n_shards must be >= 1")
        self.family = family
        self.n_shards = int(n_shards)
        self.cap = int(cap)
        self._owners: tuple[NodeIdentity, ...] = ()
        self._leases: dict[int, OwnerLease] = {}
        self._handoffs: dict[str, HandoffPlan] = {}
        self._epoch = 0
        self._fence = 0

    @property
    def owners(self) -> tuple[NodeIdentity, ...]:
        return self._owners

    @property
    def epoch(self) -> int:
        return self._epoch

    def install(self, members: list[NodeIdentity], *, fence: int) -> None:
        if self._handoffs_open():
            raise OwnershipError("cannot reinstall caste while a handoff is open")
        if fence < self._fence:
            raise OwnershipError(
                f"caste fence {fence} must be >= current {self._fence}"
            )
        owners = _stable_owners(members, self.cap)
        self._owners = owners
        self._epoch += 1
        self._fence = int(fence)
        self._leases = {
            shard: OwnerLease(
                family=self.family,
                shard=shard,
                owner_peer=_shard_owner(shard, owners, self.family).peer_id,
                lease_epoch=self._epoch,
                not_before=int(fence),
            )
            for shard in range(self.n_shards)
        }

    def install_from_view(self, view: View) -> None:
        self.install([m.identity for m in view.members], fence=view.fence)

    def owner_of(self, shard: int, *, round_id: int | None = None) -> str:
        lease = self._leases.get(int(shard))
        if lease is None:
            raise OwnershipError(f"no lease for shard {shard}")
        if round_id is not None and not lease.active_at(round_id):
            raise OwnershipError(
                f"lease for shard {shard} is not active at round {round_id}"
            )
        return lease.owner_peer

    def lease(self, shard: int) -> OwnerLease:
        try:
            return self._leases[int(shard)]
        except KeyError as exc:
            raise OwnershipError(f"no lease for shard {shard}") from exc

    def role_of(self, peer_id: str) -> OwnerRole:
        if any(o.peer_id == peer_id for o in self._owners):
            return OwnerRole.OWNER
        return OwnerRole.CONTRIBUTOR

    def is_owner(self, peer_id: str) -> bool:
        return self.role_of(peer_id) is OwnerRole.OWNER

    def shards_of(self, peer_id: str) -> tuple[int, ...]:
        return tuple(
            shard
            for shard, lease in sorted(self._leases.items())
            if lease.owner_peer == peer_id
        )

    def contributor_only(self, peer_id: str) -> bool:
        return not self.is_owner(peer_id)

    def begin_handoff(
        self,
        shard: int,
        new_owner: NodeIdentity,
        *,
        fence: int,
    ) -> HandoffPlan:
        if new_owner.role is not Role.TRAINER:
            raise OwnershipError("handoff target must be a trainer")
        lease = self.lease(shard)
        if new_owner.peer_id == lease.owner_peer:
            raise OwnershipError("handoff target already owns the shard")
        if fence <= self._fence:
            raise OwnershipError(
                f"handoff fence {fence} must be > caste fence {self._fence}"
            )
        for plan in self._handoffs.values():
            if plan.shard == shard and plan.phase not in (
                HandoffPhase.READY,
                HandoffPhase.ABORTED,
            ):
                raise OwnershipError(f"shard {shard} already has an open handoff")
        plan_id = f"{self.family}:{shard}:{self._epoch}:{fence}"
        plan = HandoffPlan(
            plan_id=plan_id,
            family=self.family,
            shard=int(shard),
            from_peer=lease.owner_peer,
            to_peer=new_owner.peer_id,
            fence=int(fence),
        )
        self._handoffs[plan_id] = plan
        return plan

    def seal(self, plan_id: str) -> None:
        plan = self._handoff(plan_id, HandoffPhase.PREPARED)
        plan.phase = HandoffPhase.SEALED

    def cut(self, plan_id: str) -> None:
        plan = self._handoff(plan_id, HandoffPhase.SEALED)
        plan.phase = HandoffPhase.CUT

    def ready(self, plan_id: str) -> OwnerLease:
        """Activate the new owner. The old lease ends at F; no live flip."""
        plan = self._handoff(plan_id, HandoffPhase.CUT)
        old = self.lease(plan.shard)
        retired = OwnerLease(
            family=old.family,
            shard=old.shard,
            owner_peer=old.owner_peer,
            lease_epoch=old.lease_epoch,
            not_before=old.not_before,
            not_after=plan.fence,
        )
        fresh = OwnerLease(
            family=self.family,
            shard=plan.shard,
            owner_peer=plan.to_peer,
            lease_epoch=self._epoch + 1,
            not_before=plan.fence,
        )
        self._leases[plan.shard] = fresh
        self._epoch += 1
        self._fence = plan.fence
        if not any(o.peer_id == plan.to_peer for o in self._owners):
            # The new owner joins the caste; if we are at cap the departing
            # owner drops out only when they hold no remaining shards.
            promoted = NodeIdentity(
                node_id=0,
                peer_id=plan.to_peer,
                role=Role.TRAINER,
                region="",
                composers=(0,),
            )
            kept = [o for o in self._owners if o.peer_id != plan.from_peer]
            still_owns = bool(self.shards_of(plan.from_peer))
            if still_owns:
                kept = list(self._owners)
            if len(kept) >= self.cap and not still_owns:
                kept = [o for o in kept if o.peer_id != plan.from_peer]
            if not any(o.peer_id == plan.to_peer for o in kept):
                if len(kept) >= self.cap:
                    kept = kept[: self.cap - 1]
                kept.append(promoted)
            self._owners = tuple(kept)
        plan.phase = HandoffPhase.READY
        del retired  # old lease is implicit in not_after on history; live table is fresh
        return fresh

    def abort(self, plan_id: str) -> None:
        plan = self._handoffs.get(plan_id)
        if plan is None:
            raise OwnershipError(f"unknown handoff {plan_id}")
        if plan.phase is HandoffPhase.READY:
            raise OwnershipError("cannot abort a READY handoff")
        plan.phase = HandoffPhase.ABORTED

    def live_trit_flip_allowed(self) -> bool:
        """Packed ternary has one owner. There is no live dual-write."""
        return False

    def _handoff(self, plan_id: str, expected: HandoffPhase) -> HandoffPlan:
        plan = self._handoffs.get(plan_id)
        if plan is None:
            raise OwnershipError(f"unknown handoff {plan_id}")
        if plan.phase is not expected:
            raise OwnershipError(
                f"handoff {plan_id} is {plan.phase.value}, need {expected.value}"
            )
        return plan

    def _handoffs_open(self) -> bool:
        return any(
            p.phase not in (HandoffPhase.READY, HandoffPhase.ABORTED)
            for p in self._handoffs.values()
        )
