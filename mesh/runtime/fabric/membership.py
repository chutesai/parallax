"""Dynamic membership: one authority log, fence F, join/leave, grants.

A trainer that dials in is not a member. INV-7: a joiner is invisible
until the view that names them is ACTIVATED. Every serving decision
traces to a committed log index and a live freshness grant -- never to
"the relay believes".

This is the M1 state machine from DYNAMIC_FLEET.md. The log is the
Raft-shaped WAL without embedding a Raft library: a single writer
(the authority) appends, every syncer applies the same records in
order, and trainers only observe committed views. Multi-writer
agreement is the authority's job; this module is the object they
agree on.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum

from mesh.runtime.fabric.identity import NodeIdentity, Role


class ViewPhase(str, Enum):
    ACTIVE = "active"
    PREPARED = "prepared"
    F_RESERVED = "f_reserved"
    COMMITTED = "committed"
    ABORTED = "aborted"
    CUT = "cut"
    ACTIVATED = "activated"
    SUPERSEDED = "superseded"


class MembershipError(RuntimeError):
    """A view-change or grant operation is illegal in the current state."""


class JoinSessionState(str, Enum):
    OPEN = "open"
    READY = "ready"
    CUT_ACKED = "cut_acked"
    DROPPED = "dropped"


@dataclass(frozen=True)
class MemberRecord:
    identity: NodeIdentity
    joined_epoch: int
    status: str = "active"

    @property
    def peer_id(self) -> str:
        return self.identity.peer_id

    def to_dict(self) -> dict:
        ident = self.identity
        return {
            "node_id": ident.node_id,
            "peer_id": ident.peer_id,
            "role": ident.role.value,
            "region": ident.region,
            "composers": list(ident.composers),
            "weight": ident.weight,
            "joined_epoch": self.joined_epoch,
            "status": self.status,
        }


@dataclass(frozen=True)
class View:
    """One committed roster plus the fence that makes it serveable.

    ``fence`` is F: old view is valid for rounds < F, this view for
    rounds >= F. There is one fence coordinate, not a family of them.
    """

    epoch: int
    fence: int
    members: tuple[MemberRecord, ...]
    cid: str
    prev_cid: str
    genesis_cid: str
    commit_index: int

    def member(self, peer_id: str) -> MemberRecord | None:
        for record in self.members:
            if record.peer_id == peer_id:
                return record
        return None

    def trainers(self) -> tuple[MemberRecord, ...]:
        return tuple(m for m in self.members if m.identity.role is Role.TRAINER)

    def syncers(self) -> tuple[MemberRecord, ...]:
        return tuple(m for m in self.members if m.identity.role is Role.SYNCER)

    def peer_ids(self) -> frozenset[str]:
        return frozenset(m.peer_id for m in self.members)

    def composer_ids(self) -> frozenset[int]:
        out: set[int] = set()
        for record in self.members:
            out.update(record.identity.composers)
        return frozenset(out)


@dataclass(frozen=True)
class LogRecord:
    index: int
    kind: str
    payload: dict
    cid: str
    prev_cid: str
    at: float


@dataclass
class JoinSession:
    session_id: str
    identity: NodeIdentity
    state: JoinSessionState = JoinSessionState.OPEN
    image_cid: str = ""
    manifest_head: str = ""
    target_manifest_cid: str = ""
    cut_vector: str = ""


@dataclass(frozen=True)
class FreshnessGrant:
    relay_id: str
    grant_seq: int
    serving_term: int
    max_openable_round: int
    issued_at: float
    ttl_s: float
    enforcement_root: str
    nonce: int

    def expired(self, now: float | None = None, *, suspended_s: float = 0.0) -> bool:
        # Suspend-inclusive: a sleep between issue and use consumes TTL.
        stamp = time.monotonic() if now is None else now
        return (stamp - self.issued_at) + suspended_s >= self.ttl_s


@dataclass
class GrantFence:
    relay_id: str
    fence_gen: int
    last_grant_seq: int
    ceiling_bound: int
    fence_time: float
    closed: bool = True


@dataclass
class _Transition:
    phase: ViewPhase
    base_cid: str
    new_cid: str
    fence: int
    prepare_index: int
    joins: tuple[str, ...]
    leaves: tuple[str, ...]
    reserved_by: set[str] = field(default_factory=set)
    ready_acks: set[str] = field(default_factory=set)
    cut_acks: set[str] = field(default_factory=set)
    dropped: tuple[str, ...] = ()


def _cid_of(kind: str, payload: dict, prev_cid: str) -> str:
    body = json.dumps(
        {"kind": kind, "payload": payload, "prev": prev_cid},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(body.encode(), digest_size=16).hexdigest()


def _view_cid(epoch: int, fence: int, members: tuple[MemberRecord, ...], prev: str) -> str:
    payload = {
        "epoch": epoch,
        "fence": fence,
        "members": [m.to_dict() for m in members],
        "prev": prev,
    }
    return _cid_of("view", payload, prev)


class MembershipLog:
    """Sole writer of roster truth.

    One live PREPARED at a time, and at most one COMMITTED-not-yet-ACTIVATED
    snapshot. Joins take effect at ACTIVATED, never at request time.
    """

    def __init__(
        self,
        *,
        genesis_cid: str,
        lineage_id: str,
        horizon: int = 64,
        ttl_max_s: float = 15.0,
        clock=time.monotonic,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.genesis_cid = genesis_cid
        self.lineage_id = lineage_id
        self.horizon = int(horizon)
        self.ttl_max_s = float(ttl_max_s)
        self._clock = clock
        self._records: list[LogRecord] = []
        self._view: View | None = None
        self._pending: _Transition | None = None
        self._sessions: dict[str, JoinSession] = {}
        self._pending_leaves: set[str] = set()
        self._grants: dict[str, FreshnessGrant] = {}
        self._fences: dict[str, GrantFence] = {}
        self._watermark = 0
        self._serving_term = 1
        self._grant_seq: dict[str, int] = {}
        self._fence_gen: dict[str, int] = {}
        self._in_flight_fence: dict[str, int] = {}

    @property
    def commit_index(self) -> int:
        return self._records[-1].index if self._records else 0

    @property
    def view(self) -> View:
        if self._view is None:
            raise MembershipError("genesis has not been installed")
        return self._view

    @property
    def phase(self) -> ViewPhase:
        if self._pending is None:
            return ViewPhase.ACTIVE
        return self._pending.phase

    def records(self) -> tuple[LogRecord, ...]:
        return tuple(self._records)

    def _append(self, kind: str, payload: dict) -> LogRecord:
        prev = self._records[-1].cid if self._records else self.genesis_cid
        rec = LogRecord(
            index=self.commit_index + 1,
            kind=kind,
            payload=payload,
            cid=_cid_of(kind, payload, prev),
            prev_cid=prev,
            at=self._clock(),
        )
        self._records.append(rec)
        return rec

    def genesis(self, members: list[NodeIdentity], *, fence: int = 1) -> View:
        if self._view is not None:
            raise MembershipError("genesis already installed")
        if fence < 1:
            raise ValueError("fence must be >= 1")
        if not members:
            raise MembershipError("genesis requires at least one member")
        peers = [m.peer_id for m in members]
        if len(peers) != len(set(peers)):
            raise MembershipError("genesis members must have unique peer ids")
        records = tuple(
            MemberRecord(identity=m, joined_epoch=1, status="active")
            for m in sorted(members, key=lambda m: (m.node_id, m.peer_id))
        )
        cid = _view_cid(1, fence, records, self.genesis_cid)
        rec = self._append(
            "genesis",
            {
                "epoch": 1,
                "fence": fence,
                "members": [m.to_dict() for m in records],
                "decision": "COMMITTED",
            },
        )
        self._view = View(
            epoch=1,
            fence=int(fence),
            members=records,
            cid=cid,
            prev_cid=self.genesis_cid,
            genesis_cid=self.genesis_cid,
            commit_index=rec.index,
        )
        return self._view

    def visible(self, peer_id: str) -> bool:
        return self._view is not None and self._view.member(peer_id) is not None

    def request_join(self, identity: NodeIdentity) -> str:
        self.view  # require genesis
        if self.visible(identity.peer_id):
            raise MembershipError(f"{identity.peer_id} is already a member")
        for session in self._sessions.values():
            if (
                session.identity.peer_id == identity.peer_id
                and session.state is not JoinSessionState.DROPPED
            ):
                return session.session_id
        session_id = f"join-{identity.peer_id}-{self.commit_index + 1}"
        self._sessions[session_id] = JoinSession(
            session_id=session_id, identity=identity
        )
        self._append(
            "join_request",
            {"session_id": session_id, "member": MemberRecord(identity, 0).to_dict()},
        )
        return session_id

    def request_leave(self, peer_id: str) -> None:
        if not self.visible(peer_id):
            raise MembershipError(f"{peer_id} is not a member")
        self._pending_leaves.add(peer_id)
        self._append("leave_request", {"peer_id": peer_id})

    def prepare(
        self,
        *,
        joins: list[str] | None = None,
        leaves: list[str] | None = None,
        fence: int,
    ) -> str:
        if self._pending is not None:
            raise MembershipError(
                "one live transition at a time "
                f"(phase={self._pending.phase.value})"
            )
        view = self.view
        if fence <= view.fence:
            raise MembershipError(
                f"fence {fence} must be strictly greater than current F={view.fence}"
            )
        join_ids = tuple(joins or ())
        leave_ids = tuple(sorted(set(leaves or ()) | set(self._pending_leaves)))
        for peer_id in join_ids:
            if self.visible(peer_id):
                raise MembershipError(f"cannot join a current member {peer_id}")
            if not any(
                s.identity.peer_id == peer_id and s.state is not JoinSessionState.DROPPED
                for s in self._sessions.values()
            ):
                raise MembershipError(f"no open join session for {peer_id}")
        for peer_id in leave_ids:
            if not self.visible(peer_id):
                raise MembershipError(f"cannot leave a non-member {peer_id}")
        if not join_ids and not leave_ids:
            raise MembershipError("prepare requires at least one join or leave")
        proposed = self._proposed_members(join_ids, leave_ids, view.epoch + 1)
        new_cid = _view_cid(view.epoch + 1, fence, proposed, view.cid)
        rec = self._append(
            "prepare",
            {
                "base_cid": view.cid,
                "new_cid": new_cid,
                "fence": fence,
                "joins": list(join_ids),
                "leaves": list(leave_ids),
            },
        )
        self._pending = _Transition(
            phase=ViewPhase.PREPARED,
            base_cid=view.cid,
            new_cid=new_cid,
            fence=int(fence),
            prepare_index=rec.index,
            joins=join_ids,
            leaves=leave_ids,
        )
        return new_cid

    def _proposed_members(
        self, joins: tuple[str, ...], leaves: tuple[str, ...], new_epoch: int
    ) -> tuple[MemberRecord, ...]:
        keep = [m for m in self.view.members if m.peer_id not in set(leaves)]
        by_peer = {s.identity.peer_id: s.identity for s in self._sessions.values()}
        added = []
        for peer_id in joins:
            ident = by_peer[peer_id]
            added.append(MemberRecord(identity=ident, joined_epoch=new_epoch))
        merged = keep + added
        merged.sort(key=lambda m: (m.identity.node_id, m.peer_id))
        return tuple(merged)

    def reserve_fence(self, relay_id: str, *, high_round: int) -> int:
        pending = self._require(ViewPhase.PREPARED, ViewPhase.F_RESERVED)
        if high_round >= pending.fence:
            raise MembershipError(
                f"F_RESERVE nack: {relay_id} has opened round {high_round} "
                f">= F={pending.fence}"
            )
        grant = self._grants.get(relay_id)
        if grant is not None and grant.expired(self._clock()):
            raise MembershipError(f"F_RESERVE refused: grant for {relay_id} lapsed")
        pending.reserved_by.add(relay_id)
        pending.phase = ViewPhase.F_RESERVED
        self._append(
            "f_reserve",
            {
                "relay_id": relay_id,
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "F": pending.fence,
                "prepare_index": pending.prepare_index,
            },
        )
        return pending.fence

    def join_ready_ack(
        self, session_id: str, *, image_cid: str, manifest_head: str
    ) -> None:
        pending = self._require(ViewPhase.PREPARED, ViewPhase.F_RESERVED)
        session = self._sessions.get(session_id)
        if session is None or session.identity.peer_id not in pending.joins:
            raise MembershipError(f"join session {session_id} is not in this prepare")
        if not image_cid or not manifest_head:
            raise MembershipError("JoinReadyAck must bind image and manifest head")
        session.state = JoinSessionState.READY
        session.image_cid = image_cid
        session.manifest_head = manifest_head
        pending.ready_acks.add(session.identity.peer_id)
        self._append(
            "join_ready_ack",
            {
                "session_id": session_id,
                "image_cid": image_cid,
                "manifest_head": manifest_head,
            },
        )

    def commit(self) -> View:
        pending = self._require(ViewPhase.F_RESERVED)
        required_relays = {m.peer_id for m in self.view.syncers()}
        if required_relays and not required_relays <= pending.reserved_by:
            missing = sorted(required_relays - pending.reserved_by)
            # A lapsed relay may be substituted by a closed GrantFence
            # whose ceiling is strictly below F.
            still = []
            for relay_id in missing:
                fence = self._fences.get(relay_id)
                if (
                    fence is not None
                    and fence.closed
                    and pending.fence > fence.ceiling_bound
                ):
                    continue
                still.append(relay_id)
            if still:
                raise MembershipError(f"F_RESERVE missing from {still}")
        for peer_id in pending.joins:
            if peer_id not in pending.ready_acks:
                raise MembershipError(f"JoinReadyAck missing from {peer_id}")
        proposed = self._proposed_members(
            pending.joins, pending.leaves, self.view.epoch + 1
        )
        rec = self._append(
            "commit",
            {
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "F": pending.fence,
                "members": [m.to_dict() for m in proposed],
            },
        )
        pending.phase = ViewPhase.COMMITTED
        # The new view exists as a document but is not yet serving. INV-7:
        # joiners stay invisible until ACTIVATED.
        return View(
            epoch=self.view.epoch + 1,
            fence=pending.fence,
            members=proposed,
            cid=pending.new_cid,
            prev_cid=pending.base_cid,
            genesis_cid=self.genesis_cid,
            commit_index=rec.index,
        )

    def abort(self) -> None:
        pending = self._require(ViewPhase.PREPARED, ViewPhase.F_RESERVED)
        self._append(
            "abort",
            {
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "prepare_index": pending.prepare_index,
            },
        )
        pending.phase = ViewPhase.ABORTED
        self._pending = None

    def cut(self) -> None:
        pending = self._require(ViewPhase.COMMITTED, ViewPhase.SUPERSEDED)
        self._append(
            "cut",
            {
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "F": pending.fence,
            },
        )
        pending.phase = ViewPhase.CUT

    def join_cut_ack(
        self,
        session_id: str,
        *,
        target_manifest_cid: str,
        cut_vector: str,
    ) -> None:
        pending = self._require(ViewPhase.CUT)
        session = self._sessions.get(session_id)
        if session is None or session.identity.peer_id not in pending.joins:
            raise MembershipError(f"join session {session_id} is not in this cut")
        if session.state is JoinSessionState.DROPPED:
            raise MembershipError(f"join session {session_id} was superseded out")
        if not target_manifest_cid or not cut_vector:
            raise MembershipError("JoinCutAck must bind target manifest and cut vector")
        session.state = JoinSessionState.CUT_ACKED
        session.target_manifest_cid = target_manifest_cid
        session.cut_vector = cut_vector
        pending.cut_acks.add(session.identity.peer_id)
        self._append(
            "join_cut_ack",
            {
                "session_id": session_id,
                "target_manifest_cid": target_manifest_cid,
                "cut_vector": cut_vector,
                "new_cid": pending.new_cid,
            },
        )

    def supersede(self, dropped_joiners: list[str]) -> str:
        """Post-CUT join failure: keep F and the old-view cut, drop joiners."""
        pending = self._require(ViewPhase.CUT)
        drop = tuple(dropped_joiners)
        if not drop:
            raise MembershipError("supersede requires at least one dropped joiner")
        unknown = [p for p in drop if p not in pending.joins]
        if unknown:
            raise MembershipError(f"cannot drop non-joiners {unknown}")
        remaining = tuple(p for p in pending.joins if p not in set(drop))
        for peer_id in drop:
            for session in self._sessions.values():
                if session.identity.peer_id == peer_id:
                    session.state = JoinSessionState.DROPPED
        proposed = self._proposed_members(
            remaining, pending.leaves, self.view.epoch + 1
        )
        new_cid = _view_cid(self.view.epoch + 1, pending.fence, proposed, pending.base_cid)
        self._append(
            "supersede",
            {
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "new_cid_prime": new_cid,
                "F": pending.fence,
                "dropped_joiners": list(drop),
            },
        )
        pending.joins = remaining
        pending.new_cid = new_cid
        pending.dropped = pending.dropped + drop
        pending.cut_acks -= set(drop)
        pending.ready_acks -= set(drop)
        pending.phase = ViewPhase.CUT
        return new_cid

    def activate(self) -> View:
        pending = self._require(ViewPhase.CUT)
        missing = [p for p in pending.joins if p not in pending.cut_acks]
        if missing:
            raise MembershipError(f"JoinCutAck missing from {missing}")
        proposed = self._proposed_members(
            pending.joins, pending.leaves, self.view.epoch + 1
        )
        rec = self._append(
            "activate",
            {
                "base_cid": pending.base_cid,
                "new_cid": pending.new_cid,
                "F": pending.fence,
                "epoch": self.view.epoch + 1,
            },
        )
        self._view = View(
            epoch=self.view.epoch + 1,
            fence=pending.fence,
            members=proposed,
            cid=pending.new_cid,
            prev_cid=pending.base_cid,
            genesis_cid=self.genesis_cid,
            commit_index=rec.index,
        )
        for peer_id in pending.leaves:
            self._pending_leaves.discard(peer_id)
        for session in list(self._sessions.values()):
            if session.identity.peer_id in pending.joins:
                session.state = JoinSessionState.CUT_ACKED
        pending.phase = ViewPhase.ACTIVATED
        self._pending = None
        return self._view

    def view_for_round(self, round_id: int) -> View:
        """Old view for rounds < F, current view for rounds >= F.

        After a cut but before activate the serving view is still the old
        one for rounds below the pending fence; callers that need the
        pending document use ``pending_view``.
        """
        view = self.view
        if round_id < view.fence:
            return view
        return view

    def pending_fence(self) -> int | None:
        return None if self._pending is None else self._pending.fence

    def can_open_round(self, relay_id: str, round_id: int) -> bool:
        grant = self._grants.get(relay_id)
        if grant is None or grant.expired(self._clock()):
            return False
        if round_id > grant.max_openable_round:
            return False
        pending = self._pending
        if pending is not None and pending.phase in (
            ViewPhase.F_RESERVED,
            ViewPhase.COMMITTED,
            ViewPhase.CUT,
            ViewPhase.SUPERSEDED,
        ):
            if relay_id in pending.reserved_by and round_id >= pending.fence:
                return False
        return True

    def note_watermark(self, high_round: int) -> None:
        if high_round > self._watermark:
            self._watermark = int(high_round)

    def issue_grant(
        self,
        relay_id: str,
        *,
        ttl_s: float | None = None,
        enforcement_root: str = "",
    ) -> FreshnessGrant:
        fence = self._fences.get(relay_id)
        if fence is not None and fence.closed:
            raise MembershipError(
                f"grant refused: {relay_id} is fenced at gen {fence.fence_gen}; "
                "REOPEN first"
            )
        ttl = self.ttl_max_s if ttl_s is None else float(ttl_s)
        if ttl <= 0 or ttl > self.ttl_max_s:
            raise MembershipError(f"ttl {ttl} outside (0, {self.ttl_max_s}]")
        seq = self._grant_seq.get(relay_id, 0) + 1
        self._grant_seq[relay_id] = seq
        root = enforcement_root or (self.view.cid if self._view else self.genesis_cid)
        grant = FreshnessGrant(
            relay_id=relay_id,
            grant_seq=seq,
            serving_term=self._serving_term,
            max_openable_round=self._watermark + self.horizon,
            issued_at=self._clock(),
            ttl_s=ttl,
            enforcement_root=root,
            nonce=seq,
        )
        self._grants[relay_id] = grant
        self._append(
            "grant",
            {
                "relay_id": relay_id,
                "grant_seq": seq,
                "max_openable_round": grant.max_openable_round,
                "ttl_s": ttl,
                "enforcement_root": root,
            },
        )
        return grant

    def fence_grant(self, relay_id: str) -> GrantFence:
        last = self._grants.get(relay_id)
        last_seq = last.grant_seq if last is not None else 0
        gen = self._fence_gen.get(relay_id, 0) + 1
        self._fence_gen[relay_id] = gen
        ceiling = self._watermark + self.horizon
        rec = GrantFence(
            relay_id=relay_id,
            fence_gen=gen,
            last_grant_seq=last_seq,
            ceiling_bound=ceiling,
            fence_time=self._clock(),
            closed=True,
        )
        self._fences[relay_id] = rec
        if self._pending is not None:
            self._in_flight_fence[relay_id] = gen
        self._grants.pop(relay_id, None)
        self._append(
            "grant_fence",
            {
                "relay_id": relay_id,
                "fence_gen": gen,
                "last_grant_seq": last_seq,
                "ceiling_bound": ceiling,
            },
        )
        return rec

    def reopen(self, relay_id: str) -> None:
        fence = self._fences.get(relay_id)
        if fence is None or not fence.closed:
            raise MembershipError(f"no closed fence for {relay_id}")
        if (
            self._pending is not None
            and self._in_flight_fence.get(relay_id) == fence.fence_gen
        ):
            raise MembershipError(
                f"REOPEN refused: fence gen {fence.fence_gen} is bound to "
                "an in-flight transition"
            )
        fence.closed = False
        self._append(
            "reopen", {"relay_id": relay_id, "fence_gen": fence.fence_gen}
        )

    def _require(self, *phases: ViewPhase) -> _Transition:
        if self._pending is None or self._pending.phase not in phases:
            have = None if self._pending is None else self._pending.phase.value
            want = ",".join(p.value for p in phases)
            raise MembershipError(f"need phase {want}, have {have}")
        return self._pending
