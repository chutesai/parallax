"""One fabric, two roles, isolated planes.

Trainers attach as dial-out endpoints and cannot listen. Syncers
listen. Evidence cannot HOL a heartbeat: each plane is its own
queue, and ``recv_preferred`` pops the highest-priority plane that
has a message.

``InProcessFabric`` is the complete semantics, used by tests and by
a multi-thread trainer/syncer on one host. ``SidecarTransport`` is
the same interface over the pxp2p control API (TCP+yamux on the
wire). There is no second stack.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field

from mesh.runtime.fabric.identity import NodeIdentity, Role
from mesh.runtime.fabric.listeners import ListenViolation
from mesh.runtime.fabric.planes import PLANE_PRIORITY, Plane
from mesh.runtime.fabric.protocol import Envelope, Kind


class TransportError(RuntimeError):
    """A fabric send or attach violated the role/routing contract."""


@dataclass
class _Inbox:
    planes: dict[Plane, deque] = field(
        default_factory=lambda: defaultdict(deque)
    )
    lock: threading.Lock = field(default_factory=threading.Lock)
    arrived: threading.Condition = field(default_factory=threading.Condition)

    def push(self, envelope: Envelope) -> None:
        with self.arrived:
            self.planes[envelope.plane].append(envelope)
            self.arrived.notify_all()

    def pop(self, plane: Plane | None = None) -> Envelope | None:
        with self.arrived:
            if plane is not None:
                queue = self.planes.get(plane)
                if queue:
                    return queue.popleft()
                return None
            ordered = sorted(
                self.planes,
                key=lambda p: PLANE_PRIORITY.get(p, 0),
                reverse=True,
            )
            for item in ordered:
                queue = self.planes[item]
                if queue:
                    return queue.popleft()
            return None

    def wait(self, timeout: float | None = None) -> Envelope | None:
        with self.arrived:
            if any(self.planes[p] for p in self.planes):
                return self.pop()
            self.arrived.wait(timeout)
            return self.pop()

    def depth(self, plane: Plane | None = None) -> int:
        if plane is not None:
            return len(self.planes.get(plane, ()))
        return sum(len(q) for q in self.planes.values())


class PeerEndpoint:
    """One attached principal. Trainers cannot listen."""

    def __init__(
        self,
        fabric: "InProcessFabric",
        identity: NodeIdentity,
        inbox: _Inbox,
    ) -> None:
        self.fabric = fabric
        self.identity = identity
        self._inbox = inbox
        self._listening = identity.listens

    @property
    def peer_id(self) -> str:
        return self.identity.peer_id

    @property
    def listens(self) -> bool:
        return self._listening

    def listen(self) -> None:
        if self.identity.role is Role.TRAINER:
            raise ListenViolation(
                f"trainer {self.peer_id} cannot listen (INV-2)"
            )
        self._listening = True

    def send(self, envelope: Envelope) -> None:
        if envelope.src_peer != self.peer_id:
            raise TransportError("src_peer must be the sending endpoint")
        self.fabric._deliver(envelope, sender=self)

    def publish(self, envelope: Envelope) -> None:
        if envelope.src_peer != self.peer_id:
            raise TransportError("src_peer must be the sending endpoint")
        self.fabric._publish(envelope, sender=self)

    def recv(self, plane: Plane | None = None) -> Envelope | None:
        return self._inbox.pop(plane)

    def recv_wait(self, timeout: float | None = None) -> Envelope | None:
        return self._inbox.wait(timeout)

    def recv_preferred(self) -> Envelope | None:
        return self._inbox.pop(None)

    def inbox_depth(self, plane: Plane | None = None) -> int:
        return self._inbox.depth(plane)

    def known_syncers(self) -> tuple[str, ...]:
        return self.fabric.syncer_peers()


class InProcessFabric:
    """In-memory libp2p stand-in with the same role and plane rules."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inboxes: dict[str, _Inbox] = {}
        self._identities: dict[str, NodeIdentity] = {}
        self._endpoints: dict[str, PeerEndpoint] = {}
        self._rtt: dict[tuple[str, str], float] = {}

    def attach(self, identity: NodeIdentity) -> PeerEndpoint:
        with self._lock:
            if identity.peer_id in self._endpoints:
                return self._endpoints[identity.peer_id]
            inbox = _Inbox()
            endpoint = PeerEndpoint(self, identity, inbox)
            if identity.role is Role.TRAINER:
                endpoint._listening = False
            self._inboxes[identity.peer_id] = inbox
            self._identities[identity.peer_id] = identity
            self._endpoints[identity.peer_id] = endpoint
            return endpoint

    def detach(self, peer_id: str) -> None:
        with self._lock:
            self._inboxes.pop(peer_id, None)
            self._identities.pop(peer_id, None)
            self._endpoints.pop(peer_id, None)

    def syncer_peers(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sorted(
                    p
                    for p, ident in self._identities.items()
                    if ident.role is Role.SYNCER
                )
            )

    def trainer_peers(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sorted(
                    p
                    for p, ident in self._identities.items()
                    if ident.role is Role.TRAINER
                )
            )

    def record_rtt(self, a: str, b: str, seconds: float) -> None:
        if seconds < 0:
            return
        key = (a, b)
        prior = self._rtt.get(key)
        if prior is None or seconds < prior:
            self._rtt[key] = seconds

    def preferred_syncer(self, trainer_peer: str) -> str | None:
        syncers = self.syncer_peers()
        if not syncers:
            return None
        return min(
            syncers,
            key=lambda s: (self._rtt.get((trainer_peer, s), float("inf")), s),
        )

    def _route_ok(self, sender: PeerEndpoint, dst: str) -> None:
        if sender.identity.role is Role.SYNCER:
            return
        dest = self._identities.get(dst)
        if dest is None:
            raise TransportError(f"unknown peer {dst}")
        syncers = [
            ident
            for ident in self._identities.values()
            if ident.role is Role.SYNCER
        ]
        if dest.role is Role.TRAINER and syncers:
            raise TransportError(
                "trainer may not dial another trainer while a syncer is known"
            )

    def _deliver(self, envelope: Envelope, *, sender: PeerEndpoint) -> None:
        if envelope.kind is Kind.HEARTBEAT and envelope.plane is not Plane.HEARTBEAT:
            raise TransportError("heartbeat kind must travel on the heartbeat plane")
        if envelope.dst_peer in ("", "*", "broadcast"):
            self._publish(envelope, sender=sender)
            return
        with self._lock:
            self._route_ok(sender, envelope.dst_peer)
            inbox = self._inboxes.get(envelope.dst_peer)
        if inbox is None:
            raise TransportError(f"unknown peer {envelope.dst_peer}")
        dest = self._identities[envelope.dst_peer]
        if dest.role is Role.SYNCER and not self._endpoints[envelope.dst_peer].listens:
            raise TransportError(f"syncer {dest.peer_id} is not listening")
        inbox.push(envelope)

    def _publish(self, envelope: Envelope, *, sender: PeerEndpoint) -> None:
        if envelope.kind is Kind.HEARTBEAT and envelope.plane is not Plane.HEARTBEAT:
            raise TransportError("heartbeat kind must travel on the heartbeat plane")
        with self._lock:
            targets = []
            for peer_id, ident in self._identities.items():
                if peer_id == sender.peer_id:
                    continue
                if sender.identity.role is Role.TRAINER:
                    if ident.role is Role.TRAINER:
                        continue
                    if not self._endpoints[peer_id].listens:
                        continue
                targets.append(peer_id)
            inboxes = [(p, self._inboxes[p]) for p in targets]
        for _peer_id, inbox in inboxes:
            inbox.push(envelope)
