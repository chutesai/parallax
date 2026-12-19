"""Syncer-side fabric hub: membership, grants, and collective merge.

A syncer attaches, listens, and pumps. Trainers never run a hub.
Heartbeat messages are drained on their own plane so a multi-megabyte
contribution cannot stall the governor.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field

import numpy as np

from mesh.runtime.backbone.aggregate import (
    ContributionIdentityChanged,
    DuplicateContribution,
    MergeError,
)
from mesh.runtime.fabric.identity import NodeIdentity, Role
from mesh.runtime.fabric.membership import MembershipLog
from mesh.runtime.fabric.ownership import OwnerCaste
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, Kind
from mesh.runtime.fabric.reduce import HierarchicalReducer
from mesh.runtime.fabric.transport import PeerEndpoint


def _obj(raw: bytes) -> dict:
    return json.loads(raw.decode())


def _json(obj: dict) -> bytes:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


@dataclass
class _RoundSlot:
    reducer: HierarchicalReducer
    acks_sent: set = field(default_factory=set)


class FabricHub:
    """One syncer's serving state."""

    def __init__(
        self,
        endpoint: PeerEndpoint,
        *,
        membership: MembershipLog,
        caste: OwnerCaste | None = None,
        auto_commit: bool = True,
        expected: int | None = None,
    ) -> None:
        if endpoint.identity.role is not Role.SYNCER:
            raise ValueError("FabricHub requires a syncer identity")
        if not endpoint.listens:
            endpoint.listen()
        self.endpoint = endpoint
        self.membership = membership
        self.caste = caste
        self.auto_commit = auto_commit
        self.expected = expected
        self._rounds: dict[str, _RoundSlot] = {}
        self._heartbeats: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.metrics = {
            "contributions": 0,
            "duplicates": 0,
            "identity_changed": 0,
            "commits": 0,
            "heartbeats": 0,
            "joins": 0,
            "leaves": 0,
        }

    @property
    def peer_id(self) -> str:
        return self.endpoint.peer_id

    def pump(self, *, max_messages: int = 64) -> int:
        handled = 0
        while handled < max_messages:
            env = self.endpoint.recv_preferred()
            if env is None:
                break
            self.handle(env)
            handled += 1
        return handled

    def handle(self, envelope: Envelope) -> Envelope | None:
        if envelope.plane is Plane.HEARTBEAT or envelope.kind is Kind.HEARTBEAT:
            return self._on_heartbeat(envelope)
        if envelope.kind is Kind.JOIN:
            return self._on_join(envelope)
        if envelope.kind is Kind.LEAVE:
            return self._on_leave(envelope)
        if envelope.kind is Kind.CONTRIBUTE:
            return self._on_contribute(envelope)
        if envelope.kind is Kind.FETCH:
            return self._on_fetch(envelope)
        if envelope.kind is Kind.HANDOFF:
            return self._on_handoff(envelope)
        return None

    def commit(self, round_key: str):
        with self._lock:
            slot = self._rounds.get(round_key)
            if slot is None:
                raise MergeError(f"unknown round {round_key}")
            result = slot.reducer.commit()
            self.metrics["commits"] += 1
            return result

    def reducer(self, round_key: str) -> HierarchicalReducer:
        with self._lock:
            return self._rounds[round_key].reducer

    def last_heartbeat(self, peer_id: str) -> dict | None:
        return self._heartbeats.get(peer_id)

    def _on_heartbeat(self, envelope: Envelope) -> Envelope:
        body = _obj(envelope.payload)
        self._heartbeats[envelope.src_peer] = body
        self.metrics["heartbeats"] += 1
        return envelope

    def _on_join(self, envelope: Envelope) -> Envelope:
        body = _obj(envelope.payload)
        ident = NodeIdentity(
            node_id=int(body["node_id"]),
            peer_id=str(body["peer_id"]),
            role=Role(body["role"]),
            region=str(body.get("region") or ""),
            composers=tuple(int(c) for c in body.get("composers") or ()),
            weight=float(body.get("weight") or 1.0),
        )
        session_id = self.membership.request_join(ident)
        self.metrics["joins"] += 1
        reply = Envelope(
            plane=Plane.MEMBERSHIP,
            kind=Kind.VIEW,
            src_peer=self.peer_id,
            dst_peer=envelope.src_peer,
            roster_epoch=self.membership.view.epoch,
            payload=_json(
                {
                    "session_id": session_id,
                    "visible": self.membership.visible(ident.peer_id),
                    "epoch": self.membership.view.epoch,
                    "fence": self.membership.view.fence,
                }
            ),
        )
        self.endpoint.send(reply)
        return reply

    def _on_leave(self, envelope: Envelope) -> Envelope:
        body = _obj(envelope.payload)
        self.membership.request_leave(str(body["peer_id"]))
        self.metrics["leaves"] += 1
        return envelope

    def _on_contribute(self, envelope: Envelope) -> Envelope:
        body = _obj(envelope.payload)
        round_key = str(body["round_key"])
        values = np.asarray(body["values"], dtype=np.float32)
        composer_id = int(body["composer_id"])
        region = str(body.get("region") or envelope.src_peer)
        with self._lock:
            slot = self._rounds.get(round_key)
            if slot is None:
                slot = _RoundSlot(
                    reducer=HierarchicalReducer(values.size, round_key=round_key)
                )
                self._rounds[round_key] = slot
        included: bool | None = None
        error = ""
        terminal = False
        committed = False
        contributors = 0
        try:
            if slot.reducer.tombstoned:
                included = False
                terminal = True
                error = "round is tombstoned"
            elif slot.reducer.committed is not None:
                included = slot.reducer.inclusion_of(envelope.contrib_digest)
                committed = True
                contributors = len(slot.reducer.committed.contributors)
                error = "round already committed"
                if not included:
                    terminal = True
            else:
                slot.reducer.contribute(
                    region,
                    composer_id,
                    values,
                    weight=float(body.get("weight") or 1.0),
                    digest=envelope.contrib_digest,
                    round_key=round_key,
                )
                self.metrics["contributions"] += 1
                if self.auto_commit and self.expected:
                    n = sum(
                        len(acc.contributors)
                        for acc in slot.reducer._regions.values()
                    )
                    if n >= self.expected:
                        slot.reducer.commit()
                        self.metrics["commits"] += 1
                if slot.reducer.committed is not None:
                    committed = True
                    included = slot.reducer.inclusion_of(envelope.contrib_digest)
                    contributors = len(slot.reducer.committed.contributors)
                else:
                    contributors = sum(
                        len(acc.contributors)
                        for acc in slot.reducer._regions.values()
                    )
        except DuplicateContribution:
            self.metrics["duplicates"] += 1
            included = True
            committed = slot.reducer.committed is not None
            contributors = (
                len(slot.reducer.committed.contributors)
                if slot.reducer.committed is not None
                else sum(len(a.contributors) for a in slot.reducer._regions.values())
            )
        except ContributionIdentityChanged as exc:
            self.metrics["identity_changed"] += 1
            error = str(exc)
        except MergeError as exc:
            error = str(exc)
            if "tombstone" in error:
                included = False
                terminal = True
            elif "already committed" in error:
                included = (
                    slot.reducer.inclusion_of(envelope.contrib_digest)
                    if slot.reducer.committed is not None
                    else False
                )
                committed = slot.reducer.committed is not None
        reply = Envelope(
            plane=Plane.COLLECTIVE,
            kind=Kind.RESULT,
            src_peer=self.peer_id,
            dst_peer=envelope.src_peer,
            roster_epoch=envelope.roster_epoch,
            payload=_json(
                {
                    "round_key": round_key,
                    "ack": True,
                    "committed": committed,
                    "contributors": contributors,
                    "included": included,
                    "terminal": terminal,
                    "error": error,
                    "included_digests": (
                        slot.reducer.committed.included_digests.hex()
                        if slot.reducer.committed is not None
                        else ""
                    ),
                }
            ),
            contrib_digest=envelope.contrib_digest,
        )
        self.endpoint.send(reply)
        return reply

    def _on_fetch(self, envelope: Envelope) -> Envelope:
        body = _obj(envelope.payload)
        round_key = str(body["round_key"])
        with self._lock:
            slot = self._rounds.get(round_key)
        if slot is None:
            payload = {
                "round_key": round_key,
                "error": "unknown round",
                "tombstone": False,
            }
        elif slot.reducer.tombstoned and slot.reducer.committed is None:
            payload = {
                "round_key": round_key,
                "error": "tombstoned",
                "tombstone": True,
            }
        elif slot.reducer.committed is None:
            payload = {"round_key": round_key, "error": "not ready"}
        else:
            result = slot.reducer.committed
            payload = {
                "round_key": round_key,
                "mean": result.mean.astype(np.float32).tolist(),
                "weight": result.weight,
                "contributors": list(result.contributors),
                "included_digests": result.included_digests.hex(),
                "terminal": True,
            }
        reply = Envelope(
            plane=Plane.COLLECTIVE,
            kind=Kind.RESULT,
            src_peer=self.peer_id,
            dst_peer=envelope.src_peer,
            roster_epoch=envelope.roster_epoch,
            payload=_json(payload),
        )
        self.endpoint.send(reply)
        return reply

    def _on_handoff(self, envelope: Envelope) -> Envelope:
        if self.caste is None:
            return envelope
        return envelope
