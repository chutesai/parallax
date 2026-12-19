"""Collective rounds on the fabric: contribute, commit, fetch, apply.

This is the trainer-facing surface ``TreeMeanPlane`` already consumes
(``all_reduce_mean``). The bytes travel on the collective plane to a
syncer hub; the hub folds with ``HierarchicalReducer`` and returns a
result that carries ``included_digests``. The caller applies
``mean - own`` when included and ``mean`` (retaining own as error
feedback) when excluded.

Byte-identical retry is the caller's job: pass the same values and
the same digest. The hub will not fold twice.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass

import numpy as np

from mesh.runtime.backbone.aggregate import MergeError
from mesh.runtime.fabric.digest import contrib_digest, inclusion_of
from mesh.runtime.fabric.identity import NodeIdentity, Role
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, Kind
from mesh.runtime.fabric.reduce import CommittedResult, apply_correction
from mesh.runtime.fabric.transport import InProcessFabric, PeerEndpoint, TransportError


class CollectiveError(RuntimeError):
    """A fabric collective could not complete."""


@dataclass(frozen=True)
class ContributeAck:
    round_key: str
    committed: bool
    contributors: int
    included: bool | None
    terminal: bool
    error: str = ""

    @property
    def inclusion(self) -> str:
        if self.terminal and self.included is False:
            return "terminal_excluded"
        if self.included is True:
            return "included"
        if self.included is False:
            return "excluded"
        return "unknown"


def _payload_json(obj: dict) -> bytes:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


def _payload_obj(raw: bytes) -> dict:
    return json.loads(raw.decode())


class FabricCollective:
    """Trainer-side collective. Dial-out only."""

    def __init__(
        self,
        endpoint: PeerEndpoint,
        *,
        composer_id: int,
        deadline_s: float = 30.0,
        poll_s: float = 0.01,
        roster_epoch: int = 1,
    ) -> None:
        if endpoint.identity.role is Role.TRAINER and endpoint.listens:
            raise CollectiveError("trainer collective attached to a listening endpoint")
        self.endpoint = endpoint
        self.composer_id = int(composer_id)
        self.deadline_s = float(deadline_s)
        self.poll_s = float(poll_s)
        self.roster_epoch = int(roster_epoch)
        # Inclusion verdict of the most recent round. Planes run several
        # fragment reduces concurrently on one collective; a plain
        # instance attribute let fragment A read fragment B's verdict.
        # Thread-local wins (the verdict is read on the thread that ran
        # the round); the instance-wide copy is a fallback for observers
        # that never ran a round on their own thread.
        self._inclusion_tls = threading.local()
        self._inclusion_shared: bool | None = None
        self.last_digest: bytes = b""

    @property
    def last_inclusion(self) -> bool | None:
        local = getattr(self._inclusion_tls, "value", None)
        if local is not None:
            return local
        return self._inclusion_shared

    @last_inclusion.setter
    def last_inclusion(self, value: bool | None) -> None:
        self._inclusion_tls.value = value
        self._inclusion_shared = value

    def all_reduce_mean(
        self, values, *, weight: float = 1.0, round_key: str = "r0"
    ) -> np.ndarray:
        """Weighted mean. Returns the committed mean (not the correction)."""
        arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32)).reshape(-1)
        digest = contrib_digest(
            arr.tobytes(), round_key=round_key, composer_id=self.composer_id
        )
        self.last_digest = digest
        ack = self.contribute(
            round_key, arr, weight=weight, digest=digest
        )
        result = self.fetch_result(round_key)
        included = result.includes(digest)
        if ack.included is False:
            included = False
        self.last_inclusion = included
        return result.mean.reshape(np.asarray(values).shape)

    def contribute(
        self,
        round_key: str,
        values,
        *,
        weight: float = 1.0,
        digest: bytes = b"",
    ) -> ContributeAck:
        arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32)).reshape(-1)
        digest_bytes = digest or contrib_digest(
            arr.tobytes(), round_key=round_key, composer_id=self.composer_id
        )
        dest = self._syncer()
        env = Envelope(
            plane=Plane.COLLECTIVE,
            kind=Kind.CONTRIBUTE,
            src_peer=self.endpoint.peer_id,
            dst_peer=dest,
            roster_epoch=self.roster_epoch,
            payload=_payload_json(
                {
                    "round_key": round_key,
                    "composer_id": self.composer_id,
                    "weight": float(weight),
                    "values": arr.tolist(),
                    "region": self.endpoint.identity.region,
                }
            ),
            contrib_digest=digest_bytes,
            idempotency_key=f"{round_key}:{self.composer_id}:{digest_bytes.hex()}",
        )
        self.endpoint.send(env)
        return self._await_ack(round_key, digest_bytes)

    def fetch_result(self, round_key: str) -> CommittedResult:
        dest = self._syncer()
        env = Envelope(
            plane=Plane.COLLECTIVE,
            kind=Kind.FETCH,
            src_peer=self.endpoint.peer_id,
            dst_peer=dest,
            roster_epoch=self.roster_epoch,
            payload=_payload_json({"round_key": round_key}),
        )
        deadline = time.monotonic() + self.deadline_s
        while time.monotonic() < deadline:
            self.endpoint.send(env)
            reply = self._recv_kind(Kind.RESULT, round_key, deadline)
            if reply is None:
                time.sleep(self.poll_s)
                continue
            body = _payload_obj(reply.payload)
            if body.get("error"):
                if body.get("tombstone"):
                    raise MergeError("round is tombstoned; INCLUDED=false terminal=true")
                time.sleep(self.poll_s)
                continue
            mean = np.asarray(body["mean"], dtype=np.float32)
            included = bytes.fromhex(body.get("included_digests") or "")
            return CommittedResult(
                mean=mean,
                weight=float(body.get("weight") or 0.0),
                contributors=tuple(int(c) for c in body.get("contributors") or ()),
                included_digests=included,
                round_key=round_key,
                terminal=bool(body.get("terminal", True)),
            )
        raise CollectiveError(f"result for {round_key} did not arrive in {self.deadline_s}s")

    def heartbeat(self, step: int, extra: dict | None = None) -> None:
        body = {"step": int(step), "peer": self.endpoint.peer_id}
        if extra:
            body.update(extra)
        self.endpoint.publish(
            Envelope(
                plane=Plane.HEARTBEAT,
                kind=Kind.HEARTBEAT,
                src_peer=self.endpoint.peer_id,
                dst_peer="*",
                roster_epoch=self.roster_epoch,
                payload=_payload_json(body),
            )
        )

    def correction(
        self, own, mean, *, included: bool | None = None
    ) -> np.ndarray:
        flag = self.last_inclusion if included is None else included
        if flag is None:
            raise CollectiveError("no inclusion verdict; pass included=")
        return apply_correction(own, mean, included=flag)

    def _syncer(self) -> str:
        preferred = self.endpoint.fabric.preferred_syncer(self.endpoint.peer_id)
        if preferred is None:
            raise TransportError("no syncer is attached to the fabric")
        return preferred

    def _await_ack(self, round_key: str, digest: bytes) -> ContributeAck:
        deadline = time.monotonic() + self.deadline_s
        while time.monotonic() < deadline:
            reply = self._recv_kind(Kind.RESULT, round_key, deadline, ack_only=True)
            if reply is None:
                time.sleep(self.poll_s)
                continue
            body = _payload_obj(reply.payload)
            if body.get("ack") or "included" in body or body.get("error"):
                included = body.get("included")
                if included is not None:
                    included = bool(included)
                elif reply.contrib_digest:
                    included = inclusion_of(
                        digest, bytes.fromhex(body.get("included_digests") or "")
                    ) if body.get("included_digests") else None
                return ContributeAck(
                    round_key=round_key,
                    committed=bool(body.get("committed")),
                    contributors=int(body.get("contributors") or 0),
                    included=included,
                    terminal=bool(body.get("terminal")),
                    error=str(body.get("error") or ""),
                )
        raise CollectiveError(f"contribute ack for {round_key} timed out")

    def _recv_kind(
        self,
        kind: Kind,
        round_key: str,
        deadline: float,
        *,
        ack_only: bool = False,
    ) -> Envelope | None:
        while time.monotonic() < deadline:
            env = self.endpoint.recv(Plane.COLLECTIVE)
            if env is None:
                return None
            if env.kind is not kind:
                continue
            try:
                body = _payload_obj(env.payload)
            except (ValueError, UnicodeDecodeError):
                continue
            if body.get("round_key") != round_key:
                continue
            if ack_only and not (
                body.get("ack") or "included" in body or body.get("error")
            ):
                continue
            return env
        return None
