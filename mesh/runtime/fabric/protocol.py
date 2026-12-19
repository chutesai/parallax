"""Wire envelopes. Protobuf stays the payload codec; this is the fabric header."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

from mesh.runtime.fabric.planes import Plane


class Kind(str, Enum):
    HEARTBEAT = "heartbeat"
    JOIN = "join"
    LEAVE = "leave"
    VIEW = "view"
    CONTRIBUTE = "contribute"
    RESULT = "result"
    FETCH = "fetch"
    EVIDENCE = "evidence"
    STATE = "state"
    HANDOFF = "handoff"
    DISCOVER = "discover"
    PARTIAL = "partial"
    RELAY = "relay"


@dataclass(frozen=True)
class Envelope:
    plane: Plane
    kind: Kind
    src_peer: str
    dst_peer: str
    roster_epoch: int
    payload: bytes
    contrib_digest: bytes = b""
    idempotency_key: str = ""
    # B3+ reply fencing: the SENDING Python process's incarnation. Stamped
    # at the transmission boundary (stamp_identity), never by handlers, so
    # a relayed foreign frame keeps its original identity. Empty = legacy
    # frame from a pre-fencing build (counted, rejected under
    # MESH_FABRIC_REQUIRE_FENCED=1).
    serving_uuid: str = ""
    serving_ts: float = 0.0

    def encode(self) -> bytes:
        head = {
            "plane": self.plane.value,
            "kind": self.kind.value,
            "src": self.src_peer,
            "dst": self.dst_peer,
            "epoch": int(self.roster_epoch),
            "digest": self.contrib_digest.hex(),
            "idem": self.idempotency_key,
            "n": len(self.payload),
        }
        if self.serving_uuid:
            head["srv"] = self.serving_uuid
            head["sts"] = float(self.serving_ts)
        header = json.dumps(head, separators=(",", ":"), sort_keys=True).encode()
        return len(header).to_bytes(4, "little") + header + self.payload

    @classmethod
    def decode(cls, raw: bytes) -> "Envelope":
        if len(raw) < 4:
            raise ValueError("envelope too short")
        n = int.from_bytes(raw[:4], "little")
        header = json.loads(raw[4 : 4 + n].decode())
        payload = raw[4 + n :]
        if int(header["n"]) != len(payload):
            raise ValueError("envelope payload length mismatch")
        digest_hex = header.get("digest") or ""
        return cls(
            plane=Plane(header["plane"]),
            kind=Kind(header["kind"]),
            src_peer=str(header["src"]),
            dst_peer=str(header["dst"]),
            roster_epoch=int(header["epoch"]),
            payload=payload,
            contrib_digest=bytes.fromhex(digest_hex) if digest_hex else b"",
            idempotency_key=str(header.get("idem") or ""),
            serving_uuid=str(header.get("srv") or ""),
            serving_ts=float(header.get("sts") or 0.0),
        )

    def to_gossip(self) -> str:
        """JSON object the sidecar can store without utf8-lossy binary."""
        import base64

        obj = {
            "mesh_env": 1,
            "plane": self.plane.value,
            "kind": self.kind.value,
            "src": self.src_peer,
            "dst": self.dst_peer,
            "epoch": int(self.roster_epoch),
            "digest": self.contrib_digest.hex(),
            "idem": self.idempotency_key,
            "payload_b64": base64.b64encode(self.payload).decode("ascii"),
        }
        if self.serving_uuid:
            obj["srv"] = self.serving_uuid
            obj["sts"] = float(self.serving_ts)
        return json.dumps(obj, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_gossip(cls, raw) -> "Envelope":
        import base64

        if isinstance(raw, (bytes, bytearray)):
            obj = json.loads(bytes(raw).decode())
        elif isinstance(raw, str):
            obj = json.loads(raw)
        else:
            obj = dict(raw)
        payload_b64 = obj.get("payload_b64") or ""
        digest_hex = obj.get("digest") or ""
        return cls(
            plane=Plane(obj["plane"]),
            kind=Kind(obj["kind"]),
            src_peer=str(obj["src"]),
            dst_peer=str(obj["dst"]),
            roster_epoch=int(obj["epoch"]),
            payload=base64.b64decode(payload_b64) if payload_b64 else b"",
            contrib_digest=bytes.fromhex(digest_hex) if digest_hex else b"",
            idempotency_key=str(obj.get("idem") or ""),
            serving_uuid=str(obj.get("srv") or ""),
            serving_ts=float(obj.get("sts") or 0.0),
        )


def stamp_identity(envelope: Envelope) -> Envelope:
    """Stamp this process's serving identity onto an OUTBOUND envelope.

    Only frames with no identity are stamped — a frame received from
    elsewhere and re-transmitted keeps its original sender's incarnation.
    """
    if envelope.serving_uuid:
        return envelope
    from dataclasses import replace

    from mesh.runtime.fabric.serving import serving_identity

    uid, ts = serving_identity()
    return replace(envelope, serving_uuid=uid, serving_ts=ts)
