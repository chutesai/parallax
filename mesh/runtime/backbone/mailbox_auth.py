"""Caller authentication for the relay mailbox ``Poll`` call.

``Poll`` reads a composer's mailbox and, through ``ack_through``, deletes rows
from it.  Without a caller check any client that can reach a relay can read
and acknowledge (destroy) another composer's mailbox, including an expert
owner's un-folded evidence.

When the sealed expert profile selects it (``MESH_EVL_POLL_AUTH`` = ``1`` in
the sealed ``expert_lane_config`` map; never a process environment variable)
every ``Poll`` of a composer mailbox must carry, as request metadata, a
statement signed by the mailbox owner's Ed25519 key that names the run, the
mailbox, the cursor and the acknowledgement of exactly this request.  The
relay then decides whether that key owns the mailbox:

* a learner: the statement carries its relay-vouched session proof (the same
  proof it attaches to evidence deliveries); the proof must verify for the
  signing key and the mailbox id must be the id derived from that key or lie
  inside the composer range its live session was leased;
* a trusted expert owner host: the validator-signed owner host map names the
  signing key as the holder of that owner slot;
* a member of the existing tier: the admitted member row whose composer range
  contains the mailbox id carries the signing key.

At defaults (switch absent) nothing here runs.
"""
from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.wire import cbor

POLL_AUTH_METADATA_KEY = "mesh-mailbox-poll-auth-bin"


def run_object_is_public(run_object: Any) -> bool:
    """True for a sealed run object of a run that is open to the public: it seals open admission
    or a relay policy.  The ONE definition: the relay (``BackboneServicer._public_run_sealed``)
    and the client (which signs its Polls on such a run) both ask here, so the two sides of the
    Poll caller check cannot disagree about which runs need the statement."""
    if not isinstance(run_object, dict):
        return False
    if isinstance(run_object.get("relay_tier_policy"), dict):
        return True
    from mesh.control import open_admission as _OA

    try:
        return bool(_OA.is_enabled(run_object))
    except Exception:  # noqa: BLE001 - an unreadable admission section is not a private run
        return True
DOMAIN_MAILBOX_POLL = b"mesh/expert/mailbox-poll/v1\x00"
MAX_AUTH_BYTES = 64 * 1024
DEFAULT_MAX_AGE_MS = 120_000
# A Register statement is a Poll statement for a cursor no mailbox reaches, so
# a captured one is useless as a Poll (it reads nothing and acknowledges nothing).
REGISTER_CURSOR = (1 << 63) - 1
# A Barrier call carries the same statement with this cursor and, as ``ack_through``,
# ``barrier_binding(barrier_key, value)``: the statement is for that barrier and value.
BARRIER_CURSOR = (1 << 63) - 2


def barrier_binding(barrier_key: str, value: bytes) -> int:
    """56 bits of a digest of the barrier name and the caller's value."""
    name = str(barrier_key).encode("utf-8", "replace")
    # the name's length goes in: ("a", b"\x00b") and ("a\x00", b"b") are two different barriers
    h = hashlib.sha256(b"mesh-barrier-v2\x00" + len(name).to_bytes(8, "big") + name + bytes(value or b""))
    return int.from_bytes(h.digest()[:7], "big")
DEFAULT_MAX_SKEW_MS = 5_000

_BODY_KEYS = frozenset({
    "v", "run_id", "composer_id", "cursor", "ack_through", "signed_at_ms",
    "node_pubkey", "participant_id", "incarnation", "proof_digest",
})


class MailboxAuthError(Exception):
    """The Poll caller did not prove it owns the mailbox. ``reason`` is counted."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = str(reason)


def sign_mailbox_poll_auth(
    *,
    run_id: str,
    composer_id: int,
    cursor: int,
    ack_through: int,
    seed: bytes,
    participant_id: str = "",
    incarnation: int = 0,
    learner_proof: bytes = b"",
    signed_at_ms: int | None = None,
) -> bytes:
    """Sign one Poll request with the mailbox owner's key."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("mailbox poll auth needs a 32-byte signing seed")
    sk = SigningKey(bytes(seed))
    proof = bytes(learner_proof or b"")
    body = {
        "v": 1,
        "run_id": str(run_id),
        "composer_id": int(composer_id),
        "cursor": int(cursor),
        "ack_through": int(ack_through),
        "signed_at_ms": int(time.time() * 1000) if signed_at_ms is None else int(signed_at_ms),
        "node_pubkey": bytes(sk.verify_key),
        "participant_id": str(participant_id or ""),
        "incarnation": int(incarnation or 0),
        "proof_digest": hashlib.sha256(proof).digest() if proof else b"",
    }
    sig = sk.sign(DOMAIN_MAILBOX_POLL + cbor.encode(body)).signature
    return cbor.encode({"v": 1, "body": body, "sig": bytes(sig), "learner_proof": proof})


def verify_mailbox_poll_auth(
    auth_bytes: bytes | None,
    *,
    run_id: str,
    composer_id: int,
    cursor: int,
    ack_through: int,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    max_skew_ms: int = DEFAULT_MAX_SKEW_MS,
) -> dict[str, Any]:
    """Check the signature and that the statement is for exactly this request.

    Returns the verified body plus ``learner_proof`` and ``sig``.  Whether the
    signing key owns the mailbox is decided by the caller.
    """
    if not isinstance(auth_bytes, (bytes, bytearray)) or not auth_bytes:
        raise MailboxAuthError("missing_auth")
    if len(auth_bytes) > MAX_AUTH_BYTES:
        raise MailboxAuthError("malformed_auth", "oversized")
    try:
        obj = cbor.decode(bytes(auth_bytes))
    except Exception as exc:  # noqa: BLE001
        raise MailboxAuthError("malformed_auth", repr(exc)) from None
    if type(obj) is not dict or set(obj) != {"v", "body", "sig", "learner_proof"} or obj["v"] != 1:
        raise MailboxAuthError("malformed_auth", "envelope")
    body, sig, proof = obj["body"], obj["sig"], obj["learner_proof"]
    if (
        type(body) is not dict
        or set(body) != _BODY_KEYS
        or body["v"] != 1
        or type(sig) is not bytes
        or len(sig) != 64
        or type(proof) is not bytes
        or type(body["node_pubkey"]) is not bytes
        or len(body["node_pubkey"]) != 32
        or type(body["composer_id"]) is not int
        or type(body["cursor"]) is not int
        or type(body["ack_through"]) is not int
        or type(body["signed_at_ms"]) is not int
        or type(body["participant_id"]) is not str
        or type(body["incarnation"]) is not int
        or type(body["proof_digest"]) is not bytes
    ):
        raise MailboxAuthError("malformed_auth", "body")
    try:
        VerifyKey(body["node_pubkey"]).verify(DOMAIN_MAILBOX_POLL + cbor.encode(body), sig)
    except (BadSignatureError, Exception):  # noqa: BLE001
        raise MailboxAuthError("bad_signature") from None
    if body["run_id"] != str(run_id):
        raise MailboxAuthError("wrong_request", "run_id")
    if body["composer_id"] != int(composer_id):
        raise MailboxAuthError("wrong_request", "composer_id")
    if body["cursor"] != int(cursor) or body["ack_through"] != int(ack_through):
        raise MailboxAuthError("wrong_request", "cursor or ack_through")
    if proof and body["proof_digest"] != hashlib.sha256(proof).digest():
        raise MailboxAuthError("wrong_request", "proof_digest")
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if body["signed_at_ms"] > now + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "signed in the future")
    if now - body["signed_at_ms"] > int(max_age_ms) + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "too old")
    out = dict(body)
    out["learner_proof"] = proof
    out["sig"] = sig
    return out


DOMAIN_MEMBER_DELIVER = b"mesh/expert/member-deliver/v1\x00"
_MEMBER_DELIVER_BODY_KEYS = frozenset({
    "v", "run_id", "composer_id", "dest_composer", "idempotency_key", "payload_digest",
    "signed_at_ms", "node_pubkey",
})


def sign_member_deliver_auth(
    *,
    run_id: str,
    composer_id: int,
    dest_composer: int,
    idempotency_key: str,
    payload_digest: bytes,
    seed: bytes,
    signed_at_ms: int | None = None,
) -> bytes:
    """A member of the existing tier signs one evidence delivery with its node key.

    The relay is trusted to be available, not to say who wrote an update: a
    delivery that names a member's composer id carries that member's signature
    over the run, the named id, the destination, the idempotency key and the
    digest of the body.  The relay checks the key against the member's admitted
    row in the control store.
    """
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("member delivery auth needs a 32-byte signing seed")
    if not isinstance(payload_digest, (bytes, bytearray)) or len(payload_digest) != 32:
        raise ValueError("payload_digest must be 32 bytes")
    sk = SigningKey(bytes(seed))
    body = {
        "v": 1,
        "run_id": str(run_id),
        "composer_id": int(composer_id),
        "dest_composer": int(dest_composer),
        "idempotency_key": str(idempotency_key),
        "payload_digest": bytes(payload_digest),
        "signed_at_ms": int(time.time() * 1000) if signed_at_ms is None else int(signed_at_ms),
        "node_pubkey": bytes(sk.verify_key),
    }
    sig = sk.sign(DOMAIN_MEMBER_DELIVER + cbor.encode(body)).signature
    return cbor.encode({"v": 1, "member_deliver": 1, "body": body, "sig": bytes(sig)})


def peek_delivery_auth(auth_bytes: bytes | None) -> tuple[str, bytes | None]:
    """What kind of author statement a delivery carries and the body digest it
    claims: ``("member", digest)``, ``("learner", digest)`` or ``("", None)``.

    Nothing here is trusted: the caller verifies the statement next.  The
    decode is bounded by ``MAX_AUTH_BYTES``.
    """
    if not isinstance(auth_bytes, (bytes, bytearray)) or not (0 < len(auth_bytes) <= MAX_AUTH_BYTES):
        return "", None
    try:
        obj = cbor.decode(bytes(auth_bytes))
    except Exception:  # noqa: BLE001
        return "", None
    if type(obj) is not dict or type(obj.get("body")) is not dict:
        return "", None
    digest = obj["body"].get("payload_digest")
    if type(digest) is not bytes or len(digest) != 32:
        return "", None
    return ("member" if "member_deliver" in obj else "learner"), digest


def verify_member_deliver_auth(
    auth_bytes: bytes | None,
    *,
    run_id: str,
    composer_id: int,
    dest_composer: int,
    idempotency_key: str,
    payload_digest: bytes,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    max_skew_ms: int = DEFAULT_MAX_SKEW_MS,
) -> dict[str, Any]:
    """Check the signature and that the statement is for exactly this delivery.

    Returns the verified body.  Whether the signing key is the member that
    holds ``composer_id`` is decided by the caller against the control store.
    """
    if not isinstance(auth_bytes, (bytes, bytearray)) or not auth_bytes:
        raise MailboxAuthError("missing_auth")
    if len(auth_bytes) > MAX_AUTH_BYTES:
        raise MailboxAuthError("malformed_auth", "oversized")
    try:
        obj = cbor.decode(bytes(auth_bytes))
    except Exception as exc:  # noqa: BLE001
        raise MailboxAuthError("malformed_auth", repr(exc)) from None
    if type(obj) is not dict or set(obj) != {"v", "member_deliver", "body", "sig"} or obj["v"] != 1 or obj["member_deliver"] != 1:
        raise MailboxAuthError("malformed_auth", "envelope")
    body, sig = obj["body"], obj["sig"]
    if (
        type(body) is not dict
        or set(body) != _MEMBER_DELIVER_BODY_KEYS
        or body["v"] != 1
        or type(sig) is not bytes
        or len(sig) != 64
        or type(body["node_pubkey"]) is not bytes
        or len(body["node_pubkey"]) != 32
        or type(body["run_id"]) is not str
        or type(body["composer_id"]) is not int
        or type(body["dest_composer"]) is not int
        or type(body["idempotency_key"]) is not str
        or type(body["payload_digest"]) is not bytes
        or len(body["payload_digest"]) != 32
        or type(body["signed_at_ms"]) is not int
    ):
        raise MailboxAuthError("malformed_auth", "body")
    try:
        VerifyKey(body["node_pubkey"]).verify(DOMAIN_MEMBER_DELIVER + cbor.encode(body), sig)
    except (BadSignatureError, Exception):  # noqa: BLE001
        raise MailboxAuthError("bad_signature") from None
    if body["run_id"] != str(run_id):
        raise MailboxAuthError("wrong_request", "run_id")
    if body["composer_id"] != int(composer_id):
        raise MailboxAuthError("wrong_request", "composer_id")
    if body["dest_composer"] != int(dest_composer):
        raise MailboxAuthError("wrong_request", "dest_composer")
    if body["idempotency_key"] != str(idempotency_key):
        raise MailboxAuthError("wrong_request", "idempotency_key")
    if body["payload_digest"] != bytes(payload_digest):
        raise MailboxAuthError("wrong_request", "payload_digest")
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if body["signed_at_ms"] > now + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "signed in the future")
    if now - body["signed_at_ms"] > int(max_age_ms) + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "too old")
    return dict(body)


REGISTER_AUTH_METADATA_KEY = "mesh-register-auth-bin"
DOMAIN_REGISTER = b"mesh/expert/register/v1\x00"
_REGISTER_BODY_KEYS = frozenset({
    "v", "run_id", "composer_id", "node_id", "region", "world_size", "signed_at_ms",
    "node_pubkey", "participant_id", "incarnation", "proof_digest",
})


def sign_register_auth(
    *,
    run_id: str,
    composer_id: int,
    node_id: int,
    region: str,
    world_size: int,
    seed: bytes,
    participant_id: str = "",
    incarnation: int = 0,
    learner_proof: bytes = b"",
    signed_at_ms: int | None = None,
) -> bytes:
    """The caller of ``Register`` proves it owns the composer id it registers.

    Registration decides where a composer's mail is routed, so it is signed by
    the key that owns the composer id and covers everything the request says:
    the run, the composer id, the node id, the region and the world size.  A
    learner attaches its relay-vouched session proof; a member of the existing
    tier signs with its node key.
    """
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("register auth needs a 32-byte signing seed")
    sk = SigningKey(bytes(seed))
    proof = bytes(learner_proof or b"")
    body = {
        "v": 1,
        "run_id": str(run_id),
        "composer_id": int(composer_id),
        "node_id": int(node_id),
        "region": str(region or ""),
        "world_size": int(world_size or 0),
        "signed_at_ms": int(time.time() * 1000) if signed_at_ms is None else int(signed_at_ms),
        "node_pubkey": bytes(sk.verify_key),
        "participant_id": str(participant_id or ""),
        "incarnation": int(incarnation or 0),
        "proof_digest": hashlib.sha256(proof).digest() if proof else b"",
    }
    sig = sk.sign(DOMAIN_REGISTER + cbor.encode(body)).signature
    return cbor.encode({"v": 1, "body": body, "sig": bytes(sig), "learner_proof": proof})


def verify_register_auth(
    auth_bytes: bytes | None,
    *,
    run_id: str,
    composer_id: int,
    node_id: int,
    regions: tuple[str, ...],
    world_size: int,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    max_skew_ms: int = DEFAULT_MAX_SKEW_MS,
) -> dict[str, Any]:
    """Check the signature and that the statement is for exactly this registration.

    ``regions``: the region values the statement may name (the request's own;
    a relay that mirrors a registration fills in an empty region, so a mirrored
    copy may also carry the empty one).  Returns the verified body plus
    ``learner_proof``.  Whether the signing key owns the composer id is decided
    by the caller.
    """
    if not isinstance(auth_bytes, (bytes, bytearray)) or not auth_bytes:
        raise MailboxAuthError("missing_auth")
    if len(auth_bytes) > MAX_AUTH_BYTES:
        raise MailboxAuthError("malformed_auth", "oversized")
    try:
        obj = cbor.decode(bytes(auth_bytes))
    except Exception as exc:  # noqa: BLE001
        raise MailboxAuthError("malformed_auth", repr(exc)) from None
    if type(obj) is not dict or set(obj) != {"v", "body", "sig", "learner_proof"} or obj["v"] != 1:
        raise MailboxAuthError("malformed_auth", "envelope")
    body, sig, proof = obj["body"], obj["sig"], obj["learner_proof"]
    if (
        type(body) is not dict
        or set(body) != _REGISTER_BODY_KEYS
        or body["v"] != 1
        or type(sig) is not bytes
        or len(sig) != 64
        or type(proof) is not bytes
        or type(body["node_pubkey"]) is not bytes
        or len(body["node_pubkey"]) != 32
        or type(body["run_id"]) is not str
        or type(body["composer_id"]) is not int
        or type(body["node_id"]) is not int
        or type(body["region"]) is not str
        or type(body["world_size"]) is not int
        or type(body["signed_at_ms"]) is not int
        or type(body["participant_id"]) is not str
        or type(body["incarnation"]) is not int
        or type(body["proof_digest"]) is not bytes
    ):
        raise MailboxAuthError("malformed_auth", "body")
    try:
        VerifyKey(body["node_pubkey"]).verify(DOMAIN_REGISTER + cbor.encode(body), sig)
    except (BadSignatureError, Exception):  # noqa: BLE001
        raise MailboxAuthError("bad_signature") from None
    if body["run_id"] != str(run_id):
        raise MailboxAuthError("wrong_request", "run_id")
    if body["composer_id"] != int(composer_id) or body["node_id"] != int(node_id):
        raise MailboxAuthError("wrong_request", "composer_id or node_id")
    if body["region"] not in tuple(str(r) for r in regions):
        raise MailboxAuthError("wrong_request", "region")
    if body["world_size"] != int(world_size or 0):
        raise MailboxAuthError("wrong_request", "world_size")
    if proof and body["proof_digest"] != hashlib.sha256(proof).digest():
        raise MailboxAuthError("wrong_request", "proof_digest")
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if body["signed_at_ms"] > now + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "signed in the future")
    if now - body["signed_at_ms"] > int(max_age_ms) + int(max_skew_ms):
        raise MailboxAuthError("expired_auth", "too old")
    out = dict(body)
    out["learner_proof"] = proof
    return out


class PollReplayWindow:
    """Remembers signatures seen inside the freshness window so a captured
    Poll statement cannot be presented a second time."""

    def __init__(self, *, max_entries: int = 65_536, ttl_s: float = 130.0) -> None:
        self._lock = threading.Lock()
        self._seen: dict[bytes, float] = {}
        self._max = int(max_entries)
        self._ttl = float(ttl_s)

    def first_use(self, sig: bytes) -> bool:
        now = time.monotonic()
        key = hashlib.sha256(bytes(sig)).digest()[:16]
        with self._lock:
            if len(self._seen) >= self._max:
                cutoff = now - self._ttl
                for k in [k for k, t in self._seen.items() if t < cutoff]:
                    self._seen.pop(k, None)
                while len(self._seen) >= self._max:
                    self._seen.pop(next(iter(self._seen)), None)
            t = self._seen.get(key)
            if t is not None and now - t <= self._ttl:
                return False
            self._seen[key] = now
            return True
