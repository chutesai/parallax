"""``Signed<T>`` envelope (CONTRACTS.md B1.3) with domain-separated Ed25519.

Signing input: ``u16be(len(domain)) || domain || body`` where domain is
``parallax/<record>/v1``. The body travels as canonical bytes (bstr), never as a
nested map. Verification follows B1.3.3 steps 1-5; steps 6-7 (schema at ``v``,
expiry/seq/scope/revocation) belong to the record's owner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey

from . import cbor, ed25519
from .ids import cid, is_kid, kid
from .status import DynError, DynStatus

ENVELOPE_V = 1
ALG = "Ed25519"
_ENVELOPE_KEYS = frozenset({"v", "alg", "signer_key_id", "body", "sig"})

# B1.4 signed-document record names. Quorum-value names are for fixtures/CIDs only.
SIGNED_RECORDS = frozenset({
    "peer-record", "rpc-auth", "heartbeat", "ready", "join-request", "relay-health",
    "trunk-contribution", "trunk-partial", "operator-cert", "role-cert",
    "control-service-cert", "join-token", "join-cert", "join-reply", "crl", "run-object",
    "run-advert", "relay-set", "control-head", "head-pointer", "trainer-view", "voter-list",
    "cluster-genesis", "lineage-succession", "handoff-manifest", "evl-frame", "mailbox-row",
    "root-revocation", "membership-change", "corpus-manifest", "corpus-member-table", "catchup-receipt",
    "durability-receipt", "membership-catchup", "readiness-proof",
    "liveness-transfer", "standby-digest", "operator-vouch", "admission-challenge",
    "admission-puzzle", "bootstrap-source", "faa-packet", "faa-state",
    "owner-capability-evidence", "qualified-issuer-source", "admission-asn",
    "candidate-preimage",
    "productive-work-evidence", "native-benchmark-result", "package-amendment",
    "proven-g-window", "cpu-three-step-recipe", "document-source",
    "faa-initial-parent", "blob-page", "rollout-health-policy", "initial-relay-session",
    "cpu-execution-measurement", "cpu-work-report", "cpu-handoff-safe-point", "cpu-drain-intent", "relay-read-attestation", "policy-decision",
    "cpu-retirement-request", "cpu-departure-proof", "cpu-node-drain-exit", "cpu-trained-install",
    "bootstrap-contributors", "cpu-faa-install",
    "native-replay-job", "native-replay-observation", "native-replay-clock",
    "native-retirement-request", "native-departure-proof", "native-node-drain-exit",
    "native-training-report", "native-training-commitment", "native-fold-observation",
    "canon-manifest", "canon-mix-weights", "blackout-reentry",
    "ownership-epoch",
})

# Schemafix allocates these bodies independently of RunObject and envelope v1.
# Values name the sole schema-owned descriptor; importing lazily avoids a cycle.
SIGNED_METADATA = {
    "cpu-faa-install": "CPU_FAA_INSTALL",
    "cpu-trained-install": "CPU_TRAINED_INSTALL",
    "bootstrap-contributors": "BOOTSTRAP_CONTRIBUTORS",
    "policy-decision": "POLICY_DECISION",
    "relay-read-attestation": "RELAY_READ_ATTESTATION",
    "cpu-execution-measurement": "CPU_EXECUTION_MEASUREMENT",
    "cpu-work-report": "CPU_WORK_REPORTS",
    "cpu-handoff-safe-point": "CPU_HANDOFF_SAFE_POINT",
    "initial-relay-session": "INITIAL_RELAY_SESSION",
    "owner-capability-evidence": "OWNER_CAPABILITY_EVIDENCE",
    "qualified-issuer-source": "QUALIFIED_ISSUER_SOURCE",
    "admission-asn": "ADMISSION_ASN",
    "candidate-preimage": "CANDIDATE_PREIMAGE",
    "faa-packet": "FAA_PACKET_METADATA",
    "faa-state": "FAA_STATE_METADATA",
    "productive-work-evidence": "PRODUCTIVE_WORK_EVIDENCE_V2",
    "native-benchmark-result": "NATIVE_BENCHMARK_RESULT",
    "package-amendment": "PACKAGE_AMENDMENT",
    "proven-g-window": "PROVEN_G_WINDOW",
    "cpu-three-step-recipe": "CPU_RECIPES",
    "document-source": "DOCUMENT_SOURCE",
    "faa-initial-parent": "FAA_INITIAL_PARENT",
    "blob-page": "BLOB_PAGE",
    "rollout-health-policy": "ROLLOUT_HEALTH_POLICY",
}


def metadata_schema(record: str):
    """Closed descriptor for signed metadata, never selected by RunObject.v."""
    from mesh.control import schema
    if record not in SIGNED_METADATA:
        raise DynError(DynStatus.RECORD_REJECTED, "no signed metadata descriptor")
    return getattr(schema, SIGNED_METADATA[record])


def domain_bytes(record: str) -> bytes:
    if record not in SIGNED_RECORDS:
        raise ValueError(f"unknown signed record name {record!r} (B1.4)")
    return f"parallax/{record}/v1".encode("ascii")


def preimage(record: str, body: bytes) -> bytes:
    d = domain_bytes(record)
    return len(d).to_bytes(2, "big") + d + bytes(body)


@dataclass(frozen=True)
class Verified:
    """Result of B1.3.3 steps 1-5."""

    record: str
    body: dict            # decoded canonical body (schema not yet checked)
    body_bytes: bytes
    envelope_bytes: bytes
    signer_key_id: bytes
    signer_pubkey: bytes

    @property
    def body_cid(self) -> bytes:
        return cid(self.body_bytes)

    @property
    def record_cid(self) -> bytes:
        return cid(self.envelope_bytes)


# B7.1 document caps. ``ENVELOPE_LIMITS`` caps the canonical envelope bytes, ``BODY_LIMITS`` the
# canonical body. A record without a named cap is bounded by the 64 KiB control value / gossip
# message size ([DECISION] DEFAULT_ENVELOPE_LIMIT); callers may pass a stricter ``max_size``.
DEFAULT_ENVELOPE_LIMIT = 64 * 1024
ENVELOPE_LIMITS = {
    "peer-record": 16 * 1024,
    "relay-set": 256 * 1024, "run-object": 256 * 1024, "crl": 256 * 1024, "voter-list": 256 * 1024,
    "canon-manifest": 256 * 1024, "canon-mix-weights": 256 * 1024,
    "ownership-epoch": 128 * 1024,
    "join-request": 32 * 1024, "join-token": 16 * 1024,
    "head-pointer": 4096, "lineage-succession": 4096, "run-advert": 4096,
    # Later B1.4 domains use the existing control-value ceiling unless Part B
    # names a tighter cap. These are small signed records, not bulk tensor bytes.
    "liveness-transfer": 64 * 1024, "standby-digest": 64 * 1024,
    "bootstrap-source": 64 * 1024, "faa-packet": 64 * 1024, "faa-state": 64 * 1024,
    "owner-capability-evidence": 64 * 1024, "qualified-issuer-source": 64 * 1024,
    "admission-asn": 64 * 1024, "candidate-preimage": 64 * 1024,
    "productive-work-evidence": 64 * 1024, "native-benchmark-result": 64 * 1024,
    "package-amendment": 64 * 1024, "proven-g-window": 64 * 1024,
    "cpu-three-step-recipe": 64 * 1024, "document-source": 64 * 1024,
    "faa-initial-parent": 64 * 1024, "blob-page": 64 * 1024,
    "rollout-health-policy": 64 * 1024,
    # C-RC2-46.2: sealed sybil_policy caps further tighten these via max_size.
    "operator-vouch": 16 * 1024, "admission-challenge": 4096, "admission-puzzle": 4096,
}
BODY_LIMITS = {"control-head": 8 * 1024}


def envelope_limit(record: str, max_size: int | None = None) -> int:
    cap = ENVELOPE_LIMITS.get(record, DEFAULT_ENVELOPE_LIMIT)
    return cap if max_size is None else min(cap, max_size)


def sign(record: str, body: dict | bytes, seed: bytes, *, max_size: int | None = None) -> bytes:
    """Return canonical envelope bytes. ``body`` may be a map or its canonical bytes."""
    body_bytes = body if isinstance(body, (bytes, bytearray)) else cbor.encode(body)
    body_bytes = bytes(body_bytes)
    cbor.check(body_bytes)
    if record in BODY_LIMITS and len(body_bytes) > BODY_LIMITS[record]:
        raise DynError(DynStatus.SIZE_LIMIT, f"{record} body {len(body_bytes)} > {BODY_LIMITS[record]}")
    sk = SigningKey(bytes(seed))
    pub = bytes(sk.verify_key)
    sig = sk.sign(preimage(record, body_bytes)).signature
    out = cbor.encode({
        "v": ENVELOPE_V,
        "alg": ALG,
        "signer_key_id": kid(pub),
        "body": body_bytes,
        "sig": bytes(sig),
    })
    limit = envelope_limit(record, max_size)
    if len(out) > limit:
        raise DynError(DynStatus.SIZE_LIMIT, f"{record} envelope {len(out)} > {limit}")
    return out


KeyResolver = Callable[[bytes], "bytes | None"]


def open_envelope(envelope: bytes, *, max_size: int | None = None) -> dict:
    """Decode an envelope's structure WITHOUT verifying its signature (finding the signer, logs).

    Never use the result as authenticated data; ``verify`` is the only authenticated path.
    """
    if max_size is not None and len(envelope) > max_size:
        raise DynError(DynStatus.SIZE_LIMIT, f"envelope {len(envelope)} > {max_size}")
    try:
        env = cbor.decode(envelope)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"envelope: {exc}") from None
    status, msg = _structure_status(env)
    if status is not None:
        raise DynError(status, msg)
    try:
        body = cbor.decode(env["body"])
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, f"body: {exc}") from None
    if not isinstance(body, dict):
        raise DynError(DynStatus.BAD_CANONICAL, "body is not a map")
    return dict(env, _body=body)


def _structure_status(env) -> tuple[DynStatus | None, str]:
    """Wrapper structure problems in B6.3.1 order (BAD_CANONICAL before MISSING/UNKNOWN)."""
    if not isinstance(env, dict):
        return DynStatus.BAD_CANONICAL, "envelope is not a map"
    canon = []
    if "v" in env and (isinstance(env["v"], bool) or env["v"] != ENVELOPE_V):
        canon.append("envelope v != 1")
    if "alg" in env and env["alg"] != ALG:
        canon.append("alg is not Ed25519")
    if "sig" in env and (not isinstance(env["sig"], bytes) or len(env["sig"]) != 64):
        canon.append("sig is not 64 bytes")
    if "signer_key_id" in env and not is_kid(env["signer_key_id"]):
        canon.append("signer_key_id is not a kid")
    if "body" in env and not isinstance(env["body"], bytes):
        canon.append("body is not a bstr")
    if canon:
        return DynStatus.BAD_CANONICAL, "; ".join(canon)
    missing = _ENVELOPE_KEYS - env.keys()
    if missing:
        return DynStatus.MISSING_FIELD, f"envelope lacks {sorted(missing)}"
    extra = env.keys() - _ENVELOPE_KEYS
    if extra:
        return DynStatus.UNKNOWN_FIELD, f"envelope has {sorted(extra)}"
    return None, ""


def _resolve(resolve: "KeyResolver | bytes", k: bytes) -> bytes:
    if isinstance(resolve, (bytes, bytearray)):
        pub = bytes(resolve)
    else:
        pub = resolve(k)
    if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
        raise DynError(DynStatus.CERT_INVALID, "signer key does not resolve to exactly one 32-byte key")
    pub = bytes(pub)
    if kid(pub) != k:
        raise DynError(DynStatus.CERT_INVALID, "signer_key_id does not match the resolved key")
    return pub


def verify(record: str, envelope: bytes, resolve: "KeyResolver | bytes", *,
           max_size: int | None = None) -> Verified:
    """B1.3.3 steps 1-5 with B6.3.1 precedence for wrapper failures.

    Order: undecodable/oversize bytes -> BAD_CANONICAL/SIZE_LIMIT. When the signature can be
    checked (64-byte sig, kid, bstr body present and the key resolves) a bad signature is
    BAD_SIGNATURE even if other wrapper problems exist; then BAD_CANONICAL (structure, non-
    canonical body), then MISSING_FIELD/UNKNOWN_FIELD; an unresolvable key is CERT_INVALID.
    ``resolve`` maps kid -> 32-byte pubkey, or is the expected pubkey itself.
    """
    envelope = bytes(envelope)
    limit = envelope_limit(record, max_size)
    if len(envelope) > limit:
        raise DynError(DynStatus.SIZE_LIMIT, f"{record} envelope {len(envelope)} > {limit}")
    if record not in SIGNED_RECORDS:
        raise DynError(DynStatus.RECORD_REJECTED, "unknown signed record name (B1.4)")
    try:
        env = cbor.decode(envelope)
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus.BAD_CANONICAL, f"envelope: {exc}") from None
    struct_status, struct_msg = _structure_status(env)
    # Body byte check (B1.3.3 step 3) runs whenever a bstr body exists, independent of the rest.
    body = None
    body_status, body_msg = None, ""
    if isinstance(env, dict) and isinstance(env.get("body"), bytes):
        bb = env["body"]
        if record in BODY_LIMITS and len(bb) > BODY_LIMITS[record]:
            body_status, body_msg = DynStatus.SIZE_LIMIT, f"{record} body {len(bb)} > {BODY_LIMITS[record]}"
        else:
            try:
                body = cbor.decode(bb)
                if not isinstance(body, dict):
                    body_status, body_msg = DynStatus.BAD_CANONICAL, "body is not a map"
            except cbor.CanonicalError as exc:
                body_status, body_msg = DynStatus.BAD_CANONICAL, f"body: {exc}"
    can_check_sig = (isinstance(env, dict) and isinstance(env.get("sig"), bytes) and len(env["sig"]) == 64
                     and is_kid(env.get("signer_key_id")) and isinstance(env.get("body"), bytes))
    pub = None
    resolve_error: DynError | None = None
    if can_check_sig:
        try:
            pub = _resolve(resolve, env["signer_key_id"])
        except DynError as exc:
            resolve_error = exc
        if pub is not None:
            try:
                ed25519.verify(pub, preimage(record, env["body"]), env["sig"])
            except BadSignatureError:
                raise DynError(DynStatus.BAD_SIGNATURE,
                               f"signature does not verify under parallax/{record}/v1") from None
    # B6.3.1 after the signature: BAD_CANONICAL (structure, body bytes), then MISSING/UNKNOWN,
    # then the step-4 key-resolution failure; a body size cap reports SIZE_LIMIT in the canonical slot.
    if struct_status == DynStatus.BAD_CANONICAL:
        raise DynError(struct_status, struct_msg)
    if body_status is not None:
        raise DynError(body_status, body_msg)
    if struct_status is not None:
        raise DynError(struct_status, struct_msg)
    if resolve_error is not None:
        raise resolve_error
    assert pub is not None and body is not None
    body_bytes = env["body"]
    return Verified(record=record, body=body, body_bytes=body_bytes, envelope_bytes=envelope,
                    signer_key_id=env["signer_key_id"], signer_pubkey=pub)


def pubkey_of_seed(seed: bytes) -> bytes:
    return bytes(SigningKey(bytes(seed)).verify_key)


def verify_metadata(record: str, data: bytes, resolve: "KeyResolver | bytes", *,
                    max_size: int | None = None) -> Verified:
    """Authenticate and validate the allocated body; effect checks remain mandatory."""
    verified = verify(record, data, resolve, max_size=max_size)
    descriptor = metadata_schema(record)
    descriptor.validate(verified.body)
    return verified


def require_fields(body: dict, required: dict[str, Any], optional: dict[str, Any] | None = None,
                   *, version: int = 1) -> None:
    """Minimal schema pass helper (B1.2.9) for record owners.

    ``required``/``optional`` map field -> python type or tuple of types. Unknown keys
    at the native ``v`` -> UNKNOWN_FIELD; a ``v`` other than ``version`` -> UNSUPPORTED handled
    by the caller via the run object's accepted range (raise UNKNOWN_FIELD here).
    """
    optional = optional or {}
    if body.get("v") != version:
        raise DynError(DynStatus.UNKNOWN_FIELD if isinstance(body.get("v"), int) else DynStatus.MISSING_FIELD,
                       f"schema v {body.get('v')!r} not accepted")
    for name, typ in required.items():
        if name not in body:
            raise DynError(DynStatus.MISSING_FIELD, name)
        _type_check(name, body[name], typ)
    for name, typ in optional.items():
        if name in body:
            _type_check(name, body[name], typ)
    extra = body.keys() - required.keys() - optional.keys()
    if extra:
        raise DynError(DynStatus.UNKNOWN_FIELD, ",".join(sorted(extra)))


def _type_check(name: str, value: Any, typ: Any) -> None:
    types = typ if isinstance(typ, tuple) else (typ,)
    if bool not in types and isinstance(value, bool):
        raise DynError(DynStatus.RECORD_REJECTED, f"{name}: bool where {types} expected")
    if not isinstance(value, types):
        raise DynError(DynStatus.RECORD_REJECTED, f"{name}: {type(value).__name__} where {types} expected")
    if int in types and isinstance(value, int) and not isinstance(value, bool) and value < 0:
        raise DynError(DynStatus.RECORD_REJECTED, f"{name}: negative integer")
