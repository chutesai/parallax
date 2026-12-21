"""Epoch content keys: encrypt each published blob once, release the key by k of n validators.

WHAT THIS PROTECTS, IN PLAIN WORDS
  Under the sealed key a relay serves published trunk blobs (version blobs, absolutes)
  to anyone who is not a proven relay or home only as ciphertext (one envelope per blob
  and epoch, sealed at the relay's serving edge: mesh/runtime/backbone/sealed_serve.py).
  The key (one per epoch) is released only to a party the validators accept: an
  admitted learner, a sealed publisher (a relay), a sealed auditor. This keeps that
  content from (a) parties that were never admitted and (b) anyone recording the
  network now to decrypt later, including with a quantum computer. It does NOT protect
  anything at rest: a relay's store is plaintext (a relay must read what it serves),
  and a learner writes its own checkpoints in plaintext. It does NOT keep the content
  from an admitted learner: a learner must hold the plaintext to train. A learner that
  leaves or is revoked keeps what it already had; it gets no key for any later epoch.
  The expert lane and the model's first version (the genesis export) are not sealed.

CONSTRUCTIONS (all from maintained libraries; nothing is implemented here)
  * Key wrapping to a recipient: HPKE, RFC 9180, base mode, with the hybrid KEM
    MLKEM768-X25519 ("X-Wing": ML-KEM-768 and X25519 combined by SHA3-256 over both
    shared secrets, the X25519 ciphertext and public key and a label), HKDF-SHA256
    and ChaCha20-Poly1305: ``cryptography.hazmat.primitives.hpke``. Either
    component alone keeps the wrap confidential.
  * Blob encryption: ChaCha20-Poly1305 under a key and nonce derived with
    HKDF-SHA256 from the epoch key and the blob's identity (``cryptography``).
    Deterministic: the same plaintext in the same epoch gives the same ciphertext,
    so a blob is encrypted ONCE, never per learner.
  * k of n: Shamir secret sharing of the 32-byte epoch key (``Crypto.Protocol.
    SecretSharing.Shamir``, PyCryptodome). Each validator holds ONE share and
    releases only that share, wrapped to the recipient's hybrid key. No trusted
    process reconstructs the key during release: the recipient does, from k shares.
  * Signatures on the epoch record, on requests and on every release: Ed25519
    (classical; see TRUST_PQ.md for why and for the migration step).

WHY NOT THE SPLIT-KEY SCHEME OF THE OWNER'S ATTESTATION LIBRARY
  Its Ed25519 split signing keeps n additive shares of ONE signing key inside ONE
  process so that a memory dump does not show the key. It is n of n, it is for
  signing, and all shares sit on one machine. Key release here needs k of n
  DECRYPTION shares held by DIFFERENT machines, which is what Shamir gives.

WHO SEES THE EPOCH KEY
  The dealer at the moment of dealing (then it forgets it), every recipient the
  validators released to (relays among them, in memory), and nobody else. A single
  validator never has it, and no disk does. The dealer is a trust point at dealing time; a
  distributed key generation would remove it and is listed as not done.
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
from typing import Any, Callable, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.wire import cbor

__all__ = [
    "ContentKeyError",
    "runtime",
    "policy_from_run_object",
    "RecipientKey",
    "wrap",
    "seal_blob",
    "open_blob",
    "blob_epoch",
    "is_sealed_blob",
    "deal_epoch",
    "verify_epoch_record",
    "ShareHolder",
    "verify_release_entry",
    "build_release_request",
    "open_release",
    "combine_shares",
    "holder_statement",
    "verify_holder_statement",
    "set_sealed_policy",
    "sealed_required",
    "ENVELOPE_OVERHEAD",
    "KEM_PUBLIC_BYTES",
    "WRAP_OVERHEAD",
]

MAGIC = b"MCK2"
KEM_PUBLIC_BYTES = 1184 + 32  # ML-KEM-768 encapsulation key, then the X25519 public key
WRAP_OVERHEAD = 1120 + 16  # X-Wing ciphertext (1088 + 32), then the AEAD tag
ENVELOPE_OVERHEAD = 4 + 4 + 32 + 16  # magic, epoch, keyed blob tag, AEAD tag
KEY_BYTES = 32
ROLES = ("learner", "publisher", "auditor")
# Only content epoch keys are dealt here. A per-release secret of the protection library must not be
# wrapped to a key held by Python; its release is the relay path that wraps to the library's own key.
KINDS = ("content",)

_D_COMMIT = b"mesh/content-keys/v1/epoch-key-commit"
_D_SHARE = b"mesh/content-keys/v1/share-commit"
_D_EPOCH = b"mesh/content-keys/v1/epoch-record\n"
_D_REQUEST = b"mesh/content-keys/v1/release-request\n"
_D_RELEASE = b"mesh/content-keys/v1/release\n"
_I_DEAL = b"mesh/content-keys/v1/deal"
_I_RELEASE = b"mesh/content-keys/v1/release-wrap"
_I_BLOB = b"mesh/content-keys/v1/blob"
_D_HOLDER = b"mesh/content-keys/v1/holder-key\n"
_MAX_RECORD = 1 << 20

# Whether the run this process serves seals content keys. Set once from the verified run object by
# the process that holds one (set_sealed_policy); read by code that has no run object at hand (a
# trusted reader's transport names itself to the relay only under the sealed key). Never set from
# the environment; absent or "off" leaves it False and nothing reads differently.
_SEALED_REQUIRED = False


def set_sealed_policy(run_object: "Mapping[str, Any] | None") -> bool:
    global _SEALED_REQUIRED
    _SEALED_REQUIRED = policy_from_run_object(run_object)["mode"] == "required"
    return _SEALED_REQUIRED


def sealed_required() -> bool:
    return _SEALED_REQUIRED


def policy_from_run_object(run_object: Mapping[str, Any] | None) -> dict[str, Any]:
    """The sealed content-key policy; absent or ``off`` means the feature does not exist for this run."""
    ts = run_object.get("transport_security") if isinstance(run_object, Mapping) else None
    if not isinstance(ts, Mapping) or ts.get("content_keys") in (None, "off"):
        return {"mode": "off"}
    if ts.get("content_keys") != "required":
        raise ContentKeyError(f"REFUSED_CONTENT_KEY_POLICY: transport_security.content_keys={ts.get('content_keys')!r}")
    return {
        "mode": "required",
        "threshold": int(ts["content_key_threshold"]),
        "dealers": [bytes(x) for x in ts.get("content_key_dealers") or ()],
        "publishers": [bytes(x) for x in ts.get("content_key_publishers") or ()],
        "auditors": [bytes(x) for x in ts.get("content_key_auditors") or ()],
        "gateways": [str(x) for x in ts.get("content_key_gateways") or ()],
    }


class ContentKeyError(RuntimeError):
    """A content-key operation was refused; the text starts with the refusal name."""


def _refuse(name: str, detail: str) -> ContentKeyError:
    return ContentKeyError(f"{name}: {detail}")


def runtime() -> dict[str, Any]:
    """Which of the needed library pieces this process has."""
    out: dict[str, Any] = {"hybrid_hpke": False, "shamir": False}
    try:
        import cryptography
        from cryptography.hazmat.primitives import hpke

        out["cryptography"] = cryptography.__version__
        out["hybrid_hpke"] = hasattr(hpke.KEM, "MLKEM768_X25519")
    except Exception as exc:
        out["hpke_error"] = str(exc)
    try:
        import Crypto
        from Crypto.Protocol.SecretSharing import Shamir  # noqa: F401

        out["pycryptodome"] = Crypto.__version__
        out["shamir"] = True
    except Exception as exc:
        out["shamir_error"] = str(exc)
    out["ok"] = bool(out["hybrid_hpke"] and out["shamir"])
    return out


def _require_runtime() -> None:
    rt = runtime()
    if not rt["ok"]:
        raise _refuse(
            "REFUSED_CONTENT_KEYS_RUNTIME",
            "content protection needs cryptography >= 48 (HPKE with the MLKEM768-X25519 KEM) and PyCryptodome "
            f"(Shamir); this process has {rt}",
        )


def _suite():
    from cryptography.hazmat.primitives import hpke

    return hpke.Suite(hpke.KEM.MLKEM768_X25519, hpke.KDF.HKDF_SHA256, hpke.AEAD.CHACHA20_POLY1305)


def _sha(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for part in parts:
        h.update(struct.pack(">I", len(part)))
        h.update(part)
    return h.digest()


class RecipientKey:
    """A hybrid (ML-KEM-768 and X25519) decryption key. A learner makes one per session, in memory."""

    def __init__(self, mlkem_seed: bytes, x25519_private: bytes):
        _require_runtime()
        from cryptography.hazmat.primitives import hpke
        from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

        if len(mlkem_seed) != 64 or len(x25519_private) != 32:
            raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "recipient key needs a 64-byte ML-KEM seed and a 32-byte X25519 key")
        self._seed = bytes(mlkem_seed) + bytes(x25519_private)
        mk = mlkem.MLKEM768PrivateKey.from_seed_bytes(bytes(mlkem_seed))
        xk = x25519.X25519PrivateKey.from_private_bytes(bytes(x25519_private))
        self._private = hpke.MLKEM768X25519PrivateKey(mk, xk)
        self._public = mk.public_key().public_bytes_raw() + xk.public_key().public_bytes_raw()

    @classmethod
    def generate(cls) -> "RecipientKey":
        return cls(os.urandom(64), os.urandom(32))

    @classmethod
    def from_private_bytes(cls, raw: bytes) -> "RecipientKey":
        if len(raw) != 96:
            raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "recipient private key is 96 bytes")
        return cls(raw[:64], raw[64:])

    def private_bytes(self) -> bytes:
        """For a validator's long-lived key only (store it like the validator's signing seed)."""
        return self._seed

    def public_bytes(self) -> bytes:
        return self._public

    def fingerprint(self) -> bytes:
        return hashlib.sha256(self._public).digest()

    def unwrap(self, wrapped: bytes, info: bytes) -> bytes:
        from cryptography.exceptions import InvalidTag

        try:
            return _suite().decrypt(bytes(wrapped), self._private, info=info)
        except (InvalidTag, ValueError) as exc:
            raise _refuse("REFUSED_CONTENT_KEY_UNWRAP", f"wrap does not open with this key and context ({type(exc).__name__})") from None


def _public_key(raw: bytes):
    _require_runtime()
    from cryptography.hazmat.primitives import hpke
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

    if not isinstance(raw, (bytes, bytearray)) or len(raw) != KEM_PUBLIC_BYTES:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", f"hybrid public key must be {KEM_PUBLIC_BYTES} bytes")
    try:
        return hpke.MLKEM768X25519PublicKey(
            mlkem.MLKEM768PublicKey.from_public_bytes(bytes(raw[:1184])),
            x25519.X25519PublicKey.from_public_bytes(bytes(raw[1184:])),
        )
    except ValueError as exc:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", f"invalid hybrid public key ({exc})") from None


def wrap(recipient_public: bytes, secret: bytes, info: bytes) -> bytes:
    """HPKE-seal a short secret to a hybrid public key; ``info`` binds the context."""
    public = _public_key(recipient_public)
    return _suite().encrypt(bytes(secret), public, info=info)


# ---------------------------------------------------------------------------
# Blob envelope: magic | epoch | tag | ChaCha20-Poly1305(plaintext)
# tag = HMAC-SHA256(key derived from the epoch key, kind and plaintext). It makes sealing
# deterministic (one ciphertext per blob and epoch) and says nothing about the plaintext to
# anyone without the epoch key: no public digest of the plaintext is in the envelope. The
# plaintext content id stays where it already is, in the signed version record.
# ---------------------------------------------------------------------------

def _blob_tag(epoch_key: bytes, epoch: int, kind: bytes, data: bytes) -> bytes:
    import hmac

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    tag_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_I_BLOB + b"/tag\0" + struct.pack(">I", epoch)).derive(epoch_key)
    mac = hmac.new(tag_key, struct.pack(">I", len(kind)) + kind, hashlib.sha256)
    mac.update(data)
    return mac.digest()


def _blob_key_nonce(epoch_key: bytes, header: bytes, kind: bytes) -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    okm = HKDF(algorithm=hashes.SHA256(), length=44, salt=None, info=_I_BLOB + b"\0" + kind + b"\0" + header).derive(epoch_key)
    return okm[:32], okm[32:]


def seal_blob(epoch_key: bytes, epoch: int, kind: str, plaintext: bytes) -> bytes:
    """Encrypt one blob once for everyone who holds the epoch key."""
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    if len(epoch_key) != KEY_BYTES:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "epoch key must be 32 bytes")
    data = bytes(plaintext)
    header = MAGIC + struct.pack(">I", int(epoch)) + _blob_tag(bytes(epoch_key), int(epoch), kind.encode("utf-8"), data)
    key, nonce = _blob_key_nonce(bytes(epoch_key), header, kind.encode("utf-8"))
    return header + ChaCha20Poly1305(key).encrypt(nonce, data, header + kind.encode("utf-8"))


def is_sealed_blob(blob: bytes) -> bool:
    return len(blob) >= ENVELOPE_OVERHEAD and bytes(blob[:4]) == MAGIC


def blob_epoch(blob: bytes) -> int:
    if not is_sealed_blob(blob):
        raise _refuse("REFUSED_CONTENT_BLOB_FORMAT", "not a sealed content blob")
    return struct.unpack(">I", bytes(blob[4:8]))[0]


def open_blob(epoch_keys: Mapping[int, bytes], kind: str, blob: bytes) -> bytes:
    """Decrypt a blob; refuses by name without the epoch's key or on any modification."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    epoch = blob_epoch(blob)
    epoch_key = epoch_keys.get(epoch)
    if epoch_key is None:
        raise _refuse("REFUSED_CONTENT_KEY_MISSING", f"no key for epoch {epoch} (never released to this party, or revoked before it)")
    header = bytes(blob[:40])
    key, nonce = _blob_key_nonce(bytes(epoch_key), header, kind.encode("utf-8"))
    try:
        data = ChaCha20Poly1305(key).decrypt(nonce, bytes(blob[40:]), header + kind.encode("utf-8"))
    except InvalidTag:
        raise _refuse("REFUSED_CONTENT_BLOB_AUTH", f"epoch {epoch} blob does not authenticate (wrong key, wrong kind or modified)") from None
    import hmac

    if not hmac.compare_digest(_blob_tag(bytes(epoch_key), epoch, kind.encode("utf-8"), data), header[8:40]):
        raise _refuse("REFUSED_CONTENT_BLOB_AUTH", "blob tag mismatch")
    return data


# ---------------------------------------------------------------------------
# Signed records
# ---------------------------------------------------------------------------

def _signed(domain: bytes, payload: dict[str, Any], seed: bytes, **extra: Any) -> bytes:
    body = cbor.encode(payload)
    key = SigningKey(bytes(seed))
    return cbor.encode({"payload": body, "pub": bytes(key.verify_key.encode()), "sig": bytes(key.sign(domain + body).signature), **extra})


def _verify_signed(domain: bytes, raw: bytes, *, what: str) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    try:
        outer = cbor.decode(bytes(raw), max_size=_MAX_RECORD)
        body, pub, sig = outer["payload"], outer["pub"], outer["sig"]
        VerifyKey(bytes(pub)).verify(domain + bytes(body), bytes(sig))
        payload = cbor.decode(bytes(body), max_size=_MAX_RECORD)
    except BadSignatureError:
        raise _refuse("REFUSED_CONTENT_KEY_SIGNATURE", f"{what}: bad signature") from None
    except Exception as exc:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", f"{what}: {type(exc).__name__}: {exc}") from None
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", f"{what}: unknown version")
    return payload, bytes(pub), outer


def _key_commit(epoch: int, key: bytes) -> bytes:
    return _sha(_D_COMMIT, struct.pack(">I", epoch), key)


def _share_commit(epoch: int, index: int, share: bytes) -> bytes:
    return _sha(_D_SHARE, struct.pack(">II", epoch, index), share)


def deal_epoch(
    *,
    binding: Mapping[str, str],
    epoch: int,
    threshold: int,
    holders: Sequence[tuple[str, bytes, bytes]],
    dealer_seed: bytes,
    now_ms: int | None = None,
    kind: str = "content",
    secret: bytes | None = None,
    release: bytes | None = None,
) -> tuple[bytes, dict[str, bytes], bytes]:
    """Make a fresh epoch key and split it k of n among the validators.

    ``holders`` is ``(validator_id, validator Ed25519 public key, validator hybrid public key)``.
    Returns the signed epoch record (public), one sealed share per validator id (each opens only
    with that validator's hybrid key) and the epoch key itself, which the dealer hands to nobody:
    publishers and learners obtain it through releases like every other recipient.
    """
    _require_runtime()
    from Crypto.Protocol.SecretSharing import Shamir

    n = len(holders)
    if not (1 <= int(threshold) <= n <= 255) or len({h[0] for h in holders}) != n:
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", f"need 1 <= k <= n <= 255 distinct holders (k={threshold}, n={n})")
    if int(threshold) < 2 and n > 1:
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", "k must be at least 2 when there is more than one holder")
    if kind not in KINDS:
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", f"kind {kind!r} not in {KINDS}")
    if kind == "library_secret" and not (isinstance(secret, (bytes, bytearray)) and len(secret) == KEY_BYTES
                                         and isinstance(release, (bytes, bytearray)) and len(release) == 32):
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", "a library secret is 32 bytes and is dealt for one release digest (32 bytes)")
    if kind == "content" and (secret is not None or release is not None):
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", "a content epoch key is always fresh random and names no release")
    epoch_key = os.urandom(KEY_BYTES) if secret is None else bytes(secret)
    if n == 1:
        shares = [(1, epoch_key)]
    else:
        shares = Shamir.split(int(threshold), n, epoch_key)
    rows = []
    for (vid, sign_pub, kem_pub), (index, share) in zip(holders, shares):
        _public_key(kem_pub)
        rows.append(
            {
                "validator_id": str(vid),
                "index": int(index),
                "sign_pub": bytes(sign_pub),
                "kem_fp": hashlib.sha256(bytes(kem_pub)).digest(),
                "share_commit": _share_commit(int(epoch), int(index), bytes(share)),
            }
        )
    payload = {
        "v": 1,
        "binding": dict(binding),
        "epoch": int(epoch),
        "k": int(threshold),
        "n": n,
        "key_commit": _key_commit(int(epoch), epoch_key),
        "holders": rows,
        "created_at_ms": int(now_ms if now_ms is not None else time.time() * 1000),
    }
    if kind != "content":
        payload["kind"] = kind
        payload["release"] = bytes(release)
    record = _signed(_D_EPOCH, payload, dealer_seed)
    digest = hashlib.sha256(record).digest()
    sealed = {
        str(vid): wrap(kem_pub, bytes(share), _I_DEAL + digest + struct.pack(">I", int(index)))
        for (vid, _sp, kem_pub), (index, share) in zip(holders, shares)
    }
    return record, sealed, epoch_key


def verify_epoch_record(raw: bytes, *, binding: Mapping[str, str], dealer_pubkeys: Sequence[bytes]) -> dict[str, Any]:
    payload, pub, _ = _verify_signed(_D_EPOCH, raw, what="epoch record")
    if pub not in {bytes(p) for p in dealer_pubkeys}:
        raise _refuse("REFUSED_CONTENT_KEY_SIGNATURE", "epoch record is not signed by a sealed dealer key")
    if payload.get("binding") != dict(binding):
        raise _refuse("REFUSED_CONTENT_KEY_BINDING", "epoch record belongs to another run")
    holders = payload.get("holders")
    if not isinstance(holders, list) or len(holders) != payload.get("n") or not (1 <= payload.get("k", 0) <= len(holders)):
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "epoch record holder list is inconsistent")
    payload.setdefault("kind", "content")
    if payload["kind"] not in KINDS:
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "epoch record of an unknown kind")
    payload["record_digest"] = hashlib.sha256(bytes(raw)).digest()
    return payload


def _holder_row(epoch: Mapping[str, Any], validator_id: str) -> dict[str, Any]:
    for row in epoch["holders"]:
        if row["validator_id"] == validator_id:
            return row
    raise _refuse("REFUSED_CONTENT_KEY_POLICY", f"{validator_id!r} holds no share of epoch {epoch['epoch']}")


# ---------------------------------------------------------------------------
# Release: request (signed by the recipient), share release (signed by a validator)
# ---------------------------------------------------------------------------

def build_release_request(
    *,
    binding: Mapping[str, str],
    epoch: int,
    role: str,
    participant_id: str,
    recipient_public: bytes,
    signer_seed: bytes,
    evidence: bytes = b"",
    now_ms: int | None = None,
    kind: str = "content",
) -> bytes:
    """A request for one epoch's shares, signed by the requester's identity key.

    ``evidence`` is what the validators check the requester against: for a learner, its
    quorum-signed admission record. The request names the hybrid key the shares are to be
    wrapped to; a replayed request only ever yields wraps to that same key.
    """
    if role not in ROLES:
        raise _refuse("REFUSED_CONTENT_KEY_POLICY", f"role {role!r} not in {ROLES}")
    _public_key(recipient_public)
    payload = {
        "v": 1,
        "binding": dict(binding),
        "epoch": int(epoch),
        "role": role,
        "participant_id": str(participant_id),
        "kem_pub": bytes(recipient_public),
        "evidence": bytes(evidence),
        "nonce": os.urandom(16),
        "ts_ms": int(now_ms if now_ms is not None else time.time() * 1000),
    }
    if kind != "content":
        payload["kind"] = kind
    return _signed(_D_REQUEST, payload, signer_seed)


Authorizer = Callable[[dict[str, Any], bytes], None]


class ShareHolder:
    """One validator's side: it holds its own share of each epoch and releases only that."""

    def __init__(self, *, validator_id: str, validator_seed: bytes, recipient_key: RecipientKey, binding: Mapping[str, str],
                 dealer_pubkeys: Sequence[bytes], max_request_age_ms: int = 300_000, state_dir: Any = None,
                 max_releases_per_requester: int = 8, rate_window_ms: int = 60_000):
        self.validator_id = str(validator_id)
        self._seed = bytes(validator_seed)
        self._key = recipient_key
        self._binding = dict(binding)
        self._dealers = [bytes(p) for p in dealer_pubkeys]
        self._max_age = int(max_request_age_ms)
        self._epochs: dict[Any, tuple[dict[str, Any], bytes]] = {}  # content epochs by number, others by (kind, number)
        self._records: dict[Any, bytes] = {}  # the signed epoch records as dealt (public), by the same slots
        # Answers already given, by request digest: a repeated request gets the same bytes back
        # and adds nothing to the record. Bounded; a request is only valid for max_request_age_ms.
        self._answered: dict[bytes, tuple[bytes, dict[str, Any]]] = {}
        self._answered_max = 4096
        self._rate: dict[bytes, list[int]] = {}
        self._rate_max = int(max_releases_per_requester)
        self._rate_window = int(rate_window_ms)
        # Dealt shares are kept on disk exactly as dealt (sealed to this validator's hybrid key),
        # so a restart loses no epoch and the disk holds no share in the clear.
        self._state_dir = None
        if state_dir is not None:
            from pathlib import Path

            self._state_dir = Path(state_dir)
            self._state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            for path in sorted(self._state_dir.glob("epoch-*.deal")):
                doc = cbor.decode(path.read_bytes(), max_size=_MAX_RECORD)
                self._load(bytes(doc["record"]), bytes(doc["sealed"]))

    def _load(self, epoch_record: bytes, sealed_share: bytes) -> tuple[dict[str, Any], bytes]:
        epoch = verify_epoch_record(epoch_record, binding=self._binding, dealer_pubkeys=self._dealers)
        row = _holder_row(epoch, self.validator_id)
        if row["kem_fp"] != self._key.fingerprint() or row["sign_pub"] != bytes(SigningKey(self._seed).verify_key.encode()):
            raise _refuse("REFUSED_CONTENT_KEY_POLICY", "epoch record names other keys for this validator")
        share = self._key.unwrap(sealed_share, _I_DEAL + epoch["record_digest"] + struct.pack(">I", row["index"]))
        if _share_commit(epoch["epoch"], row["index"], share) != row["share_commit"]:
            raise _refuse("REFUSED_CONTENT_KEY_SHARE", "dealt share does not match its commitment in the epoch record")
        slot = self._slot(epoch["kind"], epoch["epoch"])
        held = self._epochs.get(slot)
        if held is not None and held[0]["record_digest"] != epoch["record_digest"]:
            raise _refuse("REFUSED_CONTENT_KEY_EPOCH_EXISTS", f"epoch {epoch['epoch']} was already dealt with another record; an epoch is dealt once")
        self._epochs[slot] = (epoch, share)
        self._records[slot] = bytes(epoch_record)
        return epoch, share

    @staticmethod
    def _slot(kind: str, number: Any) -> Any:
        return int(number) if kind == "content" else (str(kind), int(number))

    def accept_deal(self, epoch_record: bytes, sealed_share: bytes) -> int:
        """Take this validator's share of a new epoch. The same deal again is a no-op; another record
        for an epoch already held is refused (nobody can replace an epoch key by dealing again)."""
        first = verify_epoch_record(epoch_record, binding=self._binding, dealer_pubkeys=self._dealers)
        known = self._slot(first["kind"], first["epoch"]) in self._epochs
        epoch, _share = self._load(epoch_record, sealed_share)
        if self._state_dir is not None and not known:
            import os

            path = self._state_dir / f"epoch-{epoch['kind']}-{int(epoch['epoch']):08d}.deal"
            tmp = path.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(cbor.encode({"record": bytes(epoch_record), "sealed": bytes(sealed_share)}))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        return int(epoch["epoch"])

    def epochs(self) -> list[int]:
        return sorted(k for k in self._epochs if isinstance(k, int))

    def record_bytes(self, epoch: int | None = None) -> bytes | None:
        """The signed record of a content epoch as dealt (the newest when ``epoch`` is None); public."""
        held = self.epochs()
        if not held:
            return None
        return self._records.get(int(held[-1] if epoch is None else epoch))

    def release(self, request: bytes, *, authorize: Authorizer, now_ms: int | None = None) -> tuple[bytes, dict[str, Any]]:
        """Check a request and release THIS validator's share wrapped to the requester's hybrid key.

        ``authorize(payload, requester_public_key)`` must raise to refuse (not admitted, revoked,
        attestation class not allowed, unknown publisher or auditor). Returns the signed release
        and the log entry (the release without the wrapped share) to append to the record.
        """
        payload, requester_pub, _ = _verify_signed(_D_REQUEST, request, what="release request")
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        if payload.get("binding") != self._binding:
            raise _refuse("REFUSED_CONTENT_KEY_BINDING", "request belongs to another run")
        if payload.get("role") not in ROLES:
            raise _refuse("REFUSED_CONTENT_KEY_POLICY", "unknown role")
        if abs(now - int(payload.get("ts_ms", 0))) > self._max_age:
            raise _refuse("REFUSED_CONTENT_KEY_STALE", "request timestamp outside the accepted window")
        kind = str(payload.get("kind", "content"))
        if kind not in KINDS:
            raise _refuse("REFUSED_CONTENT_KEY_POLICY", "unknown kind")
        held = self._epochs.get(self._slot(kind, payload.get("epoch", -1)))
        if held is None:
            raise _refuse("REFUSED_CONTENT_KEY_MISSING", f"this validator holds no share of {kind} epoch {payload.get('epoch')}")
        epoch, share = held
        request_digest = hashlib.sha256(bytes(request)).digest()
        payload["kind"] = kind
        payload["dealt_release"] = epoch.get("release")  # for the authorizer: which release a library secret belongs to
        authorize(payload, requester_pub)  # every time: a revocation since the first answer refuses the repeat
        answered = self._answered.get(request_digest)
        if answered is not None:
            return answered[0], {**answered[1], "repeat": True}
        recent = [t for t in self._rate.get(requester_pub, ()) if now - t < self._rate_window]
        if len(recent) >= self._rate_max:
            raise _refuse("REFUSED_CONTENT_KEY_RATE", f"more than {self._rate_max} releases to one key in {self._rate_window} ms")
        self._rate[requester_pub] = recent + [now]
        if len(self._rate) > self._answered_max:
            self._rate.pop(next(iter(self._rate)))
        row = _holder_row(epoch, self.validator_id)
        wrapped = wrap(payload["kem_pub"], share, _I_RELEASE + epoch["record_digest"] + request_digest + struct.pack(">I", row["index"]))
        entry = {
            "v": 1,
            "binding": self._binding,
            "epoch": int(epoch["epoch"]),
            "epoch_record": epoch["record_digest"],
            "validator_id": self.validator_id,
            "index": int(row["index"]),
            "role": payload["role"],
            "participant_id": payload["participant_id"],
            "requester_pub": requester_pub,
            "kem_fp": hashlib.sha256(bytes(payload["kem_pub"])).digest(),
            "request_digest": request_digest,
            "wrap_digest": hashlib.sha256(wrapped).digest(),
            "released_at_ms": now,
        }
        release = _signed(_D_RELEASE, entry, self._seed, wrapped=wrapped)
        self._answered[request_digest] = (release, entry)
        if len(self._answered) > self._answered_max:
            self._answered.pop(next(iter(self._answered)))
        return release, entry


def verify_release_entry(raw: bytes, *, epoch: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a signed release (with or without its wrap) against the epoch record: the audit read."""
    entry, pub, outer = _verify_signed(_D_RELEASE, raw, what="release")
    row = _holder_row(epoch, str(entry.get("validator_id")))
    if pub != row["sign_pub"] or entry.get("index") != row["index"] or entry.get("epoch_record") != epoch["record_digest"]:
        raise _refuse("REFUSED_CONTENT_KEY_SIGNATURE", "release is not signed by the validator that holds this share")
    wrapped = outer.get("wrapped")
    if wrapped is not None and hashlib.sha256(bytes(wrapped)).digest() != entry.get("wrap_digest"):
        raise _refuse("REFUSED_CONTENT_KEY_FORMAT", "release wrap does not match its signed digest")
    entry["wrapped"] = None if wrapped is None else bytes(wrapped)
    return entry


def open_release(release: bytes, *, epoch: Mapping[str, Any], request: bytes, recipient_key: RecipientKey) -> tuple[int, bytes]:
    """Recipient side: verify one validator's release of this request and open its share."""
    entry = verify_release_entry(release, epoch=epoch)
    request_digest = hashlib.sha256(bytes(request)).digest()
    if entry["request_digest"] != request_digest or entry["kem_fp"] != recipient_key.fingerprint() or entry["wrapped"] is None:
        raise _refuse("REFUSED_CONTENT_KEY_BINDING", "release answers another request or another key")
    index = int(entry["index"])
    share = recipient_key.unwrap(entry["wrapped"], _I_RELEASE + epoch["record_digest"] + request_digest + struct.pack(">I", index))
    if _share_commit(int(epoch["epoch"]), index, share) != _holder_row(epoch, entry["validator_id"])["share_commit"]:
        raise _refuse("REFUSED_CONTENT_KEY_SHARE", f"validator {entry['validator_id']} released a share that does not match the epoch record")
    return index, share


def combine_shares(epoch: Mapping[str, Any], shares: Mapping[int, bytes]) -> bytes:
    """Rebuild the epoch key from at least k verified shares; checked against the record's commitment."""
    _require_runtime()
    from Crypto.Protocol.SecretSharing import Shamir

    k = int(epoch["k"])
    if len(shares) < k:
        raise _refuse("REFUSED_CONTENT_KEY_THRESHOLD", f"epoch {epoch['epoch']} needs {k} shares, have {len(shares)}")
    chosen = sorted(shares.items())[:k]
    key = chosen[0][1] if int(epoch["n"]) == 1 else Shamir.combine(chosen)
    if _key_commit(int(epoch["epoch"]), key) != epoch["key_commit"]:
        raise _refuse("REFUSED_CONTENT_KEY_SHARE", "combined key does not match the epoch record")
    return key


def holder_statement(*, binding: Mapping[str, str], validator_id: str, validator_seed: bytes, recipient_public: bytes) -> bytes:
    """A validator's signed statement of the hybrid public key shares are to be dealt to."""
    _public_key(recipient_public)
    return _signed(_D_HOLDER, {"v": 1, "binding": dict(binding), "validator_id": str(validator_id),
                               "kem_pub": bytes(recipient_public)}, validator_seed)


def verify_holder_statement(raw: bytes, *, binding: Mapping[str, str], validators: Mapping[str, bytes]) -> tuple[str, bytes, bytes]:
    """(validator id, its Ed25519 public key, its hybrid public key) from a statement signed by a
    validator the run object seals; refused by name otherwise."""
    payload, pub, _ = _verify_signed(_D_HOLDER, raw, what="holder key statement")
    vid = str(payload.get("validator_id"))
    if payload.get("binding") != dict(binding):
        raise _refuse("REFUSED_CONTENT_KEY_BINDING", "holder key statement belongs to another run")
    if bytes(validators.get(vid, b"")) != pub:
        raise _refuse("REFUSED_CONTENT_KEY_SIGNATURE", f"holder key statement of {vid!r} is not signed by that sealed validator")
    _public_key(payload.get("kem_pub"))
    return vid, pub, bytes(payload["kem_pub"])
