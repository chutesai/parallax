"""A halted trunk fragment stays halted until an operator resumes it (sealed
``legacy_trunk_home.halt_resume_pubkey``).

design ruling: "A halted fragment is resumed by a person with a dedicated
operator key, never automatically."

What is in the fragment's chain (nothing else carries the halt):

* THE HALT. The halt record that trips the home's circuit breaker carries
  the statistic ``halt.stop`` = 1. Whoever applies that record (the home that
  wrote it, a restarted home, a home that takes the fragment over, from a
  checkpoint of any age or from genesis) holds the fragment stopped: it opens
  no round and refuses offers.
* THE RESUME. The next record of the fragment is then a NOOP with the reason
  ``resume`` whose statistics carry the operator's Ed25519 signature
  (``halt.resume.sig.00`` .. ``.15``, the 64 signature bytes as sixteen
  unsigned 32 bit numbers, big endian; a record's statistics are numbers).
  The signed statement is not stored: it is rebuilt from the record itself
  (run id, run epoch, fragment, the halted version = the resume record's
  version minus one, the digest at the halt = the resume record's previous
  digest), so a statement for another run, fragment, version or state does
  not verify at this place of this chain, and a statement that was used once
  does not verify for a later halt (its version is another one).

The operator key is its own role: its public key is sealed in the run object
(``legacy_trunk_home.halt_resume_pubkey``) and may equal neither the root key
nor a home key. Without the sealed key nothing here is used: no record
carries ``halt.stop`` and the home behaves as it did before.

A record's statistics are covered by the home's signature over the whole
record, and the resume signature is the operator's own, so no new field of
the record, of a relay's store or of a learner's reader was needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

SEALED_KEY = "halt_resume_pubkey"
STATEMENT_SCHEMA = "mesh-trunk-halt-resume-v1"
STATEMENT_DOMAIN = b"mesh-trunk-halt-resume-v1\0"
STAT_STOP = "halt.stop"
STAT_RESUME = "halt.resume"
STAT_SIG_PREFIX = "halt.resume.sig."
SIG_WORDS = 16
REASON_RESUME = "resume"
# A run that seals the operator key fixes the circuit breaker's limit: the third consecutive halt stops the
# fragment. The limit is then a fact of the run, not of one home's environment, so an independent checker
# can refuse a third consecutive halt that does not carry the stop mark. A home started with another limit
# under the key refuses to start.
SEALED_MAX_CONSECUTIVE_HALTS = 3

# why a statement was refused (counted by the home as trunk_halt_resume_refused:<reason>)
REFUSED_MALFORMED = "malformed"
REFUSED_WRONG_RUN = "wrong_run"
REFUSED_WRONG_FRAGMENT = "wrong_fragment"
REFUSED_WRONG_VERSION = "wrong_version"
REFUSED_WRONG_DIGEST = "wrong_digest"
REFUSED_BAD_SIGNATURE = "bad_signature"
REFUSED_NOT_HALTED = "not_halted"
REFUSED_NO_OPERATOR_KEY = "no_operator_key"


class HaltResumeError(ValueError):
    """A sealed operator key or a statement that cannot be used; ``reason`` is one of REFUSED_*."""

    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason


def sealed_pubkey(policy: Any) -> bytes | None:
    """The operator public key ``legacy_trunk_home`` (or a run object holding it) seals, else None.
    Raises ValueError for a value that is not 32 bytes of lower case hex."""
    lth = policy.get("legacy_trunk_home", policy) if isinstance(policy, Mapping) else None
    if not isinstance(lth, Mapping) or SEALED_KEY not in lth:
        return None
    raw = lth[SEALED_KEY]
    if not isinstance(raw, str) or len(raw) != 64 or raw != raw.lower():
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} must be 64 lower case hex characters (an Ed25519 public key)")
    try:
        key = bytes.fromhex(raw)
    except ValueError:
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} must be 64 lower case hex characters (an Ed25519 public key)") from None
    return key


def check_distinct(operator_pubkey: bytes, *, root_pubkey: bytes | None = None,
                   home_pubkeys: Mapping[Any, Any] | None = None, other: Mapping[str, Any] | None = None) -> None:
    """The operator key is a role of its own: refuse one that is the root key, a home key, or any
    other named key of the run (``other``: name -> bytes or hex)."""
    op = bytes(operator_pubkey)

    def _b(v: Any) -> bytes:
        return bytes.fromhex(v) if isinstance(v, str) else bytes(v)

    if root_pubkey is not None and op == bytes(root_pubkey):
        raise ValueError(f"legacy_trunk_home.{SEALED_KEY} equals the root key: the operator key that resumes a halted "
                         "fragment is a separate key")
    for holder, pub in (home_pubkeys or {}).items():
        if op == _b(pub):
            raise ValueError(f"legacy_trunk_home.{SEALED_KEY} equals the home key of holder {holder}: a home may not "
                             "resume its own halt")
    for name, pub in (other or {}).items():
        if pub and op == _b(pub):
            raise ValueError(f"legacy_trunk_home.{SEALED_KEY} equals {name}: the operator key that resumes a halted "
                             "fragment is a separate key")


def statement_body(*, run_id: str, run_epoch: int, fragment_id: int, halt_version: int, halt_digest: str) -> dict:
    return {"schema": STATEMENT_SCHEMA, "run_id": str(run_id), "run_epoch": int(run_epoch),
            "fragment_id": int(fragment_id), "halt_version": int(halt_version), "halt_digest": str(halt_digest)}


def statement_bytes(body: Mapping[str, Any]) -> bytes:
    """The signed bytes: a domain tag, then the six fields as sorted compact JSON."""
    clean = statement_body(run_id=body["run_id"], run_epoch=body["run_epoch"], fragment_id=body["fragment_id"],
                           halt_version=body["halt_version"], halt_digest=body["halt_digest"])
    return STATEMENT_DOMAIN + json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_statement(seed: bytes, *, run_id: str, run_epoch: int, fragment_id: int, halt_version: int,
                   halt_digest: str) -> dict:
    """The operator's statement as the tool writes it: the body, the signature and the signing public key."""
    body = statement_body(run_id=run_id, run_epoch=run_epoch, fragment_id=fragment_id, halt_version=halt_version,
                          halt_digest=halt_digest)
    sk = SigningKey(bytes(seed))
    return dict(body, sig_hex=sk.sign(statement_bytes(body)).signature.hex(), pubkey_hex=bytes(sk.verify_key).hex())


def sig_to_stats(sig: bytes) -> dict[str, float]:
    sig = bytes(sig)
    if len(sig) != 64:
        raise HaltResumeError(REFUSED_MALFORMED, "an Ed25519 signature is 64 bytes")
    return {f"{STAT_SIG_PREFIX}{i:02d}": float(int.from_bytes(sig[4 * i:4 * i + 4], "big")) for i in range(SIG_WORDS)}


def sig_from_stats(stats: Mapping[str, Any]) -> bytes | None:
    """The signature a resume record carries, or None when a word is missing or is no 32 bit whole number."""
    out = bytearray()
    for i in range(SIG_WORDS):
        raw = stats.get(f"{STAT_SIG_PREFIX}{i:02d}")
        if raw is None:
            return None
        val = float(raw)
        if not val.is_integer() or not 0 <= val < 2 ** 32:
            return None
        out += int(val).to_bytes(4, "big")
    return bytes(out)


def is_stop_record(record: Any) -> bool:
    stats = getattr(record, "stats", None) or {}
    return str(getattr(record, "reason", "")) == "halt" and float(stats.get(STAT_STOP, 0.0) or 0.0) == 1.0


def is_resume_record(record: Any) -> bool:
    return str(getattr(record, "kind", "")) == "NOOP" and str(getattr(record, "reason", "")) == REASON_RESUME


@dataclass(frozen=True)
class HaltResumeAuthority:
    """What a home needs to judge a resume statement: the run it serves and the sealed operator key."""
    run_id: str
    pubkey: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.pubkey, (bytes, bytearray)) or len(self.pubkey) != 32:
            raise ValueError("the operator public key is 32 bytes")
        object.__setattr__(self, "pubkey", bytes(self.pubkey))
        object.__setattr__(self, "run_id", str(self.run_id))

    def verify_signature(self, sig: bytes, *, run_epoch: int, fragment_id: int, halt_version: int, halt_digest: str) -> bool:
        body = statement_body(run_id=self.run_id, run_epoch=run_epoch, fragment_id=fragment_id,
                              halt_version=halt_version, halt_digest=halt_digest)
        try:
            VerifyKey(self.pubkey).verify(statement_bytes(body), bytes(sig))
            return True
        except (BadSignatureError, ValueError, TypeError):
            return False

    def check_statement(self, statement: Any, *, run_epoch: int, fragment_id: int, halt_version: int,
                        halt_digest: str) -> bytes:
        """The statement's signature when it resumes exactly this halt, else HaltResumeError with the reason.
        Every field is compared before the signature, so a refusal names what was wrong."""
        if not isinstance(statement, Mapping):
            raise HaltResumeError(REFUSED_MALFORMED, "a resume statement is a JSON object")
        try:
            if str(statement.get("schema", "")) != STATEMENT_SCHEMA:
                raise HaltResumeError(REFUSED_MALFORMED, f"the statement's schema is not {STATEMENT_SCHEMA!r}")
            s_run, s_epoch = str(statement["run_id"]), int(statement["run_epoch"])
            s_frag, s_ver, s_dig = int(statement["fragment_id"]), int(statement["halt_version"]), str(statement["halt_digest"])
            sig = bytes.fromhex(str(statement["sig_hex"]))
        except HaltResumeError:
            raise
        except (KeyError, ValueError, TypeError) as exc:
            raise HaltResumeError(REFUSED_MALFORMED, f"the statement cannot be read: {exc!r}") from None
        if len(sig) != 64:
            raise HaltResumeError(REFUSED_MALFORMED, "the statement's signature is not 64 bytes")
        if s_run != self.run_id or s_epoch != int(run_epoch):
            raise HaltResumeError(REFUSED_WRONG_RUN, f"the statement names run {s_run!r} epoch {s_epoch}; this is "
                                                     f"{self.run_id!r} epoch {int(run_epoch)}")
        if s_frag != int(fragment_id):
            raise HaltResumeError(REFUSED_WRONG_FRAGMENT, f"the statement names fragment {s_frag}, not {int(fragment_id)}")
        if s_ver != int(halt_version):
            raise HaltResumeError(REFUSED_WRONG_VERSION, f"the statement names the halt at version {s_ver}; fragment "
                                                         f"{int(fragment_id)} is halted at version {int(halt_version)}")
        if s_dig != str(halt_digest):
            raise HaltResumeError(REFUSED_WRONG_DIGEST, "the statement names another state than the one this fragment halted at")
        if not self.verify_signature(sig, run_epoch=run_epoch, fragment_id=fragment_id, halt_version=halt_version,
                                     halt_digest=halt_digest):
            raise HaltResumeError(REFUSED_BAD_SIGNATURE, "the statement is not signed by the sealed operator key")
        return sig

    def verify_record(self, record: Any) -> bool:
        """Whether a resume record carries the operator's signature for the halt just before it."""
        if not is_resume_record(record):
            return False
        sig = sig_from_stats(getattr(record, "stats", None) or {})
        if sig is None:
            return False
        return self.verify_signature(sig, run_epoch=int(record.run_epoch), fragment_id=int(record.fragment_id),
                                     halt_version=int(record.version) - 1, halt_digest=str(record.prev_digest))


def store_key(run_id: str, fragment_id: int) -> str:
    """The control-store row a home reads an operator's statement from (one row per fragment). The row
    holds the statement as JSON; it needs no protection of its own (the statement is signed, and names its
    halt). A home that starts after the row was written finds it."""
    return f"/{run_id}/trunk/halt_resume/{int(fragment_id)}"
