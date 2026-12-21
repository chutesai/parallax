"""Attestation of learners: the evidence envelope, the attestation classes and their sealed policy.

Selected ONLY by the sealed run-object block ``RunObject['attestation']`` (``enabled: True``). Absent, every
function here that a trusted path calls is a no-op and behaviour is that of the tree before this module.

The protocol in one paragraph. A learner asks the validators for a challenge, builds an ENVELOPE (which
release it claims to run, the verifier nonce derived from the challenges, the session key, a counter and the
digest of its previous envelope, and a platform evidence blob that covers all of those), signs it with its
session key and hands it to the validators. Every validator verifies it on its own and remembers a verdict
keyed by the envelope digest. The admission request carries that digest (the existing ``attestation_digest``
field); the admission record the quorum signs carries it too, plus an ``attestation_ref`` naming the CLASS,
the release and the device. After admission the learner RENEWS: an envelope with the next counter, chained to
the last by digest, presented to its relay with its session heartbeat; a relay refuses the session of a
learner whose renewal is overdue or whose release or device a signed statement has revoked.

Classes (what each proves and does not prove is in TRUST_ATTEST.md):
  measured-tpm   a TPM quote over the measured boot of a sealed image, endorsement key chained to a pinned
                 vendor root, attestation key shown to live in that TPM by credential activation
  enclave-key    a key held by a Mac's Secure Enclave plus the application's code-signing identity
  software       a key on disk. Says nothing about the code. The development and fallback class.
  none           no evidence at all

Torch-free; canonical CBOR; every ratio is an integer in parts per million.
"""
from __future__ import annotations

import hashlib
import hmac as _hmac
import json
import math
from typing import Any, Callable, Mapping, Sequence

from mesh.trust import release_manifest as _release_manifest
from mesh.wire import cbor, ed25519, ids
from mesh.wire.status import DynError, DynStatus as D

PPM = 1_000_000

CLASS_MEASURED_TPM = "measured-tpm"
CLASS_ENCLAVE_KEY = "enclave-key"
CLASS_SOFTWARE = "software"
CLASS_NONE = "none"
CLASSES = (CLASS_MEASURED_TPM, CLASS_ENCLAVE_KEY, CLASS_SOFTWARE, CLASS_NONE)
# Classes whose evidence is rooted in hardware the volunteer does not fully control. Everything else is
# "non-attested": the operator's view reports its share of every merge.
ATTESTED_CLASSES = (CLASS_MEASURED_TPM, CLASS_ENCLAVE_KEY)
# Key kinds of the transport lane that a class may be sealed to receive.
KEY_KINDS = ("model_at_rest", "update")
WHEN_ALONE = ("allow", "refuse")
# Every key of the sealed block; the production policy table has one row for each (``attestation.<key>``).
POLICY_KEYS = ("v", "enabled", "classes", "ceiling_when_alone", "renewal_period_ms", "renewal_grace_ms",
               "challenge_ttl_ms", "release_keys", "tpm", "mac", "runtime_required")

DOMAIN_ENVELOPE = b"mesh.attestation.envelope.v1\x00"
DOMAIN_NONCE = b"mesh.attestation.nonce.v1\x00"
DOMAIN_QUALIFYING = b"mesh.attestation.qualifying.v1\x00"
DOMAIN_CHALLENGE = b"mesh.attestation.challenge.v1\x00"
DOMAIN_CHALLENGE_KEY = b"mesh.attestation.challenge_key.v1\x00"
DOMAIN_SOFTWARE = b"mesh.attestation.software.v1\x00"
DOMAIN_MAC = b"mesh.attestation.mac.v1\x00"
DOMAIN_REVOCATION = b"mesh-attest-revocation/1\n"
DOMAIN_RELEASE = _release_manifest.DOMAIN_RELEASE   # the release lane's signing prefix (RELEASE_LAYOUT.md 3.4)

# Switches of the Mac package lane's platform verifier (mesh/control/attestation_mac.py reads them from the
# sealed ``attestation.mac``; absent = that verifier's strict default). An ad hoc build is deliberately not
# sealable.
MAC_OPTIONAL_BOOLS = ("require_sip", "refuse_debugger", "refuse_vm", "require_learner_running",
                      "require_attested_bundle_version")
MAC_OPTIONAL_SECONDS = ("max_evidence_age_s", "attestation_grace_s")
MAC_PROOF_ADHOC = "proof_adhoc_cdhash"      # PROOF policy: accept ONE ad hoc signed build by its code directory hash
MAC_NO_TEAM = "ADHOC-PROOF"                 # the team_id that must stand beside it (no Team is sealed)

KEY_REVOCATION = "attest-revocation"
ZERO32 = bytes(32)
MAX_ENVELOPE_BYTES = 1 << 20           # decoded envelope (the evidence blob of a TPM carries an event log)
MAX_ENVELOPE_WIRE_BYTES = 176 * 1024   # compressed, as it travels to the admission service
MAX_REF_BYTES = 512
MAX_CHALLENGES = 64
MAX_REVOKED = 4096
MAX_RELEASE_KEYS = 16

DEFAULT_RENEWAL_PERIOD_MS = 600_000
DEFAULT_RENEWAL_GRACE_MS = 120_000
DEFAULT_CHALLENGE_TTL_MS = 120_000


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


class AttestationRefused(DynError):
    """Evidence or a session was refused; ``reason`` is the stable name operators count and tests assert."""

    def __init__(self, reason: str, detail: str = "", *, status: D = D.REFUSED_AUTH) -> None:
        super().__init__(status, f"attestation refused: {reason}" + (f" ({detail})" if detail else ""))
        self.reason = str(reason)


# --------------------------------------------------------------------------- sealed policy

def default_class_row() -> dict[str, Any]:
    return {"trunk_ceiling_ppm": PPM, "expert_ceiling_ppm": PPM, "max_contributors": 0, "keys": []}


def validate_policy(policy: Any, run_object: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate ``RunObject['attestation']``. Unknown fields are refused: a typo must not seal a weaker run."""
    _require(type(policy) is dict, D.REFUSED_POLICY, "attestation must be a map")
    extra = set(policy) - set(POLICY_KEYS)
    _require(not extra, D.UNKNOWN_FIELD, f"unknown attestation fields: {sorted(extra)}")
    _require(type(policy.get("v")) is int and policy["v"] == 1, D.REFUSED_POLICY, "attestation.v must be 1")
    _require(type(policy.get("enabled")) is bool, D.REFUSED_POLICY, "attestation.enabled must be bool")
    classes = policy.get("classes")
    _require(type(classes) is dict and 1 <= len(classes) <= len(CLASSES), D.REFUSED_POLICY,
             "attestation.classes must name at least one admitted class")
    for name, row in classes.items():
        _require(name in CLASSES, D.REFUSED_POLICY, f"unknown attestation class {name!r}")
        _require(type(row) is dict and set(row) == {"trunk_ceiling_ppm", "expert_ceiling_ppm",
                                                    "max_contributors", "keys"},
                 D.REFUSED_POLICY, f"attestation.classes[{name!r}] fields")
        for k in ("trunk_ceiling_ppm", "expert_ceiling_ppm"):
            _require(type(row[k]) is int and 0 <= row[k] <= PPM, D.REFUSED_POLICY,
                     f"attestation.classes[{name!r}].{k} must be 0..{PPM}")
        _require(type(row["max_contributors"]) is int and 0 <= row["max_contributors"] <= 65536,
                 D.REFUSED_POLICY, f"attestation.classes[{name!r}].max_contributors must be 0..65536")
        keys = row["keys"]
        _require(type(keys) is list and all(k in KEY_KINDS for k in keys) and keys == sorted(set(keys)),
                 D.REFUSED_POLICY, f"attestation.classes[{name!r}].keys must be sorted unique of {KEY_KINDS}")
    if "ceiling_when_alone" in policy:
        _require(policy["ceiling_when_alone"] in WHEN_ALONE, D.REFUSED_POLICY,
                 f"attestation.ceiling_when_alone must be in {WHEN_ALONE}")
    period = policy.get("renewal_period_ms", DEFAULT_RENEWAL_PERIOD_MS)
    grace = policy.get("renewal_grace_ms", DEFAULT_RENEWAL_GRACE_MS)
    ttl = policy.get("challenge_ttl_ms", DEFAULT_CHALLENGE_TTL_MS)
    _require(type(period) is int and 2_000 <= period <= 86_400_000, D.REFUSED_POLICY,
             "attestation.renewal_period_ms must be 2000..86400000")
    _require(type(grace) is int and 1_000 <= grace <= period, D.REFUSED_POLICY,
             "attestation.renewal_grace_ms must be 1000..renewal_period_ms")
    _require(type(ttl) is int and 2_000 <= ttl <= 3_600_000, D.REFUSED_POLICY,
             "attestation.challenge_ttl_ms must be 2000..3600000")
    rk = policy.get("release_keys")
    _require(type(rk) is dict and set(rk) == {"k", "keys"}, D.REFUSED_POLICY,
             "attestation.release_keys must be {k, keys}")
    keys = rk["keys"]
    _require(type(keys) is list and 1 <= len(keys) <= MAX_RELEASE_KEYS
             and all(type(k) is bytes and len(k) == 32 for k in keys) and keys == sorted(set(keys)),
             D.REFUSED_POLICY, "attestation.release_keys.keys must be sorted unique 32-byte Ed25519 keys")
    _require(type(rk["k"]) is int and 1 <= rk["k"] <= len(keys), D.REFUSED_POLICY,
             "attestation.release_keys.k must be 1..len(keys)")
    pins = (run_object or {}).get("release_pins") if isinstance(run_object, Mapping) else None
    if isinstance(pins, Mapping) and isinstance(pins.get("keys"), list):
        # the release lane's own pins, when sealed, are the same keys: two lists that can drift apart would
        # let a release be signed for one purpose and not the other
        pinned = sorted(bytes.fromhex(str(e.get("ed25519_pub_hex", ""))) for e in pins["keys"])
        _require(pinned == keys and int(pins.get("k", 0)) == rk["k"], D.REFUSED_POLICY,
                 "attestation.release_keys must equal the sealed release_pins keys and threshold")
    if "runtime_required" in policy:
        rr = policy["runtime_required"]
        _require(type(rr) is list and rr == sorted(set(rr)) and all(c in classes for c in rr), D.REFUSED_POLICY,
                 "attestation.runtime_required must be a sorted list of admitted classes")
    if "tpm" in policy:
        tpm = policy["tpm"]
        _require(type(tpm) is dict and {"vendor_root_sha256", "pcrs"} <= set(tpm) <= {"vendor_root_sha256", "pcrs", "firmware_pcrs"},
                 D.REFUSED_POLICY, "attestation.tpm must be {vendor_root_sha256, pcrs[, firmware_pcrs]}")
        roots = tpm["vendor_root_sha256"]
        _require(type(roots) is list and 1 <= len(roots) <= 64
                 and all(type(r) is bytes and len(r) == 32 for r in roots) and roots == sorted(set(roots)),
                 D.REFUSED_POLICY, "attestation.tpm.vendor_root_sha256 must be sorted unique 32-byte digests")
        pcrs = tpm["pcrs"]
        _require(type(pcrs) is list and 1 <= len(pcrs) <= 24 and all(type(i) is int and 0 <= i < 24 for i in pcrs)
                 and pcrs == sorted(set(pcrs)), D.REFUSED_POLICY, "attestation.tpm.pcrs must be sorted unique 0..23")
        # what the verifier judges by content (boot applications, Secure Boot, the image) must be SIGNED by
        # the TPM: a PCR left out of the quote is whatever the presenter writes in the log
        _require({4, 7, 11} <= set(pcrs), D.REFUSED_POLICY, "attestation.tpm.pcrs must hold 4, 7 and 11")
        if "firmware_pcrs" in tpm:
            # rows of the firmware PCRs 0 to 3 of machines the owner captured (see attestation_tpm.check_firmware)
            rows = tpm["firmware_pcrs"]
            _require(type(rows) is list and 1 <= len(rows) <= 64
                     and all(type(r) is list and len(r) == 4
                             and all(type(v) is bytes and len(v) == 32 for v in r) for r in rows)
                     and rows == sorted(rows) and len({tuple(r) for r in rows}) == len(rows),
                     D.REFUSED_POLICY,
                     "attestation.tpm.firmware_pcrs must be 1..64 sorted unique rows [PCR 0, PCR 1, PCR 2, PCR 3] of 32-byte values")
            _require({0, 1, 2, 3} <= set(pcrs), D.REFUSED_POLICY,
                     "attestation.tpm.firmware_pcrs is sealed: attestation.tpm.pcrs must hold 0, 1, 2 and 3")
    _require(CLASS_MEASURED_TPM not in classes or "tpm" in policy, D.REFUSED_POLICY,
             "attestation.classes admits measured-tpm but attestation.tpm (vendor roots, PCRs) is not sealed")
    if "mac" in policy:
        mac = policy["mac"]
        _require(type(mac) is dict and {"team_id", "require_platform_attestation"} <= set(mac)
                 and set(mac) <= {"team_id", "require_platform_attestation", MAC_PROOF_ADHOC} | set(MAC_OPTIONAL_BOOLS) | set(MAC_OPTIONAL_SECONDS),
                 D.REFUSED_POLICY,
                 "attestation.mac must be {team_id, require_platform_attestation} and, optionally, "
                 + ", ".join(MAC_OPTIONAL_BOOLS + MAC_OPTIONAL_SECONDS))
        for k in MAC_OPTIONAL_BOOLS:
            _require(k not in mac or type(mac[k]) is bool, D.REFUSED_POLICY, f"attestation.mac.{k} must be bool")
        for k in MAC_OPTIONAL_SECONDS:
            _require(k not in mac or (type(mac[k]) is int and 1 <= mac[k] <= 366 * 86400), D.REFUSED_POLICY,
                     f"attestation.mac.{k} must be a number of seconds, 1 to one year")
        _require(type(mac["team_id"]) is str and 1 <= len(mac["team_id"]) <= 32, D.REFUSED_POLICY,
                 "attestation.mac.team_id")
        if MAC_PROOF_ADHOC in mac:
            # A PROOF policy only: one application build that carries NO Team at all (ad hoc signed on a
            # development Mac) is accepted by its exact code directory hash. Nothing of Apple vouches for
            # such a build: the key cannot be sealed together with the platform attestation, nor into a
            # production launch, and the Team named beside it must be the marker that no Team is sealed.
            pa = mac[MAC_PROOF_ADHOC]
            _require(type(pa) is str and len(pa) == 40 and all(c in "0123456789abcdef" for c in pa), D.REFUSED_POLICY,
                     f"attestation.mac.{MAC_PROOF_ADHOC} must be one code directory hash (40 lowercase hex)")
            _require(mac["require_platform_attestation"] is False and mac["team_id"] == MAC_NO_TEAM, D.REFUSED_POLICY,
                     f"attestation.mac.{MAC_PROOF_ADHOC} is a proof policy: require_platform_attestation must be false "
                     f"and team_id must be {MAC_NO_TEAM!r}")
            _require(not (isinstance(run_object, Mapping) and bool(run_object.get("production_launch"))), D.REFUSED_POLICY,
                     f"attestation.mac.{MAC_PROOF_ADHOC} accepts an application nobody signed: never in a production launch")
        else:
            _require(mac["team_id"] != MAC_NO_TEAM, D.REFUSED_POLICY,
                     f"attestation.mac.team_id {MAC_NO_TEAM!r} is the marker of the ad hoc proof policy and names no Team")
        _require(type(mac["require_platform_attestation"]) is bool, D.REFUSED_POLICY,
                 "attestation.mac.require_platform_attestation must be bool")
    _require(CLASS_ENCLAVE_KEY not in classes or "mac" in policy, D.REFUSED_POLICY,
             "attestation.classes admits enclave-key but attestation.mac (team id) is not sealed")
    return policy


def policy_from_template(block: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed block from a launch template or a spec, where keys and digests may be hex text (JSON has
    no bytes): release keys and vendor root digests become bytes, sorted. Nothing else is touched; the
    result still has to pass ``validate_policy``."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in dict(block).items()}
    unhex = lambda x: bytes.fromhex(x) if isinstance(x, str) else bytes(x)
    if isinstance(out.get("release_keys"), dict) and isinstance(out["release_keys"].get("keys"), list):
        out["release_keys"]["keys"] = sorted(unhex(k) for k in out["release_keys"]["keys"])
    if isinstance(out.get("tpm"), dict) and isinstance(out["tpm"].get("vendor_root_sha256"), list):
        out["tpm"]["vendor_root_sha256"] = sorted(unhex(r) for r in out["tpm"]["vendor_root_sha256"])
    if isinstance(out.get("tpm"), dict) and isinstance(out["tpm"].get("firmware_pcrs"), list):
        out["tpm"]["firmware_pcrs"] = sorted([unhex(v) for v in row] for row in out["tpm"]["firmware_pcrs"])
    if isinstance(out.get("classes"), dict):
        out["classes"] = {c: dict(r) for c, r in out["classes"].items()}
    return out


def policy_to_template(block: Mapping[str, Any]) -> dict[str, Any]:
    """The inverse of ``policy_from_template``: the block with its keys and digests as hex text, for a JSON
    launch template or spec."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in dict(block).items()}
    tohex = lambda x: x.hex() if isinstance(x, (bytes, bytearray)) else str(x)
    if isinstance(out.get("release_keys"), dict) and isinstance(out["release_keys"].get("keys"), list):
        out["release_keys"]["keys"] = [tohex(k) for k in out["release_keys"]["keys"]]
    if isinstance(out.get("tpm"), dict) and isinstance(out["tpm"].get("vendor_root_sha256"), list):
        out["tpm"]["vendor_root_sha256"] = [tohex(r) for r in out["tpm"]["vendor_root_sha256"]]
    if isinstance(out.get("tpm"), dict) and isinstance(out["tpm"].get("firmware_pcrs"), list):
        out["tpm"]["firmware_pcrs"] = [[tohex(v) for v in row] for row in out["tpm"]["firmware_pcrs"]]
    if isinstance(out.get("classes"), dict):
        out["classes"] = {c: dict(r) for c, r in out["classes"].items()}
    return out


def optional(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The sealed policy if attestation is sealed AND enabled, else None."""
    if not isinstance(run_object, Mapping):
        return None
    p = run_object.get("attestation")
    if type(p) is dict and p.get("enabled") is True:
        return p
    return None


def is_enabled(run_object: Mapping[str, Any] | None) -> bool:
    return optional(run_object) is not None


def class_row(policy: Mapping[str, Any], cls: str) -> dict[str, Any] | None:
    row = policy["classes"].get(cls)
    return dict(row) if row is not None else None


def class_admitted(run_object: Mapping[str, Any], cls: str) -> bool:
    p = optional(run_object)
    return p is not None and cls in p["classes"]


def class_may_receive(run_object: Mapping[str, Any], cls: str, key_kind: str) -> bool:
    """May a session of this class be handed this kind of key (the transport lane asks before it releases
    the model-at-rest key or the update key)? With attestation not sealed the answer is the old one: yes."""
    _require(key_kind in KEY_KINDS, D.REFUSED_POLICY, f"unknown key kind {key_kind!r}")
    p = optional(run_object)
    if p is None:
        return True
    row = p["classes"].get(cls)
    return row is not None and key_kind in row["keys"]


def periods(policy: Mapping[str, Any]) -> tuple[int, int, int]:
    return (int(policy.get("renewal_period_ms", DEFAULT_RENEWAL_PERIOD_MS)),
            int(policy.get("renewal_grace_ms", DEFAULT_RENEWAL_GRACE_MS)),
            int(policy.get("challenge_ttl_ms", DEFAULT_CHALLENGE_TTL_MS)))


def _binding_of(run_object: Mapping[str, Any]) -> dict[str, str]:
    return {k: run_object[k] for k in ("run_genesis_id", "run_id", "lineage_id")}


# --------------------------------------------------------------------------- challenges and nonce

def challenge_key(secret_seed: bytes) -> bytes:
    """A verifier's challenge key, derived from a secret only it holds (a validator's signing seed, a
    relay's process secret). Challenges are then stateless: the verifier recomputes them."""
    return hashlib.sha256(DOMAIN_CHALLENGE_KEY + bytes(secret_seed)).digest()


def subject_digest(kind: str, subject: Mapping[str, bytes] | None) -> bytes:
    """What a challenge is issued FOR beyond the participant: the keys the evidence will be made with.
    For a TPM: the endorsement and attestation public areas, so a challenge handed out for one attestation
    key cannot be answered with another."""
    subj = {k: bytes(v) for k, v in sorted((subject or {}).items())}
    return hashlib.sha256(cbor.encode({"kind": str(kind), "subject": subj})).digest()


def compute_challenge(key: bytes, run_object: Mapping[str, Any], *, verifier: str, participant_id: str,
                      subject: bytes, bucket: int) -> bytes:
    msg = cbor.encode({"binding": _binding_of(run_object), "verifier": str(verifier),
                       "participant_id": str(participant_id), "subject": bytes(subject), "bucket": int(bucket)})
    return _hmac.new(bytes(key), DOMAIN_CHALLENGE + msg, "sha256").digest()


def challenge_matches(key: bytes, run_object: Mapping[str, Any], *, verifier: str, participant_id: str,
                      subject: bytes, c: bytes, now_ms: int, ttl_ms: int) -> bool:
    """A challenge is fresh while it is this verifier's for the current or the previous time bucket, so
    its age is under two ttl."""
    bucket = int(now_ms) // int(ttl_ms)
    return any(_hmac.compare_digest(bytes(c), compute_challenge(
        key, run_object, verifier=verifier, participant_id=participant_id, subject=subject, bucket=b))
        for b in (bucket, bucket - 1))


def nonce_of(challenges: Sequence[Mapping[str, Any]]) -> bytes:
    """The verifier nonce of an envelope: one value every challenged verifier can check contains its own."""
    return hashlib.sha256(DOMAIN_NONCE + cbor.encode(
        [{"verifier": str(c["verifier"]), "c": bytes(c["c"])} for c in challenges])).digest()


# --------------------------------------------------------------------------- envelope

def qualifying_data(payload: Mapping[str, Any]) -> bytes:
    """The 32 bytes the PLATFORM evidence must cover (a TPM quote's qualifying data; what a Secure Enclave
    or a software key signs). It binds the run, the release claimed, the participant and its session key,
    the verifier nonce and the place in the continuity chain."""
    body = {
        "binding": payload["binding"], "release": bytes(payload["release"]),
        "participant_id": str(payload["participant_id"]), "session_pubkey": bytes(payload["session_pubkey"]),
        "nonce": bytes(payload["nonce"]), "counter": int(payload["counter"]), "prev": bytes(payload["prev"]),
    }
    if payload.get("kem"):
        # the digest of the learner's key-agreement public key (the transport lane's hybrid KEM key), when
        # the learner binds one: the platform evidence then covers it too
        body["kem"] = bytes(payload["kem"])
    return hashlib.sha256(DOMAIN_QUALIFYING + cbor.encode(body)).digest()


def qualifying_body(payload: Mapping[str, Any]) -> bytes:
    """The encoded body whose digest (under DOMAIN_QUALIFYING) is ``qualifying_data(payload)``. A platform
    evidence tool that is bound to ONE session key per boot (the Spark image's) is given this body, reads
    the session key in it, and computes the 32 qualifying bytes itself: it quotes no nonce of the caller's
    choosing."""
    body = {
        "binding": payload["binding"], "release": bytes(payload["release"]),
        "participant_id": str(payload["participant_id"]), "session_pubkey": bytes(payload["session_pubkey"]),
        "nonce": bytes(payload["nonce"]), "counter": int(payload["counter"]), "prev": bytes(payload["prev"]),
    }
    if payload.get("kem"):
        body["kem"] = bytes(payload["kem"])
    raw = cbor.encode(body)
    assert hashlib.sha256(DOMAIN_QUALIFYING + raw).digest() == qualifying_data(payload)
    return raw


def envelope_payload(*, run_object: Mapping[str, Any], kind: str, release: bytes, session_pubkey: bytes,
                     challenges: Sequence[Mapping[str, Any]], counter: int, prev: bytes,
                     issued_at_ms: int, kem: bytes | None = None) -> dict[str, Any]:
    """The envelope WITHOUT its evidence: build this, compute ``qualifying_data``, make the platform
    evidence over it, then ``seal_envelope``."""
    _require(kind in CLASSES, D.REFUSED_POLICY, f"unknown attestation class {kind!r}")
    chs = sorted(({"verifier": str(c["verifier"]), "c": bytes(c["c"])} for c in challenges),
                 key=lambda c: c["verifier"])
    out = {
        "v": 1, "kind": str(kind), "binding": _binding_of(run_object), "release": bytes(release),
        "participant_id": ids.participant_id(bytes(session_pubkey)), "session_pubkey": bytes(session_pubkey),
        "challenges": chs, "nonce": nonce_of(chs), "counter": int(counter), "prev": bytes(prev),
        "issued_at_ms": int(issued_at_ms),
    }
    if kem is not None:
        _require(len(bytes(kem)) == 32, D.REFUSED_BINDING, "kem must be the 32-byte SHA-256 of the KEM public key")
        out["kem"] = bytes(kem)
    return out


def seal_envelope(payload: Mapping[str, Any], evidence: bytes, *, sign: Callable[[bytes], bytes],
                  runtime: bytes | None = None) -> bytes:
    """Attach the evidence (and, where a protection library runs in the learner's process, its ``runtime``
    component: mesh.control.attestation_meshguard) and sign with the session key.
    ``sign(message) -> 64-byte Ed25519 signature``."""
    full = dict(payload)
    full["evidence"] = bytes(evidence)
    if runtime:
        full["runtime"] = bytes(runtime)
    sig = sign(DOMAIN_ENVELOPE + cbor.encode(full))
    return cbor.encode({"payload": full, "node_sig": bytes(sig)})


def envelope_digest(raw_signed: bytes) -> bytes:
    """The ``attestation_digest`` of the admission request and record: a digest of the signed envelope."""
    return hashlib.sha256(DOMAIN_ENVELOPE + bytes(raw_signed)).digest()


_PAYLOAD_KEYS = {"v", "kind", "binding", "release", "participant_id", "session_pubkey", "challenges", "nonce",
                 "counter", "prev", "issued_at_ms", "evidence"}


def open_envelope(raw_signed: bytes, *, run_object: Mapping[str, Any]) -> dict[str, Any]:
    """Decode and check everything about an envelope that needs no verifier state: shape, run binding, the
    session key's signature, that the nonce is the digest of the challenges. Returns the payload."""
    if not (isinstance(raw_signed, (bytes, bytearray)) and 0 < len(raw_signed) <= MAX_ENVELOPE_BYTES):
        raise AttestationRefused("attest_malformed", "envelope size out of bounds")
    try:
        obj = cbor.decode(bytes(raw_signed))
    except Exception as exc:
        raise AttestationRefused("attest_malformed", f"not canonical CBOR: {type(exc).__name__}") from None
    if not (type(obj) is dict and set(obj) == {"payload", "node_sig"} and type(obj["payload"]) is dict
            and type(obj["node_sig"]) is bytes and len(obj["node_sig"]) == 64):
        raise AttestationRefused("attest_malformed", "envelope must be {payload, node_sig}")
    p = obj["payload"]
    ok = (_PAYLOAD_KEYS <= set(p) <= (_PAYLOAD_KEYS | {"runtime", "kem"}) and type(p["v"]) is int and p["v"] == 1
          and p["kind"] in CLASSES and type(p.get("runtime", b"")) is bytes and len(p.get("runtime", b"")) <= 4096
          and type(p.get("kem", ZERO32)) is bytes and len(p.get("kem", ZERO32)) == 32
          and type(p["release"]) is bytes and len(p["release"]) == 32
          and type(p["session_pubkey"]) is bytes and len(p["session_pubkey"]) == 32
          and type(p["participant_id"]) is str
          and type(p["nonce"]) is bytes and len(p["nonce"]) == 32
          and type(p["prev"]) is bytes and len(p["prev"]) == 32
          and type(p["counter"]) is int and 0 <= p["counter"] < (1 << 48)
          and type(p["issued_at_ms"]) is int and p["issued_at_ms"] > 0
          and type(p["evidence"]) is bytes
          and type(p["challenges"]) is list and len(p["challenges"]) <= MAX_CHALLENGES
          and all(type(c) is dict and set(c) == {"verifier", "c"} and type(c["verifier"]) is str
                  and type(c["c"]) is bytes and len(c["c"]) == 32 for c in p["challenges"]))
    if not ok:
        raise AttestationRefused("attest_malformed", "envelope fields")
    names = [c["verifier"] for c in p["challenges"]]
    if names != sorted(set(names)):
        raise AttestationRefused("attest_malformed", "challenges must be sorted by unique verifier")
    if p["binding"] != _binding_of(run_object):
        raise AttestationRefused("attest_wrong_run", "the envelope is bound to another run")
    if ids.participant_id(p["session_pubkey"]) != p["participant_id"]:
        raise AttestationRefused("attest_binding", "participant_id is not that of the session key")
    try:
        ed25519.verify(p["session_pubkey"], DOMAIN_ENVELOPE + cbor.encode(p), obj["node_sig"])
    except Exception:
        raise AttestationRefused("attest_binding", "the envelope is not signed by its session key") from None
    if not _hmac.compare_digest(p["nonce"], nonce_of(p["challenges"])):
        raise AttestationRefused("attest_nonce", "the nonce is not the digest of the challenges")
    if (p["counter"] == 0) != (p["prev"] == ZERO32):
        raise AttestationRefused("attest_chain", "counter 0 and an all-zero prev go together")
    return p


def check_freshness(payload: Mapping[str, Any], *, key: bytes, run_object: Mapping[str, Any], verifier: str,
                    subject: bytes, now_ms: int, ttl_ms: int, max_skew_ms: int = 60_000) -> None:
    """This verifier's own challenge is in the envelope and still fresh; the envelope's own time is sane."""
    mine = next((c for c in payload["challenges"] if c["verifier"] == verifier), None)
    if mine is None:
        raise AttestationRefused("attest_challenge_missing", f"no challenge of verifier {verifier!r}")
    if not challenge_matches(key, run_object, verifier=verifier, participant_id=payload["participant_id"],
                             subject=subject, c=mine["c"], now_ms=now_ms, ttl_ms=ttl_ms):
        raise AttestationRefused("attest_challenge_stale",
                                 "the challenge is not one this verifier issued for this subject in the "
                                 "current or the previous period (stale or replayed evidence)")
    if not (int(now_ms) - 2 * int(ttl_ms) - max_skew_ms <= int(payload["issued_at_ms"]) <= int(now_ms) + max_skew_ms):
        raise AttestationRefused("attest_stale", "issued_at_ms is outside the freshness window")


# --------------------------------------------------------------------------- the record's attestation_ref

def encode_ref(*, cls: str, release: bytes, device: bytes, key: bytes, state: bytes = ZERO32,
               runtime: bytes = ZERO32, kem: bytes = ZERO32) -> bytes:
    """What the quorum signs into the admission record beside ``attestation_digest``: the verdict's class,
    the release, the device (digest of its endorsement key / enclave key / software key), the digest of
    the key later renewals must be made with, the digest of the measured state that was verified (a
    TPM's quoted PCR selection and digest: a renewal must quote the same; zeros for the other classes), and
    the digest of the protection library's session (its commitment) when the envelope carried a verified runtime component
    (zeros: none; a renewal must then carry a continuity proof of that same session). ``kem``: the digest
    of the key-agreement public key the admission envelope bound (zeros: none); the transport lane releases
    a key only to the KEM key whose SHA-256 is this."""
    _require(cls in CLASSES, D.REFUSED_POLICY, f"unknown attestation class {cls!r}")
    raw = cbor.encode({"v": 1, "class": cls, "release": bytes(release), "device": bytes(device), "key": bytes(key),
                       "state": bytes(state), "runtime": bytes(runtime), "kem": bytes(kem)})
    _require(len(raw) <= MAX_REF_BYTES, D.REFUSED_LIMIT, "attestation_ref too large")
    return raw


def none_ref() -> bytes:
    return encode_ref(cls=CLASS_NONE, release=ZERO32, device=ZERO32, key=ZERO32)


def decode_ref(raw: bytes | None) -> dict[str, Any]:
    """Decode an ``attestation_ref``. A record without one (admitted before attestation, or by a run that
    does not seal it) is class ``none``."""
    if raw is None or len(raw) == 0:
        return {"v": 1, "class": CLASS_NONE, "release": ZERO32, "device": ZERO32, "key": ZERO32, "state": ZERO32,
                "runtime": ZERO32, "kem": ZERO32}
    try:
        obj = cbor.decode(bytes(raw))
    except Exception:
        raise AttestationRefused("attest_ref_malformed") from None
    if not (type(obj) is dict and set(obj) == {"v", "class", "release", "device", "key", "state", "runtime", "kem"}
            and obj["v"] == 1 and obj["class"] in CLASSES
            and all(type(obj[k]) is bytes and len(obj[k]) == 32
                    for k in ("release", "device", "key", "state", "runtime", "kem"))):
        raise AttestationRefused("attest_ref_malformed")
    return obj


def class_of_record(record_payload: Mapping[str, Any]) -> str:
    return str(decode_ref(record_payload.get("attestation_ref"))["class"])


def kem_bound_in_record(record_payload: Mapping[str, Any], kem_public: bytes) -> bool:
    """Is this key-agreement public key the one the learner's verified admission envelope bound? (The
    question the transport lane asks before it wraps a key to it.) False when the envelope bound none."""
    want = bytes(decode_ref(record_payload.get("attestation_ref"))["kem"])
    return want != ZERO32 and _hmac.compare_digest(want, hashlib.sha256(bytes(kem_public)).digest())


# --------------------------------------------------------------------------- release-key statements

def canonical_json(obj: Any) -> bytes:
    """The release lane's canonical JSON (RELEASE_LAYOUT.md 3.1): sorted keys, no whitespace, one newline."""
    return _release_manifest.canonical_bytes(obj)


def release_manifest_digest(manifest: Mapping[str, Any]) -> bytes:
    """THE release manifest digest (mesh.trust.release_manifest: one function for every lane)."""
    return _release_manifest.manifest_digest(manifest)


def count_release_signatures(policy: Mapping[str, Any], domain: bytes, digest: bytes,
                             signatures: Sequence[bytes]) -> int:
    """How many DISTINCT sealed release keys signed ``domain || digest``. Signatures are detached and carry
    no key id that is trusted: each is tried against every key not yet counted."""
    keys = list(policy["release_keys"]["keys"])
    counted: set[bytes] = set()
    for sig in signatures:
        if not (isinstance(sig, (bytes, bytearray)) and len(sig) == 64):
            continue
        for k in keys:
            if k in counted:
                continue
            try:
                ed25519.verify(k, bytes(domain) + bytes(digest), bytes(sig))
            except Exception:
                continue
            counted.add(k)
            break
    return len(counted)


def require_release_signed(policy: Mapping[str, Any], domain: bytes, digest: bytes,
                           signatures: Sequence[bytes], *, what: str) -> None:
    n = count_release_signatures(policy, domain, digest, signatures)
    if n < int(policy["release_keys"]["k"]):
        raise AttestationRefused("attest_release_signature",
                                 f"{what}: {n} valid release signatures, {policy['release_keys']['k']} required")


def build_revocation(*, run_object: Mapping[str, Any], epoch: int, issued_at_ms: int,
                     releases: Sequence[bytes] = (), devices: Sequence[bytes] = ()) -> bytes:
    """The body of a revocation statement (canonical CBOR), to be signed by a threshold of release keys over
    ``DOMAIN_REVOCATION || sha256(body)``. A statement REPLACES the one before it (higher epoch wins): it
    lists everything revoked, not a change."""
    rel = sorted({bytes(r) for r in releases})
    dev = sorted({bytes(d) for d in devices})
    _require(all(len(x) == 32 for x in rel + dev) and len(rel) + len(dev) <= MAX_REVOKED, D.REFUSED_LIMIT,
             "revocation entries must be 32-byte digests")
    _require(type(epoch) is int and epoch >= 1, D.REFUSED_BINDING, "revocation epoch must be >= 1")
    return cbor.encode({"v": 1, "binding": _binding_of(run_object), "epoch": int(epoch),
                        "issued_at_ms": int(issued_at_ms), "releases": rel, "devices": dev})


def seal_revocation(body: bytes, signatures: Sequence[bytes]) -> bytes:
    return cbor.encode({"body": bytes(body), "sigs": sorted(bytes(s) for s in signatures)})


def revocation_signing_message(body: bytes) -> bytes:
    return DOMAIN_REVOCATION + hashlib.sha256(bytes(body)).digest()


def verify_revocation(raw: bytes, *, run_object: Mapping[str, Any]) -> dict[str, Any]:
    policy = optional(run_object)
    _require(policy is not None, D.REFUSED_POLICY, "attestation is not sealed")
    try:
        obj = cbor.decode(bytes(raw))
        body_raw = obj["body"]
        body = cbor.decode(body_raw)
        sigs = obj["sigs"]
    except Exception:
        raise AttestationRefused("attest_revocation_malformed") from None
    ok = (type(body) is dict and set(body) == {"v", "binding", "epoch", "issued_at_ms", "releases", "devices"}
          and body["v"] == 1 and type(body["epoch"]) is int and body["epoch"] >= 1
          and type(sigs) is list and len(sigs) <= MAX_RELEASE_KEYS
          and all(type(l) is list and len(l) <= MAX_REVOKED and all(type(x) is bytes and len(x) == 32 for x in l)
                  for l in (body["releases"], body["devices"])))
    if not ok:
        raise AttestationRefused("attest_revocation_malformed")
    if body["binding"] != _binding_of(run_object):
        raise AttestationRefused("attest_wrong_run", "revocation statement of another run")
    require_release_signed(policy, DOMAIN_REVOCATION, hashlib.sha256(bytes(body_raw)).digest(), sigs,
                           what="revocation statement")
    return body


class RevocationView:
    """The newest verified revocation statement a process has seen. Never goes back to a lower epoch: a
    store that serves an older statement (or none) does not un-revoke anything in this process."""

    def __init__(self, run_object: Mapping[str, Any]) -> None:
        self.ro = run_object
        self.epoch = 0
        self.releases: frozenset[bytes] = frozenset()
        self.devices: frozenset[bytes] = frozenset()
        self.refused = 0

    def offer(self, raw: bytes | None) -> bool:
        """Take a statement read from anywhere. Returns True when it replaced the held one."""
        if not raw:
            return False
        try:
            body = verify_revocation(raw, run_object=self.ro)
        except DynError:
            self.refused += 1
            return False
        if int(body["epoch"]) <= self.epoch:
            return False
        self.epoch = int(body["epoch"])
        self.releases = frozenset(body["releases"])
        self.devices = frozenset(body["devices"])
        return True

    def check(self, ref: Mapping[str, Any]) -> None:
        if bytes(ref["release"]) in self.releases:
            raise AttestationRefused("attest_release_revoked", bytes(ref["release"]).hex()[:16], status=D.REVOKED)
        if bytes(ref["device"]) in self.devices:
            raise AttestationRefused("attest_device_revoked", bytes(ref["device"]).hex()[:16], status=D.REVOKED)


# --------------------------------------------------------------------------- class ceilings in a merge

def _sealed_class(class_of: Mapping[str, str], key: Any) -> str:
    """The class of a contributor for the ceilings: a name that is not one of the classes is ``none``."""
    c = class_of.get(key, CLASS_NONE)
    return c if c in CLASSES else CLASS_NONE


def _capped_classes(ceilings_ppm: Mapping[str, int]) -> dict[str, float]:
    """Classes under a ceiling, as shares. ``none`` is at 0 when the caller's table does not name it."""
    capped = {c: int(p) / PPM for c, p in ceilings_ppm.items() if int(p) < PPM}
    if CLASS_NONE not in ceilings_ppm:
        capped[CLASS_NONE] = 0.0
    return capped


def _cap_order(members: Sequence[str], order_seed: bytes) -> list[str]:
    """The order in which the members of a class keep their place under a contributor cap. With a seed (the
    cohort's own name: its round, fragment or item) the order is drawn per cohort, the same at every home;
    without one, sorted keys (which an attacker who chooses its identity can always head)."""
    if not order_seed:
        return sorted(members)
    return sorted(members, key=lambda k: (hashlib.sha256(bytes(order_seed) + b"\x00" + str(k).encode()).digest(), str(k)))


def cap_class_weight_shares(weights: Mapping[str, float], class_of: Mapping[str, str],
                            ceilings_ppm: Mapping[str, int], *, max_contributors: Mapping[str, int] | None = None,
                            when_alone: str = "allow", order_seed: bytes = b"") -> tuple[dict[str, float], dict[str, Any]]:
    """Hold each attestation class to its sealed share of a cohort's weight.

    This is the update guards' own cohort cap (``mesh.guards.intake.cap_young_cohort_weight_share``: scale a
    group down until its combined share is the cap, when anything outside the group carries weight) applied
    per class, repeated until every class is at or under its ceiling. It is not a second mechanism.

    A ceiling cannot be met by scaling when nothing outside the capped classes carries weight (a cohort of
    only ``software`` learners under a 20% ceiling still has 100% software weight). Then, sealed
    ``ceiling_when_alone``: "refuse" gives every capped class zero weight so the round merges nothing from
    them; "allow" takes the classes with the HIGHEST ceiling present as what the others are measured
    against (every class under them is held to its ceiling), leaves those highest classes as they are and
    reports them in ``exceeded`` (the operator's alarm).

    Returns (weights, report). ``report`` = {"shares_ppm": {class: realised share}, "exceeded": [classes over
    their ceiling], "dropped": [keys dropped by a contributor cap], "alone": bool}.
    """
    from mesh.guards.intake import cap_young_cohort_weight_share

    out = {k: max(0.0, float(v)) for k, v in weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    dropped: list[str] = []
    for cls, limit in sorted((max_contributors or {}).items()):
        if int(limit) <= 0:
            continue
        members = _cap_order([k for k in out if _sealed_class(class_of, k) == cls], order_seed)
        for k in sorted(members[int(limit):]):
            dropped.append(k)
            del out[k]
    capped = _capped_classes(ceilings_ppm)
    # A class sealed at 0 (or not admitted by the run: ceilings_for gives it 0) is never merged, alone or not.
    zero = {c for c in capped if capped[c] <= 0.0}
    out = {k: v for k, v in out.items() if _sealed_class(class_of, k) not in zero}
    present = {_sealed_class(class_of, k) for k in out}
    free = sum(v for k, v in out.items() if _sealed_class(class_of, k) not in capped)
    alone = bool(out) and free <= 0.0 and any(c in capped for c in present)
    to_cap = {c for c in capped if capped[c] > 0.0}
    if alone and when_alone == "refuse":
        out = {}
    else:
        if alone:
            # no full-ceiling class in this cohort: the classes with the highest ceiling present stand
            # where it would, and every class under them is held to its ceiling against them
            top = max(capped[c] for c in present)
            to_cap = {c for c in to_cap if c in present and capped[c] < top}
        for _ in range(64):
            changed = False
            for cls in sorted(to_cap):
                members = {k for k in out if _sealed_class(class_of, k) == cls}
                if not members:
                    continue
                nxt = cap_young_cohort_weight_share(out, young_keys=members, max_young_share=capped[cls])
                if any(abs(nxt[k] - out[k]) > 1e-15 * max(1.0, out[k]) for k in members):
                    changed = True
                out = nxt
            if not changed:
                break
    total = sum(out.values())
    shares = {c: 0 for c in CLASSES}
    if total > 0.0:
        for k, v in out.items():
            c = _sealed_class(class_of, k)
            shares[c] = shares.get(c, 0) + v
        shares = {c: int(round(v / total * PPM)) for c, v in shares.items()}
    # one part per thousand of slack: the cap is computed in floating point and reported in integers
    exceeded = sorted(c for c in capped if shares.get(c, 0) > int(capped[c] * PPM) + 1000)
    return out, {"shares_ppm": shares, "exceeded": exceeded, "dropped": dropped, "alone": alone}


def cap_class_contributor_counts(keys: Sequence[str], class_of: Mapping[str, str], ceilings_ppm: Mapping[str, int],
                                 *, max_contributors: Mapping[str, int] | None = None,
                                 when_alone: str = "allow", order_seed: bytes = b"") -> tuple[list[str], dict[str, Any]]:
    """The ceilings as a share of the NUMBER of contributors, for aggregations that ignore weights (the
    expert lane's trimmed mean and median: every surviving contributor counts the same there, so a weight
    cap would do nothing). Each capped class keeps at most floor(c / (1 - c) x others) members, in the
    order of ``_cap_order``; ``others`` = contributors of uncapped classes, or with none of those in the
    cohort (and "allow") the contributors of the highest-ceiling classes present. Returns (kept keys,
    report as ``cap_class_weight_shares``)."""
    ks = sorted(str(k) for k in keys)
    cls_of = lambda k: _sealed_class(class_of, k)  # noqa: E731
    dropped: list[str] = []
    kept = list(ks)
    for cls, limit in sorted((max_contributors or {}).items()):
        if int(limit) > 0:
            members = _cap_order([k for k in kept if cls_of(k) == cls], order_seed)
            dropped += sorted(members[int(limit):])
            kept = [k for k in kept if k not in set(members[int(limit):])]
    capped = _capped_classes(ceilings_ppm)
    zero = {c for c in capped if capped[c] <= 0.0}          # sealed at 0: never in a fold, alone or not
    dropped += [k for k in kept if cls_of(k) in zero]
    kept = [k for k in kept if cls_of(k) not in zero]
    free = sum(1 for k in kept if cls_of(k) not in capped)
    alone = bool(kept) and free == 0 and any(cls_of(k) in capped for k in kept)
    to_cap = set(capped)
    if alone and when_alone == "refuse":
        dropped += kept
        kept = []
    else:
        if alone:
            # as in cap_class_weight_shares: the highest-ceiling classes present are what the rest is held against
            top = max(capped[cls_of(k)] for k in kept)
            to_cap = {c for c in capped if capped[c] < top}
            free = sum(1 for k in kept if cls_of(k) not in to_cap)
        for cls in sorted(to_cap):
            members = _cap_order([k for k in kept if cls_of(k) == cls], order_seed)
            allowed = int(math.floor(capped[cls] / (1.0 - capped[cls]) * free + 1e-9)) if capped[cls] > 0.0 else 0
            drop = set(members[allowed:])
            dropped += sorted(drop)
            kept = [k for k in kept if k not in drop]
    shares = {c: 0 for c in CLASSES}
    for k in kept:
        shares[cls_of(k)] = shares.get(cls_of(k), 0) + 1
    shares = {c: int(round(v / len(kept) * PPM)) if kept else 0 for c, v in shares.items()}
    exceeded = sorted(c for c in capped if shares.get(c, 0) > int(capped[c] * PPM) + 1000)
    return kept, {"shares_ppm": shares, "exceeded": exceeded, "dropped": dropped, "alone": alone}


def ceilings_for(policy: Mapping[str, Any], lane: str) -> tuple[dict[str, int], dict[str, int]]:
    """(ceilings, contributor caps) by class for ``lane`` in ("trunk", "expert"). A class the run does not
    admit has ceiling 0: its weight is never merged, whatever an old record says."""
    key = "trunk_ceiling_ppm" if lane == "trunk" else "expert_ceiling_ppm"
    ceil = {c: 0 for c in CLASSES}
    caps = {c: 0 for c in CLASSES}
    for c, row in policy["classes"].items():
        ceil[c] = int(row[key])
        caps[c] = int(row["max_contributors"])
    return ceil, caps
