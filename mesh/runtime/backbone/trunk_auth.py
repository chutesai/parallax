"""Ed25519 fleet-identity authentication for the legacy trunk home gRPC lane.

Binds:
  1. Learner trunk contributions (``TrunkSubmitEnvelope``) to the dynamic
     fleet's admitted Ed25519 ``node.key`` and ``control-service``-signed
     ``join.token`` (derived ``node_id`` must match ``participant_id(pubkey)``).
  2. Home lease claims, re-claims, releases, publications, absolutes, and
     checkpoints (``TrunkLease``, ``TrunkLeaseRelease``, ``TrunkPublishVersion``,
     ``TrunkPutAbsolute``, ``TrunkPutCheckpoint``) to the ceremony-signed
     Ed25519 ``home_pubkeys[holder_id]``.
  3. Published version records and absolutes returned on ``TrunkFetchVersion``
     and ``TrunkFetchAbsolute`` to an Ed25519 home signature verified by
     learners against the signed ``RunObject``'s ``legacy_trunk_home.home_pubkeys``
     before any install is accepted.

Fails closed on any missing, malformed, expired, mismatched, or invalid proof.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import cache_budget as _cb
from mesh.node_supervisor.node_key import decode_libp2p_private, encode_libp2p_private, open_node_key
from mesh.wire import cbor, envelope as wire_env, ids

NODE_AUTH_HEADER = "x-mesh-trunk-node-auth"
LEARNER_VOUCH_HEADER = "x-mesh-learner-vouch-proof"
HOME_AUTH_HEADER = "x-mesh-trunk-home-auth"
RECORD_SIG_HEADER = "x-mesh-trunk-record-sig"
# The home's second signature on a put: it covers the content ids of the
# bytes sent (the plain home header covers fragment, version and digest only).
HOME_CONTENT_AUTH_HEADER = "x-mesh-trunk-home-content-auth"
HOME_CONTENT_RPC_SUFFIX = "#content"
RECORD_PROOFS_TRAILER = "x-mesh-trunk-record-proofs"

_DOMAIN_SUBMIT = b"mesh-trunk-submit-v1\0"
_DOMAIN_SUBMIT_WIRE = b"mesh-trunk-submit-wire-v1\0"
_DOMAIN_HOME_RPC = b"mesh-trunk-home-rpc-v1\0"
_DOMAIN_RECORD = b"mesh-trunk-record-v1\0"


class TrunkAuthError(PermissionError):
    """Fail-closed authentication or authorization failure on the trunk lane."""


def run_requires_home_signatures(run_object: Any) -> bool:
    """True when the sealed run object marks a run whose homes and learners must hold the registered
    home keys: open admission is on (learners from the general public), or the trunk home parameters
    name the signing mode (``legacy_trunk_home.auth_mode == "fleet_ed25519"``, written out; an absent
    key is not a statement). In such a run a home does not start, and a learner installs no record,
    without keys to verify what a relay hands over. A run that seals neither keeps the legacy
    behaviour (nothing to verify with, said in a warning)."""
    if not isinstance(run_object, Mapping):
        return False
    from mesh.control import open_admission as _OA

    if _OA.is_enabled(run_object):
        return True
    lth = run_object.get("legacy_trunk_home")
    return isinstance(lth, Mapping) and str(lth.get("auth_mode", "")) == "fleet_ed25519"


def node_id_for_pubkey(pubkey: bytes) -> int:
    """Deterministic 31-bit trunk node_id derived from the fleet's participant_id(pubkey)."""
    pid = ids.participant_id(bytes(pubkey))
    digest = hashlib.blake2b(pid.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def load_ed25519_keypair(path: str | os.PathLike) -> tuple[bytes, bytes]:
    """Load ``(seed_32b, pubkey_32b)`` from either a libp2p ``node.key`` or a raw 32-byte seed file."""
    p = Path(path)
    if p.is_dir():
        mat = open_node_key(p)
        return mat.seed, mat.public_key
    raw = p.read_bytes()
    if len(raw) == 32:
        pub = bytes(SigningKey(raw).verify_key)
        return raw, pub
    return decode_libp2p_private(raw)


def write_ed25519_keypair(path: str | os.PathLike, seed: bytes | None = None) -> tuple[bytes, bytes]:
    """Write a 0600 libp2p Ed25519 keypair file and return ``(seed, pubkey)``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(SigningKey.generate()) if seed is None else bytes(seed)
    blob = encode_libp2p_private(raw)
    pub = bytes(SigningKey(raw).verify_key)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, blob)
        os.fsync(fd)
    finally:
        os.close(fd)
    return raw, pub


def _packet_cids_digest(packets: Sequence[tuple[str, str, bytes]]) -> str:
    h = hashlib.sha256()
    for cls, kind, data in sorted(
        ((str(c), str(k), bytes(d)) for c, k, d in packets),
        key=lambda item: (item[0], item[1]),
    ):
        h.update(cls.encode("utf-8"))
        h.update(b"\0")
        h.update(kind.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def _canonical_f64_hex(val: Any) -> str:
    f = float(val)
    if not math.isfinite(f):
        raise TrunkAuthError(f"non-finite scalar in submit envelope: {val!r}")
    if f == 0.0:
        f = 0.0  # normalize -0.0 to +0.0
    return struct.pack(">d", f).hex()


SCALARS_BINDING_VERSION = 2


def scalars_binding_version(payload: Mapping[str, Any]) -> int:
    """The binding a node-auth header declares: 0 none; 1 the earlier binding (``scalars_bound: true``
    alone: weights, lane norms, grant ids); 2 the current one (``scalars_bound: true`` with
    ``scalars_binding: 2``: those plus the envelope's control fields). The markers only select which
    digest the verifier recomputes; the digest itself is inside the signature, so a relay that rewrites
    a marker only makes the signature fail."""
    if not payload.get("scalars_bound", False):
        return 0
    marker = payload.get("scalars_binding")
    return 2 if (type(marker) is int and marker == SCALARS_BINDING_VERSION) else 1


def _submit_scalars_digest(env_dict: Mapping[str, Any], *, version: int = 1) -> str:
    """Canonical SHA-256 digest binding c_tokens, c_steps, and every lane's (g_norm, e_norm).

    ``version=2`` also binds every control field of the envelope a trunk home acts on and that the
    submit preimage does not name by itself: run_epoch, term, base_digest, fragment_generation, density,
    density_epoch, step_s, the nominal batch declaration and the pacing report. Without them a relay
    could, for example, raise ``fragment_generation`` on an honest learner's offer and lock the
    learner's later offers out at the home. Absent optional fields bind as their defaults."""
    lanes_raw = env_dict.get("lanes") or ()
    canon_lanes = sorted(
        (
            [
                str(ln.get("cls", "")),
                _canonical_f64_hex(ln.get("g_norm", 0.0)),
                _canonical_f64_hex(ln.get("e_norm", 0.0)),
            ]
            for ln in lanes_raw
            if isinstance(ln, Mapping)
        ),
        key=lambda item: item[0],
    )
    doc: dict[str, Any] = {
        "c_steps": int(env_dict.get("c_steps", 0)),
        "c_tokens": int(env_dict.get("c_tokens", 0)),
        "lanes": canon_lanes,
    }
    raw_gids = env_dict.get("grant_ids")
    if raw_gids:
        doc["grant_ids"] = [str(g) for g in raw_gids]
    if env_dict.get("state_root"):      # sealed spot_state_commitment: the commitment is inside what the learner signs
        doc["state_root"] = str(env_dict["state_root"])
    if env_dict.get("data_span"):       # sealed spot_data_span: the batches the window trained on are inside what the learner signs
        doc["data_span"] = str(env_dict["data_span"])
    if int(version) >= 2:
        doc["control"] = {
            "run_epoch": int(env_dict.get("run_epoch", 0) or 0),
            "term": int(env_dict.get("term", 0) or 0),
            "base_digest": str(env_dict.get("base_digest", "") or ""),
            "fragment_generation": int(env_dict.get("fragment_generation", 0) or 0),
            "density": _canonical_f64_hex(env_dict.get("density", 0.0) or 0.0),
            "density_epoch": int(-1 if env_dict.get("density_epoch") is None else env_dict["density_epoch"]),
            "step_s": _canonical_f64_hex(env_dict.get("step_s", 0.0) or 0.0),
            "nominal_tokens_per_step": int(env_dict.get("nominal_tokens_per_step", 0) or 0),
            "nominal_sequence": int(env_dict.get("nominal_sequence", 0) or 0),
            "pacing": [_canonical_f64_hex(v) for v in (env_dict.get("pacing") or ())],
        }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _submit_wire_preimage(*, run_id: str, fragment_id: int, version: int, node_id: int, incarnation: int,
                          offer_id: str, wire_sha256: str, ts_ms: int) -> bytes:
    """What a learner signs about the frames AS UPLOADED when they differ from the frames it built
    (the sealed compact offer coding): a relay checks this signature before it expands anything."""
    body = json.dumps(
        {"run_id": str(run_id), "fragment_id": int(fragment_id), "version": int(version), "node_id": int(node_id),
         "incarnation": int(incarnation), "offer_id": str(offer_id), "wire_sha256": str(wire_sha256),
         "ts_ms": int(ts_ms)},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return _DOMAIN_SUBMIT_WIRE + body


def _submit_preimage(
    *,
    run_id: str,
    fragment_id: int,
    version: int,
    node_id: int,
    incarnation: int,
    offer_id: str,
    packets_sha256: str,
    ts_ms: int,
    participant_incarnation: int | None = None,
    scalars_sha256: str | None = None,
) -> bytes:
    doc: dict[str, Any] = {
        "run_id": str(run_id),
        "fragment_id": int(fragment_id),
        "version": int(version),
        "node_id": int(node_id),
        "incarnation": int(incarnation),
        "offer_id": str(offer_id),
        "packets_sha256": str(packets_sha256),
        "ts_ms": int(ts_ms),
    }
    if participant_incarnation is not None:
        doc["participant_incarnation"] = int(participant_incarnation)
    if scalars_sha256 is not None:
        doc["scalars_sha256"] = str(scalars_sha256)
    body = json.dumps(
        doc,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _DOMAIN_SUBMIT + body


def _home_rpc_preimage(
    *,
    rpc: str,
    run_id: str,
    holder_id: int,
    detail: Mapping[str, Any],
    ts_ms: int,
) -> bytes:
    detail_sha = hashlib.sha256(
        json.dumps(detail, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    body = json.dumps(
        {
            "rpc": str(rpc),
            "run_id": str(run_id),
            "holder_id": int(holder_id),
            "detail_sha256": detail_sha,
            "ts_ms": int(ts_ms),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _DOMAIN_HOME_RPC + body


def _extract_peer_cert_node_uris(context: Any) -> list[str]:
    """If the gRPC context carries a peer TLS certificate, return any node identity SAN URIs."""
    if context is None or not hasattr(context, "auth_context"):
        return []
    try:
        ac = context.auth_context() or {}
    except Exception:
        return []
    pem_vals = ac.get("x509_pem_cert")
    if not pem_vals:
        return []
    pem = pem_vals[0]
    if isinstance(pem, str):
        pem = pem.encode("utf-8")
    try:
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(bytes(pem))
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        uris = list(san.get_values_for_type(x509.UniformResourceIdentifier))
        return [
            str(u) for u in uris
            if str(u).startswith(("urn:parallax:node:", "urn:mesh:node:"))
        ]
    except Exception:
        return []


def _record_preimage(
    *,
    run_id: str,
    run_epoch: int,
    fragment_id: int,
    version: int,
    prev_digest: str,
    digest: str,
    blob_cid: str,
    kind: str,
) -> bytes:
    body = json.dumps(
        {
            "run_id": str(run_id),
            "run_epoch": int(run_epoch),
            "fragment_id": int(fragment_id),
            "version": int(version),
            "prev_digest": str(prev_digest),
            "digest": str(digest),
            "blob_cid": str(blob_cid),
            "kind": str(kind),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _DOMAIN_RECORD + body


_DOMAIN_RECORD_TERM = b"mesh-trunk-record-v2\0"
# The fields of a proof made before the term was covered. A proof with only these says nothing about
# the term (or about any record field its signature leaves out) and is refused wherever a proof is checked.
RECORD_PROOF_TERM_FIELDS = ("term", "term_sig_hex")
# Records per fetch page while proofs travel in the trailer: a proof with both signatures is about
# 430 bytes, and the trailer of one page must stay under the 8 KiB a gRPC peer accepts for certain.
RECORD_PROOF_PAGE_MAX = 16


def _record_term_preimage(*, run_id: str, rec: Mapping[str, Any]) -> bytes:
    """What a home signs so that a relay can change NOTHING in a record it carries.

    The first signature (``_record_preimage``) covers run, run epoch, fragment, version, the two
    digests, the blob id and the kind. It does not cover ``term``, ``reason``, ``final``,
    ``contributors``, ``stats``, ``reduction``, ``code_version`` or ``env_digest``. This one covers the
    term by name and every field of the record through the hash of the record as the relay stores and
    serves it (the canonical JSON whose hash already travels, unsigned, beside it)."""
    from mesh.runtime.canonical_root import canonical_json

    plain = json.loads(json.dumps(dict(rec)))
    body = json.dumps(
        {
            "run_id": str(run_id),
            "run_epoch": int(rec["run_epoch"]),
            "term": int(rec["term"]),
            "fragment_id": int(rec["fragment_id"]),
            "version": int(rec["version"]),
            "prev_digest": str(rec["prev_digest"]),
            "digest": str(rec["digest"]),
            "blob_cid": str(rec.get("blob_cid", "")),
            "kind": str(rec["kind"]),
            "record_sha256": hashlib.sha256(canonical_json(plain)).hexdigest(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _DOMAIN_RECORD_TERM + body


def verify_record_proof_term(pubkey: bytes, proof: Mapping[str, Any], *, run_id: str, rec: Mapping[str, Any]) -> int:
    """The signed term of ``rec``, or TrunkAuthError. One check for the relay (at publish and at mirror)
    and for the learner: the proof must carry the term signature, name the record's term, and the
    signature by ``pubkey`` must cover this exact record. A proof made without the term is refused,
    never taken as covering one."""
    if any(proof.get(name) in (None, "") for name in RECORD_PROOF_TERM_FIELDS):
        raise TrunkAuthError("record proof does not cover the term (made without the term signature)")
    try:
        term = int(proof["term"])
        rec_term = int(rec["term"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("record proof term is malformed") from exc
    if isinstance(proof["term"], bool) or term != rec_term:
        raise TrunkAuthError(f"record proof is signed for term {proof['term']!r}, the record says {rec_term}")
    try:
        msg = _record_term_preimage(run_id=run_id, rec=rec)
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("record is malformed for its proof") from exc
    _verify(pubkey, msg, str(proof["term_sig_hex"]))
    return term


def verify_relayed_record(
    *, run_id: str, home_pubkeys: Mapping[Any, bytes], record: Mapping[str, Any],
    proofs_by_key: Mapping[str, Mapping[str, Any]], term_grants: Any = None,
) -> int:
    """THE check of a version record taken from a relay, or TrunkAuthError. Returns the signed term.

    A relay is trusted to be available, not to say who wrote something. Whoever takes a record
    from a relay (a learner polling, hydrating or reading a capture policy record; a trunk home
    replaying the records above a checkpoint, replaying from genesis, or adopting a fragment) calls
    this one function with the run's registered home keys (holder id -> Ed25519 public key): the
    relay must show a proof for exactly this record, made by a registered holder with that holder's
    registered key, whose first signature covers the chain fields and whose second covers the term
    by name and every other field of the record by hash. A record without such a proof is refused.
    There is no other path: ``LearnerTrunkAuth.verify_record_proof`` and ``RecordProofVerifier`` (the
    home's) both end here."""
    try:
        fragment_id, version = int(record["fragment_id"]), int(record["version"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("record is malformed for its proof") from exc
    key = f"{fragment_id}:{version}"
    proof = proofs_by_key.get(key) if isinstance(proofs_by_key, Mapping) else None
    if not isinstance(proof, Mapping):
        raise TrunkAuthError(f"missing authorized home signature for record {key}")
    holder = str(proof.get("holder_id", ""))
    expected_pub = None
    for registered, pub in home_pubkeys.items():       # holder ids are ints in some sources, strings in others
        if str(registered) == holder:
            expected_pub = bytes(pub)
            break
    if expected_pub is None:
        raise TrunkAuthError(f"unauthorized trunk home holder_id={holder!r} for record {key}")
    if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
        raise TrunkAuthError(f"trunk home pubkey mismatch for holder_id={holder!r}")
    try:
        msg = _record_preimage(
            run_id=run_id,
            run_epoch=int(record["run_epoch"]),
            fragment_id=fragment_id,
            version=version,
            prev_digest=str(record["prev_digest"]),
            digest=str(record["digest"]),
            blob_cid=str(record.get("blob_cid", "")),
            kind=str(record["kind"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TrunkAuthError("record is malformed for its proof") from exc
    _verify(expected_pub, msg, str(proof.get("sig_hex", "")))
    term = verify_record_proof_term(expected_pub, proof, run_id=run_id, rec=record)
    if term_grants is not None:
        # Sealed legacy_trunk_home.signed_terms: a registered home's signature is not enough. The term it
        # signed at must be granted to that home key by the validators (mesh.runtime.trunk_term_grant);
        # the grant rides with the proof, or with the page, and proves itself.
        require_granted_term(term_grants, fragment_id, term, expected_pub, proof, proofs_by_key)
    return term


TERM_GRANT_FIELD = "grant_b64"       # in a record proof: the grant of the record's (fragment, term)
TERM_GRANTS_KEY = "grants"           # in a page's proofs: "<fragment>:<term>" -> grant, said once per page
TERM_GRANTS_PER_PAGE = 2             # a page that spans a change of term says two; a relay sends no more
                                     # (and ends the page before a record of a third term: page_within_grants)
TERM_REQUEST_HEADER = "x-mesh-trunk-lease-term"       # on a lease call: the term the home holds grants for
TERM_GRANTS_TRAILER = "x-mesh-trunk-term-grants"      # on a head reply: {"<fragment>:<term>": grant}
TERM_GRANT_PUT_RPCS = ("TrunkPutAbsolute", "TrunkPutCheckpoint")
HEAD_GRANT_WINDOW_S = 600.0
HEAD_GRANTS_MAX = 6
HEAD_GRANTS_MAX_CHARS = 5120
RECORD_PROOF_PAGE_MAX_WITH_GRANTS = 8


def proofs_with_grants(proofs_by_key: Mapping[str, Any]) -> dict[str, Any]:
    """A page's proofs as a relay sent them (each grant said once, under ``TERM_GRANTS_KEY``) with every
    proof given back the grant of its term: what a relay that mirrors the page checks and stores."""
    page = proofs_by_key.get(TERM_GRANTS_KEY) if isinstance(proofs_by_key, Mapping) else None
    out = {k: v for k, v in dict(proofs_by_key or {}).items() if k != TERM_GRANTS_KEY}
    # bounded by what one page of records can ever need (one grant per record), not by what an honest
    # relay sends: a page saying more grants than that is malformed and gives its proofs nothing
    if not isinstance(page, Mapping) or len(page) > RECORD_PROOF_PAGE_MAX_WITH_GRANTS:
        return out
    for key, proof in out.items():
        if isinstance(proof, Mapping) and TERM_GRANT_FIELD not in proof:
            b64 = page.get(f"{str(key).split(':', 1)[0]}:{proof.get('term')}")
            if isinstance(b64, str):
                out[key] = dict(proof, **{TERM_GRANT_FIELD: b64})
    return out


def require_granted_term(term_grants: Any, fragment_id: int, term: int, signer_pub: bytes,
                         proof: Mapping[str, Any], proofs_by_key: Mapping[str, Any] | None = None) -> None:
    """TrunkAuthError unless ``term_grants`` (a GrantBook) holds, or is shown here, a validator-signed
    grant of exactly (fragment, term) to ``signer_pub``. Grant bytes offered and not verifying are
    ignored (they prove nothing); only the book's answer counts."""
    import base64

    if not term_grants.allows(int(fragment_id), int(term), signer_pub):
        shown = [proof.get(TERM_GRANT_FIELD)]
        page = proofs_by_key.get(TERM_GRANTS_KEY) if isinstance(proofs_by_key, Mapping) else None
        if isinstance(page, Mapping) and len(page) <= RECORD_PROOF_PAGE_MAX_WITH_GRANTS:
            shown.append(page.get(f"{int(fragment_id)}:{int(term)}"))
        for b64 in shown:
            if isinstance(b64, str) and 0 < len(b64) <= 16384:
                try:
                    term_grants.offer(base64.b64decode(b64, validate=True))
                except Exception:  # noqa: BLE001 - not a grant of this run
                    continue
    if not term_grants.allows(int(fragment_id), int(term), signer_pub):
        raise TrunkAuthError(
            f"record {int(fragment_id)}: term {int(term)} is not granted to the home that signed it")


class RecordProofVerifier:
    """Record verification for a party that only reads records and holds registered home keys: a
    trunk home replaying or adopting from a relay. Same surface the transport asks of a learner's
    auth object (``verify_record_proof``, ``record_terms_verified``), same function behind it."""

    def __init__(self, *, run_id: str, home_pubkeys: Mapping[Any, bytes], term_grants: Any = None) -> None:
        if not home_pubkeys:
            raise TrunkAuthError("a record verifier needs the registered home keys")
        self.run_id = str(run_id)
        self.home_pubkeys = {str(h): bytes(k) for h, k in dict(home_pubkeys).items()}
        self.term_grants = term_grants        # a GrantBook when the run seals signed_terms

    def verify_record_proof(self, *, record: Mapping[str, Any], proofs_by_key: Mapping[str, Mapping[str, Any]],
                            **_chain_fields: Any) -> int:
        return verify_relayed_record(
            run_id=self.run_id, home_pubkeys=self.home_pubkeys, record=record, proofs_by_key=proofs_by_key,
            term_grants=self.term_grants)

    def record_terms_verified(self) -> bool:
        return True


def _sign(seed: bytes, msg: bytes) -> str:
    return SigningKey(bytes(seed)).sign(msg).signature.hex()


def _verify(pubkey: bytes, msg: bytes, sig_hex: str) -> None:
    try:
        sig = bytes.fromhex(str(sig_hex))
    except ValueError as exc:
        raise TrunkAuthError("malformed signature hex") from exc
    if len(sig) != 64:
        raise TrunkAuthError("invalid Ed25519 signature length")
    from mesh.native import native_kernels_enabled
    if native_kernels_enabled(kernel="wire_auth"):
        from mesh.native.wire_auth import ed25519_verify_one
        if ed25519_verify_one(bytes(pubkey), bytes(msg), sig):
            return
        raise TrunkAuthError("invalid Ed25519 signature")
    try:
        VerifyKey(bytes(pubkey)).verify(msg, sig)
    except BadSignatureError as exc:
        raise TrunkAuthError("invalid Ed25519 signature") from exc


def _extract_meta(context: Any, key: str) -> str | None:
    if context is None or not hasattr(context, "invocation_metadata"):
        return None
    md = context.invocation_metadata()
    if not md:
        return None
    key_l = key.lower()
    for item in md:
        k = item[0] if isinstance(item, tuple) else getattr(item, "key", "")
        v = item[1] if isinstance(item, tuple) else getattr(item, "value", "")
        if str(k).lower() == key_l:
            return str(v)
    return None


def _verify_join_token(
    token_bytes: bytes,
    *,
    control_pubkey: bytes,
    expected_pubkey: bytes,
    expected_run_id: str | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Verify a dynamic-fleet ``join.token`` signed by ``control-service``."""
    try:
        verified = wire_env.verify("join-token", token_bytes, control_pubkey)
        body = verified.body
    except TrunkAuthError:
        raise
    except Exception as exc:
        raise TrunkAuthError(f"invalid join token: {exc}") from exc
    if not isinstance(body, dict):
        raise TrunkAuthError("join token body must be a mapping")
    tok_digest = body.get("node_pubkey_digest")
    tok_pub = body.get("node_pubkey")
    if tok_digest is not None:
        if isinstance(tok_digest, str):
            tok_digest = bytes.fromhex(tok_digest)
        expected_digest = hashlib.sha256(bytes(expected_pubkey)).digest()
        if bytes(tok_digest) != expected_digest:
            raise TrunkAuthError("join token node_pubkey_digest does not match caller pubkey")
    elif tok_pub is not None:
        if isinstance(tok_pub, str):
            tok_pub = bytes.fromhex(tok_pub)
        if bytes(tok_pub) != bytes(expected_pubkey):
            raise TrunkAuthError("join token node_pubkey does not match caller pubkey")
    else:
        raise TrunkAuthError("join token missing node_pubkey_digest/node_pubkey")
    if expected_run_id is not None:
        tok_run = body.get("run_id")
        if not tok_run or str(tok_run) != str(expected_run_id):
            raise TrunkAuthError(
                f"join token run_id mismatch: token={tok_run!r} expected={expected_run_id!r}"
            )
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    nb = int(body.get("not_before_unix_ms", 0))
    exp = int(body.get("expiry_unix_ms", 0))
    if nb and now < nb - 60_000:
        raise TrunkAuthError("join token not yet valid")
    if exp and now > exp + 60_000:
        raise TrunkAuthError("join token expired")
    return body


def open_admission_reader_from_env(
    run_object: Mapping[str, Any] | None,
    *,
    control_store: Any = None,
    env: Mapping[str, str] | None = None,
    hwm_path: Path | str | None = None,
    head_log_head_provider: Any = None,
) -> Any | None:
    """Construct ``OpenAdmissionStoreReader`` from ``control_store`` or
    ``MESH_OPEN_ADMISSION_ETCD_ENDPOINTS`` when ``open_admission`` is enabled."""
    if not isinstance(run_object, Mapping):
        return None
    from mesh.control import open_admission as OA, schema as S
    ro = dict(run_object)
    if not OA.is_enabled(ro):
        return None
    part = S.Partition(str(ro["run_id"]), "members")
    env_map = os.environ if env is None else env
    eff_hwm = hwm_path
    if eff_hwm is None:
        raw_hwm = str(env_map.get("MESH_OPEN_ADMISSION_HWM_PATH", "") or "").strip()
        eff_hwm = Path(raw_hwm) if raw_hwm else OA.default_hwm_path(str(ro["run_id"]), part.domain, part.partition)
    if control_store is not None:
        eff_head_prov = head_log_head_provider if head_log_head_provider is not None else OA.make_store_head_log_head_provider(control_store, ro)
        return OA.OpenAdmissionStoreReader(
            control_store, ro, partition=part, hwm_path=eff_hwm, head_log_head_provider=eff_head_prov,
        )
    eps_raw = str(env_map.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "") or "").strip()
    if not eps_raw:
        return None
    from mesh.control.client import EtcdControlStore
    eps = [
        (e if "://" in e else f"http://{e}")
        for e in (x.strip() for x in eps_raw.split(","))
        if e
    ]
    if not eps:
        return None
    cid_hex = str(env_map.get("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", "") or "").strip()
    cid_int = int(cid_hex, 16) if cid_hex else None
    store = EtcdControlStore(eps, timeout=2.0, expected_cluster_id=cid_int)
    from mesh.control.client import follow_members_if_sealed
    follow_members_if_sealed(store, ro)
    eff_head_prov = head_log_head_provider if head_log_head_provider is not None else OA.make_store_head_log_head_provider(store, ro)
    return OA.OpenAdmissionStoreReader(
        store, ro, partition=part, hwm_path=eff_hwm, head_log_head_provider=eff_head_prov,
    )


@dataclass(frozen=True)
class LearnerTrunkAuth:
    """Learner-side Ed25519 signer for contributions and verifier for home publications."""

    run_id: str
    participant_id: str
    node_id: int
    seed: bytes
    pubkey: bytes
    join_token_bytes: bytes | None = None
    home_pubkeys: Mapping[str, bytes] = None  # holder_id -> 32B pubkey
    open_admission_reader: Any = None
    open_admission_cache_ttl_s: float = 5.0
    learner_proof_provider: Any = None  # optional () -> bytes | None for two-tier learner_tier mode
    participant_incarnation: int | None = None  # authoritative members/0 incarnation for open-admission runs
    bind_scalars: bool = False  # True => include c_tokens/c_steps/g_norm/e_norm digest in Ed25519 submit preimage
    # True (set from the sealed run object, ``run_requires_home_signatures``): with no registered home
    # keys every record is REFUSED instead of taken unverified.
    require_home_signatures: bool = False
    term_grants: Any = None  # a trunk_term_grant.GrantBook when the run seals legacy_trunk_home.signed_terms

    def __post_init__(self) -> None:
        derived_pid = ids.participant_id(self.pubkey)
        if derived_pid != self.participant_id:
            raise TrunkAuthError(
                f"node.key participant_id {derived_pid} != admitted participant_id {self.participant_id}"
            )
        derived_nid = node_id_for_pubkey(self.pubkey)
        if derived_nid != int(self.node_id):
            raise TrunkAuthError(
                f"node.key derived node_id {derived_nid} != learner node_id {self.node_id}"
            )
        if self.home_pubkeys is None:
            object.__setattr__(self, "home_pubkeys", {})
        object.__setattr__(self, "_admit_cache", {})

    @staticmethod
    def needs_home_signatures(run_object: Any) -> bool:
        """``run_requires_home_signatures`` under the class's name, for the places that build this
        object directly (the synthetic learner, the simulator): ``require_home_signatures=...``."""
        return run_requires_home_signatures(run_object)

    @classmethod
    def from_runtime(
        cls,
        *,
        run_id: str,
        participant_id: str,
        node_id: int,
        policy: Mapping[str, Any],
        node_key_path: str | os.PathLike | None = None,
        join_token_path: str | os.PathLike | None = None,
        run_object: Mapping[str, Any] | None = None,
        open_admission_reader: Any = None,
        control_store: Any = None,
        learner_proof_provider: Any = None,
        participant_incarnation: int | None = None,
    ) -> "LearnerTrunkAuth":
        key_p = (
            Path(node_key_path)
            if node_key_path is not None
            else Path(
                os.environ.get("MESH_TRUNK_NODE_KEY_FILE")
                or os.environ.get("MESH_NODE_VOLUME", "")
            )
        )
        if not str(key_p) or not key_p.exists():
            raise TrunkAuthError(
                f"fleet_ed25519 trunk auth requires node.key (checked {key_p!r}); fail closed"
            )
        seed, pub = load_ed25519_keypair(key_p)
        tok_bytes = None
        tok_p = (
            Path(join_token_path)
            if join_token_path is not None
            else (
                Path(os.environ["MESH_TRUNK_JOIN_TOKEN_FILE"])
                if os.environ.get("MESH_TRUNK_JOIN_TOKEN_FILE")
                else (key_p / "join.token" if key_p.is_dir() else key_p.parent / "join.token")
            )
        )
        if tok_p.is_file():
            from mesh.control import open_admission as _OA
            raw_tok = tok_p.read_bytes()
            tok_bytes = None if _OA.is_open_admit_token(raw_tok) else raw_tok
        if isinstance(run_object, Mapping):
            # Sealed validator rotation only: the validator set links kept beside this learner's admission
            # record (each is verified from the sealed set; nothing happens in any other run). Without
            # them this process would hold the sealed set and refuse its own admission when the quorum
            # that signed it contains a validator put in later.
            from mesh.control import validator_set as _validator_set
            if _validator_set.enabled(run_object):
                _validator_set.feed_links_file(run_object, tok_p.parent / _validator_set.LINKS_FILE)
        raw_hp = policy.get("home_pubkeys") or {}
        hp = {str(k): bytes.fromhex(str(v)) for k, v in raw_hp.items()}
        reader = open_admission_reader
        if reader is None and run_object is not None:
            reader = open_admission_reader_from_env(run_object, control_store=control_store)
        bind_scalars = False
        if isinstance(run_object, Mapping):
            from mesh.control.update_guards import UpdateGuardsPolicy
            ug_pol = UpdateGuardsPolicy.from_run_object(run_object)
            if ug_pol is not None and ug_pol.require_bound_scalars:
                bind_scalars = True
        return cls(
            term_grants=cls.term_grant_book(run_object),
            run_id=str(run_id),
            participant_id=str(participant_id),
            node_id=int(node_id),
            seed=seed,
            pubkey=pub,
            join_token_bytes=tok_bytes,
            home_pubkeys=hp,
            open_admission_reader=reader,
            learner_proof_provider=learner_proof_provider,
            participant_incarnation=(int(participant_incarnation) if participant_incarnation is not None else None),
            bind_scalars=bind_scalars,
            require_home_signatures=run_requires_home_signatures(run_object),
        )

    def submit_metadata(
        self,
        env_dict: Mapping[str, Any],
        packets: Sequence[tuple[str, str, bytes]],
        *,
        now_ms: int | None = None,
        wire_packets: Sequence[tuple[str, str, bytes]] | None = None,
    ) -> list[tuple[str, str]]:
        ts_ms = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
        pkt_sha = _packet_cids_digest(packets)
        scalars_sha = (
            _submit_scalars_digest(env_dict, version=SCALARS_BINDING_VERSION) if self.bind_scalars else None
        )
        msg = _submit_preimage(
            run_id=self.run_id,
            fragment_id=int(env_dict["fragment_id"]),
            version=int(env_dict["version"]),
            node_id=int(env_dict["node_id"]),
            incarnation=int(env_dict["incarnation"]),
            offer_id=str(env_dict["offer_id"]),
            packets_sha256=pkt_sha,
            ts_ms=ts_ms,
            participant_incarnation=self.participant_incarnation,
            scalars_sha256=scalars_sha,
        )
        payload: dict[str, Any] = {
            "v": 1,
            "participant_id": self.participant_id,
            "node_id": int(self.node_id),
            "pubkey_hex": self.pubkey.hex(),
            "ts_ms": ts_ms,
            "sig_hex": _sign(self.seed, msg),
        }
        if scalars_sha is not None:
            payload["scalars_bound"] = True
            payload["scalars_binding"] = SCALARS_BINDING_VERSION   # 2: weights AND control fields are signed
        if self.participant_incarnation is not None:
            payload["participant_incarnation"] = int(self.participant_incarnation)
        if self.join_token_bytes is not None:
            payload["join_token_b64"] = base64.b64encode(self.join_token_bytes).decode("ascii")
        # The statement over the frames AS UPLOADED goes with EVERY upload (it used to be sent only
        # when the frames go up in another coding than the one signed above).  Its preimage needs
        # no packet bytes at the relay, only the digest named here, so a relay checks on the FIRST
        # frame that the caller holds the key, before it reads a body, and again on the bytes it
        # received before it expands anything.
        wire_sha = _packet_cids_digest(wire_packets) if wire_packets is not None else pkt_sha
        payload["wire_sha256"] = wire_sha
        payload["wire_sig_hex"] = _sign(self.seed, _submit_wire_preimage(
            run_id=self.run_id, fragment_id=int(env_dict["fragment_id"]), version=int(env_dict["version"]),
            node_id=int(env_dict["node_id"]), incarnation=int(env_dict["incarnation"]),
            offer_id=str(env_dict["offer_id"]), wire_sha256=wire_sha, ts_ms=ts_ms,
        ))
        out: list[tuple[str, str]] = [
            (NODE_AUTH_HEADER, json.dumps(payload, sort_keys=True, separators=(",", ":")))
        ]
        if callable(self.learner_proof_provider):
            proof_bytes = self.learner_proof_provider()
            if proof_bytes is not None:
                out.append((LEARNER_VOUCH_HEADER, base64.b64encode(bytes(proof_bytes)).decode("ascii")))
        return out

    def verify_self_admission(self, incarnation: int = 1, *, now_ms: int | None = None) -> dict[str, Any]:
        """Verify this learner's admission & non-revocation via ``open_admission.OpenAdmissionStoreReader``."""
        if self.open_admission_reader is None:
            raise TrunkAuthError("open_admission_reader is not configured on LearnerTrunkAuth")
        from mesh.wire.status import DynError
        try:
            payload, _raw = self.open_admission_reader.verify_participant(
                self.participant_id,
                int(incarnation),
                node_pubkey=self.pubkey,
                now_ms=now_ms,
            )
            cache = getattr(self, "_admit_cache", None)
            if isinstance(cache, dict):
                cache["incarnation"] = int(incarnation)
                cache["checked_at"] = time.monotonic()
                cache["payload"] = payload
            return payload
        except DynError as exc:
            cache = getattr(self, "_admit_cache", None)
            if isinstance(cache, dict):
                cache.clear()
            raise TrunkAuthError(f"learner admission check failed: {exc}") from None

    def ensure_self_admitted(self, incarnation: int = 1, *, cache_ttl_s: float | None = None) -> dict[str, Any] | None:
        """Cached wrapper around ``verify_self_admission`` for the hot submit path.

        Returns None when ``open_admission_reader`` is not configured; otherwise
        verifies against the control store (refreshing at most every ``cache_ttl_s``)
        and raises ``TrunkAuthError`` fail-closed on revocation, expiry, or outage.
        """
        if self.open_admission_reader is None:
            return None
        ttl = float(self.open_admission_cache_ttl_s if cache_ttl_s is None else cache_ttl_s)
        cache = getattr(self, "_admit_cache", None)
        if ttl > 0.0 and isinstance(cache, dict) and cache.get("incarnation") == int(incarnation):
            checked_at = float(cache.get("checked_at", 0.0))
            payload = cache.get("payload")
            if isinstance(payload, dict) and (time.monotonic() - checked_at) < ttl:
                now_ms = int(time.time_ns() // 1_000_000)
                if now_ms < int(payload.get("expires_at_ms", 0)):
                    return payload
        return self.verify_self_admission(incarnation=int(incarnation))

    def verify_record_proof(
        self,
        *,
        run_epoch: int,
        fragment_id: int,
        version: int,
        prev_digest: str,
        digest: str,
        blob_cid: str,
        kind: str,
        proofs_by_key: Mapping[str, Mapping[str, Any]],
        record: Mapping[str, Any] | None = None,
    ) -> int | None:
        """Verify the home's proof for one record through ``verify_relayed_record`` (the one check,
        shared with a trunk home's replay) and return the verified signed term. ``record`` is the
        whole record as received; with registered home keys it is required. Without registered home
        keys nothing is checked (no trunk signatures in use)."""
        if not self.home_pubkeys:
            if self.require_home_signatures:
                raise TrunkAuthError(
                    f"record {int(fragment_id)}:{int(version)}: this run requires home signatures and this "
                    "learner has no registered home keys (legacy_trunk_home.home_pubkeys) to verify one with")
            return None
        if record is None:
            raise TrunkAuthError(
                f"record {int(fragment_id)}:{int(version)}: the whole record is needed to check its proof")
        claimed = (int(run_epoch), int(fragment_id), int(version), str(prev_digest), str(digest), str(blob_cid), str(kind))
        try:
            carried = (int(record["run_epoch"]), int(record["fragment_id"]), int(record["version"]),
                       str(record["prev_digest"]), str(record["digest"]), str(record.get("blob_cid", "")),
                       str(record["kind"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise TrunkAuthError("record is malformed for its proof") from exc
        if carried != claimed:
            raise TrunkAuthError(
                f"record {int(fragment_id)}:{int(version)} does not match the record its proof was asked for")
        return verify_relayed_record(
            run_id=self.run_id, home_pubkeys=self.home_pubkeys, record=record, proofs_by_key=proofs_by_key,
            term_grants=self.term_grants)

    @staticmethod
    def term_grant_book(run_object: Mapping[str, Any] | None) -> Any:
        """What every construction of a learner's auth object passes as ``term_grants``: the grant book
        when the run seals ``legacy_trunk_home.signed_terms``, None otherwise."""
        from mesh.runtime import trunk_term_grant as _term_grant

        return _term_grant.GrantBook(run_object) if _term_grant.enabled(run_object) else None

    def record_terms_verified(self) -> bool:
        """True when ``verify_record_proof`` is in force: registered home keys exist, so every record
        this learner accepts carries a verified signed term. Also True in a run that requires home
        signatures when the keys are missing: every record is then refused, none is believed."""
        return bool(self.home_pubkeys) or bool(self.require_home_signatures)


@dataclass(frozen=True)
class HomeTrunkAuth:
    """Home-side Ed25519 signer for leases, publishes, absolutes, checkpoints, and record proofs."""

    run_id: str
    holder_id: int
    seed: bytes
    pubkey: bytes

    @classmethod
    def from_env(cls, *, run_id: str, holder_id: int, env: Mapping[str, str] | None = None) -> "HomeTrunkAuth | None":
        env = os.environ if env is None else env
        key_file = str(env.get("MESH_TRUNK_HOME_KEY_FILE", "") or "").strip()
        if not key_file:
            if str(env.get("MESH_TRUNK_AUTH_REQUIRED", "0")).strip() == "1":
                raise TrunkAuthError("MESH_TRUNK_AUTH_REQUIRED=1 but MESH_TRUNK_HOME_KEY_FILE is unset")
            return None
        seed, pub = load_ed25519_keypair(key_file)
        return cls(run_id=str(run_id), holder_id=int(holder_id), seed=seed, pubkey=pub)

    def rpc_metadata(self, rpc: str, detail: Mapping[str, Any]) -> list[tuple[str, str]]:
        ts_ms = int(time.time_ns() // 1_000_000)
        msg = _home_rpc_preimage(
            rpc=rpc,
            run_id=self.run_id,
            holder_id=self.holder_id,
            detail=detail,
            ts_ms=ts_ms,
        )
        payload = {
            "v": 1,
            "holder_id": int(self.holder_id),
            "pubkey_hex": self.pubkey.hex(),
            "ts_ms": ts_ms,
            "sig_hex": _sign(self.seed, msg),
        }
        return [(HOME_AUTH_HEADER, json.dumps(payload, sort_keys=True, separators=(",", ":")))]

    def content_metadata(self, rpc: str, detail: Mapping[str, Any]) -> list[tuple[str, str]]:
        """A second home signature that binds the bytes of a put (see
        ``absolute_content_detail`` / ``checkpoint_content_detail``). Sent in
        its own header, so a relay that does not know it ignores it."""
        (_key, value), = self.rpc_metadata(f"{rpc}{HOME_CONTENT_RPC_SUFFIX}", detail)
        return [(HOME_CONTENT_AUTH_HEADER, value)]

    def record_proof_metadata(self, rec: Mapping[str, Any]) -> list[tuple[str, str]]:
        msg = _record_preimage(
            run_id=self.run_id,
            run_epoch=int(rec["run_epoch"]),
            fragment_id=int(rec["fragment_id"]),
            version=int(rec["version"]),
            prev_digest=str(rec["prev_digest"]),
            digest=str(rec["digest"]),
            blob_cid=str(rec.get("blob_cid", "")),
            kind=str(rec["kind"]),
        )
        proof = {
            "v": 1,
            "holder_id": int(self.holder_id),
            "pubkey_hex": self.pubkey.hex(),
            "fragment_id": int(rec["fragment_id"]),
            "version": int(rec["version"]),
            "sig_hex": _sign(self.seed, msg),
        }
        if "term" in rec:
            # the second signature: the term by name and the whole record by hash. Every record a home
            # publishes has a term (check_record). Asked to sign a mapping without one (a caller that
            # hands in only the fields of the first signature) the proof carries no term signature, and
            # is then refused by every relay and learner: it never passes for one that covers a term.
            proof["term"] = int(rec["term"])
            proof["term_sig_hex"] = _sign(self.seed, _record_term_preimage(run_id=self.run_id, rec=rec))
            grants = getattr(self, "term_grants", None)
            raw_grant = grants.get(int(rec["fragment_id"])) if isinstance(grants, Mapping) else None
            if raw_grant:
                # sealed signed_terms: the validators' grant of this (fragment, term) to this home rides
                # with the proof, so whoever checks the record can check the term's holder too
                import base64
                proof[TERM_GRANT_FIELD] = base64.b64encode(bytes(raw_grant)).decode("ascii")
        return [(RECORD_SIG_HEADER, json.dumps(proof, sort_keys=True, separators=(",", ":")))]


def absolute_content_detail(fragment_id: int, version: int, digest: str, blob_cid: str) -> dict:
    """What the home's content signature covers for an absolute put: the
    content id of the exact bytes, beside the fields the plain header signs."""
    return {
        "fragment_id": int(fragment_id), "version": int(version), "digest": str(digest),
        "blob_cid": str(blob_cid),
    }


def checkpoint_content_detail(ckpt: Mapping[str, Any], payload_cids: Mapping[str, str]) -> dict:
    """What the home's content signature covers for a checkpoint put: the
    whole checkpoint row (every payload id in it) and the content id of each
    payload actually sent."""
    from mesh.runtime.canonical_root import canonical_json

    return {
        "fragment_id": int(ckpt["fragment_id"]), "version": int(ckpt["version"]),
        "digest": str(ckpt.get("digest", "")),
        "checkpoint_sha256": hashlib.sha256(canonical_json(dict(ckpt))).hexdigest(),
        "payloads": {str(name): str(cid) for name, cid in sorted(payload_cids.items())},
    }


STORED_STATEMENT_MAX_CHARS = 4096


def verify_stored_checkpoint_statement(
    raw: str | None,
    *,
    run_id: str,
    home_pubkeys: Mapping[int, bytes],
    ckpt: Mapping[str, Any],
    payload_cids: Mapping[str, str],
) -> int:
    """A HOME's check of a checkpoint it read back from a relay: ``raw`` is
    the content statement the writing home sent with its put
    (``HomeTrunkAuth.content_metadata("TrunkPutCheckpoint", ...)``) and the
    relay kept with the row. Returns the holder id that signed it, or raises.

    Verified: the statement names a holder registered in ``home_pubkeys``
    and is signed by exactly that holder's registered key, for this run, over
    ``checkpoint_content_detail(ckpt, payload_cids)``: the whole checkpoint
    row as received (fragment, version, term, digest, every payload id and
    every other field) and the content id of each payload RECEIVED, which the
    caller computes from the bytes.

    A stored statement has no freshness window (the checkpoint may be days
    old); its timestamp is only part of what was signed. Live RPC headers are
    checked by ``RelayTrunkAuthVerifier`` and keep their window: this function
    is never used for them."""
    if not raw:
        raise TrunkAuthError("the checkpoint carries no signed statement of a home")
    if len(str(raw)) > STORED_STATEMENT_MAX_CHARS:
        raise TrunkAuthError("the checkpoint's statement is oversized")
    try:
        payload = json.loads(raw)
    except Exception as exc:
        raise TrunkAuthError("the checkpoint's statement is not JSON") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise TrunkAuthError("the checkpoint's statement has an unknown form")
    try:
        holder = payload["holder_id"]
        ts_ms = payload["ts_ms"]
        if isinstance(holder, bool) or isinstance(ts_ms, bool) or not isinstance(holder, int) or not isinstance(ts_ms, int):
            raise TypeError("not an integer")
        pubkey_hex = str(payload["pubkey_hex"])
        sig_hex = str(payload["sig_hex"])
    except (KeyError, TypeError) as exc:
        raise TrunkAuthError("the checkpoint's statement has an unknown form") from exc
    expected_pub = {int(k): bytes(v) for k, v in dict(home_pubkeys or {}).items()}.get(int(holder))
    if expected_pub is None:
        raise TrunkAuthError(f"the checkpoint's statement names holder {holder}, which is not a registered home")
    if pubkey_hex != expected_pub.hex():
        raise TrunkAuthError(f"the checkpoint's statement is not signed by the registered key of holder {holder}")
    try:
        detail = checkpoint_content_detail(ckpt, payload_cids)
    except Exception as exc:  # noqa: BLE001 - a row the statement cannot cover is a refusal
        raise TrunkAuthError(f"the checkpoint row cannot be checked against its statement: {exc}") from exc
    msg = _home_rpc_preimage(
        rpc=f"TrunkPutCheckpoint{HOME_CONTENT_RPC_SUFFIX}", run_id=str(run_id), holder_id=int(holder),
        detail=detail, ts_ms=int(ts_ms),
    )
    try:
        _verify(expected_pub, msg, sig_hex)
    except TrunkAuthError as exc:
        raise TrunkAuthError(
            f"the statement of holder {holder} does not cover this checkpoint row and these payload bytes: {exc}"
        ) from exc
    return int(holder)


def home_auth_claimed_holder(context: Any) -> int:
    """The holder id a caller's signed home header CLAIMS (-1 without a
    header), for home-only RPCs whose request names no holder. The claim
    only selects which registered home key ``verify_home_rpc`` checks."""
    raw = _extract_meta(context, HOME_AUTH_HEADER)
    if not raw:
        return -1
    try:
        return int(json.loads(raw)["holder_id"])
    except Exception as exc:
        raise TrunkAuthError("malformed x-mesh-trunk-home-auth JSON") from exc


class RelayTrunkAuthVerifier:
    """Relay-side fail-closed verifier and durable record-proof store."""

    def __init__(
        self,
        *,
        require_auth: bool = False,
        control_service_pubkey: bytes | None = None,
        admitted_nodes: Mapping[int, bytes] | None = None,
        home_pubkeys: Mapping[int, bytes] | None = None,
        max_skew_s: float = 300.0,
        proof_db_path: str | os.PathLike | None = None,
        learner_verifier: Any = None,
        clock_ms: Any = None,
        dyn_runtime: Any = None,
        open_admission_cache_ttl_s: float = 2.0,
        require_bound_scalars: bool = False,
    ) -> None:
        self.require_auth = bool(require_auth)
        self.require_bound_scalars = bool(require_bound_scalars)
        self.control_service_pubkey = bytes(control_service_pubkey) if control_service_pubkey else None
        self.admitted_nodes: dict[int, bytes] = {int(k): bytes(v) for k, v in (admitted_nodes or {}).items()}
        self.home_pubkeys: dict[int, bytes] = {int(k): bytes(v) for k, v in (home_pubkeys or {}).items()}
        self.max_skew_ms = int(float(max_skew_s) * 1000)
        self.learner_verifier = learner_verifier
        self._clock_ms = clock_ms
        self._dyn_runtime = dyn_runtime
        self._oa_cache_ttl_s = max(0.0, float(open_admission_cache_ttl_s))
        self._oa_cache: dict[tuple[str, int], tuple[float, bool, str]] = {}
        # Bounded: an unknown key costs one entry, and unknown keys are free to make.
        self.max_open_admission_cache_entries = 8192
        self._oa_reader_cached: tuple[tuple, Any] | None = None
        self._lock = threading.RLock()
        self._proofs: _cb.ByteBoundedOrderedDict = _cb.ByteBoundedOrderedDict("trunk_proofs")
        self._db_path = Path(proof_db_path) if proof_db_path else None
        self._conn: sqlite3.Connection | None = None
        if self._db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS trunk_record_proofs ("
            "run_id TEXT NOT NULL, fragment_id INTEGER NOT NULL, version INTEGER NOT NULL, "
            "proof_json TEXT NOT NULL, PRIMARY KEY (run_id, fragment_id, version))"
        )
        conn.commit()
        self._conn = conn
        if not self._lazy_proofs_enabled():
            for run_id, f, v, pj in conn.execute(
                "SELECT run_id, fragment_id, version, proof_json FROM trunk_record_proofs"
            ):
                key = (str(run_id), int(f), int(v))
                try:
                    proof = json.loads(pj)
                except Exception:
                    continue
                cost = 256 + len(key[0]) + len(pj) * 2
                self._proofs.put_sized(key, proof, cost, max_bytes=_cb.UNBOUNDED_BYTES)

    @staticmethod
    def _lazy_proofs_enabled() -> bool:
        return _cb.relay_cache_bounds_enabled() and _cb.trunk_proofs_lazy_enabled()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @classmethod
    def from_env_or_policy(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        store_path: str | None = None,
        dyn_runtime: Any = None,
    ) -> "RelayTrunkAuthVerifier":
        env = os.environ if env is None else env
        auth_file = str(env.get("MESH_TRUNK_AUTH_FILE", "") or "").strip()
        require_env = str(env.get("MESH_TRUNK_AUTH_REQUIRED", "0")).strip() == "1"
        max_skew_s = float(env.get("MESH_TRUNK_AUTH_MAX_SKEW_S", "300") or 300)
        oa_cache_ttl_s = float(env.get("MESH_TRUNK_OA_CACHE_TTL_S", "2.0") or 2.0)
        proof_db = (Path(store_path).with_suffix(".trunk_proofs.sqlite") if store_path else None)
        learner_verifier = getattr(dyn_runtime, "learner_verifier", None) if dyn_runtime is not None else None
        if dyn_runtime is None:
            eps_raw = str(env.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "") or "").strip()
            ro_path = str(env.get("MESH_OPEN_ADMISSION_RUN_OBJECT", "") or "").strip()
            if eps_raw and ro_path and Path(ro_path).is_file():
                from types import SimpleNamespace
                from mesh.control import open_admission as OA, schema as S, trunk_authority as TA
                from mesh.control.client import EtcdControlStore
                ro = TA.verify_run_object_file(ro_path, env=env)
                if OA.is_enabled(ro):
                    cid_hex = str(env.get("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", "") or "").strip()
                    cid_int = int(cid_hex, 16) if cid_hex else None
                    eps = [
                        (e if "://" in e else f"http://{e}")
                        for e in (x.strip() for x in eps_raw.split(","))
                        if e
                    ]
                    oa_store = EtcdControlStore(eps, timeout=2.0, expected_cluster_id=cid_int)
                    from mesh.control.client import follow_members_if_sealed
                    follow_members_if_sealed(oa_store, ro)
                    dyn_runtime = SimpleNamespace(
                        store=oa_store,
                        ro=ro,
                        members_partition=S.Partition(str(ro["run_id"]), "members"),
                        require_members_row=False,
                    )
        # Sealed update_guards.require_bound_scalars holds whichever way the verifier's keys are
        # provided: an auth file names keys, it does not unseal the run's parameters.
        sealed_req_bound = False
        _sealed_ro = getattr(dyn_runtime, "ro", None) if dyn_runtime is not None else None
        if isinstance(_sealed_ro, Mapping):
            from mesh.control.update_guards import UpdateGuardsPolicy as _UGP
            _ug_pol = _UGP.from_run_object(_sealed_ro)
            sealed_req_bound = bool(_ug_pol is not None and _ug_pol.require_bound_scalars)
        # A run whose homes and learners must hold the registered home keys (open admission, or the
        # signing mode written out: run_requires_home_signatures) is a run whose RELAY requires the
        # signatures too, whatever the relay host's auth file or environment says and whether or not
        # the trunk block names the mode: those can switch signatures on, never off.  Without this a
        # missing statement passes every trunk check of a public run.
        sealed_requires = run_requires_home_signatures(_sealed_ro)
        if auth_file:
            data = json.loads(Path(auth_file).read_text(encoding="utf-8"))
            ctrl_hex = str(data.get("control_service_pubkey_hex", "") or "").strip()
            admitted = {
                int(nid): bytes.fromhex(str(entry["pubkey_hex"] if isinstance(entry, dict) else entry))
                for nid, entry in (data.get("admitted_nodes") or {}).items()
            }
            homes = {
                int(hid): bytes.fromhex(str(hpub))
                for hid, hpub in (data.get("home_pubkeys") or {}).items()
            }
            ctrl_key = bytes.fromhex(ctrl_hex) if ctrl_hex else None
            # The sealed run object's registered home keys, and the control key the relay's verified
            # runtime holds, win over the file's (design ruling: no file named by an environment
            # variable replaces a sealed value; the home reads them in this order already,
            # ops/a1/run_syncer_home.py registered_home_pubkeys). The file still gives what no run
            # object seals: the admitted nodes of the existing tier.
            _sealed_lth = _sealed_ro.get("legacy_trunk_home") if isinstance(_sealed_ro, Mapping) else None
            if isinstance(_sealed_lth, Mapping) and _sealed_lth.get("home_pubkeys"):
                homes = {int(hid): bytes.fromhex(str(hpub)) for hid, hpub in _sealed_lth["home_pubkeys"].items()}
            _sealed_ctrl = getattr(dyn_runtime, "control_pubkey", None) if dyn_runtime is not None else None
            if _sealed_ctrl:
                ctrl_key = bytes(_sealed_ctrl)
            return cls(
                require_auth=bool(data.get("require_auth", True)) or require_env or sealed_requires,
                control_service_pubkey=ctrl_key,
                admitted_nodes=admitted,
                home_pubkeys=homes,
                max_skew_s=max_skew_s,
                proof_db_path=proof_db,
                learner_verifier=learner_verifier,
                dyn_runtime=dyn_runtime,
                open_admission_cache_ttl_s=oa_cache_ttl_s,
                require_bound_scalars=sealed_req_bound,
            )
        if dyn_runtime is not None:
            ro = getattr(dyn_runtime, "ro", None) or {}
            lth = ro.get("legacy_trunk_home") if isinstance(ro, dict) else None
            req_bound = False
            if isinstance(ro, Mapping):
                from mesh.control.update_guards import UpdateGuardsPolicy
                ug_pol = UpdateGuardsPolicy.from_run_object(ro)
                if ug_pol is not None and ug_pol.require_bound_scalars:
                    req_bound = True
            if isinstance(lth, dict) and lth.get("auth_mode", "fleet_ed25519") == "fleet_ed25519":
                ctrl_pub = getattr(dyn_runtime, "control_pubkey", None)
                homes = {
                    int(hid): bytes.fromhex(str(hpub))
                    for hid, hpub in (lth.get("home_pubkeys") or {}).items()
                }
                return cls(
                    require_auth=True,
                    control_service_pubkey=bytes(ctrl_pub) if ctrl_pub else None,
                    admitted_nodes={},
                    home_pubkeys=homes,
                    max_skew_s=max_skew_s,
                    proof_db_path=proof_db,
                    learner_verifier=learner_verifier,
                    dyn_runtime=dyn_runtime,
                    open_admission_cache_ttl_s=oa_cache_ttl_s,
                    require_bound_scalars=req_bound,
                )
        return cls(
            require_auth=require_env or sealed_requires,
            max_skew_s=max_skew_s,
            proof_db_path=proof_db,
            learner_verifier=learner_verifier,
            dyn_runtime=dyn_runtime,
            open_admission_cache_ttl_s=oa_cache_ttl_s,
        )

    def _check_ts(self, ts_ms: int) -> None:
        now_ms = int(time.time_ns() // 1_000_000) if self._clock_ms is None else int(self._clock_ms())
        if abs(now_ms - int(ts_ms)) > self.max_skew_ms:
            raise TrunkAuthError("auth timestamp outside skew window")

    def _oa_cache_put(self, ckey: tuple[str, int], value: tuple[float, bool, str]) -> None:
        """Insert; over the cap, drop expired entries first, then the oldest."""
        with self._lock:
            cache = self._oa_cache
            cache.pop(ckey, None)
            cache[ckey] = value
            cap = max(1, int(self.max_open_admission_cache_entries))
            if len(cache) > cap:
                now = time.monotonic()
                for key in [k for k, v in cache.items() if v[0] <= now]:
                    del cache[key]
                while len(cache) > cap:
                    del cache[next(iter(cache))]

    def _open_admission_reader(self, store: Any, ro: Any, part: Any, hwm_path: Any, head_provider: Any) -> Any:
        """ONE admission store reader per (store, run object, partition): its verified-log state is
        kept between submits instead of being rebuilt for every key that is not in the cache."""
        from mesh.control import open_admission as OA
        with self._lock:
            cached = self._oa_reader_cached
            if (cached is not None and cached[0][0] is store and cached[0][1] is ro
                    and cached[0][2:] == (repr(part), str(hwm_path), head_provider is not None)):
                reader = cached[1]
                reader.head_log_head_provider = head_provider
                return reader
        reader = OA.OpenAdmissionStoreReader(
            store, ro, partition=part, hwm_path=hwm_path, head_log_head_provider=head_provider,
        )
        with self._lock:
            self._oa_reader_cached = ((store, ro, repr(part), str(hwm_path), head_provider is not None), reader)
        return reader

    def _check_open_admission_etcd(
        self,
        *,
        pid: str,
        pub: bytes,
        incarnation: int,
        run_id: str,
        require_admit: bool,
    ) -> None:
        rt = self._dyn_runtime
        if rt is None:
            if require_admit:
                raise TrunkAuthError(f"participant {pid[:12]} is not admitted and has no open admission store")
            return
        ro = getattr(rt, "ro", None)
        store = getattr(rt, "store", None)
        if not isinstance(ro, dict) or store is None:
            if require_admit:
                raise TrunkAuthError(f"participant {pid[:12]} is not admitted")
            return
        from mesh.control import members as M, open_admission as OA, schema as S
        from mesh.wire.status import DynError
        if not OA.is_enabled(ro):
            if require_admit:
                raise TrunkAuthError(f"open admission disabled; participant {pid[:12]} not admitted")
            return
        now = time.monotonic()
        ckey = (pid, int(incarnation))
        if self._oa_cache_ttl_s > 0:
            with self._lock:
                cached = self._oa_cache.get(ckey)
                if cached is not None and cached[0] > now:
                    ok, reason = cached[1], cached[2]
                    if not ok:
                        raise TrunkAuthError(reason)
                    if not require_admit:
                        return
                    return
        part = getattr(rt, "members_partition", None) or S.Partition(str(ro["run_id"]), "members")
        hwm_path = getattr(rt, "open_admission_hwm_path", None)
        head_provider = getattr(rt, "signed_head_open_admit_log_head", None)
        if not callable(head_provider):
            head_provider = None
        reader = self._open_admission_reader(store, ro, part, hwm_path, head_provider)
        try:
            # Verify log integrity FIRST so HWM rollback/tamper surfaces its exact REFUSED_DIGEST
            # reason rather than being collapsed into "revoked by validator quorum" (N4).
            reader.verify_log_integrity()
            if reader.is_revoked(pid, incarnation):
                reason = f"participant {pid[:12]} revoked by validator quorum"
                if self._oa_cache_ttl_s > 0:
                    self._oa_cache_put(ckey, (now + self._oa_cache_ttl_s, False, reason))
                raise TrunkAuthError(reason)
            if require_admit:
                if int(incarnation) < 1:
                    raise TrunkAuthError(f"open-admitted participant {pid[:12]} invalid incarnation={incarnation}")
                if bool(getattr(rt, "require_members_row", True)):
                    part_row, rev = store.get(part.key(S.rest("part", pid)))
                    if part_row is None:
                        raise TrunkAuthError(f"open-admitted participant {pid[:12]} not joined in members/0")
                    pdoc = M.PARTICIPANT_RECORD.decode(part_row.value)
                    live_inc = int(pdoc.get("incarnation", 0))
                    if pdoc.get("status") != "live" or live_inc < 1 or pdoc.get("node_pubkey") != pub:
                        raise TrunkAuthError(f"open-admitted participant {pid[:12]} not live in members/0")
                    if int(incarnation) != live_inc:
                        raise TrunkAuthError(
                            f"open-admitted participant {pid[:12]} claimed incarnation={incarnation} != live incarnation={live_inc}"
                        )
                    if reader.is_revoked(pid, live_inc):
                        reason = f"participant {pid[:12]} revoked by validator quorum"
                        if self._oa_cache_ttl_s > 0:
                            self._oa_cache_put(ckey, (now + self._oa_cache_ttl_s, False, reason))
                        raise TrunkAuthError(reason)
                    reader.verify_participant(pid, live_inc, node_pubkey=pub)
                    fence_row, _ = store.get(part.key(S.rest("fence", pid, live_inc)), revision=rev)
                    if fence_row is not None:
                        raise TrunkAuthError(f"open-admitted participant {pid[:12]} inc={live_inc} is fenced")
                else:
                    reader.verify_participant(pid, incarnation, node_pubkey=pub)
            if self._oa_cache_ttl_s > 0:
                self._oa_cache_put(ckey, (now + self._oa_cache_ttl_s, True, ""))
        except TrunkAuthError:
            raise
        except DynError as exc:
            reason = f"open admission check failed for {pid[:12]}: {exc}"
            if self._oa_cache_ttl_s > 0:
                self._oa_cache_put(ckey, (now + min(0.5, self._oa_cache_ttl_s), False, reason))
            raise TrunkAuthError(reason) from None
        except Exception as exc:  # noqa: BLE001 - control store unreachable -> fail closed
            raise TrunkAuthError(f"open admission store unreachable for {pid[:12]}: {exc}") from None

    def verify_submit(
        self,
        context: Any,
        *,
        run_id: str,
        env_dict: Mapping[str, Any],
        packets: Sequence[tuple[str, str, bytes]],
    ) -> list[tuple[str, str]]:
        raw = _extract_meta(context, NODE_AUTH_HEADER)
        if not raw:
            if self.require_auth:
                raise TrunkAuthError("missing x-mesh-trunk-node-auth header")
            return []
        try:
            payload = json.loads(raw)
        except Exception as exc:
            raise TrunkAuthError("malformed x-mesh-trunk-node-auth JSON") from exc
        if not isinstance(payload, dict) or payload.get("v") != 1:
            raise TrunkAuthError("invalid node auth schema version")
        ts_ms = int(payload.get("ts_ms", 0))
        self._check_ts(ts_ms)
        try:
            pub = bytes.fromhex(str(payload.get("pubkey_hex", "")))
        except ValueError as exc:
            raise TrunkAuthError("invalid caller pubkey hex") from exc
        if len(pub) != 32:
            raise TrunkAuthError("invalid caller pubkey length")
        claimed_nid = int(env_dict["node_id"])
        derived_nid = node_id_for_pubkey(pub)
        if derived_nid != claimed_nid or int(payload.get("node_id", -1)) != claimed_nid:
            raise TrunkAuthError(f"spoofed node_id={claimed_nid} does not match caller key (derived={derived_nid})")
        pid = ids.participant_id(pub)
        if str(payload.get("participant_id", "")) != pid:
            raise TrunkAuthError("participant_id does not match caller pubkey")
        incarnation = int(env_dict["incarnation"])
        part_inc_raw = payload.get("participant_incarnation")
        part_inc: int | None = None
        if part_inc_raw is not None:
            if type(part_inc_raw) is not int or part_inc_raw < 1:
                raise TrunkAuthError("invalid participant_incarnation in node auth header")
            part_inc = int(part_inc_raw)
        auth_incarnation = part_inc if part_inc is not None else incarnation
        vouch_b64 = _extract_meta(context, LEARNER_VOUCH_HEADER)
        # Verify request signature first so unauthenticated callers cannot drive store reads.
        binding = scalars_binding_version(payload)
        if self.require_bound_scalars and binding < SCALARS_BINDING_VERSION:
            raise TrunkAuthError(
                "submit auth missing bound scalars (c_tokens/c_steps/g_norm/e_norm and the envelope control fields)"
            )
        pkt_sha = _packet_cids_digest(packets)
        scalars_sha = _submit_scalars_digest(env_dict, version=binding) if binding else None
        msg = _submit_preimage(
            run_id=run_id,
            fragment_id=int(env_dict["fragment_id"]),
            version=int(env_dict["version"]),
            node_id=claimed_nid,
            incarnation=incarnation,
            offer_id=str(env_dict["offer_id"]),
            packets_sha256=pkt_sha,
            ts_ms=ts_ms,
            participant_incarnation=part_inc,
            scalars_sha256=scalars_sha,
        )
        _verify(pub, msg, str(payload.get("sig_hex", "")))
        self.check_submit_admission(
            payload, pub=pub, pid=pid, claimed_nid=claimed_nid, auth_incarnation=auth_incarnation,
            vouch_b64=vouch_b64, run_id=run_id,
        )
        out = [(NODE_AUTH_HEADER, raw)]
        if vouch_b64:
            out.append((LEARNER_VOUCH_HEADER, vouch_b64))
        return out

    def check_submit_admission(
        self,
        payload: Mapping[str, Any],
        *,
        pub: bytes,
        pid: str,
        claimed_nid: int,
        auth_incarnation: int,
        vouch_b64: str | None,
        run_id: str,
    ) -> None:
        """Is this key admitted to submit?  THE admission decision of an offer upload, for every
        mode; raises TrunkAuthError when not.  Called only for a caller that has proven it holds
        ``pub`` (a signature was verified under it): by ``verify_submit`` after the offer signature,
        and by the check a relay makes on the first frame, before it reads the body
        (trunk_submit_precheck.py), after the signature that needs no body."""
        # Verify admission: static admitted_nodes, two-tier LearnerSessionProof, control-service join_token,
        # OR validator-signed open admission. In all cases, fail closed on revocation.
        admitted_pub = self.admitted_nodes.get(claimed_nid)
        if admitted_pub is not None:
            if admitted_pub != pub:
                raise TrunkAuthError(f"caller pubkey does not match admitted key for node_id={claimed_nid}")
            self._check_open_admission_etcd(pid=pid, pub=pub, incarnation=auth_incarnation, run_id=run_id, require_admit=False)
        elif self.learner_verifier is not None and vouch_b64:
            try:
                proof_bytes = base64.b64decode(str(vouch_b64), validate=True)
            except Exception as exc:
                raise TrunkAuthError("malformed x-mesh-learner-vouch-proof base64") from exc
            try:
                now_ms = None if self._clock_ms is None else int(self._clock_ms())
                verified = self.learner_verifier.verify(
                    proof_bytes,
                    participant_id=pid,
                    incarnation=auth_incarnation,
                    now_ms=now_ms,
                )
            except Exception as exc:
                raise TrunkAuthError(f"two-tier learner vouch verification failed: {exc}") from exc
            if bytes(verified.node_pubkey) != pub:
                raise TrunkAuthError("learner vouch pubkey mismatch")
        else:
            tok_b64 = payload.get("join_token_b64")
            tok_bytes = None
            if tok_b64:
                try:
                    cand_tok = base64.b64decode(str(tok_b64), validate=True)
                except Exception as exc:
                    raise TrunkAuthError("malformed join_token_b64") from exc
                from mesh.control import open_admission as _OA
                if not _OA.is_open_admit_token(cand_tok):
                    tok_bytes = cand_tok
            if tok_bytes is not None and self.control_service_pubkey is not None:
                _verify_join_token(
                    tok_bytes,
                    control_pubkey=self.control_service_pubkey,
                    expected_pubkey=pub,
                    expected_run_id=run_id,
                )
                self._check_open_admission_etcd(
                    pid=pid,
                    pub=pub,
                    incarnation=auth_incarnation,
                    run_id=run_id,
                    require_admit=(self.learner_verifier is not None),
                )
            elif self.learner_verifier is not None:
                raise TrunkAuthError(f"node_id={claimed_nid} missing {LEARNER_VOUCH_HEADER} for two-tier trunk submit")
            else:
                self._check_open_admission_etcd(pid=pid, pub=pub, incarnation=auth_incarnation, run_id=run_id, require_admit=True)

    def verify_home_rpc(
        self,
        context: Any,
        *,
        rpc: str,
        run_id: str,
        holder_id: int,
        detail: Mapping[str, Any],
    ) -> list[tuple[str, str]]:
        raw = _extract_meta(context, HOME_AUTH_HEADER)
        if not raw:
            if self.require_auth:
                raise TrunkAuthError(f"missing x-mesh-trunk-home-auth header for {rpc}")
            return []
        self._check_home_header(raw, rpc=rpc, run_id=run_id, holder_id=holder_id, detail=detail)
        if rpc in TERM_GRANT_PUT_RPCS:
            self.require_fragment_holder(holder_id, detail)
        return [(HOME_AUTH_HEADER, raw)]

    def require_fragment_holder(self, holder_id: int, detail: Mapping[str, Any]) -> None:
        """Sealed legacy_trunk_home.signed_terms: an absolute or a checkpoint is taken only from the home
        that holds the fragment's newest granted term as this relay verified it (the grants it saw with
        records, and the control store's row, read again at most once a second when that is not enough).
        Checked with the home's first statement, before a body is read. Nothing happens without the key."""
        book = self._term_grant_book()
        if book is None:
            return
        try:
            fragment = int(detail["fragment_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TrunkAuthError("a put under term grants must name its fragment") from exc
        pub = self.home_pubkeys.get(int(holder_id))
        for attempt in (0, 1):
            held = book.holder(fragment)
            if held is not None and pub is not None and held == (int(holder_id), bytes(pub)):
                return
            if attempt == 0:
                self._refresh_term_grant(book, fragment)
        raise TrunkAuthError(f"home {int(holder_id)} does not hold the granted term of fragment {fragment}")

    def lease_term_granted(self, holder_id: int, fragments: Sequence[int], term: int) -> bool | None:
        """Sealed legacy_trunk_home.signed_terms: whether home ``holder_id`` holds the validators' grant
        of exactly ``term`` for EVERY one of ``fragments`` and no higher grant is known for any of them
        (this relay's verified grants; the control store's rows are read once more, for an authenticated
        home's lease call only). None without the key. This is what lets a relay run a lease at the
        term the HOME was granted instead of a number of its own."""
        from mesh.runtime import trunk_term_grant as _tg

        book = self._term_grant_book()
        if book is None:
            return None
        pub = self.home_pubkeys.get(int(holder_id))
        frags = sorted({int(f) for f in fragments})
        if pub is None or not frags or len(frags) > _tg.MAX_FRAGMENTS or type(term) is not int or not 1 <= term <= _tg.MAX_TERM:
            return False
        for f in frags:
            if not book.allows(f, term, bytes(pub)) or book.term(f) != term:
                self._refresh_term_grant(book, f, force=True)
            if not book.allows(f, term, bytes(pub)) or book.term(f) != term:
                return False
        return True

    def page_within_grants(self, records: Sequence[Any]) -> list:
        """Sealed legacy_trunk_home.signed_terms: a page of records says at most ``TERM_GRANTS_PER_PAGE``
        grants (its trailer must stay under what a gRPC peer accepts), so the page ENDS before the
        record of a further term. A reader then asks again from where the page stopped: a fragment that
        changed its term many times is read two terms a page, never with a term's records sent without
        that term's grant. The records unchanged without the key."""
        records = list(records)
        if self._term_grant_book() is None:
            return records
        terms: list[int] = []
        out: list = []
        for item in records:
            rec = item.get("record") if isinstance(item, Mapping) and "record" in item else item
            term = int((rec or {}).get("term", 0)) if isinstance(rec, Mapping) else int(getattr(rec, "term", 0) or 0)
            if term not in terms:
                if len(terms) >= TERM_GRANTS_PER_PAGE:
                    break
                terms.append(term)
            out.append(item)
        return out

    def _refresh_term_grant(self, book: Any, fragment: int, *, force: bool = False) -> None:
        # the control store client of the relay runtime (or one handed to the verifier directly)
        store = getattr(self, "term_grant_store", None) or getattr(getattr(self, "_dyn_runtime", None), "store", None)
        if store is None:
            return
        now = time.monotonic()
        with self._lock:
            seen = getattr(self, "_term_grant_read_at", None)
            if seen is None:
                seen = self._term_grant_read_at = {}
            if not force and now - seen.get(int(fragment), float("-inf")) < 1.0:
                return
            seen[int(fragment)] = now
        try:
            book.refresh_from_store(store, int(fragment))
        except Exception:  # noqa: BLE001 - the store does not answer: what the book holds stands
            pass

    def head_grant_metadata(self, heads: Sequence[tuple[int, int]]) -> list[tuple[str, str]]:
        """Trailing metadata for a head reply: the grant of each head's term, so that a learner can
        verify the term a head names without waiting for a record signed under it. One head: always
        (when this relay holds the grant). Several heads: only grants issued within
        ``HEAD_GRANT_WINDOW_S`` (a takeover is when a head's term is news), newest first, at most
        ``HEAD_GRANTS_MAX`` and ``HEAD_GRANTS_MAX_CHARS``, so the trailer stays far under what a gRPC
        peer accepts. Empty without the sealed key."""
        import base64

        book = self._term_grant_book()
        if book is None or not heads:
            return []
        now_ms = int(time.time() * 1000)
        found: list[tuple[int, str, str]] = []
        for fragment, term in list(heads)[:4096]:
            if int(term) > book.term(int(fragment)):
                self._refresh_term_grant(book, int(fragment))
            newest = book.newest(int(fragment))
            if newest is None or newest[0] != int(term):
                continue
            if len(heads) > 1 and now_ms - int(newest[2]) > HEAD_GRANT_WINDOW_S * 1000:
                continue
            found.append((int(newest[2]), f"{int(fragment)}:{int(term)}", base64.b64encode(newest[1]).decode("ascii")))
        out: dict[str, str] = {}
        size = 0
        for _issued, name, b64 in sorted(found, reverse=True)[:HEAD_GRANTS_MAX]:
            if size + len(b64) > HEAD_GRANTS_MAX_CHARS:
                break
            out[name] = b64
            size += len(b64) + len(name) + 6
        return [(TERM_GRANTS_TRAILER, json.dumps(out, sort_keys=True, separators=(",", ":")))] if out else []

    def verify_home_content(
        self,
        context: Any,
        *,
        rpc: str,
        run_id: str,
        holder_id: int,
        detail: Mapping[str, Any],
    ) -> list[tuple[str, str]]:
        """The home's signature over the CONTENT of a put. ``detail`` is
        built by the relay from the bytes it received, so a home header
        captured from another put cannot carry different bytes. Always
        required when called (the caller decides when it applies)."""
        raw = _extract_meta(context, HOME_CONTENT_AUTH_HEADER)
        if not raw:
            raise TrunkAuthError(f"missing {HOME_CONTENT_AUTH_HEADER} header for {rpc}")
        try:
            self._check_home_header(
                raw, rpc=f"{rpc}{HOME_CONTENT_RPC_SUFFIX}", run_id=run_id, holder_id=holder_id, detail=detail,
            )
        except TrunkAuthError as exc:
            raise TrunkAuthError(f"content signature does not cover these bytes: {exc}") from exc
        return [(HOME_CONTENT_AUTH_HEADER, raw)]

    def _check_home_header(
        self,
        raw: str,
        *,
        rpc: str,
        run_id: str,
        holder_id: int,
        detail: Mapping[str, Any],
    ) -> None:
        try:
            payload = json.loads(raw)
        except Exception as exc:
            raise TrunkAuthError("malformed x-mesh-trunk-home-auth JSON") from exc
        if not isinstance(payload, dict) or payload.get("v") != 1:
            raise TrunkAuthError("invalid home auth schema version")
        if int(payload.get("holder_id", -1)) != int(holder_id):
            raise TrunkAuthError("home auth holder_id mismatch")
        ts_ms = int(payload.get("ts_ms", 0))
        self._check_ts(ts_ms)
        expected_pub = self.home_pubkeys.get(int(holder_id))
        if expected_pub is None:
            raise TrunkAuthError(f"unauthorized trunk home holder_id={holder_id}")
        if str(payload.get("pubkey_hex", "")) != expected_pub.hex():
            raise TrunkAuthError(f"trunk home pubkey mismatch for holder_id={holder_id}")
        msg = _home_rpc_preimage(
            rpc=rpc,
            run_id=run_id,
            holder_id=int(holder_id),
            detail=detail,
            ts_ms=ts_ms,
        )
        _verify(expected_pub, msg, str(payload.get("sig_hex", "")))

    def verify_and_store_record_proof(
        self,
        context: Any,
        *,
        run_id: str,
        rec: Mapping[str, Any],
        holder_id: int,
    ) -> list[tuple[str, str]]:
        raw = _extract_meta(context, RECORD_SIG_HEADER)
        if not raw:
            if self.require_auth:
                raise TrunkAuthError("missing x-mesh-trunk-record-sig header")
            return []
        proof = self.check_record_proof(raw, run_id=run_id, rec=rec, holder_id=holder_id)
        key = (str(run_id), int(rec["fragment_id"]), int(rec["version"]))
        proof_json = json.dumps(proof, sort_keys=True, separators=(",", ":"))
        with self._lock:
            # This runs BEFORE the home decides whether the record is committed (lease, term, head). A
            # deposed home that keeps publishing under its old term is refused there, but its proof for
            # the same version must not replace the proof of the record a later term committed: every
            # learner would then refuse the real record. Terms only rise, so a proof signed at a lower
            # term never replaces one signed at a higher term.
            prior = self._proofs.get(key)
            if prior is None and self._conn is not None:
                row = self._conn.execute(
                    "SELECT proof_json FROM trunk_record_proofs WHERE run_id=? AND fragment_id=? AND version=?",
                    key,
                ).fetchone()
                if row is not None:
                    try:
                        prior = json.loads(row[0])
                    except ValueError:
                        prior = None
            if isinstance(prior, Mapping):
                try:
                    prior_term = int(prior.get("term", -1))
                except (TypeError, ValueError):
                    prior_term = -1
                if prior_term > int(proof["term"]):
                    return [(RECORD_SIG_HEADER, raw)]
            if self._conn is not None:
                self._conn.execute(
                    "INSERT OR REPLACE INTO trunk_record_proofs (run_id, fragment_id, version, proof_json) "
                    "VALUES (?, ?, ?, ?)",
                    (key[0], key[1], key[2], proof_json),
                )
                self._conn.commit()
            lazy = self._lazy_proofs_enabled()
            max_bytes = _cb.cache_budget_bytes("trunk_proofs") if lazy else _cb.UNBOUNDED_BYTES
            if max_bytes > 0 or self._conn is None:
                cost = 256 + len(key[0]) + len(proof_json) * 2
                effective_budget = max_bytes if (self._conn is not None and lazy) else _cb.UNBOUNDED_BYTES
                self._proofs.put_sized(key, proof, cost, max_bytes=effective_budget)
            elif len(self._proofs) > 0:
                self._proofs.clear()
        return [(RECORD_SIG_HEADER, raw)]

    def check_record_proof(self, raw: str, *, run_id: str, rec: Mapping[str, Any],
                           holder_id: int | None = None) -> dict[str, Any]:
        """THE check of a home's record proof at a relay: both signatures of a registered home
        key over this record.  Stores nothing (``verify_and_store_record_proof`` stores what this
        returns; a mirror stream is checked with it on its first frame, before the blob is read).
        ``holder_id`` None: the holder the proof itself names (a mirror push names no other)."""
        try:
            proof = json.loads(raw)
        except Exception as exc:
            raise TrunkAuthError("malformed x-mesh-trunk-record-sig JSON") from exc
        if not isinstance(proof, dict) or proof.get("v") != 1:
            raise TrunkAuthError("invalid record proof schema version")
        try:
            if holder_id is None:
                holder_id = int(proof["holder_id"])
            named = int(proof.get("holder_id", -1))
        except (KeyError, TypeError, ValueError) as exc:
            raise TrunkAuthError("invalid record proof holder_id") from exc
        if named != int(holder_id):
            raise TrunkAuthError("record proof holder_id mismatch")
        expected_pub = self.home_pubkeys.get(int(holder_id))
        if expected_pub is None:
            raise TrunkAuthError(f"unauthorized home holder_id={holder_id} for record proof")
        if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
            raise TrunkAuthError("record proof pubkey mismatch")
        msg = _record_preimage(
            run_id=run_id,
            run_epoch=int(rec["run_epoch"]),
            fragment_id=int(rec["fragment_id"]),
            version=int(rec["version"]),
            prev_digest=str(rec["prev_digest"]),
            digest=str(rec["digest"]),
            blob_cid=str(rec.get("blob_cid", "")),
            kind=str(rec["kind"]),
        )
        _verify(expected_pub, msg, str(proof.get("sig_hex", "")))
        # The same check the learner makes: a proof that does not cover the term and the whole record
        # is not stored and not handed on (publish and mirror both come through here).
        term = verify_record_proof_term(expected_pub, proof, run_id=str(run_id), rec=rec)
        book = self._term_grant_book()
        if book is not None:
            # Sealed legacy_trunk_home.signed_terms: this relay stores and hands on a record only when the
            # term it is signed at was granted to the signing home by the validators (the grant rides in
            # the proof and is verified here, by this relay, against the sealed validator keys).
            if not book.allows(int(rec["fragment_id"]), term, expected_pub) and TERM_GRANT_FIELD not in proof:
                self._refresh_term_grant(book, int(rec["fragment_id"]))
            require_granted_term(book, int(rec["fragment_id"]), term, expected_pub, proof)
            if TERM_GRANT_FIELD not in proof:
                # The term is granted (this relay holds the grant) but the proof came without it: a home
                # between two leases signs without its grant at hand, and a peer's page says a grant once.
                # What this relay stores and hands on carries the grant, so that a reader that has never
                # seen it (a learner that joins later, the independent checker) can verify the record's
                # term from this relay alone.
                import base64 as _b64
                _held = book.grant_bytes(int(rec["fragment_id"]), int(term))
                if _held:
                    proof = dict(proof, **{TERM_GRANT_FIELD: _b64.b64encode(_held).decode("ascii")})
        return proof

    def _term_grant_book(self):
        """The relay's GrantBook when the run seals ``signed_terms`` (None otherwise). Made on first use:
        the sealed run object reaches the verifier with the relay runtime, which may come after it."""
        book = getattr(self, "term_grants", None)
        if book is None:
            ro = getattr(getattr(self, "_dyn_runtime", None), "ro", None)
            if isinstance(ro, Mapping):
                from mesh.runtime import trunk_term_grant as _term_grant
                if _term_grant.enabled(ro):
                    book = self.term_grants = _term_grant.GrantBook(ro)
        return book

    def record_page_max(self) -> int:
        """Records per page when each comes with a proof in the trailer (fewer when a page also says grants)."""
        return RECORD_PROOF_PAGE_MAX_WITH_GRANTS if self._term_grant_book() is not None else RECORD_PROOF_PAGE_MAX

    def proofs_for_records(self, run_id: str, records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        lazy = self._lazy_proofs_enabled()
        max_bytes = _cb.cache_budget_bytes("trunk_proofs") if lazy else _cb.UNBOUNDED_BYTES
        with self._lock:
            for rec in records:
                f = int(rec["fragment_id"])
                v = int(rec["version"])
                key = (str(run_id), f, v)
                proof = self._proofs.get(key) if (max_bytes > 0 or self._conn is None or not lazy) else None
                if proof is not None:
                    self._proofs.touch(key)
                    out[f"{f}:{v}"] = proof
                    continue
                if lazy and self._conn is not None:
                    row = self._conn.execute(
                        "SELECT proof_json FROM trunk_record_proofs "
                        "WHERE run_id=? AND fragment_id=? AND version=?",
                        key,
                    ).fetchone()
                    if row is not None:
                        proof = json.loads(row[0])
                        out[f"{f}:{v}"] = proof
                        if max_bytes > 0:
                            cost = 256 + len(key[0]) + len(row[0]) * 2
                            self._proofs.put_sized(key, proof, cost, max_bytes=max_bytes)
        book = self._term_grant_book()
        if book is not None and out:
            # signed_terms: a page says each grant once (a page of proofs must stay under the size a gRPC
            # peer accepts for certain), keyed by fragment and term; the proofs go out without their copy
            grants: dict[str, str] = {}
            for key in list(out):
                proof = out[key]
                b64 = proof.get(TERM_GRANT_FIELD) if isinstance(proof, Mapping) else None
                if b64 is None and isinstance(proof, Mapping):
                    # a proof stored without its grant (before this relay kept it with every proof): the
                    # grant this relay verified for that fragment and term, when it holds it
                    try:
                        import base64 as _b64
                        _f, _t = int(str(key).split(":", 1)[0]), int(proof.get("term", 0))
                        _held = book.grant_bytes(_f, _t)
                        if _held is None and f"{_f}:{_t}" not in grants and _t >= book.term(_f):
                            # (only for a term at or above the newest this relay holds: the store's row is
                            #  the newest grant; an earlier term's grant is not read from there)
                            self._refresh_term_grant(book, _f)
                            _held = book.grant_bytes(_f, _t)
                        b64 = _b64.b64encode(_held).decode("ascii") if _held else None
                    except Exception:  # noqa: BLE001 - no grant to say; the proof goes out as stored
                        b64 = None
                if b64 is None:
                    continue
                out[key] = {k: v for k, v in proof.items() if k != TERM_GRANT_FIELD}
                name = f"{key.split(':', 1)[0]}:{int(proof.get('term', 0))}"
                if name in grants or len(grants) < TERM_GRANTS_PER_PAGE:
                    grants[name] = b64
            if grants:
                out[TERM_GRANTS_KEY] = grants
        return out
