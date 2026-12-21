"""Two-tier control plane: learners as control-plane non-events.

Tier split (gated solely behind sealed ``RunObject['learner_tier']``):
  * CORE tier (validators, relays, trunk homes, expert owners — tens of hosts):
    participates in signed control heads and quorums unchanged.
  * LEARNER tier (0 to 4,096+ dynamic training nodes):
    - NEVER pre-sealed in ``RunObject``; admitted dynamically by a
      validator-quorum-signed, expiring, revocable admission record
      owned by ``mesh.control.open_admission`` (``the admit lane``;
      attestation verification is disabled when ``require_attestation=False``).
    - Holds a short-lived session in RAM at ONE eligible relay (0 etcd leases
      per learner, 0 per-learner rows in signed heads, 0 presence in quorums).
    - Each relay commits ONE constant-size signed ``RelaySessionVouch`` per
      ``vouch_period_ms`` under its single relay etcd lease, carrying a 32-byte
      Merkle root over its live learner session set.
    - Revocation and fencing take effect immediately on observation and are
      guaranteed fail-closed fleet-wide within at most one ``session_lease_ms``
      period even if the learner's relay dies, partitions from the control
      store, or the learner attempts relay failover.
"""
from __future__ import annotations

import logging
import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.client import AmbiguousCommit, Cmp, Compacted, Delete, Put, Row, StoreError, StoreUnavailable
from mesh.wire import cbor, ed25519, ids
from mesh.wire.status import DynError, DynStatus as D

# Domain separation prefixes (never overlap with existing envelope domains).
DOMAIN_RELAY_VOUCH = b"mesh.learner_vouch.v1\x00"
DOMAIN_SESSION_HB = b"mesh.learner_session_hb.v1\x00"
DOMAIN_SESSION_TOKEN = b"mesh.learner_session.token.v1\x00"
DOMAIN_EXPERT_EVIDENCE = b"mesh.learner_expert_evidence.v1\x00"
DOMAIN_ADMISSION_RECORD = OA.DOMAIN_ADMISSION_RECORD
DOMAIN_REVOCATION_RECORD = OA.DOMAIN_REVOCATION_RECORD
DOMAIN_MERKLE_EMPTY = b"mesh.learner_vouch.merkle.empty.v1\x00"
DOMAIN_MERKLE_LEAF = b"mesh.learner_vouch.merkle.leaf.v1\x00"
DOMAIN_MERKLE_NODE = b"mesh.learner_vouch.merkle.node.v1\x00"

EMPTY_MERKLE_ROOT = hashlib.sha256(DOMAIN_MERKLE_EMPTY).digest()

# Control-store key prefixes under members/0.
PREFIX_LEARNER_VOUCH = "learner-vouch"
PREFIX_LEARNER_VOUCH_HIST = "learner-vouch-hist"
KEY_REVOCATION_EPOCH = "learner-revocation/epoch"
PREFIX_LEARNER_FENCE = "learner-fence"
PREFIX_LEARNER_SESSION = "learner-session"
PREFIX_LEARNER_DEPARTED = "learner-departed"
PREFIX_OPEN_ADMIT = OA.PREFIX_ADMIT
PREFIX_OPEN_REVOKE = OA.PREFIX_REVOKE
PREFIX_LEARNER_COMPOSER_NEXT = "learner-composer-next"
PREFIX_LEARNER_COMPOSER_POOL = "learner-composer-pool"


def _subtract_intervals(
    block: tuple[int, int],
    occupied: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return disjoint sub-intervals of ``[block[0], block[1])`` not covered by ``occupied``."""
    bs, be = int(block[0]), int(block[1])
    if be <= bs:
        return []
    clipped = sorted(
        (max(bs, int(s)), min(be, int(e)))
        for s, e in occupied
        if int(e) > bs and int(s) < be
    )
    out: list[tuple[int, int]] = []
    cur = bs
    for s, e in clipped:
        if s > cur:
            out.append((cur, s))
        if e > cur:
            cur = e
    if cur < be:
        out.append((cur, be))
    return out

# Disjoint Tier-2 composer_id range: strictly above Tier-1 sequential bases (0..16383)
# and strictly below backbone server sentinels (_EVL_PUBLISH_SLOT=999_998, _TOPIC_SLOT_BASE=1_000_000).
TIER_COMPOSER_BASE_START = 16_384
TIER_COMPOSER_BASE_MAX = 990_000
TIER_COMPOSER_BATCH_SIZE = 64

# Maximum keys per get_many txn chunk (keeps ops well below etcd's 128-op default cap).
MAX_GET_MANY_CHUNK = 64

# Per-identity incarnation cap (prevents incarnation exhaustion / churning).
DEFAULT_MAX_INCARNATIONS_PER_IDENTITY = 16
MAX_INCARNATIONS_PER_IDENTITY_CEILING = 64

# Bounds for learner_tier policy.
MIN_SESSION_LEASE_MS = 5_000
MAX_SESSION_LEASE_MS = 60_000
MIN_VOUCH_PERIOD_MS = 1_000
DEFAULT_SESSION_LEASE_MS = 20_000
DEFAULT_VOUCH_PERIOD_MS = 10_000
DEFAULT_MAX_LEARNERS_PER_RELAY = 512
MAX_LEARNERS_PER_RELAY_CEILING = 8_192
MAX_VOUCH_BYTES = 4_096
MAX_PROOF_BYTES = 16_384
MAX_ADMISSION_BYTES = 64 << 10

# Per-learner grants/0 prefixes excluded from signed heads in two-tier mode.
LEARNER_EXCLUDED_GRANTS_PREFIXES: tuple[str, ...] = (
    "grant-index/",
    "range/",
    "req/",
    "request-index/",
    "native-budget/",
    "part/",
    "completion/",
    "completion-index/",
    "completed/",
    "completed-grant/",
    "op/",
    "replay/",
    "issue/",
    "proven-window/",
    "terminal-work/",
    "abandon/",
    "abandon-complete/",
    "archive/",
    "age/",
    "grant/",
    "reclaim-queue",
    "learner-reclaimed/",
)

# Per-learner members/0 prefixes never exported into signed heads.
LEARNER_EXCLUDED_MEMBERS_PREFIXES: tuple[str, ...] = (
    "open-admit/",
    "open-revoke/",
    "open-admit-req/",
    "learner-fence/",
    "learner-session/",
    "learner-departed/",
    "learner-composer-",
    "learner-vouch-hist/",
    "cap-page/",
)


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


def _attest_service():
    from mesh.control import attestation_service
    return attestation_service


def _public_from_seed(seed: bytes) -> bytes:
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_BINDING, "Ed25519 seed must be 32 bytes")
    return bytes(SigningKey(bytes(seed)).verify_key.encode())


def _sign_bytes(seed: bytes, message: bytes) -> bytes:
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_BINDING, "Ed25519 seed must be 32 bytes")
    return bytes(SigningKey(bytes(seed)).sign(message).signature)


def _verify_sig(pubkey: bytes, message: bytes, signature: bytes, *, status: D = D.REFUSED_SIGNATURE, detail: str = "invalid signature") -> None:
    try:
        ed25519.verify(bytes(pubkey), message, bytes(signature))
    except Exception:
        raise DynError(status, detail) from None


def _decode_cbor(raw: bytes, *, max_size: int, status: D = D.RECORD_REJECTED) -> Any:
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= max_size, status, "invalid CBOR size")
    try:
        return cbor.decode(bytes(raw), max_size=max_size)
    except Exception as exc:
        raise DynError(status, f"malformed CBOR: {exc}") from None


def _binding_of(run_object: Mapping[str, Any]) -> dict[str, str]:
    return {
        "run_genesis_id": str(run_object["run_genesis_id"]),
        "run_id": str(run_object["run_id"]),
        "lineage_id": str(run_object["lineage_id"]),
    }


def _now_ms(clock: Callable[[], int] | None = None) -> int:
    return int(time.time() * 1000) if clock is None else int(clock())


# ---------------------------------------------------------------------------
# Policy validation & kill switch
# ---------------------------------------------------------------------------


def default_policy(
    *,
    enabled: bool = True,
    session_lease_ms: int = DEFAULT_SESSION_LEASE_MS,
    vouch_period_ms: int = DEFAULT_VOUCH_PERIOD_MS,
    max_learners_per_relay: int = DEFAULT_MAX_LEARNERS_PER_RELAY,
    allow_zero_learners: bool = True,
) -> dict[str, Any]:
    return {
        "v": 1,
        "enabled": bool(enabled),
        "mode": "two_tier",
        "session_lease_ms": int(session_lease_ms),
        "vouch_period_ms": int(vouch_period_ms),
        "max_learners_per_relay": int(max_learners_per_relay),
        "allow_zero_learners": bool(allow_zero_learners),
    }


def validate_policy(policy: Any, run_object: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _require(type(policy) is dict, D.REFUSED_POLICY, "learner_tier must be a map")
    allowed = {
        "v",
        "enabled",
        "mode",
        "session_lease_ms",
        "vouch_period_ms",
        "max_learners_per_relay",
        "allow_zero_learners",
    }
    extra = set(policy) - allowed
    _require(not extra, D.UNKNOWN_FIELD, f"unknown learner_tier fields: {sorted(extra)}")
    missing = allowed - set(policy)
    _require(not missing, D.REFUSED_POLICY, f"missing learner_tier fields: {sorted(missing)}")
    _require(type(policy["v"]) is int and policy["v"] == 1, D.REFUSED_POLICY, "learner_tier.v must be 1")
    _require(type(policy["enabled"]) is bool, D.REFUSED_POLICY, "learner_tier.enabled must be bool")
    _require(policy["mode"] == "two_tier", D.REFUSED_POLICY, "learner_tier.mode must be 'two_tier'")
    lease_ms = policy["session_lease_ms"]
    vouch_ms = policy["vouch_period_ms"]
    max_per_relay = policy["max_learners_per_relay"]
    allow_zero = policy["allow_zero_learners"]
    _require(
        type(lease_ms) is int and MIN_SESSION_LEASE_MS <= lease_ms <= MAX_SESSION_LEASE_MS,
        D.REFUSED_POLICY,
        f"session_lease_ms must be {MIN_SESSION_LEASE_MS}..{MAX_SESSION_LEASE_MS}",
    )
    _require(
        type(vouch_ms) is int and MIN_VOUCH_PERIOD_MS <= vouch_ms <= lease_ms // 2,
        D.REFUSED_POLICY,
        f"vouch_period_ms must be {MIN_VOUCH_PERIOD_MS}..{lease_ms // 2}",
    )
    _require(
        type(max_per_relay) is int and 1 <= max_per_relay <= MAX_LEARNERS_PER_RELAY_CEILING,
        D.REFUSED_POLICY,
        f"max_learners_per_relay must be 1..{MAX_LEARNERS_PER_RELAY_CEILING}",
    )
    _require(type(allow_zero) is bool, D.REFUSED_POLICY, "allow_zero_learners must be bool")
    if run_object is not None and isinstance(run_object.get("timing"), Mapping):
        t_stale = run_object["timing"].get("T_stale")
        if type(t_stale) is int and t_stale > 0:
            _require(lease_ms <= t_stale, D.REFUSED_POLICY, "session_lease_ms must not exceed timing.T_stale")
    return policy


def optional(container: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(container, Mapping) or "learner_tier" not in container or container["learner_tier"] is None:
        return None
    return validate_policy(container["learner_tier"], container)


def tier_learner_participant_term(
    head: Mapping[str, Any],
    participant_id: str,
    incarnation: int,
) -> dict[str, Any]:
    """Canonical head-bound PARTICIPANT_TERM for a Tier-2 learner (absent from head snapshots)."""
    return {
        "v": 1,
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "participant_term": 1,
        "term": 1,
        "status": "live",
        "source_generation": int(head["lineage_generation"]),
        "source_revision": int(head["seq"]),
        "source_digest": b"\x00" * 32,
        "role": "trainer",
        "effect_scope": "participant",
    }


def is_enabled(run_or_policy: Any) -> bool:
    """Tier selection is sealed in the RunObject/PolicyCopy only (never per-process env)."""
    pol = optional(run_or_policy)
    return pol is not None and bool(pol["enabled"])


def allow_zero_learners_enabled(run_or_policy: Any) -> bool:
    pol = optional(run_or_policy)
    return pol is not None and bool(pol["enabled"]) and bool(pol["allow_zero_learners"])


def head_excludes_key(policy: Mapping[str, Any] | None, domain: str, key: str) -> bool:
    """True when ``(domain, key)`` must be omitted from signed heads in two-tier mode."""
    if not is_enabled(policy):
        return False
    if domain == "grants" and key.startswith(LEARNER_EXCLUDED_GRANTS_PREFIXES):
        return True
    if domain == "members" and key.startswith(LEARNER_EXCLUDED_MEMBERS_PREFIXES):
        return True
    return False


def head_includes_key(policy: Mapping[str, Any] | None, domain: str, key: str) -> bool:
    """True for the constant-size two-tier rows exported in signed heads (O(R) vouches + O(1) epoch)."""
    if not is_enabled(policy):
        return False
    return domain == "members" and (
        key.startswith(f"{PREFIX_LEARNER_VOUCH}/") or key == KEY_REVOCATION_EPOCH
    )


# ---------------------------------------------------------------------------
# Canonical sorted binary Merkle tree over live learner sessions
# ---------------------------------------------------------------------------


def derive_session_token(
    relay_peer_id: bytes,
    participant_id: str,
    incarnation: int,
    session_epoch: int,
    session_nonce: bytes,
) -> bytes:
    """Derive a 32-byte session token bound to (relay, participant, incarnation, session_epoch, nonce)."""
    return hashlib.sha256(
        DOMAIN_SESSION_TOKEN
        + cbor.encode(
            [
                bytes(relay_peer_id),
                str(participant_id),
                int(incarnation),
                int(session_epoch),
                bytes(session_nonce),
            ]
        )
    ).digest()


def validate_session_leaf(leaf: Any) -> dict[str, Any]:
    _require(type(leaf) is dict, D.RECORD_REJECTED, "session leaf must be a map")
    required = {
        "v",
        "participant_id",
        "incarnation",
        "node_pubkey",
        "admission_record_digest",
        "relay_peer_id",
        "session_nonce",
        "session_epoch",
        "session_token",
        "session_seq",
        "session_expires_ms",
    }
    _require(set(leaf) == required, D.RECORD_REJECTED, "session leaf fields mismatch")
    _require(type(leaf["v"]) is int and leaf["v"] == 1, D.RECORD_REJECTED, "leaf.v must be 1")
    _require(ids.is_hex64(leaf["participant_id"]), D.RECORD_REJECTED, "invalid leaf participant_id")
    _require(type(leaf["incarnation"]) is int and leaf["incarnation"] >= 1, D.RECORD_REJECTED, "invalid leaf incarnation")
    _require(type(leaf["node_pubkey"]) is bytes and len(leaf["node_pubkey"]) == 32, D.RECORD_REJECTED, "invalid leaf node_pubkey")
    _require(ids.participant_id(leaf["node_pubkey"]) == leaf["participant_id"], D.REFUSED_BINDING, "leaf participant_id/pubkey mismatch")
    _require(type(leaf["admission_record_digest"]) is bytes and len(leaf["admission_record_digest"]) == 32, D.RECORD_REJECTED, "invalid admission_record_digest")
    _require(type(leaf["relay_peer_id"]) is bytes and 1 <= len(leaf["relay_peer_id"]) <= 64, D.RECORD_REJECTED, "invalid leaf relay_peer_id")
    _require(type(leaf["session_nonce"]) is bytes and len(leaf["session_nonce"]) == 16, D.RECORD_REJECTED, "invalid leaf session_nonce")
    _require(type(leaf["session_epoch"]) is int and leaf["session_epoch"] >= 1, D.RECORD_REJECTED, "invalid leaf session_epoch")
    _require(type(leaf["session_token"]) is bytes and len(leaf["session_token"]) == 32, D.RECORD_REJECTED, "invalid leaf session_token")
    expected_tok = derive_session_token(
        leaf["relay_peer_id"],
        leaf["participant_id"],
        leaf["incarnation"],
        leaf["session_epoch"],
        leaf["session_nonce"],
    )
    _require(leaf["session_token"] == expected_tok, D.REFUSED_BINDING, "leaf session_token binding mismatch")
    _require(type(leaf["session_seq"]) is int and leaf["session_seq"] >= 1, D.RECORD_REJECTED, "invalid session_seq")
    _require(type(leaf["session_expires_ms"]) is int and leaf["session_expires_ms"] > 0, D.RECORD_REJECTED, "invalid session_expires_ms")
    return leaf


def leaf_digest(leaf: Mapping[str, Any]) -> bytes:
    validate_session_leaf(leaf)
    return hashlib.sha256(DOMAIN_MERKLE_LEAF + cbor.encode(dict(leaf))).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(DOMAIN_MERKLE_NODE + left + right).digest()


def build_merkle_tree(leaves: Sequence[Mapping[str, Any]]) -> tuple[bytes, list[list[bytes]], dict[tuple[str, int], int]]:
    """Build canonical binary Merkle tree over leaves sorted by ``(participant_id, incarnation)``.

    Returns ``(root_32b, levels, index_map)`` where ``levels[0]`` are leaf hashes.
    """
    if not leaves:
        return EMPTY_MERKLE_ROOT, [], {}
    ordered = sorted(leaves, key=lambda x: (x["participant_id"], int(x["incarnation"])))
    index_map: dict[tuple[str, int], int] = {}
    hashes: list[bytes] = []
    for idx, lf in enumerate(ordered):
        key = (str(lf["participant_id"]), int(lf["incarnation"]))
        _require(key not in index_map, D.RECORD_REJECTED, "duplicate learner session in Merkle tree")
        index_map[key] = idx
        hashes.append(leaf_digest(lf))
    levels: list[list[bytes]] = [hashes]
    cur = hashes
    while len(cur) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(cur), 2):
            left = cur[i]
            right = cur[i + 1] if i + 1 < len(cur) else cur[i]
            nxt.append(_node_hash(left, right))
        levels.append(nxt)
        cur = nxt
    return cur[0], levels, index_map


def merkle_proof_for_index(levels: Sequence[Sequence[bytes]], index: int) -> list[dict[str, Any]]:
    _require(bool(levels) and 0 <= index < len(levels[0]), D.RECORD_REJECTED, "invalid Merkle index")
    path: list[dict[str, Any]] = []
    idx = index
    for level in levels[:-1]:
        if idx % 2 == 0:
            sib = level[idx + 1] if idx + 1 < len(level) else level[idx]
            path.append({"side": "R", "hash": sib})
        else:
            sib = level[idx - 1]
            path.append({"side": "L", "hash": sib})
        idx //= 2
    return path


def verify_merkle_proof(leaf: Mapping[str, Any], path: Sequence[Mapping[str, Any]], expected_root: bytes) -> bool:
    if not (isinstance(expected_root, (bytes, bytearray)) and len(expected_root) == 32):
        return False
    if len(path) > 20:
        return False
    from mesh.native import native_kernels_enabled
    if native_kernels_enabled(kernel="wire_auth"):
        from mesh.native.wire_auth import verify_merkle_proof_native
        try:
            validate_session_leaf(leaf)
        except DynError:
            return False
        return verify_merkle_proof_native(cbor.encode(dict(leaf)), path, bytes(expected_root))
    try:
        cur = leaf_digest(leaf)
    except DynError:
        return False
    for step in path:
        if type(step) is not dict or set(step) != {"side", "hash"}:
            return False
        side = step["side"]
        sib = step["hash"]
        if side not in ("L", "R") or type(sib) is not bytes or len(sib) != 32:
            return False
        cur = _node_hash(sib, cur) if side == "L" else _node_hash(cur, sib)
    return cur == bytes(expected_root)


# ---------------------------------------------------------------------------
# Admission & revocation delegation to mesh.control.open_admission (the admit lane)
# ---------------------------------------------------------------------------
# Single admission record definition: all verification and quorum checks live
# in mesh.control.open_admission. No duplicate builder or verifier here.


def _verify_admit(
    raw: bytes,
    *,
    run_object: Mapping[str, Any],
    participant_id: str | None = None,
    incarnation: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    payload = OA.verify_admission_record(
        raw,
        run_object=dict(run_object),
        participant_id=participant_id,
        incarnation=incarnation,
        now_ms=now_ms,
        attestation_verifier=None,
    )
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    max_skew = int((run_object.get("timing") or {}).get("max_skew", 5_000))
    _require(
        int(payload["admitted_at_ms"]) <= now + max_skew,
        D.REFUSED_BINDING,
        "admission record admitted_at_ms is in the future",
    )
    return payload


def _verify_revoke(
    raw: bytes,
    *,
    run_object: Mapping[str, Any],
    participant_id: str | None = None,
) -> dict[str, Any]:
    return OA.verify_revocation_record(
        raw,
        run_object=dict(run_object),
        participant_id=participant_id,
    )


# ---------------------------------------------------------------------------
# Learner session heartbeats & RelaySessionVouch / LearnerSessionProof
# ---------------------------------------------------------------------------


def sign_expert_evidence_auth(
    *,
    run_id: str,
    participant_id: str,
    incarnation: int,
    dest_composer: int,
    idempotency_key: str,
    payload_digest: bytes,
    learner_seed: bytes,
    learner_proof: bytes,
    signed_at_ms: int | None = None,
    evidence_seq: int | None = None,
    grant_ids: Sequence[str] | None = None,
) -> bytes:
    """Bind a learner session proof to a specific expert evidence delivery via sender Ed25519 signature.

    ``evidence_seq`` (sealed update_guards only; absent = the body as before): a per-identity
    sequence number inside the signed body, so an owner can drop a replayed delivery.
    """
    _require(isinstance(learner_seed, (bytes, bytearray)) and len(learner_seed) == 32,
             D.REFUSED_AUTH, "learner_seed must be 32 bytes")
    _require(isinstance(payload_digest, (bytes, bytearray)) and len(payload_digest) == 32,
             D.REFUSED_BINDING, "payload_digest must be 32 bytes")
    _require(isinstance(learner_proof, (bytes, bytearray)) and 0 < len(learner_proof) <= MAX_PROOF_BYTES,
             D.REFUSED_AUTH, "invalid learner_proof bytes")
    ts_ms = int(time.time() * 1000) if signed_at_ms is None else int(signed_at_ms)
    body = {
        "v": 1,
        "run_id": str(run_id),
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "dest_composer": int(dest_composer),
        "idempotency_key": str(idempotency_key),
        "payload_digest": bytes(payload_digest),
        "proof_digest": hashlib.sha256(bytes(learner_proof)).digest(),
        "signed_at_ms": ts_ms,
    }
    if evidence_seq is not None:
        _require(type(evidence_seq) is int and evidence_seq > 0, D.REFUSED_BINDING, "evidence_seq must be a positive int")
        body["evidence_seq"] = int(evidence_seq)
    if grant_ids:
        gids = [str(g) for g in grant_ids]
        _require(len(gids) <= 64 and len(set(gids)) == len(gids), D.REFUSED_BINDING, "invalid evidence grant_ids")
        body["grant_ids"] = gids
    body_bytes = cbor.encode(body)
    sig = SigningKey(bytes(learner_seed)).sign(DOMAIN_EXPERT_EVIDENCE + body_bytes).signature
    return cbor.encode({
        "v": 1,
        "body": body,
        "sig": bytes(sig),
        "learner_proof": bytes(learner_proof),
    })


def verify_expert_evidence_auth(
    auth_bytes: bytes,
    *,
    verifier: Any,
    run_id: str,
    dest_composer: int,
    idempotency_key: str,
    payload_digest: bytes,
    now_ms: int | None = None,
    local_fence_check: Callable[[str, int], bool] | None = None,
    seq_out: list | None = None,
) -> "VerifiedLearner":
    """Verify sender-bound Ed25519 signature AND two-tier learner proof for an expert evidence delivery.

    ``seq_out``: when given, the signed ``evidence_seq`` of the body (or ``None``) is appended.
    """
    _require(verifier is not None, D.REFUSED_AUTH, "learner evidence verifier unavailable")
    _require(isinstance(auth_bytes, (bytes, bytearray)) and 0 < len(auth_bytes) <= MAX_PROOF_BYTES + 4096,
             D.REFUSED_AUTH, "missing or oversized expert evidence auth")
    _require(isinstance(payload_digest, (bytes, bytearray)) and len(payload_digest) == 32,
             D.REFUSED_BINDING, "payload_digest must be 32 bytes")
    obj = _decode_cbor(bytes(auth_bytes), max_size=MAX_PROOF_BYTES + 4096, status=D.REFUSED_AUTH)
    _require(
        type(obj) is dict and set(obj) == {"v", "body", "sig", "learner_proof"} and obj["v"] == 1,
        D.REFUSED_AUTH,
        "malformed expert evidence auth envelope",
    )
    body = obj["body"]
    sig = obj["sig"]
    proof = obj["learner_proof"]
    expected_body_keys = {
        "v",
        "run_id",
        "participant_id",
        "incarnation",
        "dest_composer",
        "idempotency_key",
        "payload_digest",
        "proof_digest",
        "signed_at_ms",
    }
    _require(
        type(body) is dict
        and expected_body_keys <= set(body) <= expected_body_keys | {"evidence_seq", "grant_ids"}
        and (("evidence_seq" not in body) or (type(body["evidence_seq"]) is int and body["evidence_seq"] > 0))
        and (("grant_ids" not in body) or (type(body["grant_ids"]) is list and 0 < len(body["grant_ids"]) <= 64
                                         and all(type(g) is str for g in body["grant_ids"])))
        and body["v"] == 1
        and type(sig) is bytes
        and len(sig) == 64
        and type(proof) is bytes
        and 0 < len(proof) <= MAX_PROOF_BYTES,
        D.REFUSED_AUTH,
        "malformed expert evidence auth body",
    )
    _require(body["run_id"] == str(run_id), D.WRONG_RUN, "expert evidence auth run_id mismatch")
    _require(type(body["dest_composer"]) is int and body["dest_composer"] == int(dest_composer),
             D.REFUSED_BINDING, "expert evidence auth dest_composer mismatch")
    _require(body["idempotency_key"] == str(idempotency_key),
             D.REFUSED_BINDING, "expert evidence auth idempotency_key mismatch")
    _require(type(body["payload_digest"]) is bytes and body["payload_digest"] == bytes(payload_digest),
             D.REFUSED_DIGEST, "expert evidence payload_digest mismatch")
    _require(
        type(body["proof_digest"]) is bytes
        and body["proof_digest"] == hashlib.sha256(proof).digest(),
        D.REFUSED_BINDING,
        "expert evidence proof_digest mismatch",
    )
    ts_ms = body["signed_at_ms"]
    _require(type(ts_ms) is int and ts_ms > 0, D.REFUSED_BINDING, "invalid expert evidence signed_at_ms")
    clock_fn = getattr(verifier, "clock", None)
    now = int(now_ms) if now_ms is not None else (int(clock_fn()) if callable(clock_fn) else int(time.time() * 1000))
    ro = getattr(verifier, "ro", None) or {}
    max_skew = int((ro.get("timing") or {}).get("max_skew", 5_000))
    policy = getattr(verifier, "policy", None) or {}
    lease_ms = int(policy.get("session_lease_ms", DEFAULT_SESSION_LEASE_MS))
    _require(ts_ms <= now + max_skew, D.REFUSED_AUTH, "expert evidence auth signed_at_ms in future")
    _require(now - ts_ms <= lease_ms + max_skew, D.TOKEN_REJECTED, "expert evidence auth expired")

    pid = body["participant_id"]
    inc = body["incarnation"]
    _require(type(pid) is str and ids.is_hex64(pid) and type(inc) is int and inc > 0,
             D.REFUSED_BINDING, "invalid expert evidence participant_id/incarnation")

    verified = verifier.verify(
        proof,
        participant_id=pid,
        incarnation=inc,
        now_ms=now,
        local_fence_check=local_fence_check,
    )
    msg = DOMAIN_EXPERT_EVIDENCE + cbor.encode(body)
    try:
        ed25519.verify(verified.node_pubkey, msg, sig)
    except Exception:
        raise DynError(D.REFUSED_SIGNATURE, "expert evidence sender signature invalid") from None
    if seq_out is not None:
        seq_out.append(body.get("evidence_seq"))
        seq_out.append(tuple(body.get("grant_ids") or ()))
    return verified


_log = logging.getLogger(__name__)


class HeadBackedLearnerVerifier:
    """Owner-side two-tier learner proof verifier backed by verified signed ControlHeads (no etcd access required).

    Verifies every cryptographic binding independently on the owner host:
    1. Validator-quorum-signed ``AdmissionRecord`` against the sealed ``RunObject`` validator key set;
    2. Relay-signed ``RelayVouch`` against the verified active relay set pubkeys (from ``HeadKeeper``);
    3. Merkle inclusion proof binding the learner leaf to the vouch root;
    4. Leaf expiry, admission expiry, and incarnation bounds.
    """

    def __init__(
        self,
        run_object: Mapping[str, Any],
        *,
        active_relays_provider: Callable[[], Mapping[bytes, bytes] | None] | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        pol = optional(run_object)
        _require(pol is not None and is_enabled(run_object), D.REFUSED_POLICY, "learner_tier must be enabled")
        self.ro = dict(run_object)
        self.policy = dict(pol)
        self.active_relays_provider = active_relays_provider
        self.clock = clock or (lambda: int(time.time() * 1000))

    def verify(
        self,
        proof_bytes: bytes,
        *,
        participant_id: str | None = None,
        incarnation: int | None = None,
        now_ms: int | None = None,
        local_fence_check: Callable[[str, int], bool] | None = None,
    ) -> VerifiedLearner:
        now = int(now_ms) if now_ms is not None else int(self.clock())
        raw = bytes(proof_bytes)
        _require(0 < len(raw) <= MAX_PROOF_BYTES, D.REFUSED_AUTH, "invalid learner proof size")
        proof = decode_session_proof(raw)
        vouch_raw = proof["vouch_bytes"]
        leaf = proof["leaf"]
        mp_nodes = proof["merkle_path"]
        admit_raw = proof.get("admission_record_bytes")
        _require(
            isinstance(admit_raw, bytes) and bool(admit_raw),
            D.REFUSED_AUTH,
            "learner proof missing embedded admission_record_bytes",
        )
        active_relays = self.active_relays_provider() if callable(self.active_relays_provider) else None
        vouch = verify_relay_vouch(
            vouch_raw,
            run_object=self.ro,
            active_relays=active_relays,
            now_ms=now,
            check_expiry=True,
        )
        pid = str(leaf.get("participant_id", ""))
        inc = int(leaf.get("incarnation", 0))
        if participant_id is not None:
            _require(pid == str(participant_id), D.REFUSED_BINDING, "learner proof participant_id mismatch")
        if incarnation is not None:
            _require(inc == int(incarnation), D.REFUSED_BINDING, "learner proof incarnation mismatch")
        if local_fence_check is not None and local_fence_check(pid, inc):
            raise DynError(D.REFUSED_AUTH, "learner locally fenced")
        admit = _verify_admit(admit_raw, run_object=self.ro, participant_id=pid, incarnation=inc, now_ms=now)
        _require(bytes(admit["node_pubkey"]) == bytes(leaf["node_pubkey"]), D.REFUSED_BINDING, "leaf/admission key mismatch")
        _require(
            bytes(leaf["admission_record_digest"]) == hashlib.sha256(admit_raw).digest(),
            D.REFUSED_DIGEST,
            "leaf admission_record_digest mismatch",
        )
        _require(
            bytes(leaf["relay_peer_id"]) == bytes(vouch["relay_peer_id"]),
            D.REFUSED_BINDING,
            "leaf relay_peer_id differs from vouch",
        )
        _require(int(leaf["session_expires_ms"]) >= now, D.TOKEN_REJECTED, "learner session expired")
        max_skew = int((self.ro.get("timing") or {}).get("max_skew", 5_000))
        _require(
            verify_merkle_proof(leaf, mp_nodes, bytes(vouch["session_set_root"])),
            D.REFUSED_DIGEST,
            "learner Merkle inclusion proof invalid",
        )
        _require(int(admit["expires_at_ms"]) + max_skew >= now, D.TOKEN_REJECTED, "admission record expired")
        return VerifiedLearnerSession(
            participant_id=pid,
            incarnation=inc,
            node_pubkey=bytes(admit["node_pubkey"]),
            relay_peer_id=bytes(vouch["relay_peer_id"]),
            vouch_seq=int(vouch["vouch_seq"]),
            session_expires_ms=int(leaf["session_expires_ms"]),
            capacity_class=str(admit["capacity_class"]),
            admitted_at_ms=int(admit["admitted_at_ms"]),
            session_epoch=int(leaf["session_epoch"]),
            session_token=bytes(leaf["session_token"]),
        )


def sign_session_heartbeat(
    run_object: Mapping[str, Any],
    *,
    learner_seed: bytes,
    incarnation: int,
    session_seq: int,
    time_unix_ms: int,
    relay_peer_id: bytes,
    session_nonce: bytes | None = None,
) -> bytes:
    pub = _public_from_seed(learner_seed)
    pid = ids.participant_id(pub)
    rpeer = bytes(relay_peer_id)
    _require(1 <= len(rpeer) <= 64, D.REFUSED_BINDING, "invalid target relay_peer_id")
    nonce = os.urandom(16) if session_nonce is None else bytes(session_nonce)
    _require(len(nonce) == 16, D.REFUSED_BINDING, "session_nonce must be 16 bytes")
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "participant_id": pid,
        "node_pubkey": pub,
        "incarnation": int(incarnation),
        "relay_peer_id": rpeer,
        "session_nonce": nonce,
        "session_seq": int(session_seq),
        "time_unix_ms": int(time_unix_ms),
    }
    payload_bytes = cbor.encode(payload)
    sig = _sign_bytes(learner_seed, DOMAIN_SESSION_HB + payload_bytes)
    return cbor.encode({"v": 1, "payload": payload_bytes, "sig": sig})


def verify_session_heartbeat(
    raw: bytes,
    *,
    run_object: Mapping[str, Any],
    now_ms: int,
    expected_relay_peer_id: bytes | None = None,
) -> dict[str, Any]:
    env = _decode_cbor(raw, max_size=4096, status=D.REFUSED_SIGNATURE)
    _require(type(env) is dict and set(env) == {"v", "payload", "sig"}, D.REFUSED_SIGNATURE, "malformed session heartbeat")
    _require(env["v"] == 1 and type(env["payload"]) is bytes and type(env["sig"]) is bytes and len(env["sig"]) == 64,
             D.REFUSED_SIGNATURE, "invalid session heartbeat envelope")
    payload = _decode_cbor(env["payload"], max_size=4096, status=D.RECORD_REJECTED)
    required = {
        "v",
        "binding",
        "participant_id",
        "node_pubkey",
        "incarnation",
        "relay_peer_id",
        "session_nonce",
        "session_seq",
        "time_unix_ms",
    }
    _require(type(payload) is dict and set(payload) == required and payload["v"] == 1, D.RECORD_REJECTED, "invalid session heartbeat body")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "heartbeat binding mismatch")
    pub = payload["node_pubkey"]
    pid = payload["participant_id"]
    _require(type(pub) is bytes and len(pub) == 32 and ids.participant_id(pub) == pid, D.REFUSED_BINDING, "heartbeat key mismatch")
    _require(type(payload["incarnation"]) is int and payload["incarnation"] >= 1, D.RECORD_REJECTED, "invalid incarnation")
    _require(type(payload["relay_peer_id"]) is bytes and 1 <= len(payload["relay_peer_id"]) <= 64, D.REFUSED_BINDING, "invalid heartbeat relay_peer_id")
    if expected_relay_peer_id is not None:
        _require(payload["relay_peer_id"] == bytes(expected_relay_peer_id), D.REFUSED_BINDING, "heartbeat bound to a different relay")
    _require(type(payload["session_nonce"]) is bytes and len(payload["session_nonce"]) == 16, D.RECORD_REJECTED, "invalid heartbeat session_nonce")
    _require(type(payload["session_seq"]) is int and payload["session_seq"] >= 1, D.RECORD_REJECTED, "invalid session_seq")
    max_skew = int(run_object.get("timing", {}).get("max_skew", 5_000))
    pol = optional(run_object) or {}
    lease_ms = int(pol.get("session_lease_ms", DEFAULT_SESSION_LEASE_MS))
    # Future timestamps stay strictly bounded by max_skew; past timestamps allow
    # bounded in-flight RPC queuing delay up to min(lease_ms // 2, 30s) under load
    # (replay is still strictly prevented by monotonic session_seq + session_nonce).
    max_past_ms = max(max_skew, min(lease_ms // 2, 30_000))
    ts = payload["time_unix_ms"]
    _require(
        type(ts) is int and (int(now_ms) - max_past_ms) <= ts <= (int(now_ms) + max_skew),
        D.REFUSED_AUTH,
        "session heartbeat outside skew window",
    )
    _verify_sig(pub, DOMAIN_SESSION_HB + env["payload"], env["sig"], detail="bad learner heartbeat signature")
    return payload


def build_relay_vouch(
    run_object: Mapping[str, Any],
    *,
    relay_seed: bytes,
    vouch_seq: int,
    session_set_root: bytes,
    session_count: int,
    revocation_epoch: int,
    issued_unix_ms: int,
    expires_unix_ms: int,
    relay_lease_id: int,
    prev_vouch_seq: int = 0,
    prev_session_set_root: bytes = EMPTY_MERKLE_ROOT,
    prev_expires_unix_ms: int = 0,
) -> bytes:
    """Sign a constant-size ``RelaySessionVouch`` (~280 B, O(1) in learner count)."""
    pol = optional(run_object)
    _require(pol is not None, D.REFUSED_POLICY, "learner_tier policy required")
    lease_cap = int(pol["session_lease_ms"])
    _require(0 < int(expires_unix_ms) - int(issued_unix_ms) <= lease_cap, D.REFUSED_LIMIT, "vouch TTL exceeds session_lease_ms")
    _require(int(relay_lease_id) > 0, D.REFUSED_AUTH, "positive relay_lease_id required")
    rpub = _public_from_seed(relay_seed)
    rpeer = ids.peer_id(rpub)
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "relay_peer_id": rpeer,
        "relay_pubkey": rpub,
        "vouch_seq": int(vouch_seq),
        "session_set_root": bytes(session_set_root),
        "session_count": int(session_count),
        "revocation_epoch": int(revocation_epoch),
        "issued_unix_ms": int(issued_unix_ms),
        "expires_unix_ms": int(expires_unix_ms),
        "relay_lease_id": str(int(relay_lease_id)),
        "prev_vouch_seq": int(prev_vouch_seq),
        "prev_session_set_root": bytes(prev_session_set_root),
        "prev_expires_unix_ms": int(prev_expires_unix_ms),
    }
    payload_bytes = cbor.encode(payload)
    sig = _sign_bytes(relay_seed, DOMAIN_RELAY_VOUCH + payload_bytes)
    return cbor.encode({"v": 1, "payload": payload_bytes, "sig": sig})


def verify_relay_vouch(
    raw: bytes,
    *,
    run_object: Mapping[str, Any],
    active_relays: Mapping[bytes, bytes] | None = None,
    now_ms: int | None = None,
    check_expiry: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of a signed ``RelaySessionVouch``."""
    pol = optional(run_object)
    _require(pol is not None and is_enabled(run_object), D.REFUSED_POLICY, "learner_tier not enabled")
    env = _decode_cbor(raw, max_size=MAX_VOUCH_BYTES, status=D.REFUSED_SIGNATURE)
    _require(type(env) is dict and set(env) == {"v", "payload", "sig"}, D.REFUSED_SIGNATURE, "malformed vouch envelope")
    _require(env["v"] == 1 and type(env["payload"]) is bytes and type(env["sig"]) is bytes and len(env["sig"]) == 64,
             D.REFUSED_SIGNATURE, "invalid vouch envelope")
    payload = _decode_cbor(env["payload"], max_size=MAX_VOUCH_BYTES, status=D.RECORD_REJECTED)
    required = {
        "v",
        "binding",
        "relay_peer_id",
        "relay_pubkey",
        "vouch_seq",
        "session_set_root",
        "session_count",
        "revocation_epoch",
        "issued_unix_ms",
        "expires_unix_ms",
        "relay_lease_id",
        "prev_vouch_seq",
        "prev_session_set_root",
        "prev_expires_unix_ms",
    }
    _require(type(payload) is dict and set(payload) == required and payload["v"] == 1, D.RECORD_REJECTED, "invalid vouch body")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "vouch binding mismatch")
    rpeer = payload["relay_peer_id"]
    rpub = payload["relay_pubkey"]
    _require(type(rpub) is bytes and len(rpub) == 32 and type(rpeer) is bytes and ids.peer_id(rpub) == rpeer,
             D.REFUSED_BINDING, "vouch relay identity mismatch")
    if active_relays is not None:
        expected_pub = active_relays.get(rpeer)
        _require(expected_pub is not None and bytes(expected_pub) == rpub, D.NOT_IN_RELAY_SET, "vouching relay is not active/eligible")
    _verify_sig(rpub, DOMAIN_RELAY_VOUCH + env["payload"], env["sig"], detail="bad relay vouch signature")
    _require(type(payload["vouch_seq"]) is int and payload["vouch_seq"] >= 1, D.RECORD_REJECTED, "invalid vouch_seq")
    _require(type(payload["session_set_root"]) is bytes and len(payload["session_set_root"]) == 32, D.RECORD_REJECTED, "invalid session_set_root")
    _require(type(payload["prev_session_set_root"]) is bytes and len(payload["prev_session_set_root"]) == 32, D.RECORD_REJECTED, "invalid prev_session_set_root")
    _require(type(payload["session_count"]) is int and 0 <= payload["session_count"] <= int(pol["max_learners_per_relay"]),
             D.REFUSED_LIMIT, "vouch session_count out of bounds")
    _require(type(payload["revocation_epoch"]) is int and payload["revocation_epoch"] >= 0, D.RECORD_REJECTED, "invalid revocation_epoch")
    _require(type(payload["relay_lease_id"]) is str and payload["relay_lease_id"].isdigit() and int(payload["relay_lease_id"]) > 0,
             D.REFUSED_AUTH, "invalid relay_lease_id")
    issued = payload["issued_unix_ms"]
    expires = payload["expires_unix_ms"]
    lease_cap = int(pol["session_lease_ms"])
    _require(type(issued) is int and type(expires) is int and 0 < expires - issued <= lease_cap,
             D.REFUSED_LIMIT, "vouch validity window exceeds session_lease_ms")
    if check_expiry:
        now = _now_ms() if now_ms is None else int(now_ms)
        max_skew = int(run_object.get("timing", {}).get("max_skew", 5_000))
        _require(issued <= now + max_skew, D.REFUSED_AUTH, "vouch issued in the future")
        _require(now < expires, D.REFUSED_AUTH, "relay vouch expired")
    return payload


def encode_session_proof(
    *,
    vouch_bytes: bytes,
    leaf: Mapping[str, Any],
    merkle_path: Sequence[Mapping[str, Any]],
    admission_record_bytes: bytes | None = None,
) -> bytes:
    validate_session_leaf(leaf)
    body: dict[str, Any] = {
        "v": 1,
        "vouch_bytes": bytes(vouch_bytes),
        "leaf": dict(leaf),
        "merkle_path": [{"side": str(s["side"]), "hash": bytes(s["hash"])} for s in merkle_path],
    }
    if admission_record_bytes is not None:
        body["admission_record_bytes"] = bytes(admission_record_bytes)
    return cbor.encode(body)


def decode_session_proof(raw: bytes) -> dict[str, Any]:
    body = _decode_cbor(raw, max_size=MAX_PROOF_BYTES, status=D.REFUSED_AUTH)
    _require(type(body) is dict and body.get("v") == 1, D.REFUSED_AUTH, "invalid session proof version")
    allowed = {"v", "vouch_bytes", "leaf", "merkle_path", "admission_record_bytes"}
    required = {"v", "vouch_bytes", "leaf", "merkle_path"}
    _require(required <= set(body) <= allowed, D.REFUSED_AUTH, "invalid session proof fields")
    _require(type(body["vouch_bytes"]) is bytes and isinstance(body["merkle_path"], list), D.REFUSED_AUTH, "malformed session proof")
    validate_session_leaf(body["leaf"])
    return body


# ---------------------------------------------------------------------------
# Admission, revocation, and explicit learner fence store
# ---------------------------------------------------------------------------


class LearnerAdmissionStore:
    """Control-store reader/writer for validator-signed admissions, revocations, and explicit learner fences.

    Uses ``store.txn`` for all writes (compatible with real ``EtcdControlStore``) and derives
    the validator trust root strictly from the sealed ``RunObject`` via ``open_admission``.
    """

    def __init__(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        partition: S.Partition | None = None,
    ):
        self.store = store
        self.ro = dict(run_object)
        self.partition = partition if partition is not None else S.Partition(str(run_object["run_id"]), "members")
        self._vmap, self._thresh, _ = OA.validator_map(self.ro)

    def admit_key(self, pid: str) -> str:
        return self.partition.key(S.rest(PREFIX_OPEN_ADMIT, pid))

    def revoke_key(self, pid: str) -> str:
        return self.partition.key(S.rest(PREFIX_OPEN_REVOKE, pid))

    def revoke_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_OPEN_REVOKE}/")

    def fence_key(self, pid: str, inc: int) -> str:
        return self.partition.key(S.rest(PREFIX_LEARNER_FENCE, pid, int(inc)))

    def fence_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_FENCE}/")

    def session_key(self, pid: str) -> str:
        return self.partition.key(S.rest(PREFIX_LEARNER_SESSION, pid))

    def session_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_SESSION}/")

    def departed_key(self, pid: str, inc: int) -> str:
        return self.partition.key(S.rest(PREFIX_LEARNER_DEPARTED, pid, int(inc)))

    def departed_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_DEPARTED}/")

    def read_departed(self, pid: str, inc: int) -> dict[str, Any] | None:
        row, _ = self._safe_get(self.departed_key(pid, int(inc)))
        if row is None:
            return None
        try:
            doc = _decode_cbor(row.value, max_size=4096, status=D.REFUSED_STATE)
            return doc if isinstance(doc, dict) else {"v": 1, "participant_id": str(pid), "incarnation": int(inc)}
        except DynError:
            return {"v": 1, "participant_id": str(pid), "incarnation": int(inc)}

    def is_departed(self, pid: str, inc: int) -> bool:
        return self.read_departed(pid, inc) is not None

    def mark_departed(
        self,
        pid: str,
        inc: int,
        *,
        reason: str,
        now_ms: int,
        session_epoch: int = 0,
        relay_peer_id: bytes = b"",
        session_nonce: bytes = b"",
    ) -> int:
        doc: dict[str, Any] = {
            "v": 1,
            "participant_id": str(pid),
            "incarnation": int(inc),
            "reason": str(reason),
            "departed_unix_ms": int(now_ms),
        }
        if int(session_epoch) > 0:
            doc["session_epoch"] = int(session_epoch)
        if relay_peer_id:
            doc["relay_peer_id"] = bytes(relay_peer_id)
        if session_nonce:
            doc["session_nonce"] = bytes(session_nonce)
        return self._txn_write([], [Put(self.departed_key(pid, int(inc)), cbor.encode(doc))])

    def vouch_key(self, relay_peer_id: bytes) -> str:
        return self.partition.key(S.rest(PREFIX_LEARNER_VOUCH, bytes(relay_peer_id).hex()))

    def vouch_hist_key(self, relay_peer_id: bytes) -> str:
        return self.partition.key(S.rest(PREFIX_LEARNER_VOUCH_HIST, bytes(relay_peer_id).hex()))

    def read_vouch_history(self, relay_peer_id: bytes) -> tuple[dict[int, tuple[bytes, int, str]], int]:
        """Fetch committed vouch root history for ``relay_peer_id`` directly from the control store (Item 3)."""
        row, _ = self._safe_get(self.vouch_hist_key(relay_peer_id))
        if row is None or int(row.lease) <= 0:
            return {}, 0
        try:
            doc = _decode_cbor(row.value, max_size=32 << 10, status=D.REFUSED_STATE)
        except DynError:
            return {}, 0
        if (
            type(doc) is not dict
            or doc.get("v") != 1
            or doc.get("binding") != _binding_of(self.ro)
            or doc.get("relay_peer_id") != bytes(relay_peer_id)
            or str(doc.get("relay_lease_id", "")) != str(row.lease)
            or not isinstance(doc.get("entries"), list)
        ):
            return {}, 0
        lease_str = str(row.lease)
        out: dict[int, tuple[bytes, int, str]] = {}
        for item in doc["entries"][-64:]:
            if (
                isinstance(item, list)
                and len(item) == 3
                and type(item[0]) is int
                and item[0] > 0
                and type(item[1]) is bytes
                and len(item[1]) == 32
                and type(item[2]) is int
                and item[2] > 0
            ):
                out[int(item[0])] = (bytes(item[1]), int(item[2]), lease_str)
        return out, int(row.lease)

    def vouch_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_VOUCH}/")

    def epoch_key(self) -> str:
        return self.partition.key(KEY_REVOCATION_EPOCH)

    def _safe_get(self, key: str, *, revision: int = 0) -> tuple[Row | None, int]:
        try:
            if revision:
                return self.store.get(key, revision=revision)
            return self.store.get(key)
        except DynError:
            raise
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"control store read failed: {exc}") from None

    def _safe_get_many_paged(self, keys: Sequence[str], *, revision: int = 0) -> tuple[dict[str, Row | None], int]:
        """Read exact keys in chunks <= MAX_GET_MANY_CHUNK so etcd's 128-op txn cap is never exceeded."""
        if not keys:
            return {}, revision or (self.store.revision() if hasattr(self.store, "revision") else 0)
        found: dict[str, Row | None] = {}
        pin_rev = int(revision)
        try:
            for offset in range(0, len(keys), MAX_GET_MANY_CHUNK):
                chunk = list(keys[offset : offset + MAX_GET_MANY_CHUNK])
                if pin_rev:
                    part, actual = self.store.get_many(chunk, revision=pin_rev)
                else:
                    part, actual = self.store.get_many(chunk)
                    pin_rev = int(actual)
                found.update(part)
        except DynError:
            raise
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"control store batch read failed: {exc}") from None
        return found, pin_rev

    def _txn_write(self, compares: Sequence[Cmp], puts: Sequence[Put]) -> int:
        """Commit puts through ``store.txn``; never masks programming errors like AttributeError."""
        try:
            res = self.store.txn(list(compares), list(puts))
        except DynError:
            raise
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"control store txn failed: {exc}") from None
        if not res.succeeded:
            raise DynError(D.RETRY_UNAVAILABLE, "control store txn compare failed")
        return int(res.revision)

    def put_vouch(self, relay_peer_id: bytes, vouch_bytes: bytes, *, lease_id: int, extra_puts: Sequence[Put] = ()) -> int:
        _require(int(lease_id) > 0, D.REFUSED_AUTH, "positive lease_id required for vouch commit")
        puts = [Put(self.vouch_key(relay_peer_id), bytes(vouch_bytes), lease=int(lease_id)), *extra_puts]
        return self._txn_write([], puts)

    def _decode_epoch_row(self, row: Row | None) -> dict[str, Any]:
        if row is None:
            return {"v": 1, "epoch": 0, "revoked_digest": bytes(32), "updated_unix_ms": 0}
        val = _decode_cbor(row.value, max_size=4096, status=D.REFUSED_STATE)
        _require(
            type(val) is dict
            and set(val) == {"v", "epoch", "revoked_digest", "updated_unix_ms"}
            and val["v"] == 1
            and type(val["epoch"]) is int
            and val["epoch"] >= 0
            and type(val["revoked_digest"]) is bytes
            and len(val["revoked_digest"]) == 32,
            D.REFUSED_STATE,
            "corrupt learner revocation epoch",
        )
        return val

    def read_revocation_epoch(self) -> dict[str, Any]:
        row, _ = self._safe_get(self.epoch_key())
        return self._decode_epoch_row(row)

    def _put_with_atomic_epoch_bump(self, extra_puts: Sequence[Put], event_bytes: bytes, *, now_ms: int) -> int:
        """Atomically write ``extra_puts`` and CAS-increment ``learner-revocation/epoch`` in one etcd txn."""
        ek = self.epoch_key()
        ev_hash = hashlib.sha256(event_bytes).digest()
        for _ in range(8):
            row, _ = self._safe_get(ek)
            cur = self._decode_epoch_row(row)
            new_epoch = int(cur["epoch"]) + 1
            new_digest = hashlib.sha256(cur["revoked_digest"] + ev_hash).digest()
            encoded = cbor.encode(
                {
                    "v": 1,
                    "epoch": new_epoch,
                    "revoked_digest": new_digest,
                    "updated_unix_ms": int(now_ms),
                }
            )
            cmp_op = Cmp(ek, "CREATE", "EQUAL", 0) if row is None else Cmp(ek, "MOD", "EQUAL", int(row.mod_revision))
            try:
                res = self.store.txn([cmp_op], list(extra_puts) + [Put(ek, encoded)])
            except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"atomic revocation/epoch commit failed: {exc}") from None
            if res.succeeded:
                return new_epoch
        raise DynError(D.RETRY_UNAVAILABLE, "revocation epoch CAS contention exhausted")

    def put_admission_record(self, participant_id: str, raw: bytes, *, now_ms: int | None = None) -> dict[str, Any]:
        payload = _verify_admit(
            raw,
            run_object=self.ro,
            participant_id=participant_id,
            now_ms=now_ms,
        )
        self._txn_write([], [Put(self.admit_key(participant_id), bytes(raw))])
        return payload

    def read_admission_record(
        self,
        participant_id: str,
        *,
        incarnation: int | None = None,
        now_ms: int | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        row, _ = self._safe_get(self.admit_key(participant_id))
        _require(row is not None, D.REFUSED_AUTH, "learner admission record absent")
        payload = _verify_admit(
            row.value,
            run_object=self.ro,
            participant_id=participant_id,
            incarnation=incarnation,
            now_ms=now_ms,
        )
        return row.value, payload

    def put_revocation_record(self, participant_id: str, raw: bytes, *, now_ms: int | None = None) -> int:
        _verify_revoke(raw, run_object=self.ro, participant_id=participant_id)
        ts = _now_ms() if now_ms is None else int(now_ms)
        return self._put_with_atomic_epoch_bump([Put(self.revoke_key(participant_id), bytes(raw))], bytes(raw), now_ms=ts)

    def fence_learner(self, participant_id: str, incarnation: int, *, reason: str, now_ms: int) -> int:
        _require(ids.is_hex64(participant_id) and int(incarnation) >= 1, D.RECORD_REJECTED, "invalid fence target")
        raw = cbor.encode(
            {
                "v": 1,
                "binding": _binding_of(self.ro),
                "participant_id": str(participant_id),
                "incarnation": int(incarnation),
                "reason": str(reason),
                "fenced_unix_ms": int(now_ms),
            }
        )
        return self._put_with_atomic_epoch_bump(
            [Put(self.fence_key(participant_id, int(incarnation)), raw)],
            raw,
            now_ms=int(now_ms),
        )

    def _decode_session_pointer(self, raw: bytes, *, participant_id: str | None = None) -> dict[str, Any]:
        val = _decode_cbor(raw, max_size=4096, status=D.REFUSED_STATE)
        required = {
            "v",
            "binding",
            "participant_id",
            "incarnation",
            "incarnation_opens",
            "session_epoch",
            "relay_peer_id",
            "session_nonce",
            "session_token",
            "opened_unix_ms",
        }
        allowed = required | {"relay_lease_id", "composer_base", "composer_count"}
        _require(
            type(val) is dict and required <= set(val) <= allowed and val["v"] == 1,
            D.REFUSED_STATE,
            "corrupt learner session pointer",
        )
        if "relay_lease_id" in val:
            _require(
                type(val["relay_lease_id"]) is int and val["relay_lease_id"] >= 0,
                D.REFUSED_STATE,
                "corrupt learner session pointer relay_lease_id",
            )
        if "composer_base" in val:
            _require(
                type(val["composer_base"]) is int and TIER_COMPOSER_BASE_START <= val["composer_base"] < TIER_COMPOSER_BASE_MAX,
                D.REFUSED_STATE,
                "corrupt learner session pointer composer_base",
            )
        if "composer_count" in val:
            _require(
                type(val["composer_count"]) is int and 1 <= val["composer_count"] <= 64,
                D.REFUSED_STATE,
                "corrupt learner session pointer composer_count",
            )
        _require(val["binding"] == _binding_of(self.ro), D.REFUSED_BINDING, "session pointer binding mismatch")
        if participant_id is not None:
            _require(val["participant_id"] == participant_id, D.REFUSED_BINDING, "session pointer subject mismatch")
        _require(
            type(val["incarnation"]) is int and val["incarnation"] >= 1
            and type(val["incarnation_opens"]) is int and val["incarnation_opens"] >= 1
            and type(val["session_epoch"]) is int and val["session_epoch"] >= 1
            and type(val["relay_peer_id"]) is bytes and 1 <= len(val["relay_peer_id"]) <= 64
            and type(val["session_nonce"]) is bytes and len(val["session_nonce"]) == 16
            and type(val["session_token"]) is bytes and len(val["session_token"]) == 32,
            D.REFUSED_STATE,
            "corrupt learner session pointer fields",
        )
        expected_tok = derive_session_token(
            val["relay_peer_id"],
            val["participant_id"],
            val["incarnation"],
            val["session_epoch"],
            val["session_nonce"],
        )
        _require(val["session_token"] == expected_tok, D.REFUSED_STATE, "corrupt session pointer token")
        return val

    def delete_session_pointer_if_match(
        self,
        participant_id: str,
        *,
        expected_relay_peer_id: bytes | None = None,
        expected_session_epoch: int | None = None,
        expected_incarnation: int | None = None,
        max_session_epoch: int | None = None,
        freed_out: list[tuple[int, int]] | None = None,
    ) -> bool:
        """CAS-delete ``learner-session/<pid>`` only if it still names the departed session (Item 8).

        Never deletes a newer failed-over session on another relay or higher epoch.
        When the CAS delete succeeds, atomically reclaims the session's ``[composer_base, +composer_count)``
        range (Item 3) — either appending to ``freed_out`` for batch release or releasing immediately.
        """
        sk = self.session_key(participant_id)
        for _ in range(4):
            row, _ = self._safe_get(sk)
            if row is None:
                return False
            try:
                cur = self._decode_session_pointer(row.value, participant_id=participant_id)
            except DynError:
                cur = None
            if cur is not None:
                if expected_relay_peer_id is not None and bytes(cur["relay_peer_id"]) != bytes(expected_relay_peer_id):
                    return False
                if expected_incarnation is not None and int(cur["incarnation"]) != int(expected_incarnation):
                    return False
                if expected_session_epoch is not None and int(cur["session_epoch"]) != int(expected_session_epoch):
                    return False
                if max_session_epoch is not None and int(cur["session_epoch"]) > int(max_session_epoch):
                    return False
            from mesh.runtime.expert_owner_hosts import note_lease_ending as _note_lease_ending  # expert lane hook
            _note_lease_ending(self, participant_id, cur)  # inert unless trusted owner hosts are sealed
            try:
                res = self.store.txn([Cmp(sk, "MOD", "EQUAL", int(row.mod_revision))], [Delete(sk)])
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                return False
            if res.succeeded:
                if cur is not None:
                    cbase = int(cur.get("composer_base", 0) or 0)
                    ccount = int(cur.get("composer_count", 0) or 0)
                    if cbase >= TIER_COMPOSER_BASE_START and ccount >= 1:
                        if freed_out is not None:
                            freed_out.append((cbase, ccount))
                        else:
                            try:
                                self.release_composer_ranges([(cbase, ccount)])
                            except DynError:
                                pass
                return True
        return False

    def reap_stale_session_pointers(
        self,
        *,
        now_ms: int,
        max_reap: int = 512,
        prefetched_vouch_rows: Sequence[Any] | None = None,
        prefetched_ptr_rows: Sequence[Any] | None = None,
        prefetched_revoked_min_inc: Mapping[str, int] | None = None,
        prefetched_fenced_pairs: set[tuple[str, int]] | None = None,
    ) -> int:
        """Delete orphaned ``learner-session/*`` rows using O(1) prefix reads (Item 8 / F10)."""
        pol = optional(self.ro) or {}
        lease_ms = int(pol.get("session_lease_ms", DEFAULT_SESSION_LEASE_MS))
        # Read live relay vouches (O(R) keys)
        if prefetched_vouch_rows is not None:
            vouch_rows = prefetched_vouch_rows
        else:
            vouch_rows, _ = self.store.range_prefix(self.vouch_prefix(), page=256)
        live_relays: dict[bytes, tuple[int, int]] = {}  # relay_peer_id -> (lease_id, expires_unix_ms)
        for vrow in vouch_rows:
            try:
                vdoc = verify_relay_vouch(vrow.value, run_object=self.ro, active_relays=None, check_expiry=False)
                if int(vdoc["expires_unix_ms"]) >= int(now_ms):
                    live_relays[bytes(vdoc["relay_peer_id"])] = (
                        int(vdoc["relay_lease_id"]),
                        int(vdoc["expires_unix_ms"]),
                    )
            except DynError:
                continue
        if prefetched_ptr_rows is not None:
            ptr_rows = prefetched_ptr_rows
        else:
            ptr_rows, _ = self.store.range_prefix(self.session_prefix(), page=1000)
        if not ptr_rows:
            return 0
        if prefetched_revoked_min_inc is not None:
            revoked_min_inc = prefetched_revoked_min_inc
        else:
            rev_pfx = self.revoke_prefix()
            rev_rows, _ = self.store.range_prefix(rev_pfx, page=1000)
            revoked_min_inc = {}
            for rrow in rev_rows:
                if rrow.key.startswith(rev_pfx):
                    rpid = rrow.key[len(rev_pfx):]
                    try:
                        rdoc = _verify_revoke(rrow.value, run_object=self.ro, participant_id=rpid)
                        revoked_min_inc[rpid] = int(rdoc["min_incarnation"])
                    except DynError:
                        revoked_min_inc[rpid] = 1
        if prefetched_fenced_pairs is not None:
            fenced_pairs = prefetched_fenced_pairs
        else:
            fence_pfx = self.fence_prefix()
            fence_rows, _ = self.store.range_prefix(fence_pfx, page=1000)
            fenced_pairs = set()
            for frow in fence_rows:
                if frow.key.startswith(fence_pfx):
                    fparts = frow.key[len(fence_pfx):].split("/")
                    if len(fparts) == 2 and fparts[1].isdigit():
                        fenced_pairs.add((fparts[0], int(fparts[1])))
        reaped = 0
        freed_ranges: list[tuple[int, int]] = []
        live_composer_intervals: list[tuple[int, int]] = []
        for row in ptr_rows:
            if reaped >= int(max_reap):
                break
            try:
                cur = self._decode_session_pointer(row.value)
            except DynError:
                cur = None
            stale = False
            if cur is None:
                stale = True
            else:
                rpeer = bytes(cur["relay_peer_id"])
                opened = int(cur.get("opened_unix_ms", 0))
                rinfo = live_relays.get(rpeer)
                if rinfo is None:
                    if int(now_ms) >= opened + lease_ms:
                        stale = True
                else:
                    v_lease, _v_exp = rinfo
                    ptr_lease = int(cur.get("relay_lease_id", 0))
                    if ptr_lease > 0 and v_lease > 0 and ptr_lease != v_lease and int(now_ms) >= opened + lease_ms:
                        stale = True
                if not stale:
                    cpid = str(cur["participant_id"])
                    cinc = int(cur["incarnation"])
                    min_rev = revoked_min_inc.get(cpid)
                    if (min_rev is not None and cinc >= min_rev) or (cpid, cinc) in fenced_pairs:
                        stale = True
            if stale:
                try:
                    res = self.store.txn([Cmp(row.key, "MOD", "EQUAL", int(row.mod_revision))], [Delete(row.key)])
                    if res.succeeded:
                        reaped += 1
                        if cur is not None:
                            cb = int(cur.get("composer_base", 0) or 0)
                            cc = int(cur.get("composer_count", 0) or 0)
                            if cb >= TIER_COMPOSER_BASE_START and cc >= 1:
                                freed_ranges.append((cb, cc))
                except (StoreUnavailable, StoreError, AmbiguousCommit):
                    continue
            elif cur is not None:
                cb = int(cur.get("composer_base", 0) or 0)
                cc = int(cur.get("composer_count", 0) or 0)
                if cb >= TIER_COMPOSER_BASE_START and cc >= 1:
                    live_composer_intervals.append((cb, cb + cc))
        # Also reclaim unused composer pool blocks belonging to dead relays (e.g. after SIGKILL).
        try:
            pool_pfx = self.composer_pool_prefix()
            pool_rows, _ = self.store.range_prefix(pool_pfx, page=256)
            for prow in pool_rows:
                try:
                    pdoc = cbor.decode(prow.value, max_size=16384)
                except Exception:
                    continue
                if not isinstance(pdoc, dict):
                    continue
                rpeer = bytes(pdoc.get("relay_peer_id") or b"")
                rlease = int(pdoc.get("relay_lease_id", 0) or 0)
                rinfo = live_relays.get(rpeer)
                dead_relay = (rinfo is None) or (rlease > 0 and rinfo[0] > 0 and rinfo[0] != rlease)
                if not dead_relay:
                    continue
                updated_ms = int(pdoc.get("updated_unix_ms", 0) or 0)
                if int(now_ms) < updated_ms + lease_ms:
                    continue
                res = self.store.txn([Cmp(prow.key, "MOD", "EQUAL", int(prow.mod_revision))], [Delete(prow.key)])
                if res.succeeded:
                    for blk in pdoc.get("blocks") or ():
                        if isinstance(blk, (list, tuple)) and len(blk) == 2:
                            bs, be = int(blk[0]), int(blk[1])
                            for sub_s, sub_e in _subtract_intervals((bs, be), live_composer_intervals):
                                if sub_e > sub_s:
                                    freed_ranges.append((sub_s, sub_e - sub_s))
        except (StoreUnavailable, StoreError, AmbiguousCommit):
            pass
        if freed_ranges:
            try:
                self.release_composer_ranges(freed_ranges)
            except DynError:
                pass
        return reaped

    def read_session_pointer(self, participant_id: str) -> dict[str, Any] | None:
        row, _ = self._safe_get(self.session_key(participant_id))
        if row is None:
            return None
        return self._decode_session_pointer(row.value, participant_id=participant_id)

    def composer_next_key(self) -> str:
        return self.partition.key(PREFIX_LEARNER_COMPOSER_NEXT)

    def composer_pool_prefix(self) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_COMPOSER_POOL}/")

    def composer_pool_key(self, relay_peer_id: bytes) -> str:
        return self.partition.key(f"{PREFIX_LEARNER_COMPOSER_POOL}/{bytes(relay_peer_id).hex()}")

    @staticmethod
    def _decode_composer_state(raw: bytes | None) -> tuple[int, list[list[int]], int]:
        if raw is None:
            return TIER_COMPOSER_BASE_START, [], 0
        try:
            cur = cbor.decode(raw, max_size=65536)
            if isinstance(cur, dict):
                nxt = max(TIER_COMPOSER_BASE_START, int(cur["next"]))
                raw_free = cur.get("free") or []
                free = [[int(iv[0]), int(iv[1])] for iv in raw_free if isinstance(iv, (list, tuple)) and len(iv) == 2 and int(iv[1]) > int(iv[0])]
                reclaimed = int(cur.get("reclaimed_total", 0) or 0)
                return nxt, free, reclaimed
            return max(TIER_COMPOSER_BASE_START, int(cur)), [], 0
        except Exception as exc:
            raise DynError(D.REFUSED_STATE, f"corrupt learner-composer-next: {exc}") from None

    @staticmethod
    def _coalesce_free_intervals(
        free: Sequence[Sequence[int]],
        extra: Sequence[tuple[int, int]],
        *,
        start_min: int = TIER_COMPOSER_BASE_START,
        next_cursor: int,
    ) -> tuple[int, list[list[int]]]:
        """Merge & coalesce sorted disjoint free intervals and shrink ``next_cursor`` when top touches it."""
        all_ivs: list[tuple[int, int]] = []
        for iv in free:
            s, e = max(start_min, int(iv[0])), min(next_cursor, int(iv[1]))
            if e > s:
                all_ivs.append((s, e))
        for base, count in extra:
            s = max(start_min, int(base))
            e = min(next_cursor, int(base) + int(count))
            if e > s:
                all_ivs.append((s, e))
        if not all_ivs:
            return next_cursor, []
        all_ivs.sort()
        merged: list[list[int]] = []
        for s, e in all_ivs:
            if merged and s <= merged[-1][1]:
                if e > merged[-1][1]:
                    merged[-1][1] = e
            else:
                merged.append([s, e])
        # Shrink next_cursor whenever the highest free interval touches next_cursor.
        while merged and merged[-1][1] >= next_cursor:
            next_cursor = max(start_min, merged[-1][0])
            merged.pop()
        if len(merged) > 2048:
            merged = merged[:2048]
        return next_cursor, merged

    def composer_allocator_stats(self) -> dict[str, Any]:
        row, _ = self._safe_get(self.composer_next_key())
        nxt, free, reclaimed = self._decode_composer_state(None if row is None else row.value)
        return {
            "next": nxt,
            "free_intervals": len(free),
            "free_ids": sum(iv[1] - iv[0] for iv in free),
            "reclaimed_total": reclaimed,
            "allocated_high_water": max(0, nxt - TIER_COMPOSER_BASE_START),
        }

    def allocate_composer_block(
        self,
        count: int = TIER_COMPOSER_BATCH_SIZE,
        *,
        min_count: int | None = None,
        max_id: int | None = None,
    ) -> tuple[int, int]:
        """Atomically allocate a disjoint [start, end) range of composer_ids via etcd CAS (Items 3 & 7).

        Reuses reclaimed intervals from the coalesced free list (FIFO) before advancing ``next``,
        and honours ``min_count`` so near-capacity allocations succeed from remaining fragments.
        """
        n = int(count)
        _require(1 <= n <= 1024, D.RECORD_REJECTED, "invalid composer block size")
        req_min = n if min_count is None else max(1, min(n, int(min_count)))
        ceiling = TIER_COMPOSER_BASE_MAX if max_id is None else int(max_id)
        _require(ceiling > TIER_COMPOSER_BASE_START, D.REFUSED_POLICY, "invalid composer_id ceiling")
        ck = self.composer_next_key()
        for _ in range(32):
            row, _ = self._safe_get(ck)
            nxt, free, reclaimed = self._decode_composer_state(None if row is None else row.value)
            cmp_op = Cmp(ck, "CREATE", "EQUAL", 0) if row is None else Cmp(ck, "MOD", "EQUAL", int(row.mod_revision))

            alloc_start: int | None = None
            alloc_end: int | None = None
            new_free = [list(iv) for iv in free]
            new_nxt = nxt

            # 1. Prefer FIFO reuse from reclaimed free intervals with size >= req_min.
            for idx, iv in enumerate(new_free):
                avail = iv[1] - iv[0]
                if avail >= req_min:
                    take = min(n, avail)
                    alloc_start = iv[0]
                    alloc_end = iv[0] + take
                    if alloc_end >= iv[1]:
                        new_free.pop(idx)
                    else:
                        new_free[idx][0] = alloc_end
                    break

            # 2. Otherwise advance the high-water cursor within [TIER_COMPOSER_BASE_START, ceiling].
            if alloc_start is None:
                rem = ceiling - nxt
                _require(rem >= req_min, D.REFUSED_LIMIT, "tier-2 composer_id space exhausted")
                take = min(n, rem)
                alloc_start = nxt
                alloc_end = nxt + take
                new_nxt = alloc_end

            doc = {"v": 2, "next": new_nxt, "free": new_free, "reclaimed_total": reclaimed}
            try:
                res = self.store.txn([cmp_op], [Put(ck, cbor.encode(doc))])
            except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"composer block allocation failed: {exc}") from None
            if res.succeeded:
                return alloc_start, alloc_end
        raise DynError(D.RETRY_UNAVAILABLE, "composer block CAS contention exhausted")

    def release_composer_ranges(self, ranges: Sequence[tuple[int, int]]) -> int:
        """Atomically return reclaimed ``(base, count)`` composer ranges to the coalesced free pool (Item 3)."""
        cleaned = [(int(b), int(c)) for b, c in ranges if int(b) >= TIER_COMPOSER_BASE_START and int(c) >= 1]
        if not cleaned:
            return 0
        ck = self.composer_next_key()
        for _ in range(32):
            row, _ = self._safe_get(ck)
            if row is None:
                return 0
            nxt, free, reclaimed = self._decode_composer_state(row.value)
            before_free_ids = sum(iv[1] - iv[0] for iv in free)
            before_nxt = nxt
            new_nxt, new_free = self._coalesce_free_intervals(free, cleaned, next_cursor=nxt)
            after_free_ids = sum(iv[1] - iv[0] for iv in new_free)
            delta_reclaimed = max(0, (before_nxt - new_nxt) + (after_free_ids - before_free_ids))
            if delta_reclaimed == 0:
                return 0
            doc = {"v": 2, "next": new_nxt, "free": new_free, "reclaimed_total": reclaimed + delta_reclaimed}
            try:
                res = self.store.txn([Cmp(ck, "MOD", "EQUAL", int(row.mod_revision))], [Put(ck, cbor.encode(doc))])
            except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"composer range release failed: {exc}") from None
            if res.succeeded:
                return delta_reclaimed
        raise DynError(D.RETRY_UNAVAILABLE, "composer range release CAS contention exhausted")

    def record_relay_composer_pool(
        self,
        relay_peer_id: bytes,
        blocks: Sequence[tuple[int, int]],
        *,
        relay_lease_id: int,
        now_ms: int,
    ) -> None:
        """Persist a relay's currently held unused composer pool intervals for crash-reap recovery."""
        key = self.composer_pool_key(relay_peer_id)
        norm = [[int(s), int(e)] for s, e in blocks if int(e) > int(s)]
        if not norm:
            try:
                self.store.txn([], [Delete(key)])
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                pass
            return
        doc = {
            "v": 1,
            "relay_peer_id": bytes(relay_peer_id),
            "relay_lease_id": int(relay_lease_id),
            "updated_unix_ms": int(now_ms),
            "blocks": norm,
        }
        try:
            self.store.txn([], [Put(key, cbor.encode(doc), lease=int(relay_lease_id) if relay_lease_id > 0 else 0)])
        except (StoreUnavailable, StoreError, AmbiguousCommit):
            pass

    def claim_session_pointer(
        self,
        participant_id: str,
        incarnation: int,
        relay_peer_id: bytes,
        session_nonce: bytes,
        *,
        now_ms: int,
        max_incarnations_per_identity: int = DEFAULT_MAX_INCARNATIONS_PER_IDENTITY,
        relay_lease_id: int = 0,
        forbid_nonce_reuse: bool = False,
        composer_count: int = 1,
        allocate_composer: Callable[[int], int] | None = None,
    ) -> dict[str, Any]:
        """Atomically claim or supersede the single live session pointer for ``participant_id``.

        Enforces fleet-wide:
        - monotonic incarnation per identity (older incarnation refused with INCARNATION_STALE),
        - cap on distinct incarnations opened per identity (REFUSED_LIMIT),
        - strictly increasing ``session_epoch`` superseding any prior relay/nonce/lease/departed session,
        - loud refusal (REFUSED_REPLAY) if an evicted/departed ``session_nonce`` is reused (Item 2),
        - collision-free ``composer_base`` preserved across failover (Item 7).
        """
        sk = self.session_key(participant_id)
        dk = self.departed_key(participant_id, int(incarnation))
        rpeer = bytes(relay_peer_id)
        nonce = bytes(session_nonce)
        inc = int(incarnation)
        cap = int(max_incarnations_per_identity)
        rlease = int(relay_lease_id)
        req_ccount = max(1, min(64, int(composer_count)))
        _require(1 <= cap <= MAX_INCARNATIONS_PER_IDENTITY_CEILING, D.REFUSED_POLICY, "invalid max_incarnations_per_identity")
        fresh_cbase: int | None = None
        for _ in range(8):
            found, _ = self._safe_get_many_paged([sk, dk])
            row = found.get(sk)
            dep_row = found.get(dk)
            dep_epoch = 0
            dep_nonce: bytes | None = None
            if dep_row is not None:
                try:
                    dep_doc = _decode_cbor(dep_row.value, max_size=4096, status=D.REFUSED_STATE)
                    if isinstance(dep_doc, dict):
                        dep_epoch = int(dep_doc.get("session_epoch", 0) or 0)
                        dn = dep_doc.get("session_nonce")
                        if isinstance(dn, (bytes, bytearray)) and len(dn) == 16:
                            dep_nonce = bytes(dn)
                except DynError:
                    pass
            if dep_nonce is not None and dep_nonce == nonce:
                raise DynError(
                    D.REFUSED_REPLAY,
                    "learner session_nonce already departed; rotate session_nonce",
                )
            prev_cbase = 0
            prev_ccount = 0
            if row is not None:
                prev = self._decode_session_pointer(row.value, participant_id=participant_id)
                prev_inc = int(prev["incarnation"])
                _require(inc >= prev_inc, D.INCARNATION_STALE, f"incarnation {inc} superseded by {prev_inc}")
                prev_lease = int(prev.get("relay_lease_id", 0))
                prev_cbase = int(prev.get("composer_base", 0) or 0)
                prev_ccount = int(prev.get("composer_count", 0) or 0)
                if (
                    inc == prev_inc
                    and prev["relay_peer_id"] == rpeer
                    and prev["session_nonce"] == nonce
                    and (rlease <= 0 or prev_lease == rlease)
                ):
                    if forbid_nonce_reuse or (dep_epoch > 0 and dep_epoch >= int(prev["session_epoch"])):
                        raise DynError(
                            D.REFUSED_REPLAY,
                            "learner session_nonce reuse after eviction/departure; rotate session_nonce",
                        )
                    return prev
                opens = int(prev["incarnation_opens"]) + (1 if inc > prev_inc else 0)
                _require(opens <= cap, D.REFUSED_LIMIT, f"incarnation cap {cap} exceeded for {participant_id[:12]}")
                next_epoch = max(int(prev["session_epoch"]), dep_epoch) + 1
                cmp_op = Cmp(sk, "MOD", "EQUAL", int(row.mod_revision))
            else:
                opens = 1
                _require(opens <= cap, D.REFUSED_LIMIT, f"incarnation cap {cap} exceeded")
                next_epoch = max(1, dep_epoch + 1)
                cmp_op = Cmp(sk, "CREATE", "EQUAL", 0)
            if prev_cbase >= TIER_COMPOSER_BASE_START and prev_ccount >= req_ccount:
                cbase = prev_cbase
                ccount = prev_ccount
            else:
                if fresh_cbase is None:
                    if callable(allocate_composer):
                        fresh_cbase = int(allocate_composer(req_ccount))
                    else:
                        fresh_cbase = self.allocate_composer_block(req_ccount)[0]
                cbase = fresh_cbase
                ccount = req_ccount
            tok = derive_session_token(rpeer, participant_id, inc, next_epoch, nonce)
            doc: dict[str, Any] = {
                "v": 1,
                "binding": _binding_of(self.ro),
                "participant_id": str(participant_id),
                "incarnation": inc,
                "incarnation_opens": opens,
                "session_epoch": next_epoch,
                "relay_peer_id": rpeer,
                "session_nonce": nonce,
                "session_token": tok,
                "opened_unix_ms": int(now_ms),
                "composer_base": cbase,
                "composer_count": ccount,
            }
            if rlease > 0:
                doc["relay_lease_id"] = rlease
            try:
                res = self.store.txn([cmp_op], [Put(sk, cbor.encode(doc))])
            except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"session pointer claim failed: {exc}") from None
            if res.succeeded:
                return doc
        raise DynError(D.RETRY_UNAVAILABLE, "session pointer CAS contention exhausted")

    def check_not_revoked_or_fenced(self, participant_id: str, incarnation: int) -> None:
        """Fail-closed check against both validator-signed revocation and explicit learner fence."""
        rk = self.revoke_key(participant_id)
        fk = self.fence_key(participant_id, int(incarnation))
        found, _ = self._safe_get_many_paged([rk, fk])
        rev_row = found.get(rk)
        if rev_row is not None:
            # Fail closed even if the stored revocation bytes are corrupt.
            try:
                rev = _verify_revoke(rev_row.value, run_object=self.ro, participant_id=participant_id)
            except DynError as exc:
                raise DynError(D.REVOKED, f"corrupt revocation record (fail-closed): {exc}") from None
            if int(incarnation) >= int(rev["min_incarnation"]):
                raise DynError(D.REVOKED, f"learner revoked: {rev['reason']}")
        fence_row = found.get(fk)
        if fence_row is not None:
            raise DynError(D.REFUSED_AUTH, "learner incarnation is fenced")


# ---------------------------------------------------------------------------
# Per-relay watch-backed revocation & fence cache with revision bound (F6)
# ---------------------------------------------------------------------------


class RevocationFenceCache:
    """Watch-fed, revision-bounded cache of ``open-revoke/`` and ``learner-fence/`` rows.

    Eliminates per-session store reads during ``commit_vouch`` so 5,000+ sessions per
    relay never approach etcd's 128-op transaction cap and immediately catch revocations
    written through ``open_admission`` directly.
    """

    def __init__(
        self,
        admission_store: LearnerAdmissionStore,
        *,
        page_size: int = 500,
    ):
        self.admission_store = admission_store
        self.store = admission_store.store
        self.ro = admission_store.ro
        self.page_size = int(page_size)
        self._lock = threading.RLock()
        self._revoked: dict[str, int] = {}  # pid -> min_incarnation (1 on corrupt row = fail closed)
        self._fenced: set[tuple[str, int]] = set()
        self._sessions: dict[str, dict[str, Any]] = {}  # pid -> latest session pointer
        self._revision: int = 0
        self._synced_mono: float = 0.0
        self._watch_healthy: bool = False
        self._stop = threading.Event()
        self._watches: list[Any] = []
        self._threads: list[threading.Thread] = []

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def _apply_revoke_row(self, key: str, value: bytes | None) -> None:
        prefix = self.admission_store.revoke_prefix()
        if not key.startswith(prefix):
            return
        pid = key[len(prefix):]
        if not ids.is_hex64(pid):
            return
        if value is None:
            self._revoked.pop(pid, None)
            return
        try:
            rev = _verify_revoke(value, run_object=self.ro, participant_id=pid)
            self._revoked[pid] = int(rev["min_incarnation"])
        except DynError:
            self._revoked[pid] = 1  # fail closed on corrupt revocation row

    def _apply_fence_row(self, key: str, value: bytes | None) -> None:
        prefix = self.admission_store.fence_prefix()
        if not key.startswith(prefix):
            return
        rest = key[len(prefix):].split("/")
        if len(rest) != 2 or not ids.is_hex64(rest[0]) or not rest[1].isdigit():
            return
        target = (rest[0], int(rest[1]))
        if value is None:
            self._fenced.discard(target)
        else:
            self._fenced.add(target)

    def _apply_session_row(self, key: str, value: bytes | None) -> None:
        prefix = self.admission_store.session_prefix()
        if not key.startswith(prefix):
            return
        pid = key[len(prefix):]
        if not ids.is_hex64(pid):
            return
        if value is None:
            self._sessions.pop(pid, None)
            return
        try:
            self._sessions[pid] = self.admission_store._decode_session_pointer(value, participant_id=pid)
        except DynError:
            self._sessions.pop(pid, None)

    def sync_snapshot(self) -> int:
        """Full paginated snapshot of revoke, fence, and session prefixes at ONE consistent revision (0 txn ops)."""
        rev_prefix = self.admission_store.revoke_prefix()
        fence_prefix = self.admission_store.fence_prefix()
        sess_prefix = self.admission_store.session_prefix()
        try:
            rev_rows, snap_rev = self.store.range_prefix(rev_prefix, page=self.page_size)
            fence_rows, _ = self.store.range_prefix(fence_prefix, revision=snap_rev, page=self.page_size)
            sess_rows, _ = self.store.range_prefix(sess_prefix, revision=snap_rev, page=self.page_size)
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"revocation/fence snapshot failed: {exc}") from None
        with self._lock:
            self._revoked.clear()
            self._fenced.clear()
            self._sessions.clear()
            for r in rev_rows:
                self._apply_revoke_row(r.key, r.value)
            for r in fence_rows:
                self._apply_fence_row(r.key, r.value)
            for r in sess_rows:
                self._apply_session_row(r.key, r.value)
            self._revision = int(snap_rev)
            self._synced_mono = time.monotonic()
            return self._revision

    def sync_delta(self) -> int:
        """Incremental paginated catch-up using ``min_mod_revision`` (O(new revocations/fences/sessions))."""
        with self._lock:
            cur_rev = self._revision
        if cur_rev <= 0:
            return self.sync_snapshot()
        rev_prefix = self.admission_store.revoke_prefix()
        fence_prefix = self.admission_store.fence_prefix()
        sess_prefix = self.admission_store.session_prefix()
        try:
            rev_rows, new_rev = self.store.range_prefix(
                rev_prefix, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            fence_rows, _ = self.store.range_prefix(
                fence_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            sess_rows, _ = self.store.range_prefix(
                sess_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
        except Compacted:
            return self.sync_snapshot()
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"revocation/fence delta sync failed: {exc}") from None
        with self._lock:
            for r in rev_rows:
                self._apply_revoke_row(r.key, r.value)
            for r in fence_rows:
                self._apply_fence_row(r.key, r.value)
            for r in sess_rows:
                self._apply_session_row(r.key, r.value)
            if new_rev > self._revision:
                self._revision = int(new_rev)
            self._synced_mono = time.monotonic()
            return self._revision

    def start_watch(self) -> None:
        """Snapshot once and launch background watch threads if store supports ``watch``."""
        snap_rev = self.sync_snapshot()
        if not hasattr(self.store, "watch"):
            return
        with self._lock:
            if self._threads:
                return
            self._stop.clear()
            self._watch_healthy = True
            for prefix, apply_fn in (
                (self.admission_store.revoke_prefix(), self._apply_revoke_row),
                (self.admission_store.fence_prefix(), self._apply_fence_row),
                (self.admission_store.session_prefix(), self._apply_session_row),
            ):
                t = threading.Thread(
                    target=self._watch_loop,
                    args=(prefix, apply_fn, snap_rev + 1),
                    daemon=True,
                    name=f"rev-cache-{prefix[-12:]}",
                )
                self._threads.append(t)
                t.start()

    def _watch_loop(self, prefix: str, apply_fn: Callable[[str, bytes | None], None], start_rev: int) -> None:
        cur_start = int(start_rev)
        need_resync = False
        while not self._stop.is_set():
            w = None
            try:
                if need_resync:
                    cur_start = self.sync_delta() + 1
                    need_resync = False
                w = self.store.watch(prefix, cur_start)
                with self._lock:
                    self._watches.append(w)
                    self._watch_healthy = True
                for batch in w:
                    if self._stop.is_set():
                        break
                    with self._lock:
                        for ev in batch.events:
                            val = None if ev.type == "DELETE" else ev.row.value
                            apply_fn(ev.row.key, val)
                        if batch.revision > self._revision:
                            self._revision = int(batch.revision)
                        self._synced_mono = time.monotonic()
                    cur_start = int(batch.revision) + 1
                if not self._stop.is_set():
                    with self._lock:
                        self._watch_healthy = False
                    need_resync = True
                    time.sleep(0.2)
            except Compacted:
                with self._lock:
                    self._watch_healthy = False
                if not self._stop.is_set():
                    try:
                        cur_start = self.sync_snapshot() + 1
                        need_resync = False
                    except Exception:
                        need_resync = True
                        time.sleep(0.25)
            except Exception:
                with self._lock:
                    self._watch_healthy = False
                need_resync = True
                if not self._stop.is_set():
                    time.sleep(0.25)
            finally:
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass
                    with self._lock:
                        if w in self._watches:
                            self._watches.remove(w)

    def stop_watch(self) -> None:
        self._stop.set()
        with self._lock:
            watches = list(self._watches)
            threads = list(self._threads)
            self._watches.clear()
            self._threads.clear()
            self._watch_healthy = False
        for w in watches:
            try:
                w.close()
            except Exception:
                pass
        for t in threads:
            t.join(timeout=2.0)

    def ensure_fresh(self, *, max_staleness_ms: int = 0) -> int:
        """Ensure cache is caught up to a revision bound (0 per-session store reads)."""
        with self._lock:
            age_ms = (time.monotonic() - self._synced_mono) * 1000.0 if self._synced_mono else float("inf")
            if self._watch_healthy and self._revision > 0 and max_staleness_ms > 0 and age_ms <= max_staleness_ms:
                return self._revision
        return self.sync_delta()

    def is_revoked_or_fenced(self, participant_id: str, incarnation: int) -> bool:
        with self._lock:
            min_inc = self._revoked.get(participant_id)
            if min_inc is not None and int(incarnation) >= min_inc:
                return True
            return (participant_id, int(incarnation)) in self._fenced

    def is_session_superseded(self, leaf: Mapping[str, Any]) -> bool:
        with self._lock:
            ptr = self._sessions.get(str(leaf["participant_id"]))
            if ptr is None:
                return False
            return (
                int(ptr["incarnation"]) != int(leaf["incarnation"])
                or int(ptr["session_epoch"]) != int(leaf["session_epoch"])
                or bytes(ptr["session_token"]) != bytes(leaf["session_token"])
            )

    def get_session_pointer(self, participant_id: str) -> dict[str, Any] | None:
        with self._lock:
            ptr = self._sessions.get(participant_id)
            return None if ptr is None else dict(ptr)


# ---------------------------------------------------------------------------
# Per-relay in-memory learner session table & batched vouch publisher
# ---------------------------------------------------------------------------


@dataclass
class _SessionEntry:
    leaf: dict[str, Any]
    admission_record_bytes: bytes


class RelayLearnerSessionTable:
    """In-memory per-relay table of active learners (strictly <= 1 slot per identity)."""

    def __init__(self, *, max_learners: int):
        self.max_learners = int(max_learners)
        self._lock = threading.Lock()
        # Keyed by participant_id so a single identity can NEVER occupy more than 1 relay slot.
        self._sessions: dict[str, _SessionEntry] = {}

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def get(self, participant_id: str) -> _SessionEntry | None:
        with self._lock:
            e = self._sessions.get(str(participant_id))
            if e is None:
                return None
            return _SessionEntry(leaf=dict(e.leaf), admission_record_bytes=e.admission_record_bytes)

    def upsert(self, leaf: dict[str, Any], admission_record_bytes: bytes) -> None:
        validate_session_leaf(leaf)
        pid = str(leaf["participant_id"])
        inc = int(leaf["incarnation"])
        epoch = int(leaf["session_epoch"])
        with self._lock:
            existing = self._sessions.get(pid)
            if existing is not None:
                ex_inc = int(existing.leaf["incarnation"])
                ex_epoch = int(existing.leaf["session_epoch"])
                _require(inc >= ex_inc, D.INCARNATION_STALE, "stale learner incarnation")
                if inc == ex_inc:
                    _require(epoch >= ex_epoch, D.REFUSED_TERM, "stale learner session_epoch")
                    if epoch == ex_epoch and leaf["session_nonce"] == existing.leaf["session_nonce"]:
                        _require(
                            int(leaf["session_seq"]) > int(existing.leaf["session_seq"]),
                            D.REFUSED_TERM,
                            "stale or replayed learner session_seq",
                        )
            else:
                _require(len(self._sessions) < self.max_learners, D.RELAY_BUSY, "relay max_learners_per_relay reached")
            self._sessions[pid] = _SessionEntry(leaf=dict(leaf), admission_record_bytes=bytes(admission_record_bytes))

    def evict_expired_entries(self, now_ms: int) -> list[_SessionEntry]:
        with self._lock:
            expired: list[_SessionEntry] = []
            for pid, entry in list(self._sessions.items()):
                if int(entry.leaf["session_expires_ms"]) <= int(now_ms):
                    expired.append(_SessionEntry(leaf=dict(entry.leaf), admission_record_bytes=entry.admission_record_bytes))
                    self._sessions.pop(pid, None)
            return expired

    def evict_expired(self, now_ms: int) -> list[tuple[str, int]]:
        return [(str(e.leaf["participant_id"]), int(e.leaf["incarnation"])) for e in self.evict_expired_entries(now_ms)]

    def remove(self, participant_id: str, incarnation: int | None = None) -> int:
        with self._lock:
            existing = self._sessions.get(str(participant_id))
            if existing is None:
                return 0
            if incarnation is not None and int(existing.leaf["incarnation"]) != int(incarnation):
                return 0
            self._sessions.pop(str(participant_id), None)
            return 1

    def snapshot_entries(self) -> list[_SessionEntry]:
        with self._lock:
            return [
                _SessionEntry(leaf=dict(v.leaf), admission_record_bytes=v.admission_record_bytes)
                for _, v in sorted(self._sessions.items(), key=lambda kv: (kv[0], int(kv[1].leaf["incarnation"])))
            ]


class RelayVouchPublisher:
    """Single-relay batched vouch publisher: ONE etcd lease + ONE etcd write per vouch_period_ms."""

    def __init__(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        relay_seed: bytes,
        admission_store: LearnerAdmissionStore,
        clock: Callable[[], int] | None = None,
        max_incarnations_per_identity: int = DEFAULT_MAX_INCARNATIONS_PER_IDENTITY,
    ):
        pol = optional(run_object)
        _require(pol is not None and is_enabled(run_object), D.REFUSED_POLICY, "learner_tier must be enabled")
        _require(
            1 <= int(max_incarnations_per_identity) <= MAX_INCARNATIONS_PER_IDENTITY_CEILING,
            D.REFUSED_POLICY,
            "invalid max_incarnations_per_identity",
        )
        self.store = store
        self.ro = dict(run_object)
        self.policy = dict(pol)
        self.relay_seed = bytes(relay_seed)
        self.relay_pubkey = _public_from_seed(self.relay_seed)
        self.relay_peer_id = ids.peer_id(self.relay_pubkey)
        self.admission_store = admission_store
        self.clock = clock or (lambda: int(time.time() * 1000))
        self.max_incarnations_per_identity = int(max_incarnations_per_identity)
        self.table = RelayLearnerSessionTable(max_learners=int(pol["max_learners_per_relay"]))
        self.revocation_cache = RevocationFenceCache(admission_store)
        self._lock = threading.RLock()
        self.lease_id: int = 0
        self.lease_ttl_s: int = 0
        self.vouch_seq: int = 0
        self._last_vouch_bytes: bytes | None = None
        self._last_vouch_body: dict[str, Any] | None = None
        self._last_levels: list[list[bytes]] = []
        self._last_index: dict[tuple[str, int], int] = {}
        self._last_entries: dict[tuple[str, int], _SessionEntry] = {}
        self._committed_vouch_window: list[list[Any]] = []
        # Sealed relay tier policy: the last committed vouch is also kept as ONE immutable snapshot
        # (vouch bytes, tree levels, index, entries) replaced by a single assignment at the end of
        # commit_vouch, and proof_for / proof_expires_ms_for / composer_for read it without the
        # lock that commit_vouch holds across its control store round trips.
        self._lockfree_readers = self._sealed_lockfree_readers(self.ro)
        self._proof_snapshot: tuple | None = None
        self._composer_pool: list[list[int]] = []
        self._composer_by_pid: dict[str, tuple[int, int]] = {}
        self._composer_max_id: int | None = None
        self._composer_batch_size: int = TIER_COMPOSER_BATCH_SIZE
        self._stopped = False

    def _alloc_composer_base(self, count: int) -> int:
        n = max(1, min(64, int(count)))
        with self._lock:
            for idx, iv in enumerate(self._composer_pool):
                if iv[1] - iv[0] >= n:
                    base = iv[0]
                    iv[0] += n
                    if iv[0] >= iv[1]:
                        self._composer_pool.pop(idx)
                    return base
            block = max(int(self._composer_batch_size), n)
            start, end = self.admission_store.allocate_composer_block(
                block, min_count=n, max_id=self._composer_max_id,
            )
            base = start
            if start + n < end:
                self._composer_pool.append([start + n, end])
                self.admission_store.record_relay_composer_pool(
                    self.relay_peer_id,
                    [(iv[0], iv[1]) for iv in self._composer_pool],
                    relay_lease_id=self.lease_id,
                    now_ms=int(self.clock()),
                )
            return base

    @staticmethod
    def _sealed_lockfree_readers(run_object: Mapping[str, Any]) -> bool:
        return isinstance(run_object, Mapping) and isinstance(run_object.get("relay_tier_policy"), Mapping)

    def _publish_proof_snapshot(self) -> None:
        self._proof_snapshot = (self._last_vouch_bytes, self._last_levels, self._last_index, self._last_entries)

    def composer_for(self, participant_id: str) -> tuple[int, int]:
        if getattr(self, "_lockfree_readers", False):
            return self._composer_by_pid.get(str(participant_id), (0, 0))
        with self._lock:
            return self._composer_by_pid.get(str(participant_id), (0, 0))

    def _grant_fresh_lease(self) -> int:
        ttl_s = max(1, int(self.policy["session_lease_ms"]) // 1000)
        try:
            lid, granted = self.store.lease_grant(ttl_s)
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"relay lease_grant failed: {exc}") from None
        _require(lid > 0 and granted > 0, D.REFUSED_LIMIT, "invalid relay lease grant")
        self.lease_id = int(lid)
        self.lease_ttl_s = int(granted)
        return self.lease_id

    def _ensure_live_lease(self) -> bool:
        """Keep the relay's single lease alive, re-granting automatically if it lapsed.

        Returns ``True`` if a fresh lease was granted (indicating prior lease lapsed or did not exist).
        """
        if self.lease_id > 0:
            try:
                ttl = self.store.lease_keepalive_once(self.lease_id)
                if ttl > 0:
                    return False
            except StoreError:
                # Lease gone / NOT_FOUND on server -> re-grant below.
                pass
            except (StoreUnavailable, AmbiguousCommit) as exc:
                raise DynError(D.RETRY_UNAVAILABLE, f"relay lease keepalive failed: {exc}") from None
            self.lease_id = 0
            self.lease_ttl_s = 0
        self._grant_fresh_lease()
        return True

    def start(self) -> int:
        with self._lock:
            _require(not self._stopped, D.REFUSED_STATE, "relay vouch publisher stopped")
            if self.lease_id > 0:
                # Verify existing lease is still alive; re-grant if lapsed (Finding 5).
                live = False
                try:
                    if hasattr(self.store, "lease_ttl"):
                        live = int(self.store.lease_ttl(self.lease_id)) > 0
                    else:
                        live = int(self.store.lease_keepalive_once(self.lease_id)) > 0
                except StoreError:
                    live = False
                except (StoreUnavailable, AmbiguousCommit) as exc:
                    raise DynError(D.RETRY_UNAVAILABLE, f"relay lease check failed: {exc}") from None
                if not live:
                    self.lease_id = 0
                    self.lease_ttl_s = 0
            if not self.lease_id:
                self._grant_fresh_lease()
            self.revocation_cache.start_watch()
            return self.lease_id

    def stop(self, *, revoke_lease: bool = False) -> None:
        with self._lock:
            self._stopped = True
            self.revocation_cache.stop_watch()
            if self._composer_pool:
                unused = [(iv[0], iv[1] - iv[0]) for iv in self._composer_pool if iv[1] > iv[0]]
                self._composer_pool.clear()
                try:
                    self.admission_store.release_composer_ranges(unused)
                    self.admission_store.record_relay_composer_pool(
                        self.relay_peer_id, [], relay_lease_id=self.lease_id, now_ms=int(self.clock()),
                    )
                except Exception:
                    pass
            if revoke_lease and self.lease_id:
                try:
                    self.store.lease_revoke(self.lease_id)
                except Exception:
                    pass
                self.lease_id = 0

    def handle_heartbeat(
        self,
        heartbeat_bytes: bytes,
        *,
        admission_record: bytes | None = None,
        expected_participant_id: str | None = None,
        expected_incarnation: int | None = None,
        composer_count: int = 1,
    ) -> dict[str, Any]:
        """Accept a relay-bound learner session-open/heartbeat (0 etcd writes on steady-state renewals)."""
        _require(is_enabled(self.ro), D.REFUSED_POLICY, "learner_tier disabled")
        now = int(self.clock())
        hb = verify_session_heartbeat(
            heartbeat_bytes,
            run_object=self.ro,
            now_ms=now,
            expected_relay_peer_id=self.relay_peer_id,
        )
        pid = hb["participant_id"]
        inc = int(hb["incarnation"])
        if expected_participant_id is not None:
            _require(pid == str(expected_participant_id), D.REFUSED_BINDING, "learner_tier heartbeat subject differs from RPC caller")
        if expected_incarnation is not None:
            _require(inc == int(expected_incarnation), D.REFUSED_BINDING, "learner_tier heartbeat incarnation differs from RPC caller")
        nonce = bytes(hb["session_nonce"])
        # Verify admission standing (from supplied bytes or control store).
        if admission_record is not None:
            admit_raw = bytes(admission_record)
            admit = _verify_admit(
                admit_raw,
                run_object=self.ro,
                participant_id=pid,
                incarnation=inc,
                now_ms=now,
            )
            # A record handed in by the learner counts only if it is the COMMITTED one. The validators'
            # signatures alone do not say that: a record that was signed and never committed, or one
            # that has since been replaced, verifies just the same. When it is not the committed one
            # the committed record decides (none committed: refused). A renewal of a session that was
            # opened under this very record needs no read: the session's leaf carries the digest of the
            # record that was checked when it was opened.
            admit_digest = hashlib.sha256(admit_raw).digest()
            held = self.table.get(pid)
            if not (
                held is not None
                and int(held.leaf["incarnation"]) == inc
                and bytes(held.leaf["admission_record_digest"]) == admit_digest
            ):
                row, _rev = self.admission_store._safe_get(self.admission_store.admit_key(pid))
                if row is None or hashlib.sha256(bytes(row.value)).digest() != admit_digest:
                    admit_raw, admit = self.admission_store.read_admission_record(pid, incarnation=inc, now_ms=now)
        else:
            admit_raw, admit = self.admission_store.read_admission_record(pid, incarnation=inc, now_ms=now)
        _require(bytes(admit["node_pubkey"]) == bytes(hb["node_pubkey"]), D.REFUSED_BINDING, "admitted key differs from heartbeat key")
        # Fail-closed check: never admit a revoked or fenced learner into this relay's session set.
        self.admission_store.check_not_revoked_or_fenced(pid, inc)
        _attest_service().relay_on_heartbeat(self, pid, inc, admit, now, nonce)   # sealed attestation only

        # Steady-state renewal on the SAME (pid, inc, relay, nonce) writes ZERO store rows.
        # Opening a new session / new incarnation / relay failover atomically claims/supersedes learner-session/<pid>.
        existing = self.table.get(pid)
        if existing is None and self.table.count() >= self.table.max_learners:
            # Reclaim locally expired sessions first; if still full, refuse BEFORE touching etcd pointers (Item 6).
            evicted = self.table.evict_expired_entries(now)
            if evicted:
                freed_ev: list[tuple[int, int]] = []
                for ex in evicted:
                    epid = str(ex.leaf["participant_id"])
                    self._composer_by_pid.pop(epid, None)
                    self.admission_store.delete_session_pointer_if_match(
                        epid,
                        expected_relay_peer_id=self.relay_peer_id,
                        expected_session_epoch=int(ex.leaf["session_epoch"]),
                        expected_incarnation=int(ex.leaf["incarnation"]),
                        freed_out=freed_ev,
                    )
                if freed_ev:
                    try:
                        self.admission_store.release_composer_ranges(freed_ev)
                    except DynError:
                        pass
            _require(
                self.table.count() < self.table.max_learners,
                D.RELAY_BUSY,
                "relay max_learners_per_relay reached",
            )
        if (
            existing is not None
            and int(existing.leaf["incarnation"]) == inc
            and bytes(existing.leaf["relay_peer_id"]) == self.relay_peer_id
            and bytes(existing.leaf["session_nonce"]) == nonce
            and pid in self._composer_by_pid
        ):
            session_epoch = int(existing.leaf["session_epoch"])
            session_token = bytes(existing.leaf["session_token"])
        else:
            ptr = self.admission_store.claim_session_pointer(
                pid,
                inc,
                self.relay_peer_id,
                nonce,
                now_ms=now,
                max_incarnations_per_identity=self.max_incarnations_per_identity,
                relay_lease_id=self.lease_id,
                forbid_nonce_reuse=True,
                composer_count=max(1, min(64, int(composer_count))),
                allocate_composer=self._alloc_composer_base,
            )
            try:
                OA.enforce_live_session_limits(self.store, self.ro, partition=self.admission_store.partition, participant_id=pid, capacity_class=str(admit["capacity_class"]))
            except DynError:
                # The session row was written with a leased composer range and the open is refused: the
                # range goes back, or every refused open (anyone with an admission record can repeat
                # them) would keep up to 64 ids for good.
                self._return_refused_open(pid, inc, ptr)
                raise
            session_epoch = int(ptr["session_epoch"])
            session_token = bytes(ptr["session_token"])
            cbase = int(ptr.get("composer_base", 0) or 0)
            ccount = int(ptr.get("composer_count", max(1, int(composer_count))) or 1)
            if cbase >= TIER_COMPOSER_BASE_START:
                with self._lock:
                    self._composer_by_pid[pid] = (cbase, ccount)

        lease_ms = int(self.policy["session_lease_ms"])
        leaf = {
            "v": 1,
            "participant_id": pid,
            "incarnation": inc,
            "node_pubkey": bytes(hb["node_pubkey"]),
            "admission_record_digest": hashlib.sha256(admit_raw).digest(),
            "relay_peer_id": self.relay_peer_id,
            "session_nonce": nonce,
            "session_epoch": session_epoch,
            "session_token": session_token,
            "session_seq": int(hb["session_seq"]),
            "session_expires_ms": min(now + lease_ms, int(admit["expires_at_ms"])),
        }
        self.table.upsert(leaf, admit_raw)
        return leaf

    def _return_refused_open(self, pid: str, inc: int, ptr: Mapping[str, Any]) -> None:
        """Undo a session open that was refused after its row was written: remove the row if it is
        still this session's, and return the composer range it was leased. Never raises."""
        cbase = int(ptr.get("composer_base", 0) or 0)
        ccount = int(ptr.get("composer_count", 0) or 0)
        freed: list[tuple[int, int]] = []
        try:
            removed = self.admission_store.delete_session_pointer_if_match(
                pid,
                expected_relay_peer_id=self.relay_peer_id,
                expected_session_epoch=int(ptr["session_epoch"]),
                expected_incarnation=int(inc),
                freed_out=freed,
            )
            if not removed and cbase >= TIER_COMPOSER_BASE_START and ccount >= 1:
                # The limit check removes an over-limit row itself (without the range). Return the range
                # only when no row of this participant stands: a row that does stand may be a later
                # session, and whether it took over this range is not known here.
                if self.admission_store.read_session_pointer(pid) is None:
                    freed.append((cbase, ccount))
            if freed:
                self.admission_store.release_composer_ranges(freed)
        except Exception:  # noqa: BLE001 - the refusal itself is what the caller must see
            pass
        with self._lock:
            self._composer_by_pid.pop(pid, None)

    def _evict_revoked_and_fenced(self, entries: list[_SessionEntry]) -> list[_SessionEntry]:
        if not entries:
            return []
        # Sync revision-bounded watch/range_prefix cache (0 per-session store reads, 0 txn ops).
        self.revocation_cache.ensure_fresh(max_staleness_ms=0)
        kept: list[_SessionEntry] = []
        freed_rev: list[tuple[int, int]] = []
        for e in entries:
            pid = e.leaf["participant_id"]
            inc = int(e.leaf["incarnation"])
            if self.revocation_cache.is_revoked_or_fenced(pid, inc) or _attest_service().relay_evicts(self, e):
                self.table.remove(pid, inc)
                self._composer_by_pid.pop(pid, None)
                self.admission_store.delete_session_pointer_if_match(
                    pid,
                    expected_relay_peer_id=self.relay_peer_id,
                    expected_session_epoch=int(e.leaf["session_epoch"]),
                    expected_incarnation=inc,
                    freed_out=freed_rev,
                )
            elif self.revocation_cache.is_session_superseded(e.leaf):
                self.table.remove(pid, inc)
                self._composer_by_pid.pop(pid, None)
            else:
                kept.append(e)
        if freed_rev:
            try:
                self.admission_store.release_composer_ranges(freed_rev)
            except DynError:
                pass
        return kept

    def depart_learner(self, participant_id: str, incarnation: int, *, reason: str = "clean_leave") -> None:
        """Explicitly remove a learner session and mark it departed for range reclaim."""
        with self._lock:
            now = int(self.clock())
            existing = self.table.get(participant_id)
            ep = (
                int(existing.leaf["session_epoch"])
                if (existing is not None and int(existing.leaf["incarnation"]) == int(incarnation))
                else 0
            )
            enonce = (
                bytes(existing.leaf["session_nonce"])
                if (existing is not None and int(existing.leaf["incarnation"]) == int(incarnation))
                else b""
            )
            self.table.remove(participant_id, int(incarnation))
            self._composer_by_pid.pop(str(participant_id), None)
            self.admission_store.mark_departed(
                participant_id,
                int(incarnation),
                reason=reason,
                now_ms=now,
                session_epoch=ep,
                relay_peer_id=self.relay_peer_id,
                session_nonce=enonce,
            )
            if ep > 0:
                self.admission_store.delete_session_pointer_if_match(
                    participant_id,
                    expected_relay_peer_id=self.relay_peer_id,
                    expected_session_epoch=ep,
                    expected_incarnation=int(incarnation),
                )

    def commit_vouch(self, *, local_only_uncommitted: bool = False) -> dict[str, Any]:
        """Compute Merkle root, sign constant-size vouch, and commit ONE etcd row under this relay's lease.

        Automatically re-grants the relay lease if it lapsed (Finding 5) and piggybacks
        expired-session departure markers into the same single transaction (0 extra txns).
        Checks fleet-wide session pointer supersession BEFORE emitting any departure marker
        so a relay recovering from a stall never marks a live failed-over learner departed (N6).
        ``local_only_uncommitted=True`` is ONLY for simulating a partitioned relay in tests.
        """
        with self._lock:
            _require(not self._stopped, D.REFUSED_STATE, "relay vouch publisher stopped")
            now = int(self.clock())
            lease_lapsed = False
            if not local_only_uncommitted:
                lease_lapsed = self._ensure_live_lease()
                epoch_info = self.admission_store.read_revocation_epoch()
                rev_epoch = int(epoch_info["epoch"])
                # Refresh fleet-wide revocation + session pointers BEFORE classifying expired entries (N6).
                self.revocation_cache.ensure_fresh(max_staleness_ms=0)
            else:
                _require(self.lease_id > 0, D.REFUSED_STATE, "relay lease not started")
                rev_epoch = int(self._last_vouch_body["revocation_epoch"]) if self._last_vouch_body else 0

            expired_entries = self.table.evict_expired_entries(now)
            # Only mark expired sessions departed when the fleet-wide pointer still names THIS relay & epoch (N6).
            departed_entries: list[_SessionEntry] = []
            if not local_only_uncommitted and expired_entries:
                for ex in expired_entries:
                    if not self.revocation_cache.is_session_superseded(ex.leaf):
                        departed_entries.append(ex)
            entries = self.table.snapshot_entries()
            if not local_only_uncommitted:
                entries = self._evict_revoked_and_fenced(entries)

            leaves = [e.leaf for e in entries]
            root, levels, idx_map = build_merkle_tree(leaves)
            if lease_lapsed or self._last_vouch_body is None:
                prev_seq = 0
                prev_root = EMPTY_MERKLE_ROOT
                prev_exp = 0
                self._committed_vouch_window = []
            else:
                prev_seq = int(self._last_vouch_body["vouch_seq"])
                prev_root = bytes(self._last_vouch_body["session_set_root"])
                prev_exp = int(self._last_vouch_body["expires_unix_ms"])

            lease_ms = int(self.policy["session_lease_ms"])
            next_seq = self.vouch_seq + 1
            next_exp = now + lease_ms
            vouch_bytes = build_relay_vouch(
                self.ro,
                relay_seed=self.relay_seed,
                vouch_seq=next_seq,
                session_set_root=root,
                session_count=len(entries),
                revocation_epoch=rev_epoch,
                issued_unix_ms=now,
                expires_unix_ms=next_exp,
                relay_lease_id=self.lease_id,
                prev_vouch_seq=prev_seq,
                prev_session_set_root=prev_root,
                prev_expires_unix_ms=prev_exp,
            )

            if not local_only_uncommitted:
                def _dep_put(ex: _SessionEntry) -> Put:
                    dep_pid = str(ex.leaf["participant_id"])
                    dep_inc = int(ex.leaf["incarnation"])
                    dep_raw = cbor.encode(
                        {
                            "v": 1,
                            "participant_id": dep_pid,
                            "incarnation": dep_inc,
                            "session_epoch": int(ex.leaf["session_epoch"]),
                            "session_nonce": bytes(ex.leaf["session_nonce"]),
                            "relay_peer_id": self.relay_peer_id,
                            "reason": "session_expired",
                            "departed_unix_ms": now,
                        }
                    )
                    return Put(self.admission_store.departed_key(dep_pid, dep_inc), dep_raw)

                next_window = (self._committed_vouch_window + [[int(next_seq), bytes(root), int(next_exp)]])[-64:]
                hist_raw = cbor.encode(
                    {
                        "v": 1,
                        "binding": _binding_of(self.ro),
                        "relay_peer_id": self.relay_peer_id,
                        "relay_lease_id": str(self.lease_id),
                        "entries": next_window,
                    }
                )
                hist_put = Put(
                    self.admission_store.vouch_hist_key(self.relay_peer_id),
                    hist_raw,
                    lease=self.lease_id,
                )
                dep_puts: list[Put] = [hist_put] + [_dep_put(ex) for ex in departed_entries[:59]]
                self.admission_store.put_vouch(
                    self.relay_peer_id, vouch_bytes, lease_id=self.lease_id, extra_puts=dep_puts
                )
                self._committed_vouch_window = next_window
                # Flush any overflow > 59 expired in chunks of 60
                for offset in range(59, len(departed_entries), 60):
                    chunk_puts = [_dep_put(ex) for ex in departed_entries[offset : offset + 60]]
                    self.admission_store._txn_write([], chunk_puts)
                # CAS-delete departed session pointer rows and batch-reclaim their composer ranges (Items 3 & 8).
                freed_dep: list[tuple[int, int]] = []

                def _delete_pointer(ex) -> None:
                    self.admission_store.delete_session_pointer_if_match(
                        str(ex.leaf["participant_id"]),
                        expected_relay_peer_id=self.relay_peer_id,
                        expected_session_epoch=int(ex.leaf["session_epoch"]),
                        expected_incarnation=int(ex.leaf["incarnation"]),
                        freed_out=freed_dep,
                    )

                for ex in departed_entries:
                    self._composer_by_pid.pop(str(ex.leaf["participant_id"]), None)
                from . import wide_area as _wide_area
                _fan = int(_wide_area.value(self.ro, "relay_store_fanout") or 0)
                if _fan > 1 and len(departed_entries) > 1:
                    # Sealed relay_tier_policy.wide_area.relay_store_fanout: each departed session's pointer is
                    # its own key with its own compare-and-delete (a read and a transaction): side by side
                    # instead of one after the other, all done before this commit returns as before. A relay
                    # 230 ms from the control store spent 0.46 s per departed session here, with the next
                    # vouch waiting behind it.
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=_fan, thread_name_prefix="vouch-departed") as _pool:
                        for _done in [_pool.submit(_delete_pointer, ex) for ex in departed_entries]:
                            _done.result()
                else:
                    for ex in departed_entries:
                        _delete_pointer(ex)
                if freed_dep:
                    try:
                        self.admission_store.release_composer_ranges(freed_dep)
                    except DynError:
                        pass

            self.vouch_seq = next_seq
            self._last_vouch_bytes = vouch_bytes
            self._last_vouch_body = verify_relay_vouch(
                vouch_bytes,
                run_object=self.ro,
                active_relays={self.relay_peer_id: self.relay_pubkey},
                now_ms=now,
            )
            self._last_levels = levels
            self._last_index = idx_map
            self._last_entries = {(e.leaf["participant_id"], int(e.leaf["incarnation"])): e for e in entries}
            self._publish_proof_snapshot()
            return dict(self._last_vouch_body)

    def proof_for(
        self,
        participant_id: str,
        incarnation: int,
        *,
        include_admission_record: bool = True,
        expected_session_nonce: bytes | None = None,
        expected_session_epoch: int | None = None,
        min_session_expires_ms: int = 0,
    ) -> bytes | None:
        if getattr(self, "_lockfree_readers", False):
            snap = self._proof_snapshot
            if snap is None or snap[0] is None:
                return None
            vouch_bytes, levels, index, entries = snap
            key = (str(participant_id), int(incarnation))
            idx = index.get(key)
            if idx is None:
                return None
            entry = entries[key]
            if expected_session_nonce is not None and bytes(entry.leaf["session_nonce"]) != bytes(expected_session_nonce):
                return None
            if expected_session_epoch is not None and int(entry.leaf["session_epoch"]) != int(expected_session_epoch):
                return None
            if min_session_expires_ms > 0 and int(entry.leaf["session_expires_ms"]) < int(min_session_expires_ms):
                return None
            return encode_session_proof(
                vouch_bytes=vouch_bytes,
                leaf=entry.leaf,
                merkle_path=merkle_proof_for_index(levels, idx),
                admission_record_bytes=entry.admission_record_bytes if include_admission_record else None,
            )
        with self._lock:
            if self._last_vouch_bytes is None:
                return None
            key = (str(participant_id), int(incarnation))
            idx = self._last_index.get(key)
            if idx is None:
                return None
            entry = self._last_entries[key]
            if expected_session_nonce is not None and bytes(entry.leaf["session_nonce"]) != bytes(expected_session_nonce):
                return None
            if expected_session_epoch is not None and int(entry.leaf["session_epoch"]) != int(expected_session_epoch):
                return None
            if min_session_expires_ms > 0 and int(entry.leaf["session_expires_ms"]) < int(min_session_expires_ms):
                return None
            path = merkle_proof_for_index(self._last_levels, idx)
            return encode_session_proof(
                vouch_bytes=self._last_vouch_bytes,
                leaf=entry.leaf,
                merkle_path=path,
                admission_record_bytes=entry.admission_record_bytes if include_admission_record else None,
            )

    def proof_expires_ms_for(self, participant_id: str, incarnation: int) -> int:
        if getattr(self, "_lockfree_readers", False):
            snap = self._proof_snapshot
            entry = None if snap is None else snap[3].get((str(participant_id), int(incarnation)))
            return 0 if entry is None else int(entry.leaf["session_expires_ms"])
        with self._lock:
            entry = self._last_entries.get((str(participant_id), int(incarnation)))
            return 0 if entry is None else int(entry.leaf["session_expires_ms"])


# ---------------------------------------------------------------------------
# Fail-closed verifier shared by DataAuthority, TrunkAuth, and ExpertEvidence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedLearnerSession:
    participant_id: str
    incarnation: int
    node_pubkey: bytes
    relay_peer_id: bytes
    vouch_seq: int
    session_expires_ms: int
    capacity_class: str
    admitted_at_ms: int = 0
    session_epoch: int = 0
    session_token: bytes = b""


class VerifierWatchCache:
    """Watch-fed, bounded-memory, bounded-staleness cache for ``LearnerAuthVerifier``.

    Replaces per-request etcd reads on grants, trunk, and expert verification hot paths
    with four background prefix watches:
      * ``learner-vouch/``   (O(R) committed relay vouches + lease IDs)
      * ``open-revoke/``     (validator-signed revocations, fail-closed on corrupt row)
      * ``learner-fence/``   (explicit incarnation fences)
      * ``learner-session/`` (bounded LRU of active session pointers)
    Plus a bounded LRU of verified admission records keyed by SHA-256 digest (re-checking
    incarnation range and expiry timestamps on every hit).

    Staleness guarantee:
      * ``max_staleness_ms`` is strictly less than ``session_lease_ms`` (default
        ``min(2000, max(500, session_lease_ms // 4))``).
      * While all watch streams are healthy and age <= ``max_staleness_ms``, ``verify()``
        performs ZERO store reads.
      * When a watch stream drops or age > ``max_staleness_ms``, the cache performs an
        incremental ``sync_delta()``; if the control store is unreachable, verification
        fails closed with ``D.RETRY_UNAVAILABLE``.
    """

    def __init__(
        self,
        admission_store: LearnerAdmissionStore,
        *,
        max_staleness_ms: int,
        max_cached_admissions: int = 8_192,
        max_cached_sessions: int = 16_384,
        max_cached_vouches: int = 256,
        page_size: int = 500,
    ):
        self.admission_store = admission_store
        self.store = admission_store.store
        self.ro = admission_store.ro
        self.max_staleness_ms = int(max_staleness_ms)
        self.max_cached_admissions = max(1, int(max_cached_admissions))
        self.max_cached_sessions = max(1, int(max_cached_sessions))
        self.max_cached_vouches = max(1, int(max_cached_vouches))
        self.page_size = int(page_size)

        self._lock = threading.RLock()
        self._sync_lock = threading.Lock()
        self._vouches: OrderedDict[bytes, tuple[bytes, int, int]] = OrderedDict()  # relay_peer_id -> (raw, lease, vouch_seq)
        self._revoked: dict[str, int] = {}
        self._fenced: set[tuple[str, int]] = set()
        self._departed: dict[tuple[str, int], dict[str, Any]] = {}
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._sessions_evicted: bool = False
        self._admit_by_digest: OrderedDict[bytes, dict[str, Any]] = OrderedDict()
        self._admit_by_pid: OrderedDict[str, tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._key_mod_rev: dict[str, int] = {}

        self._revision: int = 0
        self._last_healthy_mono: float = 0.0
        self._stream_names: tuple[str, ...] = ("vouch", "revoke", "fence", "session", "departed")
        self._stream_fresh_mono: dict[str, float] = {}
        self._started: bool = False
        self._stream_healthy: dict[str, bool] = {}
        self._stop = threading.Event()
        self._watches: list[Any] = []
        self._threads: list[threading.Thread] = []

        # Observability counters.
        self._cache_hits: int = 0
        self._admit_cache_hits: int = 0
        self._delta_syncs: int = 0
        self._snapshot_syncs: int = 0
        self._watch_events: int = 0

    def _accept_key_rev(self, key: str, mod_revision: int) -> bool:
        """Prevent out-of-order delta vs watch events from overwriting a newer mod_revision (N7)."""
        rev = int(mod_revision)
        if rev <= 0:
            return True
        prev = self._key_mod_rev.get(key, 0)
        if rev < prev:
            return False
        self._key_mod_rev[key] = rev
        return True

    def _apply_vouch_row(self, key: str, value: bytes | None, lease: int, *, mod_revision: int = 0) -> None:
        prefix = self.admission_store.vouch_prefix()
        if not key.startswith(prefix):
            return
        if not self._accept_key_rev(key, mod_revision):
            return
        hex_peer = key[len(prefix):]
        try:
            peer_id = bytes.fromhex(hex_peer)
        except ValueError:
            return
        if value is None or int(lease) <= 0:
            self._vouches.pop(peer_id, None)
            if hasattr(self, "_vouch_history"):
                self._vouch_history.pop(peer_id, None)
            return
        vouch_seq = 0
        body = None
        try:
            env = cbor.decode(value, max_size=8192)
            if type(env) is dict and isinstance(env.get("payload"), bytes):
                body = cbor.decode(env["payload"], max_size=8192)
                if type(body) is dict and type(body.get("vouch_seq")) is int:
                    vouch_seq = int(body["vouch_seq"])
        except Exception:
            vouch_seq = 0
            body = None
        if not hasattr(self, "_vouch_history"):
            self._vouch_history: dict[bytes, OrderedDict[int, tuple[bytes, int, str]]] = {}
        if type(body) is dict and vouch_seq > 0:
            lease_s = str(body.get("relay_lease_id", ""))
            hist = self._vouch_history.get(peer_id)
            if hist is None or (hist and next(iter(hist.values()))[2] != lease_s):
                hist = OrderedDict()
                self._vouch_history[peer_id] = hist
            root = body.get("session_set_root")
            exp = body.get("expires_unix_ms")
            if isinstance(root, bytes) and type(exp) is int:
                hist[vouch_seq] = (root, exp, lease_s)
                hist.move_to_end(vouch_seq)
            prev_seq = body.get("prev_vouch_seq")
            prev_root = body.get("prev_session_set_root")
            prev_exp = body.get("prev_expires_unix_ms")
            if type(prev_seq) is int and prev_seq > 0 and isinstance(prev_root, bytes) and type(prev_exp) is int:
                hist.setdefault(prev_seq, (prev_root, prev_exp, lease_s))
            while len(hist) > 64:
                hist.popitem(last=False)
        self._vouches[peer_id] = (bytes(value), int(lease), vouch_seq)
        self._vouches.move_to_end(peer_id)
        while len(self._vouches) > self.max_cached_vouches:
            self._vouches.popitem(last=False)

    def _apply_revoke_row(self, key: str, value: bytes | None, _lease: int = 0, *, mod_revision: int = 0) -> None:
        prefix = self.admission_store.revoke_prefix()
        if not key.startswith(prefix):
            return
        if not self._accept_key_rev(key, mod_revision):
            return
        pid = key[len(prefix):]
        if not ids.is_hex64(pid):
            return
        if value is None:
            self._revoked.pop(pid, None)
            return
        try:
            rev = _verify_revoke(value, run_object=self.ro, participant_id=pid)
            self._revoked[pid] = int(rev["min_incarnation"])
        except DynError:
            self._revoked[pid] = 1  # fail closed on corrupt revocation row

    def _apply_fence_row(self, key: str, value: bytes | None, _lease: int = 0, *, mod_revision: int = 0) -> None:
        prefix = self.admission_store.fence_prefix()
        if not key.startswith(prefix):
            return
        if not self._accept_key_rev(key, mod_revision):
            return
        rest = key[len(prefix):].split("/")
        if len(rest) != 2 or not ids.is_hex64(rest[0]) or not rest[1].isdigit():
            return
        target = (rest[0], int(rest[1]))
        if value is None:
            self._fenced.discard(target)
        else:
            self._fenced.add(target)

    def _apply_departed_row(self, key: str, value: bytes | None, _lease: int = 0, *, mod_revision: int = 0) -> None:
        prefix = self.admission_store.departed_prefix()
        if not key.startswith(prefix):
            return
        if not self._accept_key_rev(key, mod_revision):
            return
        rest = key[len(prefix):].split("/")
        if len(rest) != 2 or not ids.is_hex64(rest[0]) or not rest[1].isdigit():
            return
        target = (rest[0], int(rest[1]))
        if value is None:
            self._departed.pop(target, None)
            return
        try:
            doc = _decode_cbor(value, max_size=4096, status=D.REFUSED_STATE)
            self._departed[target] = doc if isinstance(doc, dict) else {"v": 1, "participant_id": rest[0], "incarnation": int(rest[1])}
        except DynError:
            self._departed[target] = {"v": 1, "participant_id": rest[0], "incarnation": int(rest[1])}

    def _put_session_lru(self, pid: str, ptr: dict[str, Any]) -> None:
        self._sessions[pid] = ptr
        self._sessions.move_to_end(pid)
        while len(self._sessions) > self.max_cached_sessions:
            self._sessions.popitem(last=False)
            self._sessions_evicted = True

    def _apply_session_row(self, key: str, value: bytes | None, _lease: int = 0, *, mod_revision: int = 0) -> None:
        prefix = self.admission_store.session_prefix()
        if not key.startswith(prefix):
            return
        if not self._accept_key_rev(key, mod_revision):
            return
        pid = key[len(prefix):]
        if not ids.is_hex64(pid):
            return
        if value is None:
            self._sessions.pop(pid, None)
            return
        try:
            ptr = self.admission_store._decode_session_pointer(value, participant_id=pid)
        except DynError:
            self._sessions.pop(pid, None)
            return
        self._put_session_lru(pid, ptr)

    def sync_snapshot(self) -> int:
        vouch_prefix = self.admission_store.vouch_prefix()
        rev_prefix = self.admission_store.revoke_prefix()
        fence_prefix = self.admission_store.fence_prefix()
        sess_prefix = self.admission_store.session_prefix()
        dep_prefix = self.admission_store.departed_prefix()
        try:
            vouch_rows, snap_rev = self.store.range_prefix(vouch_prefix, page=self.page_size)
            rev_rows, _ = self.store.range_prefix(rev_prefix, revision=snap_rev, page=self.page_size)
            fence_rows, _ = self.store.range_prefix(fence_prefix, revision=snap_rev, page=self.page_size)
            sess_rows, _ = self.store.range_prefix(sess_prefix, revision=snap_rev, page=self.page_size)
            dep_rows, _ = self.store.range_prefix(dep_prefix, revision=snap_rev, page=self.page_size)
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"verifier cache snapshot failed: {exc}") from None
        with self._lock:
            self._vouches.clear()
            self._revoked.clear()
            self._fenced.clear()
            self._departed.clear()
            self._sessions.clear()
            self._key_mod_rev.clear()
            self._sessions_evicted = False
            for r in vouch_rows:
                self._apply_vouch_row(r.key, r.value, int(getattr(r, "lease", 0)), mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in rev_rows:
                self._apply_revoke_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in fence_rows:
                self._apply_fence_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in sess_rows:
                self._apply_session_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in dep_rows:
                self._apply_departed_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            self._revision = int(snap_rev)
            now_mono = time.monotonic()
            self._last_healthy_mono = now_mono
            for name in self._stream_names:
                self._stream_fresh_mono[name] = now_mono
            self._snapshot_syncs += 1
            return self._revision

    def sync_delta(self) -> int:
        with self._lock:
            cur_rev = self._revision
        if cur_rev <= 0:
            return self.sync_snapshot()
        vouch_prefix = self.admission_store.vouch_prefix()
        rev_prefix = self.admission_store.revoke_prefix()
        fence_prefix = self.admission_store.fence_prefix()
        sess_prefix = self.admission_store.session_prefix()
        dep_prefix = self.admission_store.departed_prefix()
        try:
            vouch_rows, new_rev = self.store.range_prefix(
                vouch_prefix, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            rev_rows, _ = self.store.range_prefix(
                rev_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            fence_rows, _ = self.store.range_prefix(
                fence_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            sess_rows, _ = self.store.range_prefix(
                sess_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
            dep_rows, _ = self.store.range_prefix(
                dep_prefix, revision=new_rev, page=self.page_size, min_mod_revision=cur_rev + 1
            )
        except Compacted:
            return self.sync_snapshot()
        except (StoreUnavailable, StoreError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"verifier cache delta sync failed: {exc}") from None
        with self._lock:
            for r in vouch_rows:
                self._apply_vouch_row(r.key, r.value, int(getattr(r, "lease", 0)), mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in rev_rows:
                self._apply_revoke_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in fence_rows:
                self._apply_fence_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in sess_rows:
                self._apply_session_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            for r in dep_rows:
                self._apply_departed_row(r.key, r.value, mod_revision=int(getattr(r, "mod_revision", 0)))
            if new_rev > self._revision:
                self._revision = int(new_rev)
            now_mono = time.monotonic()
            self._last_healthy_mono = now_mono
            for name in self._stream_names:
                self._stream_fresh_mono[name] = now_mono
            self._delta_syncs += 1
            return self._revision

    def _all_watches_healthy(self) -> bool:
        return bool(self._stream_healthy) and all(self._stream_healthy.values())

    def start(self) -> None:
        snap_rev = self.sync_snapshot()
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop.clear()
            if not hasattr(self.store, "watch"):
                return
            for name in self._stream_names:
                self._stream_healthy[name] = True
            # ONE unified linearizable etcd watch on the members/0/ partition prefix covers
            # all five sub-prefixes (vouch, revoke, fence, session, departed) in strict
            # global revision order: every vouch/session event proves revoke/fence/departed
            # are caught up through batch.revision with ZERO steady-state sync_delta scans.
            t = threading.Thread(
                target=self._members_watch_loop,
                args=(snap_rev + 1,),
                daemon=True,
                name="vcache-members",
            )
            self._threads.append(t)
            t.start()
            # Lightweight background freshness heartbeat keeps idle partitions fresh via a
            # 1-RTT store.revision() check when no members/0/ events arrive.
            ft = threading.Thread(
                target=self._freshness_loop,
                daemon=True,
                name="vcache-freshness",
            )
            self._threads.append(ft)
            ft.start()

    def _apply_members_event_locked(self, key: str, value: bytes | None, lease: int, *, mod_revision: int = 0) -> None:
        v_pfx = self.admission_store.vouch_prefix()
        if key.startswith(v_pfx):
            self._apply_vouch_row(key, value, lease, mod_revision=mod_revision)
            return
        r_pfx = self.admission_store.revoke_prefix()
        if key.startswith(r_pfx):
            self._apply_revoke_row(key, value, mod_revision=mod_revision)
            return
        f_pfx = self.admission_store.fence_prefix()
        if key.startswith(f_pfx):
            self._apply_fence_row(key, value, mod_revision=mod_revision)
            return
        s_pfx = self.admission_store.session_prefix()
        if key.startswith(s_pfx):
            self._apply_session_row(key, value, mod_revision=mod_revision)
            return
        d_pfx = self.admission_store.departed_prefix()
        if key.startswith(d_pfx):
            self._apply_departed_row(key, value, mod_revision=mod_revision)

    # A watch that ended is opened again from the revision after the last one it gave. Further back than
    # this many store revisions the cache reads everything again instead (the store would have to walk them).
    RESUME_MAX_REVISIONS = 5_000

    def _members_watch_loop(self, start_rev: int) -> None:
        prefix = self.admission_store.partition.prefix
        cur_start = int(start_rev)
        need_resync = False
        while not self._stop.is_set():
            w = None
            try:
                if need_resync:
                    # The rows written since the cache's revision. This read cannot show a DELETED row (a
                    # session a relay closed, a fence taken away), so the stream is NOT opened after it: it
                    # is opened from the revision after the last one a stream gave (``cur_start``), and
                    # every change since, deletions too, arrives once more in the store's order (a row this
                    # read already brought is kept by its own revision). Only when that is too far back to
                    # be given again cheaply is everything read again instead.
                    synced = self.sync_delta()
                    if synced + 1 - cur_start > self.RESUME_MAX_REVISIONS:
                        _log.info("learner verifier cache: the watch would resume %d revisions back; "
                                  "everything is read again", synced + 1 - cur_start)
                        cur_start = self.sync_snapshot() + 1
                    need_resync = False
                w = self.store.watch(prefix, cur_start)
                with self._lock:
                    self._watches.append(w)
                    now_mono = time.monotonic()
                    for name in self._stream_names:
                        self._stream_healthy[name] = True
                        self._stream_fresh_mono[name] = now_mono
                    self._last_healthy_mono = now_mono
                for batch in w:
                    if self._stop.is_set():
                        break
                    with self._lock:
                        for ev in batch.events:
                            val = None if ev.type == "DELETE" else ev.row.value
                            lease = 0 if ev.type == "DELETE" else int(getattr(ev.row, "lease", 0))
                            mod_rev = int(getattr(ev.row, "mod_revision", 0) or getattr(batch, "revision", 0))
                            self._apply_members_event_locked(ev.row.key, val, lease, mod_revision=mod_rev)
                            self._watch_events += 1
                        if batch.revision > self._revision:
                            self._revision = int(batch.revision)
                        now_mono = time.monotonic()
                        for name in self._stream_names:
                            self._stream_fresh_mono[name] = now_mono
                        self._last_healthy_mono = now_mono
                    cur_start = int(batch.revision) + 1
                if not self._stop.is_set():
                    with self._lock:
                        for name in self._stream_names:
                            self._stream_healthy[name] = False
                    need_resync = True
                    time.sleep(0.2)
            except Compacted as exc:
                with self._lock:
                    for name in self._stream_names:
                        self._stream_healthy[name] = False
                if not self._stop.is_set():
                    _log.warning("learner verifier cache: the revision to resume the watch from (%d) is "
                                 "compacted (%s); everything is read again", cur_start, exc)
                    try:
                        cur_start = self.sync_snapshot() + 1
                        need_resync = False
                    except Exception:
                        need_resync = True
                        time.sleep(0.25)
            except Exception:
                with self._lock:
                    for name in self._stream_names:
                        self._stream_healthy[name] = False
                need_resync = True
                if not self._stop.is_set():
                    time.sleep(0.25)
            finally:
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass
                    with self._lock:
                        if w in self._watches:
                            self._watches.remove(w)

    def _refresh_via_revision_or_delta(self) -> None:
        """Advance stream freshness timestamps using store.revision() when unchanged, else sync_delta()."""
        with self._sync_lock:
            now_mono = time.monotonic()
            with self._lock:
                if self._all_streams_fresh_locked(now_mono):
                    return
                watches_ok = self._all_watches_healthy()
                cur_rev = self._revision
            if watches_ok and cur_rev > 0 and hasattr(self.store, "revision"):
                try:
                    live_rev = int(self.store.revision())
                except Exception:
                    live_rev = -1
                if live_rev >= 0 and live_rev <= cur_rev:
                    now2 = time.monotonic()
                    with self._lock:
                        if self._all_watches_healthy():
                            self._last_healthy_mono = now2
                            for sname in self._stream_names:
                                self._stream_fresh_mono[sname] = now2
                            return
            self.sync_delta()

    def _freshness_loop(self) -> None:
        interval_s = max(0.03, min(1.0, (self.max_staleness_ms / 1000.0) * 0.4))
        while not self._stop.wait(interval_s):
            try:
                now_mono = time.monotonic()
                with self._lock:
                    if not self._started:
                        return
                    watches_ok = self._all_watches_healthy()
                    cur_rev = self._revision
                    oldest = min(
                        (self._stream_fresh_mono.get(s, 0.0) for s in self._stream_names),
                        default=0.0,
                    )
                if watches_ok and cur_rev > 0 and (now_mono - oldest) * 1000.0 < self.max_staleness_ms * 0.4:
                    continue
                self._refresh_via_revision_or_delta()
            except Exception:
                # Fail-closed: leave timestamps unbumped so ensure_fresh() syncs/refuses on next call.
                pass

    def _watch_loop(
        self,
        name: str,
        prefix: str,
        apply_fn: Callable[[str, bytes | None, int], None],
        start_rev: int,
    ) -> None:
        cur_start = int(start_rev)
        need_resync = False
        while not self._stop.is_set():
            w = None
            try:
                if need_resync:
                    cur_start = self.sync_delta() + 1
                    need_resync = False
                w = self.store.watch(prefix, cur_start)
                with self._lock:
                    self._watches.append(w)
                    self._stream_healthy[name] = True
                    now_mono = time.monotonic()
                    self._stream_fresh_mono[name] = now_mono
                    self._last_healthy_mono = now_mono
                for batch in w:
                    if self._stop.is_set():
                        break
                    with self._lock:
                        for ev in batch.events:
                            val = None if ev.type == "DELETE" else ev.row.value
                            lease = 0 if ev.type == "DELETE" else int(getattr(ev.row, "lease", 0))
                            mod_rev = int(getattr(ev.row, "mod_revision", 0) or getattr(batch, "revision", 0))
                            apply_fn(ev.row.key, val, lease, mod_revision=mod_rev)
                            self._watch_events += 1
                        if batch.revision > self._revision:
                            self._revision = int(batch.revision)
                        now_mono = time.monotonic()
                        self._stream_fresh_mono[name] = now_mono
                        self._last_healthy_mono = now_mono
                    cur_start = int(batch.revision) + 1
                if not self._stop.is_set():
                    with self._lock:
                        self._stream_healthy[name] = False
                    need_resync = True
                    time.sleep(0.2)
            except Compacted:
                with self._lock:
                    self._stream_healthy[name] = False
                if not self._stop.is_set():
                    try:
                        cur_start = self.sync_snapshot() + 1
                        need_resync = False
                    except Exception:
                        need_resync = True
                        time.sleep(0.25)
            except Exception:
                with self._lock:
                    self._stream_healthy[name] = False
                need_resync = True
                if not self._stop.is_set():
                    time.sleep(0.25)
            finally:
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass
                    with self._lock:
                        if w in self._watches:
                            self._watches.remove(w)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            watches = list(self._watches)
            threads = list(self._threads)
            self._watches.clear()
            self._threads.clear()
            self._stream_healthy.clear()
            self._started = False
        for w in watches:
            try:
                w.close()
            except Exception:
                pass
        for t in threads:
            t.join(timeout=2.0)

    def _all_streams_fresh_locked(self, now_mono: float) -> bool:
        if not self._all_watches_healthy() or self._revision <= 0:
            return False
        return all(
            (now_mono - self._stream_fresh_mono.get(s, 0.0)) * 1000.0 <= self.max_staleness_ms
            for s in self._stream_names
        )

    def ensure_fresh(self) -> None:
        """Trust cache ONLY when ALL four streams are healthy AND individually within max_staleness_ms (N7).

        With one silently stalled stream while other streams remain busy, staleness is strictly
        bounded by ``max_staleness_ms`` plus one single-flight ``sync_delta()``.
        """
        with self._lock:
            if self._all_streams_fresh_locked(time.monotonic()):
                self._cache_hits += 1
                return
        # Single-flight catch-up: verify revision first (0 prefix scans if unchanged), else sync_delta.
        self._refresh_via_revision_or_delta()

    def get_vouch(self, relay_peer_id: bytes) -> tuple[bytes, int, int] | None:
        with self._lock:
            entry = self._vouches.get(bytes(relay_peer_id))
            if entry is not None:
                self._vouches.move_to_end(bytes(relay_peer_id))
            return entry

    def is_revoked(self, participant_id: str, incarnation: int) -> bool:
        with self._lock:
            min_inc = self._revoked.get(participant_id)
            return min_inc is not None and int(incarnation) >= min_inc

    def is_fenced(self, participant_id: str, incarnation: int) -> bool:
        with self._lock:
            return (participant_id, int(incarnation)) in self._fenced

    def get_departed(self, participant_id: str, incarnation: int) -> dict[str, Any] | None:
        with self._lock:
            doc = self._departed.get((participant_id, int(incarnation)))
            return None if doc is None else dict(doc)

    def get_session_pointer(self, participant_id: str) -> dict[str, Any] | None:
        with self._lock:
            ptr = self._sessions.get(participant_id)
            if ptr is not None:
                self._sessions.move_to_end(participant_id)
                return dict(ptr)
            evicted = self._sessions_evicted
        if evicted:
            ptr = self.admission_store.read_session_pointer(participant_id)
            if ptr is not None:
                with self._lock:
                    self._put_session_lru(participant_id, ptr)
            return ptr
        return None

    def verify_admission_cached(
        self,
        admit_raw: bytes,
        *,
        participant_id: str,
        incarnation: int,
        now_ms: int,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(admit_raw).digest()
        with self._lock:
            cached = self._admit_by_digest.get(digest)
            if cached is not None:
                self._admit_by_digest.move_to_end(digest)
                self._admit_cache_hits += 1
        if cached is not None:
            # Always re-check subject, incarnation bounds, and clock bounds even on cache hit.
            _require(cached["participant_id"] == participant_id, D.REFUSED_BINDING, "admission subject mismatch")
            _require(
                int(cached["incarnation_min"]) <= int(incarnation) <= int(cached["incarnation_max"]),
                D.REFUSED_AUTH,
                "incarnation outside admitted bounds",
            )
            max_skew = int((self.ro.get("timing") or {}).get("max_skew", 5_000))
            _require(
                int(cached["admitted_at_ms"]) <= int(now_ms) + max_skew,
                D.REFUSED_AUTH,
                "admission record not yet valid",
            )
            _require(int(now_ms) < int(cached["expires_at_ms"]), D.REFUSED_AUTH, "admission record expired")
            return dict(cached)
        payload = _verify_admit(
            admit_raw,
            run_object=self.ro,
            participant_id=participant_id,
            incarnation=int(incarnation),
            now_ms=int(now_ms),
        )
        with self._lock:
            self._admit_by_digest[digest] = dict(payload)
            self._admit_by_digest.move_to_end(digest)
            while len(self._admit_by_digest) > self.max_cached_admissions:
                self._admit_by_digest.popitem(last=False)
        return payload

    def read_admission_cached(
        self,
        participant_id: str,
        *,
        incarnation: int,
        now_ms: int,
    ) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            cached = self._admit_by_pid.get(participant_id)
            if cached is not None:
                self._admit_by_pid.move_to_end(participant_id)
        if cached is not None:
            raw, _ = cached
            payload = self.verify_admission_cached(
                raw, participant_id=participant_id, incarnation=incarnation, now_ms=now_ms
            )
            return raw, payload
        raw, payload = self.admission_store.read_admission_record(
            participant_id, incarnation=int(incarnation), now_ms=int(now_ms)
        )
        with self._lock:
            self._admit_by_pid[participant_id] = (raw, dict(payload))
            self._admit_by_pid.move_to_end(participant_id)
            while len(self._admit_by_pid) > self.max_cached_admissions:
                self._admit_by_pid.popitem(last=False)
            self._admit_by_digest[hashlib.sha256(raw).digest()] = dict(payload)
            while len(self._admit_by_digest) > self.max_cached_admissions:
                self._admit_by_digest.popitem(last=False)
        return raw, payload

    def stats(self) -> dict[str, Any]:
        with self._lock:
            age_ms = (time.monotonic() - self._last_healthy_mono) * 1000.0 if self._last_healthy_mono else float("inf")
            return {
                "started": self._started,
                "healthy": self._all_watches_healthy(),
                "revision": self._revision,
                "max_staleness_ms": self.max_staleness_ms,
                "age_ms": round(age_ms, 2) if age_ms != float("inf") else -1.0,
                "cache_hits": self._cache_hits,
                "admit_cache_hits": self._admit_cache_hits,
                "delta_syncs": self._delta_syncs,
                "snapshot_syncs": self._snapshot_syncs,
                "watch_events": self._watch_events,
                "vouches_cached": len(self._vouches),
                "revoked_cached": len(self._revoked),
                "fenced_cached": len(self._fenced),
                "sessions_cached": len(self._sessions),
                "admissions_cached": len(self._admit_by_digest),
            }


class LearnerAuthVerifier:
    """Fail-closed verifier enforcing all 4 two-tier safety invariants.

    Used identically by DataAuthority (grants), RelayTrunkAuthVerifier (trunk offers),
    and LearnerEvidenceGuard (expert evidence).

    When ``start_cache()`` is active, per-request store reads are replaced by
    ``VerifierWatchCache`` (0 etcd reads/verify on the hot path, strict staleness bound
    ``max_staleness_ms < session_lease_ms``, fail-closed on store outage).
    """

    def __init__(
        self,
        store: Any,
        run_object: Mapping[str, Any],
        *,
        active_relays: Callable[[], Mapping[bytes, bytes]],
        admission_store: LearnerAdmissionStore,
        clock: Callable[[], int] | None = None,
        max_staleness_ms: int | None = None,
        max_cached_admissions: int = 8_192,
        max_cached_sessions: int = 16_384,
    ):
        self.store = store
        self.ro = dict(run_object)
        self.active_relays = active_relays
        self.admission_store = admission_store
        self.clock = clock or (lambda: int(time.time() * 1000))
        pol = optional(self.ro)
        lease_ms = int(pol["session_lease_ms"]) if pol is not None else DEFAULT_SESSION_LEASE_MS
        if max_staleness_ms is None:
            resolved_staleness = min(2_000, max(500, lease_ms // 4))
            if resolved_staleness >= lease_ms:
                resolved_staleness = max(1, lease_ms // 2)
        else:
            resolved_staleness = int(max_staleness_ms)
            _require(
                0 < resolved_staleness < lease_ms,
                D.REFUSED_POLICY,
                f"max_staleness_ms ({resolved_staleness}) must be in (0, session_lease_ms={lease_ms})",
            )
        self.max_staleness_ms = resolved_staleness
        self._cache = VerifierWatchCache(
            admission_store,
            max_staleness_ms=self.max_staleness_ms,
            max_cached_admissions=max_cached_admissions,
            max_cached_sessions=max_cached_sessions,
        )
        self._cache_started = False

    def start_cache(self) -> None:
        self._cache.start()
        self._cache_started = True

    def stop_cache(self) -> None:
        self._cache_started = False
        self._cache.stop()

    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()

    def _get_committed_vouch_raw(self, relay_peer_id: bytes, *, expected_min_seq: int) -> tuple[bytes, int]:
        if not self._cache_started:
            vouch_row, _ = self.admission_store._safe_get(self.admission_store.vouch_key(relay_peer_id))
            _require(vouch_row is not None and vouch_row.lease > 0, D.REFUSED_AUTH, "relay vouch not committed or relay lease expired")
            return vouch_row.value, int(vouch_row.lease)
        entry = self._cache.get_vouch(relay_peer_id)
        if entry is not None and entry[2] >= expected_min_seq:
            return entry[0], entry[1]
        # Proof was signed by an active relay with a newer vouch_seq (or watch frame in flight)
        # -> point-GET the single relay vouch key (1ms) instead of 5 full prefix scans.
        vkey = self.admission_store.vouch_key(relay_peer_id)
        vouch_row, rev = self.admission_store._safe_get(vkey)
        if vouch_row is not None and int(getattr(vouch_row, "lease", 0)) > 0:
            with self._cache._lock:
                self._cache._apply_vouch_row(
                    vkey,
                    vouch_row.value,
                    int(vouch_row.lease),
                    mod_revision=int(getattr(vouch_row, "mod_revision", 0) or rev),
                )
            return vouch_row.value, int(vouch_row.lease)
        with self._cache._lock:
            self._cache._apply_vouch_row(vkey, None, 0, mod_revision=int(rev or 0))
        _require(False, D.REFUSED_AUTH, "relay vouch not committed or relay lease expired")
        raise AssertionError("unreachable")

    def verify(
        self,
        proof_bytes: bytes,
        *,
        participant_id: str,
        incarnation: int,
        now_ms: int | None = None,
        local_fence_check: Callable[[str, int], bool] | None = None,
    ) -> VerifiedLearnerSession:
        _require(is_enabled(self.ro), D.REFUSED_POLICY, "learner_tier is disabled")
        now = int(self.clock()) if now_ms is None else int(now_ms)
        proof = decode_session_proof(proof_bytes)
        leaf = proof["leaf"]
        _require(
            leaf["participant_id"] == participant_id and int(leaf["incarnation"]) == int(incarnation),
            D.REFUSED_BINDING,
            "proof subject does not match caller",
        )
        _require(now < int(leaf["session_expires_ms"]), D.REFUSED_AUTH, "learner session expired")

        # 1. Verify RelaySessionVouch signature, active relay eligibility, binding, and bounded lease TTL.
        relays = self.active_relays()
        vouch = verify_relay_vouch(
            proof["vouch_bytes"],
            run_object=self.ro,
            active_relays=relays,
            now_ms=now,
            check_expiry=True,
        )

        # 1b. Leaf must be bound to the vouching relay.
        _require(
            bytes(leaf["relay_peer_id"]) == bytes(vouch["relay_peer_id"]),
            D.REFUSED_BINDING,
            "session leaf relay_peer_id differs from vouching relay",
        )

        # 2. Verify Merkle inclusion proof of leaf in vouch.session_set_root.
        _require(
            verify_merkle_proof(leaf, proof["merkle_path"], vouch["session_set_root"]),
            D.REFUSED_AUTH,
            "invalid learner Merkle inclusion proof",
        )

        # Ensure watch cache is healthy and within max_staleness_ms BEFORE trusting cached state.
        if self._cache_started:
            self._cache.ensure_fresh()

        # 3. Verify validator-quorum-signed admission record standing & digest binding via open_admission.
        if "admission_record_bytes" in proof:
            admit_raw = proof["admission_record_bytes"]
            if self._cache_started:
                admit = self._cache.verify_admission_cached(
                    admit_raw, participant_id=participant_id, incarnation=int(incarnation), now_ms=now
                )
            else:
                admit = _verify_admit(
                    admit_raw,
                    run_object=self.ro,
                    participant_id=participant_id,
                    incarnation=int(incarnation),
                    now_ms=now,
                )
        else:
            if self._cache_started:
                admit_raw, admit = self._cache.read_admission_cached(
                    participant_id, incarnation=int(incarnation), now_ms=now
                )
            else:
                admit_raw, admit = self.admission_store.read_admission_record(
                    participant_id, incarnation=int(incarnation), now_ms=now
                )
        _require(
            hashlib.sha256(admit_raw).digest() == leaf["admission_record_digest"]
            and bytes(admit["node_pubkey"]) == bytes(leaf["node_pubkey"]),
            D.REFUSED_BINDING,
            "admission record digest or key mismatch",
        )

        # 4. Committed-vouch anchor: defeats dead AND partitioned relays!
        vouch_raw, vouch_lease = self._get_committed_vouch_raw(
            vouch["relay_peer_id"], expected_min_seq=int(vouch["vouch_seq"])
        )
        committed = verify_relay_vouch(
            vouch_raw,
            run_object=self.ro,
            active_relays=relays,
            now_ms=now,
            check_expiry=True,
        )
        _require(
            str(vouch_lease) == committed["relay_lease_id"],
            D.REFUSED_AUTH,
            "committed vouch lease id mismatch",
        )
        matches_current = (
            vouch["vouch_seq"] == committed["vouch_seq"]
            and vouch["session_set_root"] == committed["session_set_root"]
            and vouch["expires_unix_ms"] == committed["expires_unix_ms"]
        )
        matches_prev = (
            committed["prev_vouch_seq"] > 0
            and vouch["vouch_seq"] == committed["prev_vouch_seq"]
            and vouch["session_set_root"] == committed["prev_session_set_root"]
            and vouch["expires_unix_ms"] == committed["prev_expires_unix_ms"]
        )
        matches_recent_committed = False
        if not (matches_current or matches_prev):
            # During join bursts, a relay may commit multiple batched vouches within one session_lease_ms.
            # Accept a strictly older committed vouch from the SAME live relay_lease_id (never future/uncommitted
            # seq > committed.vouch_seq, never a mutated root at a known seq, and still gated by revocation,
            # fencing, session-pointer epoch, and leaf/vouch expiry below).
            vseq = int(vouch["vouch_seq"])
            cseq = int(committed["vouch_seq"])
            same_lease = str(vouch["relay_lease_id"]) == str(committed["relay_lease_id"])
            if same_lease and 0 < vseq < cseq and vseq != int(committed["prev_vouch_seq"]):
                hist_map = getattr(self._cache, "_vouch_history", None)
                hist_entry = None
                if isinstance(hist_map, dict):
                    with self._cache._lock:
                        rhist = hist_map.get(vouch["relay_peer_id"])
                        if rhist is not None:
                            hist_entry = rhist.get(vseq)
                if hist_entry is None:
                    # Fetch committed vouch history from the control store and compare root fail-closed (Item 3).
                    fetched_hist, fetched_lease = self.admission_store.read_vouch_history(vouch["relay_peer_id"])
                    if fetched_hist and str(fetched_lease) == str(committed["relay_lease_id"]):
                        if isinstance(hist_map, dict):
                            with self._cache._lock:
                                rhist = hist_map.setdefault(vouch["relay_peer_id"], OrderedDict())
                                for fseq, fval in sorted(fetched_hist.items()):
                                    rhist[fseq] = fval
                                while len(rhist) > 64:
                                    rhist.popitem(last=False)
                        hist_entry = fetched_hist.get(vseq)
                if hist_entry is not None:
                    matches_recent_committed = (
                        hist_entry[0] == vouch["session_set_root"]
                        and hist_entry[1] == vouch["expires_unix_ms"]
                        and hist_entry[2] == committed["relay_lease_id"]
                    )
        _require(
            matches_current or matches_prev or matches_recent_committed,
            D.REFUSED_AUTH,
            "uncommitted or superseded relay vouch",
        )

        # 5. Revocation, fence, and fleet-wide single-session supersession check.
        if self._cache_started:
            _require(not self._cache.is_revoked(participant_id, int(incarnation)), D.REVOKED, "learner revoked")
            _require(not self._cache.is_fenced(participant_id, int(incarnation)), D.REFUSED_AUTH, "learner incarnation is fenced")
            ptr = self._cache.get_session_pointer(participant_id)
            if ptr is None or int(ptr["session_epoch"]) < int(leaf["session_epoch"]):
                # Signed leaf has a newer session_epoch than cached -> one delta sync.
                self._cache.sync_delta()
                _require(not self._cache.is_revoked(participant_id, int(incarnation)), D.REVOKED, "learner revoked")
                _require(not self._cache.is_fenced(participant_id, int(incarnation)), D.REFUSED_AUTH, "learner incarnation is fenced")
                ptr = self._cache.get_session_pointer(participant_id)
        else:
            self.admission_store.check_not_revoked_or_fenced(participant_id, int(incarnation))
            ptr = self.admission_store.read_session_pointer(participant_id)
        _require(ptr is not None, D.REFUSED_AUTH, "learner active session pointer absent")
        _require(
            int(ptr["incarnation"]) == int(incarnation)
            and bytes(ptr["relay_peer_id"]) == bytes(vouch["relay_peer_id"])
            and int(ptr["session_epoch"]) == int(leaf["session_epoch"])
            and bytes(ptr["session_nonce"]) == bytes(leaf["session_nonce"])
            and bytes(ptr["session_token"]) == bytes(leaf["session_token"]),
            D.REFUSED_TERM,
            "learner session superseded by a newer session",
        )
        if local_fence_check is not None and local_fence_check(participant_id, int(incarnation)):
            raise DynError(D.REFUSED_AUTH, "learner fenced in local partition")

        return VerifiedLearnerSession(
            participant_id=participant_id,
            incarnation=int(incarnation),
            node_pubkey=bytes(leaf["node_pubkey"]),
            relay_peer_id=bytes(vouch["relay_peer_id"]),
            vouch_seq=int(vouch["vouch_seq"]),
            session_expires_ms=int(leaf["session_expires_ms"]),
            capacity_class=str(admit["capacity_class"]),
            admitted_at_ms=int(admit["admitted_at_ms"]),
            session_epoch=int(leaf["session_epoch"]),
            session_token=bytes(leaf["session_token"]),
        )
