"""Validator-signed open admission, revocation, and attestation verification.

Trust root: a quorum of VALIDATOR Ed25519 keys sealed into ``RunObject['open_admission']``
at genesis (reusable by open admission and post-genesis reassignment).

Every verification path is fail-closed:
- Selection: strictly controlled by sealed ``RunObject['open_admission']`` (with
  ``enabled: True``). No per-process environment variable may override the sealed
  selection or bypass revocation enforcement.
- Quorum: requires ``>= quorum_threshold`` valid distinct signatures from validators
  sealed into ``RunObject['open_admission']['validators']``.
- Expiry: requires ``now_ms < expires_at_ms``.
- Revocation: any valid validator-signed revocation record (or corrupt bytes at the
  revocation key) immediately fails closed with ``DynStatus.REVOKED``.
- Attestation: opaque 32-byte digest verified via pluggable callback; default verifier
  checks a validator-quorum-signed allow-list stored in the control store.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nacl.signing import SigningKey

from mesh.wire import cbor, ed25519, ids
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger(__name__)

ENV_HWM_DIR = "MESH_OPEN_ADMISSION_HWM_DIR"

DOMAIN_ADMISSION_RECORD = b"mesh.open_admission.record.v1\x00"
DOMAIN_REVOCATION_RECORD = b"mesh.open_admission.revoke.v1\x00"
DOMAIN_ATTEST_ALLOWLIST = b"mesh.open_admission.allowlist.v1\x00"
DOMAIN_ADMISSION_REQUEST = b"mesh.open_admission.request.v1\x00"
DOMAIN_CAPABILITY_PAGE = b"mesh.open_admission.cap_page.v1\x00"
DOMAIN_LOG_ENTRY = b"mesh.open_admission.log_entry.v1\x00"
DOMAIN_LOG_HEAD = b"mesh.open_admission.log_head.v1\x00"
DOMAIN_LOG_ABORT = b"mesh.open_admission.log_abort.v1\x00"
DOMAIN_REVOCATION_REQUEST = b"mesh.open_admission.revoke_req.v1\x00"
DOMAIN_RELEASE_REQUEST = b"mesh.open_admission.release_req.v1\x00"
DOMAIN_SIGNER_RPC_REQ = b"mesh.open_admission.signer_rpc_req.v1\x00"
DOMAIN_SIGNER_RPC_RESP = b"mesh.open_admission.signer_rpc_resp.v1\x00"

PREFIX_ADMIT = "open-admit"
PREFIX_REVOKE = "open-revoke"
PREFIX_REQUEST = "open-admit-req"
KEY_ALLOWLIST = "open-attest-allowlist"
PREFIX_CAP_PAGE = "cap-page"
PREFIX_LOG_ENTRY = "open-admit-log"
KEY_LOG_HEAD = "open-admit-log-head"
KEY_COUNTS = "open-admit-counts"
ZERO_DIGEST = bytes(32)
_NO_HEAD_FENCE = object()

DEFAULT_RECORD_TTL_MS = 7 * 86_400_000
MAX_RECORD_TTL_MS = 30 * 86_400_000
MAX_VALIDATORS = 64
MAX_ALLOWLIST_DIGESTS = 4096
MAX_RECORD_BYTES = 64 << 10
MAX_ATTESTATION_REF_BYTES = 1024
MAX_OPEN_ADMISSION_NODES = 65536
MAX_INCARNATION_SPAN = 256
MAX_INCARNATION_VALUE = 1_000_000
MAX_REVOCATION_OPERATORS = 16
MAX_COORDINATORS = 16
REQUEST_MAX_AGE_MS = 300_000
REQUEST_MAX_FUTURE_MS = 60_000
MAX_CLOCK_SKEW_MS = 60_000

ATTESTATION_MODES = ("validator_signed", "callback")

OPEN_ADMIT_TOKEN = cbor.encode({"v": 1, "kind": "open-admit-v1"})


def is_open_admit_token(raw: bytes | bytearray | None) -> bool:
    if not isinstance(raw, (bytes, bytearray)):
        return False
    b = bytes(raw)
    return b in (b"", OPEN_ADMIT_TOKEN)


AttestationVerifier = Callable[[bytes, dict[str, Any], dict[str, Any]], bool]


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


def public_from_seed(seed: bytes) -> bytes:
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_BINDING, "Ed25519 seed must be 32 bytes")
    return bytes(SigningKey(bytes(seed)).verify_key.encode())


def sign_bytes(seed: bytes, message: bytes) -> bytes:
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, D.REFUSED_BINDING, "Ed25519 seed must be 32 bytes")
    return bytes(SigningKey(bytes(seed)).sign(message).signature)


def validate_validator_quorum(quorum: Any) -> dict[str, Any]:
    """Validate shared RunObject['validator_quorum'] (compatible with the own lane and the scale lane)."""
    _require(type(quorum) is dict, D.REFUSED_POLICY, "validator_quorum must be a map")
    if "rotation" in quorum:
        # sealed validator rotation (mesh.control.validator_set); absent: the set is fixed for the run
        from mesh.control.validator_set import validate_rotation
        validate_rotation(quorum["rotation"])
    _require(set(quorum) - {"rotation"} == {"v", "threshold", "validators"}, D.REFUSED_POLICY, "validator_quorum fields")
    _require(type(quorum["v"]) is int and quorum["v"] == 1, D.REFUSED_POLICY, "validator_quorum.v must be 1")
    validators = quorum["validators"]
    _require(
        isinstance(validators, list) and 1 <= len(validators) <= MAX_VALIDATORS,
        D.REFUSED_POLICY,
        f"validator_quorum.validators must have 1..{MAX_VALIDATORS} entries",
    )
    seen_ids: list[str] = []
    seen_pubs: set[bytes] = set()
    for entry in validators:
        _require(
            type(entry) is dict and set(entry) == {"validator_id", "pubkey"},
            D.REFUSED_POLICY,
            "validator entry must have validator_id and pubkey",
        )
        vid = entry["validator_id"]
        pub = entry["pubkey"]
        _require(type(vid) is str and 1 <= len(vid) <= 64 and "/" not in vid, D.REFUSED_POLICY, "invalid validator_id")
        _require(type(pub) is bytes and len(pub) == 32, D.REFUSED_POLICY, "validator pubkey must be 32 bytes")
        _require(pub not in seen_pubs, D.REFUSED_POLICY, "duplicate validator pubkey")
        seen_pubs.add(pub)
        seen_ids.append(vid)
    _require(
        seen_ids == sorted(seen_ids) and len(seen_ids) == len(set(seen_ids)),
        D.REFUSED_POLICY,
        "validators must be strictly sorted by unique validator_id",
    )
    threshold = quorum["threshold"]
    _require(
        type(threshold) is int and 1 <= threshold <= len(validators),
        D.REFUSED_POLICY,
        "validator_quorum.threshold must be 1..len(validators)",
    )
    return quorum


def validate_policy(policy: Any, run_object: dict[str, Any] | None = None) -> dict[str, Any]:
    _require(type(policy) is dict, D.REFUSED_POLICY, "open_admission must be a map")
    allowed_keys = {
        "v",
        "enabled",
        "validators",
        "quorum_threshold",
        "default_record_ttl_ms",
        "max_record_ttl_ms",
        "require_attestation",
        "attestation_allowlist_mode",
        "max_nodes",
        "class_limits",
        "class_min_available_gib",
        "allow_zero_learners",
        "revocation_operator_pubkeys",
        "coordinator_pubkeys",
        "light_heads",
        "direct_open_join",
    }
    extra = set(policy) - allowed_keys
    _require(not extra, D.UNKNOWN_FIELD, f"unknown open_admission fields: {sorted(extra)}")
    _require("v" in policy and type(policy["v"]) is int and policy["v"] == 1, D.REFUSED_POLICY, "open_admission.v must be 1")
    if "enabled" in policy:
        _require(type(policy["enabled"]) is bool, D.REFUSED_POLICY, "open_admission.enabled must be bool")
    has_validators = "validators" in policy
    has_threshold = "quorum_threshold" in policy
    _require(
        has_validators == has_threshold,
        D.REFUSED_POLICY,
        "open_admission.validators and quorum_threshold must either both be set or both omitted",
    )
    if has_validators:
        validators = policy["validators"]
        _require(
            isinstance(validators, list) and 1 <= len(validators) <= MAX_VALIDATORS,
            D.REFUSED_POLICY,
            f"open_admission.validators must have 1..{MAX_VALIDATORS} entries",
        )
        seen_ids: list[str] = []
        seen_pubs: set[bytes] = set()
        for entry in validators:
            _require(
                type(entry) is dict and set(entry) == {"validator_id", "pubkey"},
                D.REFUSED_POLICY,
                "validator entry must have validator_id and pubkey",
            )
            vid = entry["validator_id"]
            pub = entry["pubkey"]
            _require(
                type(vid) is str and 1 <= len(vid) <= 64 and "/" not in vid,
                D.REFUSED_POLICY,
                "invalid validator_id",
            )
            _require(
                type(pub) is bytes and len(pub) == 32,
                D.REFUSED_POLICY,
                "validator pubkey must be 32 bytes",
            )
            _require(pub not in seen_pubs, D.REFUSED_POLICY, "duplicate validator pubkey")
            seen_pubs.add(pub)
            seen_ids.append(vid)
        _require(
            seen_ids == sorted(seen_ids) and len(seen_ids) == len(set(seen_ids)),
            D.REFUSED_POLICY,
            "validators must be strictly sorted by unique validator_id",
        )
        threshold = policy["quorum_threshold"]
        _require(
            type(threshold) is int and 1 <= threshold <= len(validators),
            D.REFUSED_POLICY,
            "quorum_threshold must be 1..len(validators)",
        )
        if isinstance(run_object, dict) and "validator_quorum" in run_object and run_object["validator_quorum"] is not None:
            vq = validate_validator_quorum(run_object["validator_quorum"])
            _require(
                vq["validators"] == validators and int(vq["threshold"]) == int(threshold),
                D.REFUSED_POLICY,
                "open_admission validators/quorum_threshold must match sealed validator_quorum",
            )
    else:
        _require(
            isinstance(run_object, dict) and "validator_quorum" in run_object and run_object["validator_quorum"] is not None,
            D.REFUSED_POLICY,
            "open_admission without inline validators requires sealed RunObject['validator_quorum']",
        )
        validate_validator_quorum(run_object["validator_quorum"])
    max_ttl = policy.get("max_record_ttl_ms", MAX_RECORD_TTL_MS)
    def_ttl = policy.get("default_record_ttl_ms", min(DEFAULT_RECORD_TTL_MS, max_ttl if type(max_ttl) is int else DEFAULT_RECORD_TTL_MS))
    _require(
        type(max_ttl) is int and 1 <= max_ttl <= MAX_RECORD_TTL_MS,
        D.REFUSED_POLICY,
        f"max_record_ttl_ms must be 1..{MAX_RECORD_TTL_MS}",
    )
    _require(
        type(def_ttl) is int and 1 <= def_ttl <= max_ttl,
        D.REFUSED_POLICY,
        "default_record_ttl_ms must be 1..max_record_ttl_ms",
    )
    if "require_attestation" in policy:
        _require(type(policy["require_attestation"]) is bool, D.REFUSED_POLICY, "require_attestation must be bool")
    if "attestation_allowlist_mode" in policy:
        _require(
            policy["attestation_allowlist_mode"] in ATTESTATION_MODES,
            D.REFUSED_POLICY,
            f"attestation_allowlist_mode must be in {ATTESTATION_MODES}",
        )
    if "max_nodes" in policy:
        _require(
            type(policy["max_nodes"]) is int and 1 <= policy["max_nodes"] <= MAX_OPEN_ADMISSION_NODES,
            D.REFUSED_POLICY,
            f"open_admission.max_nodes must be 1..{MAX_OPEN_ADMISSION_NODES}",
        )
    if "allow_zero_learners" in policy:
        _require(
            type(policy["allow_zero_learners"]) is bool,
            D.REFUSED_POLICY,
            "open_admission.allow_zero_learners must be bool",
        )
    if "light_heads" in policy:
        _require(
            type(policy["light_heads"]) is bool,
            D.REFUSED_POLICY,
            "open_admission.light_heads must be bool",
        )
    if "direct_open_join" in policy:
        _require(
            type(policy["direct_open_join"]) is bool,
            D.REFUSED_POLICY,
            "open_admission.direct_open_join must be bool",
        )
    if "revocation_operator_pubkeys" in policy:
        op_pubs = policy["revocation_operator_pubkeys"]
        _require(
            isinstance(op_pubs, list) and 1 <= len(op_pubs) <= MAX_REVOCATION_OPERATORS,
            D.REFUSED_POLICY,
            f"revocation_operator_pubkeys must have 1..{MAX_REVOCATION_OPERATORS} entries",
        )
        for pub in op_pubs:
            _require(
                type(pub) is bytes and len(pub) == 32,
                D.REFUSED_POLICY,
                "revocation_operator_pubkeys entries must be 32-byte Ed25519 pubkeys",
            )
        _require(
            op_pubs == sorted(op_pubs) and len(op_pubs) == len(set(op_pubs)),
            D.REFUSED_POLICY,
            "revocation_operator_pubkeys must be strictly sorted and unique",
        )
    if "coordinator_pubkeys" in policy:
        coord_pubs = policy["coordinator_pubkeys"]
        _require(
            isinstance(coord_pubs, list) and 1 <= len(coord_pubs) <= MAX_COORDINATORS,
            D.REFUSED_POLICY,
            f"coordinator_pubkeys must have 1..{MAX_COORDINATORS} entries",
        )
        for pub in coord_pubs:
            _require(
                type(pub) is bytes and len(pub) == 32,
                D.REFUSED_POLICY,
                "coordinator_pubkeys entries must be 32-byte Ed25519 pubkeys",
            )
        _require(
            coord_pubs == sorted(coord_pubs) and len(coord_pubs) == len(set(coord_pubs)),
            D.REFUSED_POLICY,
            "coordinator_pubkeys must be strictly sorted and unique",
        )
    if "class_limits" in policy:
        from mesh.control import schema as S
        limits = policy["class_limits"]
        _require(type(limits) is dict and len(limits) >= 1, D.REFUSED_POLICY, "open_admission.class_limits must be non-empty map")
        cap_ceiling = int(policy.get("max_nodes", MAX_OPEN_ADMISSION_NODES))
        for cls_name, cap in limits.items():
            _require(
                type(cls_name) is str and cls_name in S.PRODUCTION_CLASSES,
                D.REFUSED_POLICY,
                f"unknown capacity_class {cls_name!r} in open_admission.class_limits",
            )
            _require(
                type(cap) is int and 0 <= cap <= cap_ceiling,
                D.REFUSED_POLICY,
                f"class_limits[{cls_name!r}] must be in 0..{cap_ceiling}",
            )
    if CLASS_MIN_AVAILABLE_KEY in policy:
        from mesh.control import schema as S
        floors = policy[CLASS_MIN_AVAILABLE_KEY]
        _require(type(floors) is dict and len(floors) >= 1, D.REFUSED_POLICY,
                 f"open_admission.{CLASS_MIN_AVAILABLE_KEY} must be non-empty map")
        for cls_name, gib in floors.items():
            _require(
                type(cls_name) is str and cls_name in S.PRODUCTION_CLASSES,
                D.REFUSED_POLICY,
                f"unknown capacity_class {cls_name!r} in open_admission.{CLASS_MIN_AVAILABLE_KEY}",
            )
            _require(
                type(gib) is int and CLASS_MIN_AVAILABLE_GIB_RANGE[0] <= gib <= CLASS_MIN_AVAILABLE_GIB_RANGE[1],
                D.REFUSED_POLICY,
                f"{CLASS_MIN_AVAILABLE_KEY}[{cls_name!r}] must be in "
                f"{CLASS_MIN_AVAILABLE_GIB_RANGE[0]}..{CLASS_MIN_AVAILABLE_GIB_RANGE[1]} GiB",
            )
    return policy


# Sealed per capacity class: the available host memory, in GiB, a learner of that class must find
# at its admission self-check. Absent, or no entry for a class: that class's check is what it was.
# Only the Mac class reads it today (mesh/participant/backends/mlx.py). The lower bound is the
# 8 GiB host reserve that class's guard never goes under.
CLASS_MIN_AVAILABLE_KEY = "class_min_available_gib"
CLASS_MIN_AVAILABLE_GIB_RANGE = (8, 1024)


def class_min_available_gib(run_object: Any, capacity_class: str) -> int | None:
    """The sealed floor for ``capacity_class`` in GiB, or None when the run seals none for it."""
    block = run_object.get("open_admission") if isinstance(run_object, dict) else None
    floors = block.get(CLASS_MIN_AVAILABLE_KEY) if isinstance(block, dict) else None
    value = floors.get(capacity_class) if isinstance(floors, dict) else None
    if value is None:
        return None
    _require(type(value) is int and CLASS_MIN_AVAILABLE_GIB_RANGE[0] <= value <= CLASS_MIN_AVAILABLE_GIB_RANGE[1],
             D.REFUSED_POLICY, f"open_admission.{CLASS_MIN_AVAILABLE_KEY}[{capacity_class!r}] is not a sealed GiB value")
    return value


validate_open_admission_policy = validate_policy


def optional(container: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(container, dict) or "open_admission" not in container or container["open_admission"] is None:
        return None
    return validate_policy(container["open_admission"], container)


def is_enabled(run_object: Any) -> bool:
    if not isinstance(run_object, Mapping) or "open_admission" not in run_object or run_object["open_admission"] is None:
        return False
    cfg = run_object["open_admission"]
    if not isinstance(cfg, Mapping):
        return False
    return bool(cfg.get("enabled", True))


def is_open_admission(run_or_policy: Any) -> bool:
    """True iff RunObject/PolicyCopy enables open_admission."""
    return is_enabled(run_or_policy)


def effective_max_nodes(run_or_policy: Any) -> int:
    """Authoritative fleet-size cap from open_admission.max_nodes or RunObject.max_nodes."""
    if not isinstance(run_or_policy, Mapping):
        return MAX_OPEN_ADMISSION_NODES
    cfg = run_or_policy.get("open_admission")
    oa_max = cfg.get("max_nodes") if isinstance(cfg, Mapping) else None
    ro_max = run_or_policy.get("max_nodes")
    caps = [int(v) for v in (oa_max, ro_max) if isinstance(v, int) and not isinstance(v, bool) and v >= 1]
    if not caps:
        return MAX_OPEN_ADMISSION_NODES
    return min(MAX_OPEN_ADMISSION_NODES, min(caps))


def allow_zero_learners(run_or_policy: Any) -> bool:
    if isinstance(run_or_policy, Mapping):
        lt = run_or_policy.get("learner_tier")
        if isinstance(lt, Mapping) and bool(lt.get("enabled", False)) and bool(lt.get("allow_zero_learners", False)):
            return True
    if not is_enabled(run_or_policy):
        return False
    cfg = run_or_policy.get("open_admission")
    return isinstance(cfg, Mapping) and bool(cfg.get("allow_zero_learners", False))


def direct_open_join_enabled(run_or_policy: Any) -> bool:
    """Bypass the single-row 256 KiB DurableAdmissionQueue for open_admission runs.

    Selected strictly by sealed ``open_admission.direct_open_join`` (default True when
    ``open_admission`` is enabled); environment variables are ignored so hosts cannot diverge.
    Legacy (non-open-admission) runs are unaffected.
    """
    if not is_enabled(run_or_policy):
        return False
    cfg = run_or_policy.get("open_admission") if isinstance(run_or_policy, Mapping) else None
    if isinstance(cfg, Mapping) and "direct_open_join" in cfg:
        return bool(cfg["direct_open_join"])
    return True


def light_heads_enabled(run_or_policy: Any) -> bool:
    """Exclude per-learner transient rows from signed ControlHeads for open_admission runs.

    Keeps signed heads O(1) in learner count N (no 1 MiB V2_SNAPSHOT_BYTES cliff and no
    O(N) head-publish latency). Selected strictly by sealed ``open_admission.light_heads``
    (default True when ``open_admission`` is enabled); environment variables are ignored so
    hosts cannot build divergent signed heads.
    """
    if not is_enabled(run_or_policy):
        return False
    cfg = run_or_policy.get("open_admission") if isinstance(run_or_policy, Mapping) else None
    if isinstance(cfg, Mapping) and "light_heads" in cfg:
        return bool(cfg["light_heads"])
    return True


def admit_key(participant_id: str) -> str:
    return f"{PREFIX_ADMIT}/{participant_id}"


def revoked_participant_key(participant_id: str) -> str:
    return f"{PREFIX_REVOKE}/{participant_id}"


def validator_map(run_object: dict[str, Any]) -> tuple[dict[str, bytes], int, dict[str, Any]]:
    _require(is_enabled(run_object), D.REFUSED_POLICY, "open admission is not enabled")
    policy = validate_policy(run_object["open_admission"], run_object)
    if "validators" in policy:
        vlist = policy["validators"]
        threshold = int(policy["quorum_threshold"])
    else:
        vq = validate_validator_quorum(run_object["validator_quorum"])
        vlist = vq["validators"]
        threshold = int(vq["threshold"])
        if "rotation" in vq:
            # the newest set of the signed chain this process holds (sequence 0 is the sealed set)
            from mesh.control import validator_set as _vs
            cur_map, cur_threshold = _vs.current_map(run_object)
            return dict(cur_map), int(cur_threshold), policy
    vmap = {entry["validator_id"]: bytes(entry["pubkey"]) for entry in vlist}
    return vmap, threshold, policy


def _rotation_sealed(run_object: Any) -> bool:
    """True when the validator set of this run is the sealed ``validator_quorum`` and it seals
    ``rotation`` (a set inside ``open_admission.validators`` never rotates)."""
    if type(run_object) is not dict:
        return False
    vq = run_object.get("validator_quorum")
    oa = run_object.get("open_admission")
    return type(vq) is dict and "rotation" in vq and not (type(oa) is dict and "validators" in oa)


def sign_partial(domain: bytes, payload: dict[str, Any], *, validator_seed: bytes) -> bytes:
    """Sign a canonical payload with ONE validator's Ed25519 seed (for distributed signer processes)."""
    return sign_bytes(validator_seed, domain + cbor.encode(payload))


def assemble_quorum_envelope(
    run_object: dict[str, Any],
    domain: bytes,
    payload: dict[str, Any],
    partial_signatures: Mapping[str, bytes],
) -> bytes:
    """Assemble and verify a canonical CBOR quorum envelope from partial validator signatures."""
    sigs = [
        {"validator_id": str(vid), "sig": bytes(sig)}
        for vid, sig in sorted(partial_signatures.items())
    ]
    obj = {"payload": payload, "signatures": sigs}
    verify_validator_quorum(run_object, domain, obj)
    return cbor.encode(obj)


def sign_with_validators(
    domain: bytes,
    payload: dict[str, Any],
    validator_seeds: Mapping[str, bytes],
) -> dict[str, Any]:
    _require(isinstance(domain, bytes) and bool(domain), D.REFUSED_BINDING, "domain required")
    _require(type(payload) is dict, D.REFUSED_BINDING, "payload must be map")
    _require(bool(validator_seeds), D.REFUSED_SIGNATURE, "at least one validator signer required")
    payload_bytes = cbor.encode(payload)
    msg = domain + payload_bytes
    sigs = []
    for vid in sorted(validator_seeds):
        sig = sign_bytes(validator_seeds[vid], msg)
        sigs.append({"validator_id": str(vid), "sig": sig})
    return {"payload": payload, "signatures": sigs}


def verify_validator_quorum(
    run_object: dict[str, Any],
    domain: bytes,
    envelope_obj: Any,
    *,
    validator_chain: Any = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    vmap, threshold, _policy = validator_map(run_object)
    if _rotation_sealed(run_object):
        # signers must all belong to one set of the signed chain; an older set only for a record
        # issued before its successor took effect (``validator_chain``: the chain of the cut a schema
        # process is judging instead of this process's own)
        from mesh.control import validator_set as _vs
        return _vs.verify_quorum(run_object, domain, envelope_obj, chain=validator_chain)
    _require(
        type(envelope_obj) is dict and set(envelope_obj) == {"payload", "signatures"},
        D.REFUSED_SIGNATURE,
        "validator envelope must contain payload and signatures",
    )
    payload = envelope_obj["payload"]
    signatures = envelope_obj["signatures"]
    _require(type(payload) is dict, D.REFUSED_SIGNATURE, "envelope payload must be map")
    _require(isinstance(signatures, list) and bool(signatures), D.REFUSED_SIGNATURE, "missing validator signatures")
    payload_bytes = cbor.encode(payload)
    msg = domain + payload_bytes
    valid_signers: list[str] = []
    for item in signatures:
        _require(
            type(item) is dict and set(item) == {"validator_id", "sig"},
            D.REFUSED_SIGNATURE,
            "malformed validator signature entry",
        )
        vid = item["validator_id"]
        sig = item["sig"]
        _require(type(vid) is str and vid in vmap, D.REFUSED_SIGNATURE, f"unknown validator signer {vid!r}")
        _require(type(sig) is bytes and len(sig) == 64, D.REFUSED_SIGNATURE, "validator sig must be 64 bytes")
        if valid_signers:
            _require(vid > valid_signers[-1], D.REFUSED_SIGNATURE, "validator signatures must be strictly sorted and unique")
        try:
            ed25519.verify(vmap[vid], msg, sig)
        except Exception as exc:
            raise DynError(D.REFUSED_SIGNATURE, f"invalid validator signature from {vid!r}: {exc}") from None
        valid_signers.append(vid)
    _require(
        len(valid_signers) >= threshold,
        D.REFUSED_SIGNATURE,
        f"validator quorum not met: got {len(valid_signers)} < {threshold}",
    )
    return payload, tuple(valid_signers)


def _decode_bounded_cbor(raw: bytes, *, status: D = D.REFUSED_SIGNATURE) -> Any:
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= MAX_RECORD_BYTES, status, "record size out of bounds")
    try:
        return cbor.decode(bytes(raw))
    except Exception as exc:
        raise DynError(status, f"malformed CBOR record: {exc}") from None


def _binding_of(run_object: dict[str, Any]) -> dict[str, str]:
    from mesh.control import schema as S
    return S.binding_of(run_object)


def _now_ms_default(now_ms: int | None) -> int:
    if now_ms is None:
        return int(time.time() * 1000)
    _require(type(now_ms) is int and now_ms > 0, D.REFUSED_BINDING, "now_ms must be positive int")
    return now_ms


def validate_incarnation_range(incarnation_min: Any, incarnation_max: Any) -> tuple[int, int]:
    _require(
        type(incarnation_min) is int
        and type(incarnation_max) is int
        and 1 <= incarnation_min <= incarnation_max <= MAX_INCARNATION_VALUE,
        D.REFUSED_CAPACITY,
        f"incarnation range must satisfy 1 <= min <= max <= {MAX_INCARNATION_VALUE}",
    )
    span = incarnation_max - incarnation_min + 1
    _require(
        span <= MAX_INCARNATION_SPAN,
        D.REFUSED_CAPACITY,
        f"incarnation range span {span} exceeds MAX_INCARNATION_SPAN ({MAX_INCARNATION_SPAN})",
    )
    return int(incarnation_min), int(incarnation_max)


def build_admission_request(
    *,
    run_object: dict[str, Any],
    node_seed: bytes,
    capacity_class: str,
    attestation_digest: bytes | None = None,
    requested_at_ms: int | None = None,
    nonce: bytes | None = None,
) -> bytes:
    node_pub = public_from_seed(node_seed)
    pid = ids.participant_id(node_pub)
    ts = _now_ms_default(requested_at_ms)
    eff_nonce = os.urandom(16) if nonce is None else bytes(nonce)
    _require(16 <= len(eff_nonce) <= 64, D.REFUSED_BINDING, "request nonce must be 16..64 bytes")
    if attestation_digest is not None:
        _require(
            isinstance(attestation_digest, (bytes, bytearray)) and len(attestation_digest) == 32,
            D.REFUSED_BINDING,
            "attestation_digest must be 32 bytes",
        )
    _require(
        capacity_class in run_object.get("allowed_capacity_classes", ()),
        D.REFUSED_CAPACITY,
        f"capacity_class {capacity_class!r} not allowed in RunObject",
    )
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "participant_id": pid,
        "node_pubkey": node_pub,
        "capacity_class": str(capacity_class),
        "requested_at_ms": int(ts),
        "nonce": eff_nonce,
    }
    if attestation_digest is not None:
        payload["attestation_digest"] = bytes(attestation_digest)
    sig = sign_bytes(node_seed, DOMAIN_ADMISSION_REQUEST + cbor.encode(payload))
    return cbor.encode({"payload": payload, "node_sig": sig})


def verify_admission_request(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    now_ms: int | None = None,
    max_age_ms: int | None = None,
    max_future_ms: int | None = None,
    require_nonce: bool = False,
) -> dict[str, Any]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    _require(
        type(obj) is dict and set(obj) == {"payload", "node_sig"},
        D.REFUSED_SIGNATURE,
        "admission request must have payload and node_sig",
    )
    payload = obj["payload"]
    sig = obj["node_sig"]
    _require(type(payload) is dict and type(sig) is bytes and len(sig) == 64, D.REFUSED_SIGNATURE, "invalid admission request")
    required_keys = {"v", "binding", "participant_id", "node_pubkey", "capacity_class", "requested_at_ms"}
    optional_keys = {"attestation_digest", "nonce"}
    _require(required_keys <= set(payload) <= (required_keys | optional_keys), D.REFUSED_BINDING, "unexpected admission request fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "request v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "request binding mismatch")
    pub = payload["node_pubkey"]
    pid = payload["participant_id"]
    _require(type(pub) is bytes and len(pub) == 32 and ids.is_hex64(pid) and ids.participant_id(pub) == pid,
             D.REFUSED_BINDING, "request participant_id/pubkey mismatch")
    _require(payload["capacity_class"] in run_object.get("allowed_capacity_classes", ()),
             D.REFUSED_CAPACITY, "request capacity_class not allowed")
    if "attestation_digest" in payload:
        _require(type(payload["attestation_digest"]) is bytes and len(payload["attestation_digest"]) == 32,
                 D.REFUSED_BINDING, "request attestation_digest must be 32 bytes")
    if "nonce" in payload:
        _require(type(payload["nonce"]) is bytes and 16 <= len(payload["nonce"]) <= 64,
                 D.REFUSED_BINDING, "request nonce must be 16..64 bytes")
    elif require_nonce:
        raise DynError(D.REFUSED_AUTH, "admission request missing anti-replay nonce")
    _require(type(payload["requested_at_ms"]) is int and payload["requested_at_ms"] > 0,
             D.REFUSED_BINDING, "invalid requested_at_ms")
    if now_ms is not None:
        now = _now_ms_default(now_ms)
        req_ts = int(payload["requested_at_ms"])
        if max_age_ms is not None:
            _require(req_ts >= now - int(max_age_ms), D.REFUSED_AUTH, "admission request expired (stale requested_at_ms)")
        if max_future_ms is not None:
            _require(req_ts <= now + int(max_future_ms), D.REFUSED_AUTH, "admission request timestamp too far in future")
    try:
        ed25519.verify(pub, DOMAIN_ADMISSION_REQUEST + cbor.encode(payload), sig)
    except Exception as exc:
        raise DynError(D.REFUSED_SIGNATURE, f"invalid node PoP signature on admission request: {exc}") from None
    return payload


def build_revocation_request(
    *,
    run_object: dict[str, Any],
    participant_id: str,
    reason: str = "revoked",
    min_incarnation: int = 1,
    requested_at_ms: int | None = None,
    nonce: bytes | None = None,
    operator_seed: bytes | None = None,
    validator_seeds: Mapping[str, bytes] | None = None,
) -> bytes:
    """Build a signed revocation request authenticated by a sealed operator key or validator quorum (H1)."""
    _require(
        (operator_seed is not None) ^ (validator_seeds is not None),
        D.REFUSED_AUTH,
        "specify exactly one of operator_seed or validator_seeds",
    )
    _require(ids.is_hex64(participant_id), D.REFUSED_BINDING, "invalid participant_id")
    _require(
        type(min_incarnation) is int and 1 <= min_incarnation <= MAX_INCARNATION_VALUE,
        D.REFUSED_BINDING,
        "invalid min_incarnation",
    )
    _require(type(reason) is str and 1 <= len(reason) <= 256, D.REFUSED_BINDING, "invalid revocation reason")
    ts = _now_ms_default(requested_at_ms)
    eff_nonce = os.urandom(16) if nonce is None else bytes(nonce)
    _require(16 <= len(eff_nonce) <= 64, D.REFUSED_BINDING, "revocation request nonce must be 16..64 bytes")
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "participant_id": str(participant_id),
        "min_incarnation": int(min_incarnation),
        "reason": str(reason),
        "requested_at_ms": int(ts),
        "nonce": eff_nonce,
    }
    if operator_seed is not None:
        op_pub = public_from_seed(operator_seed)
        sig = sign_bytes(operator_seed, DOMAIN_REVOCATION_REQUEST + cbor.encode(payload))
        return cbor.encode({"payload": payload, "operator_pubkey": op_pub, "operator_sig": sig})
    return cbor.encode(sign_with_validators(DOMAIN_REVOCATION_REQUEST, payload, validator_seeds or {}))


def verify_revocation_request(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    now_ms: int | None = None,
    max_age_ms: int = REQUEST_MAX_AGE_MS,
    max_future_ms: int = REQUEST_MAX_FUTURE_MS,
) -> dict[str, Any]:
    """Verify a revocation request signed by a sealed operator key OR sealed validator quorum (H1)."""
    _vmap, _threshold, policy = validator_map(run_object)
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_AUTH)
    _require(type(obj) is dict and "payload" in obj, D.REFUSED_AUTH, "malformed revocation request")
    keys = set(obj)
    if keys == {"payload", "operator_pubkey", "operator_sig"}:
        payload = obj["payload"]
        op_pub = obj["operator_pubkey"]
        op_sig = obj["operator_sig"]
        _require(
            type(payload) is dict and type(op_pub) is bytes and len(op_pub) == 32
            and type(op_sig) is bytes and len(op_sig) == 64,
            D.REFUSED_AUTH,
            "malformed operator-signed revocation request",
        )
        sealed_ops = set(policy.get("revocation_operator_pubkeys") or ())
        _require(op_pub in sealed_ops, D.REFUSED_AUTH, "revocation operator key not sealed in RunObject")
        try:
            ed25519.verify(op_pub, DOMAIN_REVOCATION_REQUEST + cbor.encode(payload), op_sig)
        except Exception as exc:
            raise DynError(D.REFUSED_SIGNATURE, f"invalid revocation operator signature: {exc}") from None
    elif keys == {"payload", "signatures"}:
        payload, _signers = verify_validator_quorum(run_object, DOMAIN_REVOCATION_REQUEST, obj)
    else:
        raise DynError(D.REFUSED_AUTH, "revocation request must carry sealed operator_sig or validator quorum signatures")

    expected = {"v", "binding", "participant_id", "min_incarnation", "reason", "requested_at_ms", "nonce"}
    _require(set(payload) == expected, D.REFUSED_BINDING, "unexpected revocation request fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "revocation request v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "revocation request binding mismatch")
    _require(ids.is_hex64(payload["participant_id"]), D.REFUSED_BINDING, "invalid participant_id")
    _require(
        type(payload["min_incarnation"]) is int and 1 <= payload["min_incarnation"] <= MAX_INCARNATION_VALUE,
        D.REFUSED_BINDING,
        "invalid min_incarnation",
    )
    _require(type(payload["reason"]) is str and 1 <= len(payload["reason"]) <= 256, D.REFUSED_BINDING, "invalid reason")
    _require(type(payload["nonce"]) is bytes and 16 <= len(payload["nonce"]) <= 64, D.REFUSED_BINDING, "invalid nonce")
    _require(type(payload["requested_at_ms"]) is int and payload["requested_at_ms"] > 0, D.REFUSED_BINDING, "invalid requested_at_ms")
    now = _now_ms_default(now_ms)
    req_ts = int(payload["requested_at_ms"])
    _require(req_ts >= now - int(max_age_ms), D.REFUSED_AUTH, "revocation request expired")
    _require(req_ts <= now + int(max_future_ms), D.REFUSED_AUTH, "revocation request timestamp too far in future")
    return payload


def build_release_request(
    *,
    run_object: dict[str, Any],
    node_seed: bytes,
    requested_at_ms: int | None = None,
    nonce: bytes | None = None,
) -> bytes:
    """Build a participant self-release request signed by the participant's own Ed25519 key (H1)."""
    node_pub = public_from_seed(node_seed)
    pid = ids.participant_id(node_pub)
    ts = _now_ms_default(requested_at_ms)
    eff_nonce = os.urandom(16) if nonce is None else bytes(nonce)
    _require(16 <= len(eff_nonce) <= 64, D.REFUSED_BINDING, "release request nonce must be 16..64 bytes")
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "participant_id": pid,
        "node_pubkey": node_pub,
        "requested_at_ms": int(ts),
        "nonce": eff_nonce,
    }
    sig = sign_bytes(node_seed, DOMAIN_RELEASE_REQUEST + cbor.encode(payload))
    return cbor.encode({"payload": payload, "node_sig": sig})


def verify_release_request(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    now_ms: int | None = None,
    max_age_ms: int = REQUEST_MAX_AGE_MS,
    max_future_ms: int = REQUEST_MAX_FUTURE_MS,
) -> dict[str, Any]:
    """Verify a participant self-release request signed by its own Ed25519 key (H1)."""
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_AUTH)
    _require(
        type(obj) is dict and set(obj) == {"payload", "node_sig"},
        D.REFUSED_AUTH,
        "release request must have payload and node_sig",
    )
    payload = obj["payload"]
    sig = obj["node_sig"]
    _require(type(payload) is dict and type(sig) is bytes and len(sig) == 64, D.REFUSED_AUTH, "invalid release request")
    expected = {"v", "binding", "participant_id", "node_pubkey", "requested_at_ms", "nonce"}
    _require(set(payload) == expected, D.REFUSED_BINDING, "unexpected release request fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "release request v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "release request binding mismatch")
    pub = payload["node_pubkey"]
    pid = payload["participant_id"]
    _require(
        type(pub) is bytes and len(pub) == 32 and ids.is_hex64(pid) and ids.participant_id(pub) == pid,
        D.REFUSED_BINDING,
        "release request participant_id/node_pubkey mismatch",
    )
    _require(type(payload["nonce"]) is bytes and 16 <= len(payload["nonce"]) <= 64, D.REFUSED_BINDING, "invalid nonce")
    _require(type(payload["requested_at_ms"]) is int and payload["requested_at_ms"] > 0, D.REFUSED_BINDING, "invalid requested_at_ms")
    now = _now_ms_default(now_ms)
    req_ts = int(payload["requested_at_ms"])
    _require(req_ts >= now - int(max_age_ms), D.REFUSED_AUTH, "release request expired")
    _require(req_ts <= now + int(max_future_ms), D.REFUSED_AUTH, "release request timestamp too far in future")
    try:
        ed25519.verify(pub, DOMAIN_RELEASE_REQUEST + cbor.encode(payload), sig)
    except Exception as exc:
        raise DynError(D.REFUSED_SIGNATURE, f"invalid participant signature on release request: {exc}") from None
    return payload


def sign_signer_rpc_request(
    *,
    run_object: Mapping[str, Any],
    coordinator_seed: bytes,
    method: str,
    path: str,
    body_bytes: bytes,
    ts_ms: int | None = None,
    nonce: bytes | None = None,
) -> dict[str, str]:
    """Build Ed25519 mutual-auth headers for a coordinator -> signer RPC request (N2)."""
    import base64 as _b64

    coord_pub = public_from_seed(coordinator_seed)
    ts = _now_ms_default(ts_ms)
    eff_nonce = os.urandom(16) if nonce is None else bytes(nonce)
    _require(16 <= len(eff_nonce) <= 64, D.REFUSED_BINDING, "rpc nonce must be 16..64 bytes")
    payload = {
        "v": 1,
        "binding": _binding_of(dict(run_object)),
        "method": str(method).upper(),
        "path": str(path),
        "ts_ms": int(ts),
        "nonce": eff_nonce,
        "body_sha256": ids.sha256(bytes(body_bytes)),
    }
    sig = sign_bytes(coordinator_seed, DOMAIN_SIGNER_RPC_REQ + cbor.encode(payload))
    return {
        "X-Mesh-Coord-Pubkey": coord_pub.hex(),
        "X-Mesh-Rpc-Ts": str(ts),
        "X-Mesh-Rpc-Nonce": eff_nonce.hex(),
        "X-Mesh-Rpc-Sig": _b64.b64encode(sig).decode("ascii"),
    }


def _header_ci(headers: Mapping[str, Any], name: str) -> str:
    val = headers.get(name)
    if val is not None:
        return str(val).strip()
    low = name.lower()
    for k, v in headers.items():
        if str(k).lower() == low:
            return str(v).strip()
    return ""


def verify_signer_rpc_request(
    *,
    run_object: Mapping[str, Any],
    headers: Mapping[str, Any],
    method: str,
    path: str,
    body_bytes: bytes,
    now_ms: int | None = None,
    allow_operator_keys: bool = False,
) -> tuple[bytes, bytes]:
    """Verify coordinator -> signer mutual-auth headers against keys sealed in RunObject (N2)."""
    import base64 as _b64

    ro = dict(run_object)
    _vmap, _thresh, policy = validator_map(ro)
    allowed_pubs = set(policy.get("coordinator_pubkeys") or ())
    if allow_operator_keys:
        allowed_pubs |= set(policy.get("revocation_operator_pubkeys") or ())
    _require(
        bool(allowed_pubs),
        D.REFUSED_AUTH,
        "no coordinator_pubkeys sealed in RunObject; refusing unauthenticated signer RPC",
    )
    pub_hex = _header_ci(headers, "X-Mesh-Coord-Pubkey")
    ts_raw = _header_ci(headers, "X-Mesh-Rpc-Ts")
    nonce_hex = _header_ci(headers, "X-Mesh-Rpc-Nonce")
    sig_b64 = _header_ci(headers, "X-Mesh-Rpc-Sig")
    _require(
        bool(pub_hex and ts_raw and nonce_hex and sig_b64),
        D.REFUSED_AUTH,
        "missing coordinator mutual-auth headers on signer endpoint",
    )
    try:
        peer_pub = bytes.fromhex(pub_hex)
        ts_val = int(ts_raw)
        nonce_bytes = bytes.fromhex(nonce_hex)
        sig_bytes = _b64.b64decode(sig_b64)
    except Exception:
        raise DynError(D.REFUSED_AUTH, "malformed coordinator mutual-auth headers") from None
    _require(len(peer_pub) == 32, D.REFUSED_AUTH, "invalid coordinator pubkey length")
    _require(peer_pub in allowed_pubs, D.REFUSED_AUTH, "caller pubkey not sealed in RunObject coordinator_pubkeys")
    _require(16 <= len(nonce_bytes) <= 64, D.REFUSED_AUTH, "invalid rpc nonce length")
    _require(len(sig_bytes) == 64, D.REFUSED_AUTH, "invalid rpc signature length")
    now = _now_ms_default(now_ms)
    _require(abs(ts_val - now) <= MAX_CLOCK_SKEW_MS, D.REFUSED_AUTH, "signer rpc timestamp outside clock skew window")
    payload = {
        "v": 1,
        "binding": _binding_of(ro),
        "method": str(method).upper(),
        "path": str(path),
        "ts_ms": int(ts_val),
        "nonce": nonce_bytes,
        "body_sha256": ids.sha256(bytes(body_bytes)),
    }
    try:
        ed25519.verify(peer_pub, DOMAIN_SIGNER_RPC_REQ + cbor.encode(payload), sig_bytes)
    except Exception as exc:
        raise DynError(D.REFUSED_AUTH, f"invalid coordinator rpc signature: {exc}") from None
    return peer_pub, nonce_bytes


def sign_signer_rpc_response(
    *,
    run_object: Mapping[str, Any],
    validator_id: str,
    validator_seed: bytes,
    path: str,
    status_code: int,
    req_nonce: bytes,
    body_bytes: bytes,
) -> dict[str, str]:
    """Build Ed25519 mutual-auth headers for a signer -> coordinator RPC response (N2)."""
    import base64 as _b64

    payload = {
        "v": 1,
        "binding": _binding_of(dict(run_object)),
        "validator_id": str(validator_id),
        "path": str(path),
        "status_code": int(status_code),
        "req_nonce": bytes(req_nonce),
        "body_sha256": ids.sha256(bytes(body_bytes)),
    }
    sig = sign_bytes(validator_seed, DOMAIN_SIGNER_RPC_RESP + cbor.encode(payload))
    return {
        "X-Mesh-Validator-Id": str(validator_id),
        "X-Mesh-Rpc-Resp-Sig": _b64.b64encode(sig).decode("ascii"),
    }


def verify_signer_rpc_response(
    *,
    run_object: Mapping[str, Any],
    headers: Mapping[str, Any],
    path: str,
    status_code: int,
    expected_req_nonce: bytes,
    body_bytes: bytes,
) -> str:
    """Verify signer -> coordinator mutual-auth response headers against sealed validator pubkeys (N2)."""
    import base64 as _b64

    ro = dict(run_object)
    vmap, _thresh, _policy = validator_map(ro)
    vid = _header_ci(headers, "X-Mesh-Validator-Id")
    sig_b64 = _header_ci(headers, "X-Mesh-Rpc-Resp-Sig")
    _require(bool(vid and sig_b64), D.REFUSED_AUTH, "missing signer mutual-auth response headers")
    _require(vid in vmap, D.REFUSED_AUTH, f"unknown validator_id {vid!r} in signer response")
    try:
        sig_bytes = _b64.b64decode(sig_b64)
    except Exception:
        raise DynError(D.REFUSED_AUTH, "malformed signer response signature") from None
    _require(len(sig_bytes) == 64, D.REFUSED_AUTH, "invalid signer response signature length")
    payload = {
        "v": 1,
        "binding": _binding_of(ro),
        "validator_id": vid,
        "path": str(path),
        "status_code": int(status_code),
        "req_nonce": bytes(expected_req_nonce),
        "body_sha256": ids.sha256(bytes(body_bytes)),
    }
    try:
        ed25519.verify(vmap[vid], DOMAIN_SIGNER_RPC_RESP + cbor.encode(payload), sig_bytes)
    except Exception as exc:
        raise DynError(D.REFUSED_AUTH, f"invalid signer response signature from {vid!r}: {exc}") from None
    return vid


def build_attestation_allowlist(
    *,
    run_object: dict[str, Any],
    digests: Sequence[bytes],
    epoch: int,
    updated_at_ms: int,
    validator_seeds: Mapping[str, bytes],
) -> bytes:
    clean = sorted({bytes(d) for d in digests})
    _require(0 <= len(clean) <= MAX_ALLOWLIST_DIGESTS, D.REFUSED_LIMIT, "allowlist exceeds max digests")
    for d in clean:
        _require(len(d) == 32, D.REFUSED_BINDING, "allowlist digest must be 32 bytes")
    _require(type(epoch) is int and epoch >= 1, D.REFUSED_BINDING, "allowlist epoch must be >= 1")
    _require(type(updated_at_ms) is int and updated_at_ms > 0, D.REFUSED_BINDING, "invalid updated_at_ms")
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "epoch": int(epoch),
        "updated_at_ms": int(updated_at_ms),
        "digests": clean,
    }
    return cbor.encode(sign_with_validators(DOMAIN_ATTEST_ALLOWLIST, payload, validator_seeds))


def verify_attestation_allowlist(raw: bytes, *, run_object: dict[str, Any]) -> dict[str, Any]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    payload, _signers = verify_validator_quorum(run_object, DOMAIN_ATTEST_ALLOWLIST, obj)
    _require(
        set(payload) == {"v", "binding", "epoch", "updated_at_ms", "digests"},
        D.REFUSED_BINDING,
        "invalid allowlist fields",
    )
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "allowlist v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "allowlist binding mismatch")
    _require(type(payload["epoch"]) is int and payload["epoch"] >= 1, D.REFUSED_BINDING, "invalid allowlist epoch")
    _require(type(payload["updated_at_ms"]) is int and payload["updated_at_ms"] > 0, D.REFUSED_BINDING, "invalid updated_at_ms")
    digests = payload["digests"]
    _require(
        isinstance(digests, list)
        and len(digests) <= MAX_ALLOWLIST_DIGESTS
        and all(type(d) is bytes and len(d) == 32 for d in digests)
        and digests == sorted(digests)
        and len(digests) == len(set(digests)),
        D.REFUSED_BINDING,
        "allowlist digests must be sorted unique 32-byte values",
    )
    return payload


def _default_record_id(binding: dict[str, str], pid: str, inc_min: int, inc_max: int, admitted_at_ms: int, digest: bytes) -> str:
    h = hashlib.sha256(
        cbor.encode(
            {
                "b": binding,
                "p": pid,
                "i0": int(inc_min),
                "i1": int(inc_max),
                "t": int(admitted_at_ms),
                "a": bytes(digest),
            }
        )
    ).hexdigest()
    return f"admit-{h[:32]}"


def build_admission_record_payload(
    *,
    run_object: dict[str, Any],
    participant_id: str,
    node_pubkey: bytes,
    capacity_class: str,
    incarnation_min: int,
    incarnation_max: int,
    admitted_at_ms: int,
    expires_at_ms: int,
    attestation_digest: bytes | None = None,
    attestation_ref: bytes | None = None,
    record_id: str | None = None,
    record_seq: int | None = None,
) -> dict[str, Any]:
    binding = _binding_of(run_object)
    _require(type(node_pubkey) is bytes and len(node_pubkey) == 32, D.REFUSED_BINDING, "node_pubkey must be 32 bytes")
    _require(ids.is_hex64(participant_id) and ids.participant_id(node_pubkey) == participant_id,
             D.REFUSED_BINDING, "participant_id must match node_pubkey")
    _require(capacity_class in run_object.get("allowed_capacity_classes", ()),
             D.REFUSED_CAPACITY, f"capacity_class {capacity_class!r} not allowed")
    _require(type(incarnation_min) is int and type(incarnation_max) is int and 1 <= incarnation_min <= incarnation_max,
             D.REFUSED_CAPACITY, "invalid incarnation range")
    _require(type(admitted_at_ms) is int and type(expires_at_ms) is int and 0 < admitted_at_ms < expires_at_ms,
             D.REFUSED_BINDING, "invalid admission timestamps")
    id_salt = b""
    if attestation_digest is not None:
        _require(isinstance(attestation_digest, (bytes, bytearray)) and len(attestation_digest) == 32,
                 D.REFUSED_BINDING, "attestation_digest must be 32 bytes")
        id_salt = bytes(attestation_digest)
    if attestation_ref is not None:
        _require(isinstance(attestation_ref, (bytes, bytearray)) and len(attestation_ref) <= MAX_ATTESTATION_REF_BYTES,
                 D.REFUSED_LIMIT, f"attestation_ref must be bytes <= {MAX_ATTESTATION_REF_BYTES}")
        if not id_salt:
            id_salt = bytes(attestation_ref)
    rid = record_id or _default_record_id(binding, participant_id, incarnation_min, incarnation_max, admitted_at_ms, id_salt)
    payload: dict[str, Any] = {
        "v": 1,
        "binding": binding,
        "record_id": str(rid),
        "participant_id": str(participant_id),
        "node_pubkey": bytes(node_pubkey),
        "capacity_class": str(capacity_class),
        "incarnation_min": int(incarnation_min),
        "incarnation_max": int(incarnation_max),
        "admitted_at_ms": int(admitted_at_ms),
        "expires_at_ms": int(expires_at_ms),
    }
    if attestation_digest is not None:
        payload["attestation_digest"] = bytes(attestation_digest)
    if attestation_ref is not None and len(attestation_ref) > 0:
        payload["attestation_ref"] = bytes(attestation_ref)
    if record_seq is not None:
        _require(type(record_seq) is int and record_seq >= 1, D.REFUSED_BINDING, "record_seq must be int >= 1")
        payload["record_seq"] = int(record_seq)
    return payload


def build_admission_record(
    *,
    run_object: dict[str, Any],
    participant_id: str,
    node_pubkey: bytes,
    capacity_class: str,
    incarnation_min: int,
    incarnation_max: int,
    admitted_at_ms: int,
    expires_at_ms: int,
    validator_seeds: Mapping[str, bytes],
    attestation_digest: bytes | None = None,
    attestation_ref: bytes | None = None,
    record_id: str | None = None,
    record_seq: int | None = None,
) -> bytes:
    payload = build_admission_record_payload(
        run_object=run_object,
        participant_id=participant_id,
        node_pubkey=node_pubkey,
        capacity_class=capacity_class,
        incarnation_min=incarnation_min,
        incarnation_max=incarnation_max,
        admitted_at_ms=admitted_at_ms,
        expires_at_ms=expires_at_ms,
        attestation_digest=attestation_digest,
        attestation_ref=attestation_ref,
        record_id=record_id,
        record_seq=record_seq,
    )
    return cbor.encode(sign_with_validators(DOMAIN_ADMISSION_RECORD, payload, validator_seeds))


def verify_admission_record(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    participant_id: str | None = None,
    incarnation: int | None = None,
    capacity_class: str | None = None,
    node_pubkey: bytes | None = None,
    now_ms: int | None = None,
    check_expiry: bool = True,
    attestation_verifier: AttestationVerifier | None = None,
) -> dict[str, Any]:
    _vmap, _threshold, policy = validator_map(run_object)
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    payload, _signers = verify_validator_quorum(run_object, DOMAIN_ADMISSION_RECORD, obj)
    required_keys = {
        "v",
        "binding",
        "record_id",
        "participant_id",
        "node_pubkey",
        "capacity_class",
        "incarnation_min",
        "incarnation_max",
        "admitted_at_ms",
        "expires_at_ms",
    }
    optional_keys = {"attestation_digest", "attestation_ref", "record_seq"}
    _require(
        required_keys <= set(payload) <= (required_keys | optional_keys),
        D.REFUSED_BINDING,
        "unexpected admission record fields",
    )
    if "record_seq" in payload:
        _require(type(payload["record_seq"]) is int and payload["record_seq"] >= 1, D.REFUSED_BINDING, "invalid record_seq")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "admission record v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "admission record binding mismatch")
    rid = payload["record_id"]
    _require(type(rid) is str and 1 <= len(rid) <= 128, D.REFUSED_BINDING, "invalid record_id")
    pub = payload["node_pubkey"]
    pid = payload["participant_id"]
    _require(
        type(pub) is bytes and len(pub) == 32 and ids.is_hex64(pid) and ids.participant_id(pub) == pid,
        D.REFUSED_BINDING,
        "admission record participant_id/node_pubkey mismatch",
    )
    cclass = payload["capacity_class"]
    _require(
        type(cclass) is str and cclass in run_object.get("allowed_capacity_classes", ()),
        D.REFUSED_CAPACITY,
        f"admission record capacity_class {cclass!r} not allowed",
    )
    inc_min = payload["incarnation_min"]
    inc_max = payload["incarnation_max"]
    _require(
        type(inc_min) is int and type(inc_max) is int and 1 <= inc_min <= inc_max,
        D.REFUSED_CAPACITY,
        "invalid admission record incarnation range",
    )
    t_adm = payload["admitted_at_ms"]
    t_exp = payload["expires_at_ms"]
    max_ttl = int(policy.get("max_record_ttl_ms", MAX_RECORD_TTL_MS))
    _require(
        type(t_adm) is int and type(t_exp) is int and 0 < t_adm < t_exp
        and (t_exp - t_adm) <= max_ttl,
        D.REFUSED_BINDING,
        "admission record TTL exceeds policy max_record_ttl_ms",
    )
    if "attestation_digest" in payload:
        digest = payload["attestation_digest"]
        _require(type(digest) is bytes and len(digest) == 32, D.REFUSED_BINDING, "invalid attestation_digest")
    else:
        _require(
            not bool(policy.get("require_attestation", False)),
            D.REFUSED_AUTH,
            "attestation_digest required by policy",
        )
        digest = bytes(32)
    if "attestation_ref" in payload:
        rval = payload["attestation_ref"]
        _require(type(rval) is bytes and len(rval) <= MAX_ATTESTATION_REF_BYTES, D.REFUSED_BINDING, "invalid attestation_ref")

    if participant_id is not None:
        _require(pid == participant_id, D.REFUSED_BINDING, "admission record participant_id mismatch")
    if node_pubkey is not None:
        _require(pub == bytes(node_pubkey), D.REFUSED_BINDING, "admission record node_pubkey mismatch")
    if capacity_class is not None:
        _require(cclass == capacity_class, D.REFUSED_CAPACITY, "admission record capacity_class mismatch")
    if incarnation is not None:
        _require(
            type(incarnation) is int and inc_min <= incarnation <= inc_max,
            D.REFUSED_CAPACITY,
            f"incarnation {incarnation} outside admitted range {inc_min}..{inc_max}",
        )
    if check_expiry:
        now = _now_ms_default(now_ms)
        _require(
            t_adm <= now + MAX_CLOCK_SKEW_MS,
            D.TOKEN_REJECTED,
            "validator-signed admission record not yet valid (admitted_at_ms in future)",
        )
        _require(now < t_exp, D.TOKEN_REJECTED, "validator-signed admission record expired")
    if attestation_verifier is not None:
        ok = False
        try:
            ok = bool(attestation_verifier(digest, payload, run_object))
        except DynError:
            raise
        except Exception as exc:
            raise DynError(D.REFUSED_AUTH, f"attestation verifier failed: {exc}") from None
        _require(ok, D.REFUSED_AUTH, "attestation digest refused by verifier")
    return payload


def check_revocation_row(
    rev_row: Any,
    *,
    run_object: dict[str, Any],
    participant_id: str,
    incarnation: int | None = None,
) -> None:
    """Fail-closed check on a fetched ``open-revoke/<pid>`` store row."""
    if rev_row is None:
        return
    try:
        rev_doc = verify_revocation_record(rev_row.value, run_object=run_object, participant_id=participant_id)
    except DynError as exc:
        raise DynError(D.REVOKED, f"corrupt open admission revocation (fail-closed): {exc}") from None
    if incarnation is None or int(incarnation) >= int(rev_doc["min_incarnation"]):
        raise DynError(D.REVOKED, f"validator-signed open admission revocation: {rev_doc['reason']}")


def build_revocation_record(
    *,
    run_object: dict[str, Any],
    participant_id: str,
    revoked_at_ms: int,
    reason: str,
    validator_seeds: Mapping[str, bytes],
    min_incarnation: int = 1,
    revoke_id: str | None = None,
) -> bytes:
    binding = _binding_of(run_object)
    _require(ids.is_hex64(participant_id), D.REFUSED_BINDING, "invalid participant_id")
    _require(type(revoked_at_ms) is int and revoked_at_ms > 0, D.REFUSED_BINDING, "invalid revoked_at_ms")
    _require(type(min_incarnation) is int and min_incarnation >= 1, D.REFUSED_BINDING, "min_incarnation must be >= 1")
    _require(type(reason) is str and 1 <= len(reason) <= 256, D.REFUSED_BINDING, "invalid revocation reason")
    rev_id = revoke_id or f"revoke-{hashlib.sha256(f'{participant_id}:{revoked_at_ms}:{reason}'.encode()).hexdigest()[:32]}"
    payload = {
        "v": 1,
        "binding": binding,
        "revoke_id": str(rev_id),
        "participant_id": str(participant_id),
        "min_incarnation": int(min_incarnation),
        "revoked_at_ms": int(revoked_at_ms),
        "reason": str(reason),
    }
    return cbor.encode(sign_with_validators(DOMAIN_REVOCATION_RECORD, payload, validator_seeds))


def verify_revocation_record(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    participant_id: str | None = None,
) -> dict[str, Any]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    payload, _signers = verify_validator_quorum(run_object, DOMAIN_REVOCATION_RECORD, obj)
    expected_keys = {"v", "binding", "revoke_id", "participant_id", "min_incarnation", "revoked_at_ms", "reason"}
    _require(set(payload) == expected_keys, D.REFUSED_BINDING, "unexpected revocation record fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_BINDING, "revocation v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_BINDING, "revocation binding mismatch")
    pid = payload["participant_id"]
    _require(ids.is_hex64(pid), D.REFUSED_BINDING, "invalid revoked participant_id")
    if participant_id is not None:
        _require(pid == participant_id, D.REFUSED_BINDING, "revocation participant_id mismatch")
    _require(type(payload["min_incarnation"]) is int and payload["min_incarnation"] >= 1,
             D.REFUSED_BINDING, "invalid min_incarnation")
    _require(type(payload["revoked_at_ms"]) is int and payload["revoked_at_ms"] > 0,
             D.REFUSED_BINDING, "invalid revoked_at_ms")
    _require(type(payload["reason"]) is str and 1 <= len(payload["reason"]) <= 256,
             D.REFUSED_BINDING, "invalid revocation reason")
    _require(type(payload["revoke_id"]) is str and 1 <= len(payload["revoke_id"]) <= 128,
             D.REFUSED_BINDING, "invalid revoke_id")
    return payload


def store_prefix(store: Any, prefix: str, *, revision: int | None = None):
    """Prefix scan compatible with both EtcdControlStore.range_prefix and test get_prefix."""
    if hasattr(store, "range_prefix"):
        return store.range_prefix(prefix, revision=(0 if revision is None else int(revision)))
    if revision is None:
        return store.get_prefix(prefix)
    return store.get_prefix(prefix, revision=revision)


# Learner sessions opened at a relay under the two-tier learner entry are one store row each,
# removed when the session departs or lapses. The name must equal learner_tier's own prefix
# (asserted in tests); it is repeated here because learner_tier imports this module.
PREFIX_TIER_SESSION = "learner-session"


class _ClassOfParticipant:
    """Capacity class of a participant, from its validator-signed admission record (cached)."""

    def __init__(self, max_entries: int = 8192) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], str] = {}
        self._max = int(max_entries)

    def lookup(self, store: Any, run_object: Mapping[str, Any], partition: Any, pids: Sequence[str]) -> dict[str, str]:
        from mesh.control import schema as S

        run_id = str(run_object["run_id"])
        out: dict[str, str] = {}
        missing: list[str] = []
        with self._lock:
            for pid in pids:
                hit = self._cache.get((run_id, pid))
                if hit is None:
                    missing.append(pid)
                else:
                    out[pid] = hit
        for i in range(0, len(missing), 64):
            chunk = missing[i : i + 64]
            keys = [partition.key(S.rest(PREFIX_ADMIT, pid)) for pid in chunk]
            if hasattr(store, "get_many"):
                rows, _ = store.get_many(keys)
            else:
                rows = {k: store.get(k)[0] for k in keys}
            for pid, key in zip(chunk, keys):
                row = rows.get(key)
                if row is None:
                    continue
                try:
                    rec = verify_admission_record(
                        row.value, run_object=dict(run_object), participant_id=pid, check_expiry=False,
                    )
                except DynError:
                    continue
                out[pid] = str(rec["capacity_class"])
        with self._lock:
            if len(self._cache) + len(out) > self._max:
                self._cache.clear()
            for pid, cls in out.items():
                self._cache[(run_id, pid)] = cls
        return out


_CLASS_OF = _ClassOfParticipant()


def live_tier_sessions(store: Any, partition: Any) -> list[tuple[str, int, int, str]]:
    """Live learner-tier sessions as ``(participant_id, create_revision, mod_revision, key)``, oldest first."""
    prefix = partition.key(PREFIX_TIER_SESSION + "/")
    if hasattr(store, "range_prefix"):
        try:
            rows, _ = store.range_prefix(prefix, page=1000, keys_only=True)
        except TypeError:
            rows, _ = store.range_prefix(prefix)
    elif hasattr(store, "get_prefix"):
        rows, _ = store.get_prefix(prefix)
    else:
        return []
    out = [
        (str(r.key)[len(prefix):], int(getattr(r, "create_revision", 0) or 0), int(r.mod_revision), str(r.key))
        for r in rows
    ]
    out.sort(key=lambda t: (t[1], t[0]))
    return out


def enforce_live_session_limits(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    partition: Any,
    participant_id: str,
    capacity_class: str,
) -> None:
    """Hold the fleet to the sealed ``max_nodes`` and ``class_limits`` by LIVE relay sessions.

    Called by a relay right after it has written the session row for ``participant_id`` and
    before it answers the learner. An admission record outlives the coordinator's short capacity
    hold by days, so admission alone cannot bound the fleet: a holder of an old record can come
    back at any time. Here the bound is exact and needs no shared counter:

    * session rows are ordered by the store revision that created them;
    * a session stands only if fewer than ``max_nodes`` live sessions are older than it, and,
      with class limits sealed, fewer than its class limit of the same class are older than it;
    * a session that does not stand is removed again by the relay that wrote it, and the learner
      gets REFUSED_CAPACITY.

    Rows that existed before a session and are still alive were alive when it was checked, so
    more than the limit can never stand at once, whatever the interleaving across relays. A
    departed or lapsed session's row is deleted by its relay, which frees the place.
    """
    if not is_enabled(run_object):
        return
    pid = str(participant_id)
    max_nodes = effective_max_nodes(run_object)
    class_limits = (run_object.get("open_admission") or {}).get("class_limits")
    cls_cap = int(class_limits.get(capacity_class, 0)) if isinstance(class_limits, Mapping) else None
    prefix = partition.key(PREFIX_TIER_SESSION + "/")
    my_key = prefix + pid
    try:
        total = None
        if hasattr(store, "range"):
            from mesh.control.client import prefix_end

            try:
                _rows, _rev, _more, total = store.range(prefix, prefix_end(prefix.encode()), count_only=True)
            except TypeError:
                total = None
        # Cheap, exact pass: with at most the limit present, nobody can be over it.
        if total is not None and total <= max_nodes and (cls_cap is None or total <= cls_cap):
            return
        sessions = live_tier_sessions(store, partition)
    except DynError:
        raise
    except Exception as exc:
        raise DynError(D.RETRY_UNAVAILABLE, f"live session limit check failed: {exc}") from None
    mine = next((t for t in sessions if t[3] == my_key), None)
    if mine is None:
        raise DynError(D.RETRY_UNAVAILABLE, "session row vanished during the live session limit check")
    older = [t for t in sessions if (t[1], t[0]) < (mine[1], mine[0])]
    reason = None
    if len(older) >= max_nodes:
        reason = f"fleet max_nodes reached by live sessions ({len(older)}/{max_nodes})"
    elif cls_cap is not None:
        classes = _CLASS_OF.lookup(store, run_object, partition, [t[0] for t in older])
        same = sum(1 for t in older if classes.get(t[0]) == capacity_class)
        if same >= cls_cap:
            reason = f"class limit reached for {capacity_class!r} by live sessions ({same}/{cls_cap})"
    if reason is None:
        return
    try:
        from mesh.control.client import Cmp, Delete

        store.txn([Cmp(my_key, "MOD", "EQUAL", int(mine[2]))], [Delete(my_key)])
    except Exception:
        logger.error("could not remove over-limit session row for %s; it will lapse with its relay lease", pid[:12])
    raise DynError(D.REFUSED_CAPACITY, reason)


def check_admission_limits(
    store: Any,
    run_object: dict[str, Any],
    *,
    participant_id: str,
    capacity_class: str,
    partition: Any | None = None,
    revision: int | None = None,
    now_ms: int | None = None,
    released_pids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Enforce sealed open_admission max_nodes and class_limits against active admitted records in store (M3).

    Renewals for an already-active ``participant_id`` of the same class do not consume a second slot.
    """
    _require(is_enabled(run_object), D.REFUSED_POLICY, "open admission disabled")
    from mesh.control import schema as S
    part = partition if partition is not None else S.Partition(str(run_object["run_id"]), "members")
    reader = OpenAdmissionStoreReader(store, run_object, partition=part)
    ts = _now_ms_default(now_ms)
    max_nodes = effective_max_nodes(run_object)
    oa_cfg = run_object.get("open_admission") or {}
    class_limits = oa_cfg.get("class_limits")

    admit_prefix = part.key(PREFIX_ADMIT + "/")
    try:
        rows, rev = store_prefix(store, admit_prefix, revision=revision)
    except Exception as exc:
        raise DynError(D.RETRY_UNAVAILABLE, f"admission limits scan failed: {exc}") from None

    active_by_pid: dict[str, str] = {}
    for row in rows:
        pid = row.key[len(admit_prefix):]
        if not ids.is_hex64(pid) or pid in released_pids:
            continue
        if reader.is_revoked(pid, revision=rev):
            continue
        try:
            rec = verify_admission_record(
                row.value,
                run_object=run_object,
                participant_id=pid,
                now_ms=ts,
                check_expiry=True,
            )
        except DynError:
            continue
        active_by_pid[pid] = str(rec["capacity_class"])

    already_active_cls = active_by_pid.get(participant_id)
    total_active = len(active_by_pid)
    if already_active_cls is None:
        _require(
            total_active < max_nodes,
            D.REFUSED_CAPACITY,
            f"fleet max_nodes capacity reached ({total_active}/{max_nodes})",
        )
    if isinstance(class_limits, Mapping):
        cls_limit = int(class_limits.get(capacity_class, 0))
        cls_count = sum(1 for p, c in active_by_pid.items() if c == capacity_class and p != participant_id)
        _require(
            cls_count < cls_limit,
            D.REFUSED_CAPACITY,
            f"class limit reached for {capacity_class!r} ({cls_count}/{cls_limit})",
        )
    by_class: dict[str, int] = {}
    for c in active_by_pid.values():
        by_class[c] = by_class.get(c, 0) + 1
    return {
        "active_nodes": total_active,
        "by_class": by_class,
        "max_nodes": max_nodes,
        "class_limits": dict(class_limits) if isinstance(class_limits, Mapping) else None,
    }


def open_admission_token_id(
    record_id: str,
    participant_id: str,
    launch_generation: int = 1,
    *,
    run_id: str | None = None,
) -> str:
    """Stable 32-hex join token identity per participant (and run) across record renewals (M2).

    Deliberately independent of ``record_id`` and ``launch_generation`` so renewing an
    expiring validator-signed admission record mid-run never breaks subsequent rejoins.
    """
    _ = (record_id, launch_generation)
    scope = f"{run_id}:{participant_id}" if run_id else participant_id
    return hashlib.sha256(f"open-admit-token:v2:{scope}".encode("utf-8")).hexdigest()[:32]


class ValidatorSignedAllowlistVerifier:
    """Default attestation verifier: checks a validator-quorum-signed allow-list in the control store."""

    def __init__(self, reader: "OpenAdmissionStoreReader"):
        self.reader = reader

    def __call__(self, attestation_digest: bytes, record_or_req: dict[str, Any], run_object: dict[str, Any]) -> bool:
        _ = record_or_req
        if not isinstance(attestation_digest, (bytes, bytearray)) or len(attestation_digest) != 32:
            return False
        allowlist = self.reader.read_allowlist(run_object=run_object)
        if allowlist is None:
            return False
        return bytes(attestation_digest) in set(allowlist["digests"])


def log_entry_suffix(seq: int) -> str:
    return f"{PREFIX_LOG_ENTRY}/{int(seq):016d}"


def compute_log_state_root(participant_states: Mapping[str, Mapping[str, Any]]) -> bytes:
    """Deterministic SHA-256 commitment over all participants' latest admit/revoke log state."""
    rows = []
    for pid in sorted(participant_states):
        st = participant_states[pid]
        rows.append([
            str(pid),
            bytes(st.get("admit_digest") or ZERO_DIGEST),
            int(st.get("record_seq", 0)),
            bytes(st.get("revoke_digest") or ZERO_DIGEST),
            int(st.get("revoke_min_incarnation", 0)),
        ])
    return ids.sha256(cbor.encode({"v": 1, "entries": rows}))


def build_log_entry(
    *,
    run_object: dict[str, Any],
    seq: int,
    prev_digest: bytes,
    entry_kind: str,
    participant_id: str,
    record_digest: bytes,
    validator_seeds: Mapping[str, bytes],
    min_incarnation: int = 0,
    record_seq: int = 0,
    timestamp_ms: int | None = None,
) -> bytes:
    _require(type(seq) is int and seq >= 1, D.REFUSED_BINDING, "log seq must be >= 1")
    _require(isinstance(prev_digest, (bytes, bytearray)) and len(prev_digest) == 32, D.REFUSED_BINDING, "prev_digest must be 32 bytes")
    _require(entry_kind in ("admit", "revoke"), D.REFUSED_BINDING, "entry_kind must be admit or revoke")
    _require(ids.is_hex64(participant_id), D.REFUSED_BINDING, "invalid participant_id")
    _require(isinstance(record_digest, (bytes, bytearray)) and len(record_digest) == 32, D.REFUSED_BINDING, "record_digest must be 32 bytes")
    ts = _now_ms_default(timestamp_ms)
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "seq": int(seq),
        "prev_digest": bytes(prev_digest),
        "entry_kind": str(entry_kind),
        "participant_id": str(participant_id),
        "record_digest": bytes(record_digest),
        "min_incarnation": int(min_incarnation),
        "record_seq": int(record_seq),
        "timestamp_ms": int(ts),
    }
    return cbor.encode(sign_with_validators(DOMAIN_LOG_ENTRY, payload, validator_seeds))


MAX_ADMIT_BATCH_SIZE = 64


def verify_log_entry(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    expected_seq: int | None = None,
    expected_prev_digest: bytes | None = None,
) -> dict[str, Any]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_DIGEST)
    payload, _signers = verify_validator_quorum(run_object, DOMAIN_LOG_ENTRY, obj)
    _require(type(payload) is dict, D.REFUSED_DIGEST, "log entry payload must be map")
    kind = payload.get("entry_kind")
    if kind == "admit_batch":
        expected_keys = {"v", "binding", "seq", "prev_digest", "entry_kind", "items", "timestamp_ms"}
        _require(set(payload) == expected_keys, D.REFUSED_DIGEST, "unexpected admit_batch log entry fields")
        _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_DIGEST, "log entry v must be 1")
        _require(payload["binding"] == _binding_of(run_object), D.REFUSED_DIGEST, "log entry binding mismatch")
        _require(type(payload["seq"]) is int and payload["seq"] >= 1, D.REFUSED_DIGEST, "invalid log entry seq")
        _require(type(payload["prev_digest"]) is bytes and len(payload["prev_digest"]) == 32, D.REFUSED_DIGEST, "invalid prev_digest")
        _require(type(payload["timestamp_ms"]) is int and payload["timestamp_ms"] > 0, D.REFUSED_DIGEST, "invalid timestamp_ms")
        items = payload["items"]
        _require(
            type(items) is list and 1 <= len(items) <= MAX_ADMIT_BATCH_SIZE,
            D.REFUSED_DIGEST,
            "invalid admit_batch items list",
        )
        seen_pids: set[str] = set()
        item_keys = {"participant_id", "record_digest", "record_seq"}
        for it in items:
            _require(type(it) is dict and set(it) == item_keys, D.REFUSED_DIGEST, "malformed admit_batch item")
            pid = it["participant_id"]
            _require(ids.is_hex64(pid) and pid not in seen_pids, D.REFUSED_DIGEST, "invalid/duplicate admit_batch participant_id")
            seen_pids.add(pid)
            _require(type(it["record_digest"]) is bytes and len(it["record_digest"]) == 32, D.REFUSED_DIGEST, "invalid admit_batch record_digest")
            _require(type(it["record_seq"]) is int and it["record_seq"] >= 1, D.REFUSED_DIGEST, "invalid admit_batch record_seq")
    else:
        expected_keys = {
            "v", "binding", "seq", "prev_digest", "entry_kind",
            "participant_id", "record_digest", "min_incarnation", "record_seq", "timestamp_ms",
        }
        _require(set(payload) == expected_keys, D.REFUSED_DIGEST, "unexpected log entry fields")
        _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_DIGEST, "log entry v must be 1")
        _require(payload["binding"] == _binding_of(run_object), D.REFUSED_DIGEST, "log entry binding mismatch")
        _require(type(payload["seq"]) is int and payload["seq"] >= 1, D.REFUSED_DIGEST, "invalid log entry seq")
        _require(type(payload["prev_digest"]) is bytes and len(payload["prev_digest"]) == 32, D.REFUSED_DIGEST, "invalid prev_digest")
        _require(kind in ("admit", "revoke"), D.REFUSED_DIGEST, "invalid entry_kind")
        _require(ids.is_hex64(payload["participant_id"]), D.REFUSED_DIGEST, "invalid participant_id")
        _require(type(payload["record_digest"]) is bytes and len(payload["record_digest"]) == 32, D.REFUSED_DIGEST, "invalid record_digest")
        _require(type(payload["min_incarnation"]) is int and payload["min_incarnation"] >= 0, D.REFUSED_DIGEST, "invalid min_incarnation")
        _require(type(payload["record_seq"]) is int and payload["record_seq"] >= 0, D.REFUSED_DIGEST, "invalid record_seq")
        _require(type(payload["timestamp_ms"]) is int and payload["timestamp_ms"] > 0, D.REFUSED_DIGEST, "invalid timestamp_ms")
    if expected_seq is not None:
        _require(int(payload["seq"]) == int(expected_seq), D.REFUSED_DIGEST, "log entry seq mismatch")
    if expected_prev_digest is not None:
        _require(payload["prev_digest"] == bytes(expected_prev_digest), D.REFUSED_DIGEST, "log entry chain broken")
    return payload


def build_log_head(
    *,
    run_object: dict[str, Any],
    seq: int,
    head_digest: bytes,
    state_root: bytes,
    admitted_count: int,
    revoked_count: int,
    validator_seeds: Mapping[str, bytes],
    updated_at_ms: int | None = None,
) -> bytes:
    _require(type(seq) is int and seq >= 0, D.REFUSED_BINDING, "log head seq must be >= 0")
    _require(isinstance(head_digest, (bytes, bytearray)) and len(head_digest) == 32, D.REFUSED_BINDING, "head_digest must be 32 bytes")
    _require(isinstance(state_root, (bytes, bytearray)) and len(state_root) == 32, D.REFUSED_BINDING, "state_root must be 32 bytes")
    ts = _now_ms_default(updated_at_ms)
    payload = {
        "v": 1,
        "binding": _binding_of(run_object),
        "seq": int(seq),
        "head_digest": bytes(head_digest),
        "state_root": bytes(state_root),
        "admitted_count": int(admitted_count),
        "revoked_count": int(revoked_count),
        "updated_at_ms": int(ts),
    }
    return cbor.encode(sign_with_validators(DOMAIN_LOG_HEAD, payload, validator_seeds))


def verify_log_head(raw: bytes, *, run_object: dict[str, Any], validator_chain: Any = None) -> dict[str, Any]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_DIGEST)
    payload, _signers = verify_validator_quorum(run_object, DOMAIN_LOG_HEAD, obj, validator_chain=validator_chain)
    expected_keys = {
        "v", "binding", "seq", "head_digest", "state_root",
        "admitted_count", "revoked_count", "updated_at_ms",
    }
    _require(set(payload) == expected_keys, D.REFUSED_DIGEST, "unexpected log head fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_DIGEST, "log head v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_DIGEST, "log head binding mismatch")
    _require(type(payload["seq"]) is int and payload["seq"] >= 0, D.REFUSED_DIGEST, "invalid log head seq")
    _require(type(payload["head_digest"]) is bytes and len(payload["head_digest"]) == 32, D.REFUSED_DIGEST, "invalid head_digest")
    _require(type(payload["state_root"]) is bytes and len(payload["state_root"]) == 32, D.REFUSED_DIGEST, "invalid state_root")
    _require(type(payload["admitted_count"]) is int and payload["admitted_count"] >= 0, D.REFUSED_DIGEST, "invalid admitted_count")
    _require(type(payload["revoked_count"]) is int and payload["revoked_count"] >= 0, D.REFUSED_DIGEST, "invalid revoked_count")
    _require(type(payload["updated_at_ms"]) is int and payload["updated_at_ms"] > 0, D.REFUSED_DIGEST, "invalid updated_at_ms")
    if payload["seq"] == 0:
        _require(payload["head_digest"] == ZERO_DIGEST, D.REFUSED_DIGEST, "seq=0 log head must have ZERO_DIGEST")
    return payload


def abort_quorum_threshold(run_object: dict[str, Any]) -> int:
    """Minimum distinct validator signatures required to abort an uncommitted prepared sequence.

    Enforces quorum intersection with ``quorum_threshold``:
    ``max(threshold, n - threshold + 1)``, guaranteeing that if any quorum signed a
    ``DOMAIN_LOG_HEAD`` at sequence ``N``, no abort quorum can ever form for ``N``.
    """
    vmap, threshold, _policy = validator_map(run_object)
    return max(int(threshold), len(vmap) - int(threshold) + 1)


def build_log_abort_payload(
    *,
    run_object: dict[str, Any],
    seq: int,
    prev_digest: bytes,
    prepared_entry_digest: bytes,
    reason: str = "uncommitted-prepare-abort",
    aborted_at_ms: int | None = None,
) -> dict[str, Any]:
    _require(type(seq) is int and seq >= 1, D.REFUSED_BINDING, "abort seq must be >= 1")
    _require(
        isinstance(prev_digest, (bytes, bytearray)) and len(prev_digest) == 32,
        D.REFUSED_BINDING,
        "abort prev_digest must be 32 bytes",
    )
    _require(
        isinstance(prepared_entry_digest, (bytes, bytearray)) and len(prepared_entry_digest) == 32,
        D.REFUSED_BINDING,
        "abort prepared_entry_digest must be 32 bytes",
    )
    _require(type(reason) is str and 1 <= len(reason) <= 256, D.REFUSED_BINDING, "invalid abort reason")
    ts = _now_ms_default(aborted_at_ms)
    return {
        "v": 1,
        "binding": _binding_of(run_object),
        "seq": int(seq),
        "prev_digest": bytes(prev_digest),
        "prepared_entry_digest": bytes(prepared_entry_digest),
        "reason": str(reason),
        "aborted_at_ms": int(ts),
    }


def verify_log_abort(
    raw: bytes,
    *,
    run_object: dict[str, Any],
    expected_seq: int | None = None,
    expected_prev_digest: bytes | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    obj = _decode_bounded_cbor(raw, status=D.REFUSED_SIGNATURE)
    payload, signers = verify_validator_quorum(run_object, DOMAIN_LOG_ABORT, obj)
    req_thresh = abort_quorum_threshold(run_object)
    _require(
        len(signers) >= req_thresh,
        D.REFUSED_SIGNATURE,
        f"abort quorum not met: got {len(signers)} < {req_thresh}",
    )
    expected_keys = {
        "v", "binding", "seq", "prev_digest", "prepared_entry_digest", "reason", "aborted_at_ms",
    }
    _require(set(payload) == expected_keys, D.REFUSED_DIGEST, "unexpected log abort fields")
    _require(type(payload["v"]) is int and payload["v"] == 1, D.REFUSED_DIGEST, "log abort v must be 1")
    _require(payload["binding"] == _binding_of(run_object), D.REFUSED_DIGEST, "log abort binding mismatch")
    _require(type(payload["seq"]) is int and payload["seq"] >= 1, D.REFUSED_DIGEST, "invalid log abort seq")
    _require(
        type(payload["prev_digest"]) is bytes and len(payload["prev_digest"]) == 32,
        D.REFUSED_DIGEST,
        "invalid log abort prev_digest",
    )
    _require(
        type(payload["prepared_entry_digest"]) is bytes and len(payload["prepared_entry_digest"]) == 32,
        D.REFUSED_DIGEST,
        "invalid log abort prepared_entry_digest",
    )
    _require(type(payload["reason"]) is str and 1 <= len(payload["reason"]) <= 256, D.REFUSED_DIGEST, "invalid log abort reason")
    _require(type(payload["aborted_at_ms"]) is int and payload["aborted_at_ms"] > 0, D.REFUSED_DIGEST, "invalid log abort aborted_at_ms")
    if expected_seq is not None:
        _require(int(payload["seq"]) == int(expected_seq), D.REFUSED_DIGEST, "log abort seq mismatch")
    if expected_prev_digest is not None:
        _require(payload["prev_digest"] == bytes(expected_prev_digest), D.REFUSED_DIGEST, "log abort prev_digest mismatch")
    return payload, signers


def _apply_log_entry_to_state(state: dict[str, dict[str, Any]], entry: dict[str, Any]) -> None:
    if entry["entry_kind"] == "admit_batch":
        for it in entry["items"]:
            pid = str(it["participant_id"])
            cur = dict(state.get(pid) or {
                "admit_digest": ZERO_DIGEST,
                "record_seq": 0,
                "revoke_digest": ZERO_DIGEST,
                "revoke_min_incarnation": 0,
            })
            prev_rseq = int(cur["record_seq"])
            new_rseq = int(it["record_seq"])
            if new_rseq <= prev_rseq:
                raise DynError(D.REFUSED_DIGEST, f"non-monotonic record_seq {new_rseq} <= {prev_rseq} for {pid[:12]}")
            cur["admit_digest"] = bytes(it["record_digest"])
            cur["record_seq"] = new_rseq
            state[pid] = cur
        return
    pid = str(entry["participant_id"])
    cur = dict(state.get(pid) or {
        "admit_digest": ZERO_DIGEST,
        "record_seq": 0,
        "revoke_digest": ZERO_DIGEST,
        "revoke_min_incarnation": 0,
    })
    if entry["entry_kind"] == "admit":
        prev_rseq = int(cur["record_seq"])
        new_rseq = int(entry["record_seq"])
        if new_rseq <= prev_rseq:
            raise DynError(D.REFUSED_DIGEST, f"non-monotonic record_seq {new_rseq} <= {prev_rseq} for {pid[:12]}")
        cur["admit_digest"] = bytes(entry["record_digest"])
        cur["record_seq"] = new_rseq
    elif entry["entry_kind"] == "revoke":
        cur["revoke_digest"] = bytes(entry["record_digest"])
        prev_min = int(cur["revoke_min_incarnation"])
        new_min = max(1, int(entry["min_incarnation"]))
        cur["revoke_min_incarnation"] = min(prev_min, new_min) if prev_min > 0 else new_min
    state[pid] = cur


def _state_counts(state: Mapping[str, Mapping[str, Any]]) -> tuple[int, int]:
    admitted = sum(1 for st in state.values() if bytes(st.get("admit_digest") or ZERO_DIGEST) != ZERO_DIGEST)
    revoked = sum(1 for st in state.values() if bytes(st.get("revoke_digest") or ZERO_DIGEST) != ZERO_DIGEST)
    return admitted, revoked


def default_hwm_path(
    run_id: str,
    domain: str = "members",
    partition: str = "0",
    *,
    hwm_dir: Path | str | None = None,
) -> Path | None:
    """Resolve persistent per-consumer high-water mark path when configured."""
    base = hwm_dir if hwm_dir is not None else os.environ.get(ENV_HWM_DIR, "").strip()
    if not base:
        return None
    safe_rid = "".join(c for c in str(run_id) if c.isalnum() or c in "-_")[:32] or "run"
    return Path(base) / f"oa_log_hwm_{safe_rid}_{domain}_{partition}.json"


def _persist_json_atomic(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    raw = json.dumps(doc, sort_keys=True).encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def log_head_anchor_from_head_bundle(
    bundle_raw: bytes | None,
    fetch: Callable[[bytes], bytes | None],
) -> bytes | None:
    """The ``open-admit-log-head`` row committed in a signed ControlHead, or None if that head has none.

    A head commits to ONE combined snapshot (``head-bundle.snapshot_cid``): a list of
    ``{domain, partition, k, row}`` elements over every source domain. The admission log head is
    the element ``("members", "0", "open-admit-log-head")``. (The source vector lists revisions
    and digests per domain and carries no snapshot of its own.)

    Raises RETRY_UNAVAILABLE when the bundle or the snapshot cannot be fetched, and REFUSED_DIGEST
    when they do not decode: an unreadable anchor is never reported as an absent one.
    """
    from mesh.control import schema as S

    if bundle_raw is None:
        raise DynError(D.RETRY_UNAVAILABLE, "signed ControlHead bundle unavailable for the admission log anchor")
    try:
        bundle = S.HEAD_BUNDLE.decode(bundle_raw)
    except Exception as exc:
        raise DynError(D.REFUSED_DIGEST, f"signed ControlHead bundle does not decode: {exc!r}") from None
    snap_raw = fetch(bundle["snapshot_cid"])
    if snap_raw is None:
        raise DynError(D.RETRY_UNAVAILABLE, "signed ControlHead snapshot unavailable for the admission log anchor")
    if ids.cid(snap_raw) != bundle["snapshot_cid"]:
        raise DynError(D.REFUSED_DIGEST, "signed ControlHead snapshot differs from its committed id")
    try:
        elements = cbor.decode(snap_raw)
        for el in elements:
            if el["k"] == KEY_LOG_HEAD and el["domain"] == "members" and el["partition"] == "0":
                return bytes(el["row"])
    except Exception as exc:
        raise DynError(D.REFUSED_DIGEST, f"signed ControlHead snapshot does not decode: {exc!r}") from None
    return None


def make_store_head_log_head_provider(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    control_pubkey: bytes | None = None,
    cache_ttl_s: float = 1.0,
) -> Callable[[], bytes | None]:
    """Return a cached provider reading the anchored ``open-admit-log-head`` from the latest signed ControlHead in etcd."""
    from mesh.control import head_delivery, schema as S
    from mesh.wire import envelope as _env

    run_id = str(run_object["run_id"])
    binding = S.binding_of(dict(run_object))
    svc_part = S.Partition(run_id, "services")
    lock = threading.Lock()
    state: dict[str, Any] = {"ts": 0.0, "seq": -1, "raw": None}
    # Sealed relay_tier_policy.wide_area.anchor_reads_together (store lane's hook; absent: as before, every
    # caller reads for itself): when the head has changed, ONE caller reads its delivery and the callers
    # that arrive meanwhile wait for that answer instead of each reading the same documents.
    from mesh.control import wide_area as _wide_area
    one_reader = threading.Lock() if _wide_area.value(run_object, "anchor_reads_together") else None

    def _stamp(started: float) -> float:
        # with one reader the answer's age counts from when it was READ (the waiting callers then take it);
        # without, from when the call began, as before
        return time.monotonic() if one_reader is not None else started

    def _provide() -> bytes | None:
        if one_reader is None:
            return _provide_once()
        now = time.monotonic()
        with lock:
            if state["seq"] >= 0 and (now - state["ts"]) < cache_ttl_s:
                return state["raw"]
        with one_reader:
            return _provide_once()      # the caller before this one filled the cache: answered from it

    def _provide_once() -> bytes | None:
        now = time.monotonic()
        with lock:
            if state["seq"] >= 0 and (now - state["ts"]) < cache_ttl_s:
                return state["raw"]
        try:
            cur_row, rev = store.get(svc_part.key("heads/current"))
            if cur_row is None:
                return None
            cur_doc = S.HEADS_CURRENT.decode(cur_row.value)
            seq = int(cur_doc["seq"])
            with lock:
                if seq == state["seq"]:
                    state["ts"] = _stamp(now)
                    return state["raw"]
            doc = head_delivery.read(store, svc_part, seq, rev)
            if control_pubkey is not None:
                body_bytes = _env.verify("control-head", doc["head"], control_pubkey).body_bytes
            else:
                body_bytes = _env.open_envelope(doc["head"])["body"]
            head = S.CONTROL_HEAD.decode(body_bytes)
            if S.binding_of(head) != binding or int(head["seq"]) != seq:
                raise DynError(D.REFUSED_DIGEST, "signed ControlHead binding/seq mismatch")
            if ids.cid(S.CONTROL_HEAD.encode(head)) != cur_doc["body_cid"]:
                raise DynError(D.REFUSED_DIGEST, "signed ControlHead body_cid mismatch")
            blobs = {cid: raw for cid, raw in doc["blobs"]}
            found = log_head_anchor_from_head_bundle(blobs.get(head["head_bundle_cid"]), blobs.get)
            with lock:
                state["ts"] = _stamp(now)
                state["seq"] = seq
                state["raw"] = found
            return found
        except DynError:
            raise
        except Exception as exc:  # noqa: BLE001
            # An anchor that cannot be read is not "no anchor": callers must not go on without
            # it. The reader turns this into a refusal of the request at hand.
            logger.error("ALARM cannot read the admission log anchor in the signed ControlHead: %r", exc)
            raise DynError(
                D.RETRY_UNAVAILABLE, f"admission log anchor in the signed ControlHead is unreadable: {exc!r}",
            ) from None

    return _provide


class _LogVerifierCache:
    """Thread-safe monotonic high-water mark & incremental log state per (store, run_id, partition, hwm_path)."""

    def __init__(self, *, run_id: str = "", domain: str = "members", partition: str = "0", hwm_path: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.run_id = str(run_id)
        self.domain = str(domain)
        self.partition = str(partition)
        self.hwm_path: Path | None = Path(hwm_path) if hwm_path is not None else None
        self.hwm_seq: int = 0
        self.hwm_digest: bytes = ZERO_DIGEST
        self.hwm_revision: int = 0
        self.ctrl_hwm_seq: int = 0
        self.ctrl_hwm_digest: bytes = ZERO_DIGEST
        self.head_ever_seen: bool = False
        self.ctrl_anchor_seen: bool = False
        self.verified_seq: int = 0
        self.verified_digest: bytes = ZERO_DIGEST
        self.verified_digests: dict[int, bytes] = {0: ZERO_DIGEST}
        self.verified_head_raw: bytes | None = None
        self.verified_ctrl_raw: bytes | None = None
        self.verified_head_doc: dict[str, Any] | None = None
        self.participants: dict[str, dict[str, Any]] = {}
        self._load_hwm()

    def _load_hwm(self) -> None:
        if self.hwm_path is None or not self.hwm_path.is_file():
            return
        try:
            doc = json.loads(self.hwm_path.read_text(encoding="utf-8"))
            if str(doc.get("run_id")) != self.run_id:
                raise DynError(D.REFUSED_DIGEST, f"persisted HWM run_id mismatch ({doc.get('run_id')!r} != {self.run_id!r})")
            self.hwm_seq = int(doc.get("hwm_seq", 0))
            self.hwm_digest = bytes.fromhex(str(doc.get("hwm_digest_hex") or ZERO_DIGEST.hex()))
            self.ctrl_hwm_seq = int(doc.get("ctrl_hwm_seq", 0))
            self.ctrl_hwm_digest = bytes.fromhex(str(doc.get("ctrl_hwm_digest_hex") or ZERO_DIGEST.hex()))
            self.head_ever_seen = bool(doc.get("head_ever_seen", False)) or self.hwm_seq > 0 or self.ctrl_hwm_seq > 0
            self.ctrl_anchor_seen = bool(doc.get("ctrl_anchor_seen", False)) or self.ctrl_hwm_seq > 0
            if len(self.hwm_digest) != 32 or len(self.ctrl_hwm_digest) != 32:
                raise ValueError("invalid digest length")
        except DynError:
            raise
        except Exception as exc:
            logger.error("ALARM open-admission persisted HWM corrupt at %s: %s", self.hwm_path, exc)
            raise DynError(D.REFUSED_DIGEST, f"corrupt persisted open-admission HWM {self.hwm_path}: {exc}") from None

    def _persist_hwm_locked(self) -> None:
        if self.hwm_path is None:
            return
        doc = {
            "v": 1,
            "run_id": self.run_id,
            "domain": self.domain,
            "partition": self.partition,
            "hwm_seq": int(self.hwm_seq),
            "hwm_digest_hex": self.hwm_digest.hex(),
            "ctrl_hwm_seq": int(self.ctrl_hwm_seq),
            "ctrl_hwm_digest_hex": self.ctrl_hwm_digest.hex(),
            "head_ever_seen": bool(self.head_ever_seen),
            "ctrl_anchor_seen": bool(self.ctrl_anchor_seen),
        }
        try:
            _persist_json_atomic(self.hwm_path, doc)
        except Exception as exc:
            logger.error("ALARM open-admission HWM persist failed at %s: %s", self.hwm_path, exc)
            raise DynError(D.RETRY_UNAVAILABLE, f"failed persisting open-admission HWM: {exc}") from None


_STORE_LOG_CACHES: "weakref.WeakKeyDictionary[Any, dict[tuple[str, str, str, str], _LogVerifierCache]]" = weakref.WeakKeyDictionary()
_STORE_LOG_CACHES_LOCK = threading.Lock()


def _log_cache_for(
    store: Any,
    run_id: str,
    domain: str,
    partition: str,
    hwm_path: Path | None = None,
) -> _LogVerifierCache:
    hwm_key = str(hwm_path.resolve()) if hwm_path is not None else ""
    key = (str(run_id), str(domain), str(partition), hwm_key)
    with _STORE_LOG_CACHES_LOCK:
        try:
            per_store = _STORE_LOG_CACHES.get(store)
            if per_store is None:
                per_store = {}
                _STORE_LOG_CACHES[store] = per_store
        except TypeError:
            return _LogVerifierCache(run_id=run_id, domain=domain, partition=partition, hwm_path=hwm_path)
        cache = per_store.get(key)
        if cache is None and hwm_path is None:
            # A reader built without a mark path on a store object that already has a reader WITH
            # a persisted mark for the same log shares that reader's state: in a relay or home
            # process every secondary reader of the admission log then refuses a rolled-back log
            # exactly as the main one does, and survives a restart through the same mark file.
            for (k_run, k_dom, k_part, k_path), other in per_store.items():
                if k_path and (k_run, k_dom, k_part) == key[:3]:
                    return other
        if cache is None:
            cache = _LogVerifierCache(run_id=run_id, domain=domain, partition=partition, hwm_path=hwm_path)
            per_store[key] = cache
        return cache


def bootstrap_empty_log_head(
    store: Any,
    run_object: dict[str, Any],
    *,
    validator_seeds: Mapping[str, bytes],
    partition: Any | None = None,
    timestamp_ms: int | None = None,
) -> bytes:
    """Write a validator-signed seq=0 open-admit-log-head if none exists yet."""
    reader = OpenAdmissionStoreReader(store, run_object, partition=partition)
    existing, _ = reader._get(KEY_LOG_HEAD)
    if existing is not None:
        verify_log_head(existing.value, run_object=run_object)
        return bytes(existing.value)
    head_raw = build_log_head(
        run_object=run_object,
        seq=0,
        head_digest=ZERO_DIGEST,
        state_root=compute_log_state_root({}),
        admitted_count=0,
        revoked_count=0,
        validator_seeds=validator_seeds,
        updated_at_ms=timestamp_ms,
    )
    reader._put(KEY_LOG_HEAD, head_raw)
    return head_raw


class OpenAdmissionStoreReader:
    """Fail-closed control-store reader/writer for open admission records, revocations, and capability pages."""

    def __init__(
        self,
        store: Any,
        run_object: dict[str, Any],
        *,
        partition: Any | None = None,
        attestation_verifier: AttestationVerifier | None = None,
        head_log_head_provider: Callable[[], bytes | None] | None = None,
        hwm_path: Path | str | None = None,
    ):
        from mesh.control import schema as S
        self.store = store
        self.run_object = run_object
        self.partition = partition if partition is not None else S.Partition(str(run_object["run_id"]), "members")
        self.attestation_verifier = attestation_verifier
        self.head_log_head_provider = head_log_head_provider
        eff_hwm = Path(hwm_path) if hwm_path is not None else default_hwm_path(
            str(run_object["run_id"]), self.partition.domain, self.partition.partition
        )
        self.hwm_path: Path | None = eff_hwm
        self._log_cache = _log_cache_for(
            store, str(run_object["run_id"]), self.partition.domain, self.partition.partition, hwm_path=eff_hwm
        )

    def admit_suffix(self, participant_id: str) -> str:
        from mesh.control import schema as S
        return S.rest(PREFIX_ADMIT, participant_id)

    def revoke_suffix(self, participant_id: str) -> str:
        from mesh.control import schema as S
        return S.rest(PREFIX_REVOKE, participant_id)

    def request_suffix(self, participant_id: str) -> str:
        from mesh.control import schema as S
        return S.rest(PREFIX_REQUEST, participant_id)

    def cap_page_suffix(self, participant_id: str, page_index: int) -> str:
        from mesh.control import schema as S
        return S.rest(PREFIX_CAP_PAGE, participant_id, int(page_index))

    def _get(self, suffix: str, *, revision: int | None = None):
        key = self.partition.key(suffix)
        try:
            if revision is None:
                return self.store.get(key)
            return self.store.get(key, revision=revision)
        except DynError:
            raise
        except Exception as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"open admission store read failed for {suffix}: {exc}") from None

    def _put(self, suffix: str, value: bytes):
        key = self.partition.key(suffix)
        try:
            if hasattr(self.store, "put"):
                return self.store.put(key, bytes(value))
            from mesh.control.client import Put
            res = self.store.txn([], [Put(key, bytes(value))])
            _require(getattr(res, "succeeded", True), D.RETRY_UNAVAILABLE, f"txn put failed for {suffix}")
            return getattr(res, "revision", 0)
        except DynError:
            raise
        except Exception as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"open admission store write failed for {suffix}: {exc}") from None

    def verified_head_raw(self) -> bytes | None:
        """The exact bytes of the log head row this reader last verified, or None when no head exists."""
        with self._log_cache.lock:
            raw = self._log_cache.verified_head_raw
            return None if raw is None else bytes(raw)

    def put_many_atomic(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        expect_head_raw: Any = _NO_HEAD_FENCE,
        also_expect: Sequence[tuple[str, str, Any]] = (),
        also_put: Sequence[tuple[str, bytes]] = (),
        also_refused: Any = None,
    ) -> int:
        """Atomically publish multiple suffixes in a single store transaction revision when supported.

        ``expect_head_raw`` fences a log commit on the head the writer built on: ``None`` means the
        head row must not exist yet, bytes mean the head row must still hold exactly those bytes.
        A writer that lost the race (a second coordinator, or one that was paused and resumes with
        an old entry and head) gets REFUSED_PREDECESSOR and writes nothing, so a delayed commit can
        never move the head row back to an older sequence.

        ``also_expect`` and ``also_put`` (both empty unless the caller gives them) put further rows under
        the SAME transaction: each (suffix, "VERSION" | "MOD", number) must hold for anything to be
        written, and each (suffix, bytes) is written with the items. When the transaction is refused
        and the head did not move, the error is ``also_refused()`` (the caller's own refusal by name).
        """
        pairs = [(self.partition.key(str(s)), bytes(v)) for s, v in items]
        if not pairs:
            return 0
        try:
            if hasattr(self.store, "txn"):
                from mesh.control.client import Cmp, Put
                compares: tuple = ()
                if expect_head_raw is not _NO_HEAD_FENCE:
                    head_key = self.partition.key(KEY_LOG_HEAD)
                    if expect_head_raw is None:
                        compares = (Cmp(head_key, "VERSION", "EQUAL", 0),)
                    else:
                        compares = (Cmp(head_key, "VALUE", "EQUAL", bytes(expect_head_raw)),)
                if also_expect or also_put:
                    compares = compares + tuple(
                        Cmp(self.partition.key(str(s)), str(target), "EQUAL", int(value)) for s, target, value in also_expect)
                    pairs = pairs + [(self.partition.key(str(s)), bytes(v)) for s, v in also_put]
                res = self.store.txn(compares, [Put(k, v) for k, v in pairs])
                if also_expect and not getattr(res, "succeeded", True):
                    # which compare refused it: the head (another writer committed first), or a further row
                    head_moved = False
                    if expect_head_raw is not _NO_HEAD_FENCE:
                        now_row, _rev = self._get(KEY_LOG_HEAD)
                        head_moved = (now_row is not None) if expect_head_raw is None else (
                            now_row is None or bytes(now_row.value) != bytes(expect_head_raw))
                    if not head_moved:
                        raise (also_refused() if also_refused is not None else DynError(
                            D.RETRY_UNAVAILABLE, "a row this commit depends on changed under it; nothing written"))
                if compares and not getattr(res, "succeeded", True):
                    raise DynError(
                        D.REFUSED_PREDECESSOR,
                        "admission log head moved under this commit (another writer committed first); nothing written",
                    )
                _require(getattr(res, "succeeded", True), D.RETRY_UNAVAILABLE, "atomic open admission txn failed")
                return int(getattr(res, "revision", 0) or 0)
            _require(
                expect_head_raw is _NO_HEAD_FENCE and not also_expect and not also_put,
                D.RETRY_UNAVAILABLE,
                "store has no transactions: a fenced admission log commit is not possible",
            )
            rev = 0
            for suffix, val in items:
                r = self._put(suffix, val)
                if isinstance(r, int):
                    rev = r
            return rev
        except DynError:
            raise
        except Exception as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"open admission atomic store write failed: {exc}") from None

    def _get_log_entries_after(self, after_seq: int, target_seq: int, *, revision: int | None = None) -> dict[int, bytes]:
        out: dict[int, bytes] = {}
        if target_seq <= after_seq:
            return out
        if hasattr(self.store, "get_log_entries_after"):
            return self.store.get_log_entries_after(after_seq, target_seq)
        # Fetch missing entries individually if delta is small, or via prefix scan if large.
        delta = target_seq - after_seq
        if delta <= 32 or not (hasattr(self.store, "range_prefix") or hasattr(self.store, "get_prefix")):
            for s in range(after_seq + 1, target_seq + 1):
                row, _ = self._get(log_entry_suffix(s), revision=revision)
                if row is not None:
                    out[s] = bytes(row.value)
            return out
        prefix = self.partition.key(PREFIX_LOG_ENTRY + "/")
        try:
            rows, _ = store_prefix(self.store, prefix, revision=revision)
        except Exception as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"open admission log scan failed: {exc}") from None
        for row in rows:
            tail = row.key[len(prefix):]
            try:
                s = int(tail)
            except ValueError:
                continue
            if after_seq < s <= target_seq:
                out[s] = bytes(row.value)
        return out

    def _reads_outside_the_lock(self) -> bool:
        from mesh.control import wide_area as _wide_area
        try:
            return bool(_wide_area.value(self.run_object, "anchor_reads_together"))
        except Exception:
            return False

    def _has_any_log_entry(self, *, revision: int | None = None) -> bool:
        row1, _ = self._get(log_entry_suffix(1), revision=revision)
        return row1 is not None

    def verify_log_integrity(self, *, revision: int | None = None) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]:
        """Verify tamper-evident hash-chained admission/revocation log against signed head & HWM.

        Returns ``(head_doc, participants_map)`` when a log is active, or ``(None, None)`` when no
        log has ever been created and no signed ControlHead expects one.
        Raises ``DynError(REFUSED_DIGEST)`` on any deletion, rollback, equivocation, or tampering.
        """
        if not is_enabled(self.run_object):
            return None, None
        head_row, rev = self._get(KEY_LOG_HEAD, revision=revision)
        ctrl_raw = self.head_log_head_provider() if callable(self.head_log_head_provider) else None
        if callable(self.head_log_head_provider):
            with self._log_cache.lock:
                if ctrl_raw is not None:
                    if not self._log_cache.ctrl_anchor_seen:
                        self._log_cache.ctrl_anchor_seen = True
                        self._log_cache._persist_hwm_locked()
                elif self._log_cache.ctrl_anchor_seen:
                    # The log head is never removed, so every signed head after the first one that
                    # carried the anchor carries it too. Its absence now is a rollback or a
                    # stripped head, not a reason to go on unanchored.
                    logger.error("ALARM signed ControlHead no longer carries the admission log anchor")
                    raise DynError(
                        D.REFUSED_DIGEST,
                        "signed ControlHead carries no admission log anchor although an earlier one did",
                    )
        # O(1) hot path when both store and ControlHead bytes match the already-verified heads (N11).
        if head_row is not None:
            with self._log_cache.lock:
                if (
                    self._log_cache.verified_head_raw is not None
                    and bytes(head_row.value) == self._log_cache.verified_head_raw
                    and (
                        ctrl_raw is None
                        or bytes(ctrl_raw) == self._log_cache.verified_head_raw
                        or (
                            self._log_cache.verified_ctrl_raw is not None
                            and bytes(ctrl_raw) == self._log_cache.verified_ctrl_raw
                        )
                    )
                ):
                    if ctrl_raw is not None and bytes(ctrl_raw) == self._log_cache.verified_head_raw:
                        if self._log_cache.verified_seq > self._log_cache.ctrl_hwm_seq:
                            self._log_cache.ctrl_hwm_seq = self._log_cache.verified_seq
                            self._log_cache.ctrl_hwm_digest = self._log_cache.verified_digest
                        self._log_cache.verified_ctrl_raw = bytes(ctrl_raw)
                    if isinstance(rev, int) and rev > self._log_cache.hwm_revision:
                        self._log_cache.hwm_revision = rev
                    return self._log_cache.verified_head_doc, self._log_cache.participants
        ctrl_head_doc: dict[str, Any] | None = None
        if ctrl_raw is not None:
            ctrl_head_doc = verify_log_head(ctrl_raw, run_object=self.run_object)
        # A run whose admission log has no head row yet asks the store, on EVERY check, whether any log entry
        # exists, and asked it while holding this reader's lock: one store round at a time for the whole
        # process. With the control store's voters in three regions (a round of 50 ms and more) the corpus
        # origin's 64 checking threads stood in that line and it answered nobody (its thread stacks:
        # an unpublished measurement, 50 threads at the lock, the
        # holder in this read). Sealed relay_tier_policy.wide_area.anchor_reads_together: the same read, at the
        # same revision, BEFORE the lock is taken; the decision under the lock is unchanged.
        any_entry_read_outside: bool | None = None
        if head_row is None and self._reads_outside_the_lock():
            any_entry_read_outside = self._has_any_log_entry(revision=rev)

        with self._log_cache.lock:
            if ctrl_head_doc is not None:
                c_seq = int(ctrl_head_doc["seq"])
                c_dig = bytes(ctrl_head_doc["head_digest"])
                if c_seq < self._log_cache.ctrl_hwm_seq:
                    logger.error(
                        "ALARM open-admission signed ControlHead log seq rollback: %d < %d",
                        c_seq, self._log_cache.ctrl_hwm_seq,
                    )
                    raise DynError(
                        D.REFUSED_DIGEST,
                        f"signed ControlHead log seq rollback: {c_seq} < {self._log_cache.ctrl_hwm_seq}",
                    )
                if c_seq == self._log_cache.ctrl_hwm_seq and c_seq > 0 and c_dig != self._log_cache.ctrl_hwm_digest:
                    logger.error("ALARM open-admission signed ControlHead log head equivocation at seq=%d", c_seq)
                    raise DynError(D.REFUSED_DIGEST, "signed ControlHead log head equivocation")
                known_dig = self._log_cache.verified_digests.get(c_seq)
                if known_dig is not None and c_dig != known_dig:
                    logger.error("ALARM open-admission signed ControlHead log head diverges from verified chain at seq=%d", c_seq)
                    raise DynError(D.REFUSED_DIGEST, "signed ControlHead log head diverges from verified chain")

            if head_row is None:
                if (
                    ctrl_head_doc is not None
                    or self._log_cache.hwm_seq > 0
                    or self._log_cache.head_ever_seen
                    or (self._has_any_log_entry(revision=rev) if any_entry_read_outside is None else any_entry_read_outside)
                ):
                    logger.error(
                        "ALARM open-admission log head absent/deleted (hwm_seq=%d head_ever_seen=%s ctrl_anchored=%s)",
                        self._log_cache.hwm_seq, self._log_cache.head_ever_seen, ctrl_head_doc is not None,
                    )
                    raise DynError(D.REFUSED_DIGEST, "open-admit-log-head deleted or missing from store")
                return None, None

            head_doc = verify_log_head(head_row.value, run_object=self.run_object)
            target_seq = int(head_doc["seq"])
            target_digest = bytes(head_doc["head_digest"])

            if target_seq < self._log_cache.hwm_seq:
                if (
                    revision is not None
                    and int(revision) < self._log_cache.hwm_revision
                    and self._log_cache.verified_digests.get(target_seq) == target_digest
                ):
                    raise DynError(
                        D.RETRY_UNAVAILABLE,
                        f"stale MVCC snapshot rev={revision} < hwm_rev={self._log_cache.hwm_revision} "
                        f"(log seq {target_seq} < {self._log_cache.hwm_seq}); retry at current revision",
                    )
                logger.error(
                    "ALARM open-admission log head rollback detected: seq %d < high-water %d",
                    target_seq, self._log_cache.hwm_seq,
                )
                raise DynError(
                    D.REFUSED_DIGEST,
                    f"open-admit-log-head rollback detected: seq {target_seq} < high-water {self._log_cache.hwm_seq}",
                )
            if target_seq == self._log_cache.hwm_seq and target_seq > 0 and target_digest != self._log_cache.hwm_digest:
                logger.error("ALARM open-admission log head equivocation detected at seq=%d", target_seq)
                raise DynError(D.REFUSED_DIGEST, "open-admit-log-head equivocation detected")
            if ctrl_head_doc is not None:
                c_seq = int(ctrl_head_doc["seq"])
                c_dig = bytes(ctrl_head_doc["head_digest"])
                if target_seq < c_seq:
                    if (
                        revision is not None
                        and int(revision) < self._log_cache.hwm_revision
                        and self._log_cache.verified_digests.get(target_seq) == target_digest
                    ):
                        raise DynError(
                            D.RETRY_UNAVAILABLE,
                            f"stale MVCC snapshot rev={revision} lags signed ControlHead seq {c_seq}; retry",
                        )
                    logger.error(
                        "ALARM open-admission store log head seq %d lags signed ControlHead seq %d (rollback)",
                        target_seq, c_seq,
                    )
                    raise DynError(
                        D.REFUSED_DIGEST,
                        f"store open-admit-log-head seq {target_seq} lags signed ControlHead seq {c_seq}",
                    )
                if target_seq == c_seq and target_digest != c_dig:
                    logger.error("ALARM open-admission store log head differs from signed ControlHead at seq=%d", target_seq)
                    raise DynError(D.REFUSED_DIGEST, "store open-admit-log-head differs from signed ControlHead")

            if target_seq == self._log_cache.verified_seq:
                if target_digest != self._log_cache.verified_digest:
                    logger.error("ALARM open-admission log head digest mismatch at seq=%d", target_seq)
                    raise DynError(D.REFUSED_DIGEST, "open-admit-log-head digest mismatch against verified chain")
                computed_root = compute_log_state_root(self._log_cache.participants)
                if computed_root != bytes(head_doc["state_root"]):
                    logger.error("ALARM open-admission log head state_root mismatch at seq=%d", target_seq)
                    raise DynError(D.REFUSED_DIGEST, "open-admit-log-head state_root mismatch")
                need_persist = not self._log_cache.head_ever_seen
                self._log_cache.head_ever_seen = True
                self._log_cache.verified_head_raw = bytes(head_row.value)
                self._log_cache.verified_head_doc = head_doc
                if isinstance(rev, int) and rev > self._log_cache.hwm_revision:
                    self._log_cache.hwm_revision = rev
                if ctrl_head_doc is not None and int(ctrl_head_doc["seq"]) >= self._log_cache.ctrl_hwm_seq:
                    if int(ctrl_head_doc["seq"]) > self._log_cache.ctrl_hwm_seq:
                        need_persist = True
                    self._log_cache.ctrl_hwm_seq = int(ctrl_head_doc["seq"])
                    self._log_cache.ctrl_hwm_digest = bytes(ctrl_head_doc["head_digest"])
                if ctrl_raw is not None and ctrl_head_doc is not None:
                    self._log_cache.verified_ctrl_raw = bytes(ctrl_raw)
                if need_persist:
                    self._log_cache._persist_hwm_locked()
                return head_doc, dict(self._log_cache.participants)

            # Incrementally verify entries (verified_seq + 1 .. target_seq)
            entries = self._get_log_entries_after(self._log_cache.verified_seq, target_seq, revision=rev)
            working_state = dict(self._log_cache.participants)
            prev_digest = self._log_cache.verified_digest
            new_digests: dict[int, bytes] = {}
            for s in range(self._log_cache.verified_seq + 1, target_seq + 1):
                raw_entry = entries.get(s)
                if raw_entry is None:
                    raise DynError(D.REFUSED_DIGEST, f"missing open-admit-log entry seq={s} (deletion detected)")
                entry_doc = verify_log_entry(
                    raw_entry,
                    run_object=self.run_object,
                    expected_seq=s,
                    expected_prev_digest=prev_digest,
                )
                prev_digest = ids.sha256(raw_entry)
                new_digests[s] = prev_digest
                _apply_log_entry_to_state(working_state, entry_doc)
                if ctrl_head_doc is not None and s == int(ctrl_head_doc["seq"]):
                    if prev_digest != bytes(ctrl_head_doc["head_digest"]):
                        raise DynError(D.REFUSED_DIGEST, "log chain diverges from signed ControlHead digest")

            if prev_digest != target_digest:
                raise DynError(D.REFUSED_DIGEST, "open-admit-log-head chain tip mismatch")
            computed_root = compute_log_state_root(working_state)
            if computed_root != bytes(head_doc["state_root"]):
                raise DynError(D.REFUSED_DIGEST, "open-admit-log-head state_root mismatch")
            admitted_cnt, revoked_cnt = _state_counts(working_state)
            if admitted_cnt != int(head_doc["admitted_count"]) or revoked_cnt != int(head_doc["revoked_count"]):
                raise DynError(D.REFUSED_DIGEST, "open-admit-log-head count mismatch")

            self._log_cache.verified_seq = target_seq
            self._log_cache.verified_digest = target_digest
            self._log_cache.verified_digests.update(new_digests)
            self._log_cache.verified_head_raw = bytes(head_row.value)
            self._log_cache.verified_head_doc = head_doc
            self._log_cache.head_ever_seen = True
            self._log_cache.hwm_seq = max(self._log_cache.hwm_seq, target_seq)
            self._log_cache.hwm_digest = target_digest
            if isinstance(rev, int) and rev > self._log_cache.hwm_revision:
                self._log_cache.hwm_revision = rev
            if ctrl_head_doc is not None and int(ctrl_head_doc["seq"]) >= self._log_cache.ctrl_hwm_seq:
                self._log_cache.ctrl_hwm_seq = int(ctrl_head_doc["seq"])
                self._log_cache.ctrl_hwm_digest = bytes(ctrl_head_doc["head_digest"])
            if ctrl_raw is not None and ctrl_head_doc is not None:
                self._log_cache.verified_ctrl_raw = bytes(ctrl_raw)
            self._log_cache.participants = working_state
            self._log_cache._persist_hwm_locked()
            return head_doc, dict(working_state)

    def _append_log(
        self,
        *,
        entry_kind: str,
        participant_id: str,
        record_raw: bytes,
        validator_seeds: Mapping[str, bytes],
        min_incarnation: int = 0,
        record_seq: int | None = None,
        timestamp_ms: int | None = None,
        extra_puts: Sequence[tuple[str, bytes]] = (),
    ) -> tuple[dict[str, Any], bytes, dict[str, Any], bytes]:
        head_doc, participants = self.verify_log_integrity()
        if head_doc is None or participants is None:
            cur_seq = 0
            prev_digest = ZERO_DIGEST
            working: dict[str, dict[str, Any]] = {}
        else:
            cur_seq = int(head_doc["seq"])
            prev_digest = bytes(head_doc["head_digest"])
            working = {k: dict(v) for k, v in participants.items()}
        next_seq = cur_seq + 1
        eff_rseq = 0
        if entry_kind == "admit":
            prev_rseq = int((working.get(participant_id) or {}).get("record_seq", 0))
            eff_rseq = int(record_seq) if record_seq is not None else (prev_rseq + 1)
            _require(eff_rseq > prev_rseq, D.REFUSED_BINDING, f"record_seq {eff_rseq} must exceed {prev_rseq}")
        ts = _now_ms_default(timestamp_ms)
        entry_raw = build_log_entry(
            run_object=self.run_object,
            seq=next_seq,
            prev_digest=prev_digest,
            entry_kind=entry_kind,
            participant_id=participant_id,
            record_digest=ids.sha256(record_raw),
            validator_seeds=validator_seeds,
            min_incarnation=int(min_incarnation),
            record_seq=eff_rseq,
            timestamp_ms=ts,
        )
        entry_doc = verify_log_entry(
            entry_raw,
            run_object=self.run_object,
            expected_seq=next_seq,
            expected_prev_digest=prev_digest,
        )
        _apply_log_entry_to_state(working, entry_doc)
        new_digest = ids.sha256(entry_raw)
        new_root = compute_log_state_root(working)
        admitted_cnt, revoked_cnt = _state_counts(working)
        head_raw = build_log_head(
            run_object=self.run_object,
            seq=next_seq,
            head_digest=new_digest,
            state_root=new_root,
            admitted_count=admitted_cnt,
            revoked_count=revoked_cnt,
            validator_seeds=validator_seeds,
            updated_at_ms=ts,
        )
        head_verified = verify_log_head(head_raw, run_object=self.run_object)
        head_put_res = self.put_many_atomic(
            [*extra_puts, (log_entry_suffix(next_seq), entry_raw), (KEY_LOG_HEAD, head_raw)]
        )
        with self._log_cache.lock:
            self._log_cache.verified_seq = next_seq
            self._log_cache.verified_digest = new_digest
            self._log_cache.verified_digests[next_seq] = new_digest
            self._log_cache.verified_head_raw = bytes(head_raw)
            self._log_cache.verified_head_doc = head_verified
            self._log_cache.head_ever_seen = True
            self._log_cache.hwm_seq = max(self._log_cache.hwm_seq, next_seq)
            self._log_cache.hwm_digest = new_digest
            if isinstance(head_put_res, int) and head_put_res > self._log_cache.hwm_revision:
                self._log_cache.hwm_revision = head_put_res
            self._log_cache.participants = working
            self._log_cache._persist_hwm_locked()
        return entry_doc, entry_raw, head_verified, head_raw

    def put_admission_record(
        self,
        raw: bytes,
        participant_id: str,
        *,
        now_ms: int | None = None,
        validator_seeds: Mapping[str, bytes] | None = None,
    ):
        rec = verify_admission_record(raw, run_object=self.run_object, participant_id=participant_id, now_ms=now_ms)
        if validator_seeds is not None:
            self._append_log(
                entry_kind="admit",
                participant_id=participant_id,
                record_raw=raw,
                validator_seeds=validator_seeds,
                record_seq=rec.get("record_seq"),
                timestamp_ms=now_ms or rec.get("admitted_at_ms"),
                extra_puts=((self.admit_suffix(participant_id), raw),),
            )
            return None
        return self._put(self.admit_suffix(participant_id), raw)

    def put_revocation_record(
        self,
        raw: bytes,
        participant_id: str,
        *,
        validator_seeds: Mapping[str, bytes] | None = None,
    ):
        rev = verify_revocation_record(raw, run_object=self.run_object, participant_id=participant_id)
        if validator_seeds is not None:
            self._append_log(
                entry_kind="revoke",
                participant_id=participant_id,
                record_raw=raw,
                validator_seeds=validator_seeds,
                min_incarnation=int(rev["min_incarnation"]),
                timestamp_ms=rev.get("revoked_at_ms"),
                extra_puts=((self.revoke_suffix(participant_id), raw),),
            )
            return None
        return self._put(self.revoke_suffix(participant_id), raw)

    def put_allowlist(self, raw: bytes):
        verify_attestation_allowlist(raw, run_object=self.run_object)
        return self._put(KEY_ALLOWLIST, raw)

    def put_request(self, raw: bytes, participant_id: str):
        req = verify_admission_request(raw, run_object=self.run_object)
        _require(req["participant_id"] == participant_id, D.REFUSED_BINDING, "request participant_id mismatch")
        return self._put(self.request_suffix(participant_id), raw)

    def read_request(self, participant_id: str, *, revision: int | None = None) -> dict[str, Any] | None:
        row, _ = self._get(self.request_suffix(participant_id), revision=revision)
        if row is None:
            return None
        return verify_admission_request(row.value, run_object=self.run_object)

    def read_allowlist(self, *, run_object: dict[str, Any] | None = None, revision: int | None = None) -> dict[str, Any] | None:
        ro = self.run_object if run_object is None else run_object
        row, _ = self._get(KEY_ALLOWLIST, revision=revision)
        if row is None:
            return None
        try:
            return verify_attestation_allowlist(row.value, run_object=ro)
        except DynError:
            return None

    def read_revocation(self, participant_id: str, *, revision: int | None = None) -> dict[str, Any] | None:
        row, _ = self._get(self.revoke_suffix(participant_id), revision=revision)
        if row is None:
            return None
        # Fail closed on corrupt bytes at revocation key so tampering can never un-revoke.
        return verify_revocation_record(row.value, run_object=self.run_object, participant_id=participant_id)

    def is_revoked(self, participant_id: str, incarnation: int | None = None, *, revision: int | None = None) -> bool:
        if not is_enabled(self.run_object):
            return False
        try:
            _head_doc, log_state = self.verify_log_integrity(revision=revision)
        except DynError as exc:
            if exc.status == D.RETRY_UNAVAILABLE:
                raise
            # Fail closed on log rollback, deletion, or chain tampering.
            return True
        if log_state is not None:
            st = log_state.get(participant_id)
            if st is not None and bytes(st.get("revoke_digest") or ZERO_DIGEST) != ZERO_DIGEST:
                min_inc = int(st.get("revoke_min_incarnation", 1))
                if incarnation is None or int(incarnation) >= min_inc:
                    return True
        row, _ = self._get(self.revoke_suffix(participant_id), revision=revision)
        if row is None:
            return False
        try:
            rev = verify_revocation_record(row.value, run_object=self.run_object, participant_id=participant_id)
        except DynError:
            # Fail closed: corrupt or malformed revocation row is treated as revoked.
            return True
        if incarnation is None:
            return True
        return int(incarnation) >= int(rev["min_incarnation"])

    def list_revoked_participants(self) -> dict[str, dict[str, Any]]:
        """Return map of participant_id -> verified revocation payload for all revocation entries."""
        if not is_enabled(self.run_object):
            return {}
        _head_doc, log_state = self.verify_log_integrity()
        prefix = self.partition.key(PREFIX_REVOKE + "/")
        try:
            rows, _ = store_prefix(self.store, prefix)
        except Exception as exc:
            raise DynError(D.RETRY_UNAVAILABLE, f"open revocation scan failed: {exc}") from None
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            pid = row.key[len(prefix):]
            if not ids.is_hex64(pid):
                continue
            try:
                out[pid] = verify_revocation_record(row.value, run_object=self.run_object, participant_id=pid)
            except DynError:
                out[pid] = {"participant_id": pid, "min_incarnation": 1, "reason": "corrupt-revocation-fail-closed"}
        if log_state is not None:
            for pid, st in log_state.items():
                if bytes(st.get("revoke_digest") or ZERO_DIGEST) != ZERO_DIGEST and pid not in out:
                    out[pid] = {
                        "participant_id": pid,
                        "min_incarnation": int(st.get("revoke_min_incarnation", 1)),
                        "reason": "revocation-row-deleted-tamper-detected",
                    }
        return out

    def verify_participant(
        self,
        participant_id: str,
        incarnation: int | None = None,
        *,
        capacity_class: str | None = None,
        node_pubkey: bytes | None = None,
        now_ms: int | None = None,
        check_attestation: bool = False,
        revision: int | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        _require(is_enabled(self.run_object), D.REFUSED_POLICY, "open admission disabled")
        head_doc, log_state = self.verify_log_integrity(revision=revision)
        rev_row, rev = self._get(self.revoke_suffix(participant_id), revision=revision)
        if log_state is not None:
            st = log_state.get(participant_id)
            if st is not None and bytes(st.get("revoke_digest") or ZERO_DIGEST) != ZERO_DIGEST:
                min_inc = int(st.get("revoke_min_incarnation", 1))
                if rev_row is None:
                    raise DynError(D.REVOKED, "revocation row deleted from store (tamper detected by signed log)")
                if ids.sha256(rev_row.value) != bytes(st["revoke_digest"]):
                    raise DynError(D.REVOKED, "revocation row digest mismatch against signed log")
                if incarnation is None or int(incarnation) >= min_inc:
                    raise DynError(D.REVOKED, "participant revoked in validator-signed log")
        if rev_row is not None:
            try:
                rev_payload = verify_revocation_record(rev_row.value, run_object=self.run_object, participant_id=participant_id)
            except DynError as exc:
                raise DynError(D.REVOKED, f"invalid revocation record (fail-closed): {exc}") from None
            if incarnation is None or int(incarnation) >= int(rev_payload["min_incarnation"]):
                raise DynError(D.REVOKED, f"participant revoked: {rev_payload['reason']}")
        admit_row, _ = self._get(self.admit_suffix(participant_id), revision=rev)
        if admit_row is None:
            raise DynError(D.REFUSED_CAPACITY, "participant has no validator-signed admission record")
        if log_state is not None and head_doc is not None:
            st = log_state.get(participant_id)
            expected_admit = ZERO_DIGEST if st is None else bytes(st.get("admit_digest") or ZERO_DIGEST)
            if expected_admit == ZERO_DIGEST:
                raise DynError(D.REFUSED_DIGEST, "unlogged admission record not committed in validator-signed log")
            if ids.sha256(admit_row.value) != expected_admit:
                raise DynError(D.REFUSED_DIGEST, "admission record rollback or tamper detected against signed log")
        verifier = None
        if check_attestation:
            verifier = self.attestation_verifier
            if verifier is None and bool(self.run_object["open_admission"].get("require_attestation", False)):
                verifier = ValidatorSignedAllowlistVerifier(self)
        payload = verify_admission_record(
            admit_row.value,
            run_object=self.run_object,
            participant_id=participant_id,
            incarnation=incarnation,
            capacity_class=capacity_class,
            node_pubkey=node_pubkey,
            now_ms=now_ms,
            attestation_verifier=verifier,
        )
        return payload, bytes(admit_row.value)

    def is_admitted(
        self,
        participant_id: str,
        incarnation: int | None = None,
        *,
        capacity_class: str | None = None,
        node_pubkey: bytes | None = None,
        now_ms: int | None = None,
        check_attestation: bool = False,
        revision: int | None = None,
    ) -> bool:
        if not is_enabled(self.run_object):
            return False
        try:
            self.verify_participant(
                participant_id,
                incarnation,
                capacity_class=capacity_class,
                node_pubkey=node_pubkey,
                now_ms=now_ms,
                check_attestation=check_attestation,
                revision=revision,
            )
            return True
        except DynError as exc:
            if exc.status == D.RETRY_UNAVAILABLE:
                raise
            return False

    def put_capability_page(self, raw: bytes, participant_id: str, page_index: int):
        return self._put(self.cap_page_suffix(participant_id, page_index), raw)

    def get_capability_page_raw(self, participant_id: str, page_index: int, *, revision: int | None = None) -> bytes | None:
        row, _ = self._get(self.cap_page_suffix(participant_id, page_index), revision=revision)
        return None if row is None else bytes(row.value)


class _RelayRow:
    __slots__ = ("key", "value", "mod_revision", "lease")

    def __init__(self, key: str, value: bytes, mod_revision: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = 0


class RelayOpenAdmissionStore:
    """Adapter implementing ``.get(key)`` over relay ``OpenAdmissionLookup`` RPC.

    The relay returns raw validator-quorum-signed CBOR bytes which
    ``OpenAdmissionStoreReader`` locally verifies against ``RunObject['open_admission']``.
    """

    def __init__(self, rpc_lookup: Callable[[dict[str, Any]], dict[str, Any]], run_object: dict[str, Any], *, cache_ttl_s: float = 2.0):
        from mesh.control import schema as S
        self._rpc_lookup = rpc_lookup
        self._part = S.Partition(str(run_object["run_id"]), "members")
        self._prefix = self._part.prefix
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._cache: dict[str, tuple[float, bytes | None, int]] = {}

    def get(self, key: str, *, revision: int | None = None):
        _ = revision
        now = time.monotonic()
        if self._cache_ttl_s > 0:
            cached = self._cache.get(key)
            if cached is not None and cached[0] > now:
                val, rev = cached[1], cached[2]
                return (None, rev) if val is None else (_RelayRow(key, val, rev), rev)
        suffix = key[len(self._prefix):] if key.startswith(self._prefix) else key
        req: dict[str, Any] = {}
        if suffix.startswith(PREFIX_ADMIT + "/"):
            pid = suffix[len(PREFIX_ADMIT) + 1:]
            req = {"participant_id": pid, "include_allowlist": False}
        elif suffix.startswith(PREFIX_REVOKE + "/"):
            pid = suffix[len(PREFIX_REVOKE) + 1:]
            req = {"participant_id": pid, "include_allowlist": False}
        elif suffix.startswith(PREFIX_CAP_PAGE + "/"):
            rest = suffix[len(PREFIX_CAP_PAGE) + 1:].split("/")
            if len(rest) != 2:
                return None, 0
            req = {"participant_id": rest[0], "page_index": int(rest[1]), "include_allowlist": False}
        elif suffix.startswith("sess/"):
            pid = suffix[len("sess/"):]
            req = {"participant_id": pid, "include_allowlist": False, "include_session": True}
        elif suffix == KEY_ALLOWLIST:
            req = {"participant_id": "", "include_allowlist": True}
        elif suffix == KEY_LOG_HEAD:
            req = {"participant_id": "", "include_allowlist": False, "include_log_head": True}
        elif suffix.startswith(PREFIX_LOG_ENTRY + "/"):
            seq_s = suffix[len(PREFIX_LOG_ENTRY) + 1:]
            try:
                seq_i = int(seq_s)
            except ValueError:
                return None, 0
            entries = self.get_log_entries_after(seq_i - 1, seq_i)
            val = entries.get(seq_i)
            return (None, 1) if val is None else (_RelayRow(key, val, 1), 1)
        else:
            return None, 0
        resp = self._rpc_lookup(req)
        rev = int(resp.get("revision", 1))
        exp = now + self._cache_ttl_s
        pid = req.get("participant_id", "")
        if pid:
            self._cache[self._part.key(f"{PREFIX_ADMIT}/{pid}")] = (exp, resp.get("admit_raw"), rev)
            self._cache[self._part.key(f"{PREFIX_REVOKE}/{pid}")] = (exp, resp.get("revoke_raw"), rev)
            if req.get("page_index") is not None:
                self._cache[self._part.key(f"{PREFIX_CAP_PAGE}/{pid}/{req['page_index']}")] = (exp, resp.get("cap_page_raw"), rev)
            if req.get("include_session"):
                sess_raw = resp.get("sess_raw")
                if sess_raw is not None:
                    # Only cache positive training_entitled sessions so startup polling
                    # observes Heartbeat #2 granting training_entitled immediately.
                    try:
                        from mesh.control import members as _M
                        if _M.SESSION_RECORD.decode(sess_raw).get("training_entitled") is True:
                            self._cache[self._part.key(f"sess/{pid}")] = (exp, sess_raw, rev)
                    except Exception:
                        pass
                return (None, rev) if sess_raw is None else (_RelayRow(key, sess_raw, rev), rev)
        if req.get("include_allowlist"):
            self._cache[self._part.key(KEY_ALLOWLIST)] = (exp, resp.get("allowlist_raw"), rev)
        if "log_head_raw" in resp or req.get("include_log_head"):
            self._cache[self._part.key(KEY_LOG_HEAD)] = (exp, resp.get("log_head_raw"), rev)
        entry = self._cache.get(key)
        val = None if entry is None else entry[1]
        return (None, rev) if val is None else (_RelayRow(key, val, rev), rev)

    def get_log_entries_after(self, after_seq: int, target_seq: int) -> dict[int, bytes]:
        if target_seq <= after_seq:
            return {}
        out: dict[int, bytes] = {}
        cursor = int(after_seq)
        page_size = 64
        while cursor < int(target_seq):
            page_end = min(int(target_seq), cursor + page_size)
            resp = self._rpc_lookup({
                "participant_id": "",
                "include_allowlist": False,
                "include_log_head": True,
                "log_since_seq": cursor,
                "log_max_seq": page_end,
            })
            raw_map = resp.get("log_entries") or {}
            got_any = False
            for k, v in raw_map.items():
                try:
                    si = int(k)
                    out[si] = bytes(v)
                    got_any = True
                except (TypeError, ValueError):
                    continue
            if not got_any:
                break
            cursor = page_end
        return out

    def lookup_grant(
        self,
        participant_id: str,
        incarnation: int,
        *,
        range_id: str | None = None,
        issue_q: str | None = None,
        complete_q: str | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "participant_id": str(participant_id),
            "include_allowlist": False,
            "grant_incarnation": int(incarnation),
        }
        if range_id is not None:
            req["grant_range_id"] = str(range_id)
        if issue_q is not None:
            req["grant_issue_q"] = str(issue_q)
        if complete_q is not None:
            req["grant_complete_q"] = str(complete_q)
        return dict(self._rpc_lookup(req))
