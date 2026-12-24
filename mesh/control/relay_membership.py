"""Validator-quorum dynamic relay admission and removal for running fleets (W6.6).

Admits brand-new relay identities into a running fleet (no pre-sealed relay ids
required after genesis) and cleanly drains/removes departing relays using
validator-quorum-signed, expiring, revocable admission records.

Follows the shared 1k-node contract:
- Sealed at genesis: run parameters + trusted validator key set.
- Policy lives on the validators: max_relays, min_capacity_slots, allow/deny lists,
  revocation, expiry.
- One opaque optional ``attestation_ref`` bytes field reserved for future use
  (unused / non-blocking).
- Every active/draining/gone transition commits through ``mesh.control.relays.Registry``
  and updates the control-signed ``RelaySet`` (``set_seq + 1``) so learners discover
  additions and removals from signed control heads.
"""
from __future__ import annotations

import inspect
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.control import relays as R
from mesh.control import schema as S
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

import re as _re

_SIDECAR_LABEL = _re.compile(r"[a-z0-9-]{1,32}")      # pxp2p/src/parallax_trust.rs: fn label
RELAY_ADMISSION_DOMAIN_PREFIX = b"parallax/relay-admission/v1\x00"
RELAY_PROBE_DOMAIN_PREFIX = b"parallax/relay-probe/v1\x00"
RELAY_AUDIT_DOMAIN_PREFIX = b"parallax/relay-audit/v1\x00"
RELAY_LEAVE_AUTH_DOMAIN_PREFIX = b"parallax/relay-leave-auth/v1\x00"
DEFAULT_MAX_SKEW_MS = 5_000
DEFAULT_PROBE_MAX_AGE_MS = 300_000
DEFAULT_MAX_ADMISSION_WINDOW_MS = 86_400_000  # 24h hard verifier cap (U2)
MAX_AUDIT_TTL_MS = 300_000


@dataclass
class ValidatorRelayPolicy:
    """Trusted validator quorum policy for runtime relay admission/leave."""

    validator_pubkeys: tuple[bytes, ...]
    threshold: int
    max_relays: int = 128
    min_capacity_slots: int = 16
    allow_list: set[bytes] | None = None
    deny_list: set[bytes] = field(default_factory=set)
    revoked_peers: set[bytes] = field(default_factory=set)
    max_skew_ms: int = DEFAULT_MAX_SKEW_MS
    max_window_ms: int = DEFAULT_MAX_ADMISSION_WINDOW_MS

    def __post_init__(self) -> None:
        pubs = tuple(bytes(p) for p in self.validator_pubkeys)
        if not pubs or any(len(p) != 32 for p in pubs):
            raise ValueError("validator_pubkeys must be non-empty 32-byte Ed25519 keys")
        if len(set(pubs)) != len(pubs):
            raise ValueError("validator_pubkeys must be distinct")
        if type(self.threshold) is not int or not 1 <= self.threshold <= len(pubs):
            raise ValueError("threshold must be between 1 and len(validator_pubkeys)")
        if type(self.max_relays) is not int or self.max_relays < 3:
            raise ValueError("max_relays must be >= 3")
        if type(self.min_capacity_slots) is not int or self.min_capacity_slots < 1:
            raise ValueError("min_capacity_slots must be >= 1")
        self.validator_pubkeys = pubs
        self._by_kid = {ids.kid(p): p for p in pubs}
        self.deny_list = {bytes(x) for x in self.deny_list}
        self.revoked_peers = {bytes(x) for x in self.revoked_peers}
        if self.allow_list is not None:
            self.allow_list = {bytes(x) for x in self.allow_list}

    def pubkey_for_kid(self, kid: bytes) -> bytes | None:
        return self._by_kid.get(bytes(kid))


class RotatingValidatorRelayPolicy(ValidatorRelayPolicy):
    """The relay admission policy of a run that seals ``validator_quorum.rotation``: the keys and
    the threshold are those of the newest validator set this process holds
    (``mesh.control.validator_set``), not the sealed ones. A vote of a key that was rotated out
    counts for nothing."""

    chain: object = None

    def pubkey_for_kid(self, kid: bytes) -> bytes | None:
        chain = self.chain
        if chain is None:
            return self._by_kid.get(bytes(kid))
        return chain.current.pubkey_for_kid(bytes(kid))

    @property
    def threshold(self) -> int:
        chain = self.__dict__.get("chain")
        return int(self.__dict__["_threshold0"]) if chain is None else int(chain.current.threshold)

    @threshold.setter
    def threshold(self, value: int) -> None:
        self.__dict__["_threshold0"] = value


def _canonical_admission_body(
    binding: dict,
    relay_record: dict,
    *,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    attestation_ref: bytes | None = None,
) -> dict:
    if action not in ("admit", "leave", "revoke"):
        raise ValueError("action must be admit, leave, or revoke")
    if type(admission_seq) is not int or admission_seq < 1:
        raise ValueError("admission_seq must be a positive integer")
    if (
        type(issued_unix_ms) is not int
        or type(expiry_unix_ms) is not int
        or expiry_unix_ms <= issued_unix_ms
    ):
        raise ValueError("expiry_unix_ms must be > issued_unix_ms")
    body = {
        "v": 1,
        **S.binding_of(binding),
        "action": action,
        "peer_id": bytes(relay_record["peer_id"]),
        "relay_id": str(relay_record["relay_id"]),
        "role_cert_cid": bytes(relay_record["role_cert_cid"]),
        "certificates": [bytes(c) for c in relay_record["certificates"]],
        "operator_id": str(relay_record["operator_id"]),
        "term": int(relay_record["term"]),
        "protocols": [str(p) for p in relay_record["protocols"]],
        "package_digest": bytes(relay_record["package_digest"]),
        "admission_seq": admission_seq,
        "issued_unix_ms": issued_unix_ms,
        "expiry_unix_ms": expiry_unix_ms,
        "capacity_slots": int(relay_record["capacity_slots"]),
        "capacity_bps": int(relay_record["capacity_bps"]),
        "region": str(relay_record["region"]),
        "failure_domain": str(relay_record["failure_domain"]),
        "public_endpoints": list(relay_record["public_endpoints"]),
    }
    if "probe_receipts_cid" in relay_record and relay_record["probe_receipts_cid"] is not None:
        body["probe_receipts_cid"] = bytes(relay_record["probe_receipts_cid"])
    elif action == "admit":
        raise DynError(D.REFUSED_RECEIPT, "admit requires probe_receipts_cid bound into validator signature")
    if attestation_ref is not None:
        if not isinstance(attestation_ref, (bytes, bytearray)):
            raise ValueError("attestation_ref must be opaque bytes or None")
        body["attestation_ref"] = bytes(attestation_ref)
    return body


def sign_relay_admission_record(
    binding: dict,
    relay_record: dict,
    *,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    validator_seeds: Iterable[bytes],
    attestation_ref: bytes | None = None,
) -> bytes:
    """Create a canonical CBOR multi-validator-signed relay admission/leave record."""
    body = _canonical_admission_body(
        binding,
        relay_record,
        action=action,
        admission_seq=admission_seq,
        issued_unix_ms=issued_unix_ms,
        expiry_unix_ms=expiry_unix_ms,
        attestation_ref=attestation_ref,
    )
    body_bytes = cbor.encode(body)
    preimage = RELAY_ADMISSION_DOMAIN_PREFIX + body_bytes
    signatures = []
    seen_kids: set[bytes] = set()
    for seed in validator_seeds:
        sk = SigningKey(bytes(seed))
        pub = bytes(sk.verify_key)
        kid = ids.kid(pub)
        if kid in seen_kids:
            continue
        seen_kids.add(kid)
        sig = bytes(sk.sign(preimage).signature)
        signatures.append({"kid": kid, "sig": sig})
    signatures.sort(key=lambda item: item["kid"])
    return cbor.encode({"v": 1, "body": body_bytes, "signatures": signatures})


def verify_relay_admission_record(
    raw_record: bytes,
    *,
    policy: ValidatorRelayPolicy,
    binding: dict,
    now_ms: int,
    expected_action: str | None = None,
    expected_record: dict | None = None,
) -> dict:
    """Verify validator quorum signatures, run binding, expiry, and policy bounds."""
    try:
        outer = cbor.decode(bytes(raw_record), max_size=65536)
    except (cbor.CanonicalError, TypeError, ValueError) as exc:
        raise DynError(D.BAD_CANONICAL, f"malformed relay admission record: {exc}") from None
    if not isinstance(outer, dict) or set(outer) != {"v", "body", "signatures"} or outer["v"] != 1:
        raise DynError(D.RECORD_REJECTED, "invalid relay admission envelope")
    body_bytes = outer["body"]
    sigs = outer["signatures"]
    if not isinstance(body_bytes, bytes) or not isinstance(sigs, list):
        raise DynError(D.RECORD_REJECTED, "invalid relay admission body/signatures")

    preimage = RELAY_ADMISSION_DOMAIN_PREFIX + body_bytes
    valid_signers: set[bytes] = set()
    for item in sigs:
        if not isinstance(item, dict) or set(item) != {"kid", "sig"}:
            raise DynError(D.RECORD_REJECTED, "invalid signature entry")
        kid = item["kid"]
        sig_bytes = item["sig"]
        if not isinstance(kid, bytes) or not isinstance(sig_bytes, bytes) or len(sig_bytes) != 64:
            raise DynError(D.RECORD_REJECTED, "invalid signature types")
        pub = policy.pubkey_for_kid(kid)
        if pub is None:
            continue
        try:
            VerifyKey(pub).verify(preimage, sig_bytes)
        except BadSignatureError:
            raise DynError(D.BAD_SIGNATURE, "invalid validator signature") from None
        valid_signers.add(kid)

    if len(valid_signers) < policy.threshold:
        raise DynError(
            D.REFUSED_AUTH,
            f"validator quorum unmet: {len(valid_signers)}/{policy.threshold}",
        )

    try:
        body = cbor.decode(body_bytes)
    except cbor.CanonicalError as exc:
        raise DynError(exc.status, "non-canonical relay admission body") from None
    if not isinstance(body, dict):
        raise DynError(D.RECORD_REJECTED, "relay admission body must be map")
    if any(body.get(k) != binding[k] for k in S.binding_of(binding)):
        raise DynError(D.WRONG_RUN, "relay admission binding mismatch")

    action = body.get("action")
    if action not in ("admit", "leave", "revoke"):
        raise DynError(D.RECORD_REJECTED, "invalid relay admission action")
    if expected_action is not None and action != expected_action:
        raise DynError(D.REFUSED_STATE, f"expected action {expected_action}, got {action}")

    issued = body.get("issued_unix_ms")
    expiry = body.get("expiry_unix_ms")
    if type(issued) is not int or type(expiry) is not int or expiry <= issued:
        raise DynError(D.RECORD_REJECTED, "invalid relay admission timestamps")
    if (expiry - issued) > int(policy.max_window_ms):
        raise DynError(
            D.RECORD_REJECTED,
            f"relay admission window {expiry - issued}ms exceeds cap {policy.max_window_ms}ms",
        )
    if issued > now_ms + policy.max_skew_ms:
        raise DynError(D.NOT_YET_VALID, "relay admission not yet valid")
    if now_ms > expiry + policy.max_skew_ms:
        raise DynError(D.EXPIRED, "relay admission expired")

    peer_id = body.get("peer_id")
    if not isinstance(peer_id, bytes):
        raise DynError(D.RECORD_REJECTED, "invalid peer_id")
    if action == "admit":
        if peer_id in policy.deny_list or peer_id in policy.revoked_peers:
            raise DynError(D.ROLE_DENIED, "relay peer denied or revoked")
        if policy.allow_list is not None and peer_id not in policy.allow_list:
            raise DynError(D.ROLE_DENIED, "relay peer not in allow list")
        if int(body.get("capacity_slots", 0)) < policy.min_capacity_slots:
            raise DynError(D.REFUSED_CAPACITY, "relay capacity_slots below validator minimum")

    if expected_record is not None:
        if (
            expected_record["peer_id"] != peer_id
            or expected_record["relay_id"] != body.get("relay_id")
            or expected_record["role_cert_cid"] != body.get("role_cert_cid")
            or [bytes(c) for c in expected_record["certificates"]] != body.get("certificates")
            or expected_record["operator_id"] != body.get("operator_id")
            or int(expected_record["term"]) != body.get("term")
            or [str(p) for p in expected_record["protocols"]] != body.get("protocols")
            or bytes(expected_record["package_digest"]) != body.get("package_digest")
            or expected_record["capacity_slots"] != body.get("capacity_slots")
            or expected_record["capacity_bps"] != body.get("capacity_bps")
            or expected_record["region"] != body.get("region")
            or expected_record["failure_domain"] != body.get("failure_domain")
            or expected_record["public_endpoints"] != body.get("public_endpoints")
            or (
                action == "admit"
                and (
                    "probe_receipts_cid" not in body
                    or expected_record.get("probe_receipts_cid") != body.get("probe_receipts_cid")
                )
            )
        ):
            raise DynError(D.REFUSED_BINDING, "relay record does not match validator admission record")

    return body


def _parse_tcp_multiaddr(ma: bytes | str) -> tuple[str, int] | None:
    if isinstance(ma, (bytes, bytearray)):
        try:
            from mesh.participant.rpc import multiaddr_hostport
            hp = multiaddr_hostport(bytes(ma))
            host, port_s = hp.rsplit(":", 1)
            return host.strip("[]"), int(port_s)
        except Exception:
            pass
    text = ma.decode("utf-8", errors="ignore") if isinstance(ma, (bytes, bytearray)) else str(ma)
    parts = [p for p in text.split("/") if p]
    if len(parts) >= 4 and parts[0] in ("ip4", "ip6", "dns4", "dns") and parts[2] == "tcp":
        try:
            return parts[1], int(parts[3])
        except ValueError:
            return None
    return None


def probe_relay_endpoint_single(
    *,
    binding: dict,
    target_peer_id: bytes,
    public_endpoints: list[dict],
    validator_seed: bytes,
    now_ms: int | None = None,
    timeout_s: float = 3.0,
) -> dict:
    """Dial a candidate relay's live endpoints from one validator and sign one probe receipt (T3)."""
    if not public_endpoints:
        raise DynError(D.REFUSED_RECEIPT, "no public endpoints to probe")
    probed_ms = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    measured_ep: bytes | None = None
    measured_rtt_us: int = 0
    serving_uuid: str = ""
    last_err: Exception | None = None
    for ep in public_endpoints:
        ma = ep.get("multiaddr")
        parsed = _parse_tcp_multiaddr(ma)
        if parsed is None:
            continue
        host, port = parsed
        t0 = time.monotonic_ns()
        try:
            if ep.get("service") == "bulk":
                from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc
                from mesh.runtime.backbone import tls as btls
                with btls.make_grpc_channel(f"{host}:{port}") as ch:
                    resp = pb_grpc.BackboneStub(ch).Ping(pb.PingRequest(), timeout=timeout_s)
                    serving_uuid = str(getattr(resp, "serving_uuid", "") or "")
            else:
                with socket.create_connection((host, port), timeout=timeout_s):
                    pass
            elapsed_us = max(1, (time.monotonic_ns() - t0) // 1000)
            measured_ep = bytes(ma) if isinstance(ma, (bytes, bytearray)) else str(ma).encode("utf-8")
            measured_rtt_us = int(elapsed_us)
            break
        except Exception as exc:
            last_err = exc
    if measured_ep is None or measured_rtt_us <= 0:
        raise DynError(D.REFUSED_RECEIPT, f"live relay endpoint probe failed: {last_err}")

    sk = SigningKey(bytes(validator_seed))
    pub = bytes(sk.verify_key)
    kid = ids.kid(pub)
    rbody = {
        "v": 1,
        **S.binding_of(binding),
        "target_peer_id": bytes(target_peer_id),
        "endpoint": measured_ep,
        "rtt_us": measured_rtt_us,
        "probed_unix_ms": probed_ms,
        "serving_uuid": serving_uuid,
        "validator_kid": kid,
    }
    rbody_bytes = cbor.encode(rbody)
    sig = bytes(sk.sign(RELAY_PROBE_DOMAIN_PREFIX + rbody_bytes).signature)
    return {"body": rbody_bytes, "kid": kid, "sig": sig}


def assemble_probe_evidence(
    *,
    binding: dict,
    target_peer_id: bytes,
    receipts: Iterable[dict],
) -> bytes:
    """Assemble independently signed validator probe receipts into a canonical bundle (T3)."""
    dedup: dict[bytes, dict] = {}
    for item in receipts:
        kid = bytes(item["kid"])
        dedup[kid] = {
            "body": bytes(item["body"]),
            "kid": kid,
            "sig": bytes(item["sig"]),
        }
    ordered = [dedup[k] for k in sorted(dedup)]
    bundle = {
        "v": 1,
        **S.binding_of(binding),
        "target_peer_id": bytes(target_peer_id),
        "receipts": ordered,
    }
    return cbor.encode(bundle)


def sign_relay_admission_vote(
    binding: dict,
    relay_record: dict,
    *,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    validator_seed: bytes,
    attestation_ref: bytes | None = None,
) -> dict:
    """Sign one validator's vote over the canonical relay admission/leave body (T3)."""
    body = _canonical_admission_body(
        binding,
        relay_record,
        action=action,
        admission_seq=admission_seq,
        issued_unix_ms=issued_unix_ms,
        expiry_unix_ms=expiry_unix_ms,
        attestation_ref=attestation_ref,
    )
    body_bytes = cbor.encode(body)
    preimage = RELAY_ADMISSION_DOMAIN_PREFIX + body_bytes
    sk = SigningKey(bytes(validator_seed))
    pub = bytes(sk.verify_key)
    kid = ids.kid(pub)
    sig = bytes(sk.sign(preimage).signature)
    return {"kid": kid, "sig": sig}


def assemble_relay_admission_record(
    binding: dict,
    relay_record: dict,
    *,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    signatures: Iterable[dict],
    attestation_ref: bytes | None = None,
) -> bytes:
    """Assemble independently signed validator votes into one canonical admission record (T3)."""
    body = _canonical_admission_body(
        binding,
        relay_record,
        action=action,
        admission_seq=admission_seq,
        issued_unix_ms=issued_unix_ms,
        expiry_unix_ms=expiry_unix_ms,
        attestation_ref=attestation_ref,
    )
    body_bytes = cbor.encode(body)
    dedup: dict[bytes, dict] = {}
    for item in signatures:
        kid = bytes(item["kid"])
        dedup[kid] = {"kid": kid, "sig": bytes(item["sig"])}
    ordered = [dedup[k] for k in sorted(dedup)]
    return cbor.encode({"v": 1, "body": body_bytes, "signatures": ordered})


def verify_relay_certificates(
    relay_record: dict,
    certificates: Iterable[bytes],
    *,
    root_pubkey: bytes,
    binding: dict,
    now_ms: int,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    testing: bool = False,
) -> dict[bytes, bytes]:
    """Verify every certificate blob matches ``relay_record`` CIDs and chains to ``root_pubkey`` (T4).

    Refuses missing certificates, unreferenced extra blobs, wrong-root or invalid chains,
    wrong-peer/wrong-role/wrong-operator/expired role certs, and CRL-revoked certs.
    Returns ``{cid: raw_bytes}`` for the exact verified certificate closure.
    """
    from mesh.identity.certificates import TrustStore, _validate_body, context_check

    if not isinstance(root_pubkey, (bytes, bytearray)) or len(root_pubkey) != 32:
        raise DynError(D.CERT_INVALID, "valid 32-byte root_pubkey required for relay cert verification")
    if isinstance(relay_record, dict):
        # The fields the value schema leaves open but the relays' native verifier checks on every
        # relay set entry. A record that fails them cannot be served by any relay: once in the
        # signed relay set it stops every relay of the fleet, so it is refused here, before any
        # validator probe or vote and before the commit.
        region, domain = relay_record.get("region"), relay_record.get("failure_domain")
        if type(region) is not str or _SIDECAR_LABEL.fullmatch(region) is None:
            raise DynError(D.RECORD_REJECTED, "relay record region is not a label ([a-z0-9-], 1 to 32 characters)")
        if type(domain) is not str or not domain:
            raise DynError(D.RECORD_REJECTED, "relay record failure_domain is empty")
    if not isinstance(relay_record, dict):
        raise DynError(D.RECORD_REJECTED, "relay_record must be a map")
    peer_id = relay_record.get("peer_id")
    role_cert_cid = relay_record.get("role_cert_cid")
    declared_list = relay_record.get("certificates")
    operator_id = relay_record.get("operator_id")
    if (
        not isinstance(peer_id, (bytes, bytearray))
        or not isinstance(role_cert_cid, (bytes, bytearray))
        or not isinstance(declared_list, list)
        or not declared_list
        or not isinstance(operator_id, str)
        or not operator_id
    ):
        raise DynError(D.CERT_INVALID, "relay_record missing certificate metadata")

    peer_b = bytes(peer_id)
    role_cid_b = bytes(role_cert_cid)
    declared_cids = {bytes(c) for c in declared_list if isinstance(c, (bytes, bytearray)) and len(c) == 36}
    if len(declared_cids) != len(declared_list) or role_cid_b not in declared_cids:
        raise DynError(D.CERT_INVALID, "relay_record certificates list invalid or omits role_cert_cid")

    by_cid: dict[bytes, bytes] = {}
    for blob in certificates or ():
        if not isinstance(blob, (bytes, bytearray)) or not blob or len(blob) > 16384:
            raise DynError(D.CERT_INVALID, "invalid certificate blob in admission request")
        raw = bytes(blob)
        c = ids.cid(raw)
        if c not in declared_cids:
            raise DynError(D.CERT_INVALID, f"unreferenced certificate blob {c.hex()} not listed in relay_record")
        by_cid[c] = raw

    missing = declared_cids - set(by_cid.keys())
    if missing:
        raise DynError(
            D.CERT_INVALID,
            f"missing declared certificate blobs: {', '.join(sorted(m.hex()[:12] for m in missing))}",
        )

    ts = TrustStore([bytes(root_pubkey)], binding=binding, clock=lambda: int(now_ms), testing=testing)
    if crl_env is not None and control_pubkey is not None:
        v_crl = envelope.verify("crl", bytes(crl_env), bytes(control_pubkey), max_size=256 * 1024)
        _validate_body("crl", v_crl.body)
        context_check(v_crl.body, binding)
        for ra in v_crl.body.get("root_assertions", ()):
            ts.verify_root_revocation(ra)
        ts.current_crl = v_crl

    # Identify and verify every operator-cert in the declared closure against root_pubkey.
    op_verified_count = 0
    secondary_roles: list[tuple[bytes, str]] = []
    for c, raw in by_cid.items():
        if c == role_cid_b:
            continue
        try:
            opened = envelope.open_envelope(raw, max_size=8192)
            body = opened["_body"]
        except Exception as exc:
            raise DynError(D.CERT_INVALID, f"malformed certificate envelope {c.hex()[:12]}: {exc}") from exc
        if isinstance(body, dict) and {"caps", "operator_id"} <= body.keys():
            v_op = ts.add_operator(raw)
            if v_op.body.get("operator_id") != operator_id:
                raise DynError(D.CERT_INVALID, "operator-cert operator_id differs from relay_record")
            op_verified_count += 1
        elif isinstance(body, dict) and isinstance(body.get("role"), str):
            secondary_roles.append((raw, str(body["role"])))
        else:
            raise DynError(D.CERT_INVALID, f"unexpected certificate payload {c.hex()[:12]}")

    if op_verified_count < 1:
        raise DynError(D.CERT_INVALID, "relay admission requires a root-signed operator-cert")

    def _verify_role_chain(role_raw: bytes, expected_role: str) -> None:
        if ts.current_crl is not None:
            v_r, _ = ts.verify_role_with_subject(role_raw, handshake_peer_id=peer_b, role=expected_role)
            if v_r.body.get("operator_id") != operator_id:
                raise DynError(D.CERT_INVALID, "role-cert operator_id differs from relay_record")
            return
        env = envelope.open_envelope(role_raw, max_size=8192)
        op_data = ts.operators.get(env["signer_key_id"])
        if op_data is None or len(role_raw) + len(op_data) > 8192:
            raise DynError(D.CERT_INVALID if op_data is None else D.SIZE_LIMIT, "role chain missing/oversized")
        op = ts._root_cert("operator-cert", op_data)
        if "issue-role" not in op.body["caps"]:
            raise DynError(D.ROLE_DENIED, "operator lacks issue-role")
        v_r = envelope.verify("role-cert", role_raw, op.body["subject_pubkey"])
        _validate_body("role-cert", v_r.body)
        ts._live(v_r.body, record=v_r.record)
        if v_r.body["operator_id"] != op.body["operator_id"] or v_r.body["operator_id"] != operator_id:
            raise DynError(D.CERT_INVALID, "role-cert operator_id differs from operator/relay_record")
        subj = v_r.body.get("subject_pubkey")
        if (
            not isinstance(subj, bytes)
            or len(subj) != 32
            or v_r.body["subject_peer_id"] != peer_b
            or peer_b != ids.peer_id(subj)
        ):
            raise DynError(D.CERT_INVALID, "CERT_PEER_MISMATCH")
        if v_r.body["role"] != expected_role or v_r.body["run_id"] not in {"*", binding["run_id"]}:
            raise DynError(D.ROLE_DENIED, "role/run scope")

    # Verify the relay's role-cert chains to the verified operator-cert and matches peer/run/role/operator.
    _verify_role_chain(by_cid[role_cid_b], "relay")
    for raw, r_name in secondary_roles:
        _verify_role_chain(raw, r_name)

    return by_cid


def probe_relay_endpoints(
    *,
    binding: dict,
    target_peer_id: bytes,
    public_endpoints: list[dict],
    validator_seeds: Iterable[bytes],
    now_ms: int | None = None,
    timeout_s: float = 3.0,
) -> bytes:
    """Actively dial a joining relay's listening endpoints and sign real probe receipts (Item 4 / N4)."""
    if not public_endpoints:
        raise DynError(D.REFUSED_RECEIPT, "no public endpoints to probe")
    probed_ms = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    # Probe the first reachable bulk (gRPC Ping) or discovery (TCP connect) endpoint.
    measured_ep: bytes | None = None
    measured_rtt_us: int = 0
    serving_uuid: str = ""
    last_err: Exception | None = None
    for ep in public_endpoints:
        ma = ep.get("multiaddr")
        parsed = _parse_tcp_multiaddr(ma)
        if parsed is None:
            continue
        host, port = parsed
        t0 = time.monotonic_ns()
        try:
            if ep.get("service") == "bulk":
                from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc
                from mesh.runtime.backbone import tls as btls
                with btls.make_grpc_channel(f"{host}:{port}") as ch:
                    resp = pb_grpc.BackboneStub(ch).Ping(pb.PingRequest(), timeout=timeout_s)
                    serving_uuid = str(getattr(resp, "serving_uuid", "") or "")
            else:
                with socket.create_connection((host, port), timeout=timeout_s):
                    pass
            elapsed_us = max(1, (time.monotonic_ns() - t0) // 1000)
            measured_ep = bytes(ma) if isinstance(ma, (bytes, bytearray)) else str(ma).encode("utf-8")
            measured_rtt_us = int(elapsed_us)
            break
        except Exception as exc:
            last_err = exc
    if measured_ep is None or measured_rtt_us <= 0:
        raise DynError(D.REFUSED_RECEIPT, f"live relay endpoint probe failed: {last_err}")

    receipts = []
    seen_kids: set[bytes] = set()
    for seed in validator_seeds:
        sk = SigningKey(bytes(seed))
        pub = bytes(sk.verify_key)
        kid = ids.kid(pub)
        if kid in seen_kids:
            continue
        seen_kids.add(kid)
        rbody = {
            "v": 1,
            **S.binding_of(binding),
            "target_peer_id": bytes(target_peer_id),
            "endpoint": measured_ep,
            "rtt_us": measured_rtt_us,
            "probed_unix_ms": probed_ms,
            "serving_uuid": serving_uuid,
            "validator_kid": kid,
        }
        rbody_bytes = cbor.encode(rbody)
        sig = bytes(sk.sign(RELAY_PROBE_DOMAIN_PREFIX + rbody_bytes).signature)
        receipts.append({"body": rbody_bytes, "kid": kid, "sig": sig})
    receipts.sort(key=lambda item: item["kid"])
    bundle = {
        "v": 1,
        **S.binding_of(binding),
        "target_peer_id": bytes(target_peer_id),
        "receipts": receipts,
    }
    return cbor.encode(bundle)


def verify_probe_evidence(
    probe_evidence: bytes | None,
    *,
    policy: ValidatorRelayPolicy,
    binding: dict,
    relay_record: dict,
    now_ms: int,
    max_age_ms: int = DEFAULT_PROBE_MAX_AGE_MS,
) -> dict:
    """Verify real signed probe receipts and exact CID binding to ``relay_record`` (Item 4 / N4)."""
    if not isinstance(probe_evidence, (bytes, bytearray)) or not probe_evidence:
        raise DynError(D.REFUSED_RECEIPT, "missing real probe_evidence bytes")
    raw = bytes(probe_evidence)
    expected_cid = relay_record.get("probe_receipts_cid")
    if not isinstance(expected_cid, (bytes, bytearray)) or ids.cid(raw) != bytes(expected_cid):
        raise DynError(D.REFUSED_RECEIPT, "probe_receipts_cid missing or does not match probe_evidence CID")
    try:
        bundle = cbor.decode(raw, max_size=65536)
    except (cbor.CanonicalError, TypeError, ValueError) as exc:
        raise DynError(D.REFUSED_RECEIPT, f"malformed probe_evidence CBOR: {exc}") from None
    if not isinstance(bundle, dict) or bundle.get("v") != 1:
        raise DynError(D.REFUSED_RECEIPT, "invalid probe_evidence schema")
    if any(bundle.get(k) != binding[k] for k in S.binding_of(binding)):
        raise DynError(D.REFUSED_RECEIPT, "probe_evidence run binding mismatch")
    target_peer = bytes(relay_record["peer_id"])
    if bundle.get("target_peer_id") != target_peer:
        raise DynError(D.REFUSED_RECEIPT, "probe_evidence target_peer_id mismatch")
    receipts = bundle.get("receipts")
    if not isinstance(receipts, list) or not receipts:
        raise DynError(D.REFUSED_RECEIPT, "probe_evidence has no signed receipts")

    declared_eps = {
        bytes(e["multiaddr"]) if isinstance(e.get("multiaddr"), (bytes, bytearray)) else str(e.get("multiaddr", "")).encode("utf-8")
        for e in (relay_record.get("public_endpoints") or ())
    }
    valid_validators: set[bytes] = set()
    decoded_receipts: list[dict] = []
    for item in receipts:
        if not isinstance(item, dict) or set(item) != {"body", "kid", "sig"}:
            raise DynError(D.REFUSED_RECEIPT, "invalid probe receipt entry")
        rbody_bytes = item["body"]
        kid = item["kid"]
        sig = item["sig"]
        if not isinstance(rbody_bytes, bytes) or not isinstance(kid, bytes) or not isinstance(sig, bytes) or len(sig) != 64:
            raise DynError(D.REFUSED_RECEIPT, "invalid probe receipt types")
        pub = policy.pubkey_for_kid(kid)
        if pub is None:
            continue
        try:
            VerifyKey(pub).verify(RELAY_PROBE_DOMAIN_PREFIX + rbody_bytes, sig)
        except BadSignatureError:
            raise DynError(D.REFUSED_RECEIPT, "invalid validator signature on probe receipt") from None
        try:
            rbody = cbor.decode(rbody_bytes)
        except cbor.CanonicalError as exc:
            raise DynError(D.REFUSED_RECEIPT, f"non-canonical probe receipt body: {exc}") from None
        if not isinstance(rbody, dict) or rbody.get("v") != 1:
            raise DynError(D.REFUSED_RECEIPT, "invalid probe receipt body")
        if any(rbody.get(k) != binding[k] for k in S.binding_of(binding)):
            raise DynError(D.REFUSED_RECEIPT, "probe receipt run binding mismatch")
        if rbody.get("target_peer_id") != target_peer or rbody.get("validator_kid") != kid:
            raise DynError(D.REFUSED_RECEIPT, "probe receipt peer/validator mismatch")
        rtt_us = rbody.get("rtt_us")
        probed_ms = rbody.get("probed_unix_ms")
        ep_bytes = rbody.get("endpoint")
        if type(rtt_us) is not int or rtt_us <= 0:
            raise DynError(D.REFUSED_RECEIPT, "probe receipt requires positive rtt_us")
        if type(probed_ms) is not int or probed_ms > now_ms + policy.max_skew_ms or (now_ms - probed_ms) > max_age_ms:
            raise DynError(D.REFUSED_RECEIPT, "probe receipt expired or future timestamp")
        if not isinstance(ep_bytes, bytes) or ep_bytes not in declared_eps:
            raise DynError(D.REFUSED_RECEIPT, "probe receipt endpoint not in relay public_endpoints")
        valid_validators.add(kid)
        decoded_receipts.append(rbody)

    if len(valid_validators) < policy.threshold:
        raise DynError(
            D.REFUSED_RECEIPT,
            f"probe receipt validator quorum unmet: {len(valid_validators)}/{policy.threshold}",
        )
    return {
        "target_peer_id": target_peer,
        "probe_receipts_cid": bytes(expected_cid),
        "receipts": decoded_receipts,
    }


def _record_audit(audit_log, entry: dict) -> dict:
    if audit_log is not None:
        audit_log.append(entry)
        if isinstance(audit_log, list) and len(audit_log) > 256:
            del audit_log[:-256]
    return entry


def sign_relay_audit_request(
    binding: dict,
    *,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    validator_seed: bytes,
) -> bytes:
    """Sign a fresh, run-bound audit request with one validator Ed25519 key (T2)."""
    if type(issued_unix_ms) is not int or type(expiry_unix_ms) is not int or expiry_unix_ms <= issued_unix_ms:
        raise ValueError("expiry_unix_ms must exceed issued_unix_ms")
    body = {
        "v": 1,
        "run_id": str(binding["run_id"]),
        "run_genesis_id": binding["run_genesis_id"],
        "lineage_id": str(binding["lineage_id"]),
        "issued_unix_ms": int(issued_unix_ms),
        "expiry_unix_ms": int(expiry_unix_ms),
    }
    body_bytes = cbor.encode(body)
    sk = SigningKey(bytes(validator_seed))
    pub = bytes(sk.verify_key)
    sig = bytes(sk.sign(RELAY_AUDIT_DOMAIN_PREFIX + body_bytes).signature)
    return cbor.encode({"v": 1, "body": body_bytes, "kid": ids.kid(pub), "sig": sig})


def verify_relay_audit_request(
    raw: bytes | None,
    *,
    policy: ValidatorRelayPolicy,
    binding: dict,
    now_ms: int,
) -> dict:
    """Verify a validator-signed, run-bound, unexpired audit request (T2)."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise DynError(D.REFUSED_AUTH, "missing signed audit request")
    try:
        env = cbor.decode(bytes(raw), max_size=8192)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"invalid audit request CBOR: {exc}") from exc
    if not isinstance(env, dict) or env.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "malformed audit request envelope")
    body_bytes = env.get("body")
    kid = env.get("kid")
    sig = env.get("sig")
    if (
        not isinstance(body_bytes, (bytes, bytearray))
        or not isinstance(kid, (bytes, bytearray))
        or not isinstance(sig, (bytes, bytearray))
        or len(sig) != 64
    ):
        raise DynError(D.RECORD_REJECTED, "malformed audit request fields")
    pub = policy.pubkey_for_kid(bytes(kid))
    if pub is None:
        raise DynError(D.CERT_INVALID, "audit caller is not a sealed validator")
    try:
        VerifyKey(pub).verify(RELAY_AUDIT_DOMAIN_PREFIX + bytes(body_bytes), bytes(sig))
    except BadSignatureError as exc:
        raise DynError(D.CERT_INVALID, "invalid audit request signature") from exc
    try:
        body = cbor.decode(bytes(body_bytes), max_size=4096)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"invalid audit request body: {exc}") from exc
    if not isinstance(body, dict) or body.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "malformed audit request body")
    if (
        body.get("run_id") != str(binding["run_id"])
        or body.get("run_genesis_id") != binding["run_genesis_id"]
        or body.get("lineage_id") != str(binding["lineage_id"])
    ):
        raise DynError(D.WRONG_RUN, "audit request run binding mismatch")
    issued = body.get("issued_unix_ms")
    expiry = body.get("expiry_unix_ms")
    if (
        type(issued) is not int
        or type(expiry) is not int
        or expiry <= issued
        or (expiry - issued) > MAX_AUDIT_TTL_MS
    ):
        raise DynError(D.RECORD_REJECTED, "invalid audit request validity window")
    if issued > int(now_ms) + policy.max_skew_ms:
        raise DynError(D.REFUSED_AUTH, "audit request issued in the future")
    if int(now_ms) >= expiry:
        raise DynError(D.EXPIRED, "audit request expired")
    return body


def sign_relay_leave_auth(
    binding: dict,
    relay_record: dict,
    *,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    signer_seed: bytes,
) -> bytes:
    """Sign caller authorization for a relay planned leave (relay key) or revoke (operator/quorum key) (U2)."""
    if action not in ("leave", "revoke"):
        raise ValueError(f"invalid leave auth action {action!r}")
    if type(admission_seq) is not int or admission_seq < 1:
        raise ValueError("admission_seq must be a positive integer")
    if (
        type(issued_unix_ms) is not int
        or type(expiry_unix_ms) is not int
        or expiry_unix_ms <= issued_unix_ms
    ):
        raise ValueError("expiry_unix_ms must exceed issued_unix_ms")
    body = {
        "v": 1,
        **S.binding_of(binding),
        "action": str(action),
        "peer_id": bytes(relay_record["peer_id"]),
        "relay_id": str(relay_record["relay_id"]),
        "term": int(relay_record["term"]),
        "admission_seq": int(admission_seq),
        "issued_unix_ms": int(issued_unix_ms),
        "expiry_unix_ms": int(expiry_unix_ms),
    }
    body_bytes = cbor.encode(body)
    sk = SigningKey(bytes(signer_seed))
    pub = bytes(sk.verify_key)
    sig = bytes(sk.sign(RELAY_LEAVE_AUTH_DOMAIN_PREFIX + body_bytes).signature)
    return cbor.encode({"v": 1, "body": body_bytes, "kid": ids.kid(pub), "sig": sig})


def verify_relay_leave_auth(
    raw: bytes | None,
    *,
    relay_record: dict,
    certificates: Iterable[bytes],
    root_pubkey: bytes,
    binding: dict,
    action: str,
    admission_seq: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    now_ms: int,
    max_window_ms: int = 3_600_000,
    max_skew_ms: int = 60_000,
    revoke_authority_pubkeys: Iterable[bytes] = (),
    crl_env: bytes | None = None,
    testing: bool = False,
) -> dict:
    """Verify caller authorization for relay leave or revoke against root-chained certs or revoke authorities (U2).

    - ``action == 'leave'``: MUST be signed by the target relay's own key matching its
      root-chained ``role-cert`` and ``peer_id``.
    - ``action == 'revoke'``: MUST be signed by EITHER the target relay's root-chained
      ``operator-cert`` key (matching ``operator_id``) OR a configured quorum-policy /
      operator revocation authority public key.
    """
    if action not in ("leave", "revoke"):
        raise DynError(D.RECORD_REJECTED, f"invalid leave action {action}")
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise DynError(D.REFUSED_AUTH, "missing signed leave/revoke authorization")
    try:
        env = cbor.decode(bytes(raw), max_size=8192)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"invalid leave auth CBOR: {exc}") from exc
    if not isinstance(env, dict) or set(env) != {"v", "body", "kid", "sig"} or env.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "malformed leave auth envelope")
    body_bytes = env.get("body")
    kid = env.get("kid")
    sig = env.get("sig")
    if (
        not isinstance(body_bytes, (bytes, bytearray))
        or not isinstance(kid, (bytes, bytearray))
        or not isinstance(sig, (bytes, bytearray))
        or len(sig) != 64
    ):
        raise DynError(D.RECORD_REJECTED, "malformed leave auth fields")

    # Build allowed signer public keys based on action.
    allowed_pubs: dict[bytes, bytes] = {}
    cert_list = [bytes(c) for c in (certificates or ())]
    if action == "leave":
        # Relay self-leave requires a valid root-chained cert chain for the target relay.
        verify_relay_certificates(
            relay_record,
            cert_list,
            root_pubkey=bytes(root_pubkey),
            binding=binding,
            now_ms=int(now_ms),
            crl_env=crl_env,
            testing=testing,
        )
        rc_cid = bytes(relay_record["role_cert_cid"])
        by_cid = {ids.cid(c): c for c in cert_list}
        role_raw = by_cid.get(rc_cid)
        if role_raw is None:
            raise DynError(D.CERT_INVALID, "role-cert missing for relay leave auth")
        role_body = envelope.open_envelope(role_raw)["_body"]
        relay_pub = bytes(role_body["subject_pubkey"])
        if ids.peer_id(relay_pub) != bytes(relay_record["peer_id"]):
            raise DynError(D.CERT_INVALID, "role-cert subject_pubkey does not match peer_id")
        allowed_pubs[ids.kid(relay_pub)] = relay_pub
    else:
        # Revoke: allow configured quorum-policy / root / operator authority keys AND the relay's root-chained operator-cert.
        for pub in revoke_authority_pubkeys:
            pb = bytes(pub)
            if len(pb) == 32:
                allowed_pubs[ids.kid(pb)] = pb
        if cert_list:
            from mesh.identity.certificates import TrustStore as _TrustStore

            ts = _TrustStore([bytes(root_pubkey)], binding=binding, clock=lambda: int(now_ms), testing=testing)
            for c in cert_list:
                try:
                    opened = envelope.open_envelope(c)
                    ob = opened["_body"]
                    if not (isinstance(ob, dict) and {"caps", "operator_id"} <= ob.keys()):
                        continue
                    if str(ob.get("operator_id", "")) != str(relay_record["operator_id"]):
                        continue
                    v_op = ts.add_operator(c)
                    op_pub = bytes(v_op.body["subject_pubkey"])
                    allowed_pubs[ids.kid(op_pub)] = op_pub
                except Exception:
                    continue

    signer_pub = allowed_pubs.get(bytes(kid))
    if signer_pub is None:
        raise DynError(
            D.REFUSED_AUTH,
            f"leave/revoke signer key is not authorized for action={action}",
        )
    try:
        VerifyKey(signer_pub).verify(RELAY_LEAVE_AUTH_DOMAIN_PREFIX + bytes(body_bytes), bytes(sig))
    except BadSignatureError as exc:
        raise DynError(D.BAD_SIGNATURE, "invalid leave/revoke authorization signature") from exc

    try:
        body = cbor.decode(bytes(body_bytes), max_size=4096)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"invalid leave auth body: {exc}") from exc
    if not isinstance(body, dict) or body.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "malformed leave auth body")
    if any(body.get(k) != binding[k] for k in S.binding_of(binding)):
        raise DynError(D.WRONG_RUN, "leave auth run binding mismatch")
    if (
        body.get("action") != action
        or body.get("peer_id") != bytes(relay_record["peer_id"])
        or body.get("relay_id") != str(relay_record["relay_id"])
        or int(body.get("term", -1)) != int(relay_record["term"])
        or int(body.get("admission_seq", -1)) != int(admission_seq)
        or body.get("issued_unix_ms") != int(issued_unix_ms)
        or body.get("expiry_unix_ms") != int(expiry_unix_ms)
    ):
        raise DynError(D.REFUSED_BINDING, "leave auth payload does not match vote request")

    b_issued = body["issued_unix_ms"]
    b_expiry = body["expiry_unix_ms"]
    if type(b_issued) is not int or type(b_expiry) is not int or b_expiry <= b_issued:
        raise DynError(D.RECORD_REJECTED, "invalid leave auth timestamps")
    if (b_expiry - b_issued) > int(max_window_ms):
        raise DynError(D.RECORD_REJECTED, f"leave auth window {b_expiry - b_issued}ms exceeds cap {max_window_ms}ms")
    if b_issued > int(now_ms) + int(max_skew_ms) or b_issued < int(now_ms) - int(max_skew_ms):
        raise DynError(D.NOT_YET_VALID, "leave auth issued_unix_ms outside validator clock skew")
    if int(now_ms) > b_expiry + int(max_skew_ms):
        raise DynError(D.EXPIRED, "leave auth expired")
    return body


def process_authenticated_relay_admission(
    payload: dict,
    *,
    policy: ValidatorRelayPolicy,
    binding: dict,
    now_ms: int,
    sink,
    commit_fn: Callable,
    root_pubkey: bytes | None = None,
    crl_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    testing: bool = False,
    audit_log=None,
) -> dict:
    """Verify quorum + probe evidence + root-chained certificates BEFORE committing atomically (Item 4 / N6 / T4)."""
    peer_hex = ""
    try:
        if not isinstance(payload, dict):
            raise DynError(D.RECORD_REJECTED, "admission payload must be a map")
        adm_raw = payload.get("record")
        relay_rec = payload.get("relay_record")
        probe_raw = payload.get("probe_evidence")
        certs = payload.get("certificates") or ()
        if not isinstance(adm_raw, (bytes, bytearray)) or not isinstance(relay_rec, dict):
            raise DynError(D.RECORD_REJECTED, "admission payload missing record or relay_record")
        if isinstance(relay_rec.get("peer_id"), (bytes, bytearray)):
            peer_hex = bytes(relay_rec["peer_id"]).hex()

        # 1. Verify validator quorum admission record BEFORE touching sink or store!
        verify_relay_admission_record(
            bytes(adm_raw),
            policy=policy,
            binding=binding,
            now_ms=now_ms,
            expected_action="admit",
            expected_record=relay_rec,
        )
        # 2. Verify real signed probe evidence matching relay_record["probe_receipts_cid"]!
        verify_probe_evidence(
            bytes(probe_raw) if isinstance(probe_raw, (bytes, bytearray)) else None,
            policy=policy,
            binding=binding,
            relay_record=relay_rec,
            now_ms=now_ms,
        )
        # 3. Verify every certificate matches the signed record CIDs and chains to root_pubkey (T4)!
        if root_pubkey is None:
            raise DynError(D.CERT_INVALID, "root_pubkey required to verify relay admission certificates")
        verified_blobs = verify_relay_certificates(
            relay_rec,
            certs,
            root_pubkey=bytes(root_pubkey),
            binding=binding,
            now_ms=now_ms,
            crl_env=crl_env,
            control_pubkey=control_pubkey,
            testing=testing,
        )
        raw_probe = bytes(probe_raw)
        verified_blobs[ids.cid(raw_probe)] = raw_probe

        # 4. Atomic commit (relay record + index + verified cert/probe blobs in ONE etcd txn).
        sig_params = inspect.signature(commit_fn).parameters
        accepts_four = (
            len(sig_params) >= 4
            or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig_params.values())
        )
        if accepts_four:
            outcome, rs_env = commit_fn(relay_rec, bytes(adm_raw), raw_probe, verified_blobs)
        else:
            outcome, rs_env = commit_fn(relay_rec, bytes(adm_raw), raw_probe)
        if not outcome.ok:
            reason = str(getattr(outcome, "detail", "") or getattr(outcome, "status", D.REFUSED_STATE))
            status_name = getattr(outcome.status, "name", str(outcome.status))
            return _record_audit(
                audit_log,
                {
                    "ok": False,
                    "action": "admit",
                    "peer_id_hex": peer_hex,
                    "status": status_name,
                    "reason": reason,
                    "ts_ms": now_ms,
                },
            )
        # 5. Stage verified blobs into local sink ONLY AFTER atomic commit succeeded.
        if sink is not None:
            for c_cid, c_raw in verified_blobs.items():
                sink.put(c_cid, c_raw)
        set_seq = None
        if isinstance(rs_env, (bytes, bytearray)):
            try:
                set_seq = int(envelope.open_envelope(bytes(rs_env))["_body"]["set_seq"])
            except Exception:
                set_seq = None
        res_ok = {
            "ok": True,
            "action": "admit",
            "peer_id_hex": peer_hex,
            "status": "OK",
            "reason": "",
            "ts_ms": now_ms,
        }
        if set_seq is not None:
            res_ok["set_seq"] = set_seq
        return _record_audit(audit_log, res_ok)
    except DynError as exc:
        return _record_audit(
            audit_log,
            {
                "ok": False,
                "action": "admit",
                "peer_id_hex": peer_hex,
                "status": exc.status.name,
                "reason": str(exc),
                "ts_ms": now_ms,
            },
        )
    except Exception as exc:
        return _record_audit(
            audit_log,
            {
                "ok": False,
                "action": "admit",
                "peer_id_hex": peer_hex,
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
                "ts_ms": now_ms,
            },
        )


def process_authenticated_relay_leave(
    payload: dict,
    *,
    policy: ValidatorRelayPolicy,
    binding: dict,
    now_ms: int,
    commit_fn: Callable[[bytes, str, bytes, str], tuple],
    audit_log=None,
) -> dict:
    """Verify validator-quorum leave/revoke record, commit drain+gone, and record outcome/reason (Item 4 / N6)."""
    peer_hex = ""
    try:
        if not isinstance(payload, dict):
            raise DynError(D.RECORD_REJECTED, "leave payload must be a map")
        leave_raw = payload.get("record")
        if not isinstance(leave_raw, (bytes, bytearray)):
            raise DynError(D.RECORD_REJECTED, "leave payload missing record")
        body = verify_relay_admission_record(
            bytes(leave_raw),
            policy=policy,
            binding=binding,
            now_ms=now_ms,
        )
        if body["action"] not in ("leave", "revoke"):
            raise DynError(D.REFUSED_STATE, f"expected leave/revoke action, got {body['action']}")
        peer_id = bytes(payload.get("peer_id") or body["peer_id"])
        peer_hex = peer_id.hex()
        if peer_id != bytes(body["peer_id"]):
            raise DynError(D.REFUSED_BINDING, "leave peer_id does not match signed record")
        leave_id = str(payload.get("leave_id") or f"leave-{peer_hex}-{body['admission_seq']}")
        reason = str(payload.get("reason") or body["action"])
        outcome, rs_env = commit_fn(peer_id, leave_id, bytes(leave_raw), reason)
        if not outcome.ok:
            status_name = getattr(outcome.status, "name", str(outcome.status))
            return _record_audit(
                audit_log,
                {
                    "ok": False,
                    "action": body["action"],
                    "peer_id_hex": peer_hex,
                    "status": status_name,
                    "reason": str(getattr(outcome, "detail", "") or status_name),
                    "ts_ms": now_ms,
                },
            )
        set_seq = None
        if isinstance(rs_env, (bytes, bytearray)):
            try:
                set_seq = int(envelope.open_envelope(bytes(rs_env))["_body"]["set_seq"])
            except Exception:
                set_seq = None
        res_ok = {
            "ok": True,
            "action": body["action"],
            "peer_id_hex": peer_hex,
            "status": "OK",
            "reason": "",
            "ts_ms": now_ms,
        }
        if set_seq is not None:
            res_ok["set_seq"] = set_seq
        return _record_audit(audit_log, res_ok)
    except DynError as exc:
        return _record_audit(
            audit_log,
            {
                "ok": False,
                "action": "leave",
                "peer_id_hex": peer_hex,
                "status": exc.status.name,
                "reason": str(exc),
                "ts_ms": now_ms,
            },
        )
    except Exception as exc:
        return _record_audit(
            audit_log,
            {
                "ok": False,
                "action": "leave",
                "peer_id_hex": peer_hex,
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
                "ts_ms": now_ms,
            },
        )


class DynamicRelayRegistry:
    """Runtime validator-admitted relay membership controller over ``relays.Registry``."""

    def __init__(
        self,
        store,
        run_id: str,
        binding: dict,
        *,
        leader,
        validator_policy: ValidatorRelayPolicy,
        control_seed: bytes | None = None,
        clock: Callable[[], int] | None = None,
        supported_run_versions=(1, 2),
        replay_window: int = 256,
        blob_reader: Callable[[bytes], bytes | None] | None = None,
        enable_eligibility_renewal: bool = False,
        enable_expiry_fencing: bool = False,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.binding = dict(binding)
        self.policy = validator_policy
        self.control_seed = control_seed
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self._partition = S.Partition(run_id, "relays")
        self._blob_reader = blob_reader
        self._enable_eligibility_renewal = bool(enable_eligibility_renewal)
        self._enable_expiry_fencing = bool(enable_expiry_fencing)
        self._emitted_blobs: dict[bytes, bytes] = {}

        def _read_blob(cid: bytes) -> bytes | None:
            if self._blob_reader is not None:
                raw = self._blob_reader(cid)
                if raw is not None and ids.cid(raw) == cid:
                    return bytes(raw)
            row, _ = self.store.get(self._partition.key("cert-blob/" + bytes(cid).hex()))
            if row is not None and row.value and ids.cid(row.value) == cid:
                return bytes(row.value)
            return None

        def _eligibility_updater(r, updated: dict, auth: dict, lease_id: int, extra_puts) -> list[tuple[str, bytes]]:
            """Sealed relay_tier_policy.relay_cert_renewal: at a same-key re-admission where
            ``relays/0/relay-eligibility/<peer>`` already exists, issue a new eligibility source,
            matching projection cursor, and updated ``source-dependency-vector`` declaring the
            new ``role_cert_cid`` while retaining all prior non-replaced genesis/proof entries so
            both ``validate_source_dependencies`` and ``dependency_successor`` pass across Python
            and the native sidecar."""
            from mesh.control import members as M

            peer = bytes(updated["peer_id"])
            suffix = peer.hex()
            elig_key = "relay-eligibility/" + suffix
            cursor_key = "source/relay-eligibility/" + suffix
            old_elig_row = r.get(elig_key)
            if old_elig_row is None:
                return []
            old_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(old_elig_row.value)
            old_dep_cid = bytes(old_elig["dependencies"])
            old_dep_bytes = _read_blob(old_dep_cid)
            if old_dep_bytes is None:
                raise T.Refuse(D.RETRY_UNAVAILABLE, "previous relay eligibility dependency vector unavailable")
            old_deps = cbor.decode(old_dep_bytes)
            S.dependency_vector_bytes(old_deps)

            # Determine operator_cert_cid from verified extra_puts blobs if present, else keep prior.
            new_role_cid = bytes(updated["role_cert_cid"])
            new_op_cid = bytes(old_elig["operator_cert_cid"])
            cert_set = set(updated.get("certificates") or ())
            for extra_suffix, extra_raw in extra_puts:
                if not extra_suffix.startswith("cert-blob/"):
                    continue
                c_cid = ids.cid(extra_raw)
                if c_cid not in cert_set:
                    continue
                try:
                    opened = envelope.open_envelope(extra_raw)
                    obody = opened.get("_body")
                except Exception:
                    continue
                if isinstance(obody, dict) and "caps" in obody and "operator_id" in obody and "subject_peer_id" not in obody:
                    new_op_cid = c_cid

            old_role_cid = bytes(old_elig["role_cert_cid"])
            old_op_cid = bytes(old_elig["operator_cert_cid"])
            new_deps_entries = []
            seen_pairs: set[tuple[bytes, str]] = set()
            role_replaced = False
            op_replaced = False
            for entry in old_deps:
                e_cid, e_rec = bytes(entry["cid"]), str(entry["record"])
                if e_rec == "role-cert" and e_cid == old_role_cid:
                    e_cid = new_role_cid
                    role_replaced = True
                elif e_rec == "operator-cert" and e_cid == old_op_cid:
                    e_cid = new_op_cid
                    op_replaced = True
                pair = (e_cid, e_rec)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    new_deps_entries.append({"cid": e_cid, "record": e_rec})
            if not role_replaced and (new_role_cid, "role-cert") not in seen_pairs:
                seen_pairs.add((new_role_cid, "role-cert"))
                new_deps_entries.append({"cid": new_role_cid, "record": "role-cert"})
            if not op_replaced and (new_op_cid, "operator-cert") not in seen_pairs:
                seen_pairs.add((new_op_cid, "operator-cert"))
                new_deps_entries.append({"cid": new_op_cid, "record": "operator-cert"})
            new_dep_bytes = S.dependency_vector_bytes(cbor.sorted_iarray(new_deps_entries, ("cid",)))
            new_dep_cid = ids.cid(new_dep_bytes)

            new_source_gen = max(int(old_elig["source_generation"]) + 1, int(updated["term"]))
            new_source_rev = max(int(old_elig["source_revision"]) + 1, int(r.revision) + 1)
            new_elig_val = dict(
                v=1,
                binding=old_elig["binding"],
                peer_id=peer,
                pubkey=bytes(auth["pubkey"]),
                role_cert_cid=new_role_cid,
                operator_cert_cid=new_op_cid,
                term=int(updated["term"]),
                lease_id=str(lease_id),
                status="live",
                source_generation=new_source_gen,
                source_revision=new_source_rev,
                dependencies=new_dep_cid,
                fence=bytes(32),
            )
            new_elig_raw = S.RELAY_ELIGIBILITY_SOURCE.encode(new_elig_val)
            self._emitted_blobs[new_dep_cid] = new_dep_bytes
            puts: list[tuple[str, bytes]] = [
                (elig_key, new_elig_raw),
                ("cert-blob/" + new_dep_cid.hex(), new_dep_bytes),
            ]
            old_cursor_row = r.get(cursor_key)
            if old_cursor_row is not None:
                old_cursor = M.PROJECTION_CURSOR.decode(old_cursor_row.value)
                new_cursor_val = dict(
                    old_cursor,
                    term=int(old_cursor["term"]) + 1,
                    source_generation=new_source_gen,
                    source_revision=new_source_rev,
                    source_digest=ids.sha256(new_elig_raw),
                    floor_generation=max(int(old_cursor["floor_generation"]), new_source_gen),
                    dependencies=new_dep_cid,
                )
                puts.append((cursor_key, M.PROJECTION_CURSOR.encode(new_cursor_val)))
            return puts

        def _verify_admission(record: dict, evidence: dict, op_policy) -> bool:
            if not isinstance(op_policy, dict):
                return False
            if "operator_ids" in op_policy:
                allowed_ops = list(op_policy.get("operator_ids") or ())
                if not op_policy.get("third_party_relays", False) and record.get("operator_id") not in allowed_ops:
                    return False
            elif "operators" in op_policy:
                allowed_ops = list(op_policy.get("operators") or ())
                if record.get("operator_id") not in allowed_ops:
                    return False
            min_slots = op_policy.get("min_capacity_slots")
            if isinstance(min_slots, int) and int(record.get("capacity_slots", 0)) < min_slots:
                return False
            if not isinstance(evidence, dict) or "admission_record" not in evidence or "probe_evidence" not in evidence:
                return False
            raw_adm = evidence["admission_record"]
            raw_probe = evidence["probe_evidence"]
            now_ms = int(self.clock())
            try:
                verify_relay_admission_record(
                    raw_adm,
                    policy=self.policy,
                    binding=self.binding,
                    now_ms=now_ms,
                    expected_action="admit",
                    expected_record=record,
                )
                verify_probe_evidence(
                    raw_probe,
                    policy=self.policy,
                    binding=self.binding,
                    relay_record=record,
                    now_ms=now_ms,
                )
            except DynError:
                return False
            active_rows, _ = R._rows(self.store, self._partition)
            active_peers = {r["peer_id"] for r in active_rows if r["status"] == "active"}
            if record["peer_id"] not in active_peers and len(active_peers) >= self.policy.max_relays:
                return False
            return True

        def _verify_finish(old: dict, proof: dict) -> bool:
            if not isinstance(proof, dict):
                return False
            if self._enable_expiry_fencing and "expired_role_cert" in proof:
                raw_cert = proof["expired_role_cert"]
                if not isinstance(raw_cert, (bytes, bytearray)):
                    return False
                raw_cert = bytes(raw_cert)
                if ids.cid(raw_cert) != bytes(old["role_cert_cid"]):
                    return False
                try:
                    opened = envelope.open_envelope(raw_cert)
                    body = opened["_body"]
                except Exception:
                    return False
                if (
                    not isinstance(body, dict)
                    or body.get("role") != "relay"
                    or body.get("subject_peer_id") != old["peer_id"]
                ):
                    return False
                not_after = body.get("not_after_unix_ms")
                return isinstance(not_after, int) and int(self.clock()) >= not_after
            raw_leave = proof.get("leave_record")
            if raw_leave is None:
                return False
            now_ms = int(self.clock())
            try:
                body = verify_relay_admission_record(
                    raw_leave,
                    policy=self.policy,
                    binding=self.binding,
                    now_ms=now_ms,
                )
            except DynError:
                return False
            return body["peer_id"] == old["peer_id"] and body["action"] in ("leave", "revoke")

        self.registry = R.Registry(
            store,
            run_id,
            binding,
            leader=leader,
            verify_admission=_verify_admission,
            verify_finish=_verify_finish,
            replay_window=replay_window,
            supported_run_versions=supported_run_versions,
            eligibility_updater=_eligibility_updater if self._enable_eligibility_renewal else None,
        )

    def _current_set_seq(self) -> int:
        row, _ = self.store.get(self._partition.key("relay-set/index"))
        if row is None:
            return 1
        return int(R.RELAY_INDEX.decode(row.value)["set_seq"])

    def sign_current_relay_set(self) -> bytes | None:
        if self.control_seed is None:
            return None
        seq = self._current_set_seq()
        return R.build_relay_set(self.store, self.run_id, self.binding, self.control_seed, seq)

    def admit_relay(
        self,
        relay_record: dict,
        *,
        admission_record: bytes,
        probe_evidence: bytes | None = None,
        verified_blobs: dict[bytes, bytes] | None = None,
    ):
        """Atomically admit a brand-new relay into the running fleet with verified certs + probe evidence (T3/T4).

        On v2 runs, the joining relay MUST already hold its own live leased ``relay-auth`` /
        ``relay-sess`` rows; the admitting leader never installs fixture authority rows.
        All verified certificate and probe blobs are persisted in the exact same etcd
        transaction as ``relay/<peer>`` and ``relay-set/index``.
        """
        now_ms = int(self.clock())
        body = verify_relay_admission_record(
            admission_record,
            policy=self.policy,
            binding=self.binding,
            now_ms=now_ms,
            expected_action="admit",
            expected_record=relay_record,
        )
        # N4: NEVER invent probe_receipts_cid; require real verified probe_evidence!
        verify_probe_evidence(
            probe_evidence,
            policy=self.policy,
            binding=self.binding,
            relay_record=relay_record,
            now_ms=now_ms,
        )
        record = dict(relay_record)
        extra_puts: list[tuple[str, bytes]] = []
        if verified_blobs:
            for c_cid, c_raw in sorted(verified_blobs.items()):
                extra_puts.append(("cert-blob/" + bytes(c_cid).hex(), bytes(c_raw)))
        evidence = {
            "admission_record": bytes(admission_record),
            "probe_evidence": bytes(probe_evidence),
            "probe_cid": bytes(record["probe_receipts_cid"]),
        }
        out = self.registry.admit(
            record,
            admission_seq=int(body["admission_seq"]),
            evidence=evidence,
            extra_puts=extra_puts,
        )
        if not out.ok:
            return out, None
        if verified_blobs is not None and self._emitted_blobs:
            verified_blobs.update(self._emitted_blobs)
        return out, self.sign_current_relay_set()

    def fence_expired_relay(
        self,
        peer_id: bytes,
        *,
        role_cert_bytes: bytes,
        leave_id: str,
    ):
        """Sealed relay_tier_policy.relay_cert_renewal: drain and mark an expired non-voter relay
        ``gone`` by cryptographic proof that its committed ``role_cert_cid`` has passed
        ``not_after_unix_ms``."""
        if not self._enable_expiry_fencing:
            raise DynError(D.REFUSED_POLICY, "relay_cert_renewal expiry fencing is not sealed")
        raw_cert = bytes(role_cert_bytes)
        opened = envelope.open_envelope(raw_cert)
        body = opened["_body"]
        if (
            not isinstance(body, dict)
            or body.get("role") != "relay"
            or body.get("subject_peer_id") != bytes(peer_id)
            or "not_after_unix_ms" not in body
        ):
            raise DynError(D.CERT_INVALID, "expired role certificate subject/role mismatch")
        now_ms = int(self.clock())
        if now_ms < int(body["not_after_unix_ms"]):
            raise DynError(D.REFUSED_STATE, "relay role certificate has not expired yet")
        drain_out = self.registry.drain(bytes(peer_id), leave_id=leave_id)
        if not drain_out.ok:
            return drain_out, None
        gone_out = self.registry.gone(
            bytes(peer_id),
            leave_id=leave_id,
            proof={"expired_role_cert": raw_cert},
            reason="death",
        )
        if not gone_out.ok:
            return gone_out, None
        return gone_out, self.sign_current_relay_set()

    def remove_relay(
        self,
        peer_id: bytes,
        *,
        leave_id: str,
        leave_record: bytes,
        reason: str = "leave",
    ):
        """Drain and mark a relay gone in a running fleet; return ``(Outcome, signed_relay_set)``."""
        now_ms = int(self.clock())
        body = verify_relay_admission_record(
            leave_record,
            policy=self.policy,
            binding=self.binding,
            now_ms=now_ms,
        )
        if body["peer_id"] != bytes(peer_id) or body["action"] not in ("leave", "revoke"):
            raise DynError(D.REFUSED_BINDING, "leave record does not match target peer/action")
        drain_out = self.registry.drain(bytes(peer_id), leave_id=leave_id)
        if not drain_out.ok:
            return drain_out, None
        gone_out = self.registry.gone(
            bytes(peer_id),
            leave_id=leave_id,
            proof={"leave_record": bytes(leave_record)},
            reason=reason,
        )
        if not gone_out.ok:
            return gone_out, None
        return gone_out, self.sign_current_relay_set()
