"""B3.5 Join proof-of-possession, admission values and retained launch decisions.

Phase 1 is pure identity logic. T-01/T-02 and fence-before-release are Phase 2.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as S
from .certificates import CONTEXT, DAY, JoinCertificate, TrustStore, schema, context_check, digest_check, reject
from .keys import guard_fixture_key
from .signing import AuthContext

JOIN_REQUEST_SCHEMA = {'v': int, **CONTEXT, 'node_pubkey': bytes, 'launch_nonce': bytes, 'launch_generation': int, 'expected_participant_floor': int, 'protocol_version': int, 'package_digest': bytes}
JOIN_REPLY_SCHEMA = {'v': int, **CONTEXT, 'participant_id': str, 'incarnation': int, 'launch_generation': int, 'join_cert': bytes, 'head_cid': bytes, 'composer_base': int, 'composer_count': int, 'term': int}


def _request_schema(b: dict):
    schema(b, JOIN_REQUEST_SCHEMA, {'hw_report': bytes, 'benchmark': bytes, 'evidence': dict})
    if 'evidence' in b:
        # One field table for the original signed bytes. Authorization belongs
        # to the CID-bound policy and abuse's verifier, after common PoP checks.
        from .admission_policy import validate_evidence_shape
        validate_evidence_shape(b['evidence'])
    digest_check(b['node_pubkey'], 'node_pubkey')
    digest_check(b['package_digest'], 'package_digest')
    if len(b['launch_nonce']) != 16 or b['launch_generation'] < 1:
        reject(S.RECORD_REJECTED, 'launch_nonce/generation')
    for field, limit in (('hw_report', 8192), ('benchmark', 4096)):
        if len(b.get(field, b'')) > limit:
            reject(S.RECORD_REJECTED, field+' exceeds limit')


@dataclass(frozen=True)
class JoinAdmission:
    participant_id: str
    node_pubkey: bytes
    token_id: str
    capacity_class: str
    launch_generation: int
    launch_nonce_digest: bytes
    expected_participant_floor: int
    protocol_version: int
    package_digest: bytes


class JoinVerifier:
    def __init__(self, trust_store: TrustStore, *, binding: Mapping[str, str], capacity_classes: set[str]):
        context_check(binding, trust_store.binding)
        self.trust_store = trust_store
        self.binding = dict(binding)
        self.capacity_classes = frozenset(capacity_classes)

    def verify(self, signed_join_request: bytes, signed_join_token: bytes, *, rpc_auth: AuthContext) -> JoinAdmission:
        # B6.5.1 binds both envelope bstrs, including the admission token.
        preimage = cbor.encode({'join_request': signed_join_request, 'join_token': signed_join_token})
        if rpc_auth.payload_digest != ids.sha256(preimage):
            reject(S.PAYLOAD_FORK, 'Join envelopes differ from signed payload digest')
        if len(signed_join_request) > 32*1024:
            reject(S.RECORD_REJECTED, 'JoinRequest exceeds 32 KiB')
        v = envelope.verify('join-request', signed_join_request, rpc_auth.signer_pubkey)
        _request_schema(v.body)
        b = v.body
        if rpc_auth.method != 'Join' or rpc_auth.incarnation != 0:
            reject(S.WRONG_INCARNATION, 'pre-admission Join requires incarnation zero')
        if b['node_pubkey'] != rpc_auth.signer_pubkey or ids.participant_id(b['node_pubkey']) != rpc_auth.participant_id:
            reject(S.CERT_INVALID, 'Join proof of possession identity differs from RpcAuth')
        context_check(b, self.binding)
        context_check(vars(rpc_auth), self.binding)
        if b['protocol_version'] != rpc_auth.protocol_version:
            reject(S.BAD_CANONICAL, 'JoinRequest and RpcAuth protocols differ')
        if b['package_digest'] != rpc_auth.package_digest:
            reject(S.BAD_CANONICAL, 'JoinRequest and RpcAuth packages differ')
        credential = self.trust_store.verify_token(signed_join_token, node_pubkey=b['node_pubkey'], capacity_classes=self.capacity_classes)
        # Hardware and benchmark are opaque advisory bytes, never decision inputs.
        return JoinAdmission(rpc_auth.participant_id, b['node_pubkey'], credential.body['token_id'], credential.body['capacity_class'], b['launch_generation'], ids.sha256(b['launch_nonce']), b['expected_participant_floor'], b['protocol_version'], b['package_digest'])


@dataclass(frozen=True)
class RetainedJoinOutcome:
    launch_generation: int
    launch_nonce_digest: bytes
    reply: bytes


@dataclass(frozen=True)
class JoinDecision:
    action: str
    reply: bytes | None = None


def decide_join(admission: JoinAdmission, retained: RetainedJoinOutcome | None) -> JoinDecision:
    """B3.5.2/rc2: identical retained retries precede the new-operation floor."""
    if retained is not None and admission.launch_generation == retained.launch_generation and admission.launch_nonce_digest == retained.launch_nonce_digest:
        return JoinDecision('RETAINED', retained.reply)
    floor = retained.launch_generation if retained else 0
    if admission.expected_participant_floor != floor:
        reject(S.SUPERSEDED, 'expected participant floor differs from retained floor')
    if retained is None:
        return JoinDecision('ADMIT')
    if admission.launch_generation < retained.launch_generation:
        reject(S.SUPERSEDED, 'lower launch generation')
    if admission.launch_generation == retained.launch_generation:
        if admission.launch_nonce_digest != retained.launch_nonce_digest:
            reject(S.PAYLOAD_FORK, 'same generation, different launch nonce')
        return JoinDecision('RETAINED', retained.reply)
    return JoinDecision('SUPERSEDE')


def build_join_request(seed: bytes, *, run_genesis_id: str, run_id: str, lineage_id: str, launch_generation: int, launch_nonce: bytes, expected_participant_floor: int, protocol_version: int, package_digest: bytes, hw_report: bytes | None = None, benchmark: bytes | None = None, evidence: dict | None = None) -> bytes:
    body = dict(v=1, run_genesis_id=run_genesis_id, run_id=run_id, lineage_id=lineage_id, node_pubkey=envelope.pubkey_of_seed(seed), launch_generation=launch_generation, launch_nonce=launch_nonce, expected_participant_floor=expected_participant_floor, protocol_version=protocol_version, package_digest=package_digest)
    for field, value in (('hw_report', hw_report), ('benchmark', benchmark), ('evidence', evidence)):
        if value is not None:
            body[field] = value
    _request_schema(body)
    context_check(body, body)
    result = envelope.sign('join-request', body, seed)
    if len(result) > 32*1024:
        reject(S.RECORD_REJECTED, 'JoinRequest exceeds 32 KiB')
    return result


def build_join_certificate(admission: JoinAdmission, *, run_genesis_id: str, run_id: str, lineage_id: str, incarnation: int, serial: int, issued_unix_ms: int, token_expiry_unix_ms: int, seed: bytes, testing: bool = False, max_lifetime_ms: int = DAY) -> bytes:
    cert = JoinCertificate(run_genesis_id, run_id, lineage_id, serial, admission.participant_id, incarnation, admission.node_pubkey, ids.peer_id(admission.node_pubkey), admission.token_id, admission.capacity_class, issued_unix_ms, issued_unix_ms, min(token_expiry_unix_ms, issued_unix_ms+max_lifetime_ms))
    return cert.sign(seed, testing=testing, max_lifetime_ms=max_lifetime_ms)


def build_join_reply(admission: JoinAdmission, *, run_genesis_id: str, run_id: str, lineage_id: str, incarnation: int, composer_base: int, composer_count: int, term: int, head_cid: bytes, serial: int, issued_unix_ms: int, token_expiry_unix_ms: int, seed: bytes, testing: bool = False, max_lifetime_ms: int = DAY) -> bytes:
    guard_fixture_key(envelope.pubkey_of_seed(seed), 'control-service', testing=testing)
    cert = build_join_certificate(admission, run_genesis_id=run_genesis_id, run_id=run_id, lineage_id=lineage_id, incarnation=incarnation, serial=serial, issued_unix_ms=issued_unix_ms, token_expiry_unix_ms=token_expiry_unix_ms, seed=seed, testing=testing, max_lifetime_ms=max_lifetime_ms)
    b = dict(v=1, run_genesis_id=run_genesis_id, run_id=run_id, lineage_id=lineage_id, participant_id=admission.participant_id, incarnation=incarnation, launch_generation=admission.launch_generation, join_cert=cert, head_cid=head_cid, composer_base=composer_base, composer_count=composer_count, term=term)
    schema(b, JOIN_REPLY_SCHEMA)
    if not ids.is_cid(head_cid) or min(incarnation, composer_count, term, admission.launch_generation) < 1 or composer_base+composer_count > (1 << 64)-1:
        reject(S.RECORD_REJECTED, 'JoinReply allocation')
    return envelope.sign('join-reply', b, seed)
