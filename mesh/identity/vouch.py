"""T4 operator-vouched identities for the R4 SS-10 policy slot.

This library does not dispatch Join. The caller supplies the RunObject already
authenticated by the accepted head. Uses the shared B1.4 registry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Mapping

from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as S
from .certificates import TrustStore, context_check, digest_check, reject, schema
from .keys import guard_fixture_key


VOUCH_DOMAIN = 'operator-vouch'
VOUCH_SCHEMA = {'v': int, 'serial': int, 'operator_id': str, 'run_id': str,
    'node_pubkey_digest': bytes, 'not_before_unix_ms': int, 'expiry_unix_ms': int}


def require_domain(record: str) -> None:
    if record not in envelope.SIGNED_RECORDS:
        reject(S.REFUSED_AUTH, 'draft B1.4 domain is not integrated: ' + record)


# C-RC2-42.5: one flat RunObject.sybil_policy record. No nested limits/timing maps.
# C-RC2-46.2: the four rate keys are not in this record. R4
# AdmissionPolicyRecord.buckets is the rate source. Readers never fill defaults.
SYBIL_POLICY_FIELDS = {
    'vouch_max_record_bytes': int, 'vouch_max_lifetime_ms': int,
    'puzzle_cost_bits': int, 'puzzle_max_record_bytes': int, 'puzzle_challenge_ttl_ms': int,
    'bucket_capacity': int, 'bucket_per_operator': int,
    'bucket_per_ipv4_prefix': int, 'bucket_per_ipv6_prefix': int,
}
# C-RC2-42.7 fleet defaults for the P-T4 model. They are R4 bucket values,
# not sybil_policy fields. A sybil_policy map that still carries one is UNKNOWN_FIELD.
FLEET_KEY_RATE_PER_S = 4
FLEET_PREFIX_RATE_PER_S = 8
FLEET_ASN_RATE_PER_S = 8
FLEET_BURST = 1
_UINT64_MAX = (1 << 64) - 1


def sybil_policy(run_object: Mapping) -> dict:
    """Read the sealed flat sybil_policy record. Absent maps do not grow defaults."""
    if not isinstance(run_object, Mapping) or 'sybil_policy' not in run_object:
        reject(S.MISSING_FIELD, 'sybil_policy')
    values = run_object['sybil_policy']
    if type(values) is not dict:
        reject(S.RECORD_REJECTED, 'sybil_policy')
    if values.keys() - SYBIL_POLICY_FIELDS.keys():
        reject(S.UNKNOWN_FIELD, 'sybil_policy')
    # Parameter maps have no schema version; reuse the record field checker.
    schema({'v': 1, **values}, {'v': int, **SYBIL_POLICY_FIELDS})
    out = dict(values)
    if (not 0 < out['vouch_max_record_bytes'] <= 16 * 1024
            or not 0 < out['vouch_max_lifetime_ms'] <= 30 * 86_400_000
            or not 0 <= out['puzzle_cost_bits'] <= 256
            or not 0 < out['puzzle_max_record_bytes'] <= 4096
            or not 0 < out['puzzle_challenge_ttl_ms'] <= _UINT64_MAX
            or not 1 <= out['bucket_capacity'] <= 20
            or not 1 <= out['bucket_per_operator'] <= 2
            or not 1 <= out['bucket_per_ipv4_prefix'] <= 2
            or not 1 <= out['bucket_per_ipv6_prefix'] <= 2):
        reject(S.RECORD_REJECTED, 'sybil_policy exceeds B7/B2 or C-RC2-42 bounds')
    return out


@dataclass(frozen=True)
class VouchRecord:
    serial: int
    operator_id: str
    run_id: str
    node_pubkey_digest: bytes
    not_before_unix_ms: int
    expiry_unix_ms: int


class Voucher:
    """Revalidates operator chains and the current CRL on every admission.

    [DECISION] Existing issue-token authority authorizes vouching; roots and
    control-service keys do not directly vouch. No new certificate capability.
    Authorization failures are one REFUSED_AUTH for the open-ish policy; B1
    structural/schema errors retain their precise wire status.
    """
    def __init__(self, trust_store: TrustStore, *, run_object: Mapping):
        context_check(run_object, trust_store.binding)
        policy = sybil_policy(run_object)
        self.max_record_bytes = policy['vouch_max_record_bytes']
        self.max_lifetime_ms = policy['vouch_max_lifetime_ms']
        self.trust_store = trust_store

    def _body(self, b: dict) -> None:
        schema(b, VOUCH_SCHEMA)
        digest_check(b['node_pubkey_digest'], 'node_pubkey_digest')
        if (b['serial'] < 1 or not re.fullmatch('[a-z0-9-]{1,32}', b['operator_id'])
                or (b['run_id'] != '*' and not ids.is_hex32(b['run_id']))
                or not 0 < b['expiry_unix_ms'] - b['not_before_unix_ms'] <= self.max_lifetime_ms):
            reject(S.REFUSED_AUTH, 'vouch identifiers/lifetime')

    def sign(self, record: VouchRecord, operator_seed: bytes) -> bytes:
        require_domain(VOUCH_DOMAIN)
        guard_fixture_key(envelope.pubkey_of_seed(operator_seed), 'operator',
                          testing=self.trust_store.testing)
        body = {'v': 1, **asdict(record)}
        self._body(body)
        return envelope.sign(VOUCH_DOMAIN, body, operator_seed, max_size=self.max_record_bytes)

    def verify(self, data: bytes | None, *, node_pubkey: bytes) -> envelope.Verified:
        require_domain(VOUCH_DOMAIN)
        if not data or self.trust_store.current_crl is None:
            reject(S.REFUSED_AUTH, 'live operator vouch and accepted-head CRL required')

        def resolve(kid: bytes):
            # issuer() alone accepts roots, so require the operator directory.
            if kid not in self.trust_store.operators:
                reject(S.REFUSED_AUTH, 'vouch signer is not a certified operator')
            return self.trust_store.issuer(kid, 'issue-token')

        try:
            v = envelope.verify(VOUCH_DOMAIN, data, resolve, max_size=self.max_record_bytes)
            self._body(v.body)
            operator = self.trust_store.verify_operator(self.trust_store.operators[v.signer_key_id])
            if (v.body['operator_id'] != operator.body['operator_id']
                    or v.body['run_id'] not in ('*', self.trust_store.binding['run_id'])
                    or len(node_pubkey) != 32
                    or v.body['node_pubkey_digest'] != ids.sha256(node_pubkey)):
                reject(S.REFUSED_AUTH, 'vouch subject/operator/run mismatch')
            self.trust_store.receipt_time_live(v.body)
            # Vouch serials occupy the existing issuer-wide cert namespace.
            if self.trust_store.is_revoked(v):
                reject(S.REFUSED_AUTH, 'operator vouch is revoked')
            return v
        except DynError as exc:
            if exc.status in {S.BAD_SIGNATURE, S.CERT_INVALID, S.ROLE_DENIED,
                              S.EXPIRED, S.NOT_YET_VALID, S.REVOKED, S.WRONG_RUN}:
                raise DynError(S.REFUSED_AUTH, 'operator vouch is not authorized') from None
            raise
