"""SS-10 admission strategies. R4 contract draft; Stage 1 mounts are separate.

All new settings are committed by the existing PolicyCopy.rate_limits CID.
No default rate, queue limit, capacity class, or probation interval is invented.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Mapping, Protocol

from mesh.control.client import StoreError, StoreUnavailable
from mesh.identity.join import JoinAdmission, JoinVerifier
from mesh.identity.signing import AuthContext
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require_policy(condition, detail):
    if not condition:
        raise DynError(D.REFUSED_POLICY, detail)


def _uint(value, *, zero=False):
    return type(value) is int and (0 if zero else 1) <= value < 1 << 64


@dataclass(frozen=True)
class BucketSpec:
    rate_per_s: int
    burst: int
    max_buckets: int


@dataclass(frozen=True)
class AdmissionSettings:
    policy_name: str
    binding: Mapping[str, str]
    record_cid: bytes
    capacity_class: str
    ipv4_prefix: int
    ipv6_prefix: int
    asn_source: str
    buckets: Mapping[str, BucketSpec]
    queue_bound: int
    capacity: int
    service_time_ms: int
    probation_k: int
    probation_window_s: int
    proven_windows: int
    max_value_bytes: int
    allowed_capacity_classes: frozenset[str]
    arm: str | None = 'vouch-only'
    evidence_required: bool = False
    proven_required: bool = False

    @property
    def probation_ms(self):
        return self.probation_k * self.probation_window_s * 1000

    @classmethod
    def from_policy(cls, run_object: Mapping, policy_copy: Mapping, record: dict):
        """R4-POLICY proposal; caller supplies an accepted RunObject/PolicyCopy.

        This does not accept a self-signed policy as authority. Its CID must
        match the caller's committed PolicyCopy, read at the admission seam.
        """
        required = {f.name for f in fields(cls)} - {
            'policy_name', 'binding', 'record_cid', 'max_value_bytes', 'allowed_capacity_classes',
            'arm', 'evidence_required', 'proven_required'}
        required |= {'v', 'run_genesis_id', 'run_id', 'lineage_id'}
        require_policy(type(record) is dict and record.keys() in (required, required | {'arm'}),
                       'R4 policy record fields')
        require_policy(type(record['v']) is int and record['v'] == 1, 'R4 policy version')
        require_policy(run_object.get('admission_policy') in {'token-v1', 'key-bound', 'open-ish', 'vouch-only'}
                       and policy_copy.get('admission_policy') == run_object['admission_policy'],
                       'RunObject/PolicyCopy admission policy')
        binding = {k: run_object.get(k) for k in ('run_genesis_id', 'run_id', 'lineage_id')}
        require_policy(all(ids.is_hex32(v) and record[k] == v for k, v in binding.items()),
                       'R4 policy binding')
        try:
            raw = cbor.encode(record)
        except cbor.CanonicalError as exc:
            raise DynError(D.REFUSED_POLICY, 'noncanonical R4 policy') from exc
        require_policy(len(raw) <= run_object['limits']['max_value_bytes'], 'R4 record size')
        cid = ids.cid(raw)
        require_policy(cid == policy_copy.get('rate_limits'), 'R4 policy CID')
        if run_object.get('v') == 2:
            require_policy(run_object.get('rate_limits') == cid, 'signed RunObject R4 CID')
        arm = record.get('arm', 'vouch-only')
        require_policy(arm in {'token-v1', 'open-ish', 'vouch-only'}, 'R4 admission arm')
        name = run_object['admission_policy']
        require_policy((name in {'token-v1', 'key-bound'} and arm in {'token-v1', 'vouch-only'})
                       or (name == 'open-ish' and arm in {'open-ish', 'vouch-only'})
                       or (name == 'vouch-only' and arm == 'vouch-only'), 'R4 arm/policy mismatch')
        # Legacy library fixtures omitted arm; authenticated v2 requires it.
        require_policy(run_object.get('v') != 2 or 'arm' in record, 'sealed R4 arm required')
        if run_object.get('v') == 2:
            from mesh.control import schema as S
            S.ADMISSION_POLICY.validate(record)
        require_policy(type(record['capacity_class']) is str
                       and record['capacity_class'] in run_object['allowed_capacity_classes'],
                       'unsealed learner capacity class')
        for name in ('queue_bound', 'capacity', 'service_time_ms', 'probation_k',
                     'probation_window_s', 'proven_windows'):
            require_policy(_uint(record[name]), 'invalid ' + name)
        require_policy(_uint(record['ipv4_prefix'], zero=True) and record['ipv4_prefix'] <= 32
                       and _uint(record['ipv6_prefix'], zero=True) and record['ipv6_prefix'] <= 128,
                       'IP prefix lengths')
        require_policy(type(record['asn_source']) is str and bool(record['asn_source']),
                       'ASN source required')
        require_policy(record['probation_k'] * record['probation_window_s']
                       == run_object['probation_windows'] and _uint(run_object['probation_windows']),
                       'probation total must equal sealed seconds')
        buckets = record['buckets']
        require_policy(type(buckets) is dict and buckets.keys() == {'key', 'ip_prefix', 'asn'},
                       'all three additive dimensions required')
        specs = {}
        for name, value in buckets.items():
            require_policy(type(value) is dict and value.keys() == {'rate_per_s', 'burst', 'max_buckets'}
                           and all(_uint(v) for v in value.values()), 'invalid bucket ' + name)
            specs[name] = BucketSpec(**value)
        # [DECISION] Immutable copies prevent post-validation widening by a caller.
        return cls(run_object['admission_policy'], MappingProxyType(binding), cid,
                   **{k: record[k] for k in required - set(binding) - {'v', 'buckets'}},
                   buckets=MappingProxyType(specs), max_value_bytes=run_object['limits']['max_value_bytes'],
                   allowed_capacity_classes=frozenset(run_object['allowed_capacity_classes']),
                   # v1 R4 fixtures predate the arm field. They never authorize
                   # production open admission (strict v1 RunObject forbids it).
                   arm=arm if 'arm' in record else None,
                   evidence_required='sybil_policy' in run_object or run_object['admission_policy'] == 'vouch-only',
                   proven_required=run_object.get('v') == 2)


class AdmissionPolicy(Protocol):
    name: str

    def verify(self, signed_join_request: bytes, signed_join_token: bytes, *,
               rpc_auth: AuthContext) -> JoinAdmission: ...


@dataclass(frozen=True)
class KeyBoundPolicy:
    verifier: JoinVerifier
    name: str = 'key-bound'

    def verify(self, signed_join_request, signed_join_token, *, rpc_auth):
        return self.verifier.verify(signed_join_request, signed_join_token, rpc_auth=rpc_auth)


class _OpenCredentials:
    """Credential strategy only: JoinVerifier retains every common B3.5 check.

    [DECISION] Reuse B's verifier with this narrow strategy instead of copying
    its signature/schema/binding checks. B must own the eventual strategy mount.
    """
    def __init__(self, settings, signed_join_request, read_revocation, verify_evidence):
        self.settings = settings
        self.binding = settings.binding
        self.signed_join_request = signed_join_request
        self.read_revocation = read_revocation
        self.verify_evidence = verify_evidence

    def verify_token(self, signed_join_token, *, node_pubkey, capacity_classes):
        if signed_join_token != b'':
            raise DynError(D.TOKEN_REJECTED, 'C-RC2-41 open-ish requires empty join_token')
        require_policy(self.settings.capacity_class in capacity_classes, 'learner class not sealed')
        evidence = envelope.open_envelope(self.signed_join_request)['_body'].get('evidence')
        validate_admission_evidence(evidence, self.settings)
        require_policy(not self.settings.evidence_required or callable(self.verify_evidence),
                       'sealed sybil policy requires evidence verifier')
        require_policy(self.settings.arm != 'vouch-only' or callable(self.verify_evidence),
                       'vouch-only requires evidence verifier')
        if callable(self.verify_evidence):
            # C-RC2-46(1): a trusted sealed-arm verifier also runs on the
            # minimal map, so vouch-only cannot bypass its required vouch.
            if self.verify_evidence(evidence, node_pubkey=node_pubkey,
                                    signed_join_request=self.signed_join_request) is not True:
                raise DynError(D.REFUSED_AUTH, 'admission evidence rejected')
        else:
            require_policy(not evidence.keys() - {'v', 'policy_cid'},
                           'T4 evidence verifier not mounted')
        if self.settings.arm == 'vouch-only' and 'vouch' not in evidence:
            raise DynError(D.REFUSED_AUTH, 'vouch-only requires evidence.vouch')
        # C-RC2-41(7): successful reads are authoritative even on retained retries.
        # The T-01 owner must additionally compare this ledger key atomically;
        # a read here alone cannot close a concurrent-revocation race.
        try:
            raw = self.read_revocation(self.binding, node_pubkey)
        except (StoreError, StoreUnavailable) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, 'open-ish revocation ledger unavailable') from exc
        if raw is not None:
            validate_revocation(raw, self.settings, node_pubkey)
            raise DynError(D.REVOKED, 'open-ish key is revoked in R4 ledger')
        token_id = openish_credential_id(self.binding, node_pubkey)
        return SimpleNamespace(body=dict(token_id=token_id,
                                         capacity_class=self.settings.capacity_class))


def openish_credential_id(binding: Mapping, node_pubkey: bytes) -> str:
    """Per-key-per-run identity; source IP, ASN and evidence never mint identities."""
    return ids.sha256(cbor.encode(dict(binding, node_pubkey=node_pubkey)))[:16].hex()


def revocation_suffix(binding: Mapping, node_pubkey: bytes) -> str:
    """[DECISION R4-LEDGER] Proposed members/0 key; no writer is mounted here."""
    return 'admission-revoked/' + openish_credential_id(binding, node_pubkey)


def validate_evidence_shape(evidence):
    """C-RC2-46(1): the signed JoinRequest body has exactly one evidence map.

    T4 authorization remains an explicit verifier seam; merely transporting
    its bytes cannot authorize a join. Vouch-only's trusted verifier requires
    vouch (REFUSED_AUTH); plain open-ish leaves it optional.
    """
    required = {'v', 'policy_cid'}
    puzzle = {'challenge', 'solution', 'relay_role_cert', 'relay_peer_id'}
    if (type(evidence) is not dict or not required <= evidence.keys()
            or not evidence.keys() <= required | {'vouch', 'puzzle'}
            or type(evidence['v']) is not int or evidence['v'] != 1
            or not ids.is_cid(evidence['policy_cid'])):
        raise DynError(D.RECORD_REJECTED, 'R4 evidence fields/version/types')
    if 'vouch' in evidence and (type(evidence['vouch']) is not bytes or not evidence['vouch']):
        raise DynError(D.RECORD_REJECTED, 'R4 evidence.vouch record type')
    if 'puzzle' in evidence:
        piece = evidence['puzzle']
        if (type(piece) is not dict or piece.keys() != puzzle
                or any(type(piece[k]) is not bytes or not piece[k] for k in puzzle)):
            raise DynError(D.RECORD_REJECTED, 'R4 evidence.puzzle fields/types')


def validate_admission_evidence(evidence, settings: AdmissionSettings):
    validate_evidence_shape(evidence)
    require_policy(evidence['policy_cid'] == settings.record_cid, 'R4 evidence policy CID')
    if len(cbor.encode(evidence)) > settings.max_value_bytes:
        raise DynError(D.RECORD_REJECTED, 'R4 evidence size')


def validate_revocation(raw: bytes, settings: AdmissionSettings, node_pubkey: bytes):
    """Validate an immutable R4-LEDGER value returned by a trusted current reader."""
    if type(raw) is not bytes or len(raw) > settings.max_value_bytes:
        raise DynError(D.RECORD_REJECTED, 'R4 revocation record bytes/size')
    row = cbor.decode(raw)
    expected = {'v', *settings.binding, 'node_pubkey_digest', 'credential_id',
                'revoked_unix_ms', 'evidence_cid'}
    if (type(row) is not dict or row.keys() != expected
            or type(row['v']) is not int or row['v'] != 1
            or not _uint(row['revoked_unix_ms'], zero=True)
            or not ids.is_cid(row['evidence_cid'])):
        raise DynError(D.RECORD_REJECTED, 'R4 revocation record fields')
    if (any(row[k] != v for k, v in settings.binding.items())
            or row['node_pubkey_digest'] != ids.sha256(node_pubkey)
            or row['credential_id'] != openish_credential_id(settings.binding, node_pubkey)):
        raise DynError(D.REFUSED_BINDING, 'R4 revocation record binding')


class OpenishPolicy:
    name = 'open-ish'

    def __init__(self, verifier: JoinVerifier, settings: AdmissionSettings, *,
                 read_revocation: Callable, verify_evidence: Callable | None = None):
        require_policy(callable(read_revocation), 'open-ish requires R4 ledger reader')
        self.verifier = verifier
        self.settings = settings
        self.read_revocation = read_revocation
        self.verify_evidence = verify_evidence

    def verify(self, signed_join_request, signed_join_token, *, rpc_auth):
        # B verifies the ORIGINAL envelope and RpcAuth preimage before the
        # strategy parses evidence. No resigning or field stripping bypasses
        # B's owner-controlled field table or changes signature precedence.
        credentials = _OpenCredentials(self.settings, signed_join_request,
                                       self.read_revocation, self.verify_evidence)
        verifier = JoinVerifier(credentials, binding=self.verifier.binding,
                                capacity_classes=set(self.verifier.capacity_classes))
        return verifier.verify(signed_join_request, signed_join_token, rpc_auth=rpc_auth)


def policy_for(run_object: Mapping, *, verifier: JoinVerifier,
               settings: AdmissionSettings, read_revocation: Callable | None = None,
               verify_evidence: Callable | None = None, puzzle=None) -> AdmissionPolicy:
    """Dispatch by the exact RunObject string; token-v1 keeps Stage 1 behavior."""
    name = run_object.get('admission_policy')
    require_policy(name == settings.policy_name, 'stale admission settings')
    require_policy(all(verifier.binding[k] == v for k, v in settings.binding.items()),
                   'Join verifier binding')
    if puzzle is not None:
        require_policy(puzzle.policy_cid == settings.record_cid, 'T4 policy CID')
        verify_evidence = puzzle.admission_verifier(arm=settings.arm)
    if name in {'token-v1', 'key-bound'}:
        return KeyBoundPolicy(verifier)
    if name in {'open-ish', 'vouch-only'}:
        return OpenishPolicy(verifier, settings, read_revocation=read_revocation,
                             verify_evidence=verify_evidence)
    raise DynError(D.REFUSED_POLICY, 'unknown admission policy')
