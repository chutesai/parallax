"""B2 certificate chains, accepted-head CRL snapshots and peer validation.

TrustStore receives verified effect context from the accepted head. It does not
fetch discovery dependencies or consult a control store. Peer mismatch maps to
CERT_INVALID: CERT_PEER_MISMATCH is prose and has no B6.3 wire integer.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import re
import threading
import time
from typing import Callable, Mapping

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as S
from .keys import guard_fixture_key

DAY = 86_400_000
MAX_JOIN_CERT_LIFETIME_MS = 30 * DAY


def _validate_join_cert_cap(max_lifetime_ms: int) -> int:
    if type(max_lifetime_ms) is not int or not 0 < max_lifetime_ms <= MAX_JOIN_CERT_LIFETIME_MS:
        reject(S.RECORD_REJECTED, 'JoinCertificate max_lifetime_ms out of bounds')
    return max_lifetime_ms
CONTEXT = {'run_genesis_id': str, 'run_id': str, 'lineage_id': str}
COMMON = {'v': int, 'serial': int, 'subject_pubkey': bytes, 'not_before_unix_ms': int, 'not_after_unix_ms': int}
OP_SCHEMA = {**COMMON, 'operator_id': str, 'caps': list}
ROLE_SCHEMA = {**COMMON, 'operator_id': str, 'subject_peer_id': bytes, 'role': str, 'run_id': str}
CONTROL_SCHEMA = {**COMMON, 'lineage_id': str, 'caps': list}
JOIN_SCHEMA = {'v': int, **CONTEXT, 'serial': int, 'participant_id': str, 'incarnation': int, 'node_pubkey': bytes, 'peer_id': bytes, 'token_id': str, 'capacity_class': str, 'issued_unix_ms': int, 'not_before_unix_ms': int, 'expiry_unix_ms': int}
ROOT_SCHEMA = {'v': int, **CONTEXT, 'target_kind': str, 'issuer_kid': bytes, 'serial': int, 'subject_id': str, 'revoked_unix_ms': int}
# C-RC2-9: copied A1 CRL_DOC field table; all fields required.
CRL_SCHEMA = {'v': int, **CONTEXT, 'seq': int, 'time_unix_ms': int, 'revoked': list, 'revoked_tokens': list, 'root_assertions': list}


def reject(status: S, message: str):
    raise DynError(status, message)


def schema(body: dict, required: dict, optional: dict | None = None):
    # Missing fields precede unknown fields, independent of insertion order.
    if required.keys() - body.keys():
        reject(S.MISSING_FIELD, ','.join(sorted(required.keys()-body.keys())))
    envelope.require_fields(body, required, optional)
    for key, value in body.items():
        if type(value) is int and value > (1 << 64)-1:
            reject(S.RECORD_REJECTED, key)


def context_check(body: Mapping, binding: Mapping):
    for key in CONTEXT:
        if not ids.is_hex32(body.get(key)):
            reject(S.RECORD_REJECTED, key)
    if any(body[k] != binding[k] for k in CONTEXT):
        reject(S.WRONG_RUN, 'effect context does not match accepted head')


def digest_check(value: bytes, name: str):
    if len(value) != 32:
        reject(S.RECORD_REJECTED, name+' must be 32 bytes')


def _caps(values: list, allowed: set | None = None):
    if not all(isinstance(v, str) for v in values):
        reject(S.CERT_INVALID, 'capabilities must be text')
    try:
        cbor.check_set(values)
    except cbor.CanonicalError as exc:
        reject(S.RECORD_REJECTED, str(exc))
    if allowed is not None and not set(values) <= allowed:
        reject(S.CERT_INVALID, 'unknown capability')


class _SignedBuilder:
    record: str
    signer_role: str

    def body(self) -> dict:
        return {'v': 1, **asdict(self)}

    def sign(self, seed: bytes, *, testing: bool = False, max_lifetime_ms: int | None = None) -> bytes:
        guard_fixture_key(envelope.pubkey_of_seed(seed), self.signer_role, testing=testing)
        body = self.body()
        if max_lifetime_ms is not None and self.record == 'join-cert':
            _validate_body(self.record, body, join_cert_max_lifetime_ms=max_lifetime_ms)
        else:
            _validate_body(self.record, body)
        if self.record in {'operator-cert', 'control-service-cert'}:
            guard_fixture_key(body['subject_pubkey'], 'operator' if self.record == 'operator-cert' else 'control-service', testing=testing)
        return envelope.sign(self.record, body, seed)


@dataclass(frozen=True)
class OperatorCert(_SignedBuilder):
    serial: int
    operator_id: str
    subject_pubkey: bytes
    caps: tuple[str, ...]
    not_before_unix_ms: int
    not_after_unix_ms: int
    record = 'operator-cert'
    signer_role = 'root'


@dataclass(frozen=True)
class RoleCert(_SignedBuilder):
    serial: int
    operator_id: str
    subject_pubkey: bytes
    subject_peer_id: bytes
    role: str
    run_id: str
    not_before_unix_ms: int
    not_after_unix_ms: int
    record = 'role-cert'
    signer_role = 'operator'


@dataclass(frozen=True)
class ControlServiceCert(_SignedBuilder):
    serial: int
    lineage_id: str
    subject_pubkey: bytes
    caps: tuple[str, ...]
    not_before_unix_ms: int
    not_after_unix_ms: int
    record = 'control-service-cert'
    signer_role = 'root'


@dataclass(frozen=True)
class JoinCertificate(_SignedBuilder):
    run_genesis_id: str
    run_id: str
    lineage_id: str
    serial: int
    participant_id: str
    incarnation: int
    node_pubkey: bytes
    peer_id: bytes
    token_id: str
    capacity_class: str
    issued_unix_ms: int
    not_before_unix_ms: int
    expiry_unix_ms: int
    record = 'join-cert'
    signer_role = 'control-service'


@dataclass(frozen=True)
class RootRevocation(_SignedBuilder):
    run_genesis_id: str
    run_id: str
    lineage_id: str
    target_kind: str
    issuer_kid: bytes
    serial: int
    subject_id: str
    revoked_unix_ms: int
    record = 'root-revocation'
    signer_role = 'root'


@dataclass(frozen=True)
class CRL(_SignedBuilder):
    run_genesis_id: str
    run_id: str
    lineage_id: str
    seq: int
    time_unix_ms: int
    revoked: tuple[dict, ...] = ()
    revoked_tokens: tuple[dict, ...] = ()
    root_assertions: tuple[bytes, ...] = ()
    record = 'crl'
    signer_role = 'control-service'


def _validate_body(record: str, b: dict, *, join_cert_max_lifetime_ms: int = DAY):
    # Builders convert tuples to CBOR's array value model before the same schema pass.
    for key in ('caps', 'revoked', 'revoked_tokens', 'root_assertions'):
        if key in b and isinstance(b[key], tuple):
            b[key] = list(b[key])
    schemas = {'operator-cert': OP_SCHEMA, 'role-cert': ROLE_SCHEMA, 'control-service-cert': CONTROL_SCHEMA, 'join-cert': JOIN_SCHEMA, 'root-revocation': ROOT_SCHEMA, 'crl': CRL_SCHEMA}
    schema(b, schemas[record])
    if 'serial' in b and b['serial'] < 1:
        reject(S.CERT_INVALID, 'serial starts at 1')
    if 'subject_pubkey' in b:
        digest_check(b['subject_pubkey'], 'subject_pubkey')
    if 'operator_id' in b and not re.fullmatch('[a-z0-9-]{1,32}', b['operator_id']):
        reject(S.CERT_INVALID, 'operator_id')
    if record in ('operator-cert', 'control-service-cert', 'role-cert'):
        lifetime = b['not_after_unix_ms']-b['not_before_unix_ms']
        if not 0 < lifetime <= (30 if record == 'role-cert' else 180)*DAY:
            reject(S.CERT_INVALID, 'certificate lifetime')
    if record == 'operator-cert':
        # C-RC2-44 extends OperatorCert v1 only; no new role or token authority.
        _caps(b['caps'], {'issue-role', 'issue-token', 'change-membership', 'provision-registry', 'qualify-owner'})
    if record == 'control-service-cert':
        _caps(b['caps'])
        if not {'sign-head', 'issue-token', 'issue-join-cert'} <= set(b['caps']) or not ids.is_hex32(b['lineage_id']):
            reject(S.CERT_INVALID, 'control-service scope/capabilities')
    if record == 'role-cert':
        if b['role'] not in {'relay', 'control-member', 'head-signer', 'rendezvous'}:
            reject(S.ROLE_DENIED, 'role')
        if b['subject_peer_id'] != ids.peer_id(b['subject_pubkey']):
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        if b['run_id'] != '*' and not ids.is_hex32(b['run_id']):
            reject(S.CERT_INVALID, 'run scope')
    if record in ('join-cert', 'root-revocation', 'crl'):
        for key in CONTEXT:
            if not ids.is_hex32(b[key]):
                reject(S.RECORD_REJECTED, key)
    if record == 'join-cert':
        digest_check(b['node_pubkey'], 'node_pubkey')
        if b['participant_id'] != ids.participant_id(b['node_pubkey']) or b['peer_id'] != ids.peer_id(b['node_pubkey']) or b['incarnation'] < 1:
            reject(S.CERT_INVALID, 'JoinCertificate identity')
        if not ids.is_hex32(b['token_id']) or not b['capacity_class']:
            reject(S.CERT_INVALID, 'token/capacity')
        cap_ms = _validate_join_cert_cap(join_cert_max_lifetime_ms)
        if not b['issued_unix_ms'] <= b['not_before_unix_ms'] < b['expiry_unix_ms'] <= b['issued_unix_ms']+cap_ms:
            reject(S.CERT_INVALID, 'JoinCertificate lifetime')
    if record == 'root-revocation':
        if b['target_kind'] not in {'operator-cert', 'control-service-cert'} or not ids.is_kid(b['issuer_kid']):
            reject(S.RECORD_REJECTED, 'revocation target')
        valid = bool(re.fullmatch('[a-z0-9-]{1,32}', b['subject_id'])) if b['target_kind'] == 'operator-cert' else ids.is_hex32(b['subject_id'])
        if not valid:
            reject(S.RECORD_REJECTED, 'subject_id')
    if record == 'crl':
        if b['seq'] < 1:
            reject(S.RECORD_REJECTED, 'CRL sequence')
        for key, identity in (('revoked', 'serial'), ('revoked_tokens', 'token_id')):
            for row in b[key]:
                if not isinstance(row, dict) or row.keys() != {'issuer_kid', identity, 'revoked_unix_ms'}:
                    reject(S.RECORD_REJECTED, 'CRL entry schema')
                if not ids.is_kid(row['issuer_kid']) or type(row['revoked_unix_ms']) is not int or not 0 <= row['revoked_unix_ms'] <= (1 << 64)-1:
                    reject(S.RECORD_REJECTED, 'CRL entry types')
                if identity == 'serial':
                    if type(row[identity]) is not int or not 1 <= row[identity] <= (1 << 64)-1:
                        reject(S.RECORD_REJECTED, 'CRL serial')
                elif type(row[identity]) is not str:
                    reject(S.RECORD_REJECTED, 'CRL token_id')
            try:
                cbor.check_iarray(b[key], ('issuer_kid', identity))
            except cbor.CanonicalError as exc:
                reject(S.RECORD_REJECTED, str(exc))
        if not all(isinstance(a, bytes) for a in b['root_assertions']):
            reject(S.RECORD_REJECTED, 'root_assertions')


def _synchronized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


@dataclass(frozen=True)
class ProvisionalIdentity(envelope.Verified):
    """Authenticated bootstrap identity only; never a routing authorization."""
    role_certificate: envelope.Verified

    @property
    def role(self) -> str:
        return self.role_certificate.body['role']


class TrustStore:
    def __init__(self, root_pubkeys: list[bytes], *, binding: Mapping[str, str], clock: Callable[[], int] | None = None, max_skew_ms: int = 5000, testing: bool = False, join_cert_max_lifetime_ms: int = DAY):
        if not root_pubkeys or max_skew_ms < 0:
            raise ValueError('roots and nonnegative skew required')
        context_check(binding, binding)
        # External multi-call readers use current_head; direct legacy map access
        # must hold this same reentrant lock. No network/store IO belongs here.
        self.lock = threading.RLock()
        self.binding = dict(binding)
        self.roots = {}
        self.testing = testing
        for pub in root_pubkeys:
            guard_fixture_key(pub, 'root', testing=testing)
            self.roots[ids.kid(pub)] = pub
        self.clock = clock or (lambda: time.time_ns()//1_000_000)
        self.max_skew_ms = max_skew_ms
        self.join_cert_max_lifetime_ms = _validate_join_cert_cap(join_cert_max_lifetime_ms)
        self.operators: dict[bytes, bytes] = {}
        self.controls: dict[bytes, bytes] = {}
        self.current_crl: envelope.Verified | None = None
        self._peers: dict[bytes, envelope.Verified] = {}
        self._issued_serials: dict[tuple[bytes, int], bytes] = {}

    @_synchronized
    def set_join_cert_max_lifetime_ms(self, max_lifetime_ms: int) -> None:
        self.join_cert_max_lifetime_ms = _validate_join_cert_cap(max_lifetime_ms)

    @_synchronized
    def _live(self, b: dict, *, record: str = 'credential'):
        end = b.get('not_after_unix_ms', b.get('expiry_unix_ms'))
        start = b.get('not_before_unix_ms')
        # B2 descriptors carry exactly one end field. The shared receipt helper
        # must not choose the longer of two disagreeing, unvalidated windows.
        if any(type(b[k]) is not int for k in ('not_after_unix_ms', 'expiry_unix_ms') if k in b):
            reject(S.RECORD_REJECTED, 'credential expiry type')
        if ('not_after_unix_ms' in b and 'expiry_unix_ms' in b
                and b['not_after_unix_ms'] != b['expiry_unix_ms']):
            reject(S.RECORD_REJECTED, 'disagreeing credential expiry fields')
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= (1 << 64)-1):
            reject(S.RECORD_REJECTED, 'credential receipt-time window')
        now = self.clock()
        if now < start-self.max_skew_ms:
            reject(S.NOT_YET_VALID, 'credential not yet live')
        if now >= end+self.max_skew_ms:
            subject = ' for ' + b['participant_id'] if record == 'join-cert' else ''
            reject(S.EXPIRED, f'{record} expired{subject} receipt_ms={now} expiry_ms={end} '
                f'max_skew_ms={self.max_skew_ms}')

    @_synchronized
    def _revoked(self, v: envelope.Verified):
        if 'serial' not in v.body:
            reject(S.MISSING_FIELD, 'credential serial')
        if type(v.body['serial']) is not int or not 1 <= v.body['serial'] < 1 << 64:
            reject(S.CERT_INVALID, 'credential serial')
        if self.current_crl is not None:
            self._current_crl_required()
        if self.current_crl and any(r['issuer_kid'] == v.signer_key_id and r['serial'] == v.body['serial'] for r in self.current_crl.body['revoked']):
            if v.signer_key_id in self.roots:
                field = 'operator_id' if v.record == 'operator-cert' else 'lineage_id'
                matching = [envelope.verify('root-revocation', a, self.roots.get).body for a in self.current_crl.body['root_assertions']]
                matching = [a for a in matching if a['issuer_kid'] == v.signer_key_id and a['serial'] == v.body['serial']]
                if not matching or any(a['target_kind'] != v.record or a['subject_id'] != v.body[field] for a in matching):
                    reject(S.RECORD_REJECTED, 'root assertion target disagrees with certificate')
            reject(S.REVOKED, 'certificate serial listed in CRL')

    @_synchronized
    def receipt_time_live(self, body: Mapping) -> None:
        """Check a validated credential at the current receipt clock (B2.3.1).

        Uses the existing half-open window and skew; no authorization is cached.
        Record owners still validate their schema and maximum issued lifetime.
        """
        self._live(body)

    @_synchronized
    def is_revoked(self, verified: envelope.Verified) -> bool:
        """Check an issuer/serial against the accepted-head CRL, never a cache.

        Unknown CRL state refuses; malformed root assertions retain their errors.
        Callers must also revalidate the issuer chain (as verify_role does).
        """
        self._current_crl_required()
        try:
            self._revoked(verified)
        except DynError as exc:
            if exc.status == S.REVOKED:
                return True
            raise
        return False

    @_synchronized
    def _root_cert(self, record: str, data: bytes):
        v = envelope.verify(record, data, self.roots.get, max_size=8192)
        _validate_body(record, v.body)
        guard_fixture_key(v.body['subject_pubkey'], 'operator' if record == 'operator-cert' else 'control-service', testing=self.testing)
        self._live(v.body, record=v.record)
        self._revoked(v)
        if record == 'control-service-cert' and v.body['lineage_id'] != self.binding['lineage_id']:
            reject(S.WRONG_RUN, 'control-service lineage')
        return v

    @_synchronized
    def verify_operator(self, data: bytes):
        return self._root_cert('operator-cert', data)

    @_synchronized
    def verify_control_service(self, data: bytes):
        return self._root_cert('control-service-cert', data)

    @_synchronized
    def verify_provisional_identity(self, peer_record: bytes, role_certificate: bytes, operator_certificate: bytes, *, node_pubkey: bytes, handshake_peer_id: bytes, peer_schema_validator: Callable[[dict], None]):
        """B2.4.3 only: fetched bootstrap bundle, no scope/package/CRL checks.

        Returns verified bytes but never changes peer cache, trust chains or routes.
        Full validate_peer must follow verified dependency closure before adoption.
        """
        if len(node_pubkey) != 32 or ids.peer_id(node_pubkey) != handshake_peer_id:
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        peer = envelope.verify('peer-record', peer_record, node_pubkey, max_size=16*1024)
        peer_schema_validator(peer.body)
        if peer.body['peer_id'] != handshake_peer_id or peer.body['node_pubkey'] != node_pubkey:
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        if len(role_certificate)+len(operator_certificate) > 8192:
            reject(S.SIZE_LIMIT, 'provisional certificate chain')
        op = envelope.verify('operator-cert', operator_certificate, self.roots.get)
        _validate_body('operator-cert', op.body)
        guard_fixture_key(op.body['subject_pubkey'], 'operator', testing=self.testing)
        self._live(op.body, record=op.record)
        if 'issue-role' not in op.body['caps']:
            reject(S.ROLE_DENIED, 'operator lacks issue-role')
        role = envelope.verify('role-cert', role_certificate, op.body['subject_pubkey'])
        _validate_body('role-cert', role.body)
        self._live(role.body, record=role.record)
        if role.body['operator_id'] != op.body['operator_id'] or role.body['subject_pubkey'] != node_pubkey or role.body['subject_peer_id'] != handshake_peer_id:
            reject(S.CERT_INVALID, 'provisional certificate subject/issuer')
        return ProvisionalIdentity(**vars(peer), role_certificate=role)

    @contextmanager
    def current_head(self, crl_cid: bytes, *, is_current: Callable[[], bool]):
        """Serialize a cut and commit local replay state only after its closing check.

        is_current checks the caller's *entire* accepted-head identity and must
        return exactly True. Missing closure is RETRY_UNAVAILABLE, changed cuts
        REFUSED_PREDECESSOR. Propagate both; never downgrade either to a boolean.
        Stage external authorization floors and publish them only after exit.
        Lock order is caller/current-head lock, then TrustStore.lock; callbacks
        must not acquire another reader's lock. This does not install a head.
        """
        with self.lock:
            names = ('operators', 'controls', '_peers', '_issued_serials', 'roots', 'binding')
            maps = tuple(getattr(self, name) for name in names)
            # Verified is frozen only at the attribute level; its decoded body
            # may contain lists/maps. Snapshot before even the opening callback.
            saved, old_crl = deepcopy((maps, self.current_crl))
            def check():
                if self.current_crl is None:
                    reject(S.RETRY_UNAVAILABLE, 'accepted-head CRL unavailable')
                if self.current_crl.record_cid != crl_cid or is_current() is not True:
                    reject(S.REFUSED_PREDECESSOR, 'accepted head changed during trust cut')
                # Recheck after callbacks, which must be pure but can re-enter.
                if self.current_crl is None or self.current_crl.record_cid != crl_cid:
                    reject(S.REFUSED_PREDECESSOR, 'accepted CRL changed in cut callback')
                for cached in (self.current_crl, *self._peers.values()):
                    if cbor.encode(cached.body) != cached.body_bytes:
                        reject(S.CERT_INVALID, 'cached trust body differs from signed bytes')
            try:
                check()
                yield self
                check()
            except BaseException:
                for name, target, previous in zip(names, maps, saved):
                    target.clear()
                    target.update(previous)
                    setattr(self, name, target)
                self.current_crl = old_crl
                raise

    @_synchronized
    def add_operator(self, data: bytes):
        v = self._root_cert('operator-cert', data)
        for old in self.operators.values():
            previous = envelope.verify('operator-cert', old, self.roots.get)
            if previous.body['operator_id'] == v.body['operator_id'] and previous.body['subject_pubkey'] != v.body['subject_pubkey']:
                try:
                    self._live(previous.body, record=previous.record)
                    self._revoked(previous)
                except DynError as exc:
                    if exc.status not in {S.EXPIRED, S.REVOKED}:
                        raise
                else:
                    reject(S.CERT_INVALID, 'ambiguous operator_id')
        self._retain_serial(v)
        self.operators[ids.kid(v.body['subject_pubkey'])] = bytes(data)
        return v

    @_synchronized
    def add_control_service(self, data: bytes):
        v = self._root_cert('control-service-cert', data)
        for old in self.controls.values():
            previous = envelope.verify('control-service-cert', old, self.roots.get)
            if previous.body['lineage_id'] == v.body['lineage_id'] and previous.body['subject_pubkey'] != v.body['subject_pubkey']:
                try:
                    self._live(previous.body, record=previous.record)
                    self._revoked(previous)
                except DynError as exc:
                    if exc.status not in {S.EXPIRED, S.REVOKED}:
                        raise
                else:
                    reject(S.CERT_INVALID, 'ambiguous control-service lineage')
        self._retain_serial(v)
        self.controls[ids.kid(v.body['subject_pubkey'])] = bytes(data)
        return v

    @_synchronized
    def _retain_serial(self, v: envelope.Verified):
        key = (v.signer_key_id, v.body['serial'])
        previous = self._issued_serials.get(key)
        if previous is not None and previous != v.envelope_bytes:
            reject(S.CERT_INVALID, 'issuer reused a certificate serial')
        self._issued_serials[key] = v.envelope_bytes

    @_synchronized
    def issuer(self, signer_kid: bytes, capability: str):
        self._current_crl_required()
        if capability == 'qualify-owner':
            if signer_kid not in self.operators:
                reject(S.CERT_INVALID, 'qualification requires certified operator issuer')
            v = self._root_cert('operator-cert', self.operators[signer_kid])
            if capability not in v.body['caps']:
                reject(S.ROLE_DENIED, 'issuer lacks '+capability)
            return v.body['subject_pubkey']
        for records, record, allowed in (
                (self.operators, 'operator-cert', {'issue-role', 'issue-token', 'change-membership', 'provision-registry'}),
                (self.controls, 'control-service-cert', {'issue-token', 'sign-head', 'issue-join-cert'})):
            if signer_kid in records:
                v = self._root_cert(record, records[signer_kid])
                if capability not in allowed or capability not in v.body['caps']:
                    reject(S.ROLE_DENIED, 'issuer lacks '+capability)
                return v.body['subject_pubkey']
        # B2.1.3 is the sole generic issuer exception: an offline JoinToken
        # signed before the cluster exists. A known certificate always wins,
        # even if its subject is also an image root; never bypass its limits.
        if capability == 'issue-token' and signer_kid in self.roots:
            return self.roots[signer_kid]
        reject(S.CERT_INVALID, 'issuer chain does not end at image root')

    @_synchronized
    def _control(self, signer_kid: bytes, capability: str):
        if signer_kid not in self.controls:
            reject(S.CERT_INVALID, 'control-service chain required')
        # Resolve the certificate even when its subject is also an image root
        # or operator key. Generic issuer precedence must not bypass this chain.
        v = self._root_cert('control-service-cert', self.controls[signer_kid])
        if capability not in v.body['caps']:
            reject(S.ROLE_DENIED, 'issuer lacks '+capability)
        return v.body['subject_pubkey']

    @_synchronized
    def control_service_key(self, lineage_id: str, kid: bytes) -> bytes:
        """Resolve a live, unrevoked sign-head key certified for this lineage.

        Public resolver for accepted-head consumers; certificate validation is
        repeated on every call against receipt time and the installed CRL.
        """
        if lineage_id != self.binding['lineage_id']:
            reject(S.WRONG_RUN, 'control-service lineage')
        # [DECISION] The two-argument head resolver requires sign-head authority,
        # matching the private resolver previously used by head consumers.
        return self._control(kid, 'sign-head')

    @_synchronized
    def current_control_service_key(self, lineage_id: str, kid: bytes) -> bytes:
        """Current-cut resolver; bootstrap control_service_key remains compatible.

        Unknown revocation state refuses. Multi-call consumers must also hold
        current_head so this key and their final effect use one accepted cut.
        """
        self._current_crl_required()
        return self.control_service_key(lineage_id, kid)

    @_synchronized
    def verify_role(self, data: bytes, *, node_pubkey: bytes, handshake_peer_id: bytes, role: str, rendezvous_enabled: bool = False):
        if self.current_crl is None:
            reject(S.CERT_INVALID, 'admission requires accepted-head CRL snapshot')
        env = envelope.open_envelope(data, max_size=8192)
        op_data = self.operators.get(env['signer_key_id'])
        if op_data is None or len(data)+len(op_data) > 8192:
            reject(S.CERT_INVALID if op_data is None else S.SIZE_LIMIT, 'role chain missing/oversized')
        op = self._root_cert('operator-cert', op_data)
        if 'issue-role' not in op.body['caps']:
            reject(S.ROLE_DENIED, 'operator lacks issue-role')
        v = envelope.verify('role-cert', data, op.body['subject_pubkey'])
        _validate_body('role-cert', v.body)
        self._live(v.body, record=v.record)
        self._revoked(v)
        if v.body['operator_id'] != op.body['operator_id']:
            reject(S.CERT_INVALID, 'operator binding')
        if len(node_pubkey) != 32 or v.body['subject_pubkey'] != node_pubkey or v.body['subject_peer_id'] != handshake_peer_id or handshake_peer_id != ids.peer_id(node_pubkey):
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        if v.body['role'] != role or v.body['run_id'] not in {'*', self.binding['run_id']} or (role == 'rendezvous' and not rendezvous_enabled):
            reject(S.ROLE_DENIED, 'role/run scope')
        return v

    @_synchronized
    def verify_role_with_subject(self, data: bytes, *, handshake_peer_id: bytes,
                                 role: str, rendezvous_enabled: bool = False) -> tuple[envelope.Verified, bytes]:
        """Return the subject only after the existing full RoleCert verification.

        The bounded pre-parse is a hint; verify_role authenticates it, the operator
        chain and peer binding, with the same total 8 KiB chain cap.
        """
        hint = envelope.open_envelope(data, max_size=8192)['_body']
        subject = hint.get('subject_pubkey')
        if not isinstance(subject, bytes) or len(subject) != 32:
            reject(S.CERT_INVALID, 'RoleCert subject key')
        verified = self.verify_role(data, node_pubkey=subject,
                                    handshake_peer_id=handshake_peer_id, role=role,
                                    rendezvous_enabled=rendezvous_enabled)
        return verified, verified.body['subject_pubkey']

    @_synchronized
    def _metadata(self, record, data, resolve, *, max_size=None):
        v = envelope.verify_metadata(record, data, resolve, max_size=max_size)
        context_check(v.body, self.binding)
        return v

    @_synchronized
    def _current_crl_required(self):
        if self.current_crl is None:
            reject(S.CERT_INVALID, 'metadata requires accepted-head CRL')
        if cbor.encode(self.current_crl.body) != self.current_crl.body_bytes:
            reject(S.CERT_INVALID, 'CRL body differs from signed bytes')

    @_synchronized
    def verify_qualified_issuer_source(self, data: bytes, *, max_size=None):
        """Certified source bytes, not proof of their current source-row membership."""
        self._current_crl_required()
        v = self._metadata('qualified-issuer-source', data,
                           lambda k: self._control(k, 'sign-head'), max_size=max_size)
        if v.body['crl_cid'] != self.current_crl.record_cid:
            reject(S.REFUSED_PREDECESSOR, 'qualified issuer cites another CRL')
        if v.body['status'] != 'live':
            reject(S.REVOKED, 'qualified issuer source revoked')
        return v

    @_synchronized
    def verify_qualification(self, data: bytes, *, issuer_certificate: bytes,
                             qualified_issuer_source: bytes, max_size=None):
        """Authenticate independent evidence from a narrow certified operator key.

        The caller still proves current accepted source/dependency membership,
        node/operator/ASN independence and hardware qualification in its CAS.
        No containing map, RunObject or head is added to the evidence preimage.
        """
        source = self.verify_qualified_issuer_source(qualified_issuer_source, max_size=max_size)
        op = self.verify_operator(issuer_certificate)
        if self.is_revoked(op) is not False:
            reject(S.REVOKED, 'qualification issuer revoked')
        if 'qualify-owner' not in op.body['caps']:
            reject(S.ROLE_DENIED, 'operator lacks qualify-owner')
        b = source.body
        if (b['issuer_pubkey'] != op.body['subject_pubkey']
                or b['issuer_certificate_cid'] != op.record_cid
                or b['operator_certificate_cid'] != op.record_cid
                or b['operator_id'] != op.body['operator_id']):
            reject(S.CERT_INVALID, 'qualified issuer certificate/source mismatch')
        v = self._metadata('owner-capability-evidence', data, op.body['subject_pubkey'], max_size=max_size)
        if (v.body['issuer_certificate_cid'] != op.record_cid
                or v.body['issuer_operator_id'] != b['operator_id']
                or v.body['issuer_asn'] != b['asn']):
            reject(S.CERT_INVALID, 'qualification issuer identity mismatch')
        self.receipt_time_live(v.body)
        return v

    @_synchronized
    def verify_native_benchmark(self, data: bytes, *, issuer_certificate: bytes,
                                qualified_issuer_source: bytes, expected: dict,
                                max_size=None):
        """Authenticate the qualified issuer and exact independently supplied result.

        Source membership, measurement seals and final member/CAS authorization
        remain with the caller, just as for owner-capability evidence.
        """
        source = self.verify_qualified_issuer_source(qualified_issuer_source, max_size=max_size)
        op = self.verify_operator(issuer_certificate)
        if self.is_revoked(op) is not False:
            reject(S.REVOKED, 'native benchmark issuer revoked')
        if 'qualify-owner' not in op.body['caps']:
            reject(S.ROLE_DENIED, 'operator lacks qualify-owner')
        b = source.body
        if (b['issuer_pubkey'] != op.body['subject_pubkey']
                or b['issuer_certificate_cid'] != op.record_cid
                or b['operator_certificate_cid'] != op.record_cid
                or b['operator_id'] != op.body['operator_id']):
            reject(S.CERT_INVALID, 'native issuer source/certificate mismatch')
        v = self._expected_metadata('native-benchmark-result', data,
            op.body['subject_pubkey'], expected, max_size=max_size)
        if v.body['issuer_certificate_cid'] != op.record_cid:
            reject(S.CERT_INVALID, 'native benchmark certificate differs')
        self.receipt_time_live(v.body)
        return v

    @_synchronized
    def verify_productive_work(self, data: bytes, *, node_pubkey: bytes,
                                join_certificate: bytes, expected: dict, max_size=None):
        """Node-signed measured work metadata; grant/mask/norm/source CAS is external."""
        from mesh.control import schema as C
        C.PRODUCTIVE_WORK_EVIDENCE_V2.validate(expected)
        self.verify_join_certificate(join_certificate, node_pubkey=node_pubkey,
            incarnation=expected['incarnation'], capacity_classes=set(C.PRODUCTION_CLASSES))
        if expected['producer_pubkey'] != node_pubkey:
            reject(S.CERT_INVALID, 'productive work producer differs from joined subject')
        v = self._expected_metadata('productive-work-evidence', data, node_pubkey,
                                    expected, max_size=max_size)
        if self.clock() >= v.body['original_deadline_unix_ms']:
            reject(S.REFUSED_DEADLINE, 'productive work original deadline elapsed')
        return v

    @_synchronized
    def verify_control_metadata(self, record: str, data: bytes, *, elected_signer_kid: bytes,
                                expected: dict, max_size=None):
        """Exact metadata from the certified key selected by the caller's E/L cut.

        Does not establish source membership, a proven window, seed authority or
        page availability. The caller compares every source in its original CAS.
        """
        if record not in {'proven-g-window', 'document-source', 'faa-initial-parent', 'blob-page'}:
            reject(S.RECORD_REJECTED, 'not allocated control-source metadata')
        self._current_crl_required()
        v = self._expected_metadata(record, data, self._control(elected_signer_kid, 'sign-head'),
                                     expected, max_size=max_size)
        if record == 'document-source':
            from mesh.control import schema as C
            C.validate_document_source(v.body)
        if record == 'blob-page' and self.clock() >= v.body['original_deadline_unix_ms']:
            reject(S.REFUSED_DEADLINE, 'page descriptor original deadline elapsed')
        return v

    @_synchronized
    def verify_run_metadata(self, record: str, data: bytes, *, run_object_env: bytes,
                            expected: dict, max_size=None):
        """CPU recipe/health signed by the certified original RunObject key."""
        from mesh.control import schema as C
        if record not in {'cpu-three-step-recipe', 'rollout-health-policy'}:
            reject(S.RECORD_REJECTED, 'not allocated run-signer metadata')
        self._current_crl_required()
        run = envelope.verify('run-object', run_object_env, lambda k: self._control(k, 'sign-head'))
        body = C.RUN_OBJECT_V2.decode(run.body_bytes)
        context_check(body, self.binding)
        v = self._expected_metadata(record, data, run.signer_pubkey, expected, max_size=max_size)
        if record == 'cpu-three-step-recipe':
            C.validate_cpu_recipe(v.body, run_object=body)
        elif v.body['execution_profile'] != body['execution_profile']:
            reject(S.REFUSED_BINDING, 'health policy execution profile differs from run')
        return v

    @_synchronized
    def verify_package_amendment(self, data: bytes, *, run_object_env: bytes,
                                  previous_policy: dict, committed_clock: int, max_size=None):
        """Certified original RunObject signer plus schema's exact package floors.

        Previous policy/source and clock membership must be compared by the
        receiving importer in its original transaction; no PolicyCopy is changed.
        """
        from mesh.control import schema as C
        self._current_crl_required()
        run = envelope.verify('run-object', run_object_env, lambda k: self._control(k, 'sign-head'))
        v = self._metadata('package-amendment', data, run.signer_pubkey, max_size=max_size)
        context_check(C.RUN_OBJECT_V2.decode(run.body_bytes), self.binding)
        C.verify_package_amendment(data, control_service_pubkey=run.signer_pubkey,
            run_object_env=run_object_env, previous_policy=previous_policy, committed_clock=committed_clock)
        return v

    @_synchronized
    def verify_asn_snapshot(self, data: bytes, *, operator_certificate: bytes, max_size=None):
        self._current_crl_required()
        op = self.verify_operator(operator_certificate)
        if self.is_revoked(op) is not False:
            reject(S.REVOKED, 'ASN operator revoked')
        v = self._metadata('admission-asn', data, op.body['subject_pubkey'], max_size=max_size)
        if (v.body['operator_certificate_cid'] != op.record_cid
                or v.body['operator_id'] != op.body['operator_id']):
            reject(S.CERT_INVALID, 'ASN operator certificate binding')
        self.receipt_time_live(v.body)
        return v

    @_synchronized
    def _expected_metadata(self, record, data, resolve, expected, *, max_size=None):
        # Compare every field against the independently authenticated caller cut.
        # A caller's expectations alone never constitute source/lease authority.
        v = self._metadata(record, data, resolve, max_size=max_size)
        envelope.metadata_schema(record).validate(expected)
        if v.body_bytes != cbor.encode(expected):
            reject(S.REFUSED_BINDING, 'signed metadata differs from expected effect')
        return v

    @_synchronized
    def verify_faa_packet(self, data: bytes, *, node_pubkey: bytes, join_certificate: bytes,
                          expected: dict, packet: bytes, bulk_cap: int, max_size=None):
        """Trainer-signed v2 metadata; productive work/source CAS remains FAA-owned."""
        from mesh.control import schema as C
        C.FAA_PACKET_METADATA.validate(expected)
        self.verify_join_certificate(join_certificate, node_pubkey=node_pubkey,
            incarnation=expected['incarnation'], capacity_classes=set(C.PRODUCTION_CLASSES))
        if expected['participant_id'] != ids.participant_id(node_pubkey):
            reject(S.CERT_INVALID, 'FAA packet subject')
        v = self._expected_metadata('faa-packet', data, node_pubkey, expected, max_size=max_size)
        C.validate_faa_blob(v.body, packet, kind='packet', bulk_cap=bulk_cap)
        return v

    @_synchronized
    def verify_faa_state(self, data: bytes, *, elected_signer_kid: bytes,
                         expected: dict, state: bytes, bulk_cap: int, max_size=None):
        """Certified sign-head service selected by the caller's current FAA E/L cut.

        The elected key and every expected field must come from that cut; this
        verifies metadata, not election, durability receipts or a state effect.
        """
        from mesh.control import schema as C
        self._current_crl_required()
        pub = self._control(elected_signer_kid, 'sign-head')
        v = self._expected_metadata('faa-state', data, pub, expected, max_size=max_size)
        C.validate_faa_blob(v.body, state, kind='state', bulk_cap=bulk_cap)
        return v

    @_synchronized
    def verify_native_faa_metadata(self, data, *, elected_signer_kid, expected, run_object_env, run_object_cid):
        """Authenticate the page policy and exact N metadata at the current CRL."""
        from mesh.control import schema as C
        from mesh.control.native_faa_paging import validate
        self._current_crl_required()
        if ids.cid(run_object_env) != run_object_cid:
            reject(S.REFUSED_BINDING, 'native FAA source must pin the accepted RunObject')
        signed = envelope.verify('run-object', run_object_env, lambda kid: self._control(kid, 'sign-head'))
        run = C.RUN_OBJECT_V2.decode(signed.body_bytes)
        context_check(run, self.binding)
        validate(run)
        state = self._expected_metadata('faa-state', data, self._control(elected_signer_kid, 'sign-head'), expected)
        C.FAA_STATE_METADATA.validate(state.body)
        return run, state

    def verify_paged_faa_state(self, data, *, elected_signer_kid, expected, run_object_env,
                               run_object_cid, read_blob, deadline, cancel=None):
        """Verify the original state signature and physical bytes under the accepted signed run."""
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.native_faa_pages import assemble
        from mesh.runtime.fleet_proofs import FaaSnapshot
        budget = ReadBudget(deadline, cancel)
        budget.check()
        if not callable(read_blob):
            reject(S.REFUSED_BINDING, 'native FAA physical store unavailable')
        def authenticate():
            return self.verify_native_faa_metadata(data, elected_signer_kid=elected_signer_kid, expected=expected,
                run_object_env=run_object_env, run_object_cid=run_object_cid)
        run, state = authenticate()
        raw = assemble(state.body, run, read_blob, boundary=budget.check)
        snapshot = FaaSnapshot(state.body['name'], raw)
        if (snapshot.run_id, snapshot.lineage_id, snapshot.version) != (
                run['run_id'], run['lineage_id'], state.body['version']):
            reject(S.REFUSED_BINDING, 'paged FAA codec context differs')
        budget.check()
        # Readback can take long enough for a role or CRL to change.
        _, state = authenticate()
        budget.check()
        return state

    @_synchronized
    def verify_standby_candidate(self, data: bytes, *, node_pubkey: bytes,
                                 join_certificate: bytes, assignment: dict,
                                 expected: dict, max_size=None):
        """v1 candidate-preimage signed by the independently assigned standby.

        Proofguard still checks live assignment/policy, complete state/ranks,
        parent/cut, class/recompute authority and the final candidate CAS.
        """
        from mesh.control import schema as C
        C.ASSIGNMENT_EVIDENCE.validate(assignment)
        C.CANDIDATE_PREIMAGE.validate(expected)
        context_check(assignment, self.binding)
        if (assignment['verifier_pid'] != ids.participant_id(node_pubkey)
                or expected['assignment_cid'] != ids.cid(cbor.encode(assignment))
                or any(expected[k] != assignment[k] for k in ('object_id', 'term', 'policy_cid'))):
            reject(S.REFUSED_BINDING, 'standby assignment differs from candidate')
        joined = self.verify_join_certificate(join_certificate, node_pubkey=node_pubkey,
            incarnation=assignment['verifier_inc'], capacity_classes=set(C.PRODUCTION_CLASSES))
        if joined.body['capacity_class'] != expected['capacity_class']:
            reject(S.ROLE_DENIED, 'standby candidate differs from certified class')
        return self._expected_metadata('candidate-preimage', data, node_pubkey, expected, max_size=max_size)

    @_synchronized
    def verify_join_certificate(self, data: bytes, *, node_pubkey: bytes, incarnation: int, capacity_classes: set[str], fenced: set[tuple[str, int]] = frozenset(), token_expiry_unix_ms: int | None = None, max_lifetime_ms: int | None = None):
        if self.current_crl is None:
            reject(S.CERT_INVALID, 'admission requires accepted-head CRL snapshot')
        env = envelope.open_envelope(data, max_size=8192)
        control = self.controls.get(env['signer_key_id'])
        if control is not None and len(data)+len(control) > 8192:
            reject(S.SIZE_LIMIT, 'JoinCertificate chain exceeds 8 KiB')
        v = envelope.verify('join-cert', data, lambda k: self._control(k, 'issue-join-cert'), max_size=8192)
        cap_ms = self.join_cert_max_lifetime_ms if max_lifetime_ms is None else _validate_join_cert_cap(max_lifetime_ms)
        _validate_body('join-cert', v.body, join_cert_max_lifetime_ms=cap_ms)
        context_check(v.body, self.binding)
        self._live(v.body, record=v.record)
        self._revoked(v)
        if v.body['node_pubkey'] != node_pubkey or v.body['incarnation'] != incarnation:
            reject(S.CERT_INVALID, 'JoinCertificate subject/incarnation')
        if v.body['capacity_class'] not in capacity_classes:
            reject(S.ROLE_DENIED, 'capacity class')
        if (v.body['participant_id'], incarnation) in fenced:
            reject(S.INCARNATION_STALE, 'fenced JoinCertificate')
        if token_expiry_unix_ms is not None and v.body['expiry_unix_ms'] > token_expiry_unix_ms:
            reject(S.CERT_INVALID, 'JoinCertificate exceeds token expiry')
        return v

    @_synchronized
    def verify_token(self, data: bytes, **kwargs):
        from .credentials import verify_token
        return verify_token(data, trust_store=self, **kwargs)

    @_synchronized
    def verify_root_revocation(self, data: bytes):
        v = envelope.verify('root-revocation', data, self.roots.get, max_size=8192)
        _validate_body('root-revocation', v.body)
        context_check(v.body, self.binding)
        if v.body['issuer_kid'] != v.signer_key_id:
            reject(S.RECORD_REJECTED, 'root issuer_kid')
        records = self.operators if v.body['target_kind'] == 'operator-cert' else self.controls
        for cert in records.values():
            target = envelope.verify(v.body['target_kind'], cert, self.roots.get)
            if target.signer_key_id == v.body['issuer_kid'] and target.body['serial'] == v.body['serial']:
                field = 'operator_id' if v.body['target_kind'] == 'operator-cert' else 'lineage_id'
                if target.body[field] != v.body['subject_id']:
                    reject(S.RECORD_REJECTED, 'root revocation subject mismatch')
        return v

    @_synchronized
    def install_crl(self, data: bytes, *, head_time_unix_ms: int):
        v = envelope.verify('crl', data, lambda k: self._control(k, 'sign-head'), max_size=256*1024)
        _validate_body('crl', v.body)
        context_check(v.body, self.binding)
        if abs(v.body['time_unix_ms']-head_time_unix_ms) > self.max_skew_ms:
            reject(S.RECORD_REJECTED, 'CRL time differs from citing head')
        old = self.current_crl
        if old and v.envelope_bytes == old.envelope_bytes:
            return old
        # C-RC2-21: receivers may skip published heads. Equal seq requires the
        # identical envelope (handled above); every greater seq may succeed.
        if old and v.body['seq'] <= old.body['seq']:
            status = S.SEQ_REGRESSION if v.body['seq'] < old.body['seq'] else S.RECORD_REJECTED
            reject(status, 'CRL sequence regression or same-sequence conflict')
        revoked = {(r['issuer_kid'], r['serial']): r['revoked_unix_ms'] for r in v.body['revoked']}
        assertions = set()
        for data in v.body['root_assertions']:
            a = self.verify_root_revocation(data)
            key = (a.body['issuer_kid'], a.body['serial'])
            if revoked.get(key) != a.body['revoked_unix_ms']:
                reject(S.RECORD_REJECTED, 'root assertion absent/mismatched in revoked')
            assertions.add(key)
        # Root-issued certificates can only be revoked with a root assertion.
        if any(k in self.roots and (k, serial) not in assertions for k, serial in revoked):
            reject(S.RECORD_REJECTED, 'root-issued serial lacks root assertion')
        if old:
            for array, identity in (('revoked', 'serial'), ('revoked_tokens', 'token_id')):
                # B2.2.1/B2.3.3: revocation identity excludes its timestamp.
                new_ids = {(r['issuer_kid'], r[identity]) for r in v.body[array]}
                if not {(r['issuer_kid'], r[identity]) for r in old.body[array]} <= new_ids:
                    reject(S.RECORD_REJECTED, 'CRL dropped revocation')
            old_assertions = set()
            for data in old.body['root_assertions']:
                a = envelope.verify('root-revocation', data, self.roots.get).body
                old_assertions.add((a['issuer_kid'], a['serial']))
            if not old_assertions <= assertions:
                reject(S.RECORD_REJECTED, 'CRL dropped root assertion')
        self.current_crl = v
        return v

    @_synchronized
    def validate_peer(self, data: bytes, *, node_pubkey: bytes, handshake_peer_id: bytes, claimed_roles: set[str], role_certificates: Mapping[str, bytes], join_certificate: bytes | None, capacity_classes: set[str], policy, peer_schema_validator: Callable[[dict], None], fenced: set[tuple[str, int]] = frozenset(), rendezvous_enabled: bool = False):
        """B2.4.2 full ordered validation after accepted-head dependency closure.

        Package C supplies its peer schema validator. No cache hit refreshes time;
        expiry, current CRL, fence and package policy are rechecked even on retries.
        """
        if self.current_crl is None:
            reject(S.CERT_INVALID, 'full validation requires accepted-head CRL snapshot')
        if len(node_pubkey) != 32 or ids.peer_id(node_pubkey) != handshake_peer_id:
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        v = envelope.verify('peer-record', data, node_pubkey, max_size=16*1024)
        b = v.body
        peer_schema_validator(b)
        if b['peer_id'] != handshake_peer_id or b['node_pubkey'] != node_pubkey:
            reject(S.CERT_INVALID, 'CERT_PEER_MISMATCH')
        old = self._peers.get(handshake_peer_id)
        stored = old.body['seq'] if old else 0
        if b['seq'] < stored:
            reject(S.SEQ_REGRESSION, 'peer sequence')
        if b['seq'] == stored and (old is None or old.envelope_bytes != data):
            reject(S.PAYLOAD_FORK, 'peer bytes differ at same sequence')
        if b['seq'] > stored+1_000_000:
            reject(S.RECORD_REJECTED, 'peer sequence jump')
        if b['time_unix_ms'] > self.clock()+self.max_skew_ms:
            reject(S.NOT_YET_VALID, 'peer publication in future')
        if self.clock() > b['expiry_unix_ms']+self.max_skew_ms:
            reject(S.EXPIRED, 'peer record expired')
        if set(b['roles']) != claimed_roles or self.binding['run_id'] not in b['run_ids']:
            reject(S.ROLE_DENIED, 'claimed roles/run differ from peer record')
        non_trainer_roles = [r for r in b['roles'] if r != 'trainer']
        if len(b['role_cert_cids']) != len(non_trainer_roles):
            reject(S.ROLE_DENIED, 'role certificate CID count')
        for role in claimed_roles:
            if role == 'trainer':
                if join_certificate is None or b.get('join_cert_cid') != ids.cid(join_certificate):
                    reject(S.ROLE_DENIED, 'missing matching JoinCertificate')
                # Review r1 ruling 3: trainers do not publish routing peer records;
                # their session incarnation comes from the signed JoinCertificate.
                join_body = envelope.open_envelope(join_certificate, max_size=8192)['_body']
                _validate_body('join-cert', join_body, join_cert_max_lifetime_ms=self.join_cert_max_lifetime_ms)
                cert = self.verify_join_certificate(join_certificate, node_pubkey=node_pubkey, incarnation=join_body['incarnation'], capacity_classes=capacity_classes, fenced=fenced)
                if b['capacity_class'] != cert.body['capacity_class']:
                    reject(S.CERT_INVALID, 'peer capacity differs from JoinCertificate')
            elif role in {'relay', 'control-member', 'head-signer', 'rendezvous'}:
                cert = role_certificates.get(role)
                if cert is None or ids.cid(cert) != b['role_cert_cids'][non_trainer_roles.index(role)]:
                    reject(S.ROLE_DENIED, 'missing matching RoleCert')
                self.verify_role(cert, node_pubkey=node_pubkey, handshake_peer_id=handshake_peer_id, role=role, rendezvous_enabled=rendezvous_enabled)
            else:
                reject(S.ROLE_DENIED, 'unknown role')
        policy.check_package(b['package_digest'])
        policy.check_version(b['protocol_version'])
        if b['seq'] > stored:
            self._peers[handshake_peer_id] = v
        return old if old and b['seq'] == stored else v
