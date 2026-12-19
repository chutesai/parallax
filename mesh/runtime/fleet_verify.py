"""C32 owner ports and LT dispatch. No G, FAA, membership or proof writer.

These are local immutable dispatch objects, not new wire/schema records. Services
must authenticate the G source and compare its classification in the completion
transaction. A missing mount is an error, never a training-grant fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import contextlib
import fcntl
import os
from pathlib import Path
import tempfile
import subprocess
import time
from typing import Protocol

from mesh.control import genesis as G, schema as S
from mesh.control.services.verifier import agreement_check, require, verification_policy
from mesh.data.grants import RANGE
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _digest(raw):
    return hashlib.sha256(raw).digest()


def _deadline(deadline):
    require(type(deadline) in (int, float) and time.monotonic() < deadline < float('inf'),
            D.REFUSED_DEADLINE)


@dataclass(frozen=True, init=False)
class VerificationPolicy:
    signed_run: bytes
    run_bytes: bytes
    control_pubkey: bytes

    def __init__(self, plan):
        require(isinstance(plan, G.GenesisPlan), D.REFUSED_AUTH)
        signed = envelope.verify('run-object', plan.run_object_env, plan.control_service_pubkey)
        ro = S.RUN_OBJECTS.decode(signed.body_bytes)
        require(ro['v'] == 2 and ro == plan.run_object and S.binding_of(ro) == S.binding_of(plan.binding),
                D.REFUSED_POLICY)
        verification_policy(ro)
        for key, value in dict(signed_run=bytes(plan.run_object_env), run_bytes=signed.body_bytes,
                               control_pubkey=bytes(plan.control_service_pubkey)).items():
            object.__setattr__(self, key, value)

    @classmethod
    def from_plan(cls, plan):
        """Consume G.verify_plan's delegated-control authority, never a root signer."""
        return cls(plan)

    @property
    def run(self):
        return S.RUN_OBJECTS.decode(self.run_bytes)


@dataclass(frozen=True)
class VerificationWork:
    """Immutable accepted snapshot plus independently authenticated G assignment.

    assignment binds the original range, accepted full state, evidence and named
    worker. authorization is the owner's opaque G issue/selection proof. Receipt
    signatures/current floors and the *real* verification class belong to the
    required authenticate_work port, not to this structural check.
    """
    assignment: bytes
    original_range: bytes
    duplicate_range: bytes
    accepted_state: bytes
    evidence: bytes
    authorization: bytes

    def validate(self, policy):
        require(all(type(x) is bytes and x for x in (
            self.assignment, self.original_range, self.duplicate_range,
            self.accepted_state, self.evidence, self.authorization)), D.MISSING_FIELD)
        a = S.VERIFICATION_WORK_ASSIGNMENT.decode(self.assignment)
        fields = {'v', 'run_genesis_id', 'run_id', 'lineage_id', 'work_class',
            'original_range_id', 'duplicate_range_id', 'participant_id', 'incarnation',
            'verifier_pid', 'verifier_inc', 'accepted_state_cid', 'evidence_cid',
            'original_range_cid', 'duplicate_range_cid', 'run_object_cid',
            'owner_class', 'verifier_class'}
        require(type(a) is dict and set(a) == fields and type(a['v']) is int and a['v'] == 1,
                D.RECORD_REJECTED)
        ro = policy.run
        require(S.binding_of(a) == S.binding_of(ro) and a['work_class'] == 'verification',
                D.REFUSED_BINDING)
        require(a['run_object_cid'] == ids.cid(policy.signed_run), D.REFUSED_POLICY)
        require(a['verifier_pid'] in ro['verification_policy']['trusted_verifiers'], D.REFUSED_AUTH)
        require(all(type(a[k]) is int and 0 < a[k] <= cbor.UINT64_MAX
                    for k in ('incarnation', 'verifier_inc')), D.RECORD_REJECTED)
        require(a['owner_class'] in S.PRODUCTION_CLASSES and a['verifier_class'] in S.PRODUCTION_CLASSES,
                D.REFUSED_POLICY)
        original, duplicate = RANGE.decode(self.original_range), RANGE.decode(self.duplicate_range)
        require((a['original_range_id'], a['participant_id'], a['incarnation']) ==
                (original['range_id'], original['participant_id'], original['incarnation']) and
                (a['duplicate_range_id'], a['verifier_pid'], a['verifier_inc']) ==
                (duplicate['range_id'], duplicate['participant_id'], duplicate['incarnation']), D.REFUSED_BINDING)
        require(original['range_id'] != duplicate['range_id'] and
                original['participant_id'] != duplicate['participant_id'], D.REFUSED_POLICY)
        require(original['state'] == duplicate['state'] == 'OUTSTANDING' and
                original['token_count'] > 0 and original['part_count'] > 0, D.REFUSED_STATE)
        for key in ('visit_interval', 'tile_parts_cid', 'part_count', 'token_count'):
            require(original[key] == duplicate[key], D.REFUSED_DIGEST)
        for key, raw in (('accepted_state_cid', self.accepted_state), ('evidence_cid', self.evidence),
                         ('original_range_cid', self.original_range), ('duplicate_range_cid', self.duplicate_range)):
            require(a[key] == ids.cid(raw), D.REFUSED_DIGEST)
        rule = ro['recompute_policy']
        if rule['mode'] == 'canonical-recompute':
            require(rule['canonical_class'] == a['verifier_class'], D.REFUSED_POLICY)
        else:
            require(a['owner_class'] == a['verifier_class'], D.REFUSED_POLICY)
        if a['owner_class'] != a['verifier_class']:
            require(rule['mode'] == 'canonical-recompute' and
                    rule['canonical_class'] == a['verifier_class'], D.REFUSED_POLICY)
        return a

    def encode(self):
        return cbor.encode(dict(assignment=self.assignment, original_range=self.original_range,
            duplicate_range=self.duplicate_range, accepted_state=self.accepted_state,
            evidence=self.evidence, authorization=self.authorization))


class VerificationGrantPort(Protocol):
    """services/G: issue/retry the same identity and original deadline.

    complete_verification atomically authenticates/classifies the exact result,
    charges only verification counters once, and rechecks current fences. Neither
    operation may call normal G Complete, advance cursor/capacity, or credit FAA.
    """
    def issue_verification(self, request: bytes, *, deadline: float) -> VerificationWork: ...
    def complete_verification(self, work: VerificationWork, result: bytes, *, deadline: float): ...


class VerificationJournal:
    """Fsynced local dispatch journal. Keep it across service restarts.

    The supervisor owns this private directory and its retention. Deadlines are
    original monotonic deadlines on the same boot; a reboot must not resume an
    unresolved operation without the G owner's authoritative reconciliation.
    No journal row is a completion receipt or a publication authority.
    """
    def __init__(self, path, *, max_bytes=32 << 20):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(type(max_bytes) is int and max_bytes > 0, D.REFUSED_LIMIT)
        self.max_bytes = max_bytes
        try:
            if Path('/proc/sys/kernel/random/boot_id').exists():
                self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            else:
                self.boot = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.boottime'], text=True).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, 'boot identity unavailable') from exc

    @contextlib.contextmanager
    def locked(self, *, deadline):
        with (self.path / 'lock').open('a+b') as lock:
            while True:
                _deadline(deadline)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(min(.02, max(0, deadline-time.monotonic())))
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def get(self, request):
        path = self.path / (_digest(request).hex() + '.cbor')
        if not path.exists():
            return None
        require(path.stat().st_size <= self.max_bytes, D.REFUSED_LIMIT)
        body = cbor.decode(path.read_bytes())
        require(body.pop('boot') == self.boot, D.UNKNOWN_COMMIT, 'reboot requires authoritative G reconciliation')
        return body

    def put(self, request, record):
        raw = cbor.encode(dict(record, boot=self.boot))
        target = self.path / (_digest(request).hex() + '.cbor')
        require(len(raw) + sum(p.stat().st_size for p in self.path.glob('*.cbor') if p != target)
                <= self.max_bytes, D.REFUSED_LIMIT, 'dispatch journal full; retain unresolved results')
        fd, name = tempfile.mkstemp(dir=self.path, prefix='pending-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path / (_digest(request).hex() + '.cbor'))
            directory = os.open(self.path, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)


@dataclass(frozen=True)
class CanonicalVerificationResult:
    """Local result for the existing signed candidate/contribution producer.

    This object carries no publication/install authority. Full-state candidate
    authorization still goes through fleet_proofs and the consumer's SAME-CAS.
    """
    raw: bytes
    child_pid: int

    def validate(self, work, policy):
        b = cbor.decode(self.raw)
        require(type(b) is dict and set(b) == {'v', 'work_digest', 'run_digest', 'contribution', 'vector'}
                and type(b['v']) is int and b['v'] == 1, D.RECORD_REJECTED)
        require(b['work_digest'] == _digest(work.encode()) and b['run_digest'] == _digest(policy.signed_run),
                D.REFUSED_BINDING)
        require(type(b['contribution']) is bytes and bool(b['contribution']), D.RECORD_REJECTED)
        cbor.check(b['contribution'])
        from fractions import Fraction
        require(type(b['vector']) is list and bool(b['vector']), D.RECORD_REJECTED)
        for pair in b['vector']:
            require(type(pair) is list and len(pair) == 2 and type(pair[0]) is int
                    and type(pair[1]) is int and pair[1] > 0, D.RECORD_REJECTED)
            rational = Fraction(*pair)
            require(pair == [rational.numerator, rational.denominator], D.RECORD_REJECTED)
        return b, tuple(Fraction(n, d) for n, d in b['vector'])


class VerificationDispatch:
    def __init__(self, policy, worker, grants, *, authenticate_work, qualify_execution, current_identity,
                 authenticate_original, journal):
        require(isinstance(policy, VerificationPolicy) and all(callable(x) for x in
            (authenticate_work, qualify_execution, current_identity, authenticate_original)), D.MISSING_FIELD)
        require(callable(getattr(grants, 'issue_verification', None)) and
                callable(getattr(grants, 'complete_verification', None)), D.MISSING_FIELD,
                'real G verification class/accounting mount required')
        self.policy, self.worker, self.grants = policy, worker, grants
        self.authenticate, self.qualify, self.current = authenticate_work, qualify_execution, current_identity
        self.original = authenticate_original
        require(type(journal) is VerificationJournal, D.MISSING_FIELD, 'durable dispatch journal required')
        self.journal = journal

    def _authorize(self, work, qualification):
        a = work.validate(self.policy)
        require(self.authenticate(work, self.policy) is True, D.REFUSED_AUTH)
        require(self.current(a['participant_id'], a['incarnation']) is True and
                self.current(a['verifier_pid'], a['verifier_inc']) is True, D.REVOKED)
        if callable(getattr(self.worker, 'check_current', None)):
            self.worker.check_current(work)
        require(type(qualification) is bytes and bool(qualification) and
                self.qualify(work, self.policy, self.worker.backend, qualification) is True,
                D.REFUSED_POLICY, 'qualified numeric band/canonical execution and parameter seal required')
        # A CPU production computation is never implicitly a qualified member of
        # either hardware class. Only an explicitly certified canonical path can
        # enable it, and the qualification port must authenticate that certificate.
        ro = self.policy.run
        if ro['execution_profile'] == 'production':
            require(ro['recompute_policy']['mode'] == 'canonical-recompute', D.REFUSED_POLICY)
        return a

    def execute(self, request, *, qualification, deadline):
        _deadline(deadline)
        require(type(request) is bytes and bool(request), D.RECORD_REJECTED)
        require(len(request) <= self.policy.run['limits']['max_request_bytes'], D.REFUSED_LIMIT)
        with self.journal.locked(deadline=deadline):
            record = self.journal.get(request)
            identity = dict(request=request, signed_run=self.policy.signed_run, qualification=qualification,
                            backend=self.worker.backend, deadline=cbor.f64be(float(deadline)))
            if record is None:
                work = self.grants.issue_verification(request, deadline=deadline)
                require(isinstance(work, VerificationWork), D.REFUSED_RECEIPT)
                self._authorize(work, qualification)
                record = dict(identity, work=work.encode())
                self.journal.put(request, record)
            else:
                require(record['deadline'] == identity['deadline'], D.REFUSED_DEADLINE, 'original deadline required')
                require(all(record[k] == v for k, v in identity.items()), D.PAYLOAD_FORK, 'dispatch identity changed')
                work = VerificationWork(**cbor.decode(record['work']))
            self._authorize(work, qualification)
            if 'result' in record:
                result = CanonicalVerificationResult(record['result'], record['child_pid'])
            else:
                result = self.worker.run(work, self.policy, deadline=deadline)
                result.validate(work, self.policy)
                record.update(result=result.raw, child_pid=result.child_pid)
                self.journal.put(request, record)  # durable BEFORE any completion call
            result.validate(work, self.policy)
            guard = getattr(self.worker, 'completion_guard', None)
            with guard(work) if callable(guard) else contextlib.nullcontext():
                _deadline(deadline)
                self._authorize(work, qualification)
                outcome = self.grants.complete_verification(work, result.raw, deadline=deadline)
            require(outcome.ok, outcome.status, outcome.detail)
            return result, outcome

    def agreement(self, work, result, original_packet, *, qualification):
        self._authorize(work, qualification)
        require(type(original_packet) is bytes and bool(original_packet), D.REFUSED_AUTH)
        # Proofs authenticates the original signature, payload, range, exact
        # accepted state and sample bounds. A caller-supplied vector is no proof.
        original_vector = self.original(work, self.policy, original_packet)
        _, vector = result.validate(work, self.policy)
        return agreement_check(original_vector, vector, self.policy.run['verification_policy'])


@dataclass(frozen=True)
class Ejection:
    node_pubkey: bytes
    incarnation: int
    binding_bytes: bytes
    reason: str


class EjectionBridge:
    """Evidence -> admission/liveness T-03 -> destination acks, in that order.

    The elected producer authenticates signed source material and qualification;
    immutable_store and decisions are services/livefix-owned durable ports. No
    unsigned verifier dictionary becomes an admission decision here.
    """
    def __init__(self, members, *, authenticate_ejection, immutable_store, decisions, stop_work):
        require(callable(authenticate_ejection) and callable(stop_work), D.MISSING_FIELD)
        require(getattr(members, 'admission_settings', None) is not None and
                all(callable(getattr(immutable_store, k, None)) for k in ('put_if_absent', 'get')) and
                all(callable(getattr(decisions, k, None)) for k in ('project', 'read', 'source', 'finish_fencing')),
                D.MISSING_FIELD, 'durable ejection and admission/liveness mounts required')
        self.members, self.authenticate = members, authenticate_ejection
        self.evidence, self.decisions, self.stop = immutable_store, decisions, stop_work

    def apply(self, raw, *, deadline):
        _deadline(deadline)
        require(type(raw) is bytes and bool(raw), D.MISSING_FIELD)
        require(len(raw) <= self.members.admission_settings.max_value_bytes, D.REFUSED_LIMIT)
        fact = self.authenticate(raw)
        require(isinstance(fact, Ejection) and type(fact.node_pubkey) is bytes and len(fact.node_pubkey) == 32
                and type(fact.incarnation) is int and fact.incarnation > 0
                and fact.reason in ('protocol-fraud', 'qualified-disagreement'), D.REFUSED_AUTH)
        require(cbor.decode(fact.binding_bytes) == S.binding_of(self.members.binding), D.REFUSED_BINDING)
        cid = ids.cid(raw)
        self.evidence.put_if_absent(cid, raw, deadline=deadline)
        require(self.evidence.get(cid, deadline=deadline) == raw, D.REFUSED_RECEIPT)
        # A persistent source/current-identity check denies a fresh dispatch on
        # restart; this cancellation only stops already running local processes.
        self.stop(ids.participant_id(fact.node_pubkey), fact.incarnation)
        decision_suffix, decision_raw = self.decisions.project(fact, cid, deadline=deadline)
        require(self.decisions.read(decision_suffix, deadline=deadline) == decision_raw,
                D.REFUSED_RECEIPT, 'durable decision readback differs')
        d = S.ADMISSION_DECISION.decode(decision_raw)
        source = self.decisions.source(decision_suffix, deadline=deadline)
        require(callable(source) and all(callable(getattr(source, k, None)) for k in ('keys', 'conjoin')),
                D.MISSING_FIELD, 'accepted decision with current T58 source required')
        # Full PolicyCopy CID; the admission rate-limit object is only one field.
        policy_cid = getattr(self.decisions, 'policy_cid', None)
        require(ids.is_cid(policy_cid), D.MISSING_FIELD, 'accepted full PolicyCopy CID required')
        require(S.binding_of(d) == cbor.decode(fact.binding_bytes) and d['node_pubkey'] == fact.node_pubkey
                and d['incarnation'] == fact.incarnation and d['evidence_cid'] == cid
                and d['participant_id'] == ids.participant_id(fact.node_pubkey)
                and d['decision'] == 'revoke' and d['policy_cid'] == policy_cid, D.REFUSED_BINDING)
        require(source(decision_raw, node_pubkey=fact.node_pubkey, binding=cbor.decode(fact.binding_bytes),
                       evidence_cid=cid) is True, D.REFUSED_AUTH)
        _deadline(deadline)
        outcome = self.members.revoke_admission(fact.node_pubkey, evidence_cid=cid,
            decision_suffix=decision_suffix, verify_decision=source)
        if not outcome.ok:
            return outcome
        # The owner waits for every destination ack, including G abandonment.
        # PENDING is retained until durable fence completion; no invented OK.
        return self.decisions.finish_fencing(fact, cid, deadline=deadline)
