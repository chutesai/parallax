"""C37 local LT consumers; no publication, install or G authority.

ltmount supplies the *same* backend lock used by step/capture/install, full
training-state capture, G's separate verification port and accepted-cut ports.
hwbind must CALL canonical_result with real work/policy/cut, and inspect its
pins. A callable signature is never evidence. CPU contracts do not qualify
either production class. See tests/dyn/fin_lt/README.md for exact ports.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from fractions import Fraction
import fcntl
import sys
import time

from mesh.control import schema as S, txn as T
from mesh.runtime.fleet_async import FleetAsync, AsyncAcceptance
from mesh.runtime.fleet_screen import FleetScreen, AuthenticatedContribution
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_verify import (VerificationPolicy, VerificationWork,
    CanonicalVerificationResult, VerificationJournal, VerificationDispatch, _deadline)
from mesh.runtime.verify.worker import IsolatedCpuWorker
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='LT input differs'):
    if not ok:
        raise DynError(status, detail)


def uint(n):
    return type(n) is int and 0 <= n <= cbor.UINT64_MAX


@dataclass(frozen=True)
class LTTask:
    """Original local operation, including the expected duplicate selection.

    G must return precisely this work. Selection is obtained from its elected
    authenticated source; this value cannot create a duplicate or a wire row.
    """
    request: bytes
    work: VerificationWork
    qualification: bytes
    sequence: int
    deadline: float

    def key(self, policy):
        a = self.work.validate(policy)
        require(type(self.request) is bytes and bool(self.request)
                and len(self.request) <= policy.run['limits']['max_request_bytes']
                and type(self.qualification) is bytes and bool(self.qualification)
                and uint(self.sequence), D.RECORD_REJECTED)
        # Exclude deadline/request from the slot key: changing either forks the
        # existing operation rather than allocating another budget/duplicate.
        return cbor.encode(dict(binding=S.binding_of(a), participant=a['verifier_pid'],
            incarnation=a['verifier_inc'], duplicate=a['duplicate_range_id'],
            state=a['accepted_state_cid'], evidence=a['evidence_cid'],
            owner_class=a['owner_class'], verifier_class=a['verifier_class'], sequence=self.sequence))

    def identity(self, backend):
        return dict(request=self.request, work=self.work.encode(), qualification=self.qualification,
                    sequence=self.sequence, deadline=cbor.f64be(float(self.deadline)), backend=backend)


@dataclass(frozen=True)
class LTResultContext:
    """Result of the trusted accepted_cut.authenticate_result port.

    It authenticates exact work/run/base/assignment/qualification, packet and
    vector, current fences, and the *entire* frozen packet set at one accepted
    cut. reads contains its complete source closure. evidence is original
    authenticated source bytes, never a signature-only assertion.
    """
    packet: bytes
    packets: tuple[bytes, ...]
    reads: T.Reads
    now_ms: int
    evidence: bytes
    head_cid: bytes
    source_vector_cid: bytes
    dependency_vector_cid: bytes
    policy_cid: bytes


@dataclass(frozen=True)
class LTResult:
    numerical: CanonicalVerificationResult
    packet: bytes
    vector: tuple[Fraction, ...]
    clipped: tuple
    weight: int
    decisions: bytes
    evidence: bytes
    pins: tuple[bytes, ...]


def canonical_result(result, *, work, policy, screen, accepted_cut, deadline):
    """Reauthenticate and screen exact original bytes; returns read-side facts.

    accepted_cut.authenticate_result(result,work,policy,deadline=)->context;
    accepted_cut.recheck(context,work,policy,tx,deadline=)->None must compare
    every source/current identity/policy/fence/assignment/qualification guard.
    No detached ScreenResult or caller-supplied vector is accepted.
    """
    _deadline(deadline)
    require(type(result) is CanonicalVerificationResult and type(work) is VerificationWork
            and type(policy) is VerificationPolicy, D.REFUSED_AUTH)
    work.validate(policy)
    require(type(result.raw) is bytes and len(result.raw) <= policy.run['limits']['max_request_bytes'], D.REFUSED_LIMIT)
    body, vector = result.validate(work, policy)
    require(type(screen) is FleetScreen and S.RUN_OBJECTS.encode(screen.ro) == policy.run_bytes,
            D.REFUSED_POLICY)
    require(all(callable(getattr(accepted_cut, k, None)) for k in
                ('authenticate_result', 'recheck')), D.RETRY_UNAVAILABLE, 'accepted result source unmounted')
    ctx = accepted_cut.authenticate_result(result, work, policy, deadline=deadline)
    require(type(ctx) is LTResultContext and type(ctx.reads) is T.Reads
            and uint(ctx.now_ms) and type(ctx.evidence) is bytes and bool(ctx.evidence), D.REFUSED_AUTH)
    pins = (ctx.head_cid, ctx.source_vector_cid, ctx.dependency_vector_cid, ctx.policy_cid)
    require(all(ids.is_cid(x) for x in pins) and ctx.reads.get('policy') is not None
            and ctx.policy_cid == ids.cid(ctx.reads.get('policy').value), D.REFUSED_POLICY)
    require(type(ctx.packets) is tuple and bool(ctx.packets)
            and all(type(x) is bytes for x in ctx.packets)
            and len(set(ctx.packets)) == len(ctx.packets)
            and ctx.packet in ctx.packets, D.REFUSED_BINDING)
    tx = T.Txn(ctx.reads.partition)
    require(accepted_cut.recheck(ctx, work, policy, tx, deadline=deadline) is None
            and not tx.success and bool(tx.compares), D.REFUSED_AUTH)
    item = screen.authenticate(ctx.packet, ctx.reads)
    require(type(item) is AuthenticatedContribution and item.payload == body['contribution'], D.REFUSED_DIGEST)
    a = work.validate(policy)
    packet = CONTRIBUTION.decode(envelope.open_envelope(ctx.packet)['body'])
    # Screen the ORIGINAL productive packet; recomputation is separate evidence
    # for it. A duplicate verifier packet must never acquire productive weight.
    require((item.participant_id, item.incarnation) == (a['participant_id'], a['incarnation'])
            and (packet['participant_id'], packet['incarnation'], packet['sequence'], packet['actual_tokens']) ==
            (item.participant_id, item.incarnation, item.sequence, item.actual_tokens)
            and packet['grant_id'] == a['original_range_id']
            and packet['payload_cid'] == ids.cid(item.payload)
            and packet['payload_digest'] == ids.sha256(item.payload), D.REFUSED_BINDING)
    decoded = screen.decode(item.payload)
    require(tuple(Fraction(x) for x in decoded) == vector, D.REFUSED_DIGEST, 'packet/vector differs')
    screened = screen.screen_set(ctx.packets, tx=tx, reads=ctx.reads, now_ms=ctx.now_ms)
    matches = [x for x in screened.accepted if x.raw == ctx.packet]
    require(len(matches) == 1, D.REFUSED_AUTH, 'result excluded by whole-set screen')
    selected = matches[0]
    require(selected.contribution == item and uint(selected.weight), D.REFUSED_BINDING)
    _deadline(deadline)
    fresh = T.Txn(ctx.reads.partition)
    require(accepted_cut.recheck(ctx, work, policy, fresh, deadline=deadline) is None
            and not fresh.success and bool(fresh.compares), D.REFUSED_AUTH)
    return LTResult(result, ctx.packet, vector, selected.clipped, selected.weight,
                    screened.canonical_decisions(), ctx.evidence, pins)


@dataclass(frozen=True)
class LTBackend:
    """Trusted CPU/byte adapter for one native interface; no training step port.

    capture_training()->canonical digest manifest covers tensors/BF16, optimizer, RNG,
    router/intake, all counters/cursor/FAA/capacity and warm/lineage state.
    Qualification authenticates actual codec/kernel coverage, never this name.
    """
    interface: str
    class_id: str
    worker: IsolatedCpuWorker
    lock: object
    capture_training: object
    progress_tokens: object
    participant_id: str
    incarnation: int

    def validate(self):
        require((self.interface, self.class_id) in
                (('spark', 'spark-gb10-128'), ('mlx', 'm5max-128')), D.REFUSED_POLICY)
        require(type(self.worker) is IsolatedCpuWorker and callable(self.capture_training) and callable(self.progress_tokens)
                and all(callable(getattr(self.lock, k, None)) for k in ('acquire', 'release')), D.MISSING_FIELD)
        require(ids.is_hex64(self.participant_id) and uint(self.incarnation) and self.incarnation > 0,
                D.REFUSED_BINDING)

    def capture(self):
        raw = self.capture_training()
        require(type(raw) is bytes and bool(raw), D.REFUSED_STATE)
        cbor.check(raw)
        return raw

    @contextmanager
    def locked(self, *, deadline):
        """A busy training safe point cannot extend the original LT budget."""
        while True:
            _deadline(deadline)
            if self.lock.acquire(blocking=False):
                break
            time.sleep(min(.02, max(0, deadline-time.monotonic())))
        try:
            _deadline(deadline)
            yield
        finally:
            self.lock.release()


@dataclass(frozen=True)
class LTReceipt:
    result: LTResult
    status: D
    verification_tokens: int
    training_tokens: int


def _screened_bytes(result):
    """Local journal bytes, retaining exact numerical types and source pins."""
    return cbor.encode(dict(numerical=ids.sha256(result.numerical.raw), packet=result.packet,
        clipped=[[type(x).__name__, cbor.f64be(x) if type(x) is float else x] for x in result.clipped],
        weight=result.weight, decisions=result.decisions, evidence=result.evidence, pins=list(result.pins)))


class LTSession:
    """One durable journal, original budgets, synchronous cancellation fence.

    The same journal must survive restarts/upgrades; no scratch journal fallback.
    A persisted RUNNING operation without a durable result is UNKNOWN: recovery
    must reconcile the exact owned worker/output, never recompute automatically.
    Ejection uses existing EjectionBridge with stop_work=session.ejection_stop(deadline=...);
    its owner must finish every destination/G acknowledgement before success.
    """
    def __init__(self, policy, backend, grants, *, journal, authenticate_work,
                 qualify_execution, current_identity, authenticate_original):
        require(type(journal) is VerificationJournal and type(backend) is LTBackend, D.MISSING_FIELD)
        backend.validate()
        self.policy, self.backend, self.journal, self.grants = policy, backend, journal, grants
        self.dispatch = VerificationDispatch(policy, backend.worker, grants, journal=journal,
            authenticate_work=authenticate_work, qualify_execution=qualify_execution,
            current_identity=current_identity, authenticate_original=authenticate_original)
        # Policy/package amendments within one binding must retain totals and
        # unresolved original operations rather than silently opening a ledger.
        self.ledger_key = cbor.encode(dict(kind='LT-local-v1', binding=S.binding_of(policy.run),
            participant=backend.participant_id, incarnation=backend.incarnation, class_id=backend.class_id))

    def _load(self):
        return self.journal.get(self.ledger_key) or dict(operations={}, duplicates={}, training={}, total=0,
                                                       verification_tokens=0, cancelled=[])

    def _save(self, ledger):
        with self._write_lock():
            self.journal.put(self.ledger_key, ledger)

    @contextmanager
    def _write_lock(self):
        # Serialize short fsync/quota operations only, never numerical work.
        # Negative fences must not wait for the positive operation's lock/TTL.
        with (self.journal.path / 'lt-write-lock').open('a+b') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _cancel_key(self, pid, inc):
        return cbor.encode(dict(kind='LT-cancel-v1', binding=S.binding_of(self.policy.run), pid=pid, inc=inc))

    def _denied(self, ledger, pid, inc):
        fence = self.journal.get(self._cancel_key(pid, inc))
        require(fence is None or fence == dict(cancelled=True), D.REFUSED_STATE, 'invalid local cancellation fence')
        return [pid, inc] in ledger['cancelled'] or fence is not None

    @staticmethod
    def _healthy(ledger):
        require(not ledger.get('failed') and not any(r.get('tainted') for r in ledger['operations'].values()),
                D.REFUSED_STATE, 'training-state readback failed; reconcile backend')
        require(not any(r['stage'] == 'RUNNING' and not r.get('training_verified')
                        for r in ledger['operations'].values()), D.UNKNOWN_COMMIT,
                'unverified running operation requires original worker/state reconciliation')

    def _authorize(self, task, ledger):
        self._healthy(ledger)
        a = self.dispatch._authorize(task.work, task.qualification)
        require(a['verifier_class'] == self.backend.class_id and
                (a['verifier_pid'], a['verifier_inc']) ==
                (self.backend.participant_id, self.backend.incarnation), D.REFUSED_POLICY)
        require(not any(self._denied(ledger, a[k], a[i]) for k, i in
                        (('participant_id', 'incarnation'), ('verifier_pid', 'verifier_inc'))), D.REVOKED)

    def execute(self, task, *, screen, accepted_cut):
        require(type(task) is LTTask, D.RECORD_REJECTED)
        _deadline(task.deadline)
        key = ids.sha256(task.key(self.policy)).hex()
        with self.journal.locked(deadline=task.deadline), self.backend.locked(deadline=task.deadline):
            ledger = self._load()
            self._authorize(task, ledger)
            identity = task.identity(self.backend.worker.backend)
            row = ledger['operations'].get(key)
            if row is None:
                duplicate = cbor.decode(task.work.assignment)['duplicate_range_id']
                require(duplicate not in ledger['duplicates'], D.PAYLOAD_FORK, 'duplicate reused by another operation')
                ledger['duplicates'][duplicate] = key
                row = dict(identity, stage='ISSUING')
                ledger['operations'][key] = row
                self._save(ledger)  # before issue, even if the reply is lost
            require(all(row[k] == v for k, v in identity.items()), D.PAYLOAD_FORK, 'original LT identity/budget required')
            if row['stage'] == 'ISSUING':
                _deadline(task.deadline)
                issued = self.grants.issue_verification(task.request, deadline=task.deadline)
                require(type(issued) is VerificationWork and issued == task.work, D.REFUSED_RECEIPT)
                self._authorize(task, ledger)
                row['stage'] = 'ISSUED'
                self._save(ledger)
            require(not row.get('tainted'), D.REFUSED_STATE)
            if row['stage'] == 'RUNNING' and 'result' not in row:
                raise DynError(D.UNKNOWN_COMMIT, 'retain original worker/result; reconcile without recompute')
            if 'result' not in row:
                row['stage'] = 'RUNNING'
                self._save(ledger)  # any crash/exception after here stays ambiguous
                before = self.backend.capture()
                try:
                    result = self.backend.worker.run(task.work, self.policy, deadline=task.deadline)
                    result.validate(task.work, self.policy)
                    row.update(result=result.raw, child_pid=result.child_pid)
                    self._save(ledger)  # preserve numerical output before any later callback
                finally:
                    try:
                        require(self.backend.capture() == before, D.REFUSED_STATE, 'verification mutated training state')
                    except BaseException as exc:
                        row['tainted'] = True
                        ledger['failed'] = True
                        self._save(ledger)
                        raise DynError(D.REFUSED_STATE, 'training-state readback failed; retain original result') from exc
                row['training_verified'] = True
                row['stage'] = 'RESULT'
                self._save(ledger)
            require(not row.get('tainted'), D.REFUSED_STATE)
            require(row.get('training_verified') is True, D.UNKNOWN_COMMIT,
                    'result retained without durable training-state readback; reconcile without recompute')
            if row['stage'] == 'RUNNING':
                row['stage'] = 'RESULT'
                self._save(ledger)
            result = CanonicalVerificationResult(row['result'], row['child_pid'])
            with self.backend.worker.completion_guard(task.work):
                self._authorize(task, ledger)
                screened = canonical_result(result, work=task.work, policy=self.policy,
                    screen=screen, accepted_cut=accepted_cut, deadline=task.deadline)
                screened_raw = _screened_bytes(screened)
                if 'screened' not in row:
                    row['screened'] = screened_raw
                    self._save(ledger)  # original whole-set decision/source before completion
                require(row['screened'] == screened_raw, D.REFUSED_PREDECESSOR, 'original screened result/cut changed')
                _deadline(task.deadline)
                self._authorize(task, ledger)
                if row['stage'] != 'COMPLETED':
                    _deadline(task.deadline)
                    out = self.grants.complete_verification(task.work, result.raw, deadline=task.deadline)
                    require(out.ok, out.status, out.detail)
                    row.update(stage='COMPLETED', status=out.status.value)
                    n = cbor.decode(task.work.duplicate_range)['token_count']
                    require(uint(ledger['verification_tokens'] + n), D.REFUSED_LIMIT)
                    ledger['verification_tokens'] += n
                    row.update(receipt_verification_tokens=ledger['verification_tokens'], receipt_training_tokens=ledger['total'])
                    self._save(ledger)
                self._authorize(task, ledger)
            return LTReceipt(screened, D(row['status']), row['receipt_verification_tokens'], row['receipt_training_tokens'])

    def cancel_subject(self, participant_id, incarnation, *, deadline):
        """Fsync a negative fence BEFORE reap, even after the work TTL expires.

        This grants no new positive budget. Immutable tombstones use this same
        journal with a short write lock independent of its long operation lock.
        A crash after reap can therefore never erase restart denial.
        """
        require(ids.is_hex64(participant_id) and uint(incarnation) and incarnation > 0, D.RECORD_REJECTED)
        require(type(deadline) in (int, float) and -float('inf') < deadline < float('inf'), D.REFUSED_DEADLINE)
        try:
            with self._write_lock():
                self.journal.put(self._cancel_key(participant_id, incarnation), dict(cancelled=True))
        finally:
            self.backend.worker.cancel(participant_id, incarnation)

    def ejection_stop(self, *, deadline):
        """Existing EjectionBridge's two-argument callback, original budget."""
        require(type(deadline) in (int, float) and -float('inf') < deadline < float('inf'), D.REFUSED_DEADLINE)
        return lambda pid, inc: self.cancel_subject(pid, inc, deadline=deadline)

    def record_training(self, raw, *, asynchronous, reads, now_ms, before_tokens, after_tokens, deadline):
        """Observe authenticated productive deltas; never perform a numerical step.

        Native caller supplies the actual locked progress counters. The source
        authenticates those same productive counters, not input-token Complete.
        The journal's origin is zero; adopting a nonzero checkpoint requires
        authoritative reconciliation, never a local reset/initial-total hint.
        """
        require(type(asynchronous) is FleetAsync and S.RUN_OBJECTS.encode(asynchronous.ro) == self.policy.run_bytes,
                D.REFUSED_POLICY)
        require(uint(before_tokens) and uint(after_tokens) and after_tokens >= before_tokens, D.RECORD_REJECTED)
        with self.journal.locked(deadline=deadline), self.backend.locked(deadline=deadline):
            tx = T.Txn(reads.partition)
            accepted = asynchronous.authenticate(raw, tx=tx, reads=reads, now_ms=now_ms)
            require(type(accepted) is AsyncAcceptance, D.REFUSED_AUTH)
            s = accepted.stamp.snapshot
            observed = self.backend.progress_tokens()
            require(s.capacity_class == self.backend.class_id and
                    (s.participant_id, s.incarnation) == (self.backend.participant_id, self.backend.incarnation)
                    and uint(observed) and observed == after_tokens
                    and after_tokens - before_tokens == s.actual_tokens,
                    D.REFUSED_BINDING)
            ledger = self._load()
            self._healthy(ledger)
            require(not self._denied(ledger, s.participant_id, s.incarnation), D.REVOKED)
            key = cbor.encode(list(accepted.identity)).hex()
            stamp = accepted.stamp_bytes()
            row = dict(raw=raw, stamp=stamp, deadline=cbor.f64be(float(deadline)), before=before_tokens, after=after_tokens)
            old = ledger['training'].get(key)
            if old is not None:
                require(old == row, D.PAYLOAD_FORK)
                return accepted, 0
            require(ledger['total'] == before_tokens, D.REFUSED_PREDECESSOR)
            cadence = accepted.stamp.cadence_tokens
            crossed = after_tokens // cadence - before_tokens // cadence
            ledger['training'][key] = row
            ledger['total'] = after_tokens
            _deadline(deadline)
            self._save(ledger)
            return accepted, crossed

    def install_preflight(self, task, result, acceptance, *, screen, accepted_cut, asynchronous,
                          tx, reads, now_ms, state_digest, prior_consumed_vector, new_consumed_vector):
        """Read-only I conjunct under the native lock; I owns actual install/CAS."""
        require(type(asynchronous) is FleetAsync and S.RUN_OBJECTS.encode(asynchronous.ro) == self.policy.run_bytes,
                D.REFUSED_POLICY)
        with self.journal.locked(deadline=task.deadline), self.backend.locked(deadline=task.deadline):
            ledger = self._load()
            self._authorize(task, ledger)
            row = ledger['operations'].get(ids.sha256(task.key(self.policy)).hex())
            require(row is not None and not row.get('tainted') and row.get('training_verified') is True
                    and row['stage'] == 'COMPLETED' and row['result'] == result.numerical.raw
                    and row['child_pid'] == result.numerical.child_pid
                    and all(row[k] == v for k, v in task.identity(self.backend.worker.backend).items()), D.REFUSED_STATE,
                    'completed readback-verified original operation required for LT install preflight')
            current = canonical_result(result.numerical, work=task.work, policy=self.policy,
                screen=screen, accepted_cut=accepted_cut, deadline=task.deadline)
            require(current == result and current.weight > 0 and row['screened'] == _screened_bytes(current), D.REFUSED_PREDECESSOR)
            # The authenticated productive packet must be the exact screened
            # packet. A verifier packet is not productive training by default.
            require(type(acceptance) is AsyncAcceptance and acceptance.raw == current.packet, D.REFUSED_BINDING)
            return asynchronous.require_install(acceptance, tx=tx, reads=reads, now_ms=now_ms,
                state_digest=state_digest, prior_consumed_vector=prior_consumed_vector,
                new_consumed_vector=new_consumed_vector)

    def async_install_preflight(self, acceptance, *, asynchronous, tx, reads, now_ms,
                               state_digest, prior_consumed_vector, new_consumed_vector, deadline):
        """Productive T5 packet's I interval conjunct, under the same lock.

        The owner must ALSO screen its whole set and conjoin all I guards in
        this tx. This method alone neither screens nor installs a result. It
        never treats verification work as productive or credits any counter.
        """
        require(type(asynchronous) is FleetAsync and type(acceptance) is AsyncAcceptance
                and S.RUN_OBJECTS.encode(asynchronous.ro) == self.policy.run_bytes, D.REFUSED_POLICY)
        require(acceptance.staleness > 0, D.REFUSED_PREDECESSOR, 'zero T5 weight cannot preflight installation')
        with self.journal.locked(deadline=deadline), self.backend.locked(deadline=deadline):
            snap = acceptance.stamp.snapshot
            ledger = self._load()
            self._healthy(ledger)
            require((snap.participant_id, snap.incarnation, snap.capacity_class) ==
                    (self.backend.participant_id, self.backend.incarnation, self.backend.class_id)
                    and not self._denied(ledger, snap.participant_id, snap.incarnation), D.REVOKED)
            result = asynchronous.require_install(acceptance, tx=tx, reads=reads, now_ms=now_ms,
                state_digest=state_digest, prior_consumed_vector=prior_consumed_vector,
                new_consumed_vector=new_consumed_vector)
            _deadline(deadline)
            require(not self._denied(ledger, snap.participant_id, snap.incarnation), D.REVOKED)
            return result


def hardware_argv(class_id, shape, role='verifier', rank=1, *, optimized_recipe=False):
    """Device-free command contract; execution requires separately mounted ports."""
    valid_shape = shape in S.OPTIMIZED_PRODUCTION_SHAPES if optimized_recipe else shape == 'fine3_f7168_k10'
    require(class_id in S.PRODUCTION_CLASSES and valid_shape
            and role == 'verifier' and type(rank) is int and rank == 1, D.REFUSED_POLICY)
    return [sys.executable, '-m', 'mesh.runtime.fleet_lt', '--class-id', class_id,
            '--shape', shape, '--role', role, '--rank', str(rank)]


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-id', required=True)
    parser.add_argument('--shape', required=True)
    parser.add_argument('--role', default='verifier')
    parser.add_argument('--rank', type=int, default=1)
    a = parser.parse_args(argv)
    hardware_argv(a.class_id, a.shape, a.role, a.rank)
    print(json.dumps(dict(status='RETRY_UNAVAILABLE', acceptance_pass=False,
        reason='ltmount/hwbind must supply accepted work/policy/source/screen, isolated codec/kernel '
               'and real G accounting; needs seal')))
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
