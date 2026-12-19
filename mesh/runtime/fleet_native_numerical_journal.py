"""Retain actual native numerical operations before/after device execution.

PREPARED means execution is unknown, including after same-boot reconstruction.
CAPTURED means the original backend returned and its full state was read back.
INPUT_VERIFIED additionally checks original G/corpus/document input receipts.
None of these states asserts independently verified numerical work or credits
probation, productive tokens, contributions, E/F/FAA, or TrainerMounts.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from threading import get_ident
from typing import TYPE_CHECKING

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_input_journal import NativeInputJournal
from mesh.runtime.fleet_native_numerical import capture, validate, SPARK, MLX
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D

if TYPE_CHECKING:
    from mesh.runtime.fleet_native_training_receipt import TrainingPredecessor


@dataclass
class _Attempt:
    deadline: float
    last_batch_id: int
    steps: int
    tokens: int
    thread: int
    predecessor: TrainingPredecessor | None = None
    pull_identity: bytes | None = None
    original: bytes | None = None
    backward: bytes | None = None
    samples: bytes | None = None


class NativeNumericalJournal:
    def __init__(self, inputs, *, path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        require(type(inputs) is NativeInputJournal, D.REFUSED_BINDING)
        inputs._check()
        self.inputs, self.client = inputs, inputs.client
        self.journal = OwnerRpcJournal(path)
        self.backend, self.closed, self._active = None, False, None
        self.archive = None
        self.verification = None
        try:
            self._check()
            with self.journal.lock:
                db = self.journal.db
                db.execute('CREATE TABLE IF NOT EXISTS native_numerical_identity '
                    '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
                old = db.execute('SELECT raw FROM native_numerical_identity WHERE id=1').fetchone()
                require(old is None or old[0] == inputs.identity, D.PAYLOAD_FORK)
                db.execute('INSERT OR IGNORE INTO native_numerical_identity VALUES (1,?)', (inputs.identity,))
                db.execute('CREATE TABLE IF NOT EXISTS native_numerical_observation '
                    '(seq INTEGER PRIMARY KEY, original BLOB NOT NULL, phase TEXT NOT NULL, result BLOB NOT NULL)')
                run = S.RUN_OBJECTS.decode(inputs.run)
                from mesh.control.native_training_policy import BLOCK_POLICY
                from mesh.runtime.fleet_native_training_pull import TrainingPulls
                self.pulls = (TrainingPulls(db) if 'native_fold_round' in run and
                    'native_learner_roster' in run and run.get('native_training') == BLOCK_POLICY else None)
                if 'native_numerical_work' in run:
                    from mesh.runtime.fleet_native_verifier_journal import NativeVerifierJournal
                    self.verification = NativeVerifierJournal(self.journal)
                self.faa_backward = 'native_faa_backward' in run
                from mesh.control.native_faa_paging import basis_required
                from mesh.runtime.fleet_native_faa_samples import selected
                self.faa_samples = selected(run)
                self.faa_basis = basis_required(run)
                if 'native_replay_inputs' in run:
                    from mesh.runtime.fleet_native_replay_archive import NativeReplayArchive
                    self.archive = NativeReplayArchive(self.journal, run=run, identity=inputs.identity)
                    db.execute('CREATE TABLE IF NOT EXISTS native_replay_rate '
                        '(operation INTEGER NOT NULL, ordinal INTEGER NOT NULL, original BLOB NOT NULL, '
                        'result BLOB NOT NULL, PRIMARY KEY(operation,ordinal))')
                self._rows()
        except BaseException:
            self.journal.close()
            self.closed = True
            raise

    def _check(self):
        require(not self.closed, D.REVOKED)
        require(self.journal.same_boot, D.UNKNOWN_COMMIT)
        self.inputs._check()

    def bind(self, backend):
        from mesh.participant.backends.spark import SparkAttachment
        from mesh.participant.backends.mlx import MLXParticipant
        self._check()
        require(self.backend is None and type(backend) in (SparkAttachment, MLXParticipant), D.REFUSED_BINDING)
        spark = type(backend) is SparkAttachment
        stream = backend.backend.stream if spark else backend.provider
        run = cbor.decode(self.inputs.identity)['run']
        require(stream.input_journal is self.inputs and S.RUN_OBJECTS.encode(stream.run_object) == run,
            D.REFUSED_BINDING)
        self.require_settled()
        if spark:
            context = backend.backend.context
            require(context.execution_profile == 'cuda' and S.binding_of(as_context(context)) ==
                S.binding_of(self.client.context) and ids.CID_PREFIX + context.recipe_digest ==
                S.RUN_OBJECTS.decode(self.inputs.run)['model']['recipe_cid'], D.WRONG_RUN)
        else:
            require(backend.execution_profile == 'native' and
                S.RUN_OBJECTS.encode(backend.inputs.run_object) == run, D.WRONG_RUN)
        with self.journal.lock:
            rows = self._rows()
            db = self.journal.db
            confirmed = bool(self.pulls is not None and rows and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_replay_sender'").fetchone()
                and db.execute("SELECT 1 FROM native_replay_sender WHERE seq=? AND stage='confirmed'",
                               (rows[-1][0],)).fetchone())
        if rows:
            seq, raw, phase, measured = rows[-1]
            require(phase != 'PREPARED', D.UNKNOWN_COMMIT,
                'reconstruction cannot replace an unknown original numerical operation')
            original, result = cbor.decode(raw), cbor.decode(measured)
            budget = ReadBudget(cbor.from_f64be(original['deadline']), self.client.endpoint.cancel)
            if self.pulls is not None and phase == 'INPUT_VERIFIED' and (confirmed or time.monotonic() >= budget.deadline):
                # An expired pull or replay cannot resume. A new read can
                # bind the resident to work G already committed and T58
                # imported. It never changes the original journal or budget.
                from mesh.runtime.fleet_native_training_receipt import check_predecessor
                policy = S.RUN_OBJECTS.decode(run)
                budget = ReadBudget(time.monotonic() + policy['limits']['rpc_query_deadline_ms']/1000,
                                    self.client.endpoint.cancel)
                accepted = check_predecessor(self, policy, steps=result['after']['steps'],
                    tokens=result['after']['productive_tokens'], deadline=budget.deadline)
                require((accepted.sequence, accepted.after) == (seq, result['after']), D.REFUSED_PREDECESSOR)
            with self.client.operation_deadline(budget.deadline):
                current = self.client.request('NativeClass', {}, deadline=budget.deadline)
                self._class_matches(current, result['class_source'])
                require(capture(backend, boundary=budget.check) == result['after'], D.REFUSED_DIGEST,
                    'reconstructed backend differs from the last original full numerical readback; '
                    'independent accepted-state reconciliation is required')
                self._class_matches(self.client.request('NativeClass', {}, deadline=budget.deadline), current)
                with budget.locked(self.journal.lock):
                    self._check()
                    require(self.journal.db.execute('SELECT seq,original,phase,result FROM native_numerical_observation '
                        'ORDER BY seq DESC LIMIT 1').fetchone() == rows[-1], D.PAYLOAD_FORK)
        stream.bind_numerical_journal(self)
        self.backend = backend

    def _original(self, value, seq):
        from mesh.runtime.fleet_native_window import validate_class
        require(type(value) is dict and type(value.get('v')) is int and value['v'] in (1, 2), D.UNKNOWN_COMMIT)
        retained = value['v'] == 2
        require(retained == (self.archive is not None) and set(value) ==
            {'v', 'seq', 'before', 'last_batch_id', 'class_source', 'deadline'} |
            ({'checkpoint'} if retained else set()) | ({'faa_bases'} if self.faa_basis else set()) and type(value['seq']) is int and
            value['seq'] == seq and type(value['last_batch_id']) is int and
            0 <= value['last_batch_id'] < (1 << 63), D.UNKNOWN_COMMIT)
        if self.faa_basis:
            from mesh.control.native_faa_paging import basis_records
            basis_records(value['faa_bases'])
        validate(value['before'])
        run = S.RUN_OBJECTS.decode(self.inputs.run)
        validate_class(value['class_source'], client=self.client, run=run)
        expected = SPARK if value['class_source']['binding']['capacity_class'] == 'spark-gb10-128' else MLX
        require(value['before']['format'] == expected and
            type(value['deadline']) is bytes and len(value['deadline']) == 8 and
            0 < cbor.from_f64be(value['deadline']) < float('inf'), D.UNKNOWN_COMMIT)
        if retained:
            require(self.archive.index(value['checkpoint'])['observation'] == value['before'], D.REFUSED_DIGEST)

    def _result(self, value, original):
        from mesh.runtime.fleet_native_input import validate_observation
        retained = original['v'] == 2
        require(type(value) is dict and set(value) ==
            {'after', 'batch', 'actual_tokens', 'optimizer_committed', 'class_source'} |
            ({'checkpoint'} if retained else set()) | ({'faa_backward'} if self.faa_backward else set()) |
            ({'faa_samples'} if self.faa_samples else set())
            and type(value['actual_tokens']) is int and value['actual_tokens'] >= 0 and
            type(value['optimizer_committed']) is bool, D.UNKNOWN_COMMIT)
        self._class_matches(value['class_source'], original['class_source'])
        before, after = original['before'], validate(value['after'])
        require(after['format'] == before['format'] and after['steps'] ==
            before['steps'] + int(value['optimizer_committed']) and
            after['productive_tokens'] == before['productive_tokens'] + value['actual_tokens'], D.UNKNOWN_COMMIT)
        from mesh.runtime.fleet_native_numerical import check_accumulation
        check_accumulation(before, value, original['class_source'])
        validate_observation(value['batch'])
        require(value['batch']['batch_id'] == original['last_batch_id'] + 1 and
            value['actual_tokens'] <= value['batch']['rows'] * 4096, D.UNKNOWN_COMMIT)
        if self.faa_samples:
            if value['actual_tokens']:
                from mesh.runtime.fleet_native_faa_samples import read
                read(self.archive, value['faa_samples'], batch_id=value['batch']['batch_id'],
                     actual_tokens=value['actual_tokens'], boundary=self._check)
            else:
                require(value['faa_samples'] == b'', D.REFUSED_DIGEST)
        if self.faa_backward:
            if value['optimizer_committed']:
                from mesh.runtime.fleet_native_faa_backward import frame
                frame(self, value['faa_backward'], original, batch_id=value['batch']['batch_id'],
                    actual_tokens=value['actual_tokens'], boundary=self._check)
            else:
                require(value['faa_backward'] == b'', D.UNKNOWN_COMMIT)
        if retained:
            require(self.archive.index(value['checkpoint'])['observation'] == after, D.REFUSED_DIGEST)
            from mesh.runtime.fleet_native_replay_clock import validate_rates
            calls = validate_rates(self, original['seq'])
            require(value['actual_tokens'] == 0 or bool(calls), D.UNKNOWN_COMMIT,
                'actual numerical operation lacks its original schedule operands')
            from mesh.runtime.fleet_formats.tensors import unpack
            require(all(unpack(raw)['step'] == before['steps'] and
                unpack(raw)['source']['original']['original_deadline'] == original['deadline']
                for _, raw, _ in calls), D.UNKNOWN_COMMIT)

    def _class_matches(self, current, original):
        from mesh.runtime.fleet_native_window import validate_class
        validate_class(current, client=self.client, run=S.RUN_OBJECTS.decode(self.inputs.run))
        require(all(current[key] == original[key] for key in
            ('binding', 'accumulation', 'microbatch_tokens', 'capability_limits', 'execution_recipe_id', 'run')),
            D.REFUSED_POLICY, 'numerical operation cannot replace its original qualified class')

    def _rows(self, *, budget=None):
        rows = self.journal.db.execute('SELECT seq,original,phase,result FROM native_numerical_observation '
            'ORDER BY seq').fetchall()
        require(len(rows) <= self.inputs.limit, D.REFUSED_LIMIT)
        for expected, (seq, raw, phase, result) in enumerate(rows, 1):
            if budget is not None:
                budget.check()
            original = cbor.decode(raw)
            self._original(original, seq)
            require(seq == expected and phase in ('PREPARED', 'CAPTURED', 'INPUT_VERIFIED') and
                len(raw) <= S.CONTROL_BYTES, D.UNKNOWN_COMMIT)
            if phase == 'PREPARED':
                require(seq == rows[-1][0] and result == b'', D.UNKNOWN_COMMIT)
            else:
                require(len(result) <= S.CONTROL_BYTES, D.UNKNOWN_COMMIT)
                self._result(cbor.decode(result), original)
        return rows

    def dispatch_deadline(self, proposed):
        budget = ReadBudget(proposed, self.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            self._check()
            return self.pulls.deadline(proposed) if self.pulls is not None else proposed

    def begin(self, *, deadline=None, productive_predecessor=None):
        """Open a dispatch within both the caller's budget and the signed workflow limit."""
        if deadline is not None:
            from mesh.runtime.fleet_verify import _deadline
            _deadline(deadline)
        self._check()
        require(self.backend is not None and self._active is None, D.UNKNOWN_COMMIT)
        self.require_settled()
        run = S.RUN_OBJECTS.decode(self.inputs.run)
        end = time.monotonic() + run['limits']['active_workflow_budget_ms'] / 1000
        if deadline is not None:
            end = min(end, deadline)
        end = self.dispatch_deadline(end)
        budget = ReadBudget(end, self.client.endpoint.cancel)
        budget.check()
        steps, tokens = self.backend.health()['optimizer_steps'], self.backend.progress().tokens
        previous = None
        if self.pulls is not None:
            from mesh.runtime.fleet_native_training_receipt import check_predecessor
            previous = check_predecessor(self, run, steps=steps, tokens=tokens, deadline=end)
        self.inputs.before_pull()
        pending = self.inputs.pending()
        with budget.locked(self.journal.lock):
            self._check()
            require(self._active is None, D.UNKNOWN_COMMIT)
            if productive_predecessor is not None:
                current = self.journal.db.execute('SELECT seq,result,original,phase FROM native_numerical_observation '
                                                  'ORDER BY seq DESC LIMIT 1').fetchone()
                row, head = productive_predecessor
                require(current == row and previous is not None and (head is None or previous.source_head_cid == head),
                        D.REFUSED_PREDECESSOR)
            if previous is not None:
                latest, = self.journal.db.execute('SELECT COALESCE(MAX(seq),0) FROM native_numerical_observation').fetchone()
                require(latest == previous.sequence and (self.backend.health()['optimizer_steps'], self.backend.progress().tokens)
                        == (steps, tokens), D.REFUSED_PREDECESSOR)
            attempt = _Attempt(end, pending[-1][0] if pending else 0, steps, tokens, get_ident(), previous)
            if previous is not None:
                require(previous.sequence < self.inputs.limit, D.REFUSED_LIMIT)
                attempt.pull_identity = self.pulls.start(previous, attempt, self.inputs.identity)
            self._active = attempt
            return attempt

    def before_pull(self):
        self._check()
        require(self._active is not None and self._active.thread == get_ident() and
            self._active.original is None, D.UNKNOWN_COMMIT,
            'native stream requires its original numerical dispatch scope before pulling')
        self.require_settled(pulling=self._active)
        ReadBudget(self._active.deadline, self.client.endpoint.cancel).check()

    def prepare(self, batch):
        """Called ONLY by the real stream, after durable input and BEFORE math."""
        from mesh.data.fleet_stream import TokenBatch
        self.before_pull()
        require(type(batch) is TokenBatch and batch.batch_id == self._active.last_batch_id + 1,
            D.REFUSED_PREDECESSOR)
        stream = self.backend.backend.stream if hasattr(self.backend, 'backend') else self.backend.provider
        body = self.inputs.observation(batch.batch_id, prepared=True)
        require(body == stream.input_observation(batch), D.REFUSED_DIGEST)
        end = self._active.deadline
        budget = ReadBudget(end, self.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            rows = self._rows()
            require(not rows or rows[-1][2] != 'PREPARED', D.UNKNOWN_COMMIT,
                'retain unknown original native numerical operation; never repeat device math')
            require(len(rows) < self.inputs.limit, D.REFUSED_LIMIT)
            current = self.client.request('NativeClass', {}, deadline=end)
            from mesh.participant.backends.spark import SparkAttachment
            if type(self.backend) is SparkAttachment:
                require(current['binding']['capacity_class'] == 'spark-gb10-128' and
                    current['execution_recipe_id'] == self.backend.backend.context.execution_recipe_id,
                    D.REFUSED_POLICY)
            else:
                require(current['binding']['capacity_class'] == 'm5max-128', D.REFUSED_POLICY)
            seq = len(rows) + 1
            checkpoint = None if self.archive is None else self.archive.writer(boundary=budget.check)
            if self.faa_basis:
                from mesh.runtime.fleet_native_faa_basis import installed, targets
                queries = targets(self.client, deadline=end, paired=self.faa_samples)
                # The cold and successor installs live beside this same rank's
                # durable grant stream. Bind the reader to its authenticated
                # subject independently of the backend's permission callbacks.
                subject = cbor.encode(dict(run_cid=ids.cid(self.inputs.run), source=self.inputs.source,
                    participant_id=self.client.context['participant_id'], incarnation=self.client.context['incarnation']))
                bases = installed(stream.client.path, subject, queries, current['source_head_cid'], budget)
            original = dict(v=1, seq=seq, before=capture(self.backend, pulling=True,
                    boundary=budget.check, checkpoint=checkpoint),
                last_batch_id=self._active.last_batch_id, class_source=current,
                deadline=cbor.f64be(end))
            if checkpoint is not None:
                original.update(v=2, checkpoint=checkpoint.finish(original['before']))
            if self.faa_basis:
                require(queries == targets(self.client, deadline=end, paired=self.faa_samples), D.HEAD_BELOW_FLOOR)
                original['faa_bases'] = bases
            self._class_matches(self.client.request('NativeClass', {}, deadline=end), current)
            require((original['before']['steps'], original['before']['productive_tokens']) ==
                (self._active.steps, self._active.tokens), D.REFUSED_PREDECESSOR)
            previous = self._active.predecessor
            if previous is not None and previous.sequence == 0:
                require(seq == 1 and original['before'] == previous.after, D.REFUSED_DIGEST,
                        'resident state differs from the certified first owner checkpoint')
            if previous is not None and previous.sequence:
                from mesh.control.native_faa_paging import round_history
                from mesh.runtime.fleet_native_faa_transition import verify_transition
                run = S.RUN_OBJECTS.decode(self.inputs.run)
                require(seq == previous.sequence + 1, D.REFUSED_PREDECESSOR)
                if round_history(run):
                    verify_transition(self, seq, original, run, previous.job, previous.after, budget)
                else:
                    require(original['before'] == previous.after, D.REFUSED_PREDECESSOR,
                            'resident state differs from the accepted productive predecessor')
            self._original(original, seq)
            raw = cbor.encode(original)
            require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
            self._check()
            budget.check()
            db = self.journal.db
            db.execute('BEGIN IMMEDIATE')
            try:
                if self.pulls is not None:
                    self.pulls.transition(seq, self._active.pull_identity, 'prepared')
                db.execute('INSERT INTO native_numerical_observation VALUES (?,?,?,?)',
                    (seq, raw, 'PREPARED', b''))
                budget.check()
                db.execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
            self._active.original = raw

    def finish(self, attempt, result):
        """Read the actual returned backend and original stream, never a callback count."""
        from mesh.participant.backends.spark import SparkAttachment
        is_spark = type(self.backend) is SparkAttachment
        if is_spark:
            from mesh.backends.spark_gb10.backend import StepResult
        else:
            from mesh.participant.backends.mlx import MLXParticipant, StepResult
            require(type(self.backend) is MLXParticipant, D.REFUSED_BINDING)
        self._check()
        require(type(attempt) is _Attempt and attempt is self._active and attempt.thread == get_ident()
                and type(result) is StepResult, D.REFUSED_BINDING)
        original = attempt.original
        if original is None:
            # Both concrete backends return before device math when pull has
            # no input. Check their actual counters; do not hash a full replica
            # or append one row for each idle poll. No math budget is renewed.
            require(result.batch_id is None and result.status in ('idle', 'waiting') and
                type(result.actual_tokens) is int and result.actual_tokens == 0 and
                (self.backend.health()['optimizer_steps'], self.backend.progress().tokens) ==
                (attempt.steps, attempt.tokens), D.UNKNOWN_COMMIT)
            if self.pulls is not None:
                budget = ReadBudget(attempt.deadline, self.client.endpoint.cancel)
                with budget.locked(self.journal.lock):
                    self.pulls.transition(attempt.predecessor.sequence + 1, attempt.pull_identity, 'waiting')
            self._active = None
            return None
        before = cbor.decode(original)
        budget = ReadBudget(cbor.from_f64be(before['deadline']), self.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            self._original(before, before['seq'])
            row = self.journal.db.execute('SELECT original,phase,result FROM native_numerical_observation '
                'WHERE seq=?', (before['seq'],)).fetchone()
            require(row == (original, 'PREPARED', b''), D.UNKNOWN_COMMIT)
            spark = before['before']['format'] == SPARK
            require(spark == is_spark, D.REFUSED_BINDING)
            current = self.client.request('NativeClass', {}, deadline=budget.deadline)
            self._class_matches(current, before['class_source'])
            actual = result.actual_tokens
            committed = result.optimizer_applied if spark else result.optimizer_committed
            batch = None
            require(type(result.batch_id) is int and result.batch_id == before['last_batch_id'] + 1,
                D.REFUSED_PREDECESSOR)
            batch = self.inputs.observation(result.batch_id)
            phase = 'CAPTURED'
            checkpoint = None if self.archive is None else self.archive.writer(boundary=budget.check)
            value = dict(after=capture(self.backend, boundary=budget.check, checkpoint=checkpoint),
                batch=batch, actual_tokens=actual,
                optimizer_committed=committed,
                class_source=self.client.request('NativeClass', {}, deadline=budget.deadline))
            if checkpoint is not None:
                value['checkpoint'] = checkpoint.finish(value['after'])
            if self.faa_backward:
                value['faa_backward'] = b'' if attempt.backward is None else attempt.backward
            if self.faa_samples:
                value['faa_samples'] = b'' if attempt.samples is None else attempt.samples
            self._result(value, before)
            self._check()
            budget.check()
            self.journal.db.execute('UPDATE native_numerical_observation SET phase=?,result=? WHERE seq=?',
                (phase, cbor.encode(value), before['seq']))
            self._active = None
            return value

    def resolve(self, seq, *, deadline, replay=False):
        """Authenticate original input receipts; numerical verification remains separate."""
        self._check()
        require(type(seq) is int and seq > 0, D.REFUSED_BINDING)
        budget = ReadBudget(deadline, self.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            rows = self._rows()
            require(seq <= len(rows) and rows[seq-1][2] in ('CAPTURED', 'INPUT_VERIFIED'), D.UNKNOWN_COMMIT)
            saved = rows[seq-1]
            value = cbor.decode(saved[3])
        if replay:
            batch, documents, source = self.inputs.resolve(value['batch']['batch_id'], deadline=deadline,
                                                          replay_batch=value['batch'])
        else:
            source = self.inputs.resolve(value['batch']['batch_id'], deadline=deadline)
        require(source['batch_digest'] == value['batch']['batch_digest'] and
            source['unmasked_input_positions'] == value['actual_tokens'], D.REFUSED_DIGEST)
        with budget.locked(self.journal.lock):
            self._check()
            current = self.journal.db.execute('SELECT seq,original,phase,result FROM native_numerical_observation '
                'WHERE seq=?', (seq,)).fetchone()
            require(current == saved, D.REFUSED_PREDECESSOR)
            budget.check()
            self.journal.db.execute("UPDATE native_numerical_observation SET phase='INPUT_VERIFIED' WHERE seq=?", (seq,))
        resolved = dict(original=cbor.decode(saved[1]), result=value, input=source)
        return (resolved, batch, documents) if replay else resolved

    def pending(self):
        self._check()
        with self.journal.lock:
            return [(seq, phase) for seq, _, phase, _ in self._rows()]

    def require_settled(self, verifying=None, *, pulling=None, budget=None):
        """An unresolved physical step blocks fold/install/transfer as well."""
        self._check()
        lock = self.journal.lock if budget is None else budget.locked(self.journal.lock)
        with lock:
            rows = self._rows(budget=budget)
            if self.pulls is not None:
                row = self.pulls.last()
                if row is not None:
                    latest = rows[-1][0] if rows else 0
                    require(row[0] == latest + int(row[4] != 'prepared'), D.UNKNOWN_COMMIT,
                            'productive pull differs from the last numerical operation')
                if row is not None and row[4] == 'pulling':
                    require(pulling is self._active and pulling is not None and
                            pulling.thread == get_ident() and row[1] == pulling.pull_identity,
                            D.UNKNOWN_COMMIT, 'original native input pull is unresolved')
            if self.verification is not None:
                self.verification.settled(verifying)
            require(not rows or rows[-1][2] != 'PREPARED', D.UNKNOWN_COMMIT,
                'unknown original native numerics require authoritative reconciliation')
            if budget is not None:
                budget.check()

    def close(self):
        if not self.closed:
            self.journal.close()
            self.backend, self.closed, self._active = None, True, None


def as_context(context):
    return {key: getattr(context, key) for key in ('run_genesis_id', 'run_id', 'lineage_id')}
