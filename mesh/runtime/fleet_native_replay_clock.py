"""Original committed clock operands for actual native scheduler calls.

Pure samples use a bounded process-local cache, so idle G backoff creates no
durable numerical history. Only a sample selected by a real schedule call is
retained, under the original numerical operation/deadline. Caller-supplied
clock values, elapsed time and numerical digests never authenticate a sample.
This provides replay INPUTS, not independently verified numerical work.
"""
from collections import OrderedDict
from copy import deepcopy
import os
import time

from mesh.control import schema as S
from mesh.control.native_replay_policy import validate as policy
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
from mesh.runtime.fleet_native_grant_reads import read_grant_cut
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


OPERATIONS = frozenset(('NativeReplayClock', 'NativeReplayClockBind', 'NativeReplayClockRead'))


def request(fleet, op, body, *, deadline, cancel):
    run = fleet.learner.run_object
    p = policy(run)
    require(op in OPERATIONS and type(body) is dict, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    cut = read_grant_cut(fleet, budget, qualify=True)
    root, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
    if op == 'NativeReplayClock':
        if p['v'] == 1:
            require(body == {}, D.REFUSED_BINDING)
            result = dict(v=1, sample=os.urandom(32), clock=cut.clock_source(), export_cid=root,
                source_head_cid=cut.head_cid, run=S.RUN_OBJECTS.encode(run),
                participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
                sampled_at=cbor.f64be(time.monotonic()))
        else:
            from mesh.runtime.native_replay_clock import query
            from mesh.control.native_replay_clock import verify
            require(set(body) == {'operation', 'original_deadline'} and
                type(body['operation']) is int and 0 < body['operation'] <= run['replay_window_keys'] and
                type(body['original_deadline']) is bytes and len(body['original_deadline']) == 8,
                D.REFUSED_BINDING)
            end = cbor.from_f64be(body['original_deadline'])
            sampled = time.monotonic()
            require(sampled < end <= sampled + run['limits']['active_workflow_budget_ms']/1000,
                D.REFUSED_DEADLINE)
            budget = ReadBudget(min(deadline, end), cancel)
            sample = os.urandom(32)
            raw = query(fleet, dict(kind='native-replay-clock', operation=body['operation'], sample=sample,
                lifetime_ms=int((end-sampled)*1000),
                join_certificate=fleet.learner.session.join.reply['join_cert']), budget=budget)
            # Network work must finish before reacquiring a fresh source cut.
            cut = read_grant_cut(fleet, budget, qualify=True)
            current_root, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
            require(current_root == root, D.REFUSED_PREDECESSOR)
            certificate = verify(raw, cut, participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
                source=root, operation=body['operation'], now_ms=time.time_ns()//1_000_000)
            require(certificate['sample'] == sample, D.REFUSED_BINDING)
            result = dict(v=2, sample=sample, clock=certificate['clock'], export_cid=root,
                source_head_cid=certificate['source_head_cid'], run=S.RUN_OBJECTS.encode(run),
                participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
                sampled_at=cbor.f64be(sampled), certificate=raw)
    else:
        require(set(body) == ({'operation', 'ordinal', 'sample', 'original_deadline'}
                if op == 'NativeReplayClockBind' else {'operation', 'ordinal'}) and
            type(body['operation']) is int and 0 < body['operation'] <= run['replay_window_keys'] and
            type(body['ordinal']) is int and 0 < body['ordinal'] <= p['max_clock_samples'], D.REFUSED_BINDING)
        if op == 'NativeReplayClockBind':
            require(type(body['sample']) is bytes and len(body['sample']) == 32 and
                type(body['original_deadline']) is bytes and len(body['original_deadline']) == 8,
                D.REFUSED_BINDING)
            original_end = cbor.from_f64be(body['original_deadline'])
            require(time.monotonic() < original_end < float('inf'), D.REFUSED_DEADLINE)
            budget = ReadBudget(min(deadline, original_end), cancel)
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS trainer_native_replay_clock '
            '(operation INTEGER NOT NULL, ordinal INTEGER NOT NULL, request BLOB NOT NULL, '
            'value BLOB NOT NULL, PRIMARY KEY(operation,ordinal))')
        cache = getattr(fleet, '_native_replay_clock_samples', None)
        if cache is None:
            cache = fleet._native_replay_clock_samples = OrderedDict()
        if op == 'NativeReplayClock':
            cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
            cache[result['sample']] = cbor.encode(result)
            while len(cache) > p['max_clock_samples']:
                cache.popitem(last=False)
            return result
        saved = db.execute('SELECT request,value FROM trainer_native_replay_clock WHERE operation=? AND ordinal=?',
            (body['operation'], body['ordinal'])).fetchone()
        original = None
        if saved is not None:
            original = cbor.decode(saved[0])
            require(op == 'NativeReplayClockRead' or cbor.encode(body) == saved[0], D.PAYLOAD_FORK)
            result = cbor.decode(saved[1])
        else:
            require(op == 'NativeReplayClockBind', D.RETRY_UNAVAILABLE,
                'original numerical clock operand has not been retained')
            raw = cache.get(body['sample'])
            require(raw is not None, D.RETRY_UNAVAILABLE,
                'original clock sample unavailable; never replace an operand after process loss')
            result = cbor.decode(raw)
            previous = db.execute('SELECT ordinal FROM trainer_native_replay_clock WHERE operation=? '
                'ORDER BY ordinal DESC LIMIT 1', (body['operation'],)).fetchone()
            require(body['ordinal'] == (previous[0] + 1 if previous else 1), D.REFUSED_PREDECESSOR)
            require(db.execute('SELECT COUNT(*) FROM trainer_native_replay_clock').fetchone()[0] <
                run['replay_window_keys'], D.REFUSED_LIMIT)
            require(original_end <= time.monotonic() + run['limits']['active_workflow_budget_ms'] / 1000,
                D.REFUSED_DEADLINE)
            original = body
    require(type(result) is dict and set(result) == {'v', 'sample', 'clock', 'export_cid',
        'source_head_cid', 'run', 'participant_id', 'incarnation', 'sampled_at'} |
        ({'certificate'} if p['v'] == 2 else set()) and type(result['v']) is int and
        result['v'] == p['v'] and result['sample'] == original['sample'] and result['export_cid'] == root and
        result['run'] == S.RUN_OBJECTS.encode(run) and
        (result['participant_id'], result['incarnation']) == (fleet.learner.pid, fleet.learner.inc) and
        ids.is_cid(result['source_head_cid']), D.REFUSED_BINDING)
    end = cbor.from_f64be(original['original_deadline'])
    sampled_at = cbor.from_f64be(result['sampled_at'])
    require(0 < sampled_at <= time.monotonic() < end <= sampled_at +
        run['limits']['active_workflow_budget_ms'] / 1000, D.REFUSED_DEADLINE)
    if p['v'] == 2:
        from mesh.control.native_replay_clock import verify
        value = verify(result['certificate'], cut, participant_id=fleet.learner.pid,
            incarnation=fleet.learner.inc, source=root, operation=original['operation'],
            now_ms=time.time_ns()//1_000_000)
        require(value['sample'] == result['sample'] and value['clock'] == result['clock'] and
            value['source_head_cid'] == result['source_head_cid'], D.REFUSED_DIGEST)

    # Signature/source reads run without either local signing/journal lock.
    cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        current = db.execute('SELECT request,value FROM trainer_native_replay_clock WHERE operation=? AND ordinal=?',
            (body['operation'], body['ordinal'])).fetchone()
        require(current == saved, D.REFUSED_PREDECESSOR)
        if saved is None:
            require(cache.get(body['sample']) == cbor.encode(result), D.REFUSED_PREDECESSOR)
            previous = db.execute('SELECT ordinal FROM trainer_native_replay_clock WHERE operation=? '
                'ORDER BY ordinal DESC LIMIT 1', (body['operation'],)).fetchone()
            require(body['ordinal'] == (previous[0] + 1 if previous else 1), D.REFUSED_PREDECESSOR)
            require(db.execute('SELECT COUNT(*) FROM trainer_native_replay_clock').fetchone()[0] <
                run['replay_window_keys'], D.REFUSED_LIMIT)
        cut._participant_fences(); cut._check_current(); budget.check()
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        if saved is None:
            if p['v'] == 2:
                from mesh.control.native_replay_clock import MAX_METADATA_BYTES
                total = db.execute('SELECT COALESCE(SUM(length(request)+length(value)),0) '
                    'FROM trainer_native_replay_clock').fetchone()[0]
                require(total + len(cbor.encode(body)) + len(cbor.encode(result)) <= MAX_METADATA_BYTES,
                    D.REFUSED_LIMIT, 'retain original clock operands within the transport reserve')
            db.execute('INSERT INTO trainer_native_replay_clock VALUES (?,?,?,?)',
                (body['operation'], body['ordinal'], cbor.encode(body), cbor.encode(result)))
        return dict(result, original=original)


class NativeReplayClockSource:
    """Trusted installed composition over the real clock and numerical journal."""
    def __init__(self, numerical, fallback):
        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
        require(type(numerical) is NativeNumericalJournal and numerical.archive is not None and
            callable(fallback), D.REFUSED_BINDING)
        self.numerical, self.fallback = numerical, fallback
        self.samples = []
        self.attempt = None
        self.ordinal = 0
        with numerical.journal.lock:
            numerical.journal.db.execute('CREATE TABLE IF NOT EXISTS native_replay_rate '
                '(operation INTEGER NOT NULL, ordinal INTEGER NOT NULL, original BLOB NOT NULL, '
                'result BLOB NOT NULL, PRIMARY KEY(operation,ordinal))')

    def __call__(self):
        n = self.numerical
        n._check()
        active = n._active
        if active is None:
            return self.fallback()
        if self.attempt is not active:
            self.samples, self.ordinal, self.attempt = [], 0, active
        body = {}
        if n.archive.policy['v'] == 2:
            if active.original is None:
                return self.fallback()
            original = cbor.decode(active.original)
            body = dict(operation=original['seq'], original_deadline=original['deadline'])
        value = n.client.request('NativeReplayClock', body, deadline=active.deadline)
        # Keep the EXACT original object returned to the backend. A matching
        # caller-created dictionary cannot select an operand by self hash.
        clock = deepcopy(value['clock'])
        self.samples.append((clock, value))
        limit = n.archive.policy['max_clock_samples']
        if len(self.samples) > limit:
            self.samples.pop(0)
        return clock

    def before_rate(self, schedule, step, clock):
        from mesh.runtime.fleet_native_schedule import NativeSchedule
        n = self.numerical
        n._check()
        active = n._active
        require(type(schedule) is NativeSchedule and active is not None and self.attempt is active and
            active.original is not None, D.UNKNOWN_COMMIT,
            'actual native schedule requires its retained before-math numerical operation')
        original = cbor.decode(active.original)
        budget = ReadBudget(cbor.from_f64be(original['deadline']), n.client.endpoint.cancel)
        selected = [row for candidate, row in self.samples if candidate is clock]
        require(len(selected) == 1 and selected[0]['clock'] == clock, D.REFUSED_AUTH,
            'native rate operand must be the exact original committed clock observation')
        ordinal = self.ordinal + 1
        require(ordinal <= n.archive.policy['max_clock_samples'], D.REFUSED_LIMIT)
        body = dict(operation=original['seq'], ordinal=ordinal, sample=selected[0]['sample'],
            original_deadline=original['deadline'])
        source = n.client.request('NativeReplayClockBind', body, deadline=budget.deadline)
        require(source == dict(selected[0], original=body), D.REFUSED_DIGEST)
        state_cid = n.archive.put(pack(schedule.state_dict()), boundary=budget.check)
        value = pack(dict(step=step, source=source, schedule=state_cid))
        require(len(value) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        value_cid = n.archive.put(value, boundary=budget.check)
        with budget.locked(n.journal.lock):
            n.journal.db.execute('INSERT INTO native_replay_rate VALUES (?,?,?,?)',
                (original['seq'], ordinal, value_cid, b''))
        self.ordinal = ordinal
        return original['seq'], ordinal, value_cid, budget

    def after_rate(self, token, schedule, value):
        n = self.numerical
        operation, ordinal, original, budget = token
        n._check()
        state_cid = n.archive.put(pack(schedule.state_dict()), boundary=budget.check)
        result = n.archive.put(pack(dict(value=value, schedule=state_cid)), boundary=budget.check)
        with budget.locked(n.journal.lock):
            saved = n.journal.db.execute('SELECT original,result FROM native_replay_rate '
                'WHERE operation=? AND ordinal=?', (operation, ordinal)).fetchone()
            require(saved == (original, b''), D.UNKNOWN_COMMIT)
            budget.check()
            n.journal.db.execute('UPDATE native_replay_rate SET result=? WHERE operation=? AND ordinal=?',
                (result, operation, ordinal))


def validate_rates(numerical, operation, *, boundary=lambda: None):
    """Read retained actual scheduler operands; no numerical-work authority."""
    rows = numerical.journal.db.execute('SELECT ordinal,original,result FROM native_replay_rate '
        'WHERE operation=? ORDER BY ordinal', (operation,)).fetchall()
    require(len(rows) <= numerical.archive.policy['max_clock_samples'], D.REFUSED_LIMIT)
    expanded = []
    for ordinal, original_cid, result_cid in rows:
        boundary()
        require(ordinal > 0 and ids.is_cid(original_cid) and ids.is_cid(result_cid), D.UNKNOWN_COMMIT,
            'original numerical schedule call did not return; retain its unknown operation')
        raw = numerical.archive.read(original_cid, boundary=boundary)
        result = numerical.archive.read(result_cid, boundary=boundary)
        require(len(raw) <= S.CONTROL_BYTES and len(result) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        original, after = unpack(raw), unpack(result)
        require(type(original) is dict and set(original) == {'step', 'source', 'schedule'} and
            type(original['step']) is int and original['step'] >= 0 and ids.is_cid(original['schedule']) and
            type(after) is dict and set(after) == {'value', 'schedule'} and
            type(after['value']) is float and 0 <= after['value'] < float('inf') and
            ids.is_cid(after['schedule']), D.UNKNOWN_COMMIT)
        source = original['source']
        require(type(source) is dict and set(source) == {'v', 'sample', 'clock', 'export_cid',
            'source_head_cid', 'run', 'participant_id', 'incarnation', 'sampled_at', 'original'} |
            ({'certificate'} if numerical.archive.policy['v'] == 2 else set()) and
            type(source['v']) is int and source['v'] == numerical.archive.policy['v'] and
            source['run'] == numerical.inputs.run and source['export_cid'] == numerical.inputs.source and
            (source['participant_id'], source['incarnation']) ==
                (numerical.client.context['participant_id'], numerical.client.context['incarnation']) and
            type(source['original']) is dict and set(source['original']) ==
                {'operation', 'ordinal', 'sample', 'original_deadline'} and
            source['original']['operation'] == operation and source['original']['ordinal'] == ordinal and
            source['original']['sample'] == source['sample'], D.UNKNOWN_COMMIT)
        expanded.append((ordinal, raw, result))
    require([row[0] for row in rows] == list(range(1, len(rows) + 1)), D.UNKNOWN_COMMIT)
    return expanded
