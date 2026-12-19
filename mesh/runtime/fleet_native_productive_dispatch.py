"""Dispatch physical native math under the original learner and owner receipt chain."""
import time

from mesh.control import schema as S
from mesh.participant.backends.base import LTTrainingDispatch
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class NativeProductiveTraining:
    """Local staging for G replay. Only the elected T5 observation settles a window."""

    def __init__(self, sender, journal):
        from mesh.control.native_training_policy import BLOCK_POLICY
        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
        from mesh.runtime.fleet_native_opening_numerical import enabled
        from mesh.runtime.fleet_native_sender import NativeReplaySender
        from mesh.runtime.fleet_provider import RankFleetProvider
        require(type(sender) is NativeReplaySender and type(sender.fleet) is RankFleetProvider
                and type(journal) is NativeNumericalJournal, D.REFUSED_BINDING)
        self.journal, self.fleet = journal, sender.fleet
        run = self.fleet.run
        require(journal.client is self.fleet.client and journal.backend is not None and journal.pulls is not None
                and journal.verification is not None and journal.inputs.run == S.RUN_OBJECTS.encode(run)
                and enabled(run) and run.get('native_training') == BLOCK_POLICY, D.REFUSED_POLICY)

    def dispatch(self):
        end = time.monotonic() + self.fleet.run['limits']['active_workflow_budget_ms'] / 1000
        return LTTrainingDispatch(self, self.journal.dispatch_deadline(end))

    def poll(self, execution):
        """Settle a commit that precedes the scheduled fold, without publishing a fold."""
        from mesh.runtime.fleet_native_fold_work import capture
        from mesh.runtime.native_productive_observation import OPERATION
        require(self.journal is execution._numerical, D.REFUSED_BINDING)
        check = ReadBudget(time.monotonic() + self.fleet.run['limits']['rpc_query_deadline_ms']/1000,
                           self.fleet.client.endpoint.cancel)
        with check.locked(self.journal.journal.lock):
            self.journal._check()
            db = self.journal.journal.db
            row = db.execute('SELECT seq,result,original,phase FROM native_numerical_observation '
                             'ORDER BY seq DESC LIMIT 1').fetchone()
            if row is None or row[3] != 'INPUT_VERIFIED' or not cbor.decode(row[1])['optimizer_committed']:
                return False
            seq = row[0]
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_productive_window'").fetchone():
                if db.execute('SELECT 1 FROM native_productive_window WHERE seq=?', (seq,)).fetchone():
                    return False
            end = cbor.from_f64be(cbor.decode(row[2])['deadline'])
        with self.fleet.client.operation_deadline(end) as end:
            budget = ReadBudget(end, self.fleet.client.endpoint.cancel)
            work = self.fleet.client.request(OPERATION, dict(v=4, sequence=seq), deadline=end)
            require(type(work) is dict and set(work) == {'block', 'sequence', 'parent', 'original', 'expiry_unix_ms'}
                    and work['sequence'] == seq, D.REFUSED_BINDING)
            capture(self.fleet, execution, work, budget)
            budget.check()
        return True

    def prepare(self, *, before_tokens, deadline):
        budget = ReadBudget(deadline, self.fleet.client.endpoint.cancel)
        with budget.locked(self.journal.journal.lock):
            self.journal._check()
            row = self.journal.journal.db.execute(
                'SELECT seq,result,original,phase FROM native_numerical_observation ORDER BY seq DESC LIMIT 1'
            ).fetchone()
        head = None
        if row is not None:
            seq, result, original, phase = row
            require(phase == 'INPUT_VERIFIED', D.UNKNOWN_COMMIT)
            measured = cbor.decode(result)
            require(measured['after']['productive_tokens'] == before_tokens, D.REFUSED_PREDECESSOR)
            if measured['optimizer_committed']:
                head = self._settled(seq, measured, cbor.decode(original), budget)
        # begin verifies the entire G/T58 prefix (or the certified E1), the
        # physical predecessor and the original pull allocation before math.
        return self.journal.begin(deadline=budget.deadline, productive_predecessor=(row, head))

    def _settled(self, seq, measured, original, budget):
        from mesh.runtime.native_productive_observation import OPERATION
        with budget.locked(self.journal.journal.lock):
            self.journal._check()
            db = self.journal.journal.db
            tables = db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('native_productive_window','native_productive_stamp')").fetchall()
            retained = None if len(tables) != 2 else db.execute(
                'SELECT s.parent,s.packet,s.stamp,w.stamp_cid,w.evidence FROM native_productive_stamp s '
                'JOIN native_productive_window w ON w.seq=s.seq WHERE s.seq=?', (seq,)).fetchone()
        require(retained is not None, D.RETRY_UNAVAILABLE, 'original optimizer window awaits its owner observation')
        parent, packet, raw, stamp_cid, evidence = retained
        require(ids.cid(raw) == stamp_cid, D.REFUSED_DIGEST)
        window = cbor.decode(evidence)
        require(type(window) is dict and window.get('last') == seq
                and window.get('after') == measured['after']['productive_tokens'], D.REFUSED_DIGEST)
        record = cbor.decode(raw)
        stamp = record.get('snapshot') if type(record) is dict else None
        require(type(stamp) is dict and stamp.get('actual_tokens') == measured['actual_tokens']
                and stamp.get('packet_digest') == ids.sha256(packet) and type(stamp.get('state_digest')) is bytes
                and stamp.get('capacity_class') == original['class_source']['binding']['capacity_class'], D.REFUSED_DIGEST)
        # A retained local stamp never authorizes another step by itself. E
        # reauthenticates the original packet or its already committed result.
        check = self.fleet.client.request(OPERATION, dict(v=3, packet=packet, parent=parent,
            owner_digest=stamp['state_digest']), deadline=budget.deadline)
        require(type(check) is dict and set(check) == {'v', 'source_head_cid', 'stamp', 'window'}
                and type(check['v']) is int and check['v'] == 3
                and ids.is_cid(check['source_head_cid'])
                and check['stamp'] == raw and cbor.encode(check['window']) == evidence, D.REFUSED_RECEIPT)
        budget.check()
        return check['source_head_cid']

    def observe(self, attempt, result, *, before_tokens, after_tokens, deadline):
        require(attempt.deadline <= deadline and attempt.tokens == before_tokens and
                after_tokens - before_tokens == result.actual_tokens, D.REFUSED_PREDECESSOR)
        measured = self.journal.finish(attempt, result)
        if measured is not None:
            require(measured['after']['productive_tokens'] == after_tokens, D.REFUSED_PREDECESSOR)
        # This is the actual local measurement that the installed sender must
        # submit for independent replay. It carries no LT credit on its own.
        return measured
