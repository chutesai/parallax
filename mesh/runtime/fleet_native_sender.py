"""Advance a captured native learner operation through ordinary installed control turns."""
import time

from mesh.control.native_learner_roster import trains
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_sender_state import OPERATION
from mesh.runtime.fleet_native_faa_samples import selected as measure_faa
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _same_effect(current, prior):
    fields = {'accepted','report','receipt','job_cid','training_cid','source_head_cid'}
    require(type(current) is dict and type(prior) is dict and set(current) == set(prior) == fields and
            current['accepted'] is prior['accepted'] is True and
            all(ids.is_cid(value['source_head_cid']) for value in (current, prior)) and
            all(current[k] == prior[k] for k in ('job_cid','report','receipt','training_cid')), D.REFUSED_RECEIPT)


def _check_progress(previous, job, report):
    """Link independently verified G reports to the original zero-counter history."""
    before = report['before']
    counters = ('productive_tokens', 'steps', 'microsteps')
    if previous is None:
        require(job['sequence'] == 1 and all(before[k] == 0 for k in counters), D.REFUSED_PREDECESSOR)
        return
    require(job['v'] == 3 and job['predecessor'] == {
        'sequence': previous['sequence'], 'record_cid': previous['checkpoint_cid']},
        D.REFUSED_PREDECESSOR, 'productive work refers to a different preceding G checkpoint')
    # A certified FAA install can replace numerical leaves at a clean
    # boundary. Its original G predecessor and progress counters still match.
    require(all(before[k] == previous['after'][k] for k in counters), D.REFUSED_PREDECESSOR,
            'productive counters are discontinuous across confirmed microsteps')


class NativeReplaySender:
    def __init__(self, fleet):
        self.fleet = fleet
        self.active = None
        self.confirmed = {}
        self.faa_candidate = None
        self.faa_checked = {}
        self.faa_certified = {}

    def _next(self, journal):
        check = ReadBudget(time.monotonic() + self.fleet.run['limits']['rpc_query_deadline_ms']/1000,
                           self.fleet.client.endpoint.cancel)
        with check.locked(journal.journal.lock):
            journal._check()
            db = journal.journal.db
            db.execute('CREATE TABLE IF NOT EXISTS native_replay_sender '
                       '(seq INTEGER PRIMARY KEY, original BLOB NOT NULL, peer BLOB NOT NULL, '
                       'assignment BLOB NOT NULL, stage TEXT NOT NULL, receipt BLOB NOT NULL)')
            rows = journal._rows()
            require(db.execute('SELECT 1 FROM native_replay_sender WHERE seq < 1 OR seq > ? LIMIT 1',
                               (len(rows),)).fetchone() is None, D.UNKNOWN_COMMIT,
                    'a retained learner replay has lost its numerical observation')
            previous = None
            for seq, before, phase, measured in rows:
                check.check()
                saved = db.execute('SELECT original,peer,assignment,stage,receipt FROM native_replay_sender '
                                   'WHERE seq=?', (seq,)).fetchone()
                if saved:
                    require(saved[3] in ('prepared','submit','checkpoint','training','confirmed') and
                            all(type(raw) is bytes and raw for raw in saved[:3]) and
                            (bool(saved[4]) == (saved[3] == 'confirmed')), D.UNKNOWN_COMMIT)
                if saved and saved[3] == 'confirmed':
                    from mesh.runtime.fleet_native_training_receipt import verify_local
                    require(phase == 'INPUT_VERIFIED' and bool(saved[4]), D.UNKNOWN_COMMIT)
                    job, report = verify_local(cbor.decode(saved[4]), self.fleet.run,
                        self.fleet.client.context['participant_id'], self.fleet.client.context['incarnation'],
                        seq, cbor.decode(saved[0]), cbor.decode(before)['before'], cbor.decode(measured))
                    _check_progress(previous, job, report)
                    previous = report
                    if self.confirmed.get(seq) != ids.sha256(saved[4]):
                        return seq, None, saved
                    continue
                require(phase in ('CAPTURED', 'INPUT_VERIFIED'), D.UNKNOWN_COMMIT)
                return seq, cbor.from_f64be(cbor.decode(before)['deadline']), saved
            check.check()
        return None

    def _relay(self, journal, seq, budget, saved):
        from mesh.runtime.fleet_native_recompute_source import NativeReplayProducer
        from mesh.runtime.fleet_native_replay_inputs import reconstruct
        if self.active is not None:
            relay, peer = self.active
            require(relay.producer.operation.sequence == seq and relay.deadline == budget.deadline and
                    saved is not None and (cbor.encode(relay.original), peer) == saved[:2], D.PAYLOAD_FORK)
            return self.active
        operation = reconstruct(journal, seq, deadline=budget.deadline)
        producer = NativeReplayProducer(operation, prepare=saved is None)
        if saved is None:
            peer = self.fleet.client.request('NativeGrantRelay', {}, deadline=budget.deadline)['peer_id']
            relay = producer.scheduled_relay(self.fleet, peer=peer)
            with budget.locked(journal.journal.lock):
                db = journal.journal.db
                db.execute('INSERT OR IGNORE INTO native_replay_sender VALUES (?,?,?,?,?,?)',
                           (seq, cbor.encode(relay.original), peer, producer.origin['assignment'], 'prepared', b''))
                retained = db.execute('SELECT original,peer,assignment FROM native_replay_sender WHERE seq=?',
                                      (seq,)).fetchone()
                require(retained == (cbor.encode(relay.original), peer, producer.origin['assignment']), D.PAYLOAD_FORK)
        else:
            relay, peer = self._recover(producer, saved)
        self.active = relay, peer
        return self.active

    def _recover(self, producer, saved):
        raw, peer, assignment, _, _ = saved
        original = cbor.decode(raw)
        producer.recover_assignment(assignment, original)
        job = envelope.open_envelope(original['job'])['_body']
        selection = producer.select_worker(participant_id=job['worker_pid'], incarnation=job['worker_inc'],
                                           join_certificate=original['worker_join_certificate'])
        relay = producer.relay(selection, self.fleet)
        require(relay.original == original, D.PAYLOAD_FORK)
        return relay, peer

    def poll_faa(self, numerical):
        if not measure_faa(self.fleet.run):
            return False
        context = self.fleet.client.context
        if not trains(self.fleet.run, context['participant_id'], context['incarnation']):
            return False
        from mesh.runtime.fleet_native_faa_sender import poll
        return poll(self, numerical)

    def poll(self, numerical):
        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
        fleet = self.fleet
        identity = fleet.client.context
        if not trains(fleet.run, identity['participant_id'], identity['incarnation']):
            return False
        require(type(numerical) is NativeNumericalJournal and numerical.client is fleet.client,
                D.RETRY_UNAVAILABLE, 'installed numerical operation journal required')
        current = self._next(numerical)
        if current is None:
            return False
        seq, end, saved = current
        if end is None:
            return self._reconcile_confirmed(numerical, seq, saved)
        budget = ReadBudget(end, fleet.client.endpoint.cancel)
        budget.check()
        try:
            relay, peer = self._relay(numerical, seq, budget, saved)
        except DynError as exc:
            # The signed work and the original input receipts may reach the
            # installed cut on different turns. The job signer itself retains
            # its exact first request. No external mutation was sent here.
            return self._wait_read(exc, budget)
        return self._advance(numerical, seq, relay, peer, budget)

    def _reconcile_confirmed(self, numerical, seq, saved):
        # A stored trainer report proves the local observation. On restart
        # also obtain the actual G/T58 effect before skipping this sequence.
        # This is a new read of completed work, with no mutation allocation.
        from mesh.runtime.fleet_native_training_receipt import OPERATION as receipt
        fleet = self.fleet
        budget = ReadBudget(time.monotonic() + fleet.run['limits']['rpc_query_deadline_ms']/1000,
                            fleet.client.endpoint.cancel)
        original = cbor.decode(saved[4])
        try:
            current = fleet.client.request(receipt, dict(sequence=seq), deadline=budget.deadline)
        except DynError as exc:
            return self._wait_read(exc, budget)
        _same_effect(current, original)
        with budget.locked(numerical.journal.lock):
            numerical._check()
            row = numerical.journal.db.execute("SELECT original,peer,assignment,stage,receipt "
                "FROM native_replay_sender WHERE seq=?", (seq,)).fetchone()
            require(row == saved, D.PAYLOAD_FORK)
            self.confirmed[seq] = ids.sha256(saved[4])
        return True

    @staticmethod
    def _wait_read(error, budget):
        if error.status not in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_STALE):
            raise error
        budget.check()
        budget.cancel.wait(min(.05, max(0, budget.deadline-time.monotonic())))
        budget.check()
        return True

    def _advance(self, numerical, seq, relay, peer, budget):
        fleet, end = self.fleet, budget.deadline
        budget.check()
        try:
            hint = fleet.client.request(OPERATION, dict(original=relay.original), deadline=end)
        except DynError as exc:
            return self._wait_read(exc, budget)
        require(type(hint) is dict and set(hint) == {'stage', 'job_cid'} and
                hint['job_cid'] == ids.cid(relay.original['job']), D.REFUSED_RECEIPT)
        stage = hint['stage']
        if stage == 'confirm':
            accepted = relay.accepted_training()
            require(accepted is not None, D.REFUSED_PREDECESSOR)
            with budget.locked(numerical.journal.lock):
                numerical._check()
                db = numerical.journal.db
                job = cbor.encode(relay.original)
                result = cbor.encode(accepted)
                changed = db.execute("UPDATE native_replay_sender SET stage='confirmed',receipt=? "
                                     "WHERE seq=? AND original=? AND stage!='confirmed'", (result, seq, job))
                if not changed.rowcount:
                    row = db.execute("SELECT receipt FROM native_replay_sender WHERE seq=? AND original=? "
                                     "AND stage='confirmed'", (seq, job)).fetchone()
                    require(row is not None, D.PAYLOAD_FORK)
                    result = row[0]
                    _same_effect(cbor.decode(result), accepted)
                self.confirmed[seq] = ids.sha256(result)
            if measure_faa(fleet.run) and relay.producer.result['optimizer_committed']:
                self.faa_candidate = relay, peer
            self.active = None
            return True
        require(stage in ('submit', 'verifying', 'checkpoint', 'training', 'projecting'), D.REFUSED_BINDING)
        if stage in ('submit', 'checkpoint', 'training'):
            # Claim BEFORE preparing any transport frame. A lost reply or rank
            # restart can only advance from the actual accepted G effect. Never
            # purchase a second mutation window from a stale discovery hint.
            previous = ('prepared',) if stage == 'submit' else (
                ('prepared', 'submit') if stage == 'checkpoint' else ('prepared', 'submit', 'checkpoint'))
            with budget.locked(numerical.journal.lock):
                numerical._check()
                db = numerical.journal.db
                placeholders = ','.join('?' for _ in previous)
                changed = db.execute(f'UPDATE native_replay_sender SET stage=? WHERE seq=? AND original=? '
                    f'AND stage IN ({placeholders})', (stage, seq, cbor.encode(relay.original), *previous)).rowcount
            if changed:
                action = {'submit': relay.submit, 'checkpoint': relay.checkpoint, 'training': relay.training}[stage]
                action(peer=peer)
                return True
        budget.check()
        fleet.client.endpoint.cancel.wait(min(.05, max(0, end-time.monotonic())))
        budget.check()
        return True
