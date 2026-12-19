"""Same-boot native input observations retained BEFORE returning device input.

Neither a local ACK nor a verified input response is a numerical result or
productive-work authorization. Unknown execution stays unknown: an unresolved
prepared batch blocks a second pull, including after process reconstruction.
"""
from mesh.control import schema as S
from mesh.control.native_input_policy import validate
from mesh.node_supervisor.rank_bridge import RankClient
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class NativeInputJournal:
    def __init__(self, client, *, run, source, path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        require(type(client) is RankClient and S.binding_of(client.context) == S.binding_of(run)
            and ids.is_cid(source), D.REFUSED_BINDING)
        validate(run)
        self.client, self.run, self.source = client, S.RUN_OBJECTS.encode(run), source
        self.journal = OwnerRpcJournal(path)
        self.identity = cbor.encode(dict(run=self.run, source=source,
            participant_id=client.context['participant_id'], incarnation=client.context['incarnation']))
        self.limit = run['replay_window_keys']
        self.closed = False
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            with self.journal.lock:
                db = self.journal.db
                db.execute('CREATE TABLE IF NOT EXISTS native_input_identity '
                    '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
                old = db.execute('SELECT raw FROM native_input_identity WHERE id=1').fetchone()
                require(old is None or old[0] == self.identity, D.PAYLOAD_FORK)
                db.execute('INSERT OR IGNORE INTO native_input_identity VALUES (1,?)', (self.identity,))
                db.execute('CREATE TABLE IF NOT EXISTS native_input_observation '
                    '(batch_id INTEGER PRIMARY KEY, body BLOB NOT NULL, phase TEXT NOT NULL, result BLOB NOT NULL)')
                self._rows()
        except BaseException:
            self.journal.close()
            self.closed = True
            raise

    def _check(self):
        require(not self.closed and not self.client.endpoint.cancel.is_set(), D.REVOKED)
        require(self.journal.same_boot, D.UNKNOWN_COMMIT)

    def _rows(self):
        """Private recovery metadata cannot silently erase an unknown step."""
        from mesh.runtime.fleet_native_input import validate_observation
        rows = self.journal.db.execute('SELECT batch_id,body,phase,result FROM native_input_observation '
            'ORDER BY batch_id').fetchall()
        require(len(rows) <= self.limit, D.REFUSED_LIMIT)
        for expected, (bid, raw, phase, result) in enumerate(rows, 1):
            body = cbor.decode(raw)
            validate_observation(body)
            require(bid == expected == body['batch_id'] and len(raw) <= S.CONTROL_BYTES and
                phase in ('PREPARED','ACKED','INPUT_VERIFIED'), D.UNKNOWN_COMMIT)
            if phase == 'INPUT_VERIFIED':
                self._result(cbor.decode(result), body)
            else:
                require(result == b'' and (phase != 'PREPARED' or bid == rows[-1][0]), D.UNKNOWN_COMMIT)
        return rows

    def _result(self, result, body):
        require(type(result) is dict and set(result) == {'v','batch_id','batch_digest','input_tokens',
            'unmasked_input_positions','mask','document_lengths','source_head_cid','export_cid',
            'document_cid','grant_cids','completion_source_cids'} and
            type(result['v']) is int and result['v'] == 1 and type(result['batch_id']) is int and
            result['batch_id'] == body['batch_id'] and result['batch_digest'] == body['batch_digest'] and
            result['export_cid'] == self.source and ids.is_cid(result['source_head_cid']) and
            ids.is_cid(result['document_cid']) and type(result['mask']) is bytes and
            len(result['mask']) == body['rows']*4096 and set(result['mask']) <= {0,1} and
            type(result['input_tokens']) is int and result['input_tokens'] == len(result['mask']) and
            type(result['unmasked_input_positions']) is int and
            result['unmasked_input_positions'] == sum(result['mask']), D.REFUSED_BINDING)
        require(type(result['document_lengths']) is list and len(result['document_lengths']) == body['rows'] and
            all(type(row) is list and row and all(type(n) is int and n > 0 for n in row) and
                sum(row) == 4096 for row in result['document_lengths']), D.REFUSED_BINDING)
        for field in ('grant_cids','completion_source_cids'):
            require(type(result[field]) is list and 0 < len(result[field]) <= body['rows'] and
                all(ids.is_cid(cid) for cid in result[field]), D.REFUSED_BINDING)

    def before_pull(self):
        self._check()
        with self.journal.lock:
            rows = self._rows()
            require(not rows or rows[-1][2] != 'PREPARED', D.UNKNOWN_COMMIT,
                'retain the original native numerical operation before another pull')
            require(len(rows) < self.limit, D.REFUSED_LIMIT,
                'retain original input observations until their work is reconciled')

    def prepare(self, body):
        from mesh.runtime.fleet_native_input import validate_observation
        validate_observation(body)
        raw = cbor.encode(body)
        require(len(raw) <= S.CONTROL_BYTES and type(body.get('batch_id')) is int and
            0 < body['batch_id'] < (1 << 63), D.REFUSED_BINDING)
        with self.journal.lock:
            self.before_pull()
            db = self.journal.db
            last = db.execute('SELECT MAX(batch_id) FROM native_input_observation').fetchone()[0]
            require(body['batch_id'] == (1 if last is None else last+1), D.REFUSED_PREDECESSOR)
            # OwnerRpcJournal uses SQLite FULL synchronous durability. No
            # asynchronous hook or device call can precede this return.
            db.execute('INSERT INTO native_input_observation VALUES (?,?,?,?)',
                (body['batch_id'],raw,'PREPARED',b''))

    def acknowledge(self, body):
        self._check()
        raw = cbor.encode(body)
        with self.journal.lock:
            self._check()
            db = self.journal.db
            row = db.execute('SELECT body,phase FROM native_input_observation WHERE batch_id=?',
                (body['batch_id'],)).fetchone()
            require(row is not None and row == (raw,'PREPARED'), D.UNKNOWN_COMMIT)
            db.execute("UPDATE native_input_observation SET phase='ACKED' WHERE batch_id=?", (body['batch_id'],))

    def resolve(self, batch_id, *, deadline, replay_batch=None):
        self._check()
        budget = ReadBudget(deadline, self.client.endpoint.cancel)
        budget.check()
        require(type(batch_id) is int and batch_id > 0, D.REFUSED_BINDING)
        with budget.locked(self.journal.lock):
            row = self.journal.db.execute('SELECT body,phase FROM native_input_observation WHERE batch_id=?',
                (batch_id,)).fetchone()
            require(row is not None and row[1] in ('ACKED','INPUT_VERIFIED'), D.UNKNOWN_COMMIT)
            body = cbor.decode(row[0])
        # Every read, including a retained successful observation, repeats
        # the original live source, corpus, receipt and fence checks.
        if replay_batch is None:
            result = self.client.request('NativeBatchInputs', body, deadline=deadline)
        else:
            from mesh.runtime.fleet_native_replay_inputs import _batch
            # The two local journals must independently name the same original
            # coordinates. The replay RPC returns both bytes and their receipt
            # from the supervisor's qualified G/corpus reconstruction.
            require(row[0] == cbor.encode(replay_batch), D.REFUSED_PREDECESSOR)
            batch, documents, result = _batch(self.client, body, deadline=deadline)
        self._result(result, body)
        with budget.locked(self.journal.lock):
            self._check()
            saved = self.journal.db.execute('SELECT body,phase FROM native_input_observation WHERE batch_id=?',
                (batch_id,)).fetchone()
            require(saved == row, D.REFUSED_PREDECESSOR)
            budget.check()
            self.journal.db.execute("UPDATE native_input_observation SET phase='INPUT_VERIFIED',result=? "
                'WHERE batch_id=?', (cbor.encode(result),batch_id))
        return result if replay_batch is None else (batch, documents, result)

    def pending(self):
        self._check()
        with self.journal.lock:
            return [(bid, phase) for bid, _, phase, _ in self._rows()]

    def observation(self, batch_id, *, prepared=False):
        """Return the retained original input after the actual stream ACK.

        This is a local numerical-capture input, not an authenticated G reply.
        resolve still owns every original receipt/current-source check.
        """
        self._check()
        require(type(batch_id) is int and batch_id > 0 and type(prepared) is bool, D.REFUSED_BINDING)
        with self.journal.lock:
            rows = self._rows()
            require(batch_id <= len(rows) and
                (rows[batch_id-1][2] == 'PREPARED' and batch_id == len(rows) if prepared else
                 rows[batch_id-1][2] in ('ACKED', 'INPUT_VERIFIED')), D.UNKNOWN_COMMIT)
            return cbor.decode(rows[batch_id-1][1])

    def close(self):
        if not self.closed:
            self.journal.close()
            self.closed = True
