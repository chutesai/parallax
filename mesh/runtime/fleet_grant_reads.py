"""Resolve successful original CPU grants only from their accepted G source.

A reply is a delivery hint. It never stands in for a range, original issue
receipt or permission. Its pending identity survives until the trainer's
durable acknowledgement; waiting cannot reissue, re-sign or extend a grant.
"""
import time

from mesh.control import schema as S,txn as T
from mesh.data import grants as G
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


_DELIVERY_ROW = 'SELECT request,reply FROM trainer_cpu_issued_range WHERE range_id=?'


class CpuIssuedRanges:
    def __init__(self,fleet):
        require('cpu_execution' in fleet.learner.run_object,D.REFUSED_POLICY)
        self._open_grant_journal(fleet)

    def _open_grant_journal(self, fleet):
        self.fleet = fleet
        with fleet.journal.lock:
            fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_cpu_dispatch '
                '(method TEXT, identity TEXT, raw BLOB NOT NULL, end_ns INTEGER NOT NULL, '
                'refusal INTEGER, auth BLOB, PRIMARY KEY(method,identity))')
            fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_cpu_issued_range '
                '(range_id TEXT PRIMARY KEY, request BLOB NOT NULL, reply BLOB NOT NULL)')
            fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_cpu_grant_route '
                '(range_id TEXT PRIMARY KEY, peer BLOB NOT NULL)')

    def _id(self,request):
        f=self.fleet
        require(type(request) is dict and set(request) == {'participant_id','incarnation','request_seq'}
            and (request['participant_id'],request['incarnation']) == (f.learner.pid,f.learner.inc)
            and type(request['request_seq']) is int and request['request_seq'] >= 0,D.REFUSED_BINDING)
        return T.payload_hash(dict(request,**S.binding_of(f.learner.run_object))).hex()[:32]

    def remember(self, request, reply, *, budget=None):
        from mesh.runtime.fleet_state_transfer import _bounded_statements

        if budget is None:
            deadline, cancel = self.fleet.learner._wire.request_context
            if deadline is None:
                deadline = time.monotonic() + self.fleet.learner.run_object['limits']['rpc_submit_deadline_ms'] / 1000
            budget = ReadBudget(deadline, cancel)
        require(reply.ok, D.REFUSED_STATE)
        rid = self._id(request)
        from mesh.control import learner_tier as _LT
        from mesh.data.trainer import issue_reply_carries_range
        tier_on = _LT.is_enabled(self.fleet.learner.run_object)
        # The relay puts the issued range into its reply with the learner tier AND with light heads
        # (trainer.issue_reply_carries_range). It is accepted here exactly where the relay sends it.
        inline_on = issue_reply_carries_range(self.fleet.learner.run_object)
        core_reply = (
            {k: v for k, v in reply.body.items() if k != 'range'}
            if (inline_on and isinstance(reply.body, dict) and 'range' in reply.body)
            else reply.body
        )
        G.REPLY_BODY.validate(dict(core_reply, v=1))
        require(core_reply['range_id'] == rid, D.REFUSED_BINDING, 'Issue reply differs from its original request identity')
        if inline_on and isinstance(reply.body, dict) and 'range' in reply.body:
            grant = reply.body['range']
            G.RANGE.validate(grant)
            require(
                grant['range_id'] == rid
                and (grant['participant_id'], grant['incarnation'], grant['request_seq'])
                == (request['participant_id'], request['incarnation'], request['request_seq']),
                D.REFUSED_BINDING,
                'inline Issue range differs from its original request identity',
            )
        # Without the learner tier the delivery record holds the reply without the range, the form the
        # receipt read-back (resolve) records for the same request: the two must never differ (the
        # record refuses a second, different reply as a payload fork).
        request_raw, reply_raw = cbor.encode(request), cbor.encode(reply.body if tier_on else core_reply)
        observed = getattr(self.fleet.learner._wire, 'last_reply', None)
        peer = observed[3] if observed is not None and observed[:3] == ('DynGrant', 'Issue', request_raw) else None
        journal = self.fleet.journal
        with self.fleet.live_journal(budget), budget.locked(journal.lock), _bounded_statements(
                journal.db, budget.deadline, budget.cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                old = execute(_DELIVERY_ROW, (rid,)).fetchone()
                require(old is None or old == (request_raw, reply_raw), D.PAYLOAD_FORK)
                if old is None:
                    count, = execute('SELECT COUNT(*) FROM trainer_cpu_issued_range').fetchone()
                    require(count < self.fleet.learner.run_object['max_outstanding_ranges'], D.REFUSED_LIMIT)
                    execute('INSERT INTO trainer_cpu_issued_range VALUES (?,?,?)', (rid, request_raw, reply_raw))
                # A route hint records only the actual serving peer.
                if 'cpu_execution' in self.fleet.learner.run_object and type(peer) is bytes and peer:
                    ids.pubkey_from_peer_id(peer)
                    count, = execute('SELECT COUNT(*) FROM trainer_cpu_grant_route').fetchone()
                    limit = S.cpu_qualification_steps(self.fleet.learner.run_object)
                    require(count < limit or execute('SELECT 1 FROM trainer_cpu_grant_route WHERE range_id=?',
                                                     (rid,)).fetchone(), D.REFUSED_LIMIT)
                    execute('INSERT OR REPLACE INTO trainer_cpu_grant_route VALUES (?,?)', (rid, peer))
                execute('COMMIT')
            finally:
                if journal.db.in_transaction:
                    journal.db.execute('ROLLBACK')
        from mesh.runtime.cpu_grant_probe_evidence import retain
        retain(self.fleet, request, budget=budget)

    def route(self, rid, *, deadline=None, cancel=None):
        require(ids.is_hex32(rid),D.REFUSED_BINDING)
        end = time.monotonic() + self.fleet.learner.run_object['limits']['rpc_query_deadline_ms'] / 1000
        budget = ReadBudget(end if deadline is None else min(end, deadline), cancel)
        with self.fleet.live_journal(budget), self.fleet.journal._reader(budget) as execute:
            row = execute('SELECT peer FROM trainer_cpu_grant_route WHERE range_id=?', (rid,)).fetchone()
        if row is None:return None
        ids.pubkey_from_peer_id(row[0])
        return row[0]

    def pending(self,rid):
        with self.fleet.journal.lock:
            return self._pending(self.fleet.journal.db.execute, rid)

    @staticmethod
    def _pending(execute, rid):
        row = execute('SELECT request,reply FROM trainer_cpu_issued_range WHERE range_id=?', (rid,)).fetchone()
        return None if row is None else (cbor.decode(row[0]),cbor.decode(row[1]))

    def acknowledge(self, request, *, budget):
        from mesh.runtime.fleet_state_transfer import _bounded_statements

        rid = self._id(request)
        journal = self.fleet.journal
        with self.fleet.live_journal(budget), budget.locked(journal.lock), _bounded_statements(
                journal.db, budget.deadline, budget.cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                row = self._pending(execute, rid)
                require(row is None or row[0] == request, D.PAYLOAD_FORK)
                execute('DELETE FROM trainer_cpu_issued_range WHERE range_id=?', (rid,))
                execute('COMMIT')
            finally:
                if journal.db.in_transaction:
                    journal.db.execute('ROLLBACK')

    def resolve(self,request,*,deadline,cancel):
        """Read the original accepted G effect; absence never proves abort."""
        from mesh.data.trainer import Reply
        rid=self._id(request)
        budget=ReadBudget(deadline,cancel)
        budget.check()
        self.fleet.learner._check()
        cut=self.fleet.reads.cut(deadline=deadline,cancel=cancel)
        cut._source('grants','0')
        member=cut.current_participant(request['participant_id']).value
        session=cut.session(request['participant_id'],request['incarnation']).value
        subject=next((s for s in cut._run['cpu_execution']['subjects']
            if s['participant_id'] == request['participant_id']),None)
        require(subject is not None and
            (member['incarnation'],member['status'],member['node_pubkey']) ==
            (request['incarnation'],'live',subject['node_pubkey'])
            and int(session['lease_id']) > 0 and time.time_ns()//1_000_000 < session['fresh_until'],D.REFUSED_AUTH)
        key=S.rest('request-index',request['participant_id'],request['incarnation'])
        if ('grants','0','range/'+rid) not in cut._rows:
            index=cut._rows.get(('grants','0',key))
            if index is not None:
                require(G.REQUEST_INDEX.decode(index)['sequence'] < request['request_seq'],D.REFUSED_STATE,
                    'original Issue is terminal in the accepted source')
            require(('grants','0','issue/'+rid) not in cut._rows,D.REFUSED_STATE,
                'retained terminal grant cannot authorize training')
            cut._participant_fences();cut._check_current();budget.check()
            # This exact immutable cut cannot acquire the missing effect
            # through another same-head view. Obtain original native input;
            # its genuine successor still needs the full signed view/proof.
            self.fleet.learner.session.poller.request_head_refresh()
            raise DynError(D.RETRY_UNAVAILABLE,'original Issue receipt has not reached the accepted source')
        grant=cut.lookup_range(rid)
        original=cut.issued_range(rid)
        require(grant == original and
            (grant['participant_id'],grant['incarnation'],grant['request_seq']) ==
            (request['participant_id'],request['incarnation'],request['request_seq']),D.REFUSED_RECEIPT)
        q=T.q_key('issue',request['participant_id'],request['incarnation'],request['request_seq'])
        raw=cut._rows.get(('grants','0','op/'+q))
        require(raw is not None,D.REFUSED_RECEIPT,'original G Issue effect receipt absent')
        receipt=S.OPERATION_RECEIPT.decode(raw)
        require(S.binding_of(receipt) == cut.binding and receipt['q'] == q
            and receipt['payload_hash'] == T.payload_hash(request) and receipt['result'] == 'OK'
            and {'range/'+rid,key} <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                for k in ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
        reply=dict(v=1,range_id=rid,served=grant['issued_clock'],issued_clock=grant['issued_clock'],
            clock_seq=grant['clock_seq'],aggregate_seq=grant['clock_seq'],shard=0)
        G.REPLY_BODY.validate(reply)
        cut._participant_fences();cut._check_current();budget.check()
        self.remember(request, Reply(D.OK,reply), budget=budget)
        cut._participant_fences();cut._check_current();budget.check()
        return reply

    def resolve_complete(self,request,*,deadline,cancel):
        """Positive original Complete only; missing evidence proves no abort."""
        f=self.fleet
        run=f.learner.run_object
        budget=ReadBudget(deadline,cancel)
        budget.check()
        require(type(request) is dict and set(request) ==
            {'range_id','part','tokens','payload_hash','cpu_work'}
            and ids.is_hex32(request['range_id']) and type(request['part']) is int and request['part']==0
            and type(request['tokens']) is int and request['tokens']==8
            and type(request['cpu_work']) is bytes and 0<len(request['cpu_work'])<=4096,D.REFUSED_BINDING)
        require(request['payload_hash']==T.payload_hash({k:request[k] for k in ('range_id','part','tokens')}),D.REFUSED_BINDING)
        report=S.validate_cpu_work_report(run,S.CPU_WORK_REPORTS.decode(envelope.verify(
            'cpu-work-report',request['cpu_work'],f.learner.identity.node_pubkey).body_bytes))
        pid,inc=f.learner.pid,f.learner.inc
        rid,part=request['range_id'],request['part']
        require(S.binding_of(report)==S.binding_of(run) and
            (report['participant_id'],report['incarnation'],report['range_id'],report['part'])==
            (pid,inc,rid,part),D.REFUSED_BINDING)
        f.learner._check()
        cut=f.reads.cut(deadline=deadline,cancel=cancel)
        source=cut._source('grants','0')
        member=cut.current_participant(pid).value
        session=cut.session(pid,inc).value
        require((member['incarnation'],member['status'],member['node_pubkey'])==
            (inc,'live',f.learner.identity.node_pubkey) and int(session['lease_id'])>0
            and time.time_ns()//1_000_000<session['fresh_until'],D.REFUSED_AUTH)
        q=G.DataAuthority.part_q(rid,part)
        receipt=cut._rows.get(('grants','0','op/'+q))
        if receipt is None:
            prefix='replay/archive/'+T.archive_bucket(q)+'/'
            entries=[entry for (domain,partition,key),raw in cut._rows.items()
                if (domain,partition)==('grants','0') and key.startswith(prefix)
                for entry in T.decode_archive_page(raw) if entry['q']==q]
            require(len(entries)<=1,D.REFUSED_RECEIPT)
            if entries:
                require(0<entries[0]['revision']<=source['revision'],D.REFUSED_RECEIPT)
                receipt=entries[0]['receipt']
        work_key='cpu-work/'+rid
        work_raw=cut._rows.get(('grants','0',work_key))
        if work_raw is None and receipt is None:
            cut._participant_fences();cut._check_current();budget.check()
            f.learner.session.poller.request_head_refresh()
            raise DynError(D.RETRY_UNAVAILABLE,'original Complete has not reached the accepted G source')
        require(work_raw is not None and receipt is not None,D.REFUSED_RECEIPT)
        effect=S.OPERATION_RECEIPT.decode(receipt)
        part_key=S.rest('part',rid,part)
        progress_key=S.rest('cpu-progress',pid,inc)
        observation_key='cpu-work-observation/'+rid
        require(S.binding_of(effect)==cut.binding and effect['q']==q and effect['result']=='OK'
            and effect['payload_hash']==T.payload_hash(request)
            and {part_key,work_key,progress_key,observation_key}<=set(effect['affected_keys'])
            and effect['decision_digest']==T.payload_hash({k:effect[k]
                for k in ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
        work=S.CPU_WORK_RESULT.decode(work_raw)
        grant=G.RANGE.decode(work['grant_bytes'])
        G.validate_range_record(grant)
        G.validate_range_binding(grant,run)
        require(S.binding_of(work)==cut.binding
            and work['report']==request['cpu_work'] and work['report_digest']==ids.sha256(request['cpu_work'])
            and (work['participant_id'],work['incarnation'],work['range_id'],work['capture_seq'])==
            (pid,inc,rid,report['capture_seq'])
            and all(work[k]==report[k] for k in ('before_digest','after_digest','loss','input_tokens'))
            and work['productive_unmasked_tokens']==report['productive_tokens']
            and (grant['participant_id'],grant['incarnation'],grant['range_id'],grant['token_count'],grant['part_count'])==
            (pid,inc,rid,8,1),D.REFUSED_RECEIPT)
        observed=cut.record('grants',observation_key,S.CPU_WORK_OBSERVATION).value
        require(S.binding_of(observed)==cut.binding and
            (observed['participant_id'],observed['incarnation'],observed['range_id'],observed['capture_seq'])==
            (pid,inc,rid,report['capture_seq']) and observed['result_cid']==ids.cid(work_raw)
            and observed['completed_unix_ms']<report['original_deadline_unix_ms'],D.REFUSED_RECEIPT)
        progress=cut.record('grants',progress_key,S.CPU_WORK_PROGRESS).value
        require(S.binding_of(progress)==cut.binding and
            (progress['participant_id'],progress['incarnation'])==(pid,inc)
            and progress['capture_seq']>=report['capture_seq'],D.REFUSED_RECEIPT)
        live_part=cut._rows.get(('grants','0',part_key))
        index=cut._rows.get(('grants','0',S.rest('completion-index',rid,part)))
        require(not(live_part is not None and index is not None),D.REFUSED_RECEIPT)
        if live_part is not None:
            require(G.PART.decode(live_part)==dict(v=1,range_id=rid,part=part,tokens=8),D.REFUSED_RECEIPT)
        if index is not None:
            row=G.COMPLETION.decode(index)
            require(S.binding_of(row)==cut.binding and row['result']=='OK' and
                (row['range_id'],row['part'],row['tokens'],row['payload_hash'])==
                (rid,part,8,request['payload_hash']),D.REFUSED_RECEIPT)
        cut._participant_fences();cut._check_current();budget.check()
        return dict(range_id=rid,part=part,payload_hash=T.payload_hash(request),
            source_head_cid=cut.head_cid,receipt=receipt)

    def delivery(self, rid, budget):
        with self.fleet.live_journal(budget), self.fleet.journal._reader(budget) as execute:
            row = execute(_DELIVERY_ROW, (rid,)).fetchone()
        return None if row is None else (cbor.decode(row[0]), cbor.decode(row[1]))

    def lookup(self,rid,*,deadline,cancel,delivery=None):
        budget=ReadBudget(deadline,cancel)
        original = self.delivery(rid, budget) if delivery is None else delivery
        require(original is not None,D.REFUSED_BINDING)
        request,reply=original
        require(self._id(request) == rid == reply['range_id'],D.PAYLOAD_FORK)
        budget.check()
        self.fleet.learner._check()
        cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
        cut._source('grants','0')
        from mesh.control import learner_tier as _LT, open_admission as _OA_gr
        tier_on = _LT.is_enabled(self.fleet.learner.run_object)
        if not tier_on and _OA_gr.is_enabled(cut._run) and _OA_gr.light_heads_enabled(cut._run):
            admit_reader = getattr(cut, '_open_admission_reader', None)
            require(
                admit_reader is not None and callable(getattr(admit_reader.store, 'lookup_grant', None)),
                D.RETRY_UNAVAILABLE,
                'open admission grant lookup unavailable under light heads',
            )
            admit_reader.verify_participant(
                request['participant_id'],
                request['incarnation'],
                now_ms=cut._head.get('time_unix_ms'),
            )
            gres = admit_reader.store.lookup_grant(
                request['participant_id'],
                request['incarnation'],
                range_id=rid,
            )
            gr_raw = gres.get('grant_range_raw')
            gi_raw = gres.get('grant_issue_raw')
            ridx_raw = gres.get('grant_req_index_raw')
            if gr_raw is not None:
                grant = G.RANGE.decode(gr_raw)
                if gi_raw is not None:
                    issued = G.RANGE.decode(S.ISSUED_RANGE_SOURCE.decode(gi_raw)['grant_bytes'])
                else:
                    require(ridx_raw is not None, D.REFUSED_RECEIPT, 'missing retained issue in request-index')
                    index = G.REQUEST_INDEX.decode(ridx_raw)
                    matches = [e for e in index.get('replies', ()) if e.get('range', {}).get('range_id') == rid]
                    require(len(matches) == 1, D.REFUSED_RECEIPT, 'missing or ambiguous retained issue')
                    entry = matches[0]
                    issued = entry['range']
                    G.RANGE.validate(issued)
                    require(
                        entry.get('request_seq') == request['request_seq']
                        and issued['remaining_tokens'] == issued['token_count']
                        and issued['state'] == 'OUTSTANDING',
                        D.REFUSED_RECEIPT,
                        'retained issue is not the original range',
                    )
                require(
                    grant == issued
                    and grant['participant_id'] == request['participant_id']
                    and grant['incarnation'] == request['incarnation']
                    and grant['request_seq'] == request['request_seq']
                    and reply == dict(
                        v=1,
                        range_id=rid,
                        clock_seq=grant['clock_seq'],
                        aggregate_seq=grant['clock_seq'],
                        issued_clock=grant['issued_clock'],
                        served=grant['issued_clock'],
                        shard=0,
                    ),
                    D.REFUSED_RECEIPT,
                    'accepted range differs from the original Issue receipt/reply',
                )
                clock_sample = cut.clock_source()
                if int(clock_sample['clock_seq']) < int(grant['clock_seq']):
                    cut._participant_fences(); cut._check_current(); budget.check()
                    self.fleet.learner.session.poller.request_head_refresh()
                    raise DynError(D.RETRY_UNAVAILABLE, 'waiting for accepted head clock_seq to reach issued grant')
                cut._participant_fences(); cut._check_current(); budget.check()
                return grant
            if ridx_raw is not None:
                index = G.REQUEST_INDEX.decode(ridx_raw)
                if index['sequence'] >= request['request_seq']:
                    saved = [v for v in index['replies'] if v['request_seq'] == request['request_seq']]
                    require(len(saved) == 1 and saved[0]['body']['range_id'] == rid, D.REFUSED_RECEIPT)
                    raise DynError(D.REFUSED_STATE, 'original grant is terminal in the current accepted G cut')
            require(gi_raw is None, D.REFUSED_STATE, 'retained terminal grant cannot authorize a new training batch')
            cut._participant_fences(); cut._check_current(); budget.check()
            self.fleet.learner.session.poller.request_head_refresh()
            raise DynError(D.RETRY_UNAVAILABLE, 'original Issue is not yet in the accepted G cut')
        if ('grants','0','range/'+rid) in cut._rows:
            grant=cut.lookup_range(rid)
            issued=cut.issued_range(rid)
            core_reply = (
                {k: v for k, v in reply.items() if k != 'range'}
                if (tier_on and isinstance(reply, dict))
                else reply
            )
            require(grant == issued and grant['request_seq'] == request['request_seq']
                and core_reply == dict(v=1,range_id=rid,clock_seq=grant['clock_seq'],aggregate_seq=grant['clock_seq'],
                    issued_clock=grant['issued_clock'],served=grant['issued_clock'],shard=0),
                D.REFUSED_RECEIPT,'accepted range differs from the original Issue receipt/reply')
            cut._participant_fences();cut._check_current();budget.check()
            return grant
        if tier_on and isinstance(reply, dict) and isinstance(reply.get('range'), dict):
            grant = dict(reply['range'])
            G.RANGE.validate(grant)
            core_reply = {k: v for k, v in reply.items() if k != 'range'}
            require(
                grant['range_id'] == rid
                and (grant['participant_id'], grant['incarnation'], grant['request_seq'])
                == (request['participant_id'], request['incarnation'], request['request_seq'])
                and core_reply == dict(
                    v=1, range_id=rid, clock_seq=grant['clock_seq'], aggregate_seq=grant['clock_seq'],
                    issued_clock=grant['issued_clock'], served=grant['issued_clock'], shard=0,
                ),
                D.REFUSED_RECEIPT,
                'inline two-tier range differs from original Issue reply',
            )
            counters = cut.clock_source()
            if int(counters.get('served', 0)) == 0 and int(grant['issued_clock']) > 0:
                cut._participant_fences();cut._check_current();budget.check()
                self.fleet.learner.session.poller.request_head_refresh()
                raise DynError(D.RETRY_UNAVAILABLE,'waiting for committed head clock to advance past 0')
            cut._participant_fences();cut._check_current();budget.check()
            return grant
        index_key=S.rest('request-index',request['participant_id'],request['incarnation'])
        raw=cut._rows.get(('grants','0',index_key))
        if raw is not None:
            index=G.REQUEST_INDEX.decode(raw)
            if index['sequence'] >= request['request_seq']:
                saved=[v for v in index['replies'] if v['request_seq'] == request['request_seq']]
                require(len(saved) == 1 and saved[0]['body']['range_id'] == rid,D.REFUSED_RECEIPT)
                raise DynError(D.REFUSED_STATE,'original grant is terminal in the current accepted G cut')
        require(('grants','0','issue/'+rid) not in cut._rows,D.REFUSED_STATE,
            'retained terminal grant cannot authorize a new training batch')
        cut._participant_fences();cut._check_current();budget.check()
        self.fleet.learner.session.poller.request_head_refresh()
        raise DynError(D.RETRY_UNAVAILABLE,'original Issue is not yet in the accepted G cut')
