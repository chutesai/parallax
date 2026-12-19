"""Native input delivery through the original accepted G receipt interfaces.

A positive RPC reply is a delivery hint. Only the original current issued
range authorizes its input, and only the original Complete receipt settles a
possibly sent completion. Neither read creates numerical/productive evidence.
"""
import time

from mesh.control import schema as S, txn as T
from mesh.control.native_input_policy import validate
from mesh.data import grants as G
from mesh.data.trainer import Reply
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_grant_reads import CpuIssuedRanges
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def read_grant_cut(fleet, budget, *, qualify):
    """Read the original participant and G authority without opening delivery journals."""
    budget.check()
    validate(fleet.learner.run_object)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=budget.deadline,cancel=budget.cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    validate(cut._run)
    cut._source('grants','0')
    pid, inc = fleet.learner.pid, fleet.learner.inc
    from mesh.control import open_admission as _OA_ngr
    if _OA_ngr.is_enabled(cut._run) and _OA_ngr.light_heads_enabled(cut._run):
        admit_reader = getattr(cut, '_open_admission_reader', None)
        require(admit_reader is not None, D.REFUSED_AUTH, 'open admission reader required under light heads')
        admit_reader.verify_participant(
            pid,
            inc,
            node_pubkey=fleet.learner.identity.node_pubkey,
            now_ms=cut._head.get('time_unix_ms'),
        )
        from mesh.control import learner_tier as _LT_ngr
        if _LT_ngr.is_enabled(cut._run):
            # A learner-tier member has no Tier-1 ``sess/<pid>`` row: its session is
            # ``learner-session/<pid>``, held and vouched for by a relay.  This read is the
            # only way out of an ambiguous Issue/Complete, so it must be open to such a
            # learner.  Its authority here is the current signed view (checked above), the
            # signed admission record for this key and incarnation (checked above) and the
            # fence and current-head checks below; the grant authority verifies the
            # learner's session again on every effect.
            cut._participant_fences()
            cut._check_current()
            budget.check()
            return cut
        sess_row, _ = admit_reader.store.get(admit_reader.partition.key(f'sess/{pid}'))
        require(sess_row is not None, D.REFUSED_AUTH, 'session record absent under light heads')
        from mesh.control import members as _M
        session = _M.SESSION_RECORD.decode(sess_row.value)
        require(
            session['participant_id'] == pid
            and session['incarnation'] == inc
            and int(session['lease_id']) > 0
            and time.time_ns() // 1_000_000 < session['fresh_until'],
            D.REFUSED_AUTH,
        )
        cut._participant_fences()
        cut._check_current()
        budget.check()
        return cut
    member, session = cut.current_participant(pid).value, cut.session(pid,inc).value
    require((member['incarnation'],member['status'],member['node_pubkey']) ==
        (inc,'live',fleet.learner.identity.node_pubkey) and int(session['lease_id']) > 0 and
        time.time_ns()//1_000_000 < session['fresh_until'], D.REFUSED_AUTH)
    if qualify:
        from mesh.identity.owner_capability import verify_data_capability
        from mesh.runtime.fleet_native_window import reader_for
        reader = reader_for(fleet,cut)
        # Owner-ineligible learners still need their independently measured
        # native throughput; an owner result is never borrowed or inferred.
        require((reader.subject.participant_id, reader.subject.incarnation) == (pid, inc), D.WRONG_INCARNATION)
        verify_data_capability(cut,trust=reader.trust,subject=reader.subject,
            join_certificate=reader.join_certificate)
    cut._participant_fences()
    cut._check_current()
    budget.check()
    return cut


class NativeIssuedRanges(CpuIssuedRanges):
    """Share original journal/ACK/lookup operations; never CPU work authority.

    The shared journal retains dispatch claims, delivery bytes and routes. Native
    subjects use their own qualifier and input-only completion reader below.
    CPU qualification, execution reports and bootstrap trust are never used.
    """
    def __init__(self, fleet):
        validate(fleet.learner.run_object)
        self._open_grant_journal(fleet)

    def _cut(self, budget, *, qualify=False):
        return read_grant_cut(self.fleet, budget, qualify=qualify)

    def _is_tier2_learner(self) -> bool:
        from mesh.control import learner_tier as LT
        learner = getattr(self.fleet, 'learner', None)
        ro = getattr(learner, 'run_object', None)
        return (
            learner is not None
            and LT.is_enabled(ro)
            and getattr(learner, '_learner_proof_provider', None) is not None
        )

    def resolve(self, request, *, deadline, cancel):
        rid = self._id(request)
        budget = ReadBudget(deadline,cancel)
        if self._is_tier2_learner():
            self.fleet.learner._check()
            budget.check()
            raise DynError(
                D.RETRY_UNAVAILABLE,
                'tier-2 learner Issue receipts are excluded from signed heads; resolve via grant leader',
            )
        cut = self._cut(budget,qualify=True)
        key = S.rest('request-index',request['participant_id'],request['incarnation'])
        from mesh.control import open_admission as _OA_ngr
        if _OA_ngr.is_enabled(cut._run) and _OA_ngr.light_heads_enabled(cut._run):
            admit_reader = getattr(cut, '_open_admission_reader', None)
            require(
                admit_reader is not None and callable(getattr(admit_reader.store, 'lookup_grant', None)),
                D.RETRY_UNAVAILABLE,
                'open admission grant lookup unavailable under light heads',
            )
            q = T.q_key('issue', request['participant_id'], request['incarnation'], request['request_seq'])
            gres = admit_reader.store.lookup_grant(
                request['participant_id'],
                request['incarnation'],
                range_id=rid,
                issue_q=q,
            )
            gr_raw = gres.get('grant_range_raw')
            gi_raw = gres.get('grant_issue_raw')
            ridx_raw = gres.get('grant_req_index_raw')
            if gr_raw is None:
                if ridx_raw is not None:
                    require(G.REQUEST_INDEX.decode(ridx_raw)['sequence'] < request['request_seq'], D.REFUSED_STATE,
                            'original native Issue is terminal')
                require(gi_raw is None, D.REFUSED_STATE)
                cut._participant_fences(); cut._check_current(); budget.check()
                self.fleet.learner.session.poller.request_head_refresh()
                raise DynError(D.RETRY_UNAVAILABLE, 'original native Issue is not in the accepted source')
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
                and (grant['participant_id'], grant['incarnation'], grant['request_seq'])
                == (request['participant_id'], request['incarnation'], request['request_seq']),
                D.REFUSED_RECEIPT,
            )
            iop_raw = gres.get('grant_issue_op_raw')
            require(iop_raw is not None, D.REFUSED_RECEIPT)
            effect = S.OPERATION_RECEIPT.decode(iop_raw)
            require(
                S.binding_of(effect) == cut.binding
                and effect['q'] == q
                and effect['result'] == 'OK'
                and effect['payload_hash'] == T.payload_hash(request)
                and {'range/' + rid, key} <= set(effect['affected_keys'])
                and effect['decision_digest'] == T.payload_hash({k: effect[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}),
                D.REFUSED_RECEIPT,
            )
            reply = dict(v=1, range_id=rid, served=grant['issued_clock'], issued_clock=grant['issued_clock'],
                         clock_seq=grant['clock_seq'], aggregate_seq=grant['clock_seq'], shard=0)
            G.REPLY_BODY.validate(reply)
            clock_sample = cut.clock_source()
            if int(clock_sample['clock_seq']) < int(grant['clock_seq']):
                cut._participant_fences(); cut._check_current(); budget.check()
                self.fleet.learner.session.poller.request_head_refresh()
                raise DynError(D.RETRY_UNAVAILABLE, 'waiting for accepted head clock_seq to reach issued grant')
            cut._participant_fences(); cut._check_current(); budget.check()
            self.remember(request, Reply(D.OK, reply), budget=budget)
            cut._participant_fences(); cut._check_current(); budget.check()
            return reply
        if ('grants','0','range/'+rid) not in cut._rows:
            index = cut._rows.get(('grants','0',key))
            if index is not None:
                require(G.REQUEST_INDEX.decode(index)['sequence'] < request['request_seq'], D.REFUSED_STATE,
                    'original native Issue is terminal')
            require(('grants','0','issue/'+rid) not in cut._rows, D.REFUSED_STATE)
            cut._participant_fences();cut._check_current();budget.check()
            self.fleet.learner.session.poller.request_head_refresh()
            raise DynError(D.RETRY_UNAVAILABLE,'original native Issue is not in the accepted source')
        grant = cut.lookup_range(rid)
        require(grant == cut.issued_range(rid) and
            (grant['participant_id'],grant['incarnation'],grant['request_seq']) ==
            (request['participant_id'],request['incarnation'],request['request_seq']), D.REFUSED_RECEIPT)
        q = T.q_key('issue',request['participant_id'],request['incarnation'],request['request_seq'])
        effect = cut.record('grants','op/'+q,S.OPERATION_RECEIPT).value
        require(S.binding_of(effect) == cut.binding and effect['q'] == q and effect['result'] == 'OK' and
            effect['payload_hash'] == T.payload_hash(request) and {'range/'+rid,key} <= set(effect['affected_keys']) and
            effect['decision_digest'] == T.payload_hash({k:effect[k] for k in
                ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
        reply = dict(v=1,range_id=rid,served=grant['issued_clock'],issued_clock=grant['issued_clock'],
            clock_seq=grant['clock_seq'],aggregate_seq=grant['clock_seq'],shard=0)
        G.REPLY_BODY.validate(reply)
        cut._participant_fences();cut._check_current();budget.check()
        self.remember(request, Reply(D.OK, reply), budget=budget)
        cut._participant_fences();cut._check_current();budget.check()
        return reply

    def complete_identity(self, request):
        run = self.fleet.learner.run_object
        require(type(request) is dict and set(request) == {'range_id','part','tokens','payload_hash'} and
            ids.is_hex32(request['range_id']) and type(request['part']) is int and
            0 <= request['part'] < run['max_parts_per_range'] and
            type(request['tokens']) is int and 0 < request['tokens'] <= run['max_part_tokens'] and
            request['payload_hash'] == T.payload_hash({k:request[k] for k in ('range_id','part','tokens')}),
            D.REFUSED_BINDING)
        # Part zero retains its historical key on an existing rank volume.
        rid, part = request['range_id'], request['part']
        return rid if part == 0 else f'{rid}/{part}'

    def resolve_complete(self, request, *, deadline, cancel):
        budget = ReadBudget(deadline,cancel)
        self.complete_identity(request)
        if self._is_tier2_learner():
            self.fleet.learner._check()
            budget.check()
            raise DynError(
                D.RETRY_UNAVAILABLE,
                'tier-2 learner Complete receipts are excluded from signed heads; resolve via grant leader',
            )
        cut = self._cut(budget)
        rid, part = request['range_id'], request['part']
        q = G.DataAuthority.part_q(rid,part)
        from mesh.control import open_admission as _OA_ngr
        if _OA_ngr.is_enabled(cut._run) and _OA_ngr.light_heads_enabled(cut._run):
            admit_reader = getattr(cut, '_open_admission_reader', None)
            require(
                admit_reader is not None and callable(getattr(admit_reader.store, 'lookup_grant', None)),
                D.RETRY_UNAVAILABLE,
                'open admission grant lookup unavailable under light heads',
            )
            gres = admit_reader.store.lookup_grant(
                self.fleet.learner.pid,
                self.fleet.learner.inc,
                complete_q=q,
            )
            present = gres.get('grant_complete_op_raw') is not None or bool(gres.get('grant_complete_archived'))
            if not present:
                cut._participant_fences(); cut._check_current(); budget.check()
                self.fleet.learner.session.poller.request_head_refresh()
                raise DynError(D.RETRY_UNAVAILABLE, 'original native Complete is not in the accepted source')
            cut._participant_fences(); cut._check_current(); budget.check()
            return dict(range_id=rid, part=part, payload_hash=request['payload_hash'], source_head_cid=cut.head_cid)
        prefix = 'replay/archive/'+T.archive_bucket(q)+'/'
        present = ('grants','0','op/'+q) in cut._rows or any(e['q'] == q
            for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0') and k.startswith(prefix)
            for e in T.decode_archive_page(raw))
        if not present:
            cut._participant_fences();cut._check_current();budget.check()
            self.fleet.learner.session.poller.request_head_refresh()
            raise DynError(D.RETRY_UNAVAILABLE,'original native Complete is not in the accepted source')
        # The original reader verifies grant identity, every exact sealed part,
        # original receipt/hash/decision/affected keys and accepted source proof.
        # It deliberately reports completed INPUT only, even after terminal GC.
        work = cut.terminal_work(rid,[part])
        require(work.completed_input_tokens == request['tokens'], D.REFUSED_RECEIPT)
        effect, proof = cut._completion_receipt(rid,part,home='0')
        require(effect['payload_hash'] == T.payload_hash(request) and proof.proof == work.records[-1].proof,
                D.REFUSED_RECEIPT)
        live = cut._rows.get(('grants','0',S.rest('part',rid,part)))
        index = cut._rows.get(('grants','0',S.rest('completion-index',rid,part)))
        require(not (live is not None and index is not None), D.REFUSED_RECEIPT)
        if live is not None:
            require(G.PART.decode(live) == dict(v=1,range_id=rid,part=part,tokens=request['tokens']),
                    D.REFUSED_RECEIPT)
        if index is not None:
            row = G.COMPLETION.decode(index)
            require(S.binding_of(row) == cut.binding and row['result'] == 'OK' and
                (row['range_id'],row['part'],row['tokens'],row['payload_hash']) ==
                (rid,part,request['tokens'],request['payload_hash']), D.REFUSED_RECEIPT)
        cut._participant_fences();cut._check_current();budget.check()
        return dict(range_id=rid,part=part,payload_hash=T.payload_hash(request),
            source_head_cid=cut.head_cid,receipt=S.OPERATION_RECEIPT.encode(effect))
