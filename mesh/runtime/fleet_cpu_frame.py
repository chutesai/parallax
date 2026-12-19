"""Durable original CPU OwnerFrame preparation and read-only outcome lookup."""
import time

from mesh.control import schema as S
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D


def identity(fleet,body):
    require(all(type(body[k]) is int and 0 <= body[k] < 1 << 64 for k in ('block','boundary','chunk'))
        and body['block'] < fleet.learner.run_object['geometry']['B'],D.REFUSED_BINDING)
    return cbor.encode(dict(**S.binding_of(fleet.learner.run_object),participant_id=fleet.learner.pid,
        incarnation=fleet.learner.inc,**{k:body[k] for k in ('block','boundary','chunk')}))


def retained_frame(execute, key):
    # Even CREATE TABLE IF NOT EXISTS can reserve the SQLite writer. Recovery
    # only needs the original row, including when the table has never existed.
    if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_frame'").fetchone() is None:
        return None
    return execute('SELECT request,phase,reply FROM trainer_cpu_frame WHERE identity=?', (key,)).fetchone()


def checked_reply(fleet,request,raw):
    reply = cbor.decode(raw)
    require(type(reply) is dict and set(reply) == {'q','head','frame'},D.REFUSED_BINDING)
    header,payload = E.decode_frame(reply['frame'],fleet.learner.identity.node_pubkey)
    body = request['body']
    value = E._payload(payload)
    E.HEAD.validate(reply['head'])
    require(S.binding_of(header) == S.binding_of(fleet.learner.run_object)
        and header['block'] == body['block'] and value['model'] == body['model']
        and value['new_consumed_vector'] == body['consumed_vector']
        and value['contribution_ids'] == body['contribution_ids']
        and reply['head']['frame_cids'] == [ids.cid(reply['frame'])]
        and reply['head']['frame_bindings'] == [E.frame_binding(header)]
        and reply['head']['chain_hash'] == header['chain_hash']
        and reply['q'] == E.fold_q(fleet.learner.pid,fleet.learner.inc,body['boundary'],body['chunk']),D.REFUSED_DIGEST)
    return reply


def pending(fleet,body,*,deadline,cancel):
    require(set(body) == {'block','boundary','chunk'},D.REFUSED_BINDING)
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        with _bounded_statements(fleet.journal.db, deadline, cancel) as execute:
            row = retained_frame(execute, identity(fleet,body))
        if row is None:
            budget.check()
            return dict(pending=[])
        request = cbor.decode(row[0])
        require(row[1] in ('READING','SIGNING','DONE') and bool(row[2]) == (row[1] == 'DONE'),D.REFUSED_STATE)
        if row[2]:checked_reply(fleet,request,row[2])
        budget.check()
        # An original cached result may be discovered after expiry. That is
        # not a new signing or network-send budget, nor publication authority.
        # Preserve the canonical objects as bytes inside the MAC envelope:
        # nesting the full model/head a second time exceeds B1's depth bound.
        return dict(pending=[dict(request=row[0],reply=row[2])])


def prepare(fleet,body,*,deadline,cancel):
    require(set(body) == {'block','model','contribution_ids','consumed_vector','boundary','chunk'},D.REFUSED_BINDING)
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    request = dict(body=body,deadline=cbor.f64be(deadline))
    encoded = cbor.encode(request)
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        key = identity(fleet,body)
        with _bounded_statements(fleet.journal.db, deadline, cancel) as execute:
            old = retained_frame(execute, key)
            if old is None:
                execute('CREATE TABLE IF NOT EXISTS trainer_cpu_frame '
                        '(identity BLOB PRIMARY KEY,request BLOB NOT NULL,phase TEXT NOT NULL,reply BLOB NOT NULL)')
                execute('INSERT INTO trainer_cpu_frame VALUES (?,?,?,?)',(key,encoded,'READING',b''))
        if old is not None:
            require(old[0] == encoded,D.PAYLOAD_FORK,'original frame bytes or deadline changed')
            require(old[1] in ('READING','SIGNING','DONE') and bool(old[2]) == (old[1] == 'DONE'),D.REFUSED_STATE)
            if old[1] == 'DONE':
                value = checked_reply(fleet,request,old[2])
                # Verifying the retained signature spends THIS caller's
                # allocation, even though its original outcome is immutable.
                from mesh.runtime.committed_reads import ReadBudget as ReplyBudget
                ReplyBudget(deadline,cancel).check()
                return value
            require(old[1] == 'READING',D.UNKNOWN_COMMIT,'original signing outcome remains unresolved')
        # READING is safe to retry only under the retained original deadline:
        # prepare_frame invokes before_sign AFTER all reads/checks, BEFORE the
        # first signer call. Once SIGNING is durable, an absent result remains
        # UNKNOWN across restart; it cannot be regenerated at a later head.
        signing = False
        def before_sign():
            nonlocal signing
            require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            with _bounded_statements(fleet.journal.db, deadline, cancel) as execute:
                execute('UPDATE trainer_cpu_frame SET phase=? WHERE identity=?', ('SIGNING',key))
                # From this successful write onward, even a closing budget
                # refusal must preserve the possibly signed outcome.
                signing = True
        while True:
            require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            try:
                q,head,frame = fleet.owner.prepare_frame(**body,deadline=deadline,before_sign=before_sign)
                reply = cbor.encode(dict(q=q,head=head,frame=frame))
                value = checked_reply(fleet,request,reply)
                fleet.journal.db.execute('UPDATE trainer_cpu_frame SET phase=?,reply=? WHERE identity=?',('DONE',reply,key))
                break
            except Exception as exc:
                if signing:raise DynError(D.UNKNOWN_COMMIT,'original frame signing outcome must be recovered') from None
                from mesh.runtime.committed_reads import ReadBudget as SourceBudget
                SourceBudget(deadline,cancel).check()
                if not isinstance(exc,DynError) or exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE):raise
                time.sleep(min(.02,max(0,deadline-time.monotonic())))
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.UNKNOWN_COMMIT)
        return value


def frame_for_rank(fleet,body,*,deadline,strict_deadline=False):
    """Recover an exact cached signature; never reconstruct an unknown frame."""
    key = {k:body[k] for k in ('block','boundary','chunk')}
    # The productive caller is still spending its signed E2 window. Only an
    # independent outcome read may use a fresh query after that window ends.
    lookup_deadline = deadline if strict_deadline else None
    records = fleet.client.request('OwnerFramePending',key,deadline=lookup_deadline)['pending']
    require(type(records) is list and len(records) <= 1,D.REFUSED_BINDING)
    if records:
        saved = records[0]
        request = cbor.decode(saved['request'])
        require(request['body'] == body,D.PAYLOAD_FORK,'retained frame capture changed')
        original = cbor.from_f64be(request['deadline'])
        if strict_deadline:require(original == deadline,D.PAYLOAD_FORK,'retained frame deadline changed')
        if saved['reply']:
            reply = cbor.decode(saved['reply'])
            if strict_deadline:
                ReadBudget(deadline,fleet.client.endpoint.cancel).check()
            return reply
        require(time.monotonic() < original,D.UNKNOWN_COMMIT,'original frame preparation budget expired')
        deadline = original
    while True:
        try:
            return fleet.client.request('OwnerFrame',body,deadline=deadline)
        except DynError as exc:
            # The supervisor's initial learner/adoption check can refuse
            # before prepare() enters its durable READING retry loop. Keep
            # this exact capture and original budget. prepare() converts ANY
            # failure after durable SIGNING into UNKNOWN_COMMIT, which must
            # never take this path or regenerate a signature.
            if (exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE)
                    or fleet.client.endpoint.cancel.is_set() or time.monotonic() >= deadline):
                raise
            time.sleep(min(.02,max(0,deadline-time.monotonic())))
