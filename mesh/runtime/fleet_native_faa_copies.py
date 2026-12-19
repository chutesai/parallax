"""Advance one retained native packet page or replica receipt per rank safe point."""
from contextlib import contextmanager

from mesh.control.native_faa_seed import NAMES
from mesh.runtime import cpu_faa_packets as packets
from mesh.runtime.fleet_native_initial_publish import publication_peers
from mesh.runtime.fleet_native_job_transport import _fragment_replies, send_original
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@contextmanager
def locked(journal, budget):
    with budget.locked(journal.journal.lock), _bounded_statements(journal.journal.db,
            budget.deadline, budget.cancel, check_source=journal._check) as execute:
        yield execute


def advance(fleet, journal, job, pairs, budget):
    """Retain two physical receipts and the elected import decision for each packet."""
    budget.check()
    with locked(journal, budget) as execute:
        execute('CREATE TABLE IF NOT EXISTS native_faa_copy_targets (job BLOB PRIMARY KEY, peers BLOB NOT NULL)')
        execute('CREATE TABLE IF NOT EXISTS native_faa_copy_frames (job BLOB, name TEXT, ordinal INTEGER, '
                'request BLOB NOT NULL, pending BLOB NOT NULL, result BLOB, retired INTEGER NOT NULL DEFAULT 0, '
                'PRIMARY KEY (job,name,ordinal))')
        row = execute('SELECT peers FROM native_faa_copy_targets WHERE job=?', (job,)).fetchone()
        if row is None:
            relays = fleet.client.request('OwnerRelays', {}, deadline=budget.deadline)['relays']
            chosen = cbor.encode(publication_peers(relays)[:2])
            execute('INSERT OR IGNORE INTO native_faa_copy_targets VALUES (?,?)', (job, chosen))
            row = execute('SELECT peers FROM native_faa_copy_targets WHERE job=?', (job,)).fetchone()
    peers = cbor.decode(row[0])
    require(type(peers) is list and len(peers) == len(set(peers)) == 2, D.REFUSED_RECEIPT)
    for name in NAMES:
        pair = pairs[name]
        index = cbor.decode(pair['index'])
        with locked(journal, budget) as execute:
            rows = list(execute('SELECT ordinal,result,retired FROM native_faa_copy_frames '
                                'WHERE job=? AND name=? ORDER BY ordinal', (job, name)))
        seal_at = len(index['pages'])
        import_at = seal_at + 1
        submit_at = import_at + 1
        submit = packets.metadata_request(pair['metadata'])
        receipts = None
        ordinal = 0
        for expected, result, retired in rows:
            require(ordinal == expected and ordinal <= submit_at, D.UNKNOWN_COMMIT)
            if result is None or not retired:
                break
            if ordinal == seal_at:
                _verify_set(fleet.run, pair, peers, result)
                receipts = result
            if ordinal == import_at:
                _verify_import(fleet.run, dict(pair, kind='native-faa-work-import', receipts=receipts), result)
            if ordinal == submit_at:
                _verify_admission(fleet.run, submit, result)
            ordinal += 1
        if ordinal > submit_at:
            continue
        if ordinal == submit_at:
            body = submit
        elif ordinal == import_at:
            body = dict(pair, kind='native-faa-work-import', receipts=receipts)
        elif ordinal == seal_at:
            body = dict(pair, kind='native-faa-packet-seal')
        else:
            page = journal.archive.read(index['pages'][ordinal], boundary=budget.check)
            body = dict(pair, kind='native-faa-packet-page', offset=ordinal, page=page)
        key = (job, name, ordinal)
        original = ids.cid(cbor.encode(body))
        with locked(journal, budget) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                row = execute('SELECT request,pending,result FROM native_faa_copy_frames '
                              'WHERE job=? AND name=? AND ordinal=?', key).fetchone()
                if row is None:
                    if ordinal == submit_at:
                        pending = fleet.prepare('DynFAA', 'Submit', body, deadline=budget.deadline)
                    elif ordinal >= seal_at:
                        pending = fleet.prepare('DynPublication', 'Ack', body, deadline=budget.deadline)
                    else:
                        pending = fleet.prepare_upload(body, deadline=budget.deadline)
                    row = original, cbor.encode(pending), None
                    execute('INSERT INTO native_faa_copy_frames (job,name,ordinal,request,pending) VALUES (?,?,?,?,?)',
                            (*key, *row[:2]))
                require(row[0] == original, D.PAYLOAD_FORK)
                execute('COMMIT')
            except BaseException:
                if journal.journal.db.in_transaction:
                    journal.journal.db.rollback()
                raise
        pending = cbor.decode(row[1])
        if row[2] is None:
            if ordinal >= import_at:
                relays = fleet.client.request('OwnerRelays', {}, deadline=budget.deadline)['relays']
                for peer in publication_peers(relays):
                    try:
                        reply = send_original(fleet, pending, peer=peer)
                    except DynError as exc:
                        if exc.status == D.RETRY_NOT_LEADER:
                            continue
                        raise
                    status = D(reply['status'])
                    if status == D.RETRY_NOT_LEADER:
                        continue
                    require(status in (D.OK, D.IDEMPOTENT_REPLAY), status)
                    result = reply['body']
                    if ordinal == import_at:
                        _verify_import(fleet.run, body, result)
                    else:
                        _verify_admission(fleet.run, body, result)
                    break
                else:
                    return False
            else:
                replies = _fragment_replies(fleet, pending, peers)
                for reply in replies:
                    status = D(reply['status'])
                    require(status == D.OK, status)
            if ordinal == seal_at:
                result = packets.receipt_set(fleet.run, pair['work'], pair['metadata'], [r['body'] for r in replies])
                _verify_set(fleet.run, pair, peers, result)
            elif ordinal < seal_at:
                result = cbor.encode(dict(cid=index['pages'][ordinal]))
                require(all(r['body'] == result for r in replies), D.REFUSED_RECEIPT)
            with locked(journal, budget) as execute:
                execute('UPDATE native_faa_copy_frames SET result=? WHERE job=? AND name=? AND ordinal=? '
                        'AND result IS NULL', (result, *key))
                stored, = execute('SELECT result FROM native_faa_copy_frames WHERE job=? AND name=? AND ordinal=?',
                                  key).fetchone()
                require(stored == result, D.PAYLOAD_FORK)
        fleet.retire(pending, deadline=budget.deadline)
        with locked(journal, budget) as execute:
            execute('UPDATE native_faa_copy_frames SET retired=1 WHERE job=? AND name=? AND ordinal=?', key)
        return False
    return True


def _verify_set(run, pair, peers, raw):
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    value = RECEIPT_SET.decode(raw)
    require(value['replica_ids'] == peers and
            packets.receipt_set(run, pair['work'], pair['metadata'], value['receipt_bytes']) == raw, D.REFUSED_RECEIPT)


def _verify_import(run, body, raw):
    from mesh.control import schema as S, txn as T
    from mesh.runtime.native_faa_work_import import identity
    work, _, _, q, payload_hash = identity(body, run)
    receipt = S.OPERATION_RECEIPT.decode(raw)
    wid = work['work_id'].hex()
    keys = {'productive-work/'+wid, 'source/productive-work/'+wid,
            S.rest('receipt', 'faa-packet', wid, 0), 'native-faa-work-cert/'+wid}
    require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == q
            and receipt['payload_hash'] == payload_hash and receipt['result'] == 'OK'
            and keys <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k:receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}),
            D.REFUSED_RECEIPT)


def _verify_admission(run, request, raw):
    from mesh.control import schema as S, txn as T
    reply = cbor.decode(raw)
    require(type(reply) is dict and set(reply) == {'receipt', 'revision'}
            and type(reply['revision']) is int and reply['revision'] > 0, D.REFUSED_RECEIPT)
    receipt = S.OPERATION_RECEIPT.validate(reply['receipt'])
    args = ('faa-admit', request['name'], request['participant_id'], request['incarnation'], request['seq'])
    require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == T.q_key(*args)
            and receipt['payload_hash'] == T.payload_hash(request) and receipt['result'] == 'OK'
            and {S.rest(*args), 'faa-pending/'+request['name']} <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                for k in ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
