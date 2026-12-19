"""The elected native FAA queue and original T24 decisions for a productive round."""
from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import checkpoint_samples
from mesh.runtime.native_faa_work_source import certificate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


KIND = 'native-faa-pending-keys'


def authenticated(run, services, name, entries):
    """Read one immutable queue. Every identity must have its original work and N receipt."""
    require(checkpoint_samples(run) and name in ('indexer', 'router'), D.REFUSED_POLICY)
    row = services.get('faa-pending/' + name)
    require(row is not None and type(entries) is list and
            all(type(k) is str and k.startswith('faa-admit/'+name+'/') for k in entries),
            D.REFUSED_RECEIPT)
    pending = S.FAA_PENDING_V2.decode(row)
    raw = cbor.encode(entries)
    require(entries == sorted(set(entries)) and S.binding_of(pending) == S.binding_of(run) and
            pending['name'] == name and pending['count'] == len(entries) <= run['limits']['replay_window_keys']
            and pending['source_cid'] == pending['entries_cid'] == ids.cid(raw)
            and pending['entries_digest'] == ids.sha256(raw), D.REFUSED_DIGEST)
    by_cid = {ids.cid(v): k.removeprefix('productive-work/') for k, v in services.items()
              if k.startswith('productive-work/')}
    requests = []
    for key in entries:
        require(key in services, D.REFUSED_RECEIPT)
        a = S.FAA_ADMISSION_V2.decode(services[key])
        wid = by_cid.get(a['work_cid'])
        require(wid is not None, D.REFUSED_RECEIPT)
        _, work, metadata = certificate(run, services, wid)
        request = S.FAA_SUBMIT.validate(dict(metadata, v=1))
        args = ('faa-admit', name, work['participant_id'], work['incarnation'], work['seq'])
        q = T.q_key(*args)
        require(key == S.rest(*args) and 'op/'+q in services, D.REFUSED_RECEIPT)
        receipt = S.OPERATION_RECEIPT.decode(services['op/'+q])
        require(S.binding_of(a) == S.binding_of(receipt) == S.binding_of(run) and
                (a['contributor_pid'], a['contributor_inc']) == (work['participant_id'], work['incarnation']) and
                all(a[k] == request[k] for k in ('name','seq','base_version','round','packet_cid','packet_digest',
                    'actual_tokens','grant_context','rng_context','work_cid','work_digest')) and
                receipt['q'] == q and receipt['payload_hash'] == T.payload_hash(request) and receipt['result'] == 'OK'
                and {key, 'faa-pending/'+name} <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
                T.payload_hash({k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}),
                D.REFUSED_RECEIPT)
        requests.append(request)
    return tuple(requests)


def validate_document(value, *, run, rows):
    require(type(value) is list and value and type(value[0]) is str and type(rows) is list, D.REFUSED_RECEIPT)
    first = value[0].split('/')
    require(len(first) == 5 and first[0] == 'faa-admit', D.REFUSED_BINDING)
    services = {e['k']:e['row'] for e in rows if (e['domain'],e['partition']) == ('services','0')}
    return authenticated(run, services, first[1], value)


def export(combined, *, run, add):
    if not checkpoint_samples(run):
        return
    services = {e['k']:e['row'] for e in combined if (e['domain'],e['partition']) == ('services','0')}
    for name in ('indexer','router'):
        key = 'faa-pending/'+name
        if key in services:
            queue = S.FAA_PENDING_V2.decode(services[key])
            if queue['count']:
                # A different relay can reproduce the live queue from the
                # physical admissions. If old excluded admissions remain in
                # this cut, the elected writer's exact preimage is required.
                candidates = cbor.encode(sorted(k for k in services if k.startswith('faa-admit/'+name+'/')))
                original = candidates if ids.cid(candidates) == queue['entries_cid'] else None
                raw = add(queue['entries_cid'], KIND, original)
                authenticated(run, services, name, cbor.decode(raw))


def validate_dependencies(combined, deps, fetch, *, run):
    declared = {(e['cid'], e['record']) for e in deps if e['record'] == KIND}
    expected = set()
    def reopen(cid, kind, original=None):
        expected.add((cid, kind))
        require((cid, kind) in declared, D.REFUSED_RECEIPT)
        raw = fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid and (original is None or raw == original), D.REFUSED_DIGEST)
        return raw
    export(combined, run=run, add=reopen)
    require(expected == declared, D.REFUSED_RECEIPT)
