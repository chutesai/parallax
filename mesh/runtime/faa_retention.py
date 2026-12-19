"""The T25 retention preimage ties the exact numerical state to its original commit."""
from collections import OrderedDict
import threading

from mesh.control import schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


ROOTS = ('root/faa/indexer','root/faa/router')
_VERIFIED_FAA_LOCK = threading.Lock()
_VERIFIED_FAA_SNAPSHOTS: OrderedDict[tuple, tuple[str, str, int]] = OrderedDict()
_VERIFIED_FAA_MAX = 64


def identity(value, binding):
    require(type(value) is dict and set(value) == {'record','outcome','pending','metadata','receipt_set'}
            and all(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES for raw in value.values()),
            D.REFUSED_RECEIPT)
    record = S.FAA_RECORD_V2.decode(value['record'])
    outcome = S.FAA_OUTCOME_V2.decode(value['outcome'])
    pending = S.FAA_PENDING_V2.decode(value['pending'])
    require(S.binding_of(record) == S.binding_of(outcome) == S.binding_of(pending) == binding
            and pending['name'] == record['name'] == outcome['name'] and record['settlement'] == 'canonical'
            and all(outcome[k] == record[k] for k in ('term','version','round','cohort_digest','proposal_cid',
                'proposal_digest','source_cid','dependencies','accepted_set_cid','accepted_set_digest',
                'accepted_count','settlement')) and pending['entries_cid'] == ids.CID_PREFIX + pending['entries_digest'],
            D.REFUSED_RECEIPT)
    return record


def verify(value, *, binding, read, metadata=None, control_key=None):
    """Read the accepted root, original receipt and all sibling version bytes at one cut."""
    record = identity(value, binding)
    name, version = record['name'], record['version']
    key = 'faa/'+name
    outcome_key = f'faa-outcome/{name}/{version}'
    if metadata is None:
        require(control_key is not None, D.REFUSED_AUTH)
        signed = envelope.verify('faa-state', value['metadata'], control_key)
        measured = S.FAA_STATE_METADATA.decode(signed.body_bytes)
        require(measured == {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}, D.REFUSED_DIGEST)
    else:
        require(metadata == value['metadata'], D.REFUSED_RECEIPT)
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    RECEIPT_SET.decode(value['receipt_set'])
    retained = S.RETENTION_ROOT.decode(read('root/'+key, S.RETENTION_ROOT))
    require(retained['object'] == key and retained['root_kind'] == 'faa' and
            retained['cid'] == ids.cid(cbor.encode(value)) and
            retained['term'] == retained['pin_generation'] == version+1 and
            read(key, S.FAA_RECORD_V2) == value['record'] and
            read(outcome_key, S.FAA_OUTCOME_V2) == value['outcome'] and
            read(f'receipt/faa/{name}/{version}', RECEIPT_SET) == value['receipt_set'], D.REFUSED_RECEIPT)
    # Admissions can advance the pending queue after this original effect.
    # Its immutable preimage, not the current queue, is part of the root above.
    q = T.q_key('faa', name, record.get('base','none'), record['cohort_digest'])
    receipt = S.OPERATION_RECEIPT.decode(read('op/'+q, S.OPERATION_RECEIPT))
    require(S.binding_of(receipt) == binding and receipt['q'] == q and receipt['result'] == 'OK'
            and receipt['payload_hash'] == retained['source_decision'] and
            {key,'root/'+key,outcome_key,'faa-pending/'+name} <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)


def closure(value, *, rows, run, control_key):
    require(type(rows) is list and type(run) is dict and
            ('cpu_lifecycle' in run or S.is_native_owner_layout(run)), D.REFUSED_POLICY)
    services = {r['k']:r['row'] for r in rows if (r['domain'],r['partition']) == ('services','0')}
    record = identity(value, S.binding_of(run))
    name, version = record['name'], record['version']
    historical = services.get('faa/'+name) != value['record']
    if historical:
        from mesh.runtime.native_faa_round_bundle import retained_record
        require(retained_record(services, run, name, record['version']) == value['record'], D.REFUSED_PREDECESSOR)
    def read(key, schema):
        if historical and key in ('faa/'+name, 'root/faa/'+name):
            key += '/'+str(version)
        require(key in services, D.REFUSED_RECEIPT)
        return services[key]
    verify(value, binding=S.binding_of(run), read=read, control_key=control_key)


def initial_proposal(value, *, record, binding):
    """The original N genesis proposal has an empty contributor set."""
    empty = cbor.encode([])
    require(record['version'] == 0 and 'base' not in record and record['accepted_count'] == 0
            and record['accepted_set_digest'] == ids.sha256(empty) and record['accepted_set_cid'] == ids.cid(empty)
            and value == dict(v=1, **binding, name=record['name'], version=0, parent_cid=record['source_cid'],
                              state_cid=record['state_cid'], accepted_set_cid=ids.cid(empty))
            and ids.sha256(cbor.encode(value)) == record['proposal_digest']
            and ids.cid(cbor.encode(value)) == record['proposal_cid'], D.REFUSED_DIGEST)


def validate_initial_proposal(value, *, rows, run):
    require(type(run) is dict and S.is_native_owner_layout(run)
            and type(rows) is list and type(value) is dict and value.get('name') in ('indexer','router'),
            D.REFUSED_POLICY)
    matches = [row for row in rows if (row['domain'],row['partition'],row['k']) ==
               ('services','0','faa/'+value['name'])]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    record = S.FAA_RECORD_V2.decode(matches[0]['row'])
    require(S.binding_of(record) == S.binding_of(run), D.WRONG_RUN)
    if record['version'] != 0:
        from mesh.runtime.native_faa_round_bundle import retained_record
        services = {r['k']:r['row'] for r in rows if (r['domain'],r['partition']) == ('services','0')}
        record = S.FAA_RECORD_V2.decode(retained_record(services, run, value['name'], 0))
    initial_proposal(value, record=record, binding=S.binding_of(run))


def reconstruct_genesis_retention(rows, *, name, control_seed, expected_cid):
    """Deterministically rebuild version-0 T25 retention bytes on any relay holding control_seed."""
    if not control_seed:
        return None
    rec_raw = rows.get('faa/' + name)
    out_raw = rows.get(f'faa-outcome/{name}/0')
    rcpt_raw = rows.get(f'receipt/faa/{name}/0')
    pend_raw = rows.get('faa-pending/' + name)
    if not all(type(v) is bytes for v in (rec_raw, out_raw, rcpt_raw, pend_raw)):
        return None
    record = S.FAA_RECORD_V2.decode(rec_raw)
    if record.get('version') != 0:
        return None
    metadata = envelope.sign(
        'faa-state',
        {f.name: record[f.name] for f in S.FAA_STATE_METADATA.fields},
        control_seed,
    )
    candidate = cbor.encode(dict(
        record=rec_raw,
        outcome=out_raw,
        receipt_set=rcpt_raw,
        pending=pend_raw,
        metadata=metadata,
    ))
    return candidate if ids.cid(candidate) == expected_cid else None


def export(combined, *, run, add, labels, read_page=None, control_seed=None):
    """Export each current T25 and the exact predecessor retained by a productive settlement."""
    from mesh.runtime.fleet_proofs import FaaSnapshot
    binding = S.binding_of(run)
    rows = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('services','0')}
    roots = list(ROOTS)
    from mesh.control.native_faa_paging import accepted_work
    if accepted_work(run):
        roots.extend(sorted(key for key in rows if any(key.startswith(live+'/') for live in ROOTS)))
    for key in roots:
        if key not in rows:
            continue
        root = S.RETENTION_ROOT.decode(rows[key])
        rebuilt_root = None
        if callable(read_page) and read_page(root['cid']) is None and key in ROOTS:
            rebuilt_root = reconstruct_genesis_retention(
                rows,
                name=key.removeprefix('root/faa/'),
                control_seed=control_seed,
                expected_cid=root['cid'],
            )
        value = cbor.decode(add(root['cid'], 'faa-t25-retention', rebuilt_root))
        record = identity(value, binding)
        name = record['name']
        live_key = 'root/faa/'+name
        if key != live_key:
            from mesh.runtime.native_faa_round_bundle import retained_record
            version = record['version']
            require(key == f'{live_key}/{version}' and
                    retained_record(rows, run, name, version) == value['record'], D.REFUSED_PREDECESSOR)
        require(root['root_kind'] == 'faa' and root['object'] == 'faa/'+name and
                rows.get(key.removeprefix('root/')) == value['record'], D.REFUSED_BINDING)
        if 'native_faa_paging' in run:
            from mesh.runtime.native_faa_pages import PAGE, _seed_dependencies, export as export_pages
            require(callable(read_page), D.RETRY_UNAVAILABLE, 'native FAA page store unavailable')
            cache_key = (
                name,
                record['state_cid'],
                record['state_digest'],
                record['dependencies'],
                binding['run_id'],
                binding['lineage_id'],
                record['version'],
            )
            with _VERIFIED_FAA_LOCK:
                cached = _VERIFIED_FAA_SNAPSHOTS.get(cache_key)
                if cached is not None:
                    _VERIFIED_FAA_SNAPSHOTS.move_to_end(cache_key)
            if cached is not None:
                # Re-export the exact signed dependency vector & index blobs into this head's
                # closure while skipping repeated 60+ MiB full-page decode/re-encode on every
                # 10s head tick for an already byte-verified immutable FAA state.
                deps_cid = record['dependencies']
                vector_raw = add(deps_cid, labels.get(deps_cid, 'source-dependency-vector'), _seed_dependencies(record, run))
                entries = cbor.decode(vector_raw)
                S.dependency_vector_bytes(entries)
                for entry in entries:
                    require(entry['record'] != PAGE, D.REFUSED_POLICY)
                    add(entry['cid'], entry['record'])
                require(cached == (binding['run_id'], binding['lineage_id'], record['version']), D.REFUSED_DIGEST)
            else:
                raw = export_pages(record, run, add, labels, read_page)
                snapshot = FaaSnapshot(name, raw)
                require((snapshot.run_id,snapshot.lineage_id,snapshot.version) ==
                        (binding['run_id'],binding['lineage_id'],record['version']) and ids.sha256(raw) == record['state_digest'],
                        D.REFUSED_DIGEST)
                with _VERIFIED_FAA_LOCK:
                    _VERIFIED_FAA_SNAPSHOTS[cache_key] = (snapshot.run_id, snapshot.lineage_id, snapshot.version)
                    _VERIFIED_FAA_SNAPSHOTS.move_to_end(cache_key)
                    while len(_VERIFIED_FAA_SNAPSHOTS) > _VERIFIED_FAA_MAX:
                        _VERIFIED_FAA_SNAPSHOTS.popitem(last=False)
        elif record['version'] == 0:
            raw = add(record['state_cid'], 'faa-full-state')
            snapshot = FaaSnapshot(name, raw)
            require((snapshot.run_id,snapshot.lineage_id,snapshot.version) ==
                    (binding['run_id'],binding['lineage_id'],record['version']) and ids.sha256(raw) == record['state_digest'],
                    D.REFUSED_DIGEST)
        else:
            continue
        if record['version'] != 0:
            if accepted_work(run):
                from mesh.runtime.native_faa_round_bundle import verify_projected
                stage = verify_projected(rows, run, name, record['version'])
                outcome = S.FAA_OUTCOME_V2.decode(stage['outcome'])
                for field in ('accepted','excluded'):
                    cid = outcome[field+'_set_cid']
                    label = labels.get(cid, 'native-faa-round-cohort')
                    raw_set = add(cid, label, cbor.encode([]) if outcome[field+'_count'] == 0 else None)
                    require(len(cbor.decode(raw_set)) == outcome[field+'_count'] and
                            ids.sha256(raw_set) == outcome[field+'_set_digest'], D.REFUSED_DIGEST)
            continue
        parent_raw = rows.get('faa-seed/' + name)
        if parent_raw is not None and ids.cid(parent_raw) != record['source_cid']:
            parent_raw = None
        parent = S.validate_faa_parent(cbor.decode(add(record['source_cid'],'faa-initial-parent', parent_raw)),
            binding=binding, name=name, version=0, term=record['term'])
        require((parent['seed_cid'],parent['seed_digest'],parent['dependencies']) ==
                (record['state_cid'],record['state_digest'],record['dependencies']), D.REFUSED_DIGEST)
        empty = cbor.encode([])
        rebuilt_prop = cbor.encode(dict(
            v=1, **binding, name=name, version=0,
            parent_cid=record['source_cid'], state_cid=record['state_cid'],
            accepted_set_cid=ids.cid(empty),
        ))
        if ids.cid(rebuilt_prop) != record['proposal_cid']:
            rebuilt_prop = None
        proposal = add(record['proposal_cid'],'native-faa-initial-proposal', rebuilt_prop)
        initial_proposal(cbor.decode(proposal), record=record, binding=binding)
        cid = ids.cid(empty)
        # A present E frame can already own these exact empty-vector bytes.
        # Preserve that record's validator and validate the N identities here.
        add(cid, labels.get(cid,'source-dependency-vector'), empty)
        rebuilt_deps = None
        if 'native_faa_seed' in run and name in run['native_faa_seed'].get('indexes', {}):
            from mesh.runtime.native_faa_pages import INDEX
            cand_deps = S.dependency_vector_bytes([dict(cid=run['native_faa_seed']['indexes'][name], record=INDEX)])
            if ids.cid(cand_deps) == record['dependencies']:
                rebuilt_deps = cand_deps
        vector = add(record['dependencies'], labels.get(record['dependencies'],'source-dependency-vector'), rebuilt_deps)
        dependencies = cbor.decode(vector)
        S.dependency_vector_bytes(dependencies)
        for entry in dependencies:
            add(entry['cid'],entry['record'])
