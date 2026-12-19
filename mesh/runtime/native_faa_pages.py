"""Bounded physical objects for the original bit-exact FAA codec and T25 identity."""
from mesh.control import schema as S
from mesh.control.native_faa_paging import PAGE_BYTES, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


INDEX = 'native-faa-state-index-v1'
PAGE = 'native-faa-state-page-v1'


def context(run, record):
    require(S.binding_of(record) == S.binding_of(run) and record['name'] in ('router', 'indexer')
            and type(record['version']) is int and record['version'] >= 0 and ids.is_cid(record['state_cid'])
            and record['state_cid'] == ids.CID_PREFIX + record['state_digest'], D.REFUSED_BINDING)
    if record['version'] == 0 and 'native_faa_seed' in run:
        from mesh.control.native_faa_seed import validate as seed
        require(record['state_cid'] == seed(run)['states'][record['name']], D.REFUSED_DIGEST,
                'canonical FAA initializer differs from the signed native seed')
    return dict(v=1, **S.binding_of(run), name=record['name'], version=record['version'], state_cid=record['state_cid'])


def checked(value, record, run, kind):
    policy = validate(run)
    base = context(run, record)
    fields = {'byte_length', 'page_cids'} if kind == INDEX else {'index', 'data'}
    require(kind in (INDEX, PAGE) and type(value) is dict and set(value) == set(base) | fields
            and all(type(value[k]) is type(v) and value[k] == v for k, v in base.items()), D.REFUSED_BINDING)
    if kind == INDEX:
        size, pages = value['byte_length'], value['page_cids']
        require(type(size) is int and 0 < size <= policy['max_state_bytes'] and type(pages) is list
                and len(pages) == (size+PAGE_BYTES-1)//PAGE_BYTES and all(ids.is_cid(cid) for cid in pages)
                and len(set(pages)) == len(pages), D.REFUSED_LIMIT)
    else:
        require(type(value['index']) is int and 0 <= value['index'] < (policy['max_state_bytes']+PAGE_BYTES-1)//PAGE_BYTES
                and type(value['data']) is bytes and 0 < len(value['data']) <= PAGE_BYTES, D.REFUSED_LIMIT)
    return value


def stage(raw, *, run, name, version, put, boundary):
    """Stage a measured canonical state. Include the returned index in the original N dependency vector."""
    from mesh.runtime.fleet_proofs import FaaSnapshot
    limit = validate(run)['max_state_bytes']
    boundary()
    require(type(raw) is bytes and 0 < len(raw) <= limit, D.REFUSED_LIMIT)
    snapshot = FaaSnapshot(name, raw)
    require((snapshot.run_id, snapshot.lineage_id, snapshot.version) == (run['run_id'], run['lineage_id'], version),
            D.REFUSED_BINDING)
    cid = ids.cid(raw)
    base = context(run, dict(**S.binding_of(run), name=name, version=version, state_cid=cid, state_digest=ids.sha256(raw)))
    def store(value):
        boundary()
        data = cbor.encode(value)
        require(len(data) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        result = put(data)
        require(result == ids.cid(data), D.REFUSED_DIGEST)
        boundary()
        return result
    pages = [store(dict(base, index=i//PAGE_BYTES, data=raw[i:i+PAGE_BYTES])) for i in range(0, len(raw), PAGE_BYTES)]
    return dict(record=INDEX, cid=store(dict(base, byte_length=len(raw), page_cids=pages)))


def _seed_dependencies(record, run):
    if record.get('version') == 0 and 'native_faa_seed' in run:
        indexes = run['native_faa_seed'].get('indexes', {})
        if record.get('name') in indexes:
            cand = S.dependency_vector_bytes([dict(cid=indexes[record['name']], record=INDEX)])
            if ids.cid(cand) == record['dependencies']:
                return cand
    return None


def index_for(record, run, fetch):
    validate(run)
    def read(cid):
        raw = fetch(cid)
        if raw is None and cid == record['dependencies']:
            raw = _seed_dependencies(record, run)
        require(type(raw) is bytes and len(raw) <= S.CONTROL_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return cbor.decode(raw)
    deps = read(record['dependencies'])
    S.dependency_vector_bytes(deps)
    matches = [entry['cid'] for entry in deps if entry['record'] == INDEX]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    if record['version'] == 0 and 'native_faa_seed' in run:
        from mesh.control.native_faa_seed import validate as seed
        require(matches[0] == seed(run)['indexes'][record['name']], D.REFUSED_DIGEST)
    return matches[0], checked(read(matches[0]), record, run, INDEX)


def seed_member(run, cid, fetch):
    """Resolve one immutable pre-settlement seed object under the two signed indexes."""
    from mesh.control.native_faa_seed import NAMES, validate as seed_policy
    from mesh.runtime.fleet_native_objects import checked as read_blob
    policy = seed_policy(run)
    for name in NAMES:
        state = policy['states'][name]
        record = dict(**S.binding_of(run), name=name, version=0, state_cid=state,
                      state_digest=state[len(ids.CID_PREFIX):])
        index_cid = policy['indexes'][name]
        raw = read_blob(fetch, index_cid)
        require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        index = checked(cbor.decode(raw), record, run, INDEX)
        if cid == index_cid:
            return raw
        if cid in index['page_cids']:
            position = index['page_cids'].index(cid)
            raw = read_blob(fetch, cid)
            page = checked(cbor.decode(raw), record, run, PAGE)
            require(page['index'] == position and len(page['data']) == min(
                    PAGE_BYTES, index['byte_length'] - position * PAGE_BYTES), D.REFUSED_DIGEST)
            return raw
    return None


def assemble(record, run, fetch, *, boundary):
    """Verify every physical page against the original index and logical state digest."""
    boundary()
    _, index = index_for(record, run, fetch)
    parts = []
    size = index['byte_length']
    for number, cid in enumerate(index['page_cids']):
        boundary()
        raw = fetch(cid)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        page = checked(cbor.decode(raw), record, run, PAGE)
        require(page['index'] == number and len(page['data']) == min(PAGE_BYTES, size-number*PAGE_BYTES),
                D.REFUSED_DIGEST)
        parts.append(page['data'])
    state = b''.join(parts)
    require(ids.cid(state) == record['state_cid'] and ids.sha256(state) == record['state_digest'], D.REFUSED_DIGEST)
    boundary()
    return state


def validate_member(kind, value, rows, run):
    require(type(rows) is list and type(value) is dict and value.get('name') in ('router', 'indexer'), D.REFUSED_BINDING)
    key = 'faa/'+value['name']
    records = [S.FAA_RECORD_V2.decode(row['row']) for row in rows if
               (row['domain'], row['partition'], row['k']) == ('services', '0', key)]
    require(len(records) == 1, D.REFUSED_RECEIPT)
    record = records[0]
    if type(value.get('version')) is int and value['version'] < record['version']:
        services = {r['k']:r['row'] for r in rows if (r['domain'],r['partition']) == ('services','0')}
        from mesh.runtime.native_faa_round_bundle import retained_record
        record = S.FAA_RECORD_V2.decode(retained_record(services, run, record['name'], value['version']))
        require(kind == INDEX, D.REFUSED_POLICY)
        if record['version'] == 0:
            require(ids.cid(cbor.encode(value)) == run['native_faa_seed']['indexes'][record['name']], D.REFUSED_DIGEST)
        else:
            from mesh.runtime.native_faa_round_bundle import verify_projected
            stage = verify_projected(services, run, record['name'], record['version'])
            require(dict(cid=ids.cid(cbor.encode(value)), record=INDEX) in cbor.decode(stage['dependencies']),
                    D.REFUSED_DIGEST)
    checked(value, record, run, kind)


def export(record, run, add, labels, read_page):
    """Verify every original byte while exporting only the signed index and dependency vector."""
    deps = record['dependencies']
    vector = add(deps, labels.get(deps, 'source-dependency-vector'), _seed_dependencies(record, run))
    entries = cbor.decode(vector)
    S.dependency_vector_bytes(entries)
    blobs = {deps: vector}
    for entry in entries:
        cid, label = entry['cid'], entry['record']
        require(label != PAGE, D.REFUSED_POLICY)
        blobs[cid] = add(cid, label)
    def fetch(cid):
        return blobs[cid] if cid in blobs else read_page(cid)
    return assemble(record, run, fetch, boundary=lambda: None)


def source_index(row, run, fetch):
    record = S.FAA_RECORD_V2.decode(row['row'])
    require(row['k'] == 'faa/'+record['name'] and record['settlement'] == 'canonical', D.REFUSED_RECEIPT)
    cid, index = index_for(record, run, fetch)
    return cid


def current_row(row):
    return (row['domain'], row['partition']) == ('services', '0') and row['k'] in ('faa/router', 'faa/indexer')


def retained_indexes(combined, run, fetch):
    from mesh.control.native_faa_paging import accepted_work
    if not accepted_work(run):
        return set()
    services = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('services','0')}
    indexes = set()
    for name in S.FAA_NAMES:
        for key, raw in services.items():
            if key.startswith('faa/'+name+'/'):
                from mesh.runtime.native_faa_round_bundle import retained_record
                record = S.FAA_RECORD_V2.decode(raw)
                require(key == f"faa/{name}/{record['version']}" and
                        retained_record(services, run, name, record['version']) == raw, D.REFUSED_BINDING)
                indexes.add((index_for(record, run, fetch)[0], INDEX))
    return indexes


def page_selection(value):
    require(type(value) is dict and set(value) == {'kind', 'selector', 'index_cid', 'index', 'page_cid'}
            and value['kind'] == 'faa-version-page' and ids.is_cid(value['index_cid'])
            and ids.is_cid(value['page_cid']) and type(value['index']) is int and value['index'] >= 0,
            D.REFUSED_BINDING)
    return S.FAA_VERSION_GET.validate(value['selector'])


def selected_page(record, run, fetch, selection):
    page_selection(selection)
    cid, index = index_for(record, run, fetch)
    number = selection['index']
    require(cid == selection['index_cid'] and number < len(index['page_cids'])
            and index['page_cids'][number] == selection['page_cid'], D.REFUSED_PREDECESSOR)
    raw = fetch(selection['page_cid'])
    require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == selection['page_cid'],
            D.REFUSED_DIGEST)
    page = checked(cbor.decode(raw), record, run, PAGE)
    require(page['index'] == number and len(page['data']) == min(PAGE_BYTES, index['byte_length']-number*PAGE_BYTES),
            D.REFUSED_DIGEST)
    return raw



def verify_logical(metadata, raw, run):
    S.FAA_STATE_METADATA.validate(metadata)
    require(type(raw) is bytes and 0 < len(raw) <= validate(run)['max_state_bytes'], D.REFUSED_LIMIT)
    require(ids.cid(raw) == metadata['state_cid'] and ids.sha256(raw) == metadata['state_digest'], D.REFUSED_DIGEST)


def replica_ref(metadata):
    return dict(domain='services', key=f"faa-outcome/{metadata['name']}/{metadata['version']}",
                kind='native-faa-pages', dependencies=metadata['dependencies'], proposal_cid=metadata['proposal_cid'])


def stage_part(service, metadata, role, raw, *, participant, boundary):
    """Stage only bytes reachable from this signed metadata on this replica disk."""
    boundary()
    validate(service.ro)
    S.FAA_STATE_METADATA.validate(metadata)
    require(S.binding_of(metadata) == S.binding_of(service.ro) and type(raw) is bytes and
            0 < len(raw) <= S.BULK_BYTES and role in ('dependencies', INDEX, PAGE), D.REFUSED_BINDING)
    fetch = lambda cid: service.disk.dyn_read_blob(service.binding, cid)
    cid = ids.cid(raw)
    if role == 'dependencies':
        require(cid == metadata['dependencies'] and len(raw) <= S.CONTROL_BYTES, D.REFUSED_DIGEST)
        entries = cbor.decode(raw)
        S.dependency_vector_bytes(entries)
        require(sum(r['record'] == INDEX for r in entries) == 1, D.REFUSED_RECEIPT)
    elif role == INDEX:
        actual, _ = index_for(metadata, service.ro, lambda key: raw if key == cid else fetch(key))
        require(cid == actual, D.REFUSED_DIGEST)
    else:
        _, index = index_for(metadata, service.ro, fetch)
        page = checked(cbor.decode(raw), metadata, service.ro, PAGE)
        number = page['index']
        require(number < len(index['page_cids']) and cid == index['page_cids'][number] and
                len(page['data']) == min(PAGE_BYTES, index['byte_length']-number*PAGE_BYTES), D.REFUSED_DIGEST)
    boundary()
    stored = service.disk.dyn_stage_preparations(service.binding, [(role, raw)], participant=participant,
        quota=service.staging_quota, refs=[replica_ref(metadata)])
    require(stored == [cid] and fetch(cid) == raw, D.REFUSED_DIGEST)
    boundary()
    return cid


def replica_receipt(service, signed, *, service_pubkey, seed, failure_domain, participant, boundary):
    from mesh.runtime.backbone.dyn_handlers.publication import _faa_durability
    from mesh.wire import envelope
    boundary()
    metadata = S.FAA_STATE_METADATA.validate(envelope.verify('faa-state', signed, service_pubkey).body)
    require(S.binding_of(metadata) == S.binding_of(service.ro), D.WRONG_RUN)
    fetch = lambda cid: service.disk.dyn_read_blob(service.binding, cid)
    # Reassemble from the replica's own durable bytes immediately before signing.
    state = assemble(metadata, service.ro, fetch, boundary=boundary)
    verify_logical(metadata, state, service.ro)
    service.disk.dyn_stage_preparations(service.binding, [('faa-metadata', signed)], participant=participant,
        quota=service.staging_quota, refs=[replica_ref(metadata)])
    require(fetch(ids.cid(signed)) == signed, D.REFUSED_DIGEST)
    boundary()
    return _faa_durability(metadata, seed, failure_domain)
