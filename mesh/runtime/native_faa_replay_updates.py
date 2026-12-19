"""Content-addressed canonical N inputs for a native replay after a physical install."""
from mesh.control import schema as S
from mesh.control.native_faa_paging import PAGE_BYTES, basis_records, checkpoint_anchors, productive_version, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def enabled(run, job):
    sequence = job.get('sequence')
    return checkpoint_anchors(run) and job.get('v') == 3 and type(sequence) is int and sequence > 1


def changed(previous, current):
    prior = envelope.open_envelope(cbor.decode(previous['request'])['job'])['_body']
    old, new = basis_records(prior['faa_bases']), basis_records(current)
    return {name: old[name] for name in new if new[name] != old[name]}


def descriptors(job, run, predecessor):
    if not enabled(run, job):
        require('faa_updates' not in job, D.REFUSED_POLICY)
        return {}
    updates = job['faa_updates']
    parents = changed(predecessor['value'], job['faa_bases'])
    require(type(updates) is dict and updates.keys() == parents.keys(), D.REFUSED_PREDECESSOR)
    limit = validate(run)['max_state_bytes']
    for name, row in updates.items():
        require(type(row) is dict and set(row) == {'record','size','parts'} and
                type(row['size']) is int and 0 < row['size'] <= limit and type(row['parts']) is tuple
                and len(row['parts']) == (row['size']+PAGE_BYTES-1)//PAGE_BYTES and
                all(ids.is_cid(cid) for cid in row['parts']), D.REFUSED_LIMIT)
        require(type(row['record']) is bytes and 0 < len(row['record']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
        record = S.FAA_RECORD_V2.decode(row['record'])
        version = productive_version(run, record['version'])
        require(ids.cid(row['record']) == job['faa_bases'][name] and S.binding_of(record) == S.binding_of(run)
                and record['name'] == name and record['source_cid'] == parents[name] and
                (record['term'], record['round'], record['base'], record['settlement']) ==
                (version+1, version, version-1, 'canonical'), D.REFUSED_PREDECESSOR)
    return updates


def part_ids(job):
    return {cid for row in job.get('faa_updates', {}).values() for cid in row['parts']}


def split_state(record, state, parts, check):
    chunks = []
    for offset in range(0, len(state.raw), PAGE_BYTES):
        check()
        piece = state.raw[offset:offset+PAGE_BYTES]
        cid = ids.cid(piece)
        parts[cid] = piece
        chunks.append(cid)
    return dict(record=S.FAA_RECORD_V2.encode(record), size=len(state.raw), parts=tuple(chunks))


def rank_sources(client, run, job, *, deadline):
    from mesh.runtime.fleet_native_faa import rank_version
    from mesh.runtime.fleet_native_faa_basis import targets
    from mesh.runtime.fleet_native_predecessor import predecessor
    from mesh.runtime.committed_reads import ReadBudget
    prior = predecessor(job, run)
    parents = changed(prior['value'], job['faa_bases'])
    queries = targets(client, deadline=deadline, paired=True)
    require({k:q['record_cid'] for k,q in queries.items()} == job['faa_bases'], D.REFUSED_PREDECESSOR)
    updates, parts = {}, {}
    check = ReadBudget(deadline, client.endpoint.cancel).check
    for name, parent in parents.items():
        record, state = rank_version(client.fleet, queries[name], deadline=deadline)
        require(record['source_cid'] == parent, D.REFUSED_PREDECESSOR)
        updates[name] = split_state(record, state, parts, check)
    require(targets(client, deadline=deadline, paired=True) == queries, D.HEAD_BELOW_FLOOR)
    descriptors(dict(job, faa_updates=updates), run, prior)
    check()
    return updates, parts


def accepted_parts(job, cut, *, fetch, check_state=False):
    """Read a bounded replay fragment only through the original wrapped FAA page."""
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.fleet_faa_read import verify_commitments
    from mesh.runtime import native_faa_pages as pages
    import hashlib

    def page(location):
        part, size, record, number, wrapped = location
        cut._check_current()
        raw = fetch(wrapped)
        require(type(raw) is bytes and ids.cid(raw) == wrapped, D.REFUSED_DIGEST)
        value = pages.checked(cbor.decode(raw), record, cut._run, pages.PAGE)
        require(value['index'] == number and len(value['data']) == size and ids.cid(value['data']) == part,
                D.REFUSED_DIGEST)
        cut._check_current()
        return value['data']

    locations = {}
    for name, update in job.get('faa_updates', {}).items():
        row = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
        require(row.raw == update['record'], D.REFUSED_PREDECESSOR)
        accepted_version(cut, row, name)
        verify_commitments(cut, row.value)
        _, index = pages.index_for(row.value, cut._run, cut.blob)
        require(index['byte_length'] == update['size'] and len(update['parts']) == len(index['page_cids']),
                D.REFUSED_DIGEST)
        state = hashlib.sha256()
        for number, (part, wrapped) in enumerate(zip(update['parts'], index['page_cids'], strict=True)):
            size = min(PAGE_BYTES, update['size']-number*PAGE_BYTES)
            require(part not in locations or locations[part][1] == size, D.REFUSED_DIGEST)
            location = part, size, row.value, number, wrapped
            if check_state:
                state.update(page(location))
            locations[part] = location
        if check_state:
            require(ids.CID_PREFIX + state.digest() == row.value['state_cid'], D.REFUSED_DIGEST)

    return {cid:loc[1] for cid,loc in locations.items()}, lambda cid: page(locations[cid])


def states(job, run, read, boundary):
    from mesh.runtime.fleet_proofs import FaaSnapshot
    for name, update in job.get('faa_updates', {}).items():
        pieces = []
        for i, cid in enumerate(update['parts']):
            boundary()
            raw = read(cid)
            require(type(raw) is bytes and ids.cid(raw) == cid and
                    len(raw) == min(PAGE_BYTES, update['size']-i*PAGE_BYTES), D.REFUSED_DIGEST)
            pieces.append(raw)
        state = b''.join(pieces)
        record = S.FAA_RECORD_V2.decode(update['record'])
        yield FaaSnapshot.from_record(name, state, record, run=run)
    boundary()
