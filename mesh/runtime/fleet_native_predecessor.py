"""Complete accepted predecessor bytes for fixed native replay factories.

Every current-source decision belongs to the parent. The isolated child
repeats the typed G receipts and full checkpoint readback before allocating
device state. No current learner result or local numerical journal is input.
"""
from mesh.control import schema as S
from mesh.control.native_predecessor import names
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def declared(job):
    parts = job['checkpoint_objects'] if job['v'] == 3 else ()
    require(type(parts) is tuple and len(parts) <= 300_000 and
        all(ids.is_cid(cid) for cid in parts) and len(set(parts)) == len(parts), D.REFUSED_BINDING)
    return set(parts)


def predecessor(job, run):
    from mesh.control.native_checkpoint_source import source
    require(type(job['sequence']) is int and 0 < job['sequence'] <= run['replay_window_keys'],
        D.REFUSED_BINDING)
    value = job['predecessor']
    if job['sequence'] == 1:
        require(value is None and not declared(job), D.REFUSED_PREDECESSOR)
        return None
    keys = names(job['participant_id'], job['incarnation'], job['sequence']-1)
    require(type(value) is dict and set(value) == {'raw','receipts'} and
        type(value['raw']) is bytes and len(value['raw']) <= S.CONTROL_BYTES and
        type(value['receipts']) is dict and set(value['receipts']) == set(keys[1:]) and
        all(type(raw) is bytes and 0 < len(raw) <= 4096 for raw in value['receipts'].values()),
        D.REFUSED_BINDING)
    row, observed = source({keys[0]:value['raw'], **value['receipts']}, run,
        participant_id=job['participant_id'], incarnation=job['incarnation'], sequence=job['sequence']-1)
    from mesh.wire import cbor, envelope
    prior = envelope.open_envelope(cbor.decode(row['request'])['job'])['_body']
    require(all(prior[k] == job[k] for k in ('participant_id','incarnation','capacity_class','source')),
        D.REFUSED_PREDECESSOR)
    return dict(value=row,observed=observed,raw=value['raw'])


def publication(job, run, read, boundary):
    from mesh.control.native_checkpoint_source import read_manifest
    from mesh.runtime.fleet_native_checkpoint import CheckpointPublication
    prior = predecessor(job, run)
    if prior is None:return None
    parts = declared(job)
    def checked(cid):
        boundary()
        require(cid in parts, D.REFUSED_BINDING)
        raw = read(cid)
        require(type(raw) is bytes and 0 < len(raw) <= 512 << 10 and ids.cid(raw) == cid,
            D.REFUSED_DIGEST)
        boundary()
        return raw
    row = prior['value']
    raw = read_manifest(row['manifest_locator'], checked, boundary)
    result = CheckpointPublication(raw, run, checked, boundary=boundary)
    expected = set(row['manifest_locator']['parts']) | {
        cid for value in result.value['objects'].values() for cid in value['parts']}
    require(parts == expected, D.REFUSED_BINDING,
        'worker must receive exactly the complete original accepted checkpoint')
    require(result.validate(prior['observed']['after']) == row['checkpoint'], D.REFUSED_DIGEST)
    return prior, result


def accepted_parts(job, accepted, cut, original_read, *, physical=None):
    """Resolve only accepted checkpoint members on this original G cut."""
    prior = predecessor(job, cut._run)
    require((prior is None) == (accepted is None), D.REFUSED_PREDECESSOR)
    if prior is not None:
        require(job['predecessor'] == dict(raw=accepted['raw'],
            receipts={k:v for k,v in accepted['rows'].items() if k.startswith('op/')}),
            D.REFUSED_PREDECESSOR)
    parts = declared(job)
    def physical_part(cid):
        # Ordinary head objects live in the control sink. G may retain a
        # checkpoint fragment solely on the elected relay's publication disk.
        from mesh.control.native_checkpoint_source import PART_BYTES
        def fetch(key):
            raw = cut._fetch(key)
            return physical(key) if raw is None else raw
        cut._check_current()
        raw = cut.cache.get(cid, fetch, cut.budget, limit=PART_BYTES)
        cut._check_current()
        return raw

    if physical is not None and prior is not None:
        from mesh.control.native_checkpoint_source import read_manifest
        from mesh.runtime.fleet_native_checkpoint_source import part_sizes
        locator = prior['value']['manifest_locator']
        manifest = read_manifest(locator, physical_part, cut.budget.check)
        extents = part_sizes(manifest, cut._run, physical_part, cut.budget.check)
        require(parts == set(locator['parts']).union(extents), D.REFUSED_PREDECESSOR)

    # InputArtifacts below repeats the FULL publication/closure validation
    # before any assignment or result can be committed. Do that once in this
    # request, rather than once here and again in that identical decoder.
    # The original export decoder checks every requested CID/extent and the
    # checkpoint decoder restricts reads and verifies the exact complete set.
    def read(cid):
        cut.budget.check()
        if cid not in parts:
            raw = original_read(cid)
        elif physical is None:
            raw = cut.blob(cid)
        else:
            raw = physical_part(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        cut.budget.check()
        return raw
    return read
