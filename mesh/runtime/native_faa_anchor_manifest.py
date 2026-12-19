"""Original TensorBytes chunk identities of the published N weights on each native checkpoint."""
import math

from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


_checkpoint_metadata = V.TypedDecodeCache()


def _map_fields(encoded):
    # The caller has already decoded and validated the entire typed manifest.
    # Preserve its independently encoded child values when changing only FAA leaves.
    tag, entries = cbor.decode(encoded)
    require(tag == 'map', D.REFUSED_BINDING)
    return dict(entries)


def _encode_fields(fields):
    return cbor.encode(['map', [[key, fields[key]] for key in sorted(fields)]])


def _spark_overlay(original, replacements, *, restore=True):
    """Rebuild only the enclosing typed maps of already verified model leaves."""
    state_key, model_key = V.pack('state'), V.pack('model')
    fields = _map_fields(original)
    state = _map_fields(fields[state_key])
    model = _map_fields(state[model_key])
    for key, leaf in replacements.items():
        model[V.pack(key)] = V.pack(leaf)
    state[model_key] = _encode_fields(model)
    fields[state_key] = _encode_fields(state)
    manifest = _encode_fields(fields) if restore else None
    del fields[V.pack('elapsed_ns')]
    return ids.sha256(_encode_fields(fields)), manifest


def geometry(name):
    from mesh.runtime.fleet_native_faa_backward import specs
    require(name in ('indexer', 'router'), D.REFUSED_BINDING)
    entries = {}
    for key, spec in specs().items():
        if key.endswith('.router.gate.weight') == (name == 'router'):
            entries[key] = ('param/'+key, spec.shape)
            if name == 'router':
                entries[key.replace('.router.gate.weight', '.router.qb_beta')] = (
                    'router/'+key.split('.')[1], (spec.shape[0],))
    return entries


def limits():
    from mesh.runtime.fleet_formats.torch_checkpoint import CHUNK
    from mesh.participant.backends.mlx_native.checkpoint import CHUNK_ELEMENTS
    return CHUNK // 4, CHUNK_ELEMENTS


def build(run, name, state, boundary, *, retain=None):
    from mesh.control.native_faa_seed import validate
    from mesh.runtime.fleet_formats.torch_tensors import capture_tensor
    from mesh.runtime.fleet_native_faa_basis import published
    from mesh.runtime.fleet_proofs import FaaSnapshot
    snap = FaaSnapshot(name, state)
    require(snap.version > 0, D.REFUSED_PREDECESSOR)
    policy = validate(run)
    rows = {}
    for key, shape, price, value in published(snap, run, policy, boundary=boundary):
        path = key.replace('.router.gate.weight', '.router.qb_beta') if price else key
        flat = value.contiguous().view(-1)
        groups = []
        for group, size in enumerate(limits()):
            chunks = []
            for start in range(0, flat.numel(), size):
                boundary()
                part = flat[start:start+size]
                spec = V.TensorSpec('chunk', 'float32', tuple(part.shape), ('element',))
                payload = V.pack(capture_tensor(part, source_spec=spec, expected_spec=spec))
                checksum = ids.sha256(payload)
                if retain is not None:
                    retain(group, ids.CID_PREFIX + checksum, payload)
                chunks.append(checksum)
            groups.append(chunks)
        rows[path] = groups
    boundary()
    return cbor.encode(rows)


def checked(raw, name):
    from mesh.control import schema as S
    require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    rows = cbor.decode(raw)
    layout = geometry(name)
    require(type(rows) is dict and rows.keys() == layout.keys(), D.REFUSED_BINDING)
    for key, groups in rows.items():
        count = math.prod(layout[key][1])
        require(type(groups) is list and len(groups) == 2 and all(type(group) is list and
                len(group) == (count + size - 1)//size and all(type(x) is bytes and len(x) == 32 for x in group)
                for group,size in zip(groups, limits(), strict=True)), D.REFUSED_BINDING)
    return rows


@V.unpacking_scope(shared=_checkpoint_metadata)
def _derive(run, publication, predecessor, directories, boundary, *, restore):
    """Derive the new numerical root from the accepted G preimage without device math."""
    import hashlib
    from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
    from mesh.runtime.fleet_native_numerical import MLX, SPARK, mlx_record_preimage
    from mesh.runtime.fleet_formats.torch_checkpoint import REF
    previous = predecessor['observed']['after']
    reference = predecessor['value']['checkpoint']
    require(previous['microsteps'] == 0 and directories and publication.value['reference'] == reference,
            D.REFUSED_PREDECESSOR)
    view = CheckpointReadback(run, publication.read, boundary=boundary)
    index = view.index(reference, boundary=boundary)
    require(index['observation'] == previous, D.REFUSED_DIGEST)
    if index['format'] == SPARK:
        original = view.read(index['payload'], boundary=boundary)
        row = view._spark_metadata(original, index)
        model = row['state']['model']
        replacements = {}
        for name, raw in directories.items():
            layout = geometry(name)
            for key, (hashes, _) in checked(raw, name).items():
                boundary()
                old = model.get(key)
                shape = layout[key][1]
                require(type(old) is dict and set(old) == {REF} and old[REF][:2] ==
                        ('float32', shape) and len(old[REF][2]) == len(hashes), D.REFUSED_PREDECESSOR)
                replacements[key] = {REF: ('float32', shape, tuple(d.hex() for d in hashes))}
        digest, manifest = _spark_overlay(original, replacements, restore=restore)
        if restore:
            payload = ids.cid(manifest)
            metadata = {payload: manifest}
    else:
        require(index['format'] == MLX, D.REFUSED_BINDING)
        header = V.unpack(view.read(index['payload'][0][1], boundary=boundary))
        replacements = {}
        step = limits()[1]
        for name, raw in directories.items():
            layout = geometry(name)
            for key, (_, hashes) in checked(raw, name).items():
                path, shape = layout[key]
                require(header['arrays'].get(path) == ('float32', shape), D.REFUSED_PREDECESSOR)
                for number, checksum in enumerate(hashes):
                    replacements[f'{path}@{number*step}'] = checksum
        entries = []
        metadata = {}
        old_root, new_root = hashlib.sha256(), hashlib.sha256()
        for key, cid in index['payload']:
            boundary()
            size = publication.value['objects'][cid]['size']
            old_hash = cid[len(ids.CID_PREFIX):]
            original = mlx_record_preimage(key, size, old_hash)
            old_root.update(original)
            # Replacement tensors keep their exact dtype, extent and original
            # TensorBytes encoding, including the size of the last fragment.
            checksum = replacements.pop(key, old_hash)
            new_root.update(original if checksum == old_hash else mlx_record_preimage(key, size, checksum))
            if restore:
                entries.append((key, ids.CID_PREFIX + checksum))
        require(not replacements and old_root.digest() == previous['digest'], D.REFUSED_DIGEST)
        digest = new_root.digest()
        payload = tuple(entries)
    boundary()
    observation = dict(previous, digest=digest)
    if not restore:
        return observation, None, None
    index_bytes = V.pack(dict(index, payload=payload, observation=observation))
    root = ids.cid(index_bytes)
    metadata[root] = index_bytes
    return observation, dict(reference, root=root), metadata


def project(run, publication, predecessor, directories, *, boundary):
    return _derive(run, publication, predecessor, directories, boundary, restore=False)[0]


def restore_input(run, predecessor, publication, snapshots, boundary):
    """Build a private restore view from the full G checkpoint and certified N bytes."""
    from mesh.runtime.fleet_native_numerical import SPARK
    reference = predecessor['value']['checkpoint']
    prior = predecessor['observed']['after']
    target = 0 if prior['format'] == SPARK else 1
    payloads, directories = {}, {}
    def keep(group, cid, raw):
        if group == target:
            payloads[cid] = raw
    for snapshot in snapshots:
        require(snapshot.name not in directories, D.REFUSED_DUPLICATE)
        directories[snapshot.name] = build(run, snapshot.name, snapshot.raw, boundary, retain=keep)
    if not directories:
        return reference, prior, publication.read
    observation, reference, metadata = _derive(run, publication, predecessor, directories, boundary, restore=True)
    payloads.update(metadata)
    def read(cid):
        boundary()
        return payloads[cid] if cid in payloads else publication.read(cid)
    return reference, observation, read


def _installed_directory(rows, run, name, raw, parent_cid):
    from mesh.control import schema as S
    from mesh.runtime.native_faa_round_bundle import proposal_schema, verify_projected
    record = S.FAA_RECORD_V2.decode(raw)
    stage = verify_projected(rows, run, name, record['version'])
    require(stage['record'] == raw, D.REFUSED_RECEIPT)
    require(record['source_cid'] == parent_cid, D.REFUSED_PREDECESSOR)
    return proposal_schema(run, record['version']).decode(stage['proposal'])['anchors']


def archived_baseline(run, services, predecessor, job, read, *, boundary):
    """Recompute the transition from immutable G metadata and the retained T25 source."""
    from mesh.control.native_checkpoint_source import read_manifest
    from mesh.control.native_faa_paging import basis_records, checkpoint_anchors
    from mesh.runtime.fleet_native_checkpoint import CheckpointPublication
    from mesh.wire import envelope
    require(checkpoint_anchors(run), D.REFUSED_POLICY)
    previous = envelope.open_envelope(cbor.decode(predecessor['value']['request'])['job'])['_body']
    require(job['sequence'] == previous['sequence']+1 and
            job['predecessor']['record_cid'] == ids.cid(predecessor['raw']) and
            all(previous[k] == job[k] for k in ('participant_id','incarnation','capacity_class','package_digest',
                                                  'source','run_object_cid')), D.REFUSED_PREDECESSOR)
    old, new = basis_records(previous['faa_bases']), basis_records(job['faa_bases'])
    if old == new:
        return predecessor['observed']['after']
    require(callable(read), D.REFUSED_PREDECESSOR)
    directories = {}
    for name, cid in new.items():
        if old[name] != cid:
            raw = services.get('faa/'+name)
            if type(raw) is bytes and ids.cid(raw) != cid:
                from mesh.control import schema as S
                history = [value for key, value in services.items() if key.startswith('faa/'+name+'/')
                           and ids.cid(value) == cid]
                require(len(history) == 1, D.REFUSED_PREDECESSOR)
                raw, = history
                require(S.FAA_RECORD_V2.decode(raw)['name'] == name, D.REFUSED_BINDING)
            require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_PREDECESSOR)
            directories[name] = _installed_directory(services, run, name, raw, old[name])
    require(directories, D.REFUSED_PREDECESSOR)
    manifest = read_manifest(predecessor['value']['manifest_locator'], read, boundary)
    publication = CheckpointPublication(manifest, run, read, boundary=boundary)
    return project(run, publication, predecessor, directories, boundary=boundary)


def _current_directories(cut, predecessor, job):
    """Resolve each immediate T25 successor of the original G job at this cut."""
    from mesh.control import schema as S
    from mesh.control.native_faa_paging import basis_records, checkpoint_anchors
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.fleet_faa_read import verify_commitments
    from mesh.wire import envelope
    require(checkpoint_anchors(cut._run), D.REFUSED_POLICY)
    previous = envelope.open_envelope(cbor.decode(predecessor['value']['request'])['job'])['_body']
    old, new = basis_records(previous['faa_bases']), basis_records(job['faa_bases'])
    current = {name: cut.record('services', 'faa/'+name, S.FAA_RECORD_V2) for name in new}
    require(all(row.cid == new[name] for name, row in current.items()), D.REFUSED_PREDECESSOR)
    rows = {k:raw for (domain, part, k), raw in cut._rows.items() if (domain, part) == ('services','0')}
    directories = {}
    for name, row in current.items():
        parent = accepted_version(cut, row, name)
        verify_commitments(cut, row.value)
        if old[name] != row.cid:
            require(row.value['version'] > 0 and row.value['source_cid'] == old[name] ==
                    ids.cid(S.FAA_RECORD_V2.encode(parent)), D.REFUSED_PREDECESSOR)
            directories[name] = _installed_directory(rows, cut._run, name, row.raw, old[name])
    cut._check_current()
    return directories, tuple(current.values())


def _observation(cut, predecessor, publication, directories):
    expected = (project(cut._run, publication, predecessor, directories, boundary=cut.budget.check)
                if directories else predecessor['observed']['after'])
    cut._check_current()
    return expected


def baseline(cut, predecessor, job, publication):
    directories, current = _current_directories(cut, predecessor, job)
    return _observation(cut, predecessor, publication, directories), current


def supervisor_baseline(fleet, cut, predecessor, job):
    from mesh.control.native_checkpoint_source import read_manifest
    from mesh.runtime.fleet_native_checkpoint import CheckpointPublication
    from mesh.runtime.fleet_native_checkpoint_source import part_reader
    directories, _ = _current_directories(cut, predecessor, job)
    read_many = part_reader(fleet, cut, job['sequence']-1, ids.cid(predecessor['raw']))
    def read(cid):
        return read_many([cid])[0]
    raw = read_manifest(predecessor['value']['manifest_locator'], read, cut.budget.check)
    publication = CheckpointPublication(raw, cut._run, read, boundary=cut.budget.check)
    return _observation(cut, predecessor, publication, directories)
