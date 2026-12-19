"""Check a resident checkpoint transition against G and the installed T25 states."""
from mesh.control.native_faa_paging import basis_records, validate as paging
from mesh.control.native_faa_seed import validate as seed
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_numerical import MLX, SPARK
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D


def _unchanged(archive, indices, replacements, *, boundary):
    """Compare every other checkpoint leaf, including optimizer, RNG and owner."""
    from mesh.runtime.fleet_formats.torch_checkpoint import REF
    if indices[0]['format'] == SPARK:
        states = []
        for index in indices:
            boundary()
            manifest = archive.read(index['payload'], boundary=boundary)
            row = archive._spark_metadata(manifest, index)
            del row['elapsed_ns']
            model = row['state']['model']
            for name, shape in replacements.items():
                leaf = model.get(name)
                require(type(leaf) is dict and set(leaf) == {REF} and leaf[REF][:2] ==
                        ('float32', shape), D.REFUSED_DIGEST)
                del model[name]
            states.append(pack(row))
        require(states[0] == states[1], D.REFUSED_PREDECESSOR,
                'a non-FAA Spark checkpoint leaf changed between steps')
    else:
        require(indices[0]['format'] == MLX, D.REFUSED_BINDING)
        before, after = indices
        old_header = archive._mlx_header_bytes(before, boundary=boundary)
        new_header = archive._mlx_header_bytes(after, boundary=boundary)
        require(old_header == new_header, D.REFUSED_PREDECESSOR)
        header = unpack(old_header)
        require(all(header['arrays'].get(name) == ('float32', shape)
                    for name, shape in replacements.items()), D.REFUSED_PREDECESSOR)
        left, right = before['payload'], after['payload']
        require(len(left) == len(right), D.REFUSED_DIGEST)
        for (key, original), (other, changed) in zip(left, right, strict=True):
            boundary()
            require(key == other and (original == changed or key.rpartition('@')[0] in replacements),
                    D.REFUSED_PREDECESSOR, 'a non-FAA MLX checkpoint record changed between steps')
    boundary()


def verify_rank(producer, run, prior, observed, *, capture=None):
    verify_transition(producer.operation.numerical, producer.operation.sequence, producer.original, run,
                      cbor.decode(prior['request'])['job'], observed['after'], producer.budget, capture=capture)


def verify_transition(numerical, sequence, original, run, previous_job, previous, budget, *, capture=None):
    """Reopen the two local captures bound to the accepted G and the new numerical job."""
    from mesh.runtime.fleet_native_faa import rank_version
    from mesh.runtime.fleet_native_faa_basis import checkpoint_reader, targets, verify

    require(paging(run)['v'] in (4, 5), D.REFUSED_POLICY)
    client = numerical.client
    old_job = envelope.open_envelope(previous_job)['_body']
    old, new = basis_records(old_job['faa_bases']), basis_records(original['faa_bases'])
    current = original['before']
    require(all(current[k] == previous[k] for k in ('v','format','steps','productive_tokens','microsteps')),
            D.REFUSED_PREDECESSOR)
    if old == new:
        require(previous == current, D.REFUSED_PREDECESSOR)
        return
    require(previous['microsteps'] == 0, D.REFUSED_PREDECESSOR)
    with budget.locked(numerical.journal.lock):
        numerical._check()
        row = numerical.journal.db.execute(
            "SELECT result FROM native_numerical_observation WHERE seq=? AND phase='INPUT_VERIFIED'",
            (sequence-1,)).fetchone()
        require(row is not None, D.REFUSED_RECEIPT)
        predecessor = cbor.decode(row[0])
    require(predecessor['after'] == previous, D.REFUSED_PREDECESSOR)
    archive = numerical.archive
    reference = original['checkpoint']
    indices = (archive.index(predecessor['checkpoint'], boundary=budget.check),
               archive.index(reference, boundary=budget.check))
    require(tuple(i['observation'] for i in indices) == (previous, current), D.REFUSED_DIGEST)
    queries = targets(client, deadline=budget.deadline, paired=True)
    require({name:q['record_cid'] for name,q in queries.items()} == new, D.REFUSED_PREDECESSOR)
    policy = seed(run)
    read = checkpoint_reader(archive, reference, current, boundary=budget.check)
    replaced = {}
    for name in new:
        if old[name] == new[name]:
            continue
        record, snapshot = rank_version(client.fleet, queries[name], deadline=budget.deadline)
        require(record['source_cid'] == old[name] and record['version'] > 0 and
                record['base'] + 1 == record['version'], D.REFUSED_PREDECESSOR)

        def tensor(key, shape, price):
            value = read(key, shape, price)
            if current['format'] == SPARK:
                path = key.replace('.router.gate.weight', '.router.qb_beta') if price else key
            else:
                path = 'router/'+key.split('.')[1] if price else 'param/'+key
            require(path not in replaced, D.REFUSED_DUPLICATE)
            replaced[path] = tuple(shape)
            return value
        verify(snapshot, run, policy, tensor, boundary=budget.check)
        if capture is not None:
            capture(name, record, snapshot)
    require(bool(replaced), D.REFUSED_BINDING)
    _unchanged(archive, indices, replaced, boundary=budget.check)
    require(targets(client, deadline=budget.deadline, paired=True) == queries, D.HEAD_BELOW_FLOOR)
    budget.check()
