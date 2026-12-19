"""Match the certified pre-step checkpoint to the two current canonical FAA bases."""
from mesh.control.native_faa_seed import NAMES, validate
from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.fleet_native_numerical import SPARK, MLX, validate as numerical
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def accepted(cut, records):
    from mesh.control import schema as S
    from mesh.control.native_faa_paging import basis_records
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.fleet_faa_read import verify_commitments
    for name, cid in basis_records(records).items():
        row = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
        require(ids.cid(row.raw) == cid and row.value['name'] == name
                and row.value['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
        accepted_version(cut, row, name)
        verify_commitments(cut, row.value)
    cut._check_current()


def targets(client, *, deadline, paired=False):
    from mesh.runtime.fleet_native_faa import TARGET

    if paired:
        rows = client.request(TARGET, dict(names=list(NAMES)), deadline=deadline)
        require(type(rows) is dict and rows.keys() == set(NAMES), D.REFUSED_BINDING)
    else:
        rows = {name: client.request(TARGET, dict(name=name), deadline=deadline) for name in NAMES}
    for name, row in rows.items():
        require(type(row) is dict and set(row) == {'name', 'source_head_cid', 'record_cid', 'peer_id'}
                and row['name'] == name and ids.is_cid(row['source_head_cid'])
                and ids.is_cid(row['record_cid']) and type(row['peer_id']) is bytes, D.REFUSED_BINDING)
    require(len({row['source_head_cid'] for row in rows.values()}) == 1, D.HEAD_BELOW_FLOOR)
    return rows


def installed(state_path, subject, queries, source_head, budget):
    """Match both accepted records to the same durable resident installation before math."""
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from mesh.runtime.fleet_native_faa_successor import _base
    from mesh.runtime.fleet_owner import OwnerRpcJournal
    from mesh.runtime.fleet_state_transfer import _bounded_statements

    require(ids.is_cid(source_head)
            and all(queries[name]['source_head_cid'] == source_head for name in NAMES), D.HEAD_BELOW_FLOOR)
    path = Path(state_path).with_suffix('.native-faa.sqlite')
    budget.check()
    require(path.is_file(), D.REFUSED_PREDECESSOR)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=0)) as db:
            with _bounded_statements(db, budget.deadline, budget.cancel) as execute:
                execute('BEGIN')
                require(execute('SELECT boot FROM owner_boot WHERE id=1').fetchone() ==
                        (OwnerRpcJournal._boot_identity(),), D.UNKNOWN_COMMIT)
                records = {name: _base(execute, name, subject, full=False)[0] for name in NAMES}
    except sqlite3.DatabaseError as exc:
        raise DynError(D.UNKNOWN_COMMIT, 'cannot establish the original native FAA installation') from exc
    require(all(records[name] == queries[name]['record_cid'] for name in NAMES), D.REFUSED_PREDECESSOR)
    budget.check()
    return records


def checkpoint_reader(archive, reference, observation, *, boundary):
    index = archive.index(reference, boundary=boundary)
    require(index['observation'] == numerical(observation), D.REFUSED_DIGEST)
    if index['format'] == SPARK:
        from mesh.runtime.fleet_formats.torch_checkpoint import REF, _decode
        bundle = archive.spark_bundle(reference, boundary=boundary)
        model = V.unpack(bundle.manifest)['state']['model']

        def read(name, shape, price):
            key = name.replace('.router.gate.weight', '.router.qb_beta') if price else name
            row = model.get(key)
            require(type(row) is dict and set(row) == {REF} and type(row[REF]) is tuple
                    and len(row[REF]) == 3 and row[REF][:2] == ('float32', shape)
                    and type(row[REF][2]) is tuple, D.REFUSED_DIGEST)
            return _decode(row, bundle)
    else:
        from mesh.runtime.fleet_formats.torch_tensors import tensor_from_bytes
        from mesh.runtime.fleet_native_mlx_restore import MLXCheckpointTensors
        require(index['format'] == MLX, D.REFUSED_POLICY)
        header = archive._mlx_header(index, boundary=boundary)
        require(type(header) is dict and type(header.get('arrays')) is dict, D.REFUSED_DIGEST)
        tensors = MLXCheckpointTensors(archive, header, index['payload'][1:], boundary)

        def read(name, shape, price):
            key = 'router/'+name.split('.')[1] if price else 'param/'+name
            require(header['arrays'].get(key) == ('float32', shape), D.REFUSED_DIGEST)
            return tensor_from_bytes(tensors.tensor(key))
    return read


def published(snapshot, run, policy, *, boundary):
    from mesh.runtime import indexer_faa, router_faa
    from mesh.runtime.fleet_native_faa_backward import specs
    from mesh.runtime.fleet_proofs import FaaSnapshot
    import torch

    require(type(snapshot) is FaaSnapshot and snapshot.name in NAMES
            and (snapshot.run_id, snapshot.lineage_id) == (run['run_id'], run['lineage_id']), D.WRONG_RUN)
    name = snapshot.name
    kernel = indexer_faa if name == 'indexer' else router_faa
    state = kernel.decode_state(snapshot.raw)
    # Canonical N stores its configuration as JSON (tuple-valued betas become a list).
    import json
    require(json.dumps(state['config'], sort_keys=True, allow_nan=False) ==
            json.dumps(V.unpack(policy['configs'][name]), sort_keys=True, allow_nan=False), D.REFUSED_POLICY)
    if snapshot.version == 0:
        require(ids.cid(snapshot.raw) == policy['states'][name], D.REFUSED_PREDECESSOR)
        weights = state['weights']
    else:
        require(state['last_receipt'] is not None, D.REFUSED_RECEIPT)
        weights = kernel.published_weights(state)
    layouts = {k:v for k,v in specs().items() if k.endswith('.router.gate.weight') == (name == 'router')}
    require(layouts.keys() == weights.keys(), D.REFUSED_BINDING)
    for key, spec in layouts.items():
        boundary()
        shape = spec.shape
        require(tuple(weights[key].shape) == shape, D.REFUSED_BINDING)
        yield key, shape, False, weights[key].to(torch.float32)
        if name == 'router':
            price = -state['expert_bias'][key]
            require(tuple(price.shape) == (shape[0],) and price.dtype == torch.float32, D.REFUSED_BINDING)
            yield key, (shape[0],), True, price
    boundary()


def verify(snapshot, run, policy, tensor, *, boundary):
    from mesh.runtime.fleet_native_faa_successor import _bits_equal
    for key, shape, price, expected in published(snapshot, run, policy, boundary=boundary):
        require(_bits_equal(tensor(key, shape, price), expected), D.REFUSED_DIGEST,
                'original numerical checkpoint differs from the canonical FAA publication')
    boundary()


def window(producer, run, signed):
    """Recover every contributor to this optimizer gradient, including zero-token gaps."""
    from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
    from mesh.wire import cbor, envelope

    journal, budget = producer.operation.numerical, producer.budget
    prior = []
    original = producer.original
    sequence = producer.operation.sequence
    inputs = [(original, signed, producer.result)]
    while original['before']['microsteps']:
        budget.check()
        sequence -= 1
        require(sequence > 0, D.REFUSED_PREDECESSOR,
                'original accumulated gradients require the certified history back to their empty window')
        src = RankCheckpointSource(producer.client, run, sequence, deadline=budget.deadline)
        with budget.locked(journal.journal.lock):
            journal._check()
            row = journal.journal.db.execute('SELECT original,phase,result FROM native_numerical_observation '
                'WHERE seq=?', (sequence,)).fetchone()
            require(row is not None and row[1] in ('CAPTURED','INPUT_VERIFIED'), D.REFUSED_PREDECESSOR)
            previous, result = cbor.decode(row[0]), cbor.decode(row[2])
        journal._original(previous, sequence)
        journal._result(result, previous)
        request = cbor.decode(src.value['request'])
        require(envelope.open_envelope(request['job'])['_body'].get('faa_bases') == previous['faa_bases'],
                D.REFUSED_PREDECESSOR)
        measured = src.observed
        if journal.faa_samples:
            job = envelope.open_envelope(request['job'])['_body']
            require(job['samples_cid'] == measured['samples_cid'] == result['faa_samples'], D.REFUSED_DIGEST)
        require(previous['seq'] == sequence and measured['optimizer_committed'] is False
                and previous['before'] == measured['before'] and result['after'] == measured['after']
                and measured['after'] == original['before']
                and result['batch']['batch_digest'] == measured['batch_digest']
                and result['actual_tokens'] == measured['actual_tokens']
                and previous['before']['microsteps'] + int(measured['actual_tokens'] > 0)
                    == measured['after']['microsteps'], D.REFUSED_PREDECESSOR)
        journal._class_matches(previous['class_source'], producer.original['class_source'])
        prior.append(src)
        inputs.append((previous, request, result))
        original = previous
    return inputs, prior


def productive_input(fleet, source_head, sequence, signed, before, measured, *, deadline, inputs=None):
    """Require the services T58 copy of this original G effect at the canonical FAA head."""
    from mesh.runtime.fleet_native_training_receipt import OPERATION, verify_local

    query = dict(sequence=sequence, services_head=source_head)
    if inputs is not None:
        query['v'] = 2
    result = fleet.client.request(OPERATION, query, deadline=deadline)
    if type(result) is dict and set(result) == {'accepted'}:
        require(result['accepted'] is False, D.REFUSED_RECEIPT)
        raise DynError(D.RETRY_UNAVAILABLE, 'productive G input has not been projected to services')
    if inputs is not None:
        require(type(result) is dict and set(result) == {'receipt', 'origin'}, D.REFUSED_RECEIPT)
        result, origin = result['receipt'], result['origin']
    context = fleet.client.context
    verify_local(result, fleet.run, context['participant_id'], context['incarnation'],
                 sequence, signed, before, measured)
    require(result['source_head_cid'] == source_head, D.HEAD_BELOW_FLOOR)
    if inputs is not None:
        from mesh.runtime.fleet_native_faa_origin import verify
        verify(origin, result, inputs, signed['job'], sequence)
        return origin


def observed(relay, *, peer, packets=False, retain=False):
    from mesh.control.native_training_source import enabled as projected_training
    from mesh.runtime.fleet_native_faa import rank_version
    from mesh.runtime.fleet_native_job_transport import NativeRelayReplay

    require(type(relay) is NativeRelayReplay, D.REFUSED_BINDING)
    fleet, producer = relay.fleet, relay.producer
    policy = validate(fleet.run)
    require(policy['v'] == 2, D.REFUSED_POLICY)
    deadline = relay.deadline
    require(fleet.run.get('native_faa_backward', {}).get('v') in (2, 3), D.REFUSED_POLICY)
    from mesh.wire import envelope
    require(envelope.open_envelope(relay.original['job'])['_body']['faa_bases'] == producer.original['faa_bases'],
            D.REFUSED_PREDECESSOR)
    originals, predecessors = window(producer, fleet.run, relay.original)
    productive = projected_training(fleet.run) and 'native_learner_roster' in fleet.run
    if packets:
        require(fleet.run['native_faa_backward']['v'] == 3 and productive, D.REFUSED_POLICY,
                'N packet preparation requires the original productive G projection')
    queries = targets(fleet.client, deadline=deadline, paired=producer.operation.numerical.faa_samples)
    source_head = queries[NAMES[0]]['source_head_cid']
    origins = []
    journal = producer.operation.numerical
    for original, signed, result in originals:
        require(original.get('faa_bases') == {name: queries[name]['record_cid'] for name in NAMES},
                D.REFUSED_PREDECESSOR, 'original numerical operation used another FAA installation')
        if productive:
            inputs = None
            if retain:
                from mesh.wire import cbor
                inputs = (cbor.decode(producer.operation.receipt) if original['seq'] == producer.operation.sequence
                          else journal.inputs.resolve(result['batch']['batch_id'], deadline=deadline))
            origin = productive_input(fleet, source_head, original['seq'], signed, original['before'], result,
                                      deadline=deadline, inputs=inputs)
            if retain:
                require(journal.archive.put(inputs['mask'], boundary=producer.budget.check) == origin['mask'],
                        D.REFUSED_DIGEST)
                origins.append(origin)
    # A projecting G is an ordinary retry. Fetch neither numerical state
    # until the services home has committed every original contributor.
    bases = {name:rank_version(fleet, query, deadline=deadline) for name, query in queries.items()}
    for original, _, _ in originals:
        tensor = checkpoint_reader(producer.operation.numerical.archive, original['checkpoint'],
                                   original['before'], boundary=producer.budget.check)
        for _, snapshot in bases.values():
            verify(snapshot, fleet.run, policy, tensor, boundary=producer.budget.check)
    with relay.observation(peer=peer) as signed:
        if packets:
            from mesh.runtime.fleet_native_faa_backward import job_evidence
            from mesh.runtime.fleet_native_faa_packet import from_window
            measured = envelope.open_envelope(signed)['_body']
            expected = job_evidence(producer, verify_retention=True)
            require(all(measured[key] == cid for key, cid in expected.items()), D.REFUSED_DIGEST)
            result = from_window(relay, bases, originals)
        else:
            result = bases, relay._gradients(signed)
        for source in predecessors:
            source.recheck()
    require(queries == targets(fleet.client, deadline=deadline, paired=producer.operation.numerical.faa_samples), D.HEAD_BELOW_FLOOR)
    producer.budget.check()
    if retain:
        from mesh.runtime.fleet_native_faa_packet_store import retain as save
        save(relay, result, list(reversed(origins)))
    return result
