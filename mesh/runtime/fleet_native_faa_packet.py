"""Build the original N wire packets from worker-certified per-batch measurements."""
import struct

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import unpack
from mesh.runtime.fleet_native_faa_samples import GROUPS, read
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def schedule_coordinates(operands, job, step, run):
    from mesh.runtime.fleet_native_schedule import NativeSchedule

    require(type(operands) is tuple and operands, D.REFUSED_RECEIPT)
    values = []
    for row in operands:
        require(type(row) is dict and set(row) == {'step', 'clock', 'before', 'after', 'value'}
                and type(row['step']) is int and row['step'] == step - 1, D.REFUSED_BINDING)
        after = unpack(row['after'])
        require(type(after) is dict and set(after) == {'state', 'config'}, D.REFUSED_RECEIPT)
        schedule = NativeSchedule(dict(after['config'], state=after['state']), run=run,
                                  capacity_class=job['capacity_class'])
        require(after['state']['committed'] is not None, D.REFUSED_RECEIPT)
        tokens = schedule.clock.tokens_for_completed_step(step)
        require(schedule.clock._available.get(step) is True, D.REFUSED_RECEIPT)
        peak = schedule.args.lr
        rate = unpack(row['value'])
        require(type(rate) is float and type(peak) is float and peak > 0, D.REFUSED_POLICY)
        ratio = rate / peak
        require(0 <= ratio <= 4, D.REFUSED_POLICY)
        scale, = struct.unpack('f', struct.pack('f', ratio))
        values.append((tokens, scale))
    require(len(set(values)) == 1, D.REFUSED_PREDECESSOR)
    return values[0]


def update_coordinates(manifest, job, measured, run):
    """The same verified assignment and schedule used by the independent G replay."""
    from mesh.runtime.owner_assignment import BlockAssignment
    if not measured['optimizer_committed']:
        return {}
    assignment = BlockAssignment.from_bytes(manifest['assignment'])
    nodes = assignment.blocks_for(job['participant_id'], job['incarnation'])
    require(len(nodes) == 1, D.REFUSED_ROLE)
    step = measured['after']['steps']
    tokens, scale = schedule_coordinates(manifest['rates'], job, step, run)
    return dict(node=nodes[0], step=step, tokens=tokens, scale=scale)


def packet_identities(run_object_cid, pid, inc, jobs, bases):
    identity = dict(v=1, run_object_cid=run_object_cid, participant_id=pid, incarnation=inc, jobs=jobs)
    return {name: ids.sha256(cbor.encode(dict(identity, name=name, base=ids.cid(S.FAA_RECORD_V2.encode(record))))).hex()
            for name, (record, _) in bases.items()}


def encode(bases, frames, *, node, identities, step, tokens, scale, boundary):
    """Sum in original batch order before each kernel's single wire rounding."""
    from mesh.runtime import indexer_faa, router_faa
    from mesh.runtime.fleet_formats.torch_tensors import tensor_from_bytes
    totals = {g: {} for g in GROUPS}
    counts, mass = {}, {}
    productive = False
    for frame in frames:
        productive = True
        boundary()
        for dest, group in ((counts, 'query_counts'), (mass, 'T')):
            for n, v in frame[group].items():
                dest[n] = dest.get(n, 0) + v
        for group, entries in frame['leaves'].items():
            for name, leaf in entries.items():
                boundary()
                value = tensor_from_bytes(leaf)
                if name in totals[group]:
                    totals[group][name].add_(value)
                else:
                    totals[group][name] = value
    require(productive, D.REFUSED_STATE)
    result = {}
    for name, kernel in (('indexer', indexer_faa), ('router', router_faa)):
        record, snapshot = bases[name]
        state = kernel.decode_state(snapshot.raw)
        require(state['version'] == record['version'] == snapshot.version, D.REFUSED_PREDECESSOR)
        args = dict(node_id=node, packet_id=identities[name])
        if name == 'indexer':
            packet = kernel.make_packet(state, **args, query_counts=counts, gradient_sums=totals['gradient_sums'])
            result[name] = kernel.encode_packet(packet)
        else:
            packet = kernel.make_packet(state, **args, T=mass, source_step=step, source_tokens=tokens,
                                        lr_scale=scale, **{g:totals[g] for g in ('G_lm','F','C','Q')})
            result[name] = kernel.encode_packet(packet, codec=state['config']['wire'])
        boundary()
    return result


def from_window(relay, bases, originals):
    """Caller holds the accepted basis and has checked the signed G sequence of every row."""
    producer = relay.producer
    journal = producer.operation.numerical
    boundary = producer.budget.check

    run = relay.fleet.run
    subject = (producer.client.context['participant_id'], producer.client.context['incarnation'])
    require(originals and producer.result['optimizer_committed'], D.REFUSED_STATE)
    jobs = []
    for original, signed, measured in reversed(originals):
        job = envelope.open_envelope(signed['job'])['_body']
        require(job['samples_cid'] == measured['faa_samples'] and original['faa_bases'] == job['faa_bases']
                and (job['participant_id'], job['incarnation']) == subject, D.REFUSED_DIGEST)
        jobs.append((job, ids.cid(signed['job']), measured))
    job = jobs[-1][0]
    require(ids.cid(producer.manifest) == job['manifest_cid'], D.REFUSED_DIGEST)
    manifest = unpack(producer.manifest)

    def frames():
        for entry, _, measured in jobs:
            boundary()
            if measured['actual_tokens']:
                yield read(journal.archive, entry['samples_cid'], batch_id=measured['batch']['batch_id'],
                           actual_tokens=measured['actual_tokens'], leaves=True, boundary=boundary)
            else:
                require(entry['samples_cid'] == b'', D.REFUSED_DIGEST)

    names = packet_identities(job['run_object_cid'], *subject, [cid for _, cid, _ in jobs], bases)
    coordinates = update_coordinates(manifest, job, producer.result, run)
    return encode(bases, frames(), identities=names, boundary=boundary, **coordinates)
