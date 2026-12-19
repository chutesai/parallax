"""Physical cold dense readback at the origin and on released numerical learners."""
from mesh.control import schema as S
from mesh.control.native_trunk_model import validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_artifacts import SLICE_BYTES
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def layout_slice(cut, source, body):
    policy = validate(cut._run)
    require(policy['v'] in (2, 3, 4, 5) and type(body) is dict and set(body) == {'v','source','cid','offset'}
            and type(body['v']) is int and body['v'] == 4
            and body['source'] == source == policy['export_cid'] and body['cid'] == policy['layout_cid'],
            D.REFUSED_BINDING)
    offset = body['offset']
    raw = checked(cut.blob, policy['layout_cid'])
    require(type(offset) is int and 0 <= offset < len(raw) and offset % SLICE_BYTES == 0,
            D.REFUSED_BINDING)
    return dict(source=source, cid=body['cid'], size=len(raw), offset=offset, raw=raw[offset:offset+SLICE_BYTES])


def verify_resident(bootstrap, backend):
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.runtime.fleet_native_faa_install import _resident
    from mesh.runtime.native_trunk_model import check_resident
    run = bootstrap.inputs.run_object
    policy = validate(run)
    require(policy['v'] in (2, 3, 4, 5) and bootstrap.source == policy['export_cid'] and bootstrap._active
            and (backend.bootstrap if type(backend) is SparkAttachment else
                 getattr(backend, '_bootstrap', None)) is bootstrap, D.REFUSED_BINDING)
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    bootstrap.check()
    raw = _read_layout(bootstrap, policy, budget)
    with _resident(backend, budget, phase='trunk_initial_readback') as (tensor, boundary):
        fragments = check_resident(run, bootstrap.source, raw, tensor, boundary=boundary)
        if policy['v'] in (3, 4, 5):
            fragments = resident_effects(bootstrap, backend, raw, fragments, tensor, boundary)
            boundary()
    bootstrap.check()
    budget.check()
    return fragments


def _read_layout(bootstrap, policy, budget, *, head=None):
    layout = bytearray()
    size = None
    while size is None or len(layout) < size:
        budget.check()
        req = dict(v=4, source=bootstrap.source, cid=policy['layout_cid'], offset=len(layout))
        if head is not None:
            req.update(v=6, source_head_cid=head)
        answer = bootstrap.request('NativeSourceRead', req)
        require(type(answer) is dict and set(answer) == {'source','cid','offset','size','raw'}
                and answer['source'] == policy['export_cid'] and all(answer[k] == req[k] for k in ('cid','offset'))
                and type(answer['offset']) is int and type(answer['size']) is int
                and 0 < answer['size'] <= S.BULK_BYTES and (size is None or size == answer['size'])
                and type(answer['raw']) is bytes and len(answer['raw']) == min(SLICE_BYTES,answer['size']-len(layout)),
                D.REFUSED_BINDING)
        size = answer['size']
        layout.extend(answer['raw'])
    return bytes(layout)


def verify_learner_replica(bootstrap, backend):
    """Measure the learner's dense replica against the released F parents on one cut."""
    from mesh.runtime.fleet_native_faa_install import _resident
    from mesh.participant.backends.spark import SparkAttachment

    run = bootstrap.inputs.run_object
    policy = validate(run)
    require(bootstrap._active and policy['v'] in (3, 4, 5) and
            (backend.bootstrap if type(backend) is SparkAttachment else getattr(backend, '_bootstrap', None)) is bootstrap,
            D.REFUSED_BINDING)
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    original = bootstrap.check()
    require(original['run_status'] == 'TRAINING', D.REFUSED_STATE)
    head = original['source_head_cid']
    layout = _read_layout(bootstrap, policy, budget, head=head)
    with _resident(backend, budget, phase='trunk_replica_readback') as (tensor, boundary):
        models = compare_learner_fragments(run, layout, tensor, source=bootstrap.source, head=head,
                                          request=bootstrap.request, boundary=boundary)
        from mesh.runtime.fleet_native_trunk_receiver import OPERATION
        report = bootstrap.request(OPERATION, dict(source=bootstrap.source, source_head_cid=head,
                                                   fragments=list(models)))
        require(report == dict(source_head_cid=head, index_cid=policy['index_cid']), D.REFUSED_RECEIPT)
        require(bootstrap.check()['source_head_cid'] == head, D.HEAD_BELOW_FLOOR)
        budget.check()
    return models


def compare_learner_fragments(run, layout, tensor, *, source, head, request, boundary):
    from mesh.runtime.native_trunk_model import check_resident

    models = check_resident(run, validate(run)['export_cid'], layout, tensor, boundary=boundary)
    for frag, model in enumerate(models):
        boundary()
        answer = request('NativeSourceRead', dict(v=6, source=source, source_head_cid=head, frag=frag))
        require(type(answer) is dict and type(answer.get('frag')) is int and
                answer == dict(source=source, source_head_cid=head, frag=frag, model_cid=model),
                D.REFUSED_DIGEST)
    return models


def resident_effects(bootstrap, backend, layout, fragments, tensor, boundary):
    from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_artifacts import validate_export, ROOT_BYTES
    from mesh.runtime.fleet_native_initial import prepare_observed_state
    from mesh.runtime.fleet_native_schedule import NativeSchedule
    from mesh.runtime.native_trunk_optimizer import identity, resident_reader
    from mesh.runtime.native_trunk_receiver import receiver_states
    from mesh.runtime.native_trunk_receiver_pages import encode
    from mesh.wire import cbor

    run = bootstrap.inputs.run_object
    policy = validate(run)
    modes = dict(mlx_optimizer=policy['v'] == 4, spark_hybrid=policy['v'] == 5)
    capacity, optimizer = resident_reader(backend, layout=layout, boundary=boundary, **modes)
    require(identity(capacity, layout, optimizer, boundary=boundary, **modes) == policy['dense_optimizer_cid'],
            D.REFUSED_DIGEST)
    answer = bootstrap.request('NativeSource', {})
    require(type(answer) is dict and set(answer) == {'raw', 'cid', 'source_head_cid'}
            and ids.is_cid(answer['source_head_cid']), D.REFUSED_BINDING)
    raw = answer['raw']
    require(type(raw) is bytes and len(raw) <= ROOT_BYTES and ids.cid(raw) == answer['cid'] == bootstrap.source,
            D.REFUSED_DIGEST)
    source = validate_export(unpack(raw), run=run, participant_id=bootstrap.inputs.participant_id,
        incarnation=bootstrap.inputs.incarnation, capacity_class=capacity)
    if type(backend) is SparkAttachment:
        import torch
        native = backend.backend
        rng = dict(cpu=snapshot_tree(torch.get_rng_state()),
                   cuda=snapshot_tree(torch.cuda.get_rng_state(native.bindings.device)))
        counters = dict(steps=native.health()['optimizer_steps'], tokens=native.progress().tokens,
                        elapsed_ns=native._elapsed_ns)
        schedule = native.bindings.state_objects.get('native_schedule')
    else:
        from mesh.participant.backends.mlx_native.rng import capture
        session = backend._session
        rng = capture(session._rng)
        counters = dict(session.counters)
        schedule = getattr(session, 'schedule', None)
    require(schedule is None or type(schedule) is NativeSchedule, D.REFUSED_POLICY)
    book = dict(capacity_class=capacity, rng=rng, counters=counters, rates_cid=source['descriptor']['rates'],
                schedule=None if schedule is None else schedule.state_dict())
    empty = cbor.encode([])
    measured = []
    for frag, state, lineage in receiver_states(run, layout, tensor, optimizer, book, boundary=boundary):
        value = prepare_observed_state(state, state, empty, lineage, ids.cid(empty))
        root = encode(run, frag, fragments[frag], value, put=ids.cid, boundary=boundary)
        measured.append(dict(run_object_cid=ids.cid(S.RUN_OBJECTS.encode(run)), export_cid=bootstrap.source,
            frag=frag, term=1, version=0, model_cid=fragments[frag], state_pages_cid=root,
            state_cid=ids.cid(value.raw), rank_digests=list(value.rank_digests)))
    boundary()
    require(len(measured) == len(fragments), D.REFUSED_DIGEST)
    return tuple(measured)
