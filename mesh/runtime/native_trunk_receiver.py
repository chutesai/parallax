"""Original step-zero CSRDA receiver from the signed native dense optimizer.

This is the independent numerical initializer for a cold F parent. The
placement effect owns the empty initial F intake, its term and r=2 copies.
"""
from mesh.control import schema as S
from mesh.control.native_trunk_model import validate
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def restart(run, source, fetch, *, boundary):
    from mesh.runtime.fleet_native_initial import declared_payload
    from mesh.runtime.fleet_native_schedule import KINDS, NativeSchedule
    desc = source['descriptor']
    capacity = source['capacity_class']
    def value(key):
        boundary()
        require(ids.is_cid(desc.get(key)), D.REFUSED_BINDING)
        return V.unpack(declared_payload(source, desc[key], fetch))
    rates = value('rates')
    require(type(rates) is dict and rates, D.REFUSED_POLICY)
    controller = None
    if rates.get('kind') in KINDS:
        controller = NativeSchedule(rates, run=run, capacity_class=capacity)
    schedule = controller.state_dict() if controller is not None else None
    if capacity == 'spark-gb10-128':
        ckpt = value('checkpoint')
        rng = ckpt.get('rng')
        require(type(rng) is dict and set(rng) == {'cpu','cuda'} and all(type(t) is V.TensorBytes
                and t.dtype == 'uint8' and len(t.shape) == 1 and t.data for t in rng.values()), D.REFUSED_BINDING)
        require(('native_schedule' in ckpt['state']) == (controller is not None) and
                V.pack(ckpt['state'].get('native_schedule')) == V.pack(schedule), D.REFUSED_DIGEST)
        elapsed = ckpt.get('elapsed_ns')
        require(type(elapsed) is int and elapsed >= 0 and ckpt['steps'] == ckpt['tokens'] == 0,
                D.REFUSED_PREDECESSOR)
        counters = dict(steps=ckpt['steps'], tokens=ckpt['tokens'], elapsed_ns=elapsed)
    else:
        require(capacity == 'm5max-128', D.REFUSED_BINDING)
        exported = value('export')['descriptor']
        warm = exported.get('warm')
        require(type(warm) is dict and type(warm.get('restart_book')) is dict, D.REFUSED_BINDING)
        rng = warm['restart_book'].get('rng')
        require(type(rng) is bytes, D.REFUSED_BINDING)
        keys = V.unpack(rng)
        require(type(keys) is tuple and len(keys) == 1 and type(keys[0]) is V.TensorBytes
                and (keys[0].dtype, keys[0].shape) == ('int32', (2,)), D.REFUSED_BINDING)
        counters = exported['counters']
        require(set(counters) == {'steps','input_tokens','productive_tokens'}
                and all(type(x) is int and x == 0 for x in counters.values()), D.REFUSED_PREDECESSOR)
        if controller is not None:
            controller.bind_mlx_recipe(exported['recipe'])
    boundary()
    return dict(capacity_class=capacity, rng=rng, counters=counters, rates_cid=desc['rates'], schedule=schedule)


def initial_states(run, source_raw, layout_raw, fetch, *, boundary):
    from mesh.runtime.native_faa_seed import cold_reader
    from mesh.runtime.native_trunk_model import _registered
    from mesh.runtime.native_trunk_optimizer import archive_reader, identity
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and policy['export_cid'] == ids.cid(source_raw)
            and policy['layout_cid'] == ids.cid(layout_raw), D.REFUSED_BINDING)
    _registered(run, source_raw, fetch)
    source = V.unpack(source_raw)
    tensor = cold_reader(run, source, fetch, boundary=boundary)
    modes = dict(mlx_optimizer=policy['v'] == 4, spark_hybrid=policy['v'] == 5)
    capacity, optimizer = archive_reader(run, source_raw, fetch, layout=layout_raw, boundary=boundary, **modes)
    require(identity(capacity, layout_raw, optimizer, boundary=boundary, **modes) == policy['dense_optimizer_cid'],
            D.REFUSED_DIGEST)
    book = restart(run, source, fetch, boundary=boundary)
    yield from receiver_states(run, layout_raw, tensor, optimizer, book, boundary=boundary)


def receiver_states(run, layout_raw, tensor, optimizer, book, *, boundary):
    from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree, tensor_from_bytes
    from mesh.runtime.native_trunk_model import _layout, fragment_states
    policy = validate(run)
    layout = _layout(layout_raw)
    require(policy['v'] in (3, 4, 5) and ids.cid(layout_raw) == policy['layout_cid'], D.REFUSED_BINDING)
    geometry = BlockGeometry(tuple((i,0,i) for i in range(layout['fragments'])), 1, 2)
    empty = cbor.encode([])
    for views, model in fragment_states(run, layout_raw, tensor, boundary=boundary):
        frag = model.fragment_id
        masters, outer, groups, moments, steps, prices = {}, {}, {}, {}, {}, {}
        for view in views:
            boundary()
            name, key = view.name, view.key
            masters[key] = snapshot_tree(model.references[key])
            outer[key] = snapshot_tree(model.momentum[key])
            group, saved = optimizer(name)
            groups[key] = group
            # Torch distinguishes an unallocated state from an allocated empty
            # state. Preserve that distinction as well as each step's dtype.
            steps[key] = saved.get('step') if saved else None
            moments[key] = None if saved is None else {}
            for field, value in (saved or {}).items():
                if field == 'step':
                    continue
                # NorMuon's variance belongs to the whole row. Each compressed
                # unit's scales describe blocks of the unsliced physical matrix.
                # Every last-axis fragment needs the original shared values.
                shared = policy['v'] == 4 and (field == 'scales' or
                    (field == 'v' and group['algorithm'] == 'normuon'))
                if policy['v'] == 5 and group['algorithm'] == 'muon':
                    shared = field in ('muon_momentum_scales', 'normuon_second_moment')
                moments[key][field] = value if shared else snapshot_tree(view.select(tensor_from_bytes(value)))
            if name.endswith('.router.gate.weight'):
                from mesh.participant.backends.mlx_native import frozen
                prices[name] = snapshot_tree(tensor(name, (frozen.parameter_specs()[name].shape[0],), price=True))
        lineage = cbor.encode(dict(v=1, kind='native-trunk-initial', **S.binding_of(run), frag=frag, term=1,
            version=0, export_cid=policy['export_cid'], layout_cid=policy['layout_cid']))
        slot = dict(fp32_masters=masters, optimizer_moments=moments, optimizer_steps=steps,
            adapter_weights={}, adapter_optimizer={}, outer_momentum=outer,
            fold_cadence=dict(every=layout['every'], elapsed_boundary=0, sensitive=sorted(model.sensitive_keys)),
            restart_book=dict(book, groups=groups), router_balancing=prices, publication_lineage=lineage)
        state = A.create_block(geometry=geometry, block=frag, slots={(0,frag):slot}, router_balancing=prices,
            publication_lineage=lineage, consumed_vector=empty, bookkeeping_vector=empty, state_type=BlockInstallState)
        require(state.encoded_length() <= run['state_paging']['max_state_bytes'], D.REFUSED_LIMIT)
        boundary()
        yield frag, state, lineage


def verify(cut, receivers, source, layout, *, boundary):
    from mesh.runtime.fleet_formats.consumer import PreparedInstall
    from mesh.runtime.fleet_native_initial import prepare_observed_state
    from mesh.runtime.native_trunk_model import _layout
    require(type(receivers) is dict and set(receivers) == set(range(_layout(layout)['fragments'])),
            D.REFUSED_RECEIPT)
    empty = cbor.encode([])
    for frag, original, lineage in initial_states(cut._run, source, layout, cut.blob, boundary=boundary):
        received = receivers[frag]
        require(type(received) is PreparedInstall and received.geometry == original.geometry
                and received.block == frag, D.REFUSED_RECEIPT)
        actual = BlockInstallState(received.geometry, frag, received.components)
        checked = prepare_observed_state(actual, original, empty, lineage, ids.cid(empty))
        require(checked.raw == original.to_bytes() == received.raw and checked.rank_digests == received.rank_digests,
                D.REFUSED_DIGEST)
        boundary()


def stage(run, source, layout, *, fetch, put, readback, boundary):
    """Prepare a local copy on the destination sink. Placement separately elects homes."""
    from mesh.runtime.fleet_native_initial import prepare_observed_state
    from mesh.runtime.fleet_native_objects import checked
    from mesh.runtime.native_trunk_receiver_pages import stage as stage_pages

    def persist(raw):
        boundary()
        cid = put(raw)
        require(cid == ids.cid(raw) and checked(readback, cid) == raw, D.REFUSED_DIGEST)
        boundary()
        return cid

    empty = cbor.encode([])
    pages = []
    for frag, state, lineage in initial_states(run, source, layout, fetch, boundary=boundary):
        prepared = prepare_observed_state(state, state, empty, lineage, ids.cid(empty))
        pages.append(stage_pages(run, frag, prepared, fetch=readback, put=persist, boundary=boundary))
    raw = cbor.encode(dict(v=1, kind='native-initial-trunk-copies', **S.binding_of(run),
        run_object_cid=ids.cid(S.RUN_OBJECTS.encode(run)), index_cid=validate(run)['index_cid'], fragments=pages))
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    persist(raw)
    return raw
