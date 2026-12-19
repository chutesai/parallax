"""Exact named optimizer state in the selected native trunk and its restored receiver.

A missing Torch slot is part of the checkpoint identity. MLX stores its
allocated zero moments and integer steps. Neither representation is converted
to the other class's format.
"""
from types import SimpleNamespace
import hashlib
import math
import struct

from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def _leaf(tensor, shape, dtypes, boundary):
    require(type(tensor) is V.TensorBytes and tensor.shape == shape and tensor.dtype in dtypes, D.REFUSED_BINDING)
    digest = hashlib.sha256()
    data = memoryview(tensor.data)
    for offset in range(0, len(data), 512 << 10):
        boundary()
        digest.update(data[offset:offset+(512 << 10)])
    return dict(dtype=tensor.dtype, shape=list(shape), digest=digest.digest())


def _mlx_parameters(name, spec, group, state, boundary):
    from mesh.participant.backends.mlx_native.optimizer import validate_group

    validate_group(name, spec, group)
    algorithm, precision = group['algorithm'], group['moment_dtype']
    require(algorithm in ('adamw', 'scaled_muon', 'normuon') and type(state) is dict, D.REFUSED_POLICY)
    fields = {'step', 'm'}
    if algorithm != 'scaled_muon':
        fields.add('v')
    if precision == 'int8':
        fields.add('scales')
    require(set(state) == fields, D.REFUSED_BINDING)
    step = state['step']
    result = dict(step=_leaf(step, (), ('int32','int64'), boundary),
                  m=_leaf(state['m'], spec.shape, ('int8' if precision == 'int8' else 'float32',), boundary))
    require(int.from_bytes(step.data, 'little', signed=True) >= 0, D.REFUSED_STATE)
    if 'v' in fields:
        shape = (spec.shape[0], 1) if algorithm == 'normuon' else spec.shape
        result['v'] = _leaf(state['v'], shape, ('float32',), boundary)
    if 'scales' in fields:
        scales = state['scales']
        units = group['units']
        block = group['block_size']
        require(type(scales) is tuple and len(scales) == len(units), D.REFUSED_BINDING)
        result['scales'] = [_leaf(scale, (((end-start)*spec.shape[1]+block-1)//block,), ('float32',), boundary)
                            for scale, (start, end) in zip(scales, units, strict=True)]
    return result


def identity(capacity, layout, read, *, boundary, mlx_optimizer=False, spark_hybrid=False):
    """Commit the original per-parameter group, state presence and each physical tensor."""
    from mesh.participant.backends.mlx_native import frozen
    from mesh.runtime.native_trunk_model import _layout
    specs = frozen.parameter_specs()
    inventory = []
    spark = capacity == 'spark-gb10-128'
    require(spark or capacity == 'm5max-128', D.REFUSED_BINDING)
    require((not mlx_optimizer or capacity == 'm5max-128') and
            (not spark_hybrid or capacity == 'spark-gb10-128'), D.REFUSED_POLICY)
    for name in _layout(layout)['names']:
        boundary()
        require(name in specs and '.experts.' not in name, D.REFUSED_BINDING)
        shape = specs[name].shape
        group, state = read(name)
        require(type(group) is dict and type(state) in (dict,type(None)), D.REFUSED_BINDING)
        hashes = None
        if spark_hybrid and group['algorithm'] == 'muon':
            from mesh.runtime.native_spark_trunk_optimizer import muon_state
            hashes = muon_state(group, state, shape, boundary)
        elif mlx_optimizer:
            hashes = _mlx_parameters(name, specs[name], group, state, boundary)
        elif state is None or not state:
            require(spark, D.REFUSED_BINDING)
            hashes = {} if state is not None else None
        else:
            fields = {'exp_avg','exp_avg_sq'} if spark else {'m','v'}
            if spark and (group['options'] if spark_hybrid else group).get('amsgrad') is True:
                fields.add('max_exp_avg_sq')
            require(set(state) == fields | {'step'}, D.REFUSED_BINDING)
            hashes = {key:_leaf(state[key], shape, ('float32',), boundary) for key in sorted(fields)}
            step = state['step']
            hashes['step'] = _leaf(step, (), ('float32','float64') if spark else ('int32','int64'), boundary)
            count, = struct.unpack({'float32':'<f','float64':'<d','int32':'<i','int64':'<q'}[step.dtype], step.data)
            require(math.isfinite(count) and count >= 0 and count == int(count), D.REFUSED_STATE)
        row = dict(name=name, group_cid=ids.cid(V.pack(group)))
        if hashes is not None:
            row['state'] = hashes
        inventory.append(row)
    boundary()
    kind = 'native-trunk-mlx-optimizer-state' if mlx_optimizer else 'native-trunk-adamw-state'
    if spark_hybrid:
        kind = 'native-trunk-spark-hybrid-state'
    return ids.cid(cbor.encode(dict(v=1, kind=kind, capacity_class=capacity,
                                    layout_cid=ids.cid(layout), parameters=inventory)))


def archive_reader(run, raw, fetch, *, boundary, layout=None, mlx_optimizer=False, spark_hybrid=False):
    from mesh.runtime.fleet_native_initial import payload_bytes
    from mesh.runtime.fleet_native_payloads import table
    from mesh.runtime.fleet_native_recipe import check
    from mesh.runtime.native_faa_seed import _cold
    source = V.unpack(raw)
    desc, capacity = source['descriptor'], source['capacity_class']
    def current(cid):
        boundary()
        return fetch(cid)
    payloads = table(source, current)
    def data(cid):
        require(cid in payloads, D.REFUSED_RECEIPT)
        return payload_bytes(payloads, cid, current)
    def value(cid):
        return V.unpack(data(cid))

    require((not mlx_optimizer or capacity == 'm5max-128') and
            (not spark_hybrid or capacity == 'spark-gb10-128'), D.REFUSED_POLICY)
    if capacity == 'spark-gb10-128':
        from mesh.runtime.fleet_formats.torch_checkpoint import _decode
        from mesh.runtime.fleet_native_initial import NativeCheckpointChunks
        from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree
        require(desc['kind'] == 'spark-main-v2', D.REFUSED_BINDING)
        recipe = value(desc['recipe'])
        check(recipe,run['model']['recipe_cid'],capacity,value)
        manifest = data(desc['checkpoint'])
        ckpt = V.unpack(manifest)
        _cold(ckpt, ('steps','tokens'))
        state = ckpt['state'].get('trunk_optimizer')
        if spark_hybrid:
            from mesh.runtime.native_spark_trunk_optimizer import archived
            from mesh.runtime.native_trunk_model import _layout
            return capacity, archived(recipe['trunk'], state, _layout(layout), NativeCheckpointChunks(data))
        require(recipe.get('trunk',{}).get('kind') == 'torch-adamw-v1', D.REFUSED_POLICY)
        require(type(state) is dict and set(state) == {'state','param_groups'}
                and type(state['state']) is dict and type(state['param_groups']) is list, D.REFUSED_BINDING)
        groups = recipe['trunk']['groups']
        require(type(groups) in (list,tuple) and len(groups) == len(state['param_groups']), D.REFUSED_BINDING)
        bundle = NativeCheckpointChunks(data)
        positions = {}
        for declared, group in zip(groups, state['param_groups'], strict=True):
            names, indices = declared['params'], group['params']
            start = len(positions)
            require(type(names) in (list,tuple) and type(indices) is list and len(indices) == len(names)
                    and all(type(k) is int for k in indices) and indices == list(range(start,start+len(names)))
                    and all(type(n) is str and n and n not in positions for n in names)
                    and len(set(names)) == len(names), D.REFUSED_BINDING)
            options = {k:v for k,v in group.items() if k != 'params'}
            require(all(k in options and V.pack(options[k]) == V.pack(v)
                        for k,v in declared.items() if k != 'params'), D.REFUSED_POLICY)
            positions.update({n:(i,options) for n,i in zip(names, indices, strict=True)})
        require(all(type(i) is int and 0 <= i < len(positions) for i in state['state']), D.REFUSED_BINDING)
        def read(name):
            require(name in positions, D.REFUSED_BINDING)
            i, group = positions[name]
            return group, snapshot_tree(_decode(state['state'][i], bundle)) if i in state['state'] else None
    else:
        from mesh.runtime.fleet_native_export import NativeTensorReader
        require(capacity == 'm5max-128' and desc['kind'] == 'mlx-main-v2', D.REFUSED_BINDING)
        saved = value(desc['export'])
        row = saved['descriptor']
        require(saved['digest'] == ids.sha256(V.pack(row)), D.REFUSED_DIGEST)
        _cold(row['counters'], ('steps','input_tokens','productive_tokens'))
        recipe = row['recipe']
        check(recipe, run['model']['recipe_cid'], capacity, value)
        states = value(desc['optimizer'])
        reader = NativeTensorReader(SimpleNamespace(value=dict(payloads=payloads), read_value=value))
        def read(name):
            group = recipe['groups'].get(name)
            require(name in states and type(group) is dict and (mlx_optimizer or
                    (group.get('algorithm') == 'adamw' and group.get('moment_dtype') == 'fp32')), D.REFUSED_POLICY)
            return group, reader.tree(states[name])
    return capacity, read


def archive(run, raw, layout, fetch, *, boundary, mlx_optimizer=False, spark_hybrid=False):
    capacity, read = archive_reader(run, raw, fetch, layout=layout, boundary=boundary, mlx_optimizer=mlx_optimizer, spark_hybrid=spark_hybrid)
    return identity(capacity, layout, read, boundary=boundary, mlx_optimizer=mlx_optimizer, spark_hybrid=spark_hybrid)


def resident_reader(backend, *, boundary, layout=None, mlx_optimizer=False, spark_hybrid=False):
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.participant.backends.mlx import MLXParticipant
    if spark_hybrid:
        from mesh.runtime.native_spark_trunk_optimizer import resident
        from mesh.runtime.native_trunk_model import _layout
        require(type(backend) is SparkAttachment and not mlx_optimizer, D.REFUSED_POLICY)
        return 'spark-gb10-128', resident(backend, _layout(layout))
    if type(backend) is SparkAttachment:
        require(not mlx_optimizer, D.REFUSED_POLICY)
        import torch
        from mesh.backends.spark_gb10.checkpoint import TorchOptimizerCheckpoint
        from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree
        bindings = backend.backend.bindings
        wrapped = bindings.state_objects.get('trunk_optimizer')
        require(type(wrapped) is TorchOptimizerCheckpoint and type(wrapped.optimizer) is torch.optim.AdamW,
                D.REFUSED_POLICY)
        optimizer = wrapped.optimizer
        groups = {}
        for group in optimizer.param_groups:
            options = {k:v for k,v in group.items() if k != 'params'}
            for param in group['params']:
                require(id(param) not in groups, D.REFUSED_BINDING)
                groups[id(param)] = options
        def read(name):
            param = bindings.model.get_parameter(name)
            require(id(param) in groups, D.REFUSED_BINDING)
            return groups[id(param)], snapshot_tree(optimizer.state[param]) if param in optimizer.state else None
        capacity = 'spark-gb10-128'
    else:
        from mesh.participant.backends.mlx_native.native import from_device
        require(type(backend) is MLXParticipant, D.REFUSED_BINDING)
        session = backend._session
        def capture(key, array):
            boundary()
            if type(array) is tuple:
                return tuple(capture(key+'/'+str(i), part) for i, part in enumerate(array))
            dtype = str(array.dtype).rsplit('.',1)[-1]
            shape = tuple(array.shape)
            return from_device(array, V.TensorSpec(key, dtype, shape, tuple('axis'+str(i) for i in range(len(shape)))))

        def read(name):
            group = session.recipe['groups'][name]
            require(mlx_optimizer or (group['algorithm'] == 'adamw' and group['moment_dtype'] == 'fp32'),
                    D.REFUSED_POLICY)
            saved = session.optimizer_state[name]
            require(type(saved) is dict and (mlx_optimizer or set(saved) == {'m','v','step'}), D.REFUSED_BINDING)
            return group, {key:capture(name+'/'+key, array) for key, array in saved.items()}
        capacity = 'm5max-128'
    return capacity, read


def resident(backend, layout, *, boundary):
    capacity, read = resident_reader(backend, boundary=boundary)
    return identity(capacity, layout, read, boundary=boundary)
