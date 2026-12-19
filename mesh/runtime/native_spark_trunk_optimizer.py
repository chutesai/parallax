"""Named Spark hybrid partitions used by the signed cold F receiver."""
from mesh.runtime.fleet_formats import tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def units(optimizer):
    from mesh.optim.muon import HybridMuonAdamW
    require(type(optimizer) is HybridMuonAdamW and optimizer.adam_master is None and
            optimizer.adamw_backend in ('torch', 'none'), D.REFUSED_POLICY)
    return {spec.name: [[unit.row_start, unit.row_end] for unit in spec.units]
            for spec in optimizer.muon.plan.specs}


def _group(options, settings, spans):
    return dict(algorithm='muon', options=options, units=spans, **settings)


def _settings(muon):
    return {k: getattr(muon, k) for k in
            ('variant', 'momentum_dtype', 'state_block_size', 'normuon_beta2', 'normuon_eps')}


def resident(backend, layout):
    from mesh.backends.spark_gb10.checkpoint import TorchOptimizerCheckpoint
    from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree
    bindings = backend.backend.bindings
    wrapper = bindings.state_objects.get('trunk_optimizer')
    require(type(wrapper) is TorchOptimizerCheckpoint, D.REFUSED_BINDING)
    opt = wrapper.optimizer
    require(units(opt) == layout['muon_units'], D.REFUSED_POLICY)
    settings = _settings(opt.muon)
    def groups(rows):
        return {id(p): {k:v for k,v in group.items() if k != 'params'}
                for group in rows for p in group['params']}
    outer = groups(opt.param_groups)
    adam = groups(opt.adamw.param_groups) if opt.adamw is not None else {}
    def read(name):
        p = bindings.model.get_parameter(name)
        if name in layout['muon_units']:
            require(id(p) in opt.muon_parameter_ids and id(p) in outer, D.REFUSED_BINDING)
            group = _group(outer[id(p)], settings, layout['muon_units'][name])
            states = opt.muon.state
        else:
            require(id(p) in adam and id(p) not in opt.muon_parameter_ids, D.REFUSED_BINDING)
            group = dict(algorithm='adamw', options=adam[id(p)])
            states = opt.adamw.state
        return group, snapshot_tree(states[p]) if p in states else None
    return read


def archived(recipe, saved, layout, bundle):
    from mesh.runtime.fleet_formats.torch_checkpoint import _decode
    from mesh.runtime.fleet_formats.torch_tensors import snapshot_tree
    require(type(saved) is dict and set(saved) == {'mesh_optimizer_format','adamw_backend','adamw','muon'} and
            saved['mesh_optimizer_format'] == 'hybrid_muon_adamw_v1' and
            recipe['kind'] == 'hybrid-muon-adamw-v1' and recipe['options']['adamw_backend'] == 'torch',
            D.REFUSED_POLICY)
    muon, adam = saved['muon'], saved['adamw']
    spans = layout['muon_units']
    opts = recipe['options']
    settings = dict(variant=opts['muon_variant'], momentum_dtype=opts['muon_momentum_dtype'],
                    state_block_size=opts['muon_state_block_size'], normuon_beta2=opts['muon_beta2'],
                    normuon_eps=opts['muon_eps'])
    require(type(muon) is dict and set(muon) == {'version','states',*settings} and
            type(muon['version']) is int and muon['version'] == 2 and
            all(V.pack(muon[k]) == V.pack(v) for k,v in settings.items()) and
            type(muon['states']) is dict and muon['states'].keys() <= spans.keys(), D.REFUSED_POLICY)
    require((adam is None and saved['adamw_backend'] == 'none') or
            (type(adam) is dict and set(adam) == {'state','param_groups'} and saved['adamw_backend'] == 'torch'
             and type(adam['state']) is dict and type(adam['param_groups']) is list), D.REFUSED_BINDING)
    groups, states = {}, {}
    inner_index = offset = 0
    for index, declared in enumerate(recipe['groups']):
        names = declared['params']
        require(type(names) in (list,tuple) and all(type(n) is str and n not in groups for n in names)
                and len(set(names)) == len(names), D.REFUSED_BINDING)
        outer = dict(lr=opts['lr'], weight_decay=0.0, betas=opts['adamw_betas'], eps=opts['adamw_eps'])
        outer.update({k:v for k,v in declared.items() if k != 'params'})
        for n in names:
            if n in spans:
                groups[n] = _group(outer, settings, spans[n])
                if n in muon['states']:
                    states[n] = muon['states'][n]
        remaining = [n for n in names if n not in spans]
        if remaining:
            require(adam is not None and inner_index < len(adam['param_groups']), D.REFUSED_BINDING)
            group = adam['param_groups'][inner_index]
            options = {k:v for k,v in group.items() if k != 'params'}
            indices = group['params']
            require(type(indices) is list and all(type(i) is int for i in indices) and
                    indices == list(range(offset, offset+len(remaining))) and
                    type(options.get('_mesh_parent_group_index')) is int and options['_mesh_parent_group_index'] == index
                    and all(k in options and V.pack(v) == V.pack(options[k]) for k,v in outer.items()), D.REFUSED_POLICY)
            for i,n in zip(indices, remaining, strict=True):
                groups[n] = dict(algorithm='adamw', options=options)
                if i in adam['state']:
                    states[n] = adam['state'][i]
            inner_index += 1
            offset += len(remaining)
    require(spans.keys() <= groups.keys() and (adam is None or
            (inner_index == len(adam['param_groups']) and all(type(i) is int and 0 <= i < offset
             for i in adam['state']))), D.REFUSED_BINDING)
    def read(name):
        require(name in groups, D.REFUSED_BINDING)
        return groups[name], snapshot_tree(_decode(states[name], bundle)) if name in states else None
    return read


def muon_state(group, state, shape, boundary):
    from mesh.runtime.native_trunk_optimizer import _leaf
    spans, block = group['units'], group['state_block_size']
    require(len(shape) == 2 and type(block) is int and block > 0 and spans and
            spans[-1][1] == shape[0] and group['momentum_dtype'] in ('int8','fp32') and
            group['variant'] in ('scaled_muon','normuon'), D.REFUSED_POLICY)
    if not state:
        return None if state is None else {}
    specs = dict(step=((), 'int64'))
    if group['momentum_dtype'] == 'int8':
        largest = max(end-start for start,end in spans) * shape[1]
        specs.update(muon_momentum_q=(shape, 'int8'),
                     muon_momentum_scales=((len(spans),(largest+block-1)//block), 'float32'))
    else:
        specs['muon_momentum'] = (shape,'float32')
    if group['variant'] == 'normuon':
        specs['normuon_second_moment'] = ((shape[0],1),'float32')
    require(state.keys() == specs.keys(), D.REFUSED_BINDING)
    result = {k:_leaf(state[k], size, (dtype,), boundary) for k,(size,dtype) in specs.items()}
    require(int.from_bytes(state['step'].data,'little',signed=True) >= 0, D.REFUSED_STATE)
    return result
