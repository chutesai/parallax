"""Derive the original canonical N seed from a selected cold native checkpoint.

Only initial model weights and committed router prices cross this boundary.
The independent FAA optimizers start at version zero under their signed
configurations. A trained native optimizer cannot be converted into FAA state.
"""
from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def _cold(counters, names):
    require(type(counters) is dict and all(type(counters.get(name)) is int and counters[name] == 0
            for name in names), D.REFUSED_PREDECESSOR, 'FAA initialization requires a cold native export')


def _reader(run, source, read, payloads):
    from mesh.runtime.fleet_native_recipe import check
    desc = source['descriptor']
    def value(cid):
        return unpack(read(cid))

    from mesh.control import open_admission as _OA
    allow_v1_template = _OA.is_enabled(run) and bool((run.get('open_admission') or {}).get('allow_zero_learners', False))
    if desc['kind'] == 'spark-main-v2' or (allow_v1_template and desc['kind'] == 'spark-main-v1'):
        from mesh.runtime.fleet_formats.torch_checkpoint import REF, _decode
        from mesh.runtime.fleet_native_initial import NativeCheckpointChunks
        recipe = value(desc['recipe'])
        check(recipe, run['model']['recipe_cid'], 'spark-gb10-128', value)
        raw = read(desc['checkpoint'])
        checkpoint = unpack(raw)
        _cold(checkpoint, ('steps', 'tokens'))
        context = checkpoint['context']
        require(source['capacity_class'] == 'spark-gb10-128'
                and checkpoint['format'] == 'spark-local-chunks-v1'
                and S.binding_of(context) == S.binding_of(run)
                and context['recipe_digest'] == run['model']['recipe_cid'][len(ids.CID_PREFIX):]
                and context['execution_profile'] == 'cuda', D.REFUSED_BINDING)
        bundle = NativeCheckpointChunks(read)
        def tensor(name, shape, price=False, *, dtype='float32', axes=None):
            key = name.replace('.router.gate.weight', '.router.qb_beta') if price else name
            row = checkpoint['state']['model'].get(key)
            require(type(row) is dict and set(row) == {REF}
                    and row[REF][:2] == (dtype, shape), D.REFUSED_BINDING)
            return _decode(row, bundle)
        return tensor

    from mesh.runtime.fleet_formats.torch_tensors import tensor_from_bytes
    from mesh.runtime.fleet_native_export import NativeTensorReader
    from mesh.runtime.fleet_formats.tensors import TensorSpec
    require(desc['kind'] == 'mlx-main-v2' and source['capacity_class'] == 'm5max-128', D.REFUSED_POLICY)
    exported = value(desc['export'])
    row = exported['descriptor']
    require(exported['digest'] == ids.sha256(pack(row)) and row['shape'] == run['model']['shape_id'],
            D.REFUSED_DIGEST)
    _cold(row['counters'], ('steps', 'productive_tokens', 'input_tokens'))
    check(row['recipe'], run['model']['recipe_cid'], 'm5max-128', value)
    tensors = value(desc['tensors'])
    reader = NativeTensorReader(SimpleNamespace(value=dict(payloads=payloads), read_value=value))
    def tensor(name, shape, price=False, *, dtype='float32', axes=None):
        key = name.replace('.router.gate.weight', '.router_beta') if price else name
        require(key in tensors, D.REFUSED_BINDING)
        spec = TensorSpec(key, dtype, shape, axes if axes is not None else (('expert',) if price else ('output', 'input')))
        return tensor_from_bytes(reader.tensor(tensors[key], expected=spec))
    return tensor


def cold_reader(run, source, fetch, *, boundary):
    """Read named, typed model tensors only from the original cold class export."""
    from mesh.runtime.fleet_native_initial import payload_bytes
    from mesh.runtime.fleet_native_payloads import table
    from mesh.runtime.fleet_native_artifacts import validate_export
    validate_export(source, run=run, participant_id=source['participant_id'],
                    incarnation=source['incarnation'], capacity_class=source['capacity_class'])
    def checked(cid):
        boundary()
        return fetch(cid)
    payloads = table(source, checked)
    def read(cid):
        require(cid in payloads, D.REFUSED_RECEIPT)
        return payload_bytes(payloads, cid, checked)
    return _reader(run, source, read, payloads)


def initial_bytes(run, source, fetch, *, name, config, boundary):
    """Build a seed before sealing, or reproduce it from its authenticated export."""
    tensor = cold_reader(run, source, fetch, boundary=boundary)
    return encode_initial(run, name=name, config=config, tensor=tensor, boundary=boundary)


def encode_initial(run, *, name, config, tensor, boundary):
    """Encode the same physical anchors, from a native checkpoint or a locked resident."""
    from mesh.control.native_faa_seed import NAMES
    from mesh.participant.backends.mlx_native import frozen
    from mesh.runtime import indexer_faa, router_faa
    shape_id = run['model']['shape_id']
    valid_shape = (
        shape_id in S.OPTIMIZED_PRODUCTION_SHAPES
        if S.optimized_recipe_enabled(run)
        else shape_id == frozen.SHAPE
    )
    require(name in NAMES and run['execution_profile'] == 'production'
            and valid_shape, D.REFUSED_POLICY)
    kernel, config_type = ((indexer_faa, indexer_faa.FAAConfig) if name == 'indexer'
                           else (router_faa, router_faa.RouterFAAConfig))
    require(type(config) is bytes and len(config) <= 4096, D.REFUSED_POLICY)
    settings = unpack(config)
    require(type(settings) is dict and set(settings) == set(config_type.__dataclass_fields__), D.REFUSED_POLICY)
    try:
        options = config_type(**settings).validate()
    except (ValueError, TypeError, OverflowError) as exc:
        from mesh.wire.status import DynError
        raise DynError(D.REFUSED_POLICY, 'invalid signed FAA kernel configuration') from exc
    require(pack(asdict(options)) == config, D.REFUSED_POLICY)
    if shape_id == frozen.SHAPE:
        pattern = frozen.PATTERN
        specs = frozen.parameter_specs()
    else:
        cfg = frozen.config_for(shape_id)
        pattern = cfg['hybrid_override_pattern']
        specs = frozen.parameter_specs(cfg)
    weights, biases, layout = {}, {}, {}
    for i, kind in enumerate(pattern):
        if name == 'indexer' and kind == '*':
            keys = [f'layers.{i}.index_{part}.weight' for part in ('q_down', 'q_up', 'k_down', 'k_up')]
        elif name == 'router' and kind == 'E':
            keys = [f'layers.{i}.router.gate.weight']
        else:
            continue
        for key in keys:
            boundary()
            shape = specs[key].shape
            weights[key] = tensor(key, shape)
            if name == 'router':
                # Native selection subtracts the quantile price from the logit.
                # The canonical selection buffer adds its bias to the same logit.
                biases[key] = -tensor(key, (shape[0],), price=True)
                layout[key] = list(shape)
                layout[key.removesuffix('gate.weight')+'expert_bias'] = [shape[0]]
    expected_count = 4 * pattern.count('*') if name == 'indexer' else pattern.count('E')
    require(len(weights) == expected_count, D.REFUSED_BINDING)
    kwargs = {}
    if name == 'router':
        shapes = json.dumps(sorted(layout.items()), sort_keys=True, separators=(',', ':')).encode()
        kwargs = dict(expert_bias=biases, layout_sha=hashlib.sha256(shapes).hexdigest())
    state = kernel.initialize_state(weights, run_id=run['run_id'], generation=run['lineage_id'],
                                    config=options, **kwargs)
    raw = kernel.encode_state(state)
    boundary()
    return raw


def stage(run, export_raw, fetch, put, *, boundary):
    """Publish both complete logical seeds as the existing bounded native N pages."""
    from mesh.control.native_faa_seed import NAMES, validate
    from mesh.runtime.native_faa_pages import stage as stage_state
    policy = validate(run)
    require(ids.cid(export_raw) == policy['export_cid'], D.REFUSED_DIGEST)
    source = unpack(export_raw)
    entries = {}
    for name in NAMES:
        raw = initial_bytes(run, source, fetch, name=name, config=policy['configs'][name], boundary=boundary)
        require(ids.cid(raw) == policy['states'][name], D.REFUSED_DIGEST)
        entry = stage_state(raw, run=run, name=name, version=0, put=put, boundary=boundary)
        require(entry['cid'] == policy['indexes'][name], D.REFUSED_DIGEST)
        entries[name] = entry
    return entries
