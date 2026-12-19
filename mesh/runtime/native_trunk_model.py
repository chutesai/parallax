"""Reproduce the original tracker step-zero F model from a named native export.

The fragment model has its own identity. Full F receiver state, placement,
physical receipts and the opening decision belong to their original producers.
"""
import json
from pathlib import Path

from mesh.control import schema as S
from mesh.control.native_trunk_model import MODE, RECEIVER_MODE, OPTIMIZER_MODE, MLX_OPTIMIZER_MODE, SPARK_OPTIMIZER_MODE, MODES, RECEIVER_PAGES, validate
from mesh.runtime.fleet_native_objects import build, checked, read_member
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


PAGE_BYTES = 512 << 10
MAX_FRAGMENTS = S.CONTROL_BYTES // len(ids.cid(b''))


def tracker_layout(export_dir, *, boundary):
    from mesh.tracker.genesis_export import MOMENTUM_NAME, REFS_NAME, load_stamped_tensor, load_step0_manifest
    from mesh.tracker.pack_export import tensors_digest
    import torch
    boundary()
    manifest = load_step0_manifest(export_dir)
    require('csrda' in manifest['lanes'], D.REFUSED_POLICY)
    info = manifest['csrda']
    refs = load_stamped_tensor(manifest, Path(export_dir)/REFS_NAME, expected=REFS_NAME)
    require(type(refs) is dict and refs and all(type(k) is str and k and isinstance(t, torch.Tensor)
            and t.device.type == 'cpu' for k,t in refs.items()), D.REFUSED_BINDING)
    momentum = load_stamped_tensor(manifest, Path(export_dir)/MOMENTUM_NAME, expected=MOMENTUM_NAME)
    require(type(momentum) is dict and set(momentum) == set(refs), D.REFUSED_BINDING)
    for name, tensor in momentum.items():
        boundary()
        require(isinstance(tensor, torch.Tensor) and tensor.device.type == 'cpu'
                and tensor.dtype == torch.float32 and tensor.shape == refs[name].shape
                and tensor.contiguous().view(torch.int32).count_nonzero().item() == 0, D.REFUSED_DIGEST,
                'original trunk momentum must reproduce the physical step-zero bits')
    census = {}
    for tensor in refs.values():
        dtype = str(tensor.dtype)
        census[dtype] = census.get(dtype, 0)+1
    require(info['keys'] == len(refs) and info['ref_dtypes'] == census and info['start_step'] == 0
            and info['momentum_zero'] is True and info['refs_digest'] == tensors_digest(refs)
            and info['anchor_boundaries'] == {str(i):0 for i in range(info['fragments'])}, D.REFUSED_DIGEST)
    raw = cbor.encode(dict(v=1, manifest_cid=ids.cid(json.dumps(manifest, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()), fragments=info['fragments'], every=info['every'],
        sensitive=info['sensitive_names'], refs_digest=bytes.fromhex(info['refs_digest']), names=sorted(refs)))
    boundary()
    return raw


def _layout(raw):
    require(type(raw) is bytes and len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    hybrid = type(value) is dict and value.get('v') == 2
    require(type(value) is dict and set(value) == ({'muon_units'} if hybrid else set()) | {'v','manifest_cid','fragments','every','sensitive',
            'refs_digest','names'} and type(value['v']) is int and value['v'] in (1, 2)
            and ids.is_cid(value['manifest_cid']) and type(value['refs_digest']) is bytes
            and len(value['refs_digest']) == 32 and type(value['fragments']) is int
            and 0 < value['fragments'] <= MAX_FRAGMENTS and type(value['every']) is int and value['every'] > 0,
            D.REFUSED_POLICY)
    for field in ('names','sensitive'):
        names = value[field]
        require(type(names) is list and all(type(k) is str and k for k in names)
                and names == sorted(set(names)), D.REFUSED_BINDING)
    require(value['names'] and set(value['sensitive']) <= set(value['names']), D.REFUSED_BINDING)
    if hybrid:
        mapping = value['muon_units']
        require(type(mapping) is dict, D.REFUSED_BINDING)
        for name, spans in mapping.items():
            require(type(name) is str and name and type(spans) is list and spans, D.REFUSED_BINDING)
            start = 0
            for span in spans:
                require(type(span) is list and len(span) == 2 and all(type(x) is int for x in span)
                        and span[0] == start < span[1], D.REFUSED_BINDING)
                start = span[1]
    return value


def _fragment_bytes(run, export_raw, layout_raw, fetch, *, boundary):
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.native_faa_seed import cold_reader
    read = cold_reader(run, unpack(export_raw), fetch, boundary=boundary)
    yield from _fragments(run, layout_raw, read, boundary=boundary)


def _fragments(run, layout_raw, read, *, boundary):
    from mesh.runtime.trunk_client import encode_state_blob
    for _, state in fragment_states(run, layout_raw, read, boundary=boundary):
        yield state.fragment_id, bytes.fromhex(state.digest()), encode_state_blob(state.fragment_id, state.tensors())


def fragment_states(run, layout_raw, read, *, boundary):
    """Use the same original CSRDA views for the model and its dense receiver."""
    from mesh.participant.backends.mlx_native import frozen
    from mesh.runtime.coupled_sparse_rda import assign_balanced_tensor_views
    from mesh.runtime.trunk_client import FragmentState
    from mesh.tracker.pack_export import tensors_digest
    import torch
    layout = _layout(layout_raw)
    if 'native_trunk_model' in run:
        require(layout['v'] == (2 if validate(run)['v'] == 5 else 1), D.REFUSED_POLICY)
    require(run['execution_profile'] == 'production' and run['model']['shape_id'] == frozen.SHAPE,
            D.REFUSED_POLICY)
    boundary()
    specs = frozen.parameter_specs()
    refs = {}
    for name in layout['names']:
        boundary()
        require(name in specs and '.experts.' not in name, D.REFUSED_BINDING)
        spec = specs[name]
        refs[name] = read(name, spec.shape, dtype=spec.dtype, axes=spec.axes)
    require(bytes.fromhex(tensors_digest(refs)) == layout['refs_digest'], D.REFUSED_DIGEST,
            'cold native model differs from the original stamped trunk reference inventory')
    views = assign_balanced_tensor_views({k:tuple(t.shape) for k,t in refs.items()}, layout['fragments'],
                                         split_last_dim_names=tuple(layout['sensitive']))
    # The original step-zero collector verifies that EVERY physical momentum
    # is zero. Expanded read-only views avoid a second full host replica.
    zero = torch.zeros((), dtype=torch.float32)
    momentum = {k:zero.expand_as(t) for k,t in refs.items()}
    for frag, fragment_views in enumerate(views):
        require(fragment_views, D.REFUSED_BINDING)
        boundary()
        state = FragmentState.from_views(frag, fragment_views, references=refs,
            momentum=momentum, sensitive_names=layout['sensitive'])
        yield fragment_views, state


def reproduce(run, export_raw, layout_raw, fetch, put, *, boundary):
    """Emit the original absolute model wire format behind bounded pages."""
    fragments = _fragment_bytes(run, export_raw, layout_raw, fetch, boundary=boundary)
    return _encode_model(run, ids.cid(export_raw), layout_raw, fragments, put, boundary=boundary)


def _encode_model(run, export_cid, layout_raw, models, put, *, boundary):
    inventory = {}
    def store(raw):
        boundary()
        require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        cid = put(raw)
        require(cid == ids.cid(raw), D.REFUSED_DIGEST)
        inventory[cid] = len(raw)
        return cid
    layout_cid = store(layout_raw)
    fragments = []
    for frag, digest, raw in models:
        model = cbor.encode(dict(v=1, kind='native-trunk-model', **S.binding_of(run), frag=frag,
            export_cid=export_cid, layout_cid=layout_cid, model_cid=ids.cid(raw),
            fragment_digest=digest, byte_length=len(raw),
            pages=[store(raw[i:i+PAGE_BYTES]) for i in range(0,len(raw),PAGE_BYTES)]))
        fragments.append(store(model))
    objects = build(inventory, put)
    index = cbor.encode(dict(v=1, kind='native-trunk-model-index', **S.binding_of(run),
        export_cid=export_cid, layout_cid=layout_cid, fragments=fragments, objects_cid=objects))
    require(len(index) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    root = put(index)
    require(root == ids.cid(index), D.REFUSED_DIGEST)
    boundary()
    return dict(v=1, mode=MODE, export_cid=export_cid, layout_cid=layout_cid, index_cid=root)


def prepare(run, export_dir, export_raw, fetch, put, *, boundary, receiver_pages=False, dense_optimizer=False,
            mlx_optimizer=False, spark_hybrid=None):
    """Author the optional RunObject field before the operator signs the run."""
    _registered(run, export_raw, fetch)
    layout = tracker_layout(export_dir, boundary=boundary)
    require(type(receiver_pages) is bool and type(dense_optimizer) is bool and type(mlx_optimizer) is bool
            and not (mlx_optimizer and dense_optimizer) and (receiver_pages or not (mlx_optimizer or dense_optimizer)),
            D.REFUSED_POLICY)
    if spark_hybrid is not None:
        from mesh.runtime.native_spark_trunk_optimizer import units
        require(receiver_pages and not dense_optimizer and not mlx_optimizer, D.REFUSED_POLICY)
        layout = cbor.encode(dict(_layout(layout), v=2, muon_units=units(spark_hybrid)))
    result = reproduce(run, export_raw, layout, fetch, put, boundary=boundary)
    if receiver_pages:
        result.update(v=2, mode=RECEIVER_MODE, receiver_pages=RECEIVER_PAGES)
    if spark_hybrid is not None:
        from mesh.runtime.native_trunk_optimizer import archive
        result.update(v=5, mode=SPARK_OPTIMIZER_MODE, dense_optimizer_cid=archive(
            run, export_raw, layout, fetch, spark_hybrid=True, boundary=boundary))
    if dense_optimizer or mlx_optimizer:
        from mesh.runtime.native_trunk_optimizer import archive
        result.update(v=4 if mlx_optimizer else 3, mode=MLX_OPTIMIZER_MODE if mlx_optimizer else OPTIMIZER_MODE,
            dense_optimizer_cid=archive(run, export_raw, layout, fetch, mlx_optimizer=mlx_optimizer, boundary=boundary))
    return result


def stage(run, export_raw, fetch, put, *, layout, boundary):
    policy = validate(run)
    require(ids.cid(export_raw) == policy['export_cid'] and ids.cid(layout) == policy['layout_cid'],
            D.REFUSED_DIGEST)
    require(_layout(layout)['v'] == (2 if policy['v'] == 5 else 1), D.REFUSED_POLICY)
    reproduced = reproduce(run, export_raw, layout, fetch, put, boundary=boundary)
    if policy['v'] in (2, 3, 4, 5):
        reproduced.update(v=2, mode=RECEIVER_MODE, receiver_pages=RECEIVER_PAGES)
    if policy['v'] in (3, 4, 5):
        from mesh.runtime.native_trunk_optimizer import archive
        reproduced.update(v=policy['v'], mode=MODES[policy['v']],
            dense_optimizer_cid=archive(run, export_raw, layout, fetch, mlx_optimizer=policy['v'] == 4, spark_hybrid=policy['v'] == 5, boundary=boundary))
    require(reproduced == policy, D.REFUSED_DIGEST)


def _index(run, fetch):
    policy = validate(run)
    raw = checked(fetch, policy['index_cid'])
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    index = cbor.decode(raw)
    require(type(index) is dict and set(index) == {'v','kind',*S.binding_of(run),'export_cid','layout_cid',
            'fragments','objects_cid'} and type(index['v']) is int and index['v'] == 1
            and index['kind'] == 'native-trunk-model-index' and S.binding_of(index) == S.binding_of(run)
            and all(index[k] == policy[k] for k in ('export_cid','layout_cid'))
            and ids.is_cid(index['objects_cid']) and type(index['fragments']) is list
            and 0 < len(index['fragments']) <= MAX_FRAGMENTS and all(ids.is_cid(v) for v in index['fragments'])
            and len(set(index['fragments'])) == len(index['fragments']), D.REFUSED_BINDING)
    return raw, index


def member(run, cid, fetch):
    raw, index = _index(run, fetch)
    return raw if cid == ids.cid(raw) else read_member(fetch, index['objects_cid'], cid)


def _registered(run, raw, fetch):
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_artifacts import validate_export
    from mesh.runtime.fleet_native_registry import inventory
    entries = inventory(checked(fetch, run['native_exports_cid']), run)['exports']
    matches = [e for e in entries if e['cid'] == ids.cid(raw)]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    entry, = matches
    validate_export(unpack(raw), run=run, participant_id=entry['participant_id'],
                    incarnation=entry['incarnation'], capacity_class=entry['capacity_class'])


def verify_opening(cut, parents, *, receivers=None):
    """Reproduce each original F model and compare physical pages on the existing accepted cut."""
    run = cut._run
    policy = validate(run)
    _, index = _index(run, cut.blob)
    layout = checked(cut.blob, policy['layout_cid'])
    origin = checked(cut.blob, policy['export_cid'])
    _registered(run, origin, cut.blob)
    n = _layout(layout)['fragments']
    require(len(index['fragments']) == n and set(parents) == set(range(n)), D.REFUSED_RECEIPT)
    def current():
        cut.budget.check()
        cut._check_current()
    if policy['v'] in (3, 4, 5):
        from mesh.runtime.native_trunk_receiver import verify
        verify(cut, receivers, origin, layout, boundary=current)
    for frag, digest, expected in _fragment_bytes(run, origin, layout, cut.blob, boundary=current):
        parent = parents[frag]
        S.TRUNK_PARENT_V2.validate(parent)
        cid = index['fragments'][frag]
        raw = checked(cut.blob, cid)
        require(S.binding_of(parent) == cut.binding and (parent['frag'], parent['term'], parent['version']) ==
                (frag, 1, 0) and (parent['model_cid'],parent['model_digest']) == (cid,ids.sha256(raw)),
                D.REFUSED_PREDECESSOR)
        model = cbor.decode(raw)
        pages = model.get('pages') if type(model) is dict else None
        require(type(pages) is list and len(pages) == (len(expected)+PAGE_BYTES-1)//PAGE_BYTES
                and model == dict(v=1, kind='native-trunk-model', **cut.binding, frag=frag,
                    export_cid=policy['export_cid'], layout_cid=policy['layout_cid'],
                    model_cid=ids.cid(expected), fragment_digest=digest, byte_length=len(expected),
                    pages=pages) and type(model['v']) is int and type(model['frag']) is int, D.REFUSED_DIGEST)
        view = memoryview(expected)
        for i, page in enumerate(pages):
            current()
            require(checked(cut.blob, page) == view[i*PAGE_BYTES:(i+1)*PAGE_BYTES], D.REFUSED_DIGEST)
    current()

def check_resident(run, source_cid, layout, read, *, boundary):
    """Recreate every signed model page and index from the selected cold resident."""
    policy = validate(run)
    require(policy['v'] in (2, 3, 4, 5) and source_cid == policy['export_cid'] and
            ids.cid(layout) == policy['layout_cid'], D.REFUSED_BINDING)
    models = _fragments(run, layout, read, boundary=boundary)
    fragments = []
    def measure(raw):
        cid = ids.cid(raw)
        if cid == policy['index_cid']:
            fragments.extend(cbor.decode(raw)['fragments'])
        return cid
    result = _encode_model(run, source_cid, layout, models, measure, boundary=boundary)
    require(result['index_cid'] == policy['index_cid'], D.REFUSED_DIGEST)
    boundary()
    return tuple(fragments)
