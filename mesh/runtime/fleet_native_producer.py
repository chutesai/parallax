"""Publish existing main Spark/MLX exports; never create canonical initial state.

The resulting registry is an authoring input. Its CID must be committed before
root/delegated signing, then included unchanged in the relay run directory.
Preparing bytes does not install them or qualify the hardware that made them.
"""
from dataclasses import asdict

from mesh.control import schema as S
from mesh.runtime.fleet_native_publish import NativeExportWriter
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


# The one join transport feature that applies to the Mac export: an expert row's int8 codes are not
# stored, they are its pair stream decoded (mesh/runtime/fleet_formats/ternary_chunk.py).
MLX_CODES_FEATURE = 'bank-copy-derived'
MLX_CODES_RULE = 'expert-codes-from-pair8-v1'


def spark(writer, *, bindings, checkpoint, authority, run, recipe, documents, rates, bookkeeping,
          common_recipe=None, owner_state=None, join_transport=()):
    from mesh.backends.spark_gb10 import LearnerBindings, CheckpointAuthority
    from mesh.backends.spark_gb10.checkpoint import CheckpointBundle, LogicalBankCheckpoint, REF
    from mesh.backends.spark_gb10.tensors import snapshot_tree
    from mesh.runtime.fleet_formats.tensors import unpack
    require(type(writer) is NativeExportWriter and type(bindings) is LearnerBindings and
        type(checkpoint) is CheckpointBundle and type(authority) is CheckpointAuthority and
        checkpoint.digest == authority.digest,D.REFUSED_BINDING)
    bindings.require_valid()
    from mesh.runtime.fleet_native_schedule import KINDS as SCHEDULE_KINDS, NativeSchedule
    if type(rates) is dict and rates.get('kind') in SCHEDULE_KINDS:
        scheduled = bindings.state_objects.get('native_schedule')
        require(type(scheduled) is NativeSchedule and scheduled.descriptor() == rates,
                D.REFUSED_DIGEST, 'export must capture its actual live scheduler checkpoint object')
    if run['execution_profile'] == 'production':
        from mesh.runtime.fleet_native_owner import NativeOwnerLedger
        require(type(bindings.state_objects.get('owner_ledger')) is NativeOwnerLedger,
                D.RETRY_UNAVAILABLE,'production export requires the actual complete owner ledger')
    from mesh.runtime.fleet_native_recipe import check
    check(recipe,run['model']['recipe_cid'],'spark-gb10-128',lambda cid:common_recipe)
    if common_recipe is not None:writer.value(common_recipe)
    from mesh.backends.spark_gb10.recipes import context_record
    require(context_record(unpack(checkpoint.manifest)['context']) == asdict(authority.context) and
        ids.CID_PREFIX+authority.context.recipe_digest == run['model']['recipe_cid'],D.REFUSED_POLICY)
    coordinator = bindings.numerics.bridge.coordinator
    if recipe.get('v') == 2:
        from mesh.runtime.fleet_native_spark_policy import validate
        validate(recipe['owner_fold'],recipe['relora'],execution_recipe_id=authority.context.execution_recipe_id,
            membership_epoch=bindings.numerics.bridge.membership_epoch)
    if run.get('native_owner_layout') == S.NATIVE_OWNER_LAYOUT_V2:
        require(coordinator.world_size >= 1 and coordinator.local_group_size == 1 and
            len(coordinator.runtimes) == run['geometry']['layers'],D.REFUSED_POLICY)
    else:
        require(coordinator.world_size == 128 and coordinator.local_group_size == 1 and
            len(coordinator.runtimes) == 22,D.REFUSED_POLICY)
    require(recipe['relora'] == asdict(coordinator.runtimes[0].config),D.REFUSED_POLICY)
    def chunks(value):
        if type(value) is dict:
            if set(value) == {REF}:
                for digest in value[REF][2]:
                    cid = writer.add(checkpoint.get(digest))
                    require(cid == ids.CID_PREFIX+bytes.fromhex(digest),D.REFUSED_DIGEST)
            else:
                for child in value.values():chunks(child)
        elif type(value) in (list,tuple,set):
            for child in value:chunks(child)
    transport = None
    if join_transport:
        # Sealed model.join_transport: derived tensors are not stored, bank chunks are stored encoded.
        from mesh.backends.spark_gb10 import checkpoint as _ckpt, export_transport as _transport
        import json as _json
        transport, _counts = _transport.publish(unpack(checkpoint.manifest)['state'], tuple(join_transport),
            get_chunk=checkpoint.get, add_payload=lambda raw: writer.add(raw)[len(ids.CID_PREFIX):].hex(),
            tree=_ckpt._tree, decode=_ckpt._decode)
        print('EXPORT_JOIN_TRANSPORT ' + _json.dumps(dict(_counts, features='+'.join(join_transport)),
                                                    sort_keys=True), flush=True)
    else:
        chunks(unpack(checkpoint.manifest))
    initializer = dict(v=1,run=S.binding_of(run),composer_id=coordinator.composer_id,
        membership_epoch=bindings.numerics.bridge.membership_epoch,accumulation=bindings.accumulation,
        model_specs={n:(s.dtype,s.shape,s.axes) for n,s in authority.model_specs.items()},
        state_objects=tuple(bindings.state_objects),
        expectations={key:asdict(value) for key,value in bindings.numerics.expectations.items()},
        runtimes=tuple(writer.tree(snapshot_tree(dict(layer_key=r.state.layer_key,
            bank=LogicalBankCheckpoint(r.state).state_dict(),
            masters_up=r.state.masters_up,masters_dn=r.state.masters_dn))) for r in coordinator.runtimes))
    descriptor = dict(kind='spark-main-v1',initializer=writer.value(initializer),recipe=writer.value(recipe),
        checkpoint=writer.add(checkpoint.manifest),documents=writer.value(documents),
        rates=writer.value(rates),bookkeeping=writer.value(bookkeeping))
    if transport is not None:
        descriptor['transport'] = writer.value(transport)
    if owner_state is not None:
        from mesh.runtime.fleet_native_initial import export_owner
        descriptor.update(kind='spark-main-v2',owner_state=export_owner(writer,owner_state,run=run))
    return descriptor


def _codes_reference(writer, tensor, pair_stream):
    """The reference a stored tensor would have (same chunking, same content ids) without storing it.

    Sealed model.join_transport with bank-copy-derived: the int8 codes of an expert row are the
    row's own pair stream decoded, so the export keeps their content ids and not their bytes.  The
    reference is written only after decoding the pair stream here and finding it equal.
    """
    from mesh.runtime.fleet_formats import ternary_chunk
    from mesh.runtime.fleet_formats.tensors import TensorBytes, pack
    require(type(tensor) is TensorBytes and tensor.dtype == 'int8' and type(pair_stream) is bytes,
        D.REFUSED_DIGEST, 'expert codes are not the decoded pair stream')
    try:
        decoded = ternary_chunk.pair_stream_to_int8(pair_stream, len(tensor.data))
    except ternary_chunk.TernaryChunkError:
        decoded = None
    require(decoded == bytes(tensor.data), D.REFUSED_DIGEST, 'expert codes are not the decoded pair stream')
    chunks = tuple(ids.cid(pack(TensorBytes('int8', (len(part),), part)))
        for i in range(0, len(tensor.data), 4 << 20) for part in (tensor.data[i:i+(4 << 20)],))
    return {'__native_tensor_v1__': dict(dtype=tensor.dtype, shape=tensor.shape, chunks=chunks)}


def mlx(writer, *, export, documents, rates, bookkeeping, capture_array,common_recipe=None,
        owner_state=None,run=None,join_transport=()):
    from mesh.participant.backends.mlx_model import CanonicalExport
    from mesh.participant.backends.mlx_native import frozen
    from mesh.runtime.fleet_formats.tensors import TensorBytes
    require(type(writer) is NativeExportWriter and type(export) is CanonicalExport and callable(capture_array),
            D.REFUSED_BINDING)
    export.validate()
    if run is not None:
        from mesh.runtime.fleet_native_recipe import check
        check(export.recipe,run['model']['recipe_cid'],'m5max-128',lambda cid:common_recipe)
    # Every accepted head must resolve the original training-recipe CID in
    # its policy closure. The export descriptor embeds this exact recipe,
    # but that nesting alone does not retain its standalone policy object.
    writer.value(export.recipe)
    if common_recipe is not None:writer.value(common_recipe)
    cfg = export.shape_config
    specs = frozen.parameter_specs(cfg)
    pattern = cfg['hybrid_override_pattern']
    tensors = {n:writer.tensor(export.read_tensor(n)) for n in specs if '.experts.' not in n}
    for layer,kind in enumerate(pattern):
        if kind == 'E':
            name = f'layers.{layer}.router_beta'
            tensors[name] = writer.tensor(export.read_tensor(name))
    from mesh.runtime.fleet_native_expert_pages import publish

    def expert_rows():
        for key in sorted(export.identities):
            row = export.read_expert(*key)
            require(row.identity == export.identities[key] and row.checksum == export.checksums[key],D.REFUSED_DIGEST)
            if derive_codes:
                require(set(row.codes) == set(row.pair8) == {'up', 'down'}, D.REFUSED_BINDING)
                codes = {direction: _codes_reference(writer, row.codes[direction], row.pair8[direction])
                    for direction in row.codes}
                derived_codes[0] += sum(len(t.data) for t in row.codes.values())
                metadata = writer.tree(dict(identity=asdict(row.identity),checksum=row.checksum,
                    pair8=row.pair8,scales=row.scales,factors=row.factors,carry=row.carry),inline_bytes=1024)
                yield key, dict(metadata, codes=codes)
                continue
            yield key, writer.tree(dict(identity=asdict(row.identity),checksum=row.checksum,
                codes=row.codes,pair8=row.pair8,scales=row.scales,factors=row.factors,carry=row.carry),
                inline_bytes=1024)

    derive_codes, derived_codes = MLX_CODES_FEATURE in tuple(join_transport), [0]
    experts = publish(writer, expert_rows())
    def warm_tree(value):
        if type(value) is dict:return {k:warm_tree(v) for k,v in value.items()}
        if type(value) in (list,tuple):return type(value)(warm_tree(v) for v in value)
        if type(value) is TensorBytes:return value
        if type(value) in (str,bytes,float,int,bool) or value is None:return value
        received = capture_array(value)
        require(type(received) is TensorBytes,D.REFUSED_BINDING)
        return received
    optimizer = export.read_optimizer(specs,export.recipe)
    descriptor = dict(kind='mlx-main-v1',export=writer.value(dict(descriptor=export.descriptor(),digest=export.expected_digest)),
        tensors=writer.value(tensors),experts=experts,
        optimizer=writer.value(writer.tree(warm_tree(optimizer))),documents=writer.value(documents),
        rates=writer.value(rates),bookkeeping=writer.value(bookkeeping))
    if derive_codes:
        descriptor['transport'] = writer.value(dict(v=1, features=(MLX_CODES_FEATURE,),
            derived=(dict(rule=MLX_CODES_RULE),), encoded={}))
        print(f'EXPORT_JOIN_TRANSPORT mlx derived_code_bytes={derived_codes[0]} rule={MLX_CODES_RULE}', flush=True)
    if owner_state is not None:
        from mesh.runtime.fleet_native_initial import export_owner
        descriptor.update(kind='mlx-main-v2',owner_state=export_owner(writer,owner_state,run=run))
    return descriptor


def registry(run, exports, *, class_templates=None):
    from mesh.runtime.fleet_native_registry import inventory
    doc = dict(v=1, binding=S.binding_of(run), exports=sorted(exports,
        key=lambda e: (e['participant_id'], e['incarnation'])))
    if class_templates:
        doc['class_templates'] = sorted(class_templates, key=lambda e: e['capacity_class'])
    raw = cbor.encode(doc)
    inventory(raw, run)
    return raw
