"""Lazy installed native source composition from an accepted export inventory.

Every initializer/optimizer leaf is received verbatim. There is no seed,
fresh-state fallback, mutable path, arbitrary import, or capability shortcut.
"""
import math
import struct

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, ITEMSIZE
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def _require_canon_checkpoint_cursor(
    *,
    local_resumed: bool,
    restored_canon_cursor,
    ckpt_dir,
    allow_legacy_canon_cursor: bool | None = None,
) -> None:
    """Fail closed if a canon local checkpoint is missing its paired cursor (H2) or pre-98b838993 completed_units."""
    if not local_resumed:
        return
    if restored_canon_cursor is None:
        require(
            False,
            D.REFUSED_STATE,
            f'canon local checkpoint {ckpt_dir} missing canon_cursor.json / data_cursor; refusing stale cursor fallback',
        )
    from mesh.data.canon_stream import validate_canon_resume_cursor
    validate_canon_resume_cursor(
        restored_canon_cursor,
        allow_legacy_canon_cursor=allow_legacy_canon_cursor,
    )


class NativeTensorReader:
    """Assemble one explicitly named tensor from bounded canonical chunks."""
    def __init__(self, artifacts):
        self.artifacts = artifacts
        # Sealed model.join_transport (bank-copy-derived) on a Mac export: the int8 code tensors of an
        # expert row are not payloads; the row reader derives their chunks from the row's pair stream.
        self.derived_codes = False

    def layout(self, value, *, expected=None):
        require(type(value) is dict and set(value) == {'dtype', 'shape', 'chunks'} and
            value['dtype'] in ITEMSIZE and type(value['shape']) is tuple and
            all(type(n) is int and n >= 0 for n in value['shape']) and
            type(value['chunks']) is tuple, D.REFUSED_BINDING)
        size = math.prod(value['shape'])*ITEMSIZE[value['dtype']]
        require(size <= 2 << 30, D.REFUSED_LIMIT, 'native source leaf exceeds one frozen tensor')
        if expected is not None:
            require((value['dtype'], value['shape']) == (expected.dtype, expected.shape), D.REFUSED_BINDING)
        require(len(value['chunks']) <= (size+1)//max(1,ITEMSIZE[value['dtype']]), D.REFUSED_LIMIT)
        require(all(cid in self.artifacts.value['payloads'] for cid in value['chunks'])
                or (self.derived_codes and value['dtype'] == 'int8'), D.REFUSED_BINDING)
        return size

    def tensor(self, value, *, expected=None, values=None):
        size = self.layout(value, expected=expected)
        parts, received = [], 0
        for cid in value['chunks']:
            if values is not None and cid in values:
                from mesh.runtime.fleet_formats.tensors import unpack
                require(type(values[cid]) is bytes and ids.cid(values[cid]) == cid,D.REFUSED_DIGEST)
                part = unpack(values[cid])
            else:
                part = self.artifacts.read_value(cid)
            require(type(part) is TensorBytes and part.dtype == value['dtype'] and
                len(part.shape) == 1 and 0 < len(part.data) <= 8 << 20 and
                received+len(part.data) <= size, D.REFUSED_BINDING)
            parts.append(part.data)
            received += len(part.data)
        require(received == size, D.REFUSED_DIGEST)
        return TensorBytes(value['dtype'], value['shape'], b''.join(parts))

    def tree(self, value, *, device=False, values=None):
        if values is None and callable(getattr(self.artifacts,'read_many',None)):
            from mesh.runtime.fleet_native_source_groups import tensor_values
            values = tensor_values(self,value)
        if type(value) is dict:
            if set(value) == {'__native_tensor_v1__'}:
                tensor = self.tensor(value['__native_tensor_v1__'],values=values)
                if device:
                    from mesh.participant.backends.mlx_native.native import to_device
                    return to_device(tensor)
                return tensor
            return {k: self.tree(v, device=device,values=values) for k, v in value.items()}
        if type(value) in (tuple, list):
            return type(value)(self.tree(v, device=device,values=values) for v in value)
        return value


def preflight_optimizer(optimizer, recipe, specs, reader):
    """Pin every warm leaf BEFORE allocating the native model or moments.

    The real MainOptimizer repeats its complete numerical/state validation
    after transfer. Small step counters are checked here on their exact bytes;
    large moments remain immutable received chunks until their actual upload.
    """
    from mesh.participant.backends.mlx_native.optimizer import validate_recipe
    validate_recipe(recipe, specs)
    require(type(optimizer) is dict and set(optimizer) == set(specs), D.REFUSED_BINDING)
    # One initializer may name the SAME immutable counter in thousands of
    # parameter rows. Read only a bounded group of those original CID bytes;
    # every per-parameter layout, dtype and nonnegative check below still runs.
    # No source/qualification verdict or group survives this preflight call.
    counter_values = None
    if callable(getattr(reader.artifacts,'read_many',None)):
        from mesh.runtime.fleet_native_source_groups import tensor_values
        counters = {name:state['step'] for name,state in optimizer.items()
            if type(state) is dict and 'step' in state}
        counter_values = tensor_values(reader,counters)
    for name, spec in specs.items():
        group, state = recipe['groups'][name], optimizer[name]
        muon = group['algorithm'] in ('scaled_muon', 'normuon')
        adapter = group['algorithm'] == 'adapter_adamw'
        fields = {'m', 'step'} | ({'v'} if not muon or group['algorithm'] == 'normuon' else set())
        if group['moment_dtype'] != 'fp32':
            fields.add('scales')
        require(type(state) is dict and set(state) == fields, D.REFUSED_BINDING)
        def leaf(value, dtype, shape):
            require(type(value) is dict and set(value) == {'__native_tensor_v1__'}, D.REFUSED_BINDING)
            descriptor = value['__native_tensor_v1__']
            expected = TensorSpec(name, dtype, shape, tuple('axis'+str(i) for i in range(len(shape))))
            reader.layout(descriptor, expected=expected)
            return descriptor
        leaf(state['m'], 'float32' if group['moment_dtype'] == 'fp32' else 'int8', spec.shape)
        if 'v' in fields:
            shape = (spec.shape[0],1) if group['algorithm'] == 'normuon' else spec.shape
            leaf(state['v'], 'bfloat16' if group['moment_dtype'] == 'int8_bf16' else 'float32', shape)
        require(type(state['step']) is dict and set(state['step']) == {'__native_tensor_v1__'}, D.REFUSED_BINDING)
        counter = state['step']['__native_tensor_v1__']
        require(type(counter) is dict and counter.get('dtype') in ('int32','int64'), D.REFUSED_BINDING)
        leaf(state['step'], counter['dtype'], (spec.shape[0],) if adapter else ())
        received = reader.tensor(counter,values=counter_values)
        require(all(n[0] >= 0 for n in struct.iter_unpack('<i' if counter['dtype'] == 'int32' else '<q',
                                                       received.data)), D.REFUSED_STATE)
        if 'scales' in fields:
            if muon:
                values = state['scales']
                lengths = tuple(((b-a)*spec.shape[1]+group['block_size']-1)//group['block_size']
                                for a,b in group['units'])
                require(type(values) is tuple and len(values) == len(lengths), D.REFUSED_BINDING)
                for value,length in zip(values,lengths,strict=True):
                    leaf(value,'float32',(length,))
            else:
                width = math.prod(spec.shape[1:])
                leaf(state['scales'],'float32',(spec.shape[0],(width+group['block_size']-1)//group['block_size']))


def _derived_code_chunks(metadata):
    """Content id -> packed chunk of an expert row's int8 codes, decoded from the row's pair stream.

    The chunks are used only where their content ids are exactly those the row names; the caller's
    reader checks each id again, and the session checks the expert's state checksum as always.
    """
    from mesh.runtime.fleet_formats import ternary_chunk
    from mesh.runtime.fleet_formats.tensors import pack
    require(type(metadata) is dict and type(metadata.get('codes')) is dict and type(metadata.get('pair8')) is dict
            and set(metadata['codes']) == set(metadata['pair8']) == {'up', 'down'}, D.REFUSED_BINDING)
    values = {}
    for direction, node in metadata['codes'].items():
        layout = node.get('__native_tensor_v1__') if type(node) is dict and len(node) == 1 else None
        require(type(layout) is dict and layout.get('dtype') == 'int8' and type(layout.get('shape')) is tuple
                and all(type(n) is int and n >= 0 for n in layout['shape'])
                and type(layout.get('chunks')) is tuple and type(metadata['pair8'][direction]) is bytes,
                D.REFUSED_BINDING)
        try:
            codes = ternary_chunk.pair_stream_to_int8(metadata['pair8'][direction], math.prod(layout['shape']))
        except ternary_chunk.TernaryChunkError as exc:
            require(False, D.REFUSED_DIGEST, f'expert pair stream refused: {exc}')
        parts = [codes[i:i+(4 << 20)] for i in range(0, len(codes), 4 << 20)]
        require(len(parts) == len(layout['chunks']), D.REFUSED_DIGEST, 'derived expert codes differ from the export')
        for cid, part in zip(layout['chunks'], parts, strict=True):
            raw = pack(TensorBytes('int8', (len(part),), part))
            require(ids.cid(raw) == cid, D.REFUSED_DIGEST, 'derived expert codes differ from the export')
            values[cid] = raw
    return values


def mlx_export(artifacts, *, shape_id=None, optimized_recipe=False, ordered_reductions=False, join_transport=None):
    from mesh.participant.backends.mlx_model import CanonicalExport
    from mesh.participant.backends.mlx_native.codec import CanonicalExpert
    from mesh.runtime.fleet_formats.adapters import ExpertIdentity
    from mesh.runtime.fleet_native_producer import MLX_CODES_FEATURE, MLX_CODES_RULE
    descriptor = artifacts.value['descriptor']
    if join_transport is None:
        # The sealed model.join_transport of the run this export is read under; absent: the base format.
        sealed_run = getattr(artifacts, 'run', None)
        join_transport = S.join_transport_of(sealed_run) if type(sealed_run) is dict and 'model' in sealed_run else ()
    derive_codes = MLX_CODES_FEATURE in tuple(join_transport)
    require(set(descriptor) == {'kind', 'export', 'tensors', 'experts', 'optimizer',
        'documents', 'rates', 'bookkeeping'} | ({'owner_state'} if descriptor.get('kind') == 'mlx-main-v2' else set())
        | ({'transport'} if derive_codes else set())
        and descriptor['kind'] in ('mlx-main-v1','mlx-main-v2'), D.REFUSED_BINDING)
    if derive_codes:
        require(artifacts.read_value(descriptor['transport']) == dict(v=1, features=(MLX_CODES_FEATURE,),
            derived=(dict(rule=MLX_CODES_RULE),), encoded={}), D.REFUSED_BINDING,
            'Mac export transport differs from the sealed model.join_transport')
    export = artifacts.read_value(descriptor['export'])
    require(type(export) is dict and set(export) == {'descriptor', 'digest'}, D.REFUSED_BINDING)
    row = export['descriptor']
    require(type(row) is dict and row.get('version') == 1, D.REFUSED_BINDING)
    tensors = artifacts.read_value(descriptor['tensors'])
    experts = artifacts.read_value(descriptor['experts'])
    optimizer = artifacts.read_value(descriptor['optimizer'])
    reader = NativeTensorReader(artifacts)
    reader.derived_codes = derive_codes
    from mesh.participant.backends.mlx_native import frozen
    resolved_shape = row.get('shape', frozen.SHAPE) if shape_id is None else shape_id
    require(row.get('shape') == resolved_shape, D.REFUSED_POLICY, 'MLX export shape differs from run policy')
    row_opt = bool(row.get('optimized_recipe', False))
    row_ord = bool(row.get('ordered_reductions', False))
    require(row_opt == bool(optimized_recipe), D.REFUSED_POLICY,
            'MLX export optimized_recipe differs from authenticated run policy')
    require(row_ord == bool(ordered_reductions), D.REFUSED_POLICY,
            'MLX export ordered_reductions differs from authenticated run policy')
    cfg = frozen.config(resolved_shape)
    specs = frozen.parameter_specs(cfg)
    n_experts = int(cfg['n_routed_experts'])
    pattern = cfg['hybrid_override_pattern']
    input_specs = {n:s for n,s in specs.items() if '.experts.' not in n}
    input_specs.update({f'layers.{i}.router_beta':TensorSpec(f'layers.{i}.router_beta',
        'float32',(n_experts,),('expert',)) for i,k in enumerate(pattern) if k == 'E'})
    require(type(tensors) is dict and set(tensors) == set(input_specs), D.REFUSED_BINDING,
            'complete named MLX initializer/router inventory required')
    require(set(row['identities']) == set(row['checksums']) and
        type(optimizer) is dict and set(optimizer) == set(specs), D.REFUSED_BINDING,
        'complete named MLX expert/optimizer inventory required')
    for name, value in tensors.items():
        reader.layout(value,expected=input_specs[name])
    preflight_optimizer(optimizer,row['recipe'],specs,reader)
    from mesh.runtime.fleet_native_expert_pages import open_rows
    grouped_experts = open_rows(artifacts, reader, experts, row['identities'])
    tensor_bytes = None
    if callable(getattr(artifacts,'read_many',None)):
        from mesh.runtime.fleet_native_source_groups import tensor_values
        tensor_bytes = tensor_values(reader,{n:{'__native_tensor_v1__':value} for n,value in tensors.items()})

    def read_tensor(name):
        require(name in tensors and name in input_specs, D.REFUSED_BINDING)
        return reader.tensor(tensors[name], expected=input_specs[name],values=tensor_bytes)

    # A learner's own choice (mesh/participant/local_options.py): the row carries the codes twice,
    # as int8 tensors to fetch and inline in pair form.  With the option the int8 chunks are
    # unpacked from the pair form and used only where they have the CID the row lists.
    # Under a sealed model.join_transport that derives the codes (derive_codes above) the export ships
    # no int8 chunks at all and the strict derivation below is the only source; the learner's option
    # then has nothing to do and is not consulted.
    from mesh.participant import local_options as _local_options
    derive_codes_by_choice = (not derive_codes) and bool(_local_options.get('export_derive_expert_codes'))
    derived = dict(rows=0, chunks=0, bytes=0, fetched_instead=0)

    def read_expert(layer, expert):
        require((layer, expert) in row['identities'], D.REFUSED_BINDING)
        metadata, values = grouped_experts.row((layer,expert))
        if derive_codes:
            values = dict(values or {})
            values.update(_derived_code_chunks(metadata))
        elif derive_codes_by_choice:
            from mesh.runtime.fleet_native_derived_codes import derived_code_chunks
            values = derived_code_chunks(metadata, values, derived)
            if expert == n_experts - 1:
                import json as _json
                print('EXPORT_DERIVED_CODES ' + _json.dumps(dict(derived, layer=int(layer)), sort_keys=True), flush=True)
        data = reader.tree(metadata,values=values)
        require(type(data) is dict and set(data) == {'identity', 'checksum', 'codes', 'pair8',
            'scales', 'factors', 'carry'}, D.REFUSED_BINDING)
        return CanonicalExpert(**dict(data, identity=ExpertIdentity(**data['identity'])))

    def read_optimizer(specs, recipe):
        require(recipe == row['recipe'] and set(optimizer) == set(specs), D.REFUSED_POLICY)
        return reader.tree(optimizer, device=True)

    accepted = CanonicalExport(**{k: row[k] for k in ('authority', 'recipe', 'checksums', 'warm',
        'counters', 'document_rule', 'accumulation')},
        identities={key: ExpertIdentity(**value) for key, value in row['identities'].items()},
        expected_digest=export['digest'], read_tensor=read_tensor, read_expert=read_expert,
        read_optimizer=read_optimizer, shape=resolved_shape,
        optimized_recipe=row_opt, ordered_reductions=row_ord)
    # CanonicalExport rebuilds the FULL descriptor, including specs, before
    # accepting the independently head-bound digest supplied above.
    require(accepted.descriptor() == row, D.REFUSED_DIGEST)
    return accepted


def _validate_accum_batch_rows(
    *,
    batch_rows: int,
    accum_rows: int,
    microbatch_rows: int | None,
    accumulation: int = 1,
) -> int | None:
    """Validate signed batch_rows against accum_rows, microbatch_rows, and export accumulation.

    - Spark (``accumulation == 1``): pulls ``batch_rows == microbatch_rows * accum_rows``
      and loops ``accum_rows`` microbatches internally per ``step()``.
    - MLX (``accumulation > 1``): pulls ``batch_rows == microbatch_rows`` per microstep
      and accumulates ``accumulation == accum_rows`` microsteps in ``GradientWindow``.
    """
    require(type(accum_rows) is int and accum_rows >= 1, D.REFUSED_POLICY, 'positive accum_rows required')
    require(type(accumulation) is int and accumulation >= 1, D.REFUSED_POLICY, 'positive accumulation required')
    effective_mb_rows = microbatch_rows
    if effective_mb_rows is not None:
        require(type(effective_mb_rows) is int and effective_mb_rows >= 1, D.REFUSED_POLICY, 'positive microbatch_rows required')
    if accum_rows > 1 or effective_mb_rows is not None:
        if effective_mb_rows is None:
            effective_mb_rows = 1
        if accumulation > 1:
            require(
                int(batch_rows) == int(effective_mb_rows)
                and int(batch_rows) * int(accumulation) == int(effective_mb_rows) * int(accum_rows),
                D.REFUSED_POLICY,
                'signed batch_rows * accumulation disagrees with microbatch_rows * accum_rows',
            )
        else:
            require(
                int(batch_rows) == int(effective_mb_rows) * int(accum_rows),
                D.REFUSED_POLICY,
                'signed batch_rows disagrees with microbatch_rows * accum_rows',
            )
    return effective_mb_rows


def log_step_cadence_startup(
    *,
    accum_rows: int,
    microbatch_rows: int,
    seq_len: int,
) -> dict[str, int]:
    """Emit one startup log line stating tokens per trunk round (H=24) and per expert fold window (min 26)."""
    from mesh.runtime.legacy_expert_profile import APPLICABLE_EXPERT_ENV_ITEMS
    from mesh.runtime.trunk_syncer import successor

    trunk_h = int(successor.COMMON['MESH_TRUNK_H'])
    fold_env = {k: v for k, v, _ in APPLICABLE_EXPERT_ENV_ITEMS}
    fold_min = int(fold_env['MESH_FEDERATED_RELORA_FOLD_MIN_STEPS'])
    tpu = int(accum_rows) * int(microbatch_rows) * int(seq_len)
    summary = {
        'accum_rows': int(accum_rows),
        'microbatch_rows': int(microbatch_rows),
        'seq_len': int(seq_len),
        'tokens_per_update': tpu,
        'trunk_inner_steps_H': trunk_h,
        'tokens_per_trunk_round': trunk_h * tpu,
        'expert_fold_min_steps': fold_min,
        'tokens_per_fold_window': fold_min * tpu,
    }
    print(
        f'ACCUM_STEP_CADENCE accum_rows={summary["accum_rows"]} '
        f'microbatch_rows={summary["microbatch_rows"]} '
        f'seq_len={summary["seq_len"]} '
        f'tokens_per_update={summary["tokens_per_update"]} '
        f'trunk_H_updates={summary["trunk_inner_steps_H"]} '
        f'tokens_per_trunk_round={summary["tokens_per_trunk_round"]} '
        f'expert_fold_min_updates={summary["expert_fold_min_steps"]} '
        f'tokens_per_fold_window={summary["tokens_per_fold_window"]}',
        flush=True,
    )
    return summary


class InstalledNativeSources:
    def __init__(self, client):
        from mesh.node_supervisor.rank_bridge import RankClient
        require(type(client) is RankClient, D.REFUSED_AUTH)
        self.client = client

    def mount(self, *, fleet, backend, inputs, state_path, batch_rows,
              optimized_recipe=False, ordered_reductions=False, trunk_authority=None,
              accum_rows=1, microbatch_rows=None, learner_proof_provider=None):
        from mesh.runtime.fleet_native_artifacts import RankNativeArtifacts
        from mesh.runtime.fleet_native_host import NativeMount
        from mesh.runtime.fleet_native_window import RankAccumulationWindow
        from mesh.node_supervisor.benchmark import Progress
        from mesh.runtime.fleet_formats.tensors import pack
        require(type(optimized_recipe) is bool, D.REFUSED_POLICY, 'boolean optimized_recipe required')
        require(type(ordered_reductions) is bool, D.REFUSED_POLICY, 'boolean ordered_reductions required')
        require(trunk_authority is None or trunk_authority in S.TRUNK_AUTHORITIES,
                D.REFUSED_POLICY, 'unsupported trunk_authority')
        policy_opt = S.optimized_recipe_enabled(inputs.run_object)
        require(optimized_recipe == policy_opt, D.REFUSED_POLICY,
                'mount optimized_recipe disagrees with authenticated run policy')
        policy_ord = S.ordered_reductions_enabled(inputs.run_object)
        require(ordered_reductions == policy_ord, D.REFUSED_POLICY,
                'mount ordered_reductions disagrees with authenticated run policy')
        policy_trunk = S.trunk_authority_of(inputs.run_object)
        require(trunk_authority == policy_trunk, D.REFUSED_POLICY,
                'mount trunk_authority disagrees with authenticated run policy')
        name = {'cuda': 'spark-gb10-128', 'mlx-metal': 'm5max-128'}[backend]
        from pathlib import Path as _LPath
        from mesh.participant import local_options as _local_options
        _lo_parent = _LPath(state_path).resolve().parent
        _local_options.install(
            _lo_parent.parent if (_lo_parent.name == 'dyn' and (_lo_parent.parent / 'node.key').is_file())
            else _lo_parent)
        artifacts = RankNativeArtifacts(self.client, inputs, name)
        if backend == 'cuda':
            require(artifacts.value['descriptor'].get('kind') in ('spark-main-v1','spark-main-v2'),D.REFUSED_BINDING)
            from mesh.runtime.fleet_native_spark import spark_export
            # Recipe selection is supplied by the supervisor's ORIGINAL
            # class consumer, never by the export or a launcher option.
            class_row = self.client.request('NativeClass',{})
            from mesh.runtime.fleet_native_window import validate_class
            validate_class(class_row,client=self.client,run=inputs.run_object)
            accepted = spark_export(artifacts,inputs.run_object,class_row['execution_recipe_id'])
            require(bool(accepted.authority.context.optimized_recipe) == policy_opt, D.REFUSED_POLICY,
                    'Spark export optimized_recipe disagrees with authenticated run policy')
            require(bool(accepted.authority.context.ordered_reductions) == policy_ord, D.REFUSED_POLICY,
                    'Spark export ordered_reductions disagrees with authenticated run policy')
            accumulation = accepted.initializer['accumulation']
        else:
            accepted = mlx_export(artifacts, shape_id=inputs.run_object['model']['shape_id'],
                                  optimized_recipe=policy_opt, ordered_reductions=policy_ord,
                                  join_transport=S.join_transport_of(inputs.run_object))
            accumulation = accepted.accumulation
        from dataclasses import replace as _dc_replace
        import json as _json
        from pathlib import Path as _Path
        import shutil as _shutil
        import os as _os
        _sp_parent = _Path(state_path).resolve().parent
        volume_dir = (
            _sp_parent.parent
            if (_sp_parent.name == 'dyn' and (_sp_parent.parent / 'node.key').is_file())
            else _sp_parent
        )
        local_ckpt_root = volume_dir / 'local_checkpoints'
        if backend == 'cuda':  # update_guards hook: sealed spot_data_span + spot_audit_every only (either absent: nothing is selected): the learner keeps the public fresh state of an audit reset on its own disk, so that a learner restarted from a local checkpoint can reset (mesh/guards/spot_fresh.py)
            from mesh.guards.spot_audit import rule_b as _spot_rule_b
            if _spot_rule_b(inputs.run_object.get('update_guards') if isinstance(inputs.run_object, dict) or hasattr(inputs.run_object, 'get') else None):
                from mesh.guards import spot_fresh as _spot_fresh; _spot_fresh.select(volume_dir / 'audit_fresh', genesis=accepted.checkpoint)
        grant_state_path = (
            _Path(state_path).with_name(f'{_Path(state_path).stem}-inc{inputs.incarnation}{_Path(state_path).suffix}')
            if int(inputs.incarnation) > 1
            else _Path(state_path)
        )
        restored_trunk_ckpt = None
        restored_canon_cursor = None
        restored_data_cursor = None
        restored_local_ckpt_dir = None
        local_resumed = False
        mlx_local_ckpt = None
        initial_step = int(accepted.counters['steps'])
        initial_productive_tokens = int(accepted.counters['productive_tokens'])
        from mesh.control import trunk_authority as _ta_fne
        checkpoint_free = _ta_fne.is_checkpoint_free(inputs.run_object)
        _lo_cache_dirs = __import__('mesh.participant.local_options', fromlist=['get']).get('blob_cache_dirs')
        published_blob_cache_dir = (
            _Path(_lo_cache_dirs[0])
            if (checkpoint_free and _lo_cache_dirs)
            else ((volume_dir / 'published_blob_cache') if checkpoint_free else None)
        )
        if checkpoint_free:
            print(
                'LEARNER_CHECKPOINT_MODE '
                + _json.dumps(
                    {
                        'checkpoint_free': True,
                        'mode': 'checkpoint-free',
                        'published_blob_cache': str(published_blob_cache_dir),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            print(
                'LEARNER_HEALTH '
                + _json.dumps({'checkpoint_mode': 'checkpoint-free'}, sort_keys=True),
                flush=True,
            )
        if not checkpoint_free and policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME and local_ckpt_root.is_dir():
            # learner-local ckpt_fallback_previous (absent: nothing is read or changed here): a newest local
            # checkpoint whose trunk state the restore would refuse is set aside before the model is read from it
            from mesh.runtime import local_checkpoint_fallback as _ckpt_fallback
            _ckpt_fallback.preflight_latest(local_ckpt_root)
        if not checkpoint_free and backend == 'cuda' and policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME:
            latest_meta_path = local_ckpt_root / 'latest.json'
            if latest_meta_path.is_file():
                meta = _json.loads(latest_meta_path.read_text(encoding='utf-8'))
                if meta.get('binding') == S.binding_of(inputs.run_object):
                    from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle
                    ckpt_dir = _Path(meta['dir'])
                    if (ckpt_dir / 'manifest.cbor').is_file():
                        bundle = CheckpointBundle.open(ckpt_dir)
                        require(bundle.digest.hex() == str(meta['digest_hex']), D.REFUSED_DIGEST,
                                'local Spark checkpoint manifest digest differs from latest.json')
                        restored_expectations = accepted.expectations
                        saved_exps = meta.get('expert_expectations')
                        if type(saved_exps) is dict and saved_exps:
                            updated_exps = {}
                            for (layer_ord, exp_id), exp in accepted.expectations.items():
                                entry = saved_exps.get(f'{layer_ord}:{exp_id}')
                                require(type(entry) is dict, D.REFUSED_DIGEST,
                                        f'missing expert_expectations entry for {layer_ord}:{exp_id}')
                                updated_exps[(layer_ord, exp_id)] = _dc_replace(
                                    exp,
                                    identity=_dc_replace(
                                        exp.identity,
                                        base_version=int(entry['base_version']),
                                        scale_version=int(entry['scale_version']),
                                        head_epoch=int(entry['head_epoch']),
                                    ),
                                    checksum=str(entry['checksum']),
                                )
                            restored_expectations = updated_exps
                        accepted = _dc_replace(
                            accepted,
                            checkpoint=bundle,
                            expectations=restored_expectations,
                            authority=_dc_replace(accepted.authority, digest=bundle.digest),
                        )
                        cand_trunk = ckpt_dir / 'trunk_learner_state.pt'
                        if cand_trunk.is_file():
                            restored_trunk_ckpt = cand_trunk
                        cand_canon_cursor = ckpt_dir / 'canon_cursor.json'
                        if cand_canon_cursor.is_file():
                            restored_canon_cursor = _json.loads(cand_canon_cursor.read_text(encoding='utf-8'))
                        cand_cursor = meta.get('data_cursor')
                        if not isinstance(cand_cursor, dict) and (ckpt_dir / 'data_cursor.json').is_file():
                            cand_cursor = _json.loads((ckpt_dir / 'data_cursor.json').read_text(encoding='utf-8'))
                        if isinstance(cand_cursor, dict):
                            restored_data_cursor = cand_cursor
                            if restored_canon_cursor is None and (
                                'range_id' in cand_cursor or 'member' in cand_cursor
                            ):
                                restored_canon_cursor = cand_cursor
                        restored_local_ckpt_dir = ckpt_dir
                        local_resumed = True
                        initial_step = int(accepted.counters['steps'])
                        initial_productive_tokens = int(accepted.counters['productive_tokens'])
        elif not checkpoint_free and backend == 'mlx-metal' and policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME:
            latest_meta_path = local_ckpt_root / 'latest.json'
            if latest_meta_path.is_file():
                meta = _json.loads(latest_meta_path.read_text(encoding='utf-8'))
                if meta.get('binding') == S.binding_of(inputs.run_object):
                    ckpt_dir = _Path(meta['dir'])
                    if ckpt_dir.is_dir():
                        from mesh.runtime import mlx_local_checkpoint as _mlx_local
                        if (ckpt_dir / 'mlx_checkpoint.bin').is_file() or _mlx_local.read_manifest(ckpt_dir) is not None:
                            mlx_local_ckpt = dict(meta, ckpt_dir=ckpt_dir)
                        cand_trunk = ckpt_dir / 'trunk_learner_state.pt'
                        if cand_trunk.is_file():
                            restored_trunk_ckpt = cand_trunk
                        cand_canon_cursor = ckpt_dir / 'canon_cursor.json'
                        if cand_canon_cursor.is_file():
                            restored_canon_cursor = _json.loads(cand_canon_cursor.read_text(encoding='utf-8'))
                        cand_cursor = meta.get('data_cursor')
                        if not isinstance(cand_cursor, dict) and (ckpt_dir / 'data_cursor.json').is_file():
                            cand_cursor = _json.loads((ckpt_dir / 'data_cursor.json').read_text(encoding='utf-8'))
                        if isinstance(cand_cursor, dict):
                            restored_data_cursor = cand_cursor
                            if restored_canon_cursor is None and (
                                'range_id' in cand_cursor or 'member' in cand_cursor
                            ):
                                restored_canon_cursor = cand_cursor
                        if 'steps' in meta and 'tokens' in meta and hasattr(accepted, 'counters'):
                            updated_counters = dict(accepted.counters)
                            updated_counters['steps'] = int(meta['steps'])
                            updated_counters['productive_tokens'] = int(meta['tokens'])
                            accepted = _dc_replace(accepted, counters=updated_counters)
                        restored_local_ckpt_dir = ckpt_dir
                        local_resumed = True
                        initial_step = int(meta.get('steps', accepted.counters['steps']))
                        initial_productive_tokens = int(meta.get('tokens', accepted.counters['productive_tokens']))
        from mesh.runtime.fleet_native_recipe import check
        check(accepted.recipe,inputs.run_object['model']['recipe_cid'],name,artifacts.read_value)
        window = RankAccumulationWindow(self.client, inputs.run_object,
            initial=Progress(initial_productive_tokens, 1))
        row = window.policy.reader.assess(name)
        require(accumulation == window.accumulation and
            row.microbatch_tokens == batch_rows*inputs.run_object['model']['sequence_length'], D.REFUSED_POLICY)
        effective_mb_rows = _validate_accum_batch_rows(
            batch_rows=batch_rows,
            accum_rows=accum_rows,
            microbatch_rows=microbatch_rows,
            accumulation=int(accumulation),
        )
        log_step_cadence_startup(
            accum_rows=int(accum_rows),
            microbatch_rows=int(effective_mb_rows if effective_mb_rows is not None else batch_rows),
            seq_len=int(inputs.run_object['model']['sequence_length']),
        )
        from pathlib import Path
        desc = artifacts.value['descriptor']
        val_gate = None
        lth_ro = inputs.run_object.get('legacy_trunk_home') if isinstance(inputs.run_object.get('legacy_trunk_home'), dict) else {}
        ckpt_steps_cfg = int(lth_ro.get('checkpoint_every_steps', 0) or 0)
        ckpt_toks_cfg = int(lth_ro.get('checkpoint_every_tokens', 0) or 0)
        batch_toks_cfg = int(batch_rows) * int(inputs.run_object['model']['sequence_length'])
        if ckpt_toks_cfg > 0:
            ckpt_bound = ckpt_toks_cfg
        elif ckpt_steps_cfg > 0:
            ckpt_bound = ckpt_steps_cfg * batch_toks_cfg
        else:
            ckpt_bound = int(inputs.run_object.get('lead_fleet_tokens', 0) or 0)
        lead_bound = max(
            int(inputs.run_object.get('lead_fleet_tokens', 0) or 0),
            int(inputs.run_object.get('max_range_tokens', 0) or 0),
            batch_toks_cfg * 16,
        )
        # Soft bound for RESUME_DATA_GAP observability: exceeding it logs
        # exceeded_soft_bound=1 and accounts the skipped tokens without
        # refusing rejoin (a node returning after a multi-day peer outage
        # must rejoin; only impossible negative gaps are refused).
        soft_resume_gap_tokens = max(ckpt_bound * 4 + lead_bound * 2, lead_bound * 4)
        if S.data_source_of(inputs.run_object) == S.DATA_SOURCE_CANON_SERVER:
            _require_canon_checkpoint_cursor(
                local_resumed=local_resumed,
                restored_canon_cursor=restored_canon_cursor,
                ckpt_dir=restored_local_ckpt_dir,
            )
            from mesh.data.canon_stream import CanonFleetStream
            from mesh.data.canon_val import CanonValGate
            stream = CanonFleetStream.from_rank(
                inputs,
                state_path=grant_state_path,
                batch_rows=batch_rows,
                initial_cursor=restored_canon_cursor,
                max_resume_gap_tokens=soft_resume_gap_tokens if local_resumed else None,
            )
            val_gate = CanonValGate(
                run_object=inputs.run_object,
                participant_id=inputs.participant_id,
                http_client=stream.http,
                cache_dir=volume_dir / 'canon_val_cache',
            )
            if local_resumed:
                print(
                    f'\nLEGACY_TRUNK_LOCAL_CHECKPOINT_SELECTED {_json.dumps({"dir": str(restored_local_ckpt_dir), "steps": int(accepted.counters["steps"]), "tokens": int(accepted.counters["productive_tokens"]), "has_trunk_state": restored_trunk_ckpt is not None, "has_canon_cursor": restored_canon_cursor is not None, "data_cursor": restored_canon_cursor}, sort_keys=True)}',
                    flush=True,
                )
        else:
            from mesh.runtime.fleet_native_documents import NativeDocumentStream
            stream = NativeDocumentStream.from_rank(inputs, document_source=artifacts.read_value(desc['documents']),
                                                   state_path=grant_state_path, batch_rows=batch_rows)
            if local_resumed:
                restored_cursor_summary = None
                if restored_data_cursor is not None:
                    restored_cursor_summary = stream.restore_cursor(
                        restored_data_cursor,
                        max_resume_gap_tokens=soft_resume_gap_tokens,
                    )
                print(
                    f'\nLEGACY_TRUNK_LOCAL_CHECKPOINT_SELECTED {_json.dumps({"dir": str(restored_local_ckpt_dir), "steps": int(accepted.counters["steps"]), "tokens": int(accepted.counters["productive_tokens"]), "has_trunk_state": restored_trunk_ckpt is not None, "data_cursor": restored_cursor_summary}, sort_keys=True)}',
                    flush=True,
                )
        rates = artifacts.read_value(desc['rates'])
        from mesh.runtime.fleet_native_schedule import KINDS as SCHEDULE_KINDS, NativeSchedule
        live_schedule = None
        if type(rates) is dict and rates.get('kind') in SCHEDULE_KINDS:
            live_schedule = NativeSchedule(rates,run=inputs.run_object,capacity_class=name)
            if backend == 'cuda':
                from mesh.runtime.fleet_formats.tensors import unpack
                original = unpack(accepted.checkpoint.manifest)['state']
                if local_resumed and 'native_schedule' in original:
                    live_schedule.load_state_dict(original['native_schedule'])
                require('native_schedule' in accepted.initializer['state_objects'] and
                    original.get('native_schedule') == live_schedule.state_dict(),D.REFUSED_DIGEST,
                    'accepted Spark checkpoint and live scheduler warm state differ')
            else:
                live_schedule.bind_mlx_recipe(accepted.recipe)
        if backend == 'cuda':
            require(('native_schedule' in accepted.initializer['state_objects']) == (live_schedule is not None),
                    D.REFUSED_POLICY,'native scheduler source and complete checkpoint inventory differ')
        def scheduled(counters, clock):
            # Explicit output of the main scheduler, keyed to its original
            # numerical boundary AND original committed fleet clock. Absence
            # cannot become a constant LR or a reset schedule.
            key = pack(dict(counters=counters, clock=clock))
            require(type(rates) is dict and key in rates, D.RETRY_UNAVAILABLE,
                    'accepted main schedule output unavailable for this boundary')
            return accepted.rates(rates[key]) if backend == 'mlx-metal' else rates[key]
        from mesh.control import open_admission as _OA
        reserved_learner = (
            policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME
            and S.is_native_reserved(
                inputs.run_object, inputs.participant_id, inputs.incarnation, capacity_class=name,
            )
        )
        open_admitted_record = getattr(artifacts, 'open_admission_record', None)
        open_admitted_learner = (
            policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME
            and bool(getattr(artifacts, 'is_class_template', False))
            and open_admitted_record is not None
            and _OA.is_enabled(inputs.run_object)
        )
        non_owner_learner = reserved_learner or open_admitted_learner
        bookkeeping = artifacts.read_value(desc['bookkeeping'])
        physical_bookkeeping = None
        if backend == 'mlx-metal' and type(bookkeeping) is dict:
            from mesh.runtime.fleet_native_bookkeeping import (
                KIND,
                KIND_LEARNER,
                MLXLearnerBookkeeping,
                MLXPhysicalBookkeeping,
            )
            if bookkeeping.get('kind') == KIND:
                physical_bookkeeping = MLXPhysicalBookkeeping(bookkeeping, run=inputs.run_object, export=accepted)
            elif bookkeeping.get('kind') == KIND_LEARNER and non_owner_learner:
                physical_bookkeeping = MLXLearnerBookkeeping(bookkeeping, run=inputs.run_object, export=accepted)
        def bookkeep(provider, counters):
            key = pack(dict(counters=counters, consumed=provider.consumed.payload()))
            require(type(bookkeeping) is dict and key in bookkeeping, D.RETRY_UNAVAILABLE,
                    'accepted live RNG/intake/lineage source unavailable')
            value = bookkeeping[key]
            return value, ids.sha256(pack(value))
        needs_step_journals = not (
            policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME
            and not any(
                k in inputs.run_object
                for k in ('verification_policy', 'native_numerical_work', 'native_fold_round')
            )
        )
        def bind_inputs():
            if needs_step_journals and 'native_input_completion' in inputs.run_object:
                from pathlib import Path
                from mesh.runtime.fleet_native_input_journal import NativeInputJournal
                require(stream.input_journal is None, D.REFUSED_STATE)
                journal = NativeInputJournal(self.client, run=inputs.run_object,
                    source=artifacts.cid, path=Path(state_path).with_suffix('.native-input.sqlite'))
                try:
                    stream.bind_input_journal(journal)
                except BaseException:
                    journal.close()
                    raise
        def close_inputs():
            try:
                if numerical is not None:
                    numerical.close()
            finally:
                try:
                    if hasattr(stream, 'close'):
                        stream.close()
                finally:
                    if stream.input_journal is not None:
                        stream.input_journal.close()
        numerical = None
        def bind_numerical():
            nonlocal numerical
            if needs_step_journals and stream.input_journal is not None:
                from pathlib import Path
                from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
                numerical = NativeNumericalJournal(stream.input_journal,
                    path=Path(state_path).with_suffix('.native-numerical.sqlite'))
                if numerical.archive is not None:
                    require(type(live_schedule) is NativeSchedule, D.RETRY_UNAVAILABLE,
                        'native replay requires the complete original live main scheduler')
                    from mesh.runtime.fleet_native_replay_clock import NativeReplayClockSource
                    clocks = NativeReplayClockSource(numerical, inputs.clock_source)
                    live_schedule.bind_replay(clocks)
        if backend == 'cuda':
            from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
            if non_owner_learner:
                require(desc.get('kind') == 'spark-main-v1', D.REFUSED_BINDING,
                        'non-owner Spark learner requires a signed spark-main-v1 export')
            else:
                require('owner_ledger' in accepted.initializer['state_objects'], D.RETRY_UNAVAILABLE,
                        'accepted complete native owner ledger required before initialization')
            bootstrap = NativeBootstrap(
                fleet, inputs, artifacts.cid, grant_state_path,
                local_resumed=local_resumed,
                reserved_learner=reserved_learner,
                open_admission_record=open_admitted_record if open_admitted_learner else None,
            )
            from mesh.runtime.fleet_native_drain import NativeOwnerService
            service = NativeOwnerService(fleet, bootstrap, grant_state_path)
            resources = []
            async_ckpt_writers = []
            def close():
                try:
                    for _w in list(async_ckpt_writers):
                        try:
                            _w.close(timeout_s=30.0)
                        except Exception:
                            pass
                    async_ckpt_writers.clear()
                finally:
                    try:
                        service.close()
                    finally:
                        try:
                            close_inputs()
                        finally:
                            if resources:
                                resources[0].close()
                                resources.clear()
            def attach_spark():
                from mesh.runtime.fleet_native_cuda import CudaResources
                from mesh.runtime.owner_assignment import BlockAssignment
                from mesh.runtime.active_assignment import install_active_assignment
                if not non_owner_learner:
                    require(row.owner_eligible is True,D.REFUSED_CAPACITY)
                require(S.is_native_owner_layout(inputs.run_object),D.REFUSED_POLICY)
                snapshot = bootstrap.snapshot
                require(snapshot is not None, D.REFUSED_STATE)
                assignment = BlockAssignment.from_bytes(snapshot['assignment'])
                dynamic_composer_id = None
                if open_admitted_learner:
                    require(
                        assignment.binding == S.binding_of(inputs.run_object)
                        and artifacts.value['participant_id'] == '0' * 64
                        and bool(getattr(inputs, 'composer_ids', None)),
                        D.REFUSED_BINDING,
                    )
                    dynamic_composer_id = int(inputs.composer_ids[0])
                elif local_resumed or bootstrap.legacy_training_rejoin or reserved_learner:
                    require(
                        assignment.binding == S.binding_of(inputs.run_object)
                        and inputs.participant_id == artifacts.value['participant_id']
                        and artifacts.value['incarnation'] <= inputs.incarnation,
                        D.REFUSED_BINDING,
                    )
                else:
                    require(assignment.binding == S.binding_of(inputs.run_object) and
                        (inputs.participant_id, inputs.incarnation) ==
                        (artifacts.value['participant_id'], artifacts.value['incarnation']), D.REFUSED_BINDING)
                accepted.check_owner_assignment(
                    assignment,
                    participant_id=inputs.participant_id,
                    incarnation=inputs.incarnation,
                    composer_id=dynamic_composer_id,
                )
                # This is the original fully authenticated opening assignment,
                # not a modulus synthesized by the rank or launcher.
                install_active_assignment(assignment)
                from mesh.runtime.fleet_native_cuda import GIB
                cpu_only_shape = (
                    accepted.authority.context.shape_id == 'fine3_p2_e8_k2_d128_cpu'
                    and not S.is_production_launch_eligible(accepted.authority.context.shape_id)
                )
                allow_cpu = cpu_only_shape or (not S.is_production_launch_eligible(accepted.authority.context.shape_id))
                min_avail = 2 * GIB if allow_cpu else (32 * GIB if S.optimized_recipe_enabled(inputs.run_object) else 110 * GIB)
                resources.append(CudaResources(state_path,accepted.authority.context.execution_recipe_id,
                    inputs.run_object['timing']['T_coll'], min_available_bytes=min_avail,
                    allow_cpu=allow_cpu, force_cpu=cpu_only_shape))
                def allowed():
                    resources[0].check()
                    return bootstrap.permission()
                from contextlib import nullcontext as _nullcontext
                from mesh.runtime.async_checkpoint import pin_checkpoint_dir as _pin_ckpt
                _restore_pin = (
                    _pin_ckpt(restored_local_ckpt_dir)
                    if (local_resumed and restored_local_ckpt_dir is not None)
                    else _nullcontext()
                )
                with _restore_pin:
                    attached = accepted.attach_learner(stream=stream, assignment=assignment, permission=allowed,
                                                      schedule=live_schedule, rates=rates, bootstrap=bootstrap,
                                                      microbatch_rows=effective_mb_rows,
                                                      participant_id=inputs.participant_id,
                                                      incarnation=inputs.incarnation,
                                                      composer_id=dynamic_composer_id)
                    try:
                        if not non_owner_learner:
                            accepted.mount_owner(attached, assignment)
                        return attached
                    except BaseException:
                        attached.discard()
                        raise
            try:
                bind_inputs()
                bind_numerical()
            except BaseException:
                close()
                raise
            trunk_factory = None
            expert_factory = None
            checkpoint_factory = None
            if policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME:
                from mesh.control import trunk_authority as _ta
                from mesh.runtime.legacy_trunk_binding import (
                    _node_id_from_participant,
                    attach_legacy_trunk_adapter,
                )
                lth_policy = _ta.validate(inputs.run_object)
                if bool(lth_policy.get('expert_lane', False)) and lth_policy.get('expert_lane_config'):
                    from mesh.runtime.legacy_expert_profile import apply_expert_lane_env
                    apply_expert_lane_env(lth_policy['expert_lane_config'])
                node_key_path = volume_dir / 'node.key'
                join_token_path = volume_dir / 'join.token'
                journal_path = volume_dir / 'trunk_install_journal.jsonl'
                def trunk_factory(attached_backend):
                    from contextlib import nullcontext as _nullcontext
                    from mesh.runtime.async_checkpoint import pin_checkpoint_dir as _pin_ckpt
                    _pin_cm = (
                        _pin_ckpt(restored_local_ckpt_dir)
                        if (restored_trunk_ckpt is not None and restored_local_ckpt_dir is not None)
                        else _nullcontext()
                    )
                    with _pin_cm:
                        adapter = attach_legacy_trunk_adapter(
                            attached_backend,
                            backend='cuda',
                            run_object=inputs.run_object,
                            participant_id=inputs.participant_id,
                            incarnation=inputs.incarnation,
                            is_owner=(False if non_owner_learner else bool(row.owner_eligible)),
                            start=True,
                            install_journal_path=journal_path,
                            checkpoint_path=restored_trunk_ckpt,
                            node_key_path=node_key_path if node_key_path.is_file() else None,
                            join_token_path=join_token_path if join_token_path.is_file() else None,
                            learner_proof_provider=learner_proof_provider,
                            # sealed dist_mirrors only: the mirrors of the learner's own options are where it reads the signed mirror list
                            dist_bootstrap=__import__('mesh.participant.local_options', fromlist=['get']).get('blob_mirror_urls'),
                            published_blob_cache_dir=published_blob_cache_dir,
                        )
                    # checkpoint_factory saves trunk_learner_state.pt inside each new step_* dir.
                    adapter._checkpoint_path = None
                    return adapter
                if bool(lth_policy.get('expert_lane', False)):
                    from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard, attach_legacy_expert_adapter
                    _exp_seed = None
                    if node_key_path.is_file():
                        try:
                            from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair as _load_kp
                            _exp_seed, _ = _load_kp(node_key_path)
                        except Exception:
                            from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_own_en
                            if _dyn_own_en(inputs.run_object):
                                raise
                    def expert_factory(attached_backend):
                        _lseed = None
                        if learner_proof_provider is not None and node_key_path.is_file():
                            from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair
                            _lseed = load_ed25519_keypair(node_key_path)[0]
                        _owner_guard = None
                        from mesh.control import learner_tier as _LT
                        if _LT.is_enabled(inputs.run_object) and not non_owner_learner:
                            _v = _LT.HeadBackedLearnerVerifier(inputs.run_object)
                            _owner_guard = LearnerEvidenceGuard(_v)
                        return attach_legacy_expert_adapter(
                            attached_backend,
                            run_object=inputs.run_object,
                            node_id=_node_id_from_participant(inputs.participant_id),
                            start=True,
                            participant_id=inputs.participant_id,
                            incarnation=inputs.incarnation,
                            node_seed=_exp_seed,
                            learner_proof_provider=learner_proof_provider,
                            learner_seed=_lseed,
                            learner_participant_id=inputs.participant_id,
                            learner_incarnation=inputs.incarnation,
                            learner_evidence_guard=_owner_guard,
                            expert_state_dir=volume_dir,
                            published_blob_cache_dir=published_blob_cache_dir,
                        )
                ckpt_every_steps = 0 if checkpoint_free else int(lth_policy.get('checkpoint_every_steps', 0))
                ckpt_every_tokens = 0 if checkpoint_free else int(lth_policy.get('checkpoint_every_tokens', 0))
                ckpt_every_seconds = 0 if checkpoint_free else int(lth_policy.get('checkpoint_every_seconds', 0))
                ckpt_min_free_gib = 0 if checkpoint_free else int(lth_policy.get('checkpoint_min_free_gib', 60))
                if ckpt_every_steps > 0 or ckpt_every_tokens > 0 or ckpt_every_seconds > 0:
                    def checkpoint_factory(attached_backend, trunk_adapter):
                        import time as _time
                        from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter, keep_count_from_policy

                        writer = AsyncLocalCheckpointWriter(
                            root_dir=local_ckpt_root,
                            min_free_bytes=ckpt_min_free_gib << 30,
                            keep_count=keep_count_from_policy(lth_policy),
                        )
                        async_ckpt_writers.append(writer)
                        if trunk_adapter is not None:
                            trunk_adapter._async_checkpoint_writer = writer
                        last_ckpt = {
                            'step': int(accepted.counters['steps']),
                            'tokens': int(accepted.counters['productive_tokens']),
                            'mono': _time.monotonic(),
                        }

                        def _should_checkpoint(step: int, tokens: int) -> bool:
                            if step <= 0:
                                return False
                            if ckpt_every_steps > 0 and (step % ckpt_every_steps) == 0 and step > last_ckpt['step']:
                                return True
                            if ckpt_every_tokens > 0 and (tokens - last_ckpt['tokens']) >= ckpt_every_tokens:
                                return True
                            if ckpt_every_seconds > 0 and (_time.monotonic() - last_ckpt['mono']) >= ckpt_every_seconds:
                                return True
                            return False

                        def _on_step(step: int, tokens: int) -> None:
                            if not _should_checkpoint(int(step), int(tokens)):
                                return
                            if trunk_adapter is not None and hasattr(trunk_adapter, 'check_fold_health'):
                                trunk_adapter.check_fold_health(join_pending=True)
                            if not writer.begin(step=int(step), tokens=int(tokens)):
                                return
                            step_dir = local_ckpt_root / f'step_{int(step):06d}_{int(tokens)}'
                            trunk_state_dict = None
                            trunk_state_path = None
                            try:
                                try:
                                    import torch as _torch
                                    from mesh.runtime.host_memory_reclaim import reclaim_host_memory
                                    reclaim_host_memory(
                                        reason=f'pre_checkpoint_step_{int(step)}',
                                        torch_mod=_torch,
                                    )
                                except Exception:
                                    pass
                                bounded_snap = None
                                snap_fn = getattr(attached_backend.backend, 'capture_checkpoint_snapshot', None)
                                if callable(snap_fn):
                                    bounded_snap = snap_fn()
                                bundle = None
                                if bounded_snap is None:
                                    bundle = attached_backend.backend.checkpoint_to(
                                        step_dir,
                                        put_chunk=writer.enqueue_chunk,
                                        write_manifest=False,
                                        # learner-local ckpt_link_unchanged_banks only
                                        **(dict(chunk_linker=writer) if writer.link_unchanged_enabled() else {}),
                                    )
                                expert_expectations = {}
                                with attached_backend.backend._safe_point():
                                    bridge = attached_backend.backend.bindings.numerics.bridge
                                    for r_idx, rt in enumerate(bridge.coordinator.runtimes):
                                        for e_id in range(rt.n_experts):
                                            st = bridge.read_authoritative_state(
                                                runtime_index=r_idx, expert_id=e_id, force_checksum=False,
                                            )
                                            expert_expectations[f'{int(rt.layer_ordinal)}:{int(e_id)}'] = {
                                                'base_version': int(st.base_version),
                                                'scale_version': int(st.scale_version),
                                                'head_epoch': int(rt.head_epochs[e_id]),
                                                'checksum': str(st.checksum),
                                            }
                                try:
                                    import torch as _torch
                                    from mesh.runtime.host_memory_reclaim import (
                                        host_meminfo_summary as _host_meminfo_summary,
                                        reclaim_host_memory,
                                    )
                                    _avail = int(_host_meminfo_summary().get('mem_available_bytes', 0))
                                    if 0 < _avail < (16 << 30):
                                        reclaim_host_memory(
                                            reason=f'pre_trunk_snapshot_step_{int(step)}',
                                            torch_mod=_torch,
                                        )
                                except Exception:
                                    pass
                                if trunk_adapter is not None:
                                    from mesh.runtime.trunk_syncer.checkpoint import streaming_threshold_bytes
                                    trunk_est = (
                                        trunk_adapter.estimate_state_bytes()
                                        if hasattr(trunk_adapter, 'estimate_state_bytes')
                                        else 0
                                    )
                                    # Keep extra RAM bounded at p20: stream trunk state
                                    # directly one storage at a time when > threshold instead of cloning
                                    # all 7+ GiB into RAM simultaneously.
                                    if (
                                        trunk_est > streaming_threshold_bytes()
                                        and hasattr(trunk_adapter, 'save_checkpoint_streaming')
                                        and writer._nonblocking_mode()
                                    ):
                                        staged_trunk = local_ckpt_root / f'.trunk_stage_{int(step)}_{_os.getpid()}.pt'
                                        trunk_state_path = trunk_adapter.save_checkpoint_streaming(staged_trunk)
                                    else:
                                        trunk_state_dict = trunk_adapter.snapshot_state()
                                data_cursor = (
                                    stream.snapshot_cursor()
                                    if hasattr(stream, 'snapshot_cursor')
                                    else (stream.cursor_snapshot() if hasattr(stream, 'cursor_snapshot') else {})
                                )
                                if isinstance(data_cursor, dict) and data_cursor.get('remaining_parts') and hasattr(stream, '_stream'):
                                    inner_stream = stream._stream
                                    tile_cache = getattr(inner_stream, '_tile_raw_cache', None) or {}
                                    needed_visits = set()
                                    for entry in data_cursor.get('remaining_parts') or ():
                                        v = int(entry['visit'])
                                        needed_visits.add(v)
                                        needed_visits.add(v + 1)
                                    for v in sorted(needed_visits):
                                        raw = tile_cache.get(v)
                                        if raw is not None:
                                            writer.enqueue_chunk(f'resume_tile_{v}.u32', bytes(raw))
                                meta_payload = {
                                    'binding': S.binding_of(inputs.run_object),
                                    'steps': int(step),
                                    'tokens': int(tokens),
                                    'expert_expectations': expert_expectations,
                                    'trunk_versions': trunk_adapter.versions() if trunk_adapter is not None else {},
                                }
                                if bounded_snap is not None:
                                    writer.submit_snapshot(
                                        bounded_snap,
                                        meta_payload=meta_payload,
                                        data_cursor=data_cursor,
                                        trunk_state_dict=trunk_state_dict,
                                        trunk_state_path=trunk_state_path,
                                    )
                                elif callable(getattr(bundle, 'resolve', None)):
                                    # learner-local ckpt_deferred_hash_mib: the chunks are still being hashed
                                    writer.finish_pending(
                                        bundle,
                                        meta_payload=meta_payload,
                                        data_cursor=data_cursor,
                                        trunk_state_dict=trunk_state_dict,
                                        trunk_state_path=trunk_state_path,
                                    )
                                else:
                                    writer.finish(
                                        manifest_bytes=bundle.manifest,
                                        digest_hex=bundle.digest.hex(),
                                        meta_payload=meta_payload,
                                        data_cursor=data_cursor,
                                        trunk_state_dict=trunk_state_dict,
                                        trunk_state_path=trunk_state_path,
                                    )
                                last_ckpt['step'] = int(step)
                                last_ckpt['tokens'] = int(tokens)
                                last_ckpt['mono'] = _time.monotonic()
                            except Exception as exc:
                                try:
                                    if trunk_state_path is not None:
                                        Path(trunk_state_path).unlink(missing_ok=True)
                                except OSError:
                                    pass
                                writer.abort(f'capture_error:{type(exc).__name__}:{exc}', trunk_state_path=trunk_state_path)
                                if getattr(exc, 'fatal_protocol', False):
                                    raise
                        return _on_step
            return NativeMount(attach_spark,window,service.training,close,bootstrap=bootstrap,
                owner_service=service,numerical=numerical,val_gate=val_gate,
                trunk_adapter=trunk_factory,expert_adapter=expert_factory,checkpoint_hook=checkpoint_factory)
        from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
        from mesh.runtime.fleet_native_drain import NativeOwnerService
        from mesh.runtime.fleet_native_mlx import attach_learner, owner_export
        if non_owner_learner:
            require(desc.get('kind') == 'mlx-main-v1', D.REFUSED_BINDING,
                    'non-owner MLX learner requires a signed mlx-main-v1 export')
        else:
            require(desc.get('kind') == 'mlx-main-v2', D.RETRY_UNAVAILABLE,
                    'accepted full native MLX owner checkpoint required before initialization')
        bootstrap = NativeBootstrap(
            fleet, inputs, artifacts.cid, grant_state_path,
            local_resumed=local_resumed,
            reserved_learner=reserved_learner,
            open_admission_record=open_admitted_record if open_admitted_learner else None,
        )
        service = NativeOwnerService(fleet, bootstrap, grant_state_path)
        mlx_assignment_holder = {}
        async_ckpt_writers = []
        def attach_mlx():
            from copy import deepcopy as _deepcopy
            from mesh.participant.backends import mlx as _mlx_mod, mlx_state as _mlx_state
            from mesh.participant.backends.mlx_native.checkpoint import Record as _MlxRecord
            from mesh.runtime.active_assignment import install_active_assignment
            from mesh.runtime.fleet_native_host import assigned_owner_block, assigned_owner_slots
            from mesh.runtime.owner_assignment import BlockAssignment
            require(bootstrap.snapshot is not None, D.REFUSED_STATE)
            assignment = BlockAssignment.from_bytes(bootstrap.snapshot['assignment'])
            if non_owner_learner:
                require(
                    assignment.binding == S.binding_of(inputs.run_object)
                    and (inputs.participant_id, inputs.incarnation) not in assignment.composer_map
                    and (inputs.participant_id, 1) not in assignment.composer_map,
                    D.REFUSED_BINDING,
                )
                install_active_assignment(assignment)
                if open_admitted_learner:
                    require(bool(getattr(inputs, 'composer_ids', None)), D.REFUSED_CAPACITY)
                    non_owner_cid = int(inputs.composer_ids[0])
                else:
                    non_owner_cid = S.native_reserved_composer_id(inputs.run_object, inputs.participant_id)
                    require(non_owner_cid is not None, D.REFUSED_CAPACITY)
                mlx_assignment_holder['composer_id'] = int(non_owner_cid)
                mlx_assignment_holder['world_size'] = int(max(len(assignment.composer_map), S.native_composer_world_size(inputs.run_object), int(non_owner_cid) + 1))
                mlx_assignment_holder['owned_slots'] = set()
                original = None
            else:
                require(row.owner_eligible is True, D.REFUSED_CAPACITY)
                block = assigned_owner_block(assignment,
                    run=inputs.run_object, participant_id=inputs.participant_id, incarnation=inputs.incarnation)
                require(block == bootstrap.snapshot['block'], D.REFUSED_BINDING)
                install_active_assignment(assignment)
                lookup_inc = inputs.incarnation
                if (inputs.participant_id, lookup_inc) not in assignment.composer_map and (inputs.participant_id, 1) in assignment.composer_map:
                    lookup_inc = 1
                mlx_assignment_holder['composer_id'] = int(assignment.composer_map[(inputs.participant_id, lookup_inc)][0])
                mlx_assignment_holder['world_size'] = int(max(len(assignment.composer_map), S.native_composer_world_size(inputs.run_object)))
                mlx_assignment_holder['owned_slots'] = assigned_owner_slots(
                    assignment, run=inputs.run_object, participant_id=inputs.participant_id, incarnation=inputs.incarnation
                )
                original = owner_export(artifacts, block)
            attached = attach_learner(inputs=inputs, stream=stream, export=accepted, original=original,
                rates=live_schedule if live_schedule is not None else scheduled,
                bookkeeping=physical_bookkeeping if physical_bookkeeping is not None else bookkeep,
                require_mounts=fleet.require_mounts, accepted_class=name, bootstrap=bootstrap,
                open_admission_record=open_admitted_record if open_admitted_learner else None)
            if local_resumed and restored_local_ckpt_dir is not None:
                restore_fn = getattr(attached, 'restore_local_checkpoint', None)
                if callable(restore_fn):
                    from mesh.runtime.async_checkpoint import pin_checkpoint_dir as _pin_ckpt
                    with _pin_ckpt(restored_local_ckpt_dir):
                        restore_fn(restored_local_ckpt_dir)
                elif mlx_local_ckpt is not None:
                    ckpt_bin = _Path(mlx_local_ckpt['ckpt_dir']) / 'mlx_checkpoint.bin'
                    def _iter_records(path):
                        with path.open('rb') as fh:
                            while True:
                                hdr = fh.read(8)
                                if not hdr:
                                    break
                                nlen, plen = struct.unpack('<II', hdr)
                                rname = fh.read(nlen).decode('utf-8')
                                rpay = fh.read(plen)
                                yield _MlxRecord(rname, rpay)
                    session = attached._ensure_session()
                    from mesh.runtime import mlx_local_checkpoint as _mlx_local
                    if _mlx_local.read_manifest(mlx_local_ckpt['ckpt_dir']) is not None:
                        # chunked layout: every chunk is hashed against its name while it is read
                        _records, _expected_root = _mlx_local.open_records(
                            mlx_local_ckpt['ckpt_dir'], str(mlx_local_ckpt['digest_hex']), _MlxRecord)
                    else:
                        _records, _expected_root = (
                            _iter_records(ckpt_bin), bytes.fromhex(str(mlx_local_ckpt['digest_hex'])))
                    _mlx_state.restore_checkpoint(
                        session,
                        _records,
                        expected_root=_expected_root,
                        allow_updated_experts=True,
                    )
                    session.activate_rng()
                    attached._counters = dict(session.counters)
                    attached._bookkeeping = {n: _deepcopy(session.warm[n]) for n in _mlx_mod._EXTERNAL_WARM}
                    if getattr(session, 'schedule', None) is not None and type(session.schedule) is NativeSchedule:
                        attached.rates = session.schedule
            return attached
        def close():
            try:
                for _w in list(async_ckpt_writers):
                    try:
                        _w.close(timeout_s=30.0)
                    except Exception:
                        pass
                async_ckpt_writers.clear()
            finally:
                try:
                    service.close()
                finally:
                    close_inputs()
        try:
            bind_inputs()
            bind_numerical()
        except BaseException:
            close()
            raise
        trunk_factory = None
        expert_factory = None
        checkpoint_factory = None
        if policy_trunk == S.TRUNK_AUTHORITY_LEGACY_HOME:
            trunk_factory, expert_factory, checkpoint_factory = _build_mlx_legacy_hooks(
                run_object=inputs.run_object,
                participant_id=inputs.participant_id,
                incarnation=inputs.incarnation,
                is_owner=(False if non_owner_learner else bool(row.owner_eligible)),
                volume_dir=volume_dir,
                local_ckpt_root=local_ckpt_root,
                restored_trunk_ckpt=restored_trunk_ckpt,
                initial_step=int(initial_step),
                initial_tokens=int(initial_productive_tokens),
                stream=stream,
                async_ckpt_writers=async_ckpt_writers,
                mlx_assignment_holder=mlx_assignment_holder,
                learner_proof_provider=learner_proof_provider,
            )
        return NativeMount(attach_mlx, window, service.training, close,
                           bootstrap=bootstrap, owner_service=service, numerical=numerical,
                           val_gate=val_gate, trunk_adapter=trunk_factory,
                           expert_adapter=expert_factory, checkpoint_hook=checkpoint_factory)


def _build_mlx_legacy_hooks(
    *,
    run_object,
    participant_id,
    incarnation,
    is_owner,
    volume_dir,
    local_ckpt_root,
    restored_trunk_ckpt,
    initial_step,
    initial_tokens,
    stream,
    async_ckpt_writers,
    mlx_assignment_holder=None,
    learner_proof_provider=None,
):
    """Build identical legacy trunk, expert, and off-thread checkpoint factories for Mac/MLX learners (P1-10)."""
    import struct as _struct
    import time as _time
    from pathlib import Path as _Path
    from mesh.control import trunk_authority as _ta
    from mesh.runtime.legacy_trunk_binding import (
        _node_id_from_participant,
        attach_legacy_trunk_adapter,
    )

    lth_policy = _ta.validate(run_object)
    if bool(lth_policy.get('expert_lane', False)) and lth_policy.get('expert_lane_config'):
        from mesh.runtime.legacy_expert_profile import apply_expert_lane_env
        apply_expert_lane_env(lth_policy['expert_lane_config'])

    volume_dir = _Path(volume_dir)
    local_ckpt_root = _Path(local_ckpt_root)
    node_key_path = volume_dir / 'node.key'
    join_token_path = volume_dir / 'join.token'
    journal_path = volume_dir / 'trunk_install_journal.jsonl'

    def trunk_factory(attached_backend):
        adapter = attach_legacy_trunk_adapter(
            attached_backend,
            backend='mlx-metal',
            run_object=run_object,
            participant_id=participant_id,
            incarnation=incarnation,
            is_owner=bool(is_owner),
            start=True,
            install_journal_path=journal_path,
            checkpoint_path=restored_trunk_ckpt,
            node_key_path=node_key_path if node_key_path.is_file() else None,
            join_token_path=join_token_path if join_token_path.is_file() else None,
            learner_proof_provider=learner_proof_provider,
            # sealed dist_mirrors only: the mirrors of the learner's own options are where it reads the signed mirror list
            dist_bootstrap=__import__('mesh.participant.local_options', fromlist=['get']).get('blob_mirror_urls'),
            published_blob_cache_dir=(
                (volume_dir / 'published_blob_cache')
                if bool(lth_policy.get('checkpoint_free', False))
                else None
            ),
        )
        adapter._checkpoint_path = None
        return adapter

    expert_factory = None
    if bool(lth_policy.get('expert_lane', False)):
        from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard, attach_legacy_expert_adapter
        _mlx_exp_seed = None
        if node_key_path.is_file():
            try:
                from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair as _load_kp
                _mlx_exp_seed, _ = _load_kp(node_key_path)
            except Exception:
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_own_en
                if _dyn_own_en(run_object):
                    raise
        def expert_factory(attached_backend):
            _lseed = None
            if learner_proof_provider is not None and node_key_path.is_file():
                from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair
                _lseed = load_ed25519_keypair(node_key_path)[0]
            _owner_guard = None
            from mesh.control import learner_tier as _LT
            if _LT.is_enabled(run_object) and bool(is_owner):
                _v = _LT.HeadBackedLearnerVerifier(run_object)
                _owner_guard = LearnerEvidenceGuard(_v)
            if callable(getattr(attached_backend, 'attach_legacy_expert_adapter', None)):
                return attach_legacy_expert_adapter(
                    attached_backend,
                    run_object=run_object,
                    node_id=_node_id_from_participant(participant_id),
                    start=True,
                    participant_id=participant_id,
                    incarnation=incarnation,
                    node_seed=_mlx_exp_seed,
                    learner_proof_provider=learner_proof_provider,
                    learner_seed=_lseed,
                    learner_participant_id=participant_id,
                    learner_incarnation=incarnation,
                    learner_evidence_guard=_owner_guard,
                    expert_state_dir=volume_dir,
                    published_blob_cache_dir=(
                        (volume_dir / 'published_blob_cache')
                        if bool(lth_policy.get('checkpoint_free', False))
                        else None
                    ),
                )
            holder = mlx_assignment_holder or {}
            return attach_legacy_expert_adapter(
                attached_backend,
                run_object=run_object,
                backend='mlx-metal',
                composer_id=holder.get('composer_id'),
                node_id=_node_id_from_participant(participant_id),
                world_size=holder.get('world_size'),
                owned_slots=holder.get('owned_slots'),
                start=True,
                participant_id=participant_id,
                incarnation=incarnation,
                node_seed=_mlx_exp_seed,
                learner_proof_provider=learner_proof_provider,
                learner_seed=_lseed,
                learner_participant_id=participant_id,
                learner_incarnation=incarnation,
                learner_evidence_guard=_owner_guard,
                expert_state_dir=volume_dir,
                published_blob_cache_dir=(
                    (volume_dir / 'published_blob_cache')
                    if bool(lth_policy.get('checkpoint_free', False))
                    else None
                ),
            )

    checkpoint_factory = None
    _mlx_checkpoint_free = bool(lth_policy.get('checkpoint_free', False))
    ckpt_every_steps = 0 if _mlx_checkpoint_free else int(lth_policy.get('checkpoint_every_steps', 0))
    ckpt_every_tokens = 0 if _mlx_checkpoint_free else int(lth_policy.get('checkpoint_every_tokens', 0))
    ckpt_every_seconds = 0 if _mlx_checkpoint_free else int(lth_policy.get('checkpoint_every_seconds', 0))
    ckpt_min_free_gib = 0 if _mlx_checkpoint_free else int(lth_policy.get('checkpoint_min_free_gib', 60))
    if ckpt_every_steps > 0 or ckpt_every_tokens > 0 or ckpt_every_seconds > 0:
        def checkpoint_factory(attached_backend, trunk_adapter):
            from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter, keep_count_from_policy

            writer = AsyncLocalCheckpointWriter(
                root_dir=local_ckpt_root,
                min_free_bytes=ckpt_min_free_gib << 30,
                keep_count=keep_count_from_policy(lth_policy),
            )
            async_ckpt_writers.append(writer)
            if trunk_adapter is not None:
                trunk_adapter._async_checkpoint_writer = writer
            last_ckpt = {
                'step': int(initial_step),
                'tokens': int(initial_tokens),
                'mono': _time.monotonic(),
            }

            def _should_checkpoint(step: int, tokens: int) -> bool:
                if step <= 0:
                    return False
                if ckpt_every_steps > 0 and (step % ckpt_every_steps) == 0 and step > last_ckpt['step']:
                    return True
                if ckpt_every_tokens > 0 and (tokens - last_ckpt['tokens']) >= ckpt_every_tokens:
                    return True
                if ckpt_every_seconds > 0 and (_time.monotonic() - last_ckpt['mono']) >= ckpt_every_seconds:
                    return True
                return False

            def _on_step(step: int, tokens: int) -> None:
                if not _should_checkpoint(int(step), int(tokens)):
                    return
                if trunk_adapter is not None and hasattr(trunk_adapter, 'check_fold_health'):
                    trunk_adapter.check_fold_health(join_pending=True)
                if not writer.begin(step=int(step), tokens=int(tokens)):
                    return
                step_dir = local_ckpt_root / f'step_{int(step):06d}_{int(tokens)}'
                try:
                    try:
                        import torch as _torch
                        from mesh.runtime.host_memory_reclaim import reclaim_host_memory
                        reclaim_host_memory(
                            reason=f'pre_checkpoint_step_{int(step)}',
                            torch_mod=_torch,
                        )
                    except Exception:
                        pass
                    target = getattr(attached_backend, 'backend', attached_backend)
                    ckpt_fn = getattr(target, 'checkpoint_to', None)
                    capture_fn = getattr(attached_backend, 'capture_state', None)
                    manifest_bytes = b''
                    digest_hex = ''
                    expert_expectations = None
                    if callable(ckpt_fn):
                        try:
                            bundle = ckpt_fn(
                                step_dir,
                                put_chunk=writer.enqueue_chunk,
                                write_manifest=False,
                            )
                        except TypeError:
                            bundle = ckpt_fn(step_dir)
                        if bundle is not None:
                            manifest_bytes = bytes(getattr(bundle, 'manifest', b''))
                            raw_dig = getattr(bundle, 'digest', b'')
                            digest_hex = raw_dig.hex() if isinstance(raw_dig, (bytes, bytearray)) else str(raw_dig)
                    elif callable(capture_fn):
                        if __import__('mesh.participant.local_options', fromlist=['get']).get('ckpt_mlx_chunked'):
                            # learner-local: the same records, framed into content-addressed chunks
                            # that go through the writer's bounded queue one by one
                            from mesh.runtime.mlx_local_checkpoint import RecordChunker as _RecordChunker
                            _chunker = _RecordChunker(writer.enqueue_chunk)
                            receipt = capture_fn(_chunker)
                            manifest_bytes, digest_hex = _chunker.finish(receipt.root)
                        else:
                            buf = bytearray()
                            def _sink(rec):
                                nb = rec.name.encode('utf-8')
                                buf.extend(_struct.pack('<II', len(nb), len(rec.payload)))
                                buf.extend(nb)
                                buf.extend(rec.payload)
                            receipt = capture_fn(_sink)
                            digest_hex = receipt.root.hex()
                            writer.enqueue_chunk('mlx_checkpoint.bin', bytes(buf))
                        ensure_fn = getattr(attached_backend, '_ensure_session', None)
                        if callable(ensure_fn):
                            session = ensure_fn()
                            expert_expectations = {}
                            for (layer_idx, exp_id), meta_row in session.expert_metadata.items():
                                ident_d, csum = meta_row[0], meta_row[1]
                                expert_expectations[f'{int(layer_idx)}:{int(exp_id)}'] = {
                                    'base_version': int(ident_d.get('base_version', 0)),
                                    'scale_version': int(ident_d.get('scale_version', 0)),
                                    'head_epoch': int(ident_d.get('head_epoch', 0)),
                                    'checksum': str(csum),
                                }
                    try:
                        import torch as _torch
                        from mesh.runtime.host_memory_reclaim import reclaim_host_memory
                        reclaim_host_memory(
                            reason=f'pre_trunk_snapshot_step_{int(step)}',
                            torch_mod=_torch,
                        )
                    except Exception:
                        pass
                    trunk_state_dict = (
                        trunk_adapter.snapshot_state() if trunk_adapter is not None else None
                    )
                    data_cursor = (
                        stream.snapshot_cursor()
                        if hasattr(stream, 'snapshot_cursor')
                        else (stream.cursor_snapshot() if hasattr(stream, 'cursor_snapshot') else None)
                    )
                    if isinstance(data_cursor, dict) and data_cursor.get('remaining_parts') and hasattr(stream, '_stream'):
                        inner_stream = stream._stream
                        tile_cache = getattr(inner_stream, '_tile_raw_cache', None) or {}
                        needed_visits = set()
                        for entry in data_cursor.get('remaining_parts') or ():
                            v = int(entry['visit'])
                            needed_visits.add(v)
                            needed_visits.add(v + 1)
                        for v in sorted(needed_visits):
                            raw = tile_cache.get(v)
                            if raw is not None:
                                writer.enqueue_chunk(f'resume_tile_{v}.u32', bytes(raw))
                    meta_payload = {
                        'binding': S.binding_of(run_object),
                        'steps': int(step),
                        'tokens': int(tokens),
                        'trunk_versions': trunk_adapter.versions() if trunk_adapter is not None else {},
                        'backend': 'mlx-metal',
                    }
                    if expert_expectations is not None:
                        meta_payload['expert_expectations'] = expert_expectations
                    writer.finish(
                        manifest_bytes=manifest_bytes,
                        digest_hex=digest_hex,
                        meta_payload=meta_payload,
                        data_cursor=data_cursor if isinstance(data_cursor, dict) else {},
                        trunk_state_dict=trunk_state_dict,
                    )
                    last_ckpt['step'] = int(step)
                    last_ckpt['tokens'] = int(tokens)
                    last_ckpt['mono'] = _time.monotonic()
                except Exception as exc:
                    writer.abort(f'capture_error:{type(exc).__name__}:{exc}')
                    if getattr(exc, 'fatal_protocol', False):
                        raise
            return _on_step

    return trunk_factory, expert_factory, checkpoint_factory
