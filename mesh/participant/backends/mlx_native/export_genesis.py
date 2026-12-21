"""Step-zero MLX (mlx-main-v2) genesis export producer from canonical Spark step-zero state.

Converts the exact step-zero Spark model tensors, paired-ternary expert banks,
scales, LoRA adapters, router biases, and BlockInstallState owner share into a
bit-identical CanonicalExport + MLXPhysicalBookkeeping + mlx-main-v2 artifact
entry sharing the same signed common_recipe CID as spark-gb10-128.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace as _dc_replace
import os

import numpy as np
import torch

from mesh.control import schema as S
from mesh.participant.backends.checkpoint_interchange import mlx_to_spark_name
from mesh.participant.backends.mlx_model import CanonicalExport, DOCUMENT_RULE, export_descriptor
from mesh.participant.backends.mlx_native import frozen
from mesh.participant.backends.mlx_native.codec import CanonicalExpert, pair8_bytes
from mesh.participant.backends.mlx_native.optimizer import MainOptimizer
from mesh.participant.backends.mlx_native.qualify import build_mlx_optimizer_recipe
from mesh.runtime import fleet_native_bookkeeping, fleet_native_producer
from mesh.runtime.federated_relora_state import federated_expert_state_checksum
from mesh.runtime.fleet_formats.adapters import COMPONENTS, ExpertIdentity
from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, capture as capture_tensor, pack
from mesh.runtime.fleet_native_publish import NativeExportWriter
from mesh.wire import ids


def build_mlx_recipe_for_shape(
    shape_id: str,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
) -> dict:
    """Device-free canonical MainOptimizer recipe for an approved MLX shape."""
    cfg = frozen.config(shape_id)
    return build_mlx_optimizer_recipe(
        cfg,
        lr=float(lr),
        weight_decay=float(weight_decay),
        recipe_version='main-mlx-v1',
    )


def publish_mlx_export(
    *,
    writer: NativeExportWriter,
    model,
    runtimes: list,
    owner_run: dict,
    owner_state,
    shape_id: str,
    mlx_recipe: dict,
    common_recipe: dict,
    doc_source: dict,
    rates_desc: dict,
    participant_id: str,
    incarnation: int,
    accumulation: int = 1,
    optimized_recipe: bool = True,
    ordered_reductions: bool = False,
    sr_run_seed: int | None = None,
    join_transport: tuple = (),
) -> bytes:
    """Publish a bit-exact mlx-main-v2 export from the step-zero Spark model and runtimes.

    Device- and MLX-import-free (pure NumPy + PyTorch) so a Linux Spark host without
    `mlx` installed can emit the step-zero mlx-main-v2 export for a joining Mac learner
    without allocating Metal GPU memory.
    """
    cfg = frozen.config(shape_id)
    specs = frozen.parameter_specs(cfg)
    pattern = str(cfg['hybrid_override_pattern'])
    n_experts = int(cfg['n_routed_experts'])
    moe_layer_indices = [i for i, k in enumerate(pattern) if k == 'E']
    assert len(moe_layer_indices) == len(runtimes), (
        f'MoE layer count mismatch: MLX={len(moe_layer_indices)} vs Spark={len(runtimes)}'
    )

    # 1. Extract bit-exact FP32 non-expert trunk tensors and router betas from Spark model.
    spark_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tensors_by_name: dict[str, TensorBytes] = {}
    for mlx_name, spec in specs.items():
        if '.experts.' in mlx_name:
            continue
        spark_name = mlx_to_spark_name(mlx_name)
        if spark_name not in spark_state:
            raise KeyError(f'Spark state_dict missing {spark_name!r} (for MLX {mlx_name!r})')
        t = spark_state[spark_name].to(dtype=torch.float32).contiguous()
        assert tuple(t.shape) == spec.shape, f'shape mismatch for {mlx_name}: {tuple(t.shape)} vs {spec.shape}'
        tensors_by_name[mlx_name] = TensorBytes('float32', spec.shape, t.numpy().astype('<f4', copy=False).tobytes())

    for r_idx, layer_idx in enumerate(moe_layer_indices):
        r_name = f'layers.{layer_idx}.router_beta'
        beta_key = f'layers.{layer_idx}.router.qb_beta'
        if beta_key not in spark_state:
            beta_key = f'layers.{layer_idx}.router.expert_bias'
        beta_t = spark_state[beta_key].to(dtype=torch.float32).contiguous()
        assert tuple(beta_t.shape) == (n_experts,), f'router beta shape mismatch: {tuple(beta_t.shape)}'
        tensors_by_name[r_name] = TensorBytes('float32', (n_experts,), beta_t.numpy().astype('<f4', copy=False).tobytes())
    del spark_state

    # 2. Compute step-zero expert identities and checksums per layer without retaining
    #    all experts' int8/pair8 payloads in RAM (at fine3_p20_e96_k10_f7168, 1,920 experts
    #    would hold ~66 GiB in memory and OOM a 128 GiB host). Individual CanonicalExpert
    #    payloads are streamed one layer at a time inside _read_expert().
    identities: dict[tuple[int, int], ExpertIdentity] = {}
    checksums: dict[tuple[int, int], str] = {}
    binding = S.binding_of(owner_run)
    layer_to_ridx = {int(layer_idx): r_idx for r_idx, layer_idx in enumerate(moe_layer_indices)}

    for r_idx, layer_idx in enumerate(moe_layer_indices):
        rt = runtimes[r_idx]
        st = rt.state
        eids = torch.arange(n_experts, device=st.device, dtype=torch.long)
        up_all, dn_all = st.ternary_rows(eids)
        up_np = up_all.detach().cpu().to(torch.int8).contiguous().numpy()
        dn_np = dn_all.detach().cpu().to(torch.int8).contiguous().numpy()
        a_up_np = st.a_up.detach().cpu().to(torch.float32).contiguous().numpy()
        a_dn_np = st.a_dn.detach().cpu().to(torch.float32).contiguous().numpy()
        del up_all, dn_all

        for eid in range(n_experts):
            up_flat = torch.from_numpy(up_np[eid].reshape(-1))
            dn_flat = torch.from_numpy(dn_np[eid].reshape(-1))
            scales_t = torch.tensor([float(a_up_np[eid]), float(a_dn_np[eid])], dtype=torch.float32)
            digest = federated_expert_state_checksum(
                torch.cat((up_flat, dn_flat)),
                scales_t,
                torch.empty(0, dtype=torch.float32),
                scale_version=int(rt.scale_versions[eid]),
            )
            ident = ExpertIdentity(
                run_genesis_id=binding['run_genesis_id'],
                run_id=binding['run_id'],
                lineage_id=binding['lineage_id'],
                layer=int(layer_idx),
                expert=int(eid),
                base_version=int(rt.base_versions[eid]),
                scale_version=int(rt.scale_versions[eid]),
                head_epoch=int(rt.head_epochs[eid]),
                anchor_sequence=0,
            )
            key = (int(layer_idx), int(eid))
            identities[key] = ident
            checksums[key] = digest
        del up_np, dn_np, a_up_np, a_dn_np

    # 3. Build fresh zero MainOptimizer state in pure NumPy (matching step 0 bit-exact,
    #    zero MLX import and zero Metal GPU memory so Linux Sparks can run export_genesis).
    fresh_opt = MainOptimizer(mlx_recipe, specs, xp=np)
    dummy_params = {n: np.zeros(s.shape, dtype=np.float32) for n, s in specs.items()}
    fresh_opt_state = fresh_opt.fresh(dummy_params)
    # Match SparkBlockOwner's int64 adapter step counter dtype so MLXBlockOwner._bind passes bit-exact.
    for pname, st_row in fresh_opt_state.items():
        if '.experts.' in pname and 'step' in st_row:
            st_row['step'] = st_row['step'].astype(np.int64)
    del dummy_params

    def _array_to_tb(arr) -> TensorBytes:
        arr_np = np.asarray(arr)
        if arr_np.ndim > 0:
            arr_np = np.ascontiguousarray(arr_np)
        dt_map = {
            np.dtype('float32'): 'float32',
            np.dtype('float16'): 'float16',
            np.dtype('int8'): 'int8',
            np.dtype('int32'): 'int32',
            np.dtype('int64'): 'int64',
            np.dtype('uint32'): 'uint32',
            np.dtype('uint8'): 'uint8',
        }
        dt_name = dt_map[arr_np.dtype]
        spec = TensorSpec('opt', dt_name, tuple(arr_np.shape), tuple(f'axis{i}' for i in range(arr_np.ndim)))
        return capture_tensor(spec, arr_np, byteorder='little', layout='C')

    def _read_tensor(name: str) -> TensorBytes:
        return tensors_by_name[name]

    import os as _os
    import time as _time
    from concurrent.futures import ThreadPoolExecutor as _TPE

    _layer_cache: dict[str, object] = {'layer': None}

    def _load_layer_cache(layer_idx: int) -> None:
        _layer_cache.clear()
        _t_l = _time.monotonic()
        r_idx = layer_to_ridx[layer_idx]
        rt = runtimes[r_idx]
        st = rt.state
        eids = torch.arange(n_experts, device=st.device, dtype=torch.long)
        up_all, dn_all = st.ternary_rows(eids)
        up_np = up_all.detach().cpu().to(torch.int8).contiguous().numpy()
        dn_np = dn_all.detach().cpu().to(torch.int8).contiguous().numpy()
        a_up_np = st.a_up.detach().cpu().to(torch.float32).contiguous().numpy()
        a_dn_np = st.a_dn.detach().cpu().to(torch.float32).contiguous().numpy()
        del up_all, dn_all
        factors_all = {
            'up_A': rt.a_up.detach().cpu().to(torch.float32).contiguous().numpy(),
            'up_B': rt.b_up.detach().cpu().to(torch.float32).contiguous().numpy(),
            'dn_A': rt.a_dn.detach().cpu().to(torch.float32).contiguous().numpy(),
            'dn_B': rt.b_dn.detach().cpu().to(torch.float32).contiguous().numpy(),
        }
        workers = max(1, min(6, _os.cpu_count() or 1))
        if n_experts >= 16 and workers > 1:
            def _pack_one(eid: int) -> tuple[int, bytes, bytes]:
                return eid, pair8_bytes(up_np[eid].tobytes()), pair8_bytes(dn_np[eid].tobytes())
            pair8_up: dict[int, bytes] = {}
            pair8_dn: dict[int, bytes] = {}
            with _TPE(max_workers=workers, thread_name_prefix='mlx-export-p8') as pool:
                for eid, p_u, p_d in pool.map(_pack_one, range(n_experts)):
                    pair8_up[eid] = p_u
                    pair8_dn[eid] = p_d
        else:
            pair8_up = None
            pair8_dn = None
        _layer_cache.update(
            layer=layer_idx,
            up_np=up_np,
            dn_np=dn_np,
            a_up_np=a_up_np,
            a_dn_np=a_dn_np,
            factors_all=factors_all,
            pair8_up=pair8_up,
            pair8_dn=pair8_dn,
        )
        if n_experts >= 32:
            print(
                f'[mlx-export] layer {r_idx + 1}/{len(moe_layer_indices)} (idx={layer_idx}) '
                f'prepared {n_experts} experts in {_time.monotonic() - _t_l:.1f}s',
                flush=True,
            )

    def _read_expert(layer: int, expert: int) -> CanonicalExpert:
        li = int(layer)
        eid = int(expert)
        if _layer_cache.get('layer') != li:
            _load_layer_cache(li)
        up_np = _layer_cache['up_np']
        dn_np = _layer_cache['dn_np']
        a_up_np = _layer_cache['a_up_np']
        a_dn_np = _layer_cache['a_dn_np']
        factors_all = _layer_cache['factors_all']
        pair8_up = _layer_cache['pair8_up']
        pair8_dn = _layer_cache['pair8_dn']
        up_bytes = up_np[eid].tobytes()
        dn_bytes = dn_np[eid].tobytes()
        scales_np = np.asarray([float(a_up_np[eid]), float(a_dn_np[eid])], dtype='<f4')
        scales_tb = TensorBytes('float32', (2,), scales_np.tobytes())
        carry_tb = TensorBytes('float32', (0,), b'')
        codes_dict = {
            'up': TensorBytes('int8', tuple(up_np[eid].shape), up_bytes),
            'down': TensorBytes('int8', tuple(dn_np[eid].shape), dn_bytes),
        }
        if pair8_up is not None and pair8_dn is not None:
            pair8_dict = {'up': pair8_up.pop(eid), 'down': pair8_dn.pop(eid)}
        else:
            pair8_dict = {'up': pair8_bytes(up_bytes), 'down': pair8_bytes(dn_bytes)}
        fac_dict = {
            fname: TensorBytes(
                'float32',
                tuple(factors_all[fname][eid].shape),
                factors_all[fname][eid].astype('<f4', copy=False).tobytes(),
            )
            for fname in frozen.FACTORS
        }
        key = (li, eid)
        return CanonicalExpert(
            identity=identities[key],
            checksum=checksums[key],
            codes=codes_dict,
            pair8=pair8_dict,
            scales=scales_tb,
            factors=fac_dict,
            carry=carry_tb,
        )

    def _read_optimizer(req_specs, req_recipe):
        return fresh_opt_state

    # 4. Derive the exact MLXPhysicalBookkeeping (owner) or MLXLearnerBookkeeping (reserved non-owner)
    #    warm references and initial_digest (zero MLX import or device allocation).
    from mesh.wire import cbor as _cbor
    owner_block = owner_state.block if owner_state is not None else -1
    authority = ids.sha256(pack(dict(binding=binding, shape_id=shape_id, participant_id=participant_id, block=owner_block)))
    counters = dict(steps=0, productive_tokens=0, input_tokens=0)

    seed_u64 = int(sr_run_seed if sr_run_seed is not None else 42) & 0xFFFFFFFFFFFFFFFF
    rng_key_i32 = np.asarray([(seed_u64 >> 32) & 0xFFFFFFFF, seed_u64 & 0xFFFFFFFF], dtype='<u4').view('<i4')
    init_rng_bytes = pack((TensorBytes('int32', (2,), rng_key_i32.tobytes()),))

    mlx_owner_state = None
    if owner_state is not None:
        # Rebuild owner_state with explicit per-layer router_balancing tensors required by MLXBlockOwner.
        from mesh.runtime.fleet_formats import adapters as _A
        from mesh.runtime.promotion_adoption import BlockInstallState as _BIS
        block_slots = {(l, e) for b, l, e in owner_state.geometry.slots if b == owner_state.block}
        mlx_slots = {k: _A.slot_values(owner_state, *k) for k in block_slots}
        router_dict = {
            r_idx: tensors_by_name[f'layers.{layer_idx}.router_beta']
            for r_idx, layer_idx in enumerate(moe_layer_indices)
        }
        pub_lineage = next(raw for l, e, raw in owner_state._rows(owner_state.component('publication_lineage')) if l is None)
        cons_vec = next(raw for l, e, raw in owner_state._rows(owner_state.component('consumed_sequences')) if l is None)
        ev_vec = next(raw for l, e, raw in owner_state._rows(owner_state.component('evidence_watermarks')) if l is None)
        mlx_owner_state = _A.create_block(
            geometry=owner_state.geometry,
            block=owner_state.block,
            slots=mlx_slots,
            router_balancing=router_dict,
            publication_lineage=pub_lineage,
            consumed_vector=cons_vec,
            bookkeeping_vector=ev_vec,
            state_type=_BIS,
        )

        leaf_index = [0]

        def _upload_refs(value):
            if type(value) is TensorBytes:
                if not value.data:
                    return value
                name = str(leaf_index[0])
                leaf_index[0] += 1
                return ('mlx-owner-leaf-v1', name, value.dtype, value.shape)
            if type(value) is dict:
                return {k: _upload_refs(value[k]) for k in sorted(value, key=pack)}
            if type(value) in (tuple, list):
                return type(value)(_upload_refs(v) for v in value)
            return deepcopy(value)

        def _to_native_refs(value):
            if type(value) is tuple and len(value) == 4 and value[0] == 'mlx-owner-leaf-v1':
                return ('native-array-ref-v1', 'owner/' + value[1], value[2], value[3])
            if type(value) is dict:
                return {k: _to_native_refs(v) for k, v in value.items()}
            if type(value) in (list, tuple):
                return type(value)(_to_native_refs(v) for v in value)
            return deepcopy(value)

        owner_tree = _upload_refs({k: _A.slot_values(mlx_owner_state, *k) for k in block_slots})
        phys_warm = dict(
            outer_momentum={k: _to_native_refs(v['outer_momentum']) for k, v in owner_tree.items()},
            fold_cadence={k: _to_native_refs(v['fold_cadence']) for k, v in owner_tree.items()},
            restart_book=dict(
                rng=init_rng_bytes,
                owner={k: _to_native_refs(v['restart_book']) for k, v in owner_tree.items()},
            ),
            publication_lineage=pub_lineage,
            consumed_sequences=cons_vec,
            evidence_watermarks=ev_vec,
        )
        bookkeeping_desc = dict(
            v=1,
            kind=fleet_native_bookkeeping.KIND,
            binding=S.binding_of(owner_run),
            block=mlx_owner_state.block,
            initial_digest=ids.sha256(pack(phys_warm)),
        )
    else:
        pub_lineage = _cbor.encode(dict(**binding, block=0, head_digest=bytes(32), term=0, fold_seq=0))
        cons_vec = _cbor.encode([])
        ev_vec = _cbor.encode([])
        phys_warm = dict(
            outer_momentum={},
            fold_cadence={},
            restart_book=dict(rng=init_rng_bytes, owner={}),
            publication_lineage=pub_lineage,
            consumed_sequences=cons_vec,
            evidence_watermarks=ev_vec,
        )
        bookkeeping_desc = dict(
            v=1,
            kind=fleet_native_bookkeeping.KIND_LEARNER,
            binding=S.binding_of(owner_run),
            initial_digest=ids.sha256(pack(phys_warm)),
        )

    final_warm = {c: {} for c in COMPONENTS}
    final_warm['fp32_masters'] = {n: 'param/' + n for n in specs}
    final_warm['adapter_weights'] = {n: 'param/' + n for n in specs if '.experts.' in n}
    final_warm['optimizer_moments'] = {
        n: {
            k: tuple(f'optim/{n}/{k}/{i}' for i in range(len(v))) if type(v) is tuple else f'optim/{n}/{k}'
            for k, v in st_row.items() if k != 'step'
        }
        for n, st_row in fresh_opt_state.items()
    }
    final_warm['optimizer_steps'] = {n: 'optim/' + n + '/step' for n in fresh_opt_state}
    final_warm['adapter_optimizer'] = {
        n: final_warm['optimizer_moments'][n] for n in specs if '.experts.' in n
    }
    final_warm['router_balancing'] = {i: 'router/' + str(i) for i in moe_layer_indices}
    final_warm.update(phys_warm)

    desc = export_descriptor(
        authority=authority,
        recipe=mlx_recipe,
        identities=identities,
        checksums=checksums,
        warm=final_warm,
        counters=counters,
        document_rule=DOCUMENT_RULE,
        accumulation=int(accumulation),
        shape=shape_id,
        optimized_recipe=bool(optimized_recipe),
        ordered_reductions=bool(ordered_reductions),
    )
    expected_digest = ids.sha256(pack(desc))
    canonical_export = CanonicalExport(
        authority=authority,
        recipe=mlx_recipe,
        identities=identities,
        checksums=checksums,
        warm=final_warm,
        counters=counters,
        document_rule=DOCUMENT_RULE,
        expected_digest=expected_digest,
        read_tensor=_read_tensor,
        read_expert=_read_expert,
        read_optimizer=_read_optimizer,
        accumulation=int(accumulation),
        shape=shape_id,
        optimized_recipe=bool(optimized_recipe),
        ordered_reductions=bool(ordered_reductions),
    )
    descriptor = fleet_native_producer.mlx(
        writer,
        export=canonical_export,
        documents=doc_source,
        rates=rates_desc,
        bookkeeping=bookkeeping_desc,
        capture_array=_array_to_tb,
        common_recipe=common_recipe,
        owner_state=mlx_owner_state,
        run=owner_run,
        join_transport=tuple(join_transport),
    )
    _layer_cache.clear()
    root_cid = writer.finish(
        run=owner_run,
        participant_id=participant_id,
        incarnation=int(incarnation),
        capacity_class='m5max-128',
        descriptor=descriptor,
    )
    del fresh_opt_state
    return root_cid
