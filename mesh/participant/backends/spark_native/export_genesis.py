"""Offline Spark GB10 CUDA genesis export producer for spark-main-v2 + cold FAA v0.

Constructs real fine3_p12_e64_k6_f14080 (optimized_recipe=True) CUDA bindings,
captures authentic step-zero Spark checkpoints and BlockInstallState owner
exports through fleet_native_producer.spark(), derives cold indexer/router FAA
seeds through native_faa_seed.stage(), and writes a content-addressed object
directory plus native-export-inventory.cbor for the offline ceremony.

No signing keys, control-plane bypasses, or test shortcuts live here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

from mesh.control import schema as S
from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
from mesh.data.tiles import (
    CorpusManifest,
    CorpusMember,
    CorpusMemberTable,
    author_document_source,
)
from mesh.runtime import fleet_native_producer, fleet_native_recipe, native_faa_seed
from mesh.runtime.fleet_formats.tensors import TensorSpec, pack
from mesh.runtime.fleet_native_owner import NativeOwnerLedger, SparkBlockOwner
from mesh.runtime.fleet_native_publish import directory_writer
from mesh.runtime.fleet_native_schedule import NativeSchedule, config as schedule_config
from mesh.runtime.owner_assignment import BlockGeometry
from mesh.wire import cbor, ids


def build_document_source(
    *,
    binding: dict,
    manifest: CorpusManifest,
    member_table: CorpusMemberTable,
    members: list[CorpusMember],
) -> dict:
    """Construct a valid S.DOCUMENT_SOURCE covering every sealed corpus member."""
    member_table.bind(manifest, dict(S.binding_of(binding), corpus_manifest_cid=manifest.cid), seq_len=4096)
    verified_cids = member_table.validate_files(members)
    documents = []
    cursor = 0
    for idx, (cid, sealed) in enumerate(zip(verified_cids, member_table.body['members'], strict=True)):
        count = int(sealed['n_tokens'])
        documents.append(
            dict(
                document_id=f'doc-{idx}-{sealed["name"]}',
                token_start=cursor,
                token_count=count,
                member_cid=cid,
            )
        )
        cursor += count
    deps = ids.cid(S.dependency_vector_bytes(sorted([
        dict(cid=manifest.cid, record='corpus-manifest'),
        dict(cid=member_table.cid, record='corpus-member-table'),
    ], key=lambda row: row['cid'])))
    return author_document_source(
        binding,
        manifest=manifest,
        member_table=member_table,
        members=members,
        documents=documents,
        source_generation=1,
        source_revision=1,
        dependencies=deps,
    )


def build_cold_schedule_descriptor(
    *,
    run: dict,
    capacity_class: str = 'spark-gb10-128',
    warmup: int = 2000,
    join_ramp_steps: int | None = None,
    multipliers: dict[str, float] | None = None,
) -> dict:
    """Build a cold step-zero NativeSchedule descriptor for spark-gb10-128 or m5max-128."""
    from mesh.control import native_lr_schedule as _nls
    run_schedule = _nls.optional(run)
    if run_schedule is not None:
        params = _nls.to_runtime_params(run_schedule)
        mults = dict(params['multipliers']) if multipliers is None else dict(multipliers)
        jrs = int(params['join_ramp_steps']) if join_ramp_steps is None else int(join_ramp_steps)
    else:
        mults = {'base': 1.0} if multipliers is None else dict(multipliers)
        jrs = 0 if join_ramp_steps is None else int(join_ramp_steps)
    cfg = schedule_config(
        warmup=warmup,
        warmup_anchor_step=0,
        start_step=0,
        join_ramp_steps=jrs,
        multipliers=mults,
        run_schedule=run_schedule,
    )
    state = dict(
        clock=dict(
            _max_seen=None,
            _returned_max=0,
            _returned_provisional=False,
            _per_step={},
            _available={},
            _fallback_warnings=0,
        ),
        committed=None,
        latch=dict(
            _pairs={},
            _supported=True,
            _per_step={},
            _last_step=0,
            _fallback_warnings=0,
        ),
        cached={},
    )
    desc = dict(
        v=1,
        kind='native-main-lambda-schedule-v1',
        binding=S.binding_of(run),
        capacity_class=capacity_class,
        recipe_cid=run['model']['recipe_cid'],
        config=cfg,
        state=state,
    )
    NativeSchedule(desc, run=run, capacity_class=capacity_class)
    return desc


def export_spark_genesis(
    *,
    run_binding: dict,
    shape_id: str,
    total_blocks: int,
    participants: list[dict],
    reserved_participants: list[dict] | None = None,
    manifest: CorpusManifest | None = None,
    member_table: CorpusMemberTable | None = None,
    corpus_members: list[CorpusMember] = (),
    canon_manifest_path: str | Path | None = None,
    objects_dir: Path,
    work_dir: Path,
    accumulation: int = 1,
    optimized_recipe: bool = True,
    ordered_reductions: bool = False,
    join_transport: str = '',
    seed: int = 42,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    native_lr_schedule: dict | None = None,
    emit_class_templates: bool = False,
    class_template_classes: list[str] | None = None,
    accumulation_by_class: dict[str, int] | None = None,
    owner_host_genesis_bank_dir: str | Path | None = None,
    from_backbone_checkpoint: str | Path | None = None,
) -> dict:
    """Export real CUDA spark-main-v2 checkpoints + cold FAA seeds for all declared owners.

    ``owner_host_genesis_bank_dir`` (trusted owner hosts): also write the experts' first versions,
    as every export of this call holds them, as a genesis bank for the owner slots
    (mesh/runtime/expert_owner_host_genesis.py) and return its digest for the launch tool to seal."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ['MESH_ACT_CHECKPOINT'] = '1'
    os.environ['MESH_HEAD_DXLT384'] = '0'
    os.environ['MSA_FORCE_TORCH'] = '0'
    os.environ['MESH_MSA_SM120_QSTAT'] = '1'
    os.environ['FMHA_SM120_QSTAT_IMPL'] = 'triton'
    os.environ['MESH_OFFLOAD_FP4_CACHE_SOURCE'] = '0'
    os.environ['MESH_DOCMASK'] = '1'

    import torch
    import torch.distributed as dist
    from mesh.backends.spark_gb10 import (
        BackendContext,
        BridgeNumerics,
        CheckpointAuthority,
        ExpertExpectation,
    )
    from mesh.backends.spark_gb10 import checkpoint as spark_ckpt
    from mesh.backends.spark_gb10.recipes import SPARK_FLEX_RECIPE, configure as configure_spark_recipe
    from mesh.backends.spark_gb10.tuned import build_model, native_fine3_bindings
    from mesh.backends.sr_seed import sr_run_seed_from_genesis
    from mesh.model.federated_relora import (
        FederatedReLoRAAdamW,
        FederatedReLoRAConfig,
        FederatedReLoRACoordinator,
        FederatedReLoRALayerRuntime,
    )
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge, _reanchor_lag_limit
    from mesh.model.moe_offload import OffloadedExpertState
    from mesh.optim.muon import HybridMuonAdamW, build_muon_parameter_plan
    from mesh.participant.backends.spark_native.optimized_recipe import shape_config
    from mesh.participant.backends.spark_native.qualify import _make_paired_ternary
    from mesh.runtime import indexer_faa, router_faa
    from mesh.runtime.fleet_formats import adapters as FA
    from mesh.runtime.fleet_native_shape import descriptor as shape_descriptor
    from mesh.runtime.fleet_native_spark_policy import descriptor as fold_policy_descriptor

    import sys
    from mesh.control import native_lr_schedule as _nls
    validated_lr_schedule = (
        _nls.validate_config(dict(native_lr_schedule)) if native_lr_schedule is not None else None
    )
    if validated_lr_schedule is not None:
        lr = float(_nls.to_runtime_params(validated_lr_schedule)['peak_lr'])
    import sys
    configure_spark_recipe(SPARK_FLEX_RECIPE)
    use_cpu = (shape_id == 'fine3_p2_e8_k2_d128_cpu' or not torch.cuda.is_available()) and (not S.is_production_launch_eligible(shape_id))
    device = 'cpu' if use_cpu else 'cuda:0'
    gen_dev = 'cpu' if use_cpu else 'cuda'
    if not use_cpu:
        if torch.cuda.device_count() < 1 or torch.cuda.get_device_capability(0) != (12, 1):
            raise RuntimeError('Spark GB10 CUDA capability (12, 1) required for genesis export')
        torch.cuda.set_device(0)

    cfg = shape_config(shape_id)
    layers = cfg.hybrid_override_pattern.count('E')
    experts = int(cfg.n_routed_experts)
    moe_inter = int(cfg.moe_intermediate_size)
    moe_latent = int(cfg.moe_latent_dim or cfg.d_model)
    slots = tuple(
        sorted(((l * experts + e) % total_blocks, l, e) for l in range(layers) for e in range(experts))
    )
    block_geometry = BlockGeometry(slots, 1, 2)
    reserved_sorted = sorted(
        list(reserved_participants or ()),
        key=lambda r: str(r['participant_id']),
    )
    owner_base = (max(int(p['block']) for p in participants) + 1) if participants else 0
    template_composer_id = owner_base + len(reserved_sorted)
    world_size = max(len(participants), owner_base) + len(reserved_sorted)
    if world_size == 0:
        world_size = max(1, int(total_blocks))

    from mesh.runtime.active_assignment import install_active_assignment
    from mesh.runtime.owner_assignment import BlockAssignment
    active_by_block = {int(p['block']): p for p in participants}
    own_rows = []
    for b in range(total_blocks):
        if b in active_by_block:
            p = active_by_block[b]
            own_rows.append(
                dict(
                    v=1,
                    block=b,
                    holder_pid=p['participant_id'],
                    holder_inc=int(p.get('incarnation', 1)),
                    term=1,
                    state='ACTIVE',
                    replicas=[],
                )
            )
        else:
            own_rows.append(
                dict(
                    v=1,
                    block=b,
                    holder_pid='',
                    holder_inc=0,
                    term=1,
                    state='FROZEN',
                    replicas=[],
                    reason='no-capacity',
                )
            )
    composers = {
        (p['participant_id'], int(p.get('incarnation', 1))): (int(p.get('composer_id', i)),)
        for i, p in enumerate(participants)
    }
    genesis_assignment = BlockAssignment.create(
        binding=S.binding_of(run_binding),
        revision=1,
        geometry=block_geometry,
        own_rows=own_rows,
        composers=composers,
    )
    install_active_assignment(genesis_assignment)

    relora_cfg = FederatedReLoRAConfig(
        rank=32,
        alpha=32.0,
        beta1=0.9,
        beta2=0.95,
        adapter_weight_decay=0.0,
        restart_every_folds=0,
        merge_rule='owner_full_control_variate',
        persistent_heads=True,
        fleet_update_optimizer='linear',
        canonical_carry_rank=0,
        restart_every_tokens=0,
        fold_every_tokens=0,
        reanchor_tokens=0,
    )
    from mesh.runtime.legacy_expert_profile import apply_expert_lane_env, signed_expert_lane_config
    apply_expert_lane_env(signed_expert_lane_config())

    shape_raw = pack(shape_descriptor(shape_id, optimized_recipe=optimized_recipe))
    shape_cid = ids.cid(shape_raw)

    created_pg = False
    if not dist.is_initialized():
        gloo_path = work_dir / f'gloo_export_{os.getpid()}_{time.time_ns()}'
        work_dir.mkdir(parents=True, exist_ok=True)
        os.environ['GLOO_SOCKET_IFNAME'] = 'lo0' if sys.platform == 'darwin' else 'lo'
        dist.init_process_group('gloo', init_method=gloo_path.as_uri(), rank=0, world_size=1)
        created_pg = True

    objects_dir = Path(objects_dir)
    objects_dir.mkdir(parents=True, exist_ok=True)
    if manifest is not None and member_table is not None:
        doc_source = build_document_source(
            binding=run_binding,
            manifest=manifest,
            member_table=member_table,
            members=corpus_members,
        )
    elif canon_manifest_path is not None:
        raw_cm = Path(canon_manifest_path).read_bytes()
        doc_source = dict(
            kind='canon_corpus',
            **S.binding_of(run_binding),
            manifest_cid=ids.cid(raw_cm),
            manifest_digest=ids.sha256(raw_cm),
        )
    else:
        raise ValueError('export_spark_genesis requires either (manifest, member_table) or canon_manifest_path')
    sr_seed = sr_run_seed_from_genesis(run_binding['run_genesis_id'])

    # Build deterministic base 2-bit banks per participant using identical CUDA RNG seed
    # so every participant produces identical bank CIDs without holding 44 GB of int8 on CPU.
    entries = []
    class_template_entries = []
    common_recipe = None
    common_recipe_raw = None
    recipe_cid = None
    spark0_export_raw = None
    spark0_export_cid = None

    from mesh.runtime.fleet_native_registry import TEMPLATE_PARTICIPANT_ID, TEMPLATE_INCARNATION
    template_items = []
    if emit_class_templates or class_template_classes:
        tpl_classes = list(class_template_classes) if class_template_classes else ['spark-gb10-128', 'm5max-128']
        for cls_name in sorted(set(tpl_classes)):
            template_items.append(
                dict(
                    name=f'template-{cls_name}',
                    participant_id=TEMPLATE_PARTICIPANT_ID,
                    incarnation=TEMPLATE_INCARNATION,
                    capacity_class=cls_name,
                    _is_reserved=True,
                    _is_template=True,
                    block=-1,
                    composer_id=template_composer_id,
                )
            )

    export_items = [
        dict(part, _is_reserved=False, _is_template=False)
        for part in participants
    ] + [
        dict(
            rpart,
            _is_reserved=True,
            _is_template=False,
            block=-1,
            composer_id=int(rpart.get('composer_id', owner_base + r_idx)),
        )
        for r_idx, rpart in enumerate(reserved_sorted)
    ] + template_items

    restore_trunk: dict | None = None
    restore_experts: dict | None = None
    restore_manifest: dict | None = None
    if from_backbone_checkpoint is not None:
        from mesh.runtime.backbone_checkpoint import load_checkpoint_tensors_for_restore
        restore_trunk, restore_experts, restore_manifest = load_checkpoint_tensors_for_restore(
            Path(from_backbone_checkpoint),
            expected_shape_id=shape_id,
        )
        print(
            f'[export] restoring step-0 state from verified backbone checkpoint '
            f'{Path(from_backbone_checkpoint)} (manifest_sha256={restore_manifest["manifest_sha256"][:16]})',
            flush=True,
        )

    owner_host_bank = None
    if owner_host_genesis_bank_dir:
        from mesh.runtime.expert_owner_host_genesis import BankWriter
        owner_host_bank = BankWriter(
            Path(owner_host_genesis_bank_dir),
            shape=dict(layers=layers, experts=experts, inter=moe_inter, d_in=moe_latent),
            # the adapter product scale of the recipe this export seals for the learners
            adapter=dict(rank=int(relora_cfg.rank), alpha=float(relora_cfg.alpha), scaling=str(relora_cfg.adapter_scaling)),
        )
        if not export_items:
            raise RuntimeError('a genesis bank for owner hosts needs at least one export (a participant or a class template)')
    try:
        for idx, part in enumerate(export_items):
            is_reserved = bool(part['_is_reserved'])
            pid = part['participant_id']
            inc = int(part.get('incarnation', 1))
            block = None if is_reserved else int(part['block'])
            composer_id = int(part.get('composer_id', idx))
            item_world_size = max(world_size, composer_id + 1) if part.get('_is_template') else world_size
            part_class = str(part.get('capacity_class') or 'spark-gb10-128')
            part_accum = (
                int(accumulation_by_class[part_class])
                if isinstance(accumulation_by_class, dict) and part_class in accumulation_by_class
                else int(accumulation)
            )
            t0 = time.monotonic()
            role_label = 'reserved' if is_reserved else f'block={block}'
            print(f'[export] building step-0 export for {part.get("name", pid[:12])} composer={composer_id} {role_label} ...', flush=True)

            owned_slots = set() if is_reserved else {(l, e) for b, l, e in slots if b == block}
            torch.manual_seed(seed)
            if not use_cpu:
                torch.cuda.manual_seed_all(seed)
            exp_gen = torch.Generator(device=gen_dev).manual_seed(seed + 7919)

            runtimes = []
            for ordinal in range(layers):
                if restore_experts is not None:
                    up = torch.stack(
                        [restore_experts[(ordinal, _e)][0] for _e in range(experts)], dim=0
                    ).to(device=gen_dev, dtype=torch.int8).contiguous()
                    down = torch.stack(
                        [restore_experts[(ordinal, _e)][1] for _e in range(experts)], dim=0
                    ).to(device=gen_dev, dtype=torch.int8).contiguous()
                    a_up = torch.tensor(
                        [restore_experts[(ordinal, _e)][2] for _e in range(experts)],
                        device=gen_dev,
                        dtype=torch.float32,
                    )
                    a_dn = torch.tensor(
                        [restore_experts[(ordinal, _e)][3] for _e in range(experts)],
                        device=gen_dev,
                        dtype=torch.float32,
                    )
                else:
                    up = _make_paired_ternary(experts, moe_inter, moe_latent, exp_gen, device=gen_dev)
                    down = _make_paired_ternary(experts, moe_latent, moe_inter, exp_gen, device=gen_dev)
                    a_up = torch.full((experts,), 1.0 / 64.0, device=gen_dev, dtype=torch.float32)
                    a_dn = torch.full((experts,), 1.0 / 32.0, device=gen_dev, dtype=torch.float32)
                owned_e = sorted(e for l, e in owned_slots if l == ordinal)
                if owner_host_bank is not None and idx == 0:
                    # every export item draws the same experts (one seed): the first one fills the bank
                    for _e in range(experts):
                        owner_host_bank.add(ordinal, _e, up[_e].detach().cpu(), down[_e].detach().cpu(),
                                            float(a_up[_e]), float(a_dn[_e]))
                masters_up = {e: (up[e].to(torch.float32) * a_up[e]).detach().cpu().clone() for e in owned_e}
                masters_dn = {e: (down[e].to(torch.float32) * a_dn[e]).detach().cpu().clone() for e in owned_e}
                state = OffloadedExpertState(
                    layer_key=f'moe{ordinal}',
                    expert_ids=list(range(experts)),
                    n_routed_experts=experts,
                    t_up=up,
                    t_dn=down,
                    a_up=a_up,
                    a_dn=a_dn,
                    masters_up=masters_up,
                    masters_dn=masters_dn,
                    train_wgrads=False,
                    owned_lids=set(owned_e),
                    need_step_buffers=False,
                )
                rt = FederatedReLoRALayerRuntime(
                    state=state,
                    layer_ordinal=ordinal,
                    composer_id=composer_id,
                    world_size=item_world_size,
                    config=relora_cfg,
                )
                if not use_cpu:
                    state.compact_fp4_source()
                    state._fp4_cache = state._fp4_cutlass_cache = None
                del up, down
                runtimes.append(rt)
                if (ordinal + 1) % 5 == 0 or (ordinal + 1) == layers:
                    print(
                        f'[export] {part.get("name", pid[:12])} runtime layer {ordinal+1}/{layers} ({time.monotonic()-t0:.1f}s)',
                        flush=True,
                    )
            del state, rt
            if not use_cpu:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            print(f'[export] {part.get("name", pid[:12])} runtimes built in {time.monotonic()-t0:.1f}s', flush=True)

            adapter_opt = FederatedReLoRAAdamW(runtimes, relora_cfg)
            coordinator = FederatedReLoRACoordinator(runtimes, adapter_opt, composer_id=composer_id, world_size=item_world_size)
            bridge = FederatedReLoRAAsyncBridge(coordinator, run_id=run_binding['run_id'], membership_epoch=0)
            model = build_model(
                config=cfg,
                runtimes=runtimes,
                device=device,
                recipe_id=SPARK_FLEX_RECIPE,
                optimized_recipe=optimized_recipe,
            )
            if cfg.tie_word_embeddings:
                from mesh.backends.spark_gb10.learner.fine3_runtime import initialize_tied_head
                initialize_tied_head(model)
            if restore_trunk is not None:
                sd_live = model.state_dict()
                missing_keys = [k for k in restore_trunk if k not in sd_live]
                if missing_keys:
                    raise RuntimeError(
                        f'backbone checkpoint trunk keys absent from Fine3Model: {missing_keys[:8]}'
                    )
                with torch.no_grad():
                    for k, val in restore_trunk.items():
                        dst_t = sd_live[k]
                        if tuple(dst_t.shape) != tuple(val.shape):
                            raise RuntimeError(
                                f'backbone checkpoint shape mismatch for {k}: {tuple(val.shape)} != {tuple(dst_t.shape)}'
                            )
                        dst_t.copy_(val.to(device=dst_t.device, dtype=dst_t.dtype))

            named_params = dict(model.named_parameters())
            adapter_ids = {id(p) for r in runtimes for p in r.parameters}
            decay_names = [n for n, p in named_params.items() if id(p) not in adapter_ids and p.ndim >= 2]
            nodecay_names = [n for n, p in named_params.items() if id(p) not in adapter_ids and p.ndim < 2]
            plan_cfg = dict(scope='hidden', head_group_size=1, routed_expert_output_adamw=False)
            built_plan = build_muon_parameter_plan(
                model,
                **plan_cfg,
                attention_modules=(
                    'mesh.model.attention',
                    'mesh.backends.spark_gb10.graph.attention',
                    'mesh.participant.backends.spark_native.graph.attention',
                ),
            )
            from dataclasses import replace as _dc_replace
            built_plan = _dc_replace(
                built_plan,
                specs=tuple(s for s in built_plan.specs if id(s.parameter) not in adapter_ids),
            )
            muon_options = dict(
                lr=float(lr),
                adamw_backend='torch',
                adamw_betas=(0.9, 0.999),
                adamw_eps=1e-8,
                muon_lr_multiplier=1.0,
                muon_routed_expert_lr_multiplier=1.0,
                muon_momentum=0.95,
                muon_nesterov=True,
                muon_ns_steps=5,
                muon_variant='scaled_muon',
                muon_beta2=0.95,
                muon_eps=1e-10,
                muon_momentum_dtype='int8',
                muon_state_block_size=2048,
                muon_max_batch_elements=32 * 1024 * 1024,
                muon_telemetry_every=0,
                muon_ns_dtype='bf16',
                muon_grad_momentum_dtype='bf16',
            )
            trunk_groups_recipe = [
                dict(params=decay_names, lr=float(lr), weight_decay=float(weight_decay)),
                dict(params=nodecay_names, lr=float(lr), weight_decay=0.0),
            ]
            trunk_groups_live = [
                dict(params=[named_params[n] for n in decay_names], lr=float(lr), weight_decay=float(weight_decay)),
                dict(params=[named_params[n] for n in nodecay_names], lr=float(lr), weight_decay=0.0),
            ]
            trunk_opt = HybridMuonAdamW(
                trunk_groups_live,
                plan=built_plan,
                parameter_names={id(p): n for n, p in named_params.items()},
                adam_fp32_master=None,
                **muon_options,
            )

            fold_policy = fold_policy_descriptor(
                execution_recipe_id=SPARK_FLEX_RECIPE,
                membership_epoch=0,
                lineage_versions=max(1, _reanchor_lag_limit()),
            )
            spark_recipe = dict(
                v=2,
                relora=asdict(relora_cfg),
                trunk=dict(
                    kind='hybrid-muon-adamw-v1',
                    groups=trunk_groups_recipe,
                    options=muon_options,
                    plan=plan_cfg,
                ),
                trunk_max_grad_norm=1.0,
                owner_fold=fold_policy,
            )
            if common_recipe is None:
                from mesh.participant.backends.mlx_native.export_genesis import build_mlx_recipe_for_shape
                mlx_recipe = build_mlx_recipe_for_shape(shape_id, lr=float(lr), weight_decay=float(weight_decay))
                common_recipe = fleet_native_recipe.bundle(
                    spark_recipe=spark_recipe,
                    mlx_recipe=mlx_recipe,
                )
                common_recipe_raw = pack(common_recipe)
                recipe_cid = ids.cid(common_recipe_raw)

            stub_run = dict(
                v=2,
                **S.binding_of(run_binding),
                execution_profile='production',
                rank_count=1,
                native_owner_layout=S.NATIVE_OWNER_LAYOUT_V2,
                geometry=dict(layers=layers, experts=experts, B=total_blocks, slots=layers * experts),
                model=dict(
                    v=1,
                    shape_id=shape_id,
                    tokenizer_id='o200k-d1',
                    sequence_length=4096,
                    adapter_rank=32,
                    shape_cid=shape_cid,
                    recipe_cid=recipe_cid,
                    **({'optimized_recipe': True} if optimized_recipe else {}),
                    **({'ordered_reductions': True} if ordered_reductions else {}),
                    **({'join_transport': '+'.join(S.join_transport_features(join_transport))} if join_transport else {}),
                ),
                **({'native_lr_schedule': dict(validated_lr_schedule)} if validated_lr_schedule is not None else {}),
            )

            # Build real owner ledger & schedule checkpoint objects.
            ledger = NativeOwnerLedger(stub_run)
            ledger.load_state_dict(
                dict(
                    v=1,
                    binding=S.binding_of(stub_run),
                    blocks=(
                        {}
                        if is_reserved
                        else {
                            block: dict(
                                publication_lineage=cbor.encode(
                                    dict(**S.binding_of(stub_run), block=block, head_digest=bytes(32), term=0, fold_seq=0)
                                ),
                                consumed_sequences=cbor.encode([]),
                                evidence_watermarks=cbor.encode([]),
                                router_balancing=pack({}),
                            )
                        }
                    ),
                )
            )
            rates_desc = build_cold_schedule_descriptor(run=stub_run, capacity_class='spark-gb10-128')
            live_schedule = NativeSchedule(rates_desc, run=stub_run, capacity_class='spark-gb10-128')

            expectations = _build_expert_expectations(stub_run, runtimes, bridge)

            def _read_identity(index, expert):
                r = runtimes[index]
                row = expectations[(r.layer_ordinal, expert)].identity
                return _dc_replace(
                    row,
                    base_version=int(r.base_versions[expert]),
                    scale_version=int(r.scale_versions[expert]),
                    head_epoch=int(r.head_epochs[expert]),
                )

            numerics = BridgeNumerics(bridge, expectations=expectations, read_identity=_read_identity)
            bindings = native_fine3_bindings(
                model=model,
                coordinator=coordinator,
                bridge=bridge,
                numerics=numerics,
                trunk_optimizer=trunk_opt,
                learning_rate=lambda _s, _t: float(lr),
                prepare_documents=lambda _b: None,
                trunk_max_grad_norm=1.0,
                accumulation=part_accum,
                discard_callback=lambda: None,
                extra_state=dict(owner_ledger=ledger, native_schedule=live_schedule),
                optimized_recipe=optimized_recipe,
                ordered_reductions=ordered_reductions,
                sr_run_seed=sr_seed,
            )

            # Capture real step-0 Spark checkpoint bundle.
            context = BackendContext(
                **S.binding_of(stub_run),
                recipe_digest=recipe_cid[len(ids.CID_PREFIX):],
                shape_id=shape_id,
                execution_profile='cuda',
                execution_recipe_id=SPARK_FLEX_RECIPE,
                optimized_recipe=optimized_recipe,
                ordered_reductions=ordered_reductions,
            )
            pclass = str(part.get('capacity_class') or 'spark-gb10-128')
            ckpt_dir = work_dir / f'ckpt_{idx}_{pid[:12]}'
            bundle = None
            authority = None
            if pclass != 'm5max-128':
                bundle = spark_ckpt.save(bindings, context=context, directory=ckpt_dir, steps=0, tokens=0, elapsed_ns=0)
                model_specs = {
                    n: TensorSpec(
                        n,
                        str(t.dtype).removeprefix('torch.'),
                        tuple(t.shape),
                        tuple(f'axis{i}' for i in range(t.ndim)),
                    )
                    for n, t in model.state_dict().items()
                }
                authority = CheckpointAuthority(bundle.digest, context, model_specs)

            # Capture real initial BlockInstallState via SparkBlockOwner (founding owners only).
            owner_run = _minimal_run_for_owner(stub_run)
            from mesh.runtime.fleet_native_publish import NativeExportWriter
            def _offline_put(raw):
                cid = ids.cid(raw)
                p = objects_dir / cid.hex()
                if not p.exists():
                    p.write_bytes(raw)
                return cid

            if is_reserved:
                owner_state = None
                print(f'[export] {part.get("name", pid[:12])} writing reserved non-owner export objects ({time.monotonic()-t0:.1f}s) ...', flush=True)
            else:
                block_owner = SparkBlockOwner(
                    coordinator,
                    bridge=bridge,
                    run=owner_run,
                    geometry=block_geometry,
                    read_router=ledger.read_router,
                    install_router=ledger.install_router,
                    read_intake=ledger.read_intake,
                    install_intake=ledger.install_intake,
                    fold_policy=fold_policy,
                )
                print(f'[export] {part.get("name", pid[:12])} capturing initial block & writing objects ({time.monotonic()-t0:.1f}s) ...', flush=True)
                owner_state = block_owner.capture_initial_block(block)

            writer = NativeExportWriter(_offline_put)
            if pclass == 'm5max-128':
                from mesh.participant.backends.mlx_native.export_genesis import publish_mlx_export
                from mesh.runtime import lambda_lr as _lambda_lr
                mlx_mults = {n: float(g['lr']) / float(_lambda_lr.PEAK) for n, g in mlx_recipe['groups'].items()}
                mlx_rates_desc = build_cold_schedule_descriptor(
                    run=stub_run,
                    capacity_class='m5max-128',
                    multipliers=mlx_mults,
                )
                root_cid = publish_mlx_export(
                    writer=writer,
                    model=model,
                    runtimes=runtimes,
                    owner_run=owner_run,
                    owner_state=owner_state,
                    shape_id=shape_id,
                    mlx_recipe=mlx_recipe,
                    common_recipe=common_recipe,
                    doc_source=doc_source,
                    rates_desc=mlx_rates_desc,
                    participant_id=pid,
                    incarnation=inc,
                    accumulation=part_accum,
                    optimized_recipe=optimized_recipe,
                    ordered_reductions=ordered_reductions,
                    sr_run_seed=sr_seed,
                    join_transport=S.join_transport_of(owner_run),
                )
                if part.get('_is_template'):
                    class_template_entries.append(dict(capacity_class='m5max-128', cid=root_cid))
                else:
                    entries.append(
                        dict(
                            participant_id=pid,
                            incarnation=inc,
                            capacity_class='m5max-128',
                            cid=root_cid,
                        )
                    )
            else:
                descriptor = fleet_native_producer.spark(
                    writer,
                    bindings=bindings,
                    checkpoint=bundle,
                    authority=authority,
                    run=owner_run,
                    recipe=spark_recipe,
                    documents=doc_source,
                    rates=rates_desc,
                    bookkeeping={},
                    common_recipe=common_recipe,
                    owner_state=owner_state,
                    join_transport=S.join_transport_features(join_transport),
                )
                root_cid = writer.finish(
                    run=owner_run,
                    participant_id=pid,
                    incarnation=inc,
                    capacity_class='spark-gb10-128',
                    descriptor=descriptor,
                )
                if part.get('_is_template'):
                    class_template_entries.append(dict(capacity_class='spark-gb10-128', cid=root_cid))
                    if spark0_export_cid is None:
                        spark0_export_cid = root_cid
                        spark0_export_raw = (objects_dir / root_cid.hex()).read_bytes()
                else:
                    entries.append(
                        dict(
                            participant_id=pid,
                            incarnation=inc,
                            capacity_class='spark-gb10-128',
                            cid=root_cid,
                        )
                    )
                    if spark0_export_cid is None:
                        spark0_export_cid = root_cid
                        spark0_export_raw = (objects_dir / root_cid.hex()).read_bytes()

            owner_dig_str = owner_state.state_digest.hex()[:16] if owner_state is not None else 'none(reserved)'
            print(
                f'[export] finished {part.get("name", pid[:12])} ({pclass}) root_cid={root_cid.hex()[:24]}... '
                f'owner_digest={owner_dig_str} elapsed={time.monotonic()-t0:.1f}s',
                flush=True,
            )
            import gc as _gc
            del (
                bindings,
                model,
                named_params,
                built_plan,
                trunk_opt,
                coordinator,
                bridge,
                adapter_opt,
                runtimes,
                owner_state,
                bundle,
                numerics,
            )
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            _gc.collect()
            if not use_cpu:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        # Build signed inventory + cold FAA seeds from spark-0's real export (or class template in zero-learner mode).
        inv_run = dict(owner_run)
        if not entries and class_template_entries:
            inv_run['open_admission'] = {'v': 1, 'enabled': True, 'allow_zero_learners': True}
        inv_raw = fleet_native_producer.registry(
            inv_run,
            entries,
            class_templates=class_template_entries or None,
        )
        inv_cid = ids.cid(inv_raw)
        inv_path = work_dir / 'native-export-inventory.cbor'
        inv_path.write_bytes(inv_raw)

        faa_configs = {
            'indexer': pack(asdict(indexer_faa.FAAConfig().validate())),
            'router': pack(asdict(router_faa.RouterFAAConfig().validate())),
        }
        from mesh.runtime.fleet_native_publish import NativeExportWriter
        def _offline_faa_put(raw):
            cid = ids.cid(raw)
            p = objects_dir / cid.hex()
            if not p.exists():
                p.write_bytes(raw)
            return cid
        faa_writer = NativeExportWriter(_offline_faa_put)
        faa_states = {}
        faa_indexes = {}
        def _fetch_obj(cid):
            return (objects_dir / cid.hex()).read_bytes()
        from mesh.runtime.fleet_formats.tensors import unpack as _unpack
        from mesh.runtime.native_faa_pages import stage as stage_faa_pages
        spark0_source = _unpack(spark0_export_raw)
        for name in ('indexer', 'router'):
            raw_state = native_faa_seed.initial_bytes(
                inv_run, spark0_source, _fetch_obj, name=name, config=faa_configs[name], boundary=lambda: None
            )
            faa_states[name] = ids.cid(raw_state)
            entry = stage_faa_pages(
                raw_state, run=owner_run, name=name, version=0, put=faa_writer.put, boundary=lambda: None
            )
            faa_indexes[name] = entry['cid']

        max_state = 8 << 30
        pages = (max_state + PAGE_BYTES - 1) // PAGE_BYTES
        objects = pages + (pages + GROUP_PAGES - 1) // GROUP_PAGES
        result = dict(
            **(
                dict(owner_host_genesis=dict(dir=str(owner_host_genesis_bank_dir), sha256=owner_host_bank.finish()))
                if owner_host_bank is not None else {}
            ),
            shape_id=shape_id,
            shape_cid=shape_cid.hex(),
            recipe_cid=recipe_cid.hex(),
            training_recipe_raw=common_recipe_raw.hex(),
            native_exports_cid=inv_cid.hex(),
            inventory_path=str(inv_path),
            objects_dir=str(objects_dir),
            entries=[
                dict(
                    participant_id=e['participant_id'],
                    incarnation=e['incarnation'],
                    capacity_class=e['capacity_class'],
                    cid=e['cid'].hex(),
                )
                for e in entries
            ],
            **(
                dict(
                    class_templates=[
                        dict(capacity_class=e['capacity_class'], cid=e['cid'].hex())
                        for e in sorted(class_template_entries, key=lambda x: x['capacity_class'])
                    ]
                )
                if class_template_entries
                else {}
            ),
            native_initialization=dict(
                v=1,
                mode='signed-owner-inventory-v1',
                inventory_cid=inv_cid.hex(),
                owners=[
                    dict(block=int(p['block']), participant_id=p['participant_id'], incarnation=int(p.get('incarnation', 1)))
                    for p in sorted(participants, key=lambda row: int(row['block']))
                ],
                **(
                    dict(
                        reserved=[
                            dict(
                                participant_id=str(r['participant_id']),
                                incarnation=int(r.get('incarnation', 1)),
                                capacity_class=str(r['capacity_class']),
                            )
                            for r in reserved_sorted
                        ]
                    )
                    if reserved_sorted
                    else {}
                ),
            ),
            native_faa_paging=dict(
                v=1,
                mode='canonical-faa-pages-v1',
                page_bytes=PAGE_BYTES,
                max_state_bytes=257 << 20,
            ),
            native_faa_seed=dict(
                v=2,
                mode='native-cold-faa-v2',
                successor_install='published-bf16-fp32-price-retain-local-optimizer-v1',
                export_cid=spark0_export_cid.hex(),
                states={k: v.hex() for k, v in faa_states.items()},
                indexes={k: v.hex() for k, v in faa_indexes.items()},
                configs={k: v.hex() for k, v in faa_configs.items()},
            ),
            native_departure=dict(
                v=2,
                mode='original-native-drain-source-clock-v2',
            ),
            state_paging=dict(
                v=4,
                format='native-block-state-v1',
                max_state_bytes=max_state,
                page_bytes=PAGE_BYTES,
                max_pages=objects,
                staging_quota_bytes=2 * (max_state + objects * 4096),
            ),
            **({'native_lr_schedule': dict(validated_lr_schedule)} if validated_lr_schedule is not None else {}),
        )
        return result
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _build_expert_expectations(stub_run: dict, runtimes, bridge) -> dict:
    """Compute authoritative per-expert 64-hex checksums matching BridgeNumerics._bind()."""
    from mesh.backends.spark_gb10.numerics import ExpertExpectation
    from mesh.runtime.fleet_formats import adapters as FA

    expectations = {}
    binding = S.binding_of(stub_run)
    for index, runtime in enumerate(runtimes):
        ordinal = int(runtime.layer_ordinal)
        fspec = TensorSpec(
            'factor_rows',
            str(runtime.a_up.dtype).removeprefix('torch.'),
            (1, int(runtime.packed_factor_width())),
            ('expert', 'factor'),
        )
        for e in range(int(runtime.n_experts)):
            state = bridge.read_authoritative_state(
                runtime_index=index,
                expert_id=e,
                force_checksum=True,
            )
            checksum = state.checksum
            if not ids.is_hex64(checksum):
                raise RuntimeError(
                    f'authoritative expert checksum for ({ordinal}, {e}) is not hex64: {checksum!r}'
                )
            ident = FA.ExpertIdentity(
                **binding,
                layer=ordinal,
                expert=e,
                base_version=int(state.base_version),
                scale_version=int(state.scale_version),
                head_epoch=int(runtime.head_epochs[e]),
                anchor_sequence=0,
            )
            expectations[(ordinal, e)] = ExpertExpectation(ident, checksum, fspec)
    return expectations


def _minimal_run_for_owner(stub_run: dict) -> dict:
    """Return a minimal RunObject valid for SparkBlockOwner geometry checks."""
    # SparkBlockOwner validates run via S.RUN_OBJECTS.validate(run) if full RunObject,
    # so construct a schema-valid v2 RunObject skeleton with identical binding & geometry.
    from ops.fleet.artifacts import layout as _layout, v2 as _v2
    max_state = 8 << 30
    pages = (max_state + PAGE_BYTES - 1) // PAGE_BYTES
    objects = pages + (pages + GROUP_PAGES - 1) // GROUP_PAGES
    dummy_cid = ids.cid(b'export-genesis-placeholder')
    dummy_dig = ids.sha256(b'export-genesis-placeholder')
    return dict(
        v=2,
        **S.binding_of(stub_run),
        protocol_version_min=1,
        protocol_version_max=1,
        domain_version=1,
        geometry=dict(stub_run['geometry']),
        packages=[dict(digest=bytes(32), valid_from_token=0)],
        corpus_manifest_cid=dummy_cid,
        norm_max=cbor.f64be(100.0),
        admission_policy='token-v1',
        allowed_capacity_classes=cbor.sorted_set(list(S.PRODUCTION_CLASSES)),
        token_issuer_kids=[ids.kid(b'\x01' * 32)],
        rank_count=1,
        weight_mode='equal-node',
        quorum_f_num=1,
        quorum_f_den=2,
        w_min=1,
        max_outstanding_ranges=2,
        young_outstanding_ranges=1,
        probation_windows=1800,
        abandon_budget_ppm=5000,
        lead_fleet_tokens=1_000_000,
        lead_young_tokens=1_000_000,
        lead_young_inc_tokens=1_000_000,
        max_range_tokens=64_000_000,
        max_part_tokens=1_000_000,
        replay_window_keys=256,
        max_parts_per_range=60,
        archive_reserve_keys=8,
        retained_head_window=64,
        route_generation=1,
        route_map_cid=dummy_cid,
        route_map_digest=dummy_dig,
        owner_policy='ss-10',
        capability_policy='class-caps',
        durability_mode='two-copy',
        diversity_mode='operator',
        timing=dict(_layout.STAGE1_TIMING),
        limits=dict(_layout.STAGE1_LIMITS),
        selection={},
        rendezvous_enabled=False,
        failpoints=False,
        genesis_seed=bytes(32),
        execution_profile='production',
        model=dict(stub_run['model']),
        capability_limits=dummy_cid,
        rate_limits=dummy_cid,
        cluster_map_cid=dummy_cid,
        cluster_map_digest=dummy_dig,
        native_owner_layout=S.NATIVE_OWNER_LAYOUT_V2,
        max_nodes=1000,
        state_paging=dict(
            v=4, format='native-block-state-v1', max_state_bytes=max_state,
            page_bytes=PAGE_BYTES, max_pages=objects,
            staging_quota_bytes=2 * (max_state + objects * 4096),
        ),
        native_faa_paging=dict(
            v=1, mode='canonical-faa-pages-v1', page_bytes=PAGE_BYTES,
            max_state_bytes=257 << 20,
        ),
        **_v2._policies(),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-json', required=True, type=Path)
    parser.add_argument('--out-json', required=True, type=Path)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config_json.read_text(encoding='utf-8'))
    control_pub = Path(cfg['control_service_pub']).read_bytes()
    canon_manifest_path = cfg.get('canon_manifest')
    if canon_manifest_path:
        manifest = None
        member_table = None
        corpus_members = []
    else:
        manifest = CorpusManifest(Path(cfg['corpus_manifest']).read_bytes(), control_pub)
        member_table = CorpusMemberTable(Path(cfg['corpus_member_table']).read_bytes(), control_pub)
        corpus_members = [
            CorpusMember(m['name'], Path(m['path']), int(m['n_tokens']))
            for m in cfg['corpus_members']
        ]
    result = export_spark_genesis(
        run_binding=cfg['binding'],
        shape_id=cfg['shape_id'],
        total_blocks=int(cfg['total_blocks']),
        participants=cfg['participants'],
        reserved_participants=cfg.get('reserved_participants'),
        manifest=manifest,
        member_table=member_table,
        corpus_members=corpus_members,
        canon_manifest_path=canon_manifest_path,
        objects_dir=Path(cfg['objects_dir']),
        work_dir=Path(cfg['work_dir']),
        accumulation=int(cfg.get('accumulation', 1)),
        optimized_recipe=bool(cfg.get('optimized_recipe', True)),
        ordered_reductions=bool(cfg.get('ordered_reductions', False)),
        join_transport=str(cfg.get('join_transport', '') or ''),
        seed=int(cfg.get('seed', 42)),
        lr=float(cfg.get('lr', 1e-4)),
        weight_decay=float(cfg.get('weight_decay', 0.01)),
        native_lr_schedule=cfg.get('native_lr_schedule'),
        emit_class_templates=bool(cfg.get('emit_class_templates', False)),
        class_template_classes=cfg.get('class_template_classes'),
        accumulation_by_class=cfg.get('accumulation_by_class'),
        owner_host_genesis_bank_dir=cfg.get('owner_host_genesis_bank_dir') or None,
        from_backbone_checkpoint=cfg.get('from_backbone_checkpoint') or None,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'[export] wrote {args.out_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
