"""Accepted CUDA constructor for the current Spark learner and main optimizers.

Import is device free. Construction is called only from NativeMount.attach,
after all production mounts and class/owner sources have been checked. Every
constructor option and every warm byte comes from the accepted source; none
comes from a research trainer, environment-selected optimizer, or fresh seed.
"""
from dataclasses import asdict, dataclass, fields, replace
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import TensorSpec
from mesh.runtime.fleet_native_export import NativeTensorReader
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class AcceptedSpark:
    artifacts: object
    recipe: dict
    initializer: dict
    checkpoint: object
    authority: object
    expectations: dict

    @property
    def counters(self):
        from mesh.runtime.fleet_formats.tensors import unpack
        row = unpack(self.checkpoint.manifest)
        return dict(steps=row['steps'],productive_tokens=row['tokens'])

    def mount_owner(self, attached, assignment):
        """Bind the restored coordinator's ledger and signed fold policy."""
        from mesh.runtime.fleet_native_owner import NativeOwnerLedger, SparkBlockOwner
        bindings = attached.backend.bindings
        bridge = bindings.numerics.bridge
        ledger = bindings.state_objects['owner_ledger']
        require(type(ledger) is NativeOwnerLedger, D.REFUSED_BINDING)
        attached.mount_owner_state(SparkBlockOwner(bridge.coordinator, bridge=bridge,
            run=self.artifacts.run, geometry=assignment.geometry,
            read_router=ledger.read_router, install_router=ledger.install_router,
            read_intake=ledger.read_intake, install_intake=ledger.install_intake,
            fold_policy=self.recipe.get('owner_fold')))

    def attach_learner(self, *, stream, assignment, permission, schedule, rates, bootstrap,
                       microbatch_rows=None, participant_id=None, incarnation=None, composer_id=None):
        """Restore the signed learner with its original document and optimizer boundaries."""
        import math
        from mesh.participant.backends.spark import attach
        from mesh.runtime.fleet_formats.tensors import pack

        def learning_rate(step, actual_tokens):
            clock = permission()
            if schedule is not None:
                val = schedule.learner_rate(step, clock)
                learning_rate.last_clock_served = schedule.clock._per_step.get(int(step) + 1)
                return val
            key = pack(dict(step=step, actual_tokens=actual_tokens, clock=clock))
            require(type(rates) is dict and key in rates and type(rates[key]) is float
                    and math.isfinite(rates[key]) and rates[key] > 0, D.RETRY_UNAVAILABLE,
                    'accepted main Spark scheduler output unavailable')
            learning_rate.last_clock_served = int(clock['served']) if isinstance(clock, dict) and 'served' in clock else None
            return rates[key]
        learning_rate.last_clock_served = None

        attached = None
        def documents(batch):
            if schedule is not None and batch.actual_tokens:
                require(attached is not None, D.REFUSED_STATE)
                schedule.learner_rate(attached.backend.health()['optimizer_steps'], permission())
            return stream.spark_documents(batch)

        bindings = self.construct(learning_rate=learning_rate, prepare_documents=documents,
                                  permission=permission, assignment=assignment, native_schedule=schedule,
                                  microbatch_rows=microbatch_rows,
                                  participant_id=participant_id, incarnation=incarnation, composer_id=composer_id)
        attached = attach(bindings=bindings, checkpoint=self.checkpoint, authority=self.authority,
                          stream=stream, identity=stream.identity, permission=permission, bootstrap=bootstrap)
        return attached

    def _assignment_subject(self, assignment):
        pid = self.artifacts.value['participant_id']
        art_inc = self.artifacts.value['incarnation']
        if (pid, art_inc) in assignment.composer_map:
            return pid, art_inc
        if S.legacy_trunk_home_enabled(self.artifacts.run):
            matches = [subj for subj in assignment.composer_map if subj[0] == pid]
            if len(matches) == 1:
                return matches[0]
        return pid, art_inc

    def _is_reserved_subject(self):
        run = self.artifacts.run
        pid = self.artifacts.value['participant_id']
        inc = self.artifacts.value['incarnation']
        pclass = self.artifacts.value.get('capacity_class')
        return (
            S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME
            and S.is_native_reserved(run, pid, inc, capacity_class=pclass)
        )

    def _is_open_admitted_subject(self):
        from mesh.control import open_admission as OA
        run = self.artifacts.run
        return (
            S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME
            and bool(getattr(self.artifacts, 'is_class_template', False))
            and getattr(self.artifacts, 'open_admission_record', None) is not None
            and OA.is_enabled(run)
        )

    def _is_non_owner_subject(self):
        return self._is_reserved_subject() or self._is_open_admitted_subject()

    def check_owner_assignment(self, assignment, *, participant_id=None, incarnation=None, composer_id=None):
        from mesh.runtime.fleet_native_host import assigned_owner_slots
        run = self.artifacts.run
        require(self.initializer['run'] == S.binding_of(run), D.WRONG_RUN)
        pid, inc = self._assignment_subject(assignment)
        if self._is_open_admitted_subject():
            rec = self.artifacts.open_admission_record
            eff_pid = participant_id if participant_id is not None else rec['participant_id']
            eff_inc = int(incarnation) if incarnation is not None else rec['incarnation_min']
            require(
                eff_pid == rec['participant_id']
                and rec['incarnation_min'] <= eff_inc <= rec['incarnation_max'],
                D.REFUSED_BINDING,
                'open-admitted Spark subject differs from validator-signed admission record',
            )
            require(
                (eff_pid, eff_inc) not in assignment.composer_map and (eff_pid, 1) not in assignment.composer_map,
                D.REFUSED_BINDING,
                'open-admitted non-owner learner must not hold a founding owner composer slot',
            )
            max_owner_cid = max((int(c) for cs in assignment.composer_map.values() for c in cs), default=-1)
            require(
                type(composer_id) is int and composer_id > max_owner_cid,
                D.REFUSED_BINDING,
                'open-admitted Spark learner requires a unique Join-allocated non-owner composer_id',
            )
            slots = set()
        elif self._is_reserved_subject():
            require((pid, inc) not in assignment.composer_map and (pid, 1) not in assignment.composer_map,
                    D.REFUSED_BINDING, 'reserved participant must not hold a founding owner composer slot')
            expected_cid = S.native_reserved_composer_id(run, pid)
            require(expected_cid is not None and self.initializer['composer_id'] == expected_cid,
                    D.REFUSED_BINDING, 'reserved Spark initializer composer_id differs from signed run policy')
            slots = set()
        else:
            slots = assigned_owner_slots(assignment, run=run,
                participant_id=pid, incarnation=inc)
            subject = (pid, inc)
            require(assignment.composer_map[subject] == (self.initializer['composer_id'],), D.REFUSED_BINDING,
                    'Spark initializer differs from the admitted owner composer')
        layouts = self.initializer['runtimes']
        layers = run['geometry']['layers']
        require(type(layouts) is tuple and len(layouts) == layers, D.REFUSED_BINDING)
        for ordinal, layout in enumerate(layouts):
            owned = {expert for layer, expert in slots if layer == ordinal}
            require(type(layout) is dict and all(type(layout.get(name)) is dict and
                all(type(expert) is int for expert in layout[name]) and layout[name].keys() == owned
                for name in ('masters_up', 'masters_dn')), D.REFUSED_CAPACITY,
                'initializer master bank differs from the assigned owner share')

    def construct(self, *, learning_rate, prepare_documents, permission, assignment, native_schedule=None,
                  microbatch_rows=None, participant_id=None, incarnation=None, composer_id=None):
        """Build main objects; the existing Spark restore verifies all readback."""
        import torch
        import torch.distributed as dist
        from mesh.backends.spark_gb10 import BridgeNumerics
        from mesh.backends.spark_gb10.tuned import build_model, frozen_config, native_fine3_bindings
        from mesh.model.federated_relora import (FederatedReLoRAConfig,
            FederatedReLoRALayerRuntime, FederatedReLoRAAdamW, FederatedReLoRACoordinator)
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.model.moe_offload import OffloadedExpertState
        from mesh.backends.spark_gb10.tensors import materialize_tree
        from mesh.runtime.fleet_native_host import require_owner_share

        permission()
        self.check_owner_assignment(
            assignment,
            participant_id=participant_id,
            incarnation=incarnation,
            composer_id=composer_id,
        )
        layouts = self.initializer['runtimes']
        from mesh.runtime.fleet_native_optimizer import TrunkRates, controller, validate_groups
        from mesh.runtime.fleet_native_schedule import KIND_V2
        group_source = (native_schedule.source['optimizer'] if native_schedule is not None and
            native_schedule.source['kind'] == KIND_V2 else None)
        validate_groups(self.recipe['trunk']['groups'],
            None if group_source is None else controller(group_source))
        checkpoint_objects = self.owner_objects(native_schedule=native_schedule)
        if self.recipe.get('v') == 2:
            from mesh.runtime.fleet_native_spark_policy import validate
            fold = validate(self.recipe['owner_fold'],self.recipe['relora'],
                execution_recipe_id=self.authority.context.execution_recipe_id,
                membership_epoch=self.initializer['membership_epoch'])
            if fold['v'] == 2:
                from mesh.runtime.fleet_native_quantizer import initialize
                initialize(fold['hysteresis'])
        require(dist.is_initialized() and dist.get_world_size() == 1 and dist.get_rank() == 0,
                D.REFUSED_BINDING,'native coordinator requires the real one-rank process group')
        use_cpu = (
            (self.authority.context.shape_id == 'fine3_p2_e8_k2_d128_cpu' or not torch.cuda.is_available())
            and not S.is_production_launch_eligible(self.authority.context.shape_id)
        )
        device = 'cpu' if use_cpu else 'cuda:0'
        if not use_cpu:
            require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12,1),
                    D.REFUSED_CAPACITY,'one GB10 accelerator required')
        from mesh.backends.spark_gb10.recipes import configure
        configure(self.authority.context.execution_recipe_id)
        require(set(self.recipe['relora']) == {f.name for f in fields(FederatedReLoRAConfig)},
                D.REFUSED_POLICY,'complete main ReLoRA configuration required; defaults are not authority')
        config = FederatedReLoRAConfig(**self.recipe['relora'])
        reader = NativeTensorReader(self.artifacts)
        composer = int(composer_id) if self._is_open_admitted_subject() else self.initializer['composer_id']
        optimized_recipe = bool(self.authority.context.optimized_recipe)
        if optimized_recipe:
            from mesh.participant.backends.spark_native.optimized_recipe import shape_config
            model_cfg = shape_config(self.authority.context.shape_id)
        else:
            model_cfg = frozen_config()
        geom = self.artifacts.run['geometry']
        layers = geom['layers']
        experts = geom['experts']
        require(len(layouts) == layers and int(model_cfg.n_routed_experts) == experts, D.REFUSED_BINDING)
        world_size = max(len(assignment.composer_map), S.native_composer_world_size(self.artifacts.run), int(composer) + 1)
        moe_inter = int(model_cfg.moe_intermediate_size)
        moe_latent = int(model_cfg.moe_latent_dim or model_cfg.d_model)
        runtimes = []
        model = coordinator = bridge = numerics = trunk = None
        def discard():
            nonlocal model,coordinator,bridge,numerics,trunk
            model = coordinator = bridge = numerics = trunk = None
            runtimes.clear()
        try:
            import os as _os
            from mesh.participant import local_options as _local_options
            fast_local_construct = construct_from_placeholders(
                local_directory=getattr(self.checkpoint, 'directory', None),
                fast_restore_env=_os.environ.get('MESH_CKPT_FAST_RESTORE', '0'),
                construct_from_checkpoint=_local_options.get('construct_from_checkpoint'),
                export_transport=(getattr(self.checkpoint, 'transport', None) is not None
                                  and self._is_non_owner_subject()),
            )
            def _layout_placeholders(node):
                if type(node) is dict:
                    if set(node) == {'__native_tensor_v1__'}:
                        desc = node['__native_tensor_v1__']
                        reader.layout(desc)
                        return torch.zeros(desc['shape'], dtype=getattr(torch, desc['dtype']), device=device)
                    return {k: _layout_placeholders(v) for k, v in node.items()}
                if type(node) in (tuple, list):
                    return type(node)(_layout_placeholders(v) for v in node)
                return node
            shared = None
            if not fast_local_construct and callable(getattr(self.artifacts, 'read_many', None)):
                # A small initializer can reuse immutable tensors across layers.
                # Large banks retain per-layer bounded materialization.
                from mesh.runtime.fleet_native_source_groups import tensor_values
                shared = tensor_values(reader, layouts, require_all_small=True)
            if fast_local_construct:
                print(f'NATIVE_CONSTRUCT_FAST_LOCAL layers={layers} skipped_genesis_fetch=true '
                      f'local_checkpoint={getattr(self.checkpoint, "directory", None) is not None}', flush=True)
            for ordinal, layout in enumerate(layouts):
                _t_layer = time.monotonic()
                permission()
                if fast_local_construct:
                    bank_layout = layout['bank']
                    if bank_layout['encoding'] == 'main-ternary2':
                        reader.layout(bank_layout['up']['__native_tensor_v1__'])
                        reader.layout(bank_layout['down']['__native_tensor_v1__'])
                        up = torch.zeros((experts, moe_inter, moe_latent), dtype=torch.int8, device=device)
                        down = torch.zeros((experts, moe_latent, moe_inter), dtype=torch.int8, device=device)
                        bank = dict(
                            encoding='main-ternary2',
                            up_scales=_layout_placeholders(bank_layout['up_scales']),
                            down_scales=_layout_placeholders(bank_layout['down_scales']),
                        )
                        values = dict(
                            layer_key=layout['layer_key'],
                            bank=bank,
                            masters_up=_layout_placeholders(layout['masters_up']),
                            masters_dn=_layout_placeholders(layout['masters_dn']),
                        )
                    else:
                        require(bank_layout['encoding'] == 'int8', D.REFUSED_BINDING)
                        values = _layout_placeholders(layout)
                        bank = values['bank']
                        up, down = bank['up'], bank['down']
                else:
                    values = materialize_tree(reader.tree(layout, values=shared),device=device)
                    bank = values['bank']
                    if bank['encoding'] == 'main-ternary2':
                        from mesh.model.triton_ternary_native import unpack_ternary_2bit
                        up = unpack_ternary_2bit(bank['up'],experts*moe_inter*moe_latent).reshape(experts,moe_inter,moe_latent)
                        down = unpack_ternary_2bit(bank['down'],experts*moe_latent*moe_inter).reshape(experts,moe_latent,moe_inter)
                    else:
                        require(bank['encoding'] == 'int8',D.REFUSED_BINDING)
                        up,down = bank['up'],bank['down']
                state = OffloadedExpertState(layer_key=values['layer_key'],expert_ids=list(range(experts)),
                    n_routed_experts=experts,t_up=up,t_dn=down,
                    a_up=bank['up_scales'],a_dn=bank['down_scales'],
                    masters_up=values['masters_up'],masters_dn=values['masters_dn'],
                    train_wgrads=False,owned_lids=set(values['masters_up']),need_step_buffers=False)
                runtime = FederatedReLoRALayerRuntime(state=state,layer_ordinal=ordinal,
                    composer_id=composer,world_size=world_size,config=config)
                if bank['encoding'] == 'main-ternary2' and not use_cpu:
                    state.compact_fp4_source()
                    state._fp4_cache = state._fp4_cutlass_cache = None
                runtimes.append(runtime)
                del values,bank,up,down
                if not use_cpu:
                    torch.cuda.empty_cache()
                print(f'NATIVE_CONSTRUCT_LAYER {ordinal + 1}/{layers} dt={time.monotonic() - _t_layer:.2f}s', flush=True)
            optimizer = FederatedReLoRAAdamW(runtimes,config)
            coordinator = FederatedReLoRACoordinator(runtimes,optimizer,composer_id=composer,world_size=world_size)
            bridge = FederatedReLoRAAsyncBridge(coordinator,
                run_id=self.authority.context.run_id,membership_epoch=self.initializer['membership_epoch'])
            if optimized_recipe:
                model = build_model(config=model_cfg, runtimes=runtimes, device=device,
                                    recipe_id=self.authority.context.execution_recipe_id,
                                    optimized_recipe=True)
            else:
                model = build_model(config=model_cfg,runtimes=runtimes,device=device,
                                    recipe_id=self.authority.context.execution_recipe_id)
            trunk = construct_trunk(model,runtimes,self.recipe['trunk'],optimized_recipe=optimized_recipe)
            apply_trunk_rate = None if group_source is None else TrunkRates(trunk,
                source=group_source, recipe=self.recipe['trunk'], model=model)
            def identity(index,expert):
                row = self.expectations[runtimes[index].layer_ordinal,expert].identity
                r = runtimes[index]
                return replace(row,base_version=int(r.base_versions[expert]),
                    scale_version=int(r.scale_versions[expert]),head_epoch=int(r.head_epochs[expert]))
            numerics = BridgeNumerics(bridge,expectations=self.expectations,read_identity=identity)
            assign_pid, assign_inc = self._assignment_subject(assignment)
            if self._is_non_owner_subject():
                for runtime in coordinator.runtimes:
                    require(not runtime.owner_expert_ids and not runtime.state.masters_up and not runtime.state.masters_dn,
                            D.REFUSED_CAPACITY, 'non-owner learner must hold zero owner masters')
            else:
                require_owner_share(assignment,inputs=type('Inputs',(),dict(
                    run_object=self.artifacts.run,participant_id=assign_pid,
                    incarnation=assign_inc))(),coordinator=coordinator)
            from mesh.runtime.fleet_native_spark_owner_checkpoint import NAME, SparkOwnerCheckpoint
            if NAME in self.initializer['state_objects']:
                from mesh.runtime.fleet_native_owner import NativeOwnerLedger
                require(type(checkpoint_objects.get('owner_ledger')) is NativeOwnerLedger, D.REFUSED_BINDING)
                checkpoint_objects[NAME] = SparkOwnerCheckpoint(coordinator, bridge, checkpoint_objects['owner_ledger'],
                    run=self.artifacts.run, assignment=assignment,
                    participant_id=assign_pid, incarnation=assign_inc)
            from mesh.control.native_faa_paging import accepted_work
            canonical_faa = accepted_work(self.artifacts.run)
            opt_kwargs = {}
            if optimized_recipe:
                from mesh.backends.sr_seed import sr_run_seed_from_genesis
                opt_kwargs = dict(
                    optimized_recipe=True,
                    ordered_reductions=bool(self.authority.context.ordered_reductions),
                    sr_run_seed=sr_run_seed_from_genesis(self.authority.context.run_genesis_id),
                )
            bindings = native_fine3_bindings(model=model,coordinator=coordinator,bridge=bridge,
                numerics=numerics,trunk_optimizer=trunk,learning_rate=learning_rate,
                prepare_documents=prepare_documents,trunk_max_grad_norm=self.recipe['trunk_max_grad_norm'],
                accumulation=self.initializer['accumulation'],discard_callback=discard,
                extra_state=checkpoint_objects,
                **({'microbatch_rows': int(microbatch_rows)} if microbatch_rows is not None else {}),
                **({'canonical_faa': True} if canonical_faa else {}),
                **({} if apply_trunk_rate is None else dict(apply_trunk_rate=apply_trunk_rate)),
                **opt_kwargs)
            if canonical_faa:
                from mesh.runtime.fleet_native_faa_backward import specs
                authority_parameters = tuple(
                    model.get_parameter(name) for name in specs(self.artifacts.run['model']['shape_id'])
                )
                step_trunk = bindings.optimizer_step
                def step_local(step, tokens):
                    # The original backward safe point has captured these gradients.
                    # AdamW/Muon must neither clip them with the trunk nor step their moments.
                    require(all(p.grad is not None for p in authority_parameters), D.REFUSED_STATE)
                    norms = torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in authority_parameters])
                    require(bool(torch.isfinite(torch.linalg.vector_norm(norms))), D.REFUSED_STATE,
                            'nonfinite canonical FAA gradient norm')
                    for parameter in authority_parameters:
                        parameter.grad = None
                    step_trunk(step, tokens)
                bindings = replace(bindings, optimizer_step=step_local)
            require(set(bindings.state_objects) == set(self.initializer['state_objects']),D.REFUSED_BINDING,
                    'constructor differs from complete accepted checkpoint inventory')
            print('NATIVE_CONSTRUCT_DONE', flush=True)
            return bindings
        except BaseException:
            discard()
            raise

    def owner_objects(self, *, native_schedule=None):
        """Bind only an explicitly named original warm checkpoint object."""
        from mesh.runtime.fleet_native_schedule import NativeSchedule
        from mesh.runtime.fleet_native_spark_owner_checkpoint import NAME
        require(NAME not in self.initializer['state_objects'] or 'owner_ledger' in self.initializer['state_objects'],
            D.REFUSED_BINDING, 'complete owner readback requires the original owner ledger')
        extras = {}
        if 'native_schedule' in self.initializer['state_objects']:
            require(type(native_schedule) is NativeSchedule and
                native_schedule.source['binding'] == self.initializer['run'] and
                native_schedule.source['recipe_cid'] == self.artifacts.run['model']['recipe_cid'] and
                native_schedule.source['capacity_class'] == 'spark-gb10-128',D.REFUSED_POLICY)
            extras['native_schedule'] = native_schedule
        else:
            require(native_schedule is None,D.REFUSED_POLICY)
        if 'owner_ledger' not in self.initializer['state_objects']:
            return extras
        from mesh.runtime.fleet_native_owner import NativeOwnerLedger
        # Geometry belongs to the accepted run, never a descriptor-selected
        # constructor. Its warm values arrive through the original restore.
        return dict(extras,owner_ledger=NativeOwnerLedger(self.artifacts.run))


def construct_from_placeholders(*, local_directory, fast_restore_env, construct_from_checkpoint,
                                export_transport=False):
    """Whether construct() may build empty tensors instead of fetching the genesis initializer.

    The checkpoint restore that follows construction overwrites every one of those tensors and
    then compares the whole resident state with the authenticated manifest, so the initializer
    bytes are not needed when a restore is certain to follow.  That is the case
    - for a local checkpoint when the kit's fast-restore switch is on (base behaviour), and
    - for any checkpoint, local or fetched, when the learner chose ``construct_from_checkpoint``, and
    - for a non-owner learner of a run that sealed ``model.join_transport`` (``export_transport``): the
      initializer holds every expert bank once more, and a join that fetched it would undo the transport.
    """
    env_on = str(fast_restore_env).strip().lower() not in ('0', 'false', 'no', 'off', '')
    if construct_from_checkpoint is True or export_transport is True:
        return True
    return local_directory is not None and env_on


def scalar_trunk_recipe(recipe):
    """The current native graph applies one scalar to the trunk's groups.

    Never silently flatten a received main family/group schedule. Those
    sources need their own complete application callback before admission.
    The original per-algorithm Muon/owner ratios stay in their real optimizer.
    """
    from mesh.runtime.fleet_native_optimizer import validate_groups
    require(type(recipe) is dict, D.REFUSED_POLICY)
    validate_groups(recipe.get('groups'))


def construct_trunk(model, runtimes, recipe, *, optimized_recipe=False):
    """Explicit main optimizer groups with exact parameter coverage and options."""
    import inspect
    import torch
    from mesh.optim.muon import HybridMuonAdamW, build_muon_parameter_plan
    require(type(recipe) is dict and set(recipe) == {'kind','groups','options','plan'},D.REFUSED_BINDING)
    params = dict(model.named_parameters())
    adapter_ids = {id(p) for r in runtimes for p in r.parameters}
    expected = {n for n,p in params.items() if id(p) not in adapter_ids}
    names = [n for g in recipe['groups'] for n in g['params']]
    require(len(names) == len(set(names)) and set(names) == expected,D.REFUSED_BINDING,
            'accepted trunk groups must cover every non-adapter parameter exactly once')
    groups = [dict(g,params=[params[n] for n in g['params']]) for g in recipe['groups']]
    kind = recipe['kind']
    require(kind in ('torch-adamw-v1','hybrid-muon-adamw-v1'),D.REFUSED_POLICY)
    constructor = torch.optim.AdamW if kind == 'torch-adamw-v1' else HybridMuonAdamW
    signature = inspect.signature(constructor)
    options = recipe['options']
    excluded = {'params'} if kind == 'torch-adamw-v1' else {'param_groups','plan','parameter_names','adam_fp32_master'}
    require(type(options) is dict and set(options) == set(signature.parameters)-excluded,
            D.REFUSED_POLICY,'all main optimizer options must be explicit')
    if kind == 'torch-adamw-v1':
        require(recipe['plan'] is None,D.REFUSED_BINDING)
        return constructor(groups,**options)
    require(options['adamw_backend'] in ('torch','bnb8bit'),D.REFUSED_POLICY,
            'automatic optimizer backend selection is not an accepted recipe')
    plan = recipe['plan']
    require(type(plan) is dict and set(plan) == {'scope','head_group_size','routed_expert_output_adamw'},
            D.REFUSED_BINDING)
    plan_kwargs = dict(plan)
    if optimized_recipe:
        plan_kwargs['attention_modules'] = (
            'mesh.model.attention',
            'mesh.backends.spark_gb10.graph.attention',
            'mesh.participant.backends.spark_native.graph.attention',
        )
    built = build_muon_parameter_plan(model,**plan_kwargs)
    built = replace(built,specs=tuple(s for s in built.specs if id(s.parameter) not in adapter_ids))
    return constructor(groups,plan=built,parameter_names={id(p):n for n,p in params.items()},
                       adam_fp32_master=None,**options)


def spark_export(artifacts, run, execution_recipe_id):
    """Validate complete metadata before importing Torch or constructing CUDA."""
    from mesh.backends.spark_gb10 import BackendContext, CheckpointAuthority, ExpertExpectation
    from mesh.backends.spark_gb10.checkpoint import CheckpointBundle
    from mesh.runtime.fleet_formats.adapters import ExpertIdentity
    from mesh.runtime.fleet_formats.tensors import unpack
    desc = artifacts.value['descriptor']
    require(type(desc) is dict and set(desc) == {'kind','initializer','recipe','checkpoint',
        'documents','rates','bookkeeping'} | ({'owner_state'} if desc.get('kind') == 'spark-main-v2' else set())
        | ({'transport'} if S.join_transport_of(run) else set())
        and desc['kind'] in ('spark-main-v1','spark-main-v2'),D.REFUSED_BINDING)
    recipe,init = artifacts.read_value(desc['recipe']),artifacts.read_value(desc['initializer'])
    from mesh.runtime.fleet_native_recipe import check
    check(recipe,run['model']['recipe_cid'],'spark-gb10-128',artifacts.read_value)
    require(type(recipe) is dict and set(recipe) == {'v','relora','trunk','trunk_max_grad_norm'} |
        ({'owner_fold'} if recipe.get('v') == 2 else set()) and
        type(recipe['v']) is int and recipe['v'] in (1,2) and type(recipe['relora']) is dict and
        type(recipe['trunk_max_grad_norm']) is float and recipe['trunk_max_grad_norm'] >= 0,D.REFUSED_POLICY)
    from mesh.wire import cbor
    geom = run['geometry']
    require(isinstance(geom, dict) and set(geom) == {'layers', 'experts', 'B', 'slots'} and
        all(type(geom[k]) is int and geom[k] > 0 for k in ('layers', 'experts', 'B', 'slots')) and
        geom['slots'] == geom['layers'] * geom['experts'] and geom['B'] <= geom['slots'], D.REFUSED_POLICY)
    layers = geom['layers']
    experts = geom['experts']
    is_legacy = run.get('native_owner_layout') == S.NATIVE_OWNER_LAYOUT_LEGACY
    valid_composer = (
        (lambda cid: 0 <= cid < 128) if is_legacy
        else (lambda cid: 0 <= cid <= cbor.UINT64_MAX)
    )
    require(type(init) is dict and set(init) == {'v','run','composer_id','membership_epoch','accumulation',
        'runtimes','expectations','model_specs','state_objects'} and type(init['v']) is int and init['v'] == 1 and
        init['run'] == S.binding_of(run) and
        type(init['composer_id']) is int and valid_composer(init['composer_id']) and
        type(init['membership_epoch']) is int and init['membership_epoch'] >= 0 and
        type(init['accumulation']) is int and init['accumulation'] > 0 and
        type(init['runtimes']) is tuple and len(init['runtimes']) == layers,D.REFUSED_BINDING)
    if recipe['v'] == 2:
        from mesh.runtime.fleet_native_spark_policy import validate
        validate(recipe['owner_fold'],recipe['relora'],execution_recipe_id=execution_recipe_id,
            membership_epoch=init['membership_epoch'])
    raw = artifacts.read(desc['checkpoint'])
    row = unpack(raw)
    optimized_recipe = S.optimized_recipe_enabled(run)
    ordered_reductions = S.ordered_reductions_enabled(run)
    from mesh.backends.spark_gb10.recipes import context_record
    context = BackendContext(**S.binding_of(run),recipe_digest=run['model']['recipe_cid'][len(ids.CID_PREFIX):],
        shape_id=run['model']['shape_id'],
        execution_profile='cuda',execution_recipe_id=execution_recipe_id,
        optimized_recipe=optimized_recipe,ordered_reductions=ordered_reductions)
    require(type(row) is dict and set(row) == {'format','context','state','rng','steps','tokens','elapsed_ns'} and
        row['format'] == 'spark-local-chunks-v1' and context_record(row['context']) == asdict(context) and
        set(row['state']) == set(init['state_objects']) and
        all(type(row[k]) is int and row[k] >= 0 for k in ('steps','tokens','elapsed_ns')),D.REFUSED_BINDING)
    specs = {n:TensorSpec(n,*v) for n,v in init['model_specs'].items()}
    require(set(specs) == set(row['state']['model']),D.REFUSED_BINDING)
    slots = {(l,e) for l in range(layers) for e in range(experts)}
    require(set(init['expectations']) == slots,D.REFUSED_BINDING)
    expectations = {}
    for key,value in init['expectations'].items():
        identity = ExpertIdentity(**value['identity'])
        require(S.binding_of(asdict(identity)) == S.binding_of(run) and (identity.layer,identity.expert) == key,
                D.WRONG_RUN)
        expectations[key] = ExpertExpectation(identity,value['checksum'],TensorSpec(**value['factor_spec']))
    transport = None
    if 'transport' in desc:
        # Sealed model.join_transport: the export omits derived tensors and stores bank chunks encoded.
        from mesh.backends.spark_gb10 import export_transport
        from mesh.backends.spark_gb10.checkpoint import _validate_structure
        try:
            _validate_structure(row['state'])
            transport = export_transport.parse(artifacts.read_value(desc['transport']), row['state'])
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            # A manifest or transport that is not of the expected form is a refusal, not another exception.
            require(False, D.REFUSED_BINDING, f'export transport or manifest is malformed: {type(exc).__name__}')
        require(transport.features == S.join_transport_of(run), D.REFUSED_BINDING,
                'export transport differs from the sealed model.join_transport')
        # The payload table is a dict for a small export and a read-only mapping for a large one.
        payloads = artifacts.value['payloads']
        export_transport.require_coverage(transport, row['state'],
            lambda digest: ids.CID_PREFIX+bytes.fromhex(digest) in payloads)
    def payload(digest):
        return artifacts.read(ids.CID_PREFIX+bytes.fromhex(digest))
    read_encoded = export_transport.chunk_reader(transport, payload) if transport is not None else None
    def chunk(digest):
        require(type(digest) is str and len(digest) == 64,D.REFUSED_BINDING)
        return payload(digest) if read_encoded is None else read_encoded(digest)
    def small_chunks(digests):
        from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, payload_size
        from mesh.runtime.fleet_native_source_groups import MAX_VALUE_BYTES
        selected = {}
        total = 0
        for digest in digests:
            require(type(digest) is str and ids.is_hex64(digest), D.REFUSED_BINDING)
            if transport is not None and (digest in transport.omitted or digest in transport.encoded):
                continue
            cid = ids.CID_PREFIX + bytes.fromhex(digest)
            require(cid in artifacts.value['payloads'], D.REFUSED_BINDING)
            size = payload_size(artifacts.value, cid)
            if size <= SLICE_BYTES and total + size <= MAX_VALUE_BYTES:
                selected[cid] = digest
                total += size
        raw_parts = artifacts.read_many(tuple(selected)) if selected else {}
        require(raw_parts.keys() == selected.keys(), D.REFUSED_RECEIPT)
        return {selected[cid]: part for cid, part in raw_parts.items()}
    bundle = CheckpointBundle(None, raw, chunk,
        small_chunks if callable(getattr(artifacts, 'read_many', None)) else None,
        *((transport,) if transport is not None else ()))
    return AcceptedSpark(artifacts,recipe,init,bundle,CheckpointAuthority(bundle.digest,context,specs),expectations)
