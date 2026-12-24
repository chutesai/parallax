"""Full fine3 graph using best-tag execution and main's resident ReLoRA state.

Constructing on meta verifies the complete shape without allocating weights.
A real learner requires independently verified model and expert checkpoints;
this module never initializes production expert bases or selects an optimizer.
"""
from dataclasses import asdict, fields
import json
from pathlib import Path

import torch
from torch import nn

from mesh.runtime.fleet_formats.tensors import TensorSpec, require
from .backend import LearnerBindings
from .graph.hybrid import MeshModel, RMSNorm
from .graph.expert import ExpertMLP
from mesh.model.router import SigmoidRouter

PATTERN = 'WEREREREWE*EREREWERERE*EREWERERE*EREWE*EREWE'


def frozen_config():
    from .graph.config import MeshModelConfig
    row = json.loads(Path(__file__).with_name('fine3.json').read_text())['config']
    names = {f.name for f in fields(MeshModelConfig)}
    return MeshModelConfig(**{k: v for k, v in row.items() if k in names})


def validate_config(config, *, allow_optimized_shapes=False):
    if allow_optimized_shapes:
        from mesh.participant.backends.spark_native.optimized_recipe import match_approved_shape
        require(match_approved_shape(config) is not None,
                'graph config differs from approved Spark optimized shapes')
        return
    expected = asdict(frozen_config())
    require(all(getattr(config, k, None) == v for k, v in expected.items()),
            'graph config differs from frozen fine3_f7168_k10')


def shared_forward(expert, inputs):
    # Retain the two BF16 activation planes. Replaying this pure FFN added
    # work despite fitting under the same measured GB10 memory envelope.
    return expert(inputs)


class Fine3MoE(nn.Module):
    def __init__(self, config, ordinal, runtime=None):
        super().__init__()
        self.layer_id, self.c, self.step_id = ordinal, config, 0
        self.norm = RMSNorm(config.d_model)
        self.latent_down = nn.Linear(config.d_model, config.moe_latent_dim, bias=False)
        self.latent_up = nn.Linear(config.moe_latent_dim, config.d_model, bias=False)
        self.router = SigmoidRouter(config.moe_latent_dim, config.n_routed_experts,
            config.num_experts_per_tok, load_balancing=config.moe_router_load_balancing,
            quantile_ema=config.moe_router_quantile_ema,
            scaling_factor=config.routed_scaling_factor)
        self.shared_experts = nn.ModuleList([ExpertMLP(config.d_model, config.shared_expert_intermediate_size)
                                            for _ in range(config.n_shared_experts)])
        self.runtime = runtime
        if runtime is None:
            # Meta census only: no random local initializer is a production base.
            require(torch.empty(0).device.type == 'meta', 'resident main runtimes required')
            from .learner.packed import PackedExpertLayer
            self.packed = PackedExpertLayer(config.n_routed_experts, config.moe_latent_dim,
                config.moe_intermediate_size, 32, None, device='meta', initialize=False)
        else:
            from .packed import attach_packed_runtime
            require((runtime.layer_ordinal, runtime.n_experts, runtime.d_in, runtime.inter, runtime.rank) ==
                    (ordinal, config.n_routed_experts, config.moe_latent_dim, config.moe_intermediate_size, 32),
                    'resident runtime differs from graph layout')
            self.packed = attach_packed_runtime(runtime, None)
        self.last_chosen = None

    def forward(self, x, record_load=False, *, samples=None, mask=None):
        normalized = self.norm(x)
        h_raw = self.latent_down(normalized).reshape(-1, self.c.moe_latent_dim)
        h = h_raw.bfloat16() if x.is_cuda else h_raw
        chosen, weights, logits = self.router(h, record_load=record_load)
        if samples is not None:
            from .faa_samples import route
            route(samples, self._faa_gate, self.router, h, logits, chosen, weights, mask, self._faa_accumulation)
        self.last_chosen = chosen.detach()
        out = self.packed(h if x.is_cuda else h.bfloat16(), chosen, weights if x.is_cuda else weights.float(), self.step_id)
        out_cast = out.bfloat16() if x.is_cuda else out.to(self.latent_up.weight.dtype)
        y = self.latent_up(out_cast.reshape(*x.shape[:-1], self.c.moe_latent_dim))
        if self.shared_experts:
            y = y + sum(shared_forward(e, normalized) for e in self.shared_experts) / len(self.shared_experts) * self.c.shared_expert_output_scale
        return y if getattr(self, '_spark_return_delta', False) else x+y


class Fine3Model(MeshModel):
    def __init__(self, config, runtimes=None, recipe_id=None, *, optimized_recipe=False):
        from .recipes import SPARK_DEFAULT_RECIPE, SPARK_DENSE_RECIPE, validate
        require(type(optimized_recipe) is bool, 'boolean optimized_recipe flag required')
        self.execution_recipe_id = validate(SPARK_DEFAULT_RECIPE if recipe_id is None else recipe_id)
        self.optimized_recipe = optimized_recipe
        validate_config(config, allow_optimized_shapes=optimized_recipe)
        self._resident_runtimes = runtimes
        super().__init__(config)
        expected_moe = config.hybrid_override_pattern.count('E')
        if optimized_recipe:
            require(len(self.layers) == len(config.hybrid_override_pattern),
                    'optimized fine3 graph inventory differs')
        else:
            require(len(self.layers) == 44 and config.hybrid_override_pattern == PATTERN,
                    'full fine3 graph inventory differs')
        if runtimes is not None:
            require(len(runtimes) == expected_moe, f'full replica requires {expected_moe} resident runtimes')
        # Same branch/delta optimization as the selected runner.
        from .graph.attention import AttentionLayer, MSAAttentionLayer
        from .graph.eda import EDALayer
        for layer in self.layers:
            if isinstance(layer, (Fine3MoE, AttentionLayer, MSAAttentionLayer, EDALayer)):
                layer._spark_return_delta = True
            if isinstance(layer, AttentionLayer):
                layer._spark_recompute_sdpa = self.execution_recipe_id == SPARK_DENSE_RECIPE
                layer._spark_execution_recipe_id = self.execution_recipe_id
        self._documents = None
        self._spark_checkpoint_head = False
        self._spark_reclaim_reserved_gib = 100

    def load_checkpoint_state(self, row, bundle):
        from .checkpoint import _decode
        current = self.state_dict()
        require(set(current) == set(row), 'model checkpoint inventory differs')
        with torch.no_grad():
            for name, target in current.items():
                value = _decode(row[name], bundle)
                require(value.dtype == target.dtype and value.shape == target.shape,
                        'model checkpoint tensor layout differs')
                target.copy_(value)
                del value

    def set_documents(self, layout, mask):
        from .graph import doc_context, eda_kernels
        require(not doc_context._eda_stage_backends(), 'graph document capping is not allowed in exact eager backend')
        starts = torch.empty((layout.rows, layout.sequence), dtype=torch.int32)
        for row, start, end in layout.spans(): starts[row, start:end] = start
        docs = doc_context.stage(starts, device=mask.device)
        bounds = [row*layout.sequence+start for row, start, _ in layout.spans()]
        bounds.append(layout.rows*layout.sequence)
        docs._mesh_eda_eager = eda_kernels.prepare_eda_boundaries(1, layout.rows*layout.sequence,
            device=mask.device, cu_seqlens=torch.tensor(bounds, device=mask.device, dtype=torch.long))
        self._documents = (layout, docs, mask)
        if getattr(self, '_batch_attention', False):
            from .native.batched_attention import prepare_doc_batch_context
            self._doc_batch_ctx = prepare_doc_batch_context(layout, mask.device, self._swa_windows)
        else:
            self._doc_batch_ctx = None

    def _make_moe(self, config, owned_experts=None, moe_idx=0, lazy_expert_init=False, **kwargs):
        runtime = None if self._resident_runtimes is None else self._resident_runtimes[moe_idx]
        return Fine3MoE(config, moe_idx, runtime)

    def _forward_layer_once(self, layer, x, **kwargs):
        # Honor MESH_ACT_CHECKPOINT=1 on MoE, SWA attention, and recurrent mixers
        # so p20's 40-layer forward activation graph (~26 GiB) stays bounded on
        # 128 GB UMA Sparks. Keep MSA uncheckpointed so layer.last_aux_loss keeps
        # its autograd edge, and skip checkpointing during FAA sample capture.
        if self._act_checkpoint and torch.is_grad_enabled() and self.training:
            from .graph.attention import MSAAttentionLayer
            from mesh.runtime.fleet_native_faa_samples import active as _faa_active
            if not isinstance(layer, MSAAttentionLayer) and _faa_active() is None:
                return super()._forward_layer_once(layer, x, **kwargs)
        if isinstance(layer, Fine3MoE) or self._is_attention(layer) or self._is_ssm(layer):
            return self._forward_layer_once_inner(layer, x, **kwargs)
        return super()._forward_layer_once(layer, x, **kwargs)

    def _forward_layer_once_inner_impl(self, layer, x, **kwargs):
        from .graph import doc_context
        if self._documents is not None:
            from mesh.runtime.fleet_native_faa_samples import active
            layout, docs, mask = self._documents
            samples = active()
            if self._is_attention(layer):
                if getattr(self, '_batch_attention', False) and samples is None and getattr(self, '_doc_batch_ctx', None) is not None:
                    from .graph.attention import AttentionLayer, MSAAttentionLayer
                    from .native.batched_attention import batched_msa_forward, batched_swa_forward
                    with doc_context.active(None):
                        if isinstance(layer, AttentionLayer):
                            return batched_swa_forward(layer, x, self._doc_batch_ctx)
                        if isinstance(layer, MSAAttentionLayer):
                            return batched_msa_forward(layer, x, self._doc_batch_ctx, mask)
                # MSA's selector supports fixed-length independent rows. Each
                # authenticated document gets its own selector domain; no
                # padding, truncation, or inferred 1024-token boundaries.
                outputs, auxiliary = [], []
                with doc_context.active(None):
                    for row, start, end in layout.spans():
                        outputs.append(super()._forward_layer_once_inner_impl(
                            layer, x[row:row+1, start:end], **kwargs))
                        loss = getattr(layer, 'last_aux_loss', None)
                        if loss is not None:
                            document_mask = mask[row, start:end]
                            if samples is not None:
                                from .faa_samples import document
                                document(samples, layer, layer._faa_index, loss, end-start, document_mask)
                            auxiliary.append(loss*document_mask.sum())
                if auxiliary:
                    layer.last_aux_loss = sum(auxiliary)/mask.sum().clamp_min(1)
                return torch.cat(outputs, dim=1).reshape_as(x)
            with doc_context.active(docs):
                if isinstance(layer, Fine3MoE):
                    return layer(x, record_load=kwargs.get('record_load', False), samples=samples, mask=mask)
                return super()._forward_layer_once_inner_impl(layer, x, **kwargs)
        if isinstance(layer, Fine3MoE):
            return layer(x, record_load=kwargs.get('record_load', False))
        return super()._forward_layer_once_inner_impl(layer, x, **kwargs)

    @property
    def moes(self):
        return tuple(layer for layer in self.layers if isinstance(layer, Fine3MoE))


def build_model(*, config, runtimes=None, device='meta', recipe_id=None, optimized_recipe=False):
    if device == 'cpu':
        from mesh.control import schema as _S
        from mesh.participant.backends.spark_native.optimized_recipe import match_approved_shape
        matched = match_approved_shape(config) if optimized_recipe else None
        require(matched is not None and not _S.is_production_launch_eligible(matched),
                'CPU Fine3Model is restricted to non-production registered shapes')
    else:
        require(device == 'meta' or device in ('cuda', 'cuda:0'), 'full shape is meta or one CUDA device only')
    from .recipes import SPARK_DEFAULT_RECIPE, configure, validate
    recipe_id = validate(SPARK_DEFAULT_RECIPE if recipe_id is None else recipe_id)
    if device != 'meta':
        configure(recipe_id)
    with torch.device(device):
        return Fine3Model(config, runtimes, recipe_id, optimized_recipe=optimized_recipe)


def model_specs(model):
    specs = {}
    for name, value in model.state_dict().items():
        axes = (('expert', 'rank', 'input') if name.endswith(('up_A', 'dn_A')) else
                ('expert', 'output', 'rank') if name.endswith(('up_B', 'dn_B')) else
                tuple('axis'+str(i) for i in range(value.ndim)))
        specs[name] = TensorSpec(name, str(value.dtype).removeprefix('torch.'), tuple(value.shape), axes)
    return specs


def build_execution(runtime):
    """Repack verified logical bases, preserving each expert's FP32 scales.

    Group1 puts the expert alpha inside the GEMM epilogue, before BF16
    rounding. Multiplying an already rounded BF16 output would be incorrect.
    """
    from .native.compact_f11 import CompactSparseFp4Expert
    from .native.fp4_backend import PackedFP4Backend
    from .native.dense_batched import install_native_backend
    from .native.compact import install_compact_dgrad_backend
    require(not runtime.scale_rows, 'native row-scale epilogue requires a versioned execution recipe')
    state = runtime.state
    bases = []
    for e in range(runtime.n_experts):
        up, down = state.ternary_rows(torch.tensor([e], device=state.device))
        bases.append(CompactSparseFp4Expert(up[0], 1., down[0], 1.))
    parent = PackedFP4Backend(bases, runtime.layer_ordinal*runtime.n_experts)
    install_native_backend(parent)
    install_compact_dgrad_backend(parent)
    return parent


def refresh_native(model, *, runtime=None, forward_cache_bytes=8*2**30):
    from .native.compact_bucket import install_pointer_bucketed
    import types
    require(type(forward_cache_bytes) is int and 0 <= forward_cache_bytes <= 8*2**30,
            'sparse forward cache exceeds qualified bound')
    moes = model.moes if runtime is None else [moe for moe in model.moes if moe.runtime is runtime]
    require(runtime is None or len(moes) == 1, 'synced runtime must identify exactly one native MoE')
    for moe in moes:
        current = moe.runtime
        # Release stale buckets before building the replacement cache.
        moe.packed.forward = types.MethodType(type(moe.packed).forward, moe.packed)
        moe.packed.backend = None
        moe.packed.backend = build_execution(current)
        from .residency import bucket_factory
        # A bounded lossless cache leaves both the canonical received state and
        # the 8 GiB UMA reserve intact. Refresh/sync replaces the owning closure,
        # so a restored or changed base never reuses an old sparse payload.
        install_pointer_bucketed(moe.packed, group_size=1,
                                 backend_factory=bucket_factory(current,
                                     forward_cache_bytes=forward_cache_bytes//len(model.moes)),
                                 retention_policy=0, coalesce_factor_casts=True)
        # Buckets have proved their byte-exact reconstruction before releasing
        # the redundant all-expert transposes. Main's packed source is canonical.
        del moe.packed.backend.compact_transpose_banks
        moe.packed.backend.projections.clear()
        moe.packed.backend.bases.clear()



def native_fine3_bindings(*, model, coordinator, bridge, numerics, trunk_optimizer,
                          learning_rate, prepare_documents, trunk_max_grad_norm,
                          extra_state=None, accumulation=1, discard_callback=None,
                          apply_trunk_rate=None, canonical_faa=False,
                          sr_run_seed=None, run_genesis_id=None, sr_kernels_installed=False,
                          optimized_recipe=False, microbatch_rows=None,
                          ordered_reductions=False):
    """Bind actual main optimizer/bridge/codec objects to the full tuned graph.

    learning_rate(step, productive_tokens) is the authenticated main scheduler;
    prepare_documents(TokenBatch) supplies authenticated row boundaries.
    extra_state includes durable intake/router/EF/grant state from the mount.
    """
    from mesh.model.federated_relora import FederatedReLoRAAdamW
    from .graph.attention import AttentionLayer, MSAAttentionLayer
    from .checkpoint import LogicalBankCheckpoint
    from .recipes import head_chunk, SPARK_FLEX_RECIPE
    from . import recipes
    from .graph import doc_context
    from .graph.eda import EDALayer
    import os
    require(type(optimized_recipe) is bool, 'boolean optimized_recipe flag required')
    require(callable(discard_callback), 'native bindings require external alias discard')
    require(isinstance(model, Fine3Model) and isinstance(coordinator.optimizer, FederatedReLoRAAdamW)
            and bridge.coordinator is coordinator and numerics.bridge is bridge, 'main authority objects required')
    require(bool(getattr(model, 'optimized_recipe', False)) == optimized_recipe,
            'model optimized_recipe differs from native_fine3_bindings flag')
    require(tuple(m.runtime for m in model.moes) == tuple(coordinator.runtimes), 'runtime aliases differ')
    require(coordinator.local_group_size == 1, 'main coordinator must use a real one-rank process group')
    require(callable(learning_rate) and callable(prepare_documents), 'main schedule and corpus metadata required')
    require(apply_trunk_rate is None or callable(apply_trunk_rate), 'main group LR application required')
    require(type(trunk_max_grad_norm) is float and trunk_max_grad_norm >= 0,
            'authenticated main trunk clipping rule required')
    os.environ['MESH_DOCMASK'] = '1'
    require(all(doc_context.effective_components().values()), 'all document-mask components required')
    for key, default, expected in (
            ('MESH_MSA_KV_PRECISION', 'bf16', 'bf16'),
            ('FMHA_SM120_QSTAT_IMPL', 'triton', 'triton'),
            ('MSA_FORCE_TORCH', '0', '0'), ('MESH_MSA_SM120_QSTAT', '1', '1'),
            ('MSA_USE_FP4_INDEXER', '0', '0'), ('MSA_USE_PROXY_SELECTOR', '0', '0')):
        require(os.environ.get(key, default) == expected, 'unsupported native execution override: '+key)
    require(not any(k.startswith('SPARKNET_') and k.endswith('_PREBUILT') for k in os.environ),
            'research prebuilt override refused')
    from contextlib import nullcontext
    model_dev = next(model.parameters()).device
    is_cpu = model_dev.type == 'cpu'
    dev_str = 'cpu' if is_cpu else 'cuda:0'
    if is_cpu:
        from mesh.control import schema as _S
        from mesh.participant.backends.spark_native.optimized_recipe import match_approved_shape
        matched = match_approved_shape(model.config) if optimized_recipe else None
        require(matched is not None and not _S.is_production_launch_eligible(matched),
                'CPU native_fine3_bindings is restricted to non-production registered shapes')
    if optimized_recipe:
        from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
        if sr_run_seed is None and run_genesis_id is not None:
            from mesh.backends.sr_seed import sr_run_seed_from_genesis
            sr_run_seed = sr_run_seed_from_genesis(run_genesis_id)
        require(type(sr_run_seed) is int and not isinstance(sr_run_seed, bool),
                'explicit integer sr_run_seed (or run_genesis_id) required when optimized_recipe=True')
        opt_rec.validate_optimized_trunk_optimizer(trunk_optimizer)
    if not is_cpu:
        from .head import BoundedBF16Head, chunked_loss_sum
        from .native import beta_wgrad, msa_selector
    for index, layer in enumerate(model.layers):
        if isinstance(layer, Fine3MoE):
            layer._faa_gate = f'layers.{index}.router.gate.weight'
            layer._faa_accumulation = accumulation
        if isinstance(layer, MSAAttentionLayer):
            layer._faa_index = index
        if not is_cpu:
            if isinstance(layer, EDALayer): layer.backend = 'fla_kda_2t'
            if isinstance(layer, MSAAttentionLayer): msa_selector.install(layer)
    if not is_cpu:
        beta_wgrad.install(exclude=(model.embed.weight,), embed=(model.embed.weight,))
    adapter_ids = {id(p) for r in coordinator.runtimes for p in r.parameters}
    trunk = [p for p in model.parameters() if id(p) not in adapter_ids]
    require({id(p) for g in trunk_optimizer.param_groups for p in g['params']} == {id(p) for p in trunk},
            'trunk optimizer parameter namespace differs')
    execution_recipe_id = model.execution_recipe_id
    if is_cpu:
        class _CpuLinearHead:
            def __init__(self, weight):
                self.weight = weight
                self.active = False

            def begin_step(self):
                self.active = True

            def end_step(self):
                self.active = False

            def invalidate(self):
                self.active = False

            def __call__(self, h):
                return torch.nn.functional.linear(h.to(self.weight.dtype), self.weight)

        head = _CpuLinearHead(model.lm_head.weight)
        ce_loss_fn = lambda logits, labels: torch.nn.functional.cross_entropy(
            logits.float(), labels.long(), ignore_index=-100, reduction='sum'
        )
        compact_embed_state = None
        opt_head_chunk = 4096
        if optimized_recipe:
            from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
            resolved_mb_rows = opt_rec.default_microbatch_rows(model.config) if microbatch_rows is None else int(microbatch_rows)
        else:
            resolved_mb_rows = 1 if microbatch_rows is None else int(microbatch_rows)
        require(type(resolved_mb_rows) is int and resolved_mb_rows > 0, 'positive microbatch_rows required')
        update_head = True
    elif optimized_recipe:
        from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
        head, ce_loss_fn, compact_embed_state, opt_head_chunk = opt_rec.install_optimized_components_gb10(
            model, coordinator, ordered_reductions=bool(ordered_reductions),
        )
        resolved_mb_rows = opt_rec.default_microbatch_rows(model.config) if microbatch_rows is None else int(microbatch_rows)
        require(type(resolved_mb_rows) is int and resolved_mb_rows > 0, 'positive microbatch_rows required')
        update_head = True
    else:
        head = BoundedBF16Head(model.lm_head.weight)
        ce_loss_fn = None
        compact_embed_state = None
        opt_head_chunk = head_chunk(execution_recipe_id)
        resolved_mb_rows = 1 if microbatch_rows is None else int(microbatch_rows)
        update_head = execution_recipe_id == SPARK_FLEX_RECIPE
        if update_head:
            from .flex_masks import warm_flex_shapes
            warm_flex_shapes(model)
    expected_msa = sum(1 for l in model.layers if isinstance(l, MSAAttentionLayer))
    layout = [None]
    row_offset = [0]

    def prepare_batch(batch):
        layout[0] = prepare_documents(batch).validate(batch)
        row_offset[0] = 0

    def _check_runtime():
        if is_cpu:
            return
        if optimized_recipe and not ordered_reductions:
            from .native import cached_head as _ch
            require(not _ch._dx384_on and not torch.backends.cuda.matmul.allow_tf32,
                    'Spark optimized execution runtime drift')
        else:
            recipes.require_runtime(execution_recipe_id)

    def zero_grad():
        _check_runtime()
        trunk_optimizer.zero_grad(set_to_none=True)
        coordinator.optimizer.zero_grad()
        # GB10 is UMA: return dead gradient/activation slabs before another
        # update rather than keeping physical pages in the allocator cache.
        if not is_cpu:
            torch.cuda.empty_cache()
        for runtime in coordinator.runtimes:
            runtime.step_assignment_counts.zero_()
        # Any aborted forward invalidates its transient head cache.
        if head.active:
            head.invalidate()
        if compact_embed_state is not None:
            compact_embed_state.bank = None

    def loss_sum(inputs, targets, mask, step):
        _check_runtime()
        require(layout[0] is not None and layout[0].sequence == inputs.shape[1] and
                row_offset[0]+inputs.shape[0] <= layout[0].rows, 'batch document metadata missing')
        from .documents import DocumentLayout
        start = row_offset[0]
        row_offset[0] += inputs.shape[0]
        micro_layout = DocumentLayout(layout[0].batch_id, inputs.shape[0], inputs.shape[1],
                                      layout[0].starts[start:row_offset[0]])
        if compact_embed_state is not None:
            if layout[0].rows > resolved_mb_rows:
                # Cap compact embedding bank to one microbatch's tokens so N-row
                # accumulation keeps identical peak UMA memory to N=1; committed
                # into head.pending_grad in finish_microbatch() after each row.
                compact_embed_state.begin(inputs.shape[0] * inputs.shape[1])
            elif start == 0:
                compact_embed_state.begin(layout[0].rows * layout[0].sequence)
        if not update_head or not head.active:
            head.begin_step()
        model.set_documents(micro_layout, mask)
        if is_cpu:
            for moe in model.moes: moe.step_id = step
            for layer in model.layers:
                if isinstance(layer, MSAAttentionLayer): layer.training_step = step
            inputs_eff = inputs
            targets_eff = targets
            if int(model.config.vocab_size) < 201216:
                vsz = int(model.config.vocab_size)
                inputs_eff = inputs.masked_fill(~mask, 0) % vsz
                targets_eff = targets.masked_fill(~mask, 0) % vsz
            hidden = model.forward_hidden(inputs_eff).reshape(inputs_eff.numel(), -1)
            labels = targets_eff.masked_fill(~mask, -100).reshape(-1).contiguous()
            if hidden.shape[0] <= opt_head_chunk:
                result = ce_loss_fn(head(hidden), labels)
            else:
                result = sum(
                    ce_loss_fn(head(hidden[i:i + opt_head_chunk]), labels[i:i + opt_head_chunk])
                    for i in range(0, inputs_eff.numel(), opt_head_chunk)
                )
            auxiliary = [l.last_aux_loss for l in model.layers if isinstance(l, MSAAttentionLayer)]
            require(len(auxiliary) == expected_msa and all(v is not None for v in auxiliary), 'all MSA auxiliary losses required')
            result = result + sum(auxiliary)*mask.sum()
            with torch.no_grad():
                for moe in model.moes:
                    counts = torch.bincount(
                        moe.last_chosen[mask.reshape(-1)].reshape(-1),
                        minlength=int(moe.runtime.n_experts),
                    )
                    moe.runtime.step_assignment_counts.add_(counts.to(moe.runtime.step_assignment_counts))
            return result
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            for moe in model.moes: moe.step_id = step
            for layer in model.layers:
                if isinstance(layer, MSAAttentionLayer): layer.training_step = step
            hidden = model.forward_hidden(inputs).reshape(inputs.numel(), -1)
            labels = targets.masked_fill(~mask, -100).reshape(-1).contiguous()
            if is_cpu:
                if hidden.shape[0] <= opt_head_chunk:
                    result = ce_loss_fn(head(hidden), labels)
                else:
                    result = sum(
                        ce_loss_fn(head(hidden[i:i + opt_head_chunk]), labels[i:i + opt_head_chunk])
                        for i in range(0, inputs.numel(), opt_head_chunk)
                    )
            elif ce_loss_fn is not None:
                result = chunked_loss_sum(head, hidden, labels,
                                          recompute=model._spark_checkpoint_head,
                                          chunk_size=opt_head_chunk,
                                          loss_fn=ce_loss_fn)
            else:
                result = chunked_loss_sum(head, hidden, labels,
                                          recompute=model._spark_checkpoint_head,
                                          chunk_size=opt_head_chunk)
            auxiliary = [l.last_aux_loss for l in model.layers if isinstance(l, MSAAttentionLayer)]
            require(len(auxiliary) == expected_msa and all(v is not None for v in auxiliary), 'all MSA auxiliary losses required')
            result = result + sum(auxiliary)*mask.sum()
        with torch.no_grad():
            if is_cpu:
                for moe in model.moes:
                    counts = torch.bincount(
                        moe.last_chosen[mask.reshape(-1)].reshape(-1),
                        minlength=int(moe.runtime.n_experts),
                    )
                    moe.runtime.step_assignment_counts.add_(counts.to(moe.runtime.step_assignment_counts))
            else:
                from .native.accounting import add_productive_counts
                for moe in model.moes:
                    add_productive_counts(moe.last_chosen, mask, moe.runtime.step_assignment_counts)
        return result

    def eval_loss_sum(inputs, targets, mask, doc_starts, step):
        _check_runtime()
        from .documents import DocumentLayout
        eval_layout = DocumentLayout(0, inputs.shape[0], inputs.shape[1], doc_starts)
        if compact_embed_state is not None:
            compact_embed_state.begin(inputs.shape[0] * inputs.shape[1])
        model.set_documents(eval_layout, mask)
        head.begin_step()
        autocast_ctx = (
            nullcontext()
            if is_cpu
            else torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)
        )
        try:
            with torch.no_grad(), autocast_ctx:
                for moe in model.moes:
                    moe.step_id = step
                for layer in model.layers:
                    if isinstance(layer, MSAAttentionLayer):
                        layer.training_step = step
                inputs_eff = inputs
                targets_eff = targets
                if is_cpu and int(model.config.vocab_size) < 201216:
                    vsz = int(model.config.vocab_size)
                    inputs_eff = inputs.masked_fill(~mask, 0) % vsz
                    targets_eff = targets.masked_fill(~mask, 0) % vsz
                hidden = model.forward_hidden(inputs_eff).reshape(inputs_eff.numel(), -1)
                labels = targets_eff.masked_fill(~mask, -100).reshape(-1).contiguous()
                if is_cpu:
                    if hidden.shape[0] <= opt_head_chunk:
                        return ce_loss_fn(head(hidden), labels)
                    return sum(
                        ce_loss_fn(head(hidden[i:i + opt_head_chunk]), labels[i:i + opt_head_chunk])
                        for i in range(0, inputs_eff.numel(), opt_head_chunk)
                    )
                if ce_loss_fn is not None:
                    return chunked_loss_sum(head, hidden, labels,
                                            recompute=False,
                                            chunk_size=opt_head_chunk,
                                            loss_fn=ce_loss_fn)
                return chunked_loss_sum(head, hidden, labels,
                                        recompute=False,
                                        chunk_size=opt_head_chunk)
        finally:
            head.invalidate()
            if compact_embed_state is not None:
                compact_embed_state.bank = None

    def optimizer_step(step, actual_tokens):
        finish_head()
        lr = learning_rate(step, actual_tokens)
        require(type(lr) is float and lr > 0, 'positive authenticated learning rate required')
        rewarm_fn = getattr(optimizer_step, 'trunk_rewarm_scale', None)
        scale = 1.0
        trunk_lr = lr
        if callable(rewarm_fn):
            scale = float(rewarm_fn(int(step) + 1))
            require(0.0 <= scale <= 1.0, 'trunk rewarm scale must lie in [0, 1]')
            trunk_lr = lr * scale
        optimizer_step.last_lr = float(trunk_lr)
        optimizer_step.last_schedule_lr = float(lr)
        optimizer_step.last_rewarm_scale = float(scale)
        optimizer_step.last_clock_served = getattr(learning_rate, 'last_clock_served', None)
        if apply_trunk_rate is None:
            for group in trunk_optimizer.param_groups: group['lr'] = trunk_lr
        else:
            apply_trunk_rate(trunk_lr)
        # Main retains its own adapter clipping, optimizer, inactivity and rewarm.
        if trunk_max_grad_norm:
            torch.nn.utils.clip_grad_norm_(trunk, trunk_max_grad_norm, error_if_nonfinite=True)
        with torch.no_grad():
            if coordinator.runtimes:
                _steps = [rt.step_assignment_counts for rt in coordinator.runtimes]
                torch._foreach_add_([rt.assignment_counts for rt in coordinator.runtimes], _steps)
                torch._foreach_add_([rt.total_assignment_counts for rt in coordinator.runtimes], _steps)
        trunk_optimizer.step()
        if optimized_recipe and not is_cpu:
            from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
            opt_rec.clear_step_caches()
        coordinator.optimizer.step(lr)
        with torch.no_grad():
            q_routers = [moe.router for moe in model.moes if moe.router.load_balancing == 'quantile']
            if q_routers:
                counts = torch.stack([r.qb_beta_count.reshape(()) for r in q_routers]).tolist()
                for router, cnt in zip(q_routers, counts, strict=True):
                    if cnt > 0:
                        if not canonical_faa:
                            router.apply_quantile_balance_target(router.qb_beta_accum/router.qb_beta_count)
                        router.qb_beta_accum.zero_(); router.qb_beta_count.zero_()
    optimizer_step.last_lr = None
    optimizer_step.last_schedule_lr = None
    optimizer_step.last_rewarm_scale = None
    optimizer_step.last_clock_served = None
    optimizer_step.trunk_rewarm_scale = None

    def finish_head():
        if head.active:
            head.end_step()

    def finish_microbatch():
        if compact_embed_state is not None and compact_embed_state.bank is not None and layout[0] is not None and layout[0].rows > resolved_mb_rows:
            require(
                head.pending_grad is not None,
                'compact embedding microbatch commit requires active BF16 head pending_grad',
            )
            compact_embed_state.commit(head.pending_grad)
        if not update_head:
            finish_head()
        # Mixed document lengths leave differently sized dead SDPA slabs.
        # Return those between microbatches before physical UMA, including
        # host state, reaches the external reserve. Uniform smoke stays below
        # this watermark. Live tensors and every numerical operation survive.
        if not is_cpu and torch.cuda.memory_reserved() > model._spark_reclaim_reserved_gib*2**30:
            torch.cuda.empty_cache()

    from .streaming import CoordinatorCheckpoint, ResidentExport
    from .checkpoint import TorchOptimizerCheckpoint
    objects = dict(model=model, optimizer=ResidentExport(coordinator.optimizer), trunk_optimizer=TorchOptimizerCheckpoint(trunk_optimizer),
                   coordinator=CoordinatorCheckpoint(coordinator), bridge=bridge)
    for index, runtime in enumerate(coordinator.runtimes): objects['runtime_'+str(index)] = ResidentExport(runtime)
    for index, runtime in enumerate(coordinator.runtimes): objects['bank_'+str(index)] = LogicalBankCheckpoint(runtime.state)
    if optimized_recipe:
        from mesh.participant.backends.spark_native.optimized_recipe import SRSeedState
        objects['sr_state'] = SRSeedState(int(sr_run_seed))
    require(not (set(extra_state or {}) & set(objects)), 'checkpoint object name collision')
    objects.update(extra_state or {})
    order = (
        ('coordinator',)
        + tuple(n for n in objects if n.startswith('bank_'))
        + tuple(n for n in objects if n.startswith('runtime_'))
        + ('model', 'optimizer', 'trunk_optimizer', 'bridge')
        + (('sr_state',) if optimized_recipe else ())
        + tuple(extra_state or {})
    )
    if is_cpu:
        from .packed import cpu_reference_backend, cpu_ternary_backend

        def _refresh_cpu_moe(moe):
            state = moe.runtime.state
            eids = torch.arange(moe.runtime.n_experts, device=state.device, dtype=torch.long)
            up_c, dn_c = state.ternary_rows(eids)
            up_cpu, dn_cpu = up_c.to('cpu'), dn_c.to('cpu')
            a_up = state.a_up.detach().float().to('cpu')
            a_dn = state.a_dn.detach().float().to('cpu')
            if up_cpu.numel() + dn_cpu.numel() <= 1_000_000:
                moe.packed.backend = cpu_reference_backend(up_cpu, dn_cpu, a_up, a_dn)
            else:
                moe.packed.backend = cpu_ternary_backend(up_cpu, dn_cpu, a_up, a_dn)

        def refresh_execution():
            if head.active:
                head.invalidate()
            for moe in model.moes:
                _refresh_cpu_moe(moe)

        def refresh_synced(index, expert):
            _refresh_cpu_moe(model.moes[index])
    elif optimized_recipe:
        def refresh_execution():
            if head.active:
                head.invalidate()
            from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
            opt_rec.refresh_grouped_execution(model)

        def refresh_synced(index, expert):
            from mesh.participant.backends.spark_native import optimized_recipe as opt_rec
            opt_rec.refresh_grouped_synced(model, index, expert)
    else:
        def refresh_execution():
            # Execution caches are outside the exact checkpoint. A restored open
            # accumulation window must not inherit an aborted forward's pending head.
            head.invalidate()
            refresh_native(model)

        refresh_synced = lambda index, expert: refresh_native(model, runtime=coordinator.runtimes[index])
    if is_cpu:
        has_sr_kernels = bool(optimized_recipe) or bool(sr_kernels_installed)
    else:
        from .native import cached_head as _cached_head_mod
        has_sr_kernels = (
            bool(optimized_recipe)
            or bool(sr_kernels_installed)
            or bool(getattr(_cached_head_mod._HeadChunk, '_sr_kernel_installed', False))
            or any(getattr(m, '_sr_kernel_installed', False) for m in model.modules())
        )
    if has_sr_kernels:
        require(type(sr_run_seed) is int and not isinstance(sr_run_seed, bool),
                'explicit integer sr_run_seed required when SR kernels are installed')
        from mesh.backends.sr_seed import sr_seed_context
        _run_seed = int(sr_run_seed)
        def microbatch_scope(update, microbatch):
            return sr_seed_context(run_seed=_run_seed, update=int(update), microbatch=int(microbatch))
    else:
        microbatch_scope = None
    return LearnerBindings(model, objects, order, zero_grad, loss_sum, optimizer_step,
                           numerics, refresh_execution, device=dev_str, prepare_batch=prepare_batch,
                           refresh_synced=refresh_synced,
                           microbatch_rows=resolved_mb_rows, finish_microbatch=finish_microbatch, accumulation=accumulation,
                           after_backward=finish_head,
                           accumulation_tensors={
                               **{f'assign/{i}': r.step_assignment_counts for i, r in enumerate(coordinator.runtimes)},
                               **{f'router/{i}/{n}': getattr(m.router, n) for i, m in enumerate(model.moes)
                                  for n in ('qb_beta_accum', 'qb_beta_count') if getattr(m.router, n) is not None}},
                           discard_callback=discard_callback, execution_recipe_id=execution_recipe_id,
                           microbatch_scope=microbatch_scope, optimized_recipe=optimized_recipe,
                           ordered_reductions=bool(ordered_reductions), eval_loss_sum=eval_loss_sum)
