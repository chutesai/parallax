"""Persistent full-shape native learner with bounded canonical tensor staging.

No imports initialize Metal until explicit construction. The supervisor owns
all transport, signing, grants, clock, stop fences and checkpoint authority.
"""
from copy import deepcopy
import hashlib
import math
import time
from functools import wraps
from contextlib import nullcontext

from mesh.runtime.fleet_formats.adapters import COMPONENTS
from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, pack, unpack, require
from . import eda, frozen
from .accumulation import GradientWindow, RouterLookup
from .checkpoint import CHUNK_ELEMENTS, Record
from .native import preflight_environment, from_device, to_device, configure_resident_device
from .optimizer import MainOptimizer, recipe_id
from .research_loader import LOCK, load_research


def serialized(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        with LOCK:
            return function(self, *args, **kwargs)
    return call


def without_allocator_cache(function):
    @wraps(function)
    def call(*args, **kwargs):
        import mlx.core as mx
        previous = mx.set_cache_limit(0)
        mx.clear_cache()
        try:
            return function(*args, **kwargs)
        finally:
            mx.set_cache_limit(previous)
    return call


def _allocator_cache_cap(effective_fast):
    """GiB of freed buffers the device allocator may keep: the learner's own choice if it made one
    (mesh/participant/local_options.py), else what it always was."""
    from mesh.participant import local_options
    chosen = int(local_options.get('mlx_allocator_cache_gib'))
    if chosen >= 0:
        return chosen
    return 8 if effective_fast else None


def _clear_step_weight_caches():
    """Clear derived read-only quantized/BF16 weight caches (never mutates params)."""
    from . import head_fast_metal, head_i8_metal, nax_grouped_experts, nax_i8_dense
    nax_i8_dense.clear_dense_i8_cache()
    nax_grouped_experts.clear_adapter_bf16_cache()
    head_i8_metal.clear_head_i8_cache()
    head_fast_metal.clear_head_cache()


def _configure(model, *, optimized_recipe=False):
    model.checkpoint, model.gdn_backend = True, 'metal'
    model.expert_buckets, model.expert_capacity_mode = True, 'compact'
    n_sh = int(model.c.get('n_shared_experts') or 0)
    sf = int(model.c.get('shared_expert_intermediate_size') or 0)
    model.save_expert_activations = True if optimized_recipe else bool(n_sh and sf)
    # EDA uses two delta-scan ticks per token. The old saved-GDN wrapper has
    # different projections and must never see EDA parameters; under
    # optimized_recipe, eda_fast.capture_saved_eda replaces gdn_saved_layer.capture.
    model.save_gdn_activations = bool(optimized_recipe)
    model.retained_mixers = 'W*' if optimized_recipe else ''
    model.retained_recurrent_layers = ()
    model.streamed_up_transpose = False
    model.bar_backend = 'native-order-fused-v7-saved-rms-da' if int(model.c.get('d_model', 2048)) == 2048 else 'native'
    model.head_chunk = 4096 if optimized_recipe else 1024


def projection(words, alpha, *, retain_transpose):
    import mlx.core as mx
    require(isinstance(words, mx.array) and words.dtype == mx.uint32, 'packed device uint32 words required')
    require(type(alpha) is float and math.isfinite(alpha) and alpha > 0, 'invalid authoritative scale')
    # No rounding of a canonical FP32 scale into a BF16 QMM plane.
    import struct
    require(struct.unpack('<I', struct.pack('<f', alpha))[0] & 65535 == 0,
            'QMM scale must be exactly BF16 representable; request MP2-SCALE')
    ternary = load_research('ternary')
    p = ternary.TernaryProjection(words, alpha)
    # The constructor copies mx.array inputs. Received candidate banks already
    # own immutable, readback-verified device storage; a second full bank copy
    # during atomic restore would retain another ~14.4 GiB until the swap.
    p.words = words
    full = p.scales.shape
    p.scales = mx.broadcast_to(mx.full(full[1:], alpha, mx.bfloat16), full)
    p.biases = mx.broadcast_to(mx.full(full[1:], -alpha, mx.bfloat16), full)
    p.jit_transpose = True
    if retain_transpose:
        p.transpose_words = load_research('packing').transpose2(p.words)
        shape = (*p.transpose_words.shape[:-1], p.transpose_words.shape[-1]//4)
        p.transpose_scales = mx.broadcast_to(mx.full(shape[1:], alpha, mx.bfloat16), shape)
        p.transpose_biases = mx.broadcast_to(mx.full(shape[1:], -alpha, mx.bfloat16), shape)
        p.jit_transpose = False
    mx.eval(p.arrays())
    return p


def projection_factory(recipe):
    if recipe['version'] == 'main-mlx-v1':return projection
    from .projections import FORMAT, FP32ScaleProjection
    require(recipe['version'] == 'main-mlx-v2' and recipe['projection'] == FORMAT,
            'unsupported native projection recipe')
    return FP32ScaleProjection


def expert_scale(projection_, expert):
    from .projections import FP32ScaleProjection
    if type(projection_) is FP32ScaleProjection:
        projection_.read_scales()
        return projection_.alpha[expert]
    return projection_.alpha


class ResidentSession:
    """One native rank; step candidates commit only after the final guard.

    `warm` contains all twelve canonical components; optimizer leaves use
    explicit array references, preserved by checkpoint composition. No fresh
    state is substituted on restore/install. No owner eligibility is inferred.
    """
    @classmethod
    @serialized
    def from_canonical(cls, *, authority, recipe, read_tensor, read_expert, identities,
                       checksums, read_optimizer, warm, counters, accumulation=1,
                       config=None, optimized_recipe=False, ordered_reductions=False,
                       macperf_fast=False, configure_device=None, **fast_opts):
        """Stream an authenticated initializer/export; never seed production.

        Callbacks read locally verified received bytes. identities/checksums
        are pinned by the supervisor independently of those callbacks. An
        expert reader yields CanonicalExpert with logical ternary+scales/carry
        and canonical factors; checksum uses current FRS2, not a role hash.
        FRS3 row scales need MP2-SCALE rather than being silently rounded.
        """
        require(type(optimized_recipe) is bool, 'boolean optimized_recipe required')
        require(type(ordered_reductions) is bool, 'boolean ordered_reductions required')
        require(not ordered_reductions or optimized_recipe, 'ordered_reductions requires optimized_recipe=True')
        effective_fast = bool(macperf_fast or optimized_recipe)
        use_dev = effective_fast if configure_device is None else bool(configure_device)
        if use_dev:
            preflight_environment(configure_buffer_defaults=True)
        else:
            preflight_environment()
        import mlx.core as mx
        if use_dev:
            configure_resident_device(mx, cache_cap_gib=_allocator_cache_cap(effective_fast))
        import numpy as np
        from .codec import pair8_bytes
        from mesh.runtime.federated_relora_state import federated_expert_state_checksum
        import torch
        c = frozen.config() if config is None else deepcopy(config)
        frozen.validate(c, allow_optimized_shapes=optimized_recipe)
        specs = frozen.parameter_specs(c)
        pattern = str(c['hybrid_override_pattern'])
        n_experts = int(c['n_routed_experts'])
        from .optimizer import validate_recipe
        validate_recipe(recipe, specs)
        construct_projection = projection_factory(recipe)
        per_expert = recipe['version'] == 'main-mlx-v2'
        slots = {(i, e) for i, k in enumerate(pattern) if k == 'E' for e in range(n_experts)}
        require(set(identities) == set(checksums) == slots, 'independent full expert authority required')
        hybrid, ternary = load_research('hybrid'), load_research('ternary')
        model = hybrid.AppleHybrid.__new__(hybrid.AppleHybrid)
        model.c, model.pattern, model.params, model.experts, model.beta = c, pattern, {}, {}, {}
        metadata = {}
        for n, s in specs.items():
            if '.experts.' in n:
                continue
            value = read_tensor(n)
            require(type(value) is TensorBytes and (value.dtype, value.shape) == (s.dtype, s.shape), 'initializer tensor differs: ' + n)
            model.params[n] = to_device(value)
            mx.eval(model.params[n])
        for layer in sorted({i for i, _ in slots}):
            words, factors, alphas = [[], []], {n: [] for n in frozen.FACTORS}, None
            expert_alphas = [[], []]
            width = specs[f'layers.{layer}.experts.up_A'].shape[-1]
            hidden = specs[f'layers.{layer}.experts.up_B'].shape[-2]
            for expert in range(n_experts):
                e = read_expert(layer, expert)
                from .codec import CanonicalExpert
                require(type(e) is CanonicalExpert, 'receiver-mapped canonical expert required')
                key = (layer, expert)
                require(e.identity == identities[key] and e.checksum == checksums[key], 'initializer expert identity/checksum differs')
                require(e.scales.dtype == 'float32' and e.scales.shape == (2,), 'FRS3 scales require MP2-SCALE')
                codes = []
                for j, (direction, shape) in enumerate((('up', (hidden, width)), ('down', (width, hidden)))):
                    t = e.codes[direction]
                    require(t.dtype == 'int8' and t.shape == shape, 'initializer projection orientation differs')
                    require(pair8_bytes(t.data) == e.pair8[direction], 'initializer canonical pair8 differs')
                    codes.append(t.data)
                    words[j].append(mx.array(ternary.pack2(np.frombuffer(t.data, np.int8).reshape(shape)), dtype=mx.uint32))
                digest = federated_expert_state_checksum(torch.frombuffer(bytearray(b''.join(codes)), dtype=torch.int8),
                    torch.frombuffer(bytearray(e.scales.data), dtype=torch.float32),
                    torch.frombuffer(bytearray(e.carry.data), dtype=torch.float32) if e.carry.data else torch.empty(0),
                    scale_version=e.identity.scale_version)
                require(digest == checksums[key], 'initializer FRS content differs')
                metadata[key] = (e.identity.__dict__, e.checksum, e.scales, e.carry)
                scale = tuple(float(x) for x in np.frombuffer(e.scales.data, '<f4'))
                require(per_expert or alphas is None or scale == alphas,
                        'nonuniform QMM scale requires a signed FP32 projection recipe')
                alphas = scale
                for j in range(2):expert_alphas[j].append(scale[j])
                for n in frozen.FACTORS:
                    t = e.factors[n]
                    shape = specs[f'layers.{layer}.experts.{n}'].shape[1:]
                    require(t.dtype == 'float32' and t.shape == shape, 'initializer factor orientation differs')
                    factors[n].append(to_device(t))
                mx.eval(words, factors)
            model.experts[layer] = ternary.AppleExpertLayer(
                construct_projection(mx.stack(words[0]), tuple(expert_alphas[0]) if per_expert else alphas[0],
                                     retain_transpose=not optimized_recipe),
                construct_projection(mx.stack(words[1]), tuple(expert_alphas[1]) if per_expert else alphas[1],
                                     retain_transpose=False), {}, metal_routing=True)
            for n, rows in factors.items():
                model.params[f'layers.{layer}.experts.{n}'] = mx.stack(rows)
            beta = read_tensor(f'layers.{layer}.router_beta')
            require(beta.dtype == 'float32' and beta.shape == (n_experts,), 'initializer router state differs')
            model.beta[layer] = to_device(beta)
            mx.eval(model.params, model.beta)
            # The per-expert arrays this layer was stacked from are free now; without this the
            # allocator keeps them for reuse (up to its cap) while the next layers are built.
            del words, factors
            mx.clear_cache()
        optimizer_state = read_optimizer(specs, recipe)
        mx.clear_cache()
        return cls(model=model, authority=authority, recipe=recipe, optimizer_state=optimizer_state,
                   expert_metadata=metadata, warm=warm, counters=counters, accumulation=accumulation,
                   optimized_recipe=optimized_recipe, ordered_reductions=ordered_reductions,
                   macperf_fast=macperf_fast, configure_device=use_dev, **fast_opts)

    def __init__(self, *, model, authority, recipe, optimizer_state, expert_metadata, warm,
                 counters=None, accumulation=1, optimized_recipe=False, ordered_reductions=False,
                 macperf_fast=False, configure_device=None, fused_adamw=None, compiled_muon=None, fused_clip=None,
                 fused_accumulate=None, async_eval=None, reuse_router_observations=None,
                 defer_warm_refresh=None, disable_cache_on_restore=None,
                 consume_gradients=None, optimizer_batch_bytes=None,
                 emit_price_boundaries=None, use_sr_seed_context=None, sr_run_seed=None,
                 muon_ns_dtype=None, allow_family_config=False):
        require(type(optimized_recipe) is bool, 'boolean optimized_recipe required')
        require(type(ordered_reductions) is bool, 'boolean ordered_reductions required')
        require(not ordered_reductions or optimized_recipe, 'ordered_reductions requires optimized_recipe=True')
        self.optimized_recipe = optimized_recipe
        self.ordered_reductions = ordered_reductions
        effective_fast = bool(macperf_fast or optimized_recipe)
        flag = lambda explicit: effective_fast if explicit is None else bool(explicit)
        self._configure_device = flag(configure_device)
        self._fused_accumulate = flag(fused_accumulate)
        self._async_eval = flag(async_eval)
        self._reuse_router_observations = flag(reuse_router_observations)
        self._defer_warm_refresh = flag(defer_warm_refresh)
        self._disable_cache_on_restore = flag(disable_cache_on_restore)
        self._consume_gradients = flag(consume_gradients)
        self._emit_price_boundaries = flag(emit_price_boundaries)
        self._use_sr_seed_context = bool(optimized_recipe) if use_sr_seed_context is None else bool(use_sr_seed_context)
        if self._use_sr_seed_context:
            require(type(sr_run_seed) is int, 'explicit integer sr_run_seed required when use_sr_seed_context is enabled')
            self._sr_run_seed = int(sr_run_seed)
        else:
            self._sr_run_seed = None if sr_run_seed is None else int(sr_run_seed)
        if self._configure_device:
            preflight_environment(configure_buffer_defaults=True)
        else:
            preflight_environment()
        import mlx.core as mx
        if self._configure_device:
            configure_resident_device(mx, cache_cap_gib=_allocator_cache_cap(effective_fast))
        frozen.validate(model.c, allow_optimized_shapes=bool(optimized_recipe or allow_family_config))
        self.config = deepcopy(model.c)
        self.pattern = str(self.config['hybrid_override_pattern'])
        self.num_experts = int(self.config['n_routed_experts'])
        self.specs = frozen.parameter_specs(self.config)
        require(set(model.params) == set(self.specs), 'full frozen parameter inventory required')
        require(all(tuple(model.params[n].shape) == s.shape and model.params[n].dtype == mx.float32
                    for n, s in self.specs.items()), 'frozen master shape/dtype differs')
        layers = {i for i, k in enumerate(self.pattern) if k == 'E'}
        require(set(model.experts) == set(model.beta) == layers, 'full expert/router replica required')
        for i, layer in model.experts.items():
            # These are the immutable installed specs, also used for
            # every initializer tensor above; a descriptor cannot choose them.
            width = self.specs[f'layers.{i}.experts.up_A'].shape[-1]
            hidden = self.specs[f'layers.{i}.experts.up_B'].shape[-2]
            require(width % 16 == hidden % 16 == 0 and
                    layer.up.words.shape == (self.num_experts, hidden, width//16) and
                    layer.dn.words.shape == (self.num_experts, width, hidden//16) and
                    model.beta[i].shape == (self.num_experts,), 'frozen expert geometry differs')
        require(type(authority) is bytes and bool(authority) and set(warm) == set(COMPONENTS), 'authority/all warm components required')
        require(set(expert_metadata) == {(i, e) for i in layers for e in range(self.num_experts)}, 'complete versions/scales/carry metadata required')
        self.expert_metadata = deepcopy(expert_metadata)
        ns_dt = ('fp16' if optimized_recipe else 'fp32') if muon_ns_dtype is None else muon_ns_dtype
        self.optimizer = MainOptimizer(
            recipe, self.specs, xp=mx,
            fused_adamw=flag(fused_adamw),
            compiled_muon=flag(compiled_muon),
            fused_clip=flag(fused_clip),
            emit_price_boundaries=self._emit_price_boundaries,
            muon_ns_dtype=ns_dt,
            batched_muon=self.optimized_recipe,
        )
        self.optimizer.validate_state(model.params, optimizer_state)
        self.model, self.authority, self.recipe = model, authority, deepcopy(recipe)
        self.optimizer_state, self.warm = optimizer_state, deepcopy(warm)
        self.window = GradientWindow(accumulation)
        self.counters = dict(steps=0, productive_tokens=0, input_tokens=0) if counters is None else dict(counters)
        require(set(self.counters) == {'steps', 'productive_tokens', 'input_tokens'} and
                all(type(v) is int and v >= 0 for v in self.counters.values()) and
                self.counters['productive_tokens'] <= self.counters['input_tokens'], 'invalid session counters')
        _configure(model, optimized_recipe=self.optimized_recipe)
        if self.optimized_recipe:
            from . import nax_grouped_experts
            for exp_layer in self.model.experts.values():
                nax_grouped_experts.ensure_nax_banks(exp_layer)
            mx.eval()
        self._active = False
        self._checkpointing = False
        self._started_ns, self._last_boundary_ns = time.monotonic_ns(), time.monotonic_ns()
        self._phase = 'idle'
        self.optimizer_batch_bytes = (
            (512*2**20 if effective_fast else 0) if optimizer_batch_bytes is None else int(optimizer_batch_bytes)
        )
        self.recipe_id = recipe_id(recipe)
        provided_warm = deepcopy(self.warm)
        self._refresh_warm()
        require(provided_warm == self.warm, 'warm references do not bind the complete native state')
        from .rng import prepare
        require(type(self.warm['restart_book']) is dict and type(self.warm['restart_book'].get('rng')) is bytes,
                'accepted raw native RNG missing')
        self._rng = prepare(self.warm['restart_book']['rng'], mx.random.state)

    @serialized
    def activate_rng(self):
        """Publish an accepted candidate's key inside the host commit guard."""
        from .rng import install
        install(self._rng)

    @serialized
    def read_rng(self):
        import mlx.core as mx
        from .rng import capture
        return capture([mx.random.state[0]])


    def _refresh_warm(self):
        # Stable logical references avoid duplicate device/master payloads.
        self.warm['fp32_masters'] = {n: 'param/' + n for n in self.specs}
        self.warm['adapter_weights'] = {n: 'param/' + n for n in self.specs if '.experts.' in n}
        self.warm['optimizer_moments'] = {n: {k: tuple(f'optim/{n}/{k}/{i}' for i in range(len(v)))
                                                if type(v) is tuple else f'optim/{n}/{k}'
                                              for k, v in s.items() if k != 'step'}
                                          for n, s in self.optimizer_state.items()}
        self.warm['optimizer_steps'] = {n: 'optim/' + n + '/step' for n in self.optimizer_state}
        self.warm['adapter_optimizer'] = {n: self.warm['optimizer_moments'][n]
                                           for n in self.specs if '.experts.' in n}
        self.warm['router_balancing'] = {i: 'router/' + str(i) for i in self.model.beta}

    @serialized
    def step(self, documents, *, identity, rates, boundary=lambda _: None, commit_guard=nullcontext, backward_journal=None):
        import mlx.core as mx
        documents.convert(identity)
        require(identity == type(identity).production(), 'native grant batch must use frozen corpus identity')
        require(not self._active and not self._checkpointing, 'native session is already computing/checkpointing')
        owner = getattr(self, 'owner', None)
        dense_owner = owner
        if owner is not None:
            from mesh.control import schema as _S
            require(not owner._tainted and not owner._stopped,
                    'productive owned MLX step requires healthy mounted owner')
            if owner.execution is None and _S.legacy_trunk_home_enabled(owner.run):
                dense_owner = None
            else:
                require(owner.execution is not None and '__owner__' in rates,
                        'productive owned MLX step requires its signed dense optimizer source')
        if documents.tokens.actual_tokens == 0:
            with commit_guard():
                boundary('native-commit')
                self.counters['input_tokens'] += documents.tokens.input_tokens
            return dict(loss=None, actual_tokens=0, steps=self.counters['steps'], optimizer_committed=False)
        from .rng import capture, install
        previous_rng = [mx.random.state[0]]
        accepted = False
        self._active = True
        callback = boundary
        forward_layers, forwards = len(self.pattern), [0]
        drop_row_planes = bool(getattr(self, 'optimized_recipe', False))
        def boundary(phase):
            self._phase, self._last_boundary_ns = phase, time.monotonic_ns()
            if drop_row_planes and phase == 'forward':
                forwards[0] += 1
                if forwards[0] == forward_layers:
                    # The last layer's forward is done: the row planes of the dense weights (the
                    # forward's int8 copies) are not read again unless a backward re-runs a
                    # product, which rebuilds the same plane.  The head and the first backward
                    # steps are where the step's memory peaks.
                    from . import nax_i8_dense
                    nax_i8_dense.clear_dense_row_planes()
            callback(phase)
        emit_price = getattr(self, '_emit_price_boundaries', False)
        fused_accum = getattr(self, '_fused_accumulate', False)
        async_eval = getattr(self, '_async_eval', False)
        consume_grads = getattr(self, '_consume_gradients', False)
        defer_warm = getattr(self, '_defer_warm_refresh', False)
        use_sr = getattr(self, '_use_sr_seed_context', False)
        opt_batch_bytes = getattr(self, 'optimizer_batch_bytes', 0)
        try:
            if emit_price:
                boundary('price:rng-install-start')
            with commit_guard():
                install(self._rng)
            if emit_price:
                boundary('price:rng-installed')
            with LOCK:
                hybrid = load_research('hybrid')
                original = hybrid.gdn
                orig_linear = hybrid.linear
                orig_sel_capture = None
                orig_gdn_capture = None
                sel_mod = gdn_saved_mod = dense_mod = None
                if getattr(self, 'optimized_recipe', False):
                    from . import eda_fast, nax_i8_dense, nax_i8_grouped
                    sel_mod = load_research('saved_expert_layer')
                    gdn_saved_mod = load_research('gdn_saved_layer')
                    dense_mod = nax_i8_dense
                    orig_sel_capture = sel_mod.capture
                    orig_gdn_capture = gdn_saved_mod.capture
                    hybrid.gdn = eda_fast.body_fast
                    hybrid.linear = nax_i8_dense.linear_nax_i8
                    nax_i8_dense.reset_dense_sr_counter()
                    gdn_saved_mod.capture = eda_fast.capture_saved_eda
                    sel_mod.capture = nax_i8_grouped.capture_nax_i8_grouped
                else:
                    hybrid.gdn = eda.body
                try:
                    from .projections import execution
                    from mesh.runtime.fleet_native_faa_samples import recording
                    if use_sr:
                        from mesh.backends.sr_seed import sr_seed_context
                        sr_seed = getattr(self, '_sr_run_seed', None)
                        require(type(sr_seed) is int, 'explicit integer sr_run_seed required when use_sr_seed_context is enabled')
                        sr_scope = sr_seed_context(
                            run_seed=int(sr_seed),
                            update=int(self.counters['steps']),
                            microbatch=int(self.window.microsteps),
                        )
                    else:
                        sr_scope = nullcontext()
                    with execution(self.recipe), recording(backward_journal, self, documents.tokens, from_device), sr_scope:
                        computed = self._gradients(documents, boundary, dense_owner=dense_owner)
                    gradients, targets, counts, loss = computed[:4]
                    dense = computed[4] if len(computed) == 5 else None
                    require(dense_owner is None or type(dense) is dict, 'actual native dense gradients missing')
                    if emit_price:
                        boundary('price:gradients-ready')
                    if fused_accum:
                        from .accumulation_metal import add
                        window = self.window.stage(gradients, counts, targets, documents.tokens.actual_tokens,
                                                   owner_gradients=dense, accumulate=add)
                    else:
                        window = self.window.stage(gradients, counts, targets, documents.tokens.actual_tokens,
                                                   owner_gradients=dense)
                    if dense_owner is not None:
                        dense_owner.validate_window(window)
                    if async_eval:
                        mx.async_eval(window.arrays())
                    else:
                        mx.eval(window.arrays())
                    if emit_price:
                        boundary('price:window-ready')
                    # The submitted window owns the gradient candidate. The
                    # final drain still precedes every guarded publication.
                    del gradients
                    params, optim, prices = self.model.params, self.optimizer_state, dict(self.model.beta)
                    next_owner = owner
                    if window.ready:
                        # Release derived read-only weight caches before the transactional
                        # optimizer step allocates candidate params/moments (prevents pinning
                        # stale FP32 embed/adapter masters and ~4.4 GiB of int8/bf16 caches
                        # across the optimizer peak on fine3_p20).
                        if getattr(self, 'optimized_recipe', False):
                            _clear_step_weight_caches()
                        if backward_journal is not None:
                            from mesh.runtime.fleet_native_faa_backward import ReplayBackward, observe
                            args = dict(step=self.counters['steps'], tokens=window.tokens,
                                        batch_id=documents.tokens.batch_id, gradients=window.gradients)
                            if type(backward_journal) is ReplayBackward:
                                backward_journal.capture(self, **args)
                            else:
                                observe(backward_journal, self, **args)
                            boundary('native-backward-captured')
                        pending, pending_bytes = [], 0
                        require(type(opt_batch_bytes) is int and
                                0 <= opt_batch_bytes <= 512*2**20, 'optimizer evaluation batch exceeds bound')
                        def evaluate(parameter, state):
                            nonlocal pending, pending_bytes
                            if opt_batch_bytes == 0:
                                mx.eval(parameter, state)
                                return
                            pending.extend((parameter, state))
                            pending_bytes += parameter.nbytes
                            # A tensor is indivisible: the tied head exceeds
                            # this submission threshold and goes alone.
                            if pending_bytes >= opt_batch_bytes:
                                mx.async_eval(pending)
                                pending, pending_bytes = [], 0
                        active = {n: window.counts.get(int(n.split('.')[1]), mx.zeros((self.num_experts,), mx.int32)) > 0
                                  for n in self.specs if '.experts.' in n}
                        from mesh.control.native_faa_paging import accepted_work
                        canonical_faa = owner is not None and accepted_work(owner.run)
                        params, optim = self.optimizer.update(params, window.gradients, optim,
                            active=active, rates={n: rates[n] for n in self.specs}, boundary=boundary,
                            **({'canonical_faa': True} if canonical_faa else {}),
                            evaluate=evaluate,
                            consume_gradients=consume_grads)
                        if pending:
                            mx.async_eval(pending)
                        if emit_price:
                            boundary('price:submitted')
                        if dense_owner is not None:
                            next_owner = dense_owner.stage_optimizer(window, rates=rates, boundary=boundary)
                        if not canonical_faa:
                            prices.update({i: hybrid.quantile_commit(self.model.beta[i], t/window.samples[i],
                                            self.recipe['router_ema']) for i, t in window.targets.items()})
                        if emit_price:
                            boundary('price:router-enqueued')
                    mx.eval(params, optim, prices, window.arrays())
                    mx.synchronize()
                    if emit_price:
                        boundary('price:drained')
                    next_rng = [mx.random.state[0]]
                    next_rng_bytes = capture(next_rng)
                    if emit_price:
                        boundary('price:rng-captured')
                    committed = window.ready
                    with commit_guard():
                        boundary('native-commit')
                        self.model.params, self.optimizer_state, self.model.beta = params, optim, prices
                        if owner is not None:self.owner = next_owner
                        self.counters['steps'] += int(committed)
                        self.counters['productive_tokens'] += documents.tokens.actual_tokens
                        self.counters['input_tokens'] += documents.tokens.input_tokens
                        if committed:
                            self.last_step_counts = dict(window.counts)
                        self.window = GradientWindow(window.count) if committed else window
                        self._rng = next_rng
                        self.warm['restart_book']['rng'] = next_rng_bytes
                        if dense_mod is not None:
                            # Every microbatch, not only the one that commits: the derived weight
                            # planes (int8 and BF16 copies of the masters, 8.6 GiB at the launch
                            # shape) are exact functions of masters that do not change inside an
                            # accumulation window, so the next microbatch rebuilds the same bytes.
                            # Kept across microbatches they sit beside the gradient window while
                            # the next forward retains its activations.
                            _clear_step_weight_caches()
                        if not defer_warm or committed:
                            self._refresh_warm()
                    accepted = True
                    return dict(loss=loss, actual_tokens=documents.tokens.actual_tokens,
                                steps=self.counters['steps'], optimizer_committed=committed)
                finally:
                    hybrid.gdn = original
                    hybrid.linear = orig_linear
                    if sel_mod is not None and orig_sel_capture is not None:
                        sel_mod.capture = orig_sel_capture
                    if gdn_saved_mod is not None and orig_gdn_capture is not None:
                        gdn_saved_mod.capture = orig_gdn_capture
        finally:
            try:
                if not accepted:
                    install(previous_rng)
                if not accepted or not async_eval:
                    mx.synchronize()
            finally:
                self._active = False
                self._phase = 'idle'

    def progress(self):
        from mesh.node_supervisor.benchmark import Progress
        return Progress(self.counters['productive_tokens'], max(1, time.monotonic_ns()-self._started_ns))

    def health(self):
        return dict(phase=self._phase, last_boundary_ns=self._last_boundary_ns, active=self._active,
                    steps=self.counters['steps'], productive_tokens=self.counters['productive_tokens'])

    def capability_report(self):
        from .package import capability
        return capability(execution_profile='native')

    def _gradients(self, documents, boundary, *, dense_owner=None):
        import mlx.core as mx
        hybrid, driver = load_research('hybrid'), load_research('staged_backward')
        inputs, labels, mask = documents.arrays()
        from .batches import fold_into_vocabulary
        inputs, labels = fold_into_vocabulary(inputs, labels, mask, vocab_size=self.config['vocab_size'],
                                              corpus_vocab=documents.tokens.vocab)
        total, summed, samples, counts, loss = documents.tokens.actual_tokens, {}, {}, {}, 0.
        owner = getattr(self, 'owner', None) if dense_owner is None else dense_owner
        if owner is not None and owner.execution is None:
            owner = None
        dense_sum = {}
        direct_targets = {}
        segments = tuple(documents.segments())
        reuse_obs = getattr(self, '_reuse_router_observations', False)
        eval_fn = mx.async_eval if getattr(self, '_async_eval', False) else mx.eval
        # Quantiles are measured over the entire microbatch, across document
        # segments. Main averages microbatch quantiles, not document quantiles.
        from mesh.runtime.fleet_native_faa_samples import active
        observer = active()
        single_segment = reuse_obs and observer is None and sum(any(mask[start:start+length]) for start, length in segments) == 1
        original_router = hybrid.sigmoid_router
        head_modules = [load_research('staged_head'), load_research('head_configurable')]
        for start, length in segments:
            chosen = [j for j in range(length) if mask[start+j]]
            if not chosen:
                continue
            boundary('document')
            seen = set()
            original_prices = self.model.beta
            tagged_prices = RouterLookup(original_prices)
            self.model.beta = tagged_prices
            def router(h, weight, beta, topk, scale=1.):
                indices, weights, target = original_router(h, weight, beta, topk, scale)
                layer = tagged_prices.current_layer
                require(type(layer) is int and layer in original_prices, 'router layer lookup missing')
                if layer not in seen:
                    seen.add(layer)
                    logits = mx.stop_gradient(hybrid.linear(h, weight).astype(mx.float32))
                    if observer is not None:
                        from .faa_samples import route
                        route(observer, mx, layer, logits[valid], indices[valid], weights[valid])
                    scores = logits-beta
                    ranked = mx.argsort(-scores, axis=-1)[:, :topk+1]
                    alpha = mx.take_along_axis(scores, ranked[:, -1:], axis=1)
                    samples.setdefault(layer, []).append(mx.stop_gradient(logits-alpha))
                    if not reuse_obs:
                        # Assignment counts include context tokens, matching main
                        # route observations; productive tokens remain mask-bound.
                        ids = indices.reshape(-1)
                        count = mx.sum(ids[:, None] == mx.arange(self.num_experts)[None, :], axis=0)
                        counts[layer] = count if layer not in counts else counts[layer] + count
                return indices, weights, target
            hybrid.sigmoid_router = original_router if single_segment else router
            originals = [m.value_and_grad for m in head_modules]
            valid = mx.array(chosen, dtype=mx.int32)
            opt_head = getattr(self, 'optimized_recipe', False)
            if opt_head:
                from . import head_fast_metal, head_i8_metal
            def masked(original):
                def run(hidden, targets, head, **kwargs):
                    hv, tv = hidden[valid], targets[valid]
                    if opt_head:
                        t_valid = int(hv.shape[0])
                        v_dim, d_dim = int(head.shape[0]), int(head.shape[1])
                        if t_valid % 128 == 0 and v_dim % 128 == 0 and d_dim % 128 == 0:
                            value, dx, dw = head_i8_metal.value_and_grad(
                                hv, tv, head, chunk_size=int(kwargs.get('chunk_size', 4096)), allow_fallback=False)
                        else:
                            value, dx, dw = head_fast_metal.value_and_grad(
                                hv, tv, head, chunk_size=min(2048, int(kwargs.get('chunk_size', 2048))))
                    else:
                        value, dx, dw = original(hv, tv, head, **kwargs)
                    return value, mx.zeros_like(hidden).at[valid].add(dx), dw
                return run
            for module, original in zip(head_modules, originals, strict=True):
                module.value_and_grad = masked(original)
            self.model.c['doc_lengths'] = [length]
            try:
                from .owner_gradients import capture
                with capture(owner) as dense:
                    (value, observations), grad = driver.staged_value_and_grad(self.model, self.model.params,
                        mx.array(inputs[start:start+length], dtype=mx.int32),
                        mx.array(labels[start:start+length], dtype=mx.int32), self.counters['steps'],
                        guard=lambda: boundary('evaluate'), trace=lambda row: boundary(row['phase']))
                eval_fn(value, grad)
                if observer is not None:
                    from .faa_samples import document
                    document(observer, self.model.c, grad, length, len(chosen), self.counters['steps'])
                    mx.eval(observer.values)
                if reuse_obs:
                    n_e = self.num_experts
                    for layer, observation in observations:
                        require(tuple(observation.shape) == (2 * n_e,), 'selected router observation differs')
                        # SavedExpertLayer already counted the original chosen
                        # routes for its integer plan, including context tokens.
                        # Counts are <=40960, exactly representable as FP32.
                        count = observation[n_e:].astype(mx.int32)
                        counts[layer] = count if layer not in counts else counts[layer]+count
                        if single_segment:
                            direct_targets[layer] = observation[:n_e]
                weight = len(chosen)/total
                loss += float(value.item()) * weight
                for n, g in grad.items():
                    if reuse_obs and weight == 1. and n not in summed:
                        summed[n] = g
                    else:
                        summed[n] = summed[n]+g*weight if n in summed else g*weight
                for (l, e), row in dense.items():
                    for p, g in row.items():
                        n = f'{l}:{e}:{p}'
                        dense_sum[n] = dense_sum[n]+g*weight if n in dense_sum else g*weight
                eval_fn(summed, samples, counts)
                if dense_sum:
                    eval_fn(dense_sum)
            finally:
                self.model.beta = original_prices
                hybrid.sigmoid_router = original_router
                for module, original in zip(head_modules, originals, strict=True):
                    module.value_and_grad = original
                self.model.c.pop('doc_lengths', None)
        require(math.isfinite(loss) and set(summed) == set(self.specs), 'nonfinite loss or incomplete gradient inventory')
        targets = dict(direct_targets)
        for i, parts in samples.items():
            values = mx.sort(mx.concatenate(parts, axis=0), axis=0)[::-1]
            position = min(values.shape[0]*self.model.c['num_experts_per_tok']/self.model.c['n_routed_experts'], values.shape[0]-1)
            lo, hi = math.floor(position), math.ceil(position)
            targets[i] = values[lo] + (values[hi]-values[lo])*(position-lo)
        result = summed, targets, counts, loss
        return (*result,dense_sum) if owner is not None else result

    @serialized
    def capture_trunk_tensors(self, *, include_router_beta=True, canonical_names=True):
        """Capture dense non-expert trunk tensors (and optional router betas) at an optimizer boundary."""
        require(not self._active and not self._checkpointing and self.window.microsteps == 0,
                'trunk capture requires an idle optimizer boundary')
        out = {}
        for name, spec in sorted(self.specs.items()):
            if '.experts.' in name:
                continue
            key = frozen.source_name(name) if canonical_names else name
            out[key] = from_device(self.model.params[name], spec)
        if include_router_beta:
            for pos, beta in sorted(self.model.beta.items()):
                r_name = f'layers.{pos}.router.qb_beta'
                r_spec = TensorSpec(r_name, 'float32', (self.num_experts,), ('expert',))
                out[r_name] = from_device(beta, r_spec)
        return out

    @serialized
    def install_trunk_tensors(self, updates, *, commit_guard=nullcontext):
        """Stage dense trunk parameter/router updates, verify readback, and commit atomically."""
        import mlx.core as mx
        from mesh.participant.backends.checkpoint_interchange import spark_to_mlx_name
        require(not self._active and not self._checkpointing and self.window.microsteps == 0,
                'trunk install requires an idle optimizer boundary')
        require(isinstance(updates, dict) and bool(updates), 'nonempty trunk updates required')
        candidate_params = dict(self.model.params)
        candidate_beta = dict(self.model.beta)
        touched = 0
        for raw_name, value in sorted(updates.items()):
            require(type(value) is TensorBytes, 'canonical TensorBytes required for trunk install')
            if raw_name.endswith('.router.qb_beta') and raw_name.startswith('layers.'):
                pos = int(raw_name.split('.')[1])
                require(pos in candidate_beta, 'unknown trunk router layer: ' + raw_name)
                r_spec = TensorSpec(raw_name, 'float32', (self.num_experts,), ('expert',))
                require((value.dtype, value.shape) == (r_spec.dtype, r_spec.shape),
                        'trunk router shape/dtype differs: ' + raw_name)
                arr = to_device(value)
                require(from_device(arr, r_spec) == value, 'trunk router readback differs: ' + raw_name)
                candidate_beta[pos] = arr
                touched += 1
                continue
            mlx_name = spark_to_mlx_name(raw_name)
            require('.experts.' not in mlx_name and mlx_name in self.specs,
                    'unknown or non-trunk tensor in trunk install: ' + raw_name)
            spec = self.specs[mlx_name]
            require((value.dtype, value.shape) == (spec.dtype, spec.shape),
                    'trunk tensor shape/dtype differs: ' + raw_name)
            arr = to_device(value)
            require(from_device(arr, spec) == value, 'trunk tensor readback differs: ' + raw_name)
            candidate_params[mlx_name] = arr
            touched += 1
        mx.eval(candidate_params, candidate_beta)
        mx.synchronize()
        with commit_guard():
            self.model.params = candidate_params
            self.model.beta = candidate_beta
            if getattr(self, 'optimized_recipe', False):
                _clear_step_weight_caches()
            self._refresh_warm()
        return touched

    @serialized
    def reset_trunk_optimizer_slices(self, views):
        """Reset dense trunk optimizer moments for touched fragment views at an optimizer boundary."""
        import mlx.core as mx
        from mesh.participant.backends.mlx_trunk import reset_optimizer_state_views
        require(not self._active and not self._checkpointing and self.window.microsteps == 0,
                'trunk optimizer reset requires an idle optimizer boundary')
        touched = reset_optimizer_state_views(
            self.optimizer_state, self.recipe, self.specs, views, xp=mx,
        )
        self.optimizer.validate_state(self.model.params, self.optimizer_state)
        return touched

    @serialized
    def capture_factors(self, layer, expert):
        """One row in the real canonical A/B orientation; bounded host copy."""
        require(not self._active and layer in self.model.experts and type(expert) is int and 0 <= expert < self.num_experts,
                'capture needs a valid expert at a safe point')
        result = {}
        for n in frozen.FACTORS:
            name = f'layers.{layer}.experts.{n}'
            s = self.specs[name]
            spec = TensorSpec(n, 'float32', s.shape[1:], s.axes[1:])
            result[n] = from_device(self.model.params[name][expert], spec)
        return result

    @serialized
    def install_factors(self, layer, expert, factors):
        """Bit-preserving received factors, staged/read back before one swap.

        This is a numerical install. Owner PreparedInstall/READY must also
        supply moments/counters/intake/lineage through the complete checkpoint.
        """
        import mlx.core as mx
        require(not self._active and not self._checkpointing and self.window.microsteps == 0,
                'install needs an optimizer boundary')
        expected = self.capture_factors(layer, expert)
        require(set(factors) == set(expected), 'factor install inventory differs')
        candidate = dict(self.model.params)
        for n, value in factors.items():
            require((value.dtype, value.shape) == (expected[n].dtype, expected[n].shape), 'factor install shape/dtype differs')
            name = f'layers.{layer}.experts.{n}'
            # Indexed assignment, not subtraction/addition: preserve signed
            # zero and NaN payloads in received committed bytes.
            candidate[name] = mx.concatenate((self.model.params[name][:expert], to_device(value)[None],
                                               self.model.params[name][expert+1:]), axis=0)
            spec = TensorSpec(n, value.dtype, value.shape, self.specs[name].axes[1:])
            require(from_device(candidate[name][expert], spec) == value, 'native factor readback differs')
        mx.eval(candidate)
        self.model.params = candidate

    @serialized
    def capture_expert(self, layer, expert):
        """Read real packed words -> logical ternary + canonical pair8 + FRS."""
        import numpy as np
        import mlx.core as mx
        from .codec import CanonicalExpert, pair8_bytes
        from mesh.runtime.fleet_formats.adapters import ExpertIdentity
        from mesh.runtime.federated_relora_state import federated_expert_state_checksum
        import torch
        factors = self.capture_factors(layer, expert)
        identity, checksum, scales, carry = self.expert_metadata[(layer, expert)]
        codes, packed = {}, {}
        exp_layer = self.model.experts[layer]
        width = self.specs[f'layers.{layer}.experts.up_A'].shape[-1]
        hidden = self.specs[f'layers.{layer}.experts.up_B'].shape[-2]
        if hasattr(exp_layer, '_nax_up_int2b'):
            import struct
            from . import nax_grouped_experts as _nax
            up_i8, dn_i8, a_up, a_dn = _nax.extract_nax_expert_codes(exp_layer, expert)
            require(struct.pack('<f', a_up) == scales.data[0:4] and struct.pack('<f', a_dn) == scales.data[4:8],
                    'resident physical expert scale differs from accepted metadata')
            for name, arr_i8, shape in (('up', up_i8, (hidden, width)), ('down', dn_i8, (width, hidden))):
                require(tuple(arr_i8.shape) == shape and bool(np.all((arr_i8 >= -1) & (arr_i8 <= 1))),
                        'invalid resident NAX ternary code')
                codes[name] = TensorBytes('int8', shape, arr_i8.tobytes())
                packed[name] = pair8_bytes(codes[name].data)
        else:
            for name, projection_ in (('up', exp_layer.up), ('down', exp_layer.dn)):
                import struct
                index = 0 if name == 'up' else 4
                require(struct.pack('<f', expert_scale(projection_, expert)) == scales.data[index:index+4],
                        'resident physical expert scale differs from accepted metadata')
                a = projection_.words[expert].view(mx.int32)
                raw = from_device(a, TensorSpec(name, 'int32', tuple(a.shape), ('output', 'packed_input')))
                words = np.frombuffer(raw.data, '<u4')
                values = (((words[:, None] >> (2*np.arange(16, dtype=np.uint32))) & 3).astype(np.int8)-1).reshape(-1)
                require(bool(np.all(values <= 1)), 'invalid resident ternary code')
                shape = (hidden, width) if name == 'up' else (width, hidden)
                codes[name] = TensorBytes('int8', shape, values.tobytes())
                packed[name] = pair8_bytes(codes[name].data)
        digest = federated_expert_state_checksum(torch.frombuffer(bytearray(codes['up'].data+codes['down'].data), dtype=torch.int8),
            torch.frombuffer(bytearray(scales.data), dtype=torch.float32),
            torch.frombuffer(bytearray(carry.data), dtype=torch.float32) if carry.data else torch.empty(0),
            scale_version=identity['scale_version'])
        require(digest == checksum, 'resident canonical FRS readback differs')
        return CanonicalExpert(ExpertIdentity(**identity), checksum, codes, packed, scales, factors, carry)

    def _arrays(self):
        for n, a in sorted(self.model.params.items()):
            yield 'param/' + n, a
        for n, state in sorted(self.optimizer_state.items()):
            for k, a in sorted(state.items()):
                if type(a) is tuple:
                    for i, item in enumerate(a):
                        yield f'optim/{n}/{k}/{i}', item
                else:
                    yield f'optim/{n}/{k}', a
        for i, layer in sorted(self.model.experts.items()):
            if hasattr(layer, '_nax_up_int2b'):
                yield f'bank/{i}/up', layer._nax_up_int2b
                yield f'bank/{i}/down', layer._nax_dn_t_int2b
                yield f'bank/{i}/up_alpha', layer._nax_up_alpha
                yield f'bank/{i}/down_alpha', layer._nax_dn_alpha
            else:
                yield f'bank/{i}/up', layer.up.words
                yield f'bank/{i}/down', layer.dn.words
            yield f'router/{i}', self.model.beta[i]
        yield from sorted(self.window.arrays().items())
        for i, value in enumerate(self._rng): yield f'rng/{i}', value
        if getattr(self, 'owner', None) is not None:yield from self.owner.arrays()

    def checkpoint_records(self, *, chunk_elements=CHUNK_ELEMENTS):
        with LOCK:
            require(not self._active and not self._checkpointing, 'checkpoint needs an idle safe point')
            self._checkpointing = True
            try:
                yield from self._checkpoint_records(chunk_elements=chunk_elements)
            finally:
                self._checkpointing = False

    def _checkpoint_records(self, *, chunk_elements):
        """No disk/full-host snapshot. Each typed chunk is <=4 MiB by default."""
        import mlx.core as mx
        require(not self._active, 'checkpoint requires a safe point')
        require(type(chunk_elements) is int and 0 < chunk_elements <= CHUNK_ELEMENTS, 'checkpoint chunk bound differs')
        arrays = dict(self._arrays())
        descriptors = {n: (str(a.dtype).removeprefix('mlx.core.'), tuple(a.shape)) for n, a in arrays.items()}
        # str(MLX dtype) varies with version; use exact comparisons instead.
        types = {'float32': mx.float32, 'float16': mx.float16, 'bfloat16': mx.bfloat16, 'int8': mx.int8,
                 'int32': mx.int32, 'int64': mx.int64, 'uint32': mx.uint32, 'uint8': mx.uint8,
                 'bool': mx.bool_, 'int16': mx.int16}
        descriptors = {n: (next(k for k, v in types.items() if a.dtype == v), tuple(a.shape)) for n, a in arrays.items()}
        scales = {i: (l.up.alpha, l.dn.alpha) for i, l in self.model.experts.items()}
        owner = getattr(self, 'owner', None)
        schedule = getattr(self, 'schedule', None)
        if schedule is not None:
            from mesh.runtime.fleet_native_schedule import NativeSchedule
            require(type(schedule) is NativeSchedule, 'typed native scheduler required')
            schedule.bind_mlx_recipe(self.recipe)
        yield Record('header', pack(dict(version=3 if schedule is not None else 1 if owner is None else 2,
            authority=self.authority, recipe=self.recipe,
            config=self.config, counters=self.counters, warm=self.warm, arrays=descriptors,
            scales=scales, expert_metadata=self.expert_metadata, accumulation=self.window.metadata(),
            **({} if schedule is None else dict(schedule=schedule.state_dict())),
            **({} if owner is None else dict(owner=owner.metadata())))))
        for n, a in arrays.items():
            dtype = descriptors[n][0]
            if dtype == 'uint32':
                a, dtype = a.view(mx.int32), 'int32'
            flat = a.reshape(-1)
            for start in range(0, flat.size, chunk_elements):
                piece = flat[start:start+chunk_elements]
                spec = TensorSpec(n, dtype, tuple(piece.shape), ('element',))
                yield Record(f'{n}@{start}', pack(from_device(piece, spec)))

    @serialized
    def restore_records(self, records, *, expected_root, allow_updated_experts=False):
        """Stage full device candidate, verify ordered bytes/readback, then swap."""
        if getattr(self, '_disable_cache_on_restore', False):
            return without_allocator_cache(self._restore_records_impl)(
                records, expected_root=expected_root, allow_updated_experts=allow_updated_experts
            )
        return self._restore_records_impl(
            records, expected_root=expected_root, allow_updated_experts=allow_updated_experts
        )

    def _restore_records_impl(self, records, *, expected_root, allow_updated_experts=False):
        import mlx.core as mx
        require(not self._active, 'restore requires a safe point')
        h, seen, chunks, header = hashlib.sha256(), set(), {}, None
        expected = dict(self._arrays())
        for record in records:
            require(type(record) is Record and record.name not in seen, 'duplicate checkpoint record')
            seen.add(record.name)
            h.update(pack((record.name, len(record.payload), hashlib.sha256(record.payload).digest())))
            if header is None:
                require(record.name == 'header', 'checkpoint header required first')
                header = unpack(record.payload)
                if self.optimized_recipe and any(n.endswith('/up_alpha') for n in header.get('arrays', ())):
                    from . import nax_grouped_experts as _nax
                    for _exp in self.model.experts.values():
                        if not hasattr(_exp, '_nax_up_int2b'):
                            _nax.ensure_nax_banks(_exp)
                    expected = dict(self._arrays())
                owner = getattr(self, 'owner', None)
                schedule = getattr(self, 'schedule', None)
                staged_schedule = None
                if schedule is not None:
                    from mesh.runtime.fleet_native_schedule import NativeSchedule
                    require(type(schedule) is NativeSchedule and 'schedule' in header,
                            'native schedule checkpoint cannot downgrade its state format')
                    staged_schedule = schedule.clone()
                    staged_schedule.load_state_dict(header['schedule'])
                    require(staged_schedule.latch.last_completed_step() <= header['counters']['steps']+1,
                            'native schedule is ahead of its actual optimizer boundary')
                else:
                    require('schedule' not in header, 'unconfigured native scheduler checkpoint')
                if owner is None:
                    owner_ok = 'owner' not in header
                elif allow_updated_experts and isinstance(header.get('owner'), dict):
                    h_own = dict(header['owner'])
                    s_own = dict(owner.metadata())
                    h_glob = dict(h_own.pop('globals', {}))
                    s_glob = dict(s_own.pop('globals', {}))
                    h_glob.pop('publication_lineage', None)
                    s_glob.pop('publication_lineage', None)
                    owner_ok = (h_own == s_own and h_glob == s_glob)
                else:
                    owner_ok = (header.get('owner') == owner.metadata())
                require(header['version'] == (3 if schedule is not None else 1 if owner is None else 2) and
                        owner_ok and header['authority'] == self.authority and
                        header['recipe'] == self.recipe and header['config'] == self.config and
                        {n for n in header['arrays'] if not n.startswith('accum/')} ==
                        {n for n in expected if not n.startswith('accum/')}, 'checkpoint model/recipe/authority differs')
                expected = {n: a for n, a in expected.items() if not n.startswith('accum/')}
                require(header['warm'] == self.warm or allow_updated_experts, 'checkpoint warm bookkeeping differs from accepted cut')
                if allow_updated_experts:
                    require(set(header['expert_metadata']) == set(self.expert_metadata),
                            'checkpoint expert inventory differs from accepted cut')
                else:
                    require(header['expert_metadata'] == self.expert_metadata, 'checkpoint expert identity/carry differs from accepted cut')
                require(header['scales'] == {i: (l.up.alpha, l.dn.alpha) for i, l in self.model.experts.items()} or allow_updated_experts, 'checkpoint scales differ')
                continue
            name, start = record.name.rsplit('@', 1)
            require(name in header['arrays'] and (name in expected or name.startswith('accum/')) and start.isdecimal(), 'unknown checkpoint tensor chunk')
            value = unpack(record.payload)
            dtype, shape = header['arrays'][name]
            actual_dtype = 'int32' if dtype == 'uint32' else dtype
            offset = sum(x.size for x in chunks.get(name, ()))
            require(int(start) == offset and type(value) is TensorBytes and value.dtype == actual_dtype and
                    len(value.shape) == 1 and 0 < value.shape[0] <= 1 << 20 and
                    offset+value.shape[0] <= math.prod(shape), 'checkpoint chunk layout/order differs')
            a = to_device(value)
            require(from_device(a, TensorSpec(name, value.dtype, value.shape, ('element',))) == value, 'checkpoint native readback differs')
            chunks.setdefault(name, []).append(a)
        require(h.digest() == expected_root and header is not None and set(chunks) == set(header['arrays']), 'checkpoint root/inventory differs')
        candidate = {}
        for n in tuple(chunks):
            parts = chunks.pop(n)
            dtype, shape = header['arrays'][n]
            require(sum(a.size for a in parts) == math.prod(shape) and
                    (n.startswith('accum/') or tuple(shape) == tuple(expected[n].shape)), 'checkpoint shape/length differs')
            a = mx.concatenate(parts).reshape(shape)
            if dtype == 'uint32':
                a = a.view(mx.uint32)
            require((n.startswith('accum/') and a.dtype in (mx.float32, mx.int32)) or
                    (n in expected and a.dtype == expected[n].dtype), 'checkpoint dtype differs')
            mx.eval(a)
            candidate[n] = a
            del parts
        counters = header['counters']
        require(set(counters) == set(self.counters) and all(type(v) is int and v >= 0 for v in counters.values()) and
                counters['productive_tokens'] <= counters['input_tokens'], 'checkpoint counters differ')
        params = {n: candidate['param/'+n] for n in self.specs}
        optim = {}
        for n, state in self.optimizer_state.items():
            optim[n] = {k: tuple(candidate[f'optim/{n}/{k}/{i}'] for i in range(len(v))) if type(v) is tuple
                        else candidate[f'optim/{n}/{k}'] for k, v in state.items()}
        self.optimizer.validate_state(params, optim)
        rng = [candidate[f'rng/{i}'] for i in range(len(self._rng))]
        from .rng import capture, seed_for
        require(capture(rng) == header['warm']['restart_book']['rng'], 'checkpoint RNG/warm readback differs')
        seed_for(rng)
        window = GradientWindow.restore(header['accumulation'], {n: a for n, a in candidate.items()
            if n.startswith('accum/')}, count=self.window.count, specs=self.specs, layers=set(self.model.beta),
            owner_specs=None if getattr(self,'owner',None) is None or self.owner.execution is None
                        else self.owner.gradient_specs(),
            num_experts=self.num_experts)
        if getattr(self,'owner',None) is not None and self.owner.execution is not None and window.microsteps:
            self.owner.validate_window(window)
        # Derived transposes are rebuilt from received base words. No stale
        # packed cache survives an install; all candidates precede the swap.
        experts, ternary = {}, load_research('ternary')
        construct_projection = projection_factory(self.recipe)
        for i, scales in header['scales'].items():
            if f'bank/{i}/up_alpha' in candidate:
                existing = self.model.experts[i]
                layer = ternary.AppleExpertLayer(existing.up, existing.dn, {}, metal_routing=True)
                layer._nax_up_int2b = candidate[f'bank/{i}/up']
                layer._nax_dn_t_int2b = candidate[f'bank/{i}/down']
                layer._nax_up_alpha = candidate[f'bank/{i}/up_alpha']
                layer._nax_dn_alpha = candidate[f'bank/{i}/down_alpha']
                mx.eval(layer._nax_up_int2b, layer._nax_dn_t_int2b, layer._nax_up_alpha, layer._nax_dn_alpha)
            else:
                layer = ternary.AppleExpertLayer(
                    construct_projection(candidate[f'bank/{i}/up'], scales[0], retain_transpose=not self.optimized_recipe),
                    construct_projection(candidate[f'bank/{i}/down'], scales[1], retain_transpose=False), {}, metal_routing=True)
                if self.optimized_recipe:
                    from . import nax_grouped_experts
                    nax_grouped_experts.ensure_nax_banks(layer)
            experts[i] = layer
        mx.eval(params, optim)
        mx.synchronize()
        owner = getattr(self, 'owner', None)
        if owner is not None:
            from copy import copy
            shadow = copy(self)
            shadow.model = copy(self.model)
            shadow.model.params, shadow.optimizer_state = params, optim
            staged_owner = owner.restored(shadow, candidate)
            if allow_updated_experts and isinstance(header.get('owner'), dict) and 'globals' in header['owner']:
                staged_owner._globals = deepcopy(header['owner']['globals'])
        self.model.params, self.optimizer_state, self.model.experts = params, optim, experts
        self.model.beta = {i: candidate[f'router/{i}'] for i in experts}
        self.counters, self.warm, self.window, self._rng = counters, header['warm'], window, rng
        if allow_updated_experts:
            self.expert_metadata = deepcopy(header['expert_metadata'])
        if getattr(self, 'optimized_recipe', False):
            _clear_step_weight_caches()
        if owner is not None:
            staged_owner.session = self
            self.owner = staged_owner
        if staged_schedule is not None:
            self.schedule = staged_schedule
        return h.digest()
