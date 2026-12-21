"""Lazy selected-B MLX compute adapter; no implicit optimizer or initialization.

    NativeEngine(schema).gradients(state, documents, boundary=...)

Only explicit device execution imports MLX. The frozen main recipe must be
supplied to MLXM5Backend separately; this module never selects research AdamW.
This host-snapshot implementation prioritizes correctness of the attachment
seam. Device residency/caching and full-shape memory qualification are OPEN.
"""
from dataclasses import dataclass
from importlib.metadata import version
import os
import sys

from mesh.runtime.fleet_formats.tensors import capture, require
from .backend import GradientResult
from .research_loader import LOCK, load_research


def preflight_environment(*, configure_buffer_defaults=False):
    """Read-only metadata checks, with no device import or availability probe."""
    require(not any(k.startswith('MAC_STRUCTURAL_') for k in os.environ), 'experimental structural flags refused')
    require(os.environ.get('MLX_ENABLE_TF32') == '0', 'MLX_ENABLE_TF32=0 required before native import')
    require(version('mlx') == '0.32.2', 'selected B source is pinned to MLX 0.32.2')
    require(version('mlx-metal') == '0.32.2', 'selected B Metal assets are pinned to MLX 0.32.2')
    require(sys.byteorder == 'little', 'native LE storage required')
    if configure_buffer_defaults:
        os.environ.setdefault('MLX_MAX_OPS_PER_BUFFER', '200')
        os.environ.setdefault('MLX_MAX_MB_PER_BUFFER', '512')


def configure_resident_device(mx, *, policy=None, cache_cap_gib=None):
    """Use the qualified class settings within the caller's existing limit.

    Admission and continuous guards belong to the supervisor/resource scope;
    this function cannot increase an already tighter allocation budget.
    """
    from .admission import for_class
    if policy is None:
        policy = for_class('m5max-128', cache_cap_gib=cache_cap_gib)
    with LOCK:
        # MLX 0.32.2 exposes the prior limit through its setter, with no Python
        # getter. Tighten to zero while reading it; allocate no arrays between
        # the two writes, and never raise the caller's original limit.
        previous = mx.set_memory_limit(0)
        budget = min(previous, policy.device_cap_gib*2**30)
        mx.set_memory_limit(budget)
        previous_cache = mx.set_cache_limit(0)
        mx.set_cache_limit(min(previous_cache, policy.cache_cap_gib*2**30))
        mx.set_wired_limit(min(budget, mx.device_info()['max_recommended_working_set_size']))


def to_device(tensor):
    import numpy as np
    import mlx.core as mx
    # uint8 upload + reinterpretation preserves all BF16/FP32 payload bits.  The device array
    # copies the bytes it is given, so the received bytes are handed over as they are (a host
    # copy first was a second full copy of every tensor during the restore).
    raw = mx.array(np.frombuffer(tensor.data, dtype=np.uint8))
    return raw.view(getattr(mx, tensor.dtype)).reshape(tensor.shape)


def from_device(array, spec):
    import numpy as np
    import mlx.core as mx
    require(str(array.dtype) == str(getattr(mx, spec.dtype)) and tuple(array.shape) == spec.shape,
            'native capture dtype/shape differs')
    raw = mx.contiguous(array).reshape(-1).view(mx.uint8)
    mx.eval(raw)
    return capture(spec, np.asarray(raw), byteorder='little', layout='C', raw_byte_view=True)


@dataclass(frozen=True)
class NativeRouterSegment:
    start: int
    length: int
    actual_tokens: int
    targets: tuple


class NativeEngine:
    execution_profile = 'native'

    def __init__(self, schema):
        self.schema = schema

    def with_schema(self, schema):
        return type(self)(schema)

    def _model(self, state):
        import numpy as np
        import mlx.core as mx
        hybrid, ternary = load_research('hybrid'), load_research('ternary')
        model = hybrid.AppleHybrid.__new__(hybrid.AppleHybrid)
        model.c = dict(self.schema.config)
        model.pattern = model.c['hybrid_override_pattern']
        model.checkpoint, model.gdn_backend = True, 'metal'
        model.expert_buckets, model.expert_capacity_mode = True, 'compact'
        model.save_expert_activations, model.save_gdn_activations = True, True
        if model.c.get('recurrent_backend') == 'eda':
            model.save_gdn_activations = False
        model.retained_mixers, model.retained_recurrent_layers = '', ()
        model.streamed_up_transpose = False
        model.bar_backend = 'native-order-fused-v7-saved-rms-da'
        model.head_chunk = 1024
        # Native fast BAR admits D2048 only. Reduced-shape smoke uses the
        # source's explicit native-expression fallback, never a new kernel.
        if model.c['d_model'] != 2048:
            model.bar_backend = 'native'
        model.params = {n: to_device(state.tensors[t]) for n, t in self.schema.parameters.items()}
        require(all(a.dtype == mx.float32 for a in model.params.values()), 'native canonical masters must be FP32')
        model.experts, model.beta = {}, {}
        for layer in (i for i, kind in enumerate(model.pattern) if kind == 'E'):
            experts = sorted((e for e in self.schema.experts if e.identity.layer == layer), key=lambda e: e.identity.expert)
            require([e.identity.expert for e in experts] == list(range(model.c['n_routed_experts'])),
                    'native layer needs all authoritative expert rows')
            projections = []
            for direction, scale_index in (('up', 0), ('down', 1)):
                codes = np.stack([np.frombuffer(state.tensors[getattr(e, direction)].data, dtype=np.int8)
                                  .reshape(state.tensors[getattr(e, direction)].shape) for e in experts])
                scales = [np.frombuffer(state.tensors[e.scales].data, dtype='<f4')[scale_index] for e in experts]
                require(all(s == scales[0] for s in scales) and codes.shape[-1] % 64 == 0,
                        'selected QMM requires uniform layer scale and group64 width')
                # The existing affine QMM form requires an exactly representable
                # BF16 alpha, including the inverse affine bias. Never round it.
                require(np.float32(scales[0]).view(np.uint32).item() & 65535 == 0,
                        'selected QMM cannot represent authoritative scale exactly')
                projection = ternary.TernaryProjection(ternary.pack2(codes), float(scales[0]))
                # Selected-B iter67: expert-invariant scale planes share one
                # resident plane rather than materializing E identical ones.
                full = projection.scales.shape
                projection.scales = mx.broadcast_to(mx.full(full[1:], projection.alpha, mx.bfloat16), full)
                projection.biases = mx.broadcast_to(mx.full(full[1:], -projection.alpha, mx.bfloat16), full)
                projection.jit_transpose = True
                # Default B retains only the up transpose; down remains JIT.
                if direction == 'up':
                    transpose = load_research('packing').transpose2(projection.words)
                    projection.transpose_words = transpose
                    shape = (*transpose.shape[:-1], transpose.shape[-1] // 4)
                    projection.transpose_scales = mx.broadcast_to(mx.full(shape[1:], projection.alpha, mx.bfloat16), shape)
                    projection.transpose_biases = mx.broadcast_to(mx.full(shape[1:], -projection.alpha, mx.bfloat16), shape)
                    projection.jit_transpose = False
                projections.append(projection)
            factors = {}
            for source, native_name in (('up_a', 'up_A'), ('up_b', 'up_B'), ('down_a', 'dn_A'), ('down_b', 'dn_B')):
                a = mx.stack([to_device(state.tensors[getattr(e, source)]) for e in experts])
                model.params[f'layers.{layer}.experts.{native_name}'] = a
                factors[native_name] = a
            model.experts[layer] = ternary.AppleExpertLayer(*projections, {}, metal_routing=True)
            # Router state uses the original native key, explicitly mapped by
            # receiver configuration, not a fresh zero vector.
            key = f'layers.{layer}.router_beta'
            require(key in self.schema.specs, 'authoritative router beta missing')
            model.beta[layer] = to_device(state.tensors[key])
        mx.eval(model.params, model.beta)
        return model

    def gradients(self, state, documents, *, boundary):
        preflight_environment()
        # Research head wrappers are scoped and restored under one lock. No
        # other backend can observe another batch's target mask.
        with LOCK:
            import mlx.core as mx
            hybrid, original = None, None
            if self.schema is not None and self.schema.config.get('recurrent_backend') == 'eda':
                hybrid = load_research('hybrid')
                original = hybrid.gdn
                from .eda import body
                hybrid.gdn = body
            try:
                return self._gradients(state, documents, boundary)
            finally:
                if hybrid is not None:
                    hybrid.gdn = original
                # A cancellation guard can fire immediately after async_eval.
                # Retire queued kernels before releasing this native session.
                mx.synchronize()

    def _gradients(self, state, documents, boundary):
        import math
        import mlx.core as mx
        require(state.steps >= 0, 'invalid optimizer generation')
        boundary('native-build')
        model = self._model(state)
        driver = load_research('staged_backward')
        inputs, targets, mask = documents.arrays()
        total = documents.tokens.actual_tokens
        summed, router, loss = {}, [], 0.
        for start, length in documents.segments():
            boundary('native-document')
            selected = [i for i in range(length) if mask[start + i]]
            if not selected:
                continue
            valid = mx.array(selected, dtype=mx.int32)
            # One model call per document segment prevents attention, causal
            # convolutions and recurrent state from crossing a document end.
            model.c['doc_lengths'] = [length]
            head_modules = [load_research('staged_head'), load_research('head_configurable')]
            originals = [m.value_and_grad for m in head_modules]

            def masked_head(original):
                def run(hidden, labels, head, **kwargs):
                    boundary('native-head')
                    value, dx, dw = original(hidden[valid], labels[valid], head, **kwargs)
                    expanded = mx.zeros_like(hidden).at[valid].add(dx)
                    return value, expanded, dw
                return run
            for module, original in zip(head_modules, originals):
                module.value_and_grad = masked_head(original)
            try:
                (value, target), gradients = driver.staged_value_and_grad(model, model.params,
                    mx.array(inputs[start:start + length], dtype=mx.int32),
                    mx.array(targets[start:start + length], dtype=mx.int32), state.steps,
                    guard=lambda: boundary('native-evaluate'),
                    trace=lambda row: boundary('native-' + row['phase']))
                mx.eval(value, gradients, target)
                mx.synchronize()
                weight = len(selected) / total
                loss += float(value.item()) * weight
                for name, value in gradients.items():
                    summed[name] = value * weight if name not in summed else summed[name] + value * weight
                router.append(NativeRouterSegment(start, length, len(selected), tuple(target)))
                mx.eval(summed)
            finally:
                for module, original in zip(head_modules, originals):
                    module.value_and_grad = original
        require(math.isfinite(loss), 'nonfinite native loss')
        result = {}
        for name, tensor_name in self.schema.parameters.items():
            require(name in summed, 'native gradient inventory incomplete')
            result[tensor_name] = from_device(summed.pop(name), self.schema.specs[tensor_name])
        for e in self.schema.experts:
            for attr, name in (('up_a', 'up_A'), ('up_b', 'up_B'), ('down_a', 'dn_A'), ('down_b', 'dn_B')):
                tensor_name = getattr(e, attr)
                native_name = f'layers.{e.identity.layer}.experts.{name}'
                result[tensor_name] = from_device(summed[native_name][e.identity.expert], self.schema.specs[tensor_name])
        permitted = {f'layers.{e.identity.layer}.experts.{name}' for e in self.schema.experts
                     for name in ('up_A', 'up_B', 'dn_A', 'dn_B')}
        require(set(summed) == permitted, 'unmapped native gradient')
        boundary('native-gradients-ready')
        # Router quantiles are not averaged here. The explicit frozen recipe
        # adapter must reconcile segmented observations with main semantics.
        return GradientResult(loss, result, tuple(router))
