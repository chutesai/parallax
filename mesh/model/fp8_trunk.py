"""Opt-in dynamic e4m3 trunk GEMMs, preserving modules and parameter ownership.

Install after model construction and before compile, Muon planning or capture;
composer separately compiles latent_down.forward, so it must see our override.
The optional unfused GDN2 mode binds its first-stage module calls as well;
f_proj[1]/g_proj[1] remain bf16. The CPU reference GDN2 fallback binds its
individual projections since it has no merged projection to intercept.
rowwise_cached keeps two rowwise e4m3 weight orientations in nonpersistent
buffers. Refresh after weight mutations, outside compile/capture, and before
replay. Forward/dgrad cast only activations; wgrad is a bf16 GEMM. Other
recipes retain their dynamic torchao implementation. Environment settings are
frozen at install; lm_head remains evaluation-only and is never installed.

Compiled training can fuse RMSNorm (and other activation producers) with
rowwise quantization. Inductor may elide the intermediate BF16 downcast/upcast,
so amax and the e4m3 cast consume the FP32 intermediate rather than the eager
BF16-rounded value. This changes FP8 rounding and can exceed pointwise BF16
tolerances between eager and compiled blocks. Training uses the compiled path;
validate both against a BF16 reference with FP8 tolerances (relative L2 <= 0.06,
cosine >= 0.998), rather than requiring eager/compiled pointwise equality.
"""
from __future__ import annotations

import os
import types
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FAMILIES = frozenset({'attn', 'msa', 'gdn2', 'latent', 'shared', 'lm_head'})
FP8_CALLS: dict[str, int] = {}
FP8_FALLBACKS = 0
_ENABLED_FAMILIES: frozenset[str] = frozenset()
_RECIPE_NAME = 'rowwise_cached'
_RECIPE_METADATA: dict[str, tuple] = {}
_MX_MM = None
_FLOAT8_MM = None
_HP_TO_FP8 = None
_AXISWISE_DIM = None
_SCALING_DISABLED = None
_GEMM_ROLES = None
_MX_TO = None
_MX_DIM1 = None
_COUNT_FALLBACKS = True


def family_enabled(family: str) -> bool:
    """Read environment flags for install-time selection only."""
    selected = {s.strip() for s in os.environ.get('MESH_FP8_TRUNK_FAMILIES', '').split(',') if s.strip()}
    unknown = selected - FAMILIES - {'all'}
    if unknown:
        raise ValueError(f'Unknown FP8 trunk families: {sorted(unknown)}')
    return family in selected or 'all' in selected


def installed_family_enabled(family: str) -> bool:
    return family in _ENABLED_FAMILIES


def _recipe(name: str):
    global _FLOAT8_MM, _HP_TO_FP8, _AXISWISE_DIM, _SCALING_DISABLED, _GEMM_ROLES
    global _MX_TO, _MX_DIM1, _MX_MM
    # Install-time only; never construct config objects in a traced function.
    if name == 'rowwise_cached':
        return ()
    if name == 'mxfp8':
        from torchao.prototype.mx_formats.mx_linear import mx_mm
        from torchao.prototype.mx_formats.mx_tensor import MXTensor
        from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
        _MX_MM, _MX_TO, _MX_DIM1 = mx_mm, MXTensor.to_mx, _to_mxfp8_dim1_kernel_wrapper
        from torchao.prototype.mx_formats.config import (
            MXFP8Dim0CastKernelChoice, MXFP8Dim1CastKernelChoice, ScaleCalculationMode,
        )
        from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
        return (torch.float8_e4m3fn,) * 3 + (
            32, KernelPreference.AUTO, MXFP8Dim0CastKernelChoice.TRITON,
            MXFP8Dim1CastKernelChoice.CUDA, ScaleCalculationMode.RCEIL, False,
        )
    if name not in {'rowwise', 'rowwise_gw_hp', 'tensorwise'}:
        raise ValueError(f'Unknown MESH_FP8_TRUNK_RECIPE: {name}')
    from torchao.float8.float8_linear import matmul_with_hp_or_float8_args
    from torchao.float8.float8_scaling_utils import get_maybe_axiswise_dim, hp_tensor_to_float8_dynamic
    from torchao.float8.config import ScalingType
    from torchao.float8.float8_training_tensor import GemmInputRole
    _FLOAT8_MM, _HP_TO_FP8 = matmul_with_hp_or_float8_args, hp_tensor_to_float8_dynamic
    _AXISWISE_DIM, _SCALING_DISABLED = get_maybe_axiswise_dim, ScalingType.DISABLED
    _GEMM_ROLES = GemmInputRole
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import LinearMMConfig, ScaledMMConfig
    config = Float8LinearConfig.from_recipe_name(
        'rowwise_with_gw_hp' if name == 'rowwise_gw_hp' else name
    )
    casts = ('input', 'weight', 'grad_output', 'input_for_grad_weight',
             'weight_for_grad_input', 'grad_output_for_grad_weight')
    config = replace(config, **{
        f'cast_config_{c}': replace(getattr(config, f'cast_config_{c}'), target_dtype=torch.float8_e4m3fn)
        for c in casts
    })
    mm_config = LinearMMConfig(*(
        ScaledMMConfig(config.emulate, g.use_fast_accum, False, config.pad_inner_dim)
        for g in (config.gemm_config_output, config.gemm_config_grad_input, config.gemm_config_grad_weight)
    ))
    return config, mm_config


def rowwise_quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Traceable e4m3 quantization; scales are dequantization multipliers."""
    value = x.float()
    scale = value.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    quantized = (value * scale.reciprocal()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # _scaled_mm requires a row-major left operand. Inductor folds this
    # layout request into the cast's output store, including strided dy.
    return quantized.contiguous(), scale


def _cached_mm(xq, xs, wq, ws):
    return torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=ws.t(),
                            out_dtype=torch.bfloat16, use_fast_accum=True)


class _RowwiseCachedMM(torch.autograd.Function):
    # No metadata, counters, lookup, or torchao dispatch inside this Function.
    @staticmethod
    def forward(ctx, x, weight, wq, ws, wtq, wts, xq, xs):
        ctx.save_for_backward(x, wtq, wts)
        if xq is None:
            xq, xs = rowwise_quantize(x)
        return _cached_mm(xq, xs, wq, ws)

    @staticmethod
    def backward(ctx, grad):
        x, wtq, wts = ctx.saved_tensors
        dy = grad.to(torch.bfloat16)
        dyq, dys = rowwise_quantize(dy)
        dx = _cached_mm(dyq, dys, wtq, wts)
        # The learning signal never takes an FP8 round trip.
        with torch.autocast('cuda', enabled=False):
            dw = dy.t().matmul(x.to(torch.bfloat16))
        return dx, dw, None, None, None, None, None, None


class _WeightCache(nn.Module):
    """Own stable buffers, preserving FP8/fp32 dtypes through model.to()."""
    def __init__(self, weights):
        super().__init__()
        # Bypass Module registration: originals retain their sole parameter owner.
        object.__setattr__(self, 'weights', tuple(weights))
        n, k = sum(w.shape[0] for w in weights), weights[0].shape[1]
        device = weights[0].device
        for name, shape, dtype in (
            ('wq', (n, k), torch.float8_e4m3fn), ('ws', (n, 1), torch.float32),
            ('wtq', (k, n), torch.float8_e4m3fn), ('wts', (k, 1), torch.float32),
            ('version', (len(weights),), torch.int64),
            ('current_version', (len(weights),), torch.int64),
        ):
            self.register_buffer(name, torch.empty(shape, device=device, dtype=dtype), persistent=False)
        self.check_stale = os.environ.get('MESH_FP8_TRUNK_CHECK_STALE', '0') == '1'
        self.refresh()

    def _apply(self, fn, recurse=True):
        for name, value in self._buffers.items():
            target = fn(torch.empty(0, device=value.device))
            self._buffers[name] = value.to(device=target.device)
        return self

    @torch.no_grad()
    def refresh(self):
        weight = self.weights[0] if len(self.weights) == 1 else torch.cat(self.weights, dim=0)
        weight = weight.to(torch.bfloat16)
        q, s = rowwise_quantize(weight)
        qt, st = rowwise_quantize(weight.t())
        self.wq.copy_(q)
        self.ws.copy_(s)
        self.wtq.copy_(qt)
        self.wts.copy_(st)
        if self.check_stale:
            self.version.copy_(torch.tensor([w._version for w in self.weights], device=weight.device))
            self.current_version.copy_(self.version)

    def check(self):
        if self.check_stale:
            # Host metadata must be sampled outside CUDA replay. The assertion
            # itself is asynchronous on device and has no .item()/synchronize.
            if (not torch.compiler.is_compiling()
                    and (self.version.device.type != 'cuda' or not torch.cuda.is_current_stream_capturing())):
                self.current_version.copy_(torch.tensor(
                    [w._version for w in self.weights], device=self.version.device))
            torch._assert_async((self.version == self.current_version).all(),
                                'stale FP8 trunk weight cache; call refresh_fp8_trunk_weights')


def _bind_cache(owner, weights, name='_mesh_fp8_cache'):
    cache = getattr(owner, name, None)
    if cache is None:
        cache = _WeightCache(weights)
        owner.add_module(name, cache)
    for weight in weights:
        # Functional MSA calls can find the owning buffers without a registry.
        weight._mesh_fp8_cache = cache
    return cache


@torch.no_grad()
def refresh_fp8_trunk_weights(model: nn.Module) -> None:
    """Refresh in place after optimizer/clip/fold/load and before capture/replay.

    Unconditionally refresh: .data writes and distributed receives need not
    increment Tensor._version. This function must run on the execution stream.
    """
    for module in model.modules():
        if isinstance(module, _WeightCache):
            module.refresh()


def check_fp8_trunk_weights(model: nn.Module) -> None:
    """Debug replay boundary: sample host versions before launching a graph."""
    for module in model.modules():
        if isinstance(module, _WeightCache):
            module.check()


@torch._dynamo.allow_in_graph
class _ContiguousMXMM(torch.autograd.Function):
    """torchao 0.17 MX casts require row-major inputs, including grad_output.

    Its dim1 CUDA casts take the original contiguous matrices. The plain
    backward helper preserves torchao's transpose quantization layouts.
    """

    @staticmethod
    def forward(ctx, x, weight, *metadata):
        with torch.autocast('cuda', enabled=False):
            return _MX_MM.forward(ctx, x, weight, *metadata)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx, dw = _mx_projection_grads(grad.to(x.dtype).contiguous(), x, weight, _RECIPE_METADATA['mxfp8'])
        return dx, dw, None, None, None, None, None, None, None, None, None


def fp8_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, *, family: str, cache=None, quantized=None) -> Tensor:
    """Functional training linear using metadata resolved by install_fp8_trunk."""
    global FP8_FALLBACKS
    name = _RECIPE_NAME
    alignment = 32 if name == 'mxfp8' else 16
    flat = x.reshape(-1, x.shape[-1])
    if not torch.compiler.is_compiling():
        FP8_CALLS[family] = FP8_CALLS.get(family, 0) + 1
    if flat.shape[0] % alignment or weight.shape[1] % alignment or weight.shape[0] % alignment:
        if not torch.compiler.is_compiling() and _COUNT_FALLBACKS:
            FP8_FALLBACKS += 1
        return F.linear(x, weight, bias)
    if name == 'rowwise_cached':
        cache = cache if cache is not None else weight._mesh_fp8_cache
        cache.check()
        flat = flat.to(torch.bfloat16)
        xq, xs = (None, None) if quantized is None else quantized
        out = _RowwiseCachedMM.apply(flat, weight, cache.wq, cache.ws,
                                     cache.wtq, cache.wts, xq, xs)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    hp_dtype = _hp_dtype()
    flat, weight = flat.to(hp_dtype), weight.to(hp_dtype)
    metadata = _RECIPE_METADATA[name]
    if name == 'mxfp8':
        # torchao 0.17's Triton dim0 cast and native MX GEMM require bf16.
        # Keep the caller's autocast casts on either side of that boundary;
        # the explicit packed backward must reproduce this same cast chain.
        out = _ContiguousMXMM.apply(flat.to(torch.bfloat16).contiguous(),
                                   weight.to(torch.bfloat16).contiguous(), *metadata).to(hp_dtype)
    else:
        config, mm_config = metadata
        out = _FLOAT8_MM.apply(flat, weight.t(), mm_config, config)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def msa_linear(x: Tensor, weight: Tensor) -> Tensor:
    """MSA functional/packed forward, including bf16-only off path."""
    if installed_family_enabled('msa'):
        return fp8_linear(x, weight, family='msa')
    return F.linear(x, weight)


def _hp_dtype():
    return torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else torch.bfloat16


def _float8_cast(tensor, cast, role, axis, config, mm_config):
    if cast.scaling_type is _SCALING_DISABLED:
        return tensor
    return _HP_TO_FP8(
        tensor, cast.target_dtype, mm_config, gemm_input_role=role,
        scaling_granularity=cast.scaling_granularity,
        axiswise_dim=_AXISWISE_DIM(axis, cast.scaling_granularity),
        round_scales_to_power_of_2=config.round_scales_to_power_of_2,
    )


def _mx_projection_grads(grad, x, weight, metadata):
    # Match mx_mm: dim0 casts reduce contiguous rows; dim1 CUDA casts take
    # the original matrix and return the quantized transpose with MX scales.
    # The wrapper owns the scale layout; do not transpose/reblock its scales.
    in_dtype, w_dtype, grad_dtype, block, preference, dim0, dim1, mode, _ = metadata
    # Prevent fp16 autocast from recasting the bf16 MXTensor wrappers at mm.
    with torch.autocast('cuda', enabled=False):
        grad0 = _MX_TO(grad, grad_dtype, block, mode, preference,
                       mxfp8_dim0_cast_kernel_choice=dim0)
        wt = _MX_DIM1(weight, block, w_dtype, weight.dtype, preference, dim1, mode)
        dx = torch.mm(grad0, wt.t())
        grad1 = _MX_DIM1(grad, block, grad_dtype, grad.dtype, preference, dim1, mode)
        xt = _MX_DIM1(x, block, in_dtype, x.dtype, preference, dim1, mode)
        return dx, torch.mm(grad1, xt.t())


def msa_projection_grads(grad: Tensor, x: Tensor, weight: Tensor, *, hp_dtype=None):
    """Explicit recipe GEMMs for packed KV, with no nested autograd Function.

    Float8Tensor/MXTensor mm dispatch uses the same scaled GEMMs as forward's
    autograd path, including its axiswise casts and high precision wgrad recipe.
    Packed Functions pass the forward hp dtype across the autocast boundary.
    """
    name = _RECIPE_NAME
    alignment = 32 if name == 'mxfp8' else 16
    if (not installed_family_enabled('msa') or x.shape[0] % alignment
            or x.shape[1] % alignment or weight.shape[0] % alignment):
        return grad.matmul(weight.to(grad.dtype)), grad.t().matmul(x).to(weight.dtype)
    if name == 'rowwise_cached':
        cache = weight._mesh_fp8_cache
        cache.check()
        dy = grad.to(torch.bfloat16)
        dyq, dys = rowwise_quantize(dy)
        dx = _cached_mm(dyq, dys, cache.wtq, cache.wts)
        with torch.autocast('cuda', enabled=False):
            dw = dy.t().matmul(x.to(torch.bfloat16))
        return dx.to(x.dtype), dw.to(weight.dtype)
    x_dtype, weight_dtype = x.dtype, weight.dtype
    hp_dtype = _hp_dtype() if hp_dtype is None else hp_dtype
    x, weight, grad = x.to(hp_dtype), weight.to(hp_dtype), grad.to(hp_dtype)
    metadata = _RECIPE_METADATA[name]
    if name == 'mxfp8':
        dx, dw = _mx_projection_grads(grad.to(torch.bfloat16).contiguous(),
                                     x.to(torch.bfloat16).contiguous(),
                                     weight.to(torch.bfloat16).contiguous(), metadata)
        dx, dw = dx.to(hp_dtype), dw.to(hp_dtype)
    else:
        c, mm = metadata
        grad0 = _float8_cast(grad, c.cast_config_grad_output, _GEMM_ROLES.GRAD_OUTPUT, -1, c, mm)
        wt0 = _float8_cast(weight.t(), c.cast_config_weight_for_grad_input, _GEMM_ROLES.WEIGHT, -1, c, mm)
        dx = torch.mm(grad0, wt0.t())
        grad1 = _float8_cast(grad, c.cast_config_grad_output_for_grad_weight, _GEMM_ROLES.GRAD_OUTPUT, 0, c, mm)
        x1 = _float8_cast(x, c.cast_config_input_for_grad_weight, _GEMM_ROLES.INPUT, 0, c, mm)
        dw = torch.mm(grad1.t(), x1)
    return dx.to(x_dtype), dw.to(weight_dtype)


def _fp8_forward(self, x):
    return fp8_linear(x, self.weight, self.bias, family=self._mesh_fp8_trunk_family,
                      cache=getattr(self, '_mesh_fp8_cache', None))


def install_fp8_trunk(model: nn.Module) -> dict[str, int]:
    """Bind forwards in place, leaving router, routed experts and CCE untouched."""
    global _ENABLED_FAMILIES, _RECIPE_NAME, _COUNT_FALLBACKS
    enabled = frozenset(f for f in FAMILIES if family_enabled(f))
    name = os.environ.get('MESH_FP8_TRUNK_RECIPE', 'rowwise_cached')
    if enabled:
        if name not in _RECIPE_METADATA:
            _RECIPE_METADATA[name] = _recipe(name)
    if not enabled:
        _ENABLED_FAMILIES, _RECIPE_NAME = enabled, name
        return {}
    from mesh.model.attention import AttentionLayer, MSAAttentionLayer
    from mesh.model.gdn2 import GatedDeltaNet2Layer, install_fp8_projection_proxy
    from mesh.model.moe import MoELayer
    _COUNT_FALLBACKS = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    alignment = 32 if name == 'mxfp8' else 16
    summary: dict[str, int] = {}

    def validate(weight):
        if weight.shape[0] % alignment or weight.shape[1] % alignment:
            raise ValueError(f'FP8 {name} weight shape {tuple(weight.shape)} must be multiples of {alignment}')

    seen: set[int] = set()
    bindings = []
    needs_gdn2_proxy = False
    functional_bindings = []
    merged_bindings = []

    def bind(module, family):
        if family not in enabled or not isinstance(module, nn.Linear) or id(module) in seen:
            return
        validate(module.weight)
        seen.add(id(module))
        bindings.append((module, family))
        summary[family] = summary.get(family, 0) + 1

    for layer in model.modules():
        if isinstance(layer, MSAAttentionLayer):
            for p in ('q_proj', 'o_proj'):
                bind(getattr(layer, p, None), 'msa')
            if 'msa' in enabled:
                # Latent-KV MSA (msa_kv_latent_dim > 0, production m2: 256) has kv_down_proj (a module
                # call) and k_up/v_up weights consumed functionally through _kv_weights(); dense MSA
                # has k_proj/v_proj. Validate whichever pair the packed K/V path actually multiplies.
                bind(getattr(layer, 'kv_down_proj', None), 'msa')
                kv_weight_k, kv_weight_v = layer._kv_weights()
                validate(kv_weight_k)
                validate(kv_weight_v)
                for proj in ('k_up_proj', 'v_up_proj') if layer.kv_latent_dim else ('k_proj', 'v_proj'):
                    functional_bindings.append(getattr(layer, proj))
                # K/V bypass module.forward in every production path.
                summary['msa'] = summary.get('msa', 0) + 2
        elif isinstance(layer, AttentionLayer):
            for p in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                bind(getattr(layer, p, None), 'attn')
        elif isinstance(layer, GatedDeltaNet2Layer) and 'gdn2' in enabled:
            if layer._fast_impl is not None:
                bind(layer._fast_impl.o_proj, 'gdn2')
                if os.environ.get('GDN2_FUSED_PROJ', '1') == '1':
                    impl = layer._fast_impl
                    projections = [impl.q_proj, impl.k_proj, impl.v_proj, impl.b_proj,
                                   impl.w_proj, impl.f_proj[0], impl.g_proj[0]]
                    # Validate the bound merged weight, without allocating its cat.
                    n = sum(p.out_features for p in projections)
                    if n % alignment or impl.q_proj.in_features % alignment:
                        raise ValueError(f'FP8 {name} merged GDN2 weight must be multiples of {alignment}')
                    needs_gdn2_proxy = True
                    merged_bindings.append((impl, [p.weight for p in projections]))
                    summary['gdn2'] = summary.get('gdn2', 0) + 1
                else:
                    for p in ('q_proj', 'k_proj', 'v_proj', 'b_proj', 'w_proj'):
                        bind(getattr(layer._fast_impl, p, None), 'gdn2')
                    for p in ('f_proj', 'g_proj'):
                        bind(getattr(layer._fast_impl, p)[0], 'gdn2')
            else:
                for p in ('q_proj', 'k_proj', 'v_proj', 'decay_proj', 'erase_proj', 'write_proj', 'out_proj'):
                    bind(getattr(layer, p, None), 'gdn2')
        elif isinstance(layer, MoELayer):
            for p in ('latent_down', 'latent_up'):
                bind(getattr(layer, p, None), 'latent')
            for expert in getattr(layer, 'shared_experts', ()):
                for p in ('up_proj', 'down_proj', 'gate_proj'):
                    bind(getattr(expert, p, None), 'shared')
    # Finish shape validation before publishing state or changing any forwards.
    _ENABLED_FAMILIES, _RECIPE_NAME = enabled, name
    if name == 'rowwise_cached':
        for module, _ in bindings:
            _bind_cache(module, [module.weight])
        for module in functional_bindings:
            _bind_cache(module, [module.weight])
        for impl, weights in merged_bindings:
            _bind_cache(impl, weights, '_mesh_fp8_merged_cache')
        # A checkpoint load is a mutation even when performed after install.
        if not getattr(model, '_mesh_fp8_load_hook', False):
            model.register_load_state_dict_post_hook(_refresh_after_load)
            model._mesh_fp8_load_hook = True
    if name == 'rowwise_cached':
        # These rank-local derived buffers must not participate in DDP's
        # buffer broadcasts (NCCL does not accept e4m3 buffers on all pins).
        ignored = set(getattr(model, '_ddp_params_and_buffers_to_ignore', ()))
        ignored.update(n for n, _ in model.named_buffers() if '._mesh_fp8_cache.' in '.' + n
                       or '._mesh_fp8_merged_cache.' in '.' + n)
        model._ddp_params_and_buffers_to_ignore = ignored
    if needs_gdn2_proxy:
        install_fp8_projection_proxy(cached=name == 'rowwise_cached')
    for module, family in bindings:
        if not hasattr(module, '_mesh_fp8_trunk_family'):
            module._mesh_fp8_trunk_family = family
            module.forward = types.MethodType(_fp8_forward, module)
    return summary


def _refresh_after_load(model, incompatible_keys):
    refresh_fp8_trunk_weights(model)


def shared_fp8_linears(x, modules):
    """One activation cast for Q/K/V or Q/KV-down; preserve the off path."""
    if (_RECIPE_NAME == 'rowwise_cached'
            and all(hasattr(m, '_mesh_fp8_cache') for m in modules)):
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        if flat.shape[0] % 16 == 0:
            quantized = rowwise_quantize(flat)
            return tuple(fp8_linear(x, m.weight, m.bias, family=m._mesh_fp8_trunk_family,
                                    cache=m._mesh_fp8_cache, quantized=quantized) for m in modules)
    return tuple(m(x) for m in modules)


def msa_linear_pair(x, k_weight, v_weight):
    if _RECIPE_NAME == 'rowwise_cached' and installed_family_enabled('msa'):
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        if flat.shape[0] % 16 == 0:
            quantized = rowwise_quantize(flat)
            return (fp8_linear(x, k_weight, family='msa', quantized=quantized),
                    fp8_linear(x, v_weight, family='msa', quantized=quantized))
    return msa_linear(x, k_weight), msa_linear(x, v_weight)


@torch.no_grad()
def refresh_fp8_trunk_weight_params(weights) -> None:
    """Refresh caches bound to parameters edited by a standalone controller."""
    seen = set()
    for weight in weights:
        cache = getattr(weight, '_mesh_fp8_cache', None)
        if cache is not None and id(cache) not in seen:
            seen.add(id(cache))
            cache.refresh()
