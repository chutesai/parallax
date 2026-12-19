"""Opt-in passing Spark GB10 optimized training recipe for the participant spark_native path.

Recipe (verified n=5 PASS across 63B, p20, p16, p14, and p14 vs full-FP32):
  - grouped_t2_nvfp4 MoE experts (SM121 single-launch NVFP4 x 2-bit ternary)
  - qp_dense fp8_sr_dx dense linears + EDA merged FP8-SR input projection
  - batched document-masked SWA/MSA attention
  - OP-5 HybridMuonAdamW (BF16 Newton-Schulz + int8 momentum) + SP6 mode-5 adapter AdamW
  - exact BF16 LM head (BoundedBF16Head + tiled dW 32768 + owned_ce + compact tied embed grad)

This module is strictly opt-in (``optimized_recipe=True``). When ``optimized_recipe=False``
(the default), none of these kernels, hooks, or state objects are installed and execution
stays byte-for-byte identical to ``main``.
"""
from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
import types

import torch

from mesh.runtime.fleet_formats.tensors import require


# Approved Spark shapes: frozen fine3_f7168_k10 plus the n=5 parity-verified candidate shapes.
OPTIMIZED_SHAPE_OVERRIDES: dict[str, dict] = {
    'fine3_f7168_k10': {},
    'fine3_p20_e80_k4_f7168': {
        'n_routed_experts': 80,
        'num_experts_per_tok': 4,
        'hybrid_override_pattern': 'WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE',
    },
    'fine3_p16_e80_k4_f7680': {
        'n_routed_experts': 80,
        'num_experts_per_tok': 4,
        'moe_intermediate_size': 7680,
        'hybrid_override_pattern': 'WERERERE*EREREREWE*EREREREWE*EWE',
    },
    'fine3_p14_e96_k4_f7168': {
        'num_experts_per_tok': 4,
        'hybrid_override_pattern': 'WEREREREWE*EREREWERERE*EREWE',
    },
    'fine3_p12_e64_k6_f14080': {
        'benchmark_variant': 'fine3-shapes5b-v1',
        'n_routed_experts': 64,
        'num_experts_per_tok': 6,
        'moe_intermediate_size': 14080,
        'hybrid_override_pattern': 'WERERERE*EREREWERERE*EWE',
    },
    'fine3_p12_e80_k8_f11008_nosh': {
        'benchmark_variant': 'fine3-shapes5b-v1',
        'n_routed_experts': 80,
        'num_experts_per_tok': 8,
        'moe_intermediate_size': 11008,
        'n_shared_experts': 0,
        'shared_expert_intermediate_size': None,
        'hybrid_override_pattern': 'WERERERE*EREREWERERE*EWE',
    },
    'fine3_p20_e96_k10_f7168': {
        'benchmark_variant': 'fine3-shapeq-v1',
        'n_routed_experts': 96,
        'num_experts_per_tok': 10,
        'moe_intermediate_size': 7168,
        'hybrid_override_pattern': 'WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE',
    },
    'fine3_p16_e112_k10_f7168': {
        'benchmark_variant': 'fine3-shapeq-v1',
        'n_routed_experts': 112,
        'num_experts_per_tok': 10,
        'moe_intermediate_size': 7168,
        'hybrid_override_pattern': 'WERERERE*EREWERE*EREWERE*ERE*EWE',
    },
    'fine3_p2_e8_k2_f1024': {
        'benchmark_variant': 'fine3-small-dev-v1',
        'n_routed_experts': 8,
        'num_experts_per_tok': 2,
        'moe_intermediate_size': 1024,
        'shared_expert_intermediate_size': 1024,
        'hybrid_override_pattern': 'W*ERE',
    },
    'fine3_p2_e8_k2_d128_cpu': {
        'benchmark_variant': 'fine3-cpu-dev-v1',
        'd_model': 64,
        'vocab_size': 512,
        'n_q_heads': 2,
        'n_kv_heads': 1,
        'head_dim': 32,
        'headdim': 32,
        'gdn2_n_heads': 2,
        'gdn2_head_dim': 32,
        'msa_head_dim': 128,
        'msa_kv_latent_dim': 32,
        'msa_block_size': 128,
        'msa_sparse_topk': 4,
        'msa_index_loss_tokens': 16,
        'msa_index_query_chunk': 16,
        'msa_index_warmup_steps': 1000000,
        'moe_latent_dim': 64,
        'moe_intermediate_size': 64,
        'shared_expert_intermediate_size': 64,
        'n_routed_experts': 8,
        'num_experts_per_tok': 2,
        'sliding_window_size': 256,
        'max_seq_len': 4096,
        'hybrid_override_pattern': 'W*EWE',
    },
}

OPTIMIZED_SHAPES: tuple[str, ...] = tuple(OPTIMIZED_SHAPE_OVERRIDES.keys())


def shape_config(shape_id: str = 'fine3_f7168_k10'):
    """Return the exact MeshModelConfig for an approved Spark shape."""
    from .graph.config import MeshModelConfig

    require(
        type(shape_id) is str and shape_id in OPTIMIZED_SHAPE_OVERRIDES,
        f'unsupported Spark shape: {shape_id!r}',
    )
    row = dict(json.loads(Path(__file__).with_name('fine3.json').read_text())['config'])
    row.update(OPTIMIZED_SHAPE_OVERRIDES[shape_id])
    names = {f.name for f in fields(MeshModelConfig)}
    return MeshModelConfig(**{k: v for k, v in row.items() if k in names})


def match_approved_shape(config) -> str | None:
    """Return the approved shape_id matching ``config``, or None if unmatched."""
    from dataclasses import asdict

    for shape_id in OPTIMIZED_SHAPES:
        expected = asdict(shape_config(shape_id))
        if all(getattr(config, k, None) == v for k, v in expected.items()):
            return shape_id
    return None


def default_microbatch_rows(config) -> int:
    """Default microbatch row count matching the verified Spark bench geometry."""
    if int(getattr(config, 'num_experts_per_tok', 10)) <= 4:
        return 2
    if len(str(getattr(config, 'hybrid_override_pattern', ''))) <= 32:
        return 2
    return 1


class SRSeedState:
    """Checkpointable SR run-seed anchor persisted when optimized_recipe=True."""

    def __init__(self, run_seed: int):
        require(type(run_seed) is int, 'explicit integer sr_run_seed required')
        self.run_seed = int(run_seed)

    def state_dict(self) -> dict:
        return {'version': 1, 'run_seed': int(self.run_seed)}

    def load_state_dict(self, row: dict) -> None:
        require(
            type(row) is dict
            and set(row) == {'version', 'run_seed'}
            and row['version'] == 1
            and type(row['run_seed']) is int,
            'SR seed checkpoint state differs',
        )
        require(
            int(row['run_seed']) == self.run_seed,
            'checkpoint SR run_seed differs from mounted run seed',
        )


def build_optimized_trunk_optimizer(
    model,
    coordinator,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    adamw_betas: tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_state_block_size: int = 2048,
    muon_max_batch_elements: int = 32 * 1024 * 1024,
):
    """Build the passing OP-5 HybridMuonAdamW (BF16 NS + int8 momentum) for trunk parameters.

    Must be called BEFORE ``native_fine3_bindings(..., optimized_recipe=True)`` wraps
    dense ``nn.Linear`` modules in ``QPDenseLinear``, so attention Q/K/V head splitting
    inspects the underlying ``nn.Linear`` modules cleanly.
    """
    from mesh.optim.muon import HybridMuonAdamW, build_muon_parameter_plan

    adapter_ids = {id(p) for r in coordinator.runtimes for p in r.parameters}
    trunk = [p for p in model.parameters() if id(p) not in adapter_ids]
    decay_params = [p for p in trunk if p.ndim >= 2]
    nodecay_params = [p for p in trunk if p.ndim < 2]
    plan = build_muon_parameter_plan(
        model,
        scope='hidden',
        head_group_size=1,
        attention_modules=(
            'mesh.model.attention',
            'mesh.backends.spark_gb10.graph.attention',
            'mesh.participant.backends.spark_native.graph.attention',
        ),
    )
    return HybridMuonAdamW(
        [
            {'params': decay_params, 'lr': float(lr), 'weight_decay': float(weight_decay)},
            {'params': nodecay_params, 'lr': float(lr), 'weight_decay': 0.0},
        ],
        plan=plan,
        lr=float(lr),
        adamw_backend='torch',
        adamw_betas=adamw_betas,
        adamw_eps=adamw_eps,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_ns_steps=muon_ns_steps,
        muon_variant='scaled_muon',
        muon_momentum_dtype='int8',
        muon_state_block_size=muon_state_block_size,
        muon_max_batch_elements=muon_max_batch_elements,
        muon_telemetry_every=0,
        muon_ns_dtype='bf16',
        muon_grad_momentum_dtype='bf16',
    )


def validate_optimized_trunk_optimizer(trunk_optimizer) -> None:
    """Verify trunk_optimizer matches the passing OP-5 BF16 NS + int8 momentum recipe."""
    from mesh.optim.muon import HybridMuonAdamW

    require(
        isinstance(trunk_optimizer, HybridMuonAdamW),
        'optimized_recipe requires HybridMuonAdamW trunk optimizer (BF16 NS + int8 momentum)',
    )
    require(
        trunk_optimizer.muon.momentum_dtype == 'int8',
        'optimized_recipe requires HybridMuonAdamW with int8 momentum',
    )
    ns_dt = trunk_optimizer.muon.ns_dtype
    require(
        ns_dt in (None, 'bf16', torch.bfloat16),
        f'optimized_recipe requires BF16 Newton-Schulz (got ns_dtype={ns_dt!r})',
    )


def _install_eda_merged_fp8_dispatch(eda_mod=None) -> None:
    """Enable strict _MergedHProjFP8 ONLY for QPDenseLinear-wrapped EDA layers.

    Layers with plain nn.Linear projections execute the exact original _MergedHProj.
    When ``m.q_proj`` is ``QPDenseLinear`` (``optimized_recipe=True``), any unsupported
    input, autocast, weight, bias, or shape raises ``DynError`` rather than falling back.
    """
    if eda_mod is None:
        from .graph import eda as eda_mod

    if getattr(eda_mod, '_mesh_opt_fp8_dispatch_installed', False):
        return
    orig_merged = eda_mod._merged_h_projections

    def _dispatch_merged(m, h):
        from mesh.backends.spark_gb10.native.qp_dense import QPDenseLinear

        if not isinstance(m.q_proj, QPDenseLinear):
            return orig_merged(m, h)
        require(
            h.is_cuda and h.ndim == 3 and h.dtype == torch.float32,
            f'optimized EDA merged FP8 projection requires 3-D CUDA FP32 input (got device={h.device}, shape={tuple(h.shape)}, dtype={h.dtype})',
        )
        ac = torch.is_autocast_enabled('cuda')
        require(ac, 'optimized EDA merged FP8 projection requires active CUDA BF16 autocast')
        get_dt = getattr(torch, 'get_autocast_dtype', None)
        dt = get_dt('cuda') if get_dt is not None else torch.get_autocast_gpu_dtype()
        require(dt == torch.bfloat16, f'optimized EDA merged FP8 projection requires BF16 autocast (got {dt})')
        ws = (
            m.q_proj.weight, m.k_proj.weight, m.v_proj.weight,
            m.e_proj[0].weight, m.f_proj[0].weight,
            m.b_proj.weight, m.c_proj.weight, m.g_proj[0].weight,
        )
        K = h.shape[-1]
        require(
            all(w.dtype == torch.float32 and w.ndim == 2 and w.shape[1] == K for w in ws),
            'optimized EDA merged FP8 projection requires FP32 2-D weights matching input K',
        )
        require(
            m.b_proj.bias.dtype == torch.float32
            and m.c_proj.bias.dtype == torch.float32
            and m.b_proj.bias.shape == (ws[5].shape[0],)
            and m.c_proj.bias.shape == (ws[6].shape[0],),
            'optimized EDA merged FP8 projection requires matching FP32 b_proj/c_proj biases',
        )
        N_tot = sum(w.shape[0] for w in ws)
        M = h.shape[0] * h.shape[1]
        require(
            M >= 512 and M % 16 == 0 and K % 16 == 0 and N_tot % 16 == 0 and K <= 8192 and N_tot <= 8192,
            f'optimized EDA merged FP8 projection shape unsupported (M={M}, K={K}, N_tot={N_tot})',
        )
        from mesh.backends.spark_gb10.graph.eda import _MergedHProjFP8

        return _MergedHProjFP8.apply(
            h, *ws, m.b_proj.bias, m.c_proj.bias, m.q_proj.mode, m.q_proj.ordinal
        )

    eda_mod._merged_h_projections = _dispatch_merged
    eda_mod._mesh_opt_fp8_dispatch_installed = True


def _install_bar_forward_reuse() -> None:
    """Install exact bit-preserving SerialBarForwardLaunch on spark_native BAR forward."""
    from .graph import triton_block_attn_res as native_bar
    from mesh.backends.spark_gb10.native.ordered_bar_forward import SerialBarForwardLaunch

    cur = native_bar._block_attn_res_inter_stats_forward_kernel
    if not isinstance(cur, SerialBarForwardLaunch):
        native_bar._block_attn_res_inter_stats_forward_kernel = SerialBarForwardLaunch(cur)


def _install_sp6_adapter_adamw(adapter_opt) -> None:
    """Install exact SP6 mode-5 fused FP32 AdamW step via FederatedReLoRAAdamW hook (no AST/exec)."""
    from mesh.backends.spark_gb10.native.exact_optimizers import fused

    require(
        adapter_opt.config.adapter_optimizer == 'adamw'
        and not adapter_opt.adapter_masters
        and not adapter_opt.config.adapter_weight_decay,
        'optimized_recipe requires EX-18 adapter AdamW without masters or weight decay',
    )
    require(
        all(
            p.is_cuda and p.dtype in (torch.float32, torch.bfloat16)
            and all(m.dtype == torch.float32 for m in adapter_opt.moments[id(p)])
            for runtime in adapter_opt.runtimes
            for p in runtime.parameters
        ),
        'optimized_recipe SP6 adapter AdamW requires CUDA FP32/BF16 adapter parameters with FP32 moments',
    )

    def _fused_cell(self, runtime, parameter, clip, scale, mask, lr):
        m, v = self.moments[id(parameter)]
        fused(
            parameter, parameter.grad, m, v, clip, scale, mask,
            beta1=self.config.beta1, beta2=self.config.beta2, eps=self.config.eps,
            decay=lr * self.config.adapter_weight_decay, mode=5,
        )
        if parameter.grad.dtype == torch.float32:
            torch.autograd.graph.increment_version(parameter.grad)
        for _ in range(3):
            torch.autograd.graph.increment_version((m, v))
        torch.autograd.graph.increment_version(parameter)

    adapter_opt._custom_adamw_param_step = _fused_cell


def _pack_runtime_banks(runtime):
    """Pack a runtime's canonical logical ternary weights into 2-bit K-major CUDA banks."""
    from mesh.backends.spark_gb10.native.t2_nvfp4_grouped import pack_ternary_2bit_kmajor

    require(not runtime.scale_rows, 'grouped_t2_nvfp4 requires scalar per-expert scales')
    state = runtime.state
    E = int(runtime.n_experts)
    f = int(runtime.inter)
    z = int(runtime.d_in)
    dev = state.device
    # Direct transpose from flat main-ternary2 storage avoids allocating any int8
    # unpack intermediates and is bit-identical to pack_ternary_2bit_kmajor.
    if (
        state._packed_source_up is not None
        and state._packed_source_dn is not None
        and z % 4 == 0
        and f % 4 == 0
        and state._packed_source_up.numel() == E * f * (z // 4)
        and state._packed_source_dn.numel() == E * z * (f // 4)
    ):
        bank_up = state._packed_source_up.view(E, f, z // 4).transpose(1, 2).contiguous()
        bank_dn = state._packed_source_dn.view(E, z, f // 4).transpose(1, 2).contiguous()
        return bank_up, bank_dn, state.a_up.detach().float().clone(), state.a_dn.detach().float().clone()
    bank_up = torch.empty((E, z // 4, f), dtype=torch.uint8, device=dev)
    bank_dn = torch.empty((E, f // 4, z), dtype=torch.uint8, device=dev)
    # Process in bounded chunks to keep temporary int8 unpack memory small on UMA.
    chunk = 16
    for e0 in range(0, E, chunk):
        e1 = min(e0 + chunk, E)
        eids = torch.arange(e0, e1, device=dev, dtype=torch.long)
        up_c, dn_c = state.ternary_rows(eids)
        bank_up[e0:e1].copy_(pack_ternary_2bit_kmajor(up_c))
        bank_dn[e0:e1].copy_(pack_ternary_2bit_kmajor(dn_c))
        del up_c, dn_c
    return bank_up, bank_dn, state.a_up.detach().float().clone(), state.a_dn.detach().float().clone()


def refresh_grouped_execution(model) -> None:
    """Rebuild grouped_t2_nvfp4 execution banks from authoritative runtime.state.

    Shares the lossless K-major 2-bit tensor pair with ``runtime.state``
    (``_ternary2_cache_is_source = True``) and releases the duplicate flat
    ``_packed_source_up/_packed_source_dn`` tensors (saves ~13.1 GiB on p20).
    """
    from mesh.backends.spark_gb10.native.fp8_dense import clear_weight_cache
    from mesh.backends.spark_gb10.native.grouped_moe import install_grouped_t2_nvfp4
    from mesh.backends.spark_gb10.graph.eda import clear_merged_h_cache

    clear_weight_cache()
    clear_merged_h_cache()
    for ordinal, moe in enumerate(model.moes):
        runtime = moe.runtime
        state = runtime.state
        if (
            state._ternary2_cache_is_source
            and state._ternary2_cache is not None
            and not state._ternary2_source_on_host
            and state.t_gate is None
        ):
            bank_up, bank_dn = state._ternary2_cache
            a_up = state.a_up.detach().float().clone()
            a_dn = state.a_dn.detach().float().clone()
        else:
            bank_up, bank_dn, a_up, a_dn = _pack_runtime_banks(runtime)
            if state._packed_source_up is not None and state.t_gate is None:
                state._ternary2_cache = (bank_up, bank_dn)
                state._ternary2_cache_is_source = True
                state._ternary2_source_on_host = False
                state._packed_source_up = None
                state._packed_source_dn = None
        install_grouped_t2_nvfp4(moe.packed, bank_up, bank_dn, a_up, a_dn, ordinal=ordinal)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def refresh_grouped_synced(model, runtime_index: int, expert_id: int) -> None:
    """Incrementally repack one synced expert into its grouped_t2_nvfp4 execution bank."""
    from mesh.backends.spark_gb10.native.t2_nvfp4_grouped import pack_ternary_2bit_kmajor

    moe = model.moes[runtime_index]
    packed = moe.packed
    require(
        hasattr(packed, '_grouped_bank_up'),
        'refresh_grouped_synced requires grouped_t2_nvfp4 execution banks to be initialized',
    )
    runtime = moe.runtime
    require(not runtime.scale_rows, 'grouped_t2_nvfp4 requires scalar per-expert scales')
    state = runtime.state
    eid = torch.tensor([int(expert_id)], device=state.device, dtype=torch.long)
    up_e, dn_e = state.ternary_rows(eid)
    with torch.no_grad():
        packed._grouped_bank_up[expert_id].copy_(pack_ternary_2bit_kmajor(up_e)[0])
        packed._grouped_bank_dn[expert_id].copy_(pack_ternary_2bit_kmajor(dn_e)[0])
        packed._grouped_alpha_up[expert_id].copy_(state.a_up[expert_id].float())
        packed._grouped_alpha_dn[expert_id].copy_(state.a_dn[expert_id].float())
        max_alpha_dn = float(packed._grouped_alpha_dn.detach().abs().max().item()) if packed._grouped_alpha_dn.numel() > 0 else 1.0
        packed._grouped_dp_tscale = -0.25 / max(1.0, max_alpha_dn)
        packed._grouped_bf16_cache = None


def clear_step_caches() -> None:
    """Invalidate FP8 dense and EDA merged weight caches after an optimizer step."""
    try:
        from mesh.backends.spark_gb10.native.fp8_dense import clear_weight_cache
    except ModuleNotFoundError:
        clear_weight_cache = None
    from mesh.backends.spark_gb10.graph.eda import clear_merged_h_cache

    if clear_weight_cache is not None:
        clear_weight_cache()
    clear_merged_h_cache()


_NATIVE_ORDERED_INSTALLED = False


def configure_ordered_reductions(enabled: bool) -> None:
    """Enable or disable deterministic ordered reductions across all optimized Spark kernels.

    When enabled, replaces every FP32 atomicAdd in the optimized path:
      1. grouped_t2_nvfp4 forward zd & backward dzu (coord_atomic=False -> t2_reduce_coords_r)
      2. EDA depthwise conv backward dW (FixedLaunch -> _dw_fixed + _reduce_fixed)
      3. BlockAttnRes inter-stats backward (FixedBarLaunch -> _bar_inter_fixed + _reduce_fixed)
      4. PyTorch/cuBLAS/cuDNN deterministic dispatch (CUBLAS_WORKSPACE_CONFIG=:4096:8)
    """
    global _NATIVE_ORDERED_INSTALLED
    import os
    from mesh.backends.spark_gb10 import ordered as gb10_ordered
    from mesh.backends.spark_gb10 import ordered_kernels as dk
    from mesh.backends.spark_gb10.native import grouped_moe

    enabled = bool(enabled)
    grouped_moe.set_ordered_reductions(enabled)
    if enabled:
        require(
            os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
            'ordered_reductions requires CUBLAS_WORKSPACE_CONFIG=:4096:8',
        )
        from mesh.backends.spark_gb10 import recipes as gb10_recipes

        gb10_ordered.select(True)
        gb10_recipes.set_deterministic_mode(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ['MESH_DETERMINISTIC_BLOCK_ATTN_RES'] = '1'
        if not _NATIVE_ORDERED_INSTALLED:
            from .graph import eda as native_eda
            from .graph import triton_block_attn_res as native_bar

            kernels = list(native_eda._conv_kernels())
            if not isinstance(kernels[3], gb10_ordered.FixedLaunch):
                kernels[3] = gb10_ordered.FixedLaunch(dk._dw_fixed, [(3, 'DW')], 'conv', kernels[3])
                native_eda._CONV_KERNELS = tuple(kernels)
            if not isinstance(native_bar._block_attn_res_inter_stats_backward_kernel, gb10_ordered.FixedBarLaunch):
                native_bar._block_attn_res_inter_stats_backward_kernel = gb10_ordered.FixedBarLaunch(
                    native_bar._block_attn_res_inter_stats_backward_kernel
                )
            _NATIVE_ORDERED_INSTALLED = True
    else:
        from mesh.backends.spark_gb10 import recipes as gb10_recipes

        gb10_ordered.select(False)
        gb10_recipes.set_deterministic_mode(False)
        os.environ['MESH_DETERMINISTIC_BLOCK_ATTN_RES'] = '0'


def install_optimized_components(model, coordinator, *, head_tile: int = 32768, ordered_reductions: bool = False):
    """Install the passing Spark GB10 optimized kernel stack on ``model`` and ``coordinator``.

    Returns ``(head, ce_loss_fn, compact_embed_state, head_chunk_size)``.
    """
    from .graph.attention import AttentionLayer, MSAAttentionLayer
    from .graph.eda import EDALayer
    from .native import beta_wgrad as native_beta_wgrad

    require(next(model.parameters()).is_cuda, 'optimized_recipe requires a CUDA model')

    # 1. Batched attention (SWA FlexAttention + batched MSA projections)
    model._batch_attention = True
    model._swa_windows = {
        layer.sliding_window_size
        for layer in model.layers
        if isinstance(layer, AttentionLayer)
    }

    # 2. QP dense FP8-SR dX on all qualifying dense linears (preserves Parameter identities)
    from mesh.backends.spark_gb10.native.qp_dense import install_qp_dense

    install_qp_dense(model, mode='fp8_sr_dx', components='all', save_x_fp8=False, min_dim=512)
    _install_eda_merged_fp8_dispatch()

    # 3. EDA backend, dynamic-shape MSA selector, and exact BAR forward reuse
    from mesh.backends.spark_gb10.native import msa_selector as opt_msa_selector

    for layer in model.layers:
        if isinstance(layer, EDALayer):
            layer.backend = 'fla_kda_2t'
        if isinstance(layer, MSAAttentionLayer):
            opt_msa_selector.install(layer)

    _install_bar_forward_reuse()
    _install_sp6_adapter_adamw(coordinator.optimizer)

    # 4. Exact BF16 head (BoundedBF16Head + tiled dW 32768 + owned_ce + compact tied embed grad)
    from mesh.backends.spark_gb10.head import BoundedBF16Head
    from mesh.backends.spark_gb10.native import cached_head as gb10_cached_head
    from mesh.backends.spark_gb10.native.tiled_head import install as install_tiled_head
    from mesh.backends.spark_gb10.native.owned_ce import head_cross_entropy_sum

    gb10_cached_head._dx384_on = False
    if gb10_cached_head._HeadChunk.__name__ != 'TiledHead':
        install_tiled_head(head_tile)
    ce_loss_fn = head_cross_entropy_sum

    head = BoundedBF16Head(model.lm_head.weight)

    compact_embed_state = None
    if getattr(model.config, 'tie_word_embeddings', False):
        from mesh.backends.spark_gb10.native.ordered_embedding import CompactGradient

        compact_embed_state = CompactGradient(model.embed.weight)
        registry = getattr(native_beta_wgrad._DirectEmbedding, '_mesh_compact_embed_registry', None)
        if registry is None:
            registry = {}
            _orig_emb_bwd = native_beta_wgrad._DirectEmbedding.backward

            def _compact_emb_bwd(ctx, gradient, _reg=registry, _orig=_orig_emb_bwd):
                st = _reg.get(id(ctx.weight_ref))
                if st is None or ctx.weight_ref is not st.weight or not ctx.needs_input_grad[1]:
                    return _orig(ctx, gradient)
                (ids,) = ctx.saved_tensors
                st.add(ids.reshape(-1), gradient.reshape(-1, st.weight.shape[1]))
                return None, None

            native_beta_wgrad._DirectEmbedding._mesh_compact_embed_registry = registry
            native_beta_wgrad._DirectEmbedding.backward = staticmethod(
                torch.autograd.function.once_differentiable(_compact_emb_bwd)
            )
        registry[id(model.embed.weight)] = compact_embed_state

        _orig_end_step = head.end_step

        def _bound_end_step(self, _state=compact_embed_state, _orig=_orig_end_step):
            if _state.bank is not None:
                require(
                    self.pending_grad is not None,
                    'compact embedding commit requires active BF16 head pending_grad',
                )
                _state.commit(self.pending_grad)
            return _orig()

        head.end_step = types.MethodType(_bound_end_step, head)

    configure_ordered_reductions(bool(ordered_reductions))
    from torch._inductor import config as inductor_config
    from torch._dynamo import config as dynamo_config

    inductor_config.compile_threads = 1
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, 4096)
    dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, 8192)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    from mesh.backends.spark_gb10.flex_masks import warm_flex_shapes

    warm_flex_shapes(model)

    return head, ce_loss_fn, compact_embed_state, 4096


def install_optimized_components_gb10(model, coordinator, *, head_tile: int = 32768, ordered_reductions: bool = False):
    """Install the passing Spark GB10 optimized kernel stack on a ``spark_gb10.tuned.Fine3Model``."""
    from mesh.backends.spark_gb10.graph import eda as gb10_eda
    from mesh.backends.spark_gb10.graph.attention import AttentionLayer, MSAAttentionLayer
    from mesh.backends.spark_gb10.graph.eda import EDALayer
    from mesh.backends.spark_gb10.native import beta_wgrad as gb10_beta_wgrad

    require(next(model.parameters()).is_cuda, 'optimized_recipe requires a CUDA model')

    model._batch_attention = True
    model._swa_windows = {
        layer.sliding_window_size
        for layer in model.layers
        if isinstance(layer, AttentionLayer)
    }

    from mesh.backends.spark_gb10.native.qp_dense import install_qp_dense
    install_qp_dense(model, mode='fp8_sr_dx', components='all', save_x_fp8=False, min_dim=512)
    _install_eda_merged_fp8_dispatch(gb10_eda)

    from mesh.backends.spark_gb10.native import msa_selector as opt_msa_selector
    for layer in model.layers:
        if isinstance(layer, EDALayer):
            layer.backend = 'fla_kda_2t'
        if isinstance(layer, MSAAttentionLayer):
            opt_msa_selector.install(layer)

    from mesh.backends.spark_gb10.graph import triton_block_attn_res as gb10_bar
    from mesh.backends.spark_gb10.native.ordered_bar_forward import SerialBarForwardLaunch
    cur = gb10_bar._block_attn_res_inter_stats_forward_kernel
    if not isinstance(cur, SerialBarForwardLaunch):
        gb10_bar._block_attn_res_inter_stats_forward_kernel = SerialBarForwardLaunch(cur)
    _install_sp6_adapter_adamw(coordinator.optimizer)

    from mesh.backends.spark_gb10.head import BoundedBF16Head
    from mesh.backends.spark_gb10.native import cached_head as gb10_cached_head
    from mesh.backends.spark_gb10.native.tiled_head import install as install_tiled_head
    from mesh.backends.spark_gb10.native.owned_ce import head_cross_entropy_sum

    gb10_cached_head._dx384_on = False
    if gb10_cached_head._HeadChunk.__name__ != 'TiledHead':
        install_tiled_head(head_tile)
    ce_loss_fn = head_cross_entropy_sum

    head = BoundedBF16Head(model.lm_head.weight)

    compact_embed_state = None
    if getattr(model.config, 'tie_word_embeddings', False):
        from mesh.backends.spark_gb10.native.ordered_embedding import CompactGradient

        compact_embed_state = CompactGradient(model.embed.weight)
        registry = getattr(gb10_beta_wgrad._DirectEmbedding, '_mesh_compact_embed_registry', None)
        if registry is None:
            registry = {}
            _orig_emb_bwd = gb10_beta_wgrad._DirectEmbedding.backward

            def _compact_emb_bwd(ctx, gradient, _reg=registry, _orig=_orig_emb_bwd):
                st = _reg.get(id(ctx.weight_ref))
                if st is None or ctx.weight_ref is not st.weight or not ctx.needs_input_grad[1]:
                    return _orig(ctx, gradient)
                (ids,) = ctx.saved_tensors
                st.add(ids.reshape(-1), gradient.reshape(-1, st.weight.shape[1]))
                return None, None

            gb10_beta_wgrad._DirectEmbedding._mesh_compact_embed_registry = registry
            gb10_beta_wgrad._DirectEmbedding.backward = staticmethod(
                torch.autograd.function.once_differentiable(_compact_emb_bwd)
            )
        registry[id(model.embed.weight)] = compact_embed_state

        _orig_end_step = head.end_step

        def _bound_end_step(self, _state=compact_embed_state, _orig=_orig_end_step):
            if _state.bank is not None:
                require(
                    self.pending_grad is not None,
                    'compact embedding commit requires active BF16 head pending_grad',
                )
                _state.commit(self.pending_grad)
            return _orig()

        head.end_step = types.MethodType(_bound_end_step, head)

    configure_ordered_reductions(bool(ordered_reductions))
    from torch._inductor import config as inductor_config
    from torch._dynamo import config as dynamo_config

    inductor_config.compile_threads = 1
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, 4096)
    dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, 8192)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    from mesh.backends.spark_gb10.flex_masks import warm_flex_shapes

    warm_flex_shapes(model)

    return head, ce_loss_fn, compact_embed_state, 4096


def get_nvfp4_telemetry() -> dict:
    from mesh.backends.spark_gb10.native.t2_nvfp4_grouped import get_nvfp4_telemetry as _get

    return _get()


def reset_nvfp4_telemetry() -> None:
    from mesh.backends.spark_gb10.native.t2_nvfp4_grouped import reset_nvfp4_telemetry as _reset

    _reset()
