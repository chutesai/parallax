"""Full hybrid Nemotron-3 model assembly.

Interleaves recurrent mixers, Attention, and MoE layers according to the
hybrid_override_pattern from the config. Provides the EGGROLL integration
API for parameter specification and expert extract/inject.
"""

from __future__ import annotations

import contextlib
import math
import os

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mesh.eggroll.perturbation import ESParamSpec
from mesh.model import longctx as _longctx
from mesh.model import norm_gain as _norm_gain
from mesh.model.config import MeshModelConfig
from mesh.model.gdn2_limits import (
    assert_process_gdn2_limits,
    guard_eager_pinned_gdn2_limits,
)
from mesh.model.hash_router import HashRouterSpec, stats_summary, token_context


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Args:
        d_model: Feature dimension.
        eps: Epsilon for numerical stability.
    """

    # --prenorm-rms-floor (mesh/runtime/first_block_lane.install_prenorm_floor)
    # sets ``rms_floor`` on the configured layers' pre-norms only; 0 = the
    # historical forward verbatim (mesh/model/rms_floor.py).
    supports_rms_floor = True

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        # MESH_NORM_GAIN_FP32=1 (mesh/model/norm_gain.py): an fp32 gain that
        # AdamW can actually move; unset, the ambient default dtype (bf16
        # under the trainer's construction window), byte-identical.
        self.weight = nn.Parameter(torch.ones(d_model, dtype=_norm_gain.norm_gain_dtype()))
        self.eps = eps
        self.rms_floor = 0.0
        # config.final_norm_unit_gain (WP3): the gain vector is used at RMS 1
        # (direction only); the global output scale then belongs to the tied
        # head's fp32 scalar ``logit_scale_log`` (a Parameter registered on the
        # final norm by MeshModel so it rides the norm lanes by name).
        self.unit_gain = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = _norm_gain.gain_for(self.weight, x.dtype)
        if getattr(self, "unit_gain", False):
            rms = weight.float().pow(2).mean().add(self.eps).sqrt()
            weight = (weight.float() / rms).to(weight.dtype)
        if getattr(self, "rms_floor", 0.0) > 0.0:
            from mesh.model.rms_floor import rms_norm_floored

            return rms_norm_floored(x, weight, self.eps, self.rms_floor)
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), weight, self.eps).to(x.dtype)
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * weight


class MeshModel(nn.Module):
    """Hybrid recurrent / Attention / MoE model.

    Builds the full layer stack from config.hybrid_override_pattern:
      M = Mamba-2/3, R = Gated DeltaNet-2, N = M2RNN, G = minGRU,
      E = MoE, D = dense FFN, W = sliding-window attention, * = full/global attention.  Optional
      ATLAS-style memory sidecars are attached by config, not pattern chars.

    Args:
        config: Model configuration.
        use_mamba_stub: If True, use CPU-compatible Mamba stub.
    """

    def __init__(
        self,
        config: MeshModelConfig,
        use_mamba_stub: bool = False,
        owned_experts: Optional[set[int]] = None,
        lazy_expert_init: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        from mesh.model.gdn2_onorm import assert_onorm_env
        from mesh.model.gdn2_limits import assert_recurrent_backend_env
        assert_recurrent_backend_env(config)
        if config.recurrent_backend == "gdn2":
            assert_onorm_env(config.gdn2_onorm_eps, config.gdn2_onorm_rms_floor)
        import os as _os

        self._act_checkpoint = _os.environ.get("MESH_ACT_CHECKPOINT", "0") == "1"
        self._layer_profile = _os.environ.get("MESH_LAYER_PROFILE", "0") == "1"

        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        # Hash selection: one resolved spec (counts file sha-verified once)
        # shared by every MoE layer; each router builds its own layer table.
        self._hash_router_spec: Optional[HashRouterSpec] = (
            HashRouterSpec.from_config(config)
            if config.moe_router_selection_mode == "hash"
            else None
        )
        self.layers = nn.ModuleList()

        moe_idx = 0
        mamba_idx = 0
        global_attn_idx = 0
        for char in config.hybrid_override_pattern:
            if char == "M":
                self.layers.append(self._make_mamba(config, use_mamba_stub, mamba_idx))
                mamba_idx += 1
            elif char == "R":
                if config.recurrent_backend == "eda":
                    from mesh.model.eda import EDALayer
                    self.layers.append(EDALayer(
                        config.d_model, config.gdn2_n_heads or config.n_q_heads,
                        config.gdn2_head_dim or config.head_dim,
                        chunk_size=config.gdn2_chunk_size, erase_rank=config.eda_erase_rank,
                        decay_rank=config.eda_decay_rank, gate_lower=config.eda_gate_lower,
                        onorm_eps=config.eda_onorm_eps, scale_mode=config.eda_scale_mode,
                        backend=config.eda_kernel_backend))
                else:
                    self.layers.append(self._make_gdn2(config))
            elif char == "N":
                self.layers.append(self._make_m2rnn(config))
            elif char == "G":
                self.layers.append(self._make_mingru(config))
            elif char == "E":
                self.layers.append(
                    self._make_moe(
                        config,
                        owned_experts,
                        moe_idx,
                        lazy_expert_init,
                        hash_spec=self._hash_router_spec,
                    )
                )
                moe_idx += 1
            elif char == "D":
                self.layers.append(self._make_dense_ffn(config))
            elif char == "W":
                layer = self._make_attention(config, sliding_window=True)
                pinned = dict(config.pinned_swa_windows).get(len(self.layers))
                if pinned is not None:
                    layer._pinned_sliding_window_size = pinned
                    layer.sliding_window_size = pinned
                self.layers.append(layer)
            elif char == "*":
                self.layers.append(
                    self._make_attention(
                        config,
                        sliding_window=False,
                        global_index=global_attn_idx,
                    )
                )
                global_attn_idx += 1
            else:
                raise ValueError(
                    f"Unknown layer type '{char}' in pattern. Use M, R, N, G, E, D, W, or *."
                )

        # Block Attention Residuals (optional).
        if config.use_mhc:
            from mesh.model.mhc import (
                ManifoldConstrainedHyperConnection,
                ManifoldConstrainedHyperConnectionHead,
            )

            self.mhc = nn.ModuleList(
                [
                    ManifoldConstrainedHyperConnection(
                        n_streams=config.mhc_n_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                        d_model=config.d_model,
                        init_mode=config.mhc_init_mode,
                    )
                    for _ in self.layers
                ]
            )
            self.mhc_head = ManifoldConstrainedHyperConnectionHead(
                n_streams=config.mhc_n_streams,
                d_model=config.d_model,
                init_mode=config.mhc_init_mode,
            )
        else:
            self.mhc = nn.ModuleList()
            self.mhc_head = None

        if config.use_block_attn_res:
            from mesh.model.block_attn_res import BlockAttnRes

            if config.use_mhc:
                # Legacy stacked mHC + gated macro-boundary path.  The paper-style
                # Block AttnRes path below is used when mHC is off.
                attn_positions = [
                    i for i, c in enumerate(config.hybrid_override_pattern) if c in {"W", "*"}
                ]
                self._block_attn_res_mode = "mhc_macro"
                self._block_attn_res_block_size = 0
                self._block_boundary_set = set(attn_positions)
                self.block_attn_res = nn.ModuleList(
                    [BlockAttnRes(config.d_model) for _ in attn_positions]
                )
                self.block_attn_res_head: nn.Module | None = None
                self.block_attn_res_gates = nn.ParameterList(
                    [nn.Parameter(torch.zeros(())) for _ in attn_positions]
                )
            else:
                self._block_attn_res_mode = "paper"
                self._block_attn_res_block_size = self._resolve_block_attn_res_block_size(config)
                self._block_boundary_set = set(
                    range(
                        self._block_attn_res_block_size,
                        len(self.layers),
                        self._block_attn_res_block_size,
                    )
                )
                self.block_attn_res = nn.ModuleList(
                    [BlockAttnRes(config.d_model) for _ in self.layers]
                )
                self.block_attn_res_head = BlockAttnRes(config.d_model)
                self.block_attn_res_gates = nn.ParameterList()
        else:
            self._block_attn_res_mode = "off"
            self._block_attn_res_block_size = 0
            self._block_boundary_set = set()
            self.block_attn_res = nn.ModuleList()
            self.block_attn_res_head = None
            self.block_attn_res_gates = nn.ParameterList()

        self._atlas_memory_map = self._resolve_atlas_memory_map(config)
        self.atlas_memory_addons = nn.ModuleList(
            [self._make_atlas_memory(config) for _ in self._atlas_memory_map]
        )
        self._adaptive_loop_layers = config.resolved_adaptive_loop_layers()
        self._adaptive_loop_blocks = config.resolved_adaptive_loop_blocks()
        self._adaptive_loop_block_starts = {
            positions[0]: (positions, depth) for positions, depth in self._adaptive_loop_blocks
        }
        self._adaptive_loop_block_covered = {
            pos for positions, _depth in self._adaptive_loop_blocks for pos in positions
        }

        # Identify MoE layer positions for async prefetch pipeline.
        # Stored as list of indices into self.layers where MoE layers live.
        from mesh.model.moe import MoELayer as _MoELayer

        self._moe_positions: list[int] = [
            i for i, layer in enumerate(self.layers) if isinstance(layer, _MoELayer)
        ]

        # Async ternary prefetch: overlap next MoE layer's unpack with current
        # MoE layer's compute. Stream created lazily on first CUDA forward.
        self._prefetch_stream: Optional[torch.cuda.Stream] = None
        self._prefetch_hooks_installed: bool = False

        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embed and lm_head weight tensors. With tying
        # (WP3) the shared matrix is initialized at RMS 1/sqrt(d) (it is the
        # head), the token INPUT is scaled by ``_input_scale`` (sqrt(d) unless
        # ``tied_input_scale`` says otherwise) so the residual stream enters at
        # unit RMS, and an fp32 output scalar exp(final_norm.logit_scale_log)
        # multiplies the head's input: logits = exp(a) * lm_head(final_norm(x)).
        self._input_scale = 1.0
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight
            nn.init.normal_(self.embed.weight, mean=0.0, std=float(config.d_model) ** -0.5)
            scale = getattr(config, "tied_input_scale", None)
            self._input_scale = float(float(config.d_model) ** 0.5 if scale is None else scale)
        if getattr(config, "final_norm_unit_gain", False):
            self.final_norm.unit_gain = True
        # MESH_INIT_OUTPUT_SCALE (NEXT.md section 8): the tied head's initial
        # output scale, sealed from the n30 two-arm smoke; 1.0 (unset) is the
        # legacy zeros(1) init exactly. It lives in the learnable fp32 logit
        # scalar, so a model without that scalar refuses a non-default value
        # instead of silently ignoring it.
        initial_scale = float(os.environ.get("MESH_INIT_OUTPUT_SCALE", "1.0"))
        if not math.isfinite(initial_scale) or initial_scale <= 0:
            raise ValueError("MESH_INIT_OUTPUT_SCALE must be finite and positive")
        # MESH_LOGIT_SCALE_{LR_MULT,MAX,FREEZE} (mesh/model/norm_gain.LogitScaleControl);
        # all unset = the historical learnable scalar. The model owns the bound (forward
        # clamp) and the freeze; the trainer owns the LR multiplier and the post-step clamp.
        logit_ctl = _norm_gain.LogitScaleControl.from_env()
        self._logit_scale_log_max: Optional[float] = None
        self._logit_scale_max: Optional[float] = None   # the bound as sealed (exports record it verbatim)
        if getattr(config, "logit_scale_learnable", False):
            # fp32 regardless of the ambient (bf16) construction dtype, like the
            # fp32 norm gains; name ``final_norm.logit_scale_log`` -> trainer
            # ``_is_norm`` (avg class), adam family ``norm``, no weight decay
            # (mesh/model/norm_gain.logit_scale_no_decay_ids).
            self.final_norm.logit_scale_log = nn.Parameter(
                torch.zeros(1, dtype=torch.float32) if initial_scale == 1.0
                else torch.full((1,), math.log(initial_scale), dtype=torch.float32))
            if logit_ctl.freeze:
                self.final_norm.logit_scale_log.requires_grad_(False)
            if logit_ctl.max_scale is not None:
                if initial_scale > logit_ctl.max_scale:
                    raise ValueError(
                        f"MESH_INIT_OUTPUT_SCALE={initial_scale} exceeds MESH_LOGIT_SCALE_MAX={logit_ctl.max_scale}")
                self._logit_scale_log_max = logit_ctl.log_max
                self._logit_scale_max = logit_ctl.max_scale
        elif initial_scale != 1.0:
            raise ValueError(
                f"MESH_INIT_OUTPUT_SCALE={initial_scale} needs the learnable tied-head logit scale "
                "(logit_scale_learnable=True); refusing to ignore it silently")
        elif logit_ctl.active:
            raise ValueError(
                f"{'/'.join(_norm_gain.LOGIT_SCALE_ENV_KEYS)} need the learnable tied-head logit scale "
                "(logit_scale_learnable=True); refusing to ignore them silently")

        # MTP heads (optional).
        if config.mtp_n_heads > 0:
            from mesh.model.mtp import MTPHead

            if config.mtp_shared_weights:
                # GLM-5/Nemotron style: single shared proj+norm, used N times.
                shared_head = MTPHead(config.d_model, config.vocab_size)
                shared_head.lm_head = self.lm_head
                self.mtp_heads = nn.ModuleList([shared_head])
                self._mtp_n_depths = config.mtp_n_heads
            else:
                self.mtp_heads = nn.ModuleList(
                    [MTPHead(config.d_model, config.vocab_size) for _ in range(config.mtp_n_heads)]
                )
                self._mtp_n_depths = config.mtp_n_heads
                for head in self.mtp_heads:
                    head.lm_head = self.lm_head
        else:
            self.mtp_heads = nn.ModuleList()
            self._mtp_n_depths = 0

        # Fast layers publish one process-global pair. A drift between
        # constructions is visible here. Each forward re-checks the recorded
        # pinned strings once, before any layer runs.
        if config.recurrent_backend == "gdn2":
            assert_process_gdn2_limits()

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # A backend substitution is a new generation, never a partial load.
        recurrent = {f"layers.{i}." for i, c in enumerate(self.config.hybrid_override_pattern) if c == "R"}
        for prefix in recurrent:
            keys = [k for k in state_dict if k.startswith(prefix)]
            if not keys:
                continue
            saved_eda = any(k.startswith(prefix + "_fast_impl.e_proj.") for k in keys)
            if saved_eda != (self.config.recurrent_backend == "eda"):
                raise RuntimeError("refusing recurrent checkpoint backend substitution (GDN2 <-> EDA)")
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    @staticmethod
    def _resolve_atlas_memory_map(config: MeshModelConfig) -> dict[int, int]:
        if config.atlas_memory_positions:
            positions = [
                int(item.strip())
                for item in config.atlas_memory_positions.split(",")
                if item.strip()
            ]
        else:
            count = max(0, int(config.atlas_memory_count))
            if count <= 0:
                return {}
            eligible_chars = set(config.atlas_memory_after)
            candidates = [
                idx
                for idx, char in enumerate(config.hybrid_override_pattern)
                if char in eligible_chars
            ]
            if not candidates:
                return {}
            if count >= len(candidates):
                positions = candidates
            else:
                # Spread sidecars across the latter half first; this makes the
                # memory branch an upper-stack augment rather than early noise.
                start = len(candidates) // 2
                pool = candidates[start:] or candidates
                if count > len(pool):
                    pool = candidates
                if count == 1:
                    positions = [pool[-1]]
                else:
                    positions = [
                        pool[round(i * (len(pool) - 1) / (count - 1))] for i in range(count)
                    ]
        n_layers = len(config.hybrid_override_pattern)
        seen: list[int] = []
        for pos in positions:
            if pos < 0 or pos >= n_layers:
                raise ValueError(f"atlas_memory position {pos} outside layer range [0, {n_layers})")
            if pos not in seen:
                seen.append(pos)
        return {layer_idx: addon_idx for addon_idx, layer_idx in enumerate(seen)}

    @staticmethod
    def _resolve_block_attn_res_block_size(config: MeshModelConfig) -> int:
        n_layers = len(config.hybrid_override_pattern)
        explicit = config.block_attn_res_block_size
        if explicit is not None:
            if explicit < 1:
                raise ValueError("block_attn_res_block_size must be >= 1")
            return int(explicit)
        target_blocks = max(1, int(config.block_attn_res_n_blocks))
        return max(1, n_layers // target_blocks)

    @staticmethod
    def _make_atlas_memory(config: MeshModelConfig) -> nn.Module:
        from mesh.model.atlas_memory import AtlasMemoryAddon

        return AtlasMemoryAddon(
            config.d_model,
            memory_dim=config.atlas_memory_dim or max(1, config.d_model // 4),
            segment_size=config.atlas_memory_segment_size,
            gate_init=config.atlas_memory_gate_init,
        )

    @staticmethod
    def _make_mamba(config: MeshModelConfig, use_stub: bool, mamba_ordinal: int) -> nn.Module:
        mode = config.mamba_layer_mode(mamba_ordinal)
        if mode == "2":
            if use_stub:
                from mesh.model._mamba_stub import Mamba2StubLayer

                return Mamba2StubLayer(
                    d_model=config.d_model,
                    d_state=config.d_state,
                    expand=config.expand,
                    headdim=config.headdim,
                )
            from mesh.model.mamba2 import Mamba2Layer

            return Mamba2Layer(
                d_model=config.d_model,
                d_state=config.d_state,
                expand=config.expand,
                headdim=config.headdim,
            )

        if not config.use_mamba3:
            raise ValueError(
                f"Mamba layer mode {mode!r} requires use_mamba3=True; "
                "use mode '2' for Mamba-2 layers"
            )

        is_mimo = mode == "M"
        chunk_size = (
            config.mamba3_chunk_size_for_layer(mamba_ordinal)
            if config.use_mamba3
            else config.mamba3_chunk_size
        )
        if config.use_mamba3:
            if use_stub:
                from mesh.model._mamba3_stub import Mamba3StubLayer

                return Mamba3StubLayer(
                    d_model=config.d_model,
                    d_state=config.d_state,
                    expand=config.expand,
                    headdim=config.headdim,
                    is_mimo=is_mimo,
                    mimo_rank=config.mamba3_mimo_rank,
                    rope_fraction=config.mamba3_rope_fraction,
                    chunk_size=chunk_size,
                )
            from mesh.model.mamba3 import Mamba3Layer

            return Mamba3Layer(
                d_model=config.d_model,
                d_state=config.d_state,
                expand=config.expand,
                headdim=config.headdim,
                is_mimo=is_mimo,
                mimo_rank=config.mamba3_mimo_rank,
                rope_fraction=config.mamba3_rope_fraction,
                chunk_size=chunk_size,
            )

        if use_stub:
            from mesh.model._mamba_stub import Mamba2StubLayer

            return Mamba2StubLayer(
                d_model=config.d_model,
                d_state=config.d_state,
                expand=config.expand,
                headdim=config.headdim,
            )
        from mesh.model.mamba2 import Mamba2Layer

        return Mamba2Layer(
            d_model=config.d_model,
            d_state=config.d_state,
            expand=config.expand,
            headdim=config.headdim,
        )

    @staticmethod
    def _make_mingru(config: MeshModelConfig) -> nn.Module:
        from mesh.model.mingru import MinGRULayer

        return MinGRULayer(
            d_model=config.d_model,
            expansion_factor=config.expand,
        )

    @staticmethod
    def _make_gdn2(config: MeshModelConfig) -> nn.Module:
        from mesh.model.gdn2 import GatedDeltaNet2Layer

        return GatedDeltaNet2Layer(
            d_model=config.d_model,
            n_heads=config.gdn2_n_heads or config.n_q_heads,
            head_dim=config.gdn2_head_dim or config.head_dim,
            chunk_size=config.gdn2_chunk_size,
            decay_bias=config.gdn2_decay_bias,
            erase_bias=config.gdn2_erase_bias,
            write_bias=config.gdn2_write_bias,
            write_gate_groups=config.gdn2_write_gate_groups,
            factored_projections=config.gdn2_factored_projections,
            factored_rank=config.gdn2_factored_rank,
            factored_residual=config.gdn2_factored_residual,
            beta_max=config.gdn2_beta_max,
            min_decay=config.gdn2_min_decay,
            onorm_eps=config.gdn2_onorm_eps,
            onorm_rms_floor=config.gdn2_onorm_rms_floor,
        )

    @staticmethod
    def _make_m2rnn(config: MeshModelConfig) -> nn.Module:
        from mesh.model.m2rnn import M2RNNLayer

        return M2RNNLayer(
            d_model=config.d_model,
            key_head_dim=config.m2rnn_key_head_dim,
            value_head_dim=config.m2rnn_value_head_dim,
            num_heads=config.m2rnn_num_heads,
            kernel_size=config.m2rnn_kernel_size,
            gradient_clipping=config.m2rnn_gradient_clipping,
        )

    @staticmethod
    def _make_moe(
        config: MeshModelConfig,
        owned_experts: Optional[set[int]] = None,
        moe_idx: int = 0,
        lazy_expert_init: bool = False,
        hash_spec: Optional[HashRouterSpec] = None,
    ) -> nn.Module:
        from mesh.model.moe import MoELayer

        return MoELayer(
            router_hash_spec=hash_spec,
            d_model=config.d_model,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            n_shared_experts=config.n_shared_experts,
            shared_expert_intermediate_size=config.shared_expert_intermediate_size,
            routed_scaling_factor=config.routed_scaling_factor,
            latent_dim=config.moe_latent_dim,
            shared_latent_dim=config.shared_latent_dim,
            shared_expert_use_routed_latent=config.shared_expert_use_routed_latent,
            shared_expert_output_scale=config.shared_expert_output_scale,
            shared_expert_zero_init_output=config.shared_expert_zero_init_output,
            expert_family_core_intermediate_size=(
                config.expert_family_core_intermediate_size
            ),
            expert_family_core_lanes=config.expert_family_core_lanes,
            expert_family_core_gamma=config.expert_family_core_gamma,
            router_type=config.moe_router_type,
            router_routing_dim=config.moe_router_dim,
            router_prototypes_per_expert=config.moe_router_prototypes_per_expert,
            router_prototype_temperature=config.moe_router_prototype_temperature,
            router_input_source=config.moe_router_input_source,
            router_normalize_input=config.moe_router_normalize_input,
            router_selection_mode=config.moe_router_selection_mode,
            router_semantic_lanes=config.moe_router_semantic_lanes,
            router_semantic_aligned_rows=config.moe_router_semantic_aligned_rows,
            router_semantic_free_rows=config.moe_router_semantic_free_rows,
            router_load_balancing=config.moe_router_load_balancing,
            router_quantile_ema=config.moe_router_quantile_ema,
            router_fp32=bool(getattr(config, "moe_router_fp32", False)),
            router_z_loss_coef=float(getattr(config, "moe_router_z_loss_coef", 0.0)),
            router_min_owned_selections=config.moe_router_min_owned_selections,
            latent_shared_mixer=config.latent_shared_mixer,
            latent_shared_mixer_gate_init=config.latent_shared_mixer_gate_init,
            latent_shared_gdn2_head_dim=config.latent_shared_gdn2_head_dim,
            latent_shared_gdn2_chunk_size=config.latent_shared_gdn2_chunk_size,
            gdn2_beta_max=config.gdn2_beta_max,
            gdn2_min_decay=config.gdn2_min_decay,
            gdn2_onorm_eps=config.gdn2_onorm_eps,
            gdn2_onorm_rms_floor=config.gdn2_onorm_rms_floor,
            expert_int8=config.expert_int8,
            expert_clip_val=config.expert_clip_val,
            expert_ternary=config.expert_ternary,
            expert_activation=config.expert_activation,
            owned_experts=owned_experts,
            moe_idx=moe_idx,
            lazy_expert_init=lazy_expert_init,
        )

    @staticmethod
    def _make_dense_ffn(config: MeshModelConfig) -> nn.Module:
        from mesh.model.dense_ffn import DenseFFNLayer

        return DenseFFNLayer(
            d_model=config.d_model,
            intermediate_size=config.dense_intermediate_size or (4 * config.d_model),
            activation=config.dense_activation,
        )

    @staticmethod
    def _make_attention(
        config: MeshModelConfig,
        *,
        sliding_window: bool = False,
        global_index: int = 0,
    ) -> nn.Module:
        from mesh.model.attention import (
            AttentionLayer,
            DSAAttentionLayer,
            DeepSeekHCAAttentionLayer,
            MLAAttentionLayer,
            MSAAttentionLayer,
        )

        global_attention_type = config.global_attention_type
        if not sliding_window and config.global_attention_schedule:
            schedule = [
                item.strip().lower()
                for item in config.global_attention_schedule.split(",")
                if item.strip()
            ]
            if schedule:
                global_attention_type = schedule[global_index % len(schedule)]

        if not sliding_window and global_attention_type in {"dsa", "dsa_full", "dsa_shared"}:
            index_mode = "shared" if global_attention_type == "dsa_shared" else "full"
            return DSAAttentionLayer(
                d_model=config.d_model,
                n_q_heads=config.n_q_heads,
                n_kv_heads=config.n_kv_heads,
                head_dim=config.head_dim,
                kv_latent_dim=config.mla_kv_latent_dim
                or max(1, config.n_kv_heads * config.head_dim // 2),
                index_n_heads=config.dsa_index_n_heads,
                index_head_dim=config.dsa_index_head_dim,
                index_topk=config.dsa_index_topk,
                index_chunk_size=config.dsa_index_chunk_size,
                attention_chunk_size=config.dsa_attention_chunk_size,
                index_mode=index_mode,
                max_seq_len=config.max_seq_len,
                rope_theta=config.rope_theta,
                use_rope=config.global_attention_rope,
            )

        if not sliding_window and global_attention_type in {"hca", "csa"}:
            is_csa = global_attention_type == "csa"
            return DeepSeekHCAAttentionLayer(
                d_model=config.d_model,
                n_q_heads=config.n_q_heads,
                head_dim=config.head_dim,
                compress_ratio=(config.csa_compress_ratio if is_csa else config.hca_compress_ratio),
                local_window_size=(
                    config.hca_local_window_size or config.sliding_window_size or 128
                ),
                q_lora_rank=config.hca_q_lora_rank,
                o_lora_rank=config.hca_o_lora_rank,
                o_groups=config.hca_o_groups,
                rope_head_dim=(
                    config.hca_rope_head_dim
                    if config.hca_rope_head_dim is not None
                    else min(config.head_dim, 64)
                ),
                max_seq_len=config.max_seq_len,
                rope_theta=config.rope_theta,
                use_rope=config.global_attention_rope,
                use_tilelang=config.hca_use_tilelang,
                compression_type="csa" if is_csa else "hca",
                index_n_heads=config.csa_index_n_heads,
                index_head_dim=config.csa_index_head_dim,
                index_topk=config.csa_index_topk,
                index_chunk_size=config.csa_index_chunk_size,
            )

        if not sliding_window and global_attention_type == "msa":
            return MSAAttentionLayer(
                d_model=config.d_model,
                n_q_heads=config.n_q_heads,
                n_kv_heads=config.n_kv_heads,
                head_dim=config.msa_head_dim,
                sparse_topk=config.msa_sparse_topk,
                block_size=config.msa_block_size,
                kv_latent_dim=(config.msa_kv_latent_dim or None),
                max_seq_len=config.max_seq_len,
                rope_theta=config.rope_theta,
                use_rope=config.global_attention_rope,
                index_rank=config.msa_index_rank,
                index_loss_weight=config.msa_index_loss_weight,
                index_loss_tokens=config.msa_index_loss_tokens,
                index_loss_every=config.msa_index_loss_every,
                index_warmup_steps=config.msa_index_warmup_steps,
                index_query_chunk=config.msa_index_query_chunk,
                force_local_blocks=config.msa_force_local_blocks,
            )

        if (not sliding_window and global_attention_type == "mla") or (
            sliding_window and config.sliding_attention_type == "mla"
        ):
            return MLAAttentionLayer(
                d_model=config.d_model,
                n_q_heads=config.n_q_heads,
                n_kv_heads=config.n_kv_heads,
                head_dim=config.head_dim,
                kv_latent_dim=config.mla_kv_latent_dim
                or max(1, config.n_kv_heads * config.head_dim // 2),
                max_seq_len=config.max_seq_len,
                rope_theta=config.rope_theta,
                sliding_window_size=config.sliding_window_size if sliding_window else None,
                use_rope=(
                    config.sliding_attention_rope
                    if sliding_window
                    else config.global_attention_rope
                ),
            )

        return AttentionLayer(
            d_model=config.d_model,
            n_q_heads=config.n_q_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            sliding_window_size=config.sliding_window_size if sliding_window else None,
            use_rope=(
                config.sliding_attention_rope if sliding_window else config.global_attention_rope
            ),
        )

    @staticmethod
    def _is_attention(layer) -> bool:
        """Check if layer is AttentionLayer, even through FSDP wrapping."""
        from mesh.model.attention import (
            AttentionLayer,
            DSAAttentionLayer,
            DeepSeekHCAAttentionLayer,
            MLAAttentionLayer,
            MSAAttentionLayer,
        )

        attn_types = (
            AttentionLayer,
            DSAAttentionLayer,
            DeepSeekHCAAttentionLayer,
            MLAAttentionLayer,
            MSAAttentionLayer,
        )
        if isinstance(layer, attn_types):
            return True
        # FSDP wraps modules — check the inner module
        inner = getattr(layer, "_fsdp_wrapped_module", None)
        if inner is not None:
            return isinstance(inner, attn_types)
        return False

    @staticmethod
    def _is_ssm(layer) -> bool:
        """Check if layer is a recurrent mixer, even through FSDP wrapping."""
        from mesh.model.gdn2 import GatedDeltaNet2Layer
        from mesh.model.m2rnn import M2RNNLayer
        from mesh.model.mamba3 import Mamba3Layer
        from mesh.model.mamba2 import Mamba2Layer

        from mesh.model.eda import EDALayer
        ssm_types = (Mamba3Layer, Mamba2Layer, GatedDeltaNet2Layer, M2RNNLayer, EDALayer)
        if isinstance(layer, ssm_types):
            return True
        inner = getattr(layer, "_fsdp_wrapped_module", None)
        if inner is not None:
            return isinstance(inner, ssm_types)
        return False

    def _apply_atlas_memory(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        addon_idx = self._atlas_memory_map.get(layer_idx)
        if addon_idx is None:
            return x
        return self.atlas_memory_addons[addon_idx](x)

    def _forward_layer_once(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        record_load: bool = False,
    ) -> torch.Tensor:
        # MESH_ACT_CHECKPOINT=1: recompute each layer's activations in the
        # backward pass instead of storing them (non-reentrant, so it composes
        # with DDP).  Trades ~1/3 extra forward compute for the activation
        # memory that otherwise caps tokens/step — the dominant MFU lever at
        # production widths.  Skipped when grads are off (eval) since there is
        # nothing to save.
        if self._act_checkpoint and torch.is_grad_enabled() and self.training:
            import torch.utils.checkpoint as _ckpt

            from mesh.model.recompute_guard import recomputing

            # use_reentrant=False runs this body once now and once more during
            # backward, with grad enabled both times.  Count the calls so the
            # replay can be marked; forward-path accumulators consult
            # recompute_guard.is_recompute() and skip themselves on the replay.
            _ckpt_calls = [0]

            def _ckpt_body(t):
                _ckpt_calls[0] += 1
                if _ckpt_calls[0] > 1:
                    with recomputing():
                        return self._forward_layer_once_inner(
                            layer,
                            t,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            attn_mask=attn_mask,
                            record_load=record_load,
                        )
                return self._forward_layer_once_inner(
                    layer,
                    t,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attn_mask=attn_mask,
                    record_load=record_load,
                )

            return _ckpt.checkpoint(_ckpt_body, x, use_reentrant=False)
        return self._forward_layer_once_inner(
            layer,
            x,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attn_mask=attn_mask,
            record_load=record_load,
        )

    def _forward_layer_once_inner(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        record_load: bool = False,
    ) -> torch.Tensor:
        if self._layer_profile:
            from torch.profiler import record_function

            with record_function(f"mesh_layer::{type(layer).__name__}"):
                return self._forward_layer_once_inner_impl(
                    layer,
                    x,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attn_mask=attn_mask,
                    record_load=record_load,
                )
        return self._forward_layer_once_inner_impl(
            layer,
            x,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attn_mask=attn_mask,
            record_load=record_load,
        )

    def _forward_layer_once_inner_impl(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        record_load: bool = False,
    ) -> torch.Tensor:
        from mesh.model.moe import MoELayer
        from mesh.model.attention import DSAAttentionLayer

        if isinstance(layer, MoELayer):
            return layer(x, record_load=record_load)
        if isinstance(layer, DSAAttentionLayer):
            layer.set_index_context(getattr(self, "_dsa_context", None))
        if self._is_attention(layer) and (cu_seqlens is not None or attn_mask is not None):
            return layer(x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask)
        if self._is_ssm(layer) and cu_seqlens is not None:
            return layer(x, cu_seqlens=cu_seqlens)
        return layer(x)

    def _forward_layer_with_loops(
        self,
        layer_idx: int,
        layer: nn.Module,
        x: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        record_load: bool = False,
    ) -> torch.Tensor:
        out = x
        depth = max(1, int(self._adaptive_loop_layers.get(layer_idx, 1)))
        for _ in range(depth):
            out = self._forward_layer_once(
                layer,
                out,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=attn_mask,
                record_load=record_load,
            )
        return out

    def _forward_plain_stack(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        record_load: bool = False,
    ) -> torch.Tensor:
        from mesh.model.moe import MoELayer

        i = 0
        while i < len(self.layers):
            block = self._adaptive_loop_block_starts.get(i)
            if block is not None:
                positions, depth = block
                for _ in range(max(1, int(depth))):
                    for j in positions:
                        layer = self.layers[j]
                        x = self._forward_layer_once(
                            layer,
                            x,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            attn_mask=attn_mask,
                            record_load=record_load and isinstance(layer, MoELayer),
                        )
                        x = self._apply_atlas_memory(j, x)
                i = positions[-1] + 1
                continue

            if i in self._adaptive_loop_block_covered:
                i += 1
                continue

            layer = self.layers[i]
            x = self._forward_layer_with_loops(
                i,
                layer,
                x,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=attn_mask,
                record_load=record_load and isinstance(layer, MoELayer),
            )
            x = self._apply_atlas_memory(i, x)
            i += 1
        return x

    def _forward_block_attn_res(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        *,
        record_load: bool = False,
    ) -> torch.Tensor:
        """Paper-style Block AttnRes over layer-output block sums.

        CUDA and CPU both use the paper two-phase structure: completed-block
        stats are computed once per layer block, then merged with the running
        partial block per layer.  CUDA fuses the partial merge kernel.
        """
        if self._block_attn_res_mode != "paper":
            return self._forward_plain_stack(
                x,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=attn_mask,
                record_load=record_load,
            )

        from mesh.model.moe import MoELayer

        blocks: list[torch.Tensor] = [x]  # b0 = token embedding.
        block_size = max(1, int(self._block_attn_res_block_size))
        _debug_fwd = not hasattr(self, "_fwd_traced")

        for block_start in range(0, len(self.layers), block_size):
            block_end = min(len(self.layers), block_start + block_size)
            modules = self.block_attn_res[block_start:block_end]
            def _bar_block(*block_inputs, _modules=modules,
                           _start=block_start, _end=block_end):
                # Bind each block's modules/indices now: backward replays this
                # closure after the enclosing loop has advanced.
                blocks = list(block_inputs)
                modules = _modules
                block_start, block_end = _start, _end
                inter_weighted, inter_max, inter_denom = modules[0].batched_inter_stats(modules, blocks)
                partial: torch.Tensor | None = None

                for local_idx, i in enumerate(range(block_start, block_end)):
                    layer = self.layers[i]
                    module = modules[local_idx]
                    if _debug_fwd and i % 8 == 0:
                        import logging as _log

                        _log.getLogger(__name__).info(
                            f"[fwd-trace] layer {i}/{len(self.layers)} shape={blocks[-1].shape}"
                        )

                    if partial is None:
                        h = module.stats_to_output(inter_weighted[local_idx], inter_denom[local_idx])
                    else:
                        h = module.merge_inter_stats_with_partial(
                            inter_weighted[local_idx],
                            inter_max[local_idx],
                            inter_denom[local_idx],
                            partial,
                        )
                    if os.environ.get("MESH_BLOCK_CKPT", "0") == "1" and torch.is_grad_enabled():
                        # Per-layer activation checkpointing: only inter-layer
                        # hidden states stay resident; the layer recomputes in
                        # backward (~+1 fwd of that layer). Memory-tier bench knob.
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        y = _ckpt(
                            lambda _h, _i=i, _layer=layer: self._forward_layer_with_loops(
                                _i,
                                _layer,
                                _h,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_seqlen,
                                attn_mask=attn_mask,
                                record_load=False,
                            ),
                            h,
                            use_reentrant=False,
                        )
                    else:
                        y = self._forward_layer_with_loops(
                            i,
                            layer,
                            h,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            attn_mask=attn_mask,
                            record_load=record_load and isinstance(layer, MoELayer),
                        )
                    y = self._apply_atlas_memory(i, y)
                    delta = y - h
                    partial = delta if partial is None else partial + delta
                return partial

            if (_longctx.bar_block_checkpoint_enabled()
                    and torch.is_grad_enabled() and self.training):
                from torch.utils.checkpoint import checkpoint
                from mesh.model.recompute_guard import recomputing

                def _guarded_block(*inputs, _body=_bar_block, _calls=[0]):
                    _calls[0] += 1
                    if _calls[0] > 1:
                        with recomputing():
                            return _body(*inputs)
                    return _body(*inputs)

                # Include BAR mixing in the checkpoint, not just its layer.
                # Completed block sums remain inputs; per-layer weighted
                # statistics and partial sums are reconstructed on backward.
                partial = checkpoint(_guarded_block, *blocks, use_reentrant=False)
            else:
                partial = _bar_block(*blocks)

            if partial is not None:
                blocks.append(partial)
        if self.block_attn_res_head is None:
            return blocks[-1]
        out = self.block_attn_res_head(blocks)

        if _debug_fwd:
            import logging as _log

            _log.getLogger(__name__).info(
                f"[fwd-trace] all {len(self.layers)} layers done, shape={out.shape}"
            )
            self._fwd_traced = True
        return out

    def _forward_block_attn_res_load_tracking(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with Block AttnRes + router load tracking."""
        return self._forward_block_attn_res(x, record_load=True)

    def _forward_block_attn_res_legacy(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Legacy attention-boundary BAR path kept for mHC macro-boundary use."""
        blocks = [x]
        partial = x
        bar_idx = 0

        for i, layer in enumerate(self.layers):
            if i in self._block_boundary_set:
                h = self.block_attn_res[bar_idx](blocks, partial)
                blocks.append(partial)
                partial = (
                    self._forward_layer_with_loops(
                        i,
                        layer,
                        h,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        attn_mask=attn_mask,
                    )
                    - h
                )
                bar_idx += 1
            else:
                partial = self._forward_layer_with_loops(
                    i,
                    layer,
                    partial,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attn_mask=attn_mask,
                )
            partial = self._apply_atlas_memory(i, partial)
        return partial

    def _forward_mhc(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        *,
        record_load: bool = False,
    ) -> torch.Tensor:
        streams = x.unsqueeze(0).expand(self.config.mhc_n_streams, *x.shape).contiguous()
        blocks = [x]
        bar_idx = 0
        for i, (mhc, layer) in enumerate(zip(self.mhc, self.layers)):
            if i in self._block_boundary_set:
                # Stacked mHC + BlockAttnRes: keep mHC as the per-layer
                # residual transport, and inject a gated macro-block delta at
                # sparse attention boundaries.  The gate is zero-initialized,
                # so the initial network is exactly the mHC-only network.
                current = streams.mean(dim=0)
                block_delta = self.block_attn_res[bar_idx](blocks, current) - current
                gate = self.block_attn_res_gates[bar_idx].to(
                    device=streams.device, dtype=streams.dtype
                )
                streams = streams + gate.view(1, 1, 1, 1) * block_delta.unsqueeze(0)
                blocks.append(current)
                bar_idx += 1

            h = mhc.pre(streams)
            y = self._forward_layer_with_loops(
                i,
                layer,
                h,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                attn_mask=attn_mask,
                record_load=record_load,
            )
            streams = mhc.post(streams, y - h)
            addon_idx = self._atlas_memory_map.get(i)
            if addon_idx is not None:
                current = streams.mean(dim=0)
                atlas_out = self.atlas_memory_addons[addon_idx](current)
                streams = streams + (atlas_out - current).unsqueeze(0)
        if self.mhc_head is None:
            return streams.mean(dim=0)
        return self.mhc_head(streams)

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embedding times the tied-head input scale (1.0 untied)."""
        x = self.embed(input_ids)
        scale = getattr(self, "_input_scale", 1.0)
        return x if scale == 1.0 else x * scale

    def output_scale(self) -> Optional[torch.Tensor]:
        """exp(final_norm.logit_scale_log) as an fp32 0-d tensor, None when the
        model has no learnable output scalar."""
        p = getattr(self.final_norm, "logit_scale_log", None)
        if p is None:
            return None
        log_max = getattr(self, "_logit_scale_log_max", None)
        if log_max is None:
            return torch.exp(p.float()).reshape(())
        # MESH_LOGIT_SCALE_MAX: the bound holds in every forward, whatever wrote the
        # parameter (an install / resume above the bound reads as the bound; the
        # gradient above it is 0 until the trainer's post-step clamp brings it back).
        return torch.exp(p.float().clamp(max=log_max)).reshape(())

    def output_scale_raw(self) -> Optional[torch.Tensor]:
        """exp(final_norm.logit_scale_log) WITHOUT the MESH_LOGIT_SCALE_MAX bound
        (telemetry: shows an install / resume that landed above the bound)."""
        p = getattr(self.final_norm, "logit_scale_log", None)
        return None if p is None else torch.exp(p.float()).reshape(())

    def head_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """final_norm(x) scaled by the output scalar: the tensor every LM-head
        consumer (lm_head, the chunked CE, the MTP heads) must read."""
        h = self.final_norm(x)
        s = self.output_scale()
        return h if s is None else h * s.to(h.dtype)

    def router_z_loss(self) -> Optional[torch.Tensor]:
        """The router z-loss the objective actually carries: coef x the mean
        over MoE routers of the last forward's raw statistic
        (mean_tokens logsumexp(logits)^2), detached; None without routers or
        with the coefficient off. ``router_z_raw()`` is the unscaled mean."""
        terms = []
        for m in self.modules():
            raw = getattr(m, "last_router_z_loss", None)
            coef = float(getattr(m, "z_loss_coef", 0.0) or 0.0)
            if isinstance(raw, torch.Tensor) and coef > 0.0:
                terms.append(coef * raw.float())
        if not terms:
            return None
        return torch.stack(terms).mean()

    def router_z_raw(self) -> Optional[torch.Tensor]:
        """Mean over MoE routers of the raw z statistic (no coefficient)."""
        values = [getattr(m, "last_router_z_loss", None) for m in self.modules()]
        values = [v for v in values if isinstance(v, torch.Tensor)]
        if not values:
            return None
        return torch.stack([v.float() for v in values]).mean()

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full forward pass: embed -> layers -> norm -> lm_head.

        Args:
            input_ids: (batch, seq_len) integer token IDs.
            cu_seqlens: Cumulative sequence lengths for packed batches.
            max_seqlen: Maximum document length in packed batch.
            attn_mask: Explicit attention mask (B, 1, S, S) for SDPA fallback.

        Returns:
            (batch, seq_len, vocab_size) logits.
        """
        if self.config.recurrent_backend == "gdn2":
            guard_eager_pinned_gdn2_limits()
        if not hasattr(self, "_fwd_entry_logged"):
            import logging as _log

            _log.getLogger(__name__).info(
                f"[fwd-entry] MeshModel.forward entered: ids={input_ids.shape} dev={input_ids.device}"
            )
            self._fwd_entry_logged = True
        self._dsa_context = {}
        with self._hash_token_scope(input_ids):
            x = self._embed_tokens(input_ids)
            if len(self.mhc) > 0:
                x = self._forward_mhc(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
            elif len(self.block_attn_res) > 0:
                x = self._forward_block_attn_res(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
            else:
                x = self._forward_plain_stack(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
        return self.lm_head(self.head_hidden(x))

    def _hash_token_scope(self, input_ids: torch.Tensor):
        """Per-forward token-id context for hash-routed MoE layers (a no-op
        context for every other selection mode)."""
        if self._hash_router_spec is None:
            return contextlib.nullcontext()
        return token_context(input_ids)

    def hash_router_manifest(self) -> Optional[dict]:
        """The checksum + per-layer build stats a joiner compares against
        (``None`` unless the model is hash-routed).  Written as the
        ``hash_router.json`` sidecar next to the run meta."""
        spec = self._hash_router_spec
        if spec is None:
            return None
        from mesh.model.moe import MoELayer

        layers = []
        for idx, layer in enumerate(self.layers):
            if not isinstance(layer, MoELayer):
                continue
            router = layer.router
            stats = getattr(router, "hash_build_stats", None) or {}
            layers.append(
                {
                    "layer": idx,
                    "moe_idx": int(layer.moe_idx),
                    "table_shape": list(router.hash_table.shape),
                    "table_dtype": str(router.hash_table.dtype),
                    **stats_summary(stats),
                }
            )
        manifest = spec.manifest()
        manifest["layers"] = layers
        if layers:
            manifest["expected_load_cv_max"] = max(
                float(entry["expected_load_cv"]) for entry in layers
            )
            manifest["saturation_ratio_max"] = max(
                float(entry["saturation_ratio"]) for entry in layers
            )
        return manifest

    def set_training_step(self, step: int) -> None:
        """Expose logical training step to layers with scheduled aux behavior."""
        for module in self.modules():
            setter = getattr(module, "set_training_step", None)
            if setter is not None and module is not self:
                setter(int(step))

    def auxiliary_loss(self) -> Optional[torch.Tensor]:
        """Return the sum of per-layer auxiliary losses from the last forward,
        plus the router z-loss averaged over the MoE routers (WP3: a layer-
        averaged penalty, coef x mean_layers(z), kept apart from the summed
        per-layer terms so it is not multiplied by the router count)."""
        losses: list[torch.Tensor] = []
        z_terms: list[torch.Tensor] = []
        for module in self.modules():
            loss = getattr(module, "last_aux_loss", None)
            if isinstance(loss, torch.Tensor):
                losses.append(loss)
            z = getattr(module, "last_router_z_penalty", None)
            if isinstance(z, torch.Tensor):
                z_terms.append(z)
        total: Optional[torch.Tensor] = None
        if losses:
            total = losses[0]
            for loss in losses[1:]:
                total = total + loss
        if z_terms:
            z_mean = torch.stack(z_terms).mean()
            total = z_mean if total is None else total + z_mean
        return total

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through final norm (and the output scalar), before the LM head."""
        if self.config.recurrent_backend == "gdn2":
            guard_eager_pinned_gdn2_limits()
        self._dsa_context = {}
        with self._hash_token_scope(input_ids):
            x = self._embed_tokens(input_ids)
            if len(self.mhc) > 0:
                x = self._forward_mhc(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
            elif len(self.block_attn_res) > 0:
                x = self._forward_block_attn_res(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
            else:
                x = self._forward_plain_stack(
                    x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, attn_mask=attn_mask
                )
        return self.head_hidden(x)

    def forward_with_load_tracking(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass that records router load stats (eval-mode safe).

        Args:
            input_ids: (batch, seq_len) integer token IDs.

        Returns:
            (batch, seq_len, vocab_size) logits.
        """
        if self.config.recurrent_backend == "gdn2":
            guard_eager_pinned_gdn2_limits()
        self._dsa_context = {}
        with self._hash_token_scope(input_ids):
            x = self._embed_tokens(input_ids)
            if len(self.mhc) > 0:
                x = self._forward_mhc(x, record_load=True)
            elif len(self.block_attn_res) > 0:
                x = self._forward_block_attn_res_load_tracking(x)
            else:
                x = self._forward_plain_stack(x, record_load=True)
        return self.lm_head(self.head_hidden(x))

    def forward_with_mtp(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning main logits + MTP logits.

        Args:
            input_ids: (batch, seq_len) integer token IDs.

        Returns:
            main_logits: (batch, seq_len, vocab_size)
            mtp_logits_list: list of (batch, seq_len, vocab_size), one per MTP head.
        """
        if self.config.recurrent_backend == "gdn2":
            guard_eager_pinned_gdn2_limits()
        self._dsa_context = {}
        with self._hash_token_scope(input_ids):
            x = self._embed_tokens(input_ids)
            if len(self.mhc) > 0:
                x = self._forward_mhc(x)
            elif len(self.block_attn_res) > 0:
                x = self._forward_block_attn_res(x)
            else:
                x = self._forward_plain_stack(x)
        hidden = self.head_hidden(x)  # output scalar folded in (MTP heads renormalize)
        main_logits = self.lm_head(hidden)

        mtp_logits_list = []
        prev_h = hidden
        for depth in range(self._mtp_n_depths):
            # With shared weights, mtp_heads has 1 entry reused N times.
            head = self.mtp_heads[min(depth, len(self.mtp_heads) - 1)]
            mtp_logits, prev_h = head(hidden, prev_h)
            mtp_logits_list.append(mtp_logits)

        return main_logits, mtp_logits_list

    def adjust_router_biases(
        self,
        lr: float = 0.01,
        load_counts: list[torch.Tensor] | None = None,
    ) -> None:
        """Adjust router prices from one canonical load-count vector per layer."""
        from mesh.model.moe import MoELayer

        moe_index = 0
        for layer in self.layers:
            if isinstance(layer, MoELayer):
                counts = (
                    layer.router.expert_load_counts
                    if load_counts is None
                    else load_counts[moe_index]
                )
                layer.router.adjust_bias(counts, lr=lr)
                moe_index += 1

    def commit_int8_experts(self) -> None:
        """Commit all int8 experts to int8 lattice (half-bin threshold).

        Walks MoE layers and calls commit_to_int8() on any Int8ExpertMLP.
        No-op if no int8 experts exist.
        """
        from mesh.model.int8_expert import Int8ExpertMLP
        from mesh.model.moe import MoELayer

        for layer in self.layers:
            if isinstance(layer, MoELayer):
                for expert in list(layer.experts) + list(layer.shared_experts):
                    if isinstance(expert, Int8ExpertMLP):
                        expert.commit_to_int8()

    def forward_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        cached_activations: torch.Tensor,
    ) -> torch.Tensor:
        """Run a single expert on cached activations.

        Args:
            layer_idx: Index into self.layers (must be an MoE layer).
            expert_idx: Index of the routed expert.
            cached_activations: (n_tokens, d_model)

        Returns:
            (n_tokens, d_model)
        """
        from mesh.model.moe import MoELayer

        layer = self.layers[layer_idx]
        if not isinstance(layer, MoELayer):
            raise TypeError(f"Layer {layer_idx} is {type(layer).__name__}, not MoELayer")
        return layer.forward_expert(expert_idx, cached_activations)

    def extract_expert(self, layer_idx: int, expert_idx: int) -> dict[str, torch.Tensor]:
        """Extract expert weights from an MoE layer."""
        from mesh.model.moe import MoELayer

        layer = self.layers[layer_idx]
        if not isinstance(layer, MoELayer):
            raise TypeError(f"Layer {layer_idx} is {type(layer).__name__}, not MoELayer")
        return layer.extract_expert(expert_idx)

    def inject_expert(
        self, layer_idx: int, expert_idx: int, state_dict: dict[str, torch.Tensor]
    ) -> None:
        """Replace expert weights in an MoE layer."""
        from mesh.model.moe import MoELayer

        layer = self.layers[layer_idx]
        if not isinstance(layer, MoELayer):
            raise TypeError(f"Layer {layer_idx} is {type(layer).__name__}, not MoELayer")
        layer.inject_expert(expert_idx, state_dict)

    def get_moe_layer_indices(self) -> list[int]:
        """Return indices of MoE layers in the layer stack."""
        from mesh.model.moe import MoELayer

        return [i for i, layer in enumerate(self.layers) if isinstance(layer, MoELayer)]

    def install_prefetch_hooks(self, device: torch.device):
        """Install async prefetch + backward invalidation hooks on MoE layers.

        Prefetch: before each MoE layer's forward, synchronize the prefetch
        stream (ensuring this layer's cache is ready) and kick off async unpack
        of the NEXT MoE layer on the prefetch stream.

        Invalidation: after each MoE layer's backward, free its weight cache
        to reclaim ~402 MB per layer. Only 2 MoE layers are cached at any time.

        Call once after model construction, before training starts.
        """

        if self._prefetch_hooks_installed:
            return
        if not self._moe_positions:
            return

        self._prefetch_stream = torch.cuda.Stream(device=device)
        moe_positions = self._moe_positions
        model = self  # capture for closures

        for seq_idx, layer_pos in enumerate(moe_positions):
            moe_layer = self.layers[layer_pos]
            next_seq_idx = seq_idx + 1

            # Forward pre-hook: sync prefetch stream (this layer's cache is ready),
            # then kick off next MoE layer's unpack on the prefetch stream.
            def _make_pre_hook(_next_idx=next_seq_idx):
                def _pre_hook(module, args):
                    # Ensure THIS layer's prefetched cache is ready
                    torch.cuda.current_stream().wait_stream(model._prefetch_stream)

                    # Kick off NEXT MoE layer's unpack on the prefetch stream
                    if _next_idx < len(moe_positions):
                        next_layer = model.layers[moe_positions[_next_idx]]
                        with torch.cuda.stream(model._prefetch_stream):
                            next_layer._ensure_owned_weight_cache(
                                module._owned_W_up_stacked.device
                                if module._owned_W_up_stacked is not None
                                else args[0].device
                            )

                return _pre_hook

            moe_layer.register_forward_pre_hook(_make_pre_hook())

            # Backward hook: free this layer's weight cache after backward completes.
            # Only clear the large stacked tensors, preserve _global_to_local
            # (tiny mapping tensor, stable across steps, avoids rebuild).
            def _make_bwd_hook():
                def _bwd_hook(module, grad_input, grad_output):
                    module._owned_W_up_stacked = None
                    module._owned_W_down_stacked = None

                return _bwd_hook

            moe_layer.register_full_backward_hook(_make_bwd_hook())

        # Prefetch the FIRST MoE layer before the forward pass starts.
        # This is done via a forward_pre_hook on the embedding layer.
        first_moe_pos = moe_positions[0]
        first_moe_layer = self.layers[first_moe_pos]

        def _prefetch_first(module, args):
            device = args[0].device
            with torch.cuda.stream(model._prefetch_stream):
                first_moe_layer._ensure_owned_weight_cache(device)

        self.embed.register_forward_pre_hook(_prefetch_first)

        self._prefetch_hooks_installed = True

    def get_es_param_specs(
        self,
        rank: int = 1,
        expert_only: bool = False,
        backbone_only: bool = False,
    ) -> list[ESParamSpec]:
        """Generate ESParamSpec for weight matrices (EGGROLL integration).

        Args:
            rank: Perturbation rank for all specs.
            expert_only: If True, only include routed expert MLP weights.
            backbone_only: If True, exclude routed expert MLP weights (keep
                backbone, router, shared experts, embed, lm_head).

        Returns:
            List of ESParamSpec for matching 2D parameters.
        """
        specs = []
        for name, param in self.named_parameters():
            if param.dim() == 2:
                # Only include parameters in nn.Linear modules (EGGROLL hooks
                # require nn.Linear for factorized forward correction).
                parts = name.rsplit(".", 1)
                if len(parts) != 2:
                    continue
                module_path, attr = parts
                try:
                    module = self
                    for part in module_path.split("."):
                        module = getattr(module, part)
                except AttributeError:
                    continue
                if not isinstance(module, nn.Linear):
                    continue
                is_routed_expert = ".experts." in name and ".shared_experts." not in name
                # Expert-only: match routed experts only
                if expert_only and not is_routed_expert:
                    continue
                # Backbone-only: exclude routed experts
                if backbone_only and is_routed_expert:
                    continue
                specs.append(ESParamSpec(name=name, shape=tuple(param.shape), rank=rank))
        return specs


def load_checkpoint_compat(
    model: MeshModel,
    path: str,
    map_location: str | torch.device = "cpu",
) -> tuple[list[str], list[str]]:
    """Load a checkpoint with backward compatibility.

    Uses strict=False to handle architecture changes (new optional modules).
    Logs warnings for missing/unexpected keys.

    Args:
        model: The model to load into.
        path: Path to the checkpoint file.
        map_location: Device mapping for torch.load.

    Returns:
        (missing_keys, unexpected_keys)
    """
    import warnings

    state_dict = torch.load(path, weights_only=True, map_location=map_location)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        warnings.warn(
            f"Missing keys in checkpoint (new optional modules will use defaults): {missing}",
            stacklevel=2,
        )
    if unexpected:
        warnings.warn(
            f"Unexpected keys in checkpoint (removed modules): {unexpected}",
            stacklevel=2,
        )
    return missing, unexpected
