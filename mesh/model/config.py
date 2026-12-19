"""Model configuration for the hybrid Nemotron-3 architecture."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

from mesh.model.gdn2_limits import validate_gdn2_limits
from mesh.model.gdn2_onorm import validate_onorm


def model_config_payload(cfg: MeshModelConfig) -> dict:
    """Serialize without adding new defaults to historical GDN2 config bytes.

    Keep all backend fields for EDA, including its default-valued settings.
    Nondefault values are never discarded, even on a GDN2 config.
    Seal comparisons use the full dataclass payload independently of this.
    """
    payload = asdict(cfg)
    if not cfg.pinned_swa_windows:
        payload.pop("pinned_swa_windows", None)
    if cfg.recurrent_backend == "gdn2":
        for field in fields(cfg):
            if field.name == "recurrent_backend" or field.name.startswith("eda_"):
                if payload[field.name] == field.default:
                    del payload[field.name]
    return payload


@dataclass(frozen=True)
class MeshModelConfig:
    """Configuration for the hybrid Mamba-2 / Attention / MoE model.

    The hybrid_override_pattern string defines the layer sequence:
      M = Mamba-2/3, R = Gated DeltaNet-2, N = M2RNN, G = minGRU,
      E = MoE, D = dense FFN, W = sliding-window attention, * = full/global attention

    Factory methods provide validated presets for TINY and SMALL sizes.
    """

    # General.
    d_model: int = 256
    vocab_size: int = 50304
    hybrid_override_pattern: str = "MEME*EMEM"

    # Mamba-2 config.
    d_state: int = 64
    expand: int = 2
    headdim: int = 64

    # Attention config.
    n_q_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 32
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    sliding_window_size: Optional[int] = None  # Used by W layers in hybrid_override_pattern
    pinned_swa_windows: tuple[tuple[int, int], ...] = ()  # (model layer index, fixed window)
    sliding_attention_type: str = "gqa"  # "gqa" or "mla" for W layers
    global_attention_type: str = "gqa"  # "gqa", "mla", "dsa", "hca", "csa", or "msa" for * layers
    global_attention_schedule: str = ""  # optional comma list for successive * layers
    sliding_attention_rope: bool = True
    global_attention_rope: bool = True
    mla_kv_latent_dim: Optional[int] = None
    hca_compress_ratio: int = 128
    hca_local_window_size: Optional[int] = None  # defaults to sliding_window_size or 128
    hca_q_lora_rank: Optional[int] = None  # defaults to d_model // 4
    hca_o_lora_rank: Optional[int] = None  # defaults to d_model // hca_o_groups
    hca_o_groups: int = 8
    hca_rope_head_dim: Optional[int] = None  # defaults to min(head_dim, 64)
    hca_use_tilelang: bool = True
    csa_compress_ratio: int = 4
    csa_index_n_heads: int = 64
    csa_index_head_dim: int = 128
    csa_index_topk: int = 512
    csa_index_chunk_size: int = 8192
    # GLM/DeepSeek Sparse Attention over token-addressable MLA K/V.
    # DSA schedules can use "dsa" or "dsa_full" for a full indexer layer and
    # "dsa_shared" for a layer that reuses the most recent full-layer indices.
    dsa_index_n_heads: int = 32
    dsa_index_head_dim: int = 128
    dsa_index_topk: int = 2048
    dsa_index_chunk_size: int = 64
    dsa_attention_chunk_size: int = 32
    # MiniMax Sparse Attention global layers.  The upstream sparse kernel is
    # currently fixed to 128-dim heads, so this is an internal adapter head dim.
    msa_sparse_topk: int = 16
    msa_block_size: int = 128
    msa_head_dim: int = 128
    msa_index_rank: Optional[int] = None
    msa_index_loss_weight: float = 0.01
    msa_index_loss_tokens: int = 256
    msa_index_loss_every: int = 1
    msa_index_warmup_steps: int = 0
    msa_index_query_chunk: int = 64
    msa_force_local_blocks: int = 1
    msa_kv_latent_dim: int = 0  # 0 = full-dim K/V; >0 = MLA-style latent K/V of this dim

    # MoE config.
    n_routed_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 512
    n_shared_experts: int = 1
    shared_expert_intermediate_size: Optional[int] = None  # defaults to moe_intermediate_size
    routed_scaling_factor: float = 1.0
    moe_latent_dim: Optional[int] = None  # None = standard MoE, int = LatentMoE
    shared_latent_dim: Optional[int] = None  # None = shared in d_model, int = shared in latent
    # Reuse the routed LatentMoE coordinate and latent_down/latent_up pair for
    # shared experts. This avoids a second d_model <-> latent projection pair.
    shared_expert_use_routed_latent: bool = False
    # Shared experts are additive residual branches. Keep an explicit scale so
    # a narrow always-on expert can be introduced without overwhelming the
    # normalized top-k mixture, and optionally start it as a no-op.
    shared_expert_output_scale: float = 1.0
    shared_expert_zero_init_output: bool = False
    # Track C: one exact, replicated core per cross-owner expert family. Expert
    # e belongs to lane e % G and family e // G.
    expert_family_core_intermediate_size: int = 0
    expert_family_core_lanes: int = 0
    expert_family_core_gamma: float = 0.0
    moe_router_type: str = "linear"  # "linear" or "factorized_linear"
    moe_router_dim: Optional[int] = None  # factorized query/key width
    moe_router_prototypes_per_expert: int = 1
    moe_router_prototype_temperature: float = 1.0
    moe_router_input_source: str = "latent"  # "latent" (legacy) or "prelatent"
    moe_router_normalize_input: bool = False
    moe_router_selection_mode: str = "global_topk"
    moe_router_semantic_lanes: int = 0
    moe_router_semantic_aligned_rows: int = 0
    moe_router_semantic_free_rows: int = 0
    moe_router_load_balancing: str = "adaptive_bias"  # adaptive_bias or quantile
    moe_router_quantile_ema: float = 0.9
    # Router numerics / regularization (WP3): fp32 gate matmul and selection,
    # and a z-loss on the router logits, coef x mean_tokens(logsumexp(logits)^2),
    # added to the auxiliary loss per MoE layer (mesh/model/router.py); the
    # model reports the per-layer mean as ``router/z_loss``.
    moe_router_fp32: bool = False
    moe_router_z_loss_coef: float = 0.0
    # Documentary (the trainer flag --router-bias-lr carries the live value):
    # adaptive_bias balancing only acts when the trainer's router bias update
    # rate is > 0; the P2 rescue passed 0.0 with quantile balancing.
    moe_router_bias_update_rate: float = 1e-3
    # C8 routing ablation: replace the weakest selected remote expert with the
    # best locally owned expert when a token otherwise has no exact branch.
    moe_router_min_owned_selections: int = 0
    # Fixed ("hash") selection (moe_router_selection_mode="hash"): every token
    # id maps to a fixed set of num_experts_per_tok experts per MoE layer,
    # built at construction from the training-mix unigram counts + seed
    # (mesh/model/hash_router.py; docs/ops/HASH_ROUTER.md). The counts file
    # sha256 is optional but, when set, must match the file. Tables are
    # non-persistent buffers, never parameters or checkpoint state.
    moe_hash_counts_path: Optional[str] = None
    moe_hash_counts_sha256: Optional[str] = None
    moe_hash_seed: int = 0
    latent_shared_mixer: str = "none"  # "none" or "gdn2"; operates before latent_up
    latent_shared_mixer_gate_init: float = -4.0
    latent_shared_gdn2_head_dim: int = 64
    latent_shared_gdn2_chunk_size: int = 64

    # ATLAS-style compressed long-context memory sidecars.
    atlas_memory_count: int = 0
    atlas_memory_positions: Optional[str] = None  # comma-separated layer indices, overrides count
    atlas_memory_after: str = "R*W"  # eligible base-layer chars for automatic placement
    atlas_memory_dim: Optional[int] = None  # defaults to d_model // 4
    atlas_memory_segment_size: int = 64
    atlas_memory_gate_init: float = -5.0

    # Int8 expert MLPs.
    expert_int8: bool = False  # If True, use Int8ExpertMLP with clipped ReLU
    expert_clip_val: float = 8.0  # Clipped ReLU ceiling for int8 experts

    # Ternary expert MLPs (BitNet b1.58 style).
    expert_ternary: bool = False  # If True, use TernaryExpertMLP with STE

    # Weight tying.
    tie_word_embeddings: bool = False  # Tie embed.weight and lm_head.weight
    # Tied-head extras (2026-09-14, NEXT_RUN_PLAN WP3). With tied weights the
    # token embedding is initialized at RMS 1/sqrt(d_model) (the head reads the
    # same matrix), the INPUT is multiplied by ``tied_input_scale`` (None =
    # sqrt(d_model)) so the residual stream still enters at unit RMS, and an
    # fp32 learnable OUTPUT scalar ``logit_scale = exp(final_norm.logit_scale_log)``
    # (init 0 -> scale 1, excluded from weight decay, trunk ``avg`` class, fp32
    # master ``norm`` family by name) owns the output temperature.
    # ``final_norm_unit_gain`` renormalizes the final RMSNorm gain vector to RMS 1
    # inside the forward so the gain cannot duplicate the scalar's global scale.
    tied_input_scale: Optional[float] = None
    logit_scale_learnable: bool = False
    final_norm_unit_gain: bool = False

    # Expert activation function.
    expert_activation: str = "relu2"  # "relu2" (default) or "swiglu"

    # Dense FFN config for "D" layers.
    dense_intermediate_size: Optional[int] = None  # defaults to 4 * d_model
    dense_activation: str = "relu2"

    # Mamba-3 config.
    use_mamba3: bool = False
    mamba3_mimo: bool = False
    # Optional per-Mamba-layer mode string. Length must equal n_mamba_layers.
    # 2 = Mamba-2, S = Mamba-3 SISO, M = Mamba-3 MIMO.
    # None preserves the legacy use_mamba3/mamba3_mimo global switches.
    mamba3_mimo_pattern: Optional[str] = None
    mamba3_mimo_rank: int = 4
    mamba3_rope_fraction: float = 0.5
    mamba3_chunk_size: int = 16  # 64/mimo_rank for MIMO, 64 for SISO
    mamba3_siso_chunk_size: int = 64

    # Saved recurrent architecture; legacy checkpoints resolve to GDN2.
    recurrent_backend: str = "gdn2"
    # EDA reuses gdn2_n_heads/head_dim/chunk_size for geometry.
    eda_erase_rank: int = 16
    eda_decay_rank: Optional[int] = None  # resolved to proxy rank 16 per head (shared H*16 bottleneck)
    eda_gate_lower: float = -5.0
    eda_onorm_eps: float = 1e-6
    eda_scale_mode: str = "dk^-0.5"  # proxy scale; paper Eq.22 unspecified
    eda_kernel_backend: str = "auto"  # production seal must pin a qualified backend

    # Gated DeltaNet-2 config.
    gdn2_n_heads: Optional[int] = None  # defaults to n_q_heads
    gdn2_head_dim: Optional[int] = None  # defaults to head_dim
    gdn2_chunk_size: int = 64
    gdn2_decay_bias: float = 2.0
    gdn2_erase_bias: float = 0.0
    gdn2_write_bias: float = 0.0
    # 0 keeps the full channel-wise GDN2 write gate.  1 makes w_t scalar per
    # value head.  Values >1 group value channels within each head.
    gdn2_write_gate_groups: int = 0
    # Optional architectural projection factorization for GDN2 q/k/v/o paths.
    # Use values like "q", "o", "qo", "q,k,v,o", or "all".  Rank <=0 disables.
    gdn2_factored_projections: str = ""
    gdn2_factored_rank: int = 0
    # If true, keep the initialized full projection as a frozen base and train
    # only a low-rank residual.  If false, replace the projection with a pure
    # low-rank factorization initialized from a truncated SVD.
    gdn2_factored_residual: bool = False
    # Erase-gate ceiling and additive softplus floor. Kappa leaves both at the
    # NVIDIA layer's historical forward: sigmoid erase in (0, 1)
    # (allow_neg_eigval false, GDN2_BETA_MAX unset) and no softplus floor
    # (GDN2_GATE_MIN_DECAY unset). __post_init__ validates only. A missing
    # field on an older saved config is these historical values. MESH_GDN2_*
    # is applied by make_local_parallax_config when it builds a new run.
    gdn2_beta_max: float = 1.0
    gdn2_min_decay: float = 0.0
    gdn2_onorm_eps: float = 1e-6
    gdn2_onorm_rms_floor: float = 0.0

    # Adaptive/shared loop blocks.
    # Stage-0 support is fixed-depth parameter reuse: selected upper-stack
    # layers are applied multiple times with the same resident weights.  Depth
    # is total applications, so depth=1 is the ordinary non-looped model.
    adaptive_loop_count: int = 0
    adaptive_loop_positions: Optional[str] = None  # comma-separated layer indices
    adaptive_loop_after: str = "R"  # eligible layer chars when positions are omitted
    adaptive_loop_depth: int = 1
    adaptive_loop_block_positions: Optional[str] = None  # "i,j,k" or "i,j;k,l" blocks
    adaptive_loop_block_depth: int = 1

    # M2RNN config.
    m2rnn_key_head_dim: int = 64
    m2rnn_value_head_dim: int = 16
    m2rnn_num_heads: Optional[int] = None  # defaults to d_model // value_head_dim
    m2rnn_kernel_size: int = 4
    m2rnn_gradient_clipping: Optional[float] = 1.0

    # Block Attention Residuals (Kimi K2.6, arXiv:2603.15031).
    use_block_attn_res: bool = False
    block_attn_res_n_blocks: int = 8
    block_attn_res_block_size: Optional[int] = None

    # Manifold-Constrained Hyper-Connections (DeepSeek V4, arXiv:2512.24880).
    use_mhc: bool = False
    mhc_n_streams: int = 4  # Number of parallel residual streams
    mhc_sinkhorn_iters: int = 20  # Sinkhorn-Knopp iterations for doubly stochastic projection
    mhc_init_mode: str = "identity"  # "identity" local-stable or "deepseek" reference init

    # Multi-Token Prediction.
    mtp_n_heads: int = 0  # 0 = disabled, 2 = paper default
    mtp_loss_weight: float = 0.3
    mtp_shared_weights: bool = True  # GLM-5/Nemotron style: share proj+norm across heads

    def __post_init__(self) -> None:
        import math
        pins = tuple(tuple(pin) for pin in self.pinned_swa_windows)
        seen = set()
        for pin in pins:
            if len(pin) != 2:
                raise ValueError("pinned_swa_windows entries must be (layer, window)")
            index, window = pin
            if (type(index) is not int or index in seen or index < 0
                    or index >= len(self.hybrid_override_pattern)
                    or self.hybrid_override_pattern[index] != "W"):
                raise ValueError("pinned SWA layers must be unique W layer indices")
            if type(window) is not int or window != 2048:
                raise ValueError("pinned SWA window must be 2048")
            seen.add(index)
        object.__setattr__(self, "pinned_swa_windows", pins)
        if self.recurrent_backend not in ("gdn2", "eda"):
            raise ValueError("recurrent_backend must be gdn2 or eda")
        if type(self.eda_erase_rank) is not int or self.eda_erase_rank != 16 or self.eda_gate_lower != -5.0:
            raise ValueError("EDA requires rank-16 erase projection and gate lower -5")
        if self.eda_decay_rank is not None and (type(self.eda_decay_rank) is not int or self.eda_decay_rank != 16):
            raise ValueError("eda_decay_rank must be proxy rank 16 or None")
        if self.eda_onorm_eps != 1e-6:
            raise ValueError("EDA requires proxy eda_onorm_eps=1e-6")
        if self.eda_scale_mode != "dk^-0.5":
            raise ValueError("eda_scale_mode must be dk^-0.5")
        from mesh.model.eda_kernels import EDA_KERNEL_BACKENDS
        if self.eda_kernel_backend not in EDA_KERNEL_BACKENDS:
            raise ValueError("unknown eda_kernel_backend")
        if self.recurrent_backend == "eda":
            if self.gdn2_chunk_size not in (32, 64):
                raise ValueError("EDA KDA chunk_size must be 32 or 64")
            if min(self.gdn2_n_heads or self.n_q_heads, self.gdn2_head_dim or self.head_dim, self.gdn2_chunk_size) <= 0:
                raise ValueError("EDA geometry must be positive")
            if self.gdn2_write_gate_groups or self.gdn2_factored_projections or self.gdn2_factored_rank or self.gdn2_factored_residual:
                raise ValueError("GDN2 projection/write options are unsupported by EDA")
            if self.latent_shared_mixer == "gdn2":
                raise ValueError("EDA does not replace optional latent-shared GDN2; disable that mixer")
        eps, floor = validate_onorm(self.gdn2_onorm_eps, self.gdn2_onorm_rms_floor)
        object.__setattr__(self, "gdn2_onorm_eps", eps)
        object.__setattr__(self, "gdn2_onorm_rms_floor", floor)
        beta, decay = validate_gdn2_limits(self.gdn2_beta_max, self.gdn2_min_decay)
        object.__setattr__(self, "gdn2_beta_max", beta)
        object.__setattr__(self, "gdn2_min_decay", decay)

    @classmethod
    def tiny(cls) -> MeshModelConfig:
        """~29M total params, ~22M active. 9 layers: 4M+4E+1A."""
        return cls(
            d_model=256,
            vocab_size=50304,
            hybrid_override_pattern="MEME*EMEM",
            d_state=64,
            expand=2,
            headdim=64,
            n_q_heads=8,
            n_kv_heads=4,
            head_dim=32,
            max_seq_len=2048,
            n_routed_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=512,
            n_shared_experts=1,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def small(cls) -> MeshModelConfig:
        """~123M total params, ~73M active. 18 layers: 8M+8E+2A."""
        return cls(
            d_model=512,
            vocab_size=50304,
            hybrid_override_pattern="MEMEM*EMEMEMEMEM*E",
            d_state=64,
            expand=2,
            headdim=64,
            n_q_heads=16,
            n_kv_heads=8,
            head_dim=32,
            max_seq_len=2048,
            n_routed_experts=16,
            num_experts_per_tok=4,
            moe_intermediate_size=512,
            n_shared_experts=2,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def medium(cls) -> MeshModelConfig:
        """~1.05B total params, ~345M active. 28 layers: 12M+12E+4A, 32 experts."""
        return cls(
            d_model=1024,
            vocab_size=50304,
            hybrid_override_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*E",
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=16,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=32,
            num_experts_per_tok=4,
            moe_intermediate_size=1024,
            n_shared_experts=2,
            shared_expert_intermediate_size=1024,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def tiny_n3(cls) -> MeshModelConfig:
        """TINY with Nemotron-3 features: LatentMoE (128) + MTP (2 heads)."""
        return replace(cls.tiny(), moe_latent_dim=128, mtp_n_heads=2)

    @classmethod
    def small_latent(cls) -> MeshModelConfig:
        """SMALL config with LatentMoE (latent_dim = d_model // 2)."""
        return replace(cls.small(), moe_latent_dim=256)

    @classmethod
    def tiny_int8(cls) -> MeshModelConfig:
        """TINY with int8 experts (clipped ReLU activation)."""
        return replace(cls.tiny(), expert_int8=True)

    @classmethod
    def tiny_transformer(cls) -> MeshModelConfig:
        """TINY with all-attention backbone (no Mamba). ~29M params, 9 layers: 5A+4E."""
        return replace(cls.tiny(), hybrid_override_pattern="*E*E*E*E*")

    @classmethod
    def small_swiglu(cls) -> MeshModelConfig:
        """SMALL with SwiGLU experts (3-matrix). ~50% more expert params, higher active."""
        return replace(cls.small(), expert_activation="swiglu")

    @classmethod
    def small_ternary_swiglu(cls) -> MeshModelConfig:
        """SMALL with ternary SwiGLU experts. Activation ablation vs small_ternary."""
        return replace(cls.small(), expert_ternary=True, expert_activation="swiglu")

    @classmethod
    def small_transformer(cls) -> MeshModelConfig:
        """SMALL with all-attention backbone (no Mamba). ~108M params, 18 layers: 10A+8E."""
        return replace(cls.small(), hybrid_override_pattern="*E*E**E*E*E*E**E*")

    @classmethod
    def medium_dense_transformer(cls) -> MeshModelConfig:
        """Dense-equivalent transformer matching medium_transformer active params.
        Single expert with intermediate=6144, no shared experts.
        Degenerate MoE (trivial routing). Verify active param match at startup."""
        return cls(
            d_model=1024,
            vocab_size=50304,
            hybrid_override_pattern="*E*E**E*E*E**E*E*E**E*E*E**E",
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=16,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=1,
            num_experts_per_tok=1,
            moe_intermediate_size=6160,  # active-param-matched to medium_transformer (6159.5 ideal)
            n_shared_experts=0,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def medium_transformer(cls) -> MeshModelConfig:
        """MEDIUM with all-attention backbone (no Mamba). ~1.05B total, 28 layers: 16A+12E."""
        return replace(cls.medium(), hybrid_override_pattern="*E*E**E*E*E**E*E*E**E*E*E**E")

    @classmethod
    def large_transformer(cls) -> MeshModelConfig:
        """~7.1B total params, ~1.25B active. 32 layers: 16A+16E, 64 experts."""
        return cls(
            d_model=2048,
            vocab_size=50304,
            hybrid_override_pattern="*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E",  # 16A+16E
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=64,
            num_experts_per_tok=6,
            moe_intermediate_size=1536,
            n_shared_experts=2,
            shared_expert_intermediate_size=2048,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def large_ternary(cls) -> MeshModelConfig:
        """~7.1B total with ternary experts. Same as large_transformer + ternary."""
        return replace(cls.large_transformer(), expert_ternary=True)

    @classmethod
    def xlarge_transformer(cls) -> MeshModelConfig:
        """~4.1B total params, ~0.76B active. 32 layers: 16A+16E, 48 experts top-4.
        Between medium (1B) and large (7.1B) — used for LatentMoE scaling study."""
        return cls(
            d_model=1536,
            vocab_size=50304,
            hybrid_override_pattern="*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E",  # 16A+16E
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=24,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=48,
            num_experts_per_tok=4,
            moe_intermediate_size=1536,
            n_shared_experts=2,
            shared_expert_intermediate_size=1536,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def xlarge_ternary(cls) -> MeshModelConfig:
        """~4.1B total with ternary experts. Standard MoE architecture at 4x MEDIUM scale."""
        return replace(cls.xlarge_transformer(), expert_ternary=True)

    @classmethod
    def xlarge_ternary_n3(cls) -> MeshModelConfig:
        """~4.1B Nemotron-3 style: 128 fine-grained routed + LatentMoE, no shared.
        Param-matched to xlarge_ternary (~4.08B). 128e top-8, inter=1200, lat=768.
        ~4.07B total, ~0.53B active."""
        return replace(
            cls.xlarge_transformer(),
            expert_ternary=True,
            n_routed_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=1200,
            n_shared_experts=0,
            moe_latent_dim=768,
        )

    @classmethod
    def large_ternary_n3_20b(cls) -> MeshModelConfig:
        """~20B LatentMoE: 256 fine-grained ternary experts, no shared.
        Backbone ~747M (trainable). ~19.3B expert params (frozen, 2-bit packed).
        ~2B active params per token. Fits on 4090 (24GB) with C=8 multi-composer.
        d_model=2048, 32 layers (16A+16E), 256e top-16, latent=768, inter=3072."""
        return cls(
            d_model=2048,
            vocab_size=128256,
            hybrid_override_pattern="*E" * 16,  # 16A+16E = 32 layers
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=256,
            num_experts_per_tok=16,
            moe_intermediate_size=3072,
            n_shared_experts=0,
            moe_latent_dim=768,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
        )

    @classmethod
    def parallax_50b(cls) -> MeshModelConfig:
        """~49B total, ~5B active. 64 sublayers.
        7:1 Mamba-3:Attention hybrid + Block AttnRes. Every layer paired with MoE.
        768 experts top-16, ternary LatentMoE (latent=1024, hidden=896).
        Mamba-3 with MIMO (rank=2), shared-weight MTP (2 heads).
        """
        # 16-sublayer repeating unit: 7×(ME) + *E = "MEMEMEMEMEMEME*E"
        # 4 full cycles = 64 sublayers (28 Mamba-3 + 4 Attention + 32 MoE)
        pattern = ("ME" * 7 + "*E") * 4
        return cls(
            d_model=4096,
            vocab_size=128256,
            hybrid_override_pattern=pattern,
            d_state=64,
            expand=2,
            headdim=64,  # 64 (not 128) to fit MIMO bwd_bwd kernel in L40S/Ada shared mem (~78KB vs 97KB limit)
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            max_seq_len=4096,
            rope_theta=1_000_000.0,
            n_routed_experts=768,
            num_experts_per_tok=16,
            moe_intermediate_size=896,
            n_shared_experts=0,
            moe_latent_dim=1024,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
            use_mamba3=True,
            mamba3_mimo=True,  # MIMO enabled: headdim=64 keeps bwd_bwd kernel at ~78KB < 97KB L40S/Ada limit
            mamba3_mimo_rank=2,
            mamba3_chunk_size=16,  # fused_chunk_size = chunk_size × R = 32
            use_block_attn_res=True,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )

    @classmethod
    def parallax_176b(cls) -> MeshModelConfig:
        """~176B total, ~8.7B active (20.3:1 ratio). 64 sublayers.
        7:1 Mamba-3:Attention hybrid + mHC residuals. Every layer paired with MoE.
        640 experts top-16, ternary LatentMoE (latent=1024, hidden=4096).
        Mamba-3 with MIMO (rank=2, headdim=128), shared-weight MTP (2 heads).
        Designed for 4x8x B300 288GB (Helsinki fleet).
        """
        # Same 16-sublayer repeating unit as Parallax-50B
        pattern = ("ME" * 7 + "*E") * 4  # 64 sublayers: 28M + 4A + 32E
        return cls(
            d_model=4096,
            vocab_size=128256,
            hybrid_override_pattern=pattern,
            d_state=64,
            expand=2,
            headdim=128,  # Up from 64 — B300 shared mem supports it
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            max_seq_len=8192,
            rope_theta=1_000_000.0,
            n_routed_experts=640,
            num_experts_per_tok=16,
            moe_intermediate_size=4096,  # 4x expansion MLP (1024->4096->1024)
            n_shared_experts=0,
            moe_latent_dim=1024,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
            use_mamba3=True,
            mamba3_mimo=True,
            mamba3_mimo_rank=2,
            mamba3_chunk_size=16,
            use_block_attn_res=False,  # Replaced by mHC
            use_mhc=True,
            mhc_n_streams=4,
            mhc_sinkhorn_iters=20,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )

    @classmethod
    def parallax_pro6000_41b(cls) -> MeshModelConfig:
        """~41B total, ~3.9B active. Pro 6000 8k local-learner target.

        This is the highest-throughput shape measured on 8x RTX PRO 6000
        Blackwell so far: d=3072, Mamba-3 MIMO headdim=128, C=12, top-k=24.
        headdim=128 halves MIMO raw Q/K grad scratch versus headdim=64 at this
        d_inner; headdim=256 is not supported by the current TileLang bwd kernel.
        """
        pattern = ("ME" * 7 + "*E") * 4
        return cls(
            d_model=3072,
            vocab_size=128256,
            hybrid_override_pattern=pattern,
            d_state=64,
            expand=2,
            headdim=128,
            n_q_heads=24,
            n_kv_heads=8,
            head_dim=128,
            max_seq_len=8192,
            rope_theta=1_000_000.0,
            n_routed_experts=768,
            num_experts_per_tok=24,
            moe_intermediate_size=768,
            n_shared_experts=0,
            moe_latent_dim=1024,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
            use_mamba3=True,
            mamba3_mimo=True,
            mamba3_mimo_rank=2,
            mamba3_chunk_size=16,
            use_block_attn_res=False,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )

    @classmethod
    def parallax_pro6000_75b(cls) -> MeshModelConfig:
        """~75B total, ~5.0B active. Pro 6000 8k local-learner large target.

        Same d=3072 7:1 Mamba-3/attention hybrid as parallax_pro6000_41b,
        but doubles routed expert capacity enough to exceed the 75B target
        while retaining the measured C=12/top-k=24 active ratio.

        Note: moe_intermediate_size=1440 is not native-FP4-aligned for the
        current DeepGEMM grouped FP8xFP4 down projection. Prefer
        parallax_pro6000_80b for SM120 native-FP4 runs.
        """
        return replace(
            cls.parallax_pro6000_41b(),
            moe_intermediate_size=1440,
        )

    @classmethod
    def parallax_pro6000_80b(cls) -> MeshModelConfig:
        """~80B total, ~5.4B active. Native-FP4-aligned Pro 6000 target.

        This is the C=12/top-k=24 large preset intended for SM120 native-FP4
        routed experts.  moe_intermediate_size=1536 is a multiple of the
        128-wide DeepGEMM FP4 K granularity, avoiding the padding/shape
        mismatch that makes the 75B preset unsuitable for native-FP4 grouped
        expert down projections.
        """
        return replace(
            cls.parallax_pro6000_41b(),
            moe_intermediate_size=1536,
        )

    @staticmethod
    def _pro6000_all_mamba2_pattern() -> str:
        """28 Mamba-layer modes using Mamba-2 for every recurrent slot."""
        return "2" * 28

    @staticmethod
    def _pro6000_upper_biased_mamba3_pattern() -> str:
        """28 Mamba-layer modes: lower stack SISO, MIMO concentrated higher.

        The 64-sublayer Pro 6000 pattern has four 7-Mamba cycles.  This keeps
        the first cycle all SISO, uses 5S/2M cycles through the middle, then
        adds one extra high-layer MIMO slot.  It is the MFU-biased compromise
        between all-MIMO quality mode and all-SISO throughput mode.
        """
        return "SSSSSSS" + "SSMSSMS" + "SSMSSMS" + "SMSMSMS"

    @staticmethod
    def _pro6000_upper_biased_mamba2_mimo_pattern() -> str:
        """28 Mamba-layer modes using Mamba-2 except upper Mamba-3 MIMO slots."""
        return "2222222" + "22M22M2" + "22M22M2" + "2M2M2M2"

    @classmethod
    def parallax_pro6000_80b_mixed_mamba(cls) -> MeshModelConfig:
        """80B Pro 6000 target with upper-biased Mamba-3 MIMO placement."""
        return replace(
            cls.parallax_pro6000_80b(),
            mamba3_mimo_pattern=cls._pro6000_upper_biased_mamba3_pattern(),
        )

    @classmethod
    def parallax_pro6000_41b_mamba2(cls) -> MeshModelConfig:
        """41B Pro 6000 MFU baseline with Mamba-2 in all recurrent slots."""
        return replace(
            cls.parallax_pro6000_41b(),
            use_mamba3=False,
            mamba3_mimo=False,
            mamba3_mimo_pattern=cls._pro6000_all_mamba2_pattern(),
        )

    @classmethod
    def parallax_pro6000_80b_mamba2(cls) -> MeshModelConfig:
        """80B Pro 6000 MFU baseline with Mamba-2 in all recurrent slots."""
        return replace(
            cls.parallax_pro6000_80b(),
            use_mamba3=False,
            mamba3_mimo=False,
            mamba3_mimo_pattern=cls._pro6000_all_mamba2_pattern(),
        )

    @classmethod
    def parallax_pro6000_80b_mamba2_mimo(cls) -> MeshModelConfig:
        """80B Pro 6000 MFU preset: Mamba-2 lower layers, sparse Mamba-3 MIMO upper layers."""
        return replace(
            cls.parallax_pro6000_80b(),
            mamba3_mimo_pattern=cls._pro6000_upper_biased_mamba2_mimo_pattern(),
        )

    @classmethod
    def parallax_pro6000_105b(cls) -> MeshModelConfig:
        """~106B total, ~6.0B active. Pro 6000 8k maximum-size probe.

        Keeps the measured d=3072, C=12/top-k=24 local-learner shape and
        increases only routed expert width.  This is intended as a feasibility
        target for runs that can accept lower per-GPU batch than the 75B preset.
        """
        return replace(
            cls.parallax_pro6000_41b(),
            moe_intermediate_size=2048,
        )

    @classmethod
    def parallax_pro6000_105b_mixed_mamba(cls) -> MeshModelConfig:
        """105B Pro 6000 maximum-size probe with upper-biased Mamba-3 MIMO."""
        return replace(
            cls.parallax_pro6000_105b(),
            mamba3_mimo_pattern=cls._pro6000_upper_biased_mamba3_pattern(),
        )

    @classmethod
    def parallax_pro6000_105b_mamba2(cls) -> MeshModelConfig:
        """105B Pro 6000 MFU probe with Mamba-2 in all recurrent slots."""
        return replace(
            cls.parallax_pro6000_105b(),
            use_mamba3=False,
            mamba3_mimo=False,
            mamba3_mimo_pattern=cls._pro6000_all_mamba2_pattern(),
        )

    @classmethod
    def parallax_pro6000_105b_mamba2_mimo(cls) -> MeshModelConfig:
        """105B Pro 6000 MFU probe: Mamba-2 lower layers, sparse Mamba-3 MIMO upper layers."""
        return replace(
            cls.parallax_pro6000_105b(),
            mamba3_mimo_pattern=cls._pro6000_upper_biased_mamba2_mimo_pattern(),
        )

    @classmethod
    def parallax_prod_small_10b(cls) -> MeshModelConfig:
        """~10.5B total / ~1.46B active small production target.

        The 18 GDN2 / 8 stochastic-SWA / 6 MSA geometry matches the qualified
        proxy family.  Fine-grained 256-way latent experts keep top-16 active
        expert capacity near 0.6B parameters per token.  GDN2 deliberately uses
        12x128 heads so SM120 reaches the hand-written K=V=128 kernels while
        attention keeps its independent 24x64 GQA geometry.
        """
        pattern = (
            "REREWERE*EREWERERE*EWEREREWE*EREREWERE*EREWERERE*EWEREREWE*ERERE"
        )
        return cls(
            d_model=1536,
            vocab_size=128384,
            hybrid_override_pattern=pattern,
            d_state=64,
            expand=2,
            headdim=64,
            n_q_heads=24,
            n_kv_heads=6,
            head_dim=64,
            max_seq_len=262144,
            rope_theta=1_000_000.0,
            sliding_window_size=2048,
            sliding_attention_type="gqa",
            global_attention_type="msa",
            sliding_attention_rope=True,
            global_attention_rope=True,
            msa_sparse_topk=16,
            msa_block_size=128,
            msa_head_dim=128,
            msa_index_rank=None,
            msa_index_loss_weight=0.01,
            msa_index_loss_tokens=256,
            msa_index_loss_every=1,
            msa_index_warmup_steps=2048,
            msa_index_query_chunk=64,
            msa_force_local_blocks=1,
            n_routed_experts=256,
            num_experts_per_tok=16,
            moe_intermediate_size=768,
            expert_activation="swiglu",
            n_shared_experts=0,
            moe_latent_dim=512,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            moe_router_type="linear",
            moe_router_input_source="prelatent",
            moe_router_normalize_input=False,
            moe_router_load_balancing="quantile",
            tie_word_embeddings=False,
            use_mamba3=False,
            mamba3_mimo=False,
            use_block_attn_res=True,
            use_mhc=False,
            mtp_n_heads=0,
            gdn2_n_heads=12,
            gdn2_head_dim=128,
            gdn2_chunk_size=64,
        )

    @classmethod
    def parallax_trackh_5b_1b(cls) -> MeshModelConfig:
        """5.078B total / 1.001B active Track-H SM120 qualification model.

        This keeps the 64-layer production hybrid pattern and top-16 routing
        while using dimensions aligned to the staged 128-wide expert kernels.
        Sixteen 64-wide query heads and four KV heads retain a power-of-two
        GQA ratio; GDN2 independently uses nine 128-wide heads.
        """
        return replace(
            cls.parallax_prod_small_10b(),
            d_model=1152,
            n_q_heads=16,
            n_kv_heads=4,
            gdn2_n_heads=9,
            n_routed_experts=160,
            num_experts_per_tok=16,
            moe_latent_dim=384,
            moe_intermediate_size=1152,
            expert_activation="relu2",
        )

    @classmethod
    def parallax_trackh_5b_1b_gemmsat(cls) -> MeshModelConfig:
        """GEMM-saturating sibling of parallax_trackh_5b_1b (2026-07-29).

        Rows/expert is pinned by the sparsity ratio (tokens x active/total
        ~= 400-450 here), and the M-sweep showed M barely matters (0-17%).
        The measured levers are GEMM WIDTH (N=384 runs ~40% of roof, N=1152
        ~64%) and group count (constant-work sweep: 1.19x). So: 2.5x fewer,
        2.5x wider experts at IDENTICAL routed params (4.530B), identical
        latent (LoRA rank bound 384 unchanged), top-6 at width 3072=24x128 (CUTLASS epilogue needs 128-aligned
        expert width; 2880 padded to 2944 and was refused). Fold items drop 160 -> 64
        per step: strictly WAN-friendlier, mirroring PRODPROPOSAL's E192
        philosophy. Quality risk to gate: top-7 vs top-16 ensembling.
        """
        return replace(
            cls.parallax_trackh_5b_1b(),
            n_routed_experts=80,
            num_experts_per_tok=8,
            moe_intermediate_size=2304,
        )

    @classmethod
    def parallax_trackh_7b8_1b_gemmsat(cls) -> MeshModelConfig:
        """Moonshot geometry: gemmsat experts scaled to ~7.8B total / ~1B active.

        Same GEMM-saturating expert shape as parallax_trackh_5b_1b_gemmsat
        (width 2304 = 18x128, top-8, latent 384 — every measured throughput
        lever unchanged), with the expert BANK grown 80 -> 128 per MoE layer:
        routed 4.530B -> 7.246B, total ~7.79B, active unchanged (~1.0B; the
        per-token compute and GEMM shapes are identical). Capacity-per-token
        rises purely through routing choice (activation density 10% -> 6.25%;
        rows/expert drops ~1.6x — inside the M-sweep's "barely matters"
        band, but gate throughput at C=8 before trusting it). VRAM: ternary
        codes +~0.7GB, owner masters/optimizer + adapters +~2-3GB per rank —
        projected ~21GB peak against the measured 16.8GB at 5B with
        cudagraphs. Fold items 64 -> 102 per step at fold_every=32.
        """
        return replace(
            cls.parallax_trackh_5b_1b_gemmsat(),
            n_routed_experts=128,
        )

    @classmethod
    def parallax_trackh_15b_1b_gemmsat(cls) -> MeshModelConfig:
        """The 2026-09-14 next-run candidate (NEXT_RUN_PLAN.md WP3/WP6): the
        7b8 gemmsat geometry with the expert BANK doubled 128 -> 256 per MoE
        layer (routed 7.25B -> 14.5B, total ~14.9B with the tied head, active
        unchanged: the per-token compute and GEMM shapes are identical), the
        embeddings TIED (saves 148M non-expert params; input scale sqrt(d),
        learnable fp32 output scalar, unit-RMS final gain), an fp32 router
        with z-loss 1e-4 and ``adaptive_bias`` load balancing (the quantile
        balancer kept every expert equally used and the P2 experts never
        differentiated by domain). top-12 is PART of this preset (the P2 rescue
        ran top-12 by overriding the 7b8 preset's 8 with MESH_APPLY_MOE_SHAPE_TO_PRESET;
        a fresh identity carries it explicitly, Review round-3 launch review).
        Gate on one box before trusting it: expert-lane costs (adapter state,
        fold work, evidence bytes) scale with the bank, GEMM rows per expert
        halve (384 -> 192 at the same tokens).

        Owner's decision 2026-09-14: ONE always-on shared expert per MoE layer
        on the FULL d_model input (shared_expert_use_routed_latent=False,
        shared_latent_dim=None: input and output are d_model, its output is
        summed with the routed output AFTER latent_up, outside the 384 latent
        bottleneck), intermediate width = moe_intermediate_size (2304, so
        2 x 1152 x 2304 = 5.31M params per layer, x32 = 170M total AND active),
        zero-initialized down projection (a no-op at step 0), output scale 1.0.
        The shared expert is a TRUNK parameter: node-reduced (the reducer only
        excludes routed experts), Muon-stepped at the schedule LR
        (shared_expert_lr_mult 1.0), decayed with the trunk matrices -- and it
        MUST ride the trunk lane: the launch's --post-step-csrda-selectors must
        include ``shared_expert`` (the P2 list did not; the trainer refuses to
        start a shared-expert model whose trunk lane does not cover it)."""
        return replace(
            cls.parallax_trackh_7b8_1b_gemmsat(),
            n_routed_experts=256,
            num_experts_per_tok=12,
            tie_word_embeddings=True,
            logit_scale_learnable=True,
            final_norm_unit_gain=True,
            moe_router_fp32=True,
            moe_router_z_loss_coef=1e-4,
            moe_router_load_balancing="adaptive_bias",
            n_shared_experts=1,
            shared_expert_intermediate_size=None,
            shared_latent_dim=None,
            shared_expert_use_routed_latent=False,
            shared_expert_output_scale=1.0,
            shared_expert_zero_init_output=True,
        )

    @classmethod
    def parallax_trackh_8b_1b_gemmsat_v2(cls) -> MeshModelConfig:
        """THE NEXT-RUN SHAPE (owner decision 2026-09-14 ~13:30Z): the 15B preset's
        architecture at the 128-expert bank that fits the 32 GB fleet with CUDA
        graphs on at MFU 0.57 (WP6: 256 experts fit steady-state but OOM at
        graph capture; WP12's cuts that make 256 fit halve the throughput).
        Tied embeddings, learnable fp32 logit scalar, unit final gain, fp32
        router + z-loss, adaptive_bias, one zero-init full-width shared expert,
        top-12 baked in. ~7.83B total (7.81B - 0.148B tied + 0.170B shared),
        ~1.23B active."""
        return replace(cls.parallax_trackh_15b_1b_gemmsat(), n_routed_experts=128)

    @classmethod
    def parallax_trackh_8b_1b_gemmsat_lambda(cls) -> MeshModelConfig:
        """Lambda: kappa with mixers 0/31 R -> W and 2/28 W -> R.

        The nearest interior SWA mixers to the ends are 2 and 28. This keeps
        18 recurrent / 8 SWA / 6 MSA, with globals at 4/9/14/19/24/29.
        Only end W layers (model indices 0/62) are pinned to 2048; interior
        W layers retain kappa's stochastic 128/2048 curriculum.
        GDN2 fast/reference censuses equal kappa's corresponding censuses;
        the EDA census is verified from built models in the mixer-order tests.
        """
        return replace(
            cls.parallax_trackh_8b_1b_gemmsat_v2(),
            hybrid_override_pattern=(
                "WERERERE*EREWERERE*EWEREREWE*EREREWERE*EREWERERE*EWERERERE*EREWE"
            ),
            pinned_swa_windows=((0, 2048), (62, 2048)),
        )

    @classmethod
    def parallax_trackh_half_hashab(cls) -> MeshModelConfig:
        """Half-depth A/B shape for the hash-vs-learned router test
        (ops/experiments/hashab/, 2026-09-17): the sealed next-run preset
        ``parallax_trackh_8b_1b_gemmsat_v2`` (the 15B architecture at the
        128-expert bank: d_model 1152, latent 384, top-12 + one shared
        expert, tied head, fp32 router, GDN2/SWA/MSA mixers) with the layer
        stack cut from 64 to 32 layers and NOTHING else changed, so every
        kernel and backend path (GDN2 fast layer, SWA, MSA sparse attention,
        the offloaded 2-bit expert GEMMs, CUDA graphs) is the production one
        at the production widths.

        The 64-layer pattern is 32 (mixer, MoE) pairs -- a mixer on every
        even layer, ``E`` on every odd one. "Every other layer" here means
        every other PAIR (pair index 0, 2, 4, ...): keeping alternate single
        layers would leave only mixers or only experts. Pair-index-even keeps
        layer 0 = the original GDN2 layer 0 (the first block carries most of
        the trunk gradient: MESH_LAYER0_LR_MULT, the first-block clip lane
        apply to the same layer), and the mixer proportions halve exactly:
        18 GDN2 / 8 SWA / 6 MSA -> 9 / 4 / 3, with 16 MoE layers x 128
        experts (top-12 + shared). Counts: see ops/experiments/hashab/README.md
        (``count_params`` in the fast backend)."""
        full = cls.parallax_trackh_8b_1b_gemmsat_v2()
        pattern = full.hybrid_override_pattern
        if len(pattern) % 2 or any(pattern[i] == "E" or pattern[i + 1] != "E" for i in range(0, len(pattern), 2)):
            raise ValueError("parallax_trackh_half_hashab expects a (mixer, E) pair pattern")
        pairs = [pattern[i:i + 2] for i in range(0, len(pattern), 2)]
        return replace(full, hybrid_override_pattern="".join(pairs[0::2]))

    @classmethod
    def parallax_trackh_11b_1b_gemmsat(cls) -> MeshModelConfig:
        """OWNER DECISION 2026-09-14 ~13:35Z: the launch shape, pending the n21
        measurement (WP15) -- the 15B architecture at a 192-expert bank:
        11.46B total (192 x 32 x 1.77M routed = 10.87B + 0.59B non-expert incl.
        the shared expert, tied head), ~1.23B active at top-12. Memory: about
        +2.6 GB per GPU over 128 (0.9 GB 2-bit codes, 1.7 GB adapter state);
        256 rows per expert per 4,096-token micro = exactly two GEMM tiles."""
        return replace(cls.parallax_trackh_15b_1b_gemmsat(), n_routed_experts=192)

    @classmethod
    def parallax_prod_owner_cv_106b(cls) -> MeshModelConfig:
        """Track-H 107B-class exact-base owner-CV production geometry.

        The routed bank exactly matches the 32-layer, 1,024-expert,
        1,024x1,024 SwiGLU ledger in TRACK_H.md (103.079B parameters). The
        concrete shared stack brings the implemented model to 105.73B total
        and 5.87B active parameters; "107B" remains the rounded accounting
        class rather than a fabricated exact count.
        """
        return replace(
            cls.parallax_prod_small_10b(),
            d_model=3072,
            n_q_heads=48,
            n_kv_heads=12,
            gdn2_n_heads=24,
            n_routed_experts=1024,
            num_experts_per_tok=32,
            moe_latent_dim=1024,
            moe_intermediate_size=1024,
        )

    @classmethod
    def parallax_105b_inference_target(cls) -> MeshModelConfig:
        """~105B inference-first target with explicit local/global attention.

        32 mixer blocks, each followed by LatentMoE:
        * 26 Mamba-3 MIMO mixers
        * 4 sliding-window attention mixers (W), 16K local exact window
        * 2 full/global attention anchors (*)

        Residual transport uses paper-style Block AttnRes.  No MTP and no
        shared experts.  Routed experts
        are ternary LatentMoE with high top-k; exact persistent memory is meant
        to come from external retrieval, not neural-memory layers in this base.
        """
        mixers = [
            "M",
            "M",
            "M",
            "W",
            "M",
            "M",
            "M",
            "*",
            "M",
            "M",
            "M",
            "W",
            "M",
            "M",
            "M",
            "M",
            "W",
            "M",
            "M",
            "M",
            "M",
            "M",
            "M",
            "W",
            "M",
            "M",
            "*",
            "M",
            "M",
            "M",
            "M",
            "M",
        ]
        pattern = "".join(f"{m}E" for m in mixers)
        return cls(
            d_model=4096,
            vocab_size=128256,
            hybrid_override_pattern=pattern,
            d_state=64,
            expand=2,
            headdim=128,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            max_seq_len=262144,
            rope_theta=1_000_000.0,
            sliding_window_size=16384,
            global_attention_type="mla",
            mla_kv_latent_dim=512,
            n_routed_experts=1024,
            num_experts_per_tok=32,
            moe_intermediate_size=1536,
            n_shared_experts=0,
            moe_latent_dim=1024,
            expert_ternary=True,
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
            use_mamba3=True,
            mamba3_mimo=True,
            mamba3_mimo_rank=4,
            mamba3_chunk_size=16,
            mamba3_siso_chunk_size=64,
            use_block_attn_res=True,
            use_mhc=False,
            mhc_n_streams=4,
            mhc_sinkhorn_iters=20,
            mtp_n_heads=0,
            mtp_shared_weights=True,
        )

    @classmethod
    def parallax_105b_gdn2_target(cls) -> MeshModelConfig:
        """105B target with GDN2, local GQA-SWA, and MLA/global anchors.

        32 mixer blocks, each followed by LatentMoE:
        * 22 GDN2 recurrent mixers
        * 8 GQA sliding-window attention mixers for exact 2K local recall
        * 2 MLA/global anchors, intended to become DSA/IndexShare anchors once
          that sparse-retrieval attention path is implemented.
        """
        base = cls.parallax_105b_inference_target()
        mixers = [
            "R",
            "R",
            "W",
            "R",
            "R",
            "*",
            "R",
            "W",
            "R",
            "R",
            "W",
            "R",
            "R",
            "W",
            "R",
            "R",
            "R",
            "W",
            "R",
            "R",
            "W",
            "R",
            "*",
            "R",
            "R",
            "W",
            "R",
            "R",
            "W",
            "R",
            "R",
            "R",
        ]
        return replace(
            base,
            hybrid_override_pattern="".join(f"{m}E" for m in mixers),
            sliding_window_size=2048,
            sliding_attention_type="gqa",
            global_attention_type="mla",
            use_mamba3=False,
            mamba3_mimo=False,
            mamba3_mimo_pattern=None,
            gdn2_n_heads=32,
            gdn2_head_dim=128,
            gdn2_chunk_size=64,
        )

    @classmethod
    def parallax_105b_gdn2_hca_50_25_25(cls) -> MeshModelConfig:
        """105B target with 50% GDN2, 25% stochastic/local SWA, 25% DSV4 HCA.

        32 mixer blocks, each followed by LatentMoE:
        * 16 GDN2 recurrent mixers
        * 8 GQA sliding-window attention mixers
        * 8 DeepSeek-V4-style heavily compressed attention mixers
        """
        base = cls.parallax_105b_inference_target()
        mixers = list("RWR*") * 8
        return replace(
            base,
            hybrid_override_pattern="".join(f"{m}E" for m in mixers),
            sliding_window_size=2048,
            sliding_attention_type="gqa",
            global_attention_type="hca",
            global_attention_rope=True,
            hca_compress_ratio=128,
            hca_local_window_size=128,
            hca_q_lora_rank=1024,
            hca_o_lora_rank=1024,
            hca_o_groups=8,
            hca_rope_head_dim=64,
            hca_use_tilelang=True,
            use_mhc=False,
            mhc_init_mode="deepseek",
            use_mamba3=False,
            mamba3_mimo=False,
            mamba3_mimo_pattern=None,
            gdn2_n_heads=32,
            gdn2_head_dim=128,
            gdn2_chunk_size=64,
        )

    @classmethod
    def colossal_transformer(cls) -> MeshModelConfig:
        """~393B total params, ~8B active. 64 layers: 32A+32E, 128 experts, top-2.

        Ultra-sparse MoE (Qwen3-80B-A3B style): 128 experts × top-2 routing.
        The composer trains only the backbone (~6.5B active params including
        2 shared experts); the vast majority of expert weights (386B) are
        trained by the Mesh worker fleet. This is the Mesh showcase config:
        a huge model where the composer does very little weight training.

        Designed for 8x B300 (275GB each) with Expert Parallelism (16 experts/GPU)
        and FSDP backbone sharding. FP8 E4M3 expert storage halves memory.
        Uses Llama 3 tokenizer (128K vocab).
        """
        return cls(
            d_model=4096,
            vocab_size=128256,
            hybrid_override_pattern="*E" * 32,  # 32A+32E = 64 layers
            d_state=128,
            expand=2,
            headdim=128,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            max_seq_len=2048,
            n_routed_experts=128,
            num_experts_per_tok=2,  # Ultra-sparse: only 2 of 128 active
            moe_intermediate_size=12288,
            n_shared_experts=2,
            shared_expert_intermediate_size=4096,
            routed_scaling_factor=1.0,
        )

    # ── minGRU backbone variants ────────────────────────────────────────────

    @classmethod
    def tiny_mingru(cls) -> MeshModelConfig:
        """TINY with minGRU backbone. ~29M params, 9 layers: 5G+4E."""
        return replace(cls.tiny(), hybrid_override_pattern="GEGEGEGEG")

    @classmethod
    def small_mingru(cls) -> MeshModelConfig:
        """SMALL with minGRU backbone. ~108M params, 18 layers: 10G+8E."""
        return replace(cls.small(), hybrid_override_pattern="GEGEGGEGEGEGEGGEG")

    @classmethod
    def medium_mingru(cls) -> MeshModelConfig:
        """MEDIUM with minGRU backbone. ~1.05B total, 28 layers: 16G+12E."""
        return replace(cls.medium(), hybrid_override_pattern="GEGE" * 4 + "GEGEGEGE" + "GEGE" * 2)

    # ── Ternary expert variants ───────────────────────────────────────────

    @classmethod
    def tiny_ternary(cls) -> MeshModelConfig:
        """TINY with ternary {-1,0,1} experts. Same architecture, STE training."""
        return replace(cls.tiny_transformer(), expert_ternary=True)

    @classmethod
    def small_ternary(cls) -> MeshModelConfig:
        """SMALL transformer with ternary experts."""
        return replace(cls.small_transformer(), expert_ternary=True)

    @classmethod
    def small_ternary_wide(cls) -> MeshModelConfig:
        """SMALL transformer with more ternary experts to compensate capacity.
        24 experts (vs 16), top-4, smaller intermediate to match param count."""
        return replace(
            cls.small_transformer(),
            expert_ternary=True,
            n_routed_experts=24,
            moe_intermediate_size=384,
            n_shared_experts=1,
        )

    # ── Ablation configs: architecture search for shared expert alternatives ──

    @classmethod
    def small_ternary_latent(cls) -> MeshModelConfig:
        """Arm 2: small_ternary + LatentMoE (latent_dim=256).
        Prerequisite: validates LatentMoE works before fine-grained experiments.
        Active params ~76M vs baseline 81M (experts now 256→512→256 in latent space)."""
        return replace(cls.small_ternary(), moe_latent_dim=256)

    @classmethod
    def small_ternary_fg64(cls) -> MeshModelConfig:
        """Arm 3: 1 small shared + 64 fine-grained routed + LatentMoE.
        DeepSeek-V3-style: fine-grained routed experts + minimal shared path.
        64 experts (top-8) in latent space, active ~80M vs baseline 81M.
        1 shared expert (d_model space, intermediate=512) for baseline computation."""
        return replace(
            cls.small_ternary(),
            n_routed_experts=64,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            n_shared_experts=1,
            shared_expert_intermediate_size=512,
            moe_latent_dim=256,
        )

    @classmethod
    def small_ternary_fg64_2s(cls) -> MeshModelConfig:
        """Arm 3b: 2 small shared + 64 fine-grained routed + LatentMoE.
        Same as fg64 but with 2 shared experts (current count).
        Separates '1 shared is too few' from 'architecture is wrong'."""
        return replace(
            cls.small_ternary_fg64(),
            n_shared_experts=2,
        )

    @classmethod
    def small_ternary_fg64_noshared(cls) -> MeshModelConfig:
        """Arm 4: 0 shared + 64 fine-grained routed + unified LatentMoE.
        Latent projections serve as shared representational bottleneck.
        No explicit shared experts. Active ~76M vs baseline 81M.
        Default latent_dim=256. Sweep {128, 192, 256} to separate hypothesis from bottleneck."""
        return replace(
            cls.small_ternary(),
            n_routed_experts=64,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            n_shared_experts=0,
            moe_latent_dim=256,
        )

    @classmethod
    def small_ternary_fg64_noshared_swiglu(cls) -> MeshModelConfig:
        """SwiGLU activation ablation of small_ternary_fg64_noshared.
        3-matrix experts (gate+up+down) vs 2-matrix relu². ~50% more expert params.
        Tests whether SwiGLU's higher capacity outweighs proxy-friendliness of relu²."""
        return replace(
            cls.small_ternary_fg64_noshared(),
            expert_activation="swiglu",
        )

    @classmethod
    def small_ternary_fg64_noshared_lat128(cls) -> MeshModelConfig:
        """SMALL LatentMoE with latent_dim=128 (d_model/4). For latent-dim sweep.
        Same arch as small_ternary_fg64_noshared but tighter bottleneck."""
        return replace(
            cls.small_ternary_fg64_noshared(),
            moe_latent_dim=128,
        )

    @classmethod
    def small_ternary_fg64_noshared_lat64(cls) -> MeshModelConfig:
        """SMALL LatentMoE with latent_dim=64 (d_model/8). For latent-dim sweep.
        Maximum compression — proxy should have smallest error if mechanism is correct."""
        return replace(
            cls.small_ternary_fg64_noshared(),
            moe_latent_dim=64,
        )

    @classmethod
    def small_mingru_ternary(cls) -> MeshModelConfig:
        """SMALL minGRU backbone + ternary experts. The full Mesh v2 vision."""
        return replace(cls.small_mingru(), expert_ternary=True)

    @classmethod
    def medium_ternary(cls) -> MeshModelConfig:
        """MEDIUM transformer with ternary experts. ~1.05B total."""
        return replace(cls.medium_transformer(), expert_ternary=True)

    @classmethod
    def medium_ternary_latent(cls) -> MeshModelConfig:
        """MEDIUM transformer with ternary experts + LatentMoE (latent_dim=512, d/2)."""
        return replace(cls.medium_transformer(), expert_ternary=True, moe_latent_dim=512)

    @classmethod
    def small_ternary_n3(cls) -> MeshModelConfig:
        """SMALL Nemotron-3 style: 128 fine-grained routed + LatentMoE, no shared.
        Param-matched to small_ternary (~125M). 128e top-8, inter=128, lat=256.
        ~120M total, ~65M active."""
        return replace(
            cls.small_ternary(),
            n_routed_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=128,
            n_shared_experts=0,
            moe_latent_dim=256,
        )

    @classmethod
    def small_float_fg64_noshared(cls) -> MeshModelConfig:
        """SMALL LatentMoE with float experts (paper baseline).
        Same architecture as small_ternary_fg64_noshared but fp32/bf16 experts.
        64e top-8, inter=512, lat=256, no shared. ~179M total."""
        return replace(
            cls.small_ternary_fg64_noshared(),
            expert_ternary=False,
        )

    @classmethod
    def medium_float_fg64_noshared(cls) -> MeshModelConfig:
        """MEDIUM LatentMoE with float experts (paper baseline).
        Same architecture as medium_ternary_fg64_noshared but fp32/bf16 experts.
        128e top-8, inter=512, lat=512, no shared. ~972M total."""
        return replace(
            cls.medium_ternary_fg64_noshared(),
            expert_ternary=False,
        )

    @classmethod
    def large_float_fg128_noshared(cls) -> MeshModelConfig:
        """LARGE LatentMoE with float experts (paper baseline).
        d=1536, 128e top-8, inter=768, lat=768, no shared. ~2.7B total.
        32 layers (16A+16E). All-attention backbone."""
        return cls(
            d_model=1536,
            vocab_size=50304,
            hybrid_override_pattern="*E" * 16,  # 16A+16E = 32 layers
            d_state=128,
            expand=2,
            headdim=64,
            n_q_heads=24,
            n_kv_heads=8,
            head_dim=64,
            max_seq_len=2048,
            n_routed_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=768,
            n_shared_experts=0,
            moe_latent_dim=768,
            expert_ternary=False,
            routed_scaling_factor=1.0,
        )

    @classmethod
    def large_ternary_fg128_noshared(cls) -> MeshModelConfig:
        """LARGE LatentMoE with ternary experts (paper experiment).
        d=1536, 128e top-8, inter=768, lat=768, no shared. ~2.7B total.
        32 layers (16A+16E). All-attention backbone."""
        return replace(
            cls.large_float_fg128_noshared(),
            expert_ternary=True,
        )

    @classmethod
    def small_ternary_fg64_noshared_nolat(cls) -> MeshModelConfig:
        """SMALL non-LatentMoE control: 64 fine-grained routed, no shared, no latent.
        Experts operate in d_model space directly. inter=256 to match active params
        of small_ternary_fg64_noshared (~76M active). For isolating LatentMoE proxy effects."""
        return replace(
            cls.small_ternary(),
            n_routed_experts=64,
            num_experts_per_tok=8,
            moe_intermediate_size=256,
            n_shared_experts=0,
            moe_latent_dim=None,
        )

    @classmethod
    def small_float_fg64_noshared_nolat(cls) -> MeshModelConfig:
        """SMALL non-LatentMoE control with float experts: 64 fine-grained routed, no shared, no latent.
        Experts operate in d_model space directly. inter=256 to match active params.
        For isolating LatentMoE proxy effects with float experts."""
        return replace(
            cls.small_ternary_fg64_noshared_nolat(),
            expert_ternary=False,
        )

    @classmethod
    def medium_ternary_fg64_noshared_nolat(cls) -> MeshModelConfig:
        """MEDIUM non-LatentMoE control: 128 fine-grained routed, no shared, no latent.
        Experts operate in d_model=1024 space directly. inter=320 to match ACTIVE params
        of medium_ternary_fg64_noshared (accounts for latent projection cost).
        Active per MoE layer: 8*2*1024*320 = 5,242,880 ≈ latent version's
        8*2*512*512 + 2*1024*512 = 5,242,880. For isolating LatentMoE effects."""
        return replace(
            cls.medium_ternary_fg64_noshared(),
            moe_intermediate_size=320,
            moe_latent_dim=None,
        )

    @classmethod
    def large_ternary_fg128_noshared_nolat(cls) -> MeshModelConfig:
        """LARGE non-LatentMoE control: 128 fine-grained routed, no shared, no latent.
        Experts operate in d_model=1536 space directly. inter=480 to match ACTIVE params
        of large_ternary_fg128_noshared (accounts for latent projection cost).
        Active per MoE layer: 8*2*1536*480 = 11,796,480 ≈ latent version's
        8*2*768*768 + 2*1536*768 = 11,796,480. For isolating LatentMoE effects."""
        return replace(
            cls.large_ternary_fg128_noshared(),
            moe_intermediate_size=480,
            moe_latent_dim=None,
        )

    @classmethod
    def medium_ternary_fg64_noshared(cls) -> MeshModelConfig:
        """MEDIUM Nemotron-3 Super style: 128 fine-grained routed + LatentMoE, no shared.
        Matches Nemotron-3 proportions: 4.3% expert activation ratio (top-8/128).
        Latent projections serve as shared bottleneck. ~972M total, ~217M active."""
        return replace(
            cls.medium_transformer(),
            expert_ternary=True,
            n_routed_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            n_shared_experts=0,
            moe_latent_dim=512,
        )

    @classmethod
    def medium_ternary_wide(cls) -> MeshModelConfig:
        """MEDIUM transformer with more ternary experts. 48 experts, top-4."""
        return replace(
            cls.medium_transformer(),
            expert_ternary=True,
            n_routed_experts=48,
            moe_intermediate_size=768,
            n_shared_experts=1,
        )

    @classmethod
    def medium_mingru_ternary(cls) -> MeshModelConfig:
        """MEDIUM minGRU backbone + ternary experts. Full vision at 1B scale."""
        return replace(cls.medium_mingru(), expert_ternary=True)

    @property
    def n_layers(self) -> int:
        return len(self.hybrid_override_pattern)

    @property
    def n_mamba_layers(self) -> int:
        return self.hybrid_override_pattern.count("M")

    @property
    def n_gdn2_layers(self) -> int:
        return self.hybrid_override_pattern.count("R")

    @property
    def n_m2rnn_layers(self) -> int:
        return self.hybrid_override_pattern.count("N")

    @property
    def resolved_mamba3_mimo_pattern(self) -> str:
        """Per-Mamba-layer modes after applying the global default."""
        n_mamba = self.n_mamba_layers
        if self.mamba3_mimo_pattern is None:
            if not self.use_mamba3:
                return "2" * n_mamba
            return ("M" if self.mamba3_mimo else "S") * n_mamba
        pattern = self.mamba3_mimo_pattern.upper()
        if len(pattern) != n_mamba:
            raise ValueError(
                f"mamba3_mimo_pattern length {len(pattern)} must match n_mamba_layers {n_mamba}"
            )
        unknown = sorted(set(pattern) - {"2", "S", "M"})
        if unknown:
            raise ValueError(f"Unknown mamba3_mimo_pattern symbols {unknown}; use 2, S, or M")
        return pattern

    def mamba_layer_mode(self, mamba_ordinal: int) -> str:
        """Return 2/S/M for the Nth Mamba slot."""
        if mamba_ordinal < 0 or mamba_ordinal >= self.n_mamba_layers:
            raise IndexError(
                f"mamba_ordinal {mamba_ordinal} out of range for {self.n_mamba_layers} Mamba layers"
            )
        return self.resolved_mamba3_mimo_pattern[mamba_ordinal]

    def mamba3_is_mimo_layer(self, mamba_ordinal: int) -> bool:
        """Return whether the Nth Mamba layer should use Mamba-3 MIMO."""
        return self.mamba_layer_mode(mamba_ordinal) == "M"

    def mamba3_chunk_size_for_layer(self, mamba_ordinal: int) -> int:
        """Use the MIMO chunk size only for MIMO; SISO gets the larger fast chunk."""
        return (
            self.mamba3_chunk_size
            if self.mamba3_is_mimo_layer(mamba_ordinal)
            else self.mamba3_siso_chunk_size
        )

    @property
    def n_attention_layers(self) -> int:
        return self.hybrid_override_pattern.count("*") + self.hybrid_override_pattern.count("W")

    @property
    def n_global_attention_layers(self) -> int:
        return self.hybrid_override_pattern.count("*")

    @property
    def n_sliding_attention_layers(self) -> int:
        return self.hybrid_override_pattern.count("W")

    @property
    def n_moe_layers(self) -> int:
        return self.hybrid_override_pattern.count("E")

    @property
    def n_dense_ffn_layers(self) -> int:
        return self.hybrid_override_pattern.count("D")

    def resolved_adaptive_loop_layers(self) -> dict[int, int]:
        """Return selected layer indices mapped to total application depth.

        The loop is intentionally model-level rather than encoded in the pattern:
        it reuses resident weights for a fixed number of extra applications, so
        parameter counts stay unchanged while active compute increases.
        """
        depth = int(self.adaptive_loop_depth)
        if depth <= 1:
            return {}

        n_layers = self.n_layers
        if self.adaptive_loop_positions:
            raw_positions = [
                int(item.strip())
                for item in self.adaptive_loop_positions.split(",")
                if item.strip()
            ]
            positions: list[int] = []
            for pos in raw_positions:
                if pos < 0 or pos >= n_layers:
                    raise ValueError(
                        f"adaptive_loop position {pos} outside layer range [0, {n_layers})"
                    )
                if pos not in positions:
                    positions.append(pos)
        else:
            count = max(0, int(self.adaptive_loop_count))
            if count <= 0:
                return {}
            eligible = set(self.adaptive_loop_after)
            candidates = [
                idx for idx, char in enumerate(self.hybrid_override_pattern) if char in eligible
            ]
            positions = candidates[-count:]

        if not positions:
            return {}
        return {idx: depth for idx in positions}

    def resolved_adaptive_loop_blocks(self) -> list[tuple[tuple[int, ...], int]]:
        """Return contiguous layer blocks to repeat as a sequence.

        This models loop islands such as ``(R,D,R,D)^4``.  It is intentionally
        separate from ``resolved_adaptive_loop_layers`` because repeating each
        layer in place, ``R^4,D^4,...``, is not equivalent to looping a block.
        """
        depth = int(self.adaptive_loop_block_depth)
        if depth <= 1 or not self.adaptive_loop_block_positions:
            return []

        n_layers = self.n_layers
        blocks: list[tuple[tuple[int, ...], int]] = []
        seen: set[int] = set()
        for raw_block in self.adaptive_loop_block_positions.split(";"):
            positions = tuple(int(item.strip()) for item in raw_block.split(",") if item.strip())
            if not positions:
                continue
            if tuple(sorted(positions)) != positions:
                raise ValueError(f"adaptive_loop_block positions must be sorted, got {positions}")
            if positions != tuple(range(positions[0], positions[-1] + 1)):
                raise ValueError(
                    "adaptive_loop_block positions must be contiguous layer indices, "
                    f"got {positions}"
                )
            for pos in positions:
                if pos < 0 or pos >= n_layers:
                    raise ValueError(
                        f"adaptive_loop_block position {pos} outside layer range [0, {n_layers})"
                    )
                if pos in seen:
                    raise ValueError(
                        f"adaptive_loop_block position {pos} appears in multiple blocks"
                    )
                seen.add(pos)
            blocks.append((positions, depth))
        return blocks

    @property
    def effective_shared_intermediate_size(self) -> int:
        return self.shared_expert_intermediate_size or self.moe_intermediate_size

    def count_params(self, *, gdn2_backend: str = "fast") -> dict[str, int]:
        """Estimate parameter counts by subsystem.

        Returns dict with keys: embed, mamba, attention, moe_routed,
        moe_shared, moe_family_core, moe_router, lm_head, head_scalar,
        final_norm, block_attn_res, total, active.

        ``gdn2_backend``: ``fast`` (default) counts the pinned NVIDIA
        GatedDeltaNet2 layer the production boxes instantiate, including the
        wrapper pre-norm, per-head ``A_log``, per-channel ``dt_bias``, and the
        output-gate bias; ``reference`` counts the pure-torch reference layer
        (7 d x d projections + 3 biases + norm) a meta/CPU census builds, so
        the estimate can be checked against
        ``sum(p.numel() for p in MeshModel(cfg).parameters())`` exactly.
        A tied head (``tie_word_embeddings``) contributes no separate
        ``lm_head`` parameters; the learnable output scalar counts 1.
        """
        d = self.d_model
        if gdn2_backend not in ("fast", "reference"):
            raise ValueError(f"unknown gdn2_backend={gdn2_backend!r}")

        # Embedding; the LM head is a separate matrix only when untied.
        embed = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d
        head_scalar = 1 if getattr(self, "logit_scale_learnable", False) else 0
        final_norm = d
        # Block attention residual controls: one (norm d + proj d) pair per
        # layer plus the head pair (mesh/model/hybrid.py block_attn_res).
        block_attn_res = (
            (len(self.hybrid_override_pattern) + 1) * 2 * d if self.use_block_attn_res else 0
        )

        # Mamba-2: each layer has in_proj (d, expand*d*2) + out_proj (expand*d, d)
        # plus conv1d, dt, A, D params. Approximate:
        d_inner = d * self.expand
        # in_proj projects to (2 * d_inner + 2 * d_state + headdim)
        mamba_in = d * (2 * d_inner + 2 * self.d_state + self.headdim)
        mamba_out = d_inner * d
        # conv1d: d_inner * conv_width (typically 4)
        mamba_conv = d_inner * 4
        # dt, A, D: relatively small
        mamba_misc = d_inner * 3
        mamba_per_layer = mamba_in + mamba_out + mamba_conv + mamba_misc
        # norm params
        mamba_per_layer += d  # RMSNorm weight
        mamba_total = mamba_per_layer * self.n_mamba_layers

        def _gdn2_params(width: int, n_heads: int, head_dim: int) -> int:
            # Pinned NVIDIA GatedDeltaNet2 (expand_v=1, num_v_heads=num_heads,
            # conv_size=4, conv_bias=False) plus the wrapper pre-norm in
            # mesh/model/gdn2.py. A_log is one value per head, dt_bias is one
            # per key channel, and g_proj's second linear has a value-dim bias.
            key_dim = n_heads * head_dim
            value_dim = key_dim
            head_v_dim = head_dim
            return (
                width                        # wrapper pre-norm
                + width * key_dim            # q_proj
                + width * key_dim            # k_proj
                + width * value_dim          # v_proj
                + 4 * key_dim                # q_conv1d
                + 4 * key_dim                # k_conv1d
                + 4 * value_dim              # v_conv1d
                + width * head_v_dim         # f_proj[0]
                + head_v_dim * key_dim       # f_proj[1]
                + width * key_dim            # b_proj
                + width * value_dim          # w_proj
                + n_heads                    # A_log, one per head
                + key_dim                    # dt_bias
                + width * head_v_dim         # g_proj[0]
                + head_v_dim * value_dim     # g_proj[1].weight
                + value_dim                  # g_proj[1].bias
                + head_v_dim                 # o_norm
                + value_dim * width          # o_proj
            )

        # GDN2: q/k/v, decay, erase, write, gate, output, short convs, norms.
        gdn_heads = self.gdn2_n_heads or self.n_q_heads
        gdn_head_dim = self.gdn2_head_dim or self.head_dim
        gdn2_per_layer = _gdn2_params(d, gdn_heads, gdn_head_dim)
        if gdn2_backend == "reference":
            # mesh/model/gdn2.py reference layer: q/k/v/decay/erase/write/out
            # projections d x d, decay/erase/write biases, pre-norm.
            gdn2_per_layer = 7 * d * d + 4 * d
        if self.recurrent_backend == "eda":
            C = gdn_heads * gdn_head_dim
            r = self.eda_decay_rank or 16
            # Wrapper norm, q/k/v/o, convs, erase/decay factors, scalar b/c,
            # output gate factors+bias, per-head A, channel dt, head o_norm.
            gdn2_per_layer = (d + 4*d*C + 12*C
                + gdn_heads*(self.eda_erase_rank+r)*(d+C) + 2*(d+1)*gdn_heads
                + gdn_head_dim*(d+C) + C + gdn_heads + C + gdn_head_dim)
        gdn2_total = gdn2_per_layer * self.n_gdn2_layers

        m2_heads = self.m2rnn_num_heads or max(1, d // self.m2rnn_value_head_dim)
        # Paper-style M2RNN wrapper: q/k/v/f/g input projection, transition
        # state_weight, optional residual D, output projection, conv, and norms.
        m2_q = self.m2rnn_key_head_dim
        m2_k = self.m2rnn_key_head_dim
        m2_v = m2_heads * self.m2rnn_value_head_dim
        m2_f = m2_heads
        m2_g = m2_v
        m2_input = d * (m2_q + m2_k + m2_v + m2_f + m2_g)
        m2_state = m2_heads * self.m2rnn_value_head_dim * self.m2rnn_value_head_dim
        m2_out = m2_v * d
        m2_conv = (m2_q + m2_k + m2_v) * max(0, self.m2rnn_kernel_size)
        m2_misc = d + m2_heads * self.m2rnn_value_head_dim + 2 * m2_heads + m2_v
        m2rnn_per_layer = m2_input + m2_state + m2_out + m2_conv + m2_misc
        m2rnn_total = m2rnn_per_layer * self.n_m2rnn_layers

        # Attention: Q, K, V, O projections + RMSNorm.
        q_proj = d * (self.n_q_heads * self.head_dim)
        k_proj = d * (self.n_kv_heads * self.head_dim)
        v_proj = d * (self.n_kv_heads * self.head_dim)
        o_proj = (self.n_q_heads * self.head_dim) * d
        gqa_attn_per_layer = q_proj + k_proj + v_proj + o_proj + d  # +d for norm
        kv_latent = self.mla_kv_latent_dim or max(1, self.n_kv_heads * self.head_dim // 2)
        mla_attn_per_layer = (
            q_proj
            + d * kv_latent
            + kv_latent * (self.n_kv_heads * self.head_dim)
            + kv_latent * (self.n_kv_heads * self.head_dim)
            + o_proj
            + d
        )
        hca_q_rank = self.hca_q_lora_rank or max(1, d // 4)
        hca_o_groups = max(1, self.hca_o_groups)
        hca_o_rank = self.hca_o_lora_rank or max(1, d // hca_o_groups)
        hca_compress = max(1, self.hca_compress_ratio)
        hca_q = (
            self.n_q_heads
            + d * hca_q_rank
            + hca_q_rank
            + hca_q_rank * (self.n_q_heads * self.head_dim)
        )
        hca_raw_kv = d * self.head_dim + self.head_dim
        hca_compress_kv = d * self.head_dim + d * self.head_dim + self.head_dim
        hca_ape = hca_compress * self.head_dim
        hca_o = (
            hca_o_groups * hca_o_rank * ((self.n_q_heads // hca_o_groups) * self.head_dim)
            + (hca_o_groups * hca_o_rank) * d
        )
        hca_attn_per_layer = hca_q + hca_raw_kv + hca_compress_kv + hca_ape + hca_o + d
        csa_compress = max(1, self.csa_compress_ratio)
        csa_index_heads = max(1, self.csa_index_n_heads)
        csa_index_dim = max(1, self.csa_index_head_dim)
        csa_compress_kv = d * (2 * self.head_dim) + d * (2 * self.head_dim)
        csa_ape = csa_compress * (2 * self.head_dim)
        csa_index = (
            d * (2 * csa_index_dim)
            + d * (2 * csa_index_dim)
            + csa_compress * (2 * csa_index_dim)
            + csa_index_dim
            + hca_q_rank * (csa_index_heads * csa_index_dim)
            + d * csa_index_heads
        )
        csa_attn_per_layer = hca_q + hca_raw_kv + csa_compress_kv + csa_ape + csa_index + hca_o + d
        msa_dim = max(1, self.msa_head_dim)
        msa_index_rank = max(1, self.msa_index_rank or d // 4)
        msa_latent = self.msa_kv_latent_dim
        if msa_latent:
            msa_kv_per_layer = (
                d * msa_latent + msa_latent + 2 * msa_latent * (self.n_kv_heads * msa_dim)
            )
        else:
            msa_kv_per_layer = 2 * d * (self.n_kv_heads * msa_dim)
        msa_attn_per_layer = (
            d * (self.n_q_heads * msa_dim)
            + msa_kv_per_layer
            + (self.n_q_heads * msa_dim) * d
            + d * msa_index_rank
            + msa_index_rank * (self.n_kv_heads * msa_dim)
            + d * msa_index_rank
            + msa_index_rank * msa_dim
            + d
        )
        sliding_attn_per_layer = (
            mla_attn_per_layer if self.sliding_attention_type == "mla" else gqa_attn_per_layer
        )
        sliding_attn_total = sliding_attn_per_layer * self.n_sliding_attention_layers
        if self.global_attention_type == "mla":
            global_attn_total = mla_attn_per_layer * self.n_global_attention_layers
        elif self.global_attention_type == "hca":
            global_attn_total = hca_attn_per_layer * self.n_global_attention_layers
        elif self.global_attention_type == "csa":
            global_attn_total = csa_attn_per_layer * self.n_global_attention_layers
        elif self.global_attention_type == "msa":
            global_attn_total = msa_attn_per_layer * self.n_global_attention_layers
        else:
            global_attn_total = gqa_attn_per_layer * self.n_global_attention_layers
        attn_total = sliding_attn_total + global_attn_total

        # MoE: each layer has router + routed experts + shared expert(s) + RMSNorm.
        # SwiGLU has 3 matrices (gate + up + down) vs relu²'s 2 (up + down).
        n_expert_matrices = 3 if self.expert_activation == "swiglu" else 2
        latent = self.moe_latent_dim
        router_input_dim = (
            d
            if self.moe_router_input_source == "prelatent"
            else (latent if latent is not None else d)
        )
        if self.moe_router_type == "factorized_linear":
            routing_dim = self.moe_router_dim or router_input_dim
            router_per_layer = (
                routing_dim
                * (
                    router_input_dim
                    + self.n_routed_experts * self.moe_router_prototypes_per_expert
                )
                + self.n_routed_experts
            )
        else:
            router_per_layer = (
                router_input_dim * self.n_routed_experts + self.n_routed_experts
            )
        if latent is not None:
            # LatentMoE: experts work in latent space, projections per layer.
            expert_params = n_expert_matrices * latent * self.moe_intermediate_size
            latent_proj_per_layer = 2 * d * latent  # down + up projections
        else:
            expert_params = n_expert_matrices * d * self.moe_intermediate_size
            latent_proj_per_layer = 0

        # Shared experts: always relu² (full-precision, not ternary/swiglu).
        shared_latent = self.shared_latent_dim
        if self.shared_expert_use_routed_latent and self.n_shared_experts > 0:
            if latent is None:
                raise ValueError(
                    "shared_expert_use_routed_latent requires moe_latent_dim"
                )
            if shared_latent is not None:
                raise ValueError(
                    "shared_expert_use_routed_latent and shared_latent_dim are mutually exclusive"
                )
            shared_expert_params = (
                2 * latent * self.effective_shared_intermediate_size
            )
            shared_latent_proj = 0
        elif shared_latent is not None and self.n_shared_experts > 0:
            shared_expert_params = 2 * shared_latent * self.effective_shared_intermediate_size
            shared_latent_proj = 2 * d * shared_latent  # down + up projections
        else:
            shared_expert_params = 2 * d * self.effective_shared_intermediate_size
            shared_latent_proj = 0
        family_core_width = int(self.expert_family_core_intermediate_size)
        family_core_lanes = int(self.expert_family_core_lanes)
        if family_core_width > 0:
            if family_core_lanes <= 0:
                raise ValueError(
                    "expert_family_core_lanes must be positive when family cores are enabled"
                )
            if self.n_routed_experts % family_core_lanes != 0:
                raise ValueError(
                    "expert_family_core_lanes must divide n_routed_experts "
                    f"({family_core_lanes} !| {self.n_routed_experts})"
                )
            if not 0.0 < float(self.expert_family_core_gamma) < 1.0:
                raise ValueError(
                    "expert_family_core_gamma must be in (0, 1) when family cores are enabled"
                )
            family_core_count = self.n_routed_experts // family_core_lanes
            family_core_input = latent if latent is not None else d
            family_core_params = (
                n_expert_matrices * family_core_input * family_core_width
            )
        else:
            family_core_count = 0
            family_core_params = 0
        routed_per_layer = self.n_routed_experts * expert_params
        shared_per_layer = self.n_shared_experts * shared_expert_params + shared_latent_proj
        family_core_per_layer = family_core_count * family_core_params
        moe_norm = d  # RMSNorm
        moe_router_total = router_per_layer * self.n_moe_layers
        moe_routed_total = routed_per_layer * self.n_moe_layers
        moe_shared_total = shared_per_layer * self.n_moe_layers
        moe_family_core_total = family_core_per_layer * self.n_moe_layers
        moe_norm_total = moe_norm * self.n_moe_layers
        moe_latent_total = latent_proj_per_layer * self.n_moe_layers
        if latent is not None and self.latent_shared_mixer == "gdn2":
            latent_head_dim = self.latent_shared_gdn2_head_dim
            latent_heads = max(1, latent // latent_head_dim)
            latent_shared_mixer_per_layer = _gdn2_params(latent, latent_heads, latent_head_dim) + 1
            moe_latent_shared_mixer_total = latent_shared_mixer_per_layer * self.n_moe_layers
        else:
            moe_latent_shared_mixer_total = 0

        atlas_memory_dim = self.atlas_memory_dim or max(1, d // 4)
        if self.atlas_memory_positions:
            atlas_memory_count = len(
                [p for p in self.atlas_memory_positions.split(",") if p.strip()]
            )
        else:
            atlas_memory_count = max(0, self.atlas_memory_count)
        atlas_memory_per_layer = (
            d
            + d * atlas_memory_dim
            + d
            + 1
            + d * atlas_memory_dim
            + 2 * atlas_memory_dim * atlas_memory_dim
            + atlas_memory_dim * d
            + 1
        )
        atlas_memory_total = atlas_memory_per_layer * atlas_memory_count

        dense_ffn_intermediate = self.dense_intermediate_size or (4 * d)
        dense_ffn_mats = 3 if self.dense_activation == "swiglu" else 2
        dense_ffn_per_layer = dense_ffn_mats * d * dense_ffn_intermediate + d
        dense_ffn_total = dense_ffn_per_layer * self.n_dense_ffn_layers

        # MTP heads: norm (d) + proj (2*d -> d). lm_head is shared.
        # With shared weights (GLM-5/Nemotron), all heads reuse one proj+norm.
        if self.mtp_n_heads > 0:
            mtp_per_head = d + 2 * d * d  # RMSNorm weight + proj weight
            n_unique = 1 if self.mtp_shared_weights else self.mtp_n_heads
            mtp_total = n_unique * mtp_per_head
        else:
            mtp_total = 0

        total = (
            embed
            + lm_head
            + head_scalar
            + final_norm
            + block_attn_res
            + mamba_total
            + gdn2_total
            + m2rnn_total
            + attn_total
            + moe_router_total
            + moe_routed_total
            + moe_shared_total
            + moe_family_core_total
            + moe_norm_total
            + moe_latent_total
            + moe_latent_shared_mixer_total
            + atlas_memory_total
            + dense_ffn_total
            + mtp_total
        )

        # Active params: replace routed total with only active experts.
        active_expert_params = self.num_experts_per_tok * expert_params
        active_routed_total = active_expert_params * self.n_moe_layers
        active_family_core_total = (
            min(self.num_experts_per_tok, family_core_count)
            * family_core_params
            * self.n_moe_layers
        )
        active = (
            embed
            + lm_head
            + head_scalar
            + final_norm
            + block_attn_res
            + mamba_total
            + gdn2_total
            + m2rnn_total
            + attn_total
            + moe_router_total
            + active_routed_total
            + moe_shared_total
            + active_family_core_total
            + moe_norm_total
            + moe_latent_total
            + moe_latent_shared_mixer_total
            + atlas_memory_total
            + dense_ffn_total
            + mtp_total
        )

        loop_compute_equiv = active
        loop_layers = self.resolved_adaptive_loop_layers()
        if loop_layers:
            per_layer_by_char = {
                "M": mamba_per_layer,
                "R": gdn2_per_layer,
                "N": m2rnn_per_layer,
                "W": sliding_attn_per_layer,
                "*": (
                    mla_attn_per_layer
                    if self.global_attention_type == "mla"
                    else hca_attn_per_layer
                    if self.global_attention_type == "hca"
                    else csa_attn_per_layer
                    if self.global_attention_type == "csa"
                    else gqa_attn_per_layer
                ),
                "D": dense_ffn_per_layer,
            }
            for layer_idx, depth in loop_layers.items():
                char = self.hybrid_override_pattern[layer_idx]
                loop_compute_equiv += max(0, int(depth) - 1) * per_layer_by_char.get(char, 0)
        loop_blocks = self.resolved_adaptive_loop_blocks()
        if loop_blocks:
            per_layer_by_char = {
                "M": mamba_per_layer,
                "R": gdn2_per_layer,
                "N": m2rnn_per_layer,
                "W": sliding_attn_per_layer,
                "*": (
                    mla_attn_per_layer
                    if self.global_attention_type == "mla"
                    else hca_attn_per_layer
                    if self.global_attention_type == "hca"
                    else csa_attn_per_layer
                    if self.global_attention_type == "csa"
                    else gqa_attn_per_layer
                ),
                "D": dense_ffn_per_layer,
            }
            for positions, depth in loop_blocks:
                block_compute = sum(
                    per_layer_by_char.get(self.hybrid_override_pattern[layer_idx], 0)
                    for layer_idx in positions
                )
                loop_compute_equiv += max(0, int(depth) - 1) * block_compute

        return {
            "embed": embed,
            "lm_head": lm_head,
            "head_scalar": head_scalar,
            "final_norm": final_norm,
            "block_attn_res": block_attn_res,
            "mamba": mamba_total,
            "gdn2": gdn2_total,
            "m2rnn": m2rnn_total,
            "attention": attn_total,
            "moe_routed": moe_routed_total,
            "moe_shared": moe_shared_total,
            "moe_family_core": moe_family_core_total,
            "moe_router": moe_router_total,
            "moe_latent": moe_latent_total,
            "moe_latent_shared_mixer": moe_latent_shared_mixer_total,
            "atlas_memory": atlas_memory_total,
            "dense_ffn": dense_ffn_total,
            "mtp": mtp_total,
            "total": total,
            "active": active,
            "active_loop_compute_equiv": loop_compute_equiv,
        }


def get_config(name: str) -> MeshModelConfig:
    """Look up a model config by name."""
    configs = {
        "tiny": MeshModelConfig.tiny,
        "small": MeshModelConfig.small,
        "medium": MeshModelConfig.medium,
        "tiny_transformer": MeshModelConfig.tiny_transformer,
        "small_transformer": MeshModelConfig.small_transformer,
        "medium_transformer": MeshModelConfig.medium_transformer,
        "medium_dense_transformer": MeshModelConfig.medium_dense_transformer,
        "large_transformer": MeshModelConfig.large_transformer,
        "large_ternary": MeshModelConfig.large_ternary,
        "large_ternary_n3_20b": MeshModelConfig.large_ternary_n3_20b,
        "parallax_50b": MeshModelConfig.parallax_50b,
        "parallax_176b": MeshModelConfig.parallax_176b,
        "parallax_pro6000_41b": MeshModelConfig.parallax_pro6000_41b,
        "parallax_pro6000_41b_mamba2": MeshModelConfig.parallax_pro6000_41b_mamba2,
        "parallax_pro6000_75b": MeshModelConfig.parallax_pro6000_75b,
        "parallax_pro6000_80b": MeshModelConfig.parallax_pro6000_80b,
        "parallax_pro6000_80b_mamba2": MeshModelConfig.parallax_pro6000_80b_mamba2,
        "parallax_pro6000_80b_mixed_mamba": MeshModelConfig.parallax_pro6000_80b_mixed_mamba,
        "parallax_pro6000_80b_mamba2_mimo": MeshModelConfig.parallax_pro6000_80b_mamba2_mimo,
        "parallax_pro6000_105b": MeshModelConfig.parallax_pro6000_105b,
        "parallax_pro6000_105b_mamba2": MeshModelConfig.parallax_pro6000_105b_mamba2,
        "parallax_pro6000_105b_mixed_mamba": MeshModelConfig.parallax_pro6000_105b_mixed_mamba,
        "parallax_pro6000_105b_mamba2_mimo": MeshModelConfig.parallax_pro6000_105b_mamba2_mimo,
        "parallax_trackh_5b_1b": MeshModelConfig.parallax_trackh_5b_1b,
        "parallax_trackh_5b_1b_gemmsat": MeshModelConfig.parallax_trackh_5b_1b_gemmsat,
        "parallax_trackh_7b8_1b_gemmsat": MeshModelConfig.parallax_trackh_7b8_1b_gemmsat,
        "parallax_trackh_8b_1b_gemmsat_v2": MeshModelConfig.parallax_trackh_8b_1b_gemmsat_v2,
        "parallax_trackh_8b_1b_gemmsat_lambda": MeshModelConfig.parallax_trackh_8b_1b_gemmsat_lambda,
        "parallax_trackh_11b_1b_gemmsat": MeshModelConfig.parallax_trackh_11b_1b_gemmsat,
        "parallax_prod_small_10b": MeshModelConfig.parallax_prod_small_10b,
        "parallax_prod_owner_cv_106b": MeshModelConfig.parallax_prod_owner_cv_106b,
        "parallax_105b_inference_target": MeshModelConfig.parallax_105b_inference_target,
        "parallax_105b_gdn2_target": MeshModelConfig.parallax_105b_gdn2_target,
        "xlarge_transformer": MeshModelConfig.xlarge_transformer,
        "xlarge_ternary": MeshModelConfig.xlarge_ternary,
        "xlarge_ternary_n3": MeshModelConfig.xlarge_ternary_n3,
        "colossal_transformer": MeshModelConfig.colossal_transformer,
        # minGRU backbone variants
        "tiny_mingru": MeshModelConfig.tiny_mingru,
        "small_mingru": MeshModelConfig.small_mingru,
        "medium_mingru": MeshModelConfig.medium_mingru,
        # Ternary expert variants
        "tiny_ternary": MeshModelConfig.tiny_ternary,
        "small_ternary": MeshModelConfig.small_ternary,
        "small_ternary_wide": MeshModelConfig.small_ternary_wide,
        "small_ternary_latent": MeshModelConfig.small_ternary_latent,
        "small_ternary_fg64": MeshModelConfig.small_ternary_fg64,
        "small_ternary_fg64_2s": MeshModelConfig.small_ternary_fg64_2s,
        "small_ternary_fg64_noshared": MeshModelConfig.small_ternary_fg64_noshared,
        "small_ternary_n3": MeshModelConfig.small_ternary_n3,
        "small_mingru_ternary": MeshModelConfig.small_mingru_ternary,
        "medium_ternary": MeshModelConfig.medium_ternary,
        "medium_ternary_latent": MeshModelConfig.medium_ternary_latent,
        "small_float_fg64_noshared": MeshModelConfig.small_float_fg64_noshared,
        "small_ternary_fg64_noshared_nolat": MeshModelConfig.small_ternary_fg64_noshared_nolat,
        "small_ternary_fg64_noshared_swiglu": MeshModelConfig.small_ternary_fg64_noshared_swiglu,
        "small_ternary_fg64_noshared_lat128": MeshModelConfig.small_ternary_fg64_noshared_lat128,
        "small_ternary_fg64_noshared_lat64": MeshModelConfig.small_ternary_fg64_noshared_lat64,
        "small_float_fg64_noshared_nolat": MeshModelConfig.small_float_fg64_noshared_nolat,
        "medium_float_fg64_noshared": MeshModelConfig.medium_float_fg64_noshared,
        "large_float_fg128_noshared": MeshModelConfig.large_float_fg128_noshared,
        "large_ternary_fg128_noshared": MeshModelConfig.large_ternary_fg128_noshared,
        "medium_ternary_fg64_noshared": MeshModelConfig.medium_ternary_fg64_noshared,
        "medium_ternary_fg64_noshared_nolat": MeshModelConfig.medium_ternary_fg64_noshared_nolat,
        "large_ternary_fg128_noshared_nolat": MeshModelConfig.large_ternary_fg128_noshared_nolat,
        "medium_ternary_wide": MeshModelConfig.medium_ternary_wide,
        "medium_mingru_ternary": MeshModelConfig.medium_mingru_ternary,
    }
    if name not in configs:
        raise ValueError(f"Unknown config: {name}. Available: {list(configs.keys())}")
    return configs[name]()
