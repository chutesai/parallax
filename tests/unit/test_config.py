"""Tests for MeshModelConfig."""

import pytest

from mesh.model.config import MeshModelConfig


class TestMeshModelConfig:
    def test_tiny_factory(self):
        cfg = MeshModelConfig.tiny()
        assert cfg.d_model == 256
        assert cfg.n_layers == 9
        assert cfg.n_mamba_layers == 4
        assert cfg.n_moe_layers == 4
        assert cfg.n_attention_layers == 1
        assert cfg.n_routed_experts == 8
        assert cfg.num_experts_per_tok == 2

    def test_small_factory(self):
        cfg = MeshModelConfig.small()
        assert cfg.d_model == 512
        assert cfg.n_layers == 18
        assert cfg.n_mamba_layers == 8
        assert cfg.n_moe_layers == 8
        assert cfg.n_attention_layers == 2
        assert cfg.n_routed_experts == 16
        assert cfg.num_experts_per_tok == 4
        assert cfg.n_shared_experts == 2

    def test_frozen(self):
        cfg = MeshModelConfig.tiny()
        with pytest.raises(AttributeError):
            cfg.d_model = 512

    def test_count_params_keys(self):
        cfg = MeshModelConfig.tiny()
        counts = cfg.count_params()
        expected_keys = {
            "embed",
            "lm_head",
            "head_scalar",  # 1 with a learnable output scalar (tied head), else 0
            "final_norm",
            "block_attn_res",  # 0 unless use_block_attn_res
            "mamba",
            "gdn2",
            "m2rnn",
            "attention",
            "moe_routed",
            "moe_shared",
            "moe_family_core",
            "moe_router",
            "moe_latent",
            "moe_latent_shared_mixer",
            "atlas_memory",
            "dense_ffn",
            "mtp",
            "total",
            "active",
            "active_loop_compute_equiv",
        }
        assert set(counts.keys()) == expected_keys

    def test_active_less_than_total(self):
        cfg = MeshModelConfig.tiny()
        counts = cfg.count_params()
        assert counts["active"] < counts["total"]

    def test_count_params_positive(self):
        cfg = MeshModelConfig.tiny()
        counts = cfg.count_params()
        for key, val in counts.items():
            if key in (
                "gdn2",
                "m2rnn",
                "moe_latent",
                "moe_latent_shared_mixer",
                "moe_family_core",
                "atlas_memory",
                "dense_ffn",
                "mtp",
                "head_scalar",  # 0 without a learnable output scalar
                "block_attn_res",  # 0 without block attention residuals
            ):
                assert val >= 0, f"{key} should be non-negative"
            else:
                assert val > 0, f"{key} should be positive"

    def test_custom_config(self):
        cfg = MeshModelConfig(
            d_model=128,
            hybrid_override_pattern="ME*",
            n_routed_experts=4,
            num_experts_per_tok=1,
        )
        assert cfg.n_layers == 3
        assert cfg.n_mamba_layers == 1
        assert cfg.n_moe_layers == 1
        assert cfg.n_attention_layers == 1

    def test_pattern_parsing(self):
        cfg = MeshModelConfig(hybrid_override_pattern="MMDD")
        assert cfg.n_mamba_layers == 2
        assert cfg.n_dense_ffn_layers == 2
        assert cfg.n_moe_layers == 0
        assert cfg.n_attention_layers == 0

    def test_dense_ffn_count_params(self):
        cfg = MeshModelConfig(
            d_model=128,
            vocab_size=1024,
            hybrid_override_pattern="D*D",
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=32,
            dense_intermediate_size=512,
        )
        counts = cfg.count_params()
        assert cfg.n_dense_ffn_layers == 2
        assert counts["dense_ffn"] == 2 * (2 * 128 * 512 + 128)
